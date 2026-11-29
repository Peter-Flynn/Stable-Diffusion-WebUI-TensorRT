# Engines on disk: models/Unet-trt/<arch id>/<gpu>-<trt>-<key>.plan, a .json of its metadata beside it, and for Speed
# Hacks the shallow UNet's engine (with fresh.py's graph) as <...>.shallow.plan. Per-profile mode: one engine per
# profile, keyed by the profile. Merged mode: one engine holding all the architecture's profiles, keyed "merged-" + a
# hash of their keys. A record's "index"/"indexes" are its profiles' positions in the architecture's profile list. Plans
# hold no weights: they're refitted from the loaded checkpoint. The mode applies to every engine and can only change
# while none exist (models/Unet-trt/settings.json).
import contextlib
import glob
import hashlib
import json
import os
import shutil
from dataclasses import dataclass, field

from . import common, fresh, quant
from .arch import Arch
from .profiles import Profile

PER_PROFILE, MERGED = "per_profile", "merged"
SHALLOW = ".shallow.plan"
MODES = (PER_PROFILE, MERGED)
GRAPH_VERSION = 3  # 2: FP32 GroupNorm; 3: decomposed FP32 GroupNorm (avoids TRT 11 __myl_Gnor on small dynamic profiles)
DIT_GRAPH_VERSION = 2  # 2: FP32-fused Q/K RMSNorm->RoPE (eliminates per-block FP32->BF16->FP32 casts)


def root() -> str:
    from modules import paths_internal

    path = os.path.join(paths_internal.models_path, "Unet-trt")
    os.makedirs(path, exist_ok=True)
    return path


def timing_cache_path() -> str:
    return os.path.join(root(), f"timing-{common.gpu_tag()}-{common.trt_tag()}.cache")


def work_dir(arch: Arch) -> str:
    return os.path.join(root(), arch.id, ".build")


def profile_key(profile: Profile) -> str:
    return hashlib.sha1(json.dumps(profile.to_dict(), sort_keys=True).encode()).hexdigest()[:10]


def merged_key(profiles: list) -> str:
    return "merged-" + hashlib.sha1(json.dumps(sorted(profile_key(p) for p in profiles)).encode()).hexdigest()[:10]


def _settings_path() -> str:
    return os.path.join(root(), "settings.json")


def _read_settings() -> dict:
    try:
        with open(_settings_path(), encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _update_settings(key: str, value):
    data = _read_settings()
    data[key] = value
    common.write_json(_settings_path(), data)


def mode() -> str:
    found = {r.mode for r in records()}
    if len(found) == 1:
        return found.pop()
    saved = _read_settings().get("mode")
    return saved if saved in MODES else PER_PROFILE


def set_mode(new: str):
    if new not in MODES:
        raise ValueError(f"Unknown engine mode {new!r}")
    if records():
        raise RuntimeError("The engine mode can only change while there are no engines: delete them all first.")
    _update_settings("mode", new)


def keep_precisions() -> bool:
    val = _read_settings().get("keep_precisions", True)
    return bool(val) if isinstance(val, bool) else True


def set_keep_precisions(keep: bool):
    _update_settings("keep_precisions", bool(keep))


def saved_precision(arch_id: str) -> str:
    prefs = _read_settings().get("precision")
    if isinstance(prefs, dict):
        saved = prefs.get(arch_id)
        if saved in quant.ALL_PRECISIONS:
            return saved
    return quant.AUTO


def set_precision(arch_id: str, precision: str):
    if precision not in quant.ALL_PRECISIONS:
        raise ValueError(f"Unknown engine precision {precision!r}")
    data = _read_settings()
    prefs = data.get("precision")
    data["precision"] = {**(prefs if isinstance(prefs, dict) else {}), arch_id: precision}
    common.write_json(_settings_path(), data)


def active_precision(arch: Arch, patcher=None, requested: str = None) -> str:
    if arch is None or not arch.is_dit:
        return quant.FP16
    req = requested if requested is not None else saved_precision(arch.id)
    return quant.resolve_precision(arch, patcher, requested=req)


def resolve_runtime_engines(arch: Arch, patcher=None, *, sm: tuple = None, total_vram: int = None) -> tuple:
    # Shared by runtime and UI banner so both always resolve the exact same effective precision.
    saved = saved_precision(arch.id)
    supported = quant.supported_precisions(sm)
    effective_saved = saved if (saved == quant.AUTO or saved in supported) else quant.AUTO
    target = quant.resolve_precision(arch, patcher, requested=effective_saved, sm=sm, total_vram=total_vram)
    by_prec = {}
    for r in engines(arch.id):
        by_prec.setdefault(r.precision, []).append(r)
    if target in by_prec:
        return by_prec[target], effective_saved, target, target
    if effective_saved == quant.AUTO:
        for cand in supported:
            if cand in by_prec:
                return by_prec[cand], effective_saved, target, cand
    return [], effective_saved, target, target


def _prefix(arch_id: str) -> str:
    return os.path.join(root(), arch_id, f"{common.gpu_tag()}-{common.trt_tag()}")


@dataclass
class Record:
    plan: str
    meta: dict = field(repr=False)

    @property
    def arch(self) -> Arch:
        return Arch.from_dict(self.meta["arch"])

    @property
    def mode(self) -> str:
        return self.meta["mode"]

    @property
    def merged(self) -> bool:
        return self.mode == MERGED

    @property
    def precision(self) -> str:
        p = self.meta.get("precision")
        if p in quant.EXPLICIT_PRECISIONS:
            return p
        return quant.BF16 if self.arch.is_dit else quant.FP16

    @property
    def profiles(self) -> list:
        return [Profile.from_dict(d) for d in (self.meta["profiles"] if self.merged else [self.meta["profile"]])]

    @property
    def profile_shapes(self) -> list:
        return self.meta["shapes"] if self.merged else [self.meta["shapes"]]

    @property
    def indexes(self) -> list:
        return [int(i) for i in self.meta["indexes"]] if self.merged else [int(self.meta["index"])]

    @property
    def index(self) -> int:
        return min(self.indexes)

    @property
    def engine_key(self) -> str:
        base = merged_key(self.profiles) if self.merged else profile_key(self.profiles[0])
        return f"{self.precision}-{base}" if self.arch.is_dit else base

    @property
    def shallow_plan(self):
        name = (self.meta.get("speed_hacks") or {}).get("plan")
        return os.path.join(os.path.dirname(self.plan), name) if common.plain_name(name) else None

    @property
    def speed_hacks(self):
        if self.arch.is_dit:
            return None
        hacks = self.meta.get("speed_hacks")
        return hacks if hacks and hacks.get("fresh") == fresh.SIGNATURE else None

    @property
    def supports_speed_hacks(self) -> bool:
        return True if self.arch.is_dit else self.speed_hacks is not None

    @property
    def stale_graph(self) -> bool:
        if self.arch.is_dit:
            g = self.meta.get("graph", 0)
            return not common.is_int(g) or g != DIT_GRAPH_VERSION
        g = self.meta.get("graph", 1)
        if not common.is_int(g) or g < 2 or g > GRAPH_VERSION:
            return True
        if g == GRAPH_VERSION:
            return False
        # Graph v2 used ONNX GroupNorm in FP32, which still hits TensorRT 11's broken __myl_Gnor kernel when a
        # spatially dynamic profile is small enough for a group to fit in __myl_Gnor's tile (~24,576 elements).
        d = self.arch.multiple
        for p in self.profiles:
            if p.width[0] == p.width[2] and p.height[0] == p.height[2]:
                continue
            w, h = p.width[2], p.height[2]
            if (w // 32) * (h // 32) <= 1300 or (d >= 64 and (w // d) * (h // d) <= 650):
                return True
        return False

    @property
    def stale_speed_hacks(self) -> bool:  # built with another fresh.SIGNATURE: a different shallow graph
        return False if self.arch.is_dit else (self.speed_hacks is None and "speed_hacks" in self.meta)

    @property
    def retry_speed_hacks(self) -> bool:
        if self.arch.is_dit:
            return False
        return self.speed_hacks is None and (self.stale_speed_hacks or not self.meta.get("speed_hacks_retried"))

    @property
    def label(self) -> str:
        n = len(self.indexes)
        prec = f" [{quant.LABELS.get(self.precision, self.precision)}]" if self.arch.is_dit else ""
        return (
            f"merged engine ({n} profile{'' if n == 1 else 's'}){prec}"
            if self.merged
            else f"engine for profile {self.indexes[0] + 1}{prec}"
        )

    def renumbered(self, indexes: list) -> dict:
        return {**self.meta, "indexes": list(indexes)} if self.merged else {**self.meta, "index": indexes[0]}

    @property
    def weight_bytes(self) -> int:
        return int(self.meta["weight_bytes"])

    @property
    def key(self) -> str:
        return self.plan

    @property
    def group(self) -> tuple:
        base = (self.meta["arch"]["id"], self.meta["gpu"], common.trt_tag(self.meta["trt"]))
        return (*base, self.precision) if self.arch.is_dit else base

    @property
    def loadable(self) -> bool:
        try:
            return self.meta["gpu"] == common.gpu_tag() and common.trt_tag(self.meta["trt"]) == common.trt_tag()
        except Exception:
            return False

    @property
    def disk_bytes(self) -> int:
        total = 0
        for path in (self.plan, self.shallow_plan):
            with contextlib.suppress(OSError, TypeError):
                total += os.path.getsize(path)
        return total


def _safe_tag(s) -> bool:
    return common.plain_name(s) and not any(c in s for c in "*?[")


def _valid_shapes(shapes, arch: Arch = None) -> bool:
    if not isinstance(shapes, dict):
        return False
    from . import dit_specs

    spec = dit_specs.spec_for(arch.kind) if (arch is not None and arch.is_dit) else None
    ctx_ndim = spec.context_ndim if spec is not None else 3
    checks = [("sample", arch.latent_ndim if arch is not None else 4), ("encoder_hidden_states", ctx_ndim)]
    extra_ranks = spec.extra_input_ranks if spec is not None else {"y": 2, "rope": 6, "rope_img": 6, "rope_txt": 5}
    for opt_name, opt_dims in extra_ranks.items():
        if opt_name in shapes:
            checks.append((opt_name, opt_dims))
    for name, dims in checks:
        bounds = shapes.get(name)
        if not isinstance(bounds, list) or len(bounds) != 3:
            return False
        if any(not isinstance(s, list) or len(s) != dims or any(not common.is_int(v, 1) for v in s) for s in bounds):
            return False
        if not all(lo <= opt <= hi for lo, opt, hi in zip(*bounds)):
            return False
    return True


def _read(meta_path: str):
    plan = meta_path[: -len(".json")] + ".plan"
    try:
        record = Record(plan, common.read_json(meta_path))
        hacks_meta = record.meta.get("speed_hacks")
        if hacks_meta is not None:
            if not isinstance(hacks_meta, dict):
                raise TypeError("invalid speed_hacks metadata")
            if "plan" in hacks_meta and not common.plain_name(hacks_meta["plan"]):
                raise ValueError("invalid shallow engine plan name")
        if not (os.path.isfile(plan) and (record.shallow_plan is None or os.path.isfile(record.shallow_plan))):
            return None
        if record.mode not in MODES:
            raise ValueError(f"unknown engine mode {record.mode!r}")
        if not _safe_tag(record.meta["gpu"]) or not _safe_tag(record.meta["trt"]):
            raise ValueError("invalid gpu or trt metadata")
        if "precision" in record.meta and record.meta["precision"] not in quant.EXPLICIT_PRECISIONS:
            raise ValueError(f"invalid precision metadata {record.meta['precision']!r}")
        arch = record.arch
        if arch.id != os.path.basename(os.path.dirname(meta_path)):
            raise ValueError("arch id does not match engine folder")
        _ = record.group, record.index, record.weight_bytes
        if not isinstance(record.meta["gpu_name"], str) or not isinstance(record.meta["created"], str):
            raise TypeError("invalid engine metadata fields")
        profs, shapes, indexes = record.profiles, record.profile_shapes, record.indexes
        if not isinstance(shapes, list) or not profs or len(indexes) != len(profs) or len(shapes) != len(profs):
            raise ValueError("mismatched profiles, indexes, or shapes")
        if not all(_valid_shapes(s, arch) for s in shapes):
            raise ValueError("invalid profile shapes")
        if record.speed_hacks is not None:
            if record.shallow_plan is None:
                raise ValueError("missing shallow engine plan")
            if not common.is_int(record.speed_hacks["weight_bytes"], 0):
                raise ValueError("invalid shallow weight_bytes")
        return record
    except Exception as e:
        common.notify(f"Ignoring {meta_path}, which couldn't be read: {e}")
    return None


def records() -> list:
    found = [r for r in (_read(p) for p in glob.glob(os.path.join(glob.escape(root()), "*", "*.json"))) if r is not None]
    return sorted(found, key=lambda r: (r.group, r.index))


def engines(arch_id: str, precision: str = None) -> list:
    return [r for r in records() if r.meta["arch"]["id"] == arch_id and r.loadable and (precision is None or r.precision == precision)]


def slots(records: list) -> list:
    return sorted(((r, j) for r in records for j in range(len(r.indexes))), key=lambda s: s[0].indexes[s[1]])


def profiles_of(records: list) -> list:
    return [r.profiles[j] for r, j in slots(records)]


def save(arch: Arch, plan_tmp: str, meta: dict, shallow_tmp: str = None) -> Record:
    record = Record("", {"arch": arch.to_dict(), **meta})
    base = f"{_prefix(arch.id)}-{record.engine_key}"
    os.makedirs(os.path.dirname(base), exist_ok=True)
    with contextlib.suppress(FileNotFoundError):
        os.remove(base + SHALLOW)
    if shallow_tmp:
        os.replace(shallow_tmp, base + SHALLOW)
        record.meta["speed_hacks"] = {**record.meta["speed_hacks"], "plan": os.path.basename(base) + SHALLOW}
    else:
        record.meta.pop("speed_hacks", None)
    os.replace(plan_tmp, base + ".plan")
    common.write_json(base + ".json", record.meta)
    return Record(base + ".plan", record.meta)


def wanted_keys(profiles: list, mode_: str, precision: str = None) -> set:
    base = {merged_key(profiles)} if mode_ == MERGED else {profile_key(p) for p in profiles}
    return {f"{precision}-{k}" for k in base} if precision else base


def _remove_engine(base: str):
    for path in (base + ".plan", base + ".json", base + SHALLOW):
        with contextlib.suppress(FileNotFoundError):
            os.remove(path)


def keep_only(arch_id: str, profiles: list, mode_: str, *, precision: str = None, keep_other_precisions: bool = None) -> int:
    position = {profile_key(p): i for i, p in enumerate(profiles)}
    wanted = wanted_keys(profiles, mode_, precision=precision)
    keep_others = keep_precisions() if keep_other_precisions is None else bool(keep_other_precisions)
    prec_prefix = f"{precision}-" if precision else None
    prefix = _prefix(arch_id)
    deleted = 0
    for path in glob.glob(glob.escape(prefix) + "-*.plan"):
        if path.endswith(SHALLOW):
            continue
        base = path[: -len(".plan")]
        key = base[len(prefix) + 1 :]
        if key in wanted:
            record = _read(base + ".json")
            if record is not None:
                indexes = [position[profile_key(p)] for p in record.profiles]
                if indexes != record.indexes:
                    common.write_json(base + ".json", record.renumbered(indexes))
            continue
        if prec_prefix is not None and keep_others and not key.startswith(prec_prefix):
            continue
        _remove_engine(base)
        deleted += 1
    return deleted


def _draft_path(arch_id: str) -> str:
    return os.path.join(root(), arch_id, ".draft")


def save_draft(arch_id: str, profiles: list):
    common.write_json(_draft_path(arch_id), [p.to_dict() for p in profiles], indent=None)


def load_draft(arch_id: str):
    try:
        with open(_draft_path(arch_id), encoding="utf-8") as f:
            data = json.load(f)
        return [Profile.from_dict(d) for d in data] if isinstance(data, list) and data else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def clear_draft(arch_id: str):
    with contextlib.suppress(FileNotFoundError):
        os.remove(_draft_path(arch_id))


def delete(group: list):
    for record in group:
        _remove_engine(record.plan[: -len(".plan")])
    for arch_id in {r.meta["arch"]["id"] for r in group if r.loadable}:
        if not engines(arch_id):
            clear_draft(arch_id)
    for folder in {os.path.dirname(r.plan) for r in group}:
        if not glob.glob(os.path.join(glob.escape(folder), "*.plan")):
            shutil.rmtree(os.path.join(folder, ".build"), ignore_errors=True)
            with contextlib.suppress(OSError):
                os.rmdir(folder)  # leaves folder intact if .draft or another GPU/TRT's vae/ remains
