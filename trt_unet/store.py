# Engines on disk: models/Unet-trt/<arch id>/<gpu>-<trt>-<precision>-<key>.plan, a .json of its metadata beside it,
# and for Speed Hacks the shallow engine (UNet DeepCache + fresh.py or DiT Split-Depth) as <...>.shallow.plan. Per-profile mode: one
# engine per profile, keyed by the profile. Merged mode: one engine holding all the architecture's profiles, keyed
# "merged-" + a hash of their keys. A record's "index"/"indexes" are its profiles' positions in the architecture's
# profile list. Plans hold no weights: they're refitted from the loaded checkpoint. The mode applies to every engine and
# can only change while none exist (models/Unet-trt/settings.json).
import contextlib
import functools
import glob
import hashlib
import json
import os
import shutil
import threading
from dataclasses import dataclass, field

from . import common
from .build import quant
from .speed import dit_math, fresh
from .arch import Arch
from .profiles import Profile

PER_PROFILE, MERGED = "per_profile", "merged"
SHALLOW = ".shallow.plan"
MODES = (PER_PROFILE, MERGED)
ENGINE_VERSION = 8
_SETTINGS_LOCK = threading.Lock()


def root() -> str:
    from modules import paths_internal

    path = os.path.join(paths_internal.models_path, "Unet-trt")
    os.makedirs(path, exist_ok=True)
    return path


def timing_cache_path() -> str:
    return os.path.join(root(), f"timing-{common.gpu_tag()}-{common.trt_tag()}.cache")


def timing_cache_bytes() -> int:
    try:
        return os.path.getsize(timing_cache_path())
    except Exception:
        return 0


def clear_timing_cache() -> int:
    try:
        base = timing_cache_path()
    except Exception:
        return 0
    freed = 0
    for path in (base, base + ".tmp"):
        try:
            sz = os.path.getsize(path)
            os.remove(path)
            freed += sz
        except OSError:
            pass
    return freed


def work_dir(arch: Arch) -> str:
    return os.path.join(root(), arch.id, ".build")


def profile_key(profile: Profile) -> str:
    return hashlib.sha1(json.dumps(profile.to_dict(), sort_keys=True).encode()).hexdigest()[:10]


def merged_key(profiles: list) -> str:
    return "merged-" + hashlib.sha1(json.dumps(sorted(profile_key(p) for p in profiles)).encode()).hexdigest()[:10]


def _settings_path() -> str:
    return os.path.join(root(), "settings.json")


_READ_LOCK = threading.Lock()
_read_cache = {}  # meta_path -> (stat_sig, Record)


def _file_stat(path: str):
    try:
        st = os.stat(path)
        return (st.st_ino, st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def _read_settings() -> dict:
    try:
        data = common.read_json(_settings_path())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _update_settings(updater):
    with _SETTINGS_LOCK:
        data = dict(_read_settings())
        updater(data)
        common.write_json(_settings_path(), data)


def mode(all_records: list = None) -> str:
    found = {r.mode for r in (records() if all_records is None else all_records)}
    if len(found) == 1:
        return found.pop()
    saved = _read_settings().get("mode")
    return saved if saved in MODES else PER_PROFILE


def set_mode(new: str):
    if new not in MODES:
        raise ValueError(f"Unknown engine mode {new!r}")
    if records():
        raise RuntimeError("The engine mode can only change while there are no engines: delete them all first.")
    _update_settings(lambda d: d.__setitem__("mode", new))


def keep_precisions() -> bool:
    val = _read_settings().get("keep_precisions", True)
    return bool(val) if isinstance(val, bool) else True


def set_keep_precisions(keep: bool):
    _update_settings(lambda d: d.__setitem__("keep_precisions", bool(keep)))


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
    _update_settings(lambda d: d.__setitem__("precision", {**(d.get("precision") if isinstance(d.get("precision"), dict) else {}), arch_id: precision}))


def active_precision(arch: Arch, patcher=None, requested: str = None, *, ckpt_info=None) -> str:
    if arch is None:
        return quant.FP16
    req = requested if requested is not None else saved_precision(arch.id)
    return quant.resolve_precision(arch, patcher, requested=req, ckpt_info=ckpt_info)


def resolve_runtime_engines(arch: Arch, patcher=None, *, sm: tuple = None, total_vram: int = None, precision_override: str = None) -> tuple:
    # Shared by runtime and UI banner so both always resolve the exact same effective precision.
    explicit_override = precision_override in quant.EXPLICIT_PRECISIONS
    saved = precision_override if precision_override in quant.ALL_PRECISIONS else saved_precision(arch.id)
    supported = quant.supported_precisions_for(arch, sm)
    if explicit_override and saved not in supported:
        return [], saved, saved, saved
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


def _parse_ctrl_slots(raw) -> tuple:
    if not isinstance(raw, list) or not raw:
        return ()
    parsed = []
    for s in raw:
        if not isinstance(s, dict):
            return ()
        name, kind = s.get("name"), s.get("kind")
        idx, ch, sc = s.get("index"), s.get("channels"), s.get("scale")
        if (
            not isinstance(name, str)
            or not name.startswith("ctrl_")
            or kind not in ("input", "middle", "output")
            or not common.is_int(idx, 0)
            or not common.is_int(ch, 1)
            or not common.is_int(sc, 1)
        ):
            return ()
        parsed.append((name, kind, int(idx), int(ch), int(sc)))
    return tuple(parsed)


@dataclass
class Record:
    plan: str
    meta: dict = field(repr=False)

    @functools.cached_property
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
        return p if p in quant.EXPLICIT_PRECISIONS else (quant.BF16 if self.arch.is_dit else quant.FP16)

    @functools.cached_property
    def profiles(self) -> list:
        return [Profile.from_dict(d) for d in (self.meta["profiles"] if self.merged else [self.meta["profile"]])]

    @property
    def profile_shapes(self) -> list:
        return self.meta["shapes"] if self.merged else [self.meta["shapes"]]

    @functools.cached_property
    def indexes(self) -> list:
        return [int(i) for i in self.meta["indexes"]] if self.merged else [int(self.meta["index"])]

    @property
    def index(self) -> int:
        return min(self.indexes)

    @functools.cached_property
    def engine_key(self) -> str:
        base = merged_key(self.profiles) if self.merged else profile_key(self.profiles[0])
        return f"{self.precision}-{base}"

    @property
    def shallow_plan(self):
        name = (self.meta.get("speed_hacks") or {}).get("plan")
        return os.path.join(os.path.dirname(self.plan), name) if common.plain_name(name) else None

    @property
    def speed_hacks(self):
        hacks = self.meta.get("speed_hacks")
        if not hacks:
            return None
        if self.arch.is_dit:
            return hacks if hacks.get("dit_core") == dit_math.DIT_CORE_SIGNATURE else None
        return hacks if hacks.get("fresh") == fresh.SIGNATURE else None

    @property
    def supports_speed_hacks(self) -> bool:
        return True if self.arch.is_dit else self.speed_hacks is not None

    @property
    def retry_speed_hacks(self) -> bool:
        if self.arch.is_dit:
            return self.speed_hacks is None and "speed_hacks_error" in self.meta and not self.meta.get("speed_hacks_retried")
        return self.speed_hacks is None and not self.meta.get("speed_hacks_retried")

    @functools.cached_property
    def ctrl_slots(self) -> tuple:
        return () if self.arch.is_dit else _parse_ctrl_slots(self.meta.get("ctrl_slots"))

    @property
    def skip_count(self) -> int:
        if not self.arch.is_dit:
            return 0
        from .dit import specs as dit_specs

        spec = dit_specs.spec_for(self.arch.kind)
        if spec is None or not spec.skip_blocks:
            return 0
        bounds = self.profile_shapes[0].get("skip")
        return int(bounds[0][0]) if bounds and bounds[0] else 0

    @property
    def outdated(self) -> bool:
        g = self.meta.get("graph")
        if not common.is_int(g) or g != ENGINE_VERSION:
            return True
        if self.meta.get("precision") not in quant.EXPLICIT_PRECISIONS:
            return True
        if "speed_hacks" in self.meta and self.speed_hacks is None:
            return True
        return False

    @property
    def label(self) -> str:
        n = len(self.indexes)
        prec = f" [{quant.LABELS.get(self.precision, self.precision)}]"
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
        return (self.meta["arch"]["id"], self.meta["gpu"], common.trt_tag(self.meta["trt"]), self.precision)

    @property
    def same_env(self) -> bool:
        return common.same_env(self.meta)

    @property
    def loadable(self) -> bool:
        return self.same_env and not self.outdated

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
    from .dit import specs as dit_specs

    spec = dit_specs.spec_for(arch.kind) if (arch is not None and arch.is_dit) else None
    ctx_ndim = spec.context_ndim if spec is not None else 3
    sample_dims = 3 if (spec is not None and spec.edit_mode == "flat_tokens") else (arch.latent_ndim if arch is not None else 4)
    checks = [("sample", sample_dims), ("encoder_hidden_states", ctx_ndim)]
    extra_ranks = spec.extra_input_ranks if spec is not None else {"y": 2}
    required_extras = set()
    if spec is not None:
        if spec.skip_blocks:
            required_extras.add("skip")
        if spec.edit_mode == "ref_kv":
            required_extras.add("ref_kv")
        elif spec.edit_mode == "prefix_gather":
            required_extras.update(("ref_tokens", "prefix_gather", "prefix_mask"))
    for opt_name, opt_dims in extra_ranks.items():
        if opt_name in shapes or opt_name in required_extras:
            checks.append((opt_name, opt_dims))
    if arch is None or not arch.is_dit:
        for opt_name in shapes:
            if isinstance(opt_name, str) and opt_name.startswith("ctrl_"):
                checks.append((opt_name, 4))
    for name, dims in checks:
        bounds = shapes.get(name)
        if not isinstance(bounds, list) or len(bounds) != 3:
            return False
        allowed_dims = dims if isinstance(dims, tuple) else (dims,)
        if any(not isinstance(s, list) or len(s) not in allowed_dims for s in bounds):
            return False
        if len({len(s) for s in bounds}) != 1:
            return False
        for dim_i, (lo, opt, hi) in enumerate(zip(*bounds)):
            min_v = 0 if (name == "ref_kv" and dim_i == 3) else 1
            if not (common.is_int(lo, min_v) and common.is_int(opt, min_v) and common.is_int(hi, min_v) and lo <= opt <= hi):
                return False
    return True


def _drop_cached(meta_path: str):
    with _READ_LOCK:
        _read_cache.pop(meta_path, None)


def _read(meta_path: str):
    plan = meta_path[: -len(".json")] + ".plan"
    if not os.path.isfile(plan):
        _drop_cached(meta_path)
        return None
    sig = _file_stat(meta_path)
    if sig is not None:
        with _READ_LOCK:
            cached = _read_cache.get(meta_path)
            if cached is not None and cached[0] == sig:
                _read_cache.pop(meta_path, None)
                _read_cache[meta_path] = cached
        if cached is not None and cached[0] == sig:
            rec = cached[1]
            if rec.shallow_plan is None or os.path.isfile(rec.shallow_plan):
                return rec
            _drop_cached(meta_path)
            return None
    try:
        record = Record(plan, common.read_json(meta_path))
        hacks_meta = record.meta.get("speed_hacks")
        if hacks_meta is not None:
            if not isinstance(hacks_meta, dict):
                raise TypeError("invalid speed_hacks metadata")
            if "plan" in hacks_meta and not common.plain_name(hacks_meta["plan"]):
                raise ValueError("invalid shallow engine plan name")
        if record.shallow_plan is not None and not os.path.isfile(record.shallow_plan):
            _drop_cached(meta_path)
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
        if not common.is_int(record.meta["weight_bytes"], 0):
            raise ValueError("invalid weight_bytes")
        _ = record.group, record.index
        if not isinstance(record.meta["gpu_name"], str) or not isinstance(record.meta["created"], str):
            raise TypeError("invalid engine metadata fields")
        profs, shapes, indexes = record.profiles, record.profile_shapes, record.indexes
        if not isinstance(shapes, list) or not profs or len(indexes) != len(profs) or len(shapes) != len(profs):
            raise ValueError("mismatched profiles, indexes, or shapes")
        if not record.outdated:
            if not all(_valid_shapes(s, arch) for s in shapes):
                raise ValueError("invalid profile shapes")
            if not arch.is_dit and "ctrl_slots" in record.meta:
                parsed = record.ctrl_slots
                if not parsed or any(name not in s for s in shapes for name, _, _, _, _ in parsed):
                    raise ValueError("invalid ctrl_slots metadata")
            if record.speed_hacks is not None:
                if record.shallow_plan is None:
                    raise ValueError("missing shallow engine plan")
                if not common.is_int(record.speed_hacks["weight_bytes"], 0):
                    raise ValueError("invalid shallow weight_bytes")
        if sig is not None and _file_stat(meta_path) == sig:
            with _READ_LOCK:
                _read_cache.pop(meta_path, None)
                while len(_read_cache) >= 256:
                    _read_cache.pop(next(iter(_read_cache)))
                _read_cache[meta_path] = (sig, record)
        return record
    except Exception as e:
        common.notify(f"Ignoring {meta_path}, which couldn't be read: {e}")
    return None


def records(arch_id: str = None) -> list:
    folder = glob.escape(arch_id) if arch_id is not None else "*"
    found = [r for r in (_read(p) for p in glob.glob(os.path.join(glob.escape(root()), folder, "*.json"))) if r is not None]
    return sorted(found, key=lambda r: (r.group, r.index))


def engines(arch_id: str, precision: str = None) -> list:
    return [r for r in records(arch_id) if r.loadable and (precision is None or r.precision == precision)]


def slots(records: list) -> list:
    return sorted(((r, j) for r in records for j in range(len(r.indexes))), key=lambda s: s[0].indexes[s[1]])


def profiles_of(records: list) -> list:
    return [r.profiles[j] for r, j in slots(records)]


def save(arch: Arch, plan_tmp: str, meta: dict, shallow_tmp: str = None) -> Record:
    record = Record("", {"arch": arch.to_dict(), **meta})
    base = f"{_prefix(arch.id)}-{record.engine_key}"
    os.makedirs(os.path.dirname(base), exist_ok=True)
    if shallow_tmp:
        os.replace(shallow_tmp, base + SHALLOW)
        record.meta["speed_hacks"] = {**record.meta["speed_hacks"], "plan": os.path.basename(base) + SHALLOW}
    else:
        record.meta.pop("speed_hacks", None)
    os.replace(plan_tmp, base + ".plan")
    common.write_json(base + ".json", record.meta)
    _drop_cached(base + ".json")
    if not shallow_tmp:
        with contextlib.suppress(FileNotFoundError):
            os.remove(base + SHALLOW)
    return Record(base + ".plan", record.meta)


def wanted_keys(profiles: list, mode_: str, precision: str = None) -> set:
    if not profiles:
        return set()
    base = {merged_key(profiles)} if mode_ == MERGED else {profile_key(p) for p in profiles}
    return {f"{precision}-{k}" for k in base} if precision else base


def _remove_engine(base: str):
    _drop_cached(base + ".json")
    for path in (base + ".plan", base + ".json", base + SHALLOW):
        with contextlib.suppress(FileNotFoundError):
            os.remove(path)


def keep_only(arch_id: str, profiles: list, mode_: str, *, precision: str = None, keep_other_precisions: bool = None) -> int:
    if profiles and precision not in quant.EXPLICIT_PRECISIONS:
        raise ValueError(f"keep_only with non-empty profiles requires an explicit precision, got {precision!r}")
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
        record = _read(base + ".json")
        if key in wanted and record is not None and record.loadable:
            indexes = [position[profile_key(p)] for p in record.profiles]
            if indexes != record.indexes:
                common.write_json(base + ".json", record.renumbered(indexes))
                _drop_cached(base + ".json")
            continue
        if prec_prefix is not None and keep_others and not key.startswith(prec_prefix):
            other_prec = record is not None and record.loadable and record.precision != precision
            if other_prec:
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
        data = common.read_json(_draft_path(arch_id))
        return [Profile.from_dict(d) for d in data] if isinstance(data, list) and data else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def clear_draft(arch_id: str):
    with contextlib.suppress(FileNotFoundError):
        os.remove(_draft_path(arch_id))


def delete(group: list):
    for record in group:
        _remove_engine(record.plan[: -len(".plan")])
    for arch_id in {r.meta["arch"]["id"] for r in group if r.same_env}:
        if not engines(arch_id):
            clear_draft(arch_id)
    for folder in {os.path.dirname(r.plan) for r in group}:
        if not glob.glob(os.path.join(glob.escape(folder), "*.plan")):
            shutil.rmtree(os.path.join(folder, ".build"), ignore_errors=True)
            with contextlib.suppress(FileNotFoundError):
                os.remove(os.path.join(folder, ".calib-cache"))
            with contextlib.suppress(OSError):
                os.rmdir(folder)  # leaves folder intact if .draft or another GPU/TRT's vae/ remains
