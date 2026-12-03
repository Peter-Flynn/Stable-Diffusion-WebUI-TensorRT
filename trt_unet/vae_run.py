# VAE engine decode/encode dispatch: whole beside UNet -> strips in VRAM beside UNet -> whole evicting UNet ->
# strips evicting UNet (with RAM spill) -> PyTorch fallback. Engines load lazily on first use.
import contextlib
import gc
import hashlib
import math
import os
import sys
import threading
import time
import traceback

import torch

from . import common, compat, gpu, store, strips, wan_vae
from .common import logger, notify
from .vae import (
    ENCODE_POST, ENCODE_PRE, ENCODER, EXPONENT, EXPONENT_MAX, EXPONENT_STEP, POST, PRE, Record, digest, dtype_name,
    encoder_unsupported, engine_dtype, is_decoder_weight, is_encoder_weight, is_flux2_vae, label, precisions,
    record_for, scaled, scaled_bias, unsupported, weight_bytes,
)


class TensorRTVAE:
    gguf_baked = True

    def parameters(self):
        return iter(())


def _is_oom(error, failed_now: bool) -> bool:
    from . import engine as engine_mod

    return isinstance(error, torch.cuda.OutOfMemoryError) or failed_now or engine_mod.LOGGER.out_of_memory


class _Side:
    def __init__(self, model: "VaeModel", encoding: bool):
        self.model, self.encoding = model, encoding
        self.strips_key = "encode-strips" if encoding else "strips"
        self.key = None
        self.engines, self.names, self.lasts, self.applied, self.sizes, self.activations = {}, {}, {}, {}, {}, {}
        self.loads = self.refits = 0
        self.load_seconds = self.refit_seconds = 0.0

    @property
    def exponent(self) -> int:
        return (_exponents.get(self.key) or EXPONENT) if self.model.record.scaled else 0

    @property
    def scale(self) -> float:
        return 2.0 ** -self.exponent

    @property
    def kinds(self) -> dict:
        return self.model.record.encoder_strips if self.encoding else self.model.record.strips

    def engine(self, part: str):
        record = self.model.record
        listed = (record.encoder if self.encoding else record.meta)["weights"][part]
        return self._get(part, record.plan(part), None, listed)

    def stage(self, stage) -> tuple:
        record, kind = self.model.record, stage.kind.name
        plan = record.encoder_strip_plan(kind) if self.encoding else record.strip_plan(kind)
        e = self._get(stage.identity, plan, stage.weights, stage.weights.values())
        if stage.identity not in self.lasts:
            self.lasts[stage.identity] = e.twin()  # dedicated context for shorter last strip
        return e, self.lasts[stage.identity]

    def runner_for(self, stage):
        return strips.EngineRunner(lambda: self.stage(stage), self.kinds[stage.kind.name]["shapes"], stage.kind)

    def _get(self, which, plan: str, weights, listed):
        from . import engine as engine_mod
        from .engine import Engine

        model = self.model
        e = self.engines.get(which)
        if e is not None and e.loaded:
            if self.applied.get(which) != self._holds(which):
                start = time.time()
                for attempt in (0, 1):
                    engine_mod.LOGGER.clear()
                    failures = gpu.failures()
                    try:
                        self._refit(which, e)
                        break
                    except Exception as error:
                        ran_out = _is_oom(error, gpu.failures() != failures)
                        if not ran_out or attempt:
                            if model.beside and ran_out:
                                raise _BesideNoRoom() from None
                            raise
                        model.recovered_failures += gpu.failures() - failures
                        model.free_all()
                self.refits, self.refit_seconds = self.refits + 1, self.refit_seconds + time.time() - start
            return e
        start = time.time()
        room = weight_bytes(model.vae, listed, model.record.strips_dtype if weights is not None else model.record.dtype, encoding=self.encoding)
        with contextlib.suppress(OSError):
            room += os.path.getsize(plan)
        e = Engine(plan, model.arena, model.owner)
        for attempt in (0, 1):
            if not attempt:
                model.make_room(common.padded(room))
            engine_mod.LOGGER.clear()
            load, failures = {}, gpu.failures()
            try:
                with gpu.loading(model.owner) as load:
                    e.load()
                    if weights is not None:
                        own = weights
                        self.names[which] = {n: own[n] for n in e.weight_names if n in own}
                    elif not model.record.is_wan:
                        state = model.vae.first_stage_model.state_dict(keep_vars=True)
                        self.names[which] = {n: n for n in e.weight_names if n in state}
                    self._refit(which, e)
                break
            except Exception as error:
                past = e.loaded
                if not attempt:
                    error.__traceback__ = None  # drop frame refs holding failed TRT allocations
                e.unload()
                gpu.unloaded(model.owner, load.get("grew", 0))
                self.names.pop(which, None)
                self.applied.pop(which, None)
                ran_out = _is_oom(error, bool(load.get("failures")) or gpu.failures() != failures)
                if attempt:
                    if model.beside and ran_out:
                        raise _BesideNoRoom() from None
                    raise
                # gpu.suspect ignores model.owner, which this VAE's other engines share; gpu.retire() would free them.
                alone = not model.decoder.engines and not model.encoder.engines
                if past and alone and not ran_out and engine_mod.own_allocator(failures, model.owner, error):
                    common.trim()
                    model.make_room(common.padded(room))
                    continue
                if gpu.attached() and not ran_out:
                    raise
                model.recovered_failures += gpu.failures() - failures
                model.free_all()
                logger.info(f"Loading {os.path.basename(plan)} ran out of VRAM ({error}); freeing all there is and trying again.")
        self.sizes[which] = load["grew"]
        self.engines[which] = e
        self.loads, self.load_seconds = self.loads + 1, self.load_seconds + time.time() - start
        return e

    def _holds(self, which) -> tuple:
        return self.key, self.model.record.whole_exponent if isinstance(which, str) else self.exponent

    def _refit(self, which, e):
        key, exponent = self._holds(which)
        if self.model.record.is_wan:
            own = wan_vae.weight_map(self.model.vae.first_stage_model, encoding=self.encoding)
            self.names[which] = {n: own[n] for n in e.weight_names if n in own}
        get, names = self.model.weights(2.0 ** -exponent), self.names[which]
        self.applied.pop(which, None)
        torch.cuda.current_stream(self.model.load_device).synchronize()
        e.refit(list(names), lambda name, device: get(names[name], device, name))
        self.applied[which] = (key, exponent)

    def _kept(self, which, keep) -> bool:
        return which in keep if isinstance(which, str) else self.strips_key in keep

    def spare(self, keep) -> int:
        return sum(self.sizes.get(w, 0) for w in self.engines if not self._kept(w, keep))

    def drop(self, keep=()):
        if self.strips_key not in keep:  # contexts go before their owning engines
            for e in list(self.lasts.values()):
                e.unload()
            self.lasts = {}
        for which in [w for w in self.engines if not self._kept(w, keep)]:
            self.engines.pop(which).unload()
            gpu.unloaded(self.model.owner, self.sizes.get(which, 0))
            for d in (self.names, self.applied, self.sizes):
                d.pop(which, None)

    def report(self) -> str:
        parts = []
        if self.loads:
            parts.append(f"loaded {self.loads} engine{'s' if self.loads > 1 else ''} in {self.load_seconds:.1f}s")
        if self.refits:
            parts.append(f"refitted {self.refits} for other weights in {self.refit_seconds:.1f}s")
        self.loads = self.refits = 0
        self.load_seconds = self.refit_seconds = 0.0
        return ", ".join(parts)


class VaeModel:
    parent = None

    def __init__(self, record: Record):
        from .engine import Arena

        self.record = record
        self.owner = f"VAE engines ({os.path.basename(record.base)})"
        self.model = TensorRTVAE()
        self.load_device = common.device()
        self.offload_device = torch.device("cpu")
        self.arena = Arena()
        self.vae = None
        self.active = False
        self.using = set()
        self.decoder, self.encoder = _Side(self, False), _Side(self, True)
        self.needs, self.attention, self.failed = {}, {}, set()
        self.beside = False
        self.recovered_failures = 0

    def failures(self) -> int:
        return gpu.failures() - self.recovered_failures

    @property
    def loaded(self) -> bool:
        return self.active

    def weights(self, scale: float):
        state = self.vae.first_stage_model.state_dict(keep_vars=True)
        is_wan = self.record.is_wan

        def get(name, device, canonical=None):
            if is_wan:
                return wan_vae.extract_weight(state[name], canonical or name, device, scale)
            t = state[name].data
            if device is not None:
                t = t.to(device)
            return t.float() * scale if scale != 1.0 and scaled_bias(name) else t

        return get

    def model_size(self):
        return gpu.held(self.owner)

    def loaded_size(self):
        return self.model_size() if self.active else 0

    def current_loaded_device(self):
        return self.load_device if self.active else self.offload_device

    @property
    def current_device(self):
        return self.current_loaded_device()

    def model_dtype(self):
        return self.record.dtype

    def model_patches_to(self, *args):
        pass

    def model_patches_models(self):
        return []

    def lowvram_patch_counter(self):
        return 0

    def is_clone(self, other):
        return other is self

    def partially_unload(self, device, memory_to_free=0):
        return 0

    def partially_load(self, device, extra_memory=0, force_patch_weights=False):
        self.active = True
        return 0

    def detach(self, unpatch_all=True):
        if unpatch_all:
            self.decoder.drop()
            self.encoder.drop()
            self.arena.release()
            self.active = False
            gpu.forget(self.owner)
        return self.model

    def use(self, side: _Side, parts=(), strips: bool = False, load: bool = True):
        self.using = set(parts) | ({side.strips_key} if strips else set())
        for part in parts if load else ():
            side.engine(part)

    def _keep(self) -> list:
        lms = common.mm().current_loaded_models
        keep = [lm for lm in lms if lm.model is self]
        if self.beside:
            keep += [lm for lm in lms if getattr(lm.model, "evicted_last", False)]
        return keep

    def obtainable(self, engines: bool = True, trim: bool = True, at_least: int = None) -> int:
        spare = self.decoder.spare(self.using) + self.encoder.spare(self.using)
        res = common.reserve()
        want = None if at_least is None else max(0, at_least + res - spare)
        return common.obtainable(self.load_device, keep=[self], engines=engines, trim=trim, at_least=want) - res + spare

    def make_room(self, nbytes: int) -> int:
        free = common.make_room(nbytes, self.load_device, self._keep())
        if free < nbytes:
            self.decoder.drop(self.using)
            self.encoder.drop(self.using)
            free = common.make_room(nbytes, self.load_device, self._keep())
        return free

    def free_all(self):
        from . import runtime

        self.decoder.drop(self.using)
        self.encoder.drop(self.using)
        with runtime._evictable():
            common.inference_mode(common.mm().free_memory)(sys.maxsize // 2, self.load_device, keep_loaded=self._keep())
        common.trim()

    def need(self, n: int, h: int, w: int, out_gpu: bool = False, whole: bool = True) -> tuple:
        key = (False, n, h, w, out_gpu, whole)
        if key not in self.needs:
            cfg, size = self.record.meta["config"], self.record.dtype.itemsize
            s = self.record.scale
            stream = torch.cuda.current_stream(self.load_device).cuda_stream
            c, zc = cfg["mid_channels"], cfg["latent_channels"]
            act = self.decoder.engine(PRE).estimate_activation_bytes(0, {"latent": (n, zc, h, w)}, stream)
            lat, z = n * c * h * w * size, n * zc * h * w * (size + 4)
            steps = [z + 4 * lat, 5 * lat + self.attention.get((False, n, h, w), 0)]
            if whole:
                act = max(act, self.decoder.engine(POST).estimate_activation_bytes(0, {"x": (n, c, h, w), "attention": (n, c, h, w)}, stream))
                image = n * cfg["out_ch"] * (s * s) * h * w
                steps.append(2 * lat + image * size + (image * 4 if out_gpu and size != 4 else 0))
            self.needs[key] = (act + max(steps), act)
        return self.needs[key]

    def need_encode(self, n: int, h: int, w: int, pixels_gpu: bool = False) -> tuple:
        s = self.record.encode_scale
        c, mid = self.record.encoder["config"]["mid_channels"], (h // s, w // s)
        key = (True, n, *mid, pixels_gpu, h, w)  # key[:4] matches `attention` invalidation key
        if key not in self.needs:
            cfg, size = self.record.encoder["config"], self.record.dtype.itemsize
            stream = torch.cuda.current_stream(self.load_device).cuda_stream
            act = max(
                self.encoder.engine(ENCODE_PRE).estimate_activation_bytes(0, {"image": (n, cfg["in_channels"], h, w)}, stream),
                self.encoder.engine(ENCODE_POST).estimate_activation_bytes(0, {"x": (n, c, *mid), "attention": (n, c, *mid)}, stream),
            )
            lat, image = n * c * mid[0] * mid[1] * size, n * cfg["in_channels"] * h * w
            moments = n * cfg["moments"] * mid[0] * mid[1]
            steps = (
                image * size + (image * 4 if pixels_gpu and size != 4 else 0) + 4 * lat,
                5 * lat + self.attention.get((True, n, *mid), 0),
                2 * lat + moments * (size + (4 if size != 4 else 0)),
            )
            self.needs[key] = (act + max(steps), act)
        return self.needs[key]

    def need_after_strips(self, h: int, w: int) -> int:
        cfg, size = self.record.encoder["config"], self.record.dtype.itemsize
        c, moments = cfg["mid_channels"], cfg["moments"] * h * w
        wide, lat = c * h * w * 4, c * h * w * size
        shapes = {"x": (1, c, h, w), "attention": (1, c, h, w)}
        act = self.encoder.engine(ENCODE_POST).estimate_activation_bytes(0, shapes, torch.cuda.current_stream(self.load_device).cuda_stream)
        work = self.attention.get((True, 1, h, w), 0)
        return max(wide + 2 * lat, 5 * lat + work, act + 2 * lat + moments * (size + (4 if size != 4 else 0)))

    def release(self):
        self.arena.release()


_models = {}
_told = set()
_exponents = {}  # weights key -> exponent after FP16 overflow; None = overflowed all exponents
_whole_overflowed = set()  # (encoding, weights key) that overflowed Scaled-FP16 whole engines
_weights_keys = {}


class _Overflow(Exception):
    pass


class _WholeOverflow(Exception):
    pass


class _BesideNoRoom(Exception):
    pass


def invalidate_weights():
    _weights_keys.clear()


def _key(vae, encoder: bool = False) -> str:
    from .weights import _Same, checksum_tensor

    fsm = vae.first_stage_model
    known = _weights_keys.get(encoder)
    if known is not None and known[0] == _Same(fsm) and known[1] == common.generation:
        return known[2]
    state = fsm.state_dict(keep_vars=True)
    h = hashlib.sha1()
    if wan_vae.is_wan_vae(vae):
        items = sorted(wan_vae.weight_map(fsm, encoding=encoder).items())
    else:
        pred = is_encoder_weight if encoder else is_decoder_weight
        items = [(n, n) for n in sorted(n for n in state if pred(n))]
    metas, sums, by_dev = [], [None] * len(items), {}
    for idx, (canon, src) in enumerate(items):
        t = state[src].data
        metas.append((canon, t.dtype, tuple(t.shape)))
        cs = checksum_tensor(t)
        if cs.device.type == "cpu":
            sums[idx] = int(cs)
        else:
            by_dev.setdefault(cs.device, []).append((idx, cs))
    for dev_items in by_dev.values():
        vals = torch.stack([cs for _, cs in dev_items]).cpu().tolist()
        for (idx, _), v in zip(dev_items, vals):
            sums[idx] = int(v)
    for (canon, dt, shp), v in zip(metas, sums):
        h.update(f"{canon} {dt} {shp} {v};".encode())
    key = h.hexdigest()
    _weights_keys[encoder] = (_Same(fsm), common.generation, key)
    return key


def model_for(record: Record) -> VaeModel:
    model = _models.get(record.base)
    if model is None or model.record.meta != record.meta:
        if model is not None:
            _unload(model)
        model = _models[record.base] = VaeModel(record)
    return model


@common.inference_mode
def _unload(model: VaeModel):
    mm = common.mm()
    for i in reversed(range(len(mm.current_loaded_models))):
        if mm.current_loaded_models[i].model is model:
            mm.current_loaded_models.pop(i).model_unload()
    model.detach()


def release_all():
    _await_prewarm()
    for model in list(_models.values()):
        _unload(model)
    _models.clear()
    strips.release_pinned()


def loaded_summary() -> list:
    out = []
    for model in list(_models.values()):
        dec_parts = [str(k) for k, e in model.decoder.engines.items() if e.loaded]
        enc_parts = [str(k) for k, e in model.encoder.engines.items() if e.loaded]
        vram = int(model.model_size())
        arena_mem = getattr(model.arena, "memory", None)
        arena = int(arena_mem.numel()) if arena_mem is not None else 0
        if not (dec_parts or enc_parts or vram or arena):
            continue
        out.append({
            "arch_id": model.record.meta.get("arch_id", ""),
            "precision": precisions(model.record.dtype, model.record.strips_dtype),
            "vram_bytes": vram,
            "arena_bytes": arena,
            "decoder_parts": dec_parts,
            "encoder_parts": enc_parts,
        })
    return out


def _fit(model: VaeModel, top: int, need_for, engines: bool, load) -> tuple:
    # Largest batch up to `top` that fits; only batch 1 may evict a UNet engine.
    model.beside = not engines
    model.release()
    room_for = lambda n: common.padded(need_for(n)[0])

    def best_batch():
        can = model.obtainable(engines, trim=False)
        beside = can if not engines else model.obtainable(engines=False, trim=False)
        return next((n for n in range(top, 0, -1) if room_for(n) <= beside), 0) or (1 if room_for(1) <= can else 0), can

    for loaded in (False, True):
        n, can = best_batch()
        if n < top and common.pooled():
            common.trim()
            n, can = best_batch()
        if not n:
            return 0, *need_for(1), can
        if not loaded:
            load()
    need, act = need_for(n)
    free = model.make_room(room_for(n))
    if free < room_for(n):
        logger.debug(f"Freeing {common.gib(room_for(n))} of VRAM left only {common.gib(free)}: the models loaded held more than reForge counts.")
        return 0, need, act, can
    model.arena.get(act)
    return n, need, act, can


PLANNINGS = 8
_NO_ROOM = object()


def _settled(planner, h: int, w: int, budget, ram: bool = True):
    for _ in range(PLANNINGS):
        room = budget()
        plan = planner.plan(h, w, room, ram=ram)
        if plan is None:
            return None
        missing = [r for r in plan.runners if r.engines is None]
        for r in missing:
            r.engines = r.load()
        if not missing and budget() >= room:
            return plan
    logger.debug(f"Planning the strips didn't settle in {PLANNINGS} tries while their engines loaded.")
    return None


def _settled_lazy(model: VaeModel, planner, h: int, w: int, beside: int, engines: bool, use_free: bool = False, target=None):
    budget = (
        (lambda: common.usable(common.free(model.load_device, trim=False)) - beside)
        if use_free
        else (lambda: common.usable(model.obtainable(engines, trim=False)) - beside)
    )
    plan = _settled(planner, h, w, budget, ram=engines)
    if not common.pooled():
        return plan
    if plan is not None and (
        plan.optimal
        or (target is not None and plan.modes == target.modes and plan.rows == target.rows and plan.host == target.host)
    ):
        return plan
    common.trim()
    return _settled(planner, h, w, budget, ram=engines)


def _plan_strips(model: VaeModel, planner, h: int, w: int, beside: int, engines: bool):
    best = _settled_lazy(model, planner, h, w, beside, engines)
    if best is None:
        return None
    model.make_room(common.padded(best.vram + beside))
    return _settled_lazy(model, planner, h, w, beside, engines, use_free=True, target=best)


class _Peak:
    # Peak allocation above start within a block; nested blocks carry outer peaks across reset_peak_memory_stats().
    carried = 0

    def __init__(self, device=None):
        self.device = device or common.device()
        self.base = self.held = 0

    def __enter__(self):
        _Peak.carried = max(_Peak.carried, torch.cuda.max_memory_allocated(self.device))
        self.base = torch.cuda.memory_allocated(self.device)
        self.outer = _Peak.carried
        _Peak.carried = 0
        torch.cuda.reset_peak_memory_stats(self.device)
        return self

    def __exit__(self, *exc):
        self.held = max(_Peak.carried, torch.cuda.max_memory_allocated(self.device)) - self.base
        _Peak.carried = max(self.outer, _Peak.carried, torch.cuda.max_memory_allocated(self.device))
        return False


def _counted(held: int, need: int) -> str:
    return f"Used {common.gib(held)} of VRAM ({common.gib(need)} estimated)"


_copy_streams = {}


def _copy_stream(device):
    if device not in _copy_streams:
        _copy_streams[device] = torch.cuda.Stream(device=device)
    return _copy_streams[device]


def _whole_label(record: Record) -> str:
    return label(record.meta["dtype"]) + (f" scaled by 2^-{record.whole_exponent}" if record.whole_exponent else "")


def _scale_in(t, device, dtype, wscale: float):
    return (t.to(device=device, dtype=torch.float32) * wscale).to(dtype) if wscale != 1.0 else t.to(device=device, dtype=dtype)


def _put_batch(buf, out, start: int, n: int, b: int, device):
    if buf is None:
        buf = torch.empty((b,) + tuple(out.shape[1:]), device=device)
    buf[start:start + n] = out
    return buf


def _ensure_room(model: VaeModel, i: int, need: int, *, release: bool = False) -> bool:
    if i == 0:
        return not (model.make_room(need) < need and model.beside)
    if release:
        model.release()
    if common.pooled() and common.free(model.load_device, trim=False) < need:
        common.trim()
    return True


def _outgrew(side: _Side, what: str) -> bool:
    exponent = side.exponent
    if exponent + EXPONENT_STEP > EXPONENT_MAX:
        _exponents[side.key] = None
        notify(f"The VAE {what}'s strip engines produced NaN/Inf values even scaled down by 2^-{exponent}, so this VAE's {what} won't run in strips.")
        return False
    _exponents[side.key] = exponent + EXPONENT_STEP
    logger.info(f"This VAE's {what} overflowed FP16 in strips scaled by 2^-{exponent}, so it's scaled by 2^-{exponent + EXPONENT_STEP} from now on.")
    return True


_WAN_STRIPS = object()


def _find_strips(vae, record: Record, encoding: bool, c: int, h: int, w: int):
    if record.is_wan:
        return _WAN_STRIPS if record.wan_strips_cover(c, h, w, encoding=encoding) else None
    have = record.encoder_strips if encoding else record.strips
    if not have:
        return None
    cfg = record.encoder["config"] if encoding else record.meta["config"]
    with contextlib.suppress(ValueError, KeyError, AttributeError, StopIteration):
        cand = strips.stages(vae.first_stage_model, cfg["padding"], encoding=encoding)
        covers = record.encoder_strips_cover(cand, h, w) if encoding else record.strips_cover(cand, c, h, w)
        if not strips.supported(cand) and covers:
            return cand
    return None


def _note_vae(encoding: bool, mode: str, *, precision: str = None, evicted_unet: bool = False, seconds: float = None, reason: str = None, size: str = None):
    from . import runtime

    fn = getattr(runtime, "record_vae_event", None)
    if fn is not None:
        fn("encode" if encoding else "decode", mode, precision=precision, evicted_unet=evicted_unet, seconds=seconds, reason=reason, size=size)


def _start(vae, record: Record, encoding: bool, size: tuple, whole: bool, found, data):
    model = model_for(record)
    whole = whole and (encoding, *size) not in model.failed
    if not whole and found is None:
        _note_vae(encoding, "pytorch", reason="previously failed at this size")
        return None
    side = model.encoder if encoding else model.decoder
    return _run_with_retries(model, side, vae, _key(vae, encoder=encoding), size, whole, found, lambda w_, f_, a_: _dispatch(model, vae, encoding, data, w_, f_, a_))


def decode(vae, samples_in):
    from . import arch as arch_mod

    why_unsup = unsupported(vae)
    if why_unsup:
        _note_vae(False, "pytorch", reason=why_unsup)
        return None
    is_wan = wan_vae.is_wan_vae(vae)
    was_5d = False
    if is_wan:
        if samples_in.ndim == 5:
            if samples_in.shape[2] != 1:
                _note_vae(False, "pytorch", reason="multi-frame latent")
                return None
            was_5d, samples_in = True, samples_in.squeeze(2)
        elif samples_in.ndim != 4 or type(vae.first_stage_model).__name__ not in ("Qwen2DVAE", "Wan22VAE"):
            _note_vae(False, "pytorch", reason="unsupported latent rank")
            return None
    elif samples_in.ndim != 4:
        _note_vae(False, "pytorch", reason="unsupported latent rank")
        return None
    arch = arch_mod.detect()
    if arch is None:
        return None
    record = record_for(arch.id, vae)
    if record is None:
        if arch.id not in _told and store.engines(arch.id):
            _told.add(arch.id)
            logger.info("There are no engines for this VAE yet, so it runs on PyTorch. Building in the TensorRT tab adds them.")
        _note_vae(False, "pytorch", reason="no engines")
        return None
    if not is_wan:
        if is_flux2_vae(vae):
            fsm = vae.first_stage_model
            exp_ch = 32 if getattr(fsm, "mugen", False) else int(fsm.bn.running_mean.shape[0])
            if samples_in.shape[1] != exp_ch:
                _note_vae(False, "pytorch", reason="channel mismatch")
                return None
        samples_in = compat.vae_to_latent(vae, samples_in)
        if samples_in.ndim != 4:
            _note_vae(False, "pytorch", reason="unsupported latent rank")
            return None
    _, c, h, w = samples_in.shape
    found, whole = _find_strips(vae, record, False, c, h, w), record.covers(c, h, w)
    if not whole and found is None:
        s = getattr(record, "scale", 8)
        _note_vae(False, "pytorch", reason="size not covered", size=f"{w * s}x{h * s}")
        return None
    dtype = engine_dtype(vae)
    if not record.matches_dtype(dtype) and record.base not in _told:
        _told.add(record.base)
        logger.info(
            f"The VAE engines were built in {precisions(record.dtype, record.strips_dtype)}, and would now be built in "
            f"{label(dtype_name(dtype))}. Building again in the TensorRT tab matches them."
        )
    out = _start(vae, record, False, (h, w), whole, found, samples_in)
    return out.unsqueeze(1) if (out is not None and was_5d) else out


def encode(vae, pixel_samples):
    from . import arch as arch_mod

    why_unsup = unsupported(vae) or encoder_unsupported(vae)
    if why_unsup:
        _note_vae(True, "pytorch", reason=why_unsup)
        return None
    is_wan = wan_vae.is_wan_vae(vae)
    return_5d = False
    if is_wan:
        if pixel_samples.ndim == 4:
            if getattr(vae, "is_wan", False) or getattr(vae, "latent_dim", 2) == 3:
                # Forge Neo (is_wan=True) and reForge (latent_dim=3) VAE.encode convert 4D (B, H, W, C) to 5D (1, C, B, H, W), so B > 1 is multi-frame video.
                if pixel_samples.shape[0] != 1:
                    _note_vae(True, "pytorch", reason="multi-frame video")
                    return None
                return_5d = True
            elif type(vae.first_stage_model).__name__ not in ("Qwen2DVAE", "Wan22VAE"):
                _note_vae(True, "pytorch", reason="unsupported pixel rank")
                return None
            pixels = pixel_samples.movedim(-1, 1)
        elif pixel_samples.ndim == 5:
            if pixel_samples.shape[1] != 1:
                _note_vae(True, "pytorch", reason="multi-frame video")
                return None
            pixels = pixel_samples.movedim(-1, 1).squeeze(2)
            return_5d = True
        else:
            _note_vae(True, "pytorch", reason="unsupported pixel rank")
            return None
    else:
        if pixel_samples.ndim != 4:
            _note_vae(True, "pytorch", reason="unsupported pixel rank")
            return None
        pixels = compat.vae_crop_pixels(vae, pixel_samples).movedim(-1, 1)
    arch = arch_mod.detect()
    record = record_for(arch.id, vae) if arch is not None else None
    if record is None or record.encoder is None:
        _note_vae(True, "pytorch", reason="no encoder engines")
        return None
    if is_wan and record.encoder["config"]["in_channels"] == 4 and pixels.shape[1] == 3:
        pixels = torch.cat((pixels, torch.ones_like(pixels[:, :1])), dim=1)
    _, c, h, w = pixels.shape
    enc_s = getattr(record, "encode_scale", 8)
    req = 16 if is_flux2_vae(vae) else enc_s
    if h % req != 0 or w % req != 0:
        _note_vae(True, "pytorch", reason=f"size not multiple of {req}", size=f"{w}x{h}")
        return None
    if not record.has_encoder(digest(vae, encoding=True), c):
        _note_vae(True, "pytorch", reason="encoder weight mismatch", size=f"{w}x{h}")
        return None
    found, whole = _find_strips(vae, record, True, c, h, w), record.encodes(h, w)
    if not whole and found is None:
        _note_vae(True, "pytorch", reason="size not covered", size=f"{w}x{h}")
        return None
    out = _start(vae, record, True, (h // enc_s, w // enc_s), whole, found, pixels)
    return out.unsqueeze(2) if (out is not None and return_5d) else out


def _run_with_retries(model: VaeModel, side: _Side, vae, key: str, size: tuple, whole: bool, found, fn):
    from .engine import profile_report

    decoding = side is model.decoder
    noun, role, verb = ("decode", "decoder", "decoding") if decoding else ("encode", "encoder", "encoding")
    model.vae, side.key = vae, key
    again = True
    try:
        while True:
            if whole and ((not decoding, *size) in model.failed or (model.record.whole_exponent and (not decoding, side.key) in _whole_overflowed)):
                whole = False
            if found is not None and model.record.is_wan and model.record.whole_exponent and (not decoding, side.key) in _whole_overflowed:
                found = None
            if found is not None and not model.record.is_wan and model.record.scaled and _exponents.get(side.key, EXPONENT) is None:
                found = None
            if not whole and found is None:
                _note_vae(not decoding, "pytorch", reason="overflow or failed whole")
                return None
            try:
                with torch.inference_mode():
                    return fn(whole, found, again)
            except _WholeOverflow:
                model.release()
                _whole_overflowed.add((not decoding, side.key))
                whole = False
                if model.record.is_wan:
                    found = None
                dest = "in strips" if found is not None else "on PyTorch"
                logger.info(
                    f"The VAE {role} engines produced NaN/Inf values in {_whole_label(model.record)}, so this VAE's {role} runs {dest} from now on."
                )
            except _Overflow:
                _outgrew(side, role)
            except torch.cuda.OutOfMemoryError as e:
                said = _ran_out(model, e)
                del e
                logger.info(f"The VAE engines ran out of VRAM {verb} ({said}).")
                if not again:
                    logger.warning(f"The VAE engines ran out of VRAM, so this {noun} runs on PyTorch.")
                    _note_vae(not decoding, "pytorch", reason="out of VRAM")
                    _make_way(model)
                    return None
                model.beside = False
                model.free_all()
                again = False
    finally:
        model.release()
        model.vae, model.using, model.beside = None, set(), False  # don't keep VAE alive
        profile_report(f"VAE {noun}")


def _clear_vram(model: VaeModel):
    model.release()
    gc.collect()
    with contextlib.suppress(Exception):
        torch.cuda.synchronize(model.load_device)
        torch.cuda.empty_cache()


def _ran_out(model: VaeModel, error) -> str:
    inner = error.__context__ if error.__context__ is not None and error.__context__.__traceback__ is not None else error
    frames = traceback.extract_tb(inner.__traceback__) if inner.__traceback__ is not None else ()
    said = f"in {frames[-1].name}, {os.path.basename(frames[-1].filename)}:{frames[-1].lineno}" if frames else str(error)
    common.clear_traceback(error)
    with contextlib.suppress(Exception):
        said += f"; {common.gib(torch.cuda.mem_get_info(model.load_device)[0])} was free"
    _clear_vram(model)
    return said


def _make_way(model: VaeModel):
    with contextlib.suppress(Exception):
        model.decoder.drop()
        model.encoder.drop()
        _clear_vram(model)


def _reraise_oom(e):
    if isinstance(e, torch.cuda.OutOfMemoryError):
        raise e
    raise torch.cuda.OutOfMemoryError(str(e)) from None


def _dispatch(model: VaeModel, vae, encoding: bool, data, whole: bool, found, retry_whole: bool = True):
    from . import engine as engine_mod

    b, _, h, w = data.shape
    record = model.record
    common.register(model)
    if encoding:
        enc_s = record.encode_scale
        side, verb, past = model.encoder, "encode", "Encoded"
        whole_parts, strip_parts, max_b = ENCODER, (ENCODER if record.is_wan else (ENCODE_POST,)), record.encode_batch
        size_str, fail_hw = f"{w}x{h}", (h // enc_s, w // enc_s)
        pixels_gpu = data.is_cuda
        need_for = lambda n: model.need_encode(n, h, w, pixels_gpu)
        run_strips = (
            (lambda eng: _run_wan_encode_strips(model, vae, data, eng))
            if record.is_wan else (lambda eng: _encode_strips(model, vae, data, eng))
        )
        passed = "" if whole else " (larger than the engines take whole)"
    else:
        dec_s = record.scale
        side, verb, past = model.decoder, "decode", "Decoded"
        whole_parts, strip_parts, max_b = (PRE, POST), ((PRE, POST) if record.is_wan else (PRE,)), record.max_batch
        size_str, fail_hw = f"{w * dec_s}x{h * dec_s}", (h, w)
        out_gpu = torch.device(vae.output_device).type == "cuda"
        held_out = b * record.meta["config"]["out_ch"] * (dec_s * dec_s) * h * w * 4 if out_gpu else 0

        def need_for(n):
            need, act = model.need(n, h, w, out_gpu)
            return need + held_out, act

        run_strips = (
            (lambda eng: _run_wan_decode_strips(model, vae, data, out_gpu, eng))
            if record.is_wan else (lambda eng: _run_strips(model, vae, data, out_gpu, eng))
        )
        passed = ""

    images = f"{b} image{'' if b == 1 else 's'} of {size_str}"
    beside_oom = False

    def handle_whole_oom(e, engines: bool):
        nonlocal whole, passed, beside_oom
        if not engines:
            beside_oom = True
            _ran_out(model, e)
            if not retry_whole and found is not None:
                whole, passed = False, " (whole ran out of VRAM)"
            else:
                passed = " (ran out of VRAM beside the UNet engine)"
        elif not retry_whole and found is not None:
            _ran_out(model, e)
            whole, passed = False, " (whole ran out of VRAM)"
        else:
            _reraise_oom(e)

    for engines in (False, True):
        beside_txt = "with any UNet engine evicted" if engines else "beside any UNet engine"
        model.beside = not engines
        if engines and beside_oom:
            model.use(side, whole_parts if whole else strip_parts, strips=not whole and not record.is_wan, load=False)
            model.free_all()
        if whole:
            model.use(side, whole_parts, load=False)
            engine_mod.LOGGER.clear()
            failures = model.failures()
            try:
                n, need, act, can = _fit(model, min(b, max_b), need_for, engines, lambda: model.use(side, whole_parts))
            except _BesideNoRoom:
                beside_oom, n, passed = True, 0, " (the VAE engines didn't fit beside the UNet engine)"
            except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                if not _is_oom(e, model.failures() != failures):
                    raise
                n = 0
                handle_whole_oom(e, engines)
            else:
                if not n:
                    passed = f" (whole would need {common.gib(need)}, and at most {common.gib(can)} can be freed)"
            if n:
                start = time.time()
                engine_mod.LOGGER.clear()
                failures = model.failures()
                try:
                    with _Peak() as peak:
                        out = _run_whole(model, vae, encoding, data, n)
                except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                    if _is_oom(e, model.failures() != failures):
                        handle_whole_oom(e, engines)
                    else:
                        whole, passed = False, _whole_failed(model, encoding, *fail_hw, f"{verb} {size_str}", e, found is not None)
                else:
                    if out is not None:
                        elapsed = time.time() - start
                        prec_lbl = _whole_label(record)
                        at_once = f", {n} at a time" if n < b else ""
                        did = f"; {said}" if (said := side.report()) else ""
                        logger.info(
                            f"{past} {images} on the VAE engines in {elapsed:.2f}s: whole{at_once}, in {prec_lbl}, "
                            f"{beside_txt}. {_counted(peak.held + act, need)}{did}."
                        )
                        _note_vae(encoding, "whole", precision=prec_lbl, evicted_unet=bool(engines), seconds=round(elapsed, 3), size=size_str)
                    return out
        if found is not None:
            model.use(side, strip_parts, strips=not record.is_wan, load=False)
            model.release()
            start = time.time()
            engine_mod.LOGGER.clear()
            failures = model.failures()
            try:
                result = run_strips(engines)
            except _BesideNoRoom:
                beside_oom, result = True, _NO_ROOM
            except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                if not _is_oom(e, model.failures() != failures):
                    raise
                if not engines:
                    beside_oom, result = True, _NO_ROOM
                    _ran_out(model, e)
                else:
                    _reraise_oom(e)
            if result is not _NO_ROOM:
                out, report = result
                if out is not None:
                    elapsed = time.time() - start
                    strip_lbl = (
                        _whole_label(record)
                        if record.is_wan
                        else label(dtype_name(record.strips_dtype)) + (f" scaled by 2^-{side.exponent}" if record.scaled else "")
                    )
                    did = f"; {said}" if (said := side.report()) else ""
                    logger.info(
                        f"{past} {images} on the VAE engines in {elapsed:.2f}s: in strips, in {strip_lbl}, "
                        f"{beside_txt}{passed}. {report}{did}."
                    )
                    _note_vae(encoding, "strips", precision=strip_lbl, evicted_unet=bool(engines), seconds=round(elapsed, 3), size=size_str)
                return out
    if (encoding, *fail_hw) not in model.failed:
        logger.warning(f"There's too little VRAM to {verb} {size_str} on the VAE engines{passed or ' (not even in strips)'}, so it runs on PyTorch.")
    _note_vae(encoding, "pytorch", reason=f"insufficient VRAM{passed or ' (not even in strips)'}", size=size_str)
    return None


def _whole_failed(model: VaeModel, encoding: bool, h: int, w: int, what: str, error, strips_too: bool) -> str:
    model.release()
    model.failed.add((encoding, h, w))
    then = "in strips" if strips_too else "on PyTorch"
    logger.warning(f"The VAE engines failed to {what} whole, so that size runs {then} from now on: {error}")
    return " (the engines failed to run it whole)"


_triton_softmax = None  # None: untested, False: unavailable/failed, (triton, k1, k2): ready
_triton_lock = threading.Lock()
_warming = None
_warmed_dtypes = set()


def _get_triton_softmax():
    global _triton_softmax
    if _triton_softmax is not None:
        return _triton_softmax if _triton_softmax is not False else None
    with _triton_lock:
        if _triton_softmax is not None:
            return _triton_softmax if _triton_softmax is not False else None
        try:
            import triton
            import triton.language as tl

            @triton.jit
            def _softmax_1pass(X, stride_b, stride_row, N, scale, BLOCK_N: tl.constexpr):
                row, batch = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
                base = X + batch * stride_b + row * stride_row
                cols = tl.arange(0, BLOCK_N)
                mask = cols < N
                x = tl.load(base + cols, mask=mask, other=-float("inf")).to(tl.float32) * scale
                m = tl.max(x, 0)
                p = tl.where(mask, tl.math.exp2((x - m) * 1.4426950408889634), 0.0)
                tl.store(base + cols, p / tl.sum(p, 0), mask=mask)

            @triton.jit
            def _softmax_2pass(X, stride_b, stride_row, N, scale, BLOCK_N: tl.constexpr):
                row, batch = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
                base = X + batch * stride_b + row * stride_row
                m, l = -float("inf"), 0.0
                for off in range(0, N, BLOCK_N):
                    cols = off + tl.arange(0, BLOCK_N)
                    mask = cols < N
                    x = tl.load(base + cols, mask=mask, other=-float("inf")).to(tl.float32) * scale
                    m_new = tl.maximum(m, tl.max(x, 0))
                    prev = tl.where(m > -float("inf"), l * tl.math.exp2((m - m_new) * 1.4426950408889634), 0.0)
                    l = prev + tl.sum(tl.where(mask, tl.math.exp2((x - m_new) * 1.4426950408889634), 0.0), 0)
                    m = m_new
                inv_l = 1.0 / l
                for off in range(0, N, BLOCK_N):
                    cols = off + tl.arange(0, BLOCK_N)
                    mask = cols < N
                    x = tl.load(base + cols, mask=mask, other=-float("inf")).to(tl.float32) * scale
                    tl.store(base + cols, tl.math.exp2((x - m) * 1.4426950408889634) * inv_l, mask=mask)

            _triton_softmax = (triton, _softmax_1pass, _softmax_2pass)
            return _triton_softmax
        except Exception:
            _triton_softmax = False
            return None


def is_warming() -> bool:
    t = _warming
    return t is not None and t.is_alive()


def prewarm(dtype=None):
    # Hide Triton's one-time package hash (~1.15s) and compilation of our two BLOCK_N=4096 softmax kernels behind
    # UNet sampling, ONLY when a compatible >256-channel TRT VAE engine is actually built on disk.
    global _warming
    if not torch.cuda.is_available():
        return
    try:
        dev = common.device()
    except Exception:
        return
    if dev.type != "cuda":
        return
    if dtype is None:
        try:
            from . import arch as arch_mod
            from .vae import loaded_vae

            vae = loaded_vae()
            if vae is None:
                return
            patcher = arch_mod.unet_patcher()
            arch = arch_mod.detect(patcher) if patcher is not None else None
            if arch is None:
                return
            rec = record_for(arch.id, vae, ignore_circular=True)
            if rec is None:
                return
            if int(rec.meta.get("config", {}).get("mid_channels", 0)) <= 256:
                return
            dtype = rec.dtype
        except Exception:
            return
    if dtype not in (torch.bfloat16, torch.float16):
        return
    key = (str(dev), dtype)
    with _triton_lock:
        if _triton_softmax is False or key in _warmed_dtypes:
            return
        if _warming is not None and _warming.is_alive():
            return
        t = threading.Thread(target=_prewarm, args=(dev, dtype, key), name="TensorRT VAE attention warmup", daemon=True)
        _warming = t
        t.start()


def _prewarm(device, dtype, key):
    global _warming
    try:
        kernels = _get_triton_softmax()
        if kernels is None:
            return
        _, one_pass, two_pass = kernels
        with common.on_device(device):
            scores = torch.empty(16, device=device, dtype=dtype)
            # Warm only the two BLOCK_N=4096 configs _bmm_attention actually launches (2-pass for >4096px, 1-pass for <=4096px).
            for kernel, block, warps in ((two_pass, 4096, 8), (one_pass, 4096, 8)):
                kernel.warmup(scores, 1024 * block, block, block, 1.0, BLOCK_N=block, num_warps=warps, grid=(1, 1))
    except Exception as e:
        logger.debug(f"Couldn't warm up the VAE attention's Triton kernels: {e}")
    finally:
        with _triton_lock:
            _warmed_dtypes.add(key)
            if _warming is threading.current_thread():
                _warming = None


def _await_prewarm():
    t = _warming
    if t is not None and t is not threading.current_thread():
        t.join()


def _bmm_attention(q, k, v):
    global _triton_softmax
    # Head dim 512 exceeds FlashAttention/cuDNN limits (256); chunked cuBLAS bmm + in-place Triton softmax avoids
    # a separate probs buffer (2-3x less peak VRAM), with pure PyTorch bmm+softmax fallback.
    b, c, h, w = q.shape
    n, scale = h * w, c ** -0.5
    budget = 256 << 20
    with contextlib.suppress(Exception):
        free_b = common._free_now(q.device, trim_cache=False) - common.reserve()
        budget = min(budget, max(16 << 20, free_b // 3))
    out = torch.empty((b, c, n), device=q.device, dtype=q.dtype)
    k_mat, v_mat = k.reshape(b, c, n), v.reshape(b, c, n)

    def run_chunked(mult: int, q_mat, step_fn, *, on_error=None):
        raw_q = budget // max(1, mult * b * n * q.element_size())
        q_chunk = min(1024, n, (raw_q // 64 * 64) if raw_q >= 64 else max(1, raw_q))
        tries = list(dict.fromkeys(min(q_chunk, x) for x in (q_chunk, 256, 64, 16, 4, 1)))
        for idx, qc in enumerate(tries):
            scores_buf = s = None
            try:
                scores_buf = torch.empty((b, qc, n), device=q.device, dtype=q.dtype)
                for i in range(0, n, qc):
                    j = min(i + qc, n)
                    s = scores_buf[:, :j - i]
                    torch.bmm(q_mat[:, i:j], k_mat, out=s)
                    step_fn(s, out[:, :, i:j])
                return out.reshape(b, c, h, w)
            except torch.cuda.OutOfMemoryError as e:
                scores_buf = s = None
                if idx == len(tries) - 1:
                    raise
                common.clear_traceback(e)
                torch.cuda.empty_cache()
            except Exception as e:
                scores_buf = s = None
                if on_error is None:
                    raise
                on_error(e)
                return None

    q_prescaled = False
    _await_prewarm()
    kernels = _get_triton_softmax()
    if kernels is not None:
        triton_mod, k1, k2 = kernels
        # BF16 has FP32 exponent range so scale fuses into Triton; FP16 pre-scales q in-place before bmm.
        if q.dtype == torch.bfloat16:
            q_mat, k_scale = q.reshape(b, c, n).transpose(1, 2), scale
        else:
            q.mul_(scale)
            q_prescaled = True
            q_mat, k_scale = q.reshape(b, c, n).transpose(1, 2), 1.0
        # Cap 1-pass Triton softmax at BLOCK_N<=4096 so 1024px+ shares the fast-compiling 2-pass BLOCK_N=4096 kernel
        # (avoids multi-second cold JIT of BLOCK_N=16384 while staying within ~1ms on 1024px warm decode).
        one_pass_bn = max(16, triton_mod.next_power_of_2(n)) if n <= 4096 else 0
        one_pass_nw = 8 if one_pass_bn >= 4096 else 4

        def triton_step(s, dst):
            rows = s.shape[1]
            if one_pass_bn:
                k1[(rows, b)](s, s.stride(0), s.stride(1), n, k_scale, BLOCK_N=one_pass_bn, num_warps=one_pass_nw)
            else:
                k2[(rows, b)](s, s.stride(0), s.stride(1), n, k_scale, BLOCK_N=4096, num_warps=8)
            torch.bmm(v_mat, s.transpose(1, 2), out=dst)

        def triton_failed(e):
            global _triton_softmax
            _triton_softmax = False
            logger.debug(f"Triton VAE attention softmax unavailable ({e}); falling back to PyTorch.")

        with common.on_device(q.device):
            res = run_chunked(1, q_mat, triton_step, on_error=triton_failed)
        if res is not None:
            return res

    q_scaled = (q if q_prescaled else q.mul_(scale)).reshape(b, c, n).transpose(1, 2)
    return run_chunked(2, q_scaled, lambda s, dst: torch.bmm(v_mat, s.softmax(dim=-1).transpose(1, 2), out=dst))


_sdpa_efficient_ok = None  # None: untested, True: available, False: unavailable/failed


def _sdpa_attention(q, k, v):
    global _sdpa_efficient_ok
    if _sdpa_efficient_ok is False:
        return None
    if os.environ.get("TRT_EXTENSION_VAE_SDPA", "1").lower() in ("0", "false", "no"):
        return None
    b, c, h, w = q.shape
    # CUTLASS efficient attention spills registers on head_dim > 256 (e.g. VAE mid-block c=512, where cuBLAS BMM +
    # Triton is 1.3-2.0x faster and uses less VRAM). Use CUTLASS SDPA only for c <= 256.
    if c > 256:
        return None
    n = h * w
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
    except Exception:
        _sdpa_efficient_ok = False
        return None
    q4 = k4 = v4 = None
    try:
        # CUTLASS mem-efficient attention strictly requires stride(-1) == 1 on q/k/v.
        q4 = q.reshape(b, 1, c, n).transpose(2, 3).contiguous()
        k4 = k.reshape(b, 1, c, n).transpose(2, 3).contiguous()
        v4 = v.reshape(b, 1, c, n).transpose(2, 3).contiguous()
        with common.on_device(q.device), sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            out = torch.nn.functional.scaled_dot_product_attention(q4, k4, v4)
        _sdpa_efficient_ok = True
        return out.squeeze(1).transpose(1, 2).reshape(b, c, h, w).contiguous()
    except torch.cuda.OutOfMemoryError:
        q4 = k4 = v4 = None
        return None
    except Exception as e:
        _sdpa_efficient_ok = False
        logger.debug(f"CUTLASS efficient SDPA unavailable for VAE attention ({e}); using BMM attention.")
        return None


def _attention(model: VaeModel, vae, q, k, v, encoding: bool = False):
    key = (encoding, q.shape[0], q.shape[2], q.shape[3])
    use_fast = (
        q.is_cuda and q.dtype in (torch.bfloat16, torch.float16) and k.dtype == q.dtype and v.dtype == q.dtype
        and q.ndim == 4 and q.shape == k.shape == v.shape and q.is_contiguous() and k.is_contiguous() and v.is_contiguous()
    )
    with _Peak() as peak:
        if use_fast:
            out = _sdpa_attention(q, k, v)
            if out is None:
                out = _bmm_attention(q, k, v)
        else:
            out = compat.vae_attention(vae.first_stage_model, encoding)(q, k, v)
    work = max(0, peak.held - out.numel() * out.element_size())
    if work > model.attention.get(key, 0):
        model.attention[key] = work
        model.needs = {kept: need for kept, need in model.needs.items() if kept[:4] != key}
    return out.to(model.record.dtype)


def _finish_output(vae, image, device, *, bhwc: bool = False):
    out_dev = torch.device(vae.output_device)
    if out_dev.type != "cuda" and image.is_cuda and image.dtype != torch.float32:
        need = image.numel() * (16 if bhwc else 12) + (128 << 20)
        if common._free_now(device, trim_cache=False) - common.reserve() >= need:
            with contextlib.suppress(torch.cuda.OutOfMemoryError):
                res = vae.process_output(image.float())
                if bhwc:
                    res = res.movedim(1, -1).contiguous()
                return res.to(out_dev)
    res = vae.process_output(image.to(device=out_dev, dtype=torch.float32, copy=image.device == out_dev and image.dtype == torch.float32))
    return res.movedim(1, -1) if bhwc else res


def _finish_encode_latent(vae, fsm, raw):
    out_dev = torch.device(vae.output_device)
    reg = compat.vae_regularize(fsm, raw)
    if reg.is_cuda and out_dev.type != "cuda" and is_flux2_vae(vae):
        try:
            return compat.vae_from_latent(vae, reg.float()).to(out_dev)
        except (torch.cuda.OutOfMemoryError, RuntimeError):
            pass
    return compat.vae_from_latent(vae, reg.to(out_dev).float())


def _run_whole(model: VaeModel, vae, encoding: bool, data, n: int):
    side, record = (model.encoder, model.record) if encoding else (model.decoder, model.record)
    dtype, device, wscale = record.dtype, model.load_device, record.whole_scale
    stream = torch.cuda.current_stream(device).cuda_stream
    pre_part, post_part, in_name, out_name = (ENCODE_PRE, ENCODE_POST, "image", "moments") if encoding else (PRE, POST, "latent", "image")
    pre, post = side.engine(pre_part), side.engine(post_part)
    b, buf = data.shape[0], None
    for start in range(0, b, n):
        chunk = data[start:start + n]
        inp = _scale_in(vae.process_input(chunk) if encoding else chunk, device, dtype, wscale)
        mid = pre.infer({in_name: inp}, 0, stream)
        del inp
        h = _attention(model, vae, mid.pop("q"), mid.pop("k"), mid.pop("v"), encoding=encoding)
        if wscale != 1.0:
            h = (h.float() * wscale).to(dtype)
        raw = post.infer({"x": mid.pop("x"), "attention": h}, 0, stream)[out_name]
        del h, mid
        ok_fin = torch.isfinite(raw).all()
        if encoding:
            if record.is_wan:
                out = raw[:, :record.encoder["config"]["latent_channels"]].to(vae.output_device).float()
            else:
                out = _finish_encode_latent(vae, vae.first_stage_model, raw)
        else:
            if record.is_wan:
                raw = raw.clamp(-1.0, 1.0)
            out = _finish_output(vae, raw, device, bhwc=True)
        del raw
        if not bool(ok_fin):
            del out
            if record.whole_exponent:
                raise _WholeOverflow()
            role, noun = ("encoder", "encode") if encoding else ("decoder", "decode")
            notify(f"The VAE {role} engines produced NaN/Inf values in {label(record.meta['dtype'])}, so this {noun} runs on PyTorch.")
            return None
        if start == 0 and n >= b:
            return out
        buf = _put_batch(buf, out, start, n, b, vae.output_device)
        del out
    return buf


def _plan_or_trim(model: VaeModel, planner, plan, h: int, w: int, beside: int, engines: bool):
    if plan is None:
        return _plan_strips(model, planner, h, w, beside, engines)
    if common.pooled() and common.free(model.load_device, trim=False) < common.padded(plan.vram + beside):
        common.trim()
    return plan


def _run_strips(model: VaeModel, vae, samples_in, out_gpu: bool, engines: bool):
    model.beside = not engines
    side, record = model.decoder, model.record
    dtype, sdtype, device, wscale = record.dtype, record.strips_dtype, model.load_device, record.whole_scale
    stream = torch.cuda.current_stream(device).cuda_stream
    cfg = record.meta["config"]
    decoder = strips.Decode(vae.first_stage_model, cfg["padding"], side.runner_for, sdtype, device, _copy_stream(device), model.arena, side.activations, set(side.kinds), side.scale)
    b, _, h, w = samples_in.shape
    image = cfg["out_ch"] * 64 * h * w
    beside = image * sdtype.itemsize + (image * 4 * (b + 1) if out_gpu else 0)
    before = common.padded(model.need(1, h, w, whole=False)[0])
    held = 2 * cfg["mid_channels"] * h * w * dtype.itemsize
    if before > model.obtainable(engines, at_least=before) or _settled_lazy(model, decoder, h, w, beside + held, engines) is None:
        return _NO_ROOM
    pixels = plan = None
    report = ""
    for i in range(b):
        if not _ensure_room(model, i, before, release=True):
            return _NO_ROOM
        z = _scale_in(samples_in[i:i + 1], device, dtype, wscale)
        mid = side.engine(PRE).infer({"latent": z}, 0, stream)
        del z
        x = mid.pop("x")
        attended = _attention(model, vae, mid.pop("q"), mid.pop("k"), mid.pop("v"))
        del mid
        if record.whole_exponent and not bool(torch.isfinite(x).all() & torch.isfinite(attended).all()):
            notify(f"The VAE decoder's pre engine produced NaN/Inf values in {_whole_label(record)}, so this decode runs on PyTorch.")
            return None, ""
        model.release()
        plan = _plan_or_trim(model, decoder, plan, h, w, beside, engines)
        if plan is None:
            return _NO_ROOM
        x_factor = side.scale / wscale
        if x_factor != 1.0:  # scale in FP32 before strips convert to FP16
            x = x.float() * x_factor
        if side.scale != 1.0:
            attended = attended.float() * side.scale
        inputs = [x, attended]
        del x, attended
        with _Peak() as peak:
            image_out = decoder.run(inputs, plan)
        ok_fin = torch.isfinite(image_out).all()
        if i == 0:
            report = _strips_report(plan, peak.held, plan.vram + beside)
        out = _finish_output(vae, image_out, device, bhwc=True)
        del image_out
        if not bool(ok_fin):
            del out
            if record.scaled:
                raise _Overflow()
            notify(f"The VAE decoder's strip engines produced NaN/Inf values in {label(dtype_name(sdtype))}, so this decode runs on PyTorch.")
            return None, ""
        if b == 1:
            return out, report
        pixels = _put_batch(pixels, out, i, 1, b, vae.output_device)
        del out
    return pixels, report


def _encode_strips(model: VaeModel, vae, pixels, engines: bool):
    model.beside = not engines
    side, record, device = model.encoder, model.record, model.load_device
    dtype, sdtype, wscale = record.dtype, record.strips_dtype, record.whole_scale
    stream = torch.cuda.current_stream(device).cuda_stream
    cfg, fsm = record.encoder["config"], vae.first_stage_model
    encoder = strips.Encode(fsm, cfg["padding"], side.runner_for, sdtype, device, _copy_stream(device), model.arena, side.activations, set(side.kinds), side.scale)
    b, c, h, w = pixels.shape
    mh, mw = h // 8, w // 8
    image_bytes = c * h * w * (4 + sdtype.itemsize)
    beside = cfg["mid_channels"] * mh * mw * sdtype.itemsize
    image_room, after = common.padded(image_bytes), common.padded(model.need_after_strips(mh, mw))
    can = model.obtainable(engines, at_least=max(image_room, after + beside))
    if max(image_room, after + beside) > can or _settled_lazy(model, encoder, mh, mw, beside + image_bytes, engines) is None:
        return _NO_ROOM
    norm = strips.norms_of(fsm, [strips.ATTENTION_NORM], device)[strips.ATTENTION_NORM]
    a = fsm.encoder.mid.attn_1
    convs = [(conv.weight.detach().to(device, dtype), conv.bias.detach().to(device, dtype)) for conv in (a.q, a.k, a.v)]
    samples = plan = None
    report = ""
    for i in range(b):
        if not _ensure_room(model, i, image_room, release=True):
            return _NO_ROOM
        image = vae.process_input(pixels[i:i + 1]).to(device=device, dtype=sdtype)
        plan = _plan_or_trim(model, encoder, plan, mh, mw, beside, engines)
        if plan is None:
            return _NO_ROOM
        inputs = [image]
        del image
        with _Peak() as peak:
            x, stats = encoder.run(inputs, plan)
        model.release()
        if record.scaled and not torch.isfinite(x).all():
            raise _Overflow()
        if not _ensure_room(model, i, after):
            return _NO_ROOM
        center, factor, shift = stats.affine(norm, side.scale)
        normed = ((x.float() - center) * factor + shift).to(dtype)
        q, k, v = (torch.nn.functional.conv2d(normed, weight, bias) for weight, bias in convs)
        del normed
        attended = _attention(model, vae, q, k, v, encoding=True)
        del q, k, v
        if i == 0:
            report = _strips_report(plan, peak.held, plan.vram + beside)
        x_factor = wscale / side.scale
        x = (x.float() * x_factor if x_factor != 1.0 else x).to(dtype)
        if wscale != 1.0:
            attended = (attended.float() * wscale).to(dtype)
        moments = side.engine(ENCODE_POST).infer({"x": x, "attention": attended}, 0, stream)["moments"]
        del x, attended
        ok_fin = torch.isfinite(moments).all()
        out = _finish_encode_latent(vae, fsm, moments)
        del moments
        if not bool(ok_fin):
            del out
            notify(f"The VAE encoder engines produced NaN/Inf values in {_whole_label(record)}, so this encode runs on PyTorch.")
            return None, ""
        if b == 1:
            return out, report
        samples = _put_batch(samples, out, i, 1, b, vae.output_device)
        del out
    return samples, report


def _wan_strip_slices(total: int, max_strip: int, top_halo: int, bot_halo: int, min_strip: int):
    """Yields balanced (core_lo, core_hi, in_lo, in_hi) latent-row slices for bit-exact Wan2D halo strips."""
    max_core = max(1, max_strip - top_halo - bot_halo)
    k = max(1, math.ceil(total / max_core))
    step = math.ceil(total / k)
    for a in range(0, total, step):
        b = min(total, a + step)
        lo = max(0, a - top_halo)
        hi = min(total, b + bot_halo)
        if hi - lo < min_strip and total >= min_strip:
            need = min_strip - (hi - lo)
            add_lo = min(lo, need)
            lo -= add_lo
            hi = min(total, hi + (need - add_lo))
        yield a, b, lo, hi


def _pick_wan_strip_h(total: int, max_h: int, min_h: int, top_h: int, bot_h: int, need_fn, budget: int):
    # Pick the largest strip plan in [max(min_h, top_h + bot_h + 2), max_h] whose actual max slice height fits budget.
    halo_sum = top_h + bot_h
    floor_h = max(min_h, halo_sum + 2)
    if max_h < floor_h:
        return None, 0, 0, 0
    cand = max_h
    cands = []
    while cand > floor_h:
        cands.append(cand)
        core = cand - halo_sum
        next_core = max(2, core // 2)
        cand = max(floor_h, halo_sum + next_core)
    cands.append(floor_h)
    seen = set()
    for sh in cands:
        slices = list(_wan_strip_slices(total, sh, top_h, bot_h, min_h))
        actual_h = max(hi - lo for _, _, lo, hi in slices)
        if actual_h in seen:
            continue
        seen.add(actual_h)
        need, act = need_fn(actual_h)
        if common.padded(need) <= budget:
            return slices, actual_h, need, act
    return None, 0, 0, 0


def _run_wan_decode_strips(model: VaeModel, vae, samples_in, out_gpu: bool, engines: bool):
    model.beside = not engines
    side, record, device = model.decoder, model.record, model.load_device
    dtype, wscale, s = record.dtype, record.whole_scale, record.scale
    stream = torch.cuda.current_stream(device).cuda_stream
    cfg = record.meta["config"]
    b, _, h, w = samples_in.shape
    c_mid, out_ch = cfg["mid_channels"], cfg["out_ch"]
    halo = wan_vae.decode_halo(cfg["num_res_blocks"], len(cfg["dim_mult"]))
    post_span = record.meta["shapes"][POST]["x"]
    min_h, max_h = int(post_span[0][2]), min(h, int(post_span[2][2]))
    if max_h < max(min_h, 2 * halo + 2):
        return _NO_ROOM
    pre, post = side.engine(PRE), side.engine(POST)
    held_mid = 2 * c_mid * h * w * dtype.itemsize
    held_out = b * out_ch * (s * s) * h * w * 4 if out_gpu else 0
    before = common.padded(model.need(1, h, w, whole=False)[0] + (held_out if b > 1 else 0))

    def strip_need(sh: int):
        act = post.estimate_activation_bytes(0, {"x": (1, c_mid, sh, w), "attention": (1, c_mid, sh, w)}, stream)
        io = (2 * c_mid * sh * w + out_ch * (s * s) * sh * w) * dtype.itemsize + out_ch * (s * s) * sh * w * 4
        return act + io + held_mid + held_out, act

    best_k = max(1, math.ceil(h / max(1, max_h - 2 * halo)))
    can = model.obtainable(engines, trim=False)
    slices, strip_h, s_need, s_act = _pick_wan_strip_h(h, max_h, min_h, halo, halo, strip_need, can) if before <= can else (None, 0, 0, 0)
    if (before > can or slices is None or len(slices) > best_k) and common.pooled():
        common.trim()
        can = model.obtainable(engines, trim=False)
        slices, strip_h, s_need, s_act = _pick_wan_strip_h(h, max_h, min_h, halo, halo, strip_need, can) if before <= can else (None, 0, 0, 0)
    if before > can or slices is None:
        return _NO_ROOM
    # x and attended (held_mid bytes) are already allocated before _ensure_room runs after PRE + attention.
    strip_room = common.padded(max(0, s_need - held_mid))
    pixels = None
    peak_held = 0
    for i in range(b):
        if not _ensure_room(model, i, before, release=True):
            return _NO_ROOM
        z = _scale_in(samples_in[i:i + 1], device, dtype, wscale)
        mid = pre.infer({"latent": z}, 0, stream)
        del z
        x = mid.pop("x")
        attended = _attention(model, vae, mid.pop("q"), mid.pop("k"), mid.pop("v"))
        del mid
        if not bool(torch.isfinite(x).all() & torch.isfinite(attended).all()):
            if record.whole_exponent:
                raise _WholeOverflow()
            notify(f"The VAE decoder's pre engine produced NaN/Inf values in {_whole_label(record)}, so this decode runs on PyTorch.")
            return None, ""
        if wscale != 1.0:
            attended = (attended.float() * wscale).to(dtype)
        model.release()
        if not _ensure_room(model, i, strip_room):
            return _NO_ROOM
        model.arena.get(s_act)
        if pixels is None:
            pixels = torch.empty((b, h * s, w * s, out_ch), device=vae.output_device, dtype=torch.float32)
        all_fin = None
        with _Peak() as peak:
            for a, b_row, lo, hi in slices:
                raw = post.infer(
                    {"x": x[:, :, lo:hi, :].contiguous(), "attention": attended[:, :, lo:hi, :].contiguous()},
                    0,
                    stream,
                )["image"]
                fin = torch.isfinite(raw).all()
                all_fin = fin if all_fin is None else (all_fin & fin)
                core = raw[:, :, (a - lo) * s : (b_row - lo) * s, :].clamp(-1.0, 1.0)
                pixels[i:i + 1, a * s : b_row * s, :, :] = _finish_output(vae, core, device, bhwc=True)
                del raw, core
        if all_fin is not None and not bool(all_fin):
            if record.whole_exponent:
                raise _WholeOverflow()
            notify(f"The VAE decoder engines produced NaN/Inf values in {label(record.meta['dtype'])}, so this decode runs on PyTorch.")
            return None, ""
        if i == 0:
            peak_held = peak.held + s_act
        del x, attended
    return pixels, f"{_counted(peak_held, s_need)}; {len(slices)} strips of up to {strip_h * s}px"


def _run_wan_encode_strips(model: VaeModel, vae, pixels, engines: bool):
    model.beside = not engines
    side, record, device = model.encoder, model.record, model.load_device
    dtype, wscale, s = record.dtype, record.whole_scale, record.encode_scale
    stream = torch.cuda.current_stream(device).cuda_stream
    cfg = record.encoder["config"]
    b, c, h, w = pixels.shape
    mh, mw = h // s, w // s
    c_mid, z_dim = cfg["mid_channels"], cfg["latent_channels"]
    top_h, bot_h = wan_vae.encode_halo(cfg["num_res_blocks"], len(cfg["dim_mult"]))
    pre_span = record.encoder["shapes"][ENCODE_PRE]["image"]
    min_h, max_h = int(pre_span[0][2]) // s, min(mh, int(pre_span[2][2]) // s)
    if max_h < max(min_h, top_h + bot_h + 2):
        return _NO_ROOM
    encode_pre, encode_post = side.engine(ENCODE_PRE), side.engine(ENCODE_POST)
    held_mid = 4 * c_mid * mh * mw * dtype.itemsize
    after_total = model.need_after_strips(mh, mw)
    after = common.padded(after_total)

    def strip_need(sh: int):
        act = encode_pre.estimate_activation_bytes(0, {"image": (1, c, sh * s, w)}, stream)
        io = c * sh * s * w * (dtype.itemsize + 4) + 4 * c_mid * sh * w * dtype.itemsize
        return act + io + held_mid, act

    best_k = max(1, math.ceil(mh / max(1, max_h - (top_h + bot_h))))
    can = model.obtainable(engines, trim=False)
    slices, strip_h, s_need, s_act = _pick_wan_strip_h(mh, max_h, min_h, top_h, bot_h, strip_need, can) if after <= can else (None, 0, 0, 0)
    if (after > can or slices is None or len(slices) > best_k) and common.pooled():
        common.trim()
        can = model.obtainable(engines, trim=False)
        slices, strip_h, s_need, s_act = _pick_wan_strip_h(mh, max_h, min_h, top_h, bot_h, strip_need, can) if after <= can else (None, 0, 0, 0)
    if after > can or slices is None:
        return _NO_ROOM
    strip_room = common.padded(s_need)
    # x_full/q_full/k_full/v_full (held_mid bytes) are already allocated before _ensure_room runs after ENCODE_PRE strips.
    after_extra = common.padded(max(0, after_total - held_mid))
    act_post = encode_post.estimate_activation_bytes(0, {"x": (1, c_mid, mh, mw), "attention": (1, c_mid, mh, mw)}, stream)
    samples = None
    peak_held = 0
    for i in range(b):
        if not _ensure_room(model, i, strip_room, release=True):
            return _NO_ROOM
        x_full = torch.empty((1, c_mid, mh, mw), device=device, dtype=dtype)
        q_full = torch.empty((1, c_mid, mh, mw), device=device, dtype=dtype)
        k_full = torch.empty((1, c_mid, mh, mw), device=device, dtype=dtype)
        v_full = torch.empty((1, c_mid, mh, mw), device=device, dtype=dtype)
        model.arena.get(s_act)
        with _Peak() as peak:
            for a, b_row, lo, hi in slices:
                inp = _scale_in(vae.process_input(pixels[i:i + 1, :, lo * s : hi * s, :]), device, dtype, wscale)
                mid = encode_pre.infer({"image": inp}, 0, stream)
                del inp
                sl = slice(a - lo, b_row - lo)
                x_full[:, :, a:b_row, :] = mid["x"][:, :, sl, :]
                q_full[:, :, a:b_row, :] = mid["q"][:, :, sl, :]
                k_full[:, :, a:b_row, :] = mid["k"][:, :, sl, :]
                v_full[:, :, a:b_row, :] = mid["v"][:, :, sl, :]
                del mid
        if i == 0:
            peak_held = peak.held + s_act
        model.release()
        if not torch.isfinite(x_full).all():
            if record.whole_exponent:
                raise _WholeOverflow()
            notify(f"The VAE encoder engines produced NaN/Inf values in {label(record.meta['dtype'])}, so this encode runs on PyTorch.")
            return None, ""
        if not _ensure_room(model, i, after_extra):
            return _NO_ROOM
        attended = _attention(model, vae, q_full, k_full, v_full, encoding=True)
        del q_full, k_full, v_full
        if wscale != 1.0:
            attended = (attended.float() * wscale).to(dtype)
        model.arena.get(act_post)
        moments = encode_post.infer({"x": x_full, "attention": attended}, 0, stream)["moments"]
        del x_full, attended
        if not torch.isfinite(moments).all():
            if record.whole_exponent:
                raise _WholeOverflow()
            notify(f"The VAE encoder engines produced NaN/Inf values in {_whole_label(record)}, so this encode runs on PyTorch.")
            return None, ""
        out = moments[:, :z_dim].to(vae.output_device).float()
        del moments
        if b == 1:
            return out, f"{_counted(peak_held, s_need)}; {len(slices)} strips of up to {strip_h * s}px"
        samples = _put_batch(samples, out, i, 1, b, vae.output_device)
        del out
    return samples, f"{_counted(peak_held, s_need)}; {len(slices)} strips of up to {strip_h * s}px"


def _strips_report(plan, held: int, need: int) -> str:
    parts = [_counted(held, need)]
    if plan.describe():
        parts.append(plan.describe())
    if plan.host:
        parts.append(f"{len(plan.host)} tensors held in RAM")
    return "; ".join(parts)
