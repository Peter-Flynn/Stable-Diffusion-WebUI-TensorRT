# VAE engine decode/encode dispatch: whole beside UNet -> strips in VRAM beside UNet -> whole evicting UNet ->
# strips evicting UNet (with RAM spill) -> PyTorch fallback. Engines load lazily on first use.
import contextlib
import gc
import math
import os
import threading
import time
import traceback

import torch

from . import strips, wan as wan_vae
from .. import common, compat, store
from ..engine import gpu
from ..common import logger, notify
from .records import (
    ENCODE_POST, ENCODE_PRE, ENCODER, EXPONENT, EXPONENT_MAX, EXPONENT_STEP, POST, PRE, Record, digest,
    encoder_unsupported, engine_dtype, is_decoder_weight, is_encoder_weight, is_flux2_vae, precision_label,
    record_for, scaled_bias, unsupported, weight_bytes,
)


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
        e = self._get(stage.identity, record.strip_plan(kind, encoding=self.encoding), stage.weights, stage.weights.values())
        last = self.lasts.get(stage.identity)
        if last is None or last.engine is not e.engine:
            if last is not None:
                last.unload()
            last = self.lasts[stage.identity] = e.twin()  # dedicated context for shorter last strip
        return e, last

    def runner_for(self, stage):
        return strips.EngineRunner(lambda: self.stage(stage), self.kinds[stage.kind.name]["shapes"], stage.kind)

    def _get(self, which, plan: str, weights, listed):
        from ..engine import runner as engine_mod
        from ..engine.runner import Engine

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
                        ran_out = engine_mod.is_oom(error, failures)
                        if not ran_out or attempt:
                            if model.beside and ran_out:
                                raise _BesideNoRoom() from None
                            raise
                        common.clear_traceback(error)
                        model.recovered_failures += gpu.failures() - failures
                        model.free_all()
                        if not e.loaded:
                            break
                if e.loaded:
                    self.refits, self.refit_seconds = self.refits + 1, self.refit_seconds + time.time() - start
            if e.loaded:
                return e
        start = time.time()
        room = weight_bytes(model.vae, listed, model.record.dtype, encoding=self.encoding)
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
                        self.names[which] = {n: weights[n] for n in e.weight_names if n in weights}
                    elif not model.record.is_wan:
                        state = model.vae.first_stage_model.state_dict(keep_vars=True)
                        self.names[which] = {n: n for n in e.weight_names if n in state}
                    self._refit(which, e)
                break
            except Exception as error:
                past = e.loaded
                if not attempt:
                    common.clear_traceback(error)  # drop frame refs holding failed TRT allocations
                e.unload()
                gpu.unloaded(model.owner, load.get("grew", 0))
                self.names.pop(which, None)
                self.applied.pop(which, None)
                ran_out = engine_mod.is_oom(error, failures, failed=bool(load.get("failures")))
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
        e.refit(list(names), lambda name, _dev=None: get(names[name], name))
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


class VaeModel(common.ManagedModel):
    evicted_last = False

    def __init__(self, record: Record):
        from ..engine.runner import Arena

        self.record = record
        self.owner = f"VAE engines ({os.path.basename(record.base)})"
        self.model = common.DummyModel()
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

        def get(name, canonical=None):
            if is_wan:
                return wan_vae.extract_weight(state[name], canonical or name, scale)
            t = state[name].data
            return t.float() * scale if scale != 1.0 and scaled_bias(name) else t

        return get

    def model_size(self):
        return gpu.held(self.owner)

    def model_dtype(self):
        return self.record.dtype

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
        want = None if at_least is None else max(0, at_least - spare)
        return common.obtainable(self.load_device, keep=[self], engines=engines, trim=trim, at_least=want) + spare

    def make_room(self, nbytes: int) -> int:
        free = common.make_room(nbytes, self.load_device, self._keep())
        if free < nbytes:
            self.decoder.drop(self.using)
            self.encoder.drop(self.using)
            free = common.make_room(nbytes, self.load_device, self._keep())
        return free

    def free_all(self):
        self.decoder.drop(self.using)
        self.encoder.drop(self.using)
        common.free_all(self.load_device, self._keep())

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


class _TritonFailed(Exception):
    pass


def invalidate_weights():
    _weights_keys.clear()


def _key(vae, encoder: bool = False) -> str:
    from ..engine.weights import _Same, fingerprint_tensors

    fsm = vae.first_stage_model
    known = _weights_keys.get(encoder)
    if known is not None and known[0] == _Same(fsm) and known[1] == common.generation:
        return known[2]
    state = fsm.state_dict(keep_vars=True)
    if wan_vae.is_wan_vae(vae):
        items = sorted(wan_vae.weight_map(fsm, encoding=encoder, state=state).items())
    else:
        pred = is_encoder_weight if encoder else is_decoder_weight
        items = [(n, n) for n in sorted(n for n in state if pred(n))]
    tensors, meta = [], []
    for canon, src in items:
        t = state[src].data
        tensors.append(t)
        meta.append(f"{canon} {t.dtype} {tuple(t.shape)};")
    key = fingerprint_tensors(tensors, extra_meta="".join(meta).encode())
    _weights_keys[encoder] = (_Same(fsm), common.generation, key)
    return key


def model_for(record: Record) -> VaeModel:
    model = _models.get(record.base)
    if model is None or (model.record.meta is not record.meta and model.record.meta != record.meta):
        if model is not None:
            common.unregister(model)
        model = _models[record.base] = VaeModel(record)
    return model


def release_all() -> bool:
    _await_prewarm()
    had = any(m.active or m.decoder.engines or m.encoder.engines or m.arena.memory is not None for m in _models.values())
    for model in list(_models.values()):
        common.unregister(model)
    _models.clear()
    strips.release_pinned()
    return had


def loaded_summary() -> list:
    out = []
    for model in list(_models.values()):
        dec_parts = [k[0] if isinstance(k, tuple) else str(k) for k, e in list(model.decoder.engines.items()) if e.loaded]
        enc_parts = [k[0] if isinstance(k, tuple) else str(k) for k, e in list(model.encoder.engines.items()) if e.loaded]
        vram = int(model.model_size())
        arena_mem = getattr(model.arena, "memory", None)
        arena = int(arena_mem.numel()) if arena_mem is not None else 0
        if not (dec_parts or enc_parts or vram or arena):
            continue
        out.append({
            "arch_id": model.record.meta.get("arch_id", ""),
            "precision": precision_label(model.record.dtype),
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
    # Peak allocation above start within a block; nested blocks carry outer peaks per device across reset_peak_memory_stats().
    carried = {}

    def __init__(self, device=None):
        self.device = device or common.device()
        self.idx = common.device_index(self.device)
        self.base = self.held = 0

    def __enter__(self):
        cur = max(_Peak.carried.get(self.idx, 0), torch.cuda.max_memory_allocated(self.device))
        self.base = torch.cuda.memory_allocated(self.device)
        self.outer = cur
        _Peak.carried[self.idx] = 0
        torch.cuda.reset_peak_memory_stats(self.device)
        return self

    def __exit__(self, *exc):
        peak = max(_Peak.carried.get(self.idx, 0), torch.cuda.max_memory_allocated(self.device))
        self.held = peak - self.base
        _Peak.carried[self.idx] = max(self.outer, peak)
        return False


def _counted(held: int, need: int) -> str:
    return f"Used {common.gib(held)} of VRAM ({common.gib(need)} estimated)"


_copy_streams = {}


def _copy_stream(device):
    if device not in _copy_streams:
        _copy_streams[device] = torch.cuda.Stream(device=device)
    return _copy_streams[device]


def _whole_label(record: Record) -> str:
    return precision_label(record.meta["dtype"]) + (f" scaled by 2^-{record.whole_exponent}" if record.whole_exponent else "")


def _scale_in(t, device, dtype, wscale: float):
    return (t.to(device=device, dtype=torch.float32) * wscale).to(dtype) if wscale != 1.0 else t.to(device=device, dtype=dtype)


def _put_batch(buf, out, start: int, b: int, device):
    if buf is None:
        buf = torch.empty((b,) + tuple(out.shape[1:]), device=device, dtype=out.dtype)
    buf[start:start + out.shape[0]] = out
    return buf


def _ensure_room(model: VaeModel, i: int, need: int, *, release: bool = False) -> bool:
    if i == 0:
        return not (model.make_room(need) < need and model.beside)
    if release:
        model.release()
    if common.pooled() and common.free(model.load_device, trim=False) < need:
        common.trim()
    return True


_DEFAULT_OVERFLOW = object()


def _check_finite(ok_fin, record: Record, encoding: bool, *, where: str = "engines", overflow=_DEFAULT_OVERFLOW, src=None) -> bool:
    if bool(ok_fin):
        return True
    role, noun = ("encoder", "encode") if encoding else ("decoder", "decode")
    if src is not None and not bool(torch.isfinite(src).all()):
        notify(f"The VAE {role} received NaN/Inf input, so this {noun} runs on PyTorch.")
        return False
    exc = (_WholeOverflow if record.whole_exponent else None) if overflow is _DEFAULT_OVERFLOW else overflow
    if exc is not None:
        raise exc()
    prec = _whole_label(record)
    which = f"The VAE {role}'s {where}" if where != "engines" else f"The VAE {role} engines"
    notify(f"{which} produced NaN/Inf values in {prec}, so this {noun} runs on PyTorch.")
    return False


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
    from ..runtime import diagnostics

    diagnostics.record_vae_event("encode" if encoding else "decode", mode, precision=precision, evicted_unet=evicted_unet, seconds=seconds, reason=reason, size=size)


def _start(vae, record: Record, encoding: bool, size: tuple, whole: bool, found, data):
    model = model_for(record)
    whole = whole and (encoding, *size) not in model.failed
    if not whole and found is None:
        _note_vae(encoding, "pytorch", reason="previously failed at this size")
        return None
    side = model.encoder if encoding else model.decoder
    return _run_with_retries(model, side, encoding, vae, _key(vae, encoder=encoding), size, whole, found, lambda w_, f_, a_: _dispatch(model, vae, encoding, data, w_, f_, a_))


def decode(vae, samples_in):
    from .. import arch as arch_mod

    if (why_unsup := unsupported(vae)):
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
        elif samples_in.ndim != 4 or not wan_vae.accepts_4d(vae.first_stage_model):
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
        s = record.scale
        _note_vae(False, "pytorch", reason="size not covered", size=f"{w * s}x{h * s}")
        return None
    dtype = engine_dtype(vae)
    if not record.matches_dtype(dtype) and record.base not in _told:
        _told.add(record.base)
        logger.info(
            f"The VAE engines were built in {precision_label(record.dtype)}, and would now be built in "
            f"{precision_label(dtype)}. Building again in the TensorRT tab matches them."
        )
    out = _start(vae, record, False, (h, w), whole, found, samples_in)
    return out.unsqueeze(1) if (out is not None and was_5d) else out


def encode(vae, pixel_samples):
    from .. import arch as arch_mod

    if (why_unsup := unsupported(vae) or encoder_unsupported(vae)):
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
            elif not wan_vae.accepts_4d(vae.first_stage_model):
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
    enc_s = record.encode_scale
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


def _run_with_retries(model: VaeModel, side: _Side, encoding: bool, vae, key: str, size: tuple, whole: bool, found, fn):
    from ..engine.runner import profile_report

    noun, role, verb = ("encode", "encoder", "encoding") if encoding else ("decode", "decoder", "decoding")
    model.vae, side.key = vae, key
    again = True
    try:
        while True:
            overflowed_whole = model.record.whole_exponent and (encoding, side.key) in _whole_overflowed
            if whole and ((encoding, *size) in model.failed or overflowed_whole):
                whole = False
            if found is not None and model.record.is_wan and overflowed_whole:
                found = None
            if found is not None and not model.record.is_wan and model.record.scaled and _exponents.get(side.key, EXPONENT) is None:
                found = None
            if not whole and found is None:
                _note_vae(encoding, "pytorch", reason="overflow or failed whole")
                return None
            try:
                with torch.inference_mode():
                    return fn(whole, found, again)
            except _WholeOverflow:
                model.release()
                _whole_overflowed.add((encoding, side.key))
                whole = False
                if model.record.is_wan:
                    found = None
                elif found is not None and model.record.scaled and _exponents.get(side.key, EXPONENT) == EXPONENT:
                    # Whole already ran at 2^-EXPONENT and overflowed; skip repeating that scale in strips.
                    _exponents[side.key] = EXPONENT + EXPONENT_STEP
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
                    _note_vae(encoding, "pytorch", reason="out of VRAM")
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
    from ..engine import runner as engine_mod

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
            return need + (held_out if n < b else 0), act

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
            passed = " (ran out of VRAM beside the UNet engine)"
        elif (not retry_whole or beside_oom) and found is not None:
            _ran_out(model, e)
            whole, passed = False, " (whole ran out of VRAM)"
        else:
            _reraise_oom(e)

    for engines in ((False, True) if retry_whole else (True,)):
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
                if not engine_mod.is_oom(e, failed=model.failures() != failures):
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
                    if engine_mod.is_oom(e, failed=model.failures() != failures):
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
                    else:
                        _note_vae(encoding, "pytorch", reason="NaN/Inf", size=size_str)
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
                if not engine_mod.is_oom(e, failed=model.failures() != failures):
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
                        else precision_label(record.dtype) + (f" scaled by 2^-{side.exponent}" if record.scaled else "")
                    )
                    did = f"; {said}" if (said := side.report()) else ""
                    logger.info(
                        f"{past} {images} on the VAE engines in {elapsed:.2f}s: in strips, in {strip_lbl}, "
                        f"{beside_txt}{passed}. {report}{did}."
                    )
                    _note_vae(encoding, "strips", precision=strip_lbl, evicted_unet=bool(engines), seconds=round(elapsed, 3), size=size_str)
                else:
                    _note_vae(encoding, "pytorch", reason="NaN/Inf", size=size_str)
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


_LOG2E = 1.4426950408889634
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
            def _softmax_1pass(X, stride_b, stride_row, N, scale_log2, BLOCK_N: tl.constexpr):
                row, batch = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
                base = X + batch * stride_b + row * stride_row
                cols = tl.arange(0, BLOCK_N)
                mask = cols < N
                x = tl.load(base + cols, mask=mask, other=-float("inf")).to(tl.float32) * scale_log2
                m = tl.max(x, 0)
                p = tl.where(mask, tl.math.exp2(x - m), 0.0)
                tl.store(base + cols, p / tl.sum(p, 0), mask=mask)

            # Normalizes each K-block's probabilities to sum to 1 so FP16 V @ P^T stays bounded by max|V| (zero overflow).
            @triton.jit
            def _online_softmax_block(
                S, stride_b, stride_row, M, L, Alpha, Beta, ml_sb, N, scale_log2,
                IS_FIRST: tl.constexpr, BLOCK_N: tl.constexpr,
            ):
                row, batch = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
                base = S + batch * stride_b + row * stride_row
                cols = tl.arange(0, BLOCK_N)
                mask = cols < N
                x = tl.load(base + cols, mask=mask, other=-float("inf")).to(tl.float32) * scale_log2
                m_cur = tl.max(x, 0)
                p_raw = tl.math.exp2(x - m_cur)
                l_cur = tl.sum(tl.where(mask, p_raw, 0.0), 0)
                tl.store(base + cols, (p_raw / l_cur).to(S.dtype.element_ty), mask=mask)
                ml_idx = batch * ml_sb + row
                if IS_FIRST:
                    tl.store(M + ml_idx, m_cur)
                    tl.store(L + ml_idx, l_cur)
                    tl.store(Beta + ml_idx, l_cur)
                else:
                    m_old = tl.load(M + ml_idx)
                    l_old = tl.load(L + ml_idx)
                    m_new = tl.maximum(m_old, m_cur)
                    alpha = tl.math.exp2(m_old - m_new)
                    beta = l_cur * tl.math.exp2(m_cur - m_new)
                    tl.store(M + ml_idx, m_new)
                    tl.store(L + ml_idx, l_old * alpha + beta)
                    tl.store(Alpha + ml_idx, alpha)
                    tl.store(Beta + ml_idx, beta)

            @triton.jit
            def _acc_update(
                Acc, Tmp, Alpha, Beta, sb, sc, sr, ml_sb, R,
                IS_FIRST: tl.constexpr, IS_LAST: tl.constexpr,
                L, Out, osb, osc, osr, BLOCK_R: tl.constexpr,
            ):
                pid_r = tl.program_id(0).to(tl.int64)
                pid_c = tl.program_id(1).to(tl.int64)
                pid_b = tl.program_id(2).to(tl.int64)
                offs_r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
                mask = offs_r < R
                idx = pid_b * sb + pid_c * sc + offs_r * sr
                ml_idx = pid_b * ml_sb + offs_r
                tmp = tl.load(Tmp + idx, mask=mask, other=0.0).to(tl.float32)
                beta = tl.load(Beta + ml_idx, mask=mask, other=1.0)
                if IS_FIRST:
                    acc = tmp * beta
                else:
                    acc = tl.load(Acc + idx, mask=mask, other=0.0) * tl.load(Alpha + ml_idx, mask=mask, other=1.0) + tmp * beta
                if IS_LAST:
                    oidx = pid_b * osb + pid_c * osc + offs_r * osr
                    tl.store(Out + oidx, (acc / tl.load(L + ml_idx, mask=mask, other=1.0)).to(Out.dtype.element_ty), mask=mask)
                else:
                    tl.store(Acc + idx, acc, mask=mask)

            _triton_softmax = (triton, _softmax_1pass, _online_softmax_block, _acc_update)
            return _triton_softmax
        except Exception:
            _triton_softmax = False
            return None


def is_warming() -> bool:
    t = _warming
    return t is not None and t.is_alive()


def prewarm(dtype=None):
    # Hide Triton's one-time package hash (~1.15s) and compilation of our VAE attention kernels behind
    # UNet sampling, ONLY when a compatible TRT VAE engine is actually built on disk.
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
            from .. import arch as arch_mod
            from .records import loaded_vae

            vae = loaded_vae()
            if vae is None or unsupported(vae):
                return
            arch = arch_mod.detect()
            if arch is None or getattr(arch, "kind", None) == "pid":
                return
            rec = record_for(arch.id, vae, ignore_circular=True)
            if rec is None:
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
        _, one_pass, online_sm, acc_upd = kernels
        with common.on_device(device):
            scores = torch.empty(16, device=device, dtype=dtype)
            f32 = torch.empty(16, device=device, dtype=torch.float32)
            one_pass.warmup(scores, 1024 * 4096, 4096, 4096, 1.0, BLOCK_N=4096, num_warps=8, grid=(1, 1))
            for is_first in (True, False):
                online_sm.warmup(scores, 2048 * 4096, 4096, f32, f32, f32, f32, 2048, 4096, 1.0, IS_FIRST=is_first, BLOCK_N=4096, num_warps=8, grid=(1, 1))
            for is_first, is_last in ((True, False), (False, False), (False, True)):
                acc_upd.warmup(f32, scores, f32, f32, 512 * 2048, 2048, 1, 2048, 2048, IS_FIRST=is_first, IS_LAST=is_last, L=f32, Out=scores, osb=512 * 2048, osc=2048, osr=1, BLOCK_R=256, num_warps=4, grid=(1, 1, 1))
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
    # Head dim >= 384 exceeds FlashAttention/cuDNN limits (256). For N > 4096, tile K/V in 4096-col L2-resident blocks
    # with 1-pass Triton online softmax + cuBLAS bmm (avoids streaming N*N scores through HBM); <=4096 uses 1-pass.
    b, c, h, w = q.shape
    n, scale = h * w, c ** -0.5
    budget = 256 << 20
    with contextlib.suppress(Exception):
        budget = min(budget, max(16 << 20, common.free(q.device, trim=False) // 3))
    out = torch.empty((b, c, n), device=q.device, dtype=q.dtype)
    k_mat, v_mat = k.reshape(b, c, n), v.reshape(b, c, n)

    def run_chunked(mult: int, q_mat, step_fn):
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
            except _TritonFailed:
                scores_buf = s = None
                return None

    def _disable_triton(e):
        global _triton_softmax
        with _triton_lock:
            _triton_softmax = False
        logger.debug(f"Triton VAE attention softmax unavailable ({e}); falling back to PyTorch.")
        raise _TritonFailed() from None

    q_prescaled = False
    _await_prewarm()
    kernels = _get_triton_softmax()
    if kernels is not None:
        triton_mod, k1, online_sm, acc_upd = kernels
        # BF16 has FP32 exponent range so scale fuses into Triton; FP16 pre-scales q in-place before bmm.
        if q.dtype == torch.bfloat16:
            q_mat, k_scale_log2 = q.reshape(b, c, n).transpose(1, 2), scale * _LOG2E
        else:
            q.mul_(scale)
            q_prescaled = True
            q_mat, k_scale_log2 = q.reshape(b, c, n).transpose(1, 2), _LOG2E

        if n <= 4096:
            one_pass_bn = max(16, triton_mod.next_power_of_2(n))
            one_pass_nw = 8 if one_pass_bn >= 4096 else 4

            def triton_1pass(s, dst):
                try:
                    k1[(s.shape[1], b)](s, s.stride(0), s.stride(1), n, k_scale_log2, BLOCK_N=one_pass_bn, num_warps=one_pass_nw)
                except torch.cuda.OutOfMemoryError:
                    raise
                except Exception as e:
                    _disable_triton(e)
                torch.bmm(v_mat, s.transpose(1, 2), out=dst)

            with common.on_device(q.device):
                res = run_chunked(1, q_mat, triton_1pass)
            if res is not None:
                return res
        else:
            kc = 4096
            row_bytes = b * (kc * q.element_size() + c * (4 + q.element_size()) + 16)
            raw_q = budget // max(1, row_bytes)
            q_chunk = min(2048, n, (raw_q // 64 * 64) if raw_q >= 64 else max(1, raw_q))
            tries = list(dict.fromkeys(min(q_chunk, x) for x in (q_chunk, 1024, 512, 256, 64, 16, 4, 1)))
            n_kblocks = (n + kc - 1) // kc
            res = None
            with common.on_device(q.device):
                for idx, qc in enumerate(tries):
                    s_buf = acc_buf = tmp_buf = m_buf = l_buf = alpha_buf = beta_buf = None
                    try:
                        s_buf = torch.empty((b, qc, kc), device=q.device, dtype=q.dtype)
                        acc_buf = torch.empty((b, c, qc), device=q.device, dtype=torch.float32)
                        tmp_buf = torch.empty((b, c, qc), device=q.device, dtype=q.dtype)
                        m_buf = torch.empty((b, qc), device=q.device, dtype=torch.float32)
                        l_buf = torch.empty((b, qc), device=q.device, dtype=torch.float32)
                        alpha_buf = torch.empty((b, qc), device=q.device, dtype=torch.float32)
                        beta_buf = torch.empty((b, qc), device=q.device, dtype=torch.float32)
                        for i in range(0, n, qc):
                            j = min(i + qc, n)
                            rows = j - i
                            qi, oi = q_mat[:, i:j], out[:, :, i:j]
                            acc, tmp = acc_buf[:, :, :rows], tmp_buf[:, :, :rows]
                            grid_acc = (triton_mod.cdiv(rows, 256), c, b)
                            for bi_k, k0 in enumerate(range(0, n, kc)):
                                k1_end = min(k0 + kc, n)
                                cols = k1_end - k0
                                s = s_buf[:, :rows, :cols]
                                torch.bmm(qi, k_mat[:, :, k0:k1_end], out=s)
                                is_first = bi_k == 0
                                is_last = bi_k == n_kblocks - 1
                                try:
                                    online_sm[(rows, b)](
                                        s, s.stride(0), s.stride(1),
                                        m_buf, l_buf, alpha_buf, beta_buf, m_buf.stride(0),
                                        cols, k_scale_log2,
                                        IS_FIRST=is_first, BLOCK_N=kc, num_warps=8,
                                    )
                                except torch.cuda.OutOfMemoryError:
                                    raise
                                except Exception as e:
                                    _disable_triton(e)
                                torch.bmm(v_mat[:, :, k0:k1_end], s.transpose(1, 2), out=tmp)
                                try:
                                    acc_upd[grid_acc](
                                        acc, tmp, alpha_buf, beta_buf,
                                        acc.stride(0), acc.stride(1), acc.stride(2), alpha_buf.stride(0),
                                        rows,
                                        IS_FIRST=is_first, IS_LAST=is_last, L=l_buf, Out=oi,
                                        osb=oi.stride(0), osc=oi.stride(1), osr=oi.stride(2),
                                        BLOCK_R=256, num_warps=4,
                                    )
                                except torch.cuda.OutOfMemoryError:
                                    raise
                                except Exception as e:
                                    _disable_triton(e)
                        res = out.reshape(b, c, h, w)
                        break
                    except torch.cuda.OutOfMemoryError as e:
                        s_buf = acc_buf = tmp_buf = m_buf = l_buf = alpha_buf = beta_buf = None
                        if idx == len(tries) - 1:
                            raise
                        common.clear_traceback(e)
                        torch.cuda.empty_cache()
                    except _TritonFailed:
                        s_buf = acc_buf = tmp_buf = m_buf = l_buf = alpha_buf = beta_buf = None
                        break
            if res is not None:
                return res

    q_scaled = (q if q_prescaled else q.mul_(scale)).reshape(b, c, n).transpose(1, 2)
    return run_chunked(2, q_scaled, lambda s, dst: torch.bmm(v_mat, s.softmax(dim=-1).transpose(1, 2), out=dst))


def _attention(model: VaeModel, vae, q, k, v, encoding: bool = False, out_scale: float = 1.0):
    key = (encoding, q.shape[0], q.shape[2], q.shape[3])
    use_fast = (
        q.is_cuda and q.dtype in (torch.bfloat16, torch.float16) and k.dtype == q.dtype and v.dtype == q.dtype
        and q.ndim == 4 and q.shape == k.shape == v.shape and q.is_contiguous() and k.is_contiguous() and v.is_contiguous()
    )
    with _Peak() as peak:
        out = _bmm_attention(q, k, v) if use_fast else compat.vae_attention(vae.first_stage_model, encoding)(q, k, v)
    work = max(0, peak.held - out.numel() * out.element_size())
    if work > model.attention.get(key, 0):
        model.attention[key] = work
        model.needs = {kept: need for kept, need in model.needs.items() if kept[:4] != key}
    return (out.float() * out_scale).to(model.record.dtype) if out_scale != 1.0 else out.to(model.record.dtype)


_FINISH_CHUNK_BYTES = 16 << 20


def _hint_hugepage(t: torch.Tensor):
    if not os.name == "posix" or not t.is_cpu:
        return
    with contextlib.suppress(Exception):
        from ..engine import refits

        if not hasattr(refits._libc(), "madvise"):
            return
        ptr, nbytes, page = t.data_ptr(), t.numel() * t.element_size(), refits.PAGE
        start = (ptr + page - 1) & ~(page - 1)
        end = (ptr + nbytes) & ~(page - 1)
        if end > start:
            refits._libc().madvise(start, end - start, refits._MADV_HUGEPAGE)


def _finish_output_pipelined(vae, image, device, out_dev, out):
    # Double-buffered pinned D2H + 2-thread CPU copy overlaps GPU process_output/PCIe DMA with Linux page-fault+memcpy
    # while bounding GPU temp VRAM to one ~16 MiB chunk (~5.6x faster at 2048x2944: 56 ms -> 10 ms).
    b, c, h, w = image.shape
    row_bytes = b * w * c * 4
    total_bytes = h * row_bytes
    chunk_rows = min(h, max(1, _FINISH_CHUNK_BYTES // max(1, row_bytes)))
    chunk_elems = b * chunk_rows * w * c
    need = chunk_elems * (12 if image.dtype == torch.float32 else 16) + (64 << 20)
    if common.free(device, at_least=need) < need:
        return None
    slot_bytes = chunk_elems * 4
    n_slots = 2 if chunk_rows < h else 1
    slab = strips._host_slab(n_slots * slot_bytes)
    if strips._pinned.get("kind") == "pageable":
        return None
    if out is not None:
        if tuple(out.shape) != (b, h, w, c) or out.dtype != torch.float32:
            return None
        dst = out
    else:
        dst = torch.empty((b, h, w, c), device=out_dev, dtype=torch.float32)
        if total_bytes >= (8 << 20):
            _hint_hugepage(dst)
    slots = [slab[i * slot_bytes : (i + 1) * slot_bytes].view(torch.float32) for i in range(n_slots)]
    chunks = [(r0, min(r0 + chunk_rows, h)) for r0 in range(0, h, chunk_rows)]
    compute_stream = torch.cuda.current_stream(device)
    copy_stream = _copy_stream(device)
    pool = None
    if total_bytes >= (16 << 20):
        from ..engine import refits

        pool = refits._work_pool()
    events = [None, None]
    prev_fut = None

    def launch(k: int) -> bool:
        r0, r1 = chunks[k]
        nr = r1 - r0
        slot = k & 1 if n_slots > 1 else 0
        g = vae.process_output(image[:, :, r0:r1, :].float()).movedim(1, -1).contiguous()
        if k == 0 and (tuple(g.shape) != (b, nr, w, c) or g.dtype != torch.float32):
            return False
        pin = slots[slot][: b * nr * w * c].view(b, nr, w, c)
        ev_g = torch.cuda.Event()
        ev_g.record(compute_stream)
        with torch.cuda.stream(copy_stream):
            copy_stream.wait_event(ev_g)
            pin.copy_(g, non_blocking=True)
            g.record_stream(copy_stream)
            ev_d = torch.cuda.Event()
            ev_d.record(copy_stream)
        events[slot] = (ev_d, pin, r0, r1)
        return True

    in_inf = torch.is_inference_mode_enabled()

    def _copy_worker(pin_t, base: int, end: int):
        with torch.inference_mode(in_inf):
            dst[:, base:end].copy_(pin_t[:, : end - base])

    ok = False
    try:
        if not launch(0):
            return None
        for k in range(len(chunks)):
            slot = k & 1 if n_slots > 1 else 0
            ev_d, pin, r0, r1 = events[slot]
            ev_d.synchronize()
            if prev_fut is not None:
                prev_fut.result()
                prev_fut = None
            if k + 1 < len(chunks):
                launch(k + 1)
            nr = r1 - r0
            if pool is not None and nr >= 2:
                mid = nr // 2
                prev_fut = pool.submit(_copy_worker, pin, r0, r0 + mid)
                dst[:, r0 + mid : r1].copy_(pin[:, mid:nr])
            else:
                dst[:, r0:r1].copy_(pin)
        if prev_fut is not None:
            prev_fut.result()
            prev_fut = None
        ok = True
        return dst
    finally:
        if prev_fut is not None:
            with contextlib.suppress(Exception):
                prev_fut.result()
        if not ok:
            with contextlib.suppress(Exception):
                copy_stream.synchronize()


def _finish_output(vae, image, device, *, out=None):
    out_dev = torch.device(vae.output_device)
    if out_dev.type == "cpu" and image.is_cuda and image.ndim == 4 and image.numel() * 4 >= (4 << 20):
        with contextlib.suppress(torch.cuda.OutOfMemoryError):
            piped = _finish_output_pipelined(vae, image, device, out_dev, out)
            if piped is not None:
                return piped
    if out_dev.type != "cuda" and image.is_cuda:
        need = image.numel() * (12 if image.dtype == torch.float32 else 16) + (128 << 20)
        if common.free(device, at_least=need) >= need:
            with contextlib.suppress(torch.cuda.OutOfMemoryError):
                gpu_out = vae.process_output(image.float()).movedim(1, -1).contiguous()
                if out is not None:
                    out.copy_(gpu_out)
                    return out
                return gpu_out.to(out_dev)
    res = vae.process_output(image.to(device=out_dev, dtype=torch.float32)).movedim(1, -1)
    if out is not None:
        out.copy_(res)
        return out
    return res


def _finish_encode_latent(vae, fsm, raw):
    out_dev = torch.device(vae.output_device)
    reg = compat.vae_regularize(fsm, raw)
    if reg.is_cuda and out_dev.type != "cuda" and is_flux2_vae(vae):
        with contextlib.suppress(torch.cuda.OutOfMemoryError, RuntimeError):
            return compat.vae_from_latent(vae, reg.float()).to(out_dev)
    return compat.vae_from_latent(vae, reg.to(out_dev).float())


def _encode_in_pipelined(vae, chunk, device, dtype, wscale: float):
    b, c, h, w = chunk.shape
    bhwc = chunk.movedim(1, -1)
    if not bhwc.is_contiguous():
        return None
    elem_bytes = chunk.element_size()
    row_bytes = b * w * c * elem_bytes
    chunk_rows = min(h, max(1, _FINISH_CHUNK_BYTES // max(1, row_bytes)))
    slot_bytes = b * chunk_rows * w * c * elem_bytes
    n_slots = 2 if chunk_rows < h else 1
    slab = strips._host_slab(n_slots * slot_bytes)
    if strips._pinned.get("kind") == "pageable":
        return None
    slots = [slab[i * slot_bytes : (i + 1) * slot_bytes].view(chunk.dtype) for i in range(n_slots)]
    dst = torch.empty((b, c, h, w), device=device, dtype=dtype)
    copy_stream = _copy_stream(device)
    compute_stream = torch.cuda.current_stream(device)
    g_bufs = [torch.empty((b, chunk_rows, w, c), device=device, dtype=chunk.dtype) for _ in range(n_slots)]
    ev_h2d = [None, None]
    ev_used = [None, None]
    try:
        for k, r0 in enumerate(range(0, h, chunk_rows)):
            r1 = min(r0 + chunk_rows, h)
            nr = r1 - r0
            slot = k & 1 if n_slots > 1 else 0
            if ev_h2d[slot] is not None:
                ev_h2d[slot].synchronize()
            pin = slots[slot][: b * nr * w * c].view(b, nr, w, c)
            pin.copy_(bhwc[:, r0:r1])
            g_tmp = g_bufs[slot][:, :nr]
            with torch.cuda.stream(copy_stream):
                if ev_used[slot] is not None:
                    copy_stream.wait_event(ev_used[slot])
                g_tmp.copy_(pin, non_blocking=True)
                ev = torch.cuda.Event()
                ev.record(copy_stream)
                ev_h2d[slot] = ev
            compute_stream.wait_event(ev)
            p_gpu = vae.process_input(g_tmp.movedim(-1, 1))
            if k == 0 and (tuple(p_gpu.shape) != (b, c, nr, w) or not p_gpu.is_cuda):
                return None
            if wscale != 1.0:
                p_gpu = p_gpu.float() * wscale
            dst[:, :, r0:r1, :].copy_(p_gpu.to(dtype))
            ev_u = torch.cuda.Event()
            ev_u.record(compute_stream)
            ev_used[slot] = ev_u
        return dst
    finally:
        # Drain copy_stream reads of strips._host_slab before callers (e.g. _encode_strips) reuse the shared slab.
        for ev in ev_h2d:
            if ev is not None:
                with contextlib.suppress(Exception):
                    ev.synchronize()


def _encode_in(vae, chunk, device, dtype, wscale: float):
    if device.type == "cuda" and chunk.is_cpu and chunk.ndim == 4 and chunk.numel() * chunk.element_size() >= (1 << 20):
        with contextlib.suppress(torch.cuda.OutOfMemoryError, RuntimeError, TypeError):
            piped = _encode_in_pipelined(vae, chunk, device, dtype, wscale)
            if piped is not None:
                return piped
    if device.type == "cuda" and chunk.is_cuda:
        with contextlib.suppress(RuntimeError, TypeError):
            p = vae.process_input(chunk)
            return (p.float() * wscale).to(dtype) if wscale != 1.0 else p.to(dtype)
    return _scale_in(vae.process_input(chunk), device, dtype, wscale)


def _run_whole(model: VaeModel, vae, encoding: bool, data, n: int):
    side, record = (model.encoder, model.record) if encoding else (model.decoder, model.record)
    dtype, device, wscale = record.dtype, model.load_device, record.whole_scale
    stream = torch.cuda.current_stream(device).cuda_stream
    pre_part, post_part, in_name, out_name = (ENCODE_PRE, ENCODE_POST, "image", "moments") if encoding else (PRE, POST, "latent", "image")
    pre, post = side.engine(pre_part), side.engine(post_part)
    b, buf = data.shape[0], None
    for start in range(0, b, n):
        chunk = data[start:start + n]
        inp = _encode_in(vae, chunk, device, dtype, wscale) if encoding else _scale_in(chunk, device, dtype, wscale)
        mid = pre.infer({in_name: inp}, 0, stream)
        del inp
        h = _attention(model, vae, mid.pop("q"), mid.pop("k"), mid.pop("v"), encoding=encoding, out_scale=wscale)
        raw = post.infer({"x": mid.pop("x"), "attention": h}, 0, stream)[out_name]
        del h, mid
        ok_fin = torch.isfinite(raw).all()
        if start + n >= b:
            model.release()
        if encoding:
            if record.is_wan:
                out = raw[:, :record.encoder["config"]["latent_channels"]].to(vae.output_device).float()
            else:
                out = _finish_encode_latent(vae, vae.first_stage_model, raw)
        else:
            if record.is_wan:
                raw.clamp_(-1.0, 1.0)
            out = _finish_output(vae, raw, device)
        del raw
        if not _check_finite(ok_fin, record, encoding, src=chunk):
            del out
            return None
        if start == 0 and n >= b:
            return out
        buf = _put_batch(buf, out, start, b, vae.output_device)
        del out
    return buf


def _decode_pre(model: VaeModel, vae, pre, z_chunk, stream, out_scale: float, *, overflow=_DEFAULT_OVERFLOW):
    record, device = model.record, model.load_device
    z = _scale_in(z_chunk, device, record.dtype, record.whole_scale)
    mid = pre.infer({"latent": z}, 0, stream)
    del z
    x, q, k, v = mid.pop("x"), mid.pop("q"), mid.pop("k"), mid.pop("v")
    del mid
    model.release()  # free PRE activation arena before mid-block attention allocates scores/output
    attended = _attention(model, vae, q, k, v, out_scale=out_scale)
    del q, k, v
    if not _check_finite(torch.isfinite(x).all() & torch.isfinite(attended).all(), record, False, where="pre engine", overflow=overflow, src=z_chunk):
        return None
    return x, attended


def _plan_or_trim(model: VaeModel, planner, plan, h: int, w: int, beside: int, engines: bool):
    if plan is None:
        return _plan_strips(model, planner, h, w, beside, engines)
    if common.pooled() and common.free(model.load_device, trim=False) < common.padded(plan.vram + beside):
        common.trim()
    return plan


def _run_strips(model: VaeModel, vae, samples_in, out_gpu: bool, engines: bool):
    model.beside = not engines
    side, record = model.decoder, model.record
    dtype, device, wscale = record.dtype, model.load_device, record.whole_scale
    stream = torch.cuda.current_stream(device).cuda_stream
    cfg = record.meta["config"]
    decoder = strips.Decode(
        vae.first_stage_model, cfg["padding"], side.runner_for, dtype, device, _copy_stream(device),
        model.arena, side.activations, set(side.kinds), side.scale, out_device=vae.output_device,
    )
    b, _, h, w = samples_in.shape
    image = cfg["out_ch"] * 64 * h * w
    beside = image * dtype.itemsize + (image * 4 * (1 if b == 1 else b + 1) if out_gpu else 0)
    before = common.padded(model.need(1, h, w, whole=False)[0])
    held = 2 * cfg["mid_channels"] * h * w * dtype.itemsize
    if before > model.obtainable(engines, at_least=before) or _settled_lazy(model, decoder, h, w, beside + held, engines) is None:
        return _NO_ROOM
    pixels = plan = None
    report = ""
    for i in range(b):
        if not _ensure_room(model, i, before, release=True):
            return _NO_ROOM
        pre_out = _decode_pre(model, vae, side.engine(PRE), samples_in[i:i + 1], stream, side.scale, overflow=None)
        if pre_out is None:
            return None, ""
        x, attended = pre_out
        plan = _plan_or_trim(model, decoder, plan, h, w, beside, engines)
        if plan is None:
            return _NO_ROOM
        x_factor = side.scale / wscale
        if x_factor != 1.0:
            x = (x.float() * x_factor).to(dtype)
        inputs = [x, attended]
        del x, attended
        with _Peak() as peak:
            image_out = decoder.run(inputs, plan)
        ok_fin = torch.isfinite(image_out).all()
        if i == 0:
            report = _strips_report(plan, peak.held, plan.vram + beside)
        out = _finish_output(vae, image_out, device)
        del image_out
        if not _check_finite(ok_fin, record, False, where="strip engines", overflow=_Overflow if record.scaled else None, src=samples_in[i:i + 1]):
            del out
            return None, ""
        if b == 1:
            return out, report
        pixels = _put_batch(pixels, out, i, b, vae.output_device)
        del out
    return pixels, report


def _encode_strips(model: VaeModel, vae, pixels, engines: bool):
    model.beside = not engines
    side, record, device = model.encoder, model.record, model.load_device
    dtype, wscale = record.dtype, record.whole_scale
    stream = torch.cuda.current_stream(device).cuda_stream
    cfg, fsm = record.encoder["config"], vae.first_stage_model
    encoder = strips.Encode(fsm, cfg["padding"], side.runner_for, dtype, device, _copy_stream(device), model.arena, side.activations, set(side.kinds), side.scale)
    b, c, h, w = pixels.shape
    mh, mw = h // 8, w // 8
    image_bytes = c * h * w * (4 + dtype.itemsize)
    beside = cfg["mid_channels"] * mh * mw * dtype.itemsize
    image_room, after = common.padded(image_bytes), common.padded(model.need_after_strips(mh, mw))
    can = model.obtainable(engines, at_least=max(image_room, after + beside))
    if max(image_room, after + beside) > can or _settled_lazy(model, encoder, mh, mw, beside + image_bytes, engines) is None:
        return _NO_ROOM
    a = fsm.encoder.mid.attn_1
    norm = strips.norm_params(a.norm, device)
    convs = [(conv.weight.detach().to(device, dtype), conv.bias.detach().to(device, dtype)) for conv in (a.q, a.k, a.v)]
    samples = plan = None
    report = ""
    for i in range(b):
        if not _ensure_room(model, i, image_room, release=True):
            return _NO_ROOM
        image = _encode_in(vae, pixels[i:i + 1], device, dtype, 1.0)
        plan = _plan_or_trim(model, encoder, plan, mh, mw, beside, engines)
        if plan is None:
            return _NO_ROOM
        inputs = [image]
        del image
        with _Peak() as peak:
            x, stats = encoder.run(inputs, plan)
        model.release()
        if not _check_finite(torch.isfinite(x).all(), record, True, where="strip engines", overflow=_Overflow if record.scaled else None, src=pixels[i:i + 1]):
            return None, ""
        if not _ensure_room(model, i, after):
            return _NO_ROOM
        center, factor, shift = stats.affine(norm, side.scale)
        normed = ((x.float() - center) * factor + shift).to(dtype)
        q, k, v = (torch.nn.functional.conv2d(normed, weight, bias) for weight, bias in convs)
        del normed
        attended = _attention(model, vae, q, k, v, encoding=True, out_scale=wscale)
        del q, k, v
        if i == 0:
            report = _strips_report(plan, peak.held, plan.vram + beside)
        x_factor = wscale / side.scale
        x = (x.float() * x_factor if x_factor != 1.0 else x).to(dtype)
        moments = side.engine(ENCODE_POST).infer({"x": x, "attention": attended}, 0, stream)["moments"]
        del x, attended
        ok_fin = torch.isfinite(moments).all()
        out = _finish_encode_latent(vae, fsm, moments)
        del moments
        if not _check_finite(ok_fin, record, True, overflow=None, src=pixels[i:i + 1]):
            del out
            return None, ""
        if b == 1:
            return out, report
        samples = _put_batch(samples, out, i, b, vae.output_device)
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
    halo_sum = top_h + bot_h
    floor_h = max(min_h, halo_sum + 2)
    if max_h < floor_h:
        return None, 0, 0, 0
    cand = max_h
    cands = []
    while cand > floor_h:
        cands.append(cand)
        next_core = max(2, (cand - halo_sum) // 2)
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


def _plan_wan_strips(model: VaeModel, engines: bool, total: int, max_h: int, min_h: int, top_h: int, bot_h: int, need_fn, prereq: int):
    best_k = max(1, math.ceil(total / max(1, max_h - (top_h + bot_h))))
    can = model.obtainable(engines, trim=False)
    res = _pick_wan_strip_h(total, max_h, min_h, top_h, bot_h, need_fn, can) if prereq <= can else (None, 0, 0, 0)
    if (prereq > can or res[0] is None or len(res[0]) > best_k) and common.pooled():
        common.trim()
        can = model.obtainable(engines, trim=False)
        res = _pick_wan_strip_h(total, max_h, min_h, top_h, bot_h, need_fn, can) if prereq <= can else (None, 0, 0, 0)
    return res if (prereq <= can and res[0] is not None) else None


def _run_wan_decode_strips(model: VaeModel, vae, samples_in, out_gpu: bool, engines: bool):
    model.beside = not engines
    side, record, device = model.decoder, model.record, model.load_device
    dtype, wscale, s = record.dtype, record.whole_scale, record.scale
    stream = torch.cuda.current_stream(device).cuda_stream
    cfg = record.meta["config"]
    b, _, h, w = samples_in.shape
    c_mid, out_ch = cfg["mid_channels"], cfg["out_ch"]
    min_h, max_h, top_h, bot_h, ok = wan_vae.strip_bounds(cfg, record.meta["shapes"][POST]["x"], h, encoding=False)
    if not ok:
        return _NO_ROOM
    pre, post = side.engine(PRE), side.engine(POST)
    held_mid = 2 * c_mid * h * w * dtype.itemsize
    held_out = b * out_ch * (s * s) * h * w * 4 if out_gpu else 0
    before = common.padded(model.need(1, h, w, whole=False)[0] + (held_out if b > 1 else 0))

    def strip_need(sh: int):
        act = post.estimate_activation_bytes(0, {"x": (1, c_mid, sh, w), "attention": (1, c_mid, sh, w)}, stream)
        io = (2 * c_mid * sh * w + out_ch * (s * s) * sh * w) * dtype.itemsize + out_ch * (s * s) * sh * w * 4
        return act + io + held_mid + held_out, act

    planned = _plan_wan_strips(model, engines, h, max_h, min_h, top_h, bot_h, strip_need, before)
    if planned is None:
        return _NO_ROOM
    slices, strip_h, s_need, s_act = planned
    # x and attended (held_mid bytes) are already allocated before _ensure_room runs after PRE + attention.
    strip_room = common.padded(max(0, s_need - held_mid))
    pixels = None
    peak_held = 0
    for i in range(b):
        if not _ensure_room(model, i, before, release=True):
            return _NO_ROOM
        pre_out = _decode_pre(model, vae, pre, samples_in[i:i + 1], stream, wscale)
        if pre_out is None:
            return None, ""
        x, attended = pre_out
        if not _ensure_room(model, i, strip_room):
            return _NO_ROOM
        model.arena.get(s_act)
        if pixels is None:
            pixels = torch.empty((b, h * s, w * s, out_ch), device=vae.output_device, dtype=torch.float32)
            if pixels.numel() * 4 >= (8 << 20):
                _hint_hugepage(pixels)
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
                core = raw[:, :, (a - lo) * s : (b_row - lo) * s, :].clamp_(-1.0, 1.0)
                _finish_output(vae, core, device, out=pixels[i:i + 1, a * s : b_row * s, :, :])
                del raw, core
        if all_fin is not None and not _check_finite(all_fin, record, False, src=samples_in[i:i + 1]):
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
    min_h, max_h, top_h, bot_h, ok = wan_vae.strip_bounds(cfg, record.encoder["shapes"][ENCODE_PRE]["image"], mh, encoding=True)
    if not ok:
        return _NO_ROOM
    encode_pre, encode_post = side.engine(ENCODE_PRE), side.engine(ENCODE_POST)
    held_mid = 4 * c_mid * mh * mw * dtype.itemsize
    after_total = model.need_after_strips(mh, mw)
    after = common.padded(after_total)

    def strip_need(sh: int):
        act = encode_pre.estimate_activation_bytes(0, {"image": (1, c, sh * s, w)}, stream)
        io = c * sh * s * w * (dtype.itemsize + 4) + 4 * c_mid * sh * w * dtype.itemsize
        return act + io + held_mid, act

    planned = _plan_wan_strips(model, engines, mh, max_h, min_h, top_h, bot_h, strip_need, after)
    if planned is None:
        return _NO_ROOM
    slices, strip_h, s_need, s_act = planned
    strip_room = common.padded(s_need)
    # x_full/q_full/k_full/v_full (held_mid bytes) are already allocated before _ensure_room runs after ENCODE_PRE strips.
    after_extra = common.padded(max(0, after_total - held_mid))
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
                inp = _encode_in(vae, pixels[i:i + 1, :, lo * s : hi * s, :], device, dtype, wscale)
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
        pre_fin = torch.isfinite(x_full).all() & torch.isfinite(q_full).all() & torch.isfinite(k_full).all() & torch.isfinite(v_full).all()
        if not _check_finite(pre_fin, record, True, where="pre engine", src=pixels[i:i + 1]):
            return None, ""
        if not _ensure_room(model, i, after_extra):
            return _NO_ROOM
        attended = _attention(model, vae, q_full, k_full, v_full, encoding=True, out_scale=wscale)
        del q_full, k_full, v_full
        moments = encode_post.infer({"x": x_full, "attention": attended}, 0, stream)["moments"]
        del x_full, attended
        ok_fin = torch.isfinite(moments).all()
        out = moments[:, :z_dim].to(vae.output_device).float()
        del moments
        if not _check_finite(ok_fin, record, True, src=pixels[i:i + 1]):
            del out
            return None, ""
        report = f"{_counted(peak_held, s_need)}; {len(slices)} strips of up to {strip_h * s}px"
        if b == 1:
            return out, report
        samples = _put_batch(samples, out, i, b, vae.output_device)
        del out
    return samples, report


def _strips_report(plan, held: int, need: int) -> str:
    parts = [_counted(held, need)]
    if plan.describe():
        parts.append(plan.describe())
    if plan.host:
        parts.append(f"{len(plan.host)} tensors held in RAM")
    return "; ".join(parts)
