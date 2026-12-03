# Runs reForge's UNet on TensorRT engines. A hook on UNetModel.forward sends each UNet call of a sampling pass (a Pass)
# to the engine whose profile fits its shapes; anything an engine can't run falls back to PyTorch for the rest of the
# pass. Each engine is a model in reForge's model manager (TrtModel). Multiple engines stay resident in VRAM when there
# is room for them alongside the pass's working memory, evicting least-recently-used engines first when VRAM is needed;
# the manager evicts engines only as a last resort, because loading one means refitting every weight (or restoring it
# from RAM, refits.py). Before anything loads, _fits checks the engine and the pass's working memory (working.py) can fit
# in VRAM at all; if not, the pass runs on PyTorch. During a pass the PyTorch UNet stays patched but unloaded, in RAM.
import collections
import contextlib
import copy
import dis
import gc
import inspect
import math
import os
import re
import sys
import threading
import time
import types
import weakref

import torch

from modules import sd_unet

from . import arch as arch_mod
from . import common, compat, dit, dit_specs, dit_speed, fresh, gpu, profiles, quant, refits, speed, store, strips, working
from . import vae_run
from .common import inference_mode, logger, notify
from .weights import EffectiveWeights

_models = {}
_last_used = {}
_use_order = {}  # record.key -> monotonic use tick for LRU eviction among resident TrtModels
_use_tick = 0
_pass = None
_unet_arenas = {}  # (device.type, device.index) -> shared Arena across co-resident UNet TrtModels
_BackupWeight = collections.namedtuple("Dimension", ["weight", "inplace_update"])


def _unet_arena(dev):
    from .engine import Arena

    d = torch.device(dev)
    key = (d.type, d.index)
    arena = _unet_arenas.get(key)
    if arena is None:
        arena = _unet_arenas[key] = Arena()
    return arena


def _release_unet_arena(dev=None):
    if dev is None:
        for arena in list(_unet_arenas.values()):
            arena.release()
        return
    d = torch.device(dev)
    arena = _unet_arenas.get((d.type, d.index))
    if arena is not None:
        arena.release()


class Fallback(Exception):
    pass


class _CallTorch(Exception):
    # Raised by Pass.run to run a call on PyTorch (either side-by-side with a resident engine or while paused in _torch_mode).
    pass


class TensorRTUNet:
    gguf_baked = True

    def parameters(self):
        return iter(())


def _padded_hw(arch, h: int, w: int) -> tuple:
    spec = dit_specs.spec_for(arch.kind) if arch.is_dit else None
    ps = spec.patch_spatial if spec is not None else 1
    if ps > 1:
        return h + ((-h) % ps), w + ((-w) % ps)
    return h, w


def _took_key(model, x, unet_batch: int = None, *, has_control: bool = False) -> tuple:
    arch = model.record.arch
    shape = x.shape if hasattr(x, "shape") else x
    b, _, h, w = arch.spatial(shape)
    h, w = _padded_hw(arch, h, w)
    refs = _get_edit_context()[0] if arch.is_dit else ()
    found = _call_shapes(model, shape, unet_batch=unet_batch, refs=refs)
    batch = found[1]["sample"][0] if found is not None else (unet_batch if unet_batch is not None else 2 * b)
    if refs:
        area = sum(
            (max(1, int(r.shape[2])) if (arch.kind == "anima" and r.ndim == 5) else 1) * int(r.shape[-2]) * int(r.shape[-1])
            for r in refs
        )
        return (batch, h, w, area)
    if has_control and not arch.is_dit:
        return (batch, h, w, "ctrl")
    return (batch, h, w)


def _call_bytes_for(arch, patcher, batch: int, h: int, w: int, precision=None) -> int:
    kw = {"precision": precision} if (precision is not None and (arch.is_dit or (arch.supports_precision and precision != quant.FP16))) else {}
    return working.call_bytes(arch, patcher, batch, w * arch.downscale, h * arch.downscale, **kw)


def _call_vram(model, patcher, x, unet_batch: int = None, *, with_took: bool = True) -> int:
    arch = model.record.arch
    has_ctrl = not arch.is_dit and getattr(patcher, "controlnet_linked_list", None) is not None
    key = _took_key(model, x, unet_batch=unet_batch, has_control=has_ctrl)
    cb = _call_bytes_for(arch, patcher, *key[:3], model.record.precision)
    if len(key) > 3 and isinstance(key[3], int) and key[1] * key[2] > 0:
        cb = int(cb * (key[1] * key[2] + key[3]) / (key[1] * key[2]))
    return max(cb, model.took.get(key, 0)) if with_took else cb


def _load_bytes(model, want_shallow: bool, weights=None) -> int:
    if model.loaded:
        return model._serialized_size("shallow") if want_shallow and not model.shallow_loaded else 0
    return model.full(want_shallow, model._kept(weights))


def _obtainable(dev, keep=(), *, engines: bool = True, at_least: int = None) -> int:
    res = common.reserve()
    want = None if at_least is None else max(0, at_least) + res
    return common.obtainable(dev, keep=keep, engines=engines, at_least=want) - res


def _make_room_evicting(need: int, dev, keep) -> int:
    free = common.make_room(need, dev, keep)
    if free < need:
        with _evictable():
            free = common.make_room(need, dev, keep)
    return free


def _free_all(dev, keep, *, soft: bool = False):
    with _evictable():
        freed = common.inference_mode(common.mm().free_memory)(sys.maxsize // 2, dev, keep_loaded=keep)
    if soft:
        common.mm().soft_empty_cache(force=True)
    else:
        common.trim()
    return freed


def _is_oom(error, failures: int) -> bool:
    from . import engine as engine_mod

    return isinstance(error, torch.cuda.OutOfMemoryError) or gpu.failures() != failures or engine_mod.LOGGER.out_of_memory


class DoesNotFit(RuntimeError):
    pass


class TrtModel:
    # Implements the parts of ModelPatcher that reForge/Neo's LoadedModel calls, so the model manager can hold an engine
    # (and its Speed Hacks partner) like any model. Its size is what gpu.py measured once loaded, an estimate before.
    parent = None
    evicted_last = True

    def __init__(self, record: store.Record):
        self.record = record
        self.owner = f"{record.arch.label} {record.label} ({record.engine_key})"  # key into gpu.py's per-owner accounting: must be unique
        self.name = f"{record.arch.name} {record.label}"
        self.hacks = record.speed_hacks
        self.model = TensorRTUNet()
        self.load_device = common.device()
        self.offload_device = torch.device("cpu")
        self.engine = self.shallow = None
        self.want_shallow = False
        self.shallow_failed = False
        self.weights = None
        self.applied = {}
        self._sync_seq = 0
        self._plan_bytes = {}
        self._call_bytes_cache = {}
        self.took = {}  # latent (batch, h, w) -> VRAM TensorRT actually needed to run it, recorded when it didn't fit
        self.keep = True  # whether unloading serializes the engine to RAM first (refits.py)

    def _engines(self):
        if self.engine is None:
            from .engine import Engine

            arena = _unet_arena(self.load_device)
            try:
                self.engine = Engine(self.record.plan, arena, self.owner, use_cuda_graph=True)
            except TypeError:
                self.engine = Engine(self.record.plan, arena, self.owner)
            if self.hacks:
                try:
                    self.shallow = Engine(self.record.shallow_plan, arena, self.owner, use_cuda_graph=True)
                except TypeError:
                    self.shallow = Engine(self.record.shallow_plan, arena, self.owner)
        return self.engine

    @property
    def opened(self) -> bool:
        return self.engine is not None and self.engine.loaded

    @property
    def loaded(self) -> bool:
        return self.opened and bool(self.applied.get("unet"))

    @property
    def shallow_loaded(self) -> bool:
        return self.shallow is not None and self.shallow.loaded

    def full(self, shallow: bool, kept=None) -> int:
        total = 0
        for role in ("unet", "shallow") if shallow else ("unet",):
            blob = kept.blobs.get(role) if kept is not None else None
            total += blob.nbytes if blob is not None else self._serialized_size(role)
        return total

    def model_size(self):
        return gpu.held(self.owner) if self.loaded else self.full(bool(self.hacks and self.want_shallow))

    def loaded_size(self):
        return self.model_size() if self.loaded else 0

    def current_loaded_device(self):
        return self.load_device if self.loaded else self.offload_device

    @property
    def current_device(self):
        return self.current_loaded_device()

    def model_dtype(self):
        return quant.compute_dtype(self.record.precision) if self.record.arch.supports_precision else torch.float16

    def model_patches_to(self, *args):
        pass

    def model_patches_models(self):
        return []

    def lowvram_patch_counter(self):
        return 0

    def is_clone(self, other):
        return other is self

    def _drop_shallow(self, *, account: bool = False, grew: int = 0):
        engine = self.shallow
        if account and not gpu.counting(self.owner):
            if gpu.attached():
                before, prev_extra = gpu.ledger(self.owner), engine.extra
                engine.unload()
                if (base_freed := max(0, before - gpu.ledger(self.owner) - prev_extra)):
                    gpu.unloaded(self.owner, base_freed)
            else:
                engine.release_activations()
                before = None
                with contextlib.suppress(Exception):
                    before = gpu.in_use()
                engine.unload()
                if before is not None:
                    with contextlib.suppress(Exception):
                        if (base_freed := max(0, before - gpu.in_use())):
                            gpu.unloaded(self.owner, base_freed)
        else:
            engine.unload()
            if grew:
                gpu.unloaded(self.owner, grew)
        self.applied.pop("shallow", None)
        self.want_shallow, self.shallow_failed = False, True

    def partially_load(self, device, extra_memory=0, force_patch_weights=False):
        from . import engine as engine_mod

        if self.loaded:
            return 0
        temp_weights = self.weights is None
        if temp_weights:  # loaded by reForge outside a sampling pass: use the loaded checkpoint's weights
            patcher = arch_mod.unet_patcher()
            if patcher is None:
                raise RuntimeError("no checkpoint to take the engine's weights from")
            self.weights = EffectiveWeights(patcher)
        weights, want_shallow = self.weights, self.want_shallow
        try:
            shallow = bool(self.hacks and want_shallow)
            start, need = time.time(), 0
            if self.opened:  # in VRAM without weights, after a failed refit
                self._discard()
            for attempt in (0, 1):
                self.weights, self.want_shallow = weights, want_shallow
                failures = gpu.failures()
                try:
                    kept = self._kept()
                    need = self.full(shallow, kept)
                    if not attempt:
                        common.make_room(common.padded(need), self.load_device)
                    else:
                        with _evictable():
                            common.make_room(_obtainable(self.load_device), self.load_device)
                    with gpu.loading(self.owner):
                        engine = self._engines()
                        self.applied = {}
                        plan_seconds = self._load("unet", engine, kept)
                    with gpu.loading(self.owner):
                        refit, more, kept = self._load_engines(kept, retry_oom=not attempt)
                    plan_seconds += more
                    break
                except Exception as e:
                    past = self.opened
                    if not attempt:
                        e.__traceback__ = None  # its frames reference what TensorRT allocated for the failed load
                    self._discard()
                    if attempt:
                        raise
                    ran_out = _is_oom(e, failures)
                    if past and not ran_out and engine_mod.own_allocator(failures, self.owner, e):
                        continue
                    if gpu.attached() and not ran_out:  # didn't run out: more room won't help
                        raise
                    logger.info(f"Loading the {self.name} ran out of VRAM with {common.gib(need)} freed ({e}); freeing all there is and trying again.")
            refits.used(self.record.key)
            hacks = " with Speed Hacks" if self.shallow_loaded else ""
            how = ["from RAM" if kept else f"plan {plan_seconds:.1f}s"] + ([_refit_times(refit)] if refit else [])
            logger.info(f"Loaded the {self.name}{hacks} in {time.time() - start:.1f}s ({', '.join(how)}); it holds {common.gib(gpu.held(self.owner))} of VRAM.")
            common.memory(f"after loading the {self.name}")
            return self.model_size()
        finally:
            if temp_weights or not self.loaded:
                self.weights = None
            if not self.loaded:
                self.want_shallow = False

    def _load_engines(self, kept, retry_oom: bool = False) -> tuple:
        from . import engine as engine_mod

        plan_seconds = 0.0
        kept = kept if "unet" in self.applied else None
        if self.want_shallow and self.shallow is not None:
            engine_mod.LOGGER.clear()
            failures = gpu.failures()
            try:
                plan_seconds += self._load("shallow", self.shallow, kept)
            except Exception as e:
                if retry_oom and _is_oom(e, failures):
                    raise
                notify(f"Couldn't load the Speed Hacks part of the {self.name}, so it runs without Speed Hacks: {e}")
                self._drop_shallow()
        refit = self.sync(quiet=True, retry_shallow_oom=retry_oom, keep_act_scales=bool(getattr(self, "_keep_act_scales", False)))
        return refit, plan_seconds, kept

    def _discard(self):
        self.keep = False
        try:
            self.detach()
        finally:
            self.keep = True
        gpu.forget(self.owner)

    def _load(self, role: str, engine, kept) -> float:
        blob = kept.blobs.get(role) if kept is not None else None
        self.applied.pop(role, None)
        if blob is not None:
            with blob.open() as serialized:
                if serialized is None:
                    logger.info(f"The system took back RAM the {self.name} was kept in; loading its plan and refitting it instead.")
                    refits.drop(self.record.key, role)
                else:
                    failures = gpu.failures()
                    try:
                        seconds = engine.load(serialized)
                        self.applied[role] = dict(kept.signatures[role])
                        return seconds
                    except Exception as e:
                        engine.unload()
                        if _is_oom(e, failures):
                            raise  # out of VRAM, not a bad copy: partially_load makes more room and loads it again
                        logger.info(f"Couldn't load the {self.name} from RAM ({e}); loading its plan and refitting it instead.")
                        refits.drop(self.record.key, role)
        return engine.load()

    def _kept(self, weights=None):
        weights = weights if weights is not None else self.weights
        entry = refits.get(self.record.key)
        if entry is None or weights is None:
            return None
        wanted = weights.signature
        if "unet" in entry.blobs and all(wanted(name) == sig for sigs in entry.signatures.values() for name, sig in sigs.items()):
            return entry
        refits.drop(self.record.key)
        return None

    def _keep(self):
        loaded = {role: e for role, e in (("unet", self.engine), ("shallow", self.shallow)) if e is not None and e.loaded and self.applied.get(role)}
        if "unet" not in loaded or not self._current():
            why = "it holds no weights" if "unet" not in loaded else "its weights aren't the loaded checkpoint's"
            logger.info(f"Not keeping the {self.name} in RAM: {why}.")
            return
        key, label = self.record.key, self.name
        entry = refits.get(key)
        if entry is not None:
            if entry.signatures.get("unet") != self.applied["unet"]:
                refits.drop(key)
            else:
                for role in [role for role, blob in entry.blobs.items() if not blob.intact()]:
                    refits.drop(key, role)
            entry = refits.get(key)
        todo = [role for role in loaded if entry is None or entry.signatures.get(role) != self.applied[role]]
        if not todo:
            return
        todo.sort(key=lambda r: 0 if r == "shallow" else 1)  # tiny shallow fills in background while unet serializes
        if not refits.room(sum(self._serialized_size(role) for role in todo), key):
            logger.info(f"Not keeping the {label} in RAM: {refits.explain()}.")
            return
        start = time.time()
        torch.cuda.current_stream(self.load_device).synchronize()
        blobs = dict(entry.blobs) if entry is not None else {}
        signatures = dict(entry.signatures) if entry is not None else {}
        made = []

        def _drop_made():
            for blob in made:
                blob.free()
            for blob in made:
                blob.wait_fill()

        try:
            for role in todo:

                def _failed(err, blob, k=key, r=role, lbl=label):
                    logger.warning(f"Couldn't keep the {lbl} in RAM, so loading it again will refit it: {err}")
                    refits.drop(k, r, blob=blob)

                made.append(refits.store_async(loaded[role].serialize(), on_error=_failed))
                blobs[role], signatures[role] = made[-1], dict(self.applied[role])
        except BaseException:
            _drop_made()
            raise
        kept = refits.Kept(signatures, blobs, label, self._source())
        if not refits.put(key, kept, expected=entry):
            _drop_made()
            return
        count, total = refits.held()
        logger.info(f"Kept the {label} in RAM ({common.gib(kept.nbytes)}, {time.time() - start:.1f}s); {count} kept in all, {common.gib(total)}.")

    def _serialized_size(self, role: str) -> int:
        plan, weights = (self.record.plan, self.record.weight_bytes) if role == "unet" else (self.record.shallow_plan, self.hacks["weight_bytes"])
        if role not in self._plan_bytes:
            try:
                self._plan_bytes[role] = os.path.getsize(plan)
            except OSError:
                self._plan_bytes[role] = 0
        return weights + self._plan_bytes[role]

    def _source(self):
        return next(iter(self.applied["unet"].values()))[0][0].ref

    def _current(self) -> bool:
        try:
            module = self._source()()
            return module is not None and module is arch_mod.unet_patcher().model.diffusion_model
        except Exception:
            return False

    def load_shallow(self, *, keep_act_scales: bool = False):
        if not self.loaded or self.shallow is None or self.shallow.loaded:
            return
        kept = self._kept()
        need = common.padded(self.full(True, kept) - self.full(False, kept))
        _make_room_evicting(need, self.load_device, _loaded_entries(self))
        start = time.time()
        load = {}
        try:
            with gpu.loading(self.owner) as load:
                self._load("shallow", self.shallow, kept)
                self.sync(quiet=True, drop_shallow=False, keep_act_scales=keep_act_scales)
        except Exception:
            self._drop_shallow(grew=load.get("grew", 0))
            raise
        logger.info(f"Loaded the Speed Hacks part of the {self.name} in {time.time() - start:.1f}s; the engine holds {common.gib(gpu.held(self.owner))} of VRAM with it.")

    def partially_unload(self, device, memory_to_free=0):
        return 0

    def detach(self, unpatch_all=True):
        if unpatch_all and self.opened:
            if self.keep and self.loaded:
                try:
                    self._keep()
                except Exception as e:
                    logger.warning(f"Couldn't keep the {self.name} in RAM, so loading it again will refit it: {e}")
            if self.shallow is not None:
                self.shallow.unload()
            self.engine.unload()
            self.applied, self.shallow_failed, self.want_shallow, self.weights = {}, False, False, None
            self._call_bytes_cache.clear()
            left = gpu.ledger(self.owner)
            if left:
                logger.debug(f"TensorRT still holds {common.gib(left)} of the {self.name}'s VRAM after unloading it.")
            gpu.forget(self.owner)
            logger.info(f"Unloaded the {self.name}.")
        return self.model

    def sync(self, quiet=False, retry_shallow_oom: bool = False, drop_shallow: bool = True, keep_act_scales: bool = False):
        from . import engine as engine_mod

        weights = self.weights
        weights.refresh(keep_act_scales=True) if keep_act_scales else weights.refresh()
        total = None
        for role, engine in (("unet", self.engine), ("shallow", self.shallow)):
            if engine is None or not engine.loaded:
                continue
            wanted = {name: weights.signature(name) for name in engine.weight_names if weights.has(name)}
            applied = self.applied.get(role, {})
            changed = [name for name in wanted if applied.get(name) != wanted[name]]
            if not changed:
                continue
            self.applied[role] = {}
            refits.drop(self.record.key, role)  # the copy kept in RAM holds the old weights
            torch.cuda.current_stream(self.load_device).synchronize()  # no inference in flight while the weights change
            can_retry_unet = role == "unet" and not gpu.counting(self.owner)
            if can_retry_unet and len(changed) >= 16 and common.free(self.load_device, at_least=1 << 30) < (1 << 30):
                # Free evictable non-engines (CLIP/VAE) before a large live refit so GPU staging fits without touching other UNet engines.
                common.make_room(1 << 30, self.load_device, _loaded_entries(self, engines=True))
            seconds, pt_count, dropped = None, 0, False
            for attempt in (0, 1) if can_retry_unet else (0,):
                engine_mod.LOGGER.clear()
                failures = gpu.failures()
                pt_before = getattr(weights, "passthrough_count", 0)
                try:
                    seconds = engine.refit(changed, weights.tensor)
                    pt_count = getattr(weights, "passthrough_count", 0) - pt_before
                    break
                except Exception as e:
                    ran_out = _is_oom(e, failures)
                    if can_retry_unet and ran_out and not attempt:
                        e.__traceback__ = None
                        _free_all(self.load_device, _loaded_entries(self))
                        continue
                    if role != "shallow" or not drop_shallow or (retry_shallow_oom and ran_out):
                        raise
                    notify(f"Couldn't refit the Speed Hacks part of the {self.name}, so it runs without Speed Hacks: {e}")
                    e.__traceback__ = None
                    self._drop_shallow(account=True)
                    dropped = True
                    break
            if dropped:
                continue
            self.applied[role] = wanted
            refit = {
                "seconds": seconds,
                "count": len(changed),
                "patched": sum(weights.is_patched(name) for name in changed),
                "passthrough": pt_count,
            }
            total = refit if total is None else {k: total[k] + refit[k] for k in refit}
        if self.applied.get("unet"):
            self._sync_seq += 1
        if total is not None and not quiet:
            logger.info(f"The {self.name} {_refit_times(total)}.")
        return total


def _refit_times(refit: dict) -> str:
    details = []
    if refit.get("passthrough"):
        details.append(f"{refit['passthrough']} native pass-through")
    if refit["patched"]:
        details.append(f"{refit['patched']} with LoRAs")
    note = f" ({', '.join(details)})" if details else ""
    return f"refitted {refit['count']} weights{note} in {refit['seconds']:.1f}s"


def _loaded_entries(*models, engines: bool = False):
    return [
        lm for lm in common.mm().current_loaded_models
        if lm.model is not None and (
            (engines and getattr(lm.model, "evicted_last", False))
            or any(lm.model is m or m.is_clone(lm.model) for m in models)
        )
    ]


@inference_mode
def _unload(model: TrtModel, keep: bool = True):
    mm = common.mm()
    model.keep = keep
    try:
        for i in reversed(range(len(mm.current_loaded_models))):
            if mm.current_loaded_models[i].model is model:
                mm.current_loaded_models.pop(i).model_unload()
        model.detach()
    finally:
        model.keep = True


def _arena_bytes(model: TrtModel) -> int:
    arena = model.engine.arena.memory if model.engine is not None else None
    return arena.numel() if arena is not None else 0


def _drop_unloaded(record):
    failed = _models.get(record.key)
    if failed is not None and failed.opened and not failed.loaded:
        _unload(failed, keep=False)


def end_pass():
    global _pass
    p, _pass = _pass, None
    _prompt_seen.clear()
    _prompt_reps.clear()
    if p is not None:
        p.end()


def release_all(clear_ram_cache: bool = True):
    end_pass()
    for model in list(_models.values()):
        _unload(model, keep=False)
    _models.clear()
    _release_unet_arena()
    _unet_arenas.clear()
    _last_used.clear()
    _use_order.clear()
    vae_run.release_all()
    if clear_ram_cache:
        refits.clear()
    gpu.promote_pool(flush=True)
    compat.trim_pin_pool(force=True)
    gc.collect()
    common.mm().soft_empty_cache(force=True)


def memory_snapshot() -> dict:
    unet_engines = []
    for m in list(_models.values()):
        if not m.loaded:
            continue
        rec = m.record
        unet_engines.append({
            "label": m.name,
            "arch_id": rec.arch.id,
            "precision": rec.precision,
            "bytes": int(m.loaded_size()),
            "arena_bytes": int(_arena_bytes(m)),
        })
    vae_engines = []
    vae_vram = 0
    vae_arena = 0
    for item in vae_run.loaded_summary():
        v_bytes = int(item.get("vram_bytes") or 0)
        a_bytes = int(item.get("arena_bytes") or 0)
        vae_vram += v_bytes
        vae_arena += a_bytes
        prec = item.get("precision") or ""
        lbl = f"VAE ({prec})" if prec else "VAE"
        vae_engines.append({
            "label": lbl,
            "arch_id": item.get("arch_id", ""),
            "precision": prec,
            "bytes": v_bytes,
            "arena_bytes": a_bytes,
            "decoder_parts": list(item.get("decoder_parts") or ()),
            "encoder_parts": list(item.get("encoder_parts") or ()),
        })
    unet_vram = sum(e["bytes"] for e in unet_engines)
    unet_arena = sum(int(mem.numel()) for a in list(_unet_arenas.values()) if (mem := a.memory) is not None)
    vram_free = vram_total = 0
    with contextlib.suppress(Exception):
        if torch.cuda.is_available():
            vram_free, vram_total = (int(v) for v in torch.cuda.mem_get_info(common.device()))
    return {
        "unet_engines": unet_engines,
        "vae_engines": vae_engines,
        "vram_engines_bytes": unet_vram + vae_vram,
        "vram_arena_bytes": unet_arena + vae_arena,
        "vram_free_bytes": vram_free,
        "vram_total_bytes": vram_total,
        "ram_cache": refits.snapshot(),
        "pinned_host_bytes": int(strips.pinned_bytes() + compat.pin_pool_bytes()),
    }


def model_for(record: store.Record) -> TrtModel:
    model = _models.get(record.key)
    if model is None or model.record.meta != record.meta:
        if model is not None:
            _unload(model, keep=False)
            refits.drop(record.key)
        model = _models[record.key] = TrtModel(record)
    return model


AUTOMATIC, SPEED_HACKS = "Automatic", "Speed Hacks"


def setting() -> str:
    try:
        from modules import shared

        return str(shared.opts.sd_unet)
    except Exception:
        return AUTOMATIC


FULL_START, FULL_END, QUALITY = "trt_speed_hacks_full_start", "trt_speed_hacks_full_end", "trt_speed_hacks_quality"
# Their names in infotext: written for a generation that ran Speed Hacks, and read back by reForge's paste as overrides
INFOTEXT = {FULL_START: "Speed Hacks full start", FULL_END: "Speed Hacks full end", QUALITY: "Speed Hacks quality"}
TRT_INFOTEXT_KEYS = (
    "TensorRT",
    "TensorRT precision",
    "TensorRT VAE",
    "TensorRT fallback",
    INFOTEXT[FULL_START],
    INFOTEXT[FULL_END],
    INFOTEXT[QUALITY],
)

_diag_lock = threading.Lock()
_gen_counter = 0
_pass_index = 0
_last_run = {"generation_id": 0, "passes": [], "vae": {}}


def _sanitize_infotext(text: str) -> str:
    if not text:
        return ""
    cleaned = re.sub(r'[,:"\r\n]+', " ", str(text))
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:120]


def _precision_override():
    proc = _generation() if _generation is not None else None
    if proc is None:
        return None
    ov = getattr(proc, "_trt_precision_override", None)
    return ov if ov in quant.ALL_PRECISIONS else None


def _pass_label(index: int) -> str:
    proc = _generation() if _generation is not None else None
    if proc is not None and getattr(proc, "is_hr_pass", False):
        return "Hires. fix"
    if index <= 0:
        return "Base"
    return "Refiner" if index == 1 else f"Pass {index + 1}"


def _reset_diagnostics():
    global _gen_counter, _pass_index, _last_run
    with _diag_lock:
        _gen_counter += 1
        _pass_index = 0
        _last_run = {"generation_id": _gen_counter, "passes": [], "vae": {}}


def _new_pass_diag(arch, x, *, backend: str = "tensorrt", engine: str = "", precision: str = "", speed_hacks: str = "off", fallback_stage: str = "", fallback_category: str = "", fallback_reason: str = "") -> dict:
    global _pass_index
    res = ""
    batch = 1
    if x is not None and hasattr(x, "shape"):
        try:
            if arch is not None:
                b, _, h, w = arch.spatial(x.shape)
                ds = arch.downscale
                batch = int(b)
                res = f"{w * ds}x{h * ds}"
            elif len(x.shape) >= 4:
                batch = int(x.shape[0])
                res = f"{int(x.shape[-1]) * 8}x{int(x.shape[-2]) * 8}"
        except Exception:
            pass
    with _diag_lock:
        name = _pass_label(_pass_index)
        _pass_index += 1
        entry = {
            "pass_name": name,
            "arch": arch.name if arch is not None else "",
            "resolution": res,
            "batch": batch,
            "backend": backend,
            "engine": engine,
            "precision": precision,
            "speed_hacks": speed_hacks,
            "calls_trt": 0,
            "calls_torch": 0,
            "fallback_stage": fallback_stage,
            "fallback_category": fallback_category,
            "fallback_reason": fallback_reason,
        }
        _last_run["passes"].append(entry)
    return entry


def _update_pass_diag(entry: dict, **fields):
    if entry is None:
        return
    with _diag_lock:
        entry.update(fields)


def _write_infotext_pass(*, mode: str = None, precision: str = None, fallback: str = None):
    if _generation_thread is None or threading.get_ident() != _generation_thread:
        return
    proc = _generation() if _generation is not None else None
    params = getattr(proc, "extra_generation_params", None) if proc is not None else None
    if not isinstance(params, dict):
        return
    if mode is not None:
        cur = params.get("TensorRT")
        # Preserve Speed Hacks / Automatic once any pass ran on TRT instead of overwriting with PyTorch fallback.
        if not (mode == "PyTorch fallback" and cur in (AUTOMATIC, SPEED_HACKS)):
            params["TensorRT"] = _sanitize_infotext(mode)
    if precision:
        params["TensorRT precision"] = _sanitize_infotext(quant.LABELS.get(precision, precision))
    if fallback:
        params["TensorRT fallback"] = _sanitize_infotext(fallback)


def record_vae_event(
    op: str,
    mode: str,
    *,
    precision: str = None,
    evicted_unet: bool = False,
    seconds: float = None,
    reason: str = None,
    size: str = None,
):
    if _generation_thread is None or threading.get_ident() != _generation_thread:
        return
    entry = {
        "mode": str(mode),
        "precision": str(precision or ""),
        "evicted_unet": bool(evicted_unet),
        "seconds": round(float(seconds), 3) if seconds is not None else None,
        "fallback_reason": str(reason or ""),
        "size": str(size or ""),
    }
    with _diag_lock:
        _last_run["vae"][str(op)] = entry
    proc = _generation() if _generation is not None else None
    params = getattr(proc, "extra_generation_params", None) if proc is not None else None
    if isinstance(params, dict) and (op == "decode" or "TensorRT VAE" not in params):
        if mode in ("whole", "strips"):
            prec = _sanitize_infotext(precision or "")
            params["TensorRT VAE"] = f"{mode} ({prec})" if prec else str(mode)
        else:
            why = _sanitize_infotext(reason or "")
            params["TensorRT VAE"] = f"PyTorch ({why})" if why else "PyTorch"


def last_run_snapshot() -> dict:
    with _diag_lock:
        return copy.deepcopy(_last_run)


def speed_settings() -> tuple:
    from modules import shared

    def fraction(key, default, scale=1.0):
        try:
            return min(max(float(getattr(shared.opts, key)) / scale, 0.0), 1.0)
        except Exception:
            return default

    return fraction(FULL_START, speed.WARMUP, 100), fraction(FULL_END, speed.TAIL, 100), fraction(QUALITY, speed.QUALITY)


class SpeedHacksOption(sd_unet.SdUnetOption):
    label = SPEED_HACKS
    model_name = None  # so "Automatic" never selects it

    def create_unet(self):
        return TrtUnet(self)


class TrtUnet(getattr(sd_unet, "SdUnet", object)):
    def __init__(self, option: SpeedHacksOption):
        super().__init__()
        self.option = option

    def activate(self):
        pass

    def deactivate(self):
        pass

    def forward(self, *args, **kwargs):
        raise RuntimeError("TensorRT engines run through the UNet's own forward")


_SPEED_HACKS_OPTION = SpeedHacksOption()  # one instance: reForge compares options by identity when re-listing them


def list_unets(options: list):
    options.append(_SPEED_HACKS_OPTION)


_EXTRA_TRANSFORMER_OPTIONS = (
    "block_modifiers",
    "block_inner_modifiers",
    "group_norm_wrapper",
    "optimized_attention_override",
)


def _is_nonempty_dm_wrappers(wrappers) -> bool:
    dm = (wrappers or {}).get("diffusion_model")
    if not dm:
        return False
    return any(bool(v) for v in dm.values()) if isinstance(dm, dict) else True


def _is_spectrum_wrapper(patcher) -> bool:
    w = (getattr(patcher, "model_options", None) or {}).get("model_function_wrapper")
    if w is None:
        return False
    name = (getattr(w, "__name__", "") or getattr(type(w), "__name__", "")).lower()
    mod = (getattr(w, "__module__", "") or "").lower()
    return "spectrum" in name or "spectrum" in mod


def _current_steps():
    if _latest_sigmas is not None and len(_latest_sigmas) >= 2:
        return len(_latest_sigmas) - 1
    proc = _generation() if _generation is not None else None
    if proc is not None and getattr(proc, "is_hr_pass", False):
        hr = getattr(proc, "hr_second_pass_steps", None)
        if isinstance(hr, int) and hr > 0:
            return int(hr)
    steps = getattr(proc, "steps", None) if proc is not None else None
    return int(steps) if isinstance(steps, int) and steps > 0 else None


def _skip_count(records) -> int:
    if not records:
        return 0
    n = None
    for r in records:
        for s in r.profile_shapes:
            bounds = s.get("skip")
            if not bounds or not bounds[0]:
                return 0
            count = int(bounds[0][0])
            if count <= 0 or (n is not None and n != count):
                return 0
            n = count
    return n or 0


def _is_slg_cond_batch(fn) -> bool:
    return (
        callable(fn)
        and getattr(fn, "__module__", None) in ("slg.py", "modules.processing_scripts.slg")
        and getattr(fn, "__name__", None) == "calc_batch_function"
    )


_RETURN_ARG0_OPS = frozenset({"LOAD_FAST", "LOAD_FAST_BORROW"})
_DISALLOWED_CODE_FLAGS = inspect.CO_GENERATOR | inspect.CO_COROUTINE | inspect.CO_ASYNC_GENERATOR


def _skips_block(fn) -> bool:
    # Static bytecode check matching Forge Neo's slg.py `def skip(args, extra_args): return args`
    # without executing arbitrary third-party callbacks.
    if not isinstance(fn, types.FunctionType) or fn.__closure__:
        return False
    code = fn.__code__
    if (
        code.co_argcount != 2
        or code.co_kwonlyargcount != 0
        or (code.co_flags & _DISALLOWED_CODE_FLAGS)
        or code.co_freevars
        or code.co_cellvars
        or code.co_names
    ):
        return False
    try:
        ops = [
            (ins.opname, ins.arg)
            for ins in dis.get_instructions(code)
            if ins.opname not in ("RESUME", "CACHE", "NOP", "COPY_FREE_VARS")
        ]
    except Exception:
        return False
    return len(ops) == 2 and ops[0][0] in _RETURN_ARG0_OPS and ops[0][1] == 0 and ops[1][0] == "RETURN_VALUE"


def _skipped_blocks(p: "Pass", transformer_options: dict):
    # Returns a sorted tuple of block indices to skip when every patch in transformer_options is a
    # supported Skip Layer Guidance bypass for this engine, or None if any unsupported patch is present.
    spec = p._dit_spec
    if spec is None or not spec.skip_blocks or p.skip_count <= 0:
        return None
    if any(transformer_options.get(k) for k in _EXTRA_TRANSFORMER_OPTIONS) or _is_nonempty_dm_wrappers(transformer_options.get("wrappers")):
        return None
    patches = transformer_options.get("patches")
    if patches:
        if not isinstance(patches, dict) or any(patches.values()):
            return None
    pr = transformer_options.get("patches_replace")
    if not pr:
        return ()
    if not isinstance(pr, dict):
        return None
    group, block_kind = spec.skip_blocks
    skipped = []
    for k, v in pr.items():
        if not v:
            continue
        if k != group or not isinstance(v, dict):
            return None
        for bkey, fn in v.items():
            if not (isinstance(bkey, tuple) and len(bkey) == 2 and bkey[0] == block_kind and common.is_int(bkey[1], 0)):
                return None
            idx = int(bkey[1])
            if idx >= p.skip_count or not _skips_block(fn):
                return None
            skipped.append(idx)
    return tuple(sorted(set(skipped)))


def _get_edit_context() -> tuple:
    if not compat.is_neo():
        return (), None, None
    try:
        from backend.args import dynamic_args

        refs = list(getattr(dynamic_args, "ref_latents", None) or ())
        slots = list(getattr(dynamic_args, "image_slots", None) or ()) or None
        moss_method = getattr(dynamic_args, "moss_reference_method", None)
        return refs, slots, moss_method
    except Exception:
        return (), None, None


def _edit_dims_for(arch, h: int, w: int, refs=()) -> dict:
    if arch is None or not arch.is_dit:
        return {}
    return dit_specs.edit_dims(dit_specs.spec_for(arch.kind), h, w, refs)


def _edit_supported(arch, records, refs, moss_method=None, *, x=None) -> tuple:
    if not refs:
        return True, ""
    spec = dit_specs.spec_for(arch.kind) if (arch is not None and arch.is_dit) else None
    if spec is None or not spec.edit_mode:
        return False, "reference images (Edit mode)"
    if spec.edit_mode == "ref_kv" and moss_method in ("index", "index_timestep_zero", None):
        return False, f"MOSS non-isolated reference mode ({moss_method!r})"
    for r in refs:
        if not isinstance(r, torch.Tensor) or r.ndim not in (4, 5) or r.shape[1] != arch.in_channels or r.numel() < 1:
            return False, "incompatible reference latents"
        if arch.kind == "anima":
            if r.ndim != 5 or r.shape[2] < 1:
                return False, "incompatible Anima reference latents"
            if x is not None and hasattr(x, "shape"):
                if r.shape[-2:] != x.shape[-2:]:
                    return False, "mismatched Anima reference spatial dimensions"
                if r.shape[0] != 1 and x.shape[0] % r.shape[0] != 0:
                    return False, "incompatible Anima reference batch size"
    if not records:
        return False, "reference images (Edit mode)"
    all_shapes = [s for r in records for s in r.profile_shapes]
    if spec.edit_mode == "flat_tokens":
        has_edit = bool(all_shapes) and all(len(s["sample"][0]) == 3 for s in all_shapes)
    elif spec.edit_mode == "prefix_gather":
        has_edit = bool(all_shapes) and all("ref_tokens" in s and "prefix_gather" in s and "prefix_mask" in s for s in all_shapes)
    elif spec.edit_mode == "ref_kv":
        has_edit = bool(all_shapes) and all("ref_kv" in s for s in all_shapes)
    else:
        has_edit = False
    if not has_edit:
        return False, "reference images with older engines (build them again in the TensorRT tab to enable Edit mode)"
    return True, ""


def _moss_ref_kv_bytes(arch, module, refs, dtype=torch.bfloat16) -> int:
    if arch is None or arch.kind != "moss_image" or not refs:
        return 0
    n_ref = sum(int(r.shape[-2]) * int(r.shape[-1]) for r in refs)
    if n_ref <= 0:
        return 0
    b_ref = max(int(r.shape[0]) for r in refs)
    n_layers = dit_specs._moss_layers(module)
    hidden_dim = dit_specs._moss_hidden_dim(module)
    return b_ref * n_layers * 2 * n_ref * hidden_dim * dtype.itemsize


def _controlnet_slots(records) -> tuple:
    if not records:
        return ()
    ref = None
    for r in records:
        raw = (getattr(r, "meta", None) or {}).get("ctrl_slots")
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
        t = tuple(parsed)
        if ref is None:
            ref = t
        elif t != ref:
            return ()
        for ps in r.profile_shapes:
            if any(name not in ps for name, _, _, _, _ in t):
                return ()
    return ref or ()


def _controlnet_models(patcher) -> list:
    cnet = getattr(patcher, "controlnet_linked_list", None)
    if cnet is None or not callable(getattr(cnet, "get_models", None)):
        return []
    try:
        return [m for m in (cnet.get_models() or ()) if m is not None]
    except Exception:
        return []


def _controlnet_infer_bytes(patcher) -> int:
    cnet = getattr(patcher, "controlnet_linked_list", None)
    if cnet is None or not callable(getattr(cnet, "inference_memory_requirements", None)):
        return 0
    try:
        return max(0, int(cnet.inference_memory_requirements(patcher.model_dtype())))
    except Exception:
        return 0


def _has_control_lora(patcher) -> bool:
    c = getattr(patcher, "controlnet_linked_list", None)
    seen = set()
    while c is not None and id(c) not in seen:
        seen.add(id(c))
        if type(c).__name__ == "ControlLora":
            return True
        c = getattr(c, "previous_controlnet", None)
    return False


def _unsupported(patcher, arch=None, records=(), *, x=None) -> str:
    if getattr(patcher, "controlnet_linked_list", None) is not None:
        if arch is not None and arch.is_dit:
            return "ControlNet"
        if _has_control_lora(patcher):
            return "Control-LoRA"
        if not _controlnet_slots(records):
            if records:
                return "ControlNet with older engines (build them again in the TensorRT tab to enable it)"
            return "ControlNet"
    extra_cc = getattr(patcher, "extra_concat_condition", None)
    if extra_cc is not None:
        kmodel_mc = compat.model_config(patcher)
        dm = getattr(getattr(patcher, "model", None), "diffusion_model", None)
        if arch is not None and not arch.is_dit:
            out_ch = arch.out_channels or 4
            arch_inpaint = (arch.in_channels > arch.out_channels) if arch.out_channels > 0 else (arch.in_channels > 4 and arch.family != "Mugen")
        elif arch is not None:
            out_ch = dit_specs.out_channels(dm, arch) if dm is not None else (arch.out_channels or arch.in_channels)
            arch_inpaint = arch.in_channels > out_ch > 0
        else:
            out_ch, arch_inpaint = 4, False
        is_inpaint = bool(getattr(kmodel_mc, "inpaint", False)) or arch_inpaint
        if not (compat.is_neo() and not is_inpaint):
            want_ndim = arch.latent_ndim if arch is not None else 4
            if arch is None or not isinstance(extra_cc, torch.Tensor) or extra_cc.ndim != want_ndim:
                return "extra input channels (inpainting add-ons)"
            base_ch = int(x.shape[1]) if (x is not None and hasattr(x, "shape") and len(x.shape) >= 2) else out_ch
            if (base_ch + int(extra_cc.shape[1])) != arch.in_channels and not (is_inpaint and base_ch == arch.in_channels):
                return f"extra input channels ({base_ch}+{int(extra_cc.shape[1])} != {arch.in_channels})"
    kmodel = getattr(patcher, "model", None)
    if getattr(kmodel, "_torch_compile_config", None) or getattr(getattr(kmodel, "apply_model", None), "_torch_compile_wrapper", False):
        return "torch.compile"
    spec = dit_specs.spec_for(arch.kind) if (arch is not None and arch.is_dit) else None
    calc_fn = patcher.model_options.get("sampler_calc_cond_batch_function")
    if calc_fn is not None:
        if not (spec is not None and spec.skip_blocks and _is_slg_cond_batch(calc_fn) and _skip_count(records) > 0):
            if spec is not None and spec.skip_blocks and _is_slg_cond_batch(calc_fn) and records:
                return "Skip Layer Guidance with older engines (build them again in the TensorRT tab to enable it)"
            return "custom sampler conditioning (e.g. Skip Layer Guidance)"
    if arch is not None and arch.is_dit:
        refs, _, moss_method = _get_edit_context()
        if refs:
            ok, why = _edit_supported(arch, records, refs, moss_method, x=x)
            if not ok:
                return why
    module = getattr(kmodel, "diffusion_model", None)
    if module is not None:
        allowed_pad = {"zeros", "replicate"} if (spec is not None and spec.allow_replicate_conv) else {"zeros"}
        paddings = {m.padding_mode for m in module.modules() if isinstance(m, torch.nn.Conv2d) and m.padding_mode not in allowed_pad}
        if paddings:
            return "tiling (circular padding)" if paddings == {"circular"} else f"non-zero conv padding ({', '.join(sorted(paddings))})"
    options = patcher.model_options.get("transformer_options", {})
    kinds = sorted({k for group in ("patches", "patches_replace") for k, v in options.get(group, {}).items() if v})
    for extra in _EXTRA_TRANSFORMER_OPTIONS:
        if options.get(extra):
            kinds.append(extra)
    if _is_nonempty_dm_wrappers(options.get("wrappers")) or _is_nonempty_dm_wrappers(getattr(patcher, "wrappers", None)):
        kinds.append("UNet wrappers")
    if any(k.startswith("diffusion_model.") for k in getattr(patcher, "object_patches", {})):
        kinds.append("replaced UNet modules")
    wrappers = [
        w for k, v in (getattr(patcher, "weight_wrapper_patches", None) or {}).items()
        if k.startswith("diffusion_model.") and v for w in v
    ]
    if wrappers:
        if not all(compat.is_online_lora_patch(w) for w in wrappers):
            kinds.append("weight wrappers")
        else:
            has_sched, n_trans = compat.scheduled_lora_transitions(patcher, _current_steps())
            if has_sched and n_trans > 4:
                n_patched, patched_bytes = compat.scheduled_lora_cost(patcher)
                if n_patched > 32 or patched_bytes > (32 << 20):
                    kinds.append("scheduled LoRAs (continuous ramp)")
    if getattr(patcher, "hook_patches", None):
        kinds.append("scheduled weights")
    return f"UNet patches ({', '.join(kinds)})" if kinds else ""


@inference_mode
def _unload_torch_unet(patcher):
    mm = common.mm()
    unloaded = False
    for lm in _loaded_entries(patcher):
        if lm.model_loaded_memory() > 0:
            lm.model_unload()
            mm.current_loaded_models.remove(lm)
            unloaded = True
    if unloaded:
        mm.soft_empty_cache(force=True)


_evicting = 0  # > 0 inside _evictable(): loads for PyTorch's UNet and unload_all_models evict engines normally
_no_free = 0  # > 0 inside _begin()'s sampling_prepare: keeps engines from being evicted while patches apply
_kept = []  # model tuples appended to keep_loaded by _wrap_free_memory


@contextlib.contextmanager
def _keeping(*models):
    # Loads inside this block can't evict these models. During a pass the UNet must stay loaded (unloading it undoes its
    # patches, e.g. model sampling, which the pass still uses) and so must the engine (it would reload on the next step).
    entry = tuple(models)
    _kept.append(entry)
    try:
        yield
    finally:
        with contextlib.suppress(ValueError):
            _kept.remove(entry)


@contextlib.contextmanager
def _evictable():
    global _evicting
    _evicting += 1
    try:
        yield
    finally:
        _evicting -= 1


def _wrap_free_memory(original):
    # Engines are costliest to bring back, so they go last, LRU-first, and only when evicting them meets memory_required.
    def free_memory(memory_required, device, keep_loaded=[]):
        if _no_free:
            return []
        keep = list(keep_loaded)
        if _kept:
            extra = _loaded_entries(*(m for group in list(_kept) for m in group))
            keep.extend(lm for lm in extra if lm not in keep)
        mm = common.mm()
        engines = []
        if not getattr(mm, "DISABLE_SMART_MEMORY", False):
            engines = [lm for lm in mm.current_loaded_models if getattr(lm.model, "evicted_last", False) and lm.device == device and lm not in keep]
        if not engines or (_evicting and len(engines) <= 1):
            return original(memory_required, device, keep)
        unloaded = original(memory_required, device, keep + engines)
        short = memory_required - mm.get_free_memory(device)
        if short > 0 and (_evicting or short <= sum(lm.model_loaded_memory() for lm in engines)):
            ordered = sorted(engines, key=lambda lm: _use_order.get(getattr(getattr(lm.model, "record", None), "key", None), 0))
            for i in range(1, len(ordered) + 1):
                unloaded += original(memory_required, device, keep + ordered[i:])
                if i < len(ordered) and mm.get_free_memory(device) >= memory_required:
                    break
        return unloaded

    return free_memory


def _wrap_get_free_memory(original):
    # Never report less than the driver's free memory. With --cuda-malloc, PyTorch reads its counts from the driver's
    # pool, whose in-use count has been seen 1.3 GiB above what it holds, and reForge then loaded its UNet partially
    # and gave its VAE 128 MiB.
    def get_free_memory(dev=None, torch_free_too=False):
        with common.on_device() if dev is None else contextlib.nullcontext():
            result = original(dev, torch_free_too)
        try:
            device = torch.device(dev if dev is not None else common.device())
            if device.type != "cuda":
                return result
            driver = int(torch.cuda.mem_get_info(device)[0])
        except Exception:
            return result
        if torch_free_too:
            total, cached = result
            return (driver, max(cached, 0)) if total < driver else result
        return max(result, driver)

    return get_free_memory


def _wrap_unload_all(original):
    def unload_all_models(*args, **kwargs):
        with _evictable(), common.on_device():
            return original(*args, **kwargs)

    return unload_all_models


@inference_mode
def _load_torch_unet(patcher, shape):
    estimate = patcher.model_options.get("memory_peak_estimation_modifier", patcher.memory_required)
    required = estimate(list(shape)) + getattr(patcher, "extra_preserved_memory_during_sampling", 0)
    if callable(getattr(patcher, "has_online_lora", None)) and patcher.has_online_lora():
        try:
            from backend import utils as neo_utils

            required += neo_utils.nested_compute_size(
                patcher.weight_wrapper_patches,
                element_size=neo_utils.dtype_to_element_size(patcher.model.computation_dtype),
            )
        except Exception:
            pass
    cnet_models = _controlnet_models(patcher)
    if cnet_models:
        required += _controlnet_infer_bytes(patcher)
    with _evictable():
        common.mm().load_models_gpu([patcher, *cnet_models], memory_required=required)


_MISSING = object()


def _uses_context_windows(x=None) -> bool:
    if not compat.is_neo():
        return False
    try:
        from backend.args import dynamic_args

        ch = getattr(dynamic_args, "context_handler", None)
        if ch is None:
            return False
        fn = getattr(ch, "should_use_context", None)
        if callable(fn) and x is not None:
            return bool(fn(x))
        return True
    except Exception:
        return False


def _wraps_unet(patcher, x=None) -> bool:
    options = getattr(patcher, "model_options", None) or {}
    return bool(options.get("model_function_wrapper") or options.get("tiled_diffusion") or _uses_context_windows(x))


class Pass:
    _ctrl_slots = ()
    _ctrl_zero_slab = None
    _cnet_models = ()

    def __init__(self, records: list, patcher, x, hacks: bool = False):
        self.patcher = patcher
        model = patcher.model
        arch = records[0].arch
        self.arch = arch
        self.arch_id = arch.id
        self.schedule = self.tracker = self.dit_speed = None
        self._rope_cache = {}
        self._select_cache = {}
        self._ctx_rep_cache = None
        self._apply_sigma = None
        if hacks and _is_spectrum_wrapper(patcher):
            logger.debug("Disabled TensorRT Speed Hacks while Spectrum wrapper is active.")
            hacks = False
        if hacks and not arch.is_dit and getattr(patcher, "controlnet_linked_list", None) is not None:
            logger.debug("Disabled TensorRT Speed Hacks while ControlNet is active.")
            hacks = False
        if hacks and arch.is_dit and _uses_context_windows(x):
            logger.debug("Disabled TensorRT Speed Hacks while context windows are active.")
            hacks = False
        if hacks:
            try:
                if arch.is_dit:
                    if dit_specs.out_channels(model.diffusion_model, arch) == arch.in_channels:
                        self.dit_speed = dit_speed.DiTSchedule(compat.model_sampling(model), *speed_settings())
                    else:
                        logger.debug(f"Disabled TensorRT Speed Hacks for {arch.name} (in_channels != out_channels).")
                        hacks = False
                else:
                    self.tracker = fresh.Tracker(compat.model_sampling(model), common.device(), model.diffusion_model.out_channels)
                    self.schedule = speed.Schedule(*speed_settings())
            except Exception as e:
                notify(f"Speed Hacks failed ({e}), so this pass runs without them.", e)
                self.tracker = self.schedule = self.dit_speed = None
                hacks = False
        self.slots = store.slots(records)
        self.model = None
        self.weights = EffectiveWeights(patcher)
        self._sched_lora_handles = compat.scheduled_lora_handles(patcher)
        self._sched_lora_strengths = tuple(float(e[0]) for e in self._sched_lora_handles) if self._sched_lora_handles else ()
        self._lora_synced = set()
        self._lora_transitioned = False
        self.module = patcher.model.diffusion_model
        self.shapes, self.takes_y = [r.profile_shapes[j] for r, j in self.slots], bool(arch.adm_channels)
        self.takes_guidance = bool(getattr(arch, "has_guidance", False))
        self._dit_spec = dit_specs.spec_for(arch.kind) if arch.is_dit else None
        self.skip_count = _skip_count(records) if (self._dit_spec is not None and self._dit_spec.skip_blocks) else 0
        self._skip_masks = {}
        self._ctrl_slots = _controlnet_slots(records) if not arch.is_dit else ()
        self._ctrl_zero_slab = None
        self._cnet_models = _controlnet_models(patcher) if not arch.is_dit else []
        self.channels, self.context_dim = arch.in_channels, arch.context_dim
        self._x_shape = tuple(x.shape)
        self.shape = (x.shape[0] * 2, *x.shape[1:])
        self.fallback = None
        self.checked = set()
        self.shallow_checked = set()
        self._keep = None
        options = getattr(patcher, "model_options", None) or {}
        self._deferred = _wraps_unet(patcher, x)
        self._deferred_seen = False
        self._eval_id = 0
        self._remaining_steps = None
        self._last_step = None
        self._step_evals = 0
        self._evals_per_step = 1
        self._cur_eval_id = -1
        self._cur_eval_shapes = []
        self._anchor = None  # (b, h, w, context_len, b * h * w) of the heaviest shape self.model has run
        self._last_anchor_eval = -1
        self._engine_eval = {}  # record.key -> last _eval_id it ran on
        self._evicts_anchor = set()  # record keys proven to evict the anchor engine when loaded mid-pass
        self._synced = {}  # record.key -> (patches_uuid, shallow_loaded) synced in this pass
        self._torch_partial = False
        self._torch_fast_loaded = False
        self._no_coexist = False
        self._torch_snap = None
        self._torch_mode = False
        self._torch_joint_key = None
        self._torch_stable_evals = 0
        self._torch_resumes = 0
        self._torch_logged = False
        self._calls_trt = 0
        self._calls_torch = 0
        self._diag_entry = None
        self._infotext_noted = False
        if not options.get("tiled_diffusion"):
            self._hint_batching()
        self.started = self.dit_speed if arch.is_dit else self.schedule  # for end()'s report once Speed Hacks turn off mid-pass
        self._watching = False
        if hacks:
            self._watch_apply_model(model)

    def _need_for(self, model: TrtModel, want_shallow: bool, call_shape: tuple = None, min_calls: int = 0) -> int:
        load_need = _load_bytes(model, want_shallow, self.weights)
        has_ctrl = not model.record.arch.is_dit and getattr(self.patcher, "controlnet_linked_list", None) is not None
        if call_shape is not None:
            cb = _call_bytes_for(model.record.arch, self.patcher, *call_shape, model.record.precision)
            tkey = (*call_shape, "ctrl") if has_ctrl else call_shape
            calls = max(cb, model.took.get(tkey, 0))
        else:
            calls = _call_vram(model, self.patcher, self._x_shape)
        cnet_extra = _controlnet_infer_bytes(self.patcher) if has_ctrl else 0
        return common.padded(load_need + max(calls, min_calls) + cnet_extra)

    def _snapshot_torch_cpu(self):
        # Hold references to the UNet's existing CPU weights before partially_load moves them to VRAM so unloading
        # simply restores the CPU pointers (~50ms) instead of copying 4.8 GiB back over PCIe (~3.3s). Skipped on
        # RAM-constrained hosts so we never hold extra RAM pressure when free RAM is tight.
        # Under NO_VRAM with LoRAs, reForge/Neo attaches tiny LowVramPatch hooks (a few KB in loaded_size) while leaving
        # every weight parameter on CPU; verify parameters directly instead of requiring loaded_size() == 0.
        if self._torch_snap is not None or self.patcher.loaded_size() > (16 << 20) or getattr(self.patcher, "backup", None):
            return
        if (
            getattr(self.patcher, "weight_inplace_update", False)
            or getattr(self.patcher, "is_injected", False)
            or getattr(self.patcher, "ejected", False)
            or getattr(self.patcher, "weight_wrapper_patches", None)
            or getattr(self.patcher, "pinned", None)
        ):
            return
        model = getattr(self.patcher, "model", None)
        if not isinstance(model, torch.nn.Module):
            return
        uuid = getattr(self.patcher, "patches_uuid", None)
        if getattr(model, "current_weight_patches_uuid", None) != uuid:
            return
        try:
            if refits.memory()[0] < self.patcher.model_size() + (2 << 30):
                return
        except Exception:
            return
        off = torch.device(self.patcher.offload_device)
        if off.type != "cpu":
            return
        params, bufs, attrs = [], [], []
        for mod in model.modules():
            for name, p in mod._parameters.items():
                if p is not None:
                    if p.device != off or type(p) is not torch.nn.Parameter or type(p.data) is not torch.Tensor:
                        return
                    params.append((mod, name, p, p.data))
            for name, b in mod._buffers.items():
                if b is not None and b.device == off:
                    bufs.append((mod, name, b))
            a = {k: list(mod.__dict__[k]) if k in mod.__dict__ else _MISSING for k in ("weight_function", "bias_function")}
            for k in compat.SNAPSHOT_ATTRS:
                a[k] = mod.__dict__.get(k, _MISSING)
            if a:
                attrs.append((mod, a))
        state = (
            getattr(model, "model_lowvram", True),
            getattr(model, "lowvram_patch_counter", 0),
            getattr(model, "model_loaded_weight_memory", 0),
            model.__dict__.get("device", _MISSING),
            uuid,
            uuid,
            self.patcher.__dict__.get("current_device", _MISSING),
            model.__dict__.get("model_offload_buffer_memory", _MISSING),
        )
        self._torch_snap = (params, bufs, attrs, state)

    def _restore_torch_snap(self, snap):
        params, bufs, attrs, state = snap
        with torch.inference_mode():
            if hasattr(self.patcher, "unpatch_hooks"):
                self.patcher.unpatch_hooks()
            if hasattr(self.patcher, "unpin_all_weights"):
                self.patcher.unpin_all_weights()
            self.patcher.backup.clear()
            for mod, name, p, cpu_data in params:
                p.data = cpu_data
                mod._parameters[name] = p
            for mod, name, cpu_buf in bufs:
                mod._buffers[name] = cpu_buf
            for mod, a in attrs:
                for k, v in a.items():
                    if v is _MISSING:
                        mod.__dict__.pop(k, None)
                    elif k in ("weight_function", "bias_function"):
                        mod.__dict__[k] = list(v)
                    else:
                        mod.__dict__[k] = v
            m = self.patcher.model
            m.model_lowvram, m.lowvram_patch_counter, m.model_loaded_weight_memory, m_dev, m.current_weight_patches_uuid, _, p_dev, offload_buf = state
            if m_dev is _MISSING:
                m.__dict__.pop("device", None)
            else:
                m.device = m_dev
            if p_dev is not _MISSING:
                self.patcher.current_device = p_dev
            if offload_buf is not _MISSING:
                m.model_offload_buffer_memory = offload_buf

    def _fast_load_torch_unet(self, dev: torch.device):
        # Streams CPU UNet parameters into <=64 MiB GPU slabs (ordered by ModelPatcher._load_list() so partially_unload
        # releases them incrementally) via double-buffered pinned DMA and merges standard LoRAs in-place on GPU, so
        # reForge/Neo's partially_load() only performs bookkeeping instead of 1,680 pageable copies.
        if self._torch_snap is None or dev.type != "cuda" or compat.pin_shared_memory(common.mm()):
            return
        entries = compat.load_list_entries(self.patcher)
        if entries is None:
            return
        model = self.patcher.model
        off = torch.device(self.patcher.offload_device)
        patches = getattr(self.patcher, "patches", None) or {}
        self.weights.refresh()
        use_lora = bool(patches) and self.weights.patches is patches and self.weights.module is getattr(model, "diffusion_model", None)
        prefix_dm = "diffusion_model."
        align256, align16 = lambda n: (n + 255) & ~255, compat.align16
        safe_dtypes = (torch.float16, torch.bfloat16, torch.float32, torch.float64, torch.int32, torch.int64, torch.uint8, torch.int8)
        lora_dtypes = (torch.float16, torch.bfloat16, torch.float32)

        param_refs = collections.Counter(id(p) for mod in model.modules() for p in mod._parameters.values() if p is not None)

        def _ok_param(mod, name, p, dtypes) -> bool:
            return (
                p.device == off
                and param_refs[id(p)] == 1
                and type(p.data) is torch.Tensor
                and p.data.dtype in dtypes
                and p.data.is_contiguous()
                and p.numel() > 0
                and not callable(getattr(mod, f"convert_{name}", None))
            )

        slab_cap = 64 << 20
        slab_groups, cur_direct, cur_lora, cur_bytes, lora_mods, seen_p = [], [], [], 0, [], set()
        for prefix, mod, param_names in entries:
            mod_patched, mod_direct = [], []
            for name in param_names:
                p = mod._parameters.get(name)
                if p is None or id(p) in seen_p:
                    continue
                seen_p.add(id(p))
                full_key = f"{prefix}.{name}" if prefix else name
                if full_key in patches:
                    mod_patched.append((name, full_key, p))
                elif _ok_param(mod, name, p, safe_dtypes):
                    d = p.data
                    nb = d.numel() * d.element_size()
                    mod_direct.append((p, d, nb, align256(nb)))
            # Patched modules without cast_weights/parameters_manual_cast are skipped by partially_unload(); leave to WebUI.
            if mod_patched and not compat.has_cast_weights(mod):
                continue
            mod_lora = []
            if mod_patched and use_lora and not compat.is_patched_weights(mod):
                cand, ok_mod = [], True
                for name, full_key, p in mod_patched:
                    if not full_key.startswith(prefix_dm) or not _ok_param(mod, name, p, lora_dtypes):
                        ok_mod = False
                        break
                    short = full_key[len(prefix_dm):]
                    items = self.weights.fast_lora(short) if self.weights.params.get(short) is p else None
                    if items is None or any((u.is_cuda and u.device != dev) or (dn.is_cuda and dn.device != dev) for u, dn, _ in items):
                        ok_mod = False
                        break
                    d = p.data
                    nb = d.numel() * d.element_size()
                    cand.append((full_key, p, d, items, nb, align256(nb)))
                if ok_mod and cand:
                    mod_lora = cand
                    lora_mods.append(mod)
            mod_bytes = sum(x[3] for x in mod_direct) + sum(x[5] for x in mod_lora)
            if mod_bytes == 0:
                continue
            if cur_bytes > 0 and cur_bytes + mod_bytes > slab_cap:
                slab_groups.append((cur_direct, cur_lora))
                cur_direct, cur_lora, cur_bytes = [], [], 0
            cur_direct.extend(mod_direct)
            cur_lora.extend(mod_lora)
            cur_bytes += mod_bytes
        if cur_bytes > 0:
            slab_groups.append((cur_direct, cur_lora))

        slab_sizes, direct_plan, lora_plan = [], [], []
        for slab_idx, (s_direct, s_lora) in enumerate(slab_groups):
            s_off = 0
            for p, d, nb, anb in s_direct:
                direct_plan.append((slab_idx, s_off, p, d, nb, anb))
                s_off += anb
            for full_key, p, d, items, nb, anb in s_lora:
                lora_plan.append((slab_idx, s_off, full_key, p, d, items, nb))
                s_off += anb
            slab_sizes.append(s_off)

        total_aligned = sum(slab_sizes)
        if total_aligned < (32 << 20):
            return

        slabs = []
        pins = lora_gbufs = copy_stream = compute_stream = None
        mutated = synced = failed = False
        try:
            with common.on_device(dev):
                slabs = [torch.empty(s_total, dtype=torch.uint8, device=dev) for s_total in slab_sizes]
                chunk = min(slab_cap, total_aligned)
                pins = [torch.empty(chunk, dtype=torch.uint8, pin_memory=True) for _ in range(2)]
                max_lora_bytes = max(
                    (
                        sum(align16(t.numel() * t.element_size()) for u, dn, _ in items for t in (u, dn) if not t.is_cuda)
                        for _, _, _, _, _, items, _ in lora_plan
                    ),
                    default=0,
                )
                if max_lora_bytes > 0:
                    lora_gbufs = [torch.empty(max_lora_bytes, dtype=torch.uint8, device=dev) for _ in range(2)]
                copy_stream = torch.cuda.Stream(device=dev)
                compute_stream = torch.cuda.current_stream(dev)
                ev_alloc = torch.cuda.Event()
                ev_alloc.record(compute_stream)
                copy_stream.wait_event(ev_alloc)
                ev_copy = [torch.cuda.Event() for _ in range(2)]
                ev_lora_use = [torch.cuda.Event() for _ in range(2)]
                slot_used, lora_used = [False, False], [False, False]

                slot, p_off, cur_slab, s_base = 0, 0, -1, 0

                def flush_direct():
                    nonlocal slot, p_off
                    if p_off <= 0:
                        return
                    with torch.cuda.stream(copy_stream):
                        slabs[cur_slab][s_base : s_base + p_off].copy_(pins[slot][:p_off], non_blocking=True)
                        ev_copy[slot].record(copy_stream)
                    slot_used[slot] = True
                    slot ^= 1
                    if slot_used[slot]:
                        ev_copy[slot].synchronize()
                    p_off = 0

                for slab_idx, s_off, p, d, nb, anb in direct_plan:
                    if slab_idx != cur_slab or p_off + anb > chunk:
                        flush_direct()
                        cur_slab, s_base = slab_idx, s_off
                    view = slabs[slab_idx][s_off : s_off + nb].view(d.dtype).view(d.shape)
                    if anb > chunk:
                        view.copy_(d)
                        s_base = s_off + anb
                    else:
                        pins[slot][p_off : p_off + nb].view(d.dtype).view(d.shape).copy_(d)
                        p_off += anb
                    mutated = True
                    p.data = view
                flush_direct()

                if lora_plan:
                    def stage_lora(idx):
                        slab_idx, off_s, full_key, p, d, items, nb = lora_plan[idx]
                        sview = slabs[slab_idx][off_s : off_s + nb].view(d.dtype).view(d.shape)
                        base_end = align16(nb)
                        l_tensors = [t if (t.is_cuda or t.is_contiguous()) else t.contiguous() for u, dn, _ in items for t in (u, dn)]
                        packed = compat.plan_pack(l_tensors, dev) if any(not t.is_cuda for t in l_tensors) else None
                        offsets, l_total, l_pin = packed if packed is not None else (None, 0, 0)
                        if base_end + l_pin > chunk:
                            return None, sview, d, items, full_key, p
                        sl = idx & 1
                        if slot_used[sl]:
                            ev_copy[sl].synchronize()
                        pbuf = pins[sl]
                        pbuf[:nb].view(d.dtype).view(d.shape).copy_(d)
                        if l_pin > 0:
                            compat.fill_pinned(l_tensors, offsets, pbuf[base_end:])
                        with torch.cuda.stream(copy_stream):
                            if lora_used[sl]:
                                copy_stream.wait_event(ev_lora_use[sl])
                            slabs[slab_idx][off_s : off_s + nb].copy_(pbuf[:nb], non_blocking=True)
                            if l_total > 0:
                                compat.dma_packed(l_tensors, offsets, l_total, l_pin, lora_gbufs[sl], pbuf[base_end:] if l_pin > 0 else None)
                            ev_copy[sl].record(copy_stream)
                        slot_used[sl] = True
                        gviews = compat.staged_views(l_tensors, offsets, lora_gbufs[sl]) if l_total > 0 else l_tensors
                        g_items = [(gviews[2 * i], gviews[2 * i + 1], sc) for i, (_, _, sc) in enumerate(items)]
                        return sl, sview, d, g_items, full_key, p

                    staged = stage_lora(0)
                    for idx in range(len(lora_plan)):
                        sl, sview, d, g_items, full_key, p = staged
                        if idx + 1 < len(lora_plan):
                            staged = stage_lora(idx + 1)
                        if sl is None:
                            sview.copy_(d)
                            g_ready = [(u if u.is_cuda else u.to(dev), dn if dn.is_cuda else dn.to(dev), sc) for u, dn, sc in g_items]
                            EffectiveWeights.apply_fast_lora(sview, g_ready, d.dtype, out=sview)
                            del g_ready
                        else:
                            compute_stream.wait_event(ev_copy[sl])
                            EffectiveWeights.apply_fast_lora(sview, g_items, d.dtype, out=sview)
                            ev_lora_use[sl].record(compute_stream)
                            lora_used[sl] = True
                        mutated = True
                        p.data = sview
                        self.patcher.backup[full_key] = _BackupWeight(d, False)

                copy_stream.synchronize()
                compute_stream.synchronize()
                synced = True
                for mod in lora_mods:
                    compat.mark_patched_weights(mod)
                self._torch_fast_loaded = True
        except BaseException as e:
            failed = True
            if isinstance(e, Exception):
                common.clear_traceback(e)
                logger.debug(f"Couldn't fast-upload PyTorch UNet weights; falling back to reForge loader: {e}")
            else:
                raise
        finally:
            if not synced:
                for s in (copy_stream, compute_stream):
                    if s is not None:
                        with contextlib.suppress(Exception):
                            s.synchronize()
            if failed:
                if mutated and self._torch_snap is not None:
                    with contextlib.suppress(Exception):
                        self._restore_torch_snap(self._torch_snap)
                slabs.clear()
                slabs = None
            pins = lora_gbufs = None

    def _unload_torch_weights(self, force: bool = False):
        snap, self._torch_snap = self._torch_snap, None
        fast_loaded, self._torch_fast_loaded = self._torch_fast_loaded, False
        if not force and not self._torch_partial and not fast_loaded:
            return
        self._torch_partial = False
        base_loaded = snap[3][2] if snap is not None else 0
        cur_uuid = getattr(self.patcher.model, "current_weight_patches_uuid", None)
        ext_unloaded = (
            snap is not None
            and cur_uuid != snap[3][4]
            and self.patcher.loaded_size() <= base_loaded
            and not _loaded_entries(self.patcher)
        )
        if not force and (ext_unloaded or (not fast_loaded and self.patcher.loaded_size() <= base_loaded)):
            self.weights.refresh(keep_act_scales=self._lora_transitioned)
            return
        restored = False
        if snap is not None and (force or fast_loaded or bool(_loaded_entries(self.patcher))):
            if getattr(self.patcher, "patches_uuid", None) == snap[3][5] and (force or cur_uuid == snap[3][4]):
                try:
                    dev = common.device()
                    if dev.type == "cuda":
                        with contextlib.suppress(Exception):
                            torch.cuda.synchronize(dev)
                    self._restore_torch_snap(snap)
                    restored = True
                except Exception as e:
                    logger.debug(f"Couldn't fast-restore temporary PyTorch UNet weights: {e}")
        snap = None
        if not restored:
            try:
                with torch.inference_mode():
                    self.patcher.partially_unload(self.patcher.offload_device, sys.maxsize)
            except Exception as e:
                logger.debug(f"Couldn't offload temporary PyTorch UNet weights: {e}")
        self.weights.refresh(keep_act_scales=self._lora_transitioned)
        common.mm().soft_empty_cache(force=True)

    def _rollback_torch_load(self):
        if self._torch_snap is not None:
            self._unload_torch_weights(force=True)
            return
        self._torch_partial = self._torch_fast_loaded = False
        with contextlib.suppress(Exception), torch.inference_mode():
            if hasattr(self.patcher, "detach"):
                self.patcher.detach()
            else:
                self.patcher.partially_unload(self.patcher.offload_device, sys.maxsize)
        with contextlib.suppress(Exception):
            self.weights.refresh(keep_act_scales=self._lora_transitioned)
        with contextlib.suppress(Exception):
            common.mm().soft_empty_cache(force=True)

    def _edit_dims(self, h: int, w: int, refs=None) -> dict:
        if self._dit_spec is None or not self._dit_spec.edit_mode:
            return {}
        r = _get_edit_context()[0] if refs is None else refs
        return dit_specs.edit_dims(self._dit_spec, h, w, r)

    def _select(self, b: int, h: int, w: int, context: int, edit_kw: dict = None):
        cur_key = self.model.record.key if (self.model is not None and self.model.loaded) else None
        ekw = edit_kw if edit_kw is not None else self._edit_dims(h, w)
        ekey = tuple(sorted(ekw.items())) if ekw else ()
        ckey = (b, h, w, context, cur_key, ekey)
        hit = self._select_cache.get(ckey)
        if hit is not None:
            return hit
        allow = self.arch.allow_context_repeat
        choice = profiles.select(self.shapes, b, h, w, context, prefer=self.preferred(), allow_context_repeat=allow, **ekw)
        if choice is None or cur_key is None or self.slots[choice[0]][0].key == cur_key:
            if choice is not None and cur_key is not None and len(self._select_cache) < 32:
                self._select_cache[ckey] = choice
            return choice
        # Prefer another engine already resident in VRAM over loading an unloaded one from RAM or disk.
        loaded = {i for i, (r, _) in enumerate(self.slots) if (m := _models.get(r.key)) is not None and m.loaded}
        if loaded:
            alt = profiles.select(self.shapes, b, h, w, context, prefer=loaded, allow_context_repeat=allow, **ekw)
            if alt is not None and alt[0] in loaded:
                return alt
        return choice

    def _joint_record(self, shapes: list):
        if not shapes:
            return None
        allow = self.arch.allow_context_repeat
        refs = _get_edit_context()[0] if (self._dit_spec is not None and self._dit_spec.edit_mode) else ()
        valid = sorted(
            i for i, (r, _) in enumerate(self.slots)
            if all(
                any(profiles.fit(s, b, h, w, ctx, allow_context_repeat=allow, **self._edit_dims(h, w, refs)) is not None for s in r.profile_shapes)
                for b, h, w, ctx in shapes
            )
        )
        if not valid:
            return None
        hb, hh, hw, hctx = max(shapes, key=lambda t: t[0] * t[1] * t[2])
        subset = [self.shapes[i] for i in valid]
        pref = {k for k, i in enumerate(valid) if (m := _models.get(self.slots[i][0].key)) is not None and m.loaded}
        choice = profiles.select(subset, hb, hh, hw, hctx, prefer=pref, allow_context_repeat=allow, **self._edit_dims(hh, hw, refs))
        return self.slots[valid[choice[0]]][0] if choice is not None else None

    def _covers_anchor(self, record) -> bool:
        if self._anchor is None:
            return False
        ab, ah, aw, actx, _ = self._anchor
        ekw = self._edit_dims(ah, aw)
        return any(profiles.fit(s, ab, ah, aw, actx, allow_context_repeat=self.arch.allow_context_repeat, **ekw) is not None for s in record.profile_shapes)

    def _anchor_act_bytes(self) -> int:
        if self.model is None:
            return 0
        if self._anchor is None:
            return _call_vram(self.model, self.patcher, self._x_shape)
        ab, ah, aw, _, _ = self._anchor
        if self.model.loaded and self._covers_anchor(self.model.record):
            anchor_model = self.model
        else:
            slot_keys = {r.key for r, _ in self.slots}
            anchor_model = next(
                (m for m in _models.values() if m.loaded and m.record.key in slot_keys and self._covers_anchor(m.record)),
                self.model,
            )
        return _call_vram(anchor_model, self.patcher, self.arch.latent_shape(ab, ah, aw, self.channels), unet_batch=ab)

    def _would_evict_current(self, target: TrtModel, want_shallow: bool, call_shape: tuple) -> bool:
        if target.record.key in self._evicts_anchor:
            return True
        need = self._need_for(target, want_shallow, call_shape, min_calls=self._anchor_act_bytes())
        active = {k for k, ev in self._engine_eval.items() if (self._eval_id - ev) <= 2} | {self.model.record.key}
        other_engines = sum(
            other.loaded_size() for other in _models.values()
            if other is not target and other.record.key not in active and other.loaded and other.load_device == target.load_device
        )
        act_bytes = _arena_bytes(self.model)
        avail = _obtainable(target.load_device, keep=[target, *self._cnet_models], engines=False, at_least=need - other_engines - act_bytes) + other_engines + act_bytes
        return avail < need

    def _torch_act_bytes(self, shape: tuple) -> int:
        sb, sh, sw, _ = shape
        est = _call_bytes_for(self.arch, self.patcher, sb, sh, sw, self.model.record.precision if self.model is not None else None)
        full_shape = list(self.arch.latent_shape(sb, sh, sw, self.channels))
        with contextlib.suppress(Exception):
            model = self.patcher.model
            fn = getattr(type(model), "memory_required", None)
            if callable(fn):
                pt = fn(model, full_shape)
            else:
                saved = model.__dict__.pop("memory_required", _MISSING)
                try:
                    pt = self.patcher.memory_required(full_shape)
                finally:
                    if saved is not _MISSING:
                        model.__dict__["memory_required"] = saved
            if pt and pt != float("inf"):
                est = max(est, int(pt))
        return est

    def _can_coexist_torch(self, dev, shape: tuple) -> tuple:
        if self._no_coexist or self.model is None:
            return False, 0, 0
        headroom = max(common.padded(self._anchor_act_bytes()), common.padded(self._torch_act_bytes(shape)), 1024 << 20)
        missing = 0 if self._torch_partial else max(0, self.patcher.model_size() - self.patcher.loaded_size())
        want = headroom + missing
        return _obtainable(dev, keep=[self.patcher, *self._cnet_models], engines=False, at_least=want) >= want, headroom, missing

    def _ensure_torch_loaded(self, dev, act_room: int, missing: int, keep, *, partial_ok: bool, err_msg: str):
        if not self._torch_partial and missing > 0:
            loading = False
            try:
                had = common.make_room(missing + act_room, dev, keep)
                budget = min(max(0, had - act_room), missing) if partial_ok else missing
                if budget > 0:
                    self._snapshot_torch_cpu()
                    full = budget >= missing
                    loading = True
                    with torch.inference_mode():
                        if full:
                            self._fast_load_torch_unet(dev)
                        # +1 MiB triggers reForge's full_load branch (strict >), avoiding lowvram tail-module loops.
                        loaded = self.patcher.partially_load(dev, extra_memory=missing + (1 << 20) if full else budget)
                    self._torch_partial = loaded > 0
            except BaseException as e:
                if loading:
                    self._rollback_torch_load()
                if not isinstance(e, Exception):
                    raise
                common.clear_traceback(e)
                if not loading:
                    self._unload_torch_weights(force=True)
                logger.debug(f"{err_msg}: {e}")
                self.fall_back(f"{err_msg} ({e})", _unexpected(e))
        elif self._torch_partial and common.free(dev, at_least=act_room) < act_room:
            common.make_room(act_room, dev, keep)

    def _call_torch(self, why: str, shape: tuple):
        dev = common.device()
        if self.model is not None and self.model.loaded:
            self.model.engine.release_activations()
        coexist, headroom, missing = self._can_coexist_torch(dev, shape)
        if coexist:
            if not self._torch_logged:
                self._torch_logged = True
                logger.info(f"Running side calls on PyTorch while keeping the {self.model.name} in VRAM ({why}).")
            self._ensure_torch_loaded(
                dev, headroom, missing, _loaded_entries(self.patcher, *self._cnet_models, engines=True),
                partial_ok=False, err_msg=f"Couldn't run a side call beside the {self.model.name}",
            )
            raise _CallTorch()
        self._enter_torch_mode(why, shape)
        raise _CallTorch()

    def _enter_torch_mode(self, why: str, shape: tuple):
        name = self.model.name if self.model is not None else "engine"
        if not self._torch_logged:
            self._torch_logged = True
            logger.info(f"Pausing the {name} for PyTorch while mixed sizes run ({why}); TensorRT will resume once sizes settle.")
        if self.schedule is not None:
            self.schedule.deep.clear()
            self.schedule._missed.clear()
        if self.dit_speed is not None:
            self.dit_speed.release()
        self._hold(self.patcher, *self._cnet_models)
        for m in list(_models.values()):
            if m.loaded or m.opened:
                _unload(m, keep=m.loaded)
        self.model = None
        self._synced.clear()
        self._torch_mode = True
        if self._cur_eval_id != self._eval_id:
            self._cur_eval_id, self._cur_eval_shapes = self._eval_id, []
        if shape not in self._cur_eval_shapes:
            self._cur_eval_shapes.append(shape)
        self._torch_joint_key = None
        self._torch_stable_evals = 0
        dev = common.device()
        missing = max(0, self.patcher.model_size() - self.patcher.loaded_size())
        sb, _, sh, sw = self.arch.spatial(self.shape)
        act_room = common.padded(max(self._torch_act_bytes((sb, sh, sw, 0)), self._torch_act_bytes(shape)))
        self._ensure_torch_loaded(
            dev, act_room, missing, _loaded_entries(self.patcher, *self._cnet_models),
            partial_ok=True, err_msg=f"Couldn't run PyTorch while {name} was paused",
        )

    def _activate(self, record, x, *, padded: int = None, call_shape: tuple = None, fit: bool = True):
        if fit:
            _fits(model_for(record), self, x, unet_batch=padded)
        model = self.use(record, call_shape)
        if fit:
            _make_room_for_activations(model, self.patcher, x, unet_batch=padded)
        return model

    def _maybe_resume_torch_mode(self, x, b: int, h: int, w: int, ctx_len: int, cur_shape: tuple, edit_kw: dict = None):
        if self._eval_id == self._cur_eval_id:
            if cur_shape not in self._cur_eval_shapes:
                self._cur_eval_shapes.append(cur_shape)
            raise _CallTorch()
        prev_shapes = self._cur_eval_shapes
        self._cur_eval_id, self._cur_eval_shapes = self._eval_id, [cur_shape]
        joint = self._joint_record(prev_shapes)
        if joint is None:
            self._torch_joint_key, self._torch_stable_evals = None, 0
            raise _CallTorch()
        if joint.key == self._torch_joint_key:
            self._torch_stable_evals += 1
        else:
            self._torch_joint_key, self._torch_stable_evals = joint.key, 1
        multi = len({(sh, sw) for _, sh, sw, _ in prev_shapes}) > 1
        if self._remaining_steps is None:
            enough_left = True
        elif multi:
            enough_left = self._remaining_steps >= 5
        elif self._sched is not None:
            enough_left = self._remaining_steps >= 6
        else:
            enough_left = self._remaining_steps * self._evals_per_step >= 16
        if self._torch_resumes < 2 and enough_left and (multi or self._torch_stable_evals >= 2):
            ekw = edit_kw if edit_kw is not None else self._edit_dims(h, w)
            fit_cur = profiles.select(joint.profile_shapes, b, h, w, ctx_len, allow_context_repeat=self.arch.allow_context_repeat, **ekw)
            if fit_cur is not None:
                self._resume_from_torch_mode(joint, x, fit_cur[1])
                slot_idx = next(i for i, (r, j) in enumerate(self.slots) if r.key == joint.key and j == fit_cur[0])
                return (slot_idx, fit_cur[1], fit_cur[2])
            self._torch_joint_key, self._torch_stable_evals = None, 0
        raise _CallTorch()

    def _resume_from_torch_mode(self, record, x, padded: int):
        self._torch_mode = False
        self._torch_joint_key = None
        self._torch_stable_evals = 0
        self._torch_resumes += 1
        self._anchor = None
        self._last_anchor_eval = -1
        self._evicts_anchor.clear()
        self._engine_eval.clear()
        logger.info(f"Resuming TensorRT on the {record.arch.name} {record.label}.")
        _, _, xh, xw = self.arch.spatial(x.shape)
        xh, xw = _padded_hw(self.arch, xh, xw)
        try:
            with self.tracker.park() if self.tracker is not None else contextlib.nullcontext():
                self._unload_torch_weights()
                self._activate(record, x, padded=padded, call_shape=(padded, xh, xw))
        except Exception as e:
            _drop_unloaded(record)
            self.fall_back(f"Couldn't resume the {record.arch.name} {record.label} ({e})", _unexpected(e))

    def _wants_shallow(self, model: TrtModel) -> bool:
        return bool(self.schedule is not None and model.hacks is not None and not model.shallow_failed)

    def use(self, record, call_shape=None):
        global _use_tick
        model = model_for(record)
        want_shallow = self._wants_shallow(model)
        freshly_synced = False
        if model is not self.model or not model.loaded:
            was_loaded = model.loaded
            if not was_loaded:
                self._synced.pop(record.key, None)
            self._hold()
            for other in list(_models.values()):
                if other is not model and other.opened and not other.loaded:
                    _unload(other, keep=False)
            others = sorted(
                (other for other in _models.values() if other is not model and other.loaded),
                key=lambda m: _use_order.get(m.record.key, 0),
            )
            base_need = self._need_for(model, want_shallow, call_shape) if (others or was_loaded) else 0
            can_reuse_arena = was_loaded and not (want_shallow and not model.shallow_loaded) and model.engine is not None
            cur_need = lambda: max(0, base_need - _arena_bytes(model)) if can_reuse_arena else base_need
            need = cur_need()
            need_room = need > 0 and (not was_loaded or common.free(model.load_device, at_least=need) < need)
            if need_room and others:
                while others:
                    need = cur_need()
                    if need <= 0 or _obtainable(model.load_device, keep=[model, self.patcher, *self._cnet_models], engines=False, at_least=need) >= need:
                        break
                    _unload(others.pop(0))
            need = cur_need()
            if was_loaded and need_room and need > 0 and common.free(model.load_device, at_least=need) < need:
                common.make_room(need, model.load_device, _loaded_entries(model, self.patcher, *self._cnet_models, engines=True))
            model.weights = self.weights
            model.want_shallow = want_shallow
            model._keep_act_scales = self._lora_transitioned
            sync_before = getattr(model, "_sync_seq", 0)
            try:
                with torch.inference_mode(), _keeping(self.patcher, *self._cnet_models):
                    common.register(model)
            finally:
                model._keep_act_scales = False
            freshly_synced = getattr(model, "_sync_seq", 0) != sync_before
            if was_loaded and _use_order.get(record.key) != _use_tick:
                refits.used(record.key)
            self.model = model
            self._hold(model, self.patcher, *self._cnet_models)
        _last_used[self.arch_id] = record.key
        _use_tick += 1
        _use_order[record.key] = _use_tick
        uuid = getattr(self.patcher, "patches_uuid", None)
        if freshly_synced:
            if uuid is not None:
                self._synced[record.key] = (uuid, model.shallow_loaded)
            self._lora_synced.add(record.key)
        elif uuid is None or self._synced.get(record.key) != (uuid, model.shallow_loaded) or not model.applied.get("unet"):
            model.sync(keep_act_scales=True) if self._lora_transitioned else model.sync()
            if uuid is not None:
                self._synced[record.key] = (uuid, model.shallow_loaded)
            self._lora_synced.add(record.key)
        elif self._sched_lora_handles and record.key not in self._lora_synced:
            model.sync(keep_act_scales=True) if self._lora_transitioned else model.sync()
            self._lora_synced.add(record.key)
        if self._wants_shallow(model) and not model.shallow_loaded:
            model.want_shallow = True
            try:
                with torch.inference_mode():
                    model.load_shallow(keep_act_scales=self._lora_transitioned)
            except Exception as e:
                notify(f"Couldn't load the Speed Hacks part of the {model.name}, so it runs without Speed Hacks: {e}")
            else:
                if uuid is not None and model.shallow_loaded:
                    self._synced[record.key] = (uuid, True)
        return model

    def preferred(self) -> set:
        if self.model is not None and self.model.loaded:
            key = self.model.record.key
            return {i for i, (r, _) in enumerate(self.slots) if r.key == key}
        key = _last_used.get(self.arch_id)
        if key is None:
            return set()
        keys = {key} | {r.key for r, _ in self.slots if (m := _models.get(r.key)) is not None and m.loaded}
        return {i for i, (r, _) in enumerate(self.slots) if r.key in keys}

    def _hold(self, *models):
        if self._keep is not None:
            with contextlib.suppress(ValueError):
                _kept.remove(self._keep)
            self._keep = None
        if models:
            self._keep = tuple(models)
            _kept.append(self._keep)

    def _watch_apply_model(self, model):
        # fresh.Tracker takes x and sigma from apply_model: in FP32, and as the UNet gets them. For DiTs, captures
        # sigma directly for DiTSchedule. A wrapper left by a pass that didn't end is removed first.
        stale = model.__dict__.get("apply_model")
        if hasattr(stale, "_trt_before"):
            self._put_apply_model(model, stale._trt_before)
        before = model.__dict__.get("apply_model")
        original = model.apply_model

        def apply_model(*args, **kwargs):
            prev_sigma = self._apply_sigma
            if self.dit_speed is not None and self.dit_speed.active:
                self._apply_sigma = args[1] if len(args) > 1 else kwargs.get("t")
            if self.schedule is not None and self.tracker is not None and self.schedule.active:
                with self._speed_hacks():
                    x = args[0] if args else kwargs.get("x")
                    t = args[1] if len(args) > 1 else kwargs.get("t")
                    self.tracker.see(x, t)
            try:
                return original(*args, **kwargs)
            finally:
                self._apply_sigma = prev_sigma

        apply_model._trt_before = before
        model.apply_model = apply_model
        self._watching = True

    @property
    def _sched(self):
        return self.schedule if self.schedule is not None else self.dit_speed

    def _release_speed_hacks(self):
        for obj in (self.schedule, self.tracker, self.dit_speed):
            if obj is not None:
                obj.release()
        self.schedule = self.tracker = self.dit_speed = None

    @contextlib.contextmanager
    def _speed_hacks(self, rethrow_oom: bool = False):
        from . import engine as engine_mod

        # Speed Hacks' own work: an error in it turns them off for the rest of the pass, and the engine keeps running
        engine_mod.LOGGER.clear()
        failures = gpu.failures()
        try:
            yield
        except Fallback:
            raise
        except Exception as e:
            if _is_oom(e, failures):
                if rethrow_oom:
                    if isinstance(e, torch.cuda.OutOfMemoryError):
                        raise
                    raise torch.cuda.OutOfMemoryError(str(e)) from None
                self.drop_speed_hacks("Speed Hacks ran out of VRAM")
            else:
                self.drop_speed_hacks(f"Speed Hacks failed ({e})", _unexpected(e))

    def drop_speed_hacks(self, reason: str, error: Exception = None):
        notify(f"{reason}, so the rest of this pass runs without them.", error)
        self._release_speed_hacks()

    @staticmethod
    def _put_apply_model(model, value):
        if value is None:
            model.__dict__.pop("apply_model", None)
        else:
            model.apply_model = value

    def _restore(self):
        self.patcher.model.__dict__.pop("memory_required", None)
        if self._watching:
            self._watching = False
            current = self.patcher.model.__dict__.get("apply_model")
            if hasattr(current, "_trt_before"):
                self._put_apply_model(self.patcher.model, current._trt_before)
        self._hold()
        self._torch_partial = self._torch_fast_loaded = self._no_coexist = self._torch_mode = False
        self._torch_snap = self._torch_joint_key = self._apply_sigma = None
        self._rope_cache.clear()
        self._skip_masks.clear()
        self._ctrl_zero_slab = None
        self._select_cache.clear()
        self._ctx_rep_cache = None
        self._moss_ref_kv_cache = None
        if self.model is not None and self.model.loaded:
            self.model.engine.release_activations()
        else:
            _release_unet_arena(common.device())
        self._release_speed_hacks()
        for model in _models.values():
            if model.weights is self.weights:
                model.weights = None  # don't keep this checkpoint alive
        if self.weights is not None:
            self.weights.params.clear()

    def _hint_batching(self):
        # Override memory_required for the pass: 0 when TRT covers the batch, real estimate in _torch_mode, inf when no profile covers it.
        shapes, arch, model = self.shapes, self.arch, self.patcher.model
        base_fn = getattr(type(model), "memory_required", None)
        base_takes_cond = False
        if callable(base_fn):
            with contextlib.suppress(TypeError, ValueError):
                params = list(inspect.signature(base_fn).parameters.values())
                base_takes_cond = len(params) >= 3 or any(
                    p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD) for p in params
                )

        def memory_required(input_shape, cond_shapes={}):
            b, _, h, w = arch.spatial(input_shape)
            h, w = _padded_hw(arch, h, w)
            lengths = [int(s[1]) if arch.context_extra else math.prod(s[1:-1]) for s in cond_shapes.get("c_crossattn", ()) if len(s) >= 3]
            if not arch.allow_context_repeat:
                if len(set(lengths)) > 1:
                    return float("inf")
                context = lengths[0] if lengths else None
            else:
                context = math.lcm(*lengths) if lengths else None
            ekw = self._edit_dims(h, w)
            if profiles.select(shapes, b, h, w, context, allow_context_repeat=arch.allow_context_repeat, **ekw) is None:
                return float("inf")
            if self._torch_mode and callable(base_fn):
                return base_fn(model, input_shape, cond_shapes) if base_takes_cond else base_fn(model, input_shape)
            return 0

        model.memory_required = memory_required

    def end(self):
        self._unload_torch_weights()
        self._restore()
        common.memory("after the sampling pass")
        from .engine import profile_report

        profile_report("sampling pass")
        hacks = self.started
        hacks_used = False
        if isinstance(hacks, dit_speed.DiTSchedule):
            if hacks.shallow_calls or hacks.tier1_calls:
                hacks_used = True
                total = hacks.shallow_calls + hacks.full_calls + hacks.cfg_unbatched_calls
                parts = [
                    msg for flag, msg in (
                        (hacks.shallow_calls, f"skipped {hacks.shallow_calls} full"),
                        (hacks.cfg_unbatched_calls, f"saved {hacks.cfg_unbatched_calls} CFG-uncond"),
                        (hacks.cfg_batched_calls, f"halved {hacks.cfg_batched_calls} batched-CFG"),
                    ) if flag
                ]
                logger.info(f"Speed Hacks {', '.join(parts)} of {total} {self.arch.name} calls.")
        elif hacks is not None and hacks.shallow_calls:
            hacks_used = True
            logger.info(f"Speed Hacks ran {hacks.shallow_calls} of {hacks.shallow_calls + hacks.full_calls} UNet calls on the shallow engine.")
        if self._diag_entry is not None:
            backend = "pytorch" if (self.fallback and self._calls_trt == 0) else ("mixed" if (self._calls_torch > 0 or self.fallback) else "tensorrt")
            _update_pass_diag(
                self._diag_entry,
                backend=backend,
                calls_trt=self._calls_trt,
                calls_torch=self._calls_torch,
                speed_hacks="active" if hacks_used else "off",
                precision=(self.model.record.precision if self.model is not None else self._diag_entry.get("precision", "")),
                engine=(self.model.name if self.model is not None else self._diag_entry.get("engine", "")),
            )
        if not hacks_used:
            return
        if hacks.checks:
            logger.debug("Speed Hacks checks (call, age, error): " + ", ".join(f"{i} {a} {e:.4f}" for i, a, e in hacks.checks))
        _note_speed_hacks(hacks)

    def fall_back(self, reason: str, error: Exception = None):
        self.fallback = reason
        if self._diag_entry is not None:
            _update_pass_diag(
                self._diag_entry,
                backend="mixed" if self._calls_trt > 0 else "pytorch",
                calls_trt=self._calls_trt,
                calls_torch=self._calls_torch,
                fallback_stage="runtime",
                fallback_category="oom" if "vram" in reason.lower() else "runtime",
                fallback_reason=reason,
            )
        _write_infotext_pass(mode="PyTorch fallback", fallback=reason)
        notify(f"{reason}, so the rest of this pass runs on PyTorch.", error)
        if self._torch_fast_loaded:
            self._unload_torch_weights()
        self._restore()
        _load_torch_unet(self.patcher, self.shape)
        raise Fallback(reason)

    def _dit_sigma_for(self, timesteps: torch.Tensor, b: int) -> torch.Tensor:
        if self._apply_sigma is not None:
            st = torch.as_tensor(self._apply_sigma, device=timesteps.device, dtype=torch.float32).reshape(-1)
            if st.numel() in (1, b):
                return st.expand(b)
        sig = dit_speed.sigma_from_timesteps(self.dit_speed.predictor, timesteps).reshape(-1)
        return sig[:b] if sig.numel() >= b else (sig.expand(b) if sig.numel() == 1 else sig[-1:].expand(b))

    def _prepare_moss_ref_kv(self, extra_conds):
        if self.arch.kind != "moss_image" or not extra_conds or not extra_conds.get("ref_latents"):
            return extra_conds
        if extra_conds.get("ref_kv") is not None:
            return extra_conds
        dev = self.model.load_device
        dtype = self.model.model_dtype()
        refs = extra_conds["ref_latents"]
        rkv = None
        if compat.is_neo() and not self._lora_transitioned:
            with contextlib.suppress(Exception):
                from backend.args import dynamic_args as dyn

                cand = getattr(dyn, "moss_ref_kv", None)
                if isinstance(cand, torch.Tensor) and cand.ndim == 5:
                    n_ref = sum(int(r.shape[-2]) * int(r.shape[-1]) for r in refs)
                    b_ref = max(int(r.shape[0]) for r in refs)
                    if (
                        cand.shape[0] in (1, b_ref)
                        and cand.shape[1] == dit_specs._moss_layers(self.module)
                        and cand.shape[2] == 2
                        and cand.shape[3] == n_ref
                        and cand.shape[4] == dit_specs._moss_hidden_dim(self.module)
                    ):
                        rkv = cand
        if rkv is None:
            ref_sig = tuple((tuple(r.shape), r.data_ptr(), common.tensor_version(r)) for r in refs)
            cached = getattr(self, "_moss_ref_kv_cache", None)
            if cached is not None and cached[0] == ref_sig:
                rkv = cached[1]
            else:
                rkv = dit.moss_preprocess_refs_streaming(self.module, self.weights, refs, dtype, dev)
                self._moss_ref_kv_cache = (ref_sig, rkv)
        if rkv.device != dev or rkv.dtype != dtype or not rkv.is_contiguous():
            rkv = rkv.to(device=dev, dtype=dtype).contiguous()
        return {**extra_conds, "ref_kv": rkv}

    def _ensure_ctrl_zero_slab(self, max_bytes: int, dev) -> torch.Tensor:
        need = max(int(max_bytes), 16)
        slab = self._ctrl_zero_slab
        if slab is None or slab.device != dev or slab.numel() < need:
            slab = torch.zeros((need,), dtype=torch.uint8, device=dev)
            self._ctrl_zero_slab = slab
        return slab

    @staticmethod
    def _ctrl_zero_view(slab: torch.Tensor, b: int, ch: int, th: int, tw: int, dtype: torch.dtype) -> torch.Tensor:
        nbytes = b * ch * th * tw * dtype.itemsize
        z = slab[:nbytes].view(dtype).view(b, ch, th, tw)
        z._trt_static_zero = True
        return z

    def _populate_control_feed(self, feed: dict, control, b: int, padded: int, h: int, w: int, profile: int):
        raw_slots = (getattr(self.model.record, "meta", None) or {}).get("ctrl_slots") if self.model is not None else None
        if not raw_slots:
            if control is not None:
                self.fall_back("TensorRT engines can't apply ControlNet")
            return
        dev = self.model.load_device
        dtype = self.model.model_dtype()
        itemsize = dtype.itemsize
        prof_shapes = self.model.record.profile_shapes[profile]
        slot_dims = []
        max_zero_bytes = 0
        for slot in raw_slots:
            cname = slot["name"]
            ch = int(slot["channels"])
            sc = max(1, int(slot["scale"]))
            th, tw = max(1, math.ceil(h / sc)), max(1, math.ceil(w / sc))
            bounds = prof_shapes.get(cname)
            if bounds is not None and (
                padded < bounds[0][0] or padded > bounds[2][0]
                or th < bounds[0][2] or th > bounds[2][2]
                or tw < bounds[0][3] or tw > bounds[2][3]
            ):
                self.fall_back(f"ControlNet tensor for {cname} ({padded}x{ch}x{th}x{tw}) is outside profile bounds")
            slot_dims.append((slot, cname, ch, th, tw))
            nbytes = padded * ch * th * tw * itemsize
            if nbytes > max_zero_bytes:
                max_zero_bytes = nbytes
        if control is None:
            slab = self._ensure_ctrl_zero_slab(max_zero_bytes, dev)
            for _, cname, ch, th, tw in slot_dims:
                feed[cname] = self._ctrl_zero_view(slab, padded, ch, th, tw, dtype)
            return
        if not isinstance(control, dict):
            self.fall_back("Unsupported ControlNet payload")
        in_list = control.get("input") or ()
        mid_list = control.get("middle") or ()
        out_list = control.get("output") or ()
        n_in = len(getattr(self.module, "input_blocks", ()))
        n_out = len(getattr(self.module, "output_blocks", ()))
        supported_in = {int(s["index"]) for s in raw_slots if s["kind"] == "input"}
        supported_out = {int(s["index"]) for s in raw_slots if s["kind"] == "output"}
        has_mid_slot = any(s["kind"] == "middle" for s in raw_slots)
        for idx in range(min(n_in, len(in_list))):
            if in_list[len(in_list) - 1 - idx] is not None and idx not in supported_in:
                self.fall_back(f"ControlNet input injection at block {idx} isn't supported by this engine")
        if mid_list and mid_list[-1] is not None and not has_mid_slot:
            self.fall_back("ControlNet middle injection isn't supported by this engine")
        for idx in range(min(n_out, len(out_list))):
            if out_list[len(out_list) - 1 - idx] is not None and idx not in supported_out:
                self.fall_back(f"ControlNet output injection at block {idx} isn't supported by this engine")
        slab = None
        for slot, cname, ch, th, tw in slot_dims:
            kind = slot["kind"]
            idx = int(slot["index"])
            if kind == "input":
                raw = in_list[len(in_list) - 1 - idx] if idx < len(in_list) else None
            elif kind == "middle":
                raw = mid_list[-1] if mid_list else None
            else:
                raw = out_list[len(out_list) - 1 - idx] if idx < len(out_list) else None
            if raw is None:
                if slab is None:
                    slab = self._ensure_ctrl_zero_slab(max_zero_bytes, dev)
                feed[cname] = self._ctrl_zero_view(slab, padded, ch, th, tw, dtype)
                continue
            if not isinstance(raw, torch.Tensor) or raw.ndim != 4 or raw.shape[1] != ch or raw.shape[0] not in (1, b):
                self.fall_back(f"ControlNet tensor for {cname} has shape {tuple(raw.shape) if isinstance(raw, torch.Tensor) else type(raw).__name__}")
            if raw.shape[-2] != th or raw.shape[-1] != tw:
                raw = torch.nn.functional.interpolate(raw.float(), size=(th, tw), mode="bicubic", align_corners=False)
            t = raw.to(device=dev, dtype=dtype)
            if t.shape[0] == 1 and padded > 1:
                t = t.expand(padded, ch, th, tw).contiguous()
            elif t.shape[0] < padded:
                t = t.repeat(-(-padded // t.shape[0]), 1, 1, 1)[:padded].contiguous()
            else:
                t = t.contiguous()
            feed[cname] = t

    def _build_feed(self, x, timesteps, context, y, b: int, h: int, w: int, padded: int, repeats: int, extra_conds=None, skip_blocks: tuple = (), profile: int = 0) -> dict:
        t = timesteps.reshape(-1)
        if repeats > 1:
            cver = common.tensor_version(context)
            hit = self._ctx_rep_cache
            if cver is not None and hit is not None and hit[0] is context and hit[1] == cver and hit[2] == repeats:
                ctx_t = hit[3]
            else:
                ctx_t = context.repeat(1, repeats, 1)
                self._ctx_rep_cache = (context, cver, repeats, ctx_t) if cver is not None else None
        else:
            ctx_t = context
        feed = {
            "sample": x,
            "timesteps": t if t.shape[0] == b else t.expand(b),
            "encoder_hidden_states": ctx_t,
        }
        if y is not None and self.takes_y:
            feed["y"] = y if y.shape[0] == b else y.expand(b, *y.shape[1:])
        if self.takes_guidance and extra_conds and extra_conds.get("guidance") is not None:
            g = extra_conds["guidance"].reshape(-1).float()
            feed["guidance"] = g if g.shape[0] == b else g.expand(b)
        spec = self._dit_spec
        if spec is not None and spec.runtime_extra_feed is not None:
            spec.runtime_extra_feed(self.arch, self.module, feed, h, w, self._rope_cache, self.model.load_device, extra_conds=extra_conds)
        if not self.arch.is_dit:
            self._populate_control_feed(feed, (extra_conds or {}).get("control"), b, padded, h, w, profile)
        if skip_blocks and self.skip_count > 0:
            dev = self.model.load_device
            mkey = (skip_blocks, str(dev))
            mask = self._skip_masks.get(mkey)
            if mask is None:
                if len(self._skip_masks) >= 16:
                    self._skip_masks.clear()
                mask = torch.zeros((self.skip_count,), device=dev, dtype=torch.bool)
                mask[list(skip_blocks)] = True
                self._skip_masks[mkey] = mask
            feed["skip"] = mask
        if padded > b:
            no_rep = spec.no_batch_repeat if spec is not None else frozenset()
            feed = {
                k: v
                if (k in no_rep or (k.startswith("ctrl_") and v.shape[0] == padded) or (k in ("ref_tokens", "ref_kv") and v.shape[0] == 1))
                else v.repeat(-(-padded // b), *([1] * (v.dim() - 1)))[:padded]
                for k, v in feed.items()
            }
        return feed

    def _note_evictions(self, evicted: list, record, vol: int):
        if self._covers_anchor(record) or vol > self._anchor[4]:
            self._evicts_anchor.update(evicted)
        else:
            self._evicts_anchor.add(record.key)

    def run(self, x, timesteps, context, y, cond_or_uncond=None, extra_conds=None, skip_blocks: tuple = ()):
        if self._sched_lora_handles:
            cur_strengths = tuple(float(e[0]) for e in self._sched_lora_handles)
            if cur_strengths != self._sched_lora_strengths:
                self._sched_lora_strengths = cur_strengths
                self._lora_transitioned = True
                self._moss_ref_kv_cache = None
                self.weights.refresh(keep_act_scales=True)
                self._synced.clear()
                self._lora_synced.clear()
                if self.schedule is not None:
                    self.schedule.reset_weights()
                if self.dit_speed is not None:
                    self.dit_speed.reset_weights()
        orig_spatial = None
        spec = self._dit_spec
        if spec is not None:
            if spec.context_ndim == 3 and context.ndim > 3:
                context = context.reshape(context.shape[0], -1, context.shape[-1])
            ps = spec.patch_spatial
            if ps > 1:
                orig_h, orig_w = x.shape[-2], x.shape[-1]
                pad_h, pad_w = (-orig_h) % ps, (-orig_w) % ps
                if pad_h or pad_w:
                    orig_spatial = (x.shape[2], orig_h, orig_w) if x.ndim == 5 else (orig_h, orig_w)
                    pad_spec = (0, pad_w, 0, pad_h, 0, 0) if x.ndim == 5 else (0, pad_w, 0, pad_h)
                    x = torch.nn.functional.pad(x, pad_spec, mode=spec.pad_mode)
        b, c, h, w = self.arch.spatial(x.shape)
        ds = self.arch.downscale
        exp_ctx_ndim = spec.context_ndim if spec is not None else 3
        if c != self.channels or context.ndim != exp_ctx_ndim or context.shape[-1] != self.context_dim or tuple(context.shape[2:-1]) != self.arch.context_extra:
            self.fall_back(f"The model was given {c} input channels and {tuple(context.shape[2:])}-wide prompts, but the engine takes {self.channels} and {(*self.arch.context_extra, self.context_dim)}")
        if y is not None and self.takes_y and (y.ndim != 2 or y.shape[0] not in (1, b) or y.shape[1] != self.arch.adm_channels):
            self.fall_back(f"The model was given a conditioning vector of shape {tuple(y.shape)}, which doesn't match the engine's ({b}, {self.arch.adm_channels})")
        ctx_len = context.shape[1]
        refs = (extra_conds or {}).get("ref_latents") or ()
        edit_kw = self._edit_dims(h, w, refs)
        cur_shape = (b, h, w, ctx_len)
        if self._deferred:
            xb, _, xh, xw = self.arch.spatial(self._x_shape)
            cand = self.arch.latent_shape(max(b, xb * 2), h, w, c) if (h, w) == (xh, xw) else tuple(x.shape)
            sb, _, sh, sw = self.arch.spatial(self.shape)
            cb, _, ch, cw = self.arch.spatial(cand)
            if not self._deferred_seen or cb * ch * cw >= sb * sh * sw:
                self.shape = cand
                self._deferred_seen = True
        resumed_choice = self._maybe_resume_torch_mode(x, b, h, w, ctx_len, cur_shape, edit_kw) if self._torch_mode else None
        if self._eval_id != self._cur_eval_id:
            self._cur_eval_id, self._cur_eval_shapes = self._eval_id, []
        if cur_shape not in self._cur_eval_shapes:
            self._cur_eval_shapes.append(cur_shape)
        choice = resumed_choice if resumed_choice is not None else self._select(b, h, w, ctx_len, edit_kw)
        anchor_recent = self.model is not None and self.model.loaded and self._anchor is not None and (self._eval_id - self._last_anchor_eval) <= 2
        if choice is None:
            if anchor_recent and (h, w) != self._anchor[1:3]:
                self._call_torch(f"no profile runs {w * ds}x{h * ds}", cur_shape)
            if self.arch.is_dit:
                ref_note = f" and {len(refs)} reference image(s)" if refs else ""
                self.fall_back(f"No profile runs {w * ds}x{h * ds} with a batch of {b}, {ctx_len}-token prompts{ref_note}")
            tokens = ctx_len // profiles.CONTEXT_PER_CHUNK * profiles.TOKENS_PER_CHUNK
            self.fall_back(
                f"No profile runs {w * ds}x{h * ds} with a UNet batch of {b} and {tokens}-token prompts "
                "(reForge pads the prompt and negative prompt to the same length)"
            )
        index, padded, repeats = choice
        record, profile = self.slots[index]
        prev_model = self.model
        did_sync = False
        if prev_model is None or prev_model.record.key != record.key or not prev_model.loaded:
            target = model_for(record)
            want_shallow = self._wants_shallow(target)
            upgraded, was_anchor_recent, stay = False, anchor_recent, None
            returning_to_anchor = prev_model is not None and self._covers_anchor(record) and not self._covers_anchor(prev_model.record)
            if (
                anchor_recent
                and not target.loaded
                and not returning_to_anchor
                and self._would_evict_current(target, want_shallow, (padded, h, w))
            ):
                stay = profiles.select(
                    prev_model.record.profile_shapes, b, h, w, ctx_len, allow_context_repeat=self.arch.allow_context_repeat, **edit_kw
                )
                if stay is not None:
                    record = prev_model.record
                    profile, padded, repeats = stay
                elif b * h * w <= self._anchor[4] or record.key in self._evicts_anchor:
                    self._call_torch(f"{w * ds}x{h * ds} would evict it", cur_shape)
                else:
                    upgraded = True
                    self._evicts_anchor.add(prev_model.record.key)
                    self._anchor = None
            if stay is None:
                need_load = not target.loaded or (want_shallow and not target.shallow_loaded)
                active_before = {
                    m.record.key: m for m in _models.values()
                    if m.loaded and (m is prev_model or (self._eval_id - self._engine_eval.get(m.record.key, -99)) <= 2)
                }
                try:
                    if need_load and prev_model is not None and prev_model.loaded:
                        prev_model.engine.release_activations()
                    if need_load:
                        self._unload_torch_weights()
                    elif self._torch_partial:
                        need_t = max(0, self._need_for(target, want_shallow, (padded, h, w)) - _arena_bytes(target))
                        if _obtainable(target.load_device, keep=[target, self.patcher, *self._cnet_models], engines=False, at_least=need_t) < need_t:
                            self._no_coexist = True
                            self._unload_torch_weights()
                    self._activate(record, x, padded=padded, call_shape=(padded, h, w), fit=prev_model is None)
                    did_sync = True
                except Exception as e:
                    _drop_unloaded(record)
                    self.fall_back(f"Couldn't load the {record.arch.name} {record.label} ({e})", _unexpected(e))
                evicted = [k for k, m in active_before.items() if k != record.key and not m.loaded]
                if not upgraded and evicted and was_anchor_recent and self._anchor is not None:
                    self._note_evictions(evicted, record, b * h * w)
                if not anchor_recent and prev_model is not None and prev_model is not self.model:
                    self._anchor = None
                    self._evicts_anchor.clear()
        if self._sched_lora_handles and not did_sync and self.model is not None and self.model.loaded and self.model.record.key not in self._lora_synced:
            try:
                self.model.sync(keep_act_scales=True) if self._lora_transitioned else self.model.sync()
                uuid = getattr(self.patcher, "patches_uuid", None)
                if uuid is not None:
                    self._synced[self.model.record.key] = (uuid, self.model.shallow_loaded)
                self._lora_synced.add(self.model.record.key)
            except Exception as e:
                _drop_unloaded(self.model.record)
                self.fall_back(f"Couldn't refit scheduled LoRA ({e})", _unexpected(e))

        if self.arch.kind == "moss_image" and refs:
            try:
                extra_conds = self._prepare_moss_ref_kv(extra_conds)
            except Exception as e:
                self.fall_back(f"Couldn't encode MOSS reference images ({e})", _unexpected(e))

        def _finish(out_tensor):
            res = out_tensor[:b].to(x.dtype)
            if orig_spatial is not None:
                if len(orig_spatial) == 3:
                    ot, oh, ow = orig_spatial
                    res = res[:, :, :ot, :oh, :ow]
                else:
                    oh, ow = orig_spatial
                    res = res[:, :, :oh, :ow]
            return res

        def _touch_anchor(engine_key):
            vol = b * h * w
            self._engine_eval[engine_key] = self._eval_id
            expired = self._anchor is not None and (self._eval_id - self._last_anchor_eval) > 2
            if self._anchor is None or expired or vol > self._anchor[4] or (vol == self._anchor[4] and (h, w) == self._anchor[1:3]):
                if expired:
                    self._evicts_anchor.clear()
                self._anchor = (b, h, w, ctx_len, vol)
                self._last_anchor_eval = self._eval_id
            elif (h, w) == self._anchor[1:3]:
                self._last_anchor_eval = self._eval_id

        stream = torch.cuda.current_stream(self.model.load_device).cuda_stream
        engine_key = self.model.record.key
        vol = b * h * w

        def _check_finite(out_t):
            if engine_key not in self.checked:
                self.checked.add(engine_key)
                if not torch.isfinite(out_t).all():
                    self.fall_back("The engine produced NaN/Inf values")

        def _try_dit_out(out_t, mode_name):
            chk_key = (engine_key, mode_name)
            if chk_key not in self.shallow_checked:
                self.shallow_checked.add(chk_key)
                if not torch.isfinite(out_t).all():
                    self.drop_speed_hacks("Speed Hacks produced NaN/Inf values")
                    return None
            self.dit_speed.note_counts(mode_name)
            _touch_anchor(engine_key)
            return _finish(out_t)

        # DiT Speed Hacks (quality-tiered dual VDE/FreqCa forecasting + orthogonal CFG acceleration)
        dit_plan = dit_sigma = batched_cfg = None
        if self.arch.is_dit and self.dit_speed is not None and not self.dit_speed.idle:
            if self.dit_speed.done and not self.dit_speed.tail_cfg_active():
                self.dit_speed.full_calls += 1
            else:
                ref_sig = ()
                if refs or (extra_conds and (extra_conds.get("ref_kv") is not None or extra_conds.get("lq_latent") is not None)):
                    rkv = (extra_conds or {}).get("ref_kv")
                    lq = (extra_conds or {}).get("lq_latent")
                    dsig = (extra_conds or {}).get("degrade_sigma")
                    ref_sig = (
                        tuple((tuple(r.shape), r.data_ptr(), common.tensor_version(r)) for r in refs),
                        (extra_conds or {}).get("ref_latents_method"),
                        tuple((extra_conds or {}).get("image_slots") or ()),
                        (tuple(rkv.shape), rkv.data_ptr(), common.tensor_version(rkv)) if rkv is not None else None,
                        (tuple(lq.shape), lq.data_ptr(), common.tensor_version(lq)) if isinstance(lq, torch.Tensor) else None,
                        (tuple(dsig.shape), dsig.data_ptr(), common.tensor_version(dsig)) if isinstance(dsig, torch.Tensor) else (float(dsig) if isinstance(dsig, (int, float)) and not isinstance(dsig, bool) else None),
                    )
                with self._speed_hacks():
                    dit_sigma = self._dit_sigma_for(timesteps, b)
                    dit_plan = self.dit_speed.plan_call(x, dit_sigma, context, cond_or_uncond, tuple(_prompts), skip_blocks=skip_blocks, ref_sig=ref_sig)
                    mode = dit_plan["mode"]
                    if mode == "skip_all":
                        res = _try_dit_out(self.dit_speed.forecast_step(dit_plan, x, dit_sigma), "skip_all")
                        if res is not None:
                            self._note_trt_call()
                            return res
                        dit_plan = None
                    elif mode in ("unbatched_cfg_drop", "unbatched_fastercache"):
                        cond_out = self.dit_speed.fresh_cond_for(dit_plan["skey"])
                        if cond_out is not None:
                            res = _try_dit_out(self.dit_speed.synthesize_uncond(dit_plan["skey"], mode, cond_out, x.dtype), mode)
                            if res is not None:
                                self._note_trt_call()
                                return res
                            dit_plan = None
                    elif mode in ("batched_cfg_drop", "batched_fastercache"):
                        run_groups = [(gi, slc, bkey) for gi, (slc, bkey, is_u, _) in enumerate(dit_plan["groups"]) if not is_u]
                        synth_groups = [gi for gi, (_, _, is_u, _) in enumerate(dit_plan["groups"]) if is_u]
                        if run_groups and synth_groups:
                            take = (lambda t: t[run_groups[0][1]]) if len(run_groups) == 1 else (lambda t: torch.cat([t[slc] for _, slc, _ in run_groups], dim=0))
                            x_sub = take(x)
                            b_sub = x_sub.shape[0]
                            sub_choice = profiles.select(
                                record.profile_shapes, b_sub, h, w, ctx_len, allow_context_repeat=self.arch.allow_context_repeat, **edit_kw
                            )
                            if sub_choice is not None and sub_choice[1] < padded:
                                sub_profile, sub_padded, sub_repeats = sub_choice
                                t_flat = timesteps.reshape(-1)
                                t_full = t_flat if t_flat.shape[0] == b else t_flat.expand(b)
                                t_sub = take(t_full)
                                ctx_sub = take(context)
                                if y is None:
                                    y_sub = None
                                else:
                                    y_full = y if y.shape[0] == b else y.expand(b, *y.shape[1:])
                                    y_sub = take(y_full)
                                extra_sub = None
                                if extra_conds:
                                    extra_sub = {}
                                    for ek, ev in extra_conds.items():
                                        if ev is None:
                                            continue
                                        if ek == "ref_latents":
                                            sub_refs = []
                                            for r in ev:
                                                if isinstance(r, torch.Tensor) and r.shape[0] == b:
                                                    sub_refs.append(take(r))
                                                elif isinstance(r, torch.Tensor) and r.shape[0] > 1 and b % r.shape[0] == 0:
                                                    sub_refs.append(take(r.repeat(b // r.shape[0], *([1] * (r.ndim - 1)))))
                                                else:
                                                    sub_refs.append(r)
                                            extra_sub[ek] = sub_refs
                                        elif ek == "ref_kv":
                                            extra_sub[ek] = take(ev) if (isinstance(ev, torch.Tensor) and ev.shape[0] == b) else ev
                                        elif isinstance(ev, torch.Tensor):
                                            ef = ev.reshape(-1) if (ek == "degrade_sigma" or ev.ndim <= 1) else ev
                                            if ef.shape[0] == 1 and b > 1:
                                                ef = ef.expand(b, *ef.shape[1:])
                                            elif ef.shape[0] != b and ef.shape[0] > 0 and b % ef.shape[0] == 0:
                                                ef = ef.repeat(b // ef.shape[0], *([1] * (ef.ndim - 1)))
                                            extra_sub[ek] = take(ef) if ef.shape[0] == b else ev
                                        else:
                                            extra_sub[ek] = ev
                                feed_sub = self._build_feed(x_sub, t_sub, ctx_sub, y_sub, b_sub, h, w, sub_padded, sub_repeats, extra_sub, skip_blocks=skip_blocks)
                                batched_cfg = (mode, run_groups, synth_groups, b_sub, sub_profile, feed_sub)
                if batched_cfg is not None and self.dit_speed is not None:
                    mode, run_groups, synth_groups, b_sub, sub_profile, feed_sub = batched_cfg
                    out_sub = self._infer_with_room(feed_sub, sub_profile, stream, vol=b_sub * h * w)[:b_sub]
                    if spec is not None and spec.unpack_output is not None and out_sub.ndim == 3:
                        out_sub = spec.unpack_output(self.module, self.arch, out_sub, h, w)
                    _check_finite(out_sub)
                    with self._speed_hacks():
                        assembled, off, cond_out = [None] * len(dit_plan["groups"]), 0, None
                        for gi, slc, bkey in run_groups:
                            n_rows = slc.stop - slc.start
                            o_slc = out_sub[off : off + n_rows]
                            off += n_rows
                            assembled[gi] = o_slc.to(x.dtype)
                            cond_out = o_slc
                            self.dit_speed.record_full(bkey, x[slc], dit_sigma[slc], o_slc, context[slc], dit_plan["u"], skip_blocks=skip_blocks)
                        if mode == "batched_fastercache" and not self.dit_speed.has_cfg_delta(dit_plan["skey"]):
                            dit_plan = None
                        else:
                            for gi in synth_groups:
                                assembled[gi] = self.dit_speed.synthesize_uncond(dit_plan["skey"], mode, cond_out, x.dtype)
                            res = _try_dit_out(torch.cat(assembled, dim=0), mode)
                            if res is not None:
                                self._note_trt_call()
                                return res
                            dit_plan = None

        control = (extra_conds or {}).get("control") if not self.arch.is_dit else None
        feed = self._build_feed(x, timesteps, context, y, b, h, w, padded, repeats, extra_conds, skip_blocks=skip_blocks, profile=profile)
        hack = None
        if control is not None and self.schedule is not None:
            self.schedule.deep.clear()
            self.schedule.full_calls += 1
        elif self.schedule is not None and not self.schedule.idle and self.model.shallow_loaded:
            if self.schedule.done:
                self.schedule.full_calls += 1
            else:
                planned_shallow = False
                with self._speed_hacks():
                    prompt = self._deep_prompt(feed)
                    ecc = getattr(self.patcher, "extra_concat_condition", None)
                    ecc_sig = (id(ecc), tuple(ecc.shape), common.tensor_version(ecc)) if isinstance(ecc, torch.Tensor) else None
                    key = (tuple(feed["sample"].shape), tuple(cond_or_uncond or ()), tuple(prompt[0].shape), tuple(_prompts), ecc_sig)
                    slot, deep, origin, stale, kind = self.schedule.call(key)
                    planned_shallow = deep is not None
                    entry = self.tracker.call(feed["sample"], b)
                    if kind is not None and (not self.tracker.valid(stale[1]) or (entry is not None and not self.tracker.anchored(entry, stale[1]))):
                        stale = kind = None
                    if deep is not None and not (self.tracker.safe(entry, origin) and (entry is not None or self.schedule.step_known())):
                        probe = (
                            entry is not None
                            and self.tracker.valid(origin)
                            and self.tracker.anchored(entry, origin)
                            and self.schedule.can_probe()
                            and self.tracker.probe(self.schedule.index)
                        )
                        stale, kind = ((deep, origin), "retry") if probe else (None, None)
                        deep = origin = None
                        planned_shallow = False
                        self.schedule.ran_full()
                    if deep is not None:
                        self.schedule.compare(slot, key, prompt)
                    hack = [slot, key, deep, origin, stale, kind, entry, cond_or_uncond, b]
                if hack is None and planned_shallow and self.started is not None:
                    self.started.ran_full()

        out = self._infer_with_room(feed, profile, stream, hack, vol=vol)
        if spec is not None and spec.unpack_output is not None and out.ndim == 3:
            out = spec.unpack_output(self.module, self.arch, out[:b], h, w)
        shallow = bool(hack) and hack[2] is not None and self.schedule is not None
        if not shallow:
            _check_finite(out)
        if shallow and engine_key not in self.shallow_checked:
            self.shallow_checked.add(engine_key)
            if not torch.isfinite(out).all():
                if self.started is not None:
                    self.started.ran_full()
                self.drop_speed_hacks("Speed Hacks produced NaN/Inf values")
                out = self._infer_with_room(feed, profile, stream, vol=vol)
                if spec is not None and spec.unpack_output is not None and out.ndim == 3:
                    out = spec.unpack_output(self.module, self.arch, out[:b], h, w)
        if dit_plan is not None and self.dit_speed is not None:
            with self._speed_hacks():
                b1to1 = bool(dit_plan.get("batched_1to1", False))
                w_ref = x[dit_plan["groups"][0][0]] if (b1to1 and dit_plan["groups"]) else None
                for slc, bkey, _, _ in dit_plan["groups"]:
                    self.dit_speed.record_full(
                        bkey, x[slc], dit_sigma[slc], out[slc], context[slc], dit_plan["u"], same_latent=b1to1, wiener_x_ref=w_ref, skip_blocks=skip_blocks
                    )
                self.dit_speed.note_counts("full")
        _touch_anchor(engine_key)
        self._note_trt_call()
        return _finish(out)

    def _deep_prompt(self, feed: dict) -> tuple:
        out_ch = self.arch.out_channels or 4
        sample = feed["sample"]
        extra_ch = sample[:, out_ch:] if (sample.ndim >= 4 and sample.shape[1] > out_ch) else None
        if extra_ch is not None:
            return (feed["encoder_hidden_states"], feed.get("y"), extra_ch)
        return (feed["encoder_hidden_states"], feed.get("y"))

    def _note_trt_call(self):
        self._calls_trt += 1
        prec = self.model.record.precision if self.model is not None else ""
        if self._diag_entry is not None:
            _update_pass_diag(
                self._diag_entry,
                calls_trt=self._calls_trt,
                backend="mixed" if self._calls_torch > 0 else "tensorrt",
                precision=prec or self._diag_entry.get("precision", ""),
                engine=(self.model.name if self.model is not None else self._diag_entry.get("engine", "")),
            )
        if not self._infotext_noted:
            self._infotext_noted = True
            _write_infotext_pass(mode=SPEED_HACKS if self._sched is not None else AUTOMATIC, precision=prec)

    def _infer_with_room(self, feed, profile, stream, hack=None, vol: int = 0):
        try:
            return self._infer(feed, profile, stream, hack)
        except torch.cuda.OutOfMemoryError as e:
            common.clear_traceback(e)
            dev = self.model.load_device
            before_free = common.free(dev)
            self.model.engine.release_activations()
            unloaded_torch = self._torch_partial
            if self._torch_partial:
                self._no_coexist = True
            self._unload_torch_weights()
            active_other = [
                m for m in _models.values()
                if m is not self.model and m.loaded and (self._eval_id - self._engine_eval.get(m.record.key, -99)) <= 2
            ]
            # Stage 1: evict non-engine models (CLIP/VAE) and stale engines while keeping active engines of this pass resident.
            if active_other:
                freed = _free_all(dev, _loaded_entries(self.model, self.patcher, *self._cnet_models, *active_other), soft=True)
                if unloaded_torch or freed or common.free(dev) > before_free:
                    try:
                        return self._infer(feed, profile, stream, hack, retry=False)
                    except torch.cuda.OutOfMemoryError as e1:
                        common.clear_traceback(e1)
                        self.model.engine.release_activations()
            active_before = {m.record.key: m for m in active_other if m.loaded}
            _free_all(dev, _loaded_entries(self.model, self.patcher, *self._cnet_models), soft=True)
            evicted = [k for k, m in active_before.items() if not m.loaded]
            if evicted and self._anchor is not None and (self._eval_id - self._last_anchor_eval) <= 2:
                self._note_evictions(evicted, self.model.record, vol)
            try:
                return self._infer(feed, profile, stream, hack, retry=True)
            except torch.cuda.OutOfMemoryError as e:
                common.clear_traceback(e)
                if hack and hack[2] is not None and self.schedule is not None and self.started is not None:
                    self.started.ran_full()
                if hack:
                    hack.clear()
                self.fall_back("The engine ran out of VRAM")

    def _infer(self, feed, profile, stream, hack=None, retry: bool = False):
        from . import engine as engine_mod

        slot, key, deep, origin, stale, kind, entry, cond_or_uncond, b = hack or (None,) * 9
        engine_mod.LOGGER.clear()
        failures = gpu.failures()
        try:
            if deep is not None and self.schedule is not None:
                with self._speed_hacks(rethrow_oom=not retry):
                    outputs = self.model.shallow.infer({**feed, "deep": deep, **self.tracker.inputs(entry, origin, feed["sample"])}, profile, stream)
                    if entry is not None:
                        self.tracker.after_shallow(entry, outputs, origin)
                        self.tracker.after_call(entry, outputs["latent"][:b], cond_or_uncond)
                    return outputs["latent"]
                if self.started is not None:
                    self.started.ran_full()
                deep = stale = entry = None
                if hack is not None:
                    hack.clear()
                if retry:
                    self.model.engine.release_activations()
                    common.mm().soft_empty_cache(force=True)
            engine_mod.LOGGER.clear()
            failures = gpu.failures()
            outputs = self.model.engine.infer(feed, profile, stream)
            out = outputs["latent"]
            if slot is not None and "deep" in outputs and self.schedule is not None:
                with self._speed_hacks():
                    self.schedule.keep(slot, key, outputs["deep"], self._deep_prompt(feed))
                    if kind is not None and entry is not None:
                        inputs = {**feed, "deep": stale[0], **self.tracker.inputs(entry, stale[1], feed["sample"])}
                        shallow = self.model.shallow.infer(inputs, profile, stream)
                        self.tracker.status(shallow)
                        if kind == "check":
                            self.tracker.add_check(entry, out[:b], shallow["latent"][:b], self.schedule.index - stale[1])
                        elif kind == "probe":
                            self.schedule.mark_probed()
                    if entry is not None:
                        self.tracker.after_call(entry, out[:b], cond_or_uncond)
            return out
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as e:
            if _is_oom(e, failures):
                raise torch.cuda.OutOfMemoryError(str(e)) from None
            self.fall_back(f"The engine failed ({e})", _unexpected(e))


def _engine_records(patcher, x):
    chosen = setting()
    if chosen not in (AUTOMATIC, SPEED_HACKS):
        return None, False
    arch = arch_mod.detect(patcher)
    records = []
    prec_note = ""
    if arch is not None:
        if arch.supports_precision:
            records, saved, prec, _ = store.resolve_runtime_engines(arch, patcher, precision_override=_precision_override())
            if not records and saved != quant.AUTO:
                prec_note = f" ({quant.LABELS.get(prec, prec)})"
        else:
            records = store.engines(arch.id)
    if not records:  # with "Automatic" that's normal (e.g. a refiner of another architecture), so no warning
        if arch is None:
            why = "unsupported architecture"
            if chosen == SPEED_HACKS:
                notify("TensorRT engines can't run this model, so it runs on PyTorch.")
        else:
            why = f"no {arch.name}{prec_note} engines built"
            if chosen == SPEED_HACKS or prec_note:
                notify(f"There are no {arch.name}{prec_note} engines yet, so it runs on PyTorch. Build them in the TensorRT tab.")
        _new_pass_diag(arch, x, backend="pytorch", fallback_stage="preflight", fallback_category="no_engine", fallback_reason=why)
        _write_infotext_pass(mode="PyTorch fallback", fallback=why)
        return None, False
    reason = _unsupported(patcher, arch, records, x=x)
    if reason:
        notify(f"TensorRT engines can't apply {reason}, so this pass runs on PyTorch.")
        _new_pass_diag(arch, x, backend="pytorch", fallback_stage="preflight", fallback_category="unsupported", fallback_reason=reason)
        _write_infotext_pass(mode="PyTorch fallback", fallback=reason)
        return None, False
    if arch.is_dit and arch.latent_ndim == 5 and (x.ndim != 5 or x.shape[2] != 1):
        why = f"multi-frame {arch.name} latents"
        notify(f"TensorRT engines only support single-frame {arch.name} latents, so this pass runs on PyTorch.")
        _new_pass_diag(arch, x, backend="pytorch", fallback_stage="preflight", fallback_category="unsupported", fallback_reason=why)
        _write_infotext_pass(mode="PyTorch fallback", fallback=why)
        return None, False
    b, _, h, w = arch.spatial(x.shape)
    ph, pw = _padded_hw(arch, h, w)
    ds = arch.downscale
    refs = _get_edit_context()[0] if arch.is_dit else ()
    edit_kw = _edit_dims_for(arch, ph, pw, refs)
    if not _wraps_unet(patcher, x) and not profiles.covers_size([s for r in records for s in r.profile_shapes], ph, pw, b, **edit_kw):
        ref_note = f" with {len(refs)} reference image(s)" if refs else ""
        why = f"no profile covers {w * ds}x{h * ds} at batch {b}{ref_note}"
        notify(f"No {arch.name} profile covers {w * ds}x{h * ds} at batch size {b}{ref_note}, so this pass runs on PyTorch. Add one in the TensorRT tab.")
        _new_pass_diag(arch, x, backend="pytorch", fallback_stage="preflight", fallback_category="profile_miss", fallback_reason=why)
        _write_infotext_pass(mode="PyTorch fallback", fallback=why)
        return None, False
    stale_recs = [r for r in records if r.stale_graph]
    if stale_recs:
        stale_graph = len(stale_recs)
        has_gn_bug = not arch.is_dit and any(
            not common.is_int(g := (r.meta or {}).get("graph", 0)) or g < 3 for r in stale_recs
        )
        if arch.is_dit:
            detail = "an older graph"
        elif has_gn_bug:
            detail = "an older UNet graph that can produce artifacts on TensorRT 11"
        else:
            detail = "an older UNet graph"
        notify(f"{stale_graph} of the {arch.name} engines were built with {detail}. Build again in the TensorRT tab to update them.")
    hacks = chosen == SPEED_HACKS and any(r.supports_speed_hacks for r in records)
    if hacks and _is_spectrum_wrapper(patcher):
        logger.debug("Disabled TensorRT Speed Hacks while Spectrum wrapper is active.")
        hacks = False
    if hacks and not arch.is_dit and getattr(patcher, "controlnet_linked_list", None) is not None:
        logger.debug("Disabled TensorRT Speed Hacks while ControlNet is active.")
        hacks = False
    if hacks and arch.is_dit and _uses_context_windows(x):
        logger.debug("Disabled TensorRT Speed Hacks while context windows are active.")
        hacks = False
    stale = sum(r.stale_speed_hacks for r in records) if chosen == SPEED_HACKS else 0
    failed = sum(not r.supports_speed_hacks for r in records) - stale if chosen == SPEED_HACKS else 0
    if stale:
        notify(f"{stale} of the {arch.name} engines have a Speed Hacks part from another version of this extension, so they run without Speed Hacks until they're built again in the TensorRT tab.")
    if failed:
        retry = " Building them again in the TensorRT tab retries once." if any(r.retry_speed_hacks for r in records) else ""
        notify(f"Speed Hacks couldn't be built for {failed} of the {arch.name} engines, so they run without them.{retry}")
    return records, hacks


def _begin(records, hacks, patcher, x, prepare):
    global _no_free
    mm = common.mm()
    with torch.inference_mode():
        _unload_torch_unet(patcher)
        prev_state = mm.vram_state
        # reForge's sampling_prepare applies the UNet's patches; NO_VRAM keeps its weights in RAM while it does
        mm.vram_state = mm.VRAMState.NO_VRAM
        _no_free += 1
        try:
            prepare(patcher, x)
        finally:
            _no_free -= 1
            mm.vram_state = prev_state
        # Load any ControlNet encoders onto GPU under the restored VRAM state while keeping patcher & resident engines protected.
        cnet_models = _controlnet_models(patcher)
        if cnet_models:
            try:
                with _keeping(patcher):
                    mm.load_models_gpu(cnet_models, memory_required=_controlnet_infer_bytes(patcher))
            except Exception as e:
                logger.debug(f"Couldn't pre-load ControlNet models onto GPU: {e}")
        # Pre-apply initial scheduled LoRA weights (at current progress during mid-generation refiner switches) to avoid double-refit.
        start_t = float(_denoiser_state[3]) / float(_denoiser_state[2]) if (_denoiser_state is not None and _denoiser_state[2]) else 0.0
        compat.apply_scheduled_lora_step0(patcher, start_t)
        p = Pass(records, patcher, x, hacks)
        p._diag_entry = _new_pass_diag(
            p.arch,
            x,
            backend="tensorrt",
            precision=(records[0].precision if records else ""),
            speed_hacks="active" if p._sched is not None else "off",
        )
        if p._deferred:
            # Wrappers such as MultiDiffusion rewrite x into smaller tiles before the UNet runs: wait for the first
            # actual UNet call so we load the tile engine directly instead of loading and immediately evicting the canvas one.
            p._hold(patcher, *p._cnet_models)
            return p
        record = None
        try:
            arch = p.arch
            b, _, h, w = arch.spatial(x.shape)
            h, w = _padded_hw(arch, h, w)
            ctx = None
            rep = arch.allow_context_repeat
            prefer = p.preferred()
            edit_kw = p._edit_dims(h, w)
            # Load the engine for the likeliest first call: cond and uncond batched (or unbatched for MOSS-Image), any prompt length
            choice = (
                profiles.select(p.shapes, 2 * b, h, w, ctx, prefer, allow_context_repeat=rep, **edit_kw)
                or profiles.select(p.shapes, b, h, w, ctx, prefer, allow_context_repeat=rep, **edit_kw)
            )
            index = choice[0] if choice else next(i for i, s in enumerate(p.shapes) if profiles.covers_size([s], h, w, b, **edit_kw))
            record = p.slots[index][0]
            p._activate(record, x)
            _update_pass_diag(p._diag_entry, engine=p.model.name, precision=record.precision)
        except Exception as e:
            if record is not None:
                _drop_unloaded(record)
            why = str(e)
            _update_pass_diag(
                p._diag_entry,
                backend="pytorch",
                fallback_stage="load",
                fallback_category="oom" if isinstance(e, DoesNotFit) or "vram" in why.lower() else "load_error",
                fallback_reason=why,
            )
            _write_infotext_pass(mode="PyTorch fallback", fallback=why)
            notify(f"Couldn't run the engine ({e}), so this pass runs on PyTorch.", _unexpected(e))
            p.fallback = why
            p.end()
            _load_torch_unet(patcher, (x.shape[0] * 2, *x.shape[1:]))
            return None
    return p


def _sizes(x, arch) -> str:
    b, _, h, w = arch.spatial(x.shape)
    ds = arch.downscale
    return f"{w * ds}x{h * ds}" + (f", batch size {b}" if b > 1 else "")


def _unexpected(error):  # the error, for its traceback, unless a RuntimeError: those messages are complete on their own
    return None if isinstance(error, RuntimeError) else error


def _fits(model: TrtModel, p: Pass, x, unet_batch: int = None):
    arch = model.record.arch
    refs = _get_edit_context()[0] if arch.is_dit else ()
    moss_kv = _moss_ref_kv_bytes(arch, p.module, refs, model.model_dtype()) if (refs and arch.kind == "moss_image") else 0
    cnet_extra = _controlnet_infer_bytes(p.patcher) if not arch.is_dit else 0
    calls = _call_vram(model, p.patcher, x, unet_batch=unet_batch) + moss_kv + cnet_extra
    held = model.loaded_size()
    load_need = _load_bytes(model, p._wants_shallow(model), p.weights)
    engine = held + load_need
    need = held + common.padded(load_need + calls)  # margin only on what isn't in VRAM yet
    room = _obtainable(model.load_device, keep=[model, *p._cnet_models], at_least=need - held) + held
    logger.info(
        f"The {model.name} at {_sizes(x, arch)} needs {common.gib(need)} of VRAM ({common.gib(engine)} for the engine, {common.gib(calls)} "
        f"to run it, {common.gib(need - engine - calls)} margin); {common.gib(room)} can be freed."
    )
    if need > room:
        raise DoesNotFit(f"it needs {common.gib(need)} of VRAM at {_sizes(x, arch)}, and at most {common.gib(room)} can be freed")


def _make_room_for_activations(model: TrtModel, patcher, x, unet_batch: int = None):
    arch = model.record.arch
    has_ctrl = not arch.is_dit and getattr(patcher, "controlnet_linked_list", None) is not None
    refs = _get_edit_context()[0] if arch.is_dit else ()
    try:
        takes = _call_bytes(model, x, unet_batch=unet_batch, has_control=has_ctrl, refs=refs)
    except Exception as e:
        logger.debug(f"Couldn't ask TensorRT what running the {model.name} takes: {e}")
        return
    if not takes:
        return
    counted = _call_vram(model, patcher, x, unet_batch=unet_batch, with_took=False)
    if takes > counted:
        most = " (the most for any size its profile takes: it gave no figure for this one)" if model.engine.size_is_most else ""
        logger.debug(f"TensorRT takes {common.gib(takes)} to run the {model.name} at {_sizes(x, arch)}{most}, more than the {common.gib(counted)} estimated.")
    dm = getattr(getattr(patcher, "model", None), "diffusion_model", None)
    moss_kv = _moss_ref_kv_bytes(arch, dm, refs, model.model_dtype()) if (refs and arch.kind == "moss_image") else 0
    cnet_extra = _controlnet_infer_bytes(patcher) if not arch.is_dit else 0
    need = common.padded(max(takes, counted) + moss_kv + cnet_extra)
    cnet_models = _controlnet_models(patcher) if not arch.is_dit else []
    free = _make_room_evicting(need, model.load_device, _loaded_entries(model, patcher, *cnet_models))
    if free < need:
        model.took[_took_key(model, x, unet_batch=unet_batch, has_control=has_ctrl)] = takes  # so _fits rejects these sizes before loading next time
        raise RuntimeError(f"running it at {_sizes(x, arch)} needs {common.gib(need)} of VRAM besides the engine, and only {common.gib(free)} could be freed")


def _call_shapes(model: TrtModel, x, unet_batch: int = None, *, refs=None):
    arch = model.record.arch
    b, _, h, w = arch.spatial(x.shape if hasattr(x, "shape") else x)
    h, w = _padded_hw(arch, h, w)
    held = model.record.profile_shapes
    rep = arch.allow_context_repeat
    spec = dit_specs.spec_for(arch.kind) if arch.is_dit else None
    if refs is None:
        refs = _get_edit_context()[0] if arch.is_dit else ()
    edit_kw = dit_specs.edit_dims(spec, h, w, refs) if (spec is not None and spec.edit_mode) else {}
    if unet_batch is not None:
        choice = profiles.select(held, unet_batch, h, w, None, allow_context_repeat=rep, **edit_kw)
    else:
        choice = (
            profiles.select(held, 2 * b, h, w, None, allow_context_repeat=rep, **edit_kw)
            or profiles.select(held, b, h, w, None, allow_context_repeat=rep, **edit_kw)
        )
    if choice is None:
        return None
    profile, padded, _ = choice
    s = held[profile]
    ctx_opt = s["encoder_hidden_states"][1][1]
    ctx_tail = tuple(s["encoder_hidden_states"][0][2:])
    if len(s["sample"][0]) == 3 and "img_tokens" in edit_kw:
        sample_shape = (padded, edit_kw["img_tokens"], s["sample"][0][2])
    else:
        sample_shape = arch.latent_shape(padded, h, w)
    shapes = {
        "sample": sample_shape,
        "timesteps": (padded,),
        "encoder_hidden_states": (padded, ctx_opt, *ctx_tail),
    }
    if "y" in s:
        shapes["y"] = (padded, s["y"][0][1])
    if "guidance" in s:
        shapes["guidance"] = (padded,)
    if not arch.is_dit:
        ctrl_slots = (getattr(model.record, "meta", None) or {}).get("ctrl_slots") or ()
        if ctrl_slots:
            for slot in ctrl_slots:
                cname = slot["name"]
                if cname not in s:
                    continue
                ch, sc = int(slot["channels"]), max(1, int(slot["scale"]))
                bounds = s[cname]
                th = max(bounds[0][2], min(bounds[2][2], max(1, math.ceil(h / sc))))
                tw = max(bounds[0][3], min(bounds[2][3], max(1, math.ceil(w / sc))))
                shapes[cname] = (max(bounds[0][0], min(bounds[2][0], padded)), ch, th, tw)
        for k, v in s.items():
            if k.startswith("ctrl_") and k not in shapes:
                shapes[k] = tuple(v[1])
    if arch.is_dit and spec is not None and spec.call_extra_shapes is not None:
        dm = getattr(getattr(model, "weights", None), "module", None)
        extra = spec.call_extra_shapes(s, h, w, ctx_opt, dm, **edit_kw) if edit_kw else spec.call_extra_shapes(s, h, w, ctx_opt, dm)
        if "lq_aligned" in extra:
            extra["lq_aligned"] = (padded, *extra["lq_aligned"][1:])
        if "degrade_sigma" in extra:
            extra["degrade_sigma"] = (padded,)
        shapes.update(extra)
    return profile, shapes


def _call_bytes(model: TrtModel, x, unet_batch: int = None, *, has_control: bool = False, refs=None) -> int:
    found = _call_shapes(model, x, unet_batch=unet_batch, refs=refs)
    if found is None:
        return 0
    profile, shapes = found
    cache = getattr(model, "_call_bytes_cache", None)
    key = (profile, tuple(sorted(shapes.items())), bool(has_control))
    if cache is not None and key in cache:
        return cache[key]
    act = model.engine.estimate_activation_bytes(profile, shapes, torch.cuda.current_stream(model.load_device).cuda_stream)
    io = model.engine.io_bytes()
    if has_control:
        io_total = sum(io.values())
    else:
        ctrl_io = [v for k, v in io.items() if k.startswith("ctrl_")]
        io_total = sum(v for k, v in io.items() if not k.startswith("ctrl_")) + max(ctrl_io, default=0)
    total = act + io_total
    if cache is not None:
        if len(cache) >= 32:
            cache.clear()
        cache[key] = total
    return total


def _note_torch_call(p: Pass, x, out, cond_or_uncond):
    if p.tracker is not None and p.tracker.current is not None and p.schedule is not None and not p.schedule.done:
        with p._speed_hacks():
            entry = p.tracker.call(x, x.shape[0])
            if entry is not None:
                p.tracker.after_call(entry, out[:x.shape[0]], cond_or_uncond)
    if p.dit_speed is not None and not p._torch_mode:
        with p._speed_hacks():
            p.dit_speed.note_side_call()


def _check_transformer_options(p: Pass, transformer_options: dict, kind: str = "model") -> tuple:
    if p.skip_count > 0:
        skipped = _skipped_blocks(p, transformer_options)
        if skipped is not None:
            return skipped
    patches = transformer_options.get("patches")
    pr = transformer_options.get("patches_replace")
    has_patches = (isinstance(patches, dict) and any(patches.values())) or (bool(patches) and not isinstance(patches, dict))
    has_pr = (isinstance(pr, dict) and any(pr.values())) or (bool(pr) and not isinstance(pr, dict))
    if has_patches or has_pr or any(transformer_options.get(k) for k in _EXTRA_TRANSFORMER_OPTIONS):
        p.fall_back(f"TensorRT engines can't apply {kind} patches")
    if _is_nonempty_dm_wrappers(transformer_options.get("wrappers")):
        p.fall_back(f"TensorRT engines can't apply {kind} wrappers")
    return ()


def _run_torch_side_call(p: Pass, call, x, cond_or_uncond):
    def _done(out):
        p._calls_torch += 1
        if p._diag_entry is not None:
            _update_pass_diag(
                p._diag_entry,
                calls_torch=p._calls_torch,
                backend="mixed" if p._calls_trt > 0 else "pytorch",
            )
        _note_torch_call(p, x, out, cond_or_uncond)
        return out

    try:
        return _done(call())
    except torch.cuda.OutOfMemoryError as e:
        common.clear_traceback(e)
        if p._torch_partial:
            if not p._torch_mode:
                p._no_coexist = True
            p._unload_torch_weights()
            try:
                return _done(call())
            except torch.cuda.OutOfMemoryError as e2:
                common.clear_traceback(e2)
        with contextlib.suppress(Fallback):
            p.fall_back("Running a side call on PyTorch ran out of VRAM")
    return None


def _dispatch_forward(module, x, transformer_options, run_args, orig_call, check_fn, extra_conds=None):
    p = _pass
    if p is not None and p.fallback is None and module is p.module:
        opts = transformer_options or {}
        try:
            skip_blocks = check_fn(p, opts) or ()
            return p.run(*run_args, opts.get("cond_or_uncond"), extra_conds=extra_conds, skip_blocks=skip_blocks)
        except _CallTorch:
            res = _run_torch_side_call(p, orig_call, x, opts.get("cond_or_uncond"))
            if res is not None:
                return res
        except Fallback:
            pass
    return orig_call()


def _wrap_forward(original):
    def forward(self, x, timesteps=None, context=None, y=None, control=None, transformer_options={}, **kwargs):
        def _check(p, opts):
            if control is not None and not p._ctrl_slots:
                p.fall_back("TensorRT engines can't apply ControlNet")
            return _check_transformer_options(p, opts, "UNet")

        return _dispatch_forward(
            self, x, transformer_options, (x, timesteps, context, y),
            lambda: original(self, x, timesteps, context, y, control, transformer_options, **kwargs), _check,
            extra_conds={"control": control} if control is not None else None,
        )

    return forward


def _wrap_dit_forward(original):
    def forward(self, *args, **kwargs):
        p = _pass
        if p is not None and p.fallback is None and self is p.module and p._dit_spec is not None:
            orig = lambda: original(self, *args, **kwargs)
            parsed = p._dit_spec.extract_call(self, p.arch, *args, **kwargs)
            if parsed is None:
                with contextlib.suppress(Fallback):
                    p.fall_back(f"TensorRT engines can't run this {p.arch.name} call")
                return orig()
            x, timesteps, context, y, extra_conds, t_opts = parsed
            dyn_refs, dyn_slots, moss_method = _get_edit_context()
            refs = dyn_refs if dyn_refs else ((extra_conds or {}).get("ref_latents") or ())
            if refs:
                ok, why = _edit_supported(p.arch, [r for r, _ in p.slots], refs, moss_method, x=x)
                if not ok:
                    with contextlib.suppress(Fallback):
                        p.fall_back(f"TensorRT engines can't apply {why}")
                    return orig()
                ec = dict(extra_conds) if extra_conds else {}
                ec["ref_latents"] = list(refs)
                if dyn_slots and "image_slots" not in ec:
                    ec["image_slots"] = list(dyn_slots)
                if p.arch.kind == "moss_image":
                    ec["moss_reference_method"] = moss_method
                    ec["f_offset"] = -context.shape[1] if moss_method != "index_timestep_zero_text_start" else 0
                extra_conds = ec
            return _dispatch_forward(
                self, x, t_opts, (x, timesteps, context, y), orig,
                lambda p_, opts: _check_transformer_options(p_, opts, p_.arch.name),
                extra_conds=extra_conds,
            )
        return original(self, *args, **kwargs)

    return forward


_latest_sigmas = None
_denoiser_state = None  # active CFGDenoiser.forward call, so a refiner switch inside it can start the new pass on that step


def _begin_step(p: Pass, index: int, total, steps, step, x, sigma, cond_scale=None):
    try:
        if p.schedule is not None:
            p.schedule.begin(index, total, steps, step, sigma)
            _prompts.clear()
            if p.schedule.done:
                p.tracker.release()
            elif not p.schedule.idle:
                p.tracker.begin(index, x)
        elif p.dit_speed is not None:
            p.dit_speed.begin(index, total, steps, step, sigma, cond_scale=cond_scale)
            _prompts.clear()
    except Exception as e:
        p.drop_speed_hacks(f"Speed Hacks failed ({e})", e)


def _wrap_prepare(original):
    def sampling_prepare(unet, x, *args, **kwargs):
        global _pass, _latest_sigmas, _generation_thread
        end_pass()
        _generation_thread = threading.get_ident()
        if _denoiser_state is None:
            _latest_sigmas = None
        records, hacks = _engine_records(unet, x)
        if records is None:
            with _evictable():
                return original(unet, x, *args, **kwargs)
        _pass = _begin(records, hacks, unet, x, lambda u, v: original(u, v, *args, **kwargs))
        if _pass is not None and _denoiser_state is not None:
            _pass._eval_id = 1
            if _denoiser_state[2]:
                _pass._remaining_steps = max(0, int(_denoiser_state[2]) - int(_denoiser_state[3]))
            if (sched := _pass._sched) is not None:
                # Refiner switch mid-denoiser: get_sigmas doesn't run again, and the switch step is already in flight.
                if _latest_sigmas is not None:
                    sched.sigmas = list(_latest_sigmas)
                state_args = _denoiser_state
                proc = _generation() if _generation is not None else None
                if proc is not None and (ref_cfg := getattr(proc, "refiner_cfg", None)):
                    state_args = (*state_args[:-1], ref_cfg)
                _begin_step(_pass, *state_args)

    return sampling_prepare


def _wrap_end_pass(original):
    def wrapped(*args, **kwargs):
        end_pass()
        return original(*args, **kwargs)

    return wrapped


def _wrap_denoiser(original):
    def forward(self, x, sigma, *args, **kwargs):
        global _denoiser_state
        p = _pass
        if p is not None and p.fallback is None:
            p._eval_id += 1
        current_state = None
        if setting() in (AUTOMATIC, SPEED_HACKS):
            try:
                from modules import shared

                state = shared.state
                cond_scale = kwargs.get("cond_scale") if "cond_scale" in kwargs else (args[2] if len(args) >= 3 else None)
                proc = getattr(self, "p", None)
                if proc is not None and getattr(proc, "is_hr_pass", False) and (hr_cfg := getattr(proc, "hr_cfg", None)):
                    cond_scale = hr_cfg
                if getattr(self, "_refiner_pass", False) and proc is not None and (ref_cfg := getattr(proc, "refiner_cfg", None)):
                    cond_scale = ref_cfg
                current_state = (int(self.step), self.total_steps, state.sampling_steps, state.sampling_step, x, sigma, cond_scale)
                if p is not None and p.fallback is None and state.sampling_steps:
                    step_now = int(state.sampling_step)
                    p._remaining_steps = max(0, int(state.sampling_steps) - step_now)
                    if p._last_step is None:
                        p._last_step, p._step_evals = step_now, 1
                    elif step_now == p._last_step:
                        p._step_evals += 1
                    else:
                        p._evals_per_step = max(1, p._step_evals)
                        p._last_step, p._step_evals = step_now, 1
            except Exception as e:
                if p is not None and p._sched is not None and p.fallback is None:
                    p.drop_speed_hacks(f"Speed Hacks failed ({e})", e)
            else:
                if p is not None and p._sched is not None and p.fallback is None:
                    _begin_step(p, *current_state)
        prev_state, _denoiser_state = _denoiser_state, current_state
        try:
            denoised = original(self, x, sigma, *args, **kwargs)
        finally:
            _denoiser_state = prev_state
        active = _pass
        if active is not None and active.schedule is not None and active.tracker is not None and active.tracker.current is not None:
            try:
                tiled = active.tracker.current.x is None
                checked = active.tracker.finish(denoised, x, sigma, eps=bool(getattr(self, "classic_ddim_eps_estimation", False)))
                if (active.tracker.measured or (tiled and active.tracker.noisy)) and active.schedule.kind == "probe":
                    active.schedule.mark_probed()
                if checked is not None:
                    active.schedule.checked(*checked)
            except Exception as e:
                active.drop_speed_hacks(f"Speed Hacks failed ({e})", e)
        return denoised

    return forward


def _wrap_get_sigmas(original):
    def get_sigmas(self, p, steps, *args, **kwargs):
        global _latest_sigmas
        sigmas = original(self, p, steps, *args, **kwargs)
        sched = _pass._sched if _pass is not None else None
        try:
            values = [float(s) for s in sigmas.reshape(-1).tolist()]
        except Exception as e:
            _latest_sigmas = None
            if sched is not None and sched.index is None:
                _pass.drop_speed_hacks(f"Speed Hacks failed ({e})", _unexpected(e))
            return sigmas
        _latest_sigmas = values
        if sched is not None and sched.index is None:
            sched.sigmas = values
        return sigmas

    return get_sigmas


def _wrap_vae(fn, role: str, op: str, arg_name: str, *, check_options: bool = False):
    def wrap(original):
        def wrapped(self, *args, **kwargs):
            # Only on the generation's thread: WebUI's progress endpoint decodes live previews on another thread.
            x = args[0] if args else kwargs.get(arg_name)
            opts = (args[1] if len(args) > 1 else kwargs.get("vae_options")) if check_options else None
            if x is not None and not opts and setting() in (AUTOMATIC, SPEED_HACKS) and threading.get_ident() == _generation_thread:
                try:
                    out = fn(self, x)
                    if out is not None:
                        return out
                except Exception as e:
                    notify(f"The VAE {role} engines failed ({e}), so this {op} runs on PyTorch.", e)
            return original(self, *args, **kwargs)

        return wrapped

    return wrap


def _wrap_vae_reload(original):
    def wrapped(*args, **kwargs):
        try:
            return original(*args, **kwargs)
        finally:
            vae_run.invalidate_weights()

    return wrapped


_installed = set()  # (owner, name) hooks already installed, so another extension wrapping on top doesn't cause double-wrapping


def _hook(owner, name, wrap, *, rebind: bool = False):
    key = (owner, name)
    if key in _installed:
        return
    current = getattr(owner, name)
    if not hasattr(current, "_trt_original"):
        replacement = wrap(current)
        replacement._trt_original = current
        setattr(owner, name, replacement)
        if rebind:
            for module in list(sys.modules.values()):
                namespace = getattr(module, "__dict__", None)
                if isinstance(namespace, dict) and namespace.get(name) is current:
                    setattr(module, name, replacement)
    _installed.add(key)


_hook_failures = set()  # install_hooks runs every generation: log each failure once


_prompts = []
_prompt_seen = {}  # id(cond) -> (cond, rep id), cleared at pass end, capped at 128
_prompt_reps = []  # [(rep id, cond), ...], capped at 32


def _same_cond(a, b) -> bool:
    if a is b:
        return True
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same_cond(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same_cond(x, y) for x, y in zip(a, b))
    if isinstance(a, torch.Tensor):
        return a.shape == b.shape and a.dtype == b.dtype and a.device == b.device and bool(torch.equal(a, b))
    if hasattr(a, "dtype") and hasattr(a, "shape") and hasattr(a, "tobytes"):
        if a.shape != b.shape or a.dtype != b.dtype:
            return False
        if a.dtype == object:
            return all(_same_cond(x, y) for x, y in zip(a.flat, b.flat))
        if getattr(a.dtype, "hasobject", False):
            return all(_same_cond(tuple(x), tuple(y)) for x, y in zip(a.flat, b.flat))
        return bool((a == b).all())
    return bool(a == b)


def _cond_key(schedule, step) -> int:
    if len(schedule) == 1:
        return id(schedule[0].cond)
    cond = next((e.cond for e in schedule if step <= e.end_at_step), schedule[0].cond)
    cid = id(cond)
    entry = _prompt_seen.get(cid)
    if entry is not None and entry[0] is cond:
        return entry[1]
    for rep_id, rep in _prompt_reps:
        if _same_cond(cond, rep):
            if len(_prompt_seen) < 128:
                _prompt_seen[cid] = (cond, rep_id)
            return rep_id
    if len(_prompt_reps) < 32:
        _prompt_reps.append((cid, cond))
        if len(_prompt_seen) < 128:
            _prompt_seen[cid] = (cond, cid)
    return cid


def _note_prompts(schedules_of, step):
    if _pass is None or _pass.fallback is not None:
        return
    sched = _pass._sched
    if sched is None or not sched.active:
        return
    try:
        _prompts.append(tuple(_cond_key(s, step) for s in schedules_of()))
    except Exception:
        _prompts.append(None)


def _wrap_reconstruct_cond_batch(original):
    def reconstruct_cond_batch(c, current_step):
        _note_prompts(lambda: c, current_step)
        return original(c, current_step)

    return reconstruct_cond_batch


def _wrap_reconstruct_multicond_batch(original):
    def reconstruct_multicond_batch(c, current_step):
        _note_prompts(lambda: [prompt.schedules for prompts in c.batch for prompt in prompts], current_step)
        if _pass is not None and _pass.fallback is None and _pass.dit_speed is not None:
            with contextlib.suppress(Exception):
                if any(len(prompts) > 1 for prompts in c.batch):
                    _pass.dit_speed.note_multi_cond()
        return original(c, current_step)

    return reconstruct_multicond_batch


def _needs_async_offload_fix(ldm_ops, mm) -> bool:
    # With --async-offload (NUM_STREAMS > 1), reForge's cast_bias_weight lacks record_stream(current_stream) on
    # offload-stream temporaries, letting --cuda-malloc overwrite weights still read by current_stream.
    if getattr(mm, "NUM_STREAMS", 1) <= 1 or (ldm_ops, "cast_bias_weight") in _installed:
        return False
    cbw = getattr(ldm_ops, "cast_bias_weight", None)
    if not callable(cbw):
        return False
    orig = getattr(cbw, "_trt_original", cbw)
    try:
        cbw_src = inspect.getsource(orig)
    except (OSError, TypeError):
        return callable(getattr(mm, "get_offload_stream", None))
    if "get_offload_stream" not in cbw_src or "record_stream" in cbw_src:
        return False
    cast_to = getattr(mm, "cast_to", None)
    if callable(cast_to):
        with contextlib.suppress(OSError, TypeError):
            if "record_stream" in inspect.getsource(cast_to):
                return False
    return True


def _wrap_cast_bias_weight(original):
    def cast_bias_weight(s, *args, **kwargs):
        result = original(s, *args, **kwargs)
        if isinstance(result, tuple) and len(result) == 2 and getattr(common.mm(), "NUM_STREAMS", 1) > 1:
            weight, bias = result
            for t, attr in ((weight, "weight"), (bias, "bias")):
                if isinstance(t, torch.Tensor) and t is not getattr(s, attr, None) and t.is_cuda:
                    t.record_stream(torch.cuda.current_stream(t.device))
        return result

    return cast_bias_weight


def _wrap_calc_cond_uncond_batch(original, *, allow_slg: bool = False):
    # Forge Neo reverses [COND, UNCOND] when 2*B splits by memory_required, starving unbatched CFG shortcuts.
    # Only reorder when Forge Neo would split into two calls anyway.
    def calc_cond_uncond_batch(model, cond, uncond, x_in, timestep, model_options):
        p = _pass
        split_cond_first = False
        opts = model_options or {}
        calc_fn = opts.get("sampler_calc_cond_batch_function")
        if (
            p is not None
            and p.fallback is None
            and not p._torch_mode
            and p.dit_speed is not None
            and model is p.patcher.model
            and p.dit_speed._cfg_shortcuts_allowed()
            and isinstance(cond, (list, tuple))
            and isinstance(uncond, (list, tuple))
            and len(cond) == 1
            and len(uncond) == 1
            and isinstance(cond[0], dict)
            and isinstance(uncond[0], dict)
            and not opts.get("model_function_wrapper")
            and (calc_fn is None or (allow_slg and _is_slg_cond_batch(calc_fn)))
            and not any(
                item.get(k) is not None
                for item in (cond[0], uncond[0])
                for k in ("control", "batch_indices", "area", "mask", "hooks")
            )
        ):
            with contextlib.suppress(Exception):
                c_shapes = []
                for item in (cond[0], uncond[0]):
                    ca = (item.get("model_conds") or {}).get("c_crossattn")
                    t_ca = getattr(ca, "cond", ca)
                    if isinstance(t_ca, torch.Tensor):
                        c_shapes.append(tuple(t_ca.shape))
                in_shape = [2 * x_in.shape[0], *x_in.shape[1:]]
                try:
                    req = model.memory_required(in_shape, {"c_crossattn": c_shapes}) if c_shapes else model.memory_required(in_shape)
                except TypeError:
                    req = model.memory_required(in_shape)
                split_cond_first = req >= common.mm().get_free_memory(x_in.device)
        if split_cond_first:
            out_cond, _ = original(model, cond, None, x_in, timestep, model_options)
            _, out_uncond = original(model, [], uncond, x_in, timestep, model_options)
            return out_cond, out_uncond
        return original(model, cond, uncond, x_in, timestep, model_options)

    return calc_cond_uncond_batch


def _hook_failed(message: str):
    if message not in _hook_failures:
        _hook_failures.add(message)
        logger.warning(message)


def install_hooks():
    from modules import processing

    sampler_mod = compat.sampling_module()
    _hook(compat.unet_class(), "forward", _wrap_forward)
    seen_dit = set()
    for spec in dit_specs.all_specs():
        dit_cls = compat.dit_class(spec.kind)
        if dit_cls is not None and dit_cls not in seen_dit:
            seen_dit.add(dit_cls)
            _hook(dit_cls, "forward", _wrap_dit_forward)
    _hook(processing.StableDiffusionProcessing, "close", _wrap_end_pass)
    _hook(sampler_mod, "sampling_prepare", _wrap_prepare, rebind=True)
    _hook(sampler_mod, "sampling_cleanup", _wrap_end_pass, rebind=True)
    _hook(common.mm(), "free_memory", _wrap_free_memory, rebind=True)
    _hook(common.mm(), "get_free_memory", _wrap_get_free_memory, rebind=True)
    _hook(common.mm(), "unload_all_models", _wrap_unload_all, rebind=True)
    if compat.is_neo():
        try:
            from backend.sampling import sampling_function as neo_sf

            if callable(getattr(neo_sf, "calc_cond_uncond_batch", None)):
                _hook(neo_sf, "calc_cond_uncond_batch", _wrap_calc_cond_uncond_batch, rebind=True)
            for slg_name in ("slg.py", "modules.processing_scripts.slg"):
                slg_mod = sys.modules.get(slg_name)
                cur = getattr(slg_mod, "_calc_cond_uncond_batch", None) if slg_mod is not None else None
                if callable(cur) and not getattr(cur, "_trt_slg_cond_first", False):
                    base = getattr(cur, "_trt_original", cur)
                    wrapped = _wrap_calc_cond_uncond_batch(base, allow_slg=True)
                    wrapped._trt_original = base
                    wrapped._trt_slg_cond_first = True
                    slg_mod._calc_cond_uncond_batch = wrapped
        except Exception as e:
            logger.debug(f"Couldn't hook Forge Neo's calc_cond_uncond_batch for COND-first split ordering: {e}")
    else:
        try:
            from ldm_patched.modules import ops as ldm_ops

            if _needs_async_offload_fix(ldm_ops, common.mm()):
                _hook(ldm_ops, "cast_bias_weight", _wrap_cast_bias_weight, rebind=True)
                logger.debug("Applied record_stream workaround for reForge's --async-offload cast_bias_weight.")
        except Exception as e:
            logger.debug(f"Couldn't check reForge's cast_bias_weight for --async-offload workaround: {e}")
    try:
        vae_cls = compat.vae_class()
        _hook(vae_cls, "decode", _wrap_vae(vae_run.decode, "decoder", "decode", "samples_in", check_options=True))
        _hook(vae_cls, "encode", _wrap_vae(vae_run.encode, "encoder", "encode", "pixel_samples"))
    except Exception as e:
        _hook_failed(f"Couldn't hook the WebUI's VAE, so it always runs on PyTorch: {e}")
    try:
        from modules import sd_vae

        for fn_name in ("reload_vae_weights", "restore_vae_weights"):
            if callable(getattr(sd_vae, fn_name, None)):
                _hook(sd_vae, fn_name, _wrap_vae_reload, rebind=True)
    except Exception as e:
        logger.debug(f"Couldn't hook sd_vae reload helpers: {e}")
    try:
        from modules import sd_samplers_cfg_denoiser

        _hook(sd_samplers_cfg_denoiser.CFGDenoiser, "forward", _wrap_denoiser)
    except Exception as e:
        _hook_failed(f"Couldn't hook the WebUI's CFG denoiser, so Speed Hacks never skip a step: {e}")
    try:
        from modules import sd_samplers_kdiffusion

        # AlterSampler and LCMSampler subclass KDiffusionSampler; AlterSampler overrides get_sigmas without calling super.
        classes = [sd_samplers_kdiffusion.KDiffusionSampler]
        for cls in classes:
            classes.extend(c for c in cls.__subclasses__() if c not in classes)
            if "get_sigmas" in cls.__dict__:
                _hook(cls, "get_sigmas", _wrap_get_sigmas)
    except Exception as e:
        _hook_failed(f"Couldn't hook the WebUI's sampler schedules, so Speed Hacks place their start and end shares by call count: {e}")
    try:
        from modules import prompt_parser

        _hook(prompt_parser, "reconstruct_cond_batch", _wrap_reconstruct_cond_batch, rebind=True)
        _hook(prompt_parser, "reconstruct_multicond_batch", _wrap_reconstruct_multicond_batch, rebind=True)
    except Exception as e:
        _hook_failed(f"Couldn't hook the WebUI's prompt schedules, so Speed Hacks see prompt edits a call late: {e}")


def _detach_and_clear_infotext(p):
    if p is None:
        return
    params = getattr(p, "extra_generation_params", None)
    if isinstance(params, dict):
        # Detach shallow copy (e.g. xyz_grid.py copy(p)) so Cell 1's TRT infotext never leaks into Cell 2.
        params = dict(params)
        for k in TRT_INFOTEXT_KEYS:
            params.pop(k, None)
        p.extra_generation_params = params


def new_batch():  # each batch starts on the engine that fits it best, not the one the last batch ended on
    global _pass_index
    _last_used.clear()
    had_passes = False
    with _diag_lock:
        if _last_run["passes"]:
            had_passes = True
            _last_run["passes"].clear()
            _last_run["vae"].pop("decode", None)
            _pass_index = 0
    if had_passes:
        proc = _generation() if _generation is not None else None
        _detach_and_clear_infotext(proc)


_generation = None
_generation_thread = None


def _note_speed_hacks(schedule):
    p = _generation() if _generation is not None else None
    if p is not None and isinstance(getattr(p, "extra_generation_params", None), dict):
        p.extra_generation_params["TensorRT"] = SPEED_HACKS
        p.extra_generation_params[INFOTEXT[FULL_START]] = round(schedule.warmup * 100)
        p.extra_generation_params[INFOTEXT[FULL_END]] = round(schedule.tail * 100)
        p.extra_generation_params[INFOTEXT[QUALITY]] = round(schedule.quality, 4)


def new_generation(p=None):
    global _generation, _generation_thread, _latest_sigmas
    end_pass()
    common.new_generation()
    _latest_sigmas = None
    _reset_diagnostics()
    _detach_and_clear_infotext(p)
    _generation = weakref.ref(p) if p is not None else None
    _generation_thread = threading.get_ident()
    if setting() not in (AUTOMATIC, SPEED_HACKS):
        for model in list(_models.values()):
            if model.opened:
                _unload(model, keep=False)
        vae_run.release_all()
        refits.clear()
        compat.trim_pin_pool(force=True)
    else:
        refits.trim()
        strips.trim_pinned()
        compat.trim_pin_pool()
        vae_run.prewarm()
    try:
        install_hooks()
    except Exception as e:
        notify(f"Couldn't hook reForge's sampler, so the engines don't run: {e}", e)
