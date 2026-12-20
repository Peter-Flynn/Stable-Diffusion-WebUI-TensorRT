# Resident TensorRT UNet/DiT model management: TrtModel (reForge/Neo ManagedModel wrapper), shared activation arena pool,
# LRU residency registry, VRAM eviction protection hooks, release_models, and memory telemetry snapshot.
import contextlib
import gc
import os
import time

import torch

from .. import arch as arch_mod
from .. import common, store
from ..build import quant
from ..engine import gpu, refits, staging
from ..vae import strips
from ..common import logger, notify
from ..engine.weights import EffectiveWeights

_models = {}
_last_used = {}
_locked = {}  # arch_id -> record.key of sole-resident multi-size engine from the last pass, kept across batches
_use_order = {}  # record.key -> monotonic use tick for LRU eviction among resident TrtModels
_use_tick = 0
_unet_arenas = {}  # (device.type, device.index) -> shared Arena across co-resident UNet TrtModels
_no_free = 0  # > 0 inside _begin()'s sampling_prepare: keeps engines from being evicted while patches apply
_kept = []  # model tuples appended to keep_loaded by wrap_free_memory


class DoesNotFit(RuntimeError):
    pass


def _arena_key(dev) -> tuple:
    d = torch.device(dev)
    return (d.type, common.device_index(d) if d.type == "cuda" else d.index)


def unet_arena(dev):
    from ..engine.runner import Arena

    key = _arena_key(dev)
    arena = _unet_arenas.get(key)
    if arena is None:
        arena = _unet_arenas[key] = Arena()
    return arena


def release_unet_arena(dev=None):
    if dev is None:
        for arena in list(_unet_arenas.values()):
            arena.release()
        return
    arena = _unet_arenas.get(_arena_key(dev))
    if arena is not None:
        arena.release()


def arena_bytes(model: "TrtModel") -> int:
    arena = model.engine.arena.memory if model.engine is not None else None
    return arena.numel() if arena is not None else 0


def load_bytes(model: "TrtModel", want_shallow: bool, weights=None) -> int:
    if model.loaded:
        return model._serialized_size("shallow") if want_shallow and not model.shallow_loaded else 0
    return model.full(want_shallow, model._kept(weights))


def make_room_evicting(need: int, dev, keep) -> int:
    free = common.make_room(need, dev, keep)
    if free < need:
        with common.evictable():
            free = common.make_room(need, dev, keep)
    return free


def is_oom(error, failures: int) -> bool:
    from ..engine import runner as engine_mod

    return engine_mod.is_oom(error, failures)


def refit_times(refit: dict) -> str:
    details = []
    if refit.get("passthrough"):
        details.append(f"{refit['passthrough']} native pass-through")
    if refit["patched"]:
        details.append(f"{refit['patched']} with LoRAs")
    note = f" ({', '.join(details)})" if details else ""
    return f"refitted {refit['count']} weights{note} in {refit['seconds']:.1f}s"


def loaded_entries(*models, engines: bool = False):
    return [
        lm for lm in common.mm().current_loaded_models
        if lm.model is not None and (
            (engines and getattr(lm.model, "evicted_last", False))
            or common.matches_model(lm, models)
        )
    ]


@contextlib.contextmanager
def keeping(*models):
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
def suppress_free():
    global _no_free
    _no_free += 1
    try:
        yield
    finally:
        _no_free -= 1


def hold_entry(prev, *models):
    if prev is not None:
        with contextlib.suppress(ValueError):
            _kept.remove(prev)
    if not models:
        return None
    entry = tuple(models)
    _kept.append(entry)
    return entry


def wrap_free_memory(original):
    # Engines are costliest to bring back, so they go last, LRU-first, and only when evicting them meets memory_required.
    def free_memory(memory_required, device, keep_loaded=[], *args, **kwargs):
        if _no_free:
            return []
        keep = list(keep_loaded or ())
        if _kept:
            extra = loaded_entries(*(m for group in list(_kept) for m in group))
            keep.extend(lm for lm in extra if lm not in keep)
        mm = common.mm()
        engines = []
        if not getattr(mm, "DISABLE_SMART_MEMORY", False):
            engines = [
                lm for lm in mm.current_loaded_models
                if getattr(lm.model, "evicted_last", False)
                and (device is None or common.same_device(lm.device, device))
                and lm not in keep
            ]
        evicting = common.is_evicting()
        if not engines:
            return original(memory_required, device, keep, *args, **kwargs)
        unloaded = original(memory_required, device, keep + engines, *args, **kwargs)
        if device is None:
            return unloaded
        short = memory_required - mm.get_free_memory(device)
        if short > 0 and (evicting or short <= sum(lm.model_loaded_memory() for lm in engines)):
            ordered = sorted(engines, key=lambda lm: _use_order.get(getattr(getattr(lm.model, "record", None), "key", None), 0))
            for i in range(1, len(ordered) + 1):
                unloaded += original(memory_required, device, keep + ordered[i:], *args, **kwargs)
                if i < len(ordered) and mm.get_free_memory(device) >= memory_required:
                    break
        return unloaded

    return free_memory


def wrap_get_free_memory(original):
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


def wrap_unload_all(original):
    def unload_all_models(*args, **kwargs):
        with common.evictable(), common.on_device():
            return original(*args, **kwargs)

    return unload_all_models


class TrtModel(common.ManagedModel):
    # Implements the parts of ModelPatcher that reForge/Neo's LoadedModel calls, so the model manager can hold an engine
    # (and its Speed Hacks partner) like any model. Its size is what gpu.py measured once loaded, an estimate before.

    def __init__(self, record: store.Record):
        self.record = record
        # Key into gpu.py's per-owner accounting; must be unique per engine record.
        self.owner = f"{record.arch.label} {record.label} ({record.engine_key})"
        self.name = f"{record.arch.name} {record.label}"
        self.hacks = record.speed_hacks
        self.model = common.DummyModel()
        self.load_device = common.device()
        self.offload_device = torch.device("cpu")
        self.engine = self.shallow = None
        self.want_shallow = False
        self.shallow_failed = False
        self.weights = None
        self.applied = {}
        self._applied_fast = {}
        self._sync_seq = 0
        self._plan_bytes = {}
        self._call_bytes_cache = {}
        self._rho_cache = {}
        self.took = {}  # took_key() tuple -> VRAM TensorRT actually needed, recorded when it didn't fit
        self.keep = True  # whether unloading serializes the engine to RAM first (refits.py)

    def _engines(self):
        if self.engine is None:
            from ..engine.runner import Engine

            arena = unet_arena(self.load_device)
            self.engine = Engine(self.record.plan, arena, self.owner, use_cuda_graph=True)
            if self.hacks:
                self.shallow = Engine(self.record.shallow_plan, arena, self.owner, use_cuda_graph=True)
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

    def model_dtype(self):
        return quant.compute_dtype(self.record.precision, arch=self.record.arch)

    def _drop_shallow(self, *, account: bool = False, grew: int = 0, mark_failed: bool = True):
        engine = self.shallow
        if account and not gpu.counting(self.owner):
            if gpu.attached():
                before, prev_extra = gpu.ledger(self.owner), engine.total_extra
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
        if hasattr(self, "_applied_fast"):
            self._applied_fast.pop("shallow", None)
        self.want_shallow = False
        if mark_failed:
            self.shallow_failed = True

    def partially_load(self, device, extra_memory=0, force_patch_weights=False):
        from ..engine import runner as engine_mod

        if self.loaded:
            return 0
        temp_weights = self.weights is None
        # Loaded by reForge outside a sampling pass: borrow the loaded checkpoint's weights temporarily.
        if temp_weights:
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
                        common.free_all(self.load_device)
                    with gpu.loading(self.owner):
                        engine = self._engines()
                        self.applied = {}
                        self._applied_fast = {}
                        plan_seconds = self._load("unet", engine, kept)
                        refit, more, kept = self._load_engines(kept, retry_oom=not attempt)
                    plan_seconds += more
                    break
                except Exception as e:
                    past = self.opened
                    if not attempt:
                        common.clear_traceback(e)  # its frames reference what TensorRT allocated for the failed load
                    self._discard()
                    if attempt:
                        raise
                    # TRT 11.5 allocates ~0.7 GiB on the first refit outside IGpuAllocator and reports OOM there as
                    # an API usage error ("Refit + Sparsity"); retry once after freeing all VRAM.
                    ran_out = is_oom(e, failures) or isinstance(e, engine_mod.RefitFailed)
                    if past and not ran_out and engine_mod.own_allocator(failures, self.owner, e):
                        continue
                    if gpu.attached() and not ran_out:
                        raise
                    logger.info(f"Loading the {self.name} ran out of VRAM with {common.gib(need)} freed ({e}); freeing all there is and trying again.")
            refits.used(self.record.key)
            hacks = " with Speed Hacks" if self.shallow_loaded else ""
            how = ["from RAM" if kept else f"plan {plan_seconds:.1f}s"] + ([refit_times(refit)] if refit else [])
            logger.info(f"Loaded the {self.name}{hacks} in {time.time() - start:.1f}s ({', '.join(how)}); it holds {common.gib(gpu.held(self.owner))} of VRAM.")
            common.memory(f"after loading the {self.name}")
            return self.model_size()
        finally:
            if not self.loaded and self.opened:
                self._discard()
            if temp_weights or not self.loaded:
                self.weights = None
            if not self.loaded:
                self.want_shallow = False

    def _load_engines(self, kept, retry_oom: bool = False) -> tuple:
        from ..engine import runner as engine_mod

        plan_seconds = 0.0
        kept = kept if "unet" in self.applied else None
        if self.want_shallow and self.shallow is not None:
            engine_mod.LOGGER.clear()
            failures = gpu.failures()
            try:
                plan_seconds += self._load("shallow", self.shallow, kept)
            except Exception as e:
                ran_out = is_oom(e, failures)
                if retry_oom and ran_out:
                    raise
                notify(f"Couldn't load the Speed Hacks part of the {self.name}, so it runs without Speed Hacks: {e}")
                self._drop_shallow(mark_failed=not ran_out)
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
        if hasattr(self, "_applied_fast"):
            self._applied_fast.pop(role, None)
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
                        if is_oom(e, failures):
                            # Out of VRAM, not a bad RAM copy: partially_load frees room and reloads it.
                            raise
                        logger.info(f"Couldn't load the {self.name} from RAM ({e}); loading its plan and refitting it instead.")
                        refits.drop(self.record.key, role)
        return engine.load()

    def _kept(self, weights=None):
        weights = weights if weights is not None else self.weights
        entry = refits.get(self.record.key)
        if entry is None or weights is None:
            return None
        wanted = weights.signature_fn()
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
        from ..engine import runner as engine_mod

        if not self.loaded or self.shallow is None or self.shallow.loaded:
            return
        kept = self._kept()
        need = common.padded(self.full(True, kept) - self.full(False, kept))
        make_room_evicting(need, self.load_device, loaded_entries(self))
        start = time.time()
        load, failures = {}, gpu.failures()
        try:
            with gpu.loading(self.owner) as load:
                self._load("shallow", self.shallow, kept)
                self.sync(quiet=True, drop_shallow=False, keep_act_scales=keep_act_scales)
        except BaseException as e:
            ran_out = isinstance(e, Exception) and (is_oom(e, failures) or isinstance(e, engine_mod.RefitFailed))
            self._drop_shallow(grew=load.get("grew", 0), mark_failed=isinstance(e, Exception) and not ran_out)
            raise
        logger.info(f"Loaded the Speed Hacks part of the {self.name} in {time.time() - start:.1f}s; the engine holds {common.gib(gpu.held(self.owner))} of VRAM with it.")

    def detach(self, unpatch_all=True):
        if unpatch_all and self.opened:
            try:
                if self.keep and self.loaded:
                    try:
                        self._keep()
                    except Exception as e:
                        logger.warning(f"Couldn't keep the {self.name} in RAM, so loading it again will refit it: {e}")
            finally:
                if self.shallow is not None:
                    self.shallow.unload()
                self.engine.unload()
                self.applied, self._applied_fast, self.shallow_failed, self.want_shallow, self.weights = {}, {}, False, False, None
                self._call_bytes_cache.clear()
                self._rho_cache.clear()
                left = gpu.ledger(self.owner)
                if left:
                    logger.debug(f"TensorRT still holds {common.gib(left)} of the {self.name}'s VRAM after unloading it.")
                gpu.forget(self.owner)
                logger.info(f"Unloaded the {self.name}.")
        return self.model

    def sync(self, quiet=False, retry_shallow_oom: bool = False, drop_shallow: bool = True, keep_act_scales: bool = False, refresh_params: bool = True):
        from ..engine import runner as engine_mod

        weights = self.weights
        weights.refresh(keep_act_scales=keep_act_scales, refresh_params=refresh_params)
        fast_sig = (weights.base_version, weights.all_patches_signature(), weights._act_scale_signature())
        applied_fast = getattr(self, "_applied_fast", None)
        if applied_fast is None:
            applied_fast = self._applied_fast = {}
        total = None
        sig_fn = None
        for role, engine in (("unet", self.engine), ("shallow", self.shallow)):
            if engine is None or not engine.loaded:
                continue
            applied = self.applied.get(role, {})
            if applied and applied_fast.get(role) == fast_sig:
                continue
            if sig_fn is None:
                sig_fn = weights.signature_fn()
            wanted = {name: sig_fn(name) for name in engine.weight_names if weights.has(name)}
            changed = [name for name in wanted if applied.get(name) != wanted[name]]
            if not changed:
                if applied:
                    applied_fast[role] = fast_sig
                continue
            self.applied[role] = {}
            applied_fast.pop(role, None)
            refits.drop(self.record.key, role)
            torch.cuda.current_stream(self.load_device).synchronize()  # no inference in flight while the weights change
            can_retry = not gpu.counting(self.owner)
            if can_retry and len(changed) >= 16 and common.free(self.load_device, at_least=1 << 30) < (1 << 30):
                # Free activations and evictable non-engines (CLIP/VAE) before a large live refit so GPU staging fits without touching other UNet engines.
                engine.release_activations()
                if common.free(self.load_device, at_least=1 << 30) < (1 << 30):
                    common.make_room(1 << 30, self.load_device, loaded_entries(self, engines=True))
            seconds, pt_count, dropped = None, 0, False
            for attempt in (0, 1) if can_retry else (0,):
                engine_mod.LOGGER.clear()
                failures = gpu.failures()
                pt_before = getattr(weights, "passthrough_count", 0)
                try:
                    seconds = engine.refit(changed, weights.tensor)
                    pt_count = getattr(weights, "passthrough_count", 0) - pt_before
                    break
                except Exception as e:
                    oom = is_oom(e, failures)
                    ran_out = oom or isinstance(e, engine_mod.RefitFailed)
                    if can_retry and ran_out and not attempt:
                        common.clear_traceback(e)
                        engine.release_activations()
                        common.free_all(self.load_device, loaded_entries(self))
                        continue
                    if role != "shallow" or not drop_shallow or (retry_shallow_oom and ran_out):
                        raise
                    notify(f"Couldn't refit the Speed Hacks part of the {self.name}, so it runs without Speed Hacks: {e}")
                    common.clear_traceback(e)
                    self._drop_shallow(account=True, mark_failed=not ran_out)
                    dropped = True
                    break
            if dropped:
                continue
            self.applied[role] = wanted
            self._applied_fast[role] = fast_sig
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
            logger.info(f"The {self.name} {refit_times(total)}.")
        return total


def unload(model: TrtModel, keep: bool = True):
    model.keep = keep
    try:
        common.unregister(model)
    finally:
        model.keep = True


def drop_unloaded(record):
    failed = _models.get(record.key)
    if failed is not None and failed.opened and not failed.loaded:
        unload(failed, keep=False)


def get_model(key):
    return _models.get(key)


def loaded_models(device=None, *, opened_only: bool = False) -> list:
    return [
        m for m in list(_models.values())
        if (m.opened if opened_only else m.loaded)
        and (device is None or common.same_device(m.load_device, device))
    ]


def clear_weights(weights):
    for model in list(_models.values()):
        if model.weights is weights:
            model.weights = None


def model_for(record: store.Record) -> TrtModel:
    model = _models.get(record.key)
    if model is None or (model.record.meta is not record.meta and model.record.meta != record.meta):
        if model is not None:
            unload(model, keep=False)
            refits.drop(record.key)
        model = _models[record.key] = TrtModel(record)
    return model


def mark_used(arch_id: str, key):
    global _use_tick
    _last_used[arch_id] = key
    _use_tick += 1
    _use_order[key] = _use_tick


def use_order(key) -> int:
    return _use_order.get(key, 0)


def is_most_recent(key) -> bool:
    return _use_order.get(key) == _use_tick


def last_used(arch_id: str):
    return _last_used.get(arch_id)


def clear_last_used():
    _last_used.clear()


def locked(arch_id: str):
    return _locked.get(arch_id)


def set_locked(arch_id: str, key):
    if key is None:
        _locked.pop(arch_id, None)
    else:
        _locked[arch_id] = key


def release_models(clear_ram_cache: bool = True):
    from ..vae import run as vae_run

    for model in list(_models.values()):
        unload(model, keep=False)
    _models.clear()
    release_unet_arena()
    _unet_arenas.clear()
    _last_used.clear()
    _locked.clear()
    _use_order.clear()
    vae_run.release_all()
    if clear_ram_cache:
        refits.clear()
    gpu.promote_pool(flush=True)
    staging.trim_pin_pool(force=True)
    gc.collect()
    common.mm().soft_empty_cache(force=True)


def unload_inactive():
    from ..vae import run as vae_run

    freed = False
    for model in list(_models.values()):
        if model.opened:
            unload(model, keep=False)
            freed = True
    freed = bool(vae_run.release_all()) or freed
    refits.clear()
    staging.trim_pin_pool(force=True)
    if freed:
        release_unet_arena()
        gpu.promote_pool(flush=True)
        common.mm().soft_empty_cache(force=True)


def memory_snapshot() -> dict:
    from ..vae import run as vae_run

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
            "arena_bytes": int(arena_bytes(m)),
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
        "pinned_host_bytes": int(strips.pinned_bytes() + staging.pin_pool_bytes()),
    }
