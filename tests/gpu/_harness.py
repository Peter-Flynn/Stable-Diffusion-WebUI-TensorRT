import contextlib
import gc
import hashlib
import importlib.util
import os
import sys
import tempfile
import types
import unittest

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TRANSFORMERS_NO_FLAX", "1")

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

# Any edit to these files invalidates cached test .plan engines automatically so build/export regressions never use stale plans.
_BUILD_SRC_FILES = (
    "trt_unet/arch.py",
    "trt_unet/compat.py",
    "trt_unet/profiles.py",
    "trt_unet/store.py",
    "trt_unet/build/builder.py",
    "trt_unet/build/export.py",
    "trt_unet/build/graph.py",
    "trt_unet/build/quant.py",
    "trt_unet/dit/models.py",
    "trt_unet/dit/specs.py",
    "trt_unet/engine/staging.py",
    "trt_unet/speed/dit_math.py",
    "trt_unet/speed/fresh.py",
    "trt_unet/speed/unet.py",
    "trt_unet/vae/build.py",
    "trt_unet/vae/records.py",
    "trt_unet/vae/strips.py",
    "trt_unet/vae/wan.py",
)


def _preload_tensorrt():
    # Match preload.py: load the extension's libnvinfer before torch or host imports can bind another version.
    if "tensorrt" in sys.modules:
        return
    preload_path = os.path.join(REPO_ROOT, "preload.py")
    if os.path.isfile(preload_path):
        spec = importlib.util.spec_from_file_location("_trt_gpu_test_preload", preload_path)
        mod = importlib.util.module_from_spec(spec)
        with contextlib.suppress(Exception):
            spec.loader.exec_module(mod)


_preload_tensorrt()

import torch  # noqa: E402

_HOST_BOOTED = False
_HOST_DIR = None
_SRC_DIGEST = None


def cache_dir() -> str:
    d = os.environ.get("TRT_GPU_TEST_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "trt-gpu-tests")
    os.makedirs(d, exist_ok=True)
    return d


def build_source_digest() -> str:
    global _SRC_DIGEST
    if _SRC_DIGEST is None:
        h = hashlib.sha1()
        for rel in _BUILD_SRC_FILES:
            p = os.path.join(REPO_ROOT, rel)
            h.update(rel.encode("utf-8"))
            with open(p, "rb") as f:
                h.update(f.read())
        _SRC_DIGEST = h.hexdigest()[:12]
    return _SRC_DIGEST


def find_host_dir() -> str:
    global _HOST_DIR
    if _HOST_DIR is not None:
        return _HOST_DIR
    candidates = []
    if env := os.environ.get("TRT_HOST_DIR"):
        candidates.append(env)
    # In-place checkout inside <webui>/extensions/Stable-Diffusion-WebUI-TensorRT.
    candidates.append(os.path.dirname(os.path.dirname(REPO_ROOT)))
    candidates.extend(("/content/forge-neo", "/content/reForge", os.getcwd()))
    for cand in candidates:
        if not cand or not os.path.isdir(cand):
            continue
        if any(os.path.isdir(os.path.join(cand, d)) for d in ("backend", "ldm_patched", "comfy")):
            _HOST_DIR = os.path.abspath(cand)
            return _HOST_DIR
    return ""


def gpu_sm() -> int:
    if not torch.cuda.is_available():
        return 0
    major, minor = torch.cuda.get_device_capability()
    return major * 10 + minor


def require_gpu(min_sm: int = 75, *, need_host: bool = False):
    if not torch.cuda.is_available():
        raise unittest.SkipTest("CUDA GPU is not available")
    sm = gpu_sm()
    if sm < min_sm:
        raise unittest.SkipTest(f"GPU compute capability sm_{sm} < required sm_{min_sm}")
    try:
        import tensorrt as trt
    except ImportError as e:
        raise unittest.SkipTest(f"TensorRT is not installed: {e}") from None
    major = int(str(getattr(trt, "__version__", "0")).split(".", 1)[0])
    if major < 11:
        raise unittest.SkipTest(f"TensorRT 11+ required, found {getattr(trt, '__version__', '?')}")
    if need_host:
        boot_host()
    elif find_host_dir():
        boot_host()
    else:
        _install_minimal_modules("")
        _install_fallback_mm()


def _install_minimal_modules(host_dir: str):
    if "modules" in sys.modules and hasattr(sys.modules.get("modules.paths_internal"), "models_path"):
        return
    modules = sys.modules.setdefault("modules", types.ModuleType("modules"))
    if not hasattr(modules, "__path__"):
        modules.__path__ = []
    shared = sys.modules.get("modules.shared")
    if shared is None:
        shared = types.ModuleType("modules.shared")
        shared.opts = types.SimpleNamespace(
            sd_unet="Automatic",
            trt_speed_hacks_full_start=15,
            trt_speed_hacks_full_end=5,
            trt_speed_hacks_quality=0.8,
            data={},
        )
        shared.state = types.SimpleNamespace(sampling_steps=20, sampling_step=0, interrupted=False)
        shared.sd_model = None
        shared.cmd_opts = types.SimpleNamespace()
        sys.modules["modules.shared"] = shared
        modules.shared = shared
    paths = sys.modules.get("modules.paths_internal")
    if paths is None:
        paths = types.ModuleType("modules.paths_internal")
        paths.models_path = os.path.join(cache_dir(), "models_root")
        paths.data_path = host_dir or cache_dir()
        paths.script_path = host_dir or REPO_ROOT
        sys.modules["modules.paths_internal"] = paths
        modules.paths_internal = paths
    scripts = sys.modules.get("modules.scripts")
    if scripts is None:
        scripts = types.ModuleType("modules.scripts")
        scripts.basedir = lambda: REPO_ROOT
        sys.modules["modules.scripts"] = scripts
        modules.scripts = scripts
    devices = sys.modules.get("modules.devices")
    if devices is None:
        devices = types.ModuleType("modules.devices")
        devices.device = torch.device("cuda", torch.cuda.current_device())
        devices.cpu = torch.device("cpu")
        sys.modules["modules.devices"] = devices
        modules.devices = devices
    sd_unet = sys.modules.get("modules.sd_unet")
    if sd_unet is None:
        sd_unet = types.ModuleType("modules.sd_unet")
        sd_unet.SdUnetOption = type("SdUnetOption", (), {})
        sd_unet.SdUnet = type("SdUnet", (), {})
        sd_unet.current_unet = None
        sys.modules["modules.sd_unet"] = sd_unet
        modules.sd_unet = sd_unet


def _install_fallback_mm():
    if "backend.memory_management" in sys.modules or "ldm_patched.modules.model_management" in sys.modules:
        return
    dev = torch.device("cuda", torch.cuda.current_device())
    ldm = types.ModuleType("ldm_patched")
    ldm.__path__ = []
    ldm_m = types.ModuleType("ldm_patched.modules")
    ldm_m.__path__ = []
    mm = types.ModuleType("ldm_patched.modules.model_management")
    mm.current_loaded_models = []
    mm.get_torch_device = lambda: dev
    mm.get_free_memory = lambda d=None, torch_free_too=False: (
        (torch.cuda.mem_get_info(d or dev)[0], 0) if torch_free_too else torch.cuda.mem_get_info(d or dev)[0]
    )
    mm.free_memory = lambda req, d, keep_loaded=[]: []
    mm.soft_empty_cache = lambda force=False: torch.cuda.empty_cache()
    mm.unload_all_models = lambda: None
    ldm_m.model_management = mm
    ldm.modules = ldm_m
    sys.modules["ldm_patched"] = ldm
    sys.modules["ldm_patched.modules"] = ldm_m
    sys.modules["ldm_patched.modules.model_management"] = mm


def boot_host() -> str:
    global _HOST_BOOTED
    host = find_host_dir()
    if not host:
        raise unittest.SkipTest("No Forge Neo or reForge host checkout found (set TRT_HOST_DIR)")
    if _HOST_BOOTED:
        return host
    for p in (os.path.join(host, "modules_forge", "packages"), host):
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)
    _install_minimal_modules(host)
    # Forge Neo parses sys.argv on backend import; isolate from unittest CLI flags (-v, module names).
    orig_argv = list(sys.argv)
    sys.argv = ["webui.py"]
    try:
        if os.path.isdir(os.path.join(host, "backend")):
            import backend.memory_management  # noqa: F401
        elif os.path.isdir(os.path.join(host, "ldm_patched")):
            import ldm_patched.modules.model_management  # noqa: F401
        elif os.path.isdir(os.path.join(host, "comfy")):
            import comfy.model_management  # noqa: F401
    finally:
        sys.argv = orig_argv
    _HOST_BOOTED = True
    return host


@contextlib.contextmanager
def isolated_store(cache_key: str = None):
    # Redirects store.root() away from user models/Unet-trt/. When cache_key is set and TRT_GPU_TEST_REBUILD!=1,
    # reuses a source-fingerprinted cache dir (auto-invalidated on any build/graph/quant/model edit) while sharing
    # a persistent timing cache for fast cold rebuilds.
    boot_host()
    from modules import paths_internal
    from trt_unet import common

    prev_models_path = paths_internal.models_path
    timing_dir = os.path.join(cache_dir(), "timing")
    os.makedirs(timing_dir, exist_ok=True)
    timing_name = f"timing-{common.gpu_tag()}-{common.trt_tag()}.cache"
    shared_timing = os.path.join(timing_dir, timing_name)
    rebuild = os.environ.get("TRT_GPU_TEST_REBUILD", "").lower() in ("1", "true", "yes")
    if cache_key and not rebuild:
        store_dir = os.path.join(
            cache_dir(), "stores", f"{cache_key}-{build_source_digest()}-{common.gpu_tag()}-{common.trt_tag()}"
        )
        os.makedirs(store_dir, exist_ok=True)
        cm = contextlib.nullcontext(store_dir)
    else:
        cm = tempfile.TemporaryDirectory(prefix="trt_gpu_test_")
    with cm as root_dir:
        trt_dir = os.path.join(root_dir, "Unet-trt")
        os.makedirs(trt_dir, exist_ok=True)
        link_timing = os.path.join(trt_dir, timing_name)
        if not os.path.exists(link_timing) and not os.path.islink(link_timing):
            with contextlib.suppress(OSError):
                os.symlink(shared_timing, link_timing)
        paths_internal.models_path = root_dir
        try:
            yield root_dir
        finally:
            if os.path.isfile(link_timing) and not os.path.islink(link_timing):
                with contextlib.suppress(OSError):
                    os.replace(link_timing, shared_timing)
            paths_internal.models_path = prev_models_path


def load_or_build_engine(arch, patcher, profile, precision: str, *, need_shallow: bool = False):
    from unittest import mock
    from trt_unet import store
    from trt_unet.build import export

    rebuild = os.environ.get("TRT_GPU_TEST_REBUILD", "").lower() in ("1", "true", "yes")
    if not rebuild:
        for rec in store.engines(arch.id, precision=precision):
            if rec.profiles and rec.profiles[0] == profile and (not need_shallow or rec.shallow_plan):
                return rec
    if not need_shallow:
        orig_export = export.export_onnx

        def _no_shallow(*a, **kw):
            g = orig_export(*a, **kw)
            g["shallow"] = None
            return g

        ctx = mock.patch.object(export, "export_onnx", side_effect=_no_shallow)
    else:
        ctx = contextlib.nullcontext()
    with ctx:
        res = export.build(
            arch,
            patcher,
            [(0, profile)],
            optimization_level=0,
            mode=store.PER_PROFILE,
            profiles=None,
            precision=precision,
        )
    if not res.get("ok") or not res.get("records"):
        raise RuntimeError(f"Engine build failed for {arch.name} [{precision}]: {res}")
    return res["records"][0]


def load_or_build_vae(vae, arch_id: str, profile, *, build_strips: bool = True):
    from unittest import mock
    from trt_unet.arch import Arch
    from trt_unet.vae import build as vae_build, records as vae_records

    arch = Arch(id=arch_id, family="VaeTest", in_channels=4, context_dim=768, adm_channels=0, multiple=64)
    rebuild = os.environ.get("TRT_GPU_TEST_REBUILD", "").lower() in ("1", "true", "yes")
    if not rebuild:
        existing = vae_records.record_for(arch.id, vae)
        if existing is not None and existing.encoder is not None and (not build_strips or existing.is_wan or (existing.strips and existing.encoder_strips)):
            return arch, existing
    ctx = contextlib.nullcontext() if build_strips else mock.patch.object(vae_records, "strips_wanted", return_value={})
    with ctx, tempfile.TemporaryDirectory(prefix="trt_vae_work_") as work:
        rec, err, _ = vae_build.build(arch, [profile], work, optimization_level=0, vae=vae, force=True)
    if rec is None:
        raise RuntimeError(f"VAE build failed for {arch_id}: {err}")
    if rec.meta.get("version") != vae_records.ENGINE_VERSION:
        raise RuntimeError(f"Unexpected VAE engine version: {rec.meta.get('version')}")
    return arch, rec


def fetch_checkpoint(repo_id: str, filename: str, host_subdirs=()) -> str:
    base = os.path.basename(filename)
    host = find_host_dir()
    if host:
        for sub in host_subdirs:
            cand = os.path.join(host, "models", sub, base)
            if os.path.isfile(cand) and os.path.getsize(cand) > 10_000_000:
                return cand
    local_dir = os.path.join(cache_dir(), "models")
    os.makedirs(local_dir, exist_ok=True)
    dst = os.path.join(local_dir, base)
    if os.path.isfile(dst) and os.path.getsize(dst) > 10_000_000:
        return dst
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    from huggingface_hub import hf_hub_download

    cached = hf_hub_download(repo_id=repo_id, filename=filename)
    if not os.path.exists(dst):
        with contextlib.suppress(OSError):
            os.symlink(cached, dst)
    return dst if os.path.isfile(dst) else cached


def _set_shared_model(*, unet=None, vae=None):
    from modules import shared

    sd_model = types.SimpleNamespace(
        forge_objects=types.SimpleNamespace(unet=unet, vae=vae),
        sd_checkpoint_info=types.SimpleNamespace(title="gpu-test", filename="gpu-test.safetensors"),
    )
    shared.sd_model = sd_model
    return sd_model


def _import_reforge(name: str):
    import importlib

    for pkg in ("ldm_patched.modules", "comfy"):
        with contextlib.suppress(ImportError):
            return importlib.import_module(f"{pkg}.{name}")
    raise ImportError(f"Could not import {name} from ldm_patched.modules or comfy")


def load_vae(path: str):
    boot_host()
    from trt_unet import compat

    if compat.is_neo():
        orig_argv = list(sys.argv)
        sys.argv = ["webui.py"]
        try:
            from backend import loader as bl
            from backend.patcher.vae import VAE
        finally:
            sys.argv = orig_argv
        sd = bl.load_torch_file(path)
        if "decoder.post_quant_conv.weight" in sd:
            sd = bl.state_dict_prefix_replace(sd, {"decoder.post_quant_conv.": "post_quant_conv.", "encoder.quant_conv.": "quant_conv."})
        if "decoder.middle.0.residual.0.gamma" in sd:
            repo = os.path.join(bl.HF, "Qwen", "Qwen-Image")
            mod = bl.load_huggingface_component(None, "vae", "diffusers", "AutoencoderKLQwenImage", repo, sd)
            vae = VAE(model=mod, is_wan=True)
        elif "bn.running_mean" in sd:
            repo = os.path.join(bl.HF, "black-forest-labs", "FLUX.2-klein-9B")
            mod = bl.load_huggingface_component(None, "vae", "diffusers", "AutoencoderKLFlux2", repo, sd)
            vae = VAE(model=mod, is_flux2=True)
        else:
            repo = os.path.join(bl.HF, "stabilityai", "stable-diffusion-xl-base-1.0")
            comp = "vae_1_0" if os.path.isdir(os.path.join(repo, "vae_1_0")) else "vae"
            mod = bl.load_huggingface_component(None, comp, "diffusers", "AutoencoderKL", repo, sd)
            vae = VAE(model=mod)
    else:
        from safetensors.torch import load_file

        vae = _import_reforge("sd").VAE(sd=load_file(path, device="cpu"))
    _set_shared_model(vae=vae)
    return vae


def load_diffusion_patcher(path: str, *, unet_prefix: str = None):
    boot_host()
    from trt_unet import arch as arch_mod, compat

    if compat.is_neo():
        orig_argv = list(sys.argv)
        sys.argv = ["webui.py"]
        try:
            from diffusers import DiffusionPipeline
            from backend import loader as bl
            from backend.modules.k_prediction import PredictionDiscreteFlow, PredictionFlux
            from backend.patcher.unet import UnetPatcher
        finally:
            sys.argv = orig_argv
        state_dicts, guess = bl.split_state_dict(path)
        local_path = os.path.join(bl.HF, guess.huggingface_repo)
        cfg = DiffusionPipeline.load_config(local_path)
        diff_mod = sched = None
        for cname in ("unet", "transformer", "scheduler"):
            spec = cfg.get(cname)
            if isinstance(spec, list) and len(spec) == 2:
                comp_sd = state_dicts.pop(cname, None)
                comp = bl.load_huggingface_component(guess, cname, spec[0], spec[1], local_path, comp_sd)
                if cname == "scheduler":
                    sched = comp
                elif comp is not None:
                    diff_mod = comp
        del state_dicts
        if diff_mod is None:
            raise RuntimeError(f"Forge Neo failed to load diffusion model from {path}")
        mtype = getattr(getattr(guess, "model_type", None), "name", "")
        k_pred = PredictionDiscreteFlow(guess) if mtype == "FLOW" else (PredictionFlux(guess) if mtype == "FLUX" else None)
        patcher = UnetPatcher.from_model(
            model=diff_mod,
            diffusers_scheduler=None if k_pred is not None else sched,
            config=guess,
            k_predictor=k_pred,
        )
    else:
        from safetensors import safe_open

        ldm_sd = _import_reforge("sd")
        sd = {}
        with safe_open(path, framework="pt", device="cpu") as f:
            for k in f.keys():
                if unet_prefix is None or k.startswith(unet_prefix):
                    nk = k[len(unet_prefix):] if (unet_prefix and k.startswith(unet_prefix)) else k
                    sd[nk] = f.get_tensor(k)
        patcher = ldm_sd.load_unet_state_dict(sd)
        if patcher is None:
            raise RuntimeError(f"reForge failed to load UNet from {path}")
    sd_model = _set_shared_model(unet=patcher)
    arch = arch_mod.detect(patcher)
    if arch is None:
        raise RuntimeError(f"arch.detect() returned None for {path}")
    return sd_model, patcher, arch


def load_lora_into_patcher(patcher, lora_path: str, strength: float = 1.0):
    from safetensors.torch import load_file
    from trt_unet import compat

    lora_sd = load_file(lora_path, device="cpu")
    if compat.is_neo():
        from backend.patcher import lora as lora_mod
    else:
        lora_mod = _import_reforge("lora")
    key_map = lora_mod.model_lora_keys_unet(patcher.model, {})
    loaded = lora_mod.load_lora(lora_sd, key_map)
    if isinstance(loaded, tuple):
        loaded = loaded[0]
    patcher.add_patches(loaded, strength)


def cleanup_gpu():
    with contextlib.suppress(Exception):
        from trt_unet.runtime import hooks as runtime

        runtime.release_all()
    with contextlib.suppress(Exception):
        from trt_unet.vae import run as vae_run

        vae_run.release_all()
    with contextlib.suppress(Exception):
        from trt_unet import common

        common.mm().unload_all_models()
    with contextlib.suppress(Exception):
        from modules import shared

        shared.sd_model = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def setup_engine_case(
    cls,
    cache_key: str,
    repo_id: str,
    filename: str,
    profile_kw: dict,
    precision: str,
    *,
    min_sm: int = 75,
    host_subdirs=(),
    unet_prefix: str = None,
    need_shallow: bool = False,
    want_shallow: bool = None,
):
    require_gpu(min_sm=min_sm, need_host=True)
    cls._store_ctx = isolated_store(cache_key)
    cls._store_ctx.__enter__()
    try:
        from trt_unet import common
        from trt_unet.dit import specs as dit_specs
        from trt_unet.engine.weights import EffectiveWeights
        from trt_unet.profiles import Profile
        from trt_unet.runtime import feeds, trt_model

        ckpt = fetch_checkpoint(repo_id, filename, host_subdirs=host_subdirs)
        cls.sd_model, cls.patcher, cls.arch = load_diffusion_patcher(ckpt, unet_prefix=unet_prefix)
        cls.spec = dit_specs.spec_for(cls.arch.kind) if cls.arch.is_dit else None
        cls.profile = Profile(**profile_kw)
        cls.record = load_or_build_engine(cls.arch, cls.patcher, cls.profile, precision, need_shallow=need_shallow)
        cls.trt_model = trt_model.model_for(cls.record)
        cls.trt_model.weights = EffectiveWeights(cls.patcher)
        if want_shallow is not None:
            cls.trt_model.want_shallow = want_shallow
        common.register(cls.trt_model)
        cls.feed_builder = feeds.FeedBuilder(cls.arch, cls.patcher.model.diffusion_model, cls.spec, cls.record)
    except BaseException:
        cls._store_ctx.__exit__(None, None, None)
        cleanup_gpu()
        raise


def setup_vae_case(
    cls,
    cache_key: str,
    repo_id: str,
    filename: str,
    arch_id: str,
    profile_kw: dict,
    *,
    min_sm: int = 75,
    build_strips: bool = True,
):
    require_gpu(min_sm=min_sm, need_host=True)
    cls._store_ctx = isolated_store(cache_key)
    cls._store_ctx.__enter__()
    try:
        from trt_unet.profiles import Profile

        path = fetch_checkpoint(repo_id, filename, host_subdirs=("VAE",))
        cls.vae = load_vae(path)
        cls.profile = Profile(**profile_kw)
        cls.arch, cls.record = load_or_build_vae(cls.vae, arch_id, cls.profile, build_strips=build_strips)
    except BaseException:
        cls._store_ctx.__exit__(None, None, None)
        cleanup_gpu()
        raise


def teardown_case(cls):
    cleanup_gpu()
    cls._store_ctx.__exit__(None, None, None)


def assert_parity(tc: unittest.TestCase, ref: torch.Tensor, tst: torch.Tensor, *, cos_min: float = 0.995, mae_max: float = 0.05, label: str = ""):
    tc.assertEqual(tuple(ref.shape), tuple(tst.shape), f"{label}: shape mismatch {tuple(ref.shape)} vs {tuple(tst.shape)}")
    a = ref.detach().float().cpu().reshape(-1)
    b = tst.detach().float().cpu().reshape(-1)
    tc.assertTrue(bool(torch.isfinite(b).all()), f"{label}: non-finite values in TRT output")
    diff = (a - b).abs()
    mae = float(diff.mean().item())
    max_abs = float(diff.max().item())
    denom = float((a.norm() * b.norm()).item())
    cos = 1.0 if denom == 0.0 else float((torch.dot(a, b) / denom).item())
    tag = f"{label}: " if label else ""
    tc.assertGreaterEqual(cos, cos_min, f"{tag}cosine={cos:.6f} < {cos_min} (mae={mae:.5f}, max={max_abs:.5f})")
    tc.assertLessEqual(mae, mae_max, f"{tag}mae={mae:.5f} > {mae_max} (cosine={cos:.6f}, max={max_abs:.5f})")
    return cos, mae, max_abs
