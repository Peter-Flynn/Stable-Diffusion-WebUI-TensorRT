"""Minimal offline WebUI/TRT/Gradio stubs shared across all unit tests (installed once per process)."""
import importlib.machinery
import importlib.util
import os
import sys
import types

_LAZY_TORCH = frozenset((
    "torch._meta_registrations",
    "torch.distributed._meta_registrations",
    "torch._native",
))


def _import_torch():
    if "torch" in sys.modules:
        return sys.modules["torch"]
    os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

    class _LazyTorchFinder:
        _in = False

        def find_spec(self, fullname, path, target=None):
            if self._in or fullname not in _LAZY_TORCH:
                return None
            self._in = True
            try:
                for finder in sys.meta_path:
                    if finder is self:
                        continue
                    spec = finder.find_spec(fullname, path, target)
                    if spec is not None:
                        if isinstance(spec.loader, importlib.machinery.SourceFileLoader):
                            spec.loader = importlib.util.LazyLoader(spec.loader)
                        return spec
            finally:
                self._in = False
            return None

    finder = _LazyTorchFinder()
    sys.meta_path.insert(0, finder)
    try:
        import torch
    finally:
        if finder in sys.meta_path:
            sys.meta_path.remove(finder)
    return torch


torch = _import_torch()

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def install():
    if "tensorrt" not in sys.modules and importlib.util.find_spec("tensorrt") is None:
        trt = types.ModuleType("tensorrt")
        trt.__version__ = "11.0.0"
        trt.DataType = types.SimpleNamespace(
            FLOAT="FLOAT", HALF="HALF", BF16="BF16", INT32="INT32", INT64="INT64",
            BOOL="BOOL", INT8="INT8", FP8="FP8", INT4="INT4", FP4="FP4", E8M0="E8M0", UINT8="UINT8",
        )
        trt.TensorLocation = types.SimpleNamespace(HOST="HOST", DEVICE="DEVICE")

        class ILogger:
            ERROR = 1
            INTERNAL_ERROR = 0
            WARNING = 2
            INFO = 3
            VERBOSE = 4

        trt.ILogger = ILogger
        trt.IProfiler = type("IProfiler", (), {})
        trt.IGpuAllocator = type("IGpuAllocator", (), {})
        sys.modules["tensorrt"] = trt

    if "gradio" not in sys.modules and importlib.util.find_spec("gradio") is None:
        gr = types.ModuleType("gradio")
        gr.__version__ = "4.40.0"
        gr.update = lambda **kw: kw
        gr.Progress = lambda *a, **kw: None
        sys.modules["gradio"] = gr

    if "modules" in sys.modules:
        return

    modules = types.ModuleType("modules")
    modules.__path__ = []

    sd_unet = types.ModuleType("modules.sd_unet")
    sd_unet.SdUnetOption = type("SdUnetOption", (), {})
    sd_unet.SdUnet = type("SdUnet", (), {})

    ui_common = types.ModuleType("modules.ui_common")
    ui_common.refresh_symbol = "R"

    ui_components = types.ModuleType("modules.ui_components")
    ui_components.ToolButton = type("ToolButton", (), {})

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

    paths = types.ModuleType("modules.paths_internal")
    paths.models_path = "/tmp/trt_test_models"

    scripts = types.ModuleType("modules.scripts")
    scripts.basedir = lambda: ROOT

    ldm = types.ModuleType("ldm_patched")
    ldm.__path__ = []
    ldm_m = types.ModuleType("ldm_patched.modules")
    ldm_m.__path__ = []
    mm = types.ModuleType("ldm_patched.modules.model_management")
    mm.current_loaded_models = []
    mm.VRAMState = types.SimpleNamespace(NO_VRAM=0, LOW_VRAM=1, NORMAL_VRAM=2, HIGH_VRAM=3)
    mm.vram_state = mm.VRAMState.NORMAL_VRAM
    mm.DISABLE_SMART_MEMORY = False
    mm.get_torch_device = lambda: torch.device("cpu")
    mm.get_free_memory = lambda dev=None, torch_free_too=False: (16 << 30, 0) if torch_free_too else (16 << 30)
    mm.free_memory = lambda req, dev, keep_loaded=[]: []
    mm.soft_empty_cache = lambda force=False: None
    mm.load_models_gpu = lambda models, memory_required=0: None
    mm.unload_all_models = lambda: None
    mm.LoadedModel = type(
        "LoadedModel",
        (),
        {
            "__init__": lambda self, m: setattr(self, "model", m) or setattr(self, "device", getattr(m, "load_device", torch.device("cpu"))),
            "model_loaded_memory": lambda self: self.model.loaded_size(),
            "model_unload": lambda self: self.model.detach(),
        },
    )

    lora = types.ModuleType("ldm_patched.modules.lora")

    def _calculate_weight(patches, weight, key):
        out = weight.clone()
        for strength, patch, strength_model, *_ in patches:
            if isinstance(patch, tuple) and patch[0] == "lora":
                up, down, alpha = patch[1][0], patch[1][1], patch[1][2]
                scale = strength * (float(alpha) / down.shape[0] if alpha is not None else 1.0)
                out = out + scale * (up.to(out.dtype) @ down.to(out.dtype)).reshape(out.shape)
        return out

    lora.calculate_weight = _calculate_weight
    ldm_m.model_management = mm
    ldm_m.lora = lora
    ldm.modules = ldm_m

    modules.sd_unet = sd_unet
    modules.shared = shared
    modules.paths_internal = paths
    modules.scripts = scripts
    modules.ui_common = ui_common
    modules.ui_components = ui_components

    for name, mod in (
        ("modules", modules),
        ("modules.sd_unet", sd_unet),
        ("modules.shared", shared),
        ("modules.paths_internal", paths),
        ("modules.scripts", scripts),
        ("modules.ui_common", ui_common),
        ("modules.ui_components", ui_components),
        ("ldm_patched", ldm),
        ("ldm_patched.modules", ldm_m),
        ("ldm_patched.modules.model_management", mm),
        ("ldm_patched.modules.lora", lora),
    ):
        sys.modules[name] = mod


install()
