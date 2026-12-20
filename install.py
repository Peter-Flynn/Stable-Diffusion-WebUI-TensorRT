import logging
import os
import re
import sys
from importlib import metadata

import launch

MIN_TRT = (11, 0)
logger = logging.getLogger("TensorRT")


_KNOWN_TRT = ("tensorrt", "tensorrt-cu13", "tensorrt-cu12", "tensorrt-bindings", "tensorrt-cu13-bindings", "tensorrt-cu12-bindings")


def _parse_version(raw: str) -> tuple:
    return tuple(map(int, re.findall(r"\d+", raw or "")))


def _meets_min(ver: tuple) -> bool:
    return (ver[:2] + (0, 0))[:2] >= MIN_TRT


def installed_tensorrt():
    found = []
    # Probe known distribution names first to avoid scanning every dist's METADATA on startup; fall back to full scan
    # when none meets MIN_TRT so future packages (e.g. tensorrt-cu14) are still discovered.
    for name in _KNOWN_TRT:
        raw_ver = _installed_version(name)
        if raw_ver is not None:
            pkg, is_full = (name[:-len("-bindings")], False) if name.endswith("-bindings") else (name, True)
            found.append((_parse_version(raw_ver), is_full, pkg, raw_ver))
    if not found or not _meets_min(max(found)[0]):
        for dist in metadata.distributions():
            meta = dist.metadata
            name = ((meta.get("Name") if meta is not None else None) or "").lower().replace("_", "-")
            match = re.fullmatch(r"(tensorrt(?:-cu\d+)?)(-bindings)?", name)
            if match:
                raw_ver = dist.version or ""
                found.append((_parse_version(raw_ver), match.group(2) is None, match.group(1), raw_ver))
    if not found:
        return None, None, ()
    ver, _, pkg, raw_ver = max(found)
    return pkg, raw_ver, ver


def _installed_version(name: str):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _tensorrt_package(fallback: str = "tensorrt") -> str:
    try:
        import torch

        cuda = getattr(torch.version, "cuda", None) or ""
        major = int(cuda.split(".")[0]) if cuda else None
    except Exception:
        major = None
    return f"tensorrt-cu{major}" if major in (12, 13) else fallback


def _install_onnx():
    # Constrain already-installed numpy and protobuf so pip picks a compatible onnx release (e.g. 1.17.x)
    # instead of pulling ml-dtypes / protobuf 7 and upgrading reForge's pinned numpy 1.x or protobuf 3.x.
    np_ver = _installed_version("numpy")
    pb_ver = _installed_version("protobuf")
    np_pin = [f'"numpy=={np_ver}"'] if np_ver else []
    pb_pin = []
    if pb_ver:
        nums = re.findall(r"\d+", pb_ver)
        if nums:
            major = int(nums[0])
            if major >= 4 or sys.version_info < (3, 13):
                pb_pin = [f'"protobuf<{major + 1}"']
    try:
        launch.run_pip(" ".join(["install", "onnx", *np_pin, *pb_pin]), "onnx", live=True)
    except Exception:
        if pb_pin:
            launch.run_pip(" ".join(["install", "onnx", *np_pin]), "onnx", live=True)
        else:
            raise


def install():
    if os.environ.get("TRT_EXTENSION_SKIP_INSTALL", "").lower() in ("1", "true", "yes"):
        return
    package, version, parsed = installed_tensorrt()
    if package is None:
        target = _tensorrt_package()
        launch.run_pip(f"install {target}", target, live=True)
    elif not _meets_min(parsed):
        target = _tensorrt_package(fallback=package)
        print(f"[TensorRT] Updating {package} {version} to {target}: this extension needs TensorRT {MIN_TRT[0]} or later.")
        if package != target:
            stale = [p for p in (package, f"{package}-bindings", f"{package}-libs") if _installed_version(p) is not None]
            if stale:
                launch.run_pip("uninstall -y " + " ".join(stale), f"old {package}", live=True)
        launch.run_pip(f"install -U {target}", target, live=True)
    if not launch.is_installed("onnx"):
        _install_onnx()


try:
    install()
except Exception as e:
    logger.error(f"Couldn't install TensorRT: {e}")
