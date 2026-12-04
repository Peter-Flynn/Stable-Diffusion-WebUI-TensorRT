# Agent Rules for `tests/`

## Permission Gate

**NEVER add new tests or test files unless explicitly granted permission by the repository owner.** Modifying existing tests is only permitted when fixing a broken test caused by an intentional production change or when explicitly directed by the owner.

## Shared Standards (`tests/cpu/` and `tests/gpu/`)

Every test in this directory MUST obey all of the following rules:

1. **Bare minimum only:** Include only the absolute bare minimum necessary to catch real regressions across the codebase. Do not add redundant, speculative, or low-signal tests.
2. **Maximally simple & clean:** Keep every test minimal, direct, self-contained, and immediately readable for the exact invariant it verifies. No sprawling mocks or duplicate scaffolding.
3. **Maximally performant (wall-clock time):** Every test added to the repository must be hillclimbed to be as fast as it can possibly be, measured in wall-clock time. Keep startup, shapes, and engine profiles as tight as possible while still exercising real regressions.
4. **Branch discipline:** **Never add tests to `main`.** Tests belong on development branches (`speed-hacks`) and will move to a `staging` branch once one is established.

---

## `tests/cpu/` — Offline CPU Regression Suite

All tests under `tests/cpu/` are **strictly offline** (never access the Internet, download models/assets, or make network calls) and **CPU-only** (std-lib `unittest` + `torch`, `numpy`, `onnx` — no GPU, no CUDA, no TensorRT, no `pytest`). Run this suite after every code change.

For fastest wall-clock startup in a dedicated test/CI environment, install a **CPU-only PyTorch wheel** so CUDA shared libraries are never loaded:

```bash
pip install --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple torch numpy onnx
```

Every CPU test module imports `tests.cpu._stubs` **before** `torch`, which uses stdlib `importlib.util.LazyLoader` to defer PyTorch's unused tail registration modules (`_meta_registrations`, `distributed._meta_registrations`, `_native`) automatically.

```bash
python3 -m unittest discover -s tests/cpu -v
```

Single module or wall-clock timing:

```bash
python3 -m unittest tests.cpu.test_core -v
python3 -c '
import time, unittest
t0 = time.perf_counter()
res = unittest.TextTestRunner(verbosity=1).run(unittest.defaultTestLoader.discover("tests/cpu"))
print(f"Total wall-clock: {(time.perf_counter() - t0)*1000:.1f} ms")
raise SystemExit(0 if res.wasSuccessful() else 1)
'
```

---

## `tests/gpu/` — Targeted Real-GPU Regression Suite

Tests under `tests/gpu/` run on real CUDA GPUs (`sm >= 75`) with TensorRT 11+ and a host WebUI checkout (Forge Neo or reForge).

### GPU-Specific Rules

1. **Internet & real checkpoints allowed:** Each GPU test downloads the real checkpoint(s) it tests via `huggingface_hub` (`HF_HUB_ENABLE_HF_TRANSFER=1`) into `TRT_GPU_TEST_CACHE` (default `~/.cache/trt-gpu-tests`), reusing matching files already present under the host WebUI's `models/` directory before downloading.
2. **Safe in-place execution & fingerprinted cache:** `tests/gpu/_harness.py` redirects `modules.paths_internal.models_path` into an isolated cache under `TRT_GPU_TEST_CACHE` (never touching a user's `models/Unet-trt/` engines or settings). Compiled test plans are keyed by a SHA-1 fingerprint of the build/export/graph/quant/model source files (`_BUILD_SRC_FILES`) plus `(gpu_tag, trt_tag)`, so editing any build-affecting file automatically triggers a fresh build (sharing a persistent test timing cache), while runtime-only edits reuse the isolated test plans in seconds. Set `TRT_GPU_TEST_REBUILD=1` to force a fresh build unconditionally.
3. **Highly targeted execution ONLY:**
   - **Only run tests covering what was modified** — target the narrowest module, class, or method (e.g. `tests.gpu.test_vae.TestWanVaeGPU`).
   - **Only run when a GPU is already available:** either a Colab GPU runtime is **already allocated** for active work, or a user is experiencing an issue on their own GPU system (test in-place). **Never allocate a Colab runtime solely to run tests.**
   - **Never run the entire GPU suite** (`discover -s tests/gpu`) without a very good reason.

### Targeting Map

Run from the extension root (set `TRT_HOST_DIR=/path/to/webui` if the extension is not inside `<webui>/extensions/` or `/content/{forge-neo,reForge}`):

| Modified subsystem | Exact command to run |
|---|---|
| `engine/gpu.py`, `engine/staging.py`, `engine/runner.py`, `preload.py` | `python3 -m unittest tests.gpu.test_engine_mem -v` (0 downloads) |
| Standard VAE (`vae/{records,build,run,strips}.py`) | `python3 -m unittest tests.gpu.test_vae.TestSdxlVaeGPU -v` |
| Wan/Qwen2D VAE (`vae/wan.py`, `vae/run.py`) | `python3 -m unittest tests.gpu.test_vae.TestWanVaeGPU -v` |
| Flux2 VAE (`vae/{records,build,run}.py`) | `python3 -m unittest tests.gpu.test_vae.TestFlux2VaeGPU -v` |
| UNet build/refit/LoRA/ControlNet/DeepCache (`build/`, `engine/`, `speed/{unet,fresh}.py`, `runtime/feeds.py`) | `python3 -m unittest tests.gpu.test_unet.TestSdxlUnetGPU -v` |
| UNet FP8 quantization (`build/quant.py`, `sm >= 89`) | `python3 -m unittest tests.gpu.test_unet.TestSdxlUnetFp8GPU -v` |
| Anima DiT / BF16 DMA / Edit Mode / `speed/dit.py` | `python3 -m unittest tests.gpu.test_dit.TestAnimaDitGPU -v` |
| Anima DiT FP8 quantization (`sm >= 89`) | `python3 -m unittest tests.gpu.test_dit.TestAnimaDitFp8GPU -v` |
| MOSS-Image DiT / `ref_kv` Edit Mode / SLG / INT8-ConvRot staging | `python3 -m unittest tests.gpu.test_dit.TestMossDitGPU -v` |

---

## Using a User's Google Account for Colab Compute Units

When active GPU work is requested and no local GPU is available, agents on headless Linux VMs can use the user's Google Colab compute units via [`google-colab-cli`](https://github.com/googlecolab/google-colab-cli):

1. **Install with a headless keyring backend** (`keyrings.alt` avoids D-Bus/SecretService failures on headless VMs so the OAuth token persists across commands):
   ```bash
   uv tool install --with keyrings.alt git+https://github.com/googlecolab/google-colab-cli
   ```
2. **One-time browser consent using the user's Google account:** Start `colab sessions` in a persistent stdin-capable process (e.g. a background task with `send_input` or a `tmux` pane). `colab-cli`'s remote OAuth2 flow prints a Google authorization URL (redirecting to `https://sdk.cloud.google.com/applicationdefaultauthcode.html`) and waits at `Enter the authorization code:`. Give that URL to the user so they sign in with their Google account in their browser, then feed their pasted authorization code back into the **same** waiting process (PKCE binds the verifier to that flow).
3. **Reuse & cleanup:** Once cached in the keyring, `colab usage`, `colab sessions`, `colab new -s <name> --gpu L4`, `colab upload`, `colab exec -s <name> --timeout 600 -f script.py`, and `colab stop --all` run non-interactively and auto-refresh (pass `--timeout` on `colab exec` whenever builds/installs may be silent for >30s). Never read or print stored token/keyring files. Always check `colab sessions` / `colab usage` before creating a runtime, never spin up a VM solely for tests, and **always run `colab stop --all` and confirm `Active assignments: 0` in `colab usage`** as soon as GPU work finishes.
