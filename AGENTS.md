<!--
AI agents: never edit this file without explicit permission from the repo owner.
This includes small additions or updates when the code changes.
-->
# AGENTS.md

`README.md` and `tests/AGENTS.md` carry the same rule as the comment above: never edit `AGENTS.md`, `tests/AGENTS.md`, or `README.md` without the repo owner's explicit permission, even for small updates following a code change. Read `tests/AGENTS.md` before touching anything in `tests/` (never add tests without explicit owner permission, and never put tests on `main`).

## Orientation

A TensorRT 11 extension for **reForge** (`ldm_patched`) and **Forge Neo** (`backend.*`). It runs UNet and DiT denoisers, plus VAE decoders and encoders (standard, Flux2, Wan 2D/2.2), on weightless engines refitted from whatever checkpoint, LoRAs, and VAE are loaded — so one engine set serves every checkpoint of an architecture.

- **Entry & UI:** `preload.py` (imports `tensorrt` before any other extension can load a different `libnvinfer`), `install.py` (TensorRT 11+ and `onnx`), `scripts/tensorrt_extension.py` (installs hooks, registers tab/settings/API), `javascript/tensorrt.js`, `style.css`, and `trt_unet/ui/` (`tab.py` Gradio tab/settings/XYZ axes, `api.py` Gradio-free build runner, quant warnings, snapshots & `/trt/*` FastAPI routes).
- **Shared core (`trt_unet/` root):** `common.py` (shared helpers, `logger`, `notify`), `compat.py` (reForge / Forge Neo host compatibility layer), `arch.py` (UNet/DiT detection), `profiles.py` (shape profiles & Edit Mode bounds), `store.py` (disk records under `models/Unet-trt/`).
- **Building & quantization (`trt_unet/build/`):** `export.py` (placeholder-weight ONNX export; spawns `builder.py` in a subprocess), `builder.py` (TRT compilation — **must not import `torch`**), `graph.py` (ONNX folding & horizontal linear fusion), `quant.py` (FP16/BF16/FP8/MXFP8/NVFP4/INT8/INT4 QDQ, refit quantization, calibration proxy).
- **DiT architectures (`trt_unet/dit/`):** `specs.py` (per-family specs, Edit Mode dims, SLG skip specs), `models.py` (traceable forwards for Anima, MOSS-Image, Flux/Flux2, Chroma, Krea2, Lumina2/Z-Image, Qwen/Qwen21, PiD).
- **Engine execution & memory (`trt_unet/engine/`):** `runner.py` (TRT execution & pipelined/DMA refit), `weights.py` (`EffectiveWeights` LoRA/patch merging), `staging.py` (quantized weight detection, `WeightStager` pinned-DMA staging, dequant, native passthrough), `refits.py` (RAM cache of refitted engines), `gpu.py` (PyTorch-backed TRT allocator & refit pool), `working.py` (activation-memory estimates).
- **Runtime stack (`trt_unet/runtime/` — strict acyclic DAG, never add upward or cyclic imports):** `diagnostics.py` (run telemetry & infotext) -> `guards.py` (patch/SLG/Edit/ControlNet gating) -> `trt_model.py` (model-manager entries, LRU eviction, shared arena) -> `torch_fallback.py` (PyTorch coexistence/pause/resume, CPU weight snapshot/restore, async-offload guard) -> `feeds.py` (`FeedBuilder`, ControlNet zero-slab/injection, MOSS `ref_kv`, DiT padding) -> `sampling.py` (`Pass` orchestration & fallback) -> `hooks.py` (host hooks & public facade).
- **Speed Hacks (`trt_unet/speed/`):** `unet.py` & `fresh.py` (UNet ControlNet/DeepCache + shallow-engine noise removal), `dit_math.py` & `dit.py` (DiT trajectory skipping & CFG shortcuts).
- **VAE (`trt_unet/vae/`):** `records.py` (records, shapes, precision), `wan.py` (Wan 2D/2.2 & Qwen2D decoder/encoder), `build.py`, `run.py` (**never imports `runtime/hooks.py`**), `strips.py` (strip-wise decode/encode).

Many modules open with a header comment explaining their subsystem: read it before the code. All subpackage `__init__.py` files stay empty so leaf imports never trigger upward/cyclic pulls. Both reForge and Forge Neo shift internals between versions; verify hook targets against actual host source, never memory.

## Hard Constraints

- **Zero backwards compatibility for old engines:** `store.ENGINE_VERSION` and `vae.records.ENGINE_VERSION` reject outdated engines outright. Never add migration paths, legacy metadata shims, or old-engine fallbacks.
- **Turing (`sm >= 75`) minimum GPU:** never add pre-Turing (`sm < 75`) fallbacks or workarounds.
- **No `torch` in `trt_unet/build/builder.py`:** the build subprocess must never import PyTorch.
- **Strict runtime DAG:** preserve `diagnostics -> guards -> trt_model -> torch_fallback -> feeds -> sampling -> hooks`, keep `trt_unet/vae/run.py` independent of `trt_unet/runtime/hooks.py`, and keep all `__init__.py` files empty.
- **Logging & user notices:** route logs through `common.logger` (`logging.getLogger("TensorRT")`, which has no handler or level of its own so console output follows host `--loglevel`). Use `common.notify` for user-visible issues and toasts.
- **Tests & scratch work:** tests live under `tests/` on dev/`staging` branches only (never `main`) and obey `tests/AGENTS.md`. Keep throwaway scripts and experiments outside the repo.

## Working Style

- **Inspect before editing:** read the exact symbols, signatures, and call sites before writing code; never guess internal APIs, field names, or host hooks from summaries or memory.
- **Eliminate whole classes of problems:** prefer cleaner abstractions and structural invariants that reduce line count over bolting on special-case checks or workarounds.
- **Measure, don't speculate:** benchmark wall-clock time, VRAM, or numeric parity before and after performance/quality edits. Keep optimizations only when measured gains justify the complexity, and never extrapolate CPU timings onto GPU behavior (or vice versa).
- **Verify and leave clean state:** run `py_compile` on touched files and run the offline CPU test suite (`python3 -m unittest discover -s tests/cpu`) after code changes (only run targeted `tests/gpu/` checks when obeying `tests/AGENTS.md`). Check `git status` and `git diff` before committing, and never leave stray files, subagents, background tasks, or live remote GPU sessions running.
- **Stay strictly in scope:** do not refactor unrelated modules or touch protected docs/tests unless explicitly asked. Keep responses concise, concrete, and grounded in observed output.

## Comments

The default is no comment. Docstrings count as comments.

Keep or add a comment only when it clears a high bar on one of these:
- **Load-bearing non-obvious invariant:** an ordering constraint, a library/host quirk being worked around, a reference dropped so VRAM can be freed, or a contract another module relies on.
- **High-leverage structural legend:** a module header explaining an algorithm or on-disk layout, or a schema for a non-obvious dict/tuple.
- **Magic-number provenance:** where a constant comes from (a measurement, paper, or format limit), not what it is named.

Delete comments that reading the code makes redundant: restating names/values, narrating the next lines, summarizing short functions, section banners, or repeating another comment. **Never write edit-history or "Round N fix" comments** — comments describe the current code's invariants, never past changes.

Write comments first for a zero-context future AI agent, then for humans: state concrete facts and causes (symbol names, host/TensorRT behaviors, measured figures and conditions), put multi-clause explanations on their own lines above the code, and avoid anthropomorphic phrasing ("knows", "wants", "decides", "takes care of"). Update or delete affected comments whenever code changes.
