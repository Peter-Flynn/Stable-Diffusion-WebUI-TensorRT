<!--
AI agents: never edit this file without explicit permission from the repo. owner.
This includes small additions or updates when the code changes.
-->

[deepcache]: https://github.com/horseee/DeepCache
[forge-neo]: https://github.com/Haoming02/sd-webui-forge-classic/tree/neo
[nvidia]: https://github.com/NVIDIA/Stable-Diffusion-WebUI-TensorRT
[reforge]: https://github.com/Panchovix/stable-diffusion-webui-reForge
[tensorrt]: https://developer.nvidia.com/tensorrt

<h1 align="center">
	<a href="https://developer.nvidia.com/tensorrt">TensorRT</a> for
	<a href="https://github.com/Panchovix/stable-diffusion-webui-reForge">reForge</a> &amp;
	<a href="https://github.com/Haoming02/sd-webui-forge-classic/tree/neo">Forge&nbsp;Neo</a>
</h1>

A fork of [NVIDIA's TensorRT extension][nvidia], rewritten for [reForge][] and [Forge&nbsp;Neo][forge-neo]
– runs SD&nbsp;1.x, SD&nbsp;2.x, SDXL (Pony, Illustrious, NoobAI, Mugen, etc.), and modern DiT
architectures (Flux.1, Flux.2, Chroma, Lumina2 / Z-Image, Anima, MOSS-Image, Qwen-Image,
Krea&nbsp;2, and PiD) on [TensorRT][], without building an engine per checkpoint, or converting each
LoRA.

## Installation
> Requires an RTX&nbsp;20-series (Turing) GPU or newer.

1. In [reForge][] or [Forge&nbsp;Neo][forge-neo], open **Extensions → Install from URL**, and paste
   this repo.'s URL.
2. Restart the WebUI. TensorRT 11 (or later) is installed on launch.<br />
   Set `TRT_EXTENSION_SKIP_INSTALL=1` to skip this.
3. Load a checkpoint, open the **TensorRT** tab, and click **Build engines**. The first build takes
   a few minutes.
4. Generate. You can now use any checkpoint of the same architecture with these engines.

Engines are used while **Settings → Stable Diffusion → SD Unet** is set to `Automatic` (the
default). Set it to `Speed Hacks` to enable [Speed Hacks](#speed-hacks), or `None` to return to
PyTorch. It's also available as an axis in the X/Y/Z plot script.

> **Note**<br />
> Engines are tied to the GPU and TensorRT version they were built on. If either changes, just
> rebuild – your profiles stay saved in the tab.

## Differences from Upstream
<p align="center">
	<picture>
		<source media="(prefers-color-scheme: dark)" srcset="docs/engines-dark.svg">
		<img alt="NVIDIA's extension builds a UNet engine for each checkpoint, converts each LoRA, and runs ControlNet and the VAE on PyTorch. This fork builds shared model and VAE engines once per architecture, and loads the weights of whatever checkpoint, LoRAs, ControlNet, and VAE are in use." src="docs/engines-light.svg" width="880">
	</picture>
</p>

|                  | NVIDIA's extension             | This fork                                                                  |
| ---------------- | ------------------------------ | -------------------------------------------------------------------------- |
| WebUI            | Automatic1111                  | [reForge][] &amp; [Forge&nbsp;Neo][forge-neo]                              |
| Models           | SD&nbsp;1.x, SD&nbsp;2.x, SDXL | SD&nbsp;1.x, SD&nbsp;2.x, SDXL, and DiTs (Flux, Anima, MOSS, Z-Image, …)   |
| Engines          | One per checkpoint, GBs each   | One per profile of an architecture                                         |
| New checkpoint   | Build a new engine             | Nothing to do                                                              |
| LoRAs            | Convert each one first         | Work as usual (including scheduled LoRAs)                                  |
| Quantized models | Not supported                  | FP8, MXFP8, NVFP4, INT8, INT4, and GGUF                                    |
| ControlNet       | Not supported                  | Supported on UNets (ControlNet &amp; T2I-Adapter)                          |
| Hires. fix       | Build an engine for both sizes | Covered by the default profiles                                            |
| VAE              | PyTorch                        | TensorRT (standard, Flux, and Wan / Qwen VAEs)                             |

Anything unsupported by the engines (Control-LoRA, DiT ControlNet, model patches like FreeU, or
sizes outside every profile) is run on PyTorch instead, with a notice.

## Functionality
- Builds engines per architecture, rather than per checkpoint. Engines hold no weights – those of
  the loaded checkpoint (including fine-tunes, merges, v-prediction, and quantized FP8 / MXFP8 /
  NVFP4 / INT8 / GGUF checkpoints), and LoRAs are loaded into them.
- Lets you choose **Engine precision** (under **Advanced**, and in the X/Y/Z plot script): `Auto`
  matches native quantized checkpoints without re-quantizing, or picks the highest-quality precision
  your GPU and VRAM can fit (`FP16` / `BF16`, `FP8` on RTX&nbsp;40-series+, `MXFP8` / `NVFP4` on
  RTX&nbsp;50-series, `INT8`, `INT4`). Optionally keeps engines for multiple precisions on disk so
  you can switch without rebuilding.
- Offers two engine modes, chosen on first build:
  - *Per-profile engines* (default) – one engine per resolution profile, loaded as needed.
  - *Merged engine* – every profile in one engine, which never needs swapping. Requires 24&nbsp;GB
    of VRAM, and 64&nbsp;GB of RAM.

  The mode can only be changed while no engines exist.
- Runs ControlNet and T2I-Adapter directly in UNet engines, Edit Mode reference images on supported
  DiTs (Anima, MOSS-Image, Flux, Flux.2, Qwen-Image&nbsp;/&nbsp;2.1, Krea&nbsp;2), and Skip Layer
  Guidance on MOSS-Image.
- Builds engines for the VAE's encoder and decoder alongside the model (covering standard SD / SDXL,
  Flux / Flux.2, and single-frame Wan / Qwen VAEs). Large decodes and encodes (ex. Hires. fix) are
  split into strips to save VRAM, with identical results.
- Checks that a generation fits in VRAM before loading anything, and falls back to PyTorch if it
  doesn't.
- Keeps swapped-out engines in RAM (with their weights) when there's room to spare, making them
  quick to bring back, with memory usage and unload controls in the **TensorRT** tab.

### Speed Hacks
Accelerates denoising without changing your step count, controlled by a **quality** setting from
`0.0` to `1.2` (`0.8` by default):

- **Standard &amp; fast (`0.0`–`1.0`):**
  - On **UNets** (SD&nbsp;1.x, SD&nbsp;2.x, SDXL, Mugen), uses [DeepCache][] – a small shallow engine
    of the outermost blocks handles roughly half of the interior steps using cached deep features,
    while keeping ancestral/SDE noise exact.
  - On **DiTs** (Flux.1, Flux.2, Chroma, Lumina2 / Z-Image, Anima, MOSS-Image, Qwen-Image,
    Krea&nbsp;2), uses a Split-Depth shallow engine that reuses deep core-block residuals while
    recomputing early and late blocks (plus trajectory and CFG shortcuts at lower quality). At
    `1.0`, DiTs switch to bidirectional CFG smoothing with no shallow engine.
  - Below `1.0`, spectral detail restoration compensates for high-frequency smoothing. Typical
    speedups are roughly 1.4–2.4x at default to low quality, while `1.0` targets visual parity with
    `Automatic`.
- **Beyond-baseline quality (`1.0`–`1.2`):** reinvests CFG-smoothing savings to push fine detail
  beyond `Automatic` while still running faster – adding midpoint stages on deterministic DiTs
  (~1.12–1.21x), exact hybrid sub-step/midpoint stages on ancestral DiTs (~1.03–1.05x), and dense
  high-frequency shallow self-guidance on 1st-order UNets (~1.20x). 2nd-order multistep UNets
  (`DPM++ 2M` / `SDE`) and `CFG = 1` DiTs pass through untouched.

Short schedules (under 8–12 steps, depending on architecture and mode) are unaffected. By default,
the first 15% and last 5% of steps run in full to preserve composition and fine detail (adjustable
down to 0%). All three controls are in **Settings → Stable Diffusion → TensorRT**, and available in
the X/Y/Z plot script.

<br>

<p align="center">
  <img src="docs/claude.svg" width="72" alt="Claude, drawn as an orange flower with a smiling face">
  &nbsp;&nbsp;
  <img src="docs/gemini.svg" width="72" alt="Gemini, drawn as a blue-violet sparkle star with a smiling face">
  <br>
  <sub>vibecoded with love by Claude &amp; Gemini</sub>
</p>
