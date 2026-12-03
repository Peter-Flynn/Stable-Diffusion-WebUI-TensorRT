import contextlib
import gc
import glob
import hashlib
import json
import os
import time

import torch

from . import common, compat, store, strips, wan_vae
from .common import logger
from .vae import (
    ENCODE_POST, ENCODE_PRE, ENCODE_STRIP, ENCODER, EXPONENT, POST, PRE, RETRY_SHARES, Record, config, digest, dtype_name,
    encoder_config, excess, folder, is_decoder_weight, is_encoder_weight, loaded_vae, parts_missing, path_prefix,
    records_matching, remove_record, scaled, shapes_for, unsupported, vae_scale, vram_budget, wan_has_strips, wanted, weight_bytes, why_smaller,
)


class _Pre(torch.nn.Module):
    def __init__(self, fsm):
        super().__init__()
        self.post_quant_conv = getattr(fsm, "post_quant_conv", None)
        self.decoder = fsm.decoder

    def forward(self, latent):
        z = self.post_quant_conv(latent) if self.post_quant_conv is not None else latent
        d = self.decoder
        x = d.mid.block_1(d.conv_in(z), None)
        attn = d.mid.attn_1
        h = attn.norm(x)
        return x, attn.q(h), attn.k(h), attn.v(h)


class _Post(torch.nn.Module):
    def __init__(self, fsm):
        super().__init__()
        self.decoder = fsm.decoder

    def forward(self, x, attention):
        d = self.decoder
        h = d.mid.block_2(x + d.mid.attn_1.proj_out(attention), None)
        for i_level in reversed(range(d.num_resolutions)):
            for i_block in range(d.num_res_blocks + 1):
                h = d.up[i_level].block[i_block](h, None)
            if i_level != 0:
                h = d.up[i_level].upsample(h)
        h = d.norm_out(h)
        return d.conv_out(h * torch.sigmoid(h))


class _EncodePre(torch.nn.Module):
    def __init__(self, fsm):
        super().__init__()
        self.encoder = fsm.encoder

    def forward(self, image):
        e = self.encoder
        h = e.conv_in(image)
        for i_level in range(e.num_resolutions):
            for i_block in range(e.num_res_blocks):
                h = e.down[i_level].block[i_block](h, None)
            if i_level != e.num_resolutions - 1:
                h = e.down[i_level].downsample(h)
        x = e.mid.block_1(h, None)
        attn = e.mid.attn_1
        h = attn.norm(x)
        return x, attn.q(h), attn.k(h), attn.v(h)


class _EncodePost(torch.nn.Module):
    def __init__(self, fsm):
        super().__init__()
        self.encoder = fsm.encoder
        self.quant_conv = getattr(fsm, "quant_conv", None)

    def forward(self, x, attention):
        e = self.encoder
        h = e.mid.block_2(x + e.mid.attn_1.proj_out(attention), None)
        h = e.norm_out(h)
        h = e.conv_out(h * torch.sigmoid(h))
        return self.quant_conv(h) if self.quant_conv is not None else h


_AXES = {0: "batch", 2: "height", 3: "width"}
_LARGER = {0: "batch", 2: "image_height", 3: "image_width"}


def _fresh_vae(cfg: dict, device, dtype, encoding: bool = False):
    try:
        return compat.fresh_vae(cfg, device, dtype, encoding=encoding, shared=True)
    except TypeError:
        return compat.fresh_vae(cfg, device, dtype, encoding=encoding)


@common.inference_mode
def export_onnx(
    vae,
    work: str,
    dtype,
    device,
    seen: set = None,
    fp32_gn: bool = False,
    scale_exponent: int = 0,
    encoding: bool = False,
    *,
    module=None,
    only=None,
) -> dict:
    from . import export

    is_wan = wan_vae.is_wan_vae(vae)
    if encoding:
        cfg = encoder_config(vae, ignore_circular=True)
        pre_cls, post_cls = (wan_vae.Wan2DEncodePre, wan_vae.Wan2DEncodePost) if is_wan else (_EncodePre, _EncodePost)
        halves = {
            ENCODE_PRE: (pre_cls, ["image"], ["x", "q", "k", "v"], {"image": _LARGER, **{n: _AXES for n in ("x", "q", "k", "v")}}),
            ENCODE_POST: (post_cls, ["x", "attention"], ["moments"], {n: _AXES for n in ("x", "attention", "moments")}),
        }
        side = max(64, vae_scale(cfg) * 4)
        first = torch.randn(1, cfg["in_channels"], side, side, dtype=dtype, device=device)
        pred = is_encoder_weight
    else:
        cfg = config(vae, ignore_circular=True)
        pre_cls, post_cls = (wan_vae.Wan2DPre, wan_vae.Wan2DPost) if is_wan else (_Pre, _Post)
        halves = {
            PRE: (pre_cls, ["latent"], ["x", "q", "k", "v"], {n: _AXES for n in ("latent", "x", "q", "k", "v")}),
            POST: (post_cls, ["x", "attention"], ["image"], {"x": _AXES, "attention": _AXES, "image": _LARGER}),
        }
        first = torch.randn(1, cfg["latent_channels"], 16, 16, dtype=dtype, device=device)
        pred = is_decoder_weight
    want_parts = [p for p in halves if only is None or p in only]
    if not want_parts:
        return {}
    if is_wan:
        if module is None:
            module = wan_vae.fresh_module(cfg, device, dtype, encoding=encoding, scale_exponent=scale_exponent)
        loaded = wan_vae.canonical_shapes(vae.first_stage_model, encoding=encoding)
    else:
        if module is None:
            module = _fresh_vae(cfg, device, dtype, encoding=encoding)
        loaded = {k: list(v.shape) for k, v in vae.first_stage_model.state_dict(keep_vars=True).items() if pred(k)}
    export._randomize(module, device)
    (one, two), parts = list(halves), {part: spec[0](module) for part, spec in halves.items()}
    args = {one: (first,)}
    if two in want_parts:
        x = parts[one](first)[0]
        args[two] = (x, torch.randn_like(x))
    exported = {k: list(v.shape) for k, v in module.state_dict(keep_vars=True).items()}
    result = {}
    orig_gn, orig_silu = torch.nn.functional.group_norm, torch.nn.functional.silu
    ldm_m = orig_nl = None
    if not is_wan and scale_exponent > 0:
        scale = 2.0 ** -scale_exponent
        scale2 = scale * scale
        torch.nn.functional.group_norm = lambda inp, ng, w=None, b=None, eps=1e-5: export._fp32_group_norm(inp, ng, w, b, eps * scale2)
        torch.nn.functional.silu = lambda inp, inplace=False: orig_silu(inp, inplace=False) * scale
        _ldm_m = compat.vae_nonlinearity_module()
        if _ldm_m is not None:
            ldm_m, orig_nl = _ldm_m, _ldm_m.nonlinearity
            _ldm_m.nonlinearity = lambda inp: orig_silu(inp, inplace=False) * scale
    elif not is_wan and fp32_gn:
        torch.nn.functional.group_norm = export._fp32_group_norm
    try:
        with export.fast_weightless_export(), export.quiet_warnings(seen):
            for part in want_parts:
                _, inputs, outputs, axes = halves[part]
                path = os.path.join(work, f"vae_{part}.onnx")
                onnx_model = export._export_onnx_mem(parts[part], args[part], input_names=inputs, output_names=outputs, dynamic_axes=axes, **export.ONNX_KWARGS)
                result[part] = export._weightless_graph(path, inputs, (exported, loaded), model=onnx_model)
    finally:
        torch.nn.functional.group_norm, torch.nn.functional.silu = orig_gn, orig_silu
        if ldm_m is not None:
            ldm_m.nonlinearity = orig_nl
    return result


def export_encoder_onnx(vae, work: str, dtype, device, seen: set = None, fp32_gn: bool = False, scale_exponent: int = 0, *, module=None, only=None) -> dict:
    return export_onnx(vae, work, dtype, device, seen, fp32_gn, scale_exponent, encoding=True, module=module, only=only)


@common.inference_mode
def export_strips(vae, work: str, dtype, device, names, encoding: bool = False, seen: set = None, *, module=None) -> dict:
    from . import export

    cfg = encoder_config(vae, ignore_circular=True) if encoding else config(vae, ignore_circular=True)
    owned = module is None
    if owned:
        module = _fresh_vae(cfg, device, dtype, encoding=encoding)
    prefix, key = (ENCODE_STRIP, ENCODE_STRIP) if encoding else ("strip-", "")
    export._randomize(module, device)
    found = [s for each in strips.every_way(module, cfg["padding"], encoding=encoding) for s in each]
    loaded = vae.first_stage_model.state_dict(keep_vars=True)
    result = {}
    with export.fast_weightless_export(), export.quiet_warnings(seen):
        for name in names:
            stage = next(s for s in found if s.kind.name == name)
            kind, part = stage.kind, strips.StageModule(stage, module)
            path = os.path.join(work, f"{prefix}{name}.onnx")
            onnx_model = export._export_onnx_mem(
                part, strips.example_inputs(kind, dtype, device), input_names=list(kind.inputs()),
                output_names=list(kind.outputs()), dynamic_axes=strips.dynamic_axes(kind), **export.ONNX_KWARGS,
            )
            own = {k: list(v.shape) for k, v in part.state_dict(keep_vars=True).items()}
            theirs = {k: list(loaded[stage.weights[k]].shape) for k in own}
            result[key + name] = export._weightless_graph(path, kind.inputs(), (own, theirs), quiet=True, model=onnx_model)
    del found
    if owned:
        del module
    return result


def build(arch, profiles: list, work: str, optimization_level=None, progress=None, vae=None, *, force: bool = False):
    from . import export

    if getattr(arch, "kind", None) == "pid":
        return None, "PixelDiT decodes in pixel space (no VAE engines needed)", 0
    vae = vae if vae is not None else loaded_vae()
    reason = "no VAE is loaded" if vae is None else unsupported(vae)
    if reason:
        return None, reason, 0
    skipped = 0

    def check_cancel(res=None):
        if export.CANCEL.is_set() or (res is not None and str(res.get("error")) == "cancelled"):
            raise _Cancelled()

    try:
        cfg, dtype, vram, asked, strip_wanted, enc_wanted = wanted(vae, profiles)
        device = common.device()
        enc_kinds = [ENCODE_STRIP + k for k in enc_wanted["strips"]] if enc_wanted else []
        everything = [PRE, POST] + (list(ENCODER) if enc_wanted else []) + enc_kinds + list(strip_wanted)
        old = None if force else next(iter(records_matching(arch.id, vae, dtype, ignore_circular=True)), None)
        is_wan = wan_vae.is_wan_vae(vae)
        shapes, pre_asked, post_asked = {PRE: asked[PRE], POST: asked[POST]}, asked[PRE], asked[POST]
        if old is not None:
            todo = parts_missing(old, asked, strip_wanted, enc_wanted)
            if old.meta.get("strips_error"):
                todo += [k for k in strip_wanted if k not in old.strips and k not in todo]
            if old.meta.get("encoder_error") and enc_wanted and ENCODE_PRE not in todo:
                todo += list(ENCODER) + [k for k in enc_kinds if k not in todo]
            if enc_wanted and (old.encoder or {}).get("strips_error"):
                todo += [k for k in enc_kinds if k[len(ENCODE_STRIP):] not in old.encoder_strips and k not in todo]
            if PRE not in todo:
                shapes[PRE], pre_asked = old.meta["shapes"][PRE], old.meta["asked"][PRE]
            if POST not in todo:
                shapes[POST], post_asked = old.meta["shapes"][POST], old.meta["asked"][POST]
        else:
            todo = list(everything)
        enc_kinds_todo = [k[len(ENCODE_STRIP):] for k in todo if k.startswith(ENCODE_STRIP)]
        kinds_todo = [k for k in todo if k not in (PRE, POST) + ENCODER and not k.startswith(ENCODE_STRIP)]

        def log_capped(encoding: bool, target_cfg: dict, top: list, has_strips: bool):
            s = vae_scale(target_cfg)
            scale = 1 if encoding else s
            wh, ww = max(p.height[2] for p in profiles) // s * (s if encoding else 1), max(p.width[2] for p in profiles) // s * (s if encoding else 1)
            b, _, h, w = top
            if (h, w) != (wh, ww):
                role, what = ("encoder", "encode") if encoding else ("decoder", "decode")
                cause = excess(target_cfg, 1, wh, ww, vram_budget(dtype, vram), dtype, encoding=encoding)[1]
                further = "in strips" if has_strips else "on PyTorch"
                logger.info(
                    f"The VAE {role}'s engines take whole images up to {w * scale}x{h * scale} ({b} at a time) rather than "
                    f"{ww * scale}x{wh * scale}: {why_smaller(cause, dtype, vram, what)}. Larger {what}s run {further}."
                )

        if POST in todo:
            wan_dec_strips = is_wan and wan_has_strips(cfg, asked[POST]["x"], asked[PRE]["latent"], encoding=False) and asked[POST]["x"][2][3] >= asked[PRE]["latent"][2][3]
            log_capped(False, cfg, asked[POST]["x"][2], bool(strip_wanted) or wan_dec_strips)
        if ENCODE_PRE in todo:
            enc_s = vae_scale(enc_wanted["config"])
            wan_enc_strips = is_wan and wan_has_strips(enc_wanted["config"], enc_wanted["shapes"][ENCODE_PRE]["image"], enc_wanted["shapes"][ENCODE_POST]["x"], encoding=True) and enc_wanted["shapes"][ENCODE_PRE]["image"][2][3] >= enc_wanted["shapes"][ENCODE_POST]["x"][2][3] * enc_s
            log_capped(True, enc_wanted["config"], enc_wanted["shapes"][ENCODE_PRE]["image"][2], bool(enc_wanted["strips"]) or wan_enc_strips)
        if old is not None and sorted(todo) != sorted(everything):
            logger.info(f"{len(everything) - len(todo)} of the {len(everything)} VAE engines already cover these sizes; building the rest.")
        check_cancel()
        if progress:
            progress(0.0, "exporting the graphs")
        graphs, seen_warnings = {}, set()
        whole_exp = EXPONENT if scaled(dtype) else 0
        small_fp32_gn = lambda span: (span[0][2:] != span[2][2:]) and (span[2][2] * span[2][3] <= 49 * 49)
        need_dec_whole = PRE in todo or POST in todo
        if need_dec_whole or kinds_todo:
            dec_mod = None if is_wan else _fresh_vae(config(vae, ignore_circular=True), device, dtype, encoding=False)
            if need_dec_whole:
                graphs.update(export_onnx(vae, work, dtype, device, seen_warnings, fp32_gn=small_fp32_gn(asked[PRE]["latent"]), scale_exponent=whole_exp, module=dec_mod, only=todo))
            if kinds_todo:
                graphs.update(export_strips(vae, work, dtype, device, kinds_todo, seen=seen_warnings, module=dec_mod))
            del dec_mod
        need_enc_whole = ENCODE_PRE in todo or ENCODE_POST in todo
        if need_enc_whole or enc_kinds_todo:
            enc_mod = None if is_wan else _fresh_vae(encoder_config(vae, ignore_circular=True), device, dtype, encoding=True)
            if need_enc_whole:
                enc_span = enc_wanted["shapes"][ENCODE_POST]["x"]
                graphs.update(export_onnx(vae, work, dtype, device, seen_warnings, fp32_gn=small_fp32_gn(enc_span), scale_exponent=whole_exp, encoding=True, module=enc_mod, only=todo))
            if enc_kinds_todo:
                graphs.update(export_strips(vae, work, dtype, device, enc_kinds_todo, encoding=True, seen=seen_warnings, module=enc_mod))
            del enc_mod
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()  # return trace VRAM to driver before builder subprocess
        built, done, total = {}, 0, len(todo)
        default_vae_opt = min(int(optimization_level), 1) if optimization_level is not None else 1
        vae_opt = default_vae_opt
        if (vae_opt_env := os.environ.get("TRT_EXTENSION_VAE_OPT", "").strip()):
            with contextlib.suppress(ValueError):
                vae_opt = max(0, min(5, int(vae_opt_env)))
        # Fallback strip plans only run when whole-image VAE overflows VRAM/2^31; opt_level=0 skips GPU tactic
        # benchmarking completely, enabling deterministic 4-way parallel CPU compilation (4-5x faster VAE builds).
        strip_opt = 0
        if (strip_opt_env := os.environ.get("TRT_EXTENSION_VAE_STRIP_OPT", "").strip()):
            with contextlib.suppress(ValueError):
                strip_opt = max(0, min(5, int(strip_opt_env)))

        def _opt_for(part: str):
            # VAE whole engines are pure Conv2d/GroupNorm nets where TRT 11.5 opt_level=1 builds 2.5-5x faster with
            # identical decode/encode latency (0.05ms diff on L4); fallback strips use strip_opt=0.
            if part in (POST, ENCODE_PRE, PRE, ENCODE_POST):
                return vae_opt
            return strip_opt

        def job(part, plan_shapes):
            onnx_name = f"strip-{part}" if part in kinds_todo else part if part.startswith(ENCODE_STRIP) else f"vae_{part}"
            return {
                "onnx": os.path.join(work, f"{onnx_name}.onnx"),
                "plan": os.path.join(work, f"{onnx_name}.plan"),
                "weights": sorted(graphs[part]),
                "profiles": [plan_shapes],
                "timing_cache": store.timing_cache_path(),
                "optimization_level": _opt_for(part),
            }

        def step(what):
            n = done
            return (lambda f, t: progress((n + f) / max(1, total), f"{what}: {t}")) if progress else None

        def build_kinds(kinds: dict, prefix: str, what: str) -> tuple:
            nonlocal done, total, skipped
            metas, names = {}, list(kinds)
            if not names:
                return metas, None
            retry_no_strip = None
            if len(names) > 1:
                check_cancel()
                base_done = done
                batch_jobs = [
                    {**job(prefix + name, kinds[name]), "key": name, "label": f"engine {i + 1} of {len(names)} for {what} in strips"}
                    for i, name in enumerate(names)
                ]
                batch_step = (lambda f, t: progress((base_done + f * len(names)) / max(1, total), t)) if progress else None
                batch_res = export._build_batch(
                    {"timing_cache": store.timing_cache_path(), "optimization_level": strip_opt, "strip": True, "parallel": strip_opt == 0, "jobs": batch_jobs},
                    work,
                    batch_step,
                )
                skipped += batch_res.get("memory_warnings") or 0
                check_cancel(batch_res)
                for item in batch_res.get("results") or ():
                    if item.get("ok") and item.get("key") in kinds:
                        name = item["key"]
                        built[prefix + name] = {"ok": True, "stripped": item.get("stripped", True)}
                        metas[name] = {"shapes": kinds[name], "weights": sorted(graphs[prefix + name]), "stripped": item.get("stripped", True)}
                        done += 1
                if batch_res["ok"] and len(metas) == len(names):
                    return metas, None
                if batch_res.get("retry_without_strip"):
                    retry_no_strip = batch_res.get("failed_key")
                names = [name for name in names if name not in metas]
            for i, name in enumerate(names):
                check_cancel()
                idx, use_strip = len(metas) + 1, name != retry_no_strip
                if not use_strip:
                    logger.info("TensorRT couldn't leave the weights out of the engine, so it's building one with placeholder weights: a larger file, as fast.")
                result = export._build_plan(job(prefix + name, kinds[name]), work, step(f"engine {idx} of {len(kinds)} for {what} in strips"), strip=use_strip)
                skipped += result.get("memory_warnings") or 0
                if not result["ok"]:
                    check_cancel(result)
                    total -= len(names) - i
                    larger = "decodes" if what == "decoding" else "encodes"
                    logger.warning(f"Couldn't build the VAE engines for {what} in strips, so larger {larger} run on PyTorch: {result.get('error')}")
                    return metas, str(result.get("error"))
                built[prefix + name] = result
                metas[name] = {"shapes": kinds[name], "weights": sorted(graphs[prefix + name]), "stripped": result["stripped"]}
                done += 1
            return metas, None

        def build_parts(todo_parts: list, plan_shapes: dict, retry_part: str, retry_fn, what: str):
            nonlocal done, skipped
            remaining, tries = list(todo_parts), 0
            while remaining:
                check_cancel()
                part = remaining[0]
                result = export._build_plan(job(part, plan_shapes[part]), work, step(f"{part} engine"))
                warned = result.get("memory_warnings") or 0
                skipped += warned
                if result["ok"]:
                    built[part] = result
                    remaining.pop(0)
                    done += 1
                    continue
                check_cancel(result)
                err_low = str(result.get("error") or "").lower()
                oom = bool(warned) or any(
                    tok in err_low for tok in ("out of memory", "memory pool", "workspace", "all backend strategies failed")
                )
                smaller = None
                if part == retry_part and oom and dtype is not None and vram:
                    while tries < len(RETRY_SHARES):
                        cand = retry_fn(RETRY_SHARES[tries])
                        tries += 1
                        if cand != plan_shapes:
                            smaller = cand
                            break
                if smaller is None:
                    return plan_shapes, str(result.get("error"))
                plan_shapes = smaller
                b, _, h, w = plan_shapes[POST]["x"][2] if retry_part == POST else plan_shapes[ENCODE_PRE]["image"][2]
                scale = vae_scale(cfg) if retry_part == POST else 1
                logger.info(f"TensorRT found no kernels for the VAE {what} that fit in the VRAM free; trying again up to {w * scale}x{h * scale} ({b} at a time).")
            return plan_shapes, None

        with export.builder_session(store.timing_cache_path()):
            shapes, dec_error = build_parts(
                [p for p in (POST, PRE) if p in todo],  # post first: it may need a retry at a smaller size
                shapes,
                POST,
                lambda share: shapes_for(profiles, cfg, dtype, vram, share) if PRE in todo else {**shapes, POST: shapes_for(profiles, cfg, dtype, vram, share)[POST]},
                "decoder",
            )
            if not dec_error and POST in todo and PRE not in todo:
                pre_s, post_s = shapes[PRE]["latent"], shapes[POST]["x"]
                if max(pre_s[0][3], post_s[0][3]) > min(pre_s[2][3], post_s[2][3]) or max(pre_s[0][2], post_s[0][2]) > min(pre_s[2][2], post_s[2][2]):
                    # Incremental POST retry shrank below kept PRE's lower bound: rebuild PRE with clamped min/opt so they overlap.
                    lo_h, lo_w = min(pre_s[0][2], post_s[2][2]), min(pre_s[0][3], post_s[2][3])
                    hi_h, hi_w = max(pre_s[2][2], post_s[0][2]), max(pre_s[2][3], post_s[0][3])
                    opt_h, opt_w = min(max(pre_s[1][2], lo_h), min(post_s[2][2], hi_h)), min(max(pre_s[1][3], lo_w), min(post_s[2][3], hi_w))
                    shapes = {
                        **shapes,
                        PRE: {"latent": [[pre_s[0][0], pre_s[0][1], lo_h, lo_w], [pre_s[1][0], pre_s[1][1], opt_h, opt_w], [pre_s[2][0], pre_s[2][1], hi_h, hi_w]]},
                    }
                    if PRE not in graphs:
                        graphs.update(export_onnx(vae, work, dtype, device, seen_warnings, fp32_gn=small_fp32_gn(shapes[PRE]["latent"]), scale_exponent=whole_exp, only={PRE}))
                    total += 1
                    shapes, dec_error = build_parts([PRE], shapes, "", lambda _: shapes, "decoder")
            if dec_error:
                logger.warning(f"Couldn't build the VAE engines, so the VAE runs on PyTorch: {dec_error}")
                return None, dec_error, skipped
            enc_meta = old.encoder if old is not None and enc_wanted and ENCODE_PRE not in todo else None
            enc_error = None
            if ENCODE_PRE in todo:
                enc_shapes, enc_error = build_parts(
                    list(ENCODER),
                    enc_wanted["shapes"],
                    ENCODE_PRE,
                    lambda share: shapes_for(profiles, enc_wanted["config"], dtype, vram, share, encoding=True),
                    "encoder",
                )
                if enc_error:
                    done = len([p for p in todo if p in (PRE, POST) + ENCODER])
                    total -= len(enc_kinds_todo)
                    logger.warning(f"Couldn't build the VAE encoder's engines, so it encodes on PyTorch: {enc_error}")
                else:
                    enc_meta = {
                        "digest": enc_wanted["digest"],
                        "config": enc_wanted["config"],
                        "shapes": enc_shapes,
                        "asked": enc_wanted["shapes"],
                        "weights": {part: sorted(graphs[part]) for part in ENCODER},
                        "weight_bytes": weight_bytes(vae, sorted(set(graphs[ENCODE_PRE]) | set(graphs[ENCODE_POST])), dtype, encoding=True),
                        "stripped": {part: built[part]["stripped"] for part in ENCODER},
                        "strips": dict(old.encoder_strips) if old is not None and (old.encoder or {}).get("digest") == enc_wanted["digest"] else {},
                    }
            if enc_meta is not None:
                kinds = enc_wanted["strips"]
                enc_meta = dict(enc_meta, strips={k: v for k, v in (enc_meta.get("strips") or {}).items() if k in kinds and k not in enc_kinds_todo})
                if enc_kinds_todo:
                    enc_meta.pop("strips_error", None)
                    enc_meta.pop("strips_asked", None)
                    got, error = build_kinds({k: kinds[k] for k in enc_kinds_todo}, ENCODE_STRIP, "encoding")
                    if error:
                        enc_meta.update(strips={}, strips_error=error, strips_asked=kinds)
                    else:
                        enc_meta["strips"].update(got)
            strip_meta = {k: v for k, v in old.strips.items() if k in strip_wanted and k not in todo} if old is not None else {}
            built_kinds, strips_error = build_kinds({name: strip_wanted[name] for name in kinds_todo}, "", "decoding")
            strip_meta.update(built_kinds)
            if strips_error:
                strip_meta = {}  # decoding in strips needs every kind
        dt_name = dtype_name(dtype)
        dec_digest = digest(vae, ignore_circular=True)
        identity = [dec_digest, dt_name, dt_name, whole_exp, shapes, sorted((k, v["shapes"]) for k, v in strip_meta.items())]
        if enc_meta is not None:
            identity.append([enc_meta["digest"], enc_meta["shapes"], sorted((k, v["shapes"]) for k, v in (enc_meta.get("strips") or {}).items())])
        key = hashlib.sha1(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:10]
        weights = {part: sorted(graphs[part]) if part in built else old.meta["weights"][part] for part in (PRE, POST)}
        meta = {
            "key": key,
            "arch_id": arch.id,
            "digest": dec_digest,
            "dtype": dt_name,
            "strips_dtype": dt_name,
            "config": cfg,
            "shapes": shapes,
            "asked": {PRE: pre_asked, POST: post_asked},
            "weights": weights,
            "weight_bytes": weight_bytes(vae, weights[PRE] + weights[POST], dtype, encoding=False),
            "stripped": {part: built[part]["stripped"] if part in built else old.meta["stripped"][part] for part in (PRE, POST)},
            "strips": strip_meta,
            "encoder": enc_meta,
            "trt": common.trt_version(),
            "gpu": common.gpu_tag(),
            "gpu_name": torch.cuda.get_device_name(common.device()),
            "created": time.strftime("%Y-%m-%d %H:%M"),
        }
        if whole_exp:
            meta["whole_exponent"] = whole_exp
        if strips_error:
            meta["strips_error"], meta["strips_asked"] = strips_error, strip_wanted
        if enc_error:
            meta["encoder_error"], meta["encoder_asked"] = enc_error, {"digest": enc_wanted["digest"], "shapes": enc_wanted["shapes"]}
        os.makedirs(folder(arch.id), exist_ok=True)
        base = f"{path_prefix(arch.id)}-{key}"
        new = Record(base, meta)
        enc_strips = (enc_meta or {}).get("strips") or {}
        moves = (
            [(p, f"vae_{p}.plan", new.plan(p), old.plan(p) if old else None) for p in (PRE, POST) + (ENCODER if enc_meta is not None else ())]
            + [(n, f"strip-{n}.plan", new.strip_plan(n), old.strip_plan(n) if old else None) for n in strip_meta]
            + [(ENCODE_STRIP + n, f"{ENCODE_STRIP}{n}.plan", new.encoder_strip_plan(n), old.encoder_strip_plan(n) if old else None) for n in enc_strips]
        )
        for built_key, work_name, dst, prev in moves:
            src = os.path.join(work, work_name) if built_key in built else prev
            if src != dst:
                os.replace(src, dst)
        for path in glob.glob(glob.escape(path_prefix(arch.id)) + "-*.json"):
            if path[: -len(".json")] != base:
                remove_record(path[: -len(".json")])
        for tag, keep_names in ((".strip-", strip_meta), (f".{ENCODE_STRIP}", enc_strips)):
            for path in glob.glob(glob.escape(base) + f"{tag}*.plan"):
                if path[len(base) + len(tag) : -len(".plan")] not in keep_names:
                    os.remove(path)
        if enc_meta is None:
            for part in ENCODER:
                with contextlib.suppress(FileNotFoundError):
                    os.remove(new.plan(part))
        common.write_json(base + ".json", meta, indent=1)
        return new, None, skipped
    except _Cancelled:
        return None, "cancelled", skipped
    except Exception as e:
        logger.error(f"Couldn't build the VAE engines, so the VAE runs on PyTorch: {e}", exc_info=True)
        return None, str(e), skipped


class _Cancelled(Exception):
    pass
