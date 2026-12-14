# Runs VAE decoder post-attention and encoder pre-attention in horizontal strips when whole-image VRAM doesn't fit.
# Cuts the network at GroupNorms, combining per-strip Chan stats across strips, and plans per-block STORE/RECOMPUTE/FUSED
# plus optional pinned-RAM offload with async side-stream double buffering. In FP16, tensors between GroupNorms are scaled
# by `scale` (power of 2) via `keep` row masks and scaled GroupNorm eps (Stats.affine).
import atexit
import contextlib
import math
from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F

from .. import common

STRIP_BYTES = 128 * 2**20  # max strip bytes for a stage's largest tensor (sizes engine profiles)
CONV, UP, PROJ, OUT, BLOCK, UPCONV, UPBLOCK = "conv", "up", "proj", "out", "block", "upconv", "upblock"
IN, DOWN = "in", "down"
CONVS = {PROJ: 0, CONV: 1, OUT: 1, UP: 1, BLOCK: 2, UPCONV: 2, UPBLOCK: 3, IN: 1, DOWN: 1}  # 3x3 convs in a row = halo rows
UPSAMPLING = (UP, UPCONV, UPBLOCK)
TWO_NORMS = (BLOCK, UPBLOCK)
PADDINGS = ("zeros", "reflect", "replicate", "circular")
CHAINED = ("zeros", "circular")  # paddings that compose across multiple 3x3 convs in one stage
STORE, RECOMPUTE, FUSED = "store", "recompute", "fused"


@dataclass(frozen=True)
class Kind:
    op: str
    cin: int
    cout: int
    res: int = 0
    groups: int = 0
    pad: str = "zeros"

    @property
    def name(self) -> str:
        res = f"r{self.res}" if self.res else ""
        groups = f"g{self.groups}" if self.groups else ""
        pad = "" if self.pad == "zeros" else f"-{self.pad}"
        return f"{self.op}{self.cin}-{self.cout}{res}{groups}{pad}"

    @property
    def shortcut(self) -> bool:
        if self.op == CONV:
            return bool(self.res) and self.res != self.cout
        return self.op in TWO_NORMS and self.cin != self.cout

    @property
    def halo(self) -> int:
        return CONVS[self.op]

    @property
    def step(self) -> int:
        return 2 if self.op in UPSAMPLING else 1

    def inputs(self) -> tuple:
        if self.op in (UP, IN, DOWN):
            return ("x",)
        if self.op == PROJ:
            return ("x", "res")
        names = ("x", "keep", "center", "scale", "shift")
        if self.op in TWO_NORMS:
            names += ("keep2", "center2", "scale2", "shift2")
        return names + (("res",) if self.op == CONV and self.res else ())

    def outputs(self) -> tuple:
        if self.op == UPCONV:
            return ("mean", "m2")
        return ("out",) + (("mean", "m2") if self.groups else ())


@dataclass
class Stage:
    kind: Kind
    weights: dict
    scale: int
    src: int  # held tensor key: producer stage index, or -2/-1 (decoder: mid input / attn; encoder: -1 = image)
    res: int = None
    norms: tuple = ()  # ((GroupNorm module name, producer stage key), ...)
    pad: str = "zeros"
    keep: bool = True  # False: only statistics are kept
    block: int = None

    @property
    def in_scale(self) -> int:
        if self.kind.op == DOWN:
            return self.scale * 2
        return self.scale // 2 if self.kind.op in UPSAMPLING else self.scale

    @property
    def identity(self) -> tuple:
        return (self.kind.name, tuple(sorted(self.weights.items())))


def _blocks(fsm, encoding: bool = False) -> list:
    if encoding:
        e = fsm.encoder
        scale, found = 2 ** (e.num_resolutions - 1), []
        for i in range(e.num_resolutions):
            if len(getattr(e.down[i], "attn", ())):
                raise ValueError("attention in the encoder's downsampling")
            last = len(e.down[i].block) - 1
            down = f"encoder.down.{i}.downsample." if i != e.num_resolutions - 1 else None
            for j, blk in enumerate(e.down[i].block):
                found.append((f"encoder.down.{i}.block.{j}.", blk, scale, down if j == last else None))
            if down is not None:
                scale //= 2
        found.append(("encoder.mid.block_1.", e.mid.block_1, 1, None))
        return found
    d = fsm.decoder
    found, scale, up = [("decoder.mid.block_2.", d.mid.block_2, 1, None)], 1, None
    for i in reversed(range(d.num_resolutions)):
        for j, blk in enumerate(d.up[i].block):
            found.append((f"decoder.up.{i}.block.{j}.", blk, scale, up))
            up = None
        if i != 0:
            up, scale = f"decoder.up.{i}.upsample.", scale * 2
    return found


ATTENTION_NORM = "encoder.mid.attn_1.norm"


def choices(fsm, padding: dict, encoding: bool = False) -> list:
    out = []
    for prefix, blk, _, link in _blocks(fsm, encoding):
        pads = {padding.get(prefix + "conv1", "zeros"), padding.get(prefix + "conv2", "zeros")}
        has_conv_sc = getattr(blk, "use_conv_shortcut", False) and int(blk.in_channels) != int(blk.out_channels)
        chained = len(pads) == 1 and pads <= set(CHAINED) and not has_conv_sc
        ways = [STORE] + ([RECOMPUTE] if chained else [])
        if not encoding and chained and link is not None and padding.get(link + "conv", "zeros") in pads:
            ways.append(FUSED)
        out.append(tuple(ways))
    return out


def stages(fsm, padding: dict, modes: dict = None, encoding: bool = False) -> list:
    modes = modes or {}
    found = []

    def add(op, cin, cout, convs, scale, src, block, res=None, res_channels=0, norms=(), keep=True, padded=None):
        weights = {}
        for local, module in convs.items():
            weights[f"{local}.weight"], weights[f"{local}.bias"] = f"{module}.weight", f"{module}.bias"
        mode = padded or padding.get(convs.get("conv") or convs.get("conv1") or convs["up"], "zeros")
        found.append(Stage(Kind(op, cin, cout, res_channels, 0, mode), weights, scale, src, res, tuple(norms), mode, keep, block))
        return len(found) - 1

    if encoding:
        e = fsm.encoder
        x = add(IN, int(e.conv_in.in_channels), int(e.conv_in.out_channels), {"conv": "encoder.conv_in"}, 2 ** (e.num_resolutions - 1), -1, None)
    else:
        d = fsm.decoder
        c = int(d.mid.attn_1.in_channels)
        x = add(PROJ, c, c, {"conv": "decoder.mid.attn_1.proj_out"}, 1, -1, 0, res=-2, res_channels=c)
    listed = _blocks(fsm, encoding)
    for b, (prefix, blk, scale, link) in enumerate(listed):
        cin, cout = int(blk.in_channels), int(blk.out_channels)
        if getattr(blk, "use_conv_shortcut", False) and cin != cout:
            raise ValueError("a resnet block with a 3x3 shortcut")
        mode = modes.get(b, STORE)
        tail = {"nin": prefix + "nin_shortcut"} if cin != cout else {}
        if not encoding and link is not None and mode == FUSED:
            u = add(UP, cin, cin, {"conv": link + "conv"}, scale, x, b, keep=False)
            h = add(UPCONV, cin, cout, {"up": link + "conv", "conv1": prefix + "conv1"}, scale, x, b, norms=((prefix + "norm1", u),), keep=False)
            convs = {"up": link + "conv", "conv1": prefix + "conv1", "conv2": prefix + "conv2", **tail}
            x = add(UPBLOCK, cin, cout, convs, scale, x, b, norms=((prefix + "norm1", u), (prefix + "norm2", h)))
            continue
        if not encoding and link is not None:
            x = add(UP, cin, cin, {"conv": link + "conv"}, scale, x, b)
        if mode == STORE:
            h = add(CONV, cin, cout, {"conv": prefix + "conv1"}, scale, x, b, norms=((prefix + "norm1", x),))
            x = add(CONV, cout, cout, {"conv": prefix + "conv2", **tail}, scale, h, b, res=x, res_channels=cin, norms=((prefix + "norm2", h),))
        else:
            h = add(CONV, cin, cout, {"conv": prefix + "conv1"}, scale, x, b, norms=((prefix + "norm1", x),), keep=False)
            convs = {"conv1": prefix + "conv1", "conv2": prefix + "conv2", **tail}
            x = add(BLOCK, cin, cout, convs, scale, x, b, norms=((prefix + "norm1", x), (prefix + "norm2", h)))
        if encoding and link is not None:
            x = add(DOWN, cout, cout, {"conv": link + "conv"}, scale // 2, x, b, padded="zeros")
    if not encoding:
        c = int(d.norm_out.num_channels)
        add(OUT, c, int(d.conv_out.out_channels), {"conv": "decoder.conv_out"}, listed[-1][2], x, len(listed), norms=(("decoder.norm_out", x),))
    _groups(found, fsm, ATTENTION_NORM if encoding else None)
    return found


def _groups(found: list, fsm, last: str = None):
    modules = dict(fsm.named_modules())
    for n, stage in enumerate(found):
        if stage.kind.op == OUT:
            continue
        reader = next((name for s in found[n + 1:] for name, key in s.norms if key == n), None)
        if reader is None:
            # Precedes upsampling: assign next GroupNorm's groups so identical layouts share one Kind.
            reader = next((name for s in found[n + 1:] for name, _ in s.norms), last)
        stage.kind = replace(stage.kind, groups=int(modules[reader].num_groups))


def every_way(fsm, padding: dict, encoding: bool = False) -> list:
    ways = choices(fsm, padding, encoding=encoding)
    lists = [stages(fsm, padding, encoding=encoding)]
    if any(RECOMPUTE in w for w in ways):
        lists.append(stages(fsm, padding, {b: RECOMPUTE for b, w in enumerate(ways) if RECOMPUTE in w}, encoding=encoding))
    if not encoding and any(FUSED in w for w in ways):
        lists.append(stages(fsm, padding, {b: w[-1] for b, w in enumerate(ways)}))
    return lists


def kinds(found) -> dict:
    lists = found if found and isinstance(found[0], list) else [found]
    out = {}
    for each in lists:
        for s in each:
            out.setdefault(s.kind.name, (s.kind, set()))[1].add(s.scale)
    return {k: (kind, sorted(scales)) for k, (kind, scales) in out.items()}


def supported(found: list) -> str:
    for s in found:
        if s.pad not in PADDINGS:
            return f"{s.pad} padding"
        if s.kind.groups and s.kind.cout % s.kind.groups:
            return "GroupNorm groups that don't divide the channels"
    return ""


def _conv3(x, conv, pad: str):
    if pad == "zeros":
        return F.conv2d(x, conv.weight, conv.bias, padding=(0, 1))
    if pad == "reflect":
        x = torch.cat([x[..., 1:2], x, x[..., -2:-1]], dim=-1)
    elif pad == "replicate":
        x = torch.cat([x[..., :1], x, x[..., -1:]], dim=-1)
    else:
        x = torch.cat([x[..., -1:], x, x[..., :1]], dim=-1)
    return F.conv2d(x, conv.weight, conv.bias)


def _normed(x, center, scale, shift, keep):  # `keep` zeroes rows outside the image and applies FP16 scale
    return F.silu(((x.float() - center) * scale + shift).to(x.dtype)) * keep


def _stats(out, groups: int):
    # Row-wise mean/m2 along contiguous W then Chan merge over (C//G, H) for high GPU occupancy.
    b, c, h, w = out.shape
    o = out.float().reshape(b, groups, c // groups, h, w)
    row_m = o.mean(dim=-1)
    row_m2 = (o - row_m.unsqueeze(-1)).square().sum(dim=-1)
    mean = row_m.mean(dim=(2, 3))
    m2 = row_m2.sum(dim=(2, 3)) + (row_m - mean.reshape(b, groups, 1, 1)).square().sum(dim=(2, 3)) * w
    return mean, m2


class StageModule(torch.nn.Module):
    def __init__(self, stage: Stage, fsm, *, modules: dict = None):
        super().__init__()
        self.kind = stage.kind
        modules = dict(fsm.named_modules()) if modules is None else modules
        for local in sorted({n.rsplit(".", 1)[0] for n in stage.weights}):
            setattr(self, local, modules[stage.weights[f"{local}.weight"][: -len(".weight")]])

    def forward(self, *args):
        k = self.kind
        feed = dict(zip(k.inputs(), args))
        x = feed["x"]
        if k.op == IN:
            out = _conv3(x, self.conv, k.pad)
        elif k.op == DOWN:
            out = F.conv2d(F.pad(x, (0, 1)), self.conv.weight, self.conv.bias, stride=2)
        elif k.op == PROJ:
            out = feed["res"] + F.conv2d(x, self.conv.weight, self.conv.bias)
        elif k.op in UPSAMPLING or k.op == BLOCK:
            if k.op in UPSAMPLING:
                up = F.interpolate(x, scale_factor=2.0, mode="nearest")
                if k.halo % 2:
                    up = up[:, :, 1:-1]
                if k.op == UP:
                    out = _conv3(up, self.conv, k.pad)
                    return (out,) + (_stats(out, k.groups) if k.groups else ())
                base = _conv3(up, self.up, k.pad)
            else:
                base = x
            h = _conv3(_normed(base, feed["center"], feed["scale"], feed["shift"], feed["keep"]), self.conv1, k.pad)
            if k.op == UPCONV:
                return _stats(h, k.groups)
            out = _conv3(_normed(h, feed["center2"], feed["scale2"], feed["shift2"], feed["keep2"]), self.conv2, k.pad)
            core = base[:, :, 2:-2]
            out = out + (self.nin(core) if k.shortcut else core)
        else:
            out = _conv3(_normed(x, feed["center"], feed["scale"], feed["shift"], feed["keep"]), self.conv, k.pad)
            if "res" in feed:
                out = out + (self.nin(feed["res"]) if k.shortcut else feed["res"])
        return (out,) + (_stats(out, k.groups) if k.groups else ())


def feed_shapes(kind: Kind, rows: int, width: int) -> dict:
    k = kind.halo
    shapes = {}
    for name in kind.inputs():
        if name == "x":
            if kind.op == DOWN:  # twice the rows plus 1 below for stride-2 conv reach
                shapes[name] = (1, kind.cin, 2 * rows + 1, 2 * width)
            elif kind.op in UPSAMPLING:
                shapes[name] = (1, kind.cin, rows // 2 + 2 * ((k + 1) // 2), width // 2)
            else:
                shapes[name] = (1, kind.cin, rows + 2 * k, width)
        elif name == "keep":
            shapes[name] = (1, 1, rows + 2 * (k - 1 if kind.op in (UPCONV, UPBLOCK) else k), 1)
        elif name == "keep2":
            shapes[name] = (1, 1, rows + 2, 1)
        elif name in ("center", "scale", "shift"):
            shapes[name] = (1, kind.cin, 1, 1)
        elif name in ("center2", "scale2", "shift2"):
            shapes[name] = (1, kind.cout, 1, 1)
        else:
            shapes[name] = (1, kind.res or kind.cin, rows, width)
    return shapes


def example_inputs(kind: Kind, dtype, device, rows: int = 4, width: int = 8) -> tuple:
    shapes = feed_shapes(kind, rows, width * 2 if kind.op in UPSAMPLING else width // 2 if kind.op == DOWN else width)
    out = []
    for name in kind.inputs():
        if name.startswith(("center", "scale", "shift")):
            out.append(torch.randn(shapes[name], dtype=torch.float32, device=device))
        elif name.startswith("keep"):
            out.append(torch.ones(shapes[name], dtype=dtype, device=device))
        else:
            out.append(torch.randn(shapes[name], dtype=dtype, device=device))
    return tuple(out)


def dynamic_axes(kind: Kind) -> dict:
    axes = {"x": {2: "rows", 3: "width"}}
    if "out" in kind.outputs():
        axes["out"] = {2: "out_rows", 3: "out_width"}
    for name in ("keep", "keep2"):
        if name in kind.inputs():
            axes[name] = {2: f"{name}_rows"}
    if "res" in kind.inputs():
        axes["res"] = {2: "out_rows", 3: "out_width"}
    return axes


def min_rows(kind: Kind) -> int:  # BLOCK: 2, since output can overwrite input one strip behind (Decode._in_place)
    return 2 if kind.op == BLOCK else kind.step


def max_rows(kind: Kind, width: int, itemsize: int = 4) -> int:
    channels = max(kind.cin, kind.cout, kind.res) * (4 if kind.op == DOWN else 1)  # DOWN's input is 4x its output
    rows = max(1, STRIP_BYTES // itemsize // max(1, channels * width))
    return max(min_rows(kind), rows - rows % kind.step)


def kind_shapes(kind: Kind, scales: list, lo_w: int, opt: tuple, hi: tuple, itemsize: int = 4) -> dict:
    hi_scale, lo_scale = max(scales), min(scales)
    lo_width, hi_width = lo_w * lo_scale, hi[1] * hi_scale
    hi_rows = max(min(hi[0] * s, max_rows(kind, hi[1] * s, itemsize)) for s in scales)
    opt_width = opt[1] * hi_scale
    opt_rows = min(opt[0] * hi_scale, max_rows(kind, opt_width, itemsize))
    lo_rows = min_rows(kind)
    hi_rows, opt_rows = max(hi_rows, lo_rows), max(min(opt_rows, hi_rows), lo_rows)
    hi_rows, opt_rows = hi_rows - hi_rows % kind.step, opt_rows - opt_rows % kind.step
    lo, mid, top = feed_shapes(kind, lo_rows, lo_width), feed_shapes(kind, opt_rows, opt_width), feed_shapes(kind, hi_rows, hi_width)
    return {name: [list(lo[name]), list(mid[name]), list(top[name])] for name in kind.inputs()}


def engine_rows(shapes: dict, kind: Kind, width: int) -> int:
    x_lo, _, x_hi = shapes["x"]
    up, down = kind.op in UPSAMPLING, kind.op == DOWN
    if not x_lo[3] <= (width // 2 if up else width * 2 if down else width) <= x_hi[3]:
        return 0
    k = kind.halo
    if down:
        rows = (x_hi[2] - 1) // 2
    else:
        rows = (x_hi[2] - 2 * ((k + 1) // 2)) * 2 if up else x_hi[2] - 2 * k
    if "res" in shapes:
        rows = min(rows, shapes["res"][2][2])
    rows -= rows % kind.step
    return rows if rows >= min_rows(kind) else 0


class Stats:
    def __init__(self):
        self.n, self.mean, self.m2 = 0, None, None

    @classmethod
    def from_strips(cls, counts: list, means, m2s) -> "Stats":
        # Exact parallel Chan merge over all strips in one vectorized FP64 launch.
        s = cls()
        s.n = int(sum(counts))
        if not s.n:
            return s
        m_all, m2_all = means.double(), m2s.double()
        if len(counts) == 1:
            s.mean, s.m2 = m_all, m2_all
            return s
        c = torch.tensor(counts, dtype=torch.float64, device=m_all.device).unsqueeze(1)
        s.mean = (c * m_all).sum(0, keepdim=True) / s.n
        s.m2 = (m2_all + c * (m_all - s.mean).square()).sum(0, keepdim=True)
        return s

    def affine(self, norm, scaled: float = 1.0) -> tuple:
        weight, bias, eps, groups = norm
        per = weight.numel() // groups
        rstd = torch.rsqrt(self.m2 / self.n + eps * scaled * scaled)
        center = self.mean.repeat_interleave(per, dim=1)
        scale = weight.view(1, -1) * rstd.repeat_interleave(per, dim=1)
        shift = bias.view(1, -1).expand_as(scale)
        return tuple(t.float().reshape(1, -1, 1, 1).contiguous() for t in (center, scale, shift))


def norm_params(m, device) -> tuple:
    return (m.weight.detach().to(device, torch.float64), m.bias.detach().to(device, torch.float64), float(m.eps), int(m.num_groups))


def norms_of(fsm, names, device) -> dict:
    modules = dict(fsm.named_modules())
    out = {}
    for name in names:
        if name not in out:
            out[name] = norm_params(modules[name], device)
    return out


def _row(r: int, rows: int, pad: str):
    if 0 <= r < rows:
        return r
    if pad == "zeros":
        return None
    if pad == "reflect":
        return -r if r < 0 else 2 * rows - 2 - r
    if pad == "replicate":
        return 0 if r < 0 else rows - 1
    return r % rows


def source_rows(stage: Stage, a: int, b: int, rows_in: int) -> list:
    k = stage.kind.halo
    if stage.kind.op == DOWN:
        return [r if r < rows_in else None for r in range(2 * a, 2 * b + 1)]
    if stage.kind.op not in UPSAMPLING:
        return [_row(r, rows_in, stage.pad) for r in range(a - k, b + k)]
    lo, hi = a - k, b + k
    out = []
    for r in range(lo // 2, (hi - 1) // 2 + 1):
        if 0 <= r < rows_in:
            out.append(r)
        elif k == 1:
            # Only the upsampled row nearer the image is read: map it through upsampled padding.
            mapped = _row(2 * r + 1 if r < 0 else 2 * r, rows_in * 2, stage.pad)
            out.append(None if mapped is None else mapped // 2)
        else:
            out.append(None if stage.pad == "zeros" else r % rows_in)
    return out


def _keep_reach(stage: Stage, second: bool = False) -> int:
    if second:
        return 1
    k = stage.kind.halo
    return k - 1 if stage.kind.op in (UPCONV, UPBLOCK) else k


def _runs(rows: list):
    runs, zeros, i, n = [], [], 0, len(rows)
    while i < n:
        if rows[i] is None:
            j = i + 1
            while j < n and rows[j] is None:
                j += 1
            zeros.append((i, j))
            i = j
            continue
        j = i + 1
        while j < n and rows[j] is not None and rows[j] == rows[j - 1] + 1:
            j += 1
        runs.append((i, rows[i], j - i))
        i = j
    return runs, zeros


ALIGN = 256


def _align(n: int) -> int:
    return -(-int(n) // ALIGN) * ALIGN


def _layout(events: list, sizes: dict) -> tuple:
    # Packs tensors into one slab. Events: (key, True)=alloc, (key, False)=free, (key, other)=in-place reuse.
    members, group_of, groups, t = {}, {}, {}, 0
    for key, what in events:
        t += 1
        if what is False:
            members[key]["end"] = t
            continue
        members[key] = {"start": t, "end": None, "size": _align(sizes[key])}
        group_of[key] = key if what is True else group_of[what]
        groups.setdefault(group_of[key], []).append(key)
    for m in members.values():
        if m["end"] is None:
            m["end"] = t + 1
    most, at = -1, None
    for key, what in events:
        if what is False:
            continue
        when = members[key]["start"]
        live = sum(
            max((members[k]["size"] for k in keys if members[k]["start"] <= when < members[k]["end"]), default=0)
            for keys in groups.values()
        )
        if live > most:
            most, at = live, key
    placed, offsets, size = [], {}, 0
    for _, keys in sorted(groups.items(), key=lambda g: (-max(members[k]["size"] for k in g[1]), members[g[0]]["start"])):
        mine = [members[k] for k in keys]
        for offset in sorted({0} | {o + m["size"] for o, m in placed}):
            if all(not (m["start"] < p["end"] and p["start"] < m["end"] and offset < o + p["size"] and o < offset + m["size"]) for m in mine for o, p in placed):
                break
        for k in keys:
            offsets[k] = offset
            placed.append((offset, members[k]))
            size = max(size, offset + members[k]["size"])
    return offsets, size, at


_pinned = {"tensor": None, "kind": None, "used": False, "device": None, "high_water": 0}


def _host_slab(nbytes: int):
    # Pinned via cudaHostRegister (avoids PyTorch's power-of-2 pinned allocator rounding); trimmed after 1 idle generation
    # or once peak demand drops below half the allocation (>64 MiB).
    t = _pinned["tensor"]
    if t is not None and t.numel() >= nbytes:
        _pinned["used"] = True
        if nbytes > _pinned["high_water"]:
            _pinned["high_water"] = nbytes
        return t
    release_pinned()
    size = max(nbytes, 1)
    dev = None
    if torch.cuda.is_available():
        with contextlib.suppress(Exception):
            cand = common.device()
            if cand.type == "cuda":
                dev = cand
    with torch.inference_mode(False):
        t, kind = torch.empty(size, dtype=torch.uint8), "pageable"
        if dev is not None:
            from ..engine import gpu

            with contextlib.suppress(Exception), common.on_device(dev):
                cudart = torch.cuda.cudart()
                if int(cudart.cudaHostRegister(t.data_ptr(), t.numel(), 1)) == 0:  # cudaHostRegisterPortable
                    kind = "registered"
                else:
                    gpu.clear_cuda_error(dev)
            if kind == "pageable":
                del t
                try:
                    with common.on_device(dev):
                        t, kind = torch.empty(size, dtype=torch.uint8, pin_memory=True), "pinned"
                except Exception:
                    t, dev = torch.empty(size, dtype=torch.uint8), None
    _pinned.update(tensor=t, kind=kind, used=True, device=dev, high_water=nbytes)
    return t


def release_pinned():
    t = _pinned["tensor"]
    if t is not None and _pinned["kind"] == "registered":
        with contextlib.suppress(Exception):
            from ..engine import gpu

            dev = _pinned["device"] or common.device()
            with common.on_device(dev):
                torch.cuda.synchronize(dev)
                if int(torch.cuda.cudart().cudaHostUnregister(t.data_ptr())) != 0:
                    gpu.clear_cuda_error(dev)
    _pinned.update(tensor=None, kind=None, used=False, device=None, high_water=0)


def trim_pinned():
    t = _pinned["tensor"]
    if t is not None:
        hw = _pinned["high_water"]
        if _pinned["used"] and hw > 0 and t.numel() <= max(64 << 20, hw * 2):
            _pinned["used"] = False
            _pinned["high_water"] = 0
        else:
            release_pinned()


def pinned_bytes() -> int:
    t = _pinned["tensor"]
    return int(t.numel() * t.element_size()) if t is not None else 0


atexit.register(release_pinned)


def _record_stream(stream, *tensors):
    if stream is not None:
        for t in tensors:
            if t is not None and t.is_cuda:
                t.record_stream(stream)


class Held:
    def __init__(self, t, host: bool):
        self.t, self.host = t, host


@dataclass
class Plan:
    modes: dict
    stages: list
    runners: list
    rows: list
    host: set
    offsets: dict
    device_bytes: int
    host_bytes: int
    in_place: dict
    io: list
    act: int
    optimal: bool = False

    @property
    def vram(self) -> int:
        return self.device_bytes + max(self.io) + self.act

    def describe(self) -> str:
        words = {RECOMPUTE: "recomputing their first conv", FUSED: "fused with their upsampling"}
        counts = {mode: sum(1 for m in self.modes.values() if m == mode) for mode in words}
        return ", ".join(f"{n} block{'s' if n > 1 else ''} {words[mode]}" for mode, n in counts.items() if n)


class Decode:
    inputs = (-2, -1)
    encoding = False

    def __init__(self, fsm, padding: dict, runner_for, dtype, device, copy_stream=None, arena=None, cache=None, available=None, scale: float = 1.0, out_device=None):
        self.fsm, self.padding, self.runner_for = fsm, padding, runner_for
        self.dtype, self.device, self.copy_stream, self.arena = dtype, torch.device(device), copy_stream, arena
        self.out_device = torch.device(out_device) if out_device is not None else None
        self.scale = scale
        self.size = dtype.itemsize
        self.cache = cache if cache is not None else {}
        self.ways = choices(fsm, padding, encoding=self.encoding)
        base = stages(fsm, padding, encoding=self.encoding)
        if available is not None:
            by_mode = {STORE: base}
            for m in (RECOMPUTE, FUSED):
                if any(m in w for w in self.ways):
                    by_mode[m] = stages(fsm, padding, {b: m for b, w in enumerate(self.ways) if m in w}, encoding=self.encoding)
            self.ways = [
                tuple(m for m in ways if all(s.kind.name in available for s in by_mode[m] if s.block == b))
                for b, ways in enumerate(self.ways)
            ]
        self._lists = {}
        self.norms = norms_of(fsm, [name for s in base for name, _ in s.norms], device)

    def _stages(self, modes: dict):
        key = tuple(sorted(modes.items()))
        if key not in self._lists:
            found = stages(self.fsm, self.padding, modes, encoding=self.encoding)
            self._lists[key] = (found, [self.runner_for(s) for s in found], self.last_use(found))
        return self._lists[key]

    @staticmethod
    def last_use(found: list) -> dict:
        out = {}
        for n, st in enumerate(found):
            for key in (st.src, st.res):
                if key is not None:
                    out[key] = n
        return out

    @staticmethod
    def geometry(stage: Stage, h: int, w: int) -> tuple:
        return h * stage.scale, w * stage.scale, h * stage.in_scale

    def _shapes(self, found: list, h: int, w: int) -> dict:
        first = found[0]
        if self.inputs == (-1,):
            shapes = {-1: (h * first.in_scale, first.kind.cin, w * first.in_scale)}
        else:
            shapes = {-2: (h, first.kind.cin, w), -1: (h, first.kind.cin, w)}
        for n, st in enumerate(found):
            if st.keep:
                rows, width, _ = self.geometry(st, h, w)
                shapes[n] = (rows, st.kind.cout, width)
        return shapes

    def _in_place(self, found: list, host: set, last: dict = None) -> dict:
        # {stage: strips behind} for outputs overwriting their last-use input in-place (residual: lag 0; BLOCK+zeros: lag 1).
        last = self.last_use(found) if last is None else last
        out = {}
        for n, st in enumerate(found):
            if not st.keep:
                continue
            if st.res is not None and last[st.res] == n and st.kind.cout <= st.kind.res and (n in host) == (st.res in host):
                out[n] = 0
            elif st.kind.op == BLOCK and st.pad == "zeros" and last[st.src] == n and st.kind.cout <= st.kind.cin and (n in host) == (st.src in host):
                out[n] = 1  # zero padding only: circular/reflect last strip reads first rows
        return out

    def _events(self, found: list, in_place: dict, last: dict = None) -> list:
        last = self.last_use(found) if last is None else last
        events = [(key, True) for key in self.inputs]
        for n, st in enumerate(found):
            took = (st.res if in_place[n] == 0 else st.src) if n in in_place else None
            if st.keep:
                events.append((n, took if took is not None else True))
            events += [(key, False) for key in (st.src, st.res) if key is not None and last[key] == n]
        return events

    def _activation(self, runner, kind: Kind, rows: int, width: int) -> int:
        key = (kind.name, rows, width)
        if key not in self.cache:
            self.cache[key] = int(runner.activation(feed_shapes(kind, rows, width)))
        return self.cache[key]

    def _io(self, st: Stage, n: int, rows: int, width: int, host: set, lag: int) -> int:
        shapes = feed_shapes(st.kind, rows, width)
        x = math.prod(shapes["x"]) * self.size
        res = math.prod(shapes["res"]) * self.size if "res" in shapes else 0
        out = st.kind.cout * rows * width * self.size if "out" in st.kind.outputs() else 0
        total = _align(x) + _align(res) + _align(out) * (2 if lag else 1)
        total += 2 * _align(x) if st.src in host else 0
        total += 2 * _align(res) if st.res is not None and st.res in host else 0
        return total + (2 * _align(out) if st.keep and n in host else 0)

    def _evaluate(self, modes: dict, div: int, host: set, h: int, w: int):
        found, runners, last = self._stages(modes)
        rows, widths = [], []
        for n, st in enumerate(found):
            out_rows, width, _ = self.geometry(st, h, w)
            cap = min(out_rows, runners[n].rows(width))
            cap -= cap % st.kind.step
            lo = min_rows(st.kind)
            if cap < lo or (lo > st.kind.step and cap == lo and 0 < out_rows % cap < lo):
                return None
            r0 = r = min(cap, max(lo, cap // div // st.kind.step * st.kind.step))
            if lo > st.kind.step and 0 < out_rows % r < lo:
                while r > lo and 0 < out_rows % r < lo:
                    r -= st.kind.step
                if 0 < out_rows % r < lo:
                    r = r0 if r0 > lo else min(cap, lo + st.kind.step)
            rows.append(r)
            widths.append(width)
        act = max(self._activation(runners[n], st.kind, rows[n], widths[n]) for n, st in enumerate(found))
        in_place = self._in_place(found, host, last)
        io = [self._io(st, n, rows[n], widths[n], host, in_place.get(n, 0)) for n, st in enumerate(found)]
        sizes = {k: math.prod(v) * self.size for k, v in self._shapes(found, h, w).items()}
        events = self._events(found, in_place, last)
        offsets, peak, at = _layout([e for e in events if e[0] not in host], sizes)
        host_offsets, host_bytes, _ = _layout([e for e in events if e[0] in host], sizes)
        plan = Plan(dict(modes), found, runners, rows, set(host), {**offsets, **host_offsets}, peak, host_bytes, in_place, io, act)
        return plan, at, sizes

    def plan(self, h: int, w: int, budget: int, ram: bool = True):
        # Fastest plan within `budget`: try STORE with shrinking strips, then RECOMPUTE/FUSED at peak, then RAM offload.
        modes = {b: ways[0] for b, ways in enumerate(self.ways)}
        initial = True
        while True:
            result = None
            for div in (1, 2, 4, 8):
                result = self._evaluate(modes, div, set(), h, w)
                if result is None:
                    return None
                if result[0].vram <= budget:
                    if initial and div == 1:
                        result[0].optimal = True
                    return result[0]
            initial = False
            plan, at, sizes = result
            better = []
            for key in self._live_at(plan, at):
                st = plan.stages[key] if key >= 0 else None
                if st is None or st.block is None or st.block >= len(self.ways):
                    continue
                ways, now = self.ways[st.block], modes[st.block]
                want = RECOMPUTE if (st.kind.op == CONV and st.res is None and st.keep) else (FUSED if st.kind.op == UP and st.keep else None)
                if want and want in ways and ways.index(want) > ways.index(now):
                    better.append((sizes[key], st.block, want))
            if not better:
                break
            _, block, want = max(better)
            modes[block] = want
        if not ram:
            return None
        best = None
        for div in (1, 2, 4, 8):
            host = set()
            while True:
                result = self._evaluate(modes, div, host, h, w)
                if result is None:
                    return None
                plan, at, sizes = result
                if plan.vram <= budget:
                    last = len(plan.stages) - 1
                    host_rw = (
                        sum(sizes[k] for k in plan.host)
                        + sum((sizes[st.src] if st.src in plan.host else 0) + (sizes[st.res] if st.res is not None and st.res in plan.host else 0) for st in plan.stages)
                        + (sizes[last] if last in plan.host else 0)
                    )
                    score = (host_rw, plan.host_bytes, div)
                    if best is None or score < best[0]:
                        best = (score, plan)
                    break
                movable = [k for k in self._live_at(plan, at) if k >= 0 and k not in host]
                if not movable:
                    break
                host.add(max(movable, key=sizes.get))
        return best[1] if best is not None else None

    def _live_at(self, plan: Plan, at) -> list:
        if at is None:
            return []
        _, _, last = self._stages(plan.modes)
        live = set()
        for key, what in self._events(plan.stages, plan.in_place, last):
            if key in plan.host:
                continue
            if what is False:
                live.discard(key)
            else:
                live.add(key)
                if key == at:
                    return list(live)
        return list(live)

    def _run_on_stream(self, fn):
        if self.device.type != "cuda" or torch.cuda.current_stream(self.device).cuda_stream:
            return fn(None), None
        from ..engine import runner as engine_mod

        orig = torch.cuda.current_stream(self.device)
        with engine_mod._non_default_stream(self.device, 0):
            side = torch.cuda.current_stream(self.device)
            try:
                result = fn(side)
            finally:
                if self.arena is not None and self.arena.memory is not None:
                    self.arena.memory.record_stream(side)
            return result, orig

    def run(self, inputs: list, plan: Plan):
        # Caller passes inputs and drops its own refs so fill() frees them before io and arena allocate.
        div = plan.stages[0].in_scale if self.encoding else 1
        h, w = inputs[0].shape[2] // div, inputs[0].shape[3] // div

        def execute(side):
            def fill(held):
                for key in self.inputs:
                    t = inputs.pop(0)
                    _record_stream(side, t)
                    held[key].t.copy_(t[0].permute(1, 0, 2))
                if self.encoding and self.scale != 1.0:
                    held[-1].t.mul_(self.scale)

            held, stats = self._run(plan, h, w, fill)
            last_t = held[len(plan.stages) - 1].t
            del held
            if self.arena is not None:
                if side is not None and self.arena.memory is not None:
                    _record_stream(side, self.arena.memory)
                self.arena.release()
            out = self._out(last_t)
            return (out, stats) if self.encoding else out

        res, orig = self._run_on_stream(execute)
        if self.encoding:
            out, stats = res
            _record_stream(orig, out, stats.mean if stats is not None else None, stats.m2 if stats is not None else None)
        else:
            _record_stream(orig, res)
        return res

    def _out(self, t):
        target_dev = self.device
        if not t.is_cuda:
            if self.copy_stream is not None:
                self.copy_stream.synchronize()
            if not self.encoding and self.out_device is not None and self.out_device.type != "cuda":
                target_dev = self.out_device  # avoid CPU->GPU->CPU bounce when final stage spilled to RAM
            elif self.device.type == "cuda":
                need = t.numel() * t.element_size() * 2 + (64 << 20)
                with contextlib.suppress(Exception):
                    if common.free(self.device, at_least=need) >= need:
                        # Blocking H2D: t aliases the shared _host_slab which callers reuse immediately after _run returns.
                        return t.to(self.device).permute(1, 0, 2).unsqueeze(0).contiguous()
        out = torch.empty((1, t.shape[1], t.shape[0], t.shape[2]), dtype=t.dtype, device=target_dev)
        out[0].copy_(t.permute(1, 0, 2))
        return out

    def _run(self, plan: Plan, h: int, w: int, fill) -> tuple:
        found = plan.stages
        shapes = self._shapes(found, h, w)
        slab = torch.empty(max(plan.device_bytes, 1), dtype=torch.uint8, device=self.device)
        ram = _host_slab(plan.host_bytes) if plan.host else None
        held = {}
        for key, shape in shapes.items():
            base = ram if key in plan.host else slab
            offset, nbytes = plan.offsets[key], math.prod(shape) * self.size
            held[key] = Held(base[offset:offset + nbytes].view(self.dtype).view(shape), key in plan.host)
        fill(held)
        io = torch.empty(max(max(plan.io), 1), dtype=torch.uint8, device=self.device)
        if plan.host and self.copy_stream is not None:
            _record_stream(self.copy_stream, io)
        if self.arena is not None:
            self.arena.get(plan.act)  # sized once to max stage activation so no engine rebinds
        stats_last = {key: n for n, st in enumerate(found) for _, key in st.norms}
        stats = {}
        try:
            for n, stage in enumerate(found):
                stats[n] = self._sweep(n, stage, h, w, held, stats, plan, io)
                for _, key in stage.norms:
                    if stats_last[key] == n:
                        stats.pop(key, None)
        except BaseException:
            if self.copy_stream is not None:
                with contextlib.suppress(Exception):
                    self.copy_stream.synchronize()
            raise
        finally:
            if self.copy_stream is not None:
                torch.cuda.current_stream(self.device).wait_stream(self.copy_stream)
        return held, stats.get(len(found) - 1)

    def _sweep(self, n: int, stage: Stage, h: int, w: int, held: dict, stats: dict, plan: Plan, io):
        kind, runner = stage.kind, plan.runners[n]
        src = held[stage.src]
        res = held[stage.res] if stage.res is not None else None
        out = held.get(n)
        out_rows, width, rows_in = self.geometry(stage, h, w)
        rows, lag = plan.rows[n], plan.in_place.get(n, 0)
        shapes_r = feed_shapes(kind, rows, width)
        offset = [0]

        def take(elements):
            nbytes = elements * self.size
            view = io[offset[0]:offset[0] + nbytes].view(self.dtype)
            offset[0] += _align(nbytes)
            return view

        x_flat = take(math.prod(shapes_r["x"]))
        res_flat = take(math.prod(shapes_r["res"])) if "res" in shapes_r else None
        has_out = "out" in kind.outputs()
        out_flats = [take(kind.cout * rows * width) for _ in range(2 if lag else 1)] if has_out else []
        x_stage = [take(math.prod(shapes_r["x"])) for _ in range(2)] if src.host else None
        res_stage = [take(math.prod(shapes_r["res"])) for _ in range(2)] if res is not None and res.host else None
        out_stage = [take(kind.cout * rows * width) for _ in range(2)] if out is not None and out.host else None
        fixed = {}
        for i, (name, key) in enumerate(stage.norms):
            suffix = "2" if i else ""
            center, scale, shift = stats[key].affine(self.norms[name], self.scale)
            fixed.update({f"center{suffix}": center, f"scale{suffix}": scale, f"shift{suffix}": shift})
        fill_val = 1.0 if kind.op == OUT else self.scale
        keep_full = {}
        for name in ("keep", "keep2"):
            if name in shapes_r:
                reach = _keep_reach(stage, second=name == "keep2")
                mask = torch.full((out_rows + 2 * reach,), fill_val, dtype=self.dtype, device=self.device)
                if stage.pad == "zeros" and reach:
                    mask[:reach] = 0
                    mask[out_rows + reach:] = 0
                keep_full[name] = (mask, reach)
        per_group = kind.cout // kind.groups * width if kind.groups else 0
        strips = [(a, min(a + rows, out_rows)) for a in range(0, out_rows, rows)]
        lo = min_rows(kind)
        if len(strips) >= 2 and strips[-1][1] - strips[-1][0] < lo:
            need = lo - (strips[-1][1] - strips[-1][0])
            a0, b0 = strips[-2]
            if b0 - a0 - need >= lo:
                strips[-2] = (a0, b0 - need)
                strips[-1] = (b0 - need, strips[-1][1])
        s_means = torch.empty((len(strips), kind.groups), dtype=torch.float32, device=self.device) if kind.groups else None
        s_m2s = torch.empty_like(s_means) if s_means is not None else None
        copy = self.copy_stream if (x_stage or res_stage or out_stage) else None
        compute = torch.cuda.current_stream(self.device) if copy is not None else None
        if copy is not None:
            copy.wait_stream(compute)  # previous stage is done with working slab
            load_evs = [torch.cuda.Event(), torch.cuda.Event()]
            consumed_evs = [torch.cuda.Event(), torch.cuda.Event()]
            ready_evs = [torch.cuda.Event(), torch.cuda.Event()]
            stored_evs = [torch.cuda.Event(), torch.cuda.Event()]
        loaded, consumed, stored = {}, [None, None], [None, None]

        def load(k):
            a, b = strips[k]
            slot = k % 2
            parts = []
            if x_stage:
                parts.append(("x", src, source_rows(stage, a, b, rows_in), x_stage[slot]))
            if res_stage:
                parts.append(("res", res, list(range(a, b)), res_stage[slot]))
            with (torch.cuda.stream(copy) if copy is not None else contextlib.nullcontext()):
                if copy is not None and consumed[slot] is not None:
                    copy.wait_event(consumed[slot])  # double-buffered: wait for strip two back
                views = {}
                for name, held_t, want, flat in parts:
                    view = flat[:len(want) * held_t.t[0].numel()].view((len(want),) + tuple(held_t.t.shape[1:]))
                    runs, zeros = _runs(want)
                    for d, start, length in runs:
                        view[d:d + length].copy_(held_t.t[start:start + length], non_blocking=True)
                    for z0, z1 in zeros:
                        view[z0:z1].zero_()
                    views[name] = view
                event = None
                if copy is not None:
                    event = load_evs[slot]
                    event.record(copy)
            loaded[k] = (views, event)

        def gather(dst, held_t, want):
            runs, zeros = _runs(want)
            for d, start, length in runs:
                dst[0, :, d:d + length, :].copy_(held_t.t[start:start + length].permute(1, 0, 2))
            for z0, z1 in zeros:
                dst[0, :, z0:z1, :].zero_()

        def store(k, a, b, result_out):
            rows_first = result_out[0].permute(1, 0, 2)
            if out_stage is None:
                out.t[a:b].copy_(rows_first)
                return
            slot = k % 2
            staging = out_stage[slot][:(b - a) * kind.cout * width].view(b - a, kind.cout, width)
            if compute is not None and stored[slot] is not None:
                compute.wait_event(stored[slot])
            staging.copy_(rows_first)
            if copy is None:
                out.t[a:b].copy_(staging)
                return
            ready = ready_evs[slot]
            ready.record(compute)
            with torch.cuda.stream(copy):
                copy.wait_event(ready)
                out.t[a:b].copy_(staging, non_blocking=True)
                stored[slot] = stored_evs[slot]
                stored[slot].record(copy)

        try:
            if x_stage or res_stage:
                load(0)
            pending = None  # in-place output stored after the next strip finishes reading its rows
            for k, (a, b) in enumerate(strips):
                r = b - a
                sh = feed_shapes(kind, r, width)
                want = source_rows(stage, a, b, rows_in)
                x = x_flat[:math.prod(sh["x"])].view(sh["x"])
                staged = {}
                if x_stage or res_stage:
                    if k + 1 < len(strips):
                        load(k + 1)
                    staged, event = loaded.pop(k)
                    if event is not None:
                        compute.wait_event(event)
                if "x" in staged:
                    x[0].copy_(staged["x"].permute(1, 0, 2))
                else:
                    gather(x, src, want)
                feed = {"x": x}
                if res is not None:
                    rv = res_flat[:math.prod(sh["res"])].view(sh["res"])
                    if "res" in staged:
                        rv[0].copy_(staged["res"].permute(1, 0, 2))
                    else:
                        rv[0].copy_(res.t[a:b].permute(1, 0, 2))
                    feed["res"] = rv
                if staged and compute is not None:
                    done = consumed_evs[k % 2]
                    done.record(compute)
                    consumed[k % 2] = done
                if pending is not None:
                    store(*pending)
                    pending = None
                for name, (mask, reach) in keep_full.items():
                    feed[name] = mask[a : b + 2 * reach].view(1, 1, -1, 1)
                feed.update(fixed)
                outputs = {}
                if has_out:
                    outputs["out"] = out_flats[k % len(out_flats)][:kind.cout * r * width].view(1, kind.cout, r, width)
                if s_means is not None:
                    outputs["mean"], outputs["m2"] = s_means[k:k + 1], s_m2s[k:k + 1]
                result = runner(feed, outputs, r != rows)
                if s_means is not None:
                    if result["mean"] is not outputs["mean"]:
                        outputs["mean"].copy_(result["mean"])
                    if result["m2"] is not outputs["m2"]:
                        outputs["m2"].copy_(result["m2"])
                if out is None:
                    continue
                if lag:
                    pending = (k, a, b, result["out"])
                else:
                    store(k, a, b, result["out"])
            if pending is not None:
                store(*pending)
        finally:
            if copy is not None:
                compute.wait_stream(copy)
        if s_means is None:
            return None
        return Stats.from_strips([per_group * (b - a) for a, b in strips], s_means, s_m2s)


class Encode(Decode):
    inputs = (-1,)
    encoding = True


class EngineRunner:
    # load() returns (full_strip_ctx, last_strip_ctx) so alternating strip heights don't thrash shapes.
    def __init__(self, load, shapes: dict, kind: Kind):
        self.load, self.shapes, self.kind = load, shapes, kind
        self.engines = None
        self._device = common.device()

    def _stream(self) -> int:
        return torch.cuda.current_stream(self._device).cuda_stream

    def __call__(self, feed: dict, outputs: dict, last: bool = False) -> dict:
        if self.engines is None:
            self.engines = self.load()
        return self.engines[1 if last else 0].infer(feed, 0, self._stream(), outputs)

    def activation(self, shapes: dict) -> int:
        if self.engines is None:
            self.engines = self.load()
        return self.engines[0].estimate_activation_bytes(0, {n: tuple(s) for n, s in shapes.items()}, self._stream())

    def rows(self, width: int) -> int:
        return engine_rows(self.shapes, self.kind, width)
