# Fresh-noise removal for UNet Speed Hacks: CGS2 residual fit inside the shallow engine strips ancestral/SDE noise
# drawn since the deep feature's step, runs the shallow UNet at the denoised sigma_eff, and maps output back.
import contextlib
import math
from collections import deque

import numpy
import torch

from ..common import Readback

WINDOW = 4       # SA-Solver/DPM++ 3M SDE look back 3-4 steps
UNCOND = 2       # CFG++ samplers use the newest 1-2 uncond denoised values
WHITE = 0.1      # max lag-1 autocorrelation / energy for white noise
TILE = 8
UNEVEN = 2.0     # max patch variance ratio vs mean across TILE x TILE patches
DROP = 1e-4      # CGS2 orthogonal column drop threshold
CEILING = 1.1    # max var(N) / sigma^2 (LCM redraws all noise: var(N) == sigma^2)
GATE = 0.01      # UNet input match tolerance vs calculate_input(sigma, x)
NOISY = 1e-4     # residual share of sigma^2 above which fresh noise is present
FLOOR = 1e-7     # FP32 CGS2 residual floor relative to mean(x^2)
JUMP = -0.5      # cosine threshold catching sign-flipping samplers (Euler Negative / Kohaku)
GRID = 2048      # log-sigma interpolation table points
PROBES = 8       # max evaluations between retry probes
LATENT = 0.01    # minimum alpha(sigma) for noise removal (flow models near sigma=1)
# Engines record this; raise version when shallow() changes.
SIGNATURE = {"version": 12, "window": WINDOW, "uncond": UNCOND, "grid": GRID}

IMAGES = [f"{name}{m}" for m in range(1, WINDOW + 1) for name in ("hx", "hr", "hd", "hu")[: 4 if m <= UNCOND else 3]]
VECTORS = [f"hv{m}" for m in range(1, WINDOW + 1)]
INPUTS = ["x", "sigma", "tables", *IMAGES, *VECTORS]
OUTPUTS = ["latent", "removed", "reason", "share"]


def _f32(t: torch.Tensor) -> torch.Tensor:
    return t.to(torch.float32, memory_format=torch.contiguous_format, copy=True)


_TABLES_CACHE = {}


def _sampling_cache_key(model_sampling, device):
    try:
        lo, hi = float(model_sampling.sigma_min), float(model_sampling.sigma_max)
        sig = getattr(model_sampling, "sigmas", None)
        sig_key = None
        if isinstance(sig, torch.Tensor) and sig.numel() > 0:
            flat = sig.detach().reshape(-1)
            n = flat.numel()
            idx = flat.new_tensor([0, n // 2, n - 1], dtype=torch.long)
            sig_key = (n, *flat.index_select(0, idx).float().cpu().tolist())
        return (
            type(model_sampling),
            lo,
            hi,
            getattr(model_sampling, "prediction_type", None),
            getattr(model_sampling, "zsnr", None),
            getattr(model_sampling, "beta_schedule", None),
            getattr(model_sampling, "shift", None),
            getattr(model_sampling, "multiplier", None),
            getattr(model_sampling, "sigma_data", None),
            sig_key,
            str(torch.device(device)),
        )
    except Exception:
        return None


def tables(model_sampling, device) -> torch.Tensor:
    # (8, GRID): rows 0-5 at evenly spaced log(sigma): log(sigma), timestep, c_in, denoised a/b, and noise_scaling alpha;
    # rows 6-7 at evenly spaced log(sigma/alpha) over alpha >= LATENT: log(sigma/alpha) and sigma.
    key = _sampling_cache_key(model_sampling, device)
    if key is not None:
        hit = _TABLES_CACHE.get(key)
        if hit is not None:
            return hit
    lo, hi = max(float(model_sampling.sigma_min), 1e-6), float(model_sampling.sigma_max)
    if not (hi > lo):
        raise RuntimeError(f"{type(model_sampling).__name__} has invalid sigma range [{lo}, {hi}]")
    grid = torch.linspace(math.log(lo / 2), math.log(hi * 2), GRID, dtype=torch.float64)
    sigma = grid.exp().float().to(device)
    ones, zeros = torch.ones(GRID, 1, device=device), torch.zeros(GRID, 1, device=device)
    columns = [
        model_sampling.timestep(sigma),
        model_sampling.calculate_input(sigma, ones),
        model_sampling.calculate_denoised(sigma, zeros, ones),
        model_sampling.calculate_denoised(sigma, ones, zeros),
        model_sampling.noise_scaling(sigma, zeros.clone(), ones) if hasattr(model_sampling, "noise_scaling") else ones,
    ]
    columns = [c.reshape(-1).double().cpu() for c in columns]
    alpha = columns[-1]
    valid = alpha >= LATENT
    ratio = grid[valid] - alpha[valid].log()
    if int(valid.sum()) < 2 or not bool((ratio[1:] > ratio[:-1]).all()):
        raise RuntimeError(f"{type(model_sampling).__name__}'s noise to latent ratio doesn't rise with sigma")
    inverse = torch.linspace(float(ratio[0]), float(ratio[-1]), GRID, dtype=torch.float64)
    at = torch.from_numpy(numpy.interp(inverse.numpy(), ratio.numpy(), grid[valid].exp().numpy()))
    res = torch.stack([grid, *columns, inverse, at]).float().to(device)
    if key is not None:
        if len(_TABLES_CACHE) >= 8:
            _TABLES_CACHE.pop(next(iter(_TABLES_CACHE)))
        _TABLES_CACHE[key] = res
    return res


def _lookup(grid, rows, value):
    # rows at each value, linear in log value between the points of grid (log values, evenly spaced)
    position = ((value.log() - grid[0]) / (grid[1] - grid[0])).clamp(0, GRID - 1.001)
    index = position.floor()
    weight = position - index
    index = index.long()
    lo, hi = rows.index_select(1, index), rows.index_select(1, index + 1)
    return lo + (hi - lo) * weight


def _view(v):
    return v.reshape(-1, 1, 1, 1)


def _residual(y, columns):
    # Coalesced (n, k, D) layout with elementwise multiply-sum over D: skinny (n, k, D) @ (n, D, 1) MatMuls launch one
    # block per batch item in TensorRT, spending ~20 ms on L4 vs <0.5 ms here.
    n = y.shape[0]
    basis = None
    for column in columns:
        a = column.reshape(n, 1, -1)
        v = a
        if basis is not None:
            for _ in range(2):
                v = v - (basis * (basis * v).sum(2, keepdim=True)).sum(1, keepdim=True)
        length = (v * v).sum(2, keepdim=True).sqrt()
        q = torch.where(length > DROP * (a * a).sum(2, keepdim=True).sqrt(), v / length.clamp_min(1e-30), torch.zeros_like(v))
        basis = q if basis is None else torch.cat([basis, q], 1)
    r = y.reshape(n, 1, -1)
    for _ in range(2):
        r = r - (basis * (basis * r).sum(2, keepdim=True)).sum(1, keepdim=True)
    return r.reshape(y.shape)


def _white(r):
    squares = r * r
    energy = squares.sum((1, 2, 3))
    lag = torch.maximum((r[:, :, 1:] * r[:, :, :-1]).sum((1, 2, 3)).abs(), (r[..., 1:] * r[..., :-1]).sum((1, 2, 3)).abs())
    patches = torch.nn.functional.avg_pool2d(squares.mean(1, keepdim=True), TILE).flatten(1)
    mean = patches.mean(1)
    even = (patches.amax(1) < UNEVEN * mean) & (patches.amin(1) > mean / UNEVEN)
    return (lag < WHITE * energy) & even


# run(sample, timesteps) returns the shallow UNet's output rows. sample's rows are blocks of x's images (reForge's
# calc_cond_batch puts each cond's copy of the batch after the other); its first x.shape[1] channels are the latent and
# any further ones the model's concat conditioning (inpainting and edit models). inputs: INPUTS by name.
def shallow(run, sample, timesteps, inputs: dict):
    x, sigma, tables = inputs["x"], inputs["sigma"], inputs["tables"]
    n, c = x.shape[0], x.shape[1]
    _, c_in, a, b, alpha = _lookup(tables[0], tables[1:6], sigma)
    blocks = sample.reshape(-1, n, *sample.shape[1:])
    scaled = _view(c_in) * x
    gap = (blocks[:, :, :c].float() - scaled.unsqueeze(0)).abs().amax((0, 2, 3, 4))
    consistent = gap <= GATE * scaled.abs().amax((1, 2, 3))
    columns = []
    for m in range(1, WINDOW + 1):
        shadow = inputs[f"hx{m}"] - inputs[f"hr{m}"]
        columns += [torch.where(_view(inputs[f"hv{m}"] < 0.5), shadow, torch.zeros_like(shadow)), inputs[f"hd{m}"]]
        if m <= UNCOND:
            columns.append(inputs[f"hu{m}"])
    noise = _residual(x, columns)
    variance = (noise * noise).mean((1, 2, 3))
    excess = (variance - FLOOR * (x * x).mean((1, 2, 3))).clamp_min(0)
    s2 = sigma * sigma
    white = _white(noise)
    below = (variance < CEILING * s2) & (alpha >= LATENT)
    share = excess / s2
    # A negligible residual (deterministic samplers) runs the plain shallow UNet, at the sampler's own timestep
    negligible = share <= NOISY
    apply = consistent & white & below & ~negligible
    # When N is nearly all of x's noise (a long wait with an ancestral sampler), x - N is close to the previous
    # denoised value at almost no noise, which the shallow UNet returns nearly as is.
    left = (s2 - variance).clamp_min(1e-6 * s2).sqrt()
    sigma_eff = _lookup(tables[6], tables[7:8], left / alpha.clamp_min(LATENT))[0]
    t_eff, c_eff, a_eff, b_eff, alpha_eff = _lookup(tables[0], tables[1:6], sigma_eff)
    x_eff = (x - noise) * _view(alpha_eff / alpha.clamp_min(LATENT))
    lanes = apply.reshape(1, -1, 1, 1, 1)
    latent = torch.where(lanes, (_view(c_eff) * x_eff).to(sample.dtype).unsqueeze(0), blocks[:, :, :c])
    if sample.shape[1] > c:
        latent = torch.cat([latent, blocks[:, :, c:]], 2)
    out = run(
        latent.reshape(sample.shape),
        torch.where(apply.reshape(1, -1), t_eff.to(timesteps.dtype).reshape(1, -1), timesteps.reshape(-1, n)).reshape(timesteps.shape),
    )
    rows = out.reshape(-1, n, *out.shape[1:])
    fixed = (_view(a_eff) * x_eff - _view(a) * x + _view(b_eff) * rows.float()) / _view(b)
    latent = torch.where(lanes, fixed.to(out.dtype), rows).reshape(out.shape)
    removed = torch.where(_view(apply), noise, torch.zeros_like(noise))
    one = torch.ones_like(variance)
    known = apply | negligible
    reason = torch.where(known, 0 * one, torch.where(~consistent, one, torch.where(~white, 2 * one, 3 * one)))
    return latent, removed, reason, share


def dynamic_axes() -> dict:
    image, vector = {0: "images", 2: "height", 3: "width"}, {0: "images"}
    axes = {"x": image, "sigma": vector, "removed": image, "reason": vector, "share": vector}
    axes.update({name: image for name in IMAGES})
    axes.update({name: vector for name in VECTORS})
    return axes


def example_inputs(sample, channels: int) -> list:
    rows, _, h, w = sample.shape
    n = max(1, rows // 2)
    kw = {"device": sample.device}
    grid = torch.linspace(-4, 9, GRID, **kw)
    values = {"x": torch.randn(n, channels, h, w, **kw), "sigma": torch.rand(n, **kw) * 10 + 0.1}
    values["tables"] = torch.stack([grid, grid * 100, torch.rsqrt(grid.exp() ** 2 + 1), torch.ones_like(grid), -grid.exp(), torch.ones_like(grid), grid, grid.exp()])
    values.update({name: torch.randn(n, channels, h, w, **kw) for name in IMAGES})
    values.update({name: torch.zeros(n, **kw) for name in VECTORS})
    return [values[name] for name in INPUTS]


def input_shapes(unet_shapes: dict, channels: int) -> dict:
    # Images range from 1 to the profile's most UNet rows: a sampler without uncond sends one row per image.
    (r_lo, _, h_lo, w_lo), (r_opt, _, h_opt, w_opt), (r_hi, _, h_hi, w_hi) = unet_shapes["sample"]
    i_opt = max(1, r_opt // 2)
    image = [[1, channels, h_lo, w_lo], [i_opt, channels, h_opt, w_opt], [r_hi, channels, h_hi, w_hi]]
    vector = [[1], [i_opt], [r_hi]]
    shapes = {"x": image, "sigma": vector, "tables": [[8, GRID]] * 3}
    shapes.update({name: image for name in IMAGES})
    shapes.update({name: vector for name in VECTORS})
    return shapes


class Entry:
    __slots__ = ("index", "shape", "x", "sigma", "denoised", "uncond", "uncond_rows", "removed", "reason", "origin")

    def __init__(self, index, shape):
        self.index, self.shape = index, tuple(shape)
        self.x = self.sigma = self.denoised = self.uncond = self.uncond_rows = self.removed = self.reason = self.origin = None

    def uncond_value(self, sampling):
        # Compute uncond denoised lazily: only the newest UNCOND calls are needed before a shallow call or check.
        if self.uncond is None and self.uncond_rows is not None:
            self.uncond = sampling.calculate_denoised(self.sigma, self.uncond_rows.float(), self.x)
            self.uncond_rows = None
        return self.uncond


def _store_x_sigma(entry: Entry, x: torch.Tensor, sigma: torch.Tensor):
    n = entry.shape[0]
    entry.x = _f32(x[:n])
    s = sigma.reshape(-1).to(device=entry.x.device, dtype=torch.float32)
    s_n = s[:n] if s.shape[0] >= n else (s.expand(n) if s.shape[0] == 1 else s[:1].expand(n))
    entry.sigma = s_n.clone(memory_format=torch.contiguous_format)


class Tracker:
    def __init__(self, model_sampling, device, channels: int):
        self.sampling = model_sampling
        self.device = device
        self.channels = channels
        self.tables = tables(model_sampling, device)
        self.history = deque(maxlen=WINDOW)
        self.current = None
        self.noisy = self.read = self.measured = self.blocked = False
        self.check = None  # (Entry, age, [full rows], [checked rows])
        self.jump = -1
        self._last = {}
        self._statuses = Readback()
        self._jumps = Readback()
        self._probe_at, self._probe_gap, self._probe_step = 0, 1, None
        self._status_step, self._bad = None, set()
        self._constants = {}

    def _constant(self, shape, value: float = 0.0):
        key = (tuple(shape), value)
        if key not in self._constants:
            self._constants[key] = torch.full(shape, value, dtype=torch.float32, device=self.device)
        return self._constants[key]

    def begin(self, index: int, x):
        self.current = None
        self._collect()
        newest = self.history[-1] if self.history else None
        if newest is not None and (newest.index != index - 1 or newest.shape != tuple(x.shape)):
            self.history.clear()
        self.current = Entry(index, x.shape)
        # Against the latest call of the same size: Euler Negative Dy's half-size calls sit between its flips
        shape = tuple(x.shape)
        last = self._last.get(shape)
        self._last[shape] = _f32(x)
        if last is not None:
            a, b = self._last[shape].flatten(1), last.flatten(1)
            self._jumps.send(index, ((a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1)).clamp_min(1e-30)).min())

    def see(self, x, sigma):
        # apply_model's arguments, for every UNet call. The step's first full-size call's are copied: a sampler may write
        # to its x in place.
        entry = self.current
        if entry is None or entry.x is not None or x.shape[0] % entry.shape[0] or tuple(x.shape[1:]) != entry.shape[1:]:
            return
        _store_x_sigma(entry, x, sigma)

    def call(self, sample, rows: int):
        # The Entry a UNet call belongs to, if its rows are blocks of the denoiser's images: not crops, as sliding window
        # guidance and area conds send. rows: the real ones; a batch padded to a profile's minimum repeats them, which
        # keeps the padded rows in blocks too.
        entry = self.current
        if entry is None or entry.x is None:
            return None
        padded, channels, h, w = sample.shape
        n, c = entry.shape[:2]
        if rows % n or padded % n or channels < c or (h, w) != entry.shape[2:]:
            return None
        return entry

    def valid(self, origin) -> bool:
        # Whether the deep feature of denoiser call origin is on this call's path: no call since has jumped (JUMP). Waits
        # for this call's comparison: a sync right before the engine call, so the GPU idles only for the host's work up
        # to it.
        if self._jumps.pending:
            self._jumps.wait()
        self._collect()
        return origin >= self.jump

    def anchored(self, entry, origin) -> bool:
        # fresh.shallow() needs the previous step and at least one valid history anchor at/before origin; without an
        # anchor every hx column is zeroed and the residual becomes x (or all of sigma * eps), falsely stripping it.
        newest = self.history[-1] if self.history else None
        return newest is not None and newest.index == entry.index - 1 and any(
            p.index <= origin or (p.origin == origin and p.removed is not None and p.index not in self._bad)
            for p in self.history
        )

    def safe(self, entry, origin) -> bool:
        if not self.valid(origin):
            return False
        if entry is None:
            return self.read and not self.noisy
        if self.noisy and self.blocked:
            return False
        return self.anchored(entry, origin)

    def probe(self, index: int) -> bool:
        # Whether a call that runs in full because safe() refused also runs the shallow engine, whose status can show the
        # fit working again. All slots of the chosen step probe together; while statuses keep showing it failing, each
        # probe waits twice as long as the last (up to PROBES evaluations).
        if index == self._probe_step:
            return True
        if index < self._probe_at:
            return False
        self._probe_step = index
        self._probe_at, self._probe_gap = index + self._probe_gap, min(2 * self._probe_gap, PROBES)
        return True

    def inputs(self, entry, origin, sample) -> dict:
        if entry is None:
            return self._untracked(sample)
        n, c, h, w = entry.shape
        values = {"x": entry.x, "sigma": entry.sigma, "tables": self.tables}
        zeros, known, unknown = self._constant((n, c, h, w)), self._constant((n,)), self._constant((n,), 1.0)
        past = list(self.history)[::-1]
        for m in range(1, WINDOW + 1):
            p = past[m - 1] if m <= len(past) else None
            if p is None:
                values.update({f"hx{m}": zeros, f"hr{m}": zeros, f"hv{m}": unknown, f"hd{m}": zeros})
            elif p.index <= origin:
                values.update({f"hx{m}": p.x, f"hr{m}": zeros, f"hv{m}": known, f"hd{m}": p.denoised})
            elif p.origin == origin and p.removed is not None:
                values.update({f"hx{m}": p.x, f"hr{m}": p.removed, f"hv{m}": p.reason, f"hd{m}": p.denoised})
            else:
                values.update({f"hx{m}": p.x, f"hr{m}": zeros, f"hv{m}": unknown, f"hd{m}": p.denoised})
            if m <= UNCOND:
                uncond = p.uncond_value(self.sampling) if p is not None else None
                values[f"hu{m}"] = uncond if uncond is not None else zeros
        return values

    def _untracked(self, sample) -> dict:
        # One image of zeros, which every UNet row is a block of: the rows fail the gate, so shallow() returns the plain
        # shallow UNet's output, after fitting that one image rather than one per row
        _, _, h, w = sample.shape
        image = self._constant((1, self.channels, h, w))
        values = {"x": image, "sigma": self._constant((1,), 1.0), "tables": self.tables}
        values.update({name: image for name in IMAGES})
        values.update({name: self._constant((1,), 1.0) for name in VECTORS})
        return values

    def after_call(self, entry, out, cond_or_uncond):
        # Every tracked UNet call: the uncond rows, whose denoised value CFG++ samplers step with. A view of the engine's
        # output, which nothing writes to after the call (reForge's apply_model takes a float copy).
        n = entry.shape[0]
        if entry.uncond is None and entry.uncond_rows is None and cond_or_uncond and 1 in cond_or_uncond and len(cond_or_uncond) * n == out.shape[0]:
            i = cond_or_uncond.index(1)
            entry.uncond_rows = out[i * n:(i + 1) * n]

    def after_shallow(self, entry, outputs: dict, origin):
        if entry.removed is None:
            entry.removed, entry.reason, entry.origin = outputs["removed"], outputs["reason"], origin
        self.status(outputs)

    def status(self, outputs: dict):
        step = self.current.index if self.current is not None else None
        self._statuses.send(step, outputs["reason"], outputs["share"])

    def _collect(self):
        for index, ((cosine,),) in self._jumps.ready():
            if cosine < JUMP:
                self.jump = max(self.jump, index)
        got = False
        skip = self.current.index if self.current is not None else None
        for step, (reasons, shares) in self._statuses.ready(skip=skip):
            got = True
            self.read = True
            self.noisy = self.noisy or any(s > NOISY for s in shares)
            failed = any(not (r <= 0) for r in reasons)
            if step is not None and failed:
                self._bad.add(step)
            if step is not None and step == self._status_step:
                self.blocked = self.blocked or failed
            else:
                self._status_step, self.blocked = step, failed
        if got and not self.blocked and not self._statuses.pending:
            self._probe_at, self._probe_gap, self._probe_step = 0, 1, None

    def add_check(self, entry, full, checked, age: int):
        if self.check is None or self.check[0] is not entry:
            self.check = (entry, age, [], [])
        self.check[2].append(full)
        self.check[3].append(checked)

    def finish(self, output, x=None, sigma=None, eps: bool = False):
        self.measured = False
        entry, self.current = self.current, None
        check, self.check = self.check, None
        if entry is None:
            return None
        if tuple(output.shape) != entry.shape or (entry.x is None and (eps or x is None or sigma is None)):
            self.history.clear()
            return None
        if entry.x is None:
            # No UNet call of the step was on the whole image (tiled diffusion sends tiles): the denoiser's own x and
            # sigma, and the fit in PyTorch until a step shows fresh noise (2-call ancestral/churn samplers add noise
            # after step 0's second call, so stopping at the first read misses them)
            _store_x_sigma(entry, x, sigma)
            if not self.noisy:
                self._measure(entry)
        if eps:
            entry.denoised = entry.x - entry.sigma.reshape(-1, 1, 1, 1) * output.float()
        else:
            # Copied: LCM's sampler adds its noise to the denoised value in place
            entry.denoised = _f32(output)
        self.history.append(entry)
        if check is None or check[0] is not entry:
            return None
        return self._error(entry, torch.cat(check[2]), torch.cat(check[3])), check[1]

    def _measure(self, entry):
        columns = []
        for m, p in enumerate(reversed(self.history), 1):
            uncond = p.uncond_value(self.sampling) if m <= UNCOND else None
            columns += [p.x, p.denoised] + ([uncond] if uncond is not None else [])
        if not columns:
            return
        noise = _residual(entry.x, columns)
        excess = ((noise * noise).mean((1, 2, 3)) - FLOOR * (entry.x * entry.x).mean((1, 2, 3))).clamp_min(0)
        share = excess / entry.sigma ** 2
        reason = torch.where(_white(noise) | (share <= NOISY), 0.0, 2.0)
        self.status({"reason": reason, "share": share})
        self.measured = True

    @contextlib.contextmanager
    def park(self):
        dev = self.device
        self._jumps.wait()
        self._statuses.wait()
        self._constants.clear()
        moved = []

        def _move_cpu(obj, attr):
            t = getattr(obj, attr, None)
            if isinstance(t, torch.Tensor) and t.is_cuda:
                setattr(obj, attr, t.cpu())
                moved.append((obj, attr))

        for entry in (*self.history, self.current):
            if entry is not None:
                for attr in Entry.__slots__:
                    _move_cpu(entry, attr)
        last_keys = [k for k, t in list(self._last.items()) if isinstance(t, torch.Tensor) and t.is_cuda]
        for k in last_keys:
            self._last[k] = self._last[k].cpu()
        ok = False
        try:
            yield
            ok = True
        finally:
            if ok:
                for obj, attr in moved:
                    t = getattr(obj, attr, None)
                    if isinstance(t, torch.Tensor):
                        setattr(obj, attr, t.to(dev))
                for k in last_keys:
                    if isinstance(self._last.get(k), torch.Tensor):
                        self._last[k] = self._last[k].to(dev)

    def release(self):
        self.history.clear()
        self.current = self.check = None
        self._last.clear()
        self._constants.clear()
        self._statuses.clear()
        self._jumps.clear()

    def _error(self, entry, full, checked):
        # A check's error in the denoiser's output, relative to it. How the output depends on each block of UNet rows
        # comes from a least-squares fit of the output on the blocks' denoised values, per image: CFG's 1 - s and s, and
        # for other guidance (APG, sliding window guidance) its local weights. linalg.solve_ex skips the error check, so
        # nothing here waits for the GPU.
        n = entry.shape[0]
        k = full.shape[0] // n
        sigma, x = entry.sigma.repeat(k), entry.x.repeat(k, 1, 1, 1)
        blocks = self.sampling.calculate_denoised(sigma, full.float(), x).reshape(k, n, -1).permute(1, 2, 0)
        diff = self.sampling.calculate_denoised(sigma, checked.float(), x).reshape(k, n, -1).permute(1, 2, 0) - blocks
        output = entry.denoised.reshape(n, -1, 1)
        b64 = blocks.double()
        del blocks
        bt = b64.transpose(1, 2)
        gram = bt @ b64
        rhs = bt @ output.double()
        del b64, bt
        ridge = 1e-12 * gram.diagonal(dim1=1, dim2=2).sum(1).clamp_min(1e-30).reshape(n, 1, 1) * torch.eye(k, dtype=gram.dtype, device=gram.device)
        weights = torch.linalg.solve_ex(gram + ridge, rhs)[0].float()
        error = diff @ weights
        return (error.norm() / output.norm().clamp_min(1e-30)).float()
