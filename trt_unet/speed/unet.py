# Speed Hacks (UNet): DeepCache with error-bounded shallow waiting and fresh.py noise removal.
import bisect
import math

import torch

from .. import compat
from ..common import Readback, tensor_version

BRANCH = 1  # shallow engine = input blocks 0..BRANCH and output blocks from deep_block(BRANCH) on
INTERVAL = 3
WARMUP = 0.15
TAIL = 0.05
QUALITY = 0.8
QUALITY_MAX = 1.2
MIN_STEPS = 12
PARTIAL_MIN_STEPS = 6
CHECKS = 4
FAR = 2
STALE = 8
MOVED = 0.01
AGE_EXPONENT = 0.5


HIGH_QUALITY_START = 0.8
HIGH_QUALITY_TOLERANCE = 0.22  # Calibrated on SDXL (WAI + Base): visually identical to Automatic at 1.11-1.24x
HIGH_QUALITY_WARMUP = 0.25     # Protects early lighting formation while keeping q=1.0 fast
HIGH_QUALITY_CHECKS = 2


def tolerance(quality: float) -> float:
    q = min(1.0, float(quality))
    if q <= 0:
        return math.inf
    if q <= HIGH_QUALITY_START:
        return 1.5 * ((1 - q) / q) ** (2 / 3)
    base = 1.5 * ((1 - HIGH_QUALITY_START) / HIGH_QUALITY_START) ** (2 / 3)
    t = (q - HIGH_QUALITY_START) / (1.0 - HIGH_QUALITY_START)
    return base + (HIGH_QUALITY_TOLERANCE - base) * t


def min_interval(quality: float) -> int:
    q = min(1.0, float(quality))
    if q <= 0.0:
        return 6
    if q < 0.35:
        return 4
    if q < 0.78:
        return INTERVAL
    if q <= 0.85:
        return 2
    return 1


def quality_warmup(quality: float) -> float:
    # Protects SDXL's early high-sigma global lighting regime (steps 0..4-5) from BRANCH=1 shallow drift at q >= 0.40.
    q = min(1.0, float(quality))
    if q <= 0.15:
        return 0.0
    if q < 0.50:
        t = (q - 0.15) / 0.35
        return 0.15 + (0.25 - 0.15) * t
    if q < 0.78:
        return 0.25
    if q <= 0.85:
        return 0.30
    t = (q - 0.85) / 0.15
    return 0.30 + (HIGH_QUALITY_WARMUP - 0.30) * t


def max_log_sigma_span(quality: float) -> float:
    # Caps Δlog(σ) across consecutive shallow steps so steep/short schedules (e.g. 12-step Exponential, 0.565/step) never stripe at q >= 0.75.
    q = min(1.0, float(quality))
    if q <= 0:
        return math.inf
    if q <= 0.50:
        t = q / 0.50
        return 1.60 + (0.85 - 1.60) * t
    if q <= HIGH_QUALITY_START:
        t = (q - 0.50) / (HIGH_QUALITY_START - 0.50)
        return 0.85 + (0.54 - 0.85) * t
    return 0.54


def drift(check: tuple, age: int) -> float:
    error, checked = check
    return sum(error * (a / checked) ** AGE_EXPONENT for a in range(1, age + 1))


def window_bounds(warmup: float, tail: float, levels, total, steps) -> tuple:
    if levels is not None:
        n = len(levels) - 1
        return round(warmup * n), n - max(1, round(tail * n))
    per = max(1, total // steps)
    return round(warmup * total), total - max(per, round(tail * total))


def window_state(warmup: float, tail: float, min_steps: int, sigmas, levels, index: int, total, steps, step, done: bool) -> tuple:
    if levels is None and sigmas is not None and steps and len(sigmas) > steps:
        levels = [-v for v in sigmas[-(steps + 1):]]  # img2img / Hires. fix samples the schedule's last steps
    full_steps = (len(sigmas) - 1) if (sigmas is not None and steps and len(sigmas) > steps + 1) else steps
    min_needed = PARTIAL_MIN_STEPS if (full_steps and steps and full_steps > steps and full_steps >= min_steps) else min_steps
    idle = not total or not steps or steps < min_needed
    if not idle:
        start, end = window_bounds(warmup, tail, levels, total, steps)
        pos = (step + 1 if index else 0) if levels is not None else index
        if start >= end:
            idle = True
        elif pos >= end:
            done = True
    return levels, idle, done


def _sigma_float(sigma) -> float:
    if isinstance(sigma, (int, float)):
        return float(sigma)
    t = torch.as_tensor(sigma)
    return float(t) if t.numel() == 1 else float(t.max())


def sigma_position(levels: list, sigma, step: int, index: int) -> int:
    sig = _sigma_float(sigma)
    # Sigmas recomputed from log sigma (DPM++ SDE, RES) differ from the schedule's by FP32 rounding.
    return max(bisect.bisect_right(levels, -sig * (1 - 1e-4)) - 1, step + 1 if index else 0)


def deep_block(unet, branch: int = BRANCH) -> int:
    return len(unet.input_blocks) - 1 - branch


def control_input_indices(unet) -> tuple:
    # T2I-Adapter injects into specific encoder blocks (all other input slots are None in ControlNet/T2I-Adapter):
    # 3-level UNets (SDXL/SSD-1B/Mugen, 9 input blocks): (3, 5, 8); 4-level UNets (SD1.5/2.x/Refiner, 12 blocks): (2, 5, 8, 11).
    n = len(getattr(unet, "input_blocks", ()))
    if n == 9:
        return (3, 5, 8)
    if n == 12:
        return (2, 5, 8, 11)
    return ()


def _embedding(unet, x, timesteps, y):
    emb = unet.time_embed(compat.timestep_embedding(timesteps, unet.model_channels, repeat_only=False).to(x.dtype))
    if unet.num_classes is not None:
        emb = emb + unet.label_emb(y)
    return emb


# full_forward and shallow_forward mirror reForge/Neo's UNetModel._forward (full_forward optionally adds ControlNet/T2I residuals or probes slots).
def full_forward(unet, x, timesteps, context, y=None, branch: int = BRANCH, ctrl_in: dict = None, ctrl_mid=None, ctrl_out: dict = None, slots_out: list = None):
    in_indices = set(control_input_indices(unet)) if slots_out is not None else ()
    base_h = int(x.shape[2]) if slots_out is not None else 0
    options = {"original_shape": list(x.shape), "transformer_index": 0}
    emb = _embedding(unet, x, timesteps, y)
    hs, h = [], x
    for idx, module in enumerate(unet.input_blocks):
        h = compat.forward_block(module, h, emb, context, options)
        if slots_out is not None and idx in in_indices:
            slots_out.append({"name": f"ctrl_in_{idx}", "kind": "input", "index": int(idx), "channels": int(h.shape[1]), "scale": max(1, base_h // int(h.shape[2]))})
        if ctrl_in is not None and idx in ctrl_in:
            h = h + ctrl_in[idx]
        hs.append(h)
    if unet.middle_block is not None:
        h = compat.forward_block(unet.middle_block, h, emb, context, options)
    if slots_out is not None:
        slots_out.append({"name": "ctrl_mid", "kind": "middle", "index": 0, "channels": int(h.shape[1]), "scale": max(1, base_h // int(h.shape[2]))})
    if ctrl_mid is not None:
        h = h + ctrl_mid
    deep, at = None, deep_block(unet, branch)
    for i, module in enumerate(unet.output_blocks):
        if i == at:
            deep = h
        hsp = hs.pop()
        if slots_out is not None:
            slots_out.append({"name": f"ctrl_out_{i}", "kind": "output", "index": int(i), "channels": int(hsp.shape[1]), "scale": max(1, base_h // int(hsp.shape[2]))})
        if ctrl_out is not None and i in ctrl_out:
            hsp = hsp + ctrl_out[i]
        h = torch.cat([h, hsp], dim=1)
        h = compat.forward_block(module, h, emb, context, options, hs[-1].shape if hs else None)
    return (None if slots_out is not None else unet.out(h.type(x.dtype))), deep


def probe_control_slots(unet, x, timesteps, context, y=None, branch: int = BRANCH) -> tuple:
    # Single trace pass returning (deep, ctrl_slots) where each slot describes an additive residual input
    # {"name", "kind", "index", "channels", "scale"} matching Forge Neo / reForge apply_control LIFO order.
    slots = []
    _, deep = full_forward(unet, x, timesteps, context, y, branch=branch, slots_out=slots)
    return deep, slots


def control_slots_from_unet(unet) -> list:
    # Pure metadata derivation for UNets (used when engine_shapes is called without probe_control_slots output).
    if unet is None or not hasattr(unet, "input_blocks") or not hasattr(unet, "output_blocks"):
        return []
    in_indices = set(control_input_indices(unet))
    model_ch = int(getattr(unet, "model_channels", 320))
    ch_mult = list(getattr(unet, "channel_mult", (1, 2, 4)))
    raw_res = getattr(unet, "num_res_blocks", 2)
    num_res = list(raw_res) if isinstance(raw_res, (list, tuple)) else [int(raw_res)] * len(ch_mult)
    if len(num_res) != len(ch_mult):
        return []
    # Mirror OpenAI UNetModel / IntegratedUNet2DConditionModel block channel/scale progression.
    hs_meta = [(model_ch, 1)]  # input_blocks[0]: conv_in
    scale = 1
    for level, mult in enumerate(ch_mult):
        ch = model_ch * int(mult)
        for _ in range(int(num_res[level])):
            hs_meta.append((ch, scale))
        if level != len(ch_mult) - 1:
            scale *= 2
            hs_meta.append((ch, scale))
    if len(hs_meta) != len(unet.input_blocks) or len(hs_meta) != len(unet.output_blocks):
        return []
    slots = []
    for idx, (ch, sc) in enumerate(hs_meta):
        if idx in in_indices:
            slots.append({"name": f"ctrl_in_{idx}", "kind": "input", "index": idx, "channels": ch, "scale": sc})
    mid_ch, mid_sc = hs_meta[-1]
    slots.append({"name": "ctrl_mid", "kind": "middle", "index": 0, "channels": mid_ch, "scale": mid_sc})
    for i, (ch, sc) in enumerate(reversed(hs_meta)):
        slots.append({"name": f"ctrl_out_{i}", "kind": "output", "index": i, "channels": ch, "scale": sc})
    return slots


def shallow_forward(unet, x, timesteps, context, y, deep, branch: int = BRANCH):
    options = {"original_shape": list(x.shape), "transformer_index": 0}
    emb = _embedding(unet, x, timesteps, y)
    hs, h = [], x
    for module in unet.input_blocks[: branch + 1]:
        h = compat.forward_block(module, h, emb, context, options)
        hs.append(h)
    h = deep
    for module in unet.output_blocks[deep_block(unet, branch):]:
        h = torch.cat([h, hs.pop()], dim=1)
        h = compat.forward_block(module, h, emb, context, options, hs[-1].shape if hs else None)
    return unet.out(h.type(x.dtype))


def shallow_shapes(shapes: dict, deep: dict) -> dict:
    scale, channels = deep["scale"], deep["channels"]
    base = {k: v for k, v in shapes.items() if not k.startswith("ctrl_")}
    return {**base, "deep": [[b, channels, h // scale, w // scale] for b, _, h, w in shapes["sample"]]}


class Schedule:
    def __init__(self, warmup: float = WARMUP, tail: float = TAIL, quality: float = QUALITY):
        self.warmup, self.tail, self.quality = warmup, tail, quality
        self._eff_warmup = max(warmup, quality_warmup(quality)) if warmup > 0.0 else 0.0
        self._min_interval = min_interval(quality)
        self._max_log_span = max_log_sigma_span(quality)
        self._cur_log_sigma = None
        self.tolerance = tolerance(quality)
        self.index = None
        self.region = self.idle = self.done = False
        self.kind = None  # "check", "probe", or None
        self._undecided = None
        self.sigmas = None
        self._levels = None  # negated schedule sigmas (ascending) once known
        self._probed = False
        self._probed_at = None
        self._checked_at = -math.inf
        self._step = self._start = self._anchor = self.per = None
        self.slot = 0
        self.deep = {}  # (slot, key) -> [deep, index, [[prompt_tensor, norm, version], ...], last_used_index, log_sigma]
        self.shallow_calls = self.full_calls = 0
        self.latest = None  # (error, age)
        self.checks = []  # (index, age, error)
        self._readback = Readback()
        self._moved = {}
        self.volatile = set()
        self._missed = {}

    @property
    def active(self) -> bool:
        return not self.idle and not self.done

    def reset_weights(self):
        self.deep.clear()
        self._missed.clear()
        self._moved.clear()
        self.latest = None
        self._checked_at = -math.inf
        self._readback.clear()

    def begin(self, index: int, total, steps, step, sigma):
        self.index, self.slot = index, 0
        self._cur_log_sigma = None
        if self.quality > 1.0 + 1e-6:
            self.idle, self.region, self.kind, self._undecided = True, False, None, None
            return
        self._collect()
        self._follow(index, step)
        self._levels, self.idle, self.done = window_state(
            self._eff_warmup, self.tail, MIN_STEPS, self.sigmas, self._levels, index, total, steps, step, self.done
        )
        self.region, self.kind = False, None
        self._undecided = None if self.idle or self.done else (total, steps, step, sigma)
        if self.done:
            self.deep.clear()
            self._missed.clear()
        else:
            for k in [k for k, kept in self.deep.items() if index - kept[3] > STALE]:
                del self.deep[k]
                self._missed.pop(k, None)

    def _follow(self, index, step):
        if self._step is None:
            self._step, self._start = step, index
        elif step != self._step:
            self._step = step
            if self._anchor is not None and index - 1 > self._anchor:
                self.per = index - 1 - self._anchor
            self._anchor = index - 1
            if not self._probed and self._probed_at is not None:
                if self._probed_at == self._anchor or (self.per is not None and self._first(self._probed_at)):
                    self._probed = True
                else:
                    self._probed_at = None
        elif not self._probed and self._probed_at is not None and self._anchor is not None and self._probed_at > self._anchor:
            self._probed_at = None

    def _first(self, index) -> bool:
        return self.per is not None and (index - self._anchor) % self.per == 0

    def _probe_turn(self, index, fallback_per=None) -> bool:
        if self.per is not None:
            return self._first(index)
        if self._anchor is not None and self._start is not None and self._anchor > self._start:
            return index - self._anchor >= self._anchor - self._start
        return fallback_per is None or fallback_per <= 1 or (index - (self._start or 0)) % fallback_per == 0

    def _probed_ok(self, index) -> bool:
        return self._probed or (self._probed_at is not None and self._anchor is None and index - self._probed_at >= 4)

    def can_probe(self) -> bool:
        return self.index is not None and self._probe_turn(self.index)

    def step_known(self) -> bool:
        if self._start is None or self.index is None:
            return False
        return (self._anchor is not None and self._anchor > self._start) or self.index - self._start > 4

    def _decide(self, index, total, steps, step, sigma) -> tuple:
        start, end = window_bounds(self._eff_warmup, self.tail, self._levels, total, steps)
        if self._levels is not None:
            position = sigma_position(self._levels, sigma, step, index)
            if 0 <= position < len(self._levels) and -self._levels[position] > 0:
                self._cur_log_sigma = math.log(max(-self._levels[position], 1e-6))
            fallback_per = None
        else:
            if sigma is not None:
                sig_val = _sigma_float(sigma)
                if sig_val > 0:
                    self._cur_log_sigma = math.log(max(sig_val, 1e-6))
            position, fallback_per = index, max(1, total // steps)
        region = start <= position < end
        # Probe on a step's first call before/at start: multi-call ancestral/churn samplers add no noise on later calls.
        if 2 <= start and not self._probed_ok(index) and (region or position == start - 1):
            region, probe = False, self._probed_at is None and self._probe_turn(index, fallback_per)
        else:
            probe = False
        if probe:
            return False, "probe"
        if not region:
            return False, None
        return True, "check" if self.tolerance < math.inf and self._first(index) and self._check_due(index) else None

    def mark_probed(self):
        if self.index is None or (self.per is not None and self._first(self.index)):
            self._probed = True
        self._probed_at = self.index

    def _check_due(self, index) -> bool:
        gap = index - self._checked_at
        cadence = HIGH_QUALITY_CHECKS if self._min_interval <= 1 else CHECKS
        if gap < cadence * self.per:
            return False
        if self._min_interval <= 1:
            return True
        far = self.latest is not None and drift(self.latest, self._min_interval) > FAR * self.tolerance
        return not far or gap >= 3 * cadence * self.per

    def _wait(self, age: int) -> bool:
        if age < self._min_interval or self.tolerance == math.inf:
            return True
        return self.latest is not None and drift(self.latest, age) <= self.tolerance

    def checked(self, error, age: int):
        self._checked_at = self.index
        self._missed.clear()
        self._readback.send(("check", self.index, age), error)

    def _collect(self):
        for (kind, a, b), ((value,),) in self._readback.ready():
            if kind == "check":
                self.checks.append((a, b, value))
                self.latest = (value, b)
                continue
            where, origin = a, b
            if value <= MOVED:
                continue
            if is_volatile_move(self._moved, where, origin, self.index):
                self.volatile.add(where)
            kept = self.deep.get(where)
            if kept is not None and kept[1] == origin:
                del self.deep[where]
                self._missed.pop(where, None)

    def call(self, key: tuple) -> tuple:
        # (slot, deep feature or None, index of the call that computed it, (deep feature, index) that this checked or
        # probed full call replaces or None, "check"/"probe"/None)
        if self.index is None:
            self.full_calls += 1
            return None, None, None, None, None
        if self._undecided is not None:
            self.region, self.kind = self._decide(self.index, *self._undecided)
            self._undecided = None
        slot, self.slot = self.slot, self.slot + 1
        where = (slot, key)
        kept = self.deep.get(where)
        if kept is None or where in self.volatile:
            self.full_calls += 1
            return slot, None, None, None, None
        kept[3] = self.index
        age = self.index - kept[1]
        # On multi-call-per-step samplers, an out-of-phase kept[1] can phase-lock due full calls off _first(), starving
        # checks; re-align on a due first-of-step call at age >= 2, or after 2 consecutive age-1 misses.
        off_phase = self.kind == "check" and self.per > 1 and not self._first(kept[1])
        realign = off_phase and (age >= 2 or self._missed.get(where, 0) >= 2)
        span_ok = (
            self._max_log_span == math.inf
            or self._cur_log_sigma is None
            or kept[4] is None
            or abs(kept[4] - self._cur_log_sigma) <= self._max_log_span
        )
        if self.region and not realign and span_ok and self._wait(age):
            if off_phase:
                self._missed[where] = self._missed.get(where, 0) + 1
            self.shallow_calls += 1
            return slot, kept[0], kept[1], None, None
        if realign:
            self._missed.pop(where, None)
        self.full_calls += 1
        kind = None if (realign and age < 2) else self.kind
        return slot, None, None, (kept[0], kept[1]) if kind else None, kind

    def compare(self, slot: int, key: tuple, prompt: tuple) -> bool:
        # For a shallow call: compare prompt tensors (context, SDXL y, extra channels) against the cached deep feature.
        # Synchronous mismatches drop the entry immediately and return False so the caller runs full; async distance
        # checks drop it on readback past MOVED.
        where = (slot, key)
        kept = self.deep.get(where)
        if kept is None:
            return False
        moved = None
        if len(prompt) != len(kept[2]):
            self.deep.pop(where, None)
            self._missed.pop(where, None)
            return False
        for t, reference in zip(prompt, kept[2]):
            r = reference[0]
            if (t is None) != (r is None):
                self.deep.pop(where, None)
                self._missed.pop(where, None)
                return False
            if t is not None and r is not None:
                status, dist, reference[1] = prompt_diff(t, r, reference[1], reference[2])
                if status == "changed":
                    self.deep.pop(where, None)
                    self._missed.pop(where, None)
                    return False
                if status == "check":
                    moved = dist if moved is None else torch.maximum(moved, dist)
        if moved is not None:
            self._readback.send(("move", where, kept[1]), moved)
        return True

    def ran_full(self):
        self.shallow_calls -= 1
        self.full_calls += 1

    def keep(self, slot: int, key: tuple, deep, prompt: tuple):
        if (slot, key) not in self.volatile:
            self.deep[(slot, key)] = [deep, self.index, [[t, None, tensor_version(t)] for t in prompt], self.index, self._cur_log_sigma]

    def release(self):
        self.deep.clear()
        self._missed.clear()
        self._readback.clear()
        self._undecided = None


def prompt_diff(t: torch.Tensor, ref: torch.Tensor, ref_norm, ref_ver) -> tuple:
    # Returns (status, distance_or_None, ref_norm): catches in-place mutations via _version and short-circuits
    # immutable inference-tensor aliases without allocating FP32 copies on GPU.
    if t.shape != ref.shape or t.device != ref.device:
        return "changed", None, ref_norm
    if t.dtype == ref.dtype and t.stride() == ref.stride() and t.data_ptr() == ref.data_ptr():
        if ref_ver is not None:
            return ("same" if tensor_version(t) == ref_ver else "changed"), None, ref_norm
        return "same", None, ref_norm
    rf = ref.float()
    if ref_norm is None:
        ref_norm = rf.norm().clamp_min(1e-30)
    return "check", torch.dist(t.float(), rf) / ref_norm, ref_norm


def is_volatile_move(moved: dict, key, origin: int, index) -> bool:
    prev = moved.get(key)
    if prev is not None and prev[1] == origin:
        return False
    volatile = prev is not None and index is not None and index - prev[0] <= STALE
    moved[key] = (index, origin)
    return volatile
