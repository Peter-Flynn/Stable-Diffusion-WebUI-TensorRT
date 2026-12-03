# Speed Hacks (UNet): DeepCache with error-bounded shallow waiting and fresh.py noise removal.
import bisect
import math

import torch

from . import compat
from .common import Readback, tensor_version

BRANCH = 0  # shallow engine = input blocks 0..BRANCH and output blocks from deep_block(BRANCH) on
INTERVAL = 3
WARMUP = 0.15
TAIL = 0.05
QUALITY = 0.8
MIN_STEPS = 12
PARTIAL_MIN_STEPS = 6
CHECKS = 4
FAR = 2
STALE = 8
MOVED = 0.01
AGE_EXPONENT = 0.5


def tolerance(quality: float) -> float:
    if quality >= 1:
        return 0.0
    if quality <= 0:
        return math.inf
    return 1.5 * ((1 - quality) / quality) ** (2 / 3)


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


def sigma_position(levels: list, sigma, step: int, index: int) -> int:
    t = torch.as_tensor(sigma)
    sig = float(t) if t.numel() == 1 else float(t.max())
    # Sigmas recomputed from log sigma (DPM++ SDE, RES) differ from the schedule's by FP32 rounding.
    return max(bisect.bisect_right(levels, -sig * (1 - 1e-4)) - 1, step + 1 if index else 0)


def deep_block(unet, branch: int = BRANCH) -> int:
    return len(unet.input_blocks) - 1 - branch


def _embedding(unet, x, timesteps, y):
    emb = unet.time_embed(compat.timestep_embedding(timesteps, unet.model_channels, repeat_only=False).to(x.dtype))
    if unet.num_classes is not None:
        emb = emb + unet.label_emb(y)
    return emb


# full_forward and shallow_forward mirror reForge/Neo's UNetModel._forward (without patches/ControlNet).
def full_forward(unet, x, timesteps, context, y=None, branch: int = BRANCH):
    options = {"original_shape": list(x.shape), "transformer_index": 0}
    emb = _embedding(unet, x, timesteps, y)
    hs, h = [], x
    for module in unet.input_blocks:
        h = compat.forward_block(module, h, emb, context, options)
        hs.append(h)
    if unet.middle_block is not None:
        h = compat.forward_block(unet.middle_block, h, emb, context, options)
    deep, at = None, deep_block(unet, branch)
    for i, module in enumerate(unet.output_blocks):
        if i == at:
            deep = h
        h = torch.cat([h, hs.pop()], dim=1)
        h = compat.forward_block(module, h, emb, context, options, hs[-1].shape if hs else None)
    return unet.out(h.type(x.dtype)), deep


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
    return {**shapes, "deep": [[b, channels, h // scale, w // scale] for b, _, h, w in shapes["sample"]]}


class Schedule:
    def __init__(self, warmup: float = WARMUP, tail: float = TAIL, quality: float = QUALITY):
        self.warmup, self.tail, self.quality = warmup, tail, quality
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
        self.deep = {}  # (slot, key) -> [deep, index, [[prompt_tensor, norm], ...], last_used_index]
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
        self._readback.clear()

    def begin(self, index: int, total, steps, step, sigma):
        self.index, self.slot = index, 0
        self._collect()
        self._follow(index, step)
        self._levels, self.idle, self.done = window_state(
            self.warmup, self.tail, MIN_STEPS, self.sigmas, self._levels, index, total, steps, step, self.done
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
        start, end = window_bounds(self.warmup, self.tail, self._levels, total, steps)
        if self._levels is not None:
            position = sigma_position(self._levels, sigma, step, index)
            fallback_per = None
        else:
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
        return True, "check" if 0 < self.tolerance < math.inf and self._first(index) and self._check_due(index) else None

    def mark_probed(self):
        if self.index is None or (self.per is not None and self._first(self.index)):
            self._probed = True
        self._probed_at = self.index

    def _check_due(self, index) -> bool:
        gap = index - self._checked_at
        if gap < CHECKS * self.per:
            return False
        far = self.latest is not None and drift(self.latest, INTERVAL) > FAR * self.tolerance
        return not far or gap >= 3 * CHECKS * self.per

    def _wait(self, age: int) -> bool:
        if age < INTERVAL or self.tolerance == math.inf:
            return True
        return self.tolerance > 0 and self.latest is not None and drift(self.latest, age) <= self.tolerance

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
            prev = self._moved.get(where)
            if prev is None or prev[1] != origin:  # two in-flight shallow calls on the same origin report one move
                if prev is not None and self.index - prev[0] <= STALE:
                    self.volatile.add(where)
                self._moved[where] = (self.index, origin)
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
        if self.region and not realign and self._wait(age):
            if off_phase:
                self._missed[where] = self._missed.get(where, 0) + 1
            self.shallow_calls += 1
            return slot, kept[0], kept[1], None, None
        if realign:
            self._missed.pop(where, None)
        self.full_calls += 1
        kind = None if (realign and age < 2) else self.kind
        return slot, None, None, (kept[0], kept[1]) if kind else None, kind

    def compare(self, slot: int, key: tuple, prompt: tuple):
        # For a shallow call: how far the prompt (its tensors: context and SDXL's y) moved from the one its deep feature
        # saw, which callbacks can change without the scheduled prompts changing. Read like checks; a move past MOVED
        # drops the deep feature.
        kept = self.deep.get((slot, key))
        if kept is None:
            return
        moved = None
        if len(prompt) != len(kept[2]):
            self.deep.pop((slot, key), None)
            return
        for t, reference in zip(prompt, kept[2]):
            r = reference[0]
            if (t is None) != (r is None):
                self.deep.pop((slot, key), None)
                return
            if t is not None and r is not None:
                if t.shape != r.shape or t.device != r.device:
                    self.deep.pop((slot, key), None)
                    return
                t_ver = tensor_version(t)
                if (
                    t_ver is not None
                    and reference[2] is not None
                    and t_ver == reference[2]
                    and t.device == r.device
                    and t.dtype == r.dtype
                    and t.shape == r.shape
                    and t.stride() == r.stride()
                    and t.data_ptr() == r.data_ptr()
                ):
                    continue
                if reference[1] is None:
                    reference[1] = r.float().norm().clamp_min(1e-30)
                m = torch.dist(t.float(), r.float()) / reference[1]
                moved = m if moved is None else torch.maximum(moved, m)
        if moved is not None:
            self._readback.send(("move", (slot, key), kept[1]), moved)

    def ran_full(self):
        # A call the schedule gave a deep feature that the runtime ran in full instead
        self.shallow_calls -= 1
        self.full_calls += 1

    def keep(self, slot: int, key: tuple, deep, prompt: tuple):
        if (slot, key) not in self.volatile:
            self.deep[(slot, key)] = [deep, self.index, [[t, None, tensor_version(t)] for t in prompt], self.index]

    def release(self):
        self.deep.clear()
        self._missed.clear()
        self._readback.clear()
