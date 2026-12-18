"""Audit a proposed two-instruction packed exponential. Run with Python and NumPy.

The opt-in triangle path uses shifted_range(integer=True) with a ceil peak, offset 7,
bias 1536 and a four-bit shift. Other routines reproduce prior experiments.
For each half peak h in the earlier scheme, the threshold t is half(h + offset).
Compute b = half((bias + 32*offset - 32*t) / 2**24) once per update.
Each score x maps to half(max(0, x / 2**19 + b)) followed by a five-bit
left shift on the packed pair. Binary64 is exact before each rounding.
The raw-peak SHL4 check uses 64 instead of 32 and forms the bias
from the unshifted peak. Both checks model one peak update and exclude
later accumulator rounding.
"""
import numpy as np


def half(x):
    return x.astype(np.float16).astype(np.float64)


def encode(x, b, shift=5):
    # Return the whole shifted low lane to detect a carry into its neighbor.
    h = np.maximum(0., x * (1024 >> shift) * 2.**-24 + b).astype(np.float16)
    shifted = h.view(np.uint16).astype(np.uint32) << shift
    return shifted, shifted.astype(np.uint16).view(np.float16).astype(np.float64)


def check(peaks, offset, bias, tails):
    threshold = half(peaks + offset)
    b = half((bias + 32 * offset - 32 * threshold) * 2.**-24)
    # The unshifted code increases monotonically up to the threshold.
    bits, cap = encode(threshold, b)
    _, top = encode(peaks, b)
    print(f"offset={offset:g} bias={bias:#x} peaks=[{peaks.min():g},{peaks.max():g}] "
          f"max_shifted={int(bits.max()):#x} sign={np.count_nonzero(bits & 0x8000)} "
          f"spill={np.count_nonzero(bits >> 16)} zero_peak={np.count_nonzero(top == 0)}")
    if not tails:
        return
    if np.any(bits >= 0x7c00) or np.any(top <= 0):
        raise ValueError("Invalid weight in sampled range")
    # One peak and 1,399 equal tails. Round the score before computing
    # either probability. Sample offsets, exhaust peaks in the given range.
    worst = (-1.,)
    for step in range(-19 * 64, 0):
        score = half(peaks + step / 64)
        _, weight = encode(score, b)
        actual = 1399 * weight / (top + 1399 * weight)
        expected = 1399 / (np.exp2(peaks - score) + 1399)
        err = np.abs(actual - expected)
        i = err.argmax()
        if err[i] > worst[0]:
            worst = (err[i], peaks[i], score[i])
    print(f"  largest sampled tail mass error {100*worst[0]:.5f} percentage points "
          f"at peak={worst[1]:g}, tail={worst[2]:g}, max weight={cap.max():g}")


def shifted_range(peaks, length=1400, first=64, *, integer=False):
    """Enumerate finite half anchors for one unchanged shifted threshold.

    The first tile can repeat its maximum. Later tiles can repeat the
    threshold without triggering a refresh. A sibling lane can force
    recentering on any tile, so maximize over both encodings separately.
    This checks the ideal denominator only. A changed threshold, MMA
    rounding and the value-weighted numerator need separate checks.
    """
    if not 0 < first <= length:
        raise ValueError("Invalid first tile")
    shift, base, limit = (4, 1536, 2024) if integer else (5, 772, 1024)
    threshold = half((np.ceil(peaks) if integer else peaks) + 7.)
    units = base - (1024 >> shift) * threshold
    bias = half(units * 2.**-24)
    direct = np.abs(threshold) <= limit
    centered = np.full_like(peaks, base * 2.**-24)
    if integer and not np.all(bias[direct] * 2.**24 == units[direct]):
        raise ValueError("Rounded integer bias")

    def maximum(score):
        bits, weight = encode(np.where(direct, score, 0.), np.where(direct, bias, centered), shift)
        alt_bits, alt = encode(half(score - threshold), centered, shift)
        invalid = (bits >= 0x7c00) | (weight <= 0)
        if np.any(direct & invalid) or np.any((alt_bits >= 0x7c00) | (alt <= 0)):
            raise ValueError(f"Invalid guarded SHL{shift} weight")
        return np.where(direct, np.maximum(weight, alt), alt)

    total = (first * maximum(peaks) + (length - first) * maximum(threshold)) / 16
    i = total.argmax()
    print(f"guarded SHL{shift} anchors={len(peaks)} length={length} first={first} "
          f"peak={peaks[i]:g} threshold={threshold[i]:g} ideal_sum={total[i]:g}")
    return float(total[i])


def raw_range(peaks, offset, *, clamp=False):
    """Check SHL4 with a raw peak and recentering outside [-1024, 1024]."""
    threshold = half(peaks + offset)
    recenter = np.where(np.abs(peaks) > 1024, peaks, 0.)
    b = half((1214 - 64 * (peaks - recenter)) * 2.**-24)
    limit = half(threshold - recenter)
    if clamp:
        # Recentered lanes update on any increase of the raw peak.
        limit = np.where(recenter != 0, 0., limit)
    bits, cap = encode(limit, b, 4)
    _, top = encode(peaks - recenter, b, 4)
    invalid = (bits >= 0x7c00) | (top <= 0)
    print(f"raw SHL4 offset={offset:g} clamp={clamp} peak_count={len(peaks)} "
          f"max_shifted={int(bits.max()):#x} invalid={invalid.sum()} "
          f"max_valid_weight={cap[~invalid].max():g}")
    if invalid.any():
        i = np.argmin(np.where(invalid, np.abs(peaks), np.inf))
        print(f"  witness peak={peaks[i]:g} threshold={threshold[i]:g} bits={int(bits[i]):#x}")
    return int(invalid.sum())


if __name__ == "__main__":
    values = np.arange(65536, dtype=np.uint16).view(np.float16).astype(np.float64)
    finite = values[np.isfinite(values)]
    for first in (1, 32, 64):
        if shifted_range(finite, first=first, integer=True) != 44800:
            raise ValueError("Unexpected integer denominator")
    # WARP's 64-key witness and the unsafe 32-key counterexample.
    if shifted_range(finite) != 64152 or shifted_range(finite, first=32) != 65676:
        raise ValueError("Unexpected fixed-threshold denominator")
    for offset, bias in ((8.5, 0x1df), (7., 0x224)):
        check(finite, offset, bias, False)
        check(finite[(finite >= -500) & (finite <= 1000)], offset, bias, True)
    for offset in (4.5, 8.5):
        raw_range(finite, offset)
        if raw_range(finite, offset, clamp=True):
            raise ValueError("Invalid weight after clamping recentered thresholds")
