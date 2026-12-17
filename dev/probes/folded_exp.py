"""Audit a proposed two-instruction packed exponential. Run with Python and NumPy.

For each half peak h, the lazy threshold t is half(h + offset).
Compute b = half((bias + 32*offset - 32*t) / 2**24) once per update.
Each score x maps to half(max(0, x / 2**19 + b)) followed by a five-bit
left shift on the packed pair. Binary64 is exact before each rounding.
This models one peak update. It excludes later accumulator rounding.
"""
import numpy as np


def half(x):
    return x.astype(np.float16).astype(np.float64)


def encode(x, b):
    # Return the whole shifted low lane to detect a carry into its neighbor.
    h = np.maximum(0., x * 2.**-19 + b).astype(np.float16)
    shifted = h.view(np.uint16).astype(np.uint32) << 5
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


if __name__ == "__main__":
    values = np.arange(65536, dtype=np.uint16).view(np.float16).astype(np.float64)
    finite = values[np.isfinite(values)]
    for offset, bias in ((8.5, 0x1df), (7., 0x224)):
        check(finite, offset, bias, False)
        check(finite[(finite >= -500) & (finite <= 1000)], offset, bias, True)
