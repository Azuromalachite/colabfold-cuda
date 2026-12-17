#!/usr/bin/env bash
# Exhaust the half inputs in both packed lanes using the production device functions.
set -euo pipefail
cd "$(dirname "$0")/../.."
d=$(mktemp -d)
trap 'rm -rf "$d"' EXIT
cat >"$d/check.cu" <<'CU'
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#define FL90_DEVI __device__ __forceinline__
FL90_DEVI uint32_t asU32(__half2 h) { return *reinterpret_cast<uint32_t*>(&h); }
FL90_DEVI __half2 asH2(uint32_t x) { return *reinterpret_cast<__half2*>(&x); }
CU
sed -n '/^__device__ __forceinline__ uint32_t ex2h2(uint32_t x)/,/^}/p' \
  af3/src/flash.cuh >>"$d/check.cu"
sed -n '/^template <int Lift>/,/^template <int N, bool IS_FIRST/{ /^template <int N, bool IS_FIRST/!p; }' \
  af3/src/flashpv90.cuh >>"$d/check.cu"
sed -n '/^FL90_DEVI uint32_t expTokenPacked(/,/^}/p' af3/src/tok90.cuh >>"$d/check.cu"
cat >>"$d/check.cu" <<'CU'
__global__ void test(unsigned* res) {
  unsigned i = blockDim.x * blockIdx.x + threadIdx.x;
  uint32_t bits = i | ((65535 - i) << 16);
  res[8*i] = expPVLift<0>(bits);
  res[8*i+1] = expPVLinear(bits);
  // Only legal companions participate in the unmasked packed shift.
  auto legal = [](unsigned h) { return h <= 0x4800 || (h >= 0x8000 && h <= 0xfc00); };
  unsigned j = 65535 - i;
  res[8*i+2] = expTokenPacked((legal(i) ? i : 0x4800u) | ((legal(j) ? j : 0xfc00u) << 16));
  res[8*i+3] = ex2h2(bits);
  // Replace nonfinite companions so every tested pair is legal.
  auto finiteBits = [](unsigned h) { return (h & 0x7c00u) == 0x7c00u ? 0u : h; };
  const __half2 peaks = asH2(finiteBits(i) | (finiteBits(j) << 16));
  const __half2 threshold = __hadd2(peaks, __float2half2_rn(7.f));
  // Check each lane directly wherever legal. Also force both lanes to
  // recenter as they would if another row triggered the warp guard.
  const unsigned recenter = __hgt2_mask(__habs2(threshold), __float2half2_rn(1024.f));
  const __half2 centered = __hsub2(peaks, threshold);
  const __half2 zero = __float2half2_rn(0.f);
  const uint32_t t = asU32(threshold) & ~recenter;
  const uint32_t x = (asU32(peaks) & ~recenter) | (asU32(centered) & recenter);
  res[8*i+4] = foldedPV(x, foldedBias(asH2(t)));
  res[8*i+5] = foldedPV(t, foldedBias(asH2(t)));
  res[8*i+6] = foldedPV(asU32(centered), foldedBias(zero));
  res[8*i+7] = foldedPV(0, foldedBias(zero));
}
// Each warp tests one threshold in both lanes. The first thread then
// forces recentering for every thread, including the measured thread.
__global__ void origins(float* dst) {
  unsigned i = blockIdx.x;
  if ((i & 0x7c00u) == 0x7c00u) return;
  __half2 t = asH2(i | (i << 16));
  float2 direct = originPV(t);
  if (!threadIdx.x) t = __float2half2_rn(-2048.f);
  float2 recentered = originPV(t);
  if (threadIdx.x == 1) {
    dst[4*i] = direct.x;
    dst[4*i+1] = direct.y;
    dst[4*i+2] = recentered.x;
    dst[4*i+3] = recentered.y;
  }
}
int main() {
  unsigned* res;
  if (cudaMallocManaged(&res, 65536 * 12 * sizeof(unsigned))) return 1;
  test<<<256, 256>>>(res);
  origins<<<65536, 32>>>(reinterpret_cast<float*>(res + 65536 * 8));
  if (cudaDeviceSynchronize()) return 2;
  return fwrite(res, sizeof(unsigned), 65536 * 12, stdout) == 65536 * 12 ? 0 : 3;
}
CU
nvcc -arch=sm_90a -O1 -std=c++17 --use_fast_math "$d/check.cu" -o "$d/check"
if [[ -n ${CHAIN_LOCK:-} ]]; then
  flock "$CHAIN_LOCK" "$d/check" >"$d/results"
else
  "$d/check" >"$d/results"
fi
python3 - "$d/results" <<'PY'
import math
import struct
import sys
from pathlib import Path

data = Path(sys.argv[1]).read_bytes()
values = list(struct.iter_unpack('<16e', data[:65536*32]))
origins = list(struct.iter_unpack('<4f', data[65536*32:]))
if len(values) != 65536 or len(origins) != 65536:
    raise SystemExit('Incomplete GPU results')
inputs = [struct.unpack('<e', i.to_bytes(2, 'little'))[0] for i in range(65536)]
# Native MUFU may round differently from exp2 followed by a half conversion.
# Establish the observed cutoff before considering saturation for a lookup.
negative = range(0x8000, 0xfc01)
native = [values[i][6] for i in negative]
if any(values[i][6] != values[65535-i][7] for i in negative):
    raise SystemExit('Native exponential lanes disagree')
if native != sorted(native, reverse=True) or native[0] != 1 or native[0xce80-0x8000] != 0 or native[-1] != 0:
    raise SystemExit('Unexpected native exponential range or nonzero tail below -26')
zero = negative[native.index(0)]
print(f'native last positive at {inputs[zero-1]}, zero from {inputs[zero]} through -inf')
for j, (name, upper, peak) in enumerate([('unscaled', 0, 0.984375), ('triangle', 0, 15.75), ('token', 8, 7424)]):
    out = {}
    for i, x in enumerate(inputs):
        if x <= upper:
            y = values[i][2*j]
            if not math.isfinite(y) or y != values[65535-i][2*j+1]:
                raise SystemExit(f'{name} invalid or inconsistent lanes at {x}')
            if name == 'token':
                # FMA in units of the least half subnormal. Round to nearest even.
                bits = round(max(0, 64 * x + 0x4f4)) << 4
                if y != inputs[bits] or 8 * y > 65504:
                    raise SystemExit(f'Unexpected packed token result at {x}')
            out[x] = y
    ordered = [out[x] for x in sorted(out)]
    if ordered[0] != 0 or ordered[-1] != peak or ordered != sorted(ordered):
        raise SystemExit(f'{name} invalid range or decreasing output')
    mass = 1399 * out[-15] / (out[-4] + 1399 * out[-15])
    if not math.isclose(mass, 1399 / 3447 if j else 0, abs_tol=1e-6):
        raise SystemExit(f'{name} unexpected tail mass {mass}')
    last_zero = max(x for x, y in out.items() if not y)
    print(f'{name} last zero {last_zero}, synthetic tail mass {mass:.8f}')

# Binary64 represents each intermediate exactly before half rounding.
def half(x):
    return struct.unpack('<e', struct.pack('<e', x))[0]


def folded(score, threshold):
    bias = half((772 - 32 * threshold) * 2.**-24)
    code = round(max(0, 32 * score + bias * 2.**24))
    if not 0 < code < 992:
        raise SystemExit(f'Invalid folded code {code} at {score}, threshold {threshold}')
    return inputs[code << 5]


count = 0
for i, peak in enumerate(inputs):
    if not math.isfinite(peak):
        continue
    threshold = half(peak + 7)
    centered = (folded(half(peak - threshold), 0), folded(0, 0))
    direct = centered if abs(threshold) > 1024 else (folded(peak, threshold), folded(threshold, threshold))
    expected = direct + centered
    if values[i][8::2] != expected or values[65535-i][9::2] != expected:
        raise SystemExit(f'Folded peak or threshold mismatch at {peak}')
    count += 1
print(f'folded triangle matched {count} finite peaks and thresholds in both lanes')

for i, t in enumerate(inputs):
    if not math.isfinite(t):
        continue
    b = half((772 - 32*t) * 2.**-24)
    direct = t if abs(t) > 1024 else 24.125 - 524288*b
    if origins[i] != (direct, direct, t, t):
        raise SystemExit(f'Wrong packed origin at {t}: {origins[i]}')

# A sibling can trigger or clear the warp guard with this row unchanged.
# Both scale factors exceed one. Clamping either exponent to zero loses mass.
for t, entering, expected in ((-1017., True, 0.125), (-1016.5, False, 0.375)):
    plain, _, centered, _ = origins[inputs.index(t)]
    change = plain - centered if entering else centered - plain
    if change != expected:
        raise SystemExit(f'Wrong cross-mode scale exponent {change} at {t}')

# WARP's finite 600-key example. The first two groups use the first
# threshold. The third refreshes it. Isolate the scale from MMA rounding.
old, new = -1016.5, -1009.
delta = origins[inputs.index(old)][0] - origins[inputs.index(new)][0]
first = 128*folded(-1023.5, old) + 256*folded(-1016.5, old)
last = 216*folded(-1016., new)
share = last / (first * 2.**delta + last)
if delta != -8 or abs(share - 0.528440367) > 1e-8:
    raise SystemExit(f'Unexpected scale exponent {delta} or final share {share}')
print(f'checked {count} finite origins and forced recentering, final ideal share {share:.6%}')
PY
