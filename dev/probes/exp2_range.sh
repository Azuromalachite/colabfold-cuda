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
  const __half2 threshold = __hadd2(h2ceil(peaks), __float2half2_rn(7.f));
  // Check each lane directly wherever legal. Also force both lanes to
  // recenter as they would if another row triggered the warp guard.
  const unsigned recenter = __hgt2_mask(__habs2(threshold), __float2half2_rn(2024.f));
  const __half2 centered = __hsub2(peaks, threshold);
  const __half2 zero = __float2half2_rn(0.f);
  const uint32_t t = asU32(threshold) & ~recenter;
  const uint32_t x = (asU32(peaks) & ~recenter) | (asU32(centered) & recenter);
  res[8*i+4] = foldedPV(x, foldedBias(asH2(t)));
  res[8*i+5] = foldedPV(t, foldedBias(asH2(t)));
  res[8*i+6] = foldedPV(asU32(centered), foldedBias(zero));
  res[8*i+7] = foldedPV(0, foldedBias(zero));
}
// Test every pair of integer gaps through 2048. Neighboring lanes must
// stay independent when only one multiplier underflows.
__global__ void scales(unsigned* bad) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= 2049 * 2049) return;
  const unsigned a = i / 2049, b = i % 2049;
  auto bits = [](unsigned gap) {
    if (gap > 24) return 0u;
    if (gap > 14) return 1u << (24 - gap);
    return (15 - gap) << 10;
  };
  const __half2 d = __floats2half2_rn(-float(a), -float(b));
  if (asU32(scalePV(d)) != (bits(a) | (bits(b) << 16))) atomicAdd(bad, 1u);
}
// Check the warp-wide choice when a sibling needs recentering.
__global__ void guard(unsigned* bad) {
  unsigned i = blockIdx.x;
  if ((i & 0x7c00u) == 0x7c00u) return;
  __half2 t = h2ceil(asH2(i | (i << 16)));
  bool direct = !recenterPV(t);
  bool expected = fabsf(__low2float(t)) <= 2024.f;
  if (direct != expected) atomicAdd(bad, 1u);
  if (!threadIdx.x) t = __float2half2_rn(-2048.f);
  if (!recenterPV(t)) atomicAdd(bad, 1u);
}
int main() {
  unsigned* res;
  if (cudaMallocManaged(&res, (65536 * 8 + 1) * sizeof(unsigned))) return 1;
  test<<<256, 256>>>(res);
  unsigned* bad = res + 65536 * 8;
  if (cudaMemset(bad, 0, sizeof(unsigned))) return 2;
  scales<<<(2049 * 2049 + 255) / 256, 256>>>(bad);
  guard<<<65536, 32>>>(bad);
  if (cudaDeviceSynchronize()) return 2;
  if (*bad) return 4;
  fprintf(stderr, "checked all 2049 x 2049 scale pairs and warp recentering\n");
  return fwrite(res, sizeof(unsigned), 65536 * 8, stdout) == 65536 * 8 ? 0 : 3;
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
values = list(struct.iter_unpack('<16e', data))
if len(values) != 65536:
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
    bias = half((1536 - 64 * threshold) * 2.**-24)
    code = round(max(0, 64 * score + bias * 2.**24))
    if not 0 < code <= 1536:
        raise SystemExit(f'Invalid folded code {code} at {score}, threshold {threshold}')
    return inputs[code << 4]


count = 0
for i, peak in enumerate(inputs):
    if not math.isfinite(peak):
        continue
    threshold = half(math.ceil(peak) + 7)
    centered = (folded(half(peak - threshold), 0), folded(0, 0))
    direct = centered if abs(threshold) > 2024 else (folded(peak, threshold), folded(threshold, threshold))
    expected = direct + centered
    if values[i][8::2] != expected or values[65535-i][9::2] != expected:
        raise SystemExit(f'Folded peak or threshold mismatch at {peak}')
    count += 1
print(f'folded triangle matched {count} finite peaks and thresholds in both lanes')

# WARP's finite 600-key example. The last score equals the new
# threshold, so the lazy update keeps all groups on one scale.
t = math.ceil(-1023.5) + 7
first = 128*folded(-1023.5, t) + 256*folded(-1016.5, t)
last = 216*folded(-1016., t)
share = last / (first + last)
if not math.isclose(share, 216/(128*1.5/256 + 256*0.75 + 216)):
    raise SystemExit(f'Unexpected final share {share}')
print(f'600-key example, final ideal share {share:.6%}')
PY
