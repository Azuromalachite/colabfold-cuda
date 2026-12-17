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
  res[4*i] = expPVLift<0>(bits);
  res[4*i+1] = expPVLinear(bits);
  // Only legal companions participate in the unmasked packed shift.
  auto legal = [](unsigned h) { return h <= 0x4800 || (h >= 0x8000 && h <= 0xfc00); };
  unsigned j = 65535 - i;
  res[4*i+2] = expTokenPacked((legal(i) ? i : 0x4800u) | ((legal(j) ? j : 0xfc00u) << 16));
  res[4*i+3] = ex2h2(bits);
}
int main() {
  unsigned* res;
  if (cudaMallocManaged(&res, 65536 * 4 * sizeof(unsigned))) return 1;
  test<<<256, 256>>>(res);
  if (cudaDeviceSynchronize()) return 2;
  return fwrite(res, sizeof(unsigned), 65536 * 4, stdout) == 65536 * 4 ? 0 : 3;
}
CU
nvcc -arch=sm_90a -O1 -std=c++17 --use_fast_math "$d/check.cu" -o "$d/check"
"$d/check" >"$d/results"
python3 - "$d/results" <<'PY'
import math
import struct
import sys
from pathlib import Path

values = list(struct.iter_unpack('<8e', Path(sys.argv[1]).read_bytes()))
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
PY
