// nvcc -arch=sm_90a -std=c++17 --use_fast_math dev/probes/exp2_pair.cu -o /tmp/exp2_pair
// flock /tmp/cf-lock /tmp/exp2_pair
// Check every half encoding <= 8, including masked -infinity. The reference
// rounds a double exponential to half. Count signed zeros separately.
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#define CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
  fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(e)); exit(2); } } while (0)

struct Coeff { float cubic, quadratic, linear; };

__host__ __device__ Coeff candidate(int index) {
  if (index == -3) return {0.f, 0.2410888671875f, 0.70361328125f};
  if (index == -2) return {0.0546875f, 0.241943359375f, 0.693359375f};
  if (index < 0) return {0.05550411f, 0.24022651f, 0.69314718f};
  return {(1792 + (index & 127)) * 0x1p-15f, (1950 + ((index >> 7) & 63)) * 0x1p-13f,
          (1417 + (index >> 13)) * 0x1p-11f};
}

__device__ uint32_t bits(__half2 x) {
  return __half_as_ushort(x.x) | (uint32_t(__half_as_ushort(x.y)) << 16);
}

__device__ __half2 lanes(uint32_t x) {
  return __halves2half2(__ushort_as_half(x), __ushort_as_half(x >> 16));
}

// Opus 8ddb0da9. The low bits of 1566 + x encode round(x) + 30.
// Split the scale into two normal factors so the final product can be subnormal.
template <bool square, bool quadratic> __device__ uint32_t polynomial(uint32_t x, Coeff c) {
  if constexpr (quadratic) {
    // flash90.cuh ex2h2Quadratic. Seven powers of two of headroom at x=8.
    const __half2 h = __hmax2(lanes(x), __float2half2_rn(-22.f));
    const __half2 magic = __float2half2_rn(1046.f);
    const __half2 z = __hadd2(h, magic);
    const __half2 f = __hsub2(h, __hsub2(z, magic));
    __half2 p = __hfma2(f, __float2half2_rn(c.quadratic), __float2half2_rn(c.linear));
    p = __hfma2(f, p, __float2half2_rn(1.f));
    return bits(__hmul2(lanes(bits(p) + (bits(z) << 10) - 0x3D903C00u), __float2half2_rn(0x1p-7f)));
  }
  const __half2 h = __hmax2(lanes(x), __float2half2_rn(-26.f));
  if constexpr (square) {
    // flash90.cuh ex2h2Root. The scale of exp2(x/2) is always normal.
    const __half2 halfScale = __float2half2_rn(0.5f);
    const __half2 magic = __float2half2_rn(1039.f);
    const __half2 z = __hfma2(h, halfScale, magic);
    const __half2 f = __hfma2(h, halfScale, __hsub2(magic, z));
    const uint32_t e = (bits(z) << 10) & 0x7C007C00u;
    __half2 p = __hfma2(f, __float2half2_rn(c.cubic), __float2half2_rn(c.quadratic));
    p = __hfma2(f, p, __float2half2_rn(c.linear));
    p = __hfma2(f, p, __float2half2_rn(1.f));
    const __half2 root = lanes(bits(p) + e - 0x3C003C00u);
    return bits(__hmul2(root, root));
  }
  const __half2 magic = __float2half2_rn(1566.f);
  const __half2 z = __hadd2(h, magic);
  const __half2 f = __hsub2(h, __hsub2(z, magic));
  const uint32_t e1 = (bits(z) << 9) & 0x7C007C00u;
  const uint32_t e2 = ((bits(z) + 0x00010001u) << 9) & 0x7C007C00u;
  __half2 p = __hfma2(f, __float2half2_rn(c.cubic), __float2half2_rn(c.quadratic));
  p = __hfma2(f, p, __float2half2_rn(c.linear));
  p = __hfma2(f, p, __float2half2_rn(1.f));
  return bits(__hmul2(lanes(bits(p) + e1 - 0x3C003C00u), lanes(e2)));
}

struct Stats {
  unsigned tested, changed, hwError, polyError, worstHw, worstRef, badLane;
};

template <bool square = false, bool quadratic = false> __global__ void evaluate(Stats *output, bool search) {
  const Coeff c = candidate(quadratic ? -3 : square ? -2 : search ? int(blockIdx.x) : -1);
  Stats local = {};
  for (unsigned i = threadIdx.x; i < 65536; i += blockDim.x) {
    const float x = __half2float(__ushort_as_half(i));
    if (!(x <= 8.f)) continue;
    const unsigned ref = __half_as_ushort(__double2half(exp2(double(x))));
    const unsigned a = i | ((i ^ 0x007f) << 16);
    unsigned hw;
    asm("ex2.approx.f16x2 %0, %1;" : "=r"(hw) : "r"(a));
    hw &= 65535;
    const unsigned y = polynomial<square, quadratic>(a, c) & 65535;
    const unsigned swapped = polynomial<square, quadratic>((i << 16) | 0xfc00, c);
    ++local.tested;
    local.changed += y != hw;
    local.hwError += hw != ref;
    local.polyError += y != ref;
    local.worstHw = max(local.worstHw, unsigned(abs(int(y) - int(hw))));
    local.worstRef = max(local.worstRef, unsigned(abs(int(y) - int(ref))));
    local.badLane += swapped != (y << 16);
  }
  Stats &s = output[blockIdx.x];
  atomicAdd(&s.tested, local.tested);
  atomicAdd(&s.changed, local.changed);
  atomicAdd(&s.hwError, local.hwError);
  atomicAdd(&s.polyError, local.polyError);
  atomicMax(&s.worstHw, local.worstHw);
  atomicMax(&s.worstRef, local.worstRef);
  atomicAdd(&s.badLane, local.badLane);
}

void report(int index, Stats s) {
  Coeff c = candidate(index);
  printf("cubic %.12g quadratic %.12g linear %.12g  n=%u laneErrors=%u "
         "vsHardware=%u maxULP=%u  vsDoubleRoundedToHalf hardware=%u polynomial=%u maxPolyULP=%u\n",
         c.cubic, c.quadratic, c.linear, s.tested, s.badLane, s.changed, s.worstHw,
         s.hwError, s.polyError, s.worstRef);
}

int main() {
  constexpr int count = 128 * 64 * 8;
  Stats *results;
  CHECK(cudaMallocManaged(&results, (count + 3) * sizeof(Stats)));
  CHECK(cudaMemset(results, 0, (count + 3) * sizeof(Stats)));
  evaluate<false, true><<<1, 256>>>(results + count + 2, false);
  CHECK(cudaGetLastError());
  evaluate<true><<<1, 256>>>(results + count + 1, false);
  CHECK(cudaGetLastError());
  evaluate<<<1, 256>>>(results + count, false);
  CHECK(cudaGetLastError());
  evaluate<<<count, 256>>>(results, true);
  CHECK(cudaGetLastError());
  CHECK(cudaDeviceSynchronize());
  const Stats quad = results[count + 2];
  printf("scaled quadratic ");
  report(-3, quad);
  const Stats root = results[count + 1];
  printf("square ");
  report(-2, root);
  report(-1, results[count]);
  int best = -1;
  for (int i = 0; i < count; ++i) {
    const Stats &s = results[i];
    if (s.tested != 50178 || s.badLane || s.worstHw > 1 || s.worstRef > 1) continue;
    if (best < 0 || s.polyError < results[best].polyError) best = i;
  }
  if (best >= 0) report(best, results[best]);
  CHECK(cudaFree(results));
  if (quad.tested != 50178 || quad.badLane || quad.worstRef > 4 || quad.worstHw > 4) return 1;
  return best < 0 || root.tested != 50178 || root.badLane || root.worstRef > 2 || root.worstHw > 2;
}
