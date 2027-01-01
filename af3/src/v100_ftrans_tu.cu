// CUBEANS2, sm_70 SwiGLU transition. Reuses the existing transposed weights.
#include "v100_ftrans.h"

#if LF_V100_FTRANS

#include "v100_ln128.cuh"

namespace v100_ftrans {
namespace {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
// Volta branch of sigmH in common.cuh.
__device__ __forceinline__ float sigmStock(float x) {
  return 1.f / (1.f + __expf(-x));
}
__device__ __forceinline__ void mmaM8N8K4(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
               : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void storeH8ZeroShfl(half* Yw, int LDY, const float (&d)[8]) {
  const int lane = threadIdx.x & 31;
  const int pr0 = 8 * ((lane >> 2) & 1) + (lane & 1) + 4 * (lane >> 4);
  const int pr2 = pr0 + 2;
  const int c0  = 8 * ((lane >> 3) & 1) + (lane & 2);
  *reinterpret_cast<half2*>(Yw + pr0 * LDY + c0)     = __floats2half2_rn(d[0], d[1]);
  *reinterpret_cast<half2*>(Yw + pr2 * LDY + c0)     = __floats2half2_rn(d[2], d[3]);
  *reinterpret_cast<half2*>(Yw + pr0 * LDY + c0 + 4) = __floats2half2_rn(d[4], d[5]);
  *reinterpret_cast<half2*>(Yw + pr2 * LDY + c0 + 4) = __floats2half2_rn(d[6], d[7]);
}
__device__ __forceinline__ void storeD8ZeroShfl(float* Yw, int LDY, int colOff, const float (&d)[8]) {
  const int lane = threadIdx.x & 31;
  const int pr0 = 8 * ((lane >> 2) & 1) + (lane & 1) + 4 * (lane >> 4);
  const int pr2 = pr0 + 2;
  const int c0  = colOff + 8 * ((lane >> 3) & 1) + (lane & 2);
  *reinterpret_cast<float2*>(Yw + pr0 * LDY + c0)     = make_float2(d[0], d[1]);
  *reinterpret_cast<float2*>(Yw + pr2 * LDY + c0)     = make_float2(d[2], d[3]);
  *reinterpret_cast<float2*>(Yw + pr0 * LDY + c0 + 4) = make_float2(d[4], d[5]);
  *reinterpret_cast<float2*>(Yw + pr2 * LDY + c0 + 4) = make_float2(d[6], d[7]);
}

__device__ __forceinline__ void add4(float* p, float4 d) {
  float4 v = *reinterpret_cast<const float4*>(p);
  v.x += d.x; v.y += d.y; v.z += d.z; v.w += d.w;
  *reinterpret_cast<float4*>(p) = v;
}
__device__ __forceinline__ void add4(__nv_bfloat16* p, float4 d) {
  uint2 raw = *reinterpret_cast<const uint2*>(p);
  auto* v = reinterpret_cast<__nv_bfloat162*>(&raw);
  const float2 a = __bfloat1622float2(v[0]), b = __bfloat1622float2(v[1]);
  v[0] = __floats2bfloat162_rn(a.x + d.x, a.y + d.y);
  v[1] = __floats2bfloat162_rn(b.x + d.z, b.y + d.w);
  *reinterpret_cast<uint2*>(p) = raw;
}
#endif

// W1a and W1b share one allocation. The half intermediate takes its place after the first MMA.
template <class PT>
__global__ void __launch_bounds__(256, 2) ftransOccSm70K(
    PT* __restrict__ x,
    const float* __restrict__ lnScale,
    const float* __restrict__ lnOffset,
    const half* __restrict__ W1aT,
    const half* __restrict__ W1bT,
    const half* __restrict__ W2T,
    size_t rows, int I) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
  constexpr int C = 128, WARPS = 8, R = 16 * WARPS, LDX = C + 8, NC = 16, N2 = C / 16;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const size_t row0 = (size_t)blockIdx.x * (size_t)R;

  __shared__ __align__(16) unsigned char sRows[R * LDX * sizeof(half)];
  __shared__ __align__(16) half sW1[2 * C * NC];
  __shared__ __align__(16) half sW2[NC * C];
  static_assert(WARPS * 16 * 24 <= 2 * C * NC, "all warp intermediates fit in W1");
  static_assert(sizeof(sRows) + sizeof(sW1) + sizeof(sW2) == 47104, "Volta transition staging");
  half* const sX = reinterpret_cast<half*>(sRows);
  half* const sW1a = sW1;
  half* const sW1b = sW1 + C * NC;
  v100_ln128::stage<R, WARPS, LDX>(x, [&](int r) {
    const size_t row = row0 + r;
    return row < rows ? row : SIZE_MAX;
  }, lnScale, lnOffset, sX, warp, lane);
  __syncthreads();

  const int arow = 8 * ((lane >> 2) & 1) + (lane & 3) + 4 * (lane >> 4);
  const int bcol = 8 * ((lane >> 3) & 1) + (lane & 3) + 4 * (lane >> 4);
  const half* Xw = sX + (warp * 16 + arow) * LDX;
  half* Hw = sW1 + warp * 16 * 24;
  const half* Hrow = Hw + arow * 24;

  float d8o[N2][8] = {};
  const int chunks = I / NC;

  for (int j = 0; j < chunks; ++j) {
    reinterpret_cast<uint4*>(sW1a)[tid] = reinterpret_cast<const uint4*>(W1aT + (size_t)j * C * NC)[tid];
    reinterpret_cast<uint4*>(sW1b)[tid] = reinterpret_cast<const uint4*>(W1bT + (size_t)j * C * NC)[tid];
    reinterpret_cast<uint4*>(sW2)[tid]  = reinterpret_cast<const uint4*>(W2T  + (size_t)j * NC * C)[tid];
    __syncthreads();

    float dg[8] = {}, du[8] = {};
#pragma unroll
    for (int k4 = 0; k4 < C / 4; ++k4) {
      const uint2 av = *reinterpret_cast<const uint2*>(Xw + 4 * k4);
      const uint2 bg = *reinterpret_cast<const uint2*>(sW1a + (k4 * NC + bcol) * 4);
      const uint2 bu = *reinterpret_cast<const uint2*>(sW1b + (k4 * NC + bcol) * 4);
      mmaM8N8K4(dg, av.x, av.y, bg.x, bg.y);
      mmaM8N8K4(du, av.x, av.y, bu.x, bu.y);
    }
    __syncthreads();  // read both W1 tiles before reusing their storage

#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float v = dg[k];
      dg[k] = v * sigmStock(v) * du[k];
    }
    storeH8ZeroShfl(Hw, 24, dg);
    __syncwarp();

#pragma unroll
    for (int k4 = 0; k4 < NC / 4; ++k4) {
      const uint2 pa = *reinterpret_cast<const uint2*>(Hrow + 4 * k4);
#pragma unroll
      for (int o = 0; o < N2; ++o) {
        const uint2 bv = *reinterpret_cast<const uint2*>(sW2 + (k4 * C + o * 16 + bcol) * 4);
        mmaM8N8K4(d8o[o], pa.x, pa.y, bv.x, bv.y);
      }
    }
    __syncthreads();  // finish the intermediate and W2 before the next chunk
  }

  // The last CTA barrier frees X. Reuse each warp's rows as 16 x 68 floats, as in fusedTransitionK8.
  constexpr int LDY = C / 2 + 4;
  static_assert(16 * LDY * sizeof(float) == 16 * LDX * sizeof(half), "per-warp residual tile");
  float* const Y = reinterpret_cast<float*>(sRows) + warp * 16 * LDY;
  const int r0 = lane / 16, c4 = (lane % 16) * 4;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
#pragma unroll
    for (int i = 0; i < N2 / 2; ++i) storeD8ZeroShfl(Y, LDY, i * 16, d8o[h * (N2 / 2) + i]);
    __syncwarp();
#pragma unroll
    for (int r = r0; r < 16; r += 2) {
      const size_t row = row0 + warp * 16 + r;
      if (row < rows) {
        const float4 d = *reinterpret_cast<const float4*>(Y + r * LDY + c4);
        add4(x + row * C + h * (C / 2) + c4, d);
      }
    }
    if (h == 0) __syncwarp();
  }
#endif
}

template <class PT>
bool readyT() {
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) { (void)cudaGetLastError(); return false; }
  static constexpr int MAX_DEVS = 32;
  static thread_local int cached[MAX_DEVS] = {};
  if (dev < MAX_DEVS && cached[dev] != 0) return cached[dev] > 0;
  int maj = 0, min = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    if (dev < MAX_DEVS) cached[dev] = -1;
    return false;
  }
  if (maj != 7 || min != 0) {
    if (dev < MAX_DEVS) cached[dev] = -1;
    return false;
  }
  cudaFuncAttributes attr{};
  if (cudaFuncGetAttributes(&attr, ftransOccSm70K<PT>) != cudaSuccess) {
    (void)cudaGetLastError();
    if (dev < MAX_DEVS) cached[dev] = -1;
    return false;
  }
  const bool ok = attr.ptxVersion == 70 && attr.sharedSizeBytes >= 47104u;
  if (dev < MAX_DEVS) cached[dev] = ok ? 1 : -1;
  return ok;
}

}  // namespace

bool ready() { return readyT<__nv_bfloat16>() && readyT<float>(); }

template <class PT>
bool launch(float* x, const float* lnScale, const float* lnOffset,
            const half* W1aT, const half* W1bT, const half* W2T,
            size_t rows, int I,
            cudaStream_t stream) {
  if (!readyT<PT>()) return false;
  if (!x || !lnScale || !lnOffset || !W1aT || !W1bT || !W2T) return false;
  if (rows == 0u || I <= 0 || (I & 15) != 0) return false;
  if ((((uintptr_t)x | (uintptr_t)lnScale | (uintptr_t)lnOffset |
        (uintptr_t)W1aT | (uintptr_t)W1bT | (uintptr_t)W2T) & 15u) != 0u) return false;
  constexpr size_t R = 128u;
  const size_t grid = (rows + R - 1u) / R;
  if (grid == 0u || grid > 0x7fffffffu) return false;
  ftransOccSm70K<PT><<<(unsigned)grid, 256, 0, stream>>>(
      reinterpret_cast<PT*>(x), lnScale, lnOffset, W1aT, W1bT, W2T, rows, I);
  return true;
}

template bool launch<__nv_bfloat16>(float*, const float*, const float*,
                                    const half*, const half*, const half*,
                                    size_t, int, cudaStream_t);
template bool launch<float>(float*, const float*, const float*,
                            const half*, const half*, const half*,
                            size_t, int, cudaStream_t);

}  // namespace v100_ftrans

#endif  // LF_V100_FTRANS
