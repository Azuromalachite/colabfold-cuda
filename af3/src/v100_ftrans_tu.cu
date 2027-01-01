// v100_ftrans_tu.cu - Standalone Volta (sm_70) Zero-Shuffle 8-Warp 2-CTA/SM SwiGLU Transition.
// Reuses ftWeightsM8's existing W1aT/W1bT/W2T layout (0 extra weight memory, 0 extra scratch).
// Zero env vars, zero raw exits, 0 B stack frame / 0 B spills, capture-safe, exact stock sigmH.
#ifndef LF_TLS
#define LF_TLS thread_local
#endif
#include "v100_ftrans.h"

#if LF_V100_FTRANS

#include <cstdint>

namespace v100_ftrans {
namespace {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
// Exact stock Volta sigmH expression (common.cuh:4216, preserves NaN/Inf).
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
template <class PT> __device__ __forceinline__ void load8(const PT* p, float (&v)[8]);
template <> __device__ __forceinline__ void load8<__nv_bfloat16>(const __nv_bfloat16* p, float (&v)[8]) {
  uint4 raw = *reinterpret_cast<const uint4*>(p);
  const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    float2 f = __bfloat1622float2(b2[k]);
    v[2 * k] = f.x;
    v[2 * k + 1] = f.y;
  }
}
template <> __device__ __forceinline__ void load8<float>(const float* p, float (&v)[8]) {
  float4 f0 = *reinterpret_cast<const float4*>(p);
  float4 f1 = *reinterpret_cast<const float4*>(p + 4);
  v[0] = f0.x; v[1] = f0.y; v[2] = f0.z; v[3] = f0.w;
  v[4] = f1.x; v[5] = f1.y; v[6] = f1.z; v[7] = f1.w;
}
template <class PT> __device__ __forceinline__ void addStore8(PT* p, const half* ah, const float* b2);
template <> __device__ __forceinline__ void addStore8<__nv_bfloat16>(__nv_bfloat16* p, const half* ah, const float* b2) {
  uint4 pv = *reinterpret_cast<const uint4*>(p);
  __nv_bfloat162* pb = reinterpret_cast<__nv_bfloat162*>(&pv);
  const half2* h2 = reinterpret_cast<const half2*>(ah);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    float2 pf = __bfloat1622float2(pb[k]);
    float2 af = __half22float2(h2[k]);
    pf.x += af.x + (b2 ? b2[2 * k] : 0.f);
    pf.y += af.y + (b2 ? b2[2 * k + 1] : 0.f);
    pb[k] = __float22bfloat162_rn(pf);
  }
  *reinterpret_cast<uint4*>(p) = pv;
}
template <> __device__ __forceinline__ void addStore8<float>(float* p, const half* ah, const float* b2) {
  float4 f0 = *reinterpret_cast<const float4*>(p);
  float4 f1 = *reinterpret_cast<const float4*>(p + 4);
  const half2* h2 = reinterpret_cast<const half2*>(ah);
  float2 a0 = __half22float2(h2[0]), a1 = __half22float2(h2[1]);
  float2 a2 = __half22float2(h2[2]), a3 = __half22float2(h2[3]);
  f0.x += a0.x + (b2 ? b2[0] : 0.f); f0.y += a0.y + (b2 ? b2[1] : 0.f);
  f0.z += a1.x + (b2 ? b2[2] : 0.f); f0.w += a1.y + (b2 ? b2[3] : 0.f);
  f1.x += a2.x + (b2 ? b2[4] : 0.f); f1.y += a2.y + (b2 ? b2[5] : 0.f);
  f1.z += a3.x + (b2 ? b2[6] : 0.f); f1.w += a3.y + (b2 ? b2[7] : 0.f);
  *reinterpret_cast<float4*>(p)     = f0;
  *reinterpret_cast<float4*>(p + 4) = f1;
}
#endif

// Exact fusedTransitionK8 replacement (C=128, WARPS=8, R=128 rows/CTA, NC=16, 2 CTAs/SM = 16 warps/SM).
// SMEM: sX[128][136] (34,816 B) + sW1a(4,096) + sW1b(4,096) + sW2(4,096) = 47,104 B.
// sH[8][16][24] (6,144 B) aliases sW1a+sW1b (8,192 B) cleanly between barriers.
template <class PT>
__global__ void __launch_bounds__(256, 2) ftransOccSm70K(
    PT* __restrict__ x,
    const float* __restrict__ lnScale,
    const float* __restrict__ lnOffset,
    const half* __restrict__ W1aT,
    const half* __restrict__ W1bT,
    const half* __restrict__ W2T,
    size_t rows, int I,
    const float* __restrict__ b2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
  constexpr int C = 128, WARPS = 8, R = 16 * WARPS, LDX = C + 8, NC = 16, N2 = C / 16;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const size_t row0 = (size_t)blockIdx.x * (size_t)R;

  __shared__ __align__(16) half sX[R * LDX];
  __shared__ __align__(16) half sW1a[C * NC];
  __shared__ __align__(16) half sW1b[C * NC];
  __shared__ __align__(16) half sW2[NC * C];
  half* sH = sW1a;  // [8][16][24] = 6,144 B <= 8,192 B (sW1a + sW1b)

  // 1) Vectorized exact 2-pass LayerNorm -> sX (16 lanes/row, 8 cols/lane).
  {
    const int subRow = lane >> 4, c8 = (lane & 15) * 8;
    float sc[8], of[8];
    *reinterpret_cast<float4*>(sc)     = *reinterpret_cast<const float4*>(lnScale + c8);
    *reinterpret_cast<float4*>(sc + 4) = *reinterpret_cast<const float4*>(lnScale + c8 + 4);
    *reinterpret_cast<float4*>(of)     = *reinterpret_cast<const float4*>(lnOffset + c8);
    *reinterpret_cast<float4*>(of + 4) = *reinterpret_cast<const float4*>(lnOffset + c8 + 4);
    for (int rr = warp * 2 + subRow; rr < R; rr += WARPS * 2) {
      const size_t gr = row0 + (size_t)rr;
      float v[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      if (gr < rows) load8<PT>(x + gr * (size_t)C + c8, v);
      float s = 0.f;
#pragma unroll
      for (int k = 0; k < 8; ++k) s += v[k];
#pragma unroll
      for (int o = 8; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
      const float mean = s * (1.f / 128.f);
      float q = 0.f;
#pragma unroll
      for (int k = 0; k < 8; ++k) { const float d = v[k] - mean; q += d * d; }
#pragma unroll
      for (int o = 8; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
      const float inv = rsqrtf(q * (1.f / 128.f) + 1e-5f);
      alignas(16) half oh[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) oh[k] = __float2half_rn((v[k] - mean) * inv * sc[k] + of[k]);
      *reinterpret_cast<uint4*>(sX + rr * LDX + c8) = *reinterpret_cast<const uint4*>(oh);
    }
  }
  __syncthreads();

  const int arow = 8 * ((lane >> 2) & 1) + (lane & 3) + 4 * (lane >> 4);
  const int bcol = 8 * ((lane >> 3) & 1) + (lane & 3) + 4 * (lane >> 4);
  const half* Xw = sX + (warp * 16 + arow) * LDX;
  half* Hw = sH + warp * 16 * 24;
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
    __syncthreads();  // all warps finished reading sW1a/sW1b before sH alias writes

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
    __syncthreads();  // all warps finished reading sH/sW2 before next chunk loads
  }

  // Zero-shuffle residual RMW via sH[warp][16][24] (safe: loop exited after __syncthreads).
  const int pr = lane >> 1, c8 = (lane & 1) << 3;
  const size_t gr = row0 + (size_t)warp * 16u + (size_t)pr;
  for (int o = 0; o < N2; ++o) {
    storeH8ZeroShfl(Hw, 24, d8o[o]);
    __syncwarp();
    if (gr < rows) {
      addStore8<PT>(x + gr * (size_t)C + o * 16 + c8, Hw + pr * 24 + c8, b2 ? (b2 + o * 16 + c8) : nullptr);
    }
    __syncwarp();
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
  const bool ok = (attr.ptxVersion == 70 || attr.binaryVersion == 70) && attr.sharedSizeBytes >= 40960u;
  if (dev < MAX_DEVS) cached[dev] = ok ? 1 : -1;
  return ok;
}

}  // namespace

bool ready() { return readyT<__nv_bfloat16>() && readyT<float>(); }

template <class PT>
bool launch(float* x, const float* lnScale, const float* lnOffset,
            const half* W1aT, const half* W1bT, const half* W2T,
            size_t rows, int I, const float* b2,
            cudaStream_t stream) {
  if (!readyT<PT>()) return false;
  if (!x || !lnScale || !lnOffset || !W1aT || !W1bT || !W2T) return false;
  if (rows == 0u || I <= 0 || (I & 15) != 0) return false;
  if ((((uintptr_t)x | (uintptr_t)lnScale | (uintptr_t)lnOffset |
        (uintptr_t)W1aT | (uintptr_t)W1bT | (uintptr_t)W2T) & 15u) != 0u) return false;
  if (b2 && (((uintptr_t)b2) & 15u) != 0u) return false;
  constexpr size_t R = 128u;
  const size_t grid = (rows + R - 1u) / R;
  if (grid == 0u || grid > 0x7fffffffu) return false;
  ftransOccSm70K<PT><<<(unsigned)grid, 256, 0, stream>>>(
      reinterpret_cast<PT*>(x), lnScale, lnOffset, W1aT, W1bT, W2T, rows, I, b2);
  return true;
}

template bool launch<__nv_bfloat16>(float*, const float*, const float*,
                                    const half*, const half*, const half*,
                                    size_t, int, const float*, cudaStream_t);
template bool launch<float>(float*, const float*, const float*,
                            const half*, const half*, const half*,
                            size_t, int, const float*, cudaStream_t);

}  // namespace v100_ftrans

#endif  // LF_V100_FTRANS
