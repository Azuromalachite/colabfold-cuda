// tri_quad_tu.cu - Standalone TU for Self-Certifying Exact-Weight (w_k = 1.0, zero mixing)
// Strided-k Quadrature Triangle Contraction (LF_TRI_QUAD=0, default OFF, --approx=2 --spatt, sm_80+).
//
// Formal Bean spec: af3/src/bean/tri_quad.bean
// Design guarantees:
//   - DEF0_KERNELS=0 when LF_TRI_QUAD=0 (all kernels gated behind #if LF_TRI_QUAD)
//   - 0 B static SMEM, 0 B stack/spills across sm_75..sm_90a x (-O1 --use_fast_math, -O3)
//   - Exact live-stride K coverage: kExact = (nLive + S - 1) / S covers 0, S, ..., (kExact-1)*S < nLive
//     with zero dropped tail tokens on short end chains / ligands and zero out-of-plane reads.
//   - Exact match between the 64-pixel self-certifying probe K set and the GEMM K set.
//   - Non-finite probe values force immediate dense fallback and set live-masked bitwise pvOvf.
//   - Strict jobGen + (np, nLive, C, outgoing) slot validation prevents stale capture/replay reuse.
#include "tri_quad.h"

#if LF_TRI_QUAD

#include <cublasLt.h>
#include <cmath>
#include <cstring>
#include <map>
#include <mutex>
#include <tuple>

namespace triquad {
namespace {

// ============================================================================
// 1. Coalesced 64-Pixel Stratified Exact-K Probe (OUTGOING: B_lt[c, i, k] * A_lt[c, j, k])
//    Dynamic SMEM: 5 * 128 * sizeof(float) + 5 * 4 * sizeof(float) = 2640 B (0 B static SMEM)
//    Accumulates exact k in [0, nLive) for S = 1, 2, 4, 8, 16 simultaneously!
// ============================================================================
__global__ void __launch_bounds__(128)
triQuadProbeOutK(const __nv_bfloat16* __restrict__ A_lt,
                 const __nv_bfloat16* __restrict__ B_lt,
                 float* __restrict__ pixErr,
                 unsigned* __restrict__ pvOvf,
                 int np, int nLive) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  const int pix = (int)blockIdx.x;  // 0..63
  const int pi = pix >> 3;
  const int pj = pix & 7;
  const int i = (nLive > 1) ? (int)(((long long)pi * (nLive - 1)) / 7) : 0;
  const int j = (nLive > 1) ? (int)(((long long)pj * (nLive - 1)) / 7) : 0;
  const int warp = (int)(threadIdx.x >> 5);
  const int lane = (int)(threadIdx.x & 31);
  const size_t plane = (size_t)np * (size_t)np;
  const int nFullVec = nLive >> 3;  // full 8-element uint4 chunks strictly < nLive
  const int tailK0 = nFullVec << 3;

  extern __shared__ float smem[];
  float* sh = smem;            // [5 * 128]
  float* wr = smem + 5 * 128;  // [5 * 4]

  for (int c = warp; c < 128; c += 4) {
    const __nv_bfloat16* rowB = B_lt + (size_t)c * plane + (size_t)i * (size_t)np;
    const __nv_bfloat16* rowA = A_lt + (size_t)c * plane + (size_t)j * (size_t)np;
    const uint4* pB = reinterpret_cast<const uint4*>(rowB);
    const uint4* pA = reinterpret_cast<const uint4*>(rowA);

    float s1 = 0.f, s2 = 0.f, s4 = 0.f, s8 = 0.f, s16 = 0.f;
    for (int v = lane; v < nFullVec; v += 32) {
      const uint4 vb = pB[v];
      const uint4 va = pA[v];
      const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&vb);
      const __nv_bfloat162* ha = reinterpret_cast<const __nv_bfloat162*>(&va);
      const float2 b0 = __bfloat1622float2(hb[0]), a0 = __bfloat1622float2(ha[0]);
      const float2 b1 = __bfloat1622float2(hb[1]), a1 = __bfloat1622float2(ha[1]);
      const float2 b2 = __bfloat1622float2(hb[2]), a2 = __bfloat1622float2(ha[2]);
      const float2 b3 = __bfloat1622float2(hb[3]), a3 = __bfloat1622float2(ha[3]);
      const float p0 = b0.x * a0.x, p1 = b0.y * a0.y;
      const float p2 = b1.x * a1.x, p3 = b1.y * a1.y;
      const float p4 = b2.x * a2.x, p5 = b2.y * a2.y;
      const float p6 = b3.x * a3.x, p7 = b3.y * a3.y;
      if ((v & 1) == 0) s16 += p0;
      s8 += p0;
      s4 += p0 + p4;
      s2 += p0 + p2 + p4 + p6;
      s1 += p0 + p1 + p2 + p3 + p4 + p5 + p6 + p7;
    }
    // Exact ragged tail k in [tailK0, nLive)
    if (lane < (nLive - tailK0)) {
      const int k = tailK0 + lane;
      const float p = __bfloat162float(rowB[k]) * __bfloat162float(rowA[k]);
      s1 += p;
      if ((k & 1) == 0) s2 += p;
      if ((k & 3) == 0) s4 += p;
      if ((k & 7) == 0) s8 += p;
      if ((k & 15) == 0) s16 += p;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      s1  += __shfl_xor_sync(0xffffffffu, s1, off);
      s2  += __shfl_xor_sync(0xffffffffu, s2, off);
      s4  += __shfl_xor_sync(0xffffffffu, s4, off);
      s8  += __shfl_xor_sync(0xffffffffu, s8, off);
      s16 += __shfl_xor_sync(0xffffffffu, s16, off);
    }
    if (lane == 0) {
      sh[0 * 128 + c] = s1;
      sh[1 * 128 + c] = s2;
      sh[2 * 128 + c] = s4;
      sh[3 * 128 + c] = s8;
      sh[4 * 128 + c] = s16;
    }
  }
  __syncthreads();

  const int c = (int)threadIdx.x;
  const float v0 = sh[0 * 128 + c];
  const float v1 = sh[1 * 128 + c];
  const float v2 = sh[2 * 128 + c];
  const float v3 = sh[3 * 128 + c];
  const float v4 = sh[4 * 128 + c];
  const bool badVal = !isfinite(v0) || !isfinite(v1) || !isfinite(v2) || !isfinite(v3) || !isfinite(v4);
  const unsigned badAny = __ballot_sync(0xffffffffu, badVal);
  if ((c & 31) == 0) wr[4 * 4 + (c >> 5)] = (badAny != 0u) ? 1.f : 0.f;
  __syncthreads();
  const bool anyBad = (wr[4 * 4 + 0] + wr[4 * 4 + 1] + wr[4 * 4 + 2] + wr[4 * 4 + 3]) > 0.f;
  if (anyBad) {
    if (c == 0) {
      if (pvOvf) atomicOr(pvOvf, 1u);
      pixErr[0 * 64 + pix] = INFINITY;
      pixErr[1 * 64 + pix] = INFINITY;
      pixErr[2 * 64 + pix] = INFINITY;
      pixErr[3 * 64 + pix] = INFINITY;
    }
    return;
  }

  bool normOvf = false;
  auto norm128 = [&](float val) -> float {
    float m = val;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) m += __shfl_xor_sync(0xffffffffu, m, off);
    if ((c & 31) == 0) wr[0 * 4 + (c >> 5)] = m;
    __syncthreads();
    const float mean = (wr[0] + wr[1] + wr[2] + wr[3]) * (1.0f / 128.0f);
    const float d = val - mean;
    float vv = d * d;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) vv += __shfl_xor_sync(0xffffffffu, vv, off);
    if ((c & 31) == 0) wr[1 * 4 + (c >> 5)] = vv;
    __syncthreads();
    const float varSum = wr[4] + wr[5] + wr[6] + wr[7];
    if (!isfinite(mean) || !isfinite(varSum)) {
      normOvf = true;
      return 0.f;
    }
    return d * rsqrtf(varSum * (1.0f / 128.0f) + 1e-5f);
  };

  const float n1  = norm128(v0);
  const float n2  = norm128(v1);
  const float n4  = norm128(v2);
  const float n8  = norm128(v3);
  const float n16 = norm128(v4);
  __syncthreads();  // Separate norm128(v4) reads of wr[4..7] from wr[0..19] reuse below
  if (normOvf) {
    if (c == 0) {
      if (pvOvf) atomicOr(pvOvf, 1u);
      pixErr[0 * 64 + pix] = INFINITY;
      pixErr[1 * 64 + pix] = INFINITY;
      pixErr[2 * 64 + pix] = INFINITY;
      pixErr[3 * 64 + pix] = INFINITY;
    }
    return;
  }
  float d2  = (n2 - n1) * (n2 - n1);
  float d4  = (n4 - n1) * (n4 - n1);
  float d8  = (n8 - n1) * (n8 - n1);
  float d16 = (n16 - n1) * (n16 - n1);
  float r2  = n1 * n1;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    d2  += __shfl_xor_sync(0xffffffffu, d2, off);
    d4  += __shfl_xor_sync(0xffffffffu, d4, off);
    d8  += __shfl_xor_sync(0xffffffffu, d8, off);
    d16 += __shfl_xor_sync(0xffffffffu, d16, off);
    r2  += __shfl_xor_sync(0xffffffffu, r2, off);
  }
  if ((c & 31) == 0) {
    const int w = c >> 5;
    wr[0 * 4 + w] = d2;
    wr[1 * 4 + w] = d4;
    wr[2 * 4 + w] = d8;
    wr[3 * 4 + w] = d16;
    wr[4 * 4 + w] = r2;
  }
  __syncthreads();
  if (c == 0) {
    const float sr = wr[16] + wr[17] + wr[18] + wr[19] + 1e-12f;
    pixErr[0 * 64 + pix] = sqrtf((wr[0]  + wr[1]  + wr[2]  + wr[3])  / sr);
    pixErr[1 * 64 + pix] = sqrtf((wr[4]  + wr[5]  + wr[6]  + wr[7])  / sr);
    pixErr[2 * 64 + pix] = sqrtf((wr[8]  + wr[9]  + wr[10] + wr[11]) / sr);
    pixErr[3 * 64 + pix] = sqrtf((wr[12] + wr[13] + wr[14] + wr[15]) / sr);
  }
#else
  (void)A_lt; (void)B_lt; (void)pixErr; (void)pvOvf; (void)np; (void)nLive;
#endif
}

// ============================================================================
// 2. Coalesced 64-Pixel Stratified Exact-K Probe (INCOMING: B_lt[c, k, i] * A_lt[c, k, j])
//    Accumulates exact k in [0, nLive) for S = 1, 2, 4, 8, 16!
// ============================================================================
__global__ void __launch_bounds__(128)
triQuadProbeInAccumK(const __nv_bfloat16* __restrict__ A_lt,
                     const __nv_bfloat16* __restrict__ B_lt,
                     float* __restrict__ scratch,
                     int np, int nLive) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  const int sp = (int)blockIdx.y;  // 0..3
  const int warp = (int)(threadIdx.x >> 5);
  const int lane = (int)(threadIdx.x & 31);
  const int c = (int)blockIdx.x * 4 + warp;
  if (c >= 128) return;

  // 4 stratified 16-pixel strips covering [0..15], (1/3, 2/3), (2/3, 1/3), and [nLive-16..nLive-1]!
  const int maxBase = (nLive > 16) ? (nLive - 16) : 0;
  const int p1 = ((nLive / 3) & ~7);
  const int p2 = (((2 * nLive) / 3) & ~7);
  const int i0 = (sp == 0) ? 0 : (sp == 1) ? p1 : (sp == 2) ? p2 : maxBase;
  const int j0 = (sp == 0) ? 0 : (sp == 1) ? p2 : (sp == 2) ? p1 : maxBase;

  const int pOff = lane & 15;
  const int kHalf = lane >> 4;
  const int ii = (i0 + pOff < nLive) ? (i0 + pOff) : (nLive - 1);
  const int jj = (j0 + pOff < nLive) ? (j0 + pOff) : (nLive - 1);

  const size_t plane = (size_t)np * (size_t)np;
  const __nv_bfloat16* Bc = B_lt + (size_t)c * plane;
  const __nv_bfloat16* Ac = A_lt + (size_t)c * plane;

  float s1 = 0.f, s2 = 0.f, s4 = 0.f, s8 = 0.f, s16 = 0.f;
  for (int k = kHalf; k < nLive; k += 2) {
    const float p = __bfloat162float(Bc[(size_t)k * (size_t)np + (size_t)ii]) *
                    __bfloat162float(Ac[(size_t)k * (size_t)np + (size_t)jj]);
    s1 += p;
    if (kHalf == 0) {
      s2 += p;
      if ((k & 3) == 0) s4 += p;
      if ((k & 7) == 0) s8 += p;
      if ((k & 15) == 0) s16 += p;
    }
  }
  s1 += __shfl_xor_sync(0xffffffffu, s1, 16);
  if (kHalf == 0) {
    float* dst = scratch + (size_t)(sp * 16 + pOff) * (5u * 128u);
    dst[0 * 128 + c] = s1;
    dst[1 * 128 + c] = s2;
    dst[2 * 128 + c] = s4;
    dst[3 * 128 + c] = s8;
    dst[4 * 128 + c] = s16;
  }
#else
  (void)A_lt; (void)B_lt; (void)scratch; (void)np; (void)nLive;
#endif
}

__global__ void __launch_bounds__(128)
triQuadProbeInNormK(const float* __restrict__ scratch,
                    float* __restrict__ pixErr,
                    unsigned* __restrict__ pvOvf) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  const int pix = (int)blockIdx.x;
  const int c = (int)threadIdx.x;
  const float* src = scratch + (size_t)pix * (5u * 128u);
  extern __shared__ float wr[];  // [5 * 4] = 80 B (0 B static SMEM)

  const float v0 = src[0 * 128 + c];
  const float v1 = src[1 * 128 + c];
  const float v2 = src[2 * 128 + c];
  const float v3 = src[3 * 128 + c];
  const float v4 = src[4 * 128 + c];
  const bool badVal = !isfinite(v0) || !isfinite(v1) || !isfinite(v2) || !isfinite(v3) || !isfinite(v4);
  const unsigned badAny = __ballot_sync(0xffffffffu, badVal);
  if ((c & 31) == 0) wr[16 + (c >> 5)] = (badAny != 0u) ? 1.f : 0.f;
  __syncthreads();
  if ((wr[16] + wr[17] + wr[18] + wr[19]) > 0.f) {
    if (c == 0) {
      if (pvOvf) atomicOr(pvOvf, 1u);
      pixErr[0 * 64 + pix] = INFINITY;
      pixErr[1 * 64 + pix] = INFINITY;
      pixErr[2 * 64 + pix] = INFINITY;
      pixErr[3 * 64 + pix] = INFINITY;
    }
    return;
  }

  bool normOvf = false;
  auto norm128 = [&](float val) -> float {
    float m = val;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) m += __shfl_xor_sync(0xffffffffu, m, off);
    if ((c & 31) == 0) wr[c >> 5] = m;
    __syncthreads();
    const float mean = (wr[0] + wr[1] + wr[2] + wr[3]) * (1.0f / 128.0f);
    const float d = val - mean;
    float vv = d * d;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) vv += __shfl_xor_sync(0xffffffffu, vv, off);
    if ((c & 31) == 0) wr[4 + (c >> 5)] = vv;
    __syncthreads();
    const float varSum = wr[4] + wr[5] + wr[6] + wr[7];
    if (!isfinite(mean) || !isfinite(varSum)) {
      normOvf = true;
      return 0.f;
    }
    return d * rsqrtf(varSum * (1.0f / 128.0f) + 1e-5f);
  };

  const float n1  = norm128(v0);
  const float n2  = norm128(v1);
  const float n4  = norm128(v2);
  const float n8  = norm128(v3);
  const float n16 = norm128(v4);
  __syncthreads();  // Separate norm128(v4) reads of wr[4..7] from wr[0..19] reuse below
  if (normOvf) {
    if (c == 0) {
      if (pvOvf) atomicOr(pvOvf, 1u);
      pixErr[0 * 64 + pix] = INFINITY;
      pixErr[1 * 64 + pix] = INFINITY;
      pixErr[2 * 64 + pix] = INFINITY;
      pixErr[3 * 64 + pix] = INFINITY;
    }
    return;
  }
  float d2  = (n2 - n1) * (n2 - n1);
  float d4  = (n4 - n1) * (n4 - n1);
  float d8  = (n8 - n1) * (n8 - n1);
  float d16 = (n16 - n1) * (n16 - n1);
  float r2  = n1 * n1;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    d2  += __shfl_xor_sync(0xffffffffu, d2, off);
    d4  += __shfl_xor_sync(0xffffffffu, d4, off);
    d8  += __shfl_xor_sync(0xffffffffu, d8, off);
    d16 += __shfl_xor_sync(0xffffffffu, d16, off);
    r2  += __shfl_xor_sync(0xffffffffu, r2, off);
  }
  if ((c & 31) == 0) {
    const int w = c >> 5;
    wr[0 * 4 + w] = d2;
    wr[1 * 4 + w] = d4;
    wr[2 * 4 + w] = d8;
    wr[3 * 4 + w] = d16;
    wr[4 * 4 + w] = r2;
  }
  __syncthreads();
  if (c == 0) {
    const float sr = wr[16] + wr[17] + wr[18] + wr[19] + 1e-12f;
    pixErr[0 * 64 + pix] = sqrtf((wr[0]  + wr[1]  + wr[2]  + wr[3])  / sr);
    pixErr[1 * 64 + pix] = sqrtf((wr[4]  + wr[5]  + wr[6]  + wr[7])  / sr);
    pixErr[2 * 64 + pix] = sqrtf((wr[8]  + wr[9]  + wr[10] + wr[11]) / sr);
    pixErr[3 * 64 + pix] = sqrtf((wr[12] + wr[13] + wr[14] + wr[15]) / sr);
  }
#else
  (void)scratch; (void)pixErr; (void)pvOvf;
#endif
}

// ============================================================================
// 3. Exact-K Vectorized Outgoing Stride-Pack with Zero-Padding to ksPad = ceil8(kExact)
//    NEVER reads past nLive <= np; covers EVERY live stride position 0, S, ..., (kExact-1)*S!
// ============================================================================
template<int STRIDE>
__global__ void __launch_bounds__(256)
packOutBothExactK(const __nv_bfloat16* __restrict__ A_lt,
                  const __nv_bfloat16* __restrict__ B_lt,
                  __nv_bfloat16* __restrict__ pA,
                  __nv_bfloat16* __restrict__ pB,
                  int np, int nLive, int C, int kExact, int ksPad) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  if constexpr (STRIDE == 2 || STRIDE == 4 || STRIDE == 8) {
    constexpr int OUT_PER_VEC = 8 / STRIDE;  // 4, 2, or 1
    const int rowChunks = ksPad / OUT_PER_VEC;
    const size_t total = (size_t)C * (size_t)np * (size_t)rowChunks;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int row = (int)(idx / (size_t)rowChunks);
    const int v   = (int)(idx % (size_t)rowChunks);
    const int kBase = v * 8;

    uint16_t oa_s[4] = {0, 0, 0, 0};
    uint16_t ob_s[4] = {0, 0, 0, 0};
    if (kBase + 8 <= nLive) {
      // Fast coalesced 16B uint4 path (covers >= 99% of chunks!)
      const size_t inOff = (size_t)row * (size_t)(np >> 3) + (size_t)v;
      const uint4 va = reinterpret_cast<const uint4*>(A_lt)[inOff];
      const uint4 vb = reinterpret_cast<const uint4*>(B_lt)[inOff];
      const uint16_t* sa = reinterpret_cast<const uint16_t*>(&va);
      const uint16_t* sb = reinterpret_cast<const uint16_t*>(&vb);
      #pragma unroll
      for (int u = 0; u < OUT_PER_VEC; ++u) {
        oa_s[u] = sa[u * STRIDE];
        ob_s[u] = sb[u * STRIDE];
      }
    } else {
      // Exact ragged tail + zero-padding to ksPad (never reads >= nLive!)
      const uint16_t* rA = reinterpret_cast<const uint16_t*>(A_lt + (size_t)row * (size_t)np);
      const uint16_t* rB = reinterpret_cast<const uint16_t*>(B_lt + (size_t)row * (size_t)np);
      #pragma unroll
      for (int u = 0; u < OUT_PER_VEC; ++u) {
        const int k = kBase + u * STRIDE;
        if (k < nLive) {
          oa_s[u] = rA[k];
          ob_s[u] = rB[k];
        }
      }
    }

    if constexpr (STRIDE == 2) {
      uint2 oa, ob;
      oa.x = (uint32_t)oa_s[0] | ((uint32_t)oa_s[1] << 16);
      oa.y = (uint32_t)oa_s[2] | ((uint32_t)oa_s[3] << 16);
      ob.x = (uint32_t)ob_s[0] | ((uint32_t)ob_s[1] << 16);
      ob.y = (uint32_t)ob_s[2] | ((uint32_t)ob_s[3] << 16);
      reinterpret_cast<uint2*>(pA)[idx] = oa;
      reinterpret_cast<uint2*>(pB)[idx] = ob;
    } else if constexpr (STRIDE == 4) {
      reinterpret_cast<uint32_t*>(pA)[idx] = (uint32_t)oa_s[0] | ((uint32_t)oa_s[1] << 16);
      reinterpret_cast<uint32_t*>(pB)[idx] = (uint32_t)ob_s[0] | ((uint32_t)ob_s[1] << 16);
    } else {
      reinterpret_cast<uint16_t*>(pA)[idx] = oa_s[0];
      reinterpret_cast<uint16_t*>(pB)[idx] = ob_s[0];
    }
  } else {
    // STRIDE == 16: exact kExact terms + zero-pad to ksPad
    const size_t total = (size_t)C * (size_t)np * (size_t)ksPad;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int row = (int)(idx / (size_t)ksPad);
    const int m   = (int)(idx % (size_t)ksPad);
    const uint16_t* rA = reinterpret_cast<const uint16_t*>(A_lt + (size_t)row * (size_t)np);
    const uint16_t* rB = reinterpret_cast<const uint16_t*>(B_lt + (size_t)row * (size_t)np);
    const int k = m * 16;
    reinterpret_cast<uint16_t*>(pA)[idx] = (m < kExact && k < nLive) ? rA[k] : 0u;
    reinterpret_cast<uint16_t*>(pB)[idx] = (m < kExact && k < nLive) ? rB[k] : 0u;
  }
#else
  (void)A_lt; (void)B_lt; (void)pA; (void)pB; (void)np; (void)nLive; (void)C; (void)kExact; (void)ksPad;
#endif
}

// ============================================================================
// 4. Thread-Local cuBLASLt Plan Cache (pre-warmed outside CUDA graph capture!)
// ============================================================================
struct SubPlan {
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t la = nullptr;
  cublasLtMatrixLayout_t lb = nullptr;
  cublasLtMatrixLayout_t lc = nullptr;
  cublasLtMatmulAlgo_t algo{};
  int kExact = 0;
  int ksPad = 0;
  bool ok = false;
};

struct LtCtx {
  cublasLtHandle_t lt = nullptr;
  int dev = -1;
  std::map<std::tuple<int, int, int, int, int>, SubPlan> plans;  // (out, np, nLive, S, C)
};

static thread_local LtCtx g_lt;
static constexpr size_t MAX_CACHED_PLANS = 64u;

static void destroyPlansOnly() {
  for (auto& kv : g_lt.plans) {
    if (kv.second.la) cublasLtMatrixLayoutDestroy(kv.second.la);
    if (kv.second.lb) cublasLtMatrixLayoutDestroy(kv.second.lb);
    if (kv.second.lc) cublasLtMatrixLayoutDestroy(kv.second.lc);
    if (kv.second.op) cublasLtMatmulDescDestroy(kv.second.op);
  }
  g_lt.plans.clear();
}

static void destroyLtCtx() {
  destroyPlansOnly();
  if (g_lt.lt) {
    cublasLtDestroy(g_lt.lt);
    g_lt.lt = nullptr;
  }
  g_lt.dev = -1;
}

static int pickWantTile(int dev, int np) {
  const cudaError_t prevErr = cudaPeekAtLastError();
  int major = 0, minor = 0, sms = 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
    if (prevErr == cudaSuccess) (void)cudaGetLastError();
    return 0;
  }
  const int cc = major * 10 + minor;
  if (cc == 86 && sms == 82 && np >= 640 && np <= 1408) {
    return ((np % 128) && (np % 128) <= 64) ? 15 : 20;
  }
  if (cc == 86 && sms <= 72 && np >= 640 && np <= 1408) {
    return (np >= 992) ? 24 : 20;
  }
  return 0;
}

static SubPlan& getOrBuildPlan(bool outgoing, int np, int nLive, int S, int C, bool allowCreate) {
  static SubPlan kInvalid{};
  const cudaError_t prevErr = cudaPeekAtLastError();
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    if (prevErr == cudaSuccess) (void)cudaGetLastError();
    return kInvalid;
  }
  if (g_lt.dev != dev) {
    destroyLtCtx();
    g_lt.dev = dev;
  }
  const auto key = std::make_tuple(outgoing ? 1 : 0, np, nLive, S, C);
  auto it = g_lt.plans.find(key);
  if (it != g_lt.plans.end()) return it->second;
  if (!allowCreate) return kInvalid;

  if (g_lt.plans.size() >= MAX_CACHED_PLANS) destroyPlansOnly();
  if (!g_lt.lt && cublasLtCreate(&g_lt.lt) != CUBLAS_STATUS_SUCCESS) return kInvalid;

  SubPlan p{};
  const int kExact = (nLive + S - 1) / S;
  const int ksPad = (kExact + 7) & ~7;
  // Guarantee in-bounds for direct zero-copy tri.in: (kExact - 1) * S < nLive <= np
  if (kExact < 8 || (kExact - 1) * S >= np) {
    it = g_lt.plans.emplace(key, p).first;
    return it->second;
  }
  p.kExact = kExact;
  p.ksPad = ksPad;

  const int kUse = outgoing ? ksPad : kExact;
  const int ar = outgoing ? kUse : np;
  const int ac = outgoing ? np : kUse;
  const int ldAB = outgoing ? ksPad : (S * np);
  const long long sAB = outgoing ? ((long long)np * (long long)ksPad) : ((long long)np * (long long)np);
  const long long sC = (long long)np * (long long)np;

  if (cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
    it = g_lt.plans.emplace(key, p).first;
    return it->second;
  }
  const cublasOperation_t ta = outgoing ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t tb = outgoing ? CUBLAS_OP_N : CUBLAS_OP_T;
  bool ok =
      cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)) == CUBLAS_STATUS_SUCCESS &&
      cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)) == CUBLAS_STATUS_SUCCESS &&
      cublasLtMatrixLayoutCreate(&p.la, CUDA_R_16BF, ar, ac, ldAB) == CUBLAS_STATUS_SUCCESS &&
      cublasLtMatrixLayoutCreate(&p.lb, CUDA_R_16BF, ar, ac, ldAB) == CUBLAS_STATUS_SUCCESS &&
      cublasLtMatrixLayoutCreate(&p.lc, CUDA_R_16BF, np, np, np) == CUBLAS_STATUS_SUCCESS &&
      cublasLtMatrixLayoutSetAttribute(p.la, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &C, sizeof(C)) == CUBLAS_STATUS_SUCCESS &&
      cublasLtMatrixLayoutSetAttribute(p.la, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sAB, sizeof(sAB)) == CUBLAS_STATUS_SUCCESS &&
      cublasLtMatrixLayoutSetAttribute(p.lb, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &C, sizeof(C)) == CUBLAS_STATUS_SUCCESS &&
      cublasLtMatrixLayoutSetAttribute(p.lb, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sAB, sizeof(sAB)) == CUBLAS_STATUS_SUCCESS &&
      cublasLtMatrixLayoutSetAttribute(p.lc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &C, sizeof(C)) == CUBLAS_STATUS_SUCCESS &&
      cublasLtMatrixLayoutSetAttribute(p.lc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sC, sizeof(sC)) == CUBLAS_STATUS_SUCCESS;

  if (ok) {
    cublasLtMatmulPreference_t pref = nullptr;
    size_t ws = 0;
    cublasLtMatmulHeuristicResult_t res[32];
    int got = 0;
    if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
      if (cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)) == CUBLAS_STATUS_SUCCESS &&
          cublasLtMatmulAlgoGetHeuristic(g_lt.lt, p.op, p.la, p.lb, p.lc, p.lc, pref, 32, res, &got) == CUBLAS_STATUS_SUCCESS) {
        const int wantTile = pickWantTile(dev, np);
        for (int pass = (wantTile ? 0 : 1); pass < 2 && !p.ok; ++pass) {
          for (int i = 0; i < got; ++i) {
            if (res[i].state != CUBLAS_STATUS_SUCCESS || res[i].workspaceSize != 0) continue;
            int t = 0, sk = 1;
            size_t sz = 0;
            if (cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &t, sizeof(t), &sz) != CUBLAS_STATUS_SUCCESS ||
                cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk), &sz) != CUBLAS_STATUS_SUCCESS) {
              continue;
            }
            if (sk > 1) continue;
            if (pass == 1 || t == wantTile) {
              p.algo = res[i].algo;
              p.ok = true;
              break;
            }
          }
        }
      }
      cublasLtMatmulPreferenceDestroy(pref);
    }
  }
  if (!p.ok) {
    if (p.la) cublasLtMatrixLayoutDestroy(p.la);
    if (p.lb) cublasLtMatrixLayoutDestroy(p.lb);
    if (p.lc) cublasLtMatrixLayoutDestroy(p.lc);
    if (p.op) cublasLtMatmulDescDestroy(p.op);
    p = SubPlan{};
  }
  it = g_lt.plans.emplace(key, p).first;
  return it->second;
}

static bool probeReadyDev(int dev) {
  static std::mutex mu;
  static std::map<int, int> cache;
  {
    std::lock_guard<std::mutex> lk(mu);
    auto it = cache.find(dev);
    if (it != cache.end()) return it->second != 0;
  }
  const cudaError_t prevErr = cudaPeekAtLastError();
  int major = 0;
  bool ok = (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 8);
  auto chk = [&](const void* fn) {
    cudaFuncAttributes attr{};
    const cudaError_t e = cudaFuncGetAttributes(&attr, fn);
    if (e != cudaSuccess) {
      if (prevErr == cudaSuccess) (void)cudaGetLastError();
      return false;
    }
    return attr.ptxVersion >= 80;
  };
  ok = ok &&
       chk((const void*)triQuadProbeOutK) &&
       chk((const void*)triQuadProbeInAccumK) &&
       chk((const void*)triQuadProbeInNormK) &&
       chk((const void*)packOutBothExactK<2>) &&
       chk((const void*)packOutBothExactK<4>) &&
       chk((const void*)packOutBothExactK<8>) &&
       chk((const void*)packOutBothExactK<16>);
  if (prevErr == cudaSuccess) (void)cudaGetLastError();
  {
    std::lock_guard<std::mutex> lk(mu);
    cache[dev] = ok ? 1 : 0;
  }
  return ok;
}

}  // namespace

bool ready() {
  const cudaError_t prevErr = cudaPeekAtLastError();
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    if (prevErr == cudaSuccess) (void)cudaGetLastError();
    return false;
  }
  return probeReadyDev(dev);
}

void beginFold(int nLive, int np, int C, bool enable) {
  ++ST.jobGen;
  ST.foldOn = false;
  ST.passOn = false;
  ST.nLive = nLive;
  ST.np = np;
  ST.C = C;
  ST.passIdx = 0;
  ST.callIdx = 0;
  ST.capIdx = 0;
  ST.cntS1 = ST.cntS2 = ST.cntS4 = ST.cntS8 = ST.cntS16 = 0;
  std::memset(ST.slots, 0, sizeof(ST.slots));
  if (!enable) return;
  // Pre-build cuBLASLt plans outside any CUDA graph capture!
  const int ss[4] = {2, 4, 8, 16};
  bool anyOk = false;
  for (int si = 0; si < 4; ++si) {
    if (ss[si] > LF_TRI_QUAD_MAX_S) continue;
    if (getOrBuildPlan(true, np, nLive, ss[si], C, true).ok) anyOk = true;
    if (getOrBuildPlan(false, np, nLive, ss[si], C, true).ok) anyOk = true;
  }
  ST.foldOn = anyOk;
}

void beginPass(int pass, int lastPass) {
  ST.passIdx = pass;
  ST.callIdx = 0;
  ST.capIdx = 0;
  // Always keep final pass dense (pass == lastPass)!
  ST.passOn = ST.foldOn && (pass < lastPass);
}

void endFold() {
  ++ST.jobGen;
  ST.foldOn = false;
  ST.passOn = false;
  ST.callIdx = 0;
  ST.capIdx = 0;
  std::memset(ST.slots, 0, sizeof(ST.slots));
}

void forget() {
  endFold();
  destroyLtCtx();
}

bool tryRun(cudaStream_t stream, bool outgoing, int np, size_t cs, int C, float alpha,
            const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out,
            unsigned char* workBuf, size_t workBytes, unsigned* pvOvf) {
  if (!ST.passOn || !workBuf) return false;
  if (np != ST.np || C != ST.C || cs != (size_t)np * (size_t)np) return false;
  if (!std::isfinite(alpha) || alpha == 0.0f) return false;
  const int nLive = ST.nLive;
  if (nLive < LF_TRI_QUAD_MIN_N || nLive > np) return false;
  if (workBytes < scratchBytes(np, nLive, C)) return false;

  // Match tricontract.cuh::triContractBf16 operand mapping:
  //   outgoing (T, N): A_lt = b, B_lt = a
  //   incoming (N, T): A_lt = a, B_lt = b
  const __nv_bfloat16* A_lt = outgoing ? b : a;
  const __nv_bfloat16* B_lt = outgoing ? a : b;

  float* dPixErr = reinterpret_cast<float*>(workBuf);
  float* dPrbScr = reinterpret_cast<float*>(workBuf + 1024u);
  const size_t hdr = 1024u + 64u * 5u * 128u * sizeof(float);
  const int ksPad2 = ((nLive + 1) / 2 + 7) & ~7;
  const size_t oneBuf = ((size_t)C * (size_t)np * (size_t)ksPad2 * 2u + 255u) & ~size_t(255);
  __nv_bfloat16* dPackA = reinterpret_cast<__nv_bfloat16*>(workBuf + hdr);
  __nv_bfloat16* dPackB = reinterpret_cast<__nv_bfloat16*>(workBuf + hdr + oneBuf);

  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  const bool capturing = (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone);

  int S = 1;
  if (!capturing) {
    const int slotIdx = ST.callIdx++;
    if (slotIdx < 0 || slotIdx >= MAX_SLOTS) return false;
    // Self-certify freshly on this eager pass!
    if (outgoing) {
      const size_t smemBytes = (5u * 128u + 5u * 4u) * sizeof(float);
      triQuadProbeOutK<<<64, 128, smemBytes, stream>>>(A_lt, B_lt, dPixErr, pvOvf, np, nLive);
    } else {
      triQuadProbeInAccumK<<<dim3(32, 4), 128, 0, stream>>>(A_lt, B_lt, dPrbScr, np, nLive);
      triQuadProbeInNormK<<<64, 128, 5u * 4u * sizeof(float), stream>>>(dPrbScr, dPixErr, pvOvf);
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    float hPix[4 * 64];
    if (cudaMemcpyAsync(hPix, dPixErr, sizeof(hPix), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }

    const float eps = (float)LF_TRI_QUAD_EPS_MILLE * 1e-3f;
    const int ss[4] = {2, 4, 8, 16};
    // On shorter widths (np < 900), S=2 pack+gemm on tri.out breaks even; start tri.out at S>=4 there.
    const int minOutS = (np < 900) ? 4 : 2;
    for (int si = 3; si >= 0; --si) {
      if (ss[si] > LF_TRI_QUAD_MAX_S) continue;
      if (outgoing && ss[si] < minOutS) continue;
      const SubPlan& sp = getOrBuildPlan(outgoing, np, nLive, ss[si], C, false);
      if (!sp.ok) continue;
      float mx = 0.f;
      bool allFin = true;
      for (int p = 0; p < 64; ++p) {
        const float v = hPix[si * 64 + p];
        if (!std::isfinite(v)) { allFin = false; break; }
        if (v > mx) mx = v;
      }
      if (allFin && mx <= eps) {
        S = ss[si];
        break;
      }
    }
    ST.slots[slotIdx] = Slot{ST.jobGen, np, nLive, C, outgoing, S};
    if (S == 1) ++ST.cntS1;
    else if (S == 2) ++ST.cntS2;
    else if (S == 4) ++ST.cntS4;
    else if (S == 8) ++ST.cntS8;
    else ++ST.cntS16;
  } else {
    // Capture/replay: strictly validate jobGen + (np, nLive, C, outgoing)!
    const int slotIdx = ST.capIdx++;
    if (slotIdx < 0 || slotIdx >= MAX_SLOTS) return false;
    const Slot& sl = ST.slots[slotIdx];
    if (sl.jobGen != ST.jobGen || sl.np != np || sl.nLive != nLive || sl.C != C || sl.outgoing != outgoing) {
      return false;
    }
    S = sl.stride;
  }

  if (S <= 1) return false;

  const SubPlan& sp = getOrBuildPlan(outgoing, np, nLive, S, C, false);
  if (!sp.ok || !g_lt.lt) return false;

  const float zero = 0.f;
  if (outgoing) {
    if (S == 2) {
      const size_t tot = (size_t)C * (size_t)np * (size_t)(sp.ksPad / 4);
      packOutBothExactK<2><<<(unsigned)((tot + 255u) / 256u), 256, 0, stream>>>(
          A_lt, B_lt, dPackA, dPackB, np, nLive, C, sp.kExact, sp.ksPad);
    } else if (S == 4) {
      const size_t tot = (size_t)C * (size_t)np * (size_t)(sp.ksPad / 2);
      packOutBothExactK<4><<<(unsigned)((tot + 255u) / 256u), 256, 0, stream>>>(
          A_lt, B_lt, dPackA, dPackB, np, nLive, C, sp.kExact, sp.ksPad);
    } else if (S == 8) {
      const size_t tot = (size_t)C * (size_t)np * (size_t)sp.ksPad;
      packOutBothExactK<8><<<(unsigned)((tot + 255u) / 256u), 256, 0, stream>>>(
          A_lt, B_lt, dPackA, dPackB, np, nLive, C, sp.kExact, sp.ksPad);
    } else {
      const size_t tot = (size_t)C * (size_t)np * (size_t)sp.ksPad;
      packOutBothExactK<16><<<(unsigned)((tot + 255u) / 256u), 256, 0, stream>>>(
          A_lt, B_lt, dPackA, dPackB, np, nLive, C, sp.kExact, sp.ksPad);
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    return cublasLtMatmul(g_lt.lt, sp.op, &alpha, dPackA, sp.la, dPackB, sp.lb,
                          &zero, out, sp.lc, out, sp.lc, &sp.algo, nullptr, 0, stream) == CUBLAS_STATUS_SUCCESS;
  } else {
    // Direct zero-copy strided cublasLtMatmul (0 B extra VRAM, exact K = kExact!)
    return cublasLtMatmul(g_lt.lt, sp.op, &alpha, A_lt, sp.la, B_lt, sp.lb,
                          &zero, out, sp.lc, out, sp.lc, &sp.algo, nullptr, 0, stream) == CUBLAS_STATUS_SUCCESS;
  }
}

}  // namespace triquad

#endif
