// Move-37 sm_80 exact 16-bit pair-bias kernel (cp.async.cg.128 + XOR-swizzled SMEM + ldmatrix + STG.128).
//
// Replaces pairBiasMmaK's strided 32-bit LDG.32 (half-sector) + 8-way bank-conflicted LDS.32 + scalar STG.16
// and N=128 wave starvation (128 CTAs -> 59.3% on A100) with:
//   - Per-warp independent cp.async.cg.128 streaming pipeline (full 128B cache-line coalescing, L1 bypass,
//     ZERO CTA-wide __syncthreads() in the main K loop).
//   - XOR-swizzled SMEM for both wb [NT*8][C] and per-warp zS [16][64] -> 100% bank-conflict-free ldmatrix.x4/.x2.
//   - Vectorized STG.128 coalesced epilogue when stride == n (all 24 heads written in 2 STG.128 per warp;
//     exact scalar fallback for stride != n or odd tail tiles).
//   - Wave-matched launch: WARPS=2 (32 pairs/tile, STAGES=3) for pairs <= 32768 (N=128 -> 512 CTAs, 94.8% A100 /
//     91.4% A30 wave fill); WARPS=4 (64 pairs/tile, STAGES=2, 4 CTAs/SM = 16 warps/SM on sm_80) for pairs > 32768
//     (N=256 -> 1024 CTAs, N=512 -> 2048 CTAs with 2x wb amortization).
//   - Exact 16-bit HMMA.16816.F32 arithmetic (relRMS ~1e-9 vs pairBiasMmaK), Rule-1 NaN/Inf propagation,
//     100% deterministic (zero atomics), zero extra VRAM (reuses pairBiasFoldedN weights), and Rule-5 ptxVersion
//     runtime guard for sm_75 binary portability.
#pragma once
#include "../../af3/src/kshard.h"
#include <cstdint>
#include <cuda_fp16.h>

#ifndef LF_RFD4P_PAIRBIAS80
#define LF_RFD4P_PAIRBIAS80 0
#endif

#ifndef LF_RFD4P_PAIRBIAS80_SM89
#define LF_RFD4P_PAIRBIAS80_SM89 0
#endif
#if LF_RFD4P_PAIRBIAS80_SM89 < 0 || LF_RFD4P_PAIRBIAS80_SM89 > 1
#error "LF_RFD4P_PAIRBIAS80_SM89 must be 0 or 1"
#endif

#ifndef LF_RFD4P_PAIRBIAS12
#define LF_RFD4P_PAIRBIAS12 0
#endif
#define LF_RFD4P_PB80_ANY (LF_RFD4P_PAIRBIAS80 || LF_RFD4P_PAIRBIAS80_SM89 || (LF_RFD4P_PAIRBIAS12 == 2))

namespace rfd4p {
namespace pb80 {

__device__ __forceinline__ void mma16816(float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)d; (void)a; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void ldmX4(uint32_t r[4], const void* smemPtr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smemPtr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
#else
  (void)r; (void)smemPtr;
#endif
}

__device__ __forceinline__ void ldmX2(uint32_t& r0, uint32_t& r1, const void* smemPtr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smemPtr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
               : "=r"(r0), "=r"(r1)
               : "r"(addr));
#else
  (void)r0; (void)r1; (void)smemPtr;
#endif
}

__device__ __forceinline__ void cpAsyncCg16(void* dstSmem, const void* srcGmem) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dstSmem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(addr), "l"(srcGmem));
#else
  (void)dstSmem; (void)srcGmem;
#endif
}

__device__ __forceinline__ void cpAsyncCa16(void* dstSmem, const void* srcGmem) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dstSmem));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(addr), "l"(srcGmem));
#else
  (void)dstSmem; (void)srcGmem;
#endif
}

__device__ __forceinline__ void cpAsyncCommit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;");
#endif
}

template <int N>
__device__ __forceinline__ void cpAsyncWait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;" :: "n"(N));
#endif
}

template <int C, int HEADS, int SPLIT, int WARPS, int STAGES>
__global__ void __launch_bounds__(WARPS * 32, (LF_RFD4P_PAIRBIAS12 == 2) ? 2 : (WARPS == 2 ? 5 : 4))
pairBias80K(const __half* __restrict__ z, const __half* __restrict__ wb, const float* __restrict__ pairMask,
            __half* __restrict__ bias, int n, int stride, float scale, __half* __restrict__ bias2,
            int tilesPerCta)
#if LF_OWN(0)
{
#if defined(__CUDA_ARCH__) && ((LF_RFD4P_PAIRBIAS80 && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890) || (LF_RFD4P_PAIRBIAS80_SM89 && __CUDA_ARCH__ == 890) || (LF_RFD4P_PAIRBIAS12 == 2 && __CUDA_ARCH__ == 1200))
  constexpr int NT = (HEADS + 7) / 8;
  constexpr int NTH = WARPS * 32;
  constexpr int C8 = C / 8;            // uint4 (16B) chunks per row (48 for C=384, 32 for C=256)
  constexpr int KCHUNK = 64;           // 64 halfs = 8 uint4s = 128B full cache line per row
  constexpr int KC8 = KCHUNK / 8;      // 8
  constexpr int NK = C / KCHUNK;       // 6 for C=384, 4 for C=256
  static_assert(C % KCHUNK == 0 && (C8 % 8) == 0, "C must be a multiple of 64");
  static_assert(NT == 2 || NT == 3, "HEADS must map to 2 or 3 N-tiles");
  static_assert(STAGES == 2 || STAGES == 3, "STAGES must be 2 or 3");

  __shared__ __align__(16) uint4 wS[NT * 8][C8];
  __shared__ __align__(16) uint4 zS[WARPS][STAGES][16][KC8];
  __shared__ __align__(16) __half outS[WARPS][HEADS][16];

  // Stage folded weights [NT*8][C] into XOR-swizzled SMEM once per CTA (conflict-free for both STS and ldmatrix).
  const uint4* wb4 = reinterpret_cast<const uint4*>(wb);
  constexpr int TOTAL_W4 = NT * 8 * C8;
  #pragma unroll
  for (int idx = threadIdx.x; idx < TOTAL_W4; idx += NTH) {
    const int wr = idx / C8;
    const int wc = idx - wr * C8;
    cpAsyncCa16(&wS[wr][wc ^ (wr & 7)], wb4 + idx);
  }
  cpAsyncCommit();
  cpAsyncWait<0>();
  __syncthreads();

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = lane >> 2;
  const int kq = (lane & 3) * 2;
  const size_t pairs = (size_t)n * (size_t)n;
  const size_t headStride = (size_t)n * (size_t)stride;
  const bool alignedStride = (stride == n) && ((headStride & 7) == 0) &&
                             (((uintptr_t)bias & 15) == 0) &&
                             (HEADS == SPLIT || (((uintptr_t)bias2 & 15) == 0));

  // Precomputed lane coordinates for conflict-free ldmatrix.x4 (A and B tiles 0..1) and ldmatrix.x2 (B tile 2).
  const int aRow = lane & 15;
  const int aSub = lane >> 4;
  const int b4Row = ((lane >> 4) << 3) | (lane & 7);
  const int b4Sub = (lane >> 3) & 1;
  const int b2Row = 16 + (lane & 7);
  const int b2Sub = (lane >> 3) & 1;

  // Coalesced cp.async.cg.128 lane mapping: 8 consecutive lanes load 1 full 128B row, 4 rows per instruction.
  const int cpR0 = lane >> 3;  // 0..3
  const int cpC8 = lane & 7;   // 0..7

  const size_t ctaBase = (size_t)blockIdx.x * (size_t)tilesPerCta * (size_t)(WARPS * 16) + (size_t)warp * 16;
  const size_t ctaStep = (size_t)(WARPS * 16);

  for (int ti = 0; ti < tilesPerCta; ++ti) {
    const size_t p0 = ctaBase + (size_t)ti * ctaStep;
    if (p0 >= pairs) return;

    const uint4* zrow[4];
    #pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
      const size_t pr = min(p0 + (size_t)(ri * 4 + cpR0), pairs - 1);
      zrow[ri] = reinterpret_cast<const uint4*>(z + pr * (size_t)C) + cpC8;
    }

    auto issueStage = [&](int stage, int kc) {
      #pragma unroll
      for (int ri = 0; ri < 4; ++ri) {
        const int rr = ri * 4 + cpR0;
        cpAsyncCg16(&zS[warp][stage][rr][cpC8 ^ (rr & 7)], zrow[ri] + kc * KC8);
      }
      cpAsyncCommit();
    };

    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
      issueStage(s, s);
    }

    float acc[NT][4];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.f; }
    float sa = 0.f, sb = 0.f;

    #pragma unroll
    for (int kc = 0; kc < NK; ++kc) {
      const int cur = kc % STAGES;
      if (kc + (STAGES - 1) < NK) {
        issueStage((kc + STAGES - 1) % STAGES, kc + STAGES - 1);
        cpAsyncWait<STAGES - 1>();
      } else if (STAGES == 3 && kc == NK - 2) {
        cpAsyncWait<1>();
      } else {
        cpAsyncWait<0>();
      }
      __syncwarp();

      #pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        uint32_t af[4];
        ldmX4(af, &zS[warp][cur][aRow][(ks * 2 + aSub) ^ (aRow & 7)]);
        {
          const float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(&af[0]));
          const float2 x1 = __half22float2(*reinterpret_cast<const __half2*>(&af[2]));
          const float2 y0 = __half22float2(*reinterpret_cast<const __half2*>(&af[1]));
          const float2 y1 = __half22float2(*reinterpret_cast<const __half2*>(&af[3]));
          sa += x0.x * x0.x + x0.y * x0.y + x1.x * x1.x + x1.y * x1.y;
          sb += y0.x * y0.x + y0.y * y0.y + y1.x * y1.x + y1.y * y1.y;
        }
        const int wcBase = kc * KC8 + ks * 2;
        uint32_t b01[4];
        ldmX4(b01, &wS[b4Row][(wcBase + b4Sub) ^ (b4Row & 7)]);
        mma16816(acc[0], af, b01[0], b01[1]);
        mma16816(acc[1], af, b01[2], b01[3]);
        if constexpr (NT == 3) {
          uint32_t b20, b21;
          ldmX2(b20, b21, &wS[b2Row][(wcBase + b2Sub) ^ (b2Row & 7)]);
          mma16816(acc[2], af, b20, b21);
        }
      }
      __syncwarp();
    }

    sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
    sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
    const float ia = rsqrtf(sa * (1.f / (float)C) + 1e-5f) * scale;
    const float ib = rsqrtf(sb * (1.f / (float)C) + 1e-5f) * scale;

    #pragma unroll
    for (int half_ = 0; half_ < 2; ++half_) {
      const size_t pair = p0 + (size_t)(r + half_ * 8);
      const bool dead = pairMask && pair < pairs && pairMask[pair] == 0.f;
      const float inv = half_ ? ib : ia;
      const int col = r + half_ * 8;
      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int h = t * 8 + kq + e;
          if (h >= HEADS) continue;
          const float raw = acc[t][half_ * 2 + e] * inv;
          // Rule-1 NaN-safe clamp: NaN < -6e4f is false so non-finite inputs propagate rather than clamping to -6e4f.
          const float out = dead ? -1e4f : (raw < -6e4f ? -6e4f : raw);
          outS[warp][h][col] = __float2half(out);
        }
      }
    }
    __syncwarp();

    if (alignedStride && p0 + 16 <= pairs) {
      const int hLane = lane >> 1;
      const int seg = lane & 1;
      const uint4* src4 = reinterpret_cast<const uint4*>(&outS[warp][0][0]);
      if (hLane < HEADS) {
        __half* dst = (hLane < SPLIT) ? bias : bias2;
        const int hd = (hLane < SPLIT) ? hLane : (hLane - SPLIT);
        *reinterpret_cast<uint4*>(dst + (size_t)hd * headStride + p0 + (size_t)seg * 8) = src4[hLane * 2 + seg];
      }
      if constexpr (HEADS > 16) {
        const int h2 = hLane + 16;
        if (h2 < HEADS) {
          __half* dst = (h2 < SPLIT) ? bias : bias2;
          const int hd = (h2 < SPLIT) ? h2 : (h2 - SPLIT);
          *reinterpret_cast<uint4*>(dst + (size_t)hd * headStride + p0 + (size_t)seg * 8) = src4[h2 * 2 + seg];
        }
      }
    } else {
      const int hh = lane >> 4, j = lane & 15;
      const size_t pair = p0 + (size_t)j;
      if (pair < pairs) {
        const size_t off = (stride == n) ? pair : (pair / (size_t)n) * (size_t)stride + (pair % (size_t)n);
        #pragma unroll
        for (int h0 = 0; h0 < HEADS; h0 += 2) {
          const int h = h0 + hh;
          if (h < HEADS) {
            __half* dst = (h < SPLIT) ? bias : bias2;
            const int hd = (h < SPLIT) ? h : (h - SPLIT);
            dst[(size_t)hd * headStride + off] = outS[warp][h][j];
          }
        }
      }
    }
    __syncwarp();
  }
#else
  (void)z; (void)wb; (void)pairMask; (void)bias; (void)n; (void)stride; (void)scale; (void)bias2; (void)tilesPerCta;
  __trap();
#endif
}
#else
;
#endif

}  // namespace pb80

#ifndef __CUDACC_RTC__
namespace pb80 {

template <int C, int HEADS, int SPLIT, int WARPS, int STAGES>
inline bool ready80() {
#if LF_RFD4P_PB80_ANY
  static LF_TLS int state = -1;
  if (state >= 0) return state != 0;
  const int cc = ccOf();
  const bool ccOk = (LF_RFD4P_PAIRBIAS80 && cc >= 80 && cc < 89) || (LF_RFD4P_PAIRBIAS80_SM89 && cc == 89) || (LF_RFD4P_PAIRBIAS12 == 2 && cc == 120);
  if (!ccOk) { state = 0; return false; }
  cudaFuncAttributes a{};
  const cudaError_t err = cudaFuncGetAttributes(&a, pairBias80K<C, HEADS, SPLIT, WARPS, STAGES>);
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    state = 0;
    return false;
  }
  const bool verOk = (LF_RFD4P_PAIRBIAS80 && a.ptxVersion >= 80 && a.ptxVersion < 89 &&
                      a.binaryVersion >= 80 && a.binaryVersion < 89) ||
                     (LF_RFD4P_PAIRBIAS80_SM89 && a.ptxVersion == 89 && a.binaryVersion == 89) ||
                     (LF_RFD4P_PAIRBIAS12 == 2 && a.ptxVersion == 120 && a.binaryVersion == 120);
  constexpr size_t minStaticSmem = (size_t)((HEADS + 7) / 8) * C * 16 +
                                   (size_t)WARPS * STAGES * 2048 +
                                   (size_t)WARPS * HEADS * 32;
  state = (verOk && a.maxThreadsPerBlock >= WARPS * 32 && a.numRegs >= 32 &&
           a.sharedSizeBytes >= minStaticSmem) ? 1 : 0;
  return state != 0;
#else
  return false;
#endif
}

}  // namespace pb80

template <int C, int HEADS, int SPLIT>
inline bool pairBias80Launch(const __half* z, const __half* wb, const float* pairMask, __half* bias, int n, int stride,
                             float scale, __half* bias2) {
#if LF_RFD4P_PB80_ANY
  if (n <= 0 || (((uintptr_t)z & 15) != 0) || (((uintptr_t)wb & 15) != 0)) return false;
  const size_t pairs = (size_t)n * (size_t)n;
  if (pairs <= 32768) {
    if (!pb80::ready80<C, HEADS, SPLIT, 2, 3>()) return false;
    const int tpc = 1;
    const unsigned grid = (unsigned)((pairs + 31) / 32);
    pb80::pairBias80K<C, HEADS, SPLIT, 2, 3><<<grid, 64, 0, STREAM>>>(z, wb, pairMask, bias, n, stride, scale, bias2, tpc);
    return true;
  } else {
    if (!pb80::ready80<C, HEADS, SPLIT, 4, 2>()) return false;
    const int tpc = (pairs > 131072) ? 2 : 1;
    const size_t ppc = (size_t)(4 * 16) * (size_t)tpc;
    const unsigned grid = (unsigned)((pairs + ppc - 1) / ppc);
    pb80::pairBias80K<C, HEADS, SPLIT, 4, 2><<<grid, 128, 0, STREAM>>>(z, wb, pairMask, bias, n, stride, scale, bias2, tpc);
    return true;
  }
#else
  (void)z; (void)wb; (void)pairMask; (void)bias; (void)n; (void)stride; (void)scale; (void)bias2;
  return false;
#endif
}
#endif  // !__CUDACC_RTC__

}  // namespace rfd4p
