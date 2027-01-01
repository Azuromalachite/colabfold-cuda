// fg2r86_tu.cu - Ampere sm_86 (100 KB SMEM) 4-CTA/SM zero-spill pure-16-bit D=32 grid attention.
// Guarded strictly by #if LF_FG2R_SM86 (empty TU when 0) and device body guarded by __CUDA_ARCH__ == 860
// so multi-arch builds (sm_75, 80, 86, 89, 90a, 100a, 120a) compile cleanly with 0 spills on every arch.
#include "fg2r86.h"
#include "fg2r86_qk16.h"
#if LF_FG2R_SM86
#include <algorithm>
#include <atomic>
#include <type_traits>

#ifndef LF_SPEC_RISE16
#define LF_SPEC_RISE16 4.f
#endif
#ifndef LF_FG2R_PVSKIP_TAU_MILLI
#define LF_FG2R_PVSKIP_TAU_MILLI 5000
#endif
#if LF_FG2R_PVSKIP_TAU_MILLI < 0
#error "LF_FG2R_PVSKIP_TAU_MILLI must be >= 0"
#endif

namespace fg2r86 {
static_assert(SMEM == 24576, "2-stage SMEM is exact 24 KB");
static_assert((size_t)RR * BQ * 32 * 2 <= STAGE, "Q and Gate exact fit in idle stage");
static_assert((size_t)WARPS * RR * (16 * MT) * 40 * 2 <= STAGE, "linear 32x40 epilogue fits in idle stage");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 860
#define FG2R86_DEV 1
#define FG2R86_MINB 4
#else
#define FG2R86_DEV 0
#define FG2R86_MINB 1
#endif

#if FG2R86_DEV
constexpr float LOG2E = 1.4426950408889634f;

__device__ __forceinline__ __half2 asH2(uint32_t u) {
  __half2 h;
  asm("mov.b32 %0, %1;" : "=r"(*(uint32_t*)&h) : "r"(u));
  return h;
}
__device__ __forceinline__ uint32_t asU32(__half2 h) {
  uint32_t u;
  asm("mov.b32 %0, %1;" : "=r"(u) : "r"(*(const uint32_t*)&h));
  return u;
}
__device__ __forceinline__ uint32_t pack2(float a, float b) { return asU32(__floats2half2_rn(a, b)); }
__device__ __forceinline__ float sigmH(float x) { return __frcp_rn(1.f + __expf(-x)); }
__device__ __forceinline__ uint32_t ex2h2(uint32_t u) {
  uint32_t r;
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(u));
  return r;
}
__device__ __forceinline__ void cp16u(uint32_t d, const void* s, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(s), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cpCommit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpWait() {
  asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}
__device__ __forceinline__ void ldsm4u(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void ldsm4tu(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void mma16816h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ int fa2Kv32(int row, int col) {
  return row * 32 + (((col >> 3) ^ ((row >> 1) & 3)) << 3);
}
__device__ __forceinline__ uint32_t b32Off(int row, int c8) {
  return (uint32_t)((row << 6) | ((c8 ^ ((row >> 1) & 3)) << 4));
}
#endif

// =========================================================================
// D = 32 Pure-16-bit sm_86 Kernel: WARPS=2, RR=2, MT=2, BQ=64, BK=32, A16=true
//   24 KB SMEM (2 x 12 KB), 128 threads, 4 CTAs/SM = 16 warps/SM on 100 KB sm_86,
//   <= 128 regs, 0 B stack/spills, 1 barrier.
// =========================================================================
#if LF_FG2R_PVSKIP
template <class OT, bool HAS_QBIAS, bool PVSKIP = false>
#else
template <class OT, bool HAS_QBIAS>
#endif
__global__ void __launch_bounds__(128, FG2R86_MINB)
flashGrid2RSm86K(const half* __restrict__ qkvg, const half* __restrict__ bias, int biasStride,
                 OT* __restrict__ out, int n, int heads, float scale, const float* __restrict__ qBias,
                 size_t rowsTotal, size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                 int sw, unsigned* __restrict__ ovf) {
#if FG2R86_DEV
  constexpr int D = 32, LDK = 32;
  constexpr int KV_PER = 2, KV_ROW_STEP = 16;
  constexpr int B_PER = 2, B_ROW_STEP = 32;
  extern __shared__ __align__(16) unsigned char smem[];

  const int tid = (int)threadIdx.x;
  const int rg = tid >> 6, tr = tid & 63;
  const int warp = tr >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const size_t perHead = (rowsTotal + RR - 1) / RR;
  size_t b = blockIdx.y, qt = blockIdx.x;
  if (sw > 0) {
    const size_t nq = gridDim.x, L = (size_t)blockIdx.y * nq + blockIdx.x, phb = perHead * nq;
    const size_t r = L % phb, group = r / ((size_t)sw * nq), within = r % ((size_t)sw * nq);
    const size_t left = perHead - group * (size_t)sw, gsz = left < (size_t)sw ? left : (size_t)sw;
    b = (L / phb) * perHead + group * (size_t)sw + within % gsz;
    qt = within / gsz;
  } else if (sw < 0) {
    b = ((size_t)blockIdx.y % (size_t)heads) * perHead + (size_t)blockIdx.y / (size_t)heads;
    qt = blockIdx.x;
  }
  const int h = (int)(b / perHead);
  size_t rl = (b % perHead) * RR + (size_t)rg;
  const bool live = rl < rowsTotal;
  if (!live) rl = rowsTotal - 1;
  const int Wd = heads * D;
  const half* base = qkvg + rl * rowStride + h * D;
  const int q0 = (int)qt * BQ;
  const half* biasHead = bias + (size_t)h * n * biasStride;

  const int kvRow0 = tr >> 2, kvCol0 = (tr & 3) * 8;
  const uint32_t smBase = (uint32_t)__cvta_generic_to_shared(smem);
  const uint32_t kvSm0 = smBase + (uint32_t)((rg * 2 * BK * LDK + fa2Kv32(kvRow0, kvCol0)) * 2);
  const int bQi0 = tid >> 2, bC8_0 = tid & 3;
  const uint32_t bSm0 = smBase + (uint32_t)(RR * 2 * BK * LDK * 2) + b32Off(bQi0, bC8_0);
  const half* kvPtr0 = base + (size_t)kvRow0 * posStride + Wd + kvCol0;
  const half* bPtr0 = biasHead + (size_t)(q0 + bQi0 < n ? q0 + bQi0 : 0) * biasStride + bC8_0 * 8;
  const size_t kvStep = (size_t)BK * posStride, kvStepK = (size_t)KV_ROW_STEP * posStride;
  const size_t bStepK = (size_t)B_ROW_STEP * biasStride;

  auto issueFast = [&](int st) {
    const uint32_t stOff = st ? (uint32_t)STAGE : 0u;
#pragma unroll
    for (int k = 0; k < KV_PER; ++k) {
      const half* src = kvPtr0 + (size_t)k * kvStepK;
      const uint32_t dst = kvSm0 + stOff + (uint32_t)(k * KV_ROW_STEP * 32 * 2);
      cp16u(dst, src, true);
      cp16u(dst + (uint32_t)(BK * LDK * 2), src + Wd, true);
    }
    kvPtr0 += kvStep;
#pragma unroll
    for (int k = 0; k < B_PER; ++k) {
      const bool ok = (q0 + bQi0 + k * B_ROW_STEP) < n;
      cp16u(bSm0 + stOff + (uint32_t)(k * B_ROW_STEP * 64), ok ? (bPtr0 + (size_t)k * bStepK) : biasHead, ok);
    }
    bPtr0 += BK;
    cpCommit();
  };
  auto issueLast = [&](int j0, int st) {
    const uint32_t stOff = st ? (uint32_t)STAGE : 0u;
#pragma unroll
    for (int k = 0; k < KV_PER; ++k) {
      const bool ok = j0 + kvRow0 + k * KV_ROW_STEP < n;
      const half* src = ok ? (kvPtr0 + (size_t)k * kvStepK) : base;
      const uint32_t dst = kvSm0 + stOff + (uint32_t)(k * KV_ROW_STEP * 32 * 2);
      cp16u(dst, src, ok);
      cp16u(dst + (uint32_t)(BK * LDK * 2), src + Wd, ok);
    }
#pragma unroll
    for (int k = 0; k < B_PER; ++k) {
      const bool ok = ((q0 + bQi0 + k * B_ROW_STEP) < n) && (j0 + bC8_0 * 8 < n);
      cp16u(bSm0 + stOff + (uint32_t)(k * B_ROW_STEP * 64), ok ? (bPtr0 + (size_t)k * bStepK) : biasHead, ok);
    }
    cpCommit();
  };
  auto issueGate = [&](int st) {
    const uint32_t gBase = smBase + (st ? (uint32_t)STAGE : 0u) + (uint32_t)(rg * BQ * D * 2);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int qr = kvRow0 + k * KV_ROW_STEP, i = q0 + qr;
      const bool ok = i < n;
      cp16u(gBase + (uint32_t)((qr * D + kvCol0) * 2),
            ok ? (base + (size_t)i * posStride + 3 * Wd + kvCol0) : base, ok);
    }
    cpCommit();
  };

  const int tiles = (n + BK - 1) / BK;
#if LF_FG2R_PVSKIP
  const int startTile = min((int)qt * (BQ / BK), tiles - 1);
  auto pickTile = [&](int idx) -> int {
    const int t = startTile + idx;
    return (t < tiles) ? t : (t - tiles);
  };
  auto issueTileIdx = [&](int tIdx, int st) {
    const int j0 = tIdx * BK;
    const bool fast = (j0 + BK <= n);
    const uint32_t stOff = st ? (uint32_t)STAGE : 0u;
    const half* kvP = base + (size_t)(j0 + kvRow0) * posStride + Wd + kvCol0;
    const half* bP  = biasHead + (size_t)(q0 + bQi0 < n ? q0 + bQi0 : 0) * biasStride + j0 + bC8_0 * 8;
#pragma unroll
    for (int k = 0; k < KV_PER; ++k) {
      const bool ok = fast || (j0 + kvRow0 + k * KV_ROW_STEP < n);
      const half* src = ok ? (kvP + (size_t)k * kvStepK) : base;
      const uint32_t dst = kvSm0 + stOff + (uint32_t)(k * KV_ROW_STEP * 32 * 2);
      cp16u(dst, src, ok);
      cp16u(dst + (uint32_t)(BK * LDK * 2), src + Wd, ok);
    }
#pragma unroll
    for (int k = 0; k < B_PER; ++k) {
      const bool ok = ((q0 + bQi0 + k * B_ROW_STEP) < n) && (fast || (j0 + bC8_0 * 8 < n));
      cp16u(bSm0 + stOff + (uint32_t)(k * B_ROW_STEP * 64), ok ? (bP + (size_t)k * bStepK) : biasHead, ok);
    }
    cpCommit();
  };
  if constexpr (PVSKIP) {
    issueTileIdx(pickTile(0), 0);
  } else
#endif
  {
    if (n >= BK) issueFast(0);
    else issueLast(0, 0);
  }

  const bool warpLive = q0 + warp * 32 < n;
  uint32_t qa[MT][2][4];
  if constexpr (!HAS_QBIAS) {
    half* Qs = (half*)(smem + STAGE) + rg * BQ * D;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int qr = kvRow0 + k * KV_ROW_STEP, i = q0 + qr;
      const uint4 v = (i < n) ? *reinterpret_cast<const uint4*>(base + (size_t)i * posStride + kvCol0)
                              : make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4*>(Qs + fa2Kv32(qr, kvCol0)) = v;
    }
    __syncthreads();
    const __half2 hsc = __float2half2_rn(scale * LOG2E);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int qr = warp * 32 + mt * 16 + (lane & 15);
      ldsm4u(qa[mt][0], (uint32_t)__cvta_generic_to_shared(Qs + fa2Kv32(qr, (lane >> 4) * 8)));
      ldsm4u(qa[mt][1], (uint32_t)__cvta_generic_to_shared(Qs + fa2Kv32(qr, 16 + (lane >> 4) * 8)));
#pragma unroll
      for (int ks = 0; ks < 2; ++ks)
#pragma unroll
        for (int e = 0; e < 4; ++e) qa[mt][ks][e] = asU32(__hmul2(asH2(qa[mt][ks][e]), hsc));
    }
  } else {
    auto q2 = [&](int i, int e) -> uint32_t {
      if (i >= n) return 0u;
      float2 f = __half22float2(*reinterpret_cast<const half2*>(base + (size_t)i * posStride + e));
      f.x += qBias[h * D + e];
      f.y += qBias[h * D + e + 1];
      return pack2(f.x * scale * LOG2E, f.y * scale * LOG2E);
    };
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int i0 = q0 + warp * 32 + mt * 16 + g;
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int e = ks * 16 + tig * 2;
        qa[mt][ks][0] = q2(i0, e);     qa[mt][ks][1] = q2(i0 + 8, e);
        qa[mt][ks][2] = q2(i0, e + 8); qa[mt][ks][3] = q2(i0 + 8, e + 8);
      }
    }
  }

  uint32_t o[MT][4][2] = {};
  float lsum0[MT] = {}, lsum2[MT] = {};
  __half2 mxh[MT];
  uint32_t hm0[MT], hm1[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    mxh[mt] = asH2(0xFBFFFBFFu);
    hm0[mt] = hm1[mt] = 0xFBFFFBFFu;
  }
  const __half2 h4 = __float2half2_rn(LF_SPEC_RISE16), h8 = __float2half2_rn(8.f);
#if LF_FG2R_PVSKIP
  const __half2 hNegTau = __float2half2_rn(-(float)LF_FG2R_PVSKIP_TAU_MILLI * 0.001f);
  (void)hNegTau;
#endif

  auto computeTile = [&](int st, bool isFirst, bool isLast, int j0) {
    const uint32_t stBase = smBase + (st ? (uint32_t)STAGE : 0u);
    const uint32_t K = stBase + (uint32_t)(rg * 2 * BK * LDK * 2);
    const uint32_t V = K + (uint32_t)(BK * LDK * 2);
    const uint32_t B = stBase + (uint32_t)(RR * 2 * BK * LDK * 2);
    uint32_t sh[MT][4][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int brow = warp * 32 + mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
      for (int nt = 0; nt < 4; nt += 2) {
        uint32_t r4[4];
        ldsm4u(r4, B + b32Off(brow, nt + (lane >> 4)));
        sh[mt][nt][0] = r4[0]; sh[mt][nt][1] = r4[1];
        sh[mt][nt + 1][0] = r4[2]; sh[mt][nt + 1][1] = r4[3];
      }
    }
    uint32_t kb[2][4];
    ldsm4u(kb[0], K + (uint32_t)(fa2Kv32(lane & 7, (lane >> 3) * 8) * 2));
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int cur = nt & 1;
      if (nt + 1 < 4) ldsm4u(kb[cur ^ 1], K + (uint32_t)(fa2Kv32((nt + 1) * 8 + (lane & 7), (lane >> 3) * 8) * 2));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        mma16816h(sh[mt][nt], qa[mt][0], kb[cur][0], kb[cur][1]);
        mma16816h(sh[mt][nt], qa[mt][1], kb[cur][2], kb[cur][3]);
      }
    }
    // Mask tail keys j >= n to exact -Inf AFTER QK^T so masked keys stay -Inf even if Q holds Inf.
    if (isLast) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int jg = j0 + nt * 8 + tig * 2;
          if (jg >= n) {
            sh[mt][nt][0] = 0xFC00FC00u;
            sh[mt][nt][1] = 0xFC00FC00u;
          } else if (jg + 1 >= n) {
            sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u;
            sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u;
          }
        }
    }
    uint32_t vb[2][4];
#if LF_FG2R_PVSKIP
    if constexpr (!PVSKIP) {
      ldsm4tu(vb[0], V + (uint32_t)(fa2Kv32(((lane >> 3) & 1) * 8 + (lane & 7), (lane >> 4) * 8) * 2));
    }
#else
    ldsm4tu(vb[0], V + (uint32_t)(fa2Kv32(((lane >> 3) & 1) * 8 + (lane & 7), (lane >> 4) * 8) * 2));
#endif

    uint32_t bm[MT], overBits = 0u;
#if LF_FG2R_PVSKIP
    uint32_t keepBits = 0u;
#endif
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      __half2 x0 = asH2(sh[mt][0][0]), x1 = asH2(sh[mt][0][1]);
#pragma unroll
      for (int nt = 1; nt < 4; ++nt) {
        x0 = __hmax2_nan(x0, asH2(sh[mt][nt][0]));
        x1 = __hmax2_nan(x1, asH2(sh[mt][nt][1]));
      }
      bm[mt] = asU32(__hmax2_nan(asH2(__byte_perm(asU32(x0), asU32(x1), 0x5410u)),
                                 asH2(__byte_perm(asU32(x0), asU32(x1), 0x7632u))));
      overBits |= asU32(__hgtu2(__hsub2(asH2(bm[mt]), mxh[mt]), h4));
#if LF_FG2R_PVSKIP
      if constexpr (PVSKIP) {
        // __hgeu2 returns true on NaN/unordered, so NaN/Inf tiles are never skipped and
        // still reach the epilogue's exact FP32 fallback check.
        keepBits |= asU32(__hgeu2(__hsub2(asH2(bm[mt]), mxh[mt]), hNegTau));
      }
#endif
    }
#if LF_FG2R_PVSKIP
    if constexpr (PVSKIP) {
      if (!isFirst && !__any_sync(0xffffffffu, keepBits != 0u)) return;
      ldsm4tu(vb[0], V + (uint32_t)(fa2Kv32(((lane >> 3) & 1) * 8 + (lane & 7), (lane >> 4) * 8) * 2));
    }
#endif
    if (isFirst || __any_sync(~0u, overBits != 0u)) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        uint32_t m = bm[mt];
        m = asU32(__hmax2_nan(asH2(m), asH2(__shfl_xor_sync(~0u, m, 1))));
        m = asU32(__hmax2_nan(asH2(m), asH2(__shfl_xor_sync(~0u, m, 2))));
        const __half2 nm = isFirst ? asH2(m) : __hmax2_nan(mxh[mt], asH2(m));
        if (!isFirst) {
          const uint32_t sc2 = ex2h2(asU32(__hsub2(mxh[mt], nm)));
          const __half2 hc0 = asH2(__byte_perm(sc2, sc2, 0x1010u));
          const __half2 hc1 = asH2(__byte_perm(sc2, sc2, 0x3232u));
#pragma unroll
          for (int et = 0; et < 4; ++et) {
            o[mt][et][0] = asU32(__hmul2(asH2(o[mt][et][0]), hc0));
            o[mt][et][1] = asU32(__hmul2(asH2(o[mt][et][1]), hc1));
          }
          const float2 cf = __half22float2(asH2(sc2));
          lsum0[mt] *= cf.x;
          lsum2[mt] *= cf.y;
        }
        mxh[mt] = nm;
        const uint32_t nmu = asU32(nm);
        hm0[mt] = __byte_perm(nmu, nmu, 0x1010u);
        hm1[mt] = __byte_perm(nmu, nmu, 0x3232u);
      }
    }

    uint32_t lshTile[MT][2] = {};
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      uint32_t pa[MT][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        // Center score by hm first, then subtract 8.0h: avoids FP16 rounding/overflow loss in half(hm + 8)
        // at large finite biases (e.g. +16384 or +65504).
        pa[mt][0] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2 * t][0]),     asH2(hm0[mt])), h8)));
        pa[mt][1] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2 * t][1]),     asH2(hm1[mt])), h8)));
        pa[mt][2] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2 * t + 1][0]), asH2(hm0[mt])), h8)));
        pa[mt][3] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2 * t + 1][1]), asH2(hm1[mt])), h8)));
      }
#pragma unroll
      for (int et = 0; et < 4; et += 2) {
        const int cur = (t * 2 + (et >> 1)) & 1;
        if (et + 2 < 4)
          ldsm4tu(vb[cur ^ 1], V + (uint32_t)(fa2Kv32(t * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), (et + 2 + (lane >> 4)) * 8) * 2));
        else if (t + 1 < 2)
          ldsm4tu(vb[cur ^ 1], V + (uint32_t)(fa2Kv32((t + 1) * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), (lane >> 4) * 8) * 2));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          mma16816h(o[mt][et], pa[mt], vb[cur][0], vb[cur][1]);
          mma16816h(o[mt][et + 1], pa[mt], vb[cur][2], vb[cur][3]);
        }
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        lshTile[mt][0] = asU32(__hadd2(asH2(lshTile[mt][0]), __hadd2(asH2(pa[mt][0]), asH2(pa[mt][2]))));
        lshTile[mt][1] = asU32(__hadd2(asH2(lshTile[mt][1]), __hadd2(asH2(pa[mt][1]), asH2(pa[mt][3]))));
      }
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const float2 f0 = __half22float2(asH2(lshTile[mt][0]));
      const float2 f1 = __half22float2(asH2(lshTile[mt][1]));
      lsum0[mt] += f0.x + f0.y;
      lsum2[mt] += f1.x + f1.y;
    }
  };

#if LF_FG2R_PVSKIP
  if constexpr (PVSKIP) {
    for (int tile = 0; tile < tiles - 1; ++tile) {
      const int st = tile & 1;
      const int tCur = pickTile(tile);
      const int tNxt = pickTile(tile + 1);
      cpWait<0>();
      __syncthreads();
      issueTileIdx(tNxt, st ^ 1);
      if (warpLive) computeTile(st, tile == 0, (tCur * BK + BK > n), tCur * BK);
    }
    {
      const int last = tiles - 1, st = last & 1;
      const int tCur = pickTile(last);
      cpWait<0>();
      __syncthreads();
      issueGate(st ^ 1);
      if (warpLive) computeTile(st, last == 0, (tCur * BK + BK > n), tCur * BK);
    }
  } else
#endif
  {
    for (int tile = 0; tile < tiles - 1; ++tile) {
      const int st = tile & 1;
      cpWait<0>();
      __syncthreads();
      if (tile + 2 < tiles || (tiles * BK == n)) issueFast(st ^ 1);
      else issueLast((tile + 1) * BK, st ^ 1);
      if (warpLive) computeTile(st, tile == 0, false, 0);
    }
    {
      const int last = tiles - 1, st = last & 1;
      cpWait<0>();
      __syncthreads();
      issueGate(st ^ 1);
      if (warpLive) computeTile(st, last == 0, (tiles * BK > n), last * BK);
    }
  }

  cpWait<0>();
  __syncthreads();
  if (!warpLive || !live) return;
  const half* G = (const half*)(smem + (size_t)(tiles & 1) * STAGE) + (size_t)rg * BQ * D;
  half* Ys = (half*)(smem + (size_t)((tiles - 1) & 1) * STAGE) + (size_t)(tid >> 5) * 32 * 40;
  bool bad = false;      // (a 16-bit sum past its range stays Inf or NaN to here: the fold then runs again with 32-bit sums - CODEX)
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    float s0 = lsum0[mt], s1 = lsum2[mt];
    s0 += __shfl_xor_sync(~0u, s0, 1); s0 += __shfl_xor_sync(~0u, s0, 2);
    s1 += __shfl_xor_sync(~0u, s1, 1); s1 += __shfl_xor_sync(~0u, s1, 2);
    const float inv0 = 1.f / s0, inv1 = 1.f / s1;
    if (q0 + warp * 32 + mt * 16 + g < n) bad |= !isfinite(s0) || !(s0 > 0.f);
    if (q0 + warp * 32 + mt * 16 + g + 8 < n) bad |= !isfinite(s1) || !(s1 > 0.f);
    const int r0 = warp * 32 + mt * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 f0 = __half22float2(asH2(o[mt][et][0])), f1 = __half22float2(asH2(o[mt][et][1]));
      const float2 a = __half22float2(*reinterpret_cast<const half2*>(G + r0 * D + e));
      const float2 b2 = __half22float2(*reinterpret_cast<const half2*>(G + r1 * D + e));
      const float y00 = f0.x * inv0 * sigmH(a.x), y01 = f0.y * inv0 * sigmH(a.y);
      const float y10 = f1.x * inv1 * sigmH(b2.x), y11 = f1.y * inv1 * sigmH(b2.y);
      // (what is stored must be finite in 16 bits: 65,520 rounds up to Inf; a NaN fails the comparison too)
      if (q0 + r0 < n) bad |= !(fabsf(y00) < 65520.f) || !(fabsf(y01) < 65520.f);
      if (q0 + r1 < n) bad |= !(fabsf(y10) < 65520.f) || !(fabsf(y11) < 65520.f);
      if constexpr (std::is_same_v<OT, half>) {
        *reinterpret_cast<half2*>(Ys + (mt * 16 + g) * 40 + e)     = __floats2half2_rn(y00, y01);
        *reinterpret_cast<half2*>(Ys + (mt * 16 + g + 8) * 40 + e) = __floats2half2_rn(y10, y11);
      } else {
        *reinterpret_cast<__nv_bfloat162*>(Ys + (mt * 16 + g) * 40 + e)     = __floats2bfloat162_rn(y00, y01);
        *reinterpret_cast<__nv_bfloat162*>(Ys + (mt * 16 + g + 8) * 40 + e) = __floats2bfloat162_rn(y10, y11);
      }
    }
  }
  if (__any_sync(~0u, bad) && lane == 0 && ovf) atomicExch(ovf, 1u);
  __syncwarp();
#pragma unroll
  for (int r0 = 0; r0 < 32; r0 += 8) {
    const int r = r0 + (lane >> 2), c = (lane & 3) * 8, i = q0 + warp * 32 + r;
    if (i < n)
      *reinterpret_cast<uint4*>(out + rl * outRowStride + (size_t)i * outPosStride + h * D + c) =
          *reinterpret_cast<const uint4*>(Ys + r * 40 + c);
  }
#else
  (void)qkvg; (void)bias; (void)biasStride; (void)out; (void)n; (void)heads; (void)scale; (void)qBias;
  (void)rowsTotal; (void)rowStride; (void)posStride; (void)outRowStride; (void)outPosStride; (void)sw; (void)ovf;
#endif
}

static constexpr int MAX_DEVS = 32;
static std::atomic<int> s_state[MAX_DEVS] = {
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1
};

static bool probeAndConfigure(int dev) {
  int maj = 0, min = 0, perSm = 0, maxOpt = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      maj * 10 + min != 86 ||
      cudaDeviceGetAttribute(&perSm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&maxOpt, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess ||
      (size_t)perSm < (size_t)4 * (SMEM + 1024) || (size_t)maxOpt < SMEM) {
    (void)cudaGetLastError();
    return false;
  }
  cudaFuncAttributes a0{}, a1{}, a2{}, a3{};
  const bool ok =
      cudaFuncGetAttributes(&a0, flashGrid2RSm86K<half, false>) == cudaSuccess && a0.binaryVersion == 86 && a0.ptxVersion >= 86 && a0.numRegs > 4 &&
      cudaFuncGetAttributes(&a1, flashGrid2RSm86K<half, true>) == cudaSuccess && a1.binaryVersion == 86 && a1.ptxVersion >= 86 && a1.numRegs > 4 &&
      cudaFuncGetAttributes(&a2, flashGrid2RSm86K<__nv_bfloat16, false>) == cudaSuccess && a2.binaryVersion == 86 && a2.ptxVersion >= 86 && a2.numRegs > 4 &&
      cudaFuncGetAttributes(&a3, flashGrid2RSm86K<__nv_bfloat16, true>) == cudaSuccess && a3.binaryVersion == 86 && a3.ptxVersion >= 86 && a3.numRegs > 4
#if LF_FG2R_PVSKIP
      && cudaFuncGetAttributes(&a0, flashGrid2RSm86K<half, false, true>) == cudaSuccess && a0.binaryVersion == 86 && a0.ptxVersion >= 86 && a0.numRegs > 4 &&
      cudaFuncGetAttributes(&a1, flashGrid2RSm86K<half, true, true>) == cudaSuccess && a1.binaryVersion == 86 && a1.ptxVersion >= 86 && a1.numRegs > 4 &&
      cudaFuncGetAttributes(&a2, flashGrid2RSm86K<__nv_bfloat16, false, true>) == cudaSuccess && a2.binaryVersion == 86 && a2.ptxVersion >= 86 && a2.numRegs > 4 &&
      cudaFuncGetAttributes(&a3, flashGrid2RSm86K<__nv_bfloat16, true, true>) == cudaSuccess && a3.binaryVersion == 86 && a3.ptxVersion >= 86 && a3.numRegs > 4
#endif
      ;
  if (!ok) {
    (void)cudaGetLastError();
    return false;
  }
  const bool setOk =
      cudaFuncSetAttribute(flashGrid2RSm86K<half, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) == cudaSuccess &&
      cudaFuncSetAttribute(flashGrid2RSm86K<half, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) == cudaSuccess &&
      cudaFuncSetAttribute(flashGrid2RSm86K<__nv_bfloat16, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) == cudaSuccess &&
      cudaFuncSetAttribute(flashGrid2RSm86K<__nv_bfloat16, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) == cudaSuccess
#if LF_FG2R_PVSKIP
      && cudaFuncSetAttribute(flashGrid2RSm86K<half, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) == cudaSuccess &&
      cudaFuncSetAttribute(flashGrid2RSm86K<half, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) == cudaSuccess &&
      cudaFuncSetAttribute(flashGrid2RSm86K<__nv_bfloat16, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) == cudaSuccess &&
      cudaFuncSetAttribute(flashGrid2RSm86K<__nv_bfloat16, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) == cudaSuccess
#endif
      ;
  if (!setOk) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

bool ready(bool capturing) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= MAX_DEVS) {
    (void)cudaGetLastError();
    return false;
  }
  const int cur = s_state[dev].load(std::memory_order_acquire);
  if (cur >= 0) return cur != 0;
  if (capturing) return false;
  const int res = probeAndConfigure(dev) ? 1 : 0;
  s_state[dev].store(res, std::memory_order_release);
  return res != 0;
}

void warm() { (void)ready(false); }

template <class OT>
static void launchImpl(const half* qkvg, const half* bias, int biasStride, OT* out,
                       int n, int heads, float scale, const float* qBias, size_t rows,
                       size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                       int sw, unsigned* ovf, cudaStream_t stream
#if LF_FG2R_PVSKIP
                       , bool pvSkip
#endif
                       ) {
#if LF_FG2R_QK16
  if constexpr (std::is_same_v<OT, half>) {
    if (fg2r86_qk16::tryLaunchHalf(qkvg, bias, biasStride, out, n, heads, scale, qBias, rows,
                                   rowStride, posStride, outRowStride, outPosStride, sw, ovf, stream))
      return;
  } else {
    if (fg2r86_qk16::tryLaunchBf16(qkvg, bias, biasStride, out, n, heads, scale, qBias, rows,
                                   rowStride, posStride, outRowStride, outPosStride, sw, ovf, stream))
      return;
  }
#endif
  const size_t per = (size_t)(65535 / heads) * RR;
  for (size_t at = 0; at < rows; at += per) {
    const size_t r = std::min(per, rows - at);
    dim3 grid((unsigned)((n + BQ - 1) / BQ), (unsigned)((r + RR - 1) / RR * heads));
#if LF_FG2R_PVSKIP
    if (pvSkip) {
      if (qBias) {
        flashGrid2RSm86K<OT, true, true><<<grid, 128, SMEM, stream>>>(
            qkvg + at * rowStride, bias, biasStride, out + at * outRowStride, n, heads, scale, qBias, r,
            rowStride, posStride, outRowStride, outPosStride, sw, ovf);
      } else {
        flashGrid2RSm86K<OT, false, true><<<grid, 128, SMEM, stream>>>(
            qkvg + at * rowStride, bias, biasStride, out + at * outRowStride, n, heads, scale, nullptr, r,
            rowStride, posStride, outRowStride, outPosStride, sw, ovf);
      }
      continue;
    }
#endif
    if (qBias) {
      flashGrid2RSm86K<OT, true><<<grid, 128, SMEM, stream>>>(
          qkvg + at * rowStride, bias, biasStride, out + at * outRowStride, n, heads, scale, qBias, r,
          rowStride, posStride, outRowStride, outPosStride, sw, ovf);
    } else {
      flashGrid2RSm86K<OT, false><<<grid, 128, SMEM, stream>>>(
          qkvg + at * rowStride, bias, biasStride, out + at * outRowStride, n, heads, scale, nullptr, r,
          rowStride, posStride, outRowStride, outPosStride, sw, ovf);
    }
  }
}

void launchHalf(const half* qkvg, const half* bias, int biasStride, half* out,
                int n, int heads, float scale, const float* qBias, size_t rows,
                size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                int sw, unsigned* ovf, cudaStream_t stream
#if LF_FG2R_PVSKIP
                , bool pvSkip
#endif
                ) {
#if LF_FG2R_PVSKIP
  launchImpl<half>(qkvg, bias, biasStride, out, n, heads, scale, qBias, rows,
                   rowStride, posStride, outRowStride, outPosStride, sw, ovf, stream, pvSkip);
#else
  launchImpl<half>(qkvg, bias, biasStride, out, n, heads, scale, qBias, rows,
                   rowStride, posStride, outRowStride, outPosStride, sw, ovf, stream);
#endif
}

void launchBf16(const half* qkvg, const half* bias, int biasStride, __nv_bfloat16* out,
                int n, int heads, float scale, const float* qBias, size_t rows,
                size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                int sw, unsigned* ovf, cudaStream_t stream
#if LF_FG2R_PVSKIP
                , bool pvSkip
#endif
                ) {
#if LF_FG2R_PVSKIP
  launchImpl<__nv_bfloat16>(qkvg, bias, biasStride, out, n, heads, scale, qBias, rows,
                            rowStride, posStride, outRowStride, outPosStride, sw, ovf, stream, pvSkip);
#else
  launchImpl<__nv_bfloat16>(qkvg, bias, biasStride, out, n, heads, scale, qBias, rows,
                            rowStride, posStride, outRowStride, outPosStride, sw, ovf, stream);
#endif
}
}  // namespace fg2r86
#endif
