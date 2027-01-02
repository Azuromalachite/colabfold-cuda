// flash80_v2.cuh - Ampere (sm_80 A100/A30, sm_86/sm_87) zero-spill pure-16bit D=32 pair grid attention
// (64x2, BK=32) for short/medium sequences (n < 768).
//
// Why this beats flashGrid2R<32,2,48> and flashGrid2R64K on sm_80 for n < 768:
//   - flashGrid2R<32,2,48,2,2,SPEC,A16> spills 40 B (STL=5, LDL=5) on sm_80 at 4c/16w with padded Bias (LDB=56).
//   - flashGrid2R64K (64x2 BK=64, 48 KB) uses 143 regs -> capped at 3c/12w (12 warps/SM) on sm_80 and incurs
//     BK=64 key-tile tail padding at short/mid lengths (N=261, 400, 600).
//   - flashGrid80_64x2K (64x2 BK=32, 24 KB SMEM, 126 regs, 0 B spills, STL=0/LDL=0) seats 4 CTAs/SM = 16 warps/SM
//     on sm_80 with bank-conflict-free XOR-swizzled Bias (LDB=32), peeled last tile, coalesced Q prologue,
//     overlapped cp.async gate prefetch, and linear epilogue.
//   - Preserves LF_SPEC_RISE16 (4.f) + 2-step (__hsub2(__hsub2(s, hm), h8)) FP16 accumulator overflow safety.
//   - Gated to n < 768 and Ampere (80 <= cc < 89); long sequences (n >= 768) and sm_89/90a/100a/120a stay on
//     existing paths.
//   - Compile-time switch: -DLF_FLASH80_V2=0 compiles out completely.
#pragma once
#include "kshard.h"

#ifndef LF_FLASH80_V2
#define LF_FLASH80_V2 1
#endif

#if LF_FLASH80_V2

namespace flash80v2 {

__device__ __forceinline__ uint32_t b32Off(int row, int c8) {
  return (uint32_t)((row << 6) | ((c8 ^ ((row >> 1) & 3)) << 4));
}
__device__ __forceinline__ void cp16u(uint32_t d, const void* s, bool ok) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(s), "r"(ok ? 16 : 0) : "memory");
#else
  (void)d; (void)s; (void)ok;
#endif
}
__device__ __forceinline__ void ldsm4u(uint32_t* r, uint32_t a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
#else
  (void)r; (void)a;
#endif
}
__device__ __forceinline__ void ldsm4tu(uint32_t* r, uint32_t a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
#else
  (void)r; (void)a;
#endif
}

// =========================================================================
// D = 32 Pure-16bit sm_80 Kernel: WARPS=2, RR=2, MT=2, BQ=64, BK=32, A16=true
//   24 KB SMEM (2 x 12 KB), 128 threads, 4 CTAs/SM = 16 warps/SM on sm_80
//   (3 CTAs/SM = 12 warps/SM on 100 KB sm_86), 0 B stack/spills.
// =========================================================================
template <class OT>
__global__ void __launch_bounds__(128, fitBlocks(4, 24576))
flashGrid80_64x2K(const half* __restrict__ qkvg, const half* __restrict__ bias,
                  int biasStride, OT* __restrict__ out, int n, int heads, float scale, const float* __restrict__ qBias,
                  size_t rowsTotal, size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride, int sw)
#if LF_OWN(4)
{
  if constexpr (LF_NEVER_INT8) LF_TRAP      // run32 uses the same bounds: bf16Kernels() and 80 <= cc < 89
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int D = 32, WARPS = 2, RR = 2, MT = 2, BK = 32, BQ = 64, LDK = 32, LDB = 32;
  constexpr int NT = 128, NTR = 64;
  constexpr size_t STAGE = (size_t)RR * 2 * BK * LDK * 2 + (size_t)BQ * LDB * 2;  // 12,288 B
  static_assert(2 * STAGE == 24576, "2-stage SMEM is exact 24 KB");
  static_assert((size_t)RR * BQ * D * 2 <= STAGE, "Q/gate buffer fits in idle stage");
  static_assert((size_t)WARPS * RR * 32 * 40 * 2 <= STAGE, "linear epilogue fits in idle stage");
  extern __shared__ __align__(16) unsigned char smem[];

  const int tid = (int)threadIdx.x;
  const int rg = tid / NTR, tr = tid % NTR;
  const int warp = tr >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const unsigned perHead = (unsigned)((rowsTotal + RR - 1) / RR);
  unsigned b = blockIdx.y, qt = blockIdx.x;
  if (sw > 0) {
    const unsigned nq = gridDim.x, L = blockIdx.y * nq + blockIdx.x, phb = perHead * nq;
    const unsigned r = L % phb, group = r / ((unsigned)sw * nq), within = r % ((unsigned)sw * nq);
    const unsigned left = perHead - group * (unsigned)sw, gsz = left < (unsigned)sw ? left : (unsigned)sw;
    b = (L / phb) * perHead + group * (unsigned)sw + within % gsz; qt = within / gsz;
  } else if (sw < 0) {
    b = (blockIdx.y % (unsigned)heads) * perHead + blockIdx.y / (unsigned)heads; qt = blockIdx.x;
  }
  const int h = (int)(b / perHead);
  size_t rl = (size_t)(b % perHead) * RR + rg;
  const bool live = rl < rowsTotal;
  if (!live) rl = rowsTotal - 1;
  const int Wd = heads * D;
  const half* base = qkvg + rl * rowStride + h * D;
  const int q0 = (int)qt * BQ;
  const half* biasHead = bias + (size_t)h * n * biasStride;

  constexpr int KV_PER = (BK * 4) / NTR, KV_ROW_STEP = NTR / 4;
  constexpr int B_PER = (BQ * 4) / NT, B_ROW_STEP = NT / 4;
  static_assert((BK * 4) % NTR == 0 && (BQ * 4) % NT == 0, "clean chunk partitioning");

  const int kvRow0 = tr >> 2, kvCol0 = (tr & 3) * 8;
  const uint32_t smBase = (uint32_t)__cvta_generic_to_shared(smem);
  const uint32_t kvSm0 = smBase + (uint32_t)((rg * 2 * BK * LDK + fa2Kv<32>(kvRow0, kvCol0)) * 2);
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
    constexpr int G_PER = (BQ * 4) / NTR;
#pragma unroll
    for (int k = 0; k < G_PER; ++k) {
      const int qr = kvRow0 + k * KV_ROW_STEP, i = q0 + qr;
      const bool ok = i < n;
      cp16u(gBase + (uint32_t)((qr * D + kvCol0) * 2), ok ? (base + (size_t)i * posStride + 3 * Wd + kvCol0) : base, ok);
    }
    cpCommit();
  };

  const int tiles = (n + BK - 1) / BK;
  if (n >= BK) issueFast(0);
  else issueLast(0, 0);

  const bool warpLive = q0 + warp * 16 * MT < n;
  uint32_t qa[MT][2][4];
  if (!qBias) {
    half* Qs = (half*)(smem + STAGE) + rg * BQ * D;
    constexpr int Q_PER = (BQ * 4) / NTR;
#pragma unroll
    for (int k = 0; k < Q_PER; ++k) {
      const int qr = kvRow0 + k * KV_ROW_STEP, i = q0 + qr;
      const uint4 v = (i < n) ? *reinterpret_cast<const uint4*>(base + (size_t)i * posStride + kvCol0) : make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4*>(Qs + fa2Kv<32>(qr, kvCol0)) = v;
    }
    __syncthreads();
    const __half2 hsc = __float2half2_rn(scale * LOG2E);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int qr = warp * 16 * MT + mt * 16 + (lane & 15);
      ldsm4u(qa[mt][0], (uint32_t)__cvta_generic_to_shared(Qs + fa2Kv<32>(qr, (lane >> 4) * 8)));
      ldsm4u(qa[mt][1], (uint32_t)__cvta_generic_to_shared(Qs + fa2Kv<32>(qr, 16 + (lane >> 4) * 8)));
#pragma unroll
      for (int ks = 0; ks < 2; ++ks)
#pragma unroll
        for (int e = 0; e < 4; ++e) qa[mt][ks][e] = asU32(__hmul2(asH2(qa[mt][ks][e]), hsc));
    }
  } else {
    auto q2 = [&](int i, int e) -> uint32_t {
      if (i >= n) return 0u;
      float2 f = __half22float2(*reinterpret_cast<const half2*>(base + (size_t)i * posStride + e));
      f.x += qBias[h * D + e]; f.y += qBias[h * D + e + 1];
      return pack2(f.x * scale * LOG2E, f.y * scale * LOG2E);
    };
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int i0 = q0 + warp * 16 * MT + mt * 16 + g;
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
  for (int mt = 0; mt < MT; ++mt) { mxh[mt] = asH2(0xFBFFFBFFu); hm0[mt] = hm1[mt] = 0xFBFFFBFFu; }
  const __half2 h4 = __float2half2_rn(LF_SPEC_RISE16), h8 = __float2half2_rn(8.f);

  auto computeTile = [&](int st, bool isFirst, bool isLast, int j0) {
    const uint32_t stBase = smBase + (st ? (uint32_t)STAGE : 0u);
    const uint32_t K = stBase + (uint32_t)(rg * 2 * BK * LDK * 2);
    const uint32_t V = K + (uint32_t)(BK * LDK * 2);
    const uint32_t B = stBase + (uint32_t)(RR * 2 * BK * LDK * 2);
    uint32_t sh[MT][4][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int brow = warp * 16 * MT + mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
      for (int nt = 0; nt < 4; nt += 2) {
        uint32_t r4[4];
        ldsm4u(r4, B + b32Off(brow, nt + (lane >> 4)));
        sh[mt][nt][0] = r4[0]; sh[mt][nt][1] = r4[1]; sh[mt][nt + 1][0] = r4[2]; sh[mt][nt + 1][1] = r4[3];
      }
    }
    uint32_t kb[2][4];
    ldsm4u(kb[0], K + (uint32_t)(fa2Kv<32>(lane & 7, (lane >> 3) * 8) * 2));
    if (isLast) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int jg = j0 + nt * 8 + tig * 2;
          if (jg >= n) { sh[mt][nt][0] = 0xFC00FC00u; sh[mt][nt][1] = 0xFC00FC00u; }
          else if (jg + 1 >= n) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u; }
        }
    }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int cur = nt & 1;
      if (nt + 1 < 4) ldsm4u(kb[cur ^ 1], K + (uint32_t)(fa2Kv<32>((nt + 1) * 8 + (lane & 7), (lane >> 3) * 8) * 2));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        mma16816h(sh[mt][nt], qa[mt][0], kb[cur][0], kb[cur][1]);
        mma16816h(sh[mt][nt], qa[mt][1], kb[cur][2], kb[cur][3]);
      }
    }
    uint32_t vb[2][4];
    ldsm4tu(vb[0], V + (uint32_t)(fa2Kv<32>(((lane >> 3) & 1) * 8 + (lane & 7), (lane >> 4) * 8) * 2));

    uint32_t bm[MT], overBits = 0u;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      __half2 x0 = asH2(sh[mt][0][0]), x1 = asH2(sh[mt][0][1]);
#pragma unroll
      for (int nt = 1; nt < 4; ++nt) { x0 = __hmax2(x0, asH2(sh[mt][nt][0])); x1 = __hmax2(x1, asH2(sh[mt][nt][1])); }
      bm[mt] = asU32(__hmax2(asH2(__byte_perm(asU32(x0), asU32(x1), 0x5410u)), asH2(__byte_perm(asU32(x0), asU32(x1), 0x7632u))));
      overBits |= asU32(__hgt2(__hsub2(asH2(bm[mt]), mxh[mt]), h4));
    }
    if (isFirst || __any_sync(~0u, overBits != 0u)) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        uint32_t m = bm[mt];
        m = asU32(__hmax2(asH2(m), asH2(__shfl_xor_sync(~0u, m, 1))));
        m = asU32(__hmax2(asH2(m), asH2(__shfl_xor_sync(~0u, m, 2))));
        const __half2 nm = isFirst ? asH2(m) : __hmax2(mxh[mt], asH2(m));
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
          lsum0[mt] *= cf.x; lsum2[mt] *= cf.y;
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
        pa[mt][0] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2 * t][0]),     asH2(hm0[mt])), h8)));
        pa[mt][1] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2 * t][1]),     asH2(hm1[mt])), h8)));
        pa[mt][2] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2 * t + 1][0]), asH2(hm0[mt])), h8)));
        pa[mt][3] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2 * t + 1][1]), asH2(hm1[mt])), h8)));
        mma16816h(lshTile[mt], pa[mt], ONES_H2, ONES_H2);
      }
#pragma unroll
      for (int et = 0; et < 4; et += 2) {
        const int cur = (t * 2 + (et >> 1)) & 1;
        if (et + 2 < 4) ldsm4tu(vb[cur ^ 1], V + (uint32_t)(fa2Kv<32>(t * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), (et + 2 + (lane >> 4)) * 8) * 2));
        else if (t + 1 < 2) ldsm4tu(vb[cur ^ 1], V + (uint32_t)(fa2Kv<32>((t + 1) * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), (lane >> 4) * 8) * 2));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          mma16816h(o[mt][et], pa[mt], vb[cur][0], vb[cur][1]);
          mma16816h(o[mt][et + 1], pa[mt], vb[cur][2], vb[cur][3]);
        }
      }
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      lsum0[mt] += __low2float(asH2(lshTile[mt][0]));
      lsum2[mt] += __low2float(asH2(lshTile[mt][1]));
    }
  };

  for (int tile = 0; tile < tiles - 1; ++tile) {
    const int st = tile & 1;
    cpWait<0>(); __syncthreads();
    if (tile + 2 < tiles || (tiles * BK == n)) issueFast(st ^ 1);
    else issueLast((tile + 1) * BK, st ^ 1);
    if (warpLive) computeTile(st, tile == 0, false, 0);
  }
  {
    const int last = tiles - 1, st = last & 1;
    cpWait<0>(); __syncthreads();
    issueGate(st ^ 1);
    if (warpLive) computeTile(st, last == 0, (tiles * BK > n), last * BK);
  }

  cpWait<0>();
  __syncthreads();
  if (!warpLive || !live) return;
  const half* G = (const half*)(smem + (size_t)(tiles & 1) * STAGE) + (size_t)rg * BQ * D;
  half* Ys = (half*)(smem + (size_t)((tiles - 1) & 1) * STAGE) + (size_t)(tid >> 5) * 32 * 40;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const float inv0 = 1.f / lsum0[mt], inv1 = 1.f / lsum2[mt];
    const int r0 = warp * 32 + mt * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 f0 = __half22float2(asH2(o[mt][et][0])), f1 = __half22float2(asH2(o[mt][et][1]));
      const float2 a = __half22float2(*reinterpret_cast<const half2*>(G + r0 * D + e));
      const float2 b2 = __half22float2(*reinterpret_cast<const half2*>(G + r1 * D + e));
      const float y00 = f0.x * inv0 * sigmH(a.x), y01 = f0.y * inv0 * sigmH(a.y);
      const float y10 = f1.x * inv1 * sigmH(b2.x), y11 = f1.y * inv1 * sigmH(b2.y);
      if constexpr (std::is_same_v<OT, half>) {
        *reinterpret_cast<half2*>(Ys + (mt * 16 + g) * 40 + e)     = __floats2half2_rn(y00, y01);
        *reinterpret_cast<half2*>(Ys + (mt * 16 + g + 8) * 40 + e) = __floats2half2_rn(y10, y11);
      } else {
        *reinterpret_cast<__nv_bfloat162*>(Ys + (mt * 16 + g) * 40 + e)     = __floats2bfloat162_rn(y00, y01);
        *reinterpret_cast<__nv_bfloat162*>(Ys + (mt * 16 + g + 8) * 40 + e) = __floats2bfloat162_rn(y10, y11);
      }
    }
  }
  __syncwarp();
#pragma unroll
  for (int r0 = 0; r0 < 32; r0 += 8) {
    const int r = r0 + (lane >> 2), c = (lane & 3) * 8, i = q0 + warp * 32 + r;
    if (i < n)
      *reinterpret_cast<uint4*>(out + rl * outRowStride + (size_t)i * outPosStride + h * D + c) = *reinterpret_cast<const uint4*>(Ys + r * 40 + c);
  }
#else
  (void)qkvg; (void)bias; (void)biasStride; (void)out; (void)n; (void)heads; (void)scale; (void)qBias;
  (void)rowsTotal; (void)rowStride; (void)posStride; (void)outRowStride; (void)outPosStride; (void)sw;
  __trap();
#endif
}
#else
;
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__global__ void __launch_bounds__(32) fl80v2Sm80PlusProbeK() LF_PROBE
#else
__global__ void fl80v2Sm80PlusProbeK() LF_PROBE
#endif
template <class OT>
inline bool ready32(int bytes) {
  static LF_TLS int state = 0;  // 0 unprobed, 1 ready, -1 unavailable
  if (state != 0) return state > 0;
  if (capturingNow() || !fitsSmem(bytes)) return false;
  cudaFuncAttributes pa{}, ka{};
  if (cudaFuncGetAttributes(&pa, (const void*)fl80v2Sm80PlusProbeK) != cudaSuccess ||
      cudaFuncGetAttributes(&ka, (const void*)flashGrid80_64x2K<OT>) != cudaSuccess) {
    (void)cudaGetLastError();
    state = -1;
    return false;
  }
  if (pa.maxThreadsPerBlock != 32 ||
      pa.ptxVersion < 80 || pa.binaryVersion < 80 ||
      ka.ptxVersion < 80 || ka.binaryVersion < 80) {
    state = -1;
    return false;
  }
  // Raised, never lowered, under a per-instantiation lock (matching smemAttrNamed).
  static std::mutex mu;
  std::lock_guard<std::mutex> hold(mu);
  if (cudaFuncGetAttributes(&ka, (const void*)flashGrid80_64x2K<OT>) != cudaSuccess) {
    (void)cudaGetLastError();
    state = -1;
    return false;
  }
  if (ka.maxDynamicSharedSizeBytes < bytes) {
    if (cudaFuncSetAttribute(flashGrid80_64x2K<OT>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess) {
      (void)cudaGetLastError();
      state = -1;
      return false;
    }
  }
  state = 1;
  return true;
}

template <class OT>
inline bool run32(const half* qkvg, const half* bias, int stride, OT* out, int n, int heads, size_t rows,
                  float scale, const float* qBias, size_t rowStride = 0, size_t posStride = 0,
                  size_t outRowStride = 0, size_t outPosStride = 0) {
  static_assert(std::is_same_v<OT, half> || std::is_same_v<OT, __nv_bfloat16>, "OT must be half or __nv_bfloat16");
  const int cc = ccOf();
  if (!bf16Kernels() || cc < 80 || cc >= 89 || !bias || n <= 0 || n >= 768 || heads <= 0 || rows == 0 || (stride % 8) != 0)
    return false;
  const size_t W = (size_t)heads * 32;
  if (!posStride) { rowStride = (size_t)n * 4 * W; posStride = 4 * W; outRowStride = (size_t)n * W; outPosStride = W; }
  if ((rowStride % 8) != 0 || (posStride % 8) != 0 || (outRowStride % 8) != 0 || (outPosStride % 8) != 0) return false;
  if ((((uintptr_t)qkvg | (uintptr_t)bias | (uintptr_t)out) & 15) != 0) return false;
  constexpr int BYTES = 24576;
  if (!ready32<OT>(BYTES)) return false;
  const int runHeads =
#if LF_DEAD_QK_HEADS && defined(LF_AF3_MAIN_TU)
      deadqk::activeHeads(heads);
#else
      heads;
#endif
  const int sw = (runHeads < heads && FA2_SW_SMALL < 0) ? 0 : FA2_SW_SMALL;
  const size_t per = (size_t)(65535 / runHeads) * 2;
  for (size_t at = 0; at < rows; at += per) {
    const size_t r = std::min(per, rows - at);
    dim3 grid((unsigned)((n + 63) / 64), (unsigned)((r + 1) / 2 * runHeads));
    if constexpr (std::is_same_v<OT, half>) {
      flashGrid80_64x2K<half><<<grid, 128, BYTES, STREAM>>>(
          qkvg + at * rowStride, bias, stride, out + at * outRowStride, n, heads, scale, qBias, r,
          rowStride, posStride, outRowStride, outPosStride, sw);
    } else {
      flashGrid80_64x2K<__nv_bfloat16><<<grid, 128, BYTES, STREAM>>>(
          qkvg + at * rowStride, bias, stride, out + at * outRowStride, n, heads, scale, qBias, r,
          rowStride, posStride, outRowStride, outPosStride, sw);
    }
  }
  return true;
}

}  // namespace flash80v2
#endif  // LF_FLASH80_V2
