// flash80_64k.cuh - Ampere 164 KB sm_80 (A100/A30) 64 KB 2-CTA/SM (16 warps/SM) zero-spill
// pure-16-bit D=32 pair grid attention kernel for long sequences (n >= 768) + --approx 25% HFMA2
// hybrid minimax exp2 (HYB_EXP=1).
//
// Design & silicon rationale:
//   - 64 KB 2-stage double-buffered SMEM (2 x 32 KB: 16 KB K/V + 16 KB XOR-swizzled Bias),
//     BQ=128, RR=2, BK=64, 256 threads -> seats 2 CTAs/SM = 16 warps/SM on 164 KB sm_80
//     (A100/A30) with ~34 KB free L1, -33% L2 K/V traffic vs BQ=64, 1 BAR.SYNC/tile, fused
//     HADD2 lsum, peeled-2 linear loop, <= 128 regs, 0 B stack/spills, STL=0 / LDL=0.
//   - Dynamic online-softmax tile skip (SKIP_T10, --approx ONLY): computes full QK^T + bias
//     on every tile (zero step/block/update reuse), skipping V/PV only under --approx when all
//     32 warp query rows fall > 8.5 log2 below running max and no NaN is present (__hmax2_nan
//     + unordered __hgtu2 preserve non-finite propagation across all tiles). Exact mode never
//     skips tiles.
//   - --approx ONLY hybrid HFMA2 minimax exp2 (HYB_EXP=1, NEVER in exact mode): offloads 25%
//     of exp2 ops (pa[mt][3]) onto the parallel HFMA2 pipe to relieve sm_80's 2x SFU bottleneck,
//     using __hmax2_nan so NaN/Inf always propagate cleanly and clamping d <= -15.0h (-Inf
//     masked keys) to bit-exact 0.0h.
//   - Loaded-code & capture safety: warm() probes per-SM SMEM (>= 2 x 64 KB, keeping 100 KB
//     sm_86 cards on 2-CTA/SM 48 KB), cudaFuncGetAttributes ptxVersion in [80, 89) (T4-only
//     builds never launch sm_80 stubs), and smemAttr outside capture at model load time.
//
// Compile-time switches (pass via build.sh --define=NAME=VALUE; no runtime env knobs):
//   LF_FLASH80_64K         : 0 (default: compiled out until FoldBench-scored), 1 (opt-in)
//   LF_FLASH80_64K_MIN_N   : minimum sequence length n (default 768, disjoint from flash80v2)
//   LF_FLASH80_64K_SKIP    : --approx ONLY: 0=off, 1=8.5 --approx (default; exact never skips)
//   LF_FLASH80_64K_HYB_EXP : --approx ONLY: 0=pure hardware ex2h2, 1=25% HFMA2 minimax exp2 (default)
#pragma once
#include "kshard.h"

#ifndef LF_FLASH80_64K
#define LF_FLASH80_64K 0
#endif
#ifndef LF_FLASH80_64K_MIN_N
#define LF_FLASH80_64K_MIN_N 768
#endif
#ifndef LF_FLASH80_64K_SKIP
#define LF_FLASH80_64K_SKIP 1
#endif
#ifndef LF_FLASH80_64K_HYB_EXP
#define LF_FLASH80_64K_HYB_EXP 1
#endif

// Exact mode NEVER skips tiles; LF_FLASH80_64K_SKIP applies strictly under --approx.
#define LF_FL80_64K_SKIP_EX 0
#if LF_FLASH80_64K_SKIP
#define LF_FL80_64K_SKIP_AP 85
#else
#define LF_FL80_64K_SKIP_AP 0
#endif

#if LF_FLASH80_64K_HYB_EXP
#define LF_FL80_64K_HYB_AP 1
#else
#define LF_FL80_64K_HYB_AP 0
#endif

#if LF_FLASH80_64K

namespace flash80_64k {

__device__ __forceinline__ void fl80Cp16(uint32_t d, const void* s, bool ok) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(s), "r"(ok ? 16 : 0) : "memory");
#else
  (void)d; (void)s; (void)ok;
#endif
}

__device__ __forceinline__ void fl80StZero16(uint32_t d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  asm volatile("st.shared.v4.u32 [%0], {0, 0, 0, 0};" :: "r"(d) : "memory");
#else
  (void)d;
#endif
}

__device__ __forceinline__ void fl80Cp16z(uint32_t d, const void* s, bool ok) {
  if (ok) fl80Cp16(d, s, true);
  else fl80StZero16(d);
}

__device__ __forceinline__ void fl80Ldsm4(uint32_t* r, uint32_t a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
#else
  (void)r; (void)a;
#endif
}

__device__ __forceinline__ void fl80Ldsm4t(uint32_t* r, uint32_t a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
#else
  (void)r; (void)a;
#endif
}

__device__ __forceinline__ void fl80MmaPairAccLsum(
    uint32_t* o2, uint32_t* o3, uint32_t& ls0, uint32_t& ls1,
    const uint32_t* pa, uint32_t vb0, uint32_t vb1, uint32_t vb2, uint32_t vb3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  asm volatile(
    "{\n\t"
    ".reg .b32 t0, t1;\n\t"
    "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%6,%7,%8,%9}, {%10,%11}, {%0,%1};\n\t"
    "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%2,%3}, {%6,%7,%8,%9}, {%12,%13}, {%2,%3};\n\t"
    "add.f16x2 t0, %6, %8;\n\t"
    "add.f16x2 t1, %7, %9;\n\t"
    "add.f16x2 %4, %4, t0;\n\t"
    "add.f16x2 %5, %5, t1;\n\t"
    "}"
    : "+r"(o2[0]), "+r"(o2[1]), "+r"(o3[0]), "+r"(o3[1]),
      "+r"(ls0), "+r"(ls1)
    : "r"(pa[0]), "r"(pa[1]), "r"(pa[2]), "r"(pa[3]),
      "r"(vb0), "r"(vb1), "r"(vb2), "r"(vb3));
#else
  (void)o2; (void)o3; (void)ls0; (void)ls1; (void)pa; (void)vb0; (void)vb1; (void)vb2; (void)vb3;
#endif
}

// NaN-preserving FP16 exp2(d - 8) on HFMA2 pipe (--approx ONLY, parallel to MUFU.EX2 SFU),
// where d = score - mx (already <= LF_SPEC_RISE16 for finite scores).
// Uses __hmax2_nan so NaN propagates cleanly (never clamped) and clamps d <= -15.0h
// (including -Inf for masked keys k >= n) to -15.0h -> t = 1024.0h -> exp2n = +0.0h,
// guaranteeing bit-exact 0.0h weight on masked keys while preserving smooth decay to 2^-22.5.
__device__ __forceinline__ uint32_t fl80Ex2FmaM8(uint32_t d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  const __half2 u = __hmax2_nan(asH2(d), asH2(0xCB80CB80u)); // -15.0h -> t = 1024.0h -> exp2n = 0.0h
  const __half2 magic = asH2(0x640F640Fu);                   // 1039.0h = 1024 + 15
  const __half2 t = __hadd2(u, magic);
  const __half2 f = __hsub2(u, __hsub2(t, magic));
  __half2 p = __hfma2(asH2(0x13B013B0u), f, asH2(0x198C198Cu));
  p = __hfma2(p, f, asH2(0x1C001C00u));
  const uint32_t exp2n = (asU32(t) & 0x001F001Fu) << 10;
  return asU32(__hmul2(p, asH2(exp2n)));
#else
  return d;
#endif
}

template <bool ANTI_CSE, int BQ, int RR>
__device__ __forceinline__ void decodeBlock(unsigned perHead, int heads, int sw, int& h, uint32_t& bRow, int& q0) {
  unsigned by = blockIdx.y, bx = blockIdx.x;
  if constexpr (ANTI_CSE) {
    asm volatile("" : "+r"(by), "+r"(bx));
  }
  unsigned b = by, qt = bx;
  if (sw > 0) {
    const unsigned nq = gridDim.x, L = by * nq + bx, phb = perHead * nq;
    const unsigned r = L % phb, group = r / ((unsigned)sw * nq), within = r % ((unsigned)sw * nq);
    const unsigned left = perHead - group * (unsigned)sw, gsz = left < (unsigned)sw ? left : (unsigned)sw;
    b = (L / phb) * perHead + group * (unsigned)sw + within % gsz; qt = within / gsz;
  } else if (sw < 0) {
    b = (by % (unsigned)heads) * perHead + by / (unsigned)heads; qt = bx;
  }
  h = (int)(b / perHead);
  bRow = (uint32_t)(b % perHead) * (uint32_t)RR;
  q0 = (int)qt * BQ;
}

// =========================================================================
// 64 KB 1-BAR 2-Stage 128x2 BK=64 (256 thr = 2 CTAs/SM = 16 warps/SM on 164 KB sm_80)
//   -33% L2 K/V bytes/pair, ~34 KB free L1, <= 128 regs, 0 B stack/spills, STL=0 / LDL=0.
// =========================================================================
template <class OT, int SKIP_T10, int HYB_EXP>
__global__ void __launch_bounds__(256, fitBlocks(2, 65536))
flashGrid80_64k_128x2_bk64K(const half* __restrict__ qkvg, const half* __restrict__ bias,
    int biasStride, OT* __restrict__ out, int n, int heads, float scale,
    size_t rowsTotal, size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride, int sw)
#if LF_OWN(4)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  constexpr int D = 32, RR = 2, MT = 2, BK = 64, BQ = 128, LDK = 32, LDB = 64;
  constexpr int KV_STEP = 32, KV_K = 2, B_STEP = 32, B_K = 4;
  constexpr size_t KV_BYTES = (size_t)RR * 2 * BK * LDK * 2; // 16,384 B
  constexpr size_t B_BYTES  = (size_t)BQ * LDB * 2;          // 16,384 B
  constexpr size_t STAGE    = KV_BYTES + B_BYTES;            // 32,768 B
  static_assert(2 * STAGE == 65536, "exact 64 KB (2c/16w on 164 KB sm_80)");
  static_assert((size_t)RR * BQ * D * 2 <= STAGE, "gate buffer fits in idle stage");
  static_assert((size_t)8 * (16 * MT) * (D + 8) * 2 <= STAGE, "output staging fits in idle stage");
  extern __shared__ __align__(16) unsigned char smem[];

  const int tid = (int)threadIdx.x;
  const int rg = tid >> 7, tr = tid & 127;
  const int warp = tr >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const uint32_t smBase = (uint32_t)__cvta_generic_to_shared(smem);
  const int kvRow0 = tr >> 2, kvCol0 = (tr & 3) * 8;

  const half* kvPtr0;
  const half* bPtr0;
  uint32_t bMask;
  uint32_t qa[MT][2][4];
  {
    int h, q0; uint32_t bRow;
    decodeBlock<false, BQ, RR>((unsigned)((rowsTotal + RR - 1) / RR), heads, sw, h, bRow, q0);
    uint32_t rl = bRow + (uint32_t)rg;
    if ((size_t)rl >= rowsTotal) rl = (uint32_t)(rowsTotal - 1);
    const int Wd = heads * D;
    const int bQi0 = tid >> 3, bCol0 = (tid & 7) * 8;
    bMask = (((q0 + warp * 32) < n) ? 16u : 0u)
          | ((q0 + bQi0      < n) ? 1u : 0u)
          | ((q0 + bQi0 + 32 < n) ? 2u : 0u)
          | ((q0 + bQi0 + 64 < n) ? 4u : 0u)
          | ((q0 + bQi0 + 96 < n) ? 8u : 0u);
    const half* base = qkvg + (size_t)rl * rowStride + h * D;
    kvPtr0 = base + (size_t)kvRow0 * posStride + Wd + kvCol0;
    bPtr0  = bias + (size_t)h * n * biasStride + (size_t)(q0 + bQi0 < n ? q0 + bQi0 : 0) * biasStride + bCol0;

    const uint32_t kvSm0 = smBase + (uint32_t)((rg * 2 * BK * LDK + fa2Kv<D>(kvRow0, kvCol0)) * 2);
    const uint32_t bSm0  = smBase + (uint32_t)KV_BYTES + (uint32_t)((bQi0 * 64 + (((bCol0 >> 3) ^ (bQi0 & 7)) << 3)) * 2);
    const size_t stepKV = (size_t)KV_STEP * posStride, stepB = (size_t)B_STEP * biasStride;
    if (n >= BK) {
#pragma unroll
      for (int k = 0; k < KV_K; ++k) {
        const half* p = kvPtr0 + (size_t)k * stepKV;
        const uint32_t dst = kvSm0 + (uint32_t)(k * KV_STEP * 32 * 2);
        fl80Cp16(dst, p, true);
        fl80Cp16(dst + (uint32_t)(BK * LDK * 2), p + Wd, true);
      }
      kvPtr0 += (size_t)BK * posStride;
#pragma unroll
      for (int k = 0; k < B_K; ++k) {
        const bool ok = (bMask & (1u << k)) != 0u;
        fl80Cp16z(bSm0 + (uint32_t)(k * B_STEP * 64 * 2), bPtr0 + (size_t)k * stepB, ok);
      }
      bPtr0 += BK;
      cpCommit();
    } else {
#pragma unroll
      for (int k = 0; k < KV_K; ++k) {
        const bool ok = kvRow0 + k * KV_STEP < n;
        const half* p = kvPtr0 + (size_t)k * stepKV;
        const uint32_t dst = kvSm0 + (uint32_t)(k * KV_STEP * 32 * 2);
        fl80Cp16z(dst, p, ok);
        fl80Cp16z(dst + (uint32_t)(BK * LDK * 2), p + Wd, ok);
      }
#pragma unroll
      for (int k = 0; k < B_K; ++k) {
        const bool ok = ((bMask & (1u << k)) != 0u) && (bCol0 < n);
        fl80Cp16z(bSm0 + (uint32_t)(k * B_STEP * 64 * 2), bPtr0 + (size_t)k * stepB, ok);
      }
      cpCommit();
    }

    half* Qs = (half*)(smem + STAGE) + rg * BQ * D;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int qr = kvRow0 + k * KV_STEP, i = q0 + qr;
      const uint4 v = (i < n) ? *reinterpret_cast<const uint4*>(base + (size_t)i * posStride + kvCol0) : make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4*>(Qs + fa2Kv<D>(qr, kvCol0)) = v;
    }
    __syncthreads();
    const __half2 hsc = __float2half2_rn(scale * LOG2E);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int qr = warp * 32 + mt * 16 + (lane & 15);
      ldsm4(qa[mt][0], Qs + fa2Kv<D>(qr, (lane >> 4) * 8));
      ldsm4(qa[mt][1], Qs + fa2Kv<D>(qr, 16 + (lane >> 4) * 8));
#pragma unroll
      for (int ks = 0; ks < 2; ++ks)
#pragma unroll
        for (int e = 0; e < 4; ++e) qa[mt][ks][e] = asU32(__hmul2(asH2(qa[mt][ks][e]), hsc));
    }
  }

  auto issueFast = [&](int st) {
    const int Wd = heads * D;
    const uint32_t stOff = st ? (uint32_t)STAGE : 0u;
    const uint32_t kvSm = smBase + stOff + (uint32_t)((rg * 2 * BK * LDK + fa2Kv<D>(kvRow0, kvCol0)) * 2);
    const size_t stepKV = (size_t)KV_STEP * posStride;
#pragma unroll
    for (int k = 0; k < KV_K; ++k) {
      const half* p = kvPtr0 + (size_t)k * stepKV;
      const uint32_t dst = kvSm + (uint32_t)(k * KV_STEP * 32 * 2);
      fl80Cp16(dst, p, true);
      fl80Cp16(dst + (uint32_t)(BK * LDK * 2), p + Wd, true);
    }
    kvPtr0 += (size_t)BK * posStride;
    const int bQi0 = tid >> 3, bCol0 = (tid & 7) * 8;
    const uint32_t bSm = smBase + stOff + (uint32_t)KV_BYTES + (uint32_t)((bQi0 * 64 + (((bCol0 >> 3) ^ (bQi0 & 7)) << 3)) * 2);
    const size_t stepB = (size_t)B_STEP * biasStride;
#pragma unroll
    for (int k = 0; k < B_K; ++k) {
      const bool ok = (bMask & (1u << k)) != 0u;
      fl80Cp16(bSm + (uint32_t)(k * B_STEP * 64 * 2), ok ? (bPtr0 + (size_t)k * stepB) : bPtr0, ok);
    }
    bPtr0 += BK;
    cpCommit();
  };
  auto issueLast = [&](int j0, int st) {
    const int Wd = heads * D;
    const uint32_t stOff = st ? (uint32_t)STAGE : 0u;
    const uint32_t kvSm = smBase + stOff + (uint32_t)((rg * 2 * BK * LDK + fa2Kv<D>(kvRow0, kvCol0)) * 2);
    const size_t stepKV = (size_t)KV_STEP * posStride;
#pragma unroll
    for (int k = 0; k < KV_K; ++k) {
      const bool ok = j0 + kvRow0 + k * KV_STEP < n;
      const half* p = kvPtr0 + (size_t)k * stepKV;
      const uint32_t dst = kvSm + (uint32_t)(k * KV_STEP * 32 * 2);
      fl80Cp16z(dst, p, ok);
      fl80Cp16z(dst + (uint32_t)(BK * LDK * 2), p + Wd, ok);
    }
    const int bQi0 = tid >> 3, bCol0 = (tid & 7) * 8;
    const uint32_t bSm = smBase + stOff + (uint32_t)KV_BYTES + (uint32_t)((bQi0 * 64 + (((bCol0 >> 3) ^ (bQi0 & 7)) << 3)) * 2);
    const size_t stepB = (size_t)B_STEP * biasStride;
#pragma unroll
    for (int k = 0; k < B_K; ++k) {
      const bool ok = ((bMask & (1u << k)) != 0u) && (j0 + bCol0 < n);
      fl80Cp16z(bSm + (uint32_t)(k * B_STEP * 64 * 2), bPtr0 + (size_t)k * stepB, ok);
    }
    cpCommit();
  };

  uint32_t o[MT][4][2] = {};
  uint32_t lsH0[MT] = {}, lsH1[MT] = {};
  __half2 mxh[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) mxh[mt] = asH2(0xFBFFFBFFu);
  const __half2 h4 = __float2half2_rn(LF_SPEC_RISE16), h8 = __float2half2_rn(8.f);

  auto computeTile = [&](int st, bool isFirst, bool isLast, int j0) {
    const uint32_t stBase = smBase + (st ? (uint32_t)STAGE : 0u);
    const uint32_t K = stBase + (uint32_t)(rg * 2 * BK * LDK * 2);
    const uint32_t V = K + (uint32_t)(BK * LDK * 2);
    const uint32_t B = stBase + (uint32_t)KV_BYTES;
    uint32_t sh[MT][8][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int brow = warp * 32 + mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
      for (int nt = 0; nt < 8; nt += 2) {
        uint32_t r4[4];
        fl80Ldsm4(r4, B + (uint32_t)((brow * 64 + (((nt + (lane >> 4)) ^ (brow & 7)) << 3)) * 2));
        sh[mt][nt][0] = r4[0]; sh[mt][nt][1] = r4[1]; sh[mt][nt + 1][0] = r4[2]; sh[mt][nt + 1][1] = r4[3];
      }
    }
    const uint32_t kLaneOff = (uint32_t)(fa2Kv<D>(lane & 7, (lane >> 3) * 8) * 2);
    uint32_t kb[2][4];
    fl80Ldsm4(kb[0], K + kLaneOff);
    if (isLast) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const int jg = j0 + nt * 8 + tig * 2;
          if (jg >= n) { sh[mt][nt][0] = 0xFC00FC00u; sh[mt][nt][1] = 0xFC00FC00u; }
          else if (jg + 1 >= n) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u; }
        }
    }
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int cur = nt & 1;
      if (nt + 1 < 8) fl80Ldsm4(kb[cur ^ 1], K + (uint32_t)((nt + 1) * 8 * 32 * 2) + kLaneOff);
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        mma16816h(sh[mt][nt], qa[mt][0], kb[cur][0], kb[cur][1]);
        mma16816h(sh[mt][nt], qa[mt][1], kb[cur][2], kb[cur][3]);
      }
    }
    uint32_t bm[MT], overBits = 0u, liveBits = 0u;
    (void)liveBits;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      __half2 x0 = asH2(sh[mt][0][0]), x1 = asH2(sh[mt][0][1]);
#pragma unroll
      for (int nt = 1; nt < 8; ++nt) {
        x0 = __hmax2_nan(x0, asH2(sh[mt][nt][0]));
        x1 = __hmax2_nan(x1, asH2(sh[mt][nt][1]));
      }
      bm[mt] = asU32(__hmax2_nan(asH2(__byte_perm(asU32(x0), asU32(x1), 0x5410u)),
                                 asH2(__byte_perm(asU32(x0), asU32(x1), 0x7632u))));
      const __half2 diff = __hsub2(asH2(bm[mt]), mxh[mt]);
      overBits |= asU32(__hgt2(diff, h4));
      if constexpr (SKIP_T10 > 0) {
        const __half2 hSkip = __float2half2_rn(-(float)SKIP_T10 * 0.1f);
        liveBits |= asU32(__hgtu2(diff, hSkip));
      }
    }
    if constexpr (SKIP_T10 > 0) {
      if (!isFirst && !__any_sync(~0u, liveBits != 0u)) return;
    }
    uint32_t vb[2][4];
    fl80Ldsm4t(vb[0], V + (uint32_t)(fa2Kv<D>(((lane >> 3) & 1) * 8 + (lane & 7), (lane >> 4) * 8) * 2));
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
          lsH0[mt] = asU32(__hmul2(asH2(lsH0[mt]), hc0));
          lsH1[mt] = asU32(__hmul2(asH2(lsH1[mt]), hc1));
        }
        mxh[mt] = nm;
      }
    }
    __half2 hm[MT][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const uint32_t nm = asU32(mxh[mt]);
      hm[mt][0] = asH2(__byte_perm(nm, nm, 0x1010u));
      hm[mt][1] = asH2(__byte_perm(nm, nm, 0x3232u));
    }
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      uint32_t pa[MT][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        // Subtract mx first, then 8 (matching flash.cuh): avoids FP16 rounding loss in half(mx + 8)
        // at large finite biases (e.g. mx = 16384 where ULP = 16 rounds mx + 8 back to mx).
        pa[mt][0] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2 * t][0]),     hm[mt][0]), h8)));
        pa[mt][1] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2 * t][1]),     hm[mt][1]), h8)));
        pa[mt][2] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2 * t + 1][0]), hm[mt][0]), h8)));
        if constexpr (HYB_EXP >= 1)
          pa[mt][3] = fl80Ex2FmaM8(asU32(__hsub2(asH2(sh[mt][2 * t + 1][1]), hm[mt][1])));
        else
          pa[mt][3] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2 * t + 1][1]), hm[mt][1]), h8)));
      }
      fl80Ldsm4t(vb[1], V + (uint32_t)(fa2Kv<D>(t * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), (2 + (lane >> 4)) * 8) * 2));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        mma16816h(o[mt][0], pa[mt], vb[0][0], vb[0][1]);
        mma16816h(o[mt][1], pa[mt], vb[0][2], vb[0][3]);
      }
      if (t + 1 < 4) fl80Ldsm4t(vb[0], V + (uint32_t)(fa2Kv<D>((t + 1) * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), (lane >> 4) * 8) * 2));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        fl80MmaPairAccLsum(o[mt][2], o[mt][3], lsH0[mt], lsH1[mt], pa[mt], vb[1][0], vb[1][1], vb[1][2], vb[1][3]);
      }
    }
  };

  const int tiles = (n + BK - 1) / BK;
  const int fastEnd = (tiles * BK == n) ? (tiles - 1) : (tiles - 2);
  for (int tile = 0; tile < fastEnd; ++tile) {
    const int st = tile & 1;
    cpWait<0>(); __syncthreads();
    issueFast(st ^ 1);
    if (bMask & 16u) computeTile(st, tile == 0, false, 0);
  }
  if (fastEnd >= 0 && fastEnd == tiles - 2) {
    const int tile = tiles - 2, st = tile & 1;
    cpWait<0>(); __syncthreads();
    issueLast((tile + 1) * BK, st ^ 1);
    if (bMask & 16u) computeTile(st, tile == 0, false, 0);
  }
  int h_ep, q0_ep; uint32_t bRow_ep;
  decodeBlock<true, BQ, RR>((unsigned)((rowsTotal + RR - 1) / RR), heads, sw, h_ep, bRow_ep, q0_ep);
  {
    const int last = tiles - 1, st = last & 1;
    cpWait<0>(); __syncthreads();
    {
      const int Wd = heads * D;
      const int kvAdv = (n < BK) ? 0 : ((tiles * BK == n) ? tiles : (tiles - 1));
      const long long deltaPos = (long long)q0_ep - (long long)kvAdv * BK;
      const half* gPtr0 = kvPtr0 + 2 * Wd + deltaPos * (long long)posStride;
      const uint32_t gBase = smBase + ((st ^ 1) ? (uint32_t)STAGE : 0u) + (uint32_t)(rg * BQ * D * 2);
      const size_t stepKV = (size_t)KV_STEP * posStride;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int qr = kvRow0 + k * KV_STEP;
        const bool ok = (q0_ep + qr) < n;
        fl80Cp16z(gBase + (uint32_t)((qr * D + kvCol0) * 2), gPtr0 + (size_t)k * stepKV, ok);
      }
      cpCommit();
    }
    if (bMask & 16u) computeTile(st, last == 0, (tiles * BK > n), last * BK);
  }
  cpWait<0>(); __syncthreads();
  const uint32_t rl_ep = bRow_ep + (uint32_t)rg;
  if (!(bMask & 16u) || (size_t)rl_ep >= rowsTotal) return;
  const half* G = (const half*)(smem + (size_t)(tiles & 1) * STAGE) + (size_t)rg * BQ * D;
  half* Ys = (half*)(smem + (size_t)((tiles - 1) & 1) * STAGE) + (size_t)(tid >> 5) * 32 * (D + 8);
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const float2 f0 = __half22float2(asH2(lsH0[mt]));
    const float2 f1 = __half22float2(asH2(lsH1[mt]));
    float s0 = f0.x + f0.y, s1 = f1.x + f1.y;
    s0 += __shfl_xor_sync(~0u, s0, 1); s0 += __shfl_xor_sync(~0u, s0, 2);
    s1 += __shfl_xor_sync(~0u, s1, 1); s1 += __shfl_xor_sync(~0u, s1, 2);
    const float inv0 = 1.f / s0, inv1 = 1.f / s1;
    const int r0 = warp * 32 + mt * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 o0 = __half22float2(asH2(o[mt][et][0])), o1 = __half22float2(asH2(o[mt][et][1]));
      const float2 a = __half22float2(*reinterpret_cast<const half2*>(G + r0 * D + e));
      const float2 b2 = __half22float2(*reinterpret_cast<const half2*>(G + r1 * D + e));
      const float y00 = o0.x * inv0 * sigmH(a.x), y01 = o0.y * inv0 * sigmH(a.y);
      const float y10 = o1.x * inv1 * sigmH(b2.x), y11 = o1.y * inv1 * sigmH(b2.y);
      if constexpr (std::is_same_v<OT, half>) {
        *reinterpret_cast<half2*>(Ys + (mt * 16 + g) * (D + 8) + e)     = __floats2half2_rn(y00, y01);
        *reinterpret_cast<half2*>(Ys + (mt * 16 + g + 8) * (D + 8) + e) = __floats2half2_rn(y10, y11);
      } else {
        *reinterpret_cast<__nv_bfloat162*>(Ys + (mt * 16 + g) * (D + 8) + e)     = __floats2bfloat162_rn(y00, y01);
        *reinterpret_cast<__nv_bfloat162*>(Ys + (mt * 16 + g + 8) * (D + 8) + e) = __floats2bfloat162_rn(y10, y11);
      }
    }
  }
  __syncwarp();
#pragma unroll
  for (int r0 = 0; r0 < 32; r0 += 8) {
    const int r = r0 + (lane >> 2), c = (lane & 3) * 8;
    const int i = q0_ep + warp * 32 + r;
    if (i < n)
      *reinterpret_cast<uint4*>(out + (size_t)rl_ep * outRowStride + (size_t)i * outPosStride + h_ep * D + c) =
          *reinterpret_cast<const uint4*>(Ys + r * (D + 8) + c);
  }
#else
  (void)qkvg; (void)bias; (void)biasStride; (void)out; (void)n; (void)heads; (void)scale;
  (void)rowsTotal; (void)rowStride; (void)posStride; (void)outRowStride; (void)outPosStride; (void)sw;
  __trap();
#endif
}
#else
;
#endif

// Probe loaded device code (ptxVersion in [80, 89)), 2-CTA/SM SMEM capacity (>= 128 KB/SM),
// and set dynamic SMEM attributes for all 4 instantiations outside CUDA Graph capture.
inline bool ready64() {
  static LF_TLS int state = -1;
  if (state >= 0) return state != 0;
  if (capturingNow()) return false;
  const int cc = ccOf();
  if (!bf16Kernels() || cc < 80 || cc >= 89 || !fitsSmem(65536)) {
    state = 0;
    return false;
  }
  int dev = 0, perSm = 0;
  if (cudaGetDevice(&dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&perSm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev) != cudaSuccess ||
      (size_t)perSm < (size_t)2 * 65536) {
    (void)cudaGetLastError();
    state = 0;
    return false;
  }
  cudaFuncAttributes aHEx{}, aHAp{}, aBEx{}, aBAp{};
  const bool ok =
      cudaFuncGetAttributes(&aHEx, flashGrid80_64k_128x2_bk64K<half, LF_FL80_64K_SKIP_EX, 0>) == cudaSuccess &&
      cudaFuncGetAttributes(&aHAp, flashGrid80_64k_128x2_bk64K<half, LF_FL80_64K_SKIP_AP, LF_FL80_64K_HYB_AP>) == cudaSuccess &&
      cudaFuncGetAttributes(&aBEx, flashGrid80_64k_128x2_bk64K<__nv_bfloat16, LF_FL80_64K_SKIP_EX, 0>) == cudaSuccess &&
      cudaFuncGetAttributes(&aBAp, flashGrid80_64k_128x2_bk64K<__nv_bfloat16, LF_FL80_64K_SKIP_AP, LF_FL80_64K_HYB_AP>) == cudaSuccess &&
      aHEx.ptxVersion >= 80 && aHEx.ptxVersion < 89 &&
      aHAp.ptxVersion >= 80 && aHAp.ptxVersion < 89 &&
      aBEx.ptxVersion >= 80 && aBEx.ptxVersion < 89 &&
      aBAp.ptxVersion >= 80 && aBAp.ptxVersion < 89;
  if (!ok) {
    (void)cudaGetLastError();
    state = 0;
    return false;
  }
  smemAttr((flashGrid80_64k_128x2_bk64K<half, LF_FL80_64K_SKIP_EX, 0>), 65536);
  smemAttr((flashGrid80_64k_128x2_bk64K<half, LF_FL80_64K_SKIP_AP, LF_FL80_64K_HYB_AP>), 65536);
  smemAttr((flashGrid80_64k_128x2_bk64K<__nv_bfloat16, LF_FL80_64K_SKIP_EX, 0>), 65536);
  smemAttr((flashGrid80_64k_128x2_bk64K<__nv_bfloat16, LF_FL80_64K_SKIP_AP, LF_FL80_64K_HYB_AP>), 65536);
  state = 1;
  return true;
}

inline void warm() { (void)ready64(); }

template <class OT>
inline bool run32(const half* qkvg, const half* bias, int stride, OT* out, int n, int heads, size_t rows,
                  float scale, const float* qBias, size_t rowStride = 0, size_t posStride = 0,
                  size_t outRowStride = 0, size_t outPosStride = 0) {
  static_assert(std::is_same_v<OT, half> || std::is_same_v<OT, __nv_bfloat16>, "OT must be half or __nv_bfloat16");
  if (!bias || qBias || n < LF_FLASH80_64K_MIN_N || heads <= 0 || rows < 16 || (stride % 8) != 0)
    return false;
  const size_t W = (size_t)heads * 32;
  if (!posStride) {
    rowStride = (size_t)n * 4 * W; posStride = 4 * W;
    outRowStride = (size_t)n * W; outPosStride = W;
  }
  if ((rowStride % 8) != 0 || (posStride % 8) != 0 || (outRowStride % 8) != 0 || (outPosStride % 8) != 0)
    return false;
  if ((((uintptr_t)qkvg | (uintptr_t)bias | (uintptr_t)out) & 15) != 0) return false;
  if (!ready64()) return false;

  const int runHeads =
#if LF_DEAD_QK_HEADS && defined(LF_AF3_MAIN_TU)
      deadqk::activeHeads(heads);
#else
      heads;
#endif
  const bool approx = lfmath::allowApprox();
  const int sw = n >= 3500 ? 4 : (runHeads < heads && FA2_SW_SMALL < 0 ? 0 : FA2_SW_SMALL);
  const size_t per = (size_t)(65535 / runHeads) * 2;
  for (size_t at = 0; at < rows; at += per) {
    const size_t r = std::min(per, rows - at);
    dim3 grid((unsigned)((n + 127) / 128), (unsigned)((r + 1) / 2 * runHeads));
    if (!approx) {
      if constexpr (std::is_same_v<OT, half>) {
        flashGrid80_64k_128x2_bk64K<half, LF_FL80_64K_SKIP_EX, 0><<<grid, 256, 65536, STREAM>>>(
          qkvg + at * rowStride, bias, stride, out + at * outRowStride, n, heads, scale, r,
          rowStride, posStride, outRowStride, outPosStride, sw);
      } else {
        flashGrid80_64k_128x2_bk64K<__nv_bfloat16, LF_FL80_64K_SKIP_EX, 0><<<grid, 256, 65536, STREAM>>>(
          qkvg + at * rowStride, bias, stride, out + at * outRowStride, n, heads, scale, r,
          rowStride, posStride, outRowStride, outPosStride, sw);
      }
    } else {
      if constexpr (std::is_same_v<OT, half>) {
        flashGrid80_64k_128x2_bk64K<half, LF_FL80_64K_SKIP_AP, LF_FL80_64K_HYB_AP><<<grid, 256, 65536, STREAM>>>(
          qkvg + at * rowStride, bias, stride, out + at * outRowStride, n, heads, scale, r,
          rowStride, posStride, outRowStride, outPosStride, sw);
      } else {
        flashGrid80_64k_128x2_bk64K<__nv_bfloat16, LF_FL80_64K_SKIP_AP, LF_FL80_64K_HYB_AP><<<grid, 256, 65536, STREAM>>>(
          qkvg + at * rowStride, bias, stride, out + at * outRowStride, n, heads, scale, r,
          rowStride, posStride, outRowStride, outPosStride, sw);
      }
    }
  }
  return true;
}

}  // namespace flash80_64k

#endif  // LF_FLASH80_64K
