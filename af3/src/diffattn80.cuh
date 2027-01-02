// diffattn80.cuh - Ampere (80 <= cc < 89) D=48 token diffusion attention (default f16 & --fp8).
//
// Targets flashGridHalfLaunch<48> (4,800 calls/fold = 24 blocks x 200 steps) on Ampere GPUs:
//   - Zero-padding, zero-bank-conflict split 32+16 XOR-swizzled K/V and Bias SMEM layouts:
//       * Full2S MT=2 (BQ=128, BK=48): 42.0 KB, 1 BAR/tile -> 3 CTAs/SM (12 warps/SM, 168 regs, 0 spills) on 164 KB sm_80/87 (A100/A30).
//       * KV2+B1 MT=2 (BQ=128, BK=48): 30.0 KB, 2 BAR/tile -> 3 CTAs/SM (12 warps/SM, 168 regs, 0 spills) on 100 KB sm_86.
//       * Full2S MT=1 (BQ=64,  BK=48): 30.0 KB, 1 BAR/tile -> 4 CTAs/SM on 164 KB sm_80/87 & 3 CTAs/SM on 100 KB sm_86 (small-N & S=1).
//   - MT=2 halves K/V SMEM reads, LDSM instructions, and K/V L2 traffic across BQ=128 queries.
//   - (head, qt)-outer / sample-inner CTA mapping streams all S=5 samples in lockstep over the shared bias slice in L2 (1x HBM bias).
//   - FP16 Q*K^T scores seeded directly from bias ldmatrix + persistent half2 speculative softmax
//     (subtract-first __hgt2(__hsub2(bm, mxh), h8) avoids FP16 ULP rounding drift/overflow in half(mxh + 8))
//     + exact FP32 P*V accumulation (matching Hopper tok90.cuh and flashGrid2R<48> default precision, 0 overflow risk)
//     + overlapped ALU HADD2 row-sums.
//   - Software-pipelined LDSM/LDSM.T + MUFU.EX2.F16 overlap, balanced 5/5/4/4 warp cp.async issue, coalesced Q prologue,
//     peeled last tile (0 key-mask branches in hot loop), and overlapped last-tile Gate prefetch.
//
// Runtime gate: bf16Kernels() && cc >= 80 && cc < 89 (strictly Ampere; Ada/Hopper/Blackwell/Turing take their existing paths byte-identically).
// Compile-time kill switch: -DLF_DIFF_ATTN80=0 restores the verbatim flashGridHalf<48> / flashGrid2R<48> path.
#pragma once
#include "kshard.h"
#include "chai_qkv_nogate.h"

#ifndef LF_DIFF_ATTN80
#define LF_DIFF_ATTN80 1
#endif
#ifndef LF_DIFF_TAIL80
#define LF_DIFF_TAIL80 1
#endif
#ifndef LF_DIFF_TAIL80_SM89
#define LF_DIFF_TAIL80_SM89 1
#endif
#ifndef LF_DIFF_ATTN80_SM89
#define LF_DIFF_ATTN80_SM89 1
#endif
#ifndef LF_DIFF_ATTN80_SM12
#define LF_DIFF_ATTN80_SM12 1
#endif
#ifndef LF_DIFF_BSTORE80
#define LF_DIFF_BSTORE80 0      // (until scored on FoldBench)
#endif
#ifndef LF_DIFF_BSTORE80_MIN_N
#define LF_DIFF_BSTORE80_MIN_N 512
#endif
// Ampere (80 <= cc < 89) BK=32 Pure-16bit (A16 P*V, 4c/16w on sm_80) + cross-(head,sample) wave packing (default OFF):
//   0: off (default; preserves verbatim #701 BK=48 diffAttn48K / diffAttn48Bias8K)
//   1: smart auto: peeled BK=32 A16 (28 KB FP16 / 24 KB B8, 4c/16w sm_80) + PACK when T%4==1 (e.g. N=400, 800)
//   2: peeled BK=32 A16 unpacked only
//   3: peeled BK=32 A16 + PACK whenever T%4!=0
#ifndef LF_DIFF_ATTN80_BK32
#define LF_DIFF_ATTN80_BK32 0
#endif
// Diagonal-first circular K-tile traversal + warp-uniform online-softmax tile skip (--approx ONLY, default OFF):
//   Computes full QK^T + bias for every tile (100% full-compute, zero step/block reuse); skips V ldmatrix,
//   MUFU.EX2, rescaling, and PV HMMA only when all warp rows satisfy (tile_max - running_max) < -tau.
//   Uses __hmax2_nan + unordered __hgtu2 + ordered __hlt2 so score NaNs still propagate, while skipped tiles
//   omit V loads; therefore BOTH tile skipping and diagonal tile rotation are gated strictly on
//   lfmath::allowApprox() (exact mode always runs linear tile order with zero skip).
//   0: off (default; peeled linear tile order everywhere)
//   1 (or 2): peeled linear when !allowApprox() or n < MIN_N; skip + diagonal rotation under --approx for n >= MIN_N
#ifndef LF_DIFF_ATTN80_SKIP
#define LF_DIFF_ATTN80_SKIP 0
#endif
#ifndef LF_DIFF_ATTN80_SKIP_MIN_N
#define LF_DIFF_ATTN80_SKIP_MIN_N 768
#endif
#ifndef LF_DIFF_ATTN80_SKIP_TAU_APPROX
#define LF_DIFF_ATTN80_SKIP_TAU_APPROX 8.0f
#endif
#ifndef LF_SPEC_RISE16
#define LF_SPEC_RISE16 4.f
#endif
#ifndef LF_FA2_A16
#define LF_FA2_A16 1
#endif

#if LF_DIFF_ATTN80
namespace diffattn80 {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint32_t sptr(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16u(uint32_t dst, const void* src, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void ldsm4u(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void ldsm2u(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
               : "=r"(r[0]), "=r"(r[1]) : "r"(a) : "memory");
}
__device__ __forceinline__ void ldsm4tu(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ int offA32(int r, int c8) { return r * 32 + ((c8 ^ ((r >> 1) & 3)) << 3); }
__device__ __forceinline__ int offB16(int r, int c8) { return r * 16 + ((c8 ^ ((r >> 2) & 1)) << 3); }
__device__ __forceinline__ int offA32_8(int r, int c16) { return r * 32 + ((c16 ^ ((r >> 2) & 1)) << 4); }

template <int MT, int BK, int KEYS = BK>
__device__ __forceinline__ void computeCore(
    uint32_t (&sh)[MT][BK / 8][2], const uint32_t (&qa)[MT][3][4],
    uint32_t stBase, float (&o)[MT][6][4], float (&lsum0)[MT], float (&lsum2)[MT],
    __half2 (&mxh)[MT], bool isFirst) {
  // The final tile may process fewer 16-key groups. Its shared memory layout still spans BK keys.
  static_assert(KEYS > 0 && KEYS <= BK && KEYS % 16 == 0);
  constexpr int NT8 = KEYS / 8;
  constexpr int NK16 = KEYS / 16;
  constexpr uint32_t KB_OFF = (uint32_t)(BK * 64);
  constexpr uint32_t V_OFF  = (uint32_t)(BK * 96);
  const int lane = (int)threadIdx.x & 31;
  const uint32_t kRdA = stBase + (uint32_t)(offA32(lane & 7, lane >> 3) * 2);
  const uint32_t kRdB = stBase + KB_OFF + (uint32_t)(offB16((lane >> 4) * 8 + (lane & 7), (lane >> 3) & 1) * 2);
  const __half2 h8 = __float2half2_rn(8.f);

  // 1) Software-pipelined Q*K^T (double-buffered ka + kb, FP16 scores seeded from bias)
  uint32_t ka0[4], ka1[4], kb[4];
  ldsm4u(ka0, kRdA);
  ldsm4u(kb,  kRdB);
#pragma unroll
  for (int nt = 0; nt < NT8; nt += 2) {
    ldsm4u(ka1, kRdA + (uint32_t)((nt + 1) * 512));
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      mma16816h(sh[mt][nt], qa[mt][0], ka0[0], ka0[1]);
      mma16816h(sh[mt][nt], qa[mt][1], ka0[2], ka0[3]);
      mma16816h(sh[mt][nt], qa[mt][2], kb[0],  kb[1]);
    }
    if (nt + 2 < NT8) ldsm4u(ka0, kRdA + (uint32_t)((nt + 2) * 512));
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      mma16816h(sh[mt][nt + 1], qa[mt][0], ka1[0], ka1[1]);
      mma16816h(sh[mt][nt + 1], qa[mt][1], ka1[2], ka1[3]);
      mma16816h(sh[mt][nt + 1], qa[mt][2], kb[2],  kb[3]);
    }
    if (nt + 2 < NT8) ldsm4u(kb, kRdB + (uint32_t)((nt + 2) * 256));
  }

  // Prefetch first V tile under softmax (compute V addresses just-in-time from lane)
  const int vRowL = ((lane >> 3) & 1) * 8 + (lane & 7);
  const uint32_t vRdA0 = stBase + V_OFF + (uint32_t)(offA32(vRowL, lane >> 4) * 2);
  const uint32_t vRdA1 = vRdA0 ^ 32u;
  const uint32_t vRdB0 = stBase + V_OFF + KB_OFF + (uint32_t)(offB16(vRowL, lane >> 4) * 2);
  uint32_t va0[4], va1[4], vb0[4];
  ldsm4tu(va0, vRdA0);

  // 2) Persistent half2 Speculative Softmax (FP32 O and lsum rescale only on max rise > 8)
  uint32_t bm[MT], overBits = 0u;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    __half2 x0 = asH2(sh[mt][0][0]), x1 = asH2(sh[mt][0][1]);
#pragma unroll
    for (int nt = 1; nt < NT8; ++nt) {
      x0 = __hmax2(x0, asH2(sh[mt][nt][0]));
      x1 = __hmax2(x1, asH2(sh[mt][nt][1]));
    }
    bm[mt] = asU32(__hmax2(asH2(__byte_perm(asU32(x0), asU32(x1), 0x5410u)),
                           asH2(__byte_perm(asU32(x0), asU32(x1), 0x7632u))));
    // Subtract mxh first: avoids FP16 rounding drift/overflow in half(mxh + 8) across ULP boundaries (e.g. 8188+8->8192, 16400+8->16416).
    overBits |= asU32(__hgt2(__hsub2(asH2(bm[mt]), mxh[mt]), h8));
  }
  if (isFirst || __any_sync(~0u, overBits != 0u)) {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      uint32_t m = bm[mt];
      m = asU32(__hmax2(asH2(m), asH2(__shfl_xor_sync(~0u, m, 1))));
      m = asU32(__hmax2(asH2(m), asH2(__shfl_xor_sync(~0u, m, 2))));
      const __half2 nm = isFirst ? asH2(m) : __hmax2(mxh[mt], asH2(m));
      if (!isFirst) {
        const float2 mf = __half22float2(mxh[mt]), nf = __half22float2(nm);
        const float c0 = exp2f(mf.x - nf.x), c1 = exp2f(mf.y - nf.y);
#pragma unroll
        for (int et = 0; et < 6; ++et) {
          o[mt][et][0] *= c0; o[mt][et][1] *= c0;
          o[mt][et][2] *= c1; o[mt][et][3] *= c1;
        }
        lsum0[mt] *= c0; lsum2[mt] *= c1;
      }
      mxh[mt] = nm;
    }
  }

  // 3) Software-pipelined P*V in exact FP32 + overlapped ALU HADD2 row sums
  auto hn0 = [&](int mt) -> __half2 { const uint32_t u = asU32(mxh[mt]); return asH2(__byte_perm(u, u, 0x1010u)); };
  auto hn1 = [&](int mt) -> __half2 { const uint32_t u = asU32(mxh[mt]); return asH2(__byte_perm(u, u, 0x3232u)); };
  __half2 lsH0[MT], lsH1[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) lsH0[mt] = lsH1[mt] = asH2(0u);

  uint32_t pa0[4];
  {
    const __half2 h00 = hn0(0), h01 = hn1(0);
    pa0[0] = ex2h2(asU32(__hsub2(asH2(sh[0][0][0]), h00)));
    pa0[1] = ex2h2(asU32(__hsub2(asH2(sh[0][0][1]), h01)));
    pa0[2] = ex2h2(asU32(__hsub2(asH2(sh[0][1][0]), h00)));
    pa0[3] = ex2h2(asU32(__hsub2(asH2(sh[0][1][1]), h01)));
  }

#pragma unroll
  for (int t = 0; t < NK16; ++t) {
    ldsm4tu(va1, vRdA1 + (uint32_t)(t * 1024));
    lsH0[0] = __hadd2(lsH0[0], __hadd2(asH2(pa0[0]), asH2(pa0[2])));
    lsH1[0] = __hadd2(lsH1[0], __hadd2(asH2(pa0[1]), asH2(pa0[3])));
    mma16816(o[0][0], pa0, va0[0], va0[1]);
    mma16816(o[0][1], pa0, va0[2], va0[3]);
    ldsm4tu(vb0, vRdB0 + (uint32_t)(t * 512));
    if constexpr (MT == 2) {
      uint32_t pa1[4];
      {
        const __half2 h10 = hn0(1), h11 = hn1(1);
        pa1[0] = ex2h2(asU32(__hsub2(asH2(sh[1][2 * t][0]),     h10)));
        pa1[1] = ex2h2(asU32(__hsub2(asH2(sh[1][2 * t][1]),     h11)));
        pa1[2] = ex2h2(asU32(__hsub2(asH2(sh[1][2 * t + 1][0]), h10)));
        pa1[3] = ex2h2(asU32(__hsub2(asH2(sh[1][2 * t + 1][1]), h11)));
      }
      mma16816(o[0][2], pa0, va1[0], va1[1]);
      mma16816(o[0][3], pa0, va1[2], va1[3]);
      mma16816(o[1][0], pa1, va0[0], va0[1]);
      mma16816(o[1][1], pa1, va0[2], va0[3]);
      if (t + 1 < NK16) ldsm4tu(va0, vRdA0 + (uint32_t)((t + 1) * 1024));
      mma16816(o[0][4], pa0, vb0[0], vb0[1]);
      mma16816(o[0][5], pa0, vb0[2], vb0[3]);
      if (t + 1 < NK16) {
        const __half2 h00 = hn0(0), h01 = hn1(0);
        pa0[0] = ex2h2(asU32(__hsub2(asH2(sh[0][2 * (t + 1)][0]),     h00)));
        pa0[1] = ex2h2(asU32(__hsub2(asH2(sh[0][2 * (t + 1)][1]),     h01)));
        pa0[2] = ex2h2(asU32(__hsub2(asH2(sh[0][2 * (t + 1) + 1][0]), h00)));
        pa0[3] = ex2h2(asU32(__hsub2(asH2(sh[0][2 * (t + 1) + 1][1]), h01)));
      }
      lsH0[1] = __hadd2(lsH0[1], __hadd2(asH2(pa1[0]), asH2(pa1[2])));
      lsH1[1] = __hadd2(lsH1[1], __hadd2(asH2(pa1[1]), asH2(pa1[3])));
      mma16816(o[1][2], pa1, va1[0], va1[1]);
      mma16816(o[1][3], pa1, va1[2], va1[3]);
      mma16816(o[1][4], pa1, vb0[0], vb0[1]);
      mma16816(o[1][5], pa1, vb0[2], vb0[3]);
    } else {
      if (t + 1 < NK16) ldsm4tu(va0, vRdA0 + (uint32_t)((t + 1) * 1024));
      mma16816(o[0][2], pa0, va1[0], va1[1]);
      mma16816(o[0][3], pa0, va1[2], va1[3]);
      mma16816(o[0][4], pa0, vb0[0], vb0[1]);
      mma16816(o[0][5], pa0, vb0[2], vb0[3]);
      if (t + 1 < NK16) {
        const __half2 h00 = hn0(0), h01 = hn1(0);
        pa0[0] = ex2h2(asU32(__hsub2(asH2(sh[0][2 * (t + 1)][0]),     h00)));
        pa0[1] = ex2h2(asU32(__hsub2(asH2(sh[0][2 * (t + 1)][1]),     h01)));
        pa0[2] = ex2h2(asU32(__hsub2(asH2(sh[0][2 * (t + 1) + 1][0]), h00)));
        pa0[3] = ex2h2(asU32(__hsub2(asH2(sh[0][2 * (t + 1) + 1][1]), h01)));
      }
    }
  }
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const float2 f0 = __half22float2(lsH0[mt]), f1 = __half22float2(lsH1[mt]);
    lsum0[mt] += f0.x + f0.y;
    lsum2[mt] += f1.x + f1.y;
  }
}
#endif

__host__ __device__ constexpr size_t smem48(int MT, bool KV2B1) {
  const size_t kv = 9216, b = (size_t)(64 * MT) * 96;
  return KV2B1 ? (2 * kv + b) : (2 * (kv + b));
}

// ============================================================================
// BK = 48 Kernel Family (Ampere 80 <= cc < 89):
//   <MT=2, KV2B1=false> (42.0 KB): 164 KB sm_80/87 primary (3 CTAs/SM, 1 BAR/tile)
//   <MT=2, KV2B1=true>  (30.0 KB): 100 KB sm_86 primary    (3 CTAs/SM, 2 BAR/tile)
//   <MT=1, KV2B1=false> (30.0 KB): small-N & low-grid S=1  (4 CTAs/SM sm_80/87, 3 CTAs/SM sm_86)
// ============================================================================
#if LF_CHAI_QKV_NOGATE_SM80
template <int MT, bool KV2B1, int LAST = 48, bool QKV_ONLY = false>
#else
template <int MT, bool KV2B1, int LAST = 48>
#endif
__global__ void __launch_bounds__(128, fitBlocks(MT == 1 ? 4 : 3, smem48(MT, KV2B1)))
diffAttn48K(const half* __restrict__ qkvg, const half* __restrict__ bias, int biasStride,
            half* __restrict__ out, int n, int heads, int nq, float scale, const float* __restrict__ qBias)
#if LF_OWN(4)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if constexpr (LF_NEVER_80UP_BUT_90) LF_TRAP      // (tryRun()/qkvOnlySelect())
#if !LF_CHAI_QKV_NOGATE_SM80
  constexpr bool QKV_ONLY = false;
#endif
  constexpr int D = 48, BK = 48, BQ = 64 * MT;
  constexpr uint32_t KV_BYTES = 9216u;
  constexpr uint32_t BA_BYTES = (uint32_t)(BQ * 64);
  constexpr uint32_t BB_BYTES = (uint32_t)(BQ * 32);
  constexpr uint32_t B_BYTES  = BA_BYTES + BB_BYTES;
  constexpr uint32_t ST       = KV2B1 ? KV_BYTES : (KV_BYTES + B_BYTES);
  constexpr uint32_t OFF_B_FIXED = 2u * KV_BYTES;
  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t sb = sptr(smem);

  // grid = (rows, nq * heads): (head, qt)-outer, sample-inner -> all S=5 samples stream shared bias slice in L2 lockstep!
  const int rl = (int)blockIdx.x;
  const int hqt = (int)blockIdx.y;
  const int h = hqt / nq, qt = hqt - h * nq, q0 = qt * BQ;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int Wd = heads * D, W4 = (QKV_ONLY ? 3 : 4) * Wd;
  const half* base = qkvg + (size_t)rl * (size_t)n * W4 + h * D;
  const half* biasHead = bias + (size_t)h * (size_t)n * biasStride;

  const int rA0 = tid >> 2, cA = tid & 3, rB = tid >> 1, cB = tid & 1;
  const uint32_t offKA = (uint32_t)(offA32(rA0, cA) * 2);
  const uint32_t offBB = BA_BYTES + (uint32_t)(offB16(rB, cB) * 2);

  // Balanced 5/5/4/4 K/V cp.async across warps 0..3 with 32-bit strides + precomputed bias row bitmask
  const int p2_isV = tid >> 6;
  const int p2_r   = 32 + ((tid & 63) >> 2);
  const uint32_t offP2 = (uint32_t)(p2_isV * 4608) + (uint32_t)(offA32(p2_r, cA) * 2);
  const int p3_isV = (tid >= 96) ? 1 : 0;
  const int p3_r   = p3_isV ? ((tid - 96) >> 1) : rB;
  const uint32_t offP3 = (uint32_t)(p3_isV * 4608) + 3072u + (uint32_t)(offB16(p3_r, cB) * 2);
  const int p4_r   = 16 + rB;
  const uint32_t offP4 = 4608u + 3072u + (uint32_t)(offB16(p4_r, cB) * 2);

  const half* kPtrA0 = base + (size_t)rA0 * (uint32_t)W4 + Wd + cA * 8;
  const half* kPtrP2 = base + (size_t)p2_r * (uint32_t)W4 + (1 + p2_isV) * Wd + cA * 8;
  const half* kPtrP3 = base + (size_t)p3_r * (uint32_t)W4 + (1 + p3_isV) * Wd + 32 + cB * 8;
  const half* kPtrP4 = base + (size_t)p4_r * (uint32_t)W4 + 2 * Wd + 32 + cB * 8;

  const half* bPtrA0 = biasHead + (size_t)(q0 + rA0 < n ? q0 + rA0 : 0) * (uint32_t)biasStride + cA * 8;
  const half* bPtrB0 = biasHead + (size_t)(q0 + rB  < n ? q0 + rB  : 0) * (uint32_t)biasStride + 32 + cB * 8;
  const uint32_t kvStep48 = 48u * (uint32_t)W4;
  const uint32_t bStep32  = 32u * (uint32_t)biasStride;
  const uint32_t bStep64  = 64u * (uint32_t)biasStride;
  uint32_t bOkMask = 0u;
#pragma unroll
  for (int k = 0; k < 2 * MT; ++k) if (q0 + rA0 + k * 32 < n) bOkMask |= (1u << k);
#pragma unroll
  for (int k = 0; k < MT; ++k)     if (q0 + rB  + k * 64 < n) bOkMask |= (1u << (4 + k));

  auto issueKVFast = [&](int st) {
    const uint32_t s = sb + (st ? ST : 0u);
    cp16u(s + offKA, kPtrA0, true);
    cp16u(s + 4608u + offKA, kPtrA0 + (uint32_t)Wd, true);
    cp16u(s + offP2, kPtrP2, true);
    cp16u(s + offP3, kPtrP3, true);
    if (tid < 64) cp16u(s + offP4, kPtrP4, true);
    kPtrA0 += kvStep48; kPtrP2 += kvStep48; kPtrP3 += kvStep48; kPtrP4 += kvStep48;
  };
  auto issueKVLast = [&](int st, int j0) {
    const uint32_t s = sb + (st ? ST : 0u);
    const bool ok0 = j0 + rA0 < n;
    const bool ok2 = j0 + p2_r < n, ok3 = j0 + p3_r < n;
    cp16u(s + offKA, ok0 ? kPtrA0 : base, ok0);
    cp16u(s + 4608u + offKA, ok0 ? (kPtrA0 + (uint32_t)Wd) : base, ok0);
    if constexpr (LAST > 32) cp16u(s + offP2, ok2 ? kPtrP2 : base, ok2);
    cp16u(s + offP3, ok3 ? kPtrP3 : base, ok3);
    if (LAST > 16 && tid < 64) {
      const bool ok4 = j0 + p4_r < n;
      cp16u(s + offP4, ok4 ? kPtrP4 : base, ok4);
    }
  };
  auto issueBFast = [&](int st) {
    const uint32_t dB = KV2B1 ? (sb + OFF_B_FIXED) : (sb + (st ? ST : 0u) + KV_BYTES);
    const half* pA = bPtrA0;
#pragma unroll
    for (int k = 0; k < 2 * MT; ++k) {
      const bool ok = (bOkMask >> k) & 1u;
      cp16u(dB + offKA + (uint32_t)(k * 2048), ok ? pA : biasHead, ok);
      pA += bStep32;
    }
    const half* pB = bPtrB0;
#pragma unroll
    for (int k = 0; k < MT; ++k) {
      const bool ok = (bOkMask >> (4 + k)) & 1u;
      cp16u(dB + offBB + (uint32_t)(k * 2048), ok ? pB : biasHead, ok);
      pB += bStep64;
    }
    bPtrA0 += BK; bPtrB0 += BK;
  };
  auto issueBLast = [&](int st, int j0) {
    const uint32_t dB = KV2B1 ? (sb + OFF_B_FIXED) : (sb + (st ? ST : 0u) + KV_BYTES);
    const bool cAOk = j0 + cA * 8 < n, cBOk = j0 + 32 + cB * 8 < n;
    const half* pA = bPtrA0;
#pragma unroll
    for (int k = 0; k < 2 * MT; ++k) {
      const bool ok = cAOk && (((bOkMask >> k) & 1u) != 0u);
      cp16u(dB + offKA + (uint32_t)(k * 2048), ok ? pA : biasHead, ok);
      pA += bStep32;
    }
    if constexpr (LAST <= 32) return;
    const half* pB = bPtrB0;
#pragma unroll
    for (int k = 0; k < MT; ++k) {
      const bool ok = cBOk && (((bOkMask >> (4 + k)) & 1u) != 0u);
      cp16u(dB + offBB + (uint32_t)(k * 2048), ok ? pB : biasHead, ok);
      pB += bStep64;
    }
  };
  auto issueGate = [&](int st) {
    const uint32_t gBase = KV2B1 ? (sb + OFF_B_FIXED) : (sb + (st ? ST : 0u));
#pragma unroll
    for (int k = 0; k < 2 * MT; ++k) {
      const int qr = rA0 + k * 32, i = q0 + qr;
      cp16u(gBase + (uint32_t)((qr * 48 + cA * 8) * 2), i < n ? (base + (size_t)i * W4 + 3 * Wd + cA * 8) : base, i < n);
    }
#pragma unroll
    for (int k = 0; k < MT; ++k) {
      const int qr = rB + k * 64, i = q0 + qr;
      cp16u(gBase + (uint32_t)((qr * 48 + 32 + cB * 8) * 2), i < n ? (base + (size_t)i * W4 + 3 * Wd + 32 + cB * 8) : base, i < n);
    }
    cpCommit();
  };

  // Start Tile 0 prefetch overlapped with coalesced Q prologue
  const int tiles = (n + BK - 1) / BK;
  if constexpr (KV2B1) {
    if (n >= BK) issueKVFast(0); else issueKVLast(0, 0);
    cpCommit();
  } else {
    if (n >= BK) { issueKVFast(0); issueBFast(0); } else { issueKVLast(0, 0); issueBLast(0, 0); }
    cpCommit();
  }

  constexpr uint32_t Q_OFF = KV2B1 ? OFF_B_FIXED : ST;
#pragma unroll
  for (int k = 0; k < 2 * MT; ++k) {
    const int qr = rA0 + k * 32, i = q0 + qr;
    *reinterpret_cast<uint4*>(smem + Q_OFF + (size_t)offA32(qr, cA) * 2) =
        (i < n) ? *reinterpret_cast<const uint4*>(base + (size_t)i * W4 + cA * 8) : make_uint4(0, 0, 0, 0);
  }
#pragma unroll
  for (int k = 0; k < MT; ++k) {
    const int qr = rB + k * 64, i = q0 + qr;
    *reinterpret_cast<uint4*>(smem + Q_OFF + BA_BYTES + (size_t)offB16(qr, cB) * 2) =
        (i < n) ? *reinterpret_cast<const uint4*>(base + (size_t)i * W4 + 32 + cB * 8) : make_uint4(0, 0, 0, 0);
  }
  __syncthreads();

  uint32_t qa[MT][3][4];
  const float qsc = scale * LOG2E;
  const int qRowL = (lane & 7) + ((lane >> 3) & 1) * 8, qColL = lane >> 4;
  {
    float2 qb[3][2];
    if (qBias) {
#pragma unroll
      for (int ks = 0; ks < 3; ++ks) {
        const int e = h * D + ks * 16 + tig * 2;
        qb[ks][0] = make_float2(qBias[e], qBias[e + 1]);
        qb[ks][1] = make_float2(qBias[e + 8], qBias[e + 9]);
      }
    }
    const __half2 hsc = __float2half2_rn(qsc);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int qr = warp * 16 * MT + mt * 16 + qRowL;
      ldsm4u(qa[mt][0], sb + Q_OFF + (uint32_t)(offA32(qr, qColL) * 2));
      ldsm4u(qa[mt][1], sb + Q_OFF + (uint32_t)(offA32(qr, 2 + qColL) * 2));
      ldsm4u(qa[mt][2], sb + Q_OFF + BA_BYTES + (uint32_t)(offB16(qr, qColL) * 2));
      if (qBias) {
#pragma unroll
        for (int ks = 0; ks < 3; ++ks)
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            float2 f0 = __half22float2(asH2(qa[mt][ks][r])), f1 = __half22float2(asH2(qa[mt][ks][r + 2]));
            qa[mt][ks][r]     = pack2((f0.x + qb[ks][0].x) * qsc, (f0.y + qb[ks][0].y) * qsc);
            qa[mt][ks][r + 2] = pack2((f1.x + qb[ks][1].x) * qsc, (f1.y + qb[ks][1].y) * qsc);
          }
      } else {
#pragma unroll
        for (int ks = 0; ks < 3; ++ks)
#pragma unroll
          for (int e = 0; e < 4; ++e) qa[mt][ks][e] = asU32(__hmul2(asH2(qa[mt][ks][e]), hsc));
      }
    }
  }
  if constexpr (KV2B1) {
    __syncthreads();
    if (n >= BK) issueBFast(0); else issueBLast(0, 0);
    cpCommit();
  }

  const bool warpLive = q0 + warp * 16 * MT < n;
  float o[MT][6][4] = {};
  float lsum0[MT] = {}, lsum2[MT] = {};
  __half2 mxh[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) mxh[mt] = asH2(0xFBFFFBFFu);

  auto loadBias = [&](uint32_t bBase, uint32_t (&sh)[MT][6][2], int keys = 48) {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int qr = warp * 16 * MT + mt * 16 + qRowL;
      uint32_t r0[4], r1[4], r2[4];
      ldsm4u(r0, bBase + (uint32_t)(offA32(qr, qColL) * 2));
      if (keys > 16) ldsm4u(r1, bBase + (uint32_t)(offA32(qr, 2 + qColL) * 2));
      if (keys > 32) ldsm4u(r2, bBase + BA_BYTES + (uint32_t)(offB16(qr, qColL) * 2));
      sh[mt][0][0] = r0[0]; sh[mt][0][1] = r0[1]; sh[mt][1][0] = r0[2]; sh[mt][1][1] = r0[3];
      if (keys > 16) {
        sh[mt][2][0] = r1[0]; sh[mt][2][1] = r1[1]; sh[mt][3][0] = r1[2]; sh[mt][3][1] = r1[3];
      }
      if (keys > 32) {
        sh[mt][4][0] = r2[0]; sh[mt][4][1] = r2[1]; sh[mt][5][0] = r2[2]; sh[mt][5][1] = r2[3];
      }
    }
  };

  // Hot loop: tiles 0 .. tiles-2 (ZERO isLast key-mask branches, ZERO issueGate!)
  for (int tile = 0; tile < tiles - 1; ++tile) {
    const int st = tile & 1;
    const int jNext = (tile + 1) * BK;
    cpWait<0>(); __syncthreads();
    uint32_t sh[MT][6][2];
    const uint32_t stBase = sb + (st ? ST : 0u);
    if constexpr (KV2B1) {
      if (warpLive) loadBias(sb + OFF_B_FIXED, sh);
      __syncthreads();
    }
    if (jNext + BK <= n) { issueKVFast(st ^ 1); issueBFast(st ^ 1); }
    else { issueKVLast(st ^ 1, jNext); issueBLast(st ^ 1, jNext); }
    cpCommit();
    if (!warpLive) continue;
    if constexpr (!KV2B1) loadBias(stBase + KV_BYTES, sh);
    computeCore<MT, 48>(sh, qa, stBase, o, lsum0, lsum2, mxh, tile == 0);
  }

  // Peeled last tile (overlaps Gate prefetch!)
  {
    const int last = tiles - 1, st = last & 1, j0 = last * BK;
    cpWait<0>(); __syncthreads();
    uint32_t sh[MT][6][2];
    const uint32_t stBase = sb + (st ? ST : 0u);
    if constexpr (KV2B1) {
      if (warpLive) loadBias(sb + OFF_B_FIXED, sh, LAST);
      __syncthreads();
    }
    if constexpr (!QKV_ONLY) issueGate(st ^ 1);
    if (warpLive) {
      if constexpr (!KV2B1) loadBias(stBase + KV_BYTES, sh, LAST);
      // Keep the mask for partial groups, including a single live key in the last lane pair.
      // Later groups have only -inf scores and zero V, so neither max, sum nor PV depends on them.
      if (LAST == BK ? tiles * BK > n : j0 + LAST > n) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int nt = 0; nt < LAST / 8; ++nt) {
            const int jg = j0 + nt * 8 + tig * 2;
            if (jg >= n) { sh[mt][nt][0] = 0xFC00FC00u; sh[mt][nt][1] = 0xFC00FC00u; }
            else if (jg + 1 >= n) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u; }
          }
      }
      computeCore<MT, 48, LAST>(sh, qa, stBase, o, lsum0, lsum2, mxh, last == 0);
    }
  }

  if constexpr (!QKV_ONLY) cpWait<0>();
  __syncthreads();
  if (!warpLive) return;
  half* G = (half*)(smem + (KV2B1 ? OFF_B_FIXED : ((tiles & 1) ? ST : 0u))) + (size_t)warp * 16 * MT * 48;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    lsum0[mt] += __shfl_xor_sync(~0u, lsum0[mt], 1); lsum0[mt] += __shfl_xor_sync(~0u, lsum0[mt], 2);
    lsum2[mt] += __shfl_xor_sync(~0u, lsum2[mt], 1); lsum2[mt] += __shfl_xor_sync(~0u, lsum2[mt], 2);
    const float inv0 = 1.f / lsum0[mt], inv1 = 1.f / lsum2[mt];
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      const int e = et * 8 + tig * 2;
      if constexpr (QKV_ONLY) {
        auto halfGate = [](float v) {
          asm volatile("" : "+f"(v));
          return v * 0.5f;
        };
        *reinterpret_cast<half2*>(G + (mt * 16 + g) * 48 + e)     = __floats2half2_rn(halfGate(o[mt][et][0] * inv0), halfGate(o[mt][et][1] * inv0));
        *reinterpret_cast<half2*>(G + (mt * 16 + g + 8) * 48 + e) = __floats2half2_rn(halfGate(o[mt][et][2] * inv1), halfGate(o[mt][et][3] * inv1));
      } else {
        const float2 a  = __half22float2(*reinterpret_cast<const half2*>(G + (mt * 16 + g) * 48 + e));
        const float2 b2 = __half22float2(*reinterpret_cast<const half2*>(G + (mt * 16 + g + 8) * 48 + e));
        *reinterpret_cast<half2*>(G + (mt * 16 + g) * 48 + e)     = __floats2half2_rn(o[mt][et][0] * inv0 * sigm(a.x),  o[mt][et][1] * inv0 * sigm(a.y));
        *reinterpret_cast<half2*>(G + (mt * 16 + g + 8) * 48 + e) = __floats2half2_rn(o[mt][et][2] * inv1 * sigm(b2.x), o[mt][et][3] * inv1 * sigm(b2.y));
      }
    }
  }
  __syncwarp();
#pragma unroll
  for (int k = 0; k < 3 * MT; ++k) {
    const int u = k * 32 + lane, rq = u / 6, c = (u % 6) * 8, i = q0 + warp * 16 * MT + rq;
    if (i < n) {
      *reinterpret_cast<uint4*>(out + ((size_t)rl * n + i) * Wd + h * D + c) = *reinterpret_cast<const uint4*>(G + rq * 48 + c);
    }
  }
#else
  (void)qkvg; (void)bias; (void)biasStride; (void)out; (void)n; (void)heads; (void)nq; (void)scale; (void)qBias;
  __trap();
#endif
}
#else
;
#endif

#if LF_DIFF_ATTN80_BK32
__host__ __device__ constexpr size_t smem32(int MT) {
  // Full2S: KV = 32*48*2*2 = 6,144 B, Bias = (64*MT)*32*2 = 8,192 B (MT=2) / 4,096 B (MT=1)
  return 2u * (6144u + (size_t)(64 * MT) * 64u);
}
__host__ __device__ constexpr size_t smem32Pack(bool KV2B1) {
  return KV2B1 ? (2u * 12288u + 8192u) : (2u * (12288u + 8192u));
}

// Rule 5 (loaded-code portability): probe cudaFuncGetAttributes ptxVersion in [80, 89) before smemAttr.
template <class Fn>
inline bool probeSm80Attn(Fn fn, int smemBytes) {
  if (!fitsSmem(smemBytes)) return false;
  cudaFuncAttributes a{};
  const cudaError_t err = cudaFuncGetAttributes(&a, fn);
  if (err != cudaSuccess || a.ptxVersion < 80 || a.ptxVersion >= 89) {
    cudaGetLastError();
    return false;
  }
  smemAttr(fn, smemBytes);
  return true;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
// Pure-16bit (HMMA.16816.F16 P*V) BK=32 compute core with --approx warp-uniform online-softmax tile skip:
//   - Rule 1: uses __hmax2_nan (HMNMX2.NAN) and unordered __hgtu2 (HSET2.GTU) alongside ordered __hlt2
//     so NaN in Q, K, or Bias propagates into mxh/o/lsum and can NEVER be dropped by a skipped tile
//     (V loads are skipped on skipped tiles, so DO_SKIP=true is strictly gated on lfmath::allowApprox()).
template <int MT, bool CACHE_HM, bool DO_SKIP>
__device__ __forceinline__ void computeCore32A16(
    uint32_t (&sh)[MT][4][2], const uint32_t (&qa)[MT][3][4], uint32_t kvBase,
    uint32_t (&o)[MT][6][2], float (&lsum0)[MT], float (&lsum2)[MT],
    __half2 (&mxh)[MT], uint32_t (&hm0)[MT], uint32_t (&hm1)[MT], bool isFirst,
    __half2 hNegTau) {
  constexpr uint32_t KA_BYTES = 2048u, K_BYTES = 3072u;
  const int lane = (int)threadIdx.x & 31;
  const __half2 h4 = __float2half2_rn(LF_SPEC_RISE16), h8 = __float2half2_rn(8.f);

  const uint32_t kRdA = kvBase + (uint32_t)(offA32(lane & 7, lane >> 3) * 2);
  const uint32_t kRdB = kvBase + KA_BYTES + (uint32_t)(offB16((lane >> 4) * 8 + (lane & 7), (lane >> 3) & 1) * 2);
  uint32_t ka0[4], ka1[4], kb[4];
  ldsm4u(ka0, kRdA);
  ldsm4u(kb,  kRdB);
#pragma unroll
  for (int nt = 0; nt < 4; nt += 2) {
    ldsm4u(ka1, kRdA + (uint32_t)((nt + 1) * 512));
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      mma16816h(sh[mt][nt], qa[mt][0], ka0[0], ka0[1]);
      mma16816h(sh[mt][nt], qa[mt][1], ka0[2], ka0[3]);
      mma16816h(sh[mt][nt], qa[mt][2], kb[0],  kb[1]);
    }
    if (nt + 2 < 4) ldsm4u(ka0, kRdA + (uint32_t)((nt + 2) * 512));
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      mma16816h(sh[mt][nt + 1], qa[mt][0], ka1[0], ka1[1]);
      mma16816h(sh[mt][nt + 1], qa[mt][1], ka1[2], ka1[3]);
      mma16816h(sh[mt][nt + 1], qa[mt][2], kb[2],  kb[3]);
    }
    if (nt + 2 < 4) ldsm4u(kb, kRdB + (uint32_t)((nt + 2) * 256));
  }

  const int vRowL = ((lane >> 3) & 1) * 8 + (lane & 7);
  const uint32_t vRdA0 = kvBase + K_BYTES + (uint32_t)(offA32(vRowL, lane >> 4) * 2);
  const uint32_t vRdA1 = vRdA0 ^ 32u;
  const uint32_t vRdB0 = kvBase + K_BYTES + KA_BYTES + (uint32_t)(offB16(vRowL, lane >> 4) * 2);
  uint32_t va0[4], va1[4], vb0[4];
  if constexpr (!DO_SKIP) {
    ldsm4tu(va0, vRdA0);
  }

  // Persistent half2 speculative softmax with NaN-propagating __hmax2_nan and unordered __hgtu2
  uint32_t bm[MT], overBits = 0u;
  uint32_t skipMask = 0x3C003C00u;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    __half2 x0 = __hmax2_nan(__hmax2_nan(asH2(sh[mt][0][0]), asH2(sh[mt][1][0])),
                             __hmax2_nan(asH2(sh[mt][2][0]), asH2(sh[mt][3][0])));
    __half2 x1 = __hmax2_nan(__hmax2_nan(asH2(sh[mt][0][1]), asH2(sh[mt][1][1])),
                             __hmax2_nan(asH2(sh[mt][2][1]), asH2(sh[mt][3][1])));
    bm[mt] = asU32(__hmax2_nan(asH2(__byte_perm(asU32(x0), asU32(x1), 0x5410u)),
                               asH2(__byte_perm(asU32(x0), asU32(x1), 0x7632u))));
    const __half2 diff = __hsub2(asH2(bm[mt]), mxh[mt]);
    overBits |= asU32(__hgtu2(diff, h4));
    if constexpr (DO_SKIP) {
      skipMask &= asU32(__hlt2(diff, hNegTau));
    }
  }
  if constexpr (DO_SKIP) {
    if (!isFirst && __all_sync(~0u, skipMask == 0x3C003C00u)) return;
    ldsm4tu(va0, vRdA0);
  }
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
        for (int et = 0; et < 6; ++et) {
          o[mt][et][0] = asU32(__hmul2(asH2(o[mt][et][0]), hc0));
          o[mt][et][1] = asU32(__hmul2(asH2(o[mt][et][1]), hc1));
        }
        const float2 cf = __half22float2(asH2(sc2));
        lsum0[mt] *= cf.x; lsum2[mt] *= cf.y;
      }
      mxh[mt] = nm;
      if constexpr (CACHE_HM) {
        const uint32_t u = asU32(nm);
        hm0[mt] = __byte_perm(u, u, 0x1010u);
        hm1[mt] = __byte_perm(u, u, 0x3232u);
      }
    }
  }

  auto getH0 = [&](int mt) -> __half2 {
    if constexpr (CACHE_HM) return asH2(hm0[mt]);
    else { const uint32_t u = asU32(mxh[mt]); return asH2(__byte_perm(u, u, 0x1010u)); }
  };
  auto getH1 = [&](int mt) -> __half2 {
    if constexpr (CACHE_HM) return asH2(hm1[mt]);
    else { const uint32_t u = asU32(mxh[mt]); return asH2(__byte_perm(u, u, 0x3232u)); }
  };
  auto doExp = [&](uint32_t s, __half2 hm) -> uint32_t {
    return ex2h2(asU32(__hsub2(__hsub2(asH2(s), hm), h8)));
  };

  __half2 lsH0[MT], lsH1[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) lsH0[mt] = lsH1[mt] = asH2(0u);
  uint32_t pa0[4];
  {
    const __half2 h00 = getH0(0), h01 = getH1(0);
    pa0[0] = doExp(sh[0][0][0], h00); pa0[1] = doExp(sh[0][0][1], h01);
    pa0[2] = doExp(sh[0][1][0], h00); pa0[3] = doExp(sh[0][1][1], h01);
  }
#pragma unroll
  for (int t = 0; t < 2; ++t) {
    ldsm4tu(va1, vRdA1 + (uint32_t)(t * 1024));
    lsH0[0] = __hadd2(lsH0[0], __hadd2(asH2(pa0[0]), asH2(pa0[2])));
    lsH1[0] = __hadd2(lsH1[0], __hadd2(asH2(pa0[1]), asH2(pa0[3])));
    mma16816h(o[0][0], pa0, va0[0], va0[1]);
    mma16816h(o[0][1], pa0, va0[2], va0[3]);
    ldsm4tu(vb0, vRdB0 + (uint32_t)(t * 512));
    if constexpr (MT == 2) {
      uint32_t pa1[4];
      {
        const __half2 h10 = getH0(1), h11 = getH1(1);
        pa1[0] = doExp(sh[1][2 * t][0],     h10);
        pa1[1] = doExp(sh[1][2 * t][1],     h11);
        pa1[2] = doExp(sh[1][2 * t + 1][0], h10);
        pa1[3] = doExp(sh[1][2 * t + 1][1], h11);
      }
      mma16816h(o[0][2], pa0, va1[0], va1[1]);
      mma16816h(o[0][3], pa0, va1[2], va1[3]);
      mma16816h(o[1][0], pa1, va0[0], va0[1]);
      mma16816h(o[1][1], pa1, va0[2], va0[3]);
      if (t == 0) ldsm4tu(va0, vRdA0 + 1024u);
      mma16816h(o[0][4], pa0, vb0[0], vb0[1]);
      mma16816h(o[0][5], pa0, vb0[2], vb0[3]);
      if (t == 0) {
        const __half2 h00 = getH0(0), h01 = getH1(0);
        pa0[0] = doExp(sh[0][2][0], h00); pa0[1] = doExp(sh[0][2][1], h01);
        pa0[2] = doExp(sh[0][3][0], h00); pa0[3] = doExp(sh[0][3][1], h01);
      }
      lsH0[1] = __hadd2(lsH0[1], __hadd2(asH2(pa1[0]), asH2(pa1[2])));
      lsH1[1] = __hadd2(lsH1[1], __hadd2(asH2(pa1[1]), asH2(pa1[3])));
      mma16816h(o[1][2], pa1, va1[0], va1[1]);
      mma16816h(o[1][3], pa1, va1[2], va1[3]);
      mma16816h(o[1][4], pa1, vb0[0], vb0[1]);
      mma16816h(o[1][5], pa1, vb0[2], vb0[3]);
    } else {
      if (t == 0) ldsm4tu(va0, vRdA0 + 1024u);
      mma16816h(o[0][2], pa0, va1[0], va1[1]);
      mma16816h(o[0][3], pa0, va1[2], va1[3]);
      mma16816h(o[0][4], pa0, vb0[0], vb0[1]);
      mma16816h(o[0][5], pa0, vb0[2], vb0[3]);
      if (t == 0) {
        const __half2 h00 = getH0(0), h01 = getH1(0);
        pa0[0] = doExp(sh[0][2][0], h00); pa0[1] = doExp(sh[0][2][1], h01);
        pa0[2] = doExp(sh[0][3][0], h00); pa0[3] = doExp(sh[0][3][1], h01);
      }
    }
  }
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const float2 f0 = __half22float2(lsH0[mt]), f1 = __half22float2(lsH1[mt]);
    lsum0[mt] += f0.x + f0.y;
    lsum2[mt] += f1.x + f1.y;
  }
}
#endif

// Peeled BK=32 Pure-16bit Kernel Family (Ampere 80 <= cc < 89; gated on haccAllowed() + pvOvfDev())
template <int MT, bool DO_SKIP>
__global__ void __launch_bounds__(128, fitBlocks(MT == 1 ? 6 : 4, smem32(MT)))
diffAttn32K(const half* __restrict__ qkvg, const half* __restrict__ bias, int biasStride,
            half* __restrict__ out, int n, int heads, int nq, float scale, const float* __restrict__ qBias,
            float skipTau, unsigned* __restrict__ ovf)
#if LF_OWN(4)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  constexpr int D = 48, BK = 32, BQ = 64 * MT;
  constexpr uint32_t KA_BYTES = 2048u, K_BYTES = 3072u, KV_BYTES = 6144u;
  constexpr uint32_t B_BYTES = (uint32_t)(BQ * 64);
  constexpr uint32_t STAGE = KV_BYTES + B_BYTES;
  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t sb = sptr(smem);

  const int rl = (int)blockIdx.x, hqt = (int)blockIdx.y;
  const int h = hqt / nq, qt = hqt - h * nq, q0 = qt * BQ;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int Wd = heads * D, W4 = 4 * Wd;
  const half* base = qkvg + (size_t)rl * (size_t)n * W4 + h * D;
  const half* biasHead = bias + (size_t)h * (size_t)n * biasStride;

  const int rA = tid >> 2, cA = tid & 3;
  const int isV = tid >> 6, rB = (tid & 63) >> 1, cB = tid & 1;
  const uint32_t offKA = (uint32_t)(offA32(rA, cA) * 2);
  const uint32_t offKV_B = (uint32_t)(isV * K_BYTES) + KA_BYTES + (uint32_t)(offB16(rB, cB) * 2);

  const int tiles = (n + BK - 1) / BK;
  const int ft = n / BK;
  const int tile0 = (DO_SKIP && ft > 1) ? min(q0 / BK, ft - 1) : 0;
  int kt = tile0;

  const uint32_t kvStep = 32u * (uint32_t)W4;
  const uint32_t bStep32 = 32u * (uint32_t)biasStride;
  const half* kPtrA = base + (size_t)(tile0 * BK + rA) * (uint32_t)W4 + Wd + cA * 8;
  const half* kPtrB = base + (size_t)(tile0 * BK + rB) * (uint32_t)W4 + (1 + isV) * Wd + 32 + cB * 8;
  const half* bPtr  = biasHead + (size_t)(q0 + rA < n ? q0 + rA : 0) * (uint32_t)biasStride + tile0 * BK + cA * 8;
  uint32_t bOkMask = 0u;
#pragma unroll
  for (int k = 0; k < 2 * MT; ++k) if (q0 + rA + k * 32 < n) bOkMask |= (1u << k);

  auto issueFast = [&](int st) {
    const uint32_t s = sb + (st ? STAGE : 0u);
    cp16u(s + offKA, kPtrA, true);
    cp16u(s + K_BYTES + offKA, kPtrA + (uint32_t)Wd, true);
    cp16u(s + offKV_B, kPtrB, true);
    const half* pB = bPtr;
    const uint32_t dB = s + KV_BYTES + offKA;
#pragma unroll
    for (int k = 0; k < 2 * MT; ++k) {
      const bool ok = (bOkMask >> k) & 1u;
      cp16u(dB + (uint32_t)(k * 2048), ok ? pB : biasHead, ok);
      pB += bStep32;
    }
    if constexpr (DO_SKIP) {
      const bool wrap = (++kt == ft);
      if (wrap) kt = 0;
      const ptrdiff_t dkv = wrap ? (-(ptrdiff_t)(ft - 1) * (ptrdiff_t)kvStep) : (ptrdiff_t)kvStep;
      kPtrA += dkv; kPtrB += dkv;
      bPtr  += wrap ? (-(ptrdiff_t)(ft - 1) * (ptrdiff_t)BK) : (ptrdiff_t)BK;
    } else {
      kPtrA += kvStep; kPtrB += kvStep; bPtr += BK;
    }
    cpCommit();
  };
  auto issueLast = [&](int st, int j0) {
    const uint32_t s = sb + (st ? STAGE : 0u);
    const bool okA = j0 + rA < n, okB = j0 + rB < n;
    const half* lKA = base + (size_t)(j0 + rA) * (uint32_t)W4 + Wd + cA * 8;
    const half* lKB = base + (size_t)(j0 + rB) * (uint32_t)W4 + (1 + isV) * Wd + 32 + cB * 8;
    cp16u(s + offKA, okA ? lKA : base, okA);
    cp16u(s + K_BYTES + offKA, okA ? (lKA + (uint32_t)Wd) : base, okA);
    cp16u(s + offKV_B, okB ? lKB : base, okB);
    const bool cOk = j0 + cA * 8 < n;
    const half* pB = biasHead + (size_t)(q0 + rA < n ? q0 + rA : 0) * (uint32_t)biasStride + j0 + cA * 8;
    const uint32_t dB = s + KV_BYTES + offKA;
#pragma unroll
    for (int k = 0; k < 2 * MT; ++k) {
      const bool ok = cOk && (((bOkMask >> k) & 1u) != 0u);
      cp16u(dB + (uint32_t)(k * 2048), ok ? pB : biasHead, ok);
      pB += bStep32;
    }
    cpCommit();
  };
  auto issueGate = [&](int st) {
    const uint32_t gBase = sb + (st ? STAGE : 0u);
#pragma unroll
    for (int k = 0; k < 2 * MT; ++k) {
      const int qr = rA + k * 32, i = q0 + qr;
      cp16u(gBase + (uint32_t)((qr * 48 + cA * 8) * 2), i < n ? (base + (size_t)i * W4 + 3 * Wd + cA * 8) : base, i < n);
    }
#pragma unroll
    for (int k = 0; k < MT; ++k) {
      const int qr = (tid >> 1) + k * 64, i = q0 + qr;
      cp16u(gBase + (uint32_t)((qr * 48 + 32 + (tid & 1) * 8) * 2), i < n ? (base + (size_t)i * W4 + 3 * Wd + 32 + (tid & 1) * 8) : base, i < n);
    }
    cpCommit();
  };

  if (ft > 0) issueFast(0); else issueLast(0, 0);

  constexpr uint32_t Q_OFF = STAGE, QB_OFF = (uint32_t)(BQ * 64);
  const int brL = lane >> 2, bcL = lane & 3;
#pragma unroll
  for (int k = 0; k < 2 * MT; ++k) {
    const int qr = warp * 16 * MT + brL + k * 8, i = q0 + qr;
    *reinterpret_cast<uint4*>(smem + Q_OFF + (size_t)offA32(qr, bcL) * 2) =
        (i < n) ? *reinterpret_cast<const uint4*>(base + (size_t)i * W4 + bcL * 8) : make_uint4(0, 0, 0, 0);
  }
#pragma unroll
  for (int k = 0; k < MT; ++k) {
    const int rq = (lane >> 1) + k * 16, c = lane & 1, qr = warp * 16 * MT + rq, i = q0 + qr;
    *reinterpret_cast<uint4*>(smem + Q_OFF + QB_OFF + (size_t)offB16(qr, c) * 2) =
        (i < n) ? *reinterpret_cast<const uint4*>(base + (size_t)i * W4 + 32 + c * 8) : make_uint4(0, 0, 0, 0);
  }
  __syncwarp();

  uint32_t qa[MT][3][4];
  const float qsc = scale * LOG2E;
  const int qRowL = (lane & 7) + ((lane >> 3) & 1) * 8, qColL = lane >> 4;
  {
    float2 qb[3][2];
    if (qBias) {
#pragma unroll
      for (int ks = 0; ks < 3; ++ks) {
        const int e = h * D + ks * 16 + tig * 2;
        qb[ks][0] = make_float2(qBias[e], qBias[e + 1]);
        qb[ks][1] = make_float2(qBias[e + 8], qBias[e + 9]);
      }
    }
    const __half2 hsc = __float2half2_rn(qsc);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int qr = warp * 16 * MT + mt * 16 + qRowL;
      ldsm4u(qa[mt][0], sb + Q_OFF + (uint32_t)(offA32(qr, qColL) * 2));
      ldsm4u(qa[mt][1], sb + Q_OFF + (uint32_t)(offA32(qr, 2 + qColL) * 2));
      ldsm4u(qa[mt][2], sb + Q_OFF + QB_OFF + (uint32_t)(offB16(qr, qColL) * 2));
      if (qBias) {
#pragma unroll
        for (int ks = 0; ks < 3; ++ks)
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            float2 f0 = __half22float2(asH2(qa[mt][ks][r])), f1 = __half22float2(asH2(qa[mt][ks][r + 2]));
            qa[mt][ks][r]     = pack2((f0.x + qb[ks][0].x) * qsc, (f0.y + qb[ks][0].y) * qsc);
            qa[mt][ks][r + 2] = pack2((f1.x + qb[ks][1].x) * qsc, (f1.y + qb[ks][1].y) * qsc);
          }
      } else {
#pragma unroll
        for (int ks = 0; ks < 3; ++ks)
#pragma unroll
          for (int e = 0; e < 4; ++e) qa[mt][ks][e] = asU32(__hmul2(asH2(qa[mt][ks][e]), hsc));
      }
    }
  }

  const bool warpLive = q0 + warp * 16 * MT < n;
  uint32_t o[MT][6][2] = {};
  float lsum0[MT] = {}, lsum2[MT] = {};
  __half2 mxh[MT];
  uint32_t hm0[MT], hm1[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) { mxh[mt] = asH2(0xFBFFFBFFu); hm0[mt] = hm1[mt] = 0xFBFFFBFFu; }
  const __half2 hNegTau = __float2half2_rn(-skipTau);

  auto loadBias32 = [&](uint32_t bBase, uint32_t (&sh)[MT][4][2]) {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int qr = warp * 16 * MT + mt * 16 + qRowL;
      uint32_t r0[4], r1[4];
      ldsm4u(r0, bBase + (uint32_t)(offA32(qr, qColL) * 2));
      ldsm4u(r1, bBase + (uint32_t)(offA32(qr, 2 + qColL) * 2));
      sh[mt][0][0] = r0[0]; sh[mt][0][1] = r0[1]; sh[mt][1][0] = r0[2]; sh[mt][1][1] = r0[3];
      sh[mt][2][0] = r1[0]; sh[mt][2][1] = r1[1]; sh[mt][3][0] = r1[2]; sh[mt][3][1] = r1[3];
    }
  };

  const int fullLoopEnd = (ft > 0) ? (ft - 1) : 0;
  for (int tile = 0; tile < fullLoopEnd; ++tile) {
    const int st = tile & 1;
    cpWait<0>(); __syncthreads();
    issueFast(st ^ 1);
    if (!warpLive) continue;
    const uint32_t stBase = sb + (st ? STAGE : 0u);
    uint32_t sh[MT][4][2];
    loadBias32(stBase + KV_BYTES, sh);
    computeCore32A16<MT, true, DO_SKIP>(sh, qa, stBase, o, lsum0, lsum2, mxh, hm0, hm1, tile == 0, hNegTau);
  }
  if (tiles > ft && ft > 0) {
    const int tile = ft - 1, st = tile & 1;
    cpWait<0>(); __syncthreads();
    issueLast(st ^ 1, ft * BK);
    if (warpLive) {
      const uint32_t stBase = sb + (st ? STAGE : 0u);
      uint32_t sh[MT][4][2];
      loadBias32(stBase + KV_BYTES, sh);
      computeCore32A16<MT, true, DO_SKIP>(sh, qa, stBase, o, lsum0, lsum2, mxh, hm0, hm1, tile == 0, hNegTau);
    }
  }
  {
    const int last = tiles - 1, st = last & 1, j0 = ft * BK;
    cpWait<0>(); __syncthreads();
    issueGate(st ^ 1);
    if (warpLive) {
      const uint32_t stBase = sb + (st ? STAGE : 0u);
      uint32_t sh[MT][4][2];
      loadBias32(stBase + KV_BYTES, sh);
      if (tiles * BK > n) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            const int jg = j0 + nt * 8 + tig * 2;
            if (jg >= n) { sh[mt][nt][0] = 0xFC00FC00u; sh[mt][nt][1] = 0xFC00FC00u; }
            else if (jg + 1 >= n) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u; }
          }
      }
      computeCore32A16<MT, true, DO_SKIP>(sh, qa, stBase, o, lsum0, lsum2, mxh, hm0, hm1, last == 0, hNegTau);
    }
  }

  cpWait<0>(); __syncthreads();
  if (!warpLive) return;
  half* G = (half*)(smem + ((tiles & 1) ? STAGE : 0u)) + (size_t)warp * 16 * MT * 48;
  uint32_t badBits = 0u;  // (a 16-bit PV sum past its range stays Inf/NaN to here -> rerun on 32-bit sums)
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    lsum0[mt] += __shfl_xor_sync(~0u, lsum0[mt], 1); lsum0[mt] += __shfl_xor_sync(~0u, lsum0[mt], 2);
    lsum2[mt] += __shfl_xor_sync(~0u, lsum2[mt], 1); lsum2[mt] += __shfl_xor_sync(~0u, lsum2[mt], 2);
    const int row0 = q0 + warp * 16 * MT + mt * 16 + g, row1 = row0 + 8;
    if (row0 < n) {
      if (!isfinite(lsum0[mt]) || !(lsum0[mt] > 0.f)) badBits |= 1u;
#pragma unroll
      for (int et = 0; et < 6; ++et) badBits |= __vcmpeq2(o[mt][et][0] & 0x7C007C00u, 0x7C007C00u);
    }
    if (row1 < n) {
      if (!isfinite(lsum2[mt]) || !(lsum2[mt] > 0.f)) badBits |= 1u;
#pragma unroll
      for (int et = 0; et < 6; ++et) badBits |= __vcmpeq2(o[mt][et][1] & 0x7C007C00u, 0x7C007C00u);
    }
  }
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const float inv0 = 1.f / lsum0[mt], inv1 = 1.f / lsum2[mt];
    const int row0 = q0 + warp * 16 * MT + mt * 16 + g;
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 a  = __half22float2(*reinterpret_cast<const half2*>(G + (mt * 16 + g) * 48 + e));
      const float2 b2 = __half22float2(*reinterpret_cast<const half2*>(G + (mt * 16 + g + 8) * 48 + e));
      const float2 o01 = __half22float2(asH2(o[mt][et][0]));
      const float2 o23 = __half22float2(asH2(o[mt][et][1]));
      const half2 h0 = __floats2half2_rn(o01.x * inv0 * sigm(a.x),  o01.y * inv0 * sigm(a.y));
      const half2 h1 = __floats2half2_rn(o23.x * inv1 * sigm(b2.x), o23.y * inv1 * sigm(b2.y));
      *reinterpret_cast<half2*>(G + (mt * 16 + g) * 48 + e)     = h0;
      *reinterpret_cast<half2*>(G + (mt * 16 + g + 8) * 48 + e) = h1;
      // (the stored value too: a finite sum over a finite weight can round past half's range: CODEX)
      if (row0 < n)     badBits |= __vcmpeq2(*reinterpret_cast<const unsigned*>(&h0) & 0x7C007C00u, 0x7C007C00u);
      if (row0 + 8 < n) badBits |= __vcmpeq2(*reinterpret_cast<const unsigned*>(&h1) & 0x7C007C00u, 0x7C007C00u);
    }
  }
  if (__any_sync(~0u, badBits != 0u) && lane == 0 && ovf) atomicExch(ovf, 1u);
  __syncwarp();
#pragma unroll
  for (int k = 0; k < 3 * MT; ++k) {
    const int u = k * 32 + lane, rq = u / 6, c = (u % 6) * 8, i = q0 + warp * 16 * MT + rq;
    if (i < n) {
      *reinterpret_cast<uint4*>(out + ((size_t)rl * n + i) * Wd + h * D + c) = *reinterpret_cast<const uint4*>(G + rq * 48 + c);
    }
  }
#else
  (void)qkvg; (void)bias; (void)biasStride; (void)out; (void)n; (void)heads; (void)nq; (void)scale; (void)qBias; (void)skipTau; (void)ovf;
  __trap();
#endif
}
#else
;
#endif

// Peeled BK=32 Cross-(Head, Sample) Wave-Packed Pure-16bit Kernel (n >= 65 so a CTA spans <= 2 units)
template <bool KV2B1, bool DO_SKIP>
__global__ void __launch_bounds__(128, fitBlocks(KV2B1 ? 3 : 4, smem32Pack(KV2B1)))
diffAttn32PackK(const half* __restrict__ qkvg, const half* __restrict__ bias, int biasStride,
                half* __restrict__ out, int n, int heads, int rows, float scale, const float* __restrict__ qBias,
                float skipTau, unsigned* __restrict__ ovf)
#if LF_OWN(4)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  constexpr int D = 48, BK = 32, BQ_W = 32;
  constexpr uint32_t KA_BYTES = 2048u, K_BYTES = 3072u, KV_BYTES = 6144u;
  constexpr uint32_t STAGE_KV = 2u * KV_BYTES;
  constexpr uint32_t B_BYTES  = 8192u;
  constexpr uint32_t STAGE    = KV2B1 ? STAGE_KV : (STAGE_KV + B_BYTES);
  constexpr uint32_t OFF_B_FIXED = 2u * STAGE_KV;
  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t sb = sptr(smem);

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int T = (n + BQ_W - 1) / BQ_W;
  const int units = rows * heads;
  const int first = (int)blockIdx.x * 4;
  const int u0 = first / T;
  const int mine = first + warp;
  const int unit = mine / T;
  const int i00 = (mine - unit * T) * BQ_W;
  const bool warpLive = (unit < units);
  const bool two = (u0 + 1 < units) && (first + 4 > (u0 + 1) * T);

  const int Wd = heads * D, W4 = 4 * Wd;
  auto baseOf = [&](int u) -> const half* {
    const int hh = u / rows, rrl = u - hh * rows;
    return qkvg + (size_t)rrl * (size_t)n * W4 + hh * D;
  };
  const int safeUnit = warpLive ? unit : u0;
  const int h = safeUnit / rows;
  const int rl = safeUnit - h * rows;
  const half* baseW = baseOf(safeUnit);
  const half* biasHead = bias + (size_t)h * (size_t)n * biasStride;
  const uint32_t kvSlotOff = (uint32_t)(safeUnit - u0) * KV_BYTES;

  const int tiles = (n + BK - 1) / BK;
  const int ft = n / BK;
  const int tile0 = (DO_SKIP && ft > 1) ? min(first - u0 * T, ft - 1) : 0;
  int kt = tile0;

  const int rA = tid >> 2, cA = tid & 3;
  const int isV = tid >> 6, rB = (tid & 63) >> 1, cB = tid & 1;
  const uint32_t offKA = (uint32_t)(offA32(rA, cA) * 2);
  const uint32_t offKV_B = (uint32_t)(isV * K_BYTES) + KA_BYTES + (uint32_t)(offB16(rB, cB) * 2);
  const half* b0 = baseOf(u0);
  const ptrdiff_t u1Off = two ? (baseOf(u0 + 1) - b0) : 0;
  const half* kPtrA = b0 + (size_t)(tile0 * BK + rA) * (uint32_t)W4 + Wd + cA * 8;
  const half* kPtrB = b0 + (size_t)(tile0 * BK + rB) * (uint32_t)W4 + (1 + isV) * Wd + 32 + cB * 8;
  const uint32_t kvStep = 32u * (uint32_t)W4;
  const ptrdiff_t kvWrap = -(ptrdiff_t)(ft - 1) * (ptrdiff_t)kvStep;
  const ptrdiff_t bWrap  = -(ptrdiff_t)(ft - 1) * (ptrdiff_t)BK;

  const int brL = lane >> 2, bcL = lane & 3;
  const uint32_t offBW0 = (uint32_t)(offA32(warp * 32 + brL, bcL) * 2);
  const half* bWPtr = biasHead + (size_t)(warpLive && i00 + brL < n ? i00 + brL : 0) * (uint32_t)biasStride + tile0 * BK + bcL * 8;
  const uint32_t bWStep8 = 8u * (uint32_t)biasStride;
  uint32_t bOkMask = 0u;
#pragma unroll
  for (int k = 0; k < 4; ++k) if (warpLive && (i00 + brL + k * 8 < n)) bOkMask |= (1u << k);

  auto issueKVFast = [&](int st) {
    const uint32_t s0 = sb + (st ? STAGE : 0u);
    cp16u(s0 + offKA, kPtrA, true);
    cp16u(s0 + K_BYTES + offKA, kPtrA + (uint32_t)Wd, true);
    cp16u(s0 + offKV_B, kPtrB, true);
    if (two) {
      const uint32_t s1 = s0 + KV_BYTES;
      cp16u(s1 + offKA, kPtrA + u1Off, true);
      cp16u(s1 + K_BYTES + offKA, kPtrA + u1Off + (uint32_t)Wd, true);
      cp16u(s1 + offKV_B, kPtrB + u1Off, true);
    }
    if constexpr (DO_SKIP) {
      const ptrdiff_t dkv = (kt + 1 == ft) ? kvWrap : (ptrdiff_t)kvStep;
      kPtrA += dkv; kPtrB += dkv;
    } else {
      kPtrA += kvStep; kPtrB += kvStep;
    }
  };
  auto issueKVLast = [&](int st, int j0) {
    const uint32_t s0 = sb + (st ? STAGE : 0u);
    const bool okA = j0 + rA < n, okB = j0 + rB < n;
    const half* lKA = b0 + (size_t)(j0 + rA) * (uint32_t)W4 + Wd + cA * 8;
    const half* lKB = b0 + (size_t)(j0 + rB) * (uint32_t)W4 + (1 + isV) * Wd + 32 + cB * 8;
    cp16u(s0 + offKA, okA ? lKA : b0, okA);
    cp16u(s0 + K_BYTES + offKA, okA ? (lKA + (uint32_t)Wd) : b0, okA);
    cp16u(s0 + offKV_B, okB ? lKB : b0, okB);
    if (two) {
      const uint32_t s1 = s0 + KV_BYTES;
      const half* b1 = b0 + u1Off;
      cp16u(s1 + offKA, okA ? (lKA + u1Off) : b1, okA);
      cp16u(s1 + K_BYTES + offKA, okA ? (lKA + u1Off + (uint32_t)Wd) : b1, okA);
      cp16u(s1 + offKV_B, okB ? (lKB + u1Off) : b1, okB);
    }
  };
  auto issueBFast = [&](int st) {
    const uint32_t dB = (KV2B1 ? (sb + OFF_B_FIXED) : (sb + (st ? STAGE : 0u) + STAGE_KV)) + offBW0;
    const half* pB = bWPtr;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const bool ok = (bOkMask >> k) & 1u;
      cp16u(dB + (uint32_t)(k * 512), ok ? pB : biasHead, ok);
      pB += bWStep8;
    }
    if constexpr (DO_SKIP) {
      const bool wrap = (++kt == ft);
      if (wrap) kt = 0;
      bWPtr += wrap ? bWrap : (ptrdiff_t)BK;
    } else {
      bWPtr += BK;
    }
  };
  auto issueBLast = [&](int st, int j0) {
    const uint32_t dB = (KV2B1 ? (sb + OFF_B_FIXED) : (sb + (st ? STAGE : 0u) + STAGE_KV)) + offBW0;
    const bool cOk = j0 + bcL * 8 < n;
    const half* pB = biasHead + (size_t)(warpLive && i00 + brL < n ? i00 + brL : 0) * (uint32_t)biasStride + j0 + bcL * 8;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const bool ok = cOk && (((bOkMask >> k) & 1u) != 0u);
      cp16u(dB + (uint32_t)(k * 512), ok ? pB : biasHead, ok);
      pB += bWStep8;
    }
  };
  auto issueGate = [&](int st) {
    const uint32_t gBase = (sb + (st ? STAGE : 0u)) + (uint32_t)(warp * 32 * 48 * 2);
#pragma unroll
    for (int k = 0; k < 6; ++k) {
      const int u = k * 32 + lane, rq = u / 6, c8 = u - rq * 6, i = i00 + rq;
      const bool ok = warpLive && (i < n);
      cp16u(gBase + (uint32_t)((rq * 48 + c8 * 8) * 2), ok ? (baseW + (size_t)i * W4 + 3 * Wd + c8 * 8) : baseW, ok);
    }
    cpCommit();
  };

  if constexpr (KV2B1) {
    if (ft > 0) issueKVFast(0); else issueKVLast(0, 0);
    cpCommit();
  } else {
    if (ft > 0) { issueKVFast(0); issueBFast(0); } else { issueKVLast(0, 0); issueBLast(0, 0); }
    cpCommit();
  }

  constexpr uint32_t Q_OFF = STAGE, QB_OFF = 8192u;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int qr = warp * 32 + brL + k * 8, i = i00 + brL + k * 8;
    *reinterpret_cast<uint4*>(smem + Q_OFF + (size_t)offA32(qr, bcL) * 2) =
        (warpLive && i < n) ? *reinterpret_cast<const uint4*>(baseW + (size_t)i * W4 + bcL * 8) : make_uint4(0, 0, 0, 0);
  }
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int rq = (lane >> 1) + k * 16, c = lane & 1, qr = warp * 32 + rq, i = i00 + rq;
    *reinterpret_cast<uint4*>(smem + Q_OFF + QB_OFF + (size_t)offB16(qr, c) * 2) =
        (warpLive && i < n) ? *reinterpret_cast<const uint4*>(baseW + (size_t)i * W4 + 32 + c * 8) : make_uint4(0, 0, 0, 0);
  }
  __syncwarp();

  uint32_t qa[2][3][4];
  const float qsc = scale * LOG2E;
  const int qRowL = (lane & 7) + ((lane >> 3) & 1) * 8, qColL = lane >> 4;
  {
    float2 qb[3][2];
    if (qBias) {
#pragma unroll
      for (int ks = 0; ks < 3; ++ks) {
        const int e = h * D + ks * 16 + tig * 2;
        qb[ks][0] = make_float2(qBias[e], qBias[e + 1]);
        qb[ks][1] = make_float2(qBias[e + 8], qBias[e + 9]);
      }
    }
    const __half2 hsc = __float2half2_rn(qsc);
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      const int qr = warp * 32 + mt * 16 + qRowL;
      ldsm4u(qa[mt][0], sb + Q_OFF + (uint32_t)(offA32(qr, qColL) * 2));
      ldsm4u(qa[mt][1], sb + Q_OFF + (uint32_t)(offA32(qr, 2 + qColL) * 2));
      ldsm4u(qa[mt][2], sb + Q_OFF + QB_OFF + (uint32_t)(offB16(qr, qColL) * 2));
      if (qBias) {
#pragma unroll
        for (int ks = 0; ks < 3; ++ks)
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            float2 f0 = __half22float2(asH2(qa[mt][ks][r])), f1 = __half22float2(asH2(qa[mt][ks][r + 2]));
            qa[mt][ks][r]     = pack2((f0.x + qb[ks][0].x) * qsc, (f0.y + qb[ks][0].y) * qsc);
            qa[mt][ks][r + 2] = pack2((f1.x + qb[ks][1].x) * qsc, (f1.y + qb[ks][1].y) * qsc);
          }
      } else {
#pragma unroll
        for (int ks = 0; ks < 3; ++ks)
#pragma unroll
          for (int e = 0; e < 4; ++e) qa[mt][ks][e] = asU32(__hmul2(asH2(qa[mt][ks][e]), hsc));
      }
    }
  }
  if constexpr (KV2B1) {
    __syncthreads();
    if (ft > 0) issueBFast(0); else issueBLast(0, 0);
    cpCommit();
  }

  uint32_t o[2][6][2] = {};
  float lsum0[2] = {}, lsum2[2] = {};
  __half2 mxh[2] = { asH2(0xFBFFFBFFu), asH2(0xFBFFFBFFu) };
  uint32_t hm0[2] = { 0xFBFFFBFFu, 0xFBFFFBFFu }, hm1[2] = { 0xFBFFFBFFu, 0xFBFFFBFFu };
  const __half2 hNegTau = __float2half2_rn(-skipTau);

  auto loadBias32 = [&](uint32_t bBase, uint32_t (&sh)[2][4][2]) {
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      const int qr = warp * 32 + mt * 16 + qRowL;
      uint32_t r0[4], r1[4];
      ldsm4u(r0, bBase + (uint32_t)(offA32(qr, qColL) * 2));
      ldsm4u(r1, bBase + (uint32_t)(offA32(qr, 2 + qColL) * 2));
      sh[mt][0][0] = r0[0]; sh[mt][0][1] = r0[1]; sh[mt][1][0] = r0[2]; sh[mt][1][1] = r0[3];
      sh[mt][2][0] = r1[0]; sh[mt][2][1] = r1[1]; sh[mt][3][0] = r1[2]; sh[mt][3][1] = r1[3];
    }
  };

  const int fullLoopEnd = (ft > 0) ? (ft - 1) : 0;
  for (int tile = 0; tile < fullLoopEnd; ++tile) {
    const int st = tile & 1;
    cpWait<0>(); __syncthreads();
    uint32_t sh[2][4][2];
    const uint32_t stBase = sb + (st ? STAGE : 0u);
    if constexpr (KV2B1) { if (warpLive) loadBias32(sb + OFF_B_FIXED, sh); __syncthreads(); }
    issueKVFast(st ^ 1); issueBFast(st ^ 1);
    cpCommit();
    if (!warpLive) continue;
    if constexpr (!KV2B1) loadBias32(stBase + STAGE_KV, sh);
    computeCore32A16<2, false, DO_SKIP>(sh, qa, stBase + kvSlotOff, o, lsum0, lsum2, mxh, hm0, hm1, tile == 0, hNegTau);
  }
  if (tiles > ft && ft > 0) {
    const int tile = ft - 1, st = tile & 1;
    cpWait<0>(); __syncthreads();
    uint32_t sh[2][4][2];
    const uint32_t stBase = sb + (st ? STAGE : 0u);
    if constexpr (KV2B1) { if (warpLive) loadBias32(sb + OFF_B_FIXED, sh); __syncthreads(); }
    issueKVLast(st ^ 1, ft * BK); issueBLast(st ^ 1, ft * BK);
    cpCommit();
    if (warpLive) {
      if constexpr (!KV2B1) loadBias32(stBase + STAGE_KV, sh);
      computeCore32A16<2, false, DO_SKIP>(sh, qa, stBase + kvSlotOff, o, lsum0, lsum2, mxh, hm0, hm1, tile == 0, hNegTau);
    }
  }
  {
    const int last = tiles - 1, st = last & 1, j0 = ft * BK;
    cpWait<0>(); __syncthreads();
    uint32_t sh[2][4][2];
    const uint32_t stBase = sb + (st ? STAGE : 0u);
    if constexpr (KV2B1) { if (warpLive) loadBias32(sb + OFF_B_FIXED, sh); __syncthreads(); }
    issueGate(st ^ 1);
    if (warpLive) {
      if constexpr (!KV2B1) loadBias32(stBase + STAGE_KV, sh);
      if (tiles * BK > n) {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            const int jg = j0 + nt * 8 + tig * 2;
            if (jg >= n) { sh[mt][nt][0] = 0xFC00FC00u; sh[mt][nt][1] = 0xFC00FC00u; }
            else if (jg + 1 >= n) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u; }
          }
      }
      computeCore32A16<2, false, DO_SKIP>(sh, qa, stBase + kvSlotOff, o, lsum0, lsum2, mxh, hm0, hm1, last == 0, hNegTau);
    }
  }
  cpWait<0>(); __syncthreads();
  if (!warpLive) return;
  half* G = (half*)(smem + ((tiles & 1) ? STAGE : 0u)) + (size_t)warp * 32 * 48;
  uint32_t badBits = 0u;  // (a 16-bit PV sum past its range stays Inf/NaN to here -> rerun on 32-bit sums)
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    lsum0[mt] += __shfl_xor_sync(~0u, lsum0[mt], 1); lsum0[mt] += __shfl_xor_sync(~0u, lsum0[mt], 2);
    lsum2[mt] += __shfl_xor_sync(~0u, lsum2[mt], 1); lsum2[mt] += __shfl_xor_sync(~0u, lsum2[mt], 2);
    const int row0 = i00 + mt * 16 + g, row1 = row0 + 8;
    if (row0 < n) {
      if (!isfinite(lsum0[mt]) || !(lsum0[mt] > 0.f)) badBits |= 1u;
#pragma unroll
      for (int et = 0; et < 6; ++et) badBits |= __vcmpeq2(o[mt][et][0] & 0x7C007C00u, 0x7C007C00u);
    }
    if (row1 < n) {
      if (!isfinite(lsum2[mt]) || !(lsum2[mt] > 0.f)) badBits |= 1u;
#pragma unroll
      for (int et = 0; et < 6; ++et) badBits |= __vcmpeq2(o[mt][et][1] & 0x7C007C00u, 0x7C007C00u);
    }
  }
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    const float inv0 = 1.f / lsum0[mt], inv1 = 1.f / lsum2[mt];
    const int row0 = i00 + mt * 16 + g;
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 a  = __half22float2(*reinterpret_cast<const half2*>(G + (mt * 16 + g) * 48 + e));
      const float2 b2 = __half22float2(*reinterpret_cast<const half2*>(G + (mt * 16 + g + 8) * 48 + e));
      const float2 o01 = __half22float2(asH2(o[mt][et][0]));
      const float2 o23 = __half22float2(asH2(o[mt][et][1]));
      const half2 h0 = __floats2half2_rn(o01.x * inv0 * sigm(a.x),  o01.y * inv0 * sigm(a.y));
      const half2 h1 = __floats2half2_rn(o23.x * inv1 * sigm(b2.x), o23.y * inv1 * sigm(b2.y));
      *reinterpret_cast<half2*>(G + (mt * 16 + g) * 48 + e)     = h0;
      *reinterpret_cast<half2*>(G + (mt * 16 + g + 8) * 48 + e) = h1;
      // (the stored value too: a finite sum over a finite weight can round past half's range: CODEX)
      if (row0 < n)     badBits |= __vcmpeq2(*reinterpret_cast<const unsigned*>(&h0) & 0x7C007C00u, 0x7C007C00u);
      if (row0 + 8 < n) badBits |= __vcmpeq2(*reinterpret_cast<const unsigned*>(&h1) & 0x7C007C00u, 0x7C007C00u);
    }
  }
  if (__any_sync(~0u, badBits != 0u) && lane == 0 && ovf) atomicExch(ovf, 1u);
  __syncwarp();
#pragma unroll
  for (int k = 0; k < 6; ++k) {
    const int u = k * 32 + lane, rq = u / 6, c = (u % 6) * 8, i = i00 + rq;
    if (i < n) {
      *reinterpret_cast<uint4*>(out + ((size_t)rl * n + i) * Wd + h * D + c) = *reinterpret_cast<const uint4*>(G + rq * 48 + c);
    }
  }
#else
  (void)qkvg; (void)bias; (void)biasStride; (void)out; (void)n; (void)heads; (void)rows; (void)scale; (void)qBias; (void)skipTau; (void)ovf;
  __trap();
#endif
}
#else
;
#endif

struct Bk32AttrState {
  int k1 = 0, k2 = 0, p2s = 0, pkv = 0;  // 0=unchecked, 1=ready (ptxVersion in [80,89)), -1=unavailable
  unsigned* ovf = nullptr;
};
inline LF_TLS Bk32AttrState BK32_ATTR;

inline void prepareBk32() {
  if (capturingNow()) return;
  if (BK32_ATTR.k1 == 0) {
    const bool ok = probeSm80Attn((diffAttn32K<1, false>), (int)smem32(1)) &&
                    probeSm80Attn((diffAttn32K<1, true>),  (int)smem32(1));
    BK32_ATTR.k1 = ok ? 1 : -1;
  }
  if (BK32_ATTR.k2 == 0) {
    const bool ok = probeSm80Attn((diffAttn32K<2, false>), (int)smem32(2)) &&
                    probeSm80Attn((diffAttn32K<2, true>),  (int)smem32(2));
    BK32_ATTR.k2 = ok ? 1 : -1;
  }
  if (BK32_ATTR.p2s == 0) {
    const bool ok = probeSm80Attn((diffAttn32PackK<false, false>), (int)smem32Pack(false)) &&
                    probeSm80Attn((diffAttn32PackK<false, true>),  (int)smem32Pack(false));
    BK32_ATTR.p2s = ok ? 1 : -1;
  }
  if (BK32_ATTR.pkv == 0) {
    const bool ok = probeSm80Attn((diffAttn32PackK<true, false>), (int)smem32Pack(true)) &&
                    probeSm80Attn((diffAttn32PackK<true, true>),  (int)smem32Pack(true));
    BK32_ATTR.pkv = ok ? 1 : -1;
  }
  if (haccAllowed() && !BK32_ATTR.ovf &&
      (BK32_ATTR.k1 == 1 || BK32_ATTR.k2 == 1 || BK32_ATTR.p2s == 1 || BK32_ATTR.pkv == 1)) {
    BK32_ATTR.ovf = fl90::pvOvfDev();
  }
}
#endif  // LF_DIFF_ATTN80_BK32

#if LF_DIFF_BSTORE80
// ============================================================================
// LF_DIFF_BSTORE80: Static int8 perm16 pairBias compressed storage (--approx, n >= 512)
//   Cuts static pairBias HBM reads, VRAM, cp.async count, and SMEM in HALF while keeping
//   100% 16-bit/FP32 attention math (Full2S 30.0 KB -> 1 BAR/tile & 3 CTAs/SM on sm_80 & sm_86).
// ============================================================================
__host__ __device__ constexpr size_t smem48Bias8(int MT) {
  // 2 * (9216 KV + 64 * MT * 48 B8) = 30,720 B (MT=2) or 24,576 B (MT=1)
  return 2u * (9216u + (size_t)(64 * MT) * 48u);
}

// One-time static quantizer: FP16 biasHalf [heads, n, stride16] -> perm16 int8 [heads, n, stride8] + half scale [heads, n].
// 1 warp per row (4 rows per CTA). Runs once per fold (<0.5 ms across 24 blocks at N=1000).
__global__ void __launch_bounds__(128)
quantBiasHalfToI8Perm16K(const half* __restrict__ biasHalf, int stride16,
                         int8_t* __restrict__ biasI8, half* __restrict__ biasSc, int stride8,
                         int n, int heads)
#if LF_OWN(4)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  const int warp = (int)threadIdx.x >> 5, lane = (int)threadIdx.x & 31;
  const int row = (int)blockIdx.x * 4 + warp;
  if (row >= heads * n) return;
  const half* src = biasHalf + (size_t)row * stride16;
  const int n16 = stride8 >> 4;
  float mx = 0.f;
  uint32_t bad = 0u;
  for (int c16 = lane; c16 < n16; c16 += 32) {
    const int k0 = c16 * 16;
    if (k0 < n) {
      const uint4 v0 = *reinterpret_cast<const uint4*>(src + k0);
      const uint4 v1 = (k0 + 8 < n) ? *reinterpret_cast<const uint4*>(src + k0 + 8) : make_uint4(0, 0, 0, 0);
      auto chk = [&](uint32_t u, int idx) {
        const float2 f = __half22float2(*reinterpret_cast<const half2*>(&u));
        if (idx < n) {
          if (!isfinite(f.x)) bad = 1u;
          else mx = fmaxf(mx, fabsf(f.x));
        }
        if (idx + 1 < n) {
          if (!isfinite(f.y)) bad = 1u;
          else mx = fmaxf(mx, fabsf(f.y));
        }
      };
      chk(v0.x, k0 + 0); chk(v0.y, k0 + 2); chk(v0.z, k0 + 4); chk(v0.w, k0 + 6);
      chk(v1.x, k0 + 8); chk(v1.y, k0 + 10); chk(v1.z, k0 + 12); chk(v1.w, k0 + 14);
    }
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) {
    mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
    bad |= __shfl_xor_sync(~0u, bad, o);
  }
  const bool rowBad = (bad != 0u);
  const bool ok = !rowBad && (mx > 1e-6f && isfinite(mx));
  // (515.5: a half of 516, a largest value of 65504 rounded, times 127 is past a half's range - CODEX)
  const half invH = rowBad ? __ushort_as_half(0x7E00u) : (ok ? __float2half(fminf(mx * (1.f / 127.f), 515.5f)) : __float2half(0.f));
  if (lane == 0) biasSc[row] = invH;
  const float invF = __half2float(invH);
  const bool useSc = ok && (invF > 0.f) && isfinite(invF);
  const float qScExact = useSc ? (1.f / invF) : 0.f;  // match rounded half scale exactly, zero 0*Inf risk

  auto q1 = [&](float v, bool inb) -> uint32_t {
    if (!inb || !useSc) return 0u;
    int q = max(-127, min(127, __float2int_rn(v * qScExact)));
    return (uint32_t)(q & 0xff);
  };
  int8_t* dst = biasI8 + (size_t)row * stride8;
  for (int c16 = lane; c16 < n16; c16 += 32) {
    const int k0 = c16 * 16;
    uint4 out4 = make_uint4(0, 0, 0, 0);
    if (k0 < n) {
      const uint4 v0 = *reinterpret_cast<const uint4*>(src + k0);
      const uint4 v1 = (k0 + 8 < n) ? *reinterpret_cast<const uint4*>(src + k0 + 8) : make_uint4(0, 0, 0, 0);
      auto packP = [&](uint32_t uLo, uint32_t uHi, int iLo, int iHi) -> uint32_t {
        const float2 a = __half22float2(*reinterpret_cast<const half2*>(&uLo));
        const float2 b = __half22float2(*reinterpret_cast<const half2*>(&uHi));
        return q1(a.x, iLo < n) | (q1(a.y, iLo + 1 < n) << 8) |
               (q1(b.x, iHi < n) << 16) | (q1(b.y, iHi + 1 < n) << 24);
      };
      out4.x = packP(v0.x, v1.x, k0 + 0, k0 + 8);
      out4.y = packP(v0.y, v1.y, k0 + 2, k0 + 10);
      out4.z = packP(v0.z, v1.z, k0 + 4, k0 + 12);
      out4.w = packP(v0.w, v1.w, k0 + 6, k0 + 14);
    }
    *reinterpret_cast<uint4*>(dst + k0) = out4;
  }
#else
  (void)biasHalf; (void)stride16; (void)biasI8; (void)biasSc; (void)stride8; (void)n; (void)heads;
  __trap();
#endif
}
#else
;
#endif

template <int MT>
__global__ void __launch_bounds__(128, fitBlocks(MT == 1 ? 4 : 3, smem48Bias8(MT)))
diffAttn48Bias8K(const half* __restrict__ qkvg, const int8_t* __restrict__ biasI8, const half* __restrict__ biasSc,
                 int stride8, half* __restrict__ out, int n, int heads, int nq, float scale, const float* __restrict__ qBias)
#if LF_OWN(4)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  constexpr int D = 48, BK = 48, BQ = 64 * MT;
  constexpr uint32_t KV_BYTES  = 9216u;
  constexpr uint32_t BA8_BYTES = (uint32_t)(BQ * 32);  // 4096 (MT=2) / 2048 (MT=1)
  constexpr uint32_t BB8_BYTES = (uint32_t)(BQ * 16);  // 2048 (MT=2) / 1024 (MT=1)
  constexpr uint32_t B8_BYTES  = BA8_BYTES + BB8_BYTES;
  constexpr uint32_t ST        = KV_BYTES + B8_BYTES;  // 15360 (MT=2) / 12288 (MT=1)
  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t sb = sptr(smem);

  const int rl = (int)blockIdx.x;
  const int hqt = (int)blockIdx.y;
  const int h = hqt / nq, qt = hqt - h * nq, q0 = qt * BQ;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int Wd = heads * D, W4 = 4 * Wd;
  const half* base = qkvg + (size_t)rl * (size_t)n * W4 + h * D;
  const int8_t* biasHead = biasI8 + (size_t)h * (size_t)n * stride8;
  const half* scHead = biasSc + (size_t)h * (size_t)n;

  const int rA0 = tid >> 2, cA = tid & 3, rB = tid >> 1, cB = tid & 1;
  const uint32_t offKA = (uint32_t)(offA32(rA0, cA) * 2);
  const int p2_isV = tid >> 6, p2_r = 32 + ((tid & 63) >> 2);
  const uint32_t offP2 = (uint32_t)(p2_isV * 4608) + (uint32_t)(offA32(p2_r, cA) * 2);
  const int p3_isV = (tid >= 96) ? 1 : 0, p3_r = p3_isV ? ((tid - 96) >> 1) : rB;
  const uint32_t offP3 = (uint32_t)(p3_isV * 4608) + 3072u + (uint32_t)(offB16(p3_r, cB) * 2);
  const int p4_r = 16 + rB;
  const uint32_t offP4 = 4608u + 3072u + (uint32_t)(offB16(p4_r, cB) * 2);

  const half* kPtrA0 = base + (size_t)rA0  * (uint32_t)W4 + Wd + cA * 8;
  const half* kPtrP2 = base + (size_t)p2_r * (uint32_t)W4 + (1 + p2_isV) * Wd + cA * 8;
  const half* kPtrP3 = base + (size_t)p3_r * (uint32_t)W4 + (1 + p3_isV) * Wd + 32 + cB * 8;
  const half* kPtrP4 = base + (size_t)p4_r * (uint32_t)W4 + 2 * Wd + 32 + cB * 8;
  const uint32_t kvStep48 = 48u * (uint32_t)W4;

  // B8 cp.async: 3*MT/2 = 3 (MT=2) or 1.5 (MT=1) cp.async per thread (half of FP16)
  // BA8: BQ rows x 2 chunks of 16B -> 128*MT chunks (rB = tid>>1: 0..63, cB = tid&1: 0..1)
  // BB8: BQ rows x 1 chunk  of 16B -> 64*MT chunks (r8 = tid: 0..127)
  const uint32_t offBA8 = (uint32_t)offA32_8(rB, cB);
  const int8_t* b8PtrA0 = biasHead + (size_t)(q0 + rB < n ? q0 + rB : 0) * (uint32_t)stride8 + cB * 16;
  const int8_t* b8PtrB0 = biasHead + (size_t)(q0 + tid < n ? q0 + tid : 0) * (uint32_t)stride8 + 32;
  const uint32_t b8Step64 = 64u * (uint32_t)stride8;
  uint32_t bOkMask = 0u;
#pragma unroll
  for (int k = 0; k < MT; ++k) if (q0 + rB + k * 64 < n) bOkMask |= (1u << k);
  const bool bBOk = (MT == 2) ? (q0 + tid < n) : (tid < 64 && q0 + tid < n);

  auto issueKVFast = [&](int st) {
    const uint32_t s = sb + (st ? ST : 0u);
    cp16u(s + offKA, kPtrA0, true);
    cp16u(s + 4608u + offKA, kPtrA0 + (uint32_t)Wd, true);
    cp16u(s + offP2, kPtrP2, true);
    cp16u(s + offP3, kPtrP3, true);
    if (tid < 64) cp16u(s + offP4, kPtrP4, true);
    kPtrA0 += kvStep48; kPtrP2 += kvStep48; kPtrP3 += kvStep48; kPtrP4 += kvStep48;
  };
  auto issueKVLast = [&](int st, int j0) {
    const uint32_t s = sb + (st ? ST : 0u);
    const bool ok0 = j0 + rA0 < n, ok2 = j0 + p2_r < n, ok3 = j0 + p3_r < n;
    cp16u(s + offKA, ok0 ? kPtrA0 : base, ok0);
    cp16u(s + 4608u + offKA, ok0 ? (kPtrA0 + (uint32_t)Wd) : base, ok0);
    cp16u(s + offP2, ok2 ? kPtrP2 : base, ok2);
    cp16u(s + offP3, ok3 ? kPtrP3 : base, ok3);
    if (tid < 64) { const bool ok4 = j0 + p4_r < n; cp16u(s + offP4, ok4 ? kPtrP4 : base, ok4); }
  };
  auto issueB8Fast = [&](int st) {
    const uint32_t dB = sb + (st ? ST : 0u) + KV_BYTES;
    const int8_t* pA = b8PtrA0;
#pragma unroll
    for (int k = 0; k < MT; ++k) {
      const bool ok = ((bOkMask >> k) & 1u) != 0u;
      cp16u(dB + offBA8 + (uint32_t)(k * 2048), ok ? pA : biasHead, ok);
      pA += b8Step64;
    }
    if (MT == 2 || tid < 64) {
      cp16u(dB + BA8_BYTES + (uint32_t)(tid * 16), bBOk ? b8PtrB0 : biasHead, bBOk);
    }
    b8PtrA0 += BK; b8PtrB0 += BK;
  };
  auto issueB8Last = [&](int st, int j0) {
    const uint32_t dB = sb + (st ? ST : 0u) + KV_BYTES;
    const bool cAOk = j0 + cB * 16 < n, cBOk = j0 + 32 < n;
    const int8_t* pA = b8PtrA0;
#pragma unroll
    for (int k = 0; k < MT; ++k) {
      const bool ok = cAOk && (((bOkMask >> k) & 1u) != 0u);
      cp16u(dB + offBA8 + (uint32_t)(k * 2048), ok ? pA : biasHead, ok);
      pA += b8Step64;
    }
    if (MT == 2 || tid < 64) {
      const bool ok = cBOk && bBOk;
      cp16u(dB + BA8_BYTES + (uint32_t)(tid * 16), ok ? b8PtrB0 : biasHead, ok);
    }
  };
  auto issueGate = [&](int st) {
    const uint32_t gBase = sb + (st ? ST : 0u);
#pragma unroll
    for (int k = 0; k < 2 * MT; ++k) {
      const int qr = rA0 + k * 32, i = q0 + qr;
      cp16u(gBase + (uint32_t)((qr * 48 + cA * 8) * 2), i < n ? (base + (size_t)i * W4 + 3 * Wd + cA * 8) : base, i < n);
    }
#pragma unroll
    for (int k = 0; k < MT; ++k) {
      const int qr = rB + k * 64, i = q0 + qr;
      cp16u(gBase + (uint32_t)((qr * 48 + 32 + cB * 8) * 2), i < n ? (base + (size_t)i * W4 + 3 * Wd + 32 + cB * 8) : base, i < n);
    }
    cpCommit();
  };

  // Start Tile 0 prefetch (stage 0) overlapped with coalesced Q prologue in stage 1 (ST >= 12288 == Q_BYTES for MT=2)
  const int tiles = (n + BK - 1) / BK;
  if (n >= BK) { issueKVFast(0); issueB8Fast(0); } else { issueKVLast(0, 0); issueB8Last(0, 0); }
  cpCommit();

  constexpr uint32_t Q_OFF = ST;
  constexpr uint32_t QA_BYTES = (uint32_t)(BQ * 64);
#pragma unroll
  for (int k = 0; k < 2 * MT; ++k) {
    const int qr = rA0 + k * 32, i = q0 + qr;
    *reinterpret_cast<uint4*>(smem + Q_OFF + (size_t)offA32(qr, cA) * 2) =
        (i < n) ? *reinterpret_cast<const uint4*>(base + (size_t)i * W4 + cA * 8) : make_uint4(0, 0, 0, 0);
  }
#pragma unroll
  for (int k = 0; k < MT; ++k) {
    const int qr = rB + k * 64, i = q0 + qr;
    *reinterpret_cast<uint4*>(smem + Q_OFF + QA_BYTES + (size_t)offB16(qr, cB) * 2) =
        (i < n) ? *reinterpret_cast<const uint4*>(base + (size_t)i * W4 + 32 + cB * 8) : make_uint4(0, 0, 0, 0);
  }
  __syncthreads();

  uint32_t qa[MT][3][4];
  __half2 bSc0[MT], bSc1[MT];
  const float qsc = scale * LOG2E;
  const int qRowL = (lane & 7) + ((lane >> 3) & 1) * 8, qColL = lane >> 4;
  {
    float2 qb[3][2];
    if (qBias) {
#pragma unroll
      for (int ks = 0; ks < 3; ++ks) {
        const int e = h * D + ks * 16 + tig * 2;
        qb[ks][0] = make_float2(qBias[e], qBias[e + 1]);
        qb[ks][1] = make_float2(qBias[e + 8], qBias[e + 9]);
      }
    }
    const __half2 hsc = __float2half2_rn(qsc);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int qr = warp * 16 * MT + mt * 16 + qRowL;
      const int qi0 = q0 + warp * 16 * MT + mt * 16 + g, qi1 = qi0 + 8;
      bSc0[mt] = __half2half2(qi0 < n ? __ldg(scHead + qi0) : __float2half(0.f));
      bSc1[mt] = __half2half2(qi1 < n ? __ldg(scHead + qi1) : __float2half(0.f));
      ldsm4u(qa[mt][0], sb + Q_OFF + (uint32_t)(offA32(qr, qColL) * 2));
      ldsm4u(qa[mt][1], sb + Q_OFF + (uint32_t)(offA32(qr, 2 + qColL) * 2));
      ldsm4u(qa[mt][2], sb + Q_OFF + QA_BYTES + (uint32_t)(offB16(qr, qColL) * 2));
      if (qBias) {
#pragma unroll
        for (int ks = 0; ks < 3; ++ks)
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            float2 f0 = __half22float2(asH2(qa[mt][ks][r])), f1 = __half22float2(asH2(qa[mt][ks][r + 2]));
            qa[mt][ks][r]     = pack2((f0.x + qb[ks][0].x) * qsc, (f0.y + qb[ks][0].y) * qsc);
            qa[mt][ks][r + 2] = pack2((f1.x + qb[ks][1].x) * qsc, (f1.y + qb[ks][1].y) * qsc);
          }
      } else {
#pragma unroll
        for (int ks = 0; ks < 3; ++ks)
#pragma unroll
          for (int e = 0; e < 4; ++e) qa[mt][ks][e] = asU32(__hmul2(asH2(qa[mt][ks][e]), hsc));
      }
    }
  }

  const bool warpLive = q0 + warp * 16 * MT < n;
  float o[MT][6][4] = {};
  float lsum0[MT] = {}, lsum2[MT] = {};
  __half2 mxh[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) mxh[mt] = asH2(0xFBFFFBFFu);

  const __half2 h1152 = __float2half2_rn(1152.f);
  auto dec2 = [&](uint32_t r, __half2 sc, uint32_t& outLo, uint32_t& outHi) {
    const uint32_t u = r ^ 0x80808080u;
    outLo = asU32(__hmul2(__hsub2(asH2(__byte_perm(u, 0x64006400u, 0x7150u)), h1152), sc));
    outHi = asU32(__hmul2(__hsub2(asH2(__byte_perm(u, 0x64006400u, 0x7352u)), h1152), sc));
  };
  auto loadBias8 = [&](uint32_t bBase, uint32_t (&sh)[MT][6][2]) {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int qr = warp * 16 * MT + mt * 16 + qRowL;
      uint32_t rA[4], rB2[2];
      ldsm4u(rA,  bBase + (uint32_t)offA32_8(qr, qColL));
      ldsm2u(rB2, bBase + BA8_BYTES + (uint32_t)((warp * 16 * MT + mt * 16 + (lane & 15)) * 16));
      dec2(rA[0],  bSc0[mt], sh[mt][0][0], sh[mt][1][0]);
      dec2(rA[1],  bSc1[mt], sh[mt][0][1], sh[mt][1][1]);
      dec2(rA[2],  bSc0[mt], sh[mt][2][0], sh[mt][3][0]);
      dec2(rA[3],  bSc1[mt], sh[mt][2][1], sh[mt][3][1]);
      dec2(rB2[0], bSc0[mt], sh[mt][4][0], sh[mt][5][0]);
      dec2(rB2[1], bSc1[mt], sh[mt][4][1], sh[mt][5][1]);
    }
  };

  for (int tile = 0; tile < tiles - 1; ++tile) {
    const int st = tile & 1, jNext = (tile + 1) * BK;
    cpWait<0>(); __syncthreads();
    const uint32_t stBase = sb + (st ? ST : 0u);
    if (jNext + BK <= n) { issueKVFast(st ^ 1); issueB8Fast(st ^ 1); }
    else                 { issueKVLast(st ^ 1, jNext); issueB8Last(st ^ 1, jNext); }
    cpCommit();
    if (!warpLive) continue;
    uint32_t sh[MT][6][2];
    loadBias8(stBase + KV_BYTES, sh);
    computeCore<MT, 48>(sh, qa, stBase, o, lsum0, lsum2, mxh, tile == 0);
  }

  {
    const int last = tiles - 1, st = last & 1, j0 = last * BK;
    cpWait<0>(); __syncthreads();
    const uint32_t stBase = sb + (st ? ST : 0u);
    issueGate(st ^ 1);
    if (warpLive) {
      uint32_t sh[MT][6][2];
      loadBias8(stBase + KV_BYTES, sh);
      if (tiles * BK > n) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int nt = 0; nt < 6; ++nt) {
            const int jg = j0 + nt * 8 + tig * 2;
            if (jg >= n) { sh[mt][nt][0] = 0xFC00FC00u; sh[mt][nt][1] = 0xFC00FC00u; }
            else if (jg + 1 >= n) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u; }
          }
      }
      computeCore<MT, 48>(sh, qa, stBase, o, lsum0, lsum2, mxh, last == 0);
    }
  }

  cpWait<0>(); __syncthreads();
  if (!warpLive) return;
  half* G = (half*)(smem + ((tiles & 1) ? ST : 0u)) + (size_t)warp * 16 * MT * 48;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    lsum0[mt] += __shfl_xor_sync(~0u, lsum0[mt], 1); lsum0[mt] += __shfl_xor_sync(~0u, lsum0[mt], 2);
    lsum2[mt] += __shfl_xor_sync(~0u, lsum2[mt], 1); lsum2[mt] += __shfl_xor_sync(~0u, lsum2[mt], 2);
    const float inv0 = 1.f / lsum0[mt], inv1 = 1.f / lsum2[mt];
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 a  = __half22float2(*reinterpret_cast<const half2*>(G + (mt * 16 + g) * 48 + e));
      const float2 b2 = __half22float2(*reinterpret_cast<const half2*>(G + (mt * 16 + g + 8) * 48 + e));
      *reinterpret_cast<half2*>(G + (mt * 16 + g) * 48 + e)     = __floats2half2_rn(o[mt][et][0] * inv0 * sigm(a.x),  o[mt][et][1] * inv0 * sigm(a.y));
      *reinterpret_cast<half2*>(G + (mt * 16 + g + 8) * 48 + e) = __floats2half2_rn(o[mt][et][2] * inv1 * sigm(b2.x), o[mt][et][3] * inv1 * sigm(b2.y));
    }
  }
  __syncwarp();
#pragma unroll
  for (int k = 0; k < 3 * MT; ++k) {
    const int u = k * 32 + lane, rq = u / 6, c = (u % 6) * 8, i = q0 + warp * 16 * MT + rq;
    if (i < n) {
      *reinterpret_cast<uint4*>(out + ((size_t)rl * n + i) * Wd + h * D + c) = *reinterpret_cast<const uint4*>(G + rq * 48 + c);
    }
  }
#else
  (void)qkvg; (void)biasI8; (void)biasSc; (void)stride8; (void)out; (void)n; (void)heads; (void)nq; (void)scale; (void)qBias;
  __trap();
#endif
}
#else
;
#endif

#if LF_DIFF_ATTN80_BK32
__host__ __device__ constexpr size_t smem32Bias8(int MT) {
  return 2u * (MT == 2 ? 12288u : 8192u);
}
__host__ __device__ constexpr size_t smem32PackBias8() {
  return 2u * (12288u + 4096u);
}

// Peeled BK=32 Fused int8 perm16 pairBias + Pure-16bit + --approx Tile Skip (n >= 512)
template <int MT, bool DO_SKIP>
__global__ void __launch_bounds__(128, fitBlocks(MT == 1 ? 6 : 4, smem32Bias8(MT)))
diffAttn32Bias8K(const half* __restrict__ qkvg, const int8_t* __restrict__ biasI8, const half* __restrict__ biasSc,
                 int stride8, half* __restrict__ out, int n, int heads, int nq, float scale,
                 const float* __restrict__ qBias, float skipTau, unsigned* __restrict__ ovf)
#if LF_OWN(4)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  constexpr int D = 48, BK = 32, BQ = 64 * MT;
  constexpr uint32_t KA_BYTES = 2048u, K_BYTES = 3072u, KV_BYTES = 6144u;
  constexpr uint32_t STAGE = (MT == 2) ? 12288u : 8192u;
  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t sb = sptr(smem);

  const int rl = (int)blockIdx.x, hqt = (int)blockIdx.y;
  const int h = hqt / nq, qt = hqt - h * nq, q0 = qt * BQ;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int Wd = heads * D, W4 = 4 * Wd;
  const half* base = qkvg + (size_t)rl * (size_t)n * W4 + h * D;
  const int8_t* biasHead = biasI8 + (size_t)h * (size_t)n * stride8;
  const half* scHead = biasSc + (size_t)h * (size_t)n;

  const int rA = tid >> 2, cA = tid & 3;
  const int isV = tid >> 6, rB = (tid & 63) >> 1, cB = tid & 1;
  const int r8 = tid >> 1, c8 = tid & 1;
  const uint32_t offKA = (uint32_t)(offA32(rA, cA) * 2);
  const uint32_t offKV_B = (uint32_t)(isV * K_BYTES) + KA_BYTES + (uint32_t)(offB16(rB, cB) * 2);
  const uint32_t offB8 = (uint32_t)offA32_8(r8, c8);

  const int tiles = (n + BK - 1) / BK;
  const int ft = n / BK;
  const int tile0 = (DO_SKIP && ft > 1) ? min(q0 / BK, ft - 1) : 0;
  int kt = tile0;

  const uint32_t kvStep = 32u * (uint32_t)W4;
  const uint32_t b8Step64 = 64u * (uint32_t)stride8;
  const half* kPtrA = base + (size_t)(tile0 * BK + rA) * (uint32_t)W4 + Wd + cA * 8;
  const half* kPtrB = base + (size_t)(tile0 * BK + rB) * (uint32_t)W4 + (1 + isV) * Wd + 32 + cB * 8;
  const int8_t* b8Ptr = biasHead + (size_t)(q0 + r8 < n ? q0 + r8 : 0) * (uint32_t)stride8 + tile0 * BK + c8 * 16;
  uint32_t bOkMask = 0u;
#pragma unroll
  for (int k = 0; k < MT; ++k) if (q0 + r8 + k * 64 < n) bOkMask |= (1u << k);

  auto issueFast = [&](int st) {
    const uint32_t s = sb + (st ? STAGE : 0u);
    cp16u(s + offKA, kPtrA, true);
    cp16u(s + K_BYTES + offKA, kPtrA + (uint32_t)Wd, true);
    cp16u(s + offKV_B, kPtrB, true);
    const int8_t* pB = b8Ptr;
    const uint32_t dB = s + KV_BYTES + offB8;
#pragma unroll
    for (int k = 0; k < MT; ++k) {
      const bool ok = ((bOkMask >> k) & 1u) != 0u;
      cp16u(dB + (uint32_t)(k * 2048), ok ? pB : biasHead, ok);
      pB += b8Step64;
    }
    if constexpr (DO_SKIP) {
      const bool wrap = (++kt == ft);
      if (wrap) kt = 0;
      const ptrdiff_t dkv = wrap ? (-(ptrdiff_t)(ft - 1) * (ptrdiff_t)kvStep) : (ptrdiff_t)kvStep;
      kPtrA += dkv; kPtrB += dkv;
      b8Ptr += wrap ? (-(ptrdiff_t)(ft - 1) * (ptrdiff_t)BK) : (ptrdiff_t)BK;
    } else {
      kPtrA += kvStep; kPtrB += kvStep; b8Ptr += BK;
    }
    cpCommit();
  };
  auto issueLast = [&](int st, int j0) {
    const uint32_t s = sb + (st ? STAGE : 0u);
    const bool okA = j0 + rA < n, okB = j0 + rB < n;
    const half* lKA = DO_SKIP ? (base + (size_t)(j0 + rA) * (uint32_t)W4 + Wd + cA * 8) : kPtrA;
    const half* lKB = DO_SKIP ? (base + (size_t)(j0 + rB) * (uint32_t)W4 + (1 + isV) * Wd + 32 + cB * 8) : kPtrB;
    cp16u(s + offKA, okA ? lKA : base, okA);
    cp16u(s + K_BYTES + offKA, okA ? (lKA + (uint32_t)Wd) : base, okA);
    cp16u(s + offKV_B, okB ? lKB : base, okB);
    const bool cOk = j0 + c8 * 16 < n;
    const int8_t* pB = DO_SKIP ? (biasHead + (size_t)(q0 + r8 < n ? q0 + r8 : 0) * (uint32_t)stride8 + j0 + c8 * 16) : b8Ptr;
    const uint32_t dB = s + KV_BYTES + offB8;
#pragma unroll
    for (int k = 0; k < MT; ++k) {
      const bool ok = cOk && (((bOkMask >> k) & 1u) != 0u);
      cp16u(dB + (uint32_t)(k * 2048), ok ? pB : biasHead, ok);
      pB += b8Step64;
    }
    cpCommit();
  };
  auto issueGate = [&](int st) {
    const uint32_t gBase = sb + (st ? STAGE : 0u);
#pragma unroll
    for (int k = 0; k < 2 * MT; ++k) {
      const int qr = rA + k * 32, i = q0 + qr;
      cp16u(gBase + (uint32_t)((qr * 48 + cA * 8) * 2), i < n ? (base + (size_t)i * W4 + 3 * Wd + cA * 8) : base, i < n);
    }
#pragma unroll
    for (int k = 0; k < MT; ++k) {
      const int qr = r8 + k * 64, i = q0 + qr;
      cp16u(gBase + (uint32_t)((qr * 48 + 32 + c8 * 8) * 2), i < n ? (base + (size_t)i * W4 + 3 * Wd + 32 + c8 * 8) : base, i < n);
    }
    cpCommit();
  };

  if (ft > 0) issueFast(0); else issueLast(0, 0);

  constexpr uint32_t Q_OFF = STAGE, QB_OFF = (uint32_t)(BQ * 64);
  const int brL = lane >> 2, bcL = lane & 3;
#pragma unroll
  for (int k = 0; k < 2 * MT; ++k) {
    const int qr = warp * 16 * MT + brL + k * 8, i = q0 + qr;
    *reinterpret_cast<uint4*>(smem + Q_OFF + (size_t)offA32(qr, bcL) * 2) =
        (i < n) ? *reinterpret_cast<const uint4*>(base + (size_t)i * W4 + bcL * 8) : make_uint4(0, 0, 0, 0);
  }
#pragma unroll
  for (int k = 0; k < MT; ++k) {
    const int rq = (lane >> 1) + k * 16, c = lane & 1, qr = warp * 16 * MT + rq, i = q0 + qr;
    *reinterpret_cast<uint4*>(smem + Q_OFF + QB_OFF + (size_t)offB16(qr, c) * 2) =
        (i < n) ? *reinterpret_cast<const uint4*>(base + (size_t)i * W4 + 32 + c * 8) : make_uint4(0, 0, 0, 0);
  }
  __syncwarp();

  uint32_t qa[MT][3][4];
  __half2 bSc0[MT], bSc1[MT];
  const float qsc = scale * LOG2E;
  const int qRowL = (lane & 7) + ((lane >> 3) & 1) * 8, qColL = lane >> 4;
  {
    float2 qb[3][2];
    if (qBias) {
#pragma unroll
      for (int ks = 0; ks < 3; ++ks) {
        const int e = h * D + ks * 16 + tig * 2;
        qb[ks][0] = make_float2(qBias[e], qBias[e + 1]);
        qb[ks][1] = make_float2(qBias[e + 8], qBias[e + 9]);
      }
    }
    const __half2 hsc = __float2half2_rn(qsc);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int qr = warp * 16 * MT + mt * 16 + qRowL;
      const int qi0 = q0 + warp * 16 * MT + mt * 16 + g, qi1 = qi0 + 8;
      bSc0[mt] = __half2half2(qi0 < n ? __ldg(scHead + qi0) : __float2half(0.f));
      bSc1[mt] = __half2half2(qi1 < n ? __ldg(scHead + qi1) : __float2half(0.f));
      ldsm4u(qa[mt][0], sb + Q_OFF + (uint32_t)(offA32(qr, qColL) * 2));
      ldsm4u(qa[mt][1], sb + Q_OFF + (uint32_t)(offA32(qr, 2 + qColL) * 2));
      ldsm4u(qa[mt][2], sb + Q_OFF + QB_OFF + (uint32_t)(offB16(qr, qColL) * 2));
      if (qBias) {
#pragma unroll
        for (int ks = 0; ks < 3; ++ks)
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            float2 f0 = __half22float2(asH2(qa[mt][ks][r])), f1 = __half22float2(asH2(qa[mt][ks][r + 2]));
            qa[mt][ks][r]     = pack2((f0.x + qb[ks][0].x) * qsc, (f0.y + qb[ks][0].y) * qsc);
            qa[mt][ks][r + 2] = pack2((f1.x + qb[ks][1].x) * qsc, (f1.y + qb[ks][1].y) * qsc);
          }
      } else {
#pragma unroll
        for (int ks = 0; ks < 3; ++ks)
#pragma unroll
          for (int e = 0; e < 4; ++e) qa[mt][ks][e] = asU32(__hmul2(asH2(qa[mt][ks][e]), hsc));
      }
    }
  }

  const bool warpLive = q0 + warp * 16 * MT < n;
  uint32_t o[MT][6][2] = {};
  float lsum0[MT] = {}, lsum2[MT] = {};
  __half2 mxh[MT];
  uint32_t hm0[MT], hm1[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) { mxh[mt] = asH2(0xFBFFFBFFu); hm0[mt] = hm1[mt] = 0xFBFFFBFFu; }
  const __half2 hNegTau = __float2half2_rn(-skipTau);

  const __half2 h1152 = __float2half2_rn(1152.f);
  auto dec2 = [&](uint32_t r, __half2 sc, uint32_t& outLo, uint32_t& outHi) {
    const uint32_t u = r ^ 0x80808080u;
    outLo = asU32(__hmul2(__hsub2(asH2(__byte_perm(u, 0x64006400u, 0x7150u)), h1152), sc));
    outHi = asU32(__hmul2(__hsub2(asH2(__byte_perm(u, 0x64006400u, 0x7352u)), h1152), sc));
  };
  auto loadBias8_32 = [&](uint32_t bBase, uint32_t (&sh)[MT][4][2]) {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int qr = warp * 16 * MT + mt * 16 + qRowL;
      uint32_t rA[4];
      ldsm4u(rA, bBase + (uint32_t)offA32_8(qr, qColL));
      dec2(rA[0], bSc0[mt], sh[mt][0][0], sh[mt][1][0]);
      dec2(rA[1], bSc1[mt], sh[mt][0][1], sh[mt][1][1]);
      dec2(rA[2], bSc0[mt], sh[mt][2][0], sh[mt][3][0]);
      dec2(rA[3], bSc1[mt], sh[mt][2][1], sh[mt][3][1]);
    }
  };

  const int fullLoopEnd = (ft > 0) ? (ft - 1) : 0;
  for (int tile = 0; tile < fullLoopEnd; ++tile) {
    const int st = tile & 1;
    cpWait<0>(); __syncthreads();
    issueFast(st ^ 1);
    if (!warpLive) continue;
    const uint32_t stBase = sb + (st ? STAGE : 0u);
    uint32_t sh[MT][4][2];
    loadBias8_32(stBase + KV_BYTES, sh);
    computeCore32A16<MT, false, DO_SKIP>(sh, qa, stBase, o, lsum0, lsum2, mxh, hm0, hm1, tile == 0, hNegTau);
  }
  if (tiles > ft && ft > 0) {
    const int tile = ft - 1, st = tile & 1;
    cpWait<0>(); __syncthreads();
    issueLast(st ^ 1, ft * BK);
    if (warpLive) {
      const uint32_t stBase = sb + (st ? STAGE : 0u);
      uint32_t sh[MT][4][2];
      loadBias8_32(stBase + KV_BYTES, sh);
      computeCore32A16<MT, false, DO_SKIP>(sh, qa, stBase, o, lsum0, lsum2, mxh, hm0, hm1, tile == 0, hNegTau);
    }
  }
  {
    const int last = tiles - 1, st = last & 1, j0 = ft * BK;
    cpWait<0>(); __syncthreads();
    issueGate(st ^ 1);
    if (warpLive) {
      const uint32_t stBase = sb + (st ? STAGE : 0u);
      uint32_t sh[MT][4][2];
      loadBias8_32(stBase + KV_BYTES, sh);
      if (tiles * BK > n) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            const int jg = j0 + nt * 8 + tig * 2;
            if (jg >= n) { sh[mt][nt][0] = 0xFC00FC00u; sh[mt][nt][1] = 0xFC00FC00u; }
            else if (jg + 1 >= n) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u; }
          }
      }
      computeCore32A16<MT, false, DO_SKIP>(sh, qa, stBase, o, lsum0, lsum2, mxh, hm0, hm1, last == 0, hNegTau);
    }
  }

  cpWait<0>(); __syncthreads();
  if (!warpLive) return;
  half* G = (half*)(smem + ((tiles & 1) ? STAGE : 0u)) + (size_t)warp * 16 * MT * 48;
  uint32_t badBits = 0u;  // (a 16-bit PV sum past its range stays Inf/NaN to here -> rerun on 32-bit sums)
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    lsum0[mt] += __shfl_xor_sync(~0u, lsum0[mt], 1); lsum0[mt] += __shfl_xor_sync(~0u, lsum0[mt], 2);
    lsum2[mt] += __shfl_xor_sync(~0u, lsum2[mt], 1); lsum2[mt] += __shfl_xor_sync(~0u, lsum2[mt], 2);
    const int row0 = q0 + warp * 16 * MT + mt * 16 + g, row1 = row0 + 8;
    if (row0 < n) {
      if (!isfinite(lsum0[mt]) || !(lsum0[mt] > 0.f)) badBits |= 1u;
#pragma unroll
      for (int et = 0; et < 6; ++et) badBits |= __vcmpeq2(o[mt][et][0] & 0x7C007C00u, 0x7C007C00u);
    }
    if (row1 < n) {
      if (!isfinite(lsum2[mt]) || !(lsum2[mt] > 0.f)) badBits |= 1u;
#pragma unroll
      for (int et = 0; et < 6; ++et) badBits |= __vcmpeq2(o[mt][et][1] & 0x7C007C00u, 0x7C007C00u);
    }
  }
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const float inv0 = 1.f / lsum0[mt], inv1 = 1.f / lsum2[mt];
    const int row0 = q0 + warp * 16 * MT + mt * 16 + g;
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 a  = __half22float2(*reinterpret_cast<const half2*>(G + (mt * 16 + g) * 48 + e));
      const float2 b2 = __half22float2(*reinterpret_cast<const half2*>(G + (mt * 16 + g + 8) * 48 + e));
      const float2 o01 = __half22float2(asH2(o[mt][et][0]));
      const float2 o23 = __half22float2(asH2(o[mt][et][1]));
      const half2 h0 = __floats2half2_rn(o01.x * inv0 * sigm(a.x),  o01.y * inv0 * sigm(a.y));
      const half2 h1 = __floats2half2_rn(o23.x * inv1 * sigm(b2.x), o23.y * inv1 * sigm(b2.y));
      *reinterpret_cast<half2*>(G + (mt * 16 + g) * 48 + e)     = h0;
      *reinterpret_cast<half2*>(G + (mt * 16 + g + 8) * 48 + e) = h1;
      // (the stored value too: a finite sum over a finite weight can round past half's range: CODEX)
      if (row0 < n)     badBits |= __vcmpeq2(*reinterpret_cast<const unsigned*>(&h0) & 0x7C007C00u, 0x7C007C00u);
      if (row0 + 8 < n) badBits |= __vcmpeq2(*reinterpret_cast<const unsigned*>(&h1) & 0x7C007C00u, 0x7C007C00u);
    }
  }
  if (__any_sync(~0u, badBits != 0u) && lane == 0 && ovf) atomicExch(ovf, 1u);
  __syncwarp();
#pragma unroll
  for (int k = 0; k < 3 * MT; ++k) {
    const int u = k * 32 + lane, rq = u / 6, c = (u % 6) * 8, i = q0 + warp * 16 * MT + rq;
    if (i < n) {
      *reinterpret_cast<uint4*>(out + ((size_t)rl * n + i) * Wd + h * D + c) = *reinterpret_cast<const uint4*>(G + rq * 48 + c);
    }
  }
#else
  (void)qkvg; (void)biasI8; (void)biasSc; (void)stride8; (void)out; (void)n; (void)heads; (void)nq; (void)scale; (void)qBias; (void)skipTau; (void)ovf;
  __trap();
#endif
}
#else
;
#endif

// Peeled BK=32 Wave-Packed Fused int8 perm16 pairBias (32.0 KB Full2S -> 4c/16w sm_80, 1 BAR/tile)
template <bool DO_SKIP>
__global__ void __launch_bounds__(128, fitBlocks(4, smem32PackBias8()))
diffAttn32PackBias8K(const half* __restrict__ qkvg, const int8_t* __restrict__ biasI8, const half* __restrict__ biasSc,
                     int stride8, half* __restrict__ out, int n, int heads, int rows, float scale,
                     const float* __restrict__ qBias, float skipTau, unsigned* __restrict__ ovf)
#if LF_OWN(4)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  constexpr int D = 48, BK = 32, BQ_W = 32;
  constexpr uint32_t KA_BYTES = 2048u, K_BYTES = 3072u, KV_BYTES = 6144u;
  constexpr uint32_t STAGE_KV = 2u * KV_BYTES;
  constexpr uint32_t B8_BYTES = 4096u;
  constexpr uint32_t STAGE    = STAGE_KV + B8_BYTES;
  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t sb = sptr(smem);

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int T = (n + BQ_W - 1) / BQ_W;
  const int units = rows * heads;
  const int first = (int)blockIdx.x * 4;
  const int u0 = first / T;
  const int mine = first + warp;
  const int unit = mine / T;
  const int i00 = (mine - unit * T) * BQ_W;
  const bool warpLive = (unit < units);
  const bool two = (u0 + 1 < units) && (first + 4 > (u0 + 1) * T);

  const int Wd = heads * D, W4 = 4 * Wd;
  auto baseOf = [&](int u) -> const half* {
    const int hh = u / rows, rrl = u - hh * rows;
    return qkvg + (size_t)rrl * (size_t)n * W4 + hh * D;
  };
  const int safeUnit = warpLive ? unit : u0;
  const int h = safeUnit / rows;
  const int rl = safeUnit - h * rows;
  const half* baseW = baseOf(safeUnit);
  const int8_t* biasHead = biasI8 + (size_t)h * (size_t)n * stride8;
  const half* scHead = biasSc + (size_t)h * (size_t)n;
  const uint32_t kvSlotOff = (uint32_t)(safeUnit - u0) * KV_BYTES;

  const int tiles = (n + BK - 1) / BK;
  const int ft = n / BK;
  const int tile0 = (DO_SKIP && ft > 1) ? min(first - u0 * T, ft - 1) : 0;
  int kt = tile0;

  const int rA = tid >> 2, cA = tid & 3;
  const int isV = tid >> 6, rB = (tid & 63) >> 1, cB = tid & 1;
  const uint32_t offKA = (uint32_t)(offA32(rA, cA) * 2);
  const uint32_t offKV_B = (uint32_t)(isV * K_BYTES) + KA_BYTES + (uint32_t)(offB16(rB, cB) * 2);
  const half* b0 = baseOf(u0);
  const ptrdiff_t u1Off = two ? (baseOf(u0 + 1) - b0) : 0;
  const half* kPtrA = b0 + (size_t)(tile0 * BK + rA) * (uint32_t)W4 + Wd + cA * 8;
  const half* kPtrB = b0 + (size_t)(tile0 * BK + rB) * (uint32_t)W4 + (1 + isV) * Wd + 32 + cB * 8;
  const uint32_t kvStep = 32u * (uint32_t)W4;
  const ptrdiff_t kvWrap = -(ptrdiff_t)(ft - 1) * (ptrdiff_t)kvStep;
  const ptrdiff_t bWrap  = -(ptrdiff_t)(ft - 1) * (ptrdiff_t)BK;

  const int r8L = lane >> 1, c8L = lane & 1;
  const uint32_t offB8W0 = (uint32_t)offA32_8(warp * 32 + r8L, c8L);
  const int8_t* b8WPtr = biasHead + (size_t)(warpLive && i00 + r8L < n ? i00 + r8L : 0) * (uint32_t)stride8 + tile0 * BK + c8L * 16;
  const uint32_t b8WStep16 = 16u * (uint32_t)stride8;
  uint32_t bOkMask = 0u;
#pragma unroll
  for (int k = 0; k < 2; ++k) if (warpLive && (i00 + r8L + k * 16 < n)) bOkMask |= (1u << k);

  auto issueFast = [&](int st) {
    const uint32_t s0 = sb + (st ? STAGE : 0u);
    cp16u(s0 + offKA, kPtrA, true);
    cp16u(s0 + K_BYTES + offKA, kPtrA + (uint32_t)Wd, true);
    cp16u(s0 + offKV_B, kPtrB, true);
    if (two) {
      const uint32_t s1 = s0 + KV_BYTES;
      cp16u(s1 + offKA, kPtrA + u1Off, true);
      cp16u(s1 + K_BYTES + offKA, kPtrA + u1Off + (uint32_t)Wd, true);
      cp16u(s1 + offKV_B, kPtrB + u1Off, true);
    }
    const uint32_t dB = s0 + STAGE_KV + offB8W0;
    const int8_t* pB = b8WPtr;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const bool ok = ((bOkMask >> k) & 1u) != 0u;
      cp16u(dB + (uint32_t)(k * 512), ok ? pB : biasHead, ok);
      pB += b8WStep16;
    }
    if constexpr (DO_SKIP) {
      const bool wrap = (++kt == ft);
      if (wrap) kt = 0;
      const ptrdiff_t dkv = wrap ? kvWrap : (ptrdiff_t)kvStep;
      kPtrA += dkv; kPtrB += dkv;
      b8WPtr += wrap ? bWrap : (ptrdiff_t)BK;
    } else {
      kPtrA += kvStep; kPtrB += kvStep; b8WPtr += BK;
    }
    cpCommit();
  };
  auto issueLast = [&](int st, int j0) {
    const uint32_t s0 = sb + (st ? STAGE : 0u);
    const bool okA = j0 + rA < n, okB = j0 + rB < n;
    const half* lKA = b0 + (size_t)(j0 + rA) * (uint32_t)W4 + Wd + cA * 8;
    const half* lKB = b0 + (size_t)(j0 + rB) * (uint32_t)W4 + (1 + isV) * Wd + 32 + cB * 8;
    cp16u(s0 + offKA, okA ? lKA : b0, okA);
    cp16u(s0 + K_BYTES + offKA, okA ? (lKA + (uint32_t)Wd) : b0, okA);
    cp16u(s0 + offKV_B, okB ? lKB : b0, okB);
    if (two) {
      const uint32_t s1 = s0 + KV_BYTES;
      const half* b1 = b0 + u1Off;
      cp16u(s1 + offKA, okA ? (lKA + u1Off) : b1, okA);
      cp16u(s1 + K_BYTES + offKA, okA ? (lKA + u1Off + (uint32_t)Wd) : b1, okA);
      cp16u(s1 + offKV_B, okB ? (lKB + u1Off) : b1, okB);
    }
    const uint32_t dB = s0 + STAGE_KV + offB8W0;
    const bool cOk = j0 + c8L * 16 < n;
    const int8_t* pB = biasHead + (size_t)(warpLive && i00 + r8L < n ? i00 + r8L : 0) * (uint32_t)stride8 + j0 + c8L * 16;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const bool ok = cOk && (((bOkMask >> k) & 1u) != 0u);
      cp16u(dB + (uint32_t)(k * 512), ok ? pB : biasHead, ok);
      pB += b8WStep16;
    }
    cpCommit();
  };
  auto issueGate = [&](int st) {
    const uint32_t gBase = (sb + (st ? STAGE : 0u)) + (uint32_t)(warp * 32 * 48 * 2);
#pragma unroll
    for (int k = 0; k < 6; ++k) {
      const int u = k * 32 + lane, rq = u / 6, c8 = u - rq * 6, i = i00 + rq;
      const bool ok = warpLive && (i < n);
      cp16u(gBase + (uint32_t)((rq * 48 + c8 * 8) * 2), ok ? (baseW + (size_t)i * W4 + 3 * Wd + c8 * 8) : baseW, ok);
    }
    cpCommit();
  };

  if (ft > 0) issueFast(0); else issueLast(0, 0);

  constexpr uint32_t Q_OFF = STAGE, QB_OFF = 8192u;
  const int brL = lane >> 2, bcL = lane & 3;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int qr = warp * 32 + brL + k * 8, i = i00 + brL + k * 8;
    *reinterpret_cast<uint4*>(smem + Q_OFF + (size_t)offA32(qr, bcL) * 2) =
        (warpLive && i < n) ? *reinterpret_cast<const uint4*>(baseW + (size_t)i * W4 + bcL * 8) : make_uint4(0, 0, 0, 0);
  }
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int rq = (lane >> 1) + k * 16, c = lane & 1, qr = warp * 32 + rq, i = i00 + rq;
    *reinterpret_cast<uint4*>(smem + Q_OFF + QB_OFF + (size_t)offB16(qr, c) * 2) =
        (warpLive && i < n) ? *reinterpret_cast<const uint4*>(baseW + (size_t)i * W4 + 32 + c * 8) : make_uint4(0, 0, 0, 0);
  }
  __syncwarp();

  uint32_t qa[2][3][4];
  __half2 bSc0[2], bSc1[2];
  const float qsc = scale * LOG2E;
  const int qRowL = (lane & 7) + ((lane >> 3) & 1) * 8, qColL = lane >> 4;
  {
    float2 qb[3][2];
    if (qBias) {
#pragma unroll
      for (int ks = 0; ks < 3; ++ks) {
        const int e = h * D + ks * 16 + tig * 2;
        qb[ks][0] = make_float2(qBias[e], qBias[e + 1]);
        qb[ks][1] = make_float2(qBias[e + 8], qBias[e + 9]);
      }
    }
    const __half2 hsc = __float2half2_rn(qsc);
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      const int qr = warp * 32 + mt * 16 + qRowL;
      const int qi0 = i00 + mt * 16 + g, qi1 = qi0 + 8;
      bSc0[mt] = __half2half2((warpLive && qi0 < n) ? __ldg(scHead + qi0) : __float2half(0.f));
      bSc1[mt] = __half2half2((warpLive && qi1 < n) ? __ldg(scHead + qi1) : __float2half(0.f));
      ldsm4u(qa[mt][0], sb + Q_OFF + (uint32_t)(offA32(qr, qColL) * 2));
      ldsm4u(qa[mt][1], sb + Q_OFF + (uint32_t)(offA32(qr, 2 + qColL) * 2));
      ldsm4u(qa[mt][2], sb + Q_OFF + QB_OFF + (uint32_t)(offB16(qr, qColL) * 2));
      if (qBias) {
#pragma unroll
        for (int ks = 0; ks < 3; ++ks)
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            float2 f0 = __half22float2(asH2(qa[mt][ks][r])), f1 = __half22float2(asH2(qa[mt][ks][r + 2]));
            qa[mt][ks][r]     = pack2((f0.x + qb[ks][0].x) * qsc, (f0.y + qb[ks][0].y) * qsc);
            qa[mt][ks][r + 2] = pack2((f1.x + qb[ks][1].x) * qsc, (f1.y + qb[ks][1].y) * qsc);
          }
      } else {
#pragma unroll
        for (int ks = 0; ks < 3; ++ks)
#pragma unroll
          for (int e = 0; e < 4; ++e) qa[mt][ks][e] = asU32(__hmul2(asH2(qa[mt][ks][e]), hsc));
      }
    }
  }

  uint32_t o[2][6][2] = {};
  float lsum0[2] = {}, lsum2[2] = {};
  __half2 mxh[2] = { asH2(0xFBFFFBFFu), asH2(0xFBFFFBFFu) };
  uint32_t hm0[2] = { 0xFBFFFBFFu, 0xFBFFFBFFu }, hm1[2] = { 0xFBFFFBFFu, 0xFBFFFBFFu };
  const __half2 hNegTau = __float2half2_rn(-skipTau);

  const __half2 h1152 = __float2half2_rn(1152.f);
  auto dec2 = [&](uint32_t r, __half2 sc, uint32_t& outLo, uint32_t& outHi) {
    const uint32_t u = r ^ 0x80808080u;
    outLo = asU32(__hmul2(__hsub2(asH2(__byte_perm(u, 0x64006400u, 0x7150u)), h1152), sc));
    outHi = asU32(__hmul2(__hsub2(asH2(__byte_perm(u, 0x64006400u, 0x7352u)), h1152), sc));
  };
  auto loadBias8_32 = [&](uint32_t bBase, uint32_t (&sh)[2][4][2]) {
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      const int qr = warp * 32 + mt * 16 + qRowL;
      uint32_t rA[4];
      ldsm4u(rA, bBase + (uint32_t)offA32_8(qr, qColL));
      dec2(rA[0], bSc0[mt], sh[mt][0][0], sh[mt][1][0]);
      dec2(rA[1], bSc1[mt], sh[mt][0][1], sh[mt][1][1]);
      dec2(rA[2], bSc0[mt], sh[mt][2][0], sh[mt][3][0]);
      dec2(rA[3], bSc1[mt], sh[mt][2][1], sh[mt][3][1]);
    }
  };

  const int fullLoopEnd = (ft > 0) ? (ft - 1) : 0;
  for (int tile = 0; tile < fullLoopEnd; ++tile) {
    const int st = tile & 1;
    cpWait<0>(); __syncthreads();
    issueFast(st ^ 1);
    if (!warpLive) continue;
    const uint32_t stBase = sb + (st ? STAGE : 0u);
    uint32_t sh[2][4][2];
    loadBias8_32(stBase + STAGE_KV, sh);
    computeCore32A16<2, false, DO_SKIP>(sh, qa, stBase + kvSlotOff, o, lsum0, lsum2, mxh, hm0, hm1, tile == 0, hNegTau);
  }
  if (tiles > ft && ft > 0) {
    const int tile = ft - 1, st = tile & 1;
    cpWait<0>(); __syncthreads();
    issueLast(st ^ 1, ft * BK);
    if (warpLive) {
      const uint32_t stBase = sb + (st ? STAGE : 0u);
      uint32_t sh[2][4][2];
      loadBias8_32(stBase + STAGE_KV, sh);
      computeCore32A16<2, false, DO_SKIP>(sh, qa, stBase + kvSlotOff, o, lsum0, lsum2, mxh, hm0, hm1, tile == 0, hNegTau);
    }
  }
  {
    const int last = tiles - 1, st = last & 1, j0 = ft * BK;
    cpWait<0>(); __syncthreads();
    issueGate(st ^ 1);
    if (warpLive) {
      const uint32_t stBase = sb + (st ? STAGE : 0u);
      uint32_t sh[2][4][2];
      loadBias8_32(stBase + STAGE_KV, sh);
      if (tiles * BK > n) {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            const int jg = j0 + nt * 8 + tig * 2;
            if (jg >= n) { sh[mt][nt][0] = 0xFC00FC00u; sh[mt][nt][1] = 0xFC00FC00u; }
            else if (jg + 1 >= n) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u; }
          }
      }
      computeCore32A16<2, false, DO_SKIP>(sh, qa, stBase + kvSlotOff, o, lsum0, lsum2, mxh, hm0, hm1, last == 0, hNegTau);
    }
  }
  cpWait<0>(); __syncthreads();
  if (!warpLive) return;
  half* G = (half*)(smem + ((tiles & 1) ? STAGE : 0u)) + (size_t)warp * 32 * 48;
  uint32_t badBits = 0u;  // (a 16-bit PV sum past its range stays Inf/NaN to here -> rerun on 32-bit sums)
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    lsum0[mt] += __shfl_xor_sync(~0u, lsum0[mt], 1); lsum0[mt] += __shfl_xor_sync(~0u, lsum0[mt], 2);
    lsum2[mt] += __shfl_xor_sync(~0u, lsum2[mt], 1); lsum2[mt] += __shfl_xor_sync(~0u, lsum2[mt], 2);
    const int row0 = i00 + mt * 16 + g, row1 = row0 + 8;
    if (row0 < n) {
      if (!isfinite(lsum0[mt]) || !(lsum0[mt] > 0.f)) badBits |= 1u;
#pragma unroll
      for (int et = 0; et < 6; ++et) badBits |= __vcmpeq2(o[mt][et][0] & 0x7C007C00u, 0x7C007C00u);
    }
    if (row1 < n) {
      if (!isfinite(lsum2[mt]) || !(lsum2[mt] > 0.f)) badBits |= 1u;
#pragma unroll
      for (int et = 0; et < 6; ++et) badBits |= __vcmpeq2(o[mt][et][1] & 0x7C007C00u, 0x7C007C00u);
    }
  }
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    const float inv0 = 1.f / lsum0[mt], inv1 = 1.f / lsum2[mt];
    const int row0 = i00 + mt * 16 + g;
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 a  = __half22float2(*reinterpret_cast<const half2*>(G + (mt * 16 + g) * 48 + e));
      const float2 b2 = __half22float2(*reinterpret_cast<const half2*>(G + (mt * 16 + g + 8) * 48 + e));
      const float2 o01 = __half22float2(asH2(o[mt][et][0]));
      const float2 o23 = __half22float2(asH2(o[mt][et][1]));
      const half2 h0 = __floats2half2_rn(o01.x * inv0 * sigm(a.x),  o01.y * inv0 * sigm(a.y));
      const half2 h1 = __floats2half2_rn(o23.x * inv1 * sigm(b2.x), o23.y * inv1 * sigm(b2.y));
      *reinterpret_cast<half2*>(G + (mt * 16 + g) * 48 + e)     = h0;
      *reinterpret_cast<half2*>(G + (mt * 16 + g + 8) * 48 + e) = h1;
      // (the stored value too: a finite sum over a finite weight can round past half's range: CODEX)
      if (row0 < n)     badBits |= __vcmpeq2(*reinterpret_cast<const unsigned*>(&h0) & 0x7C007C00u, 0x7C007C00u);
      if (row0 + 8 < n) badBits |= __vcmpeq2(*reinterpret_cast<const unsigned*>(&h1) & 0x7C007C00u, 0x7C007C00u);
    }
  }
  if (__any_sync(~0u, badBits != 0u) && lane == 0 && ovf) atomicExch(ovf, 1u);
  __syncwarp();
#pragma unroll
  for (int k = 0; k < 6; ++k) {
    const int u = k * 32 + lane, rq = u / 6, c = (u % 6) * 8, i = i00 + rq;
    if (i < n) {
      *reinterpret_cast<uint4*>(out + ((size_t)rl * n + i) * Wd + h * D + c) = *reinterpret_cast<const uint4*>(G + rq * 48 + c);
    }
  }
#else
  (void)qkvg; (void)biasI8; (void)biasSc; (void)stride8; (void)out; (void)n; (void)heads; (void)rows; (void)scale; (void)qBias; (void)skipTau; (void)ovf;
  __trap();
#endif
}
#else
;
#endif

inline int& bias8Bk32Ready() {
  static LF_TLS int st = 0;  // 0=unchecked, 1=ready, -1=unavailable
  return st;
}
#endif  // LF_DIFF_ATTN80_BK32

__host__ __device__ constexpr size_t bias8Align(size_t v) { return (v + 255u) & ~size_t(255u); }
inline int bias8Stride(int n) { return ((n + 15) / 16) * 16; }
inline size_t bias8DataBytes(int heads, int n) {
  return bias8Align((size_t)heads * (size_t)n * (size_t)bias8Stride(n));
}
inline size_t bias8ScaleBytes(int heads, int n) {
  return bias8Align((size_t)heads * (size_t)n * sizeof(half));
}
inline size_t bias8BlockBytes(int heads, int n) {
  return bias8DataBytes(heads, n) + bias8ScaleBytes(heads, n);
}

inline bool bias8Eligible(int n, int heads, int D, int stride16) {
  const int cc = ccOf();
  return bf16Kernels() && cc >= 80 && cc < 89 && lfmath::allowApprox() &&
         D == 48 && n >= LF_DIFF_BSTORE80_MIN_N && heads > 0 &&
         stride16 >= n && (stride16 & 7) == 0 &&
         (size_t)((n + 63) / 64) * (size_t)heads <= 65535u &&
         fitsSmem((int)smem48Bias8(2));
}

inline bool& bias8AttrReady() {
  static LF_TLS bool ready = false;
  return ready;
}

inline void initBias8Attr() {
  if (!bias8AttrReady() && !capturingNow()) {
    smemAttr((diffAttn48Bias8K<1>), (int)smem48Bias8(1));
    smemAttr((diffAttn48Bias8K<2>), (int)smem48Bias8(2));
#if LF_DIFF_ATTN80_BK32
    const bool ok32 = probeSm80Attn((diffAttn32Bias8K<1, false>), (int)smem32Bias8(1)) &&
                      probeSm80Attn((diffAttn32Bias8K<1, true>),  (int)smem32Bias8(1)) &&
                      probeSm80Attn((diffAttn32Bias8K<2, false>), (int)smem32Bias8(2)) &&
                      probeSm80Attn((diffAttn32Bias8K<2, true>),  (int)smem32Bias8(2)) &&
                      probeSm80Attn((diffAttn32PackBias8K<false>), (int)smem32PackBias8()) &&
                      probeSm80Attn((diffAttn32PackBias8K<true>),  (int)smem32PackBias8());
    bias8Bk32Ready() = ok32 ? 1 : -1;
    if (ok32 && haccAllowed() && !BK32_ATTR.ovf) BK32_ATTR.ovf = fl90::pvOvfDev();
#endif
    bias8AttrReady() = true;
  }
}

inline void quantizeBias8(const half* biasHalf, int stride16, int8_t* blockBuf, int n, int heads) {
  const int stride8 = bias8Stride(n);
  half* sc = reinterpret_cast<half*>(blockBuf + bias8DataBytes(heads, n));
  const unsigned qGrid = (unsigned)(((size_t)heads * (size_t)n + 3u) / 4u);
  quantBiasHalfToI8Perm16K<<<qGrid, 128, 0, STREAM>>>(biasHalf, stride16, blockBuf, sc, stride8, n, heads);
}

// Active pre-quantized per-block bias passed from diffusionTransformer for the current block.
// Populated only when prepareTransformer latched TCACHE.biasHasI8 == true uniformly for all blocks.
inline LF_TLS const int8_t* CUR_BIAS8        = nullptr;
inline LF_TLS const half*   CUR_BIAS8_SC     = nullptr;
inline LF_TLS int           CUR_BIAS8_STRIDE = 0;
#endif

template <int MT, int LAST, bool KV2B1 = false>
inline bool launchFull(const half* qkvg, const half* bias, int stride, half* out, int n, int heads,
                       int nq, size_t rows, float scale, const float* qBias) {
  constexpr int bytes = (int)smem48(MT, KV2B1);
  if ((size_t)nq * heads > 65535u || !fitsSmem(bytes)) return false;
  static LF_TLS bool attr = false;
  if (!attr) {
    if (capturingNow()) return false;
    smemAttr((diffAttn48K<MT, KV2B1, LAST>), bytes);
    attr = true;
  }
  diffAttn48K<MT, KV2B1, LAST><<<dim3((unsigned)rows, (unsigned)(nq * heads)), 128, bytes, STREAM>>>(
      qkvg, bias, stride, out, n, heads, nq, scale, qBias);
  return true;
}

template <int MT, bool KV2B1 = false>
LF_ONCE_T bool runFull(const half* qkvg, const half* bias, int stride, half* out, int n, int heads,
                    int nq, size_t rows, float scale, const float* qBias)
#if LF_BODY_T
{
#if LF_DIFF_TAIL80
  if constexpr (!KV2B1 || LF_DIFF_TAIL80_SM89) {
    if (ccOf() == 80 || (LF_DIFF_TAIL80_SM89 && ccOf() == 89)) {
      const int live = (n - 1) % 48 + 1;
      if (live <= 16) return launchFull<MT, 16, KV2B1>(qkvg, bias, stride, out, n, heads, nq, rows, scale, qBias);
      if (live <= 32) return launchFull<MT, 32, KV2B1>(qkvg, bias, stride, out, n, heads, nq, rows, scale, qBias);
    }
  }
#endif
  return launchFull<MT, 48, KV2B1>(qkvg, bias, stride, out, n, heads, nq, rows, scale, qBias);
}
#else
;
#endif

LF_ONCE_T bool tryRun(const half* qkvg, const half* bias, int stride, half* out,
                   int n, int heads, size_t rows, float scale, const float* qBias)
#if LF_BODY_T
{
  const int cc = ccOf();
  const bool smOk = (cc >= 80 && cc < 89) || (cc == 89 && LF_DIFF_ATTN80_SM89 && n <= 640) ||
                    ((cc == 120 || cc == 121) && LF_DIFF_ATTN80_SM12 && n < 256);
  if (!bf16Kernels() || !smOk || !qkvg || !bias || !out || n <= 0 || heads <= 0 || rows == 0) return false;
  if (stride < n || (stride & 7) != 0) return false;
  if ((((uintptr_t)qkvg | (uintptr_t)bias | (uintptr_t)out) & 15) != 0) return false;
  if (rows > 65535u) return false;

  static LF_TLS size_t smSmem = [] {
    int dev = 0, v = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
    return (size_t)v;
  }();
  const size_t sms = (size_t)gemm16Sms();

  const int nq64  = (n + 63) / 64;
  const int nq128 = (n + 127) / 128;
  const size_t blks128 = (size_t)nq128 * (size_t)heads * rows;

#if LF_DIFF_ATTN80_BK32
  // Ampere (80 <= cc < 89) peeled BK=32 Pure-16bit path (gated on haccAllowed() + pvOvfDev() rerun contract)
  // + optional --approx-only tile skip & diagonal rotation + fused Bias8K.
  if (LF_FA2_A16 && cc >= 80 && cc < 89 && n <= 2400 &&
      haccAllowed() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD) {
    if (!capturingNow()) prepareBk32();
    unsigned* const ovf = BK32_ATTR.ovf;
    if (ovf) {
      const int T32 = (n + 31) / 32;
      const size_t units = (size_t)heads * rows;
      const size_t packBlks = (units * (size_t)T32 + 3u) / 4u;
      const bool wantPack =
          (n >= 65 && n <= 1024 && rows > 1 && packBlks <= 65535u &&
           ((LF_DIFF_ATTN80_BK32 == 1 && (T32 & 3) == 1) ||
            (LF_DIFF_ATTN80_BK32 == 3 && (T32 & 3) != 0)));
      const bool useMt1_32 = (n <= 128) || (blks128 < 3 * sms);
      // Both tile skipping and diagonal tile rotation are strictly gated behind lfmath::allowApprox().
      const bool doSkip = (LF_DIFF_ATTN80_SKIP != 0) && lfmath::allowApprox() && (n >= LF_DIFF_ATTN80_SKIP_MIN_N);
      const float skipTau = (float)LF_DIFF_ATTN80_SKIP_TAU_APPROX;

#if LF_DIFF_BSTORE80
      if (CUR_BIAS8 && CUR_BIAS8_SC && lfmath::allowApprox() && n >= LF_DIFF_BSTORE80_MIN_N &&
          (((uintptr_t)CUR_BIAS8 | (uintptr_t)CUR_BIAS8_SC) & 15) == 0 && CUR_BIAS8_STRIDE >= n && (CUR_BIAS8_STRIDE & 15) == 0 &&
          (bias8AttrReady() || !capturingNow())) {
        if (!bias8AttrReady()) initBias8Attr();
        if (bias8Bk32Ready() == 1) {
          if (wantPack && fitsSmem((int)smem32PackBias8())) {
            fl90::PV_HACC_USED = true;
            if (doSkip) {
              diffAttn32PackBias8K<true><<<(unsigned)packBlks, 128, (int)smem32PackBias8(), STREAM>>>(
                  qkvg, CUR_BIAS8, CUR_BIAS8_SC, CUR_BIAS8_STRIDE, out, n, heads, (int)rows, scale, qBias, skipTau, ovf);
            } else {
              diffAttn32PackBias8K<false><<<(unsigned)packBlks, 128, (int)smem32PackBias8(), STREAM>>>(
                  qkvg, CUR_BIAS8, CUR_BIAS8_SC, CUR_BIAS8_STRIDE, out, n, heads, (int)rows, scale, qBias, skipTau, ovf);
            }
            return true;
          }
          if (useMt1_32 && (size_t)nq64 * (size_t)heads <= 65535u && fitsSmem((int)smem32Bias8(1))) {
            fl90::PV_HACC_USED = true;
            if (doSkip) {
              diffAttn32Bias8K<1, true><<<dim3((unsigned)rows, (unsigned)(nq64 * heads)), 128, (int)smem32Bias8(1), STREAM>>>(
                  qkvg, CUR_BIAS8, CUR_BIAS8_SC, CUR_BIAS8_STRIDE, out, n, heads, nq64, scale, qBias, skipTau, ovf);
            } else {
              diffAttn32Bias8K<1, false><<<dim3((unsigned)rows, (unsigned)(nq64 * heads)), 128, (int)smem32Bias8(1), STREAM>>>(
                  qkvg, CUR_BIAS8, CUR_BIAS8_SC, CUR_BIAS8_STRIDE, out, n, heads, nq64, scale, qBias, skipTau, ovf);
            }
            return true;
          }
          if ((size_t)nq128 * (size_t)heads <= 65535u && fitsSmem((int)smem32Bias8(2))) {
            fl90::PV_HACC_USED = true;
            if (doSkip) {
              diffAttn32Bias8K<2, true><<<dim3((unsigned)rows, (unsigned)(nq128 * heads)), 128, (int)smem32Bias8(2), STREAM>>>(
                  qkvg, CUR_BIAS8, CUR_BIAS8_SC, CUR_BIAS8_STRIDE, out, n, heads, nq128, scale, qBias, skipTau, ovf);
            } else {
              diffAttn32Bias8K<2, false><<<dim3((unsigned)rows, (unsigned)(nq128 * heads)), 128, (int)smem32Bias8(2), STREAM>>>(
                  qkvg, CUR_BIAS8, CUR_BIAS8_SC, CUR_BIAS8_STRIDE, out, n, heads, nq128, scale, qBias, skipTau, ovf);
            }
            return true;
          }
        }
      }
#endif

      if (wantPack) {
        const bool fits4Full2S = (4u * (smem32Pack(false) + 1024u) <= smSmem);
        if (fits4Full2S && BK32_ATTR.p2s == 1) {
          constexpr int BYTES_P2S = (int)smem32Pack(false);
          fl90::PV_HACC_USED = true;
          if (doSkip) {
            diffAttn32PackK<false, true><<<(unsigned)packBlks, 128, BYTES_P2S, STREAM>>>(
                qkvg, bias, stride, out, n, heads, (int)rows, scale, qBias, skipTau, ovf);
          } else {
            diffAttn32PackK<false, false><<<(unsigned)packBlks, 128, BYTES_P2S, STREAM>>>(
                qkvg, bias, stride, out, n, heads, (int)rows, scale, qBias, skipTau, ovf);
          }
          return true;
        }
        if (!fits4Full2S && BK32_ATTR.pkv == 1) {
          constexpr int BYTES_PKV = (int)smem32Pack(true);
          fl90::PV_HACC_USED = true;
          if (doSkip) {
            diffAttn32PackK<true, true><<<(unsigned)packBlks, 128, BYTES_PKV, STREAM>>>(
                qkvg, bias, stride, out, n, heads, (int)rows, scale, qBias, skipTau, ovf);
          } else {
            diffAttn32PackK<true, false><<<(unsigned)packBlks, 128, BYTES_PKV, STREAM>>>(
                qkvg, bias, stride, out, n, heads, (int)rows, scale, qBias, skipTau, ovf);
          }
          return true;
        }
      }

      if (useMt1_32 && (size_t)nq64 * (size_t)heads <= 65535u && BK32_ATTR.k1 == 1) {
        constexpr int BYTES32_1 = (int)smem32(1);
        fl90::PV_HACC_USED = true;
        if (doSkip) {
          diffAttn32K<1, true><<<dim3((unsigned)rows, (unsigned)(nq64 * heads)), 128, BYTES32_1, STREAM>>>(
              qkvg, bias, stride, out, n, heads, nq64, scale, qBias, skipTau, ovf);
        } else {
          diffAttn32K<1, false><<<dim3((unsigned)rows, (unsigned)(nq64 * heads)), 128, BYTES32_1, STREAM>>>(
              qkvg, bias, stride, out, n, heads, nq64, scale, qBias, skipTau, ovf);
        }
        return true;
      }

      if ((size_t)nq128 * (size_t)heads <= 65535u && BK32_ATTR.k2 == 1) {
        constexpr int BYTES32_2 = (int)smem32(2);
        fl90::PV_HACC_USED = true;
        if (doSkip) {
          diffAttn32K<2, true><<<dim3((unsigned)rows, (unsigned)(nq128 * heads)), 128, BYTES32_2, STREAM>>>(
              qkvg, bias, stride, out, n, heads, nq128, scale, qBias, skipTau, ovf);
        } else {
          diffAttn32K<2, false><<<dim3((unsigned)rows, (unsigned)(nq128 * heads)), 128, BYTES32_2, STREAM>>>(
              qkvg, bias, stride, out, n, heads, nq128, scale, qBias, skipTau, ovf);
        }
        return true;
      }
    }
  }
#endif

  const bool useMt1 = (n <= 384) || (blks128 < 2 * sms);

#if LF_DIFF_BSTORE80
  if (CUR_BIAS8 && CUR_BIAS8_SC && cc >= 80 && cc < 89 && lfmath::allowApprox() && n >= LF_DIFF_BSTORE80_MIN_N &&
      (((uintptr_t)CUR_BIAS8 | (uintptr_t)CUR_BIAS8_SC) & 15) == 0 && CUR_BIAS8_STRIDE >= n && (CUR_BIAS8_STRIDE & 15) == 0) {
    const int bytesB8 = useMt1 ? (int)smem48Bias8(1) : (int)smem48Bias8(2);
    const int nqB8    = useMt1 ? nq64 : nq128;
    if ((size_t)nqB8 * (size_t)heads <= 65535u && fitsSmem(bytesB8) && (bias8AttrReady() || !capturingNow())) {
      if (!bias8AttrReady()) initBias8Attr();
      if (useMt1) {
        diffAttn48Bias8K<1><<<dim3((unsigned)rows, (unsigned)(nq64 * heads)), 128, (int)smem48Bias8(1), STREAM>>>(
            qkvg, CUR_BIAS8, CUR_BIAS8_SC, CUR_BIAS8_STRIDE, out, n, heads, nq64, scale, qBias);
      } else {
        diffAttn48Bias8K<2><<<dim3((unsigned)rows, (unsigned)(nq128 * heads)), 128, (int)smem48Bias8(2), STREAM>>>(
            qkvg, CUR_BIAS8, CUR_BIAS8_SC, CUR_BIAS8_STRIDE, out, n, heads, nq128, scale, qBias);
      }
      return true;
    }
  }
#endif

  if (useMt1) return runFull<1>(qkvg, bias, stride, out, n, heads, nq64, rows, scale, qBias);

  if ((size_t)nq128 * (size_t)heads > 65535u) return false;
  const bool fits3Full2S = (3u * (smem48(2, false) + 1024u) <= smSmem);
  if (fits3Full2S) return runFull<2>(qkvg, bias, stride, out, n, heads, nq128, rows, scale, qBias);

  // 100 KB SMEM GPUs (sm_86, sm_89): KV[2]+B[1] BK=48 (30.0 KB, 2 BAR/tile) seats 3 CTAs/SM (12 warps/SM).
  return runFull<2, true>(qkvg, bias, stride, out, n, heads, nq128, rows, scale, qBias);
}
#else
;
#endif

#if LF_CHAI_QKV_NOGATE_SM80
template <int MT, int LAST, bool KV2B1>
inline bool probeQkvOnly48() {
  constexpr int bytes = (int)smem48(MT, KV2B1);
  if (!fitsSmem(bytes)) return false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
    (void)cudaGetLastError();
    return false;
  }
  static LF_TLS int8_t state[64] = {};
  if (state[dev] != 0) return state[dev] > 0;
  if (capturingNow()) return false;     // first use primes attributes on an eager pass
  CaptureRelaxed scope;
  const int cc = ccOf();
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, diffAttn48K<MT, KV2B1, LAST, true>) != cudaSuccess ||
      a.numRegs <= 4 || a.ptxVersion < 80 || a.ptxVersion > a.binaryVersion || a.binaryVersion > cc) {
    (void)cudaGetLastError();
    state[dev] = -1;
    return false;
  }
  static std::mutex mu;
  std::lock_guard<std::mutex> hold(mu);
  if (cudaFuncGetAttributes(&a, diffAttn48K<MT, KV2B1, LAST, true>) != cudaSuccess) {
    (void)cudaGetLastError();
    state[dev] = -1;
    return false;
  }
  if (a.maxDynamicSharedSizeBytes < bytes) {
    if (cudaFuncSetAttribute(diffAttn48K<MT, KV2B1, LAST, true>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess) {
      (void)cudaGetLastError();
      state[dev] = -1;
      return false;
    }
  }
  state[dev] = 1;
  return true;
}

inline int qkvOnlyLastBucket(int n, bool kv2b1) {
#if LF_DIFF_TAIL80
  if (!kv2b1 && ccOf() == 80) {
    const int live = (n - 1) % 48 + 1;
    if (live <= 16) return 16;
    if (live <= 32) return 32;
  }
#else
  (void)n; (void)kv2b1;
#endif
  return 48;
}

inline bool qkvOnlySelect(const half* qkv, const half* bias, int stride, const half* out,
                          int n, int heads, size_t rows, const float* qBias,
                          bool& useMt1, bool& useKv2b1, int& lastBucket, int& nqOut) {
  const int cc = ccOf();
  const bool ccOk = ((LF_CHAI_QKV_NOGATE_SM80 & 1) && cc == 80) ||
                    ((LF_CHAI_QKV_NOGATE_SM80 & 2) && (cc == 86 || cc == 87));
  if (!bf16Kernels() || !ccOk || !qkv || !bias || !out || n <= 0 || heads <= 0 || rows == 0 || rows > 65535u)
    return false;
  if (stride < n || (stride & 7) != 0) return false;
  if ((((uintptr_t)qkv | (uintptr_t)bias | (uintptr_t)out) & 15u) != 0) return false;
  if (qBias && (((uintptr_t)qBias & 3u) != 0)) return false;

  int dev = 0, smSmem = 0;
  if (cudaGetDevice(&dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&smSmem, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  const size_t sms = (size_t)gemm16Sms();
  const int nq64 = (n + 63) / 64;
  const int nq128 = (n + 127) / 128;
  const size_t blks128 = (size_t)nq128 * (size_t)heads * rows;
  useMt1 = (n <= 384) || (blks128 < 2 * sms);
  nqOut = useMt1 ? nq64 : nq128;
  if ((size_t)nqOut * (size_t)heads > 65535u) return false;
  useKv2b1 = !useMt1 && (3u * (smem48(2, false) + 1024u) > (size_t)smSmem);
  lastBucket = qkvOnlyLastBucket(n, useKv2b1);
  return true;
}

inline bool canRunQkvOnly(const half* qkv, const half* bias, int stride, const half* out,
                          int n, int heads, size_t rows, const float* qBias) {
  bool useMt1 = false, useKv2b1 = false;
  int lastBucket = 48, nq = 0;
  if (!qkvOnlySelect(qkv, bias, stride, out, n, heads, rows, qBias, useMt1, useKv2b1, lastBucket, nq))
    return false;
  if (useMt1) {
    if (lastBucket == 16) return probeQkvOnly48<1, 16, false>();
    if (lastBucket == 32) return probeQkvOnly48<1, 32, false>();
    return probeQkvOnly48<1, 48, false>();
  }
  if (useKv2b1) return probeQkvOnly48<2, 48, true>();
  if (lastBucket == 16) return probeQkvOnly48<2, 16, false>();
  if (lastBucket == 32) return probeQkvOnly48<2, 32, false>();
  return probeQkvOnly48<2, 48, false>();
}

template <int MT, int LAST, bool KV2B1>
inline bool launchQkvOnly48(const half* qkv, const half* bias, int stride, half* out,
                            int n, int heads, int nq, size_t rows, float scale, const float* qBias) {
  if (!probeQkvOnly48<MT, LAST, KV2B1>()) return false;
  constexpr int bytes = (int)smem48(MT, KV2B1);
  diffAttn48K<MT, KV2B1, LAST, true><<<dim3((unsigned)rows, (unsigned)(nq * heads)), 128, bytes, STREAM>>>(
      qkv, bias, stride, out, n, heads, nq, scale, qBias);
  return true;
}

inline bool tryRunQkvOnly(const half* qkv, const half* bias, int stride, half* out,
                          int n, int heads, size_t rows, float scale, const float* qBias) {
  bool useMt1 = false, useKv2b1 = false;
  int lastBucket = 48, nq = 0;
  if (!qkvOnlySelect(qkv, bias, stride, out, n, heads, rows, qBias, useMt1, useKv2b1, lastBucket, nq))
    return false;
  if (useMt1) {
    if (lastBucket == 16) return launchQkvOnly48<1, 16, false>(qkv, bias, stride, out, n, heads, nq, rows, scale, qBias);
    if (lastBucket == 32) return launchQkvOnly48<1, 32, false>(qkv, bias, stride, out, n, heads, nq, rows, scale, qBias);
    return launchQkvOnly48<1, 48, false>(qkv, bias, stride, out, n, heads, nq, rows, scale, qBias);
  }
  if (useKv2b1) return launchQkvOnly48<2, 48, true>(qkv, bias, stride, out, n, heads, nq, rows, scale, qBias);
  if (lastBucket == 16) return launchQkvOnly48<2, 16, false>(qkv, bias, stride, out, n, heads, nq, rows, scale, qBias);
  if (lastBucket == 32) return launchQkvOnly48<2, 32, false>(qkv, bias, stride, out, n, heads, nq, rows, scale, qBias);
  return launchQkvOnly48<2, 48, false>(qkv, bias, stride, out, n, heads, nq, rows, scale, qBias);
}
#endif

}  // namespace diffattn80
#endif
