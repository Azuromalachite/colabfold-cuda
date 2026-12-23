// Dedicated TU for --approx 8-bit pair-attention bias (TRUNK_BIAS8, asymmetric Q4.3 UINT8) 4x4 Hopper kernels.
// Halves pair-bias TMA traffic (4 KiB/tile SWIZZLE_64B vs 8 KiB SWIZZLE_128B), deepens pipelines
// (NST=3 on non-PAIR8 16a, NST=4 on non-PAIR8 8a), unpacks via 1-cycle prmt.b32 (0x58585858 -> 128 + u/8,
// softmax-invariant +138.0 shift over [-10.0, +21.875] with fused BIAS_T transpose), and holds all 64x64 bias in 8 regs on 8a.
#include <cuda_fp16.h>
#include <cstdint>
static __device__ __forceinline__ __half2 asH2(uint32_t u) { return *reinterpret_cast<const __half2*>(&u); }
static __device__ __forceinline__ uint32_t asU32(__half2 h) { return *reinterpret_cast<const uint32_t*>(&h); }
#include "flash90_kern.cuh"
#include "flash90_long.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace fl90 {

namespace {

constexpr int BIAS8_B = 4096;  // 64 x 64 x 1B E4M3 (SWIZZLE_64B)

struct SplitTailB8 {
  int on = 0, K = 0, qHeavy = 0, X = 0, S = 0, unsplitQ = 0, qtp = 0, groups = 0, kvFirst = 1, headPair = 0;
};

static SplitTailB8 computeSplitTailB8(int n, int rows, int heads, int G) {
  SplitTailB8 st{};
  const int qt1 = (n + BQ - 1) / BQ;
  if (qt1 < 16 || (qt1 & 3) != 0 || G <= 0) return st;
  const int qtp = qt1 >> 2, rg4 = (rows + 3) >> 2, groups = rg4 * heads;
  const int items = groups * qtp;
  const int K = items / G, r = items % G;
  if (r <= 0 || 2 * r > G) return st;
  const int j = (4 * r + G - 1) / G;
  const int S = (j == 1) ? (3 * r) : r;
  const int X = r + S;
  const int qHeavy = K + j - 3;
  if (X > G || S > groups || qHeavy < 0) return st;
  st.on = 1; st.K = K; st.qHeavy = qHeavy; st.X = X; st.S = S;
  st.unsplitQ = (groups - S) * qtp; st.qtp = qtp; st.groups = groups;
  return st;
}

template <class K>
static void setSmemOnceB8(K kernel, bool& ready, size_t bytes) {
  if (!ready) {
    cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes);
    if (e != cudaSuccess) { fprintf(stderr, "flash90_4x4_b8: cudaFuncSetAttribute(%zu) failed: %s\n", bytes, cudaGetErrorString(e)); exit(1); }
    ready = true;
  }
}

template <class K>
static void launchPdlB8(K kernel, dim3 grid, dim3 block, size_t smem, const Params& p, const SplitTailB8& st, cudaStream_t stream, bool usePdl) {
  if (usePdl) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid; cfg.blockDim = block; cfg.dynamicSmemBytes = smem; cfg.stream = stream;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at; cfg.numAttrs = 1;
    cudaError_t e = cudaLaunchKernelEx(&cfg, kernel, p, st);
    if (e != cudaSuccess) { fprintf(stderr, "flash90_4x4_b8: cudaLaunchKernelEx failed: %s\n", cudaGetErrorString(e)); exit(1); }
  } else {
    kernel<<<grid, block, smem, stream>>>(p, st);
  }
}

#if LF_FL90
FL90_DEVI uint32_t expCarry2_B8(uint32_t h2) { return (h2 & 0x7c007c00u) + 0x04000400u; }

FL90_DEVI void mmaOL_H4_B8(uint32_t (&l)[2], uint32_t (&d)[8], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f16.f16.f16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9}, {%10,%11,%12,%13}, %14, 1, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
                 "+r"(l[0]), "+r"(l[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI void mmaOL_H8_B8(uint32_t (&l)[2], uint32_t (&d)[8], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n40k32.f16.e4m3.e4m3 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9}, {%10,%11,%12,%13}, %14, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
                 "+r"(l[0]), "+r"(l[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI uint32_t foldBpv8_B8(uint32_t c) {
  uint32_t b;
  asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(b) : "r"(c), "r"(0x80088008u), "r"(0x00400040u));
  return b;
}
FL90_DEVI uint32_t pv8Code_B8(uint32_t s, uint32_t b) {
  uint32_t r;
  asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(s), "r"(0x00080008u), "r"(b));
  return r;
}
FL90_DEVI uint32_t prmt6420_B8(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, 0x6420;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
FL90_DEVI uint32_t ex2h2FoldA64_B8(uint32_t s, uint32_t b) {
  uint32_t r, q;
  asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(s), "r"(0x00400040u), "r"(b));
  asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(q) : "r"(r));
  return q;
}
// Unpack 4 asymmetric Q4.3 UINT8 bias bytes -> 2 FP16x2 = 128.0 + u/8.0 (exact +138.0 constant offset cancels in softmax;
// uniform 0.125 step over [-10.0, +21.875], ZERO F2FP, ZERO HADD2, fused BIAS_T transpose in 1-cycle prmt.b32).
template <bool BIAS_T>
FL90_DEVI void unpQ43x4(uint32_t u, uint32_t& lo, uint32_t& hi) {
  constexpr uint32_t C58 = 0x58585858u;
  if constexpr (BIAS_T) {
    asm("prmt.b32 %0, %1, %2, 0x4240;\n" : "=r"(lo) : "r"(u), "r"(C58));
    asm("prmt.b32 %0, %1, %2, 0x4341;\n" : "=r"(hi) : "r"(u), "r"(C58));
  } else {
    asm("prmt.b32 %0, %1, %2, 0x4140;\n" : "=r"(lo) : "r"(u), "r"(C58));
    asm("prmt.b32 %0, %1, %2, 0x4342;\n" : "=r"(hi) : "r"(u), "r"(C58));
  }
}

struct PVAccB8 {
  uint32_t o[8] = {}, l[2] = {};
  FL90_DEVI uint32_t sideMax(const uint32_t* r, int side) const {
    return h2MaxNanAbs(h2MaxNanAbs(h2MaxNanAbs(r[0], r[1]), h2MaxNanAbs(r[2], r[3])), l[side]);
  }
  FL90_DEVI void scaleH2(uint32_t c0u, uint32_t c1u) {
    const __half2 c0h = asH2(c0u), c1h = asH2(c1u);
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      o[2 * et]     = asU32(__hmul2(asH2(o[2 * et]), c0h));
      o[2 * et + 1] = asU32(__hmul2(asH2(o[2 * et + 1]), c1h));
    }
    l[0] = asU32(__hmul2(asH2(l[0]), c0h));
    l[1] = asU32(__hmul2(asH2(l[1]), c1h));
  }
  FL90_DEVI void fence() { fenceR(o); fenceR(l); }
  FL90_DEVI void mma(const uint32_t* a, uint64_t b) { mmaOL_H4_B8(l, o, a, b); }
  FL90_DEVI float inv(int side, float num = 1.f) const { return num / __low2float(asH2(side ? l[1] : l[0])); }
  FL90_DEVI uint32_t packOutSub(int et, int side, float iv, float vSub) const {
    const float2 fv = __half22float2(asH2(o[2 * et + side]));
    return asU32(__floats2half2_rn(fmaf(fv.x, iv, -vSub), fmaf(fv.y, iv, -vSub)));
  }
  FL90_DEVI uint16_t packOutSubE8(int et, int side, float iv, float vSub) const {
    const float2 fv = __half22float2(asH2(o[2 * et + side]));
    uint16_t e;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e) : "f"(fmaf(fv.x, iv, -vSub)), "f"(fmaf(fv.y, iv, -vSub)));
    return e;
  }
};

// Load 64x64 (or Nx64) Q4.3 UINT8 bias from SWIZZLE_64B SMEM into 8 raw uint32_t registers (2x ldsm4x / ldsm4x_t).
template <int N, int STG, bool BIAS_T>
FL90_DEVI void loadBias8Reg(int tq, int s, uint32_t bBase0, uint32_t (&B8)[8]) {
  const uint32_t b0 = bBase0 + (uint32_t)s * STG + (uint32_t)tq * BIAS8_B;
  uint32_t r4[4];
  if constexpr (BIAS_T) {
    ldsm4x_t(r4, b0);
    B8[0] = r4[0]; B8[1] = r4[1];
    if constexpr (N >= 32) { B8[2] = r4[2]; B8[3] = r4[3]; }
    if constexpr (N >= 48) {
      ldsm4x_t(r4, b0 + 2048u);
      B8[4] = r4[0]; B8[5] = r4[1];
      if constexpr (N >= 64) { B8[6] = r4[2]; B8[7] = r4[3]; }
    }
  } else {
    ldsm4x(r4, b0);
    B8[0] = r4[0]; B8[1] = r4[1];
    if constexpr (N >= 32) { B8[2] = r4[2]; B8[3] = r4[3]; }
    if constexpr (N >= 48) {
      uint32_t a; asm volatile("xor.b32 %0, %1, 32;" : "=r"(a) : "r"(b0));
      ldsm4x(r4, a);
      B8[4] = r4[0]; B8[5] = r4[1];
      if constexpr (N >= 64) { B8[6] = r4[2]; B8[7] = r4[3]; }
    }
  }
}

// Unpack 8 raw Q4.3 UINT8 bias registers into 16 FP16x2 score accumulators via 1-cycle prmt.b32 (ZERO F2FP, ZERO SMEM loads!).
template <int N, bool IS_LAST, bool BIAS_T>
FL90_DEVI void unpackBias8Reg(int t, int n, int tig, const uint32_t (&B8)[8], uint32_t (&S)[16]) {
  if constexpr (BIAS_T) {
    unpQ43x4<true>(B8[0], S[0], S[1]); unpQ43x4<true>(B8[1], S[2], S[3]);
    if constexpr (N >= 32) { unpQ43x4<true>(B8[2], S[4], S[5]); unpQ43x4<true>(B8[3], S[6], S[7]); }
    if constexpr (N >= 48) { unpQ43x4<true>(B8[4], S[8], S[9]); unpQ43x4<true>(B8[5], S[10], S[11]); }
    if constexpr (N >= 64) { unpQ43x4<true>(B8[6], S[12], S[13]); unpQ43x4<true>(B8[7], S[14], S[15]); }
  } else {
    unpQ43x4<false>(B8[0], S[0], S[2]); unpQ43x4<false>(B8[1], S[1], S[3]);
    if constexpr (N >= 32) { unpQ43x4<false>(B8[2], S[4], S[6]); unpQ43x4<false>(B8[3], S[5], S[7]); }
    if constexpr (N >= 48) { unpQ43x4<false>(B8[4], S[8], S[10]); unpQ43x4<false>(B8[5], S[9], S[11]); }
    if constexpr (N >= 64) { unpQ43x4<false>(B8[6], S[12], S[14]); unpQ43x4<false>(B8[7], S[13], S[15]); }
  }
  if constexpr (IS_LAST) {
    const int baseJ = t * BK + 2 * tig;
#pragma unroll
    for (int nb = N / 8 - 2; nb < N / 8; ++nb) {
      const int j = baseJ + nb * 8;
      if (j + 1 >= n) {
        if (j >= n) { S[2 * nb] = 0xfc00fc00u; S[2 * nb + 1] = 0xfc00fc00u; }
        else { S[2 * nb] = (S[2 * nb] & 0xffffu) | 0xfc000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
      }
    }
  }
}

template <int N, bool IS_LAST, int STG, bool BIAS_T>
FL90_DEVI void loadBiasMaskE8(int t, int tq, int s, int n, int tig, uint32_t bBase0, uint32_t (&B)[16]) {
  const uint32_t b0 = bBase0 + (uint32_t)s * STG + (uint32_t)tq * BIAS8_B;
  uint32_t r4[4];
  if constexpr (BIAS_T) {
    ldsm4x_t(r4, b0);
    unpQ43x4<true>(r4[0], B[0], B[1]); unpQ43x4<true>(r4[1], B[2], B[3]);
    if constexpr (N >= 32) { unpQ43x4<true>(r4[2], B[4], B[5]); unpQ43x4<true>(r4[3], B[6], B[7]); }
    if constexpr (N >= 48) {
      ldsm4x_t(r4, b0 + 2048u);
      unpQ43x4<true>(r4[0], B[8], B[9]); unpQ43x4<true>(r4[1], B[10], B[11]);
      if constexpr (N >= 64) { unpQ43x4<true>(r4[2], B[12], B[13]); unpQ43x4<true>(r4[3], B[14], B[15]); }
    }
  } else {
    ldsm4x(r4, b0);
    unpQ43x4<false>(r4[0], B[0], B[2]); unpQ43x4<false>(r4[1], B[1], B[3]);
    if constexpr (N >= 32) { unpQ43x4<false>(r4[2], B[4], B[6]); unpQ43x4<false>(r4[3], B[5], B[7]); }
    if constexpr (N >= 48) {
      uint32_t a; asm volatile("xor.b32 %0, %1, 32;" : "=r"(a) : "r"(b0));
      ldsm4x(r4, a);
      unpQ43x4<false>(r4[0], B[8], B[10]); unpQ43x4<false>(r4[1], B[9], B[11]);
      if constexpr (N >= 64) { unpQ43x4<false>(r4[2], B[12], B[14]); unpQ43x4<false>(r4[3], B[13], B[15]); }
    }
  }
  if constexpr (IS_LAST) {
    const int baseJ = t * BK + 2 * tig;
#pragma unroll
    for (int nb = N / 8 - 2; nb < N / 8; ++nb) {
      const int j = baseJ + nb * 8;
      if (j + 1 >= n) {
        if (j >= n) { B[2 * nb] = 0xfc00fc00u; B[2 * nb + 1] = 0xfc00fc00u; }
        else { B[2 * nb] = (B[2 * nb] & 0xffffu) | 0xfc000000u; B[2 * nb + 1] = (B[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
      }
    }
  }
}

template <int N>
FL90_DEVI void copyBiasB8(const uint32_t (&B)[16], uint32_t (&S)[16]) {
#pragma unroll
  for (int i = 0; i < N / 4; ++i) asm volatile("mov.b32 %0, %1;" : "=r"(S[i]) : "r"(B[i]));
}

template <int N, int STG>
FL90_DEVI void issueQK16_B8(int s, uint32_t kdRowLo, uint32_t qRowAddr, uint32_t (&S)[16]) {
  fenceR(S); wgFence();
  constexpr uint64_t KD_HI = ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
  const uint32_t kdLo = kdRowLo + (uint32_t)s * (STG >> 4);
  const uint64_t kd0 = KD_HI | (uint64_t)kdLo, kd1 = kd0 + 2ull;
  const uint64_t qa0 = desc64(qRowAddr), qa1 = qa0 + 2ull;
  if constexpr (N == 16)      { mmaSTail_SS(S, qa0, kd0); mmaSTail_SS(S, qa1, kd1); }
  else if constexpr (N == 32) { mmaSHalf_SS(S, qa0, kd0); mmaSHalf_SS(S, qa1, kd1); }
  else if constexpr (N == 48) { mmaS48_SS(S, qa0, kd0);   mmaS48_SS(S, qa1, kd1); }
  else                        { mmaS_SS(S, qa0, kd0);     mmaS_SS(S, qa1, kd1); }
  wgCommit();
}

template <int N, int STG, bool NO_FENCE = false>
FL90_DEVI void issueQK8_B8(int s, uint32_t kdRowLo, uint32_t qRowAddr, uint32_t (&S)[16]) {
  if constexpr (!NO_FENCE) { fenceR(S); wgFence(); }
  constexpr uint64_t KD32_HI = ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62);
  const uint64_t kd = KD32_HI | (uint64_t)(kdRowLo + (uint32_t)s * (STG >> 4));
  const uint64_t qa = desc32(qRowAddr);
  if constexpr (N == 16) mmaS8Tail_SS(S, qa, kd);
  else if constexpr (N == 32) mmaS8Half_SS(S, qa, kd);
  else if constexpr (N == 48) mmaS8_48_SS(S, qa, kd);
  else mmaS8_SS(S, qa, kd);
  wgCommit();
}

template <int N, bool IS_FIRST, int FENCE_MODE>
FL90_DEVI void softmaxPV16_B8(uint64_t vdLast, uint32_t (&S)[16], PVAccB8& acc, __half2& threshold,
                              uint32_t& bFold, uint32_t& ovfMask, uint32_t ovfBitLo) {
  __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
  for (int nb = 1; nb < N / 8; ++nb) {
    x0 = __hmax2_nan(x0, asH2(S[2 * nb]));
    x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1]));
  }
  if (IS_FIRST || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
    __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
    both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
    both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
    both = __hadd2(__halves2half2(hceil(__low2half(both)), hceil(__high2half(both))), __float2half2_rn(7.f));
    if constexpr (!IS_FIRST) both = __hmax2_nan(both, threshold);
    const uint32_t bU = asU32(both), lo = bU & 0xffffu, hi = bU >> 16;
    if ((lo & 0x7fffu) > 0x67e8u && lo != 0xfc00u) ovfMask |= ovfBitLo;
    if ((hi & 0x7fffu) > 0x67e8u && hi != 0xfc00u) ovfMask |= (ovfBitLo << 1);
    if constexpr (!IS_FIRST) {
      const uint32_t oldU = asU32(threshold);
      uint32_t sc;
      asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc) : "r"(asU32(__hsub2(threshold, both))), "r"(0x00200020u), "r"(0x03200320u));
      asm("shf.l.clamp.b32 %0, 0, %1, 5;" : "=r"(sc) : "r"(sc));
      asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(sc) : "r"(sc), "r"(0x14001400u));
      if ((oldU & 0xffffu) == 0xfc00u) sc &= 0xffff0000u;
      if ((oldU >> 16) == 0xfc00u)     sc &= 0x0000ffffu;
      acc.scaleH2(asU32(__low2half2(asH2(sc))), asU32(__high2half2(asH2(sc))));
    }
    threshold = both;
    uint32_t nb;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(nb) : "r"(bU), "r"(0x80408040u), "r"(0x06000600u));
    if (lo == 0xfc00u) nb &= 0xffff0000u;
    if (hi == 0xfc00u) nb &= 0x0000ffffu;
    bFold = nb;
  }
  const uint32_t b0 = asU32(__low2half2(asH2(bFold)));
  const uint32_t b1 = asU32(__high2half2(asH2(bFold)));
  acc.fence();
  if constexpr (FENCE_MODE == 1) {
#pragma unroll
    for (int kk = 0; kk < N / 16; ++kk) {
      S[4 * kk + 0] = ex2h2FoldA64_B8(S[4 * kk + 0], b0);
      S[4 * kk + 2] = ex2h2FoldA64_B8(S[4 * kk + 2], b0);
      S[4 * kk + 1] = ex2h2FoldA64_B8(S[4 * kk + 1], b1);
      S[4 * kk + 3] = ex2h2FoldA64_B8(S[4 * kk + 3], b1);
      asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
    }
    wgFence();
#pragma unroll
    for (int kk = 0; kk < N / 16; ++kk) {
      acc.mma(S + 4 * kk, vdLast - (uint64_t)(N / 16 - 1 - kk) * (64ull - (64ull << 16)));
    }
    wgCommit();
  } else if constexpr (FENCE_MODE == 2) {
    const int nPairs = (N / 16) >> 1;
#pragma unroll
    for (int pp = 0; pp < 2; ++pp) {
      if (pp < nPairs) {
        const int k0 = 2 * pp, k1 = k0 + 1;
        S[4 * k0 + 0] = ex2h2FoldA64_B8(S[4 * k0 + 0], b0);
        S[4 * k0 + 2] = ex2h2FoldA64_B8(S[4 * k0 + 2], b0);
        S[4 * k0 + 1] = ex2h2FoldA64_B8(S[4 * k0 + 1], b1);
        S[4 * k0 + 3] = ex2h2FoldA64_B8(S[4 * k0 + 3], b1);
        S[4 * k1 + 0] = ex2h2FoldA64_B8(S[4 * k1 + 0], b0);
        S[4 * k1 + 2] = ex2h2FoldA64_B8(S[4 * k1 + 2], b0);
        S[4 * k1 + 1] = ex2h2FoldA64_B8(S[4 * k1 + 1], b1);
        S[4 * k1 + 3] = ex2h2FoldA64_B8(S[4 * k1 + 3], b1);
        asm volatile("" : "+r"(S[4 * k0 + 0]), "+r"(S[4 * k0 + 1]), "+r"(S[4 * k0 + 2]), "+r"(S[4 * k0 + 3]),
                          "+r"(S[4 * k1 + 0]), "+r"(S[4 * k1 + 1]), "+r"(S[4 * k1 + 2]), "+r"(S[4 * k1 + 3]) :: "memory");
        wgFence();
        acc.mma(S + 4 * k0, vdLast - (uint64_t)(N / 16 - 1 - k0) * (64ull - (64ull << 16)));
        acc.mma(S + 4 * k1, vdLast - (uint64_t)(N / 16 - 1 - k1) * (64ull - (64ull << 16)));
      }
    }
    if constexpr ((N / 16) & 1) {
      constexpr int kk = N / 16 - 1;
      S[4 * kk + 0] = ex2h2FoldA64_B8(S[4 * kk + 0], b0);
      S[4 * kk + 2] = ex2h2FoldA64_B8(S[4 * kk + 2], b0);
      S[4 * kk + 1] = ex2h2FoldA64_B8(S[4 * kk + 1], b1);
      S[4 * kk + 3] = ex2h2FoldA64_B8(S[4 * kk + 3], b1);
      asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
      wgFence();
      acc.mma(S + 4 * kk, vdLast);
    }
    wgCommit();
  } else {
    for (int kk = 0; kk < N / 16; ++kk) {
      S[4 * kk + 0] = ex2h2FoldA64_B8(S[4 * kk + 0], b0);
      S[4 * kk + 2] = ex2h2FoldA64_B8(S[4 * kk + 2], b0);
      S[4 * kk + 1] = ex2h2FoldA64_B8(S[4 * kk + 1], b1);
      S[4 * kk + 3] = ex2h2FoldA64_B8(S[4 * kk + 3], b1);
      asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
      wgFence();
      acc.mma(S + 4 * kk, vdLast - (uint64_t)(N / 16 - 1 - kk) * (64ull - (64ull << 16)));
    }
    wgCommit();
  }
}

template <int N, bool IS_FIRST, bool CLAST, bool NO_COMMIT, bool BIAS_T, bool UNPACK_NEXT>
FL90_DEVI void softmaxPV8_B8(int t, int n, int tig, const uint32_t (&B8)[8],
                             uint32_t (&S)[16], PVAccB8& acc, __half2& threshold,
                             uint32_t& bFold, uint32_t& ovfMask, uint32_t ovfBitLo,
                             uint64_t vd0, uint32_t (&nextS)[16]) {
  __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
  for (int nb = 1; nb < N / 8; ++nb) {
    x0 = __hmax2_nan(x0, asH2(S[2 * nb]));
    x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1]));
  }
  if (IS_FIRST || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
    __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
    both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
    both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
    const __half2 kLow = __float2half2_rn(-1025.f);
    __half2 cOld = kLow;
    if constexpr (!IS_FIRST) {
      cOld = h2floor(__hsub2(threshold, __float2half2_rn(5.f)));
      both = __hmax2_nan(both, cOld);
    }
    const float2 nf = __half22float2(both);
    if ((nf.x != -INFINITY) && !(nf.x >= -1024.f && nf.x <= 2038.f)) ovfMask |= ovfBitLo;
    if ((nf.y != -INFINITY) && !(nf.y >= -1024.f && nf.y <= 2038.f)) ovfMask |= (ovfBitLo << 1);
    const __half2 cNew = __floats2half2_rn(ceilf(nf.x), ceilf(nf.y));
    if constexpr (!IS_FIRST) {
      uint32_t sc;
      asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc)
          : "r"(asU32(__hsub2(__hmax2(cOld, kLow), __hmax2(cNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
      asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
      const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
      acc.scaleH2(asU32(__low2half2(sch)), asU32(__high2half2(sch)));
    }
    uint32_t thU;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(thU) : "r"(0x3de13de1u), "r"(0x437c437cu), "r"(asU32(cNew)));
    threshold = asH2(thU);
    bFold = foldBpv8_B8(asU32(__hmax2(cNew, kLow)));
  }
  const uint32_t b0 = asU32(__low2half2(asH2(bFold)));
  const uint32_t b1 = asU32(__high2half2(asH2(bFold)));
  acc.fence();
#pragma unroll
  for (int i = 0; i < 2 * (N / 8); ++i) S[i] = pv8Code_B8(S[i], (i & 1) ? b1 : b0);
  {
    uint32_t w[8];
    w[0] = prmt6420_B8(S[0], S[2]); w[1] = prmt6420_B8(S[1], S[3]);
    w[2] = (N >= 32) ? prmt6420_B8(S[4], S[6]) : 0u; w[3] = (N >= 32) ? prmt6420_B8(S[5], S[7]) : 0u;
    w[4] = (N >= 48) ? prmt6420_B8(S[8], S[10]) : 0u; w[5] = (N >= 48) ? prmt6420_B8(S[9], S[11]) : 0u;
    w[6] = (N >= 64) ? prmt6420_B8(S[12], S[14]) : 0u; w[7] = (N >= 64) ? prmt6420_B8(S[13], S[15]) : 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) S[i] = w[i];
  }
  if constexpr (NO_COMMIT) {
    if constexpr (UNPACK_NEXT) unpackBias8Reg<N, CLAST, BIAS_T>(t, n, tig, B8, nextS);
    fenceR(S);
    if constexpr (UNPACK_NEXT) fenceR(nextS);
    wgFence();
    mmaOL_H8_B8(acc.l, acc.o, S, vd0);
    if constexpr (N >= 48) mmaOL_H8_B8(acc.l, acc.o, S + 4, vd0 + 2ull);
  } else {
    fenceR(S);
    wgFence();
    mmaOL_H8_B8(acc.l, acc.o, S, vd0);
    if constexpr (N >= 48) mmaOL_H8_B8(acc.l, acc.o, S + 4, vd0 + 2ull);
    wgCommit();
    if constexpr (UNPACK_NEXT) unpackBias8Reg<N, CLAST, BIAS_T>(t, n, tig, B8, nextS);
  }
}

template <bool GATHER_E8 = false>
FL90_DEVI void writeOutB8(const Params& p, int row0, int wg, int h, int qOff,
                          int warp, int g, int tig, const PVAccB8& acc, uint32_t ovfMask, uint32_t ovfBitLo) {
  const bool live = row0 + wg < p.rows;
  const float inv0 = acc.inv(0, 1.f), inv1 = acc.inv(1, 1.f);
  uint32_t bad = 0u;
#pragma unroll
  for (int side = 0; side < 2; ++side) {
    const float inv = side ? inv1 : inv0;
    const int i = qOff + warp * 16 + side * 8 + g;
    if constexpr (GATHER_E8) {
      const uint32_t e0 = acc.packOutSubE8(0, side, inv, p.vShift);
      const uint32_t e1 = acc.packOutSubE8(1, side, inv, p.vShift);
      const uint32_t e2 = acc.packOutSubE8(2, side, inv, p.vShift);
      const uint32_t e3 = acc.packOutSubE8(3, side, inv, p.vShift);
      const uint32_t w0 = e0 | (e1 << 16), w1 = e2 | (e3 << 16);
      const uint32_t s = __shfl_xor_sync(0xffffffffu, (tig & 1) ? w0 : w1, 1);
      if (live && i < p.n) {
        const uint2 out2 = (tig & 1) ? make_uint2(s, w1) : make_uint2(w0, s);
        const int byteOff = ((tig >> 1) << 3) + ((tig & 1) << 4);
        *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)(row0 + wg) * p.outRowStride
                                  + (size_t)i * p.outPosStride + h * 32 + byteOff) = out2;
        const uint32_t ao[4] = { acc.o[side], acc.o[2 + side], acc.o[4 + side], acc.o[6 + side] };
        bad |= expCarry2_B8(acc.sideMax(ao, side));
        if (!isfinite(inv) || (ovfMask & (side ? (ovfBitLo << 1) : ovfBitLo))) bad |= 0x80008000u;
      }
    } else {
      uint32_t r[4];
#pragma unroll
      for (int et = 0; et < 4; ++et) r[et] = acc.packOutSub(et, side, inv, p.vShift);
      const uint32_t s01 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[0] : r[1], 1);
      const uint32_t s23 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[2] : r[3], 1);
      const uint32_t p0 = (tig & 1) ? s01 : r[0], p1 = (tig & 1) ? r[1] : s01;
      const uint32_t q0v = (tig & 1) ? s23 : r[2], q1v = (tig & 1) ? r[3] : s23;
      const uint32_t u0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p0 : q0v, 2);
      const uint32_t u1 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p1 : q1v, 2);
      if (live && i < p.n) {
        const uint4 out4 = (tig & 2) ? make_uint4(u0, u1, q0v, q1v) : make_uint4(p0, p1, u0, u1);
        *reinterpret_cast<uint4*>(reinterpret_cast<half*>(p.out) + (size_t)(row0 + wg) * p.outRowStride
                                  + (size_t)i * p.outPosStride + h * 32 + tig * 8) = out4;
        bad |= expCarry2_B8(acc.sideMax(r, side));
        if (!isfinite(inv) || (ovfMask & (side ? (ovfBitLo << 1) : ovfBitLo))) bad |= 0x80008000u;
      }
    }
  }
  if ((bad & 0x80008000u) && p.pvOvf) atomicExch(p.pvOvf, 1u);
}
#endif

// ---- 16-bit --approx 4x4 QWG+BS3 with E4M3 bias (TRUNK_BIAS8):
// Non-PAIR8: NST=3 (49 KiB/stage -> 215,104 B SMEM, +50% deeper pipeline vs NST=2!)
// PAIR8:     NST=2 (73 KiB/stage -> 215,088 B SMEM, unlocks paired QK/PV overlap on LAST=32 too!)
template <int LAST, bool ROW_HEADS, bool BIAS_T, int PAIR8>
__global__ void __launch_bounds__(640, 1) streamRows16_4x4B8K(const __grid_constant__ Params p, const __grid_constant__ SplitTailB8 st) {
#if LF_FL90
  constexpr bool IS_P8 = (PAIR8 > 0);
  constexpr int D = 32, NST = IS_P8 ? 2 : 3, QSLOTS = 1;
  constexpr int KV_ROW = BK * D * 4;
  constexpr int KV1_OFF = 2 * BIAS8_B;
  constexpr int KV0_OFF = IS_P8 ? (2 * BIAS8_B + 4 * KV_ROW) : (4 * BIAS8_B);
  constexpr int STG = KV0_OFF + 4 * KV_ROW;
  constexpr int Q_TILE = 4 * BQ * D * 2;
  constexpr int Q_QUAD = 4 * Q_TILE;
  constexpr int O_ONES = NST * STG;
  constexpr int O_Q = O_ONES + 2048;
  constexpr int O_BARS = O_Q + QSLOTS * Q_QUAD;
  constexpr int TOTAL_B = O_BARS + (2 * NST + 2 * QSLOTS) * 8;
  static_assert(TOTAL_B <= 232448, "streamRows16_4x4B8K smem");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full   = reinterpret_cast<uint64_t*>(smem + O_BARS);
  uint64_t* empty  = full + NST;
  uint64_t* qFull  = empty + NST;
  uint64_t* qEmpty = qFull + QSLOTS;
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  const int n = p.n, heads = p.heads, tiles = (n + BK - 1) / BK;
  const int qt1 = (n + BQ - 1) / BQ, rg4 = (p.rows + 3) / 4;
  const int qtp = (qt1 + 3) / 4;
  const int nQuad = qt1 - 3 * qtp;
  const int nTrip = qtp - nQuad;
  const bool p8Rem1 = (PAIR8 == 2) && ((qt1 & 3) == 1);
  const int qFullP8 = p8Rem1 ? ((qt1 - 5) >> 2) : ((qt1 - 2) >> 2);
  const int perRowP8 = qFullP8 + (p8Rem1 ? 1 : 0);
  const int perSgP8 = 2 * perRowP8 + 1, rg8 = rg4 >> 1;
  const int totalItemsP8 = rg8 * heads * perSgP8;
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 16); }
    barInit(qFull, 1); barInit(qEmpty, 16);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  const uint32_t onesH2 = asU32(__float2half2_rn(1.f / p.outSc));
  if (tid < 512) reinterpret_cast<uint32_t*>(smem + O_ONES)[tid] = onesH2;
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  auto gcdInt = [](int a, int b) { while (b) { int t = a % b; a = b; b = t; } return a; };
  const int G = (int)gridDim.x;
  const int rotMode = (IS_P8 || nTrip == 0 || gcdInt(G, qtp) == 1) ? 0
                    : (gcdInt(G + 1, qtp) == 1) ? 1
                    : (gcdInt(G + 3, qtp) == 1) ? 3 : 5;
  auto itemAt = [&](int k, int& q0, int& row0, int& h, bool& isTrip, bool& isPair) -> bool {
    if constexpr (IS_P8) {
      const int item = (int)blockIdx.x + k * G;
      if (item >= totalItemsP8) return false;
      int sg, qi;
      if constexpr (ROW_HEADS) {
        const int hp = heads * perSgP8;
        sg = item / hp; const int rem = item - sg * hp;
        h = rem / perSgP8; qi = rem - h * perSgP8;
      } else {
        const int sp = rg8 * perSgP8;
        h = item / sp; const int rem = item - h * sp;
        sg = rem / perSgP8; qi = rem - sg * perSgP8;
      }
      if (qi < perRowP8) { isPair = false; isTrip = p8Rem1 && (qi == qFullP8); row0 = (sg << 3); q0 = (qi << 2) * BQ; }
      else if (qi < 2 * perRowP8) { const int lq = qi - perRowP8; isPair = false; isTrip = p8Rem1 && (lq == qFullP8); row0 = (sg << 3) + 4; q0 = (lq << 2) * BQ; }
      else { isPair = true; isTrip = false; row0 = (sg << 3); q0 = (qt1 - 2) * BQ; }
      return true;
    } else {
      isPair = false;
      const int b = (rotMode == 0) ? (int)blockIdx.x : (((int)blockIdx.x + k * rotMode) % G);
      const int item = b + k * G;
      if (item >= p.items) return false;
      int qi;
      if constexpr (ROW_HEADS) {
        const int g = item / qtp;
        qi = item - g * qtp;
        if (st.headPair && heads == 4) {
          const int hi = (g >= 2 * rg4), x = g - hi * (2 * rg4);
          row0 = 4 * (x >> 1); h = (hi << 1) + (x & 1);
        } else {
          const int rg = g / heads; h = g - rg * heads; row0 = rg * 4;
        }
      } else {
        const int hq = rg4 * qtp;
        h = item / hq; const int rem = item - h * hq, rg = rem / qtp;
        qi = rem - rg * qtp; row0 = rg * 4;
      }
      isTrip = (qi >= nQuad);
      q0 = (isTrip ? (nQuad * 4 + (qi - nQuad) * 3) : (qi * 4)) * BQ;
      return true;
    }
  };
  if (wg == 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    if ((tid & 127) == 0) {
      const bool hintB = p.bHint != 0;
      uint64_t polB = 0;
      if (hintB) asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(polB));
      uint32_t u = 0;
      int q0, row0, h; bool isTrip, isPair;
      const uint32_t qDst = su(smem) + O_Q;
      for (int k = 0; itemAt(k, q0, row0, h, isTrip, isPair); ++k) {
        const uint32_t stgBytes = PAIR8 ? (isPair ? (uint32_t)(2 * BIAS8_B + 8 * KV_ROW) : (uint32_t)((isTrip ? 3 : 4) * BIAS8_B + 4 * KV_ROW))
                                        : (isTrip ? (uint32_t)(3 * BIAS8_B + 4 * KV_ROW) : (uint32_t)(4 * BIAS8_B + 4 * KV_ROW));
        auto issueKV = [&](int t) {
          const int s = (int)(u % NST);
          if (u >= NST) barWait(empty + s, ((u / NST) - 1u) & 1u);
          if constexpr (PAIR8) { if (isPair && t < NST && u >= NST) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
          const uint32_t stgAddr = su(smem) + (uint32_t)s * STG;
          barExpect(full + s, stgBytes);
          tma3(stgAddr + KV0_OFF, &p.mk8, full + s, 0, (t * 4 + h) * 256, row0 >> 2);
          if constexpr (PAIR8) { if (isPair) tma3(stgAddr + KV1_OFF, &p.mk8, full + s, 0, (t * 4 + h) * 256, (row0 >> 2) + 1); }
          auto tmaB = [&](uint32_t d, int qc) { if constexpr (BIAS_T) tma3H(hintB, polB, d, &p.mb, full + s, qc, t * BK, h); else tma3H(hintB, polB, d, &p.mb, full + s, t * BK, qc, h); };
          tmaB(stgAddr,               q0);
          tmaB(stgAddr + BIAS8_B,     q0 + BQ);
          if (!isPair) {
            tmaB(stgAddr + 2 * BIAS8_B, q0 + 2 * BQ);
            if (!isTrip) tmaB(stgAddr + 3 * BIAS8_B, q0 + 3 * BQ);
          }
          ++u;
        };
        const int tStart = (k > 0 && st.kvFirst) ? 1 : 0;
        for (int t = 0; t < tStart; ++t) issueKV(t);
        if (k > 0) barWait(qEmpty, (uint32_t)((k - 1) & 1));
        const int qC0 = p.qHp ? 0 : (h * D), qR0 = row0 + h * p.qHp;
        barExpect(qFull, isTrip ? (uint32_t)(3 * Q_TILE) : (uint32_t)Q_QUAD);
        tma3(qDst,          &p.mq8, qFull, qC0, q0,      qR0);
        tma3(qDst + Q_TILE, &p.mq8, qFull, qC0, q0 + BQ, qR0);
        if constexpr (PAIR8) {
          if (isPair) {
            tma3(qDst + 2 * Q_TILE, &p.mq8, qFull, qC0, q0,      qR0 + 4);
            tma3(qDst + 3 * Q_TILE, &p.mq8, qFull, qC0, q0 + BQ, qR0 + 4);
          } else {
            tma3(qDst + 2 * Q_TILE, &p.mq8, qFull, qC0, q0 + 2 * BQ, qR0);
            if (!isTrip) tma3(qDst + 3 * Q_TILE, &p.mq8, qFull, qC0, q0 + 3 * BQ, qR0);
          }
        } else {
          tma3(qDst + 2 * Q_TILE, &p.mq8, qFull, qC0, q0 + 2 * BQ, qR0);
          if (!isTrip) tma3(qDst + 3 * Q_TILE, &p.mq8, qFull, qC0, q0 + 3 * BQ, qR0);
        }
#pragma unroll 1
        for (int t = tStart; t < tiles; ++t) issueKV(t);
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const uint32_t smBase = su(smem);
  uint32_t bBase0;
  if constexpr (BIAS_T) {
    bBase0 = smBase + (uint32_t)lane * 64u + (((uint32_t)warp ^ (((uint32_t)lane >> 1) & 3u)) << 4);
  } else {
    const int brow = warp * 16 + (lane & 15), bkb = lane >> 4, sw = (brow >> 1) & 3;
    bBase0 = smBase + (uint32_t)brow * 64u + ((uint32_t)(bkb ^ sw) << 4);
  }
  const uint32_t startStepS = ((uint32_t)STG >> 4) - ((uint32_t)STG << 12);
  uint32_t u = 0;
  int q0, row0, h; bool isTrip, isPair;
  for (int k = 0; itemAt(k, q0, row0, h, isTrip, isPair); ++k) {
    barWait(qFull, (uint32_t)(k & 1));
    const int wgU = __shfl_sync(~0u, wg, 0);
    if (PAIR8 != 1 && isTrip) {
      const int tqA = (wgU < 2) ? 0 : 2, rA0 = (wgU & 1) * 2;
      const uint32_t qA0Addr = __shfl_sync(~0u, smBase + O_Q + (uint32_t)tqA * Q_TILE + (uint32_t)rA0 * 4096u, 0);
      const uint32_t qBAddr  = __shfl_sync(~0u, smBase + O_Q + Q_TILE + (uint32_t)wgU * 4096u, 0);
      const uint32_t kBase0  = __shfl_sync(~0u, smBase + (uint32_t)KV0_OFF, 0);
      const uint32_t kdBase0 = (uint32_t)desc64(kBase0);
      constexpr uint32_t KD_RSTEP = KV_ROW >> 4;
      const uint32_t vBase3  = kBase0 + 4096u + 3u * KV_ROW;
      const uint32_t vStart3 = __shfl_sync(~0u, (vBase3 >> 4) + ((su(smem + O_ONES) - vBase3) << 12), 0);
      constexpr uint64_t V_RPOS = 0x01fffe00ull;
      PVAccB8 a0{}, a1{}, a2{};
      __half2 thresh0 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f), thresh2 = __float2half2_rn(-65504.f);
      uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, ovfMask = 0u;
      uint32_t biasA[16], carry[16];
      int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
      barWait(full + curS, curPh);
      loadBiasMaskE8<64, false, STG, BIAS_T>(0, tqA, curS, n, tig, bBase0, biasA);
#define STEP3_16B8(T_IDX, FIRST, CW, CLAST, HASNXT, NW, NLAST) do { \
        const uint64_t vdTile3 = ((2ull << 62) | (32ull << 32)) | (uint64_t)(vStart3 + (uint32_t)curS * startStepS + (uint32_t)(CW / 16 - 1) * (64u - (64u << 16))); \
        copyBiasB8<CW>(biasA, carry); \
        issueQK16_B8<CW, STG>(curS, kdBase0 + (uint32_t)rA0 * KD_RSTEP, qA0Addr, carry); \
        issueQK16_B8<CW, STG>(curS, kdBase0 + (uint32_t)(rA0 + 1) * KD_RSTEP, qA0Addr + 4096u, biasA); \
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
        fenceR(carry); \
        softmaxPV16_B8<CW, FIRST, 1>(vdTile3 + (uint64_t)(3 - rA0) * V_RPOS, carry, a0, thresh0, bFold0, ovfMask, 1u); \
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
        fenceR(biasA); \
        softmaxPV16_B8<CW, FIRST, 1>(vdTile3 + (uint64_t)(2 - rA0) * V_RPOS, biasA, a1, thresh1, bFold1, ovfMask, 4u); \
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
        fenceR(carry); a0.fence(); \
        loadBiasMaskE8<CW, CLAST, STG, BIAS_T>(T_IDX, 1, curS, n, tig, bBase0, carry); \
        issueQK16_B8<CW, STG>(curS, kdBase0 + (uint32_t)wgU * KD_RSTEP, qBAddr, carry); \
        wgWait0(); fenceR(biasA); a1.fence(); fenceR(carry); \
        if constexpr (!(HASNXT)) { if (lane == 0) barArrive(qEmpty); } \
        softmaxPV16_B8<CW, FIRST, 1>(vdTile3 + (uint64_t)(3 - wgU) * V_RPOS, carry, a2, thresh2, bFold2, ovfMask, 16u); \
        if constexpr (HASNXT) { \
          int nxtS = curS + 1; uint32_t nxtPh = curPh; if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; } \
          barWait(full + nxtS, nxtPh); \
          loadBiasMaskE8<NW, NLAST, STG, BIAS_T>((T_IDX) + 1, tqA, nxtS, n, tig, bBase0, biasA); \
          wgWait0(); fenceR(carry); a2.fence(); \
          if (lane == 0) barArrive(empty + curS); \
          curS = nxtS; curPh = nxtPh; \
        } else { \
          wgWait0(); fenceR(carry); a2.fence(); \
          if (lane == 0) barArrive(empty + curS); \
        } \
      } while (0)
      STEP3_16B8(0, true, 64, false, true, 64, false); ++u;
#pragma unroll 1
      for (int t = 1; t < tiles - 2; ++t, ++u) STEP3_16B8(t, false, 64, false, true, 64, false);
      STEP3_16B8(tiles - 2, false, 64, false, true, LAST, true); ++u;
      STEP3_16B8(tiles - 1, false, LAST, true, false, LAST, true); ++u;
#undef STEP3_16B8
      writeOutB8<false>(p, row0, rA0,     h, q0 + tqA * BQ, warp, g, tig, a0, ovfMask, 1u);
      writeOutB8<false>(p, row0, rA0 + 1, h, q0 + tqA * BQ, warp, g, tig, a1, ovfMask, 4u);
      writeOutB8<false>(p, row0, wgU,     h, q0 + BQ,       warp, g, tig, a2, ovfMask, 16u);
    } else {
      const int bSlot = (PAIR8 && isPair) ? (wgU & 1) : wgU;
      const uint32_t kvOff = (PAIR8 && isPair && wgU >= 2) ? (uint32_t)KV1_OFF : (uint32_t)KV0_OFF;
      const uint32_t qWgAddr = __shfl_sync(~0u, smBase + O_Q + (uint32_t)wgU * Q_TILE, 0);
      const uint32_t kBase0 = __shfl_sync(~0u, smBase + kvOff, 0);
      const uint32_t kdBase0 = (uint32_t)desc64(kBase0);
      constexpr uint32_t KD_RSTEP = KV_ROW >> 4;
      const uint32_t vBase3 = kBase0 + 4096u + 3u * KV_ROW;
      const uint32_t vStart3 = __shfl_sync(~0u, (vBase3 >> 4) + ((su(smem + O_ONES) - vBase3) << 12), 0);
      constexpr uint64_t V_RPOS = 0x01fffe00ull;
      PVAccB8 a0{}, a1{}, a2{}, a3{};
      __half2 thresh0 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
      __half2 thresh2 = __float2half2_rn(-65504.f), thresh3 = __float2half2_rn(-65504.f);
      uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, bFold3 = 0u, ovfMask = 0u;
      uint32_t bias[16], carry[16];
      int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
      barWait(full + curS, curPh);
      constexpr bool USE_PAIR_OV = (PAIR8 == 1) && (LAST == 64);
      constexpr bool USE_PAIR_G2 = (PAIR8 == 0 && (LAST == 48 || LAST == 32)) || (PAIR8 == 2);
      if constexpr (USE_PAIR_OV || USE_PAIR_G2) {
        loadBiasMaskE8<64, false, STG, BIAS_T>(0, bSlot, curS, n, tig, bBase0, carry);
      } else {
        loadBiasMaskE8<64, false, STG, BIAS_T>(0, bSlot, curS, n, tig, bBase0, bias);
        copyBiasB8<64>(bias, carry);
        issueQK16_B8<64, STG>(curS, kdBase0, qWgAddr, carry);
        wgWait0(); fenceR(carry);
      }
#define STEP4_16B8(T_IDX, FIRST, CW, CLAST, HASNXT, NW, NLAST) do { \
        const uint64_t vdTile3 = ((2ull << 62) | (32ull << 32)) | (uint64_t)(vStart3 + (uint32_t)curS * startStepS + (uint32_t)(CW / 16 - 1) * (64u - (64u << 16))); \
        if constexpr (USE_PAIR_OV) { \
          copyBiasB8<CW>(carry, bias); \
          issueQK16_B8<CW, STG>(curS, kdBase0,            qWgAddr,          carry); \
          issueQK16_B8<CW, STG>(curS, kdBase0 + KD_RSTEP, qWgAddr + 4096u,  bias); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(carry); \
          softmaxPV16_B8<CW, FIRST, 1>(vdTile3 + 3ull * V_RPOS, carry, a0, thresh0, bFold0, ovfMask, 1u); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(bias); \
          softmaxPV16_B8<CW, FIRST, 1>(vdTile3 + 2ull * V_RPOS, bias, a1, thresh1, bFold1, ovfMask, 4u); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(carry); a0.fence(); \
          loadBiasMaskE8<CW, CLAST, STG, BIAS_T>(T_IDX, bSlot, curS, n, tig, bBase0, carry); \
          wgWait0(); fenceR(bias); a1.fence(); \
          copyBiasB8<CW>(carry, bias); \
          issueQK16_B8<CW, STG>(curS, kdBase0 + 2u * KD_RSTEP, qWgAddr + 8192u,  carry); \
          issueQK16_B8<CW, STG>(curS, kdBase0 + 3u * KD_RSTEP, qWgAddr + 12288u, bias); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(carry); \
          softmaxPV16_B8<CW, FIRST, 1>(vdTile3 + V_RPOS, carry, a2, thresh2, bFold2, ovfMask, 16u); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(bias); \
          if constexpr (!(HASNXT)) { if (lane == 0) barArrive(qEmpty); } \
          softmaxPV16_B8<CW, FIRST, 1>(vdTile3, bias, a3, thresh3, bFold3, ovfMask, 64u); \
          if constexpr (HASNXT) { \
            int nxtS = curS + 1; uint32_t nxtPh = curPh; if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; } \
            asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
            fenceR(carry); a2.fence(); \
            barWait(full + nxtS, nxtPh); \
            loadBiasMaskE8<NW, NLAST, STG, BIAS_T>((T_IDX) + 1, bSlot, nxtS, n, tig, bBase0, carry); \
            wgWait0(); fenceR(bias); a3.fence(); \
            if (lane == 0) barArrive(empty + curS); \
            curS = nxtS; curPh = nxtPh; \
          } else { \
            wgWait0(); fenceR(carry); a2.fence(); fenceR(bias); a3.fence(); \
            if (lane == 0) barArrive(empty + curS); \
          } \
        } else if constexpr (USE_PAIR_G2) { \
          copyBiasB8<CW>(carry, bias); \
          issueQK16_B8<CW, STG>(curS, kdBase0,            qWgAddr,          carry); \
          issueQK16_B8<CW, STG>(curS, kdBase0 + KD_RSTEP, qWgAddr + 4096u,  bias); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(carry); \
          softmaxPV16_B8<CW, FIRST, 2>(vdTile3 + 3ull * V_RPOS, carry, a0, thresh0, bFold0, ovfMask, 1u); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(bias); \
          softmaxPV16_B8<CW, FIRST, 2>(vdTile3 + 2ull * V_RPOS, bias, a1, thresh1, bFold1, ovfMask, 4u); \
          wgWait0(); fenceR(carry); a0.fence(); fenceR(bias); a1.fence(); \
          loadBiasMaskE8<CW, CLAST, STG, BIAS_T>(T_IDX, bSlot, curS, n, tig, bBase0, carry); \
          copyBiasB8<CW>(carry, bias); \
          issueQK16_B8<CW, STG>(curS, kdBase0 + 2u * KD_RSTEP, qWgAddr + 8192u,  carry); \
          issueQK16_B8<CW, STG>(curS, kdBase0 + 3u * KD_RSTEP, qWgAddr + 12288u, bias); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(carry); \
          softmaxPV16_B8<CW, FIRST, 2>(vdTile3 + V_RPOS, carry, a2, thresh2, bFold2, ovfMask, 16u); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(bias); \
          if constexpr (!(HASNXT)) { if (lane == 0) barArrive(qEmpty); } \
          softmaxPV16_B8<CW, FIRST, 2>(vdTile3, bias, a3, thresh3, bFold3, ovfMask, 64u); \
          wgWait0(); fenceR(carry); a2.fence(); fenceR(bias); a3.fence(); \
          if (lane == 0) barArrive(empty + curS); \
          if constexpr (HASNXT) { \
            int nxtS = curS + 1; uint32_t nxtPh = curPh; if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; } \
            barWait(full + nxtS, nxtPh); \
            loadBiasMaskE8<NW, NLAST, STG, BIAS_T>((T_IDX) + 1, bSlot, nxtS, n, tig, bBase0, carry); \
            curS = nxtS; curPh = nxtPh; \
          } \
        } else { \
          softmaxPV16_B8<CW, FIRST, 0>(vdTile3 + 3ull * V_RPOS, carry, a0, thresh0, bFold0, ovfMask, 1u); \
          wgWait0(); fenceR(carry); a0.fence(); \
          copyBiasB8<CW>(bias, carry); \
          issueQK16_B8<CW, STG>(curS, kdBase0 + KD_RSTEP, qWgAddr + 4096u, carry); \
          wgWait0(); fenceR(carry); \
          softmaxPV16_B8<CW, FIRST, 0>(vdTile3 + 2ull * V_RPOS, carry, a1, thresh1, bFold1, ovfMask, 4u); \
          wgWait0(); fenceR(carry); a1.fence(); \
          copyBiasB8<CW>(bias, carry); \
          issueQK16_B8<CW, STG>(curS, kdBase0 + 2u * KD_RSTEP, qWgAddr + 8192u, carry); \
          wgWait0(); fenceR(carry); \
          softmaxPV16_B8<CW, FIRST, 0>(vdTile3 + V_RPOS, carry, a2, thresh2, bFold2, ovfMask, 16u); \
          wgWait0(); fenceR(carry); a2.fence(); \
          copyBiasB8<CW>(bias, carry); \
          issueQK16_B8<CW, STG>(curS, kdBase0 + 3u * KD_RSTEP, qWgAddr + 12288u, carry); \
          wgWait0(); fenceR(carry); \
          if constexpr (!(HASNXT)) { if (lane == 0) barArrive(qEmpty); } \
          softmaxPV16_B8<CW, FIRST, 0>(vdTile3, carry, a3, thresh3, bFold3, ovfMask, 64u); \
          if constexpr (HASNXT) { \
            int nxtS = curS + 1; uint32_t nxtPh = curPh; if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; } \
            if constexpr (!PAIR8 && LAST == 64) { \
              wgWait0(); fenceR(carry); a3.fence(); \
              if (lane == 0) barArrive(empty + curS); \
              curS = nxtS; curPh = nxtPh; \
              barWait(full + curS, curPh); \
              loadBiasMaskE8<NW, NLAST, STG, BIAS_T>((T_IDX) + 1, bSlot, curS, n, tig, bBase0, bias); \
            } else { \
              barWait(full + nxtS, nxtPh); \
              loadBiasMaskE8<NW, NLAST, STG, BIAS_T>((T_IDX) + 1, bSlot, nxtS, n, tig, bBase0, bias); \
              wgWait0(); fenceR(carry); a3.fence(); \
              if (lane == 0) barArrive(empty + curS); \
              curS = nxtS; curPh = nxtPh; \
            } \
            copyBiasB8<NW>(bias, carry); \
            issueQK16_B8<NW, STG>(curS, kdBase0, qWgAddr, carry); \
            wgWait0(); fenceR(carry); \
          } else { \
            wgWait0(); fenceR(carry); a3.fence(); \
            if (lane == 0) barArrive(empty + curS); \
          } \
        } \
      } while (0)
      STEP4_16B8(0, true, 64, false, true, 64, false); ++u;
#pragma unroll 1
      for (int t = 1; t < tiles - 2; ++t, ++u) STEP4_16B8(t, false, 64, false, true, 64, false);
      STEP4_16B8(tiles - 2, false, 64, false, true, LAST, true); ++u;
      STEP4_16B8(tiles - 1, false, LAST, true, false, LAST, true); ++u;
#undef STEP4_16B8
      const int outRow0 = row0 + ((PAIR8 && isPair && wgU >= 2) ? 4 : 0);
      const int qOff = q0 + bSlot * BQ;
      writeOutB8<false>(p, outRow0, 0, h, qOff, warp, g, tig, a0, ovfMask, 1u);
      writeOutB8<false>(p, outRow0, 1, h, qOff, warp, g, tig, a1, ovfMask, 4u);
      writeOutB8<false>(p, outRow0, 2, h, qOff, warp, g, tig, a2, ovfMask, 16u);
      writeOutB8<false>(p, outRow0, 3, h, qOff, warp, g, tig, a3, ovfMask, 64u);
    }
  }
#endif
}

// ---- 8-bit --approx V8T=2 QWG 4x4 with E4M3 bias (TRUNK_BIAS8):
// Non-PAIR8: NST=4, QSLOTS=2 (34 KiB/stage -> 206,944 B SMEM, +33% deeper pipeline vs NST=3!)
// PAIR8:     NST=3, QSLOTS=2 (44 KiB/stage -> 202,832 B SMEM)
// Holds ALL 64x64 bias values in 8 uint32_t registers (bias8[8]), eliminating ALL 8 seedBiasHi8 ldmatrix reloads/tile!
template <int LAST, bool ROW_HEADS, bool SPLIT, bool ONE_FENCE, bool BIAS_T, bool GATHER_E8, bool PAIR8>
__global__ void __launch_bounds__(640, 1) streamRows8_4x4B8K(const __grid_constant__ Params p, const __grid_constant__ SplitTailB8 st) {
#if LF_FL90
  static_assert(!(SPLIT && PAIR8), "streamRows8_4x4B8K: SPLIT and PAIR8 are mutually exclusive");
  constexpr int D = 32, NST = PAIR8 ? 3 : 4, QSLOTS = 2;
  constexpr int K_BLK = 4 * BK * D;
  constexpr int V_BLK = 10240;
  constexpr uint32_t V_TX = 4u * 2048u;
  constexpr int KV1_OFF = 2 * BIAS8_B;
  constexpr int KV0_OFF = PAIR8 ? (2 * BIAS8_B + K_BLK + V_BLK) : (4 * BIAS8_B);
  constexpr int STG = KV0_OFF + K_BLK + V_BLK;
  constexpr int Q_TILE = 4 * BQ * D;
  constexpr int Q_QUAD = 4 * Q_TILE;
  constexpr int O_ONES = NST * STG;
  constexpr int O_Q = O_ONES + 2048;
  constexpr int O_BARS = O_Q + QSLOTS * Q_QUAD;
  constexpr int TOTAL_B = O_BARS + (2 * NST + 2 * QSLOTS) * 8;
  static_assert(TOTAL_B <= 232448, "streamRows8_4x4B8K smem");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full   = reinterpret_cast<uint64_t*>(smem + O_BARS);
  uint64_t* empty  = full + NST;
  uint64_t* qFull  = empty + NST;
  uint64_t* qEmpty = qFull + QSLOTS;
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  const int n = p.n, heads = p.heads, tiles = (n + BK - 1) / BK;
  const int qt1 = (n + BQ - 1) / BQ, rg4 = (p.rows + 3) / 4;
  const int qtp = (qt1 + 3) / 4;
  const int nQuad = qt1 - 3 * qtp;
  const int nTrip = qtp - nQuad;
  const bool p8Rem1 = ((qt1 & 3) == 1);
  const int qFullP8 = p8Rem1 ? ((qt1 - 5) >> 2) : ((qt1 - 2) >> 2);
  const int perRowP8 = qFullP8 + (p8Rem1 ? 1 : 0);
  const int perSgP8 = 2 * perRowP8 + 1, rg8 = rg4 >> 1;
  const int totalItemsP8 = rg8 * heads * perSgP8;
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 16); }
    for (int qs = 0; qs < QSLOTS; ++qs) { barInit(qFull + qs, 1); barInit(qEmpty + qs, 16); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (tid < 512) {
#pragma unroll
    for (int s = 0; s < NST; ++s) {
      reinterpret_cast<uint32_t*>(smem + s * STG + KV0_OFF + 16384)[tid] = 0x18181818u;
      if constexpr (PAIR8) {
        reinterpret_cast<uint32_t*>(smem + s * STG + KV1_OFF + 16384)[tid] = 0x18181818u;
      }
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  auto gcdInt = [](int a, int b) { while (b) { int t = a % b; a = b; b = t; } return a; };
  const int G = (int)gridDim.x;
  const int rotMode = (PAIR8 || SPLIT || nTrip == 0 || gcdInt(G, qtp) == 1) ? 0
                    : (gcdInt(G + 1, qtp) == 1) ? 1
                    : (gcdInt(G + 3, qtp) == 1) ? 3 : 5;
  auto itemAt = [&](int k, int& q0, int& row0, int& h, bool& isTrip, bool& isPair) -> bool {
    if constexpr (PAIR8) {
      const int item = (int)blockIdx.x + k * G;
      if (item >= totalItemsP8) return false;
      int sg, qi;
      if constexpr (ROW_HEADS) {
        const int hp = heads * perSgP8;
        sg = item / hp; const int rem = item - sg * hp;
        h = rem / perSgP8; qi = rem - h * perSgP8;
      } else {
        const int sp = rg8 * perSgP8;
        h = item / sp; const int rem = item - h * sp;
        sg = rem / perSgP8; qi = rem - sg * perSgP8;
      }
      if (qi < perRowP8) { isPair = false; isTrip = (p8Rem1 && qi == qFullP8); row0 = (sg << 3); q0 = (qi << 2) * BQ; }
      else if (qi < 2 * perRowP8) { const int lq = qi - perRowP8; isPair = false; isTrip = (p8Rem1 && lq == qFullP8); row0 = (sg << 3) + 4; q0 = (lq << 2) * BQ; }
      else { isPair = true; isTrip = false; row0 = (sg << 3); q0 = (qt1 - 2) * BQ; }
      return true;
    } else if constexpr (SPLIT) {
      isPair = false;
      const int c = (int)blockIdx.x;
      int grp, qTile0;
      if (k < st.qHeavy) {
        const int qIdx = k * G + c;
        if (qIdx < st.unsplitQ) { grp = qIdx / st.qtp; qTile0 = (qIdx - grp * st.qtp) * 4; }
        else {
          const int rem = qIdx - st.unsplitQ, qRem = st.qtp - 3;
          const int sg = rem / qRem;
          grp = (st.groups - st.S) + sg;
          qTile0 = (rem - sg * qRem) * 4;
        }
        isTrip = false;
      } else if (c < st.X) {
        if (k > st.K) return false;
        const int tIdx = (k - st.qHeavy) * st.X + c;
        grp = (st.groups - st.S) + (tIdx >> 2);
        qTile0 = 4 * (st.qtp - 3) + 3 * (tIdx & 3);
        isTrip = true;
      } else {
        if (k >= st.K) return false;
        const int qIdx = st.qHeavy * G + (k - st.qHeavy) * (G - st.X) + (c - st.X);
        if (qIdx < st.unsplitQ) { grp = qIdx / st.qtp; qTile0 = (qIdx - grp * st.qtp) * 4; }
        else {
          const int rem = qIdx - st.unsplitQ, qRem = st.qtp - 3;
          const int sg = rem / qRem;
          grp = (st.groups - st.S) + sg;
          qTile0 = (rem - sg * qRem) * 4;
        }
        isTrip = false;
      }
      if constexpr (ROW_HEADS) {
        const int rg = grp / heads; h = grp - rg * heads; row0 = rg * 4;
      } else {
        h = grp / rg4; const int rg = grp - h * rg4; row0 = rg * 4;
      }
      q0 = qTile0 * BQ;
      return true;
    } else {
      isPair = false;
      const int b = (rotMode == 0) ? (int)blockIdx.x : (((int)blockIdx.x + k * rotMode) % G);
      const int item = b + k * G;
      if (item >= p.items) return false;
      int qi;
      if constexpr (ROW_HEADS) {
        const int rg = item / (heads * qtp), rem = item - rg * (heads * qtp);
        h = rem / qtp; qi = rem - h * qtp; row0 = rg * 4;
      } else {
        const int hq = rg4 * qtp;
        h = item / hq; const int rem = item - h * hq, rg = rem / qtp;
        qi = rem - rg * qtp; row0 = rg * 4;
      }
      isTrip = (qi >= nQuad);
      q0 = (isTrip ? (nQuad * 4 + (qi - nQuad) * 3) : (qi * 4)) * BQ;
      return true;
    }
  };
  if (wg == 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    if ((tid & 127) == 0) {
      const bool hintQ = p.qHint >= 1, hintB = p.qHint >= 2;
      uint64_t polQ = 0, polB = 0;
      if (hintQ) asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(polQ));
      if (hintB) asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(polB));
      uint32_t u = 0;
      int q0, row0, h; bool isTrip, isPair;
      for (int k = 0; itemAt(k, q0, row0, h, isTrip, isPair); ++k) {
        const uint32_t stgBytes = PAIR8 ? (isPair ? (uint32_t)(2 * BIAS8_B + 2 * (K_BLK + V_TX)) : (uint32_t)((isTrip ? 3 : 4) * BIAS8_B + K_BLK + V_TX))
                                        : (isTrip ? (uint32_t)(3 * BIAS8_B + K_BLK + V_TX) : (uint32_t)(4 * BIAS8_B + K_BLK + V_TX));
        auto issueKV = [&](int t) {
          const int s = (int)(u % NST);
          if (u >= NST) barWait(empty + s, ((u / NST) - 1u) & 1u);
          if constexpr (PAIR8) { if (isPair && t < NST && u >= NST) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
          const uint32_t stg = su(smem) + (uint32_t)s * STG;
          barExpect(full + s, stgBytes);
          tma3(stg + KV0_OFF, &p.mg, full + s, 0, (t * 4 + h) * 128, row0 >> 2);
          if constexpr (PAIR8) { if (isPair) tma3(stg + KV1_OFF, &p.mg, full + s, 0, (t * 4 + h) * 128, (row0 >> 2) + 1); }
          auto tmaB = [&](uint32_t d, int qc) { if constexpr (BIAS_T) tma3H(hintB, polB, d, &p.mb, full + s, qc, t * BK, h); else tma3H(hintB, polB, d, &p.mb, full + s, t * BK, qc, h); };
          tmaB(stg,               q0);
          tmaB(stg + BIAS8_B,     q0 + BQ);
          if (!isPair) {
            tmaB(stg + 2 * BIAS8_B, q0 + 2 * BQ);
            if (!isTrip) tmaB(stg + 3 * BIAS8_B, q0 + 3 * BQ);
          }
          ++u;
        };
        const int tStart = (k > 0 && st.kvFirst) ? (st.kvFirst >= 2 ? 2 : 1) : 0;
        for (int t = 0; t < tStart; ++t) issueKV(t);
        const int qs = k & 1;
        const uint32_t qPh = (uint32_t)(k >> 1) & 1u;
        if (k >= QSLOTS) barWait(qEmpty + qs, qPh ^ 1u);
        const uint32_t qDst = su(smem) + O_Q + (uint32_t)qs * Q_QUAD;
        const int qC0 = p.qHp ? 0 : (h * D), qR0 = row0 + h * p.qHp;
        barExpect(qFull + qs, isTrip ? (uint32_t)(3 * Q_TILE) : (uint32_t)Q_QUAD);
        tma3H(hintQ, polQ, qDst,          &p.mq8, qFull + qs, qC0, q0,      qR0);
        tma3H(hintQ, polQ, qDst + Q_TILE, &p.mq8, qFull + qs, qC0, q0 + BQ, qR0);
        if constexpr (PAIR8) {
          if (isPair) {
            tma3H(hintQ, polQ, qDst + 2 * Q_TILE, &p.mq8, qFull + qs, qC0, q0,      qR0 + 4);
            tma3H(hintQ, polQ, qDst + 3 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + BQ, qR0 + 4);
          } else {
            tma3H(hintQ, polQ, qDst + 2 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 2 * BQ, qR0);
            if (!isTrip) tma3H(hintQ, polQ, qDst + 3 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 3 * BQ, qR0);
          }
        } else {
          tma3H(hintQ, polQ, qDst + 2 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 2 * BQ, qR0);
          if (!isTrip) tma3H(hintQ, polQ, qDst + 3 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 3 * BQ, qR0);
        }
#pragma unroll 1
        for (int t = tStart; t < tiles; ++t) issueKV(t);
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const uint32_t smBase = su(smem);
  uint32_t bBase0;
  if constexpr (BIAS_T) {
    bBase0 = smBase + (uint32_t)lane * 64u + (((uint32_t)warp ^ (((uint32_t)lane >> 1) & 3u)) << 4);
  } else {
    const int brow = warp * 16 + (lane & 15), bkb = lane >> 4, sw = (brow >> 1) & 3;
    bBase0 = smBase + (uint32_t)brow * 64u + ((uint32_t)(bkb ^ sw) << 4);
  }
  uint32_t u = 0;
  int q0, row0, h; bool isTrip, isPair;
  for (int k = 0; itemAt(k, q0, row0, h, isTrip, isPair); ++k) {
    const int qs = k & 1;
    const uint32_t qPh = (uint32_t)(k >> 1) & 1u;
    barWait(qFull + qs, qPh);
    const int wgU = __shfl_sync(~0u, wg, 0);
    if (isTrip) {
      const int tqA = (wgU < 2) ? 0 : 2, rA0 = (wgU & 1) * 2;
      const uint32_t qSlot = __shfl_sync(~0u, smBase + O_Q + (uint32_t)qs * Q_QUAD, 0);
      const uint32_t qA0Addr = qSlot + (uint32_t)tqA * Q_TILE + (uint32_t)rA0 * 2048u;
      const uint32_t qBAddr  = qSlot + Q_TILE + (uint32_t)wgU * 2048u;
      const uint32_t kBase0  = __shfl_sync(~0u, smBase + (uint32_t)KV0_OFF, 0);
      const uint32_t kdBase0 = (uint32_t)desc32(kBase0);
      constexpr uint32_t KD_RSTEP = 2048u >> 4;
      const uint32_t vBase0  = __shfl_sync(~0u, smBase + (uint32_t)(KV0_OFF + K_BLK), 0);
      constexpr uint32_t V8_RSTEP = 512u;
      PVAccB8 a0{}, a1{}, a2{};
      __half2 thresh0 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f), thresh2 = __float2half2_rn(-65504.f);
      uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, ovfMask = 0u;
      uint32_t biasA[16], carry[16], dummyB8[8];
      int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
      barWait(full + curS, curPh);
      loadBiasMaskE8<64, false, STG, BIAS_T>(0, tqA, curS, n, tig, bBase0, biasA);
#define STEP3_8B8(T_IDX, FIRST, CW, CLAST, HASNXT, NW, NLAST) do { \
        const uint64_t vdTile = desc64_2048(vBase0 + (uint32_t)curS * STG); \
        copyBiasB8<CW>(biasA, carry); \
        issueQK8_B8<CW, STG, false>(curS, kdBase0 + (uint32_t)rA0 * KD_RSTEP, qA0Addr, carry); \
        issueQK8_B8<CW, STG, false>(curS, kdBase0 + (uint32_t)(rA0 + 1) * KD_RSTEP, qA0Addr + 2048u, biasA); \
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
        fenceR(carry); \
        softmaxPV8_B8<CW, FIRST, CLAST, false, BIAS_T, false>(T_IDX, n, tig, dummyB8, carry, a0, thresh0, bFold0, ovfMask, 1u, vdTile + (uint64_t)rA0 * (V8_RSTEP >> 4), biasA); \
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
        fenceR(biasA); \
        softmaxPV8_B8<CW, FIRST, CLAST, false, BIAS_T, false>(T_IDX, n, tig, dummyB8, biasA, a1, thresh1, bFold1, ovfMask, 4u, vdTile + (uint64_t)(rA0 + 1) * (V8_RSTEP >> 4), carry); \
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
        fenceR(carry); a0.fence(); \
        loadBiasMaskE8<CW, CLAST, STG, BIAS_T>(T_IDX, 1, curS, n, tig, bBase0, carry); \
        issueQK8_B8<CW, STG, false>(curS, kdBase0 + (uint32_t)wgU * KD_RSTEP, qBAddr, carry); \
        wgWait0(); fenceR(biasA); a1.fence(); fenceR(carry); \
        if constexpr (!(HASNXT)) { if (lane == 0) barArrive(qEmpty + qs); } \
        softmaxPV8_B8<CW, FIRST, CLAST, false, BIAS_T, false>(T_IDX, n, tig, dummyB8, carry, a2, thresh2, bFold2, ovfMask, 16u, vdTile + (uint64_t)wgU * (V8_RSTEP >> 4), biasA); \
        if constexpr (HASNXT) { \
          int nxtS = curS + 1; uint32_t nxtPh = curPh; if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; } \
          barWait(full + nxtS, nxtPh); \
          loadBiasMaskE8<NW, NLAST, STG, BIAS_T>((T_IDX) + 1, tqA, nxtS, n, tig, bBase0, biasA); \
          wgWait0(); fenceR(carry); a2.fence(); \
          if (lane == 0) barArrive(empty + curS); \
          curS = nxtS; curPh = nxtPh; \
        } else { \
          wgWait0(); fenceR(carry); a2.fence(); \
          if (lane == 0) barArrive(empty + curS); \
        } \
      } while (0)
      STEP3_8B8(0, true, 64, false, true, 64, false); ++u;
#pragma unroll 1
      for (int t = 1; t < tiles - 2; ++t, ++u) STEP3_8B8(t, false, 64, false, true, 64, false);
      STEP3_8B8(tiles - 2, false, 64, false, true, LAST, true); ++u;
      STEP3_8B8(tiles - 1, false, LAST, true, false, LAST, true); ++u;
#undef STEP3_8B8
      writeOutB8<GATHER_E8>(p, row0, rA0,     h, q0 + tqA * BQ, warp, g, tig, a0, ovfMask, 1u);
      writeOutB8<GATHER_E8>(p, row0, rA0 + 1, h, q0 + tqA * BQ, warp, g, tig, a1, ovfMask, 4u);
      writeOutB8<GATHER_E8>(p, row0, wgU,     h, q0 + BQ,       warp, g, tig, a2, ovfMask, 16u);
    } else {
      const int bSlot = (PAIR8 && isPair) ? (wgU & 1) : wgU;
      const uint32_t kvOff = (PAIR8 && isPair && wgU >= 2) ? (uint32_t)KV1_OFF : (uint32_t)KV0_OFF;
      const uint32_t qWgSlot = __shfl_sync(~0u, smBase + O_Q + (uint32_t)qs * Q_QUAD + (uint32_t)wgU * Q_TILE, 0);
      const uint32_t kBase0 = __shfl_sync(~0u, smBase + kvOff, 0);
      const uint32_t kdBase0 = (uint32_t)desc32(kBase0);
      constexpr uint32_t KD_RSTEP = 2048u >> 4;
      const uint32_t vBase0 = __shfl_sync(~0u, smBase + kvOff + K_BLK, 0);
      constexpr uint32_t V8_RSTEP = 512u;
      PVAccB8 a0{}, a1{}, a2{}, a3{};
      __half2 thresh0 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
      __half2 thresh2 = __float2half2_rn(-65504.f), thresh3 = __float2half2_rn(-65504.f);
      uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, bFold3 = 0u, ovfMask = 0u;
      uint32_t bias8[8], carry[16], next[16];
      int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
      barWait(full + curS, curPh);
      loadBias8Reg<64, STG, BIAS_T>(bSlot, curS, bBase0, bias8);
      unpackBias8Reg<64, false, BIAS_T>(0, n, tig, bias8, carry);
      issueQK8_B8<64, STG, false>(curS, kdBase0, qWgSlot, carry);
      wgWait0(); fenceR(carry);
#define STEP4_8B8(T_IDX, FIRST, CW, CLAST, HASNXT, NW, NLAST) do { \
        constexpr bool OF = ONE_FENCE && !(CLAST); \
        const uint64_t vdTile = desc64_2048(vBase0 + (uint32_t)curS * STG); \
        softmaxPV8_B8<CW, FIRST, CLAST, OF, BIAS_T, true>(T_IDX, n, tig, bias8, carry, a0, thresh0, bFold0, ovfMask, 1u, vdTile, next); \
        issueQK8_B8<CW, STG, OF>(curS, kdBase0 + KD_RSTEP, qWgSlot + 2048u, next); \
        wgWait0(); fenceR(carry); fenceR(next); a0.fence(); \
        softmaxPV8_B8<CW, FIRST, CLAST, OF, BIAS_T, true>(T_IDX, n, tig, bias8, next, a1, thresh1, bFold1, ovfMask, 4u, vdTile + (uint64_t)(V8_RSTEP >> 4), carry); \
        issueQK8_B8<CW, STG, OF>(curS, kdBase0 + 2u * KD_RSTEP, qWgSlot + 4096u, carry); \
        wgWait0(); fenceR(next); fenceR(carry); a1.fence(); \
        softmaxPV8_B8<CW, FIRST, CLAST, OF, BIAS_T, true>(T_IDX, n, tig, bias8, carry, a2, thresh2, bFold2, ovfMask, 16u, vdTile + 2ull * (uint64_t)(V8_RSTEP >> 4), next); \
        issueQK8_B8<CW, STG, OF>(curS, kdBase0 + 3u * KD_RSTEP, qWgSlot + 6144u, next); \
        wgWait0(); fenceR(carry); fenceR(next); a2.fence(); \
        if constexpr (!(HASNXT)) { if (lane == 0) barArrive(qEmpty + qs); } \
        softmaxPV8_B8<CW, FIRST, CLAST, false, BIAS_T, false>(T_IDX, n, tig, bias8, next, a3, thresh3, bFold3, ovfMask, 64u, vdTile + 3ull * (uint64_t)(V8_RSTEP >> 4), carry); \
        if constexpr (HASNXT) { \
          int nxtS = curS + 1; uint32_t nxtPh = curPh; if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; } \
          barWait(full + nxtS, nxtPh); \
          loadBias8Reg<NW, STG, BIAS_T>(bSlot, nxtS, bBase0, bias8); \
          unpackBias8Reg<NW, NLAST, BIAS_T>((T_IDX) + 1, n, tig, bias8, carry); \
          issueQK8_B8<NW, STG, false>(nxtS, kdBase0, qWgSlot, carry); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(next); a3.fence(); \
          if (lane == 0) barArrive(empty + curS); \
          wgWait0(); fenceR(carry); \
          curS = nxtS; curPh = nxtPh; \
        } else { \
          wgWait0(); fenceR(next); a3.fence(); \
          if (lane == 0) barArrive(empty + curS); \
        } \
      } while (0)
      STEP4_8B8(0, true, 64, false, true, 64, false); ++u;
#pragma unroll 1
      for (int t = 1; t < tiles - 2; ++t, ++u) STEP4_8B8(t, false, 64, false, true, 64, false);
      STEP4_8B8(tiles - 2, false, 64, false, true, LAST, true); ++u;
      STEP4_8B8(tiles - 1, false, LAST, true, false, LAST, true); ++u;
#undef STEP4_8B8
      const int outRow0 = row0 + ((PAIR8 && isPair && wgU >= 2) ? 4 : 0);
      const int qOut = q0 + bSlot * BQ;
      writeOutB8<GATHER_E8>(p, outRow0, 0, h, qOut, warp, g, tig, a0, ovfMask, 1u);
      writeOutB8<GATHER_E8>(p, outRow0, 1, h, qOut, warp, g, tig, a1, ovfMask, 4u);
      writeOutB8<GATHER_E8>(p, outRow0, 2, h, qOut, warp, g, tig, a2, ovfMask, 16u);
      writeOutB8<GATHER_E8>(p, outRow0, 3, h, qOut, warp, g, tig, a3, ovfMask, 64u);
    }
  }
#endif
}

template <int LAST>
static void run16_4x4B8(const Params& p, int sms, bool useRh, cudaStream_t stream, bool usePdl) {
  static const int fl16KvFirst = getenv("AF3_FL16_KVFIRST") ? atoi(getenv("AF3_FL16_KVFIRST")) : 1;
  static const int fl16Hp = getenv("AF3_FL16_HP") ? atoi(getenv("AF3_FL16_HP")) : 1;
  static const int fl16Pair8 = getenv("AF3_FL16_PAIR8") ? atoi(getenv("AF3_FL16_PAIR8")) : 1;
  static const int fl16Pair8R1 = getenv("AF3_FL16_B8_PAIR8_R1") ? atoi(getenv("AF3_FL16_B8_PAIR8_R1")) : 1;
  static const int fl4x4Pdl = getenv("AF3_FL4X4_PDL") ? atoi(getenv("AF3_FL4X4_PDL")) : -1;
  const bool pdlUse = usePdl && (fl4x4Pdl >= 0 ? (fl4x4Pdl != 0) : (p.n < 385));
  const int qt1 = (p.n + BQ - 1) / BQ, rg4 = (p.rows + 3) / 4;
  const bool p8Rem2 = ((qt1 & 3) == 2) && qt1 >= 10;
  const bool p8Rem1 = (LAST == 32) && ((qt1 & 3) == 1) && qt1 >= 9 && (fl16Pair8R1 > 0);
  const bool usePair8 = (fl16Pair8 > 0) && (p8Rem2 || p8Rem1) && rg4 >= 2 && ((rg4 & 1) == 0);
  const int perRowP8 = p8Rem1 ? (((qt1 - 5) >> 2) + 1) : ((qt1 - 2) >> 2);
  const int grid = usePair8 ? std::min((rg4 >> 1) * p.heads * (2 * perRowP8 + 1), sms) : std::min(p.items, sms);
  SplitTailB8 st{};
  st.kvFirst = fl16KvFirst;
  st.headPair = (!usePair8 && (fl16Hp >= 2 || (fl16Hp == 1 && p.n >= 769))) ? 1 : 0;
  constexpr size_t SMEM_STD = 3 * (4 * BIAS8_B + 4 * BK * 32 * 4) + 2048 + 4 * 4 * BQ * 32 * 2 + 8 * 8;
  constexpr size_t SMEM_P8  = 2 * (2 * BIAS8_B + 8 * BK * 32 * 4) + 2048 + 4 * 4 * BQ * 32 * 2 + 6 * 8;
  auto go = [&](auto rhTag, auto btTag, auto p8Tag) {
    constexpr bool RH = decltype(rhTag)::value, BT = decltype(btTag)::value;
    constexpr int P8 = decltype(p8Tag)::value;
    constexpr size_t SM = (P8 > 0) ? SMEM_P8 : SMEM_STD;
    auto k = streamRows16_4x4B8K<LAST, RH, BT, P8>;
    static thread_local bool ready = false;
    setSmemOnceB8(k, ready, SM);
    launchPdlB8(k, dim3((unsigned)grid), dim3(640), SM, p, st, stream, pdlUse);
  };
  auto goBt = [&](auto rhTag) {
    auto goP8 = [&](auto btTag) {
      if (usePair8) {
        constexpr int P8_M = (LAST == 32) ? 2 : 1;
        go(rhTag, btTag, std::integral_constant<int, P8_M>{});
      } else {
        go(rhTag, btTag, std::integral_constant<int, 0>{});
      }
    };
    if (p.biasT) goP8(std::true_type{});
    else         goP8(std::false_type{});
  };
  if (useRh) goBt(std::true_type{}); else goBt(std::false_type{});
}

template <int LAST>
static void run8_4x4B8(const Params& p, int sms, bool useRh, bool gatherE8, cudaStream_t stream, bool usePdl) {
  static const int flSplit8 = getenv("AF3_FL_SPLIT16") ? atoi(getenv("AF3_FL_SPLIT16")) : -1;
  static const int flKvFirst = getenv("AF3_FL_KVFIRST") ? atoi(getenv("AF3_FL_KVFIRST")) : -1;
  static const int fl8Pair8 = getenv("AF3_FL8_PAIR8") ? atoi(getenv("AF3_FL8_PAIR8")) : 1;
  static const int fl8Pair8R1 = getenv("AF3_FL8_B8_PAIR8_R1") ? atoi(getenv("AF3_FL8_B8_PAIR8_R1")) : 1;
  static const int fl4x4Pdl = getenv("AF3_FL4X4_PDL") ? atoi(getenv("AF3_FL4X4_PDL")) : -1;
  const bool pdlUse = usePdl && (fl4x4Pdl >= 0 ? (fl4x4Pdl != 0) : (p.n < 385));
  const int grid0 = std::min(p.items, sms);
  const bool doSplit8 = (flSplit8 >= 0) ? (flSplit8 != 0) : true;
  SplitTailB8 st = doSplit8 ? computeSplitTailB8(p.n, p.rows, p.heads, grid0) : SplitTailB8{};
  st.kvFirst = flKvFirst >= 0 ? flKvFirst : 0;
  const int qt1 = (p.n + BQ - 1) / BQ, rg4 = (p.rows + 3) / 4;
  const bool p8Rem2 = ((qt1 & 3) == 2) && qt1 >= 10;
  const bool p8Rem1 = ((qt1 & 3) == 1) && qt1 >= 9 && (fl8Pair8R1 > 0);
  const bool usePair8 = (fl8Pair8 > 0) && !st.on && (p8Rem2 || p8Rem1) && rg4 >= 2 && ((rg4 & 1) == 0);
  const int perRowP8 = p8Rem1 ? (((qt1 - 5) >> 2) + 1) : ((qt1 - 2) >> 2);
  const int grid = usePair8 ? std::min((rg4 >> 1) * p.heads * (2 * perRowP8 + 1), sms) : grid0;
  constexpr bool CAN_1F = (LAST == 16 || LAST == 48);
  constexpr size_t SMEM_STD = 4 * (4 * BIAS8_B + 4 * BK * 32 + 10240) + 2048 + 2 * 4 * 4 * BQ * 32 + 12 * 8;
  constexpr size_t SMEM_P8  = 3 * (2 * BIAS8_B + 2 * (4 * BK * 32 + 10240)) + 2048 + 2 * 4 * 4 * BQ * 32 + 10 * 8;
  auto go = [&](auto rhTag, auto spTag, auto btTag, auto geTag, auto p8Tag) {
    constexpr bool RH = decltype(rhTag)::value, SP = decltype(spTag)::value, BT = decltype(btTag)::value;
    constexpr bool GE = decltype(geTag)::value, P8 = decltype(p8Tag)::value;
    constexpr size_t SM = P8 ? SMEM_P8 : SMEM_STD;
    auto k = streamRows8_4x4B8K<LAST, RH, SP, CAN_1F, BT, GE, P8>;
    static thread_local bool ready = false;
    setSmemOnceB8(k, ready, SM);
    launchPdlB8(k, dim3((unsigned)grid), dim3(640), SM, p, st, stream, pdlUse);
  };
  auto goInner = [&](auto rhTag, auto btTag, auto geTag) {
    if (st.on)        go(rhTag, std::true_type{},  btTag, geTag, std::false_type{});
    else if (usePair8) go(rhTag, std::false_type{}, btTag, geTag, std::true_type{});
    else              go(rhTag, std::false_type{}, btTag, geTag, std::false_type{});
  };
  auto goGe = [&](auto rhTag, auto btTag) {
    if (gatherE8) goInner(rhTag, btTag, std::true_type{});
    else          goInner(rhTag, btTag, std::false_type{});
  };
  auto goBt = [&](auto rhTag) {
    if (p.biasT) goGe(rhTag, std::true_type{});
    else         goGe(rhTag, std::false_type{});
  };
  if (useRh) goBt(std::true_type{}); else goBt(std::false_type{});
}

}  // namespace

void launchStreamRows16_4x4B8TU(const Params& p, int sms, int last, bool rowHeads,
                                cudaStream_t stream, bool usePdl) {
  if (last <= 16)      run16_4x4B8<16>(p, sms, rowHeads, stream, usePdl);
  else if (last <= 32) run16_4x4B8<32>(p, sms, rowHeads, stream, usePdl);
  else if (last <= 48) run16_4x4B8<48>(p, sms, rowHeads, stream, usePdl);
  else                 run16_4x4B8<BK>(p, sms, rowHeads, stream, usePdl);
}

void launchStreamRows8_4x4B8TU(const Params& p, int sms, int last, bool rowHeads, bool gatherE8,
                               cudaStream_t stream, bool usePdl) {
  if (last <= 16)      run8_4x4B8<16>(p, sms, rowHeads, gatherE8, stream, usePdl);
  else if (last <= 32) run8_4x4B8<32>(p, sms, rowHeads, gatherE8, stream, usePdl);
  else if (last <= 48) run8_4x4B8<48>(p, sms, rowHeads, gatherE8, stream, usePdl);
  else                 run8_4x4B8<BK>(p, sms, rowHeads, gatherE8, stream, usePdl);
}

}  // namespace fl90
