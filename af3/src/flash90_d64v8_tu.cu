// Hopper grid attention for 64-wide heads under --approx (Chai-1): four query tiles by two rows a work item, FP16 sums. It is
// flash90_4x4_tu.cu's four by four (streamRows16_4x4K, streamRows8_4x4K) at twice the head width.
//   F8 (--fp8 --approx): keys e4m3 and values e4m3 written transposed by gin256K<8,true,true>, e4m3 attention weights: a stage is four
//     bias tiles and one [2 rows][K8 | V8T] block, 48 KB for 8 unit tiles, 6 KB each; the two by two form with f16 values moves 10.
//   f16: qkvg as gin256F16K writes it, queries at the attention's scale and values at 1/32: 64 KB for 8 unit tiles, 8 KB each against 12.
#include "af2_only.h"
#if LF_AF2_ONLY_ON
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
namespace fl90 {
struct Params;
void launchStream64x4x2TU(const Params&, bool, int, cudaStream_t, bool) {
  fprintf(stderr, "fl90: D=64 4x2 attention unavailable in LF_AF2_ONLY\n");
  exit(1);
}
}  // namespace fl90
#else
#include <cuda_fp16.h>
#include <cstdint>
static __device__ __forceinline__ __half2 asH2(uint32_t u) { return *reinterpret_cast<const __half2*>(&u); }
static __device__ __forceinline__ uint32_t asU32(__half2 h) { return *reinterpret_cast<const uint32_t*>(&h); }
static __device__ __forceinline__ uint32_t ex2h2(uint32_t x) {
  uint32_t r; asm("ex2.approx.f16x2 %0, %1;\n" : "=r"(r) : "r"(x)); return r;
}
#include "flash90_kern.cuh"
#ifndef LF_FL64_4X2_ANYTAIL
#define LF_FL64_4X2_ANYTAIL 1
#endif
#if LF_FL64_SEER_H8
#include "seer_d64_h8.h"
#endif
#ifndef LF_FL64_SEER8
#define LF_FL64_SEER8 1
#endif
#include "flash90_long.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace fl90 {
namespace d64v8 {

// F8: two rows' keys, their values, then the values' ninth group of eight channels, 2^-4 (a stage's own: a descriptor's groups lie one
// stride apart). FP16: the same without it, the ones once for all stages, where the descriptor's other stride points.
#if LF_BILINEAR_QK_D32_8 != 0
template <bool F8, bool PAIR, bool SPARSE = false, bool QK32 = false> struct Lay {
  static constexpr int NST = (F8 && QK32) ? 4 : (F8 ? 3 : 2), QS = F8 ? 2 : 1, EB = F8 ? 1 : 2;
  static constexpr int KROW = BK * ((F8 && QK32) ? 32 : 64) * EB, VROW = BK * 64 * EB;
  static constexpr int KV_B = 2 * KROW + 2 * VROW, ONES_B = F8 ? 1024 : 0;
  static constexpr int KV0 = F8 ? 4 * BIAS_B + (PAIR ? ONES_B : 0) : (PAIR ? 6 : 4) * BIAS_B;
  // A CTA can switch from four bias tiles to a paired tail. Its ones are written only once.
  static constexpr int KV1 = (F8 && QK32) ? 4 * BIAS_B - KV_B : 2 * BIAS_B, STG = KV0 + KV_B + ONES_B;
  static_assert(!F8 || !PAIR || (KV1 >= 2 * BIAS_B && KV1 + KV_B >= 4 * BIAS_B && KV1 + KV_B + ONES_B <= KV0),
                "paired KV must clear two bias tiles and its ones must clear four");
  static constexpr int Q_TILE = 2 * BQ * ((F8 && QK32) ? 32 : 64) * EB, Q_SLOT = 4 * Q_TILE;
  static constexpr int O_ONES = NST * STG, O_Q = O_ONES + (F8 ? 0 : 2048), O_BARS = O_Q + QS * Q_SLOT;
  static constexpr int BYTES = O_BARS + 2 * (NST + QS) * 8 + (SPARSE ? QS * 4 : 0);
};
static_assert(Lay<true, true>::BYTES <= 232448 && Lay<false, true>::BYTES <= 232448 &&
              Lay<true, true, true>::BYTES <= 232448 && Lay<true, true, false, true>::BYTES <= 232448 &&
              Lay<true, true, true, true>::BYTES <= 232448, "flash90 D=64 four by two smem");
#else
template <bool F8, bool PAIR, bool SPARSE = false> struct Lay {
  static constexpr int NST = F8 ? 3 : 2, QS = F8 ? 2 : 1, EB = F8 ? 1 : 2;
  static constexpr int KROW = BK * 64 * EB, KV_B = 4 * KROW, ONES_B = F8 ? 1024 : 0;
  static constexpr int KV0 = F8 ? 4 * BIAS_B + (PAIR ? ONES_B : 0) : (PAIR ? 6 : 4) * BIAS_B, KV1 = 2 * BIAS_B, STG = KV0 + KV_B + ONES_B;
  static constexpr int Q_TILE = 2 * BQ * 64 * EB, Q_SLOT = 4 * Q_TILE;
  static constexpr int O_ONES = NST * STG, O_Q = O_ONES + (F8 ? 0 : 2048), O_BARS = O_Q + QS * Q_SLOT;
  static constexpr int BYTES = O_BARS + 2 * (NST + QS) * 8 + (SPARSE ? QS * 4 : 0);
};
static_assert(Lay<true, true>::BYTES <= 232448 && Lay<false, true>::BYTES <= 232448 &&
              Lay<true, true, true>::BYTES <= 232448, "flash90 D=64 four by two smem");
#endif

#if LF_FL90
struct Acc {                               // (64 channels and the weights' sum, FP16: columns 64 to 71 all read the ones)
  uint32_t o[16] = {}, l[2] = {};
  FL90_DEVI void fence() { fenceR(o); fenceR(l); }
  FL90_DEVI void scaleH2(uint32_t c0u, uint32_t c1u) {
#pragma unroll
    for (int et = 0; et < 8; ++et) {
      o[2 * et]     = asU32(__hmul2(asH2(o[2 * et]), asH2(c0u)));
      o[2 * et + 1] = asU32(__hmul2(asH2(o[2 * et + 1]), asH2(c1u)));
    }
    l[0] = asU32(__hmul2(asH2(l[0]), asH2(c0u)));
    l[1] = asU32(__hmul2(asH2(l[1]), asH2(c1u)));
  }
#ifndef LF_FL64_PV8_E5
#define LF_FL64_PV8_E5 1  // E5M2 attention weights (WARP #1103d) for Chai-1 D=64 8a2 (PV8_SLACK 2 -> 12)
#endif
  FL90_DEVI void mma(const uint32_t* a, uint64_t b) {
#if LF_FL64_PV8_E5
    asm volatile("wgmma.mma_async.sync.aligned.m64n72k32.f16.e5m2.e4m3 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17}, {%18,%19,%20,%21}, %22, 1, 1, 1;\n"
                 : "+r"(o[0]), "+r"(o[1]), "+r"(o[2]), "+r"(o[3]), "+r"(o[4]), "+r"(o[5]), "+r"(o[6]), "+r"(o[7]),
                   "+r"(o[8]), "+r"(o[9]), "+r"(o[10]), "+r"(o[11]), "+r"(o[12]), "+r"(o[13]), "+r"(o[14]), "+r"(o[15]),
                   "+r"(l[0]), "+r"(l[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
#else
    asm volatile("wgmma.mma_async.sync.aligned.m64n72k32.f16.e4m3.e4m3 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17}, {%18,%19,%20,%21}, %22, 1, 1, 1;\n"
                 : "+r"(o[0]), "+r"(o[1]), "+r"(o[2]), "+r"(o[3]), "+r"(o[4]), "+r"(o[5]), "+r"(o[6]), "+r"(o[7]),
                   "+r"(o[8]), "+r"(o[9]), "+r"(o[10]), "+r"(o[11]), "+r"(o[12]), "+r"(o[13]), "+r"(o[14]), "+r"(o[15]),
                   "+r"(l[0]), "+r"(l[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
#endif
  }
  FL90_DEVI void mma16(const uint32_t* a, uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n72k16.f16.f16.f16 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17}, {%18,%19,%20,%21}, %22, 1, 1, 1, 1;\n"
                 : "+r"(o[0]), "+r"(o[1]), "+r"(o[2]), "+r"(o[3]), "+r"(o[4]), "+r"(o[5]), "+r"(o[6]), "+r"(o[7]),
                   "+r"(o[8]), "+r"(o[9]), "+r"(o[10]), "+r"(o[11]), "+r"(o[12]), "+r"(o[13]), "+r"(o[14]), "+r"(o[15]),
                   "+r"(l[0]), "+r"(l[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
// f16 values [64 keys][64], 128B swizzled, read transposed: their eight groups of channels within a row, the ninth where the leading
// stride points, at the ones
FL90_DEVI uint64_t descV16(uint32_t v, uint32_t ones) {
  return (uint64_t)((v >> 4) & 0x3fffu) | ((uint64_t)(((ones - v) >> 4) & 0x3fffu) << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
// 64B-swizzled rows whose eight-row groups lie 1,024 B apart: two rows' transposed values share a block, 512 B of each in turn
FL90_DEVI uint64_t desc64_1024(uint32_t a) { return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)2 << 62); }
// For d = score - c, the linear e4m3 code 64 + 8*d zeroes d = -8, -9, -10
// (2^(1+d) has codes 4, 2, 1). Add three exponent steps to put those
// weights in the normal range. The common factor of eight cancels in O/l.
// Reduce the lazy peak margin by three too, keeping 88 + 8*2.5 = 108 (weight 96).
constexpr float PV8_SLACK = LF_FL64_PV8_E5 ? 12.f : 2.f;   // plus 0.5 below 1024
constexpr float PV8_MAXC  = LF_FL64_PV8_E5 ? 2034.f : 2038.f;
FL90_DEVI uint32_t foldB(uint32_t c) {
  constexpr uint32_t m = LF_FL64_PV8_E5 ? 0x80048004u : 0x80088008u;
  constexpr uint32_t a = LF_FL64_PV8_E5 ? 0x00200020u : 0x00580058u;
  uint32_t b; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(b) : "r"(c), "r"(m), "r"(a)); return b;
}
FL90_DEVI uint32_t code8(uint32_t s, uint32_t b) {
  constexpr uint32_t m = LF_FL64_PV8_E5 ? 0x00040004u : 0x00080008u;
  uint32_t r; asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(s), "r"(m), "r"(b)); return r;
}
FL90_DEVI uint32_t prmtEven(uint32_t a, uint32_t b) {
  uint32_t r; asm("prmt.b32 %0, %1, %2, 0x6420;" : "=r"(r) : "r"(a), "r"(b)); return r;
}
template <int N, bool IS_LAST>
FL90_DEVI void loadBias(uint32_t b0, int t, int n, int tig, uint32_t (&B)[16]) {
  uint32_t r4[4];
#pragma unroll
  for (int c = 0; c < N / 16; ++c) {
    uint32_t a = b0;
    if (c) asm volatile("xor.b32 %0, %1, %2;" : "=r"(a) : "r"(b0), "r"(32 * c));
    ldsm4x(r4, a); B[4 * c] = r4[0]; B[4 * c + 1] = r4[1]; B[4 * c + 2] = r4[2]; B[4 * c + 3] = r4[3];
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
template <bool F8, int N, bool QK32 = false>
FL90_DEVI void issueQK(uint32_t qA, uint32_t kA, uint32_t (&S)[16]) {      // S += Q K^T, 64 channels (or 32 when QK32)
  fenceR(S); wgFence();
  if constexpr (!F8) {
    const uint64_t q0 = desc128(qA), k0 = desc128(kA);
    constexpr int NC = QK32 ? 2 : 4;
#pragma unroll
    for (int c = 0; c < NC; ++c) {
      const uint64_t q = q0 + 2ull * c, k = k0 + 2ull * c;
      if constexpr (N == 16) { mmaSTail_SS(S, q, k); }
      else if constexpr (N == 32) { mmaSHalf_SS(S, q, k); }
      else if constexpr (N == 48) { mmaS48_SS(S, q, k); }
      else { mmaS_SS(S, q, k); }
    }
    wgCommit();
    return;
  }
#if LF_BILINEAR_QK_D32_8 != 0
  const uint64_t q0 = QK32 ? desc32(qA) : desc64(qA), k0 = QK32 ? desc32(kA) : desc64(kA);
#else
  const uint64_t q0 = desc64(qA), k0 = desc64(kA);
#endif
  if constexpr (QK32) {
    if constexpr (N == 16)      { mmaS8Tail_SS(S, q0, k0); }
    else if constexpr (N == 32) { mmaS8Half_SS(S, q0, k0); }
    else if constexpr (N == 48) { mmaS8_48_SS(S, q0, k0); }
    else                        { mmaS8_SS(S, q0, k0); }
  } else {
    if constexpr (N == 16)      { mmaS8Tail_SS(S, q0, k0); mmaS8Tail_SS(S, q0 + 2ull, k0 + 2ull); }
    else if constexpr (N == 32) { mmaS8Half_SS(S, q0, k0); mmaS8Half_SS(S, q0 + 2ull, k0 + 2ull); }
    else if constexpr (N == 48) { mmaS8_48_SS(S, q0, k0);  mmaS8_48_SS(S, q0 + 2ull, k0 + 2ull); }
    else                        { mmaS8_SS(S, q0, k0);     mmaS8_SS(S, q0 + 2ull, k0 + 2ull); }
  }
  wgCommit();
}
// softmaxPV8_4x4's folded exponentials and running peak (flash90_4x4_tu.cu), over the wider product
template <int N, bool IS_FIRST>
FL90_DEVI void softmaxPV(uint32_t (&S)[16], Acc& acc, __half2& threshold, uint32_t& bFold, uint32_t& ovfMask, uint32_t ovfBitLo, uint64_t vd) {
  __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
  for (int nb = 1; nb < N / 8; ++nb) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
  if (IS_FIRST || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
    __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
    both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
    both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
    const __half2 kLow = __float2half2_rn(-1025.f);
    __half2 cOld = kLow;
    if constexpr (!IS_FIRST) { cOld = h2floor(__hsub2(threshold, __float2half2_rn(PV8_SLACK))); both = __hmax2_nan(both, cOld); }
    const float2 nf = __half22float2(both);
    if ((nf.x != -INFINITY) && !(nf.x >= -1024.f && nf.x <= PV8_MAXC)) ovfMask |= ovfBitLo;
    if ((nf.y != -INFINITY) && !(nf.y >= -1024.f && nf.y <= PV8_MAXC)) ovfMask |= (ovfBitLo << 1);
    const __half2 cNew = __floats2half2_rn((nf.x <= 1024.f) ? ceilf(nf.x) : (2.f * ceilf(0.5f * nf.x)),
                                           (nf.y <= 1024.f) ? ceilf(nf.y) : (2.f * ceilf(0.5f * nf.y)));
    if constexpr (!IS_FIRST) {
      uint32_t sc;
      asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc)
          : "r"(asU32(__hsub2(__hmax2(cOld, kLow), __hmax2(cNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
      asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
      const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
      acc.scaleH2(asU32(__low2half2(sch)), asU32(__high2half2(sch)));
    }
    const __half2 limit = __hadd2(cNew, __float2half2_rn(PV8_SLACK));
    threshold = __hfma2(__hlt2(limit, __float2half2_rn(1024.f)), __float2half2_rn(0.5f), limit);
    bFold = foldB(asU32(__hmax2(cNew, kLow)));
  }
  const uint32_t b0 = asU32(__low2half2(asH2(bFold))), b1 = asU32(__high2half2(asH2(bFold)));
  acc.fence();
  uint32_t w[8];
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    w[2 * c] = c < N / 16 ? prmtEven(code8(S[4 * c], b0), code8(S[4 * c + 2], b0)) : 0u;
    w[2 * c + 1] = c < N / 16 ? prmtEven(code8(S[4 * c + 1], b1), code8(S[4 * c + 3], b1)) : 0u;
  }
  fenceR(w); wgFence();
  acc.mma(w, vd);
  if constexpr (N >= 48) acc.mma(w + 4, vd + 2ull);
  wgCommit();
}
// softmaxPV_4x4_vd's (flash90_4x4_tu.cu, --approx): f16 weights
FL90_DEVI uint32_t foldA64(uint32_t s, uint32_t b) {
  uint32_t r, q;
  asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(s), "r"(0x00400040u), "r"(b));
  asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(q) : "r"(r));
  return q;
}
template <int N, bool IS_FIRST>
FL90_DEVI void softmaxPV16(uint32_t (&S)[16], Acc& acc, __half2& threshold, uint32_t& bFold, uint32_t& ovfMask, uint32_t ovfBitLo, uint64_t vd) {
  __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
  for (int nb = 1; nb < N / 8; ++nb) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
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
  const uint32_t b0 = asU32(__low2half2(asH2(bFold))), b1 = asU32(__high2half2(asH2(bFold)));
  acc.fence();
#pragma unroll
  for (int kk = 0; kk < N / 16; ++kk) {
    S[4 * kk] = foldA64(S[4 * kk], b0); S[4 * kk + 2] = foldA64(S[4 * kk + 2], b0);
    S[4 * kk + 1] = foldA64(S[4 * kk + 1], b1); S[4 * kk + 3] = foldA64(S[4 * kk + 3], b1);
    asm volatile("" : "+r"(S[4 * kk]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
    wgFence();
    acc.mma16(S + 4 * kk, vd + (uint64_t)kk * (128ull - (128ull << 16)));      // (16 keys on, 2 KB, and as much nearer to the ones)
  }
  wgCommit();
}
FL90_DEVI uint32_t expCarry(uint32_t h2) { return (h2 & 0x7c007c00u) + 0x04000400u; }
FL90_DEVI uint2 lanes4(int tig, uint32_t w0, uint32_t w1) {          // (flash90_4x4_tu.cu's lanes4x4)
  const uint32_t r = __shfl_xor_sync(0xffffffffu, (tig & 2) ? w0 : w1, 2);
  const uint32_t a = (tig & 2) ? r : w0, b = (tig & 2) ? w1 : r;
  const uint32_t s = __shfl_xor_sync(0xffffffffu, (tig & 1) ? ((a & 0xffffu) | (b << 16)) : ((a >> 16) | (b & 0xffff0000u)), 1);
  return (tig & 1) ? make_uint2((s & 0xffffu) | (a & 0xffff0000u), (s >> 16) | (b & 0xffff0000u))
                   : make_uint2((a & 0xffffu) | (s << 16), (b & 0xffffu) | (s & 0xffff0000u));
}
FL90_DEVI float gate16f(float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.03125f * v)); return fmaf(0.5f, th, 0.5f); }
FL90_DEVI float2 e4pair(uint32_t u16) {
  uint32_t h2; asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"((uint16_t)u16)); return __half22float2(asH2(h2));
}
FL90_DEVI void lanes4w(int tig, uint32_t (&r)[4]) {                  // (lanes4x4w)
  const uint32_t s01 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[0] : r[1], 1), s23 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[2] : r[3], 1);
  const uint32_t p0 = (tig & 1) ? s01 : r[0], p1 = (tig & 1) ? r[1] : s01, q0 = (tig & 1) ? s23 : r[2], q1 = (tig & 1) ? r[3] : s23;
  const uint32_t u0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p0 : q0, 2), u1 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p1 : q1, 2);
  if (tig & 2) { r[0] = u0; r[1] = u1; r[2] = q0; r[3] = q1; } else { r[0] = p0; r[1] = p1; r[2] = u0; r[3] = u1; }
}
FL90_DEVI float gate1f(float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); }
#if LF_BILINEAR_QK_D32_8 != 0
template <bool F8, bool QK32 = false>
#else
template <bool F8>
#endif
FL90_DEVI void writeOut(const Params& p, int row, int h, int qOff, int warp, int g, int tig, const Acc& acc, uint32_t ovfMask, uint32_t ovfBitLo) {
  const bool live = row < p.rows;
  const size_t W8 = (size_t)p.heads * 64;
  uint32_t bad = 0u;
#pragma unroll
  for (int side = 0; side < 2; ++side) {
    const int i = qOff + warp * 16 + side * 8 + g;
    const bool on = live && i < p.n;
    const float inv = 1.f / __low2float(asH2(acc.l[side])), num = inv * p.e8Sc;
    uint32_t mx = acc.l[side];
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const size_t col = (size_t)h * 64 + hf * 32 + tig * 8;
      if constexpr (!F8) {                 // (bf16 out through the f16 gates of qkvg's last quarter)
        uint32_t gw[4] = {0u, 0u, 0u, 0u}, r[4];
        if (on) {
          const uint4 v = *reinterpret_cast<const uint4*>(reinterpret_cast<const half*>(p.gate8) + ((size_t)row * p.n + i) * 4 * W8 + 3 * W8 + col);
          gw[0] = v.x; gw[1] = v.y; gw[2] = v.z; gw[3] = v.w;
        }
        lanes4w(tig, gw);
#pragma unroll
        for (int et = 0; et < 4; ++et) {
          const uint32_t ov = acc.o[2 * (4 * hf + et) + side];
          mx = h2MaxNanAbs(mx, ov);
          const float2 fv = __half22float2(asH2(ov)), gv = __half22float2(asH2(gw[et]));
          const __nv_bfloat162 b = __floats2bfloat162_rn(fv.x * inv * gate1f(gv.x), fv.y * inv * gate1f(gv.y));
          r[et] = *reinterpret_cast<const uint32_t*>(&b);
        }
        lanes4w(tig, r);
        if (on) *reinterpret_cast<uint4*>(reinterpret_cast<half*>(p.out) + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + col) = make_uint4(r[0], r[1], r[2], r[3]);
        continue;
      }
      uint2 gw = make_uint2(0u, 0u);
#if LF_BILINEAR_QK_D32_8 != 0
      if (on) {
        if constexpr (F8 && QK32) {
          gw = *reinterpret_cast<const uint2*>(p.gate8 + ((size_t)row * p.n + i) * (3u * W8 / 2u) + (W8 / 2u) + col);
        } else {
          gw = *reinterpret_cast<const uint2*>(p.gate8 + ((size_t)row * p.n + i) * 2 * W8 + W8 + col);
        }
      }
#else
      if (on) gw = *reinterpret_cast<const uint2*>(p.gate8 + ((size_t)row * p.n + i) * 2 * W8 + W8 + col);
#endif
      gw = lanes4(tig, gw.x, gw.y);
      uint32_t e[4];
#pragma unroll
      for (int et = 0; et < 4; ++et) {
        const uint32_t ov = acc.o[2 * (4 * hf + et) + side];
        mx = h2MaxNanAbs(mx, ov);
        const float2 fv = __half22float2(asH2(ov));
        const uint32_t gh = (et & 2) ? gw.y : gw.x;
        const float2 gv = e4pair((et & 1) ? (gh >> 16) : (gh & 0xffffu));
        uint16_t q;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(q) : "f"(fv.x * num * gate16f(gv.x)), "f"(fv.y * num * gate16f(gv.y)));
        e[et] = q;
      }
      const uint2 out2 = lanes4(tig, e[0] | (e[1] << 16), e[2] | (e[3] << 16));
      if (on) *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + col) = out2;
    }
    if (on) {
      bad |= expCarry(mx);
      if (!isfinite(inv) || (ovfMask & (side ? (ovfBitLo << 1) : ovfBitLo))) bad |= 0x80008000u;
    }
  }
  if ((bad & 0x80008000u) && p.pvOvf) { atomicExch(p.pvOvf, 1u); }
}
#endif

// The work items of a head and a pair of rows: every four query tiles, then three (the fourth warpgroup idle), and - PAIR, where a
// remainder of one or two tiles is left - two query tiles by two pairs of rows.
struct Items {
  int quads, trip, per, sg, total;
};
__host__ __device__ inline Items itemsOf(int n, int rows, int heads, bool pair) {
  Items it;
  const int qt = (n + BQ - 1) / BQ, rem = qt & 3, rg = (rows + 1) / 2;
  it.trip = (rem == 3 || rem == 1) ? 1 : 0;
  it.quads = (rem == 1 ? qt - 5 : qt - rem) / 4;
  const int row = it.quads + it.trip;
  it.per = pair ? 2 * row + 1 : row;
  it.sg = pair ? (rg + 1) / 2 : rg;
  it.total = it.sg * heads * it.per;
  return it;
}

#if LF_BILINEAR_QK_D32_ANY
template <bool F8, int LAST, bool PAIR, bool SPARSE = false, bool QK32 = false>
#else
template <bool F8, int LAST, bool PAIR, bool SPARSE = false>
#endif
__global__ void __launch_bounds__(640, 1) stream64x4x2K(const __grid_constant__ Params p) {
#if LF_FL90
#if !LF_BILINEAR_QK_D32_ANY
  constexpr bool QK32 = false;
#endif
#if LF_BILINEAR_QK_D32_8 != 0
  using L = Lay<F8, PAIR, SPARSE, QK32>;
#else
  using L = Lay<F8, PAIR, SPARSE>;
#endif
  constexpr int NST = L::NST, QS = L::QS, KROW = L::KROW, KV_B = L::KV_B, Q_TILE = L::Q_TILE, Q_SLOT = L::Q_SLOT;
  constexpr int KV0 = L::KV0, KV1 = L::KV1, STG = L::STG, O_Q = L::O_Q, O_BARS = L::O_BARS;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + O_BARS);
  uint64_t *empty = full + NST, *qFull = empty + NST, *qEmpty = qFull + QS;
  uint32_t* spMeta = reinterpret_cast<uint32_t*>(qEmpty + QS);
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  const int n = p.n, heads = p.heads, tiles = (n + BK - 1) / BK;
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 16); }
    for (int s = 0; s < QS; ++s) { barInit(qFull + s, 1); barInit(qEmpty + s, 16); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if constexpr (!F8) {
    if (tid < 512) reinterpret_cast<uint32_t*>(smem + L::O_ONES)[tid] = asU32(__float2half2_rn(1.f / p.outSc));
  } else if (tid < L::ONES_B / 4) {
#ifndef LF_FLASH64_V8T_LONG
#define LF_FLASH64_V8T_LONG 0
#endif
    const uint32_t ones8 = (LF_FLASH64_V8T_LONG && n > 2047) ? 0x10101010u : 0x18181818u;
#pragma unroll
    for (int s = 0; s < NST; ++s) {
      reinterpret_cast<uint32_t*>(smem + s * STG + KV0 + KV_B)[tid] = ones8;
      if constexpr (PAIR) { reinterpret_cast<uint32_t*>(smem + s * STG + KV1 + KV_B)[tid] = ones8; }
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  const Items it = itemsOf(n, p.rows, heads, PAIR);
  const int G = (int)gridDim.x, qt = (n + BQ - 1) / BQ;
  // (kind: 4 or 3 query tiles by a pair of rows, 2 query tiles by two pairs)
  auto itemAt = [&](int k, int& q0, int& row0, int& h, int& kind) -> bool {
    const int item = (int)blockIdx.x + k * G;
    if (item >= it.total) return false;
    const unsigned grp = (unsigned)item / (unsigned)it.per;
    int qi = item - (int)grp * it.per;
    const int sg = (int)(grp / (unsigned)heads); h = (int)grp - sg * heads;
    if constexpr (PAIR) {
      const int row = it.quads + it.trip;
      row0 = 4 * sg;
      if (qi == 2 * row) { kind = 2; q0 = (qt - 2) * BQ; return true; }
      if (qi >= row) { qi -= row; row0 += 2; }
    } else row0 = 2 * sg;
    kind = qi < it.quads ? 4 : 3;
    q0 = 4 * qi * BQ;
    return true;
  };
  auto getItemMask = [&](int q0, int row0, int h, int kind) -> uint64_t {
#if LF_FL_SP_PASSES != 0 && LF_FL_SP_SEER != 0 && LF_FL64_SEER8 != 0
    if constexpr (!SPARSE) { return ~0ull; }
#if LF_FL64_SEER_H8
    return seer_d64::decodePack8ItemMask(p.spBuf, n, p.rows, heads, tiles, q0, row0, h, kind, PAIR);
#else
    const uint32_t* buf = p.spBuf;
    const uint64_t fullM = (tiles >= 64) ? ~0ull : ((1ull << tiles) - 1ull);
    if (!buf || heads != 4 || tiles > 64 || (unsigned)row0 >= (unsigned)p.rows ||
        (unsigned)h >= 4u || buf[0] != 6u || buf[2] != (uint32_t)tiles ||
        buf[3] != 4u || buf[5] != (uint32_t)p.rows) return fullM;
    const uint32_t g4 = (uint32_t)(row0 >> 2);
    const uint32_t slot = (PAIR && kind == 2) ? 32u
        : ((((uint32_t)((row0 >> 1) & 1)) << 4) | (uint32_t)(q0 >> 8));
    const uint64_t* m64 = reinterpret_cast<const uint64_t*>(buf + 16);
    uint64_t m = m64[(((size_t)g4 * 4u + (size_t)h) << 6) + (size_t)slot];
    m &= fullM;
    if ((n & 63) != 0) m |= (1ull << (tiles - 1));
    if (__popcll(m) < 3) m = (m | 7ull) & fullM;
    return m;
#endif
#else
    (void)q0; (void)row0; (void)h; (void)kind;
    return ~0ull;
#endif
  };
  if (wg == 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    if ((tid & 127) == 0) {
      uint32_t u = 0;
      int q0, row0, h, kind;
      for (int k = 0; itemAt(k, q0, row0, h, kind); ++k) {
        const uint32_t bytes = kind == 2 ? (uint32_t)(2 * BIAS_B + 2 * KV_B) : (uint32_t)(kind * BIAS_B + KV_B);
        auto stage = [&](int t) {
          const int s = (int)(u % NST);
          if (u >= NST) barWait(empty + s, ((u / NST) - 1u) & 1u);
          const uint32_t st = su(smem) + (uint32_t)s * STG;
          barExpect(full + s, bytes);
          auto kv = [&](uint32_t d, int row) {
#if LF_BILINEAR_QK_D32_8 != 0
            if constexpr (F8) { tma3(d, &p.mg, full + s, 0, (t * heads + h) * (QK32 ? 96 : 128), row >> 1); }
#else
            if constexpr (F8) tma3(d, &p.mg, full + s, 0, (t * heads + h) * 128, row >> 1);
#endif
            else {
              tma3(d, &p.mq, full + s, (heads + h) * 64, t * BK, row);
              tma3(d + 2 * KROW, &p.mq, full + s, (2 * heads + h) * 64, t * BK, row);
            }
          };
          kv(st + KV0, row0);
          if constexpr (PAIR) { if (kind == 2) kv(st + KV1, row0 + 2); }
          tma3(st, &p.mb, full + s, t * BK, q0, h);
          tma3(st + BIAS_B, &p.mb, full + s, t * BK, q0 + BQ, h);
          if (kind > 2) tma3(st + 2 * BIAS_B, &p.mb, full + s, t * BK, q0 + 2 * BQ, h);
          if (kind > 3) tma3(st + 3 * BIAS_B, &p.mb, full + s, t * BK, q0 + 3 * BQ, h);
          ++u;
        };
        const int qs = QS == 2 ? k & 1 : 0; const uint32_t qPh = (uint32_t)(QS == 2 ? k >> 1 : k) & 1u;
        if (k >= QS) barWait(qEmpty + qs, qPh ^ 1u);
        uint64_t spRem = 0ull;
        if constexpr (SPARSE) {
          spRem = getItemMask(q0, row0, h, kind);
          *reinterpret_cast<volatile uint32_t*>(spMeta + qs) = (uint32_t)__popcll(spRem);
          __threadfence_block();
        }
        const uint32_t qd = su(smem) + O_Q + (uint32_t)qs * Q_SLOT;
        barExpect(qFull + qs, (uint32_t)((kind == 3 ? 3 : 4) * Q_TILE));
#if LF_BILINEAR_QK_D32_8 != 0
        constexpr int Q_HSTR = (F8 && QK32) ? 32 : 64;
        tma3(qd, F8 ? &p.mq8 : &p.mq, qFull + qs, h * Q_HSTR, q0, row0);
        tma3(qd + Q_TILE, F8 ? &p.mq8 : &p.mq, qFull + qs, h * Q_HSTR, q0 + BQ, row0);
        const bool two = PAIR && kind == 2;
        if (kind != 2 || two) tma3(qd + 2 * Q_TILE, F8 ? &p.mq8 : &p.mq, qFull + qs, h * Q_HSTR, two ? q0 : q0 + 2 * BQ, two ? row0 + 2 : row0);
        if (kind != 3) tma3(qd + 3 * Q_TILE, F8 ? &p.mq8 : &p.mq, qFull + qs, h * Q_HSTR, two ? q0 + BQ : q0 + 3 * BQ, two ? row0 + 2 : row0);
#else
        tma3(qd, F8 ? &p.mq8 : &p.mq, qFull + qs, h * 64, q0, row0);
        tma3(qd + Q_TILE, F8 ? &p.mq8 : &p.mq, qFull + qs, h * 64, q0 + BQ, row0);
        const bool two = PAIR && kind == 2;
        if (kind != 2 || two) tma3(qd + 2 * Q_TILE, F8 ? &p.mq8 : &p.mq, qFull + qs, h * 64, two ? q0 : q0 + 2 * BQ, two ? row0 + 2 : row0);
        if (kind != 3) tma3(qd + 3 * Q_TILE, F8 ? &p.mq8 : &p.mq, qFull + qs, h * 64, two ? q0 + BQ : q0 + 3 * BQ, two ? row0 + 2 : row0);
#endif
        if constexpr (SPARSE) {
#pragma unroll 1
          while (spRem) {
            const int t = __ffsll((long long)spRem) - 1;
            spRem &= spRem - 1ull;
            stage(t);
          }
        } else {
#pragma unroll 1
          for (int t = 0; t < tiles; ++t) stage(t);
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const int wgU = __shfl_sync(~0u, wg, 0);
  const uint32_t smBase = __shfl_sync(~0u, su(smem), 0);
  const int brow = warp * 16 + (lane & 15), bkb = lane >> 4;
  const uint32_t bLane = smBase + (uint32_t)brow * 128u + (((uint32_t)bkb ^ ((uint32_t)brow & 7u)) << 4);
  const uint32_t onesA = smBase + (uint32_t)L::O_ONES;
  uint32_t u = 0;
  int q0, row0, h, kind;
  for (int k = 0; itemAt(k, q0, row0, h, kind); ++k) {
    const int qs = QS == 2 ? k & 1 : 0; const uint32_t qPh = (uint32_t)(QS == 2 ? k >> 1 : k) & 1u;
    barWait(qFull + qs, qPh);
    const int nAct = SPARSE ? (int)(*reinterpret_cast<volatile uint32_t*>(spMeta + qs)) : tiles;
    if (kind == 3 && wg == 3) {
#pragma unroll 1
      for (int t = 0; t < nAct; ++t, ++u) {
        const int s = (int)(u % NST);
        barWait(full + s, (u / NST) & 1u);
        __syncwarp(); if (lane == 0) barArrive(empty + s);
      }
      if (lane == 0) barArrive(qEmpty + qs);
      continue;
    }
    const bool two = PAIR && kind == 2;
    const int tq = two ? (wgU & 1) : wgU;
    const uint32_t kv = smBase + ((two && wgU >= 2) ? (uint32_t)KV1 : (uint32_t)KV0);
    const uint32_t kA = kv, vA = kv + 2 * KROW;
    const uint32_t qA = smBase + O_Q + (uint32_t)qs * Q_SLOT + (uint32_t)wgU * Q_TILE;
    const uint32_t bA = bLane + (uint32_t)tq * BIAS_B;
    Acc a0{}, a1{};
    __half2 th0 = __float2half2_rn(-65504.f), th1 = __float2half2_rn(-65504.f);
    uint32_t bf0 = 0u, bf1 = 0u, ovf = 0u, carry[16], next[16];
    int s = (int)(u % NST); uint32_t ph = (u / NST) & 1u;
    auto step = [&](int t, auto firstTag, auto nTag, auto lastTag, auto moreTag, auto nwTag, auto nwLastTag) {
      constexpr int N = decltype(nTag)::value, NW = decltype(nwTag)::value;
      constexpr bool FIRST = decltype(firstTag)::value, CLAST = decltype(lastTag)::value, MORE = decltype(moreTag)::value;
      const uint32_t so = (uint32_t)s * STG;
      if constexpr (F8) softmaxPV<N, FIRST>(carry, a0, th0, bf0, ovf, 1u, desc64_1024(vA + so));
      else softmaxPV16<N, FIRST>(carry, a0, th0, bf0, ovf, 1u, descV16(vA + so, onesA));
      loadBias<N, CLAST>(bA + so, t, n, tig, next);
      issueQK<F8, N, QK32>(qA + (uint32_t)KROW, kA + so + KROW, next);
      wgWait0(); fenceR(next); a0.fence();
      if constexpr (!MORE) { __syncwarp(); if (lane == 0) barArrive(qEmpty + qs); }
      if constexpr (F8) softmaxPV<N, FIRST>(next, a1, th1, bf1, ovf, 4u, desc64_1024(vA + so) + (512ull >> 4));
      else softmaxPV16<N, FIRST>(next, a1, th1, bf1, ovf, 4u, descV16(vA + so + KROW, onesA));
      if constexpr (MORE) {
        int ns = s + 1; uint32_t nph = ph; if (ns == NST) { ns = 0; nph ^= 1u; }
        barWait(full + ns, nph);
        const uint32_t no = (uint32_t)ns * STG;
        loadBias<NW, decltype(nwLastTag)::value>(bA + no, t + 1, n, tig, carry);
        issueQK<F8, NW, QK32>(qA, kA + no, carry);
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        a1.fence();
        readsDone(); if (lane == 0) barArrive(empty + s);
        wgWait0(); fenceR(carry);
        s = ns; ph = nph;
      } else {
        wgWait0(); a1.fence();
        readsDone(); if (lane == 0) barArrive(empty + s);
      }
    };
    using T = std::true_type; using F = std::false_type;
    using I64 = std::integral_constant<int, 64>;
    barWait(full + s, ph);
    loadBias<64, false>(bA + (uint32_t)s * STG, 0, n, tig, carry);
    issueQK<F8, 64, QK32>(qA, kA + (uint32_t)s * STG, carry);
    wgWait0(); fenceR(carry);
    step(0, T{}, I64{}, F{}, T{}, I64{}, F{});
#pragma unroll 1
    for (int t = 1; t < nAct - 2; ++t) step(t, F{}, I64{}, F{}, T{}, I64{}, F{});
    // LAST=0 shares one form across lengths. The preceding step issues
    // QK for the last tile, so it needs the same width as the final PV.
    auto finish = [&](auto width) {
      step(tiles - 2, F{}, I64{}, F{}, T{}, width, T{});
      step(tiles - 1, F{}, width, T{}, F{}, width, T{});
    };
    if constexpr (LAST != 0) {
      finish(std::integral_constant<int, LAST>{});
    } else {
      const int last = (n - 1) % BK + 1;
      if (last <= 16)      finish(std::integral_constant<int, 16>{});
      else if (last <= 32) finish(std::integral_constant<int, 32>{});
      else if (last <= 48) finish(std::integral_constant<int, 48>{});
      else                 finish(I64{});
    }
    u += nAct;
    const int outRow = row0 + ((two && wgU >= 2) ? 2 : 0), qOut = q0 + tq * BQ;
#if LF_BILINEAR_QK_D32_8 != 0
    writeOut<F8, QK32>(p, outRow, h, qOut, warp, g, tig, a0, ovf, 1u);
    writeOut<F8, QK32>(p, outRow + 1, h, qOut, warp, g, tig, a1, ovf, 4u);
#else
    writeOut<F8>(p, outRow, h, qOut, warp, g, tig, a0, ovf, 1u);
    writeOut<F8>(p, outRow + 1, h, qOut, warp, g, tig, a1, ovf, 4u);
#endif
  }
#else
  if (threadIdx.x == 0) __trap();
#endif
}

#if LF_BILINEAR_QK_D32_ANY
template <bool F8, int LAST, bool PAIR, bool SPARSE = false, bool QK32 = false>
static void launchOne(const Params& p, int sms, cudaStream_t stream, bool usePdl) {
  auto kernel = stream64x4x2K<F8, LAST, PAIR, SPARSE, QK32>;
#if LF_BILINEAR_QK_D32_8 != 0
  constexpr size_t SM = Lay<F8, PAIR, SPARSE, QK32>::BYTES;
#else
  constexpr size_t SM = Lay<F8, PAIR, SPARSE>::BYTES;
#endif
#else
template <bool F8, int LAST, bool PAIR, bool SPARSE = false>
static void launchOne(const Params& p, int sms, cudaStream_t stream, bool usePdl) {
  auto kernel = stream64x4x2K<F8, LAST, PAIR, SPARSE>;
  constexpr size_t SM = Lay<F8, PAIR, SPARSE>::BYTES;
#endif
  auto check = [](cudaError_t e, const char* what) {
    if (e != cudaSuccess) { fprintf(stderr, "flash90_d64v8: %s failed: %s\n", what, cudaGetErrorString(e)); exit(1); }
  };
  static thread_local bool ready = false;
  if (!ready) { check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SM), "cudaFuncSetAttribute"); ready = true; }
  const unsigned grid = (unsigned)std::min(itemsOf(p.n, p.rows, p.heads, PAIR).total, sms);
  if (usePdl) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(grid); cfg.blockDim = dim3(640); cfg.dynamicSmemBytes = SM; cfg.stream = stream;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at; cfg.numAttrs = 1;
    check(cudaLaunchKernelEx(&cfg, kernel, p), "cudaLaunchKernelEx");
  } else kernel<<<grid, 640, SM, stream>>>(p);
}

template <bool F8, int LAST, bool PAIR>
static void launch(const Params& p, int sms, cudaStream_t stream, bool usePdl) {
#if LF_FL_SP_PASSES != 0 && LF_FL_SP_SEER != 0 && LF_FL64_SEER8 != 0
  if constexpr (F8) {
    if (p.spPrebuilt && p.spBuf) {
#if LF_BILINEAR_QK_D32_ANY
      // flash90.cuh skips launchD64Pack8JointSelector when qk32Attn is true, so sparse + qk32 is unreachable.
      if (p.qk32) {
        fprintf(stderr, "flash90_d64v8: unreachable sparse + qk32 (n=%d)\n", p.n);
        exit(1);
      }
#endif
      launchOne<true, LAST, PAIR, true>(p, sms, stream, usePdl);
      return;
    }
  }
#endif
#if LF_BILINEAR_QK_D32_ANY
  if (p.qk32) {
    if constexpr (F8) {
      launchOne<true, LAST, PAIR, false, true>(p, sms, stream, usePdl);
      return;
    } else {
      // flash90.cuh never sets p.qk32 on the f16 d64v8 path.
      fprintf(stderr, "flash90_d64v8: unreachable f16 qk32 (n=%d)\n", p.n);
      exit(1);
    }
  }
#endif
  launchOne<F8, LAST, PAIR, false>(p, sms, stream, usePdl);
}
}  // namespace d64v8

void launchStream64x4x2TU(const Params& p, bool f8, int sms, cudaStream_t stream, bool usePdl) {
  const int rem = ((p.n + BQ - 1) / BQ) & 3;
  auto go = [&](auto lTag) {
    constexpr int L = decltype(lTag)::value;
    auto by = [&](auto fTag) {
      constexpr bool F = decltype(fTag)::value;
      if (rem == 1 || rem == 2) d64v8::launch<F, L, true>(p, sms, stream, usePdl);
      else d64v8::launch<F, L, false>(p, sms, stream, usePdl);
    };
    if (f8) {
      by(std::true_type{});
    } else {
#if LF_FLASH64_4X2
      by(std::false_type{});
#else
      // d64f16VScale() always returns 1.f when LF_FLASH64_4X2 == 0, so flash90.cuh never calls f8=false.
      fprintf(stderr, "flash90_d64v8: f16 4x2 requires LF_FLASH64_4X2=1 (n=%d)\n", p.n);
      exit(1);
#endif
    }
  };
#if LF_FL64_4X2_ANYTAIL
  go(std::integral_constant<int, 0>{});
#else
  const int last = (p.n - 1) % BK + 1;
  if (last <= 16) go(std::integral_constant<int, 16>{});
  else if (last <= 32) go(std::integral_constant<int, 32>{});
  else if (last <= 48) go(std::integral_constant<int, 48>{});
  else go(std::integral_constant<int, 64>{});
#endif
}
}  // namespace fl90
#endif
