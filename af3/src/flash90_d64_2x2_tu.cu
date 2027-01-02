// Hopper grid attention for 64-wide heads (Chai-1, all four precision/approx modes):
// 2Q x 2R dynamic unified grid (zero static paired/odd straggler CTAs), RS-mode Q in registers,
// full wgmma wait_group 1 QK(t+1)/PV(t) ping-pong overlap, 4-stage (8-bit) / 3-stage (16-bit) TMA ring
// with separate O_Q and O_G SMEM slots (zero inter-item cold-start stall: producer prefetches Q(k+1) and
// K/V/B(k+1) concurrently with item k's writeOut epilogue), TMA-prefetched gate overlapped behind the final
// two key tiles, and coalesced uint4 (16B) global stores. Same exact arithmetic as mixedStream64 (unscaled
// FP16 V; FP32 O + ex2h2 for default, FP16 O + ex2h2Fold192s/foldBHacc for --approx).
#include "af2_only.h"
#if LF_AF2_ONLY_ON
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
namespace fl90 {
struct Params;
void launchStream64x2x2TU(const Params&, bool, bool, int, cudaStream_t, bool) {
  fprintf(stderr, "fl90: D=64 2x2 attention unavailable in LF_AF2_ONLY\n");
  exit(1);
}
}  // namespace fl90
#else
#include <cuda_fp16.h>
#include <cstdint>
__device__ __forceinline__ __half2 asH2(uint32_t u) { return *reinterpret_cast<const __half2*>(&u); }
__device__ __forceinline__ uint32_t asU32(__half2 h) { return *reinterpret_cast<const uint32_t*>(&h); }
__device__ __forceinline__ uint32_t ex2h2(uint32_t x) {
  uint32_t r; asm("ex2.approx.f16x2 %0, %1;\n" : "=r"(r) : "r"(x)); return r;
}
#include "flash90_kern.cuh"
#include "chai_gin256_flags.h"
#ifndef LF_FL64_2X2_ANYTAIL
#define LF_FL64_2X2_ANYTAIL 1
#endif
#if LF_FL64_SEER_H8
#include "seer_d64_h8.h"
#endif
#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace fl90 {
namespace d64_2x2 {

// F8=true  (8-bit):  NST=4 x 40 KiB = 160 KiB + 2 KiB ONES + 16 KiB Q + 16 KiB G/Y = 194 KiB <= 232,448 B.
// F8=false (16-bit): NST=3 x 48 KiB = 144 KiB + 2 KiB ONES + 32 KiB Q + 32 KiB G   = 210 KiB <= 232,448 B.
// F8=false, QBYTES:  NST=4 x 48 KiB = 192 KiB + 2 KiB ONES + 16 KiB Q + 16 KiB G   = 226 KiB <= 232,448 B.
#if LF_CHAI_GIN256_HACC && LF_CHAI_GIN256_QBYTES
template <bool F8, bool QK32 = false, bool QBYTES = false> struct Lay {
  static constexpr int NST = (F8 || QK32 || QBYTES) ? 4 : 3;
  static constexpr int KROW = BK * ((!F8 && QK32) ? 32 : 64) * (F8 ? 1 : 2);
  static constexpr int QROW = BK * ((!F8 && QK32) ? 32 : 64) * ((F8 || QBYTES) ? 1 : 2);
  static constexpr int VROW = BK * 64 * 2;
  static constexpr int G_ROW = BK * 64 * ((F8 || QBYTES) ? 1 : 2);
  static constexpr int KV_B = 2 * KROW + 2 * VROW;       // 24 KiB (F8 or F16+QK32) or 32 KiB (F16)
  static constexpr int STG = 2 * BIAS_B + KV_B;          // 40 KiB (F8 or F16+QK32) or 48 KiB (F16)
  static constexpr int Q_TILE = 2 * QROW;                // 8 KiB (F8, F16+QK32, or F16+QBYTES) or 16 KiB (F16)
  static constexpr int Q_SLOT = 2 * Q_TILE;              // 16 KiB or 32 KiB
  static constexpr int G_TILE = 2 * G_ROW;               // 8 KiB (F8 or F16+QBYTES) or 16 KiB (F16)
  static constexpr int G_SLOT = 2 * G_TILE;              // 16 KiB or 32 KiB
  static constexpr int O_ONES = NST * STG;
  static constexpr int O_Q = O_ONES + 2048;
  static constexpr int O_G = O_Q + Q_SLOT;
  static constexpr int O_BARS = O_G + G_SLOT;
  static constexpr int BYTES = O_BARS + (2 * NST + 4) * 8 + 64;
};
static_assert(Lay<true>::BYTES <= 232448 && Lay<false>::BYTES <= 232448 && Lay<false, true>::BYTES <= 232448 && Lay<false, false, true>::BYTES <= 232448, "flash90 D=64 2x2 smem");
#else
template <bool F8, bool QK32 = false> struct Lay {
  static constexpr int NST = (F8 || QK32) ? 4 : 3;
  static constexpr int KROW = BK * ((!F8 && QK32) ? 32 : 64) * (F8 ? 1 : 2);
  static constexpr int VROW = BK * 64 * 2;
  static constexpr int G_ROW = BK * 64 * (F8 ? 1 : 2);
  static constexpr int KV_B = 2 * KROW + 2 * VROW;       // 24 KiB (F8 or F16+QK32) or 32 KiB (F16)
  static constexpr int STG = 2 * BIAS_B + KV_B;          // 40 KiB (F8 or F16+QK32) or 48 KiB (F16)
  static constexpr int Q_TILE = 2 * KROW;                // 8 KiB (F8 or F16+QK32) or 16 KiB (F16)
  static constexpr int Q_SLOT = 2 * Q_TILE;              // 16 KiB (F8 or F16+QK32) or 32 KiB (F16)
  static constexpr int G_TILE = 2 * G_ROW;               // 8 KiB (F8) or 16 KiB (F16)
  static constexpr int G_SLOT = 2 * G_TILE;              // 16 KiB (F8) or 32 KiB (F16)
  static constexpr int O_ONES = NST * STG;
  static constexpr int O_Q = O_ONES + 2048;
  static constexpr int O_G = O_Q + Q_SLOT;
  static constexpr int O_BARS = O_G + G_SLOT;
  static constexpr int BYTES = O_BARS + (2 * NST + 4) * 8 + 64;
};
static_assert(Lay<true>::BYTES <= 232448 && Lay<false>::BYTES <= 232448 && Lay<false, true>::BYTES <= 232448, "flash90 D=64 2x2 smem");
#endif

#if LF_FL90
struct AccH {
  uint32_t o[16] = {}, l[2] = {};
  FL90_DEVI void fence() { fenceH16(o); fenceH2(l); }
  FL90_DEVI void scaleH2(uint32_t c0u, uint32_t c1u) {
#pragma unroll
    for (int et = 0; et < 8; ++et) {
      o[2 * et]     = asU32(__hmul2(asH2(o[2 * et]), asH2(c0u)));
      o[2 * et + 1] = asU32(__hmul2(asH2(o[2 * et + 1]), asH2(c1u)));
    }
    l[0] = asU32(__hmul2(asH2(l[0]), asH2(c0u)));
    l[1] = asU32(__hmul2(asH2(l[1]), asH2(c1u)));
  }
  FL90_DEVI void mma(const uint32_t* a, uint64_t b) { mmaOL64H(l, o, a, b); }
};

struct AccF {
  float o[32] = {}, l[4] = {};
  FL90_DEVI void fence() { fenceF(o); fenceF(l); }
  FL90_DEVI void scaleF(float c0, float c1) {
#pragma unroll
    for (int et = 0; et < 8; ++et) {
      o[4 * et] *= c0; o[4 * et + 1] *= c0; o[4 * et + 2] *= c1; o[4 * et + 3] *= c1;
    }
    l[0] *= c0; l[1] *= c0; l[2] *= c1; l[3] *= c1;
  }
  FL90_DEVI void mma(const uint32_t* a, uint64_t b) { mmaOL64(l, o, a, b); }
};

FL90_DEVI uint64_t descV16(uint32_t v, uint32_t ones) {
  return (uint64_t)((v >> 4) & 0x3fffu) | ((uint64_t)(((ones - v) >> 4) & 0x3fffu) << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}

template <int N, bool IS_LAST>
FL90_DEVI void loadBias(uint32_t b0, int t, int n, int tig, uint32_t (&B)[16]) {
  uint32_t r4[4];
#pragma unroll
  for (int c = 0; c < N / 16; ++c) {
    uint32_t a = b0;
    if (c) asm volatile("xor.b32 %0, %1, %2;" : "=r"(a) : "r"(b0), "r"(32 * c));
    ldsm4x(r4, a);
    B[4 * c] = r4[0]; B[4 * c + 1] = r4[1]; B[4 * c + 2] = r4[2]; B[4 * c + 3] = r4[3];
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
FL90_DEVI void issueQK_RS(const uint32_t (&qa)[(F8 || QK32) ? 2 : 4][4], uint32_t kA, uint32_t (&S)[16]) {
  fenceR(S); wgFence();
  if constexpr (!F8) {
    const uint64_t k0 = QK32 ? desc64(kA) : desc128(kA);
    constexpr int NC = QK32 ? 2 : 4;
#pragma unroll
    for (int c = 0; c < NC; ++c) {
      const uint64_t k = k0 + 2ull * c;
      if constexpr (N == 16) { mmaSTail(reinterpret_cast<uint32_t(&)[4]>(S), qa[c], k); }
      else if constexpr (N == 32) { mmaSHalf(reinterpret_cast<uint32_t(&)[8]>(S), qa[c], k); }
      else if constexpr (N == 48) { mmaS48(reinterpret_cast<uint32_t(&)[12]>(S), qa[c], k); }
      else { mmaS(S, qa[c], k); }
    }
  } else {
    const uint64_t k0 = desc64(kA);
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const uint64_t k = k0 + 2ull * c;
      if constexpr (N == 16) mmaS8Tail(reinterpret_cast<uint32_t(&)[4]>(S), qa[c], k);
      else if constexpr (N == 32) mmaS8Half(reinterpret_cast<uint32_t(&)[8]>(S), qa[c], k);
      else if constexpr (N == 48) mmaS8_48(reinterpret_cast<uint32_t(&)[12]>(S), qa[c], k);
      else mmaS8(S, qa[c], k);
    }
  }
  wgCommit();
}

template <int N, bool IS_FIRST>
FL90_DEVI void softmaxPV_HACCQ(uint32_t (&S)[16], AccH& acc, __half2& peaks, __half2& threshold, uint32_t& bFold, uint32_t& ovfMask, uint64_t vd) {
  __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
  for (int nb = 1; nb < N / 8; ++nb) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
  if (IS_FIRST || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
    __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
    both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
    both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
    const __half2 kOff = __float2half2_rn(4.0f), kLow = __float2half2_rn(HACC_PEAK_NONE);
    __half2 cOld = kLow;
    if constexpr (!IS_FIRST) { cOld = peaks; both = __hmax2_nan(both, cOld); }
    const float2 nf = __half22float2(both);
    if ((nf.x != -INFINITY) && !(nf.x >= HACC_PEAK_LO && nf.x <= HACC_PEAK_HI)) ovfMask |= 1u;
    if ((nf.y != -INFINITY) && !(nf.y >= HACC_PEAK_LO && nf.y <= HACC_PEAK_HI)) ovfMask |= 2u;
    const __half2 cNew = __floats2half2_rn(ceilf(nf.x), ceilf(nf.y));
    if constexpr (!IS_FIRST) {
      uint32_t sc;
      asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc)
          : "r"(asU32(__hsub2(__hmax2(cOld, kLow), __hmax2(cNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
      asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
      const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
      acc.scaleH2(asU32(__low2half2(sch)), asU32(__high2half2(sch)));
    }
    threshold = __hadd2(cNew, kOff);
    bFold = foldBHacc(asU32(__hmax2(cNew, kLow)));
    peaks = cNew;
  }
  const uint32_t b0 = asU32(__low2half2(asH2(bFold))), b1 = asU32(__high2half2(asH2(bFold)));
  acc.fence();
#pragma unroll
  for (int kk = 0; kk < N / 16; ++kk) {
    S[4 * kk + 0] = ex2h2Fold192s(S[4 * kk + 0], b0);
    S[4 * kk + 2] = ex2h2Fold192s(S[4 * kk + 2], b0);
    S[4 * kk + 1] = ex2h2Fold192s(S[4 * kk + 1], b1);
    S[4 * kk + 3] = ex2h2Fold192s(S[4 * kk + 3], b1);
    asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
    wgFence();
    acc.mma(S + 4 * kk, vd + (uint64_t)kk * (128ull - (128ull << 16)));
  }
  wgCommit();
}

template <int N, bool IS_FIRST>
FL90_DEVI void softmaxPV_EXACT(uint32_t (&S)[16], AccF& acc, __half2& peaks, __half2& threshold, uint64_t vd) {
  __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
  for (int nb = 1; nb < N / 8; ++nb) { x0 = __hmax2(x0, asH2(S[2 * nb])); x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
  if (IS_FIRST || __any_sync(~0u, __hgt2_mask(x0, __low2half2(threshold)) | __hgt2_mask(x1, __high2half2(threshold)))) {
    __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
    both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
    both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
    if constexpr (!IS_FIRST) both = __hmax2(both, peaks);
    const float2 nf = __half22float2(both);
    if constexpr (!IS_FIRST) {
      const float2 of = __half22float2(peaks);
      acc.scaleF(exp2f(of.x - nf.x), exp2f(of.y - nf.y));
    }
    threshold = __halves2half2(__float2half_rd(nf.x + 8.f), __float2half_rd(nf.y + 8.f));
    peaks = both;
  }
  const __half2 p0 = __low2half2(peaks), p1 = __high2half2(peaks);
  acc.fence();
#pragma unroll
  for (int kk = 0; kk < N / 16; ++kk) {
    S[4 * kk + 0] = ex2h2(asU32(__hsub2(asH2(S[4 * kk + 0]), p0)));
    S[4 * kk + 2] = ex2h2(asU32(__hsub2(asH2(S[4 * kk + 2]), p0)));
    S[4 * kk + 1] = ex2h2(asU32(__hsub2(asH2(S[4 * kk + 1]), p1)));
    S[4 * kk + 3] = ex2h2(asU32(__hsub2(asH2(S[4 * kk + 3]), p1)));
    asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
    wgFence();
    acc.mma(S + 4 * kk, vd + (uint64_t)kk * (128ull - (128ull << 16)));
  }
  wgCommit();
}

FL90_DEVI uint32_t expCarry(uint32_t h2) { return (h2 & 0x7c007c00u) + 0x04000400u; }
FL90_DEVI void lanes4w(int tig, uint32_t (&r)[4]) {
  const uint32_t s01 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[0] : r[1], 1), s23 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[2] : r[3], 1);
  const uint32_t p0 = (tig & 1) ? s01 : r[0], p1 = (tig & 1) ? r[1] : s01, q0 = (tig & 1) ? s23 : r[2], q1 = (tig & 1) ? r[3] : s23;
  const uint32_t u0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p0 : q0, 2), u1 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p1 : q1, 2);
  if (tig & 2) { r[0] = u0; r[1] = u1; r[2] = q0; r[3] = q1; } else { r[0] = p0; r[1] = p1; r[2] = u0; r[3] = u1; }
}
FL90_DEVI float gate16f(float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.03125f * v)); return fmaf(0.5f, th, 0.5f); }
FL90_DEVI float gate1f(float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); }
FL90_DEVI float2 e4pair(uint32_t u16) {
  uint32_t h2; asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"((uint16_t)u16)); return __half22float2(asH2(h2));
}
#endif

#ifndef LF_FL64_2X2_ROT
#define LF_FL64_2X2_ROT 1
#endif
#ifndef LF_FL64_GATE16_SWZ
#define LF_FL64_GATE16_SWZ 1
#endif
// Dense 16-bit half-accumulator experiment. Start QK(t+1) before the
// reduction and exponentials for t. Keep the other schedules intact.
#ifndef LF_FL64_EARLY_QK
#define LF_FL64_EARLY_QK 0
#endif

#if LF_CHAI_GIN256_HACC && LF_CHAI_GIN256_QBYTES
#if LF_BILINEAR_QK_D32 != 0
template <bool F8, bool HACCQ, int LAST, bool ROT = false, bool SPARSE = false, bool QK32 = false, bool QBYTES = false>
#else
template <bool F8, bool HACCQ, int LAST, bool ROT = false, bool SPARSE = false, bool QBYTES = false>
#endif
#else
#if LF_BILINEAR_QK_D32 != 0
template <bool F8, bool HACCQ, int LAST, bool ROT = false, bool SPARSE = false, bool QK32 = false>
#else
template <bool F8, bool HACCQ, int LAST, bool ROT = false, bool SPARSE = false>
#endif
#endif
__global__ void __launch_bounds__(640, 1) stream64x2x2K(const __grid_constant__ Params p) {
#if LF_FL90
#if LF_BILINEAR_QK_D32 == 0
  constexpr bool QK32 = false;
#endif
#if LF_CHAI_GIN256_HACC && LF_CHAI_GIN256_QBYTES
  using L = Lay<F8, QK32, QBYTES>;
  constexpr int QROW = L::QROW;
#else
  constexpr bool QBYTES = false;
  using L = Lay<F8, QK32>;
  constexpr int QROW = L::KROW;
#endif
  constexpr int NST = L::NST, KROW = L::KROW, VROW = L::VROW, G_ROW = L::G_ROW, KV_B = L::KV_B;
  constexpr int Q_TILE = L::Q_TILE, G_TILE = L::G_TILE, STG = L::STG, O_Q = L::O_Q, O_G = L::O_G, O_BARS = L::O_BARS;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t *full = reinterpret_cast<uint64_t*>(smem + O_BARS), *empty = full + NST;
  uint64_t *qFull = empty + NST, *qEmpty = qFull + 1, *gFull = qEmpty + 1, *gEmpty = gFull + 1;
  uint32_t *spMeta = reinterpret_cast<uint32_t*>(gEmpty + 1);
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  const int n = p.n, heads = p.heads, tiles = (n + BK - 1) / BK;
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 16); }
    barInit(qFull, 1); barInit(qEmpty, 16);
    barInit(gFull, 1); barInit(gEmpty, 16);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (tid < 512) reinterpret_cast<uint32_t*>(smem + L::O_ONES)[tid] = 0x3C003C00u;
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();

  const int qt = (n + BQ - 1) / BQ, nq = (qt + 1) / 2, rg = (p.rows + 1) / 2;
  const int total = rg * heads * nq, G = (int)gridDim.x;
#if LF_FL64_SEER_H8
  constexpr bool DYN_T = SPARSE;
  const bool dynOn = DYN_T && (p.spTicket != nullptr);
  int dynItem = 0;
  auto itemAt = [&](int k, int& q0, int& row0, int& h, int& kind) -> bool {
    const int item = dynOn ? dynItem : ((int)blockIdx.x + k * G);
    return seer_d64::itemCoords(item, total, nq, heads, qt, ROT, q0, row0, h, kind);
  };
  auto getItemMask = [&](int q0, int row0, int h, int kind) -> uint64_t {
    if constexpr (!SPARSE) { return ~0ull; }
    return seer_d64::decodeItemMask(p.spBuf, n, p.rows, heads, tiles, qt, q0, row0, h, kind,
                                    LF_FL64_SEER_JOINT != 0);
  };
#else
  auto itemAt = [&](int k, int& q0, int& row0, int& h, int& kind) -> bool {
    const int item = (int)blockIdx.x + k * G;
    if (item >= total) return false;
    const int grp = item / nq;
    const int sg = grp / heads; h = grp - sg * heads;
    int qi = item - grp * nq;
    if constexpr (ROT) qi = (qi + sg) % nq;
    row0 = 2 * sg; q0 = 2 * qi * BQ;
    kind = min(2, qt - 2 * qi);
    return true;
  };
  auto getItemMask = [&](int q0, int row0, int h, int kind) -> uint64_t {
    if constexpr (!SPARSE) { return ~0ull; }
    const uint32_t* buf = p.spBuf;
    const int qt0 = q0 >> 6;
    const uint64_t fullM = (tiles >= 64) ? ~0ull : ((1ull << tiles) - 1ull);
    if (!buf || heads != 4 || tiles > 64 || (unsigned)row0 >= (unsigned)p.rows ||
        (unsigned)h >= 4u || (unsigned)qt0 >= (unsigned)tiles ||
#if LF_FL64_SEER_JOINT != 0
        (buf[0] != 3u && buf[0] != 5u) ||
#else
        buf[0] != 3u ||
#endif
        buf[2] != (uint32_t)tiles || buf[3] != 4u ||
        (buf[5] == 0u ? (p.rows != n) : (buf[5] != (uint32_t)p.rows))) return fullM;
    const uint32_t g = (uint32_t)(row0 >> 2);
    const uint64_t* m64 = reinterpret_cast<const uint64_t*>(buf + 16);
#if LF_FL64_SEER_JOINT != 0
    if (buf[0] == 5u) {
      const uint32_t sub = (uint32_t)((row0 >> 1) & 1);
      const uint32_t qi = (uint32_t)(qt0 >> 1);
      uint64_t m = m64[(((g * 4u + (uint32_t)h) << 6) + (sub << 5) + qi)];
      m &= fullM;
      if ((n & 63) != 0) m |= (1ull << (tiles - 1));
      if (__popcll(m) < 3) m = (m | 7ull) & fullM;
      return m;
    }
#endif
    const uint32_t spDiag = buf[1];
    const uint64_t* base = m64 + (((g * 4u + (uint32_t)h) << 6) + (uint32_t)qt0);
    uint64_t m = base[0];
    if (kind > 1 && qt0 + 1 < qt) m |= base[1];
    if (spDiag & 2u) {
      const int rt = ((int)buf[4] + row0) >> 6;
      if (rt < tiles) m |= (1ull << rt);
      if (spDiag & 8u) { if (rt > 0) m |= (1ull << (rt - 1)); if (rt + 1 < tiles) m |= (1ull << (rt + 1)); }
      // Odd chunk starts can put the second row in the next tile.
      const int rtLast = ((int)buf[4] + min(p.rows, row0 + 2) - 1) >> 6;
      if (rtLast < tiles) m |= (1ull << rtLast);
      if ((spDiag & 8u) && rtLast + 1 < tiles) m |= (1ull << (rtLast + 1));
    }
    m &= fullM;
    if ((n & 63) != 0) m |= (1ull << (tiles - 1));
    if (__popcll(m) < 3) m = (m | 7ull) & fullM;
    return m;
  };
#endif

  if (wg == 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    if ((tid & 127) == 0) {
      int s = 0; uint32_t ph = 0u; bool wrapped = false;
      int q0, row0, h, kind;
      const int W = heads * 64;
#if LF_FL64_SEER_H8
      auto prodNext = [&](int k) -> bool {
        if constexpr (DYN_T) {
          if (dynOn) {
            const uint32_t claimed = atomicAdd(p.spTicket, 1u);
            if (total > 0 && claimed < (uint32_t)total) {
              dynItem = (int)claimed;
              return itemAt(k, q0, row0, h, kind);
            }
            if (k >= 1) barWait(qEmpty, (uint32_t)(k - 1) & 1u);
            *reinterpret_cast<volatile uint32_t*>(spMeta + 1) = seer_d64::DYN_SENTINEL;
            __threadfence_block();
            barExpect(qFull, 0u);
            return false;
          }
        }
        return itemAt(k, q0, row0, h, kind);
      };
      for (int k = 0; prodNext(k); ++k) {
#else
      for (int k = 0; itemAt(k, q0, row0, h, kind); ++k) {
#endif
        if (k >= 1) barWait(qEmpty, (uint32_t)(k - 1) & 1u);
        uint64_t spRem = 0ull;
        int nAct = tiles;
        if constexpr (SPARSE) {
          spRem = getItemMask(q0, row0, h, kind);
          nAct = (int)__popcll(spRem);
          *reinterpret_cast<volatile uint32_t*>(spMeta) = (uint32_t)nAct;
#if LF_FL64_SEER_H8
          if constexpr (DYN_T) {
            if (dynOn) { *reinterpret_cast<volatile uint32_t*>(spMeta + 1) = (uint32_t)dynItem; }
          }
#endif
          __threadfence_block();
        }
        const uint32_t qd = su(smem) + O_Q, gd = su(smem) + O_G;
        barExpect(qFull, (uint32_t)(kind * Q_TILE));
        if constexpr (!F8 && QK32) {
          tma3(qd, &p.mq, qFull, h * 32, q0, row0);
          if (kind > 1) tma3(qd + Q_TILE, &p.mq, qFull, h * 32, q0 + BQ, row0);
        } else {
          tma3(qd, (F8 || QBYTES) ? &p.mq8 : &p.mq, qFull, h * 64, q0, row0);
          if (kind > 1) tma3(qd + Q_TILE, (F8 || QBYTES) ? &p.mq8 : &p.mq, qFull, h * 64, q0 + BQ, row0);
        }
        const uint32_t bytes = (uint32_t)(kind * BIAS_B + KV_B);
        const int gPrefetchT = max(0, nAct - 2);
        auto issueTile = [&](int t, int ti) {
          if (wrapped) barWait(empty + s, ph ^ 1u);
          const uint32_t st = su(smem) + (uint32_t)s * STG;
          barExpect(full + s, bytes);
          if constexpr (F8) {
            tma3(st + 2 * BIAS_B, &p.mk8, full + s, 2 * W + h * 64, t * BK, row0);
            tma3(st + 2 * BIAS_B + 2 * KROW, &p.mq, full + s, 2 * W + h * 64, t * BK, row0);
          } else if constexpr (QK32) {
            tma3(st + 2 * BIAS_B, &p.mq, full + s, 128 + h * 32, t * BK, row0);
            tma3(st + 2 * BIAS_B + 2 * KROW, &p.mk8, full + s, 256 + h * 64, t * BK, row0);
          } else {
            tma3(st + 2 * BIAS_B, &p.mq, full + s, W + h * 64, t * BK, row0);
            tma3(st + 2 * BIAS_B + 2 * KROW, &p.mq, full + s, 2 * W + h * 64, t * BK, row0);
          }
          tma3(st, &p.mb, full + s, t * BK, q0, h);
          if (kind > 1) tma3(st + BIAS_B, &p.mb, full + s, t * BK, q0 + BQ, h);
          if (++s == NST) { s = 0; ph ^= 1u; wrapped = true; }
          if (ti == gPrefetchT) {
            if (k >= 1) barWait(gEmpty, (uint32_t)(k - 1) & 1u);
            barExpect(gFull, (uint32_t)(kind * G_TILE));
            if constexpr (!F8 && QK32) {
              const auto* gm = LF_FL64_GATE16_SWZ ? &p.mk8 : &p.mg;
              tma3(gd, gm, gFull, 512 + h * 64, q0, row0);
              if (kind > 1) tma3(gd + G_TILE, gm, gFull, 512 + h * 64, q0 + BQ, row0);
            } else {
              const int gOff = (F8 || QBYTES) ? (6 * W + h * 64) : (3 * W + h * 64);
              // The f16 Q and G maps differ only in swizzle. O_G is also 1024-byte aligned.
              const auto* gm = (LF_FL64_GATE16_SWZ && !F8 && !QBYTES) ? &p.mq : &p.mg;
              tma3(gd, gm, gFull, gOff, q0, row0);
              if (kind > 1) tma3(gd + G_TILE, gm, gFull, gOff, q0 + BQ, row0);
            }
          }
        };
        if constexpr (SPARSE) {
          int ti = 0;
#pragma unroll 1
          while (spRem) {
            const int t = __ffsll((long long)spRem) - 1;
            spRem &= spRem - 1ull;
            issueTile(t, ti);
            ++ti;
          }
        } else {
#pragma unroll 1
          for (int t = 0; t < tiles; ++t) { issueTile(t, t); }
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const int wgU = __shfl_sync(~0u, wg, 0);
  const int wq = wgU >> 1, wr = wgU & 1;
  const uint32_t smBase = __shfl_sync(~0u, su(smem), 0), onesA = smBase + (uint32_t)L::O_ONES;
  const int brow = warp * 16 + (lane & 15), bkb = lane >> 4;
  const uint32_t bLane = smBase + (uint32_t)brow * 128u + (((uint32_t)bkb ^ ((uint32_t)brow & 7u)) << 4);
  const float qs = p.scale * LOG2E;
  int s = 0; uint32_t ph = 0u;
  int q0, row0, h, kind;
#if LF_FL64_SEER_H8
  auto consNext = [&](int k) -> bool {
    if constexpr (DYN_T) {
      if (dynOn) {
        barWait(qFull, (uint32_t)k & 1u);
        dynItem = (int)(*reinterpret_cast<volatile uint32_t*>(spMeta + 1));
        if (dynItem == (int)seer_d64::DYN_SENTINEL) { return false; }
      }
    }
    return itemAt(k, q0, row0, h, kind);
  };
  for (int k = 0; consNext(k); ++k) {
    if constexpr (DYN_T) {
      if (!dynOn) { barWait(qFull, (uint32_t)k & 1u); }
    } else {
      barWait(qFull, (uint32_t)k & 1u);
    }
#else
  for (int k = 0; itemAt(k, q0, row0, h, kind); ++k) {
    barWait(qFull, (uint32_t)k & 1u);
#endif
    const int nAct = SPARSE ? (int)(*reinterpret_cast<volatile uint32_t*>(spMeta)) : tiles;
    if (wq >= kind) {
      // every lane past its wait first: at three key tiles or fewer nothing else keeps the loader from the next query, and a lane
      // still waiting on this phase would then see the one after it
      __syncwarp(); if (lane == 0) barArrive(qEmpty);
#pragma unroll 1
      for (int t = 0; t < nAct; ++t) {
        barWait(full + s, ph);
        __syncwarp(); if (lane == 0) barArrive(empty + s);
        if (++s == NST) { s = 0; ph ^= 1u; }
      }
      barWait(gFull, (uint32_t)k & 1u);
      __syncwarp(); if (lane == 0) barArrive(gEmpty);
      continue;
    }
    const uint32_t qA = smBase + O_Q + (uint32_t)wgU * QROW;
    uint32_t qa[(F8 || QK32) ? 2 : 4][4];
    const int rr = warp * 16 + (lane & 15);
    if constexpr (F8) {
      const uint32_t sw = (uint32_t)((rr >> 1) & 3);
#pragma unroll
      for (int c = 0; c < 2; ++c) ldsm4x(qa[c], qA + (uint32_t)rr * 64u + (((uint32_t)(2 * c + (lane >> 4)) ^ sw) << 4));
    } else if constexpr (QK32) {
      const uint32_t sw = (uint32_t)((rr >> 1) & 3);
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        ldsm4x(qa[c], qA + (uint32_t)rr * 64u + (((uint32_t)(2 * c + (lane >> 4)) ^ sw) << 4));
        if (!p.qPre) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float2 f = __half22float2(asH2(qa[c][j]));
            qa[c][j] = asU32(__floats2half2_rn(f.x * qs, f.y * qs));
          }
        }
      }
    } else if constexpr (QBYTES) {
      // Decode prescaled 1-byte E4M3 Q (SW64B) to FP16 RS-WGMMA fragments (100% FP16 Tensor Cores).
      const uint32_t sw = (uint32_t)((rr >> 1) & 3);
      const int sLo = (lane & ~3) | (tig >> 1), sHi = sLo | 2;
      auto unpackQ = [&](uint32_t w, uint32_t& loOut, uint32_t& hiOut) __attribute__((always_inline)) {
        const uint32_t uLo = __shfl_sync(~0u, w, sLo);
        const uint32_t uHi = __shfl_sync(~0u, w, sHi);
        const uint16_t bLo = (uint16_t)((tig & 1) ? (uLo >> 16) : uLo);
        const uint16_t bHi = (uint16_t)((tig & 1) ? (uHi >> 16) : uHi);
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(loOut) : "h"(bLo));
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(hiOut) : "h"(bHi));
      };
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        uint32_t e[4];
        ldsm4x(e, qA + (uint32_t)rr * 64u + (((uint32_t)(2 * c + (lane >> 4)) ^ sw) << 4));
        unpackQ(e[0], qa[2 * c][0], qa[2 * c][2]);
        unpackQ(e[1], qa[2 * c][1], qa[2 * c][3]);
        unpackQ(e[2], qa[2 * c + 1][0], qa[2 * c + 1][2]);
        unpackQ(e[3], qa[2 * c + 1][1], qa[2 * c + 1][3]);
      }
    } else {
      const uint32_t sw = (uint32_t)(rr & 7);
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        ldsm4x(qa[c], qA + (uint32_t)rr * 128u + (((uint32_t)(2 * c + (lane >> 4)) ^ sw) << 4));
        if (!p.qPre) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float2 f = __half22float2(asH2(qa[c][j]));
            qa[c][j] = asU32(__floats2half2_rn(f.x * qs, f.y * qs));
          }
        }
      }
    }
    readsDone(); if (lane == 0) barArrive(qEmpty);

    const uint32_t kA = smBase + 2 * BIAS_B + (uint32_t)wr * KROW;
    const uint32_t vA = smBase + 2 * BIAS_B + 2 * KROW + (uint32_t)wr * VROW;
    const uint32_t bA = bLane + (uint32_t)wq * BIAS_B;
    using AccT = std::conditional_t<HACCQ, AccH, AccF>;
    AccT acc{};
    __half2 pk = __float2half2_rn(-INFINITY), th = __float2half2_rn(-65504.f);
    uint32_t bf = 0u, ovf = 0u, S0[16], S1[16];
    using T = std::true_type; using F = std::false_type;
    using I64 = std::integral_constant<int, 64>;

    auto runOne = [&](uint32_t (&cur)[16], uint32_t (&nxt)[16], int t, auto firstTag, auto nTag, auto moreTag, auto nwTag, auto nwLastTag) {
      constexpr int N = decltype(nTag)::value, NW = decltype(nwTag)::value;
      constexpr bool FIRST = decltype(firstTag)::value, MORE = decltype(moreTag)::value;
      const uint32_t so = (uint32_t)s * STG;
      constexpr bool EARLY = LF_FL64_EARLY_QK && !F8 && HACCQ && !SPARSE && MORE;
      if constexpr (!EARLY) {
        if constexpr (HACCQ) softmaxPV_HACCQ<N, FIRST>(cur, acc, pk, th, bf, ovf, descV16(vA + so, onesA));
        else softmaxPV_EXACT<N, FIRST>(cur, acc, pk, th, descV16(vA + so, onesA));
      }
      if constexpr (MORE) {
        int ns = s + 1; uint32_t nph = ph; if (ns == NST) { ns = 0; nph ^= 1u; }
        barWait(full + ns, nph);
        const uint32_t no = (uint32_t)ns * STG;
        loadBias<NW, decltype(nwLastTag)::value>(bA + no, t + 1, n, tig, nxt);
        issueQK_RS<F8, NW, QK32>(qa, kA + no, nxt);
        if constexpr (EARLY) {
          // QK writes only nxt. PV still uses cur and V[s] and is now
          // the newest group, so wait for both before freeing stage s.
          softmaxPV_HACCQ<N, FIRST>(cur, acc, pk, th, bf, ovf, descV16(vA + so, onesA));
          wgWait0(); fenceR(nxt); acc.fence();
          readsDone(); if (lane == 0) barArrive(empty + s);
        } else {
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          acc.fence(); readsDone(); if (lane == 0) barArrive(empty + s);
          wgWait0(); fenceR(nxt);
        }
        s = ns; ph = nph;
      } else {
        wgWait0(); acc.fence();
        readsDone(); if (lane == 0) barArrive(empty + s);
        if (++s == NST) { s = 0; ph ^= 1u; }
      }
    };

    barWait(full + s, ph);
    loadBias<64, false>(bA + (uint32_t)s * STG, 0, n, tig, S0);
    issueQK_RS<F8, 64, QK32>(qa, kA + (uint32_t)s * STG, S0);
    wgWait0(); fenceR(S0);
    runOne(S0, S1, 0, T{}, I64{}, T{}, I64{}, F{});
    int t = 1;
#pragma unroll 1
    for (; t + 1 < nAct - 2; t += 2) {
      runOne(S1, S0, t,     F{}, I64{}, T{}, I64{}, F{});
      runOne(S0, S1, t + 1, F{}, I64{}, T{}, I64{}, F{});
    }
    // LAST = 0: one form for every width of the last tile, picked from n once a query tile. The two branches stay apart and
    // in this order: one shared tail after a common branch cost this kernel 4-8% on an H100, at fixed widths too.
    // (the physical last tile, also when a sparse mask skips earlier ones)
    auto pick = [&](auto f) __attribute__((always_inline)) {
      if constexpr (LAST != 0) {
        f(std::integral_constant<int, LAST>{});
      } else {
        const int last = (n - 1) % BK + 1;
        if (last <= 16)      f(std::integral_constant<int, 16>{});
        else if (last <= 32) f(std::integral_constant<int, 32>{});
        else if (last <= 48) f(std::integral_constant<int, 48>{});
        else                 f(I64{});
      }
    };
    if (t == nAct - 2) {
      pick([&](auto w) __attribute__((always_inline)) {
        runOne(S1, S0, tiles - 2, F{}, I64{}, T{}, w, T{});
        runOne(S0, S1, tiles - 1, F{}, w,     F{}, w, T{});
      });
    } else {
      runOne(S1, S0, t, F{}, I64{}, T{}, I64{}, F{});
      pick([&](auto w) __attribute__((always_inline)) {
        runOne(S0, S1, tiles - 2, F{}, I64{}, T{}, w, T{});
        runOne(S1, S0, tiles - 1, F{}, w,     F{}, w, T{});
      });
    }

    barWait(gFull, (uint32_t)k & 1u);
    const int outRow = row0 + wr, qOut = q0 + wq * BQ;
    const bool live = outRow < p.rows;
    const int ql = warp * 16 + g;
    uint32_t bad = 0u;
    if constexpr (!F8) {
      if constexpr (QBYTES && HACCQ) {
        uint8_t* G8w = smem + O_G + (uint32_t)wgU * G_ROW + (uint32_t)warp * 1024u;
        uint32_t ga[8];
#pragma unroll
        for (int et = 0; et < 8; ++et) {
          const int c = et * 8 + tig * 2;
          const uint32_t lo = *reinterpret_cast<const uint16_t*>(G8w + g * 64 + c);
          const uint32_t hi = *reinterpret_cast<const uint16_t*>(G8w + (g + 8) * 64 + c);
          ga[et] = lo | (hi << 16);
        }
        __syncwarp();
        const uint32_t sBase = su(G8w) + (lane & 7) * 128u + (((lane >> 3) ^ (lane & 7)) << 4);
#pragma unroll
        for (int side = 0; side < 2; ++side) {
          const int i = qOut + ql + side * 8;
          const bool on = live && i < n;
          const float inv = 1.f / __low2float(asH2(acc.l[side]));
          uint32_t mx = acc.l[side];
#pragma unroll
          for (int hf = 0; hf < 2; ++hf) {
            uint32_t r[4];
#pragma unroll
            for (int et = 0; et < 4; ++et) {
              const uint32_t gw = ga[4 * hf + et];
              const float2 gv = e4pair(side ? (gw >> 16) : (gw & 0xffffu));
              const uint32_t ov = acc.o[2 * (4 * hf + et) + side];
              mx = h2MaxNanAbs(mx, ov);
              const float2 fv = __half22float2(asH2(ov));
              const __nv_bfloat162 b = __floats2bfloat162_rn(fv.x * inv * gate16f(gv.x), fv.y * inv * gate16f(gv.y));
              r[et] = *reinterpret_cast<const uint32_t*>(&b);
            }
            asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
                         :: "r"(sBase ^ (hf * 64u)), "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
          }
          if (on) { bad |= expCarry(mx); if (!isfinite(inv) || (ovf & (1u << side))) bad |= 0x80008000u; }
          __syncwarp();
#pragma unroll
          for (int kk = 0; kk < 2; ++kk) {
            const int r = kk * 4 + (lane >> 3), c = lane & 7, ro = qOut + warp * 16 + side * 8 + r;
            if (live && ro < n) {
              *reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(p.out) + (size_t)outRow * p.outRowStride +
                                        (size_t)ro * p.outPosStride + h * 64 + c * 8) =
                  *reinterpret_cast<const uint4*>(G8w + r * 128 + ((c ^ r) << 4));
            }
          }
          if (side == 0) __syncwarp();
        }
        readsDone(); if (lane == 0) barArrive(gEmpty);
      } else {
#if LF_FL64_GATE16_SWZ
      // Each warp owns 16 rows. Four 8x8 matrices across a row strip give
      // each lane the same four pairs as the corresponding accumulator.
      uint8_t* Gs = smem + O_G + wgU * G_ROW + warp * 2048;
      const uint32_t ga = su(Gs) + (lane & 7) * 128 + (((lane >> 3) ^ (lane & 7)) << 4);
      uint32_t gate[2][2][4];
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        ldsm4x(gate[side][0], ga + side * 1024);
        ldsm4x(gate[side][1], (ga ^ 64u) + side * 1024);
      }
      __syncwarp();  // finish reading G before reusing this warp's slice
#else
      const half* Gs = reinterpret_cast<const half*>(smem + O_G + (uint32_t)wgU * G_ROW);
#endif
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const int i = qOut + ql + side * 8;
        const bool on = live && i < n;
        float inv; uint32_t mx = 0u;
        if constexpr (HACCQ) { inv = 1.f / __low2float(asH2(acc.l[side])); mx = acc.l[side]; }
        else { inv = 1.f / acc.l[2 * side]; }
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          uint32_t r[4];
#pragma unroll
          for (int et = 0; et < 4; ++et) {
#if LF_FL64_GATE16_SWZ
            const uint32_t gu = gate[side][hf][et];
#else
            const int e = (hf * 4 + et) * 8 + tig * 2;
            const uint32_t gu = *reinterpret_cast<const uint32_t*>(Gs + (ql + side * 8) * 64 + e);
#endif
            const float2 gv = __half22float2(asH2(gu));
            float2 fv;
            if constexpr (HACCQ) {
              const uint32_t ov = acc.o[2 * (4 * hf + et) + side];
              mx = h2MaxNanAbs(mx, ov);
              fv = __half22float2(asH2(ov));
            } else {
              fv = make_float2(acc.o[4 * (4 * hf + et) + 2 * side], acc.o[4 * (4 * hf + et) + 2 * side + 1]);
            }
            const __nv_bfloat162 b = __floats2bfloat162_rn(fv.x * inv * gate1f(gv.x), fv.y * inv * gate1f(gv.y));
            r[et] = *reinterpret_cast<const uint32_t*>(&b);
          }
#if LF_FL64_GATE16_SWZ
          asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
                       :: "r"((ga ^ (hf * 64u)) + side * 1024u), "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
#else
          lanes4w(tig, r);
          const size_t col = (size_t)h * 64 + hf * 32 + tig * 8;
          if (on) *reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(p.out) + (size_t)outRow * p.outRowStride + (size_t)i * p.outPosStride + col) = make_uint4(r[0], r[1], r[2], r[3]);
#endif
        }
        if constexpr (HACCQ) {
          if (on) { bad |= expCarry(mx); if (!isfinite(inv) || (ovf & (1u << side))) bad |= 0x80008000u; }
        }
      }
#if LF_FL64_GATE16_SWZ
      __syncwarp();  // matrix stores -> vector reads, four rows at a time
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const int r = kk * 4 + (lane >> 3), c = lane & 7, i = qOut + warp * 16 + r;
        if (live && i < n)
          *reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(p.out) + (size_t)outRow * p.outRowStride +
                                    (size_t)i * p.outPosStride + h * 64 + c * 8) =
              *reinterpret_cast<const uint4*>(Gs + r * 128 + ((c ^ (r & 7)) << 4));
      }
#endif
      readsDone(); if (lane == 0) barArrive(gEmpty);
      }
    } else {
      // Read E4M3 gate from O_G SMEM, stage E4M3 output in-place in warp's 16x64B slice, then coalesced uint4 (16B) global store.
      uint8_t* G8w = smem + O_G + (uint32_t)wgU * G_ROW + (uint32_t)warp * 1024u;
      uint32_t ga[8];
#pragma unroll
      for (int et = 0; et < 8; ++et) {
        const int c = et * 8 + tig * 2;
        const uint32_t lo = *reinterpret_cast<const uint16_t*>(G8w + g * 64 + c);
        const uint32_t hi = *reinterpret_cast<const uint16_t*>(G8w + (g + 8) * 64 + c);
        ga[et] = lo | (hi << 16);
      }
      __syncwarp();
      float inv0, inv1; uint32_t m0 = 0u, m1 = 0u;
      if constexpr (HACCQ) { inv0 = 1.f / __low2float(asH2(acc.l[0])); inv1 = 1.f / __low2float(asH2(acc.l[1])); m0 = acc.l[0]; m1 = acc.l[1]; }
      else { inv0 = 1.f / acc.l[0]; inv1 = 1.f / acc.l[2]; }
      const float num0 = inv0 * p.outSc, num1 = inv1 * p.outSc;
#pragma unroll
      for (int et = 0; et < 8; ++et) {
        const int c = et * 8 + tig * 2;
        const float2 gv0 = e4pair(ga[et] & 0xffffu), gv1 = e4pair(ga[et] >> 16);
        float2 f0, f1;
        if constexpr (HACCQ) {
          const uint32_t o0 = acc.o[2 * et], o1 = acc.o[2 * et + 1];
          m0 = h2MaxNanAbs(m0, o0); m1 = h2MaxNanAbs(m1, o1);
          f0 = __half22float2(asH2(o0)); f1 = __half22float2(asH2(o1));
        } else {
          f0 = make_float2(acc.o[4 * et], acc.o[4 * et + 1]);
          f1 = make_float2(acc.o[4 * et + 2], acc.o[4 * et + 3]);
        }
        uint16_t q0, q1;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(q0) : "f"(f0.x * num0 * gate16f(gv0.x)), "f"(f0.y * num0 * gate16f(gv0.y)));
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(q1) : "f"(f1.x * num1 * gate16f(gv1.x)), "f"(f1.y * num1 * gate16f(gv1.y)));
        *reinterpret_cast<uint16_t*>(G8w + g * 64 + c) = q0;
        *reinterpret_cast<uint16_t*>(G8w + (g + 8) * 64 + c) = q1;
      }
      __syncwarp();
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const int uu = kk * 32 + lane, r = uu >> 2, c = (uu & 3) * 16;
        const int i = qOut + warp * 16 + r;
        if (live && i < n) {
          *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)outRow * p.outRowStride + (size_t)i * p.outPosStride + h * 64 + c) =
              *reinterpret_cast<const uint4*>(G8w + r * 64 + c);
        }
      }
      if constexpr (HACCQ) {
        const int i0 = qOut + ql, i1 = i0 + 8;
        if (live && i0 < n) { bad |= expCarry(m0); if (!isfinite(inv0) || (ovf & 1u)) bad |= 0x80008000u; }
        if (live && i1 < n) { bad |= expCarry(m1); if (!isfinite(inv1) || (ovf & 2u)) bad |= 0x80008000u; }
      }
      readsDone(); if (lane == 0) barArrive(gEmpty);
    }
    if constexpr (HACCQ) { if ((bad & 0x80008000u) && p.pvOvf) atomicExch(p.pvOvf, 1u); }
  }
#else
  if (threadIdx.x == 0) __trap();
#endif
}

#if LF_FL64_SEER_H8
#if LF_CHAI_GIN256_HACC && LF_CHAI_GIN256_QBYTES
#if LF_BILINEAR_QK_D32 != 0
template <bool F8, bool HACCQ, int LAST, bool ROT, bool SPARSE = false, bool QK32 = false, bool QBYTES = false>
static cudaError_t launchOne(const Params& p, unsigned grid, cudaStream_t stream, bool usePdl) {
  auto kernel = stream64x2x2K<F8, HACCQ, LAST, ROT, SPARSE, QK32, QBYTES>;
  constexpr size_t SM = Lay<F8, QK32, QBYTES>::BYTES;
#else
template <bool F8, bool HACCQ, int LAST, bool ROT, bool SPARSE = false, bool QBYTES = false>
static cudaError_t launchOne(const Params& p, unsigned grid, cudaStream_t stream, bool usePdl) {
  auto kernel = stream64x2x2K<F8, HACCQ, LAST, ROT, SPARSE, QBYTES>;
  constexpr size_t SM = Lay<F8, false, QBYTES>::BYTES;
#endif
#else
#if LF_BILINEAR_QK_D32 != 0
template <bool F8, bool HACCQ, int LAST, bool ROT, bool SPARSE = false, bool QK32 = false>
static cudaError_t launchOne(const Params& p, unsigned grid, cudaStream_t stream, bool usePdl) {
  auto kernel = stream64x2x2K<F8, HACCQ, LAST, ROT, SPARSE, QK32>;
  constexpr size_t SM = Lay<F8, QK32>::BYTES;
#else
template <bool F8, bool HACCQ, int LAST, bool ROT, bool SPARSE = false>
static cudaError_t launchOne(const Params& p, unsigned grid, cudaStream_t stream, bool usePdl) {
  auto kernel = stream64x2x2K<F8, HACCQ, LAST, ROT, SPARSE>;
  constexpr size_t SM = Lay<F8>::BYTES;
#endif
#endif
  static thread_local int readyDev = -1;
  int dev = 0;
  cudaError_t err = cudaGetDevice(&dev);
  if (err != cudaSuccess) return err;
  if (readyDev != dev) {
    err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SM);
    if (err != cudaSuccess) return err;
    readyDev = dev;
  }
  if (usePdl) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(grid); cfg.blockDim = dim3(640); cfg.dynamicSmemBytes = SM; cfg.stream = stream;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at; cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, kernel, p);
  }
  kernel<<<grid, 640, SM, stream>>>(p);
  return cudaGetLastError();
}

static inline int gcdInt(int a, int b) {
  while (b) { int t = a % b; a = b; b = t; }
  return a;
}

template <bool F8, bool HACCQ, int LAST>
static cudaError_t launch(const Params& p, int sms, cudaStream_t stream, bool usePdl) {
  const int qt = (p.n + BQ - 1) / BQ, nq = (qt + 1) / 2, rg = (p.rows + 1) / 2;
  const unsigned grid = (unsigned)std::min(rg * p.heads * nq, sms);
  const bool rot = LF_FL64_2X2_ROT && ((qt & 1) != 0) && (gcdInt((int)grid, nq) > 1);
#if LF_CHAI_GIN256_HACC && LF_CHAI_GIN256_QBYTES
  if constexpr (!F8 && HACCQ) {
    if (p.qBytes) {
      if (p.spBuf
#if LF_BILINEAR_QK_D32 != 0
          || p.qk32
#endif
          ) {
        return cudaErrorInvalidValue;
      }
#if LF_BILINEAR_QK_D32 != 0
      if (rot) return launchOne<false, true, LAST, true, false, false, true>(p, grid, stream, usePdl);
      return launchOne<false, true, LAST, false, false, false, true>(p, grid, stream, usePdl);
#else
      if (rot) return launchOne<false, true, LAST, true, false, true>(p, grid, stream, usePdl);
      return launchOne<false, true, LAST, false, false, true>(p, grid, stream, usePdl);
#endif
    }
  }
#endif
#if LF_FL64_SEER != 0
  if (p.spBuf) {
    bool spPdl = usePdl;
    if (p.spTicket != nullptr) {
      const cudaError_t mErr = cudaMemsetAsync(p.spTicket, 0, sizeof(uint32_t), stream);
      if (mErr != cudaSuccess) return mErr;
      spPdl = false;
    }
#if LF_BILINEAR_QK_D32 != 0
    if constexpr (!F8 && HACCQ) {
      if (p.qk32) {
        if (rot) return launchOne<false, HACCQ, LAST, true, true, true>(p, grid, stream, spPdl);
        return launchOne<false, HACCQ, LAST, false, true, true>(p, grid, stream, spPdl);
      }
    }
#endif
    if (rot) return launchOne<F8, HACCQ, LAST, true, true>(p, grid, stream, spPdl);
    return launchOne<F8, HACCQ, LAST, false, true>(p, grid, stream, spPdl);
  }
#endif
#if LF_BILINEAR_QK_D32 != 0
  if constexpr (!F8) {
    if (p.qk32) {
      if (rot) return launchOne<false, HACCQ, LAST, true, false, true>(p, grid, stream, usePdl);
      return launchOne<false, HACCQ, LAST, false, false, true>(p, grid, stream, usePdl);
    }
  }
#endif
  if (rot) return launchOne<F8, HACCQ, LAST, true>(p, grid, stream, usePdl);
  return launchOne<F8, HACCQ, LAST, false>(p, grid, stream, usePdl);
}

}  // namespace d64_2x2

// One form for every width of the last tile (LF_FL64_2X2_ANYTAIL), except with 8-bit inputs and 32-bit sums: there the
// shared form took 1.5 to 2.1% longer on an H100 at 1,000 tokens.
template <bool F8, bool HACCQ>
static cudaError_t launch2x2Width(const Params& p, int sms, cudaStream_t stream, bool usePdl) {
  if constexpr (LF_FL64_2X2_ANYTAIL && !(F8 && !HACCQ)) {
    return d64_2x2::launch<F8, HACCQ, 0>(p, sms, stream, usePdl);
  } else {
    const int last = (p.n - 1) % BK + 1;
    if (last <= 16)      return d64_2x2::launch<F8, HACCQ, 16>(p, sms, stream, usePdl);
    else if (last <= 32) return d64_2x2::launch<F8, HACCQ, 32>(p, sms, stream, usePdl);
    else if (last <= 48) return d64_2x2::launch<F8, HACCQ, 48>(p, sms, stream, usePdl);
    else                 return d64_2x2::launch<F8, HACCQ, 64>(p, sms, stream, usePdl);
  }
}

cudaError_t launchStream64x2x2TU(const Params& p, bool f8, bool haccq, int sms, cudaStream_t stream, bool usePdl) {
  if (f8) return haccq ? launch2x2Width<true, true>(p, sms, stream, usePdl) : launch2x2Width<true, false>(p, sms, stream, usePdl);
  return haccq ? launch2x2Width<false, true>(p, sms, stream, usePdl) : launch2x2Width<false, false>(p, sms, stream, usePdl);
}
#else
#if LF_CHAI_GIN256_HACC && LF_CHAI_GIN256_QBYTES
#if LF_BILINEAR_QK_D32 != 0
template <bool F8, bool HACCQ, int LAST, bool ROT, bool SPARSE = false, bool QK32 = false, bool QBYTES = false>
static void launchOne(const Params& p, unsigned grid, cudaStream_t stream, bool usePdl) {
  auto kernel = stream64x2x2K<F8, HACCQ, LAST, ROT, SPARSE, QK32, QBYTES>;
  constexpr size_t SM = Lay<F8, QK32, QBYTES>::BYTES;
#else
template <bool F8, bool HACCQ, int LAST, bool ROT, bool SPARSE = false, bool QBYTES = false>
static void launchOne(const Params& p, unsigned grid, cudaStream_t stream, bool usePdl) {
  auto kernel = stream64x2x2K<F8, HACCQ, LAST, ROT, SPARSE, QBYTES>;
  constexpr size_t SM = Lay<F8, false, QBYTES>::BYTES;
#endif
#else
#if LF_BILINEAR_QK_D32 != 0
template <bool F8, bool HACCQ, int LAST, bool ROT, bool SPARSE = false, bool QK32 = false>
static void launchOne(const Params& p, unsigned grid, cudaStream_t stream, bool usePdl) {
  auto kernel = stream64x2x2K<F8, HACCQ, LAST, ROT, SPARSE, QK32>;
  constexpr size_t SM = Lay<F8, QK32>::BYTES;
#else
template <bool F8, bool HACCQ, int LAST, bool ROT, bool SPARSE = false>
static void launchOne(const Params& p, unsigned grid, cudaStream_t stream, bool usePdl) {
  auto kernel = stream64x2x2K<F8, HACCQ, LAST, ROT, SPARSE>;
  constexpr size_t SM = Lay<F8>::BYTES;
#endif
#endif
  auto check = [](cudaError_t e, const char* what) {
    if (e != cudaSuccess) { fprintf(stderr, "flash90_d64_2x2: %s failed: %s\n", what, cudaGetErrorString(e)); exit(1); }
  };
  static thread_local bool ready = false;
  if (!ready) { check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SM), "cudaFuncSetAttribute"); ready = true; }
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

static inline int gcdInt(int a, int b) {
  while (b) { int t = a % b; a = b; b = t; }
  return a;
}

template <bool F8, bool HACCQ, int LAST>
static void launch(const Params& p, int sms, cudaStream_t stream, bool usePdl) {
  const int qt = (p.n + BQ - 1) / BQ, nq = (qt + 1) / 2, rg = (p.rows + 1) / 2;
  const unsigned grid = (unsigned)std::min(rg * p.heads * nq, sms);
  const bool rot = LF_FL64_2X2_ROT && ((qt & 1) != 0) && (gcdInt((int)grid, nq) > 1);
#if LF_CHAI_GIN256_HACC && LF_CHAI_GIN256_QBYTES
  if constexpr (!F8 && HACCQ) {
    if (p.qBytes) {
      if (p.spBuf
#if LF_BILINEAR_QK_D32 != 0
          || p.qk32
#endif
          ) {
        fprintf(stderr, "flash90_d64_2x2: QBYTES incompatible with SPARSE/QK32\n");
        exit(1);
      }
#if LF_BILINEAR_QK_D32 != 0
      if (rot) launchOne<false, true, LAST, true, false, false, true>(p, grid, stream, usePdl);
      else     launchOne<false, true, LAST, false, false, false, true>(p, grid, stream, usePdl);
#else
      if (rot) launchOne<false, true, LAST, true, false, true>(p, grid, stream, usePdl);
      else     launchOne<false, true, LAST, false, false, true>(p, grid, stream, usePdl);
#endif
      return;
    }
  }
#endif
#if LF_FL64_SEER != 0
  if constexpr (HACCQ) {
    if (p.spBuf) {
#if LF_BILINEAR_QK_D32 != 0
      if constexpr (!F8) {
        if (p.qk32) {
          if (rot) launchOne<false, HACCQ, LAST, true, true, true>(p, grid, stream, usePdl);
          else     launchOne<false, HACCQ, LAST, false, true, true>(p, grid, stream, usePdl);
          return;
        }
      }
#endif
      if (rot) launchOne<F8, HACCQ, LAST, true, true>(p, grid, stream, usePdl);
      else     launchOne<F8, HACCQ, LAST, false, true>(p, grid, stream, usePdl);
      return;
    }
  }
#endif
#if LF_BILINEAR_QK_D32 != 0
  if constexpr (!F8) {
    if (p.qk32) {
      if (rot) launchOne<false, HACCQ, LAST, true, false, true>(p, grid, stream, usePdl);
      else     launchOne<false, HACCQ, LAST, false, false, true>(p, grid, stream, usePdl);
      return;
    }
  }
#endif
  if (rot) launchOne<F8, HACCQ, LAST, true>(p, grid, stream, usePdl);
  else     launchOne<F8, HACCQ, LAST, false>(p, grid, stream, usePdl);
}

}  // namespace d64_2x2

// One form for every width of the last tile (LF_FL64_2X2_ANYTAIL), except with 8-bit inputs and 32-bit sums: there the
// shared form took 1.5 to 2.1% longer on an H100 at 1,000 tokens.
template <bool F8, bool HACCQ>
static void launch2x2Width(const Params& p, int sms, cudaStream_t stream, bool usePdl) {
  if constexpr (LF_FL64_2X2_ANYTAIL && !(F8 && !HACCQ)) {
    return d64_2x2::launch<F8, HACCQ, 0>(p, sms, stream, usePdl);
  } else {
    const int last = (p.n - 1) % BK + 1;
    if (last <= 16)      return d64_2x2::launch<F8, HACCQ, 16>(p, sms, stream, usePdl);
    else if (last <= 32) return d64_2x2::launch<F8, HACCQ, 32>(p, sms, stream, usePdl);
    else if (last <= 48) return d64_2x2::launch<F8, HACCQ, 48>(p, sms, stream, usePdl);
    else                 return d64_2x2::launch<F8, HACCQ, 64>(p, sms, stream, usePdl);
  }
}

void launchStream64x2x2TU(const Params& p, bool f8, bool haccq, int sms, cudaStream_t stream, bool usePdl) {
  if (f8) return haccq ? launch2x2Width<true, true>(p, sms, stream, usePdl) : launch2x2Width<true, false>(p, sms, stream, usePdl);
  return haccq ? launch2x2Width<false, true>(p, sms, stream, usePdl) : launch2x2Width<false, false>(p, sms, stream, usePdl);
}
#endif

}  // namespace fl90
#endif
