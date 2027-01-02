// tin90.cuh - the triangle multiplication's input kernel on Hopper (sm_90a), triIn256K's contract (fused256.cuh) at 128 channels for a
// bf16 pair, e4m3 planes and an f16 gate: with x = LN(pair row), a[ch] = (x Wp[:, 2 ch]) sigmoid(x Wgate[:, 2 ch]) mask and b[ch]
// likewise from column 2 ch + 1, channel-major over the padded plane, and t2 = x Wg, [Lp Lp][C] - or, T, the pair and the mask read
// transposed and t2 written at the transposed row (the incoming direction in the outgoing layout).
// Persistent blocks of two or three warpgroups, each streaming 64-position tiles of one padded row through two stages of its own: the pair
// tile by TMA (a 3-d map: T's 64 pair rows are one box), into registers by ldmatrix as the A fragments, the LayerNorm taken there;
// the 640-column weight resident (K-major, 160 KB); five m64n128k16 products a tile - the projection and its gate twice, then the
// gating linear - the planes packed e4m3 and laid channel-major by stmatrix.trans, two tokens an element (the planes' tokens
// thereby permuted within each sixteen, a and b alike: the axis the contraction sums over), the gate staged f16, all three stored
// by TMA out of the stage the tile came in.
#pragma once
#include "h90_api.h"
#include "kshard.h"
#include "tu_common.cuh"
#include "trim16.h"
#if !defined(LF_TIN90_TU)
#include "gin90.cuh"
#endif
#include <cuda_fp8.h>

#ifndef LF_TIN90_E8
#define LF_TIN90_E8 0      // (scored with its companion, FASTER.md: just past the accuracy limit)
#endif
// cf-af2's three-warpgroup form (packed weights with a bias). cf-af3 never passes packed weights or a bias.
#if defined(LF_AF3_MAIN_TU) || defined(LF_TIN90_TU)
#undef LF_AF2_TIN3WG
#define LF_AF2_TIN3WG 0
#elif !defined(LF_AF2_TIN3WG)
#define LF_AF2_TIN3WG 1
#endif

namespace tin90 {
__device__ __forceinline__ uint32_t packB2(float lo, float hi) { uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
constexpr int C = 128, KS = C / 16, R = 2, NTHR = R * 128, STG = 16384;
// (P16: the planes bf16 - the path without the 8-bit forms. A 64-channel block of a and b is then 16 KB, a whole stage: the
// first block is staged in the tile's own stage and the second in 16 KB a warpgroup of its own, PL_O)
template <bool GATE = true, int NST = 2, bool P16 = false, int RR = R, bool E8 = false> struct Lay {      // (E8: the e4m3 weight, 64 KB whole)
  static constexpr int NB = GATE ? 5 : 4, WCH = NB * 128 * 128;      // (a 64-channel k-chunk of the weight: 80 KB with gate, 64 KB without)
  static constexpr int W_O = RR * NST * STG, GB_O = W_O + (E8 ? 65536 : 2 * WCH), BAR_O = GB_O + 2 * C * 4;
  static constexpr int PL_O = (BAR_O + (RR * NST + 1) * 8 + 1023) / 1024 * 1024, PL_B = P16 ? RR * STG : 0;
  static constexpr int SMEM = P16 ? PL_O + PL_B : BAR_O + (RR * NST + 1) * 8;
};
static_assert(Lay<false, 2, true>::SMEM <= 232448, "tin90 P16 shared memory");
static_assert(Lay<true, 2>::SMEM <= 232448 && Lay<false, 2>::SMEM <= 232448 && Lay<false, 3>::SMEM <= 232448, "tin90 shared memory");
static_assert(Lay<false, 2, false, 3>::SMEM <= 232448, "tin90 three-warpgroup shared memory");
#if LF_AF2_TIN3WG
static_assert(Lay<false, 2, false, 3>::SMEM == 230456, "AF2 tin3: biases stay in global memory");
#endif

struct Params {
  CUtensorMap mp;            // the pair bf16 [L][L][C]: dims {C, L, L}, box {64, 64, 1} (T: {64, 1, 64}), 128B swizzle
  CUtensorMap ma, mb;        // the planes e4m3 [C][Lp][Lp]: dims {Lp, Lp, C}, box {64, 1, 64}
  CUtensorMap mt;            // the gate f16 [Lp][Lp][C]: dims {C, Lp, Lp}, box {64, 64, 1} (T: {64, 1, 64}), 128B swizzle (unused when !GATE)
  CUtensorMap mw;            // the weights K-major f16 [640 or 512 (n)][C (k)]: dims {C, 640|512, 1}, box {64, 128, 1}, 128B swizzle
  const float* gamma; const float* beta; const float* mask;
  const float* bias;         // (AlphaFold 2's: the projection's [2 C], the gate's [2 C], the gating linear's [C], in the weights' column order; or null)
  int L, Lp, tilesRow, tiles; bool T;
  bool pk = false;
  bool e8 = false;           // mw is the e4m3 weight (tin90K's E8 form)
  const uint4* lnhW = nullptr; float* lnhOut = nullptr; half* lnhOut16 = nullptr; long long lnhStride = 0;
  int pdlTrig = 0;
  int rowShift = 0;
  int edgeRot = 0;
  int wLate = 0;
  uint32_t trMul = 0, trSh = 0;
  uint32_t bfMask = 0xffffffffu;
};
inline void setTilesRow(Params& p, int tr) {
  p.tilesRow = tr;
  if (tr <= 1) { p.trMul = 0; p.trSh = 0; }
  else {
    const uint32_t s = (uint32_t)(31 - __builtin_clz((unsigned)(tr - 1)));
    p.trMul = (uint32_t)(((1ULL << (32 + s)) + (uint64_t)tr - 1ULL) / (uint64_t)tr);
    p.trSh = s;
  }
}

struct EdgeParams : Params {
  CUtensorMap aEdge, bEdge;
  uint8_t *a, *b;
  int body;
};

#if !defined(LF_AF3_MAIN_TU)
#if LF_GIN90
// (opus-55-opt-h100: each product's first k-step is tr90::mmaRS0, D = A B - the 128 accumulator-zeroing MOVs a tile a
// thread were 9% of the kernel's instructions, and under the power cap instructions are time)
// one m64n128 product of the fragments against weight rows 128 G .. (k-chunks WCH bytes apart)
template <int G, int WCH>
__device__ __forceinline__ void prod(float (&acc)[64], const uint32_t (&fa)[KS][4], uint32_t lo, uint32_t hi) {
  using tr90::mmaRS; using tr90::mmaRS0;
  mmaRS0<G * 16384>(acc, fa[0], lo, hi); mmaRS<G * 16384 + 32>(acc, fa[1], lo, hi); mmaRS<G * 16384 + 64>(acc, fa[2], lo, hi); mmaRS<G * 16384 + 96>(acc, fa[3], lo, hi);
  mmaRS<WCH + G * 16384>(acc, fa[4], lo, hi); mmaRS<WCH + G * 16384 + 32>(acc, fa[5], lo, hi);
  mmaRS<WCH + G * 16384 + 64>(acc, fa[6], lo, hi); mmaRS<WCH + G * 16384 + 96>(acc, fa[7], lo, hi);
}
template <int OFF>
__device__ __forceinline__ void mmaRS64_0(float (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, ds, 0, 1, 1, 0;\n}\n"
    : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]),
      "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]),
      "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]),
      "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
template <int P, int WCH>
__device__ __forceinline__ void prod64(float (&acc)[32], const uint32_t (&fa)[KS][4], uint32_t lo, uint32_t hi) {
  using tr90::mmaRS64;
  mmaRS64_0<P * 8192>(acc, fa[0], lo, hi); mmaRS64<P * 8192 + 32>(acc, fa[1], lo, hi);
  mmaRS64<P * 8192 + 64>(acc, fa[2], lo, hi); mmaRS64<P * 8192 + 96>(acc, fa[3], lo, hi);
  mmaRS64<WCH + P * 8192>(acc, fa[4], lo, hi); mmaRS64<WCH + P * 8192 + 32>(acc, fa[5], lo, hi);
  mmaRS64<WCH + P * 8192 + 64>(acc, fa[6], lo, hi); mmaRS64<WCH + P * 8192 + 96>(acc, fa[7], lo, hi);
}
template <int G, int WCH>
__device__ __forceinline__ void prodH(uint32_t (&acc)[32], const uint32_t (&fa)[KS][4], uint32_t lo, uint32_t hi) {
  using tr90::mmaRSH; using tr90::mmaRSH0;
  mmaRSH0<G * 16384>(acc, fa[0], lo, hi); mmaRSH<G * 16384 + 32>(acc, fa[1], lo, hi); mmaRSH<G * 16384 + 64>(acc, fa[2], lo, hi); mmaRSH<G * 16384 + 96>(acc, fa[3], lo, hi);
  mmaRSH<WCH + G * 16384>(acc, fa[4], lo, hi); mmaRSH<WCH + G * 16384 + 32>(acc, fa[5], lo, hi);
  mmaRSH<WCH + G * 16384 + 64>(acc, fa[6], lo, hi); mmaRSH<WCH + G * 16384 + 96>(acc, fa[7], lo, hi);
}
template <int OFF>
__device__ __forceinline__ void mmaRS64H_0(uint32_t (&d)[16], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %20, %22;\nmov.b64 ds, {l, %21};\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, ds, 0, 1, 1, 0;\n}\n"
    : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]),
      "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
template <int OFF>
__device__ __forceinline__ void mmaRS64H(uint32_t (&d)[16], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %20, %22;\nmov.b64 ds, {l, %21};\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, ds, 1, 1, 1, 0;\n}\n"
    : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
      "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
template <int P, int WCH>
__device__ __forceinline__ void prod64H(uint32_t (&acc)[16], const uint32_t (&fa)[KS][4], uint32_t lo, uint32_t hi) {
  mmaRS64H_0<P * 8192>(acc, fa[0], lo, hi); mmaRS64H<P * 8192 + 32>(acc, fa[1], lo, hi);
  mmaRS64H<P * 8192 + 64>(acc, fa[2], lo, hi); mmaRS64H<P * 8192 + 96>(acc, fa[3], lo, hi);
  mmaRS64H<WCH + P * 8192>(acc, fa[4], lo, hi); mmaRS64H<WCH + P * 8192 + 32>(acc, fa[5], lo, hi);
  mmaRS64H<WCH + P * 8192 + 64>(acc, fa[6], lo, hi); mmaRS64H<WCH + P * 8192 + 96>(acc, fa[7], lo, hi);
}
__device__ __forceinline__ void fenceR16(uint32_t (&d)[16]) {
#pragma unroll
  for (int i = 0; i < 16; ++i) asm volatile("" : "+r"(d[i]) :: "memory");
}
// E8 (WARP e149e7ab; --fp8 --approx): the eight 64-column products in e4m3 with k = 32 - half the instructions of the f16 chains, the
// same half sums and epilogue. The normalised rows go to e4m3 in registers; tinE8Frag joins two fragments into one, no shuffles, and the
// weight's K order is permuted to match when it is packed (tout90::tinE8Weight, toutgTin90K8H's own).
__device__ __forceinline__ uint32_t tinE8x2(float lo, float hi) {
  uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(r) : "f"(lo), "f"(hi)); return (uint32_t)r;
}
__device__ __forceinline__ uint32_t tinE8h2(uint32_t h2) {
  uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(r) : "r"(h2)); return (uint32_t)r;
}
__device__ __forceinline__ void tinE8Frag(uint32_t (&a8)[4][4], const uint32_t (&a)[KS][4]) {
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    a8[j][0] = a[2 * j][0] | (a[2 * j][2] << 16); a8[j][1] = a[2 * j][1] | (a[2 * j][3] << 16);
    a8[j][2] = a[2 * j + 1][0] | (a[2 * j + 1][2] << 16); a8[j][3] = a[2 * j + 1][1] | (a[2 * j + 1][3] << 16);
  }
}
template <int OFF, int SD>
__device__ __forceinline__ void mmaE8H(uint32_t (&d)[16], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %20, %22;\nmov.b64 ds, {l, %21};\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, ds, 0, 1, 1;\n}\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]),
        "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %20, %22;\nmov.b64 ds, {l, %21};\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, ds, 1, 1, 1;\n}\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
        "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  }
}
template <int P>
__device__ __forceinline__ void prod64E8(uint32_t (&acc)[16], const uint32_t (&a8)[4][4], uint32_t lo, uint32_t hi) {
  mmaE8H<P * 8192, 0>(acc, a8[0], lo, hi); mmaE8H<P * 8192 + 32, 1>(acc, a8[1], lo, hi);
  mmaE8H<P * 8192 + 64, 1>(acc, a8[2], lo, hi); mmaE8H<P * 8192 + 96, 1>(acc, a8[3], lo, hi);
}

#endif

__device__ __forceinline__ bool isWideEdge(const Params&) { return false; }
__device__ __forceinline__ bool isWideEdge(const EdgeParams& p) { return !p.a; }

template <bool GATE = true, int NST = 2, class P = Params, bool P16 = false, int RR = R, bool SWZ = false, bool FOLD = false, bool N64PP = false, bool PK = true, bool HACC = false, bool AF2_BIAS = false, bool E8 = false, bool RF3_TRIM = false>
__global__ void __launch_bounds__(RR * 128, 1) tin90K(const __grid_constant__ P p)
#if LF_OWN2(4, 7)
{
#if LF_GIN90
  constexpr bool EDGE = std::is_same_v<P, EdgeParams>;
  using namespace tr90;
  static_assert(!E8 || (N64PP && FOLD && PK && HACC && SWZ && !P16 && RR == 3 && !GATE && !EDGE), "tin90 E8: the 8-bit half-sum form only");
  using LY = Lay<GATE, NST, P16 && RR != 3, RR, E8>;      // (three warpgroups: the 16-bit planes staged in the tile's stage alone)
  static_assert(!(P16 && GATE), "tin90 P16: the form without the gating linear");
  static_assert(!AF2_BIAS || (!GATE && RR == 3 && !SWZ && !FOLD && !N64PP && !PK && !HACC),
                "AF2 tin3 requires unfused LN, FP32 accumulation and the scalar epilogue");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sW = smem + LY::W_O;
  float* sG = reinterpret_cast<float*>(smem + LY::GB_O);
  float* sB = sG + tin90::C;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + LY::BAR_O);
  uint64_t* wBar = full + RR * NST;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  if constexpr (!FOLD) {
    if (tid < tin90::C) { sG[tid] = p.gamma[tid]; sB[tid] = p.beta[tid]; }
  }
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n prefetch.tensormap [%2];\n prefetch.tensormap [%3];\n"
                 :: "l"(&p.mp), "l"(&p.ma), "l"(&p.mb), "l"(&p.mw));
    if constexpr (GATE || EDGE) { asm volatile("prefetch.tensormap [%0];\n" :: "l"(&p.mt)); }
    if constexpr (EDGE) { asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.aEdge), "l"(&p.bEdge)); }
    for (int s = 0; s < RR * NST; ++s) barInit(full + s, 1);
    barInit(wBar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if constexpr (E8) {
      barExpect(wBar, 65536);
      tma3(su(sW), &p.mw, wBar, 0, 0); tma3(su(sW) + 32768, &p.mw, wBar, 0, 256);
    } else {
      barExpect(wBar, 2 * LY::WCH);
    }
#pragma unroll
    for (int kc = 0; kc < (E8 ? 0 : 2); ++kc) {
      if constexpr (!GATE) {
#pragma unroll
        for (int b = 0; b < 2; ++b) tma3(su(sW) + kc * LY::WCH + b * 32768, &p.mw, wBar, 64 * kc, 256 * b);
      } else {
#pragma unroll
        for (int b = 0; b < LY::NB; ++b) tma3(su(sW) + kc * LY::WCH + b * 16384, &p.mw, wBar, 64 * kc, 128 * b);
      }
    }
  }
  // Hoist the 8 cold lnhW LDGs ahead of tile setup and first tile wait (OPUS 9b7285c4).
  [[maybe_unused]] uint4 wln[2][4];
  if constexpr (FOLD && RR == 3) {
    if (p.lnhW) {
#pragma unroll
      for (int nb = 0; nb < 2; ++nb) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const uint4* ptr = p.lnhW + (nb * 4 + u) * 32 + (g * 4 + q);
          wln[nb][u] = __ldg(ptr);
        }
      }
    }
  }
  __syncthreads();
  PDL_WAIT();
  if (p.pdlTrig == 1) PDL_TRIGGER();
  if constexpr (EDGE && !P16) {
    // At Lp=288/544 with 16-wide edge stores (AF3_TIN_WE=0), zero the trailing 16 columns.
    // With 32-wide edge stores (p.a == nullptr, OPUS 52adb320), TMA writes the full 32B sector in one shot.
    if (p.a) {
      const int pad = p.tilesRow * 64 + 16;
      if (pad < p.Lp) {
        for (int k = blockIdx.x * RR * 128 + tid; k < C * p.L; k += gridDim.x * RR * 128) {
          const int offset = ((k / C) + (k % C) * p.Lp) * p.Lp + pad;
          *reinterpret_cast<uint4*>(p.a + offset) = make_uint4(0, 0, 0, 0);
          *reinterpret_cast<uint4*>(p.b + offset) = make_uint4(0, 0, 0, 0);
        }
      }
    }
  }
  // Who runs which tile (WARP e149e7ab; the same tiles and bytes). At most two rounds: group wg of block b starts at b + wg * grid, so
  // the last round's tiles spread over the blocks. More rounds and a last one of at most half a tile a block, no edge tiles: leftover
  // tile j goes to group 0 of block j (400 tokens: 2,800 tiles = 7 rounds of 396 and 28 over). LF_TIN90_DEAL=0: b * RR + wg throughout
#ifndef LF_TIN90_DEAL
#define LF_TIN90_DEAL 1
#endif
  const int stride = (int)gridDim.x * RR;
  const int first = (LF_TIN90_DEAL && p.tiles <= 2 * stride) ? (int)blockIdx.x + wg * (int)gridDim.x : (int)blockIdx.x * RR + wg;
  const int qFull = p.tiles / stride, fLeft = p.tiles - qFull * stride;
  const bool spread = LF_TIN90_DEAL && !EDGE && p.tiles > 2 * stride && fLeft > 0 && 2 * fLeft <= (int)gridDim.x;
  const int nIter = spread ? qFull + ((wg == 0 && (int)blockIdx.x < fLeft) ? 1 : 0)
                           : first < p.tiles ? (p.tiles - first + stride - 1) / stride : 0;
  auto tileOf = [&](int k) { return spread && k == qFull ? qFull * stride + (int)blockIdx.x : first + k * stride; };
  const bool issuer = wiw == 0 && lane == 0;
  const CUtensorMap *maEdge = &p.ma, *mbEdge = &p.mb;
  int body = p.tiles;
  if constexpr (EDGE) { maEdge = &p.aEdge; mbEdge = &p.bEdge; body = p.body; }
  const int edgeCnt = EDGE ? (p.tiles - body) : 0;
  const int remW = p.tiles % stride;
  const bool useErot = EDGE && p.edgeRot && p.tiles > stride && remW > 0 && edgeCnt > 0 && edgeCnt <= (stride - remW);
  const int erotLo = useErot ? (p.tiles - stride) : p.tiles;
  const int erotHi = erotLo + edgeCnt;
  auto mapBodyRow = [&](int iRaw) {
    if constexpr (P16) {
      if (iRaw < p.L) {
        const int r = iRaw + p.rowShift;
        return r >= p.L ? r - p.L : r;
      }
    }
    return iRaw;
  };
  auto divTilesRow = [&](int bt, int& iq, int& irem) {
    if (p.trMul) {
      iq = (int)(__umulhi((uint32_t)bt, p.trMul) >> p.trSh);
      irem = bt - iq * p.tilesRow;
    } else {
      iq = bt; irem = 0;
    }
  };
  auto issue = [&](int k) {
    const int t = tileOf(k), s = wg * NST + (k % NST);
    const bool tail = EDGE && (useErot ? (t >= erotLo && t < erotHi) : (t >= body));
    const int bt = (useErot && t >= erotHi) ? (t - edgeCnt) : t;
    int bq = 0, br = 0;
    if (!tail) divTilesRow(bt, bq, br);
    const int i = tail ? 4 * (useErot ? (t - erotLo) : (t - body)) : mapBodyRow(bq);
    const int j0 = tail ? p.tilesRow * 64 : br * 64;
    const uint32_t st = su(smem) + s * STG;
    barExpect(full + s, STG);
#pragma unroll
    for (int sl = 0; sl < 2; ++sl)
      asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                   :: "r"(st + sl * 8192), "l"(tail ? &p.mt : &p.mp), "r"(su(full + s)), "r"(64 * sl), "r"(p.T && !tail ? i : j0), "r"(p.T && !tail ? j0 : i) : "memory");
  };
  auto store3 = [&](const CUtensorMap* m, uint32_t src, int c0, int c1, int c2) {
    asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n" :: "l"(m), "r"(src), "r"(c0), "r"(c1), "r"(c2) : "memory");
  };
  if (issuer) for (int k = 0; k < NST && k < nIter; ++k) issue(k);
  if (p.wLate <= 0) barWait(wBar, 0);
  const uint64_t dw = desc(su(sW));
  const uint32_t wlo = (uint32_t)dw, whi = (uint32_t)(dw >> 32);
  auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
  auto step = [&](int k, auto tailTag) {
    constexpr bool tail = decltype(tailTag)::value;
    const int t = tileOf(k), s = wg * NST + (k % NST);
    const int bt = (useErot && t >= erotHi) ? (t - edgeCnt) : t;
    int bq = 0, br = 0;
    if constexpr (!tail) divTilesRow(bt, bq, br);
    const int i = tail ? 4 * (useErot ? (t - erotLo) : (t - body)) : mapBodyRow(bq);
    const int j0 = tail ? p.tilesRow * 64 : br * 64;
    const uint32_t st = su(smem) + s * STG;
    uint8_t* stp = smem + s * STG;
    // this thread's two positions and their masks (a position past the chain: 0)
    const int row = i + (tail ? wiw : 0);
    const int jA = j0 + (tail ? 0 : 16 * wiw) + g, jB = jA + 8;
    float mA = 0.f, mB = 0.f;
    if (!p.mask) {
      mA = (row < p.L && jA < p.L) ? 1.f : 0.f;
      mB = (row < p.L && jB < p.L) ? 1.f : 0.f;
    } else if (row < p.L) {
      if (jA < p.L) mA = p.mask[p.T ? (size_t)jA * p.L + row : (size_t)row * p.L + jA];
      if (jB < p.L) mB = p.mask[p.T ? (size_t)jB * p.L + row : (size_t)row * p.L + jB];
    }
    float accP[64], accG[64];          // (each product's first step overwrites them: mmaRS0)
    barWait(full + s, (k / NST) & 1);
    // ---- the pair tile ([64 positions][64 channels] twice, swizzled) into the A fragments, then the LayerNorm in registers
    uint32_t fa[KS][4];
    {
      const int m = lane >> 3, r8 = lane & 7;
      const uint32_t row = 16 * wiw + 8 * (m & 1) + r8;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const uint32_t chunk = 2 * (ks & 3) + (m >> 1);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(fa[ks][0]), "=r"(fa[ks][1]), "=r"(fa[ks][2]), "=r"(fa[ks][3]) : "r"(st + (ks >> 2) * 8192 + row * 128 + ((chunk ^ (row & 7)) << 4)) : "memory");
      }
      float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
#if !defined(AF3_TIN_FAST) || AF3_TIN_FAST
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const float a0 = bflo(fa[ks][0]), a1 = bfhi(fa[ks][0]), a2 = bflo(fa[ks][2]), a3 = bfhi(fa[ks][2]);
        const float b0 = bflo(fa[ks][1]), b1 = bfhi(fa[ks][1]), b2 = bflo(fa[ks][3]), b3 = bfhi(fa[ks][3]);
        sa += (a0 + a1) + (a2 + a3);
        va = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, va))));
        sb += (b0 + b1) + (b2 + b3);
        vb = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, fmaf(b3, b3, vb))));
      }
      sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
      sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
      va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
      vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
      const float meanA = sa * (1.f / tin90::C), meanB = sb * (1.f / tin90::C);
      const float rA = rsqrtf(fmaxf(fmaf(-meanA, meanA, va * (1.f / tin90::C)), 0.f) + 1e-5f);
      const float rB = rsqrtf(fmaxf(fmaf(-meanB, meanB, vb * (1.f / tin90::C)), 0.f) + 1e-5f);
      if constexpr (FOLD) {
        const float mArA = fmaf(-meanA, rA, 0.25f), mBrB = fmaf(-meanB, rB, 0.25f);
        const bool straight = E8 && !p.lnhW;      // (straight to e4m3; with the pair logits to make, f16 first and converted after them)
        if constexpr (E8) {
          if (straight) {
#pragma unroll
            for (int ks = 0; ks < KS; ++ks) {
              fa[ks][0] = tinE8x2(fmaf(bflo(fa[ks][0]), rA, mArA), fmaf(bfhi(fa[ks][0]), rA, mArA));
              fa[ks][1] = tinE8x2(fmaf(bflo(fa[ks][1]), rB, mBrB), fmaf(bfhi(fa[ks][1]), rB, mBrB));
              fa[ks][2] = tinE8x2(fmaf(bflo(fa[ks][2]), rA, mArA), fmaf(bfhi(fa[ks][2]), rA, mArA));
              fa[ks][3] = tinE8x2(fmaf(bflo(fa[ks][3]), rB, mBrB), fmaf(bfhi(fa[ks][3]), rB, mBrB));
            }
          }
        }
        if (!straight)
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          fa[ks][0] = trim16::row<HACC && P16, RF3_TRIM>(packH(fmaf(bflo(fa[ks][0]), rA, trim16::off<HACC && P16, RF3_TRIM>(mArA)), fmaf(bfhi(fa[ks][0]), rA, trim16::off<HACC && P16, RF3_TRIM>(mArA))));
          fa[ks][1] = trim16::row<HACC && P16, RF3_TRIM>(packH(fmaf(bflo(fa[ks][1]), rB, trim16::off<HACC && P16, RF3_TRIM>(mBrB)), fmaf(bfhi(fa[ks][1]), rB, trim16::off<HACC && P16, RF3_TRIM>(mBrB))));
          fa[ks][2] = trim16::row<HACC && P16, RF3_TRIM>(packH(fmaf(bflo(fa[ks][2]), rA, trim16::off<HACC && P16, RF3_TRIM>(mArA)), fmaf(bfhi(fa[ks][2]), rA, trim16::off<HACC && P16, RF3_TRIM>(mArA))));
          fa[ks][3] = trim16::row<HACC && P16, RF3_TRIM>(packH(fmaf(bflo(fa[ks][3]), rB, trim16::off<HACC && P16, RF3_TRIM>(mBrB)), fmaf(bfhi(fa[ks][3]), rB, trim16::off<HACC && P16, RF3_TRIM>(mBrB))));
        }
      } else {
        const float mArA = -meanA * rA, mBrB = -meanB * rB;
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          const int k0 = 16 * ks + 2 * q;
          const float2 g0 = *reinterpret_cast<const float2*>(sG + k0), c0 = *reinterpret_cast<const float2*>(sB + k0);
          const float2 g1 = *reinterpret_cast<const float2*>(sG + k0 + 8), c1 = *reinterpret_cast<const float2*>(sB + k0 + 8);
          fa[ks][0] = packH(fmaf(fmaf(bflo(fa[ks][0]), rA, mArA), g0.x, c0.x), fmaf(fmaf(bfhi(fa[ks][0]), rA, mArA), g0.y, c0.y));
          fa[ks][1] = packH(fmaf(fmaf(bflo(fa[ks][1]), rB, mBrB), g0.x, c0.x), fmaf(fmaf(bfhi(fa[ks][1]), rB, mBrB), g0.y, c0.y));
          fa[ks][2] = packH(fmaf(fmaf(bflo(fa[ks][2]), rA, mArA), g1.x, c1.x), fmaf(fmaf(bfhi(fa[ks][2]), rA, mArA), g1.y, c1.y));
          fa[ks][3] = packH(fmaf(fmaf(bflo(fa[ks][3]), rB, mBrB), g1.x, c1.x), fmaf(fmaf(bfhi(fa[ks][3]), rB, mBrB), g1.y, c1.y));
        }
      }
#else
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        sa += (bflo(fa[ks][0]) + bfhi(fa[ks][0])) + (bflo(fa[ks][2]) + bfhi(fa[ks][2]));
        sb += (bflo(fa[ks][1]) + bfhi(fa[ks][1])) + (bflo(fa[ks][3]) + bfhi(fa[ks][3]));
      }
      sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
      sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
      const float meanA = sa * (1.f / tin90::C), meanB = sb * (1.f / tin90::C);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        float d;
        d = bflo(fa[ks][0]) - meanA; va = fmaf(d, d, va); d = bfhi(fa[ks][0]) - meanA; va = fmaf(d, d, va);
        d = bflo(fa[ks][2]) - meanA; va = fmaf(d, d, va); d = bfhi(fa[ks][2]) - meanA; va = fmaf(d, d, va);
        d = bflo(fa[ks][1]) - meanB; vb = fmaf(d, d, vb); d = bfhi(fa[ks][1]) - meanB; vb = fmaf(d, d, vb);
        d = bflo(fa[ks][3]) - meanB; vb = fmaf(d, d, vb); d = bfhi(fa[ks][3]) - meanB; vb = fmaf(d, d, vb);
      }
      va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
      vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
      const float rA = rsqrtf(va * (1.f / tin90::C) + 1e-5f), rB = rsqrtf(vb * (1.f / tin90::C) + 1e-5f);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const int k0 = 16 * ks + 2 * q;
        const float2 g0 = *reinterpret_cast<const float2*>(sG + k0), c0 = *reinterpret_cast<const float2*>(sB + k0);
        const float2 g1 = *reinterpret_cast<const float2*>(sG + k0 + 8), c1 = *reinterpret_cast<const float2*>(sB + k0 + 8);
        fa[ks][0] = packH(fmaf((bflo(fa[ks][0]) - meanA) * rA, g0.x, c0.x), fmaf((bfhi(fa[ks][0]) - meanA) * rA, g0.y, c0.y));
        fa[ks][1] = packH(fmaf((bflo(fa[ks][1]) - meanB) * rB, g0.x, c0.x), fmaf((bfhi(fa[ks][1]) - meanB) * rB, g0.y, c0.y));
        fa[ks][2] = packH(fmaf((bflo(fa[ks][2]) - meanA) * rA, g1.x, c1.x), fmaf((bfhi(fa[ks][2]) - meanA) * rA, g1.y, c1.y));
        fa[ks][3] = packH(fmaf((bflo(fa[ks][3]) - meanB) * rB, g1.x, c1.x), fmaf((bfhi(fa[ks][3]) - meanB) * rB, g1.y, c1.y));
      }
#endif
    }
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);
    // Three warpgroups fit by interleaving 64 projection columns with
    // their 64 gates. One accumulator holds both. Two pieces fill one
    // block of 64 channels of a and b, stored together just as before.
    constexpr bool interleaved = RR == 3;
    auto planes = [&](auto tag) {
      constexpr int piece = decltype(tag)::value;
      constexpr int blk = interleaved ? piece / 2 : piece;
      constexpr int off = interleaved ? (piece & 1) * 8 : 0;
      constexpr int count = interleaved ? 8 : 16;
      constexpr bool store = !interleaved || (piece & 1);
      fenceF(accP);
      if constexpr (!interleaved) fenceF(accG);
      const float* gates = interleaved ? accP + 32 : accG;
      if constexpr (P16) {
        // bf16 planes: a 16-bit element is ONE token, so a channel's sixteen tokens of the warp are two matrices (rows g, then
        // rows g + 8) laid side by side - the tokens in their natural order. [64 channels][64 positions] bf16 a (8 KB), then b:
        // With three warpgroups reuse the input stage after the first
        // block drains. Two warpgroups have room for a second buffer.
        if constexpr (!interleaved || piece == 2) {
          if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
          barSync(1 + wg);
        }
        const uint32_t sP = !interleaved && blk ? su(smem) + (uint32_t)(LY::PL_O + wg * STG) : st;
        const uint32_t mrow = lane & 7, mch = mrow >> 1;
        const uint32_t hmA = packB2(0.5f * mA, 0.5f * mA), hmB = packB2(0.5f * mB, 0.5f * mB);
#pragma unroll
        for (int n4 = 0; n4 < count; n4 += 4) {
          uint32_t pA[4], pB[4], nan = 0;   // (nan: as below: the rounding flips a sign only on a NaN)
#pragma unroll
          for (int m = 0; m < 4; ++m) {
            const int nb = n4 + m;
            const int nbb = SWZ ? (nb ^ 1) : nb;
            float2 bp = make_float2(0.f, 0.f), bg = bp;
            if constexpr (!FOLD) {
              // Interleaved: blk*128 + 8*off == 64*piece; x/y are the even/odd columns.
              // Load only this fragment here, never the 512 biases into shared memory.
              if ((AF2_BIAS || !interleaved) && p.bias) { bp = __ldg(reinterpret_cast<const float2*>(p.bias + blk * 128 + 8 * (off + nb) + 2 * q)); bg = __ldg(reinterpret_cast<const float2*>(p.bias + 256 + blk * 128 + 8 * (off + nb) + 2 * q)); }
            }
            auto maskBf2 = [&](uint32_t u) -> uint32_t {
              if (p.bfMask == 0xffffffffu) return u;
              const uint32_t r = (u + 0x00010001u + ((u >> 2) & 0x00010001u)) & p.bfMask; nan |= r ^ u; return r;
            };
            if (!AF2_BIAS && p.pk && (FOLD || !p.bias)) {
              auto gate2 = [](float p0, float p1, float g0, float g1, uint32_t hm) {
                uint32_t t, r;
                asm("{\n .reg .b32 h;\n mul.rn.bf16x2 h, %1, %2;\n tanh.approx.bf16x2 %0, h;\n}\n" : "=r"(t) : "r"(packB2(g0, g1)), "r"(0x3F003F00u));
                asm("fma.rn.bf16x2 %0, %1, %2, %2;\n" : "=r"(t) : "r"(t), "r"(hm));
                asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(r) : "r"(packB2(p0, p1)), "r"(t));
                return r;
              };
              pA[m] = maskBf2(gate2(accP[4 * nb], accP[4 * nbb + 1], gates[4 * nb], gates[4 * nbb + 1], hmA));
              pB[m] = maskBf2(gate2(accP[4 * nb + 2], accP[4 * nbb + 3], gates[4 * nb + 2], gates[4 * nbb + 3], hmB));
            } else {
              pA[m] = maskBf2(packB2((accP[4 * nb] + bp.x) * sg(gates[4 * nb] + bg.x) * mA, (accP[4 * nbb + 1] + bp.y) * sg(gates[4 * nbb + 1] + bg.y) * mA));
              pB[m] = maskBf2(packB2((accP[4 * nb + 2] + bp.x) * sg(gates[4 * nb + 2] + bg.x) * mB, (accP[4 * nbb + 3] + bp.y) * sg(gates[4 * nbb + 3] + bg.y) * mB));
            }
          }
          if (nan & 0x80008000u) pA[0] = 0x7fff7fffu;
          if constexpr (SWZ) {
            const uint32_t chLoc = (4u * (uint32_t)(lane >> 3) + mch) ^ (4u * (mrow & 1));
            const uint32_t ch = 4u * (uint32_t)(off + n4) + chLoc;
            const uint32_t rowBase = sP + ((mrow & 1) ? 8192u : 0u) + ch * 128u;
            const uint32_t colA = (2u * wiw) ^ (tail ? 0u : (chLoc & 7u));
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(rowBase + 16u * colA), "r"(pA[0]), "r"(pA[1]), "r"(pA[2]), "r"(pA[3]) : "memory");
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(rowBase + 16u * (colA ^ 1u)), "r"(pB[0]), "r"(pB[1]), "r"(pB[2]), "r"(pB[3]) : "memory");
          } else {
            const uint32_t ch = 4u * (uint32_t)(off + n4 + (lane >> 3)) + mch;
            const uint32_t at = sP + ((mrow & 1) ? 8192u : 0u) + ch * 128u + 32u * wiw;
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(at), "r"(pA[0]), "r"(pA[1]), "r"(pA[2]), "r"(pA[3]) : "memory");
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(at + 16u), "r"(pB[0]), "r"(pB[1]), "r"(pB[2]), "r"(pB[3]) : "memory");
          }
        }
        if constexpr (!store) return;
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        barSync(1 + wg);
        if (issuer) {
          store3(tail ? maEdge : &p.ma, sP, j0, i, 64 * blk); store3(tail ? mbEdge : &p.mb, sP + 8192u, j0, i, 64 * blk);
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        }
        return;
      }
      bool wideEdge = false;
      if constexpr (EDGE && tail && !P16 && interleaved) {
        wideEdge = isWideEdge(p);
        if (wideEdge) {
          if constexpr (piece == 0) {
            const int tidW = (wiw << 5) | lane;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
              *reinterpret_cast<uint4*>(stp + ((u * 128 + tidW) << 5) + 16) = make_uint4(0, 0, 0, 0);
            }
          } else if constexpr (piece == 2) {
            if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
            barSync(1 + wg);
          }
        }
      }
      uint8_t* sA = wideEdge ? stp : (stp + blk * 8192);      // [64 channels][64 positions] a, then b
      // a 16-bit element is one channel's two tokens (rows g and g + 8), so stmatrix.trans lays the warp's 16 tokens of a channel
      // down at once, in the order (0, 8, 1, 9, ...): the planes' token axis is the one the contraction sums over and a and b take
      // the same order, so the product is what it was. A matrix is one 8-column block - four a channels and their four b's - and
      // each of its rows goes where this lane says: row 2 t the a plane's channel, row 2 t + 1 the b plane's
      const uint32_t mrow = lane & 7, mch = mrow >> 1;
      const uint32_t hmAB = packH(0.5f * mA, 0.5f * mB);
#if !defined(AF3_TIN_FAST) || AF3_TIN_FAST
      if (!AF2_BIAS && p.pk && (FOLD || !p.bias)) {
#pragma unroll
        for (int n4 = 0; n4 < count; n4 += 4) {
          uint32_t pk[4];
#pragma unroll
          for (int m = 0; m < 4; ++m) {
            const int nb = n4 + m;
            auto gateE8 = [](float p0, float p1, float g0, float g1, uint32_t hm) -> uint16_t {
              uint32_t h, t, r;
              asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h) : "r"(packH(g0, g1)), "r"(0x38003800u));
              asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t) : "r"(h));
              asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(t) : "r"(t), "r"(hm));
              asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(packH(p0, p1)), "r"(t));
              uint16_t e;
              asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e) : "r"(r));
              return e;
            };
            const uint16_t ea = gateE8(accP[4 * nb], accP[4 * nb + 2], gates[4 * nb], gates[4 * nb + 2], hmAB);
            const int nbb = SWZ ? (nb ^ 1) : nb;
            const uint16_t eb = gateE8(accP[4 * nbb + 1], accP[4 * nbb + 3], gates[4 * nbb + 1], gates[4 * nbb + 3], hmAB);
            pk[m] = (uint32_t)ea | ((uint32_t)eb << 16);
          }
          if constexpr (SWZ) {
            const uint32_t ch = (4u * (uint32_t)(lane >> 3) + mch) ^ (4u * (mrow & 1));
            const uint32_t at = wideEdge
                ? (((mrow & 1) ? 8192u : 0u) + 128u * ch + 32u * wiw + 512u * (uint32_t)(off + n4))
                : (((mrow & 1) ? 4096u : 0u) + 64u * ch + 16u * (wiw ^ (tail ? 0u : ((ch >> 1) & 3u))) + 256u * (uint32_t)(off + n4));
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n"
                         :: "r"(su(sA) + at), "r"(pk[0]), "r"(pk[1]), "r"(pk[2]), "r"(pk[3]) : "memory");
          } else {
            const uint32_t ch = 4u * (uint32_t)(off + n4 + (lane >> 3)) + mch;
            const uint32_t at = wideEdge
                ? (((mrow & 1) ? 8192u : 0u) + ch * 128u + 32u * wiw)
                : (((mrow & 1) ? 4096u : 0u) + ch * 64u + 16u * wiw);
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n"
                         :: "r"(su(sA) + at), "r"(pk[0]), "r"(pk[1]), "r"(pk[2]), "r"(pk[3]) : "memory");
          }
        }
      } else
#endif
      {
#pragma unroll
        for (int n4 = 0; n4 < count; n4 += 4) {
          uint32_t pk[4];
#pragma unroll
          for (int m = 0; m < 4; ++m) {
            const int nb = n4 + m;
            float2 bp = make_float2(0.f, 0.f), bg = bp;      // (this thread's two columns of the block: a's channel and b's)
            if ((AF2_BIAS || !interleaved) && p.bias) { bp = __ldg(reinterpret_cast<const float2*>(p.bias + blk * 128 + 8 * (off + nb) + 2 * q)); bg = __ldg(reinterpret_cast<const float2*>(p.bias + 256 + blk * 128 + 8 * (off + nb) + 2 * q)); }
            const __nv_fp8x2_e4m3 ea(make_float2((accP[4 * nb] + bp.x) * sg(gates[4 * nb] + bg.x) * mA, (accP[4 * nb + 2] + bp.x) * sg(gates[4 * nb + 2] + bg.x) * mB));
            const __nv_fp8x2_e4m3 eb(make_float2((accP[4 * nb + 1] + bp.y) * sg(gates[4 * nb + 1] + bg.y) * mA, (accP[4 * nb + 3] + bp.y) * sg(gates[4 * nb + 3] + bg.y) * mB));
            pk[m] = (uint32_t)(*reinterpret_cast<const uint16_t*>(&ea)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(&eb)) << 16);
          }
          const uint32_t ch = 4u * (uint32_t)(off + n4 + (lane >> 3)) + mch;
          const uint32_t colW = SWZ ? (wiw ^ (tail ? 0u : ((ch >> 1) & 3u))) : wiw;
          const uint32_t at = wideEdge
              ? (((mrow & 1) ? 8192u : 0u) + ch * 128u + 32u * wiw)
              : (((mrow & 1) ? 4096u : 0u) + ch * 64u + 16u * colW);
          asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n"
                       :: "r"(su(sA) + at), "r"(pk[0]), "r"(pk[1]), "r"(pk[2]), "r"(pk[3]) : "memory");
        }
      }
      if constexpr (!store) return;
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      barSync(1 + wg);
      if (issuer) {
        store3(tail ? maEdge : &p.ma, su(sA), j0, i, 64 * blk);
        store3(tail ? mbEdge : &p.mb, su(sA) + (wideEdge ? 8192u : 4096u), j0, i, 64 * blk);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }
    };
    auto project = [&](auto tag) {
      constexpr int piece = decltype(tag)::value;
      wgFence();
      prod<piece, LY::WCH>(accP, fa, wlo, whi);
      if constexpr (!interleaved) prod<piece + 2, LY::WCH>(accG, fa, wlo, whi);
      wgCommit();
      wgWait0();
      planes(tag);
    };
    // (OPUS da55884f, LNH -> tin90K: pair logits off the zero-sum folded fa fragments via mma.sync m16n8k16 before WGMMA)
    if constexpr (FOLD && RR == 3) {
      if (p.lnhW) {
        float la[2][4];
#pragma unroll
        for (int nb = 0; nb < 2; ++nb) {
          const uint32_t* w = reinterpret_cast<const uint32_t*>(wln[nb]);
          la[nb][0] = la[nb][1] = la[nb][2] = la[nb][3] = 0.f;
#pragma unroll
          for (int ks = 0; ks < KS; ++ks) {
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(la[nb][0]), "+f"(la[nb][1]), "+f"(la[nb][2]), "+f"(la[nb][3])
                         : "r"(fa[ks][0]), "r"(fa[ks][1]), "r"(fa[ks][2]), "r"(fa[ks][3]), "r"(w[2 * ks]), "r"(w[2 * ks + 1]));
          }
        }
        if (row < p.L) {
          const size_t posA = p.T ? (size_t)jA * p.L + row : (size_t)row * p.L + jA;
          const size_t posB = p.T ? (size_t)jB * p.L + row : (size_t)row * p.L + jB;
          if (p.lnhOut16) {
            constexpr float L2E = 1.4426950408889634f;
#pragma unroll
            for (int nb = 0; nb < 2; ++nb) {
              half* o = p.lnhOut16 + (size_t)(8 * nb + 2 * q) * (size_t)p.lnhStride;
              if (jA < p.L) { o[posA] = __float2half_rn(la[nb][0] * L2E); o[(size_t)p.lnhStride + posA] = __float2half_rn(la[nb][1] * L2E); }
              if (jB < p.L) { o[posB] = __float2half_rn(la[nb][2] * L2E); o[(size_t)p.lnhStride + posB] = __float2half_rn(la[nb][3] * L2E); }
            }
          } else {
#pragma unroll
            for (int nb = 0; nb < 2; ++nb) {
              float* o = p.lnhOut + (size_t)(8 * nb + 2 * q) * (size_t)p.lnhStride;
              if (jA < p.L) { o[posA] = la[nb][0]; o[(size_t)p.lnhStride + posA] = la[nb][1]; }
              if (jB < p.L) { o[posB] = la[nb][2]; o[(size_t)p.lnhStride + posB] = la[nb][3]; }
            }
          }
        }
      }
    }
    if (k == 0 && p.wLate > 0) barWait(wBar, 0);
    if constexpr (N64PP && FOLD && PK && HACC && interleaved) {
      // OPUS 3bfa609a + NEON P16: N64PP + HACC with Wgate pre-scaled 0.5f in packed4iFolded64<true> (zero 0.5 HMUL2, 16-reg accumulators).
      auto planes64H = [&](auto pcTag, uint32_t (&acc)[16]) {
        constexpr int pc = decltype(pcTag)::value, Gp = pc >> 1, n4 = (pc & 1) * 4, blk = pc >> 2;
        fenceR16(acc);
        if constexpr (P16) {
          if constexpr (pc == 4) {
            if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
            barSync(1 + wg);
          }
          const uint32_t mrow = lane & 7, mch = mrow >> 1;
          const uint32_t hmA = packH(0.5f * trim16::PSC<RF3_TRIM> * mA, 0.5f * trim16::PSC<RF3_TRIM> * mA), hmB = packH(0.5f * trim16::PSC<RF3_TRIM> * mB, 0.5f * trim16::PSC<RF3_TRIM> * mB);
          uint32_t pA[4], pB[4], nan = 0;   // (nan: a NaN is 0x7fff here and rounds to -0, the one value whose sign the rounding flips: put back below)
          auto gate2H = [](uint32_t p2, uint32_t g2, uint32_t hm) {
            uint32_t t, r;
            asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t) : "r"(g2));
            asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(t) : "r"(t), "r"(hm));
            if constexpr (trim16::planes<RF3_TRIM>) r = trim16::gated(p2, t);
            else asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(p2), "r"(t));
            const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&r));
            return packB2(f.x, f.y);
          };
#pragma unroll
          for (int m = 0; m < 4; ++m) {
            const int nb = m, nbb = SWZ ? (nb ^ 1) : nb, ng = m + 4, ngb = SWZ ? (ng ^ 1) : ng;
            const uint32_t pa = SWZ ? __byte_perm(acc[2 * nb],     acc[2 * nbb],     0x7610u) : acc[2 * nb];
            const uint32_t pb = SWZ ? __byte_perm(acc[2 * nb + 1], acc[2 * nbb + 1], 0x7610u) : acc[2 * nb + 1];
            const uint32_t ga = SWZ ? __byte_perm(acc[2 * ng],     acc[2 * ngb],     0x7610u) : acc[2 * ng];
            const uint32_t gb = SWZ ? __byte_perm(acc[2 * ng + 1], acc[2 * ngb + 1], 0x7610u) : acc[2 * ng + 1];
            auto maskBf2 = [&](uint32_t u) -> uint32_t {
              if constexpr (trim16::planes<RF3_TRIM>) return trim16::plane(u);
              if (p.bfMask == 0xffffffffu) return u;
              const uint32_t r = (u + 0x00010001u + ((u >> 2) & 0x00010001u)) & p.bfMask; nan |= r ^ u; return r;
            };
            pA[m] = maskBf2(gate2H(pa, ga, hmA));
            pB[m] = maskBf2(gate2H(pb, gb, hmB));
          }
          if (nan & 0x80008000u) pA[0] = 0x7fff7fffu;
          if constexpr (SWZ) {
            const uint32_t chLoc = (4u * (uint32_t)(lane >> 3) + mch) ^ (4u * (mrow & 1));
            const uint32_t ch = 4u * (uint32_t)(8 * (Gp & 1) + n4) + chLoc;
            const uint32_t rowBase = st + ((mrow & 1) ? 8192u : 0u) + ch * 128u;
            const uint32_t colA = (2u * wiw) ^ (tail ? 0u : (chLoc & 7u));
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(rowBase + 16u * colA), "r"(pA[0]), "r"(pA[1]), "r"(pA[2]), "r"(pA[3]) : "memory");
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(rowBase + 16u * (colA ^ 1u)), "r"(pB[0]), "r"(pB[1]), "r"(pB[2]), "r"(pB[3]) : "memory");
          } else {
            const uint32_t ch = 4u * (uint32_t)(8 * (Gp & 1) + n4 + (lane >> 3)) + mch;
            const uint32_t at = st + ((mrow & 1) ? 8192u : 0u) + ch * 128u + 32u * wiw;
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(at), "r"(pA[0]), "r"(pA[1]), "r"(pA[2]), "r"(pA[3]) : "memory");
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(at + 16u), "r"(pB[0]), "r"(pB[1]), "r"(pB[2]), "r"(pB[3]) : "memory");
          }
          if constexpr (pc == 3 || pc == 7) {
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            barSync(1 + wg);
            if (issuer) {
              store3(tail ? maEdge : &p.ma, st, j0, i, 64 * blk);
              store3(tail ? mbEdge : &p.mb, st + 8192u, j0, i, 64 * blk);
              asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
            }
          }
        } else {
          uint8_t* sA = stp + blk * 8192;
          const uint32_t mrow = lane & 7, mch = mrow >> 1;
          const uint32_t hmA = packH(0.5f * mA, 0.5f * mA), hmB = packH(0.5f * mB, 0.5f * mB);
          uint32_t wAB[4];
          auto gateE8H = [](uint32_t p2, uint32_t g2, uint32_t hm) -> uint16_t {
            uint32_t t, r;
            asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t) : "r"(g2));
            asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(t) : "r"(t), "r"(hm));
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(p2), "r"(t));
            uint16_t e;
            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e) : "r"(r));
            return e;
          };
#pragma unroll
          for (int m = 0; m < 4; ++m) {
            const uint16_t eA = gateE8H(acc[2 * m],     acc[2 * (m + 4)],     hmA);
            const uint16_t eB = gateE8H(acc[2 * m + 1], acc[2 * (m + 4) + 1], hmB);
            wAB[m] = (uint32_t)eA | ((uint32_t)eB << 16);
          }
          uint32_t pk[4];
#pragma unroll
          for (int m = 0; m < 4; ++m) {
            const int mb = SWZ ? (m ^ 1) : m;
            pk[m] = __byte_perm(wAB[m], wAB[mb], 0x7520u);
          }
          if constexpr (SWZ) {
            const uint32_t ch = (4u * (uint32_t)(lane >> 3) + mch) ^ (4u * (mrow & 1));
            const uint32_t at = ((mrow & 1) ? 4096u : 0u) + 64u * ch + 16u * (wiw ^ (tail ? 0u : ((ch >> 1) & 3u))) + 2048u * (uint32_t)(Gp & 1) + 256u * (uint32_t)n4;
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n"
                         :: "r"(su(sA) + at), "r"(pk[0]), "r"(pk[1]), "r"(pk[2]), "r"(pk[3]) : "memory");
          } else {
            const uint32_t ch = 4u * (uint32_t)(8 * (Gp & 1) + n4 + (lane >> 3)) + mch;
            const uint32_t at = ((mrow & 1) ? 4096u : 0u) + ch * 64u + 16u * wiw;
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n"
                         :: "r"(su(sA) + at), "r"(pk[0]), "r"(pk[1]), "r"(pk[2]), "r"(pk[3]) : "memory");
          }
          if constexpr (pc == 3 || pc == 7) {
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            barSync(1 + wg);
            if (issuer) {
              store3(tail ? maEdge : &p.ma, su(sA), j0, i, 64 * blk);
              store3(tail ? mbEdge : &p.mb, su(sA) + 4096u, j0, i, 64 * blk);
              asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
            }
          }
        }
      };
      uint32_t accAH[16], accBH[16];
      if constexpr (E8) {
        if (p.lnhW) {
#pragma unroll
          for (int ks = 0; ks < KS; ++ks)
#pragma unroll
            for (int r = 0; r < 4; ++r) fa[ks][r] = tinE8h2(fa[ks][r]);
        }
        uint32_t fa8[4][4];
        tinE8Frag(fa8, fa);
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) fenceR4(fa8[jj]);
        wgFence(); prod64E8<0>(accAH, fa8, wlo, whi); wgCommit();
        wgFence(); prod64E8<1>(accBH, fa8, wlo, whi); wgCommit(); wgWait1(); planes64H(std::integral_constant<int, 0>{}, accAH);
        wgFence(); prod64E8<2>(accAH, fa8, wlo, whi); wgCommit(); wgWait1(); planes64H(std::integral_constant<int, 1>{}, accBH);
        wgFence(); prod64E8<3>(accBH, fa8, wlo, whi); wgCommit(); wgWait1(); planes64H(std::integral_constant<int, 2>{}, accAH);
        wgFence(); prod64E8<4>(accAH, fa8, wlo, whi); wgCommit(); wgWait1(); planes64H(std::integral_constant<int, 3>{}, accBH);
        wgFence(); prod64E8<5>(accBH, fa8, wlo, whi); wgCommit(); wgWait1(); planes64H(std::integral_constant<int, 4>{}, accAH);
        wgFence(); prod64E8<6>(accAH, fa8, wlo, whi); wgCommit(); wgWait1(); planes64H(std::integral_constant<int, 5>{}, accBH);
        wgFence(); prod64E8<7>(accBH, fa8, wlo, whi); wgCommit(); wgWait1(); planes64H(std::integral_constant<int, 6>{}, accAH);
        wgWait0();
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) fenceR4(fa8[jj]);      // (the fragments live until the last product has retired)
        planes64H(std::integral_constant<int, 7>{}, accBH);
      } else {
      wgFence(); prod64H<0, LY::WCH>(accAH, fa, wlo, whi); wgCommit();
      wgFence(); prod64H<1, LY::WCH>(accBH, fa, wlo, whi); wgCommit(); wgWait1(); planes64H(std::integral_constant<int, 0>{}, accAH);
      wgFence(); prod64H<2, LY::WCH>(accAH, fa, wlo, whi); wgCommit(); wgWait1(); planes64H(std::integral_constant<int, 1>{}, accBH);
      wgFence(); prod64H<3, LY::WCH>(accBH, fa, wlo, whi); wgCommit(); wgWait1(); planes64H(std::integral_constant<int, 2>{}, accAH);
      wgFence(); prod64H<4, LY::WCH>(accAH, fa, wlo, whi); wgCommit(); wgWait1(); planes64H(std::integral_constant<int, 3>{}, accBH);
      wgFence(); prod64H<5, LY::WCH>(accBH, fa, wlo, whi); wgCommit(); wgWait1(); planes64H(std::integral_constant<int, 4>{}, accAH);
      wgFence(); prod64H<6, LY::WCH>(accAH, fa, wlo, whi); wgCommit(); wgWait1(); planes64H(std::integral_constant<int, 5>{}, accBH);
      wgFence(); prod64H<7, LY::WCH>(accBH, fa, wlo, whi); wgCommit(); wgWait1(); planes64H(std::integral_constant<int, 6>{}, accAH);
      wgWait0(); planes64H(std::integral_constant<int, 7>{}, accBH);
      }
    } else if constexpr (HACC && !P16 && FOLD && interleaved && !GATE && !N64PP) {
      auto lowsH = [](uint32_t a, uint32_t b) -> uint32_t {
        __half2 r = __lows2half2(*reinterpret_cast<const __half2*>(&a), *reinterpret_cast<const __half2*>(&b));
        return *reinterpret_cast<const uint32_t*>(&r);
      };
      auto highsH = [](uint32_t a, uint32_t b) -> uint32_t {
        __half2 r = __highs2half2(*reinterpret_cast<const __half2*>(&a), *reinterpret_cast<const __half2*>(&b));
        return *reinterpret_cast<const uint32_t*>(&r);
      };
      auto gateE8H = [](uint32_t p2, uint32_t g2, uint32_t hm) -> uint16_t {
        uint32_t h, t, r;
        asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h) : "r"(g2), "r"(0x38003800u));
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t) : "r"(h));
        asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(t) : "r"(t), "r"(hm));
        asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(p2), "r"(t));
        uint16_t e;
        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e) : "r"(r));
        return e;
      };
      auto planes128H = [&](auto pcTag, uint32_t (&acc)[32]) {
        constexpr int piece = decltype(pcTag)::value, blk = piece / 2, off = (piece & 1) * 8;
        constexpr bool store = (piece & 1) != 0;
        fenceU(acc);
        const uint32_t* pH = acc;
        const uint32_t* gH = acc + 16;
        bool wideEdge = false;
        if constexpr (EDGE && tail) {
          wideEdge = isWideEdge(p);
          if (wideEdge) {
            if constexpr (piece == 0) {
              const int tidW = (wiw << 5) | lane;
#pragma unroll
              for (int u = 0; u < 4; ++u) {
                *reinterpret_cast<uint4*>(stp + ((u * 128 + tidW) << 5) + 16) = make_uint4(0, 0, 0, 0);
              }
            } else if constexpr (piece == 2) {
              if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
              barSync(1 + wg);
            }
          }
        }
        uint8_t* sA = wideEdge ? stp : (stp + blk * 8192);
        const uint32_t mrow = lane & 7, mch = mrow >> 1;
        const uint32_t hmAB = packH(0.5f * mA, 0.5f * mB);
#pragma unroll
        for (int n4 = 0; n4 < 8; n4 += 4) {
          uint32_t pk[4];
#pragma unroll
          for (int m = 0; m < 4; ++m) {
            const int nb = n4 + m, nbb = SWZ ? (nb ^ 1) : nb;
            const uint16_t ea = gateE8H(lowsH(pH[2 * nb], pH[2 * nb + 1]), lowsH(gH[2 * nb], gH[2 * nb + 1]), hmAB);
            const uint16_t eb = gateE8H(highsH(pH[2 * nbb], pH[2 * nbb + 1]), highsH(gH[2 * nbb], gH[2 * nbb + 1]), hmAB);
            pk[m] = (uint32_t)ea | ((uint32_t)eb << 16);
          }
          if constexpr (SWZ) {
            const uint32_t ch = (4u * (uint32_t)(lane >> 3) + mch) ^ (4u * (mrow & 1));
            const uint32_t at = wideEdge
                ? (((mrow & 1) ? 8192u : 0u) + 128u * ch + 32u * wiw + 512u * (uint32_t)(off + n4))
                : (((mrow & 1) ? 4096u : 0u) + 64u * ch + 16u * (wiw ^ (tail ? 0u : ((ch >> 1) & 3u))) + 256u * (uint32_t)(off + n4));
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n"
                         :: "r"(su(sA) + at), "r"(pk[0]), "r"(pk[1]), "r"(pk[2]), "r"(pk[3]) : "memory");
          } else {
            const uint32_t ch = 4u * (uint32_t)(off + n4 + (lane >> 3)) + mch;
            const uint32_t at = wideEdge
                ? (((mrow & 1) ? 8192u : 0u) + ch * 128u + 32u * wiw)
                : (((mrow & 1) ? 4096u : 0u) + ch * 64u + 16u * wiw);
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n"
                         :: "r"(su(sA) + at), "r"(pk[0]), "r"(pk[1]), "r"(pk[2]), "r"(pk[3]) : "memory");
          }
        }
        if constexpr (store) {
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          barSync(1 + wg);
          if (issuer) {
            store3(tail ? maEdge : &p.ma, su(sA), j0, i, 64 * blk);
            store3(tail ? mbEdge : &p.mb, su(sA) + (wideEdge ? 8192u : 4096u), j0, i, 64 * blk);
            asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
          }
        }
      };
      uint32_t accA[32], accB[32];
      wgFence(); prodH<0, LY::WCH>(accA, fa, wlo, whi); wgCommit();
      wgFence(); prodH<1, LY::WCH>(accB, fa, wlo, whi); wgCommit(); wgWait1(); planes128H(std::integral_constant<int, 0>{}, accA);
      wgFence(); prodH<2, LY::WCH>(accA, fa, wlo, whi); wgCommit(); wgWait1(); planes128H(std::integral_constant<int, 1>{}, accB);
      wgFence(); prodH<3, LY::WCH>(accB, fa, wlo, whi); wgCommit(); wgWait1(); planes128H(std::integral_constant<int, 2>{}, accA);
      wgWait0(); planes128H(std::integral_constant<int, 3>{}, accB);
    } else if constexpr (N64PP && FOLD && interleaved) {
      auto planes64 = [&](auto pcTag, float (&acc)[32]) {
        constexpr int pc = decltype(pcTag)::value, Gp = pc >> 1, off = 8 * (Gp & 1), n4 = (pc & 1) * 4, blk = pc >> 2;
        fenceF(acc);
        if constexpr (P16) {
          if constexpr (pc == 4) {
            if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
            barSync(1 + wg);
          }
          const uint32_t mrow = lane & 7, mch = mrow >> 1;
          const uint32_t hmA = packB2(0.5f * mA, 0.5f * mA), hmB = packB2(0.5f * mB, 0.5f * mB);
          uint32_t pA[4], pB[4], nan = 0;   // (nan: as below: the rounding flips a sign only on a NaN)
          if constexpr (PK) {
            auto gate2 = [](float p0, float p1, float g0, float g1, uint32_t hm) {
              uint32_t t, r;
              asm("{\n .reg .b32 h;\n mul.rn.bf16x2 h, %1, %2;\n tanh.approx.bf16x2 %0, h;\n}\n" : "=r"(t) : "r"(packB2(g0, g1)), "r"(0x3F003F00u));
              asm("fma.rn.bf16x2 %0, %1, %2, %2;\n" : "=r"(t) : "r"(t), "r"(hm));
              asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(r) : "r"(packB2(p0, p1)), "r"(t));
              return r;
            };
            auto maskBf2 = [&](uint32_t u) -> uint32_t {
              if (p.bfMask == 0xffffffffu) return u;
              const uint32_t r = (u + 0x00010001u + ((u >> 2) & 0x00010001u)) & p.bfMask; nan |= r ^ u; return r;
            };
#pragma unroll
            for (int m = 0; m < 4; ++m) {
              const int nb = m, nbb = SWZ ? (nb ^ 1) : nb, ng = m + 4, ngb = SWZ ? (ng ^ 1) : ng;
              pA[m] = maskBf2(gate2(acc[4 * nb], acc[4 * nbb + 1], acc[4 * ng], acc[4 * ngb + 1], hmA));
              pB[m] = maskBf2(gate2(acc[4 * nb + 2], acc[4 * nbb + 3], acc[4 * ng + 2], acc[4 * ngb + 3], hmB));
            }
          } else {
            auto maskBf2 = [&](uint32_t u) -> uint32_t {
              if (p.bfMask == 0xffffffffu) return u;
              const uint32_t r = (u + 0x00010001u + ((u >> 2) & 0x00010001u)) & p.bfMask; nan |= r ^ u; return r;
            };
#pragma unroll
            for (int m = 0; m < 4; ++m) {
              const int nb = m, nbb = SWZ ? (nb ^ 1) : nb, ng = m + 4, ngb = SWZ ? (ng ^ 1) : ng;
              pA[m] = maskBf2(packB2(acc[4 * nb] * sg(acc[4 * ng]) * mA, acc[4 * nbb + 1] * sg(acc[4 * ngb + 1]) * mA));
              pB[m] = maskBf2(packB2(acc[4 * nb + 2] * sg(acc[4 * ng + 2]) * mB, acc[4 * nbb + 3] * sg(acc[4 * ngb + 3]) * mB));
            }
          }
          if (nan & 0x80008000u) pA[0] = 0x7fff7fffu;
          if constexpr (SWZ) {
            const uint32_t chLoc = (4u * (uint32_t)(lane >> 3) + mch) ^ (4u * (mrow & 1));
            const uint32_t ch = 4u * (uint32_t)(off + n4) + chLoc;
            const uint32_t rowBase = st + ((mrow & 1) ? 8192u : 0u) + ch * 128u;
            const uint32_t colA = (2u * wiw) ^ (tail ? 0u : (chLoc & 7u));
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(rowBase + 16u * colA), "r"(pA[0]), "r"(pA[1]), "r"(pA[2]), "r"(pA[3]) : "memory");
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(rowBase + 16u * (colA ^ 1u)), "r"(pB[0]), "r"(pB[1]), "r"(pB[2]), "r"(pB[3]) : "memory");
          } else {
            const uint32_t ch = 4u * (uint32_t)(off + n4 + (lane >> 3)) + mch;
            const uint32_t at = st + ((mrow & 1) ? 8192u : 0u) + ch * 128u + 32u * wiw;
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(at), "r"(pA[0]), "r"(pA[1]), "r"(pA[2]), "r"(pA[3]) : "memory");
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(at + 16u), "r"(pB[0]), "r"(pB[1]), "r"(pB[2]), "r"(pB[3]) : "memory");
          }
          if constexpr (pc == 3 || pc == 7) {
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            barSync(1 + wg);
            if (issuer) {
              store3(tail ? maEdge : &p.ma, st, j0, i, 64 * blk);
              store3(tail ? mbEdge : &p.mb, st + 8192u, j0, i, 64 * blk);
              asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
            }
          }
          return;
        }
        bool wideEdge = false;
        if constexpr (EDGE && tail && !P16) {
          wideEdge = isWideEdge(p);
          if (wideEdge) {
            if constexpr (pc == 0) {
              const int tidW = (wiw << 5) | lane;
#pragma unroll
              for (int u = 0; u < 4; ++u) {
                *reinterpret_cast<uint4*>(stp + ((u * 128 + tidW) << 5) + 16) = make_uint4(0, 0, 0, 0);
              }
            } else if constexpr (pc == 4) {
              if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
              barSync(1 + wg);
            }
          }
        }
        uint8_t* sA = wideEdge ? stp : (stp + blk * 8192);
        const uint32_t mrow = lane & 7, mch = mrow >> 1;
        const uint32_t hmAB = packH(0.5f * mA, 0.5f * mB);
        uint32_t pk[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          const int nb = m, ng = m + 4;
          auto gateE8 = [](float p0, float p1, float g0, float g1, uint32_t hm) -> uint16_t {
            uint32_t h, t, r;
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h) : "r"(packH(g0, g1)), "r"(0x38003800u));
            asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t) : "r"(h));
            asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(t) : "r"(t), "r"(hm));
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(packH(p0, p1)), "r"(t));
            uint16_t e;
            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e) : "r"(r));
            return e;
          };
          const uint16_t ea = gateE8(acc[4 * nb], acc[4 * nb + 2], acc[4 * ng], acc[4 * ng + 2], hmAB);
          const int nbb = SWZ ? (nb ^ 1) : nb, ngb = SWZ ? (ng ^ 1) : ng;
          const uint16_t eb = gateE8(acc[4 * nbb + 1], acc[4 * nbb + 3], acc[4 * ngb + 1], acc[4 * ngb + 3], hmAB);
          pk[m] = (uint32_t)ea | ((uint32_t)eb << 16);
        }
        if constexpr (SWZ) {
          const uint32_t ch = (4u * (uint32_t)(lane >> 3) + mch) ^ (4u * (mrow & 1));
          const uint32_t at = wideEdge
              ? (((mrow & 1) ? 8192u : 0u) + 128u * ch + 32u * wiw + 512u * (uint32_t)(off + n4))
              : (((mrow & 1) ? 4096u : 0u) + 64u * ch + 16u * (wiw ^ (tail ? 0u : ((ch >> 1) & 3u))) + 256u * (uint32_t)(off + n4));
          asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n"
                       :: "r"(su(sA) + at), "r"(pk[0]), "r"(pk[1]), "r"(pk[2]), "r"(pk[3]) : "memory");
        } else {
          const uint32_t ch = 4u * (uint32_t)(off + n4 + (lane >> 3)) + mch;
          const uint32_t at = wideEdge
              ? (((mrow & 1) ? 8192u : 0u) + ch * 128u + 32u * wiw)
              : (((mrow & 1) ? 4096u : 0u) + ch * 64u + 16u * wiw);
          asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n"
                       :: "r"(su(sA) + at), "r"(pk[0]), "r"(pk[1]), "r"(pk[2]), "r"(pk[3]) : "memory");
        }
        if constexpr (pc == 3 || pc == 7) {
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          barSync(1 + wg);
          if (issuer) {
            store3(tail ? maEdge : &p.ma, su(sA), j0, i, 64 * blk);
            store3(tail ? mbEdge : &p.mb, su(sA) + (wideEdge ? 8192u : 4096u), j0, i, 64 * blk);
            asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
          }
        }
      };
      float accA[32], accB[32];
      wgFence(); prod64<0, LY::WCH>(accA, fa, wlo, whi); wgCommit();
      wgFence(); prod64<1, LY::WCH>(accB, fa, wlo, whi); wgCommit(); wgWait1(); planes64(std::integral_constant<int, 0>{}, accA);
      wgFence(); prod64<2, LY::WCH>(accA, fa, wlo, whi); wgCommit(); wgWait1(); planes64(std::integral_constant<int, 1>{}, accB);
      wgFence(); prod64<3, LY::WCH>(accB, fa, wlo, whi); wgCommit(); wgWait1(); planes64(std::integral_constant<int, 2>{}, accA);
      wgFence(); prod64<4, LY::WCH>(accA, fa, wlo, whi); wgCommit(); wgWait1(); planes64(std::integral_constant<int, 3>{}, accB);
      wgFence(); prod64<5, LY::WCH>(accB, fa, wlo, whi); wgCommit(); wgWait1(); planes64(std::integral_constant<int, 4>{}, accA);
      wgFence(); prod64<6, LY::WCH>(accA, fa, wlo, whi); wgCommit(); wgWait1(); planes64(std::integral_constant<int, 5>{}, accB);
      wgFence(); prod64<7, LY::WCH>(accB, fa, wlo, whi); wgCommit(); wgWait1(); planes64(std::integral_constant<int, 6>{}, accA);
      wgWait0(); planes64(std::integral_constant<int, 7>{}, accB);
    } else {
      project(std::integral_constant<int, 0>{});
      project(std::integral_constant<int, 1>{});
      if constexpr (interleaved) {
        static_assert(!GATE);
        project(std::integral_constant<int, 2>{});
        project(std::integral_constant<int, 3>{});
      }
    }
    if constexpr (GATE) {
      // ---- the gating linear, raw (the output kernel takes its sigmoid), staged f16 in the stage once the planes' stores have read it
      wgFence();
      prod<4, LY::WCH>(accP, fa, wlo, whi);
      wgCommit();
      if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      wgWait0();
      fenceF(accP);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);
      barSync(1 + wg);
      {
        const uint32_t rl = 16 * wiw + g;
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const uint32_t off = (uint32_t)(nb >> 3) * 8192u + swz(rl, (uint32_t)((nb & 7) * 16)) + 4u * q;
          float2 bl = make_float2(0.f, 0.f);
          if (p.bias) bl = __ldg(reinterpret_cast<const float2*>(p.bias + 512 + 8 * nb + 2 * q));
          *reinterpret_cast<uint32_t*>(stp + off) = packH(accP[4 * nb] + bl.x, accP[4 * nb + 1] + bl.y);
          *reinterpret_cast<uint32_t*>(stp + off + 1024) = packH(accP[4 * nb + 2] + bl.x, accP[4 * nb + 3] + bl.y);
        }
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      barSync(1 + wg);
      if (issuer) {
#pragma unroll
        for (int sl = 0; sl < 2; ++sl) store3(&p.mt, st + sl * 8192, 64 * sl, p.T ? i : j0, p.T ? j0 : i);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        if (k + NST < nIter) {                 // (the stage's next tile once the gate's store has read it)
          asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
          issue(k + NST);
        }
      }
    } else {
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);
      if (issuer && k + NST < nIter) {         // (the stage's next tile once the planes' stores have read it)
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        issue(k + NST);
      }
    }
  };
  // Each worker handles at most one 4x16 tile. Keep its indexing out of the full-tile loop.
  int nFull = nIter;
  if constexpr (EDGE) {
    if (useErot) nFull = (first >= remW && first < remW + edgeCnt) ? (nIter - 1) : nIter;
    else nFull = first < body ? (body - first + stride - 1) / stride : 0;
  }
  for (int k = 0; k < nFull; ++k) step(k, std::false_type{});
  if constexpr (EDGE) if (nFull < nIter) step(nFull, std::true_type{});
  if (p.pdlTrig == 2) PDL_TRIGGER();
  if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
#endif
}
#else
;
#endif
#endif

#if !defined(LF_TIN90_TU)
#if LF_AF2_TIN3WG
// AF2's ptc::kMajor(w.wpg, C, 4*C) already transposed [C][512] to [512][C].
// Reorder whole FP16 rows, preserving every bit and the original K=0..127 order:
// [P(64*p:64*p+64), G(64*p:64*p+64)] for p=0..3. No LN or bias folding.
inline const half* packedAf2Three(const half* wk) {
  // A separate cache: neither packed4 nor either folded layout can alias this key.
  static LF_TLS std::map<const half*, half*> made;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { for (auto& [k, v] : made) CK(cudaFreeAsync(v, STREAM)); made.clear(); }); hooked = true; }
  auto it = made.find(wk);
  if (it != made.end()) return it->second;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  // A first-use source may itself be produced inside this graph. Use the baseline
  // until warmup can populate the cache, rather than publish a graph-owned copy.
  if (cap != cudaStreamCaptureStatusNone) return nullptr;
  half* d; CK(keptMalloc(&d, (size_t)512 * C * sizeof(half)));
  for (int piece = 0; piece < 4; ++piece) {
    CK(cudaMemcpyAsync(d + (128 * piece) * C, wk + (64 * piece) * C,
                       (size_t)64 * C * sizeof(half), cudaMemcpyDeviceToDevice, STREAM));
    CK(cudaMemcpyAsync(d + (128 * piece + 64) * C, wk + (256 + 64 * piece) * C,
                       (size_t)64 * C * sizeof(half), cudaMemcpyDeviceToDevice, STREAM));
  }
  pdlMarkPack();
  return made[wk] = d;
}
#endif
// the three weights K-major in one buffer, [640][C]: the projection's 2 C columns, the gate's, the gating linear's C - made once
inline const half* packed(const half* Wp, const half* Wgate, const half* Wg) {
  static LF_TLS std::map<const half*, half*> made;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { for (auto& [k, v] : made) CK(cudaFreeAsync(v, STREAM)); made.clear(); }); hooked = true; }
  auto it = made.find(Wp);
  if (it != made.end()) return it->second;
  half* d; CK(keptMalloc(&d, (size_t)640 * C * 2));
  CK(cudaMemcpyAsync(d, ptc::kMajor(Wp, C, 2 * C), (size_t)256 * C * 2, cudaMemcpyDeviceToDevice, STREAM));
  CK(cudaMemcpyAsync(d + (size_t)256 * C, ptc::kMajor(Wgate, C, 2 * C), (size_t)256 * C * 2, cudaMemcpyDeviceToDevice, STREAM));
  CK(cudaMemcpyAsync(d + (size_t)512 * C, ptc::kMajor(Wg, C, C), (size_t)128 * C * 2, cudaMemcpyDeviceToDevice, STREAM));
  return made[Wp] = d;
}
// ...the projection and gate alone, [512][C] K-major (when the output kernel computes the gate: tout90::runGated)
template <bool Interleaved = false>
inline const half* packed4(const half* Wp, const half* Wgate) {
  static LF_TLS std::map<const half*, half*> made;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { for (auto& [k, v] : made) CK(cudaFreeAsync(v, STREAM)); made.clear(); }); hooked = true; }
  auto it = made.find(Wp);
  if (it != made.end()) return it->second;
  half* d; CK(keptMalloc(&d, (size_t)512 * C * 2));
  const half* proj = ptc::kMajor(Wp, C, 2 * C);
  const half* gate = ptc::kMajor(Wgate, C, 2 * C);
  constexpr int rows = Interleaved ? 64 : 256;
  for (int first = 0; first < 256; first += rows) {
    CK(cudaMemcpyAsync(d + 2 * first * C, proj + first * C, rows * C * 2, cudaMemcpyDeviceToDevice, STREAM));
    CK(cudaMemcpyAsync(d + (2 * first + rows) * C, gate + first * C, rows * C * 2, cudaMemcpyDeviceToDevice, STREAM));
  }
  return made[Wp] = d;
}
// ...from AlphaFold 2's layout: the projection and the gate as ONE [C][4 C] (a and b interleaved already: af2/src/fast.cuh's
// interleaveTriK) and the gating linear's [C][C]
__global__ void packConcatK(const half* __restrict__ wpg, const half* __restrict__ Wg, half* __restrict__ out)
#if LF_OWN(0)
{
  const unsigned e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= 640u * C) return;
  const unsigned n = e / C, k = e - n * C;
  out[e] = n < 512u ? wpg[(size_t)k * 512 + n] : Wg[(size_t)k * C + (n - 512u)];
}
#else
;
#endif
inline const half* packedConcat(const half* wpg, const half* Wg) {
  static LF_TLS std::map<const half*, half*> made;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { for (auto& [k, v] : made) CK(cudaFreeAsync(v, STREAM)); made.clear(); }); hooked = true; }
  auto it = made.find(wpg);
  if (it != made.end()) return it->second;
  half* d; CK(keptMalloc(&d, (size_t)640 * C * 2));
  packConcatK<<<(640 * C + 255) / 256, 256, 0, STREAM>>>(wpg, Wg, d);
  pdlMarkPack();
  return made[wpg] = d;
}
// Zero-sum LayerNorm algebraic fold (OPUS 6bdf5731): (z + 0.25) W' = z (gamma*W) + sum(beta*W)
// since sum(z) = 0; eliminates all gamma/beta loads & affine FMAs in tin90K (both 8-bit and 16-bit).
__global__ void foldZeroSum4iK(const half* __restrict__ Wp, const half* __restrict__ Wgate,
                               const float* __restrict__ g, const float* __restrict__ b, half* __restrict__ dst)
#if LF_OWN(0)
{
  const int n = (int)blockIdx.x, k = (int)threadIdx.x;
  const int G = n >> 7, isGate = (n >> 6) & 1, r64 = n & 63;
  const float w = __half2float((isGate ? Wgate : Wp)[(size_t)k * 256 + (size_t)(64 * G + r64)]);
  const float a = g[k] * w;
  float sA = a, sB = b[k] * w;
#pragma unroll
  for (int o = 16; o; o >>= 1) { sA += __shfl_xor_sync(~0u, sA, o); sB += __shfl_xor_sync(~0u, sB, o); }
  __shared__ float pA[4], pB[4];
  if ((k & 31) == 0) { pA[k >> 5] = sA; pB[k >> 5] = sB; }
  __syncthreads();
  const float delta = (4.f * (pB[0] + pB[1] + pB[2] + pB[3]) - (pA[0] + pA[1] + pA[2] + pA[3])) * (1.f / C);
  dst[(size_t)n * C + k] = __float2half_rn(a + delta);
}
#else
;
#endif
inline const half* packed4iFolded(const half* Wp, const half* Wgate, const float* g, const float* b) {
  struct Key {
    const half *wp, *wg; const float *g, *b;
    bool operator<(const Key& o) const { return std::tie(wp, wg, g, b) < std::tie(o.wp, o.wg, o.g, o.b); }
  };
  static LF_TLS std::map<Key, half*> made;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { for (auto& e : made) CK(cudaFreeAsync(e.second, STREAM)); made.clear(); }); hooked = true; }
  const Key key{ Wp, Wgate, g, b };
  auto it = made.find(key);
  if (it != made.end()) return it->second;
  half* d; CK(keptMalloc(&d, (size_t)512 * C * 2));
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  if (cap == cudaStreamCaptureStatusNone) { foldZeroSum4iK<<<512, C, 0, STREAM>>>(Wp, Wgate, g, b, d); pdlMarkPack(); }
  else {
    CaptureRelaxed scope;
    static LF_TLS cudaStream_t side = nullptr;
    if (!side) CK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
    foldZeroSum4iK<<<512, C, 0, side>>>(Wp, Wgate, g, b, d);
    CK(cudaStreamSynchronize(side));
  }
  return made[key] = d;
}

template <bool HALF_G = false>
__global__ void foldZeroSum4i64K(const half* __restrict__ Wp, const half* __restrict__ Wgate,
                                 const float* __restrict__ g, const float* __restrict__ b, half* __restrict__ dst)
#if LF_OWN(0)
{
  if constexpr (LF_NEVER_ONLY_90A) LF_TRAP      // (pairtrack.cuh / tin90.cuh: hopperKernels())
  const int n = (int)blockIdx.x, k = (int)threadIdx.x;
  const int P = n >> 6, isGate = (n >> 5) & 1, r32 = n & 31;
  const float w = __half2float((isGate ? Wgate : Wp)[(size_t)k * 256 + (size_t)(32 * P + r32)]);
  const float a = g[k] * w;
  float sA = a, sB = b[k] * w;
#pragma unroll
  for (int o = 16; o; o >>= 1) { sA += __shfl_xor_sync(~0u, sA, o); sB += __shfl_xor_sync(~0u, sB, o); }
  __shared__ float pA[4], pB[4];
  if ((k & 31) == 0) { pA[k >> 5] = sA; pB[k >> 5] = sB; }
  __syncthreads();
  const float delta = (4.f * (pB[0] + pB[1] + pB[2] + pB[3]) - (pA[0] + pA[1] + pA[2] + pA[3])) * (1.f / C);
  dst[(size_t)n * C + k] = __float2half_rn(((HALF_G && isGate) ? 0.5f : 1.f) * (a + delta));
}
#else
;
#endif
template <bool HALF_G = false>
inline const half* packed4iFolded64(const half* Wp, const half* Wgate, const float* g, const float* b) {
  struct Key {
    const half *wp, *wg; const float *g, *b;
    bool operator<(const Key& o) const { return std::tie(wp, wg, g, b) < std::tie(o.wp, o.wg, o.g, o.b); }
  };
  static LF_TLS std::map<Key, half*> made;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { for (auto& e : made) CK(cudaFreeAsync(e.second, STREAM)); made.clear(); }); hooked = true; }
  const Key key{ Wp, Wgate, g, b };
  auto it = made.find(key);
  if (it != made.end()) return it->second;
  half* d; CK(keptMalloc(&d, (size_t)512 * C * 2));
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  if (cap == cudaStreamCaptureStatusNone) { foldZeroSum4i64K<HALF_G><<<512, C, 0, STREAM>>>(Wp, Wgate, g, b, d); pdlMarkPack(); }
  else {
    CaptureRelaxed scope;
    static LF_TLS cudaStream_t side = nullptr;
    if (!side) CK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
    foldZeroSum4i64K<HALF_G><<<512, C, 0, side>>>(Wp, Wgate, g, b, d);
    CK(cudaStreamSynchronize(side));
  }
  return made[key] = d;
}
// AlphaFold 2 biased zero-sum fold: folds left_norm_input (g, b) and AF2's interleaved projection/gate biases
// [0..511] from triFusedWeights (wpg [C][4C] + bias [5C]) into K-major [512][C] for toutgTin90K16.
__global__ void foldZeroSum4iBiasedK(const half* __restrict__ wpg, const float* __restrict__ g,
                                     const float* __restrict__ b, const float* __restrict__ bias, half* __restrict__ dst)
#if LF_OWN(0)
{
  const int n = (int)blockIdx.x, k = (int)threadIdx.x;
  const int G = n >> 7, isGate = (n >> 6) & 1, r64 = n & 63;
  const int col = isGate * 256 + 64 * G + r64;
  const float w = __half2float(wpg[(size_t)k * 512 + (size_t)col]);
  const float a = g[k] * w;
  float sA = a, sB = b[k] * w;
#pragma unroll
  for (int o = 16; o; o >>= 1) { sA += __shfl_xor_sync(~0u, sA, o); sB += __shfl_xor_sync(~0u, sB, o); }
  __shared__ float pA[4], pB[4];
  if ((k & 31) == 0) { pA[k >> 5] = sA; pB[k >> 5] = sB; }
  __syncthreads();
  const float bn = bias ? bias[col] : 0.f;
  const float delta = (4.f * (pB[0] + pB[1] + pB[2] + pB[3] + bn) - (pA[0] + pA[1] + pA[2] + pA[3])) * (1.f / C);
  dst[(size_t)n * C + k] = __float2half_rn(a + delta);
}
#else
;
#endif
inline const half* packed4iFoldedBiased(const half* wpg, const float* g, const float* b, const float* bias) {
  struct Key {
    const half* wpg; const float *g, *b, *bias;
    bool operator<(const Key& o) const { return std::tie(wpg, g, b, bias) < std::tie(o.wpg, o.g, o.b, o.bias); }
  };
  static LF_TLS std::map<Key, half*> made;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { for (auto& e : made) CK(cudaFreeAsync(e.second, STREAM)); made.clear(); }); hooked = true; }
  const Key key{ wpg, g, b, bias };
  auto it = made.find(key);
  if (it != made.end()) return it->second;
  half* d; CK(keptMalloc(&d, (size_t)512 * C * 2));
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  if (cap == cudaStreamCaptureStatusNone) { foldZeroSum4iBiasedK<<<512, C, 0, STREAM>>>(wpg, g, b, bias, d); pdlMarkPack(); }
  else {
    CaptureRelaxed scope;
    static LF_TLS cudaStream_t side = nullptr;
    if (!side) CK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
    foldZeroSum4iBiasedK<<<512, C, 0, side>>>(wpg, g, b, bias, d);
    CK(cudaStreamSynchronize(side));
  }
  return made[key] = d;
}
// Adapted from OPUS 8affff89 / 82bb6854. Keep the original FP32
// gate computation for both plane types.
inline bool threeGroups() {
  static const bool on = true;
  return on;
}
#endif

#if !defined(LF_AF3_MAIN_TU)
#if LF_AF2_TIN3WG
template <bool P16, class P>
inline bool launchAf2Three(const P& p, int sms) {
  constexpr int bytes = Lay<false, 2, false, 3>::SMEM;
  // 384-thread launch bounds leave at most 168 allocated registers/thread on
  // Hopper (64,512/65,536 registers). Verify STACK:0 and spills with ptxas.
  static LF_TLS bool ready = false;
  if (!ready) {
    smemAttrNamed((tin90K<false, 2, P, P16, 3, false, false, false, false, false, true>), bytes, "tin90K<af2,3wg>");
    ready = true;
  }
  trunkPdlLaunch<0>(tin90K<false, 2, P, P16, 3, false, false, false, false, false, true>,
                   dim3((unsigned)std::min((p.tiles + 2) / 3, sms)), dim3(384), (size_t)bytes, p);
  return true;
}
#endif
template <bool P16, bool SWZ = false, bool FOLD = false, bool N64PP = false, bool HACC64 = false, class P>
inline bool launchThree(const P& p, int sms) {
  constexpr int bytes = Lay<false, 2, false, 3>::SMEM;
  if constexpr (LF_TIN90_E8 && N64PP && FOLD && HACC64 && SWZ && !P16 && std::is_same_v<P, Params>) {
    if (p.e8) {
      constexpr int bytes8 = Lay<false, 2, false, 3, true>::SMEM;
      static LF_TLS bool readyE8 = false;
      if (!readyE8) { smemAttrNamed((tin90K<false, 2, P, false, 3, true, true, true, true, true, false, true>), bytes8, "tin90K<3wg,H,E8>"); readyE8 = true; }
      trunkPdlLaunch<0>(tin90K<false, 2, P, false, 3, true, true, true, true, true, false, true>, dim3((unsigned)std::min((p.tiles + 2) / 3, sms)), dim3(384), (size_t)bytes8, p);
      return true;
    }
  }
  if constexpr (N64PP && FOLD && HACC64) {
    trim16::dispatch<P16>([&](auto trimTag) {
      constexpr bool RF3 = decltype(trimTag)::value;
      static LF_TLS bool readyH64 = false;
      if (!readyH64) { smemAttrNamed((tin90K<false, 2, P, P16, 3, SWZ, true, true, true, true, false, false, RF3>), bytes, "tin90K<3wg,n64pp,H>"); readyH64 = true; }
      trunkPdlLaunch<0>(tin90K<false, 2, P, P16, 3, SWZ, true, true, true, true, false, false, RF3>, dim3((unsigned)std::min((p.tiles + 2) / 3, sms)), dim3(384), (size_t)bytes, p);
    });
    return true;
  }
  if constexpr (!P16 && SWZ && FOLD && !N64PP) {
    static const int tinHaccEnv = haccAllowed() ? 1 : 0;
    if (((tinHaccEnv >= 2) || (tinHaccEnv == 1 && p.L >= 256)) && p.pk) {
      static LF_TLS bool readyH = false;
      if (!readyH) { smemAttrNamed((tin90K<false, 2, P, false, 3, true, true, false, true, true>), bytes, "tin90K<3wg,swz,H>"); readyH = true; }
      trunkPdlLaunch<0>(tin90K<false, 2, P, false, 3, true, true, false, true, true>, dim3((unsigned)std::min((p.tiles + 2) / 3, sms)), dim3(384), (size_t)bytes, p);
      return true;
    }
  }
  if constexpr (N64PP && !HACC64) {
    static LF_TLS bool ready1 = false;
    if (!ready1) { smemAttrNamed((tin90K<false, 2, P, P16, 3, SWZ, FOLD, true, true>), bytes, "tin90K<3wg,n64pp,pk>"); ready1 = true; }
    trunkPdlLaunch<0>(tin90K<false, 2, P, P16, 3, SWZ, FOLD, true, true>, dim3((unsigned)std::min((p.tiles + 2) / 3, sms)), dim3(384), (size_t)bytes, p);
    return true;
  }
  static LF_TLS bool ready = false;
  if (!ready) {
    smemAttrNamed((tin90K<false, 2, P, P16, 3, SWZ, FOLD, false, true>), bytes, SWZ ? "tin90K<3wg,swz>" : "tin90K<3wg>");
    ready = true;
  }
  trunkPdlLaunch<0>(tin90K<false, 2, P, P16, 3, SWZ, FOLD, false, true>, dim3((unsigned)std::min((p.tiles + 2) / 3, sms)), dim3(384), (size_t)bytes, p);
  return true;
}
template <bool P16, class P>
inline bool launchThreeSwzFold(const P& p, int sms, bool swz, bool fold, bool n64pp = false, bool hacc64 = false) {
  // Three warpgroups always swizzle the planes, fold the layer norm and take the packed epilogue (run, run16: tinSwz, tinFold, p.pk).
  // The 64-product form: 16-bit planes up to 384 positions, or with 16-bit sums. The 8-bit edge never asks for it.
  constexpr bool EDGE8 = !P16 && std::is_same_v<P, EdgeParams>;
  if (!swz || !fold || !p.pk || (n64pp && EDGE8) || (!P16 && n64pp != hacc64) || (hacc64 && !n64pp)) {
    fprintf(stderr, "tin90: no such three-warpgroup form (swz %d fold %d pk %d n64pp %d hacc64 %d)\n", (int)swz, (int)fold, (int)p.pk, (int)n64pp, (int)hacc64);
    std::exit(1);
  }
  if constexpr (!EDGE8) if (hacc64) return launchThree<P16, true, true, true, true>(p, sms);
  if constexpr (P16) if (n64pp) return launchThree<P16, true, true, true>(p, sms);
  return launchThree<P16, true, true>(p, sms);
}
#else
#if LF_AF2_TIN3WG
LF_H90_TRY(bool tu_launchAf2ThreeP(bool p16, const Params& p, int sms, cudaStream_t stream, bool usePdl));
LF_H90_TRY(bool tu_launchAf2ThreeE(bool p16, const EdgeParams& p, int sms, cudaStream_t stream, bool usePdl));
template <bool P16, class P>
inline bool launchAf2Three(const P& p, int sms) {
  const bool usePdl = ((trunkPdlMask() & 1) != 0) && pdlUse();
  if constexpr (std::is_same_v<P, EdgeParams>) return tu_launchAf2ThreeE(P16, p, sms, STREAM, usePdl);
  else return tu_launchAf2ThreeP(P16, p, sms, STREAM, usePdl);
}
#endif
LF_H90_TRY(bool tu_launchThreeP(bool p16, const Params& p, int sms, bool swz, bool fold, bool n64pp, bool hacc64, cudaStream_t stream, bool usePdl));
LF_H90_TRY(bool tu_launchThreeE(bool p16, const EdgeParams& p, int sms, bool swz, bool fold, bool n64pp, bool hacc64, cudaStream_t stream, bool usePdl));
LF_H90_LAUNCH(void tu_launchTin2Wg(int mode, const Params* p, const EdgeParams* ep, int sms, cudaStream_t stream, bool usePdl));
template <bool P16, class P>
inline bool launchThreeSwzFold(const P& p, int sms, bool swz, bool fold, bool n64pp = false, bool hacc64 = false) {
  const bool usePdl = ((trunkPdlMask() & 1) != 0) && pdlUse();
  if constexpr (std::is_same_v<P, EdgeParams>) return tu_launchThreeE(P16, p, sms, swz, fold, n64pp, hacc64, STREAM, usePdl);
  else return tu_launchThreeP(P16, p, sms, swz, fold, n64pp, hacc64, STREAM, usePdl);
}
#endif

#if !defined(LF_TIN90_TU)
// ---- LNH (OPUS da55884f): single-track pair logits fused into the next block's first tin90K (trunk.cuh, scheduleSingleTrack)
__global__ void lnhFoldK(const half* __restrict__ W, const float* __restrict__ g, const float* __restrict__ b, half* __restrict__ dst)
#if LF_OWN(0)
{
  const int n = (int)blockIdx.x, k = (int)threadIdx.x;
  const float w = __half2float(W[(size_t)k * 16 + n]);
  const float a = g[k] * w;
  float sA = a, sB = b[k] * w;
#pragma unroll
  for (int o = 16; o; o >>= 1) { sA += __shfl_xor_sync(~0u, sA, o); sB += __shfl_xor_sync(~0u, sB, o); }
  __shared__ float pA[4], pB[4];
  if ((k & 31) == 0) { pA[k >> 5] = sA; pB[k >> 5] = sB; }
  __syncthreads();
  const float delta = (4.f * (pB[0] + pB[1] + pB[2] + pB[3]) - (pA[0] + pA[1] + pA[2] + pA[3])) * (1.f / C);
  const int nb = n >> 3, gg = n & 7, ks = k >> 4, kk = k & 15, hf = kk >> 3, qq = (kk & 7) >> 1, e = kk & 1;
  // WARP C388: eight halves per uint4, a full warp adjacent at fixed (nb, u).
  const int ln = gg * 4 + qq, u = ks >> 1, sub = ((ks & 1) * 2 + hf) * 2 + e;
  dst[(size_t)(((nb * 4 + u) * 32 + ln) * 8 + sub)] = __float2half_rn(a + delta);
}
#else
;
#endif
inline const uint4* lnhPacked(const half* W, const float* g, const float* b) {
  struct Key {
    const half* w; const float *g, *b;
    bool operator<(const Key& o) const { return std::tie(w, g, b) < std::tie(o.w, o.g, o.b); }
  };
  static LF_TLS std::map<Key, half*> made;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { for (auto& e : made) CK(cudaFreeAsync(e.second, STREAM)); made.clear(); }); hooked = true; }
  const Key key{ W, g, b };
  auto it = made.find(key);
  if (it != made.end()) return reinterpret_cast<const uint4*>(it->second);
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  if (cap != cudaStreamCaptureStatusNone) return nullptr;
  half* d; CK(keptMalloc(&d, (size_t)16 * C * 2));
  lnhFoldK<<<16, C, 0, STREAM>>>(W, g, b, d);
  pdlMarkPack();
  return reinterpret_cast<const uint4*>(made[key] = d);
}
struct LnhFuse {
  bool want = false;
  const half* W = nullptr; const float *g = nullptr, *b = nullptr;
  float* out = nullptr; half* out16 = nullptr; size_t stride = 0;
  std::function<void()> fork, standalone, deferredFork;
  int deferMode = 0;
};
inline LF_TLS LnhFuse LNH;
inline int stDeferMode(bool fp8, int n) {
  static const int env = -1;
  if (env >= 0) return env;
  if (!fp8) return n >= 768 ? 4 : (n >= 576 ? 2 : 0);
  return n >= 576 ? 4 : 0;
}
inline void lnhFlushDeferred() {
  if (LNH.deferredFork) {
    auto f = std::move(LNH.deferredFork);
    LNH.deferredFork = nullptr;
    LNH.deferMode = 0;
    f();
  }
}
inline void lnhStandalone() { auto f = std::move(LNH.standalone); LNH = {}; f(); }
inline bool lnhTake(bool fuses, Params& p) {
  if (!LNH.want) return false;
  const uint4* w = fuses ? lnhPacked(LNH.W, LNH.g, LNH.b) : nullptr;
  if (!w) { lnhStandalone(); return false; }
  p.lnhW = w; p.lnhOut = LNH.out; p.lnhOut16 = LNH.out16; p.lnhStride = (long long)LNH.stride;
  return true;
}
struct LnhForkAfter {
  bool on;
  int mode = 0;
  ~LnhForkAfter() {
    if (on) {
      auto f = std::move(LNH.fork);
      LNH = {};
      if (mode > 0) { LNH.deferredFork = std::move(f); LNH.deferMode = mode; }
      else f();
    }
  }
};

// The bf16-plane form (the path without the 8-bit forms: --no-fp8, where this card's fold fell back to triIn256K): the planes in
// the OUTGOING layout for either direction, as the e4m3 form's (T: the pair read transposed) - the contraction then sums over the
// contiguous index alone, so the padding rows, zeroed once and never run, are never summed. The gate is tout90::runGated's.
// TIN90_P16=0 for triIn256K
// af2Standalone explicitly opts in with the baseline [512][C] packedW and FP32 bias;
// default callers (including AF3 packedW users) keep their existing dispatch.
LF_ONCE_P bool run16(bool pair16, const float* pair, const float* mask, const float* lnScale, const float* lnOffset, const half* Wp, const half* Wgate,
                  __nv_bfloat16* a, __nv_bfloat16* b, int L, int Lp, bool T, const half* packedW = nullptr, const float* bias = nullptr,
                  [[maybe_unused]] bool af2Standalone = false)
#if LF_BODY_P
{
  static const bool on = hopperKernels();
  static const bool tinSwzEnv = true;
  static const bool tinFoldEnv = true;
  const bool launches = on && pair16 && L >= h90TriMin() && Lp % 16 == 0;
  const half* af2W3 = nullptr;
#if LF_AF2_TIN3WG
  if (launches && af2Standalone && packedW && bias && threeGroups()) af2W3 = packedAf2Three(packedW);
#endif
  const bool tin3 = af2W3 || (threeGroups() && !packedW && !bias);
  Params p;
  const LnhForkAfter lnhAfter{ lnhTake(launches && tin3 && tinFoldEnv && !af2W3, p), stDeferMode(false, L) };
  if (!launches) return false;
  const uint64_t plane = (uint64_t)Lp * Lp;
  const bool tinSwz = tin3 && tinSwzEnv && !af2W3;
  const bool tinFold = tin3 && tinFoldEnv && !af2W3;
  static const int tinN64ppEnv = -1;
  static const bool tinPk = true;
  const bool useTin16Hacc = lfmath::allowApprox() && fl90::trunkHacc16() && L >= 512 && tin3 && tinSwz && tinFold && tinPk && !packedW;
  const bool tinN64pp = useTin16Hacc || (tinFold && (tinN64ppEnv >= 1 || (tinN64ppEnv < 0 && L <= 384)));
  const auto abSw = tinSwz ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_NONE;
  p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)L, (uint64_t)L }, { (uint64_t)C * 2, (uint64_t)L * C * 2 },
                    T ? std::array<uint32_t, 3>{ 64, 1, 64 } : std::array<uint32_t, 3>{ 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.ma = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, a, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 }, { 64, 1, 64 }, abSw);
  p.mb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, b, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 }, { 64, 1, 64 }, abSw);
  p.mt = p.ma;
  p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16,
                    af2W3 ? af2W3 : (packedW ? packedW : (useTin16Hacc ? packed4iFolded64<true>(Wp, Wgate, lnScale, lnOffset) : (tinN64pp ? packed4iFolded64(Wp, Wgate, lnScale, lnOffset) : (tinFold ? packed4iFolded(Wp, Wgate, lnScale, lnOffset) : (tin3 ? packed4<true>(Wp, Wgate) : packed4(Wp, Wgate)))))),
                    { (uint64_t)C, 512, 1 }, { (uint64_t)C * 2, (uint64_t)512 * C * 2 },
                    { 64, 256, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.gamma = lnScale; p.beta = lnOffset; p.mask = mask; p.bias = bias; p.L = L; p.Lp = Lp; setTilesRow(p, (Lp + 63) / 64); p.tiles = Lp * p.tilesRow; p.T = T;
  p.pk = tinPk;
  static const int triBfMask = 1;
  p.bfMask = (lfmath::allowApprox() && triBfMask > 0) ? 0xfffcfffcu : 0xffffffffu;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  if (L < Lp) {                              // (the padding rows are not tiles: zeroed once a buffer, as run's)
    static LF_TLS std::set<std::tuple<const void*, const void*, int, int>> zeroed;
    static LF_TLS const bool hookZ = (FORGET_HOOKS.push_back([] { zeroed.clear(); }), true);
    (void)hookZ;
    if (zeroed.insert(std::make_tuple((const void*)a, (const void*)b, L, Lp)).second) {
      CK(cudaMemsetAsync(a, 0, plane * C * 2, STREAM)); CK(cudaMemsetAsync(b, 0, plane * C * 2, STREAM));
    }
    p.tiles = L * p.tilesRow;
  }
  static const int trig = 0;
  p.pdlTrig = trig;
  static const int erotEnv8 = 1;
  p.edgeRot = erotEnv8;
  static const int wLateEnv8 = 1;
  p.wLate = wLateEnv8;
  static const int shiftEnv = -1;
  p.rowShift = (shiftEnv >= 0) ? (L > 0 ? shiftEnv % L : 0) : ((L >= 257 && L <= 272) ? 64 : 0);
  static const int erotEnv = 1;
  p.edgeRot = erotEnv;
  static const int wLateEnv = 1;
  p.wLate = wLateEnv;
  if (tin3) {
    static const bool tinEdge16 = true;
    const int rem = L & 63;
    const int eTiles = L * (L / 64) + (L + 3) / 4;
    const int eGrid = std::min((eTiles + 2) / 3, sms);
    if (tinEdge16 && L >= 129 && rem >= 1 && rem <= 16 && Lp == (L / 64) * 64 + 16 && (L + 3) / 4 <= 3 * eGrid) {
      EdgeParams e{};
      static_cast<Params&>(e) = p;
      e.a = nullptr; e.b = nullptr;
      setTilesRow(e, L / 64);
      e.body = L * e.tilesRow;
      e.tiles = eTiles;
      const uint64_t fast = C * 2, slow = fast * L;
      e.mt = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {C, (uint64_t)L, (uint64_t)L},
                        {T ? slow : fast, T ? fast : slow}, {64, 16, 4}, CU_TENSOR_MAP_SWIZZLE_128B);
      auto edgeMap = [&](__nv_bfloat16* v) {
        // AF2's baseline never writes padding rows. Clip the final four-row
        // group at L so masked negative zeros cannot replace their zero fill.
        return tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, v, {(uint64_t)Lp, (uint64_t)(af2W3 ? L : Lp), C},
                          {(uint64_t)Lp * 2, plane * 2}, {16, 4, 64}, CU_TENSOR_MAP_SWIZZLE_NONE);
      };
      e.aEdge = edgeMap(a); e.bEdge = edgeMap(b);
#if LF_AF2_TIN3WG
      if (af2W3) return launchAf2Three<true>(e, sms);
#endif
      return launchThreeSwzFold<true>(e, sms, tinSwz, tinFold, tinN64pp, useTin16Hacc);
    }
#if LF_AF2_TIN3WG
    if (af2W3) return launchAf2Three<true>(p, sms);
#endif
    return launchThreeSwzFold<true>(p, sms, tinSwz, tinFold, tinN64pp, useTin16Hacc);
  }
#if defined(LF_AF3_MAIN_TU)
  tu_launchTin2Wg(0, &p, nullptr, sms, STREAM, ((trunkPdlMask() & 1) != 0) && pdlUse());
#else
  static LF_TLS bool attr = false;
  constexpr int SM = Lay<false, 2, true>::SMEM;
  if (!attr) { smemAttrNamed((tin90K<false, 2, Params, true>), (size_t)SM, "tin90::tin90K<false,2,P16>"); attr = true; }
  trunkPdlLaunch<0>(tin90K<false, 2, Params, true>, dim3((unsigned)std::min((p.tiles + R - 1) / R, sms)), dim3(NTHR), (size_t)SM, p);
#endif
  return true;
}
#else
;
#endif
// where it runs: a Hopper card in a build that holds the kernel, a bf16 pair, planes padded to 16 (the FP8 contraction's)
// (t2 == nullptr skips the gating linear so tout90::runGated computes it; packedW: [640][C] if t2 else [512][C]; bias: Params' bias)
// The e4m3 form of the folded weight, or null: set by the triangle that may use it (af3's 8-bit trunk under --approx), for one call.
inline LF_TLS const uint8_t* (*E8_WEIGHT)(const half*) = nullptr;
inline bool run(bool pair16, const float* pair, const float* mask, const float* lnScale, const float* lnOffset, const half* Wp, const half* Wgate,
                const half* Wg, uint8_t* a, uint8_t* b, half* t2, int L, int Lp, bool T, const half* packedW = nullptr, const float* bias = nullptr,
                [[maybe_unused]] bool af2Standalone = false, const half* wpgBiased = nullptr) {
  static const bool hopper = hopperKernels();
  static const bool tinSwzEnv = true;
  static const bool tinFoldEnv = true;
  const bool launches = hopper && pair16 && L >= h90TriMin() && Lp % 16 == 0;
  const half* af2W3 = nullptr;
#if LF_AF2_TIN3WG
  if (launches && !t2 && af2Standalone && packedW && bias && threeGroups()) af2W3 = packedAf2Three(packedW);
#endif
  const bool af2Fold8 = launches && !t2 && !packedW && wpgBiased && threeGroups();
  const bool tin3 = af2W3 || af2Fold8 || (!t2 && threeGroups() && !packedW && !bias);
  const bool tinSwz = tin3 && tinSwzEnv && !af2W3;
  const bool tinFold = tin3 && tinFoldEnv && !af2W3;
  Params p;
  const LnhForkAfter lnhAfter{ lnhTake(launches && tinFold, p), stDeferMode(true, L) };
  if (!launches) return false;
  const uint64_t plane = (uint64_t)Lp * Lp;
  const auto abSw = tinSwz ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_NONE;
  p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)L, (uint64_t)L }, { (uint64_t)C * 2, (uint64_t)L * C * 2 },
                    T ? std::array<uint32_t, 3>{ 64, 1, 64 } : std::array<uint32_t, 3>{ 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.ma = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, a, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { (uint64_t)Lp, plane }, { 64, 1, 64 }, abSw);
  p.mb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, b, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { (uint64_t)Lp, plane }, { 64, 1, 64 }, abSw);
  p.gamma = lnScale; p.beta = lnOffset; p.mask = mask; p.bias = af2Fold8 ? nullptr : bias; p.L = L; p.Lp = Lp; setTilesRow(p, (Lp + 63) / 64); p.tiles = Lp * p.tilesRow; p.T = T;
  static const bool tinFast = true;
  p.pk = tinFast;
  static const int trig = 0;
  p.pdlTrig = trig;
  static const int erotEnv8 = 1;
  p.edgeRot = erotEnv8;
  static const int wLateEnv8 = 1;
  p.wLate = wLateEnv8;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  if (t2) {
    p.mt = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, t2, { (uint64_t)C, (uint64_t)Lp, (uint64_t)Lp }, { (uint64_t)C * 2, (uint64_t)Lp * C * 2 },
                      T ? std::array<uint32_t, 3>{ 64, 1, 64 } : std::array<uint32_t, 3>{ 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, packedW ? packedW : packed(Wp, Wgate, Wg), { (uint64_t)C, 640, 1 }, { (uint64_t)C * 2, (uint64_t)640 * C * 2 },
                      { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
#if defined(LF_AF3_MAIN_TU)
    tu_launchTin2Wg(1, &p, nullptr, sms, STREAM, false);
#else
    static LF_TLS bool attr = false;
    constexpr int SM = Lay<true, 2>::SMEM;
    if (!attr) { smemAttrNamed((tin90K<true, 2>), (size_t)SM, "tin90::tin90K"); attr = true; }
    tin90K<true, 2><<<(unsigned)std::min((p.tiles + R - 1) / R, sms), NTHR, SM, STREAM>>>(p);
#endif
  } else {
    // Only the explicit AF2 opt-in reorders prepacked weights for three groups.
    static const bool tin8HaccEnv = haccAllowed();
    const bool useEdge8 = sms >= 114 && L < Lp && Lp <= (L / 64) * 64 + 32 &&
        ((L >= 193 && L <= 207) || (L >= 257 && L <= 268) || (tinFast && L >= 513 && L <= 528));
    const bool useTin8Hacc = tin8HaccEnv && L >= 384 && tin3 && tinSwz && tinFold && tinFast && !packedW && !af2Fold8 && !useEdge8;
    p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16,
                      af2W3 ? af2W3 : (af2Fold8 ? packed4iFoldedBiased(wpgBiased, lnScale, lnOffset, bias) : (packedW ? packedW : (useTin8Hacc ? packed4iFolded64<true>(Wp, Wgate, lnScale, lnOffset) : (tinFold ? packed4iFolded(Wp, Wgate, lnScale, lnOffset) : (tin3 ? packed4<true>(Wp, Wgate) : packed4(Wp, Wgate)))))),
                      { (uint64_t)C, 512, 1 }, { (uint64_t)C * 2, (uint64_t)512 * C * 2 },
                      { 64, 256, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    if (LF_TIN90_E8 && useTin8Hacc && E8_WEIGHT)
      if (const uint8_t* w8 = E8_WEIGHT(packed4iFolded64<true>(Wp, Wgate, lnScale, lnOffset))) {
        p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w8, { (uint64_t)C, 512, 1 }, { (uint64_t)C, (uint64_t)512 * C }, { 128, 256, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
        p.e8 = true;
      }
#if !defined(LF_AF3_MAIN_TU)
    static LF_TLS bool attr = false;
    constexpr int SM = Lay<false, 3>::SMEM;
    if (!attr) { smemAttrNamed((tin90K<false, 3>), (size_t)SM, "tin90::tin90K<false,3>"); attr = true; }
#endif
    // (the planes' padding ROWS are not tiles, as in ESMFold2's triIn90W8K: a job's first call zeroes a and b and the tiles of
    // rows past L are not run - at 261 tokens 1,360 tiles are 1,305, six waves of two a block over the SMs are five.)
    if (L < Lp) {
      static LF_TLS std::set<std::tuple<const void*, const void*, int, int>> zeroed;
      static LF_TLS const bool hookZ = (FORGET_HOOKS.push_back([] { zeroed.clear(); }), true);
      (void)hookZ;
      if (zeroed.insert(std::make_tuple((const void*)a, (const void*)b, L, Lp)).second) {
        CK(cudaMemsetAsync(a, 0, plane * C, STREAM)); CK(cudaMemsetAsync(b, 0, plane * C, STREAM));
      }
      // Skip padding column tiles past L on 128B-widened planes (WARP c2e089ff).
      if ((L + 63) / 64 < p.tilesRow && Lp - (L / 64) * 64 > 32) setTilesRow(p, (L + 63) / 64);
      p.tiles = L * p.tilesRow;
    }
    // Pack the final 1..16 positions of four rows into one 64-position tile.
    // These lengths save a wave at 228 workers. With no gate, mt is available
    // for the input map, whose strides put the short dimension first.
    if (useEdge8) {
      EdgeParams e{};
      static_cast<Params&>(e) = p;
      const bool wideE = tin3 && !af2W3 && Lp == (L / 64) * 64 + 32;
      e.a = wideE ? nullptr : a; e.b = wideE ? nullptr : b;
      setTilesRow(e, L / 64);
      e.body = L * e.tilesRow;
      e.tiles = e.body + (L + 3) / 4;
      const uint64_t fast = C * 2, slow = fast * L;
      e.mt = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {C, (uint64_t)L, (uint64_t)L},
                         {T ? slow : fast, T ? fast : slow}, {64, 16, 4}, CU_TENSOR_MAP_SWIZZLE_128B);
      auto edgeMap = [&](uint8_t* v) {
        return tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, v, {(uint64_t)Lp, (uint64_t)(wideE ? L : Lp), C},
                           {(uint64_t)Lp, plane}, {wideE ? 32u : 16u, 4, 64}, CU_TENSOR_MAP_SWIZZLE_NONE);
      };
      e.aEdge = edgeMap(a); e.bEdge = edgeMap(b);
#if LF_AF2_TIN3WG
      // Keep AF2's narrow edge layout and padding writes identical to two groups.
      if (af2W3) return launchAf2Three<false>(e, sms);
#endif
      if (tin3) return launchThreeSwzFold<false>(e, sms, tinSwz, tinFold);
#if defined(LF_AF3_MAIN_TU)
      tu_launchTin2Wg(3, nullptr, &e, sms, STREAM, ((trunkPdlMask() & 1) != 0) && pdlUse());
#else
      static LF_TLS bool attrE = false;
      if (!attrE) { smemAttrNamed((tin90K<false, 3, EdgeParams>), (size_t)SM, "tin90K<edge>"); attrE = true; }
      trunkPdlLaunch<0>(tin90K<false, 3, EdgeParams>, dim3((unsigned)sms), dim3(NTHR), (size_t)SM, e);
#endif
      return true;
    }
    // Other partial FP8 tiles (including L=400 and L=1000) use the ordinary
    // tensor maps and per-position masks, exactly as the baseline dispatcher.
#if LF_AF2_TIN3WG
    if (af2W3) return launchAf2Three<false>(p, sms);
#endif
    if (tin3) return launchThreeSwzFold<false>(p, sms, tinSwz, tinFold, useTin8Hacc, useTin8Hacc);
#if defined(LF_AF3_MAIN_TU)
    tu_launchTin2Wg(2, &p, nullptr, sms, STREAM, ((trunkPdlMask() & 1) != 0) && pdlUse());
#else
    trunkPdlLaunch<0>(tin90K<false, 3>, dim3((unsigned)std::min((p.tiles + R - 1) / R, sms)), dim3(NTHR), (size_t)SM, p);
#endif
  }
  return true;
}
#endif
}  // namespace tin90
