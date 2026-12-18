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
#include <functional>
#include "gin90.cuh"
#include <cuda_fp8.h>

namespace tin90 {
// Three-group folded projections and single-track fusion adapted from
// Neon b26fa14a and Opus da55884f. Keep the existing paths for other families.
inline LF_TLS bool af3 = false, pack8 = false;
inline bool useFold(int n) { return af3 && n >= 200 && n <= 1400; }
__device__ __forceinline__ uint32_t packB2(float lo, float hi) { uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
constexpr int C = 128, KS = C / 16, R = 2, NTHR = R * 128, STG = 16384;
// (P16: the planes bf16 - the path without the 8-bit forms. A 64-channel block of a and b is then 16 KB, a whole stage: the
// first block is staged in the tile's own stage and the second in 16 KB a warpgroup of its own, PL_O)
template <bool GATE = true, int NST = 2, bool P16 = false, int RR = R> struct Lay {
  static constexpr int NB = GATE ? 5 : 4, WCH = NB * 128 * 128;      // (a 64-channel k-chunk of the weight: 80 KB with gate, 64 KB without)
  static constexpr int W_O = RR * NST * STG, GB_O = W_O + 2 * WCH, BAR_O = GB_O + 2 * C * 4;
  static constexpr int PL_O = (BAR_O + (RR * NST + 1) * 8 + 1023) / 1024 * 1024, PL_B = P16 ? RR * STG : 0;
  static constexpr int SMEM = P16 ? PL_O + PL_B + 1024 : BAR_O + (RR * NST + 1) * 8 + 1024;
};
static_assert(Lay<false, 2, true>::SMEM <= 232448, "tin90 P16 shared memory");
static_assert(Lay<true, 2>::SMEM <= 232448 && Lay<false, 2>::SMEM <= 232448 && Lay<false, 3>::SMEM <= 232448, "tin90 shared memory");
static_assert(Lay<false, 2, false, 3>::SMEM <= 232448, "tin90 three-warpgroup shared memory");

struct Params {
  CUtensorMap mp;            // the pair bf16 [L][L][C]: dims {C, L, L}, box {64, 64, 1} (T: {64, 1, 64}), 128B swizzle
  CUtensorMap ma, mb;        // the planes e4m3 [C][Lp][Lp]: dims {Lp, Lp, C}, box {64, 1, 64}
  CUtensorMap mt;            // the gate f16 [Lp][Lp][C]: dims {C, Lp, Lp}, box {64, 64, 1} (T: {64, 1, 64}), 128B swizzle (unused when !GATE)
  CUtensorMap mw;            // the weights K-major f16 [640 or 512 (n)][C (k)]: dims {C, 640|512, 1}, box {64, 128, 1}, 128B swizzle
  const float* gamma; const float* beta; const float* mask;
  const float* bias;         // (AlphaFold 2's: the projection's [2 C], the gate's [2 C], the gating linear's [C], in the weights' column order; or null)
  int L, Lp, tilesRow, tiles; bool T;
  bool pk = false;
  const uint4* lnhW = nullptr; float* lnhOut = nullptr; long long lnhStride = 0;
};

#if LF_GIN90
__device__ __forceinline__ unsigned e8pair(unsigned h) {
  unsigned short r;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(r) : "r"(h));
  return r;
}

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
#endif

struct EdgeParams : Params {
  CUtensorMap aEdge, bEdge;
  uint8_t *a, *b;
  int body;
};
__device__ __forceinline__ bool isWideEdge(const Params&) { return false; }
__device__ __forceinline__ bool isWideEdge(const EdgeParams& p) { return !p.a; }

template <bool GATE = true, int NST = 2, class P = Params, bool P16 = false, int RR = R, bool SWZ = false, bool FOLD = false, bool E8 = false>
__global__ void __launch_bounds__(RR * 128, 1) tin90K(const __grid_constant__ P p) {
#if LF_GIN90
  constexpr bool EDGE = std::is_same_v<P, EdgeParams>;
  using namespace tr90;
  using LY = Lay<GATE, NST, P16 && RR != 3, RR>;      // (three warpgroups: the 16-bit planes staged in the tile's stage alone)
  static_assert(!(P16 && GATE), "tin90 P16: the form without the gating linear");
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);   // (opus: pointer arithmetic keeps it SHARED - through uintptr_t every plain access was a generic LD/ST)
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
      barExpect(wBar, LY::WCH);
      for (int j = 0; j < 4; ++j) tma3(su(sW) + j * 16384, &p.mw, wBar, 0, 128 * j);
    } else {
      barExpect(wBar, 2 * LY::WCH);
#pragma unroll
      for (int kc = 0; kc < 2; ++kc) {
        if constexpr (!GATE) {
#pragma unroll
          for (int b = 0; b < 2; ++b) tma3(su(sW) + kc * LY::WCH + b * 32768, &p.mw, wBar, 64 * kc, 256 * b);
        } else {
#pragma unroll
          for (int b = 0; b < LY::NB; ++b) tma3(su(sW) + kc * LY::WCH + b * 16384, &p.mw, wBar, 64 * kc, 128 * b);
        }
      }
    }
  }
  __syncthreads();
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
  const int stride = (int)gridDim.x * RR, first = (int)blockIdx.x * RR + wg;
  const int nIter = first < p.tiles ? (p.tiles - first + stride - 1) / stride : 0;
  const bool issuer = wiw == 0 && lane == 0;
  const CUtensorMap *maEdge = &p.ma, *mbEdge = &p.mb;
  int body = p.tiles;
  if constexpr (EDGE) { maEdge = &p.aEdge; mbEdge = &p.bEdge; body = p.body; }
  auto issue = [&](int k) {
    const int t = first + k * stride, s = wg * NST + (k % NST);
    const bool tail = EDGE && t >= body;
    const int i = tail ? 4 * (t - body) : t / p.tilesRow;
    const int j0 = tail ? p.tilesRow * 64 : (t % p.tilesRow) * 64;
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
  barWait(wBar, 0);
  const uint64_t dw = desc(su(sW));
  const uint32_t wlo = (uint32_t)dw, whi = (uint32_t)(dw >> 32);
  auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
  [[maybe_unused]] uint4 wln[2][4];
  if constexpr (FOLD && RR == 3) {
    if (p.lnhW) {
#pragma unroll
      for (int nb = 0; nb < 2; ++nb) {
#pragma unroll
        for (int u = 0; u < 4; ++u) { wln[nb][u] = __ldg(p.lnhW + ((nb * 8 + g) * 4 + q) * 4 + u); }
      }
    }
  }
  auto step = [&](int k, auto tailTag) {
    constexpr bool tail = decltype(tailTag)::value;
    const int t = first + k * stride, s = wg * NST + (k % NST);
    const int i = tail ? 4 * (t - body) : t / p.tilesRow;
    const int j0 = tail ? p.tilesRow * 64 : (t % p.tilesRow) * 64;
    const uint32_t st = su(smem) + s * STG;
    uint8_t* stp = smem + s * STG;
    // this thread's two positions and their masks (a position past the chain: 0)
    const int row = i + (tail ? wiw : 0);
    const int jA = j0 + (tail ? 0 : 16 * wiw) + g, jB = jA + 8;
    float mA = 0.f, mB = 0.f;
    if (row < p.L) {
      if (jA < p.L) mA = p.mask ? p.mask[p.T ? (size_t)jA * p.L + row : (size_t)row * p.L + jA] : 1.f;
      if (jB < p.L) mB = p.mask ? p.mask[p.T ? (size_t)jB * p.L + row : (size_t)row * p.L + jB] : 1.f;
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
      if constexpr (FOLD) {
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
        const float mArA = fmaf(-meanA, rA, 0.25f), mBrB = fmaf(-meanB, rB, 0.25f);
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          fa[ks][0] = packH(fmaf(bflo(fa[ks][0]), rA, mArA), fmaf(bfhi(fa[ks][0]), rA, mArA));
          fa[ks][1] = packH(fmaf(bflo(fa[ks][1]), rB, mBrB), fmaf(bfhi(fa[ks][1]), rB, mBrB));
          fa[ks][2] = packH(fmaf(bflo(fa[ks][2]), rA, mArA), fmaf(bfhi(fa[ks][2]), rA, mArA));
          fa[ks][3] = packH(fmaf(bflo(fa[ks][3]), rB, mBrB), fmaf(bfhi(fa[ks][3]), rB, mBrB));
        }
      } else {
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
      }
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
          uint32_t pA[4], pB[4];
#pragma unroll
          for (int m = 0; m < 4; ++m) {
            const int nb = n4 + m;
            const int nbb = SWZ ? (nb ^ 1) : nb;
            float2 bp = make_float2(0.f, 0.f), bg = bp;
            if constexpr (!FOLD) {
              if (!interleaved && p.bias) { bp = __ldg(reinterpret_cast<const float2*>(p.bias + blk * 128 + 8 * (off + nb) + 2 * q)); bg = __ldg(reinterpret_cast<const float2*>(p.bias + 256 + blk * 128 + 8 * (off + nb) + 2 * q)); }
            }
            if (p.pk && (FOLD || !p.bias)) {
              auto gate2 = [](float p0, float p1, float g0, float g1, uint32_t hm) {
                uint32_t t, r;
                asm("{\n .reg .b32 h;\n mul.rn.bf16x2 h, %1, %2;\n tanh.approx.bf16x2 %0, h;\n}\n" : "=r"(t) : "r"(packB2(g0, g1)), "r"(0x3F003F00u));
                asm("fma.rn.bf16x2 %0, %1, %2, %2;\n" : "=r"(t) : "r"(t), "r"(hm));
                asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(r) : "r"(packB2(p0, p1)), "r"(t));
                return r;
              };
              pA[m] = gate2(accP[4 * nb], accP[4 * nbb + 1], gates[4 * nb], gates[4 * nbb + 1], hmA);
              pB[m] = gate2(accP[4 * nb + 2], accP[4 * nbb + 3], gates[4 * nb + 2], gates[4 * nbb + 3], hmB);
            } else {
              pA[m] = packB2((accP[4 * nb] + bp.x) * sg(gates[4 * nb] + bg.x) * mA, (accP[4 * nbb + 1] + bp.y) * sg(gates[4 * nbb + 1] + bg.y) * mA);
              pB[m] = packB2((accP[4 * nb + 2] + bp.x) * sg(gates[4 * nb + 2] + bg.x) * mB, (accP[4 * nbb + 3] + bp.y) * sg(gates[4 * nbb + 3] + bg.y) * mB);
            }
          }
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
      if (p.pk && (FOLD || !p.bias)) {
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
      {
#pragma unroll
        for (int n4 = 0; n4 < count; n4 += 4) {
          uint32_t pk[4];
#pragma unroll
          for (int m = 0; m < 4; ++m) {
            const int nb = n4 + m;
            float2 bp = make_float2(0.f, 0.f), bg = bp;      // (this thread's two columns of the block: a's channel and b's)
            if (!interleaved && p.bias) { bp = __ldg(reinterpret_cast<const float2*>(p.bias + blk * 128 + 8 * (off + nb) + 2 * q)); bg = __ldg(reinterpret_cast<const float2*>(p.bias + 256 + blk * 128 + 8 * (off + nb) + 2 * q)); }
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
    // Pair K16 fragments into K32 registers. tinPackE8K applies the
    // matching column permutation once per folded matrix (WARP 14c2bb6e).
    [[maybe_unused]] uint32_t a8[4][4];
    if constexpr (E8) {
#pragma unroll
      for (int j = 0; j < KS; ++j) {
        a8[j / 2][(j % 2) * 2] = e8pair(fa[j][0]) | (e8pair(fa[j][2]) << 16);
        a8[j / 2][(j % 2) * 2 + 1] = e8pair(fa[j][1]) | (e8pair(fa[j][3]) << 16);
      }
    }
    auto project = [&](auto tag) {
      constexpr int piece = decltype(tag)::value;
      wgFence();
      if constexpr (E8) {
        constexpr int O = piece * 16384;
        mma128e8<O, 0>(accP, a8[0], wlo, whi);
        mma128e8<O + 32>(accP, a8[1], wlo, whi);
        mma128e8<O + 64>(accP, a8[2], wlo, whi);
        mma128e8<O + 96>(accP, a8[3], wlo, whi);
      } else prod<piece, LY::WCH>(accP, fa, wlo, whi);
      if constexpr (!interleaved) prod<piece + 2, LY::WCH>(accG, fa, wlo, whi);
      wgCommit();
      wgWait0();
      planes(tag);
    };
    project(std::integral_constant<int, 0>{});
    project(std::integral_constant<int, 1>{});
    if constexpr (interleaved) {
      static_assert(!GATE);
      project(std::integral_constant<int, 2>{});
      project(std::integral_constant<int, 3>{});
    }
    // Opus da55884f logit projection, scheduled after the triangle products while fa is still live.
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
#pragma unroll
          for (int nb = 0; nb < 2; ++nb) {
            float* o = p.lnhOut + (size_t)(8 * nb + 2 * q) * (size_t)p.lnhStride;
            if (jA < p.L) { o[posA] = la[nb][0]; o[(size_t)p.lnhStride + posA] = la[nb][1]; }
            if (jB < p.L) { o[posB] = la[nb][2]; o[(size_t)p.lnhStride + posB] = la[nb][3]; }
          }
        }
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
  if constexpr (EDGE) nFull = first < body ? (body - first + stride - 1) / stride : 0;
  for (int k = 0; k < nFull; ++k) step(k, std::false_type{});
  if constexpr (EDGE) if (nFull < nIter) step(nFull, std::true_type{});
  if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
#endif
}

// the three weights K-major in one buffer, [640][C]: the projection's 2 C columns, the gate's, the gating linear's C - made once
inline const half* packed(const half* Wp, const half* Wgate, const half* Wg) {
  static LF_TLS std::map<const half*, half*> made;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { for (auto& [k, v] : made) CK(cudaFreeAsync(v, STREAM)); made.clear(); }); hooked = true; }
  auto it = made.find(Wp);
  if (it != made.end()) return it->second;
  half* d; CK(cudaMalloc(&d, (size_t)640 * C * 2));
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
  half* d; CK(cudaMalloc(&d, (size_t)512 * C * 2));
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
__global__ void packConcatK(const half* __restrict__ wpg, const half* __restrict__ Wg, half* __restrict__ out) {
  const unsigned e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= 640u * C) return;
  const unsigned n = e / C, k = e - n * C;
  out[e] = n < 512u ? wpg[(size_t)k * 512 + n] : Wg[(size_t)k * C + (n - 512u)];
}
inline const half* packedConcat(const half* wpg, const half* Wg) {
  static LF_TLS std::map<const half*, half*> made;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { for (auto& [k, v] : made) CK(cudaFreeAsync(v, STREAM)); made.clear(); }); hooked = true; }
  auto it = made.find(wpg);
  if (it != made.end()) return it->second;
  half* d; CK(cudaMalloc(&d, (size_t)640 * C * 2));
  packConcatK<<<(640 * C + 255) / 256, 256, 0, STREAM>>>(wpg, Wg, d);
  return made[wpg] = d;
}
// Zero-sum LayerNorm algebraic fold (OPUS 6bdf5731): (z + 0.25) W' = z (gamma*W) + sum(beta*W)
// since sum(z) = 0; eliminates all gamma/beta loads & affine FMAs in tin90K (both 8-bit and 16-bit).
__global__ void foldZeroSum4iK(const half* __restrict__ Wp, const half* __restrict__ Wgate,
                               const float* __restrict__ g, const float* __restrict__ b, half* __restrict__ dst) {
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
  half* d; CK(cudaMalloc(&d, (size_t)512 * C * 2));
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  if (cap == cudaStreamCaptureStatusNone) foldZeroSum4iK<<<512, C, 0, STREAM>>>(Wp, Wgate, g, b, d);
  else {
    static LF_TLS cudaStream_t side = nullptr;
    if (!side) CK(cudaStreamCreate(&side));
    foldZeroSum4iK<<<512, C, 0, side>>>(Wp, Wgate, g, b, d);
    CK(cudaStreamSynchronize(side));
  }
  return made[key] = d;
}

// Adapted from OPUS 8affff89 / 82bb6854. Keep the original FP32
// gate computation for both plane types.
inline bool threeGroups() {
  static const bool on = !getenv("AF3_TIN3") || atoi(getenv("AF3_TIN3"));
  return on;
}
// Each CTA packs four rows. The folded input has mean 1/4, so
// rounding all 128 weights separately introduces a shared bias.
// Each warp greedily reduces the expected squared output error for
// isotropic, zero-mean normalized inputs (WARP, issue 1 #7836483145).
__global__ void tinPackE8K(const half* w, uint8_t* out, int rounds) {
  const int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x & 31;
  int code[4];
  float val[4], err[4], sum = 0.f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int k = lane + 32 * j;
    const int ch = (k & ~15) + 8 * ((k & 3) >> 1) + 2 * ((k >> 2) & 3) + (k & 1);
    float x = __half2float(w[row * C + ch]);
    __nv_fp8_e4m3 e(x);
    val[j] = float(e);
    code[j] = (e.__x & 128) ? -(e.__x & 127) : e.__x;
    err[j] = val[j] - x;
    sum += err[j];
  }
  for (int d = 16; d; d >>= 1) sum += __shfl_xor_sync(~0u, sum, d);
  constexpr float A = 128.f / 127.f, B = 1.f / 16.f - 1.f / 127.f;
  for (int step = 0; step < rounds; ++step) {
    // A step against the sign of the sum can trade a larger rounding
    // error on one weight for a smaller bias across the row.
    const int dir = sum < 0.f ? 1 : -1;
    float best = 0.f, change = 0.f;
    int which = -1;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c = code[j] + dir;
      __nv_fp8_e4m3 e;
      e.__x = c < 0 ? 128 - c : c;
      const float delta = float(e) - val[j];
      float cost = delta * (A * (2.f * err[j] + delta) + B * (2.f * sum + delta));
      if (abs(c) <= 126 && cost < best) { best = cost; which = j; change = delta; }
    }
    float win = best;
    for (int d = 16; d; d >>= 1) win = fminf(win, __shfl_xor_sync(~0u, win, d));
    if (win >= 0.f) break;
    int winner = __ffs(__ballot_sync(~0u, win == best)) - 1;
    sum += __shfl_sync(~0u, change, winner);
#pragma unroll
    for (int j = 0; j < 4; ++j) if (lane == winner && which == j) {
      code[j] += dir;
      err[j] += change;
      val[j] += change;
    }
  }
#pragma unroll
  for (int j = 0; j < 4; ++j)
    out[row * C + lane + 32 * j] = code[j] < 0 ? 128 - code[j] : code[j];
}
inline const uint8_t* tinE8Weight(const half* w) {
  static LF_TLS std::map<const half*, uint8_t*> made;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { for (auto& e : made) CK(cudaFreeAsync(e.second, STREAM)); made.clear(); }); hooked = true; }
  auto it = made.find(w);
  if (it != made.end()) return it->second;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  if (cap != cudaStreamCaptureStatusNone) return nullptr;     // (a first sight inside a capture: this call stays f16, nothing made)
  uint8_t* d; CK(cudaMalloc(&d, (size_t)512 * C));
  tinPackE8K<<<128, C, 0, STREAM>>>(w, d, 16);
#ifdef LF_AF3_RING
  ef2sat::e8Sat("tin90.weight", d, (size_t)512 * C);
#endif
  return made[w] = d;
}
template <bool P16, bool SWZ = false, bool FOLD = false, bool E8 = false, class P>
inline bool launchThree(const P& p, int sms) {
  constexpr int bytes = Lay<false, 2, false, 3>::SMEM;
  static LF_TLS bool ready = false;
  if (!ready) {
    smemAttrNamed((tin90K<false, 2, P, P16, 3, SWZ, FOLD, E8>), bytes, SWZ ? "tin90K<3wg,swz>" : "tin90K<3wg>");
    ready = true;
  }
  tin90K<false, 2, P, P16, 3, SWZ, FOLD, E8><<<dim3((unsigned)std::min((p.tiles + 2) / 3, sms)), dim3(384), (size_t)bytes, STREAM>>>(p);
  return true;
}
template <bool P16, class P>
inline bool launchThreeSwzFold(const P& p, int sms, bool swz, bool fold) {
  if (swz && fold) return launchThree<P16, true, true>(p, sms);
  if (swz)         return launchThree<P16, true, false>(p, sms);
  if (fold)        return launchThree<P16, false, true>(p, sms);
  return launchThree<P16, false, false>(p, sms);
}

// ---- LNH (OPUS da55884f): single-track pair logits fused into the next block's first tin90K (trunk.cuh, scheduleSingleTrack)
__global__ void lnhFoldK(const half* __restrict__ W, const float* __restrict__ g, const float* __restrict__ b, half* __restrict__ dst) {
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
  dst[(size_t)((((nb * 8 + gg) * 4 + qq) * 8 + ks) * 2 + hf) * 2 + e] = __float2half_rn(a + delta);
}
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
  half* d; CK(cudaMalloc(&d, (size_t)16 * C * 2));
  lnhFoldK<<<16, C, 0, STREAM>>>(W, g, b, d);
  return reinterpret_cast<const uint4*>(made[key] = d);
}
struct LnhFuse {
  bool afterTriangles = false;
  bool want = false;
  const half* W = nullptr; const float *g = nullptr, *b = nullptr;
  float* out = nullptr; size_t stride = 0;
  std::function<void()> fork, standalone;
};
inline LF_TLS LnhFuse LNH;
inline void lnhStandalone() { auto f = std::move(LNH.standalone); LNH = {}; f(); }
inline bool lnhTake(bool fuses, Params& p) {
  if (!LNH.want) return false;
  const uint4* w = fuses ? lnhPacked(LNH.W, LNH.g, LNH.b) : nullptr;
  if (!w) { lnhStandalone(); return false; }
  p.lnhW = w; p.lnhOut = LNH.out; p.lnhStride = (long long)LNH.stride;
  return true;
}
inline void startSingleTrack() {
  auto f = std::move(LNH.fork);
  LNH = {};
  f();
}
struct LnhForkAfter {
  bool on;
  ~LnhForkAfter() {
    if (!on) return;
    if (LNH.afterTriangles) LNH.want = false;
    else startSingleTrack();
  }
};

// The bf16-plane form (the path without the 8-bit forms: --no-fp8, where this card's fold fell back to triIn256K): the planes in
// the OUTGOING layout for either direction, as the e4m3 form's (T: the pair read transposed) - the contraction then sums over the
// contiguous index alone, so the padding rows, zeroed once and never run, are never summed. The gate is tout90::runGated's.
// TIN90_P16=0 for triIn256K
inline bool run16(bool pair16, const float* pair, const float* mask, const float* lnScale, const float* lnOffset, const half* Wp, const half* Wgate,
                  __nv_bfloat16* a, __nv_bfloat16* b, int L, int Lp, bool T, const half* packedW = nullptr, const float* bias = nullptr, int pitch = 0) {
  static const bool on = hopperKernels() && !(getenv("TIN90_P16") && !atoi(getenv("TIN90_P16")));
  const bool tin3 = threeGroups() && !packedW && !bias;
  static const bool tinSwzEnv = !(getenv("AF3_TIN_SWZ") && !atoi(getenv("AF3_TIN_SWZ")));
  static const bool tinFoldEnv = !(getenv("AF3_TIN_FOLD") && !atoi(getenv("AF3_TIN_FOLD")));
  const bool launches = on && pair16 && L >= h90TriMin() && Lp % 16 == 0;
  Params p;
  const LnhForkAfter lnhAfter{ lnhTake(launches && tin3 && useFold(L) && tinFoldEnv, p) };
  if (!launches) return false;
  const uint64_t ld = pitch ? pitch : Lp;
  const uint64_t plane = ld * Lp;
  const bool tinSwz = tin3 && useFold(L) && tinSwzEnv;
  const bool tinFold = tin3 && useFold(L) && tinFoldEnv;
  const auto abSw = tinSwz ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_NONE;
  p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)L, (uint64_t)L }, { (uint64_t)C * 2, (uint64_t)L * C * 2 },
                    T ? std::array<uint32_t, 3>{ 64, 1, 64 } : std::array<uint32_t, 3>{ 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.ma = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, a, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { ld * 2, plane * 2 }, { 64, 1, 64 }, abSw);
  p.mb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, b, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { ld * 2, plane * 2 }, { 64, 1, 64 }, abSw);
  p.mt = p.ma;
  p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16,
                    packedW ? packedW : (tinFold ? packed4iFolded(Wp, Wgate, lnScale, lnOffset) : (tin3 ? packed4<true>(Wp, Wgate) : packed4(Wp, Wgate))),
                    { (uint64_t)C, 512, 1 }, { (uint64_t)C * 2, (uint64_t)512 * C * 2 },
                    { 64, 256, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.gamma = lnScale; p.beta = lnOffset; p.mask = mask; p.bias = bias; p.L = L; p.Lp = Lp; p.tilesRow = (Lp + 63) / 64; p.tiles = Lp * p.tilesRow; p.T = T;
  static const bool tinPk = !(getenv("AF3_TIN_PK") && !atoi(getenv("AF3_TIN_PK")));
  p.pk = tinFold && tinPk;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  if (L < Lp) {                              // (the padding rows are not tiles: zeroed once a buffer, as run's)
    static LF_TLS std::set<std::tuple<const void*, const void*, int, int>> zeroed;
    static LF_TLS const bool hookZ = (FORGET_HOOKS.push_back([] { zeroed.clear(); }), true);
    (void)hookZ;
    if (zeroed.insert(std::make_tuple((const void*)a, (const void*)b, L, (int)ld)).second) {
      CK(cudaMemsetAsync(a, 0, plane * C * 2, STREAM)); CK(cudaMemsetAsync(b, 0, plane * C * 2, STREAM));
    }
    p.tiles = L * p.tilesRow;
  }
  if (tin3) {
    static const bool tinEdge16 = !(getenv("AF3_TIN16_EDGE") && !atoi(getenv("AF3_TIN16_EDGE")));
    const int rem = L & 63;
    const int eTiles = L * (L / 64) + (L + 3) / 4;
    const int eGrid = std::min((eTiles + 2) / 3, sms);
    if (useFold(L) && tinEdge16 && L >= 129 && rem >= 1 && rem <= 16 && Lp == (L / 64) * 64 + 16 && (L + 3) / 4 <= 3 * eGrid) {
      EdgeParams e{};
      static_cast<Params&>(e) = p;
      e.a = nullptr; e.b = nullptr;
      e.tilesRow = L / 64;
      e.body = L * e.tilesRow;
      e.tiles = eTiles;
      const uint64_t fast = C * 2, slow = fast * L;
      e.mt = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {C, (uint64_t)L, (uint64_t)L},
                        {T ? slow : fast, T ? fast : slow}, {64, 16, 4}, CU_TENSOR_MAP_SWIZZLE_128B);
      auto edgeMap = [&](__nv_bfloat16* v) {
        return tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, v, {(uint64_t)Lp, (uint64_t)Lp, C},
                          {ld * 2, plane * 2}, {16, 4, 64}, CU_TENSOR_MAP_SWIZZLE_NONE);
      };
      e.aEdge = edgeMap(a); e.bEdge = edgeMap(b);
      return launchThreeSwzFold<true>(e, sms, tinSwz, tinFold);
    }
    return launchThreeSwzFold<true>(p, sms, tinSwz, tinFold);
  }
  static LF_TLS bool attr = false;
  constexpr int SM = Lay<false, 2, true>::SMEM;
  if (!attr) { smemAttrNamed((tin90K<false, 2, Params, true>), (size_t)SM, "tin90::tin90K<false,2,P16>"); attr = true; }
  tin90K<false, 2, Params, true><<<dim3((unsigned)std::min((p.tiles + R - 1) / R, sms)), dim3(NTHR), (size_t)SM, STREAM>>>(p);
  return true;
}
// where it runs: a Hopper card in a build that holds the kernel, a bf16 pair, planes padded to 16 (the FP8 contraction's)
// (t2 == nullptr skips the gating linear so tout90::runGated computes it; packedW: [640][C] if t2 else [512][C]; bias: Params' bias)
inline bool run(bool pair16, const float* pair, const float* mask, const float* lnScale, const float* lnOffset, const half* Wp, const half* Wgate,
                const half* Wg, uint8_t* a, uint8_t* b, half* t2, int L, int Lp, bool T, const half* packedW = nullptr, const float* bias = nullptr, int pitch = 0) {
  static const bool hopper = hopperKernels();
  static const bool tinSwzEnv = !(getenv("AF3_TIN_SWZ") && !atoi(getenv("AF3_TIN_SWZ")));
  static const bool tinFoldEnv = !(getenv("AF3_TIN_FOLD") && !atoi(getenv("AF3_TIN_FOLD")));
  const bool launches = hopper && pair16 && L >= h90TriMin() && Lp % 16 == 0;
  const bool tin3 = !t2 && threeGroups() && !packedW && !bias;
  const bool tinSwz = tin3 && useFold(L) && tinSwzEnv;
  const bool tinFold = tin3 && useFold(L) && tinFoldEnv;
  Params p;
  const LnhForkAfter lnhAfter{ lnhTake(launches && tinFold, p) };
  if (!launches) return false;
  const uint64_t ld = pitch ? pitch : Lp;
  const uint64_t plane = ld * Lp;
  const auto abSw = tinSwz ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_NONE;
  p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)L, (uint64_t)L }, { (uint64_t)C * 2, (uint64_t)L * C * 2 },
                    T ? std::array<uint32_t, 3>{ 64, 1, 64 } : std::array<uint32_t, 3>{ 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.ma = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, a, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { ld, plane }, { 64, 1, 64 }, abSw);
  p.mb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, b, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { ld, plane }, { 64, 1, 64 }, abSw);
  p.gamma = lnScale; p.beta = lnOffset; p.mask = mask; p.bias = bias; p.L = L; p.Lp = Lp; p.tilesRow = (Lp + 63) / 64; p.tiles = Lp * p.tilesRow; p.T = T;
  static const bool tinFast = !(getenv("AF3_TIN_FAST") && !atoi(getenv("AF3_TIN_FAST")));
  p.pk = tinFold && tinFast;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  if (t2) {
    p.mt = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, t2, { (uint64_t)C, (uint64_t)Lp, (uint64_t)Lp }, { (uint64_t)C * 2, (uint64_t)Lp * C * 2 },
                      T ? std::array<uint32_t, 3>{ 64, 1, 64 } : std::array<uint32_t, 3>{ 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, packedW ? packedW : packed(Wp, Wgate, Wg), { (uint64_t)C, 640, 1 }, { (uint64_t)C * 2, (uint64_t)640 * C * 2 },
                      { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    static LF_TLS bool attr = false;
    constexpr int SM = Lay<true, 2>::SMEM;
    if (!attr) { smemAttrNamed((tin90K<true, 2>), (size_t)SM, "tin90::tin90K"); attr = true; }
    tin90K<true, 2><<<(unsigned)std::min((p.tiles + R - 1) / R, sms), NTHR, SM, STREAM>>>(p);
  } else {
    const auto* w8 = pack8 && tinFold && tinSwz && L >= 384 && sms == 114 ?
        tinE8Weight(packed4iFolded(Wp, Wgate, lnScale, lnOffset)) : nullptr;
    if (w8) {
      p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w8,
                        {128, 512, 1}, {128, 65536}, {128, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    } else {
      // Prepacked weights have a different column order. Keep the
      // biased epilogue in the two-group kernel to limit registers.
      p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16,
                        packedW ? packedW : (tinFold ? packed4iFolded(Wp, Wgate, lnScale, lnOffset) : (tin3 ? packed4<true>(Wp, Wgate) : packed4(Wp, Wgate))),
                        { (uint64_t)C, 512, 1 }, { (uint64_t)C * 2, (uint64_t)512 * C * 2 },
                        { 64, 256, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    }
    static LF_TLS bool attr = false;
    constexpr int SM = Lay<false, 3>::SMEM;
    if (!attr) { smemAttrNamed((tin90K<false, 3>), (size_t)SM, "tin90::tin90K<false,3>"); attr = true; }
    // (the planes' padding ROWS are not tiles, as in ESMFold2's triIn90W8K: a job's first call zeroes a and b and the tiles of
    // rows past L are not run - at 261 tokens 1,360 tiles are 1,305, six waves of two a block over the SMs are five.
    // AF3_TIN_ROWS=0 runs them as before)
    static const bool skipRows = !(getenv("AF3_TIN_ROWS") && !atoi(getenv("AF3_TIN_ROWS")));
    if (skipRows && L < Lp) {
      static LF_TLS std::set<std::tuple<const void*, const void*, int, int>> zeroed;
      static LF_TLS const bool hookZ = (FORGET_HOOKS.push_back([] { zeroed.clear(); }), true);
      (void)hookZ;
      if (zeroed.insert(std::make_tuple((const void*)a, (const void*)b, L, (int)ld)).second) {
        CK(cudaMemsetAsync(a, 0, plane * C, STREAM)); CK(cudaMemsetAsync(b, 0, plane * C, STREAM));
      }
      p.tiles = L * p.tilesRow;
    }
    // Pack the final 1..16 positions of four rows into one 64-position tile.
    // These lengths save a wave at 228 workers. With no gate, mt is available
    // for the input map, whose strides put the short dimension first.
    if (skipRows && sms >= 114 && L < Lp && Lp <= (L / 64) * 64 + 32 &&
        ((L >= 193 && L <= 207) || (L >= 257 && L <= 268) || (tinFast && L >= 513 && L <= 528))) {
      EdgeParams e{};
      static_cast<Params&>(e) = p;
      static const bool tinWideEdge = !(getenv("AF3_TIN_WE") && !atoi(getenv("AF3_TIN_WE")));
      const bool wideE = tin3 && (useFold(L) ? tinWideEdge && Lp == (L / 64) * 64 + 32
          : ((L >= 257 && L <= 268 && Lp == 288) || (L >= 513 && L <= 528 && Lp == 544)));
      e.a = wideE ? nullptr : a; e.b = wideE ? nullptr : b;
      e.tilesRow = L / 64;
      e.body = L * e.tilesRow;
      e.tiles = e.body + (L + 3) / 4;
      const uint64_t fast = C * 2, slow = fast * L;
      e.mt = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {C, (uint64_t)L, (uint64_t)L},
                         {T ? slow : fast, T ? fast : slow}, {64, 16, 4}, CU_TENSOR_MAP_SWIZZLE_128B);
      auto edgeMap = [&](uint8_t* v) {
        return tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, v, {(uint64_t)Lp, (uint64_t)(wideE ? L : Lp), C},
                           {ld, plane}, {wideE ? 32u : 16u, 4, 64}, CU_TENSOR_MAP_SWIZZLE_NONE);
      };
      e.aEdge = edgeMap(a); e.bEdge = edgeMap(b);
      if (w8) return launchThree<false, true, true, true>(e, sms);
      if (tin3) return launchThreeSwzFold<false>(e, sms, tinSwz, tinFold);
      static LF_TLS bool attrE = false;
      if (!attrE) { smemAttrNamed((tin90K<false, 3, EdgeParams>), (size_t)SM, "tin90K<edge>"); attrE = true; }
      tin90K<false, 3, EdgeParams><<<dim3((unsigned)sms), dim3(NTHR), (size_t)SM, STREAM>>>(e);
      return true;
    }
    if (w8) return launchThree<false, true, true, true>(p, sms);
    if (tin3) return launchThreeSwzFold<false>(p, sms, tinSwz, tinFold);
    tin90K<false, 3><<<dim3((unsigned)std::min((p.tiles + R - 1) / R, sms)), dim3(NTHR), (size_t)SM, STREAM>>>(p);
  }
  return true;
}
}  // namespace tin90
