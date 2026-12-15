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
#include "gin90.cuh"
#include <cuda_fp8.h>

namespace tin90 {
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

};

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
#endif

struct EdgeParams : Params {
  CUtensorMap aEdge, bEdge;
  int body;
};

template <bool GATE = true, int NST = 2, class P = Params, bool P16 = false, int RR = R, bool WIDE = false>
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
  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  for (int i = tid; i < tin90::C; i += RR * 128) { sG[i] = p.gamma[i]; sB[i] = p.beta[i]; }
  if (tid == 0) {
    for (int s = 0; s < RR * NST; ++s) barInit(full + s, 1);
    barInit(wBar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wBar, 2 * LY::WCH);
#pragma unroll
    for (int kc = 0; kc < 2; ++kc) {
#pragma unroll
      for (int b = 0; b < LY::NB; ++b) tma3(su(sW) + kc * LY::WCH + b * 16384, &p.mw, wBar, 64 * kc, 128 * b);
    }
  }
  __syncthreads();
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
  auto step = [&](int k, bool tail) {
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
      float sa = 0.f, sb = 0.f;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        sa += (bflo(fa[ks][0]) + bfhi(fa[ks][0])) + (bflo(fa[ks][2]) + bfhi(fa[ks][2]));
        sb += (bflo(fa[ks][1]) + bfhi(fa[ks][1])) + (bflo(fa[ks][3]) + bfhi(fa[ks][3]));
      }
      sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
      sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
      const float meanA = sa * (1.f / tin90::C), meanB = sb * (1.f / tin90::C);
      float va = 0.f, vb = 0.f;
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
#pragma unroll
        for (int n4 = 0; n4 < count; n4 += 4) {
          uint32_t pA[4], pB[4];
#pragma unroll
          for (int m = 0; m < 4; ++m) {
            const int nb = n4 + m;
            float2 bp = make_float2(0.f, 0.f), bg = bp;
            if (!interleaved && p.bias) { bp = __ldg(reinterpret_cast<const float2*>(p.bias + blk * 128 + 8 * (off + nb) + 2 * q)); bg = __ldg(reinterpret_cast<const float2*>(p.bias + 256 + blk * 128 + 8 * (off + nb) + 2 * q)); }
            pA[m] = packB2((accP[4 * nb] + bp.x) * sg(gates[4 * nb] + bg.x) * mA, (accP[4 * nb + 1] + bp.y) * sg(gates[4 * nb + 1] + bg.y) * mA);
            pB[m] = packB2((accP[4 * nb + 2] + bp.x) * sg(gates[4 * nb + 2] + bg.x) * mB, (accP[4 * nb + 3] + bp.y) * sg(gates[4 * nb + 3] + bg.y) * mB);
          }
          const uint32_t ch = 4u * (uint32_t)(off + n4 + (lane >> 3)) + mch;
          const uint32_t at = sP + ((mrow & 1) ? 8192u : 0u) + ch * 128u + 32u * wiw;
          asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(at), "r"(pA[0]), "r"(pA[1]), "r"(pA[2]), "r"(pA[3]) : "memory");
          asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(at + 16u), "r"(pB[0]), "r"(pB[1]), "r"(pB[2]), "r"(pB[3]) : "memory");
        }
        if constexpr (!store) return;
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        barSync(1 + wg);
        if (issuer) {
          store3(&p.ma, sP, j0, i, 64 * blk); store3(&p.mb, sP + 8192u, j0, i, 64 * blk);
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        }
        return;
      }
      // Opus 52adb320. Spread four rows across 32-byte sectors.
      // Zero their high halves once. Block 1 reuses block 0's buffer
      // after both stores have read it. Keep 16-byte edges packed.
      const bool wide = WIDE && tail;
      if (wide) {
        if constexpr (piece == 0) {
          barSync(1 + wg);
#pragma unroll
          for (int u = 0; u < 4; ++u)
            *reinterpret_cast<uint4*>(stp + ((u * 128 + (tid & 127)) << 5) + 16) = make_uint4(0, 0, 0, 0);
        } else if constexpr (blk == 1 && off == 0) {
          if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
          barSync(1 + wg);
        }
      }
      uint8_t* sA = wide ? stp : stp + blk * 8192;
      // a 16-bit element is one channel's two tokens (rows g and g + 8), so stmatrix.trans lays the warp's 16 tokens of a channel
      // down at once, in the order (0, 8, 1, 9, ...): the planes' token axis is the one the contraction sums over and a and b take
      // the same order, so the product is what it was. A matrix is one 8-column block - four a channels and their four b's - and
      // each of its rows goes where this lane says: row 2 t the a plane's channel, row 2 t + 1 the b plane's
      const uint32_t mrow = lane & 7, mch = mrow >> 1;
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
        const uint32_t at = ((mrow & 1) ? 4096u : 0u) + ch * 64u + 16u * wiw;
        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n"
                     :: "r"(su(sA) + (wide ? 2 * at : at)), "r"(pk[0]), "r"(pk[1]), "r"(pk[2]), "r"(pk[3]) : "memory");
      }
      if constexpr (!store) return;
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      barSync(1 + wg);
      if (issuer) {
        store3(tail ? maEdge : &p.ma, su(sA), j0, i, 64 * blk);
        store3(tail ? mbEdge : &p.mb, su(sA) + (wide ? 8192 : 4096), j0, i, 64 * blk);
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
    project(std::integral_constant<int, 0>{});
    project(std::integral_constant<int, 1>{});
    if constexpr (interleaved) {
      static_assert(!GATE);
      project(std::integral_constant<int, 2>{});
      project(std::integral_constant<int, 3>{});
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
  if constexpr (EDGE) nFull = (body - first + stride - 1) / stride;
  for (int k = 0; k < nFull; ++k) step(k, false);
  if constexpr (EDGE) if (nFull < nIter) step(nFull, true);
  if (issuer) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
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
// Adapted from OPUS 8affff89 / 82bb6854. Keep the original FP32
// gate computation for both plane types.
inline bool threeGroups() {
  static const bool on = !getenv("AF3_TIN3") || atoi(getenv("AF3_TIN3"));
  return on;
}
template <bool P16, bool WIDE = false, class P>
inline bool launchThree(const P& p, int sms) {
  constexpr int bytes = Lay<false, 2, false, 3>::SMEM;
  static LF_TLS bool ready = false;
  if (!ready) {
    smemAttrNamed((tin90K<false, 2, P, P16, 3, WIDE>), bytes, "tin90K<3wg>");
    ready = true;
  }
  tin90K<false, 2, P, P16, 3, WIDE><<<std::min((p.tiles + 2) / 3, sms), 384, bytes, STREAM>>>(p);
  return true;
}

// The bf16-plane form (the path without the 8-bit forms: --no-fp8, where this card's fold fell back to triIn256K): the planes in
// the OUTGOING layout for either direction, as the e4m3 form's (T: the pair read transposed) - the contraction then sums over the
// contiguous index alone, so the padding rows, zeroed once and never run, are never summed. The gate is tout90::runGated's.
// TIN90_P16=0 for triIn256K
inline bool run16(bool pair16, const float* pair, const float* mask, const float* lnScale, const float* lnOffset, const half* Wp, const half* Wgate,
                  __nv_bfloat16* a, __nv_bfloat16* b, int L, int Lp, bool T) {
  static const bool on = hopperKernels() && !(getenv("TIN90_P16") && !atoi(getenv("TIN90_P16")));
  if (!on || !pair16 || L < h90TriMin() || Lp % 16) return false;
  const uint64_t plane = (uint64_t)Lp * Lp;
  Params p;
  p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)L, (uint64_t)L }, { (uint64_t)C * 2, (uint64_t)L * C * 2 },
                    T ? std::array<uint32_t, 3>{ 64, 1, 64 } : std::array<uint32_t, 3>{ 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.ma = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, a, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  p.mb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, b, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  p.mt = p.ma;
  const bool tin3 = threeGroups();
  p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, tin3 ? packed4<true>(Wp, Wgate) : packed4(Wp, Wgate), { (uint64_t)C, 512, 1 }, { (uint64_t)C * 2, (uint64_t)512 * C * 2 },
                    { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.gamma = lnScale; p.beta = lnOffset; p.mask = mask; p.bias = nullptr; p.L = L; p.Lp = Lp; p.tilesRow = (Lp + 63) / 64; p.tiles = Lp * p.tilesRow; p.T = T;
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
  if (tin3) return launchThree<true>(p, sms);
  static LF_TLS bool attr = false;
  constexpr int SM = Lay<false, 2, true>::SMEM;
  if (!attr) { smemAttrNamed((tin90K<false, 2, Params, true>), (size_t)SM, "tin90::tin90K<false,2,P16>"); attr = true; }
  tin90K<false, 2, Params, true><<<(unsigned)std::min((p.tiles + R - 1) / R, sms), NTHR, SM, STREAM>>>(p);
  return true;
}
// where it runs: a Hopper card in a build that holds the kernel, a bf16 pair, planes padded to 16 (the FP8 contraction's)
// (t2 == nullptr skips the gating linear so tout90::runGated computes it; packedW: [640][C] if t2 else [512][C]; bias: Params' bias)
inline bool run(bool pair16, const float* pair, const float* mask, const float* lnScale, const float* lnOffset, const half* Wp, const half* Wgate,
                const half* Wg, uint8_t* a, uint8_t* b, half* t2, int L, int Lp, bool T, const half* packedW = nullptr, const float* bias = nullptr) {
  static const bool hopper = hopperKernels();
  if (!hopper || !pair16 || L < h90TriMin() || Lp % 16) return false;
  const uint64_t plane = (uint64_t)Lp * Lp;
  Params p;
  p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)L, (uint64_t)L }, { (uint64_t)C * 2, (uint64_t)L * C * 2 },
                    T ? std::array<uint32_t, 3>{ 64, 1, 64 } : std::array<uint32_t, 3>{ 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.ma = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, a, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { (uint64_t)Lp, plane }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  p.mb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, b, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { (uint64_t)Lp, plane }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  p.gamma = lnScale; p.beta = lnOffset; p.mask = mask; p.bias = bias; p.L = L; p.Lp = Lp; p.tilesRow = (Lp + 63) / 64; p.tiles = Lp * p.tilesRow; p.T = T;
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
    // Prepacked weights have a different column order. Keep the
    // biased epilogue in the two-group kernel to limit registers.
    const bool tin3 = threeGroups() && !packedW && !bias;
    p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, packedW ? packedW : tin3 ? packed4<true>(Wp, Wgate) : packed4(Wp, Wgate), { (uint64_t)C, 512, 1 }, { (uint64_t)C * 2, (uint64_t)512 * C * 2 },
                      { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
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
      if (zeroed.insert(std::make_tuple((const void*)a, (const void*)b, L, Lp)).second) {
        CK(cudaMemsetAsync(a, 0, plane * C, STREAM)); CK(cudaMemsetAsync(b, 0, plane * C, STREAM));
      }
      p.tiles = L * p.tilesRow;
    }
    // Pack the final 1..16 positions of four rows into one 64-position tile.
    // At 522 this reduces 14 waves of 342 workers to 13. Reuse mt
    // for the input map, whose strides put the short dimension first.
    const bool narrow = (L >= 193 && L <= 207 && Lp == 208) || (L >= 257 && L <= 268 && Lp == 272);
    const bool wide = tin3 && ((L >= 257 && L <= 268 && Lp == 288) || (L >= 513 && L <= 528 && Lp == 544));
    if (skipRows && sms == 114 && (narrow || wide)) {
      EdgeParams e{};
      static_cast<Params&>(e) = p;
      e.tilesRow = L / 64;
      e.body = L * e.tilesRow;
      e.tiles = e.body + (L + 3) / 4;
      const uint64_t fast = C * 2, slow = fast * L;
      e.mt = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {C, (uint64_t)L, (uint64_t)L},
                         {T ? slow : fast, T ? fast : slow}, {64, 16, 4}, CU_TENSOR_MAP_SWIZZLE_128B);
      auto edgeMap = [&](uint8_t* v) {
        return tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, v, {(uint64_t)Lp, (uint64_t)Lp, C},
                           {(uint64_t)Lp, plane}, {wide ? 32u : 16u, 4, 64}, CU_TENSOR_MAP_SWIZZLE_NONE);
      };
      e.aEdge = edgeMap(a); e.bEdge = edgeMap(b);
      if (wide) return launchThree<false, true>(e, sms);
      if (tin3) return launchThree<false>(e, sms);
      static LF_TLS bool attrE = false;
      if (!attrE) { smemAttrNamed((tin90K<false, 3, EdgeParams>), (size_t)SM, "tin90K<edge>"); attrE = true; }
      tin90K<false, 3, EdgeParams><<<sms, NTHR, SM, STREAM>>>(e);
      return true;
    }
    if (tin3) return launchThree<false>(p, sms);
    tin90K<false, 3><<<(unsigned)std::min((p.tiles + R - 1) / R, sms), NTHR, SM, STREAM>>>(p);
  }
  return true;
}
}  // namespace tin90
