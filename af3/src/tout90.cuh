// tout90.cuh - the triangle multiplication's output kernel on Hopper (sm_90a), triangleOutK's contract (fused256.cuh) at 128 channels
// for a bf16 product, an f16 gate and a bf16 pair: pair[(i, j)] += (LN_c(prod[:, i Lp + j]) Wout) * sigmoid(t2[i Lp + j]).
// Persistent blocks of R warpgroups, each streaming 64-position tiles of one pair row through stages of its own: the product tile
// (channel-major, a 3-d box), the gate tile and the pair tile it updates, all by TMA; the product goes into registers by
// ldmatrix.trans as the A fragments, the centre norm is taken there (a row's 128 channels lie in a quad), eight m64n128k16
// products against the resident weight, the gate and the residual formed in the pair tile and stored by TMA.
// (The form is ESMFold2's triOut90K, ef2/src/pair90.cuh, at this model's width and with the gate read rather than recomputed.)
#pragma once
#include "gin90.cuh"

namespace tout90 {
constexpr int C = 128, KS = C / 16, STG = 49152;                    // a stage: the product tile 16 KB, the gate tile 16 KB, the pair tile 16 KB
template <int R, int NST> struct Lay {
  static constexpr int W_O = R * NST * STG, GB_O = W_O + 32768, BAR_O = GB_O + 2 * C * 4, SMEM = BAR_O + (R * NST + 1) * 8 + 1024, NTHR = R * 128;
};
static_assert(Lay<4, 1>::SMEM <= 232448 && Lay<2, 2>::SMEM <= 232448, "tout90 shared memory");

struct Params {
  CUtensorMap mprod;         // the product bf16 [C][Lp][Lp]: dims {Lp, Lp, C}, box {64, 1, 128}, 128B swizzle
  CUtensorMap mt2;           // the gate f16 [Lp Lp][C]: dims {C, Lp Lp, 1}, box {64, 64, 1}, 128B swizzle
  CUtensorMap mp;            // the pair bf16 [L][L][C]: dims {C, L, L}, box {64, 64, 1}, 128B swizzle
  CUtensorMap mw;            // Wout K-major f16 [C (n)][C (k)]: dims {C, C, 1}, box {64, 128, 1}, 128B swizzle
  const float* gamma; const float* beta;
  const float* ob;           // (the output projection's bias, AlphaFold 2's; or null)
  int L, Lp, tilesRow, tiles;
};

template <int R, int NST>
__global__ void __launch_bounds__(R * 128, 1) tout90K(const __grid_constant__ Params p) {
#if LF_GIN90
  using namespace tr90;
  using LY = Lay<R, NST>;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);   // (opus: pointer arithmetic keeps it SHARED - through uintptr_t every plain access was a generic LD/ST)
  uint8_t* sW = smem + LY::W_O;
  float* sG = reinterpret_cast<float*>(smem + LY::GB_O);
  float* sB = sG + tout90::C;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + LY::BAR_O);
  uint64_t* wBar = full + R * NST;
  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  for (int i = tid; i < tout90::C; i += LY::NTHR) { sG[i] = p.gamma[i]; sB[i] = p.beta[i]; }
  if (tid == 0) {
    for (int s = 0; s < R * NST; ++s) barInit(full + s, 1);
    barInit(wBar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wBar, 32768);
    tma3(su(sW), &p.mw, wBar, 0, 0); tma3(su(sW) + 16384, &p.mw, wBar, 64, 0);
  }
  __syncthreads();
  const int stride = (int)gridDim.x * R, first = (int)blockIdx.x * R + wg;
  const int nIter = first < p.tiles ? (p.tiles - first + stride - 1) / stride : 0;
  const bool issuer = wiw == 0 && lane == 0;
  auto load3 = [&](uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                 :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
  };
  auto issue = [&](int k) {
    const int t = first + k * stride, s = wg * NST + (k % NST), i = t / p.tilesRow, j0 = (t % p.tilesRow) * 64;
    const uint32_t st = su(smem) + s * STG;
    barExpect(full + s, STG);
    load3(st, &p.mprod, full + s, j0, i, 0);
#pragma unroll
    for (int sl = 0; sl < 2; ++sl) {
      load3(st + 16384 + sl * 8192, &p.mt2, full + s, 64 * sl, i * p.Lp + j0, 0);
      load3(st + 32768 + sl * 8192, &p.mp, full + s, 64 * sl, j0, i);
    }
  };
  if (issuer) for (int k = 0; k < NST && k < nIter; ++k) issue(k);
  barWait(wBar, 0);
  const uint64_t dw = desc(su(sW));
  const uint32_t wlo = (uint32_t)dw, whi = (uint32_t)(dw >> 32);
  for (int k = 0; k < nIter; ++k) {
    const int t = first + k * stride, s = wg * NST + (k % NST), i = t / p.tilesRow, j0 = (t % p.tilesRow) * 64;
    const uint32_t st = su(smem) + s * STG;
    float acc[64];
    barWait(full + s, (k / NST) & 1);
    // ---- the product tile ([128 channels][64 positions], a channel a 128-byte row) into the A fragments by ldmatrix.trans: matrix
    //      m = lane >> 3 is channels 16 ks + 8 (m >> 1) .., positions 16 wiw + 8 (m & 1) ..; then the centre norm in registers
    uint32_t fa[KS][4];
    {
      const int m = lane >> 3, r8 = lane & 7;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const uint32_t ch = 16 * ks + 8 * (m >> 1) + r8, chunk = 2 * wiw + (m & 1);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(fa[ks][0]), "=r"(fa[ks][1]), "=r"(fa[ks][2]), "=r"(fa[ks][3]) : "r"(st + ch * 128 + ((chunk ^ (ch & 7)) << 4)) : "memory");
      }
      float sa = 0.f, sb = 0.f;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        sa += (bflo(fa[ks][0]) + bfhi(fa[ks][0])) + (bflo(fa[ks][2]) + bfhi(fa[ks][2]));
        sb += (bflo(fa[ks][1]) + bfhi(fa[ks][1])) + (bflo(fa[ks][3]) + bfhi(fa[ks][3]));
      }
      sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
      sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
      const float mA = sa * (1.f / tout90::C), mB = sb * (1.f / tout90::C);
      float va = 0.f, vb = 0.f;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        float d;
        d = bflo(fa[ks][0]) - mA; va = fmaf(d, d, va); d = bfhi(fa[ks][0]) - mA; va = fmaf(d, d, va);
        d = bflo(fa[ks][2]) - mA; va = fmaf(d, d, va); d = bfhi(fa[ks][2]) - mA; va = fmaf(d, d, va);
        d = bflo(fa[ks][1]) - mB; vb = fmaf(d, d, vb); d = bfhi(fa[ks][1]) - mB; vb = fmaf(d, d, vb);
        d = bflo(fa[ks][3]) - mB; vb = fmaf(d, d, vb); d = bfhi(fa[ks][3]) - mB; vb = fmaf(d, d, vb);
      }
      va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
      vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
      const float rA = rsqrtf(va * (1.f / tout90::C) + 1e-5f), rB = rsqrtf(vb * (1.f / tout90::C) + 1e-5f);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const int k0 = 16 * ks + 2 * q;
        const float2 g0 = *reinterpret_cast<const float2*>(sG + k0), c0 = *reinterpret_cast<const float2*>(sB + k0);
        const float2 g1 = *reinterpret_cast<const float2*>(sG + k0 + 8), c1 = *reinterpret_cast<const float2*>(sB + k0 + 8);
        fa[ks][0] = packH(fmaf((bflo(fa[ks][0]) - mA) * rA, g0.x, c0.x), fmaf((bfhi(fa[ks][0]) - mA) * rA, g0.y, c0.y));
        fa[ks][1] = packH(fmaf((bflo(fa[ks][1]) - mB) * rB, g0.x, c0.x), fmaf((bfhi(fa[ks][1]) - mB) * rB, g0.y, c0.y));
        fa[ks][2] = packH(fmaf((bflo(fa[ks][2]) - mA) * rA, g1.x, c1.x), fmaf((bfhi(fa[ks][2]) - mA) * rA, g1.y, c1.y));
        fa[ks][3] = packH(fmaf((bflo(fa[ks][3]) - mB) * rB, g1.x, c1.x), fmaf((bfhi(fa[ks][3]) - mB) * rB, g1.y, c1.y));
      }
    }
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);
    wgFence();
    mmaRS0<0>(acc, fa[0], wlo, whi); mmaRS<32>(acc, fa[1], wlo, whi); mmaRS<64>(acc, fa[2], wlo, whi); mmaRS<96>(acc, fa[3], wlo, whi);
    mmaRS<16384>(acc, fa[4], wlo, whi); mmaRS<16384 + 32>(acc, fa[5], wlo, whi); mmaRS<16384 + 64>(acc, fa[6], wlo, whi); mmaRS<16384 + 96>(acc, fa[7], wlo, whi);
    wgCommit();
    wgWait0();
    fenceF(acc);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);
    // ---- the gate and the residual in the pair tile (this thread rows g and g + 8 of the warp's 16, columns 8 nb + 2 q and one more)
    const uint8_t* sT = smem + s * STG + 16384;
    uint8_t* sP = smem + s * STG + 32768;
    const uint32_t rl = 16 * wiw + g;
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      const uint32_t off = (uint32_t)(nb >> 3) * 8192u + swz(rl, (uint32_t)((nb & 7) * 16)) + 4u * q;
      const float2 ga = __half22float2(*reinterpret_cast<const __half2*>(sT + off)), gb = __half22float2(*reinterpret_cast<const __half2*>(sT + off + 1024));
      uint32_t* r0 = reinterpret_cast<uint32_t*>(sP + off);
      uint32_t* r1 = r0 + 8 * 128 / 4;
      const uint32_t x0 = *r0, x1 = *r1;
      auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
      float2 bo = make_float2(0.f, 0.f);
      if (p.ob) bo = __ldg(reinterpret_cast<const float2*>(p.ob + 8 * nb + 2 * q));
      *r0 = packB(bflo(x0) + (acc[4 * nb] + bo.x) * sg(ga.x), bfhi(x0) + (acc[4 * nb + 1] + bo.y) * sg(ga.y));
      *r1 = packB(bflo(x1) + (acc[4 * nb + 2] + bo.x) * sg(gb.x), bfhi(x1) + (acc[4 * nb + 3] + bo.y) * sg(gb.y));
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + wg);
    if (issuer) {
#pragma unroll
      for (int sl = 0; sl < 2; ++sl)
        asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                     :: "l"(&p.mp), "r"(su(sP) + sl * 8192), "r"(64 * sl), "r"(j0), "r"(i) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      if (k + NST < nIter) {                // (the stage's next tile once this one's store has read it)
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        issue(k + NST);
      }
    }
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
#endif
}

// where it runs: a Hopper card in a build that holds the kernel, a bf16 pair, at least 64 positions a row, no output bias, enough
// tiles to fill the persistent blocks
template <int R = 2, int NST = 2>
inline bool run(bool pair16, const __nv_bfloat16* prod, const float* sc, const float* of, const half* Wout, const half* t2, float* pair, int L, int Lp,
                const float* ob = nullptr) {
  static const bool hopper = hopperKernels();
  if (!hopper || !pair16 || L < h90TriMin() || Lp % 8) return false;
  using LY = Lay<R, NST>;
  const uint64_t plane = (uint64_t)Lp * Lp;
  Params p;
  p.mprod = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 }, { 64, 1, 128 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mt2 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, t2, { (uint64_t)C, plane, 1 }, { (uint64_t)C * 2, plane * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)L, (uint64_t)L }, { (uint64_t)C * 2, (uint64_t)L * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(Wout, C, C), { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 },
                    { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.gamma = sc; p.beta = of; p.ob = ob; p.L = L; p.Lp = Lp; p.tilesRow = (L + 63) / 64; p.tiles = L * p.tilesRow;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  static LF_TLS bool attr = false;
  if (!attr) { smemAttrNamed((tout90K<R, NST>), (size_t)LY::SMEM, "tout90::tout90K"); attr = true; }
  tout90K<R, NST><<<(unsigned)std::min((p.tiles + R - 1) / R, sms), LY::NTHR, LY::SMEM, STREAM>>>(p);
  return true;
}

// ---- gated output kernel: computes sigmoid(LN_in(pair) Wg + gb) from the pair tile already loaded for the residual,
// eliminating tin90's t2 write & read (134 MB/call at 512 tokens, 536 MB/call at 1,024). Each of R warpgroups streams
// 64-position tiles through NST private 32 KB stages (prod 16 KB + pair 16 KB); Wout (32 KB) and Wg (32 KB) stay resident.
constexpr int STGG = 32768;
template <int R, int NST> struct LayG {
  static constexpr int WO_O = R * NST * STGG, WG_O = WO_O + 32768, F_O = WG_O + 32768;
  static constexpr int BAR_O = F_O + 4 * C * 4, SMEM = BAR_O + (R * NST + 1) * 8, NTHR = R * 128;
};
static_assert(LayG<2, 2>::SMEM <= 232448, "toutg90 shared memory");

struct ParamsG {
  CUtensorMap mprod, mp, mwo, mwg;
  const float *gc, *bc, *gi, *bi, *ob, *gb;
  int L, Lp, tilesRow, tiles;
};

template <int R, int NST>
__global__ void __launch_bounds__(R * 128, 1) toutg90K(const __grid_constant__ ParamsG p) {
#if LF_GIN90
  using namespace tr90;
  using LY = LayG<R, NST>;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sWo = smem + LY::WO_O;
  uint8_t* sWg = smem + LY::WG_O;
  float* sGc = reinterpret_cast<float*>(smem + LY::F_O);
  float* sBc = sGc + tout90::C; float* sGi = sBc + tout90::C; float* sBi = sGi + tout90::C;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + LY::BAR_O);
  uint64_t* wBar = full + R * NST;
  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  for (int i = tid; i < tout90::C; i += LY::NTHR) { sGc[i] = p.gc[i]; sBc[i] = p.bc[i]; sGi[i] = p.gi[i]; sBi[i] = p.bi[i]; }
  if (tid == 0) {
    for (int s = 0; s < R * NST; ++s) barInit(full + s, 1);
    barInit(wBar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wBar, 65536);
    tma3(su(sWo), &p.mwo, wBar, 0, 0); tma3(su(sWo) + 16384, &p.mwo, wBar, 64, 0);
    tma3(su(sWg), &p.mwg, wBar, 0, 0); tma3(su(sWg) + 16384, &p.mwg, wBar, 64, 0);
  }
  __syncthreads();
  const int stride = (int)gridDim.x * R, first = (int)blockIdx.x + wg * (int)gridDim.x;
  const int nIter = first < p.tiles ? (p.tiles - first + stride - 1) / stride : 0;
  const bool issuer = wiw == 0 && lane == 0;
  auto load3 = [&](uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                 :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
  };
  auto issue = [&](int k) {
    const int t = first + k * stride, s = wg * NST + (k % NST), i = t / p.tilesRow, j0 = (t % p.tilesRow) * 64;
    const uint32_t st = su(smem) + s * STGG;
    barExpect(full + s, STGG);
    load3(st, &p.mprod, full + s, j0, i, 0);
#pragma unroll
    for (int sl = 0; sl < 2; ++sl) load3(st + 16384 + sl * 8192, &p.mp, full + s, 64 * sl, j0, i);
  };
  if (issuer) for (int k = 0; k < NST && k < nIter; ++k) issue(k);
  barWait(wBar, 0);
  const uint64_t dwo = desc(su(sWo)), dwg = desc(su(sWg));
  const uint32_t wolo = (uint32_t)dwo, wohi = (uint32_t)(dwo >> 32);
  const uint32_t wglo = (uint32_t)dwg, wghi = (uint32_t)(dwg >> 32);
  const uint32_t rl = 16 * wiw + g;
  auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
  for (int k = 0; k < nIter; ++k) {
    const int t = first + k * stride, s = wg * NST + (k % NST), i = t / p.tilesRow, j0 = (t % p.tilesRow) * 64;
    const uint32_t st = su(smem) + s * STGG;
    uint8_t* sP = smem + s * STGG + 16384;
    barWait(full + s, (k / NST) & 1);
    // 1) LN_in(pair) from sP into af[8][4], then issue Wg WGMMA
    uint32_t af[KS][4];
    {
      const int m = lane >> 3, r8 = lane & 7;
      const uint32_t row = 16 * wiw + 8 * (m & 1) + r8;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const uint32_t chunk = 2 * (ks & 3) + (m >> 1);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(af[ks][0]), "=r"(af[ks][1]), "=r"(af[ks][2]), "=r"(af[ks][3])
                     : "r"(st + 16384 + (ks >> 2) * 8192 + row * 128 + ((chunk ^ (row & 7)) << 4)) : "memory");
      }
      float sa = 0.f, sb = 0.f;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        sa += (bflo(af[ks][0]) + bfhi(af[ks][0])) + (bflo(af[ks][2]) + bfhi(af[ks][2]));
        sb += (bflo(af[ks][1]) + bfhi(af[ks][1])) + (bflo(af[ks][3]) + bfhi(af[ks][3]));
      }
      sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
      sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
      const float mA = sa * (1.f / tout90::C), mB = sb * (1.f / tout90::C);
      float va = 0.f, vb = 0.f;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        float d;
        d = bflo(af[ks][0]) - mA; va = fmaf(d, d, va); d = bfhi(af[ks][0]) - mA; va = fmaf(d, d, va);
        d = bflo(af[ks][2]) - mA; va = fmaf(d, d, va); d = bfhi(af[ks][2]) - mA; va = fmaf(d, d, va);
        d = bflo(af[ks][1]) - mB; vb = fmaf(d, d, vb); d = bfhi(af[ks][1]) - mB; vb = fmaf(d, d, vb);
        d = bflo(af[ks][3]) - mB; vb = fmaf(d, d, vb); d = bfhi(af[ks][3]) - mB; vb = fmaf(d, d, vb);
      }
      va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
      vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
      const float rA = rsqrtf(va * (1.f / tout90::C) + 1e-5f), rB = rsqrtf(vb * (1.f / tout90::C) + 1e-5f);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const int k0 = 16 * ks + 2 * q;
        const float2 g0 = *reinterpret_cast<const float2*>(sGi + k0), c0 = *reinterpret_cast<const float2*>(sBi + k0);
        const float2 g1 = *reinterpret_cast<const float2*>(sGi + k0 + 8), c1 = *reinterpret_cast<const float2*>(sBi + k0 + 8);
        af[ks][0] = packH(fmaf((bflo(af[ks][0]) - mA) * rA, g0.x, c0.x), fmaf((bfhi(af[ks][0]) - mA) * rA, g0.y, c0.y));
        af[ks][1] = packH(fmaf((bflo(af[ks][1]) - mB) * rB, g0.x, c0.x), fmaf((bfhi(af[ks][1]) - mB) * rB, g0.y, c0.y));
        af[ks][2] = packH(fmaf((bflo(af[ks][2]) - mA) * rA, g1.x, c1.x), fmaf((bfhi(af[ks][2]) - mA) * rA, g1.y, c1.y));
        af[ks][3] = packH(fmaf((bflo(af[ks][3]) - mB) * rB, g1.x, c1.x), fmaf((bfhi(af[ks][3]) - mB) * rB, g1.y, c1.y));
      }
    }
    float acc[64];
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(af[ks]);
    wgFence();
    mmaRS0<0>(acc, af[0], wglo, wghi); mmaRS<32>(acc, af[1], wglo, wghi); mmaRS<64>(acc, af[2], wglo, wghi); mmaRS<96>(acc, af[3], wglo, wghi);
    mmaRS<16384>(acc, af[4], wglo, wghi); mmaRS<16384 + 32>(acc, af[5], wglo, wghi); mmaRS<16384 + 64>(acc, af[6], wglo, wghi); mmaRS<16384 + 96>(acc, af[7], wglo, wghi);
    wgCommit();
    // 2) while Wg WGMMA runs, load sProd and run LN_c(prod) into fa[8][4]
    uint32_t fa[KS][4];
    {
      const int m = lane >> 3, r8 = lane & 7;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const uint32_t ch = 16 * ks + 8 * (m >> 1) + r8, chunk = 2 * wiw + (m & 1);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(fa[ks][0]), "=r"(fa[ks][1]), "=r"(fa[ks][2]), "=r"(fa[ks][3])
                     : "r"(st + ch * 128 + ((chunk ^ (ch & 7)) << 4)) : "memory");
      }
      float sa = 0.f, sb = 0.f;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        sa += (bflo(fa[ks][0]) + bfhi(fa[ks][0])) + (bflo(fa[ks][2]) + bfhi(fa[ks][2]));
        sb += (bflo(fa[ks][1]) + bfhi(fa[ks][1])) + (bflo(fa[ks][3]) + bfhi(fa[ks][3]));
      }
      sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
      sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
      const float mA = sa * (1.f / tout90::C), mB = sb * (1.f / tout90::C);
      float va = 0.f, vb = 0.f;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        float d;
        d = bflo(fa[ks][0]) - mA; va = fmaf(d, d, va); d = bfhi(fa[ks][0]) - mA; va = fmaf(d, d, va);
        d = bflo(fa[ks][2]) - mA; va = fmaf(d, d, va); d = bfhi(fa[ks][2]) - mA; va = fmaf(d, d, va);
        d = bflo(fa[ks][1]) - mB; vb = fmaf(d, d, vb); d = bfhi(fa[ks][1]) - mB; vb = fmaf(d, d, vb);
        d = bflo(fa[ks][3]) - mB; vb = fmaf(d, d, vb); d = bfhi(fa[ks][3]) - mB; vb = fmaf(d, d, vb);
      }
      va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
      vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
      const float rA = rsqrtf(va * (1.f / tout90::C) + 1e-5f), rB = rsqrtf(vb * (1.f / tout90::C) + 1e-5f);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const int k0 = 16 * ks + 2 * q;
        const float2 g0 = *reinterpret_cast<const float2*>(sGc + k0), c0 = *reinterpret_cast<const float2*>(sBc + k0);
        const float2 g1 = *reinterpret_cast<const float2*>(sGc + k0 + 8), c1 = *reinterpret_cast<const float2*>(sBc + k0 + 8);
        fa[ks][0] = packH(fmaf((bflo(fa[ks][0]) - mA) * rA, g0.x, c0.x), fmaf((bfhi(fa[ks][0]) - mA) * rA, g0.y, c0.y));
        fa[ks][1] = packH(fmaf((bflo(fa[ks][1]) - mB) * rB, g0.x, c0.x), fmaf((bfhi(fa[ks][1]) - mB) * rB, g0.y, c0.y));
        fa[ks][2] = packH(fmaf((bflo(fa[ks][2]) - mA) * rA, g1.x, c1.x), fmaf((bfhi(fa[ks][2]) - mA) * rA, g1.y, c1.y));
        fa[ks][3] = packH(fmaf((bflo(fa[ks][3]) - mB) * rB, g1.x, c1.x), fmaf((bfhi(fa[ks][3]) - mB) * rB, g1.y, c1.y));
      }
    }
    wgWait0();
    fenceF(acc);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(af[ks]);
    uint32_t g16[32];
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      float2 bg = make_float2(0.f, 0.f);
      if (p.gb) bg = __ldg(reinterpret_cast<const float2*>(p.gb + 8 * nb + 2 * q));
      g16[2 * nb] = packH(acc[4 * nb] + bg.x, acc[4 * nb + 1] + bg.y);
      g16[2 * nb + 1] = packH(acc[4 * nb + 2] + bg.x, acc[4 * nb + 3] + bg.y);
    }
    // 3) Wout WGMMA
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);
    wgFence();
    mmaRS0<0>(acc, fa[0], wolo, wohi); mmaRS<32>(acc, fa[1], wolo, wohi); mmaRS<64>(acc, fa[2], wolo, wohi); mmaRS<96>(acc, fa[3], wolo, wohi);
    mmaRS<16384>(acc, fa[4], wolo, wohi); mmaRS<16384 + 32>(acc, fa[5], wolo, wohi); mmaRS<16384 + 64>(acc, fa[6], wolo, wohi); mmaRS<16384 + 96>(acc, fa[7], wolo, wohi);
    wgCommit();
    wgWait0();
    fenceF(acc);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);
    // 4) residual in sP, then TMA store
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      const uint32_t off = (uint32_t)(nb >> 3) * 8192u + swz(rl, (uint32_t)((nb & 7) * 16)) + 4u * q;
      uint32_t* r0 = reinterpret_cast<uint32_t*>(sP + off);
      uint32_t* r1 = r0 + 8 * 128 / 4;
      const uint32_t x0 = *r0, x1 = *r1;
      const float2 ga = __half22float2(*reinterpret_cast<const __half2*>(&g16[2 * nb]));
      const float2 gb = __half22float2(*reinterpret_cast<const __half2*>(&g16[2 * nb + 1]));
      float2 bo = make_float2(0.f, 0.f);
      if (p.ob) bo = __ldg(reinterpret_cast<const float2*>(p.ob + 8 * nb + 2 * q));
      *r0 = packB(bflo(x0) + (acc[4 * nb] + bo.x) * sg(ga.x), bfhi(x0) + (acc[4 * nb + 1] + bo.y) * sg(ga.y));
      *r1 = packB(bflo(x1) + (acc[4 * nb + 2] + bo.x) * sg(gb.x), bfhi(x1) + (acc[4 * nb + 3] + bo.y) * sg(gb.y));
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + wg);
    if (issuer) {
#pragma unroll
      for (int sl = 0; sl < 2; ++sl)
        asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                     :: "l"(&p.mp), "r"(su(sP) + sl * 8192), "r"(64 * sl), "r"(j0), "r"(i) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      if (k + NST < nIter) {
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        issue(k + NST);
      }
    }
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
#endif
}

// ---- fused toutg90K(in) + gin90K(row) (128-ch pairformer, 8-bit K8+Q8 & 16-bit --no-fp8):
// computes pair_new = pair + (LN_c(prod) Wo) * sigmoid(LN_in(pair) Wg), stores pair_new via TMA,
// then normalizes the rounded pair fragments with statistics from the same shared tile,
// runs Wq, Wk, Wv (m64n128k16 RS) and 4-head Wb (m64n8k16 RS, 2 KB resident), stages Q/K/V in the dead
// sProd buffer (16 KB/WG), and hides next-tile sP/sProd TMA loads behind Wk/Wv/Wb and LN_in+Wg.
// Packs 4x16 right-edge tiles when 1 <= L % 64 <= 16 (261, 522, 783, ...).
using gin90::FuseGin;

struct LayTG {
  static constexpr int R = 2, STG = 32768;          // per WG: 16 KB sProd/sY + 16 KB sP
  static constexpr int WO_O = R * STG;              // 65,536
  static constexpr int WG_O = WO_O + 32768;         // 98,304
  static constexpr int WQKV_O = WG_O + 32768;       // 131,072 (96 KB = 2 k-chunks x 3 x 16 KB)
  static constexpr int WB_O = WQKV_O + 98304;       // 229,376 (2 KB = 2 k-chunks x 1 KB, m64n8k16)
  static constexpr int BAR_O = WB_O + 2048;         // 231,424
  static constexpr int SMEM = BAR_O + 64;           // 231,488 <= 232,448
  static constexpr int NTHR = R * 128;
};
static_assert(LayTG::SMEM <= 232448, "toutGin90 shared memory");

struct ParamsTG {
  bool vt;
  CUtensorMap mvt;
  CUtensorMap mprod, mprodE, mp, mpE, mwo, mwg, mwqkv, mwb, mo, moE, mo8, mo8E;
  const float *gc, *bc, *gi, *bi, *g_gin, *b_gin;
  half* bias;
  int L, Lp, bodyCols, bodyTiles, edgeTiles, tiles, heads, stride;
  float q8s, vs;
};

#if LF_GIN90
template <int BLK, int WS>
__device__ __forceinline__ void chainRS(float (&acc)[64], const uint32_t (&ax)[KS][4], uint32_t lo, uint32_t hi) {
  using tr90::mmaRS;
  using tr90::mmaRS0;
  mmaRS0<BLK * 16384>(acc, ax[0], lo, hi);
  mmaRS<BLK * 16384 + 32>(acc, ax[1], lo, hi);
  mmaRS<BLK * 16384 + 64>(acc, ax[2], lo, hi);
  mmaRS<BLK * 16384 + 96>(acc, ax[3], lo, hi);
  mmaRS<WS + BLK * 16384>(acc, ax[4], lo, hi);
  mmaRS<WS + BLK * 16384 + 32>(acc, ax[5], lo, hi);
  mmaRS<WS + BLK * 16384 + 64>(acc, ax[6], lo, hi);
  mmaRS<WS + BLK * 16384 + 96>(acc, ax[7], lo, hi);
}
#endif

template <bool K8, bool Q8, bool PREFETCH, bool EdgeFirst = false, bool FOLD = false, bool PACKED = false, bool FULL = PACKED, bool MIXED = false>
__global__ void __launch_bounds__(256, 1) toutGin90K(const __grid_constant__ ParamsTG p) {
#if LF_GIN90
  using namespace tr90;
  constexpr int R = 2, WS = 3 * 16384;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sWo = smem + LayTG::WO_O;
  uint8_t* sWg = smem + LayTG::WG_O;
  uint8_t* sWqkv = smem + LayTG::WQKV_O;
  uint8_t* sWb = smem + LayTG::WB_O;
  uint64_t* fullP = reinterpret_cast<uint64_t*>(smem + LayTG::BAR_O);
  uint64_t* fullProd = fullP + R;
  uint64_t* wBarG = fullProd + R;
  uint64_t* wBarO = wBarG + 1;
  uint64_t* wBarQ = wBarO + 1;
  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  if (tid == 0) {
    for (int s = 0; s < R; ++s) { barInit(fullP + s, 1); barInit(fullProd + s, 1); }
    barInit(wBarG, 1); barInit(wBarO, 1); barInit(wBarQ, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wBarG, 32768);
    tma3(su(sWg), &p.mwg, wBarG, 0, 0); tma3(su(sWg) + 16384, &p.mwg, wBarG, 64, 0);
    barExpect(wBarO, 32768);
    tma3(su(sWo), &p.mwo, wBarO, 0, 0); tma3(su(sWo) + 16384, &p.mwo, wBarO, 64, 0);
    barExpect(wBarQ, 98304 + 2048);
#pragma unroll
    for (int kc = 0; kc < 2; ++kc) {
#pragma unroll
      for (int b = 0; b < 3; ++b) tma3(su(sWqkv) + kc * WS + b * 16384, &p.mwqkv, wBarQ, 64 * kc, 128 * b);
      tma3(su(sWb) + kc * 1024, &p.mwb, wBarQ, 64 * kc, 0);
    }
  }
  __syncthreads();
  const int stride = (int)gridDim.x * R, first = (int)blockIdx.x + wg * (int)gridDim.x;
  const int nIter = first < p.tiles ? (p.tiles - first + stride - 1) / stride : 0;
  // Issue packed edges first on five-column grids. Use the same
  // ordering for both TMA streams and the look-ahead weight load.
  auto tile = [&](int k) {
    const int t = first + k * stride;
    return EdgeFirst ? p.tiles - 1 - t : t;
  };
  const bool issuer = wiw == 0 && lane == 0;
  const uint32_t st = su(smem) + wg * LayTG::STG;
  uint8_t* sY = smem + wg * LayTG::STG;
  uint8_t* sP = sY + 16384;
  auto load3 = [&](uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                 :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
  };
  auto issueP = [&](int k) {
    const int t = tile(k);
    barExpect(fullP + wg, 16384);
    if (!FULL && t >= p.bodyTiles) {
      const int i0 = (t - p.bodyTiles) * 4, j0 = p.bodyCols * 64;
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        load3(st + 16384 + w * 2048, &p.mpE, fullP + wg, 0, j0, i0 + w);
        load3(st + 16384 + 8192 + w * 2048, &p.mpE, fullP + wg, 64, j0, i0 + w);
      }
      return;
    }
    const int i = t / p.bodyCols, j0 = (t % p.bodyCols) * 64;
    load3(st + 16384, &p.mp, fullP + wg, 0, j0, i);
    load3(st + 16384 + 8192, &p.mp, fullP + wg, 64, j0, i);
  };
  auto issueProd = [&](int k) {
    const int t = tile(k);
    barExpect(fullProd + wg, 16384);
    if (!FULL && t >= p.bodyTiles) {
      const int i0 = (t - p.bodyTiles) * 4, j0 = p.bodyCols * 64;
#pragma unroll
      for (int w = 0; w < 4; ++w) load3(st + w * 4096, &p.mprodE, fullProd + wg, j0, i0 + w, 0);
      return;
    }
    const int i = t / p.bodyCols, j0 = (t % p.bodyCols) * 64;
    load3(st, &p.mprod, fullProd + wg, j0, i, 0);
  };
  if (issuer && nIter > 0) { issueP(0); issueProd(0); }
  const uint64_t dwo = desc(su(sWo)), dwg = desc(su(sWg)), dwq = desc(su(sWqkv)), dwb = desc(su(sWb));
  const uint32_t wolo = (uint32_t)dwo, wohi = (uint32_t)(dwo >> 32);
  const uint32_t wglo = (uint32_t)dwg, wghi = (uint32_t)(dwg >> 32);
  const uint32_t wqlo = (uint32_t)dwq, wqhi = (uint32_t)(dwq >> 32);
  const uint32_t wblo = (uint32_t)dwb, wbhi = (uint32_t)(dwb >> 32);
  const uint32_t rl = 16 * wiw + g;
  auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };

  uint32_t fa[KS][4];
  auto loadFa = [&](bool edge) {
    const int m = lane >> 3, r8 = lane & 7;
    if (edge) {
      const uint32_t baseE = st + wiw * 4096u + ((uint32_t)(m & 1) << 4);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const uint32_t ch = 16 * ks + 8 * (m >> 1) + r8;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(fa[ks][0]), "=r"(fa[ks][1]), "=r"(fa[ks][2]), "=r"(fa[ks][3])
                     : "r"(baseE + ch * 32u) : "memory");
      }
    } else {
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const uint32_t ch = 16 * ks + 8 * (m >> 1) + r8, chunk = 2 * wiw + (m & 1);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(fa[ks][0]), "=r"(fa[ks][1]), "=r"(fa[ks][2]), "=r"(fa[ks][3])
                     : "r"(st + ch * 128 + ((chunk ^ (ch & 7)) << 4)) : "memory");
      }
    }
  };
  for (int k = 0; k < nIter; ++k) {
    const int t = tile(k);
    const bool isEdge = (!FULL && t >= p.bodyTiles);
    const int i = isEdge ? ((t - p.bodyTiles) * 4) : (t / p.bodyCols);
    const int j0 = isEdge ? (p.bodyCols * 64) : ((t % p.bodyCols) * 64);
    // 1) Wait sP, run LN_in(sP) -> af, issue Wg WGMMA
    barWait(fullP + wg, k & 1);
    uint32_t af[KS][4];
    {
      const int m = lane >> 3, r8 = lane & 7;
      const uint32_t row = 16 * wiw + 8 * (m & 1) + r8;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const uint32_t chunk = 2 * (ks & 3) + (m >> 1);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(af[ks][0]), "=r"(af[ks][1]), "=r"(af[ks][2]), "=r"(af[ks][3])
                     : "r"(st + 16384 + (ks >> 2) * 8192 + row * 128 + ((chunk ^ (row & 7)) << 4)) : "memory");
      }
      float sa = 0.f, sb = 0.f;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        sa += (bflo(af[ks][0]) + bfhi(af[ks][0])) + (bflo(af[ks][2]) + bfhi(af[ks][2]));
        sb += (bflo(af[ks][1]) + bfhi(af[ks][1])) + (bflo(af[ks][3]) + bfhi(af[ks][3]));
      }
      sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
      sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
      const float mA = sa * (1.f / tout90::C), mB = sb * (1.f / tout90::C);
      float va = 0.f, vb = 0.f;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        float d;
        d = bflo(af[ks][0]) - mA; va = fmaf(d, d, va); d = bfhi(af[ks][0]) - mA; va = fmaf(d, d, va);
        d = bflo(af[ks][2]) - mA; va = fmaf(d, d, va); d = bfhi(af[ks][2]) - mA; va = fmaf(d, d, va);
        d = bflo(af[ks][1]) - mB; vb = fmaf(d, d, vb); d = bfhi(af[ks][1]) - mB; vb = fmaf(d, d, vb);
        d = bflo(af[ks][3]) - mB; vb = fmaf(d, d, vb); d = bfhi(af[ks][3]) - mB; vb = fmaf(d, d, vb);
      }
      va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
      vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
      const float rA = rsqrtf(va * (1.f / tout90::C) + 1e-5f), rB = rsqrtf(vb * (1.f / tout90::C) + 1e-5f);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        if constexpr (FOLD) {
          af[ks][0] = packH(fmaf(bflo(af[ks][0]), rA, fmaf(-mA, rA, 0.25f)), fmaf(bfhi(af[ks][0]), rA, fmaf(-mA, rA, 0.25f)));
          af[ks][1] = packH(fmaf(bflo(af[ks][1]), rB, fmaf(-mB, rB, 0.25f)), fmaf(bfhi(af[ks][1]), rB, fmaf(-mB, rB, 0.25f)));
          af[ks][2] = packH(fmaf(bflo(af[ks][2]), rA, fmaf(-mA, rA, 0.25f)), fmaf(bfhi(af[ks][2]), rA, fmaf(-mA, rA, 0.25f)));
          af[ks][3] = packH(fmaf(bflo(af[ks][3]), rB, fmaf(-mB, rB, 0.25f)), fmaf(bfhi(af[ks][3]), rB, fmaf(-mB, rB, 0.25f)));
        } else {
          const int k0 = 16 * ks + 2 * q;
          const float2 g0 = __ldg(reinterpret_cast<const float2*>(p.gi + k0)), c0 = __ldg(reinterpret_cast<const float2*>(p.bi + k0));
          const float2 g1 = __ldg(reinterpret_cast<const float2*>(p.gi + k0 + 8)), c1 = __ldg(reinterpret_cast<const float2*>(p.bi + k0 + 8));
          af[ks][0] = packH(fmaf((bflo(af[ks][0]) - mA) * rA, g0.x, c0.x), fmaf((bfhi(af[ks][0]) - mA) * rA, g0.y, c0.y));
          af[ks][1] = packH(fmaf((bflo(af[ks][1]) - mB) * rB, g0.x, c0.x), fmaf((bfhi(af[ks][1]) - mB) * rB, g0.y, c0.y));
          af[ks][2] = packH(fmaf((bflo(af[ks][2]) - mA) * rA, g1.x, c1.x), fmaf((bfhi(af[ks][2]) - mA) * rA, g1.y, c1.y));
          af[ks][3] = packH(fmaf((bflo(af[ks][3]) - mB) * rB, g1.x, c1.x), fmaf((bfhi(af[ks][3]) - mB) * rB, g1.y, c1.y));
        }
      }
    }
    float accA[64];
    if (k == 0) barWait(wBarG, 0);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(af[ks]);
    wgFence();
    mmaRS0<0>(accA, af[0], wglo, wghi); mmaRS<32>(accA, af[1], wglo, wghi); mmaRS<64>(accA, af[2], wglo, wghi); mmaRS<96>(accA, af[3], wglo, wghi);
    mmaRS<16384>(accA, af[4], wglo, wghi); mmaRS<16384 + 32>(accA, af[5], wglo, wghi); mmaRS<16384 + 64>(accA, af[6], wglo, wghi); mmaRS<16384 + 96>(accA, af[7], wglo, wghi);
    wgCommit();
    // 2) Wait sProd (overlapped with LN_in + Wg!), load sProd -> LN_c(prod) -> fa
    if (!PREFETCH || k == 0) {
      barWait(fullProd + wg, k & 1);
      loadFa(isEdge);
    }
    // Opus 0f232ccd. The first tile needs a fence after all warps
    // read it. Later tiles have already crossed the store barriers.
    // Even on the last tile, Q reuses the buffer read by the
    // previous V store. Wait before the pair-store warpgroup barrier,
    // which orders every warp's Q writes after that read.
    if (PREFETCH) {
      if (k == 0 && nIter > 1) {
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        barSync(1 + wg);
      }
      if (issuer) {
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        if (k + 1 < nIter) issueProd(k + 1);
      }
    }
    {
      float sa = 0.f, sb = 0.f;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        sa += (bflo(fa[ks][0]) + bfhi(fa[ks][0])) + (bflo(fa[ks][2]) + bfhi(fa[ks][2]));
        sb += (bflo(fa[ks][1]) + bfhi(fa[ks][1])) + (bflo(fa[ks][3]) + bfhi(fa[ks][3]));
      }
      sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
      sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
      const float mA = sa * (1.f / tout90::C), mB = sb * (1.f / tout90::C);
      float va = 0.f, vb = 0.f;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        float d;
        d = bflo(fa[ks][0]) - mA; va = fmaf(d, d, va); d = bfhi(fa[ks][0]) - mA; va = fmaf(d, d, va);
        d = bflo(fa[ks][2]) - mA; va = fmaf(d, d, va); d = bfhi(fa[ks][2]) - mA; va = fmaf(d, d, va);
        d = bflo(fa[ks][1]) - mB; vb = fmaf(d, d, vb); d = bfhi(fa[ks][1]) - mB; vb = fmaf(d, d, vb);
        d = bflo(fa[ks][3]) - mB; vb = fmaf(d, d, vb); d = bfhi(fa[ks][3]) - mB; vb = fmaf(d, d, vb);
      }
      va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
      vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
      const float rA = rsqrtf(va * (1.f / tout90::C) + 1e-5f), rB = rsqrtf(vb * (1.f / tout90::C) + 1e-5f);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        if constexpr (FOLD) {
          fa[ks][0] = packH(fmaf(bflo(fa[ks][0]), rA, fmaf(-mA, rA, 0.25f)), fmaf(bfhi(fa[ks][0]), rA, fmaf(-mA, rA, 0.25f)));
          fa[ks][1] = packH(fmaf(bflo(fa[ks][1]), rB, fmaf(-mB, rB, 0.25f)), fmaf(bfhi(fa[ks][1]), rB, fmaf(-mB, rB, 0.25f)));
          fa[ks][2] = packH(fmaf(bflo(fa[ks][2]), rA, fmaf(-mA, rA, 0.25f)), fmaf(bfhi(fa[ks][2]), rA, fmaf(-mA, rA, 0.25f)));
          fa[ks][3] = packH(fmaf(bflo(fa[ks][3]), rB, fmaf(-mB, rB, 0.25f)), fmaf(bfhi(fa[ks][3]), rB, fmaf(-mB, rB, 0.25f)));
        } else {
          const int k0 = 16 * ks + 2 * q;
          const float2 g0 = __ldg(reinterpret_cast<const float2*>(p.gc + k0)), c0 = __ldg(reinterpret_cast<const float2*>(p.bc + k0));
          const float2 g1 = __ldg(reinterpret_cast<const float2*>(p.gc + k0 + 8)), c1 = __ldg(reinterpret_cast<const float2*>(p.bc + k0 + 8));
          fa[ks][0] = packH(fmaf((bflo(fa[ks][0]) - mA) * rA, g0.x, c0.x), fmaf((bfhi(fa[ks][0]) - mA) * rA, g0.y, c0.y));
          fa[ks][1] = packH(fmaf((bflo(fa[ks][1]) - mB) * rB, g0.x, c0.x), fmaf((bfhi(fa[ks][1]) - mB) * rB, g0.y, c0.y));
          fa[ks][2] = packH(fmaf((bflo(fa[ks][2]) - mA) * rA, g1.x, c1.x), fmaf((bfhi(fa[ks][2]) - mA) * rA, g1.y, c1.y));
          fa[ks][3] = packH(fmaf((bflo(fa[ks][3]) - mB) * rB, g1.x, c1.x), fmaf((bfhi(fa[ks][3]) - mB) * rB, g1.y, c1.y));
        }
      }
    }
    // 3) Finish Wg -> g16; run Wo WGMMA
    wgWait0();
    fenceF(accA);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(af[ks]);
    uint32_t g16[32];
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      g16[2 * nb] = packH(accA[4 * nb], accA[4 * nb + 1]);
      g16[2 * nb + 1] = packH(accA[4 * nb + 2], accA[4 * nb + 3]);
    }
    if (k == 0) barWait(wBarO, 0);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);
    wgFence();
    mmaRS0<0>(accA, fa[0], wolo, wohi); mmaRS<32>(accA, fa[1], wolo, wohi); mmaRS<64>(accA, fa[2], wolo, wohi); mmaRS<96>(accA, fa[3], wolo, wohi);
    mmaRS<16384>(accA, fa[4], wolo, wohi); mmaRS<16384 + 32>(accA, fa[5], wolo, wohi); mmaRS<16384 + 64>(accA, fa[6], wolo, wohi); mmaRS<16384 + 96>(accA, fa[7], wolo, wohi);
    wgCommit();
    wgWait0();
    fenceF(accA);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);
    // 4) Residual into sP AND keep rounded bf16 pair_new directly in ax[KS][4] for LN_gin
    uint32_t ax[KS][4];
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int nb0 = 2 * ks, nb1 = nb0 + 1;
      const uint32_t off0 = (uint32_t)(nb0 >> 3) * 8192u + swz(rl, (uint32_t)((nb0 & 7) * 16)) + 4u * q;
      const uint32_t off1 = (uint32_t)(nb1 >> 3) * 8192u + swz(rl, (uint32_t)((nb1 & 7) * 16)) + 4u * q;
      uint32_t* p0a = reinterpret_cast<uint32_t*>(sP + off0); uint32_t* p0b = p0a + 256;
      uint32_t* p1a = reinterpret_cast<uint32_t*>(sP + off1); uint32_t* p1b = p1a + 256;
      const uint32_t x0a = *p0a, x0b = *p0b, x1a = *p1a, x1b = *p1b;
      const float2 g0a = __half22float2(*reinterpret_cast<const __half2*>(&g16[2 * nb0]));
      const float2 g0b = __half22float2(*reinterpret_cast<const __half2*>(&g16[2 * nb0 + 1]));
      const float2 g1a = __half22float2(*reinterpret_cast<const __half2*>(&g16[2 * nb1]));
      const float2 g1b = __half22float2(*reinterpret_cast<const __half2*>(&g16[2 * nb1 + 1]));
      const uint32_t n0 = packB(bflo(x0a) + accA[4 * nb0] * sg(g0a.x), bfhi(x0a) + accA[4 * nb0 + 1] * sg(g0a.y));
      const uint32_t n1 = packB(bflo(x0b) + accA[4 * nb0 + 2] * sg(g0b.x), bfhi(x0b) + accA[4 * nb0 + 3] * sg(g0b.y));
      const uint32_t n2 = packB(bflo(x1a) + accA[4 * nb1] * sg(g1a.x), bfhi(x1a) + accA[4 * nb1 + 1] * sg(g1a.y));
      const uint32_t n3 = packB(bflo(x1b) + accA[4 * nb1 + 2] * sg(g1b.x), bfhi(x1b) + accA[4 * nb1 + 3] * sg(g1b.y));
      *p0a = n0; *p0b = n1; *p1a = n2; *p1b = n3;
      ax[ks][0] = n0; ax[ks][1] = n1; ax[ks][2] = n2; ax[ks][3] = n3;
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + wg);
    if (issuer) {
      if (isEdge) {
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                       :: "l"(&p.mpE), "r"(su(sP) + w * 2048u), "r"(0), "r"(j0), "r"(i + w) : "memory");
          asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                       :: "l"(&p.mpE), "r"(su(sP) + 8192u + w * 2048u), "r"(64), "r"(j0), "r"(i + w) : "memory");
        }
      } else {
        asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                     :: "l"(&p.mp), "r"(su(sP)), "r"(0), "r"(j0), "r"(i) : "memory");
        asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                     :: "l"(&p.mp), "r"(su(sP) + 8192u), "r"(64), "r"(j0), "r"(i) : "memory");
      }
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
    float mA, mB, rA, rB;
    // Use the rounded residual already held in four-lane MMA fragments.
    // The reduction tree differs from the original half-warp LayerNorm.
    if constexpr (FOLD) {
      float sa = 0.f, sb = 0.f;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        sa += (bflo(ax[ks][0]) + bfhi(ax[ks][0])) + (bflo(ax[ks][2]) + bfhi(ax[ks][2]));
        sb += (bflo(ax[ks][1]) + bfhi(ax[ks][1])) + (bflo(ax[ks][3]) + bfhi(ax[ks][3]));
      }
      sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
      sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
      mA = sa * (1.f / tout90::C); mB = sb * (1.f / tout90::C);
      float va = 0.f, vb = 0.f;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        float d;
        d = bflo(ax[ks][0]) - mA; va = fmaf(d, d, va); d = bfhi(ax[ks][0]) - mA; va = fmaf(d, d, va);
        d = bflo(ax[ks][2]) - mA; va = fmaf(d, d, va); d = bfhi(ax[ks][2]) - mA; va = fmaf(d, d, va);
        d = bflo(ax[ks][1]) - mB; vb = fmaf(d, d, vb); d = bfhi(ax[ks][1]) - mB; vb = fmaf(d, d, vb);
        d = bflo(ax[ks][3]) - mB; vb = fmaf(d, d, vb); d = bfhi(ax[ks][3]) - mB; vb = fmaf(d, d, vb);
      }
      va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
      vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
      rA = rsqrtf(va * (1.f / tout90::C) + 1e-5f); rB = rsqrtf(vb * (1.f / tout90::C) + 1e-5f);
    } else {
      // 5) Re-read the rounded tile in gin90 order (16 lanes per row,
      // eight adjacent channels each). Reducing ax in its four-lane
      // MMA layout changes rounding. Each half warp keeps one pair of
      // statistics per row in lane u, then broadcasts it back to ax.
      const int l16 = lane & 15;
      float savedM = 0.f, savedR = 0.f;
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const int row = 16 * wiw + u + (lane >> 4) * 8;
        const uint32_t off = (l16 >> 3) * 8192 + swz(row, (l16 & 7) * 16);
        const uint4 x = *reinterpret_cast<const uint4*>(sP + off);
        const float v[8] = {bflo(x.x), bfhi(x.x), bflo(x.y), bfhi(x.y),
                            bflo(x.z), bfhi(x.z), bflo(x.w), bfhi(x.w)};
        float sum = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) sum += v[e];
#pragma unroll
        for (int delta = 8; delta; delta >>= 1) sum += __shfl_xor_sync(~0u, sum, delta);
        const float mean = sum * (1.f / 128);
        float ss = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const float d = v[e] - mean;
          ss = fmaf(d, d, ss);
        }
#pragma unroll
        for (int delta = 8; delta; delta >>= 1) ss += __shfl_xor_sync(~0u, ss, delta);
        const float inv = rsqrtf(ss * (1.f / 128) + 1e-5f);
        if (l16 == u) { savedM = mean; savedR = inv; }
      }
      mA = __shfl_sync(~0u, savedM, g); mB = __shfl_sync(~0u, savedM, g + 16);
      rA = __shfl_sync(~0u, savedR, g); rB = __shfl_sync(~0u, savedR, g + 16);
    }
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      if constexpr (FOLD) {
        ax[ks][0] = packH(fmaf(bflo(ax[ks][0]), rA, fmaf(-mA, rA, 0.25f)), fmaf(bfhi(ax[ks][0]), rA, fmaf(-mA, rA, 0.25f)));
        ax[ks][1] = packH(fmaf(bflo(ax[ks][1]), rB, fmaf(-mB, rB, 0.25f)), fmaf(bfhi(ax[ks][1]), rB, fmaf(-mB, rB, 0.25f)));
        ax[ks][2] = packH(fmaf(bflo(ax[ks][2]), rA, fmaf(-mA, rA, 0.25f)), fmaf(bfhi(ax[ks][2]), rA, fmaf(-mA, rA, 0.25f)));
        ax[ks][3] = packH(fmaf(bflo(ax[ks][3]), rB, fmaf(-mB, rB, 0.25f)), fmaf(bfhi(ax[ks][3]), rB, fmaf(-mB, rB, 0.25f)));
      } else {
        const int k0 = 16 * ks + 2 * q;
        const float2 g0 = __ldg(reinterpret_cast<const float2*>(p.g_gin + k0)), c0 = __ldg(reinterpret_cast<const float2*>(p.b_gin + k0));
        const float2 g1 = __ldg(reinterpret_cast<const float2*>(p.g_gin + k0 + 8)), c1 = __ldg(reinterpret_cast<const float2*>(p.b_gin + k0 + 8));
        ax[ks][0] = packH(fmaf((bflo(ax[ks][0]) - mA) * rA, g0.x, c0.x), fmaf((bfhi(ax[ks][0]) - mA) * rA, g0.y, c0.y));
        ax[ks][1] = packH(fmaf((bflo(ax[ks][1]) - mB) * rB, g0.x, c0.x), fmaf((bfhi(ax[ks][1]) - mB) * rB, g0.y, c0.y));
        ax[ks][2] = packH(fmaf((bflo(ax[ks][2]) - mA) * rA, g1.x, c1.x), fmaf((bfhi(ax[ks][2]) - mA) * rA, g1.y, c1.y));
        ax[ks][3] = packH(fmaf((bflo(ax[ks][3]) - mB) * rB, g1.x, c1.x), fmaf((bfhi(ax[ks][3]) - mB) * rB, g1.y, c1.y));
      }
      fenceR4(ax[ks]);
    }
    // 6) Pipelined Q, K, V, bias WGMMAs (sY = dead sProd 16 KB!), prefetching next tile's sP during K/V
    float accB[64], ab[4];
    auto epi = [&](int blk, float (&acc)[64], bool needWaitRead) {
      fenceF(acc);
      uint8_t* Ys = (K8 && Q8 && blk == 1) ? (sY + 8192) : sY;
      if (needWaitRead) {
        if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        barSync(1 + wg);
      }
      if constexpr (PACKED && !K8) if (blk != 0) {
        gin90::halfTile(su(Ys), acc, blk == 2 ? p.vs : 1.f, wiw, lane);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        barSync(1 + wg);
        if (issuer) gin90::storeHalf(&p.mo8, su(Ys), i, j0, p.bodyCols, blk);
        return;
      }
      if constexpr (PACKED && K8) if (blk == 1 || blk == 2) {
        if (blk == 1) gin90::packKeys(Ys, acc, rl, q);
        else if constexpr (MIXED) gin90::halfTile(su(Ys), acc, 1.f, wiw, lane);
        else gin90::packTransposedV(Ys, acc, p.vs, wiw, g, q);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        barSync(1 + wg);
        if (issuer) {
          if (MIXED && blk == 2) gin90::storeMixedV(&p.mvt, su(Ys), i, j0, p.bodyCols);
          else gin90::storePacked(blk == 1 ? &p.mo8E : &p.mvt, su(Ys), i, j0, p.bodyCols, blk == 1);
        }
        return;
      }
      if (K8 && (blk == 1 || (Q8 && blk == 0))) {
        const float sc8 = blk ? 4.f : p.q8s;
        const uint32_t sw = (uint32_t)(rl & 7);
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const uint32_t off = (((uint32_t)(nb >> 1) ^ sw) << 4) + ((uint32_t)(nb & 1) << 3) + 2u * q;
          const __nv_fp8x2_e4m3 e0(make_float2(sc8 * acc[4 * nb], sc8 * acc[4 * nb + 1])), e1(make_float2(sc8 * acc[4 * nb + 2], sc8 * acc[4 * nb + 3]));
          *reinterpret_cast<uint16_t*>(Ys + rl * 128 + off) = *reinterpret_cast<const uint16_t*>(&e0);
          *reinterpret_cast<uint16_t*>(Ys + (rl + 8) * 128 + off) = *reinterpret_cast<const uint16_t*>(&e1);
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        barSync(1 + wg);
        if (issuer) {
          if (isEdge) {
#pragma unroll
            for (int w = 0; w < 4; ++w)
              asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                           :: "l"(&p.mo8E), "r"(su(Ys) + w * 2048u), "r"(256 * blk), "r"(j0), "r"(i + w) : "memory");
          } else {
            asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                         :: "l"(&p.mo8), "r"(su(Ys)), "r"(256 * blk), "r"(j0), "r"(i) : "memory");
          }
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        }
        return;
      }
      if constexpr (K8 && Q8) if (blk == 2 && p.vt) {
        gin90::packTransposedV(Ys, acc, p.vs, wiw, g, q);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        barSync(1 + wg);
        if (issuer) {
          asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                       :: "l"(&p.mvt), "r"(su(Ys)), "r"(0), "r"(j0 * 2), "r"(i) : "memory");
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        }
        return;
      }

      const float vs = blk == 2 ? p.vs : 1.f;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const uint32_t off = (uint32_t)(nb >> 3) * 8192u + ((uint32_t)((nb & 7) ^ (rl & 7)) << 4) + 4u * q;
        *reinterpret_cast<uint32_t*>(Ys + off + rl * 128) = packH(vs * acc[4 * nb], vs * acc[4 * nb + 1]);
        *reinterpret_cast<uint32_t*>(Ys + off + (rl + 8) * 128) = packH(vs * acc[4 * nb + 2], vs * acc[4 * nb + 3]);
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      barSync(1 + wg);
      if (issuer) {
        if (isEdge) {
#pragma unroll
          for (int w = 0; w < 4; ++w) {
            asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                         :: "l"(&p.moE), "r"(su(Ys) + w * 2048u), "r"(blk * 128), "r"(j0), "r"(i + w) : "memory");
            asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                         :: "l"(&p.moE), "r"(su(Ys) + 8192u + w * 2048u), "r"(blk * 128 + 64), "r"(j0), "r"(i + w) : "memory");
          }
        } else {
          asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                       :: "l"(&p.mo), "r"(su(Ys)), "r"(blk * 128), "r"(j0), "r"(i) : "memory");
          asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                       :: "l"(&p.mo), "r"(su(Ys) + 8192u), "r"(blk * 128 + 64), "r"(j0), "r"(i) : "memory");
        }
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }
    };
    if (k == 0) barWait(wBarQ, 0);
    wgFence();
    chainRS<0, WS>(accA, ax, wqlo, wqhi); wgCommit();
    chainRS<1, WS>(accB, ax, wqlo, wqhi); wgCommit();
    // Move the prefetched tile into registers before reusing its
    // shared buffer for Q, K and V stores.
    if (PREFETCH && k + 1 < nIter) {
      barWait(fullProd + wg, (k + 1) & 1);
      loadFa(!FULL && tile(k + 1) >= p.bodyTiles);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);
      barSync(1 + wg);
    }
    wgWait1();
    epi(0, accA, false);
    if (issuer && k + 1 < nIter) {
      asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
      issueP(k + 1);
    }
    wgFence();
    chainRS<2, WS>(accA, ax, wqlo, wqhi); wgCommit();
    wgWait1();
    epi(1, accB, !(K8 && Q8));
    wgFence();
    gin90::chainRS8(ab, ax, wblo, wbhi); wgCommit();
    wgWait1();
    epi(2, accA, true);
    wgWait0();
    fenceF(ab);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(ax[ks]);
    // Write the bias and clear padding up to p.stride in the same pass.
    if (q < 2) {
      const int row_i = isEdge ? (i + wiw) : i;
      const int jA = j0 + (isEdge ? g : (16 * wiw + g)), jB = jA + 8;
      if (row_i < p.L) {
        if (jA < p.stride) {
          const float s0 = (jA < p.L) ? (LOG2E * ab[0]) : 0.f;
          const float s1 = (jA < p.L) ? (LOG2E * ab[1]) : 0.f;
          p.bias[((size_t)(2 * q) * p.L + row_i) * p.stride + jA] = __float2half(s0);
          p.bias[((size_t)(2 * q + 1) * p.L + row_i) * p.stride + jA] = __float2half(s1);
        }
        if (jB < p.stride) {
          const float s2 = (jB < p.L) ? (LOG2E * ab[2]) : 0.f;
          const float s3 = (jB < p.L) ? (LOG2E * ab[3]) : 0.f;
          p.bias[((size_t)(2 * q) * p.L + row_i) * p.stride + jB] = __float2half(s2);
          p.bias[((size_t)(2 * q + 1) * p.L + row_i) * p.stride + jB] = __float2half(s3);
        }
      }
    }
    if (!PREFETCH && issuer && k + 1 < nIter) {
      asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      issueProd(k + 1);
    }
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
#endif
}

inline LF_TLS bool foldRow = false;
inline bool runGatedGin(FuseGin& gin, const __nv_bfloat16* prod, const float* gc, const float* bc, const float* gi, const float* bi,
                        const half* Wout, const half* Wg, float* pair, int L, int Lp) {
  static const bool hopper = hopperKernels();
  if (!hopper || !gin.want || L < h90TriMin() || Lp % 8 || gin.heads != 4) return false;
  if (gin.k8 && !gin.q8) return false;
  const uint64_t plane = (uint64_t)Lp * Lp;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  static const bool allowVT = !getenv("AF3_DISABLE_PV8T");
  const float vs = gin90::vScale(L, sms, gin.k8, gin.q8);
  const bool vt = allowVT && gin.k8 && gin.q8 && vs != 1.f;
  const bool halfKV = !gin.k8 && gin90::packHalf(L, sms);
  const bool mixed = gin.k8 && gin.q8 && gin90::packMixed(L, sms);
  const bool useEdge = !mixed && !vt && !halfKV && (L % 64) >= 1 && (L % 64) <= 16;
  // The contraction may leave padding unwritten. Bound both maps
  // by live pairs while retaining the physical row and channel strides.
  ParamsTG p{};
  p.mprod = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod, { (uint64_t)L, (uint64_t)L, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 },
                       { 64, 1, 128 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mprodE = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod, { (uint64_t)L, (uint64_t)L, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 },
                        { 16, 1, 128 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)L, (uint64_t)L }, { (uint64_t)C * 2, (uint64_t)L * C * 2 },
                    { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mpE = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)L, (uint64_t)L }, { (uint64_t)C * 2, (uint64_t)L * C * 2 },
                     { 64, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  const bool fold = foldRow && sms == 114 && L >= 200 &&
      (gin.k8 ? L <= 800 || (gin90::foldGrid && vt && L <= 1400) : L <= 272);
  if (fold) {
    p.mwo = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gin90::foldZeroSumRows(Wout, C, 0, 128, gc, bc), { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 },
                       { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mwg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gin90::foldZeroSumRows(Wg, C, 0, 128, gi, bi), { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 },
                       { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mwqkv = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gin90::foldZeroSumRows(gin.Wq, gin90::NQ, 0, 384, gin.g_gin, gin.b_gin), { (uint64_t)C, (uint64_t)384, 1 },
                         { (uint64_t)C * 2, (uint64_t)384 * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mwb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gin90::foldZeroSumRows(gin.Wb, 16, 0, 8, gin.g_gin, gin.b_gin), { (uint64_t)C, 8, 1 },
                       { (uint64_t)C * 2, (uint64_t)8 * C * 2 }, { 64, 8, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  } else {
    p.mwo = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(Wout, C, C), { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 },
                       { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mwg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(Wg, C, C), { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 },
                       { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mwqkv = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(gin.Wq, C, gin90::NQ), { (uint64_t)C, (uint64_t)gin90::NQ, 1 },
                         { (uint64_t)C * 2, (uint64_t)gin90::NQ * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mwb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(gin.Wb, C, 16), { (uint64_t)C, 8, 1 },
                       { (uint64_t)C * 2, (uint64_t)8 * C * 2 }, { 64, 8, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  }
  p.mo = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gin.out, { (uint64_t)gin90::NQ, (uint64_t)L, (uint64_t)L },
                    { (uint64_t)gin90::NQ * 2, (uint64_t)L * gin90::NQ * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.moE = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gin.out, { (uint64_t)gin90::NQ, (uint64_t)L, (uint64_t)L },
                     { (uint64_t)gin90::NQ * 2, (uint64_t)L * gin90::NQ * 2 }, { 64, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  if (gin.k8) {
    p.mo8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gin.out, { (uint64_t)gin90::NQ * 2, (uint64_t)L, (uint64_t)L },
                       { (uint64_t)gin90::NQ * 2, (uint64_t)L * gin90::NQ * 2 }, { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mo8E = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gin.out, { (uint64_t)gin90::NQ * 2, (uint64_t)L, (uint64_t)L },
                        { (uint64_t)gin90::NQ * 2, (uint64_t)L * gin90::NQ * 2 }, { 128, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  }
  p.gc = gc; p.bc = bc; p.gi = gi; p.bi = bi; p.g_gin = gin.g_gin; p.b_gin = gin.b_gin;
  p.bias = gin.bias; p.L = L; p.Lp = Lp;
  p.bodyCols = useEdge ? (L / 64) : ((L + 63) / 64);
  p.bodyTiles = L * p.bodyCols;
  p.edgeTiles = useEdge ? ((L + 3) / 4) : 0;
  p.tiles = p.bodyTiles + p.edgeTiles;
  p.heads = gin.heads; p.stride = gin.stride;
  p.vs = vs;
  p.vt = vt;
  const bool packedKV = vt && fl90::packedKV(L);
  gin.packed16 = halfKV ? gin90::halfMaps(p.mo, p.mo8, gin.out, L) : nullptr;
  gin.mixedKV = mixed ? gin90::mixedMaps(p.mo8, p.mo8E, p.mvt, gin.out, L) : nullptr;
  gin.transposedV = nullptr;
  if (vt) {
    const uint64_t tiles = (L + 63) / 64;
    if (packedKV) {
      // The full-grid allocation has 1024 bytes per pair. Q takes 128,
      // then K and V share the suffix, padded to whole 64-key tiles.
      const uint64_t n = L;
      gin.transposedV = reinterpret_cast<uint8_t*>(gin.out) + 128 * n * n;
      p.mo8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gin.out, {128, n, n},
                         {128, 128 * n}, {128, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
      gin90::packedMaps(p.mo8E, p.mvt, gin.transposedV, L * tiles);
    } else {
      gin.transposedV = scratch<uint8_t>("tg.vt", L * tiles * 8192);
      p.mvt = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gin.transposedV, {64, 128 * tiles, (uint64_t)L},
                       {64, 8192 * tiles}, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_64B);
    }
  }
  gin.scaledV = p.vs != 1.f;
  p.q8s = 0.25f * gin.qs;
  const unsigned grid = (unsigned)std::min((p.tiles + LayTG::R - 1) / LayTG::R, sms);
  // The half epilogue keeps more data live. On H100 PCIe the
  // extra register lifetime only pays off for smaller half grids.
  auto launch = [&](auto fn, bool& ready) {
    if (!ready) {
      smemAttrNamed(fn, (size_t)LayTG::SMEM, "tout90::toutGin90K");
      ready = true;
    }
    fn<<<grid, LayTG::NTHR, LayTG::SMEM, STREAM>>>(p);
  };
  auto dispatch = [&](auto packed, auto ahead, auto edge, auto folded) {
    constexpr bool fp8 = decltype(packed)::value, look = decltype(ahead)::value;
    static LF_TLS bool ready = false;
    launch(toutGin90K<fp8, fp8, look, decltype(edge)::value, decltype(folded)::value>, ready);
  };
  const bool shortGrid = sms == 114 && L >= 257 && L <= 272;
  const bool look = sms == 114 && L >= 200 && L <= 1400;
  // The packed layout pads the final tile. Regular grids also use
  // a single-row box whenever the host omits the four-row edge.
  if (mixed) {
    static LF_TLS bool ready[2] = {};
    if (fold) launch(toutGin90K<true, true, true, false, true, true, true, true>, ready[1]);
    else launch(toutGin90K<true, true, true, false, false, true, true, true>, ready[0]);
  } else if (halfKV) {
    static LF_TLS bool ready = false;
    launch(toutGin90K<false, false, false, false, false, true>, ready);
  } else if (look && (L > 576 || packedKV) && gin.k8 && gin.q8 && !useEdge) {
    auto full = [&](auto layout) {
      constexpr bool kv = decltype(layout)::value;
      static LF_TLS bool ready[2] = {};
      if (fold) launch(toutGin90K<true, true, true, false, true, kv, true>, ready[1]);
      else launch(toutGin90K<true, true, true, false, false, kv, true>, ready[0]);
    };
    if (packedKV) full(std::true_type{});
    else full(std::false_type{});
  } else if (fold) {
    auto issue = [&](auto packed) {
      if (shortGrid) dispatch(packed, std::true_type{}, std::true_type{}, std::true_type{});
      else dispatch(packed, std::true_type{}, std::false_type{}, std::true_type{});
    };
    if (gin.k8 && gin.q8) issue(std::true_type{});
    else issue(std::false_type{});
  } else if (gin.k8 && gin.q8) {
    if (shortGrid) dispatch(std::true_type{}, std::true_type{}, std::true_type{}, std::false_type{});
    else if (look) dispatch(std::true_type{}, std::true_type{}, std::false_type{}, std::false_type{});
    else dispatch(std::true_type{}, std::false_type{}, std::false_type{}, std::false_type{});
  } else {
    if (shortGrid) dispatch(std::false_type{}, std::true_type{}, std::true_type{}, std::false_type{});
    else if (look && L <= 576) dispatch(std::false_type{}, std::true_type{}, std::false_type{}, std::false_type{});
    else dispatch(std::false_type{}, std::false_type{}, std::false_type{}, std::false_type{});
  }
  gin.done = true;
  return true;
}

template <int R = 2, int NST = 2>
inline bool runGated(bool pair16, const __nv_bfloat16* prod, const float* gc, const float* bc, const float* gi, const float* bi,
                     const half* Wout, const half* Wg, float* pair, int L, int Lp, const float* ob = nullptr, const float* gb = nullptr,
                     FuseGin* grid = nullptr) {
  static const bool hopper = hopperKernels();
  if (!hopper || !pair16 || L < h90TriMin() || Lp % 8) return false;
  if (grid && !ob && !gb && runGatedGin(*grid, prod, gc, bc, gi, bi, Wout, Wg, pair, L, Lp)) return true;
  using LY = LayG<R, NST>;
  const uint64_t plane = (uint64_t)Lp * Lp;
  ParamsG p;
  p.mprod = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod, { (uint64_t)L, (uint64_t)L, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 }, { 64, 1, 128 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)L, (uint64_t)L }, { (uint64_t)C * 2, (uint64_t)L * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwo = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(Wout, C, C), { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 },
                     { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(Wg, C, C), { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 },
                     { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.gc = gc; p.bc = bc; p.gi = gi; p.bi = bi; p.ob = ob; p.gb = gb; p.L = L; p.Lp = Lp; p.tilesRow = (L + 63) / 64; p.tiles = L * p.tilesRow;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  static LF_TLS bool attr = false;
  if (!attr) { smemAttrNamed((toutg90K<R, NST>), (size_t)LY::SMEM, "tout90::toutg90K"); attr = true; }
  toutg90K<R, NST><<<(unsigned)std::min(p.tiles, sms), LY::NTHR, LY::SMEM, STREAM>>>(p);
  return true;
}
}  // namespace tout90
