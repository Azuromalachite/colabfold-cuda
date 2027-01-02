// gout90.cuh - the grid attention's output projection and residual on Hopper (sm_90a), gridOutK's contract (fusedtriangle.cuh) at
// 128 channels for a bf16 pair: pair[(a, b)] (rows) or pair[(b, a)] (columns) += gathered[(a, b)] Wout (+ ob), whole grid rows.
// Persistent blocks of three warpgroups, each streaming tiles of 64 positions of one grid row through a ring of two stages of its
// own: the gathered tile (f16, the K-major A operand as TMA lays it) and the pair tile it updates (a 3-d map, so the column
// direction's 64 pair rows come and go as one box), the weight resident (K-major, 32 KB), one m64n128 product a tile, the residual
// formed in the pair tile in shared memory and stored by TMA.
#pragma once
#ifndef LF_GG_E8_F32
#define LF_GG_E8_F32 0
#endif
#include "h90_api.h"
#include "kshard.h"
#include "tu_common.cuh"
#include "trim16.h"
#include "q16bytes.h"
// Opt in to direct byte stores for 16-bit column attention. Preserve the row-only
// LF_O16_BYTES=2 diagnostic, which rounds through half before packing.
#ifndef LF_O16_COL_BYTES
#define LF_O16_COL_BYTES LF_Q8O8_16_FULL
#endif
#ifndef LF_GT3F16_BIAS
#define LF_GT3F16_BIAS 1   // 3-WG goutTrans3F16K<HACC_W2=false> for gridbias90 (RF3 16-bit, bit-exact to goutTrans90K)
#endif
#ifndef LF_RF3_GT3_HACC
#define LF_RF3_GT3_HACC 1  // HACC_W2=true + RF3_TRIM in biased goutTrans3F16K (dense RF3 16-bit --approx=2)
#endif
#if LF_RF3_GT3_HACC != 0 && LF_RF3_GT3_HACC != 1
#error "LF_RF3_GT3_HACC must be 0 or 1"
#endif
#ifndef LF_RF3_ROWCOL8
#define LF_RF3_ROWCOL8 1   // RosettaFold3, dense --fp8 --approx=2, from 385 tokens: row and column attention in one kernel, with their gate and output biases (#2238, round R24)
#endif
#if LF_RF3_ROWCOL8 != 0 && LF_RF3_ROWCOL8 != 1
#error "LF_RF3_ROWCOL8 must be 0 or 1"
#endif
#ifndef LF_GT3_RELU_HACC
#define LF_GT3_RELU_HACC 0 // opt-in HACC f16 WGMMA + W1/W2 overlap in goutTrans3ReluF16HaccK (--approx=2, cf-af2)
#endif
#include "flash90_vscale.cuh"
#include "seer_meta.cuh"  // seer::emitQ8/emitK8 for goutggin90.cuh (included inside namespace gout90)
#include "l2prop.h"
#include "gridbias90.cuh"
#if !defined(LF_GOUT90_TU)
#include "gin90.cuh"
#endif

namespace gout90 {
inline int goutL2Mask() {
  static const int m = 3;
  return m;
}
inline uint64_t goutL2Prop(int mode) {
  return mode == 1 ? l2prop::STREAMING : mode == 2 ? l2prop::PERSISTING : l2prop::NORMAL;
}
inline float goutPairOutFrac() {
  const int f = (goutL2Mask() >> 1) & 3;
  return f == 1 ? 1.f : (f == 2 ? 0.5f : (f == 3 ? 0.25f : 0.f));
}
#if LF_GIN90
TR90_DEVI uint64_t goutL2Pol(uint64_t prop) {
  uint64_t pol;
  asm("createpolicy.cvt.L2.b64 %0, %1;\n" : "=l"(pol) : "l"(prop));
  return pol;
}
TR90_DEVI uint64_t goutPairOutPol(uint64_t prop, float frac) {
  uint64_t pol = goutL2Pol(prop);
  if (frac > 0.f) asm("createpolicy.fractional.L2::evict_last.b64 %0, %1;\n" : "=l"(pol) : "f"(frac));
  return pol;
}
TR90_DEVI void tma3LoadHint(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6;\n"
               :: "r"(dst), "l"(m), "r"(tr90::su(bar)), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
}
TR90_DEVI void tma3StoreHint(const CUtensorMap* m, uint32_t src, int c0, int c1, int c2, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group.L2::cache_hint [%0, {%2, %3, %4}], [%1], %5;\n"
               :: "l"(m), "r"(src), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
}
TR90_DEVI void tma4StoreHint(const CUtensorMap* m, uint32_t src, int c0, int c1, int c2, int c3, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.tile.bulk_group.L2::cache_hint [%0, {%2, %3, %4, %5}], [%1], %6;\n"
               :: "l"(m), "r"(src), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "l"(pol) : "memory");
}
#endif
constexpr int C = 128, R = 3, NTHR = R * 128, TILE = 32768;           // a stage: the gathered tile (2 slabs of 8 KB), the pair tile likewise
constexpr int W_O = R * 2 * TILE, OB_O = W_O + 32768, BAR_O = OB_O + C * 4, SMEM = BAR_O + (R * 2 + 1) * 8 + 1024;
static_assert(SMEM <= 232448, "gout90 shared memory");

struct Params {
  CUtensorMap mx;            // gathered f16 [rows][C]: dims {C, rows, 1}, box {64, 64, 1}, 128B swizzle
  CUtensorMap mp;            // the pair bf16 [n][n][C]: dims {C, n, n}, box {64, 64, 1} (rows) or {64, 1, 64} (columns), 128B swizzle
  CUtensorMap mw;            // Wout K-major f16 [C (n)][C (k)]: dims {C, C, 1}, box {64, 128, 1}, 128B swizzle
  const float* ob;
  int n, a0, tilesRow, tiles; bool tr;
};

#if !defined(LF_AF3_MAIN_TU) && !defined(LF_PAIR90_TU_SPLIT)
#if defined(LF_GOUT90_HOT) || defined(LF_GOUT90_SPLIT_BIAS) || defined(LF_GOUT90_SPLIT_GIN) || defined(LF_GOUT90_SPLIT_GIN_BIAS)   // (not a template: its one definition is gout90_tu.cu's)
__global__ void __launch_bounds__(NTHR, 1) gout90K(const __grid_constant__ Params p);
#else
__global__ void __launch_bounds__(NTHR, 1) gout90K(const __grid_constant__ Params p)
#if LF_OWN(0)
{
#if LF_GIN90
  using namespace tr90;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint8_t* sW = smem + W_O;
  float* sOb = reinterpret_cast<float*>(smem + OB_O);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + BAR_O);       // [warpgroup][stage]
  uint64_t* wBar = full + R * 2;
  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  for (int i = tid; i < gout90::C; i += NTHR) sOb[i] = p.ob ? p.ob[i] : 0.f;
  if (tid == 0) {
    for (int s = 0; s < R * 2; ++s) barInit(full + s, 1);
    barInit(wBar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wBar, 32768);
    tma3(su(sW), &p.mw, wBar, 0, 0); tma3(su(sW) + 16384, &p.mw, wBar, 64, 0);
  }
  __syncthreads();
  // this warpgroup's tiles: (blockIdx.x R + wg), + gridDim.x R, ...; tile t is grid row a0 + t / tilesRow, positions 64 (t % tilesRow) ..
  const int stride = (int)gridDim.x * R, first = (int)blockIdx.x * R + wg;
  const int nIter = first < p.tiles ? (p.tiles - first + stride - 1) / stride : 0;
  const bool issuer = wiw == 0 && lane == 0;
  auto issue = [&](int k) {
    const int t = first + k * stride, s = wg * 2 + (k & 1), ar = t / p.tilesRow, b0 = (t % p.tilesRow) * 64;
    const uint32_t st = su(smem) + s * TILE;
    barExpect(full + s, TILE);
    tma3(st, &p.mx, full + s, 0, ar * p.n + b0); tma3(st + 8192, &p.mx, full + s, 64, ar * p.n + b0);
#pragma unroll
    for (int sl = 0; sl < 2; ++sl)
      asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                   :: "r"(st + 16384 + sl * 8192), "l"(&p.mp), "r"(su(full + s)), "r"(64 * sl), "r"(p.tr ? p.a0 + ar : b0), "r"(p.tr ? b0 : p.a0 + ar) : "memory");
  };
  if (issuer) { if (nIter > 0) issue(0); if (nIter > 1) issue(1); }
  barWait(wBar, 0);
  const uint64_t dw = desc(su(sW));
  for (int k = 0; k < nIter; ++k) {
    const int t = first + k * stride, s = wg * 2 + (k & 1), ar = t / p.tilesRow, b0 = (t % p.tilesRow) * 64;
    const uint32_t st = su(smem) + s * TILE;
    float acc[64];
    barWait(full + s, (k >> 1) & 1);
    wgFence();
    {
      const uint64_t dx = desc(st);
      const uint32_t alo = (uint32_t)dx, ahi = (uint32_t)(dx >> 32), blo = (uint32_t)dw, bhi = (uint32_t)(dw >> 32);
      gin90::mmaSS<0, 0, 0>(acc, alo, ahi, blo, bhi); gin90::mmaSS<32, 32>(acc, alo, ahi, blo, bhi);
      gin90::mmaSS<64, 64>(acc, alo, ahi, blo, bhi); gin90::mmaSS<96, 96>(acc, alo, ahi, blo, bhi);
      gin90::mmaSS<8192, 16384>(acc, alo, ahi, blo, bhi); gin90::mmaSS<8192 + 32, 16384 + 32>(acc, alo, ahi, blo, bhi);
      gin90::mmaSS<8192 + 64, 16384 + 64>(acc, alo, ahi, blo, bhi); gin90::mmaSS<8192 + 96, 16384 + 96>(acc, alo, ahi, blo, bhi);
    }
    wgCommit();
    wgWait0();
    fenceF(acc);
    // the residual in the pair tile (this thread rows g and g + 8 of the warp's 16, columns 8 nb + 2 q and one more)
    uint8_t* sP = smem + s * TILE + 16384;
    const uint32_t rl = 16 * wiw + g;
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      const float2 b = *reinterpret_cast<const float2*>(sOb + 8 * nb + 2 * q);
      uint32_t* r0 = reinterpret_cast<uint32_t*>(sP + (nb >> 3) * 8192 + swz(rl, (uint32_t)((nb & 7) * 16)) + 4 * q);
      uint32_t* r1 = r0 + 8 * 128 / 4;
      const uint32_t x0 = *r0, x1 = *r1;
      *r0 = packB(bflo(x0) + (acc[4 * nb] + b.x), bfhi(x0) + (acc[4 * nb + 1] + b.y));
      *r1 = packB(bflo(x1) + (acc[4 * nb + 2] + b.x), bfhi(x1) + (acc[4 * nb + 3] + b.y));
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + wg);
    if (issuer) {
#pragma unroll
      for (int sl = 0; sl < 2; ++sl)
        asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                     :: "l"(&p.mp), "r"(su(sP) + sl * 8192), "r"(64 * sl), "r"(p.tr ? p.a0 + ar : b0), "r"(p.tr ? b0 : p.a0 + ar) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      if (k + 2 < nIter) {                 // (the stage's next tile once this one's store has read it)
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        issue(k + 2);
      }
    }
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
#endif
}
#else
;
#endif
#endif  // (LF_GOUT90_HOT)
#else
LF_H90_LAUNCH(void tu_launchGout(const Params& p, int sms, cudaStream_t stream));
#endif

// The gated form (fl90::GATE_OUT): `gathered` comes UNGATED and the gate is made here, gate = sigmoid(LN(pair) Wg + qb) at the very
// positions of the pair tile this kernel loads for the residual - LayerNormed in registers (a thread's two rows are a quad's: sums by
// two shuffles) into the A fragments of a product with the gate's weight (resident beside Wout), the gathered tile then gated in
// place in shared memory ahead of the output product. gin90 writes a quarter less and flash90 reads a quarter less for it.
// RG warpgroups share ONE ring of NS stages: the block's tiles in turn, tile j in stage j % NS and warpgroup j % RG's - so the tiles in
// flight are what the shared memory holds beside the two weights (five), not a whole number a warpgroup.
template <int RG, int NS> struct LayG {
  static constexpr int W_O = NS * TILE, WG_O = W_O + 32768, F_O = WG_O + 32768, BAR_O = F_O + 4 * C * 4;
  static constexpr int ISS_O = BAR_O + (NS + 1) * 8, SMEM = ISS_O + NS * 4, NTHR = RG * 128;      // (no slack: the kernel's only shared memory, aligned by its declaration)
};
struct ParamsG {
  CUtensorMap mx, mp, mw;    // as Params
  CUtensorMap mwg;           // the attention's input weight K-major f16 [512 (n)][C (k)]: the gate's 128 columns from row 384
  const float* ob; const float* qb; const float* gamma; const float* beta;
  int n, a0, tilesRow, tiles; bool tr;
};
#if !defined(LF_AF3_MAIN_TU) && !defined(LF_PAIR90_TU_SPLIT)
template <int RG, int NS>
__global__ void __launch_bounds__(RG * 128, 1) goutg90K(const __grid_constant__ ParamsG p)
#if LF_OWN(0)
{
#if LF_GIN90
  using namespace tr90;
  using L = LayG<RG, NS>;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sW = smem + L::W_O;
  uint8_t* sWg = smem + L::WG_O;
  float* sOb = reinterpret_cast<float*>(smem + L::F_O);
  float* sQb = sOb + gout90::C; float* sGm = sQb + gout90::C; float* sBt = sGm + gout90::C;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BAR_O);       // [stage]
  uint64_t* wBar = full + NS;
  volatile int* issued = reinterpret_cast<volatile int*>(smem + L::ISS_O);     // [stage]: the tile whose loads are in it (see the wait)
  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  if (tid < NS) issued[tid] = -1;
  for (int i = tid; i < gout90::C; i += L::NTHR) {
    sOb[i] = p.ob ? p.ob[i] : 0.f; sQb[i] = p.qb ? p.qb[384 + i] : 0.f; sGm[i] = p.gamma[i]; sBt[i] = p.beta[i];
  }
  if (tid == 0) {
    for (int s = 0; s < NS; ++s) barInit(full + s, 1);
    barInit(wBar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wBar, 65536);
    tma3(su(sW), &p.mw, wBar, 0, 0); tma3(su(sW) + 16384, &p.mw, wBar, 64, 0);
    tma3(su(sWg), &p.mwg, wBar, 0, 384); tma3(su(sWg) + 16384, &p.mwg, wBar, 64, 384);
  }
  __syncthreads();
  // the block's tiles: blockIdx.x, + gridDim.x, ...; tile j of them in stage j % NS, worked by warpgroup j % RG
  const int stride = (int)gridDim.x, first = (int)blockIdx.x;
  const int nIter = first < p.tiles ? (p.tiles - first + stride - 1) / stride : 0;
  const bool issuer = wiw == 0 && lane == 0;
  auto issue = [&](int k) {
    const int t = first + k * stride, s = k % NS, ar = t / p.tilesRow, b0 = (t % p.tilesRow) * 64;
    const uint32_t st = su(smem) + s * TILE;
    barExpect(full + s, TILE);
    tma3(st, &p.mx, full + s, 0, ar * p.n + b0); tma3(st + 8192, &p.mx, full + s, 64, ar * p.n + b0);
#pragma unroll
    for (int sl = 0; sl < 2; ++sl)
      asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                   :: "r"(st + 16384 + sl * 8192), "l"(&p.mp), "r"(su(full + s)), "r"(64 * sl), "r"(p.tr ? p.a0 + ar : b0), "r"(p.tr ? b0 : p.a0 + ar) : "memory");
    issued[s] = k;
  };
  if (tid == 0) { for (int k = 0; k < NS && k < nIter; ++k) issue(k); }
  barWait(wBar, 0);
  const uint64_t dw = desc(su(sW)), dwg = desc(su(sWg));
  const uint32_t rl = 16 * wiw + g;
  for (int k = wg; k < nIter; k += RG) {
    const int t = first + k * stride, s = k % NS, ar = t / p.tilesRow, b0 = (t % p.tilesRow) * 64;
    const uint32_t st = su(smem) + s * TILE;
    uint8_t* sX = smem + s * TILE;
    uint8_t* sP = sX + 16384;
    // 🔴 a stage's phases belong to DIFFERENT warpgroups here, and an mbarrier wait knows a phase by its parity alone: a warpgroup
    // that arrives before the tile one phase back has even landed would read that phase's parity as 'done'. So it first waits
    // until its own tile's loads have been issued into the stage - from then the parity is this phase's.
    while (issued[s] != k) {}
    barWait(full + s, (k / NS) & 1);
    // ---- LN of this thread's two pair rows (rl and rl + 8: columns 8 nb + 2 q and one more), into the gate product's A fragments
    uint32_t af[8][4];
    {
      uint32_t x0[16], x1[16];
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const uint32_t* r0 = reinterpret_cast<const uint32_t*>(sP + (nb >> 3) * 8192 + swz(rl, (uint32_t)((nb & 7) * 16)) + 4 * q);
        x0[nb] = r0[0]; x1[nb] = r0[8 * 128 / 4];
        s0 += bflo(x0[nb]) + bfhi(x0[nb]); s1 += bflo(x1[nb]) + bfhi(x1[nb]);
      }
      s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
      const float m0 = s0 * (1.f / gout90::C), m1 = s1 * (1.f / gout90::C);
      float v0 = 0.f, v1 = 0.f;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float a = bflo(x0[nb]) - m0, b = bfhi(x0[nb]) - m0, c = bflo(x1[nb]) - m1, d = bfhi(x1[nb]) - m1;
        v0 = fmaf(a, a, v0); v0 = fmaf(b, b, v0); v1 = fmaf(c, c, v1); v1 = fmaf(d, d, v1);
      }
      v0 += __shfl_xor_sync(0xffffffffu, v0, 1); v0 += __shfl_xor_sync(0xffffffffu, v0, 2);
      v1 += __shfl_xor_sync(0xffffffffu, v1, 1); v1 += __shfl_xor_sync(0xffffffffu, v1, 2);
      const float i0 = rsqrtf(v0 * (1.f / gout90::C) + 1e-5f), i1 = rsqrtf(v1 * (1.f / gout90::C) + 1e-5f);
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float2 gm = *reinterpret_cast<const float2*>(sGm + 8 * nb + 2 * q), bt = *reinterpret_cast<const float2*>(sBt + 8 * nb + 2 * q);
        af[nb >> 1][(nb & 1) * 2] = packH(fmaf((bflo(x0[nb]) - m0) * i0, gm.x, bt.x), fmaf((bfhi(x0[nb]) - m0) * i0, gm.y, bt.y));
        af[nb >> 1][(nb & 1) * 2 + 1] = packH(fmaf((bflo(x1[nb]) - m1) * i1, gm.x, bt.x), fmaf((bfhi(x1[nb]) - m1) * i1, gm.y, bt.y));
      }
    }
    float acc[64];
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    wgFence();
    {
      const uint32_t lo = (uint32_t)dwg, hi = (uint32_t)(dwg >> 32);
      mmaRS0<0>(acc, af[0], lo, hi); mmaRS<32>(acc, af[1], lo, hi); mmaRS<64>(acc, af[2], lo, hi); mmaRS<96>(acc, af[3], lo, hi);
      mmaRS<16384>(acc, af[4], lo, hi); mmaRS<16384 + 32>(acc, af[5], lo, hi); mmaRS<16384 + 64>(acc, af[6], lo, hi); mmaRS<16384 + 96>(acc, af[7], lo, hi);
    }
    wgCommit();
    wgWait0();
    fenceF(acc);
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    // ---- the gathered tile gated directly into af[8][4] registers (no sX write-back, fence or barSync), then mmaRS with Wout
    auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      const float2 qb = *reinterpret_cast<const float2*>(sQb + 8 * nb + 2 * q);
      const uint32_t* r0 = reinterpret_cast<const uint32_t*>(sX + (nb >> 3) * 8192 + swz(rl, (uint32_t)((nb & 7) * 16)) + 4 * q);
      const float2 a = __half22float2(*reinterpret_cast<const __half2*>(r0));
      const float2 b = __half22float2(*reinterpret_cast<const __half2*>(r0 + 8 * 128 / 4));
      af[nb >> 1][(nb & 1) * 2] = packH(a.x * sg(acc[4 * nb] + qb.x), a.y * sg(acc[4 * nb + 1] + qb.y));
      af[nb >> 1][(nb & 1) * 2 + 1] = packH(b.x * sg(acc[4 * nb + 2] + qb.x), b.y * sg(acc[4 * nb + 3] + qb.y));
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    wgFence();
    {
      const uint32_t lo = (uint32_t)dw, hi = (uint32_t)(dw >> 32);
      mmaRS0<0>(acc, af[0], lo, hi); mmaRS<32>(acc, af[1], lo, hi); mmaRS<64>(acc, af[2], lo, hi); mmaRS<96>(acc, af[3], lo, hi);
      mmaRS<16384>(acc, af[4], lo, hi); mmaRS<16384 + 32>(acc, af[5], lo, hi); mmaRS<16384 + 64>(acc, af[6], lo, hi); mmaRS<16384 + 96>(acc, af[7], lo, hi);
    }
    wgCommit();
    wgWait0();
    fenceF(acc);
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      const float2 b = *reinterpret_cast<const float2*>(sOb + 8 * nb + 2 * q);
      uint32_t* r0 = reinterpret_cast<uint32_t*>(sP + (nb >> 3) * 8192 + swz(rl, (uint32_t)((nb & 7) * 16)) + 4 * q);
      uint32_t* r1 = r0 + 8 * 128 / 4;
      const uint32_t x0 = *r0, x1 = *r1;
      *r0 = packB(bflo(x0) + (acc[4 * nb] + b.x), bfhi(x0) + (acc[4 * nb + 1] + b.y));
      *r1 = packB(bflo(x1) + (acc[4 * nb + 2] + b.x), bfhi(x1) + (acc[4 * nb + 3] + b.y));
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + wg);
    if (issuer) {
#pragma unroll
      for (int sl = 0; sl < 2; ++sl)
        asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                     :: "l"(&p.mp), "r"(su(sP) + sl * 8192), "r"(64 * sl), "r"(p.tr ? p.a0 + ar : b0), "r"(p.tr ? b0 : p.a0 + ar) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      if (k + NS < nIter) {                // (the stage's next tile once this one's store has read it)
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        issue(k + NS);
      }
    }
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
#endif
}
#else
;
#endif
#else
LF_H90_LAUNCH(void tu_launchGoutGate(const ParamsG& p, int sms, cudaStream_t stream));
#endif
#if !defined(LF_GOUT90_TU)
template <int RG, int NS>
inline void runGate(const half* gathered, const half* Wout, const float* ob, float* pair, int n, size_t q0, size_t rows, bool tr) {
  using L = LayG<RG, NS>;
  static_assert(L::SMEM <= 232448, "gout90 (gated) shared memory");
  const fl90::GateOut& go = fl90::GATE_OUT;
  ParamsG p;
  p.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gathered, { (uint64_t)C, rows, 1 }, { (uint64_t)C * 2, rows * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)n, (uint64_t)n }, { (uint64_t)C * 2, (uint64_t)n * C * 2 },
                    tr ? std::array<uint32_t, 3>{ 64, 1, 64 } : std::array<uint32_t, 3>{ 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(Wout, C, C), { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 },
                    { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(go.Wq, C, gin90::NQ), { (uint64_t)C, (uint64_t)gin90::NQ, 1 },
                     { (uint64_t)C * 2, (uint64_t)gin90::NQ * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.ob = ob; p.qb = go.qb; p.gamma = go.gamma; p.beta = go.beta;
  p.n = n; p.a0 = (int)(q0 / n); p.tilesRow = (n + 63) / 64; p.tiles = (int)(rows / n) * p.tilesRow; p.tr = tr;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
#if defined(LF_AF3_MAIN_TU) || defined(LF_PAIR90_TU_SPLIT)
  tu_launchGoutGate(p, sms, STREAM);
#else
  static LF_TLS bool attr = false;
  if (!attr) { CK(cudaFuncSetAttribute((goutg90K<RG, NS>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L::SMEM)); attr = true; }
  goutg90K<RG, NS><<<(unsigned)std::min(p.tiles, sms), L::NTHR, L::SMEM, STREAM>>>(p);
#endif
}
#endif

// ---------------------------------------------------------------- fused column goutg90K + pairTransition (goutTrans90K)
// Eliminates the full bf16 pair write + read between column triangle attention and pair transition (128 ch, hidden 512):
//   Phase 1: ping-pong 2*sP (64 KB), sX gathered (32 KB), resident Wout (32 KB) + Wg (32 KB); register-gated mmaRS -> updates sP
//   Phase 2: quad-lane LN2 straight from updated pair registers into af[8][4] -> mmaRS64 against 4-slot W1/W2 ring (64 KB) -> TMA store sP.
//   0 spills, 168 regs, SMEM 231,560 <= 232,448. RELU=false: AF3 SwiGLU; RELU=true: AF2 ReLU + biases.
// (GT_ALU=1: goutTrans90K's tensor-idle phases on fewer instructions - one-pass LayerNorm statistics, the normalise as two
// FMAs, E8's x16 in the affine, the gate in f16x2; -DGT_ALU=0 for the earlier forms)
#ifndef GT_XE
#define GT_XE 1
#endif
#ifndef GT_ALU
#define GT_ALU 1
#endif
#ifndef GT_HALF
#define GT_HALF 1
#endif
// (opus GT_PP: the E8 transition's two consumer warpgroups take turns issuing each half-step's W1 chains - named barriers 3/4,
// astra e80f5dee's schedule - so one group's tanh and e4m3 packing run under the other's tensor work. Same products, same order.
// GH200, 3 rounds ABBA, trunk ms: 522 8b 898.5 -> 892.8, 261 8b 221.0 -> 220.0; the kernel 228.7 -> 217.9 us a call at 522;
// byte-identical at 261/522 x 8b/16b. -DGT_PP=0 for the old schedule)
#ifndef GT_PP
#define GT_PP 1
#endif
// (GT_PP16: the same for the 16-bit SwiGLU transition's a and b chains, a step at a time. GH200, 3 rounds ABBA, trunk ms: 522 16b
// 1068.7 -> 1057.2, 261 16b 263.6 -> 261.7; the kernel 311.5 -> 287.8 us a call at 522; byte-identical. -DGT_PP16=0 for the old)
#ifndef GT_PP16
#define GT_PP16 1
#endif
struct FuseTrans {
  bool want = false, active = false, relu = false;
  size_t doneRows = 0;
  const float *gmT = nullptr, *btT = nullptr, *b1 = nullptr, *b2 = nullptr;
  const half *W1 = nullptr, *W2 = nullptr;
  bool useEdge = false;
};
inline LF_TLS FuseTrans FUSE_TRANS;
// Hopper fused column grid-out + pair transition + next-block outgoing tin90 (and inline single-track LNH).
// Compile-time opt-in (--fp8 --approx, L >= LF_GT3_TIN8_MIN); default off until FoldBench-scored.
#ifndef LF_GT3_TIN8
#define LF_GT3_TIN8 0
#endif
#ifndef LF_GT3_TIN8_MIN
#define LF_GT3_TIN8_MIN 384
#endif
// Hopper parallel Row+Col pair attention (--fp8 --approx=2, OpenBind-0 only, L >= 385; after bio-rat #1234 & WARP).
// On: FoldBench on H100, 150 complexes, 12 paired seeds. With --spatt the column producer can also emit SEER's selected Q and K.
#ifndef LF_ROWCOL8
#define LF_ROWCOL8 1
#endif
// Hopper parallel Row+Col pair attention (--no-fp8 --approx=2, OpenBind-0 only, L >= 385; after bio-rat #1234 & WARP).
// On: FoldBench, 150 targets, six seeds, dense. Not beside the sparse form, which was not scored with it.
#ifndef LF_ROWCOL16
#define LF_ROWCOL16 1
#endif
#if (LF_GT3_TIN8 || LF_ROWCOL8) && !defined(LF_GOUT90_TU)
struct FuseTin8 {
  bool want = false, done = false, lnhDone = false;
  const float* mask = nullptr;
  const uint8_t* win8 = nullptr;
  uint8_t *a8 = nullptr, *b8 = nullptr;
  int L = 0, Lp = 0;
  const uint4* lnhW = nullptr;
  float* lnhOut = nullptr;
  half* lnhOut16 = nullptr;
  long long lnhStride = 0;
  std::function<void()> beforeLaunch;
};
inline LF_TLS FuseTin8 FUSE_TIN8;
#endif
#if LF_ROWCOL8 && !defined(LF_GOUT90_TU)
inline LF_TLS bool ROWCOL8_MODEL = false;
#if LF_RF3_ROWCOL8
inline LF_TLS bool ROWCOL8_BIASED = false;   // (RoseTTAFold-3: gate and output biases on the row and the column attention)
#endif
struct RowCol8 {
  bool want = false, rowSaved = false, done = false;
  const half *rowGathered = nullptr, *WoutRow = nullptr, *WqRow = nullptr;
  const float *gmRow = nullptr, *btRow = nullptr;
  int n = 0;
#if LF_RF3_ROWCOL8
  bool biased = false;
  const float *qbRow = nullptr, *obRow = nullptr;   // (the row attention's qkvg bias, gate at + 384, and output bias)
#endif
};
inline LF_TLS RowCol8 ROWCOL8;
#endif
#if LF_ROWCOL16 && !defined(LF_GOUT90_TU)
inline LF_TLS bool ROWCOL16_MODEL = false;
struct RowCol16 {
  bool want = false, rowSaved = false, done = false;
  const half *rowGathered = nullptr, *WoutRow = nullptr, *WqRow = nullptr;
  const float *gmRow = nullptr, *btRow = nullptr;
  int n = 0;
};
inline LF_TLS RowCol16 ROWCOL16;
#endif

struct LayT {
  static constexpr int NCWG = 2, NTHR = (1 + NCWG) * 128, HTILE = 16384, NSLOT = 4;
  static constexpr int X_O = 0, P_O = NCWG * HTILE, WOUT_O = P_O + 2 * NCWG * HTILE, WG_O = WOUT_O + 32768;
  static constexpr int WR_O = WG_O + 32768, F_O = WR_O + NSLOT * 16384, BAR_O = F_O + 4 * C * 4;
  static constexpr int SMEM = BAR_O + (2 + 4 + 2 * NSLOT + 1) * 8 + 16;
  static_assert(SMEM <= 232448, "goutTrans90K shared memory");
};
// (warp C272: with --approx on 132 SMs the three-warpgroup forms wherever two warpgroups need three waves or more - then three always
// need fewer. The counts below were written before the narrow last round and left goutTrans90K at 209 to 384 tokens and in holes
// above. --define=LF_GT3_ALWAYS=0: the counts alone; --define=LF_GT3_NARROW=0: no narrow last round)
#ifndef LF_GT3_ALWAYS
#define LF_GT3_ALWAYS 1
#endif
#ifndef LF_GT3_NARROW
#define LF_GT3_NARROW 1
#endif
// (AlphaFold 2 with --fp8 --approx=2 on 78 FoldBench complexes, six seeds: mean DockQ +0.007 [-0.001, +0.017], acceptable interfaces
// +0.4 points [-0.7, +1.4]. An earlier score, two seeds and three other switches on with it: -0.8 points [-4.9, +3.5])
#ifndef LF_GOUT3_RELU_E8
#define LF_GOUT3_RELU_E8 1
#endif
#ifndef LF_GOUT3_RELU_F16
#define LF_GOUT3_RELU_F16 1
#endif
// (where the longest block loses at least one warpgroup's pass, and the card is not at its power limit)
inline int gt3Narrow(int tiles, int sms) {
  if (!LF_GT3_NARROW || tiles <= 0 || tiles >= 3000) return 0;
  const int grid = std::min((tiles + 2) / 3, sms), rem = tiles % (3 * grid);
  return rem > 0 && (rem + grid - 1) / grid <= 2 ? 1 : 0;
}
#if LF_RF3_GT3_HACC
inline thread_local bool RF3_GT3_HACC_MODEL = false;
#endif
struct ParamsT {
  CUtensorMap mx, mp, mw, mwg, m1, m2;
  const float *ob, *qb, *gmG, *btG, *gmT, *btT, *b1, *b2;
  int n, a0, tilesRow, tiles, pairs;
  float eps;
  bool tr;
  CUtensorMap m1e, m2e;      // (E8: W1 and W2 as e4m3, their k axes in the register fragment's order - packE8K)
  bool three = false;        // (the caller asks for the 16-bit three-warpgroup form: gt3Always)
  int narrow = 0;            // (goutTrans3K, goutTrans3F16K: the last, partial round dealt to every block as a narrower item - see tileAt)
  CUtensorMap m1p;           // (goutTrans3K AB: W1 again with each 64-row block 32 gate rows then the same 32 hidden's up rows)
  float inv1 = 0.f, inv2 = 0.f;
  bool pk = false;           // (packed f16x2 silu(a)*b in 16-bit SwiGLU path, AF3_TR_PK=0 off)
  bool hacc = false;         // (AF3_GT_HACC=1, default OFF: the 16-bit widening's two chains with f16 accumulators - the SwiGLU reads them
                             // as f16x2 pairs, no packs; W2 stays f32. Not byte-identical: 261 CA 0.05-0.16 A raw / 0.005-0.018 superposed, pLDDT -0.01;
                             // 522 per-chain superposed 0.03-0.74 A; hidden absmax < 64)
  bool prePair = false;      // (preload sP + sW ring + Phase 1a before PDL_WAIT(), AF3_PRE_PAIR=0 off)
  uint64_t xProp = 0, pOutProp = 0;
  float pOutFrac = 0.f;
  float e8hg = 0.f, e8io = 0.f;
  int w1Rows = 0;
  unsigned* w1Ovf = nullptr;
};
struct ParamsTE : ParamsT {
  CUtensorMap mxEdge, mpEdge;
  int bodyTiles;
  int er = 4;                 // (claude, AF3_GT_E32: edge rows a tile - 4 x 16 columns, or 2 x 32 for 17..32-column tails)
  int ec = 1;                 // edge column chunks per er-row strip: 1 (rem 1..32) or 3 (rem 33..48: 3 x 4x16 subtiles)
};
#if LF_GT3_TIN8 || LF_ROWCOL8
struct ParamsTTin8 : ParamsT {
  CUtensorMap mwtin, ma, mb;
  const float* mask = nullptr;
  const uint4* lnhW = nullptr;
  float* lnhOut = nullptr;
  half* lnhOut16 = nullptr;
  long long lnhStride = 0;
  int Lp = 0;
};
struct ParamsTTin8E : ParamsTTin8 {
  CUtensorMap mxEdge, mpEdge, maEdge, mbEdge;
  int bodyTiles = 0, er = 4, ec = 1;
};
#endif
#if LF_ROWCOL8
struct ParamsTTin8Both : ParamsTTin8 {
  CUtensorMap mxRow, mwRow, mwgRow;
  float e8hgRow = 0.f, e8ioRow = 0.f;
};
struct ParamsTTin8BothE : ParamsTTin8E {
  CUtensorMap mxRow, mxRowEdge, mwRow, mwgRow;
  float e8hgRow = 0.f, e8ioRow = 0.f;
};
#if LF_RF3_ROWCOL8
// Row and column biases of the biased goutTrans3BothK, 128 floats each (gate biases without the qb - 384 offset).
// gbRow starts a new aligned block for the same reason as gridbias90::Params::gateBias.
template <class Base> struct BothBias : Base {
  alignas(alignof(Base)) const float* gbRow = nullptr;
  const float* gbCol = nullptr;
  const float* obRow = nullptr;
  const float* obCol = nullptr;
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Winvalid-offsetof"
#ifdef __CUDACC__
#pragma nv_diagnostic push
#pragma nv_diag_suppress 1427
#endif
  static constexpr bool oneLayout() {
    return offsetof(BothBias, gbRow) == sizeof(Base) && offsetof(BothBias, obCol) == sizeof(Base) + 3 * sizeof(void*);
  }
#ifdef __CUDACC__
#pragma nv_diagnostic pop
#endif
#pragma GCC diagnostic pop
};
template <class T> inline constexpr bool bothBiased = false;
template <class Base> inline constexpr bool bothBiased<BothBias<Base>> = true;
#endif
#endif
#if LF_ROWCOL16
struct ParamsTF16Both : ParamsT {
  CUtensorMap mxRow, mwRow, mwgRow;
};
struct ParamsTF16BothE : ParamsTE {
  CUtensorMap mxRow, mxRowEdge, mwRow, mwgRow;
};
#endif

#if !defined(LF_AF3_MAIN_TU) && !defined(LF_PAIR90_TU_SPLIT)
#if LF_GIN90
template <int OFFB>
TR90_DEVI void mmaRS64(float (&d)[32], const uint32_t (&a)[4], uint32_t blo, uint32_t bhi) {
  asm volatile(
    "{\n.reg .b32 lb;\n.reg .b64 db;\nadd.u32 lb, %36, %38;\nmov.b64 db, {lb, %37};\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, db, 1, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(blo), "r"(bhi), "n"(OFFB >> 4));
}
// Start fused W2 from slice 0 via predicate scale-d, skipping acc zeroing (H100A fe1ae67 + E8 form).
template <int OFF>
TR90_DEVI void downFirst(float (&d)[64], const uint32_t (&a)[4], uint32_t lo, uint32_t hi, int j) {
  asm volatile(
    "{\n.reg .pred keep;\nsetp.ne.s32 keep, %71, 0;\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %68, %70;\nmov.b64 ds, {l, %69};\n"
    "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, ds, keep, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4), "r"(j));
}
template <int OFF>
TR90_DEVI void downFirstE8(float (&d)[64], const uint32_t (&a)[4], uint32_t lo, uint32_t hi, int j) {
  asm volatile(
    "{\n.reg .pred keep;\nsetp.ne.s32 keep, %71, 0;\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %68, %70;\nmov.b64 ds, {l, %69};\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, ds, keep, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4), "r"(j));
}
template <int OFFB>
TR90_DEVI void mmaRS64_0(float (&d)[32], const uint32_t (&a)[4], uint32_t blo, uint32_t bhi) {
  asm volatile(
    "{\n.reg .b32 lb;\n.reg .b64 db;\nadd.u32 lb, %36, %38;\nmov.b64 db, {lb, %37};\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, db, 0, 1, 1, 0;\n}\n"
    : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(blo), "r"(bhi), "n"(OFFB >> 4));
}
TR90_DEVI void chainRS64(float (&acc)[32], const uint32_t (&af)[8][4], uint64_t db) {
  const uint32_t blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
  mmaRS64_0<0>(acc, af[0], blo, bhi);       mmaRS64<32>(acc, af[1], blo, bhi);
  mmaRS64<64>(acc, af[2], blo, bhi);        mmaRS64<96>(acc, af[3], blo, bhi);
  mmaRS64<8192>(acc, af[4], blo, bhi);      mmaRS64<8192 + 32>(acc, af[5], blo, bhi);
  mmaRS64<8192 + 64>(acc, af[6], blo, bhi); mmaRS64<8192 + 96>(acc, af[7], blo, bhi);
}
// (AF3_GT_HACC: the 16-bit transition's widening with f16 accumulators - the f16x2 pairs the SwiGLU reads: an f16 accumulator across eight k16 steps)
template <int OFFB, int SD>
TR90_DEVI void mmaRS64h(uint32_t (&d)[16], const uint32_t (&a)[4], uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 lb;\n.reg .b64 db;\nadd.u32 lb, %20, %22;\nmov.b64 db, {lb, %21};\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, db, 0, 1, 1, 0;\n}\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]), "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(blo), "r"(bhi), "n"(OFFB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 lb;\n.reg .b64 db;\nadd.u32 lb, %20, %22;\nmov.b64 db, {lb, %21};\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, db, 1, 1, 1, 0;\n}\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(blo), "r"(bhi), "n"(OFFB >> 4));
  }
}
TR90_DEVI void chainRS64h(uint32_t (&acc)[16], const uint32_t (&af)[8][4], uint64_t db) {
  const uint32_t blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
  mmaRS64h<0, 0>(acc, af[0], blo, bhi);       mmaRS64h<32, 1>(acc, af[1], blo, bhi);
  mmaRS64h<64, 1>(acc, af[2], blo, bhi);      mmaRS64h<96, 1>(acc, af[3], blo, bhi);
  mmaRS64h<8192, 1>(acc, af[4], blo, bhi);    mmaRS64h<8192 + 32, 1>(acc, af[5], blo, bhi);
  mmaRS64h<8192 + 64, 1>(acc, af[6], blo, bhi); mmaRS64h<8192 + 96, 1>(acc, af[7], blo, bhi);
}
TR90_DEVI void fenceR16(uint32_t (&a)[16]) {
#pragma unroll
  for (int i = 0; i < 16; ++i) asm volatile("" : "+r"(a[i]) :: "memory");
}
TR90_DEVI void fenceR32(uint32_t (&a)[32]) {
#pragma unroll
  for (int i = 0; i < 32; ++i) asm volatile("" : "+r"(a[i]) :: "memory");
}
template <int OFF>
TR90_DEVI void downFirstH(uint32_t (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi, int j) {
  asm volatile(
    "{\n.reg .pred keep;\nsetp.ne.s32 keep, %39, 0;\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
    "wgmma.mma_async.sync.aligned.m64n128k16.f16.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, ds, keep, 1, 1, 0;\n}\n"
    : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
      "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]), "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4), "r"(j));
}
template <int OFF>
TR90_DEVI void mmaRS128h(uint32_t (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
    "wgmma.mma_async.sync.aligned.m64n128k16.f16.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, ds, 1, 1, 1, 0;\n}\n"
    : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
      "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]), "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
template <int OFF>
TR90_DEVI void mmaRS128h0(uint32_t (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
    "wgmma.mma_async.sync.aligned.m64n128k16.f16.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, ds, 0, 1, 1, 0;\n}\n"
    : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]), "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15]),
      "=r"(d[16]), "=r"(d[17]), "=r"(d[18]), "=r"(d[19]), "=r"(d[20]), "=r"(d[21]), "=r"(d[22]), "=r"(d[23]), "=r"(d[24]), "=r"(d[25]), "=r"(d[26]), "=r"(d[27]), "=r"(d[28]), "=r"(d[29]), "=r"(d[30]), "=r"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
#endif


// (dev/kbench, KB_ABL == 9: the kernel's own clock a phase - thread 0 of the first consumer warpgroup's... the block's thread
// that is `elect` in warpgroup cw == 0 - summed over its tiles)
// (dev/kbench, KB_ABL == 8: the E8 transition's two register operands' bytes at e4m3's ceiling - they are never in memory,
// so LF_E8_SAT's scan cannot see them: [0] LayerNorm bytes, [1] of them at the ceiling, [2] gated-activation bytes, [3] at the ceiling)
#if defined(KB_ABL) && KB_ABL == 8
__device__ unsigned long long GT_SAT[4];
__global__ void gtSatReadK(unsigned long long* out)
#if LF_OWN(0)
{ for (int i = 0; i < 4; ++i) { out[i] = GT_SAT[i]; GT_SAT[i] = 0; } }
#else
;
#endif
__device__ __forceinline__ int gtCeil(uint32_t u) { int c = 0; for (int k = 0; k < 4; ++k) c += ((u >> (8 * k)) & 0x7Fu) == 0x7Eu; return c; }
#endif
#if defined(KB_ABL) && KB_ABL == 9
__device__ unsigned long long GT_CLK[8];
__global__ void gtClkReadK(unsigned long long* out)
#if LF_OWN(0)
{ for (int i = 0; i < 8; ++i) { out[i] = GT_CLK[i]; GT_CLK[i] = 0; } }
#else
;
#endif
#define GT_CLK_DECL unsigned long long gt_t = 0
#define GT_CLK_START gt_t = clock64()
#define GT_CLK_MARK(i) do { const unsigned long long gt_n = clock64(); if (elect && cw == 0) atomicAdd(&GT_CLK[i], gt_n - gt_t); gt_t = gt_n; } while (0)
#else
#define GT_CLK_DECL
#define GT_CLK_START
#define GT_CLK_MARK(i)
#endif
// ---- E8 (the default where the card's 8-bit forms are on; AF3_GT_E8=0): the pair transition's three products on e4m3 operands - the LayerNormed pair at x16
// and the gated activation at x4 in registers, W1 and W2 e4m3 at one scale a tensor - where the f16 form runs at 46% of the
// f16 tensor rate (dev/af3.md, 2026-12-13). An e4m3 register fragment holds four k a register: this thread's channels
// 8 nb + 2 q (+1) land at hardware k = 32 s + 16 h + 4 q + j <- channel 32 s + 16 h + 8 (j >> 1) + 2 q + (j & 1), so the
// weights' k axis is packed in that order (a dot product does not care).
#if LF_GIN90
template <int OFF>
TR90_DEVI void mma64e8(float (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, ds, 1, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
template <int OFF>
TR90_DEVI void mma64e8z(float (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, ds, 0, 1, 1;\n}\n"
    : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
template <int OFF, int SD = 1>
TR90_DEVI void mma128e8(float (&d)[64], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %68, %70;\nmov.b64 ds, {l, %69};\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, ds, 0, 1, 1;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]), "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]), "=f"(d[40]), "=f"(d[41]), "=f"(d[42]), "=f"(d[43]), "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47]), "=f"(d[48]), "=f"(d[49]), "=f"(d[50]), "=f"(d[51]), "=f"(d[52]), "=f"(d[53]), "=f"(d[54]), "=f"(d[55]), "=f"(d[56]), "=f"(d[57]), "=f"(d[58]), "=f"(d[59]), "=f"(d[60]), "=f"(d[61]), "=f"(d[62]), "=f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %68, %70;\nmov.b64 ds, {l, %69};\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, ds, 1, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  }
}
template <int OFF>
TR90_DEVI void mma64e8h(uint32_t (&d)[16], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %20, %22;\nmov.b64 ds, {l, %21};\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, ds, 1, 1, 1;\n}\n"
    : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
      "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
template <int OFF>
TR90_DEVI void mma64e8hz(uint32_t (&d)[16], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %20, %22;\nmov.b64 ds, {l, %21};\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, ds, 0, 1, 1;\n}\n"
    : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]),
      "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
template <int OFF>
TR90_DEVI void mma128e8h(uint32_t (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, ds, 1, 1, 1;\n}\n"
    : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
      "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
      "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]),
      "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
template <int OFF>
TR90_DEVI void mma128e8hz(uint32_t (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, ds, 0, 1, 1;\n}\n"
    : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]),
      "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15]),
      "=r"(d[16]), "=r"(d[17]), "=r"(d[18]), "=r"(d[19]), "=r"(d[20]), "=r"(d[21]), "=r"(d[22]), "=r"(d[23]),
      "=r"(d[24]), "=r"(d[25]), "=r"(d[26]), "=r"(d[27]), "=r"(d[28]), "=r"(d[29]), "=r"(d[30]), "=r"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
TR90_DEVI float reluNan(float v) { return !(v <= 0.f) ? v : 0.f; }
TR90_DEVI uint32_t e8x2(float lo, float hi) { uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(r) : "f"(lo), "f"(hi)); return (uint32_t)r; }
TR90_DEVI uint32_t e8x2h(uint32_t h2) { uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(r) : "r"(h2)); return (uint32_t)r; }
// A nonfinite W1 gate or up sum stays nonfinite through the half SwiGLU.
// Keep the peak before satfinite can turn an infinity into a finite byte.
TR90_DEVI uint32_t w1Pack(uint32_t h2, uint32_t& peak) {
  asm("max.NaN.xorsign.abs.f16x2 %0, %0, %1;\n" : "+r"(peak) : "r"(h2));
  return e8x2h(h2);
}
template <typename PT>
TR90_DEVI void w1Report(const PT& p, int tile, uint32_t lo, uint32_t hi) {
  constexpr uint32_t sign = 0x80008000u;
  const uint32_t bad0 = (lo & 0x7c007c00u) + 0x04000400u;
  const uint32_t bad1 = (hi & 0x7c007c00u) + 0x04000400u;
  if (!((bad0 | bad1) & sign)) return;
  // Only a live row should request a retry. The lane's two rows are eight
  // apart within one 16-row group, including in 4x16 and 2x32 edge tiles.
  const int r = 16 * ((threadIdx.x >> 5) & 3) + ((threadIdx.x & 31) >> 2);
  int col;
  if constexpr (std::is_base_of_v<ParamsTE, PT>) {
    // A promoted rectangular grid may pad its last 64-column tile. A real
    // edge grid has only whole tiles in the body, so all its columns are live.
    if (tile < p.bodyTiles) col = p.bodyTiles == p.tiles ? (tile % p.tilesRow) * 64 + r : r;
    else {
      const int et = tile - p.bodyTiles, width = p.er == 2 ? 32 : 16;
      const int group = p.ec == 3 ? et / 3 : et;
      if (group * p.er + r / width >= p.w1Rows) return;
      col = p.tilesRow * 64 + (et - group * p.ec) * 16 + r % width;
    }
  } else col = (tile % p.tilesRow) * 64 + r;
  if (((bad0 & sign) && col < p.n) || ((bad1 & sign) && col + 8 < p.n)) atomicExch(p.w1Ovf, 1u);
}
TR90_DEVI void ldTile128(uint32_t (&a0)[16], uint32_t (&a1)[16], uint32_t base, int wiw, int lane) {
  const uint32_t row = (uint32_t)(16 * wiw + (lane & 15));
  const uint32_t rsw = row & 7u, hi16 = (uint32_t)(lane >> 4), rb = base + row * 128u;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const uint32_t ch = (uint32_t)(2 * (k & 3)) + hi16;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a0[2 * k]), "=r"(a1[2 * k]), "=r"(a0[2 * k + 1]), "=r"(a1[2 * k + 1])
                 : "r"(rb + (uint32_t)(k >> 2) * 8192u + ((ch ^ rsw) << 4)) : "memory");
  }
}
TR90_DEVI void ldTile128E8Raw(uint32_t (&e0)[8], uint32_t (&e1)[8], uint32_t base, int wiw, int lane) {
  const uint32_t row = (uint32_t)(16 * wiw + (lane & 15));
  const uint32_t rsw = row & 7u, hi16 = (uint32_t)(lane >> 4), rb = base + row * 128u;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const uint32_t ch = (uint32_t)(2 * k) + hi16;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(e0[2 * k]), "=r"(e1[2 * k]), "=r"(e0[2 * k + 1]), "=r"(e1[2 * k + 1])
                 : "r"(rb + ((ch ^ rsw) << 4)) : "memory");
  }
}
TR90_DEVI uint32_t cvtE8Pair(uint32_t w, int hi) {
  uint32_t r;
  if (hi) asm("{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, b;\n}\n" : "=r"(r) : "r"(w));
  else    asm("{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, a;\n}\n" : "=r"(r) : "r"(w));
  return r;
}
TR90_DEVI void stTile128(uint32_t base, const uint32_t (&a0)[16], const uint32_t (&a1)[16], int wiw, int lane) {
  const uint32_t row = (uint32_t)(16 * wiw + (lane & 15));
  const uint32_t rsw = row & 7u, hi16 = (uint32_t)(lane >> 4), rb = base + row * 128u;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const uint32_t ch = (uint32_t)(2 * (k & 3)) + hi16;
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1,%2,%3,%4};\n"
                 :: "r"(rb + (uint32_t)(k >> 2) * 8192u + ((ch ^ rsw) << 4)),
                    "r"(a0[2 * k]), "r"(a1[2 * k]), "r"(a0[2 * k + 1]), "r"(a1[2 * k + 1]) : "memory");
  }
}
#endif
#endif

#ifndef LF_KSMOOTH
#define LF_KSMOOTH 0
#endif

#if !defined(LF_GOUT90_TU)
// Prepack F16 SwiGLU W1 [128][1024] + W2 [512][128] into one contiguous half[24][128][64] in ring order
__global__ void foldZeroSumRowsK(const half* __restrict__ src, int ldN, int n0,
                                 const float* __restrict__ g, const float* __restrict__ b, half* __restrict__ dst,
                                 float kShift = 0.f, float vShift = 0.f, int dropBits = 0, float* __restrict__ dstVCorr = nullptr, bool deferKBias = false)
#if LF_OWN(0)
{
  const int n = (int)blockIdx.x, k = (int)threadIdx.x;
  const float w = __half2float(src[(size_t)k * ldN + (size_t)(n0 + n)]);
  const float a = g[k] * w;
  float sA = a, sB = b[k] * w;
#pragma unroll
  for (int o = 16; o; o >>= 1) { sA += __shfl_xor_sync(~0u, sA, o); sB += __shfl_xor_sync(~0u, sB, o); }
  __shared__ float pA[4], pB[4];
  if ((k & 31) == 0) { pA[k >> 5] = sA; pB[k >> 5] = sB; }
  __syncthreads();
  const float ks = (n >= 128 && n < 256) ? (kShift * (1.f / 32.f))
                 : (n >= 256 && n < 384) ? (vShift * (1.f / 32.f)) : 0.f;
  const float rowBi = pB[0] + pB[1] + pB[2] + pB[3];
  const bool deferV = (dstVCorr != nullptr) && (n >= 256 && n < 384);
  const bool deferK = deferKBias && (n >= 128 && n < 256);
  const float delta = (4.f * ((deferV || deferK) ? 0.f : rowBi) - (pA[0] + pA[1] + pA[2] + pA[3])) * (1.f / C) + ks;
  dst[(size_t)n * C + k] = ptc::roundF16Drop(__float2half_rn(a + delta), dropBits);
  if (deferV && k == 0) { dstVCorr[n - 256] = rowBi - vShift; }
}
#else
;
#endif
LF_ONCE_H const half* foldZeroSumRows(const half* src, int ldN, int n0, int N, const float* g, const float* b,
                                   float kShift = 0.f, float vShift = 0.f, bool deferVBias = false, const float** vCorrOut = nullptr, bool deferKBias = false)
#if LF_BODY_H
{
  struct Key {
    const half* w; int ldN, n0, N; const float *g, *b; int ksKey, vsKey, drop; bool deferV, deferK;
    bool operator<(const Key& o) const { return std::tie(w, ldN, n0, N, g, b, ksKey, vsKey, drop, deferV, deferK) < std::tie(o.w, o.ldN, o.n0, o.N, o.g, o.b, o.ksKey, o.vsKey, o.drop, o.deferV, o.deferK); }
  };
  struct Entry { half* w; float* vCorr; };
  static LF_TLS std::map<Key, Entry> made;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& e : made) {
        CK(cudaFreeAsync(e.second.w, STREAM));
        if (e.second.vCorr) CK(cudaFreeAsync(e.second.vCorr, STREAM));
      }
      made.clear();
    });
    hooked = true;
  }
  const int ksKey = (int)llroundf(kShift * 256.f);
  const int vsKey = (int)llroundf(vShift * 256.f);
  const int drop = ptc::f16WeightDropBits(2);
  const bool wantDefer = deferVBias && (N >= 384);
  const bool wantDeferK = deferKBias && (N >= 256);
  const Key key{ src, ldN, n0, N, g, b, ksKey, vsKey, drop, wantDefer, wantDeferK };
  auto it = made.find(key);
  if (it != made.end()) {
    if (vCorrOut) *vCorrOut = it->second.vCorr;
    return it->second.w;
  }
  half* d = nullptr; float* vc = nullptr;
  CK(keptMalloc(&d, (size_t)N * C * 2));
  if (wantDefer) CK(keptMalloc(&vc, 128u * sizeof(float)));
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  if (cap == cudaStreamCaptureStatusNone) {
    foldZeroSumRowsK<<<N, C, 0, STREAM>>>(src, ldN, n0, g, b, d, kShift, vShift, drop, vc, wantDeferK);
    pdlMarkPack();          // (read by the next kernel's TMA before its PDL_WAIT: a longer job's other K shift packs this alone - CODEX)
  }
  else {
    CaptureRelaxed scope;
    static LF_TLS cudaStream_t side = nullptr;
    if (!side) CK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
    foldZeroSumRowsK<<<N, C, 0, side>>>(src, ldN, n0, g, b, d, kShift, vShift, drop, vc, wantDeferK);
    CK(cudaStreamSynchronize(side));
  }
  if (vCorrOut) *vCorrOut = vc;
  made[key] = Entry{ d, vc };
  return d;
}
#else
;
#endif
// Prepack F16 SwiGLU W1 [128][1024] + W2 [512][128] into one contiguous half[24][128][64] in ring order
__global__ void packF16RingK(const half* __restrict__ w1, const half* __restrict__ w2, half* __restrict__ dst, int dropBits = 0)
#if LF_OWN(0)
{
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= 24 * 128 * 64) return;
  const int slot = idx >> 13, rem = idx & 8191, r = rem >> 6, c = rem & 63;
  const int j = slot / 3, h = slot - 3 * j;
  if (h < 2) {
    dst[idx] = ptc::roundF16Drop(w1[(size_t)(64 * (r >> 6) + c) * 1024 + (size_t)(h * 512 + 64 * j + (r & 63))], dropBits);
  } else {
    dst[idx] = ptc::roundF16Drop(w2[(size_t)(64 * j + c) * 128 + (size_t)r], dropBits);
  }
}
#else
;
#endif
// Prepack F16 ReLU W1 [128][512] + W2 [512][128] into one contiguous half[16][128][64] in ring order (0 extra VRAM vs kMajor)
__global__ void packF16RingReluK(const half* __restrict__ w1, const half* __restrict__ w2, half* __restrict__ dst, int dropBits = 0)
#if LF_OWN(0)
{
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= 16 * 128 * 64) return;
  const int slot = idx >> 13, rem = idx & 8191, r = rem >> 6, c = rem & 63;
  const int j = slot >> 1, h = slot & 1;
  if (h == 0) {
    dst[idx] = ptc::roundF16Drop(w1[(size_t)(64 * (r >> 6) + c) * 512 + (size_t)(64 * j + (r & 63))], dropBits);
  } else {
    dst[idx] = ptc::roundF16Drop(w2[(size_t)(64 * j + c) * 128 + (size_t)r], dropBits);
  }
}
#else
;
#endif
// Direct zero-sum shifted-LN (c = 0.25) pack for F16 SwiGLU ring: folds gmT/btT into W1 with zero extra allocation.
// Launch <<<1536, 128>>>: blocks 0..1023 fold W1 column n across k=0..127; blocks 1024..1535 copy W2 unchanged.
__global__ void packF16RingFoldK(const half* __restrict__ w1, const half* __restrict__ w2,
                                 const float* __restrict__ gmT, const float* __restrict__ btT, half* __restrict__ dst, int dropBits = 0)
#if LF_OWN(0)
{
  const int blk = (int)blockIdx.x, t = (int)threadIdx.x;
  if (blk < 1024) {
    const int n = blk, k = t;
    const float w = __half2float(w1[(size_t)k * 1024 + n]);
    const float a = gmT[k] * w;
    float sA = a, sB = btT[k] * w;
#pragma unroll
    for (int o = 16; o; o >>= 1) { sA += __shfl_xor_sync(~0u, sA, o); sB += __shfl_xor_sync(~0u, sB, o); }
    __shared__ float pA[4], pB[4];
    if ((k & 31) == 0) { pA[k >> 5] = sA; pB[k >> 5] = sB; }
    __syncthreads();
    const float delta = (4.f * (pB[0] + pB[1] + pB[2] + pB[3]) - (pA[0] + pA[1] + pA[2] + pA[3])) * (1.f / 128.f);
    dst[(size_t)(3 * ((n >> 6) & 7) + (n >> 9)) * 8192 + (size_t)((k >> 6) * 64 + (n & 63)) * 64 + (k & 63)] = ptc::roundF16Drop(__float2half_rn(a + delta), dropBits);
  } else {
    const int k = blk - 1024, r = t;
    dst[(size_t)(3 * (k >> 6) + 2) * 8192 + (size_t)64 * r + (k & 63)] = ptc::roundF16Drop(w2[(size_t)k * 128 + r], dropBits);
  }
}
#else
;
#endif
// w [N][K] f16 (kMajor) -> out [rows of rowBytes]: row (n0 + n) holds K e4m3 bytes of w[n][k0 + perm(k)] x scale, zero-padded
__global__ void packE8K(const half* w, uint8_t* out, float scale, int N, int K, int ldK, int k0, int rowBytes)
#if LF_OWN(0)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N * rowBytes) return;
  const int n = i / rowBytes, k = i % rowBytes;
  uint8_t v = 0;
  if (k < K) {
    const int ch = (k & ~15) + 8 * ((k & 3) >> 1) + 2 * ((k >> 2) & 3) + (k & 1);
    const __nv_fp8_e4m3 e(__half2float(w[(size_t)n * ldK + k0 + ch]) * scale);
    v = *reinterpret_cast<const uint8_t*>(&e);
  }
  out[i] = v;
}
#else
;
#endif
__global__ void absMaxBitsK(const half* w, size_t n, int* out)
#if LF_OWN(0)
{
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) { const float a = fabsf(__half2float(w[i])); atomicMax(out, __float_as_int(a)); }
}
#else
;
#endif
LF_ONCE_H std::pair<const uint8_t*, float> packGoE8(const half* wKm)
#if LF_BODY_H
{
  static LF_TLS std::unordered_map<const half*, std::pair<uint8_t*, float>> cache;
  static LF_TLS int* dMx = nullptr;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& kv : cache) CK(cudaFree(kv.second.first));
      cache.clear();
      if (dMx) { CK(cudaFree(dMx)); dMx = nullptr; }
    });
    hooked = true;
  }
  auto it = cache.find(wKm);
  if (it != cache.end()) return it->second;
  if (!dMx) CK(keptMalloc(&dMx, sizeof(int)));
  CK(cudaMemsetAsync(dMx, 0, sizeof(int), STREAM));
  absMaxBitsK<<<(unsigned)((128 * 128 + 255) / 256), 256, 0, STREAM>>>(wKm, 128 * 128, dMx);
  int bits = 0;
  CK(cudaMemcpyAsync(&bits, dMx, sizeof(int), cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM));
  float v = 0.f; memcpy(&v, &bits, 4);
  const float sc = v > 0.f ? exp2f(floorf(log2f(448.f / v))) : 1.f;
  uint8_t* dst = nullptr;
  CK(keptMalloc(&dst, 128 * 128));
  packE8K<<<(unsigned)((128 * 128 + 255) / 256), 256, 0, STREAM>>>(wKm, dst, sc, 128, 128, 128, 0, 128);
  pdlMarkPack();
  cache[wKm] = { dst, sc };
  return { dst, sc };
}
#else
;
#endif
__global__ void packQkvE8PrK(const half* __restrict__ src, int ldN, int n0,
                             const float* __restrict__ g, const float* __restrict__ b,
                             uint8_t* __restrict__ dstW, float* __restrict__ dstInvSc, float* __restrict__ dstBi,
                             float kShift = 0.f, float vShift = 0.f, float* __restrict__ dstVCorr = nullptr, bool deferKBias = false)
#if LF_OWN(0)
{
  const int n = (int)blockIdx.x, k = (int)threadIdx.x;
  const float w = __half2float(src[(size_t)k * ldN + (size_t)(n0 + n)]);
  const float a = g[k] * w;
  float mx = fabsf(a), bi = b[k] * w;
#pragma unroll
  for (int o = 16; o; o >>= 1) {
    mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
    bi += __shfl_xor_sync(~0u, bi, o);
  }
  __shared__ float sMx[4], sBi[4], sA[128];
  sA[k] = a;
  if ((k & 31) == 0) { sMx[k >> 5] = mx; sBi[k >> 5] = bi; }
  __syncthreads();
  const float rowMx = fmaxf(fmaxf(sMx[0], sMx[1]), fmaxf(sMx[2], sMx[3]));
  const float rowBi = sBi[0] + sBi[1] + sBi[2] + sBi[3];
  const float sc = (rowMx > 0.f) ? (448.f / rowMx) : 1.f;
  const int ch = (k & ~15) + 8 * ((k & 3) >> 1) + 2 * ((k >> 2) & 3) + (k & 1);
  const __nv_fp8_e4m3 e(sA[ch] * sc);
  dstW[(size_t)n * 128u + k] = *reinterpret_cast<const uint8_t*>(&e);
  if (k == 0) {
    dstInvSc[n] = (rowMx > 0.f) ? (rowMx * (1.f / (448.f * 32.f))) : (1.f / 32.f);
    const float sh = (n >= 128 && n < 256) ? kShift : ((n >= 256 && n < 384) ? vShift : 0.f);
    if (dstVCorr && n >= 256 && n < 384) {
      dstBi[n] = sh;
      dstVCorr[n - 256] = rowBi - sh;
    } else if (deferKBias && n >= 128 && n < 256) {
      dstBi[n] = sh;
    } else {
      dstBi[n] = rowBi + sh;
    }
  }
}
#else
;
#endif
struct QkvE8PrPack { const uint8_t* w; const float* invSc; const float* bi; const float* vCorr = nullptr; };
LF_ONCE_H QkvE8PrPack packQkvE8Pr(const half* src, int ldN, int n0, int N, const float* g, const float* b, float kShift = 0.f, float vShift = 0.f, bool deferVBias = false, bool deferKBias = false)
#if LF_BODY_H
{
  struct Key {
    const half* w; int ldN, n0, N; const float *g, *b; int ksKey, vsKey; bool deferV, deferK;
    bool operator<(const Key& o) const { return std::tie(w, ldN, n0, N, g, b, ksKey, vsKey, deferV, deferK) < std::tie(o.w, o.ldN, o.n0, o.N, o.g, o.b, o.ksKey, o.vsKey, o.deferV, o.deferK); }
  };
  static LF_TLS std::map<Key, QkvE8PrPack> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& kv : cache) {
        CK(cudaFree(const_cast<uint8_t*>(kv.second.w)));
        CK(cudaFree(const_cast<float*>(kv.second.invSc)));
        CK(cudaFree(const_cast<float*>(kv.second.bi)));
        if (kv.second.vCorr) CK(cudaFree(const_cast<float*>(kv.second.vCorr)));
      }
      cache.clear();
    });
    hooked = true;
  }
  const int ksKey = (int)llroundf(kShift * 256.f);
  const int vsKey = (int)llroundf(vShift * 256.f);
  const bool wantDefer = deferVBias && (N >= 384);
  const bool wantDeferK = deferKBias && (N >= 256);
  const Key key{ src, ldN, n0, N, g, b, ksKey, vsKey, wantDefer, wantDeferK };
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  uint8_t* dW = nullptr; float *dSc = nullptr, *dBi = nullptr, *dVc = nullptr;
  CaptureRelaxed scope;     // (the pack may first be met inside the captured pass: NEON, 1,000 tokens at --recycles=2)
  CK(keptMalloc(&dW, (size_t)N * 128u));
  CK(keptMalloc(&dSc, (size_t)N * sizeof(float)));
  CK(keptMalloc(&dBi, (size_t)N * sizeof(float)));
  if (wantDefer) CK(keptMalloc(&dVc, 128u * sizeof(float)));
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  if (cap == cudaStreamCaptureStatusNone) {
    packQkvE8PrK<<<N, 128, 0, STREAM>>>(src, ldN, n0, g, b, dW, dSc, dBi, kShift, vShift, dVc, wantDeferK);
    pdlMarkPack();
  } else {
    CaptureRelaxed scope;
    static LF_TLS cudaStream_t side = nullptr;
    if (!side) CK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
    packQkvE8PrK<<<N, 128, 0, side>>>(src, ldN, n0, g, b, dW, dSc, dBi, kShift, vShift, dVc, wantDeferK);
    CK(cudaStreamSynchronize(side));
  }
  QkvE8PrPack res{ dW, dSc, dBi, dVc };
  cache[key] = res;
  return res;
}
#else
;
#endif
inline float pairKShift() {
  static const float ks = 4.f;
  return (lfmath::allowApprox() && !fl90::PV_HACC_HOLD && !fl90::PV_HACC_OFF) ? ks : 0.f;
}
inline float pairKShift16(int n) {
  static const float ks16 = 22.f;
  return (lfmath::allowApprox() && !fl90::PV_HACC_HOLD && !fl90::PV_HACC_OFF && n >= 960) ? ks16 : pairKShift();
}
inline float pairVShift(int n, int heads, int D) {
  static const float vs = 4.f;
  if (!lfmath::allowApprox() || fl90::PV_HACC_HOLD || fl90::PV_HACC_OFF) return 0.f;
  return fl90::kv16PackWillConsume(n, heads, D) ? vs : 0.f;
}
inline float pairVShift8(int n, int heads, int D) {
  static const float vs8 = 3.f;
  if (vs8 == 0.f || !lfmath::allowApprox() || fl90::PV_HACC_HOLD || fl90::PV_HACC_OFF) return 0.f;
  return (fl90::pv8Level() >= 6 && fl90::pv8tWillConsume(n, heads, D)) ? vs8 : 0.f;
}
#endif

struct LayT3 {
  static constexpr int NCWG = 3, NTHR = (NCWG + 1) * 128, HTILE = 16384, NSLOT = 4;
  static constexpr int P_O = 0, XY_O = NCWG * HTILE, WOUT_O = XY_O + NCWG * HTILE, WG_O = WOUT_O + 32768;
  static constexpr int WR_O = WG_O + 32768, W2_O = WR_O, F_O = WR_O + NSLOT * 16384, BAR_O = F_O + 4 * gout90::C * 4;
  static constexpr int SMEM = BAR_O + (NCWG + 2 + 2 * NSLOT + 1) * 8 + 16;
  static_assert(SMEM <= 232448, "goutTrans3K shared memory");
};
struct LayT3E8 {
  static constexpr int NCWG = 3, NTHR = (NCWG + 1) * 128, HTILE = 16384, NSLOT = 6;
  static constexpr int P_O = 0, XY_O = NCWG * HTILE, WOUT_O = XY_O + NCWG * HTILE, WG_O = WOUT_O + 16384;
  static constexpr int WR_O = WG_O + 16384, W2_O = WR_O, F_O = WR_O + NSLOT * 16384, BAR_O = F_O + 4 * gout90::C * 4;
  static constexpr int SMEM = BAR_O + (NCWG + 2 + 2 * NSLOT + 1) * 8 + 16;
  static_assert(SMEM <= 232448, "goutTrans3K GO_E8 shared memory");
};
struct LayT3W2 {
  static constexpr int NCWG = 3, NTHR = (NCWG + 1) * 128, HTILE = 16384, NSLOT = 2;
  static constexpr int P_O = 0, XY_O = NCWG * HTILE, WOUT_O = XY_O + NCWG * HTILE, WG_O = WOUT_O + 16384;
  static constexpr int WR_O = WG_O + 16384, W2_O = WR_O + NSLOT * 16384, F_O = W2_O + 65536, BAR_O = F_O + 4 * gout90::C * 4;
  static constexpr int SMEM = BAR_O + (NCWG + 2 + 2 * NSLOT + 2) * 8 + 16;
  static_assert(SMEM <= 232448, "goutTrans3K W2RES shared memory");
#if LF_RF3_ROWCOL8
  // (biased goutTrans3BothK: both gate biases in [F_O, F_O + 1 KiB), which it leaves unused, and the summed output bias here)
  static constexpr int OB_O = (SMEM + 15) & ~15, SMEM_B = OB_O + 4 * gout90::C;
  static_assert(SMEM_B <= 232448, "goutTrans3BothK biased shared memory");
#endif
};

#if !defined(LF_AF3_MAIN_TU) && !defined(LF_PAIR90_TU_SPLIT)
template <bool RELU, typename PT = ParamsT, bool E8 = false, bool OPT = false, bool WPACK = false, bool FOLD = false, bool HACC_W2 = false>
__global__ void __launch_bounds__(LayT::NTHR, 1) goutTrans90K(const __grid_constant__ PT p)
#if LF_OWN(5)
{
#if LF_GIN90
  using namespace tr90;
  using L = LayT;
  constexpr bool EDGE = std::is_base_of_v<ParamsTE, PT>;
  constexpr bool BIASED = gridbias90::biased<PT>;
  constexpr int NHC = tr90::I / tr90::BH, PER = RELU ? 2 : 3;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX = smem + L::X_O;
  uint8_t* sP = smem + L::P_O;
  uint8_t* sWout = smem + L::WOUT_O;
  uint8_t* sWg = smem + L::WG_O;
  uint8_t* sW = smem + L::WR_O;
  float* sGmG = reinterpret_cast<float*>(smem + L::F_O);
  float* sBtG = sGmG + gout90::C;
  float* sGmT = sBtG + gout90::C;
  float* sBtT = sGmT + gout90::C;
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t *xFull = bars, *xEmpty = bars + 1;
  uint64_t *pFull = bars + 2, *pEmpty = bars + 4;
  uint64_t *wFull = bars + 6, *wEmpty = bars + 6 + L::NSLOT;
  uint64_t *wRes = bars + 6 + 2 * L::NSLOT;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int stride = (int)gridDim.x, first = (int)blockIdx.x;
  const int nIter = first < p.pairs ? (p.pairs - first + stride - 1) / stride : 0;

  const float t16 = (GT_ALU && E8) ? (HACC_W2 ? fminf(16.f, 8192.f * p.inv1) : 16.f) : 1.f;
  if (tid < gout90::C) {
    // (GT_ALU: E8's x16 into the transition LayerNorm's affine - exact; HACC_W2 scales for FP16 W1 accum)
    sGmG[tid] = p.gmG[tid]; sBtG[tid] = p.btG[tid];
    if constexpr (!FOLD) { sGmT[tid] = t16 * p.gmT[tid]; sBtT[tid] = t16 * p.btT[tid]; }
  }
  if (tid == 0) {
    barInit(xFull, 1); barInit(xEmpty, 4 * L::NCWG);
    for (int s = 0; s < 2; ++s) { barInit(pFull + s, 1); barInit(pEmpty + s, L::NCWG); }
    for (int s = 0; s < L::NSLOT; ++s) { barInit(wFull + s, 1); barInit(wEmpty + s, 4 * L::NCWG); }
    barInit(wRes, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wRes, 65536);
    tma3(su(sWout), &p.mw, wRes, 0, 0); tma3(su(sWout) + 16384, &p.mw, wRes, 64, 0);
    tma3(su(sWg), &p.mwg, wRes, 0, 384); tma3(su(sWg) + 16384, &p.mwg, wRes, 64, 384);
  }
  __syncthreads();
  if (!p.prePair) { PDL_WAIT(); PDL_TRIGGER(); }

  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    if (warp == 0 && lane == 0) {
      for (int it = 0; it < nIter; ++it) {
        const int ps = it & 1;
        if (it >= 2) barWait(pEmpty + ps, ((it - 2) >> 1) & 1);
        const int pr = first + it * stride;
        barExpect(pFull + ps, L::NCWG * L::HTILE);
#pragma unroll
        for (int c = 0; c < L::NCWG; ++c) {
          const int t = min(2 * pr + c, p.tiles - 1);
          const uint32_t dst = su(sP) + (uint32_t)((ps * L::NCWG + c) * L::HTILE);
          bool isEdge = false;
          int ar = 0, b0 = 0;
          if constexpr (EDGE) {
            if (t >= p.bodyTiles) {
              isEdge = true;
              const int et = t - p.bodyTiles;
              if (p.ec == 1) { ar = et * p.er; b0 = p.tilesRow * 64; }
              else { const int eg = et / 3; ar = eg * 4; b0 = p.tilesRow * 64 + (et - eg * 3) * 16; }
            }
            else { ar = t / p.tilesRow; b0 = (t % p.tilesRow) * 64; }
          } else {
            ar = t / p.tilesRow; b0 = (t % p.tilesRow) * 64;
          }
          if constexpr (EDGE) {
            if (isEdge) {
              if (p.tr) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                  if (r >= p.er) break;
#pragma unroll
                  for (int sl = 0; sl < 2; ++sl)
                    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                                 :: "r"(dst + sl * 8192 + r * (p.er == 2 ? 4096 : 2048)), "l"(&p.mpEdge), "r"(su(pFull + ps)), "r"(64 * sl), "r"(p.a0 + ar + r), "r"(b0) : "memory");
                }
              } else {
#pragma unroll
                for (int sl = 0; sl < 2; ++sl)
                  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                               :: "r"(dst + sl * 8192), "l"(&p.mpEdge), "r"(su(pFull + ps)), "r"(64 * sl), "r"(b0), "r"(p.a0 + ar) : "memory");
              }
              continue;
            }
          }
#pragma unroll
          for (int sl = 0; sl < 2; ++sl)
            asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                         :: "r"(dst + sl * 8192), "l"(&p.mp), "r"(su(pFull + ps)), "r"(64 * sl), "r"(p.tr ? p.a0 + ar : b0), "r"(p.tr ? b0 : p.a0 + ar) : "memory");
        }
      }
    } else if (warp == 1) {
      if (p.prePair) { PDL_WAIT(); PDL_TRIGGER(); }
      if (lane == 0) {
      const uint64_t xPol = goutL2Pol(p.xProp);
      for (int it = 0; it < nIter; ++it) {
        if (it > 0) barWait(xEmpty, (it - 1) & 1);
        const int pr = first + it * stride;
        barExpect(xFull, L::NCWG * L::HTILE);
#pragma unroll
        for (int c = 0; c < L::NCWG; ++c) {
          const int t = min(2 * pr + c, p.tiles - 1);
          const uint32_t dst = su(sX) + (uint32_t)(c * L::HTILE);
          if constexpr (EDGE) {
            if (t >= p.bodyTiles) {
              const int et = t - p.bodyTiles;
              const int ar = (p.ec == 1) ? (et * p.er) : ((et / 3) * 4);
              const int b0 = p.tilesRow * 64 + ((p.ec == 1) ? 0 : ((et % 3) * 16));
#pragma unroll
              for (int sl = 0; sl < 2; ++sl)
                tma3LoadHint(dst + sl * 8192, &p.mxEdge, xFull, 64 * sl, b0, ar, xPol);
              continue;
            }
          }
          const int ar = t / p.tilesRow, b0 = (t % p.tilesRow) * 64;
          tma3LoadHint(dst, &p.mx, xFull, 0, ar * p.n + b0, 0, xPol);
          tma3LoadHint(dst + 8192, &p.mx, xFull, 64, ar * p.n + b0, 0, xPol);
        }
      }
      }
    } else if (warp == 2 && lane == 0) {
      constexpr int NHW = E8 ? NHC / 2 : NHC;              // (E8: two hidden slices a step - 128 wide)
      const uint32_t total = (uint32_t)nIter * NHW * PER;
      for (uint32_t w = 0; w < total; ++w) {
        const int s = w % L::NSLOT; const uint32_t u = w / L::NSLOT;
        if (u > 0) barWait(wEmpty + s, (u - 1) & 1);
        const int j = (w / PER) % NHW, h = w % PER;
        const uint32_t dst = su(sW) + s * 16384;
        if constexpr (E8) {
          barExpect(wFull + s, 16384);
          if (h < PER - 1) tma3(dst, &p.m1e, wFull + s, 0, h * tr90::I + 128 * j);
          else tma3(dst, &p.m2e, wFull + s, 0, 128 * j);
          continue;
        }
        if constexpr (WPACK) {
          barExpect(wFull + s, 16384);
          tma3(dst, &p.m1, wFull + s, 0, (int)(w % 24u) * 128);
          continue;
        }
        barExpect(wFull + s, 16384);
        if (h < PER - 1) {
          tma3(dst, &p.m1, wFull + s, 0, h * tr90::I + tr90::BH * j);
          tma3(dst + 8192, &p.m1, wFull + s, 64, h * tr90::I + tr90::BH * j);
        } else {
          tma3(dst, &p.m2, wFull + s, tr90::BH * j, 0);
        }
      }
    }
    __syncwarp();
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 240;\n" ::: "memory");
  const int cw = wg - 1, wiw = warp & 3, g = lane >> 2, q = lane & 3;
  const uint32_t rl = 16 * wiw + g;
  uint8_t* sXw = sX + cw * L::HTILE;
  const uint64_t dw = desc(su(sWout)), dwg = desc(su(sWg));
  const uint32_t sWu = su(sW);
  const bool elect = wiw == 0 && lane == 0;

  const uint64_t pOutPol = goutPairOutPol(p.pOutProp, p.pOutFrac);
  barWait(wRes, 0);
  uint32_t w = 0;
  GT_CLK_DECL;
  for (int it = 0; it < nIter; ++it) {
    GT_CLK_START;
    const int ps = it & 1, pr = first + it * stride, tIdx = 2 * pr + cw;
    const bool valid = tIdx < p.tiles;
    const int tUse = valid ? tIdx : (p.tiles - 1);
    bool isEdge = false;
    int ar = 0, b0 = 0;
    if constexpr (EDGE) {
      if (tUse >= p.bodyTiles) {
        isEdge = true;
        const int et = tUse - p.bodyTiles;
        if (p.ec == 1) { ar = et * p.er; b0 = p.tilesRow * 64; }
        else { const int eg = et / 3; ar = eg * 4; b0 = p.tilesRow * 64 + (et - eg * 3) * 16; }
      }
      else { ar = tUse / p.tilesRow; b0 = (tUse % p.tilesRow) * 64; }
    } else {
      ar = tUse / p.tilesRow; b0 = (tUse % p.tilesRow) * 64;
    }
    uint8_t* sPw = sP + (ps * L::NCWG + cw) * L::HTILE;

    barWait(pFull + ps, (it >> 1) & 1);
    GT_CLK_MARK(0);
    if (it > 0 && elect) {
      asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      barArrive(pEmpty + (ps ^ 1));
    }

    // ---- Phase 1a: LN(pair) -> gate = LN(pair) @ Wg
    uint32_t af[8][4];
    uint32_t x0[16], x1[16];
    uint32_t y0[16], y1[16];
    if constexpr (GT_ALU) {
      // (one pass: the sums and the squares together, the normalise as two FMAs)
      float s0 = 0.f, s1 = 0.f, q0 = 0.f, q1 = 0.f;
      if constexpr (OPT) {
        ldTile128(x0, x1, su(sPw), wiw, lane);
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const float a = bflo(x0[nb]), b = bfhi(x0[nb]), c = bflo(x1[nb]), d = bfhi(x1[nb]);
          s0 += a + b; s1 += c + d;
          q0 = fmaf(a, a, q0); q0 = fmaf(b, b, q0); q1 = fmaf(c, c, q1); q1 = fmaf(d, d, q1);
        }
      } else {
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const uint32_t* r0 = reinterpret_cast<const uint32_t*>(sPw + (nb >> 3) * 8192 + swz(rl, (uint32_t)((nb & 7) * 16)) + 4 * q);
          x0[nb] = r0[0]; x1[nb] = r0[8 * 128 / 4];
          const float a = bflo(x0[nb]), b = bfhi(x0[nb]), c = bflo(x1[nb]), d = bfhi(x1[nb]);
          s0 += a + b; s1 += c + d;
          q0 = fmaf(a, a, q0); q0 = fmaf(b, b, q0); q1 = fmaf(c, c, q1); q1 = fmaf(d, d, q1);
        }
      }
      s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
      q0 += __shfl_xor_sync(0xffffffffu, q0, 1); q0 += __shfl_xor_sync(0xffffffffu, q0, 2);
      q1 += __shfl_xor_sync(0xffffffffu, q1, 1); q1 += __shfl_xor_sync(0xffffffffu, q1, 2);
      const float m0 = s0 * (1.f / gout90::C), m1 = s1 * (1.f / gout90::C);
      const float i0 = rsqrtf(fmaxf(fmaf(q0, 1.f / gout90::C, -m0 * m0), 0.f) + p.eps), i1 = rsqrtf(fmaxf(fmaf(q1, 1.f / gout90::C, -m1 * m1), 0.f) + p.eps);
      const float n0 = -m0 * i0, n1 = -m1 * i1;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float2 gm = *reinterpret_cast<const float2*>(sGmG + 8 * nb + 2 * q), bt = *reinterpret_cast<const float2*>(sBtG + 8 * nb + 2 * q);
        af[nb >> 1][(nb & 1) * 2] = packH(fmaf(fmaf(bflo(x0[nb]), i0, n0), gm.x, bt.x), fmaf(fmaf(bfhi(x0[nb]), i0, n0), gm.y, bt.y));
        af[nb >> 1][(nb & 1) * 2 + 1] = packH(fmaf(fmaf(bflo(x1[nb]), i1, n1), gm.x, bt.x), fmaf(fmaf(bfhi(x1[nb]), i1, n1), gm.y, bt.y));
      }
    } else {
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const uint32_t* r0 = reinterpret_cast<const uint32_t*>(sPw + (nb >> 3) * 8192 + swz(rl, (uint32_t)((nb & 7) * 16)) + 4 * q);
        x0[nb] = r0[0]; x1[nb] = r0[8 * 128 / 4];
        s0 += bflo(x0[nb]) + bfhi(x0[nb]); s1 += bflo(x1[nb]) + bfhi(x1[nb]);
      }
      s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
      const float m0 = s0 * (1.f / gout90::C), m1 = s1 * (1.f / gout90::C);
      float v0 = 0.f, v1 = 0.f;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float a = bflo(x0[nb]) - m0, b = bfhi(x0[nb]) - m0, c = bflo(x1[nb]) - m1, d = bfhi(x1[nb]) - m1;
        v0 = fmaf(a, a, v0); v0 = fmaf(b, b, v0); v1 = fmaf(c, c, v1); v1 = fmaf(d, d, v1);
      }
      v0 += __shfl_xor_sync(0xffffffffu, v0, 1); v0 += __shfl_xor_sync(0xffffffffu, v0, 2);
      v1 += __shfl_xor_sync(0xffffffffu, v1, 1); v1 += __shfl_xor_sync(0xffffffffu, v1, 2);
      const float i0 = rsqrtf(v0 * (1.f / gout90::C) + p.eps), i1 = rsqrtf(v1 * (1.f / gout90::C) + p.eps);
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float2 gm = *reinterpret_cast<const float2*>(sGmG + 8 * nb + 2 * q), bt = *reinterpret_cast<const float2*>(sBtG + 8 * nb + 2 * q);
        af[nb >> 1][(nb & 1) * 2] = packH(fmaf((bflo(x0[nb]) - m0) * i0, gm.x, bt.x), fmaf((bfhi(x0[nb]) - m0) * i0, gm.y, bt.y));
        af[nb >> 1][(nb & 1) * 2 + 1] = packH(fmaf((bflo(x1[nb]) - m1) * i1, gm.x, bt.x), fmaf((bfhi(x1[nb]) - m1) * i1, gm.y, bt.y));
      }
    }
    float acc[64];
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    wgFence();
    {
      const uint32_t lo = (uint32_t)dwg, hi = (uint32_t)(dwg >> 32);
      mmaRS0<0>(acc, af[0], lo, hi); mmaRS<32>(acc, af[1], lo, hi); mmaRS<64>(acc, af[2], lo, hi); mmaRS<96>(acc, af[3], lo, hi);
      mmaRS<16384>(acc, af[4], lo, hi); mmaRS<16384 + 32>(acc, af[5], lo, hi); mmaRS<16384 + 64>(acc, af[6], lo, hi); mmaRS<16384 + 96>(acc, af[7], lo, hi);
    }
    wgCommit();
#if GT_XE
    // (astra e32a628: the gathered tile read while the gate product runs, and released before the wait - the next tile's TMA
    // starts under the sigmoids)
    barWait(xFull, it & 1);
    uint32_t px[16], py[16];
    if constexpr (OPT) {
      ldTile128(px, py, su(sXw), wiw, lane);
    } else {
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const uint32_t* r0 = reinterpret_cast<const uint32_t*>(sXw + (nb >> 3) * 8192 + swz(rl, (uint32_t)((nb & 7) * 16)) + 4 * q);
        px[nb] = r0[0]; py[nb] = r0[8 * 128 / 4];
      }
    }
    if constexpr (!OPT) {
      __syncwarp();
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(xEmpty);
    }
#endif
    wgWait0();
    fenceF(acc);
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);

    GT_CLK_MARK(1);
    // ---- Phase 1b: gate sX into af[8][4], release xEmpty immediately, mmaRS with Wout
#if !GT_XE
    barWait(xFull, it & 1);
#endif
    auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
    if constexpr (GT_ALU && !BIASED) {
      // (the gate in f16x2: a * sigmoid(v) = h + h * tanh(v / 2), h = a / 2)
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const uint32_t* r0 = reinterpret_cast<const uint32_t*>(sXw + (nb >> 3) * 8192 + swz(rl, (uint32_t)((nb & 7) * 16)) + 4 * q);
        uint32_t v0, v1;
        if constexpr (OPT && !RELU) {
          v0 = packH(0.5f * acc[4 * nb], 0.5f * acc[4 * nb + 1]);
          v1 = packH(0.5f * acc[4 * nb + 2], 0.5f * acc[4 * nb + 3]);
        } else {
          float2 qh = p.qb ? __ldg(reinterpret_cast<const float2*>(p.qb + 384 + 8 * nb + 2 * q)) : make_float2(0.f, 0.f);
          qh.x *= 0.5f; qh.y *= 0.5f;
          v0 = packH(fmaf(0.5f, acc[4 * nb], qh.x), fmaf(0.5f, acc[4 * nb + 1], qh.y));
          v1 = packH(fmaf(0.5f, acc[4 * nb + 2], qh.x), fmaf(0.5f, acc[4 * nb + 3], qh.y));
        }
        uint32_t t0, t1;
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t0) : "r"(v0));
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t1) : "r"(v1));
        const __half2 hh = __float2half2_rn(0.5f);
#if GT_XE
        (void)r0;
        const __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&px[nb]), hh), h1 = __hmul2(*reinterpret_cast<const __half2*>(&py[nb]), hh);
#else
        const __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(r0), hh), h1 = __hmul2(*reinterpret_cast<const __half2*>(r0 + 8 * 128 / 4), hh);
#endif
        const __half2 g0 = __hfma2(h0, *reinterpret_cast<const __half2*>(&t0), h0), g1 = __hfma2(h1, *reinterpret_cast<const __half2*>(&t1), h1);
        af[nb >> 1][(nb & 1) * 2] = *reinterpret_cast<const uint32_t*>(&g0);
        af[nb >> 1][(nb & 1) * 2 + 1] = *reinterpret_cast<const uint32_t*>(&g1);
      }
    } else {
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      const float2 qb = p.qb ? __ldg(reinterpret_cast<const float2*>(p.qb + 384 + 8 * nb + 2 * q)) : make_float2(0.f, 0.f);
      const uint32_t* r0 = reinterpret_cast<const uint32_t*>(sXw + (nb >> 3) * 8192 + swz(rl, (uint32_t)((nb & 7) * 16)) + 4 * q);
#if GT_XE
      (void)r0;
      const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&px[nb]));
      const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&py[nb]));
#else
      const float2 a = __half22float2(*reinterpret_cast<const __half2*>(r0));
      const float2 b = __half22float2(*reinterpret_cast<const __half2*>(r0 + 8 * 128 / 4));
#endif
      af[nb >> 1][(nb & 1) * 2] = packH(a.x * sg(acc[4 * nb] + qb.x), a.y * sg(acc[4 * nb + 1] + qb.y));
      af[nb >> 1][(nb & 1) * 2 + 1] = packH(b.x * sg(acc[4 * nb + 2] + qb.x), b.y * sg(acc[4 * nb + 3] + qb.y));
    }
    }
#if !GT_XE
    __syncwarp();
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(xEmpty);
#endif
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    wgFence();
    {
      const uint32_t lo = (uint32_t)dw, hi = (uint32_t)(dw >> 32);
      mmaRS0<0>(acc, af[0], lo, hi); mmaRS<32>(acc, af[1], lo, hi); mmaRS<64>(acc, af[2], lo, hi); mmaRS<96>(acc, af[3], lo, hi);
      mmaRS<16384>(acc, af[4], lo, hi); mmaRS<16384 + 32>(acc, af[5], lo, hi); mmaRS<16384 + 64>(acc, af[6], lo, hi); mmaRS<16384 + 96>(acc, af[7], lo, hi);
    }
    wgCommit();
#if GT_XE
    if constexpr (OPT) {
      __syncwarp();
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(xEmpty);
    }
#endif
    wgWait0();
    fenceF(acc);
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);

    if constexpr (BIASED && OPT && ((E8 && GT_ALU) || (!E8 && !RELU))) {
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const int c = 8 * nb + 2 * q;
        acc[4 * nb] = gridbias90::add(acc[4 * nb], p.outBias, c);
        acc[4 * nb + 1] = gridbias90::add(acc[4 * nb + 1], p.outBias, c + 1);
        acc[4 * nb + 2] = gridbias90::add(acc[4 * nb + 2], p.outBias, c);
        acc[4 * nb + 3] = gridbias90::add(acc[4 * nb + 3], p.outBias, c + 1);
      }
    }
    GT_CLK_MARK(2);
    // ---- Fused residual into sP + quad-lane LN2 straight into af[8][4] registers (zero sX writes, zero barSync!)
    uint32_t af8[4][4] = {};
    {
      float s0 = 0.f, s1 = 0.f, q0 = 0.f, q1 = 0.f;
      if constexpr (OPT && E8 && GT_ALU) {
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const uint32_t v0 = packB(bflo(x0[nb]) + acc[4 * nb],     bfhi(x0[nb]) + acc[4 * nb + 1]);
          const uint32_t v1 = packB(bflo(x1[nb]) + acc[4 * nb + 2], bfhi(x1[nb]) + acc[4 * nb + 3]);
          y0[nb] = v0; y1[nb] = v1;
          s0 += bflo(v0) + bfhi(v0); s1 += bflo(v1) + bfhi(v1);
          q0 = fmaf(bflo(v0), bflo(v0), q0); q0 = fmaf(bfhi(v0), bfhi(v0), q0);
          q1 = fmaf(bflo(v1), bflo(v1), q1); q1 = fmaf(bfhi(v1), bfhi(v1), q1);
        }
      } else if constexpr (OPT && !E8 && !RELU) {
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const uint32_t v0 = packB(bflo(x0[nb]) + acc[4 * nb],     bfhi(x0[nb]) + acc[4 * nb + 1]);
          const uint32_t v1 = packB(bflo(x1[nb]) + acc[4 * nb + 2], bfhi(x1[nb]) + acc[4 * nb + 3]);
          y0[nb] = v0; y1[nb] = v1;
          s0 += bflo(v0) + bfhi(v0); s1 += bflo(v1) + bfhi(v1);
          if constexpr (GT_ALU) {
            q0 = fmaf(bflo(v0), bflo(v0), q0); q0 = fmaf(bfhi(v0), bfhi(v0), q0);
            q1 = fmaf(bflo(v1), bflo(v1), q1); q1 = fmaf(bfhi(v1), bfhi(v1), q1);
          }
        }
        stTile128(su(sPw), y0, y1, wiw, lane);
      } else {
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const float2 b = p.ob ? __ldg(reinterpret_cast<const float2*>(p.ob + 8 * nb + 2 * q)) : make_float2(0.f, 0.f);
          uint32_t* r0 = reinterpret_cast<uint32_t*>(sPw + (nb >> 3) * 8192 + swz(rl, (uint32_t)((nb & 7) * 16)) + 4 * q);
          uint32_t* r1 = r0 + 8 * 128 / 4;
          const uint32_t rx0 = *r0, rx1 = *r1;
          const uint32_t v0 = packB(bflo(rx0) + (acc[4 * nb] + b.x), bfhi(rx0) + (acc[4 * nb + 1] + b.y));
          const uint32_t v1 = packB(bflo(rx1) + (acc[4 * nb + 2] + b.x), bfhi(rx1) + (acc[4 * nb + 3] + b.y));
          *r0 = v0; *r1 = v1;
          y0[nb] = v0; y1[nb] = v1;
          s0 += bflo(v0) + bfhi(v0); s1 += bflo(v1) + bfhi(v1);
          if constexpr (GT_ALU) {
            q0 = fmaf(bflo(v0), bflo(v0), q0); q0 = fmaf(bfhi(v0), bfhi(v0), q0);
            q1 = fmaf(bflo(v1), bflo(v1), q1); q1 = fmaf(bfhi(v1), bfhi(v1), q1);
          }
        }
      }
      s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
      const float m0 = s0 * (1.f / gout90::C), m1 = s1 * (1.f / gout90::C);
      if constexpr (GT_ALU) {
        q0 += __shfl_xor_sync(0xffffffffu, q0, 1); q0 += __shfl_xor_sync(0xffffffffu, q0, 2);
        q1 += __shfl_xor_sync(0xffffffffu, q1, 1); q1 += __shfl_xor_sync(0xffffffffu, q1, 2);
        const float i0 = rsqrtf(fmaxf(fmaf(q0, 1.f / gout90::C, -m0 * m0), 0.f) + p.eps), i1 = rsqrtf(fmaxf(fmaf(q1, 1.f / gout90::C, -m1 * m1), 0.f) + p.eps);
        const float n0 = FOLD ? fmaf(-m0, i0, 0.25f) : (-m0 * i0), n1 = FOLD ? fmaf(-m1, i1, 0.25f) : (-m1 * i1);
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          float a0, a1, c0, c1;
          if constexpr (FOLD) {
            a0 = fmaf(bflo(y0[nb]), i0, n0); a1 = fmaf(bfhi(y0[nb]), i0, n0);
            c0 = fmaf(bflo(y1[nb]), i1, n1); c1 = fmaf(bfhi(y1[nb]), i1, n1);
          } else {
            const float2 gm = *reinterpret_cast<const float2*>(sGmT + 8 * nb + 2 * q), bt = *reinterpret_cast<const float2*>(sBtT + 8 * nb + 2 * q);
            a0 = fmaf(fmaf(bflo(y0[nb]), i0, n0), gm.x, bt.x); a1 = fmaf(fmaf(bfhi(y0[nb]), i0, n0), gm.y, bt.y);
            c0 = fmaf(fmaf(bflo(y1[nb]), i1, n1), gm.x, bt.x); c1 = fmaf(fmaf(bfhi(y1[nb]), i1, n1), gm.y, bt.y);
          }
          if constexpr (E8) {
            const int st = nb >> 2, hh = (nb >> 1) & 1, sh = 16 * (nb & 1);
            af8[st][2 * hh] |= e8x2(a0, a1) << sh;
            af8[st][2 * hh + 1] |= e8x2(c0, c1) << sh;
          } else {
            af[nb >> 1][(nb & 1) * 2] = packH(a0, a1);
            af[nb >> 1][(nb & 1) * 2 + 1] = packH(c0, c1);
          }
        }
      } else {
      float v0 = 0.f, v1 = 0.f;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float a = bflo(y0[nb]) - m0, b = bfhi(y0[nb]) - m0, c = bflo(y1[nb]) - m1, d = bfhi(y1[nb]) - m1;
        v0 = fmaf(a, a, v0); v0 = fmaf(b, b, v0); v1 = fmaf(c, c, v1); v1 = fmaf(d, d, v1);
      }
      v0 += __shfl_xor_sync(0xffffffffu, v0, 1); v0 += __shfl_xor_sync(0xffffffffu, v0, 2);
      v1 += __shfl_xor_sync(0xffffffffu, v1, 1); v1 += __shfl_xor_sync(0xffffffffu, v1, 2);
      const float i0 = rsqrtf(v0 * (1.f / gout90::C) + p.eps), i1 = rsqrtf(v1 * (1.f / gout90::C) + p.eps);
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float2 gm = *reinterpret_cast<const float2*>(sGmT + 8 * nb + 2 * q), bt = *reinterpret_cast<const float2*>(sBtT + 8 * nb + 2 * q);
        if constexpr (E8) {
          const int st = nb >> 2, hh = (nb >> 1) & 1, sh = 16 * (nb & 1);
          af8[st][2 * hh] |= e8x2(16.f * fmaf((bflo(y0[nb]) - m0) * i0, gm.x, bt.x), 16.f * fmaf((bfhi(y0[nb]) - m0) * i0, gm.y, bt.y)) << sh;
          af8[st][2 * hh + 1] |= e8x2(16.f * fmaf((bflo(y1[nb]) - m1) * i1, gm.x, bt.x), 16.f * fmaf((bfhi(y1[nb]) - m1) * i1, gm.y, bt.y)) << sh;
        } else {
        af[nb >> 1][(nb & 1) * 2] = packH(fmaf((bflo(y0[nb]) - m0) * i0, gm.x, bt.x), fmaf((bfhi(y0[nb]) - m0) * i0, gm.y, bt.y));
        af[nb >> 1][(nb & 1) * 2 + 1] = packH(fmaf((bflo(y1[nb]) - m1) * i1, gm.x, bt.x), fmaf((bfhi(y1[nb]) - m1) * i1, gm.y, bt.y));
        }
      }
      }
    }

    GT_CLK_MARK(3);
    // ---- Phase 2: pairTransition off register A (af[8][4])
    float a[32], b[32];
    fenceF(acc);
    if constexpr (!E8) {                // (E8 never reads af again: fenced here and after the transition it held 32 dead
#pragma unroll                          // registers live through it - ptxas C7512, the wgmma chains serialised)
      for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    }
    if constexpr (E8) {
      static_assert(!RELU, "the e4m3 transition is the SwiGLU form's");
      // Two hidden slices a step (128 wide): W1's halves are m64n128k32 chains off the LayerNormed pair's e4m3 registers,
      // the gated activation goes back to e4m3 registers at x4, W2 is one m64n128k32 chain over 128 hidden - four steps a
      // tile where the f16 form takes eight, every weight stage a full 16 KB
      const float hinv1 = 0.5f * p.inv1, hsi1 = 2.f * p.inv1 * p.inv1;
      const float inv1Eff = HACC_W2 ? (16.f * p.inv1 / t16) : p.inv1;
      const __half2 hInvH = __float2half2_rn(0.5f * inv1Eff);
      const __half2 uInvH = __float2half2_rn(4.0f * inv1Eff);
      const uint32_t hInvU = *reinterpret_cast<const uint32_t*>(&hInvH);
      const uint32_t uInvU = *reinterpret_cast<const uint32_t*>(&uInvH);
#if defined(KB_ABL) && KB_ABL == 8
      if (valid) { int c = 0; for (int e = 0; e < 4; ++e) for (int k = 0; k < 4; ++k) c += gtCeil(af8[e][k]); atomicAdd(&GT_SAT[0], 64ull); atomicAdd(&GT_SAT[1], (unsigned long long)c); }
#endif
#pragma unroll
      for (int e = 0; e < 4; ++e) fenceR4(af8[e]);
      constexpr bool SPLIT_W2 = GT_HALF && EDGE;
      uint32_t hf8[SPLIT_W2 ? 2 : 4][4];
      uint32_t w1Peak[2] = {};
#pragma unroll 1
      for (int j = 0; GT_HALF && j < NHC / 2; ++j, w += 3) {
        // (GT_HALF: each 128-wide hidden step as two 64-wide halves, m64n64k32 - a2/b2 at 32 registers each, so the step's
        // live set fits under setmaxnreg's 240; on the EDGE specialization, split W2 overlaps W2_lo behind half(1)'s W1 + tanh)
        const int s1 = w % L::NSLOT, s2 = (w + 1) % L::NSLOT, s3 = (w + 2) % L::NSLOT;
        barWait(wFull + s1, (w / L::NSLOT) & 1);
        barWait(wFull + s2, ((w + 1) / L::NSLOT) & 1);
        const uint64_t d1 = desc(sWu + s1 * 16384), d2 = desc(sWu + s2 * 16384), d3 = desc(sWu + s3 * 16384);
        const uint32_t lo1 = (uint32_t)d1, hi1 = (uint32_t)(d1 >> 32), lo2 = (uint32_t)d2, hi2 = (uint32_t)(d2 >> 32);
        const uint32_t lo3 = (uint32_t)d3, hi3 = (uint32_t)(d3 >> 32);
        auto half = [&](auto HF) {
          constexpr int H = decltype(HF)::value, O = H * 8192;
          if constexpr (HACC_W2) {
            uint32_t a2[16], b2[16];
            if constexpr (GT_PP) {
              if (cw || j || H) asm volatile("barrier.cta.sync %0, 256;\n" :: "r"(3 + cw) : "memory");
            }
            wgFence();
            mma64e8hz<O>(a2, af8[0], lo1, hi1); mma64e8h<O + 32>(a2, af8[1], lo1, hi1); mma64e8h<O + 64>(a2, af8[2], lo1, hi1); mma64e8h<O + 96>(a2, af8[3], lo1, hi1);
            wgCommit();
            wgFence();
            mma64e8hz<O>(b2, af8[0], lo2, hi2); mma64e8h<O + 32>(b2, af8[1], lo2, hi2); mma64e8h<O + 64>(b2, af8[2], lo2, hi2); mma64e8h<O + 96>(b2, af8[3], lo2, hi2);
            wgCommit();
            if constexpr (GT_PP) {
              if (!cw || j + 1 < NHC / 2 || H == 0) asm volatile("barrier.cta.arrive %0, 256;\n" :: "r"(4 - cw) : "memory");
            }
            wgWait1();
            fenceR16(a2);
            if constexpr (SPLIT_W2) {
              if (H == 1 || j > 0) { fenceR4(hf8[0]); fenceR4(hf8[1]); }
            }
            if constexpr (H == 0) { __syncwarp(); if (lane == 0 && j > 0) barArrive(wEmpty + (w - 1) % L::NSLOT); }
            if constexpr (OPT && H == 1) { __syncwarp(); if (lane == 0) barArrive(wEmpty + s1); }
#pragma unroll
            for (int e = 0; e < 16; ++e) {
              uint32_t hg, th;
              asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(hg) : "r"(a2[e]), "r"(hInvU));
              asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th) : "r"(hg));
              asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(a2[e]) : "r"(hg), "r"(th));
            }
            wgWait0();
            fenceR16(b2);
            if constexpr (H == 1) { __syncwarp(); if (lane == 0) { if constexpr (!OPT) barArrive(wEmpty + s1); barArrive(wEmpty + s2); } }
#pragma unroll
            for (int sl = 0; sl < 2; ++sl) {
              constexpr int dstSl = SPLIT_W2 ? 0 : (2 * H);
              uint32_t e8[8];
#pragma unroll
              for (int k = 0; k < 8; ++k) {
                const int idx = 8 * sl + k;
                uint32_t u4, pr;
                asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(u4) : "r"(b2[idx]), "r"(uInvU));
                asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(pr) : "r"(a2[idx]), "r"(u4));
                e8[k] = w1Pack(pr, w1Peak[k & 1]);
              }
              hf8[dstSl + sl][0] = e8[0] | (e8[2] << 16);
              hf8[dstSl + sl][1] = e8[1] | (e8[3] << 16);
              hf8[dstSl + sl][2] = e8[4] | (e8[6] << 16);
              hf8[dstSl + sl][3] = e8[5] | (e8[7] << 16);
            }
          } else {
          float a2[32], b2[32];
          if constexpr (GT_PP) {          // (group 0 opens each tile's first half unasked; every other turn waits for the other group)
            if (cw || j || H) asm volatile("barrier.cta.sync %0, 256;\n" :: "r"(3 + cw) : "memory");
          }
          wgFence();
          mma64e8z<O>(a2, af8[0], lo1, hi1); mma64e8<O + 32>(a2, af8[1], lo1, hi1); mma64e8<O + 64>(a2, af8[2], lo1, hi1); mma64e8<O + 96>(a2, af8[3], lo1, hi1);
          wgCommit();
          wgFence();
          mma64e8z<O>(b2, af8[0], lo2, hi2); mma64e8<O + 32>(b2, af8[1], lo2, hi2); mma64e8<O + 64>(b2, af8[2], lo2, hi2); mma64e8<O + 96>(b2, af8[3], lo2, hi2);
          wgCommit();
          if constexpr (GT_PP) {          // (group 1's last turn of the tile hands nothing on: both barriers empty for the next tile)
            if (!cw || j + 1 < NHC / 2 || H == 0) asm volatile("barrier.cta.arrive %0, 256;\n" :: "r"(4 - cw) : "memory");
          }
          wgWait1();
          fenceF(a2);
          if constexpr (SPLIT_W2) {
            if (H == 1 || j > 0) { fenceR4(hf8[0]); fenceR4(hf8[1]); }
          }
          if constexpr (H == 0) { __syncwarp(); if (lane == 0 && j > 0) barArrive(wEmpty + (w - 1) % L::NSLOT); }
          if constexpr (OPT && H == 1) { __syncwarp(); if (lane == 0) barArrive(wEmpty + s1); }
#pragma unroll
          for (int e = 0; e < 32; ++e) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(a2[e] * hinv1)); a2[e] = a2[e] * fmaf(hsi1, th, hsi1); }
          wgWait0();
          fenceF(b2);
          if constexpr (H == 1) { __syncwarp(); if (lane == 0) { if constexpr (!OPT) barArrive(wEmpty + s1); barArrive(wEmpty + s2); } }
#pragma unroll
          for (int sl = 0; sl < 2; ++sl) {
            constexpr int dstSl = SPLIT_W2 ? 0 : (2 * H);
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
              const int c0 = 4 * sl + 2 * hh, c1 = c0 + 1;
              hf8[dstSl + sl][2 * hh] = e8x2(a2[4 * c0 + 0] * b2[4 * c0 + 0], a2[4 * c0 + 1] * b2[4 * c0 + 1]) |
                                        (e8x2(a2[4 * c1 + 0] * b2[4 * c1 + 0], a2[4 * c1 + 1] * b2[4 * c1 + 1]) << 16);
              hf8[dstSl + sl][2 * hh + 1] = e8x2(a2[4 * c0 + 2] * b2[4 * c0 + 2], a2[4 * c0 + 3] * b2[4 * c0 + 3]) |
                                            (e8x2(a2[4 * c1 + 2] * b2[4 * c1 + 2], a2[4 * c1 + 3] * b2[4 * c1 + 3]) << 16);
            }
          }
          }
          if constexpr (SPLIT_W2) {
            fenceR4(hf8[0]); fenceR4(hf8[1]);
            if constexpr (H == 0) {
              barWait(wFull + s3, ((w + 2) / L::NSLOT) & 1);
              wgFence();
              downFirstE8<0>(acc, hf8[0], lo3, hi3, j); mma128e8<32, 1>(acc, hf8[1], lo3, hi3);
              wgCommit();
            } else {
              wgFence();
              mma128e8<64, 1>(acc, hf8[0], lo3, hi3); mma128e8<96, 1>(acc, hf8[1], lo3, hi3);
              wgCommit();
            }
          }
        };
        half(std::integral_constant<int, 0>{});
        half(std::integral_constant<int, 1>{});
        if constexpr (!SPLIT_W2) {
          barWait(wFull + s3, ((w + 2) / L::NSLOT) & 1);
          wgFence();
          downFirstE8<0>(acc, hf8[0], lo3, hi3, j); mma128e8<32, 1>(acc, hf8[1], lo3, hi3);
          mma128e8<64, 1>(acc, hf8[2], lo3, hi3); mma128e8<96, 1>(acc, hf8[3], lo3, hi3);
          wgCommit();
#pragma unroll
          for (int st = 0; st < 4; ++st) fenceR4(hf8[st]);
        }
      }
#pragma unroll 1
      for (int j = 0; !GT_HALF && j < NHC / 2; ++j, w += 3) {
        const int s1 = w % L::NSLOT, s2 = (w + 1) % L::NSLOT, s3 = (w + 2) % L::NSLOT;
        float a2[64], b2[64];
        barWait(wFull + s1, (w / L::NSLOT) & 1);
        wgFence();
        { const uint64_t d1 = desc(sWu + s1 * 16384); const uint32_t lo = (uint32_t)d1, hi = (uint32_t)(d1 >> 32);
          mma128e8<0, 0>(a2, af8[0], lo, hi); mma128e8<32, 1>(a2, af8[1], lo, hi); mma128e8<64, 1>(a2, af8[2], lo, hi); mma128e8<96, 1>(a2, af8[3], lo, hi); }
        wgCommit();
        wgWait1();                      // (the last step's down chain retired: its hf8 registers free before b2's 64 land)
        barWait(wFull + s2, ((w + 1) / L::NSLOT) & 1);
        wgFence();
        { const uint64_t d2 = desc(sWu + s2 * 16384); const uint32_t lo = (uint32_t)d2, hi = (uint32_t)(d2 >> 32);
          mma128e8<0, 0>(b2, af8[0], lo, hi); mma128e8<32, 1>(b2, af8[1], lo, hi); mma128e8<64, 1>(b2, af8[2], lo, hi); mma128e8<96, 1>(b2, af8[3], lo, hi); }
        wgCommit();
        wgWait1();
        fenceF(a2);
        __syncwarp();
        if (lane == 0) { barArrive(wEmpty + s1); if (j > 0) barArrive(wEmpty + (w - 1) % L::NSLOT); }
#pragma unroll
        for (int e = 0; e < 64; ++e) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(a2[e] * hinv1)); a2[e] = a2[e] * fmaf(hsi1, th, hsi1); }
        wgWait0();
        fenceF(b2);
        __syncwarp();
        if (lane == 0) barArrive(wEmpty + s2);
        uint32_t hf8[4][4];                                  // (the gated activation at x4, e4m3, in the fragment's order)
#pragma unroll
        for (int st = 0; st < 4; ++st) {
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int c0 = 4 * st + 2 * hh, c1 = c0 + 1;
            hf8[st][2 * hh] = e8x2(a2[4 * c0 + 0] * b2[4 * c0 + 0], a2[4 * c0 + 1] * b2[4 * c0 + 1]) |
                              (e8x2(a2[4 * c1 + 0] * b2[4 * c1 + 0], a2[4 * c1 + 1] * b2[4 * c1 + 1]) << 16);
            hf8[st][2 * hh + 1] = e8x2(a2[4 * c0 + 2] * b2[4 * c0 + 2], a2[4 * c0 + 3] * b2[4 * c0 + 3]) |
                                  (e8x2(a2[4 * c1 + 2] * b2[4 * c1 + 2], a2[4 * c1 + 3] * b2[4 * c1 + 3]) << 16);
          }
        }
#if defined(KB_ABL) && KB_ABL == 8
        if (valid) { int c = 0; for (int e = 0; e < 4; ++e) for (int k = 0; k < 4; ++k) c += gtCeil(hf8[e][k]); atomicAdd(&GT_SAT[2], 64ull); atomicAdd(&GT_SAT[3], (unsigned long long)c); }
#endif
        barWait(wFull + s3, ((w + 2) / L::NSLOT) & 1);
        wgFence();
        { const uint64_t d3 = desc(sWu + s3 * 16384); const uint32_t lo = (uint32_t)d3, hi = (uint32_t)(d3 >> 32);
          downFirstE8<0>(acc, hf8[0], lo, hi, j); mma128e8<32, 1>(acc, hf8[1], lo, hi); mma128e8<64, 1>(acc, hf8[2], lo, hi); mma128e8<96, 1>(acc, hf8[3], lo, hi); }
        wgCommit();
#pragma unroll
        for (int st = 0; st < 4; ++st) fenceR4(hf8[st]);
      }
      wgWait0();
      fenceF(acc);
      if constexpr (SPLIT_W2) { fenceR4(hf8[0]); fenceR4(hf8[1]); }
      if constexpr (GT_HALF && HACC_W2) {
        if (valid) w1Report(p, tIdx, w1Peak[0], w1Peak[1]);
      }
#pragma unroll
      for (int e = 0; e < 64; ++e) acc[e] *= p.inv2;
    } else if constexpr (RELU) {
#pragma unroll 1
      for (int j = 0; j < NHC; ++j, w += 2) {
        const int s1 = w % L::NSLOT, s2 = (w + 1) % L::NSLOT;
        barWait(wFull + s1, (w / L::NSLOT) & 1);
        wgFence();
        chainRS64(a, af, desc(sWu + s1 * 16384));
        wgCommit();
        wgWait0();
        fenceF(a);
        __syncwarp();
        if (lane == 0) { barArrive(wEmpty + s1); if (j > 0) barArrive(wEmpty + (w - 1) % L::NSLOT); }
        uint32_t hf[4][4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const int c0 = 2 * s, c1 = 2 * s + 1;
          const float2 u0 = __ldg(reinterpret_cast<const float2*>(p.b1 + tr90::BH * j + 8 * c0 + 2 * q));
          const float2 u1 = __ldg(reinterpret_cast<const float2*>(p.b1 + tr90::BH * j + 8 * c1 + 2 * q));
          hf[s][0] = packH(reluNan(a[4 * c0 + 0] + u0.x), reluNan(a[4 * c0 + 1] + u0.y));
          hf[s][1] = packH(reluNan(a[4 * c0 + 2] + u0.x), reluNan(a[4 * c0 + 3] + u0.y));
          hf[s][2] = packH(reluNan(a[4 * c1 + 0] + u1.x), reluNan(a[4 * c1 + 1] + u1.y));
          hf[s][3] = packH(reluNan(a[4 * c1 + 2] + u1.x), reluNan(a[4 * c1 + 3] + u1.y));
        }
        barWait(wFull + s2, ((w + 1) / L::NSLOT) & 1);
        wgFence();
        {
          const uint64_t d3 = desc(sWu + s2 * 16384);
          const uint32_t lo = (uint32_t)d3, hi = (uint32_t)(d3 >> 32);
          downFirst<0>(acc, hf[0], lo, hi, j); mmaRS<32>(acc, hf[1], lo, hi); mmaRS<64>(acc, hf[2], lo, hi); mmaRS<96>(acc, hf[3], lo, hi);
        }
        wgCommit();
#pragma unroll
        for (int s = 0; s < 4; ++s) fenceR4(hf[s]);
      }
    } else {
      const bool hacc = OPT && p.hacc;                // (the folds' arm only: the !OPT forms keep their f32 chains)
      if constexpr (HACC_W2) {
        if (hacc) {
          uint32_t accH[32];
          auto stepH = [&](int j, auto firstTag) {
            constexpr bool IS_FIRST = decltype(firstTag)::value;
            uint32_t ah[16], bh[16];
            const int s1 = w % L::NSLOT, s2 = (w + 1) % L::NSLOT, s3 = (w + 2) % L::NSLOT;
            barWait(wFull + s1, (w / L::NSLOT) & 1);
            if constexpr (GT_PP16 && !RELU) {
              if (cw || !IS_FIRST) asm volatile("barrier.cta.sync %0, 256;\n" :: "r"(3 + cw) : "memory");
            }
            wgFence();
            chainRS64h(ah, af, desc(sWu + s1 * 16384));
            wgCommit();
            if constexpr (OPT && !IS_FIRST) {
              wgWait1();
              __syncwarp();
              if (lane == 0) barArrive(wEmpty + (w - 1) % L::NSLOT);
            }
            barWait(wFull + s2, ((w + 1) / L::NSLOT) & 1);
            wgFence();
            chainRS64h(bh, af, desc(sWu + s2 * 16384));
            wgCommit();
            if constexpr (GT_PP16 && !RELU) {
              if (!cw || j + 1 < NHC) asm volatile("barrier.cta.arrive %0, 256;\n" :: "r"(4 - cw) : "memory");
            }
            wgWait1();
            fenceR16(ah);
            __syncwarp();
            if (lane == 0) { barArrive(wEmpty + s1); if constexpr (!OPT && !IS_FIRST) { barArrive(wEmpty + (w - 1) % L::NSLOT); } }
            uint32_t sh[16];
#pragma unroll
            for (int e = 0; e < 16; ++e) {
              uint32_t h, t;
              asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h) : "r"(ah[e]), "r"(0x38003800u));
              asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t) : "r"(h));
              asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(sh[e]) : "r"(h), "r"(t));
            }
            wgWait0();
            fenceR16(bh);
            __syncwarp();
            if (lane == 0) barArrive(wEmpty + s2);
            uint32_t hf[4][4];
#pragma unroll
            for (int s = 0; s < 4; ++s) {
#pragma unroll
              for (int r = 0; r < 4; ++r) {
                const int e2 = 2 * (2 * s + (r >> 1)) + (r & 1);
                asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(hf[s][r]) : "r"(sh[e2]), "r"(bh[e2]));
              }
            }
            barWait(wFull + s3, ((w + 2) / L::NSLOT) & 1);
            wgFence();
            {
              const uint64_t d3 = desc(sWu + s3 * 16384);
              const uint32_t lo = (uint32_t)d3, hi = (uint32_t)(d3 >> 32);
              if constexpr (IS_FIRST) { mmaRS128h0<0>(accH, hf[0], lo, hi); }
              else { mmaRS128h<0>(accH, hf[0], lo, hi); }
              mmaRS128h<32>(accH, hf[1], lo, hi); mmaRS128h<64>(accH, hf[2], lo, hi); mmaRS128h<96>(accH, hf[3], lo, hi);
            }
            wgCommit();
#pragma unroll
            for (int s = 0; s < 4; ++s) fenceR4(hf[s]);
            w += 3;
          };
          stepH(0, std::true_type{});
#pragma unroll 1
          for (int j = 1; j < NHC; ++j) stepH(j, std::false_type{});
          wgWait0();
          fenceR32(accH);
#pragma unroll
          for (int nb = 0; nb < 16; ++nb) {
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb]));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb + 1]));
            acc[4 * nb] = f0.x; acc[4 * nb + 1] = f0.y; acc[4 * nb + 2] = f1.x; acc[4 * nb + 3] = f1.y;
          }
        }
      } else {
#pragma unroll 1
      for (int j = 0; hacc && j < NHC; ++j, w += 3) {
        uint32_t ah[16], bh[16];
        const int s1 = w % L::NSLOT, s2 = (w + 1) % L::NSLOT, s3 = (w + 2) % L::NSLOT;
        barWait(wFull + s1, (w / L::NSLOT) & 1);
        if constexpr (GT_PP16 && !RELU) {
          if (cw || j) asm volatile("barrier.cta.sync %0, 256;\n" :: "r"(3 + cw) : "memory");
        }
        wgFence();
        chainRS64h(ah, af, desc(sWu + s1 * 16384));
        wgCommit();
        if constexpr (OPT) {
          if (j > 0) {
            wgWait1();
            __syncwarp();
            if (lane == 0) barArrive(wEmpty + (w - 1) % L::NSLOT);
          }
        }
        barWait(wFull + s2, ((w + 1) / L::NSLOT) & 1);
        wgFence();
        chainRS64h(bh, af, desc(sWu + s2 * 16384));
        wgCommit();
        if constexpr (GT_PP16 && !RELU) {
          if (!cw || j + 1 < NHC) asm volatile("barrier.cta.arrive %0, 256;\n" :: "r"(4 - cw) : "memory");
        }
        wgWait1();
        fenceR16(ah);
        __syncwarp();
        if (lane == 0) { barArrive(wEmpty + s1); if constexpr (!OPT) { if (j > 0) barArrive(wEmpty + (w - 1) % L::NSLOT); } }
        uint32_t sh[16];
#pragma unroll
        for (int e = 0; e < 16; ++e) {
          uint32_t h, t;
          asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h) : "r"(ah[e]), "r"(0x38003800u));
          asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t) : "r"(h));
          asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(sh[e]) : "r"(h), "r"(t));
        }
        wgWait0();
        fenceR16(bh);
        __syncwarp();
        if (lane == 0) barArrive(wEmpty + s2);
        uint32_t hf[4][4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            const int e2 = 2 * (2 * s + (r >> 1)) + (r & 1);
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(hf[s][r]) : "r"(sh[e2]), "r"(bh[e2]));
          }
        }
        barWait(wFull + s3, ((w + 2) / L::NSLOT) & 1);
        wgFence();
        {
          const uint64_t d3 = desc(sWu + s3 * 16384);
          const uint32_t lo = (uint32_t)d3, hi = (uint32_t)(d3 >> 32);
          downFirst<0>(acc, hf[0], lo, hi, j); mmaRS<32>(acc, hf[1], lo, hi); mmaRS<64>(acc, hf[2], lo, hi); mmaRS<96>(acc, hf[3], lo, hi);
        }
        wgCommit();
#pragma unroll
        for (int s = 0; s < 4; ++s) fenceR4(hf[s]);
      }
      }
#pragma unroll 1
      for (int j = 0; !hacc && j < NHC; ++j, w += 3) {
        const int s1 = w % L::NSLOT, s2 = (w + 1) % L::NSLOT, s3 = (w + 2) % L::NSLOT;
        barWait(wFull + s1, (w / L::NSLOT) & 1);
        if constexpr (GT_PP16 && !RELU) {   // (group 0 opens each tile unasked; group 1's last step hands nothing on)
          if (cw || j) asm volatile("barrier.cta.sync %0, 256;\n" :: "r"(3 + cw) : "memory");
        }
        wgFence();
        chainRS64(a, af, desc(sWu + s1 * 16384));
        wgCommit();
        if constexpr (OPT) {
          if (j > 0) {
            wgWait1();
            __syncwarp();
            if (lane == 0) barArrive(wEmpty + (w - 1) % L::NSLOT);
          }
        }
        barWait(wFull + s2, ((w + 1) / L::NSLOT) & 1);
        wgFence();
        chainRS64(b, af, desc(sWu + s2 * 16384));
        wgCommit();
        if constexpr (GT_PP16 && !RELU) {
          if (!cw || j + 1 < NHC) asm volatile("barrier.cta.arrive %0, 256;\n" :: "r"(4 - cw) : "memory");
        }
        wgWait1();
        fenceF(a);
        __syncwarp();
        if (lane == 0) { barArrive(wEmpty + s1); if constexpr (!OPT) { if (j > 0) barArrive(wEmpty + (w - 1) % L::NSLOT); } }
        float sl[32];
        uint32_t sh[16];
        if (OPT || p.pk) {
#pragma unroll
          for (int e = 0; e < 16; ++e) {
            uint32_t h = packH(0.5f * a[2 * e], 0.5f * a[2 * e + 1]), t;
            asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t) : "r"(h));
            asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(sh[e]) : "r"(h), "r"(t));
          }
        } else {
#pragma unroll
          for (int e = 0; e < 32; ++e) sl[e] = silu(a[e]);
        }
        wgWait0();
        fenceF(b);
        __syncwarp();
        if (lane == 0) barArrive(wEmpty + s2);
        uint32_t hf[4][4];
        if (OPT || p.pk) {
#pragma unroll
          for (int s = 0; s < 4; ++s) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
              const int e2 = 2 * (2 * s + (r >> 1)) + (r & 1);
              asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(hf[s][r]) : "r"(sh[e2]), "r"(packH(b[2 * e2], b[2 * e2 + 1])));
            }
          }
        } else {
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            const int c0 = 2 * s, c1 = 2 * s + 1;
            hf[s][0] = packH(sl[4 * c0 + 0] * b[4 * c0 + 0], sl[4 * c0 + 1] * b[4 * c0 + 1]);
            hf[s][1] = packH(sl[4 * c0 + 2] * b[4 * c0 + 2], sl[4 * c0 + 3] * b[4 * c0 + 3]);
            hf[s][2] = packH(sl[4 * c1 + 0] * b[4 * c1 + 0], sl[4 * c1 + 1] * b[4 * c1 + 1]);
            hf[s][3] = packH(sl[4 * c1 + 2] * b[4 * c1 + 2], sl[4 * c1 + 3] * b[4 * c1 + 3]);
          }
        }
        barWait(wFull + s3, ((w + 2) / L::NSLOT) & 1);
        wgFence();
        {
          const uint64_t d3 = desc(sWu + s3 * 16384);
          const uint32_t lo = (uint32_t)d3, hi = (uint32_t)(d3 >> 32);
          downFirst<0>(acc, hf[0], lo, hi, j); mmaRS<32>(acc, hf[1], lo, hi); mmaRS<64>(acc, hf[2], lo, hi); mmaRS<96>(acc, hf[3], lo, hi);
        }
        wgCommit();
#pragma unroll
        for (int s = 0; s < 4; ++s) fenceR4(hf[s]);
      }
    }
    wgWait0();
    fenceF(acc);
    if constexpr (!E8) {
#pragma unroll
      for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    }
    __syncwarp();
    if (lane == 0) barArrive(wEmpty + (w - 1) % L::NSLOT);
    GT_CLK_MARK(4);
    if constexpr (OPT && E8 && GT_ALU) {
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        y0[nb] = packB(bflo(y0[nb]) + acc[4 * nb],     bfhi(y0[nb]) + acc[4 * nb + 1]);
        y1[nb] = packB(bflo(y1[nb]) + acc[4 * nb + 2], bfhi(y1[nb]) + acc[4 * nb + 3]);
      }
      stTile128(su(sPw), y0, y1, wiw, lane);
    } else if constexpr (OPT && !E8 && !RELU) {
      uint32_t res0[16], res1[16];
      ldTile128(res0, res1, su(sPw), wiw, lane);
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        res0[nb] = packB(bflo(res0[nb]) + acc[4 * nb],     bfhi(res0[nb]) + acc[4 * nb + 1]);
        res1[nb] = packB(bflo(res1[nb]) + acc[4 * nb + 2], bfhi(res1[nb]) + acc[4 * nb + 3]);
      }
      stTile128(su(sPw), res0, res1, wiw, lane);
    } else {
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        uint32_t* r0 = reinterpret_cast<uint32_t*>(sPw + (nb >> 3) * 8192 + swz(rl, (uint32_t)((nb & 7) * 16)) + 4 * q);
        uint32_t* r1 = r0 + 8 * 128 / 4;
        const uint32_t rx0 = *r0, rx1 = *r1;
        float2 b2 = make_float2(0.f, 0.f);
        if constexpr (RELU) b2 = __ldg(reinterpret_cast<const float2*>(p.b2 + 8 * nb + 2 * q));
        *r0 = packB(bflo(rx0) + (acc[4 * nb] + b2.x), bfhi(rx0) + (acc[4 * nb + 1] + b2.y));
        *r1 = packB(bflo(rx1) + (acc[4 * nb + 2] + b2.x), bfhi(rx1) + (acc[4 * nb + 3] + b2.y));
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + cw);
    if (elect && valid) {
      if constexpr (EDGE) {
        if (isEdge) {
          if (p.tr) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
              if (r >= p.er) break;
#pragma unroll
              for (int sl = 0; sl < 2; ++sl)
                tma3StoreHint(&p.mpEdge, su(sPw) + sl * 8192 + r * (p.er == 2 ? 4096 : 2048), 64 * sl, p.a0 + ar + r, b0, pOutPol);
            }
          } else {
#pragma unroll
            for (int sl = 0; sl < 2; ++sl)
              tma3StoreHint(&p.mpEdge, su(sPw) + sl * 8192, 64 * sl, b0, p.a0 + ar, pOutPol);
          }
        } else {
#pragma unroll
          for (int sl = 0; sl < 2; ++sl)
            tma3StoreHint(&p.mp, su(sPw) + sl * 8192, 64 * sl, p.tr ? p.a0 + ar : b0, p.tr ? b0 : p.a0 + ar, pOutPol);
        }
      } else {
#pragma unroll
        for (int sl = 0; sl < 2; ++sl)
          tma3StoreHint(&p.mp, su(sPw) + sl * 8192, 64 * sl, p.tr ? p.a0 + ar : b0, p.tr ? b0 : p.a0 + ar, pOutPol);
      }
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
    GT_CLK_MARK(5);
  }
  if (elect) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
#else
  if (threadIdx.x == 0) __trap();
#endif
}
#else
;
#endif
// ---- goutTrans3K (claude, AF3_GT3=1): goutTrans90K's E8 + OPT + GT_ALU form on THREE consumer warpgroups. One weight pass
// serves 192 positions (261 tokens: 3 passes of the transition's weights instead of 5). Each consumer owns two 16 KB slabs: P (its
// pair tile, read for LayerNorm 1 and again for the residual, then released to the next tile's load, which runs under the whole
// transition) and XY (the gathered tile X, then the residual y through the transition, then the stored output). W1 runs in
// quarters (m64n32k32, 16 + 16 accumulators) with one W2 k32 step each, so no product phase holds the pair in registers and the
// consumers fit setmaxnreg 160 (512 threads, a producer warpgroup at 24). The products in goutTrans90K's order (byte-identical).
#if LF_GIN90
template <int OFF>
TR90_DEVI void mma32e8(float (&d)[16], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %20, %22;\nmov.b64 ds, {l, %21};\n"
    "wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, ds, 1, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
template <int OFF>
TR90_DEVI void mma32e8z(float (&d)[16], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %20, %22;\nmov.b64 ds, {l, %21};\n"
    "wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, ds, 0, 1, 1;\n}\n"
    : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
#endif
// (shared reads the compiler may not hoist out of the tile loop or above a wait)
TR90_DEVI uint32_t lds32(const uint32_t* p) {
  uint32_t v; asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(v) : "r"((uint32_t)__cvta_generic_to_shared(p)) : "memory"); return v;
}
TR90_DEVI float2 ldsF2(const float* p) {
  float2 v; asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];\n" : "=f"(v.x), "=f"(v.y) : "r"((uint32_t)__cvta_generic_to_shared(p)) : "memory");
  return v;
}
// (AB: W1 from m1p, a quarter's gate and up in ONE m64n64k32 chain - half the n32 instructions, whose floor is 13.5 ns
// against 18 for n64 - at the same 32 registers; the tanh no longer overlaps the up product)
template <typename PT, bool AB = false, bool W1H = false, bool GO_E8 = false, bool W2RES = false, bool X_E8 = false>
__global__ void __launch_bounds__(LayT3::NTHR, 1) goutTrans3K(const __grid_constant__ PT p)
#if LF_OWN(2)
{
#if LF_GIN90 && defined(__CUDA_ARCH_FEAT_SM90_ALL)
  static_assert(!W2RES || (GO_E8 && AB), "goutTrans3K W2RES requires GO_E8 && AB");
  static_assert(!X_E8 || (GO_E8 && AB), "goutTrans3K X_E8 requires GO_E8 && AB");
  using namespace tr90;
  using L = std::conditional_t<W2RES, LayT3W2, std::conditional_t<GO_E8, LayT3E8, LayT3>>;
  constexpr bool EDGE = std::is_base_of_v<ParamsTE, PT>;
  constexpr bool BIASED = gridbias90::biased<PT>;
  constexpr int NHW = (tr90::I / tr90::BH) / 2, PER = 3;     // (four 128-wide hidden steps a tile: W1 gate, W1 up, W2)
  static_assert(!W2RES || (NHW & 1) == 0, "goutTrans3K W2RES requires even NHW");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sWout = smem + L::WOUT_O;
  uint8_t* sWg = smem + L::WG_O;
  float* sGmG = reinterpret_cast<float*>(smem + L::F_O);
  float* sBtG = sGmG + gout90::C;
  float* sGmT = sBtG + gout90::C;
  float* sBtT = sGmT + gout90::C;
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t *xFull = bars, *pFull = bars + L::NCWG, *pEmpty = pFull + 1;
  uint64_t *wFull = pEmpty + 1, *wEmpty = wFull + L::NSLOT, *wRes = wEmpty + L::NSLOT;
  uint64_t *readyW2 = wRes + 1;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int stride = (int)gridDim.x, first = (int)blockIdx.x;
  // (warp C272 39a8d5b0's narrow last round: with the triples dealt block, block + grid, ... the last, partial round runs on SOME
  // blocks at full width while the others are done - 200 tokens: 650 tiles = 217 triples on 132 blocks. p.narrow: the tiles left after
  // the rounds every block can fill go to ALL blocks as one narrower last item (0 to 3 tiles), whose idle warpgroups keep the
  // barriers and skip the loads, products and store. The same tiles, each computed once by the same code: the same bytes)
  constexpr bool NARROW_OK = GO_E8 && AB && W1H && W2RES;
  const bool nar = NARROW_OK && p.narrow != 0;
  const int narFull = nar ? p.tiles / (L::NCWG * stride) : 0;                          // (rounds of full triples on every block)
  const int narRem = p.tiles - narFull * L::NCWG * stride, narBase = narRem / stride, narExtra = narRem - narBase * stride;
  const int narLast = narBase + (first < narExtra ? 1 : 0);                            // (tiles of this block's last item)
  const int narT0 = narFull * L::NCWG * stride + first * narBase + min(first, narExtra);
  const int nIter = nar ? narFull + (narLast > 0 ? 1 : 0)
                        : (first < p.pairs ? (p.pairs - first + stride - 1) / stride : 0);     // (p.pairs: triples of tiles here)
  // (the tile of item it, warpgroup c; valid = false: no tile - the last item of a block only)
  auto tileAt = [&](int it, int c, bool& valid) __attribute__((always_inline)) {
    int t;
    if (nar && it >= narFull) { t = narT0 + c; valid = c < narLast; }
    else { t = L::NCWG * (first + it * stride) + c; valid = t < p.tiles; }
    return min(t, p.tiles - 1);
  };

  const float actScT = W1H ? fminf(16.f, 8192.f * p.inv1) : 16.f;
#if LF_GRIDBIAS90_FAST
  // GO_E8 folds LN1 into Wg, leaving its two FP32 affine vectors unused.
  // The final 16 bytes follow ALL mbarriers (including readyW2 when enabled).
  // Cache presence there for GO_E8, or the two source pointers for explicit LN1.
  // Neither form keeps global bias pointers/null predicates live in consumers.
  constexpr int BIAS_META_O = L::SMEM - 16;
  static_assert(BIAS_META_O >= L::BAR_O + (L::NCWG + 2 + 2 * L::NSLOT + 1 + int(W2RES)) * 8,
                "grid bias metadata overlaps goutTrans3K barriers");
  uint8_t* sBiasMeta = smem + BIAS_META_O;
  if constexpr (BIASED) {
    if constexpr (GO_E8) {
      gridbias90::stage(sGmG, p.gateBias, tid);
      gridbias90::stage(sBtG, p.ob, tid);
      gridbias90::stageMask(reinterpret_cast<unsigned*>(sBiasMeta), p.gateBias, p.ob, tid);
    } else {
      gridbias90::stagePointers(reinterpret_cast<const float**>(sBiasMeta), p.gateBias, p.ob, tid);
    }
  }
#endif
  if (tid < gout90::C) {
    if constexpr (!GO_E8) { sGmG[tid] = p.gmG[tid]; sBtG[tid] = p.btG[tid]; }
    sGmT[tid] = actScT * p.gmT[tid]; sBtT[tid] = actScT * p.btT[tid];
  }
  if (tid == 0) {
    for (int c = 0; c < L::NCWG; ++c) barInit(xFull + c, 1);
    barInit(pFull, 1); barInit(pEmpty, 4 * L::NCWG);
    for (int s = 0; s < L::NSLOT; ++s) { barInit(wFull + s, 1); barInit(wEmpty + s, 4 * L::NCWG); }
    barInit(wRes, 1);
    if constexpr (W2RES) barInit(readyW2, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if constexpr (GO_E8) {
      barExpect(wRes, 32768);
      tma3(su(sWout), &p.mw, wRes, 0, 0);
      tma3(su(sWg), &p.mwg, wRes, 0, 0);
    } else {
      barExpect(wRes, 65536);
      tma3(su(sWout), &p.mw, wRes, 0, 0); tma3(su(sWout) + 16384, &p.mw, wRes, 64, 0);
      tma3(su(sWg), &p.mwg, wRes, 0, 384); tma3(su(sWg) + 16384, &p.mwg, wRes, 64, 384);
    }
  }
  __syncthreads();
  if (!p.prePair) { PDL_WAIT(); PDL_TRIGGER(); }

#ifndef LF_GOUT_RECIP
#define LF_GOUT_RECIP 1
#endif
  auto tileOf = [&](int t, bool& isEdge, int& ar, int& b0) {
    isEdge = false;
    if constexpr (EDGE) {
      if (t >= p.bodyTiles) {
        isEdge = true;
        const int et = t - p.bodyTiles;
        if (p.ec == 1) { ar = et * p.er; b0 = p.tilesRow * 64; }
        else { const int eg = et / 3; ar = eg * 4; b0 = p.tilesRow * 64 + (et - eg * 3) * 16; }
        return;
      }
    }
    if constexpr (LF_GOUT_RECIP != 0) {
      const uint32_t ut = (uint32_t)t, d = (uint32_t)p.tilesRow;
      const uint32_t q = ut / d;
      ar = (int)q; b0 = (int)(ut - q * d) * 64;
    } else {
      ar = t / p.tilesRow; b0 = (t % p.tilesRow) * 64;
    }
  };

  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    if (warp == 0 && lane == 0) {                       // the pair tiles: three a pass, once the previous three are read
      for (int it = 0; it < nIter; ++it) {
        if (it >= 1) barWait(pEmpty, (it - 1) & 1);
        bool pv[L::NCWG]; int pt[L::NCWG], nv = 0;
#pragma unroll
        for (int c = 0; c < L::NCWG; ++c) { pt[c] = tileAt(it, c, pv[c]); if (!nar) pv[c] = true; nv += pv[c] ? 1 : 0; }
        barExpect(pFull, nv * L::HTILE);               // (narrow: a warpgroup without a tile has no pair slab to fill)
#pragma unroll
        for (int c = 0; c < L::NCWG; ++c) {
          if (!pv[c]) continue;
          const int t = pt[c];
          const uint32_t dst = su(smem + L::P_O) + (uint32_t)(c * L::HTILE);
          bool isEdge; int ar = 0, b0 = 0;
          tileOf(t, isEdge, ar, b0);
          if constexpr (EDGE) {
            if (isEdge) {
              if (p.tr) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                  if (r >= p.er) break;
#pragma unroll
                  for (int sl = 0; sl < 2; ++sl)
                    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                                 :: "r"(dst + sl * 8192 + r * (p.er == 2 ? 4096 : 2048)), "l"(&p.mpEdge), "r"(su(pFull)), "r"(64 * sl), "r"(p.a0 + ar + r), "r"(b0) : "memory");
                }
              } else {
#pragma unroll
                for (int sl = 0; sl < 2; ++sl)
                  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                               :: "r"(dst + sl * 8192), "l"(&p.mpEdge), "r"(su(pFull)), "r"(64 * sl), "r"(b0), "r"(p.a0 + ar) : "memory");
              }
              continue;
            }
          }
#pragma unroll
          for (int sl = 0; sl < 2; ++sl)
            asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                         :: "r"(dst + sl * 8192), "l"(&p.mp), "r"(su(pFull)), "r"(64 * sl), "r"(p.tr ? p.a0 + ar : b0), "r"(p.tr ? b0 : p.a0 + ar) : "memory");
        }
      }
    } else if (warp == 1) {
      if (p.prePair) { PDL_WAIT(); PDL_TRIGGER(); }
    } else if (warp == 2 && lane == 0) {                // the transition's weights: W1 gate, W1 up, (and W2 when !W2RES)
      if constexpr (W2RES) {
        const uint32_t totalJ = (uint32_t)nIter * NHW;
        const uint32_t wr0 = su(smem + L::WR_O);
        for (uint32_t u = 0; u < totalJ; ++u) {
          const int j = (int)(u % NHW);
          const uint32_t phE = (u - 1u) & 1u;
          if (u > 0) barWait(wEmpty + 0, phE);
          barExpect(wFull + 0, 16384);
          tma3(wr0, &p.m1p, wFull + 0, 0, 256 * j);
          if (u > 0) barWait(wEmpty + 1, phE);
          barExpect(wFull + 1, 16384);
          tma3(wr0 + 16384u, &p.m1p, wFull + 1, 0, 256 * j + 128);
        }
      } else {
        const uint32_t total = (uint32_t)nIter * NHW * PER;
        for (uint32_t w = 0; w < total; ++w) {
          const int s = w % L::NSLOT; const uint32_t u = w / L::NSLOT;
          if (u > 0) barWait(wEmpty + s, (u - 1) & 1);
          const int j = (w / PER) % NHW, h = w % PER;
          const uint32_t dst = su(smem + L::WR_O) + s * 16384;
          barExpect(wFull + s, 16384);
          if (h < PER - 1) {
            if constexpr (AB) tma3(dst, &p.m1p, wFull + s, 0, 256 * j + 128 * h);
            else tma3(dst, &p.m1e, wFull + s, 0, h * tr90::I + 128 * j);
          } else tma3(dst, &p.m2e, wFull + s, 0, 128 * j);
        }
      }
    } else if constexpr (W2RES) {
      if (warp == 3 && lane == 0 && nIter > 0) {
        barExpect(readyW2, 65536);
        const uint32_t dstW2 = su(smem + L::W2_O);
#pragma unroll
        for (int j = 0; j < NHW; ++j) tma3(dstW2 + (uint32_t)j * 16384u, &p.m2e, readyW2, 0, 128 * j);
      }
    }
    __syncwarp();
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n" ::: "memory");
  const int cw = wg - 1;
  const bool elect = (warp & 3) == 0 && lane == 0;
  const uint64_t xPol = goutL2Pol(p.xProp);
  if (elect && p.prePair) PDL_WAIT();                  // (this thread loads the gathered tile, the previous kernel's output)
  barWait(wRes, 0);
  uint32_t w = 0;
  for (int it = 0; it < nIter; ++it) {
    bool valid;
    const int tIdx = tileAt(it, cw, valid);
    if constexpr (NARROW_OK) {
      if (nar && !valid) {
        // (no tile in the block's last item: every wait and every arrival of the item below in its order, and nothing else)
        barWait(pFull, it & 1);
        __syncwarp();
        if (lane == 0) barArrive(pEmpty);
#pragma unroll 1
        for (int j = 0; j < NHW; ++j) {
          barWait(wFull + 0, (uint32_t)(j & 1));
          if (it == 0 && j == 0) barWait(readyW2, 0);
          barWait(wFull + 1, (uint32_t)(j & 1));
          __syncwarp(); if (lane == 0) barArrive(wEmpty + 0);
          __syncwarp(); if (lane == 0) barArrive(wEmpty + 1);
        }
        barSync(1 + cw);
        continue;
      }
    }
    // (everything a lane derives from its coordinates is recomputed a tile, not held live through it)
    int wiw = warp & 3, ln = lane;
    asm volatile("" : "+r"(wiw), "+r"(ln));
    const int q = ln & 3;
    const uint32_t rl = 16 * wiw + (ln >> 2);
    uint8_t* sPw = smem + L::P_O + cw * L::HTILE;
    uint8_t* sXw = smem + L::XY_O + cw * L::HTILE;
    const uint32_t uPw = su(sPw), uXw = su(sXw);
    if (elect) {                                       // the gathered tile into XY, once the last tile's store has read it
      bool isEdge; int ar = 0, b0 = 0;
      tileOf(tIdx, isEdge, ar, b0);
      asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      barExpect(xFull + cw, X_E8 ? 8192u : (uint32_t)L::HTILE);
      bool done = false;
      if constexpr (EDGE) {
        if (isEdge) {
          if constexpr (X_E8) {
            tma3LoadHint(uXw, &p.mxEdge, xFull + cw, 0, b0, ar, xPol);
          } else {
#pragma unroll
            for (int sl = 0; sl < 2; ++sl) tma3LoadHint(uXw + sl * 8192, &p.mxEdge, xFull + cw, 64 * sl, b0, ar, xPol);
          }
          done = true;
        }
      }
      if (!done) {
        if constexpr (X_E8) {
          tma3LoadHint(uXw, &p.mx, xFull + cw, 0, ar * p.n + b0, 0, xPol);
        } else {
          tma3LoadHint(uXw, &p.mx, xFull + cw, 0, ar * p.n + b0, 0, xPol);
          tma3LoadHint(uXw + 8192, &p.mx, xFull + cw, 64, ar * p.n + b0, 0, xPol);
        }
      }
    }
    // ---- Phase 1a: LayerNorm 1 of the pair, the gate product
    barWait(pFull, it & 1);
    uint32_t af[GO_E8 ? 1 : 8][4];
    uint32_t go8[GO_E8 ? 4 : 1][4];
    if constexpr (GO_E8) {
#pragma unroll
      for (int e = 0; e < 4; ++e) { go8[e][0] = 0u; go8[e][1] = 0u; go8[e][2] = 0u; go8[e][3] = 0u; }
    }
    {
      uint32_t x0[16], x1[16];
      ldTile128(x0, x1, uPw, wiw, ln);
      float s0 = 0.f, s1 = 0.f, q0 = 0.f, q1 = 0.f;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float a = bflo(x0[nb]), b = bfhi(x0[nb]), c = bflo(x1[nb]), d = bfhi(x1[nb]);
        s0 += a + b; s1 += c + d;
        q0 = fmaf(a, a, q0); q0 = fmaf(b, b, q0); q1 = fmaf(c, c, q1); q1 = fmaf(d, d, q1);
      }
      s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
      q0 += __shfl_xor_sync(0xffffffffu, q0, 1); q0 += __shfl_xor_sync(0xffffffffu, q0, 2);
      q1 += __shfl_xor_sync(0xffffffffu, q1, 1); q1 += __shfl_xor_sync(0xffffffffu, q1, 2);
      const float m0 = s0 * (1.f / gout90::C), m1 = s1 * (1.f / gout90::C);
      const float i0 = (GO_E8 ? 16.f : 1.f) * rsqrtf(fmaxf(fmaf(q0, 1.f / gout90::C, -m0 * m0), 0.f) + p.eps);
      const float i1 = (GO_E8 ? 16.f : 1.f) * rsqrtf(fmaxf(fmaf(q1, 1.f / gout90::C, -m1 * m1), 0.f) + p.eps);
      if constexpr (GO_E8) {
        const float n0 = fmaf(-m0, i0, 4.f), n1 = fmaf(-m1, i1, 4.f);
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const int st = nb >> 2, hh = (nb >> 1) & 1, sh = 16 * (nb & 1);
          go8[st][2 * hh]     |= e8x2(fmaf(bflo(x0[nb]), i0, n0), fmaf(bfhi(x0[nb]), i0, n0)) << sh;
          go8[st][2 * hh + 1] |= e8x2(fmaf(bflo(x1[nb]), i1, n1), fmaf(bfhi(x1[nb]), i1, n1)) << sh;
        }
      } else {
        const float n0 = -m0 * i0, n1 = -m1 * i1;
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const float2 gm = ldsF2(sGmG + 8 * nb + 2 * q), bt = ldsF2(sBtG + 8 * nb + 2 * q);
          af[nb >> 1][(nb & 1) * 2] = packH(fmaf(fmaf(bflo(x0[nb]), i0, n0), gm.x, bt.x), fmaf(fmaf(bfhi(x0[nb]), i0, n0), gm.y, bt.y));
          af[nb >> 1][(nb & 1) * 2 + 1] = packH(fmaf(fmaf(bflo(x1[nb]), i1, n1), gm.x, bt.x), fmaf(fmaf(bfhi(x1[nb]), i1, n1), gm.y, bt.y));
        }
      }
    }
    float acc[64];
    if constexpr (GO_E8) {
#pragma unroll
      for (int e = 0; e < 4; ++e) fenceR4(go8[e]);
      wgFence();
      {
        const uint64_t dwg = desc(su(sWg));
        const uint32_t lo = (uint32_t)dwg, hi = (uint32_t)(dwg >> 32);
        mma128e8<0, 0>(acc, go8[0], lo, hi); mma128e8<32, 1>(acc, go8[1], lo, hi);
        mma128e8<64, 1>(acc, go8[2], lo, hi); mma128e8<96, 1>(acc, go8[3], lo, hi);
      }
    } else {
#pragma unroll
      for (int e = 0; e < 8; ++e) fenceR4(af[e]);
      wgFence();
      {
        const uint64_t dwg = desc(su(sWg));
        const uint32_t lo = (uint32_t)dwg, hi = (uint32_t)(dwg >> 32);
        mmaRS0<0>(acc, af[0], lo, hi); mmaRS<32>(acc, af[1], lo, hi); mmaRS<64>(acc, af[2], lo, hi); mmaRS<96>(acc, af[3], lo, hi);
        mmaRS<16384>(acc, af[4], lo, hi); mmaRS<16384 + 32>(acc, af[5], lo, hi); mmaRS<16384 + 64>(acc, af[6], lo, hi); mmaRS<16384 + 96>(acc, af[7], lo, hi);
      }
    }
    wgCommit();
    wgWait0();
    fenceF(acc);
    if constexpr (GO_E8) {
#pragma unroll
      for (int e = 0; e < 4; ++e) fenceR4(go8[e]);
    } else {
#pragma unroll
      for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    }
    // ---- Phase 1b: gate the gathered tile (read from XY), Wout
    auto gateH = [&](float a, float b, float halfScale, int c) {
      if constexpr (BIASED) {
        return packH(gridbias90::gateHalf(a, halfScale, p.gateBias, c), gridbias90::gateHalf(b, halfScale, p.gateBias, c + 1));
      } else return packH(halfScale * a, halfScale * b);
    };
#if LF_GRIDBIAS90_FAST
    auto gatePairH = [&](int nb, float halfScale, uint32_t& v0, uint32_t& v1) {
      if constexpr (BIASED) {
        const auto b = gridbias90::loadStoredPair<GO_E8, 1>(sGmG, sBiasMeta, 8 * nb + 2 * q);
        v0 = packH(gridbias90::gateHalfValue(acc[4 * nb], halfScale, b.lo, b.present),
                   gridbias90::gateHalfValue(acc[4 * nb + 1], halfScale, b.hi, b.present));
        v1 = packH(gridbias90::gateHalfValue(acc[4 * nb + 2], halfScale, b.lo, b.present),
                   gridbias90::gateHalfValue(acc[4 * nb + 3], halfScale, b.hi, b.present));
      }
    };
#endif
    if constexpr (GO_E8 && X_E8) {
      const float hg = p.e8hg;
      uint32_t tA[16], tB[16];
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
#if LF_GRIDBIAS90_FAST
        uint32_t v0, v1;
        if constexpr (BIASED) gatePairH(nb, hg, v0, v1);
        else {
          v0 = gateH(acc[4 * nb], acc[4 * nb + 1], hg, 8 * nb + 2 * q);
          v1 = gateH(acc[4 * nb + 2], acc[4 * nb + 3], hg, 8 * nb + 2 * q);
        }
#else
        const uint32_t v0 = gateH(acc[4 * nb], acc[4 * nb + 1], hg, 8 * nb + 2 * q);
        const uint32_t v1 = gateH(acc[4 * nb + 2], acc[4 * nb + 3], hg, 8 * nb + 2 * q);
#endif
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(tA[nb]) : "r"(v0));
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(tB[nb]) : "r"(v1));
      }
      barWait(xFull + cw, it & 1);
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        uint32_t m0, m1, m2, m3;
        const uint32_t row = 16 * wiw + (ln & 15);
        const uint32_t col = st * 32 + (ln >> 4) * 16;
        const uint32_t ptr = uXw + swz(row, col);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(m0), "=r"(m1), "=r"(m2), "=r"(m3) : "r"(ptr) : "memory");
        const uint32_t xA[2] = { m0, m2 }, xB[2] = { m1, m3 };
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int nb0 = 4 * st + 2 * hh;
          uint32_t h0a, h0b, h1a, h1b, g0a, g0b, g1a, g1b;
#if !defined(LF_E8_UNPACK_MOV) || LF_E8_UNPACK_MOV
          asm("{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, %2;\n\tcvt.rn.f16x2.e4m3x2 %0, a;\n\tcvt.rn.f16x2.e4m3x2 %1, b;\n}\n" : "=r"(h0a), "=r"(h1a) : "r"(xA[hh]));
          asm("{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, %2;\n\tcvt.rn.f16x2.e4m3x2 %0, a;\n\tcvt.rn.f16x2.e4m3x2 %1, b;\n}\n" : "=r"(h0b), "=r"(h1b) : "r"(xB[hh]));
#else
          asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h0a) : "h"((uint16_t)xA[hh]));
          asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h0b) : "h"((uint16_t)xB[hh]));
          asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h1a) : "h"((uint16_t)(xA[hh] >> 16)));
          asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h1b) : "h"((uint16_t)(xB[hh] >> 16)));
#endif
          asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(g0a) : "r"(h0a), "r"(tA[nb0]));
          asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(g0b) : "r"(h0b), "r"(tB[nb0]));
          asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(g1a) : "r"(h1a), "r"(tA[nb0 + 1]));
          asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(g1b) : "r"(h1b), "r"(tB[nb0 + 1]));
          go8[st][2 * hh]     = e8x2h(g0a) | (e8x2h(g1a) << 16);
          go8[st][2 * hh + 1] = e8x2h(g0b) | (e8x2h(g1b) << 16);
        }
      }
#pragma unroll
      for (int e = 0; e < 4; ++e) fenceR4(go8[e]);
      wgFence();
      {
        const uint64_t dw = desc(su(sWout));
        const uint32_t lo = (uint32_t)dw, hi = (uint32_t)(dw >> 32);
        mma128e8<0, 0>(acc, go8[0], lo, hi); mma128e8<32, 1>(acc, go8[1], lo, hi);
        mma128e8<64, 1>(acc, go8[2], lo, hi); mma128e8<96, 1>(acc, go8[3], lo, hi);
      }
    } else {
    barWait(xFull + cw, it & 1);
    if constexpr (GO_E8) {
#pragma unroll
      for (int e = 0; e < 4; ++e) { go8[e][0] = 0u; go8[e][1] = 0u; go8[e][2] = 0u; go8[e][3] = 0u; }
      const float hg = p.e8hg;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const uint32_t* r0 = reinterpret_cast<const uint32_t*>(sXw + (nb >> 3) * 8192 + swz(rl, (uint32_t)((nb & 7) * 16)) + 4 * q);
#if LF_GRIDBIAS90_FAST
        uint32_t v0, v1;
        if constexpr (BIASED) gatePairH(nb, hg, v0, v1);
        else {
          v0 = gateH(acc[4 * nb], acc[4 * nb + 1], hg, 8 * nb + 2 * q);
          v1 = gateH(acc[4 * nb + 2], acc[4 * nb + 3], hg, 8 * nb + 2 * q);
        }
#else
        const uint32_t v0 = gateH(acc[4 * nb], acc[4 * nb + 1], hg, 8 * nb + 2 * q);
        const uint32_t v1 = gateH(acc[4 * nb + 2], acc[4 * nb + 3], hg, 8 * nb + 2 * q);
#endif
        uint32_t t0, t1, g0, g1;
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t0) : "r"(v0));
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t1) : "r"(v1));
        const uint32_t xa = lds32(r0), xb = lds32(r0 + 8 * 128 / 4);
        asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(g0) : "r"(xa), "r"(t0));
        asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(g1) : "r"(xb), "r"(t1));
        const int st = nb >> 2, hh = (nb >> 1) & 1, sh = 16 * (nb & 1);
        go8[st][2 * hh]     |= e8x2h(g0) << sh;
        go8[st][2 * hh + 1] |= e8x2h(g1) << sh;
      }
#pragma unroll
      for (int e = 0; e < 4; ++e) fenceR4(go8[e]);
      wgFence();
      {
        const uint64_t dw = desc(su(sWout));
        const uint32_t lo = (uint32_t)dw, hi = (uint32_t)(dw >> 32);
        mma128e8<0, 0>(acc, go8[0], lo, hi); mma128e8<32, 1>(acc, go8[1], lo, hi);
        mma128e8<64, 1>(acc, go8[2], lo, hi); mma128e8<96, 1>(acc, go8[3], lo, hi);
      }
    } else {
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const uint32_t* r0 = reinterpret_cast<const uint32_t*>(sXw + (nb >> 3) * 8192 + swz(rl, (uint32_t)((nb & 7) * 16)) + 4 * q);
#if LF_GRIDBIAS90_FAST
        uint32_t v0, v1;
        if constexpr (BIASED) gatePairH(nb, 0.5f, v0, v1);
        else {
          v0 = gateH(acc[4 * nb], acc[4 * nb + 1], 0.5f, 8 * nb + 2 * q);
          v1 = gateH(acc[4 * nb + 2], acc[4 * nb + 3], 0.5f, 8 * nb + 2 * q);
        }
#else
        const uint32_t v0 = gateH(acc[4 * nb], acc[4 * nb + 1], 0.5f, 8 * nb + 2 * q);
        const uint32_t v1 = gateH(acc[4 * nb + 2], acc[4 * nb + 3], 0.5f, 8 * nb + 2 * q);
#endif
        uint32_t t0, t1;
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t0) : "r"(v0));
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t1) : "r"(v1));
        const __half2 hh = __float2half2_rn(0.5f);
        const uint32_t xa = lds32(r0), xb = lds32(r0 + 8 * 128 / 4);
        const __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&xa), hh), h1 = __hmul2(*reinterpret_cast<const __half2*>(&xb), hh);
        const __half2 g0 = __hfma2(h0, *reinterpret_cast<const __half2*>(&t0), h0), g1 = __hfma2(h1, *reinterpret_cast<const __half2*>(&t1), h1);
        af[nb >> 1][(nb & 1) * 2] = *reinterpret_cast<const uint32_t*>(&g0);
        af[nb >> 1][(nb & 1) * 2 + 1] = *reinterpret_cast<const uint32_t*>(&g1);
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) fenceR4(af[e]);
      wgFence();
      {
        const uint64_t dw = desc(su(sWout));
        const uint32_t lo = (uint32_t)dw, hi = (uint32_t)(dw >> 32);
        mmaRS0<0>(acc, af[0], lo, hi); mmaRS<32>(acc, af[1], lo, hi); mmaRS<64>(acc, af[2], lo, hi); mmaRS<96>(acc, af[3], lo, hi);
        mmaRS<16384>(acc, af[4], lo, hi); mmaRS<16384 + 32>(acc, af[5], lo, hi); mmaRS<16384 + 64>(acc, af[6], lo, hi); mmaRS<16384 + 96>(acc, af[7], lo, hi);
      }
    }
    }
    wgCommit();
    // ---- the residual: the original GO_E8 path overlaps reload with Wout;
    // FAST biased consumers stream pair words below to reduce peak liveness.
    uint32_t af8[4][4] = {};
    {
      uint32_t x0[16], x1[16];
      if constexpr (GO_E8) {
#if LF_GRIDBIAS90_FAST
        if constexpr (!BIASED) {
#endif
        ldTile128(x0, x1, uPw, wiw, ln);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");   // (generic reads before the next tile's TMA overwrite)
        __syncwarp();
        if (ln == 0) barArrive(pEmpty);
#if LF_GRIDBIAS90_FAST
        }
#endif
      }
      wgWait0();
      fenceF(acc);
      if constexpr (GO_E8) {
#pragma unroll
        for (int e = 0; e < 4; ++e) fenceR4(go8[e]);
      } else {
#pragma unroll
        for (int e = 0; e < 8; ++e) fenceR4(af[e]);
#if LF_GRIDBIAS90_FAST
        if constexpr (!BIASED) {
#endif
        ldTile128(x0, x1, uPw, wiw, ln);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncwarp();
        if (ln == 0) barArrive(pEmpty);
#if LF_GRIDBIAS90_FAST
        }
#endif
      }
      float s0 = 0.f, s1 = 0.f, q0 = 0.f, q1 = 0.f;
      const float io = GO_E8 ? p.e8io : 1.f;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
#if LF_GRIDBIAS90_FAST
        uint32_t v0, v1;
        if constexpr (BIASED) {
          // Stream two pair words after Wout completes. The 32-word residual
          // tile no longer competes with all 64 accumulators (including X_E8).
          const uint32_t* r = reinterpret_cast<const uint32_t*>(smem + L::P_O + cw * L::HTILE +
              (nb >> 3) * 8192 + swz(rl, (nb & 7) * 16) + 4 * q);
          const uint32_t xa = lds32(r), xb = lds32(r + 8 * 128 / 4);
          const auto b = gridbias90::loadStoredPair<GO_E8, 2>(sBtG, sBiasMeta, 8 * nb + 2 * q);
          v0 = packB(gridbias90::residualValue(bflo(xa), acc[4 * nb], io, b.lo, b.present),
                     gridbias90::residualValue(bfhi(xa), acc[4 * nb + 1], io, b.hi, b.present));
          v1 = packB(gridbias90::residualValue(bflo(xb), acc[4 * nb + 2], io, b.lo, b.present),
                     gridbias90::residualValue(bfhi(xb), acc[4 * nb + 3], io, b.hi, b.present));
        } else {
          v0 = BIASED ? packB(gridbias90::residual(bflo(x0[nb]), acc[4 * nb], io, p.ob, 8 * nb + 2 * q),
                                             gridbias90::residual(bfhi(x0[nb]), acc[4 * nb + 1], io, p.ob, 8 * nb + 2 * q + 1))
                            : GO_E8 ? packB(fmaf(acc[4 * nb], io, bflo(x0[nb])), fmaf(acc[4 * nb + 1], io, bfhi(x0[nb])))
                                    : packB(bflo(x0[nb]) + acc[4 * nb],          bfhi(x0[nb]) + acc[4 * nb + 1]);
          v1 = BIASED ? packB(gridbias90::residual(bflo(x1[nb]), acc[4 * nb + 2], io, p.ob, 8 * nb + 2 * q),
                                             gridbias90::residual(bfhi(x1[nb]), acc[4 * nb + 3], io, p.ob, 8 * nb + 2 * q + 1))
                            : GO_E8 ? packB(fmaf(acc[4 * nb + 2], io, bflo(x1[nb])), fmaf(acc[4 * nb + 3], io, bfhi(x1[nb])))
                                    : packB(bflo(x1[nb]) + acc[4 * nb + 2],          bfhi(x1[nb]) + acc[4 * nb + 3]);
        }
#else
        const uint32_t v0 = BIASED ? packB(gridbias90::residual(bflo(x0[nb]), acc[4 * nb], io, p.ob, 8 * nb + 2 * q),
                                           gridbias90::residual(bfhi(x0[nb]), acc[4 * nb + 1], io, p.ob, 8 * nb + 2 * q + 1))
                          : GO_E8 ? packB(fmaf(acc[4 * nb], io, bflo(x0[nb])), fmaf(acc[4 * nb + 1], io, bfhi(x0[nb])))
                                  : packB(bflo(x0[nb]) + acc[4 * nb],          bfhi(x0[nb]) + acc[4 * nb + 1]);
        const uint32_t v1 = BIASED ? packB(gridbias90::residual(bflo(x1[nb]), acc[4 * nb + 2], io, p.ob, 8 * nb + 2 * q),
                                           gridbias90::residual(bfhi(x1[nb]), acc[4 * nb + 3], io, p.ob, 8 * nb + 2 * q + 1))
                          : GO_E8 ? packB(fmaf(acc[4 * nb + 2], io, bflo(x1[nb])), fmaf(acc[4 * nb + 3], io, bfhi(x1[nb])))
                                  : packB(bflo(x1[nb]) + acc[4 * nb + 2],          bfhi(x1[nb]) + acc[4 * nb + 3]);
#endif
        x0[nb] = v0; x1[nb] = v1;
        s0 += bflo(v0) + bfhi(v0); s1 += bflo(v1) + bfhi(v1);
        q0 = fmaf(bflo(v0), bflo(v0), q0); q0 = fmaf(bfhi(v0), bfhi(v0), q0);
        q1 = fmaf(bflo(v1), bflo(v1), q1); q1 = fmaf(bfhi(v1), bfhi(v1), q1);
      }
#if LF_GRIDBIAS90_FAST
      // Only the biased path defers pEmpty. Release once per warp, after ALL
      // streamed P reads, so the producer cannot overwrite an unread channel.
      if constexpr (BIASED) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
      __syncwarp();
#if LF_GRIDBIAS90_FAST
      if constexpr (BIASED) { if (ln == 0) barArrive(pEmpty); }
#endif
      stTile128(uXw, x0, x1, wiw, ln);                 // (over X: this warp's own rows, read above by this warp)
      s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
      q0 += __shfl_xor_sync(0xffffffffu, q0, 1); q0 += __shfl_xor_sync(0xffffffffu, q0, 2);
      q1 += __shfl_xor_sync(0xffffffffu, q1, 1); q1 += __shfl_xor_sync(0xffffffffu, q1, 2);
      const float m0 = s0 * (1.f / gout90::C), m1 = s1 * (1.f / gout90::C);
      const float i0 = rsqrtf(fmaxf(fmaf(q0, 1.f / gout90::C, -m0 * m0), 0.f) + p.eps), i1 = rsqrtf(fmaxf(fmaf(q1, 1.f / gout90::C, -m1 * m1), 0.f) + p.eps);
      const float n0 = -m0 * i0, n1 = -m1 * i1;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float2 gm = ldsF2(sGmT + 8 * nb + 2 * q), bt = ldsF2(sBtT + 8 * nb + 2 * q);
        const float a0 = fmaf(fmaf(bflo(x0[nb]), i0, n0), gm.x, bt.x), a1 = fmaf(fmaf(bfhi(x0[nb]), i0, n0), gm.y, bt.y);
        const float c0 = fmaf(fmaf(bflo(x1[nb]), i1, n1), gm.x, bt.x), c1 = fmaf(fmaf(bfhi(x1[nb]), i1, n1), gm.y, bt.y);
        const int st = nb >> 2, hh = (nb >> 1) & 1, sh = 16 * (nb & 1);
        af8[st][2 * hh] |= e8x2(a0, a1) << sh;
        af8[st][2 * hh + 1] |= e8x2(c0, c1) << sh;
      }
    }
    // ---- Phase 2: the transition, W1 in 32-wide quarters, one W2 k32 step a quarter
#pragma unroll
    for (int e = 0; e < 4; ++e) fenceR4(af8[e]);
    {
      const float hinv1 = 0.5f * p.inv1, hsi1 = 2.f * p.inv1 * p.inv1;
      const float inv1Eff = W1H ? (16.f * p.inv1 / actScT) : p.inv1;
      const __half2 hInvH = __float2half2_rn(0.5f * inv1Eff);
      const __half2 uInvH = __float2half2_rn(4.0f * inv1Eff);
      const uint32_t hInvU = *reinterpret_cast<const uint32_t*>(&hInvH);
      const uint32_t uInvU = *reinterpret_cast<const uint32_t*>(&uInvH);
      uint32_t hf8[4] = {0u, 0u, 0u, 0u};              // (outside the quarters: read by the W2 step in flight until the next wait)
      uint32_t hf8b[4] = {0u, 0u, 0u, 0u};
      uint32_t w1Peak[2] = {};
      if constexpr (W2RES) { if (it == 0) barWait(readyW2, 0); }
#pragma unroll 1
      for (int j = 0; j < NHW; ++j, w += (W2RES ? 0 : 3)) {
        const int s1 = W2RES ? 0 : (w % L::NSLOT);
        const int s2 = W2RES ? 1 : ((w + 1) % L::NSLOT);
        const int s3 = W2RES ? 0 : ((w + 2) % L::NSLOT);
        const uint32_t ph1 = W2RES ? (uint32_t)(j & 1) : ((w / L::NSLOT) & 1u);
        const uint32_t ph2 = W2RES ? (uint32_t)(j & 1) : (((w + 1) / L::NSLOT) & 1u);
        barWait(wFull + s1, ph1);
        if constexpr (!W2RES) barWait(wFull + s2, ph2);
        const uint32_t sWu = su(smem + L::WR_O);
        const uint64_t d1 = desc(sWu + s1 * 16384), d2 = desc(sWu + s2 * 16384);
        uint64_t d3;
        if constexpr (W2RES) d3 = desc(su(smem + L::W2_O) + (uint32_t)j * 16384u);
        else                 d3 = desc(sWu + s3 * 16384);
        const uint32_t lo1 = (uint32_t)d1, hi1 = (uint32_t)(d1 >> 32), lo2 = (uint32_t)d2, hi2 = (uint32_t)(d2 >> 32);
        const uint32_t lo3 = (uint32_t)d3, hi3 = (uint32_t)(d3 >> 32);
        if constexpr (AB && W1H) {
          auto halfStep = [&](auto HC) {
            constexpr int H = decltype(HC)::value;
            if constexpr (W2RES && H == 1) barWait(wFull + 1, ph2);
            const uint32_t lo = H == 0 ? lo1 : lo2, hi = H == 0 ? hi1 : hi2;
            uint32_t ab[32];
            wgFence();
            mma128e8hz<0>(ab, af8[0], lo, hi); mma128e8h<32>(ab, af8[1], lo, hi);
            mma128e8h<64>(ab, af8[2], lo, hi); mma128e8h<96>(ab, af8[3], lo, hi);
            wgCommit();
            wgWait0();
            fenceR32(ab);
            fenceR4(hf8);
            fenceR4(hf8b);
            if constexpr (!W2RES && H == 0) { __syncwarp(); if (lane == 0 && j > 0) barArrive(wEmpty + (w - 1) % L::NSLOT); }
            if constexpr (H == 0) { __syncwarp(); if (lane == 0) barArrive(wEmpty + s1); }
            if constexpr (H == 1) { __syncwarp(); if (lane == 0) barArrive(wEmpty + s2); }
            uint32_t e8a[8], e8b[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
              uint32_t hg, th, sl, u4, pr;
              asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(hg) : "r"(ab[e]), "r"(hInvU));
              asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th) : "r"(hg));
              asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(sl) : "r"(hg), "r"(th));
              asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(u4) : "r"(ab[8 + e]), "r"(uInvU));
              asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(pr) : "r"(sl), "r"(u4));
              e8a[e] = w1Pack(pr, w1Peak[e & 1]);
              asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(hg) : "r"(ab[16 + e]), "r"(hInvU));
              asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th) : "r"(hg));
              asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(sl) : "r"(hg), "r"(th));
              asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(u4) : "r"(ab[24 + e]), "r"(uInvU));
              asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(pr) : "r"(sl), "r"(u4));
              e8b[e] = w1Pack(pr, w1Peak[e & 1]);
            }
            hf8[0]  = e8a[0] | (e8a[2] << 16); hf8[1]  = e8a[1] | (e8a[3] << 16);
            hf8[2]  = e8a[4] | (e8a[6] << 16); hf8[3]  = e8a[5] | (e8a[7] << 16);
            hf8b[0] = e8b[0] | (e8b[2] << 16); hf8b[1] = e8b[1] | (e8b[3] << 16);
            hf8b[2] = e8b[4] | (e8b[6] << 16); hf8b[3] = e8b[5] | (e8b[7] << 16);
            fenceR4(hf8);
            fenceR4(hf8b);
            if constexpr (!W2RES && H == 0) barWait(wFull + s3, ((w + 2) / L::NSLOT) & 1);
            wgFence();
            if constexpr (H == 0) { downFirstE8<0>(acc, hf8, lo3, hi3, j); mma128e8<32, 1>(acc, hf8b, lo3, hi3); }
            else                  { mma128e8<64, 1>(acc, hf8, lo3, hi3);    mma128e8<96, 1>(acc, hf8b, lo3, hi3); }
            wgCommit();
          };
          halfStep(std::integral_constant<int, 0>{});
          halfStep(std::integral_constant<int, 1>{});
          continue;
        }
        auto quarter = [&](auto QC) {
          constexpr int Q = decltype(QC)::value;
          if constexpr (AB) {
            constexpr int O = (Q & 1) * 8192;
            if constexpr (W2RES && Q == 2) barWait(wFull + 1, ph2);
            const uint32_t lo = Q < 2 ? lo1 : lo2, hi = Q < 2 ? hi1 : hi2;
            if constexpr (W1H) {
              uint32_t ab[16];
              wgFence();
              mma64e8hz<O>(ab, af8[0], lo, hi); mma64e8h<O + 32>(ab, af8[1], lo, hi);
              mma64e8h<O + 64>(ab, af8[2], lo, hi); mma64e8h<O + 96>(ab, af8[3], lo, hi);
              wgCommit();
              wgWait0();
              fenceR16(ab);
              fenceR4(hf8);
              if constexpr (!W2RES && Q == 0) { __syncwarp(); if (lane == 0 && j > 0) barArrive(wEmpty + (w - 1) % L::NSLOT); }
              if constexpr (Q == 1) { __syncwarp(); if (lane == 0) barArrive(wEmpty + s1); }
              if constexpr (Q == 3) { __syncwarp(); if (lane == 0) barArrive(wEmpty + s2); }
              uint32_t e8[8];
#pragma unroll
              for (int e = 0; e < 8; ++e) {
                uint32_t hg, th, sl, u4, pr;
                asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(hg) : "r"(ab[e]), "r"(hInvU));
                asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th) : "r"(hg));
                asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(sl) : "r"(hg), "r"(th));
                asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(u4) : "r"(ab[8 + e]), "r"(uInvU));
                asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(pr) : "r"(sl), "r"(u4));
                e8[e] = w1Pack(pr, w1Peak[e & 1]);
              }
              hf8[0] = e8[0] | (e8[2] << 16);
              hf8[1] = e8[1] | (e8[3] << 16);
              hf8[2] = e8[4] | (e8[6] << 16);
              hf8[3] = e8[5] | (e8[7] << 16);
            } else {
            float ab[32];                              // (ab[0, 16): the quarter's gate, ab[16, 32): its up)
            wgFence();
            mma64e8z<O>(ab, af8[0], lo, hi); mma64e8<O + 32>(ab, af8[1], lo, hi); mma64e8<O + 64>(ab, af8[2], lo, hi); mma64e8<O + 96>(ab, af8[3], lo, hi);
            wgCommit();
            wgWait0();                                   // (the quarter landed; the previous quarter's W2 step retired)
            fenceF(ab);
            fenceR4(hf8);
            if constexpr (!W2RES && Q == 0) { __syncwarp(); if (lane == 0 && j > 0) barArrive(wEmpty + (w - 1) % L::NSLOT); }
            if constexpr (Q == 1) { __syncwarp(); if (lane == 0) barArrive(wEmpty + s1); }
            if constexpr (Q == 3) { __syncwarp(); if (lane == 0) barArrive(wEmpty + s2); }
#pragma unroll
            for (int e = 0; e < 16; ++e) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(ab[e] * hinv1)); ab[e] = ab[e] * fmaf(hsi1, th, hsi1); }
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
              const int c0 = 2 * hh, c1 = c0 + 1;
              hf8[2 * hh] = e8x2(ab[4 * c0 + 0] * ab[16 + 4 * c0 + 0], ab[4 * c0 + 1] * ab[16 + 4 * c0 + 1]) |
                            (e8x2(ab[4 * c1 + 0] * ab[16 + 4 * c1 + 0], ab[4 * c1 + 1] * ab[16 + 4 * c1 + 1]) << 16);
              hf8[2 * hh + 1] = e8x2(ab[4 * c0 + 2] * ab[16 + 4 * c0 + 2], ab[4 * c0 + 3] * ab[16 + 4 * c0 + 3]) |
                                (e8x2(ab[4 * c1 + 2] * ab[16 + 4 * c1 + 2], ab[4 * c1 + 3] * ab[16 + 4 * c1 + 3]) << 16);
            }
            }
          } else {
          constexpr int O = Q * 4096;
          float a2[16], b2[16];
          wgFence();
          mma32e8z<O>(a2, af8[0], lo1, hi1); mma32e8<O + 32>(a2, af8[1], lo1, hi1); mma32e8<O + 64>(a2, af8[2], lo1, hi1); mma32e8<O + 96>(a2, af8[3], lo1, hi1);
          wgCommit();
          wgFence();
          mma32e8z<O>(b2, af8[0], lo2, hi2); mma32e8<O + 32>(b2, af8[1], lo2, hi2); mma32e8<O + 64>(b2, af8[2], lo2, hi2); mma32e8<O + 96>(b2, af8[3], lo2, hi2);
          wgCommit();
          wgWait1();                                   // (a2 landed; the previous quarter's W2 step retired)
          fenceF(a2);
          fenceR4(hf8);
          if constexpr (Q == 0) { __syncwarp(); if (lane == 0 && j > 0) barArrive(wEmpty + (w - 1) % L::NSLOT); }
#pragma unroll
          for (int e = 0; e < 16; ++e) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(a2[e] * hinv1)); a2[e] = a2[e] * fmaf(hsi1, th, hsi1); }
          wgWait0();
          fenceF(b2);
          if constexpr (Q == 3) { __syncwarp(); if (lane == 0) { barArrive(wEmpty + s1); barArrive(wEmpty + s2); } }
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int c0 = 2 * hh, c1 = c0 + 1;
            hf8[2 * hh] = e8x2(a2[4 * c0 + 0] * b2[4 * c0 + 0], a2[4 * c0 + 1] * b2[4 * c0 + 1]) |
                          (e8x2(a2[4 * c1 + 0] * b2[4 * c1 + 0], a2[4 * c1 + 1] * b2[4 * c1 + 1]) << 16);
            hf8[2 * hh + 1] = e8x2(a2[4 * c0 + 2] * b2[4 * c0 + 2], a2[4 * c0 + 3] * b2[4 * c0 + 3]) |
                              (e8x2(a2[4 * c1 + 2] * b2[4 * c1 + 2], a2[4 * c1 + 3] * b2[4 * c1 + 3]) << 16);
          }
          }
          fenceR4(hf8);
          if constexpr (!W2RES && Q == 0) barWait(wFull + s3, ((w + 2) / L::NSLOT) & 1);
          wgFence();
          if constexpr (Q == 0) downFirstE8<0>(acc, hf8, lo3, hi3, j);
          else mma128e8<32 * Q, 1>(acc, hf8, lo3, hi3);
          wgCommit();
        };
        quarter(std::integral_constant<int, 0>{});
        quarter(std::integral_constant<int, 1>{});
        quarter(std::integral_constant<int, 2>{});
        quarter(std::integral_constant<int, 3>{});
      }
      wgWait0();
      fenceF(acc);
      fenceR4(hf8);
      if constexpr (AB && W1H) fenceR4(hf8b);
      if constexpr (W1H) {
        if (valid) w1Report(p, tIdx, w1Peak[0], w1Peak[1]);
      }
    }
    if constexpr (!W2RES) {
      __syncwarp();
      if (lane == 0) barArrive(wEmpty + (w - 1) % L::NSLOT);
    }
#pragma unroll
    for (int e = 0; e < 64; ++e) acc[e] *= p.inv2;
    // ---- the transition's residual onto y, stored from XY
    {
      int wiwE = warp & 3, lnE = lane;
      asm volatile("" : "+r"(wiwE), "+r"(lnE));
      uint32_t x0[16], x1[16];
      ldTile128(x0, x1, uXw, wiwE, lnE);
      __syncwarp();
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        x0[nb] = packB(bflo(x0[nb]) + acc[4 * nb],     bfhi(x0[nb]) + acc[4 * nb + 1]);
        x1[nb] = packB(bflo(x1[nb]) + acc[4 * nb + 2], bfhi(x1[nb]) + acc[4 * nb + 3]);
      }
      stTile128(uXw, x0, x1, wiwE, lnE);
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + cw);
    if (elect && valid) {
      const uint64_t pOutPol = goutPairOutPol(p.pOutProp, p.pOutFrac);
      bool isEdge; int ar = 0, b0 = 0;
      tileOf(tIdx, isEdge, ar, b0);
      bool done = false;
      if constexpr (EDGE) {
        if (isEdge) {
          if (p.tr) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
              if (r >= p.er) break;
#pragma unroll
              for (int sl = 0; sl < 2; ++sl)
                tma3StoreHint(&p.mpEdge, uXw + sl * 8192 + r * (p.er == 2 ? 4096 : 2048), 64 * sl, p.a0 + ar + r, b0, pOutPol);
            }
          } else {
#pragma unroll
            for (int sl = 0; sl < 2; ++sl) tma3StoreHint(&p.mpEdge, uXw + sl * 8192, 64 * sl, b0, p.a0 + ar, pOutPol);
          }
          done = true;
        }
      }
      if (!done) {
#pragma unroll
        for (int sl = 0; sl < 2; ++sl)
          tma3StoreHint(&p.mp, uXw + sl * 8192, 64 * sl, p.tr ? p.a0 + ar : b0, p.tr ? b0 : p.a0 + ar, pOutPol);
      }
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
  }
  if (elect) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
#else
  if (threadIdx.x == 0) __trap();
#endif
}
#else
;
#endif

#if LF_GT3_TIN8 && !defined(LF_AF3_MAIN_TU) && !defined(LF_PAIR90_TU_SPLIT)
// ---- goutTrans3TinK: fuses column gridOut + pairTransition with next-block outgoing tin90 (and optional inline LNH).
// Streams bias-compensated E4M3 W_tin (64 KiB = 2 even WR_O pairs) through the dead 32 KiB WR_O ring so Wout/Wg/W2 stay
// 100% resident across all tiles. Uses packed f16x2 LayerNorm across all 3 LNs (guarded to p.w1Ovf on live rows only),
// FP32 acc[64] in Phases 1-2, single-commit FP32 W2, and overlapped P4OV Phase 4 with inline LNH global stores.
template <typename PT, bool X_E8 = false>
__global__ void __launch_bounds__(LayT3W2::NTHR, 1) goutTrans3TinK(const __grid_constant__ PT p)
#if LF_OWN(0)
{
#if LF_GIN90 && defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using namespace tr90;
  using L = LayT3W2;
  constexpr bool EDGE = std::is_same_v<PT, ParamsTTin8E>;
  constexpr int NHW = (tr90::I / tr90::BH) / 2;
  constexpr int WTIN_PAIRS = 2;
  constexpr int TIN_STEP = NHW + WTIN_PAIRS;
  static_assert((TIN_STEP & 1) == 0, "goutTrans3TinK WR_O phase assumes even TIN_STEP");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sWout = smem + L::WOUT_O;
  uint8_t* sWg   = smem + L::WG_O;
  __half* sGmT   = reinterpret_cast<__half*>(reinterpret_cast<float*>(smem + L::F_O) + 2 * gout90::C);
  __half* sBtT   = reinterpret_cast<__half*>(reinterpret_cast<float*>(smem + L::F_O) + 3 * gout90::C);
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t *xFull = bars, *pFull = bars + L::NCWG, *pEmpty = pFull + 1;
  uint64_t *wFull = pEmpty + 1, *wEmpty = wFull + L::NSLOT, *wRes = wEmpty + L::NSLOT;
  uint64_t *readyW2 = wRes + 1;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int stride = (int)gridDim.x, first = (int)blockIdx.x;
  const bool nar = p.narrow != 0;
  const int narFull = nar ? p.tiles / (L::NCWG * stride) : 0;
  const int narRem = p.tiles - narFull * L::NCWG * stride, narBase = narRem / stride, narExtra = narRem - narBase * stride;
  const int narLast = narBase + (first < narExtra ? 1 : 0);
  const int narT0 = narFull * L::NCWG * stride + first * narBase + min(first, narExtra);
  const int nIter = nar ? narFull + (narLast > 0 ? 1 : 0)
                        : (first < p.pairs ? (p.pairs - first + stride - 1) / stride : 0);
  auto tileAt = [&](int it, int c, bool& valid) __attribute__((always_inline)) {
    int t;
    if (nar && it >= narFull) { t = narT0 + c; valid = c < narLast; }
    else { t = L::NCWG * (first + it * stride) + c; valid = t < p.tiles; }
    return min(t, p.tiles - 1);
  };
  auto tileOf = [&](int t, bool& isEdge, int& ar, int& b0) __attribute__((always_inline)) {
    isEdge = false;
    if constexpr (EDGE) {
      if (t >= p.bodyTiles) {
        isEdge = true;
        const int et = t - p.bodyTiles;
        if (p.ec == 1) { ar = et * p.er; b0 = p.tilesRow * 64; }
        else { const int eg = et / 3; ar = eg * 4; b0 = p.tilesRow * 64 + (et - eg * 3) * 16; }
        return;
      }
    }
    const uint32_t ut = (uint32_t)t, d = (uint32_t)p.tilesRow;
    const uint32_t qq = ut / d;
    ar = (int)qq; b0 = (int)(ut - qq * d) * 64;
  };

  const float actScT = fminf(16.f, 8192.f * p.inv1);
  if (tid < gout90::C) {
    const __half hg = __float2half_rn(actScT * p.gmT[tid]);
    const __half hb = __float2half_rn(actScT * p.btT[tid]);
    sGmT[tid] = hg;
    sBtT[tid] = hb;
    if (((__half_as_ushort(hg) & 0x7c00u) == 0x7c00u) || ((__half_as_ushort(hb) & 0x7c00u) == 0x7c00u)) {
      if (p.w1Ovf) atomicExch(p.w1Ovf, 1u);
    }
  }
  if (tid == 0) {
    for (int c = 0; c < L::NCWG; ++c) barInit(xFull + c, 1);
    barInit(pFull, 1); barInit(pEmpty, 4 * L::NCWG);
    for (int s = 0; s < L::NSLOT; ++s) { barInit(wFull + s, 1); barInit(wEmpty + s, 4 * L::NCWG); }
    barInit(wRes, 1); barInit(readyW2, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wRes, 32768);
    tma3(su(sWout), &p.mw, wRes, 0, 0);
    tma3(su(sWg),   &p.mwg, wRes, 0, 0);
  }
  __syncthreads();
  if (!p.prePair) { PDL_WAIT(); PDL_TRIGGER(); }

  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    if (warp == 0 && lane == 0) {
      for (int it = 0; it < nIter; ++it) {
        if (it >= 1) barWait(pEmpty, (it - 1) & 1);
        bool pv[L::NCWG]; int pt[L::NCWG], nv = 0;
#pragma unroll
        for (int c = 0; c < L::NCWG; ++c) { pt[c] = tileAt(it, c, pv[c]); if (!nar) pv[c] = true; nv += pv[c] ? 1 : 0; }
        barExpect(pFull, nv * L::HTILE);
#pragma unroll
        for (int c = 0; c < L::NCWG; ++c) {
          if (!pv[c]) continue;
          const int t = pt[c];
          bool isEdge; int ar = 0, b0 = 0;
          tileOf(t, isEdge, ar, b0);
          const uint32_t dst = su(smem + L::P_O) + (uint32_t)(c * L::HTILE);
          const CUtensorMap* mpUse = &p.mp;
          if constexpr (EDGE) { if (isEdge) mpUse = &p.mpEdge; }
#pragma unroll
          for (int sl = 0; sl < 2; ++sl)
            asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                         :: "r"(dst + sl * 8192), "l"(mpUse), "r"(su(pFull)), "r"(64 * sl), "r"(b0), "r"(p.a0 + ar) : "memory");
        }
      }
    } else if (warp == 1) {
      if (p.prePair) { PDL_WAIT(); PDL_TRIGGER(); }
    } else if (warp == 2 && lane == 0) {
      const uint32_t totalU = (uint32_t)nIter * TIN_STEP;
      const uint32_t wr0 = su(smem + L::WR_O);
      for (uint32_t u = 0; u < totalU; ++u) {
        const int st = (int)(u % TIN_STEP);
        const uint32_t phE = (u - 1u) & 1u;
        if (u > 0) barWait(wEmpty + 0, phE);
        barExpect(wFull + 0, 16384);
        if (st < NHW) tma3(wr0, &p.m1p, wFull + 0, 0, 256 * st);
        else          tma3(wr0, &p.mwtin, wFull + 0, 0, 256 * (st - NHW));
        if (u > 0) barWait(wEmpty + 1, phE);
        barExpect(wFull + 1, 16384);
        if (st < NHW) tma3(wr0 + 16384u, &p.m1p, wFull + 1, 0, 256 * st + 128);
        else          tma3(wr0 + 16384u, &p.mwtin, wFull + 1, 0, 256 * (st - NHW) + 128);
      }
    } else if (warp == 3 && lane == 0 && nIter > 0) {
      barExpect(readyW2, 65536);
      const uint32_t dstW2 = su(smem + L::W2_O);
#pragma unroll
      for (int j = 0; j < NHW; ++j) tma3(dstW2 + (uint32_t)j * 16384u, &p.m2e, readyW2, 0, 128 * j);
    }
    __syncwarp();
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n" ::: "memory");
  const int cw = wg - 1;
  const bool elect = (warp & 3) == 0 && lane == 0;
  const uint64_t xPol = goutL2Pol(p.xProp);
  if (elect && p.prePair) PDL_WAIT();
  barWait(wRes, 0);

  auto store3 = [&](const CUtensorMap* m, uint32_t src, int c0, int c1, int c2) __attribute__((always_inline)) {
    asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                 :: "l"(m), "r"(src), "r"(c0), "r"(c1), "r"(c2) : "memory");
  };

  for (int it = 0; it < nIter; ++it) {
    bool valid;
    const int tIdx = tileAt(it, cw, valid);
    if (nar && !valid) {
      barWait(pFull, it & 1);
      __syncwarp();
      if (lane == 0) barArrive(pEmpty);
#pragma unroll 1
      for (int j = 0; j < NHW; ++j) {
        barWait(wFull + 0, (uint32_t)(j & 1));
        if (it == 0 && j == 0) barWait(readyW2, 0);
        barWait(wFull + 1, (uint32_t)(j & 1));
        __syncwarp(); if (lane == 0) barArrive(wEmpty + 0);
        __syncwarp(); if (lane == 0) barArrive(wEmpty + 1);
      }
#pragma unroll
      for (int tp = 0; tp < WTIN_PAIRS; ++tp) {
        barWait(wFull + 0, (uint32_t)(tp & 1));
        __syncwarp(); if (lane == 0) barArrive(wEmpty + 0);
        barWait(wFull + 1, (uint32_t)(tp & 1));
        __syncwarp(); if (lane == 0) barArrive(wEmpty + 1);
      }
      barSync(1 + cw);
      continue;
    }

    int wiw = warp & 3, ln = lane;
    asm volatile("" : "+r"(wiw), "+r"(ln));
    const int q = ln & 3;
    const uint32_t rl = 16 * wiw + (ln >> 2);
    uint8_t* sPw = smem + L::P_O + cw * L::HTILE;
    uint8_t* sXw = smem + L::XY_O + cw * L::HTILE;
    const uint32_t uPw = su(sPw), uXw = su(sXw);

    auto loadX = [&](int tLoad) __attribute__((always_inline)) {
      bool ie; int arL = 0, b0L = 0;
      tileOf(tLoad, ie, arL, b0L);
      if constexpr (X_E8) {
        barExpect(xFull + cw, 8192u);
        if constexpr (EDGE) {
          if (ie) {
            const uint32_t rStride = p.er == 2 ? 4096u : 2048u;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
              if (r >= p.er) break;
              tma3LoadHint(uXw + (uint32_t)r * rStride, &p.mxEdge, xFull + cw, 0, arL + r, b0L, xPol);
            }
            return;
          }
        }
        tma3LoadHint(uXw, &p.mx, xFull + cw, 0, arL, b0L, xPol);
      } else {
        barExpect(xFull + cw, (uint32_t)L::HTILE);
        if constexpr (EDGE) {
          if (ie) {
            const uint32_t rStride = p.er == 2 ? 4096u : 2048u;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
              if (r >= p.er) break;
#pragma unroll
              for (int sl = 0; sl < 2; ++sl)
                tma3LoadHint(uXw + (uint32_t)sl * 8192u + (uint32_t)r * rStride, &p.mxEdge, xFull + cw, 64 * sl, arL + r, b0L, xPol);
            }
            return;
          }
        }
        tma3LoadHint(uXw,        &p.mx, xFull + cw, 0,  arL, b0L, xPol);
        tma3LoadHint(uXw + 8192, &p.mx, xFull + cw, 64, arL, b0L, xPol);
      }
    };

    if (elect) {
      if constexpr (X_E8) {
        if (it == 0) loadX(tIdx);
      } else {
        if (it > 0) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        loadX(tIdx);
      }
    }

    int wiwE = wiw, lnE = ln;
    bool isEdge; int ar = 0, b0 = 0;
    tileOf(tIdx, isEdge, ar, b0);
    const int rowI0 = p.a0 + ar;
    const int gE = lnE >> 2, qE = lnE & 3;
    int rowI = rowI0, jA = b0 + 16 * wiwE + gE;
    if constexpr (EDGE) {
      if (isEdge) {
        rowI = rowI0 + (p.er == 2 ? (wiwE >> 1) : wiwE);
        jA   = b0 + (p.er == 2 ? 16 * (wiwE & 1) : 0) + gE;
      }
    }
    const int jB = jA + 8;

    uint32_t fa8[4][4];
    float la[2][4];
    {
      // ---- Phase 1a: LayerNorm 1 of pair (packed f16x2) -> Wg (FP32 acc[64])
      if constexpr (X_E8) {
        if (it > 0) {
          if (elect) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
          barSync(1 + cw);
        }
      }
      barWait(pFull, it & 1);
      uint32_t go8[4][4];
      // Keep one peak per row from the first unbounded half gate through W1.
      // satfinite maps an infinite half to a finite byte before W1 can see it.
      uint32_t w1Peak[2] = {0u, 0u};
      {
        uint32_t x0[16], x1[16];
        ldTile128(x0, x1, uPw, wiw, ln);
        float s0 = 0.f, s1 = 0.f, q0 = 0.f, q1 = 0.f;
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const float a = bflo(x0[nb]), b = bfhi(x0[nb]), c = bflo(x1[nb]), d = bfhi(x1[nb]);
          s0 += a + b; s1 += c + d;
          q0 = fmaf(a, a, q0); q0 = fmaf(b, b, q0); q1 = fmaf(c, c, q1); q1 = fmaf(d, d, q1);
          x0[nb] = packH(a, b); x1[nb] = packH(c, d);
        }
        s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
        q0 += __shfl_xor_sync(0xffffffffu, q0, 1); q0 += __shfl_xor_sync(0xffffffffu, q0, 2);
        q1 += __shfl_xor_sync(0xffffffffu, q1, 1); q1 += __shfl_xor_sync(0xffffffffu, q1, 2);
        const float m0 = s0 * (1.f / gout90::C), m1 = s1 * (1.f / gout90::C);
        const float i0 = 16.f * rsqrtf(fmaxf(fmaf(q0, 1.f / gout90::C, -m0 * m0), 0.f) + p.eps);
        const float i1 = 16.f * rsqrtf(fmaxf(fmaf(q1, 1.f / gout90::C, -m1 * m1), 0.f) + p.eps);
        const uint32_t i0h = packH(i0, i0), i1h = packH(i1, i1);
        const float2 r0 = __half22float2(*reinterpret_cast<const __half2*>(&i0h));
        const float2 r1 = __half22float2(*reinterpret_cast<const __half2*>(&i1h));
        const float n0f = fmaf(-m0, r0.x, 4.f), n1f = fmaf(-m1, r1.x, 4.f);
        const uint32_t n0h = packH(n0f, n0f), n1h = packH(n1f, n1f);
        if (!(q0 < 4.29e9f && fabsf(n0f) <= 132.f)) w1Peak[0] = 0x7c007c00u;
        if (!(q1 < 4.29e9f && fabsf(n1f) <= 132.f)) w1Peak[1] = 0x7c007c00u;
#pragma unroll
        for (int st = 0; st < 4; ++st) {
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int nb0 = 4 * st + 2 * hh, nb1 = nb0 + 1;
            uint32_t a0, c0, a1, c1;
            asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(a0) : "r"(x0[nb0]), "r"(i0h), "r"(n0h));
            asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(c0) : "r"(x1[nb0]), "r"(i1h), "r"(n1h));
            asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(a1) : "r"(x0[nb1]), "r"(i0h), "r"(n0h));
            asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(c1) : "r"(x1[nb1]), "r"(i1h), "r"(n1h));
            go8[st][2 * hh]     = e8x2h(a0) | (e8x2h(a1) << 16);
            go8[st][2 * hh + 1] = e8x2h(c0) | (e8x2h(c1) << 16);
          }
        }
      }
      float acc[64];
#pragma unroll
      for (int e = 0; e < 4; ++e) fenceR4(go8[e]);
      wgFence();
      {
        const uint64_t dwg = desc(su(sWg));
        const uint32_t lo = (uint32_t)dwg, hi = (uint32_t)(dwg >> 32);
        mma128e8<0, 0>(acc, go8[0], lo, hi); mma128e8<32, 1>(acc, go8[1], lo, hi);
        mma128e8<64, 1>(acc, go8[2], lo, hi); mma128e8<96, 1>(acc, go8[3], lo, hi);
      }
      wgCommit();
      wgWait0();
      fenceF(acc);
#pragma unroll
      for (int e = 0; e < 4; ++e) fenceR4(go8[e]);

      // ---- Phase 1b: gate gathered tile -> Wout (FP32 acc[64])
      if constexpr (X_E8) {
        const float hg = p.e8hg;
        uint32_t tA[16], tB[16];
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const uint32_t v0 = packH(hg * acc[4 * nb],     hg * acc[4 * nb + 1]);
          const uint32_t v1 = packH(hg * acc[4 * nb + 2], hg * acc[4 * nb + 3]);
          asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(tA[nb]) : "r"(v0));
          asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(tB[nb]) : "r"(v1));
        }
        barWait(xFull + cw, it & 1);
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          uint32_t m0, m1, m2, m3;
          const uint32_t row = 16 * wiw + (ln & 15);
          const uint32_t col = st * 32 + (ln >> 4) * 16;
          const uint32_t ptr = uXw + swz(row, col);
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(m0), "=r"(m1), "=r"(m2), "=r"(m3) : "r"(ptr) : "memory");
          const uint32_t xA[2] = { m0, m2 }, xB[2] = { m1, m3 };
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int nb0 = 4 * st + 2 * hh;
            uint32_t h0a, h0b, h1a, h1b, g0a, g0b, g1a, g1b;
#if !defined(LF_E8_UNPACK_MOV) || LF_E8_UNPACK_MOV
            asm("{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, %2;\n\tcvt.rn.f16x2.e4m3x2 %0, a;\n\tcvt.rn.f16x2.e4m3x2 %1, b;\n}\n" : "=r"(h0a), "=r"(h1a) : "r"(xA[hh]));
            asm("{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, %2;\n\tcvt.rn.f16x2.e4m3x2 %0, a;\n\tcvt.rn.f16x2.e4m3x2 %1, b;\n}\n" : "=r"(h0b), "=r"(h1b) : "r"(xB[hh]));
#else
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h0a) : "h"((uint16_t)xA[hh]));
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h0b) : "h"((uint16_t)xB[hh]));
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h1a) : "h"((uint16_t)(xA[hh] >> 16)));
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h1b) : "h"((uint16_t)(xB[hh] >> 16)));
#endif
            asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(g0a) : "r"(h0a), "r"(tA[nb0]));
            asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(g0b) : "r"(h0b), "r"(tB[nb0]));
            asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(g1a) : "r"(h1a), "r"(tA[nb0 + 1]));
            asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(g1b) : "r"(h1b), "r"(tB[nb0 + 1]));
            go8[st][2 * hh]     = e8x2h(g0a) | (e8x2h(g1a) << 16);
            go8[st][2 * hh + 1] = e8x2h(g0b) | (e8x2h(g1b) << 16);
          }
        }
      } else {
        barWait(xFull + cw, it & 1);
#pragma unroll
        for (int e = 0; e < 4; ++e) { go8[e][0] = 0u; go8[e][1] = 0u; go8[e][2] = 0u; go8[e][3] = 0u; }
        const float hg = p.e8hg;
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const uint32_t* r0 = reinterpret_cast<const uint32_t*>(sXw + (nb >> 3) * 8192 + swz(rl, (uint32_t)((nb & 7) * 16)) + 4 * q);
          const uint32_t v0 = packH(hg * acc[4 * nb],     hg * acc[4 * nb + 1]);
          const uint32_t v1 = packH(hg * acc[4 * nb + 2], hg * acc[4 * nb + 3]);
          uint32_t t0, t1, g0, g1;
          asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t0) : "r"(v0));
          asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t1) : "r"(v1));
          const uint32_t xa = lds32(r0), xb = lds32(r0 + 8 * 128 / 4);
          asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(g0) : "r"(xa), "r"(t0));
          asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(g1) : "r"(xb), "r"(t1));
          const int st = nb >> 2, hh = (nb >> 1) & 1, sh = 16 * (nb & 1);
          go8[st][2 * hh]     |= w1Pack(g0, w1Peak[0]) << sh;
          go8[st][2 * hh + 1] |= w1Pack(g1, w1Peak[1]) << sh;
        }
      }
#pragma unroll
      for (int e = 0; e < 4; ++e) fenceR4(go8[e]);
      wgFence();
      {
        const uint64_t dw = desc(su(sWout));
        const uint32_t lo = (uint32_t)dw, hi = (uint32_t)(dw >> 32);
        mma128e8<0, 0>(acc, go8[0], lo, hi); mma128e8<32, 1>(acc, go8[1], lo, hi);
        mma128e8<64, 1>(acc, go8[2], lo, hi); mma128e8<96, 1>(acc, go8[3], lo, hi);
      }
      wgCommit();

      // ---- Residual onto pair -> uXw + LN2 (packed f16x2) -> af8
      uint32_t af8[4][4];
      {
        uint32_t x0[16], x1[16];
        ldTile128(x0, x1, uPw, wiw, ln);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncwarp();
        if (ln == 0) barArrive(pEmpty);
        wgWait0();
        fenceF(acc);
#pragma unroll
        for (int e = 0; e < 4; ++e) fenceR4(go8[e]);
        float s0 = 0.f, s1 = 0.f, q0 = 0.f, q1 = 0.f;
        const float io = p.e8io;
        __syncwarp();
        const uint32_t stRow = (uint32_t)(16 * wiw + (ln & 15));
        const uint32_t stRsw = stRow & 7u, stHi16 = (uint32_t)(ln >> 4), stRb = uXw + stRow * 128u;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const int nb0 = 2 * k, nb1 = nb0 + 1;
          const uint32_t v0a = packB(fmaf(acc[4 * nb0], io, bflo(x0[nb0])), fmaf(acc[4 * nb0 + 1], io, bfhi(x0[nb0])));
          const uint32_t v1a = packB(fmaf(acc[4 * nb0 + 2], io, bflo(x1[nb0])), fmaf(acc[4 * nb0 + 3], io, bfhi(x1[nb0])));
          const uint32_t v0b = packB(fmaf(acc[4 * nb1], io, bflo(x0[nb1])), fmaf(acc[4 * nb1 + 1], io, bfhi(x0[nb1])));
          const uint32_t v1b = packB(fmaf(acc[4 * nb1 + 2], io, bflo(x1[nb1])), fmaf(acc[4 * nb1 + 3], io, bfhi(x1[nb1])));
          const uint32_t ch = (uint32_t)(2 * (k & 3)) + stHi16;
          asm volatile("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1,%2,%3,%4};\n"
                       :: "r"(stRb + (uint32_t)(k >> 2) * 8192u + ((ch ^ stRsw) << 4)),
                          "r"(v0a), "r"(v1a), "r"(v0b), "r"(v1b) : "memory");
          const float a0 = bflo(v0a), a1 = bfhi(v0a), c0 = bflo(v1a), c1 = bfhi(v1a);
          const float a2 = bflo(v0b), a3 = bfhi(v0b), c2 = bflo(v1b), c3 = bfhi(v1b);
          s0 += (a0 + a1) + (a2 + a3); s1 += (c0 + c1) + (c2 + c3);
          q0 = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, q0))));
          q1 = fmaf(c0, c0, fmaf(c1, c1, fmaf(c2, c2, fmaf(c3, c3, q1))));
          x0[nb0] = packH(a0, a1); x1[nb0] = packH(c0, c1);
          x0[nb1] = packH(a2, a3); x1[nb1] = packH(c2, c3);
        }
        s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
        q0 += __shfl_xor_sync(0xffffffffu, q0, 1); q0 += __shfl_xor_sync(0xffffffffu, q0, 2);
        q1 += __shfl_xor_sync(0xffffffffu, q1, 1); q1 += __shfl_xor_sync(0xffffffffu, q1, 2);
        const float m0 = s0 * (1.f / gout90::C), m1 = s1 * (1.f / gout90::C);
        const float i0 = rsqrtf(fmaxf(fmaf(q0, 1.f / gout90::C, -m0 * m0), 0.f) + p.eps);
        const float i1 = rsqrtf(fmaxf(fmaf(q1, 1.f / gout90::C, -m1 * m1), 0.f) + p.eps);
        const uint32_t i0h = packH(i0, i0), i1h = packH(i1, i1);
        const float2 r0 = __half22float2(*reinterpret_cast<const __half2*>(&i0h));
        const float2 r1 = __half22float2(*reinterpret_cast<const __half2*>(&i1h));
        const float n0f = -m0 * r0.x, n1f = -m1 * r1.x;
        const uint32_t n0h = packH(n0f, n0f), n1h = packH(n1f, n1f);
        if (!(q0 < 4.29e9f && fabsf(n0f) <= 8.f)) w1Peak[0] = 0x7c007c00u;
        if (!(q1 < 4.29e9f && fabsf(n1f) <= 8.f)) w1Peak[1] = 0x7c007c00u;
#pragma unroll
        for (int st = 0; st < 4; ++st) {
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int nb0 = 4 * st + 2 * hh, nb1 = nb0 + 1;
            const uint32_t gm0 = lds32(reinterpret_cast<const uint32_t*>(sGmT) + 4 * nb0 + q);
            const uint32_t bt0 = lds32(reinterpret_cast<const uint32_t*>(sBtT) + 4 * nb0 + q);
            const uint32_t gm1 = lds32(reinterpret_cast<const uint32_t*>(sGmT) + 4 * nb1 + q);
            const uint32_t bt1 = lds32(reinterpret_cast<const uint32_t*>(sBtT) + 4 * nb1 + q);
            uint32_t a0, c0, a1, c1;
            asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(a0) : "r"(x0[nb0]), "r"(i0h), "r"(n0h));
            asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(a0) : "r"(a0),      "r"(gm0), "r"(bt0));
            asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(c0) : "r"(x1[nb0]), "r"(i1h), "r"(n1h));
            asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(c0) : "r"(c0),      "r"(gm0), "r"(bt0));
            asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(a1) : "r"(x0[nb1]), "r"(i0h), "r"(n0h));
            asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(a1) : "r"(a1),      "r"(gm1), "r"(bt1));
            asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(c1) : "r"(x1[nb1]), "r"(i1h), "r"(n1h));
            asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(c1) : "r"(c1),      "r"(gm1), "r"(bt1));
            const uint32_t pa = w1Pack(a0, w1Peak[0]);
            const uint32_t pc = w1Pack(c0, w1Peak[1]);
            af8[st][2 * hh]     = pa | (w1Pack(a1, w1Peak[0]) << 16);
            af8[st][2 * hh + 1] = pc | (w1Pack(c1, w1Peak[1]) << 16);
          }
        }
      }

      // ---- Phase 2: Transition (W1 F16 + single-commit FP32 W2)
#pragma unroll
      for (int e = 0; e < 4; ++e) fenceR4(af8[e]);
      {
        const float inv1Eff = 16.f * p.inv1 / actScT;
        const __half2 hInvH = __float2half2_rn(0.5f * inv1Eff);
        const __half2 uInvH = __float2half2_rn(4.0f * inv1Eff);
        const uint32_t hInvU = *reinterpret_cast<const uint32_t*>(&hInvH);
        const uint32_t uInvU = *reinterpret_cast<const uint32_t*>(&uInvH);
        uint32_t hf8[4] = {0u, 0u, 0u, 0u}, hf8b[4] = {0u, 0u, 0u, 0u};
        const uint32_t sW1 = su(smem + L::WR_O), sW2 = su(smem + L::W2_O);
        auto act4 = [&](const uint32_t* src, uint32_t (&out)[4]) __attribute__((always_inline)) {
          uint32_t e8[8];
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            uint32_t hg, th, sl, u4, pr;
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(hg) : "r"(src[e]), "r"(hInvU));
            asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th) : "r"(hg));
            asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(sl) : "r"(hg), "r"(th));
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(u4) : "r"(src[8 + e]), "r"(uInvU));
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(pr) : "r"(sl), "r"(u4));
            e8[e] = w1Pack(pr, w1Peak[e & 1]);
          }
          out[0] = e8[0] | (e8[2] << 16); out[1] = e8[1] | (e8[3] << 16);
          out[2] = e8[4] | (e8[6] << 16); out[3] = e8[5] | (e8[7] << 16);
        };
#pragma unroll 1
        for (int j = 0; j < NHW; ++j) {
          const uint32_t ph = (uint32_t)(j & 1);
          const uint64_t d3 = desc(sW2 + (uint32_t)j * 16384u);
          const uint32_t lo3 = (uint32_t)d3, hi3 = (uint32_t)(d3 >> 32);
#pragma unroll
          for (int H = 0; H < 2; ++H) {
            barWait(wFull + H, ph);
            const uint64_t dw = desc(sW1 + (uint32_t)H * 16384u);
            const uint32_t lo = (uint32_t)dw, hi = (uint32_t)(dw >> 32);
            uint32_t ab[32];
            wgFence();
            mma128e8hz<0>(ab, af8[0], lo, hi); mma128e8h<32>(ab, af8[1], lo, hi);
            mma128e8h<64>(ab, af8[2], lo, hi); mma128e8h<96>(ab, af8[3], lo, hi);
            wgCommit();
            wgWait0();
            fenceR32(ab); fenceR4(hf8); fenceR4(hf8b);
            __syncwarp(); if (lane == 0) barArrive(wEmpty + H);
            act4(ab, hf8);
            fenceR4(hf8);
            if (H == 0 && it == 0 && j == 0) barWait(readyW2, 0);
            act4(ab + 16, hf8b);
            fenceR4(hf8b);
            wgFence();
            if (H == 0) { downFirstE8<0>(acc, hf8, lo3, hi3, j); mma128e8<32, 1>(acc, hf8b, lo3, hi3); }
            else        { mma128e8<64, 1>(acc, hf8, lo3, hi3);    mma128e8<96, 1>(acc, hf8b, lo3, hi3); }
            wgCommit();
          }
        }
        wgWait0(); fenceF(acc); fenceR4(hf8); fenceR4(hf8b);
        constexpr uint32_t sign = 0x80008000u;
        const uint32_t bad0 = (w1Peak[0] & 0x7c007c00u) + 0x04000400u;
        const uint32_t bad1 = (w1Peak[1] & 0x7c007c00u) + 0x04000400u;
        if (valid && rowI < p.n && (((bad0 & sign) && jA < p.n) || ((bad1 & sign) && jB < p.n)))
          atomicExch(p.w1Ovf, 1u);
      }

      // ---- Phase 3: Transition residual onto pair -> TMA store (evict_first) + packed f16x2 LN_tin + optional LNH -> fa8
      uint32_t x0[16], x1[16];
      ldTile128(x0, x1, uXw, wiwE, lnE);
      __syncwarp();
      float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
      const uint32_t stRow = (uint32_t)(16 * wiwE + (lnE & 15));
      const uint32_t stRsw = stRow & 7u, stHi16 = (uint32_t)(lnE >> 4), stRb = uXw + stRow * 128u;
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        const int nb0 = 2 * ks, nb1 = nb0 + 1;
        const uint32_t v0a = packB(fmaf(acc[4 * nb0], p.inv2, bflo(x0[nb0])), fmaf(acc[4 * nb0 + 1], p.inv2, bfhi(x0[nb0])));
        const uint32_t v1a = packB(fmaf(acc[4 * nb0 + 2], p.inv2, bflo(x1[nb0])), fmaf(acc[4 * nb0 + 3], p.inv2, bfhi(x1[nb0])));
        const uint32_t v0b = packB(fmaf(acc[4 * nb1], p.inv2, bflo(x0[nb1])), fmaf(acc[4 * nb1 + 1], p.inv2, bfhi(x0[nb1])));
        const uint32_t v1b = packB(fmaf(acc[4 * nb1 + 2], p.inv2, bflo(x1[nb1])), fmaf(acc[4 * nb1 + 3], p.inv2, bfhi(x1[nb1])));
        const uint32_t ch = (uint32_t)(2 * (ks & 3)) + stHi16;
        asm volatile("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1,%2,%3,%4};\n"
                     :: "r"(stRb + (uint32_t)(ks >> 2) * 8192u + ((ch ^ stRsw) << 4)),
                        "r"(v0a), "r"(v1a), "r"(v0b), "r"(v1b) : "memory");
        const float a0 = bflo(v0a), a1 = bfhi(v0a), a2 = bflo(v0b), a3 = bfhi(v0b);
        const float b0v = bflo(v1a), b1v = bfhi(v1a), b2v = bflo(v1b), b3v = bfhi(v1b);
        sa += (a0 + a1) + (a2 + a3);
        va = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, va))));
        sb += (b0v + b1v) + (b2v + b3v);
        vb = fmaf(b0v, b0v, fmaf(b1v, b1v, fmaf(b2v, b2v, fmaf(b3v, b3v, vb))));
        x0[nb0] = packH(a0, a1); x1[nb0] = packH(b0v, b1v);
        x0[nb1] = packH(a2, a3); x1[nb1] = packH(b2v, b3v);
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      barSync(1 + cw);
      if (elect && valid) {
        const uint64_t pOutPol = goutL2Pol(p.pOutProp);
        const CUtensorMap* mpStore = &p.mp;
        if constexpr (EDGE) { if (isEdge) mpStore = &p.mpEdge; }
#pragma unroll
        for (int sl = 0; sl < 2; ++sl)
          tma3StoreHint(mpStore, uXw + sl * 8192, 64 * sl, b0, rowI0, pOutPol);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }

      sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
      sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
      va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
      vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
      const float meanA = sa * (1.f / gout90::C), meanB = sb * (1.f / gout90::C);
      const float rA = rsqrtf(fmaxf(fmaf(-meanA, meanA, va * (1.f / gout90::C)), 0.f) + 1e-5f);
      const float rB = rsqrtf(fmaxf(fmaf(-meanB, meanB, vb * (1.f / gout90::C)), 0.f) + 1e-5f);
      const uint32_t rAh = packH(rA, rA), rBh = packH(rB, rB);
      const float2 rAf = __half22float2(*reinterpret_cast<const __half2*>(&rAh));
      const float2 rBf = __half22float2(*reinterpret_cast<const __half2*>(&rBh));
      const float shA = -meanA * rAf.x, shB = -meanB * rBf.x;
      const bool badA = !(va < 4.29e9f && fabsf(shA) <= 8.f);
      const bool badB = !(vb < 4.29e9f && fabsf(shB) <= 8.f);
      if (valid && rowI < p.n && ((badA && jA < p.n) || (badB && jB < p.n))) atomicExch(p.w1Ovf, 1u);
      const uint32_t mArAh = packH(shA + 0.25f, shA + 0.25f), mBrBh = packH(shB + 0.25f, shB + 0.25f);

      uint32_t faTmp[8][4];
      if (!p.lnhW) {
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
          uint32_t a0, b0v, a1, b1v;
          asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(a0)  : "r"(x0[2 * ks]),     "r"(rAh), "r"(mArAh));
          asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(b0v) : "r"(x1[2 * ks]),     "r"(rBh), "r"(mBrBh));
          asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(a1)  : "r"(x0[2 * ks + 1]), "r"(rAh), "r"(mArAh));
          asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(b1v) : "r"(x1[2 * ks + 1]), "r"(rBh), "r"(mBrBh));
          faTmp[ks][0] = e8x2h(a0); faTmp[ks][1] = e8x2h(b0v); faTmp[ks][2] = e8x2h(a1); faTmp[ks][3] = e8x2h(b1v);
        }
      } else {
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
          asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(faTmp[ks][0]) : "r"(x0[2 * ks]),     "r"(rAh), "r"(mArAh));
          asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(faTmp[ks][1]) : "r"(x1[2 * ks]),     "r"(rBh), "r"(mBrBh));
          asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(faTmp[ks][2]) : "r"(x0[2 * ks + 1]), "r"(rAh), "r"(mArAh));
          asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(faTmp[ks][3]) : "r"(x1[2 * ks + 1]), "r"(rBh), "r"(mBrBh));
        }
#pragma unroll
        for (int nb = 0; nb < 2; ++nb) {
          uint32_t w[16];
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            const uint4 v = __ldg(p.lnhW + (nb * 4 + u) * 32 + (gE * 4 + qE));
            w[4 * u + 0] = v.x; w[4 * u + 1] = v.y; w[4 * u + 2] = v.z; w[4 * u + 3] = v.w;
          }
          la[nb][0] = la[nb][1] = la[nb][2] = la[nb][3] = 0.f;
#pragma unroll
          for (int ks = 0; ks < 8; ++ks)
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(la[nb][0]), "+f"(la[nb][1]), "+f"(la[nb][2]), "+f"(la[nb][3])
                         : "r"(faTmp[ks][0]), "r"(faTmp[ks][1]), "r"(faTmp[ks][2]), "r"(faTmp[ks][3]), "r"(w[2 * ks]), "r"(w[2 * ks + 1]));
        }
#pragma unroll
        for (int ks = 0; ks < 8; ++ks)
#pragma unroll
          for (int r = 0; r < 4; ++r) faTmp[ks][r] = e8x2h(faTmp[ks][r]);
      }
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) {
        fa8[jj][0] = faTmp[2 * jj][0]     | (faTmp[2 * jj][2]     << 16);
        fa8[jj][1] = faTmp[2 * jj][1]     | (faTmp[2 * jj][3]     << 16);
        fa8[jj][2] = faTmp[2 * jj + 1][0] | (faTmp[2 * jj + 1][2] << 16);
        fa8[jj][3] = faTmp[2 * jj + 1][1] | (faTmp[2 * jj + 1][3] << 16);
      }
    }

    // ---- Phase 4: Next-block outgoing tin90 (E4M3 W_tin via WR_O ring) + overlapped LNH global stores
    float mA = 0.f, mB = 0.f;
    if (!p.mask) {
      mA = (rowI < p.n && jA < p.n) ? 1.f : 0.f;
      mB = (rowI < p.n && jB < p.n) ? 1.f : 0.f;
    } else if (rowI < p.n) {
      if (jA < p.n) mA = p.mask[(size_t)rowI * p.n + jA];
      if (jB < p.n) mB = p.mask[(size_t)rowI * p.n + jB];
    }
    const uint32_t hmA = packH(0.5f * mA, 0.5f * mA), hmB = packH(0.5f * mB, 0.5f * mB);

    auto storeLnh = [&]() __attribute__((always_inline)) {
      if (p.lnhW && valid && rowI < p.n) {
        const size_t posA = (size_t)rowI * p.n + jA;
        const size_t posB = (size_t)rowI * p.n + jB;
        if (p.lnhOut16) {
          constexpr float L2E = 1.4426950408889634f;
#pragma unroll
          for (int nb = 0; nb < 2; ++nb) {
            half* o = p.lnhOut16 + (size_t)(8 * nb + 2 * qE) * (size_t)p.lnhStride;
            if (jA < p.n) { o[posA] = __float2half_rn(la[nb][0] * L2E); o[(size_t)p.lnhStride + posA] = __float2half_rn(la[nb][1] * L2E); }
            if (jB < p.n) { o[posB] = __float2half_rn(la[nb][2] * L2E); o[(size_t)p.lnhStride + posB] = __float2half_rn(la[nb][3] * L2E); }
          }
        } else {
#pragma unroll
          for (int nb = 0; nb < 2; ++nb) {
            float* o = p.lnhOut + (size_t)(8 * nb + 2 * qE) * (size_t)p.lnhStride;
            if (jA < p.n) { o[posA] = la[nb][0]; o[(size_t)p.lnhStride + posA] = la[nb][1]; }
            if (jB < p.n) { o[posB] = la[nb][2]; o[(size_t)p.lnhStride + posB] = la[nb][3]; }
          }
        }
      }
    };

    auto planes64H = [&](auto pcTag, const uint32_t* hacc, uint32_t uDst) __attribute__((always_inline)) {
      constexpr int pc = decltype(pcTag)::value, Gp = pc >> 1, n4 = (pc & 1) * 4, blk = pc >> 2;
      const uint32_t mrow = lnE & 7, mch = mrow >> 1;
      uint32_t wAB[4];
      auto gateE8H = [](uint32_t p2, uint32_t g2, uint32_t hm) -> uint16_t {
        uint32_t tv, r;
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(tv) : "r"(g2));
        asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(tv) : "r"(tv), "r"(hm));
        asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(p2), "r"(tv));
        uint16_t e;
        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e) : "r"(r));
        return e;
      };
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        const uint16_t eA = gateE8H(hacc[2 * m],     hacc[2 * (m + 4)],     hmA);
        const uint16_t eB = gateE8H(hacc[2 * m + 1], hacc[2 * (m + 4) + 1], hmB);
        wAB[m] = (uint32_t)eA | ((uint32_t)eB << 16);
      }
      uint32_t pk[4];
#pragma unroll
      for (int m = 0; m < 4; ++m) pk[m] = __byte_perm(wAB[m], wAB[m ^ 1], 0x7520u);
      const uint32_t ch = (4u * (uint32_t)(lnE >> 3) + mch) ^ (4u * (mrow & 1));
      uint32_t col16 = (uint32_t)wiwE ^ ((ch >> 1) & 3u);
      if constexpr (EDGE) { if (isEdge) col16 = (uint32_t)wiwE; }
      const uint32_t at = ((mrow & 1) ? 4096u : 0u) + 64u * ch + 16u * col16 + 2048u * (uint32_t)(Gp & 1) + 256u * (uint32_t)n4;
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n"
                   :: "r"(uDst + at), "r"(pk[0]), "r"(pk[1]), "r"(pk[2]), "r"(pk[3]) : "memory");
      if constexpr (pc == 3 || pc == 7) {
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        barSync(1 + cw);
        if (elect && valid) {
          const CUtensorMap *maUse = &p.ma, *mbUse = &p.mb;
          if constexpr (EDGE) { if (isEdge) { maUse = &p.maEdge; mbUse = &p.mbEdge; } }
          store3(maUse, uDst,         b0, rowI0, 64 * blk);
          store3(mbUse, uDst + 4096u, b0, rowI0, 64 * blk);
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        }
      }
    };

    const uint64_t dw0 = desc(su(smem + L::WR_O)), dw1 = desc(su(smem + L::WR_O) + 16384u);
    const uint32_t lo0 = (uint32_t)dw0, hi0 = (uint32_t)(dw0 >> 32);
    const uint32_t lo1 = (uint32_t)dw1, hi1 = (uint32_t)(dw1 >> 32);
    uint32_t accH[32], accBH[32];
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) fenceR4(fa8[jj]);
    auto prod128 = [&](uint32_t (&d)[32], uint32_t lo, uint32_t hi) __attribute__((always_inline)) {
      wgFence();
      mma128e8hz<0>(d, fa8[0], lo, hi); mma128e8h<32>(d, fa8[1], lo, hi);
      mma128e8h<64>(d, fa8[2], lo, hi); mma128e8h<96>(d, fa8[3], lo, hi);
      wgCommit();
    };
    barWait(wFull + 0, 0);
    prod128(accH, lo0, hi0);
    barWait(wFull + 1, 0);
    prod128(accBH, lo1, hi1);
    storeLnh();
    wgWait1(); fenceR32(accH);
    __syncwarp(); if (lane == 0) barArrive(wEmpty + 0);
    if (elect) {
      asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      if constexpr (X_E8) {
        if (it + 1 < nIter) {
          bool nextValid;
          const int nextT = tileAt(it + 1, cw, nextValid);
          if (!nar || nextValid) loadX(nextT);
        }
      }
    }
    barSync(1 + cw);
    planes64H(std::integral_constant<int, 0>{}, accH, uXw + 8192u);
    planes64H(std::integral_constant<int, 1>{}, accH + 16, uXw + 8192u);
    wgWait0(); fenceR32(accBH);
    __syncwarp(); if (lane == 0) barArrive(wEmpty + 1);
    barWait(wFull + 0, 1);
    prod128(accH, lo0, hi0);
    planes64H(std::integral_constant<int, 2>{}, accBH, uXw + 8192u);
    planes64H(std::integral_constant<int, 3>{}, accBH + 16, uXw + 8192u);
    barWait(wFull + 1, 1);
    prod128(accBH, lo1, hi1);
    wgWait1(); fenceR32(accH);
    __syncwarp(); if (lane == 0) barArrive(wEmpty + 0);
    if (elect) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
    barSync(1 + cw);
    planes64H(std::integral_constant<int, 4>{}, accH, uXw + 8192u);
    planes64H(std::integral_constant<int, 5>{}, accH + 16, uXw + 8192u);
    wgWait0(); fenceR32(accBH);
    __syncwarp(); if (lane == 0) barArrive(wEmpty + 1);
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) fenceR4(fa8[jj]);
    planes64H(std::integral_constant<int, 6>{}, accBH, uXw + 8192u);
    planes64H(std::integral_constant<int, 7>{}, accBH + 16, uXw + 8192u);
  }
  if (elect) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
#else
  if (threadIdx.x == 0) __trap();
#endif
}
#else
;
#endif
#endif

#if LF_ROWCOL8 && !defined(LF_AF3_MAIN_TU) && !defined(LF_PAIR90_TU_SPLIT)
// Try grouping the four K=32 instructions of an existing half-accumulating
// product in one asm, as in DUKECHRIS #1525 on opus-55-opt-h100. Bit 1
// selects the pair transition and bit 2 the next outgoing triangle input.
// Keep both descriptor words from tr90::desc and all waits at the caller.
#ifndef LF_GT3B_CHAIN
#define LF_GT3B_CHAIN 0
#endif
#if LF_GT3B_CHAIN < 0 || LF_GT3B_CHAIN > 3
#error "LF_GT3B_CHAIN must be in 0..3"
#endif
#if (LF_GT3B_CHAIN & 1) && LF_GIN90 && defined(__CUDA_ARCH_FEAT_SM90_ALL)
TR90_DEVI void gt3bChain128(uint32_t (&d)[32], const uint32_t (&a)[4][4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l1, l2, l3;\n.reg .b64 d0, d1, d2, d3;\n"
    "add.u32 l1, %48, 2;\nadd.u32 l2, %48, 4;\nadd.u32 l3, %48, 6;\n"
    "mov.b64 d0, {%48, %49};\nmov.b64 d1, {l1, %49};\nmov.b64 d2, {l2, %49};\nmov.b64 d3, {l3, %49};\n"
    "wgmma.fence.sync.aligned;\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, d0, 0, 1, 1;\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%36,%37,%38,%39}, d1, 1, 1, 1;\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%40,%41,%42,%43}, d2, 1, 1, 1;\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%44,%45,%46,%47}, d3, 1, 1, 1;\n"
    "wgmma.commit_group.sync.aligned;\n}\n"
    : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]),
      "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15]),
      "=r"(d[16]), "=r"(d[17]), "=r"(d[18]), "=r"(d[19]), "=r"(d[20]), "=r"(d[21]), "=r"(d[22]), "=r"(d[23]),
      "=r"(d[24]), "=r"(d[25]), "=r"(d[26]), "=r"(d[27]), "=r"(d[28]), "=r"(d[29]), "=r"(d[30]), "=r"(d[31])
    : "r"(a[0][0]), "r"(a[0][1]), "r"(a[0][2]), "r"(a[0][3]),
      "r"(a[1][0]), "r"(a[1][1]), "r"(a[1][2]), "r"(a[1][3]),
      "r"(a[2][0]), "r"(a[2][1]), "r"(a[2][2]), "r"(a[2][3]),
      "r"(a[3][0]), "r"(a[3][1]), "r"(a[3][2]), "r"(a[3][3]),
      "r"(lo), "r"(hi) : "memory");
}
#endif
#if (LF_GT3B_CHAIN & 2) && LF_GIN90 && defined(__CUDA_ARCH_FEAT_SM90_ALL)
TR90_DEVI void gt3bChain64(uint32_t (&d)[16], const uint32_t (&a)[4][4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l1, l2, l3;\n.reg .b64 d0, d1, d2, d3;\n"
    "add.u32 l1, %32, 2;\nadd.u32 l2, %32, 4;\nadd.u32 l3, %32, 6;\n"
    "mov.b64 d0, {%32, %33};\nmov.b64 d1, {l1, %33};\nmov.b64 d2, {l2, %33};\nmov.b64 d3, {l3, %33};\n"
    "wgmma.fence.sync.aligned;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, d0, 0, 1, 1;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%20,%21,%22,%23}, d1, 1, 1, 1;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%24,%25,%26,%27}, d2, 1, 1, 1;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%28,%29,%30,%31}, d3, 1, 1, 1;\n"
    "wgmma.commit_group.sync.aligned;\n}\n"
    : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]),
      "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15])
    : "r"(a[0][0]), "r"(a[0][1]), "r"(a[0][2]), "r"(a[0][3]),
      "r"(a[1][0]), "r"(a[1][1]), "r"(a[1][2]), "r"(a[1][3]),
      "r"(a[2][0]), "r"(a[2][1]), "r"(a[2][2]), "r"(a[2][3]),
      "r"(a[3][0]), "r"(a[3][1]), "r"(a[3][2]), "r"(a[3][3]),
      "r"(lo), "r"(hi) : "memory");
}
#endif

// ---- goutTrans3BothK: parallel Row+Col pair-attention output + pairTransition (+ optional next-block outgoing tin90 & inline LNH).
// Built on goutTrans3K / goutTrans3TinK (LayT3W2, 0 B extra SMEM, after bio-rat #1234 & WARP):
//   - Reads pair Z_2 contiguously once; shared single exact FP32 LN1(Z_2) feeds both Wg_row (WR_O) and Wg_col (resident sWg).
//   - Loads X_row (8 KiB contiguous) into uXw+0 and X_col (8 KiB transposed) into uXw+8192 under one xFull barrier.
//   - Accumulates dZ_row (Wout_row via WR_O) + dZ_col (resident sWout, SD=1) directly in FP32 acc[64] via exact power-of-2 ratio.
//   - Exact FP32 LN2(Z_3) -> W1 (F16) + SwiGLU + resident W2 (FP32) -> Z_4 contiguous TMA store (+ optional exact FP32 LN_tin + W_tin + LNH).
template <typename PT, bool FUSE_TIN>
__global__ void __launch_bounds__(LayT3W2::NTHR, 1) goutTrans3BothK(const __grid_constant__ PT p)
#if LF_OWN(0)
{
#if LF_GIN90 && defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using namespace tr90;
  using L = LayT3W2;
  constexpr bool EDGE = std::is_base_of_v<ParamsTTin8BothE, PT>;
#if LF_RF3_ROWCOL8
  constexpr bool BIASED = bothBiased<PT>;
#else
  constexpr bool BIASED = false;
#endif
  constexpr int NHW = (tr90::I / tr90::BH) / 2;
  constexpr int WTIN_PAIRS = FUSE_TIN ? 2 : 0;
  constexpr int BOTH_STEP = 1 + NHW + WTIN_PAIRS;  // 5 (unfused) or 7 (fused tin90); odd -> phase uses (wStep + s) & 1u
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sWout = smem + L::WOUT_O;
  uint8_t* sWg   = smem + L::WG_O;
  float* sGmTF   = reinterpret_cast<float*>(smem + L::F_O) + 2 * gout90::C;
  float* sBtTF   = sGmTF + gout90::C;
#if LF_RF3_ROWCOL8
  [[maybe_unused]] float* sGbAcc = reinterpret_cast<float*>(smem + L::F_O);   // gate biases, [0, C): row, [C, 2C): column
  [[maybe_unused]] float* sObAcc = reinterpret_cast<float*>(smem + L::OB_O);  // row + column output bias
#else
  [[maybe_unused]] float* sGbAcc = nullptr;
  [[maybe_unused]] float* sObAcc = nullptr;
#endif
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t *xFull = bars, *pFull = bars + L::NCWG, *pEmpty = pFull + 1;
  uint64_t *wFull = pEmpty + 1, *wEmpty = wFull + L::NSLOT, *wRes = wEmpty + L::NSLOT;
  uint64_t *readyW2 = wRes + 1;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  auto tileOf = [&](int t, bool& isEdge, int& ar, int& b0) __attribute__((always_inline)) {
    isEdge = false;
    if constexpr (EDGE) {
      if (t >= p.bodyTiles) {
        isEdge = true;
        const int et = t - p.bodyTiles;
        if (p.ec == 1) { ar = et * p.er; b0 = p.tilesRow * 64; }
        else { const int eg = et / 3; ar = eg * 4; b0 = p.tilesRow * 64 + (et - eg * 3) * 16; }
        return;
      }
    }
    const uint32_t ut = (uint32_t)t, d = (uint32_t)p.tilesRow;
    const uint32_t qq = ut / d;
    ar = (int)qq; b0 = (int)(ut - qq * d) * 64;
  };
  auto iterInfo = [&](int& nIterOut, int& narFullOut, int& narLastOut, int& narT0Out) __attribute__((always_inline)) {
    const int stride = (int)gridDim.x, first = (int)blockIdx.x;
    const bool nar = p.narrow != 0;
    narFullOut = nar ? p.tiles / (L::NCWG * stride) : 0;
    const int narRem = p.tiles - narFullOut * L::NCWG * stride, narBase = narRem / stride, narExtra = narRem - narBase * stride;
    narLastOut = narBase + (first < narExtra ? 1 : 0);
    narT0Out = narFullOut * L::NCWG * stride + first * narBase + min(first, narExtra);
    nIterOut = nar ? narFullOut + (narLastOut > 0 ? 1 : 0)
                   : (first < p.pairs ? (p.pairs - first + stride - 1) / stride : 0);
  };

  const float actScT = fminf(16.f, 8192.f * p.inv1);
  if (tid < gout90::C) {
    sGmTF[tid] = actScT * p.gmT[tid];
    sBtTF[tid] = actScT * p.btT[tid];
  }
  if constexpr (BIASED) {
    // (each bias is the start value of its product's FP32 accumulator, in that product's units: the gate logit is
    // 2 hg acc, so gb / (2 hg); the column Wout sum is scaled by e8io, then by e8ioRow / e8io with the row sum added)
    if (tid < gout90::C) {
      sGbAcc[tid] = p.gbRow ? __ldg(p.gbRow + tid) / (2.f * p.e8hgRow) : 0.f;
      sGbAcc[gout90::C + tid] = p.gbCol ? __ldg(p.gbCol + tid) / (2.f * p.e8hg) : 0.f;
      sObAcc[tid] = ((p.obRow ? __ldg(p.obRow + tid) : 0.f) + (p.obCol ? __ldg(p.obCol + tid) : 0.f)) / p.e8io;
    }
  }
  if (tid == 0) {
    for (int c = 0; c < L::NCWG; ++c) barInit(xFull + c, 1);
    barInit(pFull, 1); barInit(pEmpty, 4 * L::NCWG);
    for (int s = 0; s < L::NSLOT; ++s) { barInit(wFull + s, 1); barInit(wEmpty + s, 4 * L::NCWG); }
    barInit(wRes, 1); barInit(readyW2, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wRes, 32768);
    tma3(su(sWout), &p.mw,  wRes, 0, 0);
    tma3(su(sWg),   &p.mwg, wRes, 0, 0);
  }
  __syncthreads();
  if (!p.prePair) { PDL_WAIT(); PDL_TRIGGER(); }

  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    int nIter = 0, narFull = 0, narLast = 0, narT0 = 0;
    iterInfo(nIter, narFull, narLast, narT0);
    const bool nar = p.narrow != 0;
    const int stride = (int)gridDim.x, first = (int)blockIdx.x;
    auto tileAt0 = [&](int it, int c, bool& valid) __attribute__((always_inline)) {
      int t;
      if (nar && it >= narFull) { t = narT0 + c; valid = c < narLast; }
      else { t = L::NCWG * (first + it * stride) + c; valid = t < p.tiles; }
      return min(t, p.tiles - 1);
    };
    if (warp == 0 && lane == 0) {
      for (int it = 0; it < nIter; ++it) {
        if (it >= 1) barWait(pEmpty, (it - 1) & 1);
        bool pv[L::NCWG]; int pt[L::NCWG], nv = 0;
#pragma unroll
        for (int c = 0; c < L::NCWG; ++c) { pt[c] = tileAt0(it, c, pv[c]); if (!nar) pv[c] = true; nv += pv[c] ? 1 : 0; }
        barExpect(pFull, nv * L::HTILE);
#pragma unroll
        for (int c = 0; c < L::NCWG; ++c) {
          if (!pv[c]) continue;
          const int t = pt[c];
          bool isEdge; int ar = 0, b0 = 0;
          tileOf(t, isEdge, ar, b0);
          const uint32_t dst = su(smem + L::P_O) + (uint32_t)(c * L::HTILE);
          const CUtensorMap* mpUse = &p.mp;
          if constexpr (EDGE) { if (isEdge) mpUse = &p.mpEdge; }
#pragma unroll
          for (int sl = 0; sl < 2; ++sl)
            asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                         :: "r"(dst + sl * 8192), "l"(mpUse), "r"(su(pFull)), "r"(64 * sl), "r"(b0), "r"(p.a0 + ar) : "memory");
        }
      }
    } else if (warp == 1) {
      if (p.prePair) { PDL_WAIT(); PDL_TRIGGER(); }
    } else if (warp == 2 && lane == 0) {
      const uint32_t totalU = (uint32_t)nIter * (uint32_t)BOTH_STEP;
      const uint32_t wr0 = su(smem + L::WR_O);
      for (uint32_t u = 0; u < totalU; ++u) {
        const int st = (int)(u % (uint32_t)BOTH_STEP);
        const uint32_t phE = (u - 1u) & 1u;
        if (u > 0) barWait(wEmpty + 0, phE);
        barExpect(wFull + 0, 16384);
        if (st == 0) {
          tma3(wr0, &p.mwgRow, wFull + 0, 0, 0);
        } else if (st <= NHW) {
          tma3(wr0, &p.m1p, wFull + 0, 0, 256 * (st - 1));
        } else if constexpr (FUSE_TIN) {
          tma3(wr0, &p.mwtin, wFull + 0, 0, 256 * (st - 1 - NHW));
        }
        if (u > 0) barWait(wEmpty + 1, phE);
        barExpect(wFull + 1, 16384);
        if (st == 0) {
          tma3(wr0 + 16384u, &p.mwRow, wFull + 1, 0, 0);
        } else if (st <= NHW) {
          tma3(wr0 + 16384u, &p.m1p, wFull + 1, 0, 256 * (st - 1) + 128);
        } else if constexpr (FUSE_TIN) {
          tma3(wr0 + 16384u, &p.mwtin, wFull + 1, 0, 256 * (st - 1 - NHW) + 128);
        }
      }
    } else if (warp == 3 && lane == 0 && nIter > 0) {
      barExpect(readyW2, 65536);
      const uint32_t dstW2 = su(smem + L::W2_O);
#pragma unroll
      for (int j = 0; j < NHW; ++j) tma3(dstW2 + (uint32_t)j * 16384u, &p.m2e, readyW2, 0, 128 * j);
    }
    __syncwarp();
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n" ::: "memory");
  int nIter = 0, narFull = 0, narLast = 0, narT0 = 0;
  iterInfo(nIter, narFull, narLast, narT0);
  const bool nar = p.narrow != 0;
  const int stride = (int)gridDim.x, first = (int)blockIdx.x;
  auto tileAt = [&](int it, int c, bool& valid) __attribute__((always_inline)) {
    int t;
    if (nar && it >= narFull) { t = narT0 + c; valid = c < narLast; }
    else { t = L::NCWG * (first + it * stride) + c; valid = t < p.tiles; }
    return min(t, p.tiles - 1);
  };
  const int cw = wg - 1;
  const bool elect = (warp & 3) == 0 && lane == 0;
  const uint64_t xPol = goutL2Pol(p.xProp);
  if (elect && p.prePair) PDL_WAIT();
  barWait(wRes, 0);

  auto store3 = [&](const CUtensorMap* m, uint32_t src, int c0, int c1, int c2) __attribute__((always_inline)) {
    asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                 :: "l"(m), "r"(src), "r"(c0), "r"(c1), "r"(c2) : "memory");
  };

  for (int it = 0; it < nIter; ++it) {
    const uint32_t wStep0 = (uint32_t)it * (uint32_t)BOTH_STEP;
    bool valid;
    const int tIdx = tileAt(it, cw, valid);
    if (nar && !valid) {
      barWait(pFull, it & 1);
      __syncwarp();
      if (lane == 0) barArrive(pEmpty);
      // Step 0: [Wg_row, Wout_row]
      barWait(wFull + 0, wStep0 & 1u);
      __syncwarp(); if (lane == 0) barArrive(wEmpty + 0);
      barWait(wFull + 1, wStep0 & 1u);
      __syncwarp(); if (lane == 0) barArrive(wEmpty + 1);
#pragma unroll 1
      for (int j = 0; j < NHW; ++j) {
        const uint32_t phW = (wStep0 + 1u + (uint32_t)j) & 1u;
        barWait(wFull + 0, phW);
        if (it == 0 && j == 0) barWait(readyW2, 0);
        barWait(wFull + 1, phW);
        __syncwarp(); if (lane == 0) barArrive(wEmpty + 0);
        __syncwarp(); if (lane == 0) barArrive(wEmpty + 1);
      }
      if constexpr (FUSE_TIN) {
#pragma unroll
        for (int tp = 0; tp < WTIN_PAIRS; ++tp) {
          const uint32_t phT = (wStep0 + 1u + (uint32_t)NHW + (uint32_t)tp) & 1u;
          barWait(wFull + 0, phT);
          __syncwarp(); if (lane == 0) barArrive(wEmpty + 0);
          barWait(wFull + 1, phT);
          __syncwarp(); if (lane == 0) barArrive(wEmpty + 1);
        }
      }
      barSync(1 + cw);
      continue;
    }

    int wiw = warp & 3, ln = lane;
    asm volatile("" : "+r"(wiw), "+r"(ln));
    const uint32_t uPw = su(smem + L::P_O + cw * L::HTILE);
    const uint32_t uXw = su(smem + L::XY_O + cw * L::HTILE);

    if (elect) {
      if (it > 0) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      bool ie; int arL = 0, b0L = 0;
      tileOf(tIdx, ie, arL, b0L);
      barExpect(xFull + cw, 16384u);
      if constexpr (EDGE) {
        if (ie) {
          // X_row: contiguous {128, ew, er} into uXw + 0
          tma3LoadHint(uXw, &p.mxRowEdge, xFull + cw, 0, b0L, arL, xPol);
          // X_col: transposed {128, 1, ew} x er into uXw + 8192
          const uint32_t rStride = p.er == 2 ? 4096u : 2048u;
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            if (r >= p.er) break;
            tma3LoadHint(uXw + 8192u + (uint32_t)r * rStride, &p.mxEdge, xFull + cw, 0, arL + r, b0L, xPol);
          }
        } else {
          tma3LoadHint(uXw,         &p.mxRow, xFull + cw, 0, b0L, arL, xPol);
          tma3LoadHint(uXw + 8192u, &p.mx,    xFull + cw, 0, arL, b0L, xPol);
        }
      } else {
        tma3LoadHint(uXw,         &p.mxRow, xFull + cw, 0, b0L, arL, xPol);
        tma3LoadHint(uXw + 8192u, &p.mx,    xFull + cw, 0, arL, b0L, xPol);
      }
    }

    uint32_t fa8[FUSE_TIN ? 4 : 1][4];
    float la[FUSE_TIN ? 2 : 1][4];
    uint32_t w1Peak[2] = {0u, 0u};
    {
      // ---- Phase 1a: Shared exact FP32 LN1(Z_2) -> Wg_row (WR_O+0) & Wg_col (sWg) -> gate X_row & X_col
      barWait(pFull, it & 1);
      uint32_t go8[4][4];
#pragma unroll
      for (int e = 0; e < 4; ++e) { go8[e][0] = 0u; go8[e][1] = 0u; go8[e][2] = 0u; go8[e][3] = 0u; }
      {
        uint32_t x0[16], x1[16];
        ldTile128(x0, x1, uPw, wiw, ln);
        float s0 = 0.f, s1 = 0.f, q0 = 0.f, q1 = 0.f;
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const float a = bflo(x0[nb]), b = bfhi(x0[nb]), c = bflo(x1[nb]), d = bfhi(x1[nb]);
          s0 += a + b; s1 += c + d;
          q0 = fmaf(a, a, q0); q0 = fmaf(b, b, q0); q1 = fmaf(c, c, q1); q1 = fmaf(d, d, q1);
        }
        s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
        q0 += __shfl_xor_sync(0xffffffffu, q0, 1); q0 += __shfl_xor_sync(0xffffffffu, q0, 2);
        q1 += __shfl_xor_sync(0xffffffffu, q1, 1); q1 += __shfl_xor_sync(0xffffffffu, q1, 2);
        const float m0 = s0 * (1.f / gout90::C), m1 = s1 * (1.f / gout90::C);
        const float i0 = 16.f * rsqrtf(fmaxf(fmaf(q0, 1.f / gout90::C, -m0 * m0), 0.f) + p.eps);
        const float i1 = 16.f * rsqrtf(fmaxf(fmaf(q1, 1.f / gout90::C, -m1 * m1), 0.f) + p.eps);
        const float n0 = fmaf(-m0, i0, 4.f), n1 = fmaf(-m1, i1, 4.f);
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const int st = nb >> 2, hh = (nb >> 1) & 1, sh = 16 * (nb & 1);
          go8[st][2 * hh]     |= e8x2(fmaf(bflo(x0[nb]), i0, n0), fmaf(bfhi(x0[nb]), i0, n0)) << sh;
          go8[st][2 * hh + 1] |= e8x2(fmaf(bflo(x1[nb]), i1, n1), fmaf(bfhi(x1[nb]), i1, n1)) << sh;
        }
      }
      auto gateX8 = [&](uint32_t uBase, float hg, const float (&a)[64], uint32_t (&dst)[4][4], bool storeInPlace) __attribute__((always_inline)) {
        int wiwG = warp & 3, lnG = lane;
        asm volatile("" : "+r"(wiwG), "+r"(lnG));
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          uint32_t m0, m1, m2, m3;
          const uint32_t row = 16 * wiwG + (lnG & 15);
          const uint32_t col = st * 32 + (lnG >> 4) * 16;
          const uint32_t ptr = uBase + swz(row, col);
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(m0), "=r"(m1), "=r"(m2), "=r"(m3) : "r"(ptr) : "memory");
          const uint32_t xA[2] = { m0, m2 }, xB[2] = { m1, m3 };
          uint32_t o0 = 0u, o1 = 0u, o2 = 0u, o3 = 0u;
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int nb0 = 4 * st + 2 * hh;
            uint32_t t0a, t0b, t1a, t1b, h0a, h0b, h1a, h1b, g0a, g0b, g1a, g1b;
            const uint32_t v0a = packH(hg * a[4 * nb0],           hg * a[4 * nb0 + 1]);
            const uint32_t v0b = packH(hg * a[4 * nb0 + 2],       hg * a[4 * nb0 + 3]);
            const uint32_t v1a = packH(hg * a[4 * (nb0 + 1)],     hg * a[4 * (nb0 + 1) + 1]);
            const uint32_t v1b = packH(hg * a[4 * (nb0 + 1) + 2], hg * a[4 * (nb0 + 1) + 3]);
            asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t0a) : "r"(v0a));
            asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t0b) : "r"(v0b));
            asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t1a) : "r"(v1a));
            asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t1b) : "r"(v1b));
#if !defined(LF_E8_UNPACK_MOV) || LF_E8_UNPACK_MOV
            asm("{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, %2;\n\tcvt.rn.f16x2.e4m3x2 %0, a;\n\tcvt.rn.f16x2.e4m3x2 %1, b;\n}\n" : "=r"(h0a), "=r"(h1a) : "r"(xA[hh]));
            asm("{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, %2;\n\tcvt.rn.f16x2.e4m3x2 %0, a;\n\tcvt.rn.f16x2.e4m3x2 %1, b;\n}\n" : "=r"(h0b), "=r"(h1b) : "r"(xB[hh]));
#else
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h0a) : "h"((uint16_t)xA[hh]));
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h0b) : "h"((uint16_t)xB[hh]));
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h1a) : "h"((uint16_t)(xA[hh] >> 16)));
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h1b) : "h"((uint16_t)(xB[hh] >> 16)));
#endif
            asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(g0a) : "r"(h0a), "r"(t0a));
            asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(g0b) : "r"(h0b), "r"(t0b));
            asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(g1a) : "r"(h1a), "r"(t1a));
            asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(g1b) : "r"(h1b), "r"(t1b));
            const uint32_t pA = e8x2h(g0a) | (e8x2h(g1a) << 16);
            const uint32_t pB = e8x2h(g0b) | (e8x2h(g1b) << 16);
            if (hh == 0) { o0 = pA; o1 = pB; }
            else         { o2 = pA; o3 = pB; }
          }
          if (storeInPlace) {
            __syncwarp();
            asm volatile("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1,%2,%3,%4};\n"
                         :: "r"(ptr), "r"(o0), "r"(o1), "r"(o2), "r"(o3) : "memory");
          } else {
            dst[st][0] = o0; dst[st][1] = o1; dst[st][2] = o2; dst[st][3] = o3;
          }
        }
      };

      float acc[64];
      // (biased: seed a dead accumulator with its bias before wgmma.fence; the first product then accumulates)
      [[maybe_unused]] auto seedAcc = [&](const float* sB) __attribute__((always_inline)) {
        const int qS = lane & 3;
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const float2 b = ldsF2(sB + 8 * nb + 2 * qS);
          acc[4 * nb] = b.x; acc[4 * nb + 1] = b.y; acc[4 * nb + 2] = b.x; acc[4 * nb + 3] = b.y;
        }
      };
#pragma unroll
      for (int e = 0; e < 4; ++e) fenceR4(go8[e]);
      // Row gate Wg_row from WR_O + 0 -> gate X_row in-place back into uXw + 0
      barWait(wFull + 0, wStep0 & 1u);
      if constexpr (BIASED) seedAcc(sGbAcc);
      wgFence();
      {
        const uint64_t dwgR = desc(su(smem + L::WR_O));
        const uint32_t lo = (uint32_t)dwgR, hi = (uint32_t)(dwgR >> 32);
        if constexpr (BIASED) mma128e8<0, 1>(acc, go8[0], lo, hi); else mma128e8<0, 0>(acc, go8[0], lo, hi);
        mma128e8<32, 1>(acc, go8[1], lo, hi);
        mma128e8<64, 1>(acc, go8[2], lo, hi); mma128e8<96, 1>(acc, go8[3], lo, hi);
      }
      wgCommit();
      wgWait0();
      fenceF(acc);
      __syncwarp(); if (lane == 0) barArrive(wEmpty + 0);
      barWait(xFull + cw, it & 1);
      gateX8(uXw, p.e8hgRow, acc, go8, true);
      // Col gate Wg_col from resident sWg -> gate X_col into go8
      if constexpr (BIASED) seedAcc(sGbAcc + gout90::C);
      wgFence();
      {
        const uint64_t dwg = desc(su(sWg));
        const uint32_t lo = (uint32_t)dwg, hi = (uint32_t)(dwg >> 32);
        if constexpr (BIASED) mma128e8<0, 1>(acc, go8[0], lo, hi); else mma128e8<0, 0>(acc, go8[0], lo, hi);
        mma128e8<32, 1>(acc, go8[1], lo, hi);
        mma128e8<64, 1>(acc, go8[2], lo, hi); mma128e8<96, 1>(acc, go8[3], lo, hi);
      }
      wgCommit();
      wgWait0();
      fenceF(acc);
#pragma unroll
      for (int e = 0; e < 4; ++e) fenceR4(go8[e]);
      gateX8(uXw + 8192u, p.e8hg, acc, go8, false);

      // ---- Phase 1b: Wout_col (resident sWout, SD=0) -> scale by exact power-of-2 ratio -> reload gated X_row -> Wout_row (WR_O + 16384, SD=1)
#pragma unroll
      for (int e = 0; e < 4; ++e) fenceR4(go8[e]);
      if constexpr (BIASED) seedAcc(sObAcc);
      wgFence();
      {
        const uint64_t dw = desc(su(sWout));
        const uint32_t lo = (uint32_t)dw, hi = (uint32_t)(dw >> 32);
        if constexpr (BIASED) mma128e8<0, 1>(acc, go8[0], lo, hi); else mma128e8<0, 0>(acc, go8[0], lo, hi);
        mma128e8<32, 1>(acc, go8[1], lo, hi);
        mma128e8<64, 1>(acc, go8[2], lo, hi); mma128e8<96, 1>(acc, go8[3], lo, hi);
      }
      wgCommit();
      wgWait0();
      fenceF(acc);
#pragma unroll
      for (int e = 0; e < 4; ++e) fenceR4(go8[e]);
      const float cRatio = p.e8io / p.e8ioRow;
#pragma unroll
      for (int e = 0; e < 64; ++e) acc[e] *= cRatio;
      {
        int wiwL = warp & 3, lnL = lane;
        asm volatile("" : "+r"(wiwL), "+r"(lnL));
        const uint32_t rowL = 16 * wiwL + (lnL & 15);
        const uint32_t hiL = (lnL >> 4) * 16;
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          const uint32_t ptr = uXw + swz(rowL, st * 32 + hiL);
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(go8[st][0]), "=r"(go8[st][1]), "=r"(go8[st][2]), "=r"(go8[st][3]) : "r"(ptr) : "memory");
        }
      }
#pragma unroll
      for (int e = 0; e < 4; ++e) fenceR4(go8[e]);
      barWait(wFull + 1, wStep0 & 1u);
      wgFence();
      {
        const uint64_t dwR = desc(su(smem + L::WR_O) + 16384u);
        const uint32_t lo = (uint32_t)dwR, hi = (uint32_t)(dwR >> 32);
        mma128e8<0, 1>(acc, go8[0], lo, hi); mma128e8<32, 1>(acc, go8[1], lo, hi);
        mma128e8<64, 1>(acc, go8[2], lo, hi); mma128e8<96, 1>(acc, go8[3], lo, hi);
      }
      wgCommit();

      // ---- Residual Z_3 = BF16(Z_2 + dZ_row + dZ_col) -> uXw + exact FP32 LN2 -> af8
      wgWait0();
      fenceF(acc);
#pragma unroll
      for (int e = 0; e < 4; ++e) fenceR4(go8[e]);
      __syncwarp(); if (lane == 0) barArrive(wEmpty + 1);
      uint32_t af8[4][4] = {};
      {
        int wiwR = warp & 3, lnR = lane;
        asm volatile("" : "+r"(wiwR), "+r"(lnR));
        const int qR = lnR & 3;
        uint32_t x0[16], x1[16];
        ldTile128(x0, x1, uPw, wiwR, lnR);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncwarp();
        if (lnR == 0) barArrive(pEmpty);
        float s0 = 0.f, s1 = 0.f, q0 = 0.f, q1 = 0.f;
        const float io = p.e8ioRow;
        __syncwarp();
        const uint32_t stRow = (uint32_t)(16 * wiwR + (lnR & 15));
        const uint32_t stRsw = stRow & 7u, stHi16 = (uint32_t)(lnR >> 4), stRb = uXw + stRow * 128u;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const int nb0 = 2 * k, nb1 = nb0 + 1;
          const uint32_t v0a = packB(fmaf(acc[4 * nb0], io, bflo(x0[nb0])), fmaf(acc[4 * nb0 + 1], io, bfhi(x0[nb0])));
          const uint32_t v1a = packB(fmaf(acc[4 * nb0 + 2], io, bflo(x1[nb0])), fmaf(acc[4 * nb0 + 3], io, bfhi(x1[nb0])));
          const uint32_t v0b = packB(fmaf(acc[4 * nb1], io, bflo(x0[nb1])), fmaf(acc[4 * nb1 + 1], io, bfhi(x0[nb1])));
          const uint32_t v1b = packB(fmaf(acc[4 * nb1 + 2], io, bflo(x1[nb1])), fmaf(acc[4 * nb1 + 3], io, bfhi(x1[nb1])));
          x0[nb0] = v0a; x1[nb0] = v1a; x0[nb1] = v0b; x1[nb1] = v1b;
          const uint32_t ch = (uint32_t)(2 * (k & 3)) + stHi16;
          asm volatile("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1,%2,%3,%4};\n"
                       :: "r"(stRb + (uint32_t)(k >> 2) * 8192u + ((ch ^ stRsw) << 4)),
                          "r"(v0a), "r"(v1a), "r"(v0b), "r"(v1b) : "memory");
          s0 += bflo(v0a) + bfhi(v0a); s1 += bflo(v1a) + bfhi(v1a);
          q0 = fmaf(bflo(v0a), bflo(v0a), q0); q0 = fmaf(bfhi(v0a), bfhi(v0a), q0);
          q1 = fmaf(bflo(v1a), bflo(v1a), q1); q1 = fmaf(bfhi(v1a), bfhi(v1a), q1);
          s0 += bflo(v0b) + bfhi(v0b); s1 += bflo(v1b) + bfhi(v1b);
          q0 = fmaf(bflo(v0b), bflo(v0b), q0); q0 = fmaf(bfhi(v0b), bfhi(v0b), q0);
          q1 = fmaf(bflo(v1b), bflo(v1b), q1); q1 = fmaf(bfhi(v1b), bfhi(v1b), q1);
        }
        s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
        q0 += __shfl_xor_sync(0xffffffffu, q0, 1); q0 += __shfl_xor_sync(0xffffffffu, q0, 2);
        q1 += __shfl_xor_sync(0xffffffffu, q1, 1); q1 += __shfl_xor_sync(0xffffffffu, q1, 2);
        const float m0 = s0 * (1.f / gout90::C), m1 = s1 * (1.f / gout90::C);
        const float i0 = rsqrtf(fmaxf(fmaf(q0, 1.f / gout90::C, -m0 * m0), 0.f) + p.eps);
        const float i1 = rsqrtf(fmaxf(fmaf(q1, 1.f / gout90::C, -m1 * m1), 0.f) + p.eps);
        const float n0 = -m0 * i0, n1 = -m1 * i1;
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const float2 gm = ldsF2(sGmTF + 8 * nb + 2 * qR), bt = ldsF2(sBtTF + 8 * nb + 2 * qR);
          const float a0 = fmaf(fmaf(bflo(x0[nb]), i0, n0), gm.x, bt.x), a1 = fmaf(fmaf(bfhi(x0[nb]), i0, n0), gm.y, bt.y);
          const float c0 = fmaf(fmaf(bflo(x1[nb]), i1, n1), gm.x, bt.x), c1 = fmaf(fmaf(bfhi(x1[nb]), i1, n1), gm.y, bt.y);
          const int st = nb >> 2, hh = (nb >> 1) & 1, sh = 16 * (nb & 1);
          af8[st][2 * hh]     |= e8x2(a0, a1) << sh;
          af8[st][2 * hh + 1] |= e8x2(c0, c1) << sh;
        }
      }

      // ---- Phase 2: Transition (W1 F16 + single-commit FP32 resident W2)
#pragma unroll
      for (int e = 0; e < 4; ++e) fenceR4(af8[e]);
      {
        const float inv1Eff = 16.f * p.inv1 / actScT;
        const __half2 hInvH = __float2half2_rn(0.5f * inv1Eff);
        const __half2 uInvH = __float2half2_rn(4.0f * inv1Eff);
        const uint32_t hInvU = *reinterpret_cast<const uint32_t*>(&hInvH);
        const uint32_t uInvU = *reinterpret_cast<const uint32_t*>(&uInvH);
        uint32_t hf8[4] = {0u, 0u, 0u, 0u}, hf8b[4] = {0u, 0u, 0u, 0u};
        const uint32_t sW1 = su(smem + L::WR_O), sW2 = su(smem + L::W2_O);
        auto act4 = [&](const uint32_t* src, uint32_t (&out)[4]) __attribute__((always_inline)) {
          uint32_t e8[8];
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            uint32_t hg, th, sl, u4, pr;
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(hg) : "r"(src[e]), "r"(hInvU));
            asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th) : "r"(hg));
            asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(sl) : "r"(hg), "r"(th));
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(u4) : "r"(src[8 + e]), "r"(uInvU));
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(pr) : "r"(sl), "r"(u4));
            e8[e] = w1Pack(pr, w1Peak[e & 1]);
          }
          out[0] = e8[0] | (e8[2] << 16); out[1] = e8[1] | (e8[3] << 16);
          out[2] = e8[4] | (e8[6] << 16); out[3] = e8[5] | (e8[7] << 16);
        };
#pragma unroll 1
        for (int j = 0; j < NHW; ++j) {
          const uint32_t ph = (wStep0 + 1u + (uint32_t)j) & 1u;
          const uint64_t d3 = desc(sW2 + (uint32_t)j * 16384u);
          const uint32_t lo3 = (uint32_t)d3, hi3 = (uint32_t)(d3 >> 32);
#pragma unroll
          for (int H = 0; H < 2; ++H) {
            barWait(wFull + H, ph);
            const uint64_t dw = desc(sW1 + (uint32_t)H * 16384u);
            const uint32_t lo = (uint32_t)dw, hi = (uint32_t)(dw >> 32);
            uint32_t ab[32];
#if LF_GT3B_CHAIN & 1
            gt3bChain128(ab, af8, lo, hi);
#else
            wgFence();
            mma128e8hz<0>(ab, af8[0], lo, hi); mma128e8h<32>(ab, af8[1], lo, hi);
            mma128e8h<64>(ab, af8[2], lo, hi); mma128e8h<96>(ab, af8[3], lo, hi);
            wgCommit();
#endif
            wgWait0();
            fenceR32(ab); fenceR4(hf8); fenceR4(hf8b);
            __syncwarp(); if (lane == 0) barArrive(wEmpty + H);
            act4(ab, hf8);
            fenceR4(hf8);
            if (H == 0 && it == 0 && j == 0) barWait(readyW2, 0);
            act4(ab + 16, hf8b);
            fenceR4(hf8b);
            wgFence();
            if (H == 0) { downFirstE8<0>(acc, hf8, lo3, hi3, j); mma128e8<32, 1>(acc, hf8b, lo3, hi3); }
            else        { mma128e8<64, 1>(acc, hf8, lo3, hi3);    mma128e8<96, 1>(acc, hf8b, lo3, hi3); }
            wgCommit();
          }
        }
        wgWait0(); fenceF(acc); fenceR4(hf8); fenceR4(hf8b);
      }

      // ---- Phase 3: Transition residual onto pair -> contiguous TMA store (+ optional exact FP32 LN_tin & LNH)
      int wiwE = warp & 3, lnE = lane;
      asm volatile("" : "+r"(wiwE), "+r"(lnE));
      {
        constexpr uint32_t sign = 0x80008000u;
        const uint32_t bad0 = (w1Peak[0] & 0x7c007c00u) + 0x04000400u;
        const uint32_t bad1 = (w1Peak[1] & 0x7c007c00u) + 0x04000400u;
        if (__builtin_expect(valid && (((bad0 | bad1) & sign) != 0u), 0)) {
          bool ieO; int arO = 0, b0O = 0;
          tileOf(tIdx, ieO, arO, b0O);
          int rowIO = p.a0 + arO, jAO = b0O + 16 * wiwE + (lnE >> 2);
          if constexpr (EDGE) {
            if (ieO) {
              rowIO = p.a0 + arO + (p.er == 2 ? (wiwE >> 1) : wiwE);
              jAO   = b0O + (p.er == 2 ? 16 * (wiwE & 1) : 0) + (lnE >> 2);
            }
          }
          if (rowIO < p.n && (((bad0 & sign) && jAO < p.n) || ((bad1 & sign) && (jAO + 8) < p.n)))
            atomicExch(p.w1Ovf, 1u);
        }
      }
      uint32_t x0[16], x1[16];
      ldTile128(x0, x1, uXw, wiwE, lnE);
      __syncwarp();
      float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
      const uint32_t stRow = (uint32_t)(16 * wiwE + (lnE & 15));
      const uint32_t stRsw = stRow & 7u, stHi16 = (uint32_t)(lnE >> 4), stRb = uXw + stRow * 128u;
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        const int nb0 = 2 * ks, nb1 = nb0 + 1;
        const uint32_t v0a = packB(fmaf(acc[4 * nb0], p.inv2, bflo(x0[nb0])), fmaf(acc[4 * nb0 + 1], p.inv2, bfhi(x0[nb0])));
        const uint32_t v1a = packB(fmaf(acc[4 * nb0 + 2], p.inv2, bflo(x1[nb0])), fmaf(acc[4 * nb0 + 3], p.inv2, bfhi(x1[nb0])));
        const uint32_t v0b = packB(fmaf(acc[4 * nb1], p.inv2, bflo(x0[nb1])), fmaf(acc[4 * nb1 + 1], p.inv2, bfhi(x0[nb1])));
        const uint32_t v1b = packB(fmaf(acc[4 * nb1 + 2], p.inv2, bflo(x1[nb1])), fmaf(acc[4 * nb1 + 3], p.inv2, bfhi(x1[nb1])));
        const uint32_t ch = (uint32_t)(2 * (ks & 3)) + stHi16;
        asm volatile("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1,%2,%3,%4};\n"
                     :: "r"(stRb + (uint32_t)(ks >> 2) * 8192u + ((ch ^ stRsw) << 4)),
                        "r"(v0a), "r"(v1a), "r"(v0b), "r"(v1b) : "memory");
        if constexpr (FUSE_TIN) {
          x0[nb0] = v0a; x1[nb0] = v1a; x0[nb1] = v0b; x1[nb1] = v1b;
          const float a0 = bflo(v0a), a1 = bfhi(v0a), a2 = bflo(v0b), a3 = bfhi(v0b);
          const float b0v = bflo(v1a), b1v = bfhi(v1a), b2v = bflo(v1b), b3v = bfhi(v1b);
          sa += (a0 + a1) + (a2 + a3);
          va = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, va))));
          sb += (b0v + b1v) + (b2v + b3v);
          vb = fmaf(b0v, b0v, fmaf(b1v, b1v, fmaf(b2v, b2v, fmaf(b3v, b3v, vb))));
        }
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      barSync(1 + cw);
      if (elect && valid) {
        bool ieS; int arS = 0, b0S = 0;
        tileOf(tIdx, ieS, arS, b0S);
        const uint64_t pOutPol = FUSE_TIN ? goutL2Pol(p.pOutProp) : goutPairOutPol(p.pOutProp, p.pOutFrac);
        const CUtensorMap* mpStore = &p.mp;
        if constexpr (EDGE) { if (ieS) mpStore = &p.mpEdge; }
#pragma unroll
        for (int sl = 0; sl < 2; ++sl)
          tma3StoreHint(mpStore, uXw + sl * 8192, 64 * sl, b0S, p.a0 + arS, pOutPol);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }

      if constexpr (FUSE_TIN) {
        sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
        sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
        va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
        vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
        const float meanA = sa * (1.f / gout90::C), meanB = sb * (1.f / gout90::C);
        const float rA = rsqrtf(fmaxf(fmaf(-meanA, meanA, va * (1.f / gout90::C)), 0.f) + 1e-5f);
        const float rB = rsqrtf(fmaxf(fmaf(-meanB, meanB, vb * (1.f / gout90::C)), 0.f) + 1e-5f);
        const float mArA = fmaf(-meanA, rA, 0.25f), mBrB = fmaf(-meanB, rB, 0.25f);
        if (!p.lnhW) {
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) {
            const int k0 = 4 * jj, k1 = k0 + 1, k2 = k0 + 2, k3 = k0 + 3;
            const uint32_t e0a = e8x2(fmaf(bflo(x0[k0]), rA, mArA), fmaf(bfhi(x0[k0]), rA, mArA));
            const uint32_t e0b = e8x2(fmaf(bflo(x1[k0]), rB, mBrB), fmaf(bfhi(x1[k0]), rB, mBrB));
            const uint32_t e1a = e8x2(fmaf(bflo(x0[k1]), rA, mArA), fmaf(bfhi(x0[k1]), rA, mArA));
            const uint32_t e1b = e8x2(fmaf(bflo(x1[k1]), rB, mBrB), fmaf(bfhi(x1[k1]), rB, mBrB));
            const uint32_t e2a = e8x2(fmaf(bflo(x0[k2]), rA, mArA), fmaf(bfhi(x0[k2]), rA, mArA));
            const uint32_t e2b = e8x2(fmaf(bflo(x1[k2]), rB, mBrB), fmaf(bfhi(x1[k2]), rB, mBrB));
            const uint32_t e3a = e8x2(fmaf(bflo(x0[k3]), rA, mArA), fmaf(bfhi(x0[k3]), rA, mArA));
            const uint32_t e3b = e8x2(fmaf(bflo(x1[k3]), rB, mBrB), fmaf(bfhi(x1[k3]), rB, mBrB));
            fa8[jj][0] = e0a | (e1a << 16);
            fa8[jj][1] = e0b | (e1b << 16);
            fa8[jj][2] = e2a | (e3a << 16);
            fa8[jj][3] = e2b | (e3b << 16);
          }
        } else {
          const int gE = lnE >> 2, qE = lnE & 3;
          uint32_t faTmp[8][4];
#pragma unroll
          for (int ks = 0; ks < 8; ++ks) {
            faTmp[ks][0] = packH(fmaf(bflo(x0[2 * ks]),     rA, mArA), fmaf(bfhi(x0[2 * ks]),     rA, mArA));
            faTmp[ks][1] = packH(fmaf(bflo(x1[2 * ks]),     rB, mBrB), fmaf(bfhi(x1[2 * ks]),     rB, mBrB));
            faTmp[ks][2] = packH(fmaf(bflo(x0[2 * ks + 1]), rA, mArA), fmaf(bfhi(x0[2 * ks + 1]), rA, mArA));
            faTmp[ks][3] = packH(fmaf(bflo(x1[2 * ks + 1]), rB, mBrB), fmaf(bfhi(x1[2 * ks + 1]), rB, mBrB));
          }
#pragma unroll
          for (int nb = 0; nb < 2; ++nb) {
            la[nb][0] = la[nb][1] = la[nb][2] = la[nb][3] = 0.f;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
              const uint4 v = __ldg(p.lnhW + (nb * 4 + u) * 32 + (gE * 4 + qE));
              asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                           : "+f"(la[nb][0]), "+f"(la[nb][1]), "+f"(la[nb][2]), "+f"(la[nb][3])
                           : "r"(faTmp[2 * u][0]), "r"(faTmp[2 * u][1]), "r"(faTmp[2 * u][2]), "r"(faTmp[2 * u][3]), "r"(v.x), "r"(v.y));
              asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                           : "+f"(la[nb][0]), "+f"(la[nb][1]), "+f"(la[nb][2]), "+f"(la[nb][3])
                           : "r"(faTmp[2 * u + 1][0]), "r"(faTmp[2 * u + 1][1]), "r"(faTmp[2 * u + 1][2]), "r"(faTmp[2 * u + 1][3]), "r"(v.z), "r"(v.w));
            }
          }
#pragma unroll
          for (int ks = 0; ks < 8; ++ks)
#pragma unroll
            for (int r = 0; r < 4; ++r) faTmp[ks][r] = e8x2h(faTmp[ks][r]);
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) {
            fa8[jj][0] = faTmp[2 * jj][0]     | (faTmp[2 * jj][2]     << 16);
            fa8[jj][1] = faTmp[2 * jj][1]     | (faTmp[2 * jj][3]     << 16);
            fa8[jj][2] = faTmp[2 * jj + 1][0] | (faTmp[2 * jj + 1][2] << 16);
            fa8[jj][3] = faTmp[2 * jj + 1][1] | (faTmp[2 * jj + 1][3] << 16);
          }
        }
      }
    }

    if constexpr (FUSE_TIN) {
      // ---- Phase 4: Next-block outgoing tin90 (split 2x m64n64k32.f16 W_tin via WR_O ring) + overlapped LNH stores
      int wiwE = warp & 3, lnE = lane;
      asm volatile("" : "+r"(wiwE), "+r"(lnE));
      bool isEdge; int ar = 0, b0 = 0;
      tileOf(tIdx, isEdge, ar, b0);
      const int rowI0 = p.a0 + ar;
      const int gE = lnE >> 2, qE = lnE & 3;
      int rowI = rowI0, jA = b0 + 16 * wiwE + gE;
      if constexpr (EDGE) {
        if (isEdge) {
          rowI = rowI0 + (p.er == 2 ? (wiwE >> 1) : wiwE);
          jA   = b0 + (p.er == 2 ? 16 * (wiwE & 1) : 0) + gE;
        }
      }
      const int jB = jA + 8;
      float mA = 0.f, mB = 0.f;
      if (!p.mask) {
        mA = (rowI < p.n && jA < p.n) ? 1.f : 0.f;
        mB = (rowI < p.n && jB < p.n) ? 1.f : 0.f;
      } else if (rowI < p.n) {
        if (jA < p.n) mA = p.mask[(size_t)rowI * p.n + jA];
        if (jB < p.n) mB = p.mask[(size_t)rowI * p.n + jB];
      }
      const uint32_t hmA = packH(0.5f * mA, 0.5f * mA), hmB = packH(0.5f * mB, 0.5f * mB);

      auto storeLnh = [&]() __attribute__((always_inline)) {
        if (p.lnhW && valid && rowI < p.n) {
          const size_t posA = (size_t)rowI * p.n + jA;
          const size_t posB = (size_t)rowI * p.n + jB;
          if (p.lnhOut16) {
            constexpr float L2E = 1.4426950408889634f;
#pragma unroll
            for (int nb = 0; nb < 2; ++nb) {
              half* o = p.lnhOut16 + (size_t)(8 * nb + 2 * qE) * (size_t)p.lnhStride;
              if (jA < p.n) { o[posA] = __float2half_rn(la[nb][0] * L2E); o[(size_t)p.lnhStride + posA] = __float2half_rn(la[nb][1] * L2E); }
              if (jB < p.n) { o[posB] = __float2half_rn(la[nb][2] * L2E); o[(size_t)p.lnhStride + posB] = __float2half_rn(la[nb][3] * L2E); }
            }
          } else {
#pragma unroll
            for (int nb = 0; nb < 2; ++nb) {
              float* o = p.lnhOut + (size_t)(8 * nb + 2 * qE) * (size_t)p.lnhStride;
              if (jA < p.n) { o[posA] = la[nb][0]; o[(size_t)p.lnhStride + posA] = la[nb][1]; }
              if (jB < p.n) { o[posB] = la[nb][2]; o[(size_t)p.lnhStride + posB] = la[nb][3]; }
            }
          }
        }
      };

      auto planes64H = [&](auto pcTag, const uint32_t* hacc, uint32_t uDst) __attribute__((always_inline)) {
        constexpr int pc = decltype(pcTag)::value, Gp = pc >> 1, n4 = (pc & 1) * 4, blk = pc >> 2;
        const uint32_t mrow = lnE & 7, mch = mrow >> 1;
        uint32_t wAB[4];
        auto gateE8H = [](uint32_t p2, uint32_t g2, uint32_t hm) -> uint16_t {
          uint32_t tv, r;
          asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(tv) : "r"(g2));
          asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(tv) : "r"(tv), "r"(hm));
          asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(p2), "r"(tv));
          uint16_t e;
          asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e) : "r"(r));
          return e;
        };
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          const uint16_t eA = gateE8H(hacc[2 * m],     hacc[2 * (m + 4)],     hmA);
          const uint16_t eB = gateE8H(hacc[2 * m + 1], hacc[2 * (m + 4) + 1], hmB);
          wAB[m] = (uint32_t)eA | ((uint32_t)eB << 16);
        }
        uint32_t pk[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) pk[m] = __byte_perm(wAB[m], wAB[m ^ 1], 0x7520u);
        const uint32_t ch = (4u * (uint32_t)(lnE >> 3) + mch) ^ (4u * (mrow & 1));
        uint32_t col16 = (uint32_t)wiwE ^ ((ch >> 1) & 3u);
        if constexpr (EDGE) { if (isEdge) col16 = (uint32_t)wiwE; }
        const uint32_t at = ((mrow & 1) ? 4096u : 0u) + 64u * ch + 16u * col16 + 2048u * (uint32_t)(Gp & 1) + 256u * (uint32_t)n4;
        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n"
                     :: "r"(uDst + at), "r"(pk[0]), "r"(pk[1]), "r"(pk[2]), "r"(pk[3]) : "memory");
        if constexpr (pc == 3 || pc == 7) {
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          barSync(1 + cw);
          if (elect && valid) {
            const CUtensorMap *maUse = &p.ma, *mbUse = &p.mb;
            if constexpr (EDGE) { if (isEdge) { maUse = &p.maEdge; mbUse = &p.mbEdge; } }
            store3(maUse, uDst,         b0, rowI0, 64 * blk);
            store3(mbUse, uDst + 4096u, b0, rowI0, 64 * blk);
            asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
          }
        }
      };

      const uint32_t phT0 = (wStep0 + 1u + (uint32_t)NHW) & 1u;
      const uint32_t phT1 = phT0 ^ 1u;
      const uint32_t sWr0 = su(smem + L::WR_O);
      const uint64_t dw0 = desc(sWr0), dw1 = desc(sWr0 + 16384u);
      const uint32_t lo0 = (uint32_t)dw0, hi0 = (uint32_t)(dw0 >> 32);
      const uint32_t lo1 = (uint32_t)dw1, hi1 = (uint32_t)(dw1 >> 32);
      uint32_t accH[16], accBH[16];
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) fenceR4(fa8[jj]);
      auto prod64L = [&](uint32_t (&d)[16], uint32_t lo, uint32_t hi) __attribute__((always_inline)) {
#if LF_GT3B_CHAIN & 2
        gt3bChain64(d, fa8, lo, hi);
#else
        wgFence();
        mma64e8hz<0>(d, fa8[0], lo, hi); mma64e8h<32>(d, fa8[1], lo, hi);
        mma64e8h<64>(d, fa8[2], lo, hi); mma64e8h<96>(d, fa8[3], lo, hi);
        wgCommit();
#endif
      };
      auto prod64R = [&](uint32_t (&d)[16], uint32_t lo, uint32_t hi) __attribute__((always_inline)) {
#if LF_GT3B_CHAIN & 2
        gt3bChain64(d, fa8, lo + (8192u >> 4), hi);
#else
        wgFence();
        mma64e8hz<8192>(d, fa8[0], lo, hi);      mma64e8h<8192 + 32>(d, fa8[1], lo, hi);
        mma64e8h<8192 + 64>(d, fa8[2], lo, hi);  mma64e8h<8192 + 96>(d, fa8[3], lo, hi);
        wgCommit();
#endif
      };
      barWait(wFull + 0, phT0);
      prod64L(accH,  lo0, hi0);
      prod64R(accBH, lo0, hi0);
      storeLnh();
      wgWait1(); fenceR16(accH);
      if (elect) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      barSync(1 + cw);
      planes64H(std::integral_constant<int, 0>{}, accH, uXw + 8192u);
      wgWait0(); fenceR16(accBH);
      __syncwarp(); if (lane == 0) barArrive(wEmpty + 0);
      barWait(wFull + 1, phT0);
      prod64L(accH, lo1, hi1);
      planes64H(std::integral_constant<int, 1>{}, accBH, uXw + 8192u);
      prod64R(accBH, lo1, hi1);
      wgWait1(); fenceR16(accH);
      planes64H(std::integral_constant<int, 2>{}, accH, uXw + 8192u);
      wgWait0(); fenceR16(accBH);
      __syncwarp(); if (lane == 0) barArrive(wEmpty + 1);
      barWait(wFull + 0, phT1);
      prod64L(accH, lo0, hi0);
      planes64H(std::integral_constant<int, 3>{}, accBH, uXw + 8192u);
      prod64R(accBH, lo0, hi0);
      wgWait1(); fenceR16(accH);
      if (elect) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      barSync(1 + cw);
      planes64H(std::integral_constant<int, 4>{}, accH, uXw + 8192u);
      wgWait0(); fenceR16(accBH);
      __syncwarp(); if (lane == 0) barArrive(wEmpty + 0);
      barWait(wFull + 1, phT1);
      prod64L(accH, lo1, hi1);
      planes64H(std::integral_constant<int, 5>{}, accBH, uXw + 8192u);
      prod64R(accBH, lo1, hi1);
      wgWait1(); fenceR16(accH);
      planes64H(std::integral_constant<int, 6>{}, accH, uXw + 8192u);
      wgWait0(); fenceR16(accBH);
      __syncwarp(); if (lane == 0) barArrive(wEmpty + 1);
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) fenceR4(fa8[jj]);
      planes64H(std::integral_constant<int, 7>{}, accBH, uXw + 8192u);
    }
  }
  if (elect) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
#else
  if (threadIdx.x == 0) __trap();
#endif
}
#else
;
#endif
#endif

#if LF_GOUT3_RELU_E8 && !defined(LF_AF3_MAIN_TU)
// ---- goutTrans3ReluE8K: 3-consumer-WG Hopper FP8 e4m3 ReLU+bias pair transition for cf-af2 (128->512->128)
// Keeps Wout and Wg in exact FP16 (preserving p.qb / p.ob support); streams W1 [512][128] & W2 [128][512] in e4m3
// (PER = 2, 4 steps x 128 hidden in 64-col halves, XN_SCALE = 16, MID_SCALE = 8 matching af2/src/fp8pair.cuh).
template <typename PT>
__global__ void __launch_bounds__(LayT3::NTHR, 1) goutTrans3ReluE8K(const __grid_constant__ PT p)
#if LF_OWN(0)
{
#if LF_GIN90 && defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using namespace tr90;
  using L = LayT3;
  constexpr bool EDGE = std::is_base_of_v<ParamsTE, PT>;
  constexpr int NHW = (tr90::I / tr90::BH) / 2, PER = 2;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sWout = smem + L::WOUT_O;
  uint8_t* sWg = smem + L::WG_O;
  float* sGmG = reinterpret_cast<float*>(smem + L::F_O);
  float* sBtG = sGmG + gout90::C;
  float* sGmT = sBtG + gout90::C;
  float* sBtT = sGmT + gout90::C;
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t *xFull = bars, *pFull = bars + L::NCWG, *pEmpty = pFull + 1;
  uint64_t *wFull = pEmpty + 1, *wEmpty = wFull + L::NSLOT, *wRes = wEmpty + L::NSLOT;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int stride = (int)gridDim.x, first = (int)blockIdx.x;
  const int nIter = first < p.pairs ? (p.pairs - first + stride - 1) / stride : 0;

  if (tid < gout90::C) {
    sGmG[tid] = p.gmG[tid]; sBtG[tid] = p.btG[tid];
    sGmT[tid] = 16.f * p.gmT[tid]; sBtT[tid] = 16.f * p.btT[tid];
  }
  if (tid == 0) {
    for (int c = 0; c < L::NCWG; ++c) barInit(xFull + c, 1);
    barInit(pFull, 1); barInit(pEmpty, 4 * L::NCWG);
    for (int s = 0; s < L::NSLOT; ++s) { barInit(wFull + s, 1); barInit(wEmpty + s, 4 * L::NCWG); }
    barInit(wRes, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wRes, 65536);
    tma3(su(sWout), &p.mw, wRes, 0, 0); tma3(su(sWout) + 16384, &p.mw, wRes, 64, 0);
    tma3(su(sWg), &p.mwg, wRes, 0, 384); tma3(su(sWg) + 16384, &p.mwg, wRes, 64, 384);
  }
  __syncthreads();
  if (!p.prePair) { PDL_WAIT(); PDL_TRIGGER(); }

  auto tileOf = [&](int t, bool& isEdge, int& ar, int& b0) {
    isEdge = false;
    if constexpr (EDGE) {
      if (t >= p.bodyTiles) {
        isEdge = true;
        const int et = t - p.bodyTiles;
        if (p.ec == 1) { ar = et * p.er; b0 = p.tilesRow * 64; }
        else { const int eg = et / 3; ar = eg * 4; b0 = p.tilesRow * 64 + (et - eg * 3) * 16; }
        return;
      }
    }
    const uint32_t ut = (uint32_t)t, d = (uint32_t)p.tilesRow;
    const uint32_t q = ut / d;
    ar = (int)q; b0 = (int)(ut - q * d) * 64;
  };

  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    if (warp == 0 && lane == 0) {
      for (int it = 0; it < nIter; ++it) {
        if (it >= 1) barWait(pEmpty, (it - 1) & 1);
        const int pr = first + it * stride;
        barExpect(pFull, L::NCWG * L::HTILE);
#pragma unroll
        for (int c = 0; c < L::NCWG; ++c) {
          const int t = min(L::NCWG * pr + c, p.tiles - 1);
          const uint32_t dst = su(smem + L::P_O) + (uint32_t)(c * L::HTILE);
          bool isEdge; int ar = 0, b0 = 0;
          tileOf(t, isEdge, ar, b0);
          if constexpr (EDGE) {
            if (isEdge) {
              if (p.tr) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                  if (r >= p.er) break;
#pragma unroll
                  for (int sl = 0; sl < 2; ++sl)
                    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                                 :: "r"(dst + sl * 8192 + r * (p.er == 2 ? 4096 : 2048)), "l"(&p.mpEdge), "r"(su(pFull)), "r"(64 * sl), "r"(p.a0 + ar + r), "r"(b0) : "memory");
                }
              } else {
#pragma unroll
                for (int sl = 0; sl < 2; ++sl)
                  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                               :: "r"(dst + sl * 8192), "l"(&p.mpEdge), "r"(su(pFull)), "r"(64 * sl), "r"(b0), "r"(p.a0 + ar) : "memory");
              }
              continue;
            }
          }
#pragma unroll
          for (int sl = 0; sl < 2; ++sl)
            asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                         :: "r"(dst + sl * 8192), "l"(&p.mp), "r"(su(pFull)), "r"(64 * sl), "r"(p.tr ? p.a0 + ar : b0), "r"(p.tr ? b0 : p.a0 + ar) : "memory");
        }
      }
    } else if (warp == 1) {
      if (p.prePair) { PDL_WAIT(); PDL_TRIGGER(); }
    } else if (warp == 2 && lane == 0) {
      const uint32_t total = (uint32_t)nIter * NHW * PER;
      for (uint32_t w = 0; w < total; ++w) {
        const int s = w % L::NSLOT; const uint32_t u = w / L::NSLOT;
        if (u > 0) barWait(wEmpty + s, (u - 1) & 1);
        const int j = (w / PER) % NHW, h = w % PER;
        const uint32_t dst = su(smem + L::WR_O) + s * 16384;
        barExpect(wFull + s, 16384);
        if (h == 0) tma3(dst, &p.m1e, wFull + s, 0, 128 * j);
        else        tma3(dst, &p.m2e, wFull + s, 0, 128 * j);
      }
    }
    __syncwarp();
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n" ::: "memory");
  const int cw = wg - 1;
  const bool elect = (warp & 3) == 0 && lane == 0;
  const uint64_t xPol = goutL2Pol(p.xProp);
  if (elect && p.prePair) PDL_WAIT();
  barWait(wRes, 0);
  uint32_t w = 0;
  for (int it = 0; it < nIter; ++it) {
    const int pr = first + it * stride, tIdx = L::NCWG * pr + cw;
    const bool valid = tIdx < p.tiles;
    int wiw = warp & 3, ln = lane;
    asm volatile("" : "+r"(wiw), "+r"(ln));
    const int q = lane & 3;
    const uint32_t rl = 16 * wiw + (ln >> 2);
    uint8_t* sPw = smem + L::P_O + cw * L::HTILE;
    uint8_t* sXw = smem + L::XY_O + cw * L::HTILE;
    const uint32_t uPw = su(sPw), uXw = su(sXw);
    if (elect) {
      bool isEdge; int ar = 0, b0 = 0;
      tileOf(valid ? tIdx : (p.tiles - 1), isEdge, ar, b0);
      asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      barExpect(xFull + cw, (uint32_t)L::HTILE);
      bool done = false;
      if constexpr (EDGE) {
        if (isEdge) {
#pragma unroll
          for (int sl = 0; sl < 2; ++sl) tma3LoadHint(uXw + sl * 8192, &p.mxEdge, xFull + cw, 64 * sl, b0, ar, xPol);
          done = true;
        }
      }
      if (!done) {
        tma3LoadHint(uXw, &p.mx, xFull + cw, 0, ar * p.n + b0, 0, xPol);
        tma3LoadHint(uXw + 8192, &p.mx, xFull + cw, 64, ar * p.n + b0, 0, xPol);
      }
    }
    barWait(pFull, it & 1);
    uint32_t af[8][4];
    {
      uint32_t x0[16], x1[16];
      ldTile128(x0, x1, uPw, wiw, ln);
      float s0 = 0.f, s1 = 0.f, q0 = 0.f, q1 = 0.f;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float a = bflo(x0[nb]), b = bfhi(x0[nb]), c = bflo(x1[nb]), d = bfhi(x1[nb]);
        s0 += a + b; s1 += c + d;
        q0 = fmaf(a, a, q0); q0 = fmaf(b, b, q0); q1 = fmaf(c, c, q1); q1 = fmaf(d, d, q1);
      }
      s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
      q0 += __shfl_xor_sync(0xffffffffu, q0, 1); q0 += __shfl_xor_sync(0xffffffffu, q0, 2);
      q1 += __shfl_xor_sync(0xffffffffu, q1, 1); q1 += __shfl_xor_sync(0xffffffffu, q1, 2);
      const float m0 = s0 * (1.f / gout90::C), m1 = s1 * (1.f / gout90::C);
      const float i0 = rsqrtf(fmaxf(fmaf(q0, 1.f / gout90::C, -m0 * m0), 0.f) + p.eps);
      const float i1 = rsqrtf(fmaxf(fmaf(q1, 1.f / gout90::C, -m1 * m1), 0.f) + p.eps);
      const float n0 = -m0 * i0, n1 = -m1 * i1;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float2 gm = ldsF2(sGmG + 8 * nb + 2 * q), bt = ldsF2(sBtG + 8 * nb + 2 * q);
        af[nb >> 1][(nb & 1) * 2] = packH(fmaf(fmaf(bflo(x0[nb]), i0, n0), gm.x, bt.x), fmaf(fmaf(bfhi(x0[nb]), i0, n0), gm.y, bt.y));
        af[nb >> 1][(nb & 1) * 2 + 1] = packH(fmaf(fmaf(bflo(x1[nb]), i1, n1), gm.x, bt.x), fmaf(fmaf(bfhi(x1[nb]), i1, n1), gm.y, bt.y));
      }
    }
    float acc[64];
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    wgFence();
    {
      const uint64_t dwg = desc(su(sWg));
      const uint32_t lo = (uint32_t)dwg, hi = (uint32_t)(dwg >> 32);
      mmaRS0<0>(acc, af[0], lo, hi); mmaRS<32>(acc, af[1], lo, hi); mmaRS<64>(acc, af[2], lo, hi); mmaRS<96>(acc, af[3], lo, hi);
      mmaRS<16384>(acc, af[4], lo, hi); mmaRS<16384 + 32>(acc, af[5], lo, hi); mmaRS<16384 + 64>(acc, af[6], lo, hi); mmaRS<16384 + 96>(acc, af[7], lo, hi);
    }
    wgCommit();
    wgWait0();
    fenceF(acc);
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    barWait(xFull + cw, it & 1);
    {
      const __half2 hh = __float2half2_rn(0.5f);
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float2 qb = p.qb ? __ldg(reinterpret_cast<const float2*>(p.qb + 384 + 8 * nb + 2 * q)) : make_float2(0.f, 0.f);
        const uint32_t* r0 = reinterpret_cast<const uint32_t*>(sXw + (nb >> 3) * 8192 + swz(rl, (uint32_t)((nb & 7) * 16)) + 4 * q);
        const uint32_t v0 = packH(fmaf(0.5f, acc[4 * nb], 0.5f * qb.x), fmaf(0.5f, acc[4 * nb + 1], 0.5f * qb.y));
        const uint32_t v1 = packH(fmaf(0.5f, acc[4 * nb + 2], 0.5f * qb.x), fmaf(0.5f, acc[4 * nb + 3], 0.5f * qb.y));
        uint32_t t0, t1;
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t0) : "r"(v0));
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t1) : "r"(v1));
        const uint32_t xa = lds32(r0), xb = lds32(r0 + 8 * 128 / 4);
        const __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&xa), hh), h1 = __hmul2(*reinterpret_cast<const __half2*>(&xb), hh);
        const __half2 g0 = __hfma2(h0, *reinterpret_cast<const __half2*>(&t0), h0), g1 = __hfma2(h1, *reinterpret_cast<const __half2*>(&t1), h1);
        af[nb >> 1][(nb & 1) * 2] = *reinterpret_cast<const uint32_t*>(&g0);
        af[nb >> 1][(nb & 1) * 2 + 1] = *reinterpret_cast<const uint32_t*>(&g1);
      }
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    wgFence();
    {
      const uint64_t dw = desc(su(sWout));
      const uint32_t lo = (uint32_t)dw, hi = (uint32_t)(dw >> 32);
      mmaRS0<0>(acc, af[0], lo, hi); mmaRS<32>(acc, af[1], lo, hi); mmaRS<64>(acc, af[2], lo, hi); mmaRS<96>(acc, af[3], lo, hi);
      mmaRS<16384>(acc, af[4], lo, hi); mmaRS<16384 + 32>(acc, af[5], lo, hi); mmaRS<16384 + 64>(acc, af[6], lo, hi); mmaRS<16384 + 96>(acc, af[7], lo, hi);
    }
    wgCommit();
    wgWait0();
    fenceF(acc);
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    uint32_t af8[4][4] = {};
    {
      uint32_t x0[16], x1[16];
      ldTile128(x0, x1, uPw, wiw, ln);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      __syncwarp();
      if (ln == 0) barArrive(pEmpty);
      float s0 = 0.f, s1 = 0.f, q0 = 0.f, q1 = 0.f;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float2 ob = p.ob ? __ldg(reinterpret_cast<const float2*>(p.ob + 8 * nb + 2 * q)) : make_float2(0.f, 0.f);
        const uint32_t v0 = packB(bflo(x0[nb]) + (acc[4 * nb] + ob.x),     bfhi(x0[nb]) + (acc[4 * nb + 1] + ob.y));
        const uint32_t v1 = packB(bflo(x1[nb]) + (acc[4 * nb + 2] + ob.x), bfhi(x1[nb]) + (acc[4 * nb + 3] + ob.y));
        x0[nb] = v0; x1[nb] = v1;
        s0 += bflo(v0) + bfhi(v0); s1 += bflo(v1) + bfhi(v1);
        q0 = fmaf(bflo(v0), bflo(v0), q0); q0 = fmaf(bfhi(v0), bfhi(v0), q0);
        q1 = fmaf(bflo(v1), bflo(v1), q1); q1 = fmaf(bfhi(v1), bfhi(v1), q1);
      }
      __syncwarp();
      stTile128(uXw, x0, x1, wiw, ln);
      s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
      q0 += __shfl_xor_sync(0xffffffffu, q0, 1); q0 += __shfl_xor_sync(0xffffffffu, q0, 2);
      q1 += __shfl_xor_sync(0xffffffffu, q1, 1); q1 += __shfl_xor_sync(0xffffffffu, q1, 2);
      const float m0 = s0 * (1.f / gout90::C), m1 = s1 * (1.f / gout90::C);
      const float i0 = rsqrtf(fmaxf(fmaf(q0, 1.f / gout90::C, -m0 * m0), 0.f) + p.eps);
      const float i1 = rsqrtf(fmaxf(fmaf(q1, 1.f / gout90::C, -m1 * m1), 0.f) + p.eps);
      const float n0 = -m0 * i0, n1 = -m1 * i1;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float2 gm = ldsF2(sGmT + 8 * nb + 2 * q), bt = ldsF2(sBtT + 8 * nb + 2 * q);
        const float a0 = fmaf(fmaf(bflo(x0[nb]), i0, n0), gm.x, bt.x), a1 = fmaf(fmaf(bfhi(x0[nb]), i0, n0), gm.y, bt.y);
        const float c0 = fmaf(fmaf(bflo(x1[nb]), i1, n1), gm.x, bt.x), c1 = fmaf(fmaf(bfhi(x1[nb]), i1, n1), gm.y, bt.y);
        const int st = nb >> 2, hh = (nb >> 1) & 1, sh = 16 * (nb & 1);
        af8[st][2 * hh]     |= e8x2(a0, a1) << sh;
        af8[st][2 * hh + 1] |= e8x2(c0, c1) << sh;
      }
    }
    // ---- Phase 2: 64-col halves with single hf8[2][4] (wgWait0 retires prior W2 before rewrite)
#pragma unroll
    for (int e = 0; e < 4; ++e) fenceR4(af8[e]);
    {
      const float inv1 = p.inv1;
      constexpr float MID_SC = 8.f;
      uint32_t hf8[2][4] = {};
      // Use the original lane for q and unroll the four steps to avoid spilling across the loop.
#pragma unroll
      for (int j = 0; j < NHW; ++j, w += PER) {
        const int s1 = w % L::NSLOT, s2 = (w + 1) % L::NSLOT;
        barWait(wFull + s1, (w / L::NSLOT) & 1u);
        const uint32_t sWu = su(smem + L::WR_O);
        const uint64_t d1 = desc(sWu + s1 * 16384), d2 = desc(sWu + s2 * 16384);
        const uint32_t lo1 = (uint32_t)d1, hi1 = (uint32_t)(d1 >> 32), lo2 = (uint32_t)d2, hi2 = (uint32_t)(d2 >> 32);
        auto halfStep = [&](auto HC) {
          constexpr int H = decltype(HC)::value, O = H * 8192;
          float a2[32];
          wgFence();
          mma64e8z<O>(a2, af8[0], lo1, hi1); mma64e8<O + 32>(a2, af8[1], lo1, hi1);
          mma64e8<O + 64>(a2, af8[2], lo1, hi1); mma64e8<O + 96>(a2, af8[3], lo1, hi1);
          wgCommit();
          wgWait0();
          fenceF(a2);
          fenceR4(hf8[0]); fenceR4(hf8[1]);
          if constexpr (H == 0) { __syncwarp(); if (lane == 0 && j > 0) barArrive(wEmpty + (w - 1) % L::NSLOT); }
          if constexpr (H == 1) { __syncwarp(); if (lane == 0) barArrive(wEmpty + s1); }
#pragma unroll
          for (int sl = 0; sl < 2; ++sl) {
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
              const int c0 = 4 * sl + 2 * hh, c1 = c0 + 1;
              const int b0 = j * 128 + H * 64 + 8 * c0 + 2 * q;
              const int b1 = j * 128 + H * 64 + 8 * c1 + 2 * q;
              const float2 bb0 = p.b1 ? __ldg(reinterpret_cast<const float2*>(p.b1 + b0)) : make_float2(0.f, 0.f);
              const float2 bb1 = p.b1 ? __ldg(reinterpret_cast<const float2*>(p.b1 + b1)) : make_float2(0.f, 0.f);
              hf8[sl][2 * hh]     = e8x2(reluNan(fmaf(a2[4 * c0 + 0], inv1, bb0.x)) * MID_SC, reluNan(fmaf(a2[4 * c0 + 1], inv1, bb0.y)) * MID_SC) |
                                   (e8x2(reluNan(fmaf(a2[4 * c1 + 0], inv1, bb1.x)) * MID_SC, reluNan(fmaf(a2[4 * c1 + 1], inv1, bb1.y)) * MID_SC) << 16);
              hf8[sl][2 * hh + 1] = e8x2(reluNan(fmaf(a2[4 * c0 + 2], inv1, bb0.x)) * MID_SC, reluNan(fmaf(a2[4 * c0 + 3], inv1, bb0.y)) * MID_SC) |
                                   (e8x2(reluNan(fmaf(a2[4 * c1 + 2], inv1, bb1.x)) * MID_SC, reluNan(fmaf(a2[4 * c1 + 3], inv1, bb1.y)) * MID_SC) << 16);
            }
          }
          fenceR4(hf8[0]); fenceR4(hf8[1]);
          if constexpr (H == 0) barWait(wFull + s2, ((w + 1) / L::NSLOT) & 1u);
          wgFence();
          if constexpr (H == 0) { downFirstE8<0>(acc, hf8[0], lo2, hi2, j); mma128e8<32, 1>(acc, hf8[1], lo2, hi2); }
          else                  { mma128e8<64, 1>(acc, hf8[0], lo2, hi2);   mma128e8<96, 1>(acc, hf8[1], lo2, hi2); }
          wgCommit();
        };
        halfStep(std::integral_constant<int, 0>{});
        halfStep(std::integral_constant<int, 1>{});
      }
      wgWait0();
      fenceF(acc);
      fenceR4(hf8[0]); fenceR4(hf8[1]);
    }
    __syncwarp();
    if (lane == 0) barArrive(wEmpty + (w - 1) % L::NSLOT);
    {
      int wiwE = warp & 3, lnE = lane;
      asm volatile("" : "+r"(wiwE), "+r"(lnE));
      const int qE = lnE & 3;
      uint32_t x0[16], x1[16];
      ldTile128(x0, x1, uXw, wiwE, lnE);
      __syncwarp();
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float2 b2 = p.b2 ? __ldg(reinterpret_cast<const float2*>(p.b2 + 8 * nb + 2 * qE)) : make_float2(0.f, 0.f);
        x0[nb] = packB(bflo(x0[nb]) + fmaf(acc[4 * nb],     p.inv2, b2.x), bfhi(x0[nb]) + fmaf(acc[4 * nb + 1], p.inv2, b2.y));
        x1[nb] = packB(bflo(x1[nb]) + fmaf(acc[4 * nb + 2], p.inv2, b2.x), bfhi(x1[nb]) + fmaf(acc[4 * nb + 3], p.inv2, b2.y));
      }
      stTile128(uXw, x0, x1, wiwE, lnE);
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + cw);
    if (elect && valid) {
      const uint64_t pOutPol = goutPairOutPol(p.pOutProp, p.pOutFrac);
      bool isEdge; int ar = 0, b0 = 0;
      tileOf(tIdx, isEdge, ar, b0);
      bool done = false;
      if constexpr (EDGE) {
        if (isEdge) {
          if (p.tr) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
              if (r >= p.er) break;
#pragma unroll
              for (int sl = 0; sl < 2; ++sl)
                tma3StoreHint(&p.mpEdge, uXw + sl * 8192 + r * (p.er == 2 ? 4096 : 2048), 64 * sl, p.a0 + ar + r, b0, pOutPol);
            }
          } else {
#pragma unroll
            for (int sl = 0; sl < 2; ++sl) tma3StoreHint(&p.mpEdge, uXw + sl * 8192, 64 * sl, b0, p.a0 + ar, pOutPol);
          }
          done = true;
        }
      }
      if (!done) {
#pragma unroll
        for (int sl = 0; sl < 2; ++sl)
          tma3StoreHint(&p.mp, uXw + sl * 8192, 64 * sl, p.tr ? p.a0 + ar : b0, p.tr ? b0 : p.a0 + ar, pOutPol);
      }
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
  }
  if (elect) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
#else
  if (threadIdx.x == 0) __trap();
#endif
}
#else
;
#endif
#endif

#if LF_GOUT3_RELU_F16 && !defined(LF_AF3_MAIN_TU)
// ---- goutTrans3ReluF16K (NEON): bit-exact 3-consumer-WG Hopper F16 ReLU+bias pair transition for cf-af2 (128->512->128).
// Uses LayT3 (192 rows/CTA, -33% weight reads & waves), 16-slot packed F16 ring (single 16 KiB TMA/step), narrow last round,
// ldTile128/stTile128, and exact FP32 gate/W1/W2/LN math matching goutTrans90K<true, gridbias90::Params<PT>> (SHA-256 bit-exact).
template <typename PT>
__global__ void __launch_bounds__(LayT3::NTHR, 1) goutTrans3ReluF16K(const __grid_constant__ PT p)
#if LF_OWN(2)
{
#if LF_GIN90 && defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using namespace tr90;
  using L = LayT3;
  constexpr bool EDGE = std::is_base_of_v<ParamsTE, PT>;
  constexpr int NHC = tr90::I / tr90::BH, PER = 2;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sWout = smem + L::WOUT_O;
  uint8_t* sWg = smem + L::WG_O;
  float* sGmG = reinterpret_cast<float*>(smem + L::F_O);
  float* sBtG = sGmG + gout90::C;
  float* sGmT = sBtG + gout90::C;
  float* sBtT = sGmT + gout90::C;
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t *xFull = bars, *pFull = bars + L::NCWG, *pEmpty = pFull + 1;
  uint64_t *wFull = pEmpty + 1, *wEmpty = wFull + L::NSLOT, *wRes = wEmpty + L::NSLOT;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  auto tileAt = [&](int it, int c, bool& valid) __attribute__((always_inline)) {
    const int stride = (int)gridDim.x, first = (int)blockIdx.x;
    if (p.narrow != 0) {
      const int narFull = p.tiles / (L::NCWG * stride);
      if (it >= narFull) {
        const int narRem = p.tiles - narFull * L::NCWG * stride;
        const int narBase = narRem / stride, narExtra = narRem - narBase * stride;
        const int narLast = narBase + (first < narExtra ? 1 : 0);
        const int narT0 = narFull * L::NCWG * stride + first * narBase + min(first, narExtra);
        valid = c < narLast;
        return min(narT0 + c, p.tiles - 1);
      }
    }
    const int t = L::NCWG * (first + it * stride) + c;
    valid = t < p.tiles;
    return min(t, p.tiles - 1);
  };
  const int nIter = [&]() {
    const int stride = (int)gridDim.x, first = (int)blockIdx.x;
    if (p.narrow != 0) {
      const int narFull = p.tiles / (L::NCWG * stride);
      const int narRem = p.tiles - narFull * L::NCWG * stride;
      const int narBase = narRem / stride, narExtra = narRem - narBase * stride;
      const int narLast = narBase + (first < narExtra ? 1 : 0);
      return narFull + (narLast > 0 ? 1 : 0);
    }
    return first < p.pairs ? (p.pairs - first + stride - 1) / stride : 0;
  }();

  if (tid < gout90::C) {
    sGmG[tid] = p.gmG[tid]; sBtG[tid] = p.btG[tid];
    sGmT[tid] = p.gmT[tid]; sBtT[tid] = p.btT[tid];
  }
  if (tid == 0) {
    for (int c = 0; c < L::NCWG; ++c) barInit(xFull + c, 1);
    barInit(pFull, 1); barInit(pEmpty, 4 * L::NCWG);
    for (int s = 0; s < L::NSLOT; ++s) { barInit(wFull + s, 1); barInit(wEmpty + s, 4 * L::NCWG); }
    barInit(wRes, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wRes, 65536);
    tma3(su(sWout), &p.mw, wRes, 0, 0); tma3(su(sWout) + 16384, &p.mw, wRes, 64, 0);
    tma3(su(sWg), &p.mwg, wRes, 0, 384); tma3(su(sWg) + 16384, &p.mwg, wRes, 64, 384);
  }
  __syncthreads();
  if (!p.prePair) { PDL_WAIT(); PDL_TRIGGER(); }

  auto tileOf = [&](int t, bool& isEdge, int& ar, int& b0) __attribute__((always_inline)) {
    isEdge = false;
    if constexpr (EDGE) {
      if (t >= p.bodyTiles) {
        isEdge = true;
        const int et = t - p.bodyTiles;
        if (p.ec == 1) { ar = et * p.er; b0 = p.tilesRow * 64; }
        else { const int eg = et / 3; ar = eg * 4; b0 = p.tilesRow * 64 + (et - eg * 3) * 16; }
        return;
      }
    }
    const uint32_t ut = (uint32_t)t, d = (uint32_t)p.tilesRow;
    const uint32_t q = ut / d;
    ar = (int)q; b0 = (int)(ut - q * d) * 64;
  };

  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    if (warp == 0 && lane == 0) {
      const bool nar = p.narrow != 0;
      for (int it = 0; it < nIter; ++it) {
        if (it >= 1) barWait(pEmpty, (it - 1) & 1);
        bool pv[L::NCWG]; int pt[L::NCWG], nv = 0;
#pragma unroll
        for (int c = 0; c < L::NCWG; ++c) { pt[c] = tileAt(it, c, pv[c]); if (!nar) pv[c] = true; nv += pv[c] ? 1 : 0; }
        barExpect(pFull, (uint32_t)(nv * L::HTILE));
#pragma unroll
        for (int c = 0; c < L::NCWG; ++c) {
          if (!pv[c]) continue;
          const int t = pt[c];
          const uint32_t dst = su(smem + L::P_O) + (uint32_t)(c * L::HTILE);
          bool isEdge; int ar = 0, b0 = 0;
          tileOf(t, isEdge, ar, b0);
          if constexpr (EDGE) {
            if (isEdge) {
              if (p.tr) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                  if (r >= p.er) break;
#pragma unroll
                  for (int sl = 0; sl < 2; ++sl)
                    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                                 :: "r"(dst + sl * 8192 + r * (p.er == 2 ? 4096 : 2048)), "l"(&p.mpEdge), "r"(su(pFull)), "r"(64 * sl), "r"(p.a0 + ar + r), "r"(b0) : "memory");
                }
              } else {
#pragma unroll
                for (int sl = 0; sl < 2; ++sl)
                  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                               :: "r"(dst + sl * 8192), "l"(&p.mpEdge), "r"(su(pFull)), "r"(64 * sl), "r"(b0), "r"(p.a0 + ar) : "memory");
              }
              continue;
            }
          }
#pragma unroll
          for (int sl = 0; sl < 2; ++sl)
            asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                         :: "r"(dst + sl * 8192), "l"(&p.mp), "r"(su(pFull)), "r"(64 * sl), "r"(p.tr ? p.a0 + ar : b0), "r"(p.tr ? b0 : p.a0 + ar) : "memory");
        }
      }
    } else if (warp == 1) {
      if (p.prePair) { PDL_WAIT(); PDL_TRIGGER(); }
    } else if (warp == 2 && lane == 0) {
      const uint32_t total = (uint32_t)nIter * NHC * PER;
      for (uint32_t w = 0; w < total; ++w) {
        const int s = (int)(w & 3u); const uint32_t u = w >> 2;
        if (u > 0) barWait(wEmpty + s, (u - 1) & 1u);
        const uint32_t dst = su(smem + L::WR_O) + (uint32_t)s * 16384u;
        barExpect(wFull + s, 16384);
        tma3(dst, &p.m1, wFull + s, 0, (int)(w & 15u) * 128);
      }
    }
    __syncwarp();
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n" ::: "memory");
  if (((threadIdx.x & 127) == 0) && p.prePair) PDL_WAIT();
  barWait(wRes, 0);
  for (int it = 0; it < nIter; ++it) {
    const int cw = ((int)threadIdx.x >> 7) - 1;
    bool valid0;
    const int tIdx0 = tileAt(it, cw, valid0);
    if (p.narrow != 0 && !valid0) {
      barWait(pFull, it & 1);
      __syncwarp();
      if ((threadIdx.x & 31) == 0) barArrive(pEmpty);
#pragma unroll 1
      for (int j = 0; j < NHC; ++j) {
        const int s1 = (j & 1) * 2, s2 = s1 + 1, ph = (j >> 1) & 1;
        barWait(wFull + s1, ph);
        __syncwarp();
        if ((threadIdx.x & 31) == 0) { if (j > 0) barArrive(wEmpty + (s1 ^ 2) + 1); barArrive(wEmpty + s1); }
        barWait(wFull + s2, ph);
      }
      __syncwarp();
      if ((threadIdx.x & 31) == 0) barArrive(wEmpty + 3);
      barSync(1 + cw);
      continue;
    }

    if ((threadIdx.x & 127) == 0) {
      const uint32_t uXw = su(smem + L::XY_O + cw * L::HTILE);
      const uint64_t xPol = goutL2Pol(p.xProp);
      bool isEdge; int ar = 0, b0 = 0;
      tileOf(tIdx0, isEdge, ar, b0);
      asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      barExpect(xFull + cw, (uint32_t)L::HTILE);
      bool done = false;
      if constexpr (EDGE) {
        if (isEdge) {
#pragma unroll
          for (int sl = 0; sl < 2; ++sl) tma3LoadHint(uXw + sl * 8192, &p.mxEdge, xFull + cw, 64 * sl, b0, ar, xPol);
          done = true;
        }
      }
      if (!done) {
        tma3LoadHint(uXw, &p.mx, xFull + cw, 0, ar * p.n + b0, 0, xPol);
        tma3LoadHint(uXw + 8192, &p.mx, xFull + cw, 64, ar * p.n + b0, 0, xPol);
      }
    }

    barWait(pFull, it & 1);
    uint32_t af[8][4];
    float acc[64];
    {
      int wiw = ((int)threadIdx.x >> 5) & 3, ln = (int)threadIdx.x & 31;
      asm volatile("" : "+r"(wiw), "+r"(ln));
      const int q = ln & 3;
      const uint32_t uPw = su(smem + L::P_O + cw * L::HTILE);
      const uint32_t uXw = su(smem + L::XY_O + cw * L::HTILE);
      {
        uint32_t x0[16], x1[16];
        ldTile128(x0, x1, uPw, wiw, ln);
        float s0 = 0.f, s1 = 0.f, q0 = 0.f, q1 = 0.f;
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const float a = bflo(x0[nb]), b = bfhi(x0[nb]), c = bflo(x1[nb]), d = bfhi(x1[nb]);
          s0 += a + b; s1 += c + d;
          q0 = fmaf(a, a, q0); q0 = fmaf(b, b, q0); q1 = fmaf(c, c, q1); q1 = fmaf(d, d, q1);
        }
        s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
        q0 += __shfl_xor_sync(0xffffffffu, q0, 1); q0 += __shfl_xor_sync(0xffffffffu, q0, 2);
        q1 += __shfl_xor_sync(0xffffffffu, q1, 1); q1 += __shfl_xor_sync(0xffffffffu, q1, 2);
        const float m0 = s0 * (1.f / gout90::C), m1 = s1 * (1.f / gout90::C);
        const float i0 = rsqrtf(fmaxf(fmaf(q0, 1.f / gout90::C, -m0 * m0), 0.f) + p.eps);
        const float i1 = rsqrtf(fmaxf(fmaf(q1, 1.f / gout90::C, -m1 * m1), 0.f) + p.eps);
        const float n0 = -m0 * i0, n1 = -m1 * i1;
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const float2 gm = ldsF2(sGmG + 8 * nb + 2 * q), bt = ldsF2(sBtG + 8 * nb + 2 * q);
          af[nb >> 1][(nb & 1) * 2] = packH(fmaf(fmaf(bflo(x0[nb]), i0, n0), gm.x, bt.x), fmaf(fmaf(bfhi(x0[nb]), i0, n0), gm.y, bt.y));
          af[nb >> 1][(nb & 1) * 2 + 1] = packH(fmaf(fmaf(bflo(x1[nb]), i1, n1), gm.x, bt.x), fmaf(fmaf(bfhi(x1[nb]), i1, n1), gm.y, bt.y));
        }
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) fenceR4(af[e]);
      wgFence();
      {
        const uint64_t dwg = desc(su(sWg));
        const uint32_t lo = (uint32_t)dwg, hi = (uint32_t)(dwg >> 32);
        mmaRS0<0>(acc, af[0], lo, hi); mmaRS<32>(acc, af[1], lo, hi); mmaRS<64>(acc, af[2], lo, hi); mmaRS<96>(acc, af[3], lo, hi);
        mmaRS<16384>(acc, af[4], lo, hi); mmaRS<16384 + 32>(acc, af[5], lo, hi); mmaRS<16384 + 64>(acc, af[6], lo, hi); mmaRS<16384 + 96>(acc, af[7], lo, hi);
      }
      wgCommit();
      barWait(xFull + cw, it & 1);
      uint32_t px[16], py[16];
      ldTile128(px, py, uXw, wiw, ln);
      wgWait0();
      fenceF(acc);
#pragma unroll
      for (int e = 0; e < 8; ++e) fenceR4(af[e]);
      {
        auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const float2 qb = p.qb ? __ldg(reinterpret_cast<const float2*>(p.qb + 384 + 8 * nb + 2 * q)) : make_float2(0.f, 0.f);
          const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&px[nb]));
          const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&py[nb]));
          af[nb >> 1][(nb & 1) * 2]     = packH(a.x * sg(acc[4 * nb]     + qb.x), a.y * sg(acc[4 * nb + 1] + qb.y));
          af[nb >> 1][(nb & 1) * 2 + 1] = packH(b.x * sg(acc[4 * nb + 2] + qb.x), b.y * sg(acc[4 * nb + 3] + qb.y));
        }
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) fenceR4(af[e]);
      wgFence();
      {
        const uint64_t dw = desc(su(sWout));
        const uint32_t lo = (uint32_t)dw, hi = (uint32_t)(dw >> 32);
        mmaRS0<0>(acc, af[0], lo, hi); mmaRS<32>(acc, af[1], lo, hi); mmaRS<64>(acc, af[2], lo, hi); mmaRS<96>(acc, af[3], lo, hi);
        mmaRS<16384>(acc, af[4], lo, hi); mmaRS<16384 + 32>(acc, af[5], lo, hi); mmaRS<16384 + 64>(acc, af[6], lo, hi); mmaRS<16384 + 96>(acc, af[7], lo, hi);
      }
      wgCommit();
      wgWait0();
      fenceF(acc);
#pragma unroll
      for (int e = 0; e < 8; ++e) fenceR4(af[e]);
      {
        uint32_t x0[16], x1[16];
        ldTile128(x0, x1, uPw, wiw, ln);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncwarp();
        if (ln == 0) barArrive(pEmpty);
        float s0 = 0.f, s1 = 0.f, q0 = 0.f, q1 = 0.f;
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const float2 ob = p.ob ? __ldg(reinterpret_cast<const float2*>(p.ob + 8 * nb + 2 * q)) : make_float2(0.f, 0.f);
          const uint32_t v0 = packB(bflo(x0[nb]) + (acc[4 * nb] + ob.x),     bfhi(x0[nb]) + (acc[4 * nb + 1] + ob.y));
          const uint32_t v1 = packB(bflo(x1[nb]) + (acc[4 * nb + 2] + ob.x), bfhi(x1[nb]) + (acc[4 * nb + 3] + ob.y));
          x0[nb] = v0; x1[nb] = v1;
          s0 += bflo(v0) + bfhi(v0); s1 += bflo(v1) + bfhi(v1);
          q0 = fmaf(bflo(v0), bflo(v0), q0); q0 = fmaf(bfhi(v0), bfhi(v0), q0);
          q1 = fmaf(bflo(v1), bflo(v1), q1); q1 = fmaf(bfhi(v1), bfhi(v1), q1);
        }
        __syncwarp();
        stTile128(uXw, x0, x1, wiw, ln);
        s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
        q0 += __shfl_xor_sync(0xffffffffu, q0, 1); q0 += __shfl_xor_sync(0xffffffffu, q0, 2);
        q1 += __shfl_xor_sync(0xffffffffu, q1, 1); q1 += __shfl_xor_sync(0xffffffffu, q1, 2);
        const float m0 = s0 * (1.f / gout90::C), m1 = s1 * (1.f / gout90::C);
        const float i0 = rsqrtf(fmaxf(fmaf(q0, 1.f / gout90::C, -m0 * m0), 0.f) + p.eps);
        const float i1 = rsqrtf(fmaxf(fmaf(q1, 1.f / gout90::C, -m1 * m1), 0.f) + p.eps);
        const float n0 = -m0 * i0, n1 = -m1 * i1;
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const float2 gm = ldsF2(sGmT + 8 * nb + 2 * q), bt = ldsF2(sBtT + 8 * nb + 2 * q);
          af[nb >> 1][(nb & 1) * 2]     = packH(fmaf(fmaf(bflo(x0[nb]), i0, n0), gm.x, bt.x), fmaf(fmaf(bfhi(x0[nb]), i0, n0), gm.y, bt.y));
          af[nb >> 1][(nb & 1) * 2 + 1] = packH(fmaf(fmaf(bflo(x1[nb]), i1, n1), gm.x, bt.x), fmaf(fmaf(bfhi(x1[nb]), i1, n1), gm.y, bt.y));
        }
      }
    }

    // ---- Phase 2: exact FP32 W1 (64-col) + ReLU + b1 + FP32 W2 (128-col)
    fenceF(acc);
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    uint32_t hf[4][4];
    auto stepRelu = [&](int j, auto firstTag) __attribute__((always_inline)) {
      constexpr bool IS_FIRST = decltype(firstTag)::value;
      const int s1 = (j & 1) * 2, s2 = s1 + 1, ph = (j >> 1) & 1;
      barWait(wFull + s1, ph);
      if constexpr (!IS_FIRST) {
        wgWait0();
        fenceF(acc);
#pragma unroll
        for (int s = 0; s < 4; ++s) fenceR4(hf[s]);
        __syncwarp();
        if ((threadIdx.x & 31) == 0) barArrive(wEmpty + (s1 ^ 2) + 1);
      }
      float a[32];
      wgFence();
      chainRS64(a, af, desc(su(smem + L::WR_O) + (uint32_t)s1 * 16384u));
      wgCommit();
      wgWait0();
      fenceF(a);
      __syncwarp();
      if ((threadIdx.x & 31) == 0) barArrive(wEmpty + s1);
      const int q2 = (int)threadIdx.x & 3;
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int c0 = 2 * s, c1 = 2 * s + 1;
        const float2 u0 = p.b1 ? __ldg(reinterpret_cast<const float2*>(p.b1 + tr90::BH * j + 8 * c0 + 2 * q2)) : make_float2(0.f, 0.f);
        const float2 u1 = p.b1 ? __ldg(reinterpret_cast<const float2*>(p.b1 + tr90::BH * j + 8 * c1 + 2 * q2)) : make_float2(0.f, 0.f);
        hf[s][0] = packH(reluNan(a[4 * c0 + 0] + u0.x), reluNan(a[4 * c0 + 1] + u0.y));
        hf[s][1] = packH(reluNan(a[4 * c0 + 2] + u0.x), reluNan(a[4 * c0 + 3] + u0.y));
        hf[s][2] = packH(reluNan(a[4 * c1 + 0] + u1.x), reluNan(a[4 * c1 + 1] + u1.y));
        hf[s][3] = packH(reluNan(a[4 * c1 + 2] + u1.x), reluNan(a[4 * c1 + 3] + u1.y));
      }
#pragma unroll
      for (int s = 0; s < 4; ++s) fenceR4(hf[s]);
      barWait(wFull + s2, ph);
      wgFence();
      {
        const uint64_t d2 = desc(su(smem + L::WR_O) + (uint32_t)s2 * 16384u);
        const uint32_t lo = (uint32_t)d2, hi = (uint32_t)(d2 >> 32);
        if constexpr (IS_FIRST) mmaRS0<0>(acc, hf[0], lo, hi);
        else                    mmaRS<0>(acc, hf[0], lo, hi);
        mmaRS<32>(acc, hf[1], lo, hi); mmaRS<64>(acc, hf[2], lo, hi); mmaRS<96>(acc, hf[3], lo, hi);
      }
      wgCommit();
    };
    stepRelu(0, std::true_type{});
#pragma unroll 1
    for (int j = 1; j < NHC; ++j) stepRelu(j, std::false_type{});
    wgWait0();
    fenceF(acc);
#pragma unroll
    for (int s = 0; s < 4; ++s) fenceR4(hf[s]);
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    __syncwarp();
    if ((threadIdx.x & 31) == 0) barArrive(wEmpty + 3);

    const uint32_t uXwE = su(smem + L::XY_O + cw * L::HTILE);
    {
      int wiwE = ((int)threadIdx.x >> 5) & 3, lnE = (int)threadIdx.x & 31;
      asm volatile("" : "+r"(wiwE), "+r"(lnE));
      const int qE = lnE & 3;
      uint32_t x0[16], x1[16];
      ldTile128(x0, x1, uXwE, wiwE, lnE);
      __syncwarp();
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float2 b2 = p.b2 ? __ldg(reinterpret_cast<const float2*>(p.b2 + 8 * nb + 2 * qE)) : make_float2(0.f, 0.f);
        x0[nb] = packB(bflo(x0[nb]) + (acc[4 * nb] + b2.x),     bfhi(x0[nb]) + (acc[4 * nb + 1] + b2.y));
        x1[nb] = packB(bflo(x1[nb]) + (acc[4 * nb + 2] + b2.x), bfhi(x1[nb]) + (acc[4 * nb + 3] + b2.y));
      }
      stTile128(uXwE, x0, x1, wiwE, lnE);
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + cw);
    if ((threadIdx.x & 127) == 0) {
      bool validE;
      const int tIdxE = tileAt(it, cw, validE);
      if (validE) {
        const uint64_t pOutPol = goutPairOutPol(p.pOutProp, p.pOutFrac);
        bool isEdge; int ar = 0, b0 = 0;
        tileOf(tIdxE, isEdge, ar, b0);
        bool done = false;
        if constexpr (EDGE) {
          if (isEdge) {
            if (p.tr) {
#pragma unroll
              for (int r = 0; r < 4; ++r) {
                if (r >= p.er) break;
#pragma unroll
                for (int sl = 0; sl < 2; ++sl)
                  tma3StoreHint(&p.mpEdge, uXwE + sl * 8192 + r * (p.er == 2 ? 4096 : 2048), 64 * sl, p.a0 + ar + r, b0, pOutPol);
              }
            } else {
#pragma unroll
              for (int sl = 0; sl < 2; ++sl) tma3StoreHint(&p.mpEdge, uXwE + sl * 8192, 64 * sl, b0, p.a0 + ar, pOutPol);
            }
            done = true;
          }
        }
        if (!done) {
#pragma unroll
          for (int sl = 0; sl < 2; ++sl)
            tma3StoreHint(&p.mp, uXwE + sl * 8192, 64 * sl, p.tr ? p.a0 + ar : b0, p.tr ? b0 : p.a0 + ar, pOutPol);
        }
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }
    }
  }
  if ((threadIdx.x & 127) == 0) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
#else
  if (threadIdx.x == 0) __trap();
#endif
}
#else
;
#endif
#endif

#if LF_GT3_RELU_HACC && LF_GOUT3_RELU_F16 && !defined(LF_AF3_MAIN_TU)
// ---- goutTrans3ReluF16HaccK (NEON): opt-in HACC f16 WGMMA + W1/W2-overlapped 3-WG F16 ReLU+bias pair transition for cf-af2 (--approx).
template <typename PT>
__global__ void __launch_bounds__(LayT3::NTHR, 1) goutTrans3ReluF16HaccK(const __grid_constant__ PT p)
#if LF_OWN(0)
{
#if LF_GIN90 && defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using namespace tr90;
  using L = LayT3;
  constexpr bool EDGE = std::is_base_of_v<ParamsTE, PT>;
  constexpr int NHC = tr90::I / tr90::BH, PER = 2;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sWout = smem + L::WOUT_O;
  uint8_t* sWg = smem + L::WG_O;
  float* sGmG = reinterpret_cast<float*>(smem + L::F_O);
  float* sBtG = sGmG + gout90::C;
  float* sGmT = sBtG + gout90::C;
  float* sBtT = sGmT + gout90::C;
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t *xFull = bars, *pFull = bars + L::NCWG, *pEmpty = pFull + 1;
  uint64_t *wFull = pEmpty + 1, *wEmpty = wFull + L::NSLOT, *wRes = wEmpty + L::NSLOT;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  auto tileAt = [&](int it, int c, bool& valid) __attribute__((always_inline)) {
    const int stride = (int)gridDim.x, first = (int)blockIdx.x;
    if (p.narrow != 0) {
      const int narFull = p.tiles / (L::NCWG * stride);
      if (it >= narFull) {
        const int narRem = p.tiles - narFull * L::NCWG * stride;
        const int narBase = narRem / stride, narExtra = narRem - narBase * stride;
        const int narLast = narBase + (first < narExtra ? 1 : 0);
        const int narT0 = narFull * L::NCWG * stride + first * narBase + min(first, narExtra);
        valid = c < narLast;
        return min(narT0 + c, p.tiles - 1);
      }
    }
    const int t = L::NCWG * (first + it * stride) + c;
    valid = t < p.tiles;
    return min(t, p.tiles - 1);
  };
  const int nIter = [&]() {
    const int stride = (int)gridDim.x, first = (int)blockIdx.x;
    if (p.narrow != 0) {
      const int narFull = p.tiles / (L::NCWG * stride);
      const int narRem = p.tiles - narFull * L::NCWG * stride;
      const int narBase = narRem / stride, narExtra = narRem - narBase * stride;
      const int narLast = narBase + (first < narExtra ? 1 : 0);
      return narFull + (narLast > 0 ? 1 : 0);
    }
    return first < p.pairs ? (p.pairs - first + stride - 1) / stride : 0;
  }();

  if (tid < gout90::C) {
    sGmG[tid] = p.gmG[tid]; sBtG[tid] = p.btG[tid];
    sGmT[tid] = p.gmT[tid]; sBtT[tid] = p.btT[tid];
  }
  if (tid == 0) {
    for (int c = 0; c < L::NCWG; ++c) barInit(xFull + c, 1);
    barInit(pFull, 1); barInit(pEmpty, 4 * L::NCWG);
    for (int s = 0; s < L::NSLOT; ++s) { barInit(wFull + s, 1); barInit(wEmpty + s, 4 * L::NCWG); }
    barInit(wRes, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wRes, 65536);
    tma3(su(sWout), &p.mw, wRes, 0, 0); tma3(su(sWout) + 16384, &p.mw, wRes, 64, 0);
    tma3(su(sWg), &p.mwg, wRes, 0, 384); tma3(su(sWg) + 16384, &p.mwg, wRes, 64, 384);
  }
  __syncthreads();
  if (!p.prePair) { PDL_WAIT(); PDL_TRIGGER(); }

  auto tileOf = [&](int t, bool& isEdge, int& ar, int& b0) __attribute__((always_inline)) {
    isEdge = false;
    if constexpr (EDGE) {
      if (t >= p.bodyTiles) {
        isEdge = true;
        const int et = t - p.bodyTiles;
        if (p.ec == 1) { ar = et * p.er; b0 = p.tilesRow * 64; }
        else { const int eg = et / 3; ar = eg * 4; b0 = p.tilesRow * 64 + (et - eg * 3) * 16; }
        return;
      }
    }
    const uint32_t ut = (uint32_t)t, d = (uint32_t)p.tilesRow;
    const uint32_t q = ut / d;
    ar = (int)q; b0 = (int)(ut - q * d) * 64;
  };

  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    if (warp == 0 && lane == 0) {
      const bool nar = p.narrow != 0;
      for (int it = 0; it < nIter; ++it) {
        if (it >= 1) barWait(pEmpty, (it - 1) & 1);
        bool pv[L::NCWG]; int pt[L::NCWG], nv = 0;
#pragma unroll
        for (int c = 0; c < L::NCWG; ++c) { pt[c] = tileAt(it, c, pv[c]); if (!nar) pv[c] = true; nv += pv[c] ? 1 : 0; }
        barExpect(pFull, (uint32_t)(nv * L::HTILE));
#pragma unroll
        for (int c = 0; c < L::NCWG; ++c) {
          if (!pv[c]) continue;
          const int t = pt[c];
          const uint32_t dst = su(smem + L::P_O) + (uint32_t)(c * L::HTILE);
          bool isEdge; int ar = 0, b0 = 0;
          tileOf(t, isEdge, ar, b0);
          if constexpr (EDGE) {
            if (isEdge) {
              if (p.tr) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                  if (r >= p.er) break;
#pragma unroll
                  for (int sl = 0; sl < 2; ++sl)
                    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                                 :: "r"(dst + sl * 8192 + r * (p.er == 2 ? 4096 : 2048)), "l"(&p.mpEdge), "r"(su(pFull)), "r"(64 * sl), "r"(p.a0 + ar + r), "r"(b0) : "memory");
                }
              } else {
#pragma unroll
                for (int sl = 0; sl < 2; ++sl)
                  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                               :: "r"(dst + sl * 8192), "l"(&p.mpEdge), "r"(su(pFull)), "r"(64 * sl), "r"(b0), "r"(p.a0 + ar) : "memory");
              }
              continue;
            }
          }
#pragma unroll
          for (int sl = 0; sl < 2; ++sl)
            asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                         :: "r"(dst + sl * 8192), "l"(&p.mp), "r"(su(pFull)), "r"(64 * sl), "r"(p.tr ? p.a0 + ar : b0), "r"(p.tr ? b0 : p.a0 + ar) : "memory");
        }
      }
    } else if (warp == 1) {
      if (p.prePair) { PDL_WAIT(); PDL_TRIGGER(); }
    } else if (warp == 2 && lane == 0) {
      const uint32_t total = (uint32_t)nIter * NHC * PER;
      for (uint32_t w = 0; w < total; ++w) {
        const int s = (int)(w & 3u); const uint32_t u = w >> 2;
        if (u > 0) barWait(wEmpty + s, (u - 1) & 1u);
        const uint32_t dst = su(smem + L::WR_O) + (uint32_t)s * 16384u;
        barExpect(wFull + s, 16384);
        tma3(dst, &p.m1, wFull + s, 0, (int)(w & 15u) * 128);
      }
    }
    __syncwarp();
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n" ::: "memory");
  if (((threadIdx.x & 127) == 0) && p.prePair) PDL_WAIT();
  barWait(wRes, 0);
  for (int it = 0; it < nIter; ++it) {
    const int cw = ((int)threadIdx.x >> 7) - 1;
    bool valid0;
    const int tIdx0 = tileAt(it, cw, valid0);
    if (p.narrow != 0 && !valid0) {
      barWait(pFull, it & 1);
      __syncwarp();
      if ((threadIdx.x & 31) == 0) barArrive(pEmpty);
#pragma unroll 1
      for (int j = 0; j < NHC; ++j) {
        const int s1 = (j & 1) * 2, s2 = s1 + 1, ph = (j >> 1) & 1;
        barWait(wFull + s1, ph);
        __syncwarp();
        if ((threadIdx.x & 31) == 0) { if (j > 0) barArrive(wEmpty + (s1 ^ 2) + 1); barArrive(wEmpty + s1); }
        barWait(wFull + s2, ph);
      }
      __syncwarp();
      if ((threadIdx.x & 31) == 0) barArrive(wEmpty + 3);
      barSync(1 + cw);
      continue;
    }

    if ((threadIdx.x & 127) == 0) {
      const uint32_t uXw = su(smem + L::XY_O + cw * L::HTILE);
      const uint64_t xPol = goutL2Pol(p.xProp);
      bool isEdge; int ar = 0, b0 = 0;
      tileOf(tIdx0, isEdge, ar, b0);
      asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      barExpect(xFull + cw, (uint32_t)L::HTILE);
      bool done = false;
      if constexpr (EDGE) {
        if (isEdge) {
#pragma unroll
          for (int sl = 0; sl < 2; ++sl) tma3LoadHint(uXw + sl * 8192, &p.mxEdge, xFull + cw, 64 * sl, b0, ar, xPol);
          done = true;
        }
      }
      if (!done) {
        tma3LoadHint(uXw, &p.mx, xFull + cw, 0, ar * p.n + b0, 0, xPol);
        tma3LoadHint(uXw + 8192, &p.mx, xFull + cw, 64, ar * p.n + b0, 0, xPol);
      }
    }

    barWait(pFull, it & 1);
    uint32_t af[8][4];
    uint32_t accH[32];
    {
      int wiw = ((int)threadIdx.x >> 5) & 3, ln = (int)threadIdx.x & 31;
      asm volatile("" : "+r"(wiw), "+r"(ln));
      const int q = ln & 3;
      const uint32_t uPw = su(smem + L::P_O + cw * L::HTILE);
      const uint32_t uXw = su(smem + L::XY_O + cw * L::HTILE);
      {
        uint32_t x0[16], x1[16];
        ldTile128(x0, x1, uPw, wiw, ln);
        float s0 = 0.f, s1 = 0.f, q0 = 0.f, q1 = 0.f;
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const float a = bflo(x0[nb]), b = bfhi(x0[nb]), c = bflo(x1[nb]), d = bfhi(x1[nb]);
          s0 += a + b; s1 += c + d;
          q0 = fmaf(a, a, q0); q0 = fmaf(b, b, q0); q1 = fmaf(c, c, q1); q1 = fmaf(d, d, q1);
        }
        s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
        q0 += __shfl_xor_sync(0xffffffffu, q0, 1); q0 += __shfl_xor_sync(0xffffffffu, q0, 2);
        q1 += __shfl_xor_sync(0xffffffffu, q1, 1); q1 += __shfl_xor_sync(0xffffffffu, q1, 2);
        const float m0 = s0 * (1.f / gout90::C), m1 = s1 * (1.f / gout90::C);
        const float i0 = rsqrtf(fmaxf(fmaf(q0, 1.f / gout90::C, -m0 * m0), 0.f) + p.eps);
        const float i1 = rsqrtf(fmaxf(fmaf(q1, 1.f / gout90::C, -m1 * m1), 0.f) + p.eps);
        const float n0 = -m0 * i0, n1 = -m1 * i1;
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const float2 gm = ldsF2(sGmG + 8 * nb + 2 * q), bt = ldsF2(sBtG + 8 * nb + 2 * q);
          af[nb >> 1][(nb & 1) * 2] = packH(fmaf(fmaf(bflo(x0[nb]), i0, n0), gm.x, bt.x), fmaf(fmaf(bfhi(x0[nb]), i0, n0), gm.y, bt.y));
          af[nb >> 1][(nb & 1) * 2 + 1] = packH(fmaf(fmaf(bflo(x1[nb]), i1, n1), gm.x, bt.x), fmaf(fmaf(bfhi(x1[nb]), i1, n1), gm.y, bt.y));
        }
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) fenceR4(af[e]);
      wgFence();
      {
        const uint64_t dwg = desc(su(sWg));
        const uint32_t lo = (uint32_t)dwg, hi = (uint32_t)(dwg >> 32);
        mmaRS128h0<0>(accH, af[0], lo, hi); mmaRS128h<32>(accH, af[1], lo, hi); mmaRS128h<64>(accH, af[2], lo, hi); mmaRS128h<96>(accH, af[3], lo, hi);
        mmaRS128h<16384>(accH, af[4], lo, hi); mmaRS128h<16384 + 32>(accH, af[5], lo, hi); mmaRS128h<16384 + 64>(accH, af[6], lo, hi); mmaRS128h<16384 + 96>(accH, af[7], lo, hi);
      }
      wgCommit();
      barWait(xFull + cw, it & 1);
      uint32_t px[16], py[16];
      ldTile128(px, py, uXw, wiw, ln);
      wgWait0();
      fenceR32(accH);
#pragma unroll
      for (int e = 0; e < 8; ++e) fenceR4(af[e]);
      {
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const float2 qb = p.qb ? __ldg(reinterpret_cast<const float2*>(p.qb + 384 + 8 * nb + 2 * q)) : make_float2(0.f, 0.f);
          const uint32_t hqb = packH(0.5f * qb.x, 0.5f * qb.y);
          uint32_t h0, t0, g0, h1, t1, g1;
          asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(h0) : "r"(accH[2 * nb]),     "r"(0x38003800u), "r"(hqb));
          asm("tanh.approx.f16x2 %0, %1;\n"    : "=r"(t0) : "r"(h0));
          asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(g0) : "r"(t0), "r"(0x38003800u));
          asm("mul.rn.f16x2 %0, %1, %2;\n"     : "=r"(af[nb >> 1][(nb & 1) * 2])     : "r"(px[nb]), "r"(g0));
          asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(h1) : "r"(accH[2 * nb + 1]), "r"(0x38003800u), "r"(hqb));
          asm("tanh.approx.f16x2 %0, %1;\n"    : "=r"(t1) : "r"(h1));
          asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(g1) : "r"(t1), "r"(0x38003800u));
          asm("mul.rn.f16x2 %0, %1, %2;\n"     : "=r"(af[nb >> 1][(nb & 1) * 2 + 1]) : "r"(py[nb]), "r"(g1));
        }
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) fenceR4(af[e]);
      wgFence();
      {
        const uint64_t dw = desc(su(sWout));
        const uint32_t lo = (uint32_t)dw, hi = (uint32_t)(dw >> 32);
        mmaRS128h0<0>(accH, af[0], lo, hi); mmaRS128h<32>(accH, af[1], lo, hi); mmaRS128h<64>(accH, af[2], lo, hi); mmaRS128h<96>(accH, af[3], lo, hi);
        mmaRS128h<16384>(accH, af[4], lo, hi); mmaRS128h<16384 + 32>(accH, af[5], lo, hi); mmaRS128h<16384 + 64>(accH, af[6], lo, hi); mmaRS128h<16384 + 96>(accH, af[7], lo, hi);
      }
      wgCommit();
      {
        uint32_t x0[16], x1[16];
        ldTile128(x0, x1, uPw, wiw, ln);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncwarp();
        if (ln == 0) barArrive(pEmpty);
        wgWait0();
        fenceR32(accH);
#pragma unroll
        for (int e = 0; e < 8; ++e) fenceR4(af[e]);
        float s0 = 0.f, s1 = 0.f, q0 = 0.f, q1 = 0.f;
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const float2 ob = p.ob ? __ldg(reinterpret_cast<const float2*>(p.ob + 8 * nb + 2 * q)) : make_float2(0.f, 0.f);
          const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb]));
          const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb + 1]));
          const uint32_t v0 = packB(bflo(x0[nb]) + (f0.x + ob.x), bfhi(x0[nb]) + (f0.y + ob.y));
          const uint32_t v1 = packB(bflo(x1[nb]) + (f1.x + ob.x), bfhi(x1[nb]) + (f1.y + ob.y));
          x0[nb] = v0; x1[nb] = v1;
          s0 += bflo(v0) + bfhi(v0); s1 += bflo(v1) + bfhi(v1);
          q0 = fmaf(bflo(v0), bflo(v0), q0); q0 = fmaf(bfhi(v0), bfhi(v0), q0);
          q1 = fmaf(bflo(v1), bflo(v1), q1); q1 = fmaf(bfhi(v1), bfhi(v1), q1);
        }
        __syncwarp();
        stTile128(uXw, x0, x1, wiw, ln);
        s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
        q0 += __shfl_xor_sync(0xffffffffu, q0, 1); q0 += __shfl_xor_sync(0xffffffffu, q0, 2);
        q1 += __shfl_xor_sync(0xffffffffu, q1, 1); q1 += __shfl_xor_sync(0xffffffffu, q1, 2);
        const float m0 = s0 * (1.f / gout90::C), m1 = s1 * (1.f / gout90::C);
        const float i0 = rsqrtf(fmaxf(fmaf(q0, 1.f / gout90::C, -m0 * m0), 0.f) + p.eps);
        const float i1 = rsqrtf(fmaxf(fmaf(q1, 1.f / gout90::C, -m1 * m1), 0.f) + p.eps);
        const float n0 = -m0 * i0, n1 = -m1 * i1;
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const float2 gm = ldsF2(sGmT + 8 * nb + 2 * q), bt = ldsF2(sBtT + 8 * nb + 2 * q);
          af[nb >> 1][(nb & 1) * 2]     = packH(fmaf(fmaf(bflo(x0[nb]), i0, n0), gm.x, bt.x), fmaf(fmaf(bfhi(x0[nb]), i0, n0), gm.y, bt.y));
          af[nb >> 1][(nb & 1) * 2 + 1] = packH(fmaf(fmaf(bflo(x1[nb]), i1, n1), gm.x, bt.x), fmaf(fmaf(bfhi(x1[nb]), i1, n1), gm.y, bt.y));
        }
      }
    }

    // ---- Phase 2: HACC f16 W1 (64-col) + ReLU + b1 + overlapped HACC f16 W2 (128-col)
    fenceR32(accH);
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    uint32_t hf[4][4];
    auto stepRelu = [&](int j, auto firstTag) __attribute__((always_inline)) {
      constexpr bool IS_FIRST = decltype(firstTag)::value;
      const int s1 = (j & 1) * 2, s2 = s1 + 1, ph = (j >> 1) & 1;
      barWait(wFull + s1, ph);
      uint32_t ah[16];
      wgFence();
      chainRS64h(ah, af, desc(su(smem + L::WR_O) + (uint32_t)s1 * 16384u));
      wgCommit();
      if constexpr (!IS_FIRST) {
        wgWait1();
        fenceR32(accH);
#pragma unroll
        for (int s = 0; s < 4; ++s) fenceR4(hf[s]);
        __syncwarp();
        if ((threadIdx.x & 31) == 0) barArrive(wEmpty + (s1 ^ 2) + 1);
      }
      wgWait0();
      fenceR16(ah);
      __syncwarp();
      if ((threadIdx.x & 31) == 0) barArrive(wEmpty + s1);
      const int q2 = (int)threadIdx.x & 3;
      const __half2 hz = __float2half2_rn(0.f);
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int c0 = 2 * s, c1 = 2 * s + 1;
        const float2 u0 = p.b1 ? __ldg(reinterpret_cast<const float2*>(p.b1 + tr90::BH * j + 8 * c0 + 2 * q2)) : make_float2(0.f, 0.f);
        const float2 u1 = p.b1 ? __ldg(reinterpret_cast<const float2*>(p.b1 + tr90::BH * j + 8 * c1 + 2 * q2)) : make_float2(0.f, 0.f);
        const __half2 b0 = __float22half2_rn(u0);
        const __half2 b1 = __float22half2_rn(u1);
        const __half2 r0 = __hmax2_nan(__hadd2(*reinterpret_cast<const __half2*>(&ah[2 * c0 + 0]), b0), hz);
        const __half2 r1 = __hmax2_nan(__hadd2(*reinterpret_cast<const __half2*>(&ah[2 * c0 + 1]), b0), hz);
        const __half2 r2 = __hmax2_nan(__hadd2(*reinterpret_cast<const __half2*>(&ah[2 * c1 + 0]), b1), hz);
        const __half2 r3 = __hmax2_nan(__hadd2(*reinterpret_cast<const __half2*>(&ah[2 * c1 + 1]), b1), hz);
        hf[s][0] = *reinterpret_cast<const uint32_t*>(&r0);
        hf[s][1] = *reinterpret_cast<const uint32_t*>(&r1);
        hf[s][2] = *reinterpret_cast<const uint32_t*>(&r2);
        hf[s][3] = *reinterpret_cast<const uint32_t*>(&r3);
      }
#pragma unroll
      for (int s = 0; s < 4; ++s) fenceR4(hf[s]);
      barWait(wFull + s2, ph);
      wgFence();
      {
        const uint64_t d2 = desc(su(smem + L::WR_O) + (uint32_t)s2 * 16384u);
        const uint32_t lo = (uint32_t)d2, hi = (uint32_t)(d2 >> 32);
        if constexpr (IS_FIRST) { mmaRS128h0<0>(accH, hf[0], lo, hi); }
        else { mmaRS128h<0>(accH, hf[0], lo, hi); }
        mmaRS128h<32>(accH, hf[1], lo, hi); mmaRS128h<64>(accH, hf[2], lo, hi); mmaRS128h<96>(accH, hf[3], lo, hi);
      }
      wgCommit();
    };
    stepRelu(0, std::true_type{});
#pragma unroll 1
    for (int j = 1; j < NHC; ++j) stepRelu(j, std::false_type{});

    const uint32_t uXwE = su(smem + L::XY_O + cw * L::HTILE);
    {
      int wiwE = ((int)threadIdx.x >> 5) & 3, lnE = (int)threadIdx.x & 31;
      asm volatile("" : "+r"(wiwE), "+r"(lnE));
      const int qE = lnE & 3;
      uint32_t x0[16], x1[16];
      ldTile128(x0, x1, uXwE, wiwE, lnE);
      wgWait0();
      fenceR32(accH);
#pragma unroll
      for (int s = 0; s < 4; ++s) fenceR4(hf[s]);
#pragma unroll
      for (int e = 0; e < 8; ++e) fenceR4(af[e]);
      __syncwarp();
      if ((threadIdx.x & 31) == 0) barArrive(wEmpty + 3);
      __syncwarp();
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float2 b2 = p.b2 ? __ldg(reinterpret_cast<const float2*>(p.b2 + 8 * nb + 2 * qE)) : make_float2(0.f, 0.f);
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb]));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb + 1]));
        x0[nb] = packB(bflo(x0[nb]) + (f0.x + b2.x), bfhi(x0[nb]) + (f0.y + b2.y));
        x1[nb] = packB(bflo(x1[nb]) + (f1.x + b2.x), bfhi(x1[nb]) + (f1.y + b2.y));
      }
      stTile128(uXwE, x0, x1, wiwE, lnE);
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + cw);
    if ((threadIdx.x & 127) == 0) {
      bool validE;
      const int tIdxE = tileAt(it, cw, validE);
      if (validE) {
        const uint64_t pOutPol = goutPairOutPol(p.pOutProp, p.pOutFrac);
        bool isEdge; int ar = 0, b0 = 0;
        tileOf(tIdxE, isEdge, ar, b0);
        bool done = false;
        if constexpr (EDGE) {
          if (isEdge) {
            if (p.tr) {
#pragma unroll
              for (int r = 0; r < 4; ++r) {
                if (r >= p.er) break;
#pragma unroll
                for (int sl = 0; sl < 2; ++sl)
                  tma3StoreHint(&p.mpEdge, uXwE + sl * 8192 + r * (p.er == 2 ? 4096 : 2048), 64 * sl, p.a0 + ar + r, b0, pOutPol);
              }
            } else {
#pragma unroll
              for (int sl = 0; sl < 2; ++sl) tma3StoreHint(&p.mpEdge, uXwE + sl * 8192, 64 * sl, b0, p.a0 + ar, pOutPol);
            }
            done = true;
          }
        }
        if (!done) {
#pragma unroll
          for (int sl = 0; sl < 2; ++sl)
            tma3StoreHint(&p.mp, uXwE + sl * 8192, 64 * sl, p.tr ? p.a0 + ar : b0, p.tr ? b0 : p.a0 + ar, pOutPol);
        }
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }
    }
  }
  if ((threadIdx.x & 127) == 0) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
#else
  if (threadIdx.x == 0) __trap();
#endif
}
#else
;
#endif
#endif

// ---- goutTrans3F16K (NEON): pure-16-bit WPACK+FOLD on THREE consumer warpgroups (192 rows/CTA, -33% weight reads & waves).
// Uses chainRS64h (m64n64k16.f16, 16 regs) for W1 gate/up and either f32 (64 regs, byte-exact to goutTrans90K WF) or f16 (32 regs, HACC_W2) for W2.
template <typename PT, bool HACC_W2 = false, bool PP3 = false, bool KEEP_Y = false, bool RF3_TRIM = false, bool X8 = false>
__global__ void __launch_bounds__(LayT3::NTHR, 1) goutTrans3F16K(const __grid_constant__ PT p)
#if LF_OWN(5)
{
  static_assert(!X8 || HACC_W2, "X8 requires HACC_W2");
#if LF_GIN90 && defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using namespace tr90;
  using L = LayT3;
  constexpr bool EDGE = std::is_base_of_v<ParamsTE, PT>;
#if LF_GT3F16_BIAS && LF_GRIDBIAS90_FAST
  constexpr bool BIASED = gridbias90::biased<PT>;
#endif
  constexpr int NHC = tr90::I / tr90::BH, PER = 3;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sWout = smem + L::WOUT_O;
  uint8_t* sWg = smem + L::WG_O;
  float* sGmG = reinterpret_cast<float*>(smem + L::F_O);
  float* sBtG = sGmG + gout90::C;
#if LF_GT3F16_BIAS && LF_GRIDBIAS90_FAST
  float* sGmT = sBtG + gout90::C;
  float* sBtT = sGmT + gout90::C;
#endif
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t *xFull = bars, *pFull = bars + L::NCWG, *pEmpty = pFull + 1;
  uint64_t *wFull = pEmpty + 1, *wEmpty = wFull + L::NSLOT, *wRes = wEmpty + L::NSLOT;
#if LF_GT3F16_BIAS && LF_GRIDBIAS90_FAST
  constexpr int BIAS_META_O = L::SMEM - 16;
  static_assert(BIAS_META_O >= L::BAR_O + (L::NCWG + 2 + 2 * L::NSLOT + 1) * 8,
                "grid bias metadata overlaps goutTrans3F16K barriers");
  uint8_t* sBiasMeta = smem + BIAS_META_O;
#endif

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int stride = (int)gridDim.x, first = (int)blockIdx.x;
  // (warp C272 39a8d5b0's narrow last round: with the triples dealt block, block + grid, ... the last, partial round runs on SOME
  // blocks at full width while the others are done - 200 tokens: 650 tiles = 217 triples on 132 blocks. p.narrow: the tiles left after
  // the rounds every block can fill go to ALL blocks as one narrower last item (0 to 3 tiles), whose idle warpgroups keep the
  // barriers and skip the loads, products and store. The same tiles, each computed once by the same code: the same bytes)
  constexpr bool NARROW_OK = PP3;
  const bool nar = NARROW_OK && p.narrow != 0;
  const int narFull = nar ? p.tiles / (L::NCWG * stride) : 0;                          // (rounds of full triples on every block)
  const int narRem = p.tiles - narFull * L::NCWG * stride, narBase = narRem / stride, narExtra = narRem - narBase * stride;
  const int narLast = narBase + (first < narExtra ? 1 : 0);                            // (tiles of this block's last item)
  const int narT0 = narFull * L::NCWG * stride + first * narBase + min(first, narExtra);
  const int nIter = nar ? narFull + (narLast > 0 ? 1 : 0)
                        : (first < p.pairs ? (p.pairs - first + stride - 1) / stride : 0);     // (p.pairs: triples of tiles here)
  // (the tile of item it, warpgroup c; valid = false: no tile - the last item of a block only)
  auto tileAt = [&](int it, int c, bool& valid) __attribute__((always_inline)) {
    int t;
    if (nar && it >= narFull) { t = narT0 + c; valid = c < narLast; }
    else { t = L::NCWG * (first + it * stride) + c; valid = t < p.tiles; }
    return min(t, p.tiles - 1);
  };

  if (tid < gout90::C) { sGmG[tid] = p.gmG[tid]; sBtG[tid] = p.btG[tid]; }
#if LF_GT3F16_BIAS && LF_GRIDBIAS90_FAST
  if constexpr (BIASED) {
    gridbias90::stage(sGmT, p.gateBias, tid);
    gridbias90::stage(sBtT, p.outBias, tid);
    gridbias90::stageMask(reinterpret_cast<unsigned*>(sBiasMeta), p.gateBias, p.outBias, tid);
  }
#endif
  if (tid == 0) {
    for (int c = 0; c < L::NCWG; ++c) barInit(xFull + c, 1);
    barInit(pFull, 1); barInit(pEmpty, 4 * L::NCWG);
    for (int s = 0; s < L::NSLOT; ++s) { barInit(wFull + s, 1); barInit(wEmpty + s, 4 * L::NCWG); }
    barInit(wRes, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wRes, 65536);
    tma3(su(sWout), &p.mw, wRes, 0, 0); tma3(su(sWout) + 16384, &p.mw, wRes, 64, 0);
    tma3(su(sWg), &p.mwg, wRes, 0, 384); tma3(su(sWg) + 16384, &p.mwg, wRes, 64, 384);
  }
  __syncthreads();
  if (!p.prePair) { PDL_WAIT(); PDL_TRIGGER(); }

#ifndef LF_GOUT_RECIP
#define LF_GOUT_RECIP 1
#endif
  auto tileOf = [&](int t, bool& isEdge, int& ar, int& b0) {
    isEdge = false;
    if constexpr (EDGE) {
      if (t >= p.bodyTiles) {
        isEdge = true;
        const int et = t - p.bodyTiles;
        if (p.ec == 1) { ar = et * p.er; b0 = p.tilesRow * 64; }
        else { const int eg = et / 3; ar = eg * 4; b0 = p.tilesRow * 64 + (et - eg * 3) * 16; }
        return;
      }
    }
    if constexpr (LF_GOUT_RECIP != 0) {
      const uint32_t ut = (uint32_t)t, d = (uint32_t)p.tilesRow;
      const uint32_t q = ut / d;
      ar = (int)q; b0 = (int)(ut - q * d) * 64;
    } else {
      ar = t / p.tilesRow; b0 = (t % p.tilesRow) * 64;
    }
  };

  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    if (warp == 0 && lane == 0) {
      for (int it = 0; it < nIter; ++it) {
        if (it >= 1) barWait(pEmpty, (it - 1) & 1);
        bool pv[L::NCWG]; int pt[L::NCWG], nv = 0;
#pragma unroll
        for (int c = 0; c < L::NCWG; ++c) { pt[c] = tileAt(it, c, pv[c]); if (!nar) pv[c] = true; nv += pv[c] ? 1 : 0; }
        barExpect(pFull, nv * L::HTILE);               // (narrow: a warpgroup without a tile has no pair slab to fill)
#pragma unroll
        for (int c = 0; c < L::NCWG; ++c) {
          if (!pv[c]) continue;
          const int t = pt[c];
          const uint32_t dst = su(smem + L::P_O) + (uint32_t)(c * L::HTILE);
          bool isEdge; int ar = 0, b0 = 0;
          tileOf(t, isEdge, ar, b0);
          if constexpr (EDGE) {
            if (isEdge) {
              if (p.tr) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                  if (r >= p.er) break;
#pragma unroll
                  for (int sl = 0; sl < 2; ++sl) {
                    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                                 :: "r"(dst + sl * 8192 + r * (p.er == 2 ? 4096 : 2048)), "l"(&p.mpEdge), "r"(su(pFull)), "r"(64 * sl), "r"(p.a0 + ar + r), "r"(b0) : "memory");
                  }
                }
              } else {
#pragma unroll
                for (int sl = 0; sl < 2; ++sl) {
                  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                               :: "r"(dst + sl * 8192), "l"(&p.mpEdge), "r"(su(pFull)), "r"(64 * sl), "r"(b0), "r"(p.a0 + ar) : "memory");
                }
              }
              continue;
            }
          }
#pragma unroll
          for (int sl = 0; sl < 2; ++sl) {
            asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                         :: "r"(dst + sl * 8192), "l"(&p.mp), "r"(su(pFull)), "r"(64 * sl), "r"(p.tr ? p.a0 + ar : b0), "r"(p.tr ? b0 : p.a0 + ar) : "memory");
          }
        }
      }
    } else if (warp == 1) {
      if (p.prePair) { PDL_WAIT(); PDL_TRIGGER(); }
    } else if (warp == 2 && lane == 0) {
      const uint32_t total = (uint32_t)nIter * NHC * PER;
      for (uint32_t w = 0; w < total; ++w) {
        const int s = (int)(w % L::NSLOT); const uint32_t u = w / L::NSLOT;
        if (u > 0) barWait(wEmpty + s, (u - 1) & 1);
        const uint32_t dst = su(smem + L::WR_O) + (uint32_t)s * 16384u;
        barExpect(wFull + s, 16384);
        tma3(dst, &p.m1, wFull + s, 0, (int)(w % 24u) * 128);
      }
    }
    __syncwarp();
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n" ::: "memory");
  const int cw = wg - 1;
  const bool elect = (warp & 3) == 0 && lane == 0;
  const uint64_t xPol = goutL2Pol(p.xProp);
  if (elect && p.prePair) PDL_WAIT();
  barWait(wRes, 0);
  uint32_t w = 0;
  for (int it = 0; it < nIter; ++it) {
    bool valid;
    const int tIdx = tileAt(it, cw, valid);
    if constexpr (NARROW_OK) {
      if (nar && !valid) {
        // (no tile in the block's last item: every wait, turn and arrival of the item below in its order, and nothing else)
        barWait(pFull, it & 1);
        __syncwarp();
        if (lane == 0) barArrive(pEmpty);
        const int nextCwI = (cw == 2) ? 0 : (cw + 1);
#pragma unroll 1
        for (int j = 0; j < NHC; ++j) {
          const int s1 = (int)(w % L::NSLOT), s2 = (int)((w + 1) % L::NSLOT), s3 = (int)((w + 2) % L::NSLOT);
          barWait(wFull + s1, (w / L::NSLOT) & 1);
          if (cw || j > 0) asm volatile("barrier.cta.sync %0, 256;\n" :: "r"(4 + cw) : "memory");
          if (j > 0) { __syncwarp(); if (lane == 0) barArrive(wEmpty + (w - 1) % L::NSLOT); }
          barWait(wFull + s2, ((w + 1) / L::NSLOT) & 1);
          if (cw != 2 || j + 1 < NHC) asm volatile("barrier.cta.arrive %0, 256;\n" :: "r"(4 + nextCwI) : "memory");
          __syncwarp();
          if (lane == 0) { barArrive(wEmpty + s1); barArrive(wEmpty + s2); }
          barWait(wFull + s3, ((w + 2) / L::NSLOT) & 1);
          w += 3;
        }
        __syncwarp();
        if (lane == 0) barArrive(wEmpty + (w - 1) % L::NSLOT);
        barSync(1 + cw);
        continue;
      }
    }
    int wiw = warp & 3, ln = lane;
    asm volatile("" : "+r"(wiw), "+r"(ln));
    const int q = ln & 3;
    const uint32_t rl = 16 * wiw + (ln >> 2);
    uint8_t* sPw = smem + L::P_O + cw * L::HTILE;
    uint8_t* sXw = smem + L::XY_O + cw * L::HTILE;
    const uint32_t uPw = su(sPw), uXw = su(sXw);
    if (elect) {
      bool isEdge; int ar = 0, b0 = 0;
      tileOf(tIdx, isEdge, ar, b0);
      asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      if constexpr (X8) {
        barExpect(xFull + cw, 8192);
        bool done = false;
        if constexpr (EDGE) {
          if (isEdge) {
            tma3LoadHint(uXw, &p.mxEdge, xFull + cw, 0, b0, ar, xPol);
            done = true;
          }
        }
        if (!done) {
          tma3LoadHint(uXw, &p.mx, xFull + cw, 0, ar * p.n + b0, 0, xPol);
        }
      } else {
        barExpect(xFull + cw, L::HTILE);
        bool done = false;
        if constexpr (EDGE) {
          if (isEdge) {
#pragma unroll
            for (int sl = 0; sl < 2; ++sl) { tma3LoadHint(uXw + sl * 8192, &p.mxEdge, xFull + cw, 64 * sl, b0, ar, xPol); }
            done = true;
          }
        }
        if (!done) {
          tma3LoadHint(uXw, &p.mx, xFull + cw, 0, ar * p.n + b0, 0, xPol);
          tma3LoadHint(uXw + 8192, &p.mx, xFull + cw, 64, ar * p.n + b0, 0, xPol);
        }
      }
    }
    barWait(pFull, it & 1);
    uint32_t af[8][4];
    {
      uint32_t x0[16], x1[16];
      ldTile128(x0, x1, uPw, wiw, ln);
      float s0 = 0.f, s1 = 0.f, q0 = 0.f, q1 = 0.f;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float a = bflo(x0[nb]), b = bfhi(x0[nb]), c = bflo(x1[nb]), d = bfhi(x1[nb]);
        s0 += a + b; s1 += c + d;
        q0 = fmaf(a, a, q0); q0 = fmaf(b, b, q0); q1 = fmaf(c, c, q1); q1 = fmaf(d, d, q1);
      }
      s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
      q0 += __shfl_xor_sync(0xffffffffu, q0, 1); q0 += __shfl_xor_sync(0xffffffffu, q0, 2);
      q1 += __shfl_xor_sync(0xffffffffu, q1, 1); q1 += __shfl_xor_sync(0xffffffffu, q1, 2);
      const float m0 = s0 * (1.f / gout90::C), m1 = s1 * (1.f / gout90::C);
      const float i0 = rsqrtf(fmaxf(fmaf(q0, 1.f / gout90::C, -m0 * m0), 0.f) + p.eps), i1 = rsqrtf(fmaxf(fmaf(q1, 1.f / gout90::C, -m1 * m1), 0.f) + p.eps);
      const float n0 = -m0 * i0, n1 = -m1 * i1;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float2 gm = ldsF2(sGmG + 8 * nb + 2 * q), bt = ldsF2(sBtG + 8 * nb + 2 * q);
        af[nb >> 1][(nb & 1) * 2] = packH(fmaf(fmaf(bflo(x0[nb]), i0, n0), gm.x, bt.x), fmaf(fmaf(bfhi(x0[nb]), i0, n0), gm.y, bt.y));
        af[nb >> 1][(nb & 1) * 2 + 1] = packH(fmaf(fmaf(bflo(x1[nb]), i1, n1), gm.x, bt.x), fmaf(fmaf(bfhi(x1[nb]), i1, n1), gm.y, bt.y));
      }
    }
    float acc[64];
    uint32_t accH[32];
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    wgFence();
    {
      const uint64_t dwg = desc(su(sWg));
      const uint32_t lo = (uint32_t)dwg, hi = (uint32_t)(dwg >> 32);
      if constexpr (HACC_W2) {
        mmaRS128h0<0>(accH, af[0], lo, hi); mmaRS128h<32>(accH, af[1], lo, hi); mmaRS128h<64>(accH, af[2], lo, hi); mmaRS128h<96>(accH, af[3], lo, hi);
        mmaRS128h<16384>(accH, af[4], lo, hi); mmaRS128h<16384 + 32>(accH, af[5], lo, hi); mmaRS128h<16384 + 64>(accH, af[6], lo, hi); mmaRS128h<16384 + 96>(accH, af[7], lo, hi);
      } else {
        mmaRS0<0>(acc, af[0], lo, hi); mmaRS<32>(acc, af[1], lo, hi); mmaRS<64>(acc, af[2], lo, hi); mmaRS<96>(acc, af[3], lo, hi);
        mmaRS<16384>(acc, af[4], lo, hi); mmaRS<16384 + 32>(acc, af[5], lo, hi); mmaRS<16384 + 64>(acc, af[6], lo, hi); mmaRS<16384 + 96>(acc, af[7], lo, hi);
      }
    }
    wgCommit();
    wgWait0();
    if constexpr (HACC_W2) fenceR32(accH);
    else fenceF(acc);
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    if constexpr (HACC_W2) {
#if LF_GT3F16_BIAS && LF_GRIDBIAS90_FAST && LF_RF3_GT3_HACC
      if constexpr (BIASED) {
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const auto b = gridbias90::loadCachedPair<1>(sGmT, reinterpret_cast<const unsigned*>(sBiasMeta), 8 * nb + 2 * q);
          const float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb]));
          const float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb + 1]));
          const uint32_t v0 = packH(0.5f * gridbias90::addValue(g0.x, b.lo, b.present),
                                    0.5f * gridbias90::addValue(g0.y, b.hi, b.present));
          const uint32_t v1 = packH(0.5f * gridbias90::addValue(g1.x, b.lo, b.present),
                                    0.5f * gridbias90::addValue(g1.y, b.hi, b.present));
          asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(accH[2 * nb]) : "r"(v0));
          asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(accH[2 * nb + 1]) : "r"(v1));
        }
      } else
#endif
      {
#pragma unroll
      for (int i = 0; i < 32; ++i) {
        uint32_t v;
        asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(v) : "r"(accH[i]), "r"(0x38003800u));
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(accH[i]) : "r"(v));
      }
      }
      barWait(xFull + cw, it & 1);
      const __half2 hh = __float2half2_rn(trim16::half<true, RF3_TRIM>());
      if constexpr (X8) {
        uint32_t e0[8], e1[8];
        ldTile128E8Raw(e0, e1, uXw, wiw, ln);
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const uint32_t x0w = cvtE8Pair(e0[nb >> 1], nb & 1);
          const uint32_t x1w = cvtE8Pair(e1[nb >> 1], nb & 1);
          const __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&x0w), hh);
          const __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&x1w), hh);
          const __half2 g0 = __hfma2(h0, *reinterpret_cast<const __half2*>(&accH[2 * nb]), h0);
          const __half2 g1 = __hfma2(h1, *reinterpret_cast<const __half2*>(&accH[2 * nb + 1]), h1);
          af[nb >> 1][(nb & 1) * 2]     = trim16::cut5<true, RF3_TRIM>(*reinterpret_cast<const uint32_t*>(&g0), *reinterpret_cast<const uint32_t*>(&h0));
          af[nb >> 1][(nb & 1) * 2 + 1] = trim16::cut5<true, RF3_TRIM>(*reinterpret_cast<const uint32_t*>(&g1), *reinterpret_cast<const uint32_t*>(&h1));
        }
      } else {
        const uint32_t row = (uint32_t)(16 * wiw + (ln & 15));
        const uint32_t rsw = row & 7u, hi16 = (uint32_t)(ln >> 4), rb = uXw + row * 128u;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          const uint32_t ch = (uint32_t)(2 * (u & 3)) + hi16;
          uint32_t m0, m1, m2, m3;
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(m0), "=r"(m1), "=r"(m2), "=r"(m3)
                       : "r"(rb + (uint32_t)(u >> 2) * 8192u + ((ch ^ rsw) << 4)) : "memory");
          const __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&m0), hh);
          const __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&m1), hh);
          const __half2 h2 = __hmul2(*reinterpret_cast<const __half2*>(&m2), hh);
          const __half2 h3 = __hmul2(*reinterpret_cast<const __half2*>(&m3), hh);
          const __half2 g0 = __hfma2(h0, *reinterpret_cast<const __half2*>(&accH[4 * u + 0]), h0);
          const __half2 g1 = __hfma2(h1, *reinterpret_cast<const __half2*>(&accH[4 * u + 1]), h1);
          const __half2 g2 = __hfma2(h2, *reinterpret_cast<const __half2*>(&accH[4 * u + 2]), h2);
          const __half2 g3 = __hfma2(h3, *reinterpret_cast<const __half2*>(&accH[4 * u + 3]), h3);
          af[u][0] = trim16::cut5<true, RF3_TRIM>(*reinterpret_cast<const uint32_t*>(&g0), *reinterpret_cast<const uint32_t*>(&h0));
          af[u][1] = trim16::cut5<true, RF3_TRIM>(*reinterpret_cast<const uint32_t*>(&g1), *reinterpret_cast<const uint32_t*>(&h1));
          af[u][2] = trim16::cut5<true, RF3_TRIM>(*reinterpret_cast<const uint32_t*>(&g2), *reinterpret_cast<const uint32_t*>(&h2));
          af[u][3] = trim16::cut5<true, RF3_TRIM>(*reinterpret_cast<const uint32_t*>(&g3), *reinterpret_cast<const uint32_t*>(&h3));
        }
      }
    } else {
    barWait(xFull + cw, it & 1);
#if LF_GT3F16_BIAS && LF_GRIDBIAS90_FAST
    if constexpr (BIASED) {
      auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const uint32_t* r0 = reinterpret_cast<const uint32_t*>(sXw + (nb >> 3) * 8192 + swz(rl, (uint32_t)((nb & 7) * 16)) + 4 * q);
        const auto b = gridbias90::loadCachedPair<1>(sGmT, reinterpret_cast<const unsigned*>(sBiasMeta), 8 * nb + 2 * q);
        const uint32_t xa = lds32(r0), xb = lds32(r0 + 8 * 128 / 4);
        const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&xa));
        const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&xb));
        af[nb >> 1][(nb & 1) * 2]     = packH(a0.x * sg(gridbias90::addValue(acc[4 * nb],     b.lo, b.present)),
                                              a0.y * sg(gridbias90::addValue(acc[4 * nb + 1], b.hi, b.present)));
        af[nb >> 1][(nb & 1) * 2 + 1] = packH(a1.x * sg(gridbias90::addValue(acc[4 * nb + 2], b.lo, b.present)),
                                              a1.y * sg(gridbias90::addValue(acc[4 * nb + 3], b.hi, b.present)));
      }
    } else
#endif
    {
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      const uint32_t* r0 = reinterpret_cast<const uint32_t*>(sXw + (nb >> 3) * 8192 + swz(rl, (uint32_t)((nb & 7) * 16)) + 4 * q);
      uint32_t v0, v1, t0, t1;
      v0 = packH(0.5f * acc[4 * nb], 0.5f * acc[4 * nb + 1]);
      v1 = packH(0.5f * acc[4 * nb + 2], 0.5f * acc[4 * nb + 3]);
      asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t0) : "r"(v0));
      asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t1) : "r"(v1));
      const __half2 hh = __float2half2_rn(0.5f);
      const uint32_t xa = lds32(r0), xb = lds32(r0 + 8 * 128 / 4);
      const __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&xa), hh), h1 = __hmul2(*reinterpret_cast<const __half2*>(&xb), hh);
      const __half2 g0 = __hfma2(h0, *reinterpret_cast<const __half2*>(&t0), h0), g1 = __hfma2(h1, *reinterpret_cast<const __half2*>(&t1), h1);
      af[nb >> 1][(nb & 1) * 2] = *reinterpret_cast<const uint32_t*>(&g0);
      af[nb >> 1][(nb & 1) * 2 + 1] = *reinterpret_cast<const uint32_t*>(&g1);
    }
    }
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    wgFence();
    {
      const uint64_t dw = desc(su(sWout));
      const uint32_t lo = (uint32_t)dw, hi = (uint32_t)(dw >> 32);
      if constexpr (HACC_W2) {
        mmaRS128h0<0>(accH, af[0], lo, hi); mmaRS128h<32>(accH, af[1], lo, hi); mmaRS128h<64>(accH, af[2], lo, hi); mmaRS128h<96>(accH, af[3], lo, hi);
        mmaRS128h<16384>(accH, af[4], lo, hi); mmaRS128h<16384 + 32>(accH, af[5], lo, hi); mmaRS128h<16384 + 64>(accH, af[6], lo, hi); mmaRS128h<16384 + 96>(accH, af[7], lo, hi);
      } else {
        mmaRS0<0>(acc, af[0], lo, hi); mmaRS<32>(acc, af[1], lo, hi); mmaRS<64>(acc, af[2], lo, hi); mmaRS<96>(acc, af[3], lo, hi);
        mmaRS<16384>(acc, af[4], lo, hi); mmaRS<16384 + 32>(acc, af[5], lo, hi); mmaRS<16384 + 64>(acc, af[6], lo, hi); mmaRS<16384 + 96>(acc, af[7], lo, hi);
      }
    }
    wgCommit();
    uint32_t y0[16], y1[16];
    {
      uint32_t x0[16], x1[16];
      if constexpr (HACC_W2) {
        ldTile128(x0, x1, uPw, wiw, ln);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncwarp();
        if (ln == 0) barArrive(pEmpty);
      }
      wgWait0();
      if constexpr (HACC_W2) fenceR32(accH);
      else fenceF(acc);
#pragma unroll
      for (int e = 0; e < 8; ++e) fenceR4(af[e]);
      if constexpr (!HACC_W2) {
        ldTile128(x0, x1, uPw, wiw, ln);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncwarp();
        if (ln == 0) barArrive(pEmpty);
      }
      float s0 = 0.f, s1 = 0.f, q0 = 0.f, q1 = 0.f;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        uint32_t v0, v1;
        if constexpr (HACC_W2) {
          const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb]));
          const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb + 1]));
#if LF_GT3F16_BIAS && LF_GRIDBIAS90_FAST && LF_RF3_GT3_HACC
          if constexpr (BIASED) {
            const auto b = gridbias90::loadCachedPair<2>(sBtT, reinterpret_cast<const unsigned*>(sBiasMeta), 8 * nb + 2 * q);
            v0 = packB(bflo(x0[nb]) + gridbias90::addValue(f0.x, b.lo, b.present),
                       bfhi(x0[nb]) + gridbias90::addValue(f0.y, b.hi, b.present));
            v1 = packB(bflo(x1[nb]) + gridbias90::addValue(f1.x, b.lo, b.present),
                       bfhi(x1[nb]) + gridbias90::addValue(f1.y, b.hi, b.present));
          } else
#endif
          {
            v0 = packB(bflo(x0[nb]) + f0.x, bfhi(x0[nb]) + f0.y);
            v1 = packB(bflo(x1[nb]) + f1.x, bfhi(x1[nb]) + f1.y);
          }
        } else {
#if LF_GT3F16_BIAS && LF_GRIDBIAS90_FAST
          if constexpr (BIASED) {
            const auto b = gridbias90::loadCachedPair<2>(sBtT, reinterpret_cast<const unsigned*>(sBiasMeta), 8 * nb + 2 * q);
            v0 = packB(bflo(x0[nb]) + gridbias90::addValue(acc[4 * nb],     b.lo, b.present),
                       bfhi(x0[nb]) + gridbias90::addValue(acc[4 * nb + 1], b.hi, b.present));
            v1 = packB(bflo(x1[nb]) + gridbias90::addValue(acc[4 * nb + 2], b.lo, b.present),
                       bfhi(x1[nb]) + gridbias90::addValue(acc[4 * nb + 3], b.hi, b.present));
          } else
#endif
          {
            v0 = packB(bflo(x0[nb]) + acc[4 * nb],     bfhi(x0[nb]) + acc[4 * nb + 1]);
            v1 = packB(bflo(x1[nb]) + acc[4 * nb + 2], bfhi(x1[nb]) + acc[4 * nb + 3]);
          }
        }
        x0[nb] = v0; x1[nb] = v1;
        if constexpr (KEEP_Y) { y0[nb] = v0; y1[nb] = v1; }
        s0 += bflo(v0) + bfhi(v0); s1 += bflo(v1) + bfhi(v1);
        q0 = fmaf(bflo(v0), bflo(v0), q0); q0 = fmaf(bfhi(v0), bfhi(v0), q0);
        q1 = fmaf(bflo(v1), bflo(v1), q1); q1 = fmaf(bfhi(v1), bfhi(v1), q1);
      }
      if constexpr (!KEEP_Y) {
        __syncwarp();
        stTile128(uXw, x0, x1, wiw, ln);
      }
      s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
      q0 += __shfl_xor_sync(0xffffffffu, q0, 1); q0 += __shfl_xor_sync(0xffffffffu, q0, 2);
      q1 += __shfl_xor_sync(0xffffffffu, q1, 1); q1 += __shfl_xor_sync(0xffffffffu, q1, 2);
      const float m0 = s0 * (1.f / gout90::C), m1 = s1 * (1.f / gout90::C);
      const float i0 = rsqrtf(fmaxf(fmaf(q0, 1.f / gout90::C, -m0 * m0), 0.f) + p.eps), i1 = rsqrtf(fmaxf(fmaf(q1, 1.f / gout90::C, -m1 * m1), 0.f) + p.eps);
      const float n0 = fmaf(-m0, i0, 0.25f), n1 = fmaf(-m1, i1, 0.25f);
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        af[nb >> 1][(nb & 1) * 2]     = trim16::row<HACC_W2, RF3_TRIM>(packH(fmaf(bflo(x0[nb]), i0, trim16::off<HACC_W2, RF3_TRIM>(n0)), fmaf(bfhi(x0[nb]), i0, trim16::off<HACC_W2, RF3_TRIM>(n0))));
        af[nb >> 1][(nb & 1) * 2 + 1] = trim16::row<HACC_W2, RF3_TRIM>(packH(fmaf(bflo(x1[nb]), i1, trim16::off<HACC_W2, RF3_TRIM>(n1)), fmaf(bfhi(x1[nb]), i1, trim16::off<HACC_W2, RF3_TRIM>(n1))));
      }
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    {
      const uint32_t sWu = su(smem + L::WR_O);
      const int nextCw = (cw == 2) ? 0 : (cw + 1);
      auto step3 = [&](int j, auto firstTag) {
        constexpr bool IS_FIRST = decltype(firstTag)::value;
        uint32_t ah[16], bh[16];
        const int s1 = (int)(w % L::NSLOT), s2 = (int)((w + 1) % L::NSLOT), s3 = (int)((w + 2) % L::NSLOT);
        barWait(wFull + s1, (w / L::NSLOT) & 1);
        if constexpr (PP3) {
          if (cw || !IS_FIRST) asm volatile("barrier.cta.sync %0, 256;\n" :: "r"(4 + cw) : "memory");
        }
        wgFence();
        chainRS64h(ah, af, desc(sWu + s1 * 16384));
        wgCommit();
        if constexpr (!IS_FIRST) {
          wgWait1();
          __syncwarp();
          if (lane == 0) barArrive(wEmpty + (w - 1) % L::NSLOT);
        }
        barWait(wFull + s2, ((w + 1) / L::NSLOT) & 1);
        wgFence();
        chainRS64h(bh, af, desc(sWu + s2 * 16384));
        wgCommit();
        if constexpr (PP3) {
          if (cw != 2 || j + 1 < NHC) asm volatile("barrier.cta.arrive %0, 256;\n" :: "r"(4 + nextCw) : "memory");
        }
        wgWait1();
        fenceR16(ah);
        __syncwarp();
        if (lane == 0) barArrive(wEmpty + s1);
        uint32_t sh[16];
#pragma unroll
        for (int e = 0; e < 16; ++e) {
          uint32_t h, t;
          asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h) : "r"(ah[e]), "r"(0x38003800u));
          asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t) : "r"(h));
          asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(sh[e]) : "r"(h), "r"(t));
        }
        wgWait0();
        fenceR16(bh);
        __syncwarp();
        if (lane == 0) barArrive(wEmpty + s2);
        uint32_t hf[4][4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            const int e2 = 2 * (2 * s + (r >> 1)) + (r & 1);
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(hf[s][r]) : "r"(sh[e2]), "r"(bh[e2]));
          }
        }
        barWait(wFull + s3, ((w + 2) / L::NSLOT) & 1);
        wgFence();
        {
          const uint64_t d3 = desc(sWu + s3 * 16384);
          const uint32_t lo = (uint32_t)d3, hi = (uint32_t)(d3 >> 32);
          if constexpr (HACC_W2) {
            if constexpr (IS_FIRST) { mmaRS128h0<0>(accH, hf[0], lo, hi); }
            else { mmaRS128h<0>(accH, hf[0], lo, hi); }
            mmaRS128h<32>(accH, hf[1], lo, hi); mmaRS128h<64>(accH, hf[2], lo, hi); mmaRS128h<96>(accH, hf[3], lo, hi);
          } else {
            downFirst<0>(acc, hf[0], lo, hi, j); mmaRS<32>(acc, hf[1], lo, hi); mmaRS<64>(acc, hf[2], lo, hi); mmaRS<96>(acc, hf[3], lo, hi);
          }
        }
        wgCommit();
#pragma unroll
        for (int s = 0; s < 4; ++s) fenceR4(hf[s]);
        w += 3;
      };
      step3(0, std::true_type{});
#pragma unroll 1
      for (int j = 1; j < NHC; ++j) step3(j, std::false_type{});
    }
    {
      int wiwE = warp & 3, lnE = lane;
      asm volatile("" : "+r"(wiwE), "+r"(lnE));
      uint32_t x0[16], x1[16];
      if constexpr (KEEP_Y) {
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) { x0[nb] = y0[nb]; x1[nb] = y1[nb]; }
      } else {
        ldTile128(x0, x1, uXw, wiwE, lnE);
      }
      wgWait0();
      if constexpr (HACC_W2) fenceR32(accH);
      else fenceF(acc);
#pragma unroll
      for (int e = 0; e < 8; ++e) fenceR4(af[e]);
      __syncwarp();
      if (lane == 0) barArrive(wEmpty + (w - 1) % L::NSLOT);
      if constexpr (!KEEP_Y) __syncwarp();
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        if constexpr (HACC_W2) {
          const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb]));
          const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb + 1]));
          x0[nb] = packB(bflo(x0[nb]) + f0.x, bfhi(x0[nb]) + f0.y);
          x1[nb] = packB(bflo(x1[nb]) + f1.x, bfhi(x1[nb]) + f1.y);
        } else {
          x0[nb] = packB(bflo(x0[nb]) + acc[4 * nb],     bfhi(x0[nb]) + acc[4 * nb + 1]);
          x1[nb] = packB(bflo(x1[nb]) + acc[4 * nb + 2], bfhi(x1[nb]) + acc[4 * nb + 3]);
        }
      }
      stTile128(uXw, x0, x1, wiwE, lnE);
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + cw);
    if (elect && valid) {
      const uint64_t pOutPol = goutPairOutPol(p.pOutProp, p.pOutFrac);
      bool isEdge; int ar = 0, b0 = 0;
      tileOf(tIdx, isEdge, ar, b0);
      bool done = false;
      if constexpr (EDGE) {
        if (isEdge) {
          if (p.tr) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
              if (r >= p.er) break;
#pragma unroll
              for (int sl = 0; sl < 2; ++sl) {
                tma3StoreHint(&p.mpEdge, uXw + sl * 8192 + r * (p.er == 2 ? 4096 : 2048), 64 * sl, p.a0 + ar + r, b0, pOutPol);
              }
            }
          } else {
#pragma unroll
            for (int sl = 0; sl < 2; ++sl) { tma3StoreHint(&p.mpEdge, uXw + sl * 8192, 64 * sl, b0, p.a0 + ar, pOutPol); }
          }
          done = true;
        }
      }
      if (!done) {
#pragma unroll
        for (int sl = 0; sl < 2; ++sl) {
          tma3StoreHint(&p.mp, uXw + sl * 8192, 64 * sl, p.tr ? p.a0 + ar : b0, p.tr ? b0 : p.a0 + ar, pOutPol);
        }
      }
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
  }
  if (elect) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
#else
  if (threadIdx.x == 0) __trap();
#endif
}
#else
;
#endif
#if LF_ROWCOL16
// ---- goutTrans3F16BothK: 16-bit parallel Row+Col pair-attention output + pairTransition (LayT3, 0 B extra SMEM, after bio-rat #1234 & WARP).
//   - Reads pair Z_2 contiguously once (pt.tr = false); shared FP32 LN1(Z_2)+0.25 feeds folded Wg_row (WR_O[0..1]) and resident folded Wg_col (sWg).
//   - Streams X_row (16 KiB contiguous) into uXw, gates into gR[8][4], overlaps X_col (16 KiB transposed) TMA into uXw behind Wg_col WGMMA.
//   - Accumulates dZ_col (resident sWout, SD=0) + dZ_row (WR_O[2..3], SD=1) directly in FP16 accH[32], then adds Z_2 -> LN2 -> W1/W2 SwiGLU -> Z_4.
template <typename PT, bool RF3_TRIM = false>
__global__ void __launch_bounds__(LayT3::NTHR, 1) goutTrans3F16BothK(const __grid_constant__ PT p)
#if LF_OWN(0)
{
#if LF_GIN90 && defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using namespace tr90;
  using L = LayT3;
  constexpr bool EDGE = std::is_same_v<PT, ParamsTF16BothE>;
  constexpr int NHC = tr90::I / tr90::BH, PER = 3;
  constexpr uint32_t SLOTS_PER_IT = 4u + (uint32_t)(NHC * PER);  // 28 slots (exact multiple of L::NSLOT = 4!)
  static_assert(SLOTS_PER_IT % L::NSLOT == 0, "goutTrans3F16BothK slot multiple");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sWout = smem + L::WOUT_O;
  uint8_t* sWg   = smem + L::WG_O;
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t *xFull = bars, *pFull = bars + L::NCWG, *pEmpty = pFull + 1;
  uint64_t *wFull = pEmpty + 1, *wEmpty = wFull + L::NSLOT, *wRes = wEmpty + L::NSLOT;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  auto tileOf = [&](int t, bool& isEdge, int& ar, int& b0) __attribute__((always_inline)) {
    isEdge = false;
    if constexpr (EDGE) {
      if (t >= p.bodyTiles) {
        isEdge = true;
        const int et = t - p.bodyTiles;
        if (p.ec == 1) { ar = et * p.er; b0 = p.tilesRow * 64; }
        else { const int eg = et / 3; ar = eg * 4; b0 = p.tilesRow * 64 + (et - eg * 3) * 16; }
        return;
      }
    }
    const uint32_t ut = (uint32_t)t, d = (uint32_t)p.tilesRow;
    const uint32_t qq = ut / d;
    ar = (int)qq; b0 = (int)(ut - qq * d) * 64;
  };
  auto iterInfo = [&](int& nIterOut, int& narFullOut, int& narLastOut, int& narT0Out) __attribute__((always_inline)) {
    const int stride = (int)gridDim.x, first = (int)blockIdx.x;
    const bool nar = p.narrow != 0;
    narFullOut = nar ? p.tiles / (L::NCWG * stride) : 0;
    const int narRem = p.tiles - narFullOut * L::NCWG * stride, narBase = narRem / stride, narExtra = narRem - narBase * stride;
    narLastOut = narBase + (first < narExtra ? 1 : 0);
    narT0Out = narFullOut * L::NCWG * stride + first * narBase + min(first, narExtra);
    nIterOut = nar ? narFullOut + (narLastOut > 0 ? 1 : 0)
                   : (first < p.pairs ? (p.pairs - first + stride - 1) / stride : 0);
  };

  if (tid == 0) {
    for (int c = 0; c < L::NCWG; ++c) barInit(xFull + c, 1);
    barInit(pFull, 1); barInit(pEmpty, 4 * L::NCWG);
    for (int s = 0; s < L::NSLOT; ++s) { barInit(wFull + s, 1); barInit(wEmpty + s, 4 * L::NCWG); }
    barInit(wRes, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wRes, 65536);
    tma3(su(sWout), &p.mw,  wRes, 0, 0); tma3(su(sWout) + 16384, &p.mw,  wRes, 64, 0);
    tma3(su(sWg),   &p.mwg, wRes, 0, 0); tma3(su(sWg)   + 16384, &p.mwg, wRes, 64, 0);
  }
  __syncthreads();
  if (!p.prePair) { PDL_WAIT(); PDL_TRIGGER(); }

  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    int nIter = 0, narFull = 0, narLast = 0, narT0 = 0;
    iterInfo(nIter, narFull, narLast, narT0);
    const bool nar = p.narrow != 0;
    const int stride = (int)gridDim.x, first = (int)blockIdx.x;
    auto tileAt0 = [&](int it, int c, bool& valid) __attribute__((always_inline)) {
      int t;
      if (nar && it >= narFull) { t = narT0 + c; valid = c < narLast; }
      else { t = L::NCWG * (first + it * stride) + c; valid = t < p.tiles; }
      return min(t, p.tiles - 1);
    };
    if (warp == 0 && lane == 0) {
      for (int it = 0; it < nIter; ++it) {
        if (it >= 1) barWait(pEmpty, (it - 1) & 1);
        bool pv[L::NCWG]; int pt[L::NCWG], nv = 0;
#pragma unroll
        for (int c = 0; c < L::NCWG; ++c) { pt[c] = tileAt0(it, c, pv[c]); if (!nar) pv[c] = true; nv += pv[c] ? 1 : 0; }
        barExpect(pFull, nv * L::HTILE);
#pragma unroll
        for (int c = 0; c < L::NCWG; ++c) {
          if (!pv[c]) continue;
          const int t = pt[c];
          bool isEdge; int ar = 0, b0 = 0;
          tileOf(t, isEdge, ar, b0);
          const uint32_t dst = su(smem + L::P_O) + (uint32_t)(c * L::HTILE);
          const CUtensorMap* mpUse = &p.mp;
          if constexpr (EDGE) { if (isEdge) mpUse = &p.mpEdge; }
#pragma unroll
          for (int sl = 0; sl < 2; ++sl)
            asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                         :: "r"(dst + sl * 8192), "l"(mpUse), "r"(su(pFull)), "r"(64 * sl), "r"(b0), "r"(p.a0 + ar) : "memory");
        }
      }
    } else if (warp == 1) {
      if (p.prePair) { PDL_WAIT(); PDL_TRIGGER(); }
    } else if (warp == 2 && lane == 0) {
      const uint32_t total = (uint32_t)nIter * SLOTS_PER_IT;
      for (uint32_t w = 0; w < total; ++w) {
        const int s = (int)(w % L::NSLOT);
        const uint32_t u = w / L::NSLOT;
        if (u > 0) barWait(wEmpty + s, (u - 1) & 1);
        const uint32_t dst = su(smem + L::WR_O) + (uint32_t)s * 16384u;
        barExpect(wFull + s, 16384);
        const uint32_t step = w % SLOTS_PER_IT;
        if (step < 2u) {
          tma3(dst, &p.mwgRow, wFull + s, (int)(step * 64u), 0);
        } else if (step < 4u) {
          tma3(dst, &p.mwRow, wFull + s, (int)((step - 2u) * 64u), 0);
        } else {
          tma3(dst, &p.m1, wFull + s, 0, (int)(step - 4u) * 128);
        }
      }
    }
    __syncwarp();
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n" ::: "memory");
  int nIter = 0, narFull = 0, narLast = 0, narT0 = 0;
  iterInfo(nIter, narFull, narLast, narT0);
  const bool nar = p.narrow != 0;
  const int stride = (int)gridDim.x, first = (int)blockIdx.x;
  auto tileAt = [&](int it, int c, bool& valid) __attribute__((always_inline)) {
    int t;
    if (nar && it >= narFull) { t = narT0 + c; valid = c < narLast; }
    else { t = L::NCWG * (first + it * stride) + c; valid = t < p.tiles; }
    return min(t, p.tiles - 1);
  };
  const int cw = wg - 1;
  const bool elect = (warp & 3) == 0 && lane == 0;
  const uint64_t xPol = goutL2Pol(p.xProp);
  if (elect && p.prePair) PDL_WAIT();
  barWait(wRes, 0);
  uint32_t w = 0;
  for (int it = 0; it < nIter; ++it) {
    bool valid;
    const int tIdx = tileAt(it, cw, valid);
    if (nar && !valid) {
      barWait(pFull, it & 1);
      __syncwarp();
      if (lane == 0) barArrive(pEmpty);
      const uint32_t phRow = (w / L::NSLOT) & 1u;
      barWait(wFull + 0, phRow); barWait(wFull + 1, phRow);
      __syncwarp();
      if (lane == 0) { barArrive(wEmpty + 0); barArrive(wEmpty + 1); }
      barWait(wFull + 2, phRow); barWait(wFull + 3, phRow);
      __syncwarp();
      if (lane == 0) { barArrive(wEmpty + 2); barArrive(wEmpty + 3); }
      w += 4u;
      const int nextCwI = (cw == 2) ? 0 : (cw + 1);
#pragma unroll 1
      for (int j = 0; j < NHC; ++j) {
        const int s1 = (int)(w % L::NSLOT), s2 = (int)((w + 1) % L::NSLOT), s3 = (int)((w + 2) % L::NSLOT);
        barWait(wFull + s1, (w / L::NSLOT) & 1);
        if (cw || j > 0) asm volatile("barrier.cta.sync %0, 256;\n" :: "r"(4 + cw) : "memory");
        if (j > 0) { __syncwarp(); if (lane == 0) barArrive(wEmpty + (w - 1) % L::NSLOT); }
        barWait(wFull + s2, ((w + 1) / L::NSLOT) & 1);
        if (cw != 2 || j + 1 < NHC) asm volatile("barrier.cta.arrive %0, 256;\n" :: "r"(4 + nextCwI) : "memory");
        __syncwarp();
        if (lane == 0) { barArrive(wEmpty + s1); barArrive(wEmpty + s2); }
        barWait(wFull + s3, ((w + 2) / L::NSLOT) & 1);
        w += 3u;
      }
      __syncwarp();
      if (lane == 0) barArrive(wEmpty + (w - 1) % L::NSLOT);
      barSync(1 + cw);
      continue;
    }

    int wiw = warp & 3, ln = lane;
    asm volatile("" : "+r"(wiw), "+r"(ln));
    uint8_t* sPw = smem + L::P_O + cw * L::HTILE;
    uint8_t* sXw = smem + L::XY_O + cw * L::HTILE;
    const uint32_t uPw = su(sPw), uXw = su(sXw);
    const uint32_t sWu = su(smem + L::WR_O);

    // Issue strided X_col TMA load FIRST into uXw (xFull phase 0), overlapped behind pFull + LN1(Z_2) + resident Wg_col!
    if (elect) {
      bool isEdge; int ar = 0, b0 = 0;
      tileOf(tIdx, isEdge, ar, b0);
      asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      barExpect(xFull + cw, L::HTILE);
      if constexpr (EDGE) {
        if (isEdge) {
          const uint32_t rStep = (p.er == 2) ? 4096u : 2048u;
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            if (r >= p.er) break;
#pragma unroll
            for (int sl = 0; sl < 2; ++sl)
              tma3LoadHint(uXw + sl * 8192u + (uint32_t)r * rStep, &p.mxEdge, xFull + cw, 64 * sl, ar + r, b0, xPol);
          }
        } else {
#pragma unroll
          for (int sl = 0; sl < 2; ++sl)
            tma3LoadHint(uXw + sl * 8192u, &p.mx, xFull + cw, 64 * sl, ar, b0, xPol);
        }
      } else {
#pragma unroll
        for (int sl = 0; sl < 2; ++sl)
          tma3LoadHint(uXw + sl * 8192u, &p.mx, xFull + cw, 64 * sl, ar, b0, xPol);
      }
    }

    // Shared exact FP32 LN1(Z_2) + 0.25f -> af[8][4] (feeds both resident folded Wg_col and streamed folded Wg_row)
    barWait(pFull, it & 1);
    uint32_t af[8][4];
    {
      uint32_t x0[16], x1[16];
      ldTile128(x0, x1, uPw, wiw, ln);
      float s0 = 0.f, s1 = 0.f, q0 = 0.f, q1 = 0.f;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float a = bflo(x0[nb]), b = bfhi(x0[nb]), c = bflo(x1[nb]), d = bfhi(x1[nb]);
        s0 += a + b; s1 += c + d;
        q0 = fmaf(a, a, q0); q0 = fmaf(b, b, q0); q1 = fmaf(c, c, q1); q1 = fmaf(d, d, q1);
      }
      s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
      q0 += __shfl_xor_sync(0xffffffffu, q0, 1); q0 += __shfl_xor_sync(0xffffffffu, q0, 2);
      q1 += __shfl_xor_sync(0xffffffffu, q1, 1); q1 += __shfl_xor_sync(0xffffffffu, q1, 2);
      const float m0 = s0 * (1.f / gout90::C), m1 = s1 * (1.f / gout90::C);
      const float i0 = rsqrtf(fmaxf(fmaf(q0, 1.f / gout90::C, -m0 * m0), 0.f) + p.eps), i1 = rsqrtf(fmaxf(fmaf(q1, 1.f / gout90::C, -m1 * m1), 0.f) + p.eps);
      const float n0 = fmaf(-m0, i0, 0.25f), n1 = fmaf(-m1, i1, 0.25f);
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        af[nb >> 1][(nb & 1) * 2]     = trim16::row<true, RF3_TRIM>(packH(fmaf(bflo(x0[nb]), i0, trim16::off<true, RF3_TRIM>(n0)), fmaf(bfhi(x0[nb]), i0, trim16::off<true, RF3_TRIM>(n0))));
        af[nb >> 1][(nb & 1) * 2 + 1] = trim16::row<true, RF3_TRIM>(packH(fmaf(bflo(x1[nb]), i1, trim16::off<true, RF3_TRIM>(n1)), fmaf(bfhi(x1[nb]), i1, trim16::off<true, RF3_TRIM>(n1))));
      }
    }

    // ---- Phase 1a: Resident Wg_col (sWg, 0 weight wait!) -> gate X_col -> gC[8][4], then overlap contiguous X_row TMA behind Wg_row
    uint32_t accH[32];
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    wgFence();
    {
      const uint64_t dwg = desc(su(sWg));
      const uint32_t lo = (uint32_t)dwg, hi = (uint32_t)(dwg >> 32);
      mmaRS128h0<0>(accH, af[0], lo, hi); mmaRS128h<32>(accH, af[1], lo, hi); mmaRS128h<64>(accH, af[2], lo, hi); mmaRS128h<96>(accH, af[3], lo, hi);
      mmaRS128h<16384>(accH, af[4], lo, hi); mmaRS128h<16384 + 32>(accH, af[5], lo, hi); mmaRS128h<16384 + 64>(accH, af[6], lo, hi); mmaRS128h<16384 + 96>(accH, af[7], lo, hi);
    }
    wgCommit();
    wgWait0();
    fenceR32(accH);
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);

    uint32_t gC[8][4];
    const __half2 hh = __float2half2_rn(trim16::half<true, RF3_TRIM>());
    {
#pragma unroll
      for (int i = 0; i < 32; ++i) {
        uint32_t v;
        asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(v) : "r"(accH[i]), "r"(0x38003800u));
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(accH[i]) : "r"(v));
      }
      barWait(xFull + cw, 0);
      const uint32_t row = (uint32_t)(16 * wiw + (ln & 15));
      const uint32_t rsw = row & 7u, hi16 = (uint32_t)(ln >> 4), rb = uXw + row * 128u;
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const uint32_t ch = (uint32_t)(2 * (u & 3)) + hi16;
        uint32_t m0, m1, m2, m3;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(m0), "=r"(m1), "=r"(m2), "=r"(m3)
                     : "r"(rb + (uint32_t)(u >> 2) * 8192u + ((ch ^ rsw) << 4)) : "memory");
        const __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&m0), hh);
        const __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&m1), hh);
        const __half2 h2 = __hmul2(*reinterpret_cast<const __half2*>(&m2), hh);
        const __half2 h3 = __hmul2(*reinterpret_cast<const __half2*>(&m3), hh);
        const __half2 g0 = __hfma2(h0, *reinterpret_cast<const __half2*>(&accH[4 * u + 0]), h0);
        const __half2 g1 = __hfma2(h1, *reinterpret_cast<const __half2*>(&accH[4 * u + 1]), h1);
        const __half2 g2 = __hfma2(h2, *reinterpret_cast<const __half2*>(&accH[4 * u + 2]), h2);
        const __half2 g3 = __hfma2(h3, *reinterpret_cast<const __half2*>(&accH[4 * u + 3]), h3);
        gC[u][0] = trim16::cut5<true, RF3_TRIM>(*reinterpret_cast<const uint32_t*>(&g0), *reinterpret_cast<const uint32_t*>(&h0));
        gC[u][1] = trim16::cut5<true, RF3_TRIM>(*reinterpret_cast<const uint32_t*>(&g1), *reinterpret_cast<const uint32_t*>(&h1));
        gC[u][2] = trim16::cut5<true, RF3_TRIM>(*reinterpret_cast<const uint32_t*>(&g2), *reinterpret_cast<const uint32_t*>(&h2));
        gC[u][3] = trim16::cut5<true, RF3_TRIM>(*reinterpret_cast<const uint32_t*>(&g3), *reinterpret_cast<const uint32_t*>(&h3));
      }
    }
    barSync(1 + cw);  // all 4 warps done reading X_col from uXw

    // Issue contiguous X_row TMA load into uXw (xFull phase 1), overlapped behind Wg_row WGMMA!
    if (elect) {
      bool isEdge; int ar = 0, b0 = 0;
      tileOf(tIdx, isEdge, ar, b0);
      barExpect(xFull + cw, L::HTILE);
      const CUtensorMap* mxrUse = &p.mxRow;
      if constexpr (EDGE) { if (isEdge) mxrUse = &p.mxRowEdge; }
#pragma unroll
      for (int sl = 0; sl < 2; ++sl)
        tma3LoadHint(uXw + sl * 8192u, mxrUse, xFull + cw, 64 * sl, b0, ar, xPol);
    }

    // ---- Phase 1b: Streamed Wg_row (WR_O[0..1], already prefetched during Phase 1a!) -> gate X_row -> af[8][4]
    const uint32_t phRow = (w / L::NSLOT) & 1u;
    barWait(wFull + 0, phRow);
    barWait(wFull + 1, phRow);
    wgFence();
    {
      const uint64_t dwgR = desc(sWu);
      const uint32_t lo = (uint32_t)dwgR, hi = (uint32_t)(dwgR >> 32);
      mmaRS128h0<0>(accH, af[0], lo, hi); mmaRS128h<32>(accH, af[1], lo, hi); mmaRS128h<64>(accH, af[2], lo, hi); mmaRS128h<96>(accH, af[3], lo, hi);
      mmaRS128h<16384>(accH, af[4], lo, hi); mmaRS128h<16384 + 32>(accH, af[5], lo, hi); mmaRS128h<16384 + 64>(accH, af[6], lo, hi); mmaRS128h<16384 + 96>(accH, af[7], lo, hi);
    }
    wgCommit();
    wgWait0();
    fenceR32(accH);
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    __syncwarp();
    if (lane == 0) { barArrive(wEmpty + 0); barArrive(wEmpty + 1); }
    {
#pragma unroll
      for (int i = 0; i < 32; ++i) {
        uint32_t v;
        asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(v) : "r"(accH[i]), "r"(0x38003800u));
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(accH[i]) : "r"(v));
      }
      barWait(xFull + cw, 1);
      const uint32_t row = (uint32_t)(16 * wiw + (ln & 15));
      const uint32_t rsw = row & 7u, hi16 = (uint32_t)(ln >> 4), rb = uXw + row * 128u;
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const uint32_t ch = (uint32_t)(2 * (u & 3)) + hi16;
        uint32_t m0, m1, m2, m3;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(m0), "=r"(m1), "=r"(m2), "=r"(m3)
                     : "r"(rb + (uint32_t)(u >> 2) * 8192u + ((ch ^ rsw) << 4)) : "memory");
        const __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&m0), hh);
        const __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&m1), hh);
        const __half2 h2 = __hmul2(*reinterpret_cast<const __half2*>(&m2), hh);
        const __half2 h3 = __hmul2(*reinterpret_cast<const __half2*>(&m3), hh);
        const __half2 g0 = __hfma2(h0, *reinterpret_cast<const __half2*>(&accH[4 * u + 0]), h0);
        const __half2 g1 = __hfma2(h1, *reinterpret_cast<const __half2*>(&accH[4 * u + 1]), h1);
        const __half2 g2 = __hfma2(h2, *reinterpret_cast<const __half2*>(&accH[4 * u + 2]), h2);
        const __half2 g3 = __hfma2(h3, *reinterpret_cast<const __half2*>(&accH[4 * u + 3]), h3);
        af[u][0] = trim16::cut5<true, RF3_TRIM>(*reinterpret_cast<const uint32_t*>(&g0), *reinterpret_cast<const uint32_t*>(&h0));
        af[u][1] = trim16::cut5<true, RF3_TRIM>(*reinterpret_cast<const uint32_t*>(&g1), *reinterpret_cast<const uint32_t*>(&h1));
        af[u][2] = trim16::cut5<true, RF3_TRIM>(*reinterpret_cast<const uint32_t*>(&g2), *reinterpret_cast<const uint32_t*>(&h2));
        af[u][3] = trim16::cut5<true, RF3_TRIM>(*reinterpret_cast<const uint32_t*>(&g3), *reinterpret_cast<const uint32_t*>(&h3));
      }
    }

    // ---- Phase 2: Pipelined Wout_col (resident sWout, SD=0) + Wout_row (WR_O[2..3], SD=1) -> accH[32] = dZ_col + dZ_row
    barWait(wFull + 2, phRow);
    barWait(wFull + 3, phRow);
#pragma unroll
    for (int e = 0; e < 8; ++e) { fenceR4(gC[e]); fenceR4(af[e]); }
    wgFence();
    {
      const uint64_t dw = desc(su(sWout));
      const uint32_t lo = (uint32_t)dw, hi = (uint32_t)(dw >> 32);
      mmaRS128h0<0>(accH, gC[0], lo, hi); mmaRS128h<32>(accH, gC[1], lo, hi); mmaRS128h<64>(accH, gC[2], lo, hi); mmaRS128h<96>(accH, gC[3], lo, hi);
      mmaRS128h<16384>(accH, gC[4], lo, hi); mmaRS128h<16384 + 32>(accH, gC[5], lo, hi); mmaRS128h<16384 + 64>(accH, gC[6], lo, hi); mmaRS128h<16384 + 96>(accH, gC[7], lo, hi);
    }
    {
      const uint64_t dwR = desc(sWu + 32768u);
      const uint32_t lo = (uint32_t)dwR, hi = (uint32_t)(dwR >> 32);
      mmaRS128h<0>(accH, af[0], lo, hi); mmaRS128h<32>(accH, af[1], lo, hi); mmaRS128h<64>(accH, af[2], lo, hi); mmaRS128h<96>(accH, af[3], lo, hi);
      mmaRS128h<16384>(accH, af[4], lo, hi); mmaRS128h<16384 + 32>(accH, af[5], lo, hi); mmaRS128h<16384 + 64>(accH, af[6], lo, hi); mmaRS128h<16384 + 96>(accH, af[7], lo, hi);
    }
    wgCommit();
    w += 4u;

    // ---- Phase 3: Z_3 = Z_2 + (dZ_col + dZ_row), store Z_3 -> uXw, compute LN2(Z_3) -> af[8][4]
    {
      uint32_t x0[16], x1[16];
      ldTile128(x0, x1, uPw, wiw, ln);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      __syncwarp();
      if (ln == 0) barArrive(pEmpty);
      wgWait0();
      fenceR32(accH);
#pragma unroll
      for (int e = 0; e < 8; ++e) { fenceR4(gC[e]); fenceR4(af[e]); }
      __syncwarp();
      if (lane == 0) { barArrive(wEmpty + 2); barArrive(wEmpty + 3); }
      float s0 = 0.f, s1 = 0.f, q0 = 0.f, q1 = 0.f;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb]));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb + 1]));
        const uint32_t v0 = packB(bflo(x0[nb]) + f0.x, bfhi(x0[nb]) + f0.y);
        const uint32_t v1 = packB(bflo(x1[nb]) + f1.x, bfhi(x1[nb]) + f1.y);
        x0[nb] = v0; x1[nb] = v1;
        s0 += bflo(v0) + bfhi(v0); s1 += bflo(v1) + bfhi(v1);
        q0 = fmaf(bflo(v0), bflo(v0), q0); q0 = fmaf(bfhi(v0), bfhi(v0), q0);
        q1 = fmaf(bflo(v1), bflo(v1), q1); q1 = fmaf(bfhi(v1), bfhi(v1), q1);
      }
      barSync(1 + cw);  // all 4 warps done reading X_row from uXw before overwriting uXw with Z_3
      stTile128(uXw, x0, x1, wiw, ln);
      s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
      q0 += __shfl_xor_sync(0xffffffffu, q0, 1); q0 += __shfl_xor_sync(0xffffffffu, q0, 2);
      q1 += __shfl_xor_sync(0xffffffffu, q1, 1); q1 += __shfl_xor_sync(0xffffffffu, q1, 2);
      const float m0 = s0 * (1.f / gout90::C), m1 = s1 * (1.f / gout90::C);
      const float i0 = rsqrtf(fmaxf(fmaf(q0, 1.f / gout90::C, -m0 * m0), 0.f) + p.eps), i1 = rsqrtf(fmaxf(fmaf(q1, 1.f / gout90::C, -m1 * m1), 0.f) + p.eps);
      const float n0 = fmaf(-m0, i0, 0.25f), n1 = fmaf(-m1, i1, 0.25f);
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        af[nb >> 1][(nb & 1) * 2]     = trim16::row<true, RF3_TRIM>(packH(fmaf(bflo(x0[nb]), i0, trim16::off<true, RF3_TRIM>(n0)), fmaf(bfhi(x0[nb]), i0, trim16::off<true, RF3_TRIM>(n0))));
        af[nb >> 1][(nb & 1) * 2 + 1] = trim16::row<true, RF3_TRIM>(packH(fmaf(bflo(x1[nb]), i1, trim16::off<true, RF3_TRIM>(n1)), fmaf(bfhi(x1[nb]), i1, trim16::off<true, RF3_TRIM>(n1))));
      }
    }

    // ---- Phase 4: SwiGLU W1/W2 ring (identical to goutTrans3F16K<HACC_W2=true, PP3=true>)
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    {
      const int nextCw = (cw == 2) ? 0 : (cw + 1);
      auto step3 = [&](int j, auto firstTag) {
        constexpr bool IS_FIRST = decltype(firstTag)::value;
        uint32_t ah[16], bh[16];
        const int s1 = (int)(w % L::NSLOT), s2 = (int)((w + 1) % L::NSLOT), s3 = (int)((w + 2) % L::NSLOT);
        barWait(wFull + s1, (w / L::NSLOT) & 1);
        if (cw || !IS_FIRST) asm volatile("barrier.cta.sync %0, 256;\n" :: "r"(4 + cw) : "memory");
        wgFence();
        chainRS64h(ah, af, desc(sWu + s1 * 16384));
        wgCommit();
        if constexpr (!IS_FIRST) {
          wgWait1();
          __syncwarp();
          if (lane == 0) barArrive(wEmpty + (w - 1) % L::NSLOT);
        }
        barWait(wFull + s2, ((w + 1) / L::NSLOT) & 1);
        wgFence();
        chainRS64h(bh, af, desc(sWu + s2 * 16384));
        wgCommit();
        if (cw != 2 || j + 1 < NHC) asm volatile("barrier.cta.arrive %0, 256;\n" :: "r"(4 + nextCw) : "memory");
        wgWait1();
        fenceR16(ah);
        __syncwarp();
        if (lane == 0) barArrive(wEmpty + s1);
        uint32_t sh[16];
#pragma unroll
        for (int e = 0; e < 16; ++e) {
          uint32_t h, t;
          asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h) : "r"(ah[e]), "r"(0x38003800u));
          asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t) : "r"(h));
          asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(sh[e]) : "r"(h), "r"(t));
        }
        wgWait0();
        fenceR16(bh);
        __syncwarp();
        if (lane == 0) barArrive(wEmpty + s2);
        uint32_t hf[4][4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            const int e2 = 2 * (2 * s + (r >> 1)) + (r & 1);
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(hf[s][r]) : "r"(sh[e2]), "r"(bh[e2]));
          }
        }
        barWait(wFull + s3, ((w + 2) / L::NSLOT) & 1);
        wgFence();
        {
          const uint64_t d3 = desc(sWu + s3 * 16384);
          const uint32_t lo = (uint32_t)d3, hi = (uint32_t)(d3 >> 32);
          if constexpr (IS_FIRST) { mmaRS128h0<0>(accH, hf[0], lo, hi); }
          else { mmaRS128h<0>(accH, hf[0], lo, hi); }
          mmaRS128h<32>(accH, hf[1], lo, hi); mmaRS128h<64>(accH, hf[2], lo, hi); mmaRS128h<96>(accH, hf[3], lo, hi);
        }
        wgCommit();
#pragma unroll
        for (int s = 0; s < 4; ++s) fenceR4(hf[s]);
        w += 3u;
      };
      step3(0, std::true_type{});
#pragma unroll 1
      for (int j = 1; j < NHC; ++j) step3(j, std::false_type{});
    }

    // ---- Phase 5: Z_4 = Z_3 + W2 -> contiguous TMA store to pair
    {
      int wiwE = warp & 3, lnE = lane;
      asm volatile("" : "+r"(wiwE), "+r"(lnE));
      uint32_t x0[16], x1[16];
      ldTile128(x0, x1, uXw, wiwE, lnE);
      wgWait0();
      fenceR32(accH);
#pragma unroll
      for (int e = 0; e < 8; ++e) fenceR4(af[e]);
      __syncwarp();
      if (lane == 0) barArrive(wEmpty + (w - 1) % L::NSLOT);
      __syncwarp();
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb]));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb + 1]));
        x0[nb] = packB(bflo(x0[nb]) + f0.x, bfhi(x0[nb]) + f0.y);
        x1[nb] = packB(bflo(x1[nb]) + f1.x, bfhi(x1[nb]) + f1.y);
      }
      stTile128(uXw, x0, x1, wiwE, lnE);
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + cw);
    if (elect && valid) {
      const uint64_t pOutPol = goutPairOutPol(p.pOutProp, p.pOutFrac);
      bool isEdge; int ar = 0, b0 = 0;
      tileOf(tIdx, isEdge, ar, b0);
      const CUtensorMap* mpUse = &p.mp;
      if constexpr (EDGE) { if (isEdge) mpUse = &p.mpEdge; }
#pragma unroll
      for (int sl = 0; sl < 2; ++sl)
        tma3StoreHint(mpUse, uXw + sl * 8192u, 64 * sl, b0, p.a0 + ar, pOutPol);
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
  }
  if (elect) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
#else
  if (threadIdx.x == 0) __trap();
#endif
}
#else
;
#endif
#endif
#else
LF_H90_LAUNCH(void tu_launchGoutTrans(bool useEdge, bool use3, bool ab3, bool w1h, bool goE8, int kind, const ParamsT* pt, const ParamsTE* pte,
                        int sms, cudaStream_t stream, bool usePdl, bool gatherE8 = false));
#if LF_GT3_TIN8
LF_H90_LAUNCH(void tu_launchGoutTransTin(bool useEdge, bool gatherE8, const ParamsTTin8* pt, const ParamsTTin8E* pte,
                           int sms, cudaStream_t stream, bool usePdl));
#endif
#if LF_ROWCOL8
LF_H90_LAUNCH(void tu_launchGoutTransBoth(bool useEdge, bool fuseTin, const ParamsTTin8Both* pt, const ParamsTTin8BothE* pte,
                            int sms, cudaStream_t stream, bool usePdl));
#if LF_RF3_ROWCOL8
LF_H90_LAUNCH(void tu_launchGoutTransBothBias(bool useEdge, bool fuseTin, const ParamsTTin8Both* pt, const ParamsTTin8BothE* pte,
                                const float* qbRow, const float* obRow, int sms, cudaStream_t stream, bool usePdl));
#endif
#endif
#if LF_ROWCOL16
LF_H90_LAUNCH(void tu_launchGoutTransF16Both(bool useEdge, const ParamsTF16Both* pt, const ParamsTF16BothE* pte,
                               int sms, cudaStream_t stream, bool usePdl));
#endif
#if LF_RF3_FUSE
LF_H90_LAUNCH(void tu_launchGoutTransBias(bool useEdge, bool use3, bool ab3, bool w1h, bool goE8, int kind, const ParamsT* pt, const ParamsTE* pte,
                        int sms, cudaStream_t stream, bool usePdl, bool gatherE8 = false));
#endif
#endif

#if !defined(LF_GOUT90_TU)
// goutTrans3K or goutTrans90K: a 3-warpgroup pass costs ~1.45x a 2-warpgroup one with W1's gate and up paired in n64 (AB; 1.58x
// in n32 quarters), so the 3-warpgroup form runs where its passes x 1.5 beat the 2-warpgroup passes and are at least three
// (GH200 nsys, goutTrans a fold: 522 116.7 -> 109.6 ms, 11 passes against 17; 387 65.3 -> 65.2, 7 against 10, not taken; 261
// trunk -1.4 ms with AB over the n32 form; forced at 140, 2 passes against 2: +6.0 ms). AF3_GT3=0 / 1 forces it, AF3_GT3_AB=0
// the n32 quarters.
inline bool gt3Ab() { static const bool on = true; return on; }
inline bool gt3Always(int tiles, int sms) { return LF_GT3_ALWAYS && sms == 132 && tiles >= 4 * sms + 1 && lfmath::allowApprox(); }
inline bool gt3Use(int tiles, int sms) {
  if (gt3Always(tiles, sms)) return true;
  static const int env = -1;
  if (env >= 0) return env != 0;
  const bool ap = lfmath::allowApprox();
  if (sms <= 114 && tiles < (ap ? 2400 : 4500)) return false;
  const int p2 = (tiles + 1) / 2, p3 = (tiles + 2) / 3;
  const int w2 = (p2 + sms - 1) / sms, w3 = (p3 + sms - 1) / sms;
  return w3 >= 3 && (ap ? (136 * w3 < 100 * w2) : (143 * w3 < 100 * w2));
}
// The longest input whose two output writers (this one and goutggin90's) launch ahead of the kernel before them: past it the early launch
// costs a little (H100, OpenBind-0: the trunk 4 to 10 ms slower with it at 600 to 1,000 tokens; at 200 it gains one).
inline int outPdlMaxN() { return 512; }
#if LF_GT3_TIN8 || LF_ROWCOL8
#ifndef LF_GT3_TIN8_EDGE_MODE
#define LF_GT3_TIN8_EDGE_MODE 1
#endif
inline bool gtTinEdgeOn(int n) {
  const int rem = n & 63;
#if LF_ROWCOL8
  if (ROWCOL8.rowSaved) return rem > 0 && rem <= 48 && n >= 64;
#endif
  if constexpr (LF_GT3_TIN8_EDGE_MODE == 0) return n >= 769 && rem > 16 && rem <= 32;
  if constexpr (LF_GT3_TIN8_EDGE_MODE == 2) return rem > 0 && rem <= 48 && n >= 64;
  return (n >= 577 && rem > 16 && rem <= 32) || (n >= LF_GT3_TIN8_MIN && rem > 0 && rem <= 16);
}
LF_ONCE_H bool canFuseTin8(int n)
#if LF_BODY_H
{
  const bool e8On = fp8Phase90();
  const FuseTrans& ft = FUSE_TRANS;
  if (!e8On || !lfmath::allowApprox() || !haccAllowed() || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD || !gt3Ab()) return false;
  if (hasW("trunk.embedder.helicoContact") || ft.relu || ft.b1 || ft.b2) return false;
#if LF_ROWCOL8
  if (ROWCOL8.rowSaved) return true;
#endif
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  const int rem = n & 63, bodyTilesRow = n / 64, tilesRow = (n + 63) / 64;
  const int fullPairs = (n * tilesRow + 1) / 2;
  const int transTiles = (int)(((size_t)n * n + tr90::BM - 1) / tr90::BM);
  const int fWaves = (fullPairs + sms - 1) / sms, tWaves = (transTiles + sms - 1) / sms;
  if (gtTinEdgeOn(n) && rem > 0 && rem <= 48 && n >= 64) {
    const int ec = (rem > 32 && rem <= 48) ? 3 : 1;
    const int er = (rem <= 16 || ec == 3) ? 4 : 2;
    const int eTiles = n * bodyTilesRow + ec * ((n + er - 1) / er);
    const int eWaves = ((eTiles + 1) / 2 + sms - 1) / sms;
    if (eWaves * 100 <= tWaves * 110 && gt3Use(eTiles, sms)) return true;
  }
  if (fWaves * 100 > tWaves * 110) return false;
  return gt3Use(n * tilesRow, sms);
}
#else
;
#endif
#endif
LF_ONCE_H bool runGateTrans(const half* gathered, const half* Wout, const float* ob, float* pair, int n, size_t q0, size_t rows, bool tr)
#if LF_BODY_H
{
  static const bool enabled = true;
  static const bool edgeEnabled = true;
  if (!enabled) return false;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  const int rowCount = (int)(rows / n), rem = n & 63, bodyTilesRow = n / 64;
  const int tilesRow = (n + 63) / 64;
  if (q0 == 0) {
    const size_t chunkR = rows / n, remR = (size_t)n % chunkR;
    if (remR != 0 && (remR < 64 || remR * (size_t)n < (size_t)h90Min() * h90Min())) return false;
    const int fullPairs = (n * tilesRow + 1) / 2;
    const int transTiles = (int)(((size_t)n * n + tr90::BM - 1) / tr90::BM);
    const int fWaves = (fullPairs + sms - 1) / sms, tWaves = (transTiles + sms - 1) / sms;
    static const bool e32On = true;   // (claude: 2 x 32 edge tiles for 17..32-column tails)
    static const bool e48On = true;   // (3 x 4x16 edge tiles for 33..48-column tails, e.g. 1000/1200)
    const int ecQ = (rem > 32 && rem <= 48) ? 3 : 1;
    const int erQ = (rem <= 16 || ecQ == 3) ? 4 : 2;
    const int fullEdgePairs = (n * bodyTilesRow + ecQ * ((n + erQ - 1) / erQ) + 1) / 2;
    const int edgeWaves = (fullEdgePairs + sms - 1) / sms;
    // (on a tie in waves at n >= 256 the edge form still wins: fewer tiles a block - 1110 against 1305 at 261 - so fewer weight
    // passes, fewer blocks in the last wave, and split W2; at smaller n such as 196 the tie regresses +0.8 ms on both SXM & GH200)
    // (claude, after Fable's 257 hole and ChatGPT's count: where the waves count sends the 2-D form to the unfused path - 129,
    // 257-259, 385-389 tokens - the edge form is taken instead: the unfused path is two kernels and a pair round trip, which
    // its waves do not count; 257-259 8-bit trunk 214.3 -> 197.4 ms on a GH200. AF3_GT_EDGE_UNF=0: the count alone)
    static const bool edgeOverUnfused = true;
    const bool edgeShape = edgeEnabled && rem > 0 && (rem <= 16 || (e32On && rem <= 32) || (e48On && rem <= 48)) && n >= 64;
#if LF_ROWCOL8
    const bool rc8Saved = ROWCOL8.rowSaved && tr && q0 == 0 && rows == (size_t)n * n && ROWCOL8.n == n;
#else
    constexpr bool rc8Saved = false;
#endif
#if LF_ROWCOL16
    const bool rc16Saved = ROWCOL16.rowSaved && tr && q0 == 0 && rows == (size_t)n * n && ROWCOL16.n == n;
#else
    constexpr bool rc16Saved = false;
#endif
    const bool rcAnySaved = rc8Saved || rc16Saved;
#if LF_GT3_TIN8 || LF_ROWCOL8
    const bool wantTinQ = FUSE_TIN8.want && !FUSE_TIN8.done && tr && rows == (size_t)n * n && FUSE_TIN8.L == n &&
                          !fl90::GATE_OUT.qb && !ob && canFuseTin8(n);
    const bool useEdge = (!wantTinQ || gtTinEdgeOn(n)) && edgeShape && (((edgeWaves < fWaves || (edgeWaves == fWaves && n >= 256)) && (rcAnySaved || edgeWaves * 100 <= tWaves * 110)) ||
                                       (edgeOverUnfused && fWaves * 100 > tWaves * 110));
#else
    const bool useEdge = edgeShape && (((edgeWaves < fWaves || (edgeWaves == fWaves && n >= 256)) && (rcAnySaved || edgeWaves * 100 <= tWaves * 110)) ||
                                       (edgeOverUnfused && fWaves * 100 > tWaves * 110));
#endif
    if (!rcAnySaved && !useEdge && fWaves * 100 > tWaves * 110) return false;
    FUSE_TRANS.active = true;
    FUSE_TRANS.useEdge = useEdge;
  } else if (!FUSE_TRANS.active) return false;
  const fl90::GateOut& go = fl90::GATE_OUT;
  const FuseTrans& ft = FUSE_TRANS;
  const bool e8On = fp8Phase90();
  const bool e8Model = !hasW("trunk.embedder.helicoContact");      // (Helico carries its contact table; asked each call - a server may change models)
  const bool e8 = e8On && e8Model && !ft.relu && !ft.b1 && !ft.b2;
#if LF_GOUT3_RELU_E8 && !defined(LF_AF3_MAIN_TU)
  const bool e8Relu = e8On && e8Model && ft.relu;
#else
  constexpr bool e8Relu = false;
#endif
  static const bool pkOn = true;
  static const bool gtOptEnv = true;
  static const bool gtWpackEnv = true;
  static const bool gtFoldEnv = true;
  const bool biased = gridbias90::enabled() && (go.qb || ob);
#if defined(LF_AF3_MAIN_TU) || defined(LF_PAIR90_TU_SPLIT)
#if LF_RF3_FUSE
  const auto launchTrans = biased ? tu_launchGoutTransBias : tu_launchGoutTrans;
#else
  const auto launchTrans = tu_launchGoutTrans;
#endif
#endif
  const bool gtOpt = gtOptEnv && !ft.relu && ((!go.qb && !ob) || biased) && pkOn;
#if defined(LF_AF3_MAIN_TU) || defined(LF_PAIR90_TU_SPLIT)
  // Both the two- and three-warpgroup E8 transitions can use half W1 sums.
  // Select their float W1 kernels when a retry is disabled or already running.
  auto enableW1h = [&](ParamsT& p) {
    if (!e8 || !gtOpt || !lfmath::allowApprox() || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return false;
    p.w1Rows = rowCount;
    p.w1Ovf = fl90::pvOvfDev();
    fl90::PV_HACC_USED = true;
    return true;
  };
#endif
  const bool gtWpack = gtOpt && !e8 && gtWpackEnv;
  // LN folding and packed SwiGLU (OPT || p.pk) follow the parent's default
  // F16 path (pkOn=true even without HACC). Biased attention gates stay FP32.
  const bool gtFold = GT_ALU && gtWpack && gtFoldEnv;
  const int nTilesEst = ft.useEdge
      ? (rowCount * bodyTilesRow + ((rem > 32 && rem <= 48) ? 3 : 1) * ((rowCount + ((rem <= 16 || (rem > 32 && rem <= 48)) ? 4 : 2) - 1) / ((rem <= 16 || (rem > 32 && rem <= 48)) ? 4 : 2)))
      : (rowCount * tilesRow);
#if defined(LF_GOUT3_RELU_F16) && LF_GOUT3_RELU_F16 && !defined(LF_AF3_MAIN_TU)
  const bool relu3F16 = GT_ALU && !e8 && !e8Relu && ft.relu && biased && nTilesEst > 2 * sms;
#if LF_GT3_RELU_HACC
  // Kind 3 previously used FP32 sums unconditionally, independent of the other paths' p.hacc.
  const bool relu3Hacc = approxAllowed(2) && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
#endif
#else
  constexpr bool relu3F16 = false;
#endif
  static LF_TLS std::map<std::tuple<const half*, const half*, const float*, const float*, int>, half*> f16RingMade;
  static LF_TLS bool f16RingHook = false;
  static LF_TLS cudaStream_t f16RingSide = nullptr;
  if (!f16RingHook) { FORGET_HOOKS.push_back([] { for (auto& kv : f16RingMade) CK(cudaFreeAsync(kv.second, STREAM)); f16RingMade.clear(); }); f16RingHook = true; }
  half* f16Ring = nullptr;
  if (gtWpack) {
    const int drop = ptc::f16WeightDropBits(2);
    auto key = std::make_tuple(ft.W1, ft.W2, gtFold ? ft.gmT : nullptr, gtFold ? ft.btT : nullptr, drop);
    half*& d = f16RingMade[key];
    if (!d) {
      CK(keptMalloc(&d, (size_t)24 * 128 * 64 * sizeof(half)));
      cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
      CK(cudaStreamIsCapturing(STREAM, &cap));
      auto launchPack = [&](cudaStream_t st) {
        if (gtFold) packF16RingFoldK<<<1536, 128, 0, st>>>(ft.W1, ft.W2, ft.gmT, ft.btT, d, drop);
        else        packF16RingK<<<(24 * 128 * 64 + 255) / 256, 256, 0, st>>>(ft.W1, ft.W2, d, drop);
      };
      if (cap == cudaStreamCaptureStatusNone) {
        launchPack(STREAM);
        pdlMarkPack();
      } else {
        CaptureRelaxed scope;
        if (!f16RingSide) CK(cudaStreamCreateWithFlags(&f16RingSide, cudaStreamNonBlocking));
        launchPack(f16RingSide);
        CK(cudaStreamSynchronize(f16RingSide));
      }
    }
    f16Ring = d;
  }
  static LF_TLS std::map<std::tuple<const half*, const half*, int>, half*> f16RingReluMade;
  static LF_TLS bool f16RingReluHook = false;
  if (!f16RingReluHook) { FORGET_HOOKS.push_back([] { for (auto& kv : f16RingReluMade) CK(cudaFreeAsync(kv.second, STREAM)); f16RingReluMade.clear(); }); f16RingReluHook = true; }
  half* f16RingRelu = nullptr;
  if (relu3F16) {
    const int drop = ptc::f16WeightDropBits(0);
    auto key = std::make_tuple(ft.W1, ft.W2, drop);
    half*& d = f16RingReluMade[key];
    if (!d) {
      CK(keptMalloc(&d, (size_t)16 * 128 * 64 * sizeof(half)));
      cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
      CK(cudaStreamIsCapturing(STREAM, &cap));
      auto launchPack = [&](cudaStream_t st) {
        packF16RingReluK<<<(16 * 128 * 64 + 255) / 256, 256, 0, st>>>(ft.W1, ft.W2, d, drop);
      };
      if (cap == cudaStreamCaptureStatusNone) {
        launchPack(STREAM);
        pdlMarkPack();
      } else {
        CaptureRelaxed scope;
        if (!f16RingSide) CK(cudaStreamCreateWithFlags(&f16RingSide, cudaStreamNonBlocking));
        launchPack(f16RingSide);
        CK(cudaStreamSynchronize(f16RingSide));
      }
    }
    f16RingRelu = d;
  }
  auto fillBase = [&](ParamsT& p, int tRow, int nTiles) {
    if (go.gatherE8) {
      p.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gathered, { (uint64_t)C, rows, 1 }, { (uint64_t)C, rows * C }, { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    } else {
      p.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gathered, { (uint64_t)C, rows, 1 }, { (uint64_t)C * 2, rows * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    }
    p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)n, (uint64_t)n }, { (uint64_t)C * 2, (uint64_t)n * C * 2 },
                      tr ? std::array<uint32_t, 3>{ 64, 1, 64 } : std::array<uint32_t, 3>{ 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(Wout, C, C), { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 },
                      { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mwg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(go.Wq, C, gin90::NQ), { (uint64_t)C, (uint64_t)gin90::NQ, 1 },
                       { (uint64_t)C * 2, (uint64_t)gin90::NQ * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    if (gtWpack) {
      p.m1 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, f16Ring, { 64, 3072, 1 }, { 128, 393216 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    } else if (relu3F16) {
      p.m1 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, f16RingRelu, { 64, 2048, 1 }, { 128, 262144 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    } else if (!e8 && !e8Relu) {
      const int n1 = ft.relu ? tr90::I : 2 * tr90::I;
      p.m1 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(ft.W1, C, n1), { (uint64_t)C, (uint64_t)n1, 1 },
                        { (uint64_t)C * 2, (uint64_t)n1 * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
      p.m2 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(ft.W2, tr90::I, C), { (uint64_t)tr90::I, (uint64_t)C, 1 },
                        { (uint64_t)tr90::I * 2, (uint64_t)C * tr90::I * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    }
    p.ob = ob; p.qb = go.qb; p.gmG = go.gamma; p.btG = go.beta;
    p.gmT = ft.gmT; p.btT = ft.btT; p.b1 = ft.b1; p.b2 = ft.b2;
    p.n = n; p.a0 = (int)(q0 / n); p.tilesRow = tRow; p.tiles = nTiles; p.pairs = (nTiles + 1) / 2; p.eps = 1e-5f; p.tr = tr;
    p.pk = pkOn;
    p.hacc = (e8 || e8Relu) ? haccAllowed() : fl90::trunkHacc16();
    p.three = gt3Always(p.tiles, sms);
    static const bool prePairOn = true;
    p.prePair = prePairOn;
    p.xProp = goutL2Prop((goutL2Mask() & 1) ? 1 : 0);
    p.pOutProp = goutL2Prop(0);
    p.pOutFrac = goutPairOutFrac();
  };
  // The SwiGLU transition's products on e4m3 (goutTrans90K's E8) wherever the card's 8-bit forms are on; AF3_GT_E8=0 for
  // the f16 products, --no-fp8 as ever. 278 -> 221 us a call at 522 tokens; whole fold -1.1 to -2.7% on Boltz-2, AlphaFold 3,
  // OpenBind-0 and RoseTTAFold3; seed-spread against main passes at 261 / 522 (/ 783) tokens, ligand bonds level
  // (dev/af3.md, 2026-12-13)
  // (not Helico: its structures stay inside the spread but its mean pLDDT falls 2.5 on every
  // seed, 87.91 -> 85.40 over twelve on 6MRR without an alignment, where AlphaFold 3 loses 0.29)
  struct W8 { uint8_t* w1 = nullptr; uint8_t* w2 = nullptr; uint8_t* w1p = nullptr; float s1 = 1.f, s2 = 1.f; };
  static LF_TLS std::map<const half*, W8> w8made;
  static LF_TLS bool w8hook = false;
  if (!w8hook) { FORGET_HOOKS.push_back([] { for (auto& kv : w8made) { CK(cudaFreeAsync(kv.second.w1, STREAM)); CK(cudaFreeAsync(kv.second.w2, STREAM)); if (kv.second.w1p) CK(cudaFreeAsync(kv.second.w1p, STREAM)); } w8made.clear(); }); w8hook = true; }
  W8 w8;
  if (e8 || e8Relu) {
    W8& m = w8made[ft.W1];
    if (!m.w1) {
      const int n1 = e8Relu ? tr90::I : 2 * tr90::I, NH = tr90::I / tr90::BH;
      const half* k1 = ptc::kMajor(ft.W1, C, n1); const half* k2 = ptc::kMajor(ft.W2, tr90::I, C);
      auto scaleOf = [&](const half* w, size_t cnt) {
        static LF_TLS int* mx = nullptr; if (!mx) CK(keptMalloc(&mx, 4));
        CK(cudaMemsetAsync(mx, 0, 4, STREAM));
        absMaxBitsK<<<(unsigned)((cnt + 255) / 256), 256, 0, STREAM>>>(w, cnt, mx);
        int bits = 0; CK(cudaMemcpyAsync(&bits, mx, 4, cudaMemcpyDeviceToHost, STREAM)); CK(cudaStreamSynchronize(STREAM));
        float v; memcpy(&v, &bits, 4);
        return v > 0.f ? exp2f(floorf(log2f(448.f / v))) : 1.f;
      };
      m.s1 = scaleOf(k1, (size_t)n1 * C); m.s2 = scaleOf(k2, (size_t)C * tr90::I);
      CK(keptMalloc(&m.w1, (size_t)n1 * C)); CK(keptMalloc(&m.w2, (size_t)(NH / 2) * C * 128));
      packE8K<<<(unsigned)(((size_t)n1 * C + 255) / 256), 256, 0, STREAM>>>(k1, m.w1, m.s1, n1, C, C, 0, C);
      // (goutTrans3K AB: row 64 b + 32 u + t <- W1 row u * I + 32 b + t, gate u = 0, up u = 1)
      if (!e8Relu) {
        CK(keptMalloc(&m.w1p, (size_t)n1 * C));
        for (int b = 0; b < tr90::I / 32; ++b)
          for (int u = 0; u < 2; ++u)
            packE8K<<<(unsigned)((32 * C + 255) / 256), 256, 0, STREAM>>>(k1 + ((size_t)u * tr90::I + 32 * b) * C, m.w1p + ((size_t)64 * b + 32 * u) * C, m.s1, 32, C, C, 0, C);
      }
      for (int j = 0; j < NH / 2; ++j)      // (step j: [C outputs][the step's 128 hidden])
        packE8K<<<(unsigned)(((size_t)C * 128 + 255) / 256), 256, 0, STREAM>>>(k2, m.w2 + (size_t)j * C * 128, m.s2, C, 128, tr90::I, 128 * j, 128);
      pdlMarkPack();
    }
    w8 = m;
  }
  auto fillE8 = [&](ParamsT& p) {
    if (!e8 && !e8Relu) return;
    const int n1 = e8Relu ? tr90::I : 2 * tr90::I, NH = tr90::I / tr90::BH;
    p.m1e = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w8.w1, { (uint64_t)C, (uint64_t)n1, 1 }, { (uint64_t)C, (uint64_t)n1 * C }, { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    if (!e8Relu)
      p.m1p = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w8.w1p, { (uint64_t)C, (uint64_t)n1, 1 }, { (uint64_t)C, (uint64_t)n1 * C }, { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.m2e = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w8.w2, { 128, (uint64_t)(NH / 2) * C, 1 }, { 128, (uint64_t)(NH / 2) * C * 128 }, { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.inv1 = 1.f / (16.f * w8.s1); p.inv2 = 1.f / ((e8Relu ? 8.f : 4.f) * w8.s2);
  };
  if (ft.useEdge) {
    ParamsTE p{};
    const int ec = (rem > 32 && rem <= 48) ? 3 : 1;
    const int er = (rem <= 16 || ec == 3) ? 4 : 2, ew = 64 / er;
    const int bodyTiles = rowCount * bodyTilesRow, edgeTiles = ec * ((rowCount + er - 1) / er);
    fillBase(p, bodyTilesRow, bodyTiles + edgeTiles);
    fillE8(p);
    p.bodyTiles = bodyTiles;
    p.er = er;
    p.ec = ec;
    if (go.gatherE8) {
      p.mxEdge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gathered,
                            { (uint64_t)C, (uint64_t)n, (uint64_t)rowCount },
                            { (uint64_t)C, (uint64_t)n * C }, { 128, (uint32_t)ew, (uint32_t)er }, CU_TENSOR_MAP_SWIZZLE_128B);
    } else {
      p.mxEdge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gathered,
                            { (uint64_t)C, (uint64_t)n, (uint64_t)rowCount },
                            { (uint64_t)C * 2, (uint64_t)n * C * 2 }, { 64, (uint32_t)ew, (uint32_t)er }, CU_TENSOR_MAP_SWIZZLE_128B);
    }
    p.mpEdge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair,
                          tr ? std::array<uint64_t, 3>{ (uint64_t)C, (uint64_t)(p.a0 + rowCount), (uint64_t)n }
                             : std::array<uint64_t, 3>{ (uint64_t)C, (uint64_t)n, (uint64_t)(p.a0 + rowCount) },
                          { (uint64_t)C * 2, (uint64_t)n * C * 2 },
                          tr ? std::array<uint32_t, 3>{ 64, 1, (uint32_t)ew } : std::array<uint32_t, 3>{ 64, (uint32_t)ew, (uint32_t)er }, CU_TENSOR_MAP_SWIZZLE_128B);
#if defined(LF_AF3_MAIN_TU) || defined(LF_PAIR90_TU_SPLIT)
    static const int gt3E8Env = 1;
    const bool useW1h = enableW1h(p);
    // (asked at the launch, after every weight this call packs: asked here it missed the marks packGoE8 makes below - CODEX)
    const auto usePdl = [&] { return n <= outPdlMaxN() && ((trunkPdlMask() & 32) != 0) && pdlUse(); };
#if LF_ROWCOL8
    const bool rc8EdgeOk = ROWCOL8.rowSaved && tr && q0 == 0 && rows == (size_t)n * n && ROWCOL8.n == n;
#else
    constexpr bool rc8EdgeOk = false;
#endif
    if (e8 && gtOpt && (!biased || lfmath::allowApprox()) && (gt3Use(p.tiles, sms) || rc8EdgeOk)) {
      bool goE8 = false;
      if (gt3Ab() && gt3E8Env != 0) {
        const half* woutKm = ptc::kMajor(Wout, C, C);
        const half* wgF = foldZeroSumRows(go.Wq, gin90::NQ, 384, 128, go.gamma, go.beta);
        auto wo8 = packGoE8(woutKm);
        auto wg8 = packGoE8(wgF);
        if (wo8.first && wg8.first) {
          p.mw  = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, wo8.first, { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C, (uint64_t)C * C }, { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
          p.mwg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, wg8.first, { (uint64_t)C, 128, 1 }, { (uint64_t)C, (uint64_t)128 * C }, { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
          p.e8hg = 0.5f / (16.f * wg8.second);
          p.e8io = 1.f / (2.f * wo8.second);
          goE8 = true;
        }
      }
      p.pairs = (p.tiles + LayT3::NCWG - 1) / LayT3::NCWG;
      p.narrow = gt3Narrow(p.tiles, sms);
      if (go.gatherE8 && !goE8) { fprintf(stderr, "runGateTrans<edge>: unconsumed gatherE8\n"); lfExit(1); }
#if LF_ROWCOL8
#if LF_RF3_ROWCOL8
      if (ROWCOL8.rowSaved && goE8 && useW1h && (!biased || ROWCOL8.biased) && go.gatherE8 && tr && q0 == 0 && rows == (size_t)n * n && ROWCOL8.n == n) {
#else
      if (ROWCOL8.rowSaved && goE8 && useW1h && !biased && go.gatherE8 && tr && q0 == 0 && rows == (size_t)n * n && ROWCOL8.n == n) {
#endif
        const half* woutRowKm = ptc::kMajor(ROWCOL8.WoutRow, C, C);
        const half* wgRowF = foldZeroSumRows(ROWCOL8.WqRow, gin90::NQ, 384, 128, ROWCOL8.gmRow, ROWCOL8.btRow);
        auto woRow8 = packGoE8(woutRowKm);
        auto wgRow8 = packGoE8(wgRowF);
        if (!woRow8.first || !wgRow8.first) { fprintf(stderr, "runGateTrans<edge>: rowcol8 packGoE8 failed\n"); lfExit(1); }
        const bool doTin = FUSE_TIN8.want && !FUSE_TIN8.done && FUSE_TIN8.L == n && FUSE_TIN8.win8 && FUSE_TIN8.a8 && FUSE_TIN8.b8;
        if (doTin && FUSE_TIN8.beforeLaunch) FUSE_TIN8.beforeLaunch();
        ParamsTTin8BothE pt{};
        static_cast<ParamsT&>(pt) = static_cast<const ParamsT&>(p);
        pt.bodyTiles = p.bodyTiles; pt.er = p.er; pt.ec = p.ec;
        if (doTin) pt.pOutProp = goutL2Prop(1);
        pt.tr = false;
        pt.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                           { (uint64_t)C * 2, (uint64_t)n * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
        pt.mpEdge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                               { (uint64_t)C * 2, (uint64_t)n * C * 2 }, { 64, (uint32_t)ew, (uint32_t)er }, CU_TENSOR_MAP_SWIZZLE_128B);
        pt.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gathered, { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                           { (uint64_t)C, (uint64_t)n * C }, { 128, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
        pt.mxEdge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gathered, { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                               { (uint64_t)C, (uint64_t)n * C }, { 128, 1, (uint32_t)ew }, CU_TENSOR_MAP_SWIZZLE_128B);
        pt.mxRow = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, ROWCOL8.rowGathered, { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                              { (uint64_t)C, (uint64_t)n * C }, { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
        pt.mxRowEdge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, ROWCOL8.rowGathered, { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                                  { (uint64_t)C, (uint64_t)n * C }, { 128, (uint32_t)ew, (uint32_t)er }, CU_TENSOR_MAP_SWIZZLE_128B);
        pt.mwRow = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, woRow8.first, { (uint64_t)C, (uint64_t)C, 1 },
                              { (uint64_t)C, (uint64_t)C * C }, { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
        pt.mwgRow = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, wgRow8.first, { (uint64_t)C, 128, 1 },
                               { (uint64_t)C, (uint64_t)128 * C }, { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
        pt.e8hgRow = 0.5f / (16.f * wgRow8.second);
        pt.e8ioRow = 1.f / (2.f * woRow8.second);
        if (doTin) {
          const int Lp = FUSE_TIN8.Lp;
          const uint64_t plane = (uint64_t)Lp * Lp;
          pt.mwtin = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_TIN8.win8, { (uint64_t)C, 512, 1 },
                                { (uint64_t)C, (uint64_t)512 * C }, { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
          pt.ma = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_TIN8.a8, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C },
                             { (uint64_t)Lp, plane }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_64B);
          pt.mb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_TIN8.b8, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C },
                             { (uint64_t)Lp, plane }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_64B);
          pt.maEdge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_TIN8.a8, { (uint64_t)Lp, (uint64_t)n, (uint64_t)C },
                                 { (uint64_t)Lp, plane }, { (uint32_t)ew, (uint32_t)er, 64 }, CU_TENSOR_MAP_SWIZZLE_NONE);
          pt.mbEdge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_TIN8.b8, { (uint64_t)Lp, (uint64_t)n, (uint64_t)C },
                                 { (uint64_t)Lp, plane }, { (uint32_t)ew, (uint32_t)er, 64 }, CU_TENSOR_MAP_SWIZZLE_NONE);
          pt.mask = FUSE_TIN8.mask;
          pt.lnhW = FUSE_TIN8.lnhW; pt.lnhOut = FUSE_TIN8.lnhOut; pt.lnhOut16 = FUSE_TIN8.lnhOut16; pt.lnhStride = FUSE_TIN8.lnhStride;
          pt.Lp = Lp;
        }
#if LF_RF3_ROWCOL8
        if (ROWCOL8.biased) tu_launchGoutTransBothBias(true, doTin, nullptr, &pt, ROWCOL8.qbRow, ROWCOL8.obRow, sms, STREAM, usePdl());
        else
#endif
        tu_launchGoutTransBoth(true, doTin, nullptr, &pt, sms, STREAM, usePdl());
        ROWCOL8.done = true;
        if (doTin) { FUSE_TIN8.done = true; FUSE_TIN8.lnhDone = pt.lnhW != nullptr; }
      } else
#endif
#if LF_GT3_TIN8
      if (goE8 && useW1h && !biased && gtTinEdgeOn(n) && FUSE_TIN8.want && !FUSE_TIN8.done && tr && q0 == 0 && rows == (size_t)n * n &&
          FUSE_TIN8.L == n && FUSE_TIN8.win8 && FUSE_TIN8.a8 && FUSE_TIN8.b8) {
        if (FUSE_TIN8.beforeLaunch) FUSE_TIN8.beforeLaunch();
        ParamsTTin8E pt{};
        static_cast<ParamsT&>(pt) = static_cast<const ParamsT&>(p);
        pt.bodyTiles = p.bodyTiles; pt.er = p.er; pt.ec = p.ec;
        pt.pOutProp = goutL2Prop(1);
        pt.tr = false;
        pt.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                           { (uint64_t)C * 2, (uint64_t)n * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
        pt.mpEdge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                               { (uint64_t)C * 2, (uint64_t)n * C * 2 }, { 64, (uint32_t)ew, (uint32_t)er }, CU_TENSOR_MAP_SWIZZLE_128B);
        if (go.gatherE8) {
          pt.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gathered, { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                             { (uint64_t)C, (uint64_t)n * C }, { 128, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
          pt.mxEdge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gathered, { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                                 { (uint64_t)C, (uint64_t)n * C }, { 128, 1, (uint32_t)ew }, CU_TENSOR_MAP_SWIZZLE_128B);
        } else {
          pt.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gathered, { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                             { (uint64_t)C * 2, (uint64_t)n * C * 2 }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
          pt.mxEdge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gathered, { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                                 { (uint64_t)C * 2, (uint64_t)n * C * 2 }, { 64, 1, (uint32_t)ew }, CU_TENSOR_MAP_SWIZZLE_128B);
        }
        const int Lp = FUSE_TIN8.Lp;
        const uint64_t plane = (uint64_t)Lp * Lp;
        pt.mwtin = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_TIN8.win8, { (uint64_t)C, 512, 1 },
                              { (uint64_t)C, (uint64_t)512 * C }, { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
        pt.ma = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_TIN8.a8, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C },
                           { (uint64_t)Lp, plane }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_64B);
        pt.mb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_TIN8.b8, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C },
                           { (uint64_t)Lp, plane }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_64B);
        pt.maEdge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_TIN8.a8, { (uint64_t)Lp, (uint64_t)n, (uint64_t)C },
                               { (uint64_t)Lp, plane }, { (uint32_t)ew, (uint32_t)er, 64 }, CU_TENSOR_MAP_SWIZZLE_NONE);
        pt.mbEdge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_TIN8.b8, { (uint64_t)Lp, (uint64_t)n, (uint64_t)C },
                               { (uint64_t)Lp, plane }, { (uint32_t)ew, (uint32_t)er, 64 }, CU_TENSOR_MAP_SWIZZLE_NONE);
        pt.mask = FUSE_TIN8.mask;
        pt.lnhW = FUSE_TIN8.lnhW; pt.lnhOut = FUSE_TIN8.lnhOut; pt.lnhOut16 = FUSE_TIN8.lnhOut16; pt.lnhStride = FUSE_TIN8.lnhStride;
        pt.Lp = Lp;
        tu_launchGoutTransTin(true, go.gatherE8, nullptr, &pt, sms, STREAM, usePdl());
        FUSE_TIN8.done = true;
        FUSE_TIN8.lnhDone = pt.lnhW != nullptr;
      } else
#endif
      launchTrans(true, true, gt3Ab(), useW1h, goE8, 0, nullptr, &p, sms, STREAM, usePdl(), go.gatherE8);
#if LF_GOUT3_RELU_E8 && !defined(LF_AF3_MAIN_TU)
    } else if (e8Relu) {
      if (go.gatherE8) { fprintf(stderr, "runGateTrans<edge>: gatherE8 missed goutTrans3K\n"); lfExit(1); }
      p.pairs = (p.tiles + LayT3::NCWG - 1) / LayT3::NCWG;
      tu_launchGoutTrans(true, true, false, false, false, 2, nullptr, &p, sms, STREAM, usePdl(), false);
#endif
#if LF_GOUT3_RELU_F16 && !defined(LF_AF3_MAIN_TU)
    } else if (relu3F16) {
      if (go.gatherE8) { fprintf(stderr, "runGateTrans<edge>: gatherE8 missed goutTrans3K\n"); lfExit(1); }
      p.pairs = (p.tiles + LayT3::NCWG - 1) / LayT3::NCWG;
      p.narrow = gt3Narrow(p.tiles, sms);
#if LF_GT3_RELU_HACC
      p.hacc = relu3Hacc;
#endif
      tu_launchGoutTrans(true, true, false, false, false, 3, nullptr, &p, sms, STREAM, usePdl(), false);
#endif
    } else {
#if LF_ROWCOL16
      if (ROWCOL16.rowSaved && !e8 && !biased && gtFold && p.hacc && !go.gatherE8 && tr && q0 == 0 && rows == (size_t)n * n && ROWCOL16.n == n) {
        const half* woutColKm = ptc::kMajor(Wout, C, C);
        const half* wgColF    = foldZeroSumRows(go.Wq, gin90::NQ, 384, 128, go.gamma, go.beta);
        const half* woutRowKm = ptc::kMajor(ROWCOL16.WoutRow, C, C);
        const half* wgRowF    = foldZeroSumRows(ROWCOL16.WqRow, gin90::NQ, 384, 128, ROWCOL16.gmRow, ROWCOL16.btRow);
        ParamsTF16BothE pt{};
        static_cast<ParamsTE&>(pt) = p;
        pt.pairs = (pt.tiles + LayT3::NCWG - 1) / LayT3::NCWG;
        pt.narrow = gt3Narrow(pt.tiles, sms);
        pt.tr = false;
        pt.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                           { (uint64_t)C * 2, (uint64_t)n * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
        pt.mpEdge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                               { (uint64_t)C * 2, (uint64_t)n * C * 2 }, { 64, (uint32_t)ew, (uint32_t)er }, CU_TENSOR_MAP_SWIZZLE_128B);
        pt.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gathered, { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                           { (uint64_t)C * 2, (uint64_t)n * C * 2 }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
        pt.mxEdge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gathered, { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                               { (uint64_t)C * 2, (uint64_t)n * C * 2 }, { 64, 1, (uint32_t)ew }, CU_TENSOR_MAP_SWIZZLE_128B);
        pt.mxRow = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ROWCOL16.rowGathered, { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                              { (uint64_t)C * 2, (uint64_t)n * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
        pt.mxRowEdge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ROWCOL16.rowGathered, { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                                  { (uint64_t)C * 2, (uint64_t)n * C * 2 }, { 64, (uint32_t)ew, (uint32_t)er }, CU_TENSOR_MAP_SWIZZLE_128B);
        pt.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, woutColKm, { (uint64_t)C, (uint64_t)C, 1 },
                           { (uint64_t)C * 2, (uint64_t)C * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
        pt.mwg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wgColF, { (uint64_t)C, 128, 1 },
                            { (uint64_t)C * 2, (uint64_t)128 * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
        pt.mwRow = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, woutRowKm, { (uint64_t)C, (uint64_t)C, 1 },
                              { (uint64_t)C * 2, (uint64_t)C * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
        pt.mwgRow = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wgRowF, { (uint64_t)C, 128, 1 },
                               { (uint64_t)C * 2, (uint64_t)128 * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
        tu_launchGoutTransF16Both(true, nullptr, &pt, sms, STREAM, usePdl());
        ROWCOL16.done = true;
      } else
#endif
      {
      const bool useGt3F16X8 = LF_O16_COL_BYTES && (LF_O16_BYTES == 1) && go.gatherE8 && !e8 && !biased && gtFold && p.hacc &&
                               (p.three || (sms > 114 ? p.tiles >= 3000 : p.tiles >= 4500));
      if (go.gatherE8 && !useGt3F16X8) { fprintf(stderr, "runGateTrans<edge>: gatherE8 missed goutTrans3K/3F16K\n"); lfExit(1); }
      const int kind = e8 ? (gtOpt ? 1 : 0) : (ft.relu ? 2 : (gtFold ? 3 : (gtWpack ? 4 : (gtOpt ? 5 : 6))));
      launchTrans(true, false, false, useW1h, false, kind, nullptr, &p, sms, STREAM, usePdl(), useGt3F16X8);
      }
    }
#else
    auto launchE = [&](auto kern, bool& attr) {
      if (!attr) { smemAttrNamed(kern, (size_t)LayT::SMEM, "gout90::goutTrans90K<edge>"); attr = true; }
      trunkPdlLaunch<5>(kern, dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT::NTHR), (size_t)LayT::SMEM, p);
    };
    static LF_TLS bool attrSE = false, attrRE = false, attrE8E = false, attrE8EO = false, attrSEO = false, attrSEW = false, attrSEWF = false;
    if (e8 && gtOpt && gt3Use(p.tiles, sms)) {
      static LF_TLS bool attr3E = false;
      if (!attr3E) { smemAttrNamed(goutTrans3K<ParamsTE>, (size_t)LayT3::SMEM, "gout90::goutTrans3K<edge>"); smemAttrNamed(goutTrans3K<ParamsTE, true>, (size_t)LayT3::SMEM, "gout90::goutTrans3K<edge>AB"); attr3E = true; }
      p.pairs = (p.tiles + LayT3::NCWG - 1) / LayT3::NCWG;
      trunkPdlLaunch<5>(gt3Ab() ? goutTrans3K<ParamsTE, true> : goutTrans3K<ParamsTE>, dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, p);
    } else if (e8) {
      if (go.gatherE8) { fprintf(stderr, "runGateTrans<edge>: gatherE8 missed goutTrans3K\n"); lfExit(1); }
      if (gtOpt) launchE(goutTrans90K<false, ParamsTE, true, true, false>, attrE8EO);
      else       launchE(goutTrans90K<false, ParamsTE, true, false, false>, attrE8E);
#if LF_GOUT3_RELU_E8
    } else if (e8Relu) {
      if (go.gatherE8) { fprintf(stderr, "runGateTrans<edge>: gatherE8 missed goutTrans3K\n"); lfExit(1); }
      static LF_TLS bool attr3RE = false;
      if (!attr3RE) { smemAttrNamed(goutTrans3ReluE8K<ParamsTE>, (size_t)LayT3::SMEM, "gout90::goutTrans3ReluE8K<edge>"); attr3RE = true; }
      p.pairs = (p.tiles + LayT3::NCWG - 1) / LayT3::NCWG;
      trunkPdlLaunch<5>(goutTrans3ReluE8K<ParamsTE>, dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, p);
#endif
#if LF_GOUT3_RELU_F16 && !defined(LF_AF3_MAIN_TU)
    } else if (relu3F16) {
      if (go.gatherE8) { fprintf(stderr, "runGateTrans<edge>: gatherE8 missed goutTrans3K\n"); lfExit(1); }
      p.pairs = (p.tiles + LayT3::NCWG - 1) / LayT3::NCWG;
      p.narrow = gt3Narrow(p.tiles, sms);
#if LF_GT3_RELU_HACC
      if (relu3Hacc) {
        static LF_TLS bool attr3RFEH = false;
        if (!attr3RFEH) { smemAttrNamed(goutTrans3ReluF16HaccK<ParamsTE>, (size_t)LayT3::SMEM, "gout90::goutTrans3ReluF16HaccK<edge>"); attr3RFEH = true; }
        trunkPdlLaunch<5>(goutTrans3ReluF16HaccK<ParamsTE>, dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, p);
      } else
#endif
      {
        static LF_TLS bool attr3RFE = false;
        if (!attr3RFE) { smemAttrNamed(goutTrans3ReluF16K<ParamsTE>, (size_t)LayT3::SMEM, "gout90::goutTrans3ReluF16K<edge>"); attr3RFE = true; }
        trunkPdlLaunch<5>(goutTrans3ReluF16K<ParamsTE>, dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, p);
      }
#endif
    } else if (ft.relu) {
      if (go.gatherE8) { fprintf(stderr, "runGateTrans<edge>: gatherE8 missed goutTrans3K\n"); lfExit(1); }
      launchE(goutTrans90K<true, ParamsTE>, attrRE);
    } else if (gtFold) {
      static const int gt3F16Env = -1;
      const bool useGt3F16 = p.hacc && ((gt3F16Env > 0) || (gt3F16Env < 0 && ((LF_O16_COL_BYTES && (LF_O16_BYTES == 1) && (!LF_Q8O8_16_FULL || bytes16::FULL) && p.three) || (sms > 114 ? p.tiles >= 3000 : p.tiles >= 4500))));
      if (useGt3F16) {
        trim16::dispatch([&](auto trimTag) {
          constexpr bool RF3 = decltype(trimTag)::value;
          p.pairs = (p.tiles + LayT3::NCWG - 1) / LayT3::NCWG;
#if LF_O16_COL_BYTES && (LF_O16_BYTES == 1)
          if (go.gatherE8) {
            static LF_TLS bool attr3FEX8 = false;
            if (!attr3FEX8) { smemAttrNamed((goutTrans3F16K<ParamsTE, true, true, false, RF3, true>), (size_t)LayT3::SMEM, "gout90::goutTrans3F16K<edge,H,PP,X8>"); attr3FEX8 = true; }
            trunkPdlLaunch<5>(goutTrans3F16K<ParamsTE, true, true, false, RF3, true>, dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, p);
            return;
          }
#else
          if (go.gatherE8) { fprintf(stderr, "runGateTrans<edge>: gatherE8 missed goutTrans3F16K\n"); lfExit(1); }
#endif
          static LF_TLS bool attr3FE = false;
          if (!attr3FE) { smemAttrNamed((goutTrans3F16K<ParamsTE, true, true, false, RF3, false>), (size_t)LayT3::SMEM, "gout90::goutTrans3F16K<edge,H,PP>"); attr3FE = true; }
          trunkPdlLaunch<5>(goutTrans3F16K<ParamsTE, true, true, false, RF3, false>, dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, p);
        });
      } else {
        if (go.gatherE8) { fprintf(stderr, "runGateTrans<edge>: gatherE8 missed goutTrans3F16K\n"); lfExit(1); }
        launchE(goutTrans90K<false, ParamsTE, false, true, true, true>, attrSEWF);
      }
    } else {
      if (go.gatherE8) { fprintf(stderr, "runGateTrans<edge>: gatherE8 missed goutTrans3K/3F16K\n"); lfExit(1); }
      if (gtWpack) launchE(goutTrans90K<false, ParamsTE, false, true, true>, attrSEW);
      else if (gtOpt) launchE(goutTrans90K<false, ParamsTE, false, true, false>, attrSEO);
      else launchE(goutTrans90K<false, ParamsTE>, attrSE);
    }
#endif
    FUSE_TRANS.doneRows += rows;
    return true;
  }
  ParamsT p{};
  fillBase(p, tilesRow, rowCount * tilesRow);
  fillE8(p);
#if defined(LF_AF3_MAIN_TU) || defined(LF_PAIR90_TU_SPLIT)
  {
    static const int gt3E8Env = 1;
    const bool useW1h = enableW1h(p);
    // (asked at the launch, after every weight this call packs: asked here it missed the marks packGoE8 makes below - CODEX)
    const auto usePdl = [&] { return n <= outPdlMaxN() && ((trunkPdlMask() & 32) != 0) && pdlUse(); };
#if LF_ROWCOL8
    const bool rc8EdgeOk = ROWCOL8.rowSaved && tr && q0 == 0 && rows == (size_t)n * n && ROWCOL8.n == n;
#else
    constexpr bool rc8EdgeOk = false;
#endif
    if (e8 && gtOpt && (!biased || lfmath::allowApprox()) && (gt3Use(p.tiles, sms) || rc8EdgeOk)) {
      bool goE8 = false;
      if (gt3Ab() && gt3E8Env != 0) {
        const half* woutKm = ptc::kMajor(Wout, C, C);
        const half* wgF = foldZeroSumRows(go.Wq, gin90::NQ, 384, 128, go.gamma, go.beta);
        auto wo8 = packGoE8(woutKm);
        auto wg8 = packGoE8(wgF);
        if (wo8.first && wg8.first) {
          p.mw  = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, wo8.first, { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C, (uint64_t)C * C }, { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
          p.mwg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, wg8.first, { (uint64_t)C, 128, 1 }, { (uint64_t)C, (uint64_t)128 * C }, { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
          p.e8hg = 0.5f / (16.f * wg8.second);
          p.e8io = 1.f / (2.f * wo8.second);
          goE8 = true;
        }
      }
      p.pairs = (p.tiles + LayT3::NCWG - 1) / LayT3::NCWG;
      p.narrow = gt3Narrow(p.tiles, sms);
      if (go.gatherE8 && !goE8) { fprintf(stderr, "runGateTrans: unconsumed gatherE8\n"); lfExit(1); }
#if LF_ROWCOL8
#if LF_RF3_ROWCOL8
      if (ROWCOL8.rowSaved && goE8 && useW1h && (!biased || ROWCOL8.biased) && go.gatherE8 && tr && q0 == 0 && rows == (size_t)n * n && ROWCOL8.n == n) {
#else
      if (ROWCOL8.rowSaved && goE8 && useW1h && !biased && go.gatherE8 && tr && q0 == 0 && rows == (size_t)n * n && ROWCOL8.n == n) {
#endif
        const half* woutRowKm = ptc::kMajor(ROWCOL8.WoutRow, C, C);
        const half* wgRowF = foldZeroSumRows(ROWCOL8.WqRow, gin90::NQ, 384, 128, ROWCOL8.gmRow, ROWCOL8.btRow);
        auto woRow8 = packGoE8(woutRowKm);
        auto wgRow8 = packGoE8(wgRowF);
        if (!woRow8.first || !wgRow8.first) { fprintf(stderr, "runGateTrans: rowcol8 packGoE8 failed\n"); lfExit(1); }
        const bool doTin = FUSE_TIN8.want && !FUSE_TIN8.done && FUSE_TIN8.L == n && FUSE_TIN8.win8 && FUSE_TIN8.a8 && FUSE_TIN8.b8;
        if (doTin && FUSE_TIN8.beforeLaunch) FUSE_TIN8.beforeLaunch();
        ParamsTTin8Both pt{};
        static_cast<ParamsT&>(pt) = static_cast<const ParamsT&>(p);
        if (doTin) pt.pOutProp = goutL2Prop(1);
        pt.tr = false;
        pt.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                           { (uint64_t)C * 2, (uint64_t)n * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
        pt.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gathered, { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                           { (uint64_t)C, (uint64_t)n * C }, { 128, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
        pt.mxRow = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, ROWCOL8.rowGathered, { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                              { (uint64_t)C, (uint64_t)n * C }, { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
        pt.mwRow = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, woRow8.first, { (uint64_t)C, (uint64_t)C, 1 },
                              { (uint64_t)C, (uint64_t)C * C }, { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
        pt.mwgRow = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, wgRow8.first, { (uint64_t)C, 128, 1 },
                               { (uint64_t)C, (uint64_t)128 * C }, { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
        pt.e8hgRow = 0.5f / (16.f * wgRow8.second);
        pt.e8ioRow = 1.f / (2.f * woRow8.second);
        if (doTin) {
          const int Lp = FUSE_TIN8.Lp;
          const uint64_t plane = (uint64_t)Lp * Lp;
          pt.mwtin = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_TIN8.win8, { (uint64_t)C, 512, 1 },
                                { (uint64_t)C, (uint64_t)512 * C }, { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
          pt.ma = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_TIN8.a8, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C },
                             { (uint64_t)Lp, plane }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_64B);
          pt.mb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_TIN8.b8, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C },
                             { (uint64_t)Lp, plane }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_64B);
          pt.mask = FUSE_TIN8.mask;
          pt.lnhW = FUSE_TIN8.lnhW; pt.lnhOut = FUSE_TIN8.lnhOut; pt.lnhOut16 = FUSE_TIN8.lnhOut16; pt.lnhStride = FUSE_TIN8.lnhStride;
          pt.Lp = Lp;
        }
#if LF_RF3_ROWCOL8
        if (ROWCOL8.biased) tu_launchGoutTransBothBias(false, doTin, &pt, nullptr, ROWCOL8.qbRow, ROWCOL8.obRow, sms, STREAM, usePdl());
        else
#endif
        tu_launchGoutTransBoth(false, doTin, &pt, nullptr, sms, STREAM, usePdl());
        ROWCOL8.done = true;
        if (doTin) { FUSE_TIN8.done = true; FUSE_TIN8.lnhDone = pt.lnhW != nullptr; }
      } else
#endif
#if LF_GT3_TIN8
      if (goE8 && useW1h && !biased && FUSE_TIN8.want && !FUSE_TIN8.done && tr && q0 == 0 && rows == (size_t)n * n &&
          FUSE_TIN8.L == n && FUSE_TIN8.win8 && FUSE_TIN8.a8 && FUSE_TIN8.b8) {
        if (FUSE_TIN8.beforeLaunch) FUSE_TIN8.beforeLaunch();
        ParamsTTin8 pt{};
        static_cast<ParamsT&>(pt) = static_cast<const ParamsT&>(p);
        pt.pOutProp = goutL2Prop(1);
        pt.tr = false;
        pt.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                           { (uint64_t)C * 2, (uint64_t)n * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
        if (go.gatherE8) {
          pt.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gathered, { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                             { (uint64_t)C, (uint64_t)n * C }, { 128, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
        } else {
          pt.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gathered, { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                             { (uint64_t)C * 2, (uint64_t)n * C * 2 }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
        }
        const int Lp = FUSE_TIN8.Lp;
        const uint64_t plane = (uint64_t)Lp * Lp;
        pt.mwtin = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_TIN8.win8, { (uint64_t)C, 512, 1 },
                              { (uint64_t)C, (uint64_t)512 * C }, { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
        pt.ma = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_TIN8.a8, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C },
                           { (uint64_t)Lp, plane }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_64B);
        pt.mb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_TIN8.b8, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C },
                           { (uint64_t)Lp, plane }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_64B);
        pt.mask = FUSE_TIN8.mask;
        pt.lnhW = FUSE_TIN8.lnhW; pt.lnhOut = FUSE_TIN8.lnhOut; pt.lnhOut16 = FUSE_TIN8.lnhOut16; pt.lnhStride = FUSE_TIN8.lnhStride;
        pt.Lp = Lp;
        tu_launchGoutTransTin(false, go.gatherE8, &pt, nullptr, sms, STREAM, usePdl());
        FUSE_TIN8.done = true;
        FUSE_TIN8.lnhDone = pt.lnhW != nullptr;
      } else
#endif
      launchTrans(false, true, gt3Ab(), useW1h, goE8, 0, &p, nullptr, sms, STREAM, usePdl(), go.gatherE8);
#if LF_GOUT3_RELU_E8 && !defined(LF_AF3_MAIN_TU)
    } else if (e8Relu) {
      if (go.gatherE8) { fprintf(stderr, "runGateTrans: gatherE8 missed goutTrans3K\n"); lfExit(1); }
      p.pairs = (p.tiles + LayT3::NCWG - 1) / LayT3::NCWG;
      tu_launchGoutTrans(false, true, false, false, false, 2, &p, nullptr, sms, STREAM, usePdl(), false);
#endif
#if LF_GOUT3_RELU_F16 && !defined(LF_AF3_MAIN_TU)
    } else if (relu3F16) {
      if (go.gatherE8) { fprintf(stderr, "runGateTrans: gatherE8 missed goutTrans3K\n"); lfExit(1); }
      p.pairs = (p.tiles + LayT3::NCWG - 1) / LayT3::NCWG;
      p.narrow = gt3Narrow(p.tiles, sms);
#if LF_GT3_RELU_HACC
      p.hacc = relu3Hacc;
#endif
      tu_launchGoutTrans(false, true, false, false, false, 3, &p, nullptr, sms, STREAM, usePdl(), false);
#endif
    } else {
#if LF_ROWCOL16
      if (ROWCOL16.rowSaved && !e8 && !biased && gtFold && p.hacc && !go.gatherE8 && tr && q0 == 0 && rows == (size_t)n * n && ROWCOL16.n == n) {
        const half* woutColKm = ptc::kMajor(Wout, C, C);
        const half* wgColF    = foldZeroSumRows(go.Wq, gin90::NQ, 384, 128, go.gamma, go.beta);
        const half* woutRowKm = ptc::kMajor(ROWCOL16.WoutRow, C, C);
        const half* wgRowF    = foldZeroSumRows(ROWCOL16.WqRow, gin90::NQ, 384, 128, ROWCOL16.gmRow, ROWCOL16.btRow);
        ParamsTF16Both pt{};
        static_cast<ParamsT&>(pt) = p;
        pt.pairs = (pt.tiles + LayT3::NCWG - 1) / LayT3::NCWG;
        pt.narrow = gt3Narrow(pt.tiles, sms);
        pt.tr = false;
        pt.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                           { (uint64_t)C * 2, (uint64_t)n * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
        pt.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gathered, { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                           { (uint64_t)C * 2, (uint64_t)n * C * 2 }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
        pt.mxRow = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ROWCOL16.rowGathered, { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                              { (uint64_t)C * 2, (uint64_t)n * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
        pt.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, woutColKm, { (uint64_t)C, (uint64_t)C, 1 },
                           { (uint64_t)C * 2, (uint64_t)C * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
        pt.mwg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wgColF, { (uint64_t)C, 128, 1 },
                            { (uint64_t)C * 2, (uint64_t)128 * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
        pt.mwRow = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, woutRowKm, { (uint64_t)C, (uint64_t)C, 1 },
                              { (uint64_t)C * 2, (uint64_t)C * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
        pt.mwgRow = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wgRowF, { (uint64_t)C, 128, 1 },
                               { (uint64_t)C * 2, (uint64_t)128 * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
        tu_launchGoutTransF16Both(false, &pt, nullptr, sms, STREAM, usePdl());
        ROWCOL16.done = true;
      } else
#endif
      {
      const bool useGt3F16X8 = LF_O16_COL_BYTES && (LF_O16_BYTES == 1) && go.gatherE8 && !e8 && !biased && gtFold && p.hacc &&
                               (p.three || (sms > 114 ? p.tiles >= 3000 : p.tiles >= 4500));
      if (go.gatherE8 && !useGt3F16X8) { fprintf(stderr, "runGateTrans: gatherE8 missed goutTrans3K/3F16K\n"); lfExit(1); }
      const int kind = e8 ? (gtOpt ? 1 : 0) : (ft.relu ? 2 : (gtFold ? 3 : (gtWpack ? 4 : (gtOpt ? 5 : 6))));
      launchTrans(false, false, false, useW1h, false, kind, &p, nullptr, sms, STREAM, usePdl(), useGt3F16X8);
      }
    }
  }
#else
  auto launch = [&](auto kern, bool& attr) {
    if (!attr) { smemAttrNamed(kern, (size_t)LayT::SMEM, "gout90::goutTrans90K"); attr = true; }
    trunkPdlLaunch<5>(kern, dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT::NTHR), (size_t)LayT::SMEM, p);
  };
  static LF_TLS bool attrS = false, attrR = false, attrE8 = false, attrE8O = false, attrSO = false, attrSW = false, attrSWF = false;
  if (e8 && gtOpt && gt3Use(p.tiles, sms)) {
    static LF_TLS bool attr3 = false;
    if (!attr3) { smemAttrNamed(goutTrans3K<ParamsT>, (size_t)LayT3::SMEM, "gout90::goutTrans3K"); smemAttrNamed(goutTrans3K<ParamsT, true>, (size_t)LayT3::SMEM, "gout90::goutTrans3KAB"); attr3 = true; }
    p.pairs = (p.tiles + LayT3::NCWG - 1) / LayT3::NCWG;
    trunkPdlLaunch<5>(gt3Ab() ? goutTrans3K<ParamsT, true> : goutTrans3K<ParamsT>, dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, p);
  } else if (e8) {
    if (go.gatherE8) { fprintf(stderr, "runGateTrans: gatherE8 missed goutTrans3K\n"); lfExit(1); }
    if (gtOpt) launch(goutTrans90K<false, ParamsT, true, true, false>, attrE8O);
    else       launch(goutTrans90K<false, ParamsT, true, false, false>, attrE8);
#if LF_GOUT3_RELU_E8
  } else if (e8Relu) {
    if (go.gatherE8) { fprintf(stderr, "runGateTrans: gatherE8 missed goutTrans3K\n"); lfExit(1); }
    static LF_TLS bool attr3R = false;
    if (!attr3R) { smemAttrNamed(goutTrans3ReluE8K<ParamsT>, (size_t)LayT3::SMEM, "gout90::goutTrans3ReluE8K"); attr3R = true; }
    p.pairs = (p.tiles + LayT3::NCWG - 1) / LayT3::NCWG;
    trunkPdlLaunch<5>(goutTrans3ReluE8K<ParamsT>, dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, p);
#endif
#if LF_GOUT3_RELU_F16 && !defined(LF_AF3_MAIN_TU)
  } else if (relu3F16) {
    if (go.gatherE8) { fprintf(stderr, "runGateTrans: gatherE8 missed goutTrans3K\n"); lfExit(1); }
    p.pairs = (p.tiles + LayT3::NCWG - 1) / LayT3::NCWG;
    p.narrow = gt3Narrow(p.tiles, sms);
#if LF_GT3_RELU_HACC
    if (relu3Hacc) {
      static LF_TLS bool attr3RFH = false;
      if (!attr3RFH) { smemAttrNamed(goutTrans3ReluF16HaccK<ParamsT>, (size_t)LayT3::SMEM, "gout90::goutTrans3ReluF16HaccK"); attr3RFH = true; }
      trunkPdlLaunch<5>(goutTrans3ReluF16HaccK<ParamsT>, dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, p);
    } else
#endif
    {
      static LF_TLS bool attr3RF = false;
      if (!attr3RF) { smemAttrNamed(goutTrans3ReluF16K<ParamsT>, (size_t)LayT3::SMEM, "gout90::goutTrans3ReluF16K"); attr3RF = true; }
      trunkPdlLaunch<5>(goutTrans3ReluF16K<ParamsT>, dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, p);
    }
#endif
  } else if (ft.relu) {
    if (go.gatherE8) { fprintf(stderr, "runGateTrans: gatherE8 missed goutTrans3K\n"); lfExit(1); }
    launch(goutTrans90K<true, ParamsT>, attrR);
  } else if (gtFold) {
    static const int gt3F16Env = -1;
    const bool useGt3F16 = p.hacc && ((gt3F16Env > 0) || (gt3F16Env < 0 && ((LF_O16_COL_BYTES && (LF_O16_BYTES == 1) && (!LF_Q8O8_16_FULL || bytes16::FULL) && p.three) || (sms > 114 ? p.tiles >= 3000 : p.tiles >= 4500))));
    if (useGt3F16) {
      trim16::dispatch([&](auto trimTag) {
        constexpr bool RF3 = decltype(trimTag)::value;
        p.pairs = (p.tiles + LayT3::NCWG - 1) / LayT3::NCWG;
#if LF_O16_COL_BYTES && (LF_O16_BYTES == 1)
        if (go.gatherE8) {
          static LF_TLS bool attr3FX8 = false;
          if (!attr3FX8) { smemAttrNamed((goutTrans3F16K<ParamsT, true, true, false, RF3, true>), (size_t)LayT3::SMEM, "gout90::goutTrans3F16K<H,PP,X8>"); attr3FX8 = true; }
          trunkPdlLaunch<5>(goutTrans3F16K<ParamsT, true, true, false, RF3, true>, dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, p);
          return;
        }
#else
        if (go.gatherE8) { fprintf(stderr, "runGateTrans: gatherE8 missed goutTrans3F16K\n"); lfExit(1); }
#endif
        static LF_TLS bool attr3F = false;
        if (!attr3F) { smemAttrNamed((goutTrans3F16K<ParamsT, true, true, false, RF3, false>), (size_t)LayT3::SMEM, "gout90::goutTrans3F16K<H,PP>"); attr3F = true; }
        trunkPdlLaunch<5>(goutTrans3F16K<ParamsT, true, true, false, RF3, false>, dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, p);
      });
    } else {
      if (go.gatherE8) { fprintf(stderr, "runGateTrans: gatherE8 missed goutTrans3F16K\n"); lfExit(1); }
      launch(goutTrans90K<false, ParamsT, false, true, true, true>, attrSWF);
    }
  } else {
    if (go.gatherE8) { fprintf(stderr, "runGateTrans: gatherE8 missed goutTrans3K/3F16K\n"); lfExit(1); }
    if (gtWpack) launch(goutTrans90K<false, ParamsT, false, true, true>, attrSW);
    else if (gtOpt) launch(goutTrans90K<false, ParamsT, false, true, false>, attrSO);
    else launch(goutTrans90K<false, ParamsT>, attrS);
  }
#endif
  FUSE_TRANS.doneRows += rows;
  return true;
}
#else
;
#endif
#endif

#if !defined(LF_GOUT90_TU)
inline bool ggE8F32On() {
  return (LF_GG_E8_F32 != 0) && (LF_VSMOOTH_V8T >= 2) && fl90::vsmoothV8tOn();
}
#endif
#include "goutggin90.cuh"

#if !defined(LF_GOUT90_TU)
// where it runs: a Hopper card in a build that holds the kernel, a bf16 pair, whole grid rows of at least 64 positions, enough of
// them to fill the persistent blocks. (A tile's positions past the row's end are the next row's in `gathered` and outside the pair's
// map: computed, never stored.)
// Row attention uses goutgGin90K. Optional column packing needs the folded F16 transition.
inline bool canConsumeO16(int n, bool tr, bool hasOb, bool hasQb) {
  if (!LF_O16_BYTES || !(tr ? bytes16::colActive() : bytes16::active()) || hasOb || hasQb || !lfmath::allowApprox() || !haccAllowed() ||
      !hopperKernels() || fp8TriHopper() || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD)
    return false;
  if (!tr) {
#if !defined(AF3_GG_FAST) || AF3_GG_FAST
    constexpr bool ggFoldEnv = true;
#else
    constexpr bool ggFoldEnv = false;
#endif
#if LF_Q8O8_16_FULL
    return ggFoldEnv && FUSE_GIN.want && !FUSE_GIN.biasChain && !FUSE_TRANS.want && n >= 256 &&
           (fl90::kv16PackWillConsume(n, 4, 32) || fl90::q16ShortWillConsume(n, 4, 32));
#else
    return ggFoldEnv && FUSE_GIN.want && !FUSE_GIN.biasChain && !FUSE_TRANS.want && n >= 256 && fl90::kv16PackWillConsume(n, 4, 32);
#endif
  }
#if LF_O16_COL_BYTES && (LF_O16_BYTES == 1)
  if (!GT_ALU || fp8Asked90() || !fl90::trunkHacc16() || n < 256 || n < h90Min()) return false;
  const FuseTrans& ft = FUSE_TRANS;
  if (!ft.want || ft.relu || ft.b1 || ft.b2) return false;
  const fl90::PvHaccPlan pl16 = fl90::pvHaccPlan(n, 4, 32, false, false);
  // Reuse the existing 4x4 / balanced 4x2 writer (outSc >= 16) or short-window Q8/O8 writer (L=385..400).
  const bool writerOk = (pl16.use4x4 && pl16.mode == 2 && pl16.vScaleK >= 4)
#if LF_Q8O8_16_FULL
                        || fl90::q16ShortWillConsume(n, 4, 32)
#endif
                        ;
  if (!writerOk) return false;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  const int rem = n & 63, bodyTilesRow = n / 64, tilesRow = (n + 63) / 64;
  const int fullPairs = (n * tilesRow + 1) / 2;
  const int transTiles = (int)(((size_t)n * n + tr90::BM - 1) / tr90::BM);
  const int fWaves = (fullPairs + sms - 1) / sms, tWaves = (transTiles + sms - 1) / sms;
  const int ecQ = (rem > 32 && rem <= 48) ? 3 : 1;
  const int erQ = (rem <= 16 || ecQ == 3) ? 4 : 2;
  const int fullEdgePairs = (n * bodyTilesRow + ecQ * ((n + erQ - 1) / erQ) + 1) / 2;
  const int edgeWaves = (fullEdgePairs + sms - 1) / sms;
  const bool edgeShape = rem > 0 && rem <= 48 && n >= 64;
  const bool useEdge = edgeShape && (((edgeWaves < fWaves || (edgeWaves == fWaves && n >= 256)) && edgeWaves * 100 <= tWaves * 110) ||
                                     (fWaves * 100 > tWaves * 110));
  if (!useEdge && fWaves * 100 > tWaves * 110) return false;
  const int nTiles = useEdge ? (n * bodyTilesRow + ecQ * ((n + erQ - 1) / erQ)) : (n * tilesRow);
  return gt3Always(nTiles, sms) || (sms > 114 ? nTiles >= 3000 : nTiles >= 4500);
#else
  return false;
#endif
}
inline bool canConsumeGatherE8(int n, bool tr, bool hasOb, bool hasQb) {
  static const bool on = true;
  // runGateGin also checks the following attention's biases before taking the FP32 E8 path.
  const bool e8f32 = ggE8F32On() && !hasOb && !hasQb && (tr || !FUSE_GIN.biasChain);
  if (!on || !(lfmath::allowApprox() || e8f32) || !hopperKernels() || !fp8TriHopper()) return false;
  if (((hasOb || hasQb) && !gridbias90::enabled()) || n < 64 || n < h90Min()) return false;
  if (fl90::pv8Level() < 6 || !fl90::pv8tWillConsume(n, 4, 32)) return false;
  static const int fl8_1f = 1;
  if (!fl8_1f) return false;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  if (!tr) {
    if (FUSE_TRANS.want || !FUSE_GIN.want) return false;
    static const bool ggOn = true;
    static const bool k8on = true;
    static const bool q8on = true;
    static const bool ggSm = true;
#if !defined(AF3_GG_FAST) || AF3_GG_FAST
    static const bool ggFoldEnv = true;
#else
    constexpr bool ggFoldEnv = false;
#endif
    static const int ggHaccEnv = haccAllowed() ? 1 : 0;
    static const int ggE8Env = 1;
    static const int ggQkvE8Env = 1;
    const bool ggHacc = (ggHaccEnv >= 2) || (ggHaccEnv == 1 && n >= 256);
    const bool wantQkvE8 = ggQkvE8Env > 0 && (ggQkvE8Env >= 2 || n >= 384);
    return ggOn && k8on && q8on && FUSE_GIN.qs > 0.f && ggSm && ggFoldEnv && (ggHacc || (e8f32 && n >= 384)) && (ggE8Env != 0) && wantQkvE8;
  } else {
    if (!FUSE_TRANS.want) return false;
    static const bool enabled = true;
    static const bool edgeEnabled = true;
    static const bool e8On = true;
    static const bool pkOn = true;
    static const bool gtOptEnv = true;
    static const bool w1hOn = true;
    static const int gt3E8Env = 1;
    static const int w2ResEnv = 1;
    const FuseTrans& ft = FUSE_TRANS;
    if (!enabled || !e8On || !pkOn || !gtOptEnv || !w1hOn || gt3E8Env == 0 || w2ResEnv == 0 || !gt3Ab()) return false;
    if (hasW("trunk.embedder.helicoContact") || ft.relu || ft.b1 || ft.b2) return false;
#if LF_ROWCOL8
#if LF_RF3_ROWCOL8
    if (ROWCOL8.rowSaved && ROWCOL8.n == n && ((!hasOb && !hasQb) || ROWCOL8.biased)) return true;
#else
    if (ROWCOL8.rowSaved && ROWCOL8.n == n && !hasOb && !hasQb) return true;
#endif
#endif
    const int rem = n & 63, bodyTilesRow = n / 64, tilesRow = (n + 63) / 64;
    const int fullPairs = (n * tilesRow + 1) / 2;
    const int transTiles = (int)(((size_t)n * n + tr90::BM - 1) / tr90::BM);
    const int fWaves = (fullPairs + sms - 1) / sms, tWaves = (transTiles + sms - 1) / sms;
    static const bool e32On = true;
    static const bool e48On = true;
    const int ecQ = (rem > 32 && rem <= 48) ? 3 : 1;
    const int erQ = (rem <= 16 || ecQ == 3) ? 4 : 2;
    const int fullEdgePairs = (n * bodyTilesRow + ecQ * ((n + erQ - 1) / erQ) + 1) / 2;
    const int edgeWaves = (fullEdgePairs + sms - 1) / sms;
    static const bool edgeOverUnfused = true;
    const bool edgeShape = edgeEnabled && rem > 0 && (rem <= 16 || (e32On && rem <= 32) || (e48On && rem <= 48)) && n >= 64;
#if LF_GT3_TIN8 || LF_ROWCOL8
    const bool wantTinQ = FUSE_TIN8.want && !FUSE_TIN8.done && tr && FUSE_TIN8.L == n && !hasQb && !hasOb && canFuseTin8(n);
    const bool useEdge = (!wantTinQ || gtTinEdgeOn(n)) && edgeShape && (((edgeWaves < fWaves || (edgeWaves == fWaves && n >= 256)) && edgeWaves * 100 <= tWaves * 110) ||
                                       (edgeOverUnfused && fWaves * 100 > tWaves * 110));
#else
    const bool useEdge = edgeShape && (((edgeWaves < fWaves || (edgeWaves == fWaves && n >= 256)) && edgeWaves * 100 <= tWaves * 110) ||
                                       (edgeOverUnfused && fWaves * 100 > tWaves * 110));
#endif
    if (!useEdge && fWaves * 100 > tWaves * 110) return false;
    const int nTiles = useEdge ? (n * bodyTilesRow + ecQ * ((n + erQ - 1) / erQ)) : (n * tilesRow);
    return gt3Use(nTiles, sms);
  }
}

LF_ONCE_H bool run(bool pair16, const half* gathered, const half* Wout, const float* ob, float* pair, int n, size_t q0, size_t rows, bool tr)
#if LF_BODY_H
{
  static const bool hopper = hopperKernels();
  if (!hopper || !pair16 || n < 64 || q0 % n || rows % n || rows < (size_t)h90Min() * h90Min()) {
    if (fl90::GATE_OUT.gatherE8) { fprintf(stderr, "gout90::run: unconsumed gatherE8 (early return)\n"); lfExit(1); }
    return false;
  }
  if (fl90::GATE_OUT.att) {            // (the gathered rows came ungated: the gate is made here)
    if (FUSE_TRANS.want && runGateTrans(gathered, Wout, ob, pair, n, q0, rows, tr)) {
      fl90::GATE_OUT.out = true;
      return true;
    }
    if (FUSE_GIN.want && runGateGin(gathered, Wout, ob, pair, n, q0, rows, tr)) {
      fl90::GATE_OUT.out = true;
      return true;
    }
    if (fl90::GATE_OUT.gatherE8) { fprintf(stderr, "gout90::runGate: unconsumed gatherE8\n"); lfExit(1); }
    runGate<3, 5>(gathered, Wout, ob, pair, n, q0, rows, tr);
    fl90::GATE_OUT.out = true;
    return true;
  }
  if (fl90::GATE_OUT.gatherE8) { fprintf(stderr, "gout90::run: gatherE8 without att\n"); lfExit(1); }
  Params p;
  p.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gathered, { (uint64_t)C, rows, 1 }, { (uint64_t)C * 2, rows * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)n, (uint64_t)n }, { (uint64_t)C * 2, (uint64_t)n * C * 2 },
                    tr ? std::array<uint32_t, 3>{ 64, 1, 64 } : std::array<uint32_t, 3>{ 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(Wout, C, C), { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 },
                    { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.ob = ob; p.n = n; p.a0 = (int)(q0 / n); p.tilesRow = (n + 63) / 64; p.tiles = (int)(rows / n) * p.tilesRow; p.tr = tr;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
#if defined(LF_AF3_MAIN_TU) || defined(LF_PAIR90_TU_SPLIT)
  tu_launchGout(p, sms, STREAM);
#else
  static LF_TLS bool attr = false;
  if (!attr) { smemAttrNamed(gout90K, (size_t)SMEM, "gout90::gout90K"); attr = true; }
  gout90K<<<(unsigned)std::min((p.tiles + R - 1) / R, sms), NTHR, SMEM, STREAM>>>(p);
#endif
  return true;
}
#else
;
#endif
#endif
}  // namespace gout90
