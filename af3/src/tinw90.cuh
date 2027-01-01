// tinw90.cuh - the WIDE pair's triangle-multiplication input on Hopper (sm_90a): triInGemmK's contract (triingemm.cuh) at 384 and
// 512 channels on wgmma. The LayerNorm'd padded plane X [pp][C] comes e4m3 at x16, the weights e4m3 in triInGemmK's tiles laid
// [NT][128 (n)][C (k)]. A block holds ONE weight tile for its whole life (C x 128 bytes: 64 KB at 512 channels) and streams
// 64-row tiles of the plane past it through a three-stage ring (C x 64 bytes a stage) - so a (row tile, weight tile) item costs
// one 32 KB load and C / 32 m64n128k32 products, where triInGemmK stages a 128 x 128 f16 tile of BOTH operands an item. A thread's
// accumulators hold a projection column and its gate (columns c and c + 32), so a = proj sigmoid(gate) mask is formed in
// registers, staged channel-major and stored 16 bytes a piece; the gating linear's tiles are stored f16 where they lie.
#pragma once
#include "h90_api.h"
#include "kshard.h"
#ifndef LF_MOL1_TMA_LIVE
#define LF_MOL1_TMA_LIVE 2
#endif
// The same in 16 bits, C 320, 384 and 448. A stand-in plane (liveunits.cuh) is zero before the center norm, so its product is not
// formed and the output kernel's TMA box supplies the zeros. 2: the input kernel leaves out whole 32-plane tiles of them as well.
#ifndef LF_TRI16_LIVE_H90
#define LF_TRI16_LIVE_H90 2
#endif
#ifndef LF_TRI_KTAIL   // (Mol-1's 320/448: the zero-fill half of the last 128-channel block skipped; 0 = the full block, the control)
#define LF_TRI_KTAIL 1
#endif
#ifndef LF_TINW90_FAST // (tinw90Fp8K256PP: SMEM lnSc/lnOf cache, ping-pong sOa (1 barSync/store), L2::evict_first on pair/a/b/t2, L2::evict_last on mw)
#define LF_TINW90_FAST 1
#endif
#ifndef LF_TINW90_W40K_STM
#define LF_TINW90_W40K_STM 1
#endif
#ifndef LF_WIDE90_PRUNE_DEAD
#define LF_WIDE90_PRUNE_DEAD 1
#endif
#if LF_WIDE90_PRUNE_DEAD != 0 && LF_WIDE90_PRUNE_DEAD != 1
#error "LF_WIDE90_PRUNE_DEAD must be 0 or 1"
#endif
// Skip whole aligned K32 groups whose 448-channel output-gate weights
// are exactly zero in every panel. No approximation threshold or reordering.
#ifndef LF_TINW90_ZERO448
#define LF_TINW90_ZERO448 0
#endif
#ifndef LF_W40K_384
#define LF_W40K_384 0
#endif
#ifndef LF_TINW90_F16_C512
#define LF_TINW90_F16_C512 1
#endif
#ifndef LF_TINW90_FP8_C512
#define LF_TINW90_FP8_C512 1
#endif
#ifndef LF_TINW90_FP8_C512_T2_E8
#define LF_TINW90_FP8_C512_T2_E8 0  // 0 keeps t2 in half for a matched gate comparison
#endif
#ifndef LF_TINW90_FP8_C512_CENTERED
#define LF_TINW90_FP8_C512_CENTERED 1
#endif
#ifndef LF_TOUTW16_TIN16
#define LF_TOUTW16_TIN16 1
#endif
#include "tu_common.cuh"
#include "t2bytes16.h"
#include "wide_hacc90.cuh"
#if !defined(LF_TINW90_TU)
#include "gin90.cuh"
#endif
#include <cuda_fp8.h>

namespace tinw90 {
constexpr int R = 2, ST = 2, NTHR = R * 128;      // two warpgroups a block, each its own two-stage ring: one in its products while the other stores
template <int C> struct Lay {
  static constexpr int KC = (C + 127) / 128, CP = KC * 128;
  static constexpr int STG = CP * 64, W_B = CP * 128, OUT_B = 2 * 32 * 64 * 2;          // a stage, the weight tile, a warpgroup's a and b staging
  static constexpr int W_O = R * ST * STG, OUT_O = W_O + W_B, BAR_O = OUT_O + R * OUT_B, SMEM = BAR_O + 128 + 1024;
  static constexpr int NAB = C / 32, NT = NAB + KC;
};
static_assert(Lay<320>::SMEM <= 232448 && Lay<384>::SMEM <= 232448 &&
              Lay<448>::SMEM <= 232448 && Lay<512>::SMEM <= 232448, "tinw90 shared memory");

struct Params {
  CUtensorMap mx;            // X e4m3 [ppAlloc][C]: dims {C, ppAlloc, 1}, box {128, 64, 1}, 128B swizzle
  CUtensorMap mw;            // the weight tiles e4m3 [NT x 128 (n)][C (k)]: dims {C, NT x 128, 1}, box {128, 128, 1}, 128B swizzle
  const float* mask;         // [n][n] or null
  void* a; void* b; half* t2;      // the planes: bf16, or (E8) e4m3 - a byte an element, for the FP8 contraction
  int n, np; long long pp, cs; int rowTiles; bool T;
  const unsigned* mxBits;    // the weight tiles' largest magnitude (a positive float's bits): the e4m3 scale is made from it
  const __nv_bfloat16* pair;
  const float* lnSc;
  const float* lnOf;
  int idle;                  // the last weight tiles (32 planes each, even except for the FP8 PP form) of the projection to leave out: planes no one reads (liveunits.cuh)
#if LF_TINW90_W40K_STM
  const uint8_t* w40k;       // pre-swizzled [NT][128 * C] (40 KiB at C=320, 56 KiB at C=448), gate tiles reordered for stmatrix.x4
  CUtensorMap mt2;           // t2 e4m3 [pp][C]: box {64, 64, 1}, SWIZZLE_64B (!T && T2_E8)
#endif
};

struct PlaneParams : Params {
  CUtensorMap ma, mb;
  bool t2b = false;      // (t2bytes16.h: t2's rows C bytes of e4m3)
  unsigned* pvOvf = nullptr;
};

#if !defined(LF_AF3_MAIN_TU)

// f16 [pp][C] -> e4m3 at x16 (the LayerNorm'd plane; the rows past pp zero)
__global__ void planeE8K(const half* __restrict__ x, uint8_t* __restrict__ out, size_t e8)
#if LF_OWN(0)
{
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= e8) return;
  const uint4 v = __ldg(reinterpret_cast<const uint4*>(x) + i);
  const half2* h = reinterpret_cast<const half2*>(&v);
  uint32_t w[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) { const float2 f = __half22float2(h[k]); const __nv_fp8x2_e4m3 q(make_float2(f.x * 16.f, f.y * 16.f)); w[k] = *reinterpret_cast<const uint16_t*>(&q); }
  reinterpret_cast<uint2*>(out)[i] = make_uint2(w[0] | (w[1] << 16), w[2] | (w[3] << 16));
}
#else
;
#endif
// the largest power of two that keeps the weights inside e4m3 (448), from their largest magnitude
__device__ __forceinline__ float scaleOf(const unsigned* mxBits) {
  const unsigned b = __ldg(mxBits);
  if (b >= 0x7F800000u) return __uint_as_float(0x7FC00000u);
  return b != 0u ? exp2f(floorf(log2f(448.f / __uint_as_float(b)))) : 1.f;
}
__global__ void absMaxK(const half* __restrict__ w, unsigned* __restrict__ mxBits, size_t e)
#if LF_OWN(0)
{
  unsigned m = 0u;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < e; i += (size_t)gridDim.x * blockDim.x) {
    const unsigned a = __float_as_uint(__half2float(w[i])) & 0x7FFFFFFFu;
    if (a > m) m = a;
  }
  for (int o = 16; o; o >>= 1) {
    const unsigned v = __shfl_xor_sync(~0u, m, o);
    if (v > m) m = v;
  }
  if ((threadIdx.x & 31) == 0 && m != 0u) atomicMax(mxBits, m > 0x7F800000u ? 0x7FC00000u : m);
}
#else
;
#endif
// triInGemmK's f16 tiles [NT][C (k)][128 (n)] -> e4m3 [NT][128 (n)][C (k)] at that scale
__global__ void packK(const half* __restrict__ w, uint8_t* __restrict__ out, int C, int NT, const unsigned* __restrict__ mxBits, bool vectorGate = false)
#if LF_OWN(5)
{
  const float scale = scaleOf(mxBits);
  const size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= (size_t)NT * 128 * C) return;
  const int k = (int)(e % C); const size_t r = e / C; const int nn = (int)(r % 128), t = (int)(r / 128);
  // In each 32-column gate group transpose the 4x4 array of half2
  // columns. Each lane then owns eight consecutive outputs.
  const int col = vectorGate && t >= C / 32
      ? (nn & ~31) + ((nn >> 1) & 3) * 8 + ((nn >> 3) & 3) * 2 + (nn & 1) : nn;
  const __nv_fp8_e4m3 v(__half2float(w[((size_t)t * C + k) * 128 + col]) * scale);
  out[e] = *reinterpret_cast<const uint8_t*>(&v);
}
#else
;
#endif

#if LF_TINW90_W40K_STM
// Pre-swizzle [NT][C (k)][128 (n)] directly into contiguous [NT][128 * C] blocks (40 KiB at C=320, 56 KiB at C=448):
// K_FULL x 16 KiB SWIZZLE_128B + 8 KiB SWIZZLE_64B tail; gate tiles (t >= C/32) reordered for stmatrix.m8n8.x4 byte stores.
__global__ void packW40KStmK(const half* __restrict__ w, uint8_t* __restrict__ out, int C, int NT, const unsigned* __restrict__ mxBits
#if LF_TINW90_ZERO448
                                  , unsigned* __restrict__ gateRows
#endif
                                  )
#if LF_OWN(0)
{
  const float scale = scaleOf(mxBits);
#if LF_TINW90_ZERO448
  unsigned active = 0;
#endif
  const size_t tot = (size_t)NT * 128 * C;
  const int kFull = C >> 7, nab = C >> 5;
  const size_t tileBytes = (size_t)128 * C;
  for (size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x; e < tot; e += (size_t)gridDim.x * blockDim.x) {
    const int k = (int)(e % C);
    const size_t r = e / C;
    const int nn = (int)(r % 128), t = (int)(r / 128);
    const int col = (t >= nab)
        ? ((nn & ~15) + 2 * (nn & 6) + ((nn & 8) >> 2) + (nn & 1))
        : nn;
#if LF_TINW90_ZERO448
    const half raw = w[((size_t)t * C + k) * 128 + col];
    // Inspect the original half, before FP8 rounding. Take the union over
    // all four output panels, including the padded tail.
    if (C == 448 && t >= nab && (__half_as_ushort(raw) & 0x7fffu)) active |= 1u << (k >> 5);
    const __nv_fp8_e4m3 v(__half2float(raw) * scale);
#else
    const __nv_fp8_e4m3 v(__half2float(w[((size_t)t * C + k) * 128 + col]) * scale);
#endif
    const int kc = k >> 7;
    uint32_t off;
    if (kc < kFull) {
      const uint32_t kl = (uint32_t)(k & 127);
      off = (uint32_t)(kc * 16384) + (uint32_t)nn * 128u + ((kl & ~15u) ^ (((uint32_t)nn & 7u) << 4)) + (kl & 15u);
    } else {
      const uint32_t kl = (uint32_t)(k & 63);
      off = (uint32_t)(kFull * 16384) + (uint32_t)nn * 64u + ((kl & ~15u) ^ ((((uint32_t)nn >> 1) & 3u) << 4)) + (kl & 15u);
    }
    out[(size_t)t * tileBytes + off] = *reinterpret_cast<const uint8_t*>(&v);
  }
#if LF_TINW90_ZERO448
  if (C == 448) {
#pragma unroll
    for (int d = 16; d; d >>= 1) active |= __shfl_xor_sync(~0u, active, d);
    if ((threadIdx.x & 31) == 0 && active) atomicOr(gateRows, active);
  }
#endif
}
#else
;
#endif
#endif

#if LF_GIN90
template <bool FIRST, int... Ks> __device__ __forceinline__ void slab(float (&acc)[64], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  ([&] {
    if constexpr (FIRST && Ks == 0) tr90::mmaSS8_0<0>(acc, alo, ahi, blo, bhi);
    else tr90::mmaSS8<Ks * 32>(acc, alo, ahi, blo, bhi);
  }(), ...);
}
#if LF_TINW90_ZERO448
template <bool FIRST, int... Ks> __device__ __forceinline__ void zero448Slab(float (&acc)[64], uint64_t da, uint64_t db) {
  slab<FIRST, Ks...>(acc, (uint32_t)da, (uint32_t)(da >> 32), (uint32_t)db, (uint32_t)(db >> 32));
}
#endif
template <int C, int S> __device__ __forceinline__ void slabs(float (&acc)[64], uint32_t aU, uint32_t wU) {
  if constexpr (S < (C + 127) / 128) {
    const uint64_t da = tr90::desc(aU + S * 8192), db = tr90::desc(wU + S * 16384);
    if constexpr (LF_TRI_KTAIL && (C & 127) && S == (C + 127) / 128 - 1)   // (320/448: the last chunk's upper 64 channels are zero fill)
      slab<S == 0, 0, 1>(acc, (uint32_t)da, (uint32_t)(da >> 32), (uint32_t)db, (uint32_t)(db >> 32));
    else
      slab<S == 0, 0, 1, 2, 3>(acc, (uint32_t)da, (uint32_t)(da >> 32), (uint32_t)db, (uint32_t)(db >> 32));
    slabs<C, S + 1>(acc, aU, wU);
  }
}
__device__ __forceinline__ uint32_t e8x2(float lo, float hi) { unsigned short r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo)); return r; }
__device__ __forceinline__ uint32_t packB2(float lo, float hi) { uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
#endif

template <int C, bool E8 = false>
__global__ void __launch_bounds__(NTHR, 1) tinw90K(const __grid_constant__ Params p)
#if LF_OWN(3)
{
#if LF_GIN90
  using namespace tr90;
  using LY = Lay<C>;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint8_t* sW = smem + LY::W_O;
  const int tid = threadIdx.x, wg = tid >> 7, wt = tid & 127, warp = wt >> 5, lane = tid & 31, g = lane >> 2, q4 = lane & 3;
  uint8_t* sS = smem + wg * ST * LY::STG;                              // this warpgroup's stages
  uint16_t* sOa = reinterpret_cast<uint16_t*>(smem + LY::OUT_O + wg * LY::OUT_B);       // [32 channels][64 rows] bf16
  uint16_t* sOb = sOa + 32 * 64;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + LY::BAR_O) + wg * ST;
  uint64_t* wBar = reinterpret_cast<uint64_t*>(smem + LY::BAR_O) + R * ST;
  uint64_t* goBar = wBar + 1;
  const int G = (int)gridDim.x / LY::NT, t = (int)blockIdx.x % LY::NT, grp = (int)blockIdx.x / LY::NT;
  const int nItB = (p.rowTiles - grp + G - 1) / G;                     // the block's row tiles: grp + k G; this warpgroup takes k = R i + wg
  const int nIt = (nItB - wg + R - 1) / R;
  const float inv = 1.f / (16.f * scaleOf(p.mxBits));
  if (tid == 0) {
    for (int s = 0; s < R * ST + 2; ++s) barInit(reinterpret_cast<uint64_t*>(smem + LY::BAR_O) + s, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  auto issue = [&](int it) {             // this warpgroup's item `it` into its stage it % ST
    const int st = it % ST;
    barExpect(full + st, LY::STG);
#pragma unroll
    for (int s = 0; s < LY::KC; ++s) tma3(su(sS) + st * LY::STG + s * 8192, &p.mx, full + st, 128 * s, (grp + (it * R + wg) * G) * 64);
  };
  if (tid == 0) {
    barExpect(wBar, LY::W_B);
#pragma unroll
    for (int s = 0; s < LY::KC; ++s) tma3(su(sW) + s * 16384, &p.mw, wBar, 128 * s, t * 128);
  }
  if (wt == 0) { for (int it = 0; it < ST && it < nIt; ++it) issue(it); }
  barWait(wBar, 0);
  // (the second warpgroup starts once the first has its first products out: from then on one stores while the other multiplies)
  if (wg == 1) barWait(goBar, 0);
  const uint32_t wU = su(sW);
  const bool gateTile = t >= LY::NAB;
  for (int it = 0; it < nIt; ++it) {
    const int st = it % ST;
    const long long row0 = (long long)(grp + (it * R + wg) * G) * 64;
    // this thread's two rows: the mask (a and b tiles), read under the stage's wait
    const long long qa = row0 + 16 * warp + g, qb = qa + 8;
    float m0 = 0.f, m1 = 0.f;
    if (!gateTile) {
      if (qa < p.pp) { const unsigned u = (unsigned)qa, i = u / (unsigned)p.np, j = u - i * (unsigned)p.np;
        if (i < (unsigned)p.n && j < (unsigned)p.n) m0 = p.mask ? __ldg(p.mask + (p.T ? ((size_t)j * p.n + i) : ((size_t)i * p.n + j))) : 1.f; }
      if (qb < p.pp) { const unsigned u = (unsigned)qb, i = u / (unsigned)p.np, j = u - i * (unsigned)p.np;
        if (i < (unsigned)p.n && j < (unsigned)p.n) m1 = p.mask ? __ldg(p.mask + (p.T ? ((size_t)j * p.n + i) : ((size_t)i * p.n + j))) : 1.f; }
    }
    barWait(full + st, (it / ST) & 1);
    float acc[64];
    wgFence();
    slabs<C, 0>(acc, su(sS) + st * LY::STG, wU);
    wgCommit();
    wgWait0();
    fenceF(acc);
    barSync(1 + wg);                     // the stage is read: the next tile for it may be issued
    if (wt == 0) {
      if (it + ST < nIt) issue(it + ST);
      if (wg == 0 && it == 0) barArrive(goBar);
    }
    if (!gateTile) {
      // columns 8 j + 2 q4 (+1): j 0..3 the projection's (a, b of channel 4 j + q4), j + 4 their gates; j 8..11 / 12..15 the next sixteen
      const int r0 = 16 * warp + g;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int jj = h * 8 + j, ch = h * 16 + j * 4 + q4;
          const float ga0 = sigmH(acc[4 * (jj + 4)] * inv), gb0 = sigmH(acc[4 * (jj + 4) + 1] * inv);
          const float ga1 = sigmH(acc[4 * (jj + 4) + 2] * inv), gb1 = sigmH(acc[4 * (jj + 4) + 3] * inv);
          const uint32_t x0 = packB2(acc[4 * jj] * inv * ga0 * m0, acc[4 * jj + 1] * inv * gb0 * m0);
          const uint32_t x1 = packB2(acc[4 * jj + 2] * inv * ga1 * m1, acc[4 * jj + 3] * inv * gb1 * m1);
          if constexpr (E8) {
            const uint32_t e0 = e8x2(acc[4 * jj] * inv * ga0 * m0, acc[4 * jj + 1] * inv * gb0 * m0);
            const uint32_t e1 = e8x2(acc[4 * jj + 2] * inv * ga1 * m1, acc[4 * jj + 3] * inv * gb1 * m1);
            // (one word a channel: [a(r0), b(r0), a(r0 + 8), b(r0 + 8)] - four single bytes each cost the kernel 25 ms a fold)
            reinterpret_cast<uint32_t*>(sOa)[ch * 32 + 8 * warp + g] = e0 | (e1 << 16);
          } else {
          sOa[ch * 64 + r0] = (uint16_t)x0; sOb[ch * 64 + r0] = (uint16_t)(x0 >> 16);
          sOa[ch * 64 + r0 + 8] = (uint16_t)x1; sOb[ch * 64 + r0 + 8] = (uint16_t)(x1 >> 16);
          }
        }
      }
      barSync(1 + wg);
      if constexpr (E8) {                 // a thread a (channel, sixteen rows): its eight words unpicked into a's and b's 16 bytes
        const int ch = wt >> 2, w16 = wt & 3;
        const long long qq = row0 + w16 * 16;
        const uint4 lo = *reinterpret_cast<const uint4*>(reinterpret_cast<const uint32_t*>(sOa) + ch * 32 + 8 * w16);
        const uint4 hi = *reinterpret_cast<const uint4*>(reinterpret_cast<const uint32_t*>(sOa) + ch * 32 + 8 * w16 + 4);
        auto pick = [](const uint4& v, int sh) { return ((v.x >> sh) & 0xffu) | (((v.y >> sh) & 0xffu) << 8) | (((v.z >> sh) & 0xffu) << 16) | (((v.w >> sh) & 0xffu) << 24); };
        if (qq < p.cs) {
          const size_t at = (size_t)(t * 32 + ch) * (size_t)p.cs + (size_t)qq;
          *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.a) + at) = make_uint4(pick(lo, 0), pick(hi, 0), pick(lo, 16), pick(hi, 16));
          *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.b) + at) = make_uint4(pick(lo, 8), pick(hi, 8), pick(lo, 24), pick(hi, 24));
        }
      } else {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int idx = wt + 128 * i, ch = idx >> 3, piece = idx & 7;
        const long long qq = row0 + piece * 8;
        if (qq < p.cs) {
          const size_t at = (size_t)(t * 32 + ch) * (size_t)p.cs + (size_t)qq;
          *reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(p.a) + at) = *reinterpret_cast<const uint4*>(sOa + ch * 64 + piece * 8);
          *reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(p.b) + at) = *reinterpret_cast<const uint4*>(sOb + ch * 64 + piece * 8);
        }
      }
      }
      barSync(1 + wg);
    } else {
      const int c0 = (t - LY::NAB) * 128 + 2 * q4;
      auto rowOf = [&](long long qq) -> size_t {
        if (!p.T) return (size_t)qq;
        const unsigned u = (unsigned)qq, iq = u / (unsigned)p.np;
        return (size_t)(u - iq * (unsigned)p.np) * (unsigned)p.np + iq;
      };
      const size_t ra = rowOf(qa), rb = rowOf(qb);
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        if (c0 + j * 8 < C) {
          if (qa < p.pp) *reinterpret_cast<half2*>(p.t2 + ra * C + c0 + j * 8) = __floats2half2_rn(acc[4 * j] * inv, acc[4 * j + 1] * inv);
          if (qb < p.pp) *reinterpret_cast<half2*>(p.t2 + rb * C + c0 + j * 8) = __floats2half2_rn(acc[4 * j + 2] * inv, acc[4 * j + 3] * inv);
        }
      }
    }
  }
  // (a block whose first warpgroup had no item still lets the second go)
  if (wg == 0 && wt == 0 && nIt == 0) barArrive(goBar);
#endif
}
#else
;
#endif

// ---- the second form: ROW TILES resident, the weights streamed. tinw90K reads the plane once a weight tile (20 times at 512
// channels) and those reads come from memory, not L2 - the kernel sat at the memory's rate. Here each warpgroup holds one 64-row
// tile of the plane for all NT weight tiles, and the weight tiles (2.6 MB in all: they stay in L2) go by in a two-stage ring the
// two warpgroups SHARE - the first uses a stage, then the second, which refills it - so one is in its products while the other
// is in its epilogue. The plane is read once a call.
template <int C> struct LayR {
  static constexpr int KC = (C + 127) / 128, CP = KC * 128;
  static constexpr int W_B = CP * 128, A_B = CP * 64, OUT_B = 2 * 32 * 64 * 2;
  static constexpr int A_O = 2 * W_B, OUT_O = A_O + 2 * A_B, BAR_O = OUT_O + 2 * OUT_B, SMEM = BAR_O + 128 + 1024;
  static constexpr int NAB = C / 32, NT = NAB + KC;
};
static_assert(LayR<320>::SMEM <= 232448 && LayR<384>::SMEM <= 232448 &&
              LayR<448>::SMEM <= 232448 && LayR<512>::SMEM <= 232448, "tinw90R shared memory");

#if LF_GIN90
// A projection tile yields 32 channels per plane. The trailing
// tiles instead write the raw gate in contiguous groups of eight.
template <int C>
__device__ __forceinline__ void store16(const PlaneParams& p, const float (&acc)[64], float m0, float m1,
                                        int row0, int t, int wg, uint32_t out) {
  using namespace tr90;
  constexpr int NAB = C / 32;
  const int wt = threadIdx.x & 127, warp = wt >> 5, lane = wt & 31;
  if (t < NAB) {
    // Alternate two 8 KiB buffers per warpgroup. Only the issuer
    // tracks bulk stores. Synchronize before reusing its older slot.
    const uint32_t base = out + (2 * wg + (t & 1)) * 8192;
    if (wt == 0) asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
    barSync(1 + wg);
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      uint32_t r[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int j = (h / 2) * 8 + (h % 2) * 2 + i / 2;
        const int u = 4 * j + (i & 1) * 2;
        const float m = i & 1 ? m1 : m0;
        r[i] = packB2(acc[u] * sigmH(acc[u+16]) * m,
                      acc[u+1] * sigmH(acc[u+17]) * m);
      }
      // stmatrix.trans sends alternating columns to the two planes.
      // Each group of eight lanes addresses one 8x8 matrix.
      const int ch = 8 * h + (lane >> 4) * 4 + ((lane & 7) >> 1);
      const uint32_t dst = base + (lane & 1) * 4096 + swz(ch, 32 * warp + (lane & 8) * 2);
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n"
                   :: "r"(dst), "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + wg);
    if (wt == 0) {
      auto store = [&](const CUtensorMap* map, uint32_t src) {
        asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, 0}], [%1];\n"
                     :: "l"(map), "r"(src), "r"((int)row0), "r"(t * 32) : "memory");
      };
      store(&p.ma, base); store(&p.mb, base + 4096);
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
  } else {
    const int c0 = (t - NAB) * 128 + 8 * (lane & 3);
    const size_t qa = row0 + 16 * warp + (lane >> 2), qb = qa + 8;
    auto rowOf = [&](size_t q) -> size_t {
      if (!p.T) return q;
      const unsigned u = (unsigned)q, iq = u / (unsigned)p.np;
      return (size_t)(u - iq * (unsigned)p.np) * (unsigned)p.np + iq;
    };
    const size_t ra = rowOf(qa), rb = rowOf(qb);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (c0 + j * 32 < C) {
        uint4 va, vb;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int u = 16 * j + 4 * i;
          reinterpret_cast<half2*>(&va)[i] = __floats2half2_rn(acc[u], acc[u+1]);
          reinterpret_cast<half2*>(&vb)[i] = __floats2half2_rn(acc[u+2], acc[u+3]);
        }
        if (qa < (size_t)p.pp) { *reinterpret_cast<uint4*>(p.t2 + ra * C + c0 + j * 32) = va; }
        if (qb < (size_t)p.pp) { *reinterpret_cast<uint4*>(p.t2 + rb * C + c0 + j * 32) = vb; }
      }
    }
  }
}

template <int SD0, int A0, int K16, int... I>
__device__ __forceinline__ void product16(float (&acc)[64], const uint32_t (&a)[K16][4], uint64_t d, std::integer_sequence<int, I...>) {
  ([&] {
    if constexpr (SD0 == 0 && I == 0) tr90::mmaRS0<0>(acc, a[A0], (uint32_t)d, (uint32_t)(d >> 32));
    else tr90::mmaRS<(I / 4) * 16384 + (I % 4) * 32>(acc, a[A0 + I], (uint32_t)d, (uint32_t)(d >> 32));
  }(), ...);
}
template <int OFF, int SD>
__device__ __forceinline__ void mmaRSH(uint32_t (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "{%32,%33,%34,%35}, ds, 0, 1, 1, 0;\n}\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),
        "=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15]),
        "=r"(d[16]),"=r"(d[17]),"=r"(d[18]),"=r"(d[19]),"=r"(d[20]),"=r"(d[21]),"=r"(d[22]),"=r"(d[23]),
        "=r"(d[24]),"=r"(d[25]),"=r"(d[26]),"=r"(d[27]),"=r"(d[28]),"=r"(d[29]),"=r"(d[30]),"=r"(d[31])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(lo),"r"(hi),"n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "{%32,%33,%34,%35}, ds, 1, 1, 1, 0;\n}\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
        "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
        "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),
        "+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(lo),"r"(hi),"n"(OFF >> 4));
  }
}
template <int SD0, int A0, int K16, int... I>
__device__ __forceinline__ void product16H(uint32_t (&acc)[32], const uint32_t (&a)[K16][4], uint64_t d, std::integer_sequence<int, I...>) {
  ([&] {
    if constexpr (SD0 == 0 && I == 0) mmaRSH<0, 0>(acc, a[A0], (uint32_t)d, (uint32_t)(d >> 32));
    else mmaRSH<(I / 4) * 16384 + (I % 4) * 32, 1>(acc, a[A0 + I], (uint32_t)d, (uint32_t)(d >> 32));
  }(), ...);
}
__device__ __forceinline__ void fenceH32(uint32_t (&d)[32]) {
  asm volatile("" : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
    "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
    "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),
    "+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31]) :: "memory");
}
// Ends a tile of rows: an overflow in any of its panels asks for the retry, padded rows never do.
__device__ __forceinline__ void reportRows16H(const PlaneParams& p, const uint32_t (&pk)[2], int row0) {
  const int wt = threadIdx.x & 127, q = row0 + 16 * (wt >> 5) + ((wt & 31) >> 2);
  auto liveRow = [&](int r) { return r < (long long)p.n * p.np && r % p.np < p.n; };
  tr90::reportWidePeak(pk, liveRow(q), liveRow(q + 8), p.pvOvf);
}
template <int C>
__device__ __forceinline__ void store16H(const PlaneParams& p, const uint32_t (&acc)[32], float m0, float m1,
                                         int row0, int t, int wg, uint32_t out, uint32_t (&pk)[2]) {
  using namespace tr90;
  constexpr int NAB = C / 32;
  const int wt = threadIdx.x & 127, warp = wt >> 5, lane = wt & 31;
  // A/B use the whole fragment. At 320 and 448 the last T2 panel has just 64 live columns.
  // (the rows' last panel written, the caller reports: reportRows16H)
  if (C % 128 == 64 && t == NAB + C / 128) wideHaccPeak<16>(acc, pk);
  else wideHaccPeak(acc, pk);
  if (t < NAB) {
    const uint32_t base = out + (2 * wg + (t & 1)) * 8192;
    if (wt == 0) asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
    barSync(1 + wg);
    auto gatedH2 = [](uint32_t x2, uint32_t g2) -> uint32_t {
      uint32_t hg, th, sg, r2;
      asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(hg) : "r"(g2), "r"(0x38003800u));
      asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th) : "r"(hg));
      asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(sg) : "r"(th), "r"(0x38003800u));
      asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r2) : "r"(x2), "r"(sg));
      return r2;
    };
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      uint32_t r[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int j = (h / 2) * 8 + (h % 2) * 2 + i / 2;
        const int uh = 2 * j + (i & 1);
        const float m = i & 1 ? m1 : m0;
        const uint32_t g = gatedH2(acc[uh], acc[uh + 8]);
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&g));
        r[i] = packB2(f.x * m, f.y * m);
      }
      const int ch = 8 * h + (lane >> 4) * 4 + ((lane & 7) >> 1);
      const uint32_t dst = base + (lane & 1) * 4096 + swz(ch, 32 * warp + (lane & 8) * 2);
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n"
                   :: "r"(dst), "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + wg);
    if (wt == 0) {
      auto store = [&](const CUtensorMap* map, uint32_t src) {
        asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, 0}], [%1];\n"
                     :: "l"(map), "r"(src), "r"((int)row0), "r"(t * 32) : "memory");
      };
      store(&p.ma, base); store(&p.mb, base + 4096);
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
  } else {
    const int c0 = (t - NAB) * 128 + 8 * (lane & 3);
    const size_t qa = row0 + 16 * warp + (lane >> 2), qb = qa + 8;
    auto rowOf = [&](size_t q) -> size_t {
      if (!p.T) return q;
      const unsigned u = (unsigned)q, iq = u / (unsigned)p.np;
      return (size_t)(u - iq * (unsigned)p.np) * (unsigned)p.np + iq;
    };
    const size_t ra = rowOf(qa), rb = rowOf(qb);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (c0 + j * 32 < C) {
        const int bh = 8 * j;
        const uint4 va = make_uint4(acc[bh + 0], acc[bh + 2], acc[bh + 4], acc[bh + 6]);
        const uint4 vb = make_uint4(acc[bh + 1], acc[bh + 3], acc[bh + 5], acc[bh + 7]);
#if LF_T2_BYTES16
        if (p.t2b) {
          auto e4 = [](uint32_t lo, uint32_t hi) -> uint32_t {
            uint16_t u, v;
            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(u) : "r"(lo)); asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(v) : "r"(hi));
            return (uint32_t)u | ((uint32_t)v << 16);
          };
          uint8_t* t8 = reinterpret_cast<uint8_t*>(p.t2) + c0 + j * 32;
          if (qa < (size_t)p.pp) { *reinterpret_cast<uint2*>(t8 + ra * C) = make_uint2(e4(va.x, va.y), e4(va.z, va.w)); }
          if (qb < (size_t)p.pp) { *reinterpret_cast<uint2*>(t8 + rb * C) = make_uint2(e4(vb.x, vb.y), e4(vb.z, vb.w)); }
          continue;
        }
#endif
        if (qa < (size_t)p.pp) { *reinterpret_cast<uint4*>(p.t2 + ra * C + c0 + j * 32) = va; }
        if (qb < (size_t)p.pp) { *reinterpret_cast<uint4*>(p.t2 + rb * C + c0 + j * 32) = vb; }
      }
    }
  }
}
#endif

// FP16 wide triangle input for C in {320, 384, 448} (zero 8-bit ops, both outgoing & incoming).
// Each CTA keeps 128 normalized rows in registers across all NT projections; C<=384 streams full K per slot
// (80/96 KiB), C=448 splits K into two halves (256+192 -> 64 KiB slot, 164 KiB carveout).
template <int C> struct Lay16 {
  static constexpr int KS = C / 64, K16 = C / 16, NAB = C / 32, NT = NAB + (C + 127) / 128;
  static constexpr bool SPLIT_K = (C > 384);
  static constexpr int SLOT_KS = SPLIT_K ? 4 : KS;
  static constexpr int SLOT = 128 * (SLOT_KS * 64) * 2;
  static constexpr int SMEM = 2 * SLOT + 32768 + 128;
  static_assert(SMEM <= 232448, "tinw90F16K shared memory");
};

template <int C, bool FUSE_LN = false, bool HACC = false>
__global__ void __launch_bounds__(384, 1) tinw90F16K(const __grid_constant__ PlaneParams p)
#if LF_OWN(0)
{
#if LF_GIN90
  using namespace tr90;
  using L = Lay16<C>;
  constexpr int KS = L::KS, K16 = L::K16, NT = L::NT, SLOT = L::SLOT;
  constexpr bool SPLIT_K = L::SPLIT_K;
  const int NTL = NT - p.idle, LIVE = C / 32 - p.idle;            // (the weight tiles read, and those of them that are planes)
  const int SLOTS_PER_IT = (SPLIT_K ? 2 : 1) * (NTL + 1);
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + 2 * SLOT + 32768);
  uint64_t* empty = full + 2;
  const int tid = threadIdx.x, group = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int count = (p.rowTiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
  if (tid == 0) {
    for (int s = 0; s < 2; ++s) { barInit(full + s, 1); barInit(empty + s, 8); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if (group == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (tid == 0) {
      for (int i = 0; i < count * SLOTS_PER_IT; ++i) {
        const int s = i & 1;
        const int it = i / SLOTS_PER_IT, rem = i - it * SLOTS_PER_IT;
        const int col = SPLIT_K ? (rem >> 1) : rem;
        const int h = SPLIT_K ? (rem & 1) : 0;
        const int k0 = h * 4;
        const int nsl = SPLIT_K ? (h ? (KS - 4) : 4) : KS;
        if (i >= 2) barWait(empty + s, ((i >> 1) - 1) & 1);
        if constexpr (FUSE_LN) {
          if (col == 0) {
            barArrive(full + s);
            continue;
          }
        }
        barExpect(full + s, (uint32_t)(nsl * 16384));
        int row = col ? (col - 1 < LIVE ? col - 1 : col - 1 + p.idle) : ((int)blockIdx.x + it * (int)gridDim.x);
#pragma unroll
        for (int k = 0; k < L::SLOT_KS; ++k) {
          if (k < nsl) {
            tma3(su(smem) + s * SLOT + k * 16384, col ? &p.mw : &p.mx, full + s, (k0 + k) * 64, row * 128);
          }
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
  const int wg = group - 1, wt = tid & 127, warp = wt >> 5, lane = wt & 31;
  auto lnToSmem = [&](int row0, int s0, int s1) {
    if constexpr (FUSE_LN) {
      // 8 lanes per row x 4 rows per warp (32 concurrent LDG.128 streams per CTA!), 1x STS.128 per 64-col slab.
      auto bflo = [](uint32_t u) { return __uint_as_float((u & 0xffffu) << 16); };
      auto bfhi = [](uint32_t u) { return __uint_as_float(u & 0xffff0000u); };
      const uint32_t base0 = su(smem) + (uint32_t)(s0 * SLOT);
      const uint32_t base1 = su(smem) + (uint32_t)(s1 * SLOT);
      const int rowInW = lane >> 3, sub = lane & 7;
#pragma unroll 1
      for (int r4 = 0; r4 < 16; r4 += 4) {
        const int rr = 16 * warp + r4 + rowInW;
        const int srow = wg * 64 + rr;
        const long long qq = (long long)row0 + rr;
        const unsigned u = (unsigned)qq, qi = u / (unsigned)p.np, qj = u - qi * (unsigned)p.np;
        const bool ok = qq < p.pp && qi < (unsigned)p.n && qj < (unsigned)p.n;
        const size_t src = p.T ? ((size_t)qj * p.n + qi) : ((size_t)qi * p.n + qj);
        const __nv_bfloat16* rp = p.pair + src * C;
        uint4 raw[KS];
#pragma unroll
        for (int sl = 0; sl < KS; ++sl) {
          raw[sl] = ok ? __ldg(reinterpret_cast<const uint4*>(rp + sl * 64 + (sub << 3))) : make_uint4(0u, 0u, 0u, 0u);
        }
        float sm1 = 0.f, ss = 0.f;
#pragma unroll
        for (int sl = 0; sl < KS; ++sl) {
          const uint32_t w[4] = {raw[sl].x, raw[sl].y, raw[sl].z, raw[sl].w};
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const float v0 = bflo(w[k]), v1 = bfhi(w[k]);
            sm1 += v0 + v1;
            ss = fmaf(v0, v0, fmaf(v1, v1, ss));
          }
        }
#pragma unroll
        for (int o = 4; o; o >>= 1) {
          sm1 += __shfl_xor_sync(0xffffffffu, sm1, o);
          ss  += __shfl_xor_sync(0xffffffffu, ss, o);
        }
        const float mean = sm1 * (1.f / (float)C);
        const float rstd = ok ? rsqrtf(fmaxf(ss * (1.f / (float)C) - mean * mean, 0.f) + 1e-5f) : 0.f;
        const float nmr = -mean * rstd;
        const uint32_t rowOff = (uint32_t)srow * 128u + (((uint32_t)sub ^ ((uint32_t)srow & 7u)) << 4);
#pragma unroll
        for (int sl = 0; sl < KS; ++sl) {
          uint32_t h0 = 0u, h1 = 0u, h2 = 0u, h3 = 0u;
          if (ok) {
            const int ch = sl * 64 + (sub << 3);
            const float4 g0 = __ldg(reinterpret_cast<const float4*>(p.lnSc + ch));
            const float4 g1 = __ldg(reinterpret_cast<const float4*>(p.lnSc + ch + 4));
            const float4 b0 = __ldg(reinterpret_cast<const float4*>(p.lnOf + ch));
            const float4 b1 = __ldg(reinterpret_cast<const float4*>(p.lnOf + ch + 4));
            auto pk = [&](uint32_t bf, float ga, float gb, float ba, float bb) -> uint32_t {
              const half2 hh = __floats2half2_rn(fmaf(fmaf(bflo(bf), rstd, nmr), ga, ba),
                                                 fmaf(fmaf(bfhi(bf), rstd, nmr), gb, bb));
              return *reinterpret_cast<const uint32_t*>(&hh);
            };
            h0 = pk(raw[sl].x, g0.x, g0.y, b0.x, b0.y);
            h1 = pk(raw[sl].y, g0.z, g0.w, b0.z, b0.w);
            h2 = pk(raw[sl].z, g1.x, g1.y, b1.x, b1.y);
            h3 = pk(raw[sl].w, g1.z, g1.w, b1.z, b1.w);
          }
          const uint32_t dst = (SPLIT_K && sl >= 4)
              ? (base1 + (uint32_t)((sl - 4) * 16384) + rowOff)
              : (base0 + (uint32_t)(sl * 16384) + rowOff);
          asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" :: "r"(dst), "r"(h0), "r"(h1), "r"(h2), "r"(h3) : "memory");
        }
      }
    }
  };
  for (int it = 0; it < count; ++it) {
    const int seq = it * SLOTS_PER_IT;
    const int row0 = ((int)blockIdx.x + it * (int)gridDim.x) * 128 + wg * 64;
    auto maskAt = [&](int q) {
      int i = q / p.np, j = q - i * p.np;
      return i < p.n && j < p.n ? (p.mask ? __ldg(p.mask + (p.T ? ((size_t)j * p.n + i) : ((size_t)i * p.n + j))) : 1.f) : 0.f;
    };
    float m0 = maskAt(row0 + warp * 16 + (lane >> 2)), m1 = maskAt(row0 + warp * 16 + (lane >> 2) + 8);
    uint32_t peak[2] = {0u, 0u};   // (the largest half sums of these rows, over all panels)
    uint32_t a[K16][4];
    const int row = wg * 64 + 16 * warp + (lane & 15);
    if constexpr (!SPLIT_K) {
      const int s0 = seq & 1;
      barWait(full + s0, (seq >> 1) & 1);
      if constexpr (FUSE_LN) {
        lnToSmem(row0, s0, s0);
        barSync(1 + wg);
      }
#pragma unroll
      for (int k = 0; k < K16; ++k) {
        uint32_t chunk = 2 * (k & 3) + (lane >> 4);
        uint32_t addr = su(smem) + s0 * SLOT + (k >> 2) * 16384 + row * 128 + ((chunk ^ (row & 7)) << 4);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(a[k][0]), "=r"(a[k][1]), "=r"(a[k][2]), "=r"(a[k][3]) : "r"(addr) : "memory");
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      barSync(1 + wg);
      if (lane == 0) barArrive(empty + s0);
#pragma unroll 1
      for (int tt = 0; tt < NTL; ++tt) {
        const int t = tt < LIVE ? tt : tt + p.idle;
        const int idx = seq + 1 + tt, s = idx & 1;
        barWait(full + s, (idx >> 1) & 1);
        if constexpr (HACC) {
          uint32_t accH[32];
#pragma unroll
          for (int k = 0; k < K16; ++k) { fenceR4(a[k]); }
          wgFence();
          product16H<0, 0, K16>(accH, a, desc(su(smem) + s * SLOT), std::make_integer_sequence<int, K16>{});
          wgCommit();
          wgWait0();
          fenceH32(accH);
#pragma unroll
          for (int k = 0; k < K16; ++k) { fenceR4(a[k]); }
          barSync(1 + wg);
          if (lane == 0) barArrive(empty + s);
          store16H<C>(p, accH, m0, m1, row0, t, wg, su(smem) + 2 * SLOT, peak);
        } else {
          float acc[64];
#pragma unroll
          for (int k = 0; k < K16; ++k) { fenceR4(a[k]); }
          wgFence();
          product16<0, 0, K16>(acc, a, desc(su(smem) + s * SLOT), std::make_integer_sequence<int, K16>{});
          wgCommit();
          wgWait0();
          fenceF(acc);
#pragma unroll
          for (int k = 0; k < K16; ++k) { fenceR4(a[k]); }
          barSync(1 + wg);
          if (lane == 0) barArrive(empty + s);
          store16<C>(p, acc, m0, m1, row0, t, wg, su(smem) + 2 * SLOT);
        }
      }
    } else {
      constexpr int K0 = 16, K1 = K16 - 16;
      if constexpr (FUSE_LN) {
        const int s0 = seq & 1, s1 = (seq + 1) & 1;
        barWait(full + s0, (seq >> 1) & 1);
        barWait(full + s1, ((seq + 1) >> 1) & 1);
        lnToSmem(row0, s0, s1);
        barSync(1 + wg);
#pragma unroll
        for (int k = 0; k < K0; ++k) {
          uint32_t chunk = 2 * (k & 3) + (lane >> 4);
          uint32_t addr = su(smem) + s0 * SLOT + (k >> 2) * 16384 + row * 128 + ((chunk ^ (row & 7)) << 4);
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(a[k][0]), "=r"(a[k][1]), "=r"(a[k][2]), "=r"(a[k][3]) : "r"(addr) : "memory");
        }
#pragma unroll
        for (int k = 0; k < K1; ++k) {
          uint32_t chunk = 2 * (k & 3) + (lane >> 4);
          uint32_t addr = su(smem) + s1 * SLOT + (k >> 2) * 16384 + row * 128 + ((chunk ^ (row & 7)) << 4);
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(a[K0 + k][0]), "=r"(a[K0 + k][1]), "=r"(a[K0 + k][2]), "=r"(a[K0 + k][3]) : "r"(addr) : "memory");
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        barSync(1 + wg);
        if (lane == 0) { barArrive(empty + s0); barArrive(empty + s1); }
      } else {
      {
        const int s0 = seq & 1;
        barWait(full + s0, (seq >> 1) & 1);
#pragma unroll
        for (int k = 0; k < K0; ++k) {
          uint32_t chunk = 2 * (k & 3) + (lane >> 4);
          uint32_t addr = su(smem) + s0 * SLOT + (k >> 2) * 16384 + row * 128 + ((chunk ^ (row & 7)) << 4);
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(a[k][0]), "=r"(a[k][1]), "=r"(a[k][2]), "=r"(a[k][3]) : "r"(addr) : "memory");
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        barSync(1 + wg);
        if (lane == 0) barArrive(empty + s0);
      }
      {
        const int s1 = (seq + 1) & 1;
        barWait(full + s1, ((seq + 1) >> 1) & 1);
#pragma unroll
        for (int k = 0; k < K1; ++k) {
          uint32_t chunk = 2 * (k & 3) + (lane >> 4);
          uint32_t addr = su(smem) + s1 * SLOT + (k >> 2) * 16384 + row * 128 + ((chunk ^ (row & 7)) << 4);
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(a[K0 + k][0]), "=r"(a[K0 + k][1]), "=r"(a[K0 + k][2]), "=r"(a[K0 + k][3]) : "r"(addr) : "memory");
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        barSync(1 + wg);
        if (lane == 0) barArrive(empty + s1);
      }
      }
#pragma unroll 1
      for (int tt = 0; tt < NTL; ++tt) {
        const int t = tt < LIVE ? tt : tt + p.idle;
        const int idx0 = seq + 2 + 2 * tt, s0 = idx0 & 1;
        const int idx1 = idx0 + 1, s1 = idx1 & 1;
        if constexpr (HACC) {
          uint32_t accH[32];
          barWait(full + s0, (idx0 >> 1) & 1);
#pragma unroll
          for (int k = 0; k < K0; ++k) { fenceR4(a[k]); }
          wgFence();
          product16H<0, 0, K16>(accH, a, desc(su(smem) + s0 * SLOT), std::make_integer_sequence<int, K0>{});
          wgCommit();
          wgWait0();
          fenceH32(accH);
#pragma unroll
          for (int k = 0; k < K0; ++k) { fenceR4(a[k]); }
          barSync(1 + wg);
          if (lane == 0) barArrive(empty + s0);

          barWait(full + s1, (idx1 >> 1) & 1);
#pragma unroll
          for (int k = 0; k < K1; ++k) { fenceR4(a[K0 + k]); }
          wgFence();
          product16H<1, K0, K16>(accH, a, desc(su(smem) + s1 * SLOT), std::make_integer_sequence<int, K1>{});
          wgCommit();
          wgWait0();
          fenceH32(accH);
#pragma unroll
          for (int k = 0; k < K1; ++k) { fenceR4(a[K0 + k]); }
          barSync(1 + wg);
          if (lane == 0) barArrive(empty + s1);
          store16H<C>(p, accH, m0, m1, row0, t, wg, su(smem) + 2 * SLOT, peak);
        } else {
          float acc[64];
          barWait(full + s0, (idx0 >> 1) & 1);
#pragma unroll
          for (int k = 0; k < K0; ++k) { fenceR4(a[k]); }
          wgFence();
          product16<0, 0, K16>(acc, a, desc(su(smem) + s0 * SLOT), std::make_integer_sequence<int, K0>{});
          wgCommit();
          wgWait0();
          fenceF(acc);
#pragma unroll
          for (int k = 0; k < K0; ++k) { fenceR4(a[k]); }
          barSync(1 + wg);
          if (lane == 0) barArrive(empty + s0);

          barWait(full + s1, (idx1 >> 1) & 1);
#pragma unroll
          for (int k = 0; k < K1; ++k) { fenceR4(a[K0 + k]); }
          wgFence();
          product16<1, K0, K16>(acc, a, desc(su(smem) + s1 * SLOT), std::make_integer_sequence<int, K1>{});
          wgCommit();
          wgWait0();
          fenceF(acc);
#pragma unroll
          for (int k = 0; k < K1; ++k) { fenceR4(a[K0 + k]); }
          barSync(1 + wg);
          if (lane == 0) barArrive(empty + s1);
          store16<C>(p, acc, m0, m1, row0, t, wg, su(smem) + 2 * SLOT);
        }
      }
    }
    if constexpr (HACC) { if (row0 < (int)p.pp) reportRows16H(p, peak, row0); }
  }
  if (wt == 0) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
#endif
}
#else
;
#endif

// Round-2 structural upgrade of tinw90F16K (100% bit-exact RS-WGMMA with A in registers):
//   1. Inter-WG ping-pong (order[2]): wg0 runs product16 while wg1 runs store16 (sigmH + stmatrix + TMA store) + next-it fused LN.
//   2. C=448 (SPLIT_K) gets 3-slot ring (3x64 KB + 32 KB = 224 KB <= 227 KB) + wgmma.wait_group 1 overlap between K0 and K1 (zero mid-K stall!).
//   3. Removes redundant barSync(1+wg) before empty arrive (wgWait0 / wait_group.sync.aligned already syncs the 128 WG threads).
template <int C> struct Lay16PP {
  static constexpr int KS = C / 64, K16 = C / 16, NAB = C / 32, NT = NAB + (C + 127) / 128;
  static constexpr bool SPLIT_K = (C > 384);
  static constexpr int NSLOT = SPLIT_K ? 3 : 2;
  static constexpr int SLOT_KS = SPLIT_K ? 4 : KS;
  static constexpr int SLOT = 128 * (SLOT_KS * 64) * 2;
  static constexpr int SMEM = NSLOT * SLOT + 32768 + 128;
  static_assert(SMEM <= 232448, "tinw90F16PPK shared memory");
};

#if LF_GIN90
__device__ __forceinline__ void tma3Mcast16(uint32_t smem_addr, const CUtensorMap* tm, uint64_t* bar, int c0, int c1, uint16_t mask) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%3, %4, %5}], [%2], %6;\n"
               :: "r"(smem_addr), "l"(tm), "r"(tr90::su(bar)), "r"(c0), "r"(c1), "r"(0), "h"(mask) : "memory");
}
__device__ __forceinline__ void barArriveRemote16(uint64_t* bar, uint32_t peer) {
  uint32_t raddr;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(raddr) : "r"(tr90::su(bar)), "r"(peer));
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];\n" :: "r"(raddr) : "memory");
}
#endif

#ifndef LF_TINW16_PRELD
#define LF_TINW16_PRELD 1
#endif
#ifndef LF_TINW16_PP448
#define LF_TINW16_PP448 1
#endif
template <int C, bool HACC = false, bool CL2 = false, bool ORD = true>
__global__ void __launch_bounds__(384, 1) tinw90F16PPK(const __grid_constant__ PlaneParams p)
#if LF_OWN(0)
{
#if LF_GIN90
  using namespace tr90;
  using L = Lay16PP<C>;
  constexpr int KS = L::KS, K16 = L::K16, NT = L::NT, SLOT = L::SLOT, NSLOT = L::NSLOT;
  constexpr bool SPLIT_K = L::SPLIT_K;
  const int NTL = NT - p.idle, LIVE = C / 32 - p.idle;            // (the weight tiles read, and those of them that are planes)
  const int SLOTS_PER_IT = (SPLIT_K ? 2 : 1) * (NTL + 1);
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full  = reinterpret_cast<uint64_t*>(smem + NSLOT * SLOT + 32768);
  uint64_t* empty = full + NSLOT;
  uint64_t* order = empty + NSLOT;
  const int tid = threadIdx.x, group = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const uint32_t rank = CL2 ? (blockIdx.x & 1u) : 0u;
  const uint32_t peer = rank ^ 1u;
  const int clId = CL2 ? ((int)blockIdx.x >> 1) : (int)blockIdx.x;
  const int clStride = CL2 ? ((int)gridDim.x >> 1) : (int)gridDim.x;
  const int clTiles = CL2 ? ((p.rowTiles + 1) / 2) : p.rowTiles;
  const int count = (clTiles - clId + clStride - 1) / clStride;
  if (tid == 0) {
    for (int s = 0; s < NSLOT; ++s) { barInit(full + s, 1); barInit(empty + s, CL2 ? 4 : 2); }
    if constexpr (ORD) {
      barInit(order + 0, 1);
      barInit(order + 1, 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if constexpr (CL2) {
    asm volatile("barrier.cluster.arrive.release.aligned;\n barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  }
  if (group == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (tid == 0) {
      if constexpr (ORD) { barArrive(order + 0); }
      for (int i = 0; i < count * SLOTS_PER_IT; ++i) {
        const int s = i % NSLOT, cyc = i / NSLOT;
        const int it = i / SLOTS_PER_IT, rem = i - it * SLOTS_PER_IT;
        const int col = SPLIT_K ? (rem >> 1) : rem;
        const int h = SPLIT_K ? (rem & 1) : 0;
        const int k0 = h * 4;
        const int nsl = SPLIT_K ? (h ? (KS - 4) : 4) : KS;
        if (cyc > 0) barWait(empty + s, (cyc - 1) & 1);
        if (col == 0) {
          barArrive(full + s);
          continue;
        }
        barExpect(full + s, (uint32_t)(nsl * 16384));
        const int row = col - 1 < LIVE ? col - 1 : col - 1 + p.idle;
#pragma unroll
        for (int k = 0; k < L::SLOT_KS; ++k) {
          if (k < nsl) {
            if constexpr (CL2) {
              if (rank == 0u) tma3Mcast16(su(smem) + (uint32_t)(s * SLOT + k * 16384), &p.mw, full + s, (k0 + k) * 64, row * 128, 3u);
            } else {
              tma3(su(smem) + (uint32_t)(s * SLOT + k * 16384), &p.mw, full + s, (k0 + k) * 64, row * 128);
            }
          }
        }
      }
    }
    if constexpr (CL2) {
      asm volatile("barrier.cluster.arrive.release.aligned;\n barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
  const int wg = group - 1, wt = tid & 127, warp = wt >> 5, lane = wt & 31;
  auto lnToSmem = [&](int row0, int s0, int s1) {
    auto bflo = [](uint32_t u) { return __uint_as_float((u & 0xffffu) << 16); };
    auto bfhi = [](uint32_t u) { return __uint_as_float(u & 0xffff0000u); };
    const uint32_t base0 = su(smem) + (uint32_t)(s0 * SLOT);
    const uint32_t base1 = su(smem) + (uint32_t)(s1 * SLOT);
    const int rowInW = lane >> 3, sub = lane & 7;
    if constexpr (LF_TINW16_PRELD) {
      // Pre-issue all four row groups' pair loads in one burst before LayerNorm (matches tinw90Fp8K256PP)
      uint4 rawAll[4][KS];
      bool okAll[4];
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int rr = 16 * warp + 4 * r + rowInW;
        const long long qq = (long long)row0 + rr;
        const unsigned u = (unsigned)qq, qi = u / (unsigned)p.np, qj = u - qi * (unsigned)p.np;
        okAll[r] = qq < p.pp && qi < (unsigned)p.n && qj < (unsigned)p.n;
        const size_t src = p.T ? ((size_t)qj * p.n + qi) : ((size_t)qi * p.n + qj);
        const __nv_bfloat16* rp = p.pair + src * C;
#pragma unroll
        for (int sl = 0; sl < KS; ++sl) {
          rawAll[r][sl] = okAll[r] ? __ldg(reinterpret_cast<const uint4*>(rp + sl * 64 + (sub << 3))) : make_uint4(0u, 0u, 0u, 0u);
        }
      }
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int rr = 16 * warp + 4 * r + rowInW;
        const int srow = wg * 64 + rr;
        const bool ok = okAll[r];
        const uint4 (&raw)[KS] = rawAll[r];
        float sm1 = 0.f, ss = 0.f;
#pragma unroll
        for (int sl = 0; sl < KS; ++sl) {
          const uint32_t w[4] = {raw[sl].x, raw[sl].y, raw[sl].z, raw[sl].w};
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const float v0 = bflo(w[k]), v1 = bfhi(w[k]);
            sm1 += v0 + v1;
            ss = fmaf(v0, v0, fmaf(v1, v1, ss));
          }
        }
#pragma unroll
        for (int o = 4; o; o >>= 1) {
          sm1 += __shfl_xor_sync(0xffffffffu, sm1, o);
          ss  += __shfl_xor_sync(0xffffffffu, ss, o);
        }
        const float mean = sm1 * (1.f / (float)C);
        const float rstd = ok ? rsqrtf(fmaxf(ss * (1.f / (float)C) - mean * mean, 0.f) + 1e-5f) : 0.f;
        const float nmr = -mean * rstd;
        const uint32_t rowOff = (uint32_t)srow * 128u + (((uint32_t)sub ^ ((uint32_t)srow & 7u)) << 4);
#pragma unroll
        for (int sl = 0; sl < KS; ++sl) {
          uint32_t h0 = 0u, h1 = 0u, h2 = 0u, h3 = 0u;
          if (ok) {
            const int ch = sl * 64 + (sub << 3);
            const float4 g0 = __ldg(reinterpret_cast<const float4*>(p.lnSc + ch));
            const float4 g1 = __ldg(reinterpret_cast<const float4*>(p.lnSc + ch + 4));
            const float4 b0 = __ldg(reinterpret_cast<const float4*>(p.lnOf + ch));
            const float4 b1 = __ldg(reinterpret_cast<const float4*>(p.lnOf + ch + 4));
            auto pk = [&](uint32_t bf, float ga, float gb, float ba, float bb) -> uint32_t {
              const half2 hh = __floats2half2_rn(fmaf(fmaf(bflo(bf), rstd, nmr), ga, ba),
                                                 fmaf(fmaf(bfhi(bf), rstd, nmr), gb, bb));
              return *reinterpret_cast<const uint32_t*>(&hh);
            };
            h0 = pk(raw[sl].x, g0.x, g0.y, b0.x, b0.y);
            h1 = pk(raw[sl].y, g0.z, g0.w, b0.z, b0.w);
            h2 = pk(raw[sl].z, g1.x, g1.y, b1.x, b1.y);
            h3 = pk(raw[sl].w, g1.z, g1.w, b1.z, b1.w);
          }
          const uint32_t dst = (SPLIT_K && sl >= 4)
              ? (base1 + (uint32_t)((sl - 4) * 16384) + rowOff)
              : (base0 + (uint32_t)(sl * 16384) + rowOff);
          asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" :: "r"(dst), "r"(h0), "r"(h1), "r"(h2), "r"(h3) : "memory");
        }
      }
      return;
    }
#pragma unroll 1
    for (int r4 = 0; r4 < 16; r4 += 4) {
      const int rr = 16 * warp + r4 + rowInW;
      const int srow = wg * 64 + rr;
      const long long qq = (long long)row0 + rr;
      const unsigned u = (unsigned)qq, qi = u / (unsigned)p.np, qj = u - qi * (unsigned)p.np;
      const bool ok = qq < p.pp && qi < (unsigned)p.n && qj < (unsigned)p.n;
      const size_t src = p.T ? ((size_t)qj * p.n + qi) : ((size_t)qi * p.n + qj);
      const __nv_bfloat16* rp = p.pair + src * C;
      uint4 raw[KS];
#pragma unroll
      for (int sl = 0; sl < KS; ++sl) {
        raw[sl] = ok ? __ldg(reinterpret_cast<const uint4*>(rp + sl * 64 + (sub << 3))) : make_uint4(0u, 0u, 0u, 0u);
      }
      float sm1 = 0.f, ss = 0.f;
#pragma unroll
      for (int sl = 0; sl < KS; ++sl) {
        const uint32_t w[4] = {raw[sl].x, raw[sl].y, raw[sl].z, raw[sl].w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float v0 = bflo(w[k]), v1 = bfhi(w[k]);
          sm1 += v0 + v1;
          ss = fmaf(v0, v0, fmaf(v1, v1, ss));
        }
      }
#pragma unroll
      for (int o = 4; o; o >>= 1) {
        sm1 += __shfl_xor_sync(0xffffffffu, sm1, o);
        ss  += __shfl_xor_sync(0xffffffffu, ss, o);
      }
      const float mean = sm1 * (1.f / (float)C);
      const float rstd = ok ? rsqrtf(fmaxf(ss * (1.f / (float)C) - mean * mean, 0.f) + 1e-5f) : 0.f;
      const float nmr = -mean * rstd;
      const uint32_t rowOff = (uint32_t)srow * 128u + (((uint32_t)sub ^ ((uint32_t)srow & 7u)) << 4);
#pragma unroll
      for (int sl = 0; sl < KS; ++sl) {
        uint32_t h0 = 0u, h1 = 0u, h2 = 0u, h3 = 0u;
        if (ok) {
          const int ch = sl * 64 + (sub << 3);
          const float4 g0 = __ldg(reinterpret_cast<const float4*>(p.lnSc + ch));
          const float4 g1 = __ldg(reinterpret_cast<const float4*>(p.lnSc + ch + 4));
          const float4 b0 = __ldg(reinterpret_cast<const float4*>(p.lnOf + ch));
          const float4 b1 = __ldg(reinterpret_cast<const float4*>(p.lnOf + ch + 4));
          auto pk = [&](uint32_t bf, float ga, float gb, float ba, float bb) -> uint32_t {
            const half2 hh = __floats2half2_rn(fmaf(fmaf(bflo(bf), rstd, nmr), ga, ba),
                                               fmaf(fmaf(bfhi(bf), rstd, nmr), gb, bb));
            return *reinterpret_cast<const uint32_t*>(&hh);
          };
          h0 = pk(raw[sl].x, g0.x, g0.y, b0.x, b0.y);
          h1 = pk(raw[sl].y, g0.z, g0.w, b0.z, b0.w);
          h2 = pk(raw[sl].z, g1.x, g1.y, b1.x, b1.y);
          h3 = pk(raw[sl].w, g1.z, g1.w, b1.z, b1.w);
        }
        const uint32_t dst = (SPLIT_K && sl >= 4)
            ? (base1 + (uint32_t)((sl - 4) * 16384) + rowOff)
            : (base0 + (uint32_t)(sl * 16384) + rowOff);
        asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" :: "r"(dst), "r"(h0), "r"(h1), "r"(h2), "r"(h3) : "memory");
      }
    }
  };
  auto arriveEmpty = [&](int s) {
    if (wt == 0) {
      barArrive(empty + s);
      if constexpr (CL2) barArriveRemote16(empty + s, peer);
    }
  };
  int ordStep = 0;
  for (int it = 0; it < count; ++it) {
    const int seq = it * SLOTS_PER_IT;
    const int rt = CL2 ? ((clId + it * clStride) * 2 + (int)rank) : (clId + it * clStride);
    const int row0 = rt * 128 + wg * 64;
    auto maskAt = [&](int q) {
      int i = q / p.np, j = q - i * p.np;
      return i < p.n && j < p.n ? (p.mask ? __ldg(p.mask + (p.T ? ((size_t)j * p.n + i) : ((size_t)i * p.n + j))) : 1.f) : 0.f;
    };
    const float m0 = maskAt(row0 + warp * 16 + (lane >> 2));
    const float m1 = maskAt(row0 + warp * 16 + (lane >> 2) + 8);
    uint32_t peak[2] = {0u, 0u};   // (the largest half sums of these rows, over all panels)
    uint32_t a[K16][4];
    const int row = wg * 64 + 16 * warp + (lane & 15);
    if constexpr (!SPLIT_K) {
      const int s0 = seq % NSLOT;
      barWait(full + s0, (seq / NSLOT) & 1);
      lnToSmem(row0, s0, s0);
      barSync(1 + wg);
#pragma unroll
      for (int k = 0; k < K16; ++k) {
        const uint32_t chunk = 2 * (k & 3) + (lane >> 4);
        const uint32_t addr = su(smem) + (uint32_t)(s0 * SLOT + (k >> 2) * 16384) + row * 128 + ((chunk ^ (row & 7)) << 4);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(a[k][0]), "=r"(a[k][1]), "=r"(a[k][2]), "=r"(a[k][3]) : "r"(addr) : "memory");
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      barSync(1 + wg);
      arriveEmpty(s0);
#pragma unroll 1
      for (int tt = 0; tt < NTL; ++tt) {
        const int t = tt < LIVE ? tt : tt + p.idle;
        const int idx = seq + 1 + tt, s = idx % NSLOT;
        if constexpr (ORD) { barWait(order + wg, ordStep & 1); }
        barWait(full + s, (idx / NSLOT) & 1);
        if constexpr (HACC) {
          uint32_t accH[32];
#pragma unroll
          for (int k = 0; k < K16; ++k) { fenceR4(a[k]); }
          wgFence();
          product16H<0, 0, K16>(accH, a, desc(su(smem) + (uint32_t)(s * SLOT)), std::make_integer_sequence<int, K16>{});
          wgCommit();
          wgWait0();
          fenceH32(accH);
#pragma unroll
          for (int k = 0; k < K16; ++k) { fenceR4(a[k]); }
          arriveEmpty(s);
          if constexpr (ORD) { if (wt == 0) barArrive(order + (1 - wg)); ++ordStep; }
          if (row0 < (int)p.pp) store16H<C>(p, accH, m0, m1, row0, t, wg, su(smem) + (uint32_t)(NSLOT * SLOT), peak);
        } else {
          float acc[64];
#pragma unroll
          for (int k = 0; k < K16; ++k) { fenceR4(a[k]); }
          wgFence();
          product16<0, 0, K16>(acc, a, desc(su(smem) + (uint32_t)(s * SLOT)), std::make_integer_sequence<int, K16>{});
          wgCommit();
          wgWait0();
          fenceF(acc);
#pragma unroll
          for (int k = 0; k < K16; ++k) { fenceR4(a[k]); }
          arriveEmpty(s);
          if constexpr (ORD) { if (wt == 0) barArrive(order + (1 - wg)); ++ordStep; }
          if (row0 < (int)p.pp) store16<C>(p, acc, m0, m1, row0, t, wg, su(smem) + (uint32_t)(NSLOT * SLOT));
        }
      }
    } else {
      constexpr int K0 = 16, K1 = K16 - 16;
      const int s0 = seq % NSLOT, s1 = (seq + 1) % NSLOT;
      barWait(full + s0, (seq / NSLOT) & 1);
      barWait(full + s1, ((seq + 1) / NSLOT) & 1);
      lnToSmem(row0, s0, s1);
      barSync(1 + wg);
#pragma unroll
      for (int k = 0; k < K0; ++k) {
        const uint32_t chunk = 2 * (k & 3) + (lane >> 4);
        const uint32_t addr = su(smem) + (uint32_t)(s0 * SLOT + (k >> 2) * 16384) + row * 128 + ((chunk ^ (row & 7)) << 4);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(a[k][0]), "=r"(a[k][1]), "=r"(a[k][2]), "=r"(a[k][3]) : "r"(addr) : "memory");
      }
#pragma unroll
      for (int k = 0; k < K1; ++k) {
        const uint32_t chunk = 2 * (k & 3) + (lane >> 4);
        const uint32_t addr = su(smem) + (uint32_t)(s1 * SLOT + (k >> 2) * 16384) + row * 128 + ((chunk ^ (row & 7)) << 4);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(a[K0 + k][0]), "=r"(a[K0 + k][1]), "=r"(a[K0 + k][2]), "=r"(a[K0 + k][3]) : "r"(addr) : "memory");
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      barSync(1 + wg);
      arriveEmpty(s0); arriveEmpty(s1);
#pragma unroll 1
      for (int tt = 0; tt < NTL; ++tt) {
        const int t = tt < LIVE ? tt : tt + p.idle;
        const int idx0 = seq + 2 + 2 * tt, k0s = idx0 % NSLOT;
        const int idx1 = idx0 + 1,        k1s = idx1 % NSLOT;
#if LF_TINW90_F16_C512 || LF_TINW16_PP448
        if constexpr (((LF_TINW90_F16_C512 && C == 512) || (LF_TINW16_PP448 && C == 448)) && HACC) {
          uint32_t accH[32];
          if constexpr (ORD) { barWait(order + wg, ordStep & 1); }
          barWait(full + k0s, (idx0 / NSLOT) & 1);
#pragma unroll
          for (int k = 0; k < K0; ++k) { fenceR4(a[k]); }
          wgFence();
          product16H<0, 0, K16>(accH, a, desc(su(smem) + (uint32_t)(k0s * SLOT)), std::make_integer_sequence<int, K0>{});
          wgCommit();
          barWait(full + k1s, (idx1 / NSLOT) & 1);
#pragma unroll
          for (int k = 0; k < K1; ++k) { fenceR4(a[K0 + k]); }
          wgFence();
          product16H<1, K0, K16>(accH, a, desc(su(smem) + (uint32_t)(k1s * SLOT)), std::make_integer_sequence<int, K1>{});
          wgCommit();
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          arriveEmpty(k0s);
          wgWait0();
          fenceH32(accH);
#pragma unroll
          for (int k = 0; k < K16; ++k) { fenceR4(a[k]); }
          arriveEmpty(k1s);
          if constexpr (ORD) { if (wt == 0) barArrive(order + (1 - wg)); ++ordStep; }
          if (row0 < (int)p.pp) store16H<C>(p, accH, m0, m1, row0, t, wg, su(smem) + (uint32_t)(NSLOT * SLOT), peak);
          continue;
        }
#endif
        float acc[64];
        if constexpr (ORD) { barWait(order + wg, ordStep & 1); }
        barWait(full + k0s, (idx0 / NSLOT) & 1);
#pragma unroll
        for (int k = 0; k < K0; ++k) { fenceR4(a[k]); }
        wgFence();
        product16<0, 0, K16>(acc, a, desc(su(smem) + (uint32_t)(k0s * SLOT)), std::make_integer_sequence<int, K0>{});
        wgCommit();
        barWait(full + k1s, (idx1 / NSLOT) & 1);
#pragma unroll
        for (int k = 0; k < K1; ++k) { fenceR4(a[K0 + k]); }
        wgFence();
        product16<1, K0, K16>(acc, a, desc(su(smem) + (uint32_t)(k1s * SLOT)), std::make_integer_sequence<int, K1>{});
        wgCommit();
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        arriveEmpty(k0s);
        wgWait0();
        fenceF(acc);
#pragma unroll
        for (int k = 0; k < K16; ++k) { fenceR4(a[k]); }
        arriveEmpty(k1s);
        if constexpr (ORD) { if (wt == 0) barArrive(order + (1 - wg)); ++ordStep; }
        if (row0 < (int)p.pp) store16<C>(p, acc, m0, m1, row0, t, wg, su(smem) + (uint32_t)(NSLOT * SLOT));
      }
    }
    if constexpr (HACC) { if (row0 < (int)p.pp) reportRows16H(p, peak, row0); }
  }
  if (wt == 0) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
  if constexpr (CL2) {
    asm volatile("barrier.cluster.arrive.release.aligned;\n barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  }
#endif
}
#else
;
#endif

inline bool enabled16() {
  static const bool on = hopperKernels() && !fp8Asked90();
  return on;
}

template <int C>
inline void run16(const half* x, const half* w, const float* mask, void* a, void* b, half* t2, int n, int np, bool tr = false,
                  const __nv_bfloat16* pairBf = nullptr, const float* lnSc = nullptr, const float* lnOf = nullptr, int live = C, bool t2b = false,
                  unsigned* pvOvf = nullptr) {
#if LF_TINW90_F16_C512
  static_assert(C == 320 || C == 384 || C == 448 || C == 512, "tinw90::run16 supports C=320/384/448/512");
#else
  static_assert(C == 320 || C == 384 || C == 448, "tinw90::run16 supports C=320/384/448");
#endif
  using L = Lay16<C>;
  const size_t pp = (size_t)np * np;
  PlaneParams d{};
  auto input = [](const half* ptr, size_t rows) {
    return tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptr, {(uint64_t)C, rows, 1}, {(uint64_t)C * 2, rows * C * 2},
                      {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  };
  auto plane = [&](void* dst) {
    return tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, dst, {pp, (uint64_t)C, 1}, {pp * 2, pp * C * 2},
                      {64, 32, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  };
  if (x) d.mx = input(x, pp);
  d.mw = input(w, (size_t)L::NT * 128);
  d.ma = plane(a); d.mb = plane(b);
  d.pvOvf = pvOvf;
  d.pair = pairBf; d.lnSc = lnSc; d.lnOf = lnOf; d.idle = (C - live) / 32;
  d.mask = mask; d.t2 = t2; d.n = n; d.np = np; d.pp = pp; d.T = tr; d.rowTiles = (int)((pp + 127) / 128); d.t2b = t2b;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  if (pairBf) {
#ifndef LF_TINW_PP_MOL1
#define LF_TINW_PP_MOL1 1
#endif
    const bool hacc = pvOvf != nullptr;
    constexpr bool pp448 = (LF_TINW16_PP448 != 0) && (C == 448);
    constexpr bool pp512 = (LF_TINW90_F16_C512 != 0) && (C == 512);
    constexpr bool usePP = ((LF_TINW_PP_MOL1 != 0) ? (C == 320 || C == 384) : (C == 384)) || pp512 || pp448;
    constexpr bool useCl2 = (C == 384) || pp512 || pp448;
    auto cl2OkFn = []() {
      static LF_TLS int ok = -1;
      if (ok < 0) { int dev = 0, cl = 0; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&cl, cudaDevAttrClusterLaunch, dev)); ok = cl ? 1 : 0; }
      return ok == 1;
    };
    if constexpr (usePP) {
      using LP = Lay16PP<C>;
      if constexpr (useCl2) {
        if (hacc && cl2OkFn()) {
          const int clTiles = (d.rowTiles + 1) / 2;
          const unsigned grid = (unsigned)std::min(clTiles * 2, sms & ~1);
          cudaLaunchConfig_t cfg{};
          cfg.gridDim = dim3(grid); cfg.blockDim = dim3(384);
          cfg.dynamicSmemBytes = LP::SMEM; cfg.stream = STREAM;
          cudaLaunchAttribute attr[1]{};
          attr[0].id = cudaLaunchAttributeClusterDimension;
          attr[0].val.clusterDim.x = 2; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
          cfg.attrs = attr; cfg.numAttrs = 1;
          static LF_TLS bool a2 = false;
          if (!a2) { smemAttrNamed((tinw90F16PPK<C, true, true, false>), LP::SMEM, "tinw90F16PPK_H_CL2"); a2 = true; }
          CK(cudaLaunchKernelEx(&cfg, (tinw90F16PPK<C, true, true, false>), d));
          return;
        }
      }
      if constexpr (pp512 || pp448) {
        if (!hacc && cl2OkFn()) {
          const int clTiles = (d.rowTiles + 1) / 2;
          const unsigned grid = (unsigned)std::min(clTiles * 2, sms & ~1);
          cudaLaunchConfig_t cfg{};
          cfg.gridDim = dim3(grid); cfg.blockDim = dim3(384);
          cfg.dynamicSmemBytes = LP::SMEM; cfg.stream = STREAM;
          cudaLaunchAttribute attr[1]{};
          attr[0].id = cudaLaunchAttributeClusterDimension;
          attr[0].val.clusterDim.x = 2; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
          cfg.attrs = attr; cfg.numAttrs = 1;
          static LF_TLS bool a512 = false;
          if (!a512) { smemAttrNamed((tinw90F16PPK<C, false, true, true>), LP::SMEM, "tinw90F16PPK_CL2_ORD"); a512 = true; }
          CK(cudaLaunchKernelEx(&cfg, (tinw90F16PPK<C, false, true, true>), d));
        } else if (hacc) {
          static LF_TLS bool attrPPH = false;
          if (!attrPPH) { smemAttrNamed((tinw90F16PPK<C, true, false, true>), LP::SMEM, "tinw90F16PPK_H"); attrPPH = true; }
          tinw90F16PPK<C, true, false, true><<<std::min(d.rowTiles, sms), 384, LP::SMEM, STREAM>>>(d);
        } else {
          static LF_TLS bool attrPP = false;
          if (!attrPP) { smemAttrNamed((tinw90F16PPK<C, false, false, true>), LP::SMEM, "tinw90F16PPK"); attrPP = true; }
          tinw90F16PPK<C, false, false, true><<<std::min(d.rowTiles, sms), 384, LP::SMEM, STREAM>>>(d);
        }
      } else if (hacc) {
        static LF_TLS bool attrPPH = false;
        if (!attrPPH) { smemAttrNamed((tinw90F16PPK<C, true, false, true>), LP::SMEM, "tinw90F16PPK_H"); attrPPH = true; }
        tinw90F16PPK<C, true, false, true><<<std::min(d.rowTiles, sms), 384, LP::SMEM, STREAM>>>(d);
      } else {
        static LF_TLS bool attrPP = false;
        if (!attrPP) { smemAttrNamed((tinw90F16PPK<C, false, false, true>), LP::SMEM, "tinw90F16PPK"); attrPP = true; }
        tinw90F16PPK<C, false, false, true><<<std::min(d.rowTiles, sms), 384, LP::SMEM, STREAM>>>(d);
      }
    } else {
      if (hacc) {
        static LF_TLS bool attrLnH = false;
        if (!attrLnH) { smemAttrNamed((tinw90F16K<C, true, true>), L::SMEM, "tinw90F16K_LN_H"); attrLnH = true; }
        tinw90F16K<C, true, true><<<std::min(d.rowTiles, sms), 384, L::SMEM, STREAM>>>(d);
      } else {
        static LF_TLS bool attrLn = false;
        if (!attrLn) { smemAttrNamed((tinw90F16K<C, true, false>), L::SMEM, "tinw90F16K_LN"); attrLn = true; }
        tinw90F16K<C, true, false><<<std::min(d.rowTiles, sms), 384, L::SMEM, STREAM>>>(d);
      }
    }
  } else {
    static LF_TLS bool attr = false;
    if (!attr) { smemAttrNamed((tinw90F16K<C, false>), L::SMEM, "tinw90F16K"); attr = true; }
    tinw90F16K<C, false><<<std::min(d.rowTiles, sms), 384, L::SMEM, STREAM>>>(d);
  }
}

template <int C, bool E8 = false, class P = Params, bool FUSE_LN = false>
__global__ void __launch_bounds__(256, 1) tinw90RK(const __grid_constant__ P p)
#if LF_OWN(5)
{
#if LF_GIN90
  using namespace tr90;
  using LY = LayR<C>;
  constexpr bool DIRECT = std::is_same_v<P, PlaneParams>;
  constexpr int NSL64 = C / 64;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  const int tid = threadIdx.x, wg = tid >> 7, wt = tid & 127, warp = wt >> 5, lane = tid & 31, g = lane >> 2, q4 = lane & 3;
  uint8_t* sA = smem + LY::A_O + wg * LY::A_B;
  uint16_t* sOa = reinterpret_cast<uint16_t*>(smem + LY::OUT_O + wg * LY::OUT_B);
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + LY::BAR_O + (DIRECT ? 2 * LY::OUT_B : 0));
  uint64_t* wFull = bars;            // [2]: a weight stage landed
  uint64_t* d0 = bars + 2;           // [2]: the first warpgroup's products on the stage are out
  uint64_t* aFull = bars + 4 + wg;   // this warpgroup's row tile landed
  const int G = (int)gridDim.x, me = (int)blockIdx.x;
  // row tiles me + G (2 it + wg): the first warpgroup's count, and this one's
  const int nIt0 = (p.rowTiles - me + 2 * G - 1) / (2 * G);
  const int nIt1 = p.rowTiles > me + G ? (p.rowTiles - me - G + 2 * G - 1) / (2 * G) : 0;
  const int nItMe = wg == 0 ? nIt0 : nIt1;
  const int L = nIt0 * LY::NT;       // weight loads this block makes
  const float inv = 1.f / (16.f * scaleOf(p.mxBits));
  if (tid == 0) {
    for (int s = 0; s < 6; ++s) barInit(bars + s, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  auto issueW = [&](int w) {         // weight load w (tile w % NT) into stage w % 2
    const int st = w & 1, t = w % LY::NT;
    barExpect(wFull + st, LY::W_B);
#pragma unroll
    for (int s = 0; s < LY::KC; ++s) tma3(su(smem) + st * LY::W_B + s * 16384, &p.mw, wFull + st, 128 * s, t * 128);
  };
  auto issueA = [&](int it) {
    if constexpr (!FUSE_LN) {
      barExpect(aFull, LY::A_B);
#pragma unroll
      for (int s = 0; s < LY::KC; ++s) tma3(su(sA) + s * 8192, &p.mx, aFull, 128 * s, (me + G * (2 * it + wg)) * 64);
    }
  };
  if (tid == 0) { for (int w = 0; w < 2 && w < L; ++w) issueW(w); }
  if constexpr (!FUSE_LN) { if (wt == 0 && nItMe > 0) issueA(0); }
  for (int it = 0; it < nIt0; ++it) {
    const bool mine = it < nItMe;                    // (the second warpgroup may have one row tile fewer)
    const bool both = it < nIt1;                     // the second warpgroup has a row tile this round
    const long long row0 = (long long)(me + G * (2 * it + wg)) * 64;
    const long long qa = row0 + 16 * warp + g, qb = qa + 8;
    float m0 = 0.f, m1 = 0.f;
    if (mine) {
      if (qa < p.pp) { const unsigned u = (unsigned)qa, i = u / (unsigned)p.np, j = u - i * (unsigned)p.np;
        if (i < (unsigned)p.n && j < (unsigned)p.n) m0 = p.mask ? __ldg(p.mask + (p.T ? ((size_t)j * p.n + i) : ((size_t)i * p.n + j))) : 1.f; }
      if (qb < p.pp) { const unsigned u = (unsigned)qb, i = u / (unsigned)p.np, j = u - i * (unsigned)p.np;
        if (i < (unsigned)p.n && j < (unsigned)p.n) m1 = p.mask ? __ldg(p.mask + (p.T ? ((size_t)j * p.n + i) : ((size_t)i * p.n + j))) : 1.f; }
      if constexpr (FUSE_LN) {
        // 8 lanes per row x 4 rows per warp (32 concurrent LDG.128 streams per CTA!), 1x STS.64 per 64-col slab.
        auto bflo = [](uint32_t u) { return __uint_as_float((u & 0xffffu) << 16); };
        auto bfhi = [](uint32_t u) { return __uint_as_float(u & 0xffff0000u); };
        const uint32_t sA_u = su(sA);
        const int rowInW = lane >> 3, sub = lane & 7;
#pragma unroll 1
        for (int r4 = 0; r4 < 16; r4 += 4) {
          const uint32_t trow = (uint32_t)(16 * warp + r4 + rowInW);
          const long long qq = row0 + (long long)trow;
          const unsigned u = (unsigned)qq, qi = u / (unsigned)p.np, qj = u - qi * (unsigned)p.np;
          const bool ok = qq < p.pp && qi < (unsigned)p.n && qj < (unsigned)p.n;
          const size_t src = p.T ? ((size_t)qj * p.n + qi) : ((size_t)qi * p.n + qj);
          const __nv_bfloat16* rp = p.pair + src * C;
          uint4 raw[NSL64];
#pragma unroll
          for (int sl = 0; sl < NSL64; ++sl) {
            raw[sl] = ok ? __ldg(reinterpret_cast<const uint4*>(rp + sl * 64 + (sub << 3))) : make_uint4(0u, 0u, 0u, 0u);
          }
          float sm1 = 0.f, ss = 0.f;
#pragma unroll
          for (int sl = 0; sl < NSL64; ++sl) {
            const uint32_t w[4] = {raw[sl].x, raw[sl].y, raw[sl].z, raw[sl].w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              const float v0 = bflo(w[k]), v1 = bfhi(w[k]);
              sm1 += v0 + v1;
              ss = fmaf(v0, v0, fmaf(v1, v1, ss));
            }
          }
#pragma unroll
          for (int o = 4; o; o >>= 1) {
            sm1 += __shfl_xor_sync(0xffffffffu, sm1, o);
            ss  += __shfl_xor_sync(0xffffffffu, ss, o);
          }
          const float mean = sm1 * (1.f / (float)C);
          const float rstd = ok ? rsqrtf(fmaxf(ss * (1.f / (float)C) - mean * mean, 0.f) + 1e-5f) : 0.f;
          const float nmr = -mean * rstd;
#pragma unroll
          for (int sl = 0; sl < NSL64; ++sl) {
            const uint32_t s128 = (uint32_t)(sl >> 1), h64 = (uint32_t)(sl & 1);
            const uint32_t cb = h64 * 64u + (uint32_t)(sub << 3);
            const uint32_t off = trow * 128u + (((cb & ~15u) ^ ((trow & 7u) << 4)) | (cb & 8u));
            uint32_t q0 = 0u, q1 = 0u;
            if (ok) {
              const int ch = sl * 64 + (sub << 3);
              const float4 g0 = __ldg(reinterpret_cast<const float4*>(p.lnSc + ch));
              const float4 g1 = __ldg(reinterpret_cast<const float4*>(p.lnSc + ch + 4));
              const float4 b0 = __ldg(reinterpret_cast<const float4*>(p.lnOf + ch));
              const float4 b1 = __ldg(reinterpret_cast<const float4*>(p.lnOf + ch + 4));
              auto q2 = [&](uint32_t bf, float ga, float gb, float ba, float bb) -> uint32_t {
                return e8x2(fmaf(fmaf(bflo(bf), rstd, nmr), ga, ba) * 16.f,
                            fmaf(fmaf(bfhi(bf), rstd, nmr), gb, bb) * 16.f);
              };
              q0 = q2(raw[sl].x, g0.x, g0.y, b0.x, b0.y) | (q2(raw[sl].y, g0.z, g0.w, b0.z, b0.w) << 16);
              q1 = q2(raw[sl].z, g1.x, g1.y, b1.x, b1.y) | (q2(raw[sl].w, g1.z, g1.w, b1.z, b1.w) << 16);
            }
            asm volatile("st.shared.v2.u32 [%0], {%1,%2};\n" :: "r"(sA_u + s128 * 8192u + off), "r"(q0), "r"(q1) : "memory");
          }
          if constexpr (NSL64 & 1) {
            const uint32_t cb = 64u + (uint32_t)(sub << 3);
            const uint32_t off = trow * 128u + (((cb & ~15u) ^ ((trow & 7u) << 4)) | (cb & 8u));
            asm volatile("st.shared.v2.u32 [%0], {%1,%2};\n" :: "r"(sA_u + (uint32_t)(LY::KC - 1) * 8192u + off), "r"(0u), "r"(0u) : "memory");
          }
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        barSync(1 + wg);
      } else {
        barWait(aFull, it & 1);
      }
    }
    for (int t = 0; t < LY::NT; ++t) {
      const int w = it * LY::NT + t, st = w & 1;
      const uint32_t par = (uint32_t)(w >> 1) & 1u;
      if (wg == 1 && !mine) break;                   // (nothing left for the second warpgroup: the first refills the stages itself)
      barWait(wFull + st, par);
      if (wg == 1) barWait(d0 + st, par);            // after the first warpgroup's products on this stage
      float acc[64];
      wgFence();
      slabs<C, 0>(acc, su(sA), su(smem) + st * LY::W_B);
      wgCommit();
      wgWait0();
      fenceF(acc);
      barSync(1 + wg);
      if (wt == 0) {
        if (wg == 0) {
          if (both) barArrive(d0 + st);              // (only while the second warpgroup waits on it: an arrival with no waiter
                                                     //  would reuse the phase - CZ)
          else if (w + 2 < L) issueW(w + 2);         // (alone on this row-tile pair: refill here)
        } else if (w + 2 < L) issueW(w + 2);         // the stage's last reader refills it
        if (t == LY::NT - 1 && it + 1 < nItMe) issueA(it + 1);
      }
      const bool gateTile = t >= LY::NAB;
      if constexpr (DIRECT) {
        if (!gateTile) {
          // Alternate two 8 KiB buffers per warpgroup. Only the issuer
          // tracks bulk stores. Synchronize before reusing its older slot.
          const uint32_t base = su(smem) + LY::OUT_O + (2 * wg + (t & 1)) * LY::OUT_B;
          if (wt == 0) asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
          barSync(1 + wg);
#pragma unroll
          for (int h = 0; h < 4; ++h) {
            uint32_t r[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              const int j = (h / 2) * 8 + (h % 2) * 2 + i / 2;
              const int u = 4 * j + (i & 1) * 2;
              const float m = i & 1 ? m1 : m0;
              r[i] = packB2(acc[u] * inv * sigmH(acc[u+16] * inv) * m,
                            acc[u+1] * inv * sigmH(acc[u+17] * inv) * m);
            }
            // stmatrix.trans sends alternating columns to the two planes.
            // Each group of eight lanes addresses one 8x8 matrix.
            const int ch = 8 * h + (lane >> 4) * 4 + ((lane & 7) >> 1);
            const uint32_t dst = base + (lane & 1) * 4096 + swz(ch, 32 * warp + (lane & 8) * 2);
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n"
                         :: "r"(dst), "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
          }
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          barSync(1 + wg);
          if (wt == 0) {
            auto store = [&](const CUtensorMap* map, uint32_t src) {
              asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, 0}], [%1];\n"
                           :: "l"(map), "r"(src), "r"((int)row0), "r"(t * 32) : "memory");
            };
            store(&p.ma, base); store(&p.mb, base + 4096);
            asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
          }
        } else {
          const int c0 = (t - LY::NAB) * 128 + 8 * q4;
          auto rowOf = [&](long long qq) -> size_t {
            if (!p.T) return (size_t)qq;
            const unsigned u = (unsigned)qq, iq = u / (unsigned)p.np;
            return (size_t)(u - iq * (unsigned)p.np) * (unsigned)p.np + iq;
          };
          const size_t ra = rowOf(qa), rb = rowOf(qb);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            uint4 va, vb;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              const int u = 16 * j + 4 * i;
              reinterpret_cast<half2*>(&va)[i] = __floats2half2_rn(acc[u] * inv, acc[u+1] * inv);
              reinterpret_cast<half2*>(&vb)[i] = __floats2half2_rn(acc[u+2] * inv, acc[u+3] * inv);
            }
            if (c0 + j * 32 < C) {
              if (qa < p.pp) *reinterpret_cast<uint4*>(p.t2 + ra * C + c0 + j * 32) = va;
              if (qb < p.pp) *reinterpret_cast<uint4*>(p.t2 + rb * C + c0 + j * 32) = vb;
            }
          }
        }
      } else if (!gateTile) {
        const int r0 = 16 * warp + g;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int jj = h * 8 + j, ch = h * 16 + j * 4 + q4;
            const float ga0 = sigmH(acc[4 * (jj + 4)] * inv), gb0 = sigmH(acc[4 * (jj + 4) + 1] * inv);
            const float ga1 = sigmH(acc[4 * (jj + 4) + 2] * inv), gb1 = sigmH(acc[4 * (jj + 4) + 3] * inv);
            if constexpr (E8) {
              const uint32_t e0 = e8x2(acc[4 * jj] * inv * ga0 * m0, acc[4 * jj + 1] * inv * gb0 * m0);
              const uint32_t e1 = e8x2(acc[4 * jj + 2] * inv * ga1 * m1, acc[4 * jj + 3] * inv * gb1 * m1);
              reinterpret_cast<uint32_t*>(sOa)[ch * 32 + 8 * warp + g] = e0 | (e1 << 16);
            } else {
              const uint32_t x0 = packB2(acc[4 * jj] * inv * ga0 * m0, acc[4 * jj + 1] * inv * gb0 * m0);
              const uint32_t x1 = packB2(acc[4 * jj + 2] * inv * ga1 * m1, acc[4 * jj + 3] * inv * gb1 * m1);
              if constexpr (C == 512) {
                uint32_t* ab = reinterpret_cast<uint32_t*>(sOa) + ch * 64;
                ab[r0 ^ (q4 * 8)] = x0;
                ab[(r0 + 8) ^ (q4 * 8)] = x1;
              } else {
                uint16_t* sOb = sOa + 32 * 64;
                sOa[ch * 64 + r0] = (uint16_t)x0; sOb[ch * 64 + r0] = (uint16_t)(x0 >> 16);
                sOa[ch * 64 + r0 + 8] = (uint16_t)x1; sOb[ch * 64 + r0 + 8] = (uint16_t)(x1 >> 16);
              }
            }
          }
        }
        barSync(1 + wg);
        if constexpr (E8) {
          const int ch = wt >> 2, w16 = wt & 3;
          const long long qq = row0 + w16 * 16;
          const uint4 lo = *reinterpret_cast<const uint4*>(reinterpret_cast<const uint32_t*>(sOa) + ch * 32 + 8 * w16);
          const uint4 hi = *reinterpret_cast<const uint4*>(reinterpret_cast<const uint32_t*>(sOa) + ch * 32 + 8 * w16 + 4);
          auto pick = [](const uint4& v, int sh) { return ((v.x >> sh) & 0xffu) | (((v.y >> sh) & 0xffu) << 8) | (((v.z >> sh) & 0xffu) << 16) | (((v.w >> sh) & 0xffu) << 24); };
          if (qq < p.cs) {
            const size_t at = (size_t)(t * 32 + ch) * (size_t)p.cs + (size_t)qq;
            *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.a) + at) = make_uint4(pick(lo, 0), pick(hi, 0), pick(lo, 16), pick(hi, 16));
            *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.b) + at) = make_uint4(pick(lo, 8), pick(hi, 8), pick(lo, 24), pick(hi, 24));
          }
        } else {
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int idx = wt + 128 * i, ch = idx >> 3, piece = idx & 7;
            const long long qq = row0 + piece * 8;
            if (qq < p.cs) {
              const size_t at = (size_t)(t * 32 + ch) * (size_t)p.cs + (size_t)qq;
              auto va = reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(p.a) + at);
              auto vb = reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(p.b) + at);
              if constexpr (C == 512) {
                const uint4* src = reinterpret_cast<const uint4*>(sOa) + ch * 16 + (piece ^ (ch & 3)) * 2;
                const uint4 l = src[0], h = src[1];
                auto unpack = [&](int sel) {
                  return make_uint4(__byte_perm(l.x, l.y, sel), __byte_perm(l.z, l.w, sel),
                                    __byte_perm(h.x, h.y, sel), __byte_perm(h.z, h.w, sel));
                };
                *va = unpack(0x5410);
                *vb = unpack(0x7632);
              } else {
                *va = *reinterpret_cast<const uint4*>(sOa + ch * 64 + piece * 8);
                *vb = *reinterpret_cast<const uint4*>(sOa + (32 + ch) * 64 + piece * 8);
              }
            }
          }
        }
        barSync(1 + wg);
      } else {
        const int c0 = (t - LY::NAB) * 128 + 2 * q4;
        auto rowOf = [&](long long qq) -> size_t {
          if (!p.T) return (size_t)qq;
          const unsigned u = (unsigned)qq, iq = u / (unsigned)p.np;
          return (size_t)(u - iq * (unsigned)p.np) * (unsigned)p.np + iq;
        };
        const size_t ra = rowOf(qa), rb = rowOf(qb);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          if (c0 + j * 8 < C) {
            if (qa < p.pp) *reinterpret_cast<half2*>(p.t2 + ra * C + c0 + j * 8) = __floats2half2_rn(acc[4 * j] * inv, acc[4 * j + 1] * inv);
            if (qb < p.pp) *reinterpret_cast<half2*>(p.t2 + rb * C + c0 + j * 8) = __floats2half2_rn(acc[4 * j + 2] * inv, acc[4 * j + 3] * inv);
          }
        }
      }
    }
  }
  if constexpr (DIRECT) {
    if (wt == 0) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
  }
#endif
}
#else
;
#endif


#if LF_GIN90
template <int OA, int OB, int SD>
__device__ __forceinline__ void mma256s8(float (&d)[128], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %128, %132;\nadd.u32 lb, %130, %133;\n"
      "mov.b64 da, {la, %129};\nmov.b64 db, {lb, %131};\n"
      "wgmma.mma_async.sync.aligned.m64n256k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
      "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
      "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
      "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,"
      "%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, da, db, 0, 1, 1;\n}\n"
      : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),
        "=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),
        "=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),
        "=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31]),
        "=f"(d[32]),"=f"(d[33]),"=f"(d[34]),"=f"(d[35]),"=f"(d[36]),"=f"(d[37]),"=f"(d[38]),"=f"(d[39]),
        "=f"(d[40]),"=f"(d[41]),"=f"(d[42]),"=f"(d[43]),"=f"(d[44]),"=f"(d[45]),"=f"(d[46]),"=f"(d[47]),
        "=f"(d[48]),"=f"(d[49]),"=f"(d[50]),"=f"(d[51]),"=f"(d[52]),"=f"(d[53]),"=f"(d[54]),"=f"(d[55]),
        "=f"(d[56]),"=f"(d[57]),"=f"(d[58]),"=f"(d[59]),"=f"(d[60]),"=f"(d[61]),"=f"(d[62]),"=f"(d[63]),
        "=f"(d[64]),"=f"(d[65]),"=f"(d[66]),"=f"(d[67]),"=f"(d[68]),"=f"(d[69]),"=f"(d[70]),"=f"(d[71]),
        "=f"(d[72]),"=f"(d[73]),"=f"(d[74]),"=f"(d[75]),"=f"(d[76]),"=f"(d[77]),"=f"(d[78]),"=f"(d[79]),
        "=f"(d[80]),"=f"(d[81]),"=f"(d[82]),"=f"(d[83]),"=f"(d[84]),"=f"(d[85]),"=f"(d[86]),"=f"(d[87]),
        "=f"(d[88]),"=f"(d[89]),"=f"(d[90]),"=f"(d[91]),"=f"(d[92]),"=f"(d[93]),"=f"(d[94]),"=f"(d[95]),
        "=f"(d[96]),"=f"(d[97]),"=f"(d[98]),"=f"(d[99]),"=f"(d[100]),"=f"(d[101]),"=f"(d[102]),"=f"(d[103]),
        "=f"(d[104]),"=f"(d[105]),"=f"(d[106]),"=f"(d[107]),"=f"(d[108]),"=f"(d[109]),"=f"(d[110]),"=f"(d[111]),
        "=f"(d[112]),"=f"(d[113]),"=f"(d[114]),"=f"(d[115]),"=f"(d[116]),"=f"(d[117]),"=f"(d[118]),"=f"(d[119]),
        "=f"(d[120]),"=f"(d[121]),"=f"(d[122]),"=f"(d[123]),"=f"(d[124]),"=f"(d[125]),"=f"(d[126]),"=f"(d[127])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OA >> 4), "n"(OB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %128, %132;\nadd.u32 lb, %130, %133;\n"
      "mov.b64 da, {la, %129};\nmov.b64 db, {lb, %131};\n"
      "wgmma.mma_async.sync.aligned.m64n256k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
      "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
      "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
      "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,"
      "%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, da, db, 1, 1, 1;\n}\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
        "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
        "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
        "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
        "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
        "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
        "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
        "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),
        "+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),
        "+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),
        "+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),
        "+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95]),
        "+f"(d[96]),"+f"(d[97]),"+f"(d[98]),"+f"(d[99]),"+f"(d[100]),"+f"(d[101]),"+f"(d[102]),"+f"(d[103]),
        "+f"(d[104]),"+f"(d[105]),"+f"(d[106]),"+f"(d[107]),"+f"(d[108]),"+f"(d[109]),"+f"(d[110]),"+f"(d[111]),
        "+f"(d[112]),"+f"(d[113]),"+f"(d[114]),"+f"(d[115]),"+f"(d[116]),"+f"(d[117]),"+f"(d[118]),"+f"(d[119]),
        "+f"(d[120]),"+f"(d[121]),"+f"(d[122]),"+f"(d[123]),"+f"(d[124]),"+f"(d[125]),"+f"(d[126]),"+f"(d[127])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OA >> 4), "n"(OB >> 4));
  }
}
template <int FIRST>
__device__ __forceinline__ void chunk256s8(float (&acc)[128], uint64_t da, uint64_t db) {
  const uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32);
  const uint32_t blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
  mma256s8<0,  0,  FIRST ? 0 : 1>(acc, alo, ahi, blo, bhi);
  mma256s8<32, 32, 1>(acc, alo, ahi, blo, bhi);
  mma256s8<64, 64, 1>(acc, alo, ahi, blo, bhi);
  mma256s8<96, 96, 1>(acc, alo, ahi, blo, bhi);
}
// (the K tail of a C % 128 == 64 width - Mol-1's 320 and 448: the chunk's upper 64 channels are zero fill in both
// operands, so their two k32 steps add exact zeros; skipped)
__device__ __forceinline__ void chunk256s8Half(float (&acc)[128], uint64_t da, uint64_t db) {
  const uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32);
  const uint32_t blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
  mma256s8<0,  0,  1>(acc, alo, ahi, blo, bhi);
  mma256s8<32, 32, 1>(acc, alo, ahi, blo, bhi);
}
template <int OA, int OB, int SD>
__device__ __forceinline__ void mma16s8(float (&d)[8], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %8, %12;\nadd.u32 lb, %10, %13;\n"
      "mov.b64 da, {la, %9};\nmov.b64 db, {lb, %11};\n"
      "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7}, da, db, 0, 1, 1;\n}\n"
      : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OA >> 4), "n"(OB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %8, %12;\nadd.u32 lb, %10, %13;\n"
      "mov.b64 da, {la, %9};\nmov.b64 db, {lb, %11};\n"
      "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7}, da, db, 1, 1, 1;\n}\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OA >> 4), "n"(OB >> 4));
  }
}
template <int FIRST>
__device__ __forceinline__ void chunk16s8(float (&acc)[8], uint64_t da, uint64_t db) {
  const uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32);
  const uint32_t blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
  mma16s8<0,  0,  FIRST ? 0 : 1>(acc, alo, ahi, blo, bhi);
  mma16s8<32, 32, 1>(acc, alo, ahi, blo, bhi);
  mma16s8<64, 64, 1>(acc, alo, ahi, blo, bhi);
  mma16s8<96, 96, 1>(acc, alo, ahi, blo, bhi);
}


#ifndef LF_TINW8_STMATRIX
#define LF_TINW8_STMATRIX 1
#endif
#if LF_TINW90_FAST || LF_TINW90_W40K_STM
__device__ __forceinline__ uint64_t tinEvictFirst() {
  uint64_t pol; asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol)); return pol;
}
__device__ __forceinline__ uint64_t tinEvictLast() {
  uint64_t pol; asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol)); return pol;
}
__device__ __forceinline__ uint4 tinLdg128First(const void* ptr) {
  uint4 v; uint64_t pol = tinEvictFirst();
  asm volatile("ld.global.nc.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr), "l"(pol));
  return v;
}
__device__ __forceinline__ void tinStg128First(void* ptr, uint4 v) {
  uint64_t pol = tinEvictFirst();
  asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;\n"
               :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol) : "memory");
}
__device__ __forceinline__ void tinStg64First(void* ptr, uint2 v) {
  uint64_t pol = tinEvictFirst();
  asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;\n"
               :: "l"(ptr), "r"(v.x), "r"(v.y), "l"(pol) : "memory");
}
__device__ __forceinline__ void tinTma3Last(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6;\n"
               :: "r"(dst), "l"(m), "r"(tr90::su(bar)), "r"(c0), "r"(c1), "r"(0), "l"(pol) : "memory");
}
#endif
template <int C, bool T2_E8 = false, bool NO_TRAIL_SYNC = false, bool EVICT_ST = false>
__device__ __forceinline__ void store8_256(const Params& p, const float* acc, float inv, float m0, float m1,
                                           long long row0, int t, int wg, uint16_t* sOa) {
  using namespace tr90;
  constexpr int NAB = C / 32;
  const int wt = threadIdx.x & 127, warp = wt >> 5, lane = wt & 31, g = lane >> 2, q4 = lane & 3;
  if (t < NAB) {
#if LF_TINW8_STMATRIX
    // run() selects PP or Many for mode 3. The non-PP instantiations share
    // this projection layout too. Gate tiles bypass the 4 KiB scratch.
    // Address lane 8*j + 2*q + plane supplies the address for channel 16*h + 4*j + q.
    // Vector v = 2 * channel + plane in warp w's 64-vector slice.
    // Each transposed 8x8 writes all eight 16B bank groups. XOR w into
    // bits 0 and 2 so a load (two channels x four warps, channel parity
    // in bit 1) also hits each group once.
    auto slot = [](int w, int v) { return 64 * w + (v ^ (w & 1) ^ ((w & 2) << 1)); };
    auto* vec = reinterpret_cast<uint4*>(sOa);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint32_t r[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int u = 4 * (h * 8 + j);
        // Pack rows g and g+8 together, A in the low half and B in the high half.
        const uint32_t a = e8x2(acc[u] * inv * sigmH(acc[u+16] * inv) * m0,
                                acc[u+2] * inv * sigmH(acc[u+18] * inv) * m1);
        const uint32_t b = e8x2(acc[u+1] * inv * sigmH(acc[u+17] * inv) * m0,
                                acc[u+3] * inv * sigmH(acc[u+19] * inv) * m1);
        r[j] = a | (b << 16);
      }
      const uint32_t dst = su(vec + slot(warp, h * 32 + lane));
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n"
                   :: "r"(dst), "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
    }
    barSync(1 + wg);
    const int ch = wt >> 2, w16 = wt & 3;
    const long long qq = row0 + w16 * 16;
    auto unpack = [](uint4 v) {
      // (0,8,1,9,...,7,15) -> (0,1,...,15) in each plane.
      return make_uint4(__byte_perm(v.x, v.y, 0x6420), __byte_perm(v.z, v.w, 0x6420),
                        __byte_perm(v.x, v.y, 0x7531), __byte_perm(v.z, v.w, 0x7531));
    };
    if (qq < p.cs) {
      const size_t at = (size_t)(t * 32 + ch) * (size_t)p.cs + (size_t)qq;
      const uint4 va = unpack(vec[slot(w16, 2 * ch)]);
      const uint4 vb = unpack(vec[slot(w16, 2 * ch + 1)]);
#if LF_TINW90_FAST
      if constexpr (EVICT_ST) {
        tinStg128First(reinterpret_cast<uint8_t*>(p.a) + at, va);
        tinStg128First(reinterpret_cast<uint8_t*>(p.b) + at, vb);
      } else
#endif
      {
        *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.a) + at) = va;
        *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.b) + at) = vb;
      }
    }
#else
    const int r0 = 16 * warp + g;
    (void)r0;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int jj = h * 8 + j, ch = h * 16 + j * 4 + q4;
        const float ga0 = sigmH(acc[4 * (jj + 4)] * inv), gb0 = sigmH(acc[4 * (jj + 4) + 1] * inv);
        const float ga1 = sigmH(acc[4 * (jj + 4) + 2] * inv), gb1 = sigmH(acc[4 * (jj + 4) + 3] * inv);
        const uint32_t e0 = e8x2(acc[4 * jj] * inv * ga0 * m0, acc[4 * jj + 1] * inv * gb0 * m0);
        const uint32_t e1 = e8x2(acc[4 * jj + 2] * inv * ga1 * m1, acc[4 * jj + 3] * inv * gb1 * m1);
        reinterpret_cast<uint32_t*>(sOa)[ch * 32 + 8 * warp + g] = e0 | (e1 << 16);
      }
    }
    barSync(1 + wg);
    const int ch = wt >> 2, w16 = wt & 3;
    const long long qq = row0 + w16 * 16;
    const uint4 lo = *reinterpret_cast<const uint4*>(reinterpret_cast<const uint32_t*>(sOa) + ch * 32 + 8 * w16);
    const uint4 hi = *reinterpret_cast<const uint4*>(reinterpret_cast<const uint32_t*>(sOa) + ch * 32 + 8 * w16 + 4);
    auto pick = [](const uint4& v, int sh) { return ((v.x >> sh) & 0xffu) | (((v.y >> sh) & 0xffu) << 8) | (((v.z >> sh) & 0xffu) << 16) | (((v.w >> sh) & 0xffu) << 24); };
    if (qq < p.cs) {
      const size_t at = (size_t)(t * 32 + ch) * (size_t)p.cs + (size_t)qq;
      *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.a) + at) = make_uint4(pick(lo, 0), pick(hi, 0), pick(lo, 16), pick(hi, 16));
      *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.b) + at) = make_uint4(pick(lo, 8), pick(hi, 8), pick(lo, 24), pick(hi, 24));
    }
#endif
    if constexpr (!NO_TRAIL_SYNC) { barSync(1 + wg); }
  } else {
    // vectorGate=true weight order: each lane writes 8 consecutive halfs (uint4 STG.128) for both qa and qb!
    const int c0 = (t - NAB) * 128 + 8 * q4;
    const long long qa = row0 + 16 * warp + g, qb = qa + 8;
    auto rowOf = [&](long long qq) -> size_t {
      if (!p.T) return (size_t)qq;
      const unsigned u = (unsigned)qq, iq = u / (unsigned)p.np;
      return (size_t)(u - iq * (unsigned)p.np) * (unsigned)p.np + iq;
    };
    const size_t ra = rowOf(qa), rb = rowOf(qb);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (c0 + j * 32 < C) {
        if constexpr (T2_E8) {
          const uint32_t e0 = e8x2(acc[16 * j + 0] * inv, acc[16 * j + 1] * inv)
                            | (e8x2(acc[16 * j + 4] * inv, acc[16 * j + 5] * inv) << 16);
          const uint32_t e1 = e8x2(acc[16 * j + 8] * inv, acc[16 * j + 9] * inv)
                            | (e8x2(acc[16 * j + 12] * inv, acc[16 * j + 13] * inv) << 16);
          const uint32_t f0 = e8x2(acc[16 * j + 2] * inv, acc[16 * j + 3] * inv)
                            | (e8x2(acc[16 * j + 6] * inv, acc[16 * j + 7] * inv) << 16);
          const uint32_t f1 = e8x2(acc[16 * j + 10] * inv, acc[16 * j + 11] * inv)
                            | (e8x2(acc[16 * j + 14] * inv, acc[16 * j + 15] * inv) << 16);
          if (qa < p.pp) {
#if LF_TINW90_FAST
            if constexpr (EVICT_ST) { tinStg64First(reinterpret_cast<uint8_t*>(p.t2) + ra * C + c0 + j * 32, make_uint2(e0, e1)); } else
#endif
            { *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(p.t2) + ra * C + c0 + j * 32) = make_uint2(e0, e1); }
          }
          if (qb < p.pp) {
#if LF_TINW90_FAST
            if constexpr (EVICT_ST) { tinStg64First(reinterpret_cast<uint8_t*>(p.t2) + rb * C + c0 + j * 32, make_uint2(f0, f1)); } else
#endif
            { *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(p.t2) + rb * C + c0 + j * 32) = make_uint2(f0, f1); }
          }
        } else {
          uint4 va, vb;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int u = 16 * j + 4 * i;
            reinterpret_cast<half2*>(&va)[i] = __floats2half2_rn(acc[u] * inv, acc[u+1] * inv);
            reinterpret_cast<half2*>(&vb)[i] = __floats2half2_rn(acc[u+2] * inv, acc[u+3] * inv);
          }
          if (qa < p.pp) {
#if LF_TINW90_FAST
            if constexpr (EVICT_ST) { tinStg128First(p.t2 + ra * C + c0 + j * 32, va); } else
#endif
            { *reinterpret_cast<uint4*>(p.t2 + ra * C + c0 + j * 32) = va; }
          }
          if (qb < p.pp) {
#if LF_TINW90_FAST
            if constexpr (EVICT_ST) { tinStg128First(p.t2 + rb * C + c0 + j * 32, vb); } else
#endif
            { *reinterpret_cast<uint4*>(p.t2 + rb * C + c0 + j * 32) = vb; }
          }
        }
      }
    }
  }
}
#endif

template <int C> struct Lay8_256 {
  static constexpr int KC = (C + 127) / 128, NAB = C / 32, NT = NAB + KC, N256 = (NT + 1) / 2;
  static constexpr int W_STG = 4, W_BYTES = 32768;
  static constexpr int A_WG = KC * 8192;
  static constexpr int OUT_WG = LF_TINW90_FAST ? 8192 : 4096;   // 2x 4 KB ping-pong (32 ch x 64 rows x 2 B)
  static constexpr int W_O = 0, A_O = W_STG * W_BYTES, OUT_O = A_O + 2 * A_WG, BAR_O = OUT_O + 2 * OUT_WG;
  static constexpr int LN_O = BAR_O + 256;
  static constexpr int SMEM = LN_O + (LF_TINW90_FAST ? 2 * C * 4 : 0) + 1024;
  static_assert(SMEM <= 232448, "tinw90Fp8K256 shared memory");
};

template <int C, bool T2_E8 = false>
__global__ void __launch_bounds__(384, 1) tinw90Fp8K256(const __grid_constant__ Params p)
#if LF_OWN(2)
{
#if LF_GIN90
  using namespace tr90;
  using L = Lay8_256<C>;
  constexpr int KC = L::KC, NT = L::NT, N256 = L::N256, W_STG = L::W_STG, NSL64 = C / 64;
  const int idle2 = p.idle / 2, NL = N256 - idle2, LIVE = C / 64 - idle2;      // (the pairs of weight tiles read, and those of them that are planes)
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint8_t* sW  = smem + L::W_O;
  uint8_t* sA0 = smem + L::A_O;
  uint16_t* sO0 = reinterpret_cast<uint16_t*>(smem + L::OUT_O);
  uint64_t* wFull  = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t* wEmpty = wFull + W_STG;
  const int tid = threadIdx.x, group = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int rowTiles128 = (p.rowTiles + 1) / 2;
  const int count = (rowTiles128 - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
  if (tid == 0) {
    for (int s = 0; s < W_STG; ++s) { barInit(wFull + s, 1); barInit(wEmpty + s, 8); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if (group == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (tid == 0) {
      int wIdx = 0;
      for (int it = 0; it < count; ++it) {
        for (int pp = 0; pp < NL; ++pp) {
          const int pt = pp < LIVE ? pp : pp + idle2;
#pragma unroll
          for (int ks = 0; ks < KC; ++ks) {
            const int st = wIdx % W_STG, cyc = wIdx / W_STG;
            if (cyc > 0) barWait(wEmpty + st, (cyc - 1) & 1);
            const uint32_t dst = su(sW) + (uint32_t)(st * L::W_BYTES);
            barExpect(wFull + st, (uint32_t)L::W_BYTES);
            tma3(dst,          &p.mw, wFull + st, ks * 128, pt * 256);
            tma3(dst + 16384u, &p.mw, wFull + st, ks * 128, pt * 256 + 128);
            ++wIdx;
          }
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
  const int wg = group - 1, wt = tid & 127, warp = wt >> 5, lane = wt & 31, g = lane >> 2;
  const uint32_t sA_u = su(sA0 + wg * L::A_WG);
  const uint32_t sW_u = su(sW);
  uint16_t* sOa = reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(sO0) + wg * L::OUT_WG);
  const float inv = 1.f / (16.f * scaleOf(p.mxBits));
  const int rowInW = lane >> 3, sub = lane & 7;
  auto bflo = [](uint32_t u) { return __uint_as_float((u & 0xffffu) << 16); };
  auto bfhi = [](uint32_t u) { return __uint_as_float(u & 0xffff0000u); };

  int wIdx = 0;
  for (int it = 0; it < count; ++it) {
    const long long row0 = (long long)(((int)blockIdx.x + it * (int)gridDim.x) * 2 + wg) * 64;
    const long long qa = row0 + 16 * warp + g, qb = qa + 8;
    float m0 = 0.f, m1 = 0.f;
    if (qa < p.pp) { const unsigned u = (unsigned)qa, i = u / (unsigned)p.np, j = u - i * (unsigned)p.np;
      if (i < (unsigned)p.n && j < (unsigned)p.n) m0 = p.mask ? __ldg(p.mask + (p.T ? ((size_t)j * p.n + i) : ((size_t)i * p.n + j))) : 1.f; }
    if (qb < p.pp) { const unsigned u = (unsigned)qb, i = u / (unsigned)p.np, j = u - i * (unsigned)p.np;
      if (i < (unsigned)p.n && j < (unsigned)p.n) m1 = p.mask ? __ldg(p.mask + (p.T ? ((size_t)j * p.n + i) : ((size_t)i * p.n + j))) : 1.f; }

    // 8-lane-per-row fused bf16->e4m3 LN directly into sA[wg] (SWIZZLE_128B)
#pragma unroll 1
    for (int r4 = 0; r4 < 16; r4 += 4) {
      const uint32_t trow = (uint32_t)(16 * warp + r4 + rowInW);
      const long long qq = row0 + (long long)trow;
      const unsigned u = (unsigned)qq, qi = u / (unsigned)p.np, qj = u - qi * (unsigned)p.np;
      const bool ok = qq < p.pp && qi < (unsigned)p.n && qj < (unsigned)p.n;
      const size_t src = p.T ? ((size_t)qj * p.n + qi) : ((size_t)qi * p.n + qj);
      const __nv_bfloat16* rp = p.pair + src * C;
      uint4 raw[NSL64];
#pragma unroll
      for (int sl = 0; sl < NSL64; ++sl) {
        raw[sl] = ok ? __ldg(reinterpret_cast<const uint4*>(rp + sl * 64 + (sub << 3))) : make_uint4(0u, 0u, 0u, 0u);
      }
      float sm1 = 0.f, ss = 0.f;
#pragma unroll
      for (int sl = 0; sl < NSL64; ++sl) {
        const uint32_t w[4] = {raw[sl].x, raw[sl].y, raw[sl].z, raw[sl].w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float v0 = bflo(w[k]), v1 = bfhi(w[k]);
          sm1 += v0 + v1;
          ss = fmaf(v0, v0, fmaf(v1, v1, ss));
        }
      }
#pragma unroll
      for (int o = 4; o; o >>= 1) {
        sm1 += __shfl_xor_sync(0xffffffffu, sm1, o);
        ss  += __shfl_xor_sync(0xffffffffu, ss, o);
      }
      const float mean = sm1 * (1.f / (float)C);
      const float rstd = ok ? rsqrtf(fmaxf(ss * (1.f / (float)C) - mean * mean, 0.f) + 1e-5f) : 0.f;
      const float nmr = -mean * rstd;
#pragma unroll
      for (int sl = 0; sl < NSL64; ++sl) {
        const uint32_t s128 = (uint32_t)(sl >> 1), h64 = (uint32_t)(sl & 1);
        const uint32_t cb = h64 * 64u + (uint32_t)(sub << 3);
        const uint32_t off = trow * 128u + (((cb & ~15u) ^ ((trow & 7u) << 4)) | (cb & 8u));
        uint32_t q0 = 0u, q1 = 0u;
        if (ok) {
          const int ch = sl * 64 + (sub << 3);
          const float4 g0 = __ldg(reinterpret_cast<const float4*>(p.lnSc + ch));
          const float4 g1 = __ldg(reinterpret_cast<const float4*>(p.lnSc + ch + 4));
          const float4 b0 = __ldg(reinterpret_cast<const float4*>(p.lnOf + ch));
          const float4 b1 = __ldg(reinterpret_cast<const float4*>(p.lnOf + ch + 4));
          auto q2 = [&](uint32_t bf, float ga, float gb, float ba, float bb) -> uint32_t {
            return e8x2(fmaf(fmaf(bflo(bf), rstd, nmr), ga, ba) * 16.f,
                        fmaf(fmaf(bfhi(bf), rstd, nmr), gb, bb) * 16.f);
          };
          q0 = q2(raw[sl].x, g0.x, g0.y, b0.x, b0.y) | (q2(raw[sl].y, g0.z, g0.w, b0.z, b0.w) << 16);
          q1 = q2(raw[sl].z, g1.x, g1.y, b1.x, b1.y) | (q2(raw[sl].w, g1.z, g1.w, b1.z, b1.w) << 16);
        }
        asm volatile("st.shared.v2.u32 [%0], {%1,%2};\n" :: "r"(sA_u + s128 * 8192u + off), "r"(q0), "r"(q1) : "memory");
      }
      if constexpr (NSL64 & 1) {
        const uint32_t cb = 64u + (uint32_t)(sub << 3);
        const uint32_t off = trow * 128u + (((cb & ~15u) ^ ((trow & 7u) << 4)) | (cb & 8u));
        asm volatile("st.shared.v2.u32 [%0], {%1,%2};\n" :: "r"(sA_u + (uint32_t)(KC - 1) * 8192u + off), "r"(0u), "r"(0u) : "memory");
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + wg);

#pragma unroll 1
    for (int pp = 0; pp < NL; ++pp) {
          const int pt = pp < LIVE ? pp : pp + idle2;
      float acc[128];
      int prevSt = -1;
#pragma unroll
      for (int ks = 0; ks < KC; ++ks) {
        const int st = wIdx % W_STG, ph = (wIdx / W_STG) & 1;
        barWait(wFull + st, ph);
        wgFence();
        const uint64_t da = desc(sA_u + (uint32_t)(ks * 8192));
        const uint64_t db = desc(sW_u + (uint32_t)(st * L::W_BYTES));
        if (ks == 0) { chunk256s8<1>(acc, da, db); }
        else if (LF_TRI_KTAIL && (C & 127) && ks == KC - 1) { chunk256s8Half(acc, da, db); }
        else         { chunk256s8<0>(acc, da, db); }
        wgCommit();
        if (prevSt >= 0) {
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          barSync(1 + wg);
          if (lane == 0) barArrive(wEmpty + prevSt);
        }
        prevSt = st;
        ++wIdx;
      }
      wgWait0();
      fenceF(acc);
      barSync(1 + wg);
      if (lane == 0) barArrive(wEmpty + prevSt);

      if (row0 < p.pp) {
        const int t0 = 2 * pt;
        store8_256<C, T2_E8>(p, acc, inv, m0, m1, row0, t0, wg, sOa);
        if (t0 + 1 < NT) {
          store8_256<C, T2_E8>(p, acc + 64, inv, m0, m1, row0, t0 + 1, wg, sOa);
        }
      }
    }
  }
#endif
}
#else
;
#endif

// Round-2 structural upgrade of tinw90Fp8K256:
//   1. Inter-WG ping-pong (order[2]): wg0 runs WGMMA while wg1 runs 2x store8_256 + next-it fused LN (hiding epilogue & LN!).
//   2. Odd trailing tile (C=320 NT=13, C=384 NT=15) uses m64n128k32 + 16 KB TMA load instead of wasting 128 dead OOB columns.
//   3. Removes redundant barSync(1+wg) before wEmpty arrive (wgmma.wait_group.sync.aligned already syncs all 128 WG threads).
template <int C, bool T2_E8 = false, bool PACK32 = false>
__global__ void __launch_bounds__(384, 1) tinw90Fp8K256PP(const __grid_constant__ Params p)
#if LF_OWN(4)
{
#if LF_GIN90
  // gateBytes512() selects both the readiness probe and the launch.
  if constexpr (C == 512 && T2_E8 && !LF_TINW90_FP8_C512_T2_E8) LF_TRAP
  using namespace tr90;
  using L = Lay8_256<C>;
  constexpr int KC = L::KC, NT = L::NT, N256 = L::N256, W_STG = L::W_STG, NSL64 = C / 64;
  // A packed pair can straddle the gap between the last 32-plane
  // projection tile and the first gate tile. Address the halves independently
  // for both the TMA loads and their stores. One barrier still covers a pair.
  const int idle2 = p.idle / 2, LIVE = C / 64 - idle2;
  const int NL = PACK32 ? (NT - p.idle + 1) / 2 : N256 - idle2;
  constexpr bool ODD = ((NT & 1) != 0) != PACK32;
  auto tile = [&](int t) { return t < C / 32 - p.idle ? t : t + p.idle; };
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint8_t* sW  = smem + L::W_O;
  uint8_t* sA0 = smem + L::A_O;
  uint16_t* sO0 = reinterpret_cast<uint16_t*>(smem + L::OUT_O);
  uint64_t* wFull  = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t* wEmpty = wFull + W_STG;
  uint64_t* order  = wEmpty + W_STG;
#if LF_TINW90_FAST
  float* sLnSc = reinterpret_cast<float*>(smem + L::LN_O);
  float* sLnOf = sLnSc + C;
#endif
  const int tid = threadIdx.x, group = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int rowTiles128 = (p.rowTiles + 1) / 2;
  const int count = (rowTiles128 - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
#if LF_TINW90_FAST
  for (int i = tid; i < C; i += 384) { sLnSc[i] = p.lnSc[i]; sLnOf[i] = p.lnOf[i]; }
#endif
  if (tid == 0) {
    for (int s = 0; s < W_STG; ++s) { barInit(wFull + s, 1); barInit(wEmpty + s, 8); }
    barInit(order + 0, 1);
    barInit(order + 1, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if (group == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (tid == 0) {
      barArrive(order + 0);
#if LF_TINW90_FAST
      const uint64_t polLast = tinEvictLast();
#endif
      int wIdx = 0;
      for (int it = 0; it < count; ++it) {
        for (int pp = 0; pp < NL; ++pp) {
          const int pt = pp < LIVE ? pp : pp + idle2;
          const bool oddLast = ODD && (PACK32 ? pp == NL - 1 : pt == N256 - 1);
#pragma unroll
          for (int ks = 0; ks < KC; ++ks) {
            const int st = wIdx % W_STG, cyc = wIdx / W_STG;
            if (cyc > 0) barWait(wEmpty + st, (cyc - 1) & 1);
            const uint32_t dst = su(sW) + (uint32_t)(st * L::W_BYTES);
            if (oddLast) {
              barExpect(wFull + st, 16384u);
#if LF_TINW90_FAST
              tinTma3Last(dst, &p.mw, wFull + st, ks * 128, PACK32 ? tile(2 * pp) * 128 : pt * 256, polLast);
#else
              tma3(dst, &p.mw, wFull + st, ks * 128, PACK32 ? tile(2 * pp) * 128 : pt * 256);
#endif
            } else {
              barExpect(wFull + st, (uint32_t)L::W_BYTES);
#if LF_TINW90_FAST
              tinTma3Last(dst,          &p.mw, wFull + st, ks * 128, PACK32 ? tile(2 * pp) * 128 : pt * 256, polLast);
              tinTma3Last(dst + 16384u, &p.mw, wFull + st, ks * 128, PACK32 ? tile(2 * pp + 1) * 128 : pt * 256 + 128, polLast);
#else
              tma3(dst,          &p.mw, wFull + st, ks * 128, PACK32 ? tile(2 * pp) * 128 : pt * 256);
              tma3(dst + 16384u, &p.mw, wFull + st, ks * 128, PACK32 ? tile(2 * pp + 1) * 128 : pt * 256 + 128);
#endif
            }
            ++wIdx;
          }
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
  const int wg = group - 1, wt = tid & 127, warp = wt >> 5, lane = wt & 31, g = lane >> 2;
  const uint32_t sA_u = su(sA0 + wg * L::A_WG);
  const uint32_t sW_u = su(sW);
  uint16_t* sOa = reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(sO0) + wg * L::OUT_WG);
  const float inv = 1.f / (16.f * scaleOf(p.mxBits));
  const int rowInW = lane >> 3, sub = lane & 7;
  auto bflo = [](uint32_t u) { return __uint_as_float((u & 0xffffu) << 16); };
  auto bfhi = [](uint32_t u) { return __uint_as_float(u & 0xffff0000u); };

  int wIdx = 0;
  int ordStep = 0;
  for (int it = 0; it < count; ++it) {
    const long long row0 = (long long)(((int)blockIdx.x + it * (int)gridDim.x) * 2 + wg) * 64;
    const long long qa = row0 + 16 * warp + g, qb = qa + 8;
    float m0 = 0.f, m1 = 0.f;
    if (qa < p.pp) { const unsigned u = (unsigned)qa, i = u / (unsigned)p.np, j = u - i * (unsigned)p.np;
      if (i < (unsigned)p.n && j < (unsigned)p.n) m0 = p.mask ? __ldg(p.mask + (p.T ? ((size_t)j * p.n + i) : ((size_t)i * p.n + j))) : 1.f; }
    if (qb < p.pp) { const unsigned u = (unsigned)qb, i = u / (unsigned)p.np, j = u - i * (unsigned)p.np;
      if (i < (unsigned)p.n && j < (unsigned)p.n) m1 = p.mask ? __ldg(p.mask + (p.T ? ((size_t)j * p.n + i) : ((size_t)i * p.n + j))) : 1.f; }

#if LF_TINW90_FP8_C512 && LF_TINW90_FP8_C512_CENTERED
    if constexpr (C == 512) {
      // Match lnPlaneK<512, B16, TR, true>. Each lane owns two 8-element
      // spans 256 channels apart. Only the destination changes to SW128.
#if LF_TINW90_FAST
      const float *sc = sLnSc, *of = sLnOf;
#else
      const float *sc = p.lnSc, *of = p.lnOf;
#endif
#pragma unroll 4
      for (int r = 0; r < 16; ++r) {
        const uint32_t tr = 16u * warp + r;
        const long long qq = row0 + tr;
        const unsigned u = (unsigned)qq, qi = u / (unsigned)p.np, qj = u - qi * (unsigned)p.np;
        const bool ok = qq < p.pp && qi < (unsigned)p.n && qj < (unsigned)p.n;
        float v[16], sum = 0.f;
        float mean = 0.f, invLn = 0.f;
        if (ok) {
          const size_t src = p.T ? (size_t)qj * p.n + qi : (size_t)qi * p.n + qj;
#pragma unroll
          for (int k = 0; k < 2; ++k) {
            const auto* a = p.pair + src * C + (lane + 32 * k) * 8;
#if LF_TINW90_FAST
            const uint4 z = tinLdg128First(a);
#else
            const uint4 z = __ldg(reinterpret_cast<const uint4*>(a));
#endif
            const uint32_t w[4] = {z.x, z.y, z.z, z.w};
#pragma unroll
            for (int d = 0; d < 4; ++d) {
              const float lo = bflo(w[d]), hi = bfhi(w[d]);
              v[8 * k + 2 * d] = lo; v[8 * k + 2 * d + 1] = hi;
              sum += lo + hi;
            }
          }
#pragma unroll
          for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
          mean = sum / C;
          float qd = 0.f;
#pragma unroll
          for (int d = 0; d < 16; ++d) { const float x = v[d] - mean; qd += x * x; }
#pragma unroll
          for (int o = 16; o; o >>= 1) qd += __shfl_xor_sync(~0u, qd, o);
          invLn = rsqrtf(qd / C + 1e-5f);
        }
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          const uint32_t ch = (lane + 32 * k) * 8;
          uint32_t packed[2] = {};
          if (ok) {
#pragma unroll
            for (int d = 0; d < 2; ++d) {
              const float4 g4 = *reinterpret_cast<const float4*>(sc + ch + 4 * d);
              const float4 b4 = *reinterpret_cast<const float4*>(of + ch + 4 * d);
              const int b = k * 8 + d * 4;
              const uint32_t lo = e8x2(((v[b]     - mean) * invLn * g4.x + b4.x) * 16.f,
                                       ((v[b + 1] - mean) * invLn * g4.y + b4.y) * 16.f);
              const uint32_t hi = e8x2(((v[b + 2] - mean) * invLn * g4.z + b4.z) * 16.f,
                                       ((v[b + 3] - mean) * invLn * g4.w + b4.w) * 16.f);
              packed[d] = lo | (hi << 16);
            }
          }
          const uint32_t off = (ch >> 7) * 8192u + tr * 128u + ((ch & 127u) ^ ((tr & 7u) << 4));
          asm volatile("st.shared.v2.u32 [%0], {%1,%2};\n" :: "r"(sA_u + off), "r"(packed[0]), "r"(packed[1]) : "memory");
        }
      }
    } else
#endif
    {
    // (all four row groups' pair loads go out before the first LayerNorm)
    uint4 rawAll[4][NSL64];
    bool okAll[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const uint32_t trow = (uint32_t)(16 * warp + 4 * r + rowInW);
      const long long qq = row0 + (long long)trow;
      const unsigned u = (unsigned)qq, qi = u / (unsigned)p.np, qj = u - qi * (unsigned)p.np;
      okAll[r] = qq < p.pp && qi < (unsigned)p.n && qj < (unsigned)p.n;
      const size_t src = p.T ? ((size_t)qj * p.n + qi) : ((size_t)qi * p.n + qj);
      const __nv_bfloat16* rp = p.pair + src * C;
#pragma unroll
      for (int sl = 0; sl < NSL64; ++sl)
#if LF_TINW90_FAST
        rawAll[r][sl] = okAll[r] ? tinLdg128First(rp + sl * 64 + (sub << 3)) : make_uint4(0u, 0u, 0u, 0u);
#else
        rawAll[r][sl] = okAll[r] ? __ldg(reinterpret_cast<const uint4*>(rp + sl * 64 + (sub << 3))) : make_uint4(0u, 0u, 0u, 0u);
#endif
    }
#pragma unroll
    for (int r4 = 0; r4 < 16; r4 += 4) {
      const uint32_t trow = (uint32_t)(16 * warp + r4 + rowInW);
      const bool ok = okAll[r4 >> 2];
      const uint4 (&raw)[NSL64] = rawAll[r4 >> 2];
      float sm1 = 0.f, ss = 0.f;
#pragma unroll
      for (int sl = 0; sl < NSL64; ++sl) {
        const uint32_t w[4] = {raw[sl].x, raw[sl].y, raw[sl].z, raw[sl].w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float v0 = bflo(w[k]), v1 = bfhi(w[k]);
          sm1 += v0 + v1;
          ss = fmaf(v0, v0, fmaf(v1, v1, ss));
        }
      }
#pragma unroll
      for (int o = 4; o; o >>= 1) {
        sm1 += __shfl_xor_sync(0xffffffffu, sm1, o);
        ss  += __shfl_xor_sync(0xffffffffu, ss, o);
      }
      const float mean = sm1 * (1.f / (float)C);
      const float rstd = ok ? rsqrtf(fmaxf(ss * (1.f / (float)C) - mean * mean, 0.f) + 1e-5f) : 0.f;
      const float nmr = -mean * rstd;
#pragma unroll
      for (int sl = 0; sl < NSL64; ++sl) {
        const uint32_t s128 = (uint32_t)(sl >> 1), h64 = (uint32_t)(sl & 1);
        const uint32_t cb = h64 * 64u + (uint32_t)(sub << 3);
        const uint32_t off = trow * 128u + (((cb & ~15u) ^ ((trow & 7u) << 4)) | (cb & 8u));
        uint32_t q0 = 0u, q1 = 0u;
        if (ok) {
          const int ch = sl * 64 + (sub << 3);
#if LF_TINW90_FAST
          const float4 g0 = *reinterpret_cast<const float4*>(sLnSc + ch);
          const float4 g1 = *reinterpret_cast<const float4*>(sLnSc + ch + 4);
          const float4 b0 = *reinterpret_cast<const float4*>(sLnOf + ch);
          const float4 b1 = *reinterpret_cast<const float4*>(sLnOf + ch + 4);
#else
          const float4 g0 = __ldg(reinterpret_cast<const float4*>(p.lnSc + ch));
          const float4 g1 = __ldg(reinterpret_cast<const float4*>(p.lnSc + ch + 4));
          const float4 b0 = __ldg(reinterpret_cast<const float4*>(p.lnOf + ch));
          const float4 b1 = __ldg(reinterpret_cast<const float4*>(p.lnOf + ch + 4));
#endif
          auto q2 = [&](uint32_t bf, float ga, float gb, float ba, float bb) -> uint32_t {
            return e8x2(fmaf(fmaf(bflo(bf), rstd, nmr), ga, ba) * 16.f,
                        fmaf(fmaf(bfhi(bf), rstd, nmr), gb, bb) * 16.f);
          };
          q0 = q2(raw[sl].x, g0.x, g0.y, b0.x, b0.y) | (q2(raw[sl].y, g0.z, g0.w, b0.z, b0.w) << 16);
          q1 = q2(raw[sl].z, g1.x, g1.y, b1.x, b1.y) | (q2(raw[sl].w, g1.z, g1.w, b1.z, b1.w) << 16);
        }
        asm volatile("st.shared.v2.u32 [%0], {%1,%2};\n" :: "r"(sA_u + s128 * 8192u + off), "r"(q0), "r"(q1) : "memory");
      }
      if constexpr (NSL64 & 1) {
        const uint32_t cb = 64u + (uint32_t)(sub << 3);
        const uint32_t off = trow * 128u + (((cb & ~15u) ^ ((trow & 7u) << 4)) | (cb & 8u));
        asm volatile("st.shared.v2.u32 [%0], {%1,%2};\n" :: "r"(sA_u + (uint32_t)(KC - 1) * 8192u + off), "r"(0u), "r"(0u) : "memory");
      }
    }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + wg);

#pragma unroll 1
    for (int pp = 0; pp < NL; ++pp) {
      const int pt = pp < LIVE ? pp : pp + idle2;
      barWait(order + wg, ordStep & 1);
      if constexpr (ODD) {
        if (PACK32 ? pp == NL - 1 : pt == N256 - 1) {
          float acc64[64];
          int prevSt = -1;
#pragma unroll
          for (int ks = 0; ks < KC; ++ks) {
            const int st = wIdx % W_STG, ph = (wIdx / W_STG) & 1;
            barWait(wFull + st, ph);
            wgFence();
            const uint64_t da = desc(sA_u + (uint32_t)(ks * 8192));
            const uint64_t db = desc(sW_u + (uint32_t)(st * L::W_BYTES));
            if (ks == 0) { slab<true,  0, 1, 2, 3>(acc64, (uint32_t)da, (uint32_t)(da >> 32), (uint32_t)db, (uint32_t)(db >> 32)); }
            else if (LF_TRI_KTAIL && (C & 127) && ks == KC - 1) { slab<false, 0, 1>(acc64, (uint32_t)da, (uint32_t)(da >> 32), (uint32_t)db, (uint32_t)(db >> 32)); }
            else         { slab<false, 0, 1, 2, 3>(acc64, (uint32_t)da, (uint32_t)(da >> 32), (uint32_t)db, (uint32_t)(db >> 32)); }
            wgCommit();
            if (prevSt >= 0) {
              asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
              if (lane == 0) barArrive(wEmpty + prevSt);
            }
            prevSt = st;
            ++wIdx;
          }
          wgWait0();
          fenceF(acc64);
          if (lane == 0) barArrive(wEmpty + prevSt);
          if (wt == 0) barArrive(order + (1 - wg));
          ++ordStep;
          if (row0 < p.pp) {
            store8_256<C, T2_E8, LF_TINW90_FAST != 0, LF_TINW90_FAST != 0>(p, acc64, inv, m0, m1, row0, PACK32 ? tile(2 * pp) : 2 * pt, wg, sOa);
          }
          continue;
        }
      }
      float acc[128];
      int prevSt = -1;
#pragma unroll
      for (int ks = 0; ks < KC; ++ks) {
        const int st = wIdx % W_STG, ph = (wIdx / W_STG) & 1;
        barWait(wFull + st, ph);
        wgFence();
        const uint64_t da = desc(sA_u + (uint32_t)(ks * 8192));
        const uint64_t db = desc(sW_u + (uint32_t)(st * L::W_BYTES));
        if (ks == 0) { chunk256s8<1>(acc, da, db); }
        else if (LF_TRI_KTAIL && (C & 127) && ks == KC - 1) { chunk256s8Half(acc, da, db); }
        else         { chunk256s8<0>(acc, da, db); }
        wgCommit();
        if (prevSt >= 0) {
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          if (lane == 0) barArrive(wEmpty + prevSt);
        }
        prevSt = st;
        ++wIdx;
      }
      wgWait0();
      fenceF(acc);
      if (lane == 0) barArrive(wEmpty + prevSt);
      if (wt == 0) barArrive(order + (1 - wg));
      ++ordStep;

      if (row0 < p.pp) {
        const int t0 = PACK32 ? tile(2 * pp) : 2 * pt;
        store8_256<C, T2_E8, LF_TINW90_FAST != 0, LF_TINW90_FAST != 0>(p, acc, inv, m0, m1, row0, t0, wg, sOa);
        store8_256<C, T2_E8, LF_TINW90_FAST != 0, LF_TINW90_FAST != 0>(p, acc + 64, inv, m0, m1, row0, PACK32 ? tile(2 * pp + 1) : t0 + 1, wg, LF_TINW90_FAST ? (sOa + 2048) : sOa);
      }
    }
  }
#endif
}
#else
;
#endif

#if LF_TINW90_W40K_STM
// 3-WG wide 8-bit triangle input for C=320/448 (T2_E8=true):
// - 1-op 40/56 KiB pre-swizzled cp.async.bulk weight tiles (SW128 + SW64 K-tail), compact sA (0 tail zeroing)
// - WGMMA(tt+1) overlapped with both a/b stmatrix.x4.trans + STG.128 AND gate stmatrix.x4 + TMA store (!T) / coalesced STG.128 (T)
// - Handles arbitrary even or odd p.idle (PACK32) natively on 128-col tiles.
template <int C, int NW = 3> struct LayW40K {
  static constexpr bool HAS_TAIL = (C % 128) == 64;
  static constexpr int K_FULL = C / 128, KC = (C + 127) / 128, NAB = C / 32, NT = NAB + KC;
  static constexpr int NTH = 128 * (NW + 1), SLOT = 128 * C;
  static constexpr int SLAB128 = NW * 8192, SLAB64 = NW * 4096;
  static constexpr int X = K_FULL * SLAB128 + (HAS_TAIL ? SLAB64 : 0);
  static constexpr int OUT_WG = 8192, OUT = NW * OUT_WG;
  static constexpr int NSL = (C == 320) ? 3 : 2;
  static constexpr int A_O = 0, W_O = X, OUT_O = W_O + NSL * SLOT, BAR_O = OUT_O + OUT, LN_O = BAR_O + 256;
  static constexpr int SMEM = LN_O + 2 * C * 4 + 1024;
  static_assert((HAS_TAIL || (LF_W40K_384 && C == 384)) && (X % 1024) == 0 && (SLOT % 1024) == 0 && SMEM <= 232448, "tinw90 LayW40K");
};

template <int C, int NW = 3>
__global__ void __launch_bounds__(LayW40K<C, NW>::NTH, 1) tinw90W40KStmK(const __grid_constant__ Params p)
#if LF_OWN(0)
{
#if LF_GIN90
  using namespace tr90;
  using L = LayW40K<C, NW>;
  constexpr int K_FULL = L::K_FULL, NAB = L::NAB, NSL = L::NSL, SLOT = L::SLOT, NSL64 = C / 64;
  constexpr uint32_t SLAB128 = (uint32_t)L::SLAB128;
  const int NL = L::NT - p.idle, LIVE = NAB - p.idle;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint8_t* sA = smem + L::A_O;
  uint8_t* sW = smem + L::W_O;
  uint16_t* sO0 = reinterpret_cast<uint16_t*>(smem + L::OUT_O);
  uint64_t* wFull = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t* wEmpty = wFull + NSL;
  float* sLnSc = reinterpret_cast<float*>(smem + L::LN_O);
  float* sLnOf = sLnSc + C;
  const int tid = threadIdx.x, group = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int items = (p.rowTiles + NW - 1) / NW;
  const int count = items > (int)blockIdx.x ? (items - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x : 0;
  for (int i = tid; i < C; i += L::NTH) { sLnSc[i] = p.lnSc[i]; sLnOf[i] = p.lnOf[i]; }
  if (tid == 0) {
    for (int s = 0; s < NSL; ++s) { barInit(wFull + s, 1); barInit(wEmpty + s, 4 * NW); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if (!p.T) asm volatile("prefetch.tensormap [%0];\n" :: "l"(&p.mt2));
  }
  __syncthreads();
  if (group == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    if (tid == 0) {
      const uint64_t polLast = tinEvictLast();
      uint32_t w = 0;
      for (int it = 0; it < count; ++it) {
        for (int tt = 0; tt < NL; ++tt, ++w) {
          const int t = tt < LIVE ? tt : tt + p.idle;
          const uint32_t s = w % NSL, u = w / NSL;
          if (u > 0) barWait(wEmpty + s, (u - 1) & 1);
          barExpect(wFull + s, (uint32_t)SLOT);
          asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                       :: "r"(su(sW) + s * (uint32_t)SLOT), "l"(p.w40k + (size_t)t * SLOT),
                          "r"((uint32_t)SLOT), "r"(su(wFull + s)), "l"(polLast) : "memory");
        }
      }
    }
    __syncwarp();
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n" ::: "memory");
  const int wg = group - 1, wt = tid & 127, warp = wt >> 5, lane = wt & 31, g = lane >> 2;
  const uint32_t sA_u = su(sA) + (uint32_t)(wg * 8192);
  [[maybe_unused]] const uint32_t sA64_u = su(sA) + (uint32_t)(K_FULL * SLAB128 + wg * 4096);
  const uint32_t sW_u = su(sW);
  uint16_t* sOa = reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(sO0) + wg * L::OUT_WG);
  const float inv = 1.f / (16.f * scaleOf(p.mxBits));
  const int rowInW = lane >> 3, sub = lane & 7;
  auto bflo = [](uint32_t u) { return __uint_as_float((u & 0xffffu) << 16); };
  auto bfhi = [](uint32_t u) { return __uint_as_float(u & 0xffff0000u); };
  [[maybe_unused]] auto desc64 = [](uint32_t a) -> uint64_t {
    return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
  };
  auto slotAB = [](int w, int v) { return 64 * w + (v ^ (w & 1) ^ ((w & 2) << 1)); };
  auto unpackAB = [](uint4 v) {
    return make_uint4(__byte_perm(v.x, v.y, 0x6420), __byte_perm(v.z, v.w, 0x6420),
                      __byte_perm(v.x, v.y, 0x7531), __byte_perm(v.z, v.w, 0x7531));
  };
  const int mtx = lane >> 3;
  const int srow = 16 * warp + (lane & 7) + 8 * (mtx & 1);
  const uint32_t sw64 = (uint32_t)((srow >> 1) & 3);
  const int abCh = wt >> 2, abW16 = wt & 3;
#if LF_TINW90_ZERO448
  // The pack finishes before this launch on the same stream. All lanes of
  // a warpgroup see the same mask. Invalid scales stay on the full path.
  const unsigned gateK = C == 448 && __ldg(p.mxBits) < 0x7f800000u ? __ldg(p.mxBits + 1) : ~0u;
#endif
  uint32_t w = 0;
  bool t2Pend = false;

  for (int it = 0; it < count; ++it) {
    const long long row0 = ((long long)((int)blockIdx.x + it * (int)gridDim.x) * NW + wg) * 64;
    const long long qa = row0 + 16 * warp + g, qb = qa + 8;
    auto maskOf = [&](long long qq) -> float {
      if (qq >= p.pp) return 0.f;
      const unsigned u = (unsigned)qq, i = u / (unsigned)p.np, j = u - i * (unsigned)p.np;
      if (i >= (unsigned)p.n || j >= (unsigned)p.n) return 0.f;
      return p.mask ? __ldg(p.mask + (p.T ? ((size_t)j * p.n + i) : ((size_t)i * p.n + j))) : 1.f;
    };
    const float m0 = maskOf(qa), m1 = maskOf(qb);

    const uint32_t first = 16u * warp + 4u * rowInW;
    const unsigned u0 = (unsigned)(row0 + first), np = (unsigned)p.np;
    unsigned qi = u0 / np, qj = u0 - qi * np;
#pragma unroll 1
    for (int r = 0; r < 4; ++r) {
      const uint32_t trow = first + r;
      const long long qq = row0 + (long long)trow;
      const bool ok = qq < p.pp && qi < (unsigned)p.n && qj < (unsigned)p.n;
      uint4 raw[NSL64] = {};
      if (ok) {
        const size_t src = p.T ? ((size_t)qj * p.n + qi) : ((size_t)qi * p.n + qj);
        const uint4* rp = reinterpret_cast<const uint4*>(p.pair) + src * (C / 8) + sub;
#pragma unroll
        for (int sl = 0; sl < NSL64; ++sl) raw[sl] = tinLdg128First(rp + sl * 8);
      }
      if (++qj == np) { ++qi; qj = 0; }
      float sm1 = 0.f, ss = 0.f;
#pragma unroll
      for (int sl = 0; sl < NSL64; ++sl) {
        const uint32_t v[4] = {raw[sl].x, raw[sl].y, raw[sl].z, raw[sl].w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float v0 = bflo(v[k]), v1 = bfhi(v[k]);
          sm1 += v0 + v1;
          ss = fmaf(v0, v0, fmaf(v1, v1, ss));
        }
      }
#pragma unroll
      for (int o = 4; o; o >>= 1) {
        sm1 += __shfl_xor_sync(0xffffffffu, sm1, o);
        ss  += __shfl_xor_sync(0xffffffffu, ss, o);
      }
      const float mean = sm1 * (1.f / (float)C);
      const float rstd = ok ? rsqrtf(fmaxf(ss * (1.f / (float)C) - mean * mean, 0.f) + 1e-5f) : 0.f;
      const float nmr = -mean * rstd;
      uint2 packed[NSL64] = {};
      if (ok) {
        const float4* scale = reinterpret_cast<const float4*>(sLnSc) + 2 * sub;
        const float4* bias = reinterpret_cast<const float4*>(sLnOf) + 2 * sub;
        auto quant4 = [&](uint32_t x, uint32_t y, int k) {
          const float4 sc = scale[k], of = bias[k];
          auto q2 = [&](uint32_t bf, float ga, float gb, float ba, float bb) {
            return e8x2(fmaf(fmaf(bflo(bf), rstd, nmr), ga, ba) * 16.f,
                        fmaf(fmaf(bfhi(bf), rstd, nmr), gb, bb) * 16.f);
          };
          return q2(x, sc.x, sc.y, of.x, of.y) | (q2(y, sc.z, sc.w, of.z, of.w) << 16);
        };
#pragma unroll
        for (int sl = 0; sl < NSL64; ++sl) {
          packed[sl].x = quant4(raw[sl].x, raw[sl].y, 16 * sl);
          packed[sl].y = quant4(raw[sl].z, raw[sl].w, 16 * sl + 1);
        }
      }
      const uint32_t base128 = (trow * 128u + (uint32_t)sub * 8u) ^ ((trow & 7u) << 4);
#pragma unroll
      for (int sl = 0; sl < 2 * K_FULL; ++sl) {
        const uint32_t addr = sA_u + (uint32_t)(sl >> 1) * SLAB128 + (base128 ^ ((uint32_t)(sl & 1) * 64u));
        asm volatile("st.shared.v2.u32 [%0], {%1,%2};\n" :: "r"(addr), "r"(packed[sl].x), "r"(packed[sl].y) : "memory");
      }
      if constexpr (L::HAS_TAIL) {
        const uint32_t off64 = trow * 64u + (((uint32_t)sub * 8u) ^ (((trow >> 1) & 3u) << 4));
        asm volatile("st.shared.v2.u32 [%0], {%1,%2};\n" :: "r"(sA64_u + off64), "r"(packed[NSL64 - 1].x), "r"(packed[NSL64 - 1].y) : "memory");
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + wg);

#if LF_TINW90_ZERO448
    // w is cumulative across row tiles. Every row first issues LIVE A/B
    // panels and then four output-gate panels, irrespective of p.idle.
    const uint32_t firstGate = w + LIVE;
#endif
    float acc[64];
    auto issue = [&]() {
      const uint32_t s = w % NSL;
      barWait(wFull + s, (w / NSL) & 1);
#if LF_TINW90_ZERO448
      if constexpr (C == 448) {
        // Common sparse shapes keep K groups 0..3, 9 and 13. Also keep
        // 4..6 or 11 when used. Otherwise take the full schedule below.
        // A/B and the TMA producer always keep their original schedules.
        if (w >= firstGate && (gateK & 0x1580u) == 0) {
          wgFence();
          const uint32_t weight = sW_u + s * (uint32_t)SLOT;
          zero448Slab<true, 0, 1, 2, 3>(acc, desc(sA_u), desc(weight));
          if (gateK & 0x70u)
            zero448Slab<false, 0, 1, 2>(acc, desc(sA_u + SLAB128), desc(weight + 16384u));
          const uint64_t a2 = desc(sA_u + 2 * SLAB128), b2 = desc(weight + 32768u);
          zero448Slab<false, 1>(acc, a2, b2);
          if (gateK & 0x800u) zero448Slab<false, 3>(acc, a2, b2);
          zero448Slab<false, 1>(acc, desc64(sA64_u), desc64(weight + 49152u));
          wgCommit();
          ++w;
          return;
        }
      }
#endif
      wgFence();
#pragma unroll
      for (int ks = 0; ks < K_FULL; ++ks) {
        const uint64_t da = desc(sA_u + (uint32_t)ks * SLAB128);
        const uint64_t db = desc(sW_u + s * (uint32_t)SLOT + (uint32_t)(ks * 16384));
        if (ks == 0) slab<true,  0, 1, 2, 3>(acc, (uint32_t)da, (uint32_t)(da >> 32), (uint32_t)db, (uint32_t)(db >> 32));
        else         slab<false, 0, 1, 2, 3>(acc, (uint32_t)da, (uint32_t)(da >> 32), (uint32_t)db, (uint32_t)(db >> 32));
      }
      if constexpr (L::HAS_TAIL) {
        const uint64_t da = desc64(sA64_u);
        const uint64_t db = desc64(sW_u + s * (uint32_t)SLOT + (uint32_t)(K_FULL * 16384));
        slab<false, 0, 1>(acc, (uint32_t)da, (uint32_t)(da >> 32), (uint32_t)db, (uint32_t)(db >> 32));
      }
      wgCommit();
      ++w;
    };
    auto retire = [&]() {
      wgWait0();
      fenceF(acc);
      if (lane == 0) barArrive(wEmpty + (w - 1) % NSL);
    };

    auto epilogue = [&](int tt, auto&& mid, auto&& post) {
      const int t = tt < LIVE ? tt : tt + p.idle;
      if (t < NAB) {
        uint32_t r[8];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int u = 4 * (h * 8 + j);
            const uint32_t a = e8x2(acc[u] * inv * sigmH(acc[u + 16] * inv) * m0,
                                    acc[u + 2] * inv * sigmH(acc[u + 18] * inv) * m1);
            const uint32_t b = e8x2(acc[u + 1] * inv * sigmH(acc[u + 17] * inv) * m0,
                                    acc[u + 3] * inv * sigmH(acc[u + 19] * inv) * m1);
            r[4 * h + j] = a | (b << 16);
          }
        }
        mid();
        if (row0 < p.pp) {
          if (t2Pend) {
            if (wt == 0) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
            barSync(1 + wg);
            t2Pend = false;
          }
          uint4* vec = reinterpret_cast<uint4*>(sOa + (tt & 1) * 2048);
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint32_t dst = su(vec + slotAB(warp, h * 32 + lane));
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n"
                         :: "r"(dst), "r"(r[4 * h]), "r"(r[4 * h + 1]), "r"(r[4 * h + 2]), "r"(r[4 * h + 3]) : "memory");
          }
          barSync(1 + wg);
          const long long qq = row0 + abW16 * 16;
          if (qq < p.cs) {
            const size_t at = (size_t)(t * 32 + abCh) * (size_t)p.cs + (size_t)qq;
            tinStg128First(reinterpret_cast<uint8_t*>(p.a) + at, unpackAB(vec[slotAB(abW16, 2 * abCh)]));
            tinStg128First(reinterpret_cast<uint8_t*>(p.b) + at, unpackAB(vec[slotAB(abW16, 2 * abCh + 1)]));
          }
        }
        post();
      } else {
        const int c0 = (t - NAB) * 128;
        uint32_t o[2][8];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          if (c0 + 64 * h < C) {
#pragma unroll
            for (int c = 0; c < 8; c += 2) {
              const int cc = 8 * h + c;
              const uint32_t eA0 = e8x2(acc[4 * cc] * inv, acc[4 * cc + 1] * inv);
              const uint32_t eB0 = e8x2(acc[4 * cc + 2] * inv, acc[4 * cc + 3] * inv);
              const uint32_t eA1 = e8x2(acc[4 * (cc + 1)] * inv, acc[4 * (cc + 1) + 1] * inv);
              const uint32_t eB1 = e8x2(acc[4 * (cc + 1) + 2] * inv, acc[4 * (cc + 1) + 3] * inv);
              o[h][c]     = eA0 | (eA1 << 16);
              o[h][c + 1] = eB0 | (eB1 << 16);
            }
          }
        }
        mid();
        if (row0 < p.pp) {
          if (t2Pend) {
            if (wt == 0) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
            barSync(1 + wg);
            t2Pend = false;
          } else if (tt == LIVE && LIVE > 0) {
            barSync(1 + wg);
          }
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            if (c0 + 64 * h < C) {
              const uint32_t sb = su(sOa) + (uint32_t)(h * 4096);
#pragma unroll
              for (int c2 = 0; c2 < 2; ++c2) {
                const uint32_t gran = (uint32_t)(2 * c2 + (mtx >> 1));
                const uint32_t at = (uint32_t)srow * 64u + ((gran ^ sw64) << 4);
                asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
                             :: "r"(sb + at), "r"(o[h][4 * c2]), "r"(o[h][4 * c2 + 1]),
                                "r"(o[h][4 * c2 + 2]), "r"(o[h][4 * c2 + 3]) : "memory");
              }
            }
          }
          if (!p.T) {
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            barSync(1 + wg);
            if (wt == 0) {
              asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                           :: "l"(&p.mt2), "r"(su(sOa)), "r"(c0), "r"((int)row0), "r"(0) : "memory");
              if (c0 + 64 < C) {
                asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                             :: "l"(&p.mt2), "r"(su(sOa) + 4096u), "r"(c0 + 64), "r"((int)row0), "r"(0) : "memory");
              }
              asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
            }
            t2Pend = true;
          } else {
            barSync(1 + wg);
            const uint32_t c16 = (uint32_t)((lane & 3) * 16);
#pragma unroll
            for (int ri = 0; ri < 2; ++ri) {
              const uint32_t row = (uint32_t)(16 * warp + 8 * ri + (lane >> 2));
              const long long qq = row0 + (long long)row;
              if (qq < p.pp) {
                const unsigned u = (unsigned)qq, iq = u / (unsigned)p.np;
                const size_t ra = (size_t)(u - iq * (unsigned)p.np) * (unsigned)p.np + iq;
                const uint32_t sw = row * 64u + (c16 ^ (((row >> 1) & 3u) << 4));
                tinStg128First(reinterpret_cast<uint8_t*>(p.t2) + ra * C + c0 + c16,
                               *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(sOa) + sw));
                if (c0 + 64 < C) {
                  tinStg128First(reinterpret_cast<uint8_t*>(p.t2) + ra * C + c0 + 64 + c16,
                                 *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(sOa) + 4096u + sw));
                }
              }
            }
            barSync(1 + wg);
          }
        }
        post();
      }
    };

    if (NL > 0) {
      issue();
      retire();
#pragma unroll 1
      for (int tt = 0; tt < NL - 1; ++tt) epilogue(tt, issue, retire);
      epilogue(NL - 1, [] {}, [] {});
    }
  }
  if (wt == 0 && t2Pend) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
#endif
}
#else
;
#endif
#endif

#ifndef LF_TINW3
#define LF_TINW3 1      // (tinw90many.cuh: OpenDDE's 8-bit triangle input on three consumer warpgroups; 0: tinw90Fp8K256PP)
#endif
#if !defined(LF_TINW90_TU)
#undef LF_TINW3         // (its unit alone has the kernel)
#define LF_TINW3 0
#endif
#if LF_TINW3
}  // namespace tinw90
#include "tinw90many.cuh"
namespace tinw90 {
#endif
#if defined(LF_TINW90_TU)
#define TINW90_API
#else
#define TINW90_API inline
#endif

TINW90_API void tu_packW8(const half* wTiles, uint8_t* w8, unsigned* mx, int C, int NT, bool vecGate, cudaStream_t stream) {
  const size_t e = (size_t)NT * 128 * C;
  absMaxK<<<256, 256, 0, stream>>>(wTiles, mx, e);
  packK<<<(unsigned)((e + 255) / 256), 256, 0, stream>>>(wTiles, w8, C, NT, mx, vecGate);
}
#if LF_TINW90_W40K_STM
TINW90_API void tu_packW40KStm(const half* wTiles, uint8_t* w40k, unsigned* mx, int C, int NT, cudaStream_t stream) {
  const size_t e = (size_t)NT * 128 * C;
  absMaxK<<<256, 256, 0, stream>>>(wTiles, mx, e);
  packW40KStmK<<<std::min<unsigned>(512u, (unsigned)((e + 255) / 256)), 256, 0, stream>>>(wTiles, w40k, C, NT, mx
#if LF_TINW90_ZERO448
      , mx + 1    // getPackedW40K clears all 64 bytes, mx[0] is the scale
#endif
  );
}
#endif

#if LF_TINW90_FP8_C512
#ifndef LF_PROBE_FN      // (tinw90_tu.cu has no common.cuh: the probe is that file's own)
#define LF_PROBE_FN static __global__
#define LF_PROBE_BODY {}
#endif
#if LF_GIN90
LF_PROBE_FN void __launch_bounds__(32) fp8C512ProbeK() LF_PROBE_BODY
#else
LF_PROBE_FN void fp8C512ProbeK() LF_PROBE_BODY
#endif
#endif

// Decline before the caller skips lnPlaneK or switches the output gate to bytes.
TINW90_API bool tu_readyFp8C512(bool gate8, bool pack32, cudaStream_t stream) {
#if LF_TINW90_FP8_C512
  static LF_TLS int ready[2][2] = {{-1, -1}, {-1, -1}};
  int& state = ready[gate8][pack32];
  if (state >= 0) return state != 0;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(stream, &cap));
  if (cap != cudaStreamCaptureStatusNone) return false;
  auto prep = [](auto k) {
    constexpr int bytes = Lay8_256<512>::SMEM;
    int blocks = 0;
    cudaFuncAttributes a{};
    if (cudaFuncGetAttributes(&a, fp8C512ProbeK) != cudaSuccess || a.maxThreadsPerBlock != 32 ||
        cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess ||
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, k, 384, bytes) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    return blocks > 0;
  };
  if (pack32) {
#if LF_MOL1_TMA_LIVE >= 2
#if LF_WIDE90_PRUNE_DEAD && !LF_TINW90_FP8_C512_T2_E8
    state = gate8 ? 0 : prep(tinw90Fp8K256PP<512, false, true>);
#else
    state = gate8 ? prep(tinw90Fp8K256PP<512, true, true>) : prep(tinw90Fp8K256PP<512, false, true>);
#endif
#else
    state = 0;
#endif
  } else {
#if LF_WIDE90_PRUNE_DEAD && !LF_TINW90_FP8_C512_T2_E8
    state = gate8 ? 0 : prep(tinw90Fp8K256PP<512, false>);
#else
    state = gate8 ? prep(tinw90Fp8K256PP<512, true>) : prep(tinw90Fp8K256PP<512, false>);
#endif
  }
  return state != 0;
#else
  (void)gate8; (void)pack32; (void)stream;
  return false;
#endif
}
template <int C>
static void launchRun8Impl(int mode, bool t2E8, bool e8, bool usePP, bool pairBf, int G, int sms,
                           const Params& p, const PlaneParams* dp, cudaStream_t stream) {
  using LY = Lay<C>;
  if (mode == 3) {
#if LF_TINW90_FP8_C512
    if constexpr (C == 320 || C == 384 || C == 448 || C == 512) {
#else
    if constexpr (C == 320 || C == 384 || C == 448) {
#endif
      using L2 = Lay8_256<C>;
      const int rt128 = (p.rowTiles + 1) / 2;
#if LF_TINW90_W40K_STM
      if constexpr (C == 320 || C == 448 || (LF_W40K_384 && C == 384)) {
        if (usePP && t2E8 && p.w40k) {
          using LW = LayW40K<C, 3>;
          static LF_TLS bool aw = false;
          lf_tu::setSmemOnce((tinw90W40KStmK<C, 3>), aw, (size_t)LW::SMEM, "tinw90::tinw90W40KStmK");
          tinw90W40KStmK<C, 3><<<(unsigned)std::min((p.rowTiles + 2) / 3, sms), LW::NTH, LW::SMEM, stream>>>(p);
          return;
        }
      }
#endif
#if LF_TINW3
      if constexpr (C == 384) { if (usePP && t2E8 && p.rowTiles >= 600) {      // (from about 200 tokens; under it, and at 320 and 448 channels, it is slower)
        static LF_TLS bool a = false;
        lf_tu::setSmemOnce((tinw90ManyK<C, true>), a, (size_t)LayMany<C>::SMEM, "tinw90::tinw90ManyK");
        tinw90ManyK<C, true><<<(unsigned)std::min((p.rowTiles + 2) / 3, sms), LayMany<C>::NTH, LayMany<C>::SMEM, stream>>>(p);
        return;
      } }
#endif
      if (!usePP) {
        fprintf(stderr, "tinw90::tu_launchRun8: usePP=false disabled\n");
        exit(1);
      }
#if LF_WIDE90_PRUNE_DEAD
      if constexpr (LF_TINW90_W40K_STM && (C == 320 || C == 448)) {
        fprintf(stderr, "tinw90::tu_launchRun8: tinw90Fp8K256PP pruned for C=%d (LF_WIDE90_PRUNE_DEAD)\n", C);
        exit(1);
      } else {
#if LF_MOL1_TMA_LIVE >= 2
#if LF_TINW90_FP8_C512
        if constexpr (C == 320 || C == 448 || C == 512) {
#else
        if constexpr (C == 320 || C == 448) {
#endif
          if (p.idle & 1) {
            if (t2E8) {
              if constexpr (C != 512 || LF_TINW90_FP8_C512_T2_E8) {
                static LF_TLS bool a = false;
                lf_tu::setSmemOnce((tinw90Fp8K256PP<C, true, true>), a, (size_t)L2::SMEM, "tinw90Fp8K256PP<e8,pack32>");
                tinw90Fp8K256PP<C, true, true><<<(unsigned)std::min(rt128, sms), 384, L2::SMEM, stream>>>(p);
              } else {
                fprintf(stderr, "tinw90::tu_launchRun8: t2E8=true pruned for C=%d (LF_WIDE90_PRUNE_DEAD)\n", C);
                exit(1);
              }
            } else {
              static LF_TLS bool a = false;
              lf_tu::setSmemOnce((tinw90Fp8K256PP<C, false, true>), a, (size_t)L2::SMEM, "tinw90Fp8K256PP<half,pack32>");
              tinw90Fp8K256PP<C, false, true><<<(unsigned)std::min(rt128, sms), 384, L2::SMEM, stream>>>(p);
            }
            return;
          }
        }
#endif
        if (t2E8) {
          if constexpr (C != 512 || LF_TINW90_FP8_C512_T2_E8) {
            static LF_TLS bool a = false;
            lf_tu::setSmemOnce((tinw90Fp8K256PP<C, true>), a, (size_t)L2::SMEM, "tinw90::tinw90Fp8K256PP<t2e8>");
            tinw90Fp8K256PP<C, true><<<(unsigned)std::min(rt128, sms), 384, L2::SMEM, stream>>>(p);
          } else {
            fprintf(stderr, "tinw90::tu_launchRun8: t2E8=true pruned for C=%d (LF_WIDE90_PRUNE_DEAD)\n", C);
            exit(1);
          }
        } else {
          if constexpr (C != 384) {
            static LF_TLS bool a = false;
            lf_tu::setSmemOnce((tinw90Fp8K256PP<C, false>), a, (size_t)L2::SMEM, "tinw90::tinw90Fp8K256PP");
            tinw90Fp8K256PP<C, false><<<(unsigned)std::min(rt128, sms), 384, L2::SMEM, stream>>>(p);
          } else {
            fprintf(stderr, "tinw90::tu_launchRun8: t2E8=false pruned for C=%d (LF_WIDE90_PRUNE_DEAD)\n", C);
            exit(1);
          }
        }
      }
#else
#if LF_MOL1_TMA_LIVE >= 2
#if LF_TINW90_FP8_C512
      if constexpr (C == 320 || C == 448 || C == 512) {
#else
      if constexpr (C == 320 || C == 448) {
#endif
        if (p.idle & 1) {
          if (t2E8) {
            static LF_TLS bool a = false;
            lf_tu::setSmemOnce((tinw90Fp8K256PP<C, true, true>), a, (size_t)L2::SMEM, "tinw90Fp8K256PP<e8,pack32>");
            tinw90Fp8K256PP<C, true, true><<<(unsigned)std::min(rt128, sms), 384, L2::SMEM, stream>>>(p);
          } else {
            static LF_TLS bool a = false;
            lf_tu::setSmemOnce((tinw90Fp8K256PP<C, false, true>), a, (size_t)L2::SMEM, "tinw90Fp8K256PP<half,pack32>");
            tinw90Fp8K256PP<C, false, true><<<(unsigned)std::min(rt128, sms), 384, L2::SMEM, stream>>>(p);
          }
          return;
        }
      }
#endif
      if (t2E8) {
        static LF_TLS bool a = false;
        lf_tu::setSmemOnce((tinw90Fp8K256PP<C, true>), a, (size_t)L2::SMEM, "tinw90::tinw90Fp8K256PP<t2e8>");
        tinw90Fp8K256PP<C, true><<<(unsigned)std::min(rt128, sms), 384, L2::SMEM, stream>>>(p);
      } else {
        static LF_TLS bool a = false;
        lf_tu::setSmemOnce((tinw90Fp8K256PP<C, false>), a, (size_t)L2::SMEM, "tinw90::tinw90Fp8K256PP");
        tinw90Fp8K256PP<C, false><<<(unsigned)std::min(rt128, sms), 384, L2::SMEM, stream>>>(p);
      }
#endif
      return;
    }
  }
  if (mode == 2) {
    using LR = LayR<C>;
    const unsigned gridR = (unsigned)std::min(p.rowTiles, sms);
    // triInGemm hands run() the pair at 320 and 448 channels always, at 384 and 512 only with 8-bit planes; and 8-bit planes
    // with the pair are mode 3's (use256). So here the fused layer norm means 320 or 448 channels and 16-bit planes.
    constexpr bool LN = C == 320 || C == 448;
    if (pairBf != LN || (e8 && LN)) {
      fprintf(stderr, "tinw90::tu_launchRun8: no such form, C=%d e8=%d pairBf=%d\n", C, (int)e8, (int)pairBf);
      exit(1);
    }
    if (dp) {
      constexpr size_t bytes = LR::SMEM + 2 * LR::OUT_B;
      if constexpr (LN) {
        static LF_TLS bool a = false;
        lf_tu::setSmemOnce((tinw90RK<C, false, PlaneParams, true>), a, bytes, "tinw90RK<direct,LN>");
        tinw90RK<C, false, PlaneParams, true><<<gridR, 256, bytes, stream>>>(*dp);
      } else {
        static LF_TLS bool a = false;
        lf_tu::setSmemOnce((tinw90RK<C, false, PlaneParams, false>), a, bytes, "tinw90RK<direct>");
        tinw90RK<C, false, PlaneParams, false><<<gridR, 256, bytes, stream>>>(*dp);
      }
      return;
    }
    if constexpr (LN) {
      static LF_TLS bool a = false;
      lf_tu::setSmemOnce((tinw90RK<C, false, Params, true>), a, (size_t)LR::SMEM, "tinw90::tinw90RK<LN>");
      tinw90RK<C, false, Params, true><<<gridR, 256, LR::SMEM, stream>>>(p);
    } else if (e8) {
      static LF_TLS bool a = false;
      lf_tu::setSmemOnce((tinw90RK<C, true, Params, false>), a, (size_t)LR::SMEM, "tinw90::tinw90RK<e4m3>");
      tinw90RK<C, true, Params, false><<<gridR, 256, LR::SMEM, stream>>>(p);
    } else {
      static LF_TLS bool a = false;
      lf_tu::setSmemOnce((tinw90RK<C, false, Params, false>), a, (size_t)LR::SMEM, "tinw90::tinw90RK");
      tinw90RK<C, false, Params, false><<<gridR, 256, LR::SMEM, stream>>>(p);
    }
    return;
  }
  (void)G;
  fprintf(stderr, "tinw90::tu_launchRun8: mode=%d disabled\n", mode);
  exit(1);
}

TINW90_API void tu_launchRun8(int C, int mode, bool t2E8, bool e8, bool usePP, bool pairBf, int G, int sms,
                              const Params& p, const PlaneParams* dp, cudaStream_t stream) {
  if (C == 320) launchRun8Impl<320>(mode, t2E8, e8, usePP, pairBf, G, sms, p, dp, stream);
  else if (C == 384) launchRun8Impl<384>(mode, t2E8, e8, usePP, pairBf, G, sms, p, dp, stream);
  else if (C == 448) launchRun8Impl<448>(mode, t2E8, e8, usePP, pairBf, G, sms, p, dp, stream);
  else launchRun8Impl<512>(mode, t2E8, e8, usePP, pairBf, G, sms, p, dp, stream);
}
#undef TINW90_API
#else
LF_H90_TRY(bool tu_readyFp8C512(bool gate8, bool pack32, cudaStream_t stream));
LF_H90_LAUNCH(void tu_packW8(const half* wTiles, uint8_t* w8, unsigned* mx, int C, int NT, bool vecGate, cudaStream_t stream));
#if LF_TINW90_W40K_STM
LF_H90_LAUNCH(void tu_packW40KStm(const half* wTiles, uint8_t* w40k, unsigned* mx, int C, int NT, cudaStream_t stream));
#endif
LF_H90_LAUNCH(void tu_launchRun8(int C, int mode, bool t2E8, bool e8, bool usePP, bool pairBf, int G, int sms,
                   const Params& p, const PlaneParams* dp, cudaStream_t stream));
LF_H90_LAUNCH(void tu_run16(int C, const half* x, const half* w, const float* mask, void* a, void* b, half* t2, int n, int np, bool tr,
              const __nv_bfloat16* pairBf, const float* lnSc, const float* lnOf, int live, bool t2b, unsigned* pvOvf, cudaStream_t stream));
#if LF_TOUTW16_TIN16
LF_H90_LAUNCH(void tu_runToutTin16(int C, const __nv_bfloat16* prod, const float* gammaOut, const float* betaOut,
                     const half* wOutKMajor, __nv_bfloat16* pair,
                     const half* wIn, const float* lnScIn, const float* lnOfIn, const float* mask,
                     __nv_bfloat16* aIn, __nv_bfloat16* bIn, half* t2,
                     int n, int np, int Kout, int productsOut, int liveIn, unsigned* pvOvf, cudaStream_t stream));
#endif
inline bool enabled16() {
  static const bool on = hopperKernels() && !fp8Asked90();
  return on;
}
template <int C>
inline void run16(const half* x, const half* w, const float* mask, void* a, void* b, half* t2, int n, int np, bool tr = false,
                  const __nv_bfloat16* pairBf = nullptr, const float* lnSc = nullptr, const float* lnOf = nullptr, int live = C) {
  // The separate LN path writes half gates even when its output uses half sums.
  unsigned* pvOvf = pairBf && (C != 512 || LF_TRI512_F16_HACC) ? tr90::wideHaccFlag() : nullptr;
  const bool t2b = pvOvf && C <= 448 && toutw90::willUseBytes16() &&
                   (((uintptr_t)t2 | (uintptr_t)pairBf) & 15) == 0;
  toutw90::WIDE_T2_E8_PTR = t2b ? static_cast<const void*>(t2) : nullptr;
  tu_run16(C, x, w, mask, a, b, t2, n, np, tr, pairBf, lnSc, lnOf, live, t2b, pvOvf, STREAM);
  CK(cudaGetLastError());
}
#endif

#if !defined(LF_TINW90_TU)
// where it runs: a Hopper card with FP8 triangle forms on, C 384 or 512 (AF3_TINW90=0 for triInGemmK; GH200 1764631).
inline bool enabled() { static const bool on = fp8Asked90(); return on; }
#if LF_TINW90_FP8_C512
inline bool gateBytes512(int n, int np) {
  return LF_TINW90_FP8_C512_T2_E8 && toutw90::willUseFp8T2E8() && n >= h90TriMin() && (np % 8) == 0;
}

inline bool canFuse512(const void* pair, const float* sc, const float* of, const void* a,
                       const void* b, const half* t2, int n, int np, size_t cs, int live) {
  if (!enabled() || !pair || !sc || !of || !a || !b || !t2 ||
      n <= 0 || np < n || (np & 7) || cs != (size_t)np * np || cs > UINT32_MAX ||
      live <= 0 || live > 512 || (live & 31)) return false;
  if (((uintptr_t)a | (uintptr_t)b | (uintptr_t)t2 | (uintptr_t)pair | (uintptr_t)sc | (uintptr_t)of) & 15u)
    return false;
  return tu_readyFp8C512(gateBytes512(n, np), (live & 32) != 0, STREAM);
}
#endif
// the plane's buffer where the kernel will run ([rowTiles x 64][C] bytes, the rows past pp zero), else null
template <int C>
inline uint8_t* plane(size_t pp) {
  if (!enabled() || (C != 320 && C != 384 && C != 448 && C != 512)) return nullptr;
  const size_t ppAlloc = (pp + 63) / 64 * 64;
  uint8_t* x8 = scratch<uint8_t>("tinw90.x8", ppAlloc * C);
  if (ppAlloc > pp) CK(cudaMemsetAsync(x8 + pp * C, 0, (ppAlloc - pp) * C, STREAM));
  return x8;
}

#if LF_TINW90_W40K_STM
// The fused bridge and the standalone projection use the same tiles and
// scale. Allocate them together so neither path needs the older W8 layout.
template <int C>
inline std::pair<uint8_t*, unsigned*> getPackedW40K(const half* wTiles, const std::string& key, bool allowAlloc = true) {
  static_assert(C == 320 || C == 448 || (LF_W40K_384 && C == 384));
  constexpr size_t bytes = (size_t)Lay<C>::NT * 128 * C;
  static LF_TLS std::map<std::string, uint8_t*> packed;
  static LF_TLS bool hooked = false;
  auto it = packed.find(key);
  if (it != packed.end()) return {it->second, reinterpret_cast<unsigned*>(it->second + bytes)};
  if (!allowAlloc || !wTiles || capturingNow()) return {nullptr, nullptr};
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& v : packed) CK(cudaFreeAsync(v.second, STREAM));
      packed.clear();
    });
    hooked = true;
  }
  uint8_t* buf = poolAllocT<uint8_t>(bytes + 64);
  auto* mx = reinterpret_cast<unsigned*>(buf + bytes);
  CK(cudaMemsetAsync(mx, 0, 64, STREAM));
  tu_packW40KStm(wTiles, buf, mx, C, Lay<C>::NT, STREAM);
  packed.emplace(key, buf);
  return {buf, mx};
}
#endif

// x8: plane<C>()'s buffer, filled by lnPlaneK's e4m3 form.
// e8: the planes e4m3 (a byte an element, unscaled - what the FP8 contraction takes) where they are bf16 otherwise
template <int C>
inline bool run(uint8_t* x8, const half* wTiles, const std::string& key, const float* mask, void* a, void* b, half* t2,
                int n, int np, size_t cs, bool tr, bool e8,
                const __nv_bfloat16* pairBf = nullptr, const float* lnSc = nullptr, const float* lnOf = nullptr, int live = C) {
  if (!enabled() || (C != 320 && C != 384 && C != 448 && C != 512)) return false;
  using LY = Lay<C>;
  const size_t pp = (size_t)np * np, rowTiles = (pp + 63) / 64, ppAlloc = rowTiles * 64;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  const int G = std::max(1, sms / LY::NT);
#if LF_TINW90_FP8_C512
  const bool use256 = e8 && (pairBf != nullptr) &&
      (C == 320 || C == 384 || C == 448 ||
       (C == 512 && (((uintptr_t)a | (uintptr_t)b | (uintptr_t)t2 | (uintptr_t)pairBf | (uintptr_t)lnSc | (uintptr_t)lnOf) & 15) == 0));
#else
  const bool use256 = e8 && (pairBf != nullptr) && (C == 320 || C == 384 || C == 448);
#endif
  const bool direct = sms == 114 && !e8 && pp == cs && pp % 64 == 0;
  const bool vecGate = direct || use256;
  Params p{};
  if (x8) p.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, x8, { (uint64_t)C, (uint64_t)ppAlloc, 1 }, { (uint64_t)C, (uint64_t)ppAlloc * C }, { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mask = mask; p.a = a; p.b = b; p.t2 = t2; p.n = n; p.np = np; p.pp = (long long)pp; p.cs = (long long)cs; p.rowTiles = (int)rowTiles;
  p.T = tr; p.pair = pairBf; p.lnSc = lnSc; p.lnOf = lnOf; p.idle = (C - live) / 32;      // (tinw90Fp8K256* alone leave them out)

  // Only the original kernels read p.mw. A cold graph capture owns its
  // temporary allocation, so a discarded capture cannot publish a cache hit.
  uint8_t* captureW8 = nullptr;
  auto mapW8 = [&] {
    static LF_TLS std::map<std::string, uint8_t*> packed;
    static LF_TLS bool hooked = false;
    constexpr size_t bytes = (size_t)LY::NT * 128 * C;
    const std::string k = vecGate ? key + ".gate8" : key;
    auto it = packed.find(k);
    uint8_t* buf;
    if (it != packed.end()) {
      buf = it->second;
    } else {
      if (capturingNow()) {
        CK(cudaMallocFromPoolAsync(&captureW8, bytes + 64, heldPool(), STREAM));
        buf = captureW8;
      } else {
        if (!hooked) {
          FORGET_HOOKS.push_back([] {
            for (auto& v : packed) CK(cudaFreeAsync(v.second, STREAM));
            packed.clear();
          });
          hooked = true;
        }
        buf = poolAllocT<uint8_t>(bytes + 64);
        packed.emplace(k, buf);
      }
      auto* mx = reinterpret_cast<unsigned*>(buf + bytes);
      CK(cudaMemsetAsync(mx, 0, 64, STREAM));
      tu_packW8(wTiles, buf, mx, C, LY::NT, vecGate, STREAM);
    }
    p.mxBits = reinterpret_cast<unsigned*>(buf + bytes);
    p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, buf, {(uint64_t)C, (uint64_t)LY::NT * 128, 1},
                      {(uint64_t)C, (uint64_t)bytes}, {128, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  };
  auto finish = [&] {
    if (captureW8) CK(cudaFreeAsync(captureW8, STREAM));
    return true;
  };
  if (use256) {
#if LF_TINW90_FP8_C512
    if constexpr (C == 320 || C == 384 || C == 448 || C == 512) {
#else
    if constexpr (C == 320 || C == 384 || C == 448) {
#endif
#if LF_TINW90_FP8_C512
      const bool t2E8 = C == 512 ? gateBytes512(n, np) :
          toutw90::willUseFp8T2E8() && n >= h90TriMin() && (np % 8) == 0;
#else
      const bool t2E8 = toutw90::willUseFp8T2E8() && (n >= h90TriMin()) && ((np % 8) == 0);
#endif
#if LF_TINW90_W40K_STM
      if constexpr (C == 320 || C == 448 || (LF_W40K_384 && C == 384)) {
        if (t2E8) {
          const auto w = getPackedW40K<C>(wTiles, key);
          p.w40k = w.first;
          p.mxBits = w.second;
          if (p.w40k && !tr) {
            p.mt2 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, t2,
                               {(uint64_t)C, (uint64_t)pp, 1}, {(uint64_t)C, (uint64_t)pp * C},
                               {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_64B);
          }
        }
      }
#endif
#if LF_WIDE90_PRUNE_DEAD
      if constexpr (LF_TINW90_W40K_STM && (C == 320 || C == 448)) {
        if (!t2E8 || !p.w40k) return false;
      }
      if constexpr (C == 384) {
        if (!t2E8) return false;
      }
#endif
      if (!p.mxBits) mapW8();
      tu_launchRun8(C, 3, t2E8, e8, true, pairBf != nullptr, G, sms, p, nullptr, STREAM);
#if LF_TINW90_FP8_C512
      if constexpr (C == 512) CK(cudaGetLastError());
#endif
      toutw90::WIDE_T2_E8_PTR = t2E8 ? static_cast<const void*>(t2) : nullptr;
      if (t2E8) { e8Sat("trunk: wide triangle output gate", reinterpret_cast<const __nv_fp8_e4m3*>(t2), pp * C); }
      return finish();
    }
  }
  mapW8();
  if (direct) {
    PlaneParams d{};
    static_cast<Params&>(d) = p;
    auto planeMap = [&](void* dst) {
      return tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, dst, {cs, (uint64_t)C, 1},
                        {cs * 2, cs * C * 2}, {64, 32, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    };
    d.ma = planeMap(a); d.mb = planeMap(b);
    tu_launchRun8(C, 2, false, false, false, pairBf != nullptr, G, sms, p, &d, STREAM);
    return finish();
  }
  tu_launchRun8(C, 2, false, e8, false, pairBf != nullptr, G, sms, p, nullptr, STREAM);
  return finish();
}
#endif
}  // namespace tinw90
#if LF_TOUTW16_TIN16 && !defined(LF_TINW90_TU)
#include "touttin16_90.cuh"
#endif
