// tinw90.cuh - the WIDE pair's triangle-multiplication input on Hopper (sm_90a): triInGemmK's contract (triingemm.cuh) at 384 and
// 512 channels on wgmma. The LayerNorm'd padded plane X [pp][C] comes e4m3 at x16, the weights e4m3 in triInGemmK's tiles laid
// [NT][128 (n)][C (k)]. A block holds ONE weight tile for its whole life (C x 128 bytes: 64 KB at 512 channels) and streams
// 64-row tiles of the plane past it through a three-stage ring (C x 64 bytes a stage) - so a (row tile, weight tile) item costs
// one 32 KB load and C / 32 m64n128k32 products, where triInGemmK stages a 128 x 128 f16 tile of BOTH operands an item. A thread's
// accumulators hold a projection column and its gate (columns c and c + 32), so a = proj sigmoid(gate) mask is formed in
// registers, staged channel-major and stored 16 bytes a piece; the gating linear's tiles are stored f16 where they lie.
#pragma once
#include "gin90.cuh"
#include <cuda_fp8.h>

namespace tinw90 {
constexpr int R = 2, ST = 2, NTHR = R * 128;      // two warpgroups a block, each its own two-stage ring: one in its products while the other stores
template <int C> struct Lay {
  static constexpr int STG = C * 64, W_B = C * 128, OUT_B = 2 * 32 * 64 * 2;          // a stage, the weight tile, a warpgroup's a and b staging
  static constexpr int W_O = R * ST * STG, OUT_O = W_O + W_B, BAR_O = OUT_O + R * OUT_B, SMEM = BAR_O + 128 + 1024;
  static constexpr int NAB = C / 32, NT = NAB + C / 128;
};
static_assert(Lay<512>::SMEM <= 232448 && Lay<384>::SMEM <= 232448, "tinw90 shared memory");

struct Params {
  CUtensorMap mx;            // X e4m3 [ppAlloc][C]: dims {C, ppAlloc, 1}, box {128, 64, 1}, 128B swizzle
  CUtensorMap mw;            // the weight tiles e4m3 [NT x 128 (n)][C (k)]: dims {C, NT x 128, 1}, box {128, 128, 1}, 128B swizzle
  const float* mask;         // [n][n] or null
  void* a; void* b; half* t2;      // the planes: bf16, or (E8) e4m3 - a byte an element, for the FP8 contraction
  int n, np; long long pp, cs; int rowTiles; bool T;
  const unsigned* mxBits;    // the weight tiles' largest magnitude (a positive float's bits): the e4m3 scale is made from it
  float psc;                 // E8: the scale the a and b planes are written e4m3 at (planeScale(): the contraction divides by its square)
};

// THE PLANE'S SCALE. The LayerNorm'd plane was written e4m3 at x16 - saturation at 28 - and 30 (IntelliFold-2, OpenDDE-v2)
// to 214 (OpenDDE) of its values a million sat at the ceiling (LF_E8_SAT, 261 tokens). x4 holds 112
#ifndef LF_TINW_XSC
#define LF_TINW_XSC 4.f
#endif
constexpr float XSC = LF_TINW_XSC;
// f16 [pp][C] -> e4m3 at XSC (the LayerNorm'd plane; the rows past pp zero)
__global__ void planeE8K(const half* __restrict__ x, uint8_t* __restrict__ out, size_t e8) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= e8) return;
  const uint4 v = __ldg(reinterpret_cast<const uint4*>(x) + i);
  const half2* h = reinterpret_cast<const half2*>(&v);
  uint32_t w[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) { const float2 f = __half22float2(h[k]); const __nv_fp8x2_e4m3 q(make_float2(f.x * XSC, f.y * XSC)); w[k] = *reinterpret_cast<const uint16_t*>(&q); }
  reinterpret_cast<uint2*>(out)[i] = make_uint2(w[0] | (w[1] << 16), w[2] | (w[3] << 16));
}
// the largest power of two that keeps the weights inside e4m3 (448), from their largest magnitude
__device__ __forceinline__ float scaleOf(const unsigned* mxBits) {
  const float mx = __uint_as_float(__ldg(mxBits));
  return mx > 0.f ? exp2f(floorf(log2f(448.f / mx))) : 1.f;
}
__global__ void absMaxK(const half* __restrict__ w, unsigned* __restrict__ mxBits, size_t e) {
  float m = 0.f;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < e; i += (size_t)gridDim.x * blockDim.x) m = fmaxf(m, fabsf(__half2float(w[i])));
  for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
  if ((threadIdx.x & 31) == 0) atomicMax(mxBits, __float_as_uint(m));
}
// triInGemmK's f16 tiles [NT][C (k)][128 (n)] -> e4m3 [NT][128 (n)][C (k)] at that scale
__global__ void packK(const half* __restrict__ w, uint8_t* __restrict__ out, int C, int NT, const unsigned* __restrict__ mxBits, bool vectorGate = false) {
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

#if LF_GIN90
template <int... Ks> __device__ __forceinline__ void slab(float (&acc)[64], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  (tr90::mmaSS8<Ks * 32>(acc, alo, ahi, blo, bhi), ...);
}
template <int C, int S> __device__ __forceinline__ void slabs(float (&acc)[64], uint32_t aU, uint32_t wU) {
  if constexpr (S < C / 128) {
    const uint64_t da = tr90::desc(aU + S * 8192), db = tr90::desc(wU + S * 16384);
    slab<0, 1, 2, 3>(acc, (uint32_t)da, (uint32_t)(da >> 32), (uint32_t)db, (uint32_t)(db >> 32));
    slabs<C, S + 1>(acc, aU, wU);
  }
}
__device__ __forceinline__ uint32_t e8x2(float lo, float hi) { unsigned short r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo)); return r; }
__device__ __forceinline__ uint32_t packB2(float lo, float hi) { uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
#endif

template <int C, bool E8 = false>
__global__ void __launch_bounds__(NTHR, 1) tinw90K(const __grid_constant__ Params p) {
#if LF_GIN90
  using namespace tr90;
  using LY = Lay<C>;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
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
  const float inv = 1.f / (XSC * scaleOf(p.mxBits));
  if (tid == 0) {
    for (int s = 0; s < R * ST + 2; ++s) barInit(reinterpret_cast<uint64_t*>(smem + LY::BAR_O) + s, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  auto issue = [&](int it) {             // this warpgroup's item `it` into its stage it % ST
    const int st = it % ST;
    barExpect(full + st, LY::STG);
#pragma unroll
    for (int s = 0; s < C / 128; ++s) tma3(su(sS) + st * LY::STG + s * 8192, &p.mx, full + st, 128 * s, (grp + (it * R + wg) * G) * 64);
  };
  if (tid == 0) {
    barExpect(wBar, LY::W_B);
#pragma unroll
    for (int s = 0; s < C / 128; ++s) tma3(su(sW) + s * 16384, &p.mw, wBar, 128 * s, t * 128);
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
#pragma unroll
    for (int i = 0; i < 64; ++i) { acc[i] = 0.f; }
    fenceF(acc);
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
            const uint32_t e0 = e8x2(acc[4 * jj] * inv * ga0 * m0 * p.psc, acc[4 * jj + 1] * inv * gb0 * m0 * p.psc);
            const uint32_t e1 = e8x2(acc[4 * jj + 2] * inv * ga1 * m1 * p.psc, acc[4 * jj + 3] * inv * gb1 * m1 * p.psc);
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
        if (qa < p.pp) *reinterpret_cast<half2*>(p.t2 + ra * C + c0 + j * 8) = __floats2half2_rn(acc[4 * j] * inv, acc[4 * j + 1] * inv);
        if (qb < p.pp) *reinterpret_cast<half2*>(p.t2 + rb * C + c0 + j * 8) = __floats2half2_rn(acc[4 * j + 2] * inv, acc[4 * j + 3] * inv);
      }
    }
  }
  // (a block whose first warpgroup had no item still lets the second go)
  if (wg == 0 && wt == 0 && nIt == 0) barArrive(goBar);
#endif
}

// ---- the second form: ROW TILES resident, the weights streamed. tinw90K reads the plane once a weight tile (20 times at 512
// channels) and those reads come from memory, not L2 - the kernel sat at the memory's rate. Here each warpgroup holds one 64-row
// tile of the plane for all NT weight tiles, and the weight tiles (2.6 MB in all: they stay in L2) go by in a two-stage ring the
// two warpgroups SHARE - the first uses a stage, then the second, which refills it - so one is in its products while the other
// is in its epilogue. The plane is read once a call.
template <int C> struct LayR {
  static constexpr int W_B = C * 128, A_B = C * 64, OUT_B = 2 * 32 * 64 * 2;
  static constexpr int A_O = 2 * W_B, OUT_O = A_O + 2 * A_B, BAR_O = OUT_O + 2 * OUT_B, SMEM = BAR_O + 128 + 1024;
  static constexpr int NAB = C / 32, NT = NAB + C / 128;
};
static_assert(LayR<512>::SMEM <= 232448 && LayR<384>::SMEM <= 232448, "tinw90R shared memory");

struct PlaneParams : Params { CUtensorMap ma, mb; };
template <int C, bool E8 = false, class P = Params>
__global__ void __launch_bounds__(256, 1) tinw90RK(const __grid_constant__ P p) {
#if LF_GIN90
  using namespace tr90;
  using LY = LayR<C>;
  constexpr bool DIRECT = std::is_same_v<P, PlaneParams>;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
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
  const float inv = 1.f / (XSC * scaleOf(p.mxBits));
  if (tid == 0) {
    for (int s = 0; s < 6; ++s) barInit(bars + s, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  auto issueW = [&](int w) {         // weight load w (tile w % NT) into stage w % 2
    const int st = w & 1, t = w % LY::NT;
    barExpect(wFull + st, LY::W_B);
#pragma unroll
    for (int s = 0; s < C / 128; ++s) tma3(su(smem) + st * LY::W_B + s * 16384, &p.mw, wFull + st, 128 * s, t * 128);
  };
  auto issueA = [&](int it) {
    barExpect(aFull, LY::A_B);
#pragma unroll
    for (int s = 0; s < C / 128; ++s) tma3(su(sA) + s * 8192, &p.mx, aFull, 128 * s, (me + G * (2 * it + wg)) * 64);
  };
  if (tid == 0) { for (int w = 0; w < 2 && w < L; ++w) issueW(w); }
  if (wt == 0 && nItMe > 0) issueA(0);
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
      barWait(aFull, it & 1);
    }
    for (int t = 0; t < LY::NT; ++t) {
      const int w = it * LY::NT + t, st = w & 1;
      const uint32_t par = (uint32_t)(w >> 1) & 1u;
      if (wg == 1 && !mine) break;                   // (nothing left for the second warpgroup: the first refills the stages itself)
      barWait(wFull + st, par);
      if (wg == 1) barWait(d0 + st, par);            // after the first warpgroup's products on this stage
      float acc[64];
#pragma unroll
      for (int i = 0; i < 64; ++i) { acc[i] = 0.f; }
      fenceF(acc);
      wgFence();
      slabs<C, 0>(acc, su(sA), su(smem) + st * LY::W_B);
      wgCommit();
      wgWait0();
      fenceF(acc);
      barSync(1 + wg);
      if (wt == 0) {
        if (wg == 0) {
          barArrive(d0 + st);
          if (!both && w + 2 < L) issueW(w + 2);     // (alone on this row-tile pair: refill here)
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
            if (qa < p.pp) *reinterpret_cast<uint4*>(p.t2 + ra * C + c0 + j * 32) = va;
            if (qb < p.pp) *reinterpret_cast<uint4*>(p.t2 + rb * C + c0 + j * 32) = vb;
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
              const uint32_t e0 = e8x2(acc[4 * jj] * inv * ga0 * m0 * p.psc, acc[4 * jj + 1] * inv * gb0 * m0 * p.psc);
              const uint32_t e1 = e8x2(acc[4 * jj + 2] * inv * ga1 * m1 * p.psc, acc[4 * jj + 3] * inv * gb1 * m1 * p.psc);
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
          if (qa < p.pp) *reinterpret_cast<half2*>(p.t2 + ra * C + c0 + j * 8) = __floats2half2_rn(acc[4 * j] * inv, acc[4 * j + 1] * inv);
          if (qb < p.pp) *reinterpret_cast<half2*>(p.t2 + rb * C + c0 + j * 8) = __floats2half2_rn(acc[4 * j + 2] * inv, acc[4 * j + 3] * inv);
        }
      }
    }
  }
  if constexpr (DIRECT) {
    if (wt == 0) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
  }
#endif
}

// where it runs: a Hopper card, C 384 or 512 (AF3_TINW90=0 for triInGemmK). X: the LayerNorm'd plane f16 [pp][C]; wTiles: triInGemmK's
// (fp8TriHopper, not hopperKernels: the kernel multiplies an e4m3 plane by e4m3 weights whatever its output planes are, and
// under --no-fp8 it ran all the same - the 16-bit column of the wide models was not 16-bit until 2026-12-13)
inline bool enabled() { static const bool on = fp8TriHopper() && !(getenv("AF3_TINW90") && !atoi(getenv("AF3_TINW90"))); return on; }
// the plane's buffer where the kernel will run ([rowTiles x 64][C] bytes, the rows past pp zero), else null
// THE e4m3 PLANES' SCALE. Written unscaled, a third of OpenDDE's plane values were exact zeros and a fifth sat below e4m3's
// smallest normal (2^-6): LF_E8_SAT's low end. AF3_TINW_PSC; LAST_PSC tells the caller what the planes it holds were written at
// (x4: OpenDDE at 783 tokens, the mean pLDDT of ten samples 89.00 at x1, 89.09 at x4, 89.13 at x16 - where 40 values a
// million reach the ceiling - and 88.80 at x64; below the smallest normal 23% / 12% / 6% / 3%)
inline float planeScale() { static const float s = getenv("AF3_TINW_PSC") ? (float)atof(getenv("AF3_TINW_PSC")) : 4.f; return s; }
inline LF_TLS float LAST_PSC = 1.f;
template <int C>
inline uint8_t* plane(size_t pp) {
  if (!enabled() || (C != 384 && C != 512)) return nullptr;
  const size_t ppAlloc = (pp + 63) / 64 * 64;
  uint8_t* x8 = scratch<uint8_t>("tinw90.x8", ppAlloc * C);
  if (ppAlloc > pp) CK(cudaMemsetAsync(x8 + pp * C, 0, (ppAlloc - pp) * C, STREAM));
  return x8;
}
// x8: plane<C>()'s buffer, filled by lnPlaneK's e4m3 form.
// e8: the planes e4m3 (a byte an element, unscaled - what the FP8 contraction takes) where they are bf16 otherwise
template <int C>
inline bool run(uint8_t* x8, const half* wTiles, const std::string& key, const float* mask, void* a, void* b, half* t2,
                int n, int np, size_t cs, bool tr, bool e8) {
  if (!enabled() || (C != 384 && C != 512)) return false;
  using LY = Lay<C>;
  const size_t pp = (size_t)np * np, rowTiles = (pp + 63) / 64, ppAlloc = rowTiles * 64;
  static LF_TLS std::map<std::string, std::pair<uint8_t*, unsigned*>> packed;   // (a derived weight: forgotten with the others)
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { for (auto& [k, v] : packed) { CK(cudaFreeAsync(v.first, STREAM)); CK(cudaFreeAsync(v.second, STREAM)); } packed.clear(); }); hooked = true; }
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  const int G = std::max(1, sms / LY::NT);
  // (AF3_TINW_FORM=1: the first form - a weight tile resident, the plane streamed)
  static const int form = getenv("AF3_TINW_FORM") ? atoi(getenv("AF3_TINW_FORM")) : 2;
  const bool direct = sms == 114 && form == 2 && !e8 && pp == cs && pp % 64 == 0;
  auto& w8 = packed[direct ? key + ".gate8" : key];
  if (!w8.first) {
    const size_t e = (size_t)LY::NT * 128 * C;
    w8.first = poolAllocT<uint8_t>(e); w8.second = poolAllocT<unsigned>(16);
    CK(cudaMemsetAsync(w8.second, 0, 64, STREAM));
    absMaxK<<<256, 256, 0, STREAM>>>(wTiles, w8.second, e);
    packK<<<(unsigned)((e + 255) / 256), 256, 0, STREAM>>>(wTiles, w8.first, C, LY::NT, w8.second, direct);
  }
  Params p;
  p.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, x8, { (uint64_t)C, (uint64_t)ppAlloc, 1 }, { (uint64_t)C, (uint64_t)ppAlloc * C }, { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w8.first, { (uint64_t)C, (uint64_t)LY::NT * 128, 1 }, { (uint64_t)C, (uint64_t)LY::NT * 128 * C }, { 128, 128, 1 },
                    CU_TENSOR_MAP_SWIZZLE_128B);
  p.mask = mask; p.a = a; p.b = b; p.t2 = t2; p.n = n; p.np = np; p.pp = (long long)pp; p.cs = (long long)cs; p.rowTiles = (int)rowTiles;
  p.mxBits = w8.second; p.T = tr;
  p.psc = e8 ? planeScale() : 1.f; LAST_PSC = p.psc;
  if (form == 2) {
    using LR = LayR<C>;
    static LF_TLS bool attrR = false, attrR8 = false;
    const unsigned gridR = (unsigned)std::min((int)rowTiles, sms);
    if (direct) {
      PlaneParams d{};
      static_cast<Params&>(d) = p;
      auto planeMap = [&](void* dst) {
        return tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, dst, {cs, (uint64_t)C, 1},
                          {cs * 2, cs * C * 2}, {64, 32, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
      };
      d.ma = planeMap(a); d.mb = planeMap(b);
      constexpr size_t bytes = LR::SMEM + 2 * LR::OUT_B;
      static_assert(bytes <= 232448, "tinw90R direct shared memory");
      static LF_TLS bool attrD = false;
      if (!attrD) { smemAttrNamed((tinw90RK<C, false, PlaneParams>), bytes, "tinw90RK<direct>"); attrD = true; }
      tinw90RK<C, false, PlaneParams><<<gridR, 256, bytes, STREAM>>>(d);
      return true;
    }
    if (e8) {
      if (!attrR8) { smemAttrNamed((tinw90RK<C, true>), (size_t)LR::SMEM, "tinw90::tinw90RK<e4m3>"); attrR8 = true; }
      tinw90RK<C, true><<<gridR, 256, LR::SMEM, STREAM>>>(p);
    } else {
      if (!attrR) { smemAttrNamed((tinw90RK<C>), (size_t)LR::SMEM, "tinw90::tinw90RK"); attrR = true; }
      tinw90RK<C><<<gridR, 256, LR::SMEM, STREAM>>>(p);
    }
    return true;
  }
  static LF_TLS bool attr = false, attr8 = false;
  if (e8) {
    if (!attr8) { smemAttrNamed((tinw90K<C, true>), (size_t)LY::SMEM, "tinw90::tinw90K<e4m3>"); attr8 = true; }
    tinw90K<C, true><<<(unsigned)(G * LY::NT), NTHR, LY::SMEM, STREAM>>>(p);
  } else {
    if (!attr) { smemAttrNamed((tinw90K<C>), (size_t)LY::SMEM, "tinw90::tinw90K"); attr = true; }
    tinw90K<C><<<(unsigned)(G * LY::NT), NTHR, LY::SMEM, STREAM>>>(p);
  }
  return true;
}
}  // namespace tinw90
