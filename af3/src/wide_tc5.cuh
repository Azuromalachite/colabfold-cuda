// wide_tc5.cuh - the wide pairs' (256 channels and more) kernels on the B200's tcgen05 tensor cores (sm_100a).
//
// gluTc: glu80.cuh's folded widening (gated = silu(LN(x) W1a) * (LN(x) W1b), x a bf16 pair of any width a multiple of 64) on the
// B200's tcgen05 tensor cores (sm_100a), where it ran on mma.sync: the same operands (gamma W1 in bf16, glu80::folded's column order),
// sums in f32, statistics and epilogue.
//
// Two blocks are one tensor core (cta_group::2): a tile is 256 rows x 256 weight columns (128 of W1a's and the matching 128 of
// W1b's), each block holding 128 of the rows and 128 of the columns. So a wide pair's weight tile (128 columns x C, 80 KB at 320
// channels, 128 KB at 512) fits beside the ring, and it is HELD while the pair streams past in 64-channel chunks (glu90res.cuh's
// form and its division of the work: q pairs of blocks a column group sweeping the rows in step, the rest sharing every group's
// last rows). The even block issues the products; the results are double buffered in tensor memory (256 columns each), each
// block's four epilogue warps taking its own 128 rows.
#pragma once
#include "kshard.h"

namespace glutc {
using namespace tc5a;
constexpr int NS_MAX = 8, NTHR = 192;     // (warps 0-3 the epilogue, 4 the loads, 5 the products)
struct Params {
  CUtensorMap mx, mw;                       // the pair and the weights, boxes of 64 channels x 128 rows
  const float2* st; const float *cs, *bs;   // the rows' (mean, 1 / deviation); the columns' sums and beta W1
  __nv_bfloat16* out;
  long long rows;
  int I, kch, ns, groups, tilesM, q, left, R1;
};
// shared memory: the weights [kch][128 columns][128 B], the ring [ns][128 rows][128 B], this group's columns' sums and betas, barriers
__host__ __device__ constexpr uint32_t wBytes(int kch) { return (uint32_t)kch * 16384; }
__host__ __device__ constexpr uint32_t smemBytes(int kch, int ns) { return (uint32_t)(kch + ns) * 16384 + 2048 + 512; }
__host__ __device__ constexpr uint32_t idescB(int M, int N) { return (1u << 7) | (1u << 10) | idesc(M, N); }   // (both operands bf16)

#if LF_TC5A
__device__ __forceinline__ void mma2(uint32_t d, uint64_t a, uint64_t b, uint32_t id, bool acc) {
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p;\n\t}\n"
               :: "r"(d), "l"(a), "l"(b), "r"(id), "r"((uint32_t)acc) : "memory");
}
// the products so far, arriving on m's offset in both blocks
__device__ __forceinline__ void commit2(uint64_t* m) {
  asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;" :: "r"(sa(m)), "h"((uint16_t)3) : "memory");
}
__device__ __forceinline__ void arriveEven(uint64_t* m) {
  asm volatile("{\n\t.reg .b32 a;\n\tmapa.shared::cluster.u32 a, %0, 0;\n\tmbarrier.arrive.release.cluster.shared::cluster.b64 _, [a];\n\t}\n" :: "r"(sa(m)) : "memory");
}
#endif
__device__ __forceinline__ float sigm(float g) { return 1.f / (1.f + __expf(-g)); }

__global__ void __launch_bounds__(NTHR, 1) gluTc(const __grid_constant__ Params p)
#if LF_OWN(1)
{
#if LF_TC5A
  extern __shared__ __align__(1024) unsigned char sm[];
  const int KCH = p.kch, NS = p.ns;
  unsigned char *Wm = sm, *X = sm + wBytes(KCH);
  float* col = reinterpret_cast<float*>(X + (uint32_t)NS * 16384);       // [256] sums, [256] betas
  uint64_t* bar = reinterpret_cast<uint64_t*>(col + 512);
  uint64_t *xFull = bar, *xFree = bar + NS_MAX, *xBoth = bar + 2 * NS_MAX, *wFull = bar + 3 * NS_MAX, *wBoth = wFull + 1,
           *dFull = wFull + 2, *dFree = dFull + 2;
  uint32_t& tmBase = *reinterpret_cast<uint32_t*>(bar + 40);      // (in the dynamic part: a static variable counts against the same 227 KB)
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rank = blockIdx.x & 1, id = blockIdx.x >> 1;
  if (warp == 5) {
    asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(sa(&tmBase)) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;" ::: "memory");
  }
  if (tid == 0) {
    for (int i = 0; i < NS; ++i) { barInit(xFull + i, 1); barInit(xFree + i, 1); barInit(xBoth + i, 2); }
    barInit(wFull, 1); barInit(wBoth, 2);
    for (int i = 0; i < 2; ++i) { barInit(dFull + i, 1); barInit(dFree + i, 8); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  fenceBefore();
  __syncthreads();
  ptc::clusterSync();
  fenceAfter();
  const uint32_t tm = tmBase, base = sa(sm);
  // this pair of blocks' segments (a column group, its first row tile, the stride, the count): one, or a stretch of the groups' tails
  const int own = p.q * p.groups, tail = p.tilesM - p.R1;
  long long lo = 0, hi = 1;
  if (id >= own) { const long long tot = (long long)p.groups * tail; lo = tot * (id - own) / p.left; hi = tot * (id - own + 1) / p.left; }
  int tl = 0, seg = 0;            // tiles and segments so far: the barriers' phases run on across the segments
  while (lo < hi) {
    int g, m0, step, cnt;
    if (id < own) { g = id % p.groups; m0 = id / p.groups; step = p.q; cnt = m0 < p.R1 ? (p.R1 - m0 + p.q - 1) / p.q : 0; lo = hi; }
    else {
      g = (int)(lo / tail); const int r = (int)(lo % tail);
      cnt = (int)(hi - lo < tail - r ? hi - lo : tail - r); m0 = p.R1 + r; step = 1; lo += cnt;
    }
    if (warp == 4) {
      if (lane == 0) {
        int seq = tl * KCH;
        // (the last chunk's products are the last to read the held weights)
        if (seg) barWait(xFree + (seq - 1) % NS, ((seq - 1) / NS) & 1);
        barExpect(wFull, wBytes(KCH));
        for (int k = 0; k < KCH; ++k) tma3(Wm + k * 16384, &p.mw, 64 * k, 256 * g + 128 * rank, 0, wFull);
        for (int i = 0; i < cnt; ++i)
          for (int k = 0; k < KCH; ++k, ++seq) {
            const int s = seq % NS;
            if (seq >= NS) barWait(xFree + s, (seq / NS - 1) & 1);
            barExpect(xFull + s, 16384);
            tma3(X + s * 16384, &p.mx, 64 * k, (m0 + i * step) * 256 + 128 * rank, 0, xFull + s);
          }
      }
    } else if (warp == 5) {
      if (lane == 0 && rank == 1) {       // (the odd block tells the even one what it holds)
        barWait(wFull, seg & 1); arriveEven(wBoth);
        for (int seq = tl * KCH; seq < (tl + cnt) * KCH; ++seq) { barWait(xFull + seq % NS, (seq / NS) & 1); arriveEven(xBoth + seq % NS); }
      }
      if (lane == 0 && rank == 0) {
        constexpr uint32_t ID = idescB(256, 256);
        barWait(wFull, seg & 1); arriveEven(wBoth); barWait(wBoth, seg & 1);
        int seq = tl * KCH;
        for (int i = 0; i < cnt; ++i) {
          const int t = tl + i, b = t & 1;
          if (t >= 2) barWait(dFree + b, ((t - 2) >> 1) & 1);
          for (int k = 0; k < KCH; ++k, ++seq) {
            const int s = seq % NS;
            barWait(xFull + s, (seq / NS) & 1); arriveEven(xBoth + s); barWait(xBoth + s, (seq / NS) & 1);
            fenceAfter();
            const uint32_t xa = base + wBytes(KCH) + s * 16384, wa = base + k * 16384;
#pragma unroll
            for (int j = 0; j < 4; ++j)
              mma2(tm + 256 * b, sdesc(xa + 32 * j, 16, 1024, SW128), sdesc(wa + 32 * j, 16, 1024, SW128), ID, k + j > 0);
            commit2(xFree + s);
          }
          commit2(dFull + b);
        }
      }
    } else {
      // (warps 0-3: a warp reads the tensor-memory lanes of its own quarter of the SM, warp % 4's)
      const int rl = tid;
      const uint32_t lane0 = (uint32_t)(warp * 32) << 16;
      for (int c = tid; c < 256; c += 128) { col[c] = p.cs[256 * g + c]; col[256 + c] = p.bs[256 * g + c]; }
      asm volatile("barrier.cta.sync 1, 128;" ::: "memory");
      for (int i = 0; i < cnt; ++i) {
        const int t = tl + i, b = t & 1;
        const long long row = (long long)(m0 + i * step) * 256 + 128 * rank + rl;
        const bool in = row < p.rows;
        const float2 s = in ? p.st[row] : make_float2(0.f, 0.f);
        __nv_bfloat16* o = p.out + row * p.I + 128 * g;
        barWait(dFull + b, (t >> 1) & 1);
        fenceAfter();
        for (int j = 0; j < 4; ++j) {
          uint32_t av[32], bv[32];
          ld32(tm + 256 * b + 64 * j + lane0, av); ld32(tm + 256 * b + 64 * j + 32 + lane0, bv);
          ldWait();
          if (j == 3) { fenceBefore(); __syncwarp(); if (lane == 0) arriveEven(dFree + b); }
          uint32_t w[16];
#pragma unroll
          for (int e = 0; e < 32; e += 2) {
            const float2 ca = *reinterpret_cast<const float2*>(col + 64 * j + e), cb = *reinterpret_cast<const float2*>(col + 64 * j + 32 + e);
            const float2 ba = *reinterpret_cast<const float2*>(col + 256 + 64 * j + e), bb = *reinterpret_cast<const float2*>(col + 256 + 64 * j + 32 + e);
            const float a0 = fmaf(s.y, __uint_as_float(av[e]) - s.x * ca.x, ba.x), a1 = fmaf(s.y, __uint_as_float(av[e + 1]) - s.x * ca.y, ba.y);
            const float b0 = fmaf(s.y, __uint_as_float(bv[e]) - s.x * cb.x, bb.x), b1 = fmaf(s.y, __uint_as_float(bv[e + 1]) - s.x * cb.y, bb.y);
            const __nv_bfloat162 h = __floats2bfloat162_rn(a0 * sigm(a0) * b0, a1 * sigm(a1) * b1);
            w[e / 2] = *reinterpret_cast<const uint32_t*>(&h);
          }
          if (in) {
#pragma unroll
            for (int u = 0; u < 4; ++u) reinterpret_cast<uint4*>(o + 32 * j)[u] = make_uint4(w[4 * u], w[4 * u + 1], w[4 * u + 2], w[4 * u + 3]);
          }
        }
      }
      asm volatile("barrier.cta.sync 1, 128;" ::: "memory");     // (the sums and betas are the next group's from here)
    }
    tl += cnt; ++seg;
  }
  fenceBefore();
  __syncthreads();
  ptc::clusterSync();
  if (warp == 5) {
    fenceAfter();
    asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, 512;" :: "r"(tm) : "memory");
  }
#endif
}
#else
;
#endif

// where the pair transition takes this in place of the kernels built for one width (fused256.cuh's transitionUpK): 1.7 to 1.9 times
// glu80::upK's speed at 192 to 512 channels, 200,000 rows to a million
inline bool use(int C, int I, size_t rows) { return ready() && C >= 256 && C <= 512 && C % 64 == 0 && I % 128 == 0 && rows >= 16384; }
inline int smCount() {
  static LF_TLS int sms = 0;
  if (!sms) { int dev; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev)); }
  return sms;
}

// f: glu80::folded's weight, sums and betas; st: rowStatsK's. False: not this card's, or a call too small for every column group's pair
inline bool run(const __nv_bfloat16* x, size_t rows, int C, int I, const __nv_bfloat16* w, const float* cs, const float* bs, const float2* st,
                __nv_bfloat16* out) {
  if (!ready() || C % 64 || C > 512 || I % 128 || !rows) return false;
  Params a;
  a.st = st; a.cs = cs; a.bs = bs; a.out = out; a.rows = (long long)rows; a.I = I; a.kch = C / 64;
  a.ns = std::min(NS_MAX, (int)((232448 - smemBytes(0, 0)) / 16384) - a.kch);
  const int pairs = smCount() / 2;
  a.groups = 2 * I / 256; a.tilesM = (int)((rows + 255) / 256); a.q = pairs / a.groups;
  if (!a.q || a.tilesM < 4 * a.q) return false;
  a.left = pairs - a.q * a.groups;
  a.R1 = a.left ? (int)((long long)a.tilesM * (a.q * a.groups) / pairs) : a.tilesM;
  a.R1 = std::min(a.tilesM, (a.R1 + a.q - 1) / a.q * a.q);
  if (a.R1 == a.tilesM) a.left = 0;
  a.mx = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, x, { (uint64_t)C, rows, 1 }, { (uint64_t)C * 2, rows * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  a.mw = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, w, { (uint64_t)C, (uint64_t)2 * I, 1 }, { (uint64_t)C * 2, (uint64_t)2 * I * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  static LF_TLS bool attr = false;
  if (!attr) { smemAttrNamed(gluTc, (size_t)smemBytes(8, 6), "glutc::gluTc"); attr = true; }
  cudaLaunchConfig_t cfg = {}; cfg.gridDim = dim3((unsigned)(2 * (a.q * a.groups + a.left))); cfg.blockDim = dim3(NTHR);
  cfg.dynamicSmemBytes = smemBytes(a.kch, a.ns); cfg.stream = STREAM;
  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = 2; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  CK(cudaLaunchKernelEx(&cfg, gluTc, a));
  CK(cudaGetLastError());
  return true;
}

// ---- triWideTc: the triangle multiplication's input kernel at a wide pair (triIn256K's FP8-plane form: a and b = projection x
// sigmoid(gate) x mask in e4m3 planes, the gating linear's output t2 in f16) in gluTc's form: two blocks hold a weight tile and stream
// the LayerNorm'd pair past it. LN(x) is made here, in f16, a 64-channel chunk at a time in the chunk's own ring stage (warps 4-7),
// from the rows' statistics (glu80::rowStatsK): the operands and the sums are triIn256K's. Column groups: C / 64 of 128 projection
// columns (the even block's: column 2c is a's channel c, 2c + 1 b's) and their 128 gate columns (the odd block's), then the gating
// linear's, 256 a group (zeros past C). A tile is eight runs of 32 along rows of the padded grid, four a
// block, each its own load, LN and epilogue warp (one run of 128 a block left tiles at 400 tokens a fifth empty).
struct TriParams {
  CUtensorMap mx, mp, mg, ml;               // the pair [i][j][C] (transposed: the incoming direction's), the three weights [columns][C]
  const float2* st; const float *mask, *scale, *offset;
  uint8_t *a8, *b8; half* t2;
  size_t cs;
  int n, np, C, T, kch, ns, abGroups, groups, tilesM, q, left, R1;
};
__host__ __device__ constexpr uint32_t triSmem(int kch, int ns) { return (uint32_t)(kch + ns) * 16384 + 4096 + 512; }
constexpr int TRI_NTHR = 320;     // (warps 0-3 the epilogue, 4-7 LN(x), 8 the loads, 9 the products)
__global__ void __launch_bounds__(TRI_NTHR, 1) triWideTc(const __grid_constant__ TriParams p)
#if LF_OWN(1)
{
#if LF_TC5A
  extern __shared__ __align__(1024) unsigned char sm[];
  const int KCH = p.kch, NS = p.ns;
  unsigned char *Wm = sm, *X = sm + wBytes(KCH);
  float* lnS = reinterpret_cast<float*>(X + (uint32_t)NS * 16384);       // [512] scales, [512] offsets
  uint64_t* bar = reinterpret_cast<uint64_t*>(lnS + 1024);
  uint64_t *xFull = bar, *xFree = bar + NS_MAX, *xNorm = bar + 2 * NS_MAX, *xBoth = bar + 3 * NS_MAX, *wFull = bar + 4 * NS_MAX,
           *wBoth = wFull + 1, *dFull = wFull + 2, *dFree = dFull + 2;
  uint32_t& tmBase = *reinterpret_cast<uint32_t*>(bar + 48);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rank = blockIdx.x & 1, id = blockIdx.x >> 1;
  if (warp == 9) {
    asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(sa(&tmBase)) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;" ::: "memory");
  }
  if (tid == 0) {
    for (int i = 0; i < NS; ++i) { barInit(xFull + i, 1); barInit(xFree + i, 1); barInit(xNorm + i, 4); barInit(xBoth + i, 2); }
    barInit(wFull, 1); barInit(wBoth, 2);
    for (int i = 0; i < 2; ++i) { barInit(dFull + i, 1); barInit(dFree + i, 8); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  for (int c = tid; c < p.C; c += TRI_NTHR) { lnS[c] = p.scale[c]; lnS[512 + c] = p.offset[c]; }
  fenceBefore();
  __syncthreads();
  ptc::clusterSync();
  fenceAfter();
  const uint32_t tm = tmBase, base = sa(sm);
  const int nbt = (p.np + 31) / 32;
  // row tile m, run w of this block: grid row i, from column b0 (past the last grid row in the last tile: zeros, not stored)
  auto runOf = [&](int m, int w, int& i, int& b0) { const int u = 8 * m + 4 * rank + w; i = u / nbt; b0 = (u % nbt) * 32; };
  const int own = p.q * p.groups, tail = p.tilesM - p.R1;
  long long lo = 0, hi = 1;
  if (id >= own) { const long long tot = (long long)p.groups * tail; lo = tot * (id - own) / p.left; hi = tot * (id - own + 1) / p.left; }
  int tl = 0, seg = 0;
  while (lo < hi) {
    int g, m0, step, cnt;
    if (id < own) { g = id % p.groups; m0 = id / p.groups; step = p.q; cnt = m0 < p.R1 ? (p.R1 - m0 + p.q - 1) / p.q : 0; lo = hi; }
    else {
      g = (int)(lo / tail); const int r = (int)(lo % tail);
      cnt = (int)(hi - lo < tail - r ? hi - lo : tail - r); m0 = p.R1 + r; step = 1; lo += cnt;
    }
    if (warp == 8) {
      if (lane == 0) {
        int seq = tl * KCH;
        if (seg) barWait(xFree + (seq - 1) % NS, ((seq - 1) / NS) & 1);
        barExpect(wFull, wBytes(KCH));
        const bool ab = g < p.abGroups;
        const CUtensorMap* mw = ab ? (rank ? &p.mg : &p.mp) : &p.ml;
        const int w0 = ab ? 128 * g : 256 * (g - p.abGroups) + 128 * rank;
        for (int k = 0; k < KCH; ++k) tma3(Wm + k * 16384, mw, 64 * k, w0, 0, wFull);
        for (int t = 0; t < cnt; ++t) {
          int i[4], b0[4];
          for (int w = 0; w < 4; ++w) runOf(m0 + t * step, w, i[w], b0[w]);
          for (int k = 0; k < KCH; ++k, ++seq) {
            const int s = seq % NS;
            if (seq >= NS) barWait(xFree + s, (seq / NS - 1) & 1);
            barExpect(xFull + s, 16384);
            for (int w = 0; w < 4; ++w) tma3(X + s * 16384 + w * 4096, &p.mx, 64 * k, b0[w], i[w], xFull + s);
          }
        }
      }
    } else if (warp == 9) {
      if (lane == 0 && rank == 1) {
        barWait(wFull, seg & 1); arriveEven(wBoth);
        for (int seq = tl * KCH; seq < (tl + cnt) * KCH; ++seq) { barWait(xNorm + seq % NS, (seq / NS) & 1); arriveEven(xBoth + seq % NS); }
      }
      if (lane == 0 && rank == 0) {
        constexpr uint32_t ID = idesc(256, 256);
        barWait(wFull, seg & 1); arriveEven(wBoth); barWait(wBoth, seg & 1);
        int seq = tl * KCH;
        for (int i = 0; i < cnt; ++i) {
          const int t = tl + i, b = t & 1;
          if (t >= 2) barWait(dFree + b, ((t - 2) >> 1) & 1);
          for (int k = 0; k < KCH; ++k, ++seq) {
            const int s = seq % NS;
            barWait(xNorm + s, (seq / NS) & 1); arriveEven(xBoth + s); barWait(xBoth + s, (seq / NS) & 1);
            fenceAfter();
            const uint32_t xa = base + wBytes(KCH) + s * 16384, wa = base + k * 16384;
#pragma unroll
            for (int j = 0; j < 4; ++j)
              mma2(tm + 256 * b, sdesc(xa + 32 * j, 16, 1024, SW128), sdesc(wa + 32 * j, 16, 1024, SW128), ID, k + j > 0);
            commit2(xFree + s);
          }
          commit2(dFull + b);
        }
      }
    } else if (warp >= 4) {
      // LN(x) in the chunk's own stage, a thread a row
      const int rl = tid - 128;
      int seq = tl * KCH;
      for (int t = 0; t < cnt; ++t) {
        int i, b0; runOf(m0 + t * step, warp - 4, i, b0);
        const int j = b0 + lane;
        const float2 s = i < p.n && j < p.n ? p.st[p.T ? (size_t)j * p.n + i : (size_t)i * p.n + j] : make_float2(0.f, 0.f);
        for (int k = 0; k < KCH; ++k, ++seq) {
          const int sg = seq % NS;
          barWait(xFull + sg, (seq / NS) & 1);
          uint4* row = reinterpret_cast<uint4*>(X + sg * 16384 + rl * 128);
#pragma unroll 2
          for (int c = 0; c < 8; ++c) {
            uint4 w = row[c ^ (rl & 7)];
            const float4 s0 = *reinterpret_cast<const float4*>(lnS + 64 * k + 8 * c), s1 = *reinterpret_cast<const float4*>(lnS + 64 * k + 8 * c + 4);
            const float4 o0 = *reinterpret_cast<const float4*>(lnS + 512 + 64 * k + 8 * c), o1 = *reinterpret_cast<const float4*>(lnS + 512 + 64 * k + 8 * c + 4);
            auto two = [&](uint32_t v, float sa, float sb, float oa, float ob) {
              const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v));
              return f16x2((f.x - s.x) * s.y * sa + oa, (f.y - s.x) * s.y * sb + ob);
            };
            row[c ^ (rl & 7)] = make_uint4(two(w.x, s0.x, s0.y, o0.x, o0.y), two(w.y, s0.z, s0.w, o0.z, o0.w),
                                           two(w.z, s1.x, s1.y, o1.x, o1.y), two(w.w, s1.z, s1.w, o1.z, o1.w));
          }
          fenceProxy();
          __syncwarp();
          if (lane == 0) barArrive(xNorm + sg);
        }
      }
    } else {
      const uint32_t lane0 = (uint32_t)(warp * 32) << 16;
      const bool ab = g < p.abGroups;
      for (int it = 0; it < cnt; ++it) {
        const int t = tl + it, b = t & 1;
        int i, b0; runOf(m0 + it * step, warp, i, b0);
        const int j = b0 + lane;
        const bool in = i < p.np && j < p.np;
        const size_t q = (size_t)i * p.np + j;
        float m = 0.f;
        if (ab && i < p.n && j < p.n) m = p.mask ? p.mask[p.T ? (size_t)j * p.n + i : (size_t)i * p.n + j] : 1.f;
        barWait(dFull + b, (t >> 1) & 1);
        fenceAfter();
        auto release = [&] { fenceBefore(); __syncwarp(); if (lane == 0) arriveEven(dFree + b); };
        if (ab) {
          for (int c = 0; c < 4; ++c) {
            uint32_t v[32], u[32];
            ld32(tm + 256 * b + 32 * c + lane0, v); ld32(tm + 256 * b + 128 + 32 * c + lane0, u);
            ldWait();
            if (c == 3) release();
            if (!in) continue;
            uint8_t *a = p.a8 + (size_t)(64 * g + 16 * c) * p.cs + q, *bb = p.b8 + (size_t)(64 * g + 16 * c) * p.cs + q;
#pragma unroll
            for (int e = 0; e < 16; ++e) {
              const unsigned short w = e4m3x2(__uint_as_float(v[2 * e]) * ::sigmH(__uint_as_float(u[2 * e])) * m,
                                              __uint_as_float(v[2 * e + 1]) * ::sigmH(__uint_as_float(u[2 * e + 1])) * m);
              a[e * p.cs] = (uint8_t)(w & 0xFF);
              bb[e * p.cs] = (uint8_t)(w >> 8);
            }
          }
        } else {
          // t2 rows whole: a thread holds one row's 256 columns, 32 pieces of 16 bytes; five exchanges between threads transpose the
          // pieces, so a store writes one row's contiguous 512 bytes (stored a piece a row it was 32 half sectors a store, and these
          // groups' stores were what the kernel waited for)
#ifndef LF_TC5_NOSPILL
#define LF_TC5_NOSPILL 1
#endif
          const int c0 = 256 * (g - p.abGroups);
#if LF_TC5_NOSPILL
          // Four 64-column quarters (uint32_t w[32] = 32 regs instead of 128): eliminates 48 B stack / 120 B spill stores / 192 B spill loads
          // under the 168-reg budget with identical total shuffles (320), 128 B/warp coalesced cache-line stores, and identical FP16 bits.
#pragma unroll 1
          for (int q = 0; q < 4; ++q) {
            uint32_t w[32];
#pragma unroll
            for (int c = 0; c < 2; ++c) {
              uint32_t v[32];
              ld32(tm + 256 * b + 64 * q + 32 * c + lane0, v);
              ldWait();
#pragma unroll
              for (int e = 0; e < 16; ++e) w[16 * c + e] = f16x2(__uint_as_float(v[2 * e]), __uint_as_float(v[2 * e + 1]));
            }
            if (q == 3) release();
#pragma unroll
            for (int bit = 1; bit < 32; bit <<= 1) {
              const bool up = lane & bit;
#pragma unroll
              for (int q0 = 0; q0 < 32; ++q0) if (!(q0 & bit)) {
                const uint32_t got = __shfl_xor_sync(0xffffffffu, up ? w[q0] : w[q0 | bit], bit);
                if (up) w[q0] = got; else w[q0 | bit] = got;
              }
            }
            if (c0 + 64 * q + 2 * lane < p.C && i < p.np) {
#pragma unroll
              for (int r = 0; r < 32; ++r) {
                const int jr = b0 + r;
                if (jr >= p.np) continue;
                const size_t row = p.T ? (size_t)jr * p.np + i : (size_t)i * p.np + jr;
                *reinterpret_cast<uint32_t*>(p.t2 + row * p.C + c0 + 64 * q + 2 * lane) = w[r];
              }
            }
          }
#else
          uint32_t w[32][4];
#pragma unroll
          for (int c = 0; c < 8; ++c) {
            uint32_t v[32];
            ld32(tm + 256 * b + 32 * c + lane0, v);
            ldWait();
#pragma unroll
            for (int e = 0; e < 16; ++e) w[4 * c + e / 4][e % 4] = f16x2(__uint_as_float(v[2 * e]), __uint_as_float(v[2 * e + 1]));
          }
          release();
#pragma unroll
          for (int bit = 1; bit < 32; bit <<= 1) {
            const bool up = lane & bit;
#pragma unroll
            for (int q0 = 0; q0 < 32; ++q0) if (!(q0 & bit)) {
#pragma unroll
              for (int e = 0; e < 4; ++e) {
                const uint32_t got = __shfl_xor_sync(0xffffffffu, up ? w[q0][e] : w[q0 | bit][e], bit);
                if (up) w[q0][e] = got; else w[q0 | bit][e] = got;
              }
            }
          }
          // (now piece `lane` of every row of the warp's 32)
          if (c0 + 8 * lane >= p.C || i >= p.np) continue;
#pragma unroll
          for (int r = 0; r < 32; ++r) {
            const int jr = b0 + r;
            if (jr >= p.np) continue;
            const size_t row = p.T ? (size_t)jr * p.np + i : (size_t)i * p.np + jr;
            *reinterpret_cast<uint4*>(p.t2 + row * p.C + c0 + 8 * lane) = make_uint4(w[r][0], w[r][1], w[r][2], w[r][3]);
          }
#endif
        }
      }
    }
    tl += cnt; ++seg;
  }
  fenceBefore();
  __syncthreads();
  ptc::clusterSync();
  if (warp == 9) {
    fenceAfter();
    asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, 512;" :: "r"(tm) : "memory");
  }
#endif
}
#else
;
#endif
inline int triGroups(int C) { return C / 64 + (C + 255) / 256; }
inline int triTiles(int np) { return (int)(((size_t)np * ((np + 31) / 32) + 7) / 8); }
inline bool triUse(int n, int np, size_t cs, int C) {
  if (!ready() || C < 256 || C > 512 || C % 64 || cs != (size_t)np * np) return false;
  const int q = smCount() / 2 / triGroups(C);
  return q && triTiles(np) >= 4 * q;
}
// triIn256K's FP8 form for a wide bf16 pair triUse takes (the whole grid; T: the incoming direction's transposed read), st its rows'
// statistics
inline void triRun(const float* pair, const float2* st, const float* mask, const float* scale, const float* offset, const half* Wp,
                   const half* Wgate, const half* Wl, uint8_t* a8, uint8_t* b8, half* t2, int n, int np, size_t cs, int C, bool T) {
  TriParams a;
  a.st = st; a.mask = mask; a.scale = scale; a.offset = offset; a.a8 = a8; a.b8 = b8; a.t2 = t2; a.cs = cs; a.n = n; a.np = np; a.C = C; a.T = T;
  a.kch = C / 64; a.ns = std::min(NS_MAX, (int)((232448 - triSmem(0, 0)) / 16384) - a.kch);
  const int pairs = smCount() / 2;
  a.abGroups = C / 64; a.groups = triGroups(C);
  a.tilesM = triTiles(np); a.q = pairs / a.groups;
  a.left = pairs - a.q * a.groups;
  a.R1 = a.left ? (int)((long long)a.tilesM * (a.q * a.groups) / pairs) : a.tilesM;
  a.R1 = std::min(a.tilesM, (a.R1 + a.q - 1) / a.q * a.q);
  if (a.R1 == a.tilesM) a.left = 0;
  const uint64_t N = (uint64_t)n, CB = (uint64_t)C * 2;
  a.mx = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, N, N }, { T ? N * CB : CB, T ? CB : N * CB }, { 64, 32, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  auto weight = [&](const half* w, int cols) {
    return map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(w, C, cols), { (uint64_t)C, (uint64_t)cols, 1 }, { CB, (uint64_t)cols * CB }, { 64, 128, 1 },
                CU_TENSOR_MAP_SWIZZLE_128B);
  };
  a.mp = weight(Wp, 2 * C); a.mg = weight(Wgate, 2 * C); a.ml = weight(Wl, C);
  static LF_TLS bool attr = false;
  if (!attr) { smemAttrNamed(triWideTc, (size_t)triSmem(8, 5), "glutc::triWideTc"); attr = true; }
  cudaLaunchConfig_t cfg = {}; cfg.gridDim = dim3((unsigned)(2 * (a.q * a.groups + a.left))); cfg.blockDim = dim3(TRI_NTHR);
  cfg.dynamicSmemBytes = triSmem(a.kch, a.ns); cfg.stream = STREAM;
  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = 2; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  CK(cudaLaunchKernelEx(&cfg, triWideTc, a));
  CK(cudaGetLastError());
}
}  // namespace glutc
