#pragma once
#include "flash.cuh"

// Pure inline helpers shared between af3's triangle kernels (fusedtriangle.cuh, triingemm.cuh)
// and rfd4p's rectangular triangle kernels (rfd4p/src/triin.cuh, triout.cuh), so rfd4p does not
// have to pull in af3's triangle/grid kernel definitions.

// A weight stage of NC = 16 or 32 halves a row, unpadded, its 16-byte chunks XOR-swizzled so both the
// cp.async writes (a warp's 512 contiguous bytes) and the ldmatrix.trans reads (8 consecutive rows at one
// chunk) are conflict-free - padded rows kept the reads clean and serialised the writes
template <int NC>
__device__ __forceinline__ int stageSw(int k, int c) {
  static_assert(NC == 16 || NC == 32, "a 32- or 64-byte stage row");
  if constexpr (NC == 16) return k * NC + (c ^ (((k >> 2) & 1) << 3));
  else return k * NC + (c ^ (((k >> 1) & 3) << 3));
}

// shared layouts: the A stage [128 rows][32 k] halves, 64-byte rows, chunk ^ ((row >> 1) & 3); the B stage
// [32 k][128 n] halves, chunk ^ (k & 7) - both conflict-free for ldmatrix and for the cp.async writes
__device__ __forceinline__ int tgA(int r, int c) { return r * 32 + ((((c >> 3) ^ ((r >> 1) & 3))) << 3) + (c & 7); }
__device__ __forceinline__ int tgB(int k, int nn) { return k * 128 + (((nn >> 3) ^ (k & 7)) << 3) + (nn & 7); }
#ifndef TG_STAGES_N
#define TG_STAGES_N 3
#endif
constexpr int TG_STAGES = TG_STAGES_N;
constexpr size_t TG_STAGE = (size_t)(128 * 32 + 32 * 128) * 2;
constexpr size_t triInGemmSmem() { return TG_STAGES * TG_STAGE; }      // (the epilogue's staging reuses it)
// The GEMM's main loop: acc (a warp's 64 x 64) = X[row0 .. row0 + 128][0 .. C] Wt[0 .. C][0 .. 128], X row-major with
// rows past pp read as zero, Wt one packed [C][128] tile. Leaves every cp.async group drained.
// A padded grid's place: row0 + off (off < 128) of an Np x Np grid as (i, j), from row0's own (i0, j0) - one division a
// block, not one a row. True for a pair of the N x N one, its row i * N + j in r.
struct GridRow0 { unsigned i0, j0; };
__device__ __forceinline__ GridRow0 gridRow0(size_t row0, unsigned np) {
  const unsigned u = (unsigned)row0, i = u / np; return {i, u - i * np};
}
__device__ __forceinline__ bool gridPair(GridRow0 g, unsigned off, unsigned n, unsigned np, size_t& r) {
  unsigned i = g.i0, j = g.j0 + off;
  if (np >= 128) { if (j >= np) { j -= np; ++i; } }
  else { const unsigned w = j / np; i += w; j -= w * np; }
  r = (size_t)i * n + j;
  return i < n && j < n;
}
template <int C>
// rs, ks: X's row stride and its 32-wide k chunks' stride (C and 32: row-major; AF2's outer product mean reads its
// product [i][a][j][b] where it lies, rows j at 32, chunks a at L * 32, and i-rows wrapped at rowWrap = L)
__device__ __forceinline__ void tgMain(const half* __restrict__ X, const half* __restrict__ Wt, size_t row0, size_t pp,
                                       unsigned char* smem, float (&acc)[4][8][4], size_t rs = C, size_t ks = 32, unsigned rowWrap = 0,
                                       unsigned gridN = 0, unsigned gridNp = 0) {
  // gridN, gridNp: row q is place (i, j) of an Np x Np grid (q = i * Np + j), read from X's row i * N + j -
  // zero where i or j >= N (a pair's planes padded to a size cuBLAS aligns on: rfd4p/src/triin.cuh)
  constexpr int KC = C / 32;
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int wm = warp & 1, wn = warp >> 1;
  auto As = [&](int s) { return (half*)(smem + s * TG_STAGE); };
  auto Bs = [&](int s) { return As(s) + 128 * 32; };
  // every address below from per-thread bases: the swizzles (tgA, tgB) reduce to an XOR with a constant across a
  // chunk's k16 steps and column groups, so with the k loop unrolled each ldmatrix and copy is a base plus an
  // immediate (written out because the generic form cost a third of the issue slots in integer arithmetic)
  const int tid = threadIdx.x, l4 = lane >> 4, ar = wm * 64 + (lane & 15), kl = ((lane >> 3) & 1) * 8 + (lane & 7);
  const int aBase = ar * 32 + ((l4 ^ ((ar >> 1) & 3)) << 3);            // + mi * 512, ^ (ks * 16)
  const int bBase = kl * 128 + wn * 64 + ((l4 ^ (lane & 7)) << 3);      // ^ (nj * 16), + ks * 2048
  const int dA = tgA(tid >> 2, (tid & 3) * 8), dB = tgB(tid >> 4, (tid & 15) * 8);   // + i * 1024 for the i-th copy
  const half* sA[4]; bool okA[4];
  const GridRow0 g0 = gridNp ? gridRow0(row0, gridNp) : GridRow0{0, 0};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    size_t q = row0 + (tid >> 2) + 32 * i;
    okA[i] = q < pp;
    size_t qr = 0;
    if (okA[i]) {
      if (gridNp) { okA[i] = gridPair(g0, (unsigned)(q - row0), gridN, gridNp, qr); if (!okA[i]) qr = 0; }
      else if (rowWrap) { unsigned u = (unsigned)q, iq = u / rowWrap; qr = (size_t)iq * 32 * rowWrap + (u - iq * rowWrap); }
      else qr = q;
    }
    sA[i] = X + qr * rs + (tid & 3) * 8;
  }
  const half* sB = Wt + (size_t)(tid >> 4) * 128 + (tid & 15) * 8;
  auto issue = [&](int kc) {
    if (kc < KC) {
      half *A = As(kc % TG_STAGES), *B = Bs(kc % TG_STAGES);
#pragma unroll
      for (int i = 0; i < 4; ++i) cpAsync16(A + dA + i * 1024, sA[i] + kc * ks, okA[i]);
#pragma unroll
      for (int i = 0; i < 4; ++i) cpAsync16(B + dB + i * 1024, sB + (size_t)kc * 4096 + i * 1024, true);
    }
    cpCommit();
  };
#pragma unroll
  for (int s0 = 0; s0 < TG_STAGES - 1; ++s0) issue(s0);
  // fragments double-buffered in registers: the next half-step's loads in flight under this one's 32 MMAs (the
  // helpers are asm volatile, so the order written is the order issued); a chunk's barrier and its next copy sit
  // between its two half-steps, once every thread holds the chunk's second half in registers
  uint32_t af[2][4][4], bf[2][4][4];
  auto load = [&](int buf, int kc, int ks) {
    const half *A = As(kc % TG_STAGES), *B = Bs(kc % TG_STAGES);
    const half* a0 = A + (aBase ^ (ks * 16));
    const half* b0 = B + ks * 2048;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) ldsm4(af[buf][mi], a0 + mi * 512);
#pragma unroll
    for (int nj = 0; nj < 4; ++nj) ldsm4t(bf[buf][nj], b0 + (bBase ^ (nj * 16)));
  };
  auto mmas = [&](int buf) {
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        mma16816(acc[mi][2 * nj], af[buf][mi], bf[buf][nj][0], bf[buf][nj][1]);
        mma16816(acc[mi][2 * nj + 1], af[buf][mi], bf[buf][nj][2], bf[buf][nj][3]);
      }
  };
  cpWait<TG_STAGES - 2>();
  __syncthreads();
  issue(TG_STAGES - 1);
  load(0, 0, 0);
#pragma unroll
  for (int kc = 0; kc < KC; ++kc) {
    load(1, kc, 1);
    mmas(0);
    if (kc + 1 < KC) {
      cpWait<TG_STAGES - 2>();          // chunk kc + 1 landed (every group but the newest TG_STAGES - 2)
      __syncthreads();                  // and every thread is done reading chunk kc's stage, which the next issue takes
      issue(kc + TG_STAGES);
      load(0, kc + 1, 0);
    }
    mmas(1);
  }
  cpWait<0>();
}
