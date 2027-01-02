// msa80.cuh - exact Ampere (sm_80+) deep-MSA & outer-product-mean fusion engine (f16/f32 arithmetic):
//   1) opmOut80K<PT, C, AFTER>: fused outerProductMean tail for all pair widths C in {128, 256, 320, 384, 448, 512}
//      and O = 32, reading P[bi][32][n][32] directly via XOR-swizzled 3-stage cp.async + mma16816 (f32 accum) and
//      updating pair[i0..i0+bi][n][C] (plus optional opm0 keep plane) in place. Eliminates opmPermuteHK, opm.Pp,
//      opm.X, scaleK, and opmAddK (-70.6% to -75.0% HBM traffic, 4 launches -> 1, exact f16/f32 arithmetic).
//   2) opmInWideK<CM, DUAL_LN>: fused OPM front end (LayerNorm + [Wl, Wr] + mask -> L, R, plus optional dual-LN
//      msaatt.ln output) for wide MSAs CM in {128 (Protenix-2), 192 (Mol-1)}, O = 32. Eliminates opm.ln and scaleRows.
//   3) vgToHeads128K<FUSE_LN> & fromHeadsOut128K: fused MSA pair-weighted-averaging front end and back end for
//      Protenix-2 (CM = 128, heads = 8, D = 32, Wd = 256), eliminating v, gated, msaVToHeads, msaFromHeads (and
//      optional msaatt.ln when lnBlocked).
// All sm_80+ PTX (cp.async, ldmatrix, mma.sync) is guarded for sm_75 (T4) portability; compile-time opt-out: -DLF_MSA80=0.
#pragma once
#include "kshard.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#ifndef __CUDACC_RTC__
#include <stdint.h>
#endif

#ifndef LF_MSA80
#define LF_MSA80 1
#endif

#if defined(LF_AF3_MAIN_TU) && !defined(LF_MSA80_DEVICE_ONLY)
#include "tc5msa.h"
#endif

namespace msa80 {

#if defined(LF_AF3_MAIN_TU) && !defined(LF_MSA80_DEVICE_ONLY) && LF_MSA80 && (LF_TC5_MSA & 1)
#define M80_TC5_OPM 1
// Cold capture cannot populate either weight cache. Let the same mma.sync
// kernel read [1024,C] directly, zero-filling the short final panel.
struct OpmWeight { const half* data; bool direct; };
#else
#define M80_TC5_OPM 0
using OpmWeight = const half*;
#endif

#define M80_DEVI __device__ __forceinline__

M80_DEVI uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

// XOR-swizzled shared memory helpers (0 padding bytes, 0 bank conflicts for 16B cp.async and ldmatrix)
M80_DEVI int sw32(int r, int c)  { return r * 32  + (c ^ (((r >> 1) & 3) << 3)); }
M80_DEVI int sw64(int r, int c)  { return r * 64  + (c ^ ((r & 7) << 3)); }
M80_DEVI int sw128(int k, int n) { return k * 128 + (n ^ ((k & 7) << 3)); }
M80_DEVI int sw192(int r, int c) { return r * 192 + (c & ~63) + ((c & 63) ^ ((r & 7) << 3)); }

// =================================================================================================
// 1. opmOut80: Fused OPM tail P[bi][32][n][32] @ outputW[1024][C] -> pair[i0..i0+bi][n][C]
// =================================================================================================
constexpr int OPM_O = 32, OPM_BM = 128, OPM_BN = 128, OPM_BK = 32, OPM_STAGES = 3;
constexpr size_t OPM_STAGE_HALVES = (size_t)OPM_BM * OPM_BK + (size_t)OPM_BK * OPM_BN;  // 8,192 halves = 16 KB
constexpr size_t OPM_OUT_SMEM = (size_t)OPM_STAGES * OPM_STAGE_HALVES * 2;              // 49,152 B (48 KB)

// Pack outputW [1024][C] row-major into Wt [Groups][1024][128] (zero-padded for col >= C on C = 320, 448)
__global__ void packOpmWOutK(const half* __restrict__ W, int C, half* __restrict__ Wt)
#if LF_OWN(0)
{
  const int groups = (C + 127) >> 7;
  const size_t total = (size_t)groups * 1024 * 128;
  const size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= total) return;
  const int cl = (int)(e & 127);
  const size_t rest = e >> 7;
  const int k = (int)(rest & 1023);
  const int g = (int)(rest >> 10);
  const int col = (g << 7) + cl;
  Wt[e] = (col < C) ? W[(size_t)k * C + col] : __float2half(0.f);
}
#else
;
#endif

// PT: __nv_bfloat16, __half, or float (pair storage); C in {128, 256, 320, 384, 448, 512}; AFTER: opmBiasAfterNorm
template <class PT, int C, bool AFTER>
__global__ void __launch_bounds__(256, 2)
#if M80_TC5_OPM
opmOut80K(const half* __restrict__ P, OpmWeight Wt, const float* __restrict__ bias,
#else
opmOut80K(const half* __restrict__ P, const half* __restrict__ Wt, const float* __restrict__ bias,
#endif
          const float* __restrict__ norm, float* __restrict__ pair, float* __restrict__ keep,
          int i0, int bi, int n, float up)
#if LF_OWN_AF3(2, 11)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int GROUPS = (C + 127) / 128;
  const int grp = (gridDim.y > 1) ? (int)blockIdx.x : (int)(blockIdx.x % GROUPS);
  const size_t tileIdx = (gridDim.y > 1) ? (size_t)blockIdx.y : (size_t)(blockIdx.x / GROUPS);
  const size_t row0 = tileIdx * OPM_BM;
  const size_t pp = (size_t)bi * n;
  if (row0 >= pp) return;

  extern __shared__ __align__(16) unsigned char smem[];
  half* smH = reinterpret_cast<half*>(smem);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp & 3, wn = warp >> 2;
  const int g = lane >> 2, tig = lane & 3;
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;

#if M80_TC5_OPM
  const int stride = Wt.direct ? C : 128;
  const half* Wg = Wt.data + (size_t)grp * (Wt.direct ? 128 : 1024 * 128);
#else
  const half* Wg = Wt + (size_t)grp * 1024 * 128;
#endif

  // Per-thread copy geometry for A [128][32] (2 x 16B) and B [32][128] (2 x 16B)
  const int rA0 = tid >> 2, cA0 = (tid & 3) * 8;
  const int dA0 = sw32(rA0, cA0);
  const int kB0 = tid >> 4, nB0 = (tid & 15) * 8;
  const int dB0 = OPM_BM * OPM_BK + sw128(kB0, nB0);

  const half* srcA[2];
  bool okA[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const size_t q = row0 + rA0 + 64 * i;
    okA[i] = (q < pp);
    if (okA[i]) {
      const unsigned u = (unsigned)q, qi = u / (unsigned)n, qj = u - qi * (unsigned)n;
      srcA[i] = P + (((size_t)qi * 32 * n + qj) * 32) + cA0;
    } else {
      srcA[i] = P;
    }
  }
#if M80_TC5_OPM
  const bool liveB = !Wt.direct || grp * 128 + nB0 < C;
  const half* srcB0 = Wg + (size_t)kB0 * stride + (liveB ? nB0 : 0);
#else
  const half* srcB0 = Wg + (size_t)kB0 * 128 + nB0;
#endif
  const size_t kStepA = (size_t)n * 32;

  auto issue = [&](int kc, int st) {
    half* base = smH + (size_t)st * OPM_STAGE_HALVES;
    if (kc < 32) {
      const size_t aOff = (size_t)kc * kStepA;
#if M80_TC5_OPM
      const size_t bOff = (size_t)kc * 32 * stride;
#else
      const size_t bOff = (size_t)kc * 32 * 128;
#endif
      cpAsync16(base + dA0,        srcA[0] + aOff, okA[0]);
      cpAsync16(base + dA0 + 2048, srcA[1] + aOff, okA[1]);
#if M80_TC5_OPM
      cpAsync16(base + dB0,        srcB0 + bOff,               liveB);
      cpAsync16(base + dB0 + 2048, srcB0 + bOff + 16 * stride, liveB);
#else
      cpAsync16(base + dB0,        srcB0 + bOff,        true);
      cpAsync16(base + dB0 + 2048, srcB0 + bOff + 2048, true);
#endif
    }
    cpCommit();
  };

  issue(0, 0);
  issue(1, 1);

  float acc[2][8][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int nj = 0; nj < 8; ++nj) {
      acc[mi][nj][0] = 0.f; acc[mi][nj][1] = 0.f; acc[mi][nj][2] = 0.f; acc[mi][nj][3] = 0.f;
    }

  const int ar = wm * 32 + (lane & 15);
  const int aBase0 = sw32(ar, cl);
  const int bBase0 = OPM_BM * OPM_BK + sw128(kl, wn * 64 + cl);

  int st = 0;
  int stNext = 2;
#pragma unroll 1
  for (int kc = 0; kc < 32; ++kc) {
    cpWait<1>();
    __syncthreads();
    issue(kc + 2, stNext);
    const half* cur = smH + (size_t)st * OPM_STAGE_HALVES;
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int aK = aBase0 ^ (kk * 16);
      const int bK = bBase0 + kk * 2048;
      uint32_t af[2][4];
      ldsm4(af[0], cur + aK);
      ldsm4(af[1], cur + aK + 512);
      uint32_t bf[2][4];
      ldsm4t(bf[0], cur + bK);
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        if (nj + 1 < 4) ldsm4t(bf[(nj + 1) & 1], cur + (bK ^ ((nj + 1) * 16)));
        const uint32_t b0 = bf[nj & 1][0], b1 = bf[nj & 1][1], b2 = bf[nj & 1][2], b3 = bf[nj & 1][3];
        mma16816(acc[0][2 * nj],     af[0], b0, b1);
        mma16816(acc[0][2 * nj + 1], af[0], b2, b3);
        mma16816(acc[1][2 * nj],     af[1], b0, b1);
        mma16816(acc[1][2 * nj + 1], af[1], b2, b3);
      }
    }
    st = (st == 2) ? 0 : (st + 1);
    stNext = (stNext == 2) ? 0 : (stNext + 1);
  }
  cpWait<0>();
  __syncthreads();

  // Epilogue: 8 warps x [16][68] float = 34,816 B inside 49,152 B SMEM
  constexpr int LDY = 68;
  float* Ys = reinterpret_cast<float*>(smem) + (size_t)warp * 16 * LDY;
  const int c4 = (lane & 15) * 4;
  const int f = grp * 128 + wn * 64 + c4;
  const bool colValid = (C % 128 == 0) || (f < C);
  const float4 b4 = colValid ? __ldg(reinterpret_cast<const float4*>(bias + f)) : make_float4(0.f, 0.f, 0.f, 0.f);
  const size_t pairBaseIdx = (size_t)i0 * n;

#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      const int c = t * 8 + 2 * tig;
      *reinterpret_cast<float2*>(Ys + g * LDY + c)       = make_float2(acc[mi][t][0], acc[mi][t][1]);
      *reinterpret_cast<float2*>(Ys + (g + 8) * LDY + c) = make_float2(acc[mi][t][2], acc[mi][t][3]);
    }
    __syncwarp();
    if (colValid) {
      // Batch 4 rows at a time (2 batches = 8 rows per lane = 16 rows per warp) to break LDG->STG chains
#pragma unroll
      for (int hb = 0; hb < 2; ++hb) {
        float4 a4[4], p4[4];
        float nv[4];
        size_t at[4];
        bool ok[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int rl = (hb * 4 + e) * 2 + (lane >> 4);
          const size_t q = row0 + wm * 32 + mi * 16 + rl;
          ok[e] = (q < pp);
          if (ok[e]) {
            const size_t ij = pairBaseIdx + q;
            at[e] = ij * C + f;
            a4[e] = *reinterpret_cast<const float4*>(Ys + rl * LDY + c4);
            nv[e] = __ldg(norm + ij);
            p4[e] = pairLd4<PT>(pair, at[e]);
          }
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          if (!ok[e]) continue;
          float4 v;
          if constexpr (AFTER) {
            const float d = fmaxf(nv[e], 1.f);
            v = make_float4(up * a4[e].x / d + b4.x, up * a4[e].y / d + b4.y,
                            up * a4[e].z / d + b4.z, up * a4[e].w / d + b4.w);
          } else {
            const float d = 1e-3f + nv[e];
            v = make_float4((b4.x + up * a4[e].x) / d, (b4.y + up * a4[e].y) / d,
                            (b4.z + up * a4[e].z) / d, (b4.w + up * a4[e].w) / d);
          }
          if (keep) *reinterpret_cast<float4*>(keep + at[e]) = v;
          p4[e].x += v.x; p4[e].y += v.y; p4[e].z += v.z; p4[e].w += v.w;
          pairSt4<PT>(pair, at[e], p4[e]);
        }
      }
    }
    if (mi == 0) __syncwarp();
  }
#else
  (void)P; (void)Wt; (void)bias; (void)norm; (void)pair; (void)keep; (void)i0; (void)bi; (void)n; (void)up;
  if (threadIdx.x == 0) __trap();
#endif
}
#else
;
#endif


#if defined(LF_OPM_HAD64_I8) && LF_OPM_HAD64_I8 && defined(LF_OPM_HAD64_FUSED_OUT) && LF_OPM_HAD64_FUSED_OUT
// =================================================================================================
// 1b. opmOutI32_80K: Fused INT32->FP16 rescale + OPM tail (pairs with opmhad64_i8.cuh).
//     Reads cublasGemmEx INT32 output Pi32 directly with 1-step-ahead register prefetch overlapping
//     mma16816 and L1-cached sR scales. Eliminates opmRescale4RowsK + half P HBM round-trip
//     (0-ULP byte-exact vs opmRescale4RowsK + opmOut80K; 128 regs, 0 B stack, 0 B spills on sm_80).
// =================================================================================================
template <class PT, int C, bool AFTER>
__global__ void __launch_bounds__(256, 2)
opmOutI32_80K(const int32_t* __restrict__ Pi32, const float* __restrict__ SL, const float* __restrict__ SR,
              const half* __restrict__ Wt, const float* __restrict__ bias,
              const float* __restrict__ norm, float* __restrict__ pair, float* __restrict__ keep,
              int i0, int bi, int n, int Mp, float down, float up, unsigned* __restrict__ ovf)
#if LF_OWN(0)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int GROUPS = (C + 127) / 128;
  const int grp = (gridDim.y > 1) ? (int)blockIdx.x : (int)(blockIdx.x % GROUPS);
  const size_t tileIdx = (gridDim.y > 1) ? (size_t)blockIdx.y : (size_t)(blockIdx.x / GROUPS);
  const size_t row0 = tileIdx * OPM_BM;
  const size_t pp = (size_t)bi * n;
  if (row0 >= pp) return;

  extern __shared__ __align__(16) unsigned char smem[];
  half* smH = reinterpret_cast<half*>(smem);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp & 3, wn = warp >> 2;
  const int g = lane >> 2, tig = lane & 3;
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;

  const half* Wg = Wt + (size_t)grp * 1024 * 128;
  const int rA0 = tid >> 2, cA0 = (tid & 3) * 8;
  const int dA0 = sw32(rA0, cA0);
  const int kB0 = tid >> 4, nB0 = (tid & 15) * 8;
  const int dB0 = OPM_BM * OPM_BK + sw128(kB0, nB0);

  const int32_t* srcA[2];
  const float* sLp[2];
  const float* sRp[2];
  bool okA[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const size_t q = row0 + rA0 + 64 * i;
    okA[i] = (q < pp);
    if (okA[i]) {
      const unsigned u = (unsigned)q, qi = u / (unsigned)n, qj = u - qi * (unsigned)n;
      srcA[i] = Pi32 + (size_t)qi * 32 * (size_t)Mp + (size_t)qj * 32 + cA0;
      sLp[i] = SL + (size_t)qi * 32;
      sRp[i] = SR + (size_t)qj * 32 + cA0;
    } else {
      srcA[i] = Pi32; sLp[i] = SL; sRp[i] = SR;
    }
  }
  const half* srcB0 = Wg + (size_t)kB0 * 128 + nB0;
  const size_t kStepA = (size_t)Mp;
  unsigned bad = 0u;

  auto fetchA = [&](int kc, int4 (&q0)[2], int4 (&q1)[2], float (&sl)[2]) {
    if (kc < 32) {
      const size_t aOff = (size_t)kc * kStepA;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        if (okA[i]) {
          sl[i] = __ldg(sLp[i] + kc) * down;
          q0[i] = __ldg(reinterpret_cast<const int4*>(srcA[i] + aOff));
          q1[i] = __ldg(reinterpret_cast<const int4*>(srcA[i] + aOff + 4));
        } else {
          sl[i] = 0.f; q0[i] = make_int4(0, 0, 0, 0); q1[i] = make_int4(0, 0, 0, 0);
        }
      }
    }
  };
  auto packStoreA = [&](int st, const int4 (&q0)[2], const int4 (&q1)[2], const float (&sl)[2]) {
    half* dst0 = smH + (size_t)st * OPM_STAGE_HALVES + dA0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      uint4 out{};
      if (okA[i]) {
        const float4 sr0 = __ldg(reinterpret_cast<const float4*>(sRp[i]));
        const float4 sr1 = __ldg(reinterpret_cast<const float4*>(sRp[i] + 4));
        const float f0 = (float)q0[i].x * (sl[i] * sr0.x), f1 = (float)q0[i].y * (sl[i] * sr0.y);
        const float f2 = (float)q0[i].z * (sl[i] * sr0.z), f3 = (float)q0[i].w * (sl[i] * sr0.w);
        const float f4 = (float)q1[i].x * (sl[i] * sr1.x), f5 = (float)q1[i].y * (sl[i] * sr1.y);
        const float f6 = (float)q1[i].z * (sl[i] * sr1.z), f7 = (float)q1[i].w * (sl[i] * sr1.w);
        half2 h0 = __floats2half2_rn(f0, f1), h1 = __floats2half2_rn(f2, f3);
        half2 h2 = __floats2half2_rn(f4, f5), h3 = __floats2half2_rn(f6, f7);
        out = make_uint4(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1),
                         *reinterpret_cast<uint32_t*>(&h2), *reinterpret_cast<uint32_t*>(&h3));
        if (ovf) {
          // Matches opmhad64_i8.cuh: catches NaN/Inf scales and overflow rounding to half Inf/NaN.
          bad |= ((out.x & 0x7c007c00u) + 0x04000400u) |
                 ((out.y & 0x7c007c00u) + 0x04000400u) |
                 ((out.z & 0x7c007c00u) + 0x04000400u) |
                 ((out.w & 0x7c007c00u) + 0x04000400u);
        }
      }
      *reinterpret_cast<uint4*>(dst0 + i * 2048) = out;
    }
  };
  auto issueB = [&](int kc, int st) {
    if (kc < 32) {
      half* base = smH + (size_t)st * OPM_STAGE_HALVES;
      const size_t bOff = (size_t)kc * 32 * 128;
      cpAsync16(base + dB0,        srcB0 + bOff,        true);
      cpAsync16(base + dB0 + 2048, srcB0 + bOff + 2048, true);
    }
    cpCommit();
  };

  int4 p0[2], p1[2]; float psl[2];
  fetchA(0, p0, p1, psl); packStoreA(0, p0, p1, psl); issueB(0, 0);
  fetchA(1, p0, p1, psl); packStoreA(1, p0, p1, psl); issueB(1, 1);
  fetchA(2, p0, p1, psl);

  float acc[2][8][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int nj = 0; nj < 8; ++nj) {
      acc[mi][nj][0] = 0.f; acc[mi][nj][1] = 0.f; acc[mi][nj][2] = 0.f; acc[mi][nj][3] = 0.f;
    }

  const int ar = wm * 32 + (lane & 15);
  const int aBase0 = sw32(ar, cl);
  const int bBase0 = OPM_BM * OPM_BK + sw128(kl, wn * 64 + cl);
  int st = 0, stNext = 2;
#pragma unroll 1
  for (int kc = 0; kc < 32; ++kc) {
    cpWait<1>();
    __syncthreads();
    issueB(kc + 2, stNext);
    if (kc + 2 < 32) packStoreA(stNext, p0, p1, psl);
    fetchA(kc + 3, p0, p1, psl);
    const half* cur = smH + (size_t)st * OPM_STAGE_HALVES;
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int aK = aBase0 ^ (kk * 16);
      const int bK = bBase0 + kk * 2048;
      uint32_t af[2][4], bf[2][4];
      ldsm4(af[0], cur + aK);
      ldsm4(af[1], cur + aK + 512);
      ldsm4t(bf[0], cur + bK);
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        if (nj + 1 < 4) ldsm4t(bf[(nj + 1) & 1], cur + (bK ^ ((nj + 1) * 16)));
        const uint32_t b0 = bf[nj & 1][0], b1 = bf[nj & 1][1], b2 = bf[nj & 1][2], b3 = bf[nj & 1][3];
        mma16816(acc[0][2 * nj],     af[0], b0, b1);
        mma16816(acc[0][2 * nj + 1], af[0], b2, b3);
        mma16816(acc[1][2 * nj],     af[1], b0, b1);
        mma16816(acc[1][2 * nj + 1], af[1], b2, b3);
      }
    }
    st = (st == 2) ? 0 : (st + 1);
    stNext = (stNext == 2) ? 0 : (stNext + 1);
  }
  cpWait<0>();
  __syncthreads();
  if (ovf && __any_sync(0xffffffffu, (bad & 0x80008000u) != 0u) && !(threadIdx.x & 31))
    atomicExch(ovf, 1u);

  constexpr int LDY = 68;
  float* Ys = reinterpret_cast<float*>(smem) + (size_t)warp * 16 * LDY;
  const int c4 = (lane & 15) * 4;
  const int f = grp * 128 + wn * 64 + c4;
  const bool colValid = (C % 128 == 0) || (f < C);
  const float4 b4 = colValid ? __ldg(reinterpret_cast<const float4*>(bias + f)) : make_float4(0.f, 0.f, 0.f, 0.f);
  const size_t pairBaseIdx = (size_t)i0 * n;

#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      const int c = t * 8 + 2 * tig;
      *reinterpret_cast<float2*>(Ys + g * LDY + c)       = make_float2(acc[mi][t][0], acc[mi][t][1]);
      *reinterpret_cast<float2*>(Ys + (g + 8) * LDY + c) = make_float2(acc[mi][t][2], acc[mi][t][3]);
    }
    __syncwarp();
    if (colValid) {
#pragma unroll
      for (int hb = 0; hb < 2; ++hb) {
        float4 a4[4], p4[4];
        float nv[4];
        size_t at[4];
        bool ok[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int rl = (hb * 4 + e) * 2 + (lane >> 4);
          const size_t q = row0 + wm * 32 + mi * 16 + rl;
          ok[e] = (q < pp);
          if (ok[e]) {
            const size_t ij = pairBaseIdx + q;
            at[e] = ij * C + f;
            a4[e] = *reinterpret_cast<const float4*>(Ys + rl * LDY + c4);
            nv[e] = __ldg(norm + ij);
            p4[e] = pairLd4<PT>(pair, at[e]);
          }
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          if (!ok[e]) continue;
          float4 v;
          if constexpr (AFTER) {
            const float d = fmaxf(nv[e], 1.f);
            v = make_float4(up * a4[e].x / d + b4.x, up * a4[e].y / d + b4.y,
                            up * a4[e].z / d + b4.z, up * a4[e].w / d + b4.w);
          } else {
            const float d = 1e-3f + nv[e];
            v = make_float4((b4.x + up * a4[e].x) / d, (b4.y + up * a4[e].y) / d,
                            (b4.z + up * a4[e].z) / d, (b4.w + up * a4[e].w) / d);
          }
          if (keep) *reinterpret_cast<float4*>(keep + at[e]) = v;
          p4[e].x += v.x; p4[e].y += v.y; p4[e].z += v.z; p4[e].w += v.w;
          pairSt4<PT>(pair, at[e], p4[e]);
        }
      }
    }
    if (mi == 0) __syncwarp();
  }
#else
  (void)Pi32; (void)SL; (void)SR; (void)Wt; (void)bias; (void)norm; (void)pair; (void)keep;
  (void)i0; (void)bi; (void)n; (void)Mp; (void)down; (void)up; (void)ovf;
  if (threadIdx.x == 0) __trap();
#endif
}
#else
;
#endif
#endif

// =================================================================================================
// 2. opmInWide: Fused OPM front end for CM in {128, 192}, O = 32 (single or dual LayerNorm)
//    Zero-padding XOR-swizzled SMEM: CM=128 -> 32 KB (3 blk/SM sm_86, 5 blk/SM sm_80);
//    CM=192 -> 48 KB (2 blk/SM sm_86, 3 blk/SM sm_80) with half-warp float4 coalesced LayerNorm.
// =================================================================================================
constexpr int OPM_IN_R = 64, OPM_IN_NC = 64;
template <int CM> __host__ __device__ constexpr size_t opmInSmem() {
  return ((size_t)OPM_IN_R * CM + (size_t)CM * OPM_IN_NC) * 2;  // CM=128: 32,768 B; CM=192: 49,152 B
}

template <int CM, bool DUAL_LN, class MT = float>
__global__ void __launch_bounds__(128, CM == 128 ? 4 : 2)
opmInWideK(const float* __restrict__ msa, const float* __restrict__ lnS, const float* __restrict__ lnO,
           half* __restrict__ lnAtt, const float* __restrict__ attS, const float* __restrict__ attO,
           const half* __restrict__ wl, const half* __restrict__ wr, const float* __restrict__ mask,
           half* __restrict__ L, half* __restrict__ Rr, size_t rows)
#if LF_OWN(0)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if constexpr (std::is_same_v<MT, __nv_bfloat16> && LF_NEVER_INT8) LF_TRAP      // (msa16Eligible(): bf16Kernels() && (cc == 80 || cc == 86))
  static_assert(CM == 128 || CM == 192, "opmInWideK supports CM = 128 or 192");
  constexpr int O = 32, NC = 64, R = OPM_IN_R;
  extern __shared__ __align__(16) unsigned char sm[];
  half* As = reinterpret_cast<half*>(sm);
  half* Bs = As + (size_t)R * CM;

  const size_t row0 = (size_t)blockIdx.x * R;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;

  // Async load [Wl | Wr] [CM][64] into XOR-swizzled Bs while computing LayerNorm
#pragma unroll
  for (int p = tid; p < CM * (NC / 8); p += 128) {
    const int k = p >> 3, q = p & 7;
    cpAsync16(Bs + sw64(k, q * 8), (q < 4 ? wl : wr) + (size_t)k * O + (q & 3) * 8, true);
  }
  cpCommit();

  if constexpr (CM == 128) {
    const int c4 = lane * 4;
    const float4 sOpm = __ldg(reinterpret_cast<const float4*>(lnS + c4));
    const float4 oOpm = __ldg(reinterpret_cast<const float4*>(lnO + c4));
    float4 sAtt = make_float4(0.f, 0.f, 0.f, 0.f), oAtt = make_float4(0.f, 0.f, 0.f, 0.f);
    if constexpr (DUAL_LN) {
      sAtt = __ldg(reinterpret_cast<const float4*>(attS + c4));
      oAtt = __ldg(reinterpret_cast<const float4*>(attO + c4));
    }
    for (int lr = warp * 16; lr < warp * 16 + 16; ++lr) {
      const size_t r = row0 + lr;
      const int swCol = sw128(lr, c4);
      if (r >= rows) {
        *reinterpret_cast<uint2*>(As + swCol) = make_uint2(0u, 0u);
        continue;
      }
      const float4 v4 = msaLoad4<MT>(msa, (r * CM + c4) >> 2);
      float xv[4] = {v4.x, v4.y, v4.z, v4.w};
      float s = 0.f;
#pragma unroll
      for (int k = 0; k < 4; ++k) s += xv[k];
#pragma unroll
      for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
      const float mean = s / 128.f;
      float q2 = 0.f;
#pragma unroll
      for (int k = 0; k < 4; ++k) { const float d = xv[k] - mean; q2 += d * d; }
#pragma unroll
      for (int o = 16; o; o >>= 1) q2 += __shfl_xor_sync(~0u, q2, o);
      const float inv = rsqrtf(q2 / 128.f + 1e-5f);
      const float d0 = xv[0] - mean, d1 = xv[1] - mean, d2 = xv[2] - mean, d3 = xv[3] - mean;
      const half2 h0 = __floats2half2_rn(d0 * inv * sOpm.x + oOpm.x, d1 * inv * sOpm.y + oOpm.y);
      const half2 h1 = __floats2half2_rn(d2 * inv * sOpm.z + oOpm.z, d3 * inv * sOpm.w + oOpm.w);
      uint2 out2;
      out2.x = *reinterpret_cast<const uint32_t*>(&h0);
      out2.y = *reinterpret_cast<const uint32_t*>(&h1);
      *reinterpret_cast<uint2*>(As + swCol) = out2;
      if constexpr (DUAL_LN) {
        const half2 a0 = __floats2half2_rn(d0 * inv * sAtt.x + oAtt.x, d1 * inv * sAtt.y + oAtt.y);
        const half2 a1 = __floats2half2_rn(d2 * inv * sAtt.z + oAtt.z, d3 * inv * sAtt.w + oAtt.w);
        uint2 aout2;
        aout2.x = *reinterpret_cast<const uint32_t*>(&a0);
        aout2.y = *reinterpret_cast<const uint32_t*>(&a1);
        *reinterpret_cast<uint2*>(lnAtt + r * CM + c4) = aout2;
      }
    }
  } else {
    // CM = 192: half-warp (16 lanes) per row, 3 slabs of 16 float4s = 192 floats (100% coalesced 128B loads & uint2 stores)
    const int hw = tid >> 4, hl = tid & 15;
    float4 sOpm[3], oOpm[3], sAtt[DUAL_LN ? 3 : 1], oAtt[DUAL_LN ? 3 : 1];
#pragma unroll
    for (int sl = 0; sl < 3; ++sl) {
      const int c0 = (sl * 16 + hl) * 4;
      sOpm[sl] = __ldg(reinterpret_cast<const float4*>(lnS + c0));
      oOpm[sl] = __ldg(reinterpret_cast<const float4*>(lnO + c0));
      if constexpr (DUAL_LN) {
        sAtt[sl] = __ldg(reinterpret_cast<const float4*>(attS + c0));
        oAtt[sl] = __ldg(reinterpret_cast<const float4*>(attO + c0));
      }
    }
#pragma unroll
    for (int rb = 0; rb < R / 8; ++rb) {
      const int lr = rb * 8 + hw;
      const size_t r = row0 + lr;
      const bool ok = (r < rows);
      const size_t base4 = ((ok ? r : 0) * CM) >> 2;
      float4 fv[3];
      float s = 0.f;
#pragma unroll
      for (int sl = 0; sl < 3; ++sl) {
        fv[sl] = ok ? msaLoad4<MT>(msa, base4 + sl * 16 + hl) : make_float4(0.f, 0.f, 0.f, 0.f);
        s += (fv[sl].x + fv[sl].y) + (fv[sl].z + fv[sl].w);
      }
#pragma unroll
      for (int o = 8; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
      const float mean = s / 192.f;
      float q2 = 0.f;
#pragma unroll
      for (int sl = 0; sl < 3; ++sl) {
        const float d0 = fv[sl].x - mean, d1 = fv[sl].y - mean, d2 = fv[sl].z - mean, d3 = fv[sl].w - mean;
        q2 += (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
      }
#pragma unroll
      for (int o = 8; o; o >>= 1) q2 += __shfl_xor_sync(~0u, q2, o);
      const float inv = ok ? rsqrtf(q2 / 192.f + 1e-5f) : 0.f;
#pragma unroll
      for (int sl = 0; sl < 3; ++sl) {
        const int c0 = (sl * 16 + hl) * 4;
        if (ok) {
          const float d0 = fv[sl].x - mean, d1 = fv[sl].y - mean, d2 = fv[sl].z - mean, d3 = fv[sl].w - mean;
          const half2 h0 = __floats2half2_rn(d0 * inv * sOpm[sl].x + oOpm[sl].x, d1 * inv * sOpm[sl].y + oOpm[sl].y);
          const half2 h1 = __floats2half2_rn(d2 * inv * sOpm[sl].z + oOpm[sl].z, d3 * inv * sOpm[sl].w + oOpm[sl].w);
          uint2 out2;
          out2.x = *reinterpret_cast<const uint32_t*>(&h0);
          out2.y = *reinterpret_cast<const uint32_t*>(&h1);
          *reinterpret_cast<uint2*>(As + sw192(lr, c0)) = out2;
          if constexpr (DUAL_LN) {
            const half2 a0 = __floats2half2_rn(d0 * inv * sAtt[sl].x + oAtt[sl].x, d1 * inv * sAtt[sl].y + oAtt[sl].y);
            const half2 a1 = __floats2half2_rn(d2 * inv * sAtt[sl].z + oAtt[sl].z, d3 * inv * sAtt[sl].w + oAtt[sl].w);
            uint2 aout2;
            aout2.x = *reinterpret_cast<const uint32_t*>(&a0);
            aout2.y = *reinterpret_cast<const uint32_t*>(&a1);
            *reinterpret_cast<uint2*>(lnAtt + r * CM + c0) = aout2;
          }
        } else {
          *reinterpret_cast<uint2*>(As + sw192(lr, c0)) = make_uint2(0u, 0u);
        }
      }
    }
  }
  cpWait<0>();
  __syncthreads();

  float acc[NC / 8][4];
#pragma unroll
  for (int nt = 0; nt < NC / 8; ++nt) { acc[nt][0] = 0.f; acc[nt][1] = 0.f; acc[nt][2] = 0.f; acc[nt][3] = 0.f; }
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  const int ar = warp * 16 + (lane & 15);
#pragma unroll
  for (int ks = 0; ks < CM / 16; ++ks) {
    uint32_t a[4];
    const int aOff = (CM == 128) ? sw128(ar, ks * 16 + cl) : sw192(ar, ks * 16 + cl);
    ldsm4(a, As + aOff);
#pragma unroll
    for (int nt = 0; nt < NC / 8; nt += 2) {
      uint32_t vb[4];
      ldsm4t(vb, Bs + sw64(ks * 16 + kl, nt * 8 + cl));
      mma16816(acc[nt], a, vb[0], vb[1]);
      mma16816(acc[nt + 1], a, vb[2], vb[3]);
    }
  }
  const size_t ra = row0 + warp * 16 + g, rb = ra + 8;
  const float ma = ra < rows ? __ldg(mask + ra) : 0.f, mb = rb < rows ? __ldg(mask + rb) : 0.f;
#pragma unroll
  for (int nt = 0; nt < NC / 8; ++nt) {
    const int c = nt * 8 + tig * 2, cc = c & (O - 1);
    half* dst = (c < O ? L : Rr) + cc;
    if (ra < rows) {
      const half2 v = __floats2half2_rn(acc[nt][0], acc[nt][1]);
      *reinterpret_cast<half2*>(dst + ra * O) = __floats2half2_rn(__low2float(v) * ma, __high2float(v) * ma);
    }
    if (rb < rows) {
      const half2 v = __floats2half2_rn(acc[nt][2], acc[nt][3]);
      *reinterpret_cast<half2*>(dst + rb * O) = __floats2half2_rn(__low2float(v) * mb, __high2float(v) * mb);
    }
  }
#else
  (void)msa; (void)lnS; (void)lnO; (void)lnAtt; (void)attS; (void)attO;
  (void)wl; (void)wr; (void)mask; (void)L; (void)Rr; (void)rows;
  if (threadIdx.x == 0) __trap();
#endif
}
#else
;
#endif

// =================================================================================================
// 3. msaAtt128: Fused MPWA front end & back end for Protenix-2 (CM = 128, heads = 8, D = 32, Wd = 256)
//    Note: vgToHeads128K consumes pre-normed ln (produced for free by opmInWideK<128, true> or
//    contiguous layerNormVK<128>); inline LN across 4 col blocks was falsified (0.47x on silicon
//    due to 4x strided f32 msa reads across s) and intentionally omitted.
// =================================================================================================
constexpr int ATT128_R = 64, ATT128_CM = 128, ATT128_D = 32, ATT128_WD = 256;
constexpr int ATT128_LDA = ATT128_CM * 2 + 16;  // 272 B
constexpr int ATT128_LDB = 64 * 2 + 16;         // 144 B
constexpr size_t SMEM_VG128 = (size_t)2 * ATT128_CM * ATT128_LDB + (size_t)2 * ATT128_R * ATT128_LDA
                            + (size_t)ATT128_R * ATT128_LDB;  // 80,896 B (2 blk/SM sm_80, 1 blk/SM sm_86)
constexpr size_t SMEM_OUT128 = 65536;  // 2 * (sO 8KB + sG 8KB) + 2 * sW(64x128 16KB) = 64 KB exact

__global__ void __launch_bounds__(128, 2)
vgToHeads128K(const half* __restrict__ ln, const half* __restrict__ Wv, const half* __restrict__ Wg,
              half* __restrict__ vh, half* __restrict__ gate, int sc, int n, int ldw)
#if LF_OWN(0)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int BT = 4, R = ATT128_R, CM = ATT128_CM, D = ATT128_D, WD = ATT128_WD, HL = 2;
  constexpr int LDA = ATT128_LDA, LDB = ATT128_LDB;
  // blockIdx.x = colBlk (0..3) fastest so all 4 col blocks share ln hot in L2
  const int colBlk = (int)blockIdx.x, j0 = (int)blockIdx.y * BT, s0 = (int)blockIdx.z * R;
  const int col0 = colBlk * 64, h0 = col0 / D;
  const int nj = min(BT, ldw - j0);
  if (nj <= 0) return;
  const int nReal = max(0, min(BT, n - j0));
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  const int sa = warp * 16 + g, sb = sa + 8;

  extern __shared__ __align__(16) unsigned char sm[];
  unsigned char* Bv   = sm;
  unsigned char* Bg   = Bv + (size_t)CM * LDB;
  unsigned char* As   = Bg + (size_t)CM * LDB;
  unsigned char* sOut = As + (size_t)2 * R * LDA;

  if (nReal > 0) {
#pragma unroll
    for (int p = tid; p < CM * 8; p += 128) {
      const int k = p >> 3, q = p & 7;
      cpAsync16(Bv + k * LDB + q * 16, Wv + (size_t)k * WD + col0 + q * 8, true);
      cpAsync16(Bg + k * LDB + q * 16, Wg + (size_t)k * WD + col0 + q * 8, true);
    }
  }
  for (int t = nReal; t < nj; ++t) {
    const int j = j0 + t;
    const uint4 z = make_uint4(0, 0, 0, 0);
    for (int p = tid; p < HL * R * (D / 8); p += 128) {
      const int hl = p >> 8, rq = p & 255, r = rq >> 2, q = rq & 3;
      if (s0 + r < sc)
        *reinterpret_cast<uint4*>(vh + (((size_t)(h0 + hl) * ldw + j) * sc + (s0 + r)) * D + q * 8) = z;
    }
  }
  if (nReal == 0) return;

  auto loadAs = [&](unsigned char* dst, int t) {
    const int j = j0 + t;
#pragma unroll
    for (int p = tid; p < R * (CM / 8); p += 128) {
      const int lr = p >> 4, q = p & 15;
      const int s = s0 + lr;
      cpAsync16(dst + lr * LDA + q * 16, ln + ((size_t)(s < sc ? s : 0) * n + j) * CM + q * 8, s < sc);
    }
  };
  loadAs(As, 0);
  cpCommit();

  for (int t = 0; t < nReal; ++t) {
    const int j = j0 + t;
    unsigned char* curAs = As + (size_t)(t & 1) * R * LDA;
    if (t + 1 < nReal) {
      loadAs(As + (size_t)((t + 1) & 1) * R * LDA, t + 1);
      cpCommit();
      cpWait<1>();
    } else {
      cpWait<0>();
    }
    __syncthreads();

    // 1) v = ln @ Wv -> vh[h][j][s][0..31]
    float acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) { acc[nt][0] = 0.f; acc[nt][1] = 0.f; acc[nt][2] = 0.f; acc[nt][3] = 0.f; }
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      uint32_t a[4];
      ldsm4(a, curAs + (warp * 16 + (lane & 15)) * LDA + ks * 32 + (lane >> 4) * 16);
#pragma unroll
      for (int nt = 0; nt < 8; nt += 2) {
        uint32_t vb[4];
        ldsm4t(vb, Bv + (ks * 16 + kl) * LDB + (nt * 8 + cl) * 2);
        mma16816(acc[nt], a, vb[0], vb[1]);
        mma16816(acc[nt + 1], a, vb[2], vb[3]);
      }
    }
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int hl = nt >> 2, e = (nt & 3) * 8 + tig * 2;
      *reinterpret_cast<half2*>(sOut + ((hl * R + sa) * D + e) * 2) = __floats2half2_rn(acc[nt][0], acc[nt][1]);
      *reinterpret_cast<half2*>(sOut + ((hl * R + sb) * D + e) * 2) = __floats2half2_rn(acc[nt][2], acc[nt][3]);
    }
    __syncthreads();
#pragma unroll
    for (int p = tid; p < HL * R * (D / 8); p += 128) {
      const int hl = p >> 8, rq = p & 255, r = rq >> 2, q = rq & 3;
      if (s0 + r < sc)
        *reinterpret_cast<uint4*>(vh + (((size_t)(h0 + hl) * ldw + j) * sc + (s0 + r)) * D + q * 8) =
            *reinterpret_cast<const uint4*>(sOut + p * 16);
    }
    __syncthreads();

    // 2) gate = ln @ Wg -> gate[s][j][col0..col0+63]
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) { acc[nt][0] = 0.f; acc[nt][1] = 0.f; acc[nt][2] = 0.f; acc[nt][3] = 0.f; }
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      uint32_t a[4];
      ldsm4(a, curAs + (warp * 16 + (lane & 15)) * LDA + ks * 32 + (lane >> 4) * 16);
#pragma unroll
      for (int nt = 0; nt < 8; nt += 2) {
        uint32_t vb[4];
        ldsm4t(vb, Bg + (ks * 16 + kl) * LDB + (nt * 8 + cl) * 2);
        mma16816(acc[nt], a, vb[0], vb[1]);
        mma16816(acc[nt + 1], a, vb[2], vb[3]);
      }
    }
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      *reinterpret_cast<half2*>(sOut + sa * LDB + nt * 16 + tig * 4) = __floats2half2_rn(acc[nt][0], acc[nt][1]);
      *reinterpret_cast<half2*>(sOut + sb * LDB + nt * 16 + tig * 4) = __floats2half2_rn(acc[nt][2], acc[nt][3]);
    }
    __syncthreads();
#pragma unroll
    for (int p = tid; p < R * 8; p += 128) {
      const int r = p >> 3, q = p & 7;
      if (s0 + r < sc)
        *reinterpret_cast<uint4*>(gate + ((size_t)(s0 + r) * n + j) * WD + col0 + q * 8) =
            *reinterpret_cast<const uint4*>(sOut + r * LDB + q * 16);
    }
    if (t + 1 < nReal) __syncthreads();
  }
#else
  (void)ln; (void)Wv; (void)Wg; (void)vh; (void)gate; (void)sc; (void)n; (void)ldw;
  if (threadIdx.x == 0) __trap();
#endif
}
#else
;
#endif

// Fused back end for CM = 128, heads = 8, D = 32, Wd = 256:
//   msa[s][i][0..127] += (oh[h][i][s][e] * sigmoid(gate[s][i][h*32+e])) @ Wout[256][128]
// 8 warps (256 threads = 4 row-warps x 2 col-warps), 64 KB SMEM (2 stages x 32 KB: sO 8KB + sG 8KB + sW 16KB).
// Epilogue reuses the current stage's 32 KB (16 KB per col-half) for coalesced float4 RMW into msa.
template <class MT = float>
__global__ void __launch_bounds__(256, 2)
fromHeadsOut128K(const half* __restrict__ oh, const half* __restrict__ gate,
                 const half* __restrict__ Wout, float* __restrict__ msa, int sc, int n)
#if LF_OWN(0)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if constexpr (std::is_same_v<MT, __nv_bfloat16> && LF_NEVER_INT8) LF_TRAP      // (msa16Eligible(): bf16Kernels() && (cc == 80 || cc == 86))
  constexpr int BT = 4, R = ATT128_R, CM = ATT128_CM, D = ATT128_D, WD = ATT128_WD, KC = 4;
  constexpr size_t STAGE_BYTES = 32768;  // sO (8 KB) + sG (8 KB) + sW (16 KB)
  const int i0 = (int)blockIdx.x * BT, s0 = (int)blockIdx.y * R;
  const int ni = min(BT, n - i0);
  if (ni <= 0) return;

  extern __shared__ __align__(16) unsigned char sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp & 3, wn = warp >> 2;
  const int g = lane >> 2, tig = lane & 3;
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  const int sa = wm * 16 + g, sb = sa + 8;

  // Precomputed swizzled SMEM offsets for 256-thread cooperative loads
  const int rOG0 = tid >> 3, cOG = (tid & 7) * 8;
  const int dOG0 = sw64(rOG0, cOG);
  const int kW0 = tid >> 4, nW = (tid & 15) * 8;
  const int dW0 = sw128(kW0, nW);

  auto loadStage = [&](int st, int t, int kc) {
    unsigned char* base = sm + (size_t)st * STAGE_BYTES;
    half* sO = reinterpret_cast<half*>(base);
    half* sG = reinterpret_cast<half*>(base + 8192);
    half* sW = reinterpret_cast<half*>(base + 16384);
    const int i = i0 + t;
    const int col = kc * 64 + cOG;
    const int h = col >> 5, e = col & 31;
    const half* ohBase = oh + (((size_t)h * n + i) * sc) * D + e;
    const half* gBase  = gate + ((size_t)i * WD) + col;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int r = rOG0 + p * 32, s = s0 + r;
      const bool ok = (s < sc);
      cpAsync16(sO + dOG0 + p * 2048, ohBase + (size_t)(ok ? s : 0) * D, ok);
      cpAsync16(sG + dOG0 + p * 2048, gBase + (size_t)(ok ? s : 0) * n * WD, ok);
    }
    const half* wBase = Wout + (size_t)(kc * 64 + kW0) * CM + nW;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      cpAsync16(sW + dW0 + p * 2048, wBase + (size_t)p * 16 * CM, true);
    }
    cpCommit();
  };

  const int steps = ni * KC;
  loadStage(0, 0, 0);

  const int ar = wm * 16 + (lane & 15);
  const int aBase0 = sw64(ar, cl);
  const int bBase0 = sw128(kl, wn * 64 + cl);
  const int epRowBase = tid >> 4, epC4 = tid & 15;  // 16 lanes per row x 16 rows in parallel for float4 RMW

  float acc[8][4];
#pragma unroll 1
  for (int it = 0; it < steps; ++it) {
    const int t = it >> 2, kc = it & 3, st = it & 1;
    if (it + 1 < steps) {
      loadStage(st ^ 1, (it + 1) >> 2, (it + 1) & 3);
      cpWait<1>();
    } else {
      cpWait<0>();
    }
    __syncthreads();

    unsigned char* cur = sm + (size_t)st * STAGE_BYTES;
    half* sO = reinterpret_cast<half*>(cur);
    half* sG = reinterpret_cast<half*>(cur + 8192);
    half* sW = reinterpret_cast<half*>(cur + 16384);

    // In-place gating: sO = __floats2half2_rn(o * sigmH(g)) (2 x 16B per thread, exact swizzled offsets match!)
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int off = dOG0 + p * 2048;
      const uint4 ov = *reinterpret_cast<const uint4*>(sO + off);
      const uint4 gv = *reinterpret_cast<const uint4*>(sG + off);
      const half2* op2 = reinterpret_cast<const half2*>(&ov);
      const half2* gp2 = reinterpret_cast<const half2*>(&gv);
      uint4 rv;
      half2* rp2 = reinterpret_cast<half2*>(&rv);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 of = __half22float2(op2[k]), gf = __half22float2(gp2[k]);
        rp2[k] = __floats2half2_rn(of.x * sigmH(gf.x), of.y * sigmH(gf.y));
      }
      *reinterpret_cast<uint4*>(sO + off) = rv;
    }
    __syncthreads();

    if (kc == 0) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) { acc[nt][0] = 0.f; acc[nt][1] = 0.f; acc[nt][2] = 0.f; acc[nt][3] = 0.f; }
    }
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      uint32_t a[4];
      ldsm4(a, sO + (aBase0 ^ (ks * 16)));
      uint32_t b[2][4];
      const int bK = bBase0 + ks * 2048;
      ldsm4t(b[0], sW + bK);
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        if (nj + 1 < 4) ldsm4t(b[(nj + 1) & 1], sW + (bK ^ ((nj + 1) * 16)));
        mma16816(acc[2 * nj],     a, b[nj & 1][0], b[nj & 1][1]);
        mma16816(acc[2 * nj + 1], a, b[nj & 1][2], b[nj & 1][3]);
      }
    }
    __syncthreads();
    if (kc + 1 < KC) continue;

    // Reuse dead cur stage (32,768 B = 64 x 128 floats, XOR-swizzled by ((r & 7) << 2) for 0-conflict float2/float4)
    float* sF = reinterpret_cast<float*>(cur);
    const int swSa = (sa & 7) << 2, swSb = (sb & 7) << 2;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int c = wn * 64 + nt * 8 + tig * 2;
      *reinterpret_cast<float2*>(sF + sa * 128 + (c ^ swSa)) = make_float2(acc[nt][0], acc[nt][1]);
      *reinterpret_cast<float2*>(sF + sb * 128 + (c ^ swSb)) = make_float2(acc[nt][2], acc[nt][3]);
    }
    __syncthreads();

    // Coalesced float4 RMW into msa[s0..s0+63][i][0..127]: 256 threads = 16 rows x 16 float4 (half of CM=128) x 2 halves
    const int i = i0 + t;
#pragma unroll
    for (int ch = 0; ch < 2; ++ch) {
      const int cOff = ch * 64 + epC4 * 4;
      float4 curV[4], addV[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int r = epRowBase + k * 16;
        if (s0 + r < sc) {
          curV[k] = msaLoad4<MT>(msa, (((size_t)(s0 + r) * n + i) * CM + cOff) >> 2);
          addV[k] = *reinterpret_cast<const float4*>(sF + r * 128 + (cOff ^ ((r & 7) << 2)));
        }
      }
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int r = epRowBase + k * 16;
        if (s0 + r < sc) {
          curV[k].x += addV[k].x; curV[k].y += addV[k].y; curV[k].z += addV[k].z; curV[k].w += addV[k].w;
          msaStore4<MT>(msa, (((size_t)(s0 + r) * n + i) * CM + cOff) >> 2, curV[k]);
        }
      }
    }
    if (it + 1 < steps) __syncthreads();
  }
#else
  (void)oh; (void)gate; (void)Wout; (void)msa; (void)sc; (void)n;
  if (threadIdx.x == 0) __trap();
#endif
}
#else
;
#endif

// =================================================================================================
// Host Launchers (compiled only when integrated in af3; standalone verifier defines LF_MSA80_DEVICE_ONLY)
// =================================================================================================
#ifndef LF_MSA80_DEVICE_ONLY

inline bool canOpmOut(int n, int O, int C) {
  return LF_MSA80 && ccMajor() >= 8 && O == OPM_O && n >= 1 &&
         (C == 128 || C == 256 || C == 320 || C == 384 || C == 448 || C == 512) &&
         fitsSmem(OPM_OUT_SMEM);
}

inline const half* packOpmWOut(const half* W, int C) {
#if M80_TC5_OPM
  // A capture may consume an eager pack only on the stream that made it.
  int dev = -1;
  if (ccOf() == 100) CK(cudaGetDevice(&dev));
  static LF_TLS std::map<std::tuple<int, cudaStream_t, const half*, int>, half*> cache;
  const auto key = std::make_tuple(dev, dev >= 0 ? STREAM : cudaStream_t{}, W, C);
#else
  static LF_TLS std::map<std::pair<const half*, int>, half*> cache;
  const auto key = std::make_pair(W, C);
#endif
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
#if M80_TC5_OPM
  if (dev >= 0 && tc5msa::capturing()) return nullptr;
#endif
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] { cache.clear(); });
    hooked = true;
  }
  const int groups = (C + 127) >> 7;
  const size_t nel = (size_t)groups * 1024 * 128;
  half* Wt = wpool<half>(nel);
  packOpmWOutK<<<(unsigned)((nel + 255) / 256), 256, 0, STREAM>>>(W, C, Wt);
  CK(cudaGetLastError());
  return cache[key] = Wt;
}

template <class PT, int C>
inline void launchOpmOut(const half* P, OpmWeight Wt, const float* bias, const float* norm, float* pair,
                         float* keep, int i0, int bi, int n, float up, bool after) {
  constexpr int GROUPS = (C + 127) / 128;
  const size_t pp = (size_t)bi * n;
  const size_t rowTiles = (pp + OPM_BM - 1) / OPM_BM;
  if (rowTiles == 0) return;
  const dim3 grid = rowTiles <= 65535 ? dim3(GROUPS, (unsigned)rowTiles) : dim3((unsigned)(rowTiles * GROUPS), 1);
  if (after) {
    static LF_TLS bool attr = false;
    if (!attr) { smemAttr((opmOut80K<PT, C, true>), (int)OPM_OUT_SMEM); attr = true; }
    opmOut80K<PT, C, true><<<grid, 256, OPM_OUT_SMEM, STREAM>>>(P, Wt, bias, norm, pair, keep, i0, bi, n, up);
  } else {
    static LF_TLS bool attr = false;
    if (!attr) { smemAttr((opmOut80K<PT, C, false>), (int)OPM_OUT_SMEM); attr = true; }
    opmOut80K<PT, C, false><<<grid, 256, OPM_OUT_SMEM, STREAM>>>(P, Wt, bias, norm, pair, keep, i0, bi, n, up);
  }
  CK(cudaGetLastError());
}

template <int C>
inline void runOpmOutWidth(bool p16, const half* P, const half* Wout, const float* bias, const float* norm,
                           float* pair, float* keep, int i0, int bi, int n, float up, bool after) {
#if M80_TC5_OPM
  const half* packed = packOpmWOut(Wout, C);
  if (!packed && !tc5msa::aligned(Wout)) {
    lfFailStreamJob("the MSA stack's outer product has no aligned weights inside a graph capture");
  }
  const OpmWeight Wt{packed ? packed : Wout, !packed};
#else
  const half* Wt = packOpmWOut(Wout, C);
#endif
  if (p16) {
    launchOpmOut<P16, C>(P, Wt, bias, norm, pair, keep, i0, bi, n, up, after);
  } else {
    launchOpmOut<float, C>(P, Wt, bias, norm, pair, keep, i0, bi, n, up, after);
  }
}

inline void runOpmOut(bool p16, int C, const half* P, const half* Wout, const float* bias, const float* norm,
                      float* pair, float* keep, int i0, int bi, int n, float up, bool after) {
#if defined(LF_AF3_MAIN_TU) && M80_TC5_OPM
  if (ccOf() == 100) {
    // Both paths require trunk's mask-product plane. There is no implicit count.
    if (!norm) lfFailStreamJob("the MSA stack's outer product has no mask plane");
    if (tc5msa::tryOpm(p16, C, P, Wout, bias, norm, pair, keep, i0, bi, n, up, after)) return;
  }
#endif
  switch (C) {
    case 128: runOpmOutWidth<128>(p16, P, Wout, bias, norm, pair, keep, i0, bi, n, up, after); break;
    case 256: runOpmOutWidth<256>(p16, P, Wout, bias, norm, pair, keep, i0, bi, n, up, after); break;
    case 320: runOpmOutWidth<320>(p16, P, Wout, bias, norm, pair, keep, i0, bi, n, up, after); break;
    case 384: runOpmOutWidth<384>(p16, P, Wout, bias, norm, pair, keep, i0, bi, n, up, after); break;
    case 448: runOpmOutWidth<448>(p16, P, Wout, bias, norm, pair, keep, i0, bi, n, up, after); break;
    case 512: runOpmOutWidth<512>(p16, P, Wout, bias, norm, pair, keep, i0, bi, n, up, after); break;
    default: break;
  }
}


#if defined(LF_OPM_HAD64_I8) && LF_OPM_HAD64_I8 && defined(LF_OPM_HAD64_FUSED_OUT) && LF_OPM_HAD64_FUSED_OUT
template <class PT, int C>
inline void launchOpmOutI32(const int32_t* Pi32, const float* SL, const float* SR,
                            const half* Wt, const float* bias, const float* norm, float* pair,
                            float* keep, int i0, int bi, int n, int Mp, float down, float up, bool after, unsigned* ovf) {
  constexpr int GROUPS = (C + 127) / 128;
  const size_t pp = (size_t)bi * n;
  const size_t rowTiles = (pp + OPM_BM - 1) / OPM_BM;
  if (rowTiles == 0) return;
  const dim3 grid = rowTiles <= 65535 ? dim3(GROUPS, (unsigned)rowTiles) : dim3((unsigned)(rowTiles * GROUPS), 1);
  if (after) {
    static LF_TLS bool attr = false;
    if (!attr) { smemAttr((opmOutI32_80K<PT, C, true>), (int)OPM_OUT_SMEM); attr = true; }
    opmOutI32_80K<PT, C, true><<<grid, 256, OPM_OUT_SMEM, STREAM>>>(Pi32, SL, SR, Wt, bias, norm, pair, keep, i0, bi, n, Mp, down, up, ovf);
  } else {
    static LF_TLS bool attr = false;
    if (!attr) { smemAttr((opmOutI32_80K<PT, C, false>), (int)OPM_OUT_SMEM); attr = true; }
    opmOutI32_80K<PT, C, false><<<grid, 256, OPM_OUT_SMEM, STREAM>>>(Pi32, SL, SR, Wt, bias, norm, pair, keep, i0, bi, n, Mp, down, up, ovf);
  }
  CK(cudaGetLastError());
}

template <int C>
inline void runOpmOutI32Width(bool p16, const int32_t* Pi32, const float* SL, const float* SR,
                              const half* Wt, const float* bias, const float* norm,
                              float* pair, float* keep, int i0, int bi, int n, int Mp,
                              float down, float up, bool after, unsigned* ovf) {
  if (p16) {
    launchOpmOutI32<P16, C>(Pi32, SL, SR, Wt, bias, norm, pair, keep, i0, bi, n, Mp, down, up, after, ovf);
  } else {
    launchOpmOutI32<float, C>(Pi32, SL, SR, Wt, bias, norm, pair, keep, i0, bi, n, Mp, down, up, after, ovf);
  }
}

inline void runOpmOutI32(bool p16, int C, const int32_t* Pi32, const float* SL, const float* SR,
                         const half* Wt, const float* bias, const float* norm,
                         float* pair, float* keep, int i0, int bi, int n, int Mp,
                         float down, float up, bool after, unsigned* ovf) {
  switch (C) {
    case 128: runOpmOutI32Width<128>(p16, Pi32, SL, SR, Wt, bias, norm, pair, keep, i0, bi, n, Mp, down, up, after, ovf); break;
    case 256: runOpmOutI32Width<256>(p16, Pi32, SL, SR, Wt, bias, norm, pair, keep, i0, bi, n, Mp, down, up, after, ovf); break;
    default: break;
  }
}
#endif

inline bool canOpmInWide(int Cm, int O) {
  if (!LF_MSA80 || ccMajor() < 8 || O != OPM_O) return false;
  if (Cm == 128) return fitsSmem(opmInSmem<128>());
  if (Cm == 192) return fitsSmem(opmInSmem<192>());
  return false;
}

template <int CM>
inline void runOpmInWideT(const float* msa, const float* lnS, const float* lnO,
                          half* lnAtt, const float* attS, const float* attO,
                          const half* wl, const half* wr, const float* mask,
                          half* L, half* Rr, size_t rows, bool m16 = false) {
  constexpr size_t smem = opmInSmem<CM>();
  const unsigned nb = (unsigned)((rows + OPM_IN_R - 1) / OPM_IN_R);
#if LF_MSA_BF16
  if (m16) {
    if (lnAtt) {
      static LF_TLS bool attr16 = false;
      if (!attr16 && smem > 48 * 1024) { smemAttr((opmInWideK<CM, true, __nv_bfloat16>), (int)smem); attr16 = true; }
      opmInWideK<CM, true, __nv_bfloat16><<<nb, 128, smem, STREAM>>>(msa, lnS, lnO, lnAtt, attS, attO, wl, wr, mask, L, Rr, rows);
    } else {
      static LF_TLS bool attr16 = false;
      if (!attr16 && smem > 48 * 1024) { smemAttr((opmInWideK<CM, false, __nv_bfloat16>), (int)smem); attr16 = true; }
      opmInWideK<CM, false, __nv_bfloat16><<<nb, 128, smem, STREAM>>>(msa, lnS, lnO, nullptr, nullptr, nullptr, wl, wr, mask, L, Rr, rows);
    }
    CK(cudaGetLastError());
    return;
  }
#else
  (void)m16;
#endif
  if (lnAtt) {
    static LF_TLS bool attr = false;
    if (!attr && smem > 48 * 1024) { smemAttr((opmInWideK<CM, true, float>), (int)smem); attr = true; }
    opmInWideK<CM, true, float><<<nb, 128, smem, STREAM>>>(msa, lnS, lnO, lnAtt, attS, attO, wl, wr, mask, L, Rr, rows);
  } else {
    static LF_TLS bool attr = false;
    if (!attr && smem > 48 * 1024) { smemAttr((opmInWideK<CM, false, float>), (int)smem); attr = true; }
    opmInWideK<CM, false, float><<<nb, 128, smem, STREAM>>>(msa, lnS, lnO, nullptr, nullptr, nullptr, wl, wr, mask, L, Rr, rows);
  }
  CK(cudaGetLastError());
}

inline void runOpmInWide(int Cm, const float* msa, const float* lnS, const float* lnO,
                         half* lnAtt, const float* attS, const float* attO,
                         const half* wl, const half* wr, const float* mask,
                         half* L, half* Rr, size_t rows, bool m16 = false) {
  if (Cm == 128) runOpmInWideT<128>(msa, lnS, lnO, lnAtt, attS, attO, wl, wr, mask, L, Rr, rows, m16);
  else           runOpmInWideT<192>(msa, lnS, lnO, lnAtt, attS, attO, wl, wr, mask, L, Rr, rows, m16);
}

inline bool canAtt128(int Cm, int heads, int d) {
  return LF_MSA80 && ccMajor() >= 8 && Cm == ATT128_CM && heads == 8 && d == ATT128_D &&
         fitsSmem(SMEM_VG128) && fitsSmem(SMEM_OUT128);
}

inline void runVgToHeads128(const half* ln, const half* Wv, const half* Wg,
                            half* vh, half* gate, int sc, int n, int ldw) {
#if defined(LF_AF3_MAIN_TU) && LF_MSA80 && (LF_TC5_MSA & 2)
  if (ccOf() == 100 && tc5msa::tryVg(ln, Wv, Wg, vh, gate, sc, n, ldw)) return;
#endif
  static LF_TLS bool attr = false;
  if (!attr) { smemAttr(vgToHeads128K, (int)SMEM_VG128); attr = true; }
  dim3 grid(4u, (unsigned)((ldw + 3) / 4), (unsigned)((sc + ATT128_R - 1) / ATT128_R));
  vgToHeads128K<<<grid, 128, SMEM_VG128, STREAM>>>(ln, Wv, Wg, vh, gate, sc, n, ldw);
  CK(cudaGetLastError());
}

inline void runFromHeadsOut128(const half* oh, const half* gate, const half* Wout,
                               float* msa, int sc, int n, bool m16 = false) {
#if defined(LF_AF3_MAIN_TU) && LF_MSA80 && (LF_TC5_MSA & 2)
  if (!m16 && ccOf() == 100 && tc5msa::tryOut(oh, gate, Wout, msa, sc, n)) return;
#endif
  dim3 grid((unsigned)((n + 3) / 4), (unsigned)((sc + ATT128_R - 1) / ATT128_R));
#if LF_MSA_BF16
  if (m16) {
    static LF_TLS bool attr16 = false;
    if (!attr16) { smemAttr((fromHeadsOut128K<__nv_bfloat16>), (int)SMEM_OUT128); attr16 = true; }
    fromHeadsOut128K<__nv_bfloat16><<<grid, 256, SMEM_OUT128, STREAM>>>(oh, gate, Wout, msa, sc, n);
    CK(cudaGetLastError());
    return;
  }
#else
  (void)m16;
#endif
  static LF_TLS bool attr = false;
  if (!attr) { smemAttr((fromHeadsOut128K<float>), (int)SMEM_OUT128); attr = true; }
  fromHeadsOut128K<float><<<grid, 256, SMEM_OUT128, STREAM>>>(oh, gate, Wout, msa, sc, n);
  CK(cudaGetLastError());
}

#endif  // LF_MSA80_DEVICE_ONLY
#undef M80_TC5_OPM
}  // namespace msa80
#if defined(LF_KSHARD_EXPLICIT) && LF_KSHARD_EXPLICIT && LF_OWN(0) && LF_KSHARD_HALF1 && LF_MSA_BF16
template __global__ void msa80::opmInWideK<128, false, __nv_bfloat16>(const float*, const float*, const float*, half*, const float*, const float*, const half*, const half*, const float*, half*, half*, size_t);
template __global__ void msa80::opmInWideK<128, true, __nv_bfloat16>(const float*, const float*, const float*, half*, const float*, const float*, const half*, const half*, const float*, half*, half*, size_t);
template __global__ void msa80::opmInWideK<192, false, __nv_bfloat16>(const float*, const float*, const float*, half*, const float*, const float*, const half*, const half*, const float*, half*, half*, size_t);
template __global__ void msa80::opmInWideK<192, true, __nv_bfloat16>(const float*, const float*, const float*, half*, const float*, const float*, const half*, const half*, const float*, half*, half*, size_t);
template __global__ void msa80::fromHeadsOut128K<__nv_bfloat16>(const half*, const half*, const half*, float*, int, int);
#endif
