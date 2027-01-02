// fg2r64_sm12_tu.cu - Blackwell (sm_120a / sm_121a) 0-ULP bit-exact 2-CTA/SM (BK=48, 16 warps/SM)
// and 3-CTA/SM (BK=32, 12 warps/SM) 64-wide pair grid attention.
// Guarded strictly by #if LF_FG2R64_SM12 (empty TU when 0) and device body guarded by
// __CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210 so multi-arch builds stay 100% clean
// with 0 B stack / 0 B spills on every architecture.
#include "fg2r64_sm12.h"
#if LF_FG2R64_SM12
#include <algorithm>
#include <atomic>
#include <cmath>
#include <type_traits>
#if LF_FG2R64_RR_SM12
#include <mutex>
#endif

namespace fg2r64_sm12 {
static_assert(BK48_SMEM == 49152 && (size_t)2 * (BK48_SMEM + 1024) <= 102400, "BK48 fits 2 CTAs/SM in 100 KB");
static_assert(BK32_SMEM == 32768 && (size_t)3 * (BK32_SMEM + 1024) <= 102400, "BK32 fits 3 CTAs/SM in 100 KB");
static_assert((size_t)BK48_BQ * D * 2 <= BK48_STAGE, "BK48 Q and Gate fit in idle stage");
static_assert((size_t)BK48_WARPS * 16 * D * 2 <= BK48_STAGE, "BK48 epilogue fits idle stage");
static_assert((size_t)BK32_BQ * D * 2 <= BK32_STAGE, "BK32 Q and Gate fit in idle stage");
static_assert((size_t)BK32_WARPS * 16 * D * 2 <= BK32_STAGE, "BK32 epilogue fits idle stage");
#if LF_FG2R64_RR_SM12
static_assert(BK32_RR3_SMEM == 98304 && BK32_RR3_SMEM <= 101376, "BK32 RR=3 ST=3 fits 99 KB opt-in SMEM");
static_assert(BK48_RR2_SMEM == 73728 && BK48_RR2_SMEM <= 101376, "BK48 RR=2 MT=2 fits 99 KB opt-in SMEM");
static_assert((size_t)BK32_RR3 * BK32_RR3_BQ * D * 2 <= 2 * BK32_RR3_STAGE, "BK32 RR=3 Q/Gate fit in 2 stages");
static_assert((size_t)BK32_RR3_WARPS * 16 * D * 2 <= BK32_RR3_STAGE, "BK32 RR=3 epilogue fits 1 stage");
static_assert((size_t)BK48_RR2 * BK48_RR2_BQ * D * 2 <= BK48_RR2_STAGE, "BK48 RR=2 Q/Gate fit in 1 stage");
static_assert((size_t)BK48_RR2_WARPS * 16 * D * 2 <= BK48_RR2_STAGE, "BK48 RR=2 epilogue fits 1 stage");
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)
#define FG2R64_SM12_DEV 1
#define FG2R64_SM12_MINB2 2
#define FG2R64_SM12_MINB3 3
#else
#define FG2R64_SM12_DEV 0
#define FG2R64_SM12_MINB2 1
#define FG2R64_SM12_MINB3 1
#endif

#if FG2R64_SM12_DEV
constexpr float LOG2E = 1.4426950408889634f;
constexpr float SPEC_RISE = 8.f;
constexpr uint32_t ONES_H2 = 0x3C003C00u;

__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ __half2 asH2(uint32_t u) {
  __half2 h;
  asm("mov.b32 %0, %1;" : "=r"(*(uint32_t*)&h) : "r"(u));
  return h;
}
__device__ __forceinline__ uint32_t asU32(__half2 h) {
  uint32_t u;
  asm("mov.b32 %0, %1;" : "=r"(u) : "r"(*(const uint32_t*)&h));
  return u;
}
__device__ __forceinline__ uint32_t pack2(float a, float b) { return asU32(__floats2half2_rn(a, b)); }
__device__ __forceinline__ float sigmExact(float x) { return 1.f / (1.f + __expf(-x)); }
__device__ __forceinline__ uint32_t ex2h2(uint32_t u) {
  uint32_t r;
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(u));
  return r;
}
__device__ __forceinline__ void cp16u(uint32_t d, const void* s, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(s), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cpCommit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpWait() {
  asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}
__device__ __forceinline__ void ldsm4u(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void ldsm4tu(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void mma16816h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma16816f(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma16816_lsum(float& d0, float& d2, const uint32_t* a, uint32_t b0, uint32_t b1) {
  float d1, d3;
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,0f00000000,%2,0f00000000};"
               : "+f"(d0), "=f"(d1), "+f"(d2), "=f"(d3)
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  asm volatile("" :: "f"(d1), "f"(d3));
}
// Bank-conflict-free 8-chunk XOR swizzle for D=64 K/V/Q tiles (128 B/row, 0 padding)
__device__ __forceinline__ uint32_t kv64Off(int row, int c8) {
  return (uint32_t)((row << 7) | ((c8 ^ (row & 7)) << 4));
}
// Bank-conflict-free 6-chunk XOR swizzle for BK=48 Bias tiles (96 B/row, 0 padding):
// For row in 0..3, (6*row + 0) mod 8 = {0,6,4,2}; for row in 4..7, (6*row + 1) mod 8 = {1,7,5,3},
// so c8 ^ ((row >> 2) & 1) stays in [0..5] and maps every 8-row ldmatrix submatrix onto all 8 bank groups.
__device__ __forceinline__ uint32_t b48Off(int row, int c8) {
  return (uint32_t)((row * 6 + (c8 ^ ((row >> 2) & 1))) << 4);
}
// Bank-conflict-free 4-chunk XOR swizzle for BK=32 Bias tiles (64 B/row, 0 padding)
__device__ __forceinline__ uint32_t b32Off(int row, int c8) {
  return (uint32_t)((row << 6) | ((c8 ^ ((row >> 1) & 3)) << 4));
}
#endif

// =========================================================================
// 1) BK=48 Zero-Pad 0-ULP Exact D=64 Kernel (WARPS=8, MT=1, RR=1, BQ=128)
//    48 KB SMEM -> 2 CTAs/SM (16 warps/SM = 2.0x stock <64,4,48,1,1> occupancy),
//    <= 128 regs, 0 B spills, 2.0x K/V reuse (BQ=128 vs 64), 100% 0-ULP bit-exact.
// =========================================================================
template <class OT, bool HAS_QBIAS, bool SPEC>
__global__ void __launch_bounds__(BK48_WARPS * 32, FG2R64_SM12_MINB2)
fg2r64Sm12Bk48K(const half* __restrict__ qkvg, const half* __restrict__ bias, int biasStride,
                OT* __restrict__ out, int n, int heads, float scale, const float* __restrict__ qBias,
                size_t rowsTotal, size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                int sw) {
#if FG2R64_SM12_DEV
  constexpr int WARPS = BK48_WARPS, BK = BK48, BQ = BK48_BQ;
  constexpr int NT = WARPS * 32;            // 256
  constexpr size_t KV_BYTES = BK48_KV_BYTES; // 6,144 B
  constexpr size_t STAGE = BK48_STAGE;      // 24,576 B -> 2 stages = 48 KB (2 CTAs/SM = 16 warps/SM)
  constexpr int B_PER = 3;                  // 128 * 6 / 256 = 3 exact
  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t sb = su(smem);
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;

  size_t b = blockIdx.y, qt = blockIdx.x;
  if (sw > 0) {
    const size_t nq = gridDim.x, L = (size_t)blockIdx.y * nq + blockIdx.x, phb = rowsTotal * nq;
    const size_t r = L % phb, group = r / ((size_t)sw * nq), within = r % ((size_t)sw * nq);
    const size_t left = rowsTotal - group * (size_t)sw, gsz = left < (size_t)sw ? left : (size_t)sw;
    b = (L / phb) * rowsTotal + group * (size_t)sw + within % gsz;
    qt = within / gsz;
  } else if (sw < 0) {
    b = ((size_t)blockIdx.y % (size_t)heads) * rowsTotal + (size_t)blockIdx.y / (size_t)heads;
    qt = blockIdx.x;
  }
  const int h = (int)(b / rowsTotal);
  const size_t rl = b % rowsTotal;
  const int Wd = heads * D;
  const half* base = qkvg + rl * rowStride + h * D;
  const int q0 = (int)qt * BQ;
  const half* biasHead = bias + (size_t)h * n * biasStride;

  const uint32_t bStOff = (uint32_t)(2 * KV_BYTES);
  const int jj0 = tid >> 3, c8k = tid & 7;
  const uint32_t kvSm0 = kv64Off(jj0, c8k);
  size_t kvCur0 = (size_t)jj0 * posStride + Wd + c8k * 8;
  const size_t kv32Step = (size_t)32 * posStride;
  const size_t kvStep = (size_t)BK * posStride;

  size_t bCur[B_PER];
  uint32_t bSm[B_PER];
  int bC[B_PER];
  bool bRow[B_PER];
#pragma unroll
  for (int k = 0; k < B_PER; ++k) {
    const int u = k * NT + tid, qi = u / 6, c8 = u - qi * 6, i = q0 + qi;
    bRow[k] = (i < n);
    bC[k] = c8 * 8;
    bSm[k] = bStOff + b48Off(qi, c8);
    bCur[k] = (size_t)(i < n ? i : 0) * biasStride + c8 * 8;
  }

  auto issueFast = [&](int st) {
    const uint32_t stBase = sb + (st ? (uint32_t)STAGE : 0u);
    {
      const half* src0 = base + kvCur0;
      const uint32_t dst0 = stBase + kvSm0;
      cp16u(dst0, src0, true);
      cp16u(dst0 + (uint32_t)KV_BYTES, src0 + Wd, true);
    }
    if (tid < 128) {
      const half* src1 = base + (kvCur0 + kv32Step);
      const uint32_t dst1 = stBase + kvSm0 + 4096u;
      cp16u(dst1, src1, true);
      cp16u(dst1 + (uint32_t)KV_BYTES, src1 + Wd, true);
    }
    kvCur0 += kvStep;
#pragma unroll
    for (int k = 0; k < B_PER; ++k) {
      cp16u(stBase + bSm[k], biasHead + (bRow[k] ? bCur[k] : 0), bRow[k]);
      bCur[k] += BK;
    }
    cpCommit();
  };
  auto issueLast = [&](int j0, int st) {
    const uint32_t stBase = sb + (st ? (uint32_t)STAGE : 0u);
    {
      const bool ok0 = (j0 + jj0 < n);
      const half* src0 = base + (ok0 ? kvCur0 : (size_t)Wd);
      const uint32_t dst0 = stBase + kvSm0;
      cp16u(dst0, src0, ok0);
      cp16u(dst0 + (uint32_t)KV_BYTES, src0 + Wd, ok0);
    }
    if (tid < 128) {
      const bool ok1 = (j0 + jj0 + 32 < n);
      const half* src1 = base + (ok1 ? kvCur0 + kv32Step : (size_t)Wd);
      const uint32_t dst1 = stBase + kvSm0 + 4096u;
      cp16u(dst1, src1, ok1);
      cp16u(dst1 + (uint32_t)KV_BYTES, src1 + Wd, ok1);
    }
#pragma unroll
    for (int k = 0; k < B_PER; ++k) {
      const bool ok = bRow[k] && (j0 + bC[k] < n);
      cp16u(stBase + bSm[k], biasHead + (ok ? bCur[k] : 0), ok);
    }
    cpCommit();
  };
  auto issueGate = [&](int st) {
    int tidG = (int)threadIdx.x;
    asm("" : "+r"(tidG));
    const uint32_t gBase = sb + (st ? (uint32_t)STAGE : 0u);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int u = k * NT + tidG, qr = u >> 3, c8 = u & 7, i = q0 + qr;
      cp16u(gBase + (uint32_t)((qr * D + c8 * 8) * 2),
            (i < n) ? (base + (size_t)i * posStride + 3 * Wd + c8 * 8) : base, i < n);
    }
    cpCommit();
  };

  const int tiles = (n + BK - 1) / BK;
  if (n >= BK) { issueFast(0); }
  else { issueLast(0, 0); }

  const bool warpLive = q0 + warp * 16 < n;
  const int i0 = q0 + warp * 16 + g, i1 = i0 + 8;
  uint32_t qa[4][4];
  if constexpr (!HAS_QBIAS) {
    uint8_t* Qs = smem + STAGE;
    const uint32_t qsBase = sb + (uint32_t)STAGE;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int u = k * NT + tid, qr = u >> 3, c8 = u & 7, i = q0 + qr;
      *reinterpret_cast<uint4*>(Qs + kv64Off(qr, c8)) =
          (i < n) ? *reinterpret_cast<const uint4*>(base + (size_t)i * posStride + c8 * 8)
                  : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();
    const bool r0Ok = (i0 < n), r1Ok = (i1 < n);
    auto scaleQ2 = [&](uint32_t u, bool ok) -> uint32_t {
      if (!ok) return 0u;
      const float2 f = __half22float2(asH2(u));
      return pack2(f.x * scale * LOG2E, f.y * scale * LOG2E);
    };
    const int qr = warp * 16 + (lane & 15);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      uint32_t raw[4];
      ldsm4u(raw, qsBase + kv64Off(qr, ks * 2 + (lane >> 4)));
      qa[ks][0] = scaleQ2(raw[0], r0Ok);
      qa[ks][1] = scaleQ2(raw[1], r1Ok);
      qa[ks][2] = scaleQ2(raw[2], r0Ok);
      qa[ks][3] = scaleQ2(raw[3], r1Ok);
    }
  } else {
    auto q2 = [&](int i, int e) -> uint32_t {
      if (i >= n) return 0u;
      float2 f = __half22float2(*reinterpret_cast<const half2*>(base + (size_t)i * posStride + e));
      f.x += qBias[h * D + e];
      f.y += qBias[h * D + e + 1];
      return pack2(f.x * scale * LOG2E, f.y * scale * LOG2E);
    };
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int e = ks * 16 + tig * 2;
      qa[ks][0] = q2(i0, e);     qa[ks][1] = q2(i1, e);
      qa[ks][2] = q2(i0, e + 8); qa[ks][3] = q2(i1, e + 8);
    }
  }

  float o[8][4] = {};
  __half2 mxh = asH2(0xFC00FC00u);
  float lsum0 = 0.f, lsum2 = 0.f;
  const int brow = warp * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), bCAdd = lane >> 4;
  const int kLane7 = lane & 7, kLaneC = lane >> 3;
  const int vRowL = ((lane >> 3) & 1) * 8 + (lane & 7), vCAdd = lane >> 4;

  auto computeTile = [&](int st, bool isFirst, bool isLast, int j0) {
    const uint32_t stBase = sb + (st ? (uint32_t)STAGE : 0u);
    const uint32_t K = stBase, V = K + (uint32_t)KV_BYTES, B = stBase + bStOff;
    uint32_t sh[6][2];
#pragma unroll
    for (int nt = 0; nt < 6; nt += 2) {
      uint32_t r4[4];
      ldsm4u(r4, B + b48Off(brow, nt + bCAdd));
      sh[nt][0] = r4[0];     sh[nt][1] = r4[1];
      sh[nt + 1][0] = r4[2]; sh[nt + 1][1] = r4[3];
    }
    if (isLast) {
#pragma unroll
      for (int nt = 0; nt < 6; ++nt) {
        const int jg = j0 + nt * 8 + tig * 2;
        if (jg >= n) {
          sh[nt][0] = (sh[nt][0] & 0xFFFF0000u) | 0xFC00u;
          sh[nt][1] = (sh[nt][1] & 0xFFFF0000u) | 0xFC00u;
        }
        if (jg + 1 >= n) {
          sh[nt][0] = (sh[nt][0] & 0xFFFFu) | 0xFC000000u;
          sh[nt][1] = (sh[nt][1] & 0xFFFFu) | 0xFC000000u;
        }
      }
    }
    uint32_t kb[2][4];
    ldsm4u(kb[0], K + kv64Off(kLane7, kLaneC));
#pragma unroll
    for (int s = 0; s < 12; ++s) {
      const int cur = s & 1, nt = s >> 1, k2 = s & 1;
      if (s + 1 < 12) {
        ldsm4u(kb[cur ^ 1], K + kv64Off(((s + 1) >> 1) * 8 + kLane7, ((s + 1) & 1) * 4 + kLaneC));
      }
      mma16816h(sh[nt], qa[2 * k2],     kb[cur][0], kb[cur][1]);
      mma16816h(sh[nt], qa[2 * k2 + 1], kb[cur][2], kb[cur][3]);
    }

    __half2 x0 = asH2(sh[0][0]), x1 = asH2(sh[0][1]);
#pragma unroll
    for (int nt = 1; nt < 6; ++nt) {
      x0 = __hmax2(x0, asH2(sh[nt][0]));
      x1 = __hmax2(x1, asH2(sh[nt][1]));
    }
    const float t0_ = fmaxf(__low2float(x0), __high2float(x0));
    const float t1_ = fmaxf(__low2float(x1), __high2float(x1));
    bool full = true;
    if constexpr (SPEC) {
      if (!isFirst) {
        const bool over = (t0_ > __low2float(mxh) + SPEC_RISE) || (t1_ > __high2float(mxh) + SPEC_RISE);
        full = __any_sync(~0u, over);
      }
    }
    uint32_t vb[2][4];
    ldsm4tu(vb[0], V + kv64Off(vRowL, vCAdd));
    if (full) {
      float t0 = t0_, t1 = t1_;
      t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 1));
      t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 2));
      t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 1));
      t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 2));
      if (isFirst) {
        mxh = __floats2half2_rn(t0, t1);
      } else {
        const float m0 = __low2float(mxh), m1 = __high2float(mxh);
        const __half2 nm = __floats2half2_rn(fmaxf(m0, t0), fmaxf(m1, t1));
        const float c0 = exp2f(m0 - __low2float(nm)), c1 = exp2f(m1 - __high2float(nm));
        mxh = nm;
#pragma unroll
        for (int et = 0; et < 8; ++et) {
          o[et][0] *= c0; o[et][1] *= c0;
          o[et][2] *= c1; o[et][3] *= c1;
        }
        lsum0 *= c0; lsum2 *= c1;
      }
    }
    const uint32_t mxu = asU32(mxh);
    const __half2 hn0 = asH2(__byte_perm(mxu, mxu, 0x1010u));
    const __half2 hn1 = asH2(__byte_perm(mxu, mxu, 0x3232u));
#pragma unroll
    for (int t = 0; t < 3; ++t) {
      uint32_t pa[4] = {
          ex2h2(asU32(__hsub2(asH2(sh[2 * t][0]),     hn0))),
          ex2h2(asU32(__hsub2(asH2(sh[2 * t][1]),     hn1))),
          ex2h2(asU32(__hsub2(asH2(sh[2 * t + 1][0]), hn0))),
          ex2h2(asU32(__hsub2(asH2(sh[2 * t + 1][1]), hn1)))
      };
      mma16816_lsum(lsum0, lsum2, pa, ONES_H2, ONES_H2);
#pragma unroll
      for (int et = 0; et < 8; et += 2) {
        const int cur = (et >> 1) & 1;
        if (et + 2 < 8) {
          ldsm4tu(vb[cur ^ 1], V + kv64Off(t * 16 + vRowL, et + 2 + vCAdd));
        } else if (t + 1 < 3) {
          ldsm4tu(vb[cur ^ 1], V + kv64Off((t + 1) * 16 + vRowL, vCAdd));
        }
        mma16816f(o[et],     pa, vb[cur][0], vb[cur][1]);
        mma16816f(o[et + 1], pa, vb[cur][2], vb[cur][3]);
      }
    }
  };

  for (int tile = 0; tile < tiles - 1; ++tile) {
    const int st = tile & 1;
    cpWait<0>();
    __syncthreads();
    if (tile + 2 < tiles || (tiles * BK == n)) { issueFast(st ^ 1); }
    else { issueLast((tile + 1) * BK, st ^ 1); }
    if (warpLive) { computeTile(st, tile == 0, false, 0); }
  }
  {
    const int last = tiles - 1, st = last & 1;
    cpWait<0>();
    __syncthreads();
    issueGate(st ^ 1);
    if (warpLive) { computeTile(st, last == 0, (tiles * BK > n), last * BK); }
  }

  cpWait<0>();
  __syncthreads();
  if (!warpLive) return;
  const half* G = reinterpret_cast<const half*>(smem + (size_t)(tiles & 1) * STAGE);
  uint8_t* Os = smem + (size_t)((tiles - 1) & 1) * STAGE + (size_t)warp * (16 * 128);
  auto cv = [](float x, float y) {
    if constexpr (std::is_same_v<OT, half>) { return __floats2half2_rn(x, y); }
    else { return __floats2bfloat162_rn(x, y); }
  };
  using OT2 = decltype(cv(0.f, 0.f));
  const float inv0 = 1.f / lsum0, inv1 = 1.f / lsum2;
  const int r0 = warp * 16 + g, r1 = r0 + 8;
#pragma unroll
  for (int et = 0; et < 8; ++et) {
    const int e = et * 8 + tig * 2;
    const float2 a = __half22float2(*reinterpret_cast<const half2*>(G + r0 * D + e));
    const float2 b2 = __half22float2(*reinterpret_cast<const half2*>(G + r1 * D + e));
    *reinterpret_cast<OT2*>(Os + g * 128 + ((et ^ g) << 4) + tig * 4) =
        cv(o[et][0] * inv0 * sigmExact(a.x), o[et][1] * inv0 * sigmExact(a.y));
    *reinterpret_cast<OT2*>(Os + (g + 8) * 128 + ((et ^ g) << 4) + tig * 4) =
        cv(o[et][2] * inv1 * sigmExact(b2.x), o[et][3] * inv1 * sigmExact(b2.y));
  }
  __syncwarp();
#pragma unroll
  for (int u = lane; u < 128; u += 32) {
    const int r = u >> 3, c8 = u & 7, i = q0 + warp * 16 + r;
    if (i < n) {
      *reinterpret_cast<uint4*>(out + rl * outRowStride + (size_t)i * outPosStride + h * D + c8 * 8) =
          *reinterpret_cast<const uint4*>(Os + r * 128 + ((c8 ^ (r & 7)) << 4));
    }
  }
#else
  (void)qkvg; (void)bias; (void)biasStride; (void)out; (void)n; (void)heads; (void)scale; (void)qBias;
  (void)rowsTotal; (void)rowStride; (void)posStride; (void)outRowStride; (void)outPosStride; (void)sw;
#endif
}

// =========================================================================
// 2) BK=32 Zero-Pad 0-ULP Exact D=64 Kernel (n >= 768: WARPS=4, MT=2, RR=1, BQ=128)
//    32 KB SMEM -> 3 CTAs/SM (12 warps/SM = 1.5x stock <64,4,32,2,1> occupancy),
//    <= 168 regs, 0 B spills, 100% 0-ULP bit-exact.
// =========================================================================
template <class OT, bool HAS_QBIAS>
__global__ void __launch_bounds__(BK32_WARPS * 32, FG2R64_SM12_MINB3)
fg2r64Sm12Bk32K(const half* __restrict__ qkvg, const half* __restrict__ bias, int biasStride,
                OT* __restrict__ out, int n, int heads, float scale, const float* __restrict__ qBias,
                size_t rowsTotal, size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                int sw) {
#if FG2R64_SM12_DEV
  constexpr int WARPS = BK32_WARPS, MT = BK32_MT, BK = BK32, BQ = BK32_BQ;
  constexpr int NT = WARPS * 32;            // 128
  constexpr size_t KV_BYTES = BK32_KV_BYTES; // 4,096 B
  constexpr size_t STAGE = BK32_STAGE;      // 16,384 B -> 2 stages = 32 KB (3 CTAs/SM = 12 warps/SM)
  constexpr int KV_PER = 256 / NT;          // 2
  constexpr int B_PER = (BQ * 4) / NT;      // 4
  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t sb = su(smem);
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;

  size_t b = blockIdx.y, qt = blockIdx.x;
  if (sw > 0) {
    const size_t nq = gridDim.x, L = (size_t)blockIdx.y * nq + blockIdx.x, phb = rowsTotal * nq;
    const size_t r = L % phb, group = r / ((size_t)sw * nq), within = r % ((size_t)sw * nq);
    const size_t left = rowsTotal - group * (size_t)sw, gsz = left < (size_t)sw ? left : (size_t)sw;
    b = (L / phb) * rowsTotal + group * (size_t)sw + within % gsz;
    qt = within / gsz;
  } else if (sw < 0) {
    b = ((size_t)blockIdx.y % (size_t)heads) * rowsTotal + (size_t)blockIdx.y / (size_t)heads;
    qt = blockIdx.x;
  }
  const int h = (int)(b / rowsTotal);
  const size_t rl = b % rowsTotal;
  const int Wd = heads * D;
  const half* base = qkvg + rl * rowStride + h * D;
  const int q0 = (int)qt * BQ;
  const half* biasHead = bias + (size_t)h * n * biasStride;

  const uint32_t bStOff = (uint32_t)(2 * KV_BYTES);
  const uint32_t kvSm0 = kv64Off(tid >> 3, tid & 7);
  size_t kvCur0 = (size_t)(tid >> 3) * posStride + Wd + (tid & 7) * 8;
  const size_t kvHalfStep = (size_t)16 * posStride;
  const uint32_t bSm0 = bStOff + b32Off(tid >> 2, tid & 3);
  size_t bCur0 = (size_t)(q0 + (tid >> 2)) * biasStride + (tid & 3) * 8;
  const size_t bSliceStep = (size_t)32 * biasStride;
  uint32_t bRowMask = 0u;
#pragma unroll
  for (int k = 0; k < B_PER; ++k) {
    if (q0 + (tid >> 2) + k * 32 < n) { bRowMask |= (1u << k); }
  }
  const size_t kvStep = (size_t)BK * posStride;

  auto issueFast = [&](int st) {
    const uint32_t stBase = sb + (st ? (uint32_t)STAGE : 0u);
#pragma unroll
    for (int k = 0; k < KV_PER; ++k) {
      const half* src = base + (kvCur0 + (size_t)k * kvHalfStep);
      const uint32_t dst = stBase + kvSm0 + (uint32_t)(k * 2048);
      cp16u(dst, src, true);
      cp16u(dst + (uint32_t)KV_BYTES, src + Wd, true);
    }
    kvCur0 += kvStep;
#pragma unroll
    for (int k = 0; k < B_PER; ++k) {
      const bool ok = ((bRowMask >> k) & 1u) != 0u;
      cp16u(stBase + bSm0 + (uint32_t)(k * 2048), biasHead + (ok ? bCur0 + (size_t)k * bSliceStep : 0), ok);
    }
    bCur0 += BK;
    cpCommit();
  };
  auto issueLast = [&](int j0, int st) {
    const uint32_t stBase = sb + (st ? (uint32_t)STAGE : 0u);
    const int jj0 = tid >> 3;
#pragma unroll
    for (int k = 0; k < KV_PER; ++k) {
      const bool ok = (j0 + jj0 + k * 16 < n);
      const half* src = base + (ok ? kvCur0 + (size_t)k * kvHalfStep : (size_t)Wd);
      const uint32_t dst = stBase + kvSm0 + (uint32_t)(k * 2048);
      cp16u(dst, src, ok);
      cp16u(dst + (uint32_t)KV_BYTES, src + Wd, ok);
    }
    const int bc = (tid & 3) * 8;
#pragma unroll
    for (int k = 0; k < B_PER; ++k) {
      const bool ok = (((bRowMask >> k) & 1u) != 0u) && (j0 + bc < n);
      cp16u(stBase + bSm0 + (uint32_t)(k * 2048), biasHead + (ok ? bCur0 + (size_t)k * bSliceStep : 0), ok);
    }
    cpCommit();
  };
  auto issueGate = [&](int st) {
    int tidG = (int)threadIdx.x;
    asm("" : "+r"(tidG));
    const uint32_t gBase = sb + (st ? (uint32_t)STAGE : 0u);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int u = k * NT + tidG, qr = u >> 3, c8 = u & 7, i = q0 + qr;
      cp16u(gBase + (uint32_t)((qr * D + c8 * 8) * 2),
            (i < n) ? (base + (size_t)i * posStride + 3 * Wd + c8 * 8) : base, i < n);
    }
    cpCommit();
  };

  const int tiles = (n + BK - 1) / BK;
  if (n >= BK) { issueFast(0); }
  else { issueLast(0, 0); }

  const bool warpLive = q0 + warp * 16 * MT < n;
  uint32_t qa[MT][4][4];
  if constexpr (!HAS_QBIAS) {
    uint8_t* Qs = smem + STAGE;
    const uint32_t qsBase = sb + (uint32_t)STAGE;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int u = k * NT + tid, qr = u >> 3, c8 = u & 7, i = q0 + qr;
      *reinterpret_cast<uint4*>(Qs + kv64Off(qr, c8)) =
          (i < n) ? *reinterpret_cast<const uint4*>(base + (size_t)i * posStride + c8 * 8)
                  : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();
    auto scaleQ2 = [&](uint32_t u, bool ok) -> uint32_t {
      if (!ok) return 0u;
      const float2 f = __half22float2(asH2(u));
      return pack2(f.x * scale * LOG2E, f.y * scale * LOG2E);
    };
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int i0 = q0 + warp * 16 * MT + mt * 16 + g;
      const bool r0Ok = (i0 < n), r1Ok = (i0 + 8 < n);
      const int qr = warp * 16 * MT + mt * 16 + (lane & 15);
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        uint32_t raw[4];
        ldsm4u(raw, qsBase + kv64Off(qr, ks * 2 + (lane >> 4)));
        qa[mt][ks][0] = scaleQ2(raw[0], r0Ok);
        qa[mt][ks][1] = scaleQ2(raw[1], r1Ok);
        qa[mt][ks][2] = scaleQ2(raw[2], r0Ok);
        qa[mt][ks][3] = scaleQ2(raw[3], r1Ok);
      }
    }
  } else {
    auto q2 = [&](int i, int e) -> uint32_t {
      if (i >= n) return 0u;
      float2 f = __half22float2(*reinterpret_cast<const half2*>(base + (size_t)i * posStride + e));
      f.x += qBias[h * D + e];
      f.y += qBias[h * D + e + 1];
      return pack2(f.x * scale * LOG2E, f.y * scale * LOG2E);
    };
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int i0 = q0 + warp * 16 * MT + mt * 16 + g;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int e = ks * 16 + tig * 2;
        qa[mt][ks][0] = q2(i0, e);     qa[mt][ks][1] = q2(i0 + 8, e);
        qa[mt][ks][2] = q2(i0, e + 8); qa[mt][ks][3] = q2(i0 + 8, e + 8);
      }
    }
  }

  float o[MT][8][4] = {};
  __half2 mxh[MT];
  float lsum0[MT] = {}, lsum2[MT] = {};
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) { mxh[mt] = asH2(0xFC00FC00u); }
  const uint32_t bOff0 = b32Off(warp * 16 * MT + ((lane >> 3) & 1) * 8 + (lane & 7), lane >> 4);
  const uint32_t kOff0 = kv64Off(lane & 7, lane >> 3);
  const uint32_t vOff0 = kv64Off(((lane >> 3) & 1) * 8 + (lane & 7), lane >> 4);

  auto computeTile = [&](int st, bool isFirst, bool isLast, int j0) {
    const uint32_t stBase = sb + (st ? (uint32_t)STAGE : 0u);
    const uint32_t K = stBase, V = K + (uint32_t)KV_BYTES, B = stBase + bStOff;
    uint32_t sh[MT][4][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
      for (int nt = 0; nt < 4; nt += 2) {
        uint32_t r4[4];
        ldsm4u(r4, B + ((bOff0 ^ (uint32_t)(nt << 4)) + (uint32_t)(mt * 1024)));
        sh[mt][nt][0] = r4[0];     sh[mt][nt][1] = r4[1];
        sh[mt][nt + 1][0] = r4[2]; sh[mt][nt + 1][1] = r4[3];
      }
    }
    if (isLast) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int jg = j0 + nt * 8 + tig * 2;
          if (jg >= n) {
            sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFF0000u) | 0xFC00u;
            sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFF0000u) | 0xFC00u;
          }
          if (jg + 1 >= n) {
            sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u;
            sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u;
          }
        }
      }
    }
    uint32_t kb[2][4];
    ldsm4u(kb[0], K + kOff0);
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int cur = s & 1, nt = s >> 1, k2 = s & 1;
      if (s + 1 < 8) {
        ldsm4u(kb[cur ^ 1], K + ((kOff0 ^ (uint32_t)(((s + 1) & 1) << 6)) + (uint32_t)(((s + 1) >> 1) * 1024)));
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        mma16816h(sh[mt][nt], qa[mt][2 * k2],     kb[cur][0], kb[cur][1]);
        mma16816h(sh[mt][nt], qa[mt][2 * k2 + 1], kb[cur][2], kb[cur][3]);
      }
    }

    float t0_[MT], t1_[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      __half2 x0 = asH2(sh[mt][0][0]), x1 = asH2(sh[mt][0][1]);
#pragma unroll
      for (int nt = 1; nt < 4; ++nt) {
        x0 = __hmax2(x0, asH2(sh[mt][nt][0]));
        x1 = __hmax2(x1, asH2(sh[mt][nt][1]));
      }
      t0_[mt] = fmaxf(__low2float(x0), __high2float(x0));
      t1_[mt] = fmaxf(__low2float(x1), __high2float(x1));
    }
    bool full = true;
    if (!isFirst) {
      bool over = false;
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        over |= (t0_[mt] > __low2float(mxh[mt]) + SPEC_RISE) || (t1_[mt] > __high2float(mxh[mt]) + SPEC_RISE);
      }
      full = __any_sync(~0u, over);
    }
    uint32_t vb[2][4];
    ldsm4tu(vb[0], V + vOff0);
    if (full) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        float t0 = t0_[mt], t1 = t1_[mt];
        t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 1));
        t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 2));
        t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 1));
        t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 2));
        if (isFirst) {
          mxh[mt] = __floats2half2_rn(t0, t1);
        } else {
          const float m0 = __low2float(mxh[mt]), m1 = __high2float(mxh[mt]);
          const __half2 nm = __floats2half2_rn(fmaxf(m0, t0), fmaxf(m1, t1));
          const float c0 = exp2f(m0 - __low2float(nm)), c1 = exp2f(m1 - __high2float(nm));
          mxh[mt] = nm;
#pragma unroll
          for (int et = 0; et < 8; ++et) {
            o[mt][et][0] *= c0; o[mt][et][1] *= c0;
            o[mt][et][2] *= c1; o[mt][et][3] *= c1;
          }
          lsum0[mt] *= c0; lsum2[mt] *= c1;
        }
      }
    }
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      uint32_t pa[MT][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const uint32_t mxu = asU32(mxh[mt]);
        const __half2 hn0 = asH2(__byte_perm(mxu, mxu, 0x1010u));
        const __half2 hn1 = asH2(__byte_perm(mxu, mxu, 0x3232u));
        pa[mt][0] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t][0]),     hn0)));
        pa[mt][1] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t][1]),     hn1)));
        pa[mt][2] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t + 1][0]), hn0)));
        pa[mt][3] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t + 1][1]), hn1)));
        mma16816_lsum(lsum0[mt], lsum2[mt], pa[mt], ONES_H2, ONES_H2);
      }
#pragma unroll
      for (int et = 0; et < 8; et += 2) {
        const int cur = (et >> 1) & 1;
        if (et + 2 < 8) {
          ldsm4tu(vb[cur ^ 1], V + ((vOff0 ^ (uint32_t)((et + 2) << 4)) + (uint32_t)(t * 2048)));
        } else if (t + 1 < 2) {
          ldsm4tu(vb[cur ^ 1], V + (vOff0 + 2048u));
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          mma16816f(o[mt][et],     pa[mt], vb[cur][0], vb[cur][1]);
          mma16816f(o[mt][et + 1], pa[mt], vb[cur][2], vb[cur][3]);
        }
      }
    }
  };

  for (int tile = 0; tile < tiles - 1; ++tile) {
    const int st = tile & 1;
    cpWait<0>();
    __syncthreads();
    if (tile + 2 < tiles || (tiles * BK == n)) { issueFast(st ^ 1); }
    else { issueLast((tile + 1) * BK, st ^ 1); }
    if (warpLive) { computeTile(st, tile == 0, false, 0); }
  }
  {
    const int last = tiles - 1, st = last & 1;
    cpWait<0>();
    __syncthreads();
    issueGate(st ^ 1);
    if (warpLive) { computeTile(st, last == 0, (tiles * BK > n), last * BK); }
  }

  cpWait<0>();
  __syncthreads();
  if (!warpLive) return;
  const half* G = reinterpret_cast<const half*>(smem + (size_t)(tiles & 1) * STAGE);
  uint8_t* Os = smem + (size_t)((tiles - 1) & 1) * STAGE + (size_t)warp * (16 * 128);
  auto cv = [](float x, float y) {
    if constexpr (std::is_same_v<OT, half>) { return __floats2half2_rn(x, y); }
    else { return __floats2bfloat162_rn(x, y); }
  };
  using OT2 = decltype(cv(0.f, 0.f));
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const float inv0 = 1.f / lsum0[mt], inv1 = 1.f / lsum2[mt];
    const int r0 = warp * 16 * MT + mt * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int et = 0; et < 8; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 a = __half22float2(*reinterpret_cast<const half2*>(G + r0 * D + e));
      const float2 b2 = __half22float2(*reinterpret_cast<const half2*>(G + r1 * D + e));
      *reinterpret_cast<OT2*>(Os + g * 128 + ((et ^ g) << 4) + tig * 4) =
          cv(o[mt][et][0] * inv0 * sigmExact(a.x), o[mt][et][1] * inv0 * sigmExact(a.y));
      *reinterpret_cast<OT2*>(Os + (g + 8) * 128 + ((et ^ g) << 4) + tig * 4) =
          cv(o[mt][et][2] * inv1 * sigmExact(b2.x), o[mt][et][3] * inv1 * sigmExact(b2.y));
    }
    __syncwarp();
#pragma unroll
    for (int u = lane; u < 128; u += 32) {
      const int r = u >> 3, c8 = u & 7, i = q0 + warp * 16 * MT + mt * 16 + r;
      if (i < n) {
        *reinterpret_cast<uint4*>(out + rl * outRowStride + (size_t)i * outPosStride + h * D + c8 * 8) =
            *reinterpret_cast<const uint4*>(Os + r * 128 + ((c8 ^ (r & 7)) << 4));
      }
    }
    __syncwarp();
  }
#else
  (void)qkvg; (void)bias; (void)biasStride; (void)out; (void)n; (void)heads; (void)scale; (void)qBias;
  (void)rowsTotal; (void)rowStride; (void)posStride; (void)outRowStride; (void)outPosStride; (void)sw;
#endif
}

#if LF_FG2R64_RR_SM12
#if FG2R64_SM12_DEV
template <int RR>
__device__ __forceinline__ void decodeCtaRr(size_t rowsTotal, int heads, int sw,
                                            int& hOut, size_t& rl0Out, int& q0Out) {
  const size_t rowBlocks = (rowsTotal + (size_t)(RR - 1)) / (size_t)RR;
  size_t b = blockIdx.y, qt = blockIdx.x;
  if (sw > 0) {
    const size_t nq = gridDim.x, L = (size_t)blockIdx.y * nq + blockIdx.x, phb = rowBlocks * nq;
    const size_t r = L % phb, group = r / ((size_t)sw * nq), within = r % ((size_t)sw * nq);
    const size_t left = rowBlocks - group * (size_t)sw, gsz = left < (size_t)sw ? left : (size_t)sw;
    b = (L / phb) * rowBlocks + group * (size_t)sw + within % gsz;
    qt = within / gsz;
  } else if (sw < 0) {
    b = ((size_t)blockIdx.y % (size_t)heads) * rowBlocks + (size_t)blockIdx.y / (size_t)heads;
    qt = blockIdx.x;
  }
  hOut = (int)(b / rowBlocks);
  rl0Out = (b % rowBlocks) * (size_t)RR;
  q0Out = (int)qt * 128;
}
#endif

// =========================================================================
// 3) Opt-in BK=32 RR=3 3-Stage 0-ULP Exact Kernel (n >= 768: WARPS=12, MT=2, RR=3, BQ=128, ST=3)
//    96 KB SMEM -> 1 CTA/SM (12 warps/SM), <= 168 regs, 0 B spills, 3x less Bias traffic,
//    3-stage cp.async pipeline (2 tiles in flight), overlapped cp.async Gate prefetch, 100% 0-ULP bit-exact.
// =========================================================================
template <class OT, bool HAS_QBIAS>
__global__ void __launch_bounds__(BK32_RR3_WARPS * 32, 1)
fg2r64Sm12Bk32Rr3K(const half* __restrict__ qkvg, const half* __restrict__ bias, int biasStride,
                   OT* __restrict__ out, int n, int heads, float scale, const float* __restrict__ qBias,
                   size_t rowsTotal, size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                   int sw) {
#if FG2R64_SM12_DEV
  constexpr int MT = 2, BK = BK32;
  constexpr size_t KV_BYTES = BK32_KV_BYTES;
  constexpr size_t STAGE = BK32_RR3_STAGE;
  constexpr uint32_t B_OFF = (uint32_t)(BK32_RR3 * 2 * KV_BYTES);  // 24,576 B

  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t sb = su(smem);
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int rg = warp >> 2, rw = warp & 3, rtid = tid & 127;

  int h; size_t rl0; int q0;
  decodeCtaRr<BK32_RR3>(rowsTotal, heads, sw, h, rl0, q0);
  const size_t rl = rl0 + (size_t)rg;
  const bool rowLive = rl < rowsTotal;
  const int Wd = heads * D;
  const half* base = qkvg + (rowLive ? rl : 0) * rowStride + h * D;
  const half* biasHead = bias + (size_t)h * n * biasStride;

  const half* kvPtr = base + (size_t)(rtid >> 3) * posStride + Wd + (rtid & 7) * 8;
  const half* bPtr = biasHead + (size_t)(q0 + (tid >> 2) < n ? (q0 + (tid >> 2)) : 0) * biasStride + (tid & 3) * 8;
  const uint32_t smPack = ((uint32_t)(rg * 8192) + kv64Off(rtid >> 3, rtid & 7)) |
                          ((B_OFF + b32Off(tid >> 2, tid & 3)) << 16);
  const uint32_t flags = (rowLive ? 1u : 0u) |
                         ((q0 + (tid >> 2) < n) ? 2u : 0u) |
                         ((tid < 128 && q0 + (tid >> 2) + 96 < n) ? 4u : 0u) |
                         ((rowLive && q0 + rw * 32 < n) ? 8u : 0u);

  auto issueFast = [&](int st) {
    const uint32_t stBase = sb + (uint32_t)((size_t)st * STAGE);
    const bool rLive = (flags & 1u) != 0u;
    const uint32_t d0 = stBase + (smPack & 0xFFFFu);
    const half* s0 = rLive ? kvPtr : qkvg;
    cp16u(d0, s0, rLive);
    cp16u(d0 + (uint32_t)KV_BYTES, rLive ? (s0 + Wd) : qkvg, rLive);
    const half* s1 = rLive ? (kvPtr + (size_t)16 * posStride) : qkvg;
    cp16u(d0 + 2048u, s1, rLive);
    cp16u(d0 + 2048u + (uint32_t)KV_BYTES, rLive ? (s1 + Wd) : qkvg, rLive);
    kvPtr += (size_t)BK * posStride;

    const uint32_t bd0 = stBase + (smPack >> 16);
    const bool ok0 = (flags & 2u) != 0u;
    cp16u(bd0, ok0 ? bPtr : bias, ok0);
    if (tid < 128) {
      const bool ok1 = (flags & 4u) != 0u;
      cp16u(bd0 + 6144u, ok1 ? (bPtr + (size_t)96 * biasStride) : bias, ok1);
    }
    bPtr += BK;
    cpCommit();
  };
  auto issueLast = [&](int j0, int st) {
    const uint32_t stBase = sb + (uint32_t)((size_t)st * STAGE);
    const bool rLive = (flags & 1u) != 0u;
    const int jj0 = rtid >> 3;
    const uint32_t d0 = stBase + (smPack & 0xFFFFu);
    const bool kOk0 = rLive && (j0 + jj0 < n);
    const half* s0 = kOk0 ? kvPtr : qkvg;
    cp16u(d0, s0, kOk0);
    cp16u(d0 + (uint32_t)KV_BYTES, kOk0 ? (s0 + Wd) : qkvg, kOk0);
    const bool kOk1 = rLive && (j0 + jj0 + 16 < n);
    const half* s1 = kOk1 ? (kvPtr + (size_t)16 * posStride) : qkvg;
    cp16u(d0 + 2048u, s1, kOk1);
    cp16u(d0 + 2048u + (uint32_t)KV_BYTES, kOk1 ? (s1 + Wd) : qkvg, kOk1);

    const uint32_t bd0 = stBase + (smPack >> 16);
    const int bc = (tid & 3) * 8;
    const bool ok0 = ((flags & 2u) != 0u) && (j0 + bc < n);
    cp16u(bd0, ok0 ? bPtr : bias, ok0);
    if (tid < 128) {
      const bool ok1 = ((flags & 4u) != 0u) && (j0 + bc < n);
      cp16u(bd0 + 6144u, ok1 ? (bPtr + (size_t)96 * biasStride) : bias, ok1);
    }
    cpCommit();
  };

  const int tiles = (n + BK - 1) / BK;
  if (n >= BK) { issueFast(0); }
  else { issueLast(0, 0); }

  uint32_t qa[MT][4][4];
  if constexpr (!HAS_QBIAS) {
    uint8_t* Qs = smem + STAGE + (size_t)rg * 16384u;
    const uint32_t qsBase = sb + (uint32_t)(STAGE + (size_t)rg * 16384u);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int u = k * 128 + rtid, qr = u >> 3, c8 = u & 7, i = q0 + qr;
      *reinterpret_cast<uint4*>(Qs + kv64Off(qr, c8)) =
          (rowLive && i < n) ? *reinterpret_cast<const uint4*>(base + (size_t)i * posStride + c8 * 8)
                             : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();
    auto scaleQ2 = [&](uint32_t u, bool ok) -> uint32_t {
      if (!ok) return 0u;
      const float2 f = __half22float2(asH2(u));
      return pack2(f.x * scale * LOG2E, f.y * scale * LOG2E);
    };
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int i0 = q0 + rw * 32 + mt * 16 + g;
      const bool r0Ok = rowLive && (i0 < n), r1Ok = rowLive && (i0 + 8 < n);
      const int qr = rw * 32 + mt * 16 + (lane & 15);
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        uint32_t raw[4];
        ldsm4u(raw, qsBase + kv64Off(qr, ks * 2 + (lane >> 4)));
        qa[mt][ks][0] = scaleQ2(raw[0], r0Ok);
        qa[mt][ks][1] = scaleQ2(raw[1], r1Ok);
        qa[mt][ks][2] = scaleQ2(raw[2], r0Ok);
        qa[mt][ks][3] = scaleQ2(raw[3], r1Ok);
      }
    }
  } else {
    auto q2 = [&](int i, int e) -> uint32_t {
      if (!rowLive || i >= n) return 0u;
      float2 f = __half22float2(*reinterpret_cast<const half2*>(base + (size_t)i * posStride + e));
      f.x += qBias[h * D + e];
      f.y += qBias[h * D + e + 1];
      return pack2(f.x * scale * LOG2E, f.y * scale * LOG2E);
    };
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int i0 = q0 + rw * 32 + mt * 16 + g;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int e = ks * 16 + tig * 2;
        qa[mt][ks][0] = q2(i0, e);     qa[mt][ks][1] = q2(i0 + 8, e);
        qa[mt][ks][2] = q2(i0, e + 8); qa[mt][ks][3] = q2(i0 + 8, e + 8);
      }
    }
  }
  if (tiles > 1) {
    if constexpr (!HAS_QBIAS) { __syncthreads(); }
    if (2 < tiles || tiles * BK == n) { issueFast(1); }
    else { issueLast(BK, 1); }
  }

  float o[MT][8][4] = {};
  __half2 mxh[MT];
  float lsum0[MT] = {}, lsum2[MT] = {};
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) { mxh[mt] = asH2(0xFC00FC00u); }
  const uint32_t bOff0 = b32Off(rw * 32 + ((lane >> 3) & 1) * 8 + (lane & 7), lane >> 4);
  const uint32_t kvOffPack = kv64Off(lane & 7, lane >> 3) |
                             (kv64Off(((lane >> 3) & 1) * 8 + (lane & 7), lane >> 4) << 16);

  auto computeTile = [&](int st, bool isFirst, bool isLast, int j0) {
    const uint32_t stBase = sb + (uint32_t)((size_t)st * STAGE);
    const uint32_t K = stBase + (uint32_t)(rg * 8192), V = K + (uint32_t)KV_BYTES, B = stBase + B_OFF;
    const uint32_t kOff0 = kvOffPack & 0xFFFFu, vOff0 = kvOffPack >> 16;
    uint32_t sh[MT][4][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
      for (int nt = 0; nt < 4; nt += 2) {
        uint32_t r4[4];
        ldsm4u(r4, B + ((bOff0 ^ (uint32_t)(nt << 4)) + (uint32_t)(mt * 1024)));
        sh[mt][nt][0] = r4[0];     sh[mt][nt][1] = r4[1];
        sh[mt][nt + 1][0] = r4[2]; sh[mt][nt + 1][1] = r4[3];
      }
    }
    if (isLast) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int jg = j0 + nt * 8 + tig * 2;
          if (jg >= n) {
            sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFF0000u) | 0xFC00u;
            sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFF0000u) | 0xFC00u;
          }
          if (jg + 1 >= n) {
            sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u;
            sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u;
          }
        }
      }
    }
    uint32_t kb[2][4];
    ldsm4u(kb[0], K + kOff0);
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int cur = s & 1, nt = s >> 1, k2 = s & 1;
      if (s + 1 < 8) {
        ldsm4u(kb[cur ^ 1], K + ((kOff0 ^ (uint32_t)(((s + 1) & 1) << 6)) + (uint32_t)(((s + 1) >> 1) * 1024)));
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        mma16816h(sh[mt][nt], qa[mt][2 * k2],     kb[cur][0], kb[cur][1]);
        mma16816h(sh[mt][nt], qa[mt][2 * k2 + 1], kb[cur][2], kb[cur][3]);
      }
    }

    __half2 tmH[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      __half2 x0 = asH2(sh[mt][0][0]), x1 = asH2(sh[mt][0][1]);
#pragma unroll
      for (int nt = 1; nt < 4; ++nt) {
        x0 = __hmax2(x0, asH2(sh[mt][nt][0]));
        x1 = __hmax2(x1, asH2(sh[mt][nt][1]));
      }
      tmH[mt] = __floats2half2_rn(fmaxf(__low2float(x0), __high2float(x0)),
                                  fmaxf(__low2float(x1), __high2float(x1)));
    }
    bool full = true;
    if (!isFirst) {
      bool over = false;
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        over |= (__low2float(tmH[mt]) > __low2float(mxh[mt]) + SPEC_RISE) ||
                (__high2float(tmH[mt]) > __high2float(mxh[mt]) + SPEC_RISE);
      }
      full = __any_sync(~0u, over);
    }
    if (full) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        float t0 = __low2float(tmH[mt]), t1 = __high2float(tmH[mt]);
        t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 1));
        t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 2));
        t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 1));
        t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 2));
        if (isFirst) {
          mxh[mt] = __floats2half2_rn(t0, t1);
        } else {
          const float m0 = __low2float(mxh[mt]), m1 = __high2float(mxh[mt]);
          const __half2 nm = __floats2half2_rn(fmaxf(m0, t0), fmaxf(m1, t1));
          const float c0 = exp2f(m0 - __low2float(nm)), c1 = exp2f(m1 - __high2float(nm));
          mxh[mt] = nm;
#pragma unroll
          for (int et = 0; et < 8; ++et) {
            o[mt][et][0] *= c0; o[mt][et][1] *= c0;
            o[mt][et][2] *= c1; o[mt][et][3] *= c1;
          }
          lsum0[mt] *= c0; lsum2[mt] *= c1;
        }
      }
    }
    uint32_t vb[2][4];
    ldsm4tu(vb[0], V + vOff0);
#pragma unroll
    for (int t = 0; t < 2; ++t) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const uint32_t mxu = asU32(mxh[mt]);
        const __half2 hn0 = asH2(__byte_perm(mxu, mxu, 0x1010u));
        const __half2 hn1 = asH2(__byte_perm(mxu, mxu, 0x3232u));
        sh[mt][2 * t][0]     = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t][0]),     hn0)));
        sh[mt][2 * t][1]     = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t][1]),     hn1)));
        sh[mt][2 * t + 1][0] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t + 1][0]), hn0)));
        sh[mt][2 * t + 1][1] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t + 1][1]), hn1)));
        const uint32_t pa4[4] = { sh[mt][2 * t][0], sh[mt][2 * t][1], sh[mt][2 * t + 1][0], sh[mt][2 * t + 1][1] };
        mma16816_lsum(lsum0[mt], lsum2[mt], pa4, ONES_H2, ONES_H2);
      }
#pragma unroll
      for (int et = 0; et < 8; et += 2) {
        const int cur = (et >> 1) & 1;
        if (et + 2 < 8) {
          ldsm4tu(vb[cur ^ 1], V + ((vOff0 ^ (uint32_t)((et + 2) << 4)) + (uint32_t)(t * 2048)));
        } else if (t + 1 < 2) {
          ldsm4tu(vb[cur ^ 1], V + (vOff0 + 2048u));
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const uint32_t pa4[4] = { sh[mt][2 * t][0], sh[mt][2 * t][1], sh[mt][2 * t + 1][0], sh[mt][2 * t + 1][1] };
          mma16816f(o[mt][et],     pa4, vb[cur][0], vb[cur][1]);
          mma16816f(o[mt][et + 1], pa4, vb[cur][2], vb[cur][3]);
        }
      }
    }
  };

  int st = 0;
  for (int tile = 0; tile < tiles - 1; ++tile) {
    cpWait<1>();
    __syncthreads();
    if (tile + 2 < tiles) {
      const int nxt = (st == 0) ? 2 : (st == 1 ? 0 : 1);
      if (tile + 3 < tiles || (tiles * BK == n)) { issueFast(nxt); }
      else { issueLast((tile + 2) * BK, nxt); }
    }
    if (flags & 8u) { computeTile(st, tile == 0, false, 0); }
    st = (st == 2) ? 0 : (st + 1);
  }
  int hE; size_t rl0E; int q0E;
  decodeCtaRr<BK32_RR3>(rowsTotal, heads, sw, hE, rl0E, q0E);
  const size_t rlE = rl0E + (size_t)rg;
  const bool rowLiveE = rlE < rowsTotal;
  const half* baseE = qkvg + (rowLiveE ? rlE : 0) * rowStride + hE * D;
  {
    const int last = tiles - 1;
    cpWait<0>();
    __syncthreads();
    const int stA = (st + 1 == 3) ? 0 : (st + 1);
    const int stB = (stA + 1 == 3) ? 0 : (stA + 1);
    const uint32_t gBase = sb + (rg < 2 ? (uint32_t)((size_t)stA * STAGE + (size_t)rg * 16384u)
                                        : (uint32_t)((size_t)stB * STAGE));
    int rtidG = rtid;
    asm("" : "+r"(rtidG));
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int u = k * 128 + rtidG, qr = u >> 3, c8 = u & 7, i = q0E + qr;
      const bool ok = rowLiveE && (i < n);
      cp16u(gBase + (uint32_t)((qr * D + c8 * 8) * 2),
            ok ? (baseE + (size_t)i * posStride + 3 * Wd + c8 * 8) : qkvg, ok);
    }
    cpCommit();
    if (flags & 8u) { computeTile(st, last == 0, (tiles * BK > n), last * BK); }
  }

  cpWait<0>();
  __syncthreads();
  if (!(flags & 8u)) return;
  const int stA = (st + 1 == 3) ? 0 : (st + 1);
  const int stB = (stA + 1 == 3) ? 0 : (stA + 1);
  const half* G = reinterpret_cast<const half*>(
      smem + (rg < 2 ? ((size_t)stA * STAGE + (size_t)rg * 16384u) : ((size_t)stB * STAGE)));
  uint8_t* Os = smem + (size_t)st * STAGE + (size_t)warp * (16 * 128);
  auto cv = [](float x, float y) {
    if constexpr (std::is_same_v<OT, half>) { return __floats2half2_rn(x, y); }
    else { return __floats2bfloat162_rn(x, y); }
  };
  using OT2 = decltype(cv(0.f, 0.f));
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const float inv0 = 1.f / lsum0[mt], inv1 = 1.f / lsum2[mt];
    const int r0 = rw * 32 + mt * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int et = 0; et < 8; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 a = __half22float2(*reinterpret_cast<const half2*>(G + r0 * D + e));
      const float2 b2 = __half22float2(*reinterpret_cast<const half2*>(G + r1 * D + e));
      *reinterpret_cast<OT2*>(Os + g * 128 + ((et ^ g) << 4) + tig * 4) =
          cv(o[mt][et][0] * inv0 * sigmExact(a.x), o[mt][et][1] * inv0 * sigmExact(a.y));
      *reinterpret_cast<OT2*>(Os + (g + 8) * 128 + ((et ^ g) << 4) + tig * 4) =
          cv(o[mt][et][2] * inv1 * sigmExact(b2.x), o[mt][et][3] * inv1 * sigmExact(b2.y));
    }
    __syncwarp();
#pragma unroll
    for (int u = lane; u < 128; u += 32) {
      const int r = u >> 3, c8 = u & 7, i = q0E + rw * 32 + mt * 16 + r;
      if (i < n) {
        *reinterpret_cast<uint4*>(out + rlE * outRowStride + (size_t)i * outPosStride + hE * D + c8 * 8) =
            *reinterpret_cast<const uint4*>(Os + r * 128 + ((c8 ^ (r & 7)) << 4));
      }
    }
    __syncwarp();
  }
#else
  (void)qkvg; (void)bias; (void)biasStride; (void)out; (void)n; (void)heads; (void)scale; (void)qBias;
  (void)rowsTotal; (void)rowStride; (void)posStride; (void)outRowStride; (void)outPosStride; (void)sw;
#endif
}

// =========================================================================
// 4) Opt-in BK=48 RR=2 MT=2 0-ULP Exact Kernel (512 <= n < 768: WARPS=8, MT=2, RR=2, BQ=128, ST=2)
//    72 KB SMEM -> 1 CTA/SM (8 warps/SM), <= 255 regs (~231 regs -> 0 B spills with 24-reg margin),
//    2x less Bias traffic + 2x K/V ldmatrix reuse over stock MT=1, overlapped Gate prefetch, 100% 0-ULP bit-exact.
// =========================================================================
template <class OT, bool HAS_QBIAS, bool SPEC>
__global__ void __launch_bounds__(BK48_RR2_WARPS * 32, 1)
fg2r64Sm12Bk48Rr2K(const half* __restrict__ qkvg, const half* __restrict__ bias, int biasStride,
                   OT* __restrict__ out, int n, int heads, float scale, const float* __restrict__ qBias,
                   size_t rowsTotal, size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                   int sw) {
#if FG2R64_SM12_DEV
  constexpr int MT = BK48_RR2_MT, BK = BK48;
  constexpr size_t KV_BYTES = BK48_KV_BYTES;
  constexpr size_t STAGE = BK48_RR2_STAGE;
  constexpr uint32_t B_OFF = (uint32_t)(BK48_RR2 * 2 * KV_BYTES);  // 24,576 B

  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t sb = su(smem);
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int rg = warp >> 2, rw = warp & 3, rtid = tid & 127;

  int h; size_t rl0; int q0;
  decodeCtaRr<BK48_RR2>(rowsTotal, heads, sw, h, rl0, q0);
  const size_t rl = rl0 + (size_t)rg;
  const bool rowLive = rl < rowsTotal;
  const int Wd = heads * D;
  const half* base = qkvg + (rowLive ? rl : 0) * rowStride + h * D;
  const half* biasHead = bias + (size_t)h * n * biasStride;

  const half* kvPtr = base + (size_t)(rtid >> 3) * posStride + Wd + (rtid & 7) * 8;
  const uint32_t kvSm0 = (uint32_t)(rg * 12288) + kv64Off(rtid >> 3, rtid & 7);
  const size_t kv16 = (size_t)16 * posStride;

  const half* bPtr[3];
  uint32_t bSm[3];
  int bC[3];
  bool bOk[3];
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    const int u = k * 256 + tid, qi = u / 6, c8 = u - qi * 6, i = q0 + qi;
    bOk[k] = (i < n);
    bC[k] = c8 * 8;
    bSm[k] = B_OFF + b48Off(qi, c8);
    bPtr[k] = biasHead + (size_t)(bOk[k] ? i : 0) * biasStride + c8 * 8;
  }

  auto issueFast = [&](int st) {
    const uint32_t stBase = sb + (st ? (uint32_t)STAGE : 0u);
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const half* s = rowLive ? (kvPtr + (size_t)k * kv16) : qkvg;
      const uint32_t d = stBase + kvSm0 + (uint32_t)(k * 2048);
      cp16u(d, s, rowLive);
      cp16u(d + (uint32_t)KV_BYTES, rowLive ? (s + Wd) : qkvg, rowLive);
    }
    kvPtr += (size_t)BK * posStride;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      cp16u(stBase + bSm[k], bOk[k] ? bPtr[k] : bias, bOk[k]);
      bPtr[k] += BK;
    }
    cpCommit();
  };
  auto issueLast = [&](int j0, int st) {
    const uint32_t stBase = sb + (st ? (uint32_t)STAGE : 0u);
    const int jj0 = rtid >> 3;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const bool ok = rowLive && (j0 + jj0 + k * 16 < n);
      const half* s = ok ? (kvPtr + (size_t)k * kv16) : qkvg;
      const uint32_t d = stBase + kvSm0 + (uint32_t)(k * 2048);
      cp16u(d, s, ok);
      cp16u(d + (uint32_t)KV_BYTES, ok ? (s + Wd) : qkvg, ok);
    }
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const bool ok = bOk[k] && (j0 + bC[k] < n);
      cp16u(stBase + bSm[k], ok ? bPtr[k] : bias, ok);
    }
    cpCommit();
  };

  const int tiles = (n + BK - 1) / BK;
  if (n >= BK) { issueFast(0); }
  else { issueLast(0, 0); }

  uint32_t qa[MT][4][4];
  if constexpr (!HAS_QBIAS) {
    uint8_t* Qs = smem + STAGE + (size_t)rg * 16384u;
    const uint32_t qsBase = sb + (uint32_t)(STAGE + (size_t)rg * 16384u);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int u = k * 128 + rtid, qr = u >> 3, c8 = u & 7, i = q0 + qr;
      *reinterpret_cast<uint4*>(Qs + kv64Off(qr, c8)) =
          (rowLive && i < n) ? *reinterpret_cast<const uint4*>(base + (size_t)i * posStride + c8 * 8)
                             : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();
    auto scaleQ2 = [&](uint32_t u, bool ok) -> uint32_t {
      if (!ok) return 0u;
      const float2 f = __half22float2(asH2(u));
      return pack2(f.x * scale * LOG2E, f.y * scale * LOG2E);
    };
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int i0 = q0 + rw * 32 + mt * 16 + g;
      const bool r0Ok = rowLive && (i0 < n), r1Ok = rowLive && (i0 + 8 < n);
      const int qr = rw * 32 + mt * 16 + (lane & 15);
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        uint32_t raw[4];
        ldsm4u(raw, qsBase + kv64Off(qr, ks * 2 + (lane >> 4)));
        qa[mt][ks][0] = scaleQ2(raw[0], r0Ok);
        qa[mt][ks][1] = scaleQ2(raw[1], r1Ok);
        qa[mt][ks][2] = scaleQ2(raw[2], r0Ok);
        qa[mt][ks][3] = scaleQ2(raw[3], r1Ok);
      }
    }
  } else {
    auto q2 = [&](int i, int e) -> uint32_t {
      if (!rowLive || i >= n) return 0u;
      float2 f = __half22float2(*reinterpret_cast<const half2*>(base + (size_t)i * posStride + e));
      f.x += qBias[h * D + e];
      f.y += qBias[h * D + e + 1];
      return pack2(f.x * scale * LOG2E, f.y * scale * LOG2E);
    };
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int i0 = q0 + rw * 32 + mt * 16 + g;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int e = ks * 16 + tig * 2;
        qa[mt][ks][0] = q2(i0, e);     qa[mt][ks][1] = q2(i0 + 8, e);
        qa[mt][ks][2] = q2(i0, e + 8); qa[mt][ks][3] = q2(i0 + 8, e + 8);
      }
    }
  }

  const bool warpLive = rowLive && (q0 + rw * 32 < n);
  float o[MT][8][4] = {};
  __half2 mxh[MT];
  float lsum0[MT] = {}, lsum2[MT] = {};
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) { mxh[mt] = asH2(0xFC00FC00u); }
  const uint32_t bOff0 = b48Off(rw * 32 + ((lane >> 3) & 1) * 8 + (lane & 7), lane >> 4);
  const uint32_t kOff0 = kv64Off(lane & 7, lane >> 3);
  const uint32_t vOff0 = kv64Off(((lane >> 3) & 1) * 8 + (lane & 7), lane >> 4);

  auto computeTile = [&](int st, bool isFirst, bool isLast, int j0) {
    const uint32_t stBase = sb + (st ? (uint32_t)STAGE : 0u);
    const uint32_t K = stBase + (uint32_t)(rg * 12288), V = K + (uint32_t)KV_BYTES, B = stBase + B_OFF;
    uint32_t sh[MT][6][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
      for (int nt = 0; nt < 6; nt += 2) {
        uint32_t r4[4];
        ldsm4u(r4, B + (bOff0 + (uint32_t)(mt * 1536 + nt * 16)));
        sh[mt][nt][0] = r4[0];     sh[mt][nt][1] = r4[1];
        sh[mt][nt + 1][0] = r4[2]; sh[mt][nt + 1][1] = r4[3];
      }
    }
    if (isLast) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 6; ++nt) {
          const int jg = j0 + nt * 8 + tig * 2;
          if (jg >= n) {
            sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFF0000u) | 0xFC00u;
            sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFF0000u) | 0xFC00u;
          }
          if (jg + 1 >= n) {
            sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u;
            sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u;
          }
        }
      }
    }
    uint32_t kb[2][4];
    ldsm4u(kb[0], K + kOff0);
#pragma unroll
    for (int s = 0; s < 12; ++s) {
      const int cur = s & 1, nt = s >> 1, k2 = s & 1;
      if (s + 1 < 12) {
        ldsm4u(kb[cur ^ 1], K + ((kOff0 ^ (uint32_t)(((s + 1) & 1) << 6)) + (uint32_t)(((s + 1) >> 1) * 1024)));
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        mma16816h(sh[mt][nt], qa[mt][2 * k2],     kb[cur][0], kb[cur][1]);
        mma16816h(sh[mt][nt], qa[mt][2 * k2 + 1], kb[cur][2], kb[cur][3]);
      }
    }

    float t0_[MT], t1_[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      __half2 x0 = asH2(sh[mt][0][0]), x1 = asH2(sh[mt][0][1]);
#pragma unroll
      for (int nt = 1; nt < 6; ++nt) {
        x0 = __hmax2(x0, asH2(sh[mt][nt][0]));
        x1 = __hmax2(x1, asH2(sh[mt][nt][1]));
      }
      t0_[mt] = fmaxf(__low2float(x0), __high2float(x0));
      t1_[mt] = fmaxf(__low2float(x1), __high2float(x1));
    }
    bool full = true;
    if constexpr (SPEC) {
      if (!isFirst) {
        bool over = false;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          over |= (t0_[mt] > __low2float(mxh[mt]) + SPEC_RISE) || (t1_[mt] > __high2float(mxh[mt]) + SPEC_RISE);
        }
        full = __any_sync(~0u, over);
      }
    }
    uint32_t vb[2][4];
    ldsm4tu(vb[0], V + vOff0);
    if (full) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        float t0 = t0_[mt], t1 = t1_[mt];
        t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 1));
        t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 2));
        t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 1));
        t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 2));
        if (isFirst) {
          mxh[mt] = __floats2half2_rn(t0, t1);
        } else {
          const float m0 = __low2float(mxh[mt]), m1 = __high2float(mxh[mt]);
          const __half2 nm = __floats2half2_rn(fmaxf(m0, t0), fmaxf(m1, t1));
          const float c0 = exp2f(m0 - __low2float(nm)), c1 = exp2f(m1 - __high2float(nm));
          mxh[mt] = nm;
#pragma unroll
          for (int et = 0; et < 8; ++et) {
            o[mt][et][0] *= c0; o[mt][et][1] *= c0;
            o[mt][et][2] *= c1; o[mt][et][3] *= c1;
          }
          lsum0[mt] *= c0; lsum2[mt] *= c1;
        }
      }
    }
#pragma unroll
    for (int t = 0; t < 3; ++t) {
      uint32_t pa[MT][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const uint32_t mxu = asU32(mxh[mt]);
        const __half2 hn0 = asH2(__byte_perm(mxu, mxu, 0x1010u));
        const __half2 hn1 = asH2(__byte_perm(mxu, mxu, 0x3232u));
        pa[mt][0] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t][0]),     hn0)));
        pa[mt][1] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t][1]),     hn1)));
        pa[mt][2] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t + 1][0]), hn0)));
        pa[mt][3] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t + 1][1]), hn1)));
        mma16816_lsum(lsum0[mt], lsum2[mt], pa[mt], ONES_H2, ONES_H2);
      }
#pragma unroll
      for (int et = 0; et < 8; et += 2) {
        const int cur = (et >> 1) & 1;
        if (et + 2 < 8) {
          ldsm4tu(vb[cur ^ 1], V + ((vOff0 ^ (uint32_t)((et + 2) << 4)) + (uint32_t)(t * 2048)));
        } else if (t + 1 < 3) {
          ldsm4tu(vb[cur ^ 1], V + (vOff0 + (uint32_t)((t + 1) * 2048)));
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          mma16816f(o[mt][et],     pa[mt], vb[cur][0], vb[cur][1]);
          mma16816f(o[mt][et + 1], pa[mt], vb[cur][2], vb[cur][3]);
        }
      }
    }
  };

  for (int tile = 0; tile < tiles - 1; ++tile) {
    const int st = tile & 1;
    cpWait<0>();
    __syncthreads();
    if (tile + 2 < tiles || (tiles * BK == n)) { issueFast(st ^ 1); }
    else { issueLast((tile + 1) * BK, st ^ 1); }
    if (warpLive) { computeTile(st, tile == 0, false, 0); }
  }
  {
    const int last = tiles - 1, st = last & 1;
    cpWait<0>();
    __syncthreads();
    int rtidG = rtid;
    asm("" : "+r"(rtidG));
    const uint32_t gBase = sb + (uint32_t)((st ^ 1) ? STAGE : 0u) + (uint32_t)(rg * 16384u);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int u = k * 128 + rtidG, qr = u >> 3, c8 = u & 7, i = q0 + qr;
      const bool ok = rowLive && (i < n);
      cp16u(gBase + (uint32_t)((qr * D + c8 * 8) * 2),
            ok ? (base + (size_t)i * posStride + 3 * Wd + c8 * 8) : qkvg, ok);
    }
    cpCommit();
    if (warpLive) { computeTile(st, last == 0, (tiles * BK > n), last * BK); }
  }

  cpWait<0>();
  __syncthreads();
  if (!warpLive) return;
  const half* G = reinterpret_cast<const half*>(smem + (size_t)(tiles & 1) * STAGE + (size_t)rg * 16384u);
  uint8_t* Os = smem + (size_t)((tiles - 1) & 1) * STAGE + (size_t)warp * (16 * 128);
  auto cv = [](float x, float y) {
    if constexpr (std::is_same_v<OT, half>) { return __floats2half2_rn(x, y); }
    else { return __floats2bfloat162_rn(x, y); }
  };
  using OT2 = decltype(cv(0.f, 0.f));
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const float inv0 = 1.f / lsum0[mt], inv1 = 1.f / lsum2[mt];
    const int r0 = rw * 32 + mt * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int et = 0; et < 8; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 a = __half22float2(*reinterpret_cast<const half2*>(G + r0 * D + e));
      const float2 b2 = __half22float2(*reinterpret_cast<const half2*>(G + r1 * D + e));
      *reinterpret_cast<OT2*>(Os + g * 128 + ((et ^ g) << 4) + tig * 4) =
          cv(o[mt][et][0] * inv0 * sigmExact(a.x), o[mt][et][1] * inv0 * sigmExact(a.y));
      *reinterpret_cast<OT2*>(Os + (g + 8) * 128 + ((et ^ g) << 4) + tig * 4) =
          cv(o[mt][et][2] * inv1 * sigmExact(b2.x), o[mt][et][3] * inv1 * sigmExact(b2.y));
    }
    __syncwarp();
#pragma unroll
    for (int u = lane; u < 128; u += 32) {
      const int r = u >> 3, c8 = u & 7, i = q0 + rw * 32 + mt * 16 + r;
      if (i < n) {
        *reinterpret_cast<uint4*>(out + rl * outRowStride + (size_t)i * outPosStride + h * D + c8 * 8) =
            *reinterpret_cast<const uint4*>(Os + r * 128 + ((c8 ^ (r & 7)) << 4));
      }
    }
    __syncwarp();
  }
#else
  (void)qkvg; (void)bias; (void)biasStride; (void)out; (void)n; (void)heads; (void)scale; (void)qBias;
  (void)rowsTotal; (void)rowStride; (void)posStride; (void)outRowStride; (void)outPosStride; (void)sw;
#endif
}
#endif

static constexpr int MAX_DEVS = 32;
static std::atomic<int> s_ready[MAX_DEVS] = {
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1
};
#if LF_CHAI_QK32_SM12
template <class OT, bool HAS_QBIAS>
__global__ void __launch_bounds__(BK32_WARPS * 32, FG2R64_SM12_MINB3)
fg2r64Sm12Bk32Qk32K(const half* __restrict__ qkvg, const half* __restrict__ bias, int biasStride,
                OT* __restrict__ out, int n, int heads, float scale, const float* __restrict__ qBias,
                size_t rowsTotal, size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                int sw) {
#if FG2R64_SM12_DEV
  constexpr int WARPS = BK32_WARPS, MT = BK32_MT, BK = BK32, BQ = BK32_BQ;
  constexpr int NT = WARPS * 32;            // 128
  constexpr size_t KV_BYTES = BK32_KV_BYTES; // 4,096 B
  constexpr size_t STAGE = BK32_STAGE;      // 16,384 B -> 2 stages = 32 KB (3 CTAs/SM = 12 warps/SM)
  constexpr int KV_PER = 256 / NT;          // 2
  constexpr int B_PER = (BQ * 4) / NT;      // 4
  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t sb = su(smem);
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;

  size_t b = blockIdx.y, qt = blockIdx.x;
  if (sw > 0) {
    const size_t nq = gridDim.x, L = (size_t)blockIdx.y * nq + blockIdx.x, phb = rowsTotal * nq;
    const size_t r = L % phb, group = r / ((size_t)sw * nq), within = r % ((size_t)sw * nq);
    const size_t left = rowsTotal - group * (size_t)sw, gsz = left < (size_t)sw ? left : (size_t)sw;
    b = (L / phb) * rowsTotal + group * (size_t)sw + within % gsz;
    qt = within / gsz;
  } else if (sw < 0) {
    b = ((size_t)blockIdx.y % (size_t)heads) * rowsTotal + (size_t)blockIdx.y / (size_t)heads;
    qt = blockIdx.x;
  }
  const int h = (int)(b / rowsTotal);
  const size_t rl = b % rowsTotal;
  const int Wd = heads * D;
  const half* base = qkvg + rl * rowStride + h * D;
  const int q0 = (int)qt * BQ;
  const half* biasHead = bias + (size_t)h * n * biasStride;

  const uint32_t bStOff = (uint32_t)(2 * KV_BYTES);
  const int kRow = tid >> 2, kVec = tid & 3;
  const uint32_t kSm0 = kv64Off(kRow, kVec);
  size_t kCur0 = (size_t)kRow * posStride + Wd + kVec * 8;
  const uint32_t kvSm0 = kv64Off(tid >> 3, tid & 7);
  size_t kvCur0 = (size_t)(tid >> 3) * posStride + 2 * Wd + (tid & 7) * 8;
  const size_t kvHalfStep = (size_t)16 * posStride;
  const uint32_t bSm0 = bStOff + b32Off(tid >> 2, tid & 3);
  size_t bCur0 = (size_t)(q0 + (tid >> 2)) * biasStride + (tid & 3) * 8;
  const size_t bSliceStep = (size_t)32 * biasStride;
  uint32_t bRowMask = 0u;
#pragma unroll
  for (int k = 0; k < B_PER; ++k) {
    if (q0 + (tid >> 2) + k * 32 < n) { bRowMask |= (1u << k); }
  }
  const size_t kvStep = (size_t)BK * posStride;

  auto issueFast = [&](int st) {
    const uint32_t stBase = sb + (st ? (uint32_t)STAGE : 0u);
    cp16u(stBase + kSm0, base + kCur0, true);
    kCur0 += kvStep;
#pragma unroll
    for (int k = 0; k < KV_PER; ++k) {
      const half* src = base + (kvCur0 + (size_t)k * kvHalfStep);
      const uint32_t dst = stBase + (uint32_t)KV_BYTES + kvSm0 + (uint32_t)(k * 2048);
      cp16u(dst, src, true);
    }
    kvCur0 += kvStep;
#pragma unroll
    for (int k = 0; k < B_PER; ++k) {
      const bool ok = ((bRowMask >> k) & 1u) != 0u;
      cp16u(stBase + bSm0 + (uint32_t)(k * 2048), biasHead + (ok ? bCur0 + (size_t)k * bSliceStep : 0), ok);
    }
    bCur0 += BK;
    cpCommit();
  };
  auto issueLast = [&](int j0, int st) {
    const uint32_t stBase = sb + (st ? (uint32_t)STAGE : 0u);
    const int jj0 = tid >> 3;
    {
      const bool okK = (j0 + kRow < n);
      cp16u(stBase + kSm0, base + (okK ? kCur0 : (size_t)Wd), okK);
    }
#pragma unroll
    for (int k = 0; k < KV_PER; ++k) {
      const bool ok = (j0 + jj0 + k * 16 < n);
      const half* src = base + (ok ? kvCur0 + (size_t)k * kvHalfStep : (size_t)(2 * Wd));
      const uint32_t dst = stBase + (uint32_t)KV_BYTES + kvSm0 + (uint32_t)(k * 2048);
      cp16u(dst, src, ok);
    }
    const int bc = (tid & 3) * 8;
#pragma unroll
    for (int k = 0; k < B_PER; ++k) {
      const bool ok = (((bRowMask >> k) & 1u) != 0u) && (j0 + bc < n);
      cp16u(stBase + bSm0 + (uint32_t)(k * 2048), biasHead + (ok ? bCur0 + (size_t)k * bSliceStep : 0), ok);
    }
    cpCommit();
  };
  auto issueGate = [&](int st) {
    int tidG = (int)threadIdx.x;
    asm("" : "+r"(tidG));
    const uint32_t gBase = sb + (st ? (uint32_t)STAGE : 0u);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int u = k * NT + tidG, qr = u >> 3, c8 = u & 7, i = q0 + qr;
      cp16u(gBase + (uint32_t)((qr * D + c8 * 8) * 2),
            (i < n) ? (base + (size_t)i * posStride + 3 * Wd + c8 * 8) : base, i < n);
    }
    cpCommit();
  };

  const int tiles = (n + BK - 1) / BK;
  if (n >= BK) { issueFast(0); }
  else { issueLast(0, 0); }

  const bool warpLive = q0 + warp * 16 * MT < n;
  uint32_t qa[MT][2][4];
  if constexpr (!HAS_QBIAS) {
    uint8_t* Qs = smem + STAGE;
    const uint32_t qsBase = sb + (uint32_t)STAGE;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int u = k * NT + tid, qr = u >> 2, c8 = u & 3, i = q0 + qr;
      *reinterpret_cast<uint4*>(Qs + kv64Off(qr, c8)) =
          (i < n) ? *reinterpret_cast<const uint4*>(base + (size_t)i * posStride + c8 * 8)
                  : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();
    auto scaleQ2 = [&](uint32_t u, bool ok) -> uint32_t {
      if (!ok) return 0u;
      const float2 f = __half22float2(asH2(u));
      return pack2(f.x * scale * LOG2E, f.y * scale * LOG2E);
    };
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int i0 = q0 + warp * 16 * MT + mt * 16 + g;
      const bool r0Ok = (i0 < n), r1Ok = (i0 + 8 < n);
      const int qr = warp * 16 * MT + mt * 16 + (lane & 15);
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t raw[4];
        ldsm4u(raw, qsBase + kv64Off(qr, ks * 2 + (lane >> 4)));
        qa[mt][ks][0] = scaleQ2(raw[0], r0Ok);
        qa[mt][ks][1] = scaleQ2(raw[1], r1Ok);
        qa[mt][ks][2] = scaleQ2(raw[2], r0Ok);
        qa[mt][ks][3] = scaleQ2(raw[3], r1Ok);
      }
    }
  } else {
    auto q2 = [&](int i, int e) -> uint32_t {
      if (i >= n) return 0u;
      float2 f = __half22float2(*reinterpret_cast<const half2*>(base + (size_t)i * posStride + e));
      f.x += qBias[h * D + e];
      f.y += qBias[h * D + e + 1];
      return pack2(f.x * scale * LOG2E, f.y * scale * LOG2E);
    };
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int i0 = q0 + warp * 16 * MT + mt * 16 + g;
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int e = ks * 16 + tig * 2;
        qa[mt][ks][0] = q2(i0, e);     qa[mt][ks][1] = q2(i0 + 8, e);
        qa[mt][ks][2] = q2(i0, e + 8); qa[mt][ks][3] = q2(i0 + 8, e + 8);
      }
    }
  }

  float o[MT][8][4] = {};
  __half2 mxh[MT];
  float lsum0[MT] = {}, lsum2[MT] = {};
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) { mxh[mt] = asH2(0xFC00FC00u); }
  const uint32_t bOff0 = b32Off(warp * 16 * MT + ((lane >> 3) & 1) * 8 + (lane & 7), lane >> 4);
  const uint32_t kOff0 = kv64Off(lane & 7, lane >> 3);
  const uint32_t vOff0 = kv64Off(((lane >> 3) & 1) * 8 + (lane & 7), lane >> 4);

  auto computeTile = [&](int st, bool isFirst, bool isLast, int j0) {
    const uint32_t stBase = sb + (st ? (uint32_t)STAGE : 0u);
    const uint32_t K = stBase, V = K + (uint32_t)KV_BYTES, B = stBase + bStOff;
    uint32_t sh[MT][4][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
      for (int nt = 0; nt < 4; nt += 2) {
        uint32_t r4[4];
        ldsm4u(r4, B + ((bOff0 ^ (uint32_t)(nt << 4)) + (uint32_t)(mt * 1024)));
        sh[mt][nt][0] = r4[0];     sh[mt][nt][1] = r4[1];
        sh[mt][nt + 1][0] = r4[2]; sh[mt][nt + 1][1] = r4[3];
      }
    }
    if (isLast) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int jg = j0 + nt * 8 + tig * 2;
          if (jg >= n) {
            sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFF0000u) | 0xFC00u;
            sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFF0000u) | 0xFC00u;
          }
          if (jg + 1 >= n) {
            sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u;
            sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u;
          }
        }
      }
    }
    uint32_t kb[2][4];
    ldsm4u(kb[0], K + kOff0);
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int cur = nt & 1;
      if (nt + 1 < 4) {
        ldsm4u(kb[cur ^ 1], K + (kOff0 + (uint32_t)((nt + 1) * 1024)));
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        mma16816h(sh[mt][nt], qa[mt][0], kb[cur][0], kb[cur][1]);
        mma16816h(sh[mt][nt], qa[mt][1], kb[cur][2], kb[cur][3]);
      }
    }

    float t0_[MT], t1_[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      __half2 x0 = asH2(sh[mt][0][0]), x1 = asH2(sh[mt][0][1]);
#pragma unroll
      for (int nt = 1; nt < 4; ++nt) {
        x0 = __hmax2(x0, asH2(sh[mt][nt][0]));
        x1 = __hmax2(x1, asH2(sh[mt][nt][1]));
      }
      t0_[mt] = fmaxf(__low2float(x0), __high2float(x0));
      t1_[mt] = fmaxf(__low2float(x1), __high2float(x1));
    }
    bool full = true;
    if (!isFirst) {
      bool over = false;
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        over |= (t0_[mt] > __low2float(mxh[mt]) + SPEC_RISE) || (t1_[mt] > __high2float(mxh[mt]) + SPEC_RISE);
      }
      full = __any_sync(~0u, over);
    }
    uint32_t vb[2][4];
    ldsm4tu(vb[0], V + vOff0);
    if (full) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        float t0 = t0_[mt], t1 = t1_[mt];
        t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 1));
        t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 2));
        t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 1));
        t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 2));
        if (isFirst) {
          mxh[mt] = __floats2half2_rn(t0, t1);
        } else {
          const float m0 = __low2float(mxh[mt]), m1 = __high2float(mxh[mt]);
          const __half2 nm = __floats2half2_rn(fmaxf(m0, t0), fmaxf(m1, t1));
          const float c0 = exp2f(m0 - __low2float(nm)), c1 = exp2f(m1 - __high2float(nm));
          mxh[mt] = nm;
#pragma unroll
          for (int et = 0; et < 8; ++et) {
            o[mt][et][0] *= c0; o[mt][et][1] *= c0;
            o[mt][et][2] *= c1; o[mt][et][3] *= c1;
          }
          lsum0[mt] *= c0; lsum2[mt] *= c1;
        }
      }
    }
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      uint32_t pa[MT][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const uint32_t mxu = asU32(mxh[mt]);
        const __half2 hn0 = asH2(__byte_perm(mxu, mxu, 0x1010u));
        const __half2 hn1 = asH2(__byte_perm(mxu, mxu, 0x3232u));
        pa[mt][0] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t][0]),     hn0)));
        pa[mt][1] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t][1]),     hn1)));
        pa[mt][2] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t + 1][0]), hn0)));
        pa[mt][3] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t + 1][1]), hn1)));
        mma16816_lsum(lsum0[mt], lsum2[mt], pa[mt], ONES_H2, ONES_H2);
      }
#pragma unroll
      for (int et = 0; et < 8; et += 2) {
        const int cur = (et >> 1) & 1;
        if (et + 2 < 8) {
          ldsm4tu(vb[cur ^ 1], V + ((vOff0 ^ (uint32_t)((et + 2) << 4)) + (uint32_t)(t * 2048)));
        } else if (t + 1 < 2) {
          ldsm4tu(vb[cur ^ 1], V + (vOff0 + 2048u));
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          mma16816f(o[mt][et],     pa[mt], vb[cur][0], vb[cur][1]);
          mma16816f(o[mt][et + 1], pa[mt], vb[cur][2], vb[cur][3]);
        }
      }
    }
  };

  for (int tile = 0; tile < tiles - 1; ++tile) {
    const int st = tile & 1;
    cpWait<0>();
    __syncthreads();
    if (tile + 2 < tiles || (tiles * BK == n)) { issueFast(st ^ 1); }
    else { issueLast((tile + 1) * BK, st ^ 1); }
    if (warpLive) { computeTile(st, tile == 0, false, 0); }
  }
  {
    const int last = tiles - 1, st = last & 1;
    cpWait<0>();
    __syncthreads();
    issueGate(st ^ 1);
    if (warpLive) { computeTile(st, last == 0, (tiles * BK > n), last * BK); }
  }

  cpWait<0>();
  __syncthreads();
  if (!warpLive) return;
  const half* G = reinterpret_cast<const half*>(smem + (size_t)(tiles & 1) * STAGE);
  uint8_t* Os = smem + (size_t)((tiles - 1) & 1) * STAGE + (size_t)warp * (16 * 128);
  auto cv = [](float x, float y) {
    if constexpr (std::is_same_v<OT, half>) { return __floats2half2_rn(x, y); }
    else { return __floats2bfloat162_rn(x, y); }
  };
  using OT2 = decltype(cv(0.f, 0.f));
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const float inv0 = 1.f / lsum0[mt], inv1 = 1.f / lsum2[mt];
    const int r0 = warp * 16 * MT + mt * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int et = 0; et < 8; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 a = __half22float2(*reinterpret_cast<const half2*>(G + r0 * D + e));
      const float2 b2 = __half22float2(*reinterpret_cast<const half2*>(G + r1 * D + e));
      *reinterpret_cast<OT2*>(Os + g * 128 + ((et ^ g) << 4) + tig * 4) =
          cv(o[mt][et][0] * inv0 * sigmExact(a.x), o[mt][et][1] * inv0 * sigmExact(a.y));
      *reinterpret_cast<OT2*>(Os + (g + 8) * 128 + ((et ^ g) << 4) + tig * 4) =
          cv(o[mt][et][2] * inv1 * sigmExact(b2.x), o[mt][et][3] * inv1 * sigmExact(b2.y));
    }
    __syncwarp();
#pragma unroll
    for (int u = lane; u < 128; u += 32) {
      const int r = u >> 3, c8 = u & 7, i = q0 + warp * 16 * MT + mt * 16 + r;
      if (i < n) {
        *reinterpret_cast<uint4*>(out + rl * outRowStride + (size_t)i * outPosStride + h * D + c8 * 8) =
            *reinterpret_cast<const uint4*>(Os + r * 128 + ((c8 ^ (r & 7)) << 4));
      }
    }
    __syncwarp();
  }
#else
  (void)qkvg; (void)bias; (void)biasStride; (void)out; (void)n; (void)heads; (void)scale; (void)qBias;
  (void)rowsTotal; (void)rowStride; (void)posStride; (void)outRowStride; (void)outPosStride; (void)sw;
#endif
}

template <class OT, bool HAS_QBIAS>
__global__ void __launch_bounds__(BK32_WARPS * 32, FG2R64_SM12_MINB3)
fg2r64Sm12Bk32Qk32CompactK(const half* __restrict__ qkvg, const half* __restrict__ bias, int biasStride,
                OT* __restrict__ out, int n, int heads, float scale, const float* __restrict__ qBias,
                size_t rowsTotal, size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                int sw) {
#if FG2R64_SM12_DEV
  constexpr int WARPS = BK32_WARPS, MT = BK32_MT, BK = BK32, BQ = BK32_BQ;
  constexpr int NT = WARPS * 32;            // 128
  constexpr size_t KV_BYTES = BK32_KV_BYTES; // 4,096 B
  constexpr size_t STAGE = BK32_STAGE;      // 16,384 B -> 2 stages = 32 KB (3 CTAs/SM = 12 warps/SM)
  constexpr int KV_PER = 256 / NT;          // 2
  constexpr int B_PER = (BQ * 4) / NT;      // 4
  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t sb = su(smem);
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;

  size_t b = blockIdx.y, qt = blockIdx.x;
  if (sw > 0) {
    const size_t nq = gridDim.x, L = (size_t)blockIdx.y * nq + blockIdx.x, phb = rowsTotal * nq;
    const size_t r = L % phb, group = r / ((size_t)sw * nq), within = r % ((size_t)sw * nq);
    const size_t left = rowsTotal - group * (size_t)sw, gsz = left < (size_t)sw ? left : (size_t)sw;
    b = (L / phb) * rowsTotal + group * (size_t)sw + within % gsz;
    qt = within / gsz;
  } else if (sw < 0) {
    b = ((size_t)blockIdx.y % (size_t)heads) * rowsTotal + (size_t)blockIdx.y / (size_t)heads;
    qt = blockIdx.x;
  }
  const int h = (int)(b / rowsTotal);
  const size_t rl = b % rowsTotal;
  const int Wd = heads * D;
  const half* base = qkvg + rl * rowStride + h * 32;
  const int q0 = (int)qt * BQ;
  const half* biasHead = bias + (size_t)h * n * biasStride;

  const uint32_t bStOff = (uint32_t)(2 * KV_BYTES);
  const int kRow = tid >> 2, kVec = tid & 3;
  const uint32_t kSm0 = kv64Off(kRow, kVec);
  size_t kCur0 = (size_t)kRow * posStride + 128 + kVec * 8;
  const uint32_t kvSm0 = kv64Off(tid >> 3, tid & 7);
  size_t kvCur0 = (size_t)(tid >> 3) * posStride + (256 + h * 32) + (tid & 7) * 8;
  const size_t kvHalfStep = (size_t)16 * posStride;
  const uint32_t bSm0 = bStOff + b32Off(tid >> 2, tid & 3);
  size_t bCur0 = (size_t)(q0 + (tid >> 2)) * biasStride + (tid & 3) * 8;
  const size_t bSliceStep = (size_t)32 * biasStride;
  uint32_t bRowMask = 0u;
#pragma unroll
  for (int k = 0; k < B_PER; ++k) {
    if (q0 + (tid >> 2) + k * 32 < n) { bRowMask |= (1u << k); }
  }
  const size_t kvStep = (size_t)BK * posStride;

  auto issueFast = [&](int st) {
    const uint32_t stBase = sb + (st ? (uint32_t)STAGE : 0u);
    cp16u(stBase + kSm0, base + kCur0, true);
    kCur0 += kvStep;
#pragma unroll
    for (int k = 0; k < KV_PER; ++k) {
      const half* src = base + (kvCur0 + (size_t)k * kvHalfStep);
      const uint32_t dst = stBase + (uint32_t)KV_BYTES + kvSm0 + (uint32_t)(k * 2048);
      cp16u(dst, src, true);
    }
    kvCur0 += kvStep;
#pragma unroll
    for (int k = 0; k < B_PER; ++k) {
      const bool ok = ((bRowMask >> k) & 1u) != 0u;
      cp16u(stBase + bSm0 + (uint32_t)(k * 2048), biasHead + (ok ? bCur0 + (size_t)k * bSliceStep : 0), ok);
    }
    bCur0 += BK;
    cpCommit();
  };
  auto issueLast = [&](int j0, int st) {
    const uint32_t stBase = sb + (st ? (uint32_t)STAGE : 0u);
    const int jj0 = tid >> 3;
    {
      const bool okK = (j0 + kRow < n);
      cp16u(stBase + kSm0, base + (okK ? kCur0 : (size_t)128), okK);
    }
#pragma unroll
    for (int k = 0; k < KV_PER; ++k) {
      const bool ok = (j0 + jj0 + k * 16 < n);
      const half* src = base + (ok ? kvCur0 + (size_t)k * kvHalfStep : (size_t)(256 + h * 32));
      const uint32_t dst = stBase + (uint32_t)KV_BYTES + kvSm0 + (uint32_t)(k * 2048);
      cp16u(dst, src, ok);
    }
    const int bc = (tid & 3) * 8;
#pragma unroll
    for (int k = 0; k < B_PER; ++k) {
      const bool ok = (((bRowMask >> k) & 1u) != 0u) && (j0 + bc < n);
      cp16u(stBase + bSm0 + (uint32_t)(k * 2048), biasHead + (ok ? bCur0 + (size_t)k * bSliceStep : 0), ok);
    }
    cpCommit();
  };
  auto issueGate = [&](int st) {
    int tidG = (int)threadIdx.x;
    asm("" : "+r"(tidG));
    const uint32_t gBase = sb + (st ? (uint32_t)STAGE : 0u);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int u = k * NT + tidG, qr = u >> 3, c8 = u & 7, i = q0 + qr;
      cp16u(gBase + (uint32_t)((qr * D + c8 * 8) * 2),
            (i < n) ? (base + (size_t)i * posStride + (512 + h * 32) + c8 * 8) : base, i < n);
    }
    cpCommit();
  };

  const int tiles = (n + BK - 1) / BK;
  if (n >= BK) { issueFast(0); }
  else { issueLast(0, 0); }

  const bool warpLive = q0 + warp * 16 * MT < n;
  uint32_t qa[MT][2][4];
  if constexpr (!HAS_QBIAS) {
    uint8_t* Qs = smem + STAGE;
    const uint32_t qsBase = sb + (uint32_t)STAGE;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int u = k * NT + tid, qr = u >> 2, c8 = u & 3, i = q0 + qr;
      *reinterpret_cast<uint4*>(Qs + kv64Off(qr, c8)) =
          (i < n) ? *reinterpret_cast<const uint4*>(base + (size_t)i * posStride + c8 * 8)
                  : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();
    auto scaleQ2 = [&](uint32_t u, bool ok) -> uint32_t {
      if (!ok) return 0u;
      const float2 f = __half22float2(asH2(u));
      return pack2(f.x * scale * LOG2E, f.y * scale * LOG2E);
    };
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int i0 = q0 + warp * 16 * MT + mt * 16 + g;
      const bool r0Ok = (i0 < n), r1Ok = (i0 + 8 < n);
      const int qr = warp * 16 * MT + mt * 16 + (lane & 15);
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t raw[4];
        ldsm4u(raw, qsBase + kv64Off(qr, ks * 2 + (lane >> 4)));
        qa[mt][ks][0] = scaleQ2(raw[0], r0Ok);
        qa[mt][ks][1] = scaleQ2(raw[1], r1Ok);
        qa[mt][ks][2] = scaleQ2(raw[2], r0Ok);
        qa[mt][ks][3] = scaleQ2(raw[3], r1Ok);
      }
    }
  } else {
    auto q2 = [&](int i, int e) -> uint32_t {
      if (i >= n) return 0u;
      float2 f = __half22float2(*reinterpret_cast<const half2*>(base + (size_t)i * posStride + e));
      f.x += qBias[h * D + e];
      f.y += qBias[h * D + e + 1];
      return pack2(f.x * scale * LOG2E, f.y * scale * LOG2E);
    };
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int i0 = q0 + warp * 16 * MT + mt * 16 + g;
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int e = ks * 16 + tig * 2;
        qa[mt][ks][0] = q2(i0, e);     qa[mt][ks][1] = q2(i0 + 8, e);
        qa[mt][ks][2] = q2(i0, e + 8); qa[mt][ks][3] = q2(i0 + 8, e + 8);
      }
    }
  }

  float o[MT][8][4] = {};
  __half2 mxh[MT];
  float lsum0[MT] = {}, lsum2[MT] = {};
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) { mxh[mt] = asH2(0xFC00FC00u); }
  const uint32_t bOff0 = b32Off(warp * 16 * MT + ((lane >> 3) & 1) * 8 + (lane & 7), lane >> 4);
  const uint32_t kOff0 = kv64Off(lane & 7, lane >> 3);
  const uint32_t vOff0 = kv64Off(((lane >> 3) & 1) * 8 + (lane & 7), lane >> 4);

  auto computeTile = [&](int st, bool isFirst, bool isLast, int j0) {
    const uint32_t stBase = sb + (st ? (uint32_t)STAGE : 0u);
    const uint32_t K = stBase, V = K + (uint32_t)KV_BYTES, B = stBase + bStOff;
    uint32_t sh[MT][4][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
      for (int nt = 0; nt < 4; nt += 2) {
        uint32_t r4[4];
        ldsm4u(r4, B + ((bOff0 ^ (uint32_t)(nt << 4)) + (uint32_t)(mt * 1024)));
        sh[mt][nt][0] = r4[0];     sh[mt][nt][1] = r4[1];
        sh[mt][nt + 1][0] = r4[2]; sh[mt][nt + 1][1] = r4[3];
      }
    }
    if (isLast) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int jg = j0 + nt * 8 + tig * 2;
          if (jg >= n) {
            sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFF0000u) | 0xFC00u;
            sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFF0000u) | 0xFC00u;
          }
          if (jg + 1 >= n) {
            sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u;
            sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u;
          }
        }
      }
    }
    uint32_t kb[2][4];
    ldsm4u(kb[0], K + kOff0);
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int cur = nt & 1;
      if (nt + 1 < 4) {
        ldsm4u(kb[cur ^ 1], K + (kOff0 + (uint32_t)((nt + 1) * 1024)));
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        mma16816h(sh[mt][nt], qa[mt][0], kb[cur][0], kb[cur][1]);
        mma16816h(sh[mt][nt], qa[mt][1], kb[cur][2], kb[cur][3]);
      }
    }

    float t0_[MT], t1_[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      __half2 x0 = asH2(sh[mt][0][0]), x1 = asH2(sh[mt][0][1]);
#pragma unroll
      for (int nt = 1; nt < 4; ++nt) {
        x0 = __hmax2(x0, asH2(sh[mt][nt][0]));
        x1 = __hmax2(x1, asH2(sh[mt][nt][1]));
      }
      t0_[mt] = fmaxf(__low2float(x0), __high2float(x0));
      t1_[mt] = fmaxf(__low2float(x1), __high2float(x1));
    }
    bool full = true;
    if (!isFirst) {
      bool over = false;
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        over |= (t0_[mt] > __low2float(mxh[mt]) + SPEC_RISE) || (t1_[mt] > __high2float(mxh[mt]) + SPEC_RISE);
      }
      full = __any_sync(~0u, over);
    }
    uint32_t vb[2][4];
    ldsm4tu(vb[0], V + vOff0);
    if (full) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        float t0 = t0_[mt], t1 = t1_[mt];
        t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 1));
        t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 2));
        t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 1));
        t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 2));
        if (isFirst) {
          mxh[mt] = __floats2half2_rn(t0, t1);
        } else {
          const float m0 = __low2float(mxh[mt]), m1 = __high2float(mxh[mt]);
          const __half2 nm = __floats2half2_rn(fmaxf(m0, t0), fmaxf(m1, t1));
          const float c0 = exp2f(m0 - __low2float(nm)), c1 = exp2f(m1 - __high2float(nm));
          mxh[mt] = nm;
#pragma unroll
          for (int et = 0; et < 8; ++et) {
            o[mt][et][0] *= c0; o[mt][et][1] *= c0;
            o[mt][et][2] *= c1; o[mt][et][3] *= c1;
          }
          lsum0[mt] *= c0; lsum2[mt] *= c1;
        }
      }
    }
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      uint32_t pa[MT][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const uint32_t mxu = asU32(mxh[mt]);
        const __half2 hn0 = asH2(__byte_perm(mxu, mxu, 0x1010u));
        const __half2 hn1 = asH2(__byte_perm(mxu, mxu, 0x3232u));
        pa[mt][0] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t][0]),     hn0)));
        pa[mt][1] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t][1]),     hn1)));
        pa[mt][2] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t + 1][0]), hn0)));
        pa[mt][3] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t + 1][1]), hn1)));
        mma16816_lsum(lsum0[mt], lsum2[mt], pa[mt], ONES_H2, ONES_H2);
      }
#pragma unroll
      for (int et = 0; et < 8; et += 2) {
        const int cur = (et >> 1) & 1;
        if (et + 2 < 8) {
          ldsm4tu(vb[cur ^ 1], V + ((vOff0 ^ (uint32_t)((et + 2) << 4)) + (uint32_t)(t * 2048)));
        } else if (t + 1 < 2) {
          ldsm4tu(vb[cur ^ 1], V + (vOff0 + 2048u));
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          mma16816f(o[mt][et],     pa[mt], vb[cur][0], vb[cur][1]);
          mma16816f(o[mt][et + 1], pa[mt], vb[cur][2], vb[cur][3]);
        }
      }
    }
  };

  for (int tile = 0; tile < tiles - 1; ++tile) {
    const int st = tile & 1;
    cpWait<0>();
    __syncthreads();
    if (tile + 2 < tiles || (tiles * BK == n)) { issueFast(st ^ 1); }
    else { issueLast((tile + 1) * BK, st ^ 1); }
    if (warpLive) { computeTile(st, tile == 0, false, 0); }
  }
  {
    const int last = tiles - 1, st = last & 1;
    cpWait<0>();
    __syncthreads();
    issueGate(st ^ 1);
    if (warpLive) { computeTile(st, last == 0, (tiles * BK > n), last * BK); }
  }

  cpWait<0>();
  __syncthreads();
  if (!warpLive) return;
  const half* G = reinterpret_cast<const half*>(smem + (size_t)(tiles & 1) * STAGE);
  uint8_t* Os = smem + (size_t)((tiles - 1) & 1) * STAGE + (size_t)warp * (16 * 128);
  auto cv = [](float x, float y) {
    if constexpr (std::is_same_v<OT, half>) { return __floats2half2_rn(x, y); }
    else { return __floats2bfloat162_rn(x, y); }
  };
  using OT2 = decltype(cv(0.f, 0.f));
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const float inv0 = 1.f / lsum0[mt], inv1 = 1.f / lsum2[mt];
    const int r0 = warp * 16 * MT + mt * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int et = 0; et < 8; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 a = __half22float2(*reinterpret_cast<const half2*>(G + r0 * D + e));
      const float2 b2 = __half22float2(*reinterpret_cast<const half2*>(G + r1 * D + e));
      *reinterpret_cast<OT2*>(Os + g * 128 + ((et ^ g) << 4) + tig * 4) =
          cv(o[mt][et][0] * inv0 * sigmExact(a.x), o[mt][et][1] * inv0 * sigmExact(a.y));
      *reinterpret_cast<OT2*>(Os + (g + 8) * 128 + ((et ^ g) << 4) + tig * 4) =
          cv(o[mt][et][2] * inv1 * sigmExact(b2.x), o[mt][et][3] * inv1 * sigmExact(b2.y));
    }
    __syncwarp();
#pragma unroll
    for (int u = lane; u < 128; u += 32) {
      const int r = u >> 3, c8 = u & 7, i = q0 + warp * 16 * MT + mt * 16 + r;
      if (i < n) {
        *reinterpret_cast<uint4*>(out + rl * outRowStride + (size_t)i * outPosStride + h * D + c8 * 8) =
            *reinterpret_cast<const uint4*>(Os + r * 128 + ((c8 ^ (r & 7)) << 4));
      }
    }
    __syncwarp();
  }
#else
  (void)qkvg; (void)bias; (void)biasStride; (void)out; (void)n; (void)heads; (void)scale; (void)qBias;
  (void)rowsTotal; (void)rowStride; (void)posStride; (void)outRowStride; (void)outPosStride; (void)sw;
#endif
}

#endif
#if LF_FG2R64_RR_SM12
static constexpr int READY_STOCK = 1;
static constexpr int READY_BK32_RR3 = 2;
static constexpr int READY_BK48_RR2 = 4;
static std::atomic<int> s_sms[MAX_DEVS] = {};
static std::mutex s_cfgMu;

template <class Fn>
static bool cfgKernelRr(Fn fn, size_t smem, int threads, int targetBin, int maxOpt) {
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, fn) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (a.binaryVersion != targetBin || a.ptxVersion < 120 || a.numRegs <= 4) {
    return false;
  }
  if (a.sharedSizeBytes + smem > (size_t)maxOpt) {
    return false;
  }
  {
    std::lock_guard<std::mutex> lk(s_cfgMu);
    if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
  }
  int active = 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, fn, threads, smem) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return active >= 1;
}
#endif

template <class Fn>
static bool cfgKernel(Fn fn, size_t smem) {
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, fn) != cudaSuccess || (a.ptxVersion != 120 && a.ptxVersion != 121)) {
    (void)cudaGetLastError();
    return false;
  }
  if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

static int probeAndConfigure(int dev) {
  int maj = 0, min = 0, perSm = 0, maxOpt = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      (maj * 10 + min != 120 && maj * 10 + min != 121) ||
      cudaDeviceGetAttribute(&perSm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&maxOpt, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return 0;
  }
  if ((size_t)perSm < (size_t)2 * (BK48_SMEM + 1024) || (size_t)maxOpt < BK48_SMEM ||
      (size_t)perSm < (size_t)3 * (BK32_SMEM + 1024)) {
    return 0;
  }
  const bool ok =
      cfgKernel(fg2r64Sm12Bk48K<half, false, true>,  BK48_SMEM) &&
      cfgKernel(fg2r64Sm12Bk48K<half, true,  true>,  BK48_SMEM) &&
      cfgKernel(fg2r64Sm12Bk48K<half, false, false>, BK48_SMEM) &&
      cfgKernel(fg2r64Sm12Bk48K<half, true,  false>, BK48_SMEM) &&
      cfgKernel(fg2r64Sm12Bk48K<__nv_bfloat16, false, true>, BK48_SMEM) &&
      cfgKernel(fg2r64Sm12Bk48K<__nv_bfloat16, true,  true>, BK48_SMEM) &&
      cfgKernel(fg2r64Sm12Bk32K<half, false>, BK32_SMEM) &&
      cfgKernel(fg2r64Sm12Bk32K<half, true>,  BK32_SMEM) &&
      cfgKernel(fg2r64Sm12Bk32K<__nv_bfloat16, false>, BK32_SMEM) &&
      cfgKernel(fg2r64Sm12Bk32K<__nv_bfloat16, true>,  BK32_SMEM)
#if LF_CHAI_QK32_SM12
      && cfgKernel(fg2r64Sm12Bk32Qk32K<__nv_bfloat16, false>, BK32_SMEM)
      && cfgKernel(fg2r64Sm12Bk32Qk32K<__nv_bfloat16, true>,  BK32_SMEM)
      && cfgKernel(fg2r64Sm12Bk32Qk32CompactK<__nv_bfloat16, false>, BK32_SMEM)
      && cfgKernel(fg2r64Sm12Bk32Qk32CompactK<__nv_bfloat16, true>,  BK32_SMEM)
#endif
      ;
  if (!ok) { return 0; }
  int mask = 1;
#if LF_FG2R64_RR_SM12
  mask = READY_STOCK;
  int sms = 0;
  if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return mask;
  }
  if (sms > 0) {
    s_sms[dev].store(sms, std::memory_order_release);
    const int targetBin = maj * 10 + min;
    if ((size_t)maxOpt >= BK32_RR3_SMEM &&
        cfgKernelRr(fg2r64Sm12Bk32Rr3K<half, false>, BK32_RR3_SMEM, BK32_RR3_WARPS * 32, targetBin, maxOpt) &&
        cfgKernelRr(fg2r64Sm12Bk32Rr3K<half, true>,  BK32_RR3_SMEM, BK32_RR3_WARPS * 32, targetBin, maxOpt) &&
        cfgKernelRr(fg2r64Sm12Bk32Rr3K<__nv_bfloat16, false>, BK32_RR3_SMEM, BK32_RR3_WARPS * 32, targetBin, maxOpt) &&
        cfgKernelRr(fg2r64Sm12Bk32Rr3K<__nv_bfloat16, true>,  BK32_RR3_SMEM, BK32_RR3_WARPS * 32, targetBin, maxOpt)) {
      mask |= READY_BK32_RR3;
    }
    if ((size_t)maxOpt >= BK48_RR2_SMEM &&
        cfgKernelRr(fg2r64Sm12Bk48Rr2K<half, false, true>,  BK48_RR2_SMEM, BK48_RR2_WARPS * 32, targetBin, maxOpt) &&
        cfgKernelRr(fg2r64Sm12Bk48Rr2K<half, true,  true>,  BK48_RR2_SMEM, BK48_RR2_WARPS * 32, targetBin, maxOpt) &&
        cfgKernelRr(fg2r64Sm12Bk48Rr2K<half, false, false>, BK48_RR2_SMEM, BK48_RR2_WARPS * 32, targetBin, maxOpt) &&
        cfgKernelRr(fg2r64Sm12Bk48Rr2K<half, true,  false>, BK48_RR2_SMEM, BK48_RR2_WARPS * 32, targetBin, maxOpt) &&
        cfgKernelRr(fg2r64Sm12Bk48Rr2K<__nv_bfloat16, false, true>, BK48_RR2_SMEM, BK48_RR2_WARPS * 32, targetBin, maxOpt) &&
        cfgKernelRr(fg2r64Sm12Bk48Rr2K<__nv_bfloat16, true,  true>, BK48_RR2_SMEM, BK48_RR2_WARPS * 32, targetBin, maxOpt)) {
      mask |= READY_BK48_RR2;
    }
  }
#endif
  return mask;
}

bool ready(bool capturing) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (dev < 0 || dev >= MAX_DEVS) { return false; }
  const int cur = s_ready[dev].load(std::memory_order_acquire);
  if (cur >= 0) { return (cur & 1) != 0; }
  if (capturing) { return false; }
  const int res = probeAndConfigure(dev);
  s_ready[dev].store(res, std::memory_order_release);
  return (res & 1) != 0;
}

void warm() { (void)ready(false); }

template <class OT, bool SPEC>
static void launchImpl(bool allowBk32,
                       const half* qkvg, const half* bias, int biasStride, OT* out,
                       int n, int heads, float scale, const float* qBias, size_t rows,
                       size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                       int sw, cudaStream_t stream) {
#if LF_FG2R64_RR_SM12
  int rrMask = 0, sms = 0;
  {
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess) {
      if (dev >= 0 && dev < MAX_DEVS) {
        const int rdy = s_ready[dev].load(std::memory_order_acquire);
        if (rdy > 0) {
          rrMask = rdy;
          sms = s_sms[dev].load(std::memory_order_acquire);
        }
      }
    } else {
      (void)cudaGetLastError();
    }
  }
#endif
  const size_t per = (size_t)(65535 / heads);
  for (size_t at = 0; at < rows; at += per) {
    const size_t r = std::min(per, rows - at);
    if constexpr (SPEC) {
      if (allowBk32 && n >= BK32_MIN_N) {
#if LF_FG2R64_RR_SM12
        const size_t qTiles = (size_t)((n + BK32_RR3_BQ - 1) / BK32_RR3_BQ);
        const size_t rowBlocks = (r + (size_t)(BK32_RR3 - 1)) / (size_t)BK32_RR3;
        if ((rrMask & READY_BK32_RR3) && sms > 0 && r >= 16 &&
            qTiles * rowBlocks * (size_t)heads >= (size_t)sms * 2u) {
          const dim3 grid((unsigned)qTiles, (unsigned)(rowBlocks * (size_t)heads));
          if (qBias) {
            fg2r64Sm12Bk32Rr3K<OT, true><<<grid, 32 * BK32_RR3_WARPS, BK32_RR3_SMEM, stream>>>(
                qkvg + at * rowStride, bias, biasStride, out + at * outRowStride, n, heads, scale, qBias, r,
                rowStride, posStride, outRowStride, outPosStride, sw);
          } else {
            fg2r64Sm12Bk32Rr3K<OT, false><<<grid, 32 * BK32_RR3_WARPS, BK32_RR3_SMEM, stream>>>(
                qkvg + at * rowStride, bias, biasStride, out + at * outRowStride, n, heads, scale, nullptr, r,
                rowStride, posStride, outRowStride, outPosStride, sw);
          }
          continue;
        }
#endif
        const dim3 grid((unsigned)((n + BK32_BQ - 1) / BK32_BQ), (unsigned)(r * heads));
        if (qBias) {
          fg2r64Sm12Bk32K<OT, true><<<grid, 32 * BK32_WARPS, BK32_SMEM, stream>>>(
              qkvg + at * rowStride, bias, biasStride, out + at * outRowStride, n, heads, scale, qBias, r,
              rowStride, posStride, outRowStride, outPosStride, sw);
        } else {
          fg2r64Sm12Bk32K<OT, false><<<grid, 32 * BK32_WARPS, BK32_SMEM, stream>>>(
              qkvg + at * rowStride, bias, biasStride, out + at * outRowStride, n, heads, scale, nullptr, r,
              rowStride, posStride, outRowStride, outPosStride, sw);
        }
        continue;
      }
    }
#if LF_FG2R64_RR_SM12
    {
      const size_t qTiles = (size_t)((n + BK48_RR2_BQ - 1) / BK48_RR2_BQ);
      const size_t rowBlocks = (r + (size_t)(BK48_RR2 - 1)) / (size_t)BK48_RR2;
      if ((rrMask & READY_BK48_RR2) && sms > 0 && n >= BK48_RR2_MIN_N && r >= 16 &&
          qTiles * rowBlocks * (size_t)heads >= (size_t)sms * 2u) {
        const dim3 grid((unsigned)qTiles, (unsigned)(rowBlocks * (size_t)heads));
        if (qBias) {
          fg2r64Sm12Bk48Rr2K<OT, true, SPEC><<<grid, 32 * BK48_RR2_WARPS, BK48_RR2_SMEM, stream>>>(
              qkvg + at * rowStride, bias, biasStride, out + at * outRowStride, n, heads, scale, qBias, r,
              rowStride, posStride, outRowStride, outPosStride, sw);
        } else {
          fg2r64Sm12Bk48Rr2K<OT, false, SPEC><<<grid, 32 * BK48_RR2_WARPS, BK48_RR2_SMEM, stream>>>(
              qkvg + at * rowStride, bias, biasStride, out + at * outRowStride, n, heads, scale, nullptr, r,
              rowStride, posStride, outRowStride, outPosStride, sw);
        }
        continue;
      }
    }
#endif
    const dim3 grid((unsigned)((n + BK48_BQ - 1) / BK48_BQ), (unsigned)(r * heads));
    if (qBias) {
      fg2r64Sm12Bk48K<OT, true, SPEC><<<grid, 32 * BK48_WARPS, BK48_SMEM, stream>>>(
          qkvg + at * rowStride, bias, biasStride, out + at * outRowStride, n, heads, scale, qBias, r,
          rowStride, posStride, outRowStride, outPosStride, sw);
    } else {
      fg2r64Sm12Bk48K<OT, false, SPEC><<<grid, 32 * BK48_WARPS, BK48_SMEM, stream>>>(
          qkvg + at * rowStride, bias, biasStride, out + at * outRowStride, n, heads, scale, nullptr, r,
          rowStride, posStride, outRowStride, outPosStride, sw);
    }
  }
}

void launchHalf(bool spec, bool allowBk32,
                const half* qkvg, const half* bias, int biasStride, half* out,
                int n, int heads, float scale, const float* qBias, size_t rows,
                size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                int sw, cudaStream_t stream) {
  if (spec) {
    launchImpl<half, true>(allowBk32, qkvg, bias, biasStride, out, n, heads, scale, qBias, rows,
                           rowStride, posStride, outRowStride, outPosStride, sw, stream);
  } else {
    launchImpl<half, false>(false, qkvg, bias, biasStride, out, n, heads, scale, qBias, rows,
                            rowStride, posStride, outRowStride, outPosStride, sw, stream);
  }
}

#if LF_CHAI_QK32_SM12
void launchBf16Qk32(bool allowBk32,
                    const half* qkvg, const half* bias, int biasStride, __nv_bfloat16* out,
                    int n, int heads, float scale, const float* qBias, size_t rows,
                    size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                    int sw, cudaStream_t stream) {
  (void)allowBk32;
  const dim3 grid((unsigned)((n + BK32_BQ - 1) / BK32_BQ), (unsigned)(rows * heads));
  if (qBias) fg2r64Sm12Bk32Qk32K<__nv_bfloat16, true><<<grid, 32 * BK32_WARPS, BK32_SMEM, stream>>>(qkvg, bias, biasStride, out, n, heads, scale, qBias, rows, rowStride, posStride, outRowStride, outPosStride, sw);
  else fg2r64Sm12Bk32Qk32K<__nv_bfloat16, false><<<grid, 32 * BK32_WARPS, BK32_SMEM, stream>>>(qkvg, bias, biasStride, out, n, heads, scale, nullptr, rows, rowStride, posStride, outRowStride, outPosStride, sw);
}
void launchBf16Qk32Compact(bool allowBk32,
                           const half* qkvg, const half* bias, int biasStride, __nv_bfloat16* out,
                           int n, int heads, float scale, const float* qBias, size_t rows,
                           size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                           int sw, cudaStream_t stream) {
  (void)allowBk32;
  const dim3 grid((unsigned)((n + BK32_BQ - 1) / BK32_BQ), (unsigned)(rows * heads));
  if (qBias) fg2r64Sm12Bk32Qk32CompactK<__nv_bfloat16, true><<<grid, 32 * BK32_WARPS, BK32_SMEM, stream>>>(qkvg, bias, biasStride, out, n, heads, scale, qBias, rows, rowStride, posStride, outRowStride, outPosStride, sw);
  else fg2r64Sm12Bk32Qk32CompactK<__nv_bfloat16, false><<<grid, 32 * BK32_WARPS, BK32_SMEM, stream>>>(qkvg, bias, biasStride, out, n, heads, scale, nullptr, rows, rowStride, posStride, outRowStride, outPosStride, sw);
}
#endif
void launchBf16(bool allowBk32,
                const half* qkvg, const half* bias, int biasStride, __nv_bfloat16* out,
                int n, int heads, float scale, const float* qBias, size_t rows,
                size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                int sw, cudaStream_t stream) {
  launchImpl<__nv_bfloat16, true>(allowBk32, qkvg, bias, biasStride, out, n, heads, scale, qBias, rows,
                                  rowStride, posStride, outRowStride, outPosStride, sw, stream);
}
}  // namespace fg2r64_sm12
#endif
