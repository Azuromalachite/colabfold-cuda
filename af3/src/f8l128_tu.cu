// f8l128_tu.cu - GeForce Blackwell (sm_120 / sm_121) and Ada (sm_89) 128x2 BK=64 swizzled-Bias FP8 (e4m3) grid attention.
// Guarded strictly by #if LF_F8L128_SM12 || LF_F8L128_SM89 (empty TU when both 0) and device body guarded by sm_120/sm_121/sm_89 (CUDA >= 12.8)
// so 7-arch builds (sm_75,80,86,89,90a,100a,120a) stay 100% clean.
#include "f8l128.h"
#if LF_F8L128_SM12 || LF_F8L128_SM89
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <mutex>
#include <type_traits>
#ifndef LF_F8_MX8_UNIT_SM12
#define LF_F8_MX8_UNIT_SM12 2  // 0: plain FP8 MMA, 1: force unit-MX8 in RR2+RR4, 2: auto unit-MX8 in RR2 on 170-SM GeForce sm_120
#endif
#if LF_F8_MX8_UNIT_SM12 != 0 && LF_F8_MX8_UNIT_SM12 != 1 && LF_F8_MX8_UNIT_SM12 != 2
#error "LF_F8_MX8_UNIT_SM12 must be 0, 1, or 2"
#endif
#define F8L128_AUTO_UNIT_MX8 (LF_F8L128_SM12 && LF_F8_MX8_UNIT_SM12 == 2)

namespace f8l128 {
static_assert(SMEM <= 101376 && 2 * (SMEM + 1024) <= 101376, "fits sm_12x 99 KB max dynamic SMEM at 2 CTAs/SM");
static_assert((size_t)WARPS * RR * 16 * (32 * 4 + 32) <= SMEM, "epilogue Es fits stages");

#if defined(__CUDA_ARCH__) && \
    ((LF_F8L128_SM12 && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)) || \
     (LF_F8L128_SM89 && __CUDA_ARCH__ == 890)) && \
    defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
#define F8L128_DEV 1
#else
#define F8L128_DEV 0
#endif

#if F8L128_DEV
constexpr int D = 32;
constexpr int KT = BK * D;
constexpr int VT = D * BK;

__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ __half2 asH2(uint32_t u) { __half2 h; asm("mov.b32 %0, %1;" : "=r"(*(uint32_t*)&h) : "r"(u)); return h; }
__device__ __forceinline__ uint32_t asU32(__half2 h) { uint32_t u; asm("mov.b32 %0, %1;" : "=r"(u) : "r"(*(const uint32_t*)&h)); return u; }
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cp16A(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cpCommit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpWait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void ldsm4u(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void mma8h(uint32_t* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
    : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
template <bool UNIT_MX8 = (LF_F8_MX8_UNIT_SM12 == 1)>
__device__ __forceinline__ void mma8f(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
  if constexpr (UNIT_MX8) {
    const uint32_t s = 0x7F7Fu;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %10, {0,0};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(s));
  } else {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  }
#else
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
template <bool UNIT_MX8 = (LF_F8_MX8_UNIT_SM12 == 1)>
__device__ __forceinline__ void mma8f_lsum(float& d0, float& d2, const uint32_t* a, uint32_t b0, uint32_t b1) {
  float d1, d3;
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
  if constexpr (UNIT_MX8) {
    const uint32_t s = 0x7F7Fu;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,0f00000000,%2,0f00000000}, %10, {0,0}, %10, {0,0};"
                 : "+f"(d0), "=f"(d1), "+f"(d2), "=f"(d3)
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(s));
  } else {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,0f00000000,%2,0f00000000};"
                 : "+f"(d0), "=f"(d1), "+f"(d2), "=f"(d3)
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  }
#else
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,0f00000000,%2,0f00000000};"
               : "+f"(d0), "=f"(d1), "+f"(d2), "=f"(d3)
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
  asm volatile("" :: "f"(d1), "f"(d3));
}
__device__ __forceinline__ uint32_t ex2h2(uint32_t u) { uint32_t r; asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(u)); return r; }
__device__ __forceinline__ uint32_t e4m3x2(uint32_t h) { unsigned short d; asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(d) : "r"(h)); return d; }
__device__ __forceinline__ uint32_t e4m3x4(uint32_t lo, uint32_t hi) {
  uint32_t r;
  asm("{\n .reg .b16 a, b;\n cvt.rn.satfinite.e4m3x2.f16x2 a, %1;\n cvt.rn.satfinite.e4m3x2.f16x2 b, %2;\n mov.b32 %0, {a, b};\n}"
      : "=r"(r) : "r"(lo), "r"(hi));
  return r;
}
__device__ __forceinline__ int kOff(int r, int c) { return r * D + ((c ^ ((r >> 2) & 1)) << 4); }
__device__ __forceinline__ int vOff(int r, int c) { return r * BK + ((c ^ ((r >> 1) & 3)) << 4); }
__device__ __forceinline__ int bSwz64(int r, int c8) { return r * LDB + ((c8 ^ (r & 7)) * 8); }
#endif

#if F8L128_DEV
template <bool SPEC, bool LINES, bool NOGATE, bool UNIT_MX8>
__device__ __forceinline__ void
flash8L128Sm12Body(const half* __restrict__ qkvg, const uint8_t* __restrict__ K8, const uint8_t* __restrict__ Vt8,
                   const half* __restrict__ bias, int biasStride, half* __restrict__ out, int n, int NK,
                   int heads, size_t rows, int sw, bool qgPack) {
  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t sb = su(smem);
  const int tid = (int)threadIdx.x;
  const int rg = tid >> 7, tr = tid & 127;
  const int warp = tr >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;

  auto decodeBlock = [&](int& hOut, size_t& rlOut, bool& liveOut, int& q0Out) {
    const size_t perHead = (rows + RR - 1) / RR;
    unsigned b = blockIdx.y, qt = blockIdx.x;
    if constexpr (!SPEC) b = (blockIdx.y % (unsigned)heads) * (unsigned)perHead + blockIdx.y / (unsigned)heads;
    if (sw > 0) {
      const unsigned nq = gridDim.x, ph = (unsigned)perHead, L = blockIdx.y * nq + blockIdx.x, phb = ph * nq;
      const unsigned r = L % phb, group = r / (sw * nq), within = r % (sw * nq), left = ph - group * sw;
      const unsigned gsz = left < (unsigned)sw ? left : (unsigned)sw;
      b = (L / phb) * ph + group * sw + within % gsz; qt = within / gsz;
    }
    hOut = (int)(b / (unsigned)perHead);
    rlOut = (size_t)(b % (unsigned)perHead) * RR + rg;
    liveOut = rlOut < rows;
    if (!liveOut) rlOut = rows - 1;
    q0Out = (int)qt * BQ;
  };

  constexpr bool RECOMP_LIVE = !SPEC && !LINES && !NOGATE;
  size_t kOffG, vOffG, bOffG;
  uint32_t qa[MT][4];
  int bLiveRows;
  bool warpLive;
  {
    int h, q0; size_t rl; bool live;
    decodeBlock(h, rl, live, q0);
    const int W = heads * D;
    const int hKr = tr >> 1, hKc = tr & 1, hVr = tr >> 2, hVc = tr & 3;
    const int hQi = tid >> 3, hBc = (tid & 7) * 8;
    if constexpr (LINES) {
      (void)qgPack;
      const size_t baseKV = ((rl * heads + h) * (size_t)D) * (size_t)NK;
      kOffG = baseKV + (size_t)hKr * D + hKc * 16;
      vOffG = baseKV + (size_t)hVr * BK + hVc * 16;
    } else {
      kOffG = (rl * (size_t)n + (size_t)hKr) * (size_t)W + (size_t)(h * D + hKc * 16);
      vOffG = ((rl * heads + h) * (size_t)D + (size_t)hVr) * (size_t)NK + (size_t)(hVc * 16);
    }
    bOffG = ((size_t)h * (size_t)n + (size_t)(q0 + hQi)) * (size_t)biasStride + (size_t)hBc;
    if constexpr (!RECOMP_LIVE) {
      bLiveRows = n - (q0 + hQi);
      warpLive = (q0 + warp * 32) < n;
    }

    if constexpr (LINES) {
      const uint8_t* qb = reinterpret_cast<const uint8_t*>(qkvg) + (rl * (size_t)n) * (size_t)W + h * D;
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int i0 = q0 + warp * 32 + mt * 16 + g, i1 = i0 + 8;
        qa[mt][0] = i0 < n ? *reinterpret_cast<const uint32_t*>(qb + (size_t)i0 * W + 4 * tig) : 0u;
        qa[mt][1] = i1 < n ? *reinterpret_cast<const uint32_t*>(qb + (size_t)i1 * W + 4 * tig) : 0u;
        qa[mt][2] = i0 < n ? *reinterpret_cast<const uint32_t*>(qb + (size_t)i0 * W + 16 + 4 * tig) : 0u;
        qa[mt][3] = i1 < n ? *reinterpret_cast<const uint32_t*>(qb + (size_t)i1 * W + 16 + 4 * tig) : 0u;
      }
    } else {
      const size_t qStrideH = qgPack ? (size_t)(3 * W / 2) : (size_t)(4 * W);
      const half* qb = qkvg + (rl * (size_t)n) * qStrideH;
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int i0 = q0 + warp * 32 + mt * 16 + g, i1 = i0 + 8;
        qa[mt][0] = i0 < n ? *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(qb + (size_t)i0 * qStrideH) + h * D + 4 * tig) : 0u;
        qa[mt][1] = i1 < n ? *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(qb + (size_t)i1 * qStrideH) + h * D + 4 * tig) : 0u;
        qa[mt][2] = i0 < n ? *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(qb + (size_t)i0 * qStrideH) + h * D + 16 + 4 * tig) : 0u;
        qa[mt][3] = i1 < n ? *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(qb + (size_t)i1 * qStrideH) + h * D + 16 + 4 * tig) : 0u;
      }
    }
  }

  auto issueFull = [&](uint32_t soff) {
    const int hKr = tr >> 1, hKc = tr & 1, hVr = tr >> 2, hVc = tr & 3;
    const int hQi = tid >> 3, hC8 = tid & 7;
    const uint32_t kDst = sb + soff + (uint32_t)((size_t)rg * (KT + VT) + kOff(hKr, hKc));
    const uint32_t vDst = sb + soff + (uint32_t)((size_t)rg * (KT + VT) + KT + vOff(hVr, hVc));
    const uint32_t bDst = sb + soff + (uint32_t)((size_t)RR * (KT + VT) + (size_t)bSwz64(hQi, hC8) * 2);
    const size_t bStep32 = (size_t)32 * (size_t)biasStride;
    int bLive;
    if constexpr (RECOMP_LIVE) {
      int hTmp, q0Tmp; size_t rlTmp; bool liveTmp;
      decodeBlock(hTmp, rlTmp, liveTmp, q0Tmp);
      bLive = n - (q0Tmp + hQi);
    } else {
      bLive = bLiveRows;
    }
    cp16A(kDst, K8 + kOffG);
    cp16A(vDst, Vt8 + vOffG);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const bool ok = (r * 32) < bLive;
      cp16(bDst + (uint32_t)(r * 32 * LDB * 2), ok ? (bias + bOffG + (size_t)r * bStep32) : bias, ok);
    }
    cpCommit();
    kOffG += LINES ? (size_t)(BK * D) : (size_t)BK * (size_t)(heads * D);
    vOffG += LINES ? (size_t)(BK * D) : (size_t)BK;
    bOffG += BK;
  };
  auto issueLast = [&](int j0, uint32_t soff) {
    const int hKr = tr >> 1, hKc = tr & 1, hVr = tr >> 2, hVc = tr & 3;
    const int hQi = tid >> 3, hC8 = tid & 7, hBc = hC8 * 8;
    const uint32_t kDst = sb + soff + (uint32_t)((size_t)rg * (KT + VT) + kOff(hKr, hKc));
    const uint32_t vDst = sb + soff + (uint32_t)((size_t)rg * (KT + VT) + KT + vOff(hVr, hVc));
    const uint32_t bDst = sb + soff + (uint32_t)((size_t)RR * (KT + VT) + (size_t)bSwz64(hQi, hC8) * 2);
    const size_t bStep32 = (size_t)32 * (size_t)biasStride;
    int bLive;
    if constexpr (RECOMP_LIVE) {
      int hTmp, q0Tmp; size_t rlTmp; bool liveTmp;
      decodeBlock(hTmp, rlTmp, liveTmp, q0Tmp);
      bLive = n - (q0Tmp + hQi);
    } else {
      bLive = bLiveRows;
    }
    const bool kOk = (j0 + hKr) < n;
    const bool bOk = (j0 + hBc) < n;
    cp16(kDst, kOk ? (K8 + kOffG) : K8, kOk);
    cp16A(vDst, Vt8 + vOffG);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const bool ok = bOk && ((r * 32) < bLive);
      cp16(bDst + (uint32_t)(r * 32 * LDB * 2), ok ? (bias + bOffG + (size_t)r * bStep32) : bias, ok);
    }
    cpCommit();
  };

  const int tiles = (n + BK - 1) / BK;
  if (tiles > 1) issueFull(0u); else issueLast(0, 0u);

  float o[MT][4][4] = {}, lsum[MT][2] = {};
  uint32_t mxH[MT] = {0xFC00FC00u, 0xFC00FC00u};
  // Only allocate mxThrH registers when SPEC == true (keeps SPEC==false gated at 0 B spills!).
  uint32_t mxThrH[SPEC ? MT : 1] = {0xFC00FC00u};
  if constexpr (SPEC) mxThrH[1] = 0xFC00FC00u;

  auto runTile = [&](int tile, uint32_t soff, uint32_t nxtSoff, auto isLastTag) {
    constexpr bool LAST = decltype(isLastTag)::value;
    cpWait<0>();
    __syncthreads();
    if constexpr (!LAST) {
      if (tile + 2 < tiles) issueFull(nxtSoff);
      else                  issueLast((tile + 1) * BK, nxtSoff);
    }
    bool wLive;
    if constexpr (RECOMP_LIVE) {
      int hTmp, q0Tmp; size_t rlTmp; bool liveTmp;
      decodeBlock(hTmp, rlTmp, liveTmp, q0Tmp);
      wLive = (q0Tmp + warp * 32) < n;
    } else {
      wLive = warpLive;
    }
    if (wLive) {
      const int qm = lane >> 3, l7 = lane & 7;
      const int bRowL = l7 + ((lane >> 3) & 1) * 8, bCAdd = lane >> 4;
      const uint32_t bRowBase = sb + soff + (uint32_t)((size_t)RR * (KT + VT) + (size_t)((warp * 32 + bRowL) * LDB) * 2);
      const uint32_t kLdBase  = sb + soff + (uint32_t)((size_t)rg * (KT + VT) + kOff((qm >> 1) * 8 + l7, qm & 1));
      uint32_t sh[MT][8][2];
      if constexpr (!LAST) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const uint32_t rOff = bRowBase + (uint32_t)(mt * 16 * LDB * 2);
#pragma unroll
          for (int nt = 0; nt < 8; nt += 2) {
            uint32_t r4[4];
            ldsm4u(r4, rOff + (uint32_t)((((nt + bCAdd) ^ l7) * 8) * 2));
            sh[mt][nt][0] = r4[0]; sh[mt][nt][1] = r4[1]; sh[mt][nt + 1][0] = r4[2]; sh[mt][nt + 1][1] = r4[3];
          }
        }
#pragma unroll
        for (int nt = 0; nt < 8; nt += 2) {
          uint32_t kb[4];
          ldsm4u(kb, kLdBase + (uint32_t)(nt * 8 * D));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            mma8h(sh[mt][nt],     qa[mt], kb[0], kb[1]);
            mma8h(sh[mt][nt + 1], qa[mt], kb[2], kb[3]);
          }
        }
      } else {
        const int liveK = n - tile * BK;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const uint32_t rOff = bRowBase + (uint32_t)(mt * 16 * LDB * 2);
#pragma unroll
          for (int nt = 0; nt < 8; nt += 2) {
            if (nt * 8 >= liveK) { sh[mt][nt][0] = sh[mt][nt][1] = sh[mt][nt + 1][0] = sh[mt][nt + 1][1] = 0xFC00FC00u; continue; }
            uint32_t r4[4];
            ldsm4u(r4, rOff + (uint32_t)((((nt + bCAdd) ^ l7) * 8) * 2));
            sh[mt][nt][0] = r4[0]; sh[mt][nt][1] = r4[1]; sh[mt][nt + 1][0] = r4[2]; sh[mt][nt + 1][1] = r4[3];
          }
#pragma unroll
          for (int nt = 0; nt < 8; ++nt) {
            const int jg = nt * 8 + tig * 2;
            if (jg >= liveK) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFF0000u) | 0xFC00u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFF0000u) | 0xFC00u; }
            if (jg + 1 >= liveK) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u; }
          }
        }
#pragma unroll
        for (int nt = 0; nt < 8; nt += 2) {
          if (nt * 8 >= liveK) continue;
          uint32_t kb[4];
          ldsm4u(kb, kLdBase + (uint32_t)(nt * 8 * D));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            mma8h(sh[mt][nt], qa[mt], kb[0], kb[1]);
            if ((nt + 1) * 8 < liveK) mma8h(sh[mt][nt + 1], qa[mt], kb[2], kb[3]);
          }
        }
      }
      // Per-16-row max & rescale (0-ULP bit-exact to MT=1 for both SPEC=false and SPEC=true!)
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        __half2 x0 = asH2(sh[mt][0][0]), x1 = asH2(sh[mt][0][1]);
#pragma unroll
        for (int nt = 1; nt < 8; ++nt) { x0 = __hmax2(x0, asH2(sh[mt][nt][0])); x1 = __hmax2(x1, asH2(sh[mt][nt][1])); }
        uint32_t bm = asU32(__hmax2(asH2(__byte_perm(asU32(x0), asU32(x1), 0x5410u)),
                                    asH2(__byte_perm(asU32(x0), asU32(x1), 0x7632u))));
        uint32_t thr;
        if constexpr (SPEC) thr = mxThrH[mt];
        else { (void)mxThrH; thr = mxH[mt]; }
        const bool over = (tile == 0) || (asU32(__hgt2(asH2(bm), asH2(thr))) != 0u);
        if (__any_sync(~0u, over)) {
          bm = asU32(__hmax2(asH2(bm), asH2(__shfl_xor_sync(~0u, bm, 1))));
          bm = asU32(__hmax2(asH2(bm), asH2(__shfl_xor_sync(~0u, bm, 2))));
          const uint32_t nm = asU32(__hmax2(asH2(mxH[mt]), asH2(bm)));
          const float2 mf = __half22float2(asH2(mxH[mt])), nf = __half22float2(asH2(nm));
          const float c0 = exp2f(mf.x - nf.x), c1 = exp2f(mf.y - nf.y);
          mxH[mt] = nm;
#pragma unroll
          for (int et = 0; et < 4; ++et) { o[mt][et][0] *= c0; o[mt][et][1] *= c0; o[mt][et][2] *= c1; o[mt][et][3] *= c1; }
          lsum[mt][0] *= c0; lsum[mt][1] *= c1;
          if constexpr (SPEC) {
            mxThrH[mt] = asU32(__halves2half2(__float2half_rd(nf.x + 0.5f), __float2half_rd(nf.y + 0.5f)));
          }
        }
      }
      const uint32_t vLdBase0 = sb + soff + (uint32_t)((size_t)rg * (KT + VT) + KT + vOff((qm >> 1) * 8 + l7, qm & 1));
      const uint32_t vLdBase1 = sb + soff + (uint32_t)((size_t)rg * (KT + VT) + KT + vOff((qm >> 1) * 8 + l7, 2 + (qm & 1)));
#pragma unroll
      for (int t = 0; t < 2; ++t) {
        if constexpr (LAST) { if (t * 32 >= (n - tile * BK)) continue; }
        uint32_t pa[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const uint32_t hnPair = asU32(__hsub2(asH2(mxH[mt]), asH2(0x48004800u)));
          const __half2 hn0 = asH2(__byte_perm(hnPair, hnPair, 0x1010u));
          const __half2 hn1 = asH2(__byte_perm(hnPair, hnPair, 0x3232u));
          if constexpr (!LAST) {
            auto ex = [&](int nt, int hr) -> uint32_t {
              return ex2h2(asU32(__hsub2(asH2(sh[mt][nt][hr]), hr ? hn1 : hn0)));
            };
            pa[mt][0] = e4m3x4(ex(4 * t, 0),     ex(4 * t + 1, 0));
            pa[mt][1] = e4m3x4(ex(4 * t, 1),     ex(4 * t + 1, 1));
            pa[mt][2] = e4m3x4(ex(4 * t + 2, 0), ex(4 * t + 3, 0));
            pa[mt][3] = e4m3x4(ex(4 * t + 2, 1), ex(4 * t + 3, 1));
          } else {
            const int liveK = n - tile * BK;
            auto e = [&](int nt, int hr) -> uint32_t {
              if (nt * 8 >= liveK) return 0u;
              return e4m3x2(ex2h2(asU32(__hsub2(asH2(sh[mt][nt][hr]), hr ? hn1 : hn0))));
            };
            pa[mt][0] = e(4 * t, 0) | (e(4 * t + 1, 0) << 16);
            pa[mt][1] = e(4 * t, 1) | (e(4 * t + 1, 1) << 16);
            pa[mt][2] = e(4 * t + 2, 0) | (e(4 * t + 3, 0) << 16);
            pa[mt][3] = e(4 * t + 2, 1) | (e(4 * t + 3, 1) << 16);
          }
        }
        const uint32_t Vbase = (t == 0 ? vLdBase0 : vLdBase1);
#pragma unroll
        for (int et = 0; et < 4; et += 2) {
          uint32_t v1[4];
          ldsm4u(v1, Vbase + (uint32_t)(et * 8 * BK));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            mma8f<UNIT_MX8>(o[mt][et],     pa[mt], v1[0], v1[1]);
            mma8f<UNIT_MX8>(o[mt][et + 1], pa[mt], v1[2], v1[3]);
          }
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
          mma8f_lsum<UNIT_MX8>(lsum[mt][0], lsum[mt][1], pa[mt], 0x38383838u, 0x38383838u);
      }
    }
  };

  constexpr uint32_t S0 = 0u, S1 = (uint32_t)STAGE;
  for (int tile = 0; tile < tiles - 1; ++tile) {
    runTile(tile, (tile & 1) ? S1 : S0, (tile & 1) ? S0 : S1, std::false_type{});
  }
  runTile(tiles - 1, ((tiles - 1) & 1) ? S1 : S0, 0u, std::true_type{});

  __syncthreads();
  int h, q0; size_t rl; bool live;
  decodeBlock(h, rl, live, q0);
  bool wDead;
  if constexpr (RECOMP_LIVE) wDead = (q0 + warp * 32) >= n;
  else wDead = !warpLive;
  if (wDead || !live) return;
  const int W = heads * D;
  constexpr int ES = D * 4 + 32, EW = 16 * ES;
  uint8_t* Es = smem + (size_t)(tid >> 5) * EW;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const float l0 = lsum[mt][0], l1 = lsum[mt][1];
    uint4 gtPre[2] = {};
    if constexpr (!NOGATE) {
      const size_t qStrideE = qgPack ? (size_t)(3 * W / 2) : (size_t)(4 * W);
      const size_t gOffE = qgPack ? (size_t)(W / 2) : (size_t)(3 * W);
#pragma unroll
      for (int ui = 0; ui < 2; ++ui) {
        const int u = lane + ui * 32;
        const int r = u / 4, e = (u % 4) * 8, i = q0 + warp * 32 + mt * 16 + r;
        if (i < n) gtPre[ui] = *reinterpret_cast<const uint4*>(qkvg + (rl * (size_t)n + i) * qStrideE + h * D + gOffE + e);
      }
    }
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      const int e = et * 8 + tig * 2;
      *reinterpret_cast<float2*>(Es + g * ES + e * 4) = make_float2(o[mt][et][0] / l0, o[mt][et][1] / l0);
      *reinterpret_cast<float2*>(Es + (g + 8) * ES + e * 4) = make_float2(o[mt][et][2] / l1, o[mt][et][3] / l1);
    }
    __syncwarp();
#pragma unroll
    for (int u = lane; u < 64; u += 32) {
      const int r = u / 4, e = (u % 4) * 8, i = q0 + warp * 32 + mt * 16 + r;
      if (i >= n) continue;
      const float4* v = reinterpret_cast<const float4*>(Es + r * ES + e * 4);
      const float4 v0 = v[0], v1 = v[1];
      if constexpr (NOGATE) {
        auto pk = [](float x, float y) -> uint32_t { half2 z = __floats2half2_rn(x, y); return *reinterpret_cast<uint32_t*>(&z); };
        *reinterpret_cast<uint4*>(out + (rl * (size_t)n + i) * (size_t)W + h * D + e) =
          make_uint4(pk(v0.x, v0.y), pk(v0.z, v0.w), pk(v1.x, v1.y), pk(v1.z, v1.w));
      } else {
        const uint4 gt = (u == lane) ? gtPre[0] : gtPre[1];
        auto gated = [](float x, float y, uint32_t f) -> uint32_t {
          float2 a = __half22float2(*reinterpret_cast<const half2*>(&f));
          half2 z = __floats2half2_rn(x / (1.f + __expf(-a.x)), y / (1.f + __expf(-a.y)));
          return *reinterpret_cast<uint32_t*>(&z);
        };
        *reinterpret_cast<uint4*>(out + (rl * (size_t)n + i) * (size_t)W + h * D + e) =
          make_uint4(gated(v0.x, v0.y, gt.x), gated(v0.z, v0.w, gt.y), gated(v1.x, v1.y, gt.z), gated(v1.z, v1.w, gt.w));
      }
    }
    __syncwarp();
  }
}
#endif

template <bool SPEC, bool LINES, bool NOGATE>
__global__ void __launch_bounds__(WARPS * RR * 32, 2)
flash8L128Sm12K(const half* __restrict__ qkvg, const uint8_t* __restrict__ K8, const uint8_t* __restrict__ Vt8,
                const half* __restrict__ bias, int biasStride, half* __restrict__ out, int n, int NK,
                int heads, size_t rows, int sw, bool qgPack) {
#if F8L128_DEV
  flash8L128Sm12Body<SPEC, LINES, NOGATE, (LF_F8_MX8_UNIT_SM12 == 1)>(
      qkvg, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, sw, qgPack);
#else
  (void)qkvg; (void)K8; (void)Vt8; (void)bias; (void)biasStride; (void)out;
  (void)n; (void)NK; (void)heads; (void)rows; (void)sw; (void)qgPack;
#endif
}

#if F8L128_AUTO_UNIT_MX8
template <bool SPEC, bool LINES, bool NOGATE>
__global__ void __launch_bounds__(WARPS * RR * 32, 2)
flash8L128UnitMx8Sm12K(const half* __restrict__ qkvg, const uint8_t* __restrict__ K8, const uint8_t* __restrict__ Vt8,
                       const half* __restrict__ bias, int biasStride, half* __restrict__ out, int n, int NK,
                       int heads, size_t rows, int sw, bool qgPack) {
#if F8L128_DEV && defined(__CUDA_ARCH_FEAT_SM120_ALL)
  flash8L128Sm12Body<SPEC, LINES, NOGATE, true>(
      qkvg, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, sw, qgPack);
#else
  (void)qkvg; (void)K8; (void)Vt8; (void)bias; (void)biasStride; (void)out;
  (void)n; (void)NK; (void)heads; (void)rows; (void)sw; (void)qgPack;
#endif
}
#endif

static bool prepKernel(const void* fn) {
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, fn) != cudaSuccess || a.ptxVersion < 120 || a.numRegs <= 4) {
    (void)cudaGetLastError();
    return false;
  }
  if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

static bool prepPlainForms() {
  return prepKernel((const void*)flash8L128Sm12K<false, true,  true>) &&
         prepKernel((const void*)flash8L128Sm12K<true,  true,  true>) &&
         prepKernel((const void*)flash8L128Sm12K<false, false, true>) &&
         prepKernel((const void*)flash8L128Sm12K<true,  false, true>) &&
         prepKernel((const void*)flash8L128Sm12K<false, false, false>) &&
         prepKernel((const void*)flash8L128Sm12K<true,  false, false>);
}

#if LF_F8L128_SM89
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
static bool prepKernelSm89(const void* fn) {
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, fn) != cudaSuccess || a.binaryVersion != 89 || a.ptxVersion < 89 || a.numRegs <= 4) {
    (void)cudaGetLastError();
    return false;
  }
  if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

static bool prepSm89Forms() {
  return prepKernelSm89((const void*)flash8L128Sm12K<false, true,  true>) &&
         prepKernelSm89((const void*)flash8L128Sm12K<true,  true,  true>) &&
         prepKernelSm89((const void*)flash8L128Sm12K<false, false, true>) &&
         prepKernelSm89((const void*)flash8L128Sm12K<true,  false, true>) &&
         prepKernelSm89((const void*)flash8L128Sm12K<false, false, false>) &&
         prepKernelSm89((const void*)flash8L128Sm12K<true,  false, false>);
}
#else
static bool prepSm89Forms() { return false; }
#endif
#endif

#if F8L128_AUTO_UNIT_MX8
static bool prepUnitForms() {
  return prepKernel((const void*)flash8L128UnitMx8Sm12K<false, true,  true>) &&
         prepKernel((const void*)flash8L128UnitMx8Sm12K<true,  true,  true>) &&
         prepKernel((const void*)flash8L128UnitMx8Sm12K<false, false, true>) &&
         prepKernel((const void*)flash8L128UnitMx8Sm12K<true,  false, true>) &&
         prepKernel((const void*)flash8L128UnitMx8Sm12K<false, false, false>) &&
         prepKernel((const void*)flash8L128UnitMx8Sm12K<true,  false, false>);
}

struct DevUnitState {
  static constexpr int MAX_DEV = 64;
  // 0: uninit, 1: sm_12x plain ready, 2: sm_120a 170-SM GeForce unit-MX8 ready, 3: sm_89 plain ready
  std::atomic<uint8_t> state[MAX_DEV]{};
  std::mutex mu;
};

static DevUnitState sDevUnit{};

// Single-atomic fast path + serialized cold per-device-ordinal probe/prep (capture-safe).
// Returns 2 (unit-MX8), 1 (sm_12x plain), 3 (sm_89 plain, when !wantSm12), or 0 (unready/failed).
template <class ProbeFn, class PrepPlain12Fn, class PrepUnit12Fn, class PrepSm89Fn>
static uint8_t selectDevForm(DevUnitState& st, int dev, bool capturing, bool wantSm12,
                             ProbeFn&& probeGeForce170, PrepPlain12Fn&& prepPlain12,
                             PrepUnit12Fn&& prepUnit12, PrepSm89Fn&& prepPlain89) {
  if (dev < 0) return 0u;
  if (dev >= DevUnitState::MAX_DEV) {
    if (capturing) return 0u;
    if (probeGeForce170(dev) && prepUnit12()) return 2u;
    if (prepPlain12()) return 1u;
    if (!wantSm12 && prepPlain89()) return 3u;
    return 0u;
  }
  uint8_t s = st.state[dev].load(std::memory_order_acquire);
  if (s != 0u) return (wantSm12 && s == 3u) ? 0u : s;
  if (capturing) return 0u;
  std::lock_guard<std::mutex> lk(st.mu);
  s = st.state[dev].load(std::memory_order_acquire);
  if (s != 0u) return (wantSm12 && s == 3u) ? 0u : s;
  if (probeGeForce170(dev) && prepUnit12()) {
    st.state[dev].store(2u, std::memory_order_release);
    return 2u;
  }
  if (prepPlain12()) {
    st.state[dev].store(1u, std::memory_order_release);
    return 1u;
  }
  if (!wantSm12 && prepPlain89()) {
    st.state[dev].store(3u, std::memory_order_release);
    return 3u;
  }
  return 0u;
}

static bool probeGeForce170(int dev) {
  cudaDeviceProp p{};
  if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  return p.major == 12 && p.minor == 0 && p.multiProcessorCount == 170 &&
         p.name[0] != '\0' && std::strstr(p.name, "GeForce") != nullptr;
}

static bool prepSm89Helper() {
#if LF_F8L128_SM89
  return prepSm89Forms();
#else
  return false;
#endif
}

static uint8_t resolveCurrentDevice(bool capturing, bool wantSm12) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return 0u; }
  return selectDevForm(sDevUnit, dev, capturing, wantSm12,
                       probeGeForce170, prepPlainForms, prepUnitForms, prepSm89Helper);
}

static bool selectUnitForLaunch(cudaStream_t stream) {
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  const cudaError_t cerr = cudaStreamIsCapturing(stream, &cap);
  bool capturing = (cap != cudaStreamCaptureStatusNone);
  if (cerr != cudaSuccess) {
    (void)cudaGetLastError();
    capturing = true;
  }
  return resolveCurrentDevice(capturing, false) == 2u;
}
#endif

bool ready() {
#if F8L128_AUTO_UNIT_MX8
  const uint8_t s = resolveCurrentDevice(false, true);
  return s == 1u || s == 2u;
#else
  return prepPlainForms();
#endif
}

#if LF_F8L128_SM89
bool readySm89() {
  if (!prepSm89Forms()) return false;
#if F8L128_AUTO_UNIT_MX8
  int dev = 0;
  if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < DevUnitState::MAX_DEV) {
    std::lock_guard<std::mutex> lk(sDevUnit.mu);
    if (sDevUnit.state[dev].load(std::memory_order_acquire) == 0u) {
      sDevUnit.state[dev].store(3u, std::memory_order_release);
    }
  } else {
    (void)cudaGetLastError();
  }
#endif
  return true;
}
#endif

template <bool SPEC, bool LINES, bool NOGATE>
static void launchImpl(const half* qkvg, const uint8_t* K8, const uint8_t* Vt8, const half* bias,
                       int biasStride, half* out, int n, int NK, int heads, size_t rows, int sw,
                       bool qgPack, cudaStream_t stream) {
  const int W = heads * 32;
  const size_t per = (size_t)(65535 / heads) * RR;
#if F8L128_AUTO_UNIT_MX8
  const bool useUnit = selectUnitForLaunch(stream);
#endif
  for (size_t at = 0; at < rows; at += per) {
    const size_t r = std::min(per, rows - at);
    dim3 grid((unsigned)((n + BQ - 1) / BQ), (unsigned)((r + RR - 1) / RR * heads));
    const half* qAt = LINES
        ? reinterpret_cast<const half*>(reinterpret_cast<const uint8_t*>(qkvg) + at * (size_t)n * (size_t)W)
        : (qkvg + at * (size_t)n * (size_t)(qgPack ? (3 * W / 2) : (4 * W)));
    const uint8_t* kAt = LINES ? (K8 + at * (size_t)W * (size_t)NK) : (K8 + at * (size_t)n * (size_t)W);
    const uint8_t* vAt = Vt8 + at * (size_t)W * (size_t)NK;
    half* oAt = out + at * (size_t)n * (size_t)W;
#if F8L128_AUTO_UNIT_MX8
    if (useUnit) {
      flash8L128UnitMx8Sm12K<SPEC, LINES, NOGATE><<<grid, 32 * WARPS * RR, SMEM, stream>>>(
          qAt, kAt, vAt, bias, biasStride, oAt, n, NK, heads, r, sw, qgPack);
      continue;
    }
#endif
    flash8L128Sm12K<SPEC, LINES, NOGATE><<<grid, 32 * WARPS * RR, SMEM, stream>>>(
        qAt, kAt, vAt, bias, biasStride, oAt, n, NK, heads, r, sw, qgPack);
  }
}

void launchLines(bool spec, const half* q, const uint8_t* K8, const uint8_t* Vt8, const half* bias,
                 int biasStride, half* out, int n, int NK, int heads, size_t rows, int sw,
                 cudaStream_t stream) {
  if (spec) launchImpl<true,  true, true>(q, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, sw, false, stream);
  else      launchImpl<false, true, true>(q, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, sw, false, stream);
}

void launchGrid(bool spec, bool nogate, const half* qkvg, const uint8_t* K8, const uint8_t* Vt8,
                const half* bias, int biasStride, half* out, int n, int NK, int heads, size_t rows,
                int sw, bool qgPack, cudaStream_t stream) {
  if (nogate) {
    if (spec) launchImpl<true,  false, true>(qkvg, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, sw, qgPack, stream);
    else      launchImpl<false, false, true>(qkvg, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, sw, qgPack, stream);
  } else {
    if (spec) launchImpl<true,  false, false>(qkvg, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, sw, qgPack, stream);
    else      launchImpl<false, false, false>(qkvg, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, sw, qgPack, stream);
  }
}

#if LF_F8L128_SM12 && LF_F8L128_RR4_SM12
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200 && \
    defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
#define F8L128_RR4_DEV 1
#else
#define F8L128_RR4_DEV 0
#endif

template <bool SPEC, bool LINES, bool NOGATE>
__global__ void __launch_bounds__(WARPS * RR4 * 32, 1)
flash8L128RR4Sm12K(const half* __restrict__ qkvg, const uint8_t* __restrict__ K8, const uint8_t* __restrict__ Vt8,
                   const half* __restrict__ bias, int biasStride, half* __restrict__ out, int n, int NK,
                   int heads, size_t rows, int sw, bool qgPack) {
#if F8L128_RR4_DEV
  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t sb = su(smem);
  const int tid = (int)threadIdx.x;
  const int rg = tid >> 7, tr = tid & 127;
  const int warp = tr >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;

  auto decodeBlock = [&](int& hOut, size_t& rlOut, bool& liveOut, int& q0Out) {
    const size_t perHead = (rows + RR4 - 1) / RR4;
    unsigned b = blockIdx.y, qt = blockIdx.x;
    if constexpr (!SPEC) b = (blockIdx.y % (unsigned)heads) * (unsigned)perHead + blockIdx.y / (unsigned)heads;
    if (sw > 0) {
      const unsigned nq = gridDim.x, ph = (unsigned)perHead, L = blockIdx.y * nq + blockIdx.x, phb = ph * nq;
      const unsigned r = L % phb, group = r / (sw * nq), within = r % (sw * nq), left = ph - group * sw;
      const unsigned gsz = left < (unsigned)sw ? left : (unsigned)sw;
      b = (L / phb) * ph + group * sw + within % gsz; qt = within / gsz;
    }
    hOut = (int)(b / (unsigned)perHead);
    rlOut = (size_t)(b % (unsigned)perHead) * RR4 + rg;
    liveOut = rlOut < rows;
    if (!liveOut) rlOut = rows - 1;
    q0Out = (int)qt * BQ;
  };

  constexpr bool RECOMP_LIVE = SPEC && !LINES && !NOGATE;
  size_t kOffG, vOffG, bOffG;
  uint32_t qa[MT][4];
  uint32_t flags;
  {
    int h, q0; size_t rl; bool live;
    decodeBlock(h, rl, live, q0);
    const int W = heads * D;
    const int hKr = tr >> 1, hKc = tr & 1, hVr = tr >> 2, hVc = tr & 3;
    const int hQi = tid >> 3, hBc = (tid & 7) * 8;
    if constexpr (LINES) {
      (void)qgPack;
      const size_t baseKV = ((rl * heads + h) * (size_t)D) * (size_t)NK;
      kOffG = baseKV + (size_t)hKr * D + hKc * 16;
      vOffG = baseKV + (size_t)hVr * BK + hVc * 16;
    } else {
      kOffG = (rl * (size_t)n + (size_t)hKr) * (size_t)W + (size_t)(h * D + hKc * 16);
      vOffG = ((rl * heads + h) * (size_t)D + (size_t)hVr) * (size_t)NK + (size_t)(hVc * 16);
    }
    bOffG = ((size_t)h * (size_t)n + (size_t)(q0 + hQi)) * (size_t)biasStride + (size_t)hBc;
    if constexpr (!RECOMP_LIVE) {
      const int bLive = n - (q0 + hQi);
      flags = (uint32_t)(0 < bLive) | ((uint32_t)(64 < bLive) << 1) | ((uint32_t)((q0 + warp * 32) < n) << 2);
    }

    if constexpr (LINES) {
      const uint8_t* qb = reinterpret_cast<const uint8_t*>(qkvg) + (rl * (size_t)n) * (size_t)W + h * D;
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int i0 = q0 + warp * 32 + mt * 16 + g, i1 = i0 + 8;
        qa[mt][0] = i0 < n ? *reinterpret_cast<const uint32_t*>(qb + (size_t)i0 * W + 4 * tig) : 0u;
        qa[mt][1] = i1 < n ? *reinterpret_cast<const uint32_t*>(qb + (size_t)i1 * W + 4 * tig) : 0u;
        qa[mt][2] = i0 < n ? *reinterpret_cast<const uint32_t*>(qb + (size_t)i0 * W + 16 + 4 * tig) : 0u;
        qa[mt][3] = i1 < n ? *reinterpret_cast<const uint32_t*>(qb + (size_t)i1 * W + 16 + 4 * tig) : 0u;
      }
    } else {
      const size_t qStrideH = qgPack ? (size_t)(3 * W / 2) : (size_t)(4 * W);
      const half* qb = qkvg + (rl * (size_t)n) * qStrideH;
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int i0 = q0 + warp * 32 + mt * 16 + g, i1 = i0 + 8;
        qa[mt][0] = i0 < n ? *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(qb + (size_t)i0 * qStrideH) + h * D + 4 * tig) : 0u;
        qa[mt][1] = i1 < n ? *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(qb + (size_t)i1 * qStrideH) + h * D + 4 * tig) : 0u;
        qa[mt][2] = i0 < n ? *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(qb + (size_t)i0 * qStrideH) + h * D + 16 + 4 * tig) : 0u;
        qa[mt][3] = i1 < n ? *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(qb + (size_t)i1 * qStrideH) + h * D + 16 + 4 * tig) : 0u;
      }
    }
  }

  auto issueFull = [&](uint32_t soff) {
    const int hKr = tr >> 1, hKc = tr & 1, hVr = tr >> 2, hVc = tr & 3;
    const int hQi = tid >> 3, hC8 = tid & 7;
    const uint32_t kDst = sb + soff + (uint32_t)((size_t)rg * (KT + VT) + kOff(hKr, hKc));
    const uint32_t vDst = sb + soff + (uint32_t)((size_t)rg * (KT + VT) + KT + vOff(hVr, hVc));
    const uint32_t bDst = sb + soff + (uint32_t)((size_t)RR4 * (KT + VT) + (size_t)bSwz64(hQi, hC8) * 2);
    const size_t bStep64 = (size_t)64 * (size_t)biasStride;
    bool ok0, ok1;
    if constexpr (RECOMP_LIVE) {
      int hTmp, q0Tmp; size_t rlTmp; bool liveTmp;
      decodeBlock(hTmp, rlTmp, liveTmp, q0Tmp);
      const int bLive = n - (q0Tmp + hQi);
      ok0 = 0 < bLive;
      ok1 = 64 < bLive;
    } else {
      ok0 = (flags & 1u) != 0u;
      ok1 = (flags & 2u) != 0u;
    }
    cp16A(kDst, K8 + kOffG);
    cp16A(vDst, Vt8 + vOffG);
    cp16(bDst, ok0 ? (bias + bOffG) : bias, ok0);
    cp16(bDst + (uint32_t)(64 * LDB * 2), ok1 ? (bias + bOffG + bStep64) : bias, ok1);
    cpCommit();
    kOffG += LINES ? (size_t)(BK * D) : (size_t)BK * (size_t)(heads * D);
    vOffG += LINES ? (size_t)(BK * D) : (size_t)BK;
    bOffG += BK;
  };
  auto issueLast = [&](int j0, uint32_t soff) {
    const int hKr = tr >> 1, hKc = tr & 1, hVr = tr >> 2, hVc = tr & 3;
    const int hQi = tid >> 3, hC8 = tid & 7, hBc = hC8 * 8;
    const uint32_t kDst = sb + soff + (uint32_t)((size_t)rg * (KT + VT) + kOff(hKr, hKc));
    const uint32_t vDst = sb + soff + (uint32_t)((size_t)rg * (KT + VT) + KT + vOff(hVr, hVc));
    const uint32_t bDst = sb + soff + (uint32_t)((size_t)RR4 * (KT + VT) + (size_t)bSwz64(hQi, hC8) * 2);
    const size_t bStep64 = (size_t)64 * (size_t)biasStride;
    const bool kOk = (j0 + hKr) < n;
    const bool bOk = (j0 + hBc) < n;
    bool ok0, ok1;
    if constexpr (RECOMP_LIVE) {
      int hTmp, q0Tmp; size_t rlTmp; bool liveTmp;
      decodeBlock(hTmp, rlTmp, liveTmp, q0Tmp);
      const int bLive = n - (q0Tmp + hQi);
      ok0 = bOk && (0 < bLive);
      ok1 = bOk && (64 < bLive);
    } else {
      ok0 = bOk && ((flags & 1u) != 0u);
      ok1 = bOk && ((flags & 2u) != 0u);
    }
    cp16(kDst, kOk ? (K8 + kOffG) : K8, kOk);
    cp16A(vDst, Vt8 + vOffG);
    cp16(bDst, ok0 ? (bias + bOffG) : bias, ok0);
    cp16(bDst + (uint32_t)(64 * LDB * 2), ok1 ? (bias + bOffG + bStep64) : bias, ok1);
    cpCommit();
  };

  const int tiles = (n + BK - 1) / BK;
  if (tiles > 1) issueFull(0u); else issueLast(0, 0u);

  float o[MT][4][4] = {}, lsum[MT][2] = {};
  uint32_t mxH[MT] = {0xFC00FC00u, 0xFC00FC00u};
  uint32_t mxThrH[SPEC ? MT : 1] = {0xFC00FC00u};
  if constexpr (SPEC) mxThrH[1] = 0xFC00FC00u;

  auto runTile = [&](int tile, uint32_t soff, uint32_t nxtSoff, auto isLastTag) {
    constexpr bool LAST = decltype(isLastTag)::value;
    cpWait<0>();
    __syncthreads();
    if constexpr (!LAST) {
      if (tile + 2 < tiles) issueFull(nxtSoff);
      else                  issueLast((tile + 1) * BK, nxtSoff);
    }
    bool wLive;
    if constexpr (RECOMP_LIVE) {
      int hTmp, q0Tmp; size_t rlTmp; bool liveTmp;
      decodeBlock(hTmp, rlTmp, liveTmp, q0Tmp);
      wLive = (q0Tmp + warp * 32) < n;
    } else {
      wLive = (flags & 4u) != 0u;
    }
    if (wLive) {
      const int qm = lane >> 3, l7 = lane & 7;
      const int bRowL = l7 + ((lane >> 3) & 1) * 8, bCAdd = lane >> 4;
      const uint32_t bRowBase = sb + soff + (uint32_t)((size_t)RR4 * (KT + VT) + (size_t)((warp * 32 + bRowL) * LDB) * 2);
      const uint32_t kLdBase  = sb + soff + (uint32_t)((size_t)rg * (KT + VT) + kOff((qm >> 1) * 8 + l7, qm & 1));
      uint32_t sh[MT][8][2];
      if constexpr (!LAST) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const uint32_t rOff = bRowBase + (uint32_t)(mt * 16 * LDB * 2);
#pragma unroll
          for (int nt = 0; nt < 8; nt += 2) {
            uint32_t r4[4];
            ldsm4u(r4, rOff + (uint32_t)((((nt + bCAdd) ^ l7) * 8) * 2));
            sh[mt][nt][0] = r4[0]; sh[mt][nt][1] = r4[1]; sh[mt][nt + 1][0] = r4[2]; sh[mt][nt + 1][1] = r4[3];
          }
        }
#pragma unroll
        for (int nt = 0; nt < 8; nt += 2) {
          uint32_t kb[4];
          ldsm4u(kb, kLdBase + (uint32_t)(nt * 8 * D));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            mma8h(sh[mt][nt],     qa[mt], kb[0], kb[1]);
            mma8h(sh[mt][nt + 1], qa[mt], kb[2], kb[3]);
          }
        }
      } else {
        const int liveK = n - tile * BK;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const uint32_t rOff = bRowBase + (uint32_t)(mt * 16 * LDB * 2);
#pragma unroll
          for (int nt = 0; nt < 8; nt += 2) {
            if (nt * 8 >= liveK) { sh[mt][nt][0] = sh[mt][nt][1] = sh[mt][nt + 1][0] = sh[mt][nt + 1][1] = 0xFC00FC00u; continue; }
            uint32_t r4[4];
            ldsm4u(r4, rOff + (uint32_t)((((nt + bCAdd) ^ l7) * 8) * 2));
            sh[mt][nt][0] = r4[0]; sh[mt][nt][1] = r4[1]; sh[mt][nt + 1][0] = r4[2]; sh[mt][nt + 1][1] = r4[3];
          }
#pragma unroll
          for (int nt = 0; nt < 8; ++nt) {
            const int jg = nt * 8 + tig * 2;
            if (jg >= liveK) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFF0000u) | 0xFC00u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFF0000u) | 0xFC00u; }
            if (jg + 1 >= liveK) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u; }
          }
        }
#pragma unroll
        for (int nt = 0; nt < 8; nt += 2) {
          if (nt * 8 >= liveK) continue;
          uint32_t kb[4];
          ldsm4u(kb, kLdBase + (uint32_t)(nt * 8 * D));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            mma8h(sh[mt][nt], qa[mt], kb[0], kb[1]);
            if ((nt + 1) * 8 < liveK) mma8h(sh[mt][nt + 1], qa[mt], kb[2], kb[3]);
          }
        }
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        __half2 x0 = asH2(sh[mt][0][0]), x1 = asH2(sh[mt][0][1]);
#pragma unroll
        for (int nt = 1; nt < 8; ++nt) { x0 = __hmax2(x0, asH2(sh[mt][nt][0])); x1 = __hmax2(x1, asH2(sh[mt][nt][1])); }
        uint32_t bm = asU32(__hmax2(asH2(__byte_perm(asU32(x0), asU32(x1), 0x5410u)),
                                    asH2(__byte_perm(asU32(x0), asU32(x1), 0x7632u))));
        uint32_t thr;
        if constexpr (SPEC) thr = mxThrH[mt];
        else { (void)mxThrH; thr = mxH[mt]; }
        const bool over = (tile == 0) || (asU32(__hgt2(asH2(bm), asH2(thr))) != 0u);
        if (__any_sync(~0u, over)) {
          bm = asU32(__hmax2(asH2(bm), asH2(__shfl_xor_sync(~0u, bm, 1))));
          bm = asU32(__hmax2(asH2(bm), asH2(__shfl_xor_sync(~0u, bm, 2))));
          const uint32_t nm = asU32(__hmax2(asH2(mxH[mt]), asH2(bm)));
          const float2 mf = __half22float2(asH2(mxH[mt])), nf = __half22float2(asH2(nm));
          const float c0 = exp2f(mf.x - nf.x), c1 = exp2f(mf.y - nf.y);
          mxH[mt] = nm;
#pragma unroll
          for (int et = 0; et < 4; ++et) { o[mt][et][0] *= c0; o[mt][et][1] *= c0; o[mt][et][2] *= c1; o[mt][et][3] *= c1; }
          lsum[mt][0] *= c0; lsum[mt][1] *= c1;
          if constexpr (SPEC) {
            mxThrH[mt] = asU32(__halves2half2(__float2half_rd(nf.x + 0.5f), __float2half_rd(nf.y + 0.5f)));
          }
        }
      }
      const uint32_t vLdBase0 = sb + soff + (uint32_t)((size_t)rg * (KT + VT) + KT + vOff((qm >> 1) * 8 + l7, qm & 1));
      const uint32_t vLdBase1 = sb + soff + (uint32_t)((size_t)rg * (KT + VT) + KT + vOff((qm >> 1) * 8 + l7, 2 + (qm & 1)));
#pragma unroll
      for (int t = 0; t < 2; ++t) {
        if constexpr (LAST) { if (t * 32 >= (n - tile * BK)) continue; }
        uint32_t pa[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const uint32_t hnPair = asU32(__hsub2(asH2(mxH[mt]), asH2(0x48004800u)));
          const __half2 hn0 = asH2(__byte_perm(hnPair, hnPair, 0x1010u));
          const __half2 hn1 = asH2(__byte_perm(hnPair, hnPair, 0x3232u));
          if constexpr (!LAST) {
            auto ex = [&](int nt, int hr) -> uint32_t {
              return ex2h2(asU32(__hsub2(asH2(sh[mt][nt][hr]), hr ? hn1 : hn0)));
            };
            pa[mt][0] = e4m3x4(ex(4 * t, 0),     ex(4 * t + 1, 0));
            pa[mt][1] = e4m3x4(ex(4 * t, 1),     ex(4 * t + 1, 1));
            pa[mt][2] = e4m3x4(ex(4 * t + 2, 0), ex(4 * t + 3, 0));
            pa[mt][3] = e4m3x4(ex(4 * t + 2, 1), ex(4 * t + 3, 1));
          } else {
            const int liveK = n - tile * BK;
            auto e = [&](int nt, int hr) -> uint32_t {
              if (nt * 8 >= liveK) return 0u;
              return e4m3x2(ex2h2(asU32(__hsub2(asH2(sh[mt][nt][hr]), hr ? hn1 : hn0))));
            };
            pa[mt][0] = e(4 * t, 0) | (e(4 * t + 1, 0) << 16);
            pa[mt][1] = e(4 * t, 1) | (e(4 * t + 1, 1) << 16);
            pa[mt][2] = e(4 * t + 2, 0) | (e(4 * t + 3, 0) << 16);
            pa[mt][3] = e(4 * t + 2, 1) | (e(4 * t + 3, 1) << 16);
          }
        }
        const uint32_t Vbase = (t == 0 ? vLdBase0 : vLdBase1);
#pragma unroll
        for (int et = 0; et < 4; et += 2) {
          uint32_t v1[4];
          ldsm4u(v1, Vbase + (uint32_t)(et * 8 * BK));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            mma8f(o[mt][et],     pa[mt], v1[0], v1[1]);
            mma8f(o[mt][et + 1], pa[mt], v1[2], v1[3]);
          }
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
          mma8f_lsum(lsum[mt][0], lsum[mt][1], pa[mt], 0x38383838u, 0x38383838u);
      }
    }
  };

  constexpr uint32_t S0 = 0u, S1 = (uint32_t)STAGE_RR4;
  for (int tile = 0; tile < tiles - 1; ++tile) {
    runTile(tile, (tile & 1) ? S1 : S0, (tile & 1) ? S0 : S1, std::false_type{});
  }
  runTile(tiles - 1, ((tiles - 1) & 1) ? S1 : S0, 0u, std::true_type{});

  __syncthreads();
  int h, q0; size_t rl; bool live;
  decodeBlock(h, rl, live, q0);
  bool wDead;
  if constexpr (RECOMP_LIVE) { (void)flags; wDead = (q0 + warp * 32) >= n; }
  else wDead = (flags & 4u) == 0u;
  if (wDead || !live) return;
  const int W = heads * D;
  constexpr int ES = D * 4 + 32, EW = 16 * ES;
  uint8_t* Es = smem + (size_t)(tid >> 5) * EW;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const float l0 = lsum[mt][0], l1 = lsum[mt][1];
    uint4 gtPre[2] = {};
    if constexpr (!NOGATE) {
      const size_t qStrideE = qgPack ? (size_t)(3 * W / 2) : (size_t)(4 * W);
      const size_t gOffE = qgPack ? (size_t)(W / 2) : (size_t)(3 * W);
#pragma unroll
      for (int ui = 0; ui < 2; ++ui) {
        const int u = lane + ui * 32;
        const int r = u / 4, e = (u % 4) * 8, i = q0 + warp * 32 + mt * 16 + r;
        if (i < n) gtPre[ui] = *reinterpret_cast<const uint4*>(qkvg + (rl * (size_t)n + i) * qStrideE + h * D + gOffE + e);
      }
    }
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      const int e = et * 8 + tig * 2;
      *reinterpret_cast<float2*>(Es + g * ES + e * 4) = make_float2(o[mt][et][0] / l0, o[mt][et][1] / l0);
      *reinterpret_cast<float2*>(Es + (g + 8) * ES + e * 4) = make_float2(o[mt][et][2] / l1, o[mt][et][3] / l1);
    }
    __syncwarp();
#pragma unroll
    for (int u = lane; u < 64; u += 32) {
      const int r = u / 4, e = (u % 4) * 8, i = q0 + warp * 32 + mt * 16 + r;
      if (i >= n) continue;
      const float4* v = reinterpret_cast<const float4*>(Es + r * ES + e * 4);
      const float4 v0 = v[0], v1 = v[1];
      if constexpr (NOGATE) {
        auto pk = [](float x, float y) -> uint32_t { half2 z = __floats2half2_rn(x, y); return *reinterpret_cast<uint32_t*>(&z); };
        *reinterpret_cast<uint4*>(out + (rl * (size_t)n + i) * (size_t)W + h * D + e) =
          make_uint4(pk(v0.x, v0.y), pk(v0.z, v0.w), pk(v1.x, v1.y), pk(v1.z, v1.w));
      } else {
        const uint4 gt = (u == lane) ? gtPre[0] : gtPre[1];
        auto gated = [](float x, float y, uint32_t f) -> uint32_t {
          float2 a = __half22float2(*reinterpret_cast<const half2*>(&f));
          half2 z = __floats2half2_rn(x / (1.f + __expf(-a.x)), y / (1.f + __expf(-a.y)));
          return *reinterpret_cast<uint32_t*>(&z);
        };
        *reinterpret_cast<uint4*>(out + (rl * (size_t)n + i) * (size_t)W + h * D + e) =
          make_uint4(gated(v0.x, v0.y, gt.x), gated(v0.z, v0.w, gt.y), gated(v1.x, v1.y, gt.z), gated(v1.z, v1.w, gt.w));
      }
    }
    __syncwarp();
  }
#else
  (void)qkvg; (void)K8; (void)Vt8; (void)bias; (void)biasStride; (void)out;
  (void)n; (void)NK; (void)heads; (void)rows; (void)sw; (void)qgPack;
#endif
}

static bool prepKernelRR4(const void* fn, size_t maxSmem) {
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, fn) != cudaSuccess ||
      a.binaryVersion != 120 || a.ptxVersion < 120 || a.numRegs <= 4 ||
      (size_t)a.sharedSizeBytes + SMEM_RR4 > maxSmem) {
    (void)cudaGetLastError();
    return false;
  }
  if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_RR4) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

bool readyRR4() {
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
  int dev = 0, maj = 0, min = 0, maxSmem = 0;
  if (cudaGetDevice(&dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&maxSmem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (maj != 12 || min != 0 || (size_t)maxSmem < SMEM_RR4) return false;
  return prepKernelRR4((const void*)flash8L128RR4Sm12K<false, true,  true>,  (size_t)maxSmem) &&
         prepKernelRR4((const void*)flash8L128RR4Sm12K<true,  true,  true>,  (size_t)maxSmem) &&
         prepKernelRR4((const void*)flash8L128RR4Sm12K<false, false, true>,  (size_t)maxSmem) &&
         prepKernelRR4((const void*)flash8L128RR4Sm12K<true,  false, true>,  (size_t)maxSmem) &&
         prepKernelRR4((const void*)flash8L128RR4Sm12K<false, false, false>, (size_t)maxSmem) &&
         prepKernelRR4((const void*)flash8L128RR4Sm12K<true,  false, false>, (size_t)maxSmem);
#else
  return false;
#endif
}

template <bool SPEC, bool LINES, bool NOGATE>
static void launchImplRR4(const half* qkvg, const uint8_t* K8, const uint8_t* Vt8, const half* bias,
                          int biasStride, half* out, int n, int NK, int heads, size_t rows, int sw,
                          bool qgPack, cudaStream_t stream) {
  if (n <= 0 || rows == 0 || heads <= 0 || heads > 65535) return;
  const int W = heads * 32;
  const size_t per = (size_t)(65535 / heads) * RR4;
  for (size_t at = 0; at < rows; at += per) {
    const size_t r = std::min(per, rows - at);
    dim3 grid((unsigned)((n + BQ - 1) / BQ), (unsigned)((r + RR4 - 1) / RR4 * heads));
    const half* qAt = LINES
        ? reinterpret_cast<const half*>(reinterpret_cast<const uint8_t*>(qkvg) + at * (size_t)n * (size_t)W)
        : (qkvg + at * (size_t)n * (size_t)(qgPack ? (3 * W / 2) : (4 * W)));
    const uint8_t* kAt = LINES ? (K8 + at * (size_t)W * (size_t)NK) : (K8 + at * (size_t)n * (size_t)W);
    const uint8_t* vAt = Vt8 + at * (size_t)W * (size_t)NK;
    half* oAt = out + at * (size_t)n * (size_t)W;
    flash8L128RR4Sm12K<SPEC, LINES, NOGATE><<<grid, 32 * WARPS * RR4, SMEM_RR4, stream>>>(
        qAt, kAt, vAt, bias, biasStride, oAt, n, NK, heads, r, sw, qgPack);
  }
}

void launchLinesRR4(bool spec, const half* q, const uint8_t* K8, const uint8_t* Vt8, const half* bias,
                    int biasStride, half* out, int n, int NK, int heads, size_t rows, int sw,
                    cudaStream_t stream) {
  if (spec) launchImplRR4<true,  true, true>(q, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, sw, false, stream);
  else      launchImplRR4<false, true, true>(q, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, sw, false, stream);
}

void launchGridRR4(bool spec, bool nogate, const half* qkvg, const uint8_t* K8, const uint8_t* Vt8,
                   const half* bias, int biasStride, half* out, int n, int NK, int heads, size_t rows,
                   int sw, bool qgPack, cudaStream_t stream) {
  if (nogate) {
    if (spec) launchImplRR4<true,  false, true>(qkvg, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, sw, qgPack, stream);
    else      launchImplRR4<false, false, true>(qkvg, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, sw, qgPack, stream);
  } else {
    if (spec) launchImplRR4<true,  false, false>(qkvg, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, sw, qgPack, stream);
    else      launchImplRR4<false, false, false>(qkvg, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, sw, qgPack, stream);
  }
}
#endif

#if LF_F8L128_SM12 && LF_F8L128_RR6_SM12
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200 && \
    defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
#define F8L128_RR6_DEV 1
#else
#define F8L128_RR6_DEV 0
#endif

template <bool SPEC, bool LINES, bool NOGATE>
__global__ void __launch_bounds__(WARPS6 * RR6 * 32, 1)
flash8L128RR6Sm12K(const half* __restrict__ qkvg, const uint8_t* __restrict__ K8, const uint8_t* __restrict__ Vt8,
                   const half* __restrict__ bias, int biasStride, half* __restrict__ out, int n, int NK,
                   int heads, size_t rows, int sw, bool qgPack) {
#if F8L128_RR6_DEV
  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t sb = su(smem);
  const int tid = (int)threadIdx.x;
  const int rg = tid >> 6, tr = tid & 63;
  const int warp = tr >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;

  auto decodeBlock = [&](int& hOut, size_t& rlOut, bool& liveOut, int& q0Out) {
    const size_t perHead = (rows + RR6 - 1) / RR6;
    unsigned b = blockIdx.y, qt = blockIdx.x;
    if constexpr (!SPEC) b = (blockIdx.y % (unsigned)heads) * (unsigned)perHead + blockIdx.y / (unsigned)heads;
    if (sw > 0) {
      const unsigned nq = gridDim.x, ph = (unsigned)perHead, L = blockIdx.y * nq + blockIdx.x, phb = ph * nq;
      const unsigned r = L % phb, group = r / (sw * nq), within = r % (sw * nq), left = ph - group * sw;
      const unsigned gsz = left < (unsigned)sw ? left : (unsigned)sw;
      b = (L / phb) * ph + group * sw + within % gsz; qt = within / gsz;
    }
    hOut = (int)(b / (unsigned)perHead);
    rlOut = (size_t)(b % (unsigned)perHead) * RR6 + rg;
    liveOut = rlOut < rows;
    if (!liveOut) rlOut = rows - 1;
    q0Out = (int)qt * BQ;
  };

  size_t kOffG, vOffG, bOffG;
  uint32_t qa[MT6][4];
  uint32_t flags;
  {
    int h, q0; size_t rl; bool live;
    decodeBlock(h, rl, live, q0);
    const int W = heads * D;
    const int hKr0 = tr >> 1, hKc = tr & 1;
    const int hVr0 = tr >> 2, hVc = tr & 3;
    const int hQi0 = tid >> 3, hBc = (tid & 7) * 8;
    if constexpr (LINES) {
      (void)qgPack;
      const size_t baseKV = ((rl * heads + h) * (size_t)D) * (size_t)NK;
      kOffG = baseKV + (size_t)hKr0 * D + hKc * 16;
      vOffG = baseKV + (size_t)hVr0 * BK + hVc * 16;
    } else {
      kOffG = (rl * (size_t)n + (size_t)hKr0) * (size_t)W + (size_t)(h * D + hKc * 16);
      vOffG = ((rl * heads + h) * (size_t)D + (size_t)hVr0) * (size_t)NK + (size_t)(hVc * 16);
    }
    bOffG = ((size_t)h * (size_t)n + (size_t)(q0 + hQi0)) * (size_t)biasStride + (size_t)hBc;
    const int bLive = n - (q0 + hQi0);
    flags = (uint32_t)(0 < bLive) | ((uint32_t)(48 < bLive) << 1) |
            ((uint32_t)(tid < 256 && 96 < bLive) << 2) | ((uint32_t)((q0 + warp * 64) < n) << 3);

    if constexpr (LINES) {
      const uint8_t* qb = reinterpret_cast<const uint8_t*>(qkvg) + (rl * (size_t)n) * (size_t)W + h * D;
#pragma unroll
      for (int mt = 0; mt < MT6; ++mt) {
        const int i0 = q0 + warp * 64 + mt * 16 + g, i1 = i0 + 8;
        qa[mt][0] = i0 < n ? *reinterpret_cast<const uint32_t*>(qb + (size_t)i0 * W + 4 * tig) : 0u;
        qa[mt][1] = i1 < n ? *reinterpret_cast<const uint32_t*>(qb + (size_t)i1 * W + 4 * tig) : 0u;
        qa[mt][2] = i0 < n ? *reinterpret_cast<const uint32_t*>(qb + (size_t)i0 * W + 16 + 4 * tig) : 0u;
        qa[mt][3] = i1 < n ? *reinterpret_cast<const uint32_t*>(qb + (size_t)i1 * W + 16 + 4 * tig) : 0u;
      }
    } else {
      const size_t qStrideH = qgPack ? (size_t)(3 * W / 2) : (size_t)(4 * W);
      const half* qb = qkvg + (rl * (size_t)n) * qStrideH;
#pragma unroll
      for (int mt = 0; mt < MT6; ++mt) {
        const int i0 = q0 + warp * 64 + mt * 16 + g, i1 = i0 + 8;
        qa[mt][0] = i0 < n ? *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(qb + (size_t)i0 * qStrideH) + h * D + 4 * tig) : 0u;
        qa[mt][1] = i1 < n ? *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(qb + (size_t)i1 * qStrideH) + h * D + 4 * tig) : 0u;
        qa[mt][2] = i0 < n ? *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(qb + (size_t)i0 * qStrideH) + h * D + 16 + 4 * tig) : 0u;
        qa[mt][3] = i1 < n ? *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(qb + (size_t)i1 * qStrideH) + h * D + 16 + 4 * tig) : 0u;
      }
    }
  }

  auto issueFull = [&](uint32_t soff) {
    const int hKr0 = tr >> 1, hKc = tr & 1, hVr0 = tr >> 2, hVc = tr & 3;
    const int hQi0 = tid >> 3, hC8 = tid & 7;
    const uint32_t kBase = sb + soff + (uint32_t)((size_t)rg * (KT + VT));
    const uint32_t vBase = kBase + KT;
    const uint32_t bDst0 = sb + soff + (uint32_t)((size_t)RR6 * (KT + VT) + (size_t)bSwz64(hQi0, hC8) * 2);
    const size_t kHalf = LINES ? (size_t)(32 * D) : (size_t)32 * (size_t)(heads * D);
    const size_t vHalf = LINES ? (size_t)(16 * BK) : (size_t)16 * (size_t)NK;
    const size_t bStep48 = (size_t)48 * (size_t)biasStride;
    cp16A(kBase + kOff(hKr0, hKc),      K8 + kOffG);
    cp16A(kBase + kOff(hKr0 + 32, hKc), K8 + kOffG + kHalf);
    cp16A(vBase + vOff(hVr0, hVc),      Vt8 + vOffG);
    cp16A(vBase + vOff(hVr0 + 16, hVc), Vt8 + vOffG + vHalf);
    const bool ok0 = (flags & 1u) != 0u;
    const bool ok1 = (flags & 2u) != 0u;
    cp16(bDst0, ok0 ? (bias + bOffG) : bias, ok0);
    cp16(bDst0 + (uint32_t)(48 * LDB * 2), ok1 ? (bias + bOffG + bStep48) : bias, ok1);
    if (tid < 256) {
      const bool ok2 = (flags & 4u) != 0u;
      cp16(bDst0 + (uint32_t)(96 * LDB * 2), ok2 ? (bias + bOffG + 2 * bStep48) : bias, ok2);
    }
    cpCommit();
    kOffG += LINES ? (size_t)(BK * D) : (size_t)BK * (size_t)(heads * D);
    vOffG += LINES ? (size_t)(BK * D) : (size_t)BK;
    bOffG += BK;
  };
  auto issueLast = [&](int j0, uint32_t soff) {
    const int hKr0 = tr >> 1, hKc = tr & 1, hVr0 = tr >> 2, hVc = tr & 3;
    const int hQi0 = tid >> 3, hC8 = tid & 7, hBc = hC8 * 8;
    const uint32_t kBase = sb + soff + (uint32_t)((size_t)rg * (KT + VT));
    const uint32_t vBase = kBase + KT;
    const uint32_t bDst0 = sb + soff + (uint32_t)((size_t)RR6 * (KT + VT) + (size_t)bSwz64(hQi0, hC8) * 2);
    const size_t kHalf = LINES ? (size_t)(32 * D) : (size_t)32 * (size_t)(heads * D);
    const size_t vHalf = LINES ? (size_t)(16 * BK) : (size_t)16 * (size_t)NK;
    const size_t bStep48 = (size_t)48 * (size_t)biasStride;
    const bool kOk0 = (j0 + hKr0) < n;
    const bool kOk1 = (j0 + hKr0 + 32) < n;
    const bool bOk  = (j0 + hBc) < n;
    cp16(kBase + kOff(hKr0, hKc),      kOk0 ? (K8 + kOffG) : K8, kOk0);
    cp16(kBase + kOff(hKr0 + 32, hKc), kOk1 ? (K8 + kOffG + kHalf) : K8, kOk1);
    cp16A(vBase + vOff(hVr0, hVc),      Vt8 + vOffG);
    cp16A(vBase + vOff(hVr0 + 16, hVc), Vt8 + vOffG + vHalf);
    const bool ok0 = bOk && ((flags & 1u) != 0u);
    const bool ok1 = bOk && ((flags & 2u) != 0u);
    cp16(bDst0, ok0 ? (bias + bOffG) : bias, ok0);
    cp16(bDst0 + (uint32_t)(48 * LDB * 2), ok1 ? (bias + bOffG + bStep48) : bias, ok1);
    if (tid < 256) {
      const bool ok2 = bOk && ((flags & 4u) != 0u);
      cp16(bDst0 + (uint32_t)(96 * LDB * 2), ok2 ? (bias + bOffG + 2 * bStep48) : bias, ok2);
    }
    cpCommit();
  };

  const int tiles = (n + BK - 1) / BK;
  if (tiles > 1) issueFull(0u); else issueLast(0, 0u);

  float o[MT6][4][4] = {}, lsum[MT6][2] = {};
  uint32_t mxH[MT6] = {0xFC00FC00u, 0xFC00FC00u, 0xFC00FC00u, 0xFC00FC00u};


  auto runTile = [&](int tile, uint32_t soff, uint32_t nxtSoff, auto isLastTag) {
    constexpr bool LAST = decltype(isLastTag)::value;
    cpWait<0>();
    __syncthreads();
    if constexpr (!LAST) {
      if (tile + 2 < tiles) issueFull(nxtSoff);
      else                  issueLast((tile + 1) * BK, nxtSoff);
    }
    if ((flags & 8u) != 0u) {
      uint32_t tidL;
      asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tidL));
      const int lnL = (int)(tidL & 31u), rgL = (int)(tidL >> 6), wpL = (int)((tidL >> 5) & 1u);
      const int qm = lnL >> 3, l7 = lnL & 7, tigL = lnL & 3;
      const int bRowL = l7 + ((lnL >> 3) & 1) * 8, bCAdd = lnL >> 4;
      const uint32_t bRowBase = sb + soff + (uint32_t)((size_t)RR6 * (KT + VT) + (size_t)((wpL * 64 + bRowL) * LDB) * 2);
      const uint32_t kLdBase  = sb + soff + (uint32_t)((size_t)rgL * (KT + VT) + kOff((qm >> 1) * 8 + l7, qm & 1));
      const uint32_t vLdBase0 = sb + soff + (uint32_t)((size_t)rgL * (KT + VT) + KT + vOff((qm >> 1) * 8 + l7, qm & 1));
      const uint32_t vLdBase1 = sb + soff + (uint32_t)((size_t)rgL * (KT + VT) + KT + vOff((qm >> 1) * 8 + l7, 2 + (qm & 1)));

      // Process 1 mt tile at a time (sh[8][2] = 16 regs) -> 0 B stack / 0 B spills across all 6 forms!
#pragma unroll
      for (int mt = 0; mt < MT6; ++mt) {
        if (mt > 0) asm volatile("" ::: "memory");
        uint32_t sh[8][2];
        const uint32_t rOff = bRowBase + (uint32_t)(mt * 16 * LDB * 2);
        if constexpr (!LAST) {
#pragma unroll
          for (int nt = 0; nt < 8; nt += 2) {
            uint32_t r4[4], kb[4];
            ldsm4u(r4, rOff + (uint32_t)((((nt + bCAdd) ^ l7) * 8) * 2));
            ldsm4u(kb, kLdBase + (uint32_t)(nt * 8 * D));
            sh[nt][0] = r4[0]; sh[nt][1] = r4[1]; sh[nt + 1][0] = r4[2]; sh[nt + 1][1] = r4[3];
            mma8h(sh[nt],     qa[mt], kb[0], kb[1]);
            mma8h(sh[nt + 1], qa[mt], kb[2], kb[3]);
          }
        } else {
          const int liveK = n - tile * BK;
#pragma unroll
          for (int nt = 0; nt < 8; nt += 2) {
            if (nt * 8 >= liveK) { sh[nt][0] = sh[nt][1] = sh[nt + 1][0] = sh[nt + 1][1] = 0xFC00FC00u; continue; }
            uint32_t r4[4], kb[4];
            ldsm4u(r4, rOff + (uint32_t)((((nt + bCAdd) ^ l7) * 8) * 2));
            ldsm4u(kb, kLdBase + (uint32_t)(nt * 8 * D));
            sh[nt][0] = r4[0]; sh[nt][1] = r4[1]; sh[nt + 1][0] = r4[2]; sh[nt + 1][1] = r4[3];
            mma8h(sh[nt], qa[mt], kb[0], kb[1]);
            if ((nt + 1) * 8 < liveK) mma8h(sh[nt + 1], qa[mt], kb[2], kb[3]);
          }
#pragma unroll
          for (int nt = 0; nt < 8; ++nt) {
            const int jg = nt * 8 + tigL * 2;
            if (jg >= liveK) { sh[nt][0] = (sh[nt][0] & 0xFFFF0000u) | 0xFC00u; sh[nt][1] = (sh[nt][1] & 0xFFFF0000u) | 0xFC00u; }
            if (jg + 1 >= liveK) { sh[nt][0] = (sh[nt][0] & 0xFFFFu) | 0xFC000000u; sh[nt][1] = (sh[nt][1] & 0xFFFFu) | 0xFC000000u; }
          }
        }

        __half2 x0 = asH2(sh[0][0]), x1 = asH2(sh[0][1]);
#pragma unroll
        for (int nt = 1; nt < 8; ++nt) { x0 = __hmax2(x0, asH2(sh[nt][0])); x1 = __hmax2(x1, asH2(sh[nt][1])); }
        uint32_t bm = asU32(__hmax2(asH2(__byte_perm(asU32(x0), asU32(x1), 0x5410u)),
                                    asH2(__byte_perm(asU32(x0), asU32(x1), 0x7632u))));
        uint32_t thr = mxH[mt];
        if constexpr (SPEC) {
          const float2 mf0 = __half22float2(asH2(thr));
          thr = asU32(__halves2half2(__float2half_rd(mf0.x + 0.5f), __float2half_rd(mf0.y + 0.5f)));
        }
        const bool over = (tile == 0) || (asU32(__hgt2(asH2(bm), asH2(thr))) != 0u);
        if (__any_sync(~0u, over)) {
          bm = asU32(__hmax2(asH2(bm), asH2(__shfl_xor_sync(~0u, bm, 1))));
          bm = asU32(__hmax2(asH2(bm), asH2(__shfl_xor_sync(~0u, bm, 2))));
          const uint32_t nm = asU32(__hmax2(asH2(mxH[mt]), asH2(bm)));
          const float2 mf = __half22float2(asH2(mxH[mt])), nf = __half22float2(asH2(nm));
          const float c0 = exp2f(mf.x - nf.x), c1 = exp2f(mf.y - nf.y);
          mxH[mt] = nm;
#pragma unroll
          for (int et = 0; et < 4; ++et) { o[mt][et][0] *= c0; o[mt][et][1] *= c0; o[mt][et][2] *= c1; o[mt][et][3] *= c1; }
          lsum[mt][0] *= c0; lsum[mt][1] *= c1;

        }

        const uint32_t hnPair = asU32(__hsub2(asH2(mxH[mt]), asH2(0x48004800u)));
        const __half2 hn0 = asH2(__byte_perm(hnPair, hnPair, 0x1010u));
        const __half2 hn1 = asH2(__byte_perm(hnPair, hnPair, 0x3232u));
#pragma unroll
        for (int t = 0; t < 2; ++t) {
          if constexpr (LAST) { if (t * 32 >= (n - tile * BK)) continue; }
          uint32_t pa[4];
          if constexpr (!LAST) {
            auto ex = [&](int nt, int hr) -> uint32_t {
              return ex2h2(asU32(__hsub2(asH2(sh[nt][hr]), hr ? hn1 : hn0)));
            };
            pa[0] = e4m3x4(ex(4 * t, 0),     ex(4 * t + 1, 0));
            pa[1] = e4m3x4(ex(4 * t, 1),     ex(4 * t + 1, 1));
            pa[2] = e4m3x4(ex(4 * t + 2, 0), ex(4 * t + 3, 0));
            pa[3] = e4m3x4(ex(4 * t + 2, 1), ex(4 * t + 3, 1));
          } else {
            const int liveK = n - tile * BK;
            auto e = [&](int nt, int hr) -> uint32_t {
              if (nt * 8 >= liveK) return 0u;
              return e4m3x2(ex2h2(asU32(__hsub2(asH2(sh[nt][hr]), hr ? hn1 : hn0))));
            };
            pa[0] = e(4 * t, 0) | (e(4 * t + 1, 0) << 16);
            pa[1] = e(4 * t, 1) | (e(4 * t + 1, 1) << 16);
            pa[2] = e(4 * t + 2, 0) | (e(4 * t + 3, 0) << 16);
            pa[3] = e(4 * t + 2, 1) | (e(4 * t + 3, 1) << 16);
          }
          mma8f_lsum(lsum[mt][0], lsum[mt][1], pa, 0x38383838u, 0x38383838u);
          const uint32_t Vbase = (t == 0 ? vLdBase0 : vLdBase1);
#pragma unroll
          for (int et = 0; et < 4; et += 2) {
            uint32_t v1[4];
            ldsm4u(v1, Vbase + (uint32_t)(et * 8 * BK));
            mma8f(o[mt][et],     pa, v1[0], v1[1]);
            mma8f(o[mt][et + 1], pa, v1[2], v1[3]);
          }
        }
        asm volatile("" : "+f"(lsum[mt][0]), "+f"(o[mt][0][0]), "+f"(o[mt][3][3]) :: "memory");
      }
    }
  };

  constexpr uint32_t S0 = 0u, S1 = (uint32_t)STAGE_RR6;
  for (int tile = 0; tile < tiles - 1; ++tile) {
    runTile(tile, (tile & 1) ? S1 : S0, (tile & 1) ? S0 : S1, std::false_type{});
  }
  runTile(tiles - 1, ((tiles - 1) & 1) ? S1 : S0, 0u, std::true_type{});

  __syncthreads();
  int h, q0; size_t rl; bool live;
  decodeBlock(h, rl, live, q0);
  if ((flags & 8u) == 0u || !live) return;
  const int W = heads * D;
  constexpr int ES = D * 4 + 32, EW = 16 * ES;
  uint8_t* Es = smem + (size_t)(tid >> 5) * EW;
#pragma unroll
  for (int mt = 0; mt < MT6; ++mt) {
    const float l0 = lsum[mt][0], l1 = lsum[mt][1];
    uint4 gtPre[2] = {};
    if constexpr (!NOGATE) {
      const size_t qStrideE = qgPack ? (size_t)(3 * W / 2) : (size_t)(4 * W);
      const size_t gOffE = qgPack ? (size_t)(W / 2) : (size_t)(3 * W);
#pragma unroll
      for (int ui = 0; ui < 2; ++ui) {
        const int u = lane + ui * 32;
        const int r = u / 4, e = (u % 4) * 8, i = q0 + warp * 64 + mt * 16 + r;
        if (i < n) gtPre[ui] = *reinterpret_cast<const uint4*>(qkvg + (rl * (size_t)n + i) * qStrideE + h * D + gOffE + e);
      }
    }
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      const int e = et * 8 + tig * 2;
      *reinterpret_cast<float2*>(Es + g * ES + e * 4) = make_float2(o[mt][et][0] / l0, o[mt][et][1] / l0);
      *reinterpret_cast<float2*>(Es + (g + 8) * ES + e * 4) = make_float2(o[mt][et][2] / l1, o[mt][et][3] / l1);
    }
    __syncwarp();
#pragma unroll
    for (int u = lane; u < 64; u += 32) {
      const int r = u / 4, e = (u % 4) * 8, i = q0 + warp * 64 + mt * 16 + r;
      if (i >= n) continue;
      const float4* v = reinterpret_cast<const float4*>(Es + r * ES + e * 4);
      const float4 v0 = v[0], v1 = v[1];
      if constexpr (NOGATE) {
        auto pk = [](float x, float y) -> uint32_t { half2 z = __floats2half2_rn(x, y); return *reinterpret_cast<const uint32_t*>(&z); };
        *reinterpret_cast<uint4*>(out + (rl * (size_t)n + i) * (size_t)W + h * D + e) =
          make_uint4(pk(v0.x, v0.y), pk(v0.z, v0.w), pk(v1.x, v1.y), pk(v1.z, v1.w));
      } else {
        const uint4 gt = (u == lane) ? gtPre[0] : gtPre[1];
        auto gated = [](float x, float y, uint32_t f) -> uint32_t {
          float2 a = __half22float2(*reinterpret_cast<const half2*>(&f));
          half2 z = __floats2half2_rn(x / (1.f + __expf(-a.x)), y / (1.f + __expf(-a.y)));
          return *reinterpret_cast<const uint32_t*>(&z);
        };
        *reinterpret_cast<uint4*>(out + (rl * (size_t)n + i) * (size_t)W + h * D + e) =
          make_uint4(gated(v0.x, v0.y, gt.x), gated(v0.z, v0.w, gt.y), gated(v1.x, v1.y, gt.z), gated(v1.z, v1.w, gt.w));
      }
    }
    __syncwarp();
  }
#else
  (void)qkvg; (void)K8; (void)Vt8; (void)bias; (void)biasStride; (void)out;
  (void)n; (void)NK; (void)heads; (void)rows; (void)sw; (void)qgPack;
#endif
}

static bool prepKernelRR6(const void* fn, size_t maxSmem) {
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, fn) != cudaSuccess ||
      a.binaryVersion != 120 || a.ptxVersion != 120 || a.numRegs <= 4 ||
      (size_t)a.sharedSizeBytes + SMEM_RR6 > maxSmem) {
    (void)cudaGetLastError();
    return false;
  }
  if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_RR6) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

bool readyRR6() {
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  const bool swapped = (cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess);
  if (!swapped) (void)cudaGetLastError();
  int dev = 0, maj = 0, min = 0, maxSmem = 0, sms = 0;
  bool ok = false;
  if (cudaGetDevice(&dev) == cudaSuccess &&
      cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
      cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
      cudaDeviceGetAttribute(&maxSmem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess &&
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
      maj == 12 && min == 0 && maxSmem >= (int)SMEM_RR6 &&
      (LF_F8L128_RR6_SM12 != 2 || sms == 170 || sms == 188)) {
    const size_t limit = (size_t)maxSmem;
    ok = prepKernelRR6((const void*)flash8L128RR6Sm12K<false, true,  true>,  limit) &&
         prepKernelRR6((const void*)flash8L128RR6Sm12K<true,  true,  true>,  limit) &&
         prepKernelRR6((const void*)flash8L128RR6Sm12K<false, false, true>,  limit) &&
         prepKernelRR6((const void*)flash8L128RR6Sm12K<true,  false, true>,  limit) &&
         prepKernelRR6((const void*)flash8L128RR6Sm12K<false, false, false>, limit) &&
         prepKernelRR6((const void*)flash8L128RR6Sm12K<true,  false, false>, limit);
  } else {
    (void)cudaGetLastError();
  }
  if (swapped) {
    if (cudaThreadExchangeStreamCaptureMode(&mode) != cudaSuccess) (void)cudaGetLastError();
  }
  return ok;
}

template <bool SPEC, bool LINES, bool NOGATE>
static void launchImplRR6(const half* qkvg, const uint8_t* K8, const uint8_t* Vt8, const half* bias,
                          int biasStride, half* out, int n, int NK, int heads, size_t rows, int sw,
                          bool qgPack, cudaStream_t stream) {
  const int W = heads * 32;
  const size_t per = (size_t)(65535 / heads) * RR6;
  for (size_t at = 0; at < rows; at += per) {
    const size_t r = std::min(per, rows - at);
    dim3 grid((unsigned)((n + BQ - 1) / BQ), (unsigned)((r + RR6 - 1) / RR6 * heads));
    const half* qAt = LINES
        ? reinterpret_cast<const half*>(reinterpret_cast<const uint8_t*>(qkvg) + at * (size_t)n * (size_t)W)
        : (qkvg + at * (size_t)n * (size_t)(qgPack ? (3 * W / 2) : (4 * W)));
    const uint8_t* kAt = LINES ? (K8 + at * (size_t)W * (size_t)NK) : (K8 + at * (size_t)n * (size_t)W);
    const uint8_t* vAt = Vt8 + at * (size_t)W * (size_t)NK;
    half* oAt = out + at * (size_t)n * (size_t)W;
    flash8L128RR6Sm12K<SPEC, LINES, NOGATE><<<grid, 32 * WARPS6 * RR6, SMEM_RR6, stream>>>(
        qAt, kAt, vAt, bias, biasStride, oAt, n, NK, heads, r, sw, qgPack);
  }
}

void launchLinesRR6(bool spec, const half* q, const uint8_t* K8, const uint8_t* Vt8, const half* bias,
                    int biasStride, half* out, int n, int NK, int heads, size_t rows, int sw,
                    cudaStream_t stream) {
  if (spec) launchImplRR6<true,  true, true>(q, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, sw, false, stream);
  else      launchImplRR6<false, true, true>(q, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, sw, false, stream);
}

void launchGridRR6(bool spec, bool nogate, const half* qkvg, const uint8_t* K8, const uint8_t* Vt8,
                   const half* bias, int biasStride, half* out, int n, int NK, int heads, size_t rows,
                   int sw, bool qgPack, cudaStream_t stream) {
  if (nogate) {
    if (spec) launchImplRR6<true,  false, true>(qkvg, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, sw, qgPack, stream);
    else      launchImplRR6<false, false, true>(qkvg, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, sw, qgPack, stream);
  } else {
    if (spec) launchImplRR6<true,  false, false>(qkvg, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, sw, qgPack, stream);
    else      launchImplRR6<false, false, false>(qkvg, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, sw, qgPack, stream);
  }
}
#endif

}  // namespace f8l128
#endif
