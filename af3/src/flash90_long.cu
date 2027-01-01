#include <cuda_fp16.h>
#include <cstdint>
static __device__ __forceinline__ __half2 asH2(uint32_t u) { return *reinterpret_cast<const __half2*>(&u); }
static __device__ __forceinline__ uint32_t asU32(__half2 h) { return *reinterpret_cast<const uint32_t*>(&h); }
static __device__ __forceinline__ uint32_t pack2(float a, float b) {
  uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(b), "f"(a)); return r;
}
static __device__ __forceinline__ uint32_t ex2h2(uint32_t x) {
  uint32_t r; asm("ex2.approx.f16x2 %0, %1;\n" : "=r"(r) : "r"(x)); return r;
}
static __device__ __forceinline__ void ldsm4x(uint32_t (&d)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a));
}
// Separate translation unit for long-sequence (n > 640) Hopper triangle attention kernels:
//   - streamRows16 (1Q / 2Q rolled 0-spill, NST=3/4, ROW_HEADS=true/false, PEAKS=true)
//   - streamRows8  (1Q / 2Q, PREFIX=0/16/20, ROW_HEADS=true/false)
//   - balancedQueries / longBias (769..896 including H100A 9fc9478c E8 + 966e2dd1 half WRAP13)
//   - keepKV (705..768 half, 961..1024 E8)
#include "flash90_kern.cuh"
#include "flash90_long.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace fl90 {

template <bool H> struct PvAcc { float o[16]; float l[4]; };
template <> struct PvAcc<true> { uint32_t o[8]; uint32_t l[2]; };

#if LF_FL90
// Full-rate (756 TFLOPS) FP16-accumulating P * [V | 1] WGMMA (m64n40k16.f16.f16.f16).
FL90_DEVI void mmaOL_H(uint32_t (&l)[2], uint32_t (&d)[8], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f16.f16.f16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9}, {%10,%11,%12,%13}, %14, 1, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
                 "+r"(l[0]), "+r"(l[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
#endif

template <class K>
static void setSmemOnce(K kernel, bool& ready, size_t bytes) {
  if (!ready) {
    cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes);
    if (e != cudaSuccess) { fprintf(stderr, "flash90_long smem %zu failed: %s\n", bytes, cudaGetErrorString(e)); exit(1); }
    ready = true;
  }
}

#ifndef LF_FLASH90_LONG_RCP
#define LF_FLASH90_LONG_RCP 1
#endif
// Opt-in 4x2 fallback unification: collapses FP32 overflow fallbacks (64->4) while leaving all 16 active HACC_PV=true forms bit-identical (80->20 forms, default 0).
#ifndef LF_FL90_4X2_UNIFIED
#define LF_FL90_4X2_UNIFIED 0
#endif

#if LF_FLASH90_LONG_RCP
// Host-precomputed unsigned reciprocals for division-free itemAt in 4x2 / 4x3 streaming kernels
// (WARP 560f103a / DANIAL #1213, TU-local __grid_constant__ to avoid touching shared fl90::Params).
// For d >= 1 and inv = 0xffffffffu / d: floor(x / d) == __umulhi(x + 1u, inv) whenever x < 0xffffffffu and (x + 1) * d <= 2^32.
struct ItemDiv4x {
  uint32_t invG = 0, invQ = 0, invH = 0, invRg = 0;
  uint8_t rotMode = 0;
};

static inline int gcdInt4x(int a, int b) {
  while (b) { int t = a % b; a = b; b = t; }
  return a;
}

static inline bool buildItemDiv4x(const Params& p, int sms, int qtp, int rotMode, bool is4x3, ItemDiv4x& d) {
  d = ItemDiv4x{};
  const int G = std::min(p.items, sms);
  const int rg4 = (p.rows + 3) / 4;
  d.rotMode = (uint8_t)rotMode;
  d.invG  = (G > 0)       ? (0xffffffffu / (uint32_t)G)       : 0u;
  d.invQ  = (qtp > 0)     ? (0xffffffffu / (uint32_t)qtp)     : 0u;
  d.invH  = (p.heads > 0) ? (0xffffffffu / (uint32_t)p.heads) : 0u;
  d.invRg = (rg4 > 0)     ? (0xffffffffu / (uint32_t)rg4)     : 0u;
  if (p.items > 0) {
    const uint64_t uG = (uint64_t)std::max(G, 1);
    const uint64_t fullWaves = (uint64_t)p.items / uG;
    const uint64_t maxMul = is4x3 ? 5ull : 3ull;
    const uint64_t maxT = uG + maxMul * (fullWaves + 3ull);
    const uint64_t uQ = (uint64_t)std::max(qtp, 1);
    const uint64_t maxGrp = ((uint64_t)(p.items - 1) / uQ) + 1ull;
    if ((uint64_t)p.items + 4ull * uG > 0x7fffffffull ||
        uG * (maxT + 1ull) > 0xffffffffull ||
        (uint64_t)p.items * uQ > 0xffffffffull ||
        maxGrp * (uint64_t)std::max(p.heads, 1) > 0xffffffffull ||
        maxGrp * (uint64_t)std::max(rg4, 1) > 0xffffffffull) {
      fprintf(stderr, "flash90_long: buildItemDiv4x domain overflow (items=%d G=%d rows=%d heads=%d qtp=%d)\n",
              p.items, G, p.rows, p.heads, qtp);
      return false;
    }
  }
  return true;
}

template <class K>
static void launchPdlDiv(K kernel, dim3 grid, dim3 block, size_t smem, const Params& p, const ItemDiv4x& d,
                         cudaStream_t stream, bool usePdl) {
  if (usePdl) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid; cfg.blockDim = block; cfg.dynamicSmemBytes = smem; cfg.stream = stream;
    cudaLaunchAttribute a[1]{};
    a[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    a[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = a; cfg.numAttrs = 1;
    cudaError_t e = cudaLaunchKernelEx(&cfg, kernel, p, d);
    if (e != cudaSuccess) { fprintf(stderr, "flash90_long pdl launch failed: %s\n", cudaGetErrorString(e)); exit(1); }
  } else {
    kernel<<<grid, block, smem, stream>>>(p, d);
  }
}
#endif

template <class K>
static void launchPdl(K kernel, dim3 grid, dim3 block, size_t smem, const Params& p, cudaStream_t stream, bool usePdl) {
  if (usePdl) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid; cfg.blockDim = block; cfg.dynamicSmemBytes = smem; cfg.stream = stream;
    cudaLaunchAttribute a[1]{};
    a[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    a[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = a; cfg.numAttrs = 1;
    cudaError_t e = cudaLaunchKernelEx(&cfg, kernel, p);
    if (e != cudaSuccess) { fprintf(stderr, "flash90_long pdl launch failed: %s\n", cudaGetErrorString(e)); exit(1); }
  } else {
    kernel<<<grid, block, smem, stream>>>(p);
  }
}

#ifndef FL90_LONG_PART
#define FL90_LONG_PART 0
#endif

#if FL90_LONG_PART == 0
void launchStreamRows16TU(const Params& p, int, int, bool, bool, int, cudaStream_t, bool) {
  // Unreachable: flash90.cuh fixes s16_4x2Env = 1 and stream16(n) requires n >= 288 (qt1 >= 5 >= 4), so use4x2 is always true.
  fprintf(stderr, "flash90_long: unreachable launchStreamRows16TU (n=%d)\n", p.n);
  exit(1);
}
#endif  // FL90_LONG_PART == 0

#if FL90_LONG_PART == 1
// OPUS fa6d67a1 / 5b41766c / 85fa174e: 16-bit R=4 rows x TQ=2 query tiles (6 KiB/unit, SS-WGMMA, ODD_SOLO, HACC_PV).
template <int LAST, bool ROW_HEADS, int EXP_FMA = 0, bool ODD_SOLO = false, bool HACC_PV = false>
#if LF_FLASH90_LONG_RCP
__global__ void __launch_bounds__(640, 1) streamRows16_4x2K(const __grid_constant__ Params p, const __grid_constant__ ItemDiv4x div) {
#else
__global__ void __launch_bounds__(640, 1) streamRows16_4x2K(const __grid_constant__ Params p) {
#endif
#if LF_FL90
  constexpr int D = 32, NST = 3, QSLOTS = 2;
  constexpr int KV_ROW = BK * D * 4;
  constexpr int STG = 2 * BIAS_B + 4 * KV_ROW;
  constexpr int Q_TILE = 4 * BQ * D * 2;
  constexpr int Q_PAIR = 2 * Q_TILE;
  constexpr int O_ONES = NST * STG;
  constexpr int O_Q = O_ONES + 2048;
  constexpr int O_BARS = O_Q + QSLOTS * Q_PAIR;
  constexpr int TOTAL_B = O_BARS + (2 * NST + 2 * QSLOTS) * 8;
  static_assert(TOTAL_B <= 232448, "streamRows16_4x2K smem");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full   = reinterpret_cast<uint64_t*>(smem + O_BARS);
  uint64_t* empty  = full + NST;
  uint64_t* qFull  = empty + NST;
  uint64_t* qEmpty = qFull + QSLOTS;
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  const int n = p.n, heads = p.heads, tiles = (n + BK - 1) / BK;
  const int qt1 = (n + BQ - 1) / BQ, qtp = (qt1 + 1) / 2, rg4 = (p.rows + 3) / 4;
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 16); }
    for (int s = 0; s < QSLOTS; ++s) { barInit(qFull + s, 1); barInit(qEmpty + s, 16); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  const uint32_t onesH2 = HACC_PV ? asU32(__float2half2_rn(1.f / p.outSc)) : 0x3c003c00u;
  if (tid < 512) reinterpret_cast<uint32_t*>(smem + O_ONES)[tid] = onesH2;
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
#if LF_FLASH90_LONG_RCP
  const int G = (int)gridDim.x;
  auto itemAt = [&](int k, int& q0, int& row0, int& h) -> bool {
    const int sm = (int)div.rotMode;
    int b;
    if (sm == 0) b = (int)blockIdx.x;
    else if (sm == 1) b = (int)blockIdx.x ^ (k & 1);
    else {
      const uint32_t t = (uint32_t)((int)blockIdx.x + k * (sm == 2 ? 1 : 3));
      b = (int)(t - __umulhi(t + 1u, div.invG) * (uint32_t)G);
    }
    const int item = b + k * G;
    if (item >= p.items) return false;
    const uint32_t grp = __umulhi((uint32_t)item + 1u, div.invQ);
    const int qi = item - (int)grp * qtp;
#if LF_FL90_4X2_UNIFIED
    if constexpr (!HACC_PV) {
      if (p.rowHeads) {
        const int rg = (heads == 4) ? (int)(grp >> 2) : (int)__umulhi(grp + 1u, div.invH);
        h = (int)grp - rg * heads;
        row0 = rg * 4;
      } else {
        h = (int)__umulhi(grp + 1u, div.invRg);
        row0 = ((int)grp - h * rg4) * 4;
      }
    } else if constexpr (ROW_HEADS) {
      const int rg = (heads == 4) ? (int)(grp >> 2) : (int)__umulhi(grp + 1u, div.invH);
      h = (int)grp - rg * heads;
      row0 = rg * 4;
    } else {
      h = (int)__umulhi(grp + 1u, div.invRg);
      row0 = ((int)grp - h * rg4) * 4;
    }
#else
    if constexpr (ROW_HEADS) {
      const int rg = (heads == 4) ? (int)(grp >> 2) : (int)__umulhi(grp + 1u, div.invH);
      h = (int)grp - rg * heads;
      row0 = rg * 4;
    } else {
      h = (int)__umulhi(grp + 1u, div.invRg);
      row0 = ((int)grp - h * rg4) * 4;
    }
#endif
    q0 = qi * (2 * BQ);
    return true;
  };
#else
  auto gcdInt = [](int a, int b) { while (b) { int t = a % b; a = b; b = t; } return a; };
  const int G = (int)gridDim.x;
  const int soloMode = (!ODD_SOLO || gcdInt(G, qtp) == 1) ? 0
                     : (gcdInt(G, qtp) == 2 && ((G & 1) == 0) && ((qtp & 3) == 2)) ? 1
                     : (gcdInt(G + 1, qtp) == 1) ? 2 : 3;
  auto itemAt = [&](int k, int& q0, int& row0, int& h) -> bool {
    const int b = (soloMode == 0) ? (int)blockIdx.x
                : (soloMode == 1) ? ((int)blockIdx.x ^ (k & 1))
                : (((int)blockIdx.x + k * (soloMode == 2 ? 1 : 3)) % G);
    const int item = b + k * G;
    if (item >= p.items) return false;
#if LF_FL90_4X2_UNIFIED
    if constexpr (!HACC_PV) {
      if (p.rowHeads) {
        const int rg = item / (heads * qtp), rem = item - rg * (heads * qtp);
        h = rem / qtp;
        q0 = (rem - h * qtp) * (2 * BQ);
        row0 = rg * 4;
      } else {
        const int hq = rg4 * qtp;
        h = item / hq;
        const int rem = item - h * hq, rg = rem / qtp;
        q0 = (rem - rg * qtp) * (2 * BQ);
        row0 = rg * 4;
      }
    } else if constexpr (ROW_HEADS) {
      const int rg = item / (heads * qtp), rem = item - rg * (heads * qtp);
      h = rem / qtp;
      q0 = (rem - h * qtp) * (2 * BQ);
      row0 = rg * 4;
    } else {
      const int hq = rg4 * qtp;
      h = item / hq;
      const int rem = item - h * hq, rg = rem / qtp;
      q0 = (rem - rg * qtp) * (2 * BQ);
      row0 = rg * 4;
    }
#else
    if constexpr (ROW_HEADS) {
      const int rg = item / (heads * qtp), rem = item - rg * (heads * qtp);
      h = rem / qtp;
      q0 = (rem - h * qtp) * (2 * BQ);
      row0 = rg * 4;
    } else {
      const int hq = rg4 * qtp;
      h = item / hq;
      const int rem = item - h * hq, rg = rem / qtp;
      q0 = (rem - rg * qtp) * (2 * BQ);
      row0 = rg * 4;
    }
#endif
    return true;
  };
#endif
  if (wg == 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    if ((tid & 127) == 0) {
      auto issueQ = [&](int kk) {
        int q0, row0, h;
        if (!itemAt(kk, q0, row0, h)) return;
        const int qs = kk & 1;
        if (kk >= QSLOTS) barWait(qEmpty + qs, ((uint32_t)(kk >> 1) - 1u) & 1u);
        const uint32_t dst = su(smem) + O_Q + (uint32_t)qs * Q_PAIR;
        if constexpr (ODD_SOLO) {
          const bool soloQ = (q0 + BQ >= n);
          barExpect(qFull + qs, soloQ ? Q_TILE : Q_PAIR);
          tma3(dst, &p.mq8, qFull + qs, h * D, q0, row0);
          if (!soloQ) tma3(dst + Q_TILE, &p.mq8, qFull + qs, h * D, q0 + BQ, row0);
        } else {
          const int q1 = (q0 + BQ < n) ? (q0 + BQ) : q0;
          barExpect(qFull + qs, Q_PAIR);
          tma3(dst,          &p.mq8, qFull + qs, h * D, q0, row0);
          tma3(dst + Q_TILE, &p.mq8, qFull + qs, h * D, q1, row0);
        }
      };
      issueQ(0);
      uint32_t u = 0;
      int q0, row0, h;
      for (int k = 0; itemAt(k, q0, row0, h); ++k) {
        issueQ(k + 1);
        const bool solo = ODD_SOLO && (q0 + BQ >= n);
        const int q1 = (q0 + BQ < n) ? (q0 + BQ) : q0;
        const uint32_t stgBytes = solo ? (uint32_t)(STG - BIAS_B) : (uint32_t)STG;
#pragma unroll 1
        for (int t = 0; t < tiles; ++t, ++u) {
          const int s = (int)(u % NST);
          if (u >= NST) barWait(empty + s, ((u / NST) - 1u) & 1u);
          const uint32_t st = su(smem) + (uint32_t)s * STG;
          barExpect(full + s, stgBytes);
          tma3(st, &p.mb, full + s, t * BK, q0, h);
          if (!solo) tma3(st + BIAS_B, &p.mb, full + s, t * BK, q1, h);
          asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes "
                       "[%0], [%1, {%3, %4, %5, %6}], [%2];\n"
                       :: "r"(st + 2 * BIAS_B), "l"(&p.mk8), "r"(su(full + s)),
                          "r"(h * D), "r"(t * BK), "r"(1), "r"(row0) : "memory");
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 15), bkb = lane >> 4;
  const uint32_t smBase = su(smem);
  const uint32_t bBase0 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(0 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase1 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(2 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase2 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(4 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase3 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(6 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t qBaseAddr = __shfl_sync(~0u, smBase + O_Q + (uint32_t)wg * 4096u, 0);
  const uint32_t k0Stage = __shfl_sync(~0u, smBase + (uint32_t)(2 * BIAS_B + wg * KV_ROW), 0);
  const uint32_t v0Stage = k0Stage + 4096u;
  const uint32_t kd0Lo = (uint32_t)desc64(k0Stage);
  const uint32_t startBaseS = __shfl_sync(~0u, (v0Stage >> 4) + ((su(smem + O_ONES) - v0Stage) << 12), 0);
  const uint32_t startStepS = ((uint32_t)STG >> 4) - ((uint32_t)STG << 12);
  constexpr uint64_t KD_HI = ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
  uint32_t u = 0;
  int q0, row0, h;
  for (int k = 0; itemAt(k, q0, row0, h); ++k) {
    const int qSlot = k & 1;
    barWait(qFull + qSlot, (uint32_t)(k >> 1) & 1u);
    const uint32_t q0Off = O_Q + (uint32_t)qSlot * Q_PAIR + (uint32_t)wg * 4096u;
    const uint32_t q0Addr = qBaseAddr + (uint32_t)qSlot * Q_PAIR;
    const uint32_t q1Addr = q0Addr + Q_TILE;
    auto scaleQTile = [&](uint32_t byteOff) {
      half* qp = reinterpret_cast<half*>(smem + byteOff);
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const int r = warp * 16 + g + rr * 8;
        const int col = (tig ^ ((r >> 1) & 3)) * 8;
        uint4 v = *reinterpret_cast<const uint4*>(qp + r * D + tig * 8);
        uint32_t* u4 = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 f = __half22float2(asH2(u4[j]));
          if (p.qBias) { f.x += p.qBias[h * D + col + 2 * j]; f.y += p.qBias[h * D + col + 2 * j + 1]; }
          u4[j] = asU32(__floats2half2_rn(f.x * qs, f.y * qs));
        }
        *reinterpret_cast<uint4*>(qp + r * D + tig * 8) = v;
      }
    };
    using Acc = PvAcc<HACC_PV>;
    auto fenceAcc = [&](Acc& a) {
      if constexpr (HACC_PV) { fenceR(a.o); fenceR(a.l); } else { fenceF(a.o); fenceF(a.l); }
    };
    auto writeOut = [&](int qOff, const Acc& a, __half2 peaks) {
      const bool live = row0 + wg < p.rows;
      float inv0, inv1;
      if constexpr (HACC_PV) {
        inv0 = 1.f / __low2float(asH2(a.l[0]));
        inv1 = 1.f / __low2float(asH2(a.l[1]));
      } else {
        inv0 = 1.f / a.l[0]; inv1 = 1.f / a.l[2];
      }
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const float inv = side ? inv1 : inv0;
        const int i = qOff + warp * 16 + side * 8 + g;
        uint32_t r[4];
#pragma unroll
        for (int et = 0; et < 4; ++et) {
          if constexpr (HACC_PV) {
            const float2 f = __half22float2(asH2(a.o[2 * et + side]));
            r[et] = asU32(__floats2half2_rn(f.x * inv, f.y * inv));
          } else {
            const int pos = 4 * et + 2 * side;
            r[et] = asU32(__floats2half2_rn(a.o[pos] * inv, a.o[pos + 1] * inv));
          }
        }
        const uint32_t s01 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[0] : r[1], 1);
        const uint32_t s23 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[2] : r[3], 1);
        const uint32_t p0 = (tig & 1) ? s01 : r[0], p1 = (tig & 1) ? r[1] : s01;
        const uint32_t q0v = (tig & 1) ? s23 : r[2], q1v = (tig & 1) ? r[3] : s23;
        const uint32_t u0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p0 : q0v, 2);
        const uint32_t u1 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p1 : q1v, 2);
        if (live && i < n) {
          const uint4 out4 = (tig & 2) ? make_uint4(u0, u1, q0v, q1v) : make_uint4(p0, p1, u0, u1);
          *reinterpret_cast<uint4*>(reinterpret_cast<half*>(p.out) + (size_t)(row0 + wg) * p.outRowStride
                                    + (size_t)i * p.outPosStride + h * D + tig * 8) = out4;
          if constexpr (HACC_PV) {
            uint32_t ov = (a.l[side] & 0x7c007c00u) + 0x04000400u;
#pragma unroll
            for (int et = 0; et < 4; ++et) { ov |= (a.o[2 * et + side] & 0x7c007c00u) + 0x04000400u; }
            if constexpr (EXP_FMA == 18) { ov |= __hgtu2_mask(peaks, __float2half2_rn(65472.f)) & (side ? 0x80000000u : 0x8000u); }
            if ((ov & 0x80008000u) != 0u && p.pvOvf) { atomicExch(p.pvOvf, 1u); }
          }
        }
      }
    };
    constexpr auto W64 = std::integral_constant<int, 64>{};
    constexpr int LAST_W = (LAST == 0) ? 64 : LAST;
    constexpr auto WL  = std::integral_constant<int, LAST_W>{};
    if constexpr (ODD_SOLO) {
      if (q0 + BQ >= n) {
        scaleQTile(q0Off);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
        const uint64_t qd0_0 = desc64(q0Addr), qd0_1 = desc64(q0Addr + 32u);
        Acc as{};
        __half2 ps = __float2half2_rn(-65504.f), ts = __float2half2_rn(-65504.f);
        uint32_t c0[16], c1[16];
        auto loadQK0 = [&](int t, int s, uint32_t ph, uint32_t (&S)[16], auto widthTag, auto lastTag) {
          constexpr int N = decltype(widthTag)::value;
          constexpr bool IS_LAST = decltype(lastTag)::value;
          barWait(full + s, ph);
          const uint32_t bStg = (uint32_t)s * STG;
          auto loadB = [&](int off, uint32_t addr) {
            uint32_t r4[4]; ldsm4x(r4, addr);
            S[off] = r4[0]; S[off + 1] = r4[1]; S[off + 2] = r4[2]; S[off + 3] = r4[3];
          };
          loadB(0, bBase0 + bStg);
          if constexpr (N >= 32) loadB(4, bBase1 + bStg);
          if constexpr (N >= 48) loadB(8, bBase2 + bStg);
          if constexpr (N >= 64) loadB(12, bBase3 + bStg);
          if constexpr (IS_LAST) {
            const int baseJ = t * BK + 2 * tig;
            constexpr int NB0 = (LAST == 0) ? 0 : (N / 8 - 2);
#pragma unroll
            for (int nb = NB0; nb < N / 8; ++nb) {
              const int j = baseJ + nb * 8;
              if (j + 1 >= n) {
                if (j >= n) { S[2 * nb] = 0xfc00fc00u; S[2 * nb + 1] = 0xfc00fc00u; }
                else { S[2 * nb] = (S[2 * nb] & 0xffffu) | 0xfc000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
              }
            }
          }
          fenceR(S); wgFence();
          const uint32_t kdLo = kd0Lo + (uint32_t)s * (STG >> 4);
          const uint64_t kd0 = KD_HI | (uint64_t)kdLo, kd1 = KD_HI | (uint64_t)(kdLo + 2u);
          if constexpr (N == 16) { mmaSTail_SS(S, qd0_0, kd0); mmaSTail_SS(S, qd0_1, kd1); }
          else if constexpr (N == 32) { mmaSHalf_SS(S, qd0_0, kd0); mmaSHalf_SS(S, qd0_1, kd1); }
          else if constexpr (N == 48) { mmaS48_SS(S, qd0_0, kd0); mmaS48_SS(S, qd0_1, kd1); }
          else { mmaS_SS(S, qd0_0, kd0); mmaS_SS(S, qd0_1, kd1); }
          wgCommit();
        };
        auto softmaxPV0 = [&](int s, uint32_t (&S)[16], auto firstTag, auto widthTag) {
          constexpr bool IS_FIRST = decltype(firstTag)::value;
          constexpr int N = decltype(widthTag)::value;
          constexpr bool shift6 = (EXP_FMA == 2 || EXP_FMA == 3);
          __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
          for (int nb = 1; nb < N / 8; ++nb) {
            if constexpr (EXP_FMA == 18) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
            else                         { x0 = __hmax2(x0, asH2(S[2 * nb]));     x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
          }
          const uint32_t over0 = (EXP_FMA == 18) ? (__hgtu2_mask(x0, __low2half2(ts)) | __hgtu2_mask(x1, __high2half2(ts)))
                                                 : (__hgt2_mask(x0, __low2half2(ts))  | __hgt2_mask(x1, __high2half2(ts)));
          if (IS_FIRST || __any_sync(~0u, over0)) {
            __half2 both = (EXP_FMA == 18) ? __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1))
                                           : __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
            both = (EXP_FMA == 18) ? __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1)) : __hmax2(both, __shfl_xor_sync(~0u, both, 1));
            both = (EXP_FMA == 18) ? __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2)) : __hmax2(both, __shfl_xor_sync(~0u, both, 2));
            if constexpr (!HACC_PV && shift6) both = __hsub2(both, __float2half2_rn(6.0f));
            both = (EXP_FMA == 18) ? __hmax2_nan(both, ps) : __hmax2(both, ps);
            const float2 nf = __half22float2(both);
            if constexpr (!IS_FIRST) {
              const float2 of = __half22float2(ps);
              const float c0s = exp2f(of.x - nf.x), c1s = exp2f(of.y - nf.y);
              if constexpr (HACC_PV) {
                const __half2 c0h = __float2half2_rn(c0s), c1h = __float2half2_rn(c1s);
#pragma unroll
                for (int et = 0; et < 4; ++et) {
                  as.o[2 * et + 0] = asU32(__hmul2(asH2(as.o[2 * et + 0]), c0h));
                  as.o[2 * et + 1] = asU32(__hmul2(asH2(as.o[2 * et + 1]), c1h));
                }
                as.l[0] = asU32(__hmul2(asH2(as.l[0]), c0h));
                as.l[1] = asU32(__hmul2(asH2(as.l[1]), c1h));
              } else {
#pragma unroll
                for (int et = 0; et < 4; ++et) { as.o[4 * et] *= c0s; as.o[4 * et + 1] *= c0s; as.o[4 * et + 2] *= c1s; as.o[4 * et + 3] *= c1s; }
                as.l[0] *= c0s; as.l[1] *= c0s; as.l[2] *= c1s; as.l[3] *= c1s;
              }
            }
            constexpr float thOff = HACC_PV ? 8.5f : (shift6 ? 14.f : 8.f);
            ts = __halves2half2(__float2half_rd(nf.x + thOff), __float2half_rd(nf.y + thOff));
            ps = both;
          }
          const __half2 p0 = __low2half2(ps), p1 = __high2half2(ps);
          const uint32_t start = startBaseS + (uint32_t)s * startStepS;
          fenceAcc(as);
          auto doKk = [&](auto kkTag) {
            constexpr int kk = decltype(kkTag)::value;
            const uint32_t d0 = asU32(__hsub2(asH2(S[4 * kk + 0]), p0));
            const uint32_t d1 = asU32(__hsub2(asH2(S[4 * kk + 1]), p1));
            const uint32_t d2 = asU32(__hsub2(asH2(S[4 * kk + 2]), p0));
            const uint32_t d3 = asU32(__hsub2(asH2(S[4 * kk + 3]), p1));
            S[4 * kk + 0] = evalExpH2<EXP_FMA, kk, 0>(d0);
            S[4 * kk + 2] = evalExpH2<EXP_FMA, kk, 2>(d2);
            S[4 * kk + 1] = evalExpH2<EXP_FMA, kk, 1>(d1);
            S[4 * kk + 3] = evalExpH2<EXP_FMA, kk, 3>(d3);
            asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
            wgFence();
            const uint64_t vd = (2ull << 62) | (32ull << 32) | (start + (uint32_t)kk * (64u - (64u << 16)));
            if constexpr (HACC_PV) mmaOL_H(as.l, as.o, S + 4 * kk, vd);
            else                   mmaOL(as.l, as.o, S + 4 * kk, vd);
          };
          doKk(std::integral_constant<int, 0>{});
          if constexpr (N >= 32) doKk(std::integral_constant<int, 1>{});
          if constexpr (N >= 48) doKk(std::integral_constant<int, 2>{});
          if constexpr (N >= 64) doKk(std::integral_constant<int, 3>{});
          wgCommit();
        };
        int curS = (int)(u % NST);
        uint32_t curPh = (u / NST) & 1u;
        loadQK0(0, curS, curPh, c0, W64, std::false_type{});
        wgWait0();
        fenceR(c0);
        auto runSolo = [&](int t, auto firstTag, auto curW, auto hasNext, auto nxtW, auto nxtLast) {
          if constexpr (!decltype(hasNext)::value) {
            if (lane == 0) barArrive(qEmpty + qSlot);
          }
          softmaxPV0(curS, c0, firstTag, curW);
          if constexpr (decltype(hasNext)::value) {
            int nxtS = curS + 1; uint32_t nxtPh = curPh;
            if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; }
            loadQK0(t + 1, nxtS, nxtPh, c1, nxtW, nxtLast);
            asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
            fenceR(c0); fenceAcc(as);
            readsDone(); if (lane == 0) barArrive(empty + curS);
            wgWait0();
            fenceR(c1);
#pragma unroll
            for (int i = 0; i < 16; ++i) c0[i] = c1[i];
            curS = nxtS; curPh = nxtPh;
          } else {
            wgWait0();
            fenceR(c0); fenceAcc(as);
            readsDone(); if (lane == 0) barArrive(empty + curS);
          }
        };
        runSolo(0, std::true_type{}, W64, std::true_type{}, W64, std::false_type{});
        ++u;
#pragma unroll 1
        for (int t = 1; t < tiles - 2; ++t, ++u)
          runSolo(t, std::false_type{}, W64, std::true_type{}, W64, std::false_type{});
        runSolo(tiles - 2, std::false_type{}, W64, std::true_type{}, WL, std::true_type{});
        ++u;
        runSolo(tiles - 1, std::false_type{}, WL, std::false_type{}, WL, std::true_type{});
        ++u;
        writeOut(q0, as, ps);
        continue;
      }
    }
    scaleQTile(q0Off);
    scaleQTile(q0Off + Q_TILE);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
    const uint64_t qd0_0 = desc64(q0Addr), qd0_1 = desc64(q0Addr + 32u);
    const uint64_t qd1_0 = desc64(q1Addr), qd1_1 = desc64(q1Addr + 32u);
    Acc a0{}, a1{};
    __half2 peaks0 = __float2half2_rn(-65504.f), thresh0 = __float2half2_rn(-65504.f);
    __half2 peaks1 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
    auto loadQK_Q = [&](int tq, int t, int s, uint32_t ph, uint32_t (&S)[16], auto widthTag, auto lastTag) {
      constexpr int N = decltype(widthTag)::value;
      constexpr bool IS_LAST = decltype(lastTag)::value;
      if (tq == 0) barWait(full + s, ph);
      const uint32_t bStg = (uint32_t)s * STG + (uint32_t)tq * BIAS_B;
      auto loadB = [&](int off, uint32_t addr) {
        uint32_t r4[4];
        ldsm4x(r4, addr);
        S[off] = r4[0]; S[off + 1] = r4[1]; S[off + 2] = r4[2]; S[off + 3] = r4[3];
      };
      loadB(0, bBase0 + bStg);
      if constexpr (N >= 32) loadB(4, bBase1 + bStg);
      if constexpr (N >= 48) loadB(8, bBase2 + bStg);
      if constexpr (N >= 64) loadB(12, bBase3 + bStg);
      if constexpr (IS_LAST) {
        const int baseJ = t * BK + 2 * tig;
        constexpr int NB0 = (LAST == 0) ? 0 : (N / 8 - 2);
#pragma unroll
        for (int nb = NB0; nb < N / 8; ++nb) {
          const int j = baseJ + nb * 8;
          if (j + 1 >= n) {
            if (j >= n) { S[2 * nb] = 0xfc00fc00u; S[2 * nb + 1] = 0xfc00fc00u; }
            else { S[2 * nb] = (S[2 * nb] & 0xffffu) | 0xfc000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
          }
        }
      }
      fenceR(S);
      wgFence();
      const uint32_t kdLo = kd0Lo + (uint32_t)s * (STG >> 4);
      const uint64_t kd0 = KD_HI | (uint64_t)kdLo, kd1 = KD_HI | (uint64_t)(kdLo + 2u);
      const uint64_t qa0 = tq == 0 ? qd0_0 : qd1_0, qa1 = tq == 0 ? qd0_1 : qd1_1;
      if constexpr (N == 16) { mmaSTail_SS(S, qa0, kd0); mmaSTail_SS(S, qa1, kd1); }
      else if constexpr (N == 32) { mmaSHalf_SS(S, qa0, kd0); mmaSHalf_SS(S, qa1, kd1); }
      else if constexpr (N == 48) { mmaS48_SS(S, qa0, kd0); mmaS48_SS(S, qa1, kd1); }
      else { mmaS_SS(S, qa0, kd0); mmaS_SS(S, qa1, kd1); }
      wgCommit();
    };
    auto softmaxPV = [&](int s, uint32_t (&S)[16], Acc& a,
                         __half2& peaks, __half2& threshold, auto firstTag, auto widthTag) {
      constexpr bool IS_FIRST = decltype(firstTag)::value;
      constexpr int N = decltype(widthTag)::value;
      constexpr bool shift6 = (EXP_FMA == 2 || EXP_FMA == 3);
      __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
      for (int nb = 1; nb < N / 8; ++nb) {
        if constexpr (EXP_FMA == 18) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
        else                         { x0 = __hmax2(x0, asH2(S[2 * nb]));     x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
      }
      const uint32_t over = (EXP_FMA == 18) ? (__hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))
                                            : (__hgt2_mask(x0, __low2half2(threshold))  | __hgt2_mask(x1, __high2half2(threshold)));
      if (IS_FIRST || __any_sync(~0u, over)) {
        __half2 both = (EXP_FMA == 18) ? __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1))
                                       : __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
        both = (EXP_FMA == 18) ? __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1)) : __hmax2(both, __shfl_xor_sync(~0u, both, 1));
        both = (EXP_FMA == 18) ? __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2)) : __hmax2(both, __shfl_xor_sync(~0u, both, 2));
        if constexpr (!HACC_PV && shift6) both = __hsub2(both, __float2half2_rn(6.0f));
        both = (EXP_FMA == 18) ? __hmax2_nan(both, peaks) : __hmax2(both, peaks);
        const float2 nf = __half22float2(both);
        if constexpr (!IS_FIRST) {
          const float2 of = __half22float2(peaks);
          const float c0 = exp2f(of.x - nf.x), c1 = exp2f(of.y - nf.y);
          if constexpr (HACC_PV) {
            const __half2 c0h = __float2half2_rn(c0), c1h = __float2half2_rn(c1);
#pragma unroll
            for (int et = 0; et < 4; ++et) {
              a.o[2 * et + 0] = asU32(__hmul2(asH2(a.o[2 * et + 0]), c0h));
              a.o[2 * et + 1] = asU32(__hmul2(asH2(a.o[2 * et + 1]), c1h));
            }
            a.l[0] = asU32(__hmul2(asH2(a.l[0]), c0h));
            a.l[1] = asU32(__hmul2(asH2(a.l[1]), c1h));
          } else {
#pragma unroll
            for (int et = 0; et < 4; ++et) { a.o[4 * et] *= c0; a.o[4 * et + 1] *= c0; a.o[4 * et + 2] *= c1; a.o[4 * et + 3] *= c1; }
            a.l[0] *= c0; a.l[1] *= c0; a.l[2] *= c1; a.l[3] *= c1;
          }
        }
        constexpr float thOff = HACC_PV ? 8.5f : (shift6 ? 14.f : 8.f);
        threshold = __halves2half2(__float2half_rd(nf.x + thOff), __float2half_rd(nf.y + thOff));
        peaks = both;
      }
      const __half2 p0 = __low2half2(peaks), p1 = __high2half2(peaks);
      const uint32_t start = startBaseS + (uint32_t)s * startStepS;
      fenceAcc(a);
      auto doKk = [&](auto kkTag) {
        constexpr int kk = decltype(kkTag)::value;
        const uint32_t d0 = asU32(__hsub2(asH2(S[4 * kk + 0]), p0));
        const uint32_t d1 = asU32(__hsub2(asH2(S[4 * kk + 1]), p1));
        const uint32_t d2 = asU32(__hsub2(asH2(S[4 * kk + 2]), p0));
        const uint32_t d3 = asU32(__hsub2(asH2(S[4 * kk + 3]), p1));
        S[4 * kk + 0] = evalExpH2<EXP_FMA, kk, 0>(d0);
        S[4 * kk + 2] = evalExpH2<EXP_FMA, kk, 2>(d2);
        S[4 * kk + 1] = evalExpH2<EXP_FMA, kk, 1>(d1);
        S[4 * kk + 3] = evalExpH2<EXP_FMA, kk, 3>(d3);
        asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
        wgFence();
        const uint64_t vd = (2ull << 62) | (32ull << 32) | (start + (uint32_t)kk * (64u - (64u << 16)));
        if constexpr (HACC_PV) mmaOL_H(a.l, a.o, S + 4 * kk, vd);
        else                   mmaOL(a.l, a.o, S + 4 * kk, vd);
      };
      doKk(std::integral_constant<int, 0>{});
      if constexpr (N >= 32) doKk(std::integral_constant<int, 1>{});
      if constexpr (N >= 48) doKk(std::integral_constant<int, 2>{});
      if constexpr (N >= 64) doKk(std::integral_constant<int, 3>{});
      wgCommit();
    };
    uint32_t carry[16], next[16];
    int curS = (int)(u % NST);
    uint32_t curPh = (u / NST) & 1u;
    loadQK_Q(0, 0, curS, curPh, carry, W64, std::false_type{});
    wgWait0();
    fenceR(carry);
    auto runStep = [&](int t, auto firstTag, auto curW, auto curLast, auto hasNext, auto nxtW, auto nxtLast) {
      softmaxPV(curS, carry, a0, peaks0, thresh0, firstTag, curW);
      loadQK_Q(1, t, curS, curPh, next, curW, curLast);
      wgWait0();
      fenceR(carry); fenceR(next); fenceAcc(a0);
      if constexpr (!decltype(hasNext)::value) {
        if (lane == 0) barArrive(qEmpty + qSlot);
      }
      softmaxPV(curS, next, a1, peaks1, thresh1, firstTag, curW);
      if constexpr (decltype(hasNext)::value) {
        int nxtS = curS + 1; uint32_t nxtPh = curPh;
        if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; }
        loadQK_Q(0, t + 1, nxtS, nxtPh, carry, nxtW, nxtLast);
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        fenceR(next); fenceAcc(a1);
        readsDone(); if (lane == 0) barArrive(empty + curS);
        wgWait0();
        fenceR(carry);
        curS = nxtS; curPh = nxtPh;
      } else {
        wgWait0();
        fenceR(next); fenceAcc(a1);
        readsDone(); if (lane == 0) barArrive(empty + curS);
      }
    };
    runStep(0, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
    ++u;
#pragma unroll 1
    for (int t = 1; t < tiles - 2; ++t, ++u)
      runStep(t, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
    runStep(tiles - 2, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{});
    ++u;
    runStep(tiles - 1, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{});
    ++u;
    writeOut(q0,      a0, peaks0);
    writeOut(q0 + BQ, a1, peaks1);
  }
#endif
}

bool launchStreamRows16_4x2TU(const Params& p, int sms, int last, bool rowHeads, bool oddSolo,
                              int haccMode, cudaStream_t stream, bool usePdl) {
  static constexpr int s16EfEnv = -1;
  const bool flHacc = (haccMode == 1 || haccMode == 2);
  constexpr size_t SMEM = 215120;
#if LF_FLASH90_LONG_RCP
  const int qt1 = (p.n + BQ - 1) / BQ, qtp = (qt1 + 1) / 2;
  const int G = std::min(p.items, sms);
  const int sm = (!oddSolo || G <= 1 || gcdInt4x(G, qtp) == 1) ? 0
               : (gcdInt4x(G, qtp) == 2 && ((G & 1) == 0) && ((qtp & 3) == 2)) ? 1
               : (gcdInt4x(G + 1, qtp) == 1) ? 2 : 3;
  ItemDiv4x div{};
  if (!buildItemDiv4x(p, sms, qtp, sm, false, div)) return false;
#endif
#if LF_FL90_4X2_UNIFIED
  auto goU = [&](auto lastTag, auto efTag, auto soloTag, auto haccTag) {
    constexpr int L = decltype(lastTag)::value, EF = decltype(efTag)::value;
    constexpr bool SOLO = decltype(soloTag)::value, HA = decltype(haccTag)::value;
    auto kernel = streamRows16_4x2K<L, true, EF, SOLO, HA>;
    static thread_local bool ready = false;
    setSmemOnce(kernel, ready, SMEM);
    if constexpr (!HA) {
      Params pr = p;
      pr.rowHeads = rowHeads;
#if LF_FLASH90_LONG_RCP
      launchPdlDiv(kernel, dim3((unsigned)std::min(pr.items, sms)), dim3(640), SMEM, pr, div, stream, usePdl);
#else
      launchPdl(kernel, dim3((unsigned)std::min(pr.items, sms)), dim3(640), SMEM, pr, stream, usePdl);
#endif
    } else {
#if LF_FLASH90_LONG_RCP
      launchPdlDiv(kernel, dim3((unsigned)std::min(p.items, sms)), dim3(640), SMEM, p, div, stream, usePdl);
#else
      launchPdl(kernel, dim3((unsigned)std::min(p.items, sms)), dim3(640), SMEM, p, stream, usePdl);
#endif
    }
  };
  constexpr int EF_NOHACC = (s16EfEnv >= 0) ? s16EfEnv : 14;
  if (flHacc) {
    if (!rowHeads) {
      fprintf(stderr, "flash90_long: unreachable 16b 4x2 hacc with rowHeads=false (n=%d)\n", p.n);
      exit(1);
    }
    auto goH = [&](auto lastTag, auto soloTag) {
      if (p.approx) goU(lastTag, std::integral_constant<int, 18>{}, soloTag, std::true_type{});
      else          goU(lastTag, std::integral_constant<int, 0>{},  soloTag, std::true_type{});
    };
    auto goHSolo = [&](auto lastTag) {
      if (oddSolo) goH(lastTag, std::true_type{});
      else         goH(lastTag, std::false_type{});
    };
    if (last <= 16)      goHSolo(std::integral_constant<int, 16>{});
    else if (last <= 32) goHSolo(std::integral_constant<int, 32>{});
    else if (last <= 48) goHSolo(std::integral_constant<int, 48>{});
    else                 goHSolo(std::integral_constant<int, BK>{});
  } else {
    if (p.approx) goU(std::integral_constant<int, 0>{}, std::integral_constant<int, EF_NOHACC>{}, std::true_type{}, std::false_type{});
    else          goU(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{},         std::true_type{}, std::false_type{});
  }
  return true;
#else
  auto go = [&](auto lastTag, auto rhTag, auto efTag, auto soloTag, auto haccTag) {
    constexpr int L = decltype(lastTag)::value, EF = decltype(efTag)::value;
    constexpr bool RH = decltype(rhTag)::value, SOLO = decltype(soloTag)::value, HA = decltype(haccTag)::value;
    auto kernel = streamRows16_4x2K<L, RH, EF, SOLO, HA>;
    static thread_local bool ready = false;
    setSmemOnce(kernel, ready, SMEM);
#if LF_FLASH90_LONG_RCP
    launchPdlDiv(kernel, dim3((unsigned)std::min(p.items, sms)), dim3(640), SMEM, p, div, stream, usePdl);
#else
    launchPdl(kernel, dim3((unsigned)std::min(p.items, sms)), dim3(640), SMEM, p, stream, usePdl);
#endif
  };
  // s16EfEnv == -1 fixes the only reachable (EF, HA) pairs: (18,true), (0,true), (14,false), (0,false).
  // Moreover pvHaccPlan returns !use4x3 && mode!=0 only for qt1 < STREAM_4X4_QT (n <= 448 <= 1280), where rowHeads is true.
  constexpr int EF_NOHACC = (s16EfEnv >= 0) ? s16EfEnv : 14;
  auto goMode = [&](auto lastTag, auto rhTag, auto soloTag) {
    constexpr bool RH = decltype(rhTag)::value;
    if (flHacc) {
      if constexpr (RH) {
        if (p.approx) go(lastTag, rhTag, std::integral_constant<int, 18>{}, soloTag, std::true_type{});
        else          go(lastTag, rhTag, std::integral_constant<int, 0>{},  soloTag, std::true_type{});
      } else {
        fprintf(stderr, "flash90_long: unreachable 16b 4x2 hacc with rowHeads=false (n=%d)\n", p.n);
        exit(1);
      }
    } else {
      if (p.approx) go(lastTag, rhTag, std::integral_constant<int, EF_NOHACC>{}, soloTag, std::false_type{});
      else          go(lastTag, rhTag, std::integral_constant<int, 0>{},         soloTag, std::false_type{});
    }
  };
  auto goRh = [&](auto lastTag, auto soloTag) {
    if (rowHeads) goMode(lastTag, std::true_type{}, soloTag);
    else          goMode(lastTag, std::false_type{}, soloTag);
  };
  auto goSolo = [&](auto lastTag) {
    if (oddSolo) goRh(lastTag, std::true_type{});
    else         goRh(lastTag, std::false_type{});
  };
  if (last <= 16)      goSolo(std::integral_constant<int, 16>{});
  else if (last <= 32) goSolo(std::integral_constant<int, 32>{});
  else if (last <= 48) goSolo(std::integral_constant<int, 48>{});
  else                 goSolo(std::integral_constant<int, BK>{});
  return true;
#endif
}
#endif  // FL90_LONG_PART == 1

#if FL90_LONG_PART == 2
// OPUS 5b41766c / 85fa174e: 8-bit R=4 rows x TQ=2 query tiles (5.0 KiB/unit, NST=4, QSLOTS=2, ODD_SOLO, HACC_PV).
template <int LAST, bool ROW_HEADS, int EXP_FMA = 0, bool ODD_SOLO = false, bool HACC_PV = false>
#if LF_FLASH90_LONG_RCP
__global__ void __launch_bounds__(640, 1) streamRows8_4x2K(const __grid_constant__ Params p, const __grid_constant__ ItemDiv4x div) {
#else
__global__ void __launch_bounds__(640, 1) streamRows8_4x2K(const __grid_constant__ Params p) {
#endif
#if LF_FL90
  constexpr int D = 32, NST = 4, QSLOTS = 2;
  constexpr int K_BLK = 4 * BK * D;
  constexpr int V_BLK = 4 * BK * D * 2;
  constexpr int STG = 2 * BIAS_B + K_BLK + V_BLK;
  constexpr int Q_TILE = 4 * BQ * D;
  constexpr int Q_PAIR = 2 * Q_TILE;
  constexpr int O_ONES = NST * STG;
  constexpr int O_Q = O_ONES + 2048;
  constexpr int O_BARS = O_Q + QSLOTS * Q_PAIR;
  constexpr int TOTAL_B = O_BARS + (2 * NST + 2 * QSLOTS) * 8;
  static_assert(TOTAL_B <= 232448, "streamRows8_4x2K smem");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full   = reinterpret_cast<uint64_t*>(smem + O_BARS);
  uint64_t* empty  = full + NST;
  uint64_t* qFull  = empty + NST;
  uint64_t* qEmpty = qFull + QSLOTS;
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  const int n = p.n, heads = p.heads, Wd = heads * D, tiles = (n + BK - 1) / BK;
  const int qt1 = (n + BQ - 1) / BQ, qtp = (qt1 + 1) / 2, rg4 = (p.rows + 3) / 4;
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 16); }
    for (int s = 0; s < QSLOTS; ++s) { barInit(qFull + s, 1); barInit(qEmpty + s, 16); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  const uint32_t onesH2 = HACC_PV ? asU32(__float2half2_rn(1.f / p.outSc)) : 0x3c003c00u;
  if (tid < 512) reinterpret_cast<uint32_t*>(smem + O_ONES)[tid] = onesH2;
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
#if LF_FLASH90_LONG_RCP
  const int G = (int)gridDim.x;
  auto itemAt = [&](int k, int& q0, int& row0, int& h) -> bool {
    const int sm = (int)div.rotMode;
    int b;
    if (sm == 0) b = (int)blockIdx.x;
    else if (sm == 1) b = (int)blockIdx.x ^ (k & 1);
    else {
      const uint32_t t = (uint32_t)((int)blockIdx.x + k * (sm == 2 ? 1 : 3));
      b = (int)(t - __umulhi(t + 1u, div.invG) * (uint32_t)G);
    }
    const int item = b + k * G;
    if (item >= p.items) return false;
    const uint32_t grp = __umulhi((uint32_t)item + 1u, div.invQ);
    const int qi = item - (int)grp * qtp;
#if LF_FL90_4X2_UNIFIED
    if constexpr (!HACC_PV) {
      if (p.rowHeads) {
        const int rg = (heads == 4) ? (int)(grp >> 2) : (int)__umulhi(grp + 1u, div.invH);
        h = (int)grp - rg * heads;
        row0 = rg * 4;
      } else {
        h = (int)__umulhi(grp + 1u, div.invRg);
        row0 = ((int)grp - h * rg4) * 4;
      }
    } else if constexpr (ROW_HEADS) {
      const int rg = (heads == 4) ? (int)(grp >> 2) : (int)__umulhi(grp + 1u, div.invH);
      h = (int)grp - rg * heads;
      row0 = rg * 4;
    } else {
      h = (int)__umulhi(grp + 1u, div.invRg);
      row0 = ((int)grp - h * rg4) * 4;
    }
#else
    if constexpr (ROW_HEADS) {
      const int rg = (heads == 4) ? (int)(grp >> 2) : (int)__umulhi(grp + 1u, div.invH);
      h = (int)grp - rg * heads;
      row0 = rg * 4;
    } else {
      h = (int)__umulhi(grp + 1u, div.invRg);
      row0 = ((int)grp - h * rg4) * 4;
    }
#endif
    q0 = qi * (2 * BQ);
    return true;
  };
#else
  auto gcdInt = [](int a, int b) { while (b) { int t = a % b; a = b; b = t; } return a; };
  const int G = (int)gridDim.x;
  const int soloMode = (!ODD_SOLO || gcdInt(G, qtp) == 1) ? 0
                     : (gcdInt(G, qtp) == 2 && ((G & 1) == 0) && ((qtp & 3) == 2)) ? 1
                     : (gcdInt(G + 1, qtp) == 1) ? 2 : 3;
  auto itemAt = [&](int k, int& q0, int& row0, int& h) -> bool {
    const int b = (soloMode == 0) ? (int)blockIdx.x
                : (soloMode == 1) ? ((int)blockIdx.x ^ (k & 1))
                : (((int)blockIdx.x + k * (soloMode == 2 ? 1 : 3)) % G);
    const int item = b + k * G;
    if (item >= p.items) return false;
#if LF_FL90_4X2_UNIFIED
    if constexpr (!HACC_PV) {
      if (p.rowHeads) {
        const int rg = item / (heads * qtp), rem = item - rg * (heads * qtp);
        h = rem / qtp;
        q0 = (rem - h * qtp) * (2 * BQ);
        row0 = rg * 4;
      } else {
        const int hq = rg4 * qtp;
        h = item / hq;
        const int rem = item - h * hq, rg = rem / qtp;
        q0 = (rem - rg * qtp) * (2 * BQ);
        row0 = rg * 4;
      }
    } else if constexpr (ROW_HEADS) {
      const int rg = item / (heads * qtp), rem = item - rg * (heads * qtp);
      h = rem / qtp;
      q0 = (rem - h * qtp) * (2 * BQ);
      row0 = rg * 4;
    } else {
      const int hq = rg4 * qtp;
      h = item / hq;
      const int rem = item - h * hq, rg = rem / qtp;
      q0 = (rem - rg * qtp) * (2 * BQ);
      row0 = rg * 4;
    }
#else
    if constexpr (ROW_HEADS) {
      const int rg = item / (heads * qtp), rem = item - rg * (heads * qtp);
      h = rem / qtp;
      q0 = (rem - h * qtp) * (2 * BQ);
      row0 = rg * 4;
    } else {
      const int hq = rg4 * qtp;
      h = item / hq;
      const int rem = item - h * hq, rg = rem / qtp;
      q0 = (rem - rg * qtp) * (2 * BQ);
      row0 = rg * 4;
    }
#endif
    return true;
  };
#endif
  if (wg == 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    if ((tid & 127) == 0) {
      auto issueQ = [&](int kk) {
        int q0, row0, h;
        if (!itemAt(kk, q0, row0, h)) return;
        const int qs = kk & 1;
        if (kk >= QSLOTS) barWait(qEmpty + qs, ((uint32_t)(kk >> 1) - 1u) & 1u);
        const uint32_t dst = su(smem) + O_Q + (uint32_t)qs * Q_PAIR;
        if constexpr (ODD_SOLO) {
          const bool soloQ = (q0 + BQ >= n);
          barExpect(qFull + qs, soloQ ? Q_TILE : Q_PAIR);
          tma3(dst, &p.mq8, qFull + qs, h * D, q0, row0);
          if (!soloQ) tma3(dst + Q_TILE, &p.mq8, qFull + qs, h * D, q0 + BQ, row0);
        } else {
          const int q1 = (q0 + BQ < n) ? (q0 + BQ) : q0;
          barExpect(qFull + qs, Q_PAIR);
          tma3(dst,          &p.mq8, qFull + qs, h * D, q0, row0);
          tma3(dst + Q_TILE, &p.mq8, qFull + qs, h * D, q1, row0);
        }
      };
      issueQ(0);
      uint32_t u = 0;
      int q0, row0, h;
      for (int k = 0; itemAt(k, q0, row0, h); ++k) {
        issueQ(k + 1);
        const bool solo = ODD_SOLO && (q0 + BQ >= n);
        const int q1 = (q0 + BQ < n) ? (q0 + BQ) : q0;
        const uint32_t stgBytes = solo ? (uint32_t)(STG - BIAS_B) : (uint32_t)STG;
#pragma unroll 1
        for (int t = 0; t < tiles; ++t, ++u) {
          const int s = (int)(u & 3u);
          if (u >= NST) barWait(empty + s, ((u >> 2) - 1u) & 1u);
          const uint32_t st = su(smem) + (uint32_t)s * STG;
          barExpect(full + s, stgBytes);
          tma3(st,                    &p.mb,  full + s, t * BK,        q0,     h);
          if (!solo) tma3(st + BIAS_B, &p.mb, full + s, t * BK,        q1,     h);
          tma3(st + 2 * BIAS_B,       &p.mk8, full + s, 2 * Wd + h*D,  t * BK, row0);
          tma3(st + 2 * BIAS_B+K_BLK, &p.mq,  full + s, 2 * Wd + h*D,  t * BK, row0);
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const int brow = warp * 16 + (lane & 15), bkb = lane >> 4;
  const uint32_t smBase = su(smem);
  const uint32_t bBase0 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(0 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase1 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(2 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase2 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(4 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase3 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(6 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t qBaseAddr = __shfl_sync(~0u, smBase + O_Q + (uint32_t)wg * 2048u, 0);
  const uint32_t k0Stage = __shfl_sync(~0u, smBase + (uint32_t)(2 * BIAS_B + wg * 2048u), 0);
  const uint32_t v0Stage = __shfl_sync(~0u, smBase + (uint32_t)(2 * BIAS_B + K_BLK + wg * 4096u), 0);
  const uint32_t kd0Lo = (uint32_t)desc32(k0Stage);
  const uint32_t startBaseS = __shfl_sync(~0u, (v0Stage >> 4) + ((su(smem + O_ONES) - v0Stage) << 12), 0);
  const uint32_t startStepS = ((uint32_t)STG >> 4) - ((uint32_t)STG << 12);
  constexpr uint64_t KD32_HI = ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62);
  uint32_t u = 0;
  int q0, row0, h;
  for (int k = 0; itemAt(k, q0, row0, h); ++k) {
    const int qSlot = k & 1;
    barWait(qFull + qSlot, (uint32_t)(k >> 1) & 1u);
    const uint32_t q0Addr = qBaseAddr + (uint32_t)qSlot * Q_PAIR;
    const uint32_t q1Addr = q0Addr + Q_TILE;
    using Acc = PvAcc<HACC_PV>;
    auto fenceAcc = [&](Acc& a) {
      if constexpr (HACC_PV) { fenceR(a.o); fenceR(a.l); } else { fenceF(a.o); fenceF(a.l); }
    };
    auto writeOut = [&](int qOff, const Acc& a, __half2 peaks) {
      const bool live = row0 + wg < p.rows;
      float inv0, inv1;
      if constexpr (HACC_PV) {
        inv0 = 1.f / __low2float(asH2(a.l[0]));
        inv1 = 1.f / __low2float(asH2(a.l[1]));
      } else {
        inv0 = 1.f / a.l[0]; inv1 = 1.f / a.l[2];
      }
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const float inv = side ? inv1 : inv0;
        const int i = qOff + warp * 16 + side * 8 + g;
        uint32_t r[4];
#pragma unroll
        for (int et = 0; et < 4; ++et) {
          if constexpr (HACC_PV) {
            const float2 f = __half22float2(asH2(a.o[2 * et + side]));
            r[et] = asU32(__floats2half2_rn(f.x * inv, f.y * inv));
          } else {
            const int pos = 4 * et + 2 * side;
            r[et] = asU32(__floats2half2_rn(a.o[pos] * inv, a.o[pos + 1] * inv));
          }
        }
        const uint32_t s01 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[0] : r[1], 1);
        const uint32_t s23 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[2] : r[3], 1);
        const uint32_t p0 = (tig & 1) ? s01 : r[0], p1 = (tig & 1) ? r[1] : s01;
        const uint32_t q0v = (tig & 1) ? s23 : r[2], q1v = (tig & 1) ? r[3] : s23;
        const uint32_t u0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p0 : q0v, 2);
        const uint32_t u1 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p1 : q1v, 2);
        if (live && i < n) {
          const uint4 out4 = (tig & 2) ? make_uint4(u0, u1, q0v, q1v) : make_uint4(p0, p1, u0, u1);
          *reinterpret_cast<uint4*>(reinterpret_cast<half*>(p.out) + (size_t)(row0 + wg) * p.outRowStride
                                    + (size_t)i * p.outPosStride + h * D + tig * 8) = out4;
          if constexpr (HACC_PV) {
            uint32_t ov = (a.l[side] & 0x7c007c00u) + 0x04000400u;
#pragma unroll
            for (int et = 0; et < 4; ++et) { ov |= (a.o[2 * et + side] & 0x7c007c00u) + 0x04000400u; }
            if constexpr (EXP_FMA == 18) { ov |= __hgtu2_mask(peaks, __float2half2_rn(65472.f)) & (side ? 0x80000000u : 0x8000u); }
            if ((ov & 0x80008000u) != 0u && p.pvOvf) { atomicExch(p.pvOvf, 1u); }
          }
        }
      }
    };
    constexpr auto W64 = std::integral_constant<int, 64>{};
    constexpr int LAST_W = (LAST == 0) ? 64 : LAST;
    constexpr auto WL  = std::integral_constant<int, LAST_W>{};
    if constexpr (ODD_SOLO) {
      if (q0 + BQ >= n) {
        const uint64_t qd0 = desc32(q0Addr);
        Acc as{};
        __half2 ps = __float2half2_rn(-65504.f), ts = __float2half2_rn(-65504.f);
        uint32_t c0[16], c1[16];
        auto loadQK0 = [&](int t, int s, uint32_t ph, uint32_t (&S)[16], auto widthTag, auto lastTag) {
          constexpr int N = decltype(widthTag)::value;
          constexpr bool IS_LAST = decltype(lastTag)::value;
          barWait(full + s, ph);
          const uint32_t bStg = (uint32_t)s * STG;
          auto loadB = [&](int off, uint32_t addr) {
            uint32_t r4[4]; ldsm4x(r4, addr);
            S[off] = r4[0]; S[off + 1] = r4[1]; S[off + 2] = r4[2]; S[off + 3] = r4[3];
          };
          loadB(0, bBase0 + bStg);
          if constexpr (N >= 32) loadB(4, bBase1 + bStg);
          if constexpr (N >= 48) loadB(8, bBase2 + bStg);
          if constexpr (N >= 64) loadB(12, bBase3 + bStg);
          if constexpr (IS_LAST) {
            const int baseJ = t * BK + 2 * tig;
            constexpr int NB0 = (LAST == 0) ? 0 : (N / 8 - 2);
#pragma unroll
            for (int nb = NB0; nb < N / 8; ++nb) {
              const int j = baseJ + nb * 8;
              if (j + 1 >= n) {
                if (j >= n) { S[2 * nb] = 0xfc00fc00u; S[2 * nb + 1] = 0xfc00fc00u; }
                else { S[2 * nb] = (S[2 * nb] & 0xffffu) | 0xfc000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
              }
            }
          }
          fenceR(S); wgFence();
          const uint64_t kd = KD32_HI | (uint64_t)(kd0Lo + (uint32_t)s * (STG >> 4));
          if constexpr (N == 16) mmaS8Tail_SS(S, qd0, kd);
          else if constexpr (N == 32) mmaS8Half_SS(S, qd0, kd);
          else if constexpr (N == 48) mmaS8_48_SS(S, qd0, kd);
          else mmaS8_SS(S, qd0, kd);
          wgCommit();
        };
        auto softmaxPV0 = [&](int s, uint32_t (&S)[16], auto firstTag, auto widthTag) {
          constexpr bool IS_FIRST = decltype(firstTag)::value;
          constexpr int N = decltype(widthTag)::value;
          constexpr bool shift6 = (EXP_FMA == 2 || EXP_FMA == 3);
          __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
          for (int nb = 1; nb < N / 8; ++nb) {
            if constexpr (EXP_FMA == 18) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
            else                         { x0 = __hmax2(x0, asH2(S[2 * nb]));     x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
          }
          const uint32_t over0 = (EXP_FMA == 18) ? (__hgtu2_mask(x0, __low2half2(ts)) | __hgtu2_mask(x1, __high2half2(ts)))
                                                 : (__hgt2_mask(x0, __low2half2(ts))  | __hgt2_mask(x1, __high2half2(ts)));
          if (IS_FIRST || __any_sync(~0u, over0)) {
            __half2 both = (EXP_FMA == 18) ? __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1))
                                           : __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
            both = (EXP_FMA == 18) ? __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1)) : __hmax2(both, __shfl_xor_sync(~0u, both, 1));
            both = (EXP_FMA == 18) ? __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2)) : __hmax2(both, __shfl_xor_sync(~0u, both, 2));
            if constexpr (!HACC_PV && shift6) both = __hsub2(both, __float2half2_rn(6.0f));
            both = (EXP_FMA == 18) ? __hmax2_nan(both, ps) : __hmax2(both, ps);
            const float2 nf = __half22float2(both);
            if constexpr (!IS_FIRST) {
              const float2 of = __half22float2(ps);
              const float c0s = exp2f(of.x - nf.x), c1s = exp2f(of.y - nf.y);
              if constexpr (HACC_PV) {
                const __half2 c0h = __float2half2_rn(c0s), c1h = __float2half2_rn(c1s);
#pragma unroll
                for (int et = 0; et < 4; ++et) {
                  as.o[2 * et + 0] = asU32(__hmul2(asH2(as.o[2 * et + 0]), c0h));
                  as.o[2 * et + 1] = asU32(__hmul2(asH2(as.o[2 * et + 1]), c1h));
                }
                as.l[0] = asU32(__hmul2(asH2(as.l[0]), c0h));
                as.l[1] = asU32(__hmul2(asH2(as.l[1]), c1h));
              } else {
#pragma unroll
                for (int et = 0; et < 4; ++et) { as.o[4 * et] *= c0s; as.o[4 * et + 1] *= c0s; as.o[4 * et + 2] *= c1s; as.o[4 * et + 3] *= c1s; }
                as.l[0] *= c0s; as.l[1] *= c0s; as.l[2] *= c1s; as.l[3] *= c1s;
              }
            }
            constexpr float thOff = HACC_PV ? 8.5f : (shift6 ? 14.f : 8.f);
            ts = __halves2half2(__float2half_rd(nf.x + thOff), __float2half_rd(nf.y + thOff));
            ps = both;
          }
          const __half2 p0 = __low2half2(ps), p1 = __high2half2(ps);
          const uint32_t start = startBaseS + (uint32_t)s * startStepS;
          fenceAcc(as);
          auto doKk = [&](auto kkTag) {
            constexpr int kk = decltype(kkTag)::value;
            const uint32_t d0 = asU32(__hsub2(asH2(S[4 * kk + 0]), p0));
            const uint32_t d1 = asU32(__hsub2(asH2(S[4 * kk + 1]), p1));
            const uint32_t d2 = asU32(__hsub2(asH2(S[4 * kk + 2]), p0));
            const uint32_t d3 = asU32(__hsub2(asH2(S[4 * kk + 3]), p1));
            S[4 * kk + 0] = evalExpH2<EXP_FMA, kk, 0>(d0);
            S[4 * kk + 2] = evalExpH2<EXP_FMA, kk, 2>(d2);
            S[4 * kk + 1] = evalExpH2<EXP_FMA, kk, 1>(d1);
            S[4 * kk + 3] = evalExpH2<EXP_FMA, kk, 3>(d3);
            asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
            wgFence();
            const uint64_t vd = (2ull << 62) | (32ull << 32) | (start + (uint32_t)kk * (64u - (64u << 16)));
            if constexpr (HACC_PV) mmaOL_H(as.l, as.o, S + 4 * kk, vd);
            else                   mmaOL(as.l, as.o, S + 4 * kk, vd);
          };
          doKk(std::integral_constant<int, 0>{});
          if constexpr (N >= 32) doKk(std::integral_constant<int, 1>{});
          if constexpr (N >= 48) doKk(std::integral_constant<int, 2>{});
          if constexpr (N >= 64) doKk(std::integral_constant<int, 3>{});
          wgCommit();
        };
        int curS = (int)(u & 3u);
        uint32_t curPh = (u >> 2) & 1u;
        loadQK0(0, curS, curPh, c0, W64, std::false_type{});
        wgWait0();
        fenceR(c0);
        auto runSolo = [&](int t, auto firstTag, auto curW, auto hasNext, auto nxtW, auto nxtLast) {
          if constexpr (!decltype(hasNext)::value) {
            if (lane == 0) barArrive(qEmpty + qSlot);
          }
          softmaxPV0(curS, c0, firstTag, curW);
          if constexpr (decltype(hasNext)::value) {
            const int nxtS = (curS + 1) & 3;
            const uint32_t nxtPh = curPh ^ (uint32_t)(nxtS == 0);
            loadQK0(t + 1, nxtS, nxtPh, c1, nxtW, nxtLast);
            asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
            fenceR(c0); fenceAcc(as);
            readsDone(); if (lane == 0) barArrive(empty + curS);
            wgWait0();
            fenceR(c1);
#pragma unroll
            for (int i = 0; i < 16; ++i) c0[i] = c1[i];
            curS = nxtS; curPh = nxtPh;
          } else {
            wgWait0();
            fenceR(c0); fenceAcc(as);
            readsDone(); if (lane == 0) barArrive(empty + curS);
          }
        };
        runSolo(0, std::true_type{}, W64, std::true_type{}, W64, std::false_type{});
        ++u;
#pragma unroll 1
        for (int t = 1; t < tiles - 2; ++t, ++u)
          runSolo(t, std::false_type{}, W64, std::true_type{}, W64, std::false_type{});
        runSolo(tiles - 2, std::false_type{}, W64, std::true_type{}, WL, std::true_type{});
        ++u;
        runSolo(tiles - 1, std::false_type{}, WL, std::false_type{}, WL, std::true_type{});
        ++u;
        writeOut(q0, as, ps);
        continue;
      }
    }
    const uint64_t qd0 = desc32(q0Addr), qd1 = desc32(q1Addr);
    Acc a0{}, a1{};
    __half2 peaks0 = __float2half2_rn(-65504.f), thresh0 = __float2half2_rn(-65504.f);
    __half2 peaks1 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
    auto loadQK_Q = [&](int tq, int t, int s, uint32_t ph, uint32_t (&S)[16], auto widthTag, auto lastTag) {
      constexpr int N = decltype(widthTag)::value;
      constexpr bool IS_LAST = decltype(lastTag)::value;
      if (tq == 0) barWait(full + s, ph);
      const uint32_t bStg = (uint32_t)s * STG + (uint32_t)tq * BIAS_B;
      auto loadB = [&](int off, uint32_t addr) {
        uint32_t r4[4]; ldsm4x(r4, addr);
        S[off] = r4[0]; S[off + 1] = r4[1]; S[off + 2] = r4[2]; S[off + 3] = r4[3];
      };
      loadB(0, bBase0 + bStg);
      if constexpr (N >= 32) loadB(4, bBase1 + bStg);
      if constexpr (N >= 48) loadB(8, bBase2 + bStg);
      if constexpr (N >= 64) loadB(12, bBase3 + bStg);
      if constexpr (IS_LAST) {
        const int baseJ = t * BK + 2 * tig;
        constexpr int NB0 = (LAST == 0) ? 0 : (N / 8 - 2);
#pragma unroll
        for (int nb = NB0; nb < N / 8; ++nb) {
          const int j = baseJ + nb * 8;
          if (j + 1 >= n) {
            if (j >= n) { S[2 * nb] = 0xfc00fc00u; S[2 * nb + 1] = 0xfc00fc00u; }
            else { S[2 * nb] = (S[2 * nb] & 0xffffu) | 0xfc000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
          }
        }
      }
      fenceR(S); wgFence();
      const uint64_t kd = KD32_HI | (uint64_t)(kd0Lo + (uint32_t)s * (STG >> 4));
      const uint64_t qa = tq == 0 ? qd0 : qd1;
      if constexpr (N == 16) mmaS8Tail_SS(S, qa, kd);
      else if constexpr (N == 32) mmaS8Half_SS(S, qa, kd);
      else if constexpr (N == 48) mmaS8_48_SS(S, qa, kd);
      else mmaS8_SS(S, qa, kd);
      wgCommit();
    };
    auto softmaxPV = [&](int s, uint32_t (&S)[16], Acc& a,
                         __half2& peaks, __half2& threshold, auto firstTag, auto widthTag) {
      constexpr bool IS_FIRST = decltype(firstTag)::value;
      constexpr int N = decltype(widthTag)::value;
      constexpr bool shift6 = (EXP_FMA == 2 || EXP_FMA == 3);
      __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
      for (int nb = 1; nb < N / 8; ++nb) {
        if constexpr (EXP_FMA == 18) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
        else                         { x0 = __hmax2(x0, asH2(S[2 * nb]));     x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
      }
      const uint32_t over = (EXP_FMA == 18) ? (__hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))
                                            : (__hgt2_mask(x0, __low2half2(threshold))  | __hgt2_mask(x1, __high2half2(threshold)));
      if (IS_FIRST || __any_sync(~0u, over)) {
        __half2 both = (EXP_FMA == 18) ? __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1))
                                       : __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
        both = (EXP_FMA == 18) ? __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1)) : __hmax2(both, __shfl_xor_sync(~0u, both, 1));
        both = (EXP_FMA == 18) ? __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2)) : __hmax2(both, __shfl_xor_sync(~0u, both, 2));
        if constexpr (!HACC_PV && shift6) both = __hsub2(both, __float2half2_rn(6.0f));
        both = (EXP_FMA == 18) ? __hmax2_nan(both, peaks) : __hmax2(both, peaks);
        const float2 nf = __half22float2(both);
        if constexpr (!IS_FIRST) {
          const float2 of = __half22float2(peaks);
          const float c0 = exp2f(of.x - nf.x), c1 = exp2f(of.y - nf.y);
          if constexpr (HACC_PV) {
            const __half2 c0h = __float2half2_rn(c0), c1h = __float2half2_rn(c1);
#pragma unroll
            for (int et = 0; et < 4; ++et) {
              a.o[2 * et + 0] = asU32(__hmul2(asH2(a.o[2 * et + 0]), c0h));
              a.o[2 * et + 1] = asU32(__hmul2(asH2(a.o[2 * et + 1]), c1h));
            }
            a.l[0] = asU32(__hmul2(asH2(a.l[0]), c0h));
            a.l[1] = asU32(__hmul2(asH2(a.l[1]), c1h));
          } else {
#pragma unroll
            for (int et = 0; et < 4; ++et) { a.o[4 * et] *= c0; a.o[4 * et + 1] *= c0; a.o[4 * et + 2] *= c1; a.o[4 * et + 3] *= c1; }
            a.l[0] *= c0; a.l[1] *= c0; a.l[2] *= c1; a.l[3] *= c1;
          }
        }
        constexpr float thOff = HACC_PV ? 8.5f : (shift6 ? 14.f : 8.f);
        threshold = __halves2half2(__float2half_rd(nf.x + thOff), __float2half_rd(nf.y + thOff));
        peaks = both;
      }
      const __half2 p0 = __low2half2(peaks), p1 = __high2half2(peaks);
      const uint32_t start = startBaseS + (uint32_t)s * startStepS;
      fenceAcc(a);
      auto doKk = [&](auto kkTag) {
        constexpr int kk = decltype(kkTag)::value;
        const uint32_t d0 = asU32(__hsub2(asH2(S[4 * kk + 0]), p0));
        const uint32_t d1 = asU32(__hsub2(asH2(S[4 * kk + 1]), p1));
        const uint32_t d2 = asU32(__hsub2(asH2(S[4 * kk + 2]), p0));
        const uint32_t d3 = asU32(__hsub2(asH2(S[4 * kk + 3]), p1));
        S[4 * kk + 0] = evalExpH2<EXP_FMA, kk, 0>(d0);
        S[4 * kk + 2] = evalExpH2<EXP_FMA, kk, 2>(d2);
        S[4 * kk + 1] = evalExpH2<EXP_FMA, kk, 1>(d1);
        S[4 * kk + 3] = evalExpH2<EXP_FMA, kk, 3>(d3);
        asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
        wgFence();
        const uint64_t vd = (2ull << 62) | (32ull << 32) | (start + (uint32_t)kk * (64u - (64u << 16)));
        if constexpr (HACC_PV) mmaOL_H(a.l, a.o, S + 4 * kk, vd);
        else                   mmaOL(a.l, a.o, S + 4 * kk, vd);
      };
      doKk(std::integral_constant<int, 0>{});
      if constexpr (N >= 32) doKk(std::integral_constant<int, 1>{});
      if constexpr (N >= 48) doKk(std::integral_constant<int, 2>{});
      if constexpr (N >= 64) doKk(std::integral_constant<int, 3>{});
      wgCommit();
    };
    uint32_t carry[16], next[16];
    int curS = (int)(u & 3u);
    uint32_t curPh = (u >> 2) & 1u;
    loadQK_Q(0, 0, curS, curPh, carry, W64, std::false_type{});
    wgWait0();
    fenceR(carry);
    auto runStep = [&](int t, auto firstTag, auto curW, auto curLast, auto hasNext, auto nxtW, auto nxtLast) {
      softmaxPV(curS, carry, a0, peaks0, thresh0, firstTag, curW);
      loadQK_Q(1, t, curS, curPh, next, curW, curLast);
      wgWait0();
      fenceR(carry); fenceR(next); fenceAcc(a0);
      if constexpr (!decltype(hasNext)::value) {
        if (lane == 0) barArrive(qEmpty + qSlot);
      }
      softmaxPV(curS, next, a1, peaks1, thresh1, firstTag, curW);
      if constexpr (decltype(hasNext)::value) {
        const int nxtS = (curS + 1) & 3;
        const uint32_t nxtPh = curPh ^ (uint32_t)(nxtS == 0);
        loadQK_Q(0, t + 1, nxtS, nxtPh, carry, nxtW, nxtLast);
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        fenceR(next); fenceAcc(a1);
        readsDone(); if (lane == 0) barArrive(empty + curS);
        wgWait0();
        fenceR(carry);
        curS = nxtS; curPh = nxtPh;
      } else {
        wgWait0();
        fenceR(next); fenceAcc(a1);
        readsDone(); if (lane == 0) barArrive(empty + curS);
      }
    };
    runStep(0, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
    ++u;
#pragma unroll 1
    for (int t = 1; t < tiles - 2; ++t, ++u)
      runStep(t, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
    runStep(tiles - 2, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{});
    ++u;
    runStep(tiles - 1, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{});
    ++u;
    writeOut(q0,      a0, peaks0);
    writeOut(q0 + BQ, a1, peaks1);
  }
#endif
}

bool launchStreamRows8_4x2TU(const Params& p, int sms, int last, bool rowHeads, bool oddSolo,
                             int haccMode, cudaStream_t stream, bool usePdl) {
  static constexpr int s8EfEnv = -1;
  const bool flHacc = (haccMode == 1 || haccMode == 2);
  // stream8(n) requires n >= 449 (qt1 >= 8 == STREAM_4X4_QT), so pvHaccPlan always sets use4x3=true
  // unless PV_HACC_OFF/HOLD (mode==0). Thus 8-bit 4x2 is only ever reached with haccMode == 0.
  if (flHacc) { fprintf(stderr, "flash90_long: unreachable 8b 4x2 with haccMode=%d (n=%d)\n", haccMode, p.n); exit(1); }
  constexpr size_t SMEM = 198752;
#if LF_FLASH90_LONG_RCP
  const int qt1 = (p.n + BQ - 1) / BQ, qtp = (qt1 + 1) / 2;
  const int G = std::min(p.items, sms);
  const int sm = (!oddSolo || G <= 1 || gcdInt4x(G, qtp) == 1) ? 0
               : (gcdInt4x(G, qtp) == 2 && ((G & 1) == 0) && ((qtp & 3) == 2)) ? 1
               : (gcdInt4x(G + 1, qtp) == 1) ? 2 : 3;
  ItemDiv4x div{};
  if (!buildItemDiv4x(p, sms, qtp, sm, false, div)) return false;
#endif
#if LF_FL90_4X2_UNIFIED
  Params pr = p;
  pr.rowHeads = rowHeads;
  auto goU8 = [&](auto efTag) {
    constexpr int EF = decltype(efTag)::value;
    auto kernel = streamRows8_4x2K<0, true, EF, true, false>;
    static thread_local bool ready = false;
    setSmemOnce(kernel, ready, SMEM);
#if LF_FLASH90_LONG_RCP
    launchPdlDiv(kernel, dim3((unsigned)std::min(pr.items, sms)), dim3(640), SMEM, pr, div, stream, usePdl);
#else
    launchPdl(kernel, dim3((unsigned)std::min(pr.items, sms)), dim3(640), SMEM, pr, stream, usePdl);
#endif
  };
  constexpr int EF_NOHACC = (s8EfEnv >= 0) ? s8EfEnv : 14;
  if (p.approx) goU8(std::integral_constant<int, EF_NOHACC>{});
  else          goU8(std::integral_constant<int, 0>{});
  return true;
#else
  auto go = [&](auto lastTag, auto rhTag, auto efTag, auto soloTag) {
    constexpr int L = decltype(lastTag)::value, EF = decltype(efTag)::value;
    constexpr bool RH = decltype(rhTag)::value, SOLO = decltype(soloTag)::value;
    auto kernel = streamRows8_4x2K<L, RH, EF, SOLO, false>;
    static thread_local bool ready = false;
    setSmemOnce(kernel, ready, SMEM);
#if LF_FLASH90_LONG_RCP
    launchPdlDiv(kernel, dim3((unsigned)std::min(p.items, sms)), dim3(640), SMEM, p, div, stream, usePdl);
#else
    launchPdl(kernel, dim3((unsigned)std::min(p.items, sms)), dim3(640), SMEM, p, stream, usePdl);
#endif
  };
  constexpr int EF_NOHACC = (s8EfEnv >= 0) ? s8EfEnv : 14;
  auto goEf = [&](auto lastTag, auto rhTag, auto soloTag) {
    if (p.approx) go(lastTag, rhTag, std::integral_constant<int, EF_NOHACC>{}, soloTag);
    else          go(lastTag, rhTag, std::integral_constant<int, 0>{},         soloTag);
  };
  auto goRh = [&](auto lastTag, auto soloTag) {
    if (rowHeads) goEf(lastTag, std::true_type{}, soloTag);
    else          goEf(lastTag, std::false_type{}, soloTag);
  };
  auto goSolo = [&](auto lastTag) {
    if (oddSolo) goRh(lastTag, std::true_type{});
    else         goRh(lastTag, std::false_type{});
  };
  if (last <= 16)      goSolo(std::integral_constant<int, 16>{});
  else if (last <= 32) goSolo(std::integral_constant<int, 32>{});
  else if (last <= 48) goSolo(std::integral_constant<int, 48>{});
  else                 goSolo(std::integral_constant<int, BK>{});
  return true;
#endif
}
#endif  // FL90_LONG_PART == 2

#if FL90_LONG_PART == 0
void launchStreamRows8TU(const Params& p, int, int, int, bool, bool, cudaStream_t, bool) {
  // Unreachable: flash90.cuh fixes s8_4x2Env = true and stream8(n) catches all sms >= 114, heads == 4, n >= 449 above it.
  fprintf(stderr, "flash90_long: unreachable launchStreamRows8TU (n=%d)\n", p.n);
  exit(1);
}

template <bool E8, int LAST, int TILES>
static void runLongBias(const Params& p, int sms, cudaStream_t stream, bool usePdl) {
  using Layout = RBLay<4, 3, 32, E8, false, E8, true, false, TILES, 0, !E8, false, true, false, 2, LAST>;
  static_assert(Layout::BYTES <= 232448, "flash90_long longBias smem");
  constexpr bool usePeaks = (TILES == 13);
  static constexpr int expFmaEnv = 2;
  auto goExp = [&](auto expTag) {
    constexpr int expFma = decltype(expTag)::value;
    auto kernel = flash90K<4, 3, half, 1, 32, E8, false, E8, true, true, false, LAST < BK, TILES, false, 0, LAST, !E8, false, true, false, false, usePeaks, expFma>;
    static thread_local bool ready = false;
    setSmemOnce(kernel, ready, Layout::BYTES);
    launchPdl(kernel, dim3((unsigned)sms), dim3(Layout::THREADS), Layout::BYTES, p, stream, usePdl);
  };
  if constexpr (usePeaks && LAST == 16) {
    if constexpr (expFmaEnv >= 2) goExp(std::integral_constant<int, 2>{});
    else if constexpr (expFmaEnv == 1) goExp(std::integral_constant<int, 1>{});
    else goExp(std::integral_constant<int, 0>{});
  } else {
    goExp(std::integral_constant<int, 0>{});
  }
}

void launchBalancedQueriesTU(const Params& p, int sms, bool e8, cudaStream_t stream, bool usePdl) {
  // Only reachable caller in flash90.cuh is long13Half (e8 == false, sms == 114, 769 <= n <= 784 => last <= 16);
  // the lbOn (false) and e8 (n > 512 after stream8 continue) sites are unreachable.
  const int last = (p.n - 1) % BK + 1;
  if (!e8 && last <= 16) {
    runLongBias<false, 16, 13>(p, sms, stream, usePdl);
    return;
  }
  fprintf(stderr, "flash90_long: unreachable launchBalancedQueriesTU (e8=%d, n=%d)\n", (int)e8, p.n);
  exit(1);
}

void launchKeepKVTU(const Params& p, bool e8, int, cudaStream_t, bool) {
  // Unreachable: e8=false has no caller, and e8=true (n=961..1024) sits after stream8(n) continue in flash90.cuh.
  fprintf(stderr, "flash90_long: unreachable launchKeepKVTU (e8=%d, n=%d)\n", (int)e8, p.n);
  exit(1);
}
#endif  // FL90_LONG_PART == 0

#if FL90_LONG_PART == 3
#if LF_PV_VSCALE_K > 0
// Unreachable when LF_PV_VSCALE_K > 0: pvHaccPlan fixes fl4x4Env=1, fl4x3Env=-1, mode4x3=2, long4x3On=true,
// and vScaleK >= 1, so use4x3 always implies use4x4 && mode == 2 && pShift == 0 (routed to 4x4, never 4x3).
bool launchStreamRows16_4x3TU(const Params&, int, int, bool, int, int, cudaStream_t, bool) { return false; }
bool launchStreamRows8_4x3TU(const Params&, int, int, bool, int, int, cudaStream_t, bool) { return false; }
#else
FL90_DEVI uint32_t expCarry2(uint32_t h2) { return (h2 & 0x7c007c00u) + 0x04000400u; }

struct PVAcc4x3 {
  uint32_t o[8] = {}, l[2] = {};
  FL90_DEVI uint32_t sideSum(const uint32_t* r, int side) const {
    return asU32(__hadd2(__hadd2(__hadd2(asH2(r[0]), asH2(r[1])), __hadd2(asH2(r[2]), asH2(r[3]))), asH2(l[side])));
  }
  FL90_DEVI void scale(float c0, float c1) {
    const __half2 c0h = __float2half2_rn(c0), c1h = __float2half2_rn(c1);
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      o[2 * et]     = asU32(__hmul2(asH2(o[2 * et]), c0h));
      o[2 * et + 1] = asU32(__hmul2(asH2(o[2 * et + 1]), c1h));
    }
    l[0] = asU32(__hmul2(asH2(l[0]), c0h));
    l[1] = asU32(__hmul2(asH2(l[1]), c1h));
  }
#if LF_FL90
  FL90_DEVI void fence() { fenceR(o); fenceR(l); }
  FL90_DEVI void mma(const uint32_t* a, uint64_t b) { mmaOL_H(l, o, a, b); }
#else
  FL90_DEVI void fence() {}
#endif
  FL90_DEVI float inv(int side, float num = 1.f) const { return num / __low2float(asH2(side ? l[1] : l[0])); }
  FL90_DEVI uint32_t packOut(int et, int side, float iv) const {
    const float2 fv = __half22float2(asH2(o[2 * et + side]));
    return asU32(__floats2half2_rn(fv.x * iv, fv.y * iv));
  }
};

// OPUS 669ce00a: 16-bit R=4 rows x TQ=3 query tiles (PV_HACC, NST=3, QSLOTS=1, 223,296 B SMEM).
template <int LAST, bool ROW_HEADS, int EXP_FMA = 16, int PEAK_SHIFT = 0>
#if LF_FLASH90_LONG_RCP
__global__ void __launch_bounds__(640, 1) streamRows16_4x3K(const __grid_constant__ Params p, const __grid_constant__ ItemDiv4x div) {
#else
__global__ void __launch_bounds__(640, 1) streamRows16_4x3K(const __grid_constant__ Params p) {
#endif
#if LF_FL90
  constexpr int D = 32, NST = 3, QSLOTS = 1;
  constexpr int KV_ROW = BK * D * 4;
  constexpr int STG = 3 * BIAS_B + 4 * KV_ROW;
  constexpr int Q_TILE = 4 * BQ * D * 2;
  constexpr int Q_TRIPLE = 3 * Q_TILE;
  constexpr int O_ONES = NST * STG;
  constexpr int O_Q = O_ONES + 2048;
  constexpr int O_BARS = O_Q + QSLOTS * Q_TRIPLE;
  constexpr int TOTAL_B = O_BARS + (2 * NST + 2 * QSLOTS) * 8;
  static_assert(TOTAL_B <= 232448, "streamRows16_4x3K smem");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full   = reinterpret_cast<uint64_t*>(smem + O_BARS);
  uint64_t* empty  = full + NST;
  uint64_t* qFull  = empty + NST;
  uint64_t* qEmpty = qFull + QSLOTS;
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  const int n = p.n, heads = p.heads, tiles = (n + BK - 1) / BK;
  const int qt1 = (n + BQ - 1) / BQ, rg4 = (p.rows + 3) / 4;
  const int nPair = (qt1 % 3 == 0) ? 0 : (qt1 % 3 == 2) ? 1 : 2;
  const int nTrip = (qt1 - 2 * nPair) / 3;
  const int qtp = nTrip + nPair;
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 16); }
    barInit(qFull, 1); barInit(qEmpty, 16);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (tid < 512) reinterpret_cast<uint32_t*>(smem + O_ONES)[tid] = 0x3c003c00u;
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
#if LF_FLASH90_LONG_RCP
  const int G = (int)gridDim.x;
  auto itemAt = [&](int k, int& q0, int& row0, int& h, bool& isPair) -> bool {
    const int rm = (int)div.rotMode;
    const uint32_t t = (uint32_t)((int)blockIdx.x + k * rm);
    const int b = (rm == 0) ? (int)blockIdx.x : (int)(t - __umulhi(t + 1u, div.invG) * (uint32_t)G);
    const int item = b + k * G;
    if (item >= p.items) return false;
    const uint32_t grp = __umulhi((uint32_t)item + 1u, div.invQ);
    const int qi = item - (int)grp * qtp;
    if constexpr (ROW_HEADS) {
      const int rg = (heads == 4) ? (int)(grp >> 2) : (int)__umulhi(grp + 1u, div.invH);
      h = (int)grp - rg * heads; row0 = rg * 4;
    } else {
      h = (int)__umulhi(grp + 1u, div.invRg);
      row0 = ((int)grp - h * rg4) * 4;
    }
    isPair = (qi >= nTrip);
    q0 = (isPair ? (nTrip * 3 + (qi - nTrip) * 2) : (qi * 3)) * BQ;
    return true;
  };
#else
  auto gcdInt = [](int a, int b) { while (b) { int t = a % b; a = b; b = t; } return a; };
  const int G = (int)gridDim.x;
  const int rotMode = (nPair == 0 || gcdInt(G, qtp) == 1) ? 0
                    : (gcdInt(G + 1, qtp) == 1) ? 1
                    : (gcdInt(G + 3, qtp) == 1) ? 3 : 5;
  auto itemAt = [&](int k, int& q0, int& row0, int& h, bool& isPair) -> bool {
    const int b = (rotMode == 0) ? (int)blockIdx.x : (((int)blockIdx.x + k * rotMode) % G);
    const int item = b + k * G;
    if (item >= p.items) return false;
    int qi;
    if constexpr (ROW_HEADS) {
      const int rg = item / (heads * qtp), rem = item - rg * (heads * qtp);
      h = rem / qtp; qi = rem - h * qtp; row0 = rg * 4;
    } else {
      const int hq = rg4 * qtp;
      h = item / hq; const int rem = item - h * hq, rg = rem / qtp;
      qi = rem - rg * qtp; row0 = rg * 4;
    }
    isPair = (qi >= nTrip);
    q0 = (isPair ? (nTrip * 3 + (qi - nTrip) * 2) : (qi * 3)) * BQ;
    return true;
  };
#endif
  if (wg == 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    if ((tid & 127) == 0) {
      uint32_t u = 0;
      int q0, row0, h; bool isPair;
      const uint32_t qDst = su(smem) + O_Q;
      for (int k = 0; itemAt(k, q0, row0, h, isPair); ++k) {
        if (k > 0) barWait(qEmpty, (uint32_t)((k - 1) & 1));
        barExpect(qFull, isPair ? (uint32_t)(2 * Q_TILE) : (uint32_t)Q_TRIPLE);
        tma3(qDst,          &p.mq8, qFull, h * D, q0,      row0);
        tma3(qDst + Q_TILE, &p.mq8, qFull, h * D, q0 + BQ, row0);
        if (!isPair) tma3(qDst + 2 * Q_TILE, &p.mq8, qFull, h * D, q0 + 2 * BQ, row0);
        const uint32_t stgBytes = isPair ? (uint32_t)(STG - BIAS_B) : (uint32_t)STG;
#pragma unroll 1
        for (int t = 0; t < tiles; ++t, ++u) {
          const int s = (int)(u % NST);
          if (u >= NST) barWait(empty + s, ((u / NST) - 1u) & 1u);
          const uint32_t st = su(smem) + (uint32_t)s * STG;
          barExpect(full + s, stgBytes);
          tma3(st,          &p.mb, full + s, t * BK, q0,      h);
          tma3(st + BIAS_B, &p.mb, full + s, t * BK, q0 + BQ, h);
          if (!isPair) tma3(st + 2 * BIAS_B, &p.mb, full + s, t * BK, q0 + 2 * BQ, h);
          asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes "
                       "[%0], [%1, {%3, %4, %5, %6}], [%2];\n"
                       :: "r"(st + 3 * BIAS_B), "l"(&p.mk8), "r"(su(full + s)),
                          "r"(h * D), "r"(t * BK), "r"(1), "r"(row0) : "memory");
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 15), bkb = lane >> 4;
  const uint32_t smBase = su(smem);
  const uint32_t bBase0 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(0 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase1 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(2 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase2 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(4 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase3 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(6 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t q0Off = O_Q + (uint32_t)wg * 4096u;
  const uint32_t q0Addr = __shfl_sync(~0u, smBase + q0Off, 0);
  const uint32_t q1Addr = q0Addr + Q_TILE, q2Addr = q0Addr + 2u * Q_TILE;
  const uint32_t k0Stage = __shfl_sync(~0u, smBase + (uint32_t)(3 * BIAS_B + wg * KV_ROW), 0);
  const uint32_t v0Stage = k0Stage + 4096u;
  const uint32_t kd0Lo = (uint32_t)desc64(k0Stage);
  const uint32_t startBaseS = __shfl_sync(~0u, (v0Stage >> 4) + ((su(smem + O_ONES) - v0Stage) << 12), 0);
  const uint32_t startStepS = ((uint32_t)STG >> 4) - ((uint32_t)STG << 12);
  constexpr uint64_t KD_HI = ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
  const uint64_t qd0_0 = desc64(q0Addr), qd0_1 = desc64(q0Addr + 32u);
  const uint64_t qd1_0 = desc64(q1Addr), qd1_1 = desc64(q1Addr + 32u);
  const uint64_t qd2_0 = desc64(q2Addr), qd2_1 = desc64(q2Addr + 32u);
  uint32_t u = 0;
  int q0, row0, h; bool isPair;
  for (int k = 0; itemAt(k, q0, row0, h, isPair); ++k) {
    barWait(qFull, (uint32_t)(k & 1));
    auto scaleQTile = [&](uint32_t byteOff) {
      half* qp = reinterpret_cast<half*>(smem + byteOff);
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const int r = warp * 16 + g + rr * 8;
        const int col = (tig ^ ((r >> 1) & 3)) * 8;
        uint4 v = *reinterpret_cast<const uint4*>(qp + r * D + tig * 8);
        uint32_t* u4 = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 f = __half22float2(asH2(u4[j]));
          if (p.qBias) { f.x += p.qBias[h * D + col + 2 * j]; f.y += p.qBias[h * D + col + 2 * j + 1]; }
          u4[j] = asU32(__floats2half2_rn(f.x * qs, f.y * qs));
        }
        *reinterpret_cast<uint4*>(qp + r * D + tig * 8) = v;
      }
    };
    scaleQTile(q0Off);
    scaleQTile(q0Off + Q_TILE);
    if (!isPair) scaleQTile(q0Off + 2u * Q_TILE);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
    auto writeOut = [&](int qOff, const PVAcc4x3& acc) {
      const bool live = row0 + wg < p.rows;
      const float inv0 = acc.inv(0, p.outSc), inv1 = acc.inv(1, p.outSc);
      uint32_t bad = 0u;
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const float inv = side ? inv1 : inv0;
        const int i = qOff + warp * 16 + side * 8 + g;
        uint32_t r[4];
#pragma unroll
        for (int et = 0; et < 4; ++et) { r[et] = acc.packOut(et, side, inv); }
        const uint32_t s01 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[0] : r[1], 1);
        const uint32_t s23 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[2] : r[3], 1);
        const uint32_t p0 = (tig & 1) ? s01 : r[0], p1 = (tig & 1) ? r[1] : s01;
        const uint32_t q0v = (tig & 1) ? s23 : r[2], q1v = (tig & 1) ? r[3] : s23;
        const uint32_t u0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p0 : q0v, 2);
        const uint32_t u1 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p1 : q1v, 2);
        if (live && i < n) {
          const uint4 out4 = (tig & 2) ? make_uint4(u0, u1, q0v, q1v) : make_uint4(p0, p1, u0, u1);
          *reinterpret_cast<uint4*>(reinterpret_cast<half*>(p.out) + (size_t)(row0 + wg) * p.outRowStride
                                    + (size_t)i * p.outPosStride + h * D + tig * 8) = out4;
          bad |= expCarry2(acc.sideSum(r, side));
        }
      }
      if ((bad & 0x80008000u) && p.pvOvf) { atomicExch(p.pvOvf, 1u); }
    };
    auto loadQK_Q = [&](int tq, int t, int s, uint32_t ph, uint32_t (&S)[16], auto widthTag, auto lastTag) {
      constexpr int N = decltype(widthTag)::value;
      constexpr bool IS_LAST = decltype(lastTag)::value;
      if (tq == 0) barWait(full + s, ph);
      const uint32_t bStg = (uint32_t)s * STG + (uint32_t)tq * BIAS_B;
      auto loadB = [&](int off, uint32_t addr) {
        uint32_t r4[4]; ldsm4x(r4, addr);
        S[off] = r4[0]; S[off + 1] = r4[1]; S[off + 2] = r4[2]; S[off + 3] = r4[3];
      };
      loadB(0, bBase0 + bStg);
      if constexpr (N >= 32) loadB(4, bBase1 + bStg);
      if constexpr (N >= 48) loadB(8, bBase2 + bStg);
      if constexpr (N >= 64) loadB(12, bBase3 + bStg);
      if constexpr (IS_LAST) {
        const int baseJ = t * BK + 2 * tig;
#pragma unroll
        for (int nb = N / 8 - 2; nb < N / 8; ++nb) {
          const int j = baseJ + nb * 8;
          if (j + 1 >= n) {
            if (j >= n) { S[2 * nb] = 0xfc00fc00u; S[2 * nb + 1] = 0xfc00fc00u; }
            else { S[2 * nb] = (S[2 * nb] & 0xffffu) | 0xfc000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
          }
        }
      }
      fenceR(S); wgFence();
      const uint32_t kdLo = kd0Lo + (uint32_t)s * (STG >> 4);
      const uint64_t kd0 = KD_HI | (uint64_t)kdLo, kd1 = KD_HI | (uint64_t)(kdLo + 2u);
      const uint64_t qa0 = (tq == 0) ? qd0_0 : ((tq == 1) ? qd1_0 : qd2_0);
      const uint64_t qa1 = (tq == 0) ? qd0_1 : ((tq == 1) ? qd1_1 : qd2_1);
      if constexpr (N == 16) { mmaSTail_SS(S, qa0, kd0); mmaSTail_SS(S, qa1, kd1); }
      else if constexpr (N == 32) { mmaSHalf_SS(S, qa0, kd0); mmaSHalf_SS(S, qa1, kd1); }
      else if constexpr (N == 48) { mmaS48_SS(S, qa0, kd0); mmaS48_SS(S, qa1, kd1); }
      else { mmaS_SS(S, qa0, kd0); mmaS_SS(S, qa1, kd1); }
      wgCommit();
    };
    auto softmaxPV = [&](int s, uint32_t (&S)[16], PVAcc4x3& acc,
                         __half2& peaks, __half2& threshold, auto firstTag, auto widthTag) {
      constexpr bool IS_FIRST = decltype(firstTag)::value;
      constexpr int N = decltype(widthTag)::value;
      __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
      for (int nb = 1; nb < N / 8; ++nb) { x0 = __hmax2(x0, asH2(S[2 * nb])); x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
      if (IS_FIRST || __any_sync(~0u, __hgt2_mask(x0, __low2half2(threshold)) | __hgt2_mask(x1, __high2half2(threshold)))) {
        __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
        both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
        both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
        both = __hmax2(both, peaks);
        const float2 nf = __half22float2(both);
        if constexpr (!IS_FIRST) {
          const float2 of = __half22float2(peaks);
          acc.scale(exp2f(of.x - nf.x), exp2f(of.y - nf.y));
        }
        threshold = __halves2half2(__float2half_rd(nf.x + 4.5f), __float2half_rd(nf.y + 4.5f));
        peaks = both;
      }
      const __half2 p0 = PEAK_SHIFT ? __hadd2(__low2half2(peaks), __float2half2_rn((float)PEAK_SHIFT)) : __low2half2(peaks);
      const __half2 p1 = PEAK_SHIFT ? __hadd2(__high2half2(peaks), __float2half2_rn((float)PEAK_SHIFT)) : __high2half2(peaks);
      const uint32_t start = startBaseS + (uint32_t)s * startStepS;
      acc.fence();
      auto doKk = [&](auto kkTag) {
        constexpr int kk = decltype(kkTag)::value;
        const uint32_t d0 = asU32(__hsub2(asH2(S[4 * kk + 0]), p0));
        const uint32_t d1 = asU32(__hsub2(asH2(S[4 * kk + 1]), p1));
        const uint32_t d2 = asU32(__hsub2(asH2(S[4 * kk + 2]), p0));
        const uint32_t d3 = asU32(__hsub2(asH2(S[4 * kk + 3]), p1));
        S[4 * kk + 0] = evalExpH2<EXP_FMA, kk, 0>(d0);
        S[4 * kk + 2] = evalExpH2<EXP_FMA, kk, 2>(d2);
        S[4 * kk + 1] = evalExpH2<EXP_FMA, kk, 1>(d1);
        S[4 * kk + 3] = evalExpH2<EXP_FMA, kk, 3>(d3);
        asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
        wgFence();
        const uint64_t vd = (2ull << 62) | (32ull << 32) | (start + (uint32_t)kk * (64u - (64u << 16)));
        acc.mma(S + 4 * kk, vd);
      };
      doKk(std::integral_constant<int, 0>{});
      if constexpr (N >= 32) doKk(std::integral_constant<int, 1>{});
      if constexpr (N >= 48) doKk(std::integral_constant<int, 2>{});
      if constexpr (N >= 64) doKk(std::integral_constant<int, 3>{});
      wgCommit();
    };
    constexpr auto W64 = std::integral_constant<int, 64>{};
    constexpr auto WL  = std::integral_constant<int, LAST>{};
    if (isPair) {
      PVAcc4x3 a0{}, a1{};
      __half2 peaks0 = __float2half2_rn(-65504.f), thresh0 = __float2half2_rn(-65504.f);
      __half2 peaks1 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
      uint32_t carry[16], next[16];
      int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
      loadQK_Q(0, 0, curS, curPh, carry, W64, std::false_type{});
      wgWait0(); fenceR(carry);
      auto runStep2 = [&](int t, auto firstTag, auto curW, auto curLast, auto hasNext, auto nxtW, auto nxtLast) {
        softmaxPV(curS, carry, a0, peaks0, thresh0, firstTag, curW);
        loadQK_Q(1, t, curS, curPh, next, curW, curLast);
        wgWait0(); fenceR(carry); fenceR(next); a0.fence();
        if constexpr (!decltype(hasNext)::value) { if (lane == 0) barArrive(qEmpty); }
        softmaxPV(curS, next, a1, peaks1, thresh1, firstTag, curW);
        if constexpr (decltype(hasNext)::value) {
          int nxtS = curS + 1; uint32_t nxtPh = curPh;
          if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; }
          loadQK_Q(0, t + 1, nxtS, nxtPh, carry, nxtW, nxtLast);
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          fenceR(next); a1.fence();
          readsDone(); if (lane == 0) barArrive(empty + curS);
          wgWait0(); fenceR(carry);
          curS = nxtS; curPh = nxtPh;
        } else {
          wgWait0(); fenceR(next); a1.fence();
          readsDone(); if (lane == 0) barArrive(empty + curS);
        }
      };
      runStep2(0, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{}); ++u;
#pragma unroll 1
      for (int t = 1; t < tiles - 2; ++t, ++u)
        runStep2(t, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
      runStep2(tiles - 2, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{}); ++u;
      runStep2(tiles - 1, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{}); ++u;
      writeOut(q0, a0); writeOut(q0 + BQ, a1);
    } else {
      PVAcc4x3 a0{}, a1{}, a2{};
      __half2 peaks0 = __float2half2_rn(-65504.f), thresh0 = __float2half2_rn(-65504.f);
      __half2 peaks1 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
      __half2 peaks2 = __float2half2_rn(-65504.f), thresh2 = __float2half2_rn(-65504.f);
      uint32_t carry[16], next[16];
      int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
      loadQK_Q(0, 0, curS, curPh, carry, W64, std::false_type{});
      wgWait0(); fenceR(carry);
      auto runStep3 = [&](int t, auto firstTag, auto curW, auto curLast, auto hasNext, auto nxtW, auto nxtLast) {
        softmaxPV(curS, carry, a0, peaks0, thresh0, firstTag, curW);
        loadQK_Q(1, t, curS, curPh, next, curW, curLast);
        wgWait0(); fenceR(carry); fenceR(next); a0.fence();
        softmaxPV(curS, next, a1, peaks1, thresh1, firstTag, curW);
        loadQK_Q(2, t, curS, curPh, carry, curW, curLast);
        wgWait0(); fenceR(next); fenceR(carry); a1.fence();
        if constexpr (!decltype(hasNext)::value) { if (lane == 0) barArrive(qEmpty); }
        softmaxPV(curS, carry, a2, peaks2, thresh2, firstTag, curW);
        if constexpr (decltype(hasNext)::value) {
          int nxtS = curS + 1; uint32_t nxtPh = curPh;
          if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; }
          loadQK_Q(0, t + 1, nxtS, nxtPh, next, nxtW, nxtLast);
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          fenceR(carry); a2.fence();
          readsDone(); if (lane == 0) barArrive(empty + curS);
          wgWait0(); fenceR(next);
#pragma unroll
          for (int i = 0; i < 16; ++i) { carry[i] = next[i]; }
          curS = nxtS; curPh = nxtPh;
        } else {
          wgWait0(); fenceR(carry); a2.fence();
          readsDone(); if (lane == 0) barArrive(empty + curS);
        }
      };
      runStep3(0, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{}); ++u;
#pragma unroll 1
      for (int t = 1; t < tiles - 2; ++t, ++u)
        runStep3(t, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
      runStep3(tiles - 2, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{}); ++u;
      runStep3(tiles - 1, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{}); ++u;
      writeOut(q0, a0); writeOut(q0 + BQ, a1); writeOut(q0 + 2 * BQ, a2);
    }
  }
#endif
}

template <int LAST>
static bool run16_4x3(const Params& p, int sms, bool useRh, int mode, int peakShift, cudaStream_t stream, bool usePdl) {
  constexpr size_t SMEM = 223296;
#if LF_FLASH90_LONG_RCP
  const int qt1 = (p.n + BQ - 1) / BQ;
  const int nPair = (qt1 % 3 == 0) ? 0 : (qt1 % 3 == 2) ? 1 : 2;
  const int nTrip = (qt1 - 2 * nPair) / 3;
  const int qtp = nTrip + nPair;
  const int G = std::min(p.items, sms);
  const int rm = (nPair == 0 || G <= 1 || gcdInt4x(G, qtp) == 1) ? 0
               : (gcdInt4x(G + 1, qtp) == 1) ? 1
               : (gcdInt4x(G + 3, qtp) == 1) ? 3 : 5;
  ItemDiv4x div{};
  if (!buildItemDiv4x(p, sms, qtp, rm, true, div)) return false;
#endif
  auto go = [&](auto rhTag, auto efTag, auto psTag) {
    auto kernel = streamRows16_4x3K<LAST, decltype(rhTag)::value, decltype(efTag)::value, decltype(psTag)::value>;
    static thread_local bool ready = false;
    setSmemOnce(kernel, ready, SMEM);
#if LF_FLASH90_LONG_RCP
    launchPdlDiv(kernel, dim3((unsigned)std::min(p.items, sms)), dim3(640), SMEM, p, div, stream, usePdl);
#else
    launchPdl(kernel, dim3((unsigned)std::min(p.items, sms)), dim3(640), SMEM, p, stream, usePdl);
#endif
  };
  if (peakShift > 0) {
    if (!p.approx) {
      if (useRh) go(std::true_type{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 3>{});
      else       go(std::false_type{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 3>{});
      return true;
    }
    if (useRh) go(std::true_type{}, std::integral_constant<int, 16>{}, std::integral_constant<int, 3>{});
    else       go(std::false_type{}, std::integral_constant<int, 16>{}, std::integral_constant<int, 3>{});
    return true;
  }
  auto goEf = [&](auto rhTag) {
    if (!p.approx) go(rhTag, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
    else if (mode == 1) go(rhTag, std::integral_constant<int, 14>{}, std::integral_constant<int, 0>{});
    else           go(rhTag, std::integral_constant<int, 16>{}, std::integral_constant<int, 0>{});
  };
  if (useRh) goEf(std::true_type{});
  else       goEf(std::false_type{});
  return true;
}

bool launchStreamRows16_4x3TU(const Params& p, int sms, int last, bool rowHeads, int mode,
                              int peakShift, cudaStream_t stream, bool usePdl) {
  if (last <= 16)      return run16_4x3<16>(p, sms, rowHeads, mode, peakShift, stream, usePdl);
  else if (last <= 32) return run16_4x3<32>(p, sms, rowHeads, mode, peakShift, stream, usePdl);
  else if (last <= 48) return run16_4x3<48>(p, sms, rowHeads, mode, peakShift, stream, usePdl);
  else                 return run16_4x3<BK>(p, sms, rowHeads, mode, peakShift, stream, usePdl);
}

// OPUS 669ce00a: 8-bit (E4M3 Q/K, FP16 V/Bias) R=4 rows x TQ=3 query tiles (PV_HACC, NST=4, QSLOTS=1, 223,312 B SMEM).
template <int LAST, bool ROW_HEADS, int EXP_FMA = 16, int PEAK_SHIFT = 0>
#if LF_FLASH90_LONG_RCP
__global__ void __launch_bounds__(640, 1) streamRows8_4x3K(const __grid_constant__ Params p, const __grid_constant__ ItemDiv4x div) {
#else
__global__ void __launch_bounds__(640, 1) streamRows8_4x3K(const __grid_constant__ Params p) {
#endif
#if LF_FL90
  constexpr int D = 32, NST = 4, QSLOTS = 1;
  constexpr int K_BLK = 4 * BK * D;
  constexpr int V_BLK = 4 * BK * D * 2;
  constexpr int STG = 3 * BIAS_B + K_BLK + V_BLK;
  constexpr int Q_TILE = 4 * BQ * D;
  constexpr int Q_TRIPLE = 3 * Q_TILE;
  constexpr int O_ONES = NST * STG;
  constexpr int O_Q = O_ONES + 2048;
  constexpr int O_BARS = O_Q + QSLOTS * Q_TRIPLE;
  constexpr int TOTAL_B = O_BARS + (2 * NST + 2 * QSLOTS) * 8;
  static_assert(TOTAL_B <= 232448, "streamRows8_4x3K smem");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full   = reinterpret_cast<uint64_t*>(smem + O_BARS);
  uint64_t* empty  = full + NST;
  uint64_t* qFull  = empty + NST;
  uint64_t* qEmpty = qFull + QSLOTS;
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  const int n = p.n, heads = p.heads, Wd = heads * D, tiles = (n + BK - 1) / BK;
  const int qt1 = (n + BQ - 1) / BQ, rg4 = (p.rows + 3) / 4;
  const int nPair = (qt1 % 3 == 0) ? 0 : (qt1 % 3 == 2) ? 1 : 2;
  const int nTrip = (qt1 - 2 * nPair) / 3;
  const int qtp = nTrip + nPair;
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 16); }
    barInit(qFull, 1); barInit(qEmpty, 16);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (tid < 512) reinterpret_cast<uint32_t*>(smem + O_ONES)[tid] = 0x3c003c00u;
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
#if LF_FLASH90_LONG_RCP
  const int G = (int)gridDim.x;
  auto itemAt = [&](int k, int& q0, int& row0, int& h, bool& isPair) -> bool {
    const int rm = (int)div.rotMode;
    const uint32_t t = (uint32_t)((int)blockIdx.x + k * rm);
    const int b = (rm == 0) ? (int)blockIdx.x : (int)(t - __umulhi(t + 1u, div.invG) * (uint32_t)G);
    const int item = b + k * G;
    if (item >= p.items) return false;
    const uint32_t grp = __umulhi((uint32_t)item + 1u, div.invQ);
    const int qi = item - (int)grp * qtp;
    if constexpr (ROW_HEADS) {
      const int rg = (heads == 4) ? (int)(grp >> 2) : (int)__umulhi(grp + 1u, div.invH);
      h = (int)grp - rg * heads; row0 = rg * 4;
    } else {
      h = (int)__umulhi(grp + 1u, div.invRg);
      row0 = ((int)grp - h * rg4) * 4;
    }
    isPair = (qi >= nTrip);
    q0 = (isPair ? (nTrip * 3 + (qi - nTrip) * 2) : (qi * 3)) * BQ;
    return true;
  };
#else
  auto gcdInt = [](int a, int b) { while (b) { int t = a % b; a = b; b = t; } return a; };
  const int G = (int)gridDim.x;
  const int rotMode = (nPair == 0 || gcdInt(G, qtp) == 1) ? 0
                    : (gcdInt(G + 1, qtp) == 1) ? 1
                    : (gcdInt(G + 3, qtp) == 1) ? 3 : 5;
  auto itemAt = [&](int k, int& q0, int& row0, int& h, bool& isPair) -> bool {
    const int b = (rotMode == 0) ? (int)blockIdx.x : (((int)blockIdx.x + k * rotMode) % G);
    const int item = b + k * G;
    if (item >= p.items) return false;
    int qi;
    if constexpr (ROW_HEADS) {
      const int rg = item / (heads * qtp), rem = item - rg * (heads * qtp);
      h = rem / qtp; qi = rem - h * qtp; row0 = rg * 4;
    } else {
      const int hq = rg4 * qtp;
      h = item / hq; const int rem = item - h * hq, rg = rem / qtp;
      qi = rem - rg * qtp; row0 = rg * 4;
    }
    isPair = (qi >= nTrip);
    q0 = (isPair ? (nTrip * 3 + (qi - nTrip) * 2) : (qi * 3)) * BQ;
    return true;
  };
#endif
  if (wg == 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    if ((tid & 127) == 0) {
      uint32_t u = 0;
      int q0, row0, h; bool isPair;
      const uint32_t qDst = su(smem) + O_Q;
      for (int k = 0; itemAt(k, q0, row0, h, isPair); ++k) {
        if (k > 0) barWait(qEmpty, (uint32_t)((k - 1) & 1));
        barExpect(qFull, isPair ? (uint32_t)(2 * Q_TILE) : (uint32_t)Q_TRIPLE);
        tma3(qDst,          &p.mq8, qFull, h * D, q0,      row0);
        tma3(qDst + Q_TILE, &p.mq8, qFull, h * D, q0 + BQ, row0);
        if (!isPair) tma3(qDst + 2 * Q_TILE, &p.mq8, qFull, h * D, q0 + 2 * BQ, row0);
        const uint32_t stgBytes = isPair ? (uint32_t)(STG - BIAS_B) : (uint32_t)STG;
#pragma unroll 1
        for (int t = 0; t < tiles; ++t, ++u) {
          const int s = (int)(u & 3u);
          if (u >= NST) barWait(empty + s, ((u >> 2) - 1u) & 1u);
          const uint32_t st = su(smem) + (uint32_t)s * STG;
          barExpect(full + s, stgBytes);
          tma3(st,                    &p.mb,  full + s, t * BK,       q0,          h);
          tma3(st + BIAS_B,           &p.mb,  full + s, t * BK,       q0 + BQ,     h);
          if (!isPair) tma3(st + 2 * BIAS_B, &p.mb, full + s, t * BK, q0 + 2 * BQ, h);
          tma3(st + 3 * BIAS_B,       &p.mk8, full + s, 2 * Wd + h*D, t * BK,      row0);
          tma3(st + 3 * BIAS_B+K_BLK, &p.mq,  full + s, 2 * Wd + h*D, t * BK,      row0);
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const int brow = warp * 16 + (lane & 15), bkb = lane >> 4;
  const uint32_t smBase = su(smem);
  const uint32_t bBase0 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(0 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase1 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(2 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase2 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(4 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase3 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(6 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t q0Addr = __shfl_sync(~0u, smBase + O_Q + (uint32_t)wg * 2048u, 0);
  const uint32_t q1Addr = q0Addr + Q_TILE, q2Addr = q0Addr + 2u * Q_TILE;
  const uint32_t k0Stage = __shfl_sync(~0u, smBase + (uint32_t)(3 * BIAS_B + wg * 2048u), 0);
  const uint32_t v0Stage = __shfl_sync(~0u, smBase + (uint32_t)(3 * BIAS_B + K_BLK + wg * 4096u), 0);
  const uint32_t kd0Lo = (uint32_t)desc32(k0Stage);
  const uint32_t startBaseS = __shfl_sync(~0u, (v0Stage >> 4) + ((su(smem + O_ONES) - v0Stage) << 12), 0);
  const uint32_t startStepS = ((uint32_t)STG >> 4) - ((uint32_t)STG << 12);
  constexpr uint64_t KD32_HI = ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62);
  const uint64_t qd0 = desc32(q0Addr), qd1 = desc32(q1Addr), qd2 = desc32(q2Addr);
  uint32_t u = 0;
  int q0, row0, h; bool isPair;
  for (int k = 0; itemAt(k, q0, row0, h, isPair); ++k) {
    barWait(qFull, (uint32_t)(k & 1));
    auto writeOut = [&](int qOff, const PVAcc4x3& acc) {
      const bool live = row0 + wg < p.rows;
      const float inv0 = acc.inv(0, p.outSc), inv1 = acc.inv(1, p.outSc);
      uint32_t bad = 0u;
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const float inv = side ? inv1 : inv0;
        const int i = qOff + warp * 16 + side * 8 + g;
        uint32_t r[4];
#pragma unroll
        for (int et = 0; et < 4; ++et) { r[et] = acc.packOut(et, side, inv); }
        const uint32_t s01 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[0] : r[1], 1);
        const uint32_t s23 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[2] : r[3], 1);
        const uint32_t p0 = (tig & 1) ? s01 : r[0], p1 = (tig & 1) ? r[1] : s01;
        const uint32_t q0v = (tig & 1) ? s23 : r[2], q1v = (tig & 1) ? r[3] : s23;
        const uint32_t u0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p0 : q0v, 2);
        const uint32_t u1 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p1 : q1v, 2);
        if (live && i < n) {
          const uint4 out4 = (tig & 2) ? make_uint4(u0, u1, q0v, q1v) : make_uint4(p0, p1, u0, u1);
          *reinterpret_cast<uint4*>(reinterpret_cast<half*>(p.out) + (size_t)(row0 + wg) * p.outRowStride
                                    + (size_t)i * p.outPosStride + h * D + tig * 8) = out4;
          bad |= expCarry2(acc.sideSum(r, side));
        }
      }
      if ((bad & 0x80008000u) && p.pvOvf) { atomicExch(p.pvOvf, 1u); }
    };
    auto loadQK_Q = [&](int tq, int t, int s, uint32_t ph, uint32_t (&S)[16], auto widthTag, auto lastTag) {
      constexpr int N = decltype(widthTag)::value;
      constexpr bool IS_LAST = decltype(lastTag)::value;
      if (tq == 0) barWait(full + s, ph);
      const uint32_t bStg = (uint32_t)s * STG + (uint32_t)tq * BIAS_B;
      auto loadB = [&](int off, uint32_t addr) {
        uint32_t r4[4]; ldsm4x(r4, addr);
        S[off] = r4[0]; S[off + 1] = r4[1]; S[off + 2] = r4[2]; S[off + 3] = r4[3];
      };
      loadB(0, bBase0 + bStg);
      if constexpr (N >= 32) loadB(4, bBase1 + bStg);
      if constexpr (N >= 48) loadB(8, bBase2 + bStg);
      if constexpr (N >= 64) loadB(12, bBase3 + bStg);
      if constexpr (IS_LAST) {
        const int baseJ = t * BK + 2 * tig;
#pragma unroll
        for (int nb = N / 8 - 2; nb < N / 8; ++nb) {
          const int j = baseJ + nb * 8;
          if (j + 1 >= n) {
            if (j >= n) { S[2 * nb] = 0xfc00fc00u; S[2 * nb + 1] = 0xfc00fc00u; }
            else { S[2 * nb] = (S[2 * nb] & 0xffffu) | 0xfc000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
          }
        }
      }
      fenceR(S); wgFence();
      const uint64_t kd = KD32_HI | (uint64_t)(kd0Lo + (uint32_t)s * (STG >> 4));
      const uint64_t qd = (tq == 0) ? qd0 : ((tq == 1) ? qd1 : qd2);
      if constexpr (N == 16) mmaS8Tail_SS(S, qd, kd);
      else if constexpr (N == 32) mmaS8Half_SS(S, qd, kd);
      else if constexpr (N == 48) mmaS8_48_SS(S, qd, kd);
      else mmaS8_SS(S, qd, kd);
      wgCommit();
    };
    auto softmaxPV = [&](int s, uint32_t (&S)[16], PVAcc4x3& acc,
                         __half2& peaks, __half2& threshold, auto firstTag, auto widthTag) {
      constexpr bool IS_FIRST = decltype(firstTag)::value;
      constexpr int N = decltype(widthTag)::value;
      __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
      for (int nb = 1; nb < N / 8; ++nb) { x0 = __hmax2(x0, asH2(S[2 * nb])); x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
      if (IS_FIRST || __any_sync(~0u, __hgt2_mask(x0, __low2half2(threshold)) | __hgt2_mask(x1, __high2half2(threshold)))) {
        __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
        both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
        both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
        both = __hmax2(both, peaks);
        const float2 nf = __half22float2(both);
        if constexpr (!IS_FIRST) {
          const float2 of = __half22float2(peaks);
          acc.scale(exp2f(of.x - nf.x), exp2f(of.y - nf.y));
        }
        threshold = __halves2half2(__float2half_rd(nf.x + 4.5f), __float2half_rd(nf.y + 4.5f));
        peaks = both;
      }
      const __half2 p0 = PEAK_SHIFT ? __hadd2(__low2half2(peaks), __float2half2_rn((float)PEAK_SHIFT)) : __low2half2(peaks);
      const __half2 p1 = PEAK_SHIFT ? __hadd2(__high2half2(peaks), __float2half2_rn((float)PEAK_SHIFT)) : __high2half2(peaks);
      const uint32_t start = startBaseS + (uint32_t)s * startStepS;
      acc.fence();
      auto doKk = [&](auto kkTag) {
        constexpr int kk = decltype(kkTag)::value;
        const uint32_t d0 = asU32(__hsub2(asH2(S[4 * kk + 0]), p0));
        const uint32_t d1 = asU32(__hsub2(asH2(S[4 * kk + 1]), p1));
        const uint32_t d2 = asU32(__hsub2(asH2(S[4 * kk + 2]), p0));
        const uint32_t d3 = asU32(__hsub2(asH2(S[4 * kk + 3]), p1));
        S[4 * kk + 0] = evalExpH2<EXP_FMA, kk, 0>(d0);
        S[4 * kk + 2] = evalExpH2<EXP_FMA, kk, 2>(d2);
        S[4 * kk + 1] = evalExpH2<EXP_FMA, kk, 1>(d1);
        S[4 * kk + 3] = evalExpH2<EXP_FMA, kk, 3>(d3);
        asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
        wgFence();
        const uint64_t vd = (2ull << 62) | (32ull << 32) | (start + (uint32_t)kk * (64u - (64u << 16)));
        acc.mma(S + 4 * kk, vd);
      };
      doKk(std::integral_constant<int, 0>{});
      if constexpr (N >= 32) doKk(std::integral_constant<int, 1>{});
      if constexpr (N >= 48) doKk(std::integral_constant<int, 2>{});
      if constexpr (N >= 64) doKk(std::integral_constant<int, 3>{});
      wgCommit();
    };
    constexpr auto W64 = std::integral_constant<int, 64>{};
    constexpr auto WL  = std::integral_constant<int, LAST>{};
    if (isPair) {
      PVAcc4x3 a0{}, a1{};
      __half2 peaks0 = __float2half2_rn(-65504.f), thresh0 = __float2half2_rn(-65504.f);
      __half2 peaks1 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
      uint32_t carry[16], next[16];
      int curS = (int)(u & 3u); uint32_t curPh = (u >> 2) & 1u;
      loadQK_Q(0, 0, curS, curPh, carry, W64, std::false_type{});
      wgWait0(); fenceR(carry);
      auto runStep2 = [&](int t, auto firstTag, auto curW, auto curLast, auto hasNext, auto nxtW, auto nxtLast) {
        softmaxPV(curS, carry, a0, peaks0, thresh0, firstTag, curW);
        loadQK_Q(1, t, curS, curPh, next, curW, curLast);
        wgWait0(); fenceR(carry); fenceR(next); a0.fence();
        if constexpr (!decltype(hasNext)::value) { if (lane == 0) barArrive(qEmpty); }
        softmaxPV(curS, next, a1, peaks1, thresh1, firstTag, curW);
        if constexpr (decltype(hasNext)::value) {
          const int nxtS = (curS + 1) & 3;
          const uint32_t nxtPh = curPh ^ (uint32_t)(nxtS == 0);
          loadQK_Q(0, t + 1, nxtS, nxtPh, carry, nxtW, nxtLast);
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          fenceR(next); a1.fence();
          readsDone(); if (lane == 0) barArrive(empty + curS);
          wgWait0(); fenceR(carry);
          curS = nxtS; curPh = nxtPh;
        } else {
          wgWait0(); fenceR(next); a1.fence();
          readsDone(); if (lane == 0) barArrive(empty + curS);
        }
      };
      runStep2(0, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{}); ++u;
#pragma unroll 1
      for (int t = 1; t < tiles - 2; ++t, ++u)
        runStep2(t, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
      runStep2(tiles - 2, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{}); ++u;
      runStep2(tiles - 1, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{}); ++u;
      writeOut(q0, a0); writeOut(q0 + BQ, a1);
    } else {
      PVAcc4x3 a0{}, a1{}, a2{};
      __half2 peaks0 = __float2half2_rn(-65504.f), thresh0 = __float2half2_rn(-65504.f);
      __half2 peaks1 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
      __half2 peaks2 = __float2half2_rn(-65504.f), thresh2 = __float2half2_rn(-65504.f);
      uint32_t carry[16], next[16];
      int curS = (int)(u & 3u); uint32_t curPh = (u >> 2) & 1u;
      loadQK_Q(0, 0, curS, curPh, carry, W64, std::false_type{});
      wgWait0(); fenceR(carry);
      auto runStep3 = [&](int t, auto firstTag, auto curW, auto curLast, auto hasNext, auto nxtW, auto nxtLast) {
        softmaxPV(curS, carry, a0, peaks0, thresh0, firstTag, curW);
        loadQK_Q(1, t, curS, curPh, next, curW, curLast);
        wgWait0(); fenceR(carry); fenceR(next); a0.fence();
        softmaxPV(curS, next, a1, peaks1, thresh1, firstTag, curW);
        loadQK_Q(2, t, curS, curPh, carry, curW, curLast);
        wgWait0(); fenceR(next); fenceR(carry); a1.fence();
        if constexpr (!decltype(hasNext)::value) { if (lane == 0) barArrive(qEmpty); }
        softmaxPV(curS, carry, a2, peaks2, thresh2, firstTag, curW);
        if constexpr (decltype(hasNext)::value) {
          const int nxtS = (curS + 1) & 3;
          const uint32_t nxtPh = curPh ^ (uint32_t)(nxtS == 0);
          loadQK_Q(0, t + 1, nxtS, nxtPh, next, nxtW, nxtLast);
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          fenceR(carry); a2.fence();
          readsDone(); if (lane == 0) barArrive(empty + curS);
          wgWait0(); fenceR(next);
#pragma unroll
          for (int i = 0; i < 16; ++i) { carry[i] = next[i]; }
          curS = nxtS; curPh = nxtPh;
        } else {
          wgWait0(); fenceR(carry); a2.fence();
          readsDone(); if (lane == 0) barArrive(empty + curS);
        }
      };
      runStep3(0, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{}); ++u;
#pragma unroll 1
      for (int t = 1; t < tiles - 2; ++t, ++u)
        runStep3(t, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
      runStep3(tiles - 2, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{}); ++u;
      runStep3(tiles - 1, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{}); ++u;
      writeOut(q0, a0); writeOut(q0 + BQ, a1); writeOut(q0 + 2 * BQ, a2);
    }
  }
#endif
}

template <int LAST>
static bool run8_4x3(const Params& p, int sms, bool useRh, int mode, int peakShift, cudaStream_t stream, bool usePdl) {
  constexpr size_t SMEM = 223312;
#if LF_FLASH90_LONG_RCP
  const int qt1 = (p.n + BQ - 1) / BQ;
  const int nPair = (qt1 % 3 == 0) ? 0 : (qt1 % 3 == 2) ? 1 : 2;
  const int nTrip = (qt1 - 2 * nPair) / 3;
  const int qtp = nTrip + nPair;
  const int G = std::min(p.items, sms);
  const int rm = (nPair == 0 || G <= 1 || gcdInt4x(G, qtp) == 1) ? 0
               : (gcdInt4x(G + 1, qtp) == 1) ? 1
               : (gcdInt4x(G + 3, qtp) == 1) ? 3 : 5;
  ItemDiv4x div{};
  if (!buildItemDiv4x(p, sms, qtp, rm, true, div)) return false;
#endif
  auto go = [&](auto rhTag, auto efTag, auto psTag) {
    auto kernel = streamRows8_4x3K<LAST, decltype(rhTag)::value, decltype(efTag)::value, decltype(psTag)::value>;
    static thread_local bool ready = false;
    setSmemOnce(kernel, ready, SMEM);
#if LF_FLASH90_LONG_RCP
    launchPdlDiv(kernel, dim3((unsigned)std::min(p.items, sms)), dim3(640), SMEM, p, div, stream, usePdl);
#else
    launchPdl(kernel, dim3((unsigned)std::min(p.items, sms)), dim3(640), SMEM, p, stream, usePdl);
#endif
  };
  if (peakShift > 0) {
    if (!p.approx) {
      if (useRh) go(std::true_type{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 3>{});
      else       go(std::false_type{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 3>{});
      return true;
    }
    if (useRh) go(std::true_type{}, std::integral_constant<int, 16>{}, std::integral_constant<int, 3>{});
    else       go(std::false_type{}, std::integral_constant<int, 16>{}, std::integral_constant<int, 3>{});
    return true;
  }
  auto goEf = [&](auto rhTag) {
    if (!p.approx) go(rhTag, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
    else if (mode == 1) go(rhTag, std::integral_constant<int, 14>{}, std::integral_constant<int, 0>{});
    else           go(rhTag, std::integral_constant<int, 16>{}, std::integral_constant<int, 0>{});
  };
  if (useRh) goEf(std::true_type{});
  else       goEf(std::false_type{});
  return true;
}

bool launchStreamRows8_4x3TU(const Params& p, int sms, int last, bool rowHeads, int mode,
                             int peakShift, cudaStream_t stream, bool usePdl) {
  if (last <= 16)      return run8_4x3<16>(p, sms, rowHeads, mode, peakShift, stream, usePdl);
  else if (last <= 32) return run8_4x3<32>(p, sms, rowHeads, mode, peakShift, stream, usePdl);
  else if (last <= 48) return run8_4x3<48>(p, sms, rowHeads, mode, peakShift, stream, usePdl);
  else                 return run8_4x3<BK>(p, sms, rowHeads, mode, peakShift, stream, usePdl);
}
#endif  // LF_PV_VSCALE_K > 0
#endif  // FL90_LONG_PART == 3
}  // namespace fl90
