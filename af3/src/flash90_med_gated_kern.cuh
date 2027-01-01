#pragma once
// Shared Hopper medium-length (257..512, qt1=5..8) gated D=32 attention template.
// Instantiated in parallel TUs:
//  - flash90_med_gated_tu.cu       (HACC=false, exact FP32 PV accumulators)
//  - flash90_med_gated_hacc_tu.cu  (HACC=true,  --approx FP16 PV accumulators + sticky pvOvf)
// Resident-bias Hopper kernel (640 threads = 4 consumer WGs setmaxnreg 112 + 1 producer WG setmaxnreg 32, 0 spills):
//  - QT=6,8 (321..384, 449..512): pure 2Q x 2R (halves K+V HBM3 traffic vs 1Q x 4R, 4..8-stage KV ring)
//  - QT=5,7 (257..320, 385..448): mixed 2Q x 2R on paired QTs + 1Q x 4R on final odd QT (cuts K+V traffic 40..43%)
//  - Compact bias tail (LAST=16 SW32 / LAST=32 SW64 / LAST=48,64 SW128) + one-time PRE_MASK
//  - Peeled t==0 + steady t=1..QT-2 loop + compact LAST tail, PEAKS, 4-way ex2/mmaOL interleave, PV/LDSM overlap
//  - ZERO_Y register-direct coalesced uint2 output stores (0 SMEM staging) + PDL
#define LF_FLASH90_TU 1
#include "af2_only.h"
#include "tu_common.cuh"
#include "flash90_long.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <type_traits>

namespace fl90 {

namespace {

constexpr int MG_BQ = 64, MG_BK = 64, MG_D = 32;
constexpr int MG_BIAS_B = MG_BQ * MG_BK * 2;  // 8,192 B
constexpr float MG_LOG2E = 1.44269504088896340736f;

struct MedSched {
  int groups;
  int ctas;
  int sets;
  int mainB;
  int spare;
  int chunk;
  int left;
};

struct MedGatedP {
  // 2-row TMA descriptors (2Q x 2R pair CTAs)
  CUtensorMap mqk8;
  CUtensorMap mv16;
  CUtensorMap mg;
  // 4-row TMA descriptors (1Q x 4R solo CTAs for odd QT=5,7)
  CUtensorMap mqk8_4;
  CUtensorMap mv16_4;
  CUtensorMap mg_4;
  // Bias TMA descriptors
  CUtensorMap mb;
  CUtensorMap mbTail;
  void* out;
  unsigned* pvOvf;
  size_t outRowStride;
  size_t outPosStride;
  int n;
  int heads;
  int rows;
  int rg2;
  int rg4;
  float qs;
  float outSc;
  bool outBf16;
  int pairCtas;
  MedSched pairS;
  MedSched soloS;
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900 && defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define MG_FL90 1
#else
#define MG_FL90 0
#endif

#if MG_FL90
constexpr float MG_HACC_LO = -2032.f, MG_HACC_HI = 4000.f, MG_HACC_NONE = -2033.f;
#define MG_DEVI static __device__ __forceinline__

MG_DEVI uint32_t mgSu(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
MG_DEVI __half2 mgAsH2(uint32_t u) { return *reinterpret_cast<const __half2*>(&u); }
MG_DEVI uint32_t mgAsU32(__half2 h) { return *reinterpret_cast<const uint32_t*>(&h); }
MG_DEVI uint32_t mgPack2(float a, float b) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(b), "f"(a));
  return r;
}
MG_DEVI uint32_t mgEx2h2(uint32_t x) {
  uint32_t r;
  asm("ex2.approx.f16x2 %0, %1;\n" : "=r"(r) : "r"(x));
  return r;
}
MG_DEVI uint32_t mgFoldBHacc(uint32_t x) {
  uint32_t b;
  asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(b) : "r"(x), "r"(0x80208020u), "r"(0x017f017fu));
  return b;
}
MG_DEVI uint32_t mgEx2Fold192s(uint32_t s, uint32_t b) {
  uint32_t r, q;
  asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(s), "r"(0x00200020u), "r"(b));
  asm("shf.l.clamp.b32 %0, 0, %1, 5;" : "=r"(q) : "r"(r));
  return q;
}
MG_DEVI uint32_t mgExpCarry2(uint32_t h2) { return (h2 & 0x7c007c00u) + 0x04000400u; }
MG_DEVI void mgBarInit(uint64_t* b, uint32_t n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(mgSu(b)), "r"(n) : "memory");
}
MG_DEVI void mgBarArrive(uint64_t* b) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(mgSu(b)) : "memory");
}
MG_DEVI void mgBarExpect(uint64_t* b, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n"
               :: "r"(mgSu(b)), "r"(bytes) : "memory");
}
MG_DEVI void mgBarWait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok)
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(mgSu(b)), "r"(phase) : "memory");
}
MG_DEVI void mgTma3(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(mgSu(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
MG_DEVI void mgTma4(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2, int c3) {
  asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5, %6}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(mgSu(bar)), "r"(c0), "r"(c1), "r"(c2), "r"(c3) : "memory");
}
MG_DEVI void mgLdsm4x(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}
MG_DEVI void mgWgFence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
MG_DEVI void mgWgCommit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
MG_DEVI void mgWgWait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
template <int N> MG_DEVI void mgFenceR(uint32_t (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+r"(a[i]) :: "memory");
}
template <int N> MG_DEVI void mgFenceF(float (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}
MG_DEVI uint64_t mgDesc32(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62);
}
MG_DEVI uint64_t mgDesc64(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}

MG_DEVI void mgMmaS8_64(uint32_t* d, const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
                 "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
MG_DEVI void mgMmaS8_48(uint32_t* d, const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n48k32.f16.e4m3.e4m3 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]),
                 "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
MG_DEVI void mgMmaS8_32(uint32_t* d, const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k32.f16.e4m3.e4m3 "
               "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
MG_DEVI void mgMmaS8_16(uint32_t* d, const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n16k32.f16.e4m3.e4m3 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
MG_DEVI void mgMmaS16_64(uint32_t* d, const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1, 1, 1, 0;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
                 "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
MG_DEVI void mgMmaS16_48(uint32_t* d, const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f16.f16.f16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, 1, 1, 1, 0;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]),
                 "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
MG_DEVI void mgMmaS16_32(uint32_t* d, const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f16.f16.f16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 1, 1, 1, 0;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
MG_DEVI void mgMmaS16_16(uint32_t* d, const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f16.f16.f16 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, 1, 1, 1, 0;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
MG_DEVI void mgMmaOL(float (&l)[4], float (&d)[16], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.f16.f16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, {%20,%21,%22,%23}, %24, 1, 1, 1, 1;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                 "+f"(l[0]), "+f"(l[1]), "+f"(l[2]), "+f"(l[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
MG_DEVI void mgMmaOLH(uint32_t (&l)[2], uint32_t (&d)[8], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f16.f16.f16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9}, {%10,%11,%12,%13}, %14, 1, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
                 "+r"(l[0]), "+r"(l[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
#endif

#ifndef LF_FLASH90_GATED_LUT
#define LF_FLASH90_GATED_LUT 1
#endif
#ifndef LF_FL90_MED_GATED_LAST_UNIFIED
#define LF_FL90_MED_GATED_LAST_UNIFIED 1
#endif
#if LF_FL90_MED_GATED_LAST_UNIFIED != 0 && LF_FL90_MED_GATED_LAST_UNIFIED != 1
#error "LF_FL90_MED_GATED_LAST_UNIFIED must be 0 or 1"
#endif

template <int QT, int LAST, bool E8>
struct MedGatedLay {
  static_assert(QT >= 5 && QT <= 8);
  static_assert(LAST == 16 || LAST == 32 || LAST == 48 || LAST == 64);
  static constexpr bool HAS_SOLO = (QT & 1) != 0;
  static constexpr int THREADS = 640;
  static constexpr int QSLOTS = E8 ? 2 : 1;
  static constexpr int Q_WG = E8 ? 2048 : 4096;
  static constexpr int Q_BLK = 4 * Q_WG;
  static constexpr int QGB = 2 * Q_BLK;
  static constexpr int BIAS_TAIL_B = (LAST == 16) ? 2048 : (LAST == 32) ? 4096 : MG_BIAS_B;
  static constexpr int BIAS_PLANE = (QT - 1) * MG_BIAS_B + BIAS_TAIL_B;
  static constexpr int BUDGET = 232448 - 2048 - QSLOTS * QGB - 256;

  static constexpr int STG_P = E8 ? (2 * 2048 + 2 * 4096) : (2 * 8192);
  static constexpr int RAW_P = (BUDGET - 2 * BIAS_PLANE) / STG_P;
  static constexpr int NST_P = (RAW_P > 8) ? 8 : RAW_P;
  static constexpr int RING_P = NST_P * STG_P;
  static constexpr int O_BIAS_P = RING_P;
  static constexpr int RB_P = RING_P + 2 * BIAS_PLANE;

  static constexpr int STG_S = E8 ? (4 * 2048 + 4 * 4096) : (4 * 8192);
  static constexpr int RAW_S = HAS_SOLO ? ((BUDGET - BIAS_PLANE) / STG_S) : 0;
  static constexpr int NST_S = HAS_SOLO ? ((RAW_S > 6) ? 6 : RAW_S) : 0;
  static constexpr int RING_S = NST_S * STG_S;
  static constexpr int O_BIAS_S = RING_S;
  static constexpr int RB_S = HAS_SOLO ? (RING_S + BIAS_PLANE) : 0;

  static constexpr int MAX_NST = (NST_P > NST_S) ? NST_P : NST_S;
  static constexpr int O_ONES = (RB_P > RB_S) ? RB_P : RB_S;
  static constexpr int O_QGS = O_ONES + 2048;
  static constexpr int O_BARS = O_QGS + QSLOTS * QGB;
  static constexpr bool HAS_GATE_LUT = (LF_FLASH90_GATED_LUT != 0) && E8 && (O_BARS + 256 + 1024 <= 232448);
  static constexpr int O_GLUT = O_BARS + 256;
  static constexpr int BYTES = O_BARS + 256 + (HAS_GATE_LUT ? 1024 : 0);
  static_assert(NST_P >= 3 && (!HAS_SOLO || NST_S >= 3), "medGated32K stage count");
  static_assert(O_ONES < (1 << 18), "medGated32K O_ONES must fit 14-bit WGMMA LDO");
  static_assert((O_BIAS_P & 1023) == 0 && (O_BIAS_S & 1023) == 0 && (BIAS_PLANE & 1023) == 0, "bias alignment");
  static_assert((2 * MAX_NST + 2 * QSLOTS + 2) * 8 <= 256, "mbarrier space");
  static_assert(BYTES <= 232448, "medGated32K SMEM overflow");
};

static inline MedSched buildMedSched(int groups, int ctas, int rg, int& maxIters) {
  MedSched s{};
  s.groups = groups;
  s.ctas = ctas;
  if (ctas <= 0 || groups <= 0 || rg <= 0) { maxIters = 0; return s; }
  s.sets = ctas / groups;
  s.mainB = s.sets * groups;
  s.spare = ctas - s.mainB;
  if (s.sets == 0) {
    const uint64_t tot = (uint64_t)groups * (uint64_t)rg;
    maxIters = (int)((tot + (uint64_t)ctas - 1) / (uint64_t)ctas);
    return s;
  }
  if (s.spare == 0) {
    maxIters = (rg + s.sets - 1) / s.sets;
    return s;
  }
  const int c0 = rg / s.sets;
  const int c1 = (int)(((uint64_t)rg * (uint64_t)groups + (uint64_t)(2 * s.spare + ctas - 1)) / (uint64_t)ctas);
  const int d0 = c0 < c1 ? c0 : c1;
  const int c2 = (int)(((uint64_t)rg * (uint64_t)groups + (uint64_t)(ctas - 1)) / (uint64_t)ctas);
  const int d1 = c0 < c2 ? c0 : c2;
  auto evalCh = [&](int ch, int& spM) {
    const int lf = rg - s.sets * ch;
    spM = (lf > 0) ? (int)(((uint64_t)lf * (uint64_t)groups + (uint64_t)(s.spare - 1)) / (uint64_t)s.spare) : 0;
    return ch > spM ? ch : spM;
  };
  int sp0 = 0, sp1 = 0;
  const int m0 = evalCh(d0, sp0), m1 = evalCh(d1, sp1);
  s.chunk = (m1 < m0 || (m1 == m0 && sp1 < sp0)) ? d1 : d0;
  s.left = rg - s.sets * s.chunk;
  const int spareMax = (s.chunk == d1) ? sp1 : sp0;
  const int noSpareMax = (rg + s.sets - 1) / s.sets;
  if (s.left == 0 || spareMax >= noSpareMax) {
    s.ctas = s.mainB;
    s.spare = 0;
    s.chunk = 0;
    s.left = 0;
    maxIters = noSpareMax;
  } else {
    maxIters = s.chunk > spareMax ? s.chunk : spareMax;
  }
  return s;
}

template <int QT, int LAST, bool E8, bool OUT_U8, bool HACC>
__global__ void __launch_bounds__(640, 1)
medGated32K(const __grid_constant__ MedGatedP p) {
#if MG_FL90
#if LF_FL90_MED_GATED_LAST_UNIFIED
  constexpr bool UNIFY_LAST = (LAST == 0);
  using L = MedGatedLay<QT, UNIFY_LAST ? 64 : LAST, E8>;
#else
  constexpr bool UNIFY_LAST = false;
  using L = MedGatedLay<QT, LAST, E8>;
#endif
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full   = reinterpret_cast<uint64_t*>(smem + L::O_BARS);
  uint64_t* empty  = full + L::MAX_NST;
  uint64_t* qFull  = empty + L::MAX_NST;
  uint64_t* qEmpty = qFull + L::QSLOTS;
  uint64_t* bFull  = qEmpty + L::QSLOTS;
  uint64_t* bEmpty = bFull + 1;

  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  const int n = p.n, heads = p.heads, W = heads * MG_D;
  const bool isPairCta = (!L::HAS_SOLO) || ((int)blockIdx.x < p.pairCtas);
  const MedSched sc = isPairCta ? p.pairS : p.soloS;
  const int lbid = isPairCta ? (int)blockIdx.x : ((int)blockIdx.x - p.pairCtas);
  const int rg = isPairCta ? p.rg2 : p.rg4;

  if (tid == 0) {
    for (int s = 0; s < L::MAX_NST; ++s) {
      mgBarInit(full + s, 1);
      mgBarInit(empty + s, 16);
    }
    for (int qs = 0; qs < L::QSLOTS; ++qs) {
      mgBarInit(qFull + qs, 1);
      mgBarInit(qEmpty + qs, 16);
    }
    mgBarInit(bFull, 1);
    mgBarInit(bEmpty, 16);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (tid < 512) reinterpret_cast<uint32_t*>(smem + L::O_ONES)[tid] = 0x3C003C00u;
  if constexpr (L::HAS_GATE_LUT) {
    if (tid < 256) {
      const uint16_t u16 = (uint16_t)tid;
      uint32_t h2;
      asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(u16));
      const float fv = __low2float(mgAsH2(h2));
      float th;
      asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.03125f * fv));
      reinterpret_cast<float*>(smem + L::O_GLUT)[tid] = fmaf(0.5f, th, 0.5f);
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");

  if (lbid >= sc.ctas) return;

  int mR0 = 0, mR1 = 0, sLo = 0, sHi = 0;
  uint64_t allLo = 0, allHi = 0;
  const uint64_t totAll = (uint64_t)sc.groups * (uint64_t)rg;
  if (sc.sets == 0) {
    allLo = ((uint64_t)lbid * totAll) / (uint64_t)sc.ctas;
    allHi = ((uint64_t)(lbid + 1) * totAll) / (uint64_t)sc.ctas;
  } else if (sc.spare == 0) {
    const int sIdx = lbid / sc.groups;
    mR0 = (int)(((uint64_t)rg * (uint64_t)sIdx) / (uint64_t)sc.sets);
    mR1 = (int)(((uint64_t)rg * (uint64_t)(sIdx + 1)) / (uint64_t)sc.sets);
  } else if (lbid < sc.mainB) {
    mR0 = (lbid / sc.groups) * sc.chunk;
    mR1 = mR0 + sc.chunk;
  } else if (sc.left > 0) {
    const int j = lbid - sc.mainB;
    const uint64_t totS = (uint64_t)sc.left * (uint64_t)sc.groups;
    sLo = (int)(((uint64_t)j * totS) / (uint64_t)sc.spare);
    sHi = (int)(((uint64_t)(j + 1) * totS) / (uint64_t)sc.spare);
  }

  auto runMode = [&](auto pairTag) {
    constexpr bool IS_PAIR = decltype(pairTag)::value;
    constexpr int NST = IS_PAIR ? L::NST_P : L::NST_S;
    constexpr int STG = IS_PAIR ? L::STG_P : L::STG_S;
    constexpr int O_BIAS = IS_PAIR ? L::O_BIAS_P : L::O_BIAS_S;
#if LF_FL90_MED_GATED_LAST_UNIFIED
    const int valid = n - (QT - 1) * MG_BK;
    const int lastB = (valid - 1) >> 4;
    const int biasTailB = UNIFY_LAST ? ((lastB == 0) ? 2048 : (lastB == 1) ? 4096 : MG_BIAS_B) : L::BIAS_TAIL_B;
    const int BIAS_BYTES = UNIFY_LAST ? ((IS_PAIR ? 2 : 1) * ((QT - 1) * MG_BIAS_B + biasTailB))
                                      : (IS_PAIR ? (2 * L::BIAS_PLANE) : L::BIAS_PLANE);
#else
    constexpr int BIAS_BYTES = IS_PAIR ? (2 * L::BIAS_PLANE) : L::BIAS_PLANE;
#endif
    constexpr int RR = IS_PAIR ? 2 : 4;

    auto itemAt = [&](int k, int& qt0, int& row0, int& h, int& cmb) -> bool {
      int gIdx = 0, rIdx = 0;
      if (sc.sets == 0) {
        const uint64_t it = allLo + (uint64_t)k;
        if (it >= allHi) return false;
        gIdx = (int)(it / (uint64_t)rg);
        rIdx = (int)(it - (uint64_t)gIdx * (uint64_t)rg);
      } else if (sc.spare == 0 || lbid < sc.mainB) {
        rIdx = mR0 + k;
        if (rIdx >= mR1) return false;
        gIdx = lbid % sc.groups;
      } else {
        const int it = sLo + k;
        if (it >= sHi) return false;
        gIdx = it / sc.left;
        rIdx = sc.sets * sc.chunk + (it - gIdx * sc.left);
      }
      if constexpr (IS_PAIR) {
        constexpr int NPAIRS = QT / 2;
        h = gIdx / NPAIRS;
        const int qp = gIdx - h * NPAIRS;
        qt0 = qp * 2;
      } else {
        qt0 = QT - 1;
        h = gIdx;
      }
      row0 = rIdx * RR;
      cmb = gIdx;
      return true;
    };

    if (wg == 4) {
      asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
      if ((tid & 127) == 0) {
        const CUtensorMap* mqk = IS_PAIR ? &p.mqk8 : &p.mqk8_4;
        const CUtensorMap* mv  = IS_PAIR ? &p.mv16 : &p.mv16_4;
        const CUtensorMap* mgp = IS_PAIR ? &p.mg   : &p.mg_4;
        auto issueQG = [&](int kk) {
          int qt0, row0, h, cmb;
          if (!itemAt(kk, qt0, row0, h, cmb)) return;
          const int qs = (L::QSLOTS == 1) ? 0 : (kk & 1);
          if (kk >= L::QSLOTS) mgBarWait(qEmpty + qs, ((uint32_t)(kk / L::QSLOTS) - 1u) & 1u);
          const uint32_t dst = mgSu(smem) + (uint32_t)(L::O_QGS + qs * L::QGB);
          mgBarExpect(qFull + qs, (uint32_t)L::QGB);
          if constexpr (IS_PAIR) {
            if constexpr (E8) {
              mgTma3(dst,                          mqk, qFull + qs, h * MG_D,         qt0 * MG_BQ,       row0);
              mgTma3(dst + 2 * L::Q_WG,            mqk, qFull + qs, h * MG_D,         (qt0 + 1) * MG_BQ, row0);
              mgTma3(dst + L::Q_BLK,               mgp, qFull + qs, 6 * W + h * MG_D, qt0 * MG_BQ,       row0);
              mgTma3(dst + L::Q_BLK + 2 * L::Q_WG, mgp, qFull + qs, 6 * W + h * MG_D, (qt0 + 1) * MG_BQ, row0);
            } else {
              mgTma3(dst,                          mv,  qFull + qs, h * MG_D,         qt0 * MG_BQ,       row0);
              mgTma3(dst + 2 * L::Q_WG,            mv,  qFull + qs, h * MG_D,         (qt0 + 1) * MG_BQ, row0);
              mgTma3(dst + L::Q_BLK,               mgp, qFull + qs, 3 * W + h * MG_D, qt0 * MG_BQ,       row0);
              mgTma3(dst + L::Q_BLK + 2 * L::Q_WG, mgp, qFull + qs, 3 * W + h * MG_D, (qt0 + 1) * MG_BQ, row0);
            }
          } else {
            if constexpr (E8) {
              mgTma3(dst,            mqk, qFull + qs, h * MG_D,         qt0 * MG_BQ, row0);
              mgTma3(dst + L::Q_BLK, mgp, qFull + qs, 6 * W + h * MG_D, qt0 * MG_BQ, row0);
            } else {
              mgTma3(dst,            mv,  qFull + qs, h * MG_D,         qt0 * MG_BQ, row0);
              mgTma3(dst + L::Q_BLK, mgp, qFull + qs, 3 * W + h * MG_D, qt0 * MG_BQ, row0);
            }
          }
        };

        int curCmb = -1, st = 0;
        uint32_t bPh = 0, ph = 0, wrapped = 0;
        issueQG(0);
        int qt0, row0, h, cmb;
        for (int k = 0; itemAt(k, qt0, row0, h, cmb); ++k) {
          if (cmb != curCmb) {
            if (curCmb != -1) mgBarWait(bEmpty, (bPh - 1u) & 1u);
            mgBarExpect(bFull, (uint32_t)BIAS_BYTES);
            const uint32_t bp = mgSu(smem) + (uint32_t)O_BIAS;
#if LF_FL90_MED_GATED_LAST_UNIFIED
            const CUtensorMap* mt = UNIFY_LAST ? ((lastB <= 1) ? &p.mbTail : &p.mb)
                                               : ((LAST == 16 || LAST == 32) ? &p.mbTail : &p.mb);
#else
            const CUtensorMap* mt = (LAST == 16 || LAST == 32) ? &p.mbTail : &p.mb;
#endif
            constexpr int NQ = IS_PAIR ? 2 : 1;
#pragma unroll
            for (int wq = 0; wq < NQ; ++wq) {
              const uint32_t plane = bp + (uint32_t)(wq * L::BIAS_PLANE);
              for (int t = 0; t < QT - 1; ++t)
                mgTma3(plane + (uint32_t)(t * MG_BIAS_B), &p.mb, bFull, t * MG_BK, (qt0 + wq) * MG_BQ, h);
              mgTma3(plane + (uint32_t)((QT - 1) * MG_BIAS_B), mt, bFull, (QT - 1) * MG_BK, (qt0 + wq) * MG_BQ, h);
            }
            curCmb = cmb;
            ++bPh;
          }
          if constexpr (L::QSLOTS == 2) issueQG(k + 1);
          for (int t = 0; t < QT; ++t) {
            if (wrapped) mgBarWait(empty + st, ph ^ 1u);
            const uint32_t sAddr = mgSu(smem) + (uint32_t)(st * STG);
            mgBarExpect(full + st, (uint32_t)STG);
            if constexpr (E8) {
              constexpr int K_STG = RR * 2048;
              mgTma3(sAddr,         mqk, full + st, 2 * W + h * MG_D, t * MG_BK, row0);
              mgTma3(sAddr + K_STG, mv,  full + st, 2 * W + h * MG_D, t * MG_BK, row0);
            } else {
              mgTma4(sAddr, mqk, full + st, h * MG_D, t * MG_BK, 1, row0);
            }
            if (++st == NST) { st = 0; ph ^= 1u; wrapped = 1u; }
          }
          if constexpr (L::QSLOTS == 1) issueQG(k + 1);
        }
      }
      return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
    const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
    const int wq = IS_PAIR ? (wg >> 1) : 0;
    const int wr = IS_PAIR ? (wg & 1) : wg;
    const int ql = warp * 16 + g;
    const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
    const int bkb = lane >> 4;
#if !LF_FL90_MED_GATED_LAST_UNIFIED
    const int valid = n - (QT - 1) * MG_BK;
#endif
    const uint32_t biasBase = mgSu(smem) + (uint32_t)(O_BIAS + wq * L::BIAS_PLANE);
    const uint32_t onesAddr = mgSu(smem + L::O_ONES);

    auto maskBias = [&]() {
#if LF_FL90_MED_GATED_LAST_UNIFIED
      if constexpr (UNIFY_LAST) {
        const int lastCols = (lastB + 1) << 4;
        if (valid < lastCols) {
          const int r = tid >> 4;
          const int c = (lastCols - 16) + (tid & 15);
          if (c >= valid) {
            constexpr int NQ = IS_PAIR ? 2 : 1;
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
              const int tailBase = O_BIAS + q * L::BIAS_PLANE + (QT - 1) * MG_BIAS_B;
              if (lastB == 0) {
                *reinterpret_cast<uint16_t*>(smem + tailBase + r * 32 + ((c * 2) ^ (((r >> 2) & 1) << 4))) = 0xfc00u;
                *reinterpret_cast<uint16_t*>(smem + tailBase + (r + 32) * 32 + ((c * 2) ^ ((((r + 32) >> 2) & 1) << 4))) = 0xfc00u;
              } else if (lastB == 1) {
                *reinterpret_cast<uint16_t*>(smem + tailBase + r * 64 + ((c * 2) ^ (((r >> 1) & 3) << 4))) = 0xfc00u;
                *reinterpret_cast<uint16_t*>(smem + tailBase + (r + 32) * 64 + ((c * 2) ^ ((((r + 32) >> 1) & 3) << 4))) = 0xfc00u;
              } else {
                *reinterpret_cast<uint16_t*>(smem + tailBase + r * 128 + ((c * 2) ^ ((r & 7) << 4))) = 0xfc00u;
                *reinterpret_cast<uint16_t*>(smem + tailBase + (r + 32) * 128 + ((c * 2) ^ (((r + 32) & 7) << 4))) = 0xfc00u;
              }
            }
          }
        }
      } else {
        if (valid < LAST) {
          const int r = tid >> 4;
          const int c = (LAST - 16) + (tid & 15);
          if (c >= valid) {
            constexpr int NQ = IS_PAIR ? 2 : 1;
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
              const int tailBase = O_BIAS + q * L::BIAS_PLANE + (QT - 1) * MG_BIAS_B;
              if constexpr (LAST == 16) {
                *reinterpret_cast<uint16_t*>(smem + tailBase + r * 32 + ((c * 2) ^ (((r >> 2) & 1) << 4))) = 0xfc00u;
                *reinterpret_cast<uint16_t*>(smem + tailBase + (r + 32) * 32 + ((c * 2) ^ ((((r + 32) >> 2) & 1) << 4))) = 0xfc00u;
              } else if constexpr (LAST == 32) {
                *reinterpret_cast<uint16_t*>(smem + tailBase + r * 64 + ((c * 2) ^ (((r >> 1) & 3) << 4))) = 0xfc00u;
                *reinterpret_cast<uint16_t*>(smem + tailBase + (r + 32) * 64 + ((c * 2) ^ ((((r + 32) >> 1) & 3) << 4))) = 0xfc00u;
              } else {
                *reinterpret_cast<uint16_t*>(smem + tailBase + r * 128 + ((c * 2) ^ ((r & 7) << 4))) = 0xfc00u;
                *reinterpret_cast<uint16_t*>(smem + tailBase + (r + 32) * 128 + ((c * 2) ^ (((r + 32) & 7) << 4))) = 0xfc00u;
              }
            }
          }
        }
      }
#else
      if (valid < LAST) {
        const int r = tid >> 4;
        const int c = (LAST - 16) + (tid & 15);
        if (c >= valid) {
          constexpr int NQ = IS_PAIR ? 2 : 1;
#pragma unroll
          for (int q = 0; q < NQ; ++q) {
            const int tailBase = O_BIAS + q * L::BIAS_PLANE + (QT - 1) * MG_BIAS_B;
            if constexpr (LAST == 16) {
              *reinterpret_cast<uint16_t*>(smem + tailBase + r * 32 + ((c * 2) ^ (((r >> 2) & 1) << 4))) = 0xfc00u;
              *reinterpret_cast<uint16_t*>(smem + tailBase + (r + 32) * 32 + ((c * 2) ^ ((((r + 32) >> 2) & 1) << 4))) = 0xfc00u;
            } else if constexpr (LAST == 32) {
              *reinterpret_cast<uint16_t*>(smem + tailBase + r * 64 + ((c * 2) ^ (((r >> 1) & 3) << 4))) = 0xfc00u;
              *reinterpret_cast<uint16_t*>(smem + tailBase + (r + 32) * 64 + ((c * 2) ^ ((((r + 32) >> 1) & 3) << 4))) = 0xfc00u;
            } else {
              *reinterpret_cast<uint16_t*>(smem + tailBase + r * 128 + ((c * 2) ^ ((r & 7) << 4))) = 0xfc00u;
              *reinterpret_cast<uint16_t*>(smem + tailBase + (r + 32) * 128 + ((c * 2) ^ (((r + 32) & 7) << 4))) = 0xfc00u;
            }
          }
        }
      }
#endif
      asm volatile("barrier.cta.sync 1, 512;\n" ::: "memory");
    };

    int curCmb = -1, st = 0, prevSt = 0;
    uint32_t bPh = 0, ph = 0;
    int qt0, row0, h, cmb;
    for (int k = 0; itemAt(k, qt0, row0, h, cmb); ++k) {
      if (cmb != curCmb) {
        mgBarWait(bFull, bPh & 1u);
        maskBias();
        curCmb = cmb;
        ++bPh;
      }
      const int qt = qt0 + wq;
      const int q0 = qt * MG_BQ;
      const bool live = (row0 + wr) < p.rows;

      const int qsl = (L::QSLOTS == 1) ? 0 : (k & 1);
      mgBarWait(qFull + qsl, ((uint32_t)(k / L::QSLOTS)) & 1u);
      const uint32_t qSlot = mgSu(smem) + (uint32_t)(L::O_QGS + qsl * L::QGB);
      uint32_t qa[E8 ? 1 : 2][4];
      uint32_t ga[4], gb[E8 ? 1 : 4]; (void)gb;
      {
        const int rr = warp * 16 + (lane & 15);
        if constexpr (E8) {
          const uint32_t qS = qSlot + (uint32_t)(wg * 2048);
          const int sw = (rr >> 2) & 1;
          mgLdsm4x(qa[0], qS + (uint32_t)(rr * 32 + 16 * ((lane >> 4) ^ sw)));
          const uint8_t* G8s = smem + L::O_QGS + qsl * L::QGB + L::Q_BLK + wg * 2048;
#pragma unroll
          for (int et = 0; et < 4; ++et) {
            const int e = et * 8 + tig * 2;
            const uint32_t lo = (uint32_t)(*reinterpret_cast<const uint16_t*>(G8s + ql * 32 + e));
            const uint32_t hi = (uint32_t)(*reinterpret_cast<const uint16_t*>(G8s + (ql + 8) * 32 + e));
            ga[et] = lo | (hi << 16);
          }
        } else {
          const uint32_t qS = qSlot + (uint32_t)(wg * 4096);
          const int sw = (rr >> 1) & 3;
#pragma unroll
          for (int ks = 0; ks < 2; ++ks) {
            uint32_t v[4];
            mgLdsm4x(v, qS + (uint32_t)(rr * 64 + 16 * ((ks * 2 + (lane >> 4)) ^ sw)));
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const float2 f = __half22float2(mgAsH2(v[j]));
              qa[ks][j] = mgPack2(f.x * p.qs, f.y * p.qs);
            }
          }
          const half* G16s = reinterpret_cast<const half*>(smem + L::O_QGS + qsl * L::QGB + L::Q_BLK + wg * 4096);
#pragma unroll
          for (int et = 0; et < 4; ++et) {
            const int e = et * 8 + tig * 2;
            ga[et] = *reinterpret_cast<const uint32_t*>(G16s + ql * 32 + e);
            gb[et] = *reinterpret_cast<const uint32_t*>(G16s + (ql + 8) * 32 + e);
          }
        }
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      __syncwarp();
      if (lane == 0) mgBarArrive(qEmpty + qsl);

      float o[HACC ? 1 : 16], l[HACC ? 1 : 4];
      uint32_t oh[HACC ? 8 : 1], lh[HACC ? 2 : 1];
      (void)o; (void)l; (void)oh; (void)lh;
      if constexpr (HACC) {
#pragma unroll
        for (int i = 0; i < 8; ++i) oh[i] = 0u;
        lh[0] = 0u; lh[1] = 0u;
      } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) o[i] = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) l[i] = 0.f;
      }
      auto fenceAcc = [&]() {
        if constexpr (HACC) { mgFenceR(oh); mgFenceR(lh); }
        else { mgFenceF(o); mgFenceF(l); }
      };
      __half2 peaks = __float2half2_rn(-INFINITY);
      __half2 threshold = peaks;
      uint32_t bFold = 0u, ovfBad = 0u;
      (void)bFold; (void)ovfBad;

      auto attend = [&](int t, auto widthTag, auto t0Tag, auto lastTag) {
        constexpr int N = decltype(widthTag)::value;
        constexpr bool IS_T0 = decltype(t0Tag)::value;
        constexpr bool IS_LAST = decltype(lastTag)::value;
        const int s = st;
        const uint32_t sPh = ph;
        const uint32_t sAddr = mgSu(smem) + (uint32_t)(s * STG);
        const uint32_t bt = biasBase + (uint32_t)(t * MG_BIAS_B);

        uint32_t S[N / 4];
        if constexpr (N == 16) {
          uint32_t r4[4];
          mgLdsm4x(r4, bt + (uint32_t)(brow * 32 + (((bkb ^ ((brow >> 2) & 1))) << 4)));
          S[0] = r4[0]; S[1] = r4[1]; S[2] = r4[2]; S[3] = r4[3];
        } else if constexpr (N == 32) {
#pragma unroll
          for (int nb = 0; nb < 4; nb += 2) {
            uint32_t r4[4];
            mgLdsm4x(r4, bt + (uint32_t)(brow * 64 + ((((nb + bkb) ^ ((brow >> 1) & 3))) << 4)));
            S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
          }
        } else {
#pragma unroll
          for (int nb = 0; nb < N / 8; nb += 2) {
            uint32_t r4[4];
            mgLdsm4x(r4, bt + (uint32_t)(brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4)));
            S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
          }
        }

        if constexpr (!IS_T0) {
          mgWgWait0();
          fenceAcc();
          if (lane == 0) mgBarArrive(empty + prevSt);
        }

        mgBarWait(full + s, sPh);
        constexpr int K_STG = RR * 2048;
        const uint32_t kS = E8 ? (sAddr + (uint32_t)(wr * 2048)) : (sAddr + (uint32_t)(wr * 8192));
        const uint32_t vS = E8 ? (sAddr + (uint32_t)(K_STG + wr * 4096)) : (sAddr + (uint32_t)(wr * 8192 + 4096));

        mgFenceR(S);
        mgWgFence();
        if constexpr (E8) {
          const uint64_t kd = mgDesc32(kS);
          if constexpr (N == 64) mgMmaS8_64(S, qa[0], kd);
          else if constexpr (N == 48) mgMmaS8_48(S, qa[0], kd);
          else if constexpr (N == 32) mgMmaS8_32(S, qa[0], kd);
          else mgMmaS8_16(S, qa[0], kd);
        } else {
#pragma unroll
          for (int ks = 0; ks < 2; ++ks) {
            const uint64_t kd = mgDesc64(kS + (uint32_t)(ks * 32));
            if constexpr (N == 64) mgMmaS16_64(S, qa[ks], kd);
            else if constexpr (N == 48) mgMmaS16_48(S, qa[ks], kd);
            else if constexpr (N == 32) mgMmaS16_32(S, qa[ks], kd);
            else mgMmaS16_16(S, qa[ks], kd);
          }
        }
        mgWgCommit();
        mgWgWait0();
        mgFenceR(S);

        const uint32_t start = (vS >> 4) + ((onesAddr - vS) << 12);
        {
          auto hmaxOp = [](__half2 a, __half2 b) {
            if constexpr (HACC) return __hmax2_nan(a, b);
            else return __hmax2(a, b);
          };
          __half2 x0, x1;
          if constexpr (N == 64) {
            const __half2 a0 = hmaxOp(mgAsH2(S[0]),  mgAsH2(S[2])),  a1 = hmaxOp(mgAsH2(S[4]),  mgAsH2(S[6]));
            const __half2 a2 = hmaxOp(mgAsH2(S[8]),  mgAsH2(S[10])), a3 = hmaxOp(mgAsH2(S[12]), mgAsH2(S[14]));
            x0 = hmaxOp(hmaxOp(a0, a1), hmaxOp(a2, a3));
            const __half2 b0 = hmaxOp(mgAsH2(S[1]),  mgAsH2(S[3])),  b1 = hmaxOp(mgAsH2(S[5]),  mgAsH2(S[7]));
            const __half2 b2 = hmaxOp(mgAsH2(S[9]),  mgAsH2(S[11])), b3 = hmaxOp(mgAsH2(S[13]), mgAsH2(S[15]));
            x1 = hmaxOp(hmaxOp(b0, b1), hmaxOp(b2, b3));
          } else if constexpr (N == 48) {
            const __half2 a0 = hmaxOp(mgAsH2(S[0]), mgAsH2(S[2])), a1 = hmaxOp(mgAsH2(S[4]), mgAsH2(S[6]));
            const __half2 a2 = hmaxOp(mgAsH2(S[8]), mgAsH2(S[10]));
            x0 = hmaxOp(hmaxOp(a0, a1), a2);
            const __half2 b0 = hmaxOp(mgAsH2(S[1]), mgAsH2(S[3])), b1 = hmaxOp(mgAsH2(S[5]), mgAsH2(S[7]));
            const __half2 b2 = hmaxOp(mgAsH2(S[9]), mgAsH2(S[11]));
            x1 = hmaxOp(hmaxOp(b0, b1), b2);
          } else if constexpr (N == 32) {
            x0 = hmaxOp(hmaxOp(mgAsH2(S[0]), mgAsH2(S[2])), hmaxOp(mgAsH2(S[4]), mgAsH2(S[6])));
            x1 = hmaxOp(hmaxOp(mgAsH2(S[1]), mgAsH2(S[3])), hmaxOp(mgAsH2(S[5]), mgAsH2(S[7])));
          } else {
            x0 = hmaxOp(mgAsH2(S[0]), mgAsH2(S[2]));
            x1 = hmaxOp(mgAsH2(S[1]), mgAsH2(S[3]));
          }

          if constexpr (HACC) {
            if (IS_T0 || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
              __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
              both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
              both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
              const __half2 kOff = __float2half2_rn(4.0f), kLow = __float2half2_rn(MG_HACC_NONE);
              __half2 cOld = kLow;
              if constexpr (!IS_T0) { cOld = peaks; both = __hmax2_nan(both, cOld); }
              const float2 nf = __half22float2(both);
              if ((nf.x != -INFINITY) && !(nf.x >= MG_HACC_LO && nf.x <= MG_HACC_HI)) ovfBad |= 0x00008000u;
              if ((nf.y != -INFINITY) && !(nf.y >= MG_HACC_LO && nf.y <= MG_HACC_HI)) ovfBad |= 0x80000000u;
              const __half2 cNew = __floats2half2_rn(ceilf(nf.x), ceilf(nf.y));
              if constexpr (!IS_T0) {
                uint32_t sc;
                asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc)
                    : "r"(mgAsU32(__hsub2(__hmax2(cOld, kLow), __hmax2(cNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
                asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
                const __half2 sch = __hmul2(mgAsH2(sc), mgAsH2(0x14001400u));
                const __half2 c0h = __low2half2(sch), c1h = __high2half2(sch);
#pragma unroll
                for (int et = 0; et < 4; ++et) {
                  oh[2 * et]     = mgAsU32(__hmul2(mgAsH2(oh[2 * et]), c0h));
                  oh[2 * et + 1] = mgAsU32(__hmul2(mgAsH2(oh[2 * et + 1]), c1h));
                }
                lh[0] = mgAsU32(__hmul2(mgAsH2(lh[0]), c0h));
                lh[1] = mgAsU32(__hmul2(mgAsH2(lh[1]), c1h));
              }
              threshold = __hadd2(cNew, kOff);
              bFold = mgFoldBHacc(mgAsU32(__hmax2(cNew, kLow)));
              peaks = cNew;
            }
          } else {
            if (IS_T0 || __any_sync(~0u, __hgt2_mask(x0, __low2half2(threshold)) | __hgt2_mask(x1, __high2half2(threshold)))) {
              __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
              both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
              both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
              both = __hmax2(both, peaks);
              const float2 nf = __half22float2(both);
              if constexpr (!IS_T0) {
                const float2 of = __half22float2(peaks);
                const float c0 = exp2f(of.x - nf.x), c1 = exp2f(of.y - nf.y);
#pragma unroll
                for (int et = 0; et < 4; ++et) {
                  o[4 * et]     *= c0; o[4 * et + 1] *= c0;
                  o[4 * et + 2] *= c1; o[4 * et + 3] *= c1;
                }
                l[0] *= c0; l[1] *= c0; l[2] *= c1; l[3] *= c1;
              }
              threshold = __halves2half2(__float2half_rd(nf.x + 8.f), __float2half_rd(nf.y + 8.f));
              peaks = both;
            }
          }
        }

        fenceAcc();
        if constexpr (HACC) {
          const uint32_t b0 = mgAsU32(__low2half2(mgAsH2(bFold))), b1 = mgAsU32(__high2half2(mgAsH2(bFold)));
#pragma unroll
          for (int kk = 0; kk < N / 16; ++kk) {
            S[4 * kk + 0] = mgEx2Fold192s(S[4 * kk + 0], b0);
            S[4 * kk + 1] = mgEx2Fold192s(S[4 * kk + 1], b1);
            S[4 * kk + 2] = mgEx2Fold192s(S[4 * kk + 2], b0);
            S[4 * kk + 3] = mgEx2Fold192s(S[4 * kk + 3], b1);
            asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
            mgWgFence();
            const uint64_t vd = (2ull << 62) | (32ull << 32) | (start + (uint32_t)kk * (64u - (64u << 16)));
            mgMmaOLH(lh, oh, S + 4 * kk, vd);
          }
        } else {
          const __half2 p0 = __low2half2(peaks), p1 = __high2half2(peaks);
#pragma unroll
          for (int kk = 0; kk < N / 16; ++kk) {
            S[4 * kk + 0] = mgEx2h2(mgAsU32(__hsub2(mgAsH2(S[4 * kk + 0]), p0)));
            S[4 * kk + 1] = mgEx2h2(mgAsU32(__hsub2(mgAsH2(S[4 * kk + 1]), p1)));
            S[4 * kk + 2] = mgEx2h2(mgAsU32(__hsub2(mgAsH2(S[4 * kk + 2]), p0)));
            S[4 * kk + 3] = mgEx2h2(mgAsU32(__hsub2(mgAsH2(S[4 * kk + 3]), p1)));
            asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
            mgWgFence();
            const uint64_t vd = (2ull << 62) | (32ull << 32) | (start + (uint32_t)kk * (64u - (64u << 16)));
            mgMmaOL(l, o, S + 4 * kk, vd);
          }
        }
        mgWgCommit();
        if constexpr (IS_LAST) {
          mgWgWait0();
          fenceAcc();
          if (lane == 0) mgBarArrive(empty + s);
        }
        prevSt = s;
        if (++st == NST) { st = 0; ph ^= 1u; }
      };

      attend(0, std::integral_constant<int, 64>{}, std::true_type{}, std::false_type{});
#pragma unroll 1
      for (int t = 1; t < QT - 1; ++t)
        attend(t, std::integral_constant<int, 64>{}, std::false_type{}, std::false_type{});
#if LF_FL90_MED_GATED_LAST_UNIFIED
      if constexpr (UNIFY_LAST) {
        if (lastB == 0)      attend(QT - 1, std::integral_constant<int, 16>{}, std::false_type{}, std::true_type{});
        else if (lastB == 1) attend(QT - 1, std::integral_constant<int, 32>{}, std::false_type{}, std::true_type{});
        else if (lastB == 2) attend(QT - 1, std::integral_constant<int, 48>{}, std::false_type{}, std::true_type{});
        else                 attend(QT - 1, std::integral_constant<int, 64>{}, std::false_type{}, std::true_type{});
      } else {
        attend(QT - 1, std::integral_constant<int, LAST>{}, std::false_type{}, std::true_type{});
      }
#else
      attend(QT - 1, std::integral_constant<int, LAST>{}, std::false_type{}, std::true_type{});
#endif

      int nQt0, nRow0, nH, nCmb;
      if (!itemAt(k + 1, nQt0, nRow0, nH, nCmb) || nCmb != curCmb) {
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncwarp();
        if (lane == 0) mgBarArrive(bEmpty);
      }

      float inv0, inv1;
      if constexpr (HACC) {
        inv0 = (OUT_U8 ? p.outSc : 1.f) / __low2float(mgAsH2(lh[0]));
        inv1 = (OUT_U8 ? p.outSc : 1.f) / __low2float(mgAsH2(lh[1]));
      } else {
        inv0 = (OUT_U8 ? p.outSc : 1.f) / l[0];
        inv1 = (OUT_U8 ? p.outSc : 1.f) / l[2];
      }
      if constexpr (HACC) {
        const int i0 = q0 + warp * 16 + g, i1 = i0 + 8;
        if (live && p.pvOvf && ((i0 < n && (ovfBad & 0x00008000u)) || (i1 < n && (ovfBad & 0x80000000u))))
          atomicExch(p.pvOvf, 1u);
        uint32_t m0 = mgExpCarry2(lh[0]), m1 = mgExpCarry2(lh[1]);
#pragma unroll
        for (int et = 0; et < 4; ++et) {
          m0 |= mgExpCarry2(oh[2 * et]);
          m1 |= mgExpCarry2(oh[2 * et + 1]);
        }
        const bool bad0 = live && i0 < n && ((m0 & 0x80008000u) || !isfinite(inv0));
        const bool bad1 = live && i1 < n && ((m1 & 0x80008000u) || !isfinite(inv1));
        if ((bad0 || bad1) && p.pvOvf) atomicExch(p.pvOvf, 1u);
      }

      auto writeSide = [&](int side, float inv) {
        const int i = q0 + warp * 16 + side * 8 + g;
        const size_t dst = (size_t)(row0 + wr) * p.outRowStride + (size_t)i * p.outPosStride + (size_t)h * MG_D;
        auto evalGate = [&](int et) -> float2 {
          if constexpr (E8) {
            if constexpr (L::HAS_GATE_LUT) {
              const uint32_t g32 = ga[et];
              const uint32_t b0 = (side ? (g32 >> 16) : g32) & 0xFFu;
              const uint32_t b1 = (side ? (g32 >> 24) : (g32 >> 8)) & 0xFFu;
              const float* lut = reinterpret_cast<const float*>(smem + L::O_GLUT);
              return make_float2(lut[b0], lut[b1]);
            } else {
              uint32_t h2;
#if !defined(LF_E8_UNPACK_MOV) || LF_E8_UNPACK_MOV
              if (side) asm("{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, b;\n}\n" : "=r"(h2) : "r"(ga[et]));
              else      asm("{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, a;\n}\n" : "=r"(h2) : "r"(ga[et]));
#else
              const uint16_t u16 = (uint16_t)(side ? (ga[et] >> 16) : (ga[et] & 0xFFFFu));
              asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(u16));
#endif
              const float2 fv = __half22float2(mgAsH2(h2));
              float th0, th1;
              asm("tanh.approx.f32 %0, %1;\n" : "=f"(th0) : "f"(0.03125f * fv.x));
              asm("tanh.approx.f32 %0, %1;\n" : "=f"(th1) : "f"(0.03125f * fv.y));
              return make_float2(fmaf(0.5f, th0, 0.5f), fmaf(0.5f, th1, 0.5f));
            }
          } else {
            const float2 fv = __half22float2(mgAsH2(side ? gb[et] : ga[et]));
            float th0, th1;
            asm("tanh.approx.f32 %0, %1;\n" : "=f"(th0) : "f"(0.5f * fv.x));
            asm("tanh.approx.f32 %0, %1;\n" : "=f"(th1) : "f"(0.5f * fv.y));
            return make_float2(fmaf(0.5f, th0, 0.5f), fmaf(0.5f, th1, 0.5f));
          }
        };
        if constexpr (OUT_U8) {
          uint16_t r[4];
          bool sideBad = false;
          (void)sideBad;
#pragma unroll
          for (int et = 0; et < 4; ++et) {
            const float2 gv = evalGate(et);
            const float2 ov = HACC ? __half22float2(mgAsH2(oh[2 * et + side]))
                                   : make_float2(o[4 * et + 2 * side], o[4 * et + 2 * side + 1]);
            const float x0 = ov.x * inv * gv.x;
            const float x1 = ov.y * inv * gv.y;
            if constexpr (HACC) {
              if (!isfinite(x0) || !isfinite(x1)) sideBad = true;
            }
            const __nv_fp8x2_e4m3 e(make_float2(x0, x1));
            r[et] = *reinterpret_cast<const uint16_t*>(&e);
          }
          if constexpr (HACC) {
            if (live && i < n && sideBad && p.pvOvf) atomicExch(p.pvOvf, 1u);
          }
          const uint32_t a0 = (uint32_t)r[0] | ((uint32_t)r[1] << 16);
          const uint32_t a1 = (uint32_t)r[2] | ((uint32_t)r[3] << 16);
          const uint32_t b0 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? a0 : a1, 1);
          const uint32_t c0 = (tig & 1) ? b0 : a0;
          const uint32_t c1 = (tig & 1) ? a1 : b0;
          const uint32_t s0 = (c0 & 0x0000FFFFu) | ((c1 & 0x0000FFFFu) << 16);
          const uint32_t s1 = (c0 >> 16)         | (c1 & 0xFFFF0000u);
          const uint32_t d0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? s0 : s1, 2);
          const uint32_t e0 = (tig & 2) ? d0 : s0;
          const uint32_t e1 = (tig & 2) ? s1 : d0;
          if (live && i < n) {
            const int off = 8 * ((tig >> 1) + 2 * (tig & 1));
            *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(p.out) + dst + (size_t)off) = make_uint2(e0, e1);
          }
        } else {
          uint32_t r[4];
          bool sideBad = false;
          (void)sideBad;
#pragma unroll
          for (int et = 0; et < 4; ++et) {
            const float2 gv = evalGate(et);
            const float2 ov = HACC ? __half22float2(mgAsH2(oh[2 * et + side]))
                                   : make_float2(o[4 * et + 2 * side], o[4 * et + 2 * side + 1]);
            const float x0 = ov.x * inv * gv.x;
            const float x1 = ov.y * inv * gv.y;
            if (p.outBf16) {
              if constexpr (HACC) {
                if (!isfinite(x0) || !isfinite(x1)) sideBad = true;
              }
              const __nv_bfloat162 b = __floats2bfloat162_rn(x0, x1);
              r[et] = *reinterpret_cast<const uint32_t*>(&b);
            } else {
              const __half2 h2 = __floats2half2_rn(x0, x1);
              r[et] = *reinterpret_cast<const uint32_t*>(&h2);
              if constexpr (HACC) {
                if (mgExpCarry2(r[et]) & 0x80008000u) sideBad = true;
              }
            }
          }
          if constexpr (HACC) {
            if (live && i < n && sideBad && p.pvOvf) atomicExch(p.pvOvf, 1u);
          }
          const uint32_t e0 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[0] : r[1], 1);
          const uint32_t e1 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[2] : r[3], 1);
          const uint32_t a0 = (tig & 1) ? e0 : r[0], a1 = (tig & 1) ? r[1] : e0;
          const uint32_t a2 = (tig & 1) ? e1 : r[2], a3 = (tig & 1) ? r[3] : e1;
          const uint32_t f0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? a0 : a2, 2);
          const uint32_t f1 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? a1 : a3, 2);
          if (live && i < n) {
            const uint2 lo = (tig & 2) ? make_uint2(f0, f1) : make_uint2(a0, a1);
            const uint2 hi = (tig & 2) ? make_uint2(a2, a3) : make_uint2(f0, f1);
            const int c0 = 8 * tig;
            *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(p.out) + dst + c0)     = lo;
            *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(p.out) + dst + c0 + 4) = hi;
          }
        }
      };

      writeSide(0, inv0);
      writeSide(1, inv1);
    }
  };

  if constexpr (!L::HAS_SOLO) {
    runMode(std::true_type{});
  } else {
    if (isPairCta) runMode(std::true_type{});
    else runMode(std::false_type{});
  }
#else
  (void)p;
#endif
}

template <int QT, int LAST, bool E8, bool OUT_U8, bool HACC>
static void dispatchMedOne(MedGatedP p, int sms, cudaStream_t stream, bool usePdl) {
#if LF_FL90_MED_GATED_LAST_UNIFIED
  using L = MedGatedLay<QT, LAST == 0 ? 64 : LAST, E8>;
  auto kernel = medGated32K<QT, LAST, E8, OUT_U8, HACC>;
#else
  using L = MedGatedLay<QT, LAST, E8>;
  auto kernel = medGated32K<QT, LAST, E8, OUT_U8, HACC>;
#endif
  static LF_TLS bool ready = false;
  if (!ready) {
    const cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, L::BYTES);
    if (e != cudaSuccess) {
      fprintf(stderr, "flash90_med_gated: cudaFuncSetAttribute(%d) failed: %s\n", L::BYTES, cudaGetErrorString(e));
      exit(1);
    }
    ready = true;
  }

  unsigned grid = 0;
  constexpr int NPAIRS = QT / 2;
  if constexpr (!L::HAS_SOLO) {
    const int pGroups = NPAIRS * p.heads;
    const int maxP = (int)std::min<uint64_t>((uint64_t)pGroups * (uint64_t)p.rg2, (uint64_t)sms);
    int dummy = 0;
    p.pairS = buildMedSched(pGroups, maxP, p.rg2, dummy);
    p.soloS = MedSched{};
    p.pairCtas = p.pairS.ctas;
    grid = (unsigned)p.pairS.ctas;
  } else {
    struct OddCache { int heads = -1, rows = -1, sms = -1; MedSched ps{}, ss{}; int pairCtas = 0; unsigned grid = 0; };
    static LF_TLS OddCache cache{};
    if (cache.heads == p.heads && cache.rows == p.rows && cache.sms == sms) {
      p.pairS = cache.ps;
      p.soloS = cache.ss;
      p.pairCtas = cache.pairCtas;
      grid = cache.grid;
    } else {
      const int pGroups = NPAIRS * p.heads;
      const int sGroups = p.heads;
      const int maxP = (int)std::min<uint64_t>((uint64_t)pGroups * (uint64_t)p.rg2, (uint64_t)sms);
      const int maxS = (int)std::min<uint64_t>((uint64_t)sGroups * (uint64_t)p.rg4, (uint64_t)sms);
      if (maxP + maxS <= sms) {
        int dummy = 0;
        p.pairS = buildMedSched(pGroups, maxP, p.rg2, dummy);
        p.soloS = buildMedSched(sGroups, maxS, p.rg4, dummy);
        p.pairCtas = p.pairS.ctas;
        grid = (unsigned)(p.pairS.ctas + p.soloS.ctas);
      } else {
        constexpr int SOLO_W = E8 ? 100 : 130;
        int bestCost = 0x7fffffff, bestWhole = -1, bestPc = 0, bestSc = 0;
        MedSched bestPs{}, bestSs{};
        const int hiP = std::min(maxP, sms - 1);
        for (int pC = 1; pC <= hiP; ++pC) {
          const int sC = std::min(maxS, sms - pC);
          if (sC <= 0) continue;
          int pm = 0, sm = 0;
          MedSched ps = buildMedSched(pGroups, pC, p.rg2, pm);
          MedSched ss = buildMedSched(sGroups, sC, p.rg4, sm);
          const int cost = std::max(pm * 100, sm * SOLO_W);
          const int whole = (ps.spare == 0 && ss.spare == 0) ? 2 : ((ps.spare == 0 || ss.spare == 0) ? 1 : 0);
          if (cost < bestCost || (cost == bestCost && (whole > bestWhole || (whole == bestWhole && ps.ctas + ss.ctas > bestPc + bestSc)))) {
            bestCost = cost;
            bestWhole = whole;
            bestPc = ps.ctas;
            bestSc = ss.ctas;
            bestPs = ps;
            bestSs = ss;
          }
        }
        p.pairS = bestPs;
        p.soloS = bestSs;
        p.pairCtas = bestPc;
        grid = (unsigned)(bestPc + bestSc);
      }
      cache = { p.heads, p.rows, sms, p.pairS, p.soloS, p.pairCtas, grid };
    }
  }

  lf_tu::launchPdl(kernel, dim3(grid), dim3(L::THREADS), (size_t)L::BYTES, stream, usePdl, p);
}

template <int QT, bool E8, bool OUT_U8, bool HACC>
static void dispatchMedLast(const MedGatedP& p, int last, int sms, cudaStream_t stream, bool usePdl) {
#if LF_FL90_MED_GATED_LAST_UNIFIED
  // Unify single-mode !E8 (QT=6,8: proven faster/flat per-kernel in both orders) plus cold/never-launched
  // forms (all E8 && !OUT_U8 across QT=5..8, and QT=8 E8 && OUT_U8). Keep dual-mode QT=5,7 and hot
  // FP8 QT=6 E8 && OUT_U8 specialized to avoid Hopper L1 I-cache / per-kernel regression (48 -> 27 forms).
  if constexpr ((!E8 && (QT & 1) == 0) || (E8 && !OUT_U8) || (QT == 8 && E8 && OUT_U8)) {
    (void)last;
    dispatchMedOne<QT, 0, E8, OUT_U8, HACC>(p, sms, stream, usePdl);
  } else {
    if (last <= 16) dispatchMedOne<QT, 16, E8, OUT_U8, HACC>(p, sms, stream, usePdl);
    else if (last <= 32) dispatchMedOne<QT, 32, E8, OUT_U8, HACC>(p, sms, stream, usePdl);
    else if (last <= 48) dispatchMedOne<QT, 48, E8, OUT_U8, HACC>(p, sms, stream, usePdl);
    else dispatchMedOne<QT, 64, E8, OUT_U8, HACC>(p, sms, stream, usePdl);
  }
#else
  if (last <= 16) dispatchMedOne<QT, 16, E8, OUT_U8, HACC>(p, sms, stream, usePdl);
  else if (last <= 32) dispatchMedOne<QT, 32, E8, OUT_U8, HACC>(p, sms, stream, usePdl);
  else if (last <= 48) dispatchMedOne<QT, 48, E8, OUT_U8, HACC>(p, sms, stream, usePdl);
  else dispatchMedOne<QT, 64, E8, OUT_U8, HACC>(p, sms, stream, usePdl);
#endif
}

template <int QT, bool HACC>
static void dispatchMedQt(const MedGatedP& p, bool e8, int outKind, int last, int sms, cudaStream_t stream, bool usePdl) {
  if (e8) {
    if (outKind == 0) {
      dispatchMedLast<QT, true, true, HACC>(p, last, sms, stream, usePdl);
    } else {
#if LF_AF2_ONLY_ON
      fprintf(stderr, "flash90_med_gated: E8 non-u8 attention unavailable in LF_AF2_ONLY (outKind=%d, rebuild with LF_AF2_ONLY=0)\n", outKind);
      exit(1);
#else
      dispatchMedLast<QT, true, false, HACC>(p, last, sms, stream, usePdl);
#endif
    }
  } else {
    dispatchMedLast<QT, false, false, HACC>(p, last, sms, stream, usePdl);
  }
}

template <bool HACC>
static bool dispatchMedGated32(bool e8, int outKind, const half* qkvg, const half* bias, int stride,
                               void* out, int n, int heads, size_t rows, float scale,
                               size_t ors, size_t ops, float outSc, unsigned* pvOvf, int sms,
                               cudaStream_t stream, bool usePdl) {
  if constexpr (HACC) {
    if (!pvOvf) return false;
  }
  if (n < 257 || n > 512 || heads <= 0 || rows == 0 || sms < 114 || (stride % 8) != 0) return false;
  if (rows > ((size_t)1 << 20)) return false;
  if (outKind == 0 && !e8) return false;
  if (outKind < 0 || outKind > 2) return false;
  if (((uintptr_t)qkvg & 15u) != 0 || ((uintptr_t)out & 7u) != 0) return false;
  if (outKind == 0) {
    if ((ors % 8) != 0 || (ops % 8) != 0) return false;
  } else {
    if ((ors % 4) != 0 || (ops % 4) != 0) return false;
  }

  const size_t W = (size_t)heads * MG_D;
  const int qt = (n + MG_BQ - 1) / MG_BQ;
  if (qt < 5 || qt > 8) return false;
  const int last = (n - 1) % MG_BK + 1;

  MedGatedP p{};
  const auto l2 = CU_TENSOR_MAP_L2_PROMOTION_L2_256B;
  auto makeMap3L2 = [&](CUtensorMapDataType t, const void* ptr, std::array<uint64_t, 3> dims,
                        std::array<uint64_t, 2> strides, std::array<uint32_t, 3> box, CUtensorMapSwizzle sw) {
    CUtensorMap m{};
    const cuuint64_t sh[3] = { dims[0], dims[1], dims[2] };
    const cuuint64_t st[2] = { strides[0], strides[1] };
    const cuuint32_t bx[3] = { box[0], box[1], box[2] };
    const cuuint32_t sp[3] = { 1u, 1u, 1u };
    const CUresult rc = lf_tu::tmaEncoder()(
        &m, t, 3, const_cast<void*>(ptr), sh, st, bx, sp,
        CU_TENSOR_MAP_INTERLEAVE_NONE, sw, l2, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (rc != CUDA_SUCCESS) {
      fprintf(stderr, "flash90_med_gated: 3D tensor map failed (%d)\n", (int)rc);
      exit(1);
    }
    return m;
  };
  auto makeKv4D = [&](uint32_t rr) {
    CUtensorMap m{};
    const cuuint64_t shape[] = { (cuuint64_t)W, (cuuint64_t)n, 4u, (cuuint64_t)rows };
    const cuuint64_t pitch[] = { (cuuint64_t)4 * W * 2, (cuuint64_t)W * 2, (cuuint64_t)n * 4 * W * 2 };
    const cuuint32_t box[]   = { 32u, 64u, 2u, rr };
    const cuuint32_t step[]  = { 1u, 1u, 1u, 1u };
    const CUresult rc = lf_tu::tmaEncoder()(
        &m, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 4, const_cast<half*>(qkvg), shape, pitch, box, step,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B, l2, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (rc != CUDA_SUCCESS) {
      fprintf(stderr, "flash90_med_gated: 4D KV tensor map failed (%d)\n", (int)rc);
      exit(1);
    }
    return m;
  };

  const bool hasSolo = (qt & 1) != 0;
  if (e8) {
    p.mqk8 = makeMap3L2(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg,
                        { (uint64_t)8 * W, (uint64_t)n, (uint64_t)rows },
                        { (uint64_t)8 * W, (uint64_t)n * 8 * W },
                        { 32u, 64u, 2u }, CU_TENSOR_MAP_SWIZZLE_32B);
    p.mv16 = makeMap3L2(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg,
                        { (uint64_t)4 * W, (uint64_t)n, (uint64_t)rows },
                        { (uint64_t)4 * W * 2, (uint64_t)n * 4 * W * 2 },
                        { 32u, 64u, 2u }, CU_TENSOR_MAP_SWIZZLE_64B);
    p.mg   = makeMap3L2(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg,
                        { (uint64_t)8 * W, (uint64_t)n, (uint64_t)rows },
                        { (uint64_t)8 * W, (uint64_t)n * 8 * W },
                        { 32u, 64u, 2u }, CU_TENSOR_MAP_SWIZZLE_NONE);
    if (hasSolo) {
      p.mqk8_4 = makeMap3L2(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg,
                            { (uint64_t)8 * W, (uint64_t)n, (uint64_t)rows },
                            { (uint64_t)8 * W, (uint64_t)n * 8 * W },
                            { 32u, 64u, 4u }, CU_TENSOR_MAP_SWIZZLE_32B);
      p.mv16_4 = makeMap3L2(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg,
                            { (uint64_t)4 * W, (uint64_t)n, (uint64_t)rows },
                            { (uint64_t)4 * W * 2, (uint64_t)n * 4 * W * 2 },
                            { 32u, 64u, 4u }, CU_TENSOR_MAP_SWIZZLE_64B);
      p.mg_4   = makeMap3L2(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg,
                            { (uint64_t)8 * W, (uint64_t)n, (uint64_t)rows },
                            { (uint64_t)8 * W, (uint64_t)n * 8 * W },
                            { 32u, 64u, 4u }, CU_TENSOR_MAP_SWIZZLE_NONE);
    }
  } else {
    p.mqk8 = makeKv4D(2u);
    p.mv16 = makeMap3L2(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg,
                        { (uint64_t)4 * W, (uint64_t)n, (uint64_t)rows },
                        { (uint64_t)4 * W * 2, (uint64_t)n * 4 * W * 2 },
                        { 32u, 64u, 2u }, CU_TENSOR_MAP_SWIZZLE_64B);
    p.mg   = makeMap3L2(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg,
                        { (uint64_t)4 * W, (uint64_t)n, (uint64_t)rows },
                        { (uint64_t)4 * W * 2, (uint64_t)n * 4 * W * 2 },
                        { 32u, 64u, 2u }, CU_TENSOR_MAP_SWIZZLE_NONE);
    if (hasSolo) {
      p.mqk8_4 = makeKv4D(4u);
      p.mv16_4 = makeMap3L2(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg,
                            { (uint64_t)4 * W, (uint64_t)n, (uint64_t)rows },
                            { (uint64_t)4 * W * 2, (uint64_t)n * 4 * W * 2 },
                            { 32u, 64u, 4u }, CU_TENSOR_MAP_SWIZZLE_64B);
      p.mg_4   = makeMap3L2(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg,
                            { (uint64_t)4 * W, (uint64_t)n, (uint64_t)rows },
                            { (uint64_t)4 * W * 2, (uint64_t)n * 4 * W * 2 },
                            { 32u, 64u, 4u }, CU_TENSOR_MAP_SWIZZLE_NONE);
    }
  }

  p.mb = makeMap3L2(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias,
                    { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                    { (uint64_t)stride * 2, (uint64_t)n * stride * 2 },
                    { 64u, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_128B);
  if (last <= 16) {
    p.mbTail = makeMap3L2(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias,
                          { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                          { (uint64_t)stride * 2, (uint64_t)n * stride * 2 },
                          { 16u, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_32B);
  } else if (last <= 32) {
    p.mbTail = makeMap3L2(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias,
                          { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                          { (uint64_t)stride * 2, (uint64_t)n * stride * 2 },
                          { 32u, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_64B);
  }

  p.out = out;
  p.pvOvf = pvOvf;
  p.outRowStride = ors;
  p.outPosStride = ops;
  p.n = n;
  p.heads = heads;
  p.rows = (int)rows;
  p.rg2 = (int)((rows + 1) / 2);
  p.rg4 = (int)((rows + 3) / 4);
  p.qs = scale * MG_LOG2E;
  p.outSc = outSc;
  p.outBf16 = (outKind == 2);

  if (qt == 5) dispatchMedQt<5, HACC>(p, e8, outKind, last, sms, stream, usePdl);
  else if (qt == 6) dispatchMedQt<6, HACC>(p, e8, outKind, last, sms, stream, usePdl);
  else if (qt == 7) dispatchMedQt<7, HACC>(p, e8, outKind, last, sms, stream, usePdl);
  else dispatchMedQt<8, HACC>(p, e8, outKind, last, sms, stream, usePdl);
  return true;
}

}  // namespace

}  // namespace fl90
