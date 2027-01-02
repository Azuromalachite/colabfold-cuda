// msa_colpack90_tu.cu - Dedicated sm_90a TU for Track A9-1 Pre-Packed Contiguous MSA Column Attention.
//   1. msaColQkvgE8PackK:    4-WG BM=256 (1 col x 4 kt) E4M3 QKVG with double-buffered Ys0/Ys1 bulk TMA stores
//                            -> contiguous [col, h] 68 KB item [Q_sw32 | K_sw32 | VT+Ones_sw64 | G_lin].
//   2. msaColFlash90E8PackK: 3-slot single-TMA 68 KB bulk load, ZERO barWait in kt loop, ZERO V transpose,
//                            pv8Code + prmt6420 + mmaOL_H8 (1979 TFLOP/s), Q0*K(kt+1)/P1*V(kt) overlap,
//                            SMEM G + 3D TMA O store!
//   3. msaColQkvgF16PackK:   4-WG BM=256 F16 QKVG with double-buffered 4 KB ping-pong bulk TMA stores
//                            -> contiguous [col, h] 96 KB [Q16_sw64 | K16_sw64 | V16_sw64] + 16 KB [G8_lin] (or 32 KB G16).
//   4. msaColFlash90F16PackK: 2-slot single-TMA 96 KB bulk load, ZERO barWait in kt loop, ex2h2Fold192s +
//                            mmaOL_H16 (989 TFLOP/s), Q0*K(kt+1)/P1*V(kt) overlap, contiguous G + BF16 out!
// Kept in a dedicated TU per af2/src/fp8pair.cu so nvcc register allocation on af2.cu is never perturbed.
//
// ----------------------------------------------------------------------------
// "THE BEER-WARE LICENSE" (Revision 42):
// Adapted from af3/src/{flash90_4x4_8_tu.cu, flash90_4x4_16_tu.cu, flash90_kern.cuh} & af2/src/msa_attn90_tu.cu
// in localfold/colabfold-challenge. As long as you retain this notice you can do
// whatever you want with this stuff. If we meet some day, and you think this
// stuff is worth it, you can buy the original authors a beer in return.
// ----------------------------------------------------------------------------
#define LF_TLS thread_local
#define LF_COLPACK90_TU 1
#ifndef LF_AF2_COLPACK90_NOSPILL
#define LF_AF2_COLPACK90_NOSPILL 1  // (eliminate msaColFlash90F16PackK<1,1> register spill on sm_90a; same bytes)
#endif
#ifndef LF_HOPPER_NO_SERIAL_WAITS2
#define LF_HOPPER_NO_SERIAL_WAITS2 0
#endif
#include "../../af3/src/tu_common.cuh"
#include "msa_colpack90.h"
#include <algorithm>
#include <cstdio>

namespace colpack90 {

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define CP90_DEVI static __device__ __forceinline__

namespace {

CP90_DEVI uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
CP90_DEVI __half2 asH2(uint32_t u) { return *reinterpret_cast<const __half2*>(&u); }
CP90_DEVI uint32_t asU32(__half2 h) { return *reinterpret_cast<const uint32_t*>(&h); }
CP90_DEVI void barInit(uint64_t* b, uint32_t c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(b)), "r"(c) : "memory"); }
CP90_DEVI void barInitFence() { asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
CP90_DEVI void barArrive(uint64_t* b) { asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(su(b)) : "memory"); }
CP90_DEVI void barExpect(uint64_t* b, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" :: "r"(su(b)), "r"(bytes) : "memory");
}
CP90_DEVI void barWait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok)
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(su(b)), "r"(phase) : "memory");
}
CP90_DEVI void tma3(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2 = 0) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
CP90_DEVI void tmaBulk1D(uint32_t dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(su(bar)) : "memory");
}
CP90_DEVI void prefetchMap(const CUtensorMap* m) { asm volatile("prefetch.tensormap [%0];\n" :: "l"(m) : "memory"); }
template <int N> CP90_DEVI void regsInc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(N) : "memory"); }
template <int N> CP90_DEVI void regsDec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(N) : "memory"); }
CP90_DEVI void wgFence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
CP90_DEVI void wgCommit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
CP90_DEVI void wgWait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
CP90_DEVI void wgWait2() { asm volatile("wgmma.wait_group.sync.aligned 2;\n" ::: "memory"); }
CP90_DEVI void wgWait1() { asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); }
template <int N> CP90_DEVI void fenceR(uint32_t (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+r"(a[i]) :: "memory");
}
CP90_DEVI uint64_t desc128(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
CP90_DEVI uint64_t desc64(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
CP90_DEVI uint64_t desc32(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62);
}
CP90_DEVI uint32_t packH(float lo, float hi) {
  uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
CP90_DEVI uint32_t packB(float lo, float hi) {
  uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
CP90_DEVI uint32_t e8x2(float lo, float hi) {
  uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(r) : "f"(lo), "f"(hi)); return (uint32_t)r;
}
CP90_DEVI float2 e4x2f(uint32_t u16) {
  uint32_t h2; asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"((uint16_t)u16));
  return __half22float2(asH2(h2));
}
CP90_DEVI uint32_t hmul2(uint32_t a, uint32_t b) {
  uint32_t r; asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b)); return r;
}
CP90_DEVI uint32_t habsMax2(uint32_t a, uint32_t b) {
  uint32_t r; asm("max.NaN.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b & 0x7fff7fffu)); return r;
}
CP90_DEVI bool hOvfBad(uint32_t h) {
  return ((h & 0x7c00u) == 0x7c00u) || ((h & 0x7c000000u) == 0x7c000000u);
}
CP90_DEVI float ex2f(float x) {
  float r; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r;
}
CP90_DEVI float sigf(float x) {
  float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * x)); return fmaf(0.5f, th, 0.5f);
}
// Track A13: compact uint8_t G8 = round(sigmoid(2 * halfG) * 255) = round(127.5 * tanh(halfG) + 127.5).
// Eliminates 100% of epilogue SFU/tanh in both E8 and F16 flash kernels AND halves F16 gPack HBM traffic!
CP90_DEVI uint16_t sigG8x2(uint32_t hHalfG) {
  uint32_t th, sg;
  asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th) : "r"(hHalfG));
  const uint32_t c1275 = 0x57f857f8u;  // half2(127.5, 127.5) exact in IEEE FP16
  asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(sg) : "r"(c1275), "r"(th), "r"(c1275));
  const float2 f = __half22float2(asH2(sg));
  const uint32_t u0 = min(255u, (uint32_t)__float2uint_rn(fmaxf(0.f, f.x)));
  const uint32_t u1 = min(255u, (uint32_t)__float2uint_rn(fmaxf(0.f, f.y)));
  return (uint16_t)(u0 | (u1 << 8));
}
CP90_DEVI uint32_t foldBpv8(uint32_t c) {
  uint32_t b; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(b) : "r"(c), "r"(0x80088008u), "r"(0x00400040u)); return b;
}
CP90_DEVI uint32_t pv8Code(uint32_t s, uint32_t b) {
  uint32_t r; asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(s), "r"(0x00080008u), "r"(b)); return r;
}
CP90_DEVI uint32_t prmt6420(uint32_t a, uint32_t b) {
  uint32_t r; asm("prmt.b32 %0, %1, %2, 0x6420;" : "=r"(r) : "r"(a), "r"(b)); return r;
}
CP90_DEVI uint32_t foldB192s(uint32_t x) {
  uint32_t b; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(b) : "r"(x), "r"(0x80208020u), "r"(0x02240224u)); return b;
}
CP90_DEVI uint32_t ex2h2Fold192s(uint32_t s, uint32_t b) {
  uint32_t r, q;
  asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(s), "r"(0x00200020u), "r"(b));
  asm("shf.l.clamp.b32 %0, 0, %1, 5;" : "=r"(q) : "r"(r));
  return q;
}
CP90_DEVI void lanes4x4w(int tig, uint32_t (&a)[4]) {
  const uint32_t t0 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? a[0] : a[1], 1);
  const uint32_t t1 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? a[2] : a[3], 1);
  uint32_t b0 = (tig & 1) ? t0 : a[0], b1 = (tig & 1) ? a[1] : t0;
  uint32_t b2 = (tig & 1) ? t1 : a[2], b3 = (tig & 1) ? a[3] : t1;
  const uint32_t s0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? b0 : b2, 2);
  const uint32_t s1 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? b1 : b3, 2);
  a[0] = (tig & 2) ? s0 : b0; a[1] = (tig & 2) ? s1 : b1;
  a[2] = (tig & 2) ? b2 : s0; a[3] = (tig & 2) ? b3 : s1;
}

// ---- WGMMA primitives ----
template <int OFFA, int OFFB, int SD>
CP90_DEVI void mmaE8_128SS_h(uint32_t (&d)[32], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %32, %36;\nadd.u32 lb, %34, %37;\n"
      "mov.b64 da, {la, %33};\nmov.b64 db, {lb, %35};\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, da, db, 0, 1, 1;\n}\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),
        "=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15]),
        "=r"(d[16]),"=r"(d[17]),"=r"(d[18]),"=r"(d[19]),"=r"(d[20]),"=r"(d[21]),"=r"(d[22]),"=r"(d[23]),
        "=r"(d[24]),"=r"(d[25]),"=r"(d[26]),"=r"(d[27]),"=r"(d[28]),"=r"(d[29]),"=r"(d[30]),"=r"(d[31])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %32, %36;\nadd.u32 lb, %34, %37;\n"
      "mov.b64 da, {la, %33};\nmov.b64 db, {lb, %35};\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, da, db, 1, 1, 1;\n}\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
        "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
        "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),
        "+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  }
}

template <int OFFA, int OFFB, int SD>
CP90_DEVI void mmaF16_128SS_h(uint32_t (&d)[32], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %32, %36;\nadd.u32 lb, %34, %37;\n"
      "mov.b64 da, {la, %33};\nmov.b64 db, {lb, %35};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, da, db, 0, 1, 1, 0, 0;\n}\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),
        "=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15]),
        "=r"(d[16]),"=r"(d[17]),"=r"(d[18]),"=r"(d[19]),"=r"(d[20]),"=r"(d[21]),"=r"(d[22]),"=r"(d[23]),
        "=r"(d[24]),"=r"(d[25]),"=r"(d[26]),"=r"(d[27]),"=r"(d[28]),"=r"(d[29]),"=r"(d[30]),"=r"(d[31])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %32, %36;\nadd.u32 lb, %34, %37;\n"
      "mov.b64 da, {la, %33};\nmov.b64 db, {lb, %35};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, da, db, 1, 1, 1, 0, 0;\n}\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
        "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
        "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),
        "+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  }
}

CP90_DEVI void mmaS_E8_SS_h(uint32_t (&d)[16], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, 0, 1, 1;\n"
    : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),
      "=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15])
    : "l"(da), "l"(db));
}

CP90_DEVI void mmaOL_H8(uint32_t (&l)[2], uint32_t (&d)[8], const uint32_t* a, uint64_t b) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n40k32.f16.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9}, {%10,%11,%12,%13}, %14, 1, 1, 1;\n"
    : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
      "+r"(l[0]),"+r"(l[1])
    : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]), "l"(b));
}

template <int SD>
CP90_DEVI void mmaS_F16_SS_h(uint32_t (&d)[16], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, 0, 1, 1, 0, 0;\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),
        "=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15])
      : "l"(da), "l"(db));
  } else {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, 1, 1, 1, 0, 0;\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
        "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15])
      : "l"(da), "l"(db));
  }
}

CP90_DEVI void mmaOL_H16(uint32_t (&l)[2], uint32_t (&d)[8], const uint32_t* a, uint64_t b) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n40k16.f16.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9}, {%10,%11,%12,%13}, %14, 1, 1, 1, 1;\n"
    : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
      "+r"(l[0]),"+r"(l[1])
    : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]), "l"(b));
}

}  // namespace
#endif

// =================================================================================================
// Kernel 1: msaColQkvgE8PackK
//   4-WG BM=256 (1 col x 4 kt tiles), double-buffered Ys0/Ys1 (10 KB/buf x 2 = 20 KB/WG -> 80 KB?
//   Wait: 4 heads x 2560 B = 10,240 B per ping-pong buf -> 4 WGs x 2 x 10,240 = 81,920 B ->
//   sX (65,536) + sW (2 slots x 32,768 = 65,536) + sYs (81,920) + sGb (1,024) + bars (128) = 214,144 B!)
//   Every head write is a 1D contiguous bulk TMA store (2048 B for Q/K/G, 2560 B for VT|Ones)!
// =================================================================================================
struct LayColQkvgE8Pack {
  static constexpr int NCWG = 4, NTHR = (NCWG + 1) * 128, NSLOT = 2;
  static constexpr int YBUF_B = 4 * 2560;               // 10,240 B (4 heads x 2560 B max)
  static constexpr int X_O    = 0;                      // 65,536 B (2 slabs x 4 WGs x 8192 B)
  static constexpr int W_O    = 65536;                  // 65,536 B (2 slots x 32768 B)
  static constexpr int YS_O   = W_O + NSLOT * 32768;    // 81,920 B (4 WGs x 2 ping-pong x 10240 B)
  static constexpr int GB_O   = YS_O + NCWG * 2 * YBUF_B; // 1,024 B
  static constexpr int BAR_O  = GB_O + 1024;            // 128 B
  static constexpr int SMEM   = BAR_O + 128;            // 214,144 <= 232,448
};
static_assert(LayColQkvgE8Pack::SMEM <= 232448, "msaColQkvgE8PackK shared memory");

__global__ void __launch_bounds__(LayColQkvgE8Pack::NTHR, 1)
msaColQkvgE8PackK(const __grid_constant__ ColQkvgE8PackParams p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using L = LayColQkvgE8Pack;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX  = smem + L::X_O;
  uint8_t* sW  = smem + L::W_O;
  uint8_t* sYs = smem + L::YS_O;
  float*   sGb = reinterpret_cast<float*>(smem + L::GB_O);
  uint64_t* bars   = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t* wFull  = bars;
  uint64_t* wEmpty = wFull + L::NSLOT;
  uint64_t* xFull  = wEmpty + L::NSLOT;
  uint64_t* xEmpty = xFull + 1;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int stride = (int)gridDim.x, first = (int)blockIdx.x;
  // Whole rounds of tiles; the tiles of the last round are split over `parts` blocks each by pairs of weight slabs.
  const int nFull = first < p.full ? (p.full - first + stride - 1) / stride : 0;
  const int nIter = nFull + (first < (p.totalTiles - p.full) * p.parts ? 1 : 0);
  const int tailTile = p.full + first / p.parts, tailN = 4 / p.parts, tailJp = (first % p.parts) * tailN;

  if (tid < 256) sGb[tid] = p.gb ? (p.gb[tid] * p.gbScale) : 0.f;
  // Pre-fill the 512 B Ones tails (0x18 = 1/16 in E4M3) inside EVERY ping-pong Ys buffer ONCE!
  // 4 WGs x 2 bufs x 4 heads x 128 uint32 = 4096 uint32; 640 threads -> ~7 stores/thread!
  for (int idx = tid; idx < L::NCWG * 2 * 4 * 128; idx += L::NTHR) {
    const int headIdx = idx >> 7;
    const int w = idx & 127;
    const int bufIdx = headIdx >> 2;
    const int hh = headIdx & 3;
    *reinterpret_cast<uint32_t*>(sYs + bufIdx * L::YBUF_B + hh * 2560 + 2048 + w * 4) = 0x18181818u;
  }
  if (tid == 0) {
    for (int s = 0; s < L::NSLOT; ++s) { barInit(wFull + s, 1); barInit(wEmpty + s, 4 * L::NCWG); }
    barInit(xFull, 1); barInit(xEmpty, 4 * L::NCWG);
    barInitFence();
    prefetchMap(&p.tm_x);
    prefetchMap(&p.tm_w);
  }
  __syncthreads();

  if (wg == 0) {
    regsDec<24>();
    if (warp == 0 && lane == 0) {
      uint32_t uW = 0;
      for (int it = 0; it < nIter; ++it) {
        const bool isTail = it >= nFull;
        const int tile = isTail ? tailTile : first + it * stride;
        const int jLo = isTail ? 2 * tailJp : 0, jHi = isTail ? 2 * (tailJp + tailN) : 8;
        const int col = tile / p.kGroups;
        const int kg  = tile - col * p.kGroups;
        if (it > 0) barWait(xEmpty, (it - 1) & 1);
        barExpect(xFull, 65536);
#pragma unroll
        for (int cw = 0; cw < 4; ++cw) {
          const int k0 = (kg * 4 + cw) * 64;
          tma3(su(sX) + (uint32_t)cw * 8192u,          &p.tm_x, xFull, 0,   k0, col);
          tma3(su(sX) + 32768u + (uint32_t)cw * 8192u, &p.tm_x, xFull, 128, k0, col);
        }
#pragma unroll 1
        for (int j = jLo; j < jHi; ++j, ++uW) {
          const int s = (int)(uW & 1u);
          const uint32_t ph = uW >> 1;
          if (ph > 0) barWait(wEmpty + s, (ph - 1) & 1);
          const uint32_t dst = su(sW) + (uint32_t)s * 32768u;
          barExpect(wFull + s, 32768);
          tma3(dst,         &p.tm_w, wFull + s, 0,   j * 128);
          tma3(dst + 16384, &p.tm_w, wFull + s, 128, j * 128);
        }
      }
    }
    __syncwarp();
    return;
  }

  regsInc<112>();
  const int cw = wg - 1, wiw = warp & 3, g = lane >> 2, tig = lane & 3;
  const int rl = wiw * 16 + g;
  const bool elect = (wiw == 0) && (lane == 0);
  uint8_t* myYs0 = sYs + (cw * 2) * L::YBUF_B;
  const uint64_t dx0 = desc128(su(sX) + (uint32_t)(cw * 8192));
  const uint32_t xlo = (uint32_t)dx0, xhi = (uint32_t)(dx0 >> 32);
  const uint32_t uW0 = su(sW);
  const uint32_t qScH = packH(p.sQ, p.sQ);
  const uint32_t kScH = packH(p.sK, p.sK);
  const uint32_t vScH = packH(p.sV, p.sV);
  const uint32_t gScH = packH(p.sG, p.sG);
  const uint32_t swP = ((uint32_t)rl >> 2) & 1u;
  const uint32_t kOff = (uint32_t)(16 * wiw + 4 * (g >> 1));
  const uint32_t sel1 = (g & 1) ? 0x7351u : 0x6240u;
  uint32_t uW = 0, ovfH = 0u;
  int pending = 0;

  for (int it = 0; it < nIter; ++it) {
    const bool isTail = it >= nFull;
    const int tile = isTail ? tailTile : first + it * stride;
    const int jpLo = isTail ? tailJp : 0, jpHi = isTail ? tailJp + tailN : 4;
    const int col = tile / p.kGroups;
    const int kg  = tile - col * p.kGroups;
    const int kt  = kg * 4 + cw;
    const bool ktValid = (kt < p.KT);
    barWait(xFull, it & 1);

    const uint64_t colBase = (uint64_t)(p.colPack + (size_t)col * 8u * (size_t)p.itemBytes);

    auto issueJE8 = [&](uint32_t (&a)[32], uint32_t uIdx) __attribute__((always_inline)) {
      const int s = (int)(uIdx & 1u);
      barWait(wFull + s, (uIdx >> 1) & 1u);
      const uint64_t dw = desc128(uW0 + (uint32_t)s * 32768u);
      const uint32_t wlo = (uint32_t)dw, whi = (uint32_t)(dw >> 32);
      wgFence();
      mmaE8_128SS_h<0,          0,          0>(a, xlo, xhi, wlo, whi);
      mmaE8_128SS_h<32,         32,         1>(a, xlo, xhi, wlo, whi);
      mmaE8_128SS_h<64,         64,         1>(a, xlo, xhi, wlo, whi);
      mmaE8_128SS_h<96,         96,         1>(a, xlo, xhi, wlo, whi);
      mmaE8_128SS_h<32768,      16384,      1>(a, xlo, xhi, wlo, whi);
      mmaE8_128SS_h<32768 + 32, 16384 + 32, 1>(a, xlo, xhi, wlo, whi);
      mmaE8_128SS_h<32768 + 64, 16384 + 64, 1>(a, xlo, xhi, wlo, whi);
      mmaE8_128SS_h<32768 + 96, 16384 + 96, 1>(a, xlo, xhi, wlo, whi);
      wgCommit();
    };
    auto epilogueJE8 = [&](const uint32_t (&a)[32], int j) __attribute__((always_inline)) {
      if (!ktValid) return;
      uint32_t peak0 = 0u, peak1 = 0u;

      // Wait for the older ping-pong buffer (2 steps ago) to finish TMA read!
      if (pending >= 2) {
        if (elect) asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
      }
      uint8_t* Ys = myYs0 + (j & 1) * L::YBUF_B;
      const uint32_t ysA = su(Ys);
      const int kind = j >> 1, halfJ = j & 1, h0 = halfJ * 4;

      if (kind == 0 || kind == 1) {
        // Q_sw32 or K_sw32 -> 4 heads x 2048 B (placed at stride 2560 B in Ys to keep Ones tails untouched!)
        const uint32_t scH = (kind == 0) ? qScH : kScH;
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const int hh = nb >> 2;
          const uint32_t off = ((((uint32_t)(nb >> 1) & 1u) ^ swP) << 4) + ((uint32_t)(nb & 1) << 3) + 2u * tig;
          uint16_t e0, e1;
          const uint32_t v0 = hmul2(a[2 * nb],     scH);
          const uint32_t v1 = hmul2(a[2 * nb + 1], scH);
          peak0 = habsMax2(peak0, v0);
          peak1 = habsMax2(peak1, v1);
          asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e0) : "r"(v0));
          asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e1) : "r"(v1));
          *reinterpret_cast<uint16_t*>(Ys + hh * 2560u + rl * 32u + off)       = e0;
          *reinterpret_cast<uint16_t*>(Ys + hh * 2560u + (rl + 8) * 32u + off) = e1;
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
        if (elect) {
          const uint64_t secOff = (uint64_t)kind * (uint64_t)p.secBytes + (uint64_t)kt * 2048ull;
#pragma unroll
          for (int hh = 0; hh < 4; ++hh)
            asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], 2048;\n"
                         :: "l"(colBase + (uint64_t)(h0 + hh) * (uint64_t)p.itemBytes + secOff),
                            "r"(ysA + (uint32_t)hh * 2560u) : "memory");
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        }
      } else if (kind == 2) {
        // VT_sw64 (2048 B) + pre-filled Ones (512 B at +2048) -> 2560 B contiguous bulk TMA store!
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          uint16_t eA, eB;
          const uint32_t v0 = hmul2(a[2 * nb],     vScH);
          const uint32_t v1 = hmul2(a[2 * nb + 1], vScH);
          peak0 = habsMax2(peak0, v0);
          peak1 = habsMax2(peak1, v1);
          asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(eA) : "r"(v0));
          asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(eB) : "r"(v1));
          const uint32_t z = (uint32_t)eA | ((uint32_t)eB << 16);
          const uint32_t o1 = __shfl_xor_sync(0xffffffffu, z, 4);
          const uint32_t u = (g & 1) ? __byte_perm(o1, z, sel1) : __byte_perm(z, o1, sel1);
          const int c = 8 * nb + 2 * tig + (g & 1);
          const int hh = c >> 5, dc = c & 31;
          const uint32_t addr = ysA + (uint32_t)hh * 2560u + (uint32_t)dc * 64u + (kOff ^ (((uint32_t)(dc >> 1) & 3u) << 4));
          asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(addr), "r"(u) : "memory");
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
        if (elect) {
          const uint64_t secOff = 2ull * (uint64_t)p.secBytes + (uint64_t)kt * 2560ull;
#pragma unroll
          for (int hh = 0; hh < 4; ++hh)
            asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], 2560;\n"
                         :: "l"(colBase + (uint64_t)(h0 + hh) * (uint64_t)p.itemBytes + secOff),
                            "r"(ysA + (uint32_t)hh * 2560u) : "memory");
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        }
      } else {
        // G_lin -> 4 heads x [64][32] linear uint8_t G8 = round(sigmoid(g)*255) (or E4M3 when LF_AF2_COLPACK_G8=0).
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const int hh = nb >> 2, col = 8 * nb + 2 * tig, lc = col & 31;
          const float2 bv = *reinterpret_cast<const float2*>(sGb + halfJ * 128 + col);
          const uint32_t bh = packH(bv.x, bv.y);
          uint32_t h0, h1;
          asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(h0) : "r"(a[2 * nb]),     "r"(gScH), "r"(bh));
          asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(h1) : "r"(a[2 * nb + 1]), "r"(gScH), "r"(bh));
          peak0 = habsMax2(peak0, h0);
          peak1 = habsMax2(peak1, h1);
#if LF_AF2_COLPACK_G8
          const uint16_t e0 = sigG8x2(h0), e1 = sigG8x2(h1);
#else
          uint16_t e0, e1;
          asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e0) : "r"(h0));
          asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e1) : "r"(h1));
#endif
          *reinterpret_cast<uint16_t*>(Ys + hh * 2560u + rl * 32u + lc)       = e0;
          *reinterpret_cast<uint16_t*>(Ys + hh * 2560u + (rl + 8) * 32u + lc) = e1;
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
        if (elect) {
          const uint64_t secOff = 2ull * (uint64_t)p.secBytes + (uint64_t)p.vtSecBytes + (uint64_t)kt * 2048ull;
#pragma unroll
          for (int hh = 0; hh < 4; ++hh)
            asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], 2048;\n"
                         :: "l"(colBase + (uint64_t)(h0 + hh) * (uint64_t)p.itemBytes + secOff),
                            "r"(ysA + (uint32_t)hh * 2560u) : "memory");
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        }
      }
      ++pending;
      if (64 * kt + rl < p.N) ovfH = habsMax2(ovfH, peak0);
      if (64 * kt + rl + 8 < p.N) ovfH = habsMax2(ovfH, peak1);
    };

    // Double-buffered acc0/acc1 overlap per pair jp=0..3 + early xEmpty release before epilogueJ(7)!
    uint32_t acc0[32], acc1[32];
#pragma unroll 1
    for (int jp = jpLo; jp < jpHi; ++jp) {
      const int j0 = 2 * jp, j1 = 2 * jp + 1;
      const uint32_t u0 = uW + (uint32_t)(2 * (jp - jpLo)), u1 = u0 + 1u;
      issueJE8(acc0, u0);
      issueJE8(acc1, u1);
      wgWait1();
      fenceR(acc0);
      __syncwarp();
      if (lane == 0) barArrive(wEmpty + (u0 & 1u));
      epilogueJE8(acc0, j0);

      wgWait0();
      fenceR(acc1);
      __syncwarp();
      if (lane == 0) {
        barArrive(wEmpty + (u1 & 1u));
        if (jp == jpHi - 1) barArrive(xEmpty);
      }
      epilogueJE8(acc1, j1);
    }
    uW += 8u;
  }
  if (elect) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
  if (hOvfBad(ovfH) && p.pvOvf) atomicExch(p.pvOvf, 1u);
#else
  if (threadIdx.x == 0) __trap();
#endif
}

// =================================================================================================
// Kernel 2: msaColFlash90E8PackK<APPROX, AHEAD>
//   3-slot single-TMA 68 KB bulk load of entire (col, h) item: [Q_sw32 | K_sw32 | VT|Ones_sw64 | G_lin].
//   ZERO barWait in kt loop, ZERO V transpose, pv8Code + prmt6420 + mmaOL_H8 (1979 TFLOP/s),
//   full Q0*K(kt+1) / P1*V(kt) overlap, SMEM G, 3D TMA store O!
// =================================================================================================
struct LayColFlashE8Pack {
  static constexpr int NCWG = 4, NTHR = (NCWG + 1) * 128, NST = 3;
  static constexpr int SLOT_B = 69632;                  // 68 KB = 3*16 KB + 20 KB (supports N <= 512)
  static constexpr int O_STG_WG = 4096;                 // 2 Q-tiles x 2048 B per WG
  static constexpr int SLOT_O = 0;                      // 208,896 B (3 x 69,632 B)
  static constexpr int OSTG_O = NST * SLOT_B;           // 16,384 B (4 WGs x 4096 B)
  static constexpr int BAR_O  = OSTG_O + NCWG * O_STG_WG; // 128 B
  static constexpr int SMEM   = BAR_O + 128;            // 225,408 <= 232,448
};
static_assert(LayColFlashE8Pack::SMEM <= 232448, "msaColFlash90E8PackK shared memory");

template <bool APPROX, bool AHEAD>
__global__ void __launch_bounds__(LayColFlashE8Pack::NTHR, 1)
msaColFlash90E8PackK(const __grid_constant__ ColFlashE8PackParams p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using L = LayColFlashE8Pack;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sSlot = smem + L::SLOT_O;
  uint8_t* sOstg = smem + L::OSTG_O;
  uint64_t* bars      = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t* slotFull  = bars;
  uint64_t* slotEmpty = slotFull + L::NST;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int stride = (int)gridDim.x, first = (int)blockIdx.x;
  const int nItems = first < p.items ? (p.items - first + stride - 1) / stride : 0;

  if (tid == 0) {
    for (int s = 0; s < L::NST; ++s) { barInit(slotFull + s, 1); barInit(slotEmpty + s, L::NCWG); }
    barInitFence();
    prefetchMap(&p.mo);
  }
  __syncthreads();

  if (wg == L::NCWG) {
    regsDec<24>();
    if ((warp & 3) == 0 && lane == 0) {
      for (int it = 0; it < nItems; ++it) {
        const int s = it % L::NST;
        if (it >= L::NST) barWait(slotEmpty + s, ((it / L::NST) - 1) & 1);
        const int item = first + it * stride;
        const uint8_t* src = p.colPack + (size_t)item * (size_t)p.itemBytes;
        barExpect(slotFull + s, (uint32_t)p.itemBytes);
        tmaBulk1D(su(sSlot + s * L::SLOT_B), src, (uint32_t)p.itemBytes, slotFull + s);
      }
    }
    __syncwarp();
    return;
  }

  regsInc<112>();
  const int cw = wg, wiw = warp & 3, g = lane >> 2, tig = lane & 3;
  const bool elect = (wiw == 0) && (lane == 0);
  uint8_t* myOstg = sOstg + cw * L::O_STG_WG;
  const uint32_t myOstgU = su(myOstg);
  const int qTile0 = 2 * cw, qTile1 = 2 * cw + 1;
  const bool hasQ0 = (qTile0 < p.KT), hasQ1 = (qTile1 < p.KT);
  const int r0_0 = qTile0 * 64 + wiw * 16 + g, r0_1 = qTile1 * 64 + wiw * 16 + g;
  const bool v0_0 = (r0_0 < p.N), v1_0 = (r0_0 + 8 < p.N);
  const bool v0_1 = hasQ1 && (r0_1 < p.N), v1_1 = hasQ1 && (r0_1 + 8 < p.N);
  uint32_t ovfH = 0u, ovfBad = 0u;
  int oPending = 0;

  auto doSoftmaxE8 = [&](uint32_t (&S)[16], uint32_t (&w)[8], int kt, bool isLast, bool isFirst,
                         bool v0, bool v1,
                         __half2& peaks, __half2& thresh, uint32_t& bFold,
                         uint32_t (&o)[8], uint32_t (&l)[2], uint64_t vd0) __attribute__((always_inline)) {
    if (isLast) {
      const int baseJ = kt * 64 + 2 * tig;
#pragma unroll
      for (int nb = 0; nb < 8; ++nb) {
        const int j = baseJ + nb * 8;
        if (j + 1 >= p.N) {
          if (j >= p.N) { S[2 * nb] = 0xfc00fc00u; S[2 * nb + 1] = 0xfc00fc00u; }
          else { S[2 * nb] = (S[2 * nb] & 0xffffu) | 0xfc000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
        }
      }
    }
    if constexpr (APPROX) {
      __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
      for (int nb = 1; nb < 8; ++nb) {
        x0 = __hmax2_nan(x0, asH2(S[2 * nb]));
        x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1]));
      }
      const uint32_t over = __hgtu2_mask(x0, __low2half2(thresh)) | __hgtu2_mask(x1, __high2half2(thresh));
      if (isFirst || __any_sync(~0u, over)) {
        __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
        both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
        both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
        const __half2 cOld = peaks;
        both = __hmax2_nan(both, cOld);
        const float2 nf = __half22float2(both);
        if (v0 && (nf.x != -INFINITY) && !(nf.x >= -1024.f && nf.x <= 2038.f)) ovfBad = 1u;
        if (v1 && (nf.y != -INFINITY) && !(nf.y >= -1024.f && nf.y <= 2038.f)) ovfBad = 1u;
        const __half2 cNew = __floats2half2_rn(
            (nf.x <= 1024.f) ? ceilf(nf.x) : (2.f * ceilf(0.5f * nf.x)),
            (nf.y <= 1024.f) ? ceilf(nf.y) : (2.f * ceilf(0.5f * nf.y)));
        const __half2 kLow = __float2half2_rn(-8192.f);
        if (!isFirst) {
          uint32_t sc;
          asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc)
              : "r"(asU32(__hsub2(__hmax2(cOld, kLow), __hmax2(cNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
          asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
          const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
          const uint32_t c0h = asU32(__low2half2(sch)), c1h = asU32(__high2half2(sch));
#pragma unroll
          for (int et = 0; et < 4; ++et) {
            o[2 * et]     = hmul2(o[2 * et],     c0h);
            o[2 * et + 1] = hmul2(o[2 * et + 1], c1h);
          }
          l[0] = hmul2(l[0], c0h);
          l[1] = hmul2(l[1], c1h);
        }
        peaks = cNew;
        const __half2 th5 = __hadd2(cNew, __float2half2_rn(5.f));
        thresh = __hfma2(__hlt2(th5, __float2half2_rn(1024.f)), __float2half2_rn(0.5f), th5);
        bFold = foldBpv8(asU32(__hmax2(cNew, kLow)));
      }
      const uint32_t b0 = asU32(__low2half2(asH2(bFold)));
      const uint32_t b1 = asU32(__high2half2(asH2(bFold)));
#pragma unroll
      for (int i = 0; i < 16; ++i) S[i] = pv8Code(S[i], (i & 1) ? b1 : b0);
      w[0] = prmt6420(S[0], S[2]);   w[1] = prmt6420(S[1], S[3]);
      w[2] = prmt6420(S[4], S[6]);   w[3] = prmt6420(S[5], S[7]);
      w[4] = prmt6420(S[8], S[10]);  w[5] = prmt6420(S[9], S[11]);
      w[6] = prmt6420(S[12], S[14]); w[7] = prmt6420(S[13], S[15]);
      fenceR(w); fenceR(o); fenceR(l);
      wgFence();
      mmaOL_H8(l, o, w,     vd0);
      mmaOL_H8(l, o, w + 4, vd0 + 2ull);
      wgCommit();
    } else {
      // Exact ex2f fallback (when !approxExpAllowed)
      __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
      for (int nb = 1; nb < 8; ++nb) {
        x0 = __hmax2_nan(x0, asH2(S[2 * nb]));
        x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1]));
      }
      __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
      both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
      both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
      const __half2 cOld = peaks;
      both = __hmax2_nan(both, cOld);
      const float2 nf = __half22float2(both);
      if ((v0 && !isfinite(nf.x)) || (v1 && !isfinite(nf.y))) ovfBad = 1u;
      if (!isFirst) {
        const float2 of = __half22float2(cOld);
        const uint32_t c0h = packH(ex2f(of.x - nf.x), ex2f(of.x - nf.x));
        const uint32_t c1h = packH(ex2f(of.y - nf.y), ex2f(of.y - nf.y));
#pragma unroll
        for (int et = 0; et < 4; ++et) {
          o[2 * et]     = hmul2(o[2 * et],     c0h);
          o[2 * et + 1] = hmul2(o[2 * et + 1], c1h);
        }
        l[0] = hmul2(l[0], c0h);
        l[1] = hmul2(l[1], c1h);
      }
      peaks = both;
#pragma unroll
      for (int sl = 0; sl < 2; ++sl) {
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int nb = 4 * sl + 2 * hh;
          const float2 f00 = __half22float2(asH2(S[2 * nb]));
          const float2 f01 = __half22float2(asH2(S[2 * nb + 2]));
          const float2 f10 = __half22float2(asH2(S[2 * nb + 1]));
          const float2 f11 = __half22float2(asH2(S[2 * nb + 3]));
          w[4 * sl + 2 * hh]     = e8x2(ex2f(f00.x - nf.x) * 2.f, ex2f(f00.y - nf.x) * 2.f) |
                                   (e8x2(ex2f(f01.x - nf.x) * 2.f, ex2f(f01.y - nf.x) * 2.f) << 16);
          w[4 * sl + 2 * hh + 1] = e8x2(ex2f(f10.x - nf.y) * 2.f, ex2f(f10.y - nf.y) * 2.f) |
                                   (e8x2(ex2f(f11.x - nf.y) * 2.f, ex2f(f11.y - nf.y) * 2.f) << 16);
        }
      }
      fenceR(w); fenceR(o); fenceR(l);
      wgFence();
      mmaOL_H8(l, o, w,     vd0);
      mmaOL_H8(l, o, w + 4, vd0 + 2ull);
      wgCommit();
    }
  };

  for (int it = 0; it < nItems; ++it) {
    const int s = it % L::NST;
    const int item = first + it * stride;
    const int col = item >> 3, h = item & 7;
    if (!hasQ0) {      // (idle for the block's whole life: one thread keeps the slots moving, the others never wait - a warp two laps late would hang, CODEX)
      if (elect) { barWait(slotFull + s, (it / L::NST) & 1); barArrive(slotEmpty + s); }
      continue;
    }
    barWait(slotFull + s, (it / L::NST) & 1);

    const uint32_t slotA = su(sSlot + s * L::SLOT_B);
    const uint32_t kBaseA  = slotA + (uint32_t)p.secBytes;
    const uint32_t vtBaseA = slotA + 2u * (uint32_t)p.secBytes;
    const uint8_t* gBase   = sSlot + s * L::SLOT_B + 2 * p.secBytes + p.vtSecBytes;

    const uint64_t dq0 = desc32(slotA + (uint32_t)qTile0 * 2048u);
    const uint64_t dq1 = hasQ1 ? desc32(slotA + (uint32_t)qTile1 * 2048u) : dq0;

    __half2 peaks0 = __float2half2_rn(-65504.f), thresh0 = __float2half2_rn(-65504.f);
    __half2 peaks1 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
    uint32_t bFold0 = 0u, bFold1 = 0u;
    uint32_t o0[8] = {}, l0[2] = {}, o1[8] = {}, l1[2] = {};
    fenceR(o0); fenceR(l0); fenceR(o1); fenceR(l1);

    if constexpr (AHEAD) {
      // Eight key tiles, unrolled: the next product of scores runs while this one's softmax does, up to four groups in flight. (Across a
      // loop's back edge the compiler would put every product one after the other.)
      uint32_t sc0[16], sc1[16], w0[8], w1[8];
      wgFence(); mmaS_E8_SS_h(sc0, dq0, desc32(kBaseA)); wgCommit();
#pragma unroll
      for (int kt = 0; kt < 8; ++kt) {
        const bool isLast = (kt == 7);
        const uint64_t vd0 = desc64(vtBaseA + (uint32_t)kt * 2560u);
        wgFence(); mmaS_E8_SS_h(sc1, dq1, desc32(kBaseA + (uint32_t)kt * 2048u)); wgCommit();
        if (kt == 0) wgWait1(); else wgWait2();                      // (Q0*K(kt), and P0*V(kt-1) before it)
        fenceR(sc0); if (kt) { fenceR(w0); fenceR(o0); fenceR(l0); }
        doSoftmaxE8(sc0, w0, kt, isLast, kt == 0, v0_0, v1_0, peaks0, thresh0, bFold0, o0, l0, vd0);
        if (!isLast) {
          wgFence(); mmaS_E8_SS_h(sc0, dq0, desc32(kBaseA + (uint32_t)(kt + 1) * 2048u)); wgCommit();
          wgWait2();                                                 // (Q1*K(kt), and P1*V(kt-1) before it)
        } else {
          wgWait1();
        }
        fenceR(sc1); if (kt) { fenceR(w1); fenceR(o1); fenceR(l1); }
        doSoftmaxE8(sc1, w1, kt, isLast, kt == 0, v0_1, v1_1, peaks1, thresh1, bFold1, o1, l1, vd0);
      }
      wgWait0();
      fenceR(w0); fenceR(o0); fenceR(l0); fenceR(w1); fenceR(o1); fenceR(l1);
    } else {
    uint32_t sc0[16], sc1[16], w0[8];
    // Prologue: launch Q0*K(0)
    {
      const uint64_t dk0 = desc32(kBaseA);
      wgFence(); mmaS_E8_SS_h(sc0, dq0, dk0); wgCommit();
      wgWait0();
      fenceR(sc0);
    }

#pragma unroll 1
    for (int kt = 0; kt < p.KT; ++kt) {
      const bool isLast = (kt == p.KT - 1);
      const uint64_t vd0 = desc64(vtBaseA + (uint32_t)kt * 2560u);

      // Softmax(Q0) + launch P0*V(kt) overlapped with Q1*K(kt)
      doSoftmaxE8(sc0, w0, kt, isLast, kt == 0, v0_0, v1_0, peaks0, thresh0, bFold0, o0, l0, vd0);

      if (hasQ1) {
        const uint64_t dkCur = desc32(kBaseA + (uint32_t)kt * 2048u);
        wgFence(); mmaS_E8_SS_h(sc1, dq1, dkCur); wgCommit();
        wgWait0();
        fenceR(w0); fenceR(o0); fenceR(l0); fenceR(sc1);

        // Softmax(Q1) + launch P1*V(kt) overlapped with Q0*K(kt+1)
        doSoftmaxE8(sc1, w0, kt, isLast, kt == 0, v0_1, v1_1, peaks1, thresh1, bFold1, o1, l1, vd0);
        if (!isLast) {
          const uint64_t dkN = desc32(kBaseA + (uint32_t)(kt + 1) * 2048u);
          wgFence(); mmaS_E8_SS_h(sc0, dq0, dkN); wgCommit();
          wgWait0();
          fenceR(w0); fenceR(o1); fenceR(l1); fenceR(sc0);
        } else {
          wgWait0();
          fenceR(w0); fenceR(o1); fenceR(l1);
        }
      } else {
        if (!isLast) {
          const uint64_t dkN = desc32(kBaseA + (uint32_t)(kt + 1) * 2048u);
          wgFence(); mmaS_E8_SS_h(sc1, dq0, dkN); wgCommit();
          wgWait0();
          fenceR(w0); fenceR(o0); fenceR(l0); fenceR(sc1);
#pragma unroll
          for (int i = 0; i < 16; ++i) sc0[i] = sc1[i];
        } else {
          wgWait0();
          fenceR(w0); fenceR(o0); fenceR(l0);
        }
      }
    }
    }

    // Epilogue: check overflow on live rows only, apply SMEM gate G, write to myOstg -> 3D TMA store into out8[N, L, 256]!
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if (v0_0) ovfH = habsMax2(ovfH, o0[2 * i]);
      if (v1_0) ovfH = habsMax2(ovfH, o0[2 * i + 1]);
      if (v0_1) ovfH = habsMax2(ovfH, o1[2 * i]);
      if (v1_1) ovfH = habsMax2(ovfH, o1[2 * i + 1]);
    }
    if (v0_0) ovfH = habsMax2(ovfH, l0[0]);
    if (v1_0) ovfH = habsMax2(ovfH, l0[1]);
    if (v0_1) ovfH = habsMax2(ovfH, l1[0]);
    if (v1_1) ovfH = habsMax2(ovfH, l1[1]);

    if (oPending > 0) {
      if (elect) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
    }

    auto stageOutE8 = [&](int qt, bool v0, bool v1, uint8_t* dstTile, const uint32_t (&o)[8], const uint32_t (&l)[2]) __attribute__((always_inline)) {
      const uint8_t* gTile = gBase + (size_t)qt * 2048u;
#if LF_AF2_COLPACK_G8
      const float sc0 = (p.outScale * (1.f / 255.f)) / __low2float(asH2(l[0]));
      const float sc1 = (p.outScale * (1.f / 255.f)) / __low2float(asH2(l[1]));
#else
      const float sc0 = p.outScale / __low2float(asH2(l[0]));
      const float sc1 = p.outScale / __low2float(asH2(l[1]));
#endif
      if ((v0 && !isfinite(sc0)) || (v1 && !isfinite(sc1))) ovfBad = 1u;
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const int lr = wiw * 16 + side * 8 + g;
        const uint2 gw = *reinterpret_cast<const uint2*>(gTile + lr * 32 + tig * 8);
        uint32_t g4[4] = { gw.x & 0xffffu, gw.x >> 16, gw.y & 0xffffu, gw.y >> 16 };
        lanes4x4w(tig, g4);
        const float sc = side ? sc1 : sc0;
        uint32_t e[4];
#pragma unroll
        for (int et = 0; et < 4; ++et) {
          const float2 o2 = __half22float2(asH2(o[2 * et + side]));
#if LF_AF2_COLPACK_G8
          const float g0 = (float)(g4[et] & 0xffu), g1 = (float)((g4[et] >> 8) & 0xffu);
          e[et] = e8x2(o2.x * sc * g0, o2.y * sc * g1);
#else
          const float2 gf = e4x2f(g4[et]);
          e[et] = e8x2(o2.x * sc * sigf(gf.x * p.invSG), o2.y * sc * sigf(gf.y * p.invSG));
#endif
        }
        lanes4x4w(tig, e);
        *reinterpret_cast<uint2*>(dstTile + lr * 32 + tig * 8) = make_uint2(e[0] | (e[1] << 16), e[2] | (e[3] << 16));
      }
    };

    stageOutE8(qTile0, v0_0, v1_0, myOstg, o0, l0);
    if (hasQ1) stageOutE8(qTile1, v0_1, v1_1, myOstg + 2048, o1, l1);

    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
    if (elect) {
      barArrive(slotEmpty + s);
      asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                   :: "l"(&p.mo), "r"(myOstgU), "r"(h * 32), "r"(col), "r"(qTile0 * 64) : "memory");
      if (hasQ1)
        asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                     :: "l"(&p.mo), "r"(myOstgU + 2048u), "r"(h * 32), "r"(col), "r"(qTile1 * 64) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
    ++oPending;      // (the next item waits for this store before it fills the staging buffer again)
  }
  if (elect) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
  if ((hOvfBad(ovfH) || ovfBad) && p.pvOvf) atomicExch(p.pvOvf, 1u);
#else
  if (threadIdx.x == 0) __trap();
#endif
}

// =================================================================================================
// Kernel 3: msaColQkvgF16PackK
//   4-WG BM=256 (1 col x 4 kt tiles), F16 QKVG with double-buffered 4 KB ping-pong bulk TMA stores
//   -> contiguous [col, h] 96 KB [Q16_sw64 | K16_sw64 | V16_sw64] + 16 KB [G8_lin] (or 32 KB G16).
// =================================================================================================
struct LayColQkvgF16Pack {
  static constexpr int NCWG = 4, NTHR = (NCWG + 1) * 128, NSLOT = 2;
  static constexpr int X_O    = 0;                      // 131,072 B: 4 K-slabs x 4 WGs x 8192 B ([64][64] half SW128B)
  static constexpr int W_O    = 131072;                 //  65,536 B: 2 slots x 32,768 B ([128 n][128 k] half)
  static constexpr int YS_O   = W_O + NSLOT * 32768;    //  32,768 B: 4 WGs x 2 ping-pong x 4,096 B (1 head at a time!)
  static constexpr int GB_O   = YS_O + NCWG * 8192;     //   1,024 B
  static constexpr int BAR_O  = GB_O + 1024;            //     128 B
  static constexpr int SMEM   = BAR_O + 128;            // 230,528 <= 232,448
};
static_assert(LayColQkvgF16Pack::SMEM <= 232448, "msaColQkvgF16PackK shared memory");

__global__ void __launch_bounds__(LayColQkvgF16Pack::NTHR, 1)
msaColQkvgF16PackK(const __grid_constant__ ColQkvgF16PackParams p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using L = LayColQkvgF16Pack;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX  = smem + L::X_O;
  uint8_t* sW  = smem + L::W_O;
  uint8_t* sYs = smem + L::YS_O;
  float*   sGb = reinterpret_cast<float*>(smem + L::GB_O);
  uint64_t* bars   = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t* wFull  = bars;
  uint64_t* wEmpty = wFull + L::NSLOT;
  uint64_t* xFull  = wEmpty + L::NSLOT;
  uint64_t* xEmpty = xFull + 1;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int stride = (int)gridDim.x, first = (int)blockIdx.x;
  // Whole rounds of tiles; the tiles of the last round are split over `parts` blocks each by pairs of weight slabs.
  const int nFull = first < p.full ? (p.full - first + stride - 1) / stride : 0;
  const int nIter = nFull + (first < (p.totalTiles - p.full) * p.parts ? 1 : 0);
  const int tailTile = p.full + first / p.parts, tailN = 4 / p.parts, tailJp = (first % p.parts) * tailN;

  if (tid < 256) sGb[tid] = p.gb ? p.gb[tid] : 0.f;
  if (tid == 0) {
    for (int s = 0; s < L::NSLOT; ++s) { barInit(wFull + s, 1); barInit(wEmpty + s, 4 * L::NCWG); }
    barInit(xFull, 1); barInit(xEmpty, 4 * L::NCWG);
    barInitFence();
    prefetchMap(&p.tm_x);
    prefetchMap(&p.tm_w);
  }
  __syncthreads();

  if (wg == 0) {
    regsDec<24>();
    if (warp == 0 && lane == 0) {
      uint32_t uW = 0;
      for (int it = 0; it < nIter; ++it) {
        const bool isTail = it >= nFull;
        const int tile = isTail ? tailTile : first + it * stride;
        const int jLo = isTail ? 2 * tailJp : 0, jHi = isTail ? 2 * (tailJp + tailN) : 8;
        const int col = tile / p.kGroups;
        const int kg  = tile - col * p.kGroups;
        if (it > 0) barWait(xEmpty, (it - 1) & 1);
        barExpect(xFull, 131072);
#pragma unroll
        for (int kc = 0; kc < 4; ++kc) {
#pragma unroll
          for (int cw = 0; cw < 4; ++cw) {
            const int k0 = (kg * 4 + cw) * 64;
            tma3(su(sX) + (uint32_t)kc * 32768u + (uint32_t)cw * 8192u, &p.tm_x, xFull, kc * 64, k0, col);
          }
        }
#pragma unroll 1
        for (int j = jLo; j < jHi; ++j) {
#pragma unroll
          for (int kh = 0; kh < 2; ++kh, ++uW) {
            const int s = (int)(uW & 1u);
            const uint32_t ph = uW >> 1;
            if (ph > 0) barWait(wEmpty + s, (ph - 1) & 1);
            const uint32_t dst = su(sW) + (uint32_t)s * 32768u;
            barExpect(wFull + s, 32768);
            tma3(dst,         &p.tm_w, wFull + s, kh * 128,      j * 128);
            tma3(dst + 16384, &p.tm_w, wFull + s, kh * 128 + 64, j * 128);
          }
        }
      }
    }
    __syncwarp();
    return;
  }

  regsInc<112>();
  const int cw = wg - 1, wiw = warp & 3, g = lane >> 2, tig = lane & 3;
  const int rl = wiw * 16 + g;
  const bool elect = (wiw == 0) && (lane == 0);
  uint8_t* myYs = sYs + cw * 8192;
  const uint64_t dx0 = desc128(su(sX) + (uint32_t)(cw * 8192));
  const uint32_t xlo = (uint32_t)dx0, xhi = (uint32_t)(dx0 >> 32);
  const uint32_t uW0 = su(sW);
  const uint32_t qScH = packH(p.sQ, p.sQ);
  const uint32_t vScH = packH(p.sV, p.sV);
  const uint32_t sw64 = ((uint32_t)rl >> 1) & 3u;
  uint32_t uW = 0, ovfH = 0u;
  int pending = 0;

  for (int it = 0; it < nIter; ++it) {
    const bool isTail = it >= nFull;
    const int tile = isTail ? tailTile : first + it * stride;
    const int jpLo = isTail ? tailJp : 0, jpHi = isTail ? tailJp + tailN : 4;
    const int col = tile / p.kGroups;
    const int kg  = tile - col * p.kGroups;
    const int kt  = kg * 4 + cw;
    const bool ktValid = (kt < p.KT);
    barWait(xFull, it & 1);

    const uint64_t qkvBase = (uint64_t)(p.qkvPack + (size_t)col * 8u * (size_t)p.itemBytes);
    const uint64_t gBase   = (uint64_t)(p.gPack   + (size_t)col * 8u * (size_t)p.gSecBytes);

    auto issueKHF16 = [&](uint32_t (&a)[32], uint32_t uIdx, auto khTag) __attribute__((always_inline)) {
      constexpr int KH = decltype(khTag)::value;
      const int s = (int)(uIdx & 1u);
      barWait(wFull + s, (uIdx >> 1) & 1u);
      const uint64_t dw = desc128(uW0 + (uint32_t)s * 32768u);
      const uint32_t wlo = (uint32_t)dw, whi = (uint32_t)(dw >> 32);
      constexpr int XA0 = KH * 65536;
      wgFence();
      mmaF16_128SS_h<XA0 + 0,          0,          KH == 0 ? 0 : 1>(a, xlo, xhi, wlo, whi);
      mmaF16_128SS_h<XA0 + 32,         32,         1>(a, xlo, xhi, wlo, whi);
      mmaF16_128SS_h<XA0 + 64,         64,         1>(a, xlo, xhi, wlo, whi);
      mmaF16_128SS_h<XA0 + 96,         96,         1>(a, xlo, xhi, wlo, whi);
      mmaF16_128SS_h<XA0 + 32768 + 0,  16384 + 0,  1>(a, xlo, xhi, wlo, whi);
      mmaF16_128SS_h<XA0 + 32768 + 32, 16384 + 32, 1>(a, xlo, xhi, wlo, whi);
      mmaF16_128SS_h<XA0 + 32768 + 64, 16384 + 64, 1>(a, xlo, xhi, wlo, whi);
      mmaF16_128SS_h<XA0 + 32768 + 96, 16384 + 96, 1>(a, xlo, xhi, wlo, whi);
      wgCommit();
    };
    auto epilogueJF16 = [&](const uint32_t (&a)[32], int j) __attribute__((always_inline)) {
      if (!ktValid) return;
      uint32_t peak0 = 0u, peak1 = 0u;

      const int kind = j >> 1, halfJ = j & 1, h0 = halfJ * 4;
#if LF_AF2_COLPACK_G8
      if (kind == 3) {
        // Compact uint8_t G8: 2 heads (2 x 2048 B = 4096 B) per ping-pong buffer -> 2x fewer barriers & -50% HBM writes!
        const uint32_t hHalf = 0x38003800u;
#pragma unroll
        for (int hg = 0; hg < 2; ++hg) {
          if (pending >= 2) {
            if (elect) asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
            asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
          }
          uint8_t* dst = myYs + (pending & 1) * 4096;
#pragma unroll
          for (int sub = 0; sub < 2; ++sub) {
            const int hh = 2 * hg + sub;
#pragma unroll
            for (int nh = 0; nh < 4; ++nh) {
              const int nb = hh * 4 + nh;
              const int colC = 8 * nb + 2 * tig, lc = colC & 31;
              const float2 bv = *reinterpret_cast<const float2*>(sGb + halfJ * 128 + colC);
              const uint32_t bh = packH(bv.x, bv.y);
              const uint32_t v0 = hmul2(asU32(__hadd2(asH2(a[2 * nb]),     asH2(bh))), hHalf);
              const uint32_t v1 = hmul2(asU32(__hadd2(asH2(a[2 * nb + 1]), asH2(bh))), hHalf);
              peak0 = habsMax2(peak0, v0);
              peak1 = habsMax2(peak1, v1);
              *reinterpret_cast<uint16_t*>(dst + sub * 2048u + rl * 32u + lc)       = sigG8x2(v0);
              *reinterpret_cast<uint16_t*>(dst + sub * 2048u + (rl + 8) * 32u + lc) = sigG8x2(v1);
            }
          }
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
          if (elect) {
            const uint32_t dU = su(dst);
            const uint64_t g0 = gBase + (uint64_t)(h0 + 2 * hg)     * (uint64_t)p.gSecBytes + (uint64_t)kt * 2048ull;
            const uint64_t g1 = gBase + (uint64_t)(h0 + 2 * hg + 1) * (uint64_t)p.gSecBytes + (uint64_t)kt * 2048ull;
            asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], 2048;\n" :: "l"(g0), "r"(dU) : "memory");
            asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], 2048;\n" :: "l"(g1), "r"(dU + 2048u) : "memory");
            asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
          }
          ++pending;
        }
        if (64 * kt + rl < p.N) ovfH = habsMax2(ovfH, peak0);
        if (64 * kt + rl + 8 < p.N) ovfH = habsMax2(ovfH, peak1);
        return;
      }
#endif
      // 4 heads, ping-ponging 2 x 4 KB buffers with wait_group.read 1!
#pragma unroll
      for (int hh = 0; hh < 4; ++hh) {
        if (pending >= 2) {
          if (elect) asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
          asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
        }
        uint8_t* dst = myYs + (pending & 1) * 4096;
        if (kind < 3) {
#pragma unroll
          for (int nh = 0; nh < 4; ++nh) {
            const int nb = hh * 4 + nh;
            uint32_t v0 = a[2 * nb], v1 = a[2 * nb + 1];
            if (kind == 0) { v0 = hmul2(v0, qScH); v1 = hmul2(v1, qScH); }
            else if (kind == 2) { v0 = hmul2(v0, vScH); v1 = hmul2(v1, vScH); }
            peak0 = habsMax2(peak0, v0);
            peak1 = habsMax2(peak1, v1);
            const uint32_t off = (((uint32_t)nh ^ sw64) << 4) + (uint32_t)tig * 4u;
            *reinterpret_cast<uint32_t*>(dst + rl * 64u + off)       = v0;
            *reinterpret_cast<uint32_t*>(dst + (rl + 8) * 64u + off) = v1;
          }
        } else {
#pragma unroll
          for (int nh = 0; nh < 4; ++nh) {
            const int nb = hh * 4 + nh;
            const int colC = 8 * nb + 2 * tig, lc = colC & 31;
            const float2 bv = *reinterpret_cast<const float2*>(sGb + halfJ * 128 + colC);
            const uint32_t bh = packH(bv.x, bv.y);
            const uint32_t v0 = asU32(__hadd2(asH2(a[2 * nb]),     asH2(bh)));
            const uint32_t v1 = asU32(__hadd2(asH2(a[2 * nb + 1]), asH2(bh)));
            peak0 = habsMax2(peak0, v0);
            peak1 = habsMax2(peak1, v1);
            *reinterpret_cast<uint32_t*>(dst + rl * 64u + lc * 2u)       = v0;
            *reinterpret_cast<uint32_t*>(dst + (rl + 8) * 64u + lc * 2u) = v1;
          }
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
        if (elect) {
          const uint64_t gDst = (kind < 3)
              ? (qkvBase + (uint64_t)(h0 + hh) * (uint64_t)p.itemBytes + (uint64_t)kind * (uint64_t)p.secBytes + (uint64_t)kt * 4096ull)
              : (gBase   + (uint64_t)(h0 + hh) * (uint64_t)p.gSecBytes + (uint64_t)kt * 4096ull);
          asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], 4096;\n"
                       :: "l"(gDst), "r"(su(dst)) : "memory");
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        }
        ++pending;
      }
      if (64 * kt + rl < p.N) ovfH = habsMax2(ovfH, peak0);
      if (64 * kt + rl + 8 < p.N) ovfH = habsMax2(ovfH, peak1);
    };

    // Double-buffered acc0/acc1 overlap per pair jp=0..3 + early xEmpty release before epilogueJF16(7)!
    uint32_t acc0[32], acc1[32];
#pragma unroll 1
    for (int jp = jpLo; jp < jpHi; ++jp) {
      const int j0 = 2 * jp, j1 = 2 * jp + 1;
      const uint32_t u0 = uW + (uint32_t)(4 * (jp - jpLo));
      const uint32_t u1 = u0 + 2u;
      issueKHF16(acc0, u0 + 0u, std::integral_constant<int, 0>{});
      issueKHF16(acc0, u0 + 1u, std::integral_constant<int, 1>{});
      wgWait1();
      __syncwarp();
      if (lane == 0) barArrive(wEmpty + (u0 & 1u));
      issueKHF16(acc1, u1 + 0u, std::integral_constant<int, 0>{});
      wgWait1();
      fenceR(acc0);
      __syncwarp();
      if (lane == 0) barArrive(wEmpty + ((u0 + 1u) & 1u));
      issueKHF16(acc1, u1 + 1u, std::integral_constant<int, 1>{});
      epilogueJF16(acc0, j0);

      wgWait1();
      __syncwarp();
      if (lane == 0) barArrive(wEmpty + (u1 & 1u));
      wgWait0();
      fenceR(acc1);
      __syncwarp();
      if (lane == 0) {
        barArrive(wEmpty + ((u1 + 1u) & 1u));
        if (jp == jpHi - 1) barArrive(xEmpty);
      }
      epilogueJF16(acc1, j1);
    }
    uW += 16u;
  }
  if (elect) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
  if (hOvfBad(ovfH) && p.pvOvf) atomicExch(p.pvOvf, 1u);
#else
  if (threadIdx.x == 0) __trap();
#endif
}

// =================================================================================================
// Kernel 4: msaColFlash90F16PackK<APPROX, AHEAD> (Track A11-4)
//   2-slot single-TMA 96 KB bulk load of entire (col, h) [Q16_sw64 | K16_sw64 | V16_sw64].
//   ZERO barWait in kt loop, ex2h2Fold192s + mmaOL_H16 (989 TFLOP/s), Q0*K(kt+1)/P1*V(kt) overlap,
//   overlapped cp.async G prefetch + G8 gate (or tanh.approx.f16x2 if !G8) + 3D TMA bulk store O!
// =================================================================================================
struct LayColFlashF16Pack {
  static constexpr int NCWG = 4, NTHR = (NCWG + 1) * 128, NST = 2;
  static constexpr int SLOT_B   = 98304;                // 96 KB = 3 x 32 KB (supports N <= 512)
  static constexpr int O_STG_WG = 8192;                 // 2 Q-tiles x 4096 B per WG (aliases G prefetch -> O TMA store!)
  static constexpr int SLOT_O   = 0;                    // 196,608 B (2 x 96 KB)
  static constexpr int OSTG_O   = NST * SLOT_B;         //  32,768 B (4 WGs x 8192 B)
  static constexpr int ONES_O   = OSTG_O + NCWG * O_STG_WG; // 2,048 B (0x3c00/outSc -> 1/32)
  static constexpr int BAR_O    = ONES_O + 2048;        //     128 B
  static constexpr int SMEM     = BAR_O + 128;          // 231,552 <= 232,448
};
static_assert(LayColFlashF16Pack::SMEM <= 232448, "msaColFlash90F16PackK shared memory");

template <bool APPROX, bool AHEAD>
__global__ void __launch_bounds__(LayColFlashF16Pack::NTHR, 1)
msaColFlash90F16PackK(const __grid_constant__ ColFlashF16PackParams p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using L = LayColFlashF16Pack;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sSlot = smem + L::SLOT_O;
  uint64_t* bars      = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t* slotFull  = bars;
  uint64_t* slotEmpty = slotFull + L::NST;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
#if LF_AF2_COLPACK90_NOSPILL
  const int stride = AHEAD ? 0 : (int)gridDim.x, first = AHEAD ? 0 : (int)blockIdx.x;
  const int nItems = AHEAD ? 0 : (first < p.items ? (p.items - first + stride - 1) / stride : 0);
#else
  const int stride = (int)gridDim.x, first = (int)blockIdx.x;
  const int nItems = first < p.items ? (p.items - first + stride - 1) / stride : 0;
#endif

  const uint32_t onesH2 = asU32(__float2half2_rn(1.f / p.outScale));
  if (tid < 512) reinterpret_cast<uint32_t*>(smem + L::ONES_O)[tid] = onesH2;
  if (tid == 0) {
    for (int s = 0; s < L::NST; ++s) { barInit(slotFull + s, 1); barInit(slotEmpty + s, L::NCWG); }
    barInitFence();
    prefetchMap(&p.mo);
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();

  if (wg == L::NCWG) {
    regsDec<24>();
    if ((warp & 3) == 0 && lane == 0) {
#if LF_AF2_COLPACK90_NOSPILL
      if constexpr (AHEAD) {
        const int st = (int)gridDim.x;
        for (int it = 0, item = (int)blockIdx.x; item < p.items; ++it, item += st) {
          const int s = it & 1;
          if (it >= L::NST) barWait(slotEmpty + s, ((it >> 1) - 1) & 1);
          const uint8_t* src = p.qkvPack + (size_t)item * (size_t)p.itemBytes;
          barExpect(slotFull + s, (uint32_t)p.itemBytes);
          tmaBulk1D(su(sSlot + s * L::SLOT_B), src, (uint32_t)p.itemBytes, slotFull + s);
        }
      } else
#endif
      {
        for (int it = 0; it < nItems; ++it) {
          const int s = it & 1;
          if (it >= L::NST) barWait(slotEmpty + s, ((it >> 1) - 1) & 1);
          const int item = first + it * stride;
          const uint8_t* src = p.qkvPack + (size_t)item * (size_t)p.itemBytes;
          barExpect(slotFull + s, (uint32_t)p.itemBytes);
          tmaBulk1D(su(sSlot + s * L::SLOT_B), src, (uint32_t)p.itemBytes, slotFull + s);
        }
      }
    }
    __syncwarp();
    return;
  }

  regsInc<112>();
  const int cw = wg, wiw = warp & 3, g = lane >> 2, tig = lane & 3;
  const bool elect = (wiw == 0) && (lane == 0);
  const int qTile0 = 2 * cw, qTile1 = 2 * cw + 1;
  const bool hasQ0 = (qTile0 < p.KT), hasQ1 = (qTile1 < p.KT);
  const int r0_0 = qTile0 * 64 + wiw * 16 + g, r0_1 = qTile1 * 64 + wiw * 16 + g;
#if LF_AF2_COLPACK90_NOSPILL
  uint32_t vMask = (uint32_t)(r0_0 < p.N)
                 | ((uint32_t)(r0_0 + 8 < p.N) << 1)
                 | ((uint32_t)(hasQ1 && (r0_1 < p.N)) << 2)
                 | ((uint32_t)(hasQ1 && (r0_1 + 8 < p.N)) << 3);
  if constexpr (AHEAD) { asm("" : "+r"(vMask)); }
  const bool v0_0 = AHEAD ? ((vMask & 1u) != 0u) : (r0_0 < p.N);
  const bool v1_0 = AHEAD ? ((vMask & 2u) != 0u) : (r0_0 + 8 < p.N);
  const bool v0_1 = AHEAD ? ((vMask & 4u) != 0u) : (hasQ1 && (r0_1 < p.N));
  const bool v1_1 = AHEAD ? ((vMask & 8u) != 0u) : (hasQ1 && (r0_1 + 8 < p.N));
#else
  const bool v0_0 = (r0_0 < p.N), v1_0 = (r0_0 + 8 < p.N);
  const bool v0_1 = hasQ1 && (r0_1 < p.N), v1_1 = hasQ1 && (r0_1 + 8 < p.N);
#endif
  const uint32_t onesU = su(smem + L::ONES_O);
  uint32_t ovfH = 0u, ovfBad = 0u;

  auto doSoftmaxF16 = [&](uint32_t (&S)[16], int kt, bool isLast, bool isFirst,
                          bool v0, bool v1,
                          __half2& peaks, __half2& thresh, uint32_t& bFold,
                          uint32_t (&o)[8], uint32_t (&l)[2], uint32_t vAddr) __attribute__((always_inline)) {
    if (isLast) {
      const int baseJ = kt * 64 + 2 * tig;
#pragma unroll
      for (int nb = 0; nb < 8; ++nb) {
        const int j = baseJ + nb * 8;
        if (j + 1 >= p.N) {
          if (j >= p.N) { S[2 * nb] = 0xfc00fc00u; S[2 * nb + 1] = 0xfc00fc00u; }
          else { S[2 * nb] = (S[2 * nb] & 0xffffu) | 0xfc000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
        }
      }
    }
    __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
    for (int nb = 1; nb < 8; ++nb) {
      x0 = __hmax2_nan(x0, asH2(S[2 * nb]));
      x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1]));
    }
    const uint32_t over = __hgtu2_mask(x0, __low2half2(thresh)) | __hgtu2_mask(x1, __high2half2(thresh));
    if (isFirst || !APPROX || __any_sync(~0u, over)) {
      __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
      both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
      both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
      const __half2 pOld = peaks;
      both = __hmax2_nan(both, pOld);
      const float2 nf = __half22float2(both);
#if LF_AF2_COLPACK90_NOSPILL
      if ((v0 && !(nf.x <= 65472.f)) || (v1 && !(nf.y <= 65472.f))) {
        if constexpr (AHEAD) { ovfH = 0x7e007e00u; } else { ovfBad = 1u; }
      }
#else
      if ((v0 && !(nf.x <= 65472.f)) || (v1 && !(nf.y <= 65472.f))) ovfBad = 1u;
#endif
      if (!isFirst) {
        const float2 of = __half22float2(pOld);
        const uint32_t c0h = packH(ex2f(of.x - nf.x), ex2f(of.x - nf.x));
        const uint32_t c1h = packH(ex2f(of.y - nf.y), ex2f(of.y - nf.y));
#pragma unroll
        for (int et = 0; et < 4; ++et) {
          o[2 * et]     = hmul2(o[2 * et],     c0h);
          o[2 * et + 1] = hmul2(o[2 * et + 1], c1h);
        }
        l[0] = hmul2(l[0], c0h);
        l[1] = hmul2(l[1], c1h);
      }
      peaks = both;
      thresh = __halves2half2(__float2half_rd(nf.x + 7.f), __float2half_rd(nf.y + 7.f));
#if LF_AF2_COLPACK90_NOSPILL
      if constexpr (APPROX && !AHEAD) { bFold = foldB192s(asU32(peaks)); }
#else
      if constexpr (APPROX) bFold = foldB192s(asU32(peaks));
#endif
    }
#if LF_AF2_COLPACK90_NOSPILL
    const uint32_t start = AHEAD ? vAddr : ((vAddr >> 4) + ((onesU - vAddr) << 12));
    const uint32_t bfSrc = (APPROX && AHEAD) ? foldB192s(asU32(peaks)) : bFold;
    const uint32_t bf0 = APPROX ? __byte_perm(bfSrc, bfSrc, 0x1010) : 0u;
    const uint32_t bf1 = APPROX ? __byte_perm(bfSrc, bfSrc, 0x3232) : 0u;
#else
    const uint32_t start = (vAddr >> 4) + ((onesU - vAddr) << 12);
    const uint32_t bf0 = APPROX ? __byte_perm(bFold, bFold, 0x1010) : 0u;
    const uint32_t bf1 = APPROX ? __byte_perm(bFold, bFold, 0x3232) : 0u;
#endif
    const float2 pf = APPROX ? make_float2(0.f, 0.f) : __half22float2(peaks);
    fenceR(o); fenceR(l);
#if LF_HOPPER_NO_SERIAL_WAITS2
    if constexpr (!AHEAD && APPROX) {
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        S[4 * kk + 0] = ex2h2Fold192s(S[4 * kk + 0], bf0);
        S[4 * kk + 2] = ex2h2Fold192s(S[4 * kk + 2], bf0);
        S[4 * kk + 1] = ex2h2Fold192s(S[4 * kk + 1], bf1);
        S[4 * kk + 3] = ex2h2Fold192s(S[4 * kk + 3], bf1);
        asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
      }
      wgFence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint64_t vd = (2ull << 62) | (32ull << 32) | (uint64_t)(start + (uint32_t)kk * (64u - (64u << 16)));
        mmaOL_H16(l, o, S + 4 * kk, vd);
      }
    } else if constexpr (!AHEAD && !APPROX) {
#pragma unroll
      for (int g2 = 0; g2 < 2; ++g2) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int kk = g2 * 2 + j;
          const float2 a0 = __half22float2(asH2(S[4 * kk + 0])), a1 = __half22float2(asH2(S[4 * kk + 1]));
          const float2 a2 = __half22float2(asH2(S[4 * kk + 2])), a3 = __half22float2(asH2(S[4 * kk + 3]));
          S[4 * kk + 0] = packH(ex2f(a0.x - pf.x), ex2f(a0.y - pf.x));
          S[4 * kk + 1] = packH(ex2f(a1.x - pf.y), ex2f(a1.y - pf.y));
          S[4 * kk + 2] = packH(ex2f(a2.x - pf.x), ex2f(a2.y - pf.x));
          S[4 * kk + 3] = packH(ex2f(a3.x - pf.y), ex2f(a3.y - pf.y));
          asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
        }
        wgFence();
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int kk = g2 * 2 + j;
          const uint64_t vd = (2ull << 62) | (32ull << 32) | (uint64_t)(start + (uint32_t)kk * (64u - (64u << 16)));
          mmaOL_H16(l, o, S + 4 * kk, vd);
        }
      }
    } else {
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        if constexpr (APPROX) {
          S[4 * kk + 0] = ex2h2Fold192s(S[4 * kk + 0], bf0);
          S[4 * kk + 2] = ex2h2Fold192s(S[4 * kk + 2], bf0);
          S[4 * kk + 1] = ex2h2Fold192s(S[4 * kk + 1], bf1);
          S[4 * kk + 3] = ex2h2Fold192s(S[4 * kk + 3], bf1);
        } else {
          const float2 a0 = __half22float2(asH2(S[4 * kk + 0])), a1 = __half22float2(asH2(S[4 * kk + 1]));
          const float2 a2 = __half22float2(asH2(S[4 * kk + 2])), a3 = __half22float2(asH2(S[4 * kk + 3]));
          S[4 * kk + 0] = packH(ex2f(a0.x - pf.x), ex2f(a0.y - pf.x));
          S[4 * kk + 1] = packH(ex2f(a1.x - pf.y), ex2f(a1.y - pf.y));
          S[4 * kk + 2] = packH(ex2f(a2.x - pf.x), ex2f(a2.y - pf.x));
          S[4 * kk + 3] = packH(ex2f(a3.x - pf.y), ex2f(a3.y - pf.y));
        }
        asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
        wgFence();
        const uint64_t vd = (2ull << 62) | (32ull << 32) | (uint64_t)(start + (uint32_t)kk * (64u - (64u << 16)));
        mmaOL_H16(l, o, S + 4 * kk, vd);
      }
    }
#else
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      if constexpr (APPROX) {
        S[4 * kk + 0] = ex2h2Fold192s(S[4 * kk + 0], bf0);
        S[4 * kk + 2] = ex2h2Fold192s(S[4 * kk + 2], bf0);
        S[4 * kk + 1] = ex2h2Fold192s(S[4 * kk + 1], bf1);
        S[4 * kk + 3] = ex2h2Fold192s(S[4 * kk + 3], bf1);
      } else {
        const float2 a0 = __half22float2(asH2(S[4 * kk + 0])), a1 = __half22float2(asH2(S[4 * kk + 1]));
        const float2 a2 = __half22float2(asH2(S[4 * kk + 2])), a3 = __half22float2(asH2(S[4 * kk + 3]));
        S[4 * kk + 0] = packH(ex2f(a0.x - pf.x), ex2f(a0.y - pf.x));
        S[4 * kk + 1] = packH(ex2f(a1.x - pf.y), ex2f(a1.y - pf.y));
        S[4 * kk + 2] = packH(ex2f(a2.x - pf.x), ex2f(a2.y - pf.x));
        S[4 * kk + 3] = packH(ex2f(a3.x - pf.y), ex2f(a3.y - pf.y));
      }
      asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
      wgFence();
      const uint64_t vd = (2ull << 62) | (32ull << 32) | (uint64_t)(start + (uint32_t)kk * (64u - (64u << 16)));
      mmaOL_H16(l, o, S + 4 * kk, vd);
    }
#endif
    wgCommit();
  };

#if LF_AF2_COLPACK90_NOSPILL
  for (int it = 0; AHEAD ? (it * (int)gridDim.x < p.items - (int)blockIdx.x) : (it < nItems); ++it) {
    const int s = it & 1;
    const int item0 = AHEAD ? 0 : (first + it * stride);
    const int col0 = item0 >> 3, h0 = item0 & 7;
#else
  for (int it = 0; it < nItems; ++it) {
    const int s = it & 1;
    const int item = first + it * stride;
    const int col = item >> 3, h = item & 7;
#endif
    if (!hasQ0) {      // (idle for the block's whole life: one thread keeps the slots moving, the others never wait - a warp two laps late would hang, CODEX)
      if (elect) { barWait(slotFull + s, (it >> 1) & 1); barArrive(slotEmpty + s); }
      continue;
    }
    barWait(slotFull + s, (it >> 1) & 1);

    const uint32_t slotA = su(sSlot + s * L::SLOT_B);
    const uint32_t kBaseA = slotA + (uint32_t)p.secBytes;
    const uint32_t vBaseA = slotA + 2u * (uint32_t)p.secBytes;
    const uint64_t dq0 = desc64(slotA + (uint32_t)qTile0 * 4096u);
    const uint64_t dq1 = hasQ1 ? desc64(slotA + (uint32_t)qTile1 * 4096u) : dq0;

    __half2 peaks0 = __float2half2_rn(-65504.f), thresh0 = __float2half2_rn(-65504.f);
    __half2 peaks1 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
    uint32_t bFold0 = 0u, bFold1 = 0u;
    uint32_t o0[8] = {}, l0[2] = {}, o1[8] = {}, l1[2] = {};
    fenceR(o0); fenceR(l0); fenceR(o1); fenceR(l1);

    if constexpr (AHEAD) {
      // Eight key tiles, unrolled, the two query tiles in turn: step t is tile t & 1 against key tile t / 2. The next step's scores are
      // under way while this one's softmax runs. Three sets of registers go round: a step's probabilities are read by its product
      // with the values until two steps later.
      uint32_t sb[3][16];
      auto scores = [&](uint32_t (&S)[16], int t) __attribute__((always_inline)) {
        const uint64_t dq = (t & 1) ? dq1 : dq0, dk = desc64(kBaseA + (uint32_t)(t >> 1) * 4096u);
        wgFence(); mmaS_F16_SS_h<0>(S, dq, dk); mmaS_F16_SS_h<1>(S, dq + 2ull, dk + 2ull); wgCommit();
      };
      scores(sb[0], 0);
#if LF_AF2_COLPACK90_NOSPILL
      const uint32_t vStart0 = (vBaseA >> 4) + ((onesU - vBaseA) << 12);
#endif
#pragma unroll
      for (int t = 0; t < 16; ++t) {
        const int kt = t >> 1;
        if (t >= 2) {                                                // (step t - 2's product with the values: its registers and its sums)
          wgWait2(); fenceR(sb[(t + 1) % 3]);
          if (t & 1) { fenceR(o1); fenceR(l1); } else { fenceR(o0); fenceR(l0); }
        }
        if (t < 15) scores(sb[(t + 1) % 3], t + 1);
        if (t == 0 || t == 15) wgWait1(); else wgWait2();            // (step t's scores)
        fenceR(sb[t % 3]);
#if LF_AF2_COLPACK90_NOSPILL
        const uint32_t vAddr = vStart0 + (uint32_t)kt * (256u - (4096u << 12));
#else
        const uint32_t vAddr = vBaseA + (uint32_t)kt * 4096u;
#endif
        if (t & 1) doSoftmaxF16(sb[t % 3], kt, kt == 7, kt == 0, v0_1, v1_1, peaks1, thresh1, bFold1, o1, l1, vAddr);
        else       doSoftmaxF16(sb[t % 3], kt, kt == 7, kt == 0, v0_0, v1_0, peaks0, thresh0, bFold0, o0, l0, vAddr);
      }
      // Wait for previous item's 3D TMA store to finish and prefetch G tiles via cp.async while final P1*V runs!
      if (it > 0) {
        if (elect) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
      }
      const int ltid = (wiw << 5) | lane;
      const uint32_t myOstgU = su(smem + L::OSTG_O + cw * L::O_STG_WG);
#if LF_AF2_COLPACK90_NOSPILL
      const int item = (int)blockIdx.x + it * (int)gridDim.x;
#endif
      const uint8_t* gItemB = p.gPack + (size_t)item * (size_t)p.gSecBytes;
#if LF_AF2_COLPACK_G8
      const uint8_t* g0Src = gItemB + (size_t)qTile0 * 2048u + (size_t)ltid * 16u;
      const uint8_t* g1Src = gItemB + (size_t)qTile1 * 2048u + (size_t)ltid * 16u;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(myOstgU + (uint32_t)ltid * 16u),         "l"(g0Src) : "memory");
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(myOstgU + 4096u + (uint32_t)ltid * 16u), "l"(g1Src) : "memory");
#else
      const uint8_t* g0Src = gItemB + (size_t)qTile0 * 4096u + (size_t)ltid * 16u;
      const uint8_t* g1Src = gItemB + (size_t)qTile1 * 4096u + (size_t)ltid * 16u;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(myOstgU + (uint32_t)ltid * 16u),          "l"(g0Src)        : "memory");
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(myOstgU + 2048u + (uint32_t)ltid * 16u),  "l"(g0Src + 2048) : "memory");
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(myOstgU + 4096u + (uint32_t)ltid * 16u),  "l"(g1Src)        : "memory");
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(myOstgU + 6144u + (uint32_t)ltid * 16u),  "l"(g1Src + 2048) : "memory");
#endif
      asm volatile("cp.async.commit_group;\n" ::: "memory");
      wgWait0();
      fenceR(sb[0]); fenceR(sb[2]); fenceR(o0); fenceR(l0); fenceR(o1); fenceR(l1);
    } else {
    uint32_t sc0[16], sc1[16];
    {
      const uint64_t dk0 = desc64(kBaseA);
      wgFence(); mmaS_F16_SS_h<0>(sc0, dq0, dk0); mmaS_F16_SS_h<1>(sc0, dq0 + 2ull, dk0 + 2ull); wgCommit();
      wgWait0();
      fenceR(sc0);
    }

#pragma unroll 1
    for (int kt = 0; kt < p.KT; ++kt) {
      const bool isLast = (kt == p.KT - 1);
      const uint32_t vAddr = vBaseA + (uint32_t)kt * 4096u;
      doSoftmaxF16(sc0, kt, isLast, kt == 0, v0_0, v1_0, peaks0, thresh0, bFold0, o0, l0, vAddr);

      if (hasQ1) {
        const uint64_t dkCur = desc64(kBaseA + (uint32_t)kt * 4096u);
        wgFence(); mmaS_F16_SS_h<0>(sc1, dq1, dkCur); mmaS_F16_SS_h<1>(sc1, dq1 + 2ull, dkCur + 2ull); wgCommit();
        wgWait0();
        fenceR(sc0); fenceR(o0); fenceR(l0); fenceR(sc1);

        doSoftmaxF16(sc1, kt, isLast, kt == 0, v0_1, v1_1, peaks1, thresh1, bFold1, o1, l1, vAddr);
        if (!isLast) {
          const uint64_t dkN = desc64(kBaseA + (uint32_t)(kt + 1) * 4096u);
          wgFence(); mmaS_F16_SS_h<0>(sc0, dq0, dkN); mmaS_F16_SS_h<1>(sc0, dq0 + 2ull, dkN + 2ull); wgCommit();
          wgWait0();
          fenceR(sc1); fenceR(o1); fenceR(l1); fenceR(sc0);
        } else {
          // Wait for previous item's 3D TMA store to finish and prefetch G tiles via cp.async while final P1*V runs!
          if (it > 0) {
            if (elect) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
            asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
          }
          const int ltid = (wiw << 5) | lane;
          const uint32_t myOstgU = su(smem + L::OSTG_O + cw * L::O_STG_WG);
#if LF_AF2_COLPACK90_NOSPILL
          const uint8_t* gItemB = p.gPack + (size_t)item0 * (size_t)p.gSecBytes;
#else
          const uint8_t* gItemB = p.gPack + (size_t)item * (size_t)p.gSecBytes;
#endif
#if LF_AF2_COLPACK_G8
          const uint8_t* g0Src = gItemB + (size_t)qTile0 * 2048u + (size_t)ltid * 16u;
          const uint8_t* g1Src = gItemB + (size_t)qTile1 * 2048u + (size_t)ltid * 16u;
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(myOstgU + (uint32_t)ltid * 16u),         "l"(g0Src) : "memory");
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(myOstgU + 4096u + (uint32_t)ltid * 16u), "l"(g1Src) : "memory");
#else
          const uint8_t* g0Src = gItemB + (size_t)qTile0 * 4096u + (size_t)ltid * 16u;
          const uint8_t* g1Src = gItemB + (size_t)qTile1 * 4096u + (size_t)ltid * 16u;
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(myOstgU + (uint32_t)ltid * 16u),          "l"(g0Src)        : "memory");
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(myOstgU + 2048u + (uint32_t)ltid * 16u),  "l"(g0Src + 2048) : "memory");
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(myOstgU + 4096u + (uint32_t)ltid * 16u),  "l"(g1Src)        : "memory");
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(myOstgU + 6144u + (uint32_t)ltid * 16u),  "l"(g1Src + 2048) : "memory");
#endif
          asm volatile("cp.async.commit_group;\n" ::: "memory");
          wgWait0();
          fenceR(sc1); fenceR(o1); fenceR(l1);
        }
      } else {
        if (!isLast) {
          const uint64_t dkN = desc64(kBaseA + (uint32_t)(kt + 1) * 4096u);
          wgFence(); mmaS_F16_SS_h<0>(sc1, dq0, dkN); mmaS_F16_SS_h<1>(sc1, dq0 + 2ull, dkN + 2ull); wgCommit();
          wgWait0();
          fenceR(sc0); fenceR(o0); fenceR(l0); fenceR(sc1);
#pragma unroll
          for (int i = 0; i < 16; ++i) sc0[i] = sc1[i];
        } else {
          if (it > 0) {
            if (elect) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
            asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
          }
          const int ltid = (wiw << 5) | lane;
          const uint32_t myOstgU = su(smem + L::OSTG_O + cw * L::O_STG_WG);
#if LF_AF2_COLPACK90_NOSPILL
          const uint8_t* gItemB = p.gPack + (size_t)item0 * (size_t)p.gSecBytes;
#else
          const uint8_t* gItemB = p.gPack + (size_t)item * (size_t)p.gSecBytes;
#endif
#if LF_AF2_COLPACK_G8
          const uint8_t* g0Src = gItemB + (size_t)qTile0 * 2048u + (size_t)ltid * 16u;
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(myOstgU + (uint32_t)ltid * 16u), "l"(g0Src) : "memory");
#else
          const uint8_t* g0Src = gItemB + (size_t)qTile0 * 4096u + (size_t)ltid * 16u;
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(myOstgU + (uint32_t)ltid * 16u),         "l"(g0Src)        : "memory");
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(myOstgU + 2048u + (uint32_t)ltid * 16u), "l"(g0Src + 2048) : "memory");
#endif
          asm volatile("cp.async.commit_group;\n" ::: "memory");
          wgWait0();
          fenceR(sc0); fenceR(o0); fenceR(l0);
        }
      }
    }
    }

    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
    if (elect) barArrive(slotEmpty + s);

#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if (v0_0) ovfH = habsMax2(ovfH, o0[2 * i]);
      if (v1_0) ovfH = habsMax2(ovfH, o0[2 * i + 1]);
      if (v0_1) ovfH = habsMax2(ovfH, o1[2 * i]);
      if (v1_1) ovfH = habsMax2(ovfH, o1[2 * i + 1]);
    }
    if (v0_0) ovfH = habsMax2(ovfH, l0[0]);
    if (v1_0) ovfH = habsMax2(ovfH, l0[1]);
    if (v0_1) ovfH = habsMax2(ovfH, l1[0]);
    if (v1_1) ovfH = habsMax2(ovfH, l1[1]);

    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");

    uint8_t* myOstg = smem + L::OSTG_O + cw * L::O_STG_WG;
    const uint32_t myOstgU = su(myOstg);
    const uint32_t hHalf = 0x38003800u;  // half2(0.5, 0.5)
    auto stageOutF16 = [&](bool v0, bool v1, uint8_t* tileBuf, const uint32_t (&o)[8], const uint32_t (&l)[2]) __attribute__((always_inline)) {
#if LF_AF2_COLPACK_G8
      const float inv0 = (1.f / 255.f) / __low2float(asH2(l[0]));
      const float inv1 = (1.f / 255.f) / __low2float(asH2(l[1]));
      if ((v0 && !isfinite(inv0)) || (v1 && !isfinite(inv1))) {
#if LF_AF2_COLPACK90_NOSPILL
        if constexpr (AHEAD) { ovfH = 0x7e007e00u; } else { ovfBad = 1u; }
#else
        ovfBad = 1u;
#endif
      }
      const uint2 gwS0 = *reinterpret_cast<const uint2*>(tileBuf + (size_t)(wiw * 16 + g)     * 32u + (size_t)tig * 8u);
      const uint2 gwS1 = *reinterpret_cast<const uint2*>(tileBuf + (size_t)(wiw * 16 + 8 + g) * 32u + (size_t)tig * 8u);
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const int lr = wiw * 16 + side * 8 + g;
        const uint2 gw = side ? gwS1 : gwS0;
        uint32_t g4[4] = { gw.x & 0xffffu, gw.x >> 16, gw.y & 0xffffu, gw.y >> 16 };
        lanes4x4w(tig, g4);
        const float inv = side ? inv1 : inv0;
        const bool live = side ? v1 : v0;
        uint32_t r[4];
#pragma unroll
        for (int et = 0; et < 4; ++et) {
          const float g0 = (float)(g4[et] & 0xffu), g1 = (float)((g4[et] >> 8) & 0xffu);
          const float2 o2 = __half22float2(asH2(o[2 * et + side]));
          const float v0f = o2.x * inv * g0, v1f = o2.y * inv * g1;
          r[et] = p.outHalf ? packH(v0f, v1f) : packB(v0f, v1f);
          if (p.outHalf && live) ovfH = habsMax2(ovfH, r[et]);
        }
        lanes4x4w(tig, r);
        *reinterpret_cast<uint4*>(tileBuf + (size_t)lr * 64u + (size_t)tig * 16u) = make_uint4(r[0], r[1], r[2], r[3]);
      }
#else
      const float inv0 = 1.f / __low2float(asH2(l[0]));
      const float inv1 = 1.f / __low2float(asH2(l[1]));
      if ((v0 && !isfinite(inv0)) || (v1 && !isfinite(inv1))) {
#if LF_AF2_COLPACK90_NOSPILL
        if constexpr (AHEAD) { ovfH = 0x7e007e00u; } else { ovfBad = 1u; }
#else
        ovfBad = 1u;
#endif
      }
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const int lr = wiw * 16 + side * 8 + g;
        uint4* slotPtr = reinterpret_cast<uint4*>(tileBuf + (size_t)lr * 64u + (size_t)tig * 16u);
        const uint4 gv = *slotPtr;
        uint32_t gw[4] = { gv.x, gv.y, gv.z, gv.w };
        lanes4x4w(tig, gw);
        const float inv = side ? inv1 : inv0;
        const bool live = side ? v1 : v0;
        uint32_t r[4];
#pragma unroll
        for (int et = 0; et < 4; ++et) {
          uint32_t th;
          asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th) : "r"(hmul2(gw[et], hHalf)));
          uint32_t sgH;
          asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(sgH) : "r"(hHalf), "r"(th), "r"(hHalf));
          const float2 sg2 = __half22float2(asH2(sgH));
          const float2 o2  = __half22float2(asH2(o[2 * et + side]));
          const float v0f = o2.x * inv * sg2.x, v1f = o2.y * inv * sg2.y;
          r[et] = p.outHalf ? packH(v0f, v1f) : packB(v0f, v1f);
          if (p.outHalf && live) ovfH = habsMax2(ovfH, r[et]);
        }
        lanes4x4w(tig, r);
        *slotPtr = make_uint4(r[0], r[1], r[2], r[3]);
      }
#endif
    };
    stageOutF16(v0_0, v1_0, myOstg, o0, l0);
    if (hasQ1) stageOutF16(v0_1, v1_1, myOstg + 4096, o1, l1);

    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
    if (elect) {
#if LF_AF2_COLPACK90_NOSPILL
      const int item = AHEAD ? ((int)blockIdx.x + it * (int)gridDim.x) : item0;
      const int col = AHEAD ? (item >> 3) : col0, h = AHEAD ? (item & 7) : h0;
#endif
      asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                   :: "l"(&p.mo), "r"(myOstgU), "r"(h * 32), "r"(col), "r"(qTile0 * 64) : "memory");
      if (hasQ1)
        asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                     :: "l"(&p.mo), "r"(myOstgU + 4096u), "r"(h * 32), "r"(col), "r"(qTile1 * 64) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
  }
  if (elect) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
  if ((hOvfBad(ovfH) || ovfBad) && p.pvOvf) atomicExch(p.pvOvf, 1u);
#else
  if (threadIdx.x == 0) __trap();
#endif
}

// ---- Host launch wrappers ----
// (2 L tiles at 512 alignment rows: at 200 residues three rounds of 132 blocks and four tiles)
template <class P> static void lastRound(P& p, int grid) {
  p.full = p.totalTiles; p.parts = 1;
#if LF_AF2_LASTROUND
  const int rem = p.totalTiles % grid;
  p.full -= rem;
  while (rem && p.parts < 4 && rem * p.parts * 2 <= grid) p.parts *= 2;
#endif
}

void tu_launchColQkvgE8Pack(const ColQkvgE8PackParams* p, int sms, cudaStream_t stream) {
  static LF_TLS bool a = false;
  lf_tu::setSmemOnce(msaColQkvgE8PackK, a, (size_t)LayColQkvgE8Pack::SMEM, "colpack90::msaColQkvgE8PackK");
  const unsigned grid = (unsigned)std::min(p->totalTiles, sms);
  ColQkvgE8PackParams q = *p; lastRound(q, (int)grid);
  msaColQkvgE8PackK<<<grid, LayColQkvgE8Pack::NTHR, LayColQkvgE8Pack::SMEM, stream>>>(q);
}

void tu_launchColFlashE8Pack(bool approx, const ColFlashE8PackParams* p, int sms, cudaStream_t stream) {
  const unsigned grid = (unsigned)std::min(p->items, sms);
#if LF_AF2_COLATT_AHEAD
  if (approx && p->KT == 8) {
    static LF_TLS bool a = false;
    lf_tu::setSmemOnce(msaColFlash90E8PackK<true, true>, a, (size_t)LayColFlashE8Pack::SMEM, "colpack90::msaColFlash90E8PackK<1, 1>");
    msaColFlash90E8PackK<true, true><<<grid, LayColFlashE8Pack::NTHR, LayColFlashE8Pack::SMEM, stream>>>(*p);
  } else
#endif
  if (approx) {
    static LF_TLS bool a = false;
    lf_tu::setSmemOnce(msaColFlash90E8PackK<true, false>, a, (size_t)LayColFlashE8Pack::SMEM, "colpack90::msaColFlash90E8PackK<1>");
    msaColFlash90E8PackK<true, false><<<grid, LayColFlashE8Pack::NTHR, LayColFlashE8Pack::SMEM, stream>>>(*p);
  } else {
    static LF_TLS bool a = false;
    lf_tu::setSmemOnce(msaColFlash90E8PackK<false, false>, a, (size_t)LayColFlashE8Pack::SMEM, "colpack90::msaColFlash90E8PackK<0>");
    msaColFlash90E8PackK<false, false><<<grid, LayColFlashE8Pack::NTHR, LayColFlashE8Pack::SMEM, stream>>>(*p);
  }
}

void tu_launchColQkvgF16Pack(const ColQkvgF16PackParams* p, int sms, cudaStream_t stream) {
  static LF_TLS bool a = false;
  lf_tu::setSmemOnce(msaColQkvgF16PackK, a, (size_t)LayColQkvgF16Pack::SMEM, "colpack90::msaColQkvgF16PackK");
  const unsigned grid = (unsigned)std::min(p->totalTiles, sms);
  ColQkvgF16PackParams q = *p; lastRound(q, (int)grid);
  msaColQkvgF16PackK<<<grid, LayColQkvgF16Pack::NTHR, LayColQkvgF16Pack::SMEM, stream>>>(q);
}

void tu_launchColFlashF16Pack(bool approx, const ColFlashF16PackParams* p, int sms, cudaStream_t stream) {
  const unsigned grid = (unsigned)std::min(p->items, sms);
#if LF_AF2_COLATT_AHEAD
  if (approx && p->KT == 8) {
    static LF_TLS bool a = false;
    lf_tu::setSmemOnce(msaColFlash90F16PackK<true, true>, a, (size_t)LayColFlashF16Pack::SMEM, "colpack90::msaColFlash90F16PackK<1, 1>");
    msaColFlash90F16PackK<true, true><<<grid, LayColFlashF16Pack::NTHR, LayColFlashF16Pack::SMEM, stream>>>(*p);
  } else
#endif
  if (approx) {
    static LF_TLS bool a = false;
    lf_tu::setSmemOnce(msaColFlash90F16PackK<true, false>, a, (size_t)LayColFlashF16Pack::SMEM, "colpack90::msaColFlash90F16PackK<1>");
    msaColFlash90F16PackK<true, false><<<grid, LayColFlashF16Pack::NTHR, LayColFlashF16Pack::SMEM, stream>>>(*p);
  } else {
    static LF_TLS bool a = false;
    lf_tu::setSmemOnce(msaColFlash90F16PackK<false, false>, a, (size_t)LayColFlashF16Pack::SMEM, "colpack90::msaColFlash90F16PackK<0>");
    msaColFlash90F16PackK<false, false><<<grid, LayColFlashF16Pack::NTHR, LayColFlashF16Pack::SMEM, stream>>>(*p);
  }
}

}  // namespace colpack90

#define LF_COLPACK16_90_TU 1
#include "colpack16_90.h"
#if LF_AF2_COLPACK16
#include "colpack16_90_kern.cuh"
#endif
