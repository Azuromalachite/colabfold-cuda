#ifndef LF_TLS
#define LF_TLS thread_local
#endif
#include "coltr90_e8.h"
#if LF_AF2_COLTR90_E8HACC
// coltr90_e8_tu.cu - Dedicated sm_90a TU for 0-ULP fused E4M3 HACC ColAttn OutProj + Res1 + LN + MSA Transition (v2: 3-WG BM=192).
// Pure CL=1 persistent 3-consumer-WG BM=192 (NTHR=512, 32/160 regs, REG:128 STACK:0, 219,392 B <= 232,448 B SMEM):
//   sRes (96 KB SW128B BF16, per-WG barriers) + sX (48 KB SW128B E4M3 o8->xn8 in-place, preloaded during W2(7)+Res2)
//   + sW[2] (64 KB 2-slot bubble-free weight ring: slot0=Wo0/W1, slot1=Wo1/W2) + sB1h/sBo/sB2/sLnS/sLnO (6 KB) + bars (256 B).
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

namespace coltr90_e8 {

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define CT8_DEVI static __device__ __forceinline__

namespace {

CT8_DEVI uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
CT8_DEVI void barInitU(uint32_t b, uint32_t c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(b), "r"(c) : "memory"); }
CT8_DEVI void barInitFence() { asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
CT8_DEVI void barArriveU(uint32_t b) { asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(b) : "memory"); }
CT8_DEVI void barExpectU(uint32_t b, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" :: "r"(b), "r"(bytes) : "memory");
}
CT8_DEVI void barWaitU(uint32_t b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok)
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(b), "r"(phase) : "memory");
}
CT8_DEVI uint64_t l2EvictLast() {
  uint64_t pol;
  asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol));
  return pol;
}
CT8_DEVI uint64_t l2EvictFirst() {
  uint64_t pol;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
  return pol;
}
CT8_DEVI void tma3HintU(uint32_t dst, const CUtensorMap* m, uint32_t bar, int c0, int c1, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6;\n"
               :: "r"(dst), "l"(m), "r"(bar), "r"(c0), "r"(c1), "r"(0), "l"(pol) : "memory");
}
CT8_DEVI void tmaStore3U(const CUtensorMap* m, uint32_t src, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
               :: "l"(m), "r"(src), "r"(c0), "r"(c1), "r"(0) : "memory");
}
CT8_DEVI void tmaCommit() { asm volatile("cp.async.bulk.commit_group;\n" ::: "memory"); }
CT8_DEVI void tmaWaitRead0() { asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); }
CT8_DEVI void prefetchMap(const CUtensorMap* m) { asm volatile("prefetch.tensormap [%0];\n" :: "l"(m) : "memory"); }
template <int N> CT8_DEVI void regsInc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(N) : "memory"); }
template <int N> CT8_DEVI void regsDec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(N) : "memory"); }
CT8_DEVI void wgFence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
CT8_DEVI void wgCommit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
CT8_DEVI void wgWait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
CT8_DEVI void wgWait1() { asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); }
template <int N> CT8_DEVI void fenceU(uint32_t (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+r"(a[i]) :: "memory");
}
CT8_DEVI uint64_t desc128(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
CT8_DEVI uint32_t packH(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
CT8_DEVI uint32_t e8x2(float lo, float hi) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(r) : "f"(lo), "f"(hi));
  return (uint32_t)r;
}
CT8_DEVI uint32_t habsMax2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("max.NaN.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b & 0x7fff7fffu));
  return r;
}
CT8_DEVI bool hOvfBad(uint32_t h) {
  return ((h & 0x7c00u) == 0x7c00u) || ((h & 0x7c000000u) == 0x7c000000u);
}
template <int K>
CT8_DEVI void checkMmaRows(uint32_t& ovfH, const uint32_t (&a)[K], long long row0, long long rows) {
  uint32_t peak0 = 0u, peak1 = 0u;
#pragma unroll
  for (int i = 0; i < K; i += 2) {
    peak0 = habsMax2(peak0, a[i]);
    peak1 = habsMax2(peak1, a[i + 1]);
  }
  if (row0 < rows) ovfH = habsMax2(ovfH, peak0);
  if (row0 + 8 < rows) ovfH = habsMax2(ovfH, peak1);
}

// Phase 1 Wo: m64n256k32.f16.e4m3.e4m3 SS (64 regs)
template <int OFFA, int OFFB, int SD>
CT8_DEVI void mmaE8_256SS_h(uint32_t (&d)[64], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %64, %68;\nadd.u32 lb, %66, %69;\n"
      "mov.b64 da, {la, %65};\nmov.b64 db, {lb, %67};\n"
      "wgmma.mma_async.sync.aligned.m64n256k32.f16.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, da, db, 0, 1, 1;\n}\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),
        "=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15]),
        "=r"(d[16]),"=r"(d[17]),"=r"(d[18]),"=r"(d[19]),"=r"(d[20]),"=r"(d[21]),"=r"(d[22]),"=r"(d[23]),
        "=r"(d[24]),"=r"(d[25]),"=r"(d[26]),"=r"(d[27]),"=r"(d[28]),"=r"(d[29]),"=r"(d[30]),"=r"(d[31]),
        "=r"(d[32]),"=r"(d[33]),"=r"(d[34]),"=r"(d[35]),"=r"(d[36]),"=r"(d[37]),"=r"(d[38]),"=r"(d[39]),
        "=r"(d[40]),"=r"(d[41]),"=r"(d[42]),"=r"(d[43]),"=r"(d[44]),"=r"(d[45]),"=r"(d[46]),"=r"(d[47]),
        "=r"(d[48]),"=r"(d[49]),"=r"(d[50]),"=r"(d[51]),"=r"(d[52]),"=r"(d[53]),"=r"(d[54]),"=r"(d[55]),
        "=r"(d[56]),"=r"(d[57]),"=r"(d[58]),"=r"(d[59]),"=r"(d[60]),"=r"(d[61]),"=r"(d[62]),"=r"(d[63])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %64, %68;\nadd.u32 lb, %66, %69;\n"
      "mov.b64 da, {la, %65};\nmov.b64 db, {lb, %67};\n"
      "wgmma.mma_async.sync.aligned.m64n256k32.f16.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, da, db, 1, 1, 1;\n}\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
        "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
        "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),
        "+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31]),
        "+r"(d[32]),"+r"(d[33]),"+r"(d[34]),"+r"(d[35]),"+r"(d[36]),"+r"(d[37]),"+r"(d[38]),"+r"(d[39]),
        "+r"(d[40]),"+r"(d[41]),"+r"(d[42]),"+r"(d[43]),"+r"(d[44]),"+r"(d[45]),"+r"(d[46]),"+r"(d[47]),
        "+r"(d[48]),"+r"(d[49]),"+r"(d[50]),"+r"(d[51]),"+r"(d[52]),"+r"(d[53]),"+r"(d[54]),"+r"(d[55]),
        "+r"(d[56]),"+r"(d[57]),"+r"(d[58]),"+r"(d[59]),"+r"(d[60]),"+r"(d[61]),"+r"(d[62]),"+r"(d[63])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  }
}

// Phase 2 W1: m64n64k32.f16.e4m3.e4m3 SS (16 regs)
template <int OFFA, int OFFB, int SD>
CT8_DEVI void mmaUpE8_f16(uint32_t (&d)[16], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %16, %20;\nadd.u32 lb, %18, %21;\n"
      "mov.b64 da, {la, %17};\nmov.b64 db, {lb, %19};\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, da, db, 0, 1, 1;\n}\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),
        "=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %16, %20;\nadd.u32 lb, %18, %21;\n"
      "mov.b64 da, {la, %17};\nmov.b64 db, {lb, %19};\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, da, db, 1, 1, 1;\n}\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
        "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  }
}

// Phase 2 W2: m64n256k32.f16.e4m3.e4m3 RS (64 regs)
template <int OFF>
CT8_DEVI void mmaDownE8_f16(uint32_t (&d)[64], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %68, %70;\nmov.b64 ds, {l, %69};\n"
    "wgmma.mma_async.sync.aligned.m64n256k32.f16.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, ds, 1, 1, 1;\n}\n"
    : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
      "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
      "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),
      "+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31]),
      "+r"(d[32]),"+r"(d[33]),"+r"(d[34]),"+r"(d[35]),"+r"(d[36]),"+r"(d[37]),"+r"(d[38]),"+r"(d[39]),
      "+r"(d[40]),"+r"(d[41]),"+r"(d[42]),"+r"(d[43]),"+r"(d[44]),"+r"(d[45]),"+r"(d[46]),"+r"(d[47]),
      "+r"(d[48]),"+r"(d[49]),"+r"(d[50]),"+r"(d[51]),"+r"(d[52]),"+r"(d[53]),"+r"(d[54]),"+r"(d[55]),
      "+r"(d[56]),"+r"(d[57]),"+r"(d[58]),"+r"(d[59]),"+r"(d[60]),"+r"(d[61]),"+r"(d[62]),"+r"(d[63])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(lo), "r"(hi), "n"(OFF >> 4));
}

CT8_DEVI uint32_t ldS32(uint32_t a) { uint32_t v; asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(v) : "r"(a)); return v; }
CT8_DEVI void stS32(uint32_t a, uint32_t v) { asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(a), "r"(v) : "memory"); }
CT8_DEVI float2 ldS64f2(uint32_t a) { float x, y; asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];\n" : "=f"(x), "=f"(y) : "r"(a)); return make_float2(x, y); }
CT8_DEVI int resByteOff(int r, int colBf16) {
  const int ch = colBf16 >> 6;
  const int inB = (colBf16 & 63) << 1;
  return ((ch * 64 + r) << 7) + (inB ^ ((r & 7) << 4));
}

CT8_DEVI int xnByteOff(int row192, int c0) {
  const int slab = c0 >> 7;
  const int inB = c0 & 127;
  return ((slab * 192 + row192) << 7) + (inB ^ ((row192 & 7) << 4));
}

}  // namespace
#endif

struct LayColTrE8 {
  static constexpr int C = 256, I = 1024, BM = 192, BH = 128, NHC = I / BH;
  static constexpr int NCWG = 3, NTHR = (NCWG + 1) * 128;
  static constexpr int RES_BYTES = BM * C * 2;           // 98,304 B (3 WGs x 32 KB SW128B BF16)
  static constexpr int X_BYTES = BM * C;                 // 49,152 B (2 K-slabs x 24,576 B SW128B E4M3)
  static constexpr int SLOT_W = 32768, NSLOT_W = 2;      // 65,536 B (slot 0 = Wo0/W1, slot 1 = Wo1/W2)
  static constexpr int B1_BYTES = I * 2;                 //  2,048 B pre-scaled half b1
  static constexpr int VEC_BYTES = 4 * C * 4;            //  4,096 B (sBo, sB2, sLnS, sLnO)
  static constexpr int BAR_BYTES = 256;                  //    256 B (12 mbarriers = 96 B)
  static constexpr int OFF_RES  = 0;
  static constexpr int OFF_X    = OFF_RES + RES_BYTES;
  static constexpr int OFF_W    = OFF_X + X_BYTES;
  static constexpr int OFF_B1   = OFF_W + NSLOT_W * SLOT_W;
  static constexpr int OFF_BO   = OFF_B1 + B1_BYTES;
  static constexpr int OFF_B2   = OFF_BO + C * 4;
  static constexpr int OFF_LNS  = OFF_B2 + C * 4;
  static constexpr int OFF_LNO  = OFF_LNS + C * 4;
  static constexpr int OFF_BAR  = OFF_LNO + C * 4;
  static constexpr int SMEM     = OFF_BAR + BAR_BYTES;
  // Barrier indices (each 8 B from OFF_BAR):
  static constexpr int B_XFULL = 0, B_XEMPTY = 1, B_RFULL = 2, B_REMPTY = 5, B_WFULL = 8, B_WEMPTY = 10;
};
static_assert(LayColTrE8::SMEM == 219392 && LayColTrE8::SMEM <= 232448, "colTr90E8HaccK shared memory");

__global__ void __launch_bounds__(LayColTrE8::NTHR, 1) colTr90E8HaccK(const __grid_constant__ Params p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using L = LayColTrE8;
  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t smu = su(smem);
  const uint32_t barU = smu + L::OFF_BAR;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int stride = (int)gridDim.x, first = (int)blockIdx.x;
  const int nFull = first < p.full ? (p.full - first + stride - 1) / stride : 0;
  const int nIter = nFull + (first < p.units - 3 * p.full ? 1 : 0);
  auto unitOf = [&](int t, int w) __attribute__((always_inline)) {
    return t < nFull ? (first + t * stride) * 3 + w : 3 * p.full + first + w * stride;
  };

  for (int i = tid; i < L::I; i += L::NTHR)
    reinterpret_cast<half*>(smem + L::OFF_B1)[i] = __float2half(p.b1[i] * p.midScale);
  if (tid < L::C) {
    reinterpret_cast<float*>(smem + L::OFF_BO)[tid]  = p.bo[tid];
    reinterpret_cast<float*>(smem + L::OFF_B2)[tid]  = p.b2[tid];
    reinterpret_cast<float*>(smem + L::OFF_LNS)[tid] = p.lnS[tid];
    reinterpret_cast<float*>(smem + L::OFF_LNO)[tid] = p.lnO[tid];
  }
  if (tid == 0) {
    barInitU(barU + L::B_XFULL * 8, 1);
    barInitU(barU + L::B_XEMPTY * 8, L::NCWG);
    for (int w = 0; w < L::NCWG; ++w) {
      barInitU(barU + (L::B_RFULL + w) * 8, 1);
      barInitU(barU + (L::B_REMPTY + w) * 8, 1);
    }
    for (int s = 0; s < L::NSLOT_W; ++s) {
      barInitU(barU + (L::B_WFULL + s) * 8, 1);
      barInitU(barU + (L::B_WEMPTY + s) * 8, L::NCWG);
    }
    barInitFence();
    prefetchMap(&p.tm_o);
    prefetchMap(&p.tm_msa);
    prefetchMap(&p.tm_wo);
    prefetchMap(&p.tm_w1);
    prefetchMap(&p.tm_w2);
  }
  __syncthreads();

  if (wg == 0) {
    regsDec<32>();
    if (warp == 0 && lane == 0) {
      const uint64_t polF = l2EvictFirst();
      const uint32_t sXu = smu + L::OFF_X;
      for (int t = 0; t < nIter; ++t) {
        if (t > 0) barWaitU(barU + L::B_XEMPTY * 8, (t - 1) & 1);
        barExpectU(barU + L::B_XFULL * 8, L::X_BYTES);
#pragma unroll
        for (int w = 0; w < 3; ++w) {
          const int row0 = min(unitOf(t, w), p.units) * 64;
          tma3HintU(sXu + w * 8192u,          &p.tm_o, barU + L::B_XFULL * 8, 0,   row0, polF);
          tma3HintU(sXu + 24576u + w * 8192u, &p.tm_o, barU + L::B_XFULL * 8, 128, row0, polF);
        }
      }
    } else if (warp == 1 && lane == 0) {
      const uint64_t polL = l2EvictLast();
      const uint32_t sWu = smu + L::OFF_W;
      uint32_t uW = 0;
      auto nextSlot = [&](uint32_t& barF, uint32_t& dstOut) __attribute__((always_inline)) {
        const uint32_t s = uW & 1u;
        const uint32_t ph = uW >> 1;
        if (ph > 0) barWaitU(barU + (L::B_WEMPTY + s) * 8u, (ph - 1) & 1u);
        barF = barU + (L::B_WFULL + s) * 8u;
        dstOut = sWu + s * L::SLOT_W;
        barExpectU(barF, L::SLOT_W);
        ++uW;
      };
      for (int t = 0; t < nIter; ++t) {
        uint32_t bf, dst;
        nextSlot(bf, dst);
        tma3HintU(dst, &p.tm_wo, bf, 0, 0, polL);
        nextSlot(bf, dst);
        tma3HintU(dst, &p.tm_wo, bf, 128, 0, polL);
#pragma unroll 1
        for (int hc = 0; hc < L::NHC; ++hc) {
          nextSlot(bf, dst);
          tma3HintU(dst,          &p.tm_w1, bf, 0,   hc * L::BH, polL);
          tma3HintU(dst + 16384u, &p.tm_w1, bf, 128, hc * L::BH, polL);
          nextSlot(bf, dst);
          tma3HintU(dst,          &p.tm_w2, bf, hc * L::BH, 0,   polL);
        }
      }
    } else if (warp == 2 && lane == 0) {
      const uint64_t polF = l2EvictFirst();
      for (int t = 0; t < nIter; ++t) {
#pragma unroll
        for (int w = 0; w < 3; ++w) {
          if (t > 0) barWaitU(barU + (L::B_REMPTY + w) * 8u, (t - 1) & 1);
          const uint32_t bf = barU + (L::B_RFULL + w) * 8u;
          barExpectU(bf, 32768u);
          const int row0 = min(unitOf(t, w), p.units) * 64;
          const uint32_t dstW = smu + (uint32_t)w * 32768u;
#pragma unroll
          for (int ch = 0; ch < 4; ++ch)
            tma3HintU(dstW + (uint32_t)ch * 8192u, &p.tm_msa, bf, ch * 64, row0, polF);
        }
      }
    }
    __syncwarp();
    return;
  }

  regsInc<160>();
  const int cw = wg - 1, wiw = warp & 3, g = lane >> 2, q = lane & 3;
  uint32_t uW = 0, ovfH = 0u;

  for (int t = 0; t < nIter; ++t) {
    const int unit = unitOf(t, cw);
    if (t >= nFull && unit >= p.units) {
      if (wiw == 0 && lane == 0) {
        barWaitU(barU + L::B_XFULL * 8, t & 1);
        barWaitU(barU + (L::B_RFULL + cw) * 8u, t & 1);
        barArriveU(barU + (L::B_REMPTY + cw) * 8u);
        for (int u = 0; u < 2 + 2 * L::NHC; ++u, ++uW) {
          const uint32_t s = uW & 1u;
          barWaitU(barU + (L::B_WFULL + s) * 8u, (uW >> 1) & 1u);
          barArriveU(barU + (L::B_WEMPTY + s) * 8u);
        }
        barArriveU(barU + L::B_XEMPTY * 8);
      }
      break;
    }

    // ---- Phase 1: o8 * W_o + Res1 (outH[64] scoped dead before LN!) ----
    {
      const uint32_t phWo = (uW >> 1) & 1u;
      uW += 2u;
      barWaitU(barU + L::B_XFULL * 8, t & 1);
      barWaitU(barU + (L::B_WFULL + 0) * 8, phWo);
      barWaitU(barU + (L::B_WFULL + 1) * 8, phWo);

      const uint64_t dx = desc128(smu + L::OFF_X + (uint32_t)(cw * 8192));
      const uint32_t xlo = (uint32_t)dx, xhi = (uint32_t)(dx >> 32);
      const uint64_t dwo0 = desc128(smu + L::OFF_W);
      const uint64_t dwo1 = desc128(smu + L::OFF_W + L::SLOT_W);
      const uint32_t w0lo = (uint32_t)dwo0, w0hi = (uint32_t)(dwo0 >> 32);
      const uint32_t w1lo = (uint32_t)dwo1, w1hi = (uint32_t)(dwo1 >> 32);

      uint32_t outH[64];
      wgFence();
      mmaE8_256SS_h<0,          0,  0>(outH, xlo, xhi, w0lo, w0hi);
      mmaE8_256SS_h<32,         32, 1>(outH, xlo, xhi, w0lo, w0hi);
      mmaE8_256SS_h<64,         64, 1>(outH, xlo, xhi, w0lo, w0hi);
      mmaE8_256SS_h<96,         96, 1>(outH, xlo, xhi, w0lo, w0hi);
      mmaE8_256SS_h<24576,      0,  1>(outH, xlo, xhi, w1lo, w1hi);
      mmaE8_256SS_h<24576 + 32, 32, 1>(outH, xlo, xhi, w1lo, w1hi);
      mmaE8_256SS_h<24576 + 64, 64, 1>(outH, xlo, xhi, w1lo, w1hi);
      mmaE8_256SS_h<24576 + 96, 96, 1>(outH, xlo, xhi, w1lo, w1hi);
      wgCommit();
      wgWait0();
      fenceU(outH);
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
      if (wiw == 0 && lane == 0) {
        barArriveU(barU + (L::B_WEMPTY + 0) * 8);
        barArriveU(barU + (L::B_WEMPTY + 1) * 8);
      }

      checkMmaRows(ovfH, outH, 64ll * unit + 16 * wiw + g, p.rows);

      barWaitU(barU + (L::B_RFULL + cw) * 8u, t & 1);
      uint32_t resBase = smu + (uint32_t)(cw * 32768) + (uint32_t)(((wiw * 16 + g) << 7) + (q << 2));
      uint32_t boBase  = smu + L::OFF_BO + (uint32_t)(q << 3);
      asm volatile("" : "+r"(resBase), "+r"(boBase));
#pragma unroll
      for (int cIn = 0; cIn < 8; ++cIn) {
        const uint32_t colBase = resBase + (uint32_t)((cIn ^ g) << 4);
#pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
          const int c8 = ch * 8 + cIn;
          const float2 bv = ldS64f2(boBase + (uint32_t)(c8 * 32));
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint32_t addr = colBase + (uint32_t)(ch * 8192 + h * 1024);
            const uint32_t raw = ldS32(addr);
            const float2 old = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw));
            const float2 ov = __half22float2(*reinterpret_cast<const half2*>(&outH[c8 * 2 + h]));
            const __nv_bfloat162 nv = __floats2bfloat162_rn(old.x + fmaf(ov.x, p.outScale, bv.x),
                                                            old.y + fmaf(ov.y, p.outScale, bv.y));
            stS32(addr, *reinterpret_cast<const uint32_t*>(&nv));
          }
        }
      }
      __syncwarp();
    }

    // ---- Phase 1 LN -> E4M3 xn8 in-place into sX ----
    {
      const int c0 = lane * 8;
      float sc[8], of[8];
      const float* sLnS = reinterpret_cast<const float*>(smem + L::OFF_LNS);
      const float* sLnO = reinterpret_cast<const float*>(smem + L::OFF_LNO);
      *reinterpret_cast<float4*>(sc)     = *reinterpret_cast<const float4*>(sLnS + c0);
      *reinterpret_cast<float4*>(sc + 4) = *reinterpret_cast<const float4*>(sLnS + c0 + 4);
      *reinterpret_cast<float4*>(of)     = *reinterpret_cast<const float4*>(sLnO + c0);
      *reinterpret_cast<float4*>(of + 4) = *reinterpret_cast<const float4*>(sLnO + c0 + 4);
      uint8_t* resWg = smem + cw * 32768;
      uint8_t* sX = smem + L::OFF_X;
      const long long rowBase = 64ll * unit + 16 * wiw;
#pragma unroll 1
      for (int rl = 0; rl < 16; ++rl) {
        const int r = wiw * 16 + rl;
        uint2* xDst = reinterpret_cast<uint2*>(sX + xnByteOff(cw * 64 + r, c0));
        if (rowBase + rl >= p.rows) {
          *xDst = make_uint2(0u, 0u);
          continue;
        }
        const uint4 mv = *reinterpret_cast<const uint4*>(resWg + resByteOff(r, c0));
        float rf[8];
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&mv);
        float smv = 0.f;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 f = __bfloat1622float2(bp[e]);
          rf[2 * e] = f.x; rf[2 * e + 1] = f.y;
          smv += f.x + f.y;
        }
        for (int o = 16; o; o >>= 1) smv += __shfl_xor_sync(0xffffffffu, smv, o);
        const float mean = smv * (1.f / L::C);
        float q2 = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) { const float d = rf[e] - mean; q2 += d * d; }
        for (int o = 16; o; o >>= 1) q2 += __shfl_xor_sync(0xffffffffu, q2, o);
        if (!isfinite(q2)) ovfH |= 0x7c00u;
        const float inv = rsqrtf(q2 * (1.f / L::C) + 1e-5f);
        const uint32_t p0 = e8x2(((rf[0] - mean) * inv * sc[0] + of[0]) * 16.f, ((rf[1] - mean) * inv * sc[1] + of[1]) * 16.f) |
                           (e8x2(((rf[2] - mean) * inv * sc[2] + of[2]) * 16.f, ((rf[3] - mean) * inv * sc[3] + of[3]) * 16.f) << 16);
        const uint32_t p1 = e8x2(((rf[4] - mean) * inv * sc[4] + of[4]) * 16.f, ((rf[5] - mean) * inv * sc[5] + of[5]) * 16.f) |
                           (e8x2(((rf[6] - mean) * inv * sc[6] + of[6]) * 16.f, ((rf[7] - mean) * inv * sc[7] + of[7]) * 16.f) << 16);
        *xDst = make_uint2(p0, p1);
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");

    // ---- Phase 2: W1 + ReLU + E4M3 Quant + W2 + Res2 + TMA Store ----
    {
      uint32_t outH[64];
#pragma unroll
      for (int i = 0; i < 64; ++i) outH[i] = 0u;
      fenceU(outH);

      uint32_t up[16], aPack[2][4];
      const uint64_t dx = desc128(smu + L::OFF_X + (uint32_t)(cw * 8192));
      const uint32_t xlo = (uint32_t)dx, xhi = (uint32_t)(dx >> 32);
      const uint64_t dw2 = desc128(smu + L::OFF_W + L::SLOT_W);
      const uint32_t w2lo = (uint32_t)dw2, w2hi = (uint32_t)(dw2 >> 32);
      const half* sB1h = reinterpret_cast<const half*>(smem + L::OFF_B1);

      auto quantE8Half = [&](const uint32_t (&u)[16], int baseCol) __attribute__((always_inline)) {
        const uint32_t s1mH = packH(p.s1m, p.s1m);
        const uint32_t z0 = 0u;
#pragma unroll
        for (int k = 0; k < 16; ++k) ovfH = habsMax2(ovfH, u[k]);
#pragma unroll
        for (int k2 = 0; k2 < 2; ++k2) {
          const int bOff = baseCol + k2 * 32;
#pragma unroll
          for (int p2 = 0; p2 < 2; ++p2) {
            const int c8 = k2 * 4 + p2 * 2;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(sB1h + bOff + (p2 * 2) * 8 + q * 2);
            uint32_t h0, h1;
            asm("fma.rn.f16x2 %0, %1, %2, %3;\n max.f16x2 %0, %0, %4;\n" : "=r"(h0) : "r"(u[2 * c8]),     "r"(s1mH), "r"(b0), "r"(z0));
            asm("fma.rn.f16x2 %0, %1, %2, %3;\n max.f16x2 %0, %0, %4;\n" : "=r"(h1) : "r"(u[2 * c8 + 1]), "r"(s1mH), "r"(b0), "r"(z0));
            uint16_t e0, e1, e2, e3;
            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e0) : "r"(h0));
            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e1) : "r"(h1));
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(sB1h + bOff + (p2 * 2 + 1) * 8 + q * 2);
            asm("fma.rn.f16x2 %0, %1, %2, %3;\n max.f16x2 %0, %0, %4;\n" : "=r"(h0) : "r"(u[2 * (c8 + 1)]),     "r"(s1mH), "r"(b1), "r"(z0));
            asm("fma.rn.f16x2 %0, %1, %2, %3;\n max.f16x2 %0, %0, %4;\n" : "=r"(h1) : "r"(u[2 * (c8 + 1) + 1]), "r"(s1mH), "r"(b1), "r"(z0));
            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e2) : "r"(h0));
            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e3) : "r"(h1));
            aPack[k2][2 * p2]     = (uint32_t)e0 | ((uint32_t)e2 << 16);
            aPack[k2][2 * p2 + 1] = (uint32_t)e1 | ((uint32_t)e3 << 16);
          }
        }
      };
      auto issueW1Half = [&](uint32_t addr) __attribute__((always_inline)) {
        const uint64_t dw1 = desc128(addr);
        const uint32_t wlo = (uint32_t)dw1, whi = (uint32_t)(dw1 >> 32);
        wgFence();
        mmaUpE8_f16<0,          0,          0>(up, xlo, xhi, wlo, whi);
        mmaUpE8_f16<32,         32,         1>(up, xlo, xhi, wlo, whi);
        mmaUpE8_f16<64,         64,         1>(up, xlo, xhi, wlo, whi);
        mmaUpE8_f16<96,         96,         1>(up, xlo, xhi, wlo, whi);
        mmaUpE8_f16<24576,      16384,      1>(up, xlo, xhi, wlo, whi);
        mmaUpE8_f16<24576 + 32, 16384 + 32, 1>(up, xlo, xhi, wlo, whi);
        mmaUpE8_f16<24576 + 64, 16384 + 64, 1>(up, xlo, xhi, wlo, whi);
        mmaUpE8_f16<24576 + 96, 16384 + 96, 1>(up, xlo, xhi, wlo, whi);
        wgCommit();
      };
      auto stepHcE8 = [&](int hc, auto hasPrevTag) __attribute__((always_inline)) {
        constexpr bool HAS_PREV = decltype(hasPrevTag)::value;
        const uint32_t ph = (uW >> 1) & 1u;
        uW += 2u;
        barWaitU(barU + (L::B_WFULL + 0) * 8, ph);
        issueW1Half(smu + L::OFF_W);
        if constexpr (HAS_PREV) {
          wgWait1();
          fenceU(aPack[0]); fenceU(aPack[1]);
          asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
          if (wiw == 0 && lane == 0) barArriveU(barU + (L::B_WEMPTY + 1) * 8);
        }
        wgWait0();
        fenceU(up);
        quantE8Half(up, hc * L::BH);

        barWaitU(barU + (L::B_WFULL + 1) * 8, ph);
        fenceU(aPack[0]); fenceU(aPack[1]);
        fenceU(outH);
        wgFence();
        mmaDownE8_f16<0> (outH, aPack[0][0], aPack[0][1], aPack[0][2], aPack[0][3], w2lo, w2hi);
        mmaDownE8_f16<32>(outH, aPack[1][0], aPack[1][1], aPack[1][2], aPack[1][3], w2lo, w2hi);
        wgCommit();

        issueW1Half(smu + L::OFF_W + 8192u);
        wgWait1();
        fenceU(aPack[0]); fenceU(aPack[1]);
        wgWait0();
        fenceU(up);
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
        if (wiw == 0 && lane == 0) {
          barArriveU(barU + (L::B_WEMPTY + 0) * 8);
          if (hc == L::NHC - 1) barArriveU(barU + L::B_XEMPTY * 8);
        }
        quantE8Half(up, hc * L::BH + 64);
        fenceU(aPack[0]); fenceU(aPack[1]);
        fenceU(outH);
        wgFence();
        mmaDownE8_f16<64>(outH, aPack[0][0], aPack[0][1], aPack[0][2], aPack[0][3], w2lo, w2hi);
        mmaDownE8_f16<96>(outH, aPack[1][0], aPack[1][1], aPack[1][2], aPack[1][3], w2lo, w2hi);
        wgCommit();
      };

      stepHcE8(0, std::integral_constant<bool, false>{});
#pragma unroll 1
      for (int hc = 1; hc < L::NHC; ++hc) {
        stepHcE8(hc, std::integral_constant<bool, true>{});
      }

      wgWait0();
      fenceU(outH);
      fenceU(aPack[0]); fenceU(aPack[1]);
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
      if (wiw == 0 && lane == 0) barArriveU(barU + (L::B_WEMPTY + 1) * 8);

#pragma unroll
      for (int i = 0; i < 64; ++i) ovfH = habsMax2(ovfH, outH[i]);

      uint32_t resBase = smu + (uint32_t)(cw * 32768) + (uint32_t)(((wiw * 16 + g) << 7) + (q << 2));
      uint32_t b2Base  = smu + L::OFF_B2 + (uint32_t)(q << 3);
      asm volatile("" : "+r"(resBase), "+r"(b2Base));
#pragma unroll
      for (int cIn = 0; cIn < 8; ++cIn) {
        const uint32_t colBase = resBase + (uint32_t)((cIn ^ g) << 4);
#pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
          const int c8 = ch * 8 + cIn;
          const float2 bv = ldS64f2(b2Base + (uint32_t)(c8 * 32));
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint32_t addr = colBase + (uint32_t)(ch * 8192 + h * 1024);
            const uint32_t raw = ldS32(addr);
            const float2 ov = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw));
            const float2 yv = __half22float2(*reinterpret_cast<const half2*>(&outH[c8 * 2 + h]));
            const __nv_bfloat162 nv = __floats2bfloat162_rn(ov.x + yv.x * p.s2 + bv.x, ov.y + yv.y * p.s2 + bv.y);
            stS32(addr, *reinterpret_cast<const uint32_t*>(&nv));
          }
        }
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
      if (wiw == 0 && lane == 0) {
        const int r0 = unit * 64;
        const uint32_t resWgU = smu + (uint32_t)(cw * 32768);
#pragma unroll
        for (int ch = 0; ch < 4; ++ch)
          tmaStore3U(&p.tm_msa, resWgU + (uint32_t)ch * 8192u, ch * 64, r0);
        tmaCommit();
        tmaWaitRead0();
        barArriveU(barU + (L::B_REMPTY + cw) * 8u);
      }
    }
  }

  if (hOvfBad(ovfH) && p.pvOvf) atomicExch(p.pvOvf, 1u);
#else
  if (threadIdx.x == 0) __trap();
#endif
}

static void setSmem(const void* fn, int bytes, const char* name) {
  cudaError_t err = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
  if (err != cudaSuccess) {
    fprintf(stderr, "coltr90_e8 cudaFuncSetAttribute(%s, %d) failed: %s\n", name, bytes, cudaGetErrorString(err));
    exit(1);
  }
}

void tu_launchE8Hacc(const Params* p, int sms, cudaStream_t stream) {
  static LF_TLS bool ready = false;
  if (!ready) { setSmem((const void*)colTr90E8HaccK, LayColTrE8::SMEM, "colTr90E8HaccK"); ready = true; }
  const unsigned grid = (unsigned)std::min(p->tiles, sms);
  Params q = *p;
  q.units = (int)((q.rows + 63) / 64);
#if LF_AF2_LASTROUND
  q.full = q.tiles - q.tiles % (int)grid;
  if (3 * q.full > q.units) q.full -= (int)grid;
  if (q.full < 0) q.full = 0;
#else
  q.full = q.tiles;
#endif
  colTr90E8HaccK<<<grid, LayColTrE8::NTHR, LayColTrE8::SMEM, stream>>>(q);
}

}  // namespace coltr90_e8
#endif
