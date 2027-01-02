// msapwa90.cuh - Hopper (sm_90a) e4m3 MSA pair-weighted averaging stack for AF3 / Boltz-2 / Chai-1 / Protenix-2 / OpenDDE.
// Replaces layerNorm + vg GEMM + scaleRows + msaVToHeads + batched W_h V_h GEMM + msaFromHeads + outputProjection with
// three Hopper wgmma/TMA kernels over compact 1-byte head-major intermediates (3 B/elem vs 10 B/elem -> 3.3x less traffic):
//   1. msaVg8K:  (optional LayerNorm) + V/Gate f16 wgmma (per-channel scale absorbed in W_v, exact 0-clip) ->
//                v8 [8][S*32][n_pad] e4m3 (K-major for TMA) + sig8 [8][S][n][32] uint8 (round(sigmoid*255), contiguous)
//   2. pwa90K:   TMA 2D + e4m3 wgmma (resident V in SMEM for n <= 1024, streaming for n > 1024) + overlapped sig8 load ->
//                out8 [8][S][n][32] e4m3 (contiguous)
//   3. msaOut8K: e4m3 wgmma over out8 against W_out/colScaleV -> residual f32 add into t.msa.
#pragma once
#include "h90_api.h"
#include "kshard.h"
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <map>
#include <type_traits>

namespace mpwa90 {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define LF_MPWA90 1
#else
#define LF_MPWA90 0
#endif

#ifndef LF_MPWA_WS
#define LF_MPWA_WS 1
#endif

#ifndef LF_MPWA_STREAM_WS
#define LF_MPWA_STREAM_WS 0
#endif

#ifndef LF_MPWA_FLAT_OUT
#define LF_MPWA_FLAT_OUT 1
#endif

#ifndef LF_MPWA_SIG_HOIST
#define LF_MPWA_SIG_HOIST 0
#endif
#if LF_MPWA_SIG_HOIST != 0 && LF_MPWA_SIG_HOIST != 1
#error "LF_MPWA_SIG_HOIST must be 0 or 1"
#endif

#ifndef LF_MPWA_RESV_128
#define LF_MPWA_RESV_128 1
#endif
#if LF_MPWA_RESV_128 != 0 && LF_MPWA_RESV_128 != 1
#error "LF_MPWA_RESV_128 must be 0 or 1"
#endif

#ifndef LF_MPWA_STREAM_BM384
// Preserve the explicit BM=256 comparison. Otherwise use BM=384 only for >20 chunks.
#define LF_MPWA_STREAM_BM384 (!LF_MPWA_STREAM_WS)
#endif
#if LF_MPWA_STREAM_BM384 != 0 && LF_MPWA_STREAM_BM384 != 1
#error "LF_MPWA_STREAM_BM384 must be 0 or 1"
#endif

#ifndef LF_MPWA_RESV8_11
#define LF_MPWA_RESV8_11 0
#endif
#if LF_MPWA_RESV8_11 != 0 && LF_MPWA_RESV8_11 != 1
#error "LF_MPWA_RESV8_11 must be 0 or 1"
#endif

// Only the output projection sees dense [8][sc][n][32] heads and independent
// residual rows. Tile sc*n together, with one 64-row tail per chunk. Each CTA
// stages W before its two warpgroups check for work, so omit empty CTAs too.
inline int outputGrid(int sm, int Cm, int sc, int n) {
  const int grid = sm * (Cm == 64 ? 3 : 2);
  return LF_MPWA_FLAT_OUT ? (int)std::min<size_t>(grid, ((size_t)sc * n + 127) / 128) : grid;
}

#define MP90_DEVI __device__ __forceinline__

#if LF_MPWA90
MP90_DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
MP90_DEVI void mbar_init(uint64_t* b, uint32_t c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(smem_u32(b)), "r"(c) : "memory"); }
MP90_DEVI void fence_barrier_init() { asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
MP90_DEVI void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
MP90_DEVI void mbar_expect(uint64_t* b, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}
MP90_DEVI void mbar_arrive(uint64_t* b) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(smem_u32(b)) : "memory");
}
MP90_DEVI void mbar_wait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok)
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(smem_u32(b)), "r"(phase) : "memory");
}
MP90_DEVI void tma_load_2d(void* dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
               :: "r"(smem_u32(dst)), "l"(m), "r"(smem_u32(bar)), "r"(c0), "r"(c1) : "memory");
}
MP90_DEVI uint64_t desc_sw128(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
MP90_DEVI void wgmma_fence64(float (&d)[64]) {
  asm volatile(""
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
      "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]));
}
MP90_DEVI void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
MP90_DEVI void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
MP90_DEVI void wgmma_wait1() { asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); }
MP90_DEVI void wgmma_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
MP90_DEVI void named_bar_sync(int id, int n) { __syncwarp(); asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
MP90_DEVI float tanhf_(float x) { float y; asm("tanh.approx.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }
MP90_DEVI float sigm255(float g) { return fmaf(127.5f, tanhf_(0.5f * g), 127.5f); }
MP90_DEVI float sigm1(float g) { return fmaf(0.5f, tanhf_(0.5f * g), 0.5f); }
MP90_DEVI uint8_t pack_e4m3_1(float a) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(0.f), "f"(a));
  return (uint8_t)(r & 0xffu);
}
MP90_DEVI uint16_t pack_e4m3x2(float a, float b) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(b), "f"(a));
  return r;
}
MP90_DEVI uint32_t pack_h2(float lo, float hi) {
  uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
MP90_DEVI int sw128(int r, int q) { return r * 128 + ((q ^ (r & 7)) << 4); }

template <int SD>
MP90_DEVI void wgmma_ss_n64k16_f16(float (&d)[32], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 0, 1, 1, 0, 0;\n"
      : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),
        "=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),
        "=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),
        "=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31])
      : "l"(da), "l"(db));
  } else {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 1, 1, 1, 0, 0;\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
        "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
        "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
        "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
      : "l"(da), "l"(db));
  }
}

template <int SD>
MP90_DEVI void wgmma_ss_n128k16_f16(float (&d)[64], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 0, 1, 1, 0, 0;\n"
      : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),
        "=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),
        "=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),
        "=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31]),
        "=f"(d[32]),"=f"(d[33]),"=f"(d[34]),"=f"(d[35]),"=f"(d[36]),"=f"(d[37]),"=f"(d[38]),"=f"(d[39]),
        "=f"(d[40]),"=f"(d[41]),"=f"(d[42]),"=f"(d[43]),"=f"(d[44]),"=f"(d[45]),"=f"(d[46]),"=f"(d[47]),
        "=f"(d[48]),"=f"(d[49]),"=f"(d[50]),"=f"(d[51]),"=f"(d[52]),"=f"(d[53]),"=f"(d[54]),"=f"(d[55]),
        "=f"(d[56]),"=f"(d[57]),"=f"(d[58]),"=f"(d[59]),"=f"(d[60]),"=f"(d[61]),"=f"(d[62]),"=f"(d[63])
      : "l"(da), "l"(db));
  } else {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
        "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
        "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
        "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
        "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
        "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
        "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
        "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63])
      : "l"(da), "l"(db));
  }
}

template <int SD>
MP90_DEVI void wgmma_ss_n64k32_e4m3(float (&d)[32], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, %34, 1, 1;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
    : "l"(da), "l"(db), "n"(SD));
}

template <int SD>
MP90_DEVI void wgmma_ss_n128k32_e4m3(float (&d)[64], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 0, 1, 1;\n"
      : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),
        "=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),
        "=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),
        "=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31]),
        "=f"(d[32]),"=f"(d[33]),"=f"(d[34]),"=f"(d[35]),"=f"(d[36]),"=f"(d[37]),"=f"(d[38]),"=f"(d[39]),
        "=f"(d[40]),"=f"(d[41]),"=f"(d[42]),"=f"(d[43]),"=f"(d[44]),"=f"(d[45]),"=f"(d[46]),"=f"(d[47]),
        "=f"(d[48]),"=f"(d[49]),"=f"(d[50]),"=f"(d[51]),"=f"(d[52]),"=f"(d[53]),"=f"(d[54]),"=f"(d[55]),
        "=f"(d[56]),"=f"(d[57]),"=f"(d[58]),"=f"(d[59]),"=f"(d[60]),"=f"(d[61]),"=f"(d[62]),"=f"(d[63])
      : "l"(da), "l"(db));
  } else {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1;\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
        "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
        "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
        "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
        "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
        "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
        "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
        "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63])
      : "l"(da), "l"(db));
  }
}
#endif

// Device weight packer: pre-scales W_v columns by colScaleV[c] = 16 / std(gamma * W_v[:,c]) and divides W_out rows by
// colScaleV[c], swizzling W_v / W_g (f16 SW128B) and W_out (e4m3 SW128B) on device with zero host sync.
template <int CM>
__global__ void packMsaWeightsK(const float* __restrict__ Wv, const float* __restrict__ Wg,
                                const float* __restrict__ Wout, const float* __restrict__ gamma,
                                half* __restrict__ WvSw, half* __restrict__ WgSw,
                                uint8_t* __restrict__ WoutSw, float* __restrict__ dInvScale)
#if LF_OWN(0)
{
#if LF_MPWA90
  __shared__ float sRed[8];
  const int c = threadIdx.x; // 0..255
  float s2 = 0.f, maxW = 0.f;
  for (int k = 0; k < CM; ++k) {
    float w = Wv[k * 256 + c];
    float gv = gamma[k] * w;
    s2 += gv * gv;
    maxW = fmaxf(maxW, fabsf(w));
  }
  float stdc = sqrtf(s2);
  float scV = (stdc > 1e-4f) ? (16.f / stdc) : 1.f;
  // Cap scV so Wv * scV stays well inside f16 range (<= 64) and Wout / scV keeps tight dynamic range
  scV = fminf(fmaxf(scV, 0.25f), fminf(256.f, 64.f / fmaxf(maxW, 1e-4f)));
  // WGMMA gives lane t of each quad pairs at 2*t + 8*j. Swap t and j once in both input projections
  // so gate and weighted value fragments store in lane order without runtime cross-lane shuffles (H100A 1f9bf0d).
  const int dst = (c & ~30) | ((c & 6) << 2) | ((c & 24) >> 2);
  for (int kb = 0; kb < CM / 64; ++kb) {
    half* dstV = WvSw + kb * (256 * 64) + dst * 64;
    half* dstG = WgSw + kb * (256 * 64) + dst * 64;
    for (int kl = 0; kl < 64; ++kl) {
      int k = kb * 64 + kl;
      int q = kl >> 3, off = kl & 7;
      int swIdx = ((q ^ (dst & 7)) << 3) + off;
      dstV[swIdx] = __float2half_rn(Wv[k * 256 + c] * scV);
      dstG[swIdx] = __float2half_rn(Wg[k * 256 + c]);
    }
  }
  float invSc = 1.f / scV;
  float mx = 0.f;
  for (int o = 0; o < CM; ++o) mx = fmaxf(mx, fabsf(Wout[c * CM + o] * invSc));
  for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
  if ((c & 31) == 0) sRed[c >> 5] = mx;
  __syncthreads();
  if (c < 8) {
    float v = sRed[c];
    for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffu, v, off));
    if (c == 0) sRed[0] = v;
  }
  __syncthreads();
  float wMax = sRed[0];
  float wOutScale = (wMax > 1e-8f) ? (448.f / wMax) : 1.f;
  if (c == 0) *dInvScale = 1.f / wOutScale;
  int kh = c >> 7, cl = c & 127;
  int q = cl >> 4, off = cl & 15;
  float mult = wOutScale * invSc;
  for (int o = 0; o < CM; ++o) {
    int swByte = kh * (CM * 128) + o * 128 + ((q ^ (o & 7)) << 4) + off;
    WoutSw[swByte] = pack_e4m3_1(Wout[c * CM + o] * mult);
  }
#endif
}
#else
;
#endif

#if !defined(LF_MSAPWA90_TU)
// Softmax over j into e4m3 [heads][n][n_pad] scaled by 256.f (0 for n <= j < n_pad, n_pad multiple of 32).
__global__ void msaWeights8K(const float* __restrict__ flat, const float* __restrict__ keyMask,
                             float* __restrict__ wScratch, uint8_t* __restrict__ w8,
                             int n, int n_pad, int heads, bool headMajor)
#if LF_OWN(0)
{
#if LF_MPWA90
  size_t rowId = blockIdx.x;
  if (blockDim.x == 32 && n <= 256) {
    int lane = threadIdx.x;
    float rv[8];
    float mx = -INFINITY;
    if (headMajor) {
      const float* fl = flat + rowId * n;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        int j = lane + k * 32;
        if (j < n) {
          float v = fl[j] + 1e9f * (keyMask[j] - 1.f);
          rv[k] = v; mx = fmaxf(mx, v);
        }
      }
    } else {
      int h = (int)(rowId / n), i = (int)(rowId % n);
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        int j = lane + k * 32;
        if (j < n) {
          float v = flat[((size_t)i * n + j) * heads + h] + 1e9f * (keyMask[j] - 1.f);
          rv[k] = v; mx = fmaxf(mx, v);
        }
      }
    }
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      int j = lane + k * 32;
      if (j < n) { float e = expf(rv[k] - mx); rv[k] = e; s += e; }
    }
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    float inv256 = 256.f / s;
    uint8_t* o8 = w8 + rowId * n_pad;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      int j = lane + k * 32;
      if (j < n_pad) o8[j] = j < n ? pack_e4m3_1(rv[k] * inv256) : 0;
    }
    return;
  }
  extern __shared__ float srow[];
  float* out = (n <= 4096) ? srow : wScratch + rowId * n;
  __shared__ float red[8];
  float mx = -INFINITY;
  if (headMajor) {
    const float* fl = flat + rowId * n;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
      float v = fl[j] + 1e9f * (keyMask[j] - 1.f);
      out[j] = v; mx = fmaxf(mx, v);
    }
  } else {
    int h = (int)(rowId / n), i = (int)(rowId % n);
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
      float v = flat[((size_t)i * n + j) * heads + h] + 1e9f * (keyMask[j] - 1.f);
      out[j] = v; mx = fmaxf(mx, v);
    }
  }
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = mx;
  __syncthreads();
  mx = fmaxf(fmaxf(red[0], red[2]), fmaxf(red[1], red[3]));
  float s = 0.f;
  for (int j = threadIdx.x; j < n; j += blockDim.x) { float e = expf(out[j] - mx); out[j] = e; s += e; }
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  if ((threadIdx.x & 31) == 0) red[4 + (threadIdx.x >> 5)] = s;
  __syncthreads();
  float inv256 = 256.f / ((red[4] + red[6]) + (red[5] + red[7]));
  uint8_t* o8 = w8 + rowId * n_pad;
  for (int j = threadIdx.x; j < n_pad; j += blockDim.x)
    o8[j] = j < n ? pack_e4m3_1(out[j] * inv256) : 0;
#endif
}
#else
;
#endif
#endif

#if !defined(LF_AF3_MAIN_TU)
#ifndef LF_MPWA_V_STM
#define LF_MPWA_V_STM 1
#endif
#ifndef LF_MPWA90_PHASE_REG
#define LF_MPWA90_PHASE_REG 1
#endif

#if LF_MPWA90 && LF_MPWA_V_STM
// Four transposed 8x8 fragments. Lanes 8*i..8*i+7 supply the addresses
// of the eight 16-byte output rows of fragment i.
MP90_DEVI void storeV4(uint32_t addr, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n"
               :: "r"(addr), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}
#endif

// Kernel 1: msaVg8K<CM, FROM_LN, HAS_MASK>
// Persistent 2-WG CTA; W_v and W_g stay resident in SMEM.
// Writes v8 [8][S*32][n_pad] e4m3 (masked by msaMask when HAS_MASK) + sig8 [8][S][n][32] uint8.
template <int CM, bool FROM_LN, bool HAS_MASK, bool CHAI_LN = false>
__global__ void __launch_bounds__(256, CM == 64 ? 2 : 1)
msaVg8K(const float* __restrict__ msa, const half* __restrict__ lnIn,
        const float* __restrict__ gamma, const float* __restrict__ beta,
        const float* __restrict__ msaMask,
        const half* __restrict__ WvSw, const half* __restrict__ WgSw,
        uint8_t* __restrict__ v8, uint8_t* __restrict__ sig8,
        int S, int n, int n_pad)
#if LF_OWN(0)
{
#if LF_MPWA90
  constexpr int D = 32, KBLKS = CM / 64, WBYTES = KBLKS * 32768, XBYTES = KBLKS * 8192;
  extern __shared__ __align__(128) uint8_t sm[];
  uint8_t* sWv = sm;
  uint8_t* sWg = sWv + WBYTES;
  uint8_t* sX  = sWg + WBYTES;                // 2 * XBYTES
  uint8_t* sV  = sX + 2 * XBYTES;             // 2 * 10240 B, four 2560-byte head slots per WG
  float* sG    = reinterpret_cast<float*>(sV + 20480);
  float* sB    = sG + CM;

  const int tid = threadIdx.x, wg = tid >> 7, ltid = tid & 127, wiw = ltid >> 5, lane = ltid & 31;
  const int g = lane >> 2, tig = lane & 3;

  for (int i = tid; i < WBYTES / 16; i += 256)
    reinterpret_cast<uint4*>(sWv)[i] = reinterpret_cast<const uint4*>(WvSw)[i];
  for (int i = tid; i < WBYTES / 16; i += 256)
    reinterpret_cast<uint4*>(sWg)[i] = reinterpret_cast<const uint4*>(WgSw)[i];
  if constexpr (!FROM_LN) {
    if (tid < CM) { sG[tid] = gamma[tid]; sB[tid] = beta[tid]; }
  }
  fence_proxy_async();
  __syncthreads();

  uint8_t* myX = sX + wg * XBYTES;
  uint8_t* myV = sV + wg * 10240;
  const uint32_t xU = smem_u32(myX);
  const uint32_t wvU = smem_u32(sWv), wgU = smem_u32(sWg);
  const int jt = (n + 63) >> 6;
  const int totalTiles = S * jt;
  const int nWGs = gridDim.x * 2;
  const int wgId = blockIdx.x * 2 + wg;

  const int lnRow = ltid >> 1, lnHalf = ltid & 1;
  const int r0 = wiw * 16 + g, r1 = r0 + 8;
  const int eOut = ltid >> 2, qOut = ltid & 3;

  for (int tile = wgId; tile < totalTiles; tile += nWGs) {
    const int s = tile / jt, j0 = (tile % jt) * 64;
    const int jAbs = j0 + lnRow;

    if constexpr (FROM_LN) {
      // Read pre-LayerNormed f16 rows directly into SW128B myX
      if (jAbs < n) {
        const uint4* src = reinterpret_cast<const uint4*>(lnIn + ((size_t)s * n + jAbs) * CM);
#pragma unroll
        for (int kb = 0; kb < KBLKS; ++kb) {
          uint8_t* xDst = myX + kb * 8192;
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            int gIdx = lnHalf * 4 + q;
            *reinterpret_cast<uint4*>(xDst + sw128(lnRow, gIdx)) = __ldg(src + kb * 8 + gIdx);
          }
        }
      } else {
        uint4 z = make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int kb = 0; kb < KBLKS; ++kb) {
          uint8_t* xDst = myX + kb * 8192;
#pragma unroll
          for (int q = 0; q < 4; ++q)
            *reinterpret_cast<uint4*>(xDst + sw128(lnRow, lnHalf * 4 + q)) = z;
        }
      }
    } else if constexpr (CHAI_LN) {
      static_assert(CM == 64 && HAS_MASK);
      constexpr int LANES = 8;
      // Preserve layerNormK<...,64>'s xor tree, including the per-lane sum of squares.
      constexpr int N = 64 / LANES;
      const int col = lane % LANES;
#pragma unroll
      for (int i = 0; i < LANES/2; ++i) {
        const int row = wiw * 16 + i * (32 / LANES) + lane / LANES;
        const bool valid = j0 + row < n;
        float v[N], sum[N/2], ss[N/2];
#pragma unroll
        for (int k = 0; k < N; ++k)
          v[k] = valid ? msa[((size_t)s * n + j0 + row) * 64 + col + k * LANES] : 0.f;
#pragma unroll
        for (int k = 0; k < N/2; ++k) {
          sum[k] = v[k] + v[k + N/2];
          ss[k] = fmaf(v[k + N/2], v[k + N/2], v[k] * v[k]);
        }
#pragma unroll
        for (int d = N/4; d; d >>= 1) {
#pragma unroll
          for (int k = 0; k < d; ++k) { sum[k] += sum[k+d]; ss[k] += ss[k+d]; }
        }
#pragma unroll
        for (int d = LANES/2; d; d >>= 1) {
          sum[0] += __shfl_xor_sync(~0u, sum[0], d);
          ss[0] += __shfl_xor_sync(~0u, ss[0], d);
        }
        const float mean = sum[0] / 64;
        const float inv = rsqrtf(fmaxf(ss[0] / 64 - mean * mean, 0.f) + 1e-5f);
#pragma unroll
        for (int k = 0; k < N; ++k) {
          const int c = col + k * LANES;
          const float x = fmaf((v[k] - mean) * inv, sG[c], sB[c]);
          *reinterpret_cast<half*>(myX + sw128(row, c >> 3) + 2 * (c & 7)) = __float2half_rn(valid ? x : 0.f);
        }
      }
    } else {
      // Fused LayerNorm directly from f32 t.msa
      constexpr int PER = CM / 2; // 32 or 64 floats per thread
      const int cBase = lnHalf * PER;
      float xv[PER];
      float sum = 0.f, sq = 0.f;
      if (jAbs < n) {
        const float4* src = reinterpret_cast<const float4*>(msa + ((size_t)s * n + jAbs) * CM + cBase);
#pragma unroll
        for (int i = 0; i < PER / 4; ++i) {
          float4 f = __ldg(src + i);
          xv[i*4+0] = f.x; xv[i*4+1] = f.y; xv[i*4+2] = f.z; xv[i*4+3] = f.w;
          sum += f.x + f.y + f.z + f.w;
          sq  += f.x*f.x + f.y*f.y + f.z*f.z + f.w*f.w;
        }
      } else {
#pragma unroll
        for (int i = 0; i < PER; ++i) xv[i] = 0.f;
      }
      sum += __shfl_xor_sync(0xffffffffu, sum, 1);
      sq  += __shfl_xor_sync(0xffffffffu, sq, 1);
      float mean = sum * (1.f / (float)CM);
      float inv = rsqrtf(fmaxf(sq * (1.f / (float)CM) - mean * mean, 0.f) + 1e-5f);
#pragma unroll
      for (int q = 0; q < PER / 8; ++q) {
        int cc = cBase + q * 8;
        int kb = cc >> 6;
        int gIdx = (cc & 63) >> 3;
        uint4 v;
        if (jAbs < n) {
          float* p = xv + q * 8;
          v.x = pack_h2(fmaf((p[0] - mean) * inv, sG[cc+0], sB[cc+0]), fmaf((p[1] - mean) * inv, sG[cc+1], sB[cc+1]));
          v.y = pack_h2(fmaf((p[2] - mean) * inv, sG[cc+2], sB[cc+2]), fmaf((p[3] - mean) * inv, sG[cc+3], sB[cc+3]));
          v.z = pack_h2(fmaf((p[4] - mean) * inv, sG[cc+4], sB[cc+4]), fmaf((p[5] - mean) * inv, sG[cc+5], sB[cc+5]));
          v.w = pack_h2(fmaf((p[6] - mean) * inv, sG[cc+6], sB[cc+6]), fmaf((p[7] - mean) * inv, sG[cc+7], sB[cc+7]));
        } else {
          v = make_uint4(0, 0, 0, 0);
        }
        *reinterpret_cast<uint4*>(myX + kb * 8192 + sw128(lnRow, gIdx)) = v;
      }
    }
    fence_proxy_async();
    named_bar_sync(1 + wg, 128);

    const bool ok0 = j0 + r0 < n, ok1 = j0 + r1 < n;
    const bool qValid = (j0 + qOut * 16) < n_pad;
    float m0 = 1.f, m1 = 1.f;
    if constexpr (HAS_MASK) {
      if (ok0) m0 = __ldg(msaMask + (size_t)s * n + j0 + r0);
      if (ok1) m1 = __ldg(msaMask + (size_t)s * n + j0 + r1);
    }

    // 1. V projection -> e4m3 transposed to [8][S*32][n_pad]
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      float acc[64];
      const uint32_t w0 = wvU + (uint32_t)(half * 16384);
      wgmma_fence();
      wgmma_ss_n128k16_f16<0>(acc, desc_sw128(xU),      desc_sw128(w0));
      wgmma_ss_n128k16_f16<1>(acc, desc_sw128(xU + 32), desc_sw128(w0 + 32));
      wgmma_ss_n128k16_f16<1>(acc, desc_sw128(xU + 64), desc_sw128(w0 + 64));
      wgmma_ss_n128k16_f16<1>(acc, desc_sw128(xU + 96), desc_sw128(w0 + 96));
      if constexpr (CM == 128) {
        const uint32_t w1 = wvU + 32768u + (uint32_t)(half * 16384);
        const uint32_t x1 = xU + 8192u;
        wgmma_ss_n128k16_f16<1>(acc, desc_sw128(x1),      desc_sw128(w1));
        wgmma_ss_n128k16_f16<1>(acc, desc_sw128(x1 + 32), desc_sw128(w1 + 32));
        wgmma_ss_n128k16_f16<1>(acc, desc_sw128(x1 + 64), desc_sw128(w1 + 64));
        wgmma_ss_n128k16_f16<1>(acc, desc_sw128(x1 + 96), desc_sw128(w1 + 96));
      }
      wgmma_commit();
      wgmma_wait0();
#pragma unroll
      for (int lh = 0; lh < 4; ++lh) {
        const int b = lh * 16;
        uint8_t* dst = myV + lh * 2560;
        uint16_t p0, p1, p2, p3, q0, q1, q2, q3;
        if constexpr (HAS_MASK) {
          p0 = ok0 ? pack_e4m3x2(acc[b+0]*m0,  acc[b+1]*m0)  : 0;
          p1 = ok0 ? pack_e4m3x2(acc[b+4]*m0,  acc[b+5]*m0)  : 0;
          p2 = ok0 ? pack_e4m3x2(acc[b+8]*m0,  acc[b+9]*m0)  : 0;
          p3 = ok0 ? pack_e4m3x2(acc[b+12]*m0, acc[b+13]*m0) : 0;
          q0 = ok1 ? pack_e4m3x2(acc[b+2]*m1,  acc[b+3]*m1)  : 0;
          q1 = ok1 ? pack_e4m3x2(acc[b+6]*m1,  acc[b+7]*m1)  : 0;
          q2 = ok1 ? pack_e4m3x2(acc[b+10]*m1, acc[b+11]*m1) : 0;
          q3 = ok1 ? pack_e4m3x2(acc[b+14]*m1, acc[b+15]*m1) : 0;
        } else {
          p0 = ok0 ? pack_e4m3x2(acc[b+0],  acc[b+1])  : 0;
          p1 = ok0 ? pack_e4m3x2(acc[b+4],  acc[b+5])  : 0;
          p2 = ok0 ? pack_e4m3x2(acc[b+8],  acc[b+9])  : 0;
          p3 = ok0 ? pack_e4m3x2(acc[b+12], acc[b+13]) : 0;
          q0 = ok1 ? pack_e4m3x2(acc[b+2],  acc[b+3])  : 0;
          q1 = ok1 ? pack_e4m3x2(acc[b+6],  acc[b+7])  : 0;
          q2 = ok1 ? pack_e4m3x2(acc[b+10], acc[b+11]) : 0;
          q3 = ok1 ? pack_e4m3x2(acc[b+14], acc[b+15]) : 0;
        }
#if LF_MPWA_V_STM
        // A b16 element holds one channel at token g and g+8, in that order.
        // Pad each pair of channels by one vector, so eight consecutive
        // channels and the eight vectors in a pair both span all banks.
        storeV4(smem_u32(dst + (4 * lane + (lane >> 1) + wiw) * 16),
                __byte_perm(p0, q0, 0x5140), __byte_perm(p1, q1, 0x5140),
                __byte_perm(p2, q2, 0x5140), __byte_perm(p3, q3, 0x5140));
#else
        dst[(tig*2 +  0) * 80 + r0] = p0 & 0xffu; dst[(tig*2 +  1) * 80 + r0] = p0 >> 8;
        dst[(tig*2 +  8) * 80 + r0] = p1 & 0xffu; dst[(tig*2 +  9) * 80 + r0] = p1 >> 8;
        dst[(tig*2 + 16) * 80 + r0] = p2 & 0xffu; dst[(tig*2 + 17) * 80 + r0] = p2 >> 8;
        dst[(tig*2 + 24) * 80 + r0] = p3 & 0xffu; dst[(tig*2 + 25) * 80 + r0] = p3 >> 8;
        dst[(tig*2 +  0) * 80 + r1] = q0 & 0xffu; dst[(tig*2 +  1) * 80 + r1] = q0 >> 8;
        dst[(tig*2 +  8) * 80 + r1] = q1 & 0xffu; dst[(tig*2 +  9) * 80 + r1] = q1 >> 8;
        dst[(tig*2 + 16) * 80 + r1] = q2 & 0xffu; dst[(tig*2 + 17) * 80 + r1] = q2 >> 8;
        dst[(tig*2 + 24) * 80 + r1] = q3 & 0xffu; dst[(tig*2 + 25) * 80 + r1] = q3 >> 8;
#endif
      }
      named_bar_sync(1 + wg, 128);
      if (qValid) {
#pragma unroll
        for (int lh = 0; lh < 4; ++lh) {
#if LF_MPWA_V_STM
          uint4 vOut = reinterpret_cast<const uint4*>(myV + lh * 2560)[ltid + (ltid >> 3)];
          // Restore contiguous token order before the original coalesced store.
          vOut = make_uint4(__byte_perm(vOut.x, vOut.y, 0x6420), __byte_perm(vOut.z, vOut.w, 0x6420),
                            __byte_perm(vOut.x, vOut.y, 0x7531), __byte_perm(vOut.z, vOut.w, 0x7531));
#else
          uint4 vOut = *reinterpret_cast<const uint4*>(myV + lh * 2560 + eOut * 80 + qOut * 16);
#endif
          *reinterpret_cast<uint4*>(v8 + (((size_t)(half * 4 + lh) * S + s) * D + eOut) * n_pad + j0 + qOut * 16) = vOut;
        }
      }
      if (half == 0) named_bar_sync(1 + wg, 128);
    }

    // 2. Gate projection -> sigmoid(gate)*255 -> uint8 [8][S][n][32] (never masked by chaiMask)
    const int iAbs0 = j0 + r0, iAbs1 = j0 + r1;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      float acc[64];
      const uint32_t w0 = wgU + (uint32_t)(half * 16384);
      wgmma_fence();
      wgmma_ss_n128k16_f16<0>(acc, desc_sw128(xU),      desc_sw128(w0));
      wgmma_ss_n128k16_f16<1>(acc, desc_sw128(xU + 32), desc_sw128(w0 + 32));
      wgmma_ss_n128k16_f16<1>(acc, desc_sw128(xU + 64), desc_sw128(w0 + 64));
      wgmma_ss_n128k16_f16<1>(acc, desc_sw128(xU + 96), desc_sw128(w0 + 96));
      if constexpr (CM == 128) {
        const uint32_t w1 = wgU + 32768u + (uint32_t)(half * 16384);
        const uint32_t x1 = xU + 8192u;
        wgmma_ss_n128k16_f16<1>(acc, desc_sw128(x1),      desc_sw128(w1));
        wgmma_ss_n128k16_f16<1>(acc, desc_sw128(x1 + 32), desc_sw128(w1 + 32));
        wgmma_ss_n128k16_f16<1>(acc, desc_sw128(x1 + 64), desc_sw128(w1 + 64));
        wgmma_ss_n128k16_f16<1>(acc, desc_sw128(x1 + 96), desc_sw128(w1 + 96));
      }
      wgmma_commit();
      wgmma_wait0();
#pragma unroll
      for (int lh = 0; lh < 4; ++lh) {
        const int b = lh * 16, h = half * 4 + lh;
        if (ok0) {
          uint32_t s0 = (uint32_t)__float2uint_rn(sigm255(acc[b+0]))  | ((uint32_t)__float2uint_rn(sigm255(acc[b+1]))  << 8);
          uint32_t s1 = (uint32_t)__float2uint_rn(sigm255(acc[b+4]))  | ((uint32_t)__float2uint_rn(sigm255(acc[b+5]))  << 8);
          uint32_t s2 = (uint32_t)__float2uint_rn(sigm255(acc[b+8]))  | ((uint32_t)__float2uint_rn(sigm255(acc[b+9]))  << 8);
          uint32_t s3 = (uint32_t)__float2uint_rn(sigm255(acc[b+12])) | ((uint32_t)__float2uint_rn(sigm255(acc[b+13])) << 8);
          uint2 out = make_uint2(s0 | (s1 << 16), s2 | (s3 << 16));
          *reinterpret_cast<uint2*>(sig8 + (((size_t)h * S + s) * n + iAbs0) * D + tig * 8) = out;
        }
        if (ok1) {
          uint32_t s0 = (uint32_t)__float2uint_rn(sigm255(acc[b+2]))  | ((uint32_t)__float2uint_rn(sigm255(acc[b+3]))  << 8);
          uint32_t s1 = (uint32_t)__float2uint_rn(sigm255(acc[b+6]))  | ((uint32_t)__float2uint_rn(sigm255(acc[b+7]))  << 8);
          uint32_t s2 = (uint32_t)__float2uint_rn(sigm255(acc[b+10])) | ((uint32_t)__float2uint_rn(sigm255(acc[b+11])) << 8);
          uint32_t s3 = (uint32_t)__float2uint_rn(sigm255(acc[b+14])) | ((uint32_t)__float2uint_rn(sigm255(acc[b+15])) << 8);
          uint2 out = make_uint2(s0 | (s1 << 16), s2 | (s3 << 16));
          *reinterpret_cast<uint2*>(sig8 + (((size_t)h * S + s) * n + iAbs1) * D + tig * 8) = out;
        }
      }
    }
    named_bar_sync(1 + wg, 128);
  }
#endif
}
#else
;
#endif

struct PwaParams {
  CUtensorMap tmW;     // [heads*n][n_pad] e4m3, box {128, 128}
  CUtensorMap tmV;     // [heads*S*32][n_pad] e4m3, box {128, 128}
  const uint8_t* sig8; // [heads][S][n][32] uint8
  uint8_t* out8;       // [heads][S][n][32] e4m3
  int S, n, heads;
  float scale;         // 1 / (256 * 255)
};

// Kernel 2a: pwa90ResV_K (n <= 1024, V stays resident in SMEM across all ti tiles!)
__global__ void __launch_bounds__(256, 2)
pwa90ResV_K(const __grid_constant__ PwaParams p, int chunks)
#if LF_OWN(0)
{
#if LF_MPWA90
  constexpr int BM = 128, BN = 128, BK = 128, D = 32, SG = BN / D;
  constexpr int ABYTES = BM * BK, BBYTES = BN * BK;
  extern __shared__ __align__(128) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sA + 2 * ABYTES;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sB + chunks * BBYTES);
  uint64_t* barV = bars + 2;

  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3;
  const int it = (p.n + BM - 1) / BM;
  const int h = blockIdx.x % p.heads;
  const int sg = blockIdx.x / p.heads;
  const int s0 = sg * SG;
  const int vRowBase = (h * p.S + s0) * D;

  if (tid == 0) {
    mbar_init(bars + 0, 1); mbar_init(bars + 1, 1); mbar_init(barV, 1);
    fence_barrier_init();
    mbar_expect(barV, (uint32_t)(chunks * BBYTES));
    for (int c = 0; c < chunks; ++c)
      tma_load_2d(sB + c * BBYTES, &p.tmV, barV, c * BK, vRowBase);
    mbar_expect(bars + 0, ABYTES);
    tma_load_2d(sA, &p.tmW, bars + 0, 0, h * p.n);
  }
  __syncthreads();
  mbar_wait(barV, 0);

#if LF_MPWA90_PHASE_REG
  uint32_t aPhaseMask = 0u;
#else
  uint32_t aPhase[2] = {0, 0};
#endif
  int aSlot = 0;
  const uint32_t sA_u = smem_u32(sA) + (uint32_t)(wg * 64 * BK);
  const uint32_t sB_u = smem_u32(sB);

  for (int ti = 0; ti < it; ++ti) {
    const int i0 = ti * BM;
    const int wRowBase = h * p.n + i0;
    const int r0 = i0 + wg * 64 + wiw * 16 + g, r1 = r0 + 8;

    float acc[64];
    {
      int cur = aSlot & 1;
#if LF_MPWA90_PHASE_REG
      mbar_wait(bars + cur, (aPhaseMask >> cur) & 1u);
      aPhaseMask ^= (1u << cur);
#else
      mbar_wait(bars + cur, aPhase[cur]);
      aPhase[cur] ^= 1;
#endif
      if (tid == 0) {
        int nxt = cur ^ 1;
        if (chunks > 1) {
          mbar_expect(bars + nxt, ABYTES);
          tma_load_2d(sA + nxt * ABYTES, &p.tmW, bars + nxt, BK, wRowBase);
        } else if (ti + 1 < it) {
          mbar_expect(bars + nxt, ABYTES);
          tma_load_2d(sA + nxt * ABYTES, &p.tmW, bars + nxt, 0, h * p.n + (ti + 1) * BM);
        }
      }
      const uint32_t a0 = sA_u + (uint32_t)(cur * ABYTES);
      const uint32_t b0 = sB_u;
      wgmma_fence();
      wgmma_ss_n128k32_e4m3<0>(acc, desc_sw128(a0),      desc_sw128(b0));
      wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
      wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
      wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
      wgmma_commit();
      aSlot++;
    }
    for (int ch = 1; ch < chunks; ++ch) {
      wgmma_wait0();
      __syncthreads();
      int cur = aSlot & 1;
#if LF_MPWA90_PHASE_REG
      mbar_wait(bars + cur, (aPhaseMask >> cur) & 1u);
      aPhaseMask ^= (1u << cur);
#else
      mbar_wait(bars + cur, aPhase[cur]);
      aPhase[cur] ^= 1;
#endif
      if (tid == 0) {
        int nxt = cur ^ 1;
        if (ch + 1 < chunks) {
          mbar_expect(bars + nxt, ABYTES);
          tma_load_2d(sA + nxt * ABYTES, &p.tmW, bars + nxt, (ch + 1) * BK, wRowBase);
        } else if (ti + 1 < it) {
          mbar_expect(bars + nxt, ABYTES);
          tma_load_2d(sA + nxt * ABYTES, &p.tmW, bars + nxt, 0, h * p.n + (ti + 1) * BM);
        }
      }
      const uint32_t a0 = sA_u + (uint32_t)(cur * ABYTES);
      const uint32_t b0 = sB_u + (uint32_t)(ch * BBYTES);
      wgmma_fence();
      wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(a0),      desc_sw128(b0));
      wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
      wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
      wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
      wgmma_commit();
      aSlot++;
    }

    uint2 sgR0[SG], sgR1[SG];
#pragma unroll
    for (int ss = 0; ss < SG; ++ss) {
      const int sAbs = s0 + ss;
      if (sAbs < p.S && r0 < p.n)
        sgR0[ss] = __ldg(reinterpret_cast<const uint2*>(p.sig8 + (((size_t)h * p.S + sAbs) * p.n + r0) * D + tig * 8));
      if (sAbs < p.S && r1 < p.n)
        sgR1[ss] = __ldg(reinterpret_cast<const uint2*>(p.sig8 + (((size_t)h * p.S + sAbs) * p.n + r1) * D + tig * 8));
    }
    wgmma_wait0();
    if (ti + 1 < it) __syncthreads();

    const float sc = p.scale;
#pragma unroll
    for (int ss = 0; ss < SG; ++ss) {
      const int sAbs = s0 + ss;
      if (sAbs >= p.S) continue;
      const int b = ss * 16;
      if (r0 < p.n) {
        const size_t baseOff = (((size_t)h * p.S + sAbs) * p.n + r0) * D;
        uint32_t g0 = sgR0[ss].x, g1 = sgR0[ss].y;
        uint16_t p0 = pack_e4m3x2(acc[b + 0]  * sc * (float)(g0 & 0xffu),        acc[b + 1]  * sc * (float)((g0 >> 8) & 0xffu));
        uint16_t p1 = pack_e4m3x2(acc[b + 4]  * sc * (float)((g0 >> 16) & 0xffu), acc[b + 5]  * sc * (float)(g0 >> 24));
        uint16_t p2 = pack_e4m3x2(acc[b + 8]  * sc * (float)(g1 & 0xffu),        acc[b + 9]  * sc * (float)((g1 >> 8) & 0xffu));
        uint16_t p3 = pack_e4m3x2(acc[b + 12] * sc * (float)((g1 >> 16) & 0xffu), acc[b + 13] * sc * (float)(g1 >> 24));
        uint2 out = make_uint2((uint32_t)p0 | ((uint32_t)p1 << 16), (uint32_t)p2 | ((uint32_t)p3 << 16));
        *reinterpret_cast<uint2*>(p.out8 + baseOff + tig * 8) = out;
      }
      if (r1 < p.n) {
        const size_t baseOff = (((size_t)h * p.S + sAbs) * p.n + r1) * D;
        uint32_t g0 = sgR1[ss].x, g1 = sgR1[ss].y;
        uint16_t p0 = pack_e4m3x2(acc[b + 2]  * sc * (float)(g0 & 0xffu),        acc[b + 3]  * sc * (float)((g0 >> 8) & 0xffu));
        uint16_t p1 = pack_e4m3x2(acc[b + 6]  * sc * (float)((g0 >> 16) & 0xffu), acc[b + 7]  * sc * (float)(g0 >> 24));
        uint16_t p2 = pack_e4m3x2(acc[b + 10] * sc * (float)(g1 & 0xffu),        acc[b + 11] * sc * (float)((g1 >> 8) & 0xffu));
        uint16_t p3 = pack_e4m3x2(acc[b + 14] * sc * (float)((g1 >> 16) & 0xffu), acc[b + 15] * sc * (float)(g1 >> 24));
        uint2 out = make_uint2((uint32_t)p0 | ((uint32_t)p1 << 16), (uint32_t)p2 | ((uint32_t)p3 << 16));
        *reinterpret_cast<uint2*>(p.out8 + baseOff + tig * 8) = out;
      }
    }
  }
#endif
}
#else
;
#endif

// Kernel 2b: pwa90StreamK (for large n > 1024, 2 ping-pong stages of A + B = 64 KB SMEM)
__global__ void __launch_bounds__(256, 2)
pwa90StreamK(const __grid_constant__ PwaParams p, int chunks)
#if LF_OWN(0)
{
#if LF_MPWA90
  constexpr int BM = 128, BN = 128, BK = 128, D = 32, SG = BN / D;
  constexpr int ABYTES = BM * BK, BBYTES = BN * BK, SBYTES = ABYTES + BBYTES;
  extern __shared__ __align__(128) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + 2 * ABYTES;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sB + 2 * BBYTES);

  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3;
  const int it = (p.n + BM - 1) / BM;
  const int h = blockIdx.x % p.heads;
  const int ti = (blockIdx.x / p.heads) % it;
  const int sg = blockIdx.x / (p.heads * it);
  const int i0 = ti * BM, s0 = sg * SG;
  const int wRowBase = h * p.n + i0, vRowBase = (h * p.S + s0) * D;

  if (tid == 0) {
    mbar_init(bars + 0, 1); mbar_init(bars + 1, 1);
    fence_barrier_init();
    mbar_expect(bars + 0, SBYTES);
    tma_load_2d(sA, &p.tmW, bars + 0, 0, wRowBase);
    tma_load_2d(sB, &p.tmV, bars + 0, 0, vRowBase);
  }
  __syncthreads();

#if LF_MPWA90_PHASE_REG
  uint32_t phaseMask = 0u;
#else
  uint32_t phase[2] = {0, 0};
#endif
  const uint32_t sA_u = smem_u32(sA) + (uint32_t)(wg * 64 * BK);
  const uint32_t sB_u = smem_u32(sB);
  float acc[64];

  {
#if LF_MPWA90_PHASE_REG
    mbar_wait(bars + 0, phaseMask & 1u); phaseMask ^= 1u;
#else
    mbar_wait(bars + 0, phase[0]); phase[0] ^= 1;
#endif
    if (tid == 0 && chunks > 1) {
      mbar_expect(bars + 1, SBYTES);
      tma_load_2d(sA + ABYTES, &p.tmW, bars + 1, BK, wRowBase);
      tma_load_2d(sB + BBYTES, &p.tmV, bars + 1, BK, vRowBase);
    }
    wgmma_fence();
    wgmma_ss_n128k32_e4m3<0>(acc, desc_sw128(sA_u),      desc_sw128(sB_u));
    wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(sA_u + 32), desc_sw128(sB_u + 32));
    wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(sA_u + 64), desc_sw128(sB_u + 64));
    wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(sA_u + 96), desc_sw128(sB_u + 96));
    wgmma_commit();
  }
  for (int ch = 1; ch < chunks; ++ch) {
    wgmma_wait0();
    __syncthreads();
    int cur = ch & 1, nxt = cur ^ 1;
#if LF_MPWA90_PHASE_REG
    mbar_wait(bars + cur, (phaseMask >> cur) & 1u); phaseMask ^= (1u << cur);
#else
    mbar_wait(bars + cur, phase[cur]); phase[cur] ^= 1;
#endif
    if (tid == 0 && ch + 1 < chunks) {
      mbar_expect(bars + nxt, SBYTES);
      tma_load_2d(sA + nxt * ABYTES, &p.tmW, bars + nxt, (ch + 1) * BK, wRowBase);
      tma_load_2d(sB + nxt * BBYTES, &p.tmV, bars + nxt, (ch + 1) * BK, vRowBase);
    }
    const uint32_t a0 = sA_u + (uint32_t)(cur * ABYTES);
    const uint32_t b0 = sB_u + (uint32_t)(cur * BBYTES);
    wgmma_fence();
    wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(a0),      desc_sw128(b0));
    wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
    wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
    wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
    wgmma_commit();
  }

  const int r0 = i0 + wg * 64 + wiw * 16 + g, r1 = r0 + 8;
  uint2 sgR0[SG], sgR1[SG];
#pragma unroll
  for (int ss = 0; ss < SG; ++ss) {
    const int sAbs = s0 + ss;
    if (sAbs < p.S && r0 < p.n)
      sgR0[ss] = __ldg(reinterpret_cast<const uint2*>(p.sig8 + (((size_t)h * p.S + sAbs) * p.n + r0) * D + tig * 8));
    if (sAbs < p.S && r1 < p.n)
      sgR1[ss] = __ldg(reinterpret_cast<const uint2*>(p.sig8 + (((size_t)h * p.S + sAbs) * p.n + r1) * D + tig * 8));
  }
  wgmma_wait0();

  const float sc = p.scale;
#pragma unroll
  for (int ss = 0; ss < SG; ++ss) {
    const int sAbs = s0 + ss;
    if (sAbs >= p.S) continue;
    const int b = ss * 16;
    if (r0 < p.n) {
      const size_t baseOff = (((size_t)h * p.S + sAbs) * p.n + r0) * D;
      uint32_t g0 = sgR0[ss].x, g1 = sgR0[ss].y;
      uint16_t p0 = pack_e4m3x2(acc[b + 0]  * sc * (float)(g0 & 0xffu),        acc[b + 1]  * sc * (float)((g0 >> 8) & 0xffu));
      uint16_t p1 = pack_e4m3x2(acc[b + 4]  * sc * (float)((g0 >> 16) & 0xffu), acc[b + 5]  * sc * (float)(g0 >> 24));
      uint16_t p2 = pack_e4m3x2(acc[b + 8]  * sc * (float)(g1 & 0xffu),        acc[b + 9]  * sc * (float)((g1 >> 8) & 0xffu));
      uint16_t p3 = pack_e4m3x2(acc[b + 12] * sc * (float)((g1 >> 16) & 0xffu), acc[b + 13] * sc * (float)(g1 >> 24));
      uint2 out = make_uint2((uint32_t)p0 | ((uint32_t)p1 << 16), (uint32_t)p2 | ((uint32_t)p3 << 16));
      *reinterpret_cast<uint2*>(p.out8 + baseOff + tig * 8) = out;
    }
    if (r1 < p.n) {
      const size_t baseOff = (((size_t)h * p.S + sAbs) * p.n + r1) * D;
      uint32_t g0 = sgR1[ss].x, g1 = sgR1[ss].y;
      uint16_t p0 = pack_e4m3x2(acc[b + 2]  * sc * (float)(g0 & 0xffu),        acc[b + 3]  * sc * (float)((g0 >> 8) & 0xffu));
      uint16_t p1 = pack_e4m3x2(acc[b + 6]  * sc * (float)((g0 >> 16) & 0xffu), acc[b + 7]  * sc * (float)(g0 >> 24));
      uint16_t p2 = pack_e4m3x2(acc[b + 10] * sc * (float)(g1 & 0xffu),        acc[b + 11] * sc * (float)((g1 >> 8) & 0xffu));
      uint16_t p3 = pack_e4m3x2(acc[b + 14] * sc * (float)((g1 >> 16) & 0xffu), acc[b + 15] * sc * (float)(g1 >> 24));
      uint2 out = make_uint2((uint32_t)p0 | ((uint32_t)p1 << 16), (uint32_t)p2 | ((uint32_t)p3 << 16));
      *reinterpret_cast<uint2*>(p.out8 + baseOff + tig * 8) = out;
    }
  }
#endif
}
#else
;
#endif

#if LF_MPWA_WS && LF_MPWA_STREAM_WS
// Kernel 2b-ws (FP8): 3-WG warp-specialized persistent pwa90Stream8WsK (BM=256, BN=128, BK=128, NST=4, h-outer L2 order, bit-exact)
__global__ void __launch_bounds__(384, 1)
pwa90Stream8WsK(const __grid_constant__ PwaParams p, int chunks, int totalTiles)
#if LF_OWN(2)
{
#if LF_MPWA90
  constexpr int BM_HALF = 128, BM = 256, BN = 128, BK = 128, D = 32, SG = BN / D, NST = 4;
  constexpr int ABYTES = BM_HALF * BK, BBYTES = BN * BK, STAGE = 2 * ABYTES + BBYTES;
  extern __shared__ __align__(128) uint8_t sm[];
  uint64_t* full = reinterpret_cast<uint64_t*>(sm + NST * STAGE);
  uint64_t* empty = full + NST;

  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int it2 = (p.n + BM - 1) / BM;
  const int nsg = (p.S + SG - 1) / SG;

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tmW), "l"(&p.tmV));
    for (int i = 0; i < NST; ++i) { mbar_init(full + i, 1); mbar_init(empty + i, 2); }
    fence_barrier_init();
  }
  __syncthreads();

  if (wg == 2) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (tid == 256) {
      int u = 0;
      for (int tile = (int)blockIdx.x; tile < totalTiles; tile += (int)gridDim.x) {
        const int ti2 = tile % it2;
        const int sg  = (tile / it2) % nsg;
        const int h   = tile / (it2 * nsg);
        const int i0 = ti2 * BM, s0 = sg * SG;
        const bool hasHi = (i0 + BM_HALF < p.n);
        const int wRow0 = h * p.n + i0, vRow0 = (h * p.S + s0) * D;
        const uint32_t tx = hasHi ? (uint32_t)STAGE : (uint32_t)(ABYTES + BBYTES);
        for (int ch = 0; ch < chunks; ++ch, ++u) {
          const int s = u & (NST - 1), lap = u >> 2;
          if (u >= NST) mbar_wait(empty + s, (uint32_t)((lap - 1) & 1));
          uint8_t* st = sm + s * STAGE;
          mbar_expect(full + s, tx);
          tma_load_2d(st,              &p.tmW, full + s, ch * BK, wRow0);
          if (hasHi) tma_load_2d(st + ABYTES, &p.tmW, full + s, ch * BK, wRow0 + BM_HALF);
          tma_load_2d(st + 2 * ABYTES, &p.tmV, full + s, ch * BK, vRow0);
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
  const int g = lane >> 2, tig = lane & 3;
  const bool lead = (wiw == 0 && lane == 0);
  const uint32_t sBase = smem_u32(sm);
  const uint32_t wgOff = (uint32_t)(wg * 64 * BK);
  int u = 0;

  for (int tile = (int)blockIdx.x; tile < totalTiles; tile += (int)gridDim.x) {
    const int ti2 = tile % it2;
    const int sg  = (tile / it2) % nsg;
    const int h   = tile / (it2 * nsg);
    const int i0 = ti2 * BM, s0 = sg * SG;
    const bool hasHi = (i0 + BM_HALF < p.n);

    float acc0[64], acc1[64];
    int prevS;
    {
      const int s = u & (NST - 1), lap = u >> 2;
      mbar_wait(full + s, (uint32_t)(lap & 1));
      const uint32_t st = sBase + (uint32_t)(s * STAGE);
      const uint32_t a0 = st + wgOff, a1 = a0 + ABYTES, b0 = st + 2 * ABYTES;
      wgmma_fence();
      wgmma_ss_n128k32_e4m3<0>(acc0, desc_sw128(a0),      desc_sw128(b0));
      wgmma_ss_n128k32_e4m3<1>(acc0, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
      wgmma_ss_n128k32_e4m3<1>(acc0, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
      wgmma_ss_n128k32_e4m3<1>(acc0, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
      if (hasHi) {
        wgmma_fence();
        wgmma_ss_n128k32_e4m3<0>(acc1, desc_sw128(a1),      desc_sw128(b0));
        wgmma_ss_n128k32_e4m3<1>(acc1, desc_sw128(a1 + 32), desc_sw128(b0 + 32));
        wgmma_ss_n128k32_e4m3<1>(acc1, desc_sw128(a1 + 64), desc_sw128(b0 + 64));
        wgmma_ss_n128k32_e4m3<1>(acc1, desc_sw128(a1 + 96), desc_sw128(b0 + 96));
      }
      wgmma_commit();
      prevS = s;
      ++u;
    }
    for (int ch = 1; ch < chunks; ++ch, ++u) {
      const int s = u & (NST - 1), lap = u >> 2;
      mbar_wait(full + s, (uint32_t)(lap & 1));
      const uint32_t st = sBase + (uint32_t)(s * STAGE);
      const uint32_t a0 = st + wgOff, a1 = a0 + ABYTES, b0 = st + 2 * ABYTES;
      wgmma_fence();
      wgmma_ss_n128k32_e4m3<1>(acc0, desc_sw128(a0),      desc_sw128(b0));
      wgmma_ss_n128k32_e4m3<1>(acc0, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
      wgmma_ss_n128k32_e4m3<1>(acc0, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
      wgmma_ss_n128k32_e4m3<1>(acc0, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
      if (hasHi) {
        wgmma_fence();
        wgmma_ss_n128k32_e4m3<1>(acc1, desc_sw128(a1),      desc_sw128(b0));
        wgmma_ss_n128k32_e4m3<1>(acc1, desc_sw128(a1 + 32), desc_sw128(b0 + 32));
        wgmma_ss_n128k32_e4m3<1>(acc1, desc_sw128(a1 + 64), desc_sw128(b0 + 64));
        wgmma_ss_n128k32_e4m3<1>(acc1, desc_sw128(a1 + 96), desc_sw128(b0 + 96));
      }
      wgmma_commit();
      wgmma_wait1();
      if (lead) mbar_arrive(empty + prevS);
      prevS = s;
    }

    auto storeHalf = [&](int rBase, float (&acc)[64], bool doWait) __attribute__((always_inline)) {
      const int r0 = rBase + wg * 64 + wiw * 16 + g, r1 = r0 + 8;
      uint2 sgR0[SG], sgR1[SG];
#pragma unroll
      for (int ss = 0; ss < SG; ++ss) {
        const int sAbs = s0 + ss;
        if (sAbs < p.S && r0 < p.n)
          sgR0[ss] = __ldg(reinterpret_cast<const uint2*>(p.sig8 + (((size_t)h * p.S + sAbs) * p.n + r0) * D + tig * 8));
        if (sAbs < p.S && r1 < p.n)
          sgR1[ss] = __ldg(reinterpret_cast<const uint2*>(p.sig8 + (((size_t)h * p.S + sAbs) * p.n + r1) * D + tig * 8));
      }
      if (doWait) {
        wgmma_wait0();
        if (lead) mbar_arrive(empty + prevS);
      }
      wgmma_fence64(acc);
      const float sc = p.scale;
#pragma unroll
      for (int ss = 0; ss < SG; ++ss) {
        const int sAbs = s0 + ss;
        if (sAbs >= p.S) continue;
        const int b = ss * 16;
        if (r0 < p.n) {
          const size_t baseOff = (((size_t)h * p.S + sAbs) * p.n + r0) * D;
          uint32_t g0 = sgR0[ss].x, g1 = sgR0[ss].y;
          uint16_t p0 = pack_e4m3x2(acc[b + 0]  * sc * (float)(g0 & 0xffu),        acc[b + 1]  * sc * (float)((g0 >> 8) & 0xffu));
          uint16_t p1 = pack_e4m3x2(acc[b + 4]  * sc * (float)((g0 >> 16) & 0xffu), acc[b + 5]  * sc * (float)(g0 >> 24));
          uint16_t p2 = pack_e4m3x2(acc[b + 8]  * sc * (float)(g1 & 0xffu),        acc[b + 9]  * sc * (float)((g1 >> 8) & 0xffu));
          uint16_t p3 = pack_e4m3x2(acc[b + 12] * sc * (float)((g1 >> 16) & 0xffu), acc[b + 13] * sc * (float)(g1 >> 24));
          uint2 out = make_uint2((uint32_t)p0 | ((uint32_t)p1 << 16), (uint32_t)p2 | ((uint32_t)p3 << 16));
          *reinterpret_cast<uint2*>(p.out8 + baseOff + tig * 8) = out;
        }
        if (r1 < p.n) {
          const size_t baseOff = (((size_t)h * p.S + sAbs) * p.n + r1) * D;
          uint32_t g0 = sgR1[ss].x, g1 = sgR1[ss].y;
          uint16_t p0 = pack_e4m3x2(acc[b + 2]  * sc * (float)(g0 & 0xffu),        acc[b + 3]  * sc * (float)((g0 >> 8) & 0xffu));
          uint16_t p1 = pack_e4m3x2(acc[b + 6]  * sc * (float)((g0 >> 16) & 0xffu), acc[b + 7]  * sc * (float)(g0 >> 24));
          uint16_t p2 = pack_e4m3x2(acc[b + 10] * sc * (float)(g1 & 0xffu),        acc[b + 11] * sc * (float)((g1 >> 8) & 0xffu));
          uint16_t p3 = pack_e4m3x2(acc[b + 14] * sc * (float)((g1 >> 16) & 0xffu), acc[b + 15] * sc * (float)(g1 >> 24));
          uint2 out = make_uint2((uint32_t)p0 | ((uint32_t)p1 << 16), (uint32_t)p2 | ((uint32_t)p3 << 16));
          *reinterpret_cast<uint2*>(p.out8 + baseOff + tig * 8) = out;
        }
      }
    };
    storeHalf(i0, acc0, true);
    if (hasHi) storeHalf(i0 + BM_HALF, acc1, false);
  }
#endif
}
#else
;
#endif
#endif

// Kernel 2a-ws (FP8): 3-WG warp-specialized pwa90ResVWs_K (NST-stage sA ring + resident sB, wgmma_wait1, bit-exact)
#if LF_MPWA_RESV8_11
template <int NST = 4>
#endif
__global__ void __launch_bounds__(384, 1)
pwa90ResVWs_K(const __grid_constant__ PwaParams p, int chunks)
#if LF_OWN(0)
{
#if LF_MPWA90
#if LF_MPWA_RESV8_11
  static_assert(NST == 3 || NST == 4, "pwa90ResVWs_K NST");
  constexpr int BM = 128, BN = 128, BK = 128, D = 32, SG = BN / D;
#else
  constexpr int BM = 128, BN = 128, BK = 128, D = 32, SG = BN / D, NST = 4;
#endif
  constexpr int ABYTES = BM * BK, BBYTES = BN * BK;
  extern __shared__ __align__(128) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sA + NST * ABYTES;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sB + chunks * BBYTES);
  uint64_t* aFull = bars;
  uint64_t* aEmpty = bars + NST;
  uint64_t* barV = aEmpty + NST;

  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int it = (p.n + BM - 1) / BM;
  const int h = blockIdx.x % p.heads;
  const int sg = blockIdx.x / p.heads;
  const int s0 = sg * SG;
  const int vRowBase = (h * p.S + s0) * D;

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tmW), "l"(&p.tmV));
    for (int i = 0; i < NST; ++i) { mbar_init(aFull + i, 1); mbar_init(aEmpty + i, 2); }
    mbar_init(barV, 1);
    fence_barrier_init();
  }
  __syncthreads();

  if (wg == 2) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (tid == 256) {
      mbar_expect(barV, (uint32_t)(chunks * BBYTES));
      for (int c = 0; c < chunks; ++c)
        tma_load_2d(sB + c * BBYTES, &p.tmV, barV, c * BK, vRowBase);
#if LF_MPWA_RESV8_11
      if constexpr (NST == 4) {
        int u = 0;
        for (int ti = 0; ti < it; ++ti) {
          const int wRowBase = h * p.n + ti * BM;
          for (int ch = 0; ch < chunks; ++ch, ++u) {
            const int s = u & 3, lap = u >> 2;
            if (u >= NST) mbar_wait(aEmpty + s, (uint32_t)((lap - 1) & 1));
            mbar_expect(aFull + s, ABYTES);
            tma_load_2d(sA + s * ABYTES, &p.tmW, aFull + s, ch * BK, wRowBase);
          }
        }
      } else {
        int s = 0;
        uint32_t lap = 0u;
        bool wrapped = false;
        for (int ti = 0; ti < it; ++ti) {
          const int wRowBase = h * p.n + ti * BM;
          for (int ch = 0; ch < chunks; ++ch) {
            if (wrapped) mbar_wait(aEmpty + s, lap ^ 1u);
            mbar_expect(aFull + s, ABYTES);
            tma_load_2d(sA + s * ABYTES, &p.tmW, aFull + s, ch * BK, wRowBase);
            if (++s == NST) { s = 0; lap ^= 1u; wrapped = true; }
          }
        }
      }
#else
      int u = 0;
      for (int ti = 0; ti < it; ++ti) {
        const int wRowBase = h * p.n + ti * BM;
        for (int ch = 0; ch < chunks; ++ch, ++u) {
          const int s = u & 3, lap = u >> 2;
          if (u >= NST) mbar_wait(aEmpty + s, (uint32_t)((lap - 1) & 1));
          mbar_expect(aFull + s, ABYTES);
          tma_load_2d(sA + s * ABYTES, &p.tmW, aFull + s, ch * BK, wRowBase);
        }
      }
#endif
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
  const int g = lane >> 2, tig = lane & 3;
  const bool lead = (wiw == 0 && lane == 0);
  const uint32_t sA_u = smem_u32(sA) + (uint32_t)(wg * 64 * BK);
  const uint32_t sB_u = smem_u32(sB);
  const float sc = p.scale;
  mbar_wait(barV, 0);

  int u = 0;
#if LF_MPWA_RESV8_11
  int sRing = 0;
  uint32_t lapRing = 0u;
#endif
  for (int ti = 0; ti < it; ++ti) {
    const int i0 = ti * BM;
    const int r0 = i0 + wg * 64 + wiw * 16 + g, r1 = r0 + 8;
    float acc[64];
    int prevS;
    {
#if LF_MPWA_RESV8_11
      int s;
      uint32_t phase;
      if constexpr (NST == 4) { s = u & 3; phase = (uint32_t)((u >> 2) & 1); }
      else { s = sRing; phase = lapRing; }
      mbar_wait(aFull + s, phase);
#else
      const int s = u & 3, lap = u >> 2;
      mbar_wait(aFull + s, (uint32_t)(lap & 1));
#endif
      const uint32_t a0 = sA_u + (uint32_t)(s * ABYTES);
      const uint32_t b0 = sB_u;
      wgmma_fence();
      wgmma_ss_n128k32_e4m3<0>(acc, desc_sw128(a0),      desc_sw128(b0));
      wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
      wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
      wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
      wgmma_commit();
      prevS = s;
#if LF_MPWA_RESV8_11
      if constexpr (NST == 4) { ++u; }
      else { if (++sRing == NST) { sRing = 0; lapRing ^= 1u; } }
#else
      ++u;
#endif
    }
    for (int ch = 1; ch < chunks; ++ch) {
#if LF_MPWA_RESV8_11
      int s;
      uint32_t phase;
      if constexpr (NST == 4) { s = u & 3; phase = (uint32_t)((u >> 2) & 1); }
      else { s = sRing; phase = lapRing; }
      mbar_wait(aFull + s, phase);
#else
      const int s = u & 3, lap = u >> 2;
      mbar_wait(aFull + s, (uint32_t)(lap & 1));
#endif
      const uint32_t a0 = sA_u + (uint32_t)(s * ABYTES);
      const uint32_t b0 = sB_u + (uint32_t)(ch * BBYTES);
      wgmma_fence();
      wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(a0),      desc_sw128(b0));
      wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
      wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
      wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
      wgmma_commit();
      wgmma_wait1();
      if (lead) mbar_arrive(aEmpty + prevS);
      prevS = s;
#if LF_MPWA_RESV8_11
      if constexpr (NST == 4) { ++u; }
      else { if (++sRing == NST) { sRing = 0; lapRing ^= 1u; } }
#else
      ++u;
#endif
    }

    uint2 sgR0[SG], sgR1[SG];
#pragma unroll
    for (int ss = 0; ss < SG; ++ss) {
      const int sAbs = s0 + ss;
      if (sAbs < p.S && r0 < p.n)
        sgR0[ss] = __ldg(reinterpret_cast<const uint2*>(p.sig8 + (((size_t)h * p.S + sAbs) * p.n + r0) * D + tig * 8));
      if (sAbs < p.S && r1 < p.n)
        sgR1[ss] = __ldg(reinterpret_cast<const uint2*>(p.sig8 + (((size_t)h * p.S + sAbs) * p.n + r1) * D + tig * 8));
    }
    wgmma_wait0();
    wgmma_fence64(acc);
    if (lead) mbar_arrive(aEmpty + prevS);

#pragma unroll
    for (int ss = 0; ss < SG; ++ss) {
      const int sAbs = s0 + ss;
      if (sAbs >= p.S) continue;
      const int b = ss * 16;
      if (r0 < p.n) {
        const size_t baseOff = (((size_t)h * p.S + sAbs) * p.n + r0) * D;
        uint32_t g0 = sgR0[ss].x, g1 = sgR0[ss].y;
        uint16_t p0 = pack_e4m3x2(acc[b + 0]  * sc * (float)(g0 & 0xffu),        acc[b + 1]  * sc * (float)((g0 >> 8) & 0xffu));
        uint16_t p1 = pack_e4m3x2(acc[b + 4]  * sc * (float)((g0 >> 16) & 0xffu), acc[b + 5]  * sc * (float)(g0 >> 24));
        uint16_t p2 = pack_e4m3x2(acc[b + 8]  * sc * (float)(g1 & 0xffu),        acc[b + 9]  * sc * (float)((g1 >> 8) & 0xffu));
        uint16_t p3 = pack_e4m3x2(acc[b + 12] * sc * (float)((g1 >> 16) & 0xffu), acc[b + 13] * sc * (float)(g1 >> 24));
        uint2 out = make_uint2((uint32_t)p0 | ((uint32_t)p1 << 16), (uint32_t)p2 | ((uint32_t)p3 << 16));
        *reinterpret_cast<uint2*>(p.out8 + baseOff + tig * 8) = out;
      }
      if (r1 < p.n) {
        const size_t baseOff = (((size_t)h * p.S + sAbs) * p.n + r1) * D;
        uint32_t g0 = sgR1[ss].x, g1 = sgR1[ss].y;
        uint16_t p0 = pack_e4m3x2(acc[b + 2]  * sc * (float)(g0 & 0xffu),        acc[b + 3]  * sc * (float)((g0 >> 8) & 0xffu));
        uint16_t p1 = pack_e4m3x2(acc[b + 6]  * sc * (float)((g0 >> 16) & 0xffu), acc[b + 7]  * sc * (float)(g0 >> 24));
        uint16_t p2 = pack_e4m3x2(acc[b + 10] * sc * (float)(g1 & 0xffu),        acc[b + 11] * sc * (float)((g1 >> 8) & 0xffu));
        uint16_t p3 = pack_e4m3x2(acc[b + 14] * sc * (float)((g1 >> 16) & 0xffu), acc[b + 15] * sc * (float)(g1 >> 24));
        uint2 out = make_uint2((uint32_t)p0 | ((uint32_t)p1 << 16), (uint32_t)p2 | ((uint32_t)p3 << 16));
        *reinterpret_cast<uint2*>(p.out8 + baseOff + tig * 8) = out;
      }
    }
  }
#endif
}
#else
;
#endif

// A flat tile can cross a sequence boundary. Keep the head stride S*n in
// both layouts and use a wide index for the product and the final tail.
using OutRow = std::conditional_t<LF_MPWA_FLAT_OUT != 0, size_t, int>;
struct OutTiles {
  const OutRow limit, jt, count;
  MP90_DEVI OutTiles(int S, int n)
      : limit(LF_MPWA_FLAT_OUT ? (size_t)S * n : n), jt((limit + 63) >> 6),
        count(LF_MPWA_FLAT_OUT ? jt : S * jt) {}
  MP90_DEVI int seq(OutRow tile) const { return LF_MPWA_FLAT_OUT ? 0 : tile / jt; }
  MP90_DEVI OutRow start(OutRow tile) const { return (LF_MPWA_FLAT_OUT ? tile : tile % jt) * 64; }
};

// Kernel 3: msaOut8K<CM>
// Reads contiguous out8 [8][S][n][32] e4m3, multiplies by W_out (e4m3 SW128B in SMEM), residual-adds to t.msa [S][n][CM] f32.
template <int CM>
__global__ void __launch_bounds__(256, CM == 64 ? 3 : 2)
msaOut8K(const uint8_t* __restrict__ out8, const uint8_t* __restrict__ WoutSw,
         float* __restrict__ msa, const float* __restrict__ dInvScale, int S, int n)
#if LF_OWN(0)
{
#if LF_MPWA90
  constexpr int D = 32, WBYTES = CM * 256, WHALF = CM * 128;
  extern __shared__ __align__(128) uint8_t sm[];
  uint8_t* sW = sm;              // WBYTES (16 KB for CM=64, 32 KB for CM=128)
  uint8_t* sX = sW + WBYTES;     // 2 * 16 KB (2 halves of [64 M][128 K] e4m3 SW128B per WG)

  const int tid = threadIdx.x, wg = tid >> 7, ltid = tid & 127, wiw = ltid >> 5, lane = ltid & 31;
  const int g = lane >> 2, tig = lane & 3;
  const float wScale = *dInvScale;

  for (int i = tid; i < WBYTES / 16; i += 256)
    reinterpret_cast<uint4*>(sW)[i] = reinterpret_cast<const uint4*>(WoutSw)[i];
  fence_proxy_async();
  __syncthreads();

  uint8_t* myX0 = sX + wg * 16384;
  uint8_t* myX1 = myX0 + 8192;
  const uint32_t x0U = smem_u32(myX0), x1U = smem_u32(myX1);
  const uint32_t w0U = smem_u32(sW),   w1U = smem_u32(sW + WHALF);
  const OutTiles tiles(S, n);
  const int nWGs = gridDim.x * 2;
  const int wgId = blockIdx.x * 2 + wg;

  const int rLd = ltid >> 1, halfD = ltid & 1;

  for (OutRow tile = wgId; tile < tiles.count; tile += nWGs) {
    const int s = tiles.seq(tile);
    const OutRow j0 = tiles.start(tile);
    const bool okLd = (j0 + rLd) < tiles.limit;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      uint4 v = okLd ? __ldg(reinterpret_cast<const uint4*>(out8 + (((size_t)h * S + s) * n + j0 + rLd) * D + halfD * 16))
                     : make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4*>(myX0 + sw128(rLd, h * 2 + halfD)) = v;
    }
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      uint4 v = okLd ? __ldg(reinterpret_cast<const uint4*>(out8 + (((size_t)(h + 4) * S + s) * n + j0 + rLd) * D + halfD * 16))
                     : make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4*>(myX1 + sw128(rLd, h * 2 + halfD)) = v;
    }
    fence_proxy_async();
    named_bar_sync(1 + wg, 128);

    float acc[CM / 2];
    wgmma_fence();
    if constexpr (CM == 64) {
      wgmma_ss_n64k32_e4m3<0>(acc, desc_sw128(x0U),      desc_sw128(w0U));
      wgmma_ss_n64k32_e4m3<1>(acc, desc_sw128(x0U + 32), desc_sw128(w0U + 32));
      wgmma_ss_n64k32_e4m3<1>(acc, desc_sw128(x0U + 64), desc_sw128(w0U + 64));
      wgmma_ss_n64k32_e4m3<1>(acc, desc_sw128(x0U + 96), desc_sw128(w0U + 96));
      wgmma_ss_n64k32_e4m3<1>(acc, desc_sw128(x1U),      desc_sw128(w1U));
      wgmma_ss_n64k32_e4m3<1>(acc, desc_sw128(x1U + 32), desc_sw128(w1U + 32));
      wgmma_ss_n64k32_e4m3<1>(acc, desc_sw128(x1U + 64), desc_sw128(w1U + 64));
      wgmma_ss_n64k32_e4m3<1>(acc, desc_sw128(x1U + 96), desc_sw128(w1U + 96));
    } else {
      wgmma_ss_n128k32_e4m3<0>(acc, desc_sw128(x0U),      desc_sw128(w0U));
      wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(x0U + 32), desc_sw128(w0U + 32));
      wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(x0U + 64), desc_sw128(w0U + 64));
      wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(x0U + 96), desc_sw128(w0U + 96));
      wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(x1U),      desc_sw128(w1U));
      wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(x1U + 32), desc_sw128(w1U + 32));
      wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(x1U + 64), desc_sw128(w1U + 64));
      wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(x1U + 96), desc_sw128(w1U + 96));
    }
    wgmma_commit();
    wgmma_wait0();

    const OutRow r0 = j0 + wiw * 16 + g, r1 = r0 + 8;
    if (r0 < tiles.limit) {
      float* dst = msa + ((size_t)s * n + r0) * CM;
#pragma unroll
      for (int k = 0; k < CM / 8; ++k) {
        int c = k * 8 + tig * 2;
        float2 cur = *reinterpret_cast<const float2*>(dst + c);
        cur.x = fmaf(acc[k*4 + 0], wScale, cur.x);
        cur.y = fmaf(acc[k*4 + 1], wScale, cur.y);
        *reinterpret_cast<float2*>(dst + c) = cur;
      }
    }
    if (r1 < tiles.limit) {
      float* dst = msa + ((size_t)s * n + r1) * CM;
#pragma unroll
      for (int k = 0; k < CM / 8; ++k) {
        int c = k * 8 + tig * 2;
        float2 cur = *reinterpret_cast<const float2*>(dst + c);
        cur.x = fmaf(acc[k*4 + 2], wScale, cur.x);
        cur.y = fmaf(acc[k*4 + 3], wScale, cur.y);
        *reinterpret_cast<float2*>(dst + c) = cur;
      }
    }
    named_bar_sync(1 + wg, 128);
  }
#endif
}
#else
;
#endif
#else
struct PwaParams {
  CUtensorMap tmW;
  CUtensorMap tmV;
  const uint8_t* sig8;
  uint8_t* out8;
  int S, n, heads;
  float scale;
};
LF_H90_LAUNCH(void tu_launchVg8(int Cm, bool defer, bool fromLn, bool chaiMask, int gridVg,
                  const float* msaC, const half* lnC, const float* gamma, const float* beta,
                  const float* maskC, const half* WvSw, const half* WgSw,
                  uint8_t* v8, uint8_t* sig8, int sc, int n, int n_pad, cudaStream_t stream));
LF_H90_LAUNCH(void tu_launchPwaOut8(int Cm, bool useResV, int chunks, int gridOut, const PwaParams& pp,
                      const uint8_t* out8, const uint8_t* WoutSw, float* msaC, const float* dInvScale,
                      int sc, int n, cudaStream_t stream));
#endif

}  // namespace mpwa90
#include "msapwa90_outtrans.cuh"
namespace mpwa90 {

#if !defined(LF_MSAPWA90_TU)
#include "b2_vg16.h"
struct PackedW {
  half* WvSw = nullptr;
  half* WgSw = nullptr;
  uint8_t* WoutSw = nullptr;
  float* dInvScale = nullptr;
};

inline bool enabled(int S, int n, int Cm, int heads, int d) {
  static const bool on = fp8Asked90();
  return on && S >= 32 && n >= 16 && Cm == 64 && heads == 8 && d == 32;
}

inline void makeMap2D128(CUtensorMap* m, void* ptr, int rows, int cols, int boxR, int boxC) {
  cuuint64_t dims[2] = { (cuuint64_t)cols, (cuuint64_t)rows };
  cuuint64_t strides[1] = { (cuuint64_t)cols };
  cuuint32_t box[2] = { (cuuint32_t)boxC, (cuuint32_t)boxR };
  cuuint32_t elem[2] = { 1, 1 };
  CUresult r = tc5a::encoder()(m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, ptr, dims, strides, box, elem,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) { fprintf(stderr, "mpwa90: cuTensorMapEncodeTiled err %d\n", (int)r); lfExit(1); }
}

#if LF_MPWA_OUT_TRANS64
inline void makeMap2D128_F16(CUtensorMap* m, void* ptr, int rows, int cols, int boxR, int boxC);
inline bool prepareOutTrans64(int Cm, bool defer, float* msa, const std::string& transPre, OutTransParams& tp) {
  if (Cm != 64 || defer || transPre.empty() || ((uintptr_t)msa & 15)) return false;
  if (!hasW(transPre + ".inputLayerNormScale") || !hasW(transPre + ".inputLayerNormOffset") ||
      !hasW(transPre + ".transition1") || !hasW(transPre + ".transition2") ||
      hasW(transPre + ".transition1Bias") || hasW(transPre + ".transition2Bias")) return false;
  if (lenW(transPre + ".inputLayerNormScale") != 64 || lenW(transPre + ".inputLayerNormOffset") != 64 ||
      lenW(transPre + ".transition1") != (size_t)2 * 64 * 256 ||
      lenW(transPre + ".transition2") != (size_t)256 * 64) return false;
  makeMap2D128_F16(&tp.m1, const_cast<half*>(ptc::kMajor(Wh(transPre + ".transition1"), 64, 512)), 512, 64, 64, 64);
  makeMap2D128_F16(&tp.m2, const_cast<half*>(ptc::kMajor(Wh(transPre + ".transition2"), 256, 64)), 64, 256, 64, 64);
  tp.gamma = W(transPre + ".inputLayerNormScale");
  tp.beta  = W(transPre + ".inputLayerNormOffset");
  return true;
}
#endif

template <class Transition>
inline void run(float* msa, const half* lnIn, const float* msaMask, bool chaiMask,
                const float* flat, const float* keyMask, bool headMajor,
                int S, int n, int Cm, int Sc, const std::string& pre, bool defer, Transition transition
#if LF_MPWA_OUT_TRANS64
                , const std::string& transPre = "", bool* transDone = nullptr
#endif
#if LF_B2_VG8_REUSE
                , B2Vg8::Use vg = {}
#endif
                ) {
  const int heads = 8, D = 32, Wd = 256;
  if (Cm != 64) { fprintf(stderr, "mpwa90: no kernels for an MSA of %d channels\n", Cm); lfExit(1); }
  const int n_pad = (n + 31) & ~31;
  const float* Wv = W(pre + ".vProjection");
  const float* Wg = W(pre + ".gatingQuery");
  const float* Wout = W(pre + ".outputProjection");
  const float* gamma = W(pre + ".actNormScale");
  const float* beta = W(pre + ".actNormOffset");

  static LF_TLS std::map<const float*, PackedW> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { cache.clear(); }); hooked = true; }
  auto& pw = cache[Wv];
  if (!pw.WvSw) {
    const size_t wHalf = (size_t)256 * Cm;
    pw.WvSw = wpool<half>(wHalf);
    pw.WgSw = wpool<half>(wHalf);
    pw.WoutSw = wpool<uint8_t>(wHalf);
    pw.dInvScale = wpool<float>(1);
    packMsaWeightsK<64><<<1, 256, 0, STREAM>>>(Wv, Wg, Wout, gamma, pw.WvSw, pw.WgSw, pw.WoutSw, pw.dInvScale);
  }

  // Softmax weights -> w8 [8][n][n_pad] e4m3 * 256
  float* wScratch = (n > 4096) ? scratch<float>("msaatt.w", (size_t)heads * n * n) : nullptr;
  uint8_t* w8 = scratch<uint8_t>("msaatt.w8", (size_t)heads * n * n_pad);
  msaWeights8K<<<(unsigned)(heads * n), (n <= 256 ? 32 : 128), (n > 256 && n <= 4096 ? n * sizeof(float) : 0), STREAM>>>(
      flat, keyMask, wScratch, w8, n, n_pad, heads, headMajor);

  // Compact 1-byte intermediates (3 B/elem total!)
  uint8_t* v8   = scratch<uint8_t>("msaatt.v8",   (size_t)heads * Sc * D * n_pad);
  uint8_t* sig8 = scratch<uint8_t>("msaatt.sig8", (size_t)Sc * n * Wd);
  uint8_t* out8 = scratch<uint8_t>("msaatt.out8", (size_t)Sc * n * Wd);

#if LF_B2_VG8_REUSE && defined(LF_AF3_MAIN_TU)
  const bool reuse = !defer && !lnIn && !chaiMask && Sc == S && vg.bind(v8, sig8, n, n_pad, S);
#endif
  const int sm = tri90::smCount();
  const int chunks = (n + 127) / 128;
#if LF_MPWA_RESV_128 && LF_MPWA_WS
  const bool useResV = (chunks <= (LF_MPWA_RESV8_11 ? 11 : 10));
#else
  const bool useResV = (chunks <= 8);
#endif
  const int gridVg = (Cm == 64) ? (sm * 2) : sm;

#if !defined(LF_AF3_MAIN_TU)
  static LF_TLS bool attrSet = false;
  const int smemVg64  = 2 * 32768 + 2 * 8192 + 20480 + 512;
  const int smemOut64 = 16384 + 32768;
  const int smemStream = 2 * (128 * 128 + 128 * 128) + 64;
  if (!attrSet) {
    CK(cudaFuncSetAttribute(msaVg8K<64, false, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smemVg64));
    CK(cudaFuncSetAttribute(msaVg8K<64, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smemVg64));
    CK(cudaFuncSetAttribute(msaVg8K<64, false, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, smemVg64));
    CK(cudaFuncSetAttribute(msaVg8K<64, true,  false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smemVg64));
    CK(cudaFuncSetAttribute(msaVg8K<64, true,  true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, smemVg64));
    CK(cudaFuncSetAttribute(msaOut8K<64>,  cudaFuncAttributeMaxDynamicSharedMemorySize, smemOut64));
#if !LF_MPWA_WS
    CK(cudaFuncSetAttribute(pwa90ResV_K,   cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * 16384 + 8 * 16384 + 64));
#endif
    CK(cudaFuncSetAttribute(pwa90StreamK,  cudaFuncAttributeMaxDynamicSharedMemorySize, smemStream));
#if LF_MPWA_RESV_128 && LF_MPWA_WS
#if LF_MPWA_RESV8_11
    CK(cudaFuncSetAttribute(pwa90ResVWs_K<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, 4 * 16384 + 10 * 16384 + 128));
    CK(cudaFuncSetAttribute(pwa90ResVWs_K<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, 3 * 16384 + 11 * 16384 + 128));
#else
    CK(cudaFuncSetAttribute(pwa90ResVWs_K, cudaFuncAttributeMaxDynamicSharedMemorySize, 4 * 16384 + 10 * 16384 + 128));
#endif
#else
#if LF_MPWA_RESV8_11
    CK(cudaFuncSetAttribute(pwa90ResVWs_K<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, 4 * 16384 + 8 * 16384 + 128));
#else
    CK(cudaFuncSetAttribute(pwa90ResVWs_K, cudaFuncAttributeMaxDynamicSharedMemorySize, 4 * 16384 + 8 * 16384 + 128));
#endif
#endif
#if LF_MPWA_WS && LF_MPWA_STREAM_WS
    CK(cudaFuncSetAttribute(pwa90Stream8WsK, cudaFuncAttributeMaxDynamicSharedMemorySize, 4 * 3 * 16384 + 128));
#endif
#if LF_MPWA_OUT_TRANS64
    CK(cudaFuncSetAttribute(msaOutTrans8K, cudaFuncAttributeMaxDynamicSharedMemorySize, OUT_TRANS_SMEM8));
#endif
    attrSet = true;
  }
  const int smemPwa = useResV ? (2 * 16384 + chunks * 16384 + 64) : smemStream;
#endif

#if LF_MPWA_OUT_TRANS64
  OutTransParams otParams{};
  const bool fuseTrans = prepareOutTrans64(Cm, defer, msa, transPre, otParams);
#endif

  for (int s0 = 0; s0 < S; s0 += Sc) {
    const int sc = std::min(Sc, S - s0);
    const int gridOut = outputGrid(sm, Cm, sc, n);
    float* msaC = msa + (size_t)s0 * n * Cm;
    const half* lnC = lnIn ? (lnIn + (size_t)s0 * n * Cm) : nullptr;
    const float* maskC = chaiMask ? (msaMask + (size_t)s0 * n) : nullptr;
    const bool fromLn = (lnC != nullptr);

#if defined(LF_AF3_MAIN_TU)
#if LF_B2_VG8_REUSE
    if (!reuse)
#endif
    tu_launchVg8(Cm, defer, fromLn, chaiMask, gridVg, msaC, lnC, gamma, beta, maskC, pw.WvSw, pw.WgSw, v8, sig8, sc, n, n_pad, STREAM);
    if (Cm == 64 && defer) transition();
    PwaParams pp{};
    makeMap2D128(&pp.tmW, w8, heads * n, n_pad, 128, 128);
    makeMap2D128(&pp.tmV, v8, heads * sc * D, n_pad, 128, 128);
    pp.sig8 = sig8; pp.out8 = out8; pp.S = sc; pp.n = n; pp.heads = heads;
    pp.scale = 1.f / (256.f * 255.f);
#if LF_MPWA_OUT_TRANS64
    if (fuseTrans) {
      tu_launchPwaOutTrans8(useResV, chunks, outTransGrid(sm, sc, n), pp, out8, pw.WoutSw, msaC, pw.dInvScale, otParams, sc, n, STREAM);
    } else {
      tu_launchPwaOut8(Cm, useResV, chunks, gridOut, pp, out8, pw.WoutSw, msaC, pw.dInvScale, sc, n, STREAM);
    }
#else
    tu_launchPwaOut8(Cm, useResV, chunks, gridOut, pp, out8, pw.WoutSw, msaC, pw.dInvScale, sc, n, STREAM);
#endif
#else
    if (Cm == 64) {
      if (defer) {
        msaVg8K<64, false, true, true><<<gridVg, 256, smemVg64, STREAM>>>(msaC, nullptr, gamma, beta, maskC, pw.WvSw, pw.WgSw, v8, sig8, sc, n, n_pad);
        // All reads of the original MSA are complete. Apply the transition
        // before the attention residual so both additions retain their order.
        transition();
      } else if (!fromLn && !chaiMask) msaVg8K<64, false, false><<<gridVg, 256, smemVg64, STREAM>>>(msaC, lnC, gamma, beta, maskC, pw.WvSw, pw.WgSw, v8, sig8, sc, n, n_pad);
      else if (!fromLn && chaiMask) msaVg8K<64, false, true><<<gridVg, 256, smemVg64, STREAM>>>(msaC, lnC, gamma, beta, maskC, pw.WvSw, pw.WgSw, v8, sig8, sc, n, n_pad);
      else if (fromLn && !chaiMask) msaVg8K<64, true, false><<<gridVg, 256, smemVg64, STREAM>>>(msaC, lnC, gamma, beta, maskC, pw.WvSw, pw.WgSw, v8, sig8, sc, n, n_pad);
      else                          msaVg8K<64, true, true><<<gridVg, 256, smemVg64, STREAM>>>(msaC, lnC, gamma, beta, maskC, pw.WvSw, pw.WgSw, v8, sig8, sc, n, n_pad);
    }

    PwaParams pp{};
    makeMap2D128(&pp.tmW, w8, heads * n, n_pad, 128, 128);
    makeMap2D128(&pp.tmV, v8, heads * sc * D, n_pad, 128, 128);
    pp.sig8 = sig8; pp.out8 = out8; pp.S = sc; pp.n = n; pp.heads = heads;
    pp.scale = 1.f / (256.f * 255.f);
    const int nsg = (sc + 3) / 4;
    if (useResV) {
#if LF_MPWA_WS
#if LF_MPWA_RESV8_11 && LF_MPWA_RESV_128
      if (chunks == 11) {
        pwa90ResVWs_K<3><<<(unsigned)(heads * nsg), 384, 3 * 16384 + chunks * 16384 + 128, STREAM>>>(pp, chunks);
      } else {
        pwa90ResVWs_K<4><<<(unsigned)(heads * nsg), 384, 4 * 16384 + chunks * 16384 + 128, STREAM>>>(pp, chunks);
      }
#elif LF_MPWA_RESV8_11
      pwa90ResVWs_K<4><<<(unsigned)(heads * nsg), 384, 4 * 16384 + chunks * 16384 + 128, STREAM>>>(pp, chunks);
#else
      pwa90ResVWs_K<<<(unsigned)(heads * nsg), 384, 4 * 16384 + chunks * 16384 + 128, STREAM>>>(pp, chunks);
#endif
#else
      pwa90ResV_K<<<(unsigned)(heads * nsg), 256, smemPwa, STREAM>>>(pp, chunks);
#endif
    } else {
#if LF_MPWA_WS && LF_MPWA_STREAM_WS
      if (n > 1536) {
        const int it2 = (n + 255) / 256;
        const int totalTiles = heads * it2 * nsg;
        pwa90Stream8WsK<<<(unsigned)(totalTiles < sm ? totalTiles : sm), 384, 4 * 3 * 16384 + 128, STREAM>>>(pp, chunks, totalTiles);
      } else {
        const int it = (n + 127) / 128;
        pwa90StreamK<<<(unsigned)(heads * it * nsg), 256, smemPwa, STREAM>>>(pp, chunks);
      }
#else
      const int it = (n + 127) / 128;
      pwa90StreamK<<<(unsigned)(heads * it * nsg), 256, smemPwa, STREAM>>>(pp, chunks);
#endif
    }

#if LF_MPWA_OUT_TRANS64
    if (fuseTrans) {
      const int gridOt = outTransGrid(sm, sc, n);
      if (gridOt > 0) msaOutTrans8K<<<gridOt, OUT_TRANS_NW * 128, OUT_TRANS_SMEM8, STREAM>>>(out8, pw.WoutSw, msaC, pw.dInvScale, otParams, sc, n);
    } else msaOut8K<64><<<gridOut, 256, smemOut64, STREAM>>>(out8, pw.WoutSw, msaC, pw.dInvScale, sc, n);
#else
    msaOut8K<64><<<gridOut, 256, smemOut64, STREAM>>>(out8, pw.WoutSw, msaC, pw.dInvScale, sc, n);
#endif
#endif
    e8Sat("trunk: MSA averaging values (v8)", v8, (size_t)heads * sc * D * n_pad);
    e8Sat("trunk: MSA averaging output (out8)", out8, (size_t)sc * n * Wd);
  }
#if LF_MPWA_OUT_TRANS64
  if (fuseTrans && transDone) *transDone = true;
#endif
}
#endif

// ============================================================================
// 100% 16-bit (FP16/FP32) Hopper MSA pair-weighted averaging stack (--no-fp8).
// Eliminates layerNorm2 + vg GEMM + scaleRows + msaVToHeads + msaFromHeads + out GEMM
// with zero FP8/INT8 quantization and full FP16 precision.
// ============================================================================
template <int CM>
__global__ void packMsaWeights16K(const float* __restrict__ Wv, const float* __restrict__ Wg,
                                  const float* __restrict__ Wout,
                                  half* __restrict__ WvSw, half* __restrict__ WgSw,
                                  half* __restrict__ WoutSw)
#if LF_OWN(0)
{
#if LF_MPWA90
  const int c = threadIdx.x; // 0..255
  const int dst = (c & ~30) | ((c & 6) << 2) | ((c & 24) >> 2);
  for (int kb = 0; kb < CM / 64; ++kb) {
    half* dstV = WvSw + kb * (256 * 64) + dst * 64;
    half* dstG = WgSw + kb * (256 * 64) + dst * 64;
    for (int kl = 0; kl < 64; ++kl) {
      const int k = kb * 64 + kl;
      const int q = kl >> 3, off = kl & 7;
      const int swIdx = ((q ^ (dst & 7)) << 3) + off;
      dstV[swIdx] = __float2half_rn(Wv[k * 256 + c]);
      dstG[swIdx] = __float2half_rn(Wg[k * 256 + c]);
    }
  }
  const int kb = c >> 6, cl = c & 63;
  const int q = cl >> 3, off = cl & 7;
  for (int o = 0; o < CM; ++o) {
    const int swIdx = kb * (CM * 64) + o * 64 + ((q ^ (o & 7)) << 3) + off;
    WoutSw[swIdx] = __float2half_rn(Wout[c * CM + o]);
  }
#endif
}
#else
;
#endif

#if !defined(LF_MSAPWA90_TU)
__global__ void msaWeights16K(const float* __restrict__ flat, const float* __restrict__ keyMask,
                              float* __restrict__ wScratch, half* __restrict__ w16,
                              int n, int n_pad, int heads, bool headMajor)
#if LF_OWN(0)
{
#if LF_MPWA90
  const size_t rowId = blockIdx.x;
  if (blockDim.x == 32 && n <= 256) {
    const int lane = threadIdx.x;
    float rv[8];
    float mx = -INFINITY;
    if (headMajor) {
      const float* fl = flat + rowId * n;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int j = lane + k * 32;
        if (j < n) {
          const float v = fl[j] + 1e9f * (keyMask[j] - 1.f);
          rv[k] = v; mx = fmaxf(mx, v);
        }
      }
    } else {
      const int h = (int)(rowId / n), i = (int)(rowId % n);
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int j = lane + k * 32;
        if (j < n) {
          const float v = flat[((size_t)i * n + j) * heads + h] + 1e9f * (keyMask[j] - 1.f);
          rv[k] = v; mx = fmaxf(mx, v);
        }
      }
    }
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int j = lane + k * 32;
      if (j < n) { const float e = expf(rv[k] - mx); rv[k] = e; s += e; }
    }
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    const float inv = 1.f / s;
    half* o16 = w16 + rowId * n_pad;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int j = lane + k * 32;
      if (j < n_pad) o16[j] = j < n ? __float2half_rn(rv[k] * inv) : __float2half_rn(0.f);
    }
    return;
  }
  extern __shared__ float srow[];
  float* out = (n <= 4096) ? srow : wScratch + rowId * n;
  __shared__ float red[8];
  float mx = -INFINITY;
  if (headMajor) {
    const float* fl = flat + rowId * n;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
      const float v = fl[j] + 1e9f * (keyMask[j] - 1.f);
      out[j] = v; mx = fmaxf(mx, v);
    }
  } else {
    const int h = (int)(rowId / n), i = (int)(rowId % n);
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
      const float v = flat[((size_t)i * n + j) * heads + h] + 1e9f * (keyMask[j] - 1.f);
      out[j] = v; mx = fmaxf(mx, v);
    }
  }
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = mx;
  __syncthreads();
  mx = fmaxf(fmaxf(red[0], red[2]), fmaxf(red[1], red[3]));
  float s = 0.f;
  for (int j = threadIdx.x; j < n; j += blockDim.x) { const float e = expf(out[j] - mx); out[j] = e; s += e; }
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  if ((threadIdx.x & 31) == 0) red[4 + (threadIdx.x >> 5)] = s;
  __syncthreads();
  const float inv = 1.f / ((red[4] + red[6]) + (red[5] + red[7]));
  half* o16 = w16 + rowId * n_pad;
  for (int j = threadIdx.x; j < n_pad; j += blockDim.x)
    o16[j] = j < n ? __float2half_rn(out[j] * inv) : __float2half_rn(0.f);
#endif
}
#else
;
#endif
#endif

#if !defined(LF_AF3_MAIN_TU)
// Kernel 1 (FP16): msaVg16K<CM, FROM_LN, HAS_MASK, CHAI_LN>
// Writes v16 [8][S*32][n_pad] half (n_pad multiple of 64) + sig16 [8][S][n][32] half.
template <int CM, bool FROM_LN, bool HAS_MASK, bool CHAI_LN = false>
__global__ void __launch_bounds__(256, CM == 64 ? 2 : 1)
msaVg16K(const float* __restrict__ msa, const half* __restrict__ lnIn,
         const float* __restrict__ gamma, const float* __restrict__ beta,
         const float* __restrict__ msaMask,
         const half* __restrict__ WvSw, const half* __restrict__ WgSw,
         half* __restrict__ v16, half* __restrict__ sig16,
         int S, int n, int n_pad)
#if LF_OWN(0)
{
#if LF_MPWA90
  constexpr int D = 32, KBLKS = CM / 64, WBYTES = KBLKS * 32768, XBYTES = KBLKS * 8192;
  constexpr int VSTR = 72;                     // 72 halfs = 144 B per channel row (bank-conflict-free)
  constexpr int VWG_BYTES = 2 * D * VSTR * 2;  // 9,216 B per WG (2 heads transposed at a time)
  extern __shared__ __align__(128) uint8_t sm[];
  uint8_t* sWv = sm;
  uint8_t* sWg = sWv + WBYTES;
  uint8_t* sX  = sWg + WBYTES;
  uint8_t* sV  = sX + 2 * XBYTES;              // 2 * 9,216 = 18,432 B
  float* sG    = reinterpret_cast<float*>(sV + 2 * VWG_BYTES);
  float* sB    = sG + CM;

  const int tid = threadIdx.x, wg = tid >> 7, ltid = tid & 127, wiw = ltid >> 5, lane = ltid & 31;
  const int g = lane >> 2, tig = lane & 3;

  for (int i = tid; i < WBYTES / 16; i += 256)
    reinterpret_cast<uint4*>(sWv)[i] = reinterpret_cast<const uint4*>(WvSw)[i];
  for (int i = tid; i < WBYTES / 16; i += 256)
    reinterpret_cast<uint4*>(sWg)[i] = reinterpret_cast<const uint4*>(WgSw)[i];
  if constexpr (!FROM_LN) {
    if (tid < CM) { sG[tid] = gamma[tid]; sB[tid] = beta[tid]; }
  }
  fence_proxy_async();
  __syncthreads();

  uint8_t* myX = sX + wg * XBYTES;
  half* myV = reinterpret_cast<half*>(sV + wg * VWG_BYTES);
  const uint32_t xU = smem_u32(myX);
  const uint32_t wvU = smem_u32(sWv), wgU = smem_u32(sWg);
  const int jt = (n + 63) >> 6;
  const int totalTiles = S * jt;
  const int nWGs = gridDim.x * 2;
  const int wgId = blockIdx.x * 2 + wg;

  const int lnRow = ltid >> 1, lnHalf = ltid & 1;
  const int r0 = wiw * 16 + g, r1 = r0 + 8;
#if LF_MPWA_V_STM
  // Each warp drains only the 16 tokens it wrote. The two half-warps
  // cover adjacent 16-byte vectors of the same 16 channels.
  const int eOut = ltid & 15, qOut = ltid >> 4;
#else
  const int eOut = ltid >> 3, qOut = ltid & 7; // 16 channels x 8 uint4s (64 halfs)
#endif

  for (int tile = wgId; tile < totalTiles; tile += nWGs) {
    const int s = tile / jt, j0 = (tile % jt) * 64;
    const int jAbs = j0 + lnRow;

    if constexpr (FROM_LN) {
      if (jAbs < n) {
        const uint4* src = reinterpret_cast<const uint4*>(lnIn + ((size_t)s * n + jAbs) * CM);
#pragma unroll
        for (int kb = 0; kb < KBLKS; ++kb) {
          uint8_t* xDst = myX + kb * 8192;
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const int gIdx = lnHalf * 4 + q;
            *reinterpret_cast<uint4*>(xDst + sw128(lnRow, gIdx)) = __ldg(src + kb * 8 + gIdx);
          }
        }
      } else {
        const uint4 z = make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int kb = 0; kb < KBLKS; ++kb) {
          uint8_t* xDst = myX + kb * 8192;
#pragma unroll
          for (int q = 0; q < 4; ++q)
            *reinterpret_cast<uint4*>(xDst + sw128(lnRow, lnHalf * 4 + q)) = z;
        }
      }
    } else if constexpr (CHAI_LN) {
      static_assert(CM == 64 && HAS_MASK);
      constexpr int LANES = 8, N = 64 / LANES;
      const int col = lane % LANES;
#pragma unroll
      for (int i = 0; i < LANES / 2; ++i) {
        const int row = wiw * 16 + i * (32 / LANES) + lane / LANES;
        const bool valid = j0 + row < n;
        float v[N], sum[N / 2], ss[N / 2];
#pragma unroll
        for (int k = 0; k < N; ++k)
          v[k] = valid ? msa[((size_t)s * n + j0 + row) * 64 + col + k * LANES] : 0.f;
#pragma unroll
        for (int k = 0; k < N / 2; ++k) {
          sum[k] = v[k] + v[k + N / 2];
          ss[k] = fmaf(v[k + N / 2], v[k + N / 2], v[k] * v[k]);
        }
#pragma unroll
        for (int d = N / 4; d; d >>= 1) {
#pragma unroll
          for (int k = 0; k < d; ++k) { sum[k] += sum[k + d]; ss[k] += ss[k + d]; }
        }
#pragma unroll
        for (int d = LANES / 2; d; d >>= 1) {
          sum[0] += __shfl_xor_sync(~0u, sum[0], d);
          ss[0] += __shfl_xor_sync(~0u, ss[0], d);
        }
        const float mean = sum[0] / 64;
        const float inv = rsqrtf(fmaxf(ss[0] / 64 - mean * mean, 0.f) + 1e-5f);
#pragma unroll
        for (int k = 0; k < N; ++k) {
          const int c = col + k * LANES;
          const float x = fmaf((v[k] - mean) * inv, sG[c], sB[c]);
          *reinterpret_cast<half*>(myX + sw128(row, c >> 3) + 2 * (c & 7)) = __float2half_rn(valid ? x : 0.f);
        }
      }
    } else {
      constexpr int PER = CM / 2;
      const int cBase = lnHalf * PER;
      float xv[PER];
      float sum = 0.f, sq = 0.f;
      if (jAbs < n) {
        const float4* src = reinterpret_cast<const float4*>(msa + ((size_t)s * n + jAbs) * CM + cBase);
#pragma unroll
        for (int i = 0; i < PER / 4; ++i) {
          const float4 f = __ldg(src + i);
          xv[i * 4 + 0] = f.x; xv[i * 4 + 1] = f.y; xv[i * 4 + 2] = f.z; xv[i * 4 + 3] = f.w;
          sum += f.x + f.y + f.z + f.w;
          sq  += f.x * f.x + f.y * f.y + f.z * f.z + f.w * f.w;
        }
      } else {
#pragma unroll
        for (int i = 0; i < PER; ++i) xv[i] = 0.f;
      }
      sum += __shfl_xor_sync(0xffffffffu, sum, 1);
      sq  += __shfl_xor_sync(0xffffffffu, sq, 1);
      const float mean = sum * (1.f / (float)CM);
      const float inv = rsqrtf(fmaxf(sq * (1.f / (float)CM) - mean * mean, 0.f) + 1e-5f);
#pragma unroll
      for (int q = 0; q < PER / 8; ++q) {
        const int cc = cBase + q * 8, kb = cc >> 6, gIdx = (cc & 63) >> 3;
        uint4 v;
        if (jAbs < n) {
          float* p = xv + q * 8;
          v.x = pack_h2(fmaf((p[0] - mean) * inv, sG[cc + 0], sB[cc + 0]), fmaf((p[1] - mean) * inv, sG[cc + 1], sB[cc + 1]));
          v.y = pack_h2(fmaf((p[2] - mean) * inv, sG[cc + 2], sB[cc + 2]), fmaf((p[3] - mean) * inv, sG[cc + 3], sB[cc + 3]));
          v.z = pack_h2(fmaf((p[4] - mean) * inv, sG[cc + 4], sB[cc + 4]), fmaf((p[5] - mean) * inv, sG[cc + 5], sB[cc + 5]));
          v.w = pack_h2(fmaf((p[6] - mean) * inv, sG[cc + 6], sB[cc + 6]), fmaf((p[7] - mean) * inv, sG[cc + 7], sB[cc + 7]));
        } else {
          v = make_uint4(0, 0, 0, 0);
        }
        *reinterpret_cast<uint4*>(myX + kb * 8192 + sw128(lnRow, gIdx)) = v;
      }
    }
    fence_proxy_async();
    named_bar_sync(1 + wg, 128);

    const bool ok0 = j0 + r0 < n, ok1 = j0 + r1 < n;
    const bool qValid = (j0 + qOut * 8) < n_pad;
    float m0 = 1.f, m1 = 1.f;
    if constexpr (HAS_MASK) {
      if (ok0) m0 = __ldg(msaMask + (size_t)s * n + j0 + r0);
      if (ok1) m1 = __ldg(msaMask + (size_t)s * n + j0 + r1);
    }

    // 1. V projection -> half transposed to [8][S*32][n_pad]
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      float acc[64];
      const uint32_t w0 = wvU + (uint32_t)(hh * 16384);
      wgmma_fence();
      wgmma_ss_n128k16_f16<0>(acc, desc_sw128(xU),      desc_sw128(w0));
      wgmma_ss_n128k16_f16<1>(acc, desc_sw128(xU + 32), desc_sw128(w0 + 32));
      wgmma_ss_n128k16_f16<1>(acc, desc_sw128(xU + 64), desc_sw128(w0 + 64));
      wgmma_ss_n128k16_f16<1>(acc, desc_sw128(xU + 96), desc_sw128(w0 + 96));
      if constexpr (CM == 128) {
        const uint32_t w1 = wvU + 32768u + (uint32_t)(hh * 16384);
        const uint32_t x1 = xU + 8192u;
        wgmma_ss_n128k16_f16<1>(acc, desc_sw128(x1),      desc_sw128(w1));
        wgmma_ss_n128k16_f16<1>(acc, desc_sw128(x1 + 32), desc_sw128(w1 + 32));
        wgmma_ss_n128k16_f16<1>(acc, desc_sw128(x1 + 64), desc_sw128(w1 + 64));
        wgmma_ss_n128k16_f16<1>(acc, desc_sw128(x1 + 96), desc_sw128(w1 + 96));
      }
      wgmma_commit();
      wgmma_wait0();
#pragma unroll
      for (int lh2 = 0; lh2 < 2; ++lh2) {
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          const int lh = 2 * lh2 + u, b = lh * 16;
          half* dst = myV + u * (D * VSTR);
          const float s0 = ok0 ? (HAS_MASK ? m0 : 1.f) : 0.f;
          const float s1 = ok1 ? (HAS_MASK ? m1 : 1.f) : 0.f;
#if LF_MPWA_V_STM
          // Fragments 0/1 span 16 channels at tokens 0..7 and 2/3 at
          // tokens 8..15. Each lane supplies its own later load address.
#pragma unroll
          for (int k = 0; k < 2; ++k) {
            const float* a = acc + b + 8 * k;
            storeV4(smem_u32(dst + (16 * k + eOut) * VSTR + qOut * 8),
                    pack_h2(a[0] * s0, a[1] * s0), pack_h2(a[4] * s0, a[5] * s0),
                    pack_h2(a[2] * s1, a[3] * s1), pack_h2(a[6] * s1, a[7] * s1));
          }
#else
          dst[(tig * 2 +  0) * VSTR + r0] = __float2half_rn(acc[b + 0]  * s0);
          dst[(tig * 2 +  1) * VSTR + r0] = __float2half_rn(acc[b + 1]  * s0);
          dst[(tig * 2 +  8) * VSTR + r0] = __float2half_rn(acc[b + 4]  * s0);
          dst[(tig * 2 +  9) * VSTR + r0] = __float2half_rn(acc[b + 5]  * s0);
          dst[(tig * 2 + 16) * VSTR + r0] = __float2half_rn(acc[b + 8]  * s0);
          dst[(tig * 2 + 17) * VSTR + r0] = __float2half_rn(acc[b + 9]  * s0);
          dst[(tig * 2 + 24) * VSTR + r0] = __float2half_rn(acc[b + 12] * s0);
          dst[(tig * 2 + 25) * VSTR + r0] = __float2half_rn(acc[b + 13] * s0);
          dst[(tig * 2 +  0) * VSTR + r1] = __float2half_rn(acc[b + 2]  * s1);
          dst[(tig * 2 +  1) * VSTR + r1] = __float2half_rn(acc[b + 3]  * s1);
          dst[(tig * 2 +  8) * VSTR + r1] = __float2half_rn(acc[b + 6]  * s1);
          dst[(tig * 2 +  9) * VSTR + r1] = __float2half_rn(acc[b + 7]  * s1);
          dst[(tig * 2 + 16) * VSTR + r1] = __float2half_rn(acc[b + 10] * s1);
          dst[(tig * 2 + 17) * VSTR + r1] = __float2half_rn(acc[b + 11] * s1);
          dst[(tig * 2 + 24) * VSTR + r1] = __float2half_rn(acc[b + 14] * s1);
          dst[(tig * 2 + 25) * VSTR + r1] = __float2half_rn(acc[b + 15] * s1);
#endif
        }
#if LF_MPWA_V_STM
        __syncwarp();
#else
        named_bar_sync(1 + wg, 128);
#endif
        if (qValid) {
#pragma unroll
          for (int u = 0; u < 2; ++u) {
            const int h = hh * 4 + 2 * lh2 + u;
#pragma unroll
            for (int ee = 0; ee < 2; ++ee) {
              const int e = eOut + 16 * ee;
              const uint4 vOut = *reinterpret_cast<const uint4*>(myV + u * (D * VSTR) + e * VSTR + qOut * 8);
              *reinterpret_cast<uint4*>(v16 + (((size_t)h * S + s) * D + e) * n_pad + j0 + qOut * 8) = vOut;
            }
          }
        }
#if LF_MPWA_V_STM
        if (lh2 == 0 || hh == 0) __syncwarp();
#else
        if (lh2 == 0 || hh == 0) named_bar_sync(1 + wg, 128);
#endif
      }
    }

    // 2. Gate projection -> sigmoid(gate) -> half [8][S][n][32]
    const int iAbs0 = j0 + r0, iAbs1 = j0 + r1;
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      float acc[64];
      const uint32_t w0 = wgU + (uint32_t)(hh * 16384);
      wgmma_fence();
      wgmma_ss_n128k16_f16<0>(acc, desc_sw128(xU),      desc_sw128(w0));
      wgmma_ss_n128k16_f16<1>(acc, desc_sw128(xU + 32), desc_sw128(w0 + 32));
      wgmma_ss_n128k16_f16<1>(acc, desc_sw128(xU + 64), desc_sw128(w0 + 64));
      wgmma_ss_n128k16_f16<1>(acc, desc_sw128(xU + 96), desc_sw128(w0 + 96));
      if constexpr (CM == 128) {
        const uint32_t w1 = wgU + 32768u + (uint32_t)(hh * 16384);
        const uint32_t x1 = xU + 8192u;
        wgmma_ss_n128k16_f16<1>(acc, desc_sw128(x1),      desc_sw128(w1));
        wgmma_ss_n128k16_f16<1>(acc, desc_sw128(x1 + 32), desc_sw128(w1 + 32));
        wgmma_ss_n128k16_f16<1>(acc, desc_sw128(x1 + 64), desc_sw128(w1 + 64));
        wgmma_ss_n128k16_f16<1>(acc, desc_sw128(x1 + 96), desc_sw128(w1 + 96));
      }
      wgmma_commit();
      wgmma_wait0();
#pragma unroll
      for (int lh = 0; lh < 4; ++lh) {
        const int b = lh * 16, h = hh * 4 + lh;
        if (ok0) {
          const uint4 out = make_uint4(
            pack_h2(sigm1(acc[b + 0]),  sigm1(acc[b + 1])),
            pack_h2(sigm1(acc[b + 4]),  sigm1(acc[b + 5])),
            pack_h2(sigm1(acc[b + 8]),  sigm1(acc[b + 9])),
            pack_h2(sigm1(acc[b + 12]), sigm1(acc[b + 13])));
          *reinterpret_cast<uint4*>(sig16 + (((size_t)h * S + s) * n + iAbs0) * D + tig * 8) = out;
        }
        if (ok1) {
          const uint4 out = make_uint4(
            pack_h2(sigm1(acc[b + 2]),  sigm1(acc[b + 3])),
            pack_h2(sigm1(acc[b + 6]),  sigm1(acc[b + 7])),
            pack_h2(sigm1(acc[b + 10]), sigm1(acc[b + 11])),
            pack_h2(sigm1(acc[b + 14]), sigm1(acc[b + 15])));
          *reinterpret_cast<uint4*>(sig16 + (((size_t)h * S + s) * n + iAbs1) * D + tig * 8) = out;
        }
      }
    }
    named_bar_sync(1 + wg, 128);
  }
#endif
}
#else
;
#endif

struct PwaParams16 {
  CUtensorMap tmW;   // [heads*n][n_pad] half, box {64, 128}, SW128B
  CUtensorMap tmV;   // [heads*S*32][n_pad] half, box {64, 128}, SW128B
  const half* sig16; // [heads][S][n][32] half
  half* out16;       // [heads][S][n][32] half
  int S, n, heads;
};

// Kernel 2a (FP16): pwa90ResV16_K<NWG, MB> (n <= 640, V stays resident in SMEM across all ti tiles!)
// NWG=2, MB=2 for n <= 320 (2 CTAs/SM = 4 WGs/SM); NWG=4, MB=1 for 321..640 (4 WGs/SM, BM=256).
// Uses wgmma_wait1() chunk pipelining so consecutive K-chunks overlap with zero WGMMA pipeline drains.
template <int NWG, int MB>
__global__ void __launch_bounds__(NWG * 128, MB)
pwa90ResV16_K(const __grid_constant__ PwaParams16 p, int chunks)
#if LF_OWN(0)
{
#if LF_MPWA90
  constexpr int BM = NWG * 64, BN = 128, BK = 64, D = 32, SG = BN / D;
  constexpr int ABYTES = BM * BK * 2, BBYTES = BN * BK * 2;
  extern __shared__ __align__(128) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sA + 2 * ABYTES;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sB + chunks * BBYTES);
  uint64_t* barV = bars + 2;

  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3;
  const int it = (p.n + BM - 1) / BM;
  const int h = blockIdx.x % p.heads;
  const int sg = blockIdx.x / p.heads;
  const int s0 = sg * SG;
  const int vRowBase = (h * p.S + s0) * D;

  if (tid == 0) {
    mbar_init(bars + 0, 1); mbar_init(bars + 1, 1); mbar_init(barV, 1);
    fence_barrier_init();
    mbar_expect(barV, (uint32_t)(chunks * BBYTES));
    for (int c = 0; c < chunks; ++c)
      tma_load_2d(sB + c * BBYTES, &p.tmV, barV, c * BK, vRowBase);
    mbar_expect(bars + 0, ABYTES);
    tma_load_2d(sA, &p.tmW, bars + 0, 0, h * p.n);
  }
  __syncthreads();
  mbar_wait(barV, 0);

#if LF_MPWA90_PHASE_REG
  uint32_t aPhaseMask = 0u;
#else
  uint32_t aPhase[2] = {0, 0};
#endif
  int aSlot = 0;
  const uint32_t sA_u = smem_u32(sA) + (uint32_t)(wg * 64 * BK * 2);
  const uint32_t sB_u = smem_u32(sB);

  for (int ti = 0; ti < it; ++ti) {
    const int i0 = ti * BM;
    const int wRowBase = h * p.n + i0;
    const int r0 = i0 + wg * 64 + wiw * 16 + g, r1 = r0 + 8;

    float acc[64];
    {
      const int cur = aSlot & 1;
#if LF_MPWA90_PHASE_REG
      mbar_wait(bars + cur, (aPhaseMask >> cur) & 1u);
      aPhaseMask ^= (1u << cur);
#else
      mbar_wait(bars + cur, aPhase[cur]);
      aPhase[cur] ^= 1;
#endif
      if (tid == 0) {
        const int nxt = cur ^ 1;
        if (chunks > 1) {
          mbar_expect(bars + nxt, ABYTES);
          tma_load_2d(sA + nxt * ABYTES, &p.tmW, bars + nxt, BK, wRowBase);
        } else if (ti + 1 < it) {
          mbar_expect(bars + nxt, ABYTES);
          tma_load_2d(sA + nxt * ABYTES, &p.tmW, bars + nxt, 0, h * p.n + (ti + 1) * BM);
        }
      }
      const uint32_t a0 = sA_u + (uint32_t)(cur * ABYTES);
      const uint32_t b0 = sB_u;
      wgmma_fence();
      wgmma_ss_n128k16_f16<0>(acc, desc_sw128(a0),      desc_sw128(b0));
      wgmma_ss_n128k16_f16<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
      wgmma_ss_n128k16_f16<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
      wgmma_ss_n128k16_f16<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
      wgmma_commit();
      aSlot++;
    }
    for (int ch = 1; ch < chunks; ++ch) {
      wgmma_wait0();
      __syncthreads();
      const int cur = aSlot & 1;
#if LF_MPWA90_PHASE_REG
      mbar_wait(bars + cur, (aPhaseMask >> cur) & 1u);
      aPhaseMask ^= (1u << cur);
#else
      mbar_wait(bars + cur, aPhase[cur]);
      aPhase[cur] ^= 1;
#endif
      if (tid == 0) {
        const int nxt = cur ^ 1;
        if (ch + 1 < chunks) {
          mbar_expect(bars + nxt, ABYTES);
          tma_load_2d(sA + nxt * ABYTES, &p.tmW, bars + nxt, (ch + 1) * BK, wRowBase);
        } else if (ti + 1 < it) {
          mbar_expect(bars + nxt, ABYTES);
          tma_load_2d(sA + nxt * ABYTES, &p.tmW, bars + nxt, 0, h * p.n + (ti + 1) * BM);
        }
      }
      const uint32_t a0 = sA_u + (uint32_t)(cur * ABYTES);
      const uint32_t b0 = sB_u + (uint32_t)(ch * BBYTES);
      wgmma_fence();
      wgmma_ss_n128k16_f16<1>(acc, desc_sw128(a0),      desc_sw128(b0));
      wgmma_ss_n128k16_f16<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
      wgmma_ss_n128k16_f16<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
      wgmma_ss_n128k16_f16<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
      wgmma_commit();
      aSlot++;
    }

    uint4 sgR0[SG], sgR1[SG];
#pragma unroll
    for (int ss = 0; ss < SG; ++ss) {
      const int sAbs = s0 + ss;
      if (sAbs < p.S && r0 < p.n)
        sgR0[ss] = __ldg(reinterpret_cast<const uint4*>(p.sig16 + (((size_t)h * p.S + sAbs) * p.n + r0) * D + tig * 8));
      if (sAbs < p.S && r1 < p.n)
        sgR1[ss] = __ldg(reinterpret_cast<const uint4*>(p.sig16 + (((size_t)h * p.S + sAbs) * p.n + r1) * D + tig * 8));
    }
    wgmma_wait0();
    if (ti + 1 < it) __syncthreads();

#pragma unroll
    for (int ss = 0; ss < SG; ++ss) {
      const int sAbs = s0 + ss;
      if (sAbs >= p.S) continue;
      const int b = ss * 16;
      if (r0 < p.n) {
        const size_t baseOff = (((size_t)h * p.S + sAbs) * p.n + r0) * D;
        const float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(&sgR0[ss].x));
        const float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(&sgR0[ss].y));
        const float2 g2 = __half22float2(*reinterpret_cast<const __half2*>(&sgR0[ss].z));
        const float2 g3 = __half22float2(*reinterpret_cast<const __half2*>(&sgR0[ss].w));
        const uint4 out = make_uint4(
          pack_h2(acc[b + 0] * g0.x,  acc[b + 1] * g0.y),
          pack_h2(acc[b + 4] * g1.x,  acc[b + 5] * g1.y),
          pack_h2(acc[b + 8] * g2.x,  acc[b + 9] * g2.y),
          pack_h2(acc[b + 12] * g3.x, acc[b + 13] * g3.y));
        *reinterpret_cast<uint4*>(p.out16 + baseOff + tig * 8) = out;
      }
      if (r1 < p.n) {
        const size_t baseOff = (((size_t)h * p.S + sAbs) * p.n + r1) * D;
        const float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(&sgR1[ss].x));
        const float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(&sgR1[ss].y));
        const float2 g2 = __half22float2(*reinterpret_cast<const __half2*>(&sgR1[ss].z));
        const float2 g3 = __half22float2(*reinterpret_cast<const __half2*>(&sgR1[ss].w));
        const uint4 out = make_uint4(
          pack_h2(acc[b + 2] * g0.x,  acc[b + 3] * g0.y),
          pack_h2(acc[b + 6] * g1.x,  acc[b + 7] * g1.y),
          pack_h2(acc[b + 10] * g2.x, acc[b + 11] * g2.y),
          pack_h2(acc[b + 14] * g3.x, acc[b + 15] * g3.y));
        *reinterpret_cast<uint4*>(p.out16 + baseOff + tig * 8) = out;
      }
    }
  }
#endif
}
#else
;
#endif

#if LF_MPWA_RESV_128 && LF_MPWA_WS
// Kernel 2a-ws (FP16): 3-WG warp-specialized pwa90ResV16WsK<BN, NST> (NST-stage sA ring + resident sB for n <= 640, wgmma_wait1, bit-exact)
// BN=128, NST=4: chunks <= 10 (L <= 640, SG=4, <= 229,504 B SMEM)
template <int BN, int NST>
__global__ void __launch_bounds__(384, 1)
pwa90ResV16WsK(const __grid_constant__ PwaParams16 p, int chunks)
#if LF_OWN(0)
{
#if LF_MPWA90
  static_assert(BN == 128 && NST > 0, "pwa90ResV16WsK requires BN == 128 and NST > 0");
  constexpr int BM = 128, BK = 64, D = 32, SG = BN / D;
  constexpr int ABYTES = BM * BK * 2, BBYTES = BN * BK * 2;
  extern __shared__ __align__(128) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sA + NST * ABYTES;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sB + chunks * BBYTES);
  uint64_t* aFull = bars;
  uint64_t* aEmpty = bars + NST;
  uint64_t* barV = aEmpty + NST;

  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int it = (p.n + BM - 1) / BM;
  const int h = blockIdx.x % p.heads;
  const int sg = blockIdx.x / p.heads;
  const int s0 = sg * SG;
  const int vRowBase = (h * p.S + s0) * D;

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tmW), "l"(&p.tmV));
    for (int i = 0; i < NST; ++i) { mbar_init(aFull + i, 1); mbar_init(aEmpty + i, 2); }
    mbar_init(barV, 1);
    fence_barrier_init();
  }
  __syncthreads();

  if (wg == 2) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (tid == 256) {
      mbar_expect(barV, (uint32_t)(chunks * BBYTES));
      for (int c = 0; c < chunks; ++c)
        tma_load_2d(sB + c * BBYTES, &p.tmV, barV, c * BK, vRowBase);
      int s = 0;
      uint32_t lap = 0u;
      bool wrapped = false;
      for (int ti = 0; ti < it; ++ti) {
        const int wRowBase = h * p.n + ti * BM;
        for (int ch = 0; ch < chunks; ++ch) {
          if (wrapped) mbar_wait(aEmpty + s, lap ^ 1u);
          mbar_expect(aFull + s, ABYTES);
          tma_load_2d(sA + s * ABYTES, &p.tmW, aFull + s, ch * BK, wRowBase);
          if (++s == NST) { s = 0; lap ^= 1u; wrapped = true; }
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
  const int g = lane >> 2, tig = lane & 3;
  const bool lead = (wiw == 0 && lane == 0);
  const uint32_t sA_u = smem_u32(sA) + (uint32_t)(wg * 64 * BK * 2);
  const uint32_t sB_u = smem_u32(sB);
  mbar_wait(barV, 0);

  int s = 0;
  uint32_t lap = 0u;
  for (int ti = 0; ti < it; ++ti) {
    const int i0 = ti * BM;
    const int r0 = i0 + wg * 64 + wiw * 16 + g, r1 = r0 + 8;
    float acc[64];
    int prevS;
    {
      mbar_wait(aFull + s, lap);
      const uint32_t a0 = sA_u + (uint32_t)(s * ABYTES);
      const uint32_t b0 = sB_u;
      wgmma_fence();
      wgmma_ss_n128k16_f16<0>(acc, desc_sw128(a0),      desc_sw128(b0));
      wgmma_ss_n128k16_f16<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
      wgmma_ss_n128k16_f16<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
      wgmma_ss_n128k16_f16<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
      wgmma_commit();
      prevS = s;
      if (++s == NST) { s = 0; lap ^= 1u; }
    }
    for (int ch = 1; ch < chunks; ++ch) {
      mbar_wait(aFull + s, lap);
      const uint32_t a0 = sA_u + (uint32_t)(s * ABYTES);
      const uint32_t b0 = sB_u + (uint32_t)(ch * BBYTES);
      wgmma_fence();
      wgmma_ss_n128k16_f16<1>(acc, desc_sw128(a0),      desc_sw128(b0));
      wgmma_ss_n128k16_f16<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
      wgmma_ss_n128k16_f16<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
      wgmma_ss_n128k16_f16<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
      wgmma_commit();
      wgmma_wait1();
      if (lead) mbar_arrive(aEmpty + prevS);
      prevS = s;
      if (++s == NST) { s = 0; lap ^= 1u; }
    }

    uint4 sgR0[SG], sgR1[SG];
#pragma unroll
    for (int ss = 0; ss < SG; ++ss) {
      const int sAbs = s0 + ss;
      if (sAbs < p.S && r0 < p.n)
        sgR0[ss] = __ldg(reinterpret_cast<const uint4*>(p.sig16 + (((size_t)h * p.S + sAbs) * p.n + r0) * D + tig * 8));
      if (sAbs < p.S && r1 < p.n)
        sgR1[ss] = __ldg(reinterpret_cast<const uint4*>(p.sig16 + (((size_t)h * p.S + sAbs) * p.n + r1) * D + tig * 8));
    }
    wgmma_wait0();
    wgmma_fence64(acc);
    if (lead) mbar_arrive(aEmpty + prevS);

#pragma unroll
    for (int ss = 0; ss < SG; ++ss) {
      const int sAbs = s0 + ss;
      if (sAbs >= p.S) continue;
      const int b = ss * 16;
      if (r0 < p.n) {
        const size_t baseOff = (((size_t)h * p.S + sAbs) * p.n + r0) * D;
        const float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(&sgR0[ss].x));
        const float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(&sgR0[ss].y));
        const float2 g2 = __half22float2(*reinterpret_cast<const __half2*>(&sgR0[ss].z));
        const float2 g3 = __half22float2(*reinterpret_cast<const __half2*>(&sgR0[ss].w));
        const uint4 out = make_uint4(
          pack_h2(acc[b + 0] * g0.x,  acc[b + 1] * g0.y),
          pack_h2(acc[b + 4] * g1.x,  acc[b + 5] * g1.y),
          pack_h2(acc[b + 8] * g2.x,  acc[b + 9] * g2.y),
          pack_h2(acc[b + 12] * g3.x, acc[b + 13] * g3.y));
        *reinterpret_cast<uint4*>(p.out16 + baseOff + tig * 8) = out;
      }
      if (r1 < p.n) {
        const size_t baseOff = (((size_t)h * p.S + sAbs) * p.n + r1) * D;
        const float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(&sgR1[ss].x));
        const float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(&sgR1[ss].y));
        const float2 g2 = __half22float2(*reinterpret_cast<const __half2*>(&sgR1[ss].z));
        const float2 g3 = __half22float2(*reinterpret_cast<const __half2*>(&sgR1[ss].w));
        const uint4 out = make_uint4(
          pack_h2(acc[b + 2] * g0.x,  acc[b + 3] * g0.y),
          pack_h2(acc[b + 6] * g1.x,  acc[b + 7] * g1.y),
          pack_h2(acc[b + 10] * g2.x, acc[b + 11] * g2.y),
          pack_h2(acc[b + 14] * g3.x, acc[b + 15] * g3.y));
        *reinterpret_cast<uint4*>(p.out16 + baseOff + tig * 8) = out;
      }
    }
  }
#endif
}
#else
;
#endif
#endif

// Kernel 2b (FP16): pwa90Stream16K (n > 640, 2 ping-pong stages of A + B = 64 KB SMEM)
__global__ void __launch_bounds__(256, 2)
pwa90Stream16K(const __grid_constant__ PwaParams16 p, int chunks)
#if LF_OWN(0)
{
#if LF_MPWA90
  constexpr int BM = 128, BN = 128, BK = 64, D = 32, SG = BN / D;
  constexpr int ABYTES = BM * BK * 2, BBYTES = BN * BK * 2, SBYTES = ABYTES + BBYTES;
  extern __shared__ __align__(128) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + 2 * ABYTES;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sB + 2 * BBYTES);

  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3;
  const int it = (p.n + BM - 1) / BM;
  const int h = blockIdx.x % p.heads;
  const int ti = (blockIdx.x / p.heads) % it;
  const int sg = blockIdx.x / (p.heads * it);
  const int i0 = ti * BM, s0 = sg * SG;
  const int wRowBase = h * p.n + i0, vRowBase = (h * p.S + s0) * D;

  if (tid == 0) {
    mbar_init(bars + 0, 1); mbar_init(bars + 1, 1);
    fence_barrier_init();
    mbar_expect(bars + 0, SBYTES);
    tma_load_2d(sA, &p.tmW, bars + 0, 0, wRowBase);
    tma_load_2d(sB, &p.tmV, bars + 0, 0, vRowBase);
  }
  __syncthreads();

#if LF_MPWA90_PHASE_REG
  uint32_t phaseMask = 0u;
#else
  uint32_t phase[2] = {0, 0};
#endif
  const uint32_t sA_u = smem_u32(sA) + (uint32_t)(wg * 64 * BK * 2);
  const uint32_t sB_u = smem_u32(sB);
  float acc[64];

  {
#if LF_MPWA90_PHASE_REG
    mbar_wait(bars + 0, phaseMask & 1u); phaseMask ^= 1u;
#else
    mbar_wait(bars + 0, phase[0]); phase[0] ^= 1;
#endif
    if (tid == 0 && chunks > 1) {
      mbar_expect(bars + 1, SBYTES);
      tma_load_2d(sA + ABYTES, &p.tmW, bars + 1, BK, wRowBase);
      tma_load_2d(sB + BBYTES, &p.tmV, bars + 1, BK, vRowBase);
    }
    wgmma_fence();
    wgmma_ss_n128k16_f16<0>(acc, desc_sw128(sA_u),      desc_sw128(sB_u));
    wgmma_ss_n128k16_f16<1>(acc, desc_sw128(sA_u + 32), desc_sw128(sB_u + 32));
    wgmma_ss_n128k16_f16<1>(acc, desc_sw128(sA_u + 64), desc_sw128(sB_u + 64));
    wgmma_ss_n128k16_f16<1>(acc, desc_sw128(sA_u + 96), desc_sw128(sB_u + 96));
    wgmma_commit();
  }
  for (int ch = 1; ch < chunks; ++ch) {
    wgmma_wait0();
    __syncthreads();
    const int cur = ch & 1, nxt = cur ^ 1;
#if LF_MPWA90_PHASE_REG
    mbar_wait(bars + cur, (phaseMask >> cur) & 1u); phaseMask ^= (1u << cur);
#else
    mbar_wait(bars + cur, phase[cur]); phase[cur] ^= 1;
#endif
    if (tid == 0 && ch + 1 < chunks) {
      mbar_expect(bars + nxt, SBYTES);
      tma_load_2d(sA + nxt * ABYTES, &p.tmW, bars + nxt, (ch + 1) * BK, wRowBase);
      tma_load_2d(sB + nxt * BBYTES, &p.tmV, bars + nxt, (ch + 1) * BK, vRowBase);
    }
    const uint32_t a0 = sA_u + (uint32_t)(cur * ABYTES);
    const uint32_t b0 = sB_u + (uint32_t)(cur * BBYTES);
    wgmma_fence();
    wgmma_ss_n128k16_f16<1>(acc, desc_sw128(a0),      desc_sw128(b0));
    wgmma_ss_n128k16_f16<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
    wgmma_ss_n128k16_f16<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
    wgmma_ss_n128k16_f16<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
    wgmma_commit();
  }

  const int r0 = i0 + wg * 64 + wiw * 16 + g, r1 = r0 + 8;
  uint4 sgR0[SG], sgR1[SG];
#pragma unroll
  for (int ss = 0; ss < SG; ++ss) {
    const int sAbs = s0 + ss;
    if (sAbs < p.S && r0 < p.n)
      sgR0[ss] = __ldg(reinterpret_cast<const uint4*>(p.sig16 + (((size_t)h * p.S + sAbs) * p.n + r0) * D + tig * 8));
    if (sAbs < p.S && r1 < p.n)
      sgR1[ss] = __ldg(reinterpret_cast<const uint4*>(p.sig16 + (((size_t)h * p.S + sAbs) * p.n + r1) * D + tig * 8));
  }
  wgmma_wait0();

#pragma unroll
  for (int ss = 0; ss < SG; ++ss) {
    const int sAbs = s0 + ss;
    if (sAbs >= p.S) continue;
    const int b = ss * 16;
    if (r0 < p.n) {
      const size_t baseOff = (((size_t)h * p.S + sAbs) * p.n + r0) * D;
      const float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(&sgR0[ss].x));
      const float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(&sgR0[ss].y));
      const float2 g2 = __half22float2(*reinterpret_cast<const __half2*>(&sgR0[ss].z));
      const float2 g3 = __half22float2(*reinterpret_cast<const __half2*>(&sgR0[ss].w));
      const uint4 out = make_uint4(
        pack_h2(acc[b + 0] * g0.x,  acc[b + 1] * g0.y),
        pack_h2(acc[b + 4] * g1.x,  acc[b + 5] * g1.y),
        pack_h2(acc[b + 8] * g2.x,  acc[b + 9] * g2.y),
        pack_h2(acc[b + 12] * g3.x, acc[b + 13] * g3.y));
      *reinterpret_cast<uint4*>(p.out16 + baseOff + tig * 8) = out;
    }
    if (r1 < p.n) {
      const size_t baseOff = (((size_t)h * p.S + sAbs) * p.n + r1) * D;
      const float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(&sgR1[ss].x));
      const float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(&sgR1[ss].y));
      const float2 g2 = __half22float2(*reinterpret_cast<const __half2*>(&sgR1[ss].z));
      const float2 g3 = __half22float2(*reinterpret_cast<const __half2*>(&sgR1[ss].w));
      const uint4 out = make_uint4(
        pack_h2(acc[b + 2] * g0.x,  acc[b + 3] * g0.y),
        pack_h2(acc[b + 6] * g1.x,  acc[b + 7] * g1.y),
        pack_h2(acc[b + 10] * g2.x, acc[b + 11] * g2.y),
        pack_h2(acc[b + 14] * g3.x, acc[b + 15] * g3.y));
      *reinterpret_cast<uint4*>(p.out16 + baseOff + tig * 8) = out;
    }
  }
#endif
}
#else
;
#endif

// Kernel 2b-ws (FP16): 3-WG warp-specialized persistent pwa90Stream16WsK (BM=256, BN=128, NST=4, L2 ti2-inner, bit-exact)
__global__ void __launch_bounds__(384, 1)
pwa90Stream16WsK(const __grid_constant__ PwaParams16 p, int chunks, int totalTiles)
#if LF_OWN(0)
{
#if LF_MPWA90
  constexpr int BM_HALF = 128, BM = 256, BN = 128, BK = 64, D = 32, SG = BN / D, NST = 4;
  constexpr int ABYTES = BM_HALF * BK * 2, BBYTES = BN * BK * 2, STAGE = 2 * ABYTES + BBYTES;
  extern __shared__ __align__(128) uint8_t sm[];
  uint64_t* full = reinterpret_cast<uint64_t*>(sm + NST * STAGE);
  uint64_t* empty = full + NST;

  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int it2 = (p.n + BM - 1) / BM;

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tmW), "l"(&p.tmV));
    for (int i = 0; i < NST; ++i) { mbar_init(full + i, 1); mbar_init(empty + i, 2); }
    fence_barrier_init();
  }
  __syncthreads();

  if (wg == 2) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (tid == 256) {
      int u = 0;
      for (int tile = (int)blockIdx.x; tile < totalTiles; tile += (int)gridDim.x) {
        const int ti2 = tile % it2;
        const int h   = (tile / it2) % p.heads;
        const int sg  = tile / (it2 * p.heads);
        const int i0 = ti2 * BM, s0 = sg * SG;
        const bool hasHi = (i0 + BM_HALF < p.n);
        const int wRow0 = h * p.n + i0, vRow0 = (h * p.S + s0) * D;
        const uint32_t tx = hasHi ? (uint32_t)STAGE : (uint32_t)(ABYTES + BBYTES);
        for (int ch = 0; ch < chunks; ++ch, ++u) {
          const int s = u & (NST - 1), lap = u >> 2;
          if (u >= NST) mbar_wait(empty + s, (uint32_t)((lap - 1) & 1));
          uint8_t* st = sm + s * STAGE;
          mbar_expect(full + s, tx);
          tma_load_2d(st,              &p.tmW, full + s, ch * BK, wRow0);
          if (hasHi) tma_load_2d(st + ABYTES, &p.tmW, full + s, ch * BK, wRow0 + BM_HALF);
          tma_load_2d(st + 2 * ABYTES, &p.tmV, full + s, ch * BK, vRow0);
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
  const int g = lane >> 2, tig = lane & 3;
  const bool lead = (wiw == 0 && lane == 0);
  const uint32_t sBase = smem_u32(sm);
  const uint32_t wgOff = (uint32_t)(wg * 64 * BK * 2);
  int u = 0;

  for (int tile = (int)blockIdx.x; tile < totalTiles; tile += (int)gridDim.x) {
    const int ti2 = tile % it2;
    const int h   = (tile / it2) % p.heads;
    const int sg  = tile / (it2 * p.heads);
    const int i0 = ti2 * BM, s0 = sg * SG;
    const bool hasHi = (i0 + BM_HALF < p.n);

    float acc0[64], acc1[64];
    int prevS;
    {
      const int s = u & (NST - 1), lap = u >> 2;
      mbar_wait(full + s, (uint32_t)(lap & 1));
      const uint32_t st = sBase + (uint32_t)(s * STAGE);
      const uint32_t a0 = st + wgOff, a1 = a0 + ABYTES, b0 = st + 2 * ABYTES;
      wgmma_fence();
      wgmma_ss_n128k16_f16<0>(acc0, desc_sw128(a0),      desc_sw128(b0));
      wgmma_ss_n128k16_f16<1>(acc0, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
      wgmma_ss_n128k16_f16<1>(acc0, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
      wgmma_ss_n128k16_f16<1>(acc0, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
      if (hasHi) {
        wgmma_fence();
        wgmma_ss_n128k16_f16<0>(acc1, desc_sw128(a1),      desc_sw128(b0));
        wgmma_ss_n128k16_f16<1>(acc1, desc_sw128(a1 + 32), desc_sw128(b0 + 32));
        wgmma_ss_n128k16_f16<1>(acc1, desc_sw128(a1 + 64), desc_sw128(b0 + 64));
        wgmma_ss_n128k16_f16<1>(acc1, desc_sw128(a1 + 96), desc_sw128(b0 + 96));
      }
      wgmma_commit();
      prevS = s;
      ++u;
    }
    for (int ch = 1; ch < chunks; ++ch, ++u) {
      const int s = u & (NST - 1), lap = u >> 2;
      mbar_wait(full + s, (uint32_t)(lap & 1));
      const uint32_t st = sBase + (uint32_t)(s * STAGE);
      const uint32_t a0 = st + wgOff, a1 = a0 + ABYTES, b0 = st + 2 * ABYTES;
      wgmma_fence();
      wgmma_ss_n128k16_f16<1>(acc0, desc_sw128(a0),      desc_sw128(b0));
      wgmma_ss_n128k16_f16<1>(acc0, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
      wgmma_ss_n128k16_f16<1>(acc0, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
      wgmma_ss_n128k16_f16<1>(acc0, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
      if (hasHi) {
        wgmma_fence();
        wgmma_ss_n128k16_f16<1>(acc1, desc_sw128(a1),      desc_sw128(b0));
        wgmma_ss_n128k16_f16<1>(acc1, desc_sw128(a1 + 32), desc_sw128(b0 + 32));
        wgmma_ss_n128k16_f16<1>(acc1, desc_sw128(a1 + 64), desc_sw128(b0 + 64));
        wgmma_ss_n128k16_f16<1>(acc1, desc_sw128(a1 + 96), desc_sw128(b0 + 96));
      }
      wgmma_commit();
      wgmma_wait1();
      if (lead) mbar_arrive(empty + prevS);
      prevS = s;
    }

#if LF_MPWA_SIG_HOIST
    {
      const int r0_0 = i0 + wg * 64 + wiw * 16 + g, r1_0 = r0_0 + 8;
      const int r0_1 = i0 + BM_HALF + wg * 64 + wiw * 16 + g, r1_1 = r0_1 + 8;
      uint4 sgR0_0[SG], sgR1_0[SG], sgR0_1[SG], sgR1_1[SG];
#pragma unroll
      for (int ss = 0; ss < SG; ++ss) {
        const int sAbs = s0 + ss;
        if (sAbs < p.S) {
          if (r0_0 < p.n) sgR0_0[ss] = __ldg(reinterpret_cast<const uint4*>(p.sig16 + (((size_t)h * p.S + sAbs) * p.n + r0_0) * D + tig * 8));
          if (r1_0 < p.n) sgR1_0[ss] = __ldg(reinterpret_cast<const uint4*>(p.sig16 + (((size_t)h * p.S + sAbs) * p.n + r1_0) * D + tig * 8));
          if (hasHi && r0_1 < p.n) sgR0_1[ss] = __ldg(reinterpret_cast<const uint4*>(p.sig16 + (((size_t)h * p.S + sAbs) * p.n + r0_1) * D + tig * 8));
          if (hasHi && r1_1 < p.n) sgR1_1[ss] = __ldg(reinterpret_cast<const uint4*>(p.sig16 + (((size_t)h * p.S + sAbs) * p.n + r1_1) * D + tig * 8));
        }
      }
      wgmma_wait0();
      if (lead) mbar_arrive(empty + prevS);
      auto emitAcc = [&](int r0, int r1, float (&acc)[64], const uint4 (&sgR0)[SG], const uint4 (&sgR1)[SG]) __attribute__((always_inline)) {
        wgmma_fence64(acc);
#pragma unroll
        for (int ss = 0; ss < SG; ++ss) {
          const int sAbs = s0 + ss;
          if (sAbs >= p.S) continue;
          const int b = ss * 16;
          if (r0 < p.n) {
            const size_t baseOff = (((size_t)h * p.S + sAbs) * p.n + r0) * D;
            const float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(&sgR0[ss].x));
            const float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(&sgR0[ss].y));
            const float2 g2 = __half22float2(*reinterpret_cast<const __half2*>(&sgR0[ss].z));
            const float2 g3 = __half22float2(*reinterpret_cast<const __half2*>(&sgR0[ss].w));
            *reinterpret_cast<uint4*>(p.out16 + baseOff + tig * 8) = make_uint4(
              pack_h2(acc[b + 0] * g0.x,  acc[b + 1] * g0.y),
              pack_h2(acc[b + 4] * g1.x,  acc[b + 5] * g1.y),
              pack_h2(acc[b + 8] * g2.x,  acc[b + 9] * g2.y),
              pack_h2(acc[b + 12] * g3.x, acc[b + 13] * g3.y));
          }
          if (r1 < p.n) {
            const size_t baseOff = (((size_t)h * p.S + sAbs) * p.n + r1) * D;
            const float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(&sgR1[ss].x));
            const float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(&sgR1[ss].y));
            const float2 g2 = __half22float2(*reinterpret_cast<const __half2*>(&sgR1[ss].z));
            const float2 g3 = __half22float2(*reinterpret_cast<const __half2*>(&sgR1[ss].w));
            *reinterpret_cast<uint4*>(p.out16 + baseOff + tig * 8) = make_uint4(
              pack_h2(acc[b + 2] * g0.x,  acc[b + 3] * g0.y),
              pack_h2(acc[b + 6] * g1.x,  acc[b + 7] * g1.y),
              pack_h2(acc[b + 10] * g2.x, acc[b + 11] * g2.y),
              pack_h2(acc[b + 14] * g3.x, acc[b + 15] * g3.y));
          }
        }
      };
      emitAcc(r0_0, r1_0, acc0, sgR0_0, sgR1_0);
      if (hasHi) emitAcc(r0_1, r1_1, acc1, sgR0_1, sgR1_1);
    }
#else
    auto storeHalf = [&](int rBase, float (&acc)[64], bool doWait) __attribute__((always_inline)) {
      const int r0 = rBase + wg * 64 + wiw * 16 + g, r1 = r0 + 8;
      uint4 sgR0[SG], sgR1[SG];
#pragma unroll
      for (int ss = 0; ss < SG; ++ss) {
        const int sAbs = s0 + ss;
        if (sAbs < p.S && r0 < p.n)
          sgR0[ss] = __ldg(reinterpret_cast<const uint4*>(p.sig16 + (((size_t)h * p.S + sAbs) * p.n + r0) * D + tig * 8));
        if (sAbs < p.S && r1 < p.n)
          sgR1[ss] = __ldg(reinterpret_cast<const uint4*>(p.sig16 + (((size_t)h * p.S + sAbs) * p.n + r1) * D + tig * 8));
      }
      if (doWait) {
        wgmma_wait0();
        if (lead) mbar_arrive(empty + prevS);
      }
      wgmma_fence64(acc);
#pragma unroll
      for (int ss = 0; ss < SG; ++ss) {
        const int sAbs = s0 + ss;
        if (sAbs >= p.S) continue;
        const int b = ss * 16;
        if (r0 < p.n) {
          const size_t baseOff = (((size_t)h * p.S + sAbs) * p.n + r0) * D;
          const float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(&sgR0[ss].x));
          const float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(&sgR0[ss].y));
          const float2 g2 = __half22float2(*reinterpret_cast<const __half2*>(&sgR0[ss].z));
          const float2 g3 = __half22float2(*reinterpret_cast<const __half2*>(&sgR0[ss].w));
          *reinterpret_cast<uint4*>(p.out16 + baseOff + tig * 8) = make_uint4(
            pack_h2(acc[b + 0] * g0.x,  acc[b + 1] * g0.y),
            pack_h2(acc[b + 4] * g1.x,  acc[b + 5] * g1.y),
            pack_h2(acc[b + 8] * g2.x,  acc[b + 9] * g2.y),
            pack_h2(acc[b + 12] * g3.x, acc[b + 13] * g3.y));
        }
        if (r1 < p.n) {
          const size_t baseOff = (((size_t)h * p.S + sAbs) * p.n + r1) * D;
          const float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(&sgR1[ss].x));
          const float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(&sgR1[ss].y));
          const float2 g2 = __half22float2(*reinterpret_cast<const __half2*>(&sgR1[ss].z));
          const float2 g3 = __half22float2(*reinterpret_cast<const __half2*>(&sgR1[ss].w));
          *reinterpret_cast<uint4*>(p.out16 + baseOff + tig * 8) = make_uint4(
            pack_h2(acc[b + 2] * g0.x,  acc[b + 3] * g0.y),
            pack_h2(acc[b + 6] * g1.x,  acc[b + 7] * g1.y),
            pack_h2(acc[b + 10] * g2.x, acc[b + 11] * g2.y),
            pack_h2(acc[b + 14] * g3.x, acc[b + 15] * g3.y));
        }
      }
    };
    storeHalf(i0, acc0, true);
    if (hasHi) storeHalf(i0 + BM_HALF, acc1, false);
#endif
  }
#endif
}
#else
;
#endif

#if LF_MPWA_WS && LF_MPWA_STREAM_WS
// Kernel 2b-ws-long (FP16): 3-WG persistent pwa90Stream16WsLongK for n > 1280 (BM=256, BN=128, NST=4, h-outer L2 order, bit-exact)
__global__ void __launch_bounds__(384, 1)
pwa90Stream16WsLongK(const __grid_constant__ PwaParams16 p, int chunks, int totalTiles)
#if LF_OWN(3)
{
#if LF_MPWA90
  constexpr int BM_HALF = 128, BM = 256, BN = 128, BK = 64, D = 32, SG = BN / D, NST = 4;
  constexpr int ABYTES = BM_HALF * BK * 2, BBYTES = BN * BK * 2, STAGE = 2 * ABYTES + BBYTES;
  extern __shared__ __align__(128) uint8_t sm[];
  uint64_t* full = reinterpret_cast<uint64_t*>(sm + NST * STAGE);
  uint64_t* empty = full + NST;

  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int it2 = (p.n + BM - 1) / BM;
  const int nsg = (p.S + SG - 1) / SG;

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tmW), "l"(&p.tmV));
    for (int i = 0; i < NST; ++i) { mbar_init(full + i, 1); mbar_init(empty + i, 2); }
    fence_barrier_init();
  }
  __syncthreads();

  if (wg == 2) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (tid == 256) {
      int u = 0;
      for (int tile = (int)blockIdx.x; tile < totalTiles; tile += (int)gridDim.x) {
        const int ti2 = tile % it2;
        const int sg  = (tile / it2) % nsg;
        const int h   = tile / (it2 * nsg);
        const int i0 = ti2 * BM, s0 = sg * SG;
        const bool hasHi = (i0 + BM_HALF < p.n);
        const int wRow0 = h * p.n + i0, vRow0 = (h * p.S + s0) * D;
        const uint32_t tx = hasHi ? (uint32_t)STAGE : (uint32_t)(ABYTES + BBYTES);
        for (int ch = 0; ch < chunks; ++ch, ++u) {
          const int s = u & (NST - 1), lap = u >> 2;
          if (u >= NST) mbar_wait(empty + s, (uint32_t)((lap - 1) & 1));
          uint8_t* st = sm + s * STAGE;
          mbar_expect(full + s, tx);
          tma_load_2d(st,              &p.tmW, full + s, ch * BK, wRow0);
          if (hasHi) tma_load_2d(st + ABYTES, &p.tmW, full + s, ch * BK, wRow0 + BM_HALF);
          tma_load_2d(st + 2 * ABYTES, &p.tmV, full + s, ch * BK, vRow0);
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
  const int g = lane >> 2, tig = lane & 3;
  const bool lead = (wiw == 0 && lane == 0);
  const uint32_t sBase = smem_u32(sm);
  const uint32_t wgOff = (uint32_t)(wg * 64 * BK * 2);
  int u = 0;

  for (int tile = (int)blockIdx.x; tile < totalTiles; tile += (int)gridDim.x) {
    const int ti2 = tile % it2;
    const int sg  = (tile / it2) % nsg;
    const int h   = tile / (it2 * nsg);
    const int i0 = ti2 * BM, s0 = sg * SG;
    const bool hasHi = (i0 + BM_HALF < p.n);

    float acc0[64], acc1[64];
    int prevS;
    {
      const int s = u & (NST - 1), lap = u >> 2;
      mbar_wait(full + s, (uint32_t)(lap & 1));
      const uint32_t st = sBase + (uint32_t)(s * STAGE);
      const uint32_t a0 = st + wgOff, a1 = a0 + ABYTES, b0 = st + 2 * ABYTES;
      wgmma_fence();
      wgmma_ss_n128k16_f16<0>(acc0, desc_sw128(a0),      desc_sw128(b0));
      wgmma_ss_n128k16_f16<1>(acc0, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
      wgmma_ss_n128k16_f16<1>(acc0, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
      wgmma_ss_n128k16_f16<1>(acc0, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
      if (hasHi) {
        wgmma_fence();
        wgmma_ss_n128k16_f16<0>(acc1, desc_sw128(a1),      desc_sw128(b0));
        wgmma_ss_n128k16_f16<1>(acc1, desc_sw128(a1 + 32), desc_sw128(b0 + 32));
        wgmma_ss_n128k16_f16<1>(acc1, desc_sw128(a1 + 64), desc_sw128(b0 + 64));
        wgmma_ss_n128k16_f16<1>(acc1, desc_sw128(a1 + 96), desc_sw128(b0 + 96));
      }
      wgmma_commit();
      prevS = s;
      ++u;
    }
    for (int ch = 1; ch < chunks; ++ch, ++u) {
      const int s = u & (NST - 1), lap = u >> 2;
      mbar_wait(full + s, (uint32_t)(lap & 1));
      const uint32_t st = sBase + (uint32_t)(s * STAGE);
      const uint32_t a0 = st + wgOff, a1 = a0 + ABYTES, b0 = st + 2 * ABYTES;
      wgmma_fence();
      wgmma_ss_n128k16_f16<1>(acc0, desc_sw128(a0),      desc_sw128(b0));
      wgmma_ss_n128k16_f16<1>(acc0, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
      wgmma_ss_n128k16_f16<1>(acc0, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
      wgmma_ss_n128k16_f16<1>(acc0, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
      if (hasHi) {
        wgmma_fence();
        wgmma_ss_n128k16_f16<1>(acc1, desc_sw128(a1),      desc_sw128(b0));
        wgmma_ss_n128k16_f16<1>(acc1, desc_sw128(a1 + 32), desc_sw128(b0 + 32));
        wgmma_ss_n128k16_f16<1>(acc1, desc_sw128(a1 + 64), desc_sw128(b0 + 64));
        wgmma_ss_n128k16_f16<1>(acc1, desc_sw128(a1 + 96), desc_sw128(b0 + 96));
      }
      wgmma_commit();
      wgmma_wait1();
      if (lead) mbar_arrive(empty + prevS);
      prevS = s;
    }

#if LF_MPWA_SIG_HOIST
    {
      const int r0_0 = i0 + wg * 64 + wiw * 16 + g, r1_0 = r0_0 + 8;
      const int r0_1 = i0 + BM_HALF + wg * 64 + wiw * 16 + g, r1_1 = r0_1 + 8;
      uint4 sgR0_0[SG], sgR1_0[SG], sgR0_1[SG], sgR1_1[SG];
#pragma unroll
      for (int ss = 0; ss < SG; ++ss) {
        const int sAbs = s0 + ss;
        if (sAbs < p.S) {
          if (r0_0 < p.n) sgR0_0[ss] = __ldg(reinterpret_cast<const uint4*>(p.sig16 + (((size_t)h * p.S + sAbs) * p.n + r0_0) * D + tig * 8));
          if (r1_0 < p.n) sgR1_0[ss] = __ldg(reinterpret_cast<const uint4*>(p.sig16 + (((size_t)h * p.S + sAbs) * p.n + r1_0) * D + tig * 8));
          if (hasHi && r0_1 < p.n) sgR0_1[ss] = __ldg(reinterpret_cast<const uint4*>(p.sig16 + (((size_t)h * p.S + sAbs) * p.n + r0_1) * D + tig * 8));
          if (hasHi && r1_1 < p.n) sgR1_1[ss] = __ldg(reinterpret_cast<const uint4*>(p.sig16 + (((size_t)h * p.S + sAbs) * p.n + r1_1) * D + tig * 8));
        }
      }
      wgmma_wait0();
      if (lead) mbar_arrive(empty + prevS);
      auto emitAcc = [&](int r0, int r1, float (&acc)[64], const uint4 (&sgR0)[SG], const uint4 (&sgR1)[SG]) __attribute__((always_inline)) {
        wgmma_fence64(acc);
#pragma unroll
        for (int ss = 0; ss < SG; ++ss) {
          const int sAbs = s0 + ss;
          if (sAbs >= p.S) continue;
          const int b = ss * 16;
          if (r0 < p.n) {
            const size_t baseOff = (((size_t)h * p.S + sAbs) * p.n + r0) * D;
            const float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(&sgR0[ss].x));
            const float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(&sgR0[ss].y));
            const float2 g2 = __half22float2(*reinterpret_cast<const __half2*>(&sgR0[ss].z));
            const float2 g3 = __half22float2(*reinterpret_cast<const __half2*>(&sgR0[ss].w));
            *reinterpret_cast<uint4*>(p.out16 + baseOff + tig * 8) = make_uint4(
              pack_h2(acc[b + 0] * g0.x,  acc[b + 1] * g0.y),
              pack_h2(acc[b + 4] * g1.x,  acc[b + 5] * g1.y),
              pack_h2(acc[b + 8] * g2.x,  acc[b + 9] * g2.y),
              pack_h2(acc[b + 12] * g3.x, acc[b + 13] * g3.y));
          }
          if (r1 < p.n) {
            const size_t baseOff = (((size_t)h * p.S + sAbs) * p.n + r1) * D;
            const float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(&sgR1[ss].x));
            const float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(&sgR1[ss].y));
            const float2 g2 = __half22float2(*reinterpret_cast<const __half2*>(&sgR1[ss].z));
            const float2 g3 = __half22float2(*reinterpret_cast<const __half2*>(&sgR1[ss].w));
            *reinterpret_cast<uint4*>(p.out16 + baseOff + tig * 8) = make_uint4(
              pack_h2(acc[b + 2] * g0.x,  acc[b + 3] * g0.y),
              pack_h2(acc[b + 6] * g1.x,  acc[b + 7] * g1.y),
              pack_h2(acc[b + 10] * g2.x, acc[b + 11] * g2.y),
              pack_h2(acc[b + 14] * g3.x, acc[b + 15] * g3.y));
          }
        }
      };
      emitAcc(r0_0, r1_0, acc0, sgR0_0, sgR1_0);
      if (hasHi) emitAcc(r0_1, r1_1, acc1, sgR0_1, sgR1_1);
    }
#else
    auto storeHalf = [&](int rBase, float (&acc)[64], bool doWait) __attribute__((always_inline)) {
      const int r0 = rBase + wg * 64 + wiw * 16 + g, r1 = r0 + 8;
      uint4 sgR0[SG], sgR1[SG];
#pragma unroll
      for (int ss = 0; ss < SG; ++ss) {
        const int sAbs = s0 + ss;
        if (sAbs < p.S && r0 < p.n)
          sgR0[ss] = __ldg(reinterpret_cast<const uint4*>(p.sig16 + (((size_t)h * p.S + sAbs) * p.n + r0) * D + tig * 8));
        if (sAbs < p.S && r1 < p.n)
          sgR1[ss] = __ldg(reinterpret_cast<const uint4*>(p.sig16 + (((size_t)h * p.S + sAbs) * p.n + r1) * D + tig * 8));
      }
      if (doWait) {
        wgmma_wait0();
        if (lead) mbar_arrive(empty + prevS);
      }
      wgmma_fence64(acc);
#pragma unroll
      for (int ss = 0; ss < SG; ++ss) {
        const int sAbs = s0 + ss;
        if (sAbs >= p.S) continue;
        const int b = ss * 16;
        if (r0 < p.n) {
          const size_t baseOff = (((size_t)h * p.S + sAbs) * p.n + r0) * D;
          const float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(&sgR0[ss].x));
          const float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(&sgR0[ss].y));
          const float2 g2 = __half22float2(*reinterpret_cast<const __half2*>(&sgR0[ss].z));
          const float2 g3 = __half22float2(*reinterpret_cast<const __half2*>(&sgR0[ss].w));
          *reinterpret_cast<uint4*>(p.out16 + baseOff + tig * 8) = make_uint4(
            pack_h2(acc[b + 0] * g0.x,  acc[b + 1] * g0.y),
            pack_h2(acc[b + 4] * g1.x,  acc[b + 5] * g1.y),
            pack_h2(acc[b + 8] * g2.x,  acc[b + 9] * g2.y),
            pack_h2(acc[b + 12] * g3.x, acc[b + 13] * g3.y));
        }
        if (r1 < p.n) {
          const size_t baseOff = (((size_t)h * p.S + sAbs) * p.n + r1) * D;
          const float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(&sgR1[ss].x));
          const float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(&sgR1[ss].y));
          const float2 g2 = __half22float2(*reinterpret_cast<const __half2*>(&sgR1[ss].z));
          const float2 g3 = __half22float2(*reinterpret_cast<const __half2*>(&sgR1[ss].w));
          *reinterpret_cast<uint4*>(p.out16 + baseOff + tig * 8) = make_uint4(
            pack_h2(acc[b + 2] * g0.x,  acc[b + 3] * g0.y),
            pack_h2(acc[b + 6] * g1.x,  acc[b + 7] * g1.y),
            pack_h2(acc[b + 10] * g2.x, acc[b + 11] * g2.y),
            pack_h2(acc[b + 14] * g3.x, acc[b + 15] * g3.y));
        }
      }
    };
    storeHalf(i0, acc0, true);
    if (hasHi) storeHalf(i0 + BM_HALF, acc1, false);
#endif
  }
#endif
}
#else
;
#endif
#endif

#if LF_MPWA_WS && LF_MPWA_STREAM_BM384
// Kernel 2b-ws-bm384 (FP16): 4-WG persistent streaming PWA for chunks > 20 (n > 1280).
// Uses BM=384, BN=128, BK=64, NST=3 (196,736 B SMEM; 3 consumers x 160 regs + 1 producer x 24 regs),
// h-outer L2 order, and zero-register L1 prefetch of sig16 before wgmma_wait0 (0-ULP bit-exact).
__global__ void __launch_bounds__(512, 1)
pwa90Stream16WsBm384K(const __grid_constant__ PwaParams16 p, int chunks, int totalTiles)
#if LF_OWN(3)
{
#if LF_MPWA90
  constexpr int WBOX = 128 * 64 * 2, BM = 384, BM_HALF = 192, BN = 128, BK = 64, D = 32, SG = BN / D, NST = 3;
  constexpr int ABYTES = 3 * WBOX, BBYTES = BN * BK * 2, STAGE = ABYTES + BBYTES;
  extern __shared__ __align__(128) uint8_t sm[];
  uint64_t* full = reinterpret_cast<uint64_t*>(sm + NST * STAGE);
  uint64_t* empty = full + NST;

  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int it3 = (p.n + BM - 1) / BM;
  const int nsg = (p.S + SG - 1) / SG;

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tmW), "l"(&p.tmV));
    for (int i = 0; i < NST; ++i) { mbar_init(full + i, 1); mbar_init(empty + i, 3); }
    fence_barrier_init();
  }
  __syncthreads();

  if (wg == 3) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    if (tid == 384) {
      int s = 0;
      uint32_t emptyPhase = 0u;
      bool wrapped = false;
      for (int tile = (int)blockIdx.x; tile < totalTiles; tile += (int)gridDim.x) {
        const int ti3 = tile % it3;
        const int sg  = (tile / it3) % nsg;
        const int h   = tile / (it3 * nsg);
        const int i0 = ti3 * BM, s0 = sg * SG;
        const bool hasMid = (i0 + 128 < p.n);
        const bool hasHi  = (i0 + 256 < p.n);
        const int wRow0 = h * p.n + i0, vRow0 = (h * p.S + s0) * D;
        const uint32_t tx = (uint32_t)(WBOX + BBYTES) + (hasMid ? (uint32_t)WBOX : 0u) + (hasHi ? (uint32_t)WBOX : 0u);
        for (int ch = 0; ch < chunks; ++ch) {
          if (wrapped) mbar_wait(empty + s, emptyPhase);
          uint8_t* st = sm + s * STAGE;
          mbar_expect(full + s, tx);
          tma_load_2d(st,              &p.tmW, full + s, ch * BK, wRow0);
          if (hasMid) tma_load_2d(st + WBOX,     &p.tmW, full + s, ch * BK, wRow0 + 128);
          if (hasHi)  tma_load_2d(st + 2 * WBOX, &p.tmW, full + s, ch * BK, wRow0 + 256);
          tma_load_2d(st + ABYTES,     &p.tmV, full + s, ch * BK, vRow0);
          if (++s == NST) {
            s = 0;
            if (wrapped) emptyPhase ^= 1u;
            wrapped = true;
          }
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n" ::: "memory");
  const int g = lane >> 2, tig = lane & 3;
  const bool lead = (wiw == 0 && lane == 0);
  const uint32_t sBase = smem_u32(sm);
  const uint32_t a0Off = (uint32_t)(wg * 64 * BK * 2);
  const uint32_t a1Off = (uint32_t)((3 + wg) * 64 * BK * 2);
  int s = 0;
  uint32_t fullPhase = 0u;

  for (int tile = (int)blockIdx.x; tile < totalTiles; tile += (int)gridDim.x) {
    const int ti3 = tile % it3;
    const int sg  = (tile / it3) % nsg;
    const int h   = tile / (it3 * nsg);
    const int i0 = ti3 * BM, s0 = sg * SG;
    const uint32_t a0Rel = (i0 + wg * 64 < p.n) ? a0Off : 0u;
    const uint32_t a1Rel = (i0 + BM_HALF + wg * 64 < p.n) ? a1Off : 0u;

    float acc0[64], acc1[64];
    int prevS;
    {
      mbar_wait(full + s, fullPhase);
      const uint32_t st = sBase + (uint32_t)(s * STAGE);
      const uint32_t a0 = st + a0Rel, a1 = st + a1Rel, b0 = st + ABYTES;
      wgmma_fence();
      wgmma_ss_n128k16_f16<0>(acc0, desc_sw128(a0),      desc_sw128(b0));
      wgmma_ss_n128k16_f16<1>(acc0, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
      wgmma_ss_n128k16_f16<1>(acc0, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
      wgmma_ss_n128k16_f16<1>(acc0, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
      wgmma_fence();
      wgmma_ss_n128k16_f16<0>(acc1, desc_sw128(a1),      desc_sw128(b0));
      wgmma_ss_n128k16_f16<1>(acc1, desc_sw128(a1 + 32), desc_sw128(b0 + 32));
      wgmma_ss_n128k16_f16<1>(acc1, desc_sw128(a1 + 64), desc_sw128(b0 + 64));
      wgmma_ss_n128k16_f16<1>(acc1, desc_sw128(a1 + 96), desc_sw128(b0 + 96));
      wgmma_commit();
      prevS = s;
      if (++s == NST) { s = 0; fullPhase ^= 1u; }
    }
    for (int ch = 1; ch < chunks; ++ch) {
      mbar_wait(full + s, fullPhase);
      const uint32_t st = sBase + (uint32_t)(s * STAGE);
      const uint32_t a0 = st + a0Rel, a1 = st + a1Rel, b0 = st + ABYTES;
      wgmma_fence();
      wgmma_ss_n128k16_f16<1>(acc0, desc_sw128(a0),      desc_sw128(b0));
      wgmma_ss_n128k16_f16<1>(acc0, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
      wgmma_ss_n128k16_f16<1>(acc0, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
      wgmma_ss_n128k16_f16<1>(acc0, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
      wgmma_fence();
      wgmma_ss_n128k16_f16<1>(acc1, desc_sw128(a1),      desc_sw128(b0));
      wgmma_ss_n128k16_f16<1>(acc1, desc_sw128(a1 + 32), desc_sw128(b0 + 32));
      wgmma_ss_n128k16_f16<1>(acc1, desc_sw128(a1 + 64), desc_sw128(b0 + 64));
      wgmma_ss_n128k16_f16<1>(acc1, desc_sw128(a1 + 96), desc_sw128(b0 + 96));
      wgmma_commit();
      wgmma_wait1();
      if (lead) mbar_arrive(empty + prevS);
      prevS = s;
      if (++s == NST) { s = 0; fullPhase ^= 1u; }
    }

    // Zero-register L1 prefetch of sig16 lines for acc0 + acc1 before wgmma_wait0.
    // Keep #pragma unroll 1 so ptxas does not CSE-hoist 64-bit addresses across the wait.
    {
      const int r0_0 = i0 + wg * 64 + wiw * 16 + g, r1_0 = r0_0 + 8;
      const int r0_1 = r0_0 + BM_HALF, r1_1 = r1_0 + BM_HALF;
      const half* sBase0 = p.sig16 + (size_t)h * p.S * p.n * D + tig * 8;
      const size_t seqStride = (size_t)p.n * D;
#pragma unroll 1
      for (int ss = 0; ss < SG; ++ss) {
        const int sAbs = s0 + ss;
        if (sAbs < p.S) {
          const half* sp = sBase0 + (size_t)sAbs * seqStride;
          if (r0_0 < p.n) asm volatile("prefetch.global.L1 [%0];\n" :: "l"(sp + (size_t)r0_0 * D));
          if (r1_0 < p.n) asm volatile("prefetch.global.L1 [%0];\n" :: "l"(sp + (size_t)r1_0 * D));
          if (r0_1 < p.n) asm volatile("prefetch.global.L1 [%0];\n" :: "l"(sp + (size_t)r0_1 * D));
          if (r1_1 < p.n) asm volatile("prefetch.global.L1 [%0];\n" :: "l"(sp + (size_t)r1_1 * D));
        }
      }
    }

    wgmma_wait0();
    if (lead) mbar_arrive(empty + prevS);

    auto storeHalf = [&](int rBase, float (&acc)[64]) __attribute__((always_inline)) {
      wgmma_fence64(acc);
      const int r0 = rBase + wg * 64 + wiw * 16 + g, r1 = r0 + 8;
      const bool ok0 = (r0 < p.n), ok1 = (r1 < p.n);
#pragma unroll
      for (int ss = 0; ss < SG; ++ss) {
        const int sAbs = s0 + ss;
        if (sAbs >= p.S) continue;
        const int b = ss * 16;
        if (ok0) {
          const size_t baseOff = (((size_t)h * p.S + sAbs) * p.n + r0) * D;
          const uint4 sgV = __ldg(reinterpret_cast<const uint4*>(p.sig16 + baseOff + tig * 8));
          const float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(&sgV.x));
          const float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(&sgV.y));
          const float2 g2 = __half22float2(*reinterpret_cast<const __half2*>(&sgV.z));
          const float2 g3 = __half22float2(*reinterpret_cast<const __half2*>(&sgV.w));
          *reinterpret_cast<uint4*>(p.out16 + baseOff + tig * 8) = make_uint4(
            pack_h2(acc[b + 0] * g0.x,  acc[b + 1] * g0.y),
            pack_h2(acc[b + 4] * g1.x,  acc[b + 5] * g1.y),
            pack_h2(acc[b + 8] * g2.x,  acc[b + 9] * g2.y),
            pack_h2(acc[b + 12] * g3.x, acc[b + 13] * g3.y));
        }
        if (ok1) {
          const size_t baseOff = (((size_t)h * p.S + sAbs) * p.n + r1) * D;
          const uint4 sgV = __ldg(reinterpret_cast<const uint4*>(p.sig16 + baseOff + tig * 8));
          const float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(&sgV.x));
          const float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(&sgV.y));
          const float2 g2 = __half22float2(*reinterpret_cast<const __half2*>(&sgV.z));
          const float2 g3 = __half22float2(*reinterpret_cast<const __half2*>(&sgV.w));
          *reinterpret_cast<uint4*>(p.out16 + baseOff + tig * 8) = make_uint4(
            pack_h2(acc[b + 2] * g0.x,  acc[b + 3] * g0.y),
            pack_h2(acc[b + 6] * g1.x,  acc[b + 7] * g1.y),
            pack_h2(acc[b + 10] * g2.x, acc[b + 11] * g2.y),
            pack_h2(acc[b + 14] * g3.x, acc[b + 15] * g3.y));
        }
      }
    };
    storeHalf(i0, acc0);
    storeHalf(i0 + BM_HALF, acc1);
  }
#endif
}
#else
;
#endif
#endif

// Kernel 3 (FP16): msaOut16K<CM>
// Reads contiguous out16 [8][S][n][32] half, multiplies by W_out (half SW128B in SMEM), residual-adds to t.msa f32.
template <int CM>
__global__ void __launch_bounds__(256, CM == 64 ? 3 : 2)
msaOut16K(const half* __restrict__ out16, const half* __restrict__ WoutSw,
          float* __restrict__ msa, int S, int n)
#if LF_OWN(0)
{
#if LF_MPWA90
  constexpr int D = 32, WBYTES = CM * 256 * 2, WK = CM * 64 * 2;
  extern __shared__ __align__(128) uint8_t sm[];
  uint8_t* sW = sm;                  // 32 KB (CM=64) or 64 KB (CM=128)
  uint8_t* sX = sW + WBYTES;         // 2 * 16 KB (2 halves of [64 M][64 K] half SW128B per WG)

  const int tid = threadIdx.x, wg = tid >> 7, ltid = tid & 127, wiw = ltid >> 5, lane = ltid & 31;
  const int g = lane >> 2, tig = lane & 3;

  for (int i = tid; i < WBYTES / 16; i += 256)
    reinterpret_cast<uint4*>(sW)[i] = reinterpret_cast<const uint4*>(WoutSw)[i];
  fence_proxy_async();
  __syncthreads();

  uint8_t* myX0 = sX + wg * 16384;
  uint8_t* myX1 = myX0 + 8192;
  const uint32_t x0U = smem_u32(myX0), x1U = smem_u32(myX1);
  const uint32_t wU  = smem_u32(sW);
  const OutTiles tiles(S, n);
  const int nWGs = gridDim.x * 2;
  const int wgId = blockIdx.x * 2 + wg;

  const int rLd = ltid >> 1, halfH = ltid & 1;

  for (OutRow tile = wgId; tile < tiles.count; tile += nWGs) {
    const int s = tiles.seq(tile);
    const OutRow j0 = tiles.start(tile);
    const bool okLd = (j0 + rLd) < tiles.limit;
    float acc[CM / 2];

#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int hBase = pass * 4;
      const uint4 z = make_uint4(0, 0, 0, 0);
      // Fully unrolling these loads spills with 128 channels and wide row indices.
      constexpr int loadUnroll = (LF_MPWA_FLAT_OUT && CM == 128) ? 2 : 4;
#pragma unroll loadUnroll
      for (int q = 0; q < 4; ++q) {
        const uint4 v0 = okLd ? __ldg(reinterpret_cast<const uint4*>(out16 + (((size_t)(hBase + halfH) * S + s) * n + j0 + rLd) * D + q * 8)) : z;
        const uint4 v1 = okLd ? __ldg(reinterpret_cast<const uint4*>(out16 + (((size_t)(hBase + 2 + halfH) * S + s) * n + j0 + rLd) * D + q * 8)) : z;
        *reinterpret_cast<uint4*>(myX0 + sw128(rLd, halfH * 4 + q)) = v0;
        *reinterpret_cast<uint4*>(myX1 + sw128(rLd, halfH * 4 + q)) = v1;
      }
      fence_proxy_async();
      named_bar_sync(1 + wg, 128);

      const uint32_t w0U = wU + (uint32_t)((pass * 2 + 0) * WK);
      const uint32_t w1U = wU + (uint32_t)((pass * 2 + 1) * WK);
      wgmma_fence();
      if constexpr (CM == 64) {
        if (pass == 0) { wgmma_ss_n64k16_f16<0>(acc, desc_sw128(x0U), desc_sw128(w0U)); }
        else           { wgmma_ss_n64k16_f16<1>(acc, desc_sw128(x0U), desc_sw128(w0U)); }
        wgmma_ss_n64k16_f16<1>(acc, desc_sw128(x0U + 32), desc_sw128(w0U + 32));
        wgmma_ss_n64k16_f16<1>(acc, desc_sw128(x0U + 64), desc_sw128(w0U + 64));
        wgmma_ss_n64k16_f16<1>(acc, desc_sw128(x0U + 96), desc_sw128(w0U + 96));
        wgmma_ss_n64k16_f16<1>(acc, desc_sw128(x1U),      desc_sw128(w1U));
        wgmma_ss_n64k16_f16<1>(acc, desc_sw128(x1U + 32), desc_sw128(w1U + 32));
        wgmma_ss_n64k16_f16<1>(acc, desc_sw128(x1U + 64), desc_sw128(w1U + 64));
        wgmma_ss_n64k16_f16<1>(acc, desc_sw128(x1U + 96), desc_sw128(w1U + 96));
      } else {
        if (pass == 0) { wgmma_ss_n128k16_f16<0>(acc, desc_sw128(x0U), desc_sw128(w0U)); }
        else           { wgmma_ss_n128k16_f16<1>(acc, desc_sw128(x0U), desc_sw128(w0U)); }
        wgmma_ss_n128k16_f16<1>(acc, desc_sw128(x0U + 32), desc_sw128(w0U + 32));
        wgmma_ss_n128k16_f16<1>(acc, desc_sw128(x0U + 64), desc_sw128(w0U + 64));
        wgmma_ss_n128k16_f16<1>(acc, desc_sw128(x0U + 96), desc_sw128(w0U + 96));
        wgmma_ss_n128k16_f16<1>(acc, desc_sw128(x1U),      desc_sw128(w1U));
        wgmma_ss_n128k16_f16<1>(acc, desc_sw128(x1U + 32), desc_sw128(w1U + 32));
        wgmma_ss_n128k16_f16<1>(acc, desc_sw128(x1U + 64), desc_sw128(w1U + 64));
        wgmma_ss_n128k16_f16<1>(acc, desc_sw128(x1U + 96), desc_sw128(w1U + 96));
      }
      wgmma_commit();
      wgmma_wait0();
      if (pass == 0) named_bar_sync(1 + wg, 128);
    }

    const OutRow r0 = j0 + wiw * 16 + g, r1 = r0 + 8;
    if (r0 < tiles.limit) {
      float* dst = msa + ((size_t)s * n + r0) * CM;
#pragma unroll
      for (int k = 0; k < CM / 8; ++k) {
        const int c = k * 8 + tig * 2;
        float2 cur = *reinterpret_cast<const float2*>(dst + c);
        cur.x += acc[k * 4 + 0];
        cur.y += acc[k * 4 + 1];
        *reinterpret_cast<float2*>(dst + c) = cur;
      }
    }
    if (r1 < tiles.limit) {
      float* dst = msa + ((size_t)s * n + r1) * CM;
#pragma unroll
      for (int k = 0; k < CM / 8; ++k) {
        const int c = k * 8 + tig * 2;
        float2 cur = *reinterpret_cast<const float2*>(dst + c);
        cur.x += acc[k * 4 + 2];
        cur.y += acc[k * 4 + 3];
        *reinterpret_cast<float2*>(dst + c) = cur;
      }
    }
    named_bar_sync(1 + wg, 128);
  }
#endif
}
#else
;
#endif
#else
struct PwaParams16 {
  CUtensorMap tmW;
  CUtensorMap tmV;
  const half* sig16;
  half* out16;
  int S, n, heads;
};
LF_H90_LAUNCH(void tu_launchVg16(int Cm, bool defer, bool fromLn, bool chaiMask, int gridVg,
                   const float* msaC, const half* lnC, const float* gamma, const float* beta,
                   const float* maskC, const half* WvSw, const half* WgSw,
                   half* v16, half* sig16, int sc, int n, int n_pad, cudaStream_t stream));
LF_H90_LAUNCH(void tu_launchPwaOut16(int Cm, bool useResV, bool use4Wg, int chunks, int gridOut, const PwaParams16& pp,
                       const half* out16, const half* WoutSw, float* msaC,
                       int sc, int n, cudaStream_t stream));
#endif

#if !defined(LF_MSAPWA90_TU)
struct PackedW16 {
  half* WvSw = nullptr;
  half* WgSw = nullptr;
  half* WoutSw = nullptr;
};

inline bool enabled16(int S, int n, int Cm, int heads, int d) {
  static const bool on = hopperKernels() && !fp8Asked90();
  return on && S >= 32 && n >= 16 && Cm == 64 && heads == 8 && d == 32;
}

inline void makeMap2D128_F16(CUtensorMap* m, void* ptr, int rows, int cols, int boxR, int boxC) {
  cuuint64_t dims[2] = { (cuuint64_t)cols, (cuuint64_t)rows };
  cuuint64_t strides[1] = { (cuuint64_t)cols * 2 };
  cuuint32_t box[2] = { (cuuint32_t)boxC, (cuuint32_t)boxR };
  cuuint32_t elem[2] = { 1, 1 };
  CUresult r = tc5a::encoder()(m, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, ptr, dims, strides, box, elem,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) { fprintf(stderr, "mpwa90: cuTensorMapEncodeTiled(F16) err %d\n", (int)r); lfExit(1); }
}

template <class Transition>
inline void runF16(float* msa, const half* lnIn, const float* msaMask, bool chaiMask,
                   const float* flat, const float* keyMask, bool headMajor,
                   int S, int n, int Cm, int Sc, const std::string& pre, bool defer, Transition transition
#if LF_MPWA_OUT_TRANS64
                   , const std::string& transPre = "", bool* transDone = nullptr
#endif
#if LF_B2_VG16_REUSE
                   , B2Vg16::Use vg = {}
#endif
                   ) {
  const int heads = 8, D = 32, Wd = 256;
  if (Cm != 64) { fprintf(stderr, "mpwa90: no kernels for an MSA of %d channels\n", Cm); lfExit(1); }
  const int n_pad = (n + 63) & ~63;
  const float* Wv = W(pre + ".vProjection");
  const float* Wg = W(pre + ".gatingQuery");
  const float* Wout = W(pre + ".outputProjection");
  const float* gamma = W(pre + ".actNormScale");
  const float* beta = W(pre + ".actNormOffset");

  static LF_TLS std::map<const float*, PackedW16> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { cache.clear(); }); hooked = true; }
  auto& pw = cache[Wv];
  if (!pw.WvSw) {
    const size_t wHalf = (size_t)256 * Cm;
    pw.WvSw = wpool<half>(wHalf);
    pw.WgSw = wpool<half>(wHalf);
    pw.WoutSw = wpool<half>(wHalf);
    packMsaWeights16K<64><<<1, 256, 0, STREAM>>>(Wv, Wg, Wout, pw.WvSw, pw.WgSw, pw.WoutSw);
  }

  float* wScratch = (n > 4096) ? scratch<float>("msaatt.w", (size_t)heads * n * n) : nullptr;
  half* w16 = scratch<half>("msaatt.w16", (size_t)heads * n * n_pad);
  msaWeights16K<<<(unsigned)(heads * n), (n <= 256 ? 32 : 128), (n > 256 && n <= 4096 ? n * sizeof(float) : 0), STREAM>>>(
      flat, keyMask, wScratch, w16, n, n_pad, heads, headMajor);

  half* v16   = scratch<half>("msaatt.v16",   (size_t)heads * Sc * D * n_pad);
  half* sig16 = scratch<half>("msaatt.sig16", (size_t)Sc * n * Wd);
  half* out16 = scratch<half>("msaatt.out16", (size_t)Sc * n * Wd);
#if LF_B2_VG16_REUSE && defined(LF_AF3_MAIN_TU)
  const bool reuse = !defer && !lnIn && !chaiMask && Sc == S && vg.bind(v16, sig16, n, n_pad, S);
#endif

  const int sm = tri90::smCount();
  const int chunks = (n + 63) / 64;
  const bool useResV = (chunks <= 10);
#if LF_MPWA_RESV_128 && LF_MPWA_WS
  const bool use4Wg = false;
#else
  const bool use4Wg = useResV && (chunks > 5);
#endif
  const int gridVg = (Cm == 64) ? (sm * 2) : sm;

#if !defined(LF_AF3_MAIN_TU)
  static LF_TLS bool attrSet = false;
  const int smemVg64  = 2 * 32768 + 2 * 8192 + 18432 + 512;
  const int smemOut64 = 32768 + 32768;
  const int smemStream = 2 * (16384 + 16384) + 64;
  if (!attrSet) {
    CK(cudaFuncSetAttribute(msaVg16K<64, false, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smemVg64));
    CK(cudaFuncSetAttribute(msaVg16K<64, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smemVg64));
    CK(cudaFuncSetAttribute(msaVg16K<64, false, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, smemVg64));
    CK(cudaFuncSetAttribute(msaVg16K<64, true,  false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smemVg64));
    CK(cudaFuncSetAttribute(msaVg16K<64, true,  true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, smemVg64));
    CK(cudaFuncSetAttribute(msaOut16K<64>,  cudaFuncAttributeMaxDynamicSharedMemorySize, smemOut64));
#if !(LF_MPWA_RESV_128 && LF_MPWA_WS)
    CK(cudaFuncSetAttribute(pwa90ResV16_K<2, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * 16384 + 5 * 16384 + 64));
    CK(cudaFuncSetAttribute(pwa90ResV16_K<4, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * 32768 + 10 * 16384 + 64));
#endif
    CK(cudaFuncSetAttribute(pwa90Stream16K,      cudaFuncAttributeMaxDynamicSharedMemorySize, smemStream));
    CK(cudaFuncSetAttribute(pwa90Stream16WsK,    cudaFuncAttributeMaxDynamicSharedMemorySize, 4 * 3 * 16384 + 128));
#if LF_MPWA_RESV_128 && LF_MPWA_WS
    CK(cudaFuncSetAttribute(pwa90ResV16WsK<128, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, 4 * 16384 + 10 * 16384 + 128));
#endif
#if LF_MPWA_WS && LF_MPWA_STREAM_WS
    CK(cudaFuncSetAttribute(pwa90Stream16WsLongK, cudaFuncAttributeMaxDynamicSharedMemorySize, 4 * 3 * 16384 + 128));
#endif
#if LF_MPWA_WS && LF_MPWA_STREAM_BM384
    CK(cudaFuncSetAttribute(pwa90Stream16WsBm384K, cudaFuncAttributeMaxDynamicSharedMemorySize, 3 * 4 * 16384 + 128));
#endif
#if LF_MPWA_OUT_TRANS64
    CK(cudaFuncSetAttribute(msaOutTrans16K,      cudaFuncAttributeMaxDynamicSharedMemorySize, OUT_TRANS_SMEM16));
#endif
    attrSet = true;
  }
  const int smemPwa = useResV ? (2 * (use4Wg ? 32768 : 16384) + chunks * 16384 + 64) : smemStream;
#endif

#if LF_MPWA_OUT_TRANS64
  OutTransParams otParams{};
  const bool fuseTrans = prepareOutTrans64(Cm, defer, msa, transPre, otParams);
#endif

  for (int s0 = 0; s0 < S; s0 += Sc) {
    const int sc = std::min(Sc, S - s0);
    const int gridOut = outputGrid(sm, Cm, sc, n);
    float* msaC = msa + (size_t)s0 * n * Cm;
    const half* lnC = lnIn ? (lnIn + (size_t)s0 * n * Cm) : nullptr;
    const float* maskC = chaiMask ? (msaMask + (size_t)s0 * n) : nullptr;
    const bool fromLn = (lnC != nullptr);

#if defined(LF_AF3_MAIN_TU)
#if LF_B2_VG16_REUSE
    if (!reuse)
#endif
    tu_launchVg16(Cm, defer, fromLn, chaiMask, gridVg, msaC, lnC, gamma, beta, maskC, pw.WvSw, pw.WgSw, v16, sig16, sc, n, n_pad, STREAM);
    if (Cm == 64 && defer) transition();
    PwaParams16 pp{};
    makeMap2D128_F16(&pp.tmW, w16, heads * n, n_pad, use4Wg ? 256 : 128, 64);
    makeMap2D128_F16(&pp.tmV, v16, heads * sc * D, n_pad, 128, 64);
    pp.sig16 = sig16; pp.out16 = out16; pp.S = sc; pp.n = n; pp.heads = heads;
#if LF_MPWA_OUT_TRANS64
    if (fuseTrans) {
      tu_launchPwaOutTrans16(useResV, use4Wg, chunks, outTransGrid(sm, sc, n), pp, out16, pw.WoutSw, msaC, otParams, sc, n, STREAM);
    } else {
      tu_launchPwaOut16(Cm, useResV, use4Wg, chunks, gridOut, pp, out16, pw.WoutSw, msaC, sc, n, STREAM);
    }
#else
    tu_launchPwaOut16(Cm, useResV, use4Wg, chunks, gridOut, pp, out16, pw.WoutSw, msaC, sc, n, STREAM);
#endif
#else
    if (Cm == 64) {
      if (defer) {
        msaVg16K<64, false, true, true><<<gridVg, 256, smemVg64, STREAM>>>(msaC, nullptr, gamma, beta, maskC, pw.WvSw, pw.WgSw, v16, sig16, sc, n, n_pad);
        transition();
      } else if (!fromLn && !chaiMask) msaVg16K<64, false, false><<<gridVg, 256, smemVg64, STREAM>>>(msaC, lnC, gamma, beta, maskC, pw.WvSw, pw.WgSw, v16, sig16, sc, n, n_pad);
      else if (!fromLn && chaiMask) msaVg16K<64, false, true><<<gridVg, 256, smemVg64, STREAM>>>(msaC, lnC, gamma, beta, maskC, pw.WvSw, pw.WgSw, v16, sig16, sc, n, n_pad);
      else if (fromLn && !chaiMask) msaVg16K<64, true, false><<<gridVg, 256, smemVg64, STREAM>>>(msaC, lnC, gamma, beta, maskC, pw.WvSw, pw.WgSw, v16, sig16, sc, n, n_pad);
      else                          msaVg16K<64, true, true><<<gridVg, 256, smemVg64, STREAM>>>(msaC, lnC, gamma, beta, maskC, pw.WvSw, pw.WgSw, v16, sig16, sc, n, n_pad);
    }

    PwaParams16 pp{};
    makeMap2D128_F16(&pp.tmW, w16, heads * n, n_pad, use4Wg ? 256 : 128, 64);
    makeMap2D128_F16(&pp.tmV, v16, heads * sc * D, n_pad, 128, 64);
    pp.sig16 = sig16; pp.out16 = out16; pp.S = sc; pp.n = n; pp.heads = heads;
    const int nsg = (sc + 3) / 4;
    if (useResV) {
#if LF_MPWA_RESV_128 && LF_MPWA_WS
      pwa90ResV16WsK<128, 4><<<(unsigned)(heads * nsg), 384, 4 * 16384 + chunks * 16384 + 128, STREAM>>>(pp, chunks);
#else
      if (use4Wg) pwa90ResV16_K<4, 1><<<(unsigned)(heads * nsg), 512, smemPwa, STREAM>>>(pp, chunks);
      else        pwa90ResV16_K<2, 2><<<(unsigned)(heads * nsg), 256, smemPwa, STREAM>>>(pp, chunks);
#endif
    } else {
#if LF_MPWA_WS
      if (chunks <= 20) {
        const int it2 = (n + 255) / 256;
        const int totalTiles = heads * it2 * nsg;
        pwa90Stream16WsK<<<(unsigned)(totalTiles < sm ? totalTiles : sm), 384, 4 * 3 * 16384 + 128, STREAM>>>(pp, chunks, totalTiles);
      } else {
#if LF_MPWA_STREAM_BM384
        const int it3 = (n + 383) / 384;
        const int totalTiles = heads * it3 * nsg;
        pwa90Stream16WsBm384K<<<(unsigned)(totalTiles < sm ? totalTiles : sm), 512, 3 * 4 * 16384 + 128, STREAM>>>(pp, chunks, totalTiles);
#elif LF_MPWA_STREAM_WS
        const int it2 = (n + 255) / 256;
        const int totalTiles = heads * it2 * nsg;
        pwa90Stream16WsLongK<<<(unsigned)(totalTiles < sm ? totalTiles : sm), 384, 4 * 3 * 16384 + 128, STREAM>>>(pp, chunks, totalTiles);
#else
        const int it = (n + 127) / 128;
        pwa90Stream16K<<<(unsigned)(heads * it * nsg), 256, smemPwa, STREAM>>>(pp, chunks);
#endif
      }
#else
      const int it = (n + 127) / 128;
      pwa90Stream16K<<<(unsigned)(heads * it * nsg), 256, smemPwa, STREAM>>>(pp, chunks);
#endif
    }

#if LF_MPWA_OUT_TRANS64
    if (fuseTrans) {
      const int gridOt = outTransGrid(sm, sc, n);
      if (gridOt > 0) msaOutTrans16K<<<gridOt, OUT_TRANS_NW * 128, OUT_TRANS_SMEM16, STREAM>>>(out16, pw.WoutSw, msaC, otParams, sc, n);
    } else msaOut16K<64><<<gridOut, 256, smemOut64, STREAM>>>(out16, pw.WoutSw, msaC, sc, n);
#else
    msaOut16K<64><<<gridOut, 256, smemOut64, STREAM>>>(out16, pw.WoutSw, msaC, sc, n);
#endif
#endif
  }
#if LF_MPWA_OUT_TRANS64
  if (fuseTrans && transDone) *transDone = true;
#endif
}
#endif

}  // namespace mpwa90
