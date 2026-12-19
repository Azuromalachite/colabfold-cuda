// upswiglu90.cuh - fused Hopper (sm_90a) FP8 e4m3 SwiGLU up-projection:
//   out8[T, Hd] = e4m3(silu(x8 @ W_gate^T * scIn) * (x8 @ W_val^T * scIn) * scOut)
// Shared by ESMFold2 (ef2/src/diffusion.cuh) and AlphaFold 3 family (af3/src/diffusion.cuh).
// Replaces cuBLASLt fp8GemmTN(x8, W_up -> f16[T, 2*Hd]) + swigluRowsH8K(f16 -> e4m3[T, Hd]),
// eliminating the [T, 2*Hd] f16 intermediate and keeping silu(gate)*val in FP32 before quantizing to e4m3.
// Default BN=64-interleaved weight layout ([tile][32 gate, 32 val][K] e4m3) serves both BN=64 (T<=448) and BN=128 (T>448).
#pragma once

#if defined(LF_AF3_DIFF_PDL) && defined(__CUDA_ARCH_FEAT_SM90_ALL)
namespace dgemm90 {
template<int SD> __device__ __forceinline__ void wgmma_f16_n144(float (&d)[72], uint64_t da, uint64_t db);
}
#endif

namespace upsw90 {

struct Params {
  CUtensorMap tmX;   // [T][K] e4m3, box {128, 64*NW}
  CUtensorMap tmW;   // [2*Hd][K] e4m3 (64-row tiles of [32 gate, 32 val]), box {128, BN}
  uint8_t* out8;     // [T][Hd] e4m3
  int T, Hd, K;
  float scIn, scOut;
};

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, uint32_t c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(smem_u32(b)), "r"(c) : "memory");
}
__device__ __forceinline__ void fence_barrier_init() {
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__device__ __forceinline__ void mbar_expect(uint64_t* b, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n"
               :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok)
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(smem_u32(b)), "r"(phase) : "memory");
}
__device__ __forceinline__ void tma_load_2d(void* dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
               :: "r"(smem_u32(dst)), "l"(m), "r"(smem_u32(bar)), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void tma_store_2d(const CUtensorMap* m, const void* src, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];\n"
               :: "l"(m), "r"(smem_u32(src)), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void tma_commit() { asm volatile("cp.async.bulk.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void tma_wait_read0() { asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); }
__device__ __forceinline__ void tma_wait_all() { asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory"); }
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void named_bar_sync(int id, int n) { __syncwarp(); asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
template <int N> __device__ __forceinline__ void setmaxnreg_inc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(N)); }
template <int N> __device__ __forceinline__ void setmaxnreg_dec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(N)); }
__device__ __forceinline__ uint64_t desc_sw128(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wgmma_fence()  { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_wait0()  { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_wait1()  { asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); }
__device__ __forceinline__ float tanhf_(float x) { float y; asm("tanh.approx.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float silu_(float g)  { return g * fmaf(0.5f, tanhf_(0.5f * g), 0.5f); }
__device__ __forceinline__ uint16_t pack_e4m3x2(float a, float b) {
  uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(b), "f"(a)); return r;
}
__device__ __forceinline__ uint32_t pack_f16x2(float a, float b) {
  __half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}
template <int SD>
__device__ __forceinline__ void wgmma_ss_n128k16_f16(float (&d)[64], uint64_t da, uint64_t db) {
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
__device__ __forceinline__ void wgmma_ss_n192k16_f16(float (&d)[96], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n192k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
      "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
      "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95}, %96, %97, 0, 1, 1, 0, 0;\n"
      : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),
        "=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),
        "=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),
        "=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31]),
        "=f"(d[32]),"=f"(d[33]),"=f"(d[34]),"=f"(d[35]),"=f"(d[36]),"=f"(d[37]),"=f"(d[38]),"=f"(d[39]),
        "=f"(d[40]),"=f"(d[41]),"=f"(d[42]),"=f"(d[43]),"=f"(d[44]),"=f"(d[45]),"=f"(d[46]),"=f"(d[47]),
        "=f"(d[48]),"=f"(d[49]),"=f"(d[50]),"=f"(d[51]),"=f"(d[52]),"=f"(d[53]),"=f"(d[54]),"=f"(d[55]),
        "=f"(d[56]),"=f"(d[57]),"=f"(d[58]),"=f"(d[59]),"=f"(d[60]),"=f"(d[61]),"=f"(d[62]),"=f"(d[63]),
        "=f"(d[64]),"=f"(d[65]),"=f"(d[66]),"=f"(d[67]),"=f"(d[68]),"=f"(d[69]),"=f"(d[70]),"=f"(d[71]),
        "=f"(d[72]),"=f"(d[73]),"=f"(d[74]),"=f"(d[75]),"=f"(d[76]),"=f"(d[77]),"=f"(d[78]),"=f"(d[79]),
        "=f"(d[80]),"=f"(d[81]),"=f"(d[82]),"=f"(d[83]),"=f"(d[84]),"=f"(d[85]),"=f"(d[86]),"=f"(d[87]),
        "=f"(d[88]),"=f"(d[89]),"=f"(d[90]),"=f"(d[91]),"=f"(d[92]),"=f"(d[93]),"=f"(d[94]),"=f"(d[95])
      : "l"(da), "l"(db));
  } else {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n192k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
      "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
      "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95}, %96, %97, 1, 1, 1, 0, 0;\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
        "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
        "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
        "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
        "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
        "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
        "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
        "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),
        "+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),
        "+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),
        "+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),
        "+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95])
      : "l"(da), "l"(db));
  }
}

template <int SD>
__device__ __forceinline__ void wgmma_ss_n64k32_e4m3(float (&d)[32], uint64_t da, uint64_t db) {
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
__device__ __forceinline__ void wgmma_ss_n128k32_e4m3(float (&d)[64], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, %66, 1, 1;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
      "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63])
    : "l"(da), "l"(db), "n"(SD));
}
// (n96: a tile of [32 swish, 32 gate, 32 up-gate] weight rows - the three-part widening, Boltz-2's conditioned transition)
template <int SD>
__device__ __forceinline__ void wgmma_ss_n96k32_e4m3(float (&d)[48], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n96k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, %48, %49, %50, 1, 1;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD>
__device__ __forceinline__ void wgmma_ss_n192k32_e4m3(float (&d)[96], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n192k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
    "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
    "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95}, %96, %97, %98, 1, 1;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
      "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),
      "+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),
      "+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),
      "+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),
      "+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95])
    : "l"(da), "l"(db), "n"(SD));
}
__device__ __forceinline__ uint2 xpose4x4_u16(uint32_t lo, uint32_t hi, int tig, uint32_t mask) {
  uint32_t send2 = (tig & 2) ? lo : hi;
  uint32_t recv2 = __shfl_xor_sync(mask, send2, 2);
  uint32_t a0 = (tig & 2) ? recv2 : lo;
  uint32_t a1 = (tig & 2) ? hi    : recv2;
  uint32_t s0 = (tig & 1) ? (a0 & 0xffffu) : (a0 >> 16);
  uint32_t s1 = (tig & 1) ? (a1 & 0xffffu) : (a1 >> 16);
  uint32_t r0 = __shfl_xor_sync(mask, s0, 1);
  uint32_t r1 = __shfl_xor_sync(mask, s1, 1);
  uint32_t k0 = (tig & 1) ? (a0 >> 16) : (a0 & 0xffffu);
  uint32_t k1 = (tig & 1) ? (a1 >> 16) : (a1 & 0xffffu);
  return make_uint2((tig & 1) ? (r0 | (k0 << 16)) : (k0 | (r0 << 16)),
                    (tig & 1) ? (r1 | (k1 << 16)) : (k1 | (r1 << 16)));
}
#endif

template <int NW, int BN, int ST, int CTA_SM>
__global__ void __launch_bounds__(128 * NW, CTA_SM)
upSwiglu90K(const __grid_constant__ Params p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BM = 64 * NW, BK = 128, PARTS = BN == 96 ? 3 : 2, HALF = BN / PARTS;
  constexpr int AB = BM * BK, BB = BN * BK, SB = AB + BB;
  extern __shared__ __align__(128) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + ST * SB);

  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3;
  const uint32_t gmask = 0xfu << (g * 4);
  const int nch = p.K >> 7;
  const int mTiles = (p.T + BM - 1) / BM;
  const int mt = blockIdx.x % mTiles;
  const int nt = blockIdx.x / mTiles;
  const int m0 = mt * BM, n0 = nt * BN;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) { mbar_init(bars + s, 1); }
    fence_barrier_init();
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      if (s < nch) {
        mbar_expect(bars + s, SB);
        tma_load_2d(sA + s * AB, &p.tmX, bars + s, s * BK, m0);
        tma_load_2d(sB + s * BB, &p.tmW, bars + s, s * BK, n0);
      }
    }
  }
  __syncthreads();

  const uint32_t sA_u = smem_u32(sA) + (uint32_t)(wg * 64 * BK);
  const uint32_t sB_u = smem_u32(sB);
  float acc[BN / 2];

  // ch = 0 (SD = 0)
  {
    mbar_wait(bars + 0, 0);
    const uint32_t a0 = sA_u, b0 = sB_u;
    wgmma_fence();
    if constexpr (BN == 128) {
      wgmma_ss_n128k32_e4m3<0>(acc, desc_sw128(a0),      desc_sw128(b0));
      wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
      wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
      wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
    } else if constexpr (BN == 96) {
      wgmma_ss_n96k32_e4m3<0>(acc, desc_sw128(a0),      desc_sw128(b0));
      wgmma_ss_n96k32_e4m3<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
      wgmma_ss_n96k32_e4m3<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
      wgmma_ss_n96k32_e4m3<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
    } else {
      wgmma_ss_n64k32_e4m3<0>(acc, desc_sw128(a0),      desc_sw128(b0));
      wgmma_ss_n64k32_e4m3<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
      wgmma_ss_n64k32_e4m3<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
      wgmma_ss_n64k32_e4m3<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
    }
    wgmma_commit();
  }
  for (int ch = 1; ch < nch; ++ch) {
    const int cur = ch % ST, prev = (ch - 1) % ST;
    mbar_wait(bars + cur, (ch / ST) & 1);
    const uint32_t a0 = sA_u + (uint32_t)(cur * AB);
    const uint32_t b0 = sB_u + (uint32_t)(cur * BB);
    wgmma_fence();
    if constexpr (BN == 128) {
      wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(a0),      desc_sw128(b0));
      wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
      wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
      wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
    } else if constexpr (BN == 96) {
      wgmma_ss_n96k32_e4m3<1>(acc, desc_sw128(a0),      desc_sw128(b0));
      wgmma_ss_n96k32_e4m3<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
      wgmma_ss_n96k32_e4m3<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
      wgmma_ss_n96k32_e4m3<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
    } else {
      wgmma_ss_n64k32_e4m3<1>(acc, desc_sw128(a0),      desc_sw128(b0));
      wgmma_ss_n64k32_e4m3<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
      wgmma_ss_n64k32_e4m3<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
      wgmma_ss_n64k32_e4m3<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
    }
    wgmma_commit();
    int nxtCh = ch - 1 + ST;
    if (nxtCh < nch) {
      wgmma_wait1();
      __syncthreads();
      if (tid == 0) {
        mbar_expect(bars + prev, SB);
        tma_load_2d(sA + prev * AB, &p.tmX, bars + prev, nxtCh * BK, m0);
        tma_load_2d(sB + prev * BB, &p.tmW, bars + prev, nxtCh * BK, n0);
      }
    }
  }
  wgmma_wait0();

  const int r0 = m0 + wg * 64 + wiw * 16 + g, r1 = r0 + 8;
  const int c0 = nt * HALF;
  const float si = p.scIn, so = p.scOut * si;
  constexpr int NG32 = HALF / 32;
  // (the third part's factor: registers 32.. of a three-part tile; 1 otherwise)
  auto uf = [&](int i) -> float { if constexpr (BN == 96) { return acc[32 + i] * si; } else { return 1.f; } };
#pragma unroll
  for (int gg = 0; gg < NG32; ++gg) {
    const int b = gg * 32, v = b + 16;
    if (r0 < p.T) {
      uint16_t p0 = pack_e4m3x2(silu_(acc[b+0]*si)*acc[v+0]*so*uf(0),   silu_(acc[b+1]*si)*acc[v+1]*so*uf(1));
      uint16_t p1 = pack_e4m3x2(silu_(acc[b+4]*si)*acc[v+4]*so*uf(4),   silu_(acc[b+5]*si)*acc[v+5]*so*uf(5));
      uint16_t p2 = pack_e4m3x2(silu_(acc[b+8]*si)*acc[v+8]*so*uf(8),   silu_(acc[b+9]*si)*acc[v+9]*so*uf(9));
      uint16_t p3 = pack_e4m3x2(silu_(acc[b+12]*si)*acc[v+12]*so*uf(12), silu_(acc[b+13]*si)*acc[v+13]*so*uf(13));
      uint2 out = xpose4x4_u16((uint32_t)p0 | ((uint32_t)p1 << 16), (uint32_t)p2 | ((uint32_t)p3 << 16), tig, gmask);
      *reinterpret_cast<uint2*>(p.out8 + (size_t)r0 * p.Hd + c0 + gg * 32 + tig * 8) = out;
    }
    if (r1 < p.T) {
      uint16_t p0 = pack_e4m3x2(silu_(acc[b+2]*si)*acc[v+2]*so*uf(2),   silu_(acc[b+3]*si)*acc[v+3]*so*uf(3));
      uint16_t p1 = pack_e4m3x2(silu_(acc[b+6]*si)*acc[v+6]*so*uf(6),   silu_(acc[b+7]*si)*acc[v+7]*so*uf(7));
      uint16_t p2 = pack_e4m3x2(silu_(acc[b+10]*si)*acc[v+10]*so*uf(10), silu_(acc[b+11]*si)*acc[v+11]*so*uf(11));
      uint16_t p3 = pack_e4m3x2(silu_(acc[b+14]*si)*acc[v+14]*so*uf(14), silu_(acc[b+15]*si)*acc[v+15]*so*uf(15));
      uint2 out = xpose4x4_u16((uint32_t)p0 | ((uint32_t)p1 << 16), (uint32_t)p2 | ((uint32_t)p3 << 16), tig, gmask);
      *reinterpret_cast<uint2*>(p.out8 + (size_t)r1 * p.Hd + c0 + gg * 32 + tig * 8) = out;
    }
  }
#endif
}

// Persistent warp-specialized 2-WG (1 producer + 1 consumer, BM=64, BN=128|192, CTA_SM=2 -> 2*SMs persistent CTAs)
// with pipelined wgmma_wait1() across K-chunks, M-fastest L2 weight reuse, and SWIZZLE_64B TMA 2D output stores.
// 0 spills, 0 C751x, bit-exact against upSwiglu90K; 1.20-1.44x faster on cold-weight 5-sample diffusion across all models.
struct PParams {
  CUtensorMap tmX, tmW, tmO;
  int T, Hd, K, mTiles, nTiles, numTiles;
  float scIn, scOut;
};

template <int BN, int ST, bool Early = false>
__global__ void __launch_bounds__(256, 2)
upSwigluPers1K(const __grid_constant__ PParams p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BM = 64, BK = 128, PARTS = (BN == 192 ? 3 : 2), HALF = BN / PARTS;
  constexpr int AB = BM * BK, BB = BN * BK, SB = AB + BB, O_WG = 64 * HALF;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sA + ST * AB;
  uint8_t* sO = sB + ST * BB;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sO + O_WG);
  uint64_t *full = bars, *empty = bars + ST;

  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3;
  const int nch = p.K >> 7;
  const int nIter = (p.numTiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) { mbar_init(full + s, 1); mbar_init(empty + s, 4); }
    fence_barrier_init();
  }
  __syncthreads();

#ifdef LF_AF3_DIFF_PDL
  // Only the first tile can overlap the preceding normalization.
  if (Early && tid == 0) {
    const int col = (blockIdx.x / p.mTiles) * BN;
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      if (s < nch) {
        mbar_expect(full + s, SB);
        tma_load_2d(sB + s * BB, &p.tmW, full + s, s * BK, col);
      }
    }
  }
  if constexpr (Early) diffpdl::depend();
#endif
  if (wg == 0) {
    setmaxnreg_dec<24>();
    if (tid == 0) {
      uint32_t st = 0;
      for (int it = 0; it < nIter; ++it) {
        const int tile = (int)blockIdx.x + it * (int)gridDim.x;
        const int mt = tile % p.mTiles, nt = tile / p.mTiles;
        const int m0 = mt * BM, n0 = nt * BN;
        for (int ch = 0; ch < nch; ++ch, ++st) {
          const int s = st % ST; const uint32_t u = st / ST;
          if (u > 0) mbar_wait(empty + s, (u - 1) & 1);
#ifdef LF_AF3_DIFF_PDL
          if constexpr (Early) {
            if (it || ch >= ST) {
              mbar_expect(full + s, SB);
              tma_load_2d(sB + s * BB, &p.tmW, full + s, ch * BK, n0);
            }
            tma_load_2d(sA + s * AB, &p.tmX, full + s, ch * BK, m0);
            continue;
          }
#endif
          mbar_expect(full + s, SB);
          tma_load_2d(sA + s * AB, &p.tmX, full + s, ch * BK, m0);
          tma_load_2d(sB + s * BB, &p.tmW, full + s, ch * BK, n0);
        }
      }
    }
    return;
  }

  setmaxnreg_inc<200>();
  const bool elect = (wiw == 0 && lane == 0);
  const uint32_t sA_u = smem_u32(sA), sB_u = smem_u32(sB);
  const float si = p.scIn, so = p.scOut * si;
  uint32_t st = 0;

  for (int it = 0; it < nIter; ++it) {
    const int tile = (int)blockIdx.x + it * (int)gridDim.x;
    const int mt = tile % p.mTiles, nt = tile / p.mTiles;
    const int m0 = mt * BM, c0 = nt * HALF;
    float acc[BN / 2];

    auto issue = [&](int s, auto sdTag) {
      constexpr int SD = decltype(sdTag)::value;
      const uint32_t a0 = sA_u + (uint32_t)(s * AB), b0 = sB_u + (uint32_t)(s * BB);
      wgmma_fence();
      if constexpr (BN == 192) {
        wgmma_ss_n192k32_e4m3<SD>(acc, desc_sw128(a0),      desc_sw128(b0));
        wgmma_ss_n192k32_e4m3<1>(acc,  desc_sw128(a0 + 32), desc_sw128(b0 + 32));
        wgmma_ss_n192k32_e4m3<1>(acc,  desc_sw128(a0 + 64), desc_sw128(b0 + 64));
        wgmma_ss_n192k32_e4m3<1>(acc,  desc_sw128(a0 + 96), desc_sw128(b0 + 96));
      } else {
        wgmma_ss_n128k32_e4m3<SD>(acc, desc_sw128(a0),      desc_sw128(b0));
        wgmma_ss_n128k32_e4m3<1>(acc,  desc_sw128(a0 + 32), desc_sw128(b0 + 32));
        wgmma_ss_n128k32_e4m3<1>(acc,  desc_sw128(a0 + 64), desc_sw128(b0 + 64));
        wgmma_ss_n128k32_e4m3<1>(acc,  desc_sw128(a0 + 96), desc_sw128(b0 + 96));
      }
      wgmma_commit();
    };
    {
      const int s0 = st % ST;
      mbar_wait(full + s0, (st / ST) & 1);
      issue(s0, std::integral_constant<int, 0>{});
      ++st;
    }
    for (int ch = 1; ch < nch; ++ch, ++st) {
      const int s = st % ST, sp = (st - 1) % ST;
      mbar_wait(full + s, (st / ST) & 1);
      issue(s, std::integral_constant<int, 1>{});
      wgmma_wait1();
      __syncwarp();
      if (lane == 0) mbar_arrive(empty + sp);
    }
    wgmma_wait0();
    __syncwarp();
    if (lane == 0) mbar_arrive(empty + ((st - 1) % ST));

    if (it > 0) { if (elect) tma_wait_read0(); named_bar_sync(1, 128); }
    const int rBase = wiw * 16 + g;
    constexpr int NG32 = HALF / 32;
    auto swz = [](int r, int col) -> int { return r * 64 + (col ^ (((r >> 1) & 3) << 4)); };
#pragma unroll
    for (int gg = 0; gg < NG32; ++gg) {
      const int b = gg * (16 * PARTS), v = b + 16;
      auto uf = [&](int i) -> float { if constexpr (PARTS == 3) { return acc[b + 32 + i] * si; } else { return 1.f; } };
      const int col0 = gg * 32 + tig * 2;
      *reinterpret_cast<uint16_t*>(sO + swz(rBase,     col0 + 0))  = pack_e4m3x2(silu_(acc[b+0]*si)*acc[v+0]*so*uf(0),   silu_(acc[b+1]*si)*acc[v+1]*so*uf(1));
      *reinterpret_cast<uint16_t*>(sO + swz(rBase,     col0 + 8))  = pack_e4m3x2(silu_(acc[b+4]*si)*acc[v+4]*so*uf(4),   silu_(acc[b+5]*si)*acc[v+5]*so*uf(5));
      *reinterpret_cast<uint16_t*>(sO + swz(rBase,     col0 + 16)) = pack_e4m3x2(silu_(acc[b+8]*si)*acc[v+8]*so*uf(8),   silu_(acc[b+9]*si)*acc[v+9]*so*uf(9));
      *reinterpret_cast<uint16_t*>(sO + swz(rBase,     col0 + 24)) = pack_e4m3x2(silu_(acc[b+12]*si)*acc[v+12]*so*uf(12), silu_(acc[b+13]*si)*acc[v+13]*so*uf(13));
      *reinterpret_cast<uint16_t*>(sO + swz(rBase + 8, col0 + 0))  = pack_e4m3x2(silu_(acc[b+2]*si)*acc[v+2]*so*uf(2),   silu_(acc[b+3]*si)*acc[v+3]*so*uf(3));
      *reinterpret_cast<uint16_t*>(sO + swz(rBase + 8, col0 + 8))  = pack_e4m3x2(silu_(acc[b+6]*si)*acc[v+6]*so*uf(6),   silu_(acc[b+7]*si)*acc[v+7]*so*uf(7));
      *reinterpret_cast<uint16_t*>(sO + swz(rBase + 8, col0 + 16)) = pack_e4m3x2(silu_(acc[b+10]*si)*acc[v+10]*so*uf(10), silu_(acc[b+11]*si)*acc[v+11]*so*uf(11));
      *reinterpret_cast<uint16_t*>(sO + swz(rBase + 8, col0 + 24)) = pack_e4m3x2(silu_(acc[b+14]*si)*acc[v+14]*so*uf(14), silu_(acc[b+15]*si)*acc[v+15]*so*uf(15));
    }
    fence_proxy_async();
    named_bar_sync(1, 128);
    if (elect) {
      tma_store_2d(&p.tmO, sO, c0, m0);
      tma_commit();
    }
  }
  if (elect) tma_wait_all();
#endif
}

// Persistent warp-specialized 100% FP16 SwiGLU up-projection (for --no-fp8):
//   out[T, Hd] = f16(silu(x @ W_gate^T) * (x @ W_val^T) (* (x @ W_up^T)))
// 2-WG (1 producer + 1 consumer), BM=64, BK=64 (128B SWIZZLE_128B), BN=128|192, CTA_SM=2, 104 KB SMEM.
// Eliminates the [T, 2*Hd|3*Hd] f16 intermediate and swigluK launch with zero quantization.
template <int BN, int ST, bool Early = false>
__global__ void __launch_bounds__(256, 2)
upSwigluF16Pers1K(const __grid_constant__ PParams p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BM = 64, BK = 64, PARTS = (BN == 192 ? 3 : 2), HALF = BN / PARTS;
  constexpr int AB = BM * BK * 2, BB = BN * BK * 2, SB = AB + BB, O_WG = 64 * HALF * 2;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sA + ST * AB;
  uint8_t* sO = sB + ST * BB;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sO + O_WG);
  uint64_t *full = bars, *empty = bars + ST;

  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3;
  const int nch = p.K >> 6;
  const int nIter = (p.numTiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) { mbar_init(full + s, 1); mbar_init(empty + s, 4); }
    fence_barrier_init();
  }
  __syncthreads();

#ifdef LF_AF3_DIFF_PDL
  // Only the first tile can overlap the preceding normalization.
  if (Early && tid == 0) {
    const int col = (blockIdx.x / p.mTiles) * BN;
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      if (s < nch) {
        mbar_expect(full + s, SB);
        tma_load_2d(sB + s * BB, &p.tmW, full + s, s * BK, col);
      }
    }
  }
  if constexpr (Early) diffpdl::depend();
#endif
  if (wg == 0) {
    setmaxnreg_dec<24>();
    if (tid == 0) {
      uint32_t st = 0;
      for (int it = 0; it < nIter; ++it) {
        const int tile = (int)blockIdx.x + it * (int)gridDim.x;
        const int mt = tile % p.mTiles, nt = tile / p.mTiles;
        const int m0 = mt * BM, n0 = nt * BN;
        for (int ch = 0; ch < nch; ++ch, ++st) {
          const int s = st % ST; const uint32_t u = st / ST;
          if (u > 0) mbar_wait(empty + s, (u - 1) & 1);
#ifdef LF_AF3_DIFF_PDL
          if constexpr (Early) {
            if (it || ch >= ST) {
              mbar_expect(full + s, SB);
              tma_load_2d(sB + s * BB, &p.tmW, full + s, ch * BK, n0);
            }
            tma_load_2d(sA + s * AB, &p.tmX, full + s, ch * BK, m0);
            continue;
          }
#endif
          mbar_expect(full + s, SB);
          tma_load_2d(sA + s * AB, &p.tmX, full + s, ch * BK, m0);
          tma_load_2d(sB + s * BB, &p.tmW, full + s, ch * BK, n0);
        }
      }
    }
    return;
  }

  setmaxnreg_inc<200>();
  const bool elect = (wiw == 0 && lane == 0);
  const uint32_t sA_u = smem_u32(sA), sB_u = smem_u32(sB);
  uint32_t st = 0;

  for (int it = 0; it < nIter; ++it) {
    const int tile = (int)blockIdx.x + it * (int)gridDim.x;
    const int mt = tile % p.mTiles, nt = tile / p.mTiles;
    const int m0 = mt * BM, c0 = nt * HALF;
    float acc[BN / 2];

    auto issue = [&](int s, auto sdTag) {
      constexpr int SD = decltype(sdTag)::value;
      const uint32_t a0 = sA_u + (uint32_t)(s * AB), b0 = sB_u + (uint32_t)(s * BB);
      wgmma_fence();
      if constexpr (BN == 192) {
        wgmma_ss_n192k16_f16<SD>(acc, desc_sw128(a0),      desc_sw128(b0));
        wgmma_ss_n192k16_f16<1>(acc,  desc_sw128(a0 + 32), desc_sw128(b0 + 32));
        wgmma_ss_n192k16_f16<1>(acc,  desc_sw128(a0 + 64), desc_sw128(b0 + 64));
        wgmma_ss_n192k16_f16<1>(acc,  desc_sw128(a0 + 96), desc_sw128(b0 + 96));
      } else {
        wgmma_ss_n128k16_f16<SD>(acc, desc_sw128(a0),      desc_sw128(b0));
        wgmma_ss_n128k16_f16<1>(acc,  desc_sw128(a0 + 32), desc_sw128(b0 + 32));
        wgmma_ss_n128k16_f16<1>(acc,  desc_sw128(a0 + 64), desc_sw128(b0 + 64));
        wgmma_ss_n128k16_f16<1>(acc,  desc_sw128(a0 + 96), desc_sw128(b0 + 96));
      }
      wgmma_commit();
    };
    {
      const int s0 = st % ST;
      mbar_wait(full + s0, (st / ST) & 1);
      issue(s0, std::integral_constant<int, 0>{});
      ++st;
    }
    for (int ch = 1; ch < nch; ++ch, ++st) {
      const int s = st % ST, sp = (st - 1) % ST;
      mbar_wait(full + s, (st / ST) & 1);
      issue(s, std::integral_constant<int, 1>{});
      wgmma_wait1();
      __syncwarp();
      if (lane == 0) mbar_arrive(empty + sp);
    }
    wgmma_wait0();
    __syncwarp();
    if (lane == 0) mbar_arrive(empty + ((st - 1) % ST));

    if (it > 0) { if (elect) tma_wait_read0(); named_bar_sync(1, 128); }
    const int rBase = wiw * 16 + g;
    constexpr int NG32 = HALF / 32;
    auto swz128 = [](int r, int colHalf) -> int { return r * 128 + ((colHalf * 2) ^ ((r & 7) << 4)); };
#pragma unroll
    for (int gg = 0; gg < NG32; ++gg) {
      const int b = gg * (16 * PARTS), v = b + 16;
      auto uf = [&](int i) -> float { if constexpr (PARTS == 3) { return acc[b + 32 + i]; } else { return 1.f; } };
      const int col0 = gg * 32 + tig * 2;
      *reinterpret_cast<uint32_t*>(sO + swz128(rBase,     col0 + 0))  = pack_f16x2(silu_(acc[b+0])*acc[v+0]*uf(0),   silu_(acc[b+1])*acc[v+1]*uf(1));
      *reinterpret_cast<uint32_t*>(sO + swz128(rBase,     col0 + 8))  = pack_f16x2(silu_(acc[b+4])*acc[v+4]*uf(4),   silu_(acc[b+5])*acc[v+5]*uf(5));
      *reinterpret_cast<uint32_t*>(sO + swz128(rBase,     col0 + 16)) = pack_f16x2(silu_(acc[b+8])*acc[v+8]*uf(8),   silu_(acc[b+9])*acc[v+9]*uf(9));
      *reinterpret_cast<uint32_t*>(sO + swz128(rBase,     col0 + 24)) = pack_f16x2(silu_(acc[b+12])*acc[v+12]*uf(12), silu_(acc[b+13])*acc[v+13]*uf(13));
      *reinterpret_cast<uint32_t*>(sO + swz128(rBase + 8, col0 + 0))  = pack_f16x2(silu_(acc[b+2])*acc[v+2]*uf(2),   silu_(acc[b+3])*acc[v+3]*uf(3));
      *reinterpret_cast<uint32_t*>(sO + swz128(rBase + 8, col0 + 8))  = pack_f16x2(silu_(acc[b+6])*acc[v+6]*uf(6),   silu_(acc[b+7])*acc[v+7]*uf(7));
      *reinterpret_cast<uint32_t*>(sO + swz128(rBase + 8, col0 + 16)) = pack_f16x2(silu_(acc[b+10])*acc[v+10]*uf(10), silu_(acc[b+11])*acc[v+11]*uf(11));
      *reinterpret_cast<uint32_t*>(sO + swz128(rBase + 8, col0 + 24)) = pack_f16x2(silu_(acc[b+14])*acc[v+14]*uf(14), silu_(acc[b+15])*acc[v+15]*uf(15));
    }
    fence_proxy_async();
    named_bar_sync(1, 128);
    if (elect) {
      tma_store_2d(&p.tmO, sO, c0, m0);
      tma_commit();
    }
  }
  if (elect) tma_wait_all();
#endif
}

// Transpose [K][parts*Hd] half -> [parts*Hd][K] half interleaved in 32*parts-row tiles (exact, zero quantization)
__global__ void packUpW16K(const half* __restrict__ w, half* __restrict__ dst, int K, int Hd, int parts = 2, bool ct = false, bool direct = false) {
  const size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t tot = (size_t)parts * Hd * K;
  if (e >= tot) return;
  const int row = (int)(e / (size_t)K);
  const int k   = (int)(e - (size_t)row * K);
  const int group = (ct || direct) ? 8 : 32;
  const int t = row / (group * parts), sub = row - t * (group * parts);
  // For direct stores, group four consecutive gate/value pairs in each
  // lane. Four lanes cover 32 channels without a shared memory transpose.
  const int channel = direct ? (t / 4) * 32 + (sub % 8 / 2) * 8 + (t % 4) * 2 + (sub & 1)
                             : t * group + sub % group;
  const int col = (sub / group) * Hd + channel;
  dst[e] = w[(size_t)k * (parts * Hd) + col];
}

// Transpose + quantize [K][2*Hd] half -> [2*Hd][K] e4m3 interleaved in 64-row blocks ([32 gate, 32 val])
__global__ void packUpW8K(const half* __restrict__ w, uint8_t* __restrict__ dst, float sc, int K, int Hd, int parts = 2, bool ct = false, bool quad = false, bool perm64 = false) {
  const size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t tot = (size_t)parts * Hd * K;
  if (e >= tot) return;
  const int row = (int)(e / (size_t)K);
  const int k   = (int)(e - (size_t)row * K);
  const int group = (ct || quad || perm64) ? 8 : 32;
  const int t = row / (group * parts), sub = row - t * (group * parts);
  // In two consecutive eight-channel groups, lane q owns channels
  // 4q, 4q+1 then 4q+2, 4q+3. Keep gate and value in the same order.
  const int q = sub % 8 / 2;
  int channel = t * group + sub % group;
  if (perm64) channel = (t / 8) * 64 + q * 16 + 2 * (t % 8) + (sub & 1);
  else if (quad) channel = (t / 2) * 16 + q * 4 + (t % 2) * 2 + (sub & 1);
  else if (ct) {
    // The short FP8 tile computes X @ W^T. Pack twelve pairs per
    // lane, eight from the first 64 channels and four from the last 32.
    const int j = t % 12;
    channel = (t / 12) * 96 + (j < 8 ? q * 16 + 2 * j : 64 + q * 8 + 2 * (j - 8)) + (sub & 1);
  }
  const int col = (sub / group) * Hd + channel;
  const __nv_fp8_e4m3 v(__half2float(w[(size_t)k * (parts * Hd) + col]) * sc);
  dst[e] = *reinterpret_cast<const uint8_t*>(&v);
}

inline bool use(int T, int K, int Hd) {
  static const bool on = fp8TriHopper() && !(getenv("LF_UPSW90") && !atoi(getenv("LF_UPSW90")));
  return on && T >= 64 && K >= 128 && (K & 127) == 0 && Hd >= 64 && (Hd & 63) == 0;
}

inline std::pair<uint8_t*, float> packUpW8(const half* w, int K, int Hd, int parts = 2, bool ct = false, bool quad = false, bool perm64 = false) {
  static LF_TLS std::map<std::pair<const half*, int>, std::pair<uint8_t*, float>> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { cache.clear(); }); hooked = true; }
  auto& w8 = cache[std::make_pair(w, perm64 ? parts + 16 : quad ? parts + 8 : ct ? -parts : parts)];
  if (!w8.first) {
    const size_t tot = (size_t)parts * Hd * K;
    const float mx = tri90::absMaxH(w, tot);
    w8.second = mx > 0 ? exp2f(floorf(log2f(448.f / mx))) : 1.f;
    w8.first = wpool<uint8_t>(tot);
    packUpW8K<<<(unsigned)((tot + 255) / 256), 256, 0, STREAM>>>(w, w8.first, w8.second, K, Hd, parts, ct, quad, perm64);
  }
  return w8;
}

inline void makeMap2D128(CUtensorMap* m, const void* ptr, int rows, int cols, int boxR, int boxC) {
  cuuint64_t dims[2] = { (cuuint64_t)cols, (cuuint64_t)rows };
  cuuint64_t strides[1] = { (cuuint64_t)cols };
  cuuint32_t box[2] = { (cuuint32_t)boxC, (cuuint32_t)boxR };
  cuuint32_t elem[2] = { 1, 1 };
  CUresult r = tc5a::encoder()(m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(ptr), dims, strides, box, elem,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) { fprintf(stderr, "upsw90: cuTensorMapEncodeTiled err %d\n", (int)r); lfExit(1); }
}

template <int NW, int BN, int ST, int CTA_SM>
inline void launch(const uint8_t* x8, const uint8_t* w8, uint8_t* out8, int T, int K, int Hd, float scIn, float scOut) {
  constexpr int BM = 64 * NW, BK = 128, PARTS = BN == 96 ? 3 : 2, HALF = BN / PARTS;
  constexpr int smem = ST * (BM * BK + BN * BK) + ST * 8 + 128;
  static bool attrSet = false;
  if (!attrSet) {
    CK(cudaFuncSetAttribute(upSwiglu90K<NW, BN, ST, CTA_SM>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    attrSet = true;
  }
  Params p{};
  makeMap2D128(&p.tmX, x8, T, K, BM, BK);
  makeMap2D128(&p.tmW, w8, PARTS * Hd, K, BN, BK);
  p.out8 = out8; p.T = T; p.Hd = Hd; p.K = K; p.scIn = scIn; p.scOut = scOut;
  const unsigned grid = (unsigned)(((T + BM - 1) / BM) * (Hd / HALF));
  upSwiglu90K<NW, BN, ST, CTA_SM><<<grid, 128 * NW, smem, STREAM>>>(p);
}

inline void makeMap2D64Out(CUtensorMap* m, void* ptr, int rows, int cols, int boxR, int boxC) {
  cuuint64_t dims[2] = { (cuuint64_t)cols, (cuuint64_t)rows };
  cuuint64_t strides[1] = { (cuuint64_t)cols };
  cuuint32_t box[2] = { (cuuint32_t)boxC, (cuuint32_t)boxR };
  cuuint32_t elem[2] = { 1, 1 };
  CUresult r = tc5a::encoder()(m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, ptr, dims, strides, box, elem,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) { fprintf(stderr, "upsw90: cuTensorMapEncodeTiled out err %d\n", (int)r); lfExit(1); }
}

template <int BN, int ST>
inline void launchPers(const uint8_t* x8, const uint8_t* w8, uint8_t* out8, int T, int K, int Hd, float scIn, float scOut) {
  constexpr int BM = 64, BK = 128, PARTS = (BN == 192 ? 3 : 2), HALF = BN / PARTS;
  constexpr int smem = ST * (BM * BK + BN * BK) + 64 * HALF + 2 * ST * 8 + 1024;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  static LF_TLS bool attrSet = false;
  if (!attrSet) {
    CK(cudaFuncSetAttribute(upSwigluPers1K<BN, ST>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
#ifdef LF_AF3_DIFF_PDL
    CK(cudaFuncSetAttribute(upSwigluPers1K<BN, ST, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
#endif
    attrSet = true;
  }
  PParams p{};
  makeMap2D128(&p.tmX, x8, T, K, BM, BK);
  makeMap2D128(&p.tmW, w8, PARTS * Hd, K, BN, BK);
  makeMap2D64Out(&p.tmO, out8, T, Hd, BM, HALF);
  p.T = T; p.Hd = Hd; p.K = K; p.scIn = scIn; p.scOut = scOut;
  p.mTiles = (T + BM - 1) / BM; p.nTiles = Hd / HALF; p.numTiles = p.mTiles * p.nTiles;
  const unsigned grid = (unsigned)std::min(p.numTiles, sms * 2);
#ifdef LF_AF3_DIFF_PDL
  if (diffpdl::specialized) return diffpdl::launch(diffpdl::Up, upSwigluPers1K<BN, ST, true>, grid, 256, smem, p);
#endif
  upSwigluPers1K<BN, ST><<<grid, 256, smem, STREAM>>>(p);
}

inline void run(const uint8_t* x8, const uint8_t* w8, uint8_t* out8, int T, int K, int Hd, float scIn, float scOut, bool allowPers = true) {
  static const bool pers = !(getenv("LF_UPSW90_PERS") && !atoi(getenv("LF_UPSW90_PERS")));
  if (T <= 448)           launch<1, 64, 3, 4>(x8, w8, out8, T, K, Hd, scIn, scOut);
  else if (pers && allowPers) launchPers<128, 4>(x8, w8, out8, T, K, Hd, scIn, scOut);
  else                    launch<2, 128, 3, 2>(x8, w8, out8, T, K, Hd, scIn, scOut);
}
// the three-part widening (w8 from packUpW8(w, K, Hd, 3)): out8 = e4m3(silu(a) b u scOut)
inline void run3(const uint8_t* x8, const uint8_t* w8, uint8_t* out8, int T, int K, int Hd, float scIn, float scOut) {
  static const bool pers = !(getenv("LF_UPSW90_PERS") && !atoi(getenv("LF_UPSW90_PERS")));
  if (pers && T > 448) launchPers<192, 3>(x8, w8, out8, T, K, Hd, scIn, scOut);
  else                 launch<1, 96, 3, 3>(x8, w8, out8, T, K, Hd, scIn, scOut);
}

inline bool useF16(int T, int K, int Hd) {
  static const bool on = hopperKernels() && !(getenv("LF_UPSW90_F16") && !atoi(getenv("LF_UPSW90_F16")));
  return on && T >= 64 && K >= 64 && (K & 63) == 0 && Hd >= 64 && (Hd & 63) == 0;
}
inline const half* packUpW16(const half* w, int K, int Hd, int parts = 2, bool ct = false, bool direct = false) {
  static LF_TLS std::map<std::pair<const half*, int>, half*> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { cache.clear(); }); hooked = true; }
  auto& dst = cache[std::make_pair(w, direct ? parts + 8 : ct ? -parts : parts)];
  if (!dst) {
    const size_t tot = (size_t)parts * Hd * K;
    dst = wpool<half>(tot);
    packUpW16K<<<(unsigned)((tot + 255) / 256), 256, 0, STREAM>>>(w, dst, K, Hd, parts, ct, direct);
  }
  return dst;
}
inline void makeMap2D128F16(CUtensorMap* m, const void* ptr, int rows, int cols, int boxR, int boxC) {
  cuuint64_t dims[2] = { (cuuint64_t)cols, (cuuint64_t)rows };
  cuuint64_t strides[1] = { (cuuint64_t)cols * 2 };
  cuuint32_t box[2] = { (cuuint32_t)boxC, (cuuint32_t)boxR };
  cuuint32_t elem[2] = { 1, 1 };
  CUresult r = tc5a::encoder()(m, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, elem,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) { fprintf(stderr, "upsw90: cuTensorMapEncodeTiled f16 err %d\n", (int)r); lfExit(1); }
}
template <int BN, int ST>
inline void launchPersF16(const half* x, const half* w, half* out, int T, int K, int Hd) {
  constexpr int BM = 64, BK = 64, PARTS = (BN == 192 ? 3 : 2), HALF = BN / PARTS;
  constexpr int smem = ST * (BM * BK * 2 + BN * BK * 2) + 64 * HALF * 2 + 2 * ST * 8 + 1024;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  static LF_TLS bool attrSet = false;
  if (!attrSet) {
    CK(cudaFuncSetAttribute(upSwigluF16Pers1K<BN, ST>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
#ifdef LF_AF3_DIFF_PDL
    CK(cudaFuncSetAttribute(upSwigluF16Pers1K<BN, ST, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
#endif
    attrSet = true;
  }
  PParams p{};
  makeMap2D128F16(&p.tmX, x, T, K, BM, BK);
  makeMap2D128F16(&p.tmW, w, PARTS * Hd, K, BN, BK);
  makeMap2D128F16(&p.tmO, out, T, Hd, BM, HALF);
  p.T = T; p.Hd = Hd; p.K = K; p.scIn = 1.f; p.scOut = 1.f;
  p.mTiles = (T + BM - 1) / BM; p.nTiles = Hd / HALF; p.numTiles = p.mTiles * p.nTiles;
  const unsigned grid = (unsigned)std::min(p.numTiles, sms * 2);
#ifdef LF_AF3_DIFF_PDL
  if (diffpdl::specialized) return diffpdl::launch(diffpdl::Up, upSwigluF16Pers1K<BN, ST, true>, grid, 256, smem, p);
#endif
  upSwigluF16Pers1K<BN, ST><<<grid, 256, smem, STREAM>>>(p);
}
inline void runF16(const half* x, const half* w, half* out, int T, int K, int Hd) {
  launchPersF16<128, 4>(x, w, out, T, K, Hd);
}
inline void runF16_3(const half* x, const half* w, half* out, int T, int K, int Hd) {
  launchPersF16<192, 3>(x, w, out, T, K, Hd);
}

#ifdef LF_AF3_DIFF_PDL
// A 192-row tile gives 16 x 7 CTAs per wave on the 114-SM H100.
// Half shares X across three groups and transposes through shared
// memory. FP8 shares W and writes the packed rows directly (9b451b55).
struct DirectParams {
  CUtensorMap tmW, tmX;
  uint8_t* out;
  int rows;
  float scIn, scOut;
};
struct CtParams {
  CUtensorMap tmW, tmX, tmO;
  float scIn, scOut;
};

template<bool E8, int BM = 192>
__global__ void __launch_bounds__(384, 1)
upSwigluCtK(const __grid_constant__ std::conditional_t<E8, DirectParams, CtParams> p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  static_assert(BM == 192 || (BM == 144 && !E8));
  constexpr int BK = E8 ? 128 : 64, ST = BM == 144 ? 5 : 4;
  constexpr int preload = BM == 144 ? 1 : ST;
  constexpr int wb = 192 * 128, xb = BM * 128, chunks = 768 / BK;
  extern __shared__ __align__(1024) uint8_t tiles[];
  auto weights = tiles;
  auto inputs = tiles + ST * wb;
  auto bars = reinterpret_cast<uint64_t*>(inputs + ST * xb);
  const int tid = threadIdx.x, wg = tid >> 7, warp = (tid >> 5) & 3, lane = tid & 31;
  const int n0 = (E8 ? blockIdx.y : blockIdx.x) * 192;
  const int m0 = (E8 ? blockIdx.x : blockIdx.y) * BM;
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) mbar_init(bars + s, 1);
    fence_barrier_init();
#pragma unroll
    for (int s = 0; s < preload; ++s) {
      mbar_expect(bars + s, wb + xb);
      tma_load_2d(weights + s * wb, &p.tmW, bars + s, s * BK, n0);
    }
  }
  diffpdl::depend();
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      if (s >= preload) {
        mbar_expect(bars + s, wb + xb);
        tma_load_2d(weights + s * wb, &p.tmW, bars + s, s * BK, n0);
      }
      tma_load_2d(inputs + s * xb, &p.tmX, bars + s, s * BK, m0);
    }
  }
  __syncthreads();
  float acc[BM / 2]{};
#pragma unroll
  for (int ch = 0; ch < chunks; ++ch) {
    const int s = ch % ST;
    mbar_wait(bars + s, (ch / ST) & 1);
    wgmma_fence();
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      auto w = desc_sw128(smem_u32(weights + s * wb + (E8 ? 0 : wg * 8192) + k * 32));
      auto x = desc_sw128(smem_u32(inputs + s * xb + (E8 ? wg * 8192 : 0) + k * 32));
      if constexpr (E8) {
        if (ch || k) wgmma_ss_n192k32_e4m3<1>(acc, x, w);
        else wgmma_ss_n192k32_e4m3<0>(acc, x, w);
      } else if constexpr (BM == 144) {
        if (ch || k) dgemm90::wgmma_f16_n144<1>(acc, w, x);
        else dgemm90::wgmma_f16_n144<0>(acc, w, x);
      } else {
        if (ch || k) wgmma_ss_n192k16_f16<1>(acc, w, x);
        else wgmma_ss_n192k16_f16<0>(acc, w, x);
      }
    }
    wgmma_commit();
    const int next = ch - 1 + ST;
    if (ch && next < chunks) {
      wgmma_wait1();
      __syncthreads();
      if (tid == 0) {
        const int r = next % ST;
        mbar_expect(bars + r, wb + xb);
        tma_load_2d(weights + r * wb, &p.tmW, bars + r, next * BK, n0);
        tma_load_2d(inputs + r * xb, &p.tmX, bars + r, next * BK, m0);
      }
    }
  }
  wgmma_wait0();
  if constexpr (E8) {
    const float si = p.scIn, so = p.scOut * si;
    const int q = lane & 3;
#pragma unroll
    for (int side = 0; side < 2; ++side) {
      const int row = m0 + wg * 64 + warp * 16 + (lane >> 2) + side * 8;
      if (row >= p.rows) continue;
      auto pair = [&](int j) {
        const float* a = acc + 2 * side + 8 * j;
        return pack_e4m3x2(silu_(a[0] * si) * a[4] * so, silu_(a[1] * si) * a[5] * so);
      };
      auto word = [&](int j) { return uint32_t(pair(j)) | (uint32_t(pair(j + 1)) << 16); };
      uint8_t* dst = p.out + row * 1536 + n0 / 2;
      *reinterpret_cast<uint4*>(dst + 16 * q) = make_uint4(word(0), word(2), word(4), word(6));
      *reinterpret_cast<uint2*>(dst + 64 + 8 * q) = make_uint2(word(8), word(10));
    }
  } else {
    __syncthreads();
    auto out = tiles + wg * BM * 64;
#pragma unroll
    for (int c = 0; c < BM / 16; ++c) {
      auto a = acc + 8 * c;
      uint32_t lo = pack_f16x2(silu_(a[0]) * a[2], silu_(a[1]) * a[3]);
      uint32_t hi = pack_f16x2(silu_(a[4]) * a[6], silu_(a[5]) * a[7]);
      int row = 16 * c + (lane & 15);
      uint32_t addr = smem_u32(out + row * 64 + (warp ^ ((row >> 1) & 3)) * 16);
      asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1,%2};\n"
                   :: "r"(addr), "r"(lo), "r"(hi) : "memory");
    }
    fence_proxy_async();
    named_bar_sync(1 + wg, 128);
    if (warp == 0 && lane == 0) {
      tma_store_2d(&p.tmO, out, n0 / 2 + wg * 32, m0);
      tma_commit();
      tma_wait_all();
    }
  }
#endif
}

template<int BM = 192, class T>
inline void runCt(const T* x, const T* w, T* out, int rows, float si = 1.f, float so = 1.f) {
  constexpr bool E8 = sizeof(T) == 1;
  constexpr int smem = (BM == 144 ? 5 : 4) * (192 + BM) * 128 + 256;
  static LF_TLS bool ready = false;
  if (!ready) {
    CK(cudaFuncSetAttribute((upSwigluCtK<E8, BM>), cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    ready = true;
  }
  std::conditional_t<E8, DirectParams, CtParams> p{};
  p.scIn = si;
  p.scOut = so;
  if constexpr (E8) {
    p.out = reinterpret_cast<uint8_t*>(out);
    p.rows = rows;
    makeMap2D128(&p.tmW, w, 3072, 768, 192, 128);
    makeMap2D128(&p.tmX, x, rows, 768, 192, 128);
  } else {
    makeMap2D128F16(&p.tmW, w, 3072, 768, 192, 64);
    makeMap2D128F16(&p.tmX, x, rows, 768, BM, 64);
    cuuint64_t dims[2] = {1536, (cuuint64_t)rows}, strides[1] = {1536 * sizeof(T)};
    cuuint32_t box[2] = {32, BM}, elem[2] = {1, 1};
    CUresult r = tc5a::encoder()(&p.tmO, CU_TENSOR_MAP_DATA_TYPE_FLOAT16,
        2, out, dims, strides, box, elem, CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_64B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r != CUDA_SUCCESS) { fprintf(stderr, "upsw90: output map error %d\n", (int)r); lfExit(1); }
  }
  const int tiles = (rows + BM - 1) / BM;
  diffpdl::launch(diffpdl::Up, upSwigluCtK<E8, BM>, E8 ? dim3(tiles, 16) : dim3(16, tiles), 384, smem, p);
}
#endif

} // namespace upsw90

#ifdef LF_AF3_DIFF_PDL
namespace upsw90 {
template <int SD>
__device__ __forceinline__ void wgmma_ss_n256k16_f16(float (&d)[128], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
      "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
      "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
      "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,"
      "%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, 0, 1, 1, 0, 0;\n"
      : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),
        "=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),
        "=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),
        "=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31]),
        "=f"(d[32]),"=f"(d[33]),"=f"(d[34]),"=f"(d[35]),"=f"(d[36]),"=f"(d[37]),"=f"(d[38]),"=f"(d[39]),
        "=f"(d[40]),"=f"(d[41]),"=f"(d[42]),"=f"(d[43]),"=f"(d[44]),"=f"(d[45]),"=f"(d[46]),"=f"(d[47]),
        "=f"(d[48]),"=f"(d[49]),"=f"(d[50]),"=f"(d[51]),"=f"(d[52]),"=f"(d[53]),"=f"(d[54]),"=f"(d[55]),
        "=f"(d[56]),"=f"(d[57]),"=f"(d[58]),"=f"(d[59]),"=f"(d[60]),"=f"(d[61]),"=f"(d[62]),"=f"(d[63]),
        "=f"(d[64]),"=f"(d[65]),"=f"(d[66]),"=f"(d[67]),"=f"(d[68]),"=f"(d[69]),"=f"(d[70]),"=f"(d[71]),
        "=f"(d[72]),"=f"(d[73]),"=f"(d[74]),"=f"(d[75]),"=f"(d[76]),"=f"(d[77]),"=f"(d[78]),"=f"(d[79]),
        "=f"(d[80]),"=f"(d[81]),"=f"(d[82]),"=f"(d[83]),"=f"(d[84]),"=f"(d[85]),"=f"(d[86]),"=f"(d[87]),
        "=f"(d[88]),"=f"(d[89]),"=f"(d[90]),"=f"(d[91]),"=f"(d[92]),"=f"(d[93]),"=f"(d[94]),"=f"(d[95]),
        "=f"(d[96]),"=f"(d[97]),"=f"(d[98]),"=f"(d[99]),"=f"(d[100]),"=f"(d[101]),"=f"(d[102]),"=f"(d[103]),
        "=f"(d[104]),"=f"(d[105]),"=f"(d[106]),"=f"(d[107]),"=f"(d[108]),"=f"(d[109]),"=f"(d[110]),"=f"(d[111]),
        "=f"(d[112]),"=f"(d[113]),"=f"(d[114]),"=f"(d[115]),"=f"(d[116]),"=f"(d[117]),"=f"(d[118]),"=f"(d[119]),
        "=f"(d[120]),"=f"(d[121]),"=f"(d[122]),"=f"(d[123]),"=f"(d[124]),"=f"(d[125]),"=f"(d[126]),"=f"(d[127])
      : "l"(da), "l"(db));
  } else {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
      "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
      "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
      "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,"
      "%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, 1, 1, 1, 0, 0;\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
        "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
        "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
        "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
        "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
        "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
        "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
        "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),
        "+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),
        "+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),
        "+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),
        "+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95]),
        "+f"(d[96]),"+f"(d[97]),"+f"(d[98]),"+f"(d[99]),"+f"(d[100]),"+f"(d[101]),"+f"(d[102]),"+f"(d[103]),
        "+f"(d[104]),"+f"(d[105]),"+f"(d[106]),"+f"(d[107]),"+f"(d[108]),"+f"(d[109]),"+f"(d[110]),"+f"(d[111]),
        "+f"(d[112]),"+f"(d[113]),"+f"(d[114]),"+f"(d[115]),"+f"(d[116]),"+f"(d[117]),"+f"(d[118]),"+f"(d[119]),
        "+f"(d[120]),"+f"(d[121]),"+f"(d[122]),"+f"(d[123]),"+f"(d[124]),"+f"(d[125]),"+f"(d[126]),"+f"(d[127])
      : "l"(da), "l"(db));
  }
}
template <int SD>
__device__ __forceinline__ void wgmma_ss_n256k32_e4m3(float (&d)[128], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n256k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
    "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
    "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
      "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,"
      "%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, %130, 1, 1;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
      "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),
      "+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),
      "+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),
      "+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),
      "+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95]),
        "+f"(d[96]),"+f"(d[97]),"+f"(d[98]),"+f"(d[99]),"+f"(d[100]),"+f"(d[101]),"+f"(d[102]),"+f"(d[103]),
        "+f"(d[104]),"+f"(d[105]),"+f"(d[106]),"+f"(d[107]),"+f"(d[108]),"+f"(d[109]),"+f"(d[110]),"+f"(d[111]),
        "+f"(d[112]),"+f"(d[113]),"+f"(d[114]),"+f"(d[115]),"+f"(d[116]),"+f"(d[117]),"+f"(d[118]),"+f"(d[119]),
        "+f"(d[120]),"+f"(d[121]),"+f"(d[122]),"+f"(d[123]),"+f"(d[124]),"+f"(d[125]),"+f"(d[126]),"+f"(d[127])
    : "l"(da), "l"(db), "n"(SD));
}
// One producer and two or three consumers share four TMA slots.
// Both shapes keep 384 rows of 128 bytes per slot.
// Consume two K chunks per turn. The next group can start before this
// one finishes its stores. Both formats accumulate in float and write
// directly from registers using the existing packed weight layouts.
template <bool E8, int M>
__global__ void __launch_bounds__((M / 64 + 1) * 128, 1) streamUpK(const __grid_constant__ DirectParams p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  static_assert(M == 128 || M == 192);
  constexpr int N = 384 - M, WG = M / 64, WB = N * 128, XB = M * 128;
  constexpr int K = E8 ? 128 : 64, C = 768 / K;
  extern __shared__ __align__(1024) uint8_t tiles[];
  auto w = tiles, x = tiles + 4 * WB;
  auto full = reinterpret_cast<uint64_t*>(tiles + 4 * (WB + XB)), empty = full + 4;
  int tid = threadIdx.x, wg = __shfl_sync(~0u, tid / 128, 0), lane = tid & 31;
  int m = (p.rows + M - 1) / M, total = m * (3072 / N);
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      mbar_init(full + s, 1);
      mbar_init(empty + s, WG);
    }
    fence_barrier_init();
  }
  __syncthreads();
  unsigned u = 0;
  if (wg == WG) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;" ::: "memory");
    if (tid != WG * 128) return;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      mbar_expect(full + s, WB + XB);
      tma_load_2d(w + s * WB, &p.tmW, full + s, s * K, N * (blockIdx.x / m));
    }
    diffpdl::depend();
    for (int t = blockIdx.x; t < total; t += gridDim.x) {
      int row = M * (t % m), col = N * (t / m);
      for (int c = 0; c < C; ++c, ++u) {
        int s = u & 3;
        if (u >= 4) {
          mbar_wait(empty + s, ((u >> 2) - 1) & 1);
          mbar_expect(full + s, WB + XB);
          tma_load_2d(w + s * WB, &p.tmW, full + s, c * K, col);
        }
        tma_load_2d(x + s * XB, &p.tmX, full + s, c * K, row);
      }
    }
    return;
  }
  if constexpr (M == 128)
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
  else
    asm volatile("setmaxnreg.inc.sync.aligned.u32 160;" ::: "memory");
  int me = 1 + wg, next = 1 + (wg + 1) % WG;
  auto wait = [&]() {
    __syncwarp();
    asm volatile("barrier.cta.sync %0, 256;" ::"r"(me) : "memory");
  };
  auto release = [&]() {
    __syncwarp();
    asm volatile("barrier.cta.arrive %0, 256;" ::"r"(next) : "memory");
  };
  if (wg) wait();
  for (int t = blockIdx.x; t < total; t += gridDim.x) {
    float acc[N / 2];
#pragma unroll
    for (int c = 0; c < C; ++c, ++u) {
      int s = u & 3;
      mbar_wait(full + s, (u >> 2) & 1);
      wgmma_fence();
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        auto a = desc_sw128(smem_u32(x + s * XB + wg * 8192 + k * 32));
        auto b = desc_sw128(smem_u32(w + s * WB + k * 32));
        auto mma = [&](auto add) {
          constexpr int SD = decltype(add)::value;
          if constexpr (E8 && N == 256) wgmma_ss_n256k32_e4m3<SD>(acc, a, b);
          else if constexpr (E8) wgmma_ss_n192k32_e4m3<SD>(acc, a, b);
          else if constexpr (N == 256) wgmma_ss_n256k16_f16<SD>(acc, a, b);
          else wgmma_ss_n192k16_f16<SD>(acc, a, b);
        };
        if (c || k) mma(std::integral_constant<int, 1>{});
        else mma(std::integral_constant<int, 0>{});
      }
      wgmma_commit();
      if (c % 2) {
        wgmma_wait1();
        if (!(tid & 127)) mbar_arrive(empty + ((u - 1) & 3));
        if (c + 1 < C || wg < WG - 1 || t + gridDim.x < total) release();
        wgmma_wait0();
        if (!(tid & 127)) mbar_arrive(empty + s);
        if (c + 1 < C) wait();
      }
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      int r = M * (t % m) + 64 * wg + 16 * ((tid / 32) % 4) + (lane / 4) + 8 * h;
      if (r >= p.rows) continue;
      int base = r * 1536 + (N / 2) * (t / m), q = lane % 4;
      auto pair = [&](int j) {
        auto a = acc + 2 * h + 8 * j;
        if constexpr (E8) {
          float si = p.scIn, so = si * p.scOut;
          return pack_e4m3x2(silu_(a[0] * si) * a[4] * so, silu_(a[1] * si) * a[5] * so);
        } else
          return pack_f16x2(silu_(a[0]) * a[4], silu_(a[1]) * a[5]);
      };
      if constexpr (E8) {
        auto word = [&](int j) { return uint32_t(pair(j)) | (uint32_t(pair(j + 1)) << 16); };
        *reinterpret_cast<uint4*>(p.out + base + 16 * q) = make_uint4(word(0), word(2), word(4), word(6));
        if constexpr (M == 128)
          *reinterpret_cast<uint4*>(p.out + base + 64 + 16 * q) = make_uint4(word(8), word(10), word(12), word(14));
        else
          *reinterpret_cast<uint2*>(p.out + base + 64 + 8 * q) = make_uint2(word(8), word(10));
      } else {
#pragma unroll
        for (int j = 0; j < N / 16; j += 4)
          *reinterpret_cast<uint4*>(reinterpret_cast<half*>(p.out) + base + 8 * (j + q)) =
              make_uint4(pair(j), pair(j + 1), pair(j + 2), pair(j + 3));
      }
    }
    if (t + gridDim.x < total) wait();
  }
#endif
}
template <int M = 192, class T>
void runStream(const T* x, const T* w, T* out, int rows, float si = 1.f, float so = 1.f) {
  constexpr int N = 384 - M;
  constexpr bool E = sizeof(T) == 1;
  DirectParams p{};
  p.rows = rows;
  p.out = (uint8_t*)out;
  p.scIn = si;
  p.scOut = so;
  if constexpr (E) {
    makeMap2D128(&p.tmW, w, 3072, 768, N, 128);
    makeMap2D128(&p.tmX, x, rows, 768, M, 128);
  } else {
    makeMap2D128F16(&p.tmW, w, 3072, 768, N, 64);
    makeMap2D128F16(&p.tmX, x, rows, 768, M, 64);
  }
  auto kernel = streamUpK<E, M>;
  constexpr int smem = 8 * 192 * 128 + 256;
  static LF_TLS bool ready = false;
  if (!ready) {
    CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    ready = true;
  }
  diffpdl::launch(diffpdl::Up, kernel, std::min(114, (3072 / N) * ((rows + M - 1) / M)), (M / 64 + 1) * 128, smem, p);
}
}  // namespace upsw90
#endif
