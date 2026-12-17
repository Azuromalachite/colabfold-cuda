// denoisegemm90.cuh - Hopper (sm_90a) TMA + wgmma denoiser GEMM stages that beat cuBLASLt under
// real-fold L2-cold weights (24 rotating blocks >> 50 MB L2):
//   1) FP8 e4m3 outProj  (M x 768  @ 768  x 768^T  -> f16[M, 768])
//   2) FP8 e4m3 downProj (M x 1536 @ 768  x 1536^T -> f16[M, 768])
//   3) FP16     q/k/v/g  (M x 768  @ 3072 x 768^T  -> f16[M, 3072]) via C^T = W @ X^T (96 CTAs = 1 wave)
//   4) FP16     outProj  (M x 768  @ 768  x 768^T  -> f16[M, 768]) for ESMFold2 (attOut8 off)
// Bit-exact (0.0e+00 max diff vs cuBLASLt FP32-accum) and 0 ptxas C751x warnings.
// Modular device phase helpers (fp8TilePhase, fp8CtPhase, f16CtPhase) can also be composed inside a
// persistent/cooperative denoiser kernel.
// Shared by af3/src/diffusion.cuh and ef2/src/diffusion.cuh. AF3_DGEMM90=0 disables; AF3_DGEMM90_MASK
// bitmask (1=fp8Out, 2=fp8Down, 4=f16Qkv, 8=f16Out, default 15) selects individual stages.
#pragma once

namespace dgemm90 {

struct Fp8P {
  CUtensorMap tmX, tmW, tmOut;
  int M, K;
  float alpha;
};

struct CtP {
  CUtensorMap tmW, tmX, tmOut64, tmOutTail;
  int M, N, K;
  float alpha;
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
  while (!ok) {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(smem_u32(b)), "r"(phase) : "memory");
  }
}
__device__ __forceinline__ void tma_load_2d(void* dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
               :: "r"(smem_u32(dst)), "l"(m), "r"(smem_u32(bar)), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void tma_store_2d(const CUtensorMap* m, const void* src, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];\n"
               :: "l"(m), "r"(smem_u32(src)), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1, %2, %3, %4};\n"
               :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ void stsm_x4_t(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared::cta.b16 [%0], {%1, %2, %3, %4};\n"
               :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ void stsm_x2_t(uint32_t addr, uint32_t r0, uint32_t r1) {
  asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared::cta.b16 [%0], {%1, %2};\n"
               :: "r"(addr), "r"(r0), "r"(r1) : "memory");
}
__device__ __forceinline__ uint64_t desc_sw128(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wgmma_fence()  { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wgmma_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(b), "f"(a));
  return r;
}

// --- FP8 e4m3 wgmma atoms ---
template <int SD> __device__ __forceinline__ void wgmma_fp8_n32(float (&d)[16], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, %18, 1, 1;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD> __device__ __forceinline__ void wgmma_fp8_n64(float (&d)[32], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, %34, 1, 1;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD> __device__ __forceinline__ void wgmma_fp8_n96(float (&d)[48], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n96k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, %48, %49, %50, 1, 1;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD> __device__ __forceinline__ void wgmma_fp8_n128(float (&d)[64], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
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
template <int SD> __device__ __forceinline__ void wgmma_fp8_n152(float (&d)[76], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n152k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
    "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75}, %76, %77, %78, 1, 1;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
      "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),
      "+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),
      "+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD> __device__ __forceinline__ void wgmma_fp8_n224(float (&d)[112], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n224k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
    "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
    "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
    "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111}, %112, %113, %114, 1, 1;\n"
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
      "+f"(d[104]),"+f"(d[105]),"+f"(d[106]),"+f"(d[107]),"+f"(d[108]),"+f"(d[109]),"+f"(d[110]),"+f"(d[111])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD> __device__ __forceinline__ void wgmma_fp8_n192(float (&d)[96], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n192k32.f32.e4m3.e4m3 "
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

// --- FP16 wgmma atoms ---
template <int SD> __device__ __forceinline__ void wgmma_f16_n64(float (&d)[32], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, %34, 1, 1, 0, 0;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD> __device__ __forceinline__ void wgmma_f16_n96(float (&d)[48], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n96k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, %48, %49, %50, 1, 1, 0, 0;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD> __device__ __forceinline__ void wgmma_f16_n112(float (&d)[56], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n112k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55}, %56, %57, %58, 1, 1, 0, 0;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD> __device__ __forceinline__ void wgmma_f16_n104(float (&d)[52], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n104k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51}, %52, %53, %54, 1, 1, 0, 0;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD> __device__ __forceinline__ void wgmma_f16_n128(float (&d)[64], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, %66, 1, 1, 0, 0;\n"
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
template <int SD> __device__ __forceinline__ void wgmma_f16_n136(float (&d)[68], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n136k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
    "%64,%65,%66,%67}, %68, %69, %70, 1, 1, 0, 0;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
      "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),
      "+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD> __device__ __forceinline__ void wgmma_f16_n144(float (&d)[72], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n144k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71}, %72, %73, %74, 1, 1, 0, 0;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),"+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD> __device__ __forceinline__ void wgmma_f16_n152(float (&d)[76], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n152k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75}, %76, %77, %78, 1, 1, 0, 0;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),"+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),"+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD> __device__ __forceinline__ void wgmma_f16_n168(float (&d)[84], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n168k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
    "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
    "%80,%81,%82,%83}, %84, %85, %86, 1, 1, 0, 0;\n"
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
      "+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD> __device__ __forceinline__ void wgmma_f16_n192(float (&d)[96], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n192k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
    "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
    "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95}, %96, %97, %98, 1, 1, 0, 0;\n"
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
template <int SD> __device__ __forceinline__ void wgmma_f16_n256(float (&d)[128], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
    "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
    "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
    "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,"
    "%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, %130, 1, 1, 0, 0;\n"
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

template <int BN, int SD>
__device__ __forceinline__ void stepFp8(float (&acc)[BN / 2], uint32_t a0, uint32_t b0) {
  wgmma_fence();
  if constexpr (BN == 32) {
    wgmma_fp8_n32<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_fp8_n32<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
    wgmma_fp8_n32<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
    wgmma_fp8_n32<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
  } else if constexpr (BN == 64) {
    wgmma_fp8_n64<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_fp8_n64<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
    wgmma_fp8_n64<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
    wgmma_fp8_n64<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
  } else if constexpr (BN == 96) {
    wgmma_fp8_n96<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_fp8_n96<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
    wgmma_fp8_n96<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
    wgmma_fp8_n96<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
  } else if constexpr (BN == 128) {
    wgmma_fp8_n128<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_fp8_n128<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
    wgmma_fp8_n128<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
    wgmma_fp8_n128<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
  } else if constexpr (BN == 152) {
    wgmma_fp8_n152<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_fp8_n152<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
    wgmma_fp8_n152<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
    wgmma_fp8_n152<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
  } else if constexpr (BN == 224) {
    wgmma_fp8_n224<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_fp8_n224<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
    wgmma_fp8_n224<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
    wgmma_fp8_n224<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
  } else {
    wgmma_fp8_n192<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_fp8_n192<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
    wgmma_fp8_n192<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
    wgmma_fp8_n192<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
  }
  wgmma_commit();
}

template <int BM, int SD>
__device__ __forceinline__ void stepF16(float (&acc)[BM / 2], uint32_t a0, uint32_t b0) {
  wgmma_fence();
  if constexpr (BM == 64) {
    wgmma_f16_n64<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_f16_n64<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
    wgmma_f16_n64<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
    wgmma_f16_n64<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
  } else if constexpr (BM == 96) {
    wgmma_f16_n96<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_f16_n96<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
    wgmma_f16_n96<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
    wgmma_f16_n96<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
  } else if constexpr (BM == 112) {
    wgmma_f16_n112<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_f16_n112<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
    wgmma_f16_n112<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
    wgmma_f16_n112<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
  } else if constexpr (BM == 104) {
    wgmma_f16_n104<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_f16_n104<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
    wgmma_f16_n104<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
    wgmma_f16_n104<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
  } else if constexpr (BM == 128) {
    wgmma_f16_n128<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_f16_n128<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
    wgmma_f16_n128<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
    wgmma_f16_n128<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
  } else if constexpr (BM == 136) {
    wgmma_f16_n136<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_f16_n136<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
    wgmma_f16_n136<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
    wgmma_f16_n136<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
  } else if constexpr (BM == 144) {
    wgmma_f16_n144<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_f16_n144<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
    wgmma_f16_n144<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
    wgmma_f16_n144<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
  } else if constexpr (BM == 152) {
    wgmma_f16_n152<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_f16_n152<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
    wgmma_f16_n152<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
    wgmma_f16_n152<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
  } else if constexpr (BM == 168) {
    wgmma_f16_n168<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_f16_n168<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
    wgmma_f16_n168<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
    wgmma_f16_n168<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
  } else if constexpr (BM == 192) {
    wgmma_f16_n192<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_f16_n192<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
    wgmma_f16_n192<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
    wgmma_f16_n192<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
  } else {
    wgmma_f16_n256<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_f16_n256<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
    wgmma_f16_n256<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
    wgmma_f16_n256<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
  }
  wgmma_commit();
}

// =========================================================================
// Modular device phase 1: FP8 C = X @ W^T (BN=32 or 64, NW=1 or 2, ST=6 or 12)
// =========================================================================
template <int NW, int BN, int ST>
__device__ __forceinline__ void fp8TilePhase(uint8_t* sm, const Fp8P& p, int m0, int n0) {
  constexpr int BM = 64 * NW, BK = 128, AB = BM * BK, BB = BN * BK, SB = AB + BB;
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + ST * SB);
  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int nch = p.K >> 7;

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

  const uint32_t sA_u = smem_u32(sA) + (uint32_t)(wg * 64 * BK), sB_u = smem_u32(sB);
  float acc[BN / 2];
  mbar_wait(bars + 0, 0);
  stepFp8<BN, 0>(acc, sA_u, sB_u);
  for (int ch = 1; ch < nch; ++ch) {
    const int cur = ch % ST;
    mbar_wait(bars + cur, (ch / ST) & 1);
    stepFp8<BN, 1>(acc, sA_u + (uint32_t)(cur * AB), sB_u + (uint32_t)(cur * BB));
    const int oldCh = ch - 2, nxtCh = oldCh + ST;
    if (oldCh >= 0 && nxtCh < nch) {
      wgmma_wait<2>();
      if constexpr (NW > 1) { __syncthreads(); }
      if (tid == 0) {
        const int rslot = oldCh % ST;
        mbar_expect(bars + rslot, SB);
        tma_load_2d(sA + rslot * AB, &p.tmX, bars + rslot, nxtCh * BK, m0);
        tma_load_2d(sB + rslot * BB, &p.tmW, bars + rslot, nxtCh * BK, n0);
      }
    }
  }
  wgmma_wait<0>();
  if constexpr (NW > 1) { __syncthreads(); }

  const float alpha = p.alpha;
  const int mtx = lane >> 3, srow = 16 * wiw + (lane & 7) + 8 * (mtx & 1);
  if constexpr (BN == 64) {
    uint8_t* sOut = sm + wg * 8192;
    const uint32_t sO_u = smem_u32(sOut);
    uint32_t hA[8], hB[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      hA[c] = pack_h2(acc[4 * c] * alpha, acc[4 * c + 1] * alpha);
      hB[c] = pack_h2(acc[4 * c + 2] * alpha, acc[4 * c + 3] * alpha);
    }
#pragma unroll
    for (int c2 = 0; c2 < 4; ++c2) {
      const uint32_t gran = (uint32_t)(2 * c2 + (mtx >> 1));
      stsm_x4(sO_u + (uint32_t)srow * 128u + ((gran ^ (uint32_t)(srow & 7)) << 4),
              hA[2 * c2], hB[2 * c2], hA[2 * c2 + 1], hB[2 * c2 + 1]);
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();
    if (wiw == 0 && lane == 0) {
      tma_store_2d(&p.tmOut, sOut, n0, m0 + wg * 64);
      asm volatile("cp.async.bulk.commit_group;\n cp.async.bulk.wait_group.read 0;\n" ::: "memory");
    }
  } else {
    uint8_t* sOut = sm + wg * 4096;
    const uint32_t sO_u = smem_u32(sOut);
    uint32_t hA[4], hB[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      hA[c] = pack_h2(acc[4 * c] * alpha, acc[4 * c + 1] * alpha);
      hB[c] = pack_h2(acc[4 * c + 2] * alpha, acc[4 * c + 3] * alpha);
    }
#pragma unroll
    for (int c2 = 0; c2 < 2; ++c2) {
      const uint32_t gran = (uint32_t)(2 * c2 + (mtx >> 1));
      stsm_x4(sO_u + (uint32_t)srow * 64u + ((gran ^ (uint32_t)((srow >> 1) & 3)) << 4),
              hA[2 * c2], hB[2 * c2], hA[2 * c2 + 1], hB[2 * c2 + 1]);
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();
    if (wiw == 0 && lane == 0) {
      tma_store_2d(&p.tmOut, sOut, n0, m0 + wg * 64);
      asm volatile("cp.async.bulk.commit_group;\n cp.async.bulk.wait_group.read 0;\n" ::: "memory");
    }
  }
}

// =========================================================================
// Modular device phase 2: FP8 C^T = W @ X^T (BW=64, BM=96/128/192) -> row-major [M, N]
// =========================================================================
template <int BM, int ST, bool Early = false, int FixedK = 0>
__device__ __forceinline__ void fp8CtPhase(uint8_t* sm, const CtP& p, int n0, int m0) {
  constexpr int BW = 64, BK = 128, WB = BW * BK, XB = BM * BK, SB = WB + XB;
  uint8_t* sW = sm;
  uint8_t* sX = sm + ST * WB;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + ST * SB);
  const int tid = threadIdx.x, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int nch = FixedK ? FixedK / 128 : p.K >> 7;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) { mbar_init(bars + s, 1); }
    fence_barrier_init();
#ifdef LF_AF3_DIFF_PDL
    // A captured chain has immutable packed weights. Issue them
    // before waiting, with the full weight + activation byte count.
    if constexpr (Early) {
#pragma unroll
      for (int s = 0; s < ST; ++s) {
        if (s < nch) {
          mbar_expect(bars + s, SB);
          tma_load_2d(sW + s * WB, &p.tmW, bars + s, s * BK, n0);
        }
      }
    }
  }
  if constexpr (Early) diffpdl::depend();
  if (tid == 0) {
#endif
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      if (s < nch) {
        if constexpr (!Early) {
          mbar_expect(bars + s, SB);
          tma_load_2d(sW + s * WB, &p.tmW, bars + s, s * BK, n0);
        }
        if constexpr (BM <= 128 || FixedK) {
          tma_load_2d(sX + s * XB, &p.tmX, bars + s, s * BK, m0);
        } else {
          constexpr int H = BM / 2;
          tma_load_2d(sX + s * XB, &p.tmX, bars + s, s * BK, m0);
          tma_load_2d(sX + s * XB + H * BK, &p.tmX, bars + s, s * BK, m0 + H);
        }
      }
    }
  }
  __syncthreads();

  const uint32_t sW_u = smem_u32(sW), sX_u = smem_u32(sX);
  float acc[BM / 2];
  mbar_wait(bars + 0, 0);
  stepFp8<BM, 0>(acc, sW_u, sX_u);
#pragma unroll (FixedK ? FixedK / 128 : 1)
  for (int ch = 1; ch < nch; ++ch) {
    const int cur = ch % ST;
    mbar_wait(bars + cur, (ch / ST) & 1);
    stepFp8<BM, 1>(acc, sW_u + (uint32_t)(cur * WB), sX_u + (uint32_t)(cur * XB));
    const int oldCh = ch - 2, nxtCh = oldCh + ST;
    if (oldCh >= 0 && nxtCh < nch) {
      wgmma_wait<2>();
      if (tid == 0) {
        const int rslot = oldCh % ST;
        mbar_expect(bars + rslot, SB);
        tma_load_2d(sW + rslot * WB, &p.tmW, bars + rslot, nxtCh * BK, n0);
        if constexpr (BM <= 128 || FixedK) {
          tma_load_2d(sX + rslot * XB, &p.tmX, bars + rslot, nxtCh * BK, m0);
        } else {
          constexpr int H = BM / 2;
          tma_load_2d(sX + rslot * XB, &p.tmX, bars + rslot, nxtCh * BK, m0);
          tma_load_2d(sX + rslot * XB + H * BK, &p.tmX, bars + rslot, nxtCh * BK, m0 + H);
        }
      }
    }
  }
  wgmma_wait<0>();

  constexpr int NBLK = FixedK ? 1 : (BM + 63) / 64;
  const float alpha = p.alpha;
  const int mtx = lane >> 3;
  const uint32_t gran = (uint32_t)(2 * wiw + (mtx & 1));
#pragma unroll
  for (int rb = 0; rb < NBLK; ++rb) {
    const int rOff = rb * 64;
    const int rLim = FixedK ? BM : min(BM - rOff, 64);
    const uint32_t sO_u = smem_u32(sm + rb * 8192);
    const int n16 = rLim >> 4;
#pragma unroll
    for (int c2 = 0; c2 < (FixedK ? BM / 16 : 4); ++c2) {
      if (c2 < n16) {
        const int g0 = (rOff >> 3) + 2 * c2;
        const uint32_t hA0 = pack_h2(acc[4 * g0] * alpha, acc[4 * g0 + 1] * alpha);
        const uint32_t hB0 = pack_h2(acc[4 * g0 + 2] * alpha, acc[4 * g0 + 3] * alpha);
        const uint32_t hA1 = pack_h2(acc[4 * (g0 + 1)] * alpha, acc[4 * (g0 + 1) + 1] * alpha);
        const uint32_t hB1 = pack_h2(acc[4 * (g0 + 1) + 2] * alpha, acc[4 * (g0 + 1) + 3] * alpha);
        const int srow = 16 * c2 + 8 * (mtx >> 1) + (lane & 7);
        stsm_x4_t(sO_u + (uint32_t)srow * 128u + ((gran ^ (uint32_t)(srow & 7)) << 4), hA0, hB0, hA1, hB1);
      }
    }
    if ((rLim & 15) == 8) {
      const int g0 = (rOff >> 3) + 2 * n16;
      const uint32_t hA0 = pack_h2(acc[4 * g0] * alpha, acc[4 * g0 + 1] * alpha);
      const uint32_t hB0 = pack_h2(acc[4 * g0 + 2] * alpha, acc[4 * g0 + 3] * alpha);
      const int srow = 16 * n16 + (lane & 7);
      stsm_x2_t(sO_u + (uint32_t)srow * 128u + ((gran ^ (uint32_t)(srow & 7)) << 4), hA0, hB0);
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  if (wiw == 0 && lane == 0) {
#pragma unroll
    for (int rb = 0; rb < NBLK; ++rb) {
      const int rOff = rb * 64;
      const int rLim = FixedK ? BM : min(BM - rOff, 64);
      tma_store_2d(rLim == 64 ? &p.tmOut64 : &p.tmOutTail, sm + rb * 8192, n0, m0 + rOff);
    }
    asm volatile("cp.async.bulk.commit_group;\n cp.async.bulk.wait_group.read 0;\n" ::: "memory");
  }
}

// =========================================================================
// Modular device phase 3: FP16 C^T = W @ X^T (BW=64*NW, BM=64..256) -> row-major [M, N]
// =========================================================================
template <int NW, int BM, int ST, bool Early = false, int FixedK = 0>
__device__ __forceinline__ void f16CtPhase(uint8_t* sm, const CtP& p, int n0, int m0) {
  constexpr int BW = 64 * NW, BK = 64, WB = BW * BK * 2, XB = BM * BK * 2, SB = WB + XB;
  uint8_t* sW = sm;
  uint8_t* sX = sm + ST * WB;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + ST * SB);
  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int nch = FixedK ? FixedK / BK : p.K / BK;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) { mbar_init(bars + s, 1); }
    fence_barrier_init();
#ifdef LF_AF3_DIFF_PDL
    // A captured chain has immutable packed weights. Issue them
    // before waiting, with the full weight + activation byte count.
    if constexpr (Early) {
#pragma unroll
      for (int s = 0; s < ST; ++s) {
        if (s < nch) {
          mbar_expect(bars + s, SB);
          tma_load_2d(sW + s * WB, &p.tmW, bars + s, s * BK, n0);
        }
      }
    }
  }
  if constexpr (Early) diffpdl::depend();
  if (tid == 0) {
#endif
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      if (s < nch) {
        if constexpr (!Early) {
          mbar_expect(bars + s, SB);
          tma_load_2d(sW + s * WB, &p.tmW, bars + s, s * BK, n0);
        }
        if constexpr (BM <= 152) {
          tma_load_2d(sX + s * XB, &p.tmX, bars + s, s * BK, m0);
        } else {
          constexpr int H = BM / 2;
          tma_load_2d(sX + s * XB, &p.tmX, bars + s, s * BK, m0);
          tma_load_2d(sX + s * XB + H * BK * 2, &p.tmX, bars + s, s * BK, m0 + H);
        }
      }
    }
  }
  __syncthreads();

  const uint32_t sW_u = smem_u32(sW) + (uint32_t)(wg * 64 * BK * 2), sX_u = smem_u32(sX);
  float acc[BM / 2];
  mbar_wait(bars + 0, 0);
  stepF16<BM, 0>(acc, sW_u, sX_u);
#pragma unroll (FixedK ? FixedK / BK : 1)
  for (int ch = 1; ch < nch; ++ch) {
    const int cur = ch % ST;
    mbar_wait(bars + cur, (ch / ST) & 1);
    stepF16<BM, 1>(acc, sW_u + (uint32_t)(cur * WB), sX_u + (uint32_t)(cur * XB));
    const int oldCh = ch - 2, nxtCh = oldCh + ST;
    if (oldCh >= 0 && nxtCh < nch) {
      wgmma_wait<2>();
      if constexpr (NW > 1) { __syncthreads(); }
      if (tid == 0) {
        const int rslot = oldCh % ST;
        mbar_expect(bars + rslot, SB);
        tma_load_2d(sW + rslot * WB, &p.tmW, bars + rslot, nxtCh * BK, n0);
        if constexpr (BM <= 152) {
          tma_load_2d(sX + rslot * XB, &p.tmX, bars + rslot, nxtCh * BK, m0);
        } else {
          constexpr int H = BM / 2;
          tma_load_2d(sX + rslot * XB, &p.tmX, bars + rslot, nxtCh * BK, m0);
          tma_load_2d(sX + rslot * XB + H * BK * 2, &p.tmX, bars + rslot, nxtCh * BK, m0 + H);
        }
      }
    }
  }
  wgmma_wait<0>();
  if constexpr (NW > 1) { __syncthreads(); }

  // For the single-wave projections one map covers every row.
  // Keep the 64-row maps for the other callers.
  constexpr int NBLK = FixedK ? 1 : (BM + 63) / 64;
  constexpr int WG_OUT_BYTES = FixedK ? BM * 128 : NBLK * 8192;
  uint8_t* sOutBase = sm + wg * WG_OUT_BYTES;
  const int mtx = lane >> 3;
  const uint32_t gran = (uint32_t)(2 * wiw + (mtx & 1));
#pragma unroll
  for (int rb = 0; rb < NBLK; ++rb) {
    const int rOff = rb * 64;
    const int rLim = FixedK ? BM : min(BM - rOff, 64);
    const uint32_t sO_u = smem_u32(sOutBase + rb * 8192);
    const int n16 = rLim >> 4;
#pragma unroll
    for (int c2 = 0; c2 < (FixedK ? BM / 16 : 4); ++c2) {
      if (c2 < n16) {
        const int g0 = (rOff >> 3) + 2 * c2;
        const uint32_t hA0 = pack_h2(acc[4 * g0], acc[4 * g0 + 1]);
        const uint32_t hB0 = pack_h2(acc[4 * g0 + 2], acc[4 * g0 + 3]);
        const uint32_t hA1 = pack_h2(acc[4 * (g0 + 1)], acc[4 * (g0 + 1) + 1]);
        const uint32_t hB1 = pack_h2(acc[4 * (g0 + 1) + 2], acc[4 * (g0 + 1) + 3]);
        const int srow = 16 * c2 + 8 * (mtx >> 1) + (lane & 7);
        stsm_x4_t(sO_u + (uint32_t)srow * 128u + ((gran ^ (uint32_t)(srow & 7)) << 4), hA0, hB0, hA1, hB1);
      }
    }
    if ((rLim & 15) == 8) {
      const int g0 = (rOff >> 3) + 2 * n16;
      const uint32_t hA0 = pack_h2(acc[4 * g0], acc[4 * g0 + 1]);
      const uint32_t hB0 = pack_h2(acc[4 * g0 + 2], acc[4 * g0 + 3]);
      const int srow = 16 * n16 + (lane & 7);
      stsm_x2_t(sO_u + (uint32_t)srow * 128u + ((gran ^ (uint32_t)(srow & 7)) << 4), hA0, hB0);
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  if (wiw == 0 && lane == 0) {
#pragma unroll
    for (int rb = 0; rb < NBLK; ++rb) {
      const int rOff = rb * 64;
      const int rLim = FixedK ? BM : min(BM - rOff, 64);
      tma_store_2d(rLim == 64 ? &p.tmOut64 : &p.tmOutTail, sOutBase + rb * 8192, n0 + wg * 64, m0 + rOff);
    }
    asm volatile("cp.async.bulk.commit_group;\n cp.async.bulk.wait_group.read 0;\n" ::: "memory");
  }
}
#endif

template <int NW, int BN, int ST, int CTA_SM>
__global__ void __launch_bounds__(128 * NW, CTA_SM)
fp8TileK(const __grid_constant__ Fp8P p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  extern __shared__ __align__(1024) uint8_t sm[];
  constexpr int BM = 64 * NW;
  const int mTiles = (p.M + BM - 1) / BM;
  const int mt = blockIdx.x % mTiles, nt = blockIdx.x / mTiles;
  fp8TilePhase<NW, BN, ST>(sm, p, mt * BM, nt * BN);
#endif
}

template <int BM, int ST, bool Early = false>
__global__ void __launch_bounds__(128, 1)
fp8CtK(const __grid_constant__ CtP p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  extern __shared__ __align__(1024) uint8_t sm[];
  fp8CtPhase<BM, ST, Early>(sm, p, blockIdx.x * 64, blockIdx.y * BM);
#endif
}

template <int NW, int BM, int ST, int CTA_SM, bool Early = false>
__global__ void __launch_bounds__(128 * NW, CTA_SM)
f16CtK(const __grid_constant__ CtP p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  extern __shared__ __align__(1024) uint8_t sm[];
  f16CtPhase<NW, BM, ST, Early>(sm, p, blockIdx.x * (64 * NW), blockIdx.y * BM);
#endif
}

inline void makeMap2D(CUtensorMap* m, CUtensorMapDataType dt, const void* ptr,
                      int cols, int rows, size_t rowBytes, int boxC, int boxR,
                      CUtensorMapSwizzle sw = CU_TENSOR_MAP_SWIZZLE_128B) {
  cuuint64_t dims[2] = { (cuuint64_t)cols, (cuuint64_t)rows };
  cuuint64_t strides[1] = { (cuuint64_t)rowBytes };
  cuuint32_t box[2] = { (cuuint32_t)boxC, (cuuint32_t)boxR };
  cuuint32_t elem[2] = { 1, 1 };
  CUresult r = tc5a::encoder()(m, dt, 2, const_cast<void*>(ptr), dims, strides, box, elem,
                               CU_TENSOR_MAP_INTERLEAVE_NONE, sw,
                               CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) { fprintf(stderr, "dgemm90: cuTensorMapEncodeTiled err %d (box %dx%d)\n", (int)r, boxC, boxR); lfExit(1); }
}

inline int stageMask() {
  static const int m = [] {
    if (!hopperKernels()) return 0;
    if (const char* e = getenv("AF3_DGEMM90"); e && !atoi(e)) return 0;
    if (const char* e = getenv("AF3_DGEMM90_MASK")) return atoi(e);
    return 15;
  }();
  return m;
}

template <int NW, int BN, int ST, int CTA_SM>
inline void launchFp8Tile(const uint8_t* x8, const uint8_t* w8, half* out, int M, int N, int K, float alpha) {
  constexpr int BM = 64 * NW, BK = 128;
  constexpr int smem = ST * (BM + BN) * BK + 128;
  static bool attrSet = false;
  if (!attrSet) {
    CK(cudaFuncSetAttribute(fp8TileK<NW, BN, ST, CTA_SM>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    attrSet = true;
  }
  Fp8P p{};
  makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_UINT8, x8, K, M, (size_t)K, BK, BM);
  makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_UINT8, w8, K, N, (size_t)K, BK, BN);
  makeMap2D(&p.tmOut, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, out, N, M, (size_t)N * 2, BN, 64,
            BN == 32 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_128B);
  p.M = M; p.K = K; p.alpha = alpha;
  const unsigned grid = (unsigned)(((M + BM - 1) / BM) * (N / BN));
  fp8TileK<NW, BN, ST, CTA_SM><<<grid, 128 * NW, smem, STREAM>>>(p);
}

template <int BM, int ST>
inline void launchFp8Ct(const uint8_t* x8, const uint8_t* w8, half* out, int M, int N, int K, float alpha) {
  constexpr int BW = 64, BK = 128;
  constexpr int smem = ST * (BW + BM) * BK + 128;
  static bool attrSet = false;
  if (!attrSet) {
    CK(cudaFuncSetAttribute(fp8CtK<BM, ST>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
#ifdef LF_AF3_DIFF_PDL
    if constexpr (BM == 192 && ST == 6)
      CK(cudaFuncSetAttribute(fp8CtK<BM, ST, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
#endif
    attrSet = true;
  }
  const int boxX = (BM <= 128) ? BM : (BM / 2);
  const int tailR = (BM % 64) ? (BM % 64) : 64;
  CtP p{};
  makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_UINT8, w8, K, N, (size_t)K, BK, BW);
  makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_UINT8, x8, K, M, (size_t)K, BK, boxX);
  makeMap2D(&p.tmOut64, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, out, N, M, (size_t)N * 2, 64, 64);
  makeMap2D(&p.tmOutTail, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, out, N, M, (size_t)N * 2, 64, tailR);
  p.M = M; p.N = N; p.K = K; p.alpha = alpha;
  dim3 gr((unsigned)(N / BW), (unsigned)((M + BM - 1) / BM));
#ifdef LF_AF3_DIFF_PDL
  if constexpr (BM == 192 && ST == 6) {
    if (diffpdl::specialized) return diffpdl::launch(diffpdl::Projection, fp8CtK<BM, ST, true>, gr, 128, smem, p);
  }
#endif
  fp8CtK<BM, ST><<<gr, 128, smem, STREAM>>>(p);
}

template <int NW, int BM, int ST, int CTA_SM>
inline void launchF16Ct(const half* x, const half* wKMajor, half* out, int M, int N, int K) {
  constexpr int BW = 64 * NW, BK = 64;
  constexpr int smem = ST * (BW + BM) * BK * 2 + 128;
  static bool attrSet = false;
  if (!attrSet) {
    CK(cudaFuncSetAttribute(f16CtK<NW, BM, ST, CTA_SM>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
#ifdef LF_AF3_DIFF_PDL
    if constexpr ((NW == 1 && BM == 152) || (NW == 3 && BM == 192))
      CK(cudaFuncSetAttribute(f16CtK<NW, BM, ST, CTA_SM, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
#endif
    attrSet = true;
  }
  const int boxX = (BM <= 152) ? BM : (BM / 2);
  const int tailR = (BM % 64) ? (BM % 64) : 64;
  CtP p{};
  makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wKMajor, K, N, (size_t)K * 2, BK, BW);
  makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, x, K, M, (size_t)K * 2, BK, boxX);
  makeMap2D(&p.tmOut64, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, out, N, M, (size_t)N * 2, 64, 64);
  makeMap2D(&p.tmOutTail, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, out, N, M, (size_t)N * 2, 64, tailR);
  p.M = M; p.N = N; p.K = K; p.alpha = 1.f;
  dim3 gr((unsigned)(N / BW), (unsigned)((M + BM - 1) / BM));
#ifdef LF_AF3_DIFF_PDL
  if constexpr ((NW == 1 && BM == 152) || (NW == 3 && BM == 192)) {
    if (diffpdl::specialized) return diffpdl::launch(diffpdl::Projection, f16CtK<NW, BM, ST, CTA_SM, true>, gr, 128 * NW, smem, p);
  }
#endif
  f16CtK<NW, BM, ST, CTA_SM><<<gr, 128 * NW, smem, STREAM>>>(p);
}

#ifdef LF_AF3_DIFF_PDL
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
__device__ __forceinline__ void qkvRelease(uint64_t* b) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n"
               :: "r"(smem_u32(b)) : "memory");
}
#endif
// Adapted from 7818f702. On 114 SMs, 14 x 8 tiles fit one wave.
// The weight packer swaps pairs and lanes within each group of 32,
// so each lane can store eight contiguous channels without staging Y.
struct DirectP {
  CUtensorMap tmX, tmW;
  half* out;
  int rows;
  float alpha;
};

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
template<int N, bool E8>
__device__ __forceinline__ void storeDirect(const DirectP& p, const float (&acc)[N / 2], int row, int col) {
  const int tid = threadIdx.x, lane = tid % 32;
  const float scale = E8 ? p.alpha : 1.f;
#pragma unroll
  for (int g = 0; g < N / 32; ++g) {
#pragma unroll
    for (int side = 0; side < 2; ++side) {
      const int r = row + tid / 32 * 16 + lane / 4 + side * 8;
      if (r < p.rows) {
        const float* a = acc + g * 16 + side * 2;
        auto pair = [&](int i) { return pack_h2(a[i] * scale, a[i + 1] * scale); };
        const int c = col + g * 32 + (lane % 4) * 8;
        *reinterpret_cast<uint4*>(p.out + r * 768 + c) = make_uint4(pair(0), pair(4), pair(8), pair(12));
      }
    }
  }
}
#endif

template<int K, bool E8>
__global__ void __launch_bounds__(416, 1)
directK(const __grid_constant__ DirectP p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int M = 192, N = 96, ST = E8 ? 4 : 5, BK = E8 ? 128 : 64;
  constexpr int panels = K / BK, A = M * 128, B = N * 128;
  extern __shared__ __align__(1024) uint8_t sm[];
  auto w = sm + ST * A;
  auto full = reinterpret_cast<uint64_t*>(sm + ST * (A + B));
  auto empty = full + ST;
  const int tid = threadIdx.x, wg = tid / 128, lane = tid % 32;
  const int row = blockIdx.y * M, col = blockIdx.x * N;
  if (tid == 384) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      mbar_init(full + s, 1);
      mbar_init(empty + s, 12);
    }
    fence_barrier_init();
  }
  __syncthreads();
  if constexpr (!E8) {
    // The half chain overlaps launches. Only W is ready before the wait.
    if (tid == 384) {
#pragma unroll
      for (int s = 0; s < ST; ++s) {
        mbar_expect(full + s, A + B);
        tma_load_2d(w + s * B, &p.tmW, full + s, s * BK, col);
      }
    }
    diffpdl::depend();
  }
  if (wg == 3) {
    if (tid != 384) return;
#pragma unroll
    for (int ch = 0; ch < panels; ++ch) {
      const int s = ch % ST;
      if (ch >= ST) mbar_wait(empty + s, (ch / ST - 1) & 1);
      if (E8 || ch >= ST) {
        mbar_expect(full + s, A + B);
        tma_load_2d(w + s * B, &p.tmW, full + s, ch * BK, col);
      }
      tma_load_2d(sm + s * A, &p.tmX, full + s, ch * BK, row);
    }
    return;
  }
  const uint32_t ax = smem_u32(sm) + __shfl_sync(~0u, wg, 0) * 8192, aw = smem_u32(w);
  float acc[N / 2] = {};
#pragma unroll
  for (int ch = 0; ch < panels; ++ch) {
    const int s = ch % ST;
    mbar_wait(full + s, (ch / ST) & 1);
    if constexpr (E8) {
      // Preserve cuBLASLt's FP32 additions between 128-channel panels.
      float part[N / 2];
      stepFp8<N, 0>(part, ax + s * A, aw + s * B);
      wgmma_wait<0>();
      if (ch + ST < panels && lane == 0) qkvRelease(empty + s);
#pragma unroll
      for (int i = 0; i < N / 2; ++i) acc[i] += part[i];
    } else {
      constexpr int hold = K == 768 ? 1 : 2;
      if (ch == 0) stepF16<N, 0>(acc, ax, aw);
      else stepF16<N, 1>(acc, ax + s * A, aw + s * B);
      if (ch >= hold && ch - hold + ST < panels) {
        wgmma_wait<hold>();
        if (lane == 0) qkvRelease(empty + (ch - hold) % ST);
      }
    }
  }
  wgmma_wait<0>();
  storeDirect<N, E8>(p, acc, row, col);
#endif
}

template<int K, class T>
inline void launchDirect(const T* x, const T* w, half* out, int rows, float alpha = 1.f) {
  static_assert(K == 768 || K == 1536);
  constexpr bool E8 = sizeof(T) == 1;
  constexpr auto type = E8 ? CU_TENSOR_MAP_DATA_TYPE_UINT8 : CU_TENSOR_MAP_DATA_TYPE_FLOAT16;
  constexpr int bytes = (E8 ? 4 : 5) * (192 + 96) * 128 + 128;
  auto kernel = directK<K, E8>;
  static LF_TLS bool ready = false;
  if (!ready) {
    CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    ready = true;
  }
  DirectP p{};
  makeMap2D(&p.tmX, type, x, K, rows, K * sizeof(T), 128 / sizeof(T), 192);
  makeMap2D(&p.tmW, type, w, K, 768, K * sizeof(T), 128 / sizeof(T), 96);
  p.out = out;
  p.rows = rows;
  p.alpha = alpha;
  dim3 grid(8, (rows + 191) / 192);
  if constexpr (E8) kernel<<<grid, 416, bytes, STREAM>>>(p);
  else diffpdl::launch(diffpdl::Projection, kernel, grid, 416, bytes, p);
}

// 34 row tiles in the persistent up projection. At 6528 rows the
// 256 x 192 half grid takes 104 blocks. A separate producer warp
// would cap each consumer at 96 registers, all needed by accumulators.
// Let the first consumer refill the ring once all groups release a slot.
template<int K, bool E8, int M, int N, int ST>
__global__ void __launch_bounds__(M * 2, 1)
longDirectK(const __grid_constant__ DirectP p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BK = E8 ? 128 : 64, panels = K / BK;
  constexpr int A = M * 128, B = N * 128;
  static_assert(panels >= ST && (!E8 || K == 768));
  extern __shared__ __align__(1024) uint8_t sm[];
  auto w = sm + ST * A;
  auto full = reinterpret_cast<uint64_t*>(w + ST * B);
  const int tid = threadIdx.x, wg = tid / 128;
  const int row = blockIdx.y * M, col = blockIdx.x * N;
  if (!tid) {
#pragma unroll
    for (int s = 0; s < ST; ++s) mbar_init(full + s, 1);
    fence_barrier_init();
  }
  __syncthreads();
  auto loadPanel = [&](int ch) {
    const int s = ch % ST;
    if (!tid) {
      mbar_expect(full + s, A + B);
      tma_load_2d(w + s * B, &p.tmW, full + s, ch * BK, col);
      tma_load_2d(sm + s * A, &p.tmX, full + s, ch * BK, row);
    }
  };
#pragma unroll
  for (int s = 0; s < ST; ++s) loadPanel(s);
  const uint32_t ax = smem_u32(sm) + __shfl_sync(~0u, wg, 0) * 8192, aw = smem_u32(w);
  float acc[N / 2] = {};
#pragma unroll
  for (int ch = 0; ch < panels; ++ch) {
    const int s = ch % ST;
    mbar_wait(full + s, (ch / ST) & 1);
    if constexpr (E8) {
      // cuBLASLt adds independent 128-channel partials in FP32.
      float part[N / 2];
      stepFp8<N, 0>(part, ax + s * A, aw + s * B);
      wgmma_wait<0>();
      if (ch + ST < panels) {
        __syncthreads();
        loadPanel(ch + ST);
      }
#pragma unroll
      for (int i = 0; i < N / 2; ++i) acc[i] += part[i];
    } else {
      constexpr int hold = 2;
      if (!ch) stepF16<N, 0>(acc, ax, aw);
      else stepF16<N, 1>(acc, ax + s * A, aw + s * B);
      if (ch >= hold && ch - hold + ST < panels) {
        wgmma_wait<hold>();
        __syncthreads();
        loadPanel(ch - hold + ST);
      }
    }
  }
  wgmma_wait<0>();
  storeDirect<N, E8>(p, acc, row, col);
#endif
}

template<int K, class T>
inline void launchLongDirect(const T* x, const T* w, half* out, int rows, float alpha = 1.f) {
  constexpr bool E8 = sizeof(T) == 1;
  constexpr int M = E8 ? 192 : 256, N = E8 ? 128 : 192, ST = E8 ? 5 : 4;
  constexpr auto type = E8 ? CU_TENSOR_MAP_DATA_TYPE_UINT8 : CU_TENSOR_MAP_DATA_TYPE_FLOAT16;
  constexpr int bytes = ST * (M + N) * 128 + 128;
  auto kernel = longDirectK<K, E8, M, N, ST>;
  static LF_TLS bool ready = false;
  if (!ready) {
    CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    ready = true;
  }
  DirectP p{};
  makeMap2D(&p.tmX, type, x, K, rows, K * sizeof(T), 128 / sizeof(T), M);
  makeMap2D(&p.tmW, type, w, K, 768, K * sizeof(T), 128 / sizeof(T), N);
  p.out = out;
  p.rows = rows;
  p.alpha = alpha;
  kernel<<<dim3(768 / N, (rows + M - 1) / M), M * 2, bytes, STREAM>>>(p);
}

struct QkvP {
  CUtensorMap tmW, tmX;
  int M;
};
template<bool Swi> using TokenP = std::conditional_t<Swi, CtP, QkvP>;

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
// Packed SiLU(a) * value = (a/2 + a/2 * tanh(a/2)) * value.
__device__ __forceinline__ uint32_t packedGate(uint32_t a, uint32_t v) {
  uint32_t h, t, y;
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(h) : "r"(a), "r"(0x38003800u));
  asm("tanh.approx.f16x2 %0, %1;" : "=r"(t) : "r"(h));
  asm("fma.rn.f16x2 %0, %1, %2, %1;" : "=r"(y) : "r"(h), "r"(t));
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(y) : "r"(y), "r"(v));
  return y;
}

// FP16 accumulator form adapted from Opus and Neon (0afec360).
template <int SD>
__device__ __forceinline__ void wgmma_ss_n192k16_f16h(uint32_t (&d)[48], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n192k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, %48, %49, 0, 1, 1, 0, 0;\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),
        "=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15]),
        "=r"(d[16]),"=r"(d[17]),"=r"(d[18]),"=r"(d[19]),"=r"(d[20]),"=r"(d[21]),"=r"(d[22]),"=r"(d[23]),
        "=r"(d[24]),"=r"(d[25]),"=r"(d[26]),"=r"(d[27]),"=r"(d[28]),"=r"(d[29]),"=r"(d[30]),"=r"(d[31]),
        "=r"(d[32]),"=r"(d[33]),"=r"(d[34]),"=r"(d[35]),"=r"(d[36]),"=r"(d[37]),"=r"(d[38]),"=r"(d[39]),
        "=r"(d[40]),"=r"(d[41]),"=r"(d[42]),"=r"(d[43]),"=r"(d[44]),"=r"(d[45]),"=r"(d[46]),"=r"(d[47])
      : "l"(da), "l"(db));
  } else {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n192k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, %48, %49, 1, 1, 1, 0, 0;\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
        "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
        "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),
        "+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31]),
        "+r"(d[32]),"+r"(d[33]),"+r"(d[34]),"+r"(d[35]),"+r"(d[36]),"+r"(d[37]),"+r"(d[38]),"+r"(d[39]),
        "+r"(d[40]),"+r"(d[41]),"+r"(d[42]),"+r"(d[43]),"+r"(d[44]),"+r"(d[45]),"+r"(d[46]),"+r"(d[47])
      : "l"(da), "l"(db));
  }
}

#endif
// Half QKVG and half or FP8 SwiGLU at five samples on 114 SMs. Adapted from the persistent
// producer/consumer schedule in da55884f. A 192-row tile gives
// 224, 336 or 544 tiles at 522, 783 and 1305 tokens.
template<bool Swi, bool E8 = false, bool Early = false>
__global__ void __launch_bounds__(512, 1)
tokenProductK(const __grid_constant__ TokenP<Swi> p, half* out, float si, float so) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int M = 192, N = 192, ST = E8 ? 3 : 4;
  static_assert(!E8 || Swi);
  constexpr int K = E8 ? 128 : 64, panels = 768 / K;
  static_assert(panels % ST == 0);
  constexpr int A = M * 128, B = N * 128, Y = E8 ? M * N / 2 : 0;
  extern __shared__ __align__(1024) uint8_t sm[];
  auto x = sm;
  auto w = x + ST * A;
  auto y = w + ST * B;
  auto full = reinterpret_cast<uint64_t*>(y + Y);
  auto empty = full + ST;
  const int tid = threadIdx.x, wg = tid / 128, warp = tid / 32 % 4, lane = tid % 32;
  const int rows = (p.M + M - 1) / M, count = rows * (3072 / N);
  if (tid == 384) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      mbar_init(full + s, 1);
      mbar_init(empty + s, 12);
    }
    fence_barrier_init();
  }
  __syncthreads();
  // Half products need only the first weight panel in flight. Fill the
  // remaining slots with paired X and W requests after the wait.
  constexpr int pre = E8 ? ST : (Swi || Early ? 1 : 0);
  if constexpr (Swi || Early) {
    // Preload immutable weights before the preceding residual
    // update publishes X. The producer sets the expected bytes for both operands.
    if (tid == 384) {
#pragma unroll
      for (int s = 0; s < pre; ++s) {
        mbar_expect(full + s, A + B);
        tma_load_2d(w + s * B, &p.tmW, full + s, s * K, (blockIdx.x % 16) * N);
      }
    }
    diffpdl::depend();
  }
  if (wg == 3) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;");
    if (tid != 384) return;
    if constexpr (Swi || Early) {
#pragma unroll
      for (int s = 0; s < pre; ++s)
        tma_load_2d(x + s * A, &p.tmX, full + s, s * K, (blockIdx.x / 16) * M);
    }
    int u = pre;
    for (int tile = blockIdx.x; tile < count; tile += gridDim.x) {
      const int m = tile / (3072 / N);
      const int n = tile % (3072 / N);
#pragma unroll 1
      for (int ch = tile == blockIdx.x ? pre : 0; ch < panels; ++ch, ++u) {
        const int s = u % ST;
        if (u >= ST) mbar_wait(empty + s, (u / ST - 1) & 1);
        mbar_expect(full + s, A + B);
        tma_load_2d(x + s * A, &p.tmX, full + s, ch * K, m * M);
        tma_load_2d(w + s * B, &p.tmW, full + s, ch * K, n * N);
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 160;");
  const uint32_t ax = smem_u32(x + wg * 8192), aw = smem_u32(w);
  // Half products cycle each slot three times per tile, FP8 twice.
  int phase = 0;
  for (int tile = blockIdx.x; tile < count; tile += gridDim.x) {
    const int m0 = M * (tile / (3072 / N));
    const int n0 = N * (tile % (3072 / N));
    // Only the persistent half SwiGLU uses half accumulation. QKVG
    // and the FP8 SwiGLU retain the original FP32 accumulators.
    constexpr bool narrow = Swi && !E8;
    std::conditional_t<narrow, uint32_t[N / 4], float[N / 2]> acc;
    auto packed = [&](auto first, uint32_t x0, uint32_t w0) {
      if constexpr (narrow) {
        wgmma_fence();
        wgmma_ss_n192k16_f16h<decltype(first)::value>(acc, desc_sw128(x0), desc_sw128(w0));
#pragma unroll
        for (int j = 1; j < 4; ++j)
          wgmma_ss_n192k16_f16h<1>(acc, desc_sw128(x0 + j * 32), desc_sw128(w0 + j * 32));
        wgmma_commit();
      }
    };
    mbar_wait(full, phase);
    if constexpr (E8) stepFp8<N, 0>(acc, ax, aw);
    else if constexpr (narrow) packed(std::false_type{}, ax, aw);
    else stepF16<N, 0>(acc, ax, aw);
#pragma unroll
    for (int ch = 1; ch < panels; ++ch) {
      const int s = ch % ST;
      mbar_wait(full + s, phase ^ ((ch / ST) & 1));
      if constexpr (E8) stepFp8<N, 1>(acc, ax + s * A, aw + s * B);
      else if constexpr (narrow) packed(std::true_type{}, ax + s * A, aw + s * B);
      else stepF16<N, 1>(acc, ax + s * A, aw + s * B);
      wgmma_wait<1>();
      if (lane == 0) qkvRelease(empty + (ch - 1) % ST);
    }
    wgmma_wait<0>();
    if (lane == 0) qkvRelease(empty + ST - 1);

    phase ^= (panels / ST) & 1;
    if constexpr (!Swi) {
      // kMajor<true> puts four consecutive half pairs in each lane.
      const int row = m0 + wg * 64 + warp * 16 + (lane >> 2);
      const int col = n0 + 8 * (lane & 3);
#pragma unroll
      for (int j = 0; j < N / 32; ++j) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          float* a = acc + 16 * j + h * 2;
          uint4 v = make_uint4(pack_h2(a[0], a[1]), pack_h2(a[4], a[5]), pack_h2(a[8], a[9]), pack_h2(a[12], a[13]));
          if (row + 8 * h < p.M) *reinterpret_cast<uint4*>(out + (row + 8 * h) * 3072 + col + j * 32) = v;
        }
      }
      continue;
    }

    if constexpr (Swi && !E8) {
      // The weight permutation makes four pairs contiguous. Store 16 bytes
      // per lane and spend the former output buffer on a fourth input stage.
      const int col = n0 / 2 + (lane & 3) * 8;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int row = m0 + wg * 64 + warp * 16 + (lane >> 2) + 8 * h;
        if (row >= p.M) continue;
        auto pair = [&](int t) {
          const uint32_t* a = acc + 4 * t + h;
          return packedGate(a[0], a[2]);
        };
#pragma unroll
        for (int j = 0; j < N / 64; ++j) {
          const int t = 4 * j;
          *reinterpret_cast<uint4*>(out + row * 1536 + col + j * 32) =
              make_uint4(pair(t), pair(t + 1), pair(t + 2), pair(t + 3));
        }
      }
    }
    if constexpr (E8) {
      // Each group owns a 64 x 96 FP8 output panel. Delay the
      // reuse fence until after the next tile's matrix products.
      constexpr int stride = 32;
      uint8_t* base = y + wg * (Y / 3);
      const int srow = 16 * warp + (lane & 15);
      if (warp == 0 && lane == 0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
      asm volatile("bar.sync %0, 128;" :: "r"(wg + 1) : "memory");
#pragma unroll
      for (int col = 0; col < N / 64; ++col) {
        const uint32_t addr = smem_u32(base + (64 * col + srow) * stride);
        // The packer places four neighboring outputs in one lane.
        auto pair = [&](int t) {
          float* a = acc + 32 * col + t;
          return upsw90::pack_e4m3x2(upsw90::silu_(a[0] * si) * a[4] * so,
                                    upsw90::silu_(a[1] * si) * a[5] * so);
        };
        auto word = [&](int t) { return uint32_t(pair(t)) | (uint32_t(pair(t + 8)) << 16); };
        const int swizzle = (srow >> 2) & 1;
        stsm_x4(addr + (((lane >> 4) ^ swizzle) << 4), word(0), word(2), word(16), word(18));
      }
      asm volatile("fence.proxy.async.shared::cta; bar.sync %0, 128;" :: "r"(wg + 1) : "memory");
      if (warp == 0 && lane == 0) {
#pragma unroll
        for (int col = 0; col < N / 64; ++col)
          tma_store_2d(&p.tmOut64, base + col * 64 * stride, (n0 + col * 64) / 2, m0 + wg * 64);
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      }
    }
  }
  if (E8 && warp == 0 && lane == 0) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
#endif
}

template<bool Swi, bool Early = false>
inline void launchTokenProduct(const half* x, const half* w, half* out, int rows) {
  constexpr int smem = 4 * 384 * 128 + 128;
  static LF_TLS bool ready = false;
  if (!ready) {
    CK(cudaFuncSetAttribute(tokenProductK<Swi, false, Early>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    ready = true;
  }
  TokenP<Swi> p{};
  p.M = rows;
  makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, x, 768, rows, 1536, 64, 192);
  makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, w, 768, 3072, 1536, 64, 192);
  if constexpr (Swi) {
    // Every producer prefetches tile zero before entering the tile loop.
    // Seven row tiles only have 112 valid first tiles.
    const int blocks = rows <= 7 * 192 ? 112 : 114;
    diffpdl::launch(diffpdl::Up, tokenProductK<true>, dim3(blocks), 512, smem, p, out, 1.f, 1.f);
  } else if constexpr (Early) {
    // All seven row tiles fit in one wave. Wait for the norm before reading X.
    diffpdl::launch(diffpdl::Projection, tokenProductK<false, false, true>, dim3(112), 512, smem, p, out, 1.f, 1.f);
  } else {
    tokenProductK<false><<<114, 512, smem, STREAM>>>(p, out, 1.f, 1.f);
  }
}

inline void launchTokenUp8(const uint8_t* x, const uint8_t* w, uint8_t* out, int rows, float si, float scOut) {
  constexpr int smem = 3 * 384 * 128 + 192 * 96 + 128;
  static LF_TLS bool ready = false;
  if (!ready) {
    CK(cudaFuncSetAttribute(tokenProductK<true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    ready = true;
  }
  CtP p{};
  p.M = rows;
  makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_UINT8, x, 768, rows, 768, 128, 192);
  makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_UINT8, w, 768, 3072, 768, 128, 192);
  makeMap2D(&p.tmOut64, CU_TENSOR_MAP_DATA_TYPE_UINT8, out, 1536, rows, 1536, 32, 64, CU_TENSOR_MAP_SWIZZLE_32B);
  diffpdl::launch(diffpdl::Up, tokenProductK<true, true>, dim3(114), 512, smem, p, static_cast<half*>(nullptr), si, si * scOut);
}

// One wave on the 114-SM H100. Nine 152-row tiles use twelve
// 64-channel blocks each. The longer grids use six 128-channel
// blocks per row tile. A fixed K unrolls the ring in both cases.
template<int BM>
struct Wave {
  static_assert(BM == 104 || BM == 144 || BM == 152);
  static constexpr int groups = BM == 152 ? 1 : 2;
  static constexpr int stages = BM == 152 ? 8 : 6;
  static constexpr int channels = 64 * groups;
};

// Five short samples fill 9 x 12 blocks on the 114-SM H100. Group four
// channel tiles reading the same X rows. Each block keeps independent
// TMA descriptors and barriers, so only launch placement changes.
template<class Kernel>
inline void launchShortProjection(Kernel kernel, dim3 grid, int smem, CtP p) {
  cudaLaunchAttribute attr[2]{};
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = 4;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[1].val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = dim3(128);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = STREAM;
  cfg.attrs = attr;
  cfg.numAttrs = diffpdl::active && (diffpdl::mask() & diffpdl::Projection) ? 2 : 1;
  CK(cudaLaunchKernelEx(&cfg, kernel, p));
}

template<int BM, int K>
__global__ void __launch_bounds__(128 * Wave<BM>::groups, 1)
waveK(const __grid_constant__ CtP p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using W = Wave<BM>;
  extern __shared__ __align__(1024) uint8_t sm[];
  f16CtPhase<W::groups, BM, W::stages, true, K>(sm, p, blockIdx.x * W::channels, blockIdx.y * BM);
#endif
}

template<int BM, int K>
inline void launchWave(const half* x, const half* w, half* out, int rows) {
  using W = Wave<BM>;
  static_assert(K == 768 || K == 1536);
  constexpr int smem = W::stages * (W::channels + BM) * 128 + 128;
  auto kernel = waveK<BM, K>;
  static LF_TLS bool ready = false;
  if (!ready) {
    CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    ready = true;
  }
  CtP p{};
  makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, w, K, 768, K * 2, 64, W::channels);
  makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, x, K, rows, K * 2, 64, BM);
  makeMap2D(&p.tmOutTail, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, out, 768, rows, 1536, 64, BM);
  if constexpr (BM == 152)
    return launchShortProjection(kernel, dim3(12, (rows + 151) / 152), smem, p);
  diffpdl::launch(diffpdl::Projection, kernel, dim3(768 / W::channels, (rows + BM - 1) / BM),
                  128 * W::groups, smem, p);
}

// Short five-sample chain on 114 SMs. Nine row tiles fill 108 SMs.
// Use a single X box per panel and a single output box including the last eight rows.
template<int K>
__global__ void __launch_bounds__(128, 1)
wave8K(const __grid_constant__ CtP p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  extern __shared__ __align__(1024) uint8_t sm[];
  fp8CtPhase<152, 6, true, K>(sm, p, blockIdx.x * 64, blockIdx.y * 152);
#endif
}

template<int K>
inline void launchWave8(const uint8_t* x, const uint8_t* w, half* out, int rows, float alpha) {
  static_assert(K == 768 || K == 1536);
  constexpr int smem = 6 * (64 + 152) * 128 + 128;
  auto kernel = wave8K<K>;
  static LF_TLS bool ready = false;
  if (!ready) {
    CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    ready = true;
  }
  CtP p{};
  makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_UINT8, w, K, 768, K, 128, 64);
  makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_UINT8, x, K, rows, K, 128, 152);
  makeMap2D(&p.tmOutTail, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, out, 768, rows, 1536, 64, 152);
  p.alpha = alpha;
  p.M = rows;
  p.K = K;
  p.N = 768;
  return launchShortProjection(kernel, dim3(12, (rows + 151) / 152), smem, p);
}
#endif

// --- Stage 1: FP8 outProj (M x 768 @ 768 x 768^T -> f16[M, 768]) ---
inline bool useFp8Out(int M, int K, int N) {
  return fp8TriHopper() && (stageMask() & 1) && K == 768 && N == 768 && M >= 64 && M <= 1536;
}
inline void runFp8Out(const uint8_t* x8, const uint8_t* w8, half* out, int M, float alpha) {
  if (M <= 128)       launchFp8Tile<1, 32, 6, 2>(x8, w8, out, M, 768, 768, alpha);
  else if (M <= 512)  launchFp8Tile<1, 64, 6, 2>(x8, w8, out, M, 768, 768, alpha);
  else if (M <= 1024) launchFp8Tile<2, 64, 6, 1>(x8, w8, out, M, 768, 768, alpha);
  else                launchFp8Ct<192, 6>(x8, w8, out, M, 768, 768, alpha);
}

// --- Stage 2: FP8 downProj (M x 1536 @ 768 x 1536^T -> f16[M, 768]) ---
inline bool useFp8Down(int M, int K, int N) {
  return fp8TriHopper() && (stageMask() & 2) && K == 1536 && N == 768 && M >= 192 && M <= 1536;
}
inline void runFp8Down(const uint8_t* x8, const uint8_t* w8, half* out, int M, float alpha) {
  if (M <= 512)       launchFp8Tile<1, 64, 12, 1>(x8, w8, out, M, 768, 1536, alpha);
  else if (M <= 768)  launchFp8Ct<96, 9>(x8, w8, out, M, 768, 1536, alpha);
  else if (M <= 1024) launchFp8Ct<128, 8>(x8, w8, out, M, 768, 1536, alpha);
  else                launchFp8Ct<192, 6>(x8, w8, out, M, 768, 1536, alpha);
}

// --- Stage 3: FP16 q/k/v/g (M x 768 @ 3072 x 768^T -> f16[M, 3072]) ---
inline bool useF16Qkv(int M, int K, int N) {
  return (stageMask() & 4) && K == 768 && N == 3072 && M >= 64 && M <= 1024;
}
// Five samples at 200 tokens pad to 1008 rows. Seven row tiles
// by sixteen channel tiles cover QKVG in 112 blocks. The half
// output projection uses nine by twelve. Both use a fixed K
// and one TMA output store per warpgroup.
#ifdef LF_AF3_DIFF_PDL
template<int N>
__global__ void __launch_bounds__(N == 3072 ? 384 : 128, 1)
shortProjectionK(const __grid_constant__ CtP p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  extern __shared__ __align__(1024) uint8_t sm[];
  if constexpr (N == 3072)
    f16CtPhase<3, 144, 5, false, 768>(sm, p, blockIdx.x * 192, blockIdx.y * 144);
  else
    f16CtPhase<1, 112, 8, false, 768>(sm, p, blockIdx.x * 64, blockIdx.y * 112);
#endif
}

template<int N>
inline void launchShortF16(const half* x, const half* w, half* out, int rows) {
  static_assert(N == 3072 || N == 768);
  constexpr int BM = N == 3072 ? 144 : 112, BW = N == 3072 ? 192 : 64;
  constexpr int stages = N == 3072 ? 5 : 8;
  constexpr int smem = stages * (BW + BM) * 128 + 128;
  static LF_TLS bool ready = false;
  if (!ready) {
    CK(cudaFuncSetAttribute(shortProjectionK<N>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    ready = true;
  }
  CtP p{};
  makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, w, 768, N, 1536, 64, BW);
  makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, x, 768, rows, 1536, 64, BM);
  makeMap2D(&p.tmOutTail, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, out, N, rows, N * 2, 64, BM);
  shortProjectionK<N><<<dim3(N / BW, (rows + BM - 1) / BM), 2 * BW, smem, STREAM>>>(p);
}
#endif

inline void runF16Qkv(const half* x, const half* wKMajor, half* out, int M) {
  if (M <= 128)       launchF16Ct<1,  64, 12, 1>(x, wKMajor, out, M, 3072, 768);
  else if (M <= 208)  launchF16Ct<1, 104,  9, 1>(x, wKMajor, out, M, 3072, 768);
  else if (M <= 272)  launchF16Ct<1, 136,  8, 1>(x, wKMajor, out, M, 3072, 768);
  else if (M <= 384)  launchF16Ct<2,  96,  7, 1>(x, wKMajor, out, M, 3072, 768);
  else if (M <= 512)  launchF16Ct<2, 128,  6, 1>(x, wKMajor, out, M, 3072, 768);
  else if (M <= 768)  launchF16Ct<2, 192,  5, 1>(x, wKMajor, out, M, 3072, 768);
#ifdef LF_AF3_DIFF_PDL
  else if (M > 864 && M <= 1008 && tri90::smCount() == 114) launchShortF16<3072>(x, wKMajor, out, M);
#endif
  else                launchF16Ct<2, 256,  4, 1>(x, wKMajor, out, M, 3072, 768);
}

// --- Stage 4: FP16 outProj (M x 768 @ 768 x 768^T -> f16[M, 768], ESMFold2 & AF3 --no-fp8) ---
inline bool useF16Out(int M, int K, int N) {
  return (stageMask() & 8) && K == 768 && N == 768 && ((M >= 160 && M <= 512) || (M > 768 && M <= 1536));
}
inline void runF16Out(const half* x, const half* wKMajor, half* out, int M) {
  if (M <= 512)       launchF16Ct<1,  64, 12, 1>(x, wKMajor, out, M, 768, 768);
#ifdef LF_AF3_DIFF_PDL
  else if (M > 896 && M <= 1008 && tri90::smCount() == 114) launchShortF16<768>(x, wKMajor, out, M);
#endif
  else if (M <= 1024) launchF16Ct<1, 128,  6, 1>(x, wKMajor, out, M, 768, 768);
  else                launchF16Ct<1, 192,  5, 1>(x, wKMajor, out, M, 768, 768);
}

#ifdef LF_AF3_DIFF_PDL
// Adapted from Neon d82acff5. A single grid gives Q/K half inputs and
// V/gate E4M3 inputs. Both write half, with the original 3072-column
// stride. At 1312 rows, 64 Q/K and 48 V/gate blocks share one wave.
struct QkvHybridP {
  CUtensorMap tmW16, tmX16, tmW8, tmX8, tmOut64, tmOutTail, tmOut32;
  const float *wSc, *xSc;
  int M, nQkBlocks;
};

__global__ void packColW8K(const half* __restrict__ wKM, uint8_t* __restrict__ w8, float* __restrict__ wSc, int N, int K) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  const int n = (int)blockIdx.x * 4 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (n >= N) return;
  const int pairs = K >> 1;
  const uint32_t* wp = reinterpret_cast<const uint32_t*>(wKM + (size_t)n * K);
  float wmax = 0.f;
  for (int i = lane; i < pairs; i += 32) {
    const float2 v = __half22float2(*reinterpret_cast<const __half2*>(wp + i));
    wmax = fmaxf(wmax, fmaxf(fabsf(v.x), fabsf(v.y)));
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) { wmax = fmaxf(wmax, __shfl_xor_sync(~0u, wmax, o)); }
  const float sc = (wmax > 1e-6f) ? (416.f / wmax) : 1.f;
  if (lane == 0) wSc[n] = 1.f / sc;
  uint16_t* op = reinterpret_cast<uint16_t*>(w8 + (size_t)n * K);
  for (int i = lane; i < pairs; i += 32) {
    const float2 v = __half22float2(*reinterpret_cast<const __half2*>(wp + i));
    uint16_t e;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(e) : "f"(v.y * sc), "f"(v.x * sc));
    op[i] = e;
  }
#endif
}

template <int BM_QK, int ST_QK, int BM_VG, int ST_VG>
__global__ void __launch_bounds__(384, 1)
qkvHybridK(const __grid_constant__ QkvHybridP p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  static_assert((BM_QK == 168 || BM_QK == 192) && (BM_VG == 192 || BM_VG == 224));
  extern __shared__ __align__(1024) uint8_t sm[];
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int bid = (int)blockIdx.x;

  if (bid < p.nQkBlocks) {
    constexpr int BW = 192, BM = BM_QK, BK = 64, ST = ST_QK, nch = 12;
    constexpr int WB = BW * BK * 2, XB = BM * BK * 2, SB = WB + XB, HBM = BM / 2;
    const int n0 = (bid & 7) * BW, m0 = (bid >> 3) * BM;
    uint8_t* sW = sm;
    uint8_t* sX = sm + ST * WB;
    uint64_t* bars = reinterpret_cast<uint64_t*>(sm + ST * SB);
    if (tid == 0) {
      asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tmX16), "l"(&p.tmW16));
#pragma unroll
      for (int s = 0; s < ST; ++s) { mbar_init(bars + s, 1); }
      fence_barrier_init();
#pragma unroll
      for (int s = 0; s < ST; ++s) {
        mbar_expect(bars + s, SB);
        tma_load_2d(sW + s * WB, &p.tmW16, bars + s, s * BK, n0);
      }
    }
    __syncthreads();
    diffpdl::depend();
    if (tid == 0) {
#pragma unroll
      for (int s = 0; s < ST; ++s) {
        tma_load_2d(sX + s * XB, &p.tmX16, bars + s, s * BK, m0);
      }
    }
    const uint32_t sW_u = smem_u32(sW) + (uint32_t)(wg * 64 * BK * 2), sX_u = smem_u32(sX);
    float acc[BM / 2];
    mbar_wait(bars + 0, 0);
    stepF16<BM, 0>(acc, sW_u, sX_u);
#pragma unroll
    for (int ch = 1; ch < nch; ++ch) {
      const int cur = ch % ST;
      mbar_wait(bars + cur, (ch / ST) & 1);
      stepF16<BM, 1>(acc, sW_u + (uint32_t)(cur * WB), sX_u + (uint32_t)(cur * XB));
      const int oldCh = ch - 1, nxtCh = oldCh + ST;
      if (nxtCh < nch) {
        wgmma_wait<1>();
        __syncthreads();
        if (tid == 0) {
          const int rslot = oldCh % ST;
          mbar_expect(bars + rslot, SB);
          tma_load_2d(sW + rslot * WB, &p.tmW16, bars + rslot, nxtCh * BK, n0);
          tma_load_2d(sX + rslot * XB, &p.tmX16, bars + rslot, nxtCh * BK, m0);
        }
      }
    }
    wgmma_wait<0>();
    __syncthreads();
    const int mtx = lane >> 3;
    const uint32_t gran = (uint32_t)(2 * wiw + (mtx & 1));
    uint8_t* sOutBase = sm + wg * (3 * 8192);
#pragma unroll
    for (int rb = 0; rb < 3; ++rb) {
      const int rOff = rb * 64, rLim = (BM - rOff) < 64 ? (BM - rOff) : 64, n16 = rLim >> 4;
      const uint32_t sO_u = smem_u32(sOutBase + rb * 8192);
#pragma unroll
      for (int c2 = 0; c2 < 4; ++c2) {
        if (c2 < n16) {
          const int g0 = (rOff >> 3) + 2 * c2;
          const int srow = 16 * c2 + 8 * (mtx >> 1) + (lane & 7);
          stsm_x4_t(sO_u + (uint32_t)srow * 128u + ((gran ^ (uint32_t)(srow & 7)) << 4),
                    pack_h2(acc[4 * g0], acc[4 * g0 + 1]), pack_h2(acc[4 * g0 + 2], acc[4 * g0 + 3]),
                    pack_h2(acc[4 * (g0 + 1)], acc[4 * (g0 + 1) + 1]), pack_h2(acc[4 * (g0 + 1) + 2], acc[4 * (g0 + 1) + 3]));
        }
      }
      if ((rLim & 15) == 8) {
        const int g0 = (rOff >> 3) + 2 * n16;
        const int srow = 16 * n16 + (lane & 7);
        stsm_x2_t(sO_u + (uint32_t)srow * 128u + ((gran ^ (uint32_t)(srow & 7)) << 4),
                  pack_h2(acc[4 * g0], acc[4 * g0 + 1]), pack_h2(acc[4 * g0 + 2], acc[4 * g0 + 3]));
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();
    if (wiw == 0 && lane == 0) {
      tma_store_2d(&p.tmOut64, sOutBase, n0 + wg * 64, m0);
      tma_store_2d(&p.tmOut64, sOutBase + 8192, n0 + wg * 64, m0 + 64);
      tma_store_2d(BM == 192 ? &p.tmOut64 : &p.tmOutTail, sOutBase + 16384, n0 + wg * 64, m0 + 128);
      asm volatile("cp.async.bulk.commit_group;\n cp.async.bulk.wait_group.read 0;\n" ::: "memory");
    }
    return;
  }

  constexpr int BW = 192, BM = BM_VG, BK = 128, ST = ST_VG, nch = 6;
  constexpr int WB = BW * BK, XB = BM * BK, SB = WB + XB, HBM = BM / 2;
  constexpr int NBLK = (BM + 63) / 64;
  const int vbid = bid - p.nQkBlocks;
  const int n0 = (vbid % 8) * BW, m0 = (vbid / 8) * BM;
  uint8_t* sW = sm;
  uint8_t* sX = sm + ST * WB;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + ST * SB);
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tmX8), "l"(&p.tmW8));
#pragma unroll
    for (int s = 0; s < ST; ++s) { mbar_init(bars + s, 1); }
    fence_barrier_init();
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      mbar_expect(bars + s, SB);
      tma_load_2d(sW + s * WB, &p.tmW8, bars + s, s * BK, n0);
    }
  }
  __syncthreads();
  diffpdl::depend();
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      if constexpr (BM <= 192) {
        tma_load_2d(sX + s * XB, &p.tmX8, bars + s, s * BK, m0);
      } else {
        tma_load_2d(sX + s * XB, &p.tmX8, bars + s, s * BK, m0);
        tma_load_2d(sX + s * XB + HBM * BK, &p.tmX8, bars + s, s * BK, m0 + HBM);
      }
    }
  }
  const uint32_t sW_u = smem_u32(sW) + (uint32_t)(wg * 64 * BK), sX_u = smem_u32(sX);
  float acc[BM / 2];
  mbar_wait(bars + 0, 0);
  stepFp8<BM, 0>(acc, sW_u, sX_u);
#pragma unroll
  for (int ch = 1; ch < nch; ++ch) {
    const int cur = ch % ST;
    mbar_wait(bars + cur, (ch / ST) & 1);
    stepFp8<BM, 1>(acc, sW_u + (uint32_t)(cur * WB), sX_u + (uint32_t)(cur * XB));
    const int oldCh = ch - 1, nxtCh = oldCh + ST;
    if (nxtCh < nch) {
      wgmma_wait<1>();
      __syncthreads();
      if (tid == 0) {
        const int rslot = oldCh % ST;
        mbar_expect(bars + rslot, SB);
        tma_load_2d(sW + rslot * WB, &p.tmW8, bars + rslot, nxtCh * BK, n0);
        if constexpr (BM <= 192) {
          tma_load_2d(sX + rslot * XB, &p.tmX8, bars + rslot, nxtCh * BK, m0);
        } else {
          tma_load_2d(sX + rslot * XB, &p.tmX8, bars + rslot, nxtCh * BK, m0);
          tma_load_2d(sX + rslot * XB + HBM * BK, &p.tmX8, bars + rslot, nxtCh * BK, m0 + HBM);
        }
      }
    }
  }
  wgmma_wait<0>();
  __syncthreads();
  const int mtx = lane >> 3, g = lane >> 2, q = lane & 3;
  const uint32_t gran = (uint32_t)(2 * wiw + (mtx & 1));
  const int nA = n0 + wg * 64 + wiw * 16 + g, nB = nA + 8;
  const float swA = __ldg(p.wSc + nA), swB = __ldg(p.wSc + nB);
  uint8_t* sOutBase = sm + wg * (NBLK * 8192);
#pragma unroll
  for (int rb = 0; rb < NBLK; ++rb) {
    const int rOff = rb * 64, rLim = (BM - rOff) < 64 ? (BM - rOff) : 64, n16 = rLim >> 4;
    const uint32_t sO_u = smem_u32(sOutBase + rb * 8192);
#pragma unroll
    for (int c2 = 0; c2 < 4; ++c2) {
      if (c2 < n16) {
        const int g0 = (rOff >> 3) + 2 * c2;
        const int mA0 = m0 + 8 * g0 + 2 * q, mA1 = mA0 + 8;
        const float2 sx0 = (mA0 < p.M) ? __ldg(reinterpret_cast<const float2*>(p.xSc + mA0)) : make_float2(0.f, 0.f);
        const float2 sx1 = (mA1 < p.M) ? __ldg(reinterpret_cast<const float2*>(p.xSc + mA1)) : make_float2(0.f, 0.f);
        const int srow = 16 * c2 + 8 * (mtx >> 1) + (lane & 7);
        stsm_x4_t(sO_u + (uint32_t)srow * 128u + ((gran ^ (uint32_t)(srow & 7)) << 4),
                  pack_h2(acc[4 * g0] * (swA * sx0.x), acc[4 * g0 + 1] * (swA * sx0.y)),
                  pack_h2(acc[4 * g0 + 2] * (swB * sx0.x), acc[4 * g0 + 3] * (swB * sx0.y)),
                  pack_h2(acc[4 * (g0 + 1)] * (swA * sx1.x), acc[4 * (g0 + 1) + 1] * (swA * sx1.y)),
                  pack_h2(acc[4 * (g0 + 1) + 2] * (swB * sx1.x), acc[4 * (g0 + 1) + 3] * (swB * sx1.y)));
      }
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  if (wiw == 0 && lane == 0) {
#pragma unroll
    for (int rb = 0; rb < NBLK; ++rb) {
      const int rOff = rb * 64, rLim = (BM - rOff) < 64 ? (BM - rOff) : 64;
      tma_store_2d(rLim == 64 ? &p.tmOut64 : &p.tmOut32, sOutBase + rb * 8192, 1536 + n0 + wg * 64, m0 + rOff);
    }
    asm volatile("cp.async.bulk.commit_group;\n cp.async.bulk.wait_group.read 0;\n" ::: "memory");
  }
#endif
}

template <int BM_QK, int ST_QK, int BM_VG, int ST_VG>
inline void launchQkvHybridT(const half* x16, const half* w16KM, const uint8_t* x8, const uint8_t* w8,
                             const float* xSc, const float* wSc, half* out, int M) {
  constexpr int NQ = 3072;
  constexpr int smemQk = ST_QK * (192 + BM_QK) * 128 + 256;
  constexpr int smemVg = ST_VG * (192 + BM_VG) * 128 + 256;
  constexpr int smem = (smemQk > smemVg) ? smemQk : smemVg;
  static LF_TLS bool attrSet = false;
  if (!attrSet) {
    CK(cudaFuncSetAttribute(qkvHybridK<BM_QK, ST_QK, BM_VG, ST_VG>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    attrSet = true;
  }
  const int nVg = NQ - 1536, nVgN = nVg / 192;
  const int nQkBlocks = 8 * ((M + BM_QK - 1) / BM_QK);
  const int nVgBlocks = nVgN * ((M + BM_VG - 1) / BM_VG);
  QkvHybridP p{};
  makeMap2D(&p.tmW16, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, w16KM, 768, 1536, 768 * 2, 64, 192,
            CU_TENSOR_MAP_SWIZZLE_128B);
  makeMap2D(&p.tmX16, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, x16, 768, M, 768 * 2, 64, BM_QK,
            CU_TENSOR_MAP_SWIZZLE_128B);
  makeMap2D(&p.tmW8, CU_TENSOR_MAP_DATA_TYPE_UINT8, w8, 768, nVg, 768, 128, 192,
            CU_TENSOR_MAP_SWIZZLE_128B);
  makeMap2D(&p.tmX8, CU_TENSOR_MAP_DATA_TYPE_UINT8, x8, 768, M, 768, 128, BM_VG <= 192 ? BM_VG : (BM_VG / 2),
            CU_TENSOR_MAP_SWIZZLE_128B);
  makeMap2D(&p.tmOut64, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, out, NQ, M, (size_t)NQ * 2, 64, 64);
  if constexpr (BM_QK == 168)
    makeMap2D(&p.tmOutTail, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, out, NQ, M, (size_t)NQ * 2, 64, 40);
  if constexpr (BM_VG == 224)
    makeMap2D(&p.tmOut32, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, out, NQ, M, (size_t)NQ * 2, 64, 32);
  p.wSc = wSc; p.xSc = xSc; p.M = M; p.nQkBlocks = nQkBlocks;
  diffpdl::launch(diffpdl::Projection, qkvHybridK<BM_QK, ST_QK, BM_VG, ST_VG>, dim3((unsigned)(nQkBlocks + nVgBlocks)), dim3(384), smem, p);
}

inline void launchQkvHybrid(const half* x16, const half* w16KM, const uint8_t* x8, const uint8_t* w8,
                            const float* xSc, const float* wSc, half* out, int M) {
  if (M <= 1344) launchQkvHybridT<168, 5, 224, 4>(x16, w16KM, x8, w8, xSc, wSc, out, M);
  else           launchQkvHybridT<192, 4, 192, 4>(x16, w16KM, x8, w8, xSc, wSc, out, M);
}

#endif
} // namespace dgemm90
