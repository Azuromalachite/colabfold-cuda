// Separate translation unit for Hopper 16-bit 128-pair fused outerProductMean (opmfused90.cuh).
#include "tu_common.cuh"
#include "opmfused90.cuh"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace opmFused90 {

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define OF90_DEVI static __device__ __forceinline__
OF90_DEVI uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
OF90_DEVI void barInit(uint64_t* b, int cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(b)), "r"(cnt) : "memory");
}
OF90_DEVI void barExpect(uint64_t* b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(su(b)), "r"(bytes) : "memory");
}
OF90_DEVI void barWait(uint64_t* b, uint32_t ph) {
  asm volatile("{\n.reg .pred p;\nL_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra L_%=;\n}\n"
               :: "r"(su(b)), "r"(ph) : "memory");
}
OF90_DEVI void barArrive(uint64_t* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(su(b)) : "memory");
}
OF90_DEVI void tma2d(uint32_t dst, const CUtensorMap* m, uint64_t* b, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(su(b)), "r"(c0), "r"(c1) : "memory");
}
OF90_DEVI uint64_t desc128(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
OF90_DEVI void cpAsync16(void* dst, const void* src, bool pred) {
  uint32_t a = su(dst);
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %2, 0;\n@p cp.async.cg.shared.global [%0], [%1], 16;\n@!p st.shared.v4.u32 [%0], {0,0,0,0};\n}\n"
               :: "r"(a), "l"(src), "r"((int)pred) : "memory");
}
OF90_DEVI void cpCommit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> OF90_DEVI void cpWait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
OF90_DEVI void ldsm4(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(su(p)));
}
OF90_DEVI void ldsm4t(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(su(p)));
}
OF90_DEVI void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
OF90_DEVI void fence64(float* o) {
  asm volatile("" : "+f"(o[0]),"+f"(o[1]),"+f"(o[2]),"+f"(o[3]),"+f"(o[4]),"+f"(o[5]),"+f"(o[6]),"+f"(o[7]),
                    "+f"(o[8]),"+f"(o[9]),"+f"(o[10]),"+f"(o[11]),"+f"(o[12]),"+f"(o[13]),"+f"(o[14]),"+f"(o[15]),
                    "+f"(o[16]),"+f"(o[17]),"+f"(o[18]),"+f"(o[19]),"+f"(o[20]),"+f"(o[21]),"+f"(o[22]),"+f"(o[23]),
                    "+f"(o[24]),"+f"(o[25]),"+f"(o[26]),"+f"(o[27]),"+f"(o[28]),"+f"(o[29]),"+f"(o[30]),"+f"(o[31]),
                    "+f"(o[32]),"+f"(o[33]),"+f"(o[34]),"+f"(o[35]),"+f"(o[36]),"+f"(o[37]),"+f"(o[38]),"+f"(o[39]),
                    "+f"(o[40]),"+f"(o[41]),"+f"(o[42]),"+f"(o[43]),"+f"(o[44]),"+f"(o[45]),"+f"(o[46]),"+f"(o[47]),
                    "+f"(o[48]),"+f"(o[49]),"+f"(o[50]),"+f"(o[51]),"+f"(o[52]),"+f"(o[53]),"+f"(o[54]),"+f"(o[55]),
                    "+f"(o[56]),"+f"(o[57]),"+f"(o[58]),"+f"(o[59]),"+f"(o[60]),"+f"(o[61]),"+f"(o[62]),"+f"(o[63]));
}
template <int SD>
OF90_DEVI void mmaSS128(float* o, uint64_t a, uint64_t b) {
  if constexpr (SD == 0) {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 0, 1, 1, 0, 0;\n"
      : "=f"(o[0]),"=f"(o[1]),"=f"(o[2]),"=f"(o[3]),"=f"(o[4]),"=f"(o[5]),"=f"(o[6]),"=f"(o[7]),
        "=f"(o[8]),"=f"(o[9]),"=f"(o[10]),"=f"(o[11]),"=f"(o[12]),"=f"(o[13]),"=f"(o[14]),"=f"(o[15]),
        "=f"(o[16]),"=f"(o[17]),"=f"(o[18]),"=f"(o[19]),"=f"(o[20]),"=f"(o[21]),"=f"(o[22]),"=f"(o[23]),
        "=f"(o[24]),"=f"(o[25]),"=f"(o[26]),"=f"(o[27]),"=f"(o[28]),"=f"(o[29]),"=f"(o[30]),"=f"(o[31]),
        "=f"(o[32]),"=f"(o[33]),"=f"(o[34]),"=f"(o[35]),"=f"(o[36]),"=f"(o[37]),"=f"(o[38]),"=f"(o[39]),
        "=f"(o[40]),"=f"(o[41]),"=f"(o[42]),"=f"(o[43]),"=f"(o[44]),"=f"(o[45]),"=f"(o[46]),"=f"(o[47]),
        "=f"(o[48]),"=f"(o[49]),"=f"(o[50]),"=f"(o[51]),"=f"(o[52]),"=f"(o[53]),"=f"(o[54]),"=f"(o[55]),
        "=f"(o[56]),"=f"(o[57]),"=f"(o[58]),"=f"(o[59]),"=f"(o[60]),"=f"(o[61]),"=f"(o[62]),"=f"(o[63])
      : "l"(a), "l"(b));
  } else {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n"
      : "+f"(o[0]),"+f"(o[1]),"+f"(o[2]),"+f"(o[3]),"+f"(o[4]),"+f"(o[5]),"+f"(o[6]),"+f"(o[7]),
        "+f"(o[8]),"+f"(o[9]),"+f"(o[10]),"+f"(o[11]),"+f"(o[12]),"+f"(o[13]),"+f"(o[14]),"+f"(o[15]),
        "+f"(o[16]),"+f"(o[17]),"+f"(o[18]),"+f"(o[19]),"+f"(o[20]),"+f"(o[21]),"+f"(o[22]),"+f"(o[23]),
        "+f"(o[24]),"+f"(o[25]),"+f"(o[26]),"+f"(o[27]),"+f"(o[28]),"+f"(o[29]),"+f"(o[30]),"+f"(o[31]),
        "+f"(o[32]),"+f"(o[33]),"+f"(o[34]),"+f"(o[35]),"+f"(o[36]),"+f"(o[37]),"+f"(o[38]),"+f"(o[39]),
        "+f"(o[40]),"+f"(o[41]),"+f"(o[42]),"+f"(o[43]),"+f"(o[44]),"+f"(o[45]),"+f"(o[46]),"+f"(o[47]),
        "+f"(o[48]),"+f"(o[49]),"+f"(o[50]),"+f"(o[51]),"+f"(o[52]),"+f"(o[53]),"+f"(o[54]),"+f"(o[55]),
        "+f"(o[56]),"+f"(o[57]),"+f"(o[58]),"+f"(o[59]),"+f"(o[60]),"+f"(o[61]),"+f"(o[62]),"+f"(o[63])
      : "l"(a), "l"(b));
  }
}
template <int SD>
OF90_DEVI void mmaSS128E8(float* o, uint64_t a, uint64_t b) {
  if constexpr (SD == 0) {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 0, 1, 1;\n"
      : "=f"(o[0]),"=f"(o[1]),"=f"(o[2]),"=f"(o[3]),"=f"(o[4]),"=f"(o[5]),"=f"(o[6]),"=f"(o[7]),
        "=f"(o[8]),"=f"(o[9]),"=f"(o[10]),"=f"(o[11]),"=f"(o[12]),"=f"(o[13]),"=f"(o[14]),"=f"(o[15]),
        "=f"(o[16]),"=f"(o[17]),"=f"(o[18]),"=f"(o[19]),"=f"(o[20]),"=f"(o[21]),"=f"(o[22]),"=f"(o[23]),
        "=f"(o[24]),"=f"(o[25]),"=f"(o[26]),"=f"(o[27]),"=f"(o[28]),"=f"(o[29]),"=f"(o[30]),"=f"(o[31]),
        "=f"(o[32]),"=f"(o[33]),"=f"(o[34]),"=f"(o[35]),"=f"(o[36]),"=f"(o[37]),"=f"(o[38]),"=f"(o[39]),
        "=f"(o[40]),"=f"(o[41]),"=f"(o[42]),"=f"(o[43]),"=f"(o[44]),"=f"(o[45]),"=f"(o[46]),"=f"(o[47]),
        "=f"(o[48]),"=f"(o[49]),"=f"(o[50]),"=f"(o[51]),"=f"(o[52]),"=f"(o[53]),"=f"(o[54]),"=f"(o[55]),
        "=f"(o[56]),"=f"(o[57]),"=f"(o[58]),"=f"(o[59]),"=f"(o[60]),"=f"(o[61]),"=f"(o[62]),"=f"(o[63])
      : "l"(a), "l"(b));
  } else {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1;\n"
      : "+f"(o[0]),"+f"(o[1]),"+f"(o[2]),"+f"(o[3]),"+f"(o[4]),"+f"(o[5]),"+f"(o[6]),"+f"(o[7]),
        "+f"(o[8]),"+f"(o[9]),"+f"(o[10]),"+f"(o[11]),"+f"(o[12]),"+f"(o[13]),"+f"(o[14]),"+f"(o[15]),
        "+f"(o[16]),"+f"(o[17]),"+f"(o[18]),"+f"(o[19]),"+f"(o[20]),"+f"(o[21]),"+f"(o[22]),"+f"(o[23]),
        "+f"(o[24]),"+f"(o[25]),"+f"(o[26]),"+f"(o[27]),"+f"(o[28]),"+f"(o[29]),"+f"(o[30]),"+f"(o[31]),
        "+f"(o[32]),"+f"(o[33]),"+f"(o[34]),"+f"(o[35]),"+f"(o[36]),"+f"(o[37]),"+f"(o[38]),"+f"(o[39]),
        "+f"(o[40]),"+f"(o[41]),"+f"(o[42]),"+f"(o[43]),"+f"(o[44]),"+f"(o[45]),"+f"(o[46]),"+f"(o[47]),
        "+f"(o[48]),"+f"(o[49]),"+f"(o[50]),"+f"(o[51]),"+f"(o[52]),"+f"(o[53]),"+f"(o[54]),"+f"(o[55]),
        "+f"(o[56]),"+f"(o[57]),"+f"(o[58]),"+f"(o[59]),"+f"(o[60]),"+f"(o[61]),"+f"(o[62]),"+f"(o[63])
      : "l"(a), "l"(b));
  }
}
template <int SD>
OF90_DEVI void mmaSS256(float* o0, float* o1, uint64_t a, uint64_t b) {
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
      : "=f"(o0[0]),"=f"(o0[1]),"=f"(o0[2]),"=f"(o0[3]),"=f"(o0[4]),"=f"(o0[5]),"=f"(o0[6]),"=f"(o0[7]),
        "=f"(o0[8]),"=f"(o0[9]),"=f"(o0[10]),"=f"(o0[11]),"=f"(o0[12]),"=f"(o0[13]),"=f"(o0[14]),"=f"(o0[15]),
        "=f"(o0[16]),"=f"(o0[17]),"=f"(o0[18]),"=f"(o0[19]),"=f"(o0[20]),"=f"(o0[21]),"=f"(o0[22]),"=f"(o0[23]),
        "=f"(o0[24]),"=f"(o0[25]),"=f"(o0[26]),"=f"(o0[27]),"=f"(o0[28]),"=f"(o0[29]),"=f"(o0[30]),"=f"(o0[31]),
        "=f"(o0[32]),"=f"(o0[33]),"=f"(o0[34]),"=f"(o0[35]),"=f"(o0[36]),"=f"(o0[37]),"=f"(o0[38]),"=f"(o0[39]),
        "=f"(o0[40]),"=f"(o0[41]),"=f"(o0[42]),"=f"(o0[43]),"=f"(o0[44]),"=f"(o0[45]),"=f"(o0[46]),"=f"(o0[47]),
        "=f"(o0[48]),"=f"(o0[49]),"=f"(o0[50]),"=f"(o0[51]),"=f"(o0[52]),"=f"(o0[53]),"=f"(o0[54]),"=f"(o0[55]),
        "=f"(o0[56]),"=f"(o0[57]),"=f"(o0[58]),"=f"(o0[59]),"=f"(o0[60]),"=f"(o0[61]),"=f"(o0[62]),"=f"(o0[63]),
        "=f"(o1[0]),"=f"(o1[1]),"=f"(o1[2]),"=f"(o1[3]),"=f"(o1[4]),"=f"(o1[5]),"=f"(o1[6]),"=f"(o1[7]),
        "=f"(o1[8]),"=f"(o1[9]),"=f"(o1[10]),"=f"(o1[11]),"=f"(o1[12]),"=f"(o1[13]),"=f"(o1[14]),"=f"(o1[15]),
        "=f"(o1[16]),"=f"(o1[17]),"=f"(o1[18]),"=f"(o1[19]),"=f"(o1[20]),"=f"(o1[21]),"=f"(o1[22]),"=f"(o1[23]),
        "=f"(o1[24]),"=f"(o1[25]),"=f"(o1[26]),"=f"(o1[27]),"=f"(o1[28]),"=f"(o1[29]),"=f"(o1[30]),"=f"(o1[31]),
        "=f"(o1[32]),"=f"(o1[33]),"=f"(o1[34]),"=f"(o1[35]),"=f"(o1[36]),"=f"(o1[37]),"=f"(o1[38]),"=f"(o1[39]),
        "=f"(o1[40]),"=f"(o1[41]),"=f"(o1[42]),"=f"(o1[43]),"=f"(o1[44]),"=f"(o1[45]),"=f"(o1[46]),"=f"(o1[47]),
        "=f"(o1[48]),"=f"(o1[49]),"=f"(o1[50]),"=f"(o1[51]),"=f"(o1[52]),"=f"(o1[53]),"=f"(o1[54]),"=f"(o1[55]),
        "=f"(o1[56]),"=f"(o1[57]),"=f"(o1[58]),"=f"(o1[59]),"=f"(o1[60]),"=f"(o1[61]),"=f"(o1[62]),"=f"(o1[63])
      : "l"(a), "l"(b));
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
      : "+f"(o0[0]),"+f"(o0[1]),"+f"(o0[2]),"+f"(o0[3]),"+f"(o0[4]),"+f"(o0[5]),"+f"(o0[6]),"+f"(o0[7]),
        "+f"(o0[8]),"+f"(o0[9]),"+f"(o0[10]),"+f"(o0[11]),"+f"(o0[12]),"+f"(o0[13]),"+f"(o0[14]),"+f"(o0[15]),
        "+f"(o0[16]),"+f"(o0[17]),"+f"(o0[18]),"+f"(o0[19]),"+f"(o0[20]),"+f"(o0[21]),"+f"(o0[22]),"+f"(o0[23]),
        "+f"(o0[24]),"+f"(o0[25]),"+f"(o0[26]),"+f"(o0[27]),"+f"(o0[28]),"+f"(o0[29]),"+f"(o0[30]),"+f"(o0[31]),
        "+f"(o0[32]),"+f"(o0[33]),"+f"(o0[34]),"+f"(o0[35]),"+f"(o0[36]),"+f"(o0[37]),"+f"(o0[38]),"+f"(o0[39]),
        "+f"(o0[40]),"+f"(o0[41]),"+f"(o0[42]),"+f"(o0[43]),"+f"(o0[44]),"+f"(o0[45]),"+f"(o0[46]),"+f"(o0[47]),
        "+f"(o0[48]),"+f"(o0[49]),"+f"(o0[50]),"+f"(o0[51]),"+f"(o0[52]),"+f"(o0[53]),"+f"(o0[54]),"+f"(o0[55]),
        "+f"(o0[56]),"+f"(o0[57]),"+f"(o0[58]),"+f"(o0[59]),"+f"(o0[60]),"+f"(o0[61]),"+f"(o0[62]),"+f"(o0[63]),
        "+f"(o1[0]),"+f"(o1[1]),"+f"(o1[2]),"+f"(o1[3]),"+f"(o1[4]),"+f"(o1[5]),"+f"(o1[6]),"+f"(o1[7]),
        "+f"(o1[8]),"+f"(o1[9]),"+f"(o1[10]),"+f"(o1[11]),"+f"(o1[12]),"+f"(o1[13]),"+f"(o1[14]),"+f"(o1[15]),
        "+f"(o1[16]),"+f"(o1[17]),"+f"(o1[18]),"+f"(o1[19]),"+f"(o1[20]),"+f"(o1[21]),"+f"(o1[22]),"+f"(o1[23]),
        "+f"(o1[24]),"+f"(o1[25]),"+f"(o1[26]),"+f"(o1[27]),"+f"(o1[28]),"+f"(o1[29]),"+f"(o1[30]),"+f"(o1[31]),
        "+f"(o1[32]),"+f"(o1[33]),"+f"(o1[34]),"+f"(o1[35]),"+f"(o1[36]),"+f"(o1[37]),"+f"(o1[38]),"+f"(o1[39]),
        "+f"(o1[40]),"+f"(o1[41]),"+f"(o1[42]),"+f"(o1[43]),"+f"(o1[44]),"+f"(o1[45]),"+f"(o1[46]),"+f"(o1[47]),
        "+f"(o1[48]),"+f"(o1[49]),"+f"(o1[50]),"+f"(o1[51]),"+f"(o1[52]),"+f"(o1[53]),"+f"(o1[54]),"+f"(o1[55]),
        "+f"(o1[56]),"+f"(o1[57]),"+f"(o1[58]),"+f"(o1[59]),"+f"(o1[60]),"+f"(o1[61]),"+f"(o1[62]),"+f"(o1[63])
      : "l"(a), "l"(b));
  }
}
template <int SD>
OF90_DEVI void mmaSS256E8(float* o0, float* o1, uint64_t a, uint64_t b) {
  if constexpr (SD == 0) {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n256k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
      "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
      "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
      "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,"
      "%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, 0, 1, 1;\n"
      : "=f"(o0[0]),"=f"(o0[1]),"=f"(o0[2]),"=f"(o0[3]),"=f"(o0[4]),"=f"(o0[5]),"=f"(o0[6]),"=f"(o0[7]),
        "=f"(o0[8]),"=f"(o0[9]),"=f"(o0[10]),"=f"(o0[11]),"=f"(o0[12]),"=f"(o0[13]),"=f"(o0[14]),"=f"(o0[15]),
        "=f"(o0[16]),"=f"(o0[17]),"=f"(o0[18]),"=f"(o0[19]),"=f"(o0[20]),"=f"(o0[21]),"=f"(o0[22]),"=f"(o0[23]),
        "=f"(o0[24]),"=f"(o0[25]),"=f"(o0[26]),"=f"(o0[27]),"=f"(o0[28]),"=f"(o0[29]),"=f"(o0[30]),"=f"(o0[31]),
        "=f"(o0[32]),"=f"(o0[33]),"=f"(o0[34]),"=f"(o0[35]),"=f"(o0[36]),"=f"(o0[37]),"=f"(o0[38]),"=f"(o0[39]),
        "=f"(o0[40]),"=f"(o0[41]),"=f"(o0[42]),"=f"(o0[43]),"=f"(o0[44]),"=f"(o0[45]),"=f"(o0[46]),"=f"(o0[47]),
        "=f"(o0[48]),"=f"(o0[49]),"=f"(o0[50]),"=f"(o0[51]),"=f"(o0[52]),"=f"(o0[53]),"=f"(o0[54]),"=f"(o0[55]),
        "=f"(o0[56]),"=f"(o0[57]),"=f"(o0[58]),"=f"(o0[59]),"=f"(o0[60]),"=f"(o0[61]),"=f"(o0[62]),"=f"(o0[63]),
        "=f"(o1[0]),"=f"(o1[1]),"=f"(o1[2]),"=f"(o1[3]),"=f"(o1[4]),"=f"(o1[5]),"=f"(o1[6]),"=f"(o1[7]),
        "=f"(o1[8]),"=f"(o1[9]),"=f"(o1[10]),"=f"(o1[11]),"=f"(o1[12]),"=f"(o1[13]),"=f"(o1[14]),"=f"(o1[15]),
        "=f"(o1[16]),"=f"(o1[17]),"=f"(o1[18]),"=f"(o1[19]),"=f"(o1[20]),"=f"(o1[21]),"=f"(o1[22]),"=f"(o1[23]),
        "=f"(o1[24]),"=f"(o1[25]),"=f"(o1[26]),"=f"(o1[27]),"=f"(o1[28]),"=f"(o1[29]),"=f"(o1[30]),"=f"(o1[31]),
        "=f"(o1[32]),"=f"(o1[33]),"=f"(o1[34]),"=f"(o1[35]),"=f"(o1[36]),"=f"(o1[37]),"=f"(o1[38]),"=f"(o1[39]),
        "=f"(o1[40]),"=f"(o1[41]),"=f"(o1[42]),"=f"(o1[43]),"=f"(o1[44]),"=f"(o1[45]),"=f"(o1[46]),"=f"(o1[47]),
        "=f"(o1[48]),"=f"(o1[49]),"=f"(o1[50]),"=f"(o1[51]),"=f"(o1[52]),"=f"(o1[53]),"=f"(o1[54]),"=f"(o1[55]),
        "=f"(o1[56]),"=f"(o1[57]),"=f"(o1[58]),"=f"(o1[59]),"=f"(o1[60]),"=f"(o1[61]),"=f"(o1[62]),"=f"(o1[63])
      : "l"(a), "l"(b));
  } else {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n256k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
      "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
      "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
      "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,"
      "%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, 1, 1, 1;\n"
      : "+f"(o0[0]),"+f"(o0[1]),"+f"(o0[2]),"+f"(o0[3]),"+f"(o0[4]),"+f"(o0[5]),"+f"(o0[6]),"+f"(o0[7]),
        "+f"(o0[8]),"+f"(o0[9]),"+f"(o0[10]),"+f"(o0[11]),"+f"(o0[12]),"+f"(o0[13]),"+f"(o0[14]),"+f"(o0[15]),
        "+f"(o0[16]),"+f"(o0[17]),"+f"(o0[18]),"+f"(o0[19]),"+f"(o0[20]),"+f"(o0[21]),"+f"(o0[22]),"+f"(o0[23]),
        "+f"(o0[24]),"+f"(o0[25]),"+f"(o0[26]),"+f"(o0[27]),"+f"(o0[28]),"+f"(o0[29]),"+f"(o0[30]),"+f"(o0[31]),
        "+f"(o0[32]),"+f"(o0[33]),"+f"(o0[34]),"+f"(o0[35]),"+f"(o0[36]),"+f"(o0[37]),"+f"(o0[38]),"+f"(o0[39]),
        "+f"(o0[40]),"+f"(o0[41]),"+f"(o0[42]),"+f"(o0[43]),"+f"(o0[44]),"+f"(o0[45]),"+f"(o0[46]),"+f"(o0[47]),
        "+f"(o0[48]),"+f"(o0[49]),"+f"(o0[50]),"+f"(o0[51]),"+f"(o0[52]),"+f"(o0[53]),"+f"(o0[54]),"+f"(o0[55]),
        "+f"(o0[56]),"+f"(o0[57]),"+f"(o0[58]),"+f"(o0[59]),"+f"(o0[60]),"+f"(o0[61]),"+f"(o0[62]),"+f"(o0[63]),
        "+f"(o1[0]),"+f"(o1[1]),"+f"(o1[2]),"+f"(o1[3]),"+f"(o1[4]),"+f"(o1[5]),"+f"(o1[6]),"+f"(o1[7]),
        "+f"(o1[8]),"+f"(o1[9]),"+f"(o1[10]),"+f"(o1[11]),"+f"(o1[12]),"+f"(o1[13]),"+f"(o1[14]),"+f"(o1[15]),
        "+f"(o1[16]),"+f"(o1[17]),"+f"(o1[18]),"+f"(o1[19]),"+f"(o1[20]),"+f"(o1[21]),"+f"(o1[22]),"+f"(o1[23]),
        "+f"(o1[24]),"+f"(o1[25]),"+f"(o1[26]),"+f"(o1[27]),"+f"(o1[28]),"+f"(o1[29]),"+f"(o1[30]),"+f"(o1[31]),
        "+f"(o1[32]),"+f"(o1[33]),"+f"(o1[34]),"+f"(o1[35]),"+f"(o1[36]),"+f"(o1[37]),"+f"(o1[38]),"+f"(o1[39]),
        "+f"(o1[40]),"+f"(o1[41]),"+f"(o1[42]),"+f"(o1[43]),"+f"(o1[44]),"+f"(o1[45]),"+f"(o1[46]),"+f"(o1[47]),
        "+f"(o1[48]),"+f"(o1[49]),"+f"(o1[50]),"+f"(o1[51]),"+f"(o1[52]),"+f"(o1[53]),"+f"(o1[54]),"+f"(o1[55]),
        "+f"(o1[56]),"+f"(o1[57]),"+f"(o1[58]),"+f"(o1[59]),"+f"(o1[60]),"+f"(o1[61]),"+f"(o1[62]),"+f"(o1[63])
      : "l"(a), "l"(b));
  }
}
OF90_DEVI void fence64u(uint32_t* o) {
  asm volatile("" : "+r"(o[0]),"+r"(o[1]),"+r"(o[2]),"+r"(o[3]),"+r"(o[4]),"+r"(o[5]),"+r"(o[6]),"+r"(o[7]),
                    "+r"(o[8]),"+r"(o[9]),"+r"(o[10]),"+r"(o[11]),"+r"(o[12]),"+r"(o[13]),"+r"(o[14]),"+r"(o[15]),
                    "+r"(o[16]),"+r"(o[17]),"+r"(o[18]),"+r"(o[19]),"+r"(o[20]),"+r"(o[21]),"+r"(o[22]),"+r"(o[23]),
                    "+r"(o[24]),"+r"(o[25]),"+r"(o[26]),"+r"(o[27]),"+r"(o[28]),"+r"(o[29]),"+r"(o[30]),"+r"(o[31]),
                    "+r"(o[32]),"+r"(o[33]),"+r"(o[34]),"+r"(o[35]),"+r"(o[36]),"+r"(o[37]),"+r"(o[38]),"+r"(o[39]),
                    "+r"(o[40]),"+r"(o[41]),"+r"(o[42]),"+r"(o[43]),"+r"(o[44]),"+r"(o[45]),"+r"(o[46]),"+r"(o[47]),
                    "+r"(o[48]),"+r"(o[49]),"+r"(o[50]),"+r"(o[51]),"+r"(o[52]),"+r"(o[53]),"+r"(o[54]),"+r"(o[55]),
                    "+r"(o[56]),"+r"(o[57]),"+r"(o[58]),"+r"(o[59]),"+r"(o[60]),"+r"(o[61]),"+r"(o[62]),"+r"(o[63]));
}
template <int SD>
OF90_DEVI void mmaSS256_f16(uint32_t (&d)[64], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n256k16.f16.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, %66, 1, 1, 0, 0;\n"
    : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
      "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
      "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),
      "+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31]),
      "+r"(d[32]),"+r"(d[33]),"+r"(d[34]),"+r"(d[35]),"+r"(d[36]),"+r"(d[37]),"+r"(d[38]),"+r"(d[39]),
      "+r"(d[40]),"+r"(d[41]),"+r"(d[42]),"+r"(d[43]),"+r"(d[44]),"+r"(d[45]),"+r"(d[46]),"+r"(d[47]),
      "+r"(d[48]),"+r"(d[49]),"+r"(d[50]),"+r"(d[51]),"+r"(d[52]),"+r"(d[53]),"+r"(d[54]),"+r"(d[55]),
      "+r"(d[56]),"+r"(d[57]),"+r"(d[58]),"+r"(d[59]),"+r"(d[60]),"+r"(d[61]),"+r"(d[62]),"+r"(d[63])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD>
OF90_DEVI void mmaSS256E8_f16(uint32_t (&d)[64], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n256k32.f16.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 0, 1, 1;\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),
        "=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15]),
        "=r"(d[16]),"=r"(d[17]),"=r"(d[18]),"=r"(d[19]),"=r"(d[20]),"=r"(d[21]),"=r"(d[22]),"=r"(d[23]),
        "=r"(d[24]),"=r"(d[25]),"=r"(d[26]),"=r"(d[27]),"=r"(d[28]),"=r"(d[29]),"=r"(d[30]),"=r"(d[31]),
        "=r"(d[32]),"=r"(d[33]),"=r"(d[34]),"=r"(d[35]),"=r"(d[36]),"=r"(d[37]),"=r"(d[38]),"=r"(d[39]),
        "=r"(d[40]),"=r"(d[41]),"=r"(d[42]),"=r"(d[43]),"=r"(d[44]),"=r"(d[45]),"=r"(d[46]),"=r"(d[47]),
        "=r"(d[48]),"=r"(d[49]),"=r"(d[50]),"=r"(d[51]),"=r"(d[52]),"=r"(d[53]),"=r"(d[54]),"=r"(d[55]),
        "=r"(d[56]),"=r"(d[57]),"=r"(d[58]),"=r"(d[59]),"=r"(d[60]),"=r"(d[61]),"=r"(d[62]),"=r"(d[63])
      : "l"(da), "l"(db));
  } else {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n256k32.f16.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1;\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
        "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
        "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),
        "+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31]),
        "+r"(d[32]),"+r"(d[33]),"+r"(d[34]),"+r"(d[35]),"+r"(d[36]),"+r"(d[37]),"+r"(d[38]),"+r"(d[39]),
        "+r"(d[40]),"+r"(d[41]),"+r"(d[42]),"+r"(d[43]),"+r"(d[44]),"+r"(d[45]),"+r"(d[46]),"+r"(d[47]),
        "+r"(d[48]),"+r"(d[49]),"+r"(d[50]),"+r"(d[51]),"+r"(d[52]),"+r"(d[53]),"+r"(d[54]),"+r"(d[55]),
        "+r"(d[56]),"+r"(d[57]),"+r"(d[58]),"+r"(d[59]),"+r"(d[60]),"+r"(d[61]),"+r"(d[62]),"+r"(d[63])
      : "l"(da), "l"(db));
  }
}
OF90_DEVI void decodeTile2D(int tile, int nI, int nJ, int& ib, int& jb) {
  constexpr int G = 8;
  const int grpTiles = G * nJ;
  const int grp = tile / grpTiles;
  const int i0 = grp * G;
  const int gH = min(G, nI - i0);
  const int loc = tile - grp * grpTiles;
  const int jCol = loc / gH;
  const int iLoc = loc - jCol * gH;
  ib = i0 + iLoc;
  jb = (grp & 1) ? (nJ - 1 - jCol) : jCol;
}
#endif

// Tiled FP16 transposed OPM front-end: 1 CTA = 1 iBlk (BT=8 adjacent tokens) x RS=64 MSA rows.
// Writes Lt16[(iBlk*4+cb)*64 + cl*8 + iLo][Sp] and Rt16[tok*32 + e][Sp] directly with 128B full-line stores,
// zero-filling padded tokens >= n and padded MSA rows >= S. Supports LN_GIVEN and DUAL (lnAttOut).
template <int CM8, bool LN_GIVEN, bool DUAL = false>
constexpr size_t SMEM_IN16 =
    (size_t)CM8 * (2 * 32 * 2 + 16)
  + (size_t)(LN_GIVEN ? 2 : 1) * 64 * (CM8 * 2 + 16)
  + (size_t)2 * 32 * (64 + 8) * 2
  + (size_t)64 * 8 * sizeof(float)
  + (LN_GIVEN ? 0 : (size_t)(DUAL ? 4 : 2) * CM8 * sizeof(float));

template <int CM8, bool LN_GIVEN, bool DUAL = false, bool E8 = false, bool MID5 = false>
__global__ void __launch_bounds__(128, CM8 <= 64 ? 4 : 2)
inK16Tiled(const float* __restrict__ msa, const half* __restrict__ lnIn,
           const float* __restrict__ lnS, const float* __restrict__ lnO,
           const half* __restrict__ wl, const half* __restrict__ wr, const float* __restrict__ mask,
           void* __restrict__ LtOut, void* __restrict__ RtOut,
           int S, int Sp, int n,
           half* __restrict__ lnAtt, const float* __restrict__ lnS1, const float* __restrict__ lnO1,
           float scaleL = 1.f, float scaleR = 1.f) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BT = 8, R = 64, O = 32, NC = 64, LDA8 = CM8 * 2 + 16, LDB = NC * 2 + 16, TSTR = R + 8, TSTR8 = R + 16;
  constexpr int NST = LN_GIVEN ? 2 : 1;
  half* __restrict__ Lt16 = reinterpret_cast<half*>(LtOut);
  half* __restrict__ Rt16 = reinterpret_cast<half*>(RtOut);
  uint8_t* __restrict__ Lt8 = reinterpret_cast<uint8_t*>(LtOut);
  uint8_t* __restrict__ Rt8 = reinterpret_cast<uint8_t*>(RtOut);
  const int iBlk = (int)blockIdx.x, tok0 = iBlk * BT, s0 = (int)blockIdx.y * R;
  extern __shared__ __align__(16) unsigned char sm[];
  unsigned char* Bs = sm;
  unsigned char* As = Bs + (size_t)CM8 * LDB;
  half* sT = reinterpret_cast<half*>(As + (size_t)NST * R * LDA8);
  uint8_t* sT8 = reinterpret_cast<uint8_t*>(sT);
  float* sMask = reinterpret_cast<float*>(sT + (size_t)2 * O * TSTR);
  float* sLnS = sMask + R * BT;
  float* sLnO = sLnS + CM8;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  const int sa = warp * 16 + g, sb_row = sa + 8;
  const int colBase = tid >> 3, seg = (tid & 7) * 8; // 16 cols x 8 halfs (16B) = 64 halfs = 128B full cache line!

#pragma unroll
  for (int p = tid; p < CM8 * NC / 8; p += 128) {
    const int k = p / (NC / 8), q = p % (NC / 8);
    cpAsync16(Bs + k * LDB + q * 16, (q < O / 8 ? wl : wr) + (size_t)k * O + (q & (O / 8 - 1)) * 8, true);
  }
  if constexpr (!LN_GIVEN) {
    if (tid < CM8) { sLnS[tid] = lnS[tid]; sLnO[tid] = lnO[tid]; }
    if constexpr (DUAL) {
      if (tid < CM8) { sLnO[CM8 + tid] = lnS1[tid]; sLnO[2 * CM8 + tid] = lnO1[tid]; }
    }
  }
  PDL_WAIT();
  auto loadAs = [&](unsigned char* dstAs, int t) {
    const int tok = tok0 + t;
    const bool tokOk = tok < n;
#pragma unroll
    for (int p = tid; p < R * (CM8 / 8); p += 128) {
      const int lr = p / (CM8 / 8), q = p % (CM8 / 8);
      const int s = s0 + lr;
      const bool ok = tokOk && (s < S);
      const size_t r = (size_t)(ok ? s : 0) * n + (tokOk ? tok : 0);
      cpAsync16(dstAs + lr * LDA8 + q * 16, lnIn + r * CM8 + q * 8, ok);
    }
  };
  if constexpr (LN_GIVEN) {
    loadAs(As, 0);
    cpCommit();
  } else {
    cpCommit();
  }
#pragma unroll
  for (int r0 = 0; r0 < R; r0 += 16) {
    const int r = r0 + (tid >> 3), t = tid & 7;
    const int s = s0 + r, tok = tok0 + t;
    sMask[r * BT + t] = (s < S && tok < n) ? __ldg(mask + (size_t)s * n + tok) : 0.f;
  }
  if constexpr (!LN_GIVEN) {
    cpWait<0>();
    __syncthreads();
  }

  float4 xpre[8];
  auto prefetchX = [&](int t2) {
    if constexpr (!LN_GIVEN) {
      const int tk = tok0 + t2, sbase = s0 + (tid >> 4), c4 = tid & 15;
      const bool tokOk = tk < n;
#pragma unroll
      for (int b = 0; b < 8; ++b) {
        const int s = sbase + b * 8;
        xpre[b] = (tokOk && s < S) ? __ldg(reinterpret_cast<const float4*>(msa + ((size_t)s * n + tk) * CM8) + c4)
                                   : make_float4(0.f, 0.f, 0.f, 0.f);
      }
    }
  };

  for (int t = 0; t < BT; ++t) {
    const int tok = tok0 + t;
    if (tok >= n) {
      if (t == BT - 1) PDL_TRIGGER();
#pragma unroll
      for (int col = colBase; col < O; col += 16) {
        const int cb = col >> 3, clo = col & 7;
        const size_t lRow = (size_t)(iBlk * 4 + cb) * 64 + clo * 8 + t;
        const size_t rRow = (size_t)tok * O + col;
        if constexpr (E8) {
          const uint2 z2 = make_uint2(0u, 0u);
          *reinterpret_cast<uint2*>(Lt8 + lRow * Sp + s0 + seg) = z2;
          *reinterpret_cast<uint2*>(Rt8 + rRow * Sp + s0 + seg) = z2;
        } else {
          const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
          *reinterpret_cast<uint4*>(Lt16 + lRow * Sp + s0 + seg) = z4;
          *reinterpret_cast<uint4*>(Rt16 + rRow * Sp + s0 + seg) = z4;
        }
      }
      continue;
    }

    unsigned char* curAs = LN_GIVEN ? (As + (size_t)(t & 1) * R * LDA8) : As;
    if constexpr (LN_GIVEN) {
      if (t + 1 < BT && (tok0 + t + 1) < n) {
        loadAs(As + (size_t)((t + 1) & 1) * R * LDA8, t + 1);
        cpCommit();
        cpWait<1>();
      } else {
        cpWait<0>();
      }
      __syncthreads();
    } else {
      static_assert(CM8 == 64, "inK16Tiled: coalesced LN expects CM8==64");
      if (t == 0) prefetchX(0);
      float4 xv[8];
#pragma unroll
      for (int b = 0; b < 8; ++b) xv[b] = xpre[b];
      if (t + 1 < BT && (tok0 + t + 1) < n) prefetchX(t + 1);
      const int l16 = tid & 15, c0 = l16 * 4;
      const float4 g0 = *reinterpret_cast<const float4*>(sLnS + c0), b0 = *reinterpret_cast<const float4*>(sLnO + c0);
#pragma unroll
      for (int b = 0; b < 8; ++b) {
        const int lr = b * 8 + (tid >> 4), s = s0 + lr;
        const bool ok = s < S;
        const float4 v = xv[b];
        float sm1 = (v.x + v.y) + (v.z + v.w);
#pragma unroll
        for (int off = 8; off; off >>= 1) sm1 += __shfl_xor_sync(~0u, sm1, off);
        const float mean = sm1 * (1.f / (float)CM8);
        const float d0 = v.x - mean, d1 = v.y - mean, d2 = v.z - mean, d3 = v.w - mean;
        float ss = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3)));
#pragma unroll
        for (int off = 8; off; off >>= 1) ss += __shfl_xor_sync(~0u, ss, off);
        const float inv = ok ? rsqrtf(ss * (1.f / (float)CM8) + 1e-5f) : 0.f;
        const float n0 = d0 * inv, n1 = d1 * inv, n2 = d2 * inv, n3 = d3 * inv;
        union { half2 h2[2]; uint2 u2; } p0;
        p0.h2[0] = __floats2half2_rn(ok ? fmaf(n0, g0.x, b0.x) : 0.f, ok ? fmaf(n1, g0.y, b0.y) : 0.f);
        p0.h2[1] = __floats2half2_rn(ok ? fmaf(n2, g0.z, b0.z) : 0.f, ok ? fmaf(n3, g0.w, b0.w) : 0.f);
        *reinterpret_cast<uint2*>(curAs + lr * LDA8 + c0 * 2) = p0.u2;
        if constexpr (DUAL) {
          if (ok) {
            const float4 g1 = *reinterpret_cast<const float4*>(sLnO + CM8 + c0), b1 = *reinterpret_cast<const float4*>(sLnO + 2 * CM8 + c0);
            union { half2 h2[2]; uint2 u2; } p1;
            p1.h2[0] = __floats2half2_rn(fmaf(n0, g1.x, b1.x), fmaf(n1, g1.y, b1.y));
            p1.h2[1] = __floats2half2_rn(fmaf(n2, g1.z, b1.z), fmaf(n3, g1.w, b1.w));
            *reinterpret_cast<uint2*>(lnAtt + ((size_t)s * n + tok) * CM8 + c0) = p1.u2;
          }
        }
      }
      __syncthreads();
    }

    float acc[NC / 8][4];
#pragma unroll
    for (int nt = 0; nt < NC / 8; ++nt) { acc[nt][0] = 0.f; acc[nt][1] = 0.f; acc[nt][2] = 0.f; acc[nt][3] = 0.f; }
#pragma unroll
    for (int ks = 0; ks < CM8 / 16; ++ks) {
      uint32_t a[4];
      ldsm4(a, curAs + (warp * 16 + (lane & 15)) * LDA8 + ks * 32 + (lane >> 4) * 16);
#pragma unroll
      for (int nt = 0; nt < NC / 8; nt += 2) {
        uint32_t vb[4];
        ldsm4t(vb, Bs + (ks * 16 + kl) * LDB + (nt * 8 + cl) * 2);
        mma16816(acc[nt], a, vb[0], vb[1]); mma16816(acc[nt + 1], a, vb[2], vb[3]);
      }
    }

    const float maL = sMask[sa * BT + t] * scaleL, mbL = sMask[sb_row * BT + t] * scaleL;
    const float maR = sMask[sa * BT + t] * scaleR, mbR = sMask[sb_row * BT + t] * scaleR;
#pragma unroll
    for (int nt = 0; nt < NC / 8; ++nt) {
      const int c = nt * 8 + tig * 2;
      const int side = c >= O ? 1 : 0, cc = c & (O - 1);
      const float ma = side ? maR : maL, mb = side ? mbR : mbL;
      if constexpr (E8) {
        uint8_t* base = sT8 + (side * O + cc) * TSTR8;
        __nv_fp8_e4m3 e0(acc[nt][0] * ma), e1(acc[nt][1] * ma), e2(acc[nt][2] * mb), e3(acc[nt][3] * mb);
        base[sa]             = *reinterpret_cast<const uint8_t*>(&e0);
        base[TSTR8 + sa]     = *reinterpret_cast<const uint8_t*>(&e1);
        base[sb_row]         = *reinterpret_cast<const uint8_t*>(&e2);
        base[TSTR8 + sb_row] = *reinterpret_cast<const uint8_t*>(&e3);
      } else {
        half* base = sT + (side * O + cc) * TSTR;
        base[sa]            = __float2half_rn(acc[nt][0] * ma);
        base[TSTR + sa]     = __float2half_rn(acc[nt][1] * ma);
        base[sb_row]        = __float2half_rn(acc[nt][2] * mb);
        base[TSTR + sb_row] = __float2half_rn(acc[nt][3] * mb);
      }
    }
    __syncthreads();
    if (t == BT - 1) PDL_TRIGGER();
    auto trimU4 = [](uint4 v) -> uint4 {
      if constexpr (!MID5) return v;
      auto mid5 = [](uint32_t w) -> uint32_t {
        // Branchless SWAR 5-bit midpoint rounding on f16x2: finite normals keep 5 mantissa bits + bit 4 midpoint,
        // subnormals clear 5 low bits preserving signed zero, Inf/NaN payloads preserved verbatim.
        const uint32_t z = w & 0x7fff7fffu;
        const uint32_t A = z + 0x04000400u;                 // bit 15 = 1 iff nonfinite (Inf/NaN)
        const uint32_t B = z + 0x7c007c00u;                 // bit 15 = 1 iff exp != 0
        const uint32_t nonfin = (A >> 15) & 0x00010001u;
        const uint32_t normal = ((A ^ B) >> 15) & 0x00010001u;
        return (w & (0xffe0ffe0u | (nonfin * 0x1fu))) | (normal << 4);
      };
      return make_uint4(mid5(v.x), mid5(v.y), mid5(v.z), mid5(v.w));
    };
#pragma unroll
    for (int col = colBase; col < O; col += 16) {
      const int cb = col >> 3, clo = col & 7;
      const size_t lRow = (size_t)(iBlk * 4 + cb) * 64 + clo * 8 + t;
      const size_t rRow = (size_t)tok * O + col;
      if constexpr (E8) {
        *reinterpret_cast<uint2*>(Lt8 + lRow * Sp + s0 + seg) = *reinterpret_cast<const uint2*>(sT8 + col * TSTR8 + seg);
        *reinterpret_cast<uint2*>(Rt8 + rRow * Sp + s0 + seg) = *reinterpret_cast<const uint2*>(sT8 + (O + col) * TSTR8 + seg);
      } else {
        *reinterpret_cast<uint4*>(Lt16 + lRow * Sp + s0 + seg) = trimU4(*reinterpret_cast<const uint4*>(sT + col * TSTR + seg));
        *reinterpret_cast<uint4*>(Rt16 + rRow * Sp + s0 + seg) = trimU4(*reinterpret_cast<const uint4*>(sT + (O + col) * TSTR + seg));
      }
    }
    if (t + 1 < BT) __syncthreads();
  }
#endif
}

struct OpmFusedP {
  CUtensorMap tmL, tmR, tmW;
  __nv_bfloat16* pair;
  const float* norm;
  const float* bias;
  unsigned* pvOvf;
  int n, Sp, nI, nJ, totalTiles;
  float down, up;
  bool after;
};

constexpr int NST_LR = 3, NST_W = 3;
constexpr int L_WG = 64 * 64 * 2;    // 8 KiB
constexpr int R_B  = 256 * 64 * 2;   // 32 KiB
constexpr int LR_B = 2 * L_WG + R_B; // 48 KiB
constexpr int W_B  = 128 * 64 * 2;   // 16 KiB
constexpr int P_WG = 64 * 64 * 2;    // 8 KiB (2 slots/WG = 16 KiB/WG = 32 KiB total; reused as 64x128 bf16 epilogue buffer)
constexpr int O_LR = 0;
constexpr int O_W  = O_LR + NST_LR * LR_B;       // 144 KiB
constexpr int O_P  = O_W  + NST_W * W_B;         // 192 KiB
constexpr int O_BI = O_P  + 2 * 2 * P_WG;        // 224 KiB
constexpr int O_BR = O_BI + 128 * 4;             // 224.5 KiB
constexpr int SMEM_FUSED = O_BR + (2 * NST_LR + 2 * NST_W) * 8 + 128;
static_assert(SMEM_FUSED <= 232448, "opm16FusedK shared memory");

template <bool E8 = false, bool P8 = false>
__global__ void __launch_bounds__(384, 1) opm16FusedK(const __grid_constant__ OpmFusedP p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sLR = smem + O_LR;
  uint8_t* sW  = smem + O_W;
  uint8_t* sP  = smem + O_P;
  float* sBias = reinterpret_cast<float*>(smem + O_BI);
  uint64_t* lrFull  = reinterpret_cast<uint64_t*>(smem + O_BR);
  uint64_t* lrEmpty = lrFull + NST_LR;
  uint64_t* wFull   = lrEmpty + NST_LR;
  uint64_t* wEmpty  = wFull + NST_W;

  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
  if (tid < 128) sBias[tid] = p.bias[tid];
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n prefetch.tensormap [%2];\n"
                 :: "l"(&p.tmL), "l"(&p.tmR), "l"(&p.tmW));
    for (int s = 0; s < NST_LR; ++s) { barInit(lrFull + s, 1); barInit(lrEmpty + s, 8); }
    for (int s = 0; s < NST_W; ++s)  { barInit(wFull + s, 1);  barInit(wEmpty + s, 8); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  PDL_WAIT();

  constexpr int K_STEP = E8 ? 128 : 64;
  const int nS = E8 ? (p.Sp >> 7) : (p.Sp >> 6); // >= 2 for E8 (Sp >= 256), >= 3 for F16 (Sp >= 192)

  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    if (tid == 0) {
      int uLR = 0, uW = 0;
      auto loadW = [&](int cb, int wk) __attribute__((always_inline)) {
        const int ws = uW % NST_W;
        if (uW >= NST_W) barWait(wEmpty + ws, ((uW / NST_W) - 1) & 1);
        barExpect(wFull + ws, W_B);
        tma2d(su(sW + ws * W_B), &p.tmW, wFull + ws, cb * 256 + wk * (P8 ? 128 : 64), 0);
        ++uW;
      };
      for (int tile = (int)blockIdx.x; tile < p.totalTiles; tile += (int)gridDim.x) {
        int ib, jb; decodeTile2D(tile, p.nI, p.nJ, ib, jb);
        const int rRow0 = jb * 256;
        for (int cb = 0; cb < 4; ++cb) {
          const int lRow0 = (ib * 2 + 0) * 256 + cb * 64;
          const int lRow1 = (ib * 2 + 1) * 256 + cb * 64;
          if constexpr (!P8) {
            if (nS == 2) loadW(cb, 0);
          }
          for (int ks = 0; ks < nS; ++ks, ++uLR) {
            const int s = uLR % NST_LR;
            if (uLR >= NST_LR) barWait(lrEmpty + s, ((uLR / NST_LR) - 1) & 1);
            const uint32_t st = su(sLR + s * LR_B);
            barExpect(lrFull + s, LR_B);
            tma2d(st,                    &p.tmL, lrFull + s, ks * K_STEP, lRow0);
            tma2d(st + L_WG,             &p.tmL, lrFull + s, ks * K_STEP, lRow1);
            tma2d(st + 2 * L_WG,         &p.tmR, lrFull + s, ks * K_STEP, rRow0);
            tma2d(st + 2 * L_WG + 16384, &p.tmR, lrFull + s, ks * K_STEP, rRow0 + 128);
            if constexpr (P8) {
              if (ks == nS - 2) loadW(cb, 0);
              if (ks == nS - 1) loadW(cb, 1);
            } else {
              if (ks == nS - 3) loadW(cb, 0);
              if (ks == nS - 2) loadW(cb, 1);
              if (ks == nS - 1) loadW(cb, 2);
            }
          }
          if constexpr (!P8) loadW(cb, 3);
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
  const int cw = wg - 1;
  const int g = lane >> 2, tig = lane & 3;
  uint8_t* myP0 = sP + (cw * 2 + 0) * P_WG;
  uint8_t* myP1 = sP + (cw * 2 + 1) * P_WG;
  int uLR = 0, uW = 0;

  for (int tile = (int)blockIdx.x; tile < p.totalTiles; tile += (int)gridDim.x) {
    int ib, jb; decodeTile2D(tile, p.nI, p.nJ, ib, jb);
    float accY[64];
#pragma unroll
    for (int i = 0; i < 64; ++i) accY[i] = 0.f;
    fence64(accY);
    uint32_t mxBits = 0u;

    for (int cb = 0; cb < 4; ++cb) {
      float accP0[64], accP1[64];
      {
        const int s = uLR % NST_LR;
        barWait(lrFull + s, (uLR / NST_LR) & 1);
        const uint32_t lBase = su(sLR + s * LR_B + cw * L_WG);
        const uint32_t rBase = su(sLR + s * LR_B + 2 * L_WG);
        const uint64_t dl0 = desc128(lBase), dr0 = desc128(rBase);
        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
        if constexpr (E8) {
          mmaSS256E8<0>(accP0, accP1, dl0,     dr0);
          mmaSS256E8<1>(accP0, accP1, dl0 + 2, dr0 + 2);
          mmaSS256E8<1>(accP0, accP1, dl0 + 4, dr0 + 4);
          mmaSS256E8<1>(accP0, accP1, dl0 + 6, dr0 + 6);
        } else {
          mmaSS256<0>(accP0, accP1, dl0,     dr0);
          mmaSS256<1>(accP0, accP1, dl0 + 2, dr0 + 2);
          mmaSS256<1>(accP0, accP1, dl0 + 4, dr0 + 4);
          mmaSS256<1>(accP0, accP1, dl0 + 6, dr0 + 6);
        }
        asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
        ++uLR;
      }
      int prevS = (uLR - 1) % NST_LR;
#pragma unroll 1
      for (int ks = 1; ks < nS; ++ks, ++uLR) {
        const int s = uLR % NST_LR;
        barWait(lrFull + s, (uLR / NST_LR) & 1);
        const uint32_t lBase = su(sLR + s * LR_B + cw * L_WG);
        const uint32_t rBase = su(sLR + s * LR_B + 2 * L_WG);
        const uint64_t dl0 = desc128(lBase), dr0 = desc128(rBase);
        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
        if constexpr (E8) {
          mmaSS256E8<1>(accP0, accP1, dl0,     dr0);
          mmaSS256E8<1>(accP0, accP1, dl0 + 2, dr0 + 2);
          mmaSS256E8<1>(accP0, accP1, dl0 + 4, dr0 + 4);
          mmaSS256E8<1>(accP0, accP1, dl0 + 6, dr0 + 6);
        } else {
          mmaSS256<1>(accP0, accP1, dl0,     dr0);
          mmaSS256<1>(accP0, accP1, dl0 + 2, dr0 + 2);
          mmaSS256<1>(accP0, accP1, dl0 + 4, dr0 + 4);
          mmaSS256<1>(accP0, accP1, dl0 + 6, dr0 + 6);
        }
        asm volatile("wgmma.commit_group.sync.aligned;\n wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        if (lane == 0) barArrive(lrEmpty + prevS);
        prevS = s;
      }
      asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
      fence64(accP0); fence64(accP1);
      if (lane == 0) barArrive(lrEmpty + prevS);

      auto stageHalf = [&](int phase) __attribute__((always_inline)) {
        if ((wiw >> 1) == phase) {
          uint8_t* dstP = (wiw & 1) ? myP1 : myP0;
          const float dn = p.down;
#pragma unroll
          for (int halfJ = 0; halfJ < 2; ++halfJ) {
            const float* ap = halfJ ? accP1 : accP0;
#pragma unroll
            for (int j4 = 0; j4 < 4; ++j4) {
              const int row = (halfJ * 4 + j4) * 8 + g;
              const uint32_t sw = (uint32_t)(row & 7);
#pragma unroll
              for (int e4 = 0; e4 < 4; ++e4) {
                const int k8 = j4 * 4 + e4;
                const uint32_t off0 = (uint32_t)row * 128u + (((uint32_t)e4 ^ sw) << 4) + (uint32_t)tig * 4u;
                const uint32_t off1 = (uint32_t)row * 128u + (((uint32_t)(4 + e4) ^ sw) << 4) + (uint32_t)tig * 4u;
                *reinterpret_cast<half2*>(dstP + off0) = __floats2half2_rn(ap[k8 * 4 + 0] * dn, ap[k8 * 4 + 1] * dn);
                *reinterpret_cast<half2*>(dstP + off1) = __floats2half2_rn(ap[k8 * 4 + 2] * dn, ap[k8 * 4 + 3] * dn);
              }
            }
          }
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
      };

      auto runW2 = [&]() __attribute__((always_inline)) {
        const int ws0 = uW % NST_W, ws1 = (uW + 1) % NST_W;
        barWait(wFull + ws0, (uW / NST_W) & 1);
        const uint64_t dp0 = desc128(su(myP0)), dw0 = desc128(su(sW + ws0 * W_B));
        fence64(accY);
        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
        if constexpr (P8) {
          mmaSS128E8<1>(accY, dp0,     dw0);
          mmaSS128E8<1>(accY, dp0 + 2, dw0 + 2);
          mmaSS128E8<1>(accY, dp0 + 4, dw0 + 4);
          mmaSS128E8<1>(accY, dp0 + 6, dw0 + 6);
        } else {
          mmaSS128<1>(accY, dp0,     dw0);
          mmaSS128<1>(accY, dp0 + 2, dw0 + 2);
          mmaSS128<1>(accY, dp0 + 4, dw0 + 4);
          mmaSS128<1>(accY, dp0 + 6, dw0 + 6);
        }
        asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");

        barWait(wFull + ws1, ((uW + 1) / NST_W) & 1);
        const uint64_t dp1 = desc128(su(myP1)), dw1 = desc128(su(sW + ws1 * W_B));
        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
        if constexpr (P8) {
          mmaSS128E8<1>(accY, dp1,     dw1);
          mmaSS128E8<1>(accY, dp1 + 2, dw1 + 2);
          mmaSS128E8<1>(accY, dp1 + 4, dw1 + 4);
          mmaSS128E8<1>(accY, dp1 + 6, dw1 + 6);
        } else {
          mmaSS128<1>(accY, dp1,     dw1);
          mmaSS128<1>(accY, dp1 + 2, dw1 + 2);
          mmaSS128<1>(accY, dp1 + 4, dw1 + 4);
          mmaSS128<1>(accY, dp1 + 6, dw1 + 6);
        }
        asm volatile("wgmma.commit_group.sync.aligned;\n wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        if (lane == 0) barArrive(wEmpty + ws0);
        asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
        fence64(accY);
        if (lane == 0) barArrive(wEmpty + ws1);
        uW += 2;
      };

      if constexpr (P8) {
        uint8_t* dstP = (wiw >> 1) ? myP1 : myP0;
        const uint32_t cBase = (uint32_t)(wiw & 1) * 4u;
        const float dn = p.down;
#pragma unroll
        for (int halfJ = 0; halfJ < 2; ++halfJ) {
          const float* ap = halfJ ? accP1 : accP0;
#pragma unroll
          for (int j4 = 0; j4 < 4; ++j4) {
            const int row = (halfJ * 4 + j4) * 8 + g;
            const uint32_t sw = (uint32_t)(row & 7);
#pragma unroll
            for (int e4 = 0; e4 < 4; ++e4) {
              const int k8 = j4 * 4 + e4;
              const float v0 = ap[k8 * 4 + 0] * dn, v1 = ap[k8 * 4 + 1] * dn;
              const float v2 = ap[k8 * 4 + 2] * dn, v3 = ap[k8 * 4 + 3] * dn;
              mxBits = max(mxBits, max(max(__float_as_uint(v0) & 0x7fffffffu, __float_as_uint(v1) & 0x7fffffffu),
                                       max(__float_as_uint(v2) & 0x7fffffffu, __float_as_uint(v3) & 0x7fffffffu)));
              uint16_t q0, q1;
              asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(q0) : "f"(v1), "f"(v0));
              asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(q1) : "f"(v3), "f"(v2));
              const uint32_t c16_0 = cBase + (uint32_t)(e4 >> 1);
              const uint32_t c16_1 = cBase + 2u + (uint32_t)(e4 >> 1);
              const uint32_t in16 = (uint32_t)(e4 & 1) * 8u + (uint32_t)tig * 2u;
              const uint32_t off0 = (uint32_t)row * 128u + ((c16_0 ^ sw) << 4) + in16;
              const uint32_t off1 = (uint32_t)row * 128u + ((c16_1 ^ sw) << 4) + in16;
              *reinterpret_cast<uint16_t*>(dstP + off0) = q0;
              *reinterpret_cast<uint16_t*>(dstP + off1) = q1;
            }
          }
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
        runW2();
      } else {
        stageHalf(0);
        runW2();
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
        stageHalf(1);
        runW2();
      }
    }
    if constexpr (P8) {
      if (mxBits > 0x43e00000u && p.pvOvf) atomicExch(p.pvOvf, 1u);
    } else {
      (void)mxBits;
    }

    // Single-rounding coalesced epilogue via myP0+myP1 (16 KiB = 64 pairs x 128 bf16):
    // 1. Load 64 bf16 pair rows via coalesced uint4 (16 threads/row = 256B full line).
    // 2. Add exact FP32 update (matching opmOut90 after/!after) and round ONCE to bf16 in SMEM.
    // 3. Store 64 bf16 pair rows via coalesced uint4.
    __nv_bfloat16* sOut = reinterpret_cast<__nv_bfloat16*>(myP0);
    const int iBase = ib * 16 + cw * 8, jBase = jb * 8;
    const int ltid = tid & 127, grp16 = ltid >> 4, ch8 = (ltid & 15) * 8;
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
#pragma unroll
    for (int pr = grp16; pr < 64; pr += 8) {
      const int gi = iBase + (pr & 7), gj = jBase + (pr >> 3);
      if (gi < p.n && gj < p.n) {
        *reinterpret_cast<uint4*>(sOut + pr * 128 + ch8) =
            *reinterpret_cast<const uint4*>(p.pair + ((size_t)gi * p.n + gj) * 128 + ch8);
      }
    }
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
    const int pr0 = wiw * 16 + g, pr1 = pr0 + 8;
    const int gi0 = iBase + (pr0 & 7), gj0 = jBase + (pr0 >> 3);
    const int gi1 = iBase + (pr1 & 7), gj1 = jBase + (pr1 >> 3);
    const float n0 = (gi0 < p.n && gj0 < p.n) ? __ldg(p.norm + (size_t)gi0 * p.n + gj0) : 0.f;
    const float n1 = (gi1 < p.n && gj1 < p.n) ? __ldg(p.norm + (size_t)gi1 * p.n + gj1) : 0.f;
    const float inv0 = 1.f / (p.after ? fmaxf(n0, 1.f) : (1e-3f + n0));
    const float inv1 = 1.f / (p.after ? fmaxf(n1, 1.f) : (1e-3f + n1));
#pragma unroll
    for (int k8 = 0; k8 < 16; ++k8) {
      const int ch = k8 * 8 + tig * 2;
      const float b0 = sBias[ch], b1 = sBias[ch + 1];
      __nv_bfloat162* r0 = reinterpret_cast<__nv_bfloat162*>(sOut + pr0 * 128 + ch);
      __nv_bfloat162* r1 = reinterpret_cast<__nv_bfloat162*>(sOut + pr1 * 128 + ch);
      const float2 c0 = __bfloat1622float2(*r0), c1 = __bfloat1622float2(*r1);
      float v0, v1, v2, v3;
      if (p.after) {
        v0 = p.up * accY[k8 * 4 + 0] * inv0 + b0; v1 = p.up * accY[k8 * 4 + 1] * inv0 + b1;
        v2 = p.up * accY[k8 * 4 + 2] * inv1 + b0; v3 = p.up * accY[k8 * 4 + 3] * inv1 + b1;
      } else {
        v0 = (b0 + p.up * accY[k8 * 4 + 0]) * inv0; v1 = (b1 + p.up * accY[k8 * 4 + 1]) * inv0;
        v2 = (b0 + p.up * accY[k8 * 4 + 2]) * inv1; v3 = (b1 + p.up * accY[k8 * 4 + 3]) * inv1;
      }
      *r0 = __floats2bfloat162_rn(c0.x + v0, c0.y + v1);
      *r1 = __floats2bfloat162_rn(c1.x + v2, c1.y + v3);
    }
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
    if (tile + (int)gridDim.x >= p.totalTiles) PDL_TRIGGER();
#pragma unroll
    for (int pr = grp16; pr < 64; pr += 8) {
      const int gi = iBase + (pr & 7), gj = jBase + (pr >> 3);
      if (gi < p.n && gj < p.n) {
        *reinterpret_cast<uint4*>(p.pair + ((size_t)gi * p.n + gj) * 128 + ch8) =
            *reinterpret_cast<const uint4*>(sOut + pr * 128 + ch8);
      }
    }
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
  }
#endif
}

// 3-consumer-WG (24 i x 8 j = 192 pairs/CTA, f16 Phase-1 accum + f32 Phase-3 accum, 0 spills, NST_LR=3, NST_W=2, SLABS_P=1) for 16a --approx.
constexpr int NST_W3 = 2;
constexpr int LR_B3 = 3 * L_WG + R_B;          // 56 KiB (3 WGs x 8 KiB L + 32 KiB R)
constexpr int O_LR3 = 0;
constexpr int O_P3  = O_LR3 + NST_LR * LR_B3;  // 168 KiB
constexpr int O_W3  = O_P3  + 3 * P_WG;        // +24 KiB = 192 KiB
constexpr int O_BI3 = O_W3  + NST_W3 * W_B;    // +32 KiB = 224 KiB
constexpr int O_BR3 = O_BI3 + 128 * 4;         // 224.5 KiB
constexpr int SMEM_FUSED3 = O_BR3 + (2 * NST_LR + 2 * NST_W3) * 8 + 128;
static_assert(SMEM_FUSED3 <= 232448, "opm16Fused3WgK shared memory");

__global__ void __launch_bounds__(512, 1) opm16Fused3WgK(const __grid_constant__ OpmFusedP p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sLR = smem + O_LR3;
  uint8_t* sP  = smem + O_P3;
  uint8_t* sW  = smem + O_W3;
  float* sBias = reinterpret_cast<float*>(smem + O_BI3);
  uint64_t* lrFull  = reinterpret_cast<uint64_t*>(smem + O_BR3);
  uint64_t* lrEmpty = lrFull + NST_LR;
  uint64_t* wFull   = lrEmpty + NST_LR;
  uint64_t* wEmpty  = wFull + NST_W3;

  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  if (tid < 128) sBias[tid] = p.bias[tid];
  if (tid == 0) {
    for (int s = 0; s < NST_LR; ++s) { barInit(lrFull + s, 1); barInit(lrEmpty + s, 12); }
    for (int s = 0; s < NST_W3; ++s) { barInit(wFull + s, 1);  barInit(wEmpty + s, 12); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  PDL_WAIT();

  const int nS = p.Sp >> 6;

  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    if (tid == 0) {
      int uLR = 0, uW = 0;
      auto loadW3 = [&](int cb, int wk) __attribute__((always_inline)) {
        const int ws = uW & 1;
        if (uW >= NST_W3) barWait(wEmpty + ws, ((uW >> 1) - 1) & 1);
        barExpect(wFull + ws, W_B);
        tma2d(su(sW + ws * W_B), &p.tmW, wFull + ws, cb * 256 + wk * 64, 0);
        ++uW;
      };
      for (int tile = (int)blockIdx.x; tile < p.totalTiles; tile += (int)gridDim.x) {
        int ib, jb; decodeTile2D(tile, p.nI, p.nJ, ib, jb);
        const int rRow0 = jb * 256;
        for (int cb = 0; cb < 4; ++cb) {
          const int lRow0 = (ib * 3 + 0) * 256 + cb * 64;
          const int lRow1 = (ib * 3 + 1) * 256 + cb * 64;
          const int lRow2 = (ib * 3 + 2) * 256 + cb * 64;
          for (int ks = 0; ks < nS; ++ks, ++uLR) {
            const int s = uLR % NST_LR;
            if (uLR >= NST_LR) barWait(lrEmpty + s, ((uLR / NST_LR) - 1) & 1);
            const uint32_t st = su(sLR + s * LR_B3);
            barExpect(lrFull + s, LR_B3);
            tma2d(st,                    &p.tmL, lrFull + s, ks * 64, lRow0);
            tma2d(st + L_WG,             &p.tmL, lrFull + s, ks * 64, lRow1);
            tma2d(st + 2 * L_WG,         &p.tmL, lrFull + s, ks * 64, lRow2);
            tma2d(st + 3 * L_WG,         &p.tmR, lrFull + s, ks * 64, rRow0);
            tma2d(st + 3 * L_WG + 16384, &p.tmR, lrFull + s, ks * 64, rRow0 + 128);
            if (ks == nS - 2) loadW3(cb, 0);
            if (ks == nS - 1) loadW3(cb, 1);
          }
          loadW3(cb, 2);
          loadW3(cb, 3);
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n" ::: "memory");
  const int cw = wg - 1;
  const int g = lane >> 2, tig = lane & 3;
  const uint32_t myP_u = su(sP + cw * P_WG);
  const uint32_t lBase0 = su(sLR + cw * L_WG);
  const uint32_t rBase0 = su(sLR + 3 * L_WG);
  const uint32_t wBase0 = su(sW);
  int uLR = 0, uW = 0;

  for (int tile = (int)blockIdx.x; tile < p.totalTiles; tile += (int)gridDim.x) {
    int ib, jb; decodeTile2D(tile, p.nI, p.nJ, ib, jb);
    const int iBase = ib * 24 + cw * 8, jBase = jb * 8;
    float accY[64];
#pragma unroll
    for (int i = 0; i < 64; ++i) accY[i] = 0.f;
    fence64(accY);

    for (int cb = 0; cb < 4; ++cb) {
      uint32_t accP[64];
      {
        const int s = uLR % NST_LR;
        barWait(lrFull + s, (uLR / NST_LR) & 1);
        const uint64_t dl0 = desc128(lBase0 + (uint32_t)(s * LR_B3));
        const uint64_t dr0 = desc128(rBase0 + (uint32_t)(s * LR_B3));
        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
        mmaSS256_f16<0>(accP, dl0,     dr0);
        mmaSS256_f16<1>(accP, dl0 + 2, dr0 + 2);
        mmaSS256_f16<1>(accP, dl0 + 4, dr0 + 4);
        mmaSS256_f16<1>(accP, dl0 + 6, dr0 + 6);
        asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
        ++uLR;
      }
      int prevS = (uLR - 1) % NST_LR;
#pragma unroll 1
      for (int ks = 1; ks < nS; ++ks, ++uLR) {
        const int s = uLR % NST_LR;
        barWait(lrFull + s, (uLR / NST_LR) & 1);
        const uint64_t dl0 = desc128(lBase0 + (uint32_t)(s * LR_B3));
        const uint64_t dr0 = desc128(rBase0 + (uint32_t)(s * LR_B3));
        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
        mmaSS256_f16<1>(accP, dl0,     dr0);
        mmaSS256_f16<1>(accP, dl0 + 2, dr0 + 2);
        mmaSS256_f16<1>(accP, dl0 + 4, dr0 + 4);
        mmaSS256_f16<1>(accP, dl0 + 6, dr0 + 6);
        asm volatile("wgmma.commit_group.sync.aligned;\n wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        if (lane == 0) barArrive(lrEmpty + prevS);
        prevS = s;
      }
      asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
      fence64u(accP);
      if (lane == 0) barArrive(lrEmpty + prevS);

      uint32_t pk[64];
#pragma unroll
      for (int jl = 0; jl < 8; ++jl)
#pragma unroll
        for (int db = 0; db < 4; ++db) {
          const int cidx = jl * 4 + db;
          pk[jl * 8 + db]     = accP[cidx * 2 + 0];
          pk[jl * 8 + 4 + db] = accP[cidx * 2 + 1];
        }

#pragma unroll
      for (int b = 0; b < 4; ++b) {
        if (cb > 0 || b > 0) asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
        if (wiw == b) {
          const int r = lane & 7, mq = lane >> 3;
          const uint32_t aLo = myP_u + (uint32_t)(r * 128 + ((mq ^ r) << 4));
          const uint32_t aHi = myP_u + (uint32_t)(r * 128 + (((mq + 4) ^ r) << 4));
#pragma unroll
          for (int jl = 0; jl < 8; ++jl) {
            const uint32_t* lo = pk + jl * 8;
            const uint32_t* hi = pk + jl * 8 + 4;
            asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                         :: "r"(aLo + (uint32_t)(jl * 1024)), "r"(lo[0]), "r"(lo[1]), "r"(lo[2]), "r"(lo[3]) : "memory");
            asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                         :: "r"(aHi + (uint32_t)(jl * 1024)), "r"(hi[0]), "r"(hi[1]), "r"(hi[2]), "r"(hi[3]) : "memory");
          }
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");

        const int ws = uW & 1;
        barWait(wFull + ws, (uW >> 1) & 1);
        const uint64_t dp0 = desc128(myP_u);
        const uint64_t dw0 = desc128(wBase0 + (uint32_t)(ws * W_B));
        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
        mmaSS128<1>(accY, dp0,     dw0);
        mmaSS128<1>(accY, dp0 + 2, dw0 + 2);
        mmaSS128<1>(accY, dp0 + 4, dw0 + 4);
        mmaSS128<1>(accY, dp0 + 6, dw0 + 6);
        asm volatile("wgmma.commit_group.sync.aligned;\n wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
        fence64(accY);
        if (lane == 0) barArrive(wEmpty + ws);
        ++uW;
      }
    }

    // Two-pass 128B full-line coalesced uint4 BF16 RMW epilogue via 8 KiB myP (32 pairs x 128 bf16 per pass).
    __nv_bfloat16* sOut = reinterpret_cast<__nv_bfloat16*>(sP + cw * P_WG);
    const int ltid = tid & 127, grp16 = ltid >> 4, ch8 = (ltid & 15) * 8;
    const int pr0 = wiw * 16 + g, pr1 = pr0 + 8;
    const int gi0 = iBase + (pr0 & 7), gj0 = jBase + (pr0 >> 3);
    const int gi1 = iBase + (pr1 & 7), gj1 = jBase + (pr1 >> 3);
    const float n0 = (gi0 < p.n && gj0 < p.n) ? __ldg(p.norm + (size_t)gi0 * p.n + gj0) : 0.f;
    const float n1 = (gi1 < p.n && gj1 < p.n) ? __ldg(p.norm + (size_t)gi1 * p.n + gj1) : 0.f;
    const float inv0 = 1.f / (p.after ? fmaxf(n0, 1.f) : (1e-3f + n0));
    const float inv1 = 1.f / (p.after ? fmaxf(n1, 1.f) : (1e-3f + n1));
    uint32_t ovf = 0u;
    if (tile + (int)gridDim.x >= p.totalTiles) PDL_TRIGGER();
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int prOff = half * 32;
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
#pragma unroll
      for (int lp = grp16; lp < 32; lp += 8) {
        const int pr = prOff + lp;
        const int gi = iBase + (pr & 7), gj = jBase + (pr >> 3);
        if (gi < p.n && gj < p.n) {
          *reinterpret_cast<uint4*>(sOut + lp * 128 + ch8) =
              *reinterpret_cast<const uint4*>(p.pair + ((size_t)gi * p.n + gj) * 128 + ch8);
        }
      }
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
      if ((wiw >> 1) == half) {
        const int lp0 = pr0 - prOff, lp1 = pr1 - prOff;
        const bool ok0 = (gi0 < p.n && gj0 < p.n), ok1 = (gi1 < p.n && gj1 < p.n);
#pragma unroll
        for (int k8 = 0; k8 < 16; ++k8) {
          const int ch = k8 * 8 + tig * 2;
          const float2 bv = *reinterpret_cast<const float2*>(sBias + ch);
          if (ok0) {
            __nv_bfloat162* r0 = reinterpret_cast<__nv_bfloat162*>(sOut + lp0 * 128 + ch);
            const float2 cf = __bfloat1622float2(*r0);
            const float v0 = p.after ? (p.up * accY[k8 * 4 + 0] * inv0 + bv.x) : ((bv.x + p.up * accY[k8 * 4 + 0]) * inv0);
            const float v1 = p.after ? (p.up * accY[k8 * 4 + 1] * inv0 + bv.y) : ((bv.y + p.up * accY[k8 * 4 + 1]) * inv0);
            const __nv_bfloat162 res = __floats2bfloat162_rn(cf.x + v0, cf.y + v1);
            ovf |= (*reinterpret_cast<const uint32_t*>(&res) & 0x7f807f80u) + 0x00800080u;
            *r0 = res;
          }
          if (ok1) {
            __nv_bfloat162* r1 = reinterpret_cast<__nv_bfloat162*>(sOut + lp1 * 128 + ch);
            const float2 cf = __bfloat1622float2(*r1);
            const float v2 = p.after ? (p.up * accY[k8 * 4 + 2] * inv1 + bv.x) : ((bv.x + p.up * accY[k8 * 4 + 2]) * inv1);
            const float v3 = p.after ? (p.up * accY[k8 * 4 + 3] * inv1 + bv.y) : ((bv.y + p.up * accY[k8 * 4 + 3]) * inv1);
            const __nv_bfloat162 res = __floats2bfloat162_rn(cf.x + v2, cf.y + v3);
            ovf |= (*reinterpret_cast<const uint32_t*>(&res) & 0x7f807f80u) + 0x00800080u;
            *r1 = res;
          }
        }
      }
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
#pragma unroll
      for (int lp = grp16; lp < 32; lp += 8) {
        const int pr = prOff + lp;
        const int gi = iBase + (pr & 7), gj = jBase + (pr >> 3);
        if (gi < p.n && gj < p.n) {
          *reinterpret_cast<uint4*>(p.pair + ((size_t)gi * p.n + gj) * 128 + ch8) =
              *reinterpret_cast<const uint4*>(sOut + lp * 128 + ch8);
        }
      }
    }
    if ((ovf & 0x80008000u) && p.pvOvf) atomicExch(p.pvOvf, 1u);
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
  }
#endif
}

// 3-consumer-WG (24 i x 8 j = 192 pairs/CTA) FP8-HACC + P8 fused OPM for 8a --approx.
// NST_LR=2 (112 KiB) + 2x P_WG/WG (48 KiB, all 4 warps stage myP0+myP1 in parallel & 1-pass epilogue) + NST_W=3 (48 KiB, pipelined runW2) = 208.7 KiB.
constexpr int NST_LR8_3 = 2, NST_W8_3 = 3;
constexpr int O_LR8_3 = 0;
constexpr int O_P8_3  = O_LR8_3 + NST_LR8_3 * LR_B3;    // 112 KiB
constexpr int O_W8_3  = O_P8_3  + 3 * 2 * P_WG;         // +48 KiB = 160 KiB
constexpr int O_BI8_3 = O_W8_3  + NST_W8_3 * W_B;       // +48 KiB = 208 KiB
constexpr int O_BR8_3 = O_BI8_3 + 128 * 4;              // 208.5 KiB
constexpr int SMEM_FUSED8_3 = O_BR8_3 + (2 * NST_LR8_3 + 2 * NST_W8_3) * 8 + 128;
static_assert(SMEM_FUSED8_3 <= 232448, "opm8Fused3WgK shared memory");

__global__ void __launch_bounds__(512, 1) opm8Fused3WgK(const __grid_constant__ OpmFusedP p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sLR = smem + O_LR8_3;
  uint8_t* sP  = smem + O_P8_3;
  uint8_t* sW  = smem + O_W8_3;
  float* sBias = reinterpret_cast<float*>(smem + O_BI8_3);
  uint64_t* lrFull  = reinterpret_cast<uint64_t*>(smem + O_BR8_3);
  uint64_t* lrEmpty = lrFull + NST_LR8_3;
  uint64_t* wFull   = lrEmpty + NST_LR8_3;
  uint64_t* wEmpty  = wFull + NST_W8_3;

  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  if (tid < 128) sBias[tid] = p.bias[tid];
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n prefetch.tensormap [%2];\n"
                 :: "l"(&p.tmL), "l"(&p.tmR), "l"(&p.tmW));
    for (int s = 0; s < NST_LR8_3; ++s) { barInit(lrFull + s, 1); barInit(lrEmpty + s, 12); }
    for (int s = 0; s < NST_W8_3; ++s)  { barInit(wFull + s, 1);  barInit(wEmpty + s, 12); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  PDL_WAIT();

  const int nS = p.Sp >> 7; // Sp >= 256 -> nS >= 2

  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    if (tid == 0) {
      int uLR = 0, uW = 0;
      auto loadW3 = [&](int cb, int wk) __attribute__((always_inline)) {
        const int ws = uW % NST_W8_3;
        if (uW >= NST_W8_3) barWait(wEmpty + ws, ((uW / NST_W8_3) - 1) & 1);
        barExpect(wFull + ws, W_B);
        tma2d(su(sW + ws * W_B), &p.tmW, wFull + ws, cb * 256 + wk * 128, 0);
        ++uW;
      };
      for (int tile = (int)blockIdx.x; tile < p.totalTiles; tile += (int)gridDim.x) {
        int ib, jb; decodeTile2D(tile, p.nI, p.nJ, ib, jb);
        const int rRow0 = jb * 256;
        for (int cb = 0; cb < 4; ++cb) {
          const int lRow0 = (ib * 3 + 0) * 256 + cb * 64;
          const int lRow1 = (ib * 3 + 1) * 256 + cb * 64;
          const int lRow2 = (ib * 3 + 2) * 256 + cb * 64;
          for (int ks = 0; ks < nS; ++ks, ++uLR) {
            const int s = uLR & 1;
            if (uLR >= NST_LR8_3) barWait(lrEmpty + s, ((uLR >> 1) - 1) & 1);
            const uint32_t st = su(sLR + s * LR_B3);
            barExpect(lrFull + s, LR_B3);
            tma2d(st,                    &p.tmL, lrFull + s, ks * 128, lRow0);
            tma2d(st + L_WG,             &p.tmL, lrFull + s, ks * 128, lRow1);
            tma2d(st + 2 * L_WG,         &p.tmL, lrFull + s, ks * 128, lRow2);
            tma2d(st + 3 * L_WG,         &p.tmR, lrFull + s, ks * 128, rRow0);
            tma2d(st + 3 * L_WG + 16384, &p.tmR, lrFull + s, ks * 128, rRow0 + 128);
            if (ks == nS - 2) loadW3(cb, 0);
            if (ks == nS - 1) loadW3(cb, 1);
          }
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n" ::: "memory");
  const int cw = wg - 1;
  const int g = lane >> 2, tig = lane & 3;
  uint8_t* myP0 = sP + (cw * 2 + 0) * P_WG;
  uint8_t* myP1 = sP + (cw * 2 + 1) * P_WG;
  uint8_t* dstP = (wiw >> 1) ? myP1 : myP0;
  const uint32_t myP0_u = su(myP0), myP1_u = su(myP1);
  const uint32_t lBase0 = su(sLR + cw * L_WG);
  const uint32_t rBase0 = su(sLR + 3 * L_WG);
  const uint32_t wBase0 = su(sW);
  const __half2 dnH2 = __float2half2_rn(p.down);
  const uint32_t cBase = (uint32_t)(wiw & 1) * 4u;
  int uLR = 0, uW = 0;

  for (int tile = (int)blockIdx.x; tile < p.totalTiles; tile += (int)gridDim.x) {
    int ib, jb; decodeTile2D(tile, p.nI, p.nJ, ib, jb);
    const int iBase = ib * 24 + cw * 8, jBase = jb * 8;
    float accY[64];
#pragma unroll
    for (int i = 0; i < 64; ++i) accY[i] = 0.f;
    fence64(accY);
    uint32_t ovfP = 0u;
    __half2 mxH = __float2half2_rn(0.f);

    for (int cb = 0; cb < 4; ++cb) {
      uint32_t accP[64];
      {
        const int s = uLR & 1;
        barWait(lrFull + s, (uLR >> 1) & 1);
        const uint64_t dl0 = desc128(lBase0 + (uint32_t)(s * LR_B3));
        const uint64_t dr0 = desc128(rBase0 + (uint32_t)(s * LR_B3));
        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
        mmaSS256E8_f16<0>(accP, dl0,     dr0);
        mmaSS256E8_f16<1>(accP, dl0 + 2, dr0 + 2);
        mmaSS256E8_f16<1>(accP, dl0 + 4, dr0 + 4);
        mmaSS256E8_f16<1>(accP, dl0 + 6, dr0 + 6);
        asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
        ++uLR;
      }
      int prevS = (uLR - 1) & 1;
#pragma unroll 1
      for (int ks = 1; ks < nS; ++ks, ++uLR) {
        const int s = uLR & 1;
        barWait(lrFull + s, (uLR >> 1) & 1);
        const uint64_t dl0 = desc128(lBase0 + (uint32_t)(s * LR_B3));
        const uint64_t dr0 = desc128(rBase0 + (uint32_t)(s * LR_B3));
        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
        mmaSS256E8_f16<1>(accP, dl0,     dr0);
        mmaSS256E8_f16<1>(accP, dl0 + 2, dr0 + 2);
        mmaSS256E8_f16<1>(accP, dl0 + 4, dr0 + 4);
        mmaSS256E8_f16<1>(accP, dl0 + 6, dr0 + 6);
        asm volatile("wgmma.commit_group.sync.aligned;\n wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        if (lane == 0) barArrive(lrEmpty + prevS);
        prevS = s;
      }
      asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
      fence64u(accP);
      if (lane == 0) barArrive(lrEmpty + prevS);

      // All 4 warps stage myP0 (wiw=0,1) and myP1 (wiw=2,3) in parallel!
#pragma unroll
      for (int jl = 0; jl < 8; ++jl) {
        const int row = jl * 8 + g;
        const uint32_t sw = (uint32_t)(row & 7);
#pragma unroll
        for (int e4 = 0; e4 < 4; ++e4) {
          const int cidx = jl * 4 + e4;
          const uint32_t u0 = accP[cidx * 2 + 0], u1 = accP[cidx * 2 + 1];
          ovfP |= ((u0 & 0x7c007c00u) + 0x04000400u) | ((u1 & 0x7c007c00u) + 0x04000400u);
          const __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&u0), dnH2);
          const __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&u1), dnH2);
          mxH = __hmax2(mxH, __hmax2(__habs2(h0), __habs2(h1)));
          uint16_t q0, q1;
          asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(q0) : "r"(*reinterpret_cast<const uint32_t*>(&h0)));
          asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(q1) : "r"(*reinterpret_cast<const uint32_t*>(&h1)));
          const uint32_t c16_0 = cBase + (uint32_t)(e4 >> 1);
          const uint32_t c16_1 = cBase + 2u + (uint32_t)(e4 >> 1);
          const uint32_t in16 = (uint32_t)(e4 & 1) * 8u + (uint32_t)tig * 2u;
          const uint32_t off0 = (uint32_t)row * 128u + ((c16_0 ^ sw) << 4) + in16;
          const uint32_t off1 = (uint32_t)row * 128u + ((c16_1 ^ sw) << 4) + in16;
          *reinterpret_cast<uint16_t*>(dstP + off0) = q0;
          *reinterpret_cast<uint16_t*>(dstP + off1) = q1;
        }
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");

      // Pipelined 2-stage WGMMA over myP0 & myP1 with wgmma.wait_group 1
      const int ws0 = uW % NST_W8_3, ws1 = (uW + 1) % NST_W8_3;
      barWait(wFull + ws0, (uW / NST_W8_3) & 1);
      const uint64_t dp0 = desc128(myP0_u), dw0 = desc128(wBase0 + (uint32_t)(ws0 * W_B));
      fence64(accY);
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      mmaSS128E8<1>(accY, dp0,     dw0);
      mmaSS128E8<1>(accY, dp0 + 2, dw0 + 2);
      mmaSS128E8<1>(accY, dp0 + 4, dw0 + 4);
      mmaSS128E8<1>(accY, dp0 + 6, dw0 + 6);
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");

      barWait(wFull + ws1, ((uW + 1) / NST_W8_3) & 1);
      const uint64_t dp1 = desc128(myP1_u), dw1 = desc128(wBase0 + (uint32_t)(ws1 * W_B));
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      mmaSS128E8<1>(accY, dp1,     dw1);
      mmaSS128E8<1>(accY, dp1 + 2, dw1 + 2);
      mmaSS128E8<1>(accY, dp1 + 4, dw1 + 4);
      mmaSS128E8<1>(accY, dp1 + 6, dw1 + 6);
      asm volatile("wgmma.commit_group.sync.aligned;\n wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
      if (lane == 0) barArrive(wEmpty + ws0);
      asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
      fence64(accY);
      if (lane == 0) barArrive(wEmpty + ws1);
      uW += 2;
      if (cb < 3) asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
    }

    // Single-pass coalesced epilogue via myP0+myP1 (16 KiB = 64 pairs x 128 bf16)
    __nv_bfloat16* sOut = reinterpret_cast<__nv_bfloat16*>(myP0);
    const int ltid = tid & 127, grp16 = ltid >> 4, ch8 = (ltid & 15) * 8;
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
#pragma unroll
    for (int pr = grp16; pr < 64; pr += 8) {
      const int gi = iBase + (pr & 7), gj = jBase + (pr >> 3);
      if (gi < p.n && gj < p.n) {
        *reinterpret_cast<uint4*>(sOut + pr * 128 + ch8) =
            *reinterpret_cast<const uint4*>(p.pair + ((size_t)gi * p.n + gj) * 128 + ch8);
      }
    }
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
    const int pr0 = wiw * 16 + g, pr1 = pr0 + 8;
    const int gi0 = iBase + (pr0 & 7), gj0 = jBase + (pr0 >> 3);
    const int gi1 = iBase + (pr1 & 7), gj1 = jBase + (pr1 >> 3);
    const float n0 = (gi0 < p.n && gj0 < p.n) ? __ldg(p.norm + (size_t)gi0 * p.n + gj0) : 0.f;
    const float n1 = (gi1 < p.n && gj1 < p.n) ? __ldg(p.norm + (size_t)gi1 * p.n + gj1) : 0.f;
    const float inv0 = 1.f / (p.after ? fmaxf(n0, 1.f) : (1e-3f + n0));
    const float inv1 = 1.f / (p.after ? fmaxf(n1, 1.f) : (1e-3f + n1));
    const uint32_t mxU = *reinterpret_cast<const uint32_t*>(&mxH);
    uint32_t ovf = (ovfP & 0x80008000u) | ((((mxU & 0xffffu) > 0x5f00u) || ((mxU >> 16) > 0x5f00u)) ? 0x80000000u : 0u);
    const bool ok0 = (gi0 < p.n && gj0 < p.n), ok1 = (gi1 < p.n && gj1 < p.n);
#pragma unroll
    for (int k8 = 0; k8 < 16; ++k8) {
      const int ch = k8 * 8 + tig * 2;
      const float2 bv = *reinterpret_cast<const float2*>(sBias + ch);
      if (ok0) {
        __nv_bfloat162* r0 = reinterpret_cast<__nv_bfloat162*>(sOut + pr0 * 128 + ch);
        const float2 cf = __bfloat1622float2(*r0);
        const float v0 = p.after ? (p.up * accY[k8 * 4 + 0] * inv0 + bv.x) : ((bv.x + p.up * accY[k8 * 4 + 0]) * inv0);
        const float v1 = p.after ? (p.up * accY[k8 * 4 + 1] * inv0 + bv.y) : ((bv.y + p.up * accY[k8 * 4 + 1]) * inv0);
        const __nv_bfloat162 res = __floats2bfloat162_rn(cf.x + v0, cf.y + v1);
        ovf |= (*reinterpret_cast<const uint32_t*>(&res) & 0x7f807f80u) + 0x00800080u;
        *r0 = res;
      }
      if (ok1) {
        __nv_bfloat162* r1 = reinterpret_cast<__nv_bfloat162*>(sOut + pr1 * 128 + ch);
        const float2 cf = __bfloat1622float2(*r1);
        const float v2 = p.after ? (p.up * accY[k8 * 4 + 2] * inv1 + bv.x) : ((bv.x + p.up * accY[k8 * 4 + 2]) * inv1);
        const float v3 = p.after ? (p.up * accY[k8 * 4 + 3] * inv1 + bv.y) : ((bv.y + p.up * accY[k8 * 4 + 3]) * inv1);
        const __nv_bfloat162 res = __floats2bfloat162_rn(cf.x + v2, cf.y + v3);
        ovf |= (*reinterpret_cast<const uint32_t*>(&res) & 0x7f807f80u) + 0x00800080u;
        *r1 = res;
      }
    }
    if ((ovf & 0x80008000u) && p.pvOvf) atomicExch(p.pvOvf, 1u);
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
    if (tile + (int)gridDim.x >= p.totalTiles) PDL_TRIGGER();
#pragma unroll
    for (int pr = grp16; pr < 64; pr += 8) {
      const int gi = iBase + (pr & 7), gj = jBase + (pr >> 3);
      if (gi < p.n && gj < p.n) {
        *reinterpret_cast<uint4*>(p.pair + ((size_t)gi * p.n + gj) * 128 + ch8) =
            *reinterpret_cast<const uint4*>(sOut + pr * 128 + ch8);
      }
    }
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
  }
#endif
}

static void mkMap2d(CUtensorMap* m, const void* ptr, uint64_t d0, uint64_t d1, uint32_t b0, uint32_t b1, bool u8 = false) {
  uint64_t dims[2] = {d0, d1}, str[1] = {u8 ? d0 : d0 * 2};
  uint32_t box[2] = {b0, b1}, es[2] = {1, 1};
  CUresult r = lf_tu::tmaEncoder()(m, u8 ? CU_TENSOR_MAP_DATA_TYPE_UINT8 : CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, const_cast<void*>(ptr),
                                   dims, str, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                   CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) { fprintf(stderr, "opmFused90 mkMap2d failed (%d)\n", (int)r); exit(1); }
}

void tu_runIn(const float* msa, const half* lnIn, const float* lnS, const float* lnO,
              const half* wl, const half* wr, const float* mask,
              half* Lt16, half* Rt16, int S, int Sp, int n, int Cm,
              half* lnAtt, const float* lnS1, const float* lnO1,
              cudaStream_t stream, bool usePdl,
              int nPad, float scaleL, float scaleR) {
  static const bool init = [] {
    cudaFuncSetAttribute(inK16Tiled<64, false, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(inK16Tiled<64, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(inK16Tiled<64, false, true, false, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(inK16Tiled<64, false, false, false, true>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(inK16Tiled<128, true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_IN16<128, true, false>);
    cudaFuncSetAttribute(inK16Tiled<192, true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_IN16<192, true, false>);
    return true;
  }();
  (void)init;
  static const int mid5Env = getenv("AF3_OPM16_MID5") ? atoi(getenv("AF3_OPM16_MID5")) : 1;
  const bool useMid5 = (mid5Env > 0) && (scaleL < 1.f) && (mid5Env >= 2 ? (n >= 384) : (n >= 512));
  const int np = nPad > 0 ? nPad : ((n + 15) & ~15);
  const dim3 grid((unsigned)(np / 8), (unsigned)(Sp / 64));
  if (lnAtt && !lnIn && Cm == 64) {
    if (useMid5) {
      lf_tu::launchPdl(inK16Tiled<64, false, true, false, true>, grid, dim3(128), SMEM_IN16<64, false, true>, stream, usePdl,
                       msa, nullptr, lnS, lnO, wl, wr, mask, Lt16, Rt16, S, Sp, n, lnAtt, lnS1, lnO1, scaleL, scaleR);
    } else {
      lf_tu::launchPdl(inK16Tiled<64, false, true>, grid, dim3(128), SMEM_IN16<64, false, true>, stream, usePdl,
                       msa, nullptr, lnS, lnO, wl, wr, mask, Lt16, Rt16, S, Sp, n, lnAtt, lnS1, lnO1, scaleL, scaleR);
    }
  } else if (lnIn && Cm == 192) {
    lf_tu::launchPdl(inK16Tiled<192, true, false>, grid, dim3(128), SMEM_IN16<192, true, false>, stream, usePdl,
                     msa, lnIn, lnS, lnO, wl, wr, mask, Lt16, Rt16, S, Sp, n, nullptr, nullptr, nullptr, scaleL, scaleR);
  } else if (lnIn && Cm == 128) {
    lf_tu::launchPdl(inK16Tiled<128, true, false>, grid, dim3(128), SMEM_IN16<128, true, false>, stream, usePdl,
                     msa, lnIn, lnS, lnO, wl, wr, mask, Lt16, Rt16, S, Sp, n, nullptr, nullptr, nullptr, scaleL, scaleR);
  } else if (lnIn) {
    lf_tu::launchPdl(inK16Tiled<64, true, false>, grid, dim3(128), SMEM_IN16<64, true, false>, stream, usePdl,
                     msa, lnIn, lnS, lnO, wl, wr, mask, Lt16, Rt16, S, Sp, n, nullptr, nullptr, nullptr, scaleL, scaleR);
  } else {
    if (useMid5) {
      lf_tu::launchPdl(inK16Tiled<64, false, false, false, true>, grid, dim3(128), SMEM_IN16<64, false, false>, stream, usePdl,
                       msa, nullptr, lnS, lnO, wl, wr, mask, Lt16, Rt16, S, Sp, n, nullptr, nullptr, nullptr, scaleL, scaleR);
    } else {
      lf_tu::launchPdl(inK16Tiled<64, false, false>, grid, dim3(128), SMEM_IN16<64, false, false>, stream, usePdl,
                       msa, nullptr, lnS, lnO, wl, wr, mask, Lt16, Rt16, S, Sp, n, nullptr, nullptr, nullptr, scaleL, scaleR);
    }
  }
}

void tu_runFused(const half* Lt16, const half* Rt16, const half* wKMajor,
                 const float* bias, const float* norm, float* pair,
                 int n, int Sp, float down, float up, bool after,
                 cudaStream_t stream, bool usePdl,
                 bool use3Wg, unsigned* pvOvf) {
  static const int sms = [] { int dev, s; cudaGetDevice(&dev); cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev); return s; }();
  if (use3Wg) {
    static thread_local bool ready3 = false;
    if (!ready3) {
      cudaFuncSetAttribute(opm16Fused3WgK, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_FUSED3);
      ready3 = true;
    }
    const int np24 = ((n + 23) / 24) * 24;
    OpmFusedP p{};
    mkMap2d(&p.tmL, Lt16, (uint64_t)Sp, (uint64_t)(np24 / 8) * 256, 64, 64);
    mkMap2d(&p.tmR, Rt16, (uint64_t)Sp, (uint64_t)np24 * 32, 64, 128);
    mkMap2d(&p.tmW, wKMajor, 1024, 128, 64, 128);
    p.pair = reinterpret_cast<__nv_bfloat16*>(pair);
    p.norm = norm; p.bias = bias; p.pvOvf = pvOvf;
    p.n = n; p.Sp = Sp; p.nI = (n + 23) / 24; p.nJ = (n + 7) / 8;
    p.totalTiles = p.nI * p.nJ;
    p.down = down; p.up = up; p.after = after;
    const unsigned grid = (unsigned)std::min(p.totalTiles, sms);
    lf_tu::launchPdl(opm16Fused3WgK, dim3(grid), dim3(512), SMEM_FUSED3, stream, usePdl, p);
    return;
  }
  static thread_local bool ready = false;
  if (!ready) {
    cudaFuncSetAttribute(opm16FusedK<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_FUSED);
    ready = true;
  }
  const int np16 = (n + 15) & ~15;
  OpmFusedP p{};
  mkMap2d(&p.tmL, Lt16, (uint64_t)Sp, (uint64_t)(np16 / 8) * 256, 64, 64);
  mkMap2d(&p.tmR, Rt16, (uint64_t)Sp, (uint64_t)np16 * 32, 64, 128);
  mkMap2d(&p.tmW, wKMajor, 1024, 128, 64, 128);
  p.pair = reinterpret_cast<__nv_bfloat16*>(pair);
  p.norm = norm; p.bias = bias; p.pvOvf = nullptr;
  p.n = n; p.Sp = Sp; p.nI = (n + 15) / 16; p.nJ = (n + 7) / 8;
  p.totalTiles = p.nI * p.nJ;
  p.down = down; p.up = up; p.after = after;
  const unsigned grid = (unsigned)std::min(p.totalTiles, sms);
  lf_tu::launchPdl(opm16FusedK<false>, dim3(grid), dim3(384), SMEM_FUSED, stream, usePdl, p);
}

void tu_runIn8(const float* msa, const half* lnIn, const float* lnS, const float* lnO,
               const half* wl, const half* wr, const float* mask,
               uint8_t* Lt8, uint8_t* Rt8, int S, int Sp, int n, int Cm, float scale8,
               half* lnAtt, const float* lnS1, const float* lnO1,
               cudaStream_t stream, bool usePdl, int nPad) {
  static const bool init = [] {
    cudaFuncSetAttribute(inK16Tiled<64, false, true, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(inK16Tiled<64, false, false, true>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(inK16Tiled<128, true, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_IN16<128, true, false>);
    cudaFuncSetAttribute(inK16Tiled<192, true, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_IN16<192, true, false>);
    return true;
  }();
  (void)init;
  const int np = nPad > 0 ? nPad : ((n + 15) & ~15);
  const dim3 grid((unsigned)(np / 8), (unsigned)(Sp / 64));
  if (lnAtt && !lnIn && Cm == 64) {
    lf_tu::launchPdl(inK16Tiled<64, false, true, true>, grid, dim3(128), SMEM_IN16<64, false, true>, stream, usePdl,
                     msa, nullptr, lnS, lnO, wl, wr, mask, Lt8, Rt8, S, Sp, n, lnAtt, lnS1, lnO1, scale8, scale8);
  } else if (lnIn && Cm == 192) {
    lf_tu::launchPdl(inK16Tiled<192, true, false, true>, grid, dim3(128), SMEM_IN16<192, true, false>, stream, usePdl,
                     msa, lnIn, lnS, lnO, wl, wr, mask, Lt8, Rt8, S, Sp, n, nullptr, nullptr, nullptr, scale8, scale8);
  } else if (lnIn && Cm == 128) {
    lf_tu::launchPdl(inK16Tiled<128, true, false, true>, grid, dim3(128), SMEM_IN16<128, true, false>, stream, usePdl,
                     msa, lnIn, lnS, lnO, wl, wr, mask, Lt8, Rt8, S, Sp, n, nullptr, nullptr, nullptr, scale8, scale8);
  } else if (lnIn) {
    lf_tu::launchPdl(inK16Tiled<64, true, false, true>, grid, dim3(128), SMEM_IN16<64, true, false>, stream, usePdl,
                     msa, lnIn, lnS, lnO, wl, wr, mask, Lt8, Rt8, S, Sp, n, nullptr, nullptr, nullptr, scale8, scale8);
  } else {
    lf_tu::launchPdl(inK16Tiled<64, false, false, true>, grid, dim3(128), SMEM_IN16<64, false, false>, stream, usePdl,
                     msa, nullptr, lnS, lnO, wl, wr, mask, Lt8, Rt8, S, Sp, n, nullptr, nullptr, nullptr, scale8, scale8);
  }
}

void tu_runFused8(const uint8_t* Lt8, const uint8_t* Rt8, const half* wKMajor,
                  const float* bias, const float* norm, float* pair,
                  int n, int Sp, float down, float up, bool after,
                  cudaStream_t stream, bool usePdl) {
  static const int sms = [] { int dev, s; cudaGetDevice(&dev); cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev); return s; }();
  static thread_local bool ready8 = false;
  if (!ready8) {
    cudaFuncSetAttribute(opm16FusedK<true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_FUSED);
    ready8 = true;
  }
  const int np16 = (n + 15) & ~15;
  OpmFusedP p{};
  mkMap2d(&p.tmL, Lt8, (uint64_t)Sp, (uint64_t)(np16 / 8) * 256, 128, 64, true);
  mkMap2d(&p.tmR, Rt8, (uint64_t)Sp, (uint64_t)np16 * 32, 128, 128, true);
  mkMap2d(&p.tmW, wKMajor, 1024, 128, 64, 128, false);
  p.pair = reinterpret_cast<__nv_bfloat16*>(pair);
  p.norm = norm; p.bias = bias; p.pvOvf = nullptr;
  p.n = n; p.Sp = Sp; p.nI = (n + 15) / 16; p.nJ = (n + 7) / 8;
  p.totalTiles = p.nI * p.nJ;
  p.down = down; p.up = up; p.after = after;
  const unsigned grid = (unsigned)std::min(p.totalTiles, sms);
  lf_tu::launchPdl(opm16FusedK<true, false>, dim3(grid), dim3(384), SMEM_FUSED, stream, usePdl, p);
}

void tu_runFused8P8(const uint8_t* Lt8, const uint8_t* Rt8, const uint8_t* w8KMajor,
                    const float* bias, const float* norm, float* pair,
                    int n, int Sp, float down, float up, bool after,
                    cudaStream_t stream, bool usePdl, unsigned* pvOvf, bool use3Wg) {
  static const int sms = [] { int dev, s; cudaGetDevice(&dev); cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev); return s; }();
  if (use3Wg) {
    static thread_local bool ready8_3 = false;
    if (!ready8_3) {
      cudaFuncSetAttribute(opm8Fused3WgK, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_FUSED8_3);
      ready8_3 = true;
    }
    const int np24 = ((n + 23) / 24) * 24;
    OpmFusedP p{};
    mkMap2d(&p.tmL, Lt8, (uint64_t)Sp, (uint64_t)(np24 / 8) * 256, 128, 64, true);
    mkMap2d(&p.tmR, Rt8, (uint64_t)Sp, (uint64_t)np24 * 32, 128, 128, true);
    mkMap2d(&p.tmW, w8KMajor, 1024, 128, 128, 128, true);
    p.pair = reinterpret_cast<__nv_bfloat16*>(pair);
    p.norm = norm; p.bias = bias; p.pvOvf = pvOvf;
    p.n = n; p.Sp = Sp; p.nI = (n + 23) / 24; p.nJ = (n + 7) / 8;
    p.totalTiles = p.nI * p.nJ;
    p.down = down; p.up = up; p.after = after;
    const unsigned grid = (unsigned)std::min(p.totalTiles, sms);
    lf_tu::launchPdl(opm8Fused3WgK, dim3(grid), dim3(512), SMEM_FUSED8_3, stream, usePdl, p);
    return;
  }
  static thread_local bool ready8p8 = false;
  if (!ready8p8) {
    cudaFuncSetAttribute(opm16FusedK<true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_FUSED);
    ready8p8 = true;
  }
  const int np16 = (n + 15) & ~15;
  OpmFusedP p{};
  mkMap2d(&p.tmL, Lt8, (uint64_t)Sp, (uint64_t)(np16 / 8) * 256, 128, 64, true);
  mkMap2d(&p.tmR, Rt8, (uint64_t)Sp, (uint64_t)np16 * 32, 128, 128, true);
  mkMap2d(&p.tmW, w8KMajor, 1024, 128, 128, 128, true);
  p.pair = reinterpret_cast<__nv_bfloat16*>(pair);
  p.norm = norm; p.bias = bias; p.pvOvf = pvOvf;
  p.n = n; p.Sp = Sp; p.nI = (n + 15) / 16; p.nJ = (n + 7) / 8;
  p.totalTiles = p.nI * p.nJ;
  p.down = down; p.up = up; p.after = after;
  const unsigned grid = (unsigned)std::min(p.totalTiles, sms);
  lf_tu::launchPdl(opm16FusedK<true, true>, dim3(grid), dim3(384), SMEM_FUSED, stream, usePdl, p);
}

}  // namespace opmFused90
