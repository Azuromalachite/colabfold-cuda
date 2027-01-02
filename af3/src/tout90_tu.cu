// Separate translation unit for Hopper C=128 triangle-output kernels (tout90.cuh).
#include "af2_only.h"
#include "tu_common.cuh"
#include "tr90_ptx.cuh"
#define LF_GIN90 LF_TR90

namespace gout90 {
#if LF_TR90
template <int OFF, int SD = 1>
TR90_DEVI void mma128e8(float (&d)[64], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %68, %70;\nmov.b64 ds, {l, %69};\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, ds, 0, 1, 1;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]), "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]), "=f"(d[40]), "=f"(d[41]), "=f"(d[42]), "=f"(d[43]), "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47]), "=f"(d[48]), "=f"(d[49]), "=f"(d[50]), "=f"(d[51]), "=f"(d[52]), "=f"(d[53]), "=f"(d[54]), "=f"(d[55]), "=f"(d[56]), "=f"(d[57]), "=f"(d[58]), "=f"(d[59]), "=f"(d[60]), "=f"(d[61]), "=f"(d[62]), "=f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %68, %70;\nmov.b64 ds, {l, %69};\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, ds, 1, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  }
}
template <int OFF, int SD = 1>
TR90_DEVI void mma136e8(float (&d)[68], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %72, %74;\nmov.b64 ds, {l, %73};\n"
      "wgmma.mma_async.sync.aligned.m64n136k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67}, {%68,%69,%70,%71}, ds, 0, 1, 1;\n}\n"
      : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),
        "=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),
        "=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),
        "=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31]),
        "=f"(d[32]),"=f"(d[33]),"=f"(d[34]),"=f"(d[35]),"=f"(d[36]),"=f"(d[37]),"=f"(d[38]),"=f"(d[39]),
        "=f"(d[40]),"=f"(d[41]),"=f"(d[42]),"=f"(d[43]),"=f"(d[44]),"=f"(d[45]),"=f"(d[46]),"=f"(d[47]),
        "=f"(d[48]),"=f"(d[49]),"=f"(d[50]),"=f"(d[51]),"=f"(d[52]),"=f"(d[53]),"=f"(d[54]),"=f"(d[55]),
        "=f"(d[56]),"=f"(d[57]),"=f"(d[58]),"=f"(d[59]),"=f"(d[60]),"=f"(d[61]),"=f"(d[62]),"=f"(d[63]),
        "=f"(d[64]),"=f"(d[65]),"=f"(d[66]),"=f"(d[67])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(lo),"r"(hi),"n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %72, %74;\nmov.b64 ds, {l, %73};\n"
      "wgmma.mma_async.sync.aligned.m64n136k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67}, {%68,%69,%70,%71}, ds, 1, 1, 1;\n}\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
        "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
        "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
        "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
        "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
        "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
        "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
        "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),
        "+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(lo),"r"(hi),"n"(OFF >> 4));
  }
}
#endif
template <int OFF>
TR90_DEVI void mma128e8h(uint32_t (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, ds, 1, 1, 1;\n}\n"
    : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
      "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
      "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]),
      "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
template <int OFF>
TR90_DEVI void mma128e8hz(uint32_t (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, ds, 0, 1, 1;\n}\n"
    : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]),
      "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15]),
      "=r"(d[16]), "=r"(d[17]), "=r"(d[18]), "=r"(d[19]), "=r"(d[20]), "=r"(d[21]), "=r"(d[22]), "=r"(d[23]),
      "=r"(d[24]), "=r"(d[25]), "=r"(d[26]), "=r"(d[27]), "=r"(d[28]), "=r"(d[29]), "=r"(d[30]), "=r"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
}  // namespace gout90

#define LF_TOUT90_TU 1
#include "tout90.cuh"

namespace tout90 {
#if !LF_AF2_ONLY_ON
#include "touttin90h.cuh"
#include "toutgtin3wg.cuh"
#endif
}

namespace tout90 {
// A form of a kernel template named by a type: toutHotK<F<...>>() is its kernel. The forms folds launch by default are
// instantiated in tout90_hot_tu.cu alone (tout90_hot.h); every other form stays here.
// Also tag FTG. The hot-unit link uses toutHotK<FTG<...>>, not a direct ParamsTG parameter.
#if LF_AF2_TIN_PROD8
inline namespace incoming_prod8 {
#endif
template <bool K8, bool Q8, int LM = 0, bool K136 = false, int PACK_M = 0, bool HACC = false, bool GO_E8 = false, bool QKV_E8 = false, bool KV_RND = false, bool PROD_E8 = false, int R_ = 2, bool GO_H = false, bool RF3_TRIM = false, bool SEER = false>
struct FTG {
  using T = void (*)(ParamsTG);
  // The SEER, three-warpgroup and half-gate forms only exist packed.
  static constexpr int mode = LF_TOUTGIN_PACK && LM == 3 && !SEER && R_ == 2 && !GO_H ? 3 : PACK_M;
  static T k() { return toutGin90K<K8, Q8, LM, K136, mode, HACC, GO_E8, QKV_E8, KV_RND, PROD_E8, R_, GO_H, RF3_TRIM, SEER>; }
};
#if LF_AF2_TIN_PROD8
}  // namespace incoming_prod8
#endif
#if !LF_AF2_ONLY_ON
template <bool HACC = false, bool RF3_TRIM = false>
struct FTT3 {
  using T = void (*)(ParamsTT16_3);
  static T k() { return toutgTin90K16_3WG<HACC, RF3_TRIM>; }
};
#endif
template <bool EDGE, bool FOLD = false, bool HACC = false, bool OUT8 = false>
struct FTT16 {
  using T = void (*)(ParamsTT16);
  static T k() { return toutgTin90K16<EDGE, FOLD, HACC, OUT8>; }
};
#if !LF_AF2_ONLY_ON
template <int PROD_MODE>
struct FTT8H {
  using T = void (*)(ParamsTT8H);
  static T k() { return toutgTin90K8H<PROD_MODE>; }
};
#if LF_TT8H_DZ
template <int PROD_MODE>
struct FTT8HDz {
  using T = void (*)(ParamsTT8H);
  static T k() { return toutgTin90K8H<PROD_MODE, true>; }
};
#endif
#endif
template <class F> typename F::T toutHotK() { return F::k(); }
#include "tout90_hot.h"
#if !defined(LF_TOUT90_HOT)
#define TOUT90_HOT_EXTERN(F, ...) extern template F<__VA_ARGS__>::T toutHotK<F<__VA_ARGS__>>();
TOUT90_HOT_LIST(TOUT90_HOT_EXTERN)
#endif


#if !defined(LF_TOUT90_HOT)   // (the dispatch: tout90_tu.cu's only)
void tu_launchTout(int R, int NST, const Params& p, int sms, cudaStream_t stream) {
  // (cf-af2 --use-dropout comes here: its update goes to a buffer of its own, which the gated form does not take)
  if (R == 2 && NST == 2) {
    using LY = Lay<2, 2>;
    static LF_TLS bool a = false;
    lf_tu::setSmemOnce((tout90K<2, 2>), a, (size_t)LY::SMEM, "tout90::tout90K<2,2>");
    tout90K<2, 2><<<(unsigned)std::min((p.tiles + 1) / 2, sms), LY::NTHR, LY::SMEM, stream>>>(p);
  } else {
    using LY = Lay<4, 1>;
    static LF_TLS bool a = false;
    lf_tu::setSmemOnce((tout90K<4, 1>), a, (size_t)LY::SMEM, "tout90::tout90K<4,1>");
    tout90K<4, 1><<<(unsigned)std::min((p.tiles + 3) / 4, sms), LY::NTHR, LY::SMEM, stream>>>(p);
  }
}

void tu_launchToutG(int R, int NST, bool fold, const ParamsG& p, int sms, cudaStream_t stream, bool usePdl) {
  (void)R; (void)NST;
  using LY = LayG<2, 2>;
#if !defined(AF3_TOUTG_FAST) || AF3_TOUTG_FAST
  if (!fold) { fprintf(stderr, "tout90::tu_launchToutG: fold=false requires AF3_TOUTG_FAST=0\n"); std::exit(1); }
  static LF_TLS bool a1 = false;
  lf_tu::setSmemOnce((toutg90K<2, 2, true>), a1, (size_t)LY::SMEM, "tout90::toutg90K<F>");
  lf_tu::launchPdl((toutg90K<2, 2, true>), dim3((unsigned)std::min(p.tiles, sms)), dim3(LY::NTHR), (size_t)LY::SMEM, stream, usePdl, p);
#else
  static LF_TLS bool a0 = false, a1 = false;
  if (fold) {
    lf_tu::setSmemOnce((toutg90K<2, 2, true>), a1, (size_t)LY::SMEM, "tout90::toutg90K<F>");
    lf_tu::launchPdl((toutg90K<2, 2, true>), dim3((unsigned)std::min(p.tiles, sms)), dim3(LY::NTHR), (size_t)LY::SMEM, stream, usePdl, p);
  } else {
    lf_tu::setSmemOnce((toutg90K<2, 2, false>), a0, (size_t)LY::SMEM, "tout90::toutg90K");
    lf_tu::launchPdl((toutg90K<2, 2, false>), dim3((unsigned)std::min(p.tiles, sms)), dim3(LY::NTHR), (size_t)LY::SMEM, stream, usePdl, p);
  }
#endif
}

#ifndef LF_TOUT_R3
#define LF_TOUT_R3 1
#endif
#if defined(AF3_TOUTG_FAST) && !AF3_TOUTG_FAST
static constexpr bool TG_UNFOLDED = true;
#else
static constexpr bool TG_UNFOLDED = false;
#endif
// Separate instantiations keep each kernel's shared-memory setup flag private.
template <bool SEER>
static void launchToutGinImpl(bool k8q8, bool tgHacc, int lm, bool k136, bool goE8, bool qkvE8, const ParamsTG& p, unsigned grid, cudaStream_t stream, bool usePdl, bool prodE8) {
  const int pm = (p.kvPack && p.edgeTiles == 0) ? 2 : (p.edgeTiles == 0 ? 1 : 0);
  // Select before toutHotK so hot and ordinary units share one instantiation.
  // With no edge, p.tiles == p.bodyTiles and every tile takes the body path.
  // PROD_E8 requires a no-edge form even when unpacked. Keep its P1 below.
  constexpr int P1 = LF_TOUTGIN_EDGE == 1 || LF_TOUTGIN_PACK ? 0 : 1;
  constexpr int P1K = LF_TOUTGIN_EDGE == 2 ? 0 : P1;
  const unsigned grid3 = (unsigned)std::min((unsigned)((p.tiles + 2) / 3), grid);
  auto go = [&](auto kern, bool& a, const char* nm) {
    lf_tu::setSmemOnce(kern, a, (size_t)LayTG::SMEM, nm);
    lf_tu::launchPdl(kern, dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, stream, usePdl, p);
  };
  auto goE = [&](auto kern, bool& a, const char* nm) {
    lf_tu::setSmemOnce(kern, a, (size_t)LayTGE8::SMEM, nm);
    lf_tu::launchPdl(kern, dim3(grid), dim3(LayTGE8::NTHR), (size_t)LayTGE8::SMEM, stream, usePdl, p);
  };
  auto goQ = [&](auto kern, bool& a, const char* nm) {
    lf_tu::setSmemOnce(kern, a, (size_t)LayTGQ8::SMEM, nm);
    lf_tu::launchPdl(kern, dim3(grid), dim3(LayTGQ8::NTHR), (size_t)LayTGQ8::SMEM, stream, usePdl, p);
  };
  auto goQ3 = [&](auto kern, bool& a, const char* nm) {
    lf_tu::setSmemOnce(kern, a, (size_t)LayTGQ8R3::SMEM, nm);
    lf_tu::launchPdl(kern, dim3(grid3), dim3(LayTGQ8R3::NTHR), (size_t)LayTGQ8R3::SMEM, stream, usePdl, p);
  };
  // runGatedGin folds the layer norm into the weights (lm 3; an AF3_TOUTG_FAST=0 build: lm 0). 16-bit sums need --approx,
  // and --approx with lm 3 always takes K136.
  if ((!TG_UNFOLDED && lm != 3) || (lm == 3 && tgHacc && !k136)) {
    fprintf(stderr, "toutGin90K: no such form, k8q8=%d lm=%d tgHacc=%d k136=%d\n", (int)k8q8, lm, (int)tgHacc, (int)k136);
    std::exit(1);
  }
  // In 8 bits runGatedGin packs the gate's and the output's weights whenever the sums are 16-bit (packGoE8 cannot fail), and keys
  // with values are packed from 385 tokens alone (pv8tWillConsume, kv816PackWillConsume), where the query, key and value weights
  // are 8-bit ones and prodE8 takes three query tiles. The other combinations have no form.
  if (k8q8 && lm == 3 && ((tgHacc && !goE8) || (goE8 && pm == 2 && p.L < 385))) {
    fprintf(stderr, "toutGin90K: no such 8-bit form, L=%d tgHacc=%d goE8=%d pack=%d\n", p.L, (int)tgHacc, (int)goE8, pm);
    std::exit(1);
  }
#if LF_AF2_ONLY_ON
  // Nothing sets haccFlag() in cf-af2, so tgHacc (haccAllowed() / fl90::trunkHacc16()) is always false.
  if (tgHacc) {
    fprintf(stderr, "toutGin90K: tgHacc unavailable in LF_AF2_ONLY (rebuild with LF_AF2_ONLY=0)\n");
    std::exit(1);
  }
  (void)goE;
#endif
  const bool useR3 = LF_TOUT_R3 && (LF_TOUT_R3 >= 2 || p.L > 384);
  if (k8q8) {
    if (qkvE8 && lm == 3 && goE8) {
#if LF_TOUTGIN_HSUM && (!LF_AF2_ONLY_ON || !LF_AF2_TIN_PROD8)
      // (the gate's factor as a normal f16 number)
      if ((!LF_AF2_TIN_PROD8 || tgHacc) && pm == 2 && 32.f * p.e8hg >= 6.2e-5f) {
        if (prodE8 && useR3) { static LF_TLS bool a = false; goQ3(toutHotK<FTG<true, true, 3, true, 2, false, true, true, false, true, 3, true, false, SEER>>(), a, "tout90::toutGin90K8<3,P2,QE8,PE8,R3,GH>"); }
        else if (prodE8)     { static LF_TLS bool a = false; goQ(toutHotK<FTG<true, true, 3, true, 2, false, true, true, false, true, 2, true, false, SEER>>(), a, "tout90::toutGin90K8<3,P2,QE8,PE8,GH>"); }
        else                 { static LF_TLS bool a = false; goQ(toutHotK<FTG<true, true, 3, true, 2, false, true, true, false, false, 2, true, false, SEER>>(), a, "tout90::toutGin90K8<3,P2,QE8,GH>"); }
        return;
      }
#endif
      if (useR3 && prodE8 && pm == 2) {
        static LF_TLS bool a = false; goQ3(toutHotK<FTG<true, true, 3, true, 2, false, true, true, false, true, 3, false, false, SEER>>(), a, "tout90::toutGin90K8<3,P2,QE8,PE8,R3>");
        return;
      }
      if (prodE8) {
#if !LF_TOUT_R3
        if (pm == 2)      { static LF_TLS bool a = false; goQ(toutHotK<FTG<true, true, 3, true, 2, false, true, true, false, true, 2, false, false, SEER>>(), a, "tout90::toutGin90K8<3,P2,QE8,PE8>"); }
        else
#endif
        if (pm == 1)      { static LF_TLS bool a = false; goQ(toutHotK<FTG<true, true, 3, true, 1, false, true, true, false, true>>(), a, "tout90::toutGin90K8<3,P1,QE8,PE8>"); }
        else              { fprintf(stderr, "toutGin90K: prodE8 requires edgeTiles==0\n"); std::exit(1); }
        return;
      }
      if (pm == 2)      { static LF_TLS bool a = false; goQ(toutHotK<FTG<true, true, 3, true, 2, false, true, true, false, false, 2, false, false, SEER>>(), a, "tout90::toutGin90K8<3,P2,QE8>"); }
      else if (pm == 1) { static LF_TLS bool a = false; goQ(toutHotK<FTG<true, true, 3, true, P1K, false, true, true>>(), a, "tout90::toutGin90K8<3,P1,QE8>"); }
      else              { static LF_TLS bool a = false; goQ(toutHotK<FTG<true, true, 3, true, 0, false, true, true>>(), a, "tout90::toutGin90K8<3,QE8>"); }
      return;
    }
    if (k136 && lm == 3) {
      if (tgHacc) {
#if !LF_AF2_ONLY_ON
        if (pm == 1)      { static LF_TLS bool a = false; goE(toutHotK<FTG<true, true, 3, true, P1K, true, true>>(), a, "tout90::toutGin90K8<3,K136,P1,H,E8>"); }
        else              { static LF_TLS bool a = false; goE(toutHotK<FTG<true, true, 3, true, 0, true, true>>(), a, "tout90::toutGin90K8<3,K136,H,E8>"); }
#endif
      } else {
        if (goE8) { fprintf(stderr, "toutGin90K: goE8 packed without tgHacc\n"); std::exit(1); }
        if (pm == 2)      { static LF_TLS bool a = false; go(toutHotK<FTG<true, true, 3, true, 2, false, false, false, false, false, 2, false, false, SEER>>(), a, "tout90::toutGin90K8<3,K136,P2>"); }
        else if (pm == 1) { static LF_TLS bool a = false; go(toutHotK<FTG<true, true, 3, true, P1K>>(), a, "tout90::toutGin90K8<3,K136,P1>"); }
        else              { static LF_TLS bool a = false; go(toutHotK<FTG<true, true, 3, true, 0>>(), a, "tout90::toutGin90K8<3,K136>"); }
      }
    } else if (lm == 3) {
      if (goE8) { fprintf(stderr, "toutGin90K: goE8 packed without tgHacc\n"); std::exit(1); }
      if (pm == 2)      { static LF_TLS bool a = false; go(toutHotK<FTG<true, true, 3, false, 2>>(), a, "tout90::toutGin90K8<3,P2>"); }
      else if (pm == 1) { static LF_TLS bool a = false; go(toutHotK<FTG<true, true, 3, false, P1>>(), a, "tout90::toutGin90K8<3,P1>"); }
      else              { static LF_TLS bool a = false; go(toutHotK<FTG<true, true, 3, false, 0>>(), a, "tout90::toutGin90K8<3>"); }
    } else if constexpr (TG_UNFOLDED) {
      if (goE8) { fprintf(stderr, "toutGin90K: goE8 packed for lm==0\n"); std::exit(1); }
      static LF_TLS bool a = false; go(toutHotK<FTG<true, true, 0>>(), a, "tout90::toutGin90K8<0>");
    }
  } else {
    if (goE8) { fprintf(stderr, "toutGin90K: goE8 packed for 16b\n"); std::exit(1); }
    if (k136 && lm == 3) {
      static constexpr bool kvRnd = true;
      if (tgHacc) {
#if !LF_AF2_ONLY_ON
        if constexpr (kvRnd) {
          trim16::dispatch([&](auto trimTag) {
            constexpr bool RF3 = decltype(trimTag)::value;
#if LF_FL16_SP_SEER != 0
            if (pm == 2)      { static LF_TLS bool a = false; go(toutHotK<FTG<false, false, 3, true, 2, true, false, false, true, false, 2, false, RF3, SEER>>(), a, "tout90::toutGin90K16<3,K136,P2,H,R>"); }
#else
            if (pm == 2)      { static LF_TLS bool a = false; go(toutHotK<FTG<false, false, 3, true, 2, true, false, false, true, false, 2, false, RF3>>(), a, "tout90::toutGin90K16<3,K136,P2,H,R>"); }
#endif
            else if (pm == 1) { static LF_TLS bool a = false; go(toutHotK<FTG<false, false, 3, true, P1, true, false, false, true, false, 2, false, RF3>>(), a, "tout90::toutGin90K16<3,K136,P1,H,R>"); }
            else              { static LF_TLS bool a = false; go(toutHotK<FTG<false, false, 3, true, 0, true, false, false, true, false, 2, false, RF3>>(), a, "tout90::toutGin90K16<3,K136,H,R>"); }
          });
        } else {
          if (pm == 2)      { static LF_TLS bool a = false; go(toutHotK<FTG<false, false, 3, true, 2, true>>(), a, "tout90::toutGin90K16<3,K136,P2,H>"); }
          else if (pm == 1) { static LF_TLS bool a = false; go(toutHotK<FTG<false, false, 3, true, P1, true>>(), a, "tout90::toutGin90K16<3,K136,P1,H>"); }
          else              { static LF_TLS bool a = false; go(toutHotK<FTG<false, false, 3, true, 0, true>>(), a, "tout90::toutGin90K16<3,K136,H>"); }
        }
#endif
      } else {
#if LF_AF2_SEER16 != 0 && LF_FL16_SP_SEER != 0
        if (pm == 2)      { static LF_TLS bool a = false; go(toutHotK<FTG<false, false, 3, true, 2, false, false, false, false, false, 2, false, false, SEER>>(), a, "tout90::toutGin90K16<3,K136,P2>"); }
#else
        if (pm == 2)      { static LF_TLS bool a = false; go(toutHotK<FTG<false, false, 3, true, 2>>(), a, "tout90::toutGin90K16<3,K136,P2>"); }
#endif
        else if (pm == 1) { static LF_TLS bool a = false; go(toutHotK<FTG<false, false, 3, true, P1K>>(), a, "tout90::toutGin90K16<3,K136,P1>"); }
        else              { static LF_TLS bool a = false; go(toutHotK<FTG<false, false, 3, true, 0>>(), a, "tout90::toutGin90K16<3,K136>"); }
      }
    } else if (lm == 3) {
      if (pm == 2)      { static LF_TLS bool a = false; go(toutHotK<FTG<false, false, 3, false, 2>>(), a, "tout90::toutGin90K16<3,P2>"); }
      else if (pm == 1) { static LF_TLS bool a = false; go(toutHotK<FTG<false, false, 3, false, P1>>(), a, "tout90::toutGin90K16<3,P1>"); }
      else              { static LF_TLS bool a = false; go(toutHotK<FTG<false, false, 3, false, 0>>(), a, "tout90::toutGin90K16<3>"); }
    } else if constexpr (TG_UNFOLDED) {
      static LF_TLS bool a = false; go(toutHotK<FTG<false, false, 0>>(), a, "tout90::toutGin90K16<0>");
    }
  }
}

void tu_launchToutGin(bool k8q8, bool tgHacc, int lm, bool k136, bool goE8, bool qkvE8, const ParamsTG& p, unsigned grid, cudaStream_t stream, bool usePdl, bool prodE8) {
#if LF_FL_SP_SEER != 0 && (!defined(LF_FL_SP_PASSES) || LF_FL_SP_PASSES != 0)
  if (p.seerQ) return launchToutGinImpl<true>(k8q8, tgHacc, lm, k136, goE8, qkvE8, p, grid, stream, usePdl, prodE8);
#endif
  launchToutGinImpl<false>(k8q8, tgHacc, lm, k136, goE8, qkvE8, p, grid, stream, usePdl, prodE8);
}

void tu_launchToutTin16(bool useEdge, bool fold, bool ttHacc, const ParamsTT16& p, unsigned grid, cudaStream_t stream, bool usePdl, bool out8) {
  if (out8) {
    if (useEdge) {
      static LF_TLS bool a = false;
      lf_tu::setSmemOnce((toutHotK<FTT16<true, true, false, true>>()), a, (size_t)LayTT16::SMEM, "tout90::toutgTin90K16<E,F,O8>");
      lf_tu::launchPdl((toutHotK<FTT16<true, true, false, true>>()), dim3(grid), dim3(LayTT16::NTHR), (size_t)LayTT16::SMEM, stream, usePdl, p);
    } else {
      static LF_TLS bool a = false;
      lf_tu::setSmemOnce((toutHotK<FTT16<false, true, false, true>>()), a, (size_t)LayTT16::SMEM, "tout90::toutgTin90K16<F,O8>");
      lf_tu::launchPdl((toutHotK<FTT16<false, true, false, true>>()), dim3(grid), dim3(LayTT16::NTHR), (size_t)LayTT16::SMEM, stream, usePdl, p);
    }
    return;
  }
  if (useEdge) {
    if (fold && ttHacc) {
      static LF_TLS bool a = false;
      lf_tu::setSmemOnce((toutHotK<FTT16<true, true, true>>()), a, (size_t)LayTT16::SMEM, "tout90::toutgTin90K16<E,F,H>");
      lf_tu::launchPdl((toutHotK<FTT16<true, true, true>>()), dim3(grid), dim3(LayTT16::NTHR), (size_t)LayTT16::SMEM, stream, usePdl, p);
    } else if (fold) {
      static LF_TLS bool a = false;
      lf_tu::setSmemOnce((toutHotK<FTT16<true, true>>()), a, (size_t)LayTT16::SMEM, "tout90::toutgTin90K16<E,F>");
      lf_tu::launchPdl((toutHotK<FTT16<true, true>>()), dim3(grid), dim3(LayTT16::NTHR), (size_t)LayTT16::SMEM, stream, usePdl, p);
    } else {
#if !defined(AF3_TOUTG_FAST) || AF3_TOUTG_FAST
      fprintf(stderr, "tout90::tu_launchToutTin16: fold=false requires AF3_TOUTG_FAST=0\n");
      std::exit(1);
#else
      static LF_TLS bool a = false;
      lf_tu::setSmemOnce((toutHotK<FTT16<true, false>>()), a, (size_t)LayTT16::SMEM, "tout90::toutgTin90K16<E>");
      lf_tu::launchPdl((toutHotK<FTT16<true, false>>()), dim3(grid), dim3(LayTT16::NTHR), (size_t)LayTT16::SMEM, stream, usePdl, p);
#endif
    }
  } else {
    if (fold && ttHacc) {
      static LF_TLS bool a = false;
      lf_tu::setSmemOnce((toutHotK<FTT16<false, true, true>>()), a, (size_t)LayTT16::SMEM, "tout90::toutgTin90K16<F,H>");
      lf_tu::launchPdl((toutHotK<FTT16<false, true, true>>()), dim3(grid), dim3(LayTT16::NTHR), (size_t)LayTT16::SMEM, stream, usePdl, p);
    } else if (fold) {
      static LF_TLS bool a = false;
      lf_tu::setSmemOnce((toutHotK<FTT16<false, true>>()), a, (size_t)LayTT16::SMEM, "tout90::toutgTin90K16<F>");
      lf_tu::launchPdl((toutHotK<FTT16<false, true>>()), dim3(grid), dim3(LayTT16::NTHR), (size_t)LayTT16::SMEM, stream, usePdl, p);
    } else {
#if !defined(AF3_TOUTG_FAST) || AF3_TOUTG_FAST
      fprintf(stderr, "tout90::tu_launchToutTin16: fold=false requires AF3_TOUTG_FAST=0\n");
      std::exit(1);
#else
      static LF_TLS bool a = false;
      lf_tu::setSmemOnce((toutHotK<FTT16<false, false>>()), a, (size_t)LayTT16::SMEM, "tout90::toutgTin90K16");
      lf_tu::launchPdl((toutHotK<FTT16<false, false>>()), dim3(grid), dim3(LayTT16::NTHR), (size_t)LayTT16::SMEM, stream, usePdl, p);
#endif
    }
  }
}

void tu_launchToutTin16_3(const ParamsTT16_3& p, bool hacc, unsigned grid, cudaStream_t stream, bool usePdl) {
#if LF_AF2_ONLY_ON
  (void)p; (void)hacc; (void)grid; (void)stream; (void)usePdl;
  fprintf(stderr, "tout90: toutgTin90K16_3WG unavailable in LF_AF2_ONLY (rebuild with LF_AF2_ONLY=0)\n");
  std::exit(1);
#else
  using LY = LayTT16_3;
  auto go = [&](auto kern, bool& a, const char* name) {
    lf_tu::setSmemOnce(kern, a, (size_t)LY::SMEM, name);
    lf_tu::launchPdl(kern, dim3(grid), dim3(LY::NTHR), (size_t)LY::SMEM, stream, usePdl, p);
  };
  if (hacc) {
    trim16::dispatch([&](auto trimTag) {
      static LF_TLS bool a = false;
      go(toutHotK<FTT3<true, decltype(trimTag)::value>>(), a, "tout90::toutgTin90K16_3WG<H>");
    });
  } else {
    static LF_TLS bool a = false;
    go(toutHotK<FTT3<false>>(), a, "tout90::toutgTin90K16_3WG");
  }
#endif
}

#if !LF_AF2_ONLY_ON && LF_TT8H_DZ
// The calling grid's sms may have been set by a different GPU. Keep both
// the routing decision and the dynamic-smem attribute tied to this device.
struct TT8HDzDevice {
  int ordinal = -1, sms = 0;
  bool eligible = false, attr = false;
  bool ready() {
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); return false; }
    if (dev == ordinal) return eligible;
    int count = 0, sharedTables = 0;
    if (cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
        (tt8hDzAuto && count == 132 &&
         cudaDeviceGetAttribute(&sharedTables, cudaDevAttrPageableMemoryAccessUsesHostPageTables, dev) != cudaSuccess)) {
      cudaGetLastError();
      return false;
    }
    ordinal = dev;
    sms = count;
    attr = false;
    // The unbuffered form wins on GH200. An explicit DZ=1 keeps all
    // Hopper variants available for comparisons at the original cutoff.
    eligible = !tt8hDzAuto || (count == 132 && !sharedTables);
    return eligible;
  }
};
#endif
void tu_launchToutTin8H(int prodMode, const ParamsTT8H& p, int sms, cudaStream_t stream, bool usePdl) {
#if LF_AF2_ONLY_ON
  (void)prodMode; (void)p; (void)sms; (void)stream; (void)usePdl;
  fprintf(stderr, "tout90: toutgTin90K8H unavailable in LF_AF2_ONLY (rebuild with LF_AF2_ONLY=0)\n");
  std::exit(1);
#else
#if LF_TT8H_DZ
  static thread_local TT8HDzDevice device;
  if (prodMode == 2 && p.L >= 500 && device.ready()) {
    using LY = LayTT8HImpl<true>;
    const dim3 grid((unsigned)std::min((p.tiles + LY::R - 1) / LY::R, device.sms));
    auto fn = toutHotK<FTT8HDz<2>>();
    lf_tu::setSmemOnce(fn, device.attr, (size_t)LY::SMEM, "tout90::toutgTin90K8H<2,DZ>");
    lf_tu::launchPdl(fn, grid, dim3(LY::NTHR), (size_t)LY::SMEM, stream, usePdl, p);
    return;
  }
#endif
  using LY = LayTT8H;
  const dim3 grid((unsigned)std::min((p.tiles + LY::R - 1) / LY::R, sms));
  auto run = [&](auto mode, const char* name) {
    constexpr int PM = decltype(mode)::value;
    static LF_TLS bool a = false;
    lf_tu::setSmemOnce(toutHotK<FTT8H<PM>>(), a, (size_t)LY::SMEM, name);
    lf_tu::launchPdl(toutHotK<FTT8H<PM>>(), grid, dim3(LY::NTHR), (size_t)LY::SMEM, stream, usePdl, p);
  };
  if (prodMode == 2) run(std::integral_constant<int, 2>{}, "tout90::toutgTin90K8H<2>");
  else if (prodMode == 1) run(std::integral_constant<int, 1>{}, "tout90::toutgTin90K8H<1>");
  else run(std::integral_constant<int, 0>{}, "tout90::toutgTin90K8H<0>");
#endif
}

void tu_launchToutTin8(bool useEdge, bool goE8, const ParamsTT8& p, unsigned grid, cudaStream_t stream, bool usePdl, bool prodE8) {
#if !LF_AF2_ONLY_ON
  static const bool tt8Hacc = haccAllowed();
#endif
  const bool useR3 = LF_TOUT_R3 && (LF_TOUT_R3 >= 2 || p.L >= 512);
  const unsigned grid3 = (unsigned)std::min((unsigned)((p.tiles + 2) / 3), grid);
  if (useEdge) {
    if (prodE8) { fprintf(stderr, "toutgTin90K8: prodE8 requires !useEdge\n"); std::exit(1); }
    if (goE8) {
      static LF_TLS bool a = false;
      lf_tu::setSmemOnce((toutgTin90K8<true, false, true>), a, (size_t)LayTT8E8::SMEM, "tout90::toutgTin90K8<E,E8>");
      lf_tu::launchPdl((toutgTin90K8<true, false, true>), dim3(grid), dim3(LayTT8E8::NTHR), (size_t)LayTT8E8::SMEM, stream, usePdl, p);
#if LF_AF2_ONLY_ON
    } else {
      fprintf(stderr, "toutgTin90K8: non-goE8 form unavailable in LF_AF2_ONLY (rebuild with LF_AF2_ONLY=0)\n");
      std::exit(1);
    }
#else
    } else if (tt8Hacc) {
      static LF_TLS bool a = false;
      lf_tu::setSmemOnce((toutgTin90K8<true, true>), a, (size_t)LayTT8::SMEM, "tout90::toutgTin90K8<E,H>");
      lf_tu::launchPdl((toutgTin90K8<true, true>), dim3(grid), dim3(LayTT8::NTHR), (size_t)LayTT8::SMEM, stream, usePdl, p);
    } else {
      static LF_TLS bool a = false;
      lf_tu::setSmemOnce((toutgTin90K8<true>), a, (size_t)LayTT8::SMEM, "tout90::toutgTin90K8<E>");
      lf_tu::launchPdl((toutgTin90K8<true>), dim3(grid), dim3(LayTT8::NTHR), (size_t)LayTT8::SMEM, stream, usePdl, p);
    }
#endif
  } else {
    if (goE8 && prodE8) {
      if (useR3) {
        static LF_TLS bool a = false;
        lf_tu::setSmemOnce((toutgTin90K8<false, false, true, true, 3>), a, (size_t)LayTT8E8R3::SMEM, "tout90::toutgTin90K8<E8,PE8,R3>");
        lf_tu::launchPdl((toutgTin90K8<false, false, true, true, 3>), dim3(grid3), dim3(LayTT8E8R3::NTHR), (size_t)LayTT8E8R3::SMEM, stream, usePdl, p);
      } else {
        static LF_TLS bool a = false;
        lf_tu::setSmemOnce((toutgTin90K8<false, false, true, true>), a, (size_t)LayTT8E8::SMEM, "tout90::toutgTin90K8<E8,PE8>");
        lf_tu::launchPdl((toutgTin90K8<false, false, true, true>), dim3(grid), dim3(LayTT8E8::NTHR), (size_t)LayTT8E8::SMEM, stream, usePdl, p);
      }
    } else if (goE8) {
      static LF_TLS bool a = false;
      lf_tu::setSmemOnce((toutgTin90K8<false, false, true>), a, (size_t)LayTT8E8::SMEM, "tout90::toutgTin90K8<E8>");
      lf_tu::launchPdl((toutgTin90K8<false, false, true>), dim3(grid), dim3(LayTT8E8::NTHR), (size_t)LayTT8E8::SMEM, stream, usePdl, p);
#if LF_AF2_ONLY_ON
    } else {
      fprintf(stderr, "toutgTin90K8: non-goE8 form unavailable in LF_AF2_ONLY (rebuild with LF_AF2_ONLY=0)\n");
      std::exit(1);
    }
#else
    } else if (tt8Hacc) {
      static LF_TLS bool a = false;
      lf_tu::setSmemOnce((toutgTin90K8<false, true>), a, (size_t)LayTT8::SMEM, "tout90::toutgTin90K8<H>");
      lf_tu::launchPdl((toutgTin90K8<false, true>), dim3(grid), dim3(LayTT8::NTHR), (size_t)LayTT8::SMEM, stream, usePdl, p);
    } else {
      static LF_TLS bool a = false;
      lf_tu::setSmemOnce((toutgTin90K8<false>), a, (size_t)LayTT8::SMEM, "tout90::toutgTin90K8");
      lf_tu::launchPdl((toutgTin90K8<false>), dim3(grid), dim3(LayTT8::NTHR), (size_t)LayTT8::SMEM, stream, usePdl, p);
    }
#endif
  }
}

#endif
}  // namespace tout90
