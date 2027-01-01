// Separate translation unit for Hopper C=128 grid-out / goutTrans / goutgGin kernels (gout90.cuh + goutggin90.cuh).
#include "af2_only.h"
#if LF_AF2_ONLY_ON && defined(LF_GOUT90_SPLIT_GIN)
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
namespace gout90 {
struct ParamsGG;
struct ParamsGGE;
void tu_launchGoutGin(bool, bool, bool, bool, bool, bool, bool, bool, bool, bool, bool,
                      const ParamsGG*, const ParamsGGE*, unsigned, cudaStream_t, bool, bool) {
  fprintf(stderr, "gout90: unbiased goutgGin unavailable in LF_AF2_ONLY\n");
  std::exit(1);
}
}  // namespace gout90
#else
#include "tu_common.cuh"
#include "tr90_ptx.cuh"
#define LF_GIN90 LF_TR90

namespace tr90 {
constexpr int C = 128, I = 512, BM = 128, BH = 64, NHC = I / BH, KS = C / 16;
}

namespace gin90 {
#if LF_GIN90
template <int OFFA, int OFFB, int SD = 1>
__device__ __forceinline__ void mmaSS(float (&d)[64], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %64, %68;\nadd.u32 lb, %66, %69;\n"
      "mov.b64 da, {la, %65};\nmov.b64 db, {lb, %67};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, da, db, 0, 1, 1, 0, 0;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]), "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]), "=f"(d[40]), "=f"(d[41]), "=f"(d[42]), "=f"(d[43]), "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47]), "=f"(d[48]), "=f"(d[49]), "=f"(d[50]), "=f"(d[51]), "=f"(d[52]), "=f"(d[53]), "=f"(d[54]), "=f"(d[55]), "=f"(d[56]), "=f"(d[57]), "=f"(d[58]), "=f"(d[59]), "=f"(d[60]), "=f"(d[61]), "=f"(d[62]), "=f"(d[63])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %64, %68;\nadd.u32 lb, %66, %69;\n"
      "mov.b64 da, {la, %65};\nmov.b64 db, {lb, %67};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, da, db, 1, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  }
}
#endif
}  // namespace gin90

#define LF_GOUT90_TU 1
#include "gout90.cuh"

namespace gout90 {
// A form of a kernel template named by a type: goutHotK<F<...>>() is its kernel. The forms folds launch by default are
// instantiated in gout90_hot_tu.cu alone (gout90_hot.h); every other form stays here.
template <bool K8, bool Q8, typename PT = ParamsGG, bool SM = false, bool FOLD = false, bool DYN = false, bool HACC = false, bool K136 = false, bool PACKED = false, bool GO_E8 = false, int RW = 2, bool QKV_E8 = false, bool KV_RND = false, bool X_E8 = false, bool RF3_TRIM = false, bool SEER = false>
struct FGG {
  using T = void (*)(PT);
  static T k() { return goutgGin90K<K8, Q8, PT, SM, FOLD, DYN, HACC, K136, PACKED, GO_E8, RW, QKV_E8, KV_RND, X_E8, RF3_TRIM, SEER>; }
};
template <bool RELU, typename PT = ParamsT, bool E8 = false, bool OPT = false, bool WPACK = false, bool FOLD = false, bool HACC_W2 = false>
struct FT90 {
  using T = void (*)(PT);
  static T k() { return goutTrans90K<RELU, PT, E8, OPT, WPACK, FOLD, HACC_W2>; }
};
template <typename PT, bool AB = false, bool W1H = false, bool GO_E8 = false, bool W2RES = false, bool X_E8 = false>
struct FT3 {
  using T = void (*)(PT);
  static T k() { return goutTrans3K<PT, AB, W1H, GO_E8, W2RES, X_E8>; }
};
template <typename PT, bool HACC_W2 = false, bool PP3 = false, bool KEEP_Y = false, bool RF3_TRIM = false, bool X8 = false>
struct FT3F {
  using T = void (*)(PT);
  static T k() { return goutTrans3F16K<PT, HACC_W2, PP3, KEEP_Y, RF3_TRIM, X8>; }
};
template <int RG, int NS>
struct FG90 {
  using T = void (*)(ParamsG);
  static T k() { return goutg90K<RG, NS>; }
};
constexpr bool GG_DYN = !LF_GG_DYN_RUN;      // (the edge forms with a shared tile counter: goutggin90.cuh)
template <class F> typename F::T goutHotK() { return F::k(); }
#include "gout90_hot.h"
#if !defined(LF_GOUT90_HOT)
#define GOUT90_HOT_EXTERN(F, ...) extern template F<__VA_ARGS__>::T goutHotK<F<__VA_ARGS__>>();
GOUT90_HOT_LIST(GOUT90_HOT_EXTERN)
#endif


#if !defined(LF_GOUT90_HOT)   // (the dispatch: split across gout90_tu.cu, gout90_bias_tu.cu, gout90_gin_tu.cu, gout90_gin_bias_tu.cu)
// A rectangular grid needs no edge maps. Only promote its launch parameter
// when the kernel can use the existing body loop for every tile. Keep the
// bias type (and therefore its rounding) identical on the two routes.
template <bool SHARE, class Base, class Edge, class PT>
static decltype(auto) goutEdgeParams(const PT& src, int bodyTiles) {
  if constexpr (!SHARE || std::is_base_of_v<Edge, PT>) {
    return (src);
  } else {
    using P = std::conditional_t<gridbias90::biased<PT>, gridbias90::Params<Edge>, Edge>;
    P q{};
    static_cast<Base&>(q) = src;
    q.bodyTiles = bodyTiles;
    if constexpr (gridbias90::biased<PT>) {
      static_assert(P::oneLayout());
      q.gateBias = src.gateBias;
      q.outBias = src.outBias;
    }
    return q;
  }
}

#if !defined(LF_GOUT90_SPLIT_BIAS) && !defined(LF_GOUT90_SPLIT_GIN) && !defined(LF_GOUT90_SPLIT_GIN_BIAS)
void tu_launchGout(const Params& p, int sms, cudaStream_t stream) {
  static LF_TLS bool a = false;
  lf_tu::setSmemOnce(gout90K, a, (size_t)SMEM, "gout90::gout90K");
  gout90K<<<(unsigned)std::min((p.tiles + R - 1) / R, sms), NTHR, SMEM, stream>>>(p);
}

void tu_launchGoutGate(const ParamsG& p, int sms, cudaStream_t stream) {
  using L = LayG<3, 5>;
  static LF_TLS bool a = false;
  lf_tu::setSmemOnce((goutHotK<FG90<3, 5>>()), a, (size_t)L::SMEM, "gout90::goutg90K<3,5>");
  goutHotK<FG90<3, 5>>()<<<(unsigned)std::min(p.tiles, sms), L::NTHR, L::SMEM, stream>>>(p);
}
#endif

#if !defined(LF_GOUT90_SPLIT_GIN) && !defined(LF_GOUT90_SPLIT_GIN_BIAS)
template <class PT>
static void launchGoutTransImpl(bool use3, bool ab3, bool w1h, bool goE8, int kind, const PT& p, int sms, cudaStream_t stream, bool usePdl, bool gatherE8) {
  if (use3) {
#if LF_GOUT3_RELU_E8
    // ReLU (kind 2) reads qb and ob directly from ParamsT, also on the edge.
    if constexpr (!gridbias90::biased<PT>) {
      if (kind == 2) {
        static LF_TLS bool attr = false;
        lf_tu::setSmemOnce(goutTrans3ReluE8K<PT>, attr, (size_t)LayT3::SMEM, "gout90::goutTrans3ReluE8K");
        lf_tu::launchPdl(goutTrans3ReluE8K<PT>, dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, stream, usePdl, p);
        return;
      }
    }
#endif
#if LF_GOUT3_RELU_F16
    if constexpr (!gridbias90::biased<PT>) {
      if (kind == 3) {
#if LF_GT3_RELU_HACC
        if (p.hacc) {
          static LF_TLS bool attrFH = false;
          lf_tu::setSmemOnce(goutTrans3ReluF16HaccK<PT>, attrFH, (size_t)LayT3::SMEM, "gout90::goutTrans3ReluF16HaccK");
          lf_tu::launchPdl(goutTrans3ReluF16HaccK<PT>, dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, stream, usePdl, p);
          return;
        }
#endif
        static LF_TLS bool attrF = false;
        lf_tu::setSmemOnce(goutTrans3ReluF16K<PT>, attrF, (size_t)LayT3::SMEM, "gout90::goutTrans3ReluF16K");
        lf_tu::launchPdl(goutTrans3ReluF16K<PT>, dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, stream, usePdl, p);
        return;
      }
    }
#endif
    if constexpr (LF_AF2_ONLY_ON) {
      fprintf(stderr, "goutTrans3K: SwiGLU unavailable in LF_AF2_ONLY\n");
      std::exit(1);
    } else {
      if (ab3) {
        // All valid t satisfy t < p.tiles. Setting bodyTiles to that
        // bound keeps both producer and consumers off the unused edge maps.
        const auto& p3 = goutEdgeParams<LF_GT3_EDGE, ParamsT, ParamsTE>(p, p.tiles);
        using PT3 = std::decay_t<decltype(p3)>;
        if (goE8) {
          static constexpr int w2ResEnv = 1;
          if constexpr (w2ResEnv != 0) {
            if (w1h) {
              if (gatherE8) {
                static LF_TLS bool ahewx = false;
                lf_tu::setSmemOnce((goutHotK<FT3<PT3, true, true, true, true, true>>()), ahewx, (size_t)LayT3W2::SMEM, "gout90::goutTrans3K<AB,W1H,E8,W2R,XE8>");
                lf_tu::launchPdl((goutHotK<FT3<PT3, true, true, true, true, true>>()), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3W2::NTHR), (size_t)LayT3W2::SMEM, stream, usePdl, p3);
                return;
              }
              static LF_TLS bool ahew = false;
              lf_tu::setSmemOnce((goutHotK<FT3<PT3, true, true, true, true>>()), ahew, (size_t)LayT3W2::SMEM, "gout90::goutTrans3K<AB,W1H,E8,W2R>");
              lf_tu::launchPdl((goutHotK<FT3<PT3, true, true, true, true>>()), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3W2::NTHR), (size_t)LayT3W2::SMEM, stream, usePdl, p3);
            } else {
              if (gatherE8) {
                static LF_TLS bool aewx = false;
                lf_tu::setSmemOnce((goutHotK<FT3<PT3, true, false, true, true, true>>()), aewx, (size_t)LayT3W2::SMEM, "gout90::goutTrans3K<AB,E8,W2R,XE8>");
                lf_tu::launchPdl((goutHotK<FT3<PT3, true, false, true, true, true>>()), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3W2::NTHR), (size_t)LayT3W2::SMEM, stream, usePdl, p3);
                return;
              }
              static LF_TLS bool aew = false;
              lf_tu::setSmemOnce((goutHotK<FT3<PT3, true, false, true, true>>()), aew, (size_t)LayT3W2::SMEM, "gout90::goutTrans3K<AB,E8,W2R>");
              lf_tu::launchPdl((goutHotK<FT3<PT3, true, false, true, true>>()), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3W2::NTHR), (size_t)LayT3W2::SMEM, stream, usePdl, p3);
            }
          } else if (w1h) {
            if (gatherE8) { fprintf(stderr, "goutTrans3K: gatherE8 requires w2Res\n"); std::exit(1); }
            static LF_TLS bool ahe = false;
            lf_tu::setSmemOnce((goutHotK<FT3<PT3, true, true, true>>()), ahe, (size_t)LayT3E8::SMEM, "gout90::goutTrans3K<AB,W1H,E8>");
            lf_tu::launchPdl((goutHotK<FT3<PT3, true, true, true>>()), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3E8::NTHR), (size_t)LayT3E8::SMEM, stream, usePdl, p3);
          } else {
            if (gatherE8) { fprintf(stderr, "goutTrans3K: gatherE8 requires w2Res && w1h\n"); std::exit(1); }
            static LF_TLS bool ae = false;
            lf_tu::setSmemOnce((goutHotK<FT3<PT3, true, false, true>>()), ae, (size_t)LayT3E8::SMEM, "gout90::goutTrans3K<AB,E8>");
            lf_tu::launchPdl((goutHotK<FT3<PT3, true, false, true>>()), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3E8::NTHR), (size_t)LayT3E8::SMEM, stream, usePdl, p3);
          }
        } else if (w1h) {
          if (gatherE8) { fprintf(stderr, "goutTrans3K: gatherE8 requires goE8\n"); std::exit(1); }
          static LF_TLS bool ah = false;
          lf_tu::setSmemOnce((goutHotK<FT3<PT3, true, true>>()), ah, (size_t)LayT3::SMEM, "gout90::goutTrans3K<AB,W1H>");
          lf_tu::launchPdl((goutHotK<FT3<PT3, true, true>>()), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, stream, usePdl, p3);
        } else {
          if (gatherE8) { fprintf(stderr, "goutTrans3K: gatherE8 requires goE8\n"); std::exit(1); }
          static LF_TLS bool a = false;
          lf_tu::setSmemOnce((goutHotK<FT3<PT3, true>>()), a, (size_t)LayT3::SMEM, "gout90::goutTrans3K<AB>");
          lf_tu::launchPdl((goutHotK<FT3<PT3, true>>()), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, stream, usePdl, p3);
        }
      } else {
        // runGateTrans always passes gt3Ab() == true here. The ReLU cases returned above.
        fprintf(stderr, "goutTrans3K: no SwiGLU form without AB\n"); std::exit(1);
      }
    }
    return;
  }
  if (goE8) { fprintf(stderr, "goutTrans90K: goE8 packed without use3\n"); std::exit(1); }
#if !(LF_O16_COL_BYTES && (LF_O16_BYTES == 1))
  if (gatherE8) { fprintf(stderr, "goutTrans90K: gatherE8 packed without use3\n"); std::exit(1); }
#endif
  static LF_TLS bool a1 = false, a1h = false, a2 = false, a3 = false, a4 = false;
  static const int gt3F16Env = -1;
  const bool useGt3F16 = (gt3F16Env > 0) || (gt3F16Env < 0 && (p.three || (sms > 114 ? p.tiles >= 3000 : p.tiles >= 4500)));
#if !LF_AF2_ONLY_ON
#if LF_GT3F16_BIAS && LF_GRIDBIAS90_FAST
  if constexpr (gridbias90::biased<PT>) {
    if (kind == 3 && p.hacc && useGt3F16) {
      if (gatherE8) { fprintf(stderr, "goutTrans3F16K<bias>: gatherE8 unsupported\n"); std::exit(1); }
      PT p3 = p;
      p3.pairs = (p.tiles + LayT3::NCWG - 1) / LayT3::NCWG;
      p3.narrow = gt3Narrow(p.tiles, sms);
#if LF_RF3_GT3_HACC
      if (RF3_GT3_HACC_MODEL) {
        trim16::dispatch([&](auto trimTag) {
          constexpr bool RF3 = decltype(trimTag)::value;
          static LF_TLS bool a3fbh = false;
          lf_tu::setSmemOnce((goutTrans3F16K<PT, true, true, false, RF3, false>), a3fbh, (size_t)LayT3::SMEM, "gout90::goutTrans3F16K<bias,H,PP>");
          lf_tu::launchPdl((goutTrans3F16K<PT, true, true, false, RF3, false>), dim3((unsigned)std::min(p3.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, stream, usePdl, p3);
        });
        return;
      }
#endif
      static LF_TLS bool a3fb = false;
      lf_tu::setSmemOnce((goutTrans3F16K<PT, false, true, false, false, false>), a3fb, (size_t)LayT3::SMEM, "gout90::goutTrans3F16K<bias,F32,PP>");
      lf_tu::launchPdl((goutTrans3F16K<PT, false, true, false, false, false>), dim3((unsigned)std::min(p3.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, stream, usePdl, p3);
      return;
    }
  }
#endif
  if constexpr (!gridbias90::biased<PT>) {
    if (kind == 3 && p.hacc && useGt3F16) {
      PT p3 = p;
      p3.pairs = (p.tiles + LayT3::NCWG - 1) / LayT3::NCWG;
      p3.narrow = gt3Narrow(p.tiles, sms);
      trim16::dispatch([&](auto trimTag) {
        constexpr bool RF3 = decltype(trimTag)::value;
#if LF_O16_COL_BYTES && (LF_O16_BYTES == 1)
        if (gatherE8) {
          static LF_TLS bool a3fh_pp_x8 = false;
          lf_tu::setSmemOnce((goutHotK<FT3F<PT, true, true, false, RF3, true>>()), a3fh_pp_x8, (size_t)LayT3::SMEM, "gout90::goutTrans3F16K<H,PP,X8>");
          lf_tu::launchPdl((goutHotK<FT3F<PT, true, true, false, RF3, true>>()), dim3((unsigned)std::min(p3.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, stream, usePdl, p3);
          return;
        }
#endif
        static LF_TLS bool a3fh_pp = false;
        lf_tu::setSmemOnce((goutHotK<FT3F<PT, true, true, false, RF3, false>>()), a3fh_pp, (size_t)LayT3::SMEM, "gout90::goutTrans3F16K<H,PP>");
        lf_tu::launchPdl((goutHotK<FT3F<PT, true, true, false, RF3, false>>()), dim3((unsigned)std::min(p3.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, stream, usePdl, p3);
      });
      return;
    }
  }
#else
  (void)useGt3F16; (void)a1; (void)a1h; (void)a3; (void)a4;
#endif
  if (gatherE8) { fprintf(stderr, "goutTrans90K: gatherE8 packed without use3/goutTrans3F16K\n"); std::exit(1); }
  // Promote only after the F16 three-warpgroup returns. GT_HALF on
  // E8 uses the edge schedule (same four W2 MMAs in two commit groups).
  constexpr bool share90 = LF_GT90_EDGE == 1 || (LF_GT90_EDGE == 2 && !gridbias90::biased<PT>);
  const auto& p90 = goutEdgeParams<share90, ParamsT, ParamsTE>(p, p.tiles);
  using PT90 = std::decay_t<decltype(p90)>;
  auto go = [&](auto kern, bool& attr) {
    lf_tu::setSmemOnce(kern, attr, (size_t)LayT::SMEM, "gout90::goutTrans90K");
    lf_tu::launchPdl(kern, dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT::NTHR), (size_t)LayT::SMEM, stream, usePdl, p90);
  };
  if constexpr (LF_AF2_ONLY_ON) {
    if (kind == 2) { go(goutHotK<FT90<true, PT90, false, false, false, false>>(), a2); }
    else { fprintf(stderr, "goutTrans90K: non-ReLU kind %d unavailable in LF_AF2_ONLY\n", kind); std::exit(1); }
  } else {
    switch (kind) {
      // runGateTrans: on Hopper every gate or output bias goes through gridbias90 (LF_RF3_FUSE), so a transition other than
      // ReLU always has gtOpt: no kind 0 or 6. Kind 5 would be gtOpt without gtWpack = gtOpt && !e8, kind 4 gtWpack without
      // gtFold = GT_ALU && gtWpack: neither exists.
      case 0:
        if constexpr (gridbias90::biased<PT> || LF_RF3_FUSE) {
          fprintf(stderr, "goutTrans90K: E8 requires gtOpt\n"); std::exit(1);
        } else {
          static LF_TLS bool a0 = false;
          go(goutHotK<FT90<false, PT90, true, false, false, false>>(), a0);
        }
        break;
      case 1: if (w1h) go(goutHotK<FT90<false, PT90, true, true, false, false, true>>(), a1h); else go(goutHotK<FT90<false, PT90, true, true, false, false>>(), a1); break;
      case 2: go(goutHotK<FT90<true,  PT90, false, false, false, false>>(), a2); break;
      case 3: go(goutHotK<FT90<false, PT90, false, true,  true,  true >>(), a3); break;
      case 4:
        if constexpr (GT_ALU) { fprintf(stderr, "goutTrans90K: packed weights without the fold\n"); std::exit(1); }
        else go(goutHotK<FT90<false, PT90, false, true,  true,  false>>(), a4);
        break;
      case 6:
        if constexpr (gridbias90::biased<PT> || LF_RF3_FUSE) {
          fprintf(stderr, "goutTrans90K: non-ReLU requires gtOpt\n"); std::exit(1);
        } else {
          static LF_TLS bool a6 = false;
          go(goutHotK<FT90<false, PT90, false, false, false, false>>(), a6);
        }
        break;
      default: fprintf(stderr, "goutTrans90K: unsupported kind %d\n", kind); std::exit(1);
    }
  }
}

#if !defined(LF_GOUT90_SPLIT_BIAS)
void tu_launchGoutTrans(bool useEdge, bool use3, bool ab3, bool w1h, bool goE8, int kind, const ParamsT* pt, const ParamsTE* pte,
                        int sms, cudaStream_t stream, bool usePdl, bool gatherE8) {
  if (useEdge) launchGoutTransImpl(use3, ab3, w1h, goE8, kind, *pte, sms, stream, usePdl, gatherE8);
  else         launchGoutTransImpl(use3, ab3, w1h, goE8, kind, *pt,  sms, stream, usePdl, gatherE8);
}

#if LF_GT3_TIN8
void tu_launchGoutTransTin(bool useEdge, bool gatherE8, const ParamsTTin8* pt, const ParamsTTin8E* pte,
                           int sms, cudaStream_t stream, bool usePdl) {
#if LF_AF2_ONLY_ON
  (void)useEdge; (void)gatherE8; (void)pt; (void)pte; (void)sms; (void)stream; (void)usePdl;
  fprintf(stderr, "gout90: goutTransTin unavailable in LF_AF2_ONLY\n"); std::exit(1);
#else
  if (useEdge) {
    if (gatherE8) {
      static LF_TLS bool a = false;
      lf_tu::setSmemOnce((goutTrans3TinK<ParamsTTin8E, true>), a, (size_t)LayT3W2::SMEM, "gout90::goutTrans3TinK<edge,XE8>");
      lf_tu::launchPdl((goutTrans3TinK<ParamsTTin8E, true>), dim3((unsigned)std::min(pte->pairs, sms)), dim3(LayT3W2::NTHR), (size_t)LayT3W2::SMEM, stream, usePdl, *pte);
    } else {
      static LF_TLS bool a = false;
      lf_tu::setSmemOnce((goutTrans3TinK<ParamsTTin8E, false>), a, (size_t)LayT3W2::SMEM, "gout90::goutTrans3TinK<edge>");
      lf_tu::launchPdl((goutTrans3TinK<ParamsTTin8E, false>), dim3((unsigned)std::min(pte->pairs, sms)), dim3(LayT3W2::NTHR), (size_t)LayT3W2::SMEM, stream, usePdl, *pte);
    }
  } else {
    if (gatherE8) {
      static LF_TLS bool a = false;
      lf_tu::setSmemOnce((goutTrans3TinK<ParamsTTin8, true>), a, (size_t)LayT3W2::SMEM, "gout90::goutTrans3TinK<XE8>");
      lf_tu::launchPdl((goutTrans3TinK<ParamsTTin8, true>), dim3((unsigned)std::min(pt->pairs, sms)), dim3(LayT3W2::NTHR), (size_t)LayT3W2::SMEM, stream, usePdl, *pt);
    } else {
      static LF_TLS bool a = false;
      lf_tu::setSmemOnce((goutTrans3TinK<ParamsTTin8, false>), a, (size_t)LayT3W2::SMEM, "gout90::goutTrans3TinK");
      lf_tu::launchPdl((goutTrans3TinK<ParamsTTin8, false>), dim3((unsigned)std::min(pt->pairs, sms)), dim3(LayT3W2::NTHR), (size_t)LayT3W2::SMEM, stream, usePdl, *pt);
    }
  }
#endif
}
#endif
#if LF_ROWCOL8
void tu_launchGoutTransBoth(bool useEdge, bool fuseTin, const ParamsTTin8Both* pt, const ParamsTTin8BothE* pte,
                            int sms, cudaStream_t stream, bool usePdl) {
#if LF_AF2_ONLY_ON
  (void)useEdge; (void)fuseTin; (void)pt; (void)pte; (void)sms; (void)stream; (void)usePdl;
  fprintf(stderr, "gout90: goutTransBoth unavailable in LF_AF2_ONLY\n"); std::exit(1);
#else
  if (useEdge) {
    if (fuseTin) {
      static LF_TLS bool a = false;
      lf_tu::setSmemOnce((goutTrans3BothK<ParamsTTin8BothE, true>), a, (size_t)LayT3W2::SMEM, "gout90::goutTrans3BothK<edge,TIN>");
      lf_tu::launchPdl((goutTrans3BothK<ParamsTTin8BothE, true>), dim3((unsigned)std::min(pte->pairs, sms)), dim3(LayT3W2::NTHR), (size_t)LayT3W2::SMEM, stream, usePdl, *pte);
    } else {
      static LF_TLS bool a = false;
      lf_tu::setSmemOnce((goutTrans3BothK<ParamsTTin8BothE, false>), a, (size_t)LayT3W2::SMEM, "gout90::goutTrans3BothK<edge>");
      lf_tu::launchPdl((goutTrans3BothK<ParamsTTin8BothE, false>), dim3((unsigned)std::min(pte->pairs, sms)), dim3(LayT3W2::NTHR), (size_t)LayT3W2::SMEM, stream, usePdl, *pte);
    }
  } else {
    if (fuseTin) {
      static LF_TLS bool a = false;
      lf_tu::setSmemOnce((goutTrans3BothK<ParamsTTin8Both, true>), a, (size_t)LayT3W2::SMEM, "gout90::goutTrans3BothK<TIN>");
      lf_tu::launchPdl((goutTrans3BothK<ParamsTTin8Both, true>), dim3((unsigned)std::min(pt->pairs, sms)), dim3(LayT3W2::NTHR), (size_t)LayT3W2::SMEM, stream, usePdl, *pt);
    } else {
      static LF_TLS bool a = false;
      lf_tu::setSmemOnce((goutTrans3BothK<ParamsTTin8Both, false>), a, (size_t)LayT3W2::SMEM, "gout90::goutTrans3BothK");
      lf_tu::launchPdl((goutTrans3BothK<ParamsTTin8Both, false>), dim3((unsigned)std::min(pt->pairs, sms)), dim3(LayT3W2::NTHR), (size_t)LayT3W2::SMEM, stream, usePdl, *pt);
    }
  }
#endif
}
void tu_launchGinColOnly(const ParamsGG* pg, unsigned grid, cudaStream_t stream, bool usePdl) {
#if LF_AF2_ONLY_ON
  (void)pg; (void)grid; (void)stream; (void)usePdl;
  fprintf(stderr, "gout90: ginColOnly unavailable in LF_AF2_ONLY\n"); std::exit(1);
#else
#if LF_FL_SP_SEER != 0
  if (pg->seerQ != nullptr) {
    static LF_TLS bool aS = false;
    lf_tu::setSmemOnce((ginColOnly90K<true>), aS, (size_t)LayGC8::SMEM, "gout90::ginColOnly90K<SEER>");
    lf_tu::launchPdl((ginColOnly90K<true>), dim3(grid), dim3(LayGC8::NTHR), (size_t)LayGC8::SMEM, stream, usePdl, *pg);
    return;
  }
#endif
  static LF_TLS bool a = false;
  lf_tu::setSmemOnce((ginColOnly90K<false>), a, (size_t)LayGC8::SMEM, "gout90::ginColOnly90K");
  lf_tu::launchPdl((ginColOnly90K<false>), dim3(grid), dim3(LayGC8::NTHR), (size_t)LayGC8::SMEM, stream, usePdl, *pg);
#endif
}
#if LF_RF3_ROWCOL8
void tu_launchGoutTransBothBias(bool useEdge, bool fuseTin, const ParamsTTin8Both* pt, const ParamsTTin8BothE* pte,
                                const float* qbRow, const float* obRow, int sms, cudaStream_t stream, bool usePdl) {
#if LF_AF2_ONLY_ON
  (void)useEdge; (void)fuseTin; (void)pt; (void)pte; (void)qbRow; (void)obRow; (void)sms; (void)stream; (void)usePdl;
  fprintf(stderr, "gout90: goutTransBothBias unavailable in LF_AF2_ONLY\n"); std::exit(1);
#else
  auto launch = [&](const auto& base, auto tin) {
    using Base = std::decay_t<decltype(base)>;
    constexpr bool TIN = decltype(tin)::value;
    BothBias<Base> p{};
    static_assert(BothBias<Base>::oneLayout());
    static_cast<Base&>(p) = base;
    p.gbRow = qbRow ? qbRow + 384 : nullptr; p.obRow = obRow;
    p.gbCol = p.qb ? p.qb + 384 : nullptr;   p.obCol = p.ob;
    static LF_TLS bool a = false;
    lf_tu::setSmemOnce((goutTrans3BothK<BothBias<Base>, TIN>), a, (size_t)LayT3W2::SMEM_B, "gout90::goutTrans3BothK<bias>");
    lf_tu::launchPdl((goutTrans3BothK<BothBias<Base>, TIN>), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3W2::NTHR),
                     (size_t)LayT3W2::SMEM_B, stream, usePdl, p);
  };
  if (useEdge) { if (fuseTin) launch(*pte, std::true_type{}); else launch(*pte, std::false_type{}); }
  else         { if (fuseTin) launch(*pt, std::true_type{});  else launch(*pt, std::false_type{}); }
#endif
}
#endif
#endif
#if LF_ROWCOL16
void tu_launchGoutTransF16Both(bool useEdge, const ParamsTF16Both* pt, const ParamsTF16BothE* pte,
                               int sms, cudaStream_t stream, bool usePdl) {
#if LF_AF2_ONLY_ON
  (void)useEdge; (void)pt; (void)pte; (void)sms; (void)stream; (void)usePdl;
  fprintf(stderr, "gout90: goutTransF16Both unavailable in LF_AF2_ONLY\n"); std::exit(1);
#else
  trim16::dispatch([&](auto trimTag) {
    constexpr bool RF3 = decltype(trimTag)::value;
    if (useEdge) {
      static LF_TLS bool a = false;
      lf_tu::setSmemOnce((goutTrans3F16BothK<ParamsTF16BothE, RF3>), a, (size_t)LayT3::SMEM, "gout90::goutTrans3F16BothK<edge>");
      lf_tu::launchPdl((goutTrans3F16BothK<ParamsTF16BothE, RF3>), dim3((unsigned)std::min(pte->pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, stream, usePdl, *pte);
    } else {
      static LF_TLS bool a = false;
      lf_tu::setSmemOnce((goutTrans3F16BothK<ParamsTF16Both, RF3>), a, (size_t)LayT3::SMEM, "gout90::goutTrans3F16BothK");
      lf_tu::launchPdl((goutTrans3F16BothK<ParamsTF16Both, RF3>), dim3((unsigned)std::min(pt->pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, stream, usePdl, *pt);
    }
  });
#endif
}
void tu_launchGinColOnly16(const ParamsGG* pg, unsigned grid, cudaStream_t stream, bool usePdl) {
#if LF_AF2_ONLY_ON
  (void)pg; (void)grid; (void)stream; (void)usePdl;
  fprintf(stderr, "gout90: ginColOnly16 unavailable in LF_AF2_ONLY\n"); std::exit(1);
#else
  trim16::dispatch([&](auto trimTag) {
    constexpr bool RF3 = decltype(trimTag)::value;
#if LF_FL_SP_SEER != 0 && LF_FL16_SP_SEER != 0
    if (pg->seerQ != nullptr) {
      static LF_TLS bool aS = false;
      lf_tu::setSmemOnce((ginColOnly16K<true, RF3>), aS, (size_t)LayGC16::SMEM, "gout90::ginColOnly16K<SEER>");
      lf_tu::launchPdl((ginColOnly16K<true, RF3>), dim3(grid), dim3(LayGC16::NTHR), (size_t)LayGC16::SMEM, stream, usePdl, *pg);
      return;
    }
#endif
    static LF_TLS bool a = false;
    lf_tu::setSmemOnce((ginColOnly16K<false, RF3>), a, (size_t)LayGC16::SMEM, "gout90::ginColOnly16K");
    lf_tu::launchPdl((ginColOnly16K<false, RF3>), dim3(grid), dim3(LayGC16::NTHR), (size_t)LayGC16::SMEM, stream, usePdl, *pg);
  });
#endif
}
#endif
#endif  // !LF_GOUT90_SPLIT_BIAS

#if defined(LF_GOUT90_SPLIT_BIAS) && LF_RF3_FUSE
void tu_launchGoutTransBias(bool useEdge, bool use3, bool ab3, bool w1h, bool goE8, int kind,
                           const ParamsT* pt, const ParamsTE* pte, int sms, cudaStream_t stream, bool usePdl, bool gatherE8) {
  auto launch = [&](const auto& base) {
    using Base = std::decay_t<decltype(base)>;
    gridbias90::Params<Base> p{};
    static_assert(gridbias90::Params<Base>::oneLayout());
    static_cast<Base&>(p) = base;
    p.gateBias = p.qb ? p.qb + 384 : nullptr; p.outBias = p.ob;
    launchGoutTransImpl(use3, ab3, w1h, goE8, kind, p, sms, stream, usePdl, gatherE8);
  };
  if (useEdge) launch(*pte); else launch(*pt);
}
#endif
#endif  // !LF_GOUT90_SPLIT_GIN && !LF_GOUT90_SPLIT_GIN_BIAS

#if defined(LF_GOUT90_SPLIT_GIN) || defined(LF_GOUT90_SPLIT_GIN_BIAS)
#if defined(AF3_GG_FAST) && !AF3_GG_FAST
static constexpr bool GG_UNFOLDED = true;
#else
static constexpr bool GG_UNFOLDED = false;
#endif
// The tag also separates the per-specialization setSmemOnce flags.
template <bool SEER, class PG, class PGE>
static void launchGoutGinMode(bool useEdge, bool k8, bool q8, bool ggSm, bool ggFold, bool useDyn, bool ggHacc, bool ggK136,
                      bool goE8, bool gg3wg, bool qkvE8, const PG* pg, const PGE* pge, unsigned grid, cudaStream_t stream, bool usePdl, bool gatherE8) {
  auto go = [&](auto kern, bool& attr, size_t sm, const auto& pp) {
    lf_tu::setSmemOnce(kern, attr, sm, "gout90::goutgGin90K");
    lf_tu::launchPdl(kern, dim3(grid), dim3(LayGG::NTHR), sm, stream, usePdl, pp);
  };
  // runGateGin fixes ggSm on and gg3wg off. K8 without Q8 still uses
  // its own SM=false form, and the independent QKV_E8 three-WG path stays.
  if (!ggSm || gg3wg) {
    fprintf(stderr, "tu_launchGoutGin: unsupported ggSm=%d gg3wg=%d\n", (int)ggSm, (int)gg3wg);
    std::exit(1);
  }
  // The layer norm is folded into the weights except for K8 without Q8 (and in an AF3_GG_FAST=0 build). 16-bit sums need --approx
  // (haccFlag(), and cf-af2's own rule at level 2), and --approx with folded weights always takes K136.
  if ((!GG_UNFOLDED && !ggFold && !(k8 && !q8)) || (ggFold && ggHacc && !ggK136)) {
    fprintf(stderr, "tu_launchGoutGin: no such form, k8=%d q8=%d ggFold=%d ggHacc=%d ggK136=%d\n", (int)k8, (int)q8, (int)ggFold, (int)ggHacc, (int)ggK136);
    std::exit(1);
  }
  if (useEdge) {
#if LF_Q8O8_16_FULL
    if (gatherE8 && !(!k8 && !q8 && ggFold && ggHacc && ggK136 && !goE8 && !gridbias90::biased<PGE>)) {
      fprintf(stderr, "tu_launchGoutGin: gatherE8 unsupported on edge\n"); exit(1);
    }
#else
    if (gatherE8) { fprintf(stderr, "tu_launchGoutGin: gatherE8 unsupported on edge\n"); exit(1); }
#endif
    const PGE& p = *pge;
    if (k8 && q8) {
      if (goE8 && ggFold && ggHacc) {
        if (qkvE8 && ggK136) {
#if LF_GG3_QKV8 && LF_GG3_QKV8_EDGE
          const unsigned grid3 = (unsigned)std::min((unsigned)((p.tiles + 2) / 3), grid);
          constexpr size_t smE8F = gridbias90::biased<PGE> ? LayGGE8R3F::SMEM_B : LayGGE8R3F::SMEM;
          static LF_TLS bool a = false;
          lf_tu::setSmemOnce((goutHotK<FGG<true, true, PGE, true, true, false, false, true, false, true, 3, true>>()), a, smE8F, "gout90::goutgGin90K");
          lf_tu::launchPdl((goutHotK<FGG<true, true, PGE, true, true, false, false, true, false, true, 3, true>>()), dim3(grid3), dim3(LayGG_<3>::NTHR), smE8F, stream, usePdl, p);
          return;
#endif
        }
        if (useDyn) {
          if (ggK136) { static LF_TLS bool a=false; go(goutHotK<FGG<true, true, PGE, true, true, GG_DYN, true, true, false, true>>(), a, LayGG::K136_SMEM, p); }
        } else {
          if (ggK136) { static LF_TLS bool a=false; go(goutHotK<FGG<true, true, PGE, true, true, false, true, true, false, true>>(), a, LayGG::K136_SMEM, p); }
        }
        return;
      }
      if (goE8 || gatherE8) { fprintf(stderr, "tu_launchGoutGin: goE8/gatherE8 requires ggFold && ggHacc\n"); exit(1); }
      if (useDyn && ggHacc) {
        if (ggK136) { static LF_TLS bool a=false; go(goutHotK<FGG<true, true, PGE, true, true, GG_DYN, true, true>>(), a, LayGG::K136_SMEM, p); }
      } else if (useDyn) {
        if (ggK136) { static LF_TLS bool a=false; go(goutHotK<FGG<true, true, PGE, true, true, GG_DYN, false, true>>(), a, LayGG::K136_SMEM, p); }
        else        { static LF_TLS bool a=false; go(goutHotK<FGG<true, true, PGE, true, true, GG_DYN, false>>(), a, LayGG::AF_O, p); }
      } else if (ggFold && ggHacc) {
        if (ggK136) { static LF_TLS bool a=false; go(goutHotK<FGG<true, true, PGE, true, true, false, true, true>>(), a, LayGG::K136_SMEM, p); }
      } else if (ggFold) {
        if (ggK136) { static LF_TLS bool a=false; go(goutHotK<FGG<true, true, PGE, true, true, false, false, true>>(), a, LayGG::K136_SMEM, p); }
        else        { static LF_TLS bool a=false; go(goutHotK<FGG<true, true, PGE, true, true, false, false>>(), a, LayGG::AF_O, p); }
      } else if constexpr (GG_UNFOLDED) {
        static LF_TLS bool a=false; go(goutHotK<FGG<true, true, PGE, true, false, false, false>>(), a, LayGG::SMEM, p);
      }
    } else if (k8) {
      static LF_TLS bool a=false; go(goutHotK<FGG<true, false, PGE, false, false, false, false>>(), a, LayGG::AF_O, p);
    } else {
#if LF_Q8O8_16_FULL
      if constexpr (!gridbias90::biased<PGE>) if (gatherE8 && ggFold && ggHacc && ggK136 && !goE8) {
        trim16::dispatch([&](auto trimTag) {
          constexpr bool RF3 = decltype(trimTag)::value;
          if (useDyn) { static LF_TLS bool a=false; go(goutHotK<FGG<false, false, PGE, true, true, GG_DYN,  true, true, false, false, 2, false, true, true, RF3>>(), a, LayGG::K136_SMEM, p); }
          else        { static LF_TLS bool a=false; go(goutHotK<FGG<false, false, PGE, true, true, false, true, true, false, false, 2, false, true, true, RF3>>(), a, LayGG::K136_SMEM, p); }
        });
        return;
      }
#endif
      if (goE8 || gatherE8) { fprintf(stderr, "tu_launchGoutGin: goE8/gatherE8 requires ggFold && ggHacc\n"); exit(1); }
      if (useDyn && ggHacc) {
        if (ggK136) { static LF_TLS bool a=false; go(goutHotK<FGG<false, false, PGE, true, true, GG_DYN, true, true>>(), a, LayGG::K136_SMEM, p); }
      } else if (useDyn) {
        if (ggK136) { static LF_TLS bool a=false; go(goutHotK<FGG<false, false, PGE, true, true, GG_DYN, false, true>>(), a, LayGG::K136_SMEM, p); }
        else        { static LF_TLS bool a=false; go(goutHotK<FGG<false, false, PGE, true, true, GG_DYN, false>>(), a, LayGG::AF_O, p); }
      } else if (ggFold && ggHacc) {
        if (ggK136) { static LF_TLS bool a=false; go(goutHotK<FGG<false, false, PGE, true, true, false, true, true>>(), a, LayGG::K136_SMEM, p); }
      } else if (ggFold) {
        if (ggK136) { static LF_TLS bool a=false; go(goutHotK<FGG<false, false, PGE, true, true, false, false, true>>(), a, LayGG::K136_SMEM, p); }
        else        { static LF_TLS bool a=false; go(goutHotK<FGG<false, false, PGE, true, true, false, false>>(), a, LayGG::AF_O, p); }
      } else if constexpr (GG_UNFOLDED) {
        static LF_TLS bool a=false; go(goutHotK<FGG<false, false, PGE, true, false, false, false>>(), a, LayGG::SMEM, p);
      }
    }
    return;
  }
  const PG& p = *pg;
  // Unlike ParamsTE, ParamsGGE deals the edge tiles FIRST. Zero such
  // tiles leaves the rectangular tile index and maps intact. The full
  // grid has a null dynCtr. Construct the larger parameter only for an
  // unpacked form which also has a corresponding edge instantiation.
  auto body = [&]() -> decltype(auto) {
    return goutEdgeParams<(LF_GG_EDGE != 0), ParamsGG, ParamsGGE>(p, 0);
  };
  using PGBody = std::decay_t<decltype(body())>;
  // Folded non-K136 with a bias caches that bias only on the plain path.
  auto plain = [&]() -> decltype(auto) {
    return goutEdgeParams<LF_GG_EDGE == 1 && !gridbias90::biased<PG>, ParamsGG, ParamsGGE>(p, 0);
  };
  using PGPlain = std::decay_t<decltype(plain())>;
  const bool pk = (p.kvPack != nullptr);
#if LF_O16_BYTES
  if constexpr (!gridbias90::biased<PG>) if (gatherE8 && !k8 && !q8) {
#if LF_Q8O8_16_FULL
    if (!(ggFold && ggHacc && ggK136 && !goE8)) { fprintf(stderr, "tu_launchGoutGin: O stored as bytes wants the 16-bit-sum form\n"); exit(1); }
    trim16::dispatch([&](auto trimTag) {
      constexpr bool RF3 = decltype(trimTag)::value;
      if (pk) {
#if LF_FL16_SP_SEER != 0 && LF_FL16_SEER_BYTES != 0
        static LF_TLS bool a = false; go(goutHotK<FGG<false, false, PG, true, true, false, true, true, true, false, 2, false, true, true, RF3, SEER>>(), a, LayGG::K136_SMEM, p);
#else
        static LF_TLS bool a = false; go(goutHotK<FGG<false, false, PG, true, true, false, true, true, true, false, 2, false, true, true, RF3>>(), a, LayGG::K136_SMEM, p);
#endif
      } else {
        static LF_TLS bool a = false; go(goutHotK<FGG<false, false, PGBody, true, true, false, true, true, false, false, 2, false, true, true, RF3>>(), a, LayGG::K136_SMEM, body());
      }
    });
    return;
#else
    if (!(ggFold && ggHacc && ggK136 && pk && !goE8)) { fprintf(stderr, "tu_launchGoutGin: O stored as bytes wants the packed 16-bit-sum form\n"); exit(1); }
    trim16::dispatch([&](auto trimTag) {
      constexpr bool RF3 = decltype(trimTag)::value;
#if LF_FL16_SP_SEER != 0 && LF_FL16_SEER_BYTES != 0
      static LF_TLS bool a = false; go(goutHotK<FGG<false, false, PG, true, true, false, true, true, true, false, 2, false, true, true, RF3, SEER>>(), a, LayGG::K136_SMEM, p);
#else
      static LF_TLS bool a = false; go(goutHotK<FGG<false, false, PG, true, true, false, true, true, true, false, 2, false, true, true, RF3>>(), a, LayGG::K136_SMEM, p);
#endif
    });
    return;
#endif
  }
#endif
#if LF_RF3_FUSE
  if constexpr (gridbias90::biased<PG>) {
    // Packing does not require HACC. Cover folded and explicit LN without
    // changing any original unbiased specialization.
    if (pk && (!ggFold || !ggHacc)) {
      if (goE8 || gatherE8 || qkvE8) { fprintf(stderr, "biased goutgGin90K: E8 products require folded HACC dispatch\n"); std::exit(1); }
      if (k8 && q8 && ggFold) {
        static LF_TLS bool a = false;
        go(goutHotK<FGG<true, true, PG, true, true, false, false, false, true, false, 2, false, false, false, false, SEER>>(), a, LayGG::SMEM, p);
      } else if (!k8 && ggFold) {
        static LF_TLS bool a = false;
#if LF_AF2_SEER16 != 0 && LF_FL16_SP_SEER != 0
        go(goutHotK<FGG<false, false, PG, true, true, false, false, false, true, false, 2, false, false, false, false, SEER>>(), a, LayGG::SMEM, p);
#else
        go(goutHotK<FGG<false, false, PG, true, true, false, false, false, true>>(), a, LayGG::SMEM, p);
#endif
#if defined(AF3_GG_FAST) && !AF3_GG_FAST
      } else if (k8 && q8) {
        static LF_TLS bool a = false;
        go(goutHotK<FGG<true, true, PG, true, false, false, false, false, true, false, 2, false, false, false, false, SEER>>(), a, LayGG::SMEM, p);
      } else if (!k8) {
        static LF_TLS bool a = false;
#if LF_AF2_SEER16 != 0 && LF_FL16_SP_SEER != 0
        go(goutHotK<FGG<false, false, PG, true, false, false, false, false, true, false, 2, false, false, false, false, SEER>>(), a, LayGG::SMEM, p);
#else
        go(goutHotK<FGG<false, false, PG, true, false, false, false, false, true>>(), a, LayGG::SMEM, p);
#endif
#endif
      } else { fprintf(stderr, "biased goutgGin90K: packed K8 requires Q8\n"); std::exit(1); }
      return;
    }
  }
#endif
  if (k8 && q8) {
    if (goE8 && ggFold && (ggHacc || qkvE8)) {
      if (qkvE8) {
#if LF_GG3_QKV8
        const unsigned grid3 = (unsigned)std::min((unsigned)((p.tiles + 2) / 3), grid);
        auto go3q = [&](auto kern, bool& a, size_t sm, const auto& prm) {
          lf_tu::setSmemOnce(kern, a, sm, "gout90::goutgGin90K");
          lf_tu::launchPdl(kern, dim3(grid3), dim3(LayGG_<3>::NTHR), sm, stream, usePdl, prm);
        };
        constexpr size_t smE8X = gridbias90::biased<PG> ? LayGGE8R3::SMEM_B  : LayGGE8R3::SMEM;
        constexpr size_t smE8F = gridbias90::biased<PG> ? LayGGE8R3F::SMEM_B : LayGGE8R3F::SMEM;
        if constexpr (!LF_AF2_ONLY_ON) {
          if (gatherE8) {
            if (!pk) { fprintf(stderr, "tu_launchGoutGin: gatherE8 requires pk\n"); exit(1); }
            static LF_TLS bool ax = false;
            go3q(goutHotK<FGG<true, true, PG, true, true, false, false, true, true, true, 3, true, false, true, false, SEER>>(), ax, smE8X, p);
            return;
          }
        } else {
          (void)smE8X;
          if (gatherE8) { fprintf(stderr, "tu_launchGoutGin: gatherE8 unavailable in LF_AF2_ONLY\n"); exit(1); }
        }
        if (pk) { static LF_TLS bool a = false; go3q(goutHotK<FGG<true, true, PG, true, true, false, false, true, true, true, 3, true, false, false, false, SEER>>(), a, smE8F, p); }
        else    { static LF_TLS bool a = false; go3q(goutHotK<FGG<true, true, PGBody, true, true, false, false, true, false, true, 3, true>>(), a, smE8F, body()); }
        return;
#else
        // Always use K136 mma136e8 for QKV_E8 (REG:197 vs REG:255, eliminates sWb bias dot on both 8d and 8a)
        if constexpr (!LF_AF2_ONLY_ON) {
          if (gatherE8) {
            if (!pk) { fprintf(stderr, "tu_launchGoutGin: gatherE8 requires pk\n"); exit(1); }
            static LF_TLS bool ax=false; go(goutHotK<FGG<true, true, PG, true, true, false, false, true, true, true, 2, true, false, true, false, SEER>>(), ax, LayGGE8::SMEM, p);
            return;
          }
        } else {
          if (gatherE8) { fprintf(stderr, "tu_launchGoutGin: gatherE8 unavailable in LF_AF2_ONLY\n"); exit(1); }
        }
        if (pk) { static LF_TLS bool a=false; go(goutHotK<FGG<true, true, PG, true, true, false, false, true, true, true, 2, true, false, false, false, SEER>>(), a, LayGGE8::SMEM, p); }
        else    { static LF_TLS bool a=false; go(goutHotK<FGG<true, true, PG, true, true, false, false, true, false, true, 2, true>>(), a, LayGGE8::SMEM, p); }
        return;
#endif
      }
      if (gatherE8) { fprintf(stderr, "tu_launchGoutGin: gatherE8 requires qkvE8\n"); exit(1); }
      if (ggK136) {
        if (pk) { static LF_TLS bool a=false; go(goutHotK<FGG<true, true, PG, true, true, false, true, true, true, true, 2, false, false, false, false, SEER>>(), a, LayGG::K136_SMEM, p); }
        else    { static LF_TLS bool a=false; go(goutHotK<FGG<true, true, PGBody, true, true, false, true, true, false, true, 2>>(), a, LayGG::K136_SMEM, body()); }
      }
      return;
    }
    if (goE8 || gatherE8) { fprintf(stderr, "tu_launchGoutGin: goE8/gatherE8 requires ggFold && ggHacc\n"); exit(1); }
    if (ggFold && ggHacc) {
      if (ggK136) {
        if (pk) { static LF_TLS bool a=false; go(goutHotK<FGG<true, true, PG, true, true, false, true, true, true, false, 2, false, false, false, false, SEER>>(), a, LayGG::K136_SMEM, p); }
        else    { static LF_TLS bool a=false; go(goutHotK<FGG<true, true, PGBody, true, true, false, true, true, false>>(), a, LayGG::K136_SMEM, body()); }
      }
    } else if (ggFold) {
      if (pk) {
        if (ggK136) { static LF_TLS bool a=false; go(goutHotK<FGG<true, true, PG, true, true, false, false, true, true, false, 2, false, false, false, false, SEER && !gridbias90::biased<PG>>>(), a, LayGG::K136_SMEM, p); }
        else        { static LF_TLS bool a=false; go(goutHotK<FGG<true, true, PG, true, true, false, false, false, true>>(), a, LayGG::SMEM, p); }
      } else {
        if (ggK136) { static LF_TLS bool a=false; go(goutHotK<FGG<true, true, PGBody, true, true, false, false, true>>(), a, LayGG::K136_SMEM, body()); }
        else        { static LF_TLS bool a=false; go(goutHotK<FGG<true, true, PGPlain, true, true, false, false>>(), a, LayGG::SMEM, plain()); }
      }
    } else if constexpr (GG_UNFOLDED) {
      static LF_TLS bool a=false; go(goutHotK<FGG<true, true, PGBody, true, false, false, false>>(), a, LayGG::SMEM, body());
    }
  } else if (k8) {
    static LF_TLS bool a=false; go(goutHotK<FGG<true, false, PGBody, false, false, false, false>>(), a, LayGG::SMEM, body());
  } else {
    if (goE8 || gatherE8) { fprintf(stderr, "tu_launchGoutGin: goE8/gatherE8 requires ggFold && ggHacc\n"); exit(1); }
    if (ggFold && ggHacc) {
      if (ggK136) {
        static constexpr bool kvRnd = true;
        if constexpr (kvRnd) {
          trim16::dispatch([&](auto trimTag) {
            constexpr bool RF3 = decltype(trimTag)::value;
#if LF_FL16_SP_SEER != 0
            if (pk) { static LF_TLS bool a=false; go(goutHotK<FGG<false, false, PG, true, true, false, true, true, true, false, 2, false, true, false, RF3, SEER && (!gridbias90::biased<PG> || LF_RF3_SEER16_COL)>>(), a, LayGG::K136_SMEM, p); }
#else
            if (pk) { static LF_TLS bool a=false; go(goutHotK<FGG<false, false, PG, true, true, false, true, true, true, false, 2, false, true, false, RF3>>(), a, LayGG::K136_SMEM, p); }
#endif
            else    { static LF_TLS bool a=false; go(goutHotK<FGG<false, false, PG, true, true, false, true, true, false, false, 2, false, true, false, RF3>>(), a, LayGG::K136_SMEM, p); }
          });
        } else {
          if (pk) { static LF_TLS bool a=false; go(goutHotK<FGG<false, false, PG, true, true, false, true, true, true>>(), a, LayGG::K136_SMEM, p); }
          else    { static LF_TLS bool a=false; go(goutHotK<FGG<false, false, PGBody, true, true, false, true, true, false>>(), a, LayGG::K136_SMEM, body()); }
        }
      }
    } else if (ggFold) {
      if (ggK136) { static LF_TLS bool a=false; go(goutHotK<FGG<false, false, PGBody, true, true, false, false, true>>(), a, LayGG::K136_SMEM, body()); }
      else        { static LF_TLS bool a=false; go(goutHotK<FGG<false, false, PGPlain, true, true, false, false>>(), a, LayGG::SMEM, plain()); }
    } else if constexpr (GG_UNFOLDED) {
      static LF_TLS bool a=false; go(goutHotK<FGG<false, false, PGBody, true, false, false, false>>(), a, LayGG::SMEM, body());
    }
  }
}

template <class PG, class PGE>
static void launchGoutGinImpl(bool useEdge, bool k8, bool q8, bool ggSm, bool ggFold, bool useDyn, bool ggHacc, bool ggK136,
                      bool goE8, bool gg3wg, bool qkvE8, const PG* pg, const PGE* pge, unsigned grid, cudaStream_t stream, bool usePdl, bool gatherE8) {
#if LF_FL_SP_SEER != 0 && (!defined(LF_FL_SP_PASSES) || LF_FL_SP_PASSES != 0)
  // An edge launch may pass a null pg.
  if (!useEdge && pg->seerQ)
    return launchGoutGinMode<true>(useEdge, k8, q8, ggSm, ggFold, useDyn, ggHacc, ggK136, goE8, gg3wg, qkvE8, pg, pge, grid, stream, usePdl, gatherE8);
#endif
  launchGoutGinMode<false>(useEdge, k8, q8, ggSm, ggFold, useDyn, ggHacc, ggK136, goE8, gg3wg, qkvE8, pg, pge, grid, stream, usePdl, gatherE8);
}

#if defined(LF_GOUT90_SPLIT_GIN)
void tu_launchGoutGin(bool useEdge, bool k8, bool q8, bool ggSm, bool ggFold, bool useDyn, bool ggHacc, bool ggK136,
                      bool goE8, bool gg3wg, bool qkvE8, const ParamsGG* pg, const ParamsGGE* pge, unsigned grid,
                      cudaStream_t stream, bool usePdl, bool gatherE8) {
  launchGoutGinImpl(useEdge, k8, q8, ggSm, ggFold, useDyn, ggHacc, ggK136, goE8, gg3wg, qkvE8, pg, pge, grid, stream, usePdl, gatherE8);
}
#endif

#if defined(LF_GOUT90_SPLIT_GIN_BIAS) && LF_RF3_FUSE
void tu_launchGoutGinBias(bool useEdge, bool k8, bool q8, bool ggSm, bool ggFold, bool useDyn, bool ggHacc, bool ggK136,
                          bool goE8, bool gg3wg, bool qkvE8, const ParamsGG* pg, const ParamsGGE* pge, unsigned grid,
                          cudaStream_t stream, bool usePdl, bool gatherE8, const float* gateBias, const float* outBias) {
  gridbias90::Params<ParamsGG> p{};
  gridbias90::Params<ParamsGGE> pe{};
  static_assert(gridbias90::Params<ParamsGG>::oneLayout() && gridbias90::Params<ParamsGGE>::oneLayout());
  if (useEdge) static_cast<ParamsGGE&>(pe) = *pge; else static_cast<ParamsGG&>(p) = *pg;
  p.gateBias = pe.gateBias = gateBias; p.outBias = pe.outBias = outBias;
  launchGoutGinImpl(useEdge, k8, q8, ggSm, ggFold, useDyn, ggHacc, ggK136, goE8, gg3wg, qkvE8, &p, &pe, grid, stream, usePdl, gatherE8);
}
#endif
#endif  // LF_GOUT90_SPLIT_GIN || LF_GOUT90_SPLIT_GIN_BIAS

#endif

#if defined(LF_GOUT90_HOT) && !LF_AF2_ONLY_ON   // (the PAE heads launch in every fold: defined in the hot unit only)
struct PaeFused90P {
  const __nv_bfloat16* pair;
  const half* wKm;           // [64][128] K-major f16 (ptc::kMajor(Wh(paeLogits), 128, 64))
  const float* gm;
  const float* bt;
  const float* mask;
  const float* centres;
  const float* perBin;
  const int* chainOf;
  const float* tables;
  float* paeOut;
  float* tmOut;
  float* tmChainOut;
  size_t pairs;
  int n;
  int nc;
};

__global__ void __launch_bounds__(256, 2) paeFused90K(const __grid_constant__ PaeFused90P p) {
#if LF_GIN90
  using namespace tr90;
  // SMEM: sW (16 KB) + sP[2] (32 KB) + sGm (512 B) + sBt (512 B) + sC (256 B) + sD (256 B) = 50,688 B
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sW = smem;
  uint8_t* sPAll = smem + 16384;
  float* sGm = reinterpret_cast<float*>(smem + 49152);
  float* sBt = sGm + 128;
  float* sC  = sBt + 128;
  float* sD  = sC + 64;

  const int tid = threadIdx.x, cw = tid >> 7, t = tid & 127;
  const int wiw = (t >> 5) & 3, lane = t & 31, g = lane >> 2, q = lane & 3;

  // Load W_pae [64][128] f16 -> two 8 KB 128B-swizzled slabs (k=0..63 and k=64..127)
#pragma unroll
  for (int rep = 0; rep < 4; ++rep) {
    const int i = tid + rep * 256; // 0..1023 uint4 = 16 KB
    const uint32_t row = (uint32_t)(i >> 4), c16 = (uint32_t)(i & 15);
    const uint32_t sl = c16 >> 3, col = (c16 & 7u) * 16u;
    *reinterpret_cast<uint4*>(sW + sl * 8192u + swz(row, col)) = reinterpret_cast<const uint4*>(p.wKm)[i];
  }
  if (tid < 128) {
    sGm[tid] = p.gm[tid];
    sBt[tid] = p.bt[tid];
    if (tid < 64) { sC[tid] = p.centres[tid]; sD[tid] = p.perBin[tid]; }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();

  uint8_t* sP = sPAll + (size_t)cw * 16384u;
  const uint32_t sPu = su(sP);
  const uint64_t dw = desc(su(sW));
  const uint32_t dwLo = (uint32_t)dw, dwHi = (uint32_t)(dw >> 32);

  const size_t totalTiles = (p.pairs + 63u) >> 6;
  const size_t stride = (size_t)gridDim.x * 2u;
  for (size_t tile = (size_t)blockIdx.x * 2u + (size_t)cw; tile < totalTiles; tile += stride) {
    const size_t rTile = tile << 6;
    // Coalesced load of 64 rows x 128 bf16 (16 KB) into swizzled sP
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const uint32_t idx = (uint32_t)(u * 128 + t);
      const uint32_t row = idx >> 4, c16 = idx & 15u;
      const uint32_t sl = c16 >> 3, col = (c16 & 7u) * 16u;
      const size_t gr = rTile + (size_t)row;
      const uint4 v = (gr < p.pairs) ? reinterpret_cast<const uint4*>(p.pair + gr * 128u)[c16] : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(sP + sl * 8192u + swz(row, col)) = v;
    }
    barSync(1 + cw);

    // ldmatrix.x4 -> quad-lane LayerNorm -> f16 register fragments af[8][4]
    uint32_t x0[16], x1[16];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const uint32_t row = (uint32_t)(16 * wiw + (lane & 15));
      const uint32_t col = (uint32_t)((u & 3) * 32 + (lane >> 4) * 16);
      const uint32_t ptr = sPu + (uint32_t)(u >> 2) * 8192u + swz(row, col);
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                   : "=r"(x0[2 * u]), "=r"(x1[2 * u]), "=r"(x0[2 * u + 1]), "=r"(x1[2 * u + 1])
                   : "r"(ptr) : "memory");
    }
    barSync(1 + cw);

    float s0 = 0.f, s1 = 0.f, v0 = 0.f, v1 = 0.f;
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      const float a0 = bflo(x0[nb]), a1 = bfhi(x0[nb]), b0 = bflo(x1[nb]), b1 = bfhi(x1[nb]);
      s0 += a0 + a1; v0 = fmaf(a0, a0, fmaf(a1, a1, v0));
      s1 += b0 + b1; v1 = fmaf(b0, b0, fmaf(b1, b1, v1));
    }
    s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
    s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
    v0 += __shfl_xor_sync(0xffffffffu, v0, 1); v0 += __shfl_xor_sync(0xffffffffu, v0, 2);
    v1 += __shfl_xor_sync(0xffffffffu, v1, 1); v1 += __shfl_xor_sync(0xffffffffu, v1, 2);
    const float m0 = s0 * (1.f / 128.f), m1 = s1 * (1.f / 128.f);
    const float i0 = rsqrtf(fmaxf(fmaf(-m0, m0, v0 * (1.f / 128.f)), 0.f) + 1e-5f);
    const float i1 = rsqrtf(fmaxf(fmaf(-m1, m1, v1 * (1.f / 128.f)), 0.f) + 1e-5f);
    const float mi0 = -m0 * i0, mi1 = -m1 * i1;
    uint32_t af[8][4];
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      const int c = 8 * nb + 2 * q;
      const float2 gm = *reinterpret_cast<const float2*>(sGm + c);
      const float2 bt = *reinterpret_cast<const float2*>(sBt + c);
      af[nb >> 1][(nb & 1) * 2]     = packH(fmaf(fmaf(bflo(x0[nb]), i0, mi0), gm.x, bt.x), fmaf(fmaf(bfhi(x0[nb]), i0, mi0), gm.y, bt.y));
      af[nb >> 1][(nb & 1) * 2 + 1] = packH(fmaf(fmaf(bflo(x1[nb]), i1, mi1), gm.x, bt.x), fmaf(fmaf(bfhi(x1[nb]), i1, mi1), gm.y, bt.y));
    }
    float acc[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) acc[i] = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    fenceF(acc);
    wgFence();
    mmaRS64<0>(acc, af[0], dwLo, dwHi);         mmaRS64<32>(acc, af[1], dwLo, dwHi);
    mmaRS64<64>(acc, af[2], dwLo, dwHi);        mmaRS64<96>(acc, af[3], dwLo, dwHi);
    mmaRS64<8192>(acc, af[4], dwLo, dwHi);      mmaRS64<8192 + 32>(acc, af[5], dwLo, dwHi);
    mmaRS64<8192 + 64>(acc, af[6], dwLo, dwHi); mmaRS64<8192 + 96>(acc, af[7], dwLo, dwHi);
    wgCommit();
    wgWait0();
    fenceF(acc);
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);

    // Softmax + PAE / global TM / per-chain TM expectations directly in registers
    auto reduceRow = [&](size_t row, int side) __attribute__((always_inline)) {
      float mx = -INFINITY;
#pragma unroll
      for (int nb = 0; nb < 8; ++nb) {
        mx = fmaxf(mx, acc[4 * nb + 2 * side]);
        mx = fmaxf(mx, acc[4 * nb + 2 * side + 1]);
      }
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));

      const size_t safeR = (row < p.pairs) ? row : 0u;
      const int ca = p.chainOf[safeR / (size_t)p.n];
      const int cb = p.chainOf[safeR % (size_t)p.n];
      const bool hasChain = (ca >= 0 && cb >= 0);
      const float* ct = hasChain ? (p.tables + ((size_t)ca * (size_t)p.nc + (size_t)cb) * 64u) : nullptr;

      float total = 0.f, wPae = 0.f, wTm = 0.f, wCh = 0.f;
#pragma unroll
      for (int nb = 0; nb < 8; ++nb) {
        const int b0 = 8 * nb + 2 * q;
        const float p0 = expf(acc[4 * nb + 2 * side]     - mx);
        const float p1 = expf(acc[4 * nb + 2 * side + 1] - mx);
        total += p0 + p1;
        wPae = fmaf(p0, sC[b0], fmaf(p1, sC[b0 + 1], wPae));
        wTm  = fmaf(p0, sD[b0], fmaf(p1, sD[b0 + 1], wTm));
        if (ct) {
          const float2 t2 = __ldg(reinterpret_cast<const float2*>(ct + b0));
          wCh = fmaf(p0, t2.x, fmaf(p1, t2.y, wCh));
        }
      }
      total += __shfl_xor_sync(0xffffffffu, total, 1); total += __shfl_xor_sync(0xffffffffu, total, 2);
      wPae  += __shfl_xor_sync(0xffffffffu, wPae, 1);  wPae  += __shfl_xor_sync(0xffffffffu, wPae, 2);
      wTm   += __shfl_xor_sync(0xffffffffu, wTm, 1);   wTm   += __shfl_xor_sync(0xffffffffu, wTm, 2);
      wCh   += __shfl_xor_sync(0xffffffffu, wCh, 1);   wCh   += __shfl_xor_sync(0xffffffffu, wCh, 2);

      if (q == 0 && row < p.pairs) {
        const float inv = 1.f / total;
        p.paeOut[row] = wPae * inv * (p.mask ? p.mask[row] : 1.f);
        p.tmOut[row]  = wTm * inv;
        p.tmChainOut[row] = hasChain ? (wCh * inv) : 0.f;
      }
    };
    const size_t rowA = rTile + (size_t)(16 * wiw + g);
    reduceRow(rowA, 0);
    reduceRow(rowA + 8u, 1);
  }
#endif
}

void tu_launchPaeFused90(const void* pair, const half* wKm, const float* gm, const float* bt, const float* mask,
                         const float* centres, const float* perBin, const int* chainOf, const float* tables,
                         float* paeOut, float* tmOut, float* tmChainOut, size_t pairs, int n, int nc, int sms, cudaStream_t stream) {
  PaeFused90P p{ reinterpret_cast<const __nv_bfloat16*>(pair), wKm, gm, bt, mask, centres, perBin, chainOf, tables,
                 paeOut, tmOut, tmChainOut, pairs, n, nc };
  constexpr size_t SMEM = 50688;
  static LF_TLS bool ready = false;
  lf_tu::setSmemOnce(paeFused90K, ready, SMEM, "gout90::paeFused90K");
  const unsigned grid = (unsigned)std::min<size_t>((pairs + 127u) >> 7, (size_t)sms * 4u);
  if (grid) paeFused90K<<<grid, 256, SMEM, stream>>>(p);
}

#ifndef LF_PAE_INTER90
#define LF_PAE_INTER90 1
#endif
#if LF_PAE_INTER90
// Boltz-2 split intra/inter-chain PAE + global TM + chain TM in one Hopper BF16 SS-WGMMA pass.
// Reads raw BF16 pair once (no LayerNorm), selects intra (wIntra) vs inter (wInter) strictly by
// asymOf[ri] != asymOf[rj] (batch.asymId), and looks up chain-TM tables by chainOf (outputAsymId).
struct PaeInterFused90P {
  const __nv_bfloat16* pair;
  const __nv_bfloat16* wIntra;  // [128][64] row-major bf16 (confidence.paeLogits)
  const __nv_bfloat16* wInter;  // [128][64] row-major bf16 (confidence.paeInterLogits)
  const float* mask;
  const float* centres;
  const float* perBin;
  const int* asymOf;            // batch.asymId [n]: intra vs inter-chain selector
  const int* chainOf;           // ct.chainOf   [n]: chain-TM table index (may prefer outputAsymId)
  const float* tables;
  float* paeOut;
  float* tmOut;
  float* tmChainOut;
  size_t pairs;
  int n;
  int nc;
};

__global__ void __launch_bounds__(256, 2) paeInterFused90K(const __grid_constant__ PaeInterFused90P p) {
#if LF_GIN90
  using namespace tr90;
  // SMEM: sWIntra (16 KB) + sWInter (16 KB) + sP[2] (32 KB) + sC (256 B) + sD (256 B) + sFlags (16 B) = 66,064 B
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sWIntra = smem;
  uint8_t* sWInter = smem + 16384;
  uint8_t* sPAll   = smem + 32768;
  float* sC        = reinterpret_cast<float*>(smem + 65536);
  float* sD        = sC + 64;
  uint32_t* sFlags = reinterpret_cast<uint32_t*>(sD + 64);

  const int tid = threadIdx.x, cw = tid >> 7, t = tid & 127;
  const int wiw = (t >> 5) & 3, lane = t & 31, g = lane >> 2, q = lane & 3;

  // Prologue: transpose row-major [K=128][N=64] BF16 weights into 128B-swizzled K-major [N=64][K=128]
  auto loadW = [&](const __nv_bfloat16* src, uint8_t* dst) __attribute__((always_inline)) {
#pragma unroll
    for (int rep = 0; rep < 4; ++rep) {
      const int i = tid + rep * 256;          // 0..1023 uint4 = 16 KB
      const uint32_t k = (uint32_t)(i >> 3);  // 0..127
      const uint32_t n0 = (uint32_t)((i & 7) << 3);
      const uint4 v = reinterpret_cast<const uint4*>(src)[i];
      const __nv_bfloat16* vp = reinterpret_cast<const __nv_bfloat16*>(&v);
      const uint32_t sl = k >> 6, colByte = (k & 63u) << 1;
#pragma unroll
      for (uint32_t u = 0; u < 8; ++u) {
        *reinterpret_cast<__nv_bfloat16*>(dst + sl * 8192u + swz(n0 + u, colByte)) = vp[u];
      }
    }
  };
  loadW(p.wIntra, sWIntra);
  loadW(p.wInter, sWInter);
  if (tid < 64) { sC[tid] = p.centres[tid]; sD[tid] = p.perBin[tid]; }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();

  uint8_t* sP = sPAll + (size_t)cw * 16384u;
  const uint64_t dp  = desc(su(sP));
  const uint32_t dpLo = (uint32_t)dp, dpHi = (uint32_t)(dp >> 32);
  const uint64_t dw0 = desc(su(sWIntra));
  const uint32_t dw0Lo = (uint32_t)dw0, dw0Hi = (uint32_t)(dw0 >> 32);
  const uint64_t dw1 = desc(su(sWInter));
  const uint32_t dw1Lo = (uint32_t)dw1, dw1Hi = (uint32_t)(dw1 >> 32);

  const size_t totalTiles = (p.pairs + 63u) >> 6;
  const size_t stride = (size_t)gridDim.x * 2u;
  for (size_t tile = (size_t)blockIdx.x * 2u + (size_t)cw; tile < totalTiles; tile += stride) {
    const size_t rTile = tile << 6;
    // Coalesced load of 64 rows x 128 bf16 (16 KB) into 128B-swizzled sP
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const uint32_t idx = (uint32_t)(u * 128 + t);
      const uint32_t row = idx >> 4, c16 = idx & 15u;
      const uint32_t sl = c16 >> 3, col = (c16 & 7u) * 16u;
      const size_t gr = rTile + (size_t)row;
      const uint4 v = (gr < p.pairs) ? reinterpret_cast<const uint4*>(p.pair + gr * 128u)[c16] : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(sP + sl * 8192u + swz(row, col)) = v;
    }
    // Classify tile pairs (intra vs inter) strictly via batch.asymId (p.asymOf)
    if (wiw < 2) {
      const size_t gr = rTile + (size_t)t;
      bool isIntra = false, isInter = false;
      if (gr < p.pairs) {
        const int ri = (int)(gr / (size_t)p.n), rj = (int)(gr - (size_t)ri * (size_t)p.n);
        isInter = (p.asymOf[ri] != p.asymOf[rj]);
        isIntra = !isInter;
      }
      const uint32_t bi = __ballot_sync(0xffffffffu, isIntra);
      const uint32_t bx = __ballot_sync(0xffffffffu, isInter);
      if (lane == 0) sFlags[cw * 2 + wiw] = (bi ? 1u : 0u) | (bx ? 2u : 0u);
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + cw);

    const uint32_t fl = sFlags[cw * 2] | sFlags[cw * 2 + 1];
    const bool anyIntra = (fl & 1u) != 0u;
    const bool anyInter = (fl & 2u) != 0u;

    float acc[32];
    auto runMatmulAndReduce = [&](uint32_t dwLo, uint32_t dwHi, bool wantInter) __attribute__((always_inline)) {
      wgFence();
      mmaSS0Bf<0, 0>(acc, dpLo, dpHi, dwLo, dwHi);
      mmaSSBf<32, 32>(acc, dpLo, dpHi, dwLo, dwHi);
      mmaSSBf<64, 64>(acc, dpLo, dpHi, dwLo, dwHi);
      mmaSSBf<96, 96>(acc, dpLo, dpHi, dwLo, dwHi);
      mmaSSBf<8192, 8192>(acc, dpLo, dpHi, dwLo, dwHi);
      mmaSSBf<8192 + 32, 8192 + 32>(acc, dpLo, dpHi, dwLo, dwHi);
      mmaSSBf<8192 + 64, 8192 + 64>(acc, dpLo, dpHi, dwLo, dwHi);
      mmaSSBf<8192 + 96, 8192 + 96>(acc, dpLo, dpHi, dwLo, dwHi);
      wgCommit();
      wgWait0();
      fenceF(acc);

      auto reduceRow = [&](size_t row, int side) __attribute__((always_inline)) {
        const bool inBounds = (row < p.pairs);
        const size_t safeR = inBounds ? row : 0u;
        const int ri = (int)(safeR / (size_t)p.n), rj = (int)(safeR - (size_t)ri * (size_t)p.n);
        const bool isInter = inBounds && (p.asymOf[ri] != p.asymOf[rj]);
        const bool writeRow = inBounds && (isInter == wantInter);

        float mx = -INFINITY;
#pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
          mx = fmaxf(mx, acc[4 * nb + 2 * side]);
          mx = fmaxf(mx, acc[4 * nb + 2 * side + 1]);
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));

        const int ca = (writeRow && p.chainOf) ? p.chainOf[ri] : -1;
        const int cb = (writeRow && p.chainOf) ? p.chainOf[rj] : -1;
        const bool hasChain = writeRow && p.tables && (ca >= 0 && cb >= 0 && ca < p.nc && cb < p.nc);
        const float* ct = hasChain ? (p.tables + ((size_t)ca * (size_t)p.nc + (size_t)cb) * 64u) : nullptr;

        float total = 0.f, wPae = 0.f, wTm = 0.f, wCh = 0.f;
#pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
          const int b0 = 8 * nb + 2 * q;
          const float p0 = expf(acc[4 * nb + 2 * side]     - mx);
          const float p1 = expf(acc[4 * nb + 2 * side + 1] - mx);
          total += p0 + p1;
          wPae = fmaf(p0, sC[b0], fmaf(p1, sC[b0 + 1], wPae));
          wTm  = fmaf(p0, sD[b0], fmaf(p1, sD[b0 + 1], wTm));
          if (ct) {
            const float2 t2 = __ldg(reinterpret_cast<const float2*>(ct + b0));
            wCh = fmaf(p0, t2.x, fmaf(p1, t2.y, wCh));
          }
        }
        total += __shfl_xor_sync(0xffffffffu, total, 1); total += __shfl_xor_sync(0xffffffffu, total, 2);
        wPae  += __shfl_xor_sync(0xffffffffu, wPae, 1);  wPae  += __shfl_xor_sync(0xffffffffu, wPae, 2);
        wTm   += __shfl_xor_sync(0xffffffffu, wTm, 1);   wTm   += __shfl_xor_sync(0xffffffffu, wTm, 2);
        wCh   += __shfl_xor_sync(0xffffffffu, wCh, 1);   wCh   += __shfl_xor_sync(0xffffffffu, wCh, 2);

        if (q == 0 && writeRow) {
          const float inv = 1.f / total;
          p.paeOut[row]     = wPae * inv * (p.mask ? p.mask[row] : 1.f);
          p.tmOut[row]      = wTm * inv;
          p.tmChainOut[row] = hasChain ? (wCh * inv) : 0.f;
        }
      };
      const size_t rowA = rTile + (size_t)(16 * wiw + g);
      reduceRow(rowA, 0);
      reduceRow(rowA + 8u, 1);
      fenceF(acc);
    };

    if (anyIntra) runMatmulAndReduce(dw0Lo, dw0Hi, false);
    if (anyInter) runMatmulAndReduce(dw1Lo, dw1Hi, true);
    barSync(1 + cw);
  }
#endif
}

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
static __global__ void __launch_bounds__(32) paeInter90ProbeK() {}
#else
static __global__ void paeInter90ProbeK() {}
#endif

bool tu_paeInter90Ready() {
  static const bool ok = [] {
    cudaFuncAttributes a;
    if (cudaFuncGetAttributes(&a, paeInter90ProbeK) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    return a.maxThreadsPerBlock == 32;
  }();
  return ok;
}

void tu_launchPaeInterFused90(const void* pair, const __nv_bfloat16* wIntra, const __nv_bfloat16* wInter,
                              const float* mask, const float* centres, const float* perBin,
                              const int* asymOf, const int* chainOf, const float* tables,
                              float* paeOut, float* tmOut, float* tmChainOut,
                              size_t pairs, int n, int nc, int sms, cudaStream_t stream) {
  PaeInterFused90P p{ reinterpret_cast<const __nv_bfloat16*>(pair), wIntra, wInter, mask, centres, perBin,
                      asymOf, chainOf, tables, paeOut, tmOut, tmChainOut, pairs, n, nc };
  constexpr size_t SMEM = 66064;
  static LF_TLS bool ready = false;
  lf_tu::setSmemOnce(paeInterFused90K, ready, SMEM, "gout90::paeInterFused90K");
  const unsigned grid = (unsigned)std::min<size_t>((pairs + 127u) >> 7, (size_t)sms * 4u);
  if (grid) paeInterFused90K<<<grid, 256, SMEM, stream>>>(p);
}
#endif

#endif
}  // namespace gout90
#endif
