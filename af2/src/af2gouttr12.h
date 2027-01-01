// af2gouttr12.h - Blackwell (sm_120a / sm_121a) 2-CTA/SM 49.2 KB 0-ULP fused Ending GridOutG + Pair Transition (cf-af2).
// Separate translation unit (af2gouttr12_tu.cu) gated by LF_AF2_GOUT_PAIRTR_SM12 (default 1):
//   - LF_AF2_GOUT_PAIRTR_SM12=0 : empty TU, 0-line SASS diff vs stock.
//   - LF_AF2_GOUT_PAIRTR_SM12=1 : fuses Ending triangle_attention af2Grid12OutGK(tr=true) + af2PairTr12K (C=128, I%32==0)
//                                 using an 8j x 16i DRAM-coalesced tile and TMA W1/W2 streaming, eliminating the
//                                 intermediate BF16 pair HBM write + read round-trip. 0-BYTE EXACT to unfused path.
#pragma once
#if defined(LF_BUILD_NO_SM120) && LF_BUILD_NO_SM120
#include <cstdio>
#include <cstdlib>
#endif

#ifndef LF_AF2_GOUT_PAIRTR_SM12
#define LF_AF2_GOUT_PAIRTR_SM12 1
#endif
// The smallest L2 cache it is used with, in MB: timed on the RTX PRO 6000 (128 MB) alone.
#ifndef LF_AF2_GOUT_PAIRTR_L2MB
#define LF_AF2_GOUT_PAIRTR_L2MB 112
#endif
#if LF_AF2_GOUT_PAIRTR_SM12 != 0 && LF_AF2_GOUT_PAIRTR_SM12 != 1
#error "LF_AF2_GOUT_PAIRTR_SM12 must be 0 or 1"
#endif

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstddef>
#include <cstdint>

namespace af2gouttr12 {
constexpr int C_WIDTH = 128;
constexpr int NC      = 32;
constexpr size_t SMEM = 49216u;  // 16 KB WBUF/TMA + 32 KB Os/Pmid + 64 B mbarriers (2 CTAs/SM)

#if LF_AF2_GOUT_PAIRTR_SM12
struct Maps {
  CUtensorMap w1;
  CUtensorMap w2;
};

#if defined(LF_BUILD_NO_SM120) && LF_BUILD_NO_SM120
inline bool ready() { return false; }
inline bool encodeMaps(const uint8_t*, const uint8_t*, int, Maps&) { return false; }
inline void launch(const Maps&, const half*, const half*, const __nv_fp8_e4m3*, float,
                   const float*, const float*, const float*, const float*,
                   __nv_bfloat16*, const float*, const float*,
                   const float*, const float*, float, float,
                   int, int, int, int, cudaStream_t) {
  std::fprintf(stderr, "%s requires an sm_120a/sm_121a image\n", __func__);
  std::exit(1);
}
#else
bool ready();
bool encodeMaps(const uint8_t* w1t, const uint8_t* w2t, int I, Maps& out);
void launch(const Maps& m, const half* gathered, const half* Wout,
            const __nv_fp8_e4m3* Wg8, float alphaG,
            const float* lnScale, const float* lnOffset,
            const float* qb, const float* ob,
            __nv_bfloat16* pair,
            const float* trLnScale, const float* trLnOffset,
            const float* b1, const float* b2, float s1, float s2,
            int n, int j0, int jCount, int I, cudaStream_t stream);
#endif
#endif
}  // namespace af2gouttr12
