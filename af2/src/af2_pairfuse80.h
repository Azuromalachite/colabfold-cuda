// af2_pairfuse80.h - Non-Hopper (sm_80/86/87/89/120/121) C=128 cross-module pairformer fusion for cf-af2.
// Separate TU (af2_pairfuse80_tu.cu) avoids register-pressure perturbation of neighbour kernels in af2.cu
// and keeps Hopper sm_90a device SASS 100% bit-identical.
// Compile with --define=LF_AF2_PAIRFUSE80=0 to disable cleanly.
#pragma once
#include "../../af3/src/omitted_unit.h"
#include <cstddef>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#ifndef LF_AF2_PAIRFUSE80
#define LF_AF2_PAIRFUSE80 1
#endif

// Extra --no-fp8 bridges, independently selectable per architecture.
//                         Tout->Gin   Gout->Gin   Gout->Trans
// sm_89                       1           2            4
// sm_120/121                  8          16           32
#ifndef LF_AF2_PAIRFUSE80_EXT
#define LF_AF2_PAIRFUSE80_EXT 0
#endif
#if (LF_AF2_PAIRFUSE80_EXT) < 0 || (LF_AF2_PAIRFUSE80_EXT) > 63
#error "LF_AF2_PAIRFUSE80_EXT must be in [0, 63]"
#endif

namespace af2pf80 {

constexpr size_t SMEM_TOUT_TIN   = 19456; // 19.0 KB (3 blk/SM on sm_80/86/89/120)
constexpr size_t SMEM_TOUT_GIN   = 32768; // 32.0 KB (3 blk/SM)
constexpr size_t SMEM_GOUT_GIN   = 32768; // 32.0 KB (3 blk/SM)
constexpr size_t SMEM_GOUT_TRANS = 32768; // 32.0 KB = 16 KB Zmid + 2 * 8 KB ReLU stages (3 blk/SM)

#if LF_AF2_PAIRFUSE80 && !defined(LF_BUILD_NO_SM8X_120)
bool ready();
#if LF_AF2_PAIRFUSE80_EXT
int readyExtensions(int cc, int requested);
#endif

void launchToutTin(const __nv_bfloat16* prod, const float* cnScale, const float* cnOffset,
                   const half* Woutt, const float* obOut, half* t2, float* pair,
                   const float* mask, const float* inLnScale, const float* inLnOffset,
                   const half* WtIn, const float* biasIn,
                   __nv_bfloat16* aIn, __nv_bfloat16* bIn,
                   int n, int np, size_t cs, cudaStream_t stream);

void launchToutGin(const __nv_bfloat16* prod, const float* cnScale, const float* cnOffset,
                   const half* Woutt, const float* obOut, const half* t2In, float* pair,
                   const float* gLnScale, const float* gLnOffset,
                   const half* Wq, const half* Wb, const float* qb,
                   half* qkvgOut, half* biasOut,
                   int n, int np, size_t cs, int heads, int biasStride, cudaStream_t stream);

void launchGoutGin(const half* gatheredRow, const half* WoutRow, const float* obRow,
                   float* pair,
                   const float* gLnScale, const float* gLnOffset,
                   const half* WqCol, const half* WbCol, const float* qbCol,
                   half* qkvgCol, half* biasCol,
                   int n, int heads, int biasStride, bool swapBias, cudaStream_t stream);

void launchGoutTrans(const half* gathered, const half* Wout, const float* ob,
                     float* pair,
                     const float* lnScale, const float* lnOffset,
                     const half* W1t, const float* b1, const half* W2, const float* b2,
                     int n, size_t r0Chunk, size_t rowsChunk, int I, cudaStream_t stream);
#elif LF_AF2_PAIRFUSE80
inline bool ready() { return false; }
#if LF_AF2_PAIRFUSE80_EXT
inline int readyExtensions(int, int) { return 0; }
#endif
inline void launchToutTin(const __nv_bfloat16*, const float*, const float*,
                          const half*, const float*, half*, float*,
                          const float*, const float*, const float*,
                          const half*, const float*,
                          __nv_bfloat16*, __nv_bfloat16*,
                          int, int, size_t, cudaStream_t) { lfOmittedUnit("launchToutTin"); }
inline void launchToutGin(const __nv_bfloat16*, const float*, const float*,
                          const half*, const float*, const half*, float*,
                          const float*, const float*,
                          const half*, const half*, const float*,
                          half*, half*,
                          int, int, size_t, int, int, cudaStream_t) { lfOmittedUnit("launchToutGin"); }
inline void launchGoutGin(const half*, const half*, const float*,
                          float*,
                          const float*, const float*,
                          const half*, const half*, const float*,
                          half*, half*,
                          int, int, int, bool, cudaStream_t) { lfOmittedUnit("launchGoutGin"); }
inline void launchGoutTrans(const half*, const half*, const float*,
                            float*,
                            const float*, const float*,
                            const half*, const float*, const half*, const float*,
                            int, size_t, size_t, int, cudaStream_t) { lfOmittedUnit("launchGoutTrans"); }
#else
inline bool ready() { return false; }
#endif

}  // namespace af2pf80
