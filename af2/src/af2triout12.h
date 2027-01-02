// af2triout12.h - 4-CTA/SM NC=32 VST register-exchanged triangleOut for AlphaFold 2 (cf-af2).
// Separate translation unit (af2triout12_tu.cu) so af2.cu's unit is untouched and -DLF_AF2_TRIOUT12=0 restores stock SASS bit-exact.
//   - Register-exchanged 32-column epilogue (half the weight stages, 16-byte coalesced BF16 pair read/write, AF2 output bias).
//   - Supports both E4M3 (--fp8) and FP16 (--no-fp8) gates; conflict-free 8-lane FP32 LayerNorm with cold 0x1p-72f overflow guard.
//   - Matches the reduction order of triangleOutK<128, 4, ..., BIAS=true> for finite statistics.
// Set -DLF_AF2_TRIOUT12=0 for 0-diff opt-out.
#pragma once
#ifndef LF_AF2_TRIOUT12
#define LF_AF2_TRIOUT12 1
#endif
// Add native targets to sm_120/121. Bit 0: sm_89 (both gates), bits 1/2: sm_86/80 (half only).
#ifndef LF_AF2_TRIOUT12_8X
#define LF_AF2_TRIOUT12_8X 0
#endif
#if (LF_AF2_TRIOUT12_8X) < 0 || (LF_AF2_TRIOUT12_8X) > 7
#error "LF_AF2_TRIOUT12_8X must be in [0, 7]"
#endif
#include "../../af3/src/omitted_unit.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstddef>
#include <cstdint>

namespace af2triout12 {
constexpr int C_WIDTH = 128;
constexpr int NC      = 32;
constexpr size_t SMEM = (size_t)128 * 72 * 2 + (size_t)2 * 64 * 4 + (size_t)2 * 128 * 4;  // 19,968 B (4 CTAs/SM in 100 KB)

#if LF_AF2_TRIOUT12
#define AF2TRIOUT12_8X_ARCH(arch) (((arch) == 890 && ((LF_AF2_TRIOUT12_8X) & 1)) || \
                                   ((arch) == 860 && ((LF_AF2_TRIOUT12_8X) & 2)) || \
                                   ((arch) == 800 && ((LF_AF2_TRIOUT12_8X) & 4)))
#if LF_AF2_TRIOUT12_8X
// Keep the original launcher ABI when the opt-in kernels are disabled.
#define AF2TRIOUT12_FLAG(value) , value
#else
#define AF2TRIOUT12_FLAG(value)
#endif
#if !defined(LF_BUILD_NO_SM8X_120)
#if LF_AF2_TRIOUT12_8X
bool ready8x(int dev, int cc);
#endif
bool ready();
void launchF8(const __nv_bfloat16* prod, const float* cnScale, const float* cnOffset,
              const half* Wout32, const __nv_fp8_e4m3* t2, __nv_bfloat16* pair,
              int L, int Lp, const float* ob, cudaStream_t stream AF2TRIOUT12_FLAG(unsigned* overflow));
void launchF16(const __nv_bfloat16* prod, const float* cnScale, const float* cnOffset,
               const half* Wout32, const half* t2, __nv_bfloat16* pair,
               int L, int Lp, const float* ob, cudaStream_t stream AF2TRIOUT12_FLAG(unsigned* overflow));
#else
#if LF_AF2_TRIOUT12_8X
inline bool ready8x(int, int) { return false; }
#endif
inline bool ready() { return false; }
inline void launchF8(const __nv_bfloat16*, const float*, const float*,
                     const half*, const __nv_fp8_e4m3*, __nv_bfloat16*,
                     int, int, const float*, cudaStream_t AF2TRIOUT12_FLAG(unsigned*)) { lfOmittedUnit("launchF8"); }
inline void launchF16(const __nv_bfloat16*, const float*, const float*,
                      const half*, const half*, __nv_bfloat16*,
                      int, int, const float*, cudaStream_t AF2TRIOUT12_FLAG(unsigned*)) { lfOmittedUnit("launchF16"); }
#endif
#endif
}  // namespace af2triout12
