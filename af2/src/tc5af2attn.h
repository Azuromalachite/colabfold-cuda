// tc5af2attn.h - B200 (sm_100a) exact-16-bit tcgen05 cta_group::1 AlphaFold 2 D=32 attention
// (LF_TC5_AF2_ATTN): MSA Row (BF16/FP16), MSA Column strided (Stream & n<=512 Resident-KV),
// and unmasked non-FP8 Pair Triangle Attention (FP16).
// Compiled as a dedicated TU (af2/src/tc5af2attn_tu.cu); opt-out via -DLF_TC5_AF2_ATTN=0.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#ifndef LF_TC5_AF2_ATTN
#define LF_TC5_AF2_ATTN 1
#endif

namespace tc5af2attn {

bool ready();

bool launchRowBf16(const CUtensorMap& mapB, const CUtensorMap& mapKV,
                   const half* qkvg, __nv_bfloat16* out,
                   int n, int heads, int rows, float scale,
                   size_t outRowStride, size_t outPosStride,
                   int sms, cudaStream_t stream);

bool launchRowF16(const CUtensorMap& mapB, const CUtensorMap& mapKV,
                  const half* qkvg, half* out,
                  int n, int heads, int rows, float scale,
                  size_t outRowStride, size_t outPosStride,
                  int sms, cudaStream_t stream);

bool launchColStreamBf16(const CUtensorMap& mapKV,
                         const half* qkvg, __nv_bfloat16* out,
                         int n, int heads, int rows, float scale,
                         size_t inRowStride, size_t inPosStride,
                         size_t outRowStride, size_t outPosStride,
                         int sms, cudaStream_t stream);

bool launchColStreamF16(const CUtensorMap& mapKV,
                        const half* qkvg, half* out,
                        int n, int heads, int rows, float scale,
                        size_t inRowStride, size_t inPosStride,
                        size_t outRowStride, size_t outPosStride,
                        int sms, cudaStream_t stream);

bool launchColResKvBf16(const CUtensorMap& mapKV,
                        const half* qkvg, __nv_bfloat16* out,
                        int n, int heads, int rows, float scale,
                        size_t inRowStride, size_t inPosStride,
                        size_t outRowStride, size_t outPosStride,
                        int sms, cudaStream_t stream);

bool launchColResKvF16(const CUtensorMap& mapKV,
                       const half* qkvg, half* out,
                       int n, int heads, int rows, float scale,
                       size_t inRowStride, size_t inPosStride,
                       size_t outRowStride, size_t outPosStride,
                       int sms, cudaStream_t stream);

}  // namespace tc5af2attn
