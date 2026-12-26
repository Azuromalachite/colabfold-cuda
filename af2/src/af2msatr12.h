// af2msatr12.h - Blackwell (sm_120 / sm_121) single-pass TMA C=256 ReLU+bias MSA transition for AlphaFold 2 (cf-af2).
// Stock-identical E4M3 quantization (consumes f8m::weight layouts directly, 0 B extra weight/scratch VRAM).
// Set -DLF_AF2_MSATR12=0 for 0-diff opt-out.
#pragma once
#ifndef LF_AF2_MSATR12
#define LF_AF2_MSATR12 1
#endif
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstddef>
#include <cstdint>

namespace af2tr12 {
constexpr int C_WIDTH = 256;
constexpr int BM = 64;
constexpr size_t SMEM = 45616;  // 3 * 8192 (W TMA) + 4 * 64 * 64 (sX) + 64 * 64 (sH) + 48 (bar) + 512 (align)

struct Maps {
  CUtensorMap tmW1{};
  CUtensorMap tmW2{};
  int I = 0;
};

#if LF_AF2_MSATR12
bool ready();
// Encodes SWIZZLE_64B TMA maps directly over f8m::weight's existing [I][256] (w1) and [256][I] (w2) E4M3 buffers.
bool encodeMaps(const uint8_t* w1, const uint8_t* w2, int I, Maps& out);
void launch(const Maps& m, const __nv_fp8_e4m3* xn8, __nv_bfloat16* x,
            const float* lnScale, const float* lnOffset,
            const float* b1, const float* b2,
            float s1, float s2, size_t rows, unsigned* ovf, cudaStream_t stream);
#endif
}  // namespace af2tr12
