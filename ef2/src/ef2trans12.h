// ef2trans12.h - Blackwell (sm_120 / sm_121) single-pass zero-scratch fused C=256 SwiGLU pair transition for cf-ef2.
// Compiles cleanly across all target archs; set -DLF_EF2_TRANS12=0 for 0-diff opt-out.
#pragma once
#ifndef LF_EF2_TRANS12
#define LF_EF2_TRANS12 0
#endif
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstddef>
#include <cstdint>

namespace ef2tr12 {
constexpr int C_WIDTH = 256;
constexpr int BM = 64;
constexpr size_t SMEM = 45616;  // 3 * 8192 (W TMA) + 4 * 64 * 64 (sX) + 64 * 64 (sH) + 48 (bar) + 512 (align)

struct PackedW {
  uint8_t* w1 = nullptr;   // [(I/64)*128][256] e4m3
  uint8_t* w2 = nullptr;   // [256][I] e4m3
  CUtensorMap tmW1{};
  CUtensorMap tmW2{};
  float invS1 = 1.f;
  float invS2 = 1.f;
  int I = 0;
};

#if LF_EF2_TRANS12
bool ready();
// Computes stock-identical per-tensor 448/amax E4M3 packing for W1 [256][2*I] and W2 [I][256] into
// caller-allocated device buffers w1Dst (size (I/64)*128*256) and w2Dst (size 256*I) on packStream,
// encodes SWIZZLE_64B TMA maps, and returns false if non-finite weights or TMA encode failure occurs.
bool packWeights(const half* dW1, const half* dW2, int I,
                 uint8_t* w1Dst, uint8_t* w2Dst,
                 PackedW& out, unsigned* dOvf, cudaStream_t packStream,
                 uint32_t* dTmp3 = nullptr);
void launch(const PackedW& pw, __nv_bfloat16* pair,
            const float* lnScale, const float* lnOffset,
            size_t rows, unsigned* dOvf, cudaStream_t stream);
#endif
}  // namespace ef2tr12
