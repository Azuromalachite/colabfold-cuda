// f8wide12_sm12.h - Blackwell (sm_120a / sm_121a) fused wide-channel MXFP8 GridIn -> direct KV8/Vt8 + flash8 attention
// for C=256 (H=8, D=32: Protenix-2) and C=384 (H=12, D=32: OpenDDE).
//
// Default OFF (LF_WIDE_F8_SM12=0): 0 symbols, 0 getenv(), 0 SASS diff when off.
// Bitmask when compiled non-zero:
//   bit 0 (1): C=256, H=8,  D=32 (Protenix-2)
//   bit 1 (2): C=384, H=12, D=32 (OpenDDE)
// Runtime override env LF_WIDE_F8_SM12=0/1/2/3 masks compiled bits (never enables uncompiled bits).
// Separate TU (af3/src/f8wide12_sm12_tu.cu) listed in build.sh omit_sm120 so non-Blackwell builds skip compilation.
#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstddef>
#include <cstdint>
#include "pair16.h"

#ifndef LF_WIDE_F8_SM12
#define LF_WIDE_F8_SM12 0
#endif
#if LF_WIDE_F8_SM12 < 0 || LF_WIDE_F8_SM12 > 3
#error "LF_WIDE_F8_SM12 must be 0, 1, 2, or 3"
#endif

#ifndef LF_WIDE_F8_SM12_ENV
#define LF_WIDE_F8_SM12_ENV 0
#endif
#if LF_WIDE_F8_SM12_ENV != 0 && LF_WIDE_F8_SM12_ENV != 1
#error "LF_WIDE_F8_SM12_ENV must be 0 or 1"
#endif

#ifndef LF_WIDE_F8_SM12_MIN_SMS
#define LF_WIDE_F8_SM12_MIN_SMS 150
#endif
#if LF_WIDE_F8_SM12_MIN_SMS < 0
#error "LF_WIDE_F8_SM12_MIN_SMS must be >= 0"
#endif

#ifndef LF_WIDE_F8_SM12_MIN_N
#define LF_WIDE_F8_SM12_MIN_N 400
#endif
#if LF_WIDE_F8_SM12_MIN_N < 0
#error "LF_WIDE_F8_SM12_MIN_N must be >= 0"
#endif

#if LF_WIDE_F8_SM12 && !LF_PAIR_FP16

namespace f8w12 {

struct F8WideBuf {
  uint8_t* q8 = nullptr;   // [rows, n, Wd]
  uint8_t* kv8 = nullptr;  // [rows, heads, nTiles, 4096] (interleaved 2KB K8 + 2KB Vt8 per BK=64 tile)
  half*    g16 = nullptr;  // [rows, n, Wd]
  int nk = 0;              // (n + 63) & ~63
  float qScale8 = 0.f;     // (1/sqrt(32)) * LOG2E
};

constexpr size_t SMEM_256 = 512u + 4u * 4096u + 4u * 128u * 64u + 64u;       // 49,728 B (2 CTAs/SM)
constexpr size_t SMEM_384 = 512u + 3u * 4096u + 6u * 96u * 64u + 64u;       // 49,728 B (2 CTAs/SM)
constexpr size_t SMEM_ATTN_RR2 = 2u * (2u * 4096u + 128u * 64u * 2u);       // 49,152 B (2 CTAs/SM)
constexpr size_t SMEM_ATTN_RR4 = 2u * (4u * 4096u + 128u * 64u * 2u);       // 65,536 B (1 CTA/SM)

#if defined(LF_BUILD_NO_SM120) && LF_BUILD_NO_SM120

inline bool ready(cudaStream_t) { return false; }
inline bool encodeWeightMap64(CUtensorMap*, const uint8_t*, int, int) { return false; }
inline bool packWeights(const half*, uint8_t*, uint16_t*, int, int, unsigned*, cudaStream_t) { return false; }
inline bool packBiasWeights(const half*, half*, int, int, int, unsigned*, cudaStream_t) { return false; }
inline bool launchGridIn(int, bool, bool, const float*, const float*, const float*,
                         const CUtensorMap*, const uint16_t*, const float*, const F8WideBuf&,
                         const half*, half*, int, int, bool, float,
                         int, size_t, size_t, int, int, unsigned*, cudaStream_t) { return false; }
inline bool launchAttn(const F8WideBuf&, const half*, int, __nv_bfloat16*,
                       int, int, size_t, int, size_t, size_t, unsigned*, cudaStream_t) { return false; }

#else

bool ready(cudaStream_t stream);
bool encodeWeightMap64(CUtensorMap* out, const uint8_t* w8, int K, int N);
bool packWeights(const half* W, uint8_t* w8, uint16_t* sfW, int K, int N, unsigned* ovf, cudaStream_t stream);
bool packBiasWeights(const half* Wb, half* wbT, int C, int heads, int hPad, unsigned* ovf, cudaStream_t stream);
bool launchGridIn(int C, bool tr, bool fuseBias, const float* pair,
                  const float* lnScale, const float* lnOffset,
                  const CUtensorMap* tmW64, const uint16_t* sfW, const float* gateBias,
                  const F8WideBuf& outBuf,
                  const half* wbT, half* biasOut, int heads, int biasStride, bool biasSwap, float biasScale,
                  int n, size_t r0, size_t rows, int N, int Wd, unsigned* ovf, cudaStream_t stream);
bool launchAttn(const F8WideBuf& inBuf, const half* bias, int biasStride, __nv_bfloat16* out,
                int n, int heads, size_t rows, int sw, size_t outRowStride, size_t outPosStride,
                unsigned* pvOvf, cudaStream_t stream);

#endif

} // namespace f8w12

#endif
