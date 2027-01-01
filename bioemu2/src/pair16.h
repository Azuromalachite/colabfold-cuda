// pair16.h - BioEmu-2 BF16 pair trunk (PAIR16) + Hopper blocks16Hopper accelerator.
// Default-OFF compile-time opt-in: --define=LF_BE2_PAIR16=1.
// Pure compile-time control by default (zero std::getenv, zero exit printers, zero per-launch locks).
// Optional diagnostic env/trace overrides require --define=LF_BE2_PAIR16_ENV=1 (default 0).
#pragma once

#ifndef LF_BE2_PAIR16
#define LF_BE2_PAIR16 0
#endif

#if LF_BE2_PAIR16 != 0 && LF_BE2_PAIR16 != 1
#error "LF_BE2_PAIR16 must be 0 or 1"
#endif

#if LF_BE2_PAIR16
#ifndef LF_BE2_PAIR16_ENV
#define LF_BE2_PAIR16_ENV 0
#endif
#if LF_BE2_PAIR16_ENV != 0 && LF_BE2_PAIR16_ENV != 1
#error "LF_BE2_PAIR16_ENV must be 0 or 1"
#endif

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include "pair16_policy.h"

namespace be2_pair16 {

void toBf16(const float* in, __nv_bfloat16* out, size_t n, cudaStream_t stream);
void fromBf16(const __nv_bfloat16* in, float* out, size_t n, cudaStream_t stream);
void addToBf16(const float* a, const float* b, __nv_bfloat16* out, size_t n, cudaStream_t stream);
void addBiasIntoBf16(__nv_bfloat16* z16, const float* add, const float* bias, size_t rows, int C, cudaStream_t stream);
void lnBf16ToHalf(const __nv_bfloat16* x, half* y, size_t rows, const float* scale, const float* offset, cudaStream_t stream);
void pwaNormProjBf16(const __nv_bfloat16* z16, const float* scale, const float* bias, const float* projW, float* b, size_t Pn, cudaStream_t stream);
void transposeColsFloat(const float* src, float* dst, int out, int in, cudaStream_t stream);

bool hasOutIn16Support();
bool launchTriOutIn16(const __nv_bfloat16* prod, float* pair, __nv_bfloat16* ab,
                      const half* wOut, const half* wIn,
                      const float* gi, const float* bi, const float* go, const float* bo,
                      const float* gin, const float* bin,
                      int L, int Lp, int sms, cudaStream_t stream);

#if LF_BE2_PAIR16_ENV
bool envEnabled();
int envOutIn16MinT();
bool envTraceEnabled();
#endif

}  // namespace be2_pair16
#endif
