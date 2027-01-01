// gridin16_sm12.h - Blackwell (sm_120a / sm_121a) 0-ULP bit-exact single-pass fused
// LayerNorm + PairBias + Q/K/V/Gate 2D TMA wide-pair grid input projection (C in {256, 320, 384, 448, 512}).
//
// Dedicated translation unit (gridin16_sm12_tu.cu) so non-Blackwell builds and
// --define=LF_GRIDIN16_TMA_SM12=0 emit 0 symbols and leave af3.o SASS untouched.
// Strictly arch-guarded by __CUDA_ARCH_FEAT_SM120_ALL || __CUDA_ARCH_FEAT_SM121_ALL
// with a portable cudaFuncGetAttributes runtime probe, dynamic cuTensorMapEncodeTiled lookup
// (LDD_LIBCUDA=0), and clean fallback on plain sm_120 and all non-Blackwell architectures.
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstddef>
#include <cstdint>

#ifndef LF_GRIDIN16_TMA_SM12
#define LF_GRIDIN16_TMA_SM12 0
#endif
#if LF_GRIDIN16_TMA_SM12 != 0 && LF_GRIDIN16_TMA_SM12 != 1
#error "LF_GRIDIN16_TMA_SM12 must be 0 or 1"
#endif
#ifndef LF_GRIDIN16_TMA_SM12_ENV
#define LF_GRIDIN16_TMA_SM12_ENV 0
#endif
#if LF_GRIDIN16_TMA_SM12_ENV != 0 && LF_GRIDIN16_TMA_SM12_ENV != 1
#error "LF_GRIDIN16_TMA_SM12_ENV must be 0 or 1"
#endif
#ifndef LF_GRIDIN16_TMA_SM12_MIN_SMS
#define LF_GRIDIN16_TMA_SM12_MIN_SMS 150
#endif
#if LF_GRIDIN16_TMA_SM12_MIN_SMS < 0
#error "LF_GRIDIN16_TMA_SM12_MIN_SMS must be >= 0"
#endif

namespace gridin16sm12 {

#if LF_GRIDIN16_TMA_SM12 && !defined(LF_BUILD_NO_SM120)
// Probes linked sm_120a/sm_121a device code and sets dynamic SMEM attributes on the current device.
// Safe to call repeatedly; no-op inside CUDA Graph capture.
void warm();

// Returns true iff the current device is initialized and ready for width C.
bool readyFor(int C);

// Packs row-major W_qkvg[C, N] -> W_t[N, C] and W_bias[C, heads] -> Wb_t[16, C] (rows >= heads zeroed).
bool packWeights(const half* wQkvg, int C, int N, half* wtOut,
                 const half* wBias, int heads, half* wbOut, cudaStream_t stream);

// Single-pass fused BF16-pair LayerNorm + optional 16-head PairBias + A-resident 64x256 2D TMA
// FP16-weight / FP32-accum QKV/Gate projection (+ optional inline gateBias).
// 0-ULP bit-exact to lnNormHeadsK + cuBLASLt linear<half, half> (+ launchAddGateBias).
bool launch(int C, bool tr,
            const __nv_bfloat16* pair, const float* lnScale, const float* lnOffset,
            const half* wtQkvg, const half* wbTrans, const float* gateBias,
            half* qkvgOut, half* biasOut,
            int n, int Wd, int heads, int biasStride, bool biasSwap, float biasScale,
            size_t q0, size_t count, cudaStream_t stream);
#else
inline void warm() {}
inline bool readyFor(int) { return false; }
inline bool packWeights(const half*, int, int, half*, const half*, int, half*, cudaStream_t) { return false; }
inline bool launch(int, bool, const __nv_bfloat16*, const float*, const float*,
                   const half*, const half*, const float*, half*, half*,
                   int, int, int, int, bool, float, size_t, size_t, cudaStream_t) { return false; }
#endif

}  // namespace gridin16sm12
