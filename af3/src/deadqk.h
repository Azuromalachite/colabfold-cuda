// deadqk.h - Opt-in Exact Dead-QK Head Collapse for pair/grid attention.
// Default OFF (LF_DEAD_QK_HEADS=0): compiles out completely with 0/0 SASS diff.
//
// When a pair-attention head h has exact-zero W_Q[h] == 0 or W_K[h] == 0 after
// --fast FP16 weight conversion (and zero Q/K biases), its attention logits
// S[r, h, i, j] = B[h, i, j] are mathematically independent of batch row r:
//   1. Compute P[h, i, j] = softmax_j(B[h, i, j]) ONCE in O(N^2),
//   2. Compute O[r, h, i, d] = (sum_j P[h, i, j] V[r, h, j, d]) * sigmoid(G[r, h, i, d])
//      via dense Tensor Core GEMM with fused gate epilogue.
// Heads are dynamically scanned and permuted [live..., dead...] in place at weight-load time.
#pragma once
#ifndef LF_DEAD_QK_HEADS
#define LF_DEAD_QK_HEADS 0
#endif
#ifndef LF_DEAD_QK_LOG
#define LF_DEAD_QK_LOG 0
#endif
#if LF_DEAD_QK_HEADS != 0 && LF_DEAD_QK_HEADS != 1
#error "LF_DEAD_QK_HEADS must be 0 or 1"
#endif

#if LF_DEAD_QK_HEADS
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace deadqk {

// Weight-load dynamic scanner & in-place head-axis permuters (compiled in deadqk_tu.cu).
void launchScanHeads(const float* w, int H, int D, int C, int* nonZero, cudaStream_t stream);
void launchPermuteHeadMajor(const float* src, float* dst, const int* perm, int H, size_t blockElems, cudaStream_t stream);
void launchPermuteChannelHead(const float* src, float* dst, const int* perm, int C, int H, int D, cudaStream_t stream);

// Readiness checks (called outside graph capture, cached per device).
bool ready16(int cc);
bool ready8(int cc);

// 16-bit (sm_80+) exact dead-QK collapse:
//   Pass 1: O(N^2) FP32 softmax of bias[liveHeads..liveHeads+nDead-1] -> P [nDead, n, biasStride] (half, tail zero-padded).
//   Pass 2: Dense Tensor Core PV + fused sigmoid(G) epilogue + pvOvf finite check.
void launchSoftmax16(const half* bias, half* P, int liveHeads, int nDead,
                     int n, int biasStride, cudaStream_t stream);

void launchPv16Half(const half* qkvg, const half* P, int pStride, half* out,
                    int liveHeads, int nDead, int n, int heads, size_t rows,
                    size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                    unsigned* pvOvf, cudaStream_t stream);

void launchPv16Bf16(const half* qkvg, const half* P, int pStride, __nv_bfloat16* out,
                    int liveHeads, int nDead, int n, int heads, size_t rows,
                    size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                    unsigned* pvOvf, cudaStream_t stream);

// 8-bit ada384 (sm_89, sm_120/121) exact dead-QK collapse:
//   Pass 1: O(N^2) FP32 softmax of E5M2 bias8 -> E4M3 P8 * 128 [nDead, NQ, NK] (tail zero-padded).
//   Pass 2: Dense E4M3 mma.m16n8k32.f16 PV (scaled by 1/128) + fused sigmoid(G8) -> out8 + ovf check.
void launchPv8Ada384(const __nv_fp8_e4m3* Vt8, const __nv_fp8_e4m3* G8,
                     const __nv_fp8_e4m3* bias8, __nv_fp8_e4m3* P8, __nv_fp8_e4m3* out8,
                     int liveHeads, int nDead, int n, int NQ, int NK, int heads,
                     unsigned* pvOvf, cudaStream_t stream);

}  // namespace deadqk
#endif
