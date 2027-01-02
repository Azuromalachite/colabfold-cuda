// ef2dn8.h - Default-OFF fused sm_80+ atom QKV/FFN kernels (separate TU ef2dn8_tu.cu):
//   - LF_EF2_ATOMFUSE        : fused sm_80+ atom QKV-prep and attnOut/FFN kernels (10 -> 3 launches)
//   - LF_EF2_SWA_SHARE4_SM12 : allow SWA_SHARE4 on sm_120 / sm_121
#pragma once

#ifndef LF_EF2_ATOMFUSE
#define LF_EF2_ATOMFUSE 0
#endif
#ifndef LF_EF2_SWA_SHARE4_SM12
#define LF_EF2_SWA_SHARE4_SM12 1
#define LF_EF2_SWA_SHARE4_SM12_AUTO 1
#else
#define LF_EF2_SWA_SHARE4_SM12_AUTO 0
#endif
#if LF_EF2_SWA_SHARE4_SM12 != 0 && LF_EF2_SWA_SHARE4_SM12 != 1
#error "LF_EF2_SWA_SHARE4_SM12 must be 0 or 1"
#endif

#if LF_EF2_ATOMFUSE
#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace dnatom {
constexpr size_t QKV_SMEM = 32768;   // 16,384 B sX + 2 * 8,192 B sW
constexpr size_t FFN_SMEM = 40960;   // 16,384 B sX + 3 * 8,192 B sW

bool readyQkv(int cc);
bool readyFfn(int cc);

// wqkvg: [128 k][512 n] row-major -> dst: [16][32 n][128 k] row-major (4Q, 4K, 4V, 4G)
void packQkvW(const half* wqkvg, half* dst, cudaStream_t stream);

// wao: [128 k][128 n], wup: [128 k][2H n] (0..H-1 gate, H..2H-1 val), wdn: [H k][128 n]
// -> dst: [4 + 3*(H/32)][4096] halves (4 attnOut [32n][128k], then per 32-col chunk: gate [32n][128k], val [32n][128k], dn [128n][32k])
void packFfnW(const half* wao, const half* wup, const half* wdn, half* dst, int H, cudaStream_t stream);

void launchQkv(const float* x, const half* mod, const float* cosT, const float* sinT,
               const half* pw, uint16_t* qkv16, half* gate, int A, int S, cudaStream_t stream);

void launchFfn(float* x, const half* ctxh, const half* mod, const half* pw,
               int A, int H, int S, cudaStream_t stream);
}  // namespace dnatom
#endif
