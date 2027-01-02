// trimul_pure32_i8.h - CuBeans-evolved Pure-INT32 Single-Scale Row-Mean-Centered
// Strided-RHad256/128 Triangle Contraction (LF_TRI_PURE32_I8=0, default OFF, sm_80/86/89).
//
// Formal Bean spec: af3/src/bean/trimul_pure32_i8.bean
// Standalone TU:    af3/src/trimul_pure32_i8_tu.cu
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstddef>

#ifndef LF_TRI_PURE32_I8
#define LF_TRI_PURE32_I8 0
#endif

#ifndef LF_TRI_PURE32_MIN_NP
#define LF_TRI_PURE32_MIN_NP 512
#endif

// Max fraction of total card memory (cardBytes() / DIV) allowed for the fold-level work buffer.
// Decided once per fold from (length, cardBytes()) alone, never from live free memory.
#ifndef LF_TRI_PURE32_MEM_DIV
#define LF_TRI_PURE32_MEM_DIV 32
#endif

#if LF_TRI_PURE32_I8

namespace trimul_pure32_i8 {

inline constexpr const char* workKey = "tripure32.ws";
inline constexpr int maxNp = 3072;
#ifndef LF_TLS
#define LF_TLS
#endif
inline LF_TLS bool modelOn = false;
inline LF_TLS bool foldOn = false;    // this fold's one choice (af3.cu trunkRoom), from its length and the card's size alone

bool eligible(int cc, int np, size_t cs, int C);
bool ready();
size_t scratchBytes(int np, int C);
cudaError_t run(cudaStream_t stream, bool outgoing, int np, int C, float alpha,
                const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out,
                unsigned char* workBuf, unsigned* overflow = nullptr);

}  // namespace trimul_pure32_i8

#endif
