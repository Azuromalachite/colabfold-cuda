// Fused encoder projection + token aggregation on Hopper (sm_90a).
// Eligible five-sample non-chiral 200-step denoisers (16-bit and 8-bit) can select it.
#pragma once
#ifndef LF_ORBIT_AGG90
#define LF_ORBIT_AGG90 0
#endif
#if LF_ORBIT_AGG90 != 0 && LF_ORBIT_AGG90 != 1
#error "LF_ORBIT_AGG90 must be 0 or 1"
#endif
#if LF_ORBIT_AGG90 && !defined(LF_BUILD_NO_H90_ATTN)
namespace orbit90 {
#if defined(LF_AF3_MAIN_TU)
inline LF_TLS bool model = false;
#endif
void launch(const half* x, const half* wkm, int rows, const int4* tiles, const int4* spans,
            int ntiles, const float* snProj, float* out, cudaStream_t stream, bool usePdl);
}
#endif
