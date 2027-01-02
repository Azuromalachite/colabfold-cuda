// triout8_12.h - Opt-in default-OFF Blackwell (sm_120a / sm_121a) single-pass MXFP8
// fused Triangle Output for RFD4-Proteina (cH=256 -> cZ=384, half xT/z, F8 nextNorm or float2 stats).
#pragma once
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

#ifndef LF_RFD4P_TRIOUT8_SM12
#define LF_RFD4P_TRIOUT8_SM12 0
#endif
#ifndef LF_RFD4P_T2_U8_SM12
#define LF_RFD4P_T2_U8_SM12 0
#endif

namespace rfd4p {
namespace triout8_12 {

inline constexpr int C_IN = 256;
inline constexpr int C_OUT = 384;
inline constexpr int NW = 4;
inline constexpr int R_ROWS = NW * 16;  // 64
inline constexpr size_t SMEM_BYTES = (size_t)C_IN * 64u * 2u + 2u * 3u * 8u + 512u;  // 33,328 B (3 CTAs/SM)

struct PackedW {
  uint8_t* w8 = nullptr;   // [384, 256] E4M3 (kperm on K, nperm32 on N)
  uint4* sfW = nullptr;    // [6 * 4 * 8] uint4 packed UE8M0
  CUtensorMap tmW{};
};

bool ready(bool capturing = false);

bool packWeights(const float* wz, uint8_t* w8, uint4* sfW, PackedW& out, cudaStream_t stream);

bool launch(const PackedW& pw,
            const half* prod, const float* cnScale, const float* cnOffset,
            const float* zBias, const half* gate, const float* pairMask, half* z,
            void* nextNorm, bool nextIsF8, const float* nextW, const float* nextB,
            float2* statsOut, size_t rows, size_t ps, unsigned gn, unsigned gnp,
            cudaStream_t stream, const uint8_t* gateU8 = nullptr);

}  // namespace triout8_12
}  // namespace rfd4p
