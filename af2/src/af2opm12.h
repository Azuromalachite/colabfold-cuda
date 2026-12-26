// af2opm12.h - Blackwell (sm_120a / sm_121a) Single-Kernel Fused MXFP8 Deep Outer Product Mean (O=32, C=128) for cf-af2.
// Separate translation unit (af2opm12_tu.cu) so af2.cu's unit is untouched and -DLF_AF2_OPM12=0 restores stock SASS bit-exact.
//
// Compile-time knob (-DLF_AF2_OPM12=<0|1>, default 0 until its output is scored: the product and the output weight are 8-bit too):
//   0 : compiled out (0-diff pure-SASS opt-out)
//   1 : active on sm_120a / sm_121a for deep OPM (128 < S <= 1024, O=32, C=128) in default/--fp8 mode
#pragma once
#ifndef LF_AF2_OPM12
#define LF_AF2_OPM12 0
#endif
#if LF_AF2_OPM12
#include <cstddef>
#include <cstdint>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace af2opm12 {

inline constexpr size_t MX_SMEM = 84048;

struct PackedW {
  uint8_t* w8 = nullptr;     // [128][1024] E4M3 (e-permuted for zero-shuffle sP)
  uint32_t* sfW = nullptr;   // [8][128] packed UE8M0 scales (0xFF on non-finite block)
  CUtensorMap tmW{};
};

// Runtime probe: checks sm_120a / sm_121a SASS via 32-thread launch-bound probe, resolves TMA encoder, raises MX_SMEM.
bool ready();

// Zero-sync async W_out [1024][128] f16 -> MXFP8 packer + TMA map encoder.
// Encodes non-finite elements as E4M3 NaN (0x7F) + block scale UE8M0 NaN (0xFF) and flags *ovf so resident caches
// propagate NaN on every reuse even with zero activations (zero host sync, capture-safe).
bool packWOut(const half* wOut, uint8_t* w8, uint32_t* sfW, PackedW& out, unsigned* ovf, cudaStream_t stream);

// Single-kernel fused MXFP8 OPM (opmPackLRMx8K + af2OpmFusedMx8K<PT, GRP=8>):
// Pre-encodes tmL & tmR before launching any kernel; returns false without launching on invalid args/alignment.
bool run(bool pair16, const half* L, const half* R, uint8_t* lrBuf, uint32_t* sfBuf,
         const PackedW& pw, const float* bias, const float* norm, float* pair,
         int n, int S, unsigned* ovf, cudaStream_t stream);

}  // namespace af2opm12
#endif
