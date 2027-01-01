// s2q90.h - Hopper (sm_90a) WGMMA packed-weight s2qAtomSwiglu accelerator for BioEmu-2.
// Default-OFF compile-time opt-in: --define=LF_BE2_S2Q_SM90=1 (0 std::getenv() calls).
#pragma once

#include "s2q90_policy.h"

#if LF_BE2_S2Q_SM90
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace be2_s2q90 {

bool ready(bool capturing = false);
size_t packedBytes(int I);
void packFromF32(const float* w1, const float* w2, half* out, int I, cudaStream_t stream);
bool launch(const half* xa, const half* w12Atom, const half* h12U, const half* h12Vb,
            const float2* atomScale, const int* atomTok, const int* atomPad, half* g,
            size_t rBase, int rCount, int sBase, int N, int T, int I,
            bool capturing, cudaStream_t stream);

}  // namespace be2_s2q90
#endif
