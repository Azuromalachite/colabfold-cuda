// Thin link-time bridge for OFold Block-Sparse TriAttn on Hopper (LF_OFOLD_SPATT).
// Kept out of shared flash90_long.h / seer_meta.cuh so non-OFold TUs stay 100% untouched.
#pragma once

#if defined(LF_OFOLD_SPATT) && (LF_OFOLD_SPATT < 0 || LF_OFOLD_SPATT > 1)
#error "LF_OFOLD_SPATT must be 0 or 1"
#endif

#if defined(LF_OFOLD_SPATT) && LF_OFOLD_SPATT
#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace seer {
bool ofold16SelectorReadyTU();
void launchOfold16JointSelectorTU(const half* qkvg, const half* bias, int n, int rows, int chunkRow0,
                                  int stride, int heads, uint64_t chainFloor, float qScale, bool computeBias,
                                  float* bMax, uint32_t* spBuf, cudaStream_t stream);
}  // namespace seer

namespace fl90 {
#if defined(LF_BUILD_NO_H90_ATTN)
inline bool tu_ofoldSparse16Ready() { return false; }
inline bool tu_runOfoldSparse16(const half*, const half*, int, void*, int, int, size_t, int,
                                float, float, uint64_t, bool, float*, uint32_t*,
                                unsigned*, cudaStream_t, bool) {
  return false;
}
#else
bool tu_ofoldSparse16Ready();
bool tu_runOfoldSparse16(const half* qkvg, const half* bias, int stride, void* outBf16,
                         int n, int heads, size_t rows, int chunkRow0,
                         float scale, float outSc, uint64_t chainFloor, bool computeBias,
                         float* bMax, uint32_t* spBuf, unsigned* pvOvf,
                         cudaStream_t stream, bool usePdl3);
#endif
}  // namespace fl90
#endif
