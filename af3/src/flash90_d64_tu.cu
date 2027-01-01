// Separate translation unit for Hopper D=64 grid attention kernels (flash90.cuh).
// Omitted by --models= when no named model has 64-wide heads (UNITS['d64']).
#include "af2_only.h"
#if LF_AF2_ONLY_ON
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
namespace fl90 {
void tu_run64(bool, const half*, const half*, int, void*, int, int, size_t, float,
              const float*, size_t, size_t, cudaStream_t, bool, bool, unsigned*) {
  fprintf(stderr, "fl90: D=64 attention unavailable in LF_AF2_ONLY\n");
  exit(1);
}
void tu_runGated8_64(const half*, const half*, int, uint8_t*, int, int, size_t, float,
                     size_t, size_t, float, cudaStream_t, bool, bool, unsigned*) {
  fprintf(stderr, "fl90: D=64 gated attention unavailable in LF_AF2_ONLY\n");
  exit(1);
}
}  // namespace fl90
#else
#define LF_D16_PVOVF 1
#include "flash90_tu_state.cuh"
#include "flash90.cuh"

namespace fl90 {

void tu_run64(bool bf16Out, const half* qkvg, const half* bias, int stride, void* out, int n, int heads, size_t rows, float scale,
              const float* qBias, size_t ors, size_t ops, cudaStream_t stream, bool usePdl3, bool approx, unsigned* pvOvf) {
  fl90_tu::gStream = stream;
  fl90_tu::gPdl3 = usePdl3;
  fl90_tu::gApprox = approx;
  fl90_tu::gPvOvf = pvOvf;
  if (bf16Out) runImpl<__nv_bfloat16, 64>(qkvg, bias, stride, static_cast<__nv_bfloat16*>(out), n, heads, rows, scale, qBias, ors, ops);
  else runImpl<half, 64>(qkvg, bias, stride, static_cast<half*>(out), n, heads, rows, scale, qBias, ors, ops);
}

void tu_runGated8_64(const half* qkvg, const half* bias, int stride, uint8_t* out, int n, int heads, size_t rows, float scale,
                     size_t ors, size_t ops, float outSc, cudaStream_t stream, bool usePdl3, bool approx, unsigned* pvOvf) {
  fl90_tu::gStream = stream;
  fl90_tu::gPdl3 = usePdl3;
  fl90_tu::gApprox = approx;
  fl90_tu::gPvOvf = pvOvf;
  runGated8Impl<64>(qkvg, bias, stride, out, n, heads, rows, scale, ors, ops, outSc);
}

}  // namespace fl90
#endif
