// Separate translation unit for Hopper D=16 grid attention kernels (flash90.cuh).
#define LF_D16_PVOVF 1
#include "flash90_tu_state.cuh"
#include "flash90.cuh"

namespace fl90 {

void tu_run16(bool bf16Out, const half* qkvg, const half* bias, int stride, void* out, int n, int heads, size_t rows, float scale,
              const float* qBias, size_t ors, size_t ops, cudaStream_t stream, bool usePdl3, bool approx, unsigned* pvOvf) {
  fl90_tu::gStream = stream;
  fl90_tu::gPdl3 = usePdl3;
  fl90_tu::gApprox = approx;
  fl90_tu::gPvOvf = pvOvf;
  if (bf16Out) {
#if LF_AF2_ONLY_ON
    fprintf(stderr, "fl90: D=16 BF16 attention unavailable in LF_AF2_ONLY (rebuild with LF_AF2_ONLY=0)\n");
    exit(1);
#else
    runImpl<__nv_bfloat16, 16>(qkvg, bias, stride, static_cast<__nv_bfloat16*>(out), n, heads, rows, scale, qBias, ors, ops);
#endif
  } else {
    runImpl<half, 16>(qkvg, bias, stride, static_cast<half*>(out), n, heads, rows, scale, qBias, ors, ops);
  }
}

}  // namespace fl90
