// Separate translation unit for Hopper D=32 resident-bias grid attention kernels (flash90.cuh).
#define LF_D32_PVOVF 1
#include "flash90_tu_state.cuh"
#include "flash90.cuh"
#if defined(LF_OFOLD_SPATT) && (LF_OFOLD_SPATT < 0 || LF_OFOLD_SPATT > 1)
#error "LF_OFOLD_SPATT must be 0 or 1"
#endif
#if LF_Q16_BYTES == 2
#include "q16bprobe.h"
#endif
#if LF_O16_BYTES == 2
#define LF_O16B_TU
#include "o16bprobe.h"
#endif

namespace fl90 {

void tu_run32(bool bf16Out, const half* qkvg, const half* bias, int stride, void* out, int n, int heads, size_t rows, float scale,
              const float* qBias, size_t ors, size_t ops, cudaStream_t stream, bool usePdl3, bool approx, size_t irs, size_t ips, unsigned* pvOvf) {
  fl90_tu::gStream = stream;
  fl90_tu::gPdl3 = usePdl3;
  fl90_tu::gApprox = approx;
  fl90_tu::gPvOvf = pvOvf;
#if LF_Q16_BYTES == 2
  half* widened = nullptr;
  qkvg = q16bWiden(qkvg, n, heads, rows, scale, widened);
#endif
  if (irs) {                          // (runStrided)
    if (GATE_OUT.in) { fprintf(stderr, "flash90: a strided grid under GATE_OUT\n"); lfExit(1); }
    if (bf16Out) runR<4, 3, __nv_bfloat16, 1, 32>(qkvg, bias, stride, static_cast<__nv_bfloat16*>(out), n, heads, rows, scale, qBias, ors, ops, irs, ips);
    else runR<4, 3, half, 1, 32>(qkvg, bias, stride, static_cast<half*>(out), n, heads, rows, scale, qBias, ors, ops, irs, ips);
  } else if (bf16Out) runImpl<__nv_bfloat16, 32>(qkvg, bias, stride, static_cast<__nv_bfloat16*>(out), n, heads, rows, scale, qBias, ors, ops);
  else runImpl<half, 32>(qkvg, bias, stride, static_cast<half*>(out), n, heads, rows, scale, qBias, ors, ops);
#if LF_Q16_BYTES == 2
  if (widened) CK(cudaFreeAsync(widened, stream));
#endif
}

#if defined(LF_OFOLD_SPATT) && LF_OFOLD_SPATT
bool tu_d32HopperReady() {
  cudaFuncAttributes aD32{};
  const bool d32Ok = (cudaFuncGetAttributes(&aD32, flash90K<4, 3, FlOut<half>, 1, 32>) == cudaSuccess) &&
                     (aD32.ptxVersion >= 90 || aD32.binaryVersion >= 90);
  if (!d32Ok) (void)cudaGetLastError();
  return d32Ok;
}
#endif

}  // namespace fl90
