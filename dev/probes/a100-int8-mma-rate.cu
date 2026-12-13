// the INT8 tensor pipe's rate against the warps resident on an SM: registers only, NA accumulators a warp
#include "../../af3/src/common.cuh"
#include "../../af3/src/flash.cuh"
#include "../../ef2/src/i8mma.cuh"
template <int NA>
__global__ void rateK(int iters, int* out) {
  uint32_t fa[4] = {threadIdx.x * 2654435761u, 0x01020304u, blockIdx.x + 7u, 0x7f7f0101u}; uint32_t b0 = threadIdx.x * 40503u, b1 = 0x01010101u;
  int acc[NA][4];
#pragma unroll
  for (int t = 0; t < NA; ++t) { acc[t][0] = 0; acc[t][1] = 0; acc[t][2] = 0; acc[t][3] = 0; }
#pragma unroll 1
  for (int i = 0; i < iters; ++i) {
#pragma unroll
    for (int t = 0; t < NA; ++t) ti8::mmaS8(acc[t], fa, b0, b1);
  }
  int s = 0;
#pragma unroll
  for (int t = 0; t < NA; ++t) s += acc[t][0] + acc[t][3];
  if (threadIdx.x == 0) out[blockIdx.x] = s;
}
int main() {
  CK(cudaStreamCreate(&STREAM)); int* o; CK(cudaMalloc(&o, 4096 * 4));
  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  const int iters = 20000;
  for (int na : {1, 4, 12}) for (int warps : {1, 2, 4, 8, 16, 17, 24, 32}) for (int bps : {1, 2}) {
    if (warps * bps > 64) continue;
    auto go = [&] { if (na == 1) rateK<1><<<108 * bps, warps * 32, 0, STREAM>>>(iters, o); else if (na == 4) rateK<4><<<108 * bps, warps * 32, 0, STREAM>>>(iters, o); else rateK<12><<<108 * bps, warps * 32, 0, STREAM>>>(iters, o); };
    go(); CK(cudaStreamSynchronize(STREAM));
    CK(cudaEventRecord(e0, STREAM)); go(); CK(cudaEventRecord(e1, STREAM)); CK(cudaEventSynchronize(e1));
    float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
    const double mmas = 108.0 * bps * warps * iters * na;
    printf("NA %2d, %2d warps x %d blocks an SM: %6.1f TOP/s  (%.2f ns an MMA an SM)\n", na, warps, bps, mmas * 16 * 8 * 32 * 2 / (ms * 1e-3) / 1e12, ms * 1e6 / (mmas / 108));
  }
  return 0;
}
