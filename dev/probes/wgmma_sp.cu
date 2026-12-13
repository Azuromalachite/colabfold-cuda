// probe: does the 2:4 sparse wgmma deliver twice the dense rate on this card? one warpgroup a block, A in registers, B in smem
#include <cuda_runtime.h>
#include <cstdio>
#include <chrono>
#include <cstdlib>
#define DEVI __device__ __forceinline__
DEVI uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVI uint64_t desc(uint32_t a) { return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62); }
#define ACC64 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}"
#define ACCARGS "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63])
DEVI void dense(float (&d)[64], const uint32_t (&a)[4], uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 " ACC64 ", {%64,%65,%66,%67}, %68, 1, 1, 1, 0;\n"
               : ACCARGS : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
DEVI void dense8(float (&d)[64], const uint32_t (&a)[4], uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 " ACC64 ", {%64,%65,%66,%67}, %68, 1, 1, 1;\n"
               : ACCARGS : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
DEVI void sparse8(float (&d)[64], const uint32_t (&a)[4], uint64_t b, uint32_t meta) {
  asm volatile("wgmma.mma_async.sp.sync.aligned.m64n128k64.f32.e4m3.e4m3 " ACC64 ", {%64,%65,%66,%67}, %68, %69, 0, 1, 1, 1;\n"
               : ACCARGS : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(meta));
}
#ifdef SPARSE
DEVI void sparse(float (&d)[64], const uint32_t (&a)[4], uint64_t b, uint32_t meta) {
  asm volatile("wgmma.mma_async.sp.sync.aligned.m64n128k32.f32.f16.f16 " ACC64 ", {%64,%65,%66,%67}, %68, %69, 0, 1, 1, 1, 0;\n"
               : ACCARGS : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(meta));
}
#endif
__global__ void __launch_bounds__(128, 1) probeK(int iters, int mode, float* out) {
  extern __shared__ __align__(1024) uint8_t smem[];
  for (int i = threadIdx.x; i < 32768 / 4; i += 128) reinterpret_cast<uint32_t*>(smem)[i] = 0x3c003c00u;   // halves of 1.0
  __syncthreads();
  float d[64];
#pragma unroll
  for (int e = 0; e < 64; ++e) d[e] = 0.f;
  uint32_t a[4] = {0x3c003c00u, 0x3c003c00u, 0x3c003c00u, 0x3c003c00u};
  const uint64_t b = desc(su(smem));
  for (int it = 0; it < iters; ++it) {
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    if (mode == 2) { dense8(d, a, b); dense8(d, a, b); dense8(d, a, b); dense8(d, a, b); }
    else if (mode == 3) { sparse8(d, a, b, 0x44444444u); sparse8(d, a, b, 0x44444444u); }
    else if (mode == 0) { dense(d, a, b); dense(d, a, b); dense(d, a, b); dense(d, a, b); dense(d, a, b); dense(d, a, b); dense(d, a, b); dense(d, a, b); }
#ifdef SPARSE
    else { sparse(d, a, b, 0x44444444u); sparse(d, a, b, 0x44444444u); sparse(d, a, b, 0x44444444u); sparse(d, a, b, 0x44444444u); }
#endif
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  }
  if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = d[0];
}
int main() {
  float* out; cudaMalloc(&out, 4);
  cudaFuncSetAttribute(probeK, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
  for (int mode = 0; mode < 4; ++mode) {
#ifndef SPARSE
    if (mode) break;
#endif
    const int iters = 200000;
    probeK<<<132, 128, 65536>>>(1000, mode, out); cudaDeviceSynchronize();
    auto t0 = std::chrono::steady_clock::now();
    probeK<<<132, 128, 65536>>>(iters, mode, out); cudaError_t e = cudaDeviceSynchronize();
    double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    float v = 0; cudaMemcpy(&v, out, 4, cudaMemcpyDeviceToHost);
    const double kPerIt = 128.0;                     // both arms cover K = 128 an iteration: 8 dense k16 or 4 sparse k32
    printf("%s: %s, %.3f s, d[0] = %g - %.0f TFLOPS of dense-equivalent work (m64 n128 K %g an iteration)\n", mode == 0 ? "f16 dense (k16 x 8)" : mode == 1 ? "f16 sparse 2:4 (k32 x 4)" : mode == 2 ? "e4m3 dense (k32 x 4)" : "e4m3 sparse 2:4 (k64 x 2)",
           cudaGetErrorString(e), s, v, 132.0 * iters * 64 * 128 * kPerIt * 2 / s / 1e12, kPerIt);
  }
  return 0;
}
