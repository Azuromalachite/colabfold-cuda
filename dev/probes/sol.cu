// sol.cu - this card's speed of light, MEASURED: what bounds a kernel here.
//   1. the tensor cores' rate with nothing else in the way (operands resident in shared memory): f16 and e4m3, MAC/s
//   2. global memory: read and write bandwidth over a buffer far past L2
//   3. L2 -> shared memory by TMA, a block an SM: bytes/s an SM and summed
//   4. a launch: an empty kernel after another, us
// nvcc -O2 -std=c++17 -arch=sm_90a dev/probes/sol.cu -o sol -lcuda && ./sol
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <vector>
#define DEVI __device__ __forceinline__
#define CK(x) do { auto e_ = (x); if (e_ != 0) { fprintf(stderr, "error %d at line %d\n", (int)e_, __LINE__); exit(1); } } while (0)
DEVI uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVI uint64_t desc(uint32_t a) { return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62); }
DEVI void wgFence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEVI void wgCommit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
DEVI void wgWait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
DEVI void mma_f16(float (&d)[64], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]) : "l"(da), "l"(db));
}

DEVI void mma_e8(float (&d)[64], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, 1, 1, 1;\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]) : "l"(da), "l"(db));
}

template <int KIND, int WGS>   // KIND 0: f16 m64n128k16, 1: e4m3 m64n128k32; WGS warpgroups a block
__global__ void __launch_bounds__(WGS * 128, 1) tensorK(int iters, float* sink) {
  extern __shared__ __align__(1024) uint8_t sm[];
  for (int i = threadIdx.x; i < 32768; i += blockDim.x) sm[i] = 0;
  __syncthreads();
  float acc[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) acc[i] = 0.f;
  const uint64_t da = desc(su(sm)), db = desc(su(sm) + 16384);
  for (int it = 0; it < iters; ++it) {
    wgFence();
#pragma unroll
    for (int k = 0; k < 16; ++k) { if constexpr (KIND == 0) mma_f16(acc, da, db); else mma_e8(acc, da, db); }
    wgCommit(); wgWait0();
  }
  if (threadIdx.x == 0 && blockIdx.x == 0) *sink = acc[0];
}
// the same e4m3 products with the operands WALKED as a kernel walks them: a 64 x 512 tile (32 KB) against a 128 x 512 weight
// tile (64 KB), sixteen k-steps over four slabs - does reading both operands out of shared memory hold the tensor pipe back?
template <int WGS>
__global__ void __launch_bounds__(WGS * 128, 1) tensorWalkK(int iters, float* sink) {
  extern __shared__ __align__(1024) uint8_t sm[];
  for (int i = threadIdx.x; i < 2 * 32768 + 65536; i += blockDim.x) sm[i] = 0;
  __syncthreads();
  float acc[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) acc[i] = 0.f;
  const uint32_t aU = su(sm) + (threadIdx.x >> 7) * 32768, wU = su(sm) + 65536;
  for (int it = 0; it < iters; ++it) {
    wgFence();
#pragma unroll
    for (int sl = 0; sl < 4; ++sl)
#pragma unroll
      for (int k = 0; k < 4; ++k) mma_e8(acc, desc(aU + sl * 8192 + k * 32), desc(wU + sl * 16384 + k * 32));
    wgCommit(); wgWait0();
  }
  if (threadIdx.x == 0 && blockIdx.x == 0) *sink = acc[0];
}
__global__ void readK(const uint4* __restrict__ a, size_t n, unsigned* sink) {
  unsigned s = 0;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) s += a[i].x;
  if (s == 0x12345678u) *sink = s;
}
__global__ void writeK(uint4* __restrict__ a, size_t n) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) a[i] = make_uint4(1, 2, 3, 4);
}
DEVI void barInit(uint64_t* b, uint32_t c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(b)), "r"(c) : "memory"); }
DEVI void barExpect(uint64_t* b, uint32_t bytes) { asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" :: "r"(su(b)), "r"(bytes) : "memory"); }
DEVI void barWait(uint64_t* b, uint32_t phase) { uint32_t ok = 0; while (!ok) asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"(su(b)), "r"(phase) : "memory"); }
// a block an SM streaming `iters` x 128 KB of an L2-resident buffer into shared memory by TMA
__global__ void __launch_bounds__(128, 1) tmaK(const __grid_constant__ CUtensorMap m, int iters, int rowsTotal) {
  extern __shared__ __align__(1024) uint8_t sm[];
  uint64_t* bar = reinterpret_cast<uint64_t*>(sm + 131072);
  if (threadIdx.x == 0) { barInit(bar, 1); asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int it = 0; it < iters; ++it) {
      barExpect(bar, 131072);
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const int row = (int)(((size_t)blockIdx.x * 64 + (size_t)it * 64 * gridDim.x + s * 128) % (size_t)(rowsTotal - 128));
        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
                     :: "r"(su(sm) + s * 16384), "l"(&m), "r"(su(bar)), "r"(0), "r"(row & ~127) : "memory");
      }
      barWait(bar, it & 1);
    }
  }
}
__global__ void emptyK() {}
int main() {
  int dev, sms; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, dev));
  printf("%s: %d SMs, L2 %.0f MB\n", pr.name, sms, pr.l2CacheSize / 1048576.0);
  auto secs = [](auto&& f) { cudaDeviceSynchronize(); auto t0 = std::chrono::steady_clock::now(); f(); cudaDeviceSynchronize(); return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
  float* sink; CK(cudaMalloc(&sink, 64));
  // 1. tensor cores
  auto tens = [&](auto kern, int wgs, double macPerCall, const char* name) {
    CK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
    const int iters = 20000; kern<<<sms, wgs * 128, 65536>>>(100, sink);
    const double s = secs([&] { kern<<<sms, wgs * 128, 65536>>>(iters, sink); });
    const double mac = (double)sms * wgs * iters * 16 * macPerCall;
    printf("  tensor cores, %-34s %7.1f T MAC/s  (%.0f TFLOPS)  %.2f T MAC/s an SM\n", name, mac / s / 1e12, 2 * mac / s / 1e12, mac / s / 1e12 / sms);
  };
  tens(tensorK<0, 1>, 1, 64.0 * 128 * 16, "f16 m64n128k16, 1 warpgroup an SM");
  tens(tensorK<0, 2>, 2, 64.0 * 128 * 16, "f16, 2 warpgroups an SM");
  tens(tensorK<0, 4>, 4, 64.0 * 128 * 16, "f16, 4 warpgroups an SM");
  tens(tensorK<1, 1>, 1, 64.0 * 128 * 32, "e4m3 m64n128k32, 1 warpgroup an SM");
  tens(tensorK<1, 2>, 2, 64.0 * 128 * 32, "e4m3, 2 warpgroups an SM");
  tens(tensorK<1, 4>, 4, 64.0 * 128 * 32, "e4m3, 4 warpgroups an SM");
  for (int wgs : {1, 2}) {
    auto run = [&](int iters) { if (wgs == 1) tensorWalkK<1><<<sms, 128, 140000>>>(iters, sink); else tensorWalkK<2><<<sms, 256, 140000>>>(iters, sink); };
    if (wgs == 1) CK(cudaFuncSetAttribute(tensorWalkK<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, 140000)); else CK(cudaFuncSetAttribute(tensorWalkK<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, 140000));
    run(100); const int iters = 20000; const double s = secs([&] { run(iters); });
    const double mac = (double)sms * wgs * iters * 16 * 64.0 * 128 * 32;
    printf("  tensor cores, e4m3, operands walked (32 KB x 64 KB tiles), %d warpgroup(s): %7.1f T MAC/s (%.0f TFLOPS), %.2f an SM\n", wgs, mac / s / 1e12, 2 * mac / s / 1e12, mac / s / 1e12 / sms);
  }
  // 2. global memory
  const size_t big = (size_t)8 << 30; uint4* buf; CK(cudaMalloc(&buf, big)); CK(cudaMemset(buf, 1, big)); unsigned* us; CK(cudaMalloc(&us, 64));
  readK<<<sms * 16, 256>>>(buf, big / 16, us);
  printf("  global memory read  %.0f GB/s\n", big / secs([&] { readK<<<sms * 16, 256>>>(buf, big / 16, us); }) / 1e9);
  printf("  global memory write %.0f GB/s\n", big / secs([&] { writeK<<<sms * 16, 256>>>(buf, big / 16); }) / 1e9);
  // 3. L2 -> shared memory (a 16 MB buffer: inside L2)
  { const size_t rows = 131072; uint8_t* l2; CK(cudaMalloc(&l2, rows * 128)); CK(cudaMemset(l2, 1, rows * 128));
    CUtensorMap m; const cuuint64_t dims[2] = {128, rows}, strides[1] = {128}; const cuuint32_t box[2] = {128, 128}, es[2] = {1, 1};
    CK(cuTensorMapEncodeTiled(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, l2, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    CK(cudaFuncSetAttribute(tmaK, cudaFuncAttributeMaxDynamicSharedMemorySize, 131072 + 64));
    for (int g : {1, sms / 4, sms}) { const int iters = 4000; tmaK<<<g, 128, 131072 + 64>>>(m, 10, (int)rows);
      const double s = secs([&] { tmaK<<<g, 128, 131072 + 64>>>(m, iters, (int)rows); });
      printf("  L2 -> shared memory by TMA, %3d block(s): %.0f GB/s an SM, %.2f TB/s summed\n", g, 131072.0 * iters / s / 1e9, 131072.0 * iters * g / s / 1e12); } }
  // 4. a launch
  { const int n = 20000; emptyK<<<sms, 128>>>(); const double s = secs([&] { for (int i = 0; i < n; ++i) emptyK<<<sms, 128>>>(); });
    printf("  an empty kernel after another (%d blocks): %.2f us\n", sms, s / n * 1e6);
    const double s1 = secs([&] { for (int i = 0; i < n; ++i) emptyK<<<1, 32>>>(); }); printf("  an empty kernel after another (1 block):    %.2f us\n", s1 / n * 1e6); }
}
