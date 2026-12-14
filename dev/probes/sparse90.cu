// Instruction and board energy probe derived from GH200's wgmma_sp.cu at 32c3037f.
// nvcc -std=c++17 -O3 -arch=sm_90a dev/probes/sparse90.cu -ldl -o /tmp/sparse90
// Pass --mixed for dense E5M2 x E4M3 versus E4M3 x E4M3.
// Run on an idle GPU. No model data, pruning, compression or metadata packing.
#include <cuda_runtime.h>
#include <chrono>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#define CK(op)                                                               \
  do {                                                                       \
    cudaError_t status = (op);                                               \
    if (status) {                                                            \
      fprintf(stderr, "line %d %s\n", __LINE__, cudaGetErrorString(status)); \
      exit(2);                                                               \
    }                                                                        \
  } while (0)
#include "board_energy.cuh"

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
DEVI void mixed8(float (&d)[64], const uint32_t (&a)[4], uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n128k32.f32.e5m2.e4m3 " ACC64 ", {%64,%65,%66,%67}, %68, 1, 1, 1;\n"
               : ACCARGS : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
DEVI void sparse8(float (&d)[64], const uint32_t (&a)[4], uint64_t b, uint32_t meta) {
  asm volatile("wgmma.mma_async.sp.sync.aligned.m64n128k64.f32.e4m3.e4m3 " ACC64 ", {%64,%65,%66,%67}, %68, %69, 0, 1, 1, 1;\n"
               : ACCARGS : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(meta));
}
DEVI void sparse(float (&d)[64], const uint32_t (&a)[4], uint64_t b, uint32_t meta) {
  asm volatile("wgmma.mma_async.sp.sync.aligned.m64n128k32.f32.f16.f16 " ACC64 ", {%64,%65,%66,%67}, %68, %69, 0, 1, 1, 1, 0;\n"
               : ACCARGS : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(meta));
}

// One warpgroup per block. Each iteration covers the same dense K=128.
// Unit magnitudes in both operands, with 0x4 selecting the first two positions in
// every group of four for sparse A. Verify d[0] before timing.
template <int Mode>
__global__ void probe(int iters, float* out) {
  extern __shared__ __align__(1024) uint8_t smem[];
  constexpr uint32_t ones = Mode < 2 ? 0x3c003c00u : 0x38383838u;
  constexpr uint32_t sign = Mode < 2 ? 0x80008000u : 0x80808080u;
  for (int i = threadIdx.x; i < 32768 / 4; i += 128)
    reinterpret_cast<uint32_t*>(smem)[i] = i < 16384 / 4 ? ones : ones ^ sign;
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  float d[64] = {};
  constexpr uint32_t a1 = Mode == 4 ? 0x3c3c3c3cu : ones;
  uint32_t a[4] = {a1, a1, a1, a1};
  const uint64_t base = desc(su(smem));
  constexpr uint32_t meta = 0x44444444u;
  for (int it = 0; it < iters; ++it) {
    // Bound the running sum. Long all-positive E4M3 chains can
    // stop changing at 16384 even with float output registers.
    const uint64_t b = base + ((it & 32) ? 1024 : 0);
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
    for (int i = 0; i < (Mode == 0 ? 8 : Mode == 3 ? 2 : 4); ++i) {
      if constexpr (Mode == 0) dense(d, a, b);
      if constexpr (Mode == 1) sparse(d, a, b, meta);
      if constexpr (Mode == 2) dense8(d, a, b);
      if constexpr (Mode == 3) sparse8(d, a, b, meta);
      if constexpr (Mode == 4) mixed8(d, a, b);
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
  }
  if (threadIdx.x == 0 && blockIdx.x == 0) *out = d[0];
}

int main(int argc, char** argv) {
  const bool mixed = argc == 2 && !strcmp(argv[1], "--mixed");
  if (argc != 1 && !mixed) return 2;
  const int count = mixed ? 2 : 4;
  cudaDeviceProp card{};
  CK(cudaGetDeviceProperties(&card, 0));
  float* out;
  CK(cudaMalloc(&out, sizeof(float)));
  void (*kernels[])(int, float*) = {probe<0>, probe<1>, probe<2>, probe<3>, probe<4>};
  const char* names[] = {"f16_dense", "f16_sparse", "e4m3_dense", "e4m3_sparse", "e5m2_e4m3_dense"};
  constexpr int bytes = 65536, iters = 3600000;
  for (auto k : kernels) CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
  puts("blocks_per_sm,round,mode,seconds,dense_equivalent_tflops,board_joules");
  for (int waves = 1; waves <= 3; ++waves) {
    int blocks = waves * card.multiProcessorCount;
    for (int round = 0; round < 6; ++round) {
      for (int i = 0; i < count; ++i) {
        const int index = round % 2 ? count - 1 - i : i;
        const int mode = mixed ? (index ? 4 : 2) : index;
        auto k = kernels[mode];
        k<<<blocks, 128, bytes>>>(96, out);
        float check;
        CK(cudaMemcpy(&check, out, sizeof(float), cudaMemcpyDeviceToHost));
        if (check != (mode % 2 ? 2048.f : 4096.f)) {
          fprintf(stderr, "%s failed warmup, got %g\n", names[mode], check);
          return 1;
        }
        double start = energy();
        auto t0 = std::chrono::steady_clock::now();
        k<<<blocks, 128, bytes>>>(iters, out);
        CK(cudaDeviceSynchronize());
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        double joules = (energy() - start) * .001;
        double rate = double(blocks) * iters * 64 * 128 * 128 * 2 / sec / 1e12;
        printf("%d,%d,%s,%.6f,%.2f,%.3f\n", waves, round, names[mode], sec, rate, joules);
        fflush(stdout);
      }
    }
  }
  CK(cudaFree(out));
}
