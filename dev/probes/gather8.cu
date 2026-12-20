// Check the packed row writer against independently rounded FP16 output and a guard region.
// nvcc -O1 --use_fast_math -arch=sm_90a -std=c++17 --split-compile 16 --default-stream per-thread \
//   dev/probes/gather8.cu -lcublas -lcublasLt -ldl -o /tmp/gather8
#include "../../af3/src/common.cuh"
#include "../../af3/src/diffpdl.cuh"
#define LF_AF3_RING
#include "../../af3/src/flash.cuh"
#include <cuda_fp8.h>
// Finite E4M3 patterns for the packed query and key/value maps.
__global__ void randomize(uint8_t* ptr, size_t bytes, int mask) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < bytes; i += gridDim.x * blockDim.x) {
    unsigned x = (i + 11) * 2654435761u;
    ptr[i] = ((x ^ (x >> 10)) >> 16) & mask;
  }
}

__global__ void checkGather(const half* ref, const uint8_t* got, unsigned* bad, size_t count) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
    const int c = i & 15;
    // 0,1,8,9,2,3,10,11,4,5,12,13,6,7,14,15 within each 16 bytes.
    const int pos = (c & 1) + ((c & 2) << 2) + ((c & 12) >> 1);
    const half h = ref[(i & ~size_t(15)) + pos];
    if (__nv_fp8_e4m3(h).__x != got[i] || !isfinite(float(h))) atomicAdd(bad, 1);
    if (got[count + i] != 0xa7) atomicAdd(bad + 1, 1);
    if (i < 4096 && (got[i] & 127)) atomicAdd(bad + 2, 1);
  }
}

int main() {
  CK(cudaStreamCreate(&STREAM));
  constexpr uint64_t limit = 1400, padded = 1408;
  uint8_t *src, *q, *kv;
  half *bias, *out;
  CK(cudaMalloc(&src, limit * limit * 256));
  CK(cudaMalloc(&q, limit * limit * 128));
  CK(cudaMalloc(&kv, limit * padded * 256));
  CK(cudaMalloc(&bias, limit * padded * 8));
  CK(cudaMalloc(&out, limit * limit * 256));
  cudaEvent_t a, b;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreate(&b));
  unsigned *bad, buf[3];
  CK(cudaMalloc(&bad, sizeof(buf)));
  for (uint64_t n = 580; n <= 1400; n += 4) {
    const uint64_t tiles = (n + 63) / 64;
    const uint64_t stride = n > 832 ? (n + 31) / 32 * 32 : (n + 7) / 8 * 8;
    fl90::Params p{};
    p.rows = p.n = n;
    p.heads = 4;
    p.items = n * ((tiles + 3) / 4);
    p.outSc = 1;
    p.out = out;
    p.outRowStride = n * 128;
    p.outPosStride = 128;
    p.noGate = true;
    p.mq8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, q, {128, n, n}, {128, 128 * n}, {32, 64, 4},
                       CU_TENSOR_MAP_SWIZZLE_32B);
    p.mq = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, kv, {128, 128, n * tiles}, {128, 16384}, {128, 128, 1},
                      CU_TENSOR_MAP_SWIZZLE_NONE);
    p.mb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, {stride, n, 4}, {2 * stride, 2 * stride * n},
                      {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);

    if (n > 1280)
      p.mb =
          fl90::map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, {stride, n, 4}, {2 * stride, 2 * stride * n},
                        {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE);
    const size_t count = n * n * 128;
    randomize<<<2048, 256, 0, STREAM>>>(q, count, 0xb7);
    randomize<<<2048, 256, 0, STREAM>>>(kv, n * tiles * 16384, 0x9f);
    CK(cudaMemsetAsync(bias, 0, n * stride * 8, STREAM));
    auto go = [&](int packed) {
      fl90::GATE_OUT.gathered8 = packed;
      p.out = packed ? static_cast<void*>(out) : static_cast<void*>(src);
      fl90::scaledGrid<true, true, true, true>(p, 114, true);
    };
    CK(cudaMemsetAsync(src, 0xff, 2 * count, STREAM));
    go(0);
    CK(cudaMemsetAsync(out, 0xa7, 2 * count, STREAM));
    go(1);
    CK(cudaMemsetAsync(bad, 0, sizeof(buf), STREAM));
    checkGather<<<2048, 256, 0, STREAM>>>(reinterpret_cast<half*>(src), reinterpret_cast<uint8_t*>(out), bad, count);
    CK(cudaMemcpyAsync(buf, bad, sizeof(buf), cudaMemcpyDeviceToHost, STREAM));
    CK(cudaStreamSynchronize(STREAM));
    if (buf[0] || buf[1] || !buf[2]) {
      fprintf(stderr, "%lu tokens, %u wrong, %u guard errors, %u nonzero in first 4096\n", n, buf[0], buf[1], buf[2]);
      return 1;
    }
    printf("ok %lu\n", n);
    if (n % 200) continue;
    for (int round = 0; round < 16; ++round) {
      for (int j = 0; j < 2; ++j) {
        const int arm = (round + j) % 2;
        go(arm);
        CK(cudaEventRecord(a, STREAM));
        for (int k = 0; k < 4; ++k) go(arm);
        CK(cudaEventRecord(b, STREAM));
        CK(cudaEventSynchronize(b));
        float ms;
        CK(cudaEventElapsedTime(&ms, a, b));
        printf("%lu %d %d %.3f\n", n, arm, round, ms * 250);
      }
    }
  }
}
