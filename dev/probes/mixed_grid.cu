// Compare mixed FP8/FP16 grid attention using both orientations of the FP16 bias.
// nvcc -O1 --use_fast_math -arch=sm_90a -std=c++17 --split-compile 16 --default-stream per-thread \
//   dev/probes/mixed_grid.cu -lcublas -lcublasLt -ldl -o /tmp/mixed_grid
#include "../../af3/src/common.cuh"
#include "../../af3/src/diffpdl.cuh"
#define LF_AF3_RING
#include "../../af3/src/flash.cuh"

// Build both layouts from the same FP8 queries/keys and FP16 values.
// The reference is [row, token, 1024 bytes]. Packed groups use four
// rows per head, with 8 KiB of SW32 K followed by 16 KiB of SW64 V.
__global__ void fillMixed(uint8_t* src, uint8_t* q, uint8_t* kv, int n, int tiles) {
  for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < n * tiles * 64 * 128; j += gridDim.x * blockDim.x) {
    const int c = j % 128, tok = j / 128 % (tiles * 64), row = j / (128 * tiles * 64);
    const int h = c / 32, x = c % 32, t = tok % 64;
    const unsigned seed = (unsigned)j * 2654435761u;
    const uint8_t key = (seed >> 24) & 0xb7;
    const uint8_t query = (seed >> 16) & 0xb7;
    const half val = __float2half((int(seed & 65535) - 32768) / 32768.f);
    if (tok < n) {
      const int i = row * n + tok;
      src[i * 1024 + c] = q[i * 128 + c] = query;
      src[i * 1024 + 256 + c] = key;
      reinterpret_cast<half*>(src + i * 1024 + 512)[c] = val;
    }
    auto* box = kv + ((row / 4 * tiles + tok / 64) * 4 + h) * 24576;
    box[(row % 4) * 2048 + t * 32 + (x ^ ((t >> 2 & 1) * 16))] = key;
    reinterpret_cast<half*>(box + 8192 + (row % 4) * 4096)[t * 32 + (x ^ ((t >> 1 & 3) * 8))] = val;
  }
}
int main() {
  CK(cudaStreamCreate(&STREAM));
  constexpr uint64_t limit = 1400, padded = 1408;
  uint8_t *src, *q, *kv;
  half *bias, *out;
  CK(cudaMalloc(&src, limit * limit * 1024));
  CK(cudaMalloc(&q, limit * limit * 128));
  CK(cudaMalloc(&kv, limit * padded * 384));
  CK(cudaMalloc(&bias, limit * padded * 8));
  CK(cudaMalloc(&out, limit * limit * 256));
  cudaEvent_t a, b;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreate(&b));
  uint64_t seed = 3;
  auto randomBits = [&] { return seed = seed * 6364136223846793005ull + 1; };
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
    p.mq = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, kv, {128, 192, n * tiles}, {128, 24576}, {128, 192, 1},
                      CU_TENSOR_MAP_SWIZZLE_NONE);
    p.mb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, {stride, n, 4}, {2 * stride, 2 * stride * n},
                      {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);

    if (n > 1280)
      p.mb =
          fl90::map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, {stride, n, 4}, {2 * stride, 2 * stride * n},
                        {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE);
    auto base = p;
    base.mq8 = base.mk8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, src, {1024, n, n}, {1024, 1024 * n},
                                     {32, 64, 4}, CU_TENSOR_MAP_SWIZZLE_32B);
    base.mq = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, src, {512, n, n}, {1024, 1024 * n}, {32, 64, 4},
                         CU_TENSOR_MAP_SWIZZLE_64B);
    fillMixed<<<4096, 256, 0, STREAM>>>(src, q, kv, n, tiles);
    std::vector<half> x(n * stride * 4), xt(n * stride * 4);
    for (int h = 0; h < 4; h++)
      for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
          x[(h * n + i) * stride + j] = xt[(h * n + j) * stride + i] =
              __float2half(((int)(randomBits() >> 52) - 2048) / 1024.f);
    std::vector<uint8_t> ref(n * n * 256), tmp(ref.size());
    // 0 uses strided Q/K/V. 1 and 2 use packed K/V, with bias transposed in 2.
    auto go = [&](int arm) {
      fl90::GATE_OUT.biasT = arm == 2;
      if (arm)
        fl90::scaledGrid<true, true, false, true>(p, 114, false);
      else
        fl90::scaledGrid<true, true>(base, 114, false);
    };
    for (int arm : {0, 1, 2}) {
      CK(cudaMemcpyAsync(bias, arm == 2 ? xt.data() : x.data(), x.size() * 2, cudaMemcpyHostToDevice,
                         STREAM));
      CK(cudaMemsetAsync(out, arm ? 0xee : 0x11, ref.size(), STREAM));
      go(arm);
      CK(cudaMemcpyAsync(tmp.data(), out, tmp.size(), cudaMemcpyDeviceToHost, STREAM));
      CK(cudaStreamSynchronize(STREAM));
      if (!arm)
        ref = tmp;
      else if (tmp != ref) {
        fprintf(stderr, "mismatch %lu %d\n", n, arm);
        return 1;
      }
    }
    printf("ok %lu\n", n);
    fflush(stdout);
    if (n % 200) continue;
    // Rotate the starting arm. Report length, arm, round and microseconds per call.
    for (int i = 0; i < 18; i++)
      for (int j = 0; j < 3; j++) {
        int arm = (i + j) % 3;
        CK(cudaMemcpyAsync(bias, arm == 2 ? xt.data() : x.data(), x.size() * 2, cudaMemcpyHostToDevice,
                           STREAM));
        go(arm);
        CK(cudaEventRecord(a, STREAM));
        for (int k = 0; k < 4; k++) go(arm);
        CK(cudaEventRecord(b, STREAM));
        CK(cudaEventSynchronize(b));
        float ms;
        CK(cudaEventElapsedTime(&ms, a, b));
        printf("%lu %d %d %.3f\n", n, arm, i, 250 * ms);
      }
  }
}
