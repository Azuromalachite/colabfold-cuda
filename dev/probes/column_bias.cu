// Compare packed FP8 grid attention using both orientations of the FP16 bias.
// nvcc -O1 -arch=sm_90a -std=c++17 --split-compile 16 --default-stream per-thread \
//   dev/probes/column_bias.cu -lcublas -lcublasLt -ldl -o /tmp/column_bias
#include "../../af3/src/common.cuh"
#include "../../af3/src/diffpdl.cuh"
#define LF_AF3_RING
#include "../../af3/src/flash.cuh"

int main() {
  CK(cudaStreamCreate(&STREAM));
  uint8_t *q, *kv;
  half *bias, *out;
  constexpr size_t limit = 1400, padded = 1408;
  constexpr size_t qBytes = limit * limit * 128, kvBytes = limit * padded * 256;
  CK(cudaMalloc(&q, qBytes));
  CK(cudaMalloc(&kv, kvBytes));
  CK(cudaMalloc(&bias, limit * padded * 4 * sizeof(half)));
  CK(cudaMalloc(&out, qBytes * 2));
  std::vector<uint8_t> data(kvBytes);
  uint64_t seed = 3;
  auto randomBits = [&] { return seed = seed * 6364136223846793005ull + 1; };
  for (auto& x : data) x = (randomBits() >> 56) & 0xb7;
  CK(cudaMemcpy(q, data.data(), qBytes, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(kv, data.data(), kvBytes, cudaMemcpyHostToDevice));
  CK(cudaDeviceSynchronize());
  for (uint64_t n : {580, 584, 600, 612, 632, 640, 704, 764, 768, 800, 836, 936, 1000, 1040, 1200, 1276, 1280, 1396, 1400}) {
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
    p.mq8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, q, {128, n, n}, {128, 128*n},
                       {32, 64, 4}, CU_TENSOR_MAP_SWIZZLE_32B);
    p.mq = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, kv, {128, 128, n*tiles}, {128, 16384},
                      {128, 128, 1}, CU_TENSOR_MAP_SWIZZLE_NONE);
    p.mb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, {stride, n, 4}, {2*stride, 2*stride*n},
                      {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    std::vector<half> x(n*stride*4, __float2half(3.f)), xt(n*stride*4, __float2half(-3.f));
    for (int h = 0; h < 4; ++h)
      for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
          x[(h*n+i)*stride+j] = xt[(h*n+j)*stride+i] = __float2half(((int)(randomBits() >> 52) - 2048) / 1024.f);
    std::vector<uint8_t> ref(n*n*256);
    // Deliberately mismatch the layout once to verify sensitivity to bias.
    for (int arm = 0; arm < 3; ++arm) {
      fl90::GATE_OUT.biasT = arm != 0;
      CK(cudaMemcpyAsync(bias, arm == 1 ? xt.data() : x.data(), x.size()*2, cudaMemcpyHostToDevice, STREAM));
      CK(cudaMemsetAsync(out, arm ? 0xee : 0x11, ref.size(), STREAM));
      fl90::scaledGrid<true, true, true, true>(p, 114, true);
      CK(cudaStreamSynchronize(STREAM));
      CK(cudaMemcpy(arm ? data.data() : ref.data(), out, ref.size(), cudaMemcpyDeviceToHost));
      if (arm && (memcmp(ref.data(), data.data(), ref.size()) == 0) != (arm == 1)) {
        size_t bad = 0;
        for (size_t j = 0; j < ref.size(); ++j) if (data[j] != ref[j]) {
          if (bad++ < 4) fprintf(stderr, "offset %zu expected %u got %u\n", j, ref[j], data[j]);
        }
        fprintf(stderr, "Different bytes %zu\n", bad);
        fprintf(stderr, "Unexpected comparison at %lu tokens, arm %d\n", n, arm);
        return 1;
      }
    }
    printf("%lu tokens, stride %lu passed\n", n, stride);
  }
  CK(cudaFree(out)); CK(cudaFree(bias)); CK(cudaFree(kv)); CK(cudaFree(q));
  CK(cudaStreamDestroy(STREAM));
}
