// kb_triin16.cu - the 16-bit triangle input (af3/src/fused256.cuh's triIn256K, ESMFold2's --no-fp8 form) alone on a
// fold's shapes with random operands: microseconds a call and a checksum, in a compile of seconds. Layout by -D:
//   nvcc -O1 -std=c++17 -arch=sm_120 -Icpp -Icpp/af3/src -Iaf3/src -Ief2/src -o kb_triin16 dev/probes/kb_triin16.cu \
//        [-DKW=16 -DKXR=8 -DKMT=1 -DKMB=1]        (warps, row rounds, row tiles a warp, blocks an SM asked)
//   ./kb_triin16 [tokens 261] [calls 100]
#include "common.cuh"
#include "fused256.cuh"
#include <random>
#ifndef KW
#define KW 16
#define KXR 8
#define KMT 1
#define KMB 1
#endif
int main(int argc, char** argv) {
  const int n = argc > 1 ? atoi(argv[1]) : 261, calls = argc > 2 ? atoi(argv[2]) : 100, C = 256;
  using B16 = __nv_bfloat16;
  const int np = (n + 15) / 16 * 16;                       // (the planes' padded edge, as the trunk's)
  const size_t pp = (size_t)np * np, cs = pp;
  std::mt19937 rng(1);
  auto rnd = [&](size_t count, float amp) {
    std::vector<half> h(count); for (auto& v : h) v = __float2half(((int)(rng() % 2001) - 1000) * amp / 1000.f);
    half* d; CK(cudaMalloc(&d, count * 2)); CK(cudaMemcpy(d, h.data(), count * 2, cudaMemcpyHostToDevice)); return d;
  };
  std::vector<B16> ph((size_t)n * n * C); for (auto& v : ph) v = __float2bfloat16(((int)(rng() % 2001) - 1000) / 250.f);
  B16* pair; CK(cudaMalloc(&pair, ph.size() * 2)); CK(cudaMemcpy(pair, ph.data(), ph.size() * 2, cudaMemcpyHostToDevice));
  std::vector<float> one(C, 1.f), zero(C, 0.f); float *sc, *of;
  CK(cudaMalloc(&sc, C * 4)); CK(cudaMalloc(&of, C * 4));
  CK(cudaMemcpy(sc, one.data(), C * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(of, zero.data(), C * 4, cudaMemcpyHostToDevice));
  const int steps = C / 8 + C / 16 / 2;
  half* wt = rnd((size_t)steps * 2 * C * 16, 0.06f);
  B16 *a, *b; half* t2;
  CK(cudaMalloc(&a, C * cs * 2)); CK(cudaMalloc(&b, C * cs * 2)); CK(cudaMalloc(&t2, pp * C * 2));
  CK(cudaMemset(a, 0, C * cs * 2)); CK(cudaMemset(b, 0, C * cs * 2)); CK(cudaMemset(t2, 0, pp * C * 2));
  constexpr int R = 16 * KW * KMT;
  const size_t smem = triIn256Smem<B16>(C, KW, KXR, KMT);
  smemAttr((triIn256K<C, KW, B16, KXR, false, B16, KMT, KMB, half>), (int)smem);
  auto run = [&] {
    triIn256K<C, KW, B16, KXR, false, B16, KMT, KMB, half><<<(unsigned)((pp + R - 1) / R), 32 * KW, smem, STREAM>>>(
      reinterpret_cast<const float*>(pair), nullptr, sc, of, wt, a, b, t2, n, np, cs, nullptr, RectMap{});
  };
  run(); CK(cudaStreamSynchronize(STREAM));
  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  float best = 1e30f;
  for (int rep = 0; rep < 5; ++rep) {
    CK(cudaEventRecord(e0, STREAM)); for (int i = 0; i < calls; ++i) run(); CK(cudaEventRecord(e1, STREAM));
    CK(cudaEventSynchronize(e1)); float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); best = std::min(best, ms * 1000.f / calls);
  }
  uint64_t hsh = 1469598103934665603ull;
  auto mix = [&](void* d, size_t bytes) { std::vector<uint8_t> o(bytes); CK(cudaMemcpy(o.data(), d, bytes, cudaMemcpyDeviceToHost)); for (uint8_t c : o) { hsh ^= c; hsh *= 1099511628211ull; } };
  mix(a, C * cs * 2); mix(b, C * cs * 2); mix(t2, pp * C * 2);
  cudaFuncAttributes fa; CK(cudaFuncGetAttributes(&fa, (triIn256K<C, KW, B16, KXR, false, B16, KMT, KMB, half>)));
  printf("triIn256K<%d warps, %d rounds, %d tiles, >=%d blocks> n %d: %.1f us a call, %zu B smem, %d regs, output %016llx\n",
         KW, KXR, KMT, KMB, n, best, smem, fa.numRegs, (unsigned long long)hsh);
}
