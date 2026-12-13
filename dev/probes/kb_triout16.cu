// kb_triout16.cu - the 16-bit triangle output (af3/src/fused256.cuh's triangleOutK, bf16 product / tile / pair, f16 gate:
// the --no-fp8 form of the wide trunks) alone on a fold's shapes with random operands: us a call and a checksum.
//   nvcc -O1 -std=c++17 -arch=sm_120 -Icpp -Icpp/af3/src -Iaf3/src -o kb_triout16 dev/probes/kb_triout16.cu [-DKC=512 -DKW=4 -DKNC=16 -DKMB=1]
//   ./kb_triout16 [tokens 261] [calls 30]
#include "common.cuh"
#include "fused256.cuh"
#include <random>
#ifndef KC
#define KC 512
#endif
#ifndef KW
#define KW 4
#define KNC 16
#define KMB 1
#endif
int main(int argc, char** argv) {
  const int n = argc > 1 ? atoi(argv[1]) : 261, calls = argc > 2 ? atoi(argv[2]) : 30, C = KC;
  using B16 = __nv_bfloat16;
  const int np = (n + 15) / 16 * 16;
  const size_t pp = (size_t)np * np;
  std::mt19937 rng(1);
  auto rndB = [&](size_t count, float amp) {
    std::vector<B16> h(count); for (auto& v : h) v = __float2bfloat16(((int)(rng() % 2001) - 1000) * amp / 1000.f);
    B16* d; CK(cudaMalloc(&d, count * 2)); CK(cudaMemcpy(d, h.data(), count * 2, cudaMemcpyHostToDevice)); return d;
  };
  auto rndH = [&](size_t count, float amp) {
    std::vector<half> h(count); for (auto& v : h) v = __float2half(((int)(rng() % 2001) - 1000) * amp / 1000.f);
    half* d; CK(cudaMalloc(&d, count * 2)); CK(cudaMemcpy(d, h.data(), count * 2, cudaMemcpyHostToDevice)); return d;
  };
  B16* prod = rndB(pp * C, 4.f);
  B16* pair0 = rndB(pp * C, 4.f); B16* pair; CK(cudaMalloc(&pair, pp * C * 2));
  half* t2 = rndH(pp * C, 3.f);
  half* wt = rndH((size_t)C * C, 0.05f);
  std::vector<float> one(C, 1.f), zero(C, 0.f); float *sc, *of;
  CK(cudaMalloc(&sc, C * 4)); CK(cudaMalloc(&of, C * 4));
  CK(cudaMemcpy(sc, one.data(), C * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(of, zero.data(), C * 4, cudaMemcpyHostToDevice));
  constexpr int R = 16 * KW;
  constexpr size_t smem = triangleOutSmem<KC, KW, B16, KNC, B16>();
  smemAttr((triangleOutK<KC, KW, B16, KNC, B16, false, B16, KMB, half>), (int)smem);
  auto run = [&] {
    triangleOutK<KC, KW, B16, KNC, B16, false, B16, KMB, half><<<(unsigned)((pp + R - 1) / R), 32 * KW, smem, STREAM>>>(
      prod, sc, of, wt, t2, reinterpret_cast<float*>(pair), n, np);
  };
  CK(cudaMemcpy(pair, pair0, pp * C * 2, cudaMemcpyDeviceToDevice));
  run(); CK(cudaStreamSynchronize(STREAM));
  uint64_t hsh = 1469598103934665603ull;
  { std::vector<uint8_t> o(pp * C * 2); CK(cudaMemcpy(o.data(), pair, o.size(), cudaMemcpyDeviceToHost)); for (uint8_t c : o) { hsh ^= c; hsh *= 1099511628211ull; } }
  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  float best = 1e30f;
  for (int rep = 0; rep < 5; ++rep) {
    CK(cudaEventRecord(e0, STREAM)); for (int i = 0; i < calls; ++i) run(); CK(cudaEventRecord(e1, STREAM));
    CK(cudaEventSynchronize(e1)); float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); best = std::min(best, ms * 1000.f / calls);
  }
  cudaFuncAttributes fa; CK(cudaFuncGetAttributes(&fa, (triangleOutK<KC, KW, B16, KNC, B16, false, B16, KMB, half>)));
  const double rows = (double)n * n, gflop = rows * C * C * 2 / 1e9, mb = (pp * C * 2 + rows * C * 2 * 3) / 1e6;
  printf("triangleOutK<%d, %d warps, %d-column stages, >=%d blocks> n %d: %.1f us a call, %zu B smem, %d regs; %.0f GFLOP = %.0f us at the f16 pipe, %.0f MB = %.0f us at DRAM rate; output %016llx\n",
         KC, KW, KNC, KMB, n, best, (size_t)smem, fa.numRegs, gflop, gflop / 446e3 * 1e6, mb, mb / 1536e3 * 1e6, (unsigned long long)hsh);
}
