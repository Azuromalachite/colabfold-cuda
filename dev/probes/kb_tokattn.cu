// kb_tokattn.cu - the denoiser's token attention (af3/src/flash.cuh's flashGridHalf, 16 heads x 48, unmasked, the samples
// as rows) alone on a step's shapes with random operands: us a call and a checksum. Layout by -D:
//   nvcc -O1 -std=c++17 -arch=sm_120 -Icpp -Icpp/af3/src -Iaf3/src -o kb_tokattn dev/probes/kb_tokattn.cu -lcublas -lcublasLt [-DKW=4 -DKBK=48 -DKMB=4]
//   ./kb_tokattn [tokens 261] [samples 5] [calls 200]
#include "common.cuh"
#include "flash.cuh"
#include <random>
#ifndef KW
#define KW 4
#endif
#ifndef KBK
#define KBK 48
#endif
#ifndef KMB
#define KMB 4
#endif
int main(int argc, char** argv) {
  const int n = argc > 1 ? atoi(argv[1]) : 261, rows = argc > 2 ? atoi(argv[2]) : 5, calls = argc > 3 ? atoi(argv[3]) : 200;
  constexpr int D = 48, heads = 16, Wd = heads * D;
  const int stride = (n + 7) / 8 * 8;
  std::mt19937 rng(1);
  auto rnd = [&](size_t count, float amp) {
    std::vector<half> h(count); for (auto& v : h) v = __float2half(((int)(rng() % 2001) - 1000) * amp / 1000.f);
    half* d; CK(cudaMalloc(&d, count * 2)); CK(cudaMemcpy(d, h.data(), count * 2, cudaMemcpyHostToDevice)); return d;
  };
  half* qkvg = rnd((size_t)rows * n * 4 * Wd, 1.5f);
  half* bias = rnd((size_t)heads * n * stride, 2.f);
  half* out; CK(cudaMalloc(&out, (size_t)rows * n * Wd * 2)); CK(cudaMemset(out, 0, (size_t)rows * n * Wd * 2));
  auto run = [&] { flashGridHalfRun<D, KW, KBK, false, KMB>(qkvg, bias, stride, nullptr, out, n, heads, 0, rows, false, 0.144f, nullptr); };
  run(); CK(cudaStreamSynchronize(STREAM));
  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  float best = 1e30f;
  for (int rep = 0; rep < 5; ++rep) {
    CK(cudaEventRecord(e0, STREAM)); for (int i = 0; i < calls; ++i) run(); CK(cudaEventRecord(e1, STREAM));
    CK(cudaEventSynchronize(e1)); float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); best = std::min(best, ms * 1000.f / calls);
  }
  std::vector<uint8_t> o((size_t)rows * n * Wd * 2); CK(cudaMemcpy(o.data(), out, o.size(), cudaMemcpyDeviceToHost));
  uint64_t hsh = 1469598103934665603ull; for (uint8_t c : o) { hsh ^= c; hsh *= 1099511628211ull; }
  cudaFuncAttributes fa; CK(cudaFuncGetAttributes(&fa, (flashGridHalf<D, KW, false, KBK, false, KMB>)));
  const double gflop = 4.0 * rows * heads * (double)n * n * D / 1e9;
  const int blocks = (n + 16 * KW - 1) / (16 * KW) * rows * heads;
  printf("flashGridHalf<48, %d warps, %d keys, >=%d blocks> n %d x %d: %.1f us a call; %d blocks, %zu B smem, %d regs; %.2f GFLOP = %.1f us at the f16 pipe; output %016llx\n",
         KW, KBK, KMB, n, rows, best, blocks, 2 * faStage<D, KW, KBK>(), fa.numRegs, gflop, gflop / 446e3 * 1e6, (unsigned long long)hsh);
}
