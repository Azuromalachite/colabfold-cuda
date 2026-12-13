// kb_flash8.cu - the 8-bit grid attention alone, from the port's own header, on a fold's shapes with random operands:
// microseconds a call and a checksum of the output, so a change to the kernel is timed in a compile of seconds instead
// of a build of minutes. Build from the repository's top (flags after the file select a variant):
//   nvcc -O1 -std=c++17 -arch=sm_120 -Icpp -Icpp/af3/src -Iaf3/src -o kb_flash8 dev/probes/kb_flash8.cu [-DFLASH8_GATE_SCATTER]
//   ./kb_flash8 [tokens 261] [heads 4] [q8 19] [calls 200]
#include "flash.cuh"
#include <random>
int main(int argc, char** argv) {
  const int n = argc > 1 ? atoi(argv[1]) : 261, heads = argc > 2 ? atoi(argv[2]) : 4, q8 = argc > 3 ? atoi(argv[3]) : 19;
  const int calls = argc > 4 ? atoi(argv[4]) : 200, D = 32, W = heads * D;
  const size_t rows = n, pr = (size_t)n * n;
  std::mt19937 rng(1);
  auto fill = [&](size_t bytes, int lo, int hi) {
    std::vector<uint8_t> h(bytes); for (auto& b : h) b = (uint8_t)(lo + rng() % (hi - lo));
    void* d; CK(cudaMalloc(&d, bytes)); CK(cudaMemcpy(d, h.data(), bytes, cudaMemcpyHostToDevice)); return d;
  };
  // e4m3 bytes 0x08..0x57 are positive values under 16; the gate's bytes are a sigmoid in 0..255
  half* qkvg = (half*)fill(pr * 4 * W * 2, 0x08, 0x58);
  uint8_t* kv8 = (uint8_t*)fill(2 * pr * W + 4096, 0x08, 0x58);
  std::vector<half> bh((size_t)heads * pr); for (auto& b : bh) b = __float2half((float)(rng() % 2000) / 500.f - 2.f);
  half* bias; CK(cudaMalloc(&bias, bh.size() * 2)); CK(cudaMemcpy(bias, bh.data(), bh.size() * 2, cudaMemcpyHostToDevice));
  half* out; CK(cudaMalloc(&out, pr * W * 2)); CK(cudaMemset(out, 0, pr * W * 2));
  if (!fp8Attn()) { fprintf(stderr, "this card or build has no 8-bit attention\n"); return 1; }
  auto run = [&](bool vt) { flash8Run(qkvg, kv8, kv8 + pr * W, bias, n, out, n, heads, rows, 0.17677669f, nullptr, -1, vt, true, q8); };
  run(false); CK(cudaStreamSynchronize(STREAM));
  cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
  float best = 1e30f;
  for (int rep = 0; rep < 5; ++rep) {
    CK(cudaEventRecord(a, STREAM)); for (int i = 0; i < calls; ++i) run(true); CK(cudaEventRecord(b, STREAM));
    CK(cudaEventSynchronize(b)); float ms; CK(cudaEventElapsedTime(&ms, a, b)); best = std::min(best, ms * 1000.f / calls);
  }
  std::vector<uint8_t> o(pr * W * 2); CK(cudaMemcpy(o.data(), out, o.size(), cudaMemcpyDeviceToHost));
  uint64_t hsh = 1469598103934665603ull; for (uint8_t c : o) { hsh ^= c; hsh *= 1099511628211ull; }
  printf("flash8 n %d heads %d q8 %d: %.1f us a call, output %016llx\n", n, heads, q8, best, (unsigned long long)hsh);
}
