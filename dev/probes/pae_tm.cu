// Generate pae_tm_kernels.cuh from af3/src/confidence.cuh as described in
// dev/astra/TECHNIQUES.md. Use production kernels for both arms.
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include "pae_tm_kernels.cuh"

static void check(cudaError_t status, int line) {
  if (status == cudaSuccess) return;
  fprintf(stderr, "line %d: %s\n", line, cudaGetErrorString(status));
  std::exit(2);
}
#define CHECK(call) check((call), __LINE__)

template <class T>
static T* allocate(size_t count) {
  T* p;
  CHECK(cudaMalloc(&p, sizeof(T) * count));
  return p;
}

int main() {
  constexpr int chunk = 524288, maxN = 4096, chains = 10;
  auto x = allocate<float>(64 * chunk);
  auto mask = allocate<float>(chunk);
  auto table = allocate<float>(64 * (2 + chains * chains));
  auto chain = allocate<int>(maxN);
  auto ref = allocate<float>(3 * chunk);
  auto dst = allocate<float>(3 * chunk);
  std::mt19937 rng(19);
  {
    std::vector<float> logits(64 * chunk);
    for (float& v : logits) v = (int(rng() % 80001) - 40000) * 0.0007f;
    CHECK(cudaMemcpy(x, logits.data(), logits.size() * sizeof(float), cudaMemcpyHostToDevice));
  }
  std::vector<float> weights(64 * (2 + chains * chains)), masked(chunk);
  for (float& v : weights) v = float(rng() % 4096) / 4096;
  for (int i = 0; i < chunk; ++i) masked[i] = i % 11 != 0;
  CHECK(cudaMemcpy(table, weights.data(), weights.size() * sizeof(float), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(mask, masked.data(), masked.size() * sizeof(float), cudaMemcpyHostToDevice));
  int ids[maxN];
  for (int i = 0; i < maxN; ++i) ids[i] = i % 113 == 0 ? -1 : (i / 200) % chains;
  CHECK(cudaMemcpy(chain, ids, sizeof(ids), cudaMemcpyHostToDevice));

  cudaEvent_t start, stop;
  CHECK(cudaEventCreate(&start));
  CHECK(cudaEventCreate(&stop));
  puts("tokens,offset,rows,separate_us,fused_us");
  for (int n : {19, 200, 261, 400, 600, 724, 725, 800, 1000, 1200, 1400, 2048, 4096}) {
    // Limit memory to a single production chunk. Shift the last window to
    // exercise the global chain lookup even when the last chunk is short.
    int rows = std::min(n * n, chunk), offset = n * n - rows;
    auto run = [&](bool fused) {
      if (fused) {
        paeTm64K<<<(rows + 63) / 64, 64>>>(x, dst, mask, rows, offset, n, table, dst + chunk,
                                          table + 64, dst + 2 * chunk, chain, chains, table + 128);
      } else {
        expectationK<<<(rows + 255) / 256, 256>>>(x, ref, mask, rows, 64, table, 0, 1.f, ref + chunk, table + 64);
        tmChainK<<<(rows + 255) / 256, 256>>>(x, ref + 2 * chunk, rows, offset, n, 64, chain, chains, table + 128);
      }
    };
    // Include untouched tails in the byte comparison.
    const size_t bytes = 3 * chunk * sizeof(float);
    CHECK(cudaMemset(ref, 0xff, bytes));
    CHECK(cudaMemset(dst, 0xff, bytes));
    run(false);
    run(true);
    std::vector<float> a(3 * chunk), b(3 * chunk);
    CHECK(cudaMemcpy(a.data(), ref, bytes, cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(b.data(), dst, bytes, cudaMemcpyDeviceToHost));
    if (memcmp(a.data(), b.data(), bytes)) {
      fprintf(stderr, "PAE or TM mismatch at %d tokens\n", n);
      return 1;
    }
    std::vector<float> samples[2];
    for (int i = 0; i < 10; ++i) {
      for (int arm : {i % 2, 1 - i % 2}) {
        CHECK(cudaEventRecord(start));
        for (int j = 0; j < 25; ++j) run(arm);
        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));
        float ms;
        CHECK(cudaEventElapsedTime(&ms, start, stop));
        if (i >= 3) samples[arm].push_back(ms * 1000 / 25);
      }
    }
    for (auto& arm : samples) std::sort(arm.begin(), arm.end());
    printf("%d,%d,%d,%.3f,%.3f\n", n, offset, rows, samples[0][3], samples[1][3]);
  }
  CHECK(cudaEventDestroy(start));
  CHECK(cudaEventDestroy(stop));
  for (auto ptr : {x, mask, table, ref, dst}) CHECK(cudaFree(ptr));
  CHECK(cudaFree(chain));
}
