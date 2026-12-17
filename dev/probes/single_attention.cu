// Built by single_attention.sh. Both layouts split keys identically at
// equal warp count, so even the partial softmax sums must match.
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "attention.cuh"

#define CK(expr) do { cudaError_t err = (expr); if (err != cudaSuccess) { \
  fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); exit(1); } } while (0)
constexpr int D = 24, H = 16, W = D * H;

template<class T> T* deviceCopy(const std::vector<T>& data) {
  T* p;
  CK(cudaMalloc(&p, data.size() * sizeof(T)));
  CK(cudaMemcpy(p, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice));
  return p;
}

void check(int n) {
  if (n < 200 || n > 1400) exit(2);
  unsigned seed = 41;
  auto sample = [&]() {
    seed = seed * 1664525u + 1013904223u;
    return (int(seed >> 8) - 8388608) / 8388608.f;
  };
  std::vector<half> q(4 * n * W), ref(n * W), out(n * W);
  std::vector<float> logits(H * n * n), mask(n), bias(W);
  for (auto& x : q) x = half(sample());
  for (auto& x : logits) x = 4.f * sample();
  for (auto& x : bias) x = sample();
  for (int j = 0; j < n; ++j) mask[j] = j % 17 != 3;
  half *dq = deviceCopy(q), *result = deviceCopy(out);
  float *pl = deviceCopy(logits), *dm = deviceCopy(mask), *db = deviceCopy(bias);
  cudaEvent_t begin, end;
  CK(cudaEventCreate(&begin));
  CK(cudaEventCreate(&end));
  int tiles = (n + 63) / 64;
  for (int nw : {std::min(8, tiles), 4}) {
    for (int layout : {0, 1, 3, 4}) {
      if (layout && nw != 4) continue;
      if (layout > 1 && n <= 576) continue;
      const int qg = std::max(1, layout);
      const int items = ((n + 16 * qg - 1) / (16 * qg)) * H;
      const dim3 grid = layout <= 1 ? dim3((n + 15) / 16, H)
          : dim3((items + 111) / 112 == (items + 113) / 114 ? 112 : 114);
      auto kernel = layout == 4 ? stPersistentK<4> : layout == 3 ? stPersistentK<3>
          : layout == 1 ? singleAttnFusedK<24, true> : singleAttnFusedK<24, false>;
      int bytes = (layout == 1 ? nw : tiles) * 64 * 2 * D * sizeof(half) +
                  qg * nw * 16 * (D + 2 + (layout > 1 ? 64 : 0)) * sizeof(float);
      CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
      auto launch = [&]() {
        kernel<<<grid, 32 * nw * qg, bytes>>>(dq, db, pl, n * n, dm, result, n, H, 1.f / sqrtf(D), 0.f);
      };
      for (int i = 0; i < 8; ++i) launch();
      CK(cudaEventRecord(begin));
      for (int i = 0; i < 128; ++i) launch();
      CK(cudaEventRecord(end));
      CK(cudaEventSynchronize(end));
      float ms;
      CK(cudaEventElapsedTime(&ms, begin, end));
      CK(cudaMemset(result, 0xff, out.size() * sizeof(half)));
      launch();
      CK(cudaMemcpy(out.data(), result, out.size() * sizeof(half), cudaMemcpyDeviceToHost));
      for (auto x : out) if (!std::isfinite(float(x))) exit(1);
      if (!layout) ref = out;
      else if (memcmp(ref.data(), out.data(), out.size() * sizeof(half))) {
        fprintf(stderr, "layout mismatch n=%d warps=%d layout=%d\n", n, nw, layout);
        exit(1);
      }
      // Independent scalar reference on rows straddling a query tile.
      double worst = 0;
      for (int row : {0, 15, 16, n - 1}) for (int h : {0, H - 1}) {
        double den = 0, acc[D] = {};
        const int base = 4 * W * row + h * D;
        for (int j = 0; j < n; ++j) if (mask[j]) {
          double score = 0;
          const int key = j * 4 * W + W + h * D;
          for (int c = 0; c < D; ++c) {
            half query = half(float(q[base + c]) + bias[h * D + c]);
            score += double(float(query)) * float(q[key + c]);
          }
          double p = exp(score / sqrt(double(D)) + logits[(h * n + row) * n + j]);
          den += p;
          for (int c = 0; c < D; ++c) acc[c] += p * float(q[key + W + c]);
        }
        for (int c = 0; c < D; ++c) {
          double expected = acc[c] / den / (1 + exp(-double(float(q[base + 3 * W + c]))));
          worst = std::max(worst, fabs(expected - float(out[row * W + h * D + c])));
        }
      }
      printf("%4d %d warps %-8s %.3f us  max sampled error %.6g\n", n, nw, layout == 4 ? "group4" : layout == 3 ? "group3" : layout == 1 ? "stream" : "resident", ms * 1000 / 128, worst);
      if (worst > 0.001) exit(1);
    }
    if (tiles == 4) break;
  }
  CK(cudaEventDestroy(begin)); CK(cudaEventDestroy(end));
  CK(cudaFree(dq)); CK(cudaFree(result)); CK(cudaFree(pl)); CK(cudaFree(dm)); CK(cudaFree(db));
}

int main(int argc, char** argv) {
  if (argc == 1) for (int n : {200, 261, 320, 321, 390, 522, 783, 1024, 1305, 1400}) check(n);
  for (int i = 1; i < argc; ++i) check(atoi(argv[i]));
}
