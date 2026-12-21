#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cstdint>
#include <algorithm>
#include <array>
#include <vector>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#define CK(op)                                                          \
  do {                                                                  \
    cudaError_t e = (op);                                               \
    if (e != cudaSuccess) {                                             \
      fprintf(stderr, "line %d %s\n", __LINE__, cudaGetErrorString(e)); \
      exit(2);                                                          \
    }                                                                   \
  } while (0)
#include <cuda_fp8.h>
#include <type_traits>
#define LF_TLS
static cudaStream_t STREAM;
#include "../../af3/src/diffpdl.cuh"
#include "../../af3/src/signedscale.cuh"
#include "norm.cuh"

static unsigned seed = 83;
template <class T>
T* init(size_t count) {
  T* p;
  CK(cudaMalloc(&p, count * sizeof(T)));
  std::vector<T> host(count);
  for (auto& x : host) {
    seed = 1664525u * seed + 1013904223;
    x = float(int(seed >> 16) - 32768) / 16384.f;
  }
  CK(cudaMemcpy(p, host.data(), count * sizeof(T), cudaMemcpyHostToDevice));
  return p;
}

bool equalBytes(void* a, void* b, size_t bytes) {
  std::vector<char> left(bytes), right(bytes);
  CK(cudaMemcpy(left.data(), a, bytes, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(right.data(), b, bytes, cudaMemcpyDeviceToHost));
  return left == right;
}

template <bool E8, bool Compact, bool Mixed = false, bool Three = false>
void compare(int n) {
  using State = std::conditional_t<Compact, __nv_bfloat16, float>;
  constexpr int ldg = 48 * 768, lds = 96 * 768;
  const int rows = 5 * n;
  const size_t len = rows * 768;
  // Check a level selected by a device row offset against the same
  // rows selected by host pointer arithmetic. Fill both levels independently.
  unsigned* offset;
  CK(cudaMalloc(&offset, sizeof(unsigned)));
  unsigned startRow = n;
  CK(cudaMemcpy(offset, &startRow, sizeof(startRow), cudaMemcpyHostToDevice));
  auto gate = init<half>(2 * n * ldg), affine = init<half>(2 * n * lds), updates = init<half>(8 * len);
  auto residual = init<State>(8 * len), trial = init<State>(8 * len);
  auto ref = init<half>(8 * len), candidate = init<half>(8 * len);
  uint8_t *ref8 = nullptr, *candidate8 = nullptr;
  if constexpr (Mixed) {
    CK(cudaMalloc(&ref8, 8 * len));
    CK(cudaMalloc(&candidate8, 8 * len));
  }
  auto run = [&](int arm, int i) {
    size_t off = (i % 8) * len;
    State* x = (arm ? trial : residual) + off;
    half* out = (arm ? candidate : ref) + off;
    half* y = updates + off;
    half* g = gate + i % 24 * 1536;
    half* s = affine + i % 24 * 3072;
    if constexpr (Compact) {
      // Exercise device-selected levels as well as direct pointers.
      const unsigned* level = (i & 1) ? offset : nullptr;
      if constexpr (Three) {
        if (arm)
          compactNorm3K<<<dim3(2, n), 96>>>(level, x, y, g, ldg, s, lds, out, n);
        else if (n <= 640)
          compactNorm8K<true, false, true><<<dim3(5, n), 96>>>(level, x, y, g, ldg, s, lds, out, n, 16.f);
        else {
          using Keep = CompactTokenState<true>;
          gatedAddAdaLnSamplesK<false, false, true, true, float, false, Keep><<<dim3(5, n), 96>>>(
              level, Keep{nullptr, x}, y, g, ldg, s, s + 768, lds, out, n,
              nullptr, nullptr, nullptr, nullptr, nullptr, 16.f);
        }
      } else if constexpr (Mixed) {
        if (arm)
          compactNorm8K<false, false, true, true><<<dim3(5, n), 96>>>(
              level, x, y, g, ldg, s, lds, out, n, FixedVGOutput{candidate8 + off});
        else {
          using Keep = CompactTokenState<true>;
          gatedAddAdaLnSamplesK<false, false, false, true, FixedVGOutput, false, Keep><<<dim3(5, n), 96>>>(
              level, Keep{nullptr, x}, y, g, ldg, s, s + 768, lds, out, n,
              nullptr, nullptr, nullptr, nullptr, nullptr, FixedVGOutput{ref8 + off});
        }
      } else if (arm == 2)
        compactNorm8K<false, true, true><<<n, 160>>>(level, x, y, g, ldg, s, lds, out, n, 16.f);
      else if (arm)
        compactNorm8K<E8, false, true><<<dim3(5, n), 96>>>(level, x, y, g, ldg, s, lds, out, n, 16.f);
      else
        gatedAddAdaLnSamplesK<false, false, E8, true, float, false, TokenResidual><<<dim3(5, n), 96>>>(
            level, TokenResidual{nullptr, x}, y, g, ldg, s, s + 768, lds, out, n,
            nullptr, nullptr, nullptr, nullptr, nullptr, 16.f);
    } else {
      if (!arm) {
        g += size_t(n) * ldg;
        s += size_t(n) * lds;
      }
      const unsigned* level = arm ? offset : nullptr;
      if (arm == 4) {
        gatedAddAdaLnSamplesK<false, false, E8, true, float, true><<<n, 480>>>(
            level, x, y, g, ldg, s, s + 768, lds, out, n, nullptr, nullptr, nullptr, nullptr, nullptr, 16.f);
      } else if (arm == 3) {
        gatedAddAdaLnSamplesK<false, false, E8, false, float, true><<<n, 480>>>(
            level, x, y, g, ldg, s, s + 768, lds, out, n, nullptr, nullptr, nullptr, nullptr, nullptr, 16.f);
      } else if (arm == 2) {
        gatedAddAdaLnSamplesK<false, false, E8><<<dim3(5, n), 96>>>(
            level, x, y, g, ldg, s, s + 768, lds, out, n, nullptr, nullptr, nullptr, nullptr, nullptr, 16.f);
      } else {
        auto kernel = arm ? groupOnly<half, half, false, 6, E8> : gatedAddAdaLnVecK<half, half, false, 6, E8>;
        kernel<<<arm ? dim3(5, n) : dim3(rows), 96>>>(
            level, x, y, g, ldg, s, s + 768, lds, out, 768, n, false, nullptr, nullptr, nullptr, nullptr, nullptr, 16.f);
      }
    }
  };
  // Each residual receives three updates with different conditioning.
  constexpr int compactArms = E8 || Mixed ? 2 : 3;
  for (int arm = 1; arm < (Compact ? compactArms : 5); ++arm) {
    CK(cudaMemcpy(trial, residual, 8 * len * sizeof(State), cudaMemcpyDeviceToDevice));
    for (int i = 0; i < 24; ++i) {
      run(0, i);
      run(arm, i);
      size_t off = (i % 8) * len;
      if ((Mixed && !equalBytes(ref8 + off, candidate8 + off, len)) ||
          !equalBytes(residual + off, trial + off, len * sizeof(State)) ||
          !equalBytes(ref + off, candidate + off, len * (E8 ? 1 : 2))) {
        fprintf(stderr, "mismatch at %d tokens, E8=%d arm=%d update=%d\n", n, E8, arm, i);
        exit(1);
      }
    }
  }
  cudaEvent_t start, end;
  CK(cudaEventCreate(&start));
  CK(cudaEventCreate(&end));
  // Time the first four arms. The early path needs a preceding projection for useful timings.
  constexpr int arms = Compact ? compactArms : 4;
  std::vector<float> times[arms];
  for (int r = 0; r < 15; ++r) {
    for (int j = 0; j < arms; ++j) {
      int arm = r % 2 ? arms - 1 - j : j;
      CK(cudaEventRecord(start));
      for (int i = 0; i < 48; ++i) run(arm, i);
      CK(cudaEventRecord(end));
      CK(cudaEventSynchronize(end));
      float ms;
      CK(cudaEventElapsedTime(&ms, start, end));
      times[arm].push_back(ms * 1000 / 48);
    }
  }
  if constexpr (Three) printf("%d E4M3 matched, us original / three plus two", n);
  else if constexpr (Mixed) printf("%d mixed matched, us split / eight consecutive", n);
  else if constexpr (Compact) printf("%d %s matched, us compact / eight consecutive%s", n, E8 ? "E4M3" : "half",
                                E8 ? "" : " / one warp per sample");
  else printf("%d %s matched, us original / grouped / grouped and coalesced / shared sigmoids", n, E8 ? "E4M3" : "half");
  for (auto& t : times) {
    std::sort(t.begin(), t.end());
    printf(" %.3f", t[7]);
  }
  puts("");
  if constexpr (Mixed) { CK(cudaFree(ref8)); CK(cudaFree(candidate8)); }
  CK(cudaFree(offset));
  CK(cudaEventDestroy(start));
  CK(cudaEventDestroy(end));
  for (auto p : {gate, affine, updates, ref, candidate}) CK(cudaFree(p));
  for (auto p : {residual, trial}) CK(cudaFree(p));
}

int main(int argc, char** argv) {
  int n = argc == 2 ? atoi(argv[1]) : 0;
  if (n <= 0 || n > 4096) return 2;
  if (std::getenv("PROBE_THREE")) compare<true, true, false, true>(n);
  else if (std::getenv("PROBE_MIXED")) compare<false, true, true>(n);
  else if (std::getenv("PROBE_COMPACT")) {
    compare<false, true>(n);
    compare<true, true>(n);
  } else {
    compare<false, false>(n);
    compare<true, false>(n);
  }
}
