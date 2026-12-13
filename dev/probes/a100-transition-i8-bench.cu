// the real fused INT8 transition kernel alone, a term switched off at a time
#include "src/pairtrack.cuh"
#include <chrono>
int main() {
  CK(cudaSetDevice(0)); CB(cublasCreate(&H)); PAIR16 = true;
  const int C = 256, I = 1024;
  for (int L : {261, 522, 783}) {
    size_t rows = (size_t)L * L, n = rows * C + 65536;
    __nv_bfloat16* x; half *w1, *w2; float *sc, *of; unsigned char* Wq;
    CK(cudaMalloc(&x, n * 2)); CK(cudaMalloc(&w1, (size_t)C * 2 * I * 2)); CK(cudaMalloc(&w2, (size_t)I * C * 2)); CK(cudaMalloc(&sc, C * 4)); CK(cudaMalloc(&of, C * 4)); CK(cudaMalloc(&Wq, ti8f::packedBytes(I)));
    std::vector<__nv_bfloat16> hb(n); for (size_t i = 0; i < n; ++i) hb[i] = __float2bfloat16((float)((i * 40503u + 11) >> 9 & 255) / 255.f - 0.5f);
    std::vector<half> h((size_t)C * 2 * I); for (size_t i = 0; i < h.size(); ++i) h[i] = __float2half((float)((i * 2654435761u) >> 20 & 255) / 25500.f - 0.005f);
    CK(cudaMemcpy(x, hb.data(), n * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(w1, h.data(), h.size() * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(w2, h.data(), (size_t)I * C * 2, cudaMemcpyHostToDevice));
    std::vector<float> one(C, 1.f), zero(C, 0.f); CK(cudaMemcpy(sc, one.data(), C * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(of, zero.data(), C * 4, cudaMemcpyHostToDevice));
    ti8f::pack(w1, w2, Wq, I);
    auto f = [&] { ti8f::run<__nv_bfloat16>((float*)x, sc, of, Wq, rows, I); };
    f(); CK(cudaDeviceSynchronize());
    { std::vector<__nv_bfloat16> o(65536); CK(cudaMemcpy(o.data(), x, o.size() * 2, cudaMemcpyDeviceToHost)); double sa = 0; for (auto v : o) sa += fabs(__bfloat162float(v)); printf("  [x %.3f]", sa); }
    int reps = 10; auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r) f(); CK(cudaDeviceSynchronize());
    printf("  L %d: %.1f us", L, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps);
    cudaFree(x); cudaFree(w1); cudaFree(w2); cudaFree(sc); cudaFree(of); cudaFree(Wq);
  }
  printf("\n");
}
