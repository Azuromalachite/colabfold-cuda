// the diffusion transition's INT8 widening kernel, timed alone at 1,305 rows (five samples of 261 tokens)
#include "src/pairtrack.cuh"
#include "src/fp8kern.cuh"
#include "src/upi8.cuh"
#include <chrono>
int main() {
  CK(cudaSetDevice(0)); CB(cublasCreate(&H));
  using namespace upi8;
  for (int M : {1305, 2610, 3915}) {
    const size_t nx = (size_t)M * LDX + 4096, nw = packedBytes(false) + 4096, ny = (size_t)M * I + 4096;
    int8_t *x, *w; half* y; CK(cudaMalloc(&x, nx)); CK(cudaMalloc(&w, nw)); CK(cudaMalloc(&y, ny * 2));
    std::vector<int8_t> h(std::max(nx, nw)); for (size_t i = 0; i < h.size(); ++i) h[i] = (int8_t)(((i * 2654435761u) >> 20 & 255) - 128);
    CK(cudaMemcpy(x, h.data(), nx, cudaMemcpyHostToDevice)); CK(cudaMemcpy(w, h.data(), nw, cudaMemcpyHostToDevice));
    std::vector<float> sc(2 * I, 1e-4f); CK(cudaMemcpy(w + (size_t)2 * I * K, sc.data(), 2 * I * 4, cudaMemcpyHostToDevice));
    for (int r = 0; r < M; ++r) { float s = 1e-2f; CK(cudaMemcpy(x + (size_t)r * LDX + K, &s, 4, cudaMemcpyHostToDevice)); }
    auto f = [&] { run(x, w, y, M, false); };
    f(); CK(cudaDeviceSynchronize());
    int reps = 200; auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r) f(); CK(cudaDeviceSynchronize());
    printf("M %d: %.1f us  ", M, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps);
    cudaFree(x); cudaFree(w); cudaFree(y);
  }
  printf("\n");
}
