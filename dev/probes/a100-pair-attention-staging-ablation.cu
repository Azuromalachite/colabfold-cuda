// the real pair attention kernel, timed alone, with its bias or K/V staging pointed at one hot line (ABL_B / ABL_K)
#include "src/flash.cuh"
#include <chrono>
int main() {
  CK(cudaSetDevice(0)); CB(cublasCreate(&H));
  const int heads = 4, D = 32, W = heads * D;
  for (int n : {261, 522, 783}) {
    const int stride = (n + 31) / 32 * 32; size_t rows = n;
    size_t nq = rows * n * 4 * W + 4096, nb = (size_t)heads * n * stride + 4096, no = rows * n * W + 4096;
    half *q, *b, *o; float* qb; CK(cudaMalloc(&q, nq * 2)); CK(cudaMalloc(&b, nb * 2)); CK(cudaMalloc(&o, no * 2)); CK(cudaMalloc(&qb, W * 4)); CK(cudaMemset(qb, 0, W * 4));
    std::vector<half> h(std::max(nq, nb)); for (size_t i = 0; i < h.size(); ++i) h[i] = __float2half((float)((i * 2654435761u) >> 20 & 255) / 255.f - 0.5f);
    CK(cudaMemcpy(q, h.data(), nq * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(b, h.data(), nb * 2, cudaMemcpyHostToDevice));
    auto f = [&] { flashGrid2RRun<32, 2, 48, 2, 2, false, false, half, true, true>(q, b, stride, o, n, heads, rows, 0.1767767f, qb); };
    f(); CK(cudaDeviceSynchronize());
    int reps = 10; auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r) f(); CK(cudaDeviceSynchronize());
    printf("n %d: %.1f us\n", n, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps);
    cudaFree(q); cudaFree(b); cudaFree(o); cudaFree(qb);
  }
}
