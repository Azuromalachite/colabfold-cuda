// AlphaFold 3's triangle input kernel (128 channels, bf16 pair and planes) alone, a term switched off at a time
#include "src/pairtrack.cuh"
#include <chrono>
int main() {
  CK(cudaSetDevice(0)); CB(cublasCreate(&H)); PAIR16 = true;
  const int C = 128;
  using BF = __nv_bfloat16;
#ifndef TMT
#define TMT 2
#define TMINB 4
#endif
  auto K = triIn256K<C, 4, BF, 1, false, BF, TMT, TMINB>;
  constexpr int RB = 64 * TMT;
  const int bytes = (int)triIn256Smem<BF>(C, 4, 1, TMT);
  smemAttr(K, bytes);
  for (int L : {261, 522, 783}) {
    const int Lp = (L + 7) / 8 * 8; size_t plane = (size_t)Lp * Lp, n = plane * C + 65536;
    BF *pair, *a, *b; half *t2, *wt; float *sc, *of;
    CK(cudaMalloc(&pair, n * 2)); CK(cudaMalloc(&a, n * 2)); CK(cudaMalloc(&b, n * 2)); CK(cudaMalloc(&t2, n * 2));
    size_t wn = (size_t)16 * C * C; CK(cudaMalloc(&wt, wn * 2)); CK(cudaMalloc(&sc, C * 4)); CK(cudaMalloc(&of, C * 4));
    std::vector<BF> hb(n); for (size_t i = 0; i < n; ++i) hb[i] = __float2bfloat16((float)((i * 40503u + 11) >> 9 & 255) / 255.f - 0.5f);
    std::vector<half> h(wn); for (size_t i = 0; i < wn; ++i) h[i] = __float2half((float)((i * 2654435761u) >> 20 & 255) / 2550.f - 0.05f);
    CK(cudaMemcpy(pair, hb.data(), n * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(wt, h.data(), wn * 2, cudaMemcpyHostToDevice));
    std::vector<float> one(C, 1.f), zero(C, 0.f); CK(cudaMemcpy(sc, one.data(), C * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(of, zero.data(), C * 4, cudaMemcpyHostToDevice));
    const unsigned blocks = (unsigned)((plane + RB - 1) / RB);
    auto f = [&] { K<<<blocks, 128, bytes, STREAM>>>((const float*)pair, nullptr, sc, of, wt, a, b, t2, L, Lp, plane, nullptr, RectMap{}); };
    f(); CK(cudaDeviceSynchronize());
    { std::vector<BF> o(plane * 64); CK(cudaMemcpy(o.data(), a, o.size() * 2, cudaMemcpyDeviceToHost)); double sa = 0; for (auto x : o) sa += fabs(__bfloat162float(x));
      std::vector<BF> o2(plane * 64); CK(cudaMemcpy(o2.data(), b + plane * 32, o2.size() * 2, cudaMemcpyDeviceToHost)); double sb = 0; for (auto x : o2) sb += fabs(__bfloat162float(x));
      std::vector<half> o3(plane * 64); CK(cudaMemcpy(o3.data(), t2, o3.size() * 2, cudaMemcpyDeviceToHost)); double st = 0; for (auto x : o3) st += fabs(__half2float(x)); printf("  [a %.3f b %.3f t %.3f]", sa, sb, st); }
    int reps = 50; auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r) f(); CK(cudaDeviceSynchronize());
    printf("  L %d: %.1f us", L, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps);
    cudaFree(pair); cudaFree(a); cudaFree(b); cudaFree(t2); cudaFree(wt); cudaFree(sc); cudaFree(of);
  }
  printf("\n");
}
