// msapwal.cuh's one-kernel MSA pair-weighted averaging against a float64 host reference, and its time on a deep read
//   nvcc -std=c++17 -arch=sm_80 -O2 --default-stream per-thread -Iaf3/src af3/test_msapwal.cu -o test-msapwal -lcublas -lcublasLt -ldl
//   ./test-msapwal [S=7721] [n=261]
#include "src/common.cuh"
#include "src/flash.cuh"
#include "src/fusedtriangle.cuh"
inline bool smHolds(int, size_t) { return true; }
#include "src/msapwal.cuh"
static double nowS() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char** argv) {
  const int Sbig = argc > 1 ? atoi(argv[1]) : 7721, nbig = argc > 2 ? atoi(argv[2]) : 261, heads = 8, d = 32, Wd = heads * d, Cm = 64;
  CK(cudaStreamCreate(&STREAM));
  uint64_t st = 5; auto rnd = [&] { st = st * 6364136223846793005ull + 1442695040888963407ull; return (st >> 40) / 16777216.f - 0.5f; };
  std::vector<half> hv((size_t)Cm * Wd), hg((size_t)Cm * Wd), ho((size_t)Wd * Cm);
  for (auto& x : hv) x = __float2half(0.5f * rnd()); for (auto& x : hg) x = __float2half(0.5f * rnd()); for (auto& x : ho) x = __float2half(0.3f * rnd());
  half *Wv, *Wg, *Wo; CK(cudaMalloc(&Wv, hv.size() * 2)); CK(cudaMalloc(&Wg, hg.size() * 2)); CK(cudaMalloc(&Wo, ho.size() * 2));
  CK(cudaMemcpy(Wv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(Wg, hg.data(), hg.size() * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(Wo, ho.data(), ho.size() * 2, cudaMemcpyHostToDevice));
  bool ok = true;
  for (int tc = 0; tc < 6; ++tc) {
    const int S = (tc & 1) ? 5 : 4, n = (tc & 2) ? 37 : (tc & 4) ? 40 : 48, ldw = (n + 7) / 8 * 8;
    std::vector<half> hl((size_t)S * n * Cm), hw((size_t)heads * n * ldw); std::vector<float> hm((size_t)S * n * Cm);
    for (auto& x : hl) x = __float2half(2.f * rnd());
    for (int h = 0; h < heads; ++h) for (int i = 0; i < n; ++i) { double sum = 0; std::vector<float> r(n); for (auto& x : r) { x = rnd() + 0.5f; sum += x; }
      for (int j = 0; j < ldw; ++j) hw[((size_t)h * n + i) * ldw + j] = __float2half(j < n ? (float)(r[j] / sum) : 0.f); }
    for (auto& x : hm) x = rnd();
    half *ln, *w; float* msa; CK(cudaMalloc(&ln, hl.size() * 2)); CK(cudaMalloc(&w, hw.size() * 2)); CK(cudaMalloc(&msa, hm.size() * 4));
    CK(cudaMemcpy(ln, hl.data(), hl.size() * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(w, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(msa, hm.data(), hm.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaDeviceSynchronize());
    pwal::run(ln, w, Wv, Wg, Wo, msa, S, n, ldw, d);
    CK(cudaStreamSynchronize(STREAM));
    std::vector<float> got(hm.size()); CK(cudaMemcpy(got.data(), msa, got.size() * 4, cudaMemcpyDeviceToHost));
    double num = 0, den = 0, worst = 0;
    std::vector<double> v((size_t)n * Wd), gated(Wd);
    for (int s = 0; s < S; ++s) {
      for (int j = 0; j < n; ++j) for (int c = 0; c < Wd; ++c) { double a = 0; for (int k = 0; k < Cm; ++k) a += (double)__half2float(hl[((size_t)s * n + j) * Cm + k]) * __half2float(hv[(size_t)k * Wd + c]); v[(size_t)j * Wd + c] = a; }
      for (int i = 0; i < n; ++i) {
        for (int c = 0; c < Wd; ++c) { const int h = c / d; double a = 0, gq = 0;
          for (int j = 0; j < n; ++j) a += (double)__half2float(hw[((size_t)h * n + i) * ldw + j]) * v[(size_t)j * Wd + c];
          for (int k = 0; k < Cm; ++k) gq += (double)__half2float(hl[((size_t)s * n + i) * Cm + k]) * __half2float(hg[(size_t)k * Wd + c]);
          gated[c] = a / (1.0 + exp(-gq)); }
        for (int o = 0; o < Cm; ++o) { double a = hm[((size_t)s * n + i) * Cm + o]; for (int c = 0; c < Wd; ++c) a += gated[c] * __half2float(ho[(size_t)c * Cm + o]);
          const double e = got[((size_t)s * n + i) * Cm + o] - a; num += e * e; den += a * a; worst = std::max(worst, fabs(e)); }
      }
    }
    const double rel = sqrt(num / den);
    printf("S %d n %d: relative rms %.2e, worst %.2e  %s\n", S, n, rel, worst, rel < 2e-3 ? "ok" : "FAILED"); ok = ok && rel < 2e-3;
    cudaFree(ln); cudaFree(w); cudaFree(msa);
  }
  { const int S = Sbig, n = nbig, ldw = (n + 7) / 8 * 8; const size_t rows = (size_t)S * n;
    half *ln, *w; float* msa; CK(cudaMalloc(&ln, rows * Cm * 2)); CK(cudaMalloc(&w, (size_t)heads * n * ldw * 2)); CK(cudaMalloc(&msa, rows * Cm * 4));
    CK(cudaMemset(ln, 0x11, rows * Cm * 2)); CK(cudaMemset(w, 0x11, (size_t)heads * n * ldw * 2)); CK(cudaMemset(msa, 0, rows * Cm * 4));
    for (int r = 0; r < 3; ++r) { CK(cudaDeviceSynchronize()); double t0 = nowS(); for (int k = 0; k < 5; ++k) pwal::run(ln, w, Wv, Wg, Wo, msa, S, n, ldw, d); CK(cudaDeviceSynchronize());
      printf("S %d n %d: %.2f ms a call (the averaging's arithmetic at 293 TFLOP/s %.2f ms; the rows and the MSA's bytes at 1,387 GB/s %.2f ms)\n", S, n, (nowS() - t0) / 5 * 1e3, 2.0 * S * n * n * heads * Cm / 293e12 * 1e3, rows * Cm * (2 + 4 + 4) / 1387e9 * 1e3); } }
  return ok ? 0 : 1;
}
