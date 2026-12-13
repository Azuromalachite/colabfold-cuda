// upi8.cuh's INT8 widening + SwiGLU against a float64 host reference of the same quantised operands (the kernel's own error)
// and of the unquantised ones (the approximation's), and its time at five samples' rows
//   nvcc -std=c++17 -arch=sm_80 -O2 --default-stream per-thread -Iaf3/src af3/test_upi8.cu -o test-upi8 -lcublas -lcublasLt -ldl
//   ./test-upi8 [rows=1305]
#include "src/common.cuh"
#include "src/flash.cuh"
#include "src/fusedtriangle.cuh"
inline bool smHolds(int, size_t) { return true; }
#include "src/upi8.cuh"
static double nowS() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char** argv) {
  using namespace upi8; constexpr int N = Geo<2>::N, BN = Geo<2>::BN, TH = Geo<2>::TH; constexpr size_t SMEM = Geo<2>::SMEM;
  const int Mbig = argc > 1 ? atoi(argv[1]) : 1305;
  CK(cudaStreamCreate(&STREAM));
  uint64_t st = 7; auto rnd = [&] { st = st * 6364136223846793005ull + 1442695040888963407ull; return (st >> 40) / 16777216.f - 0.5f; };
  std::vector<half> hw((size_t)K * N); for (auto& x : hw) x = __float2half(0.08f * rnd());
  half* W; int8_t* Q; CK(cudaMalloc(&W, hw.size() * 2)); CK(cudaMalloc(&Q, (size_t)N * K + (size_t)N * 4));
  CK(cudaMemcpy(W, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
  packK<<<(N + 127) / 128, 128, 0, STREAM>>>(W, Q, N); CK(cudaStreamSynchronize(STREAM));
  std::vector<int8_t> hq((size_t)N * K + (size_t)N * 4); CK(cudaMemcpy(hq.data(), Q, hq.size(), cudaMemcpyDeviceToHost));
  const float* cs = reinterpret_cast<const float*>(hq.data() + (size_t)N * K);
  CK(cudaFuncSetAttribute(upK<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM));
  bool ok = true;
  for (int M : {64, 77, 160, 161, 333}) {
    std::vector<float> x((size_t)M * K); for (int m = 0; m < M; ++m) { const float amp = 1.f + 6.f * (rnd() + 0.5f); for (int k = 0; k < K; ++k) x[(size_t)m * K + k] = amp * rnd(); }
    std::vector<int8_t> hx((size_t)M * LDX, 0); std::vector<float> rs(M);
    for (int m = 0; m < M; ++m) { float mx = 0; for (int k = 0; k < K; ++k) mx = std::max(mx, std::fabs(x[(size_t)m * K + k]));
      for (int k = 0; k < K; ++k) hx[(size_t)m * LDX + k] = (int8_t)std::lrint(x[(size_t)m * K + k] * 127.f / mx);
      rs[m] = mx / 127.f; memcpy(&hx[(size_t)m * LDX + K], &rs[m], 4); }
    int8_t* X; half* Y; CK(cudaMalloc(&X, hx.size())); CK(cudaMalloc(&Y, (size_t)M * I * 2));
    CK(cudaMemcpy(X, hx.data(), hx.size(), cudaMemcpyHostToDevice)); CK(cudaDeviceSynchronize());
    upK<2><<<(unsigned)((M + BM - 1) / BM * ((N + BN - 1) / BN)), TH, SMEM, STREAM>>>(X, Q, Y, M);
    CK(cudaStreamSynchronize(STREAM));
    std::vector<half> y((size_t)M * I); CK(cudaMemcpy(y.data(), Y, y.size() * 2, cudaMemcpyDeviceToHost));
    double e1 = 0, e2 = 0, mag = 0;
    for (int t = 0; t < 6000; ++t) {
      const int m = (int)((t * 7919ull) % M), i = (int)((t * 104729ull) % I); long qa = 0, qb = 0; double fa = 0, fb = 0;
      for (int k = 0; k < K; ++k) {
        qa += (int)hx[(size_t)m * LDX + k] * hq[(size_t)i * K + k]; qb += (int)hx[(size_t)m * LDX + k] * hq[(size_t)(I + i) * K + k];
        fa += (double)x[(size_t)m * K + k] * __half2float(hw[(size_t)k * N + i]); fb += (double)x[(size_t)m * K + k] * __half2float(hw[(size_t)k * N + I + i]);
      }
      const double a = qa * (double)rs[m] * cs[i], b = qb * (double)rs[m] * cs[I + i];
      const double rq = a / (1 + exp(-a)) * b, rf = fa / (1 + exp(-fa)) * fb, got = __half2float(y[(size_t)m * I + i]);
      e1 += (got - rq) * (got - rq); e2 += (got - rf) * (got - rf); mag += rf * rf;
    }
    const double k1 = sqrt(e1 / mag), k2 = sqrt(e2 / mag);
    printf("rows %d: relative rms from the quantised reference %.2e (bound 3e-3), from the float one %.2e (bound 5e-2)\n", M, k1, k2);
    if (!(k1 < 3e-3) || !(k2 < 5e-2)) ok = false;
    cudaFree(X); cudaFree(Y);
  }
  { const int M = Mbig; std::vector<int8_t> hx((size_t)M * LDX); for (auto& v : hx) v = (int8_t)(127 * rnd());
    int8_t* X; half* Y; CK(cudaMalloc(&X, hx.size())); CK(cudaMalloc(&Y, (size_t)M * I * 2)); CK(cudaMemcpy(X, hx.data(), hx.size(), cudaMemcpyHostToDevice));
    double best = 1e9;
    for (int r = 0; r < 5; ++r) { CK(cudaDeviceSynchronize()); const double t0 = nowS();
      for (int k = 0; k < 200; ++k) upK<2><<<(unsigned)((M + BM - 1) / BM * ((N + BN - 1) / BN)), TH, SMEM, STREAM>>>(X, Q, Y, M);
      CK(cudaStreamSynchronize(STREAM)); best = std::min(best, (nowS() - t0) / 200); }
    printf("rows %d: %.1f us a call (the s8 products alone at 620 TOP/s: %.1f us)\n", M, best * 1e6, 2.0 * M * N * K / 620e12 * 1e6); }
  printf(ok ? "ok\n" : "FAILED\n");
  return ok ? 0 : 1;
}
