// CUTLASS 2.x-API sm_80 GEMMs (data-parallel and stream-K) for the diffusion transformer's three f16 GEMMs at 5 samples
// (1,312 rows: 768 -> 3,072, 768 -> 768, 1,536 -> 768), f32 accumulation, weights cold (8 copies behind a 64 MB fill),
// against cuBLASLt's best from a100-diffusion-gemm-enumerate.cu (33.0 / 15.5 / 23.6 us).
//   nvcc -O3 -std=c++17 -arch=sm_80 -I$HOME/uplift/cutlass/include -I$HOME/uplift/cutlass/tools/util/include \
//        -o /tmp/dgc dev/probes/a100-diffusion-gemm-cutlass.cu && /tmp/dgc [rows]
#include <cutlass/cutlass.h>
#include <cutlass/gemm/device/gemm_universal.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cutlass/gemm/threadblock/threadblock_swizzle_streamk.h>
#include <cstdio>
#include <chrono>
#include <vector>
#include <algorithm>
using E = cutlass::half_t;
using RM = cutlass::layout::RowMajor;
template <int TM, int TN, int TK, int WM, int WN, int WK, int ST, bool SK>
struct Cfg {
  using Epi = cutlass::epilogue::thread::LinearCombination<E, 8, float, float>;
  using Swz = std::conditional_t<SK, cutlass::gemm::threadblock::ThreadblockSwizzleStreamK,
                                 cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>>;
  using Gemm = cutlass::gemm::device::GemmUniversal<E, RM, E, RM, E, RM, float, cutlass::arch::OpClassTensorOp,
      cutlass::arch::Sm80, cutlass::gemm::GemmShape<TM, TN, TK>, cutlass::gemm::GemmShape<WM, WN, WK>,
      cutlass::gemm::GemmShape<16, 8, 16>, Epi, Swz, ST, 8, 8>;
  static constexpr const char* sk = SK ? "streamK" : "dp     ";
  static constexpr bool isSK = SK;
};
static char* flushBuf; static const size_t FLUSH = (size_t)64 << 20; static const int COPIES = 8;
template <class C>
void bench(int rows, int in, int out, E* X, E* W, E* Y, double gf) {
  using G = typename C::Gemm;
  const size_t wE = (size_t)in * out;
  std::vector<G> ops(COPIES); std::vector<void*> wss(COPIES, nullptr);
  for (int k = 0; k < COPIES; ++k) {
    auto make = [&]() {
      if constexpr (C::isSK)
        return typename G::Arguments(cutlass::gemm::GemmUniversalMode::kGemm, {rows, out, in}, 1, {1.f, 0.f},
                                     X, W + k * wE, Y, Y, (int64_t)rows * in, (int64_t)wE, (int64_t)rows * out, (int64_t)rows * out,
                                     in, out, out, out, -1);
      else
        return typename G::Arguments(cutlass::gemm::GemmUniversalMode::kGemm, {rows, out, in}, 1, {1.f, 0.f},
                                     X, W + k * wE, Y, Y, (int64_t)rows * in, (int64_t)wE, (int64_t)rows * out, (int64_t)rows * out,
                                     in, out, out, out);
    };
    typename G::Arguments args = make();
    if (G::can_implement(args) != cutlass::Status::kSuccess) { printf("   (cannot implement)\n"); return; }
    size_t ws = G::get_workspace_size(args); if (ws) cudaMalloc(&wss[k], ws);
    if (ops[k].initialize(args, wss[k]) != cutlass::Status::kSuccess) { printf("   (init failed)\n"); return; }
  }
  double best = 1e30;
  for (int rep = 0; rep < 5; ++rep) {
    cudaMemsetAsync(flushBuf, rep, FLUSH, 0); cudaDeviceSynchronize();
    auto t0 = std::chrono::steady_clock::now();
    for (int k = 0; k < COPIES; ++k) ops[k].run();
    cudaDeviceSynchronize();
    best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / COPIES);
  }
  cudaError_t e = cudaGetLastError();
  printf("   %7.2f us %6.1f TFLOP/s  %s%s\n", best, gf / best * 1e3, C::sk, e ? " (ERROR)" : "");
  for (void* p : wss) if (p) cudaFree(p);
}
#define RUN(TM, TN, TK, WM, WN, WK, ST) \
  printf("  tile %dx%dx%d warp %dx%dx%d stages %d\n", TM, TN, TK, WM, WN, WK, ST); \
  bench<Cfg<TM, TN, TK, WM, WN, WK, ST, false>>(rows, in, out, X, W, Y, gf); \
  bench<Cfg<TM, TN, TK, WM, WN, WK, ST, true>>(rows, in, out, X, W, Y, gf);
int main(int argc, char** argv) {
  const int rows = argc > 1 ? atoi(argv[1]) : 1312;
  cudaMalloc(&flushBuf, FLUSH);
  int shapes[3][2] = {{768, 3072}, {768, 768}, {1536, 768}};
  for (auto& s : shapes) {
    const int in = s[0], out = s[1];
    E *X, *W, *Y; cudaMalloc(&X, (size_t)rows * in * 2); cudaMalloc(&W, (size_t)in * out * 2 * COPIES); cudaMalloc(&Y, (size_t)rows * out * 2);
    cudaMemset(X, 0x2c, (size_t)rows * in * 2); cudaMemset(W, 0x2c, (size_t)in * out * 2 * COPIES);
    const double gf = 2.0 * rows * in * out * 1e-9;
    printf("%d x %d -> %d (%.2f GFLOP)\n", rows, in, out, gf);
    RUN(128, 128, 32, 64, 64, 32, 4)
    RUN(128, 128, 32, 64, 64, 32, 5)
    RUN(128, 128, 64, 64, 64, 64, 3)
    RUN(128, 64, 32, 64, 32, 32, 6)
    RUN(128, 64, 64, 64, 32, 64, 4)
    RUN(64, 128, 32, 32, 64, 32, 6)
    RUN(64, 128, 64, 32, 64, 64, 4)
    RUN(64, 64, 32, 32, 32, 32, 6)
    RUN(64, 64, 64, 32, 32, 64, 5)
    RUN(256, 128, 32, 64, 64, 32, 3)
    cudaFree(X); cudaFree(W); cudaFree(Y);
  }
}
