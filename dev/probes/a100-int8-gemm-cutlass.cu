// CUTLASS 2.x sm_80 INT8 GEMMs (s8 x s8, int32 accumulators, f16 out) at the triangle input's shapes - the ceiling a
// redesigned tri8 would build on. nvcc -O3 -std=c++17 -arch=sm_80 -I$HOME/uplift/cutlass/include -o /tmp/c8 THIS && /tmp/c8 68121 2560 512
#include <cstdio>
#include <cstdlib>
#include "cutlass/gemm/device/gemm.h"
#include "cutlass/epilogue/thread/linear_combination.h"
using namespace cutlass;
template <int TM, int TN, int TK, int WM, int WN, int ST>
float run(int M, int N, int K, int8_t* A, int8_t* B, half_t* C) {
  using G = gemm::device::Gemm<int8_t, layout::RowMajor, int8_t, layout::ColumnMajor, half_t, layout::RowMajor, int32_t,
      arch::OpClassTensorOp, arch::Sm80, gemm::GemmShape<TM, TN, TK>, gemm::GemmShape<WM, WN, TK>, gemm::GemmShape<16, 8, 32>,
      epilogue::thread::LinearCombination<half_t, 8, int32_t, float>, gemm::threadblock::GemmIdentityThreadblockSwizzle<>, ST>;
  G g; typename G::Arguments args({M, N, K}, {A, K}, {B, K}, {C, N}, {C, N}, {1.f / 4096, 0.f});
  if (g.can_implement(args) != Status::kSuccess) return -1;
  if (g.initialize(args) != Status::kSuccess) return -2;
  g(); g();
  cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
  cudaEventRecord(e0); for (int i = 0; i < 10; ++i) g(); cudaEventRecord(e1); cudaEventSynchronize(e1);
  float ms; cudaEventElapsedTime(&ms, e0, e1); return ms * 100;
}
int main(int argc, char** argv) {
  int M = atoi(argv[1]), N = atoi(argv[2]), K = atoi(argv[3]);
  int8_t *A, *B; half_t* C; cudaMalloc(&A, (size_t)M * K); cudaMalloc(&B, (size_t)N * K); cudaMalloc(&C, (size_t)M * N * 2);
  cudaMemset(A, 1, (size_t)M * K); cudaMemset(B, 1, (size_t)N * K);
  double op = 2.0 * M * N * K;
#define R(TM,TN,TK,WM,WN,ST) { float t = run<TM,TN,TK,WM,WN,ST>(M,N,K,A,B,C); printf("%3dx%3dx%2d w%dx%d s%d: %7.1f us %4.0f TOP/s\n",TM,TN,TK,WM,WN,ST,t,t>0?op/t/1e6:0.); }
  R(128,256,64,64,64,3) R(256,128,64,64,64,3) R(128,128,64,64,64,4) R(128,128,64,64,64,5) R(128,256,128,64,64,3) R(256,128,128,64,64,3) R(128,128,128,64,64,3) R(64,256,64,64,64,4)
}
