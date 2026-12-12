// hand GEMM for the diffusion's products at 5 samples: Y[M][N] = X[M][K] W[K][N], f16, tiles sized to fill the card once
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#ifndef CPA
#define CPA "cp.async.cg.shared.global"
#endif
__device__ __forceinline__ void cpAsync16(void* dst, const void* src, bool valid) {
  uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
  asm volatile(CPA " [%0], [%1], 16, %2;" :: "r"(d), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cpCommit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpWait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void ldsm4(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void ldsm4t(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#ifndef INTER
#define INTER 0
#endif
#ifndef SKIPA
#define SKIPA 0
#endif
#ifndef SKIPB
#define SKIPB 0
#endif
// a block: WM x WN warps, each a register tile of RM m-tiles (16 rows) x CN n-tiles (8 columns); K in chunks of KC, ST stages
template <int WM, int WN, int RM, int CN, int KC, int ST, int MMA, int MINB>
struct Geo {
  static constexpr int BM = WM * RM * 16, BN = WN * CN * 8, TH = WM * WN * 32, LDA = KC * 2 + 16, LDB = BN * 2 + 16;
  static constexpr size_t STAGE = (size_t)BM * LDA + (size_t)KC * LDB, SMEM = ST * STAGE;
};
template <int WM, int WN, int RM, int CN, int KC, int ST, int MMA, int MINB>
__global__ void __launch_bounds__(WM * WN * 32, MINB) gemmK(const half* __restrict__ X, const half* __restrict__ W, half* __restrict__ Y, int M, int N, int K) {
  using G = Geo<WM, WN, RM, CN, KC, ST, MMA, MINB>;
  constexpr int BM = G::BM, BN = G::BN, TH = G::TH, LDA = G::LDA, LDB = G::LDB;
  extern __shared__ __align__(16) unsigned char sm[];
  const int nt_ = (N + BN - 1) / BN, bn = blockIdx.x % nt_, bm = blockIdx.x / nt_;
  const int m0 = bm * BM, n0 = bn * BN;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp / WN, wn = warp % WN;
  constexpr int PA = (BM * KC / 8 + TH - 1) / TH, PB = (KC * BN / 8 + TH - 1) / TH;
  auto piece = [&](int k0, int st, int sl) {
    unsigned char* dst = sm + st * G::STAGE;
    if (sl < PA) {
      const int p = threadIdx.x + sl * TH;
      if (SKIPA == 0 && p < BM * KC / 8) {
        const int r = p / (KC / 8), q = p % (KC / 8);
        const bool ok = m0 + r < M;
        cpAsync16(dst + r * LDA + q * 16, X + (size_t)(ok ? m0 + r : 0) * K + k0 + q * 8, ok);
      }
    } else {
      const int p = threadIdx.x + (sl - PA) * TH;
      if (SKIPB == 0 && p < KC * BN / 8) {
        unsigned char* db = dst + BM * LDA;
        const int r = p / (BN / 8), q = p % (BN / 8);
        const bool ok = n0 + q * 8 < N;
        cpAsync16(db + r * LDB + q * 16, W + (size_t)(k0 + r) * N + (ok ? n0 + q * 8 : 0), ok);
      }
    }
  };
  auto issue = [&](int k0, int st) {
#pragma unroll
    for (int sl = 0; sl < PA + PB; ++sl) piece(k0, st, sl);
    cpCommit();
  };
  float acc[RM][CN][4];
#pragma unroll
  for (int r = 0; r < RM; ++r)
#pragma unroll
    for (int t = 0; t < CN; ++t) { acc[r][t][0] = 0.f; acc[r][t][1] = 0.f; acc[r][t][2] = 0.f; acc[r][t][3] = 0.f; }
  const int chunks = K / KC;
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), nl = lane >> 4;
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) { if (s < chunks) issue(s * KC, s); else cpCommit(); }
#pragma unroll 1
  for (int ch = 0; ch < chunks; ++ch) {
    const int st = ch % ST;
    cpWait<ST - 2>();
    __syncthreads();
    const bool more = ch + ST - 1 < chunks; const int nk0 = (ch + ST - 1) * KC, nst = (ch + ST - 1) % ST;
    if (!INTER) { if (more) issue(nk0, nst); else cpCommit(); }
    const unsigned char* As = sm + st * G::STAGE; const unsigned char* Bs = As + BM * LDA;
    if (MMA) {
#pragma unroll
    for (int ks = 0; ks < KC / 16; ++ks) {
      uint32_t a[RM][4], vb[CN / 2][4];
#pragma unroll
      for (int r = 0; r < RM; ++r) ldsm4(a[r], As + ((wm * RM + r) * 16 + (lane & 15)) * LDA + ks * 32 + (lane >> 4) * 16);
#pragma unroll
      for (int nt = 0; nt < CN; nt += 2) ldsm4t(vb[nt / 2], Bs + (ks * 16 + kl) * LDB + ((wn * CN + nt + nl) * 8) * 2);
#pragma unroll
      for (int r = 0; r < RM; ++r)
#pragma unroll
      {
#pragma unroll
        for (int nt = 0; nt < CN; nt += 2) { mma16816(acc[r][nt], a[r], vb[nt / 2][0], vb[nt / 2][1]); mma16816(acc[r][nt + 1], a[r], vb[nt / 2][2], vb[nt / 2][3]); }
        if (INTER && more) {
#pragma unroll
          for (int sl = 0; sl < PA + PB; ++sl) if (sl * (KC / 16) * RM / (PA + PB) == ks * RM + r) piece(nk0, nst, sl);
        }
      }
    }
    if (INTER) cpCommit();
    } else { acc[0][0][0] += (float)As[threadIdx.x] + (float)Bs[threadIdx.x]; }
  }
#pragma unroll
  for (int r = 0; r < RM; ++r) {
    const int r0 = m0 + (wm * RM + r) * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int nt = 0; nt < CN; ++nt) {
      const int c = n0 + (wn * CN + nt) * 8 + tig * 2;
      if (c < N && r0 < M) *reinterpret_cast<half2*>(Y + (size_t)r0 * N + c) = __floats2half2_rn(acc[r][nt][0], acc[r][nt][1]);
      if (c < N && r1 < M) *reinterpret_cast<half2*>(Y + (size_t)r1 * N + c) = __floats2half2_rn(acc[r][nt][2], acc[r][nt][3]);
    }
  }
}
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
template <int WM, int WN, int RM, int CN, int KC, int ST, int MMA, int MINB>
void run(const char* tag, const half* X, const half* W, half* Y, const half* ref, int M, int N, int K, int NB) {
  using G = Geo<WM, WN, RM, CN, KC, ST, MMA, MINB>;
  if (K % KC) { printf("%s: shape\n", tag); return; }
  cudaFuncSetAttribute(gemmK<WM, WN, RM, CN, KC, ST, MMA, MINB>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)G::SMEM);
  const unsigned nb = (unsigned)((M + G::BM - 1) / G::BM * ((N + G::BN - 1) / G::BN));
  double best = 1e9;
  for (int r = 0; r < 5; ++r) {
    cudaDeviceSynchronize(); double t0 = now();
    for (int k = 0; k < 240; ++k) gemmK<WM, WN, RM, CN, KC, ST, MMA, MINB><<<nb, G::TH, G::SMEM>>>(X, W + (size_t)(k % NB) * N * K, Y, M, N, K);
    if (cudaDeviceSynchronize() != cudaSuccess) { printf("%s: launch failed\n", tag); return; }
    double dt = (now() - t0) / 240; if (dt < best) best = dt;
  }
  gemmK<WM, WN, RM, CN, KC, ST, MMA, MINB><<<nb, G::TH, G::SMEM>>>(X, W, Y, M, N, K); cudaDeviceSynchronize();
  std::vector<half> a((size_t)M * N), b((size_t)M * N);
  cudaMemcpy(a.data(), Y, a.size() * 2, cudaMemcpyDeviceToHost); cudaMemcpy(b.data(), ref, b.size() * 2, cudaMemcpyDeviceToHost);
  double err = 0, mag = 0; for (size_t i = 0; i < a.size(); ++i) { double d = __half2float(a[i]) - __half2float(b[i]); err += d * d; mag += (double)__half2float(b[i]) * __half2float(b[i]); }
  printf("  %-28s tile %dx%d, %u blocks x %d threads, %zu KB: %.1f us  %.0f TFLOP/s  relerr %.1e\n", tag, G::BM, G::BN, nb, G::TH, G::SMEM >> 10, best * 1e6, 2.0 * M * N * K / best / 1e12, mag > 0 ? sqrt(err / mag) : -1);
}
int main(int argc, char** argv) {
  cublasHandle_t h; cublasCreate(&h);
  const int M = argc > 1 ? atoi(argv[1]) : 1312, NB = argc > 2 ? atoi(argv[2]) : 24;
  int shapes[3][2] = {{3072, 768}, {768, 1536}, {768, 768}};
  for (auto& s : shapes) {
    int N = s[0], K = s[1];
    half *W, *X, *Y, *R; cudaMalloc(&W, (size_t)NB * N * K * 2); cudaMalloc(&X, (size_t)M * K * 2); cudaMalloc(&Y, (size_t)M * N * 2); cudaMalloc(&R, (size_t)M * N * 2);
    { std::vector<half> w((size_t)NB * N * K), x((size_t)M * K); srand(1);
      for (auto& v : w) v = __float2half((rand() % 2001 - 1000) / 20000.f); for (auto& v : x) v = __float2half((rand() % 2001 - 1000) / 1000.f);
      cudaMemcpy(W, w.data(), w.size() * 2, cudaMemcpyHostToDevice); cudaMemcpy(X, x.data(), x.size() * 2, cudaMemcpyHostToDevice); }
    float one = 1, zero = 0; double best = 1e9;
    for (int r = 0; r < 5; ++r) {
      cudaDeviceSynchronize(); double t0 = now();
      for (int k = 0; k < 240; ++k) cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one, W + (size_t)(k % NB) * N * K, CUDA_R_16F, N, X, CUDA_R_16F, K, &zero, R, CUDA_R_16F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
      cudaDeviceSynchronize(); double dt = (now() - t0) / 240; if (dt < best) best = dt;
    }
    cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one, W, CUDA_R_16F, N, X, CUDA_R_16F, K, &zero, R, CUDA_R_16F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    cudaDeviceSynchronize();
    printf("M=%d  %d -> %d: cuBLAS %.1f us (%.0f TFLOP/s)\n", M, K, N, best * 1e6, 2.0 * M * N * K / best / 1e12);
    run<2, 4, 5, 8, 32, 4, 1, 1>("160x256 kc32 st4", X, W, Y, R, M, N, K, NB);
    run<2, 4, 5, 8, 32, 3, 1, 1>("160x256 kc32 st3", X, W, Y, R, M, N, K, NB);
    run<2, 2, 5, 8, 32, 4, 1, 2>("160x128 kc32 st4", X, W, Y, R, M, N, K, NB);
    run<2, 4, 4, 8, 32, 4, 1, 1>("128x256 kc32 st4", X, W, Y, R, M, N, K, NB);
    run<2, 4, 5, 8, 64, 2, 1, 1>("160x256 kc64 st2", X, W, Y, R, M, N, K, NB);
    cudaFree(W); cudaFree(X); cudaFree(Y); cudaFree(R);
  }
  return 0;
}
