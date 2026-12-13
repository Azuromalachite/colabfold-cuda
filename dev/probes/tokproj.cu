// tokproj.cu - can a hand e4m3 GEMM laid out as ONE WAVE of blocks beat cuBLASLt on the denoiser's small wide products?
// The token attention's q|k|v|gate projection at five samples of 261 tokens is rows 1,305 x k 768 -> n 3,072: 6.2 GFLOP,
// 7 us at the e4m3 pipe, 20-24 us in cuBLASLt (FP8 / f16), because the library's tiling leaves most SMs idle or waiting.
// Here a block is R = 16 WARPS rows x NCG output columns, the operands streamed in k chunks of KC bytes (cp.async, two
// stages): X [rows][K] e4m3, W [N][K] e4m3 (a column's K bytes contiguous), out [rows][N] f16.
//   nvcc -O2 -std=c++17 -arch=sm_120 -o tokproj tokproj.cu && ./tokproj [rows] [K] [N]
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); exit(1); } } while (0)

__device__ __forceinline__ void cpAsync16(void* dst, const void* src, bool valid) {
  uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cpCommit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpWait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void ldsm4(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void mma8(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <int WARPS, int NCG, int KC, int MINB>
__global__ void __launch_bounds__(WARPS * 32, MINB)
tokProjK(const uint8_t* __restrict__ X, const uint8_t* __restrict__ W, half* __restrict__ out, int rows, int K, int N, float s) {
  constexpr int R = 16 * WARPS, NTH = 32 * WARPS, LDX = KC + 16, LDW = KC + 16;
  constexpr int XS = R * LDX, WS = NCG * LDW, STAGE = XS + WS;
  extern __shared__ __align__(16) unsigned char smem[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3, m = lane >> 3;
  const int row0 = blockIdx.y * R, n0 = blockIdx.x * NCG;
  auto issue = [&](int kc, int st) {
    unsigned char* xs = smem + st * STAGE; unsigned char* ws = xs + XS;
#pragma unroll
    for (int u = threadIdx.x; u < R * (KC / 16); u += NTH) {
      int r = u / (KC / 16), c = (u % (KC / 16)) * 16, row = row0 + r;
      cpAsync16(xs + r * LDX + c, X + (size_t)(row < rows ? row : 0) * K + kc * KC + c, row < rows);
    }
#pragma unroll
    for (int u = threadIdx.x; u < NCG * (KC / 16); u += NTH) {
      int r = u / (KC / 16), c = (u % (KC / 16)) * 16;
      cpAsync16(ws + r * LDW + c, W + (size_t)(n0 + r) * K + kc * KC + c, true);
    }
    cpCommit();
  };
  float acc[NCG / 8][4] = {};
  const int chunks = K / KC;
  issue(0, 0);
  for (int kc = 0; kc < chunks; ++kc) {
    const int st = kc & 1;
    if (kc + 1 < chunks) { issue(kc + 1, st ^ 1); cpWait<1>(); } else { cpWait<0>(); }
    __syncthreads();
    const unsigned char* xs = smem + st * STAGE; const unsigned char* ws = xs + XS;
#pragma unroll
    for (int ks = 0; ks < KC / 32; ++ks) {
      uint32_t xa[4];
      const unsigned char* xr = xs + (warp * 16 + g) * LDX + ks * 32 + tig * 4;
      xa[0] = *reinterpret_cast<const uint32_t*>(xr); xa[1] = *reinterpret_cast<const uint32_t*>(xr + 8 * LDX);
      xa[2] = *reinterpret_cast<const uint32_t*>(xr + 16); xa[3] = *reinterpret_cast<const uint32_t*>(xr + 8 * LDX + 16);
#pragma unroll
      for (int nt = 0; nt < NCG / 8; nt += 2) {
        uint32_t f[4];
        ldsm4(f, ws + ((nt + (m >> 1)) * 8 + (lane & 7)) * LDW + ks * 32 + (m & 1) * 16);
        mma8(acc[nt], xa, f[0], f[1]);
        mma8(acc[nt + 1], xa, f[2], f[3]);
      }
    }
    __syncthreads();
  }
  const int ra = row0 + warp * 16 + g, rb = ra + 8;
#pragma unroll
  for (int nt = 0; nt < NCG / 8; ++nt) {
    const int c = n0 + nt * 8 + tig * 2;
    if (ra < rows) *reinterpret_cast<half2*>(out + (size_t)ra * N + c) = __floats2half2_rn(acc[nt][0] * s, acc[nt][1] * s);
    if (rb < rows) *reinterpret_cast<half2*>(out + (size_t)rb * N + c) = __floats2half2_rn(acc[nt][2] * s, acc[nt][3] * s);
  }
}

template <int WARPS, int NCG, int KC, int MINB>
static void run(const uint8_t* X, const uint8_t* W, half* out, int rows, int K, int N, const std::vector<float>& ref, const char* name) {
  constexpr int R = 16 * WARPS;
  const int bytes = 2 * (R * (KC + 16) + NCG * (KC + 16));
  CK(cudaFuncSetAttribute((tokProjK<WARPS, NCG, KC, MINB>), cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
  dim3 grid(N / NCG, (rows + R - 1) / R);
  cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
  float best = 1e9f;
  for (int rep = 0; rep < 5; ++rep) {
    for (int i = 0; i < 20; ++i) tokProjK<WARPS, NCG, KC, MINB><<<grid, WARPS * 32, bytes>>>(X, W, out, rows, K, N, 1.f);
    CK(cudaEventRecord(a));
    for (int i = 0; i < 200; ++i) tokProjK<WARPS, NCG, KC, MINB><<<grid, WARPS * 32, bytes>>>(X, W, out, rows, K, N, 1.f);
    CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
    float ms; CK(cudaEventElapsedTime(&ms, a, b)); if (ms < best) best = ms;
  }
  std::vector<half> o(64); CK(cudaMemcpy(o.data(), out + (size_t)(rows - 1) * N + N - 64, 64 * sizeof(half), cudaMemcpyDeviceToHost));
  float err = 0; for (int i = 0; i < 64; ++i) err = fmaxf(err, fabsf(__half2float(o[i]) - ref[i]));
  const double us = best * 1000.0 / 200, tf = 2.0 * rows * K * N / us / 1e6;
  printf("  %-34s %4u blocks, %3d KB a block: %6.1f us, %4.0f TFLOP/s, max error %.3g\n", name, grid.x * grid.y, bytes >> 10, us, tf, err);
}

int main(int argc, char** argv) {
  const int rows = argc > 1 ? atoi(argv[1]) : 1305, K = argc > 2 ? atoi(argv[2]) : 768, N = argc > 3 ? atoi(argv[3]) : 3072;
  std::vector<uint8_t> x((size_t)rows * K), w((size_t)N * K);
  // e4m3 codes of small exact values: 0x38 = 1.0, 0x30 = 0.5, 0xB8 = -1.0, 0 = 0
  const uint8_t codes[4] = {0x38, 0x30, 0xB8, 0x00}; const float vals[4] = {1.f, 0.5f, -1.f, 0.f};
  uint32_t sd = 12345; auto rnd = [&] { sd = sd * 1664525u + 1013904223u; return (sd >> 24) & 3; };
  std::vector<uint8_t> xi(x.size()), wi(w.size());
  for (size_t i = 0; i < x.size(); ++i) { xi[i] = rnd(); x[i] = codes[xi[i]]; }
  for (size_t i = 0; i < w.size(); ++i) { wi[i] = rnd(); w[i] = codes[wi[i]]; }
  std::vector<float> ref(64);
  for (int i = 0; i < 64; ++i) { double s = 0; for (int k = 0; k < K; ++k) s += vals[xi[(size_t)(rows - 1) * K + k]] * vals[wi[(size_t)(N - 64 + i) * K + k]]; ref[i] = (float)s; }
  uint8_t *X, *W; half* out;
  CK(cudaMalloc(&X, x.size())); CK(cudaMalloc(&W, w.size())); CK(cudaMalloc(&out, (size_t)rows * N * sizeof(half)));
  CK(cudaMemcpy(X, x.data(), x.size(), cudaMemcpyHostToDevice)); CK(cudaMemcpy(W, w.data(), w.size(), cudaMemcpyHostToDevice));
  printf("rows %d, K %d, N %d: %.2f GFLOP (%.1f us at 892 TFLOP/s)\n", rows, K, N, 2.0 * rows * K * N / 1e9, 2.0 * rows * K * N / 892e6);
  run<4, 192, 64, 2>(X, W, out, rows, K, N, ref, "4 warps x 192 columns, k 64");
  run<4, 128, 64, 2>(X, W, out, rows, K, N, ref, "4 warps x 128 columns, k 64");
  run<4, 96, 64, 2>(X, W, out, rows, K, N, ref, "4 warps x 96 columns, k 64");
  run<4, 192, 128, 1>(X, W, out, rows, K, N, ref, "4 warps x 192 columns, k 128");
  run<4, 96, 128, 2>(X, W, out, rows, K, N, ref, "4 warps x 96 columns, k 128");
  run<8, 96, 64, 2>(X, W, out, rows, K, N, ref, "8 warps x 96 columns, k 64");
  run<8, 64, 128, 2>(X, W, out, rows, K, N, ref, "8 warps x 64 columns, k 128");
  run<2, 192, 64, 3>(X, W, out, rows, K, N, ref, "2 warps x 192 columns, k 64");
  // (five samples in ONE WAVE of one block an SM - the token attention's rule: 144-192 blocks on 188 SMs)
  run<16, 96, 64, 1>(X, W, out, rows, K, N, ref, "16 warps x 96 columns, k 64");
  run<16, 128, 64, 1>(X, W, out, rows, K, N, ref, "16 warps x 128 columns, k 64");
  run<12, 128, 64, 1>(X, W, out, rows, K, N, ref, "12 warps x 128 columns, k 64");
  run<11, 128, 64, 1>(X, W, out, rows, K, N, ref, "11 warps x 128 columns, k 64");
  run<9, 192, 64, 1>(X, W, out, rows, K, N, ref, "9 warps x 192 columns, k 64");
  run<12, 128, 128, 1>(X, W, out, rows, K, N, ref, "12 warps x 128 columns, k 128");
  run<16, 96, 128, 1>(X, W, out, rows, K, N, ref, "16 warps x 96 columns, k 128");
  run<8, 192, 64, 1>(X, W, out, rows, K, N, ref, "8 warps x 192 columns, k 64");
  run<12, 96, 64, 1>(X, W, out, rows, K, N, ref, "12 warps x 96 columns, k 64");
  // (one sample's shapes - 264 rows: fewer rounds of k, more blocks an SM)
  run<4, 64, 256, 3>(X, W, out, rows, K, N, ref, "4 warps x 64 columns, k 256");
  run<4, 32, 256, 4>(X, W, out, rows, K, N, ref, "4 warps x 32 columns, k 256");
  run<4, 96, 256, 2>(X, W, out, rows, K, N, ref, "4 warps x 96 columns, k 256");
  run<4, 48, 128, 3>(X, W, out, rows, K, N, ref, "4 warps x 48 columns, k 128");
  run<4, 32, 128, 4>(X, W, out, rows, K, N, ref, "4 warps x 32 columns, k 128");
  run<2, 64, 256, 4>(X, W, out, rows, K, N, ref, "2 warps x 64 columns, k 256");
  run<2, 32, 256, 6>(X, W, out, rows, K, N, ref, "2 warps x 32 columns, k 256");
  run<1, 64, 256, 8>(X, W, out, rows, K, N, ref, "1 warp x 64 columns, k 256");
  run<1, 32, 256, 8>(X, W, out, rows, K, N, ref, "1 warp x 32 columns, k 256");
  return 0;
}
