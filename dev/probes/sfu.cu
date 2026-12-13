// how fast is ex2.approx.f16x2 against plain f16x2 arithmetic, per SM? (the pair attention's softmax: 16 a tile and thread)
#include <cuda_fp16.h>
#include <cstdio>
#include <chrono>
#include <cuda_runtime.h>
__device__ __forceinline__ unsigned ex2h2(unsigned x) { unsigned r; asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(x)); return r; }
__device__ __forceinline__ unsigned sub2(unsigned x, unsigned y) { unsigned r; asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(x), "r"(y)); return r; }
__device__ __forceinline__ unsigned max2(unsigned x, unsigned y) { unsigned r; asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(x), "r"(y)); return r; }
__device__ __forceinline__ float ex2f(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
template <int MODE>
__global__ void k(unsigned* out, int iters) {
  unsigned S[16]; float F[16];
  for (int i = 0; i < 16; ++i) { S[i] = 0xBC00BC00u + threadIdx.x + i; F[i] = -1.f - i; }   // -1.0 halves
  const unsigned one = 0x3C003C00u;
  for (int it = 0; it < iters; ++it) {
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      if constexpr (MODE == 0) { S[i] = sub2(ex2h2(S[i]), one); }            // ex2 + sub (keeps the value near -0.5..-1)
      else if constexpr (MODE == 1) { S[i] = sub2(max2(S[i], one), one); S[i] = sub2(S[i], one); S[i] = max2(S[i], 0xBC00BC00u); }  // 4 plain
      else if constexpr (MODE == 2) { S[i] = sub2(S[i], one); S[i] = max2(S[i], 0xBC00BC00u); }  // 2 plain
      else { F[i] = ex2f(F[i]) - 1.5f; }                                     // f32 ex2 + sub
    }
  }
  unsigned a = 0; for (int i = 0; i < 16; ++i) a ^= S[i] ^ __float_as_uint(F[i]);
  if (threadIdx.x == 0) out[blockIdx.x] = a;
}
template <int MODE> double run(unsigned* out, int blocks, int threads, int iters) {
  k<MODE><<<blocks, threads>>>(out, 16); cudaDeviceSynchronize();
  auto a = std::chrono::steady_clock::now();
  k<MODE><<<blocks, threads>>>(out, iters); cudaDeviceSynchronize();
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count();
}
int main() {
  unsigned* out; cudaMalloc(&out, 4096 * 4);
  int sms = 132; const int iters = 200000;
  for (int threads : {128, 256, 512, 1024}) for (int bps : {1, 2}) {
    if (threads * bps > 2048) continue;
    const double n = (double)sms * bps * threads * iters * 16;
    double t0 = run<0>(out, sms * bps, threads, iters), t1 = run<1>(out, sms * bps, threads, iters), t2 = run<2>(out, sms * bps, threads, iters), t3 = run<3>(out, sms * bps, threads, iters);
    // mode 0 = n ex2 + n sub; mode 1 = 4n plain; mode 2 = 2n plain; so plain rate from (t1 - t2) and ex2 cost = t0 - t2 / 2
    const double plain = 2 * n / (t1 - t2), tex = t0 - t2 / 2, tex32 = t3 - t2 / 2;
    printf("%4d threads x %d blocks an SM: plain f16x2 %.3g instr/s (%.3g an SM) | ex2.f16x2 %.3g/s (%.3g an SM, %.1fx a plain op's time) | ex2.f32 %.3g/s\n",
           threads, bps, plain, plain / sms, n / tex, n / tex / sms, (tex / n) * plain, n / tex32);
  }
}
