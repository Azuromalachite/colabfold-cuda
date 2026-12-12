// What one SM does a microsecond, an instruction class at a time: the "speed of light" for a kernel's instruction budget.
// A block an SM of W warps (W = 1 ... 16) runs N iterations of one operation on registers / its own shared memory; the
// time gives SM-cycles an operation (at the clock nvidia-smi reports) and the warps at which the SM saturates.
//   nvcc -O2 -std=c++17 -arch=sm_120 sm_rates.cu -o sm_rates && ./sm_rates [clock MHz]
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("cuda error %s line %d\n", cudaGetErrorString(e), __LINE__); exit(1); } } while (0)
enum { MMA8, MMA16, LDSM, FMA, TANH, CVT8, SMSTORE, SMLOAD, CPASYNC, MMA8_LD, STAGE, GFRAG, STAGE_MMA, GFRAG_MMA, MIX, NOPS };
static const char* NAMES[NOPS] = {"mma e4m3 m16n8k32 (8 accumulators)", "mma f16 m16n8k16 (8 accumulators)", "ldmatrix x4", "fma f32 (4 chains)",
  "tanh.approx (4 chains)", "cvt e4m3x2.f32", "shared byte store", "shared u32 load", "cp.async 16 B (L2-resident source)", "mma e4m3 + its ldmatrix (2 B a k32 step)",
  "a step's B staged: 16 cp.async + 16 ldmatrix, per 16", "a step's B from global: 16 uint4 loads, per 16", "staged step + its 64 mma, per 64 mma", "global-fragment step + its 64 mma, per 64 mma",
  "even warps mma, odd warps tanh + byte store"};
__device__ __forceinline__ void mma8(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm4(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
template <int OP>
__global__ void rateK(int iters, const unsigned char* __restrict__ src, float* __restrict__ sink) {
  __shared__ __align__(16) unsigned char sm[16384 + 16];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  for (int i = threadIdx.x; i < 16384; i += blockDim.x) sm[i] = (unsigned char)(0x30 + (i & 7));
  __syncthreads();
  float c[8][4] = {};
  uint32_t a[4] = {0x30313233u + lane, 0x34353637u, 0x30313233u, 0x34353637u}, b[4] = {0x38393a3bu, 0x30313233u + lane, 0x38393a3bu, 0x30313233u};
  float f[4] = {0.1f * lane, 0.2f, 0.3f, 0.4f};
  unsigned char* mine = sm + (warp & 7) * 2048;
  for (int it = 0; it < iters; ++it) {
    if constexpr (OP == MMA8) {
#pragma unroll
      for (int k = 0; k < 8; ++k) mma8(c[k], a, b[k & 1], b[2 + (k & 1)]);
    } else if constexpr (OP == MMA16) {
#pragma unroll
      for (int k = 0; k < 8; ++k) mma16(c[k], a, b[k & 1], b[2 + (k & 1)]);
    } else if constexpr (OP == MMA8_LD) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        uint32_t fb[4]; ldsm4(fb, mine + (lane & 15) * 64 + (lane >> 4) * 16 + k * 256);
        mma8(c[2 * k], a, fb[0], fb[1]); mma8(c[2 * k + 1], a, fb[2], fb[3]);
      }
    } else if constexpr (OP == LDSM) {
#pragma unroll
      for (int k = 0; k < 8; ++k) { uint32_t fb[4]; ldsm4(fb, mine + (lane & 15) * 64 + (lane >> 4) * 16 + k * 128); a[k & 3] ^= fb[0] ^ fb[3]; }
    } else if constexpr (OP == FMA) {
#pragma unroll
      for (int k = 0; k < 8; ++k) f[k & 3] = fmaf(f[k & 3], 0.999f, 0.001f);
    } else if constexpr (OP == TANH) {
#pragma unroll
      for (int k = 0; k < 8; ++k) { float t; asm volatile("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(f[k & 3])); f[k & 3] = t; }
    } else if constexpr (OP == CVT8) {
#pragma unroll
      for (int k = 0; k < 8; ++k) { unsigned short s; asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(s) : "f"(f[k & 3]), "f"(f[(k + 1) & 3])); a[k & 3] ^= s; }
    } else if constexpr (OP == SMSTORE) {
#pragma unroll
      for (int k = 0; k < 8; ++k) mine[lane * 61 + k * 7 + (it & 15)] = (unsigned char)(it + k);
    } else if constexpr (OP == SMLOAD) {
#pragma unroll
      for (int k = 0; k < 8; ++k) a[k & 3] ^= *reinterpret_cast<const uint32_t*>(mine + ((lane * 60 + k * 36 + (it & 15) * 4) & 2044));
    } else if constexpr (OP == CPASYNC) {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        uint32_t d = (uint32_t)__cvta_generic_to_shared(mine + ((lane * 64 + k * 16) & 2032));
        const unsigned char* s = src + (((size_t)blockIdx.x * 4096 + (size_t)it * 2048 + lane * 64 + k * 16) & ((1u << 18) - 16));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(s) : "memory");
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
      asm volatile("cp.async.wait_group 0;" ::: "memory");
    }
    if constexpr (OP == STAGE || OP == STAGE_MMA) {
      // a triangle-input step as it is: the next step's two [16][256] tiles by cp.async (16 a thread at 128 threads - here 8 KB / threads),
      // this step's 16 ldmatrix, a barrier
      const unsigned char* s0 = src + (((size_t)it * 8192) & ((1u << 18) - 8192));
      unsigned char* st = sm + (it & 1) * 8192;
      for (int t = threadIdx.x; t < 512; t += blockDim.x) {
        uint32_t d = (uint32_t)__cvta_generic_to_shared(st + t * 16);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(s0 + t * 16) : "memory");
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
      const unsigned char* cur = sm + ((it & 1) ^ 1) * 8192;
#pragma unroll
      for (int k = 0; k < 16; ++k) {
        uint32_t fb[4]; ldsm4(fb, cur + (lane & 15) * 256 + (lane >> 4) * 16 + (k & 7) * 32 + (k >> 3) * 4096);
        if constexpr (OP == STAGE_MMA) { mma8(c[k & 3], a, fb[0], fb[1]); mma8(c[4 + (k & 3)], a, fb[2], fb[3]); mma8(c[(k + 1) & 3], b, fb[0], fb[1]); mma8(c[4 + ((k + 1) & 3)], b, fb[2], fb[3]); }
        else a[k & 3] ^= fb[0] ^ fb[3];
      }
      asm volatile("cp.async.wait_group 0;" ::: "memory");
      __syncthreads();
    } else if constexpr (OP == GFRAG || OP == GFRAG_MMA) {
      // the same step with the tiles stored in fragment order: a uint4 a thread a k32 step a tile, straight from global (every warp
      // and block the same addresses)
      const unsigned char* s0 = src + (((size_t)it * 8192) & ((1u << 18) - 8192));
#pragma unroll
      for (int k = 0; k < 16; ++k) {
        const uint4 fb = *reinterpret_cast<const uint4*>(s0 + k * 512 + lane * 16);
        if constexpr (OP == GFRAG_MMA) { mma8(c[k & 3], a, fb.x, fb.y); mma8(c[4 + (k & 3)], a, fb.z, fb.w); mma8(c[(k + 1) & 3], b, fb.x, fb.y); mma8(c[4 + ((k + 1) & 3)], b, fb.z, fb.w); }
        else a[k & 3] ^= fb.x ^ fb.w;
      }
    } else if constexpr (OP == MIX) {
      if (warp & 1) {
#pragma unroll
        for (int k = 0; k < 8; ++k) { float t; asm volatile("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(f[k & 3])); f[k & 3] = t; mine[lane * 61 + k * 7 + (it & 15)] = (unsigned char)(it + k); }
      } else {
#pragma unroll
        for (int k = 0; k < 8; ++k) mma8(c[k], a, b[k & 1], b[2 + (k & 1)]);
      }
    }
  }
  float s = f[0] + f[1] + f[2] + f[3] + (float)(a[0] ^ a[1] ^ a[2] ^ a[3]);
#pragma unroll
  for (int k = 0; k < 8; ++k) s += c[k][0] + c[k][3];
  if (threadIdx.x == 0) sink[blockIdx.x] = s + sm[5];
}
int main(int argc, char** argv) {
  const double mhz = argc > 1 ? atof(argv[1]) : 2430.0;
  int dev = 0, sms = 0; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  unsigned char* src; float* sink; CK(cudaMalloc(&src, 1 << 18)); CK(cudaMemset(src, 0x30, 1 << 18)); CK(cudaMalloc(&sink, sms * sizeof(float)));
  printf("%d SMs, clock taken as %.0f MHz; SM-cycles an operation by warps an SM (one block an SM)\n%-42s", sms, mhz, "operation");
  const int WS[] = {1, 2, 4, 8, 12, 16};
  for (int w : WS) printf(" %6dw", w);
  printf("   ops/us an SM at best\n");
  auto run = [&](int op, int w, int iters) {
    switch (op) {
#define CASE(O) case O: rateK<O><<<sms, 32 * w>>>(iters, src, sink); break;
      CASE(MMA8) CASE(MMA16) CASE(LDSM) CASE(FMA) CASE(TANH) CASE(CVT8) CASE(SMSTORE) CASE(SMLOAD) CASE(CPASYNC) CASE(MMA8_LD) CASE(STAGE) CASE(GFRAG) CASE(STAGE_MMA) CASE(GFRAG_MMA) CASE(MIX)
    }
  };
  for (int op = 0; op < NOPS; ++op) {
    printf("%-42s", NAMES[op]);
    double bestRate = 0;
    for (int w : WS) {
      const int iters = op >= STAGE && op != MIX ? 4000 : 20000;
      run(op, w, 100); CK(cudaDeviceSynchronize());
      double best = 1e30;
      for (int r = 0; r < 3; ++r) { auto t0 = std::chrono::steady_clock::now(); run(op, w, iters); CK(cudaDeviceSynchronize()); double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); if (t < best) best = t; }
      const double per = op == STAGE || op == GFRAG || op == STAGE_MMA || op == GFRAG_MMA ? 1 : op == MIX ? 4 : 8;   // (a step a warp; the mma warps' 8)
      const double ops = (double)iters * per * w;
      const double cyc = best * mhz * 1e6 / ops;
      if (ops / best > bestRate) bestRate = ops / best;
      printf(" %7.2f", cyc);
    }
    printf("   %8.0f\n", bestRate / 1e6);
  }
  return 0;
}
