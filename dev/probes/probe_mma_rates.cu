// probe_mma_rates.cu - Standalone opt-in hardware MMA throughput-ratio probe.
//
// Purpose:
//   Measure hardware instruction-throughput ratios directly on the active GPU via
//   SM cycle counters (clock64()) without relying on GPU marketing-name substrings
//   or hardcoded SM counts. Strictly observational: keeps device facts, measured
//   throughput ratios, and validated dispatch policy completely separate.
//
// Probes (all using 4 independent accumulator chains per warp, 8 warps/CTA = 2
// warps per SM sub-partition, symmetric A-B-B-A phase ordering inside one CTA so
// DVFS/power-cap clock changes cancel in SM-cycle ratios):
//   1) hmma_f32_vs_f16 (sm_80+):
//        mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
//        vs
//        mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16
//   2) fp8_f32_vs_f16  (sm_89+):
//        mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32
//        vs
//        mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16
//   3) fp8_vs_mxfp8_unity (sm_120a / sm_121a):
//        mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32
//        vs
//        mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0
//        (unity scales 0x7F7F7F7Fu)
//
// Build examples (self-contained, no repo headers needed):
//   nvcc -O2 -std=c++17 -gencode=arch=compute_120a,code=sm_120a dev/probes/probe_mma_rates.cu -o probe_mma_rates
//   nvcc -O2 -std=c++17 -gencode=arch=compute_89,code=sm_89      dev/probes/probe_mma_rates.cu -o probe_mma_rates
//   nvcc -O2 -std=c++17 \
//     -gencode=arch=compute_80,code=sm_80 -gencode=arch=compute_86,code=sm_86 \
//     -gencode=arch=compute_89,code=sm_89 -gencode=arch=compute_90a,code=sm_90a \
//     -gencode=arch=compute_120a,code=sm_120a dev/probes/probe_mma_rates.cu -o probe_mma_rates
//
// Run:
//   ./probe_mma_rates [--device=N] [--repeats=7] [--iters=64] [--stress[=mem|tc]] [--verbose] [--self-test]

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace mma_probe {

constexpr int kThreads = 256;          // 8 warps = 2 warps per SM sub-partition
constexpr int kWarps = kThreads / 32;  // 8
constexpr int kChains = 4;             // 4 independent MMA accumulator chains per warp
constexpr int kSinkStride = 2 * kChains;  // fast[0..3], slow[0..3] per thread (no XOR cancellation)
constexpr int kSinkElems = kThreads * kSinkStride;
constexpr int kSmMaskWords = 16;       // tracks up to 512 distinct SM IDs
constexpr int kDefaultIters = 64;      // 64 * 4 = 256 MMAs/warp/phase (512 MMAs/subp/phase)
constexpr int kDefaultRepeats = 7;     // 7 symmetric A-B-B-A warm repeats

enum class Verdict {
  kFullRate,       // ratio in [0.80, 1.25], low spread, >=2 repeats, valid phases
  kHalfRate,       // ratio in [1.65, 2.40], low spread, >=2 repeats, valid phases
  kInconclusive,   // deadband, excessive spread, single repeat, invalid phase, or incomplete stress overlap
  kUnsupported,    // instruction not compiled/supported for active arch
};

static const char* verdictStr(Verdict v) {
  switch (v) {
    case Verdict::kFullRate:     return "FULL_RATE (~1x)";
    case Verdict::kHalfRate:     return "HALF_RATE (~2x)";
    case Verdict::kInconclusive: return "INCONCLUSIVE";
    case Verdict::kUnsupported:  return "UNSUPPORTED_ARCH";
  }
  return "INCONCLUSIVE";
}

struct PhaseResult {
  uint64_t fastCyclesA1;
  uint64_t slowCyclesB1;
  uint64_t slowCyclesB2;
  uint64_t fastCyclesA2;
  uint32_t mmasPerWarp;  // MMAs per warp in one phase (= iters * kChains)
  uint32_t supported;    // 1 if compiled for active arch, 0 if stub
  uint32_t probeSmid;    // hardware %smid of the probe CTA
};

struct Summary {
  const char* name;
  const char* slowInstr;
  const char* fastInstr;
  Verdict verdict;
  const char* reason;
  int supported;
  int repeats;
  int iters;
  int binaryVersion;
  int ptxVersion;
  int numRegs;
  int sinkOk;
  int onStressedSmHits;
  double firstCallUs;
  double warmMedianUs;
  double warmMaxUs;
  double fastCycPerMmaMed;
  double slowCycPerMmaMed;
  double ratioMed;
  double ratioP25;
  double ratioP75;
  double ratioMin;
  double ratioMax;
  double relSpread;  // (max - min) / median
};

__device__ __forceinline__ uint32_t readSmid() {
  uint32_t s = 0;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
  return s;
}

// ============================================================================
// Device MMA helpers (explicit PTX instructions & operand layouts)
// ============================================================================

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mmaHmmaF16(uint32_t& d0, uint32_t& d1,
                                           uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                           uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
      "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
      : "+r"(d0), "+r"(d1)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mmaHmmaF32(float& d0, float& d1, float& d2, float& d3,
                                           uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                           uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
__device__ __forceinline__ void mmaFp8F16(uint32_t& d0, uint32_t& d1,
                                          uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                          uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
      "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
      : "+r"(d0), "+r"(d1)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mmaFp8F32(float& d0, float& d1, float& d2, float& d3,
                                          uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                          uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)
__device__ __forceinline__ void mmaMxFp8F32(float& d0, float& d1, float& d2, float& d3,
                                            uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                            uint32_t b0, uint32_t b1,
                                            uint32_t sfa, uint32_t sfb) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X"
      ".f32.e4m3.e4m3.f32.ue8m0 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}
#endif

// ============================================================================
// Probe Kernel 1: HMMA FP32-accum vs FP16-accum (sm_80+)
// ============================================================================
__global__ void __launch_bounds__(kThreads, 1)
probeHmmaF32vsF16K(PhaseResult* out, uint32_t* sink, int iters, uint32_t seed) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int tid = (int)threadIdx.x;
  // Small non-zero FP16 operands (0x2C00 = 0.0625) perturbed by seed so ptxas cannot constant-fold.
  const uint32_t tag = ((seed ^ (uint32_t)tid) & 3u);
  const uint32_t a0 = 0x2C002C00u | tag, a1 = 0x2C002C00u | (tag << 16);
  const uint32_t a2 = 0x28002800u | tag, a3 = 0x28002800u | (tag << 16);
  const uint32_t b0 = 0x2C002C00u,       b1 = 0x28002800u;

  // Distinct per-chain initial accumulators so each chain produces a distinct, non-zero output.
  uint32_t h0[kChains], h1[kChains];
  float f0[kChains], f1[kChains], f2[kChains], f3[kChains];
#pragma unroll
  for (int c = 0; c < kChains; ++c) {
    // Distinct small positive FP16 values in [0.0625, 0.25] packed into half2
    const uint32_t hc = 0x2C00u + (uint32_t)c * 0x0400u;
    h0[c] = hc | (hc << 16);
    h1[c] = (hc + 0x0100u) | ((hc + 0x0100u) << 16);
    f0[c] = 0.125f * (float)(c + 1);
    f1[c] = 0.250f * (float)(c + 1);
    f2[c] = 0.375f * (float)(c + 1);
    f3[c] = 0.500f * (float)(c + 1);
  }

  auto runFast = [&]() -> uint64_t {
    __syncthreads();
    const uint64_t t0 = clock64();
#pragma unroll 1
    for (int i = 0; i < iters; ++i) {
#pragma unroll
      for (int c = 0; c < kChains; ++c) mmaHmmaF16(h0[c], h1[c], a0, a1, a2, a3, b0, b1);
    }
    __syncthreads();
    const uint64_t t1 = clock64();
    return t1 - t0;
  };
  auto runSlow = [&]() -> uint64_t {
    __syncthreads();
    const uint64_t t0 = clock64();
#pragma unroll 1
    for (int i = 0; i < iters; ++i) {
#pragma unroll
      for (int c = 0; c < kChains; ++c) mmaHmmaF32(f0[c], f1[c], f2[c], f3[c], a0, a1, a2, a3, b0, b1);
    }
    __syncthreads();
    const uint64_t t1 = clock64();
    return t1 - t0;
  };

  // Symmetric A-B-B-A sequence cancels linear clock/contention drift.
  const uint64_t a1c = runFast();
  const uint64_t b1c = runSlow();
  const uint64_t b2c = runSlow();
  const uint64_t a2c = runFast();

  // Store every chain and variant separately outside the clock64() window (no XOR cancellation).
  uint32_t* mySink = sink + tid * kSinkStride;
#pragma unroll
  for (int c = 0; c < kChains; ++c) {
    mySink[c] = h0[c] + h1[c];
    mySink[kChains + c] = __float_as_uint(f0[c] + f1[c] + f2[c] + f3[c]);
  }
  if (tid == 0) {
    out->fastCyclesA1 = a1c;
    out->slowCyclesB1 = b1c;
    out->slowCyclesB2 = b2c;
    out->fastCyclesA2 = a2c;
    out->mmasPerWarp = (uint32_t)(iters * kChains);
    out->supported = 1u;
    out->probeSmid = readSmid();
  }
#else
  (void)sink; (void)iters; (void)seed;
  if (threadIdx.x == 0) {
    out->fastCyclesA1 = out->slowCyclesB1 = out->slowCyclesB2 = out->fastCyclesA2 = 0;
    out->mmasPerWarp = 0;
    out->supported = 0u;
    out->probeSmid = 0u;
  }
#endif
}

// ============================================================================
// Probe Kernel 2: Plain FP8 e4m3 FP32-accum vs FP16-accum (sm_89+)
// ============================================================================
__global__ void __launch_bounds__(kThreads, 1)
probeFp8F32vsF16K(PhaseResult* out, uint32_t* sink, int iters, uint32_t seed) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  const int tid = (int)threadIdx.x;
  // Valid small E4M3 bytes (0x20 = 0.0625, 0x28 = 0.125) perturbed by seed.
  const uint32_t tag = ((seed ^ (uint32_t)tid) & 3u);
  const uint32_t a0 = 0x20202020u | tag, a1 = 0x20202020u | (tag << 8);
  const uint32_t a2 = 0x28282828u | tag, a3 = 0x28282828u | (tag << 8);
  const uint32_t b0 = 0x20202020u,       b1 = 0x28282828u;

  uint32_t h0[kChains], h1[kChains];
  float f0[kChains], f1[kChains], f2[kChains], f3[kChains];
#pragma unroll
  for (int c = 0; c < kChains; ++c) {
    const uint32_t hc = 0x2C00u + (uint32_t)c * 0x0400u;
    h0[c] = hc | (hc << 16);
    h1[c] = (hc + 0x0100u) | ((hc + 0x0100u) << 16);
    f0[c] = 0.125f * (float)(c + 1);
    f1[c] = 0.250f * (float)(c + 1);
    f2[c] = 0.375f * (float)(c + 1);
    f3[c] = 0.500f * (float)(c + 1);
  }

  auto runFast = [&]() -> uint64_t {
    __syncthreads();
    const uint64_t t0 = clock64();
#pragma unroll 1
    for (int i = 0; i < iters; ++i) {
#pragma unroll
      for (int c = 0; c < kChains; ++c) mmaFp8F16(h0[c], h1[c], a0, a1, a2, a3, b0, b1);
    }
    __syncthreads();
    const uint64_t t1 = clock64();
    return t1 - t0;
  };
  auto runSlow = [&]() -> uint64_t {
    __syncthreads();
    const uint64_t t0 = clock64();
#pragma unroll 1
    for (int i = 0; i < iters; ++i) {
#pragma unroll
      for (int c = 0; c < kChains; ++c) mmaFp8F32(f0[c], f1[c], f2[c], f3[c], a0, a1, a2, a3, b0, b1);
    }
    __syncthreads();
    const uint64_t t1 = clock64();
    return t1 - t0;
  };

  const uint64_t a1c = runFast();
  const uint64_t b1c = runSlow();
  const uint64_t b2c = runSlow();
  const uint64_t a2c = runFast();

  uint32_t* mySink = sink + tid * kSinkStride;
#pragma unroll
  for (int c = 0; c < kChains; ++c) {
    mySink[c] = h0[c] + h1[c];
    mySink[kChains + c] = __float_as_uint(f0[c] + f1[c] + f2[c] + f3[c]);
  }
  if (tid == 0) {
    out->fastCyclesA1 = a1c;
    out->slowCyclesB1 = b1c;
    out->slowCyclesB2 = b2c;
    out->fastCyclesA2 = a2c;
    out->mmasPerWarp = (uint32_t)(iters * kChains);
    out->supported = 1u;
    out->probeSmid = readSmid();
  }
#else
  (void)sink; (void)iters; (void)seed;
  if (threadIdx.x == 0) {
    out->fastCyclesA1 = out->slowCyclesB1 = out->slowCyclesB2 = out->fastCyclesA2 = 0;
    out->mmasPerWarp = 0;
    out->supported = 0u;
    out->probeSmid = 0u;
  }
#endif
}

// ============================================================================
// Probe Kernel 3: Plain FP8 e4m3->f32 vs Unity-Scale MXFP8 e4m3->f32 (sm_120a/121a)
// ============================================================================
__global__ void __launch_bounds__(kThreads, 1)
probeFp8vsMxFp8K(PhaseResult* out, uint32_t* sink, int iters, uint32_t seed) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)
  const int tid = (int)threadIdx.x;
  const uint32_t tag = ((seed ^ (uint32_t)tid) & 3u);
  const uint32_t a0 = 0x20202020u | tag, a1 = 0x20202020u | (tag << 8);
  const uint32_t a2 = 0x28282828u | tag, a3 = 0x28282828u | (tag << 8);
  const uint32_t b0 = 0x20202020u,       b1 = 0x28282828u;
  const uint32_t sfa = 0x7F7F7F7Fu,      sfb = 0x7F7F7F7Fu;  // UE8M0 = 1.0

  float m0[kChains], m1[kChains], m2[kChains], m3[kChains];
  float f0[kChains], f1[kChains], f2[kChains], f3[kChains];
#pragma unroll
  for (int c = 0; c < kChains; ++c) {
    m0[c] = 0.125f * (float)(c + 1);
    m1[c] = 0.250f * (float)(c + 1);
    m2[c] = 0.375f * (float)(c + 1);
    m3[c] = 0.500f * (float)(c + 1);
    f0[c] = 0.1875f * (float)(c + 1);
    f1[c] = 0.3125f * (float)(c + 1);
    f2[c] = 0.4375f * (float)(c + 1);
    f3[c] = 0.5625f * (float)(c + 1);
  }

  auto runFast = [&]() -> uint64_t {
    __syncthreads();
    const uint64_t t0 = clock64();
#pragma unroll 1
    for (int i = 0; i < iters; ++i) {
#pragma unroll
      for (int c = 0; c < kChains; ++c) mmaMxFp8F32(m0[c], m1[c], m2[c], m3[c], a0, a1, a2, a3, b0, b1, sfa, sfb);
    }
    __syncthreads();
    const uint64_t t1 = clock64();
    return t1 - t0;
  };
  auto runSlow = [&]() -> uint64_t {
    __syncthreads();
    const uint64_t t0 = clock64();
#pragma unroll 1
    for (int i = 0; i < iters; ++i) {
#pragma unroll
      for (int c = 0; c < kChains; ++c) mmaFp8F32(f0[c], f1[c], f2[c], f3[c], a0, a1, a2, a3, b0, b1);
    }
    __syncthreads();
    const uint64_t t1 = clock64();
    return t1 - t0;
  };

  const uint64_t a1c = runFast();
  const uint64_t b1c = runSlow();
  const uint64_t b2c = runSlow();
  const uint64_t a2c = runFast();

  uint32_t* mySink = sink + tid * kSinkStride;
#pragma unroll
  for (int c = 0; c < kChains; ++c) {
    mySink[c] = __float_as_uint(m0[c] + m1[c] + m2[c] + m3[c]);
    mySink[kChains + c] = __float_as_uint(f0[c] + f1[c] + f2[c] + f3[c]);
  }
  if (tid == 0) {
    out->fastCyclesA1 = a1c;
    out->slowCyclesB1 = b1c;
    out->slowCyclesB2 = b2c;
    out->fastCyclesA2 = a2c;
    out->mmasPerWarp = (uint32_t)(iters * kChains);
    out->supported = 1u;
    out->probeSmid = readSmid();
  }
#else
  (void)sink; (void)iters; (void)seed;
  if (threadIdx.x == 0) {
    out->fastCyclesA1 = out->slowCyclesB1 = out->slowCyclesB2 = out->fastCyclesA2 = 0;
    out->mmasPerWarp = 0;
    out->supported = 0u;
    out->probeSmid = 0u;
  }
#endif
}

// ============================================================================
// Optional concurrent all-SM stress kernels (--stress=mem / --stress=tc)
// Runs 1 CTA/SM (256 threads) with strictly disjoint per-thread memory indices,
// system-scope release publication of per-CTA %smid, warp-uniform system-scope
// acquire shutdown before mma.sync.aligned, and system-scope finish counter.
// ============================================================================
__device__ __forceinline__ void stReleaseSysS32(int* ptr, int val) {
  asm volatile("st.release.sys.global.s32 [%0], %1;\n" :: "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ int ldAcquireSysS32(const int* ptr) {
  int v = 0;
  asm volatile("ld.acquire.sys.global.s32 %0, [%1];\n" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}

constexpr int kStressWarps = 8;
constexpr int kWarpExitUnknown = 0;
constexpr int kWarpExitStop = 1;
constexpr int kWarpExitCap = 2;

__global__ void stressLoadK(float* buf, size_t n, int tcMode,
                            const int* stopFlag, int* ctaSmid, int* warpExit) {
  if (threadIdx.x == 0) {
    stReleaseSysS32(ctaSmid + blockIdx.x, (int)readSmid());
  }
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t totalThreads = (size_t)gridDim.x * blockDim.x;
  const size_t slices = (totalThreads > 0 && n >= totalThreads) ? (n / totalThreads) : 1u;
  const int warp = (int)(threadIdx.x >> 5);
  const int lane = (int)(threadIdx.x & 31u);

  float a = 1.0001f + (float)(idx & 31) * 1e-4f;
  float b = 0.9997f;
  uint32_t d0 = 0x2C002C00u, d1 = 0x28002800u;
  const uint32_t ma = 0x2C002C00u | (uint32_t)(idx & 3u);
  const uint32_t mb = 0x28002800u;

  uint32_t l = 0;
  bool stoppedByHost = false;
  // High loop cap (host clears via stopFlag) so stress warps do not exit early before final repeat.
  while (l < 20000000u) {
    if ((l & 15u) == 0u) {
      // Single system-scope acquire load by lane 0, then warp-uniform broadcast before mma.sync.aligned.
      int stop = (lane == 0) ? ldAcquireSysS32(stopFlag) : 0;
      stop = __shfl_sync(0xffffffffu, stop, 0);
      if (stop != 0) {
        stoppedByHost = true;
        break;
      }
    }
    if (tcMode) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#pragma unroll 8
      for (int k = 0; k < 32; ++k) mmaHmmaF16(d0, d1, ma, ma, mb, mb, ma, mb);
#else
#pragma unroll 8
      for (int k = 0; k < 64; ++k) a = fmaf(a, b, 0.0001f);
#endif
    } else {
      // Disjoint per-thread slot even across wrap: idx + (l % slices) * totalThreads.
      const size_t p = idx + ((size_t)l % slices) * totalThreads;
      float v = buf[p];
#pragma unroll 8
      for (int k = 0; k < 64; ++k) {
        a = fmaf(a, b, v);
        v = fmaf(v, 0.9999f, 0.0001f);
      }
      buf[p] = a;
    }
    ++l;
  }
  if ((a == -123456.0f) || (d0 == 0xDEAD1234u && d1 == 0xBEEF5678u)) {
    if (idx < n) buf[idx] = a;  // Private per-thread sink slot (no race).
  }
  // Lane 0 of each warp writes STOP or CAP into its own device-memory slot (initialized UNKNOWN);
  // host reads after cudaStreamSynchronize(stressStream) (no mapped RMW / atomicAdd_system).
  if (lane == 0 && warp < kStressWarps) {
    warpExit[(size_t)blockIdx.x * (size_t)kStressWarps + (size_t)warp] =
        stoppedByHost ? kWarpExitStop : kWarpExitCap;
  }
}

// ============================================================================
// Pure host classifier with per-phase validation, >=2 repeat check & self-test
// ============================================================================
struct RawSample {
  uint64_t a1;
  uint64_t b1;
  uint64_t b2;
  uint64_t a2;
  double mmasPerSubp;
};

struct Classification {
  Verdict verdict;
  const char* reason;
  double fastCycMed;
  double slowCycMed;
  double ratioMed;
  double ratioP25;
  double ratioP75;
  double ratioMin;
  double ratioMax;
  double relSpread;
};

static double percentileOf(std::vector<double> v, double p) {
  std::sort(v.begin(), v.end());
  const size_t n = v.size();
  if (n == 1) return v[0];
  const double pos = p * (double)(n - 1);
  const size_t lo = (size_t)pos;
  const size_t hi = std::min(lo + 1, n - 1);
  const double frac = pos - (double)lo;
  return v[lo] * (1.0 - frac) + v[hi] * frac;
}

static double medianOf(std::vector<double> v) {
  return percentileOf(std::move(v), 0.5);
}

static Classification classifyRawSamples(const std::vector<RawSample>& samples) {
  Classification c{Verdict::kInconclusive, "no samples", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  if (samples.empty()) return c;

  std::vector<double> ratios, fastCyc, slowCyc;
  ratios.reserve(samples.size());
  fastCyc.reserve(samples.size());
  slowCyc.reserve(samples.size());

  // Validate every individual phase (A1, B1, B2, A2) BEFORE averaging pairs.
  for (const auto& s : samples) {
    if (!std::isfinite(s.mmasPerSubp) || s.mmasPerSubp <= 0.0) {
      c.reason = "invalid mmasPerSubp";
      return c;
    }
    const double ca1 = (double)s.a1 / s.mmasPerSubp;
    const double cb1 = (double)s.b1 / s.mmasPerSubp;
    const double cb2 = (double)s.b2 / s.mmasPerSubp;
    const double ca2 = (double)s.a2 / s.mmasPerSubp;
    if (!std::isfinite(ca1) || !std::isfinite(cb1) || !std::isfinite(cb2) || !std::isfinite(ca2) ||
        ca1 < 0.5 || cb1 < 0.5 || cb2 < 0.5 || ca2 < 0.5) {
      c.reason = "invalid or near-zero individual phase cycle count";
      return c;
    }
    const double fCyc = 0.5 * (ca1 + ca2);
    const double sCyc = 0.5 * (cb1 + cb2);
    const double r = sCyc / fCyc;
    if (!std::isfinite(r) || r <= 0.0) {
      c.reason = "non-finite ratio";
      return c;
    }
    fastCyc.push_back(fCyc);
    slowCyc.push_back(sCyc);
    ratios.push_back(r);
  }

  c.fastCycMed = medianOf(fastCyc);
  c.slowCycMed = medianOf(slowCyc);
  c.ratioMed = medianOf(ratios);
  c.ratioP25 = percentileOf(ratios, 0.25);
  c.ratioP75 = percentileOf(ratios, 0.75);
  c.ratioMin = *std::min_element(ratios.begin(), ratios.end());
  c.ratioMax = *std::max_element(ratios.begin(), ratios.end());
  c.relSpread = (c.ratioMed > 0.0) ? ((c.ratioMax - c.ratioMin) / c.ratioMed) : 1e9;

  // A single warm repeat has zero spread by construction; print raw sample but mark inconclusive.
  if (samples.size() < 2) {
    c.verdict = Verdict::kInconclusive;
    c.reason = "single warm repeat cannot bound spread (need repeats >= 2)";
    return c;
  }

  constexpr double kMaxRelSpread = 0.15;
  if (c.relSpread > kMaxRelSpread) {
    c.verdict = Verdict::kInconclusive;
    c.reason = "repeat spread > 15% (contention or timer jitter)";
    return c;
  }
  if (c.ratioMed >= 0.80 && c.ratioMed <= 1.25) {
    c.verdict = Verdict::kFullRate;
    c.reason = "median in [0.80, 1.25] with <=15% spread";
    return c;
  }
  if (c.ratioMed >= 1.65 && c.ratioMed <= 2.40) {
    c.verdict = Verdict::kHalfRate;
    c.reason = "median in [1.65, 2.40] with <=15% spread";
    return c;
  }
  c.verdict = Verdict::kInconclusive;
  c.reason = "median outside [0.80,1.25] and [1.65,2.40] decision bands";
  return c;
}

static int runSelfTest() {
  int fails = 0;
  auto expect = [&](const char* label, Verdict want, const std::vector<RawSample>& ss) {
    auto got = classifyRawSamples(ss);
    const bool ok = got.verdict == want;
    printf("SELF_TEST %-30s  got=%-16s  want=%-16s  (%s)  %s\n",
           label, verdictStr(got.verdict), verdictStr(want), got.reason, ok ? "PASS" : "FAIL");
    if (!ok) fails++;
  };
  constexpr double M = 512.0;
  expect("clean_full_rate",      Verdict::kFullRate,     {{8192,8192,8192,8192,M}, {8192,8240,8240,8192,M}, {8200,8192,8192,8200,M}});
  expect("clean_half_rate",      Verdict::kHalfRate,     {{8192,16384,16384,8192,M}, {8200,16400,16380,8190,M}, {8192,16300,16350,8192,M}});
  expect("deadband_1p45x",       Verdict::kInconclusive, {{8192,11878,11878,8192,M}, {8192,11880,11880,8192,M}, {8192,11875,11875,8192,M}});
  expect("high_spread_noisy",    Verdict::kInconclusive, {{8192,8192,8192,8192,M}, {8192,10000,10000,8192,M}, {8192,8200,8200,8192,M}});
  expect("out_of_range_3p5x",    Verdict::kInconclusive, {{8192,28672,28672,8192,M}, {8192,28700,28700,8192,M}});
  expect("zero_phase_masked",    Verdict::kInconclusive, {{0,8192,8192,16384,M}, {8192,8192,8192,8192,M}});
  expect("single_warm_repeat",   Verdict::kInconclusive, {{8192,8192,8192,8192,M}});
  expect("zero_cycles_stub",     Verdict::kInconclusive, {{0,0,0,0,M}, {0,0,0,0,M}});
  return fails == 0 ? 0 : 1;
}

static int popcountSmMask(const uint32_t* mask) {
  int cnt = 0;
  for (int i = 0; i < kSmMaskWords; ++i) {
    uint32_t x = mask[i];
    while (x) { cnt += (int)(x & 1u); x >>= 1; }
  }
  return cnt;
}

static bool smBitSet(const uint32_t* mask, uint32_t smid) {
  if ((smid >> 5) >= (uint32_t)kSmMaskWords) return false;
  return (mask[smid >> 5] & (1u << (smid & 31u))) != 0u;
}

template <class KernelFn>
static Summary runProbe(const char* name, const char* slowInstr, const char* fastInstr,
                        KernelFn fn, int minCc, int activeCc,
                        PhaseResult* dOut, PhaseResult* hOut,
                        uint32_t* dSink, uint32_t* hSink,
                        const uint32_t* hSmMask,
                        cudaStream_t stream, int repeats, int iters, bool verbose) {
  Summary s{};
  s.name = name;
  s.slowInstr = slowInstr;
  s.fastInstr = fastInstr;
  s.repeats = repeats;
  s.iters = iters;
  s.verdict = Verdict::kUnsupported;
  s.reason = "arch below minimum";

  cudaFuncAttributes attr{};
  if (cudaFuncGetAttributes(&attr, fn) != cudaSuccess) {
    (void)cudaGetLastError();
    s.reason = "cudaFuncGetAttributes failed (not compiled for device)";
    return s;
  }
  s.binaryVersion = attr.binaryVersion;
  s.ptxVersion = attr.ptxVersion;
  s.numRegs = attr.numRegs;

  if (activeCc < minCc || attr.ptxVersion < minCc) {
    s.reason = "active device or compiled PTX below required arch";
    return s;
  }
  if (minCc == 120 && activeCc != 120 && activeCc != 121) {
    s.reason = "mxf8f6f4 block_scale probe is sm_120a/sm_121a specific";
    return s;
  }

  std::vector<RawSample> samples;
  std::vector<double> warmUs;

  // Measure first-call wall overhead (r==0, discarded from ratio stats) and verify per-chain sink readback.
  for (int r = 0; r <= repeats; ++r) {
    auto t0 = std::chrono::steady_clock::now();
    fn<<<1, kThreads, 0, stream>>>(dOut, dSink, iters, (uint32_t)(0x9E3779B9u + r));
    cudaError_t err = cudaGetLastError();
    if (err == cudaSuccess) err = cudaMemcpyAsync(hOut, dOut, sizeof(PhaseResult), cudaMemcpyDeviceToHost, stream);
    if (r == 0 && err == cudaSuccess) {
      err = cudaMemcpyAsync(hSink, dSink, kSinkElems * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
    }
    // Even if the second copy fails, the first may still be writing hOut.
    // All three probes share these buffers. Finish queued work before reuse.
    const cudaError_t syncErr = cudaStreamSynchronize(stream);
    if (err == cudaSuccess) err = syncErr;
    auto t1 = std::chrono::steady_clock::now();
    const double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    if (err != cudaSuccess) {
      (void)cudaGetLastError();
      s.verdict = Verdict::kInconclusive;
      s.reason = "CUDA launch or sync error";
      return s;
    }
    if (r == 0) {
      s.firstCallUs = us;
      s.supported = (int)hOut->supported;
      if (!hOut->supported) {
        s.verdict = Verdict::kUnsupported;
        s.reason = "kernel compiled as stub for active arch (check -gencode)";
        return s;
      }
      // Verify all 4 chains x 2 variants on lane 0 are non-zero and pairwise distinct per variant.
      bool ok = true;
      for (int v = 0; v < 2; ++v) {
        for (int c = 0; c < kChains; ++c) {
          uint32_t val = hSink[v * kChains + c];
          if (val == 0u) ok = false;
          for (int c2 = c + 1; c2 < kChains; ++c2) {
            if (val == hSink[v * kChains + c2]) ok = false;
          }
        }
      }
      s.sinkOk = ok ? 1 : 0;
      continue;
    }
    warmUs.push_back(us);
    const double mmasPerSubp = (double)hOut->mmasPerWarp * (double)(kWarps / 4);  // 2 warps/sub-partition
    samples.push_back(RawSample{hOut->fastCyclesA1, hOut->slowCyclesB1, hOut->slowCyclesB2, hOut->fastCyclesA2, mmasPerSubp});
    if (hSmMask && smBitSet(hSmMask, hOut->probeSmid)) s.onStressedSmHits++;
    if (verbose) {
      const double fCyc = 0.5 * ((double)hOut->fastCyclesA1 + (double)hOut->fastCyclesA2) / mmasPerSubp;
      const double sCyc = 0.5 * ((double)hOut->slowCyclesB1 + (double)hOut->slowCyclesB2) / mmasPerSubp;
      const double ratio = (fCyc > 0.0) ? (sCyc / fCyc) : 0.0;
      printf("    rep %2d (sm=%3u): A1=%llu B1=%llu B2=%llu A2=%llu  fast=%.2f slow=%.2f  ratio=%.4f  wall=%.1f us\n",
             r, hOut->probeSmid,
             (unsigned long long)hOut->fastCyclesA1, (unsigned long long)hOut->slowCyclesB1,
             (unsigned long long)hOut->slowCyclesB2, (unsigned long long)hOut->fastCyclesA2,
             fCyc, sCyc, ratio, us);
    }
  }

  auto cls = classifyRawSamples(samples);
  s.verdict = cls.verdict;
  s.reason = cls.reason;
  s.fastCycPerMmaMed = cls.fastCycMed;
  s.slowCycPerMmaMed = cls.slowCycMed;
  s.ratioMed = cls.ratioMed;
  s.ratioP25 = cls.ratioP25;
  s.ratioP75 = cls.ratioP75;
  s.ratioMin = cls.ratioMin;
  s.ratioMax = cls.ratioMax;
  s.relSpread = cls.relSpread;
  s.warmMedianUs = medianOf(warmUs);
  s.warmMaxUs = *std::max_element(warmUs.begin(), warmUs.end());
  if (!s.sinkOk) {
    s.verdict = Verdict::kInconclusive;
    s.reason = "warm-up per-chain sink verification failed";
  }
  return s;
}

static void printSummary(const Summary& s, bool stressMode) {
  printf("Probe: %s\n", s.name);
  printf("  slow instr : %s\n", s.slowInstr);
  printf("  fast instr : %s\n", s.fastInstr);
  printf("  config     : %d threads (%d warps, %d independent chains/warp, %d iters -> %d MMAs/warp/phase, symmetric A-B-B-A x %d)\n",
         kThreads, kWarps, kChains, s.iters, s.iters * kChains, s.repeats);
  const char* sinkStr = (s.verdict == Verdict::kUnsupported)
                            ? "N/A"
                            : (s.sinkOk ? "OK(8_distinct_nonzero)" : "FAIL");
  printf("  image      : binaryVersion=%d ptxVersion=%d numRegs=%d sink_check=%s\n",
         s.binaryVersion, s.ptxVersion, s.numRegs, sinkStr);
  if (s.verdict == Verdict::kUnsupported) {
    printf("  verdict    : %s (%s)\n", verdictStr(s.verdict), s.reason);
    return;
  }
  printf("  cycles/mma : fast=%.2f  slow=%.2f  (per SM sub-partition, 2 warps/subp)\n",
         s.fastCycPerMmaMed, s.slowCycPerMmaMed);
  printf("  ratio      : median=%.4f  iqr=[%.4f, %.4f]  range=[%.4f, %.4f]  rel_spread=%.2f%%\n",
         s.ratioMed, s.ratioP25, s.ratioP75, s.ratioMin, s.ratioMax, s.relSpread * 100.0);
  printf("  overhead   : first_call=%.1f us  warm_median=%.1f us  warm_max=%.1f us",
         s.firstCallUs, s.warmMedianUs, s.warmMaxUs);
  if (stressMode) printf("  on_stressed_sm=%d/%d", s.onStressedSmHits, s.repeats);
  printf("\n");
  printf("  verdict    : %s (%s)\n", verdictStr(s.verdict), s.reason);
}

}  // namespace mma_probe

int main(int argc, char** argv) {
  int dev = 0;
  int repeats = mma_probe::kDefaultRepeats;
  int iters = mma_probe::kDefaultIters;
  int stressMode = 0;  // 0=idle, 1=mem+fma, 2=tensor-core
  bool selfTest = false;
  bool verbose = false;

  for (int i = 1; i < argc; ++i) {
    if (std::strncmp(argv[i], "--device=", 9) == 0) dev = std::atoi(argv[i] + 9);
    else if (std::strncmp(argv[i], "--repeats=", 10) == 0) repeats = std::max(1, std::atoi(argv[i] + 10));
    else if (std::strncmp(argv[i], "--iters=", 8) == 0) iters = std::max(4, std::atoi(argv[i] + 8));
    else if (std::strcmp(argv[i], "--stress") == 0 || std::strcmp(argv[i], "--stress=mem") == 0) stressMode = 1;
    else if (std::strcmp(argv[i], "--stress=tc") == 0) stressMode = 2;
    else if (std::strcmp(argv[i], "--self-test") == 0) selfTest = true;
    else if (std::strcmp(argv[i], "--verbose") == 0) verbose = true;
    else {
      fprintf(stderr, "Usage: %s [--device=N] [--repeats=7] [--iters=64] [--stress[=mem|tc]] [--verbose] [--self-test]\n", argv[0]);
      return 2;
    }
  }

  if (selfTest) {
    int rc = mma_probe::runSelfTest();
    printf("SELF_TEST_RESULT: %s\n", rc == 0 ? "ALL_PASS" : "FAIL");
    if (rc != 0) return rc;
  }

  int devCount = 0;
  if (cudaGetDeviceCount(&devCount) != cudaSuccess || dev < 0 || dev >= devCount) {
    fprintf(stderr, "CUDA device %d unavailable (count=%d)\n", dev, devCount);
    return 1;
  }
  cudaError_t setErr = cudaSetDevice(dev);
  if (setErr != cudaSuccess) {
    fprintf(stderr, "probe_mma_rates: cudaSetDevice(%d) failed: %s (%d)\n",
            dev, cudaGetErrorString(setErr), (int)setErr);
    return 1;
  }

  cudaDeviceProp prop{};
  cudaError_t propErr = cudaGetDeviceProperties(&prop, dev);
  if (propErr != cudaSuccess) {
    fprintf(stderr, "probe_mma_rates: cudaGetDeviceProperties(%d) failed: %s (%d)\n",
            dev, cudaGetErrorString(propErr), (int)propErr);
    return 1;
  }
  int maxOptinSmem = 0, driverVer = 0, runtimeVer = 0;
  cudaDeviceGetAttribute(&maxOptinSmem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  cudaDriverGetVersion(&driverVer);
  cudaRuntimeGetVersion(&runtimeVer);
  const int cc = prop.major * 10 + prop.minor;

  printf("=== 1. Device Facts (CUDA Queries Only) ===\n");
  printf("  device       : %d / %d (%s)\n", dev, devCount, prop.name);
  printf("  compute_cap  : %d.%d (cc=%d)\n", prop.major, prop.minor, cc);
  printf("  sms          : %d\n", prop.multiProcessorCount);
  printf("  l2_cache     : %.1f MiB (%d B)\n", prop.l2CacheSize / (1024.0 * 1024.0), prop.l2CacheSize);
  printf("  optin_smem   : %d B\n", maxOptinSmem);
  printf("  vram         : %.2f GiB\n", prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
  printf("  cuda_ver     : driver=%d runtime=%d\n", driverVer, runtimeVer);
  const char* loadStr = stressMode == 0 ? "IDLE" : (stressMode == 1 ? "CONCURRENT_ALL_SM_MEM_FMA" : "CONCURRENT_ALL_SM_TENSOR_CORE");
  printf("  load_mode    : %s\n", loadStr);

  mma_probe::PhaseResult* dOut = nullptr;
  mma_probe::PhaseResult* hOut = nullptr;
  uint32_t* dSink = nullptr;
  uint32_t* hSink = nullptr;
  cudaStream_t probeStream = nullptr;

  // Optional background 1-CTA/SM stress stream with disjoint per-thread indexing,
  // per-CTA system-scope %smid publication, pre-timing snapshot, warp-uniform stop,
  // and per-warp device exit-reason slots (UNKNOWN / STOP / CAP, checked after sync).
  cudaStream_t stressStream = nullptr;
  float* dStressBuf = nullptr;
  int* dWarpExit = nullptr;
  int* hStopFlag = nullptr;
  int* hCtaSmid = nullptr;

  auto cleanupAll = [&]() {
    if (stressStream) (void)cudaStreamDestroy(stressStream);
    if (dStressBuf) (void)cudaFree(dStressBuf);
    if (dWarpExit) (void)cudaFree(dWarpExit);
    if (hStopFlag) (void)cudaFreeHost((void*)hStopFlag);
    if (hCtaSmid) (void)cudaFreeHost((void*)hCtaSmid);
    if (dOut) (void)cudaFree(dOut);
    if (hOut) (void)cudaFreeHost(hOut);
    if (dSink) (void)cudaFree(dSink);
    if (hSink) (void)cudaFreeHost(hSink);
    if (probeStream) (void)cudaStreamDestroy(probeStream);
  };
  auto checkSetup = [&](const char* what, cudaError_t err) -> bool {
    if (err == cudaSuccess) return true;
    fprintf(stderr, "probe_mma_rates: %s failed: %s (%d)\n", what, cudaGetErrorString(err), (int)err);
    cleanupAll();
    return false;
  };

  if (!checkSetup("cudaStreamCreateWithFlags(probeStream)", cudaStreamCreateWithFlags(&probeStream, cudaStreamNonBlocking)) ||
      !checkSetup("cudaMalloc(dOut)", cudaMalloc(&dOut, sizeof(mma_probe::PhaseResult))) ||
      !checkSetup("cudaHostAlloc(hOut)", cudaHostAlloc(&hOut, sizeof(mma_probe::PhaseResult), cudaHostAllocDefault)) ||
      !checkSetup("cudaMalloc(dSink)", cudaMalloc(&dSink, mma_probe::kSinkElems * sizeof(uint32_t))) ||
      !checkSetup("cudaHostAlloc(hSink)", cudaHostAlloc(&hSink, mma_probe::kSinkElems * sizeof(uint32_t), cudaHostAllocDefault))) {
    return 1;
  }

  uint32_t startSmMask[mma_probe::kSmMaskWords] = {};
  int stressCtas = prop.multiProcessorCount;
  const int totalStressWarps = stressCtas * mma_probe::kStressWarps;
  int startedBefore = 0;
  int distinctSmsBefore = 0;
  bool stressStartTimedOut = false;
  if (stressMode != 0) {
    cudaFuncAttributes tmpAttr{};
    (void)cudaFuncGetAttributes(&tmpAttr, mma_probe::probeHmmaF32vsF16K);
    (void)cudaFuncGetAttributes(&tmpAttr, mma_probe::probeFp8F32vsF16K);
    (void)cudaFuncGetAttributes(&tmpAttr, mma_probe::probeFp8vsMxFp8K);
    (void)cudaGetLastError();

    // Ensure buffer size >= totalThreads * 64 slices for disjoint per-thread streaming.
    const size_t totalStressThreads = (size_t)stressCtas * 256u;
    const size_t kStressElems = std::max<size_t>(64u * 1024u * 1024u, totalStressThreads * 64u);
    int *dStop = nullptr, *dCtaSmid = nullptr;
    if (!checkSetup("cudaStreamCreateWithFlags(stressStream)", cudaStreamCreateWithFlags(&stressStream, cudaStreamNonBlocking)) ||
        !checkSetup("cudaMalloc(dStressBuf)", cudaMalloc(&dStressBuf, kStressElems * sizeof(float))) ||
        !checkSetup("cudaMemsetAsync(dStressBuf)", cudaMemsetAsync(dStressBuf, 0, kStressElems * sizeof(float), stressStream)) ||
        !checkSetup("cudaMalloc(dWarpExit)", cudaMalloc(&dWarpExit, (size_t)totalStressWarps * sizeof(int))) ||
        !checkSetup("cudaMemsetAsync(dWarpExit)", cudaMemsetAsync(dWarpExit, 0, (size_t)totalStressWarps * sizeof(int), stressStream)) ||
        !checkSetup("cudaHostAlloc(hStopFlag)", cudaHostAlloc((void**)&hStopFlag, sizeof(int), cudaHostAllocMapped)) ||
        !checkSetup("cudaHostAlloc(hCtaSmid)", cudaHostAlloc((void**)&hCtaSmid, (size_t)stressCtas * sizeof(int), cudaHostAllocMapped)) ||
        !checkSetup("cudaHostGetDevicePointer(hStopFlag)", cudaHostGetDevicePointer(&dStop, (void*)hStopFlag, 0)) ||
        !checkSetup("cudaHostGetDevicePointer(hCtaSmid)", cudaHostGetDevicePointer(&dCtaSmid, (void*)hCtaSmid, 0))) {
      return 1;
    }
    __atomic_store_n(hStopFlag, 0, __ATOMIC_RELEASE);
    for (int i = 0; i < stressCtas; ++i) __atomic_store_n(&hCtaSmid[i], -1, __ATOMIC_RELEASE);

    mma_probe::stressLoadK<<<stressCtas, 256, 0, stressStream>>>(
        dStressBuf, kStressElems, stressMode == 2 ? 1 : 0, dStop, dCtaSmid, dWarpExit);
    if (!checkSetup("stressLoadK launch", cudaGetLastError())) {
      return 1;
    }

    auto snapshotSms = [&](uint32_t* maskOut, int& startedOut, int& distinctOut) {
      std::memset(maskOut, 0, mma_probe::kSmMaskWords * sizeof(uint32_t));
      startedOut = 0;
      for (int i = 0; i < stressCtas; ++i) {
        const int sm = __atomic_load_n(&hCtaSmid[i], __ATOMIC_ACQUIRE);
        if (sm >= 0) {
          ++startedOut;
          if ((sm >> 5) < mma_probe::kSmMaskWords) maskOut[sm >> 5] |= (1u << (sm & 31));
        }
      }
      distinctOut = mma_probe::popcountSmMask(maskOut);
    };

    auto wt0 = std::chrono::steady_clock::now();
    for (;;) {
      snapshotSms(startSmMask, startedBefore, distinctSmsBefore);
      if (startedBefore == stressCtas && distinctSmsBefore == prop.multiProcessorCount) break;
      if (std::chrono::duration<double>(std::chrono::steady_clock::now() - wt0).count() > 2.0) {
        stressStartTimedOut = true;
        break;
      }
    }
    printf("  stress_sync  : started=%d/%d  distinct_sms=%d/%d%s\n",
           startedBefore, stressCtas, distinctSmsBefore, prop.multiProcessorCount,
           stressStartTimedOut ? " (START_TIMEOUT)" : "");
  }

  const uint32_t* activeSmSnapshot = (stressMode != 0) ? startSmMask : nullptr;

  printf("\n=== 2. Measured Hardware Throughput Ratios (Raw Observations) ===\n");
  auto s1 = mma_probe::runProbe(
      "hmma_f32_vs_f16",
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32",
      "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16",
      mma_probe::probeHmmaF32vsF16K, 80, cc, dOut, hOut, dSink, hSink, activeSmSnapshot, probeStream, repeats, iters, verbose);

  auto s2 = mma_probe::runProbe(
      "fp8_f32_vs_f16",
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32",
      "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16",
      mma_probe::probeFp8F32vsF16K, 89, cc, dOut, hOut, dSink, hSink, activeSmSnapshot, probeStream, repeats, iters, verbose);

  auto s3 = mma_probe::runProbe(
      "fp8_vs_mxfp8_unity",
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32",
      "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0",
      mma_probe::probeFp8vsMxFp8K, 120, cc, dOut, hOut, dSink, hSink, activeSmSnapshot, probeStream, repeats, iters, verbose);

  // Enforce strict pre-timing + post-timing overlap validity, stress stream completion,
  // and per-warp exit-reason (every warp must exit via host STOP, zero CAP/UNKNOWN) BEFORE publishing verdicts.
  if (stressMode != 0) {
    uint32_t endSmMask[mma_probe::kSmMaskWords] = {};
    int startedAfter = 0;
    for (int i = 0; i < stressCtas; ++i) {
      const int sm = __atomic_load_n(&hCtaSmid[i], __ATOMIC_ACQUIRE);
      if (sm >= 0) {
        ++startedAfter;
        if ((sm >> 5) < mma_probe::kSmMaskWords) endSmMask[sm >> 5] |= (1u << (sm & 31));
      }
    }
    const int distinctSmsAfter = mma_probe::popcountSmMask(endSmMask);

    __atomic_store_n(hStopFlag, 1, __ATOMIC_RELEASE);
    const cudaError_t stressErr = cudaStreamSynchronize(stressStream);
    bool stressSyncOk = (stressErr == cudaSuccess);
    if (!stressSyncOk) (void)cudaGetLastError();

    int warpStop = 0, warpCap = 0, warpUnknown = 0;
    std::vector<int> hWarpExit((size_t)totalStressWarps, mma_probe::kWarpExitUnknown);
    if (stressSyncOk) {
      const cudaError_t cpyErr = cudaMemcpy(
          hWarpExit.data(), dWarpExit, (size_t)totalStressWarps * sizeof(int), cudaMemcpyDeviceToHost);
      if (cpyErr != cudaSuccess) {
        (void)cudaGetLastError();
        stressSyncOk = false;
        warpUnknown = totalStressWarps;
      } else {
        for (int v : hWarpExit) {
          if (v == mma_probe::kWarpExitStop) ++warpStop;
          else if (v == mma_probe::kWarpExitCap) ++warpCap;
          else ++warpUnknown;
        }
      }
    } else {
      warpUnknown = totalStressWarps;
    }

    const bool allWarpsStopped = (warpStop == totalStressWarps && warpCap == 0 && warpUnknown == 0);
    const bool overlapOk = !stressStartTimedOut &&
                           startedBefore == stressCtas &&
                           distinctSmsBefore == prop.multiProcessorCount &&
                           allWarpsStopped &&
                           stressSyncOk;
    auto enforceOverlap = [&](mma_probe::Summary& s) {
      if (s.verdict == mma_probe::Verdict::kUnsupported) return;
      if (!stressSyncOk) {
        s.verdict = mma_probe::Verdict::kInconclusive;
        s.reason = "stress synchronization or exit readback failed";
      } else if (!allWarpsStopped) {
        s.verdict = mma_probe::Verdict::kInconclusive;
        s.reason = "one or more stress warps hit loop cap or did not record STOP";
      } else if (!overlapOk || s.onStressedSmHits != s.repeats) {
        s.verdict = mma_probe::Verdict::kInconclusive;
        s.reason = "incomplete full-interval stress overlap (pre-timing coverage unverified)";
      }
    };
    enforceOverlap(s1);
    enforceOverlap(s2);
    enforceOverlap(s3);
    mma_probe::printSummary(s1, true);
    mma_probe::printSummary(s2, true);
    mma_probe::printSummary(s3, true);
    printf("  stress_after : before=%d/%d (sms=%d/%d)  after=%d/%d (sms=%d/%d)  warp_exit=STOP:%d/%d,CAP:%d,UNK:%d  sync=%s  overlap=%s\n",
           startedBefore, stressCtas, distinctSmsBefore, prop.multiProcessorCount,
           startedAfter, stressCtas, distinctSmsAfter, prop.multiProcessorCount,
           warpStop, totalStressWarps, warpCap, warpUnknown,
           stressSyncOk ? "OK" : "ERROR",
           overlapOk ? "COMPLETE" : "INCOMPLETE");
  } else {
    mma_probe::printSummary(s1, false);
    mma_probe::printSummary(s2, false);
    mma_probe::printSummary(s3, false);
  }

  printf("\n=== 3. Policy Separation Note ===\n");
  printf("  Measured ratios report hardware instruction throughput only; they do not enable\n");
  printf("  or widen model/precision dispatch policy without independent parity and timing.\n");

  cleanupAll();
  return 0;
}
