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
//   3) fp8_vs_mxfp8    (sm_120a / sm_121a):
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
constexpr int kDefaultIters = 64;      // 64 * 4 = 256 MMAs/warp/phase (2048 MMAs/CTA/phase)
constexpr int kDefaultRepeats = 7;     // 7 symmetric A-B-B-A repeats

enum class Verdict {
  kFullRate,       // ratio in [0.80, 1.25], low spread
  kHalfRate,       // ratio in [1.65, 2.40], low spread
  kInconclusive,   // deadband, excessive spread, or invalid cycles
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

  uint32_t h0[kChains] = {}, h1[kChains] = {};
  float f0[kChains] = {}, f1[kChains] = {}, f2[kChains] = {}, f3[kChains] = {};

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

  uint32_t acc = 0;
#pragma unroll
  for (int c = 0; c < kChains; ++c) {
    acc ^= h0[c] ^ h1[c] ^ __float_as_uint(f0[c] + f1[c] + f2[c] + f3[c]);
  }
  sink[tid] = acc;
  if (tid == 0) {
    out->fastCyclesA1 = a1c;
    out->slowCyclesB1 = b1c;
    out->slowCyclesB2 = b2c;
    out->fastCyclesA2 = a2c;
    out->mmasPerWarp = (uint32_t)(iters * kChains);
    out->supported = 1u;
  }
#else
  (void)sink; (void)iters; (void)seed;
  if (threadIdx.x == 0) {
    out->fastCyclesA1 = out->slowCyclesB1 = out->slowCyclesB2 = out->fastCyclesA2 = 0;
    out->mmasPerWarp = 0;
    out->supported = 0u;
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

  uint32_t h0[kChains] = {}, h1[kChains] = {};
  float f0[kChains] = {}, f1[kChains] = {}, f2[kChains] = {}, f3[kChains] = {};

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

  uint32_t acc = 0;
#pragma unroll
  for (int c = 0; c < kChains; ++c) {
    acc ^= h0[c] ^ h1[c] ^ __float_as_uint(f0[c] + f1[c] + f2[c] + f3[c]);
  }
  sink[tid] = acc;
  if (tid == 0) {
    out->fastCyclesA1 = a1c;
    out->slowCyclesB1 = b1c;
    out->slowCyclesB2 = b2c;
    out->fastCyclesA2 = a2c;
    out->mmasPerWarp = (uint32_t)(iters * kChains);
    out->supported = 1u;
  }
#else
  (void)sink; (void)iters; (void)seed;
  if (threadIdx.x == 0) {
    out->fastCyclesA1 = out->slowCyclesB1 = out->slowCyclesB2 = out->fastCyclesA2 = 0;
    out->mmasPerWarp = 0;
    out->supported = 0u;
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

  float m0[kChains] = {}, m1[kChains] = {}, m2[kChains] = {}, m3[kChains] = {};
  float f0[kChains] = {}, f1[kChains] = {}, f2[kChains] = {}, f3[kChains] = {};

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

  uint32_t acc = 0;
#pragma unroll
  for (int c = 0; c < kChains; ++c) {
    acc ^= __float_as_uint(m0[c] + m1[c] + m2[c] + m3[c]) ^
           __float_as_uint(f0[c] + f1[c] + f2[c] + f3[c]);
  }
  sink[tid] = acc;
  if (tid == 0) {
    out->fastCyclesA1 = a1c;
    out->slowCyclesB1 = b1c;
    out->slowCyclesB2 = b2c;
    out->fastCyclesA2 = a2c;
    out->mmasPerWarp = (uint32_t)(iters * kChains);
    out->supported = 1u;
  }
#else
  (void)sink; (void)iters; (void)seed;
  if (threadIdx.x == 0) {
    out->fastCyclesA1 = out->slowCyclesB1 = out->slowCyclesB2 = out->fastCyclesA2 = 0;
    out->mmasPerWarp = 0;
    out->supported = 0u;
  }
#endif
}

// ============================================================================
// Optional concurrent all-SM stress kernels (--stress=mem / --stress=tc)
// Runs 1 CTA/SM (256 threads) across every SM so probe CTAs MUST co-reside on
// an actively loaded SM, proving true overlap via atomic start/finish counters.
// ============================================================================
__global__ void stressLoadK(float* buf, size_t n, int tcMode,
                            volatile int* stopFlag, int* startedCount, int* finishedCount) {
  if (threadIdx.x == 0) atomicAdd(startedCount, 1);
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  float a = 1.0001f + (float)(idx & 31) * 1e-4f;
  float b = 0.9997f;
  uint32_t d0 = 0, d1 = 0;
  const uint32_t ma = 0x2C002C00u | (uint32_t)(idx & 3u);
  const uint32_t mb = 0x28002800u;
  int l = 0;
  while (l < 500000) {
    if ((l & 15) == 0 && *stopFlag) break;
    if (tcMode) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#pragma unroll 8
      for (int k = 0; k < 32; ++k) mmaHmmaF16(d0, d1, ma, ma, mb, mb, ma, mb);
#else
#pragma unroll 8
      for (int k = 0; k < 64; ++k) a = fmaf(a, b, 0.0001f);
#endif
    } else {
      size_t p = (idx + (size_t)l * 4099u) % n;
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
  if ((a == -123456.0f) || (d0 == 0xDEAD1234u && d1 == 0xBEEF5678u)) buf[0] = a;
  __syncthreads();
  if (threadIdx.x == 0) atomicAdd(finishedCount, 1);
}

// ============================================================================
// Pure host classifier with explicit INCONCLUSIVE state & unit self-test
// ============================================================================
struct Classification {
  Verdict verdict;
  const char* reason;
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

static Classification classifySamples(const std::vector<double>& ratios,
                                      const std::vector<double>& fastCycPerMma,
                                      const std::vector<double>& slowCycPerMma) {
  Classification c{Verdict::kInconclusive, "no samples", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  if (ratios.empty() || ratios.size() != fastCycPerMma.size() || ratios.size() != slowCycPerMma.size()) {
    return c;
  }
  for (size_t i = 0; i < ratios.size(); ++i) {
    if (!std::isfinite(ratios[i]) || ratios[i] <= 0.0 ||
        !std::isfinite(fastCycPerMma[i]) || fastCycPerMma[i] < 0.5 ||
        !std::isfinite(slowCycPerMma[i]) || slowCycPerMma[i] < 0.5) {
      c.reason = "invalid or near-zero cycle count";
      return c;
    }
  }
  c.ratioMed = medianOf(ratios);
  c.ratioP25 = percentileOf(ratios, 0.25);
  c.ratioP75 = percentileOf(ratios, 0.75);
  c.ratioMin = *std::min_element(ratios.begin(), ratios.end());
  c.ratioMax = *std::max_element(ratios.begin(), ratios.end());
  c.relSpread = (c.ratioMed > 0.0) ? ((c.ratioMax - c.ratioMin) / c.ratioMed) : 1e9;

  // Reject noisy runs before looking at the band.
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
  auto expect = [&](const char* label, Verdict want,
                    std::vector<double> r, std::vector<double> f, std::vector<double> s) {
    auto got = classifySamples(r, f, s);
    const bool ok = got.verdict == want;
    printf("SELF_TEST %-28s  got=%-16s  want=%-16s  (%s)  %s\n",
           label, verdictStr(got.verdict), verdictStr(want), got.reason, ok ? "PASS" : "FAIL");
    if (!ok) fails++;
  };
  expect("clean_full_rate",      Verdict::kFullRate,     {1.00, 1.01, 0.99, 1.00, 1.02}, {16,16,16,16,16}, {16,16,16,16,16});
  expect("clean_half_rate",      Verdict::kHalfRate,     {1.98, 2.00, 2.01, 1.99, 2.00}, {16,16,16,16,16}, {32,32,32,32,32});
  expect("deadband_1p45x",       Verdict::kInconclusive, {1.44, 1.45, 1.46, 1.45, 1.45}, {16,16,16,16,16}, {23,23,23,23,23});
  expect("high_spread_noisy",    Verdict::kInconclusive, {1.00, 1.22, 0.98, 1.01, 1.02}, {16,16,16,16,16}, {16,20,16,16,16});
  expect("out_of_range_3p5x",    Verdict::kInconclusive, {3.50, 3.51, 3.49, 3.50, 3.50}, {16,16,16,16,16}, {56,56,56,56,56});
  expect("zero_cycles_stub",     Verdict::kInconclusive, {1.00, 1.00, 1.00},             {0.0, 0.0, 0.0},  {0.0, 0.0, 0.0});
  return fails == 0 ? 0 : 1;
}

template <class KernelFn>
static Summary runProbe(const char* name, const char* slowInstr, const char* fastInstr,
                        KernelFn fn, int minCc, int activeCc,
                        PhaseResult* dOut, PhaseResult* hOut, uint32_t* dSink, cudaStream_t stream,
                        int repeats, int iters, bool verbose) {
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

  std::vector<double> ratios, fastCyc, slowCyc, warmUs;
  *hOut = PhaseResult{};

  // Measure first-call wall overhead (includes lazy kernel load/init if any) separately from warm repeats.
  for (int r = 0; r <= repeats; ++r) {
    auto t0 = std::chrono::steady_clock::now();
    fn<<<1, kThreads, 0, stream>>>(dOut, dSink, iters, (uint32_t)(0x9E3779B9u + r));
    cudaError_t err = cudaMemcpyAsync(hOut, dOut, sizeof(PhaseResult), cudaMemcpyDeviceToHost, stream);
    if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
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
      continue;
    }
    warmUs.push_back(us);
    // Average the symmetric pair: fast = (A1 + A2)/2, slow = (B1 + B2)/2.
    // Divide total CTA cycles by (mmasPerWarp * 2 warps/sub-partition) to report cycles per MMA per sub-partition.
    const double fastTot = 0.5 * ((double)hOut->fastCyclesA1 + (double)hOut->fastCyclesA2);
    const double slowTot = 0.5 * ((double)hOut->slowCyclesB1 + (double)hOut->slowCyclesB2);
    const double mmasPerSubp = (double)hOut->mmasPerWarp * (double)(kWarps / 4);  // 2 warps/sub-partition
    const double fCyc = fastTot / mmasPerSubp;
    const double sCyc = slowTot / mmasPerSubp;
    const double ratio = (fastTot > 0.0) ? (slowTot / fastTot) : 0.0;
    fastCyc.push_back(fCyc);
    slowCyc.push_back(sCyc);
    ratios.push_back(ratio);
    if (verbose) {
      printf("    rep %2d: fast=%.2f slow=%.2f cyc/mma/subp  ratio=%.4f  wall=%.1f us\n",
             r, fCyc, sCyc, ratio, us);
    }
  }

  auto cls = classifySamples(ratios, fastCyc, slowCyc);
  s.verdict = cls.verdict;
  s.reason = cls.reason;
  s.ratioMed = cls.ratioMed;
  s.ratioP25 = cls.ratioP25;
  s.ratioP75 = cls.ratioP75;
  s.ratioMin = cls.ratioMin;
  s.ratioMax = cls.ratioMax;
  s.relSpread = cls.relSpread;
  s.fastCycPerMmaMed = medianOf(fastCyc);
  s.slowCycPerMmaMed = medianOf(slowCyc);
  s.warmMedianUs = medianOf(warmUs);
  s.warmMaxUs = *std::max_element(warmUs.begin(), warmUs.end());
  return s;
}

static void printSummary(const Summary& s) {
  printf("Probe: %s\n", s.name);
  printf("  slow instr : %s\n", s.slowInstr);
  printf("  fast instr : %s\n", s.fastInstr);
  printf("  config     : %d threads (%d warps, %d independent chains/warp, %d iters -> %d MMAs/warp/phase, symmetric A-B-B-A x %d)\n",
         kThreads, kWarps, kChains, s.iters, s.iters * kChains, s.repeats);
  printf("  image      : binaryVersion=%d ptxVersion=%d numRegs=%d\n",
         s.binaryVersion, s.ptxVersion, s.numRegs);
  if (s.verdict == Verdict::kUnsupported) {
    printf("  verdict    : %s (%s)\n", verdictStr(s.verdict), s.reason);
    return;
  }
  printf("  cycles/mma : fast=%.2f  slow=%.2f  (per SM sub-partition, 2 warps/subp)\n",
         s.fastCycPerMmaMed, s.slowCycPerMmaMed);
  printf("  ratio      : median=%.4f  iqr=[%.4f, %.4f]  range=[%.4f, %.4f]  rel_spread=%.2f%%\n",
         s.ratioMed, s.ratioP25, s.ratioP75, s.ratioMin, s.ratioMax, s.relSpread * 100.0);
  printf("  overhead   : first_call=%.1f us  warm_median=%.1f us  warm_max=%.1f us\n",
         s.firstCallUs, s.warmMedianUs, s.warmMaxUs);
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
  if (cudaSetDevice(dev) != cudaSuccess) {
    fprintf(stderr, "cudaSetDevice(%d) failed\n", dev);
    return 1;
  }

  cudaDeviceProp prop{};
  cudaGetDeviceProperties(&prop, dev);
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
  cudaStream_t probeStream = nullptr;
  cudaStreamCreateWithFlags(&probeStream, cudaStreamNonBlocking);
  cudaMalloc(&dOut, sizeof(mma_probe::PhaseResult));
  cudaHostAlloc(&hOut, sizeof(mma_probe::PhaseResult), cudaHostAllocDefault);
  cudaMalloc(&dSink, mma_probe::kThreads * sizeof(uint32_t));

  // Optional background 1-CTA/SM stress stream with mapped start/finish counters to prove true co-residency.
  cudaStream_t stressStream = nullptr;
  float* dStressBuf = nullptr;
  volatile int* hStopFlag = nullptr;
  volatile int* hStarted = nullptr;
  volatile int* hFinished = nullptr;
  int stressCtas = prop.multiProcessorCount;
  if (stressMode != 0) {
    // Pre-touch probe kernels once so CUDA module lazy-loading does not serialize behind stressStream.
    cudaFuncAttributes tmpAttr{};
    (void)cudaFuncGetAttributes(&tmpAttr, mma_probe::probeHmmaF32vsF16K);
    (void)cudaFuncGetAttributes(&tmpAttr, mma_probe::probeFp8F32vsF16K);
    (void)cudaFuncGetAttributes(&tmpAttr, mma_probe::probeFp8vsMxFp8K);
    (void)cudaGetLastError();

    constexpr size_t kStressElems = 64u * 1024u * 1024u;  // 256 MiB
    cudaStreamCreateWithFlags(&stressStream, cudaStreamNonBlocking);
    cudaMalloc(&dStressBuf, kStressElems * sizeof(float));
    cudaMemset(dStressBuf, 0, kStressElems * sizeof(float));
    cudaHostAlloc((void**)&hStopFlag, sizeof(int), cudaHostAllocMapped);
    cudaHostAlloc((void**)&hStarted,  sizeof(int), cudaHostAllocMapped);
    cudaHostAlloc((void**)&hFinished, sizeof(int), cudaHostAllocMapped);
    *hStopFlag = 0; *hStarted = 0; *hFinished = 0;
    int *dStop = nullptr, *dStart = nullptr, *dFin = nullptr;
    cudaHostGetDevicePointer(&dStop,  (void*)hStopFlag, 0);
    cudaHostGetDevicePointer(&dStart, (void*)hStarted,  0);
    cudaHostGetDevicePointer(&dFin,   (void*)hFinished, 0);
    mma_probe::stressLoadK<<<stressCtas, 256, 0, stressStream>>>(
        dStressBuf, kStressElems, stressMode == 2 ? 1 : 0, dStop, dStart, dFin);
    auto wt0 = std::chrono::steady_clock::now();
    while (*hStarted < stressCtas) {
      if (std::chrono::duration<double>(std::chrono::steady_clock::now() - wt0).count() > 2.0) break;
    }
    printf("  stress_sync  : started=%d/%d before probes\n", (int)*hStarted, stressCtas);
  }

  printf("\n=== 2. Measured Hardware Throughput Ratios (Raw Observations) ===\n");
  auto s1 = mma_probe::runProbe(
      "hmma_f32_vs_f16",
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32",
      "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16",
      mma_probe::probeHmmaF32vsF16K, 80, cc, dOut, hOut, dSink, probeStream, repeats, iters, verbose);
  mma_probe::printSummary(s1);

  auto s2 = mma_probe::runProbe(
      "fp8_f32_vs_f16",
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32",
      "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16",
      mma_probe::probeFp8F32vsF16K, 89, cc, dOut, hOut, dSink, probeStream, repeats, iters, verbose);
  mma_probe::printSummary(s2);

  auto s3 = mma_probe::runProbe(
      "fp8_vs_mxfp8_unity",
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32",
      "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0",
      mma_probe::probeFp8vsMxFp8K, 120, cc, dOut, hOut, dSink, probeStream, repeats, iters, verbose);
  mma_probe::printSummary(s3);

  if (stressMode != 0) {
    const int finBeforeStop = (int)*hFinished;
    printf("  stress_after : finished_before_stop=%d/%d (still_active=%d/%d)\n",
           finBeforeStop, stressCtas, stressCtas - finBeforeStop, stressCtas);
    *hStopFlag = 1;
    cudaStreamSynchronize(stressStream);
    cudaStreamDestroy(stressStream);
    cudaFree(dStressBuf);
    cudaFreeHost((void*)hStopFlag);
    cudaFreeHost((void*)hStarted);
    cudaFreeHost((void*)hFinished);
  }

  printf("\n=== 3. Policy Separation Note ===\n");
  printf("  Measured ratios report hardware instruction throughput only; they do not enable\n");
  printf("  or widen model/precision dispatch policy without independent parity and timing.\n");

  cudaFree(dOut);
  cudaFreeHost(hOut);
  cudaFree(dSink);
  cudaStreamDestroy(probeStream);
  return 0;
}
