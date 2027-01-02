// CUBEANS2, #2285. Rank input channels across the rows of this
// projection. The histogram cutoff approximates top-k. Its energy
// budget applies to the quantized histogram, not the final output.
#pragma once
#ifndef LF_ESMC_DAC
#define LF_ESMC_DAC 0
#endif

#if LF_ESMC_DAC
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace esmc_dac {
struct Config {
  float fc2 = 0, qkv = 0, ao = 0, eps = 0;
  int upto = -1, layer = -1;
  size_t calls = 0, declined = 0, kept = 0, total = 0;
  bool enabled() const { return fc2 > 0 || qkv > 0 || ao > 0 || eps > 0; }
};

inline Config& config() {
  static LF_TLS Config cfg;
  return cfg;
}

// Both front ends use the same ranges. Validate the value after narrowing too.
inline bool option(const char* arg) {
  Config& cfg = config();
  char* end = nullptr;
  if (!std::strncmp(arg, "--dac-upto=", 11)) {
    long last = std::strtol(arg + 11, &end, 10);
    if (end == arg + 11 || *end || last < 0 || last > 127) return false;
    cfg.upto = (int)last;
    return true;
  }
  float* field = nullptr;
  if (!std::strncmp(arg, "--dac-fc2=", 10)) field = &cfg.fc2;
  else if (!std::strncmp(arg, "--dac-qkv=", 10)) field = &cfg.qkv;
  else if (!std::strncmp(arg, "--dac-ao=", 9)) field = &cfg.ao;
  else if (!std::strncmp(arg, "--dac-eps=", 10)) field = &cfg.eps;
  else return false;
  double v = std::strtod(std::strchr(arg, '=') + 1, &end);
  if (*end || !(v > 0.0 && (field == &cfg.eps ? v <= 0.1 : v < 0.75))) return false;
  float f = (float)v;
  if (!(f > 0.f && f < 0.75f)) return false;
  *field = f;
  return true;
}

inline const char* check(bool half, bool asvd, bool graph) {
  const Config& c = config();
  if (!c.enabled()) return c.upto < 0 ? nullptr : "--dac-upto needs a DAC projection";
  if (!half) return "--dac-* requires the fast half ESM-C tower (use --no-fp8 on FP8 cards)";
  if (asvd) return "--dac-* cannot be combined with --asvd";
  if (c.fc2 && c.eps) return "choose either --dac-fc2 or --dac-eps for fc2";
  if (graph && c.eps) return "--dac-eps reads the selected width on the host and cannot use --graph";
  return nullptr;
}

// Count host dispatches, not graph replays. Keep fallback visible even if
// no proposed GEMM ran. Do not retain the last layer for the next job.
struct DispatchReport {
  Config& c = config();
  size_t calls = c.calls, declined = c.declined, kept = c.kept, total = c.total;
  ~DispatchReport() {
    if (c.enabled())
      std::fprintf(stderr, "esmc_dac: host dispatches %zu, declined %zu, kept %zu/%zu input columns in compact calls\n",
                   c.calls - calls, c.declined - declined, c.kept - kept, c.total - total);
    c.layer = -1;
  }
};

// Sum input energy, ranking every non-finite column above the finite bins.
__global__ void dacColEnergyK(const __half* __restrict__ X, float* __restrict__ energy, int N, int I)
#if LF_OWN(0)
{
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  const int c = blockIdx.x * 32 + lane;
  float acc = 0.f;
  bool bad = false;
  if (c < I) {
    for (int r = wid; r < N; r += 4) {
      const float v = __half2float(__ldg(X + (size_t)r * I + c));
      if (!isfinite(v)) bad = true;
      else acc += v * v;
    }
  }
  __shared__ float sAcc[4][32];
  __shared__ unsigned char sBad[4][32];
  sAcc[wid][lane] = acc;
  sBad[wid][lane] = bad ? 1u : 0u;
  __syncthreads();
  if (wid == 0 && c < I) {
    const float s = (sAcc[0][lane] + sAcc[1][lane]) + (sAcc[2][lane] + sAcc[3][lane]);
    const unsigned char b = sBad[0][lane] | sBad[1][lane] | sBad[2][lane] | sBad[3][lane];
    energy[c] = b ? INFINITY : s;
  }
}
#else
;
#endif

// Fixed-width or energy-adaptive channel selector (1 CTA of 256 threads).
// Outputs K_eff (rounded up to multiple of 64; 0 means "keep full matrix, skip gather!").
__global__ void dacSelectColsK(const float* __restrict__ energy,
                               int* __restrict__ idxOut,
                               int* __restrict__ kEffOut,
                               int I, int kTarget, float eps)
#if LF_OWN(0)
{
  // Bins 0..255 hold finite log1pf(energy); bin 256 is reserved exclusively for non-finite (NaN/Inf)
  // columns so they are first in compaction.
  __shared__ unsigned int hist[257];
  __shared__ float sMax;
  // eps mode sums energy per bin as 32-bit fixed point in 64-bit integers: integer atomics are exact
  // in any order, so the threshold never depends on which warp's atomicAdd landed first.
  __shared__ unsigned long long binQ[257];
  __shared__ int sThr, sKeff, sRem, sWCnt[8];
  const int tid = threadIdx.x;
  if (tid < 256) { hist[tid] = 0u; binQ[tid] = 0ull; }
  if (tid == 0) { hist[256] = 0u; binQ[256] = 0ull; }
  __syncthreads();

  float mx = 0.f;
  for (int i = tid; i < I; i += 256) {
    const float e = energy[i];
    if (isfinite(e)) mx = fmaxf(mx, e);
  }
  #pragma unroll
  for (int m = 16; m > 0; m >>= 1) {
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, m));
  }
  __shared__ float sWMax[8];
  const int wid = tid >> 5, lane = tid & 31;
  if (lane == 0) sWMax[wid] = mx;
  __syncthreads();
  if (tid == 0) {
    float gm = 0.f;
    for (int w = 0; w < 8; ++w) gm = fmaxf(gm, sWMax[w]);
    sMax = gm;
  }
  __syncthreads();
  if (sMax <= 0.f && kTarget <= 0) {
    if (tid == 0) *kEffOut = 0;
    return;
  }
  // Use log1pf consistently for lmax and both bin passes so tiny FP16 energies (e.g. 2^-26)
  // never round (1.f + e) -> 1.f and collapse into bin 0!
  const float lmax = log1pf(fmaxf(sMax, 0.f));
  const float inv = (lmax > 0.f) ? (255.f / lmax) : 0.f;
  const float qScale = (sMax > 0.f) ? (4294967296.f / sMax) : 0.f;
  for (int i = tid; i < I; i += 256) {
    const float e = energy[i];
    const int b = !isfinite(e) ? 256 : min(255, max(0, (int)(log1pf(fmaxf(0.f, e)) * inv)));
    atomicAdd(hist + b, 1u);
    if (eps > 0.f && isfinite(e))
      atomicAdd(binQ + b, (unsigned long long)fminf(fmaxf(0.f, e) * qScale, 4294967296.f));
  }
  __syncthreads();

  if (tid == 0) {
    int tb = 256, kCap = kTarget, takenAbove = 0;
    if (eps > 0.f) {
      unsigned long long totQ = 0ull;
      for (int b = 256; b >= 0; --b) totQ += binQ[b];
      if (totQ == 0ull) {
        tb = 257;
        kCap = 0;
      } else {
        // Floor the discard budget in FP64 round-down so quantized retention never falls below (1-eps).
        const unsigned long long discard = (unsigned long long)__dmul_rd((double)eps, (double)totQ);
        const unsigned long long need = (discard >= totQ) ? 0ull : (totQ - discard);
        unsigned long long acc = 0ull;
        int taken = 0;
        for (int b = 256; b >= 0; --b) {
          acc += binQ[b];
          taken += (int)hist[b];
          tb = b;
          if (acc >= need) break;
        }
        int kRound = ((taken + 63) / 64) * 64;
        if (kRound >= (I * 3) / 4 || kRound <= 0) { tb = 257; kCap = 0; }
        else {
          kCap = kRound;
          for (int b = 256; b > tb; --b) takenAbove += (int)hist[b];
        }
      }
    } else {
      int taken = 0;
      for (int b = 256; b >= 0; --b) {
        if (taken + (int)hist[b] > kTarget) break;
        taken += (int)hist[b];
        tb = b;
      }
      if (taken < kTarget && tb > 0) --tb;
      takenAbove = 0;
      for (int b = 256; b > tb; --b) takenAbove += (int)hist[b];
    }
    sThr = tb;
    sKeff = kCap;
    sRem = max(0, kCap - takenAbove);
    *kEffOut = kCap;
  }
  __syncthreads();
  const int tb = sThr;
  const int kEff = sKeff;
  const int remQuota = sRem;
  if (kEff <= 0) return;

  // Take higher bins first, then fill the remaining quota in index order
  // from the boundary bin. Round up adaptive widths with zero columns.
  int base = 0;
  for (int i0 = 0; i0 < I; i0 += 256) {
    const int i = i0 + tid;
    bool sel = false;
    if (i < I) {
      const float e = energy[i];
      const int b = !isfinite(e) ? 256 : min(255, max(0, (int)(log1pf(fmaxf(0.f, e)) * inv)));
      sel = (b > tb);
    }
    const unsigned mask = __ballot_sync(0xffffffffu, sel);
    if (lane == 0) sWCnt[wid] = __popc(mask);
    __syncthreads();
    int wOff = base;
    for (int w = 0; w < wid; ++w) wOff += sWCnt[w];
    int stepTotal = 0;
    for (int w = 0; w < 8; ++w) stepTotal += sWCnt[w];
    if (sel) {
      const int rank = __popc(mask & ((1u << lane) - 1u));
      const int slot = wOff + rank;
      if (slot < kEff) idxOut[slot] = i;
    }
    base += stepTotal;
    __syncthreads();
  }
  int bndTaken = 0;
  for (int i0 = 0; i0 < I; i0 += 256) {
    if (bndTaken >= remQuota) break;
    const int i = i0 + tid;
    bool sel = false;
    if (i < I) {
      const float e = energy[i];
      const int b = !isfinite(e) ? 256 : min(255, max(0, (int)(log1pf(fmaxf(0.f, e)) * inv)));
      sel = (b == tb);
    }
    const unsigned mask = __ballot_sync(0xffffffffu, sel);
    if (lane == 0) sWCnt[wid] = __popc(mask);
    __syncthreads();
    int wOff = bndTaken;
    for (int w = 0; w < wid; ++w) wOff += sWCnt[w];
    int stepTotal = 0;
    for (int w = 0; w < 8; ++w) stepTotal += sWCnt[w];
    if (sel) {
      const int rank = __popc(mask & ((1u << lane) - 1u));
      const int localSlot = wOff + rank;
      const int slot = base + localSlot;
      if (localSlot < remQuota && slot < kEff) idxOut[slot] = i;
    }
    bndTaken += stepTotal;
    __syncthreads();
  }
  const int filled = min(kEff, base + min(bndTaken, remQuota));
  for (int p = filled + tid; p < kEff; p += 256) idxOut[p] = -1;
}
#else
;
#endif

// Gather K columns from row-major X[N, I] -> Xp[N, K] (idx == -1 writes 0).
__global__ void dacGatherColsK(const __half* __restrict__ X,
                               const int* __restrict__ idx,
                               __half* __restrict__ Xp,
                               int N, int I, int K)
#if LF_OWN(0)
{
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  const int r = blockIdx.y;
  if (k >= K || r >= N) return;
  const int src = idx[k];
  Xp[(size_t)r * K + k] = (src >= 0) ? __ldg(X + (size_t)r * I + src) : __float2half(0.f);
}
#else
;
#endif

// Expand ONLY the K selected rows of row-major INT8 matrix codes[I, O] (scales32[rowBlocks, O],
// group size g) -> Wp[K, O] FP16.
__global__ void dacExpandSelectedRowsInt8K(const signed char* __restrict__ codes,
                                           const float* __restrict__ scales32,
                                           const int* __restrict__ idx,
                                           __half* __restrict__ Wp,
                                           int K, int O, int g)
#if LF_OWN(0)
{
  const int k = blockIdx.y;
  if (k >= K) return;
  const int src = idx[k];
  const int o0 = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
  if (o0 >= O) return;
  if (src < 0) {
    *reinterpret_cast<uint2*>(Wp + (size_t)k * O + o0) = make_uint2(0, 0);
    return;
  }
  const int blk = src / g;
  const char4 q4 = __ldg(reinterpret_cast<const char4*>(codes + (size_t)src * O + o0));
  const float4 s4 = __ldg(reinterpret_cast<const float4*>(scales32 + (size_t)blk * O + o0));
  __half2 h01 = __floats2half2_rn((float)q4.x * s4.x, (float)q4.y * s4.y);
  __half2 h23 = __floats2half2_rn((float)q4.z * s4.z, (float)q4.w * s4.w);
  uint2 packed;
  memcpy(&packed.x, &h01, 4);
  memcpy(&packed.y, &h23, 4);
  *reinterpret_cast<uint2*>(Wp + (size_t)k * O + o0) = packed;
}
#else
;
#endif

// Fallback gather for resident FP16 weights W[I, O] -> Wp[K, O].
__global__ void dacGatherRowsF16K(const __half* __restrict__ W,
                                  const int* __restrict__ idx,
                                  __half* __restrict__ Wp,
                                  int K, int O)
#if LF_OWN(0)
{
  const int k = blockIdx.y;
  if (k >= K) return;
  const int src = idx[k];
  const int o8 = (blockIdx.x * blockDim.x + threadIdx.x);
  const int O8 = O >> 3;
  if (o8 >= O8) return;
  *reinterpret_cast<int4*>(Wp + (size_t)k * O + o8 * 8) =
      (src >= 0) ? __ldg(reinterpret_cast<const int4*>(W + (size_t)src * O + o8 * 8)) : make_int4(0, 0, 0, 0);
}
#else
;
#endif

}  // namespace esmc_dac
#endif
