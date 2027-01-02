// crossqk_sm80.cuh - Clean-room TriAttn-CrossQK (arXiv:2512.05916) sm_80/sm_89/sm_120a v4.1.
// Asymmetric biorthogonal QK^T head-dimension compression (D_QK = 16, D_V = 32)
// inside a 32 KiB 4-CTA/SM (sm_80) / 3-CTA/SM (sm_89, sm_120a) 64-key grid attention
// kernel with exact B, exact dense online softmax, exact V, and exact sigmoid gate.
//
// Compile-time switches (default OFF -> identical preprocessed output):
//   LF_TRIATTN_CROSSQK_SM80  : 0 (compiled out), 1 (sm_80 enabled, --approx=2 runtime gated)
//   LF_TRIATTN_CROSSQK_SM89  : 0 (default), 1 (opt-in sm_89 3-CTA/SM support when SM80=1)
//   LF_TRIATTN_CROSSQK_SM120 : 0 (default), 1 (opt-in sm_120/sm_121 3-CTA/SM support when SM80=1)
//
// Runtime env knobs (strictly parsed; invalid values fail closed to OFF):
//   AF3_CROSSQK_MODE  : 0=off, 1=balanced KQ-SVD (default), 2=key-only PCA
//   AF3_CROSSQK_RANK  : 1..16 (default 16)
//   AF3_CROSSQK_EPS   : ridge eps in [1e-8, 1.0] (default 1e-3)
//   AF3_CROSSQK_MIN_N : minimum sequence length in [64, 16384] (default 896)
//   AF3_CROSSQK_SAY   : 0|1 diagnostic stderr logging (default 0)
#pragma once

#ifndef LF_TRIATTN_CROSSQK_SM80
#define LF_TRIATTN_CROSSQK_SM80 0
#endif
#if LF_TRIATTN_CROSSQK_SM80 != 0 && LF_TRIATTN_CROSSQK_SM80 != 1
#error "LF_TRIATTN_CROSSQK_SM80 must be 0 or 1"
#endif
#ifndef LF_TRIATTN_CROSSQK_SM89
#define LF_TRIATTN_CROSSQK_SM89 0
#endif
#if LF_TRIATTN_CROSSQK_SM89 != 0 && LF_TRIATTN_CROSSQK_SM89 != 1
#error "LF_TRIATTN_CROSSQK_SM89 must be 0 or 1"
#endif
#ifndef LF_TRIATTN_CROSSQK_SM120
#define LF_TRIATTN_CROSSQK_SM120 0
#endif
#if LF_TRIATTN_CROSSQK_SM120 != 0 && LF_TRIATTN_CROSSQK_SM120 != 1
#error "LF_TRIATTN_CROSSQK_SM120 must be 0 or 1"
#endif
#ifndef LF_TRIATTN_CROSSQK_S2
#define LF_TRIATTN_CROSSQK_S2 0
#endif
#if LF_TRIATTN_CROSSQK_S2 != 0 && LF_TRIATTN_CROSSQK_S2 != 1
#error "LF_TRIATTN_CROSSQK_S2 must be 0 or 1"
#endif
#if LF_TRIATTN_CROSSQK_S2 && !LF_TRIATTN_CROSSQK_SM80
#error "LF_TRIATTN_CROSSQK_S2 requires LF_TRIATTN_CROSSQK_SM80=1"
#endif

#if LF_TRIATTN_CROSSQK_SM80

#if defined(__CUDA_ARCH__) && \
    (__CUDA_ARCH__ == 800 || \
     (LF_TRIATTN_CROSSQK_SM89 && __CUDA_ARCH__ == 890) || \
     (LF_TRIATTN_CROSSQK_SM120 && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)))
#define CROSSQK_DEV_OK 1
#else
#define CROSSQK_DEV_OK 0
#endif

// sm_89/sm_120a cap at 3 CTAs/SM (32 KiB dyn SMEM); MINB=3 removes 7 prologue/epilogue spills on sm_120a (0 cost).
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)
#define CROSSQK_FLASH_MINB 3
#else
#define CROSSQK_FLASH_MINB 4
#endif

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cerrno>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>

// flash.cuh includes flash90.cuh after flashGrid2RRun.
namespace fl90 { extern LF_TLS bool PV_HACC_OFF, PV_HACC_HOLD, PV_HACC_USED; }

namespace crossqk_sm80 {

namespace detail {

struct Config {
  int mode = 1;       // 0=off, 1=balanced KQ-SVD, 2=key-only PCA
  int rank = 16;      // 1..16
  float eps = 1e-3f;  // [1e-8, 1.0]
  int minN = 896;     // [64, 16384]
  int say = 0;        // 0|1
};

struct LayerState {
  bool inLayer = false;
  bool basisValid = false;
  int n = 0;
  int heads = 0;
  int runHeads = 0;
  int mode = 0;
  int rank = 0;
  float eps = 0.f;
  float scaleLog2e = 0.f;
  const half* atBuf = nullptr;
  const half* btBuf = nullptr;
#if LF_TRIATTN_CROSSQK_S2
  bool packedWideReady = false;
  int packedWideC = 0, packedWideWd = 0, packedWideHeads = 0;
  const half* packedWideWq = nullptr;
  const half* packedWideWk = nullptr;
  const float* packedWideSc = nullptr;
  const float* packedWideOf = nullptr;
  const float* packedWidePair = nullptr;
  bool packedWideTr = false;
#endif
};

inline LF_TLS LayerState LAYER{};

inline bool ccAllowed(int cc) {
  return cc == 80 ||
         (LF_TRIATTN_CROSSQK_SM89 && cc == 89) ||
         (LF_TRIATTN_CROSSQK_SM120 && (cc == 120 || cc == 121));
}

__host__ __device__ __forceinline__ int swzK16(int row, int c16) {
  return c16 ^ ((row >> 2) & 1);
}

__host__ __device__ __forceinline__ int swzK16Off(int row, int c16) {
  return row * 16 + (swzK16(row, c16) << 3);
}

__host__ __device__ __forceinline__ uint64_t gcdU64(uint64_t a, uint64_t b) {
  while (b != 0u) {
    const uint64_t t = a % b;
    a = b;
    b = t;
  }
  return a;
}

constexpr int G_SPLITS = 32;

__host__ __device__ __forceinline__ void circlePair32(int step, int pair, int& p, int& q) {
  const int a = (pair == 0) ? 0 : (((pair - 1 + step) % 31) + 1);
  const int b = (((30 - pair + step) % 31) + 1);
  p = (a < b) ? a : b;
  q = (a < b) ? b : a;
}

__host__ __device__ __forceinline__ uint64_t coprimeStep(uint64_t total, uint64_t maxSamples, uint64_t* outSamples) {
  if (total == 0u || maxSamples == 0u) {
    if (outSamples) *outSamples = 0u;
    return 1u;
  }
  if (total <= maxSamples) {
    if (outSamples) *outSamples = total;
    return 1u;
  }
  if (outSamples) *outSamples = maxSamples;
  uint64_t stride = total / maxSamples;
  if (stride == 0u) stride = 1u;
  while (gcdU64(stride, total) != 1u) ++stride;
  return stride;
}

inline bool parseStrictInt(const char* s, int lo, int hi, int* out) {
  if (!s || !*s) return false;
  if (std::isspace((unsigned char)*s)) return false;
  char* end = nullptr;
  const long v = std::strtol(s, &end, 10);
  if (end == s || *end != '\0') return false;
  if (v < (long)lo || v > (long)hi) return false;
  *out = (int)v;
  return true;
}

inline bool parseStrictFloat(const char* s, float lo, float hi, float* out) {
  if (!s || !*s) return false;
  if (std::isspace((unsigned char)*s)) return false;
  if (std::strchr(s, 'x') || std::strchr(s, 'X')) return false;
  errno = 0;
  char* end = nullptr;
  const double v = std::strtod(s, &end);
  if (errno != 0 || end == s || *end != '\0') return false;
  if (!std::isfinite(v) || v < (double)lo || v > (double)hi) return false;
  *out = (float)v;
  return true;
}

inline Config parseEnv(const char* sMode, const char* sRank, const char* sEps,
                       const char* sMinN, const char* sSay) {
  Config cfg;
  if (sSay && *sSay) {
    int v = 0;
    if (parseStrictInt(sSay, 0, 1, &v)) cfg.say = v;
  }
  if (sMode) {
    int v = 0;
    if (!parseStrictInt(sMode, 0, 2, &v)) {
      if (cfg.say) fprintf(stderr, "[crossqk] invalid AF3_CROSSQK_MODE='%s', disabling\n", sMode);
      cfg.mode = 0;
      return cfg;
    }
    cfg.mode = v;
  }
  if (sRank) {
    int v = 0;
    if (!parseStrictInt(sRank, 1, 16, &v)) {
      if (cfg.say) fprintf(stderr, "[crossqk] invalid AF3_CROSSQK_RANK='%s', disabling\n", sRank);
      cfg.mode = 0;
      return cfg;
    }
    cfg.rank = v;
  }
  if (sEps) {
    float v = 0.f;
    if (!parseStrictFloat(sEps, 1e-8f, 1.0f, &v)) {
      if (cfg.say) fprintf(stderr, "[crossqk] invalid AF3_CROSSQK_EPS='%s', disabling\n", sEps);
      cfg.mode = 0;
      return cfg;
    }
    cfg.eps = v;
  }
  if (sMinN) {
    int v = 0;
    if (!parseStrictInt(sMinN, 64, 16384, &v)) {
      if (cfg.say) fprintf(stderr, "[crossqk] invalid AF3_CROSSQK_MIN_N='%s', disabling\n", sMinN);
      cfg.mode = 0;
      return cfg;
    }
    cfg.minN = v;
  }
  return cfg;
}

inline const Config& getConfig() {
  static const Config cfg = parseEnv(
      std::getenv("AF3_CROSSQK_MODE"),
      std::getenv("AF3_CROSSQK_RANK"),
      std::getenv("AF3_CROSSQK_EPS"),
      std::getenv("AF3_CROSSQK_MIN_N"),
      std::getenv("AF3_CROSSQK_SAY"));
  return cfg;
}

}  // namespace detail

// RAII per-gridAttention scope: computes (AT, BT) once on chunk 0 and reuses across
// all row chunks of the same layer (fixes 9x GramBasisK launches on chunked n > 2048).
struct LayerScope {
  detail::LayerState prev;
  LayerScope() : prev(detail::LAYER) {
    detail::LAYER = detail::LayerState{};
    detail::LAYER.inLayer = true;
  }
  ~LayerScope() noexcept { detail::LAYER = prev; }
};

__device__ __forceinline__ void crossQkCp16u(uint32_t d, const void* s, bool ok) {
#if CROSSQK_DEV_OK
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(s), "r"(ok ? 16 : 0) : "memory");
#else
  (void)d; (void)s; (void)ok;
#endif
}

#if CROSSQK_DEV_OK
// 16-warp (512-thread) 1-warp-per-pair 2-barrier cyclic Jacobi eigh for 32x32 symmetric matrices.
// Uses closed-form circlePair32 (zero sIdx rotation loop, zero barrier #4) and per-sweep early exit.
__device__ __forceinline__ void jacobiEigh32Fast(
    float sA[32][33], float sV[32][33], int tid) {
  for (int idx = tid; idx < 1024; idx += 512) {
    const int r = idx >> 5;
    const int c = idx & 31;
    sV[r][c] = (r == c) ? 1.f : 0.f;
  }
  __syncthreads();

  const int pair = tid >> 5;  // 0..15
  const int lane = tid & 31;  // 0..31
  constexpr int SWEEPS = 8;
  for (int sw = 0; sw < SWEEPS; ++sw) {
    int moved = 0;
    for (int step = 0; step < 31; ++step) {
      int p, q;
      detail::circlePair32(step, pair, p, q);
      const float app = sA[p][p];
      const float aqq = sA[q][q];
      const float apq = sA[p][q];
      float c = 1.f, s = 0.f;
      bool doRot = false;
#if LF_TRIATTN_CROSSQK_S2
      const float tol = 1e-6f * fmaxf(1.f, fabsf(app) + fabsf(aqq));
#else
      const float tol = 1e-12f * fmaxf(1.f, fabsf(app) + fabsf(aqq));
#endif
      if (fabsf(apq) > tol && isfinite(app) && isfinite(aqq) && isfinite(apq)) {
        const float tau = (aqq - app) / (2.f * apq);
        const float denom = fabsf(tau) + sqrtf(1.f + tau * tau);
        const float t = copysignf(1.f / denom, tau);
        c = rsqrtf(1.f + t * t);
        s = t * c;
        doRot = true;
        moved = 1;
      }
      // Left rotation: rows p, q across all 32 columns (reads finish before writes via __syncwarp).
      const float rp = sA[p][lane];
      const float rq = sA[q][lane];
      __syncwarp();
      if (doRot) {
        sA[p][lane] = c * rp - s * rq;
        sA[q][lane] = s * rp + c * rq;
      }
      __syncthreads();
      // Right rotation: cols p, q across all 32 rows (A*J and V*J).
      if (doRot) {
        const float cp = sA[lane][p];
        const float cq = sA[lane][q];
        const float vp = sV[lane][p];
        const float vq = sV[lane][q];
        sA[lane][p] = c * cp - s * cq;
        sA[lane][q] = s * cp + c * cq;
        sV[lane][p] = c * vp - s * vq;
        sV[lane][q] = s * vp + c * vq;
      }
      __syncthreads();
    }
    if (!__syncthreads_or(moved)) break;
  }
}
#endif

// Split-K multi-CTA Gram accumulator (32 splits x runHeads = 128 CTAs on A100).
// Vectorized 16B uint4 loads, 8 chunks of 32 samples per CTA (16 barriers vs v2's 2,048).
// Grid: (G_SPLITS, runHeads), Block: (256).
__global__ void __launch_bounds__(256)
crossQkGramPartialK(const half* __restrict__ qkvg, float* __restrict__ gramP, int* __restrict__ badP,
                    int n, int heads, size_t rowsTotal, size_t rowStride, size_t posStride)
#if LF_OWN(0) && LF_KSHARD_HALF1
{
#if CROSSQK_DEV_OK
  const int g = (int)blockIdx.x;
  const int h = (int)blockIdx.y;
  const int tid = (int)threadIdx.x;
  const int Wd = heads * 32;
  const uint64_t totalPos = (uint64_t)rowsTotal * (uint64_t)n;
  uint64_t ms64 = 0u;
  const uint64_t step = detail::coprimeStep(totalPos, 8192u, &ms64);
  const int ms = (int)ms64;
  const int sStart = g * 256;
  const int sEnd = (sStart + 256 < ms) ? (sStart + 256) : ms;
  float* outBase = gramP + (size_t)(h * detail::G_SPLITS + g) * 2048u;

  if (sStart >= sEnd) {
    for (int idx = tid; idx < 2048; idx += 256) outBase[idx] = 0.f;
    if (tid == 0) badP[h * detail::G_SPLITS + g] = 0;
    return;
  }

  __shared__ float sQ[32][33];
  __shared__ float sK[32][33];
  __shared__ int sBad;
  if (tid == 0) sBad = 0;
  __syncthreads();

  const int isK = tid >> 7;
  const int lt = tid & 127;
  const int sr = lt >> 2;
  const int sc = (lt & 3) * 8;
  const int r0 = tid >> 5;
  const int c0 = tid & 31;
  float aq[4] = {0.f, 0.f, 0.f, 0.f};
  float ak[4] = {0.f, 0.f, 0.f, 0.f};

  for (int base = sStart; base < sEnd; base += 32) {
    const int sIdxSample = base + sr;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (sIdxSample < sEnd) {
      const uint64_t pos = ((uint64_t)sIdxSample * step) % totalPos;
      const size_t row = (size_t)(pos / (uint64_t)n);
      const size_t col = (size_t)(pos - (uint64_t)row * (uint64_t)n);
      const half* p = qkvg + row * rowStride + col * posStride + (size_t)h * 32 + (size_t)(isK ? Wd : 0) + sc;
      v = *reinterpret_cast<const uint4*>(p);
    }
    const half2* h2 = reinterpret_cast<const half2*>(&v);
    float* dst = isK ? sK[sr] : sQ[sr];
    int localBad = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float2 f = __half22float2(h2[k]);
      if (!isfinite(f.x) || !isfinite(f.y)) {
        localBad = 1;
        f = make_float2(0.f, 0.f);
      }
      dst[sc + k * 2] = f.x;
      dst[sc + k * 2 + 1] = f.y;
    }
    if (localBad) atomicOr(&sBad, 1);
    __syncthreads();
    const int cnt = (sEnd - base < 32) ? (sEnd - base) : 32;
    for (int b = 0; b < cnt; ++b) {
      const float qc = sQ[b][c0];
      const float kc = sK[b][c0];
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        const int r = r0 + m * 8;
        aq[m] += sQ[b][r] * qc;
        ak[m] += sK[b][r] * kc;
      }
    }
    __syncthreads();
  }

  int epBad = 0;
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    const int r = r0 + m * 8;
    const size_t off = (size_t)r * 32u + (size_t)c0;
    outBase[off] = aq[m];
    outBase[1024u + off] = ak[m];
    if (!isfinite(aq[m]) || !isfinite(ak[m])) epBad = 1;
  }
  if (epBad) atomicOr(&sBad, 1);
  __syncthreads();
  if (tid == 0) badP[h * detail::G_SPLITS + g] = sBad;
#else
  (void)qkvg; (void)gramP; (void)badP; (void)n; (void)heads; (void)rowsTotal; (void)rowStride; (void)posStride;
  __trap();
#endif
}
#else
;
#endif

// Reduces G_SPLITS Gram partials and forms biorthogonal bases AT_h [16][32] (pre-scaled by scale * LOG2E)
// and BT_h [16][32]. Mode 1 uses Cholesky G_{Q,lam} = L L^T + ONE 512t 2-barrier Jacobi eigh on L^T G_K L
// (algebraically identical optimal A B^T and balanced column variances vs symmetric G_Q^{1/2}).
// Grid: (runHeads), Block: (512).
__global__ void __launch_bounds__(512)
crossQkGramBasisK(const float* __restrict__ gramP, const int* __restrict__ badP,
                  half* __restrict__ atOut, half* __restrict__ btOut,
                  int n, size_t rowsTotal, float qScaleLog2e, int mode, int rank, float eps)
#if LF_OWN(0) && LF_KSHARD_HALF1
{
#if CROSSQK_DEV_OK
  const int h = (int)blockIdx.x;
  const int tid = (int)threadIdx.x;
  const uint64_t totalPos = (uint64_t)rowsTotal * (uint64_t)n;
  uint64_t ms64 = 0u;
  (void)detail::coprimeStep(totalPos, 8192u, &ms64);
  const int ms = (int)ms64;

  __shared__ float sGq[32][33];
  __shared__ float sGk[32][33];
  __shared__ float sL[32][33];
  __shared__ float sLi[32][33];
  __shared__ float sV[32][33];
  __shared__ float sD[32];
  __shared__ float sD2[32];
  __shared__ int sIdx[32];
  __shared__ int sBad;

  if (tid < 32) {
    int bAny = badP[h * detail::G_SPLITS + tid];
    for (int off = 16; off > 0; off >>= 1) bAny |= __shfl_xor_sync(~0u, bAny, off);
    if (tid == 0) sBad = (ms <= 0 || rank <= 0 || rank > 16 || bAny != 0) ? 1 : 0;
  }
  __syncthreads();

  auto writeIdentity = [&]() {
    if (tid < 512) {
      const int j = tid >> 5;
      const int c = tid & 31;
      const float av = (j < rank && j == c) ? qScaleLog2e : 0.f;
      const float bv = (j < rank && j == c) ? 1.f : 0.f;
      atOut[(size_t)h * 512 + tid] = __float2half_rn(av);
      btOut[(size_t)h * 512 + tid] = __float2half_rn(bv);
    }
  };

  if (sBad) { writeIdentity(); return; }

  const float invMs = 1.f / (float)ms;
  int redBad = 0;
  for (int idx = tid; idx < 1024; idx += 512) {
    const int r = idx >> 5;
    const int c = idx & 31;
    float sq = 0.f, sk = 0.f;
    for (int g = 0; g < detail::G_SPLITS; ++g) {
      const float* gp = gramP + (size_t)(h * detail::G_SPLITS + g) * 2048u;
      sq += gp[idx];
      sk += gp[1024u + idx];
    }
    sq *= invMs;
    sk *= invMs;
    sGq[r][c] = sq;
    sGk[r][c] = sk;
    if (!isfinite(sq) || !isfinite(sk)) redBad = 1;
  }
  if (redBad) atomicOr(&sBad, 1);
  __syncthreads();

  if (tid < 32) {
    float trQ = sGq[tid][tid];
    float trK = sGk[tid][tid];
    for (int off = 16; off > 0; off >>= 1) {
      trQ += __shfl_xor_sync(~0u, trQ, off);
      trK += __shfl_xor_sync(~0u, trK, off);
    }
    if (tid == 0) {
      sD[0] = trQ;
      if (!isfinite(trQ) || !isfinite(trK) || trQ <= 1e-12f || trK <= 1e-12f) atomicOr(&sBad, 1);
    }
  }
  __syncthreads();
  if (sBad) { writeIdentity(); return; }

  // Symmetrize both Gram matrices using sL/sLi as scratch.
  for (int idx = tid; idx < 1024; idx += 512) {
    const int r = idx >> 5;
    const int c = idx & 31;
    sL[r][c] = 0.5f * (sGq[r][c] + sGq[c][r]);
    sLi[r][c] = 0.5f * (sGk[r][c] + sGk[c][r]);
  }
  __syncthreads();
  for (int idx = tid; idx < 1024; idx += 512) {
    const int r = idx >> 5;
    const int c = idx & 31;
    sGq[r][c] = sL[r][c];
    sGk[r][c] = sLi[r][c];
  }
  __syncthreads();

  if (mode == 2) {
    jacobiEigh32Fast(sGk, sV, tid);
    if (tid == 0) {
      int badEv = 0;
      for (int i = 0; i < 32; ++i) {
        sD[i] = sGk[i][i];
        sIdx[i] = i;
        if (!isfinite(sD[i])) badEv = 1;
      }
      if (badEv) atomicOr(&sBad, 1);
      for (int i = 0; i < 31; ++i) {
        int best = i;
        float bv = sD[sIdx[i]];
        for (int j = i + 1; j < 32; ++j) {
          const float v = sD[sIdx[j]];
          if (v > bv) { bv = v; best = j; }
        }
        const int t = sIdx[i]; sIdx[i] = sIdx[best]; sIdx[best] = t;
      }
    }
    __syncthreads();
    if (sBad) { writeIdentity(); return; }
    if (tid < 512) {
      const int j = tid >> 5;
      const int c = tid & 31;
      float av = 0.f, bv = 0.f;
      if (j < rank) {
        const float w = sV[c][sIdx[j]];
        av = w * qScaleLog2e;
        bv = w;
        if (!isfinite(av) || !isfinite(bv) || fabsf(av) > 60000.f || fabsf(bv) > 60000.f) atomicOr(&sBad, 1);
      }
      atOut[(size_t)h * 512 + tid] = __float2half_rn(av);
      btOut[(size_t)h * 512 + tid] = __float2half_rn(bv);
    }
    __syncthreads();
    if (sBad) writeIdentity();
    return;
  }

  // Mode 1: Balanced KQ-SVD via Cholesky G_{Q,lam} = L L^T + single 512t Jacobi eigh on S = L^T G_K L.
  const float trQ = sD[0];
  if (tid < 32) {
    const int i = tid;
    const float lam = fmaxf(eps * trQ / 32.f, 1e-12f);
    for (int j = 0; j < 32; ++j) {
      sL[i][j] = (j <= i) ? (sGq[i][j] + (i == j ? lam : 0.f)) : 0.f;
      sLi[i][j] = (i == j) ? 1.f : 0.f;
    }
    __syncwarp();
    int badChol = 0;
    for (int k = 0; k < 32; ++k) {
      const float d = sL[k][k];
      if (!isfinite(d) || d <= 0.f) {
        badChol = 1;
        break;
      }
      const float invD = rsqrtf(d);
      if (i == k) sL[k][k] = d * invD;
      else if (i > k) sL[i][k] *= invD;
      __syncwarp();
      if (i > k) {
        const float lik = sL[i][k];
        for (int j = k + 1; j <= i; ++j) sL[i][j] -= lik * sL[j][k];
      }
      __syncwarp();
    }
    if (badChol) {
      if (i == 0) atomicOr(&sBad, 1);
    } else {
      int badInv = 0;
      for (int r = i; r < 32; ++r) {
        float sum = (r == i) ? 1.f : 0.f;
        for (int k = i; k < r; ++k) sum -= sL[r][k] * sLi[k][i];
        const float diag = sL[r][r];
        const float v = (!isfinite(diag) || diag <= 0.f) ? 0.f : (sum / diag);
        if (!isfinite(diag) || diag <= 0.f || !isfinite(v)) badInv = 1;
        sLi[r][i] = v;
      }
      if (badInv) atomicOr(&sBad, 1);
    }
  }
  __syncthreads();
  if (sBad) { writeIdentity(); return; }

  // S_chol = L^T * G_K * L -> sGq (via sV and sGk).
  for (int idx = tid; idx < 1024; idx += 512) {
    const int r = idx >> 5;
    const int c = idx & 31;
    float acc = 0.f;
    for (int k = r; k < 32; ++k) acc += sL[k][r] * sGk[k][c];
    sV[r][c] = acc;
  }
  __syncthreads();
  for (int idx = tid; idx < 1024; idx += 512) {
    const int r = idx >> 5;
    const int c = idx & 31;
    float acc = 0.f;
    for (int k = c; k < 32; ++k) acc += sV[r][k] * sL[k][c];
    sGk[r][c] = acc;
  }
  __syncthreads();
  int symBad = 0;
  for (int idx = tid; idx < 1024; idx += 512) {
    const int r = idx >> 5;
    const int c = idx & 31;
    const float sv = 0.5f * (sGk[r][c] + sGk[c][r]);
    sGq[r][c] = sv;
    if (!isfinite(sv)) symBad = 1;
  }
  if (symBad) atomicOr(&sBad, 1);
  __syncthreads();
  if (sBad) { writeIdentity(); return; }

  // Single 512t Jacobi eigh on S_chol -> sV = U, sGq[i][i] = sigma_i^2.
  jacobiEigh32Fast(sGq, sV, tid);
  if (tid == 0) {
    int badEv = 0;
    for (int i = 0; i < 32; ++i) {
      sD[i] = sGq[i][i];
      sIdx[i] = i;
      if (!isfinite(sD[i])) badEv = 1;
    }
    if (badEv) atomicOr(&sBad, 1);
    for (int i = 0; i < 31; ++i) {
      int best = i;
      float bv = sD[sIdx[i]];
      for (int j = i + 1; j < 32; ++j) {
        const float v = sD[sIdx[j]];
        if (v > bv) { bv = v; best = j; }
      }
      const int t = sIdx[i]; sIdx[i] = sIdx[best]; sIdx[best] = t;
    }
    const float sigTop = sqrtf(fmaxf(sGq[sIdx[0]][sIdx[0]], 0.f));
    const float sigFloor = fmaxf(sigTop * 1e-3f, 1e-6f);
    for (int j = 0; j < rank; ++j) {
      const float sig = fmaxf(sqrtf(fmaxf(sGq[sIdx[j]][sIdx[j]], 0.f)), sigFloor);
      const float rt = sqrtf(sig);
      sD[j] = rt;
      sD2[j] = 1.f / rt;
    }
  }
  __syncthreads();
  if (sBad) { writeIdentity(); return; }

  // A = L^{-T} * U_r * diag(sqrt(sigma_r))  (stored transposed [16][32], pre-scaled by qScaleLog2e)
  // B = L      * U_r * diag(1/sqrt(sigma_r)) (stored transposed [16][32])
  if (tid < 512) {
    const int j = tid >> 5;
    const int c = tid & 31;
    float av = 0.f, bv = 0.f;
    if (j < rank) {
      const int col = sIdx[j];
      float sa = 0.f, sb = 0.f;
      for (int k = c; k < 32; ++k) sa += sLi[k][c] * sV[k][col];
      for (int k = 0; k <= c; ++k) sb += sL[c][k] * sV[k][col];
      av = sa * sD[j] * qScaleLog2e;
      bv = sb * sD2[j];
      if (!isfinite(av) || !isfinite(bv) || fabsf(av) > 60000.f || fabsf(bv) > 60000.f) atomicOr(&sBad, 1);
    }
    atOut[(size_t)h * 512 + tid] = __float2half_rn(av);
    btOut[(size_t)h * 512 + tid] = __float2half_rn(bv);
  }
  __syncthreads();
  if (sBad) writeIdentity();
#else
  (void)gramP; (void)badP; (void)atOut; (void)btOut; (void)n; (void)rowsTotal;
  (void)qScaleLog2e; (void)mode; (void)rank; (void)eps;
  __trap();
#endif
}
#else
;
#endif

// Multi-head coalesced projection: K [rowsTotal][n][H_TILE][32] * B_h [32][16] -> k16Out [runHeads][rowsTotal][n][16].
// One CTA processes up to 4 contiguous heads per 64-position tile so 16 adjacent threads issue contiguous 256 B
// streaming reads across K (eliminating cross-head L2/DRAM-row thrashing), reuses BT in registers 4x, and runs
// with only one __syncthreads() in the entire kernel (22 KiB SMEM).
// Grid: ((totalPos + 63) / 64, (runHeads + 3) / 4), Block: (128).
__global__ void __launch_bounds__(128)
crossQkProjKK(const half* __restrict__ qkvg, const half* __restrict__ btIn, half* __restrict__ k16Out,
              int n, int heads, int runHeads, size_t rowsTotal, size_t rowStride, size_t posStride)
#if LF_OWN(0) && LF_KSHARD_HALF1
{
#if CROSSQK_DEV_OK
  const int tid = (int)threadIdx.x;
  const int h0 = (int)blockIdx.y * 4;
  const int hCount = (runHeads - h0 < 4) ? (runHeads - h0) : 4;
  const int Wd = heads * 32;
  const size_t totalPos = rowsTotal * (size_t)n;
  const size_t pBlock = (size_t)blockIdx.x * 64u;

  __shared__ __align__(16) half sK[4][64 * 32];
  __shared__ __align__(16) half sBT[4][16 * 32];
  __shared__ __align__(16) half sOut[4][16 * 16];

  // Load BT_h [16][32] with fa2Kv<32> swizzle for up to 4 heads.
  for (int u = tid; u < hCount * 64; u += 128) {
    const int lh = u >> 6;
    const int t = u & 63;
    const int j = t >> 2;
    const int c = (t & 3) * 8;
    *reinterpret_cast<uint4*>(sBT[lh] + fa2Kv<32>(j, c)) =
        *reinterpret_cast<const uint4*>(btIn + (size_t)(h0 + lh) * 512 + j * 32 + c);
  }

  auto ldCsUint4 = [](const void* p) -> uint4 {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
  };

  // Load K [64][4][32] with 16 adjacent threads reading one 256 B contiguous K slice per position.
  const int kc = (tid & 3) * 8;
  const int klh = (tid >> 2) & 3;
  const int kr0 = tid >> 4;  // 0..7
  if (hCount == 4) {
    size_t pos = pBlock + (size_t)kr0;
    size_t row = pos / (size_t)n;
    size_t col = pos - row * (size_t)n;
#pragma unroll
    for (int rep = 0; rep < 8; ++rep) {
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (pos < totalPos) {
        v = ldCsUint4(qkvg + row * rowStride + col * posStride + (size_t)Wd + (size_t)(h0 + klh) * 32 + kc);
      }
      *reinterpret_cast<uint4*>(sK[klh] + fa2Kv<32>(kr0 + rep * 8, kc)) = v;
      pos += 8;
      if (rep < 7) {
        col += 8;
        while (col >= (size_t)n) { col -= (size_t)n; ++row; }
      }
    }
  } else if (klh < hCount) {
    size_t pos = pBlock + (size_t)kr0;
    size_t row = pos / (size_t)n;
    size_t col = pos - row * (size_t)n;
#pragma unroll
    for (int rep = 0; rep < 8; ++rep) {
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (pos < totalPos) {
        v = ldCsUint4(qkvg + row * rowStride + col * posStride + (size_t)Wd + (size_t)(h0 + klh) * 32 + kc);
      }
      *reinterpret_cast<uint4*>(sK[klh] + fa2Kv<32>(kr0 + rep * 8, kc)) = v;
      pos += 8;
      if (rep < 7) {
        col += 8;
        while (col >= (size_t)n) { col -= (size_t)n; ++row; }
      }
    }
  }
  __syncthreads();

  const int warp = tid >> 5;
  if (warp >= hCount) return;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int tig = lane & 3;
  const int h = h0 + warp;
  const half* myK = sK[warp];
  const half* myBT = sBT[warp];
  half* myOut = sOut[warp];

  uint32_t b0[4], b1[4];
  ldsm4(b0, myBT + fa2Kv<32>(lane & 7, (lane >> 3) * 8));
  ldsm4(b1, myBT + fa2Kv<32>(8 + (lane & 7), (lane >> 3) * 8));
  const int sr = lane >> 1;      // 0..15
  const int sc = (lane & 1) * 8; // 0 or 8
  half* dstHead = k16Out + (size_t)h * (totalPos * 16u);

#pragma unroll
  for (int m = 0; m < 4; ++m) {
    float d0[4] = {0.f, 0.f, 0.f, 0.f};
    float d1[4] = {0.f, 0.f, 0.f, 0.f};
    uint32_t ka[4];
    const int kr = m * 16 + (lane & 15);
    ldsm4(ka, myK + fa2Kv<32>(kr, (lane >> 4) * 8));
    mma16816(d0, ka, b0[0], b0[1]);
    mma16816(d1, ka, b1[0], b1[1]);
    ldsm4(ka, myK + fa2Kv<32>(kr, 16 + (lane >> 4) * 8));
    mma16816(d0, ka, b0[2], b0[3]);
    mma16816(d1, ka, b1[2], b1[3]);

    *reinterpret_cast<half2*>(myOut + g * 16 + tig * 2)           = __floats2half2_rn(d0[0], d0[1]);
    *reinterpret_cast<half2*>(myOut + (g + 8) * 16 + tig * 2)     = __floats2half2_rn(d0[2], d0[3]);
    *reinterpret_cast<half2*>(myOut + g * 16 + 8 + tig * 2)       = __floats2half2_rn(d1[0], d1[1]);
    *reinterpret_cast<half2*>(myOut + (g + 8) * 16 + 8 + tig * 2) = __floats2half2_rn(d1[2], d1[3]);
    __syncwarp();
    const size_t pos = pBlock + (size_t)(m * 16 + sr);
    if (pos < totalPos) {
      *reinterpret_cast<uint4*>(dstHead + pos * 16u + sc) = *reinterpret_cast<const uint4*>(myOut + sr * 16 + sc);
    }
    __syncwarp();
  }
#else
  (void)qkvg; (void)btIn; (void)k16Out; (void)n; (void)heads; (void)runHeads;
  (void)rowsTotal; (void)rowStride; (void)posStride;
  __trap();
#endif
}
#else
;
#endif

#if LF_OWN(0) && LF_KSHARD_HALF1 && CROSSQK_DEV_OK
template <class OT>
__device__ __forceinline__ void flashGrid2R64CrossQk16Impl(
    const half* __restrict__ qkvg, const half* __restrict__ bias,
    const half* __restrict__ atIn, const half* __restrict__ k16In,
    int biasStride, OT* __restrict__ out, int n, int heads, size_t rowsTotal,
    size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
    size_t k16HeadStride, size_t k16RowStride, int sw) {
  constexpr int D_QK = 16, D_V = 32, WARPS = 2, RR = 2, MT = 2, BK = 64, BQ = 64, LDK = 16, LDV = 32, LDB = 64, NTR = 64;
  constexpr size_t K_STAGE_RG = (size_t)BK * LDK * 2;
  constexpr size_t V_STAGE_RG = (size_t)BK * LDV * 2;
  constexpr size_t KV_STAGE_RG = K_STAGE_RG + V_STAGE_RG;
  constexpr size_t KV_STAGE = (size_t)RR * KV_STAGE_RG;
  constexpr size_t B_BYTES = (size_t)BQ * LDB * 2;
  constexpr size_t STAGE = KV_STAGE;
  static_assert(2 * KV_STAGE + B_BYTES == 32768, "2K16V32+1B SMEM is exact 32 KB");
  static_assert((size_t)RR * BQ * D_V * 2 + (size_t)D_QK * D_V * 2 <= STAGE, "Q+AT prologue fits in idle stage");
  static_assert((size_t)RR * BQ * D_V * 2 <= STAGE, "gate buffer fits in idle stage");
  static_assert((size_t)WARPS * RR * (16 * MT) * (D_V + 8) * 2 <= STAGE, "output staging fits in idle stage");

  extern __shared__ __align__(16) unsigned char smem[];
  const int rg = (int)threadIdx.x / NTR, tr = (int)threadIdx.x % NTR;
  const int warp = tr >> 5, lane = (int)threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const size_t perHead = (rowsTotal + RR - 1) / RR;
  unsigned b = blockIdx.y, qt = blockIdx.x;
  if (sw > 0) {
    const unsigned nq = gridDim.x, ph = (unsigned)perHead, L = blockIdx.y * nq + blockIdx.x, phb = ph * nq;
    const unsigned r = L % phb, group = r / ((unsigned)sw * nq), within = r % ((unsigned)sw * nq);
    const unsigned left = ph - group * (unsigned)sw, gsz = left < (unsigned)sw ? left : (unsigned)sw;
    b = (L / phb) * ph + group * (unsigned)sw + within % gsz; qt = within / gsz;
  } else if (sw < 0) {
    const unsigned ph = (unsigned)perHead;
    b = (blockIdx.y % (unsigned)heads) * ph + blockIdx.y / (unsigned)heads; qt = blockIdx.x;
  }
  const int h = (int)(b / (unsigned)perHead);
  size_t rl = (size_t)(b % (unsigned)perHead) * RR + rg;
  const bool live = rl < rowsTotal;
  if (!live) rl = rowsTotal - 1;
  const int Wd = heads * D_V;
  const half* base = qkvg + rl * rowStride + h * D_V;
  const half* k16Base = k16In + (size_t)h * k16HeadStride + rl * k16RowStride;
  const int q0 = (int)qt * BQ;
  const half* biasHead = bias + (size_t)h * n * biasStride;

  const int k16Row0 = tr >> 1, k16C16 = tr & 1;
  const int kvRow0 = tr >> 2, kvCol0 = (tr & 3) * 8;
  const uint32_t smBase = (uint32_t)__cvta_generic_to_shared(smem);
  const uint32_t k16Sm0 = smBase + (uint32_t)(rg * (BK * LDK + BK * LDV) + detail::swzK16Off(k16Row0, k16C16)) * 2u;
  const uint32_t vSm0 = smBase + (uint32_t)(rg * (BK * LDK + BK * LDV) + BK * LDK + fa2Kv<D_V>(kvRow0, kvCol0)) * 2u;
  const int bQi0 = (int)threadIdx.x >> 3, bCol0 = ((int)threadIdx.x & 7) * 8;
  const uint32_t bSm0 = smBase + (uint32_t)(2 * KV_STAGE) + (uint32_t)((bQi0 * 64 + (((bCol0 >> 3) ^ (bQi0 & 7)) << 3)) * 2);

  const half* k16Ptr0 = k16Base + (size_t)k16Row0 * LDK + k16C16 * 8;
  const half* vPtr0 = base + (size_t)kvRow0 * posStride + 2 * Wd + kvCol0;
  const half* bPtr0 = biasHead + (size_t)(q0 + bQi0 < n ? q0 + bQi0 : 0) * biasStride + bCol0;
  const size_t vStep = (size_t)BK * posStride, vStepK = (size_t)16 * posStride, bStepK = (size_t)16 * biasStride;

  auto issueKVFast = [&](int st) {
    const uint32_t stOff = st ? (uint32_t)KV_STAGE : 0u;
    // (row + 32) preserves ((row >> 2) & 1), so swzK16Off advances linearly by 32 * 16.
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      crossQkCp16u(k16Sm0 + stOff + (uint32_t)(k * 32 * LDK * 2), k16Ptr0 + (size_t)k * 32 * LDK, true);
    }
    k16Ptr0 += (size_t)BK * LDK;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      crossQkCp16u(vSm0 + stOff + (uint32_t)(k * 16 * LDV * 2), vPtr0 + (size_t)k * vStepK, true);
    }
    vPtr0 += vStep;
  };
  auto issueKVLast = [&](int j0, int st) {
    const uint32_t stOff = st ? (uint32_t)KV_STAGE : 0u;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const bool ok = j0 + k16Row0 + k * 32 < n;
      crossQkCp16u(k16Sm0 + stOff + (uint32_t)(k * 32 * LDK * 2), ok ? (k16Ptr0 + (size_t)k * 32 * LDK) : k16Base, ok);
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const bool ok = j0 + kvRow0 + k * 16 < n;
      crossQkCp16u(vSm0 + stOff + (uint32_t)(k * 16 * LDV * 2), ok ? (vPtr0 + (size_t)k * vStepK) : base, ok);
    }
  };
  auto issueBFast = [&]() {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const bool ok = (q0 + bQi0 + k * 16) < n;
      crossQkCp16u(bSm0 + (uint32_t)(k * 16 * 64 * 2), ok ? (bPtr0 + (size_t)k * bStepK) : biasHead, ok);
    }
    bPtr0 += BK;
  };
  auto issueBLast = [&](int j0) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const bool ok = ((q0 + bQi0 + k * 16) < n) && (j0 + bCol0 < n);
      crossQkCp16u(bSm0 + (uint32_t)(k * 16 * 64 * 2), ok ? (bPtr0 + (size_t)k * bStepK) : biasHead, ok);
    }
  };
  auto issueGate = [&](int st) {
    const uint32_t gBase = smBase + (st ? (uint32_t)STAGE : 0u) + (uint32_t)(rg * BQ * D_V * 2);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int qr = kvRow0 + k * 16, i = q0 + qr;
      const bool ok = i < n;
      crossQkCp16u(gBase + (uint32_t)((qr * D_V + kvCol0) * 2), ok ? (base + (size_t)i * posStride + 3 * Wd + kvCol0) : base, ok);
    }
    cpCommit();
  };

  const int tiles = (n + BK - 1) / BK;
  if (n >= BK) { issueKVFast(0); issueBFast(); } else { issueKVLast(0, 0); issueBLast(0); }
  cpCommit();

  // Prologue: load Q [RR][64][32] and AT_h [16][32] into idle Stage 1, project Q @ A_h
  // directly into qa[mt][0..3] (mma16816h D->A exact register bijection, zero shfl/SMEM).
  const bool warpLive = q0 + warp * 16 * MT < n;
  uint32_t qa[MT][4];
  {
    half* Qs = (half*)(smem + STAGE) + rg * BQ * D_V;
    half* ATs = (half*)(smem + STAGE) + RR * BQ * D_V;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int qr = kvRow0 + k * 16, i = q0 + qr;
      const uint4 v = (i < n) ? *reinterpret_cast<const uint4*>(base + (size_t)i * posStride + kvCol0) : make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4*>(Qs + fa2Kv<D_V>(qr, kvCol0)) = v;
    }
    if ((int)threadIdx.x < 64) {
      const int j = (int)threadIdx.x >> 2;
      const int c = ((int)threadIdx.x & 3) * 8;
      *reinterpret_cast<uint4*>(ATs + fa2Kv<D_V>(j, c)) =
          *reinterpret_cast<const uint4*>(atIn + (size_t)h * 512 + j * 32 + c);
    }
    __syncthreads();
    uint32_t ab0[4], ab1[4];
    ldsm4(ab0, ATs + fa2Kv<D_V>(lane & 7, (lane >> 3) * 8));
    ldsm4(ab1, ATs + fa2Kv<D_V>(8 + (lane & 7), (lane >> 3) * 8));
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int qr = warp * 16 * MT + mt * 16 + (lane & 15);
      uint32_t qraw[4];
      uint32_t d0[2] = {0u, 0u}, d1[2] = {0u, 0u};
      ldsm4(qraw, Qs + fa2Kv<D_V>(qr, (lane >> 4) * 8));
      mma16816h(d0, qraw, ab0[0], ab0[1]);
      mma16816h(d1, qraw, ab1[0], ab1[1]);
      ldsm4(qraw, Qs + fa2Kv<D_V>(qr, 16 + (lane >> 4) * 8));
      mma16816h(d0, qraw, ab0[2], ab0[3]);
      mma16816h(d1, qraw, ab1[2], ab1[3]);
      qa[mt][0] = d0[0];
      qa[mt][1] = d0[1];
      qa[mt][2] = d1[0];
      qa[mt][3] = d1[1];
    }
  }

  uint32_t o[MT][4][2] = {};
  float lsum0[MT] = {}, lsum2[MT] = {};
  __half2 mxh[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) mxh[mt] = asH2(0xFBFFFBFFu);
  const __half2 h4 = __float2half2_rn(LF_SPEC_RISE16), h8 = __float2half2_rn(8.f);

  auto computeTile = [&](int st, bool isFirst, bool isLast, int j0, bool prefetchNext, bool nextFast) {
    const half* K = (const half*)(smem + st * STAGE) + rg * (BK * LDK + BK * LDV);
    const half* V = K + BK * LDK;
    const half* B = (const half*)(smem + 2 * KV_STAGE);
    uint32_t sh[MT][8][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int brow = warp * 16 * MT + mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
      for (int nt = 0; nt < 8; nt += 2) {
        uint32_t r4[4];
        ldsm4(r4, B + brow * 64 + (((nt + (lane >> 4)) ^ (brow & 7)) << 3));
        sh[mt][nt][0] = r4[0]; sh[mt][nt][1] = r4[1]; sh[mt][nt + 1][0] = r4[2]; sh[mt][nt + 1][1] = r4[3];
      }
    }
    __syncthreads();
    if (prefetchNext) {
      if (nextFast) issueBFast();
      else issueBLast(j0 + BK);
      cpCommit();
    }
    if (!warpLive) return;
    if (isLast) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const int jg = j0 + nt * 8 + tig * 2;
          if (jg >= n) { sh[mt][nt][0] = 0xFC00FC00u; sh[mt][nt][1] = 0xFC00FC00u; }
          else if (jg + 1 >= n) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u; }
        }
    }
    // Compressed D_QK=16 score GEMM: 4 ldsm4 + 16 mma16816h (vs stock 8 ldsm4 + 32 mma16816h).
    uint32_t kb[2][4];
    ldsm4(kb[0], K + detail::swzK16Off(((lane >> 4) * 8) + (lane & 7), (lane >> 3) & 1));
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int cur = t & 1;
      if (t + 1 < 4)
        ldsm4(kb[cur ^ 1], K + detail::swzK16Off((t + 1) * 16 + ((lane >> 4) * 8) + (lane & 7), (lane >> 3) & 1));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        mma16816h(sh[mt][2 * t],     qa[mt], kb[cur][0], kb[cur][1]);
        mma16816h(sh[mt][2 * t + 1], qa[mt], kb[cur][2], kb[cur][3]);
      }
    }
    uint32_t vb[2][4];
    ldsm4t(vb[0], V + fa2Kv<D_V>(((lane >> 3) & 1) * 8 + (lane & 7), (lane >> 4) * 8));

    uint32_t bm[MT], overBits = 0u;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      __half2 x0 = asH2(sh[mt][0][0]), x1 = asH2(sh[mt][0][1]);
#pragma unroll
      for (int nt = 1; nt < 8; ++nt) { x0 = __hmax2(x0, asH2(sh[mt][nt][0])); x1 = __hmax2(x1, asH2(sh[mt][nt][1])); }
      bm[mt] = asU32(__hmax2(asH2(__byte_perm(asU32(x0), asU32(x1), 0x5410u)), asH2(__byte_perm(asU32(x0), asU32(x1), 0x7632u))));
      overBits |= asU32(__hgt2(__hsub2(asH2(bm[mt]), mxh[mt]), h4));
    }
    if (isFirst || __any_sync(~0u, overBits != 0u)) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        uint32_t m = bm[mt];
        m = asU32(__hmax2(asH2(m), asH2(__shfl_xor_sync(~0u, m, 1))));
        m = asU32(__hmax2(asH2(m), asH2(__shfl_xor_sync(~0u, m, 2))));
        const __half2 nm = isFirst ? asH2(m) : __hmax2(mxh[mt], asH2(m));
        if (!isFirst) {
          const uint32_t sc2 = ex2h2(asU32(__hsub2(mxh[mt], nm)));
          const __half2 hc0 = asH2(__byte_perm(sc2, sc2, 0x1010u));
          const __half2 hc1 = asH2(__byte_perm(sc2, sc2, 0x3232u));
#pragma unroll
          for (int et = 0; et < 4; ++et) {
            o[mt][et][0] = asU32(__hmul2(asH2(o[mt][et][0]), hc0));
            o[mt][et][1] = asU32(__hmul2(asH2(o[mt][et][1]), hc1));
          }
          const float2 cf = __half22float2(asH2(sc2));
          lsum0[mt] *= cf.x; lsum2[mt] *= cf.y;
        }
        mxh[mt] = nm;
      }
    }

    uint32_t lshTile[MT][2] = {};
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      uint32_t pa[MT][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const uint32_t nmu = asU32(mxh[mt]);
        const __half2 hm0 = asH2(__byte_perm(nmu, nmu, 0x1010u));
        const __half2 hm1 = asH2(__byte_perm(nmu, nmu, 0x3232u));
        pa[mt][0] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2 * t][0]),     hm0), h8)));
        pa[mt][1] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2 * t][1]),     hm1), h8)));
        pa[mt][2] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2 * t + 1][0]), hm0), h8)));
        pa[mt][3] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2 * t + 1][1]), hm1), h8)));
        mma16816h(lshTile[mt], pa[mt], ONES_H2, ONES_H2);
        mma16816h(o[mt][0], pa[mt], vb[0][0], vb[0][1]);
        mma16816h(o[mt][1], pa[mt], vb[0][2], vb[0][3]);
      }
      ldsm4t(vb[0], V + fa2Kv<D_V>(t * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), (2 + (lane >> 4)) * 8));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        mma16816h(o[mt][2], pa[mt], vb[0][0], vb[0][1]);
        mma16816h(o[mt][3], pa[mt], vb[0][2], vb[0][3]);
      }
      if (t + 1 < 4) ldsm4t(vb[0], V + fa2Kv<D_V>((t + 1) * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), (lane >> 4) * 8));
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      lsum0[mt] += __low2float(asH2(lshTile[mt][0]));
      lsum2[mt] += __low2float(asH2(lshTile[mt][1]));
    }
  };

  for (int tile = 0; tile < tiles - 1; ++tile) {
    const int st = tile & 1;
    const bool nextFast = (tile + 2 < tiles || (tiles * BK == n));
    cpWait<0>(); __syncthreads();
    if (nextFast) issueKVFast(st ^ 1);
    else issueKVLast((tile + 1) * BK, st ^ 1);
    cpCommit();
    computeTile(st, tile == 0, false, tile * BK, true, nextFast);
  }
  {
    const int last = tiles - 1, st = last & 1;
    cpWait<0>(); __syncthreads();
    issueGate(st ^ 1);
    computeTile(st, last == 0, (tiles * BK > n), last * BK, false, false);
  }

  cpWait<0>();
  __syncthreads();
  if (!warpLive || !live) return;
  const half* G = (const half*)(smem + (size_t)(tiles & 1) * STAGE) + (size_t)rg * BQ * D_V;
  half* Ys = (half*)(smem + (size_t)((tiles - 1) & 1) * STAGE) + (size_t)(threadIdx.x >> 5) * (16 * MT) * (D_V + 8);
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const float inv0 = 1.f / lsum0[mt], inv1 = 1.f / lsum2[mt];
    const int r0 = warp * 16 * MT + mt * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 f0 = __half22float2(asH2(o[mt][et][0])), f1 = __half22float2(asH2(o[mt][et][1]));
      const float2 a = __half22float2(*reinterpret_cast<const half2*>(G + r0 * D_V + e));
      const float2 b2 = __half22float2(*reinterpret_cast<const half2*>(G + r1 * D_V + e));
      const float y00 = f0.x * inv0 * sigmH(a.x), y01 = f0.y * inv0 * sigmH(a.y);
      const float y10 = f1.x * inv1 * sigmH(b2.x), y11 = f1.y * inv1 * sigmH(b2.y);
      if constexpr (std::is_same_v<OT, half>) {
        *reinterpret_cast<half2*>(Ys + (mt * 16 + g) * (D_V + 8) + e)     = __floats2half2_rn(y00, y01);
        *reinterpret_cast<half2*>(Ys + (mt * 16 + g + 8) * (D_V + 8) + e) = __floats2half2_rn(y10, y11);
      } else {
        *reinterpret_cast<__nv_bfloat162*>(Ys + (mt * 16 + g) * (D_V + 8) + e)     = __floats2bfloat162_rn(y00, y01);
        *reinterpret_cast<__nv_bfloat162*>(Ys + (mt * 16 + g + 8) * (D_V + 8) + e) = __floats2bfloat162_rn(y10, y11);
      }
    }
  }
  __syncwarp();
#pragma unroll
  for (int r0 = 0; r0 < 16 * MT; r0 += 8) {
    const int r = r0 + (lane >> 2), c = (lane & 3) * 8;
    const int i = q0 + warp * 16 * MT + r;
    if (i < n)
      *reinterpret_cast<uint4*>(out + rl * outRowStride + (size_t)i * outPosStride + h * D_V + c) =
          *reinterpret_cast<const uint4*>(Ys + r * (D_V + 8) + c);
  }
}
#endif

// Non-template wrappers avoid any edits to kshard_forms/*.inc.
__global__ void __launch_bounds__(128, CROSSQK_FLASH_MINB)
flashGrid2R64CrossQk16HalfK(const half* __restrict__ qkvg, const half* __restrict__ bias,
                            const half* __restrict__ atIn, const half* __restrict__ k16In,
                            int biasStride, half* __restrict__ out, int n, int heads, size_t rowsTotal,
                            size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                            size_t k16HeadStride, size_t k16RowStride, int sw)
#if LF_OWN(0) && LF_KSHARD_HALF1
{
#if CROSSQK_DEV_OK
  flashGrid2R64CrossQk16Impl<half>(qkvg, bias, atIn, k16In, biasStride, out, n, heads, rowsTotal,
                                   rowStride, posStride, outRowStride, outPosStride,
                                   k16HeadStride, k16RowStride, sw);
#else
  (void)qkvg; (void)bias; (void)atIn; (void)k16In; (void)biasStride; (void)out; (void)n; (void)heads;
  (void)rowsTotal; (void)rowStride; (void)posStride; (void)outRowStride; (void)outPosStride;
  (void)k16HeadStride; (void)k16RowStride; (void)sw;
  __trap();
#endif
}
#else
;
#endif

__global__ void __launch_bounds__(128, CROSSQK_FLASH_MINB)
flashGrid2R64CrossQk16Bf16K(const half* __restrict__ qkvg, const half* __restrict__ bias,
                            const half* __restrict__ atIn, const half* __restrict__ k16In,
                            int biasStride, __nv_bfloat16* __restrict__ out, int n, int heads, size_t rowsTotal,
                            size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                            size_t k16HeadStride, size_t k16RowStride, int sw)
#if LF_OWN(0) && LF_KSHARD_HALF1
{
#if CROSSQK_DEV_OK
  flashGrid2R64CrossQk16Impl<__nv_bfloat16>(qkvg, bias, atIn, k16In, biasStride, out, n, heads, rowsTotal,
                                            rowStride, posStride, outRowStride, outPosStride,
                                            k16HeadStride, k16RowStride, sw);
#else
  (void)qkvg; (void)bias; (void)atIn; (void)k16In; (void)biasStride; (void)out; (void)n; (void)heads;
  (void)rowsTotal; (void)rowStride; (void)posStride; (void)outRowStride; (void)outPosStride;
  (void)k16HeadStride; (void)k16RowStride; (void)sw;
  __trap();
#endif
}
#else
;
#endif

#if CROSSQK_DEV_OK
__global__ void __launch_bounds__(32) crossQkSm80ProbeK() LF_PROBE
#else
__global__ void crossQkSm80ProbeK() LF_PROBE
#endif

template <class OT>
inline bool ready(int bytes, int cc) {
  static LF_TLS int state = 0;  // 0 unprobed, 1 ready, -1 unavailable
  static LF_TLS int stateCc = -1;
  static LF_TLS int stateDev = -1;
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  if (stateDev == dev && stateCc == cc && state != 0) return state > 0;
  if (capturingNow() || !fitsSmem(bytes)) return false;
  cudaFuncAttributes pa{}, gp{}, ga{}, ka{}, fa{};
  const void* fk = std::is_same_v<OT, half>
      ? (const void*)flashGrid2R64CrossQk16HalfK
      : (const void*)flashGrid2R64CrossQk16Bf16K;
  if (cudaFuncGetAttributes(&pa, (const void*)crossQkSm80ProbeK) != cudaSuccess ||
      cudaFuncGetAttributes(&gp, (const void*)crossQkGramPartialK) != cudaSuccess ||
      cudaFuncGetAttributes(&ga, (const void*)crossQkGramBasisK) != cudaSuccess ||
      cudaFuncGetAttributes(&ka, (const void*)crossQkProjKK) != cudaSuccess ||
      cudaFuncGetAttributes(&fa, fk) != cudaSuccess) {
    (void)cudaGetLastError();
    state = -1;
    stateCc = cc;
    stateDev = dev;
    return false;
  }
  auto verOk = [&](const cudaFuncAttributes& a) -> bool {
    if (cc == 80) return a.ptxVersion == 80 && a.binaryVersion == 80;
    if (cc == 89) return a.ptxVersion >= 89 && a.binaryVersion == 89;
    if (cc == 120 || cc == 121) return a.ptxVersion >= 120 && (a.binaryVersion == 120 || a.binaryVersion == 121);
    return false;
  };
  if (pa.maxThreadsPerBlock != 32 ||
      !verOk(pa) || !verOk(gp) || !verOk(ga) || !verOk(ka) || !verOk(fa)) {
    state = -1;
    stateCc = cc;
    stateDev = dev;
    return false;
  }
  static std::mutex mu;
  std::lock_guard<std::mutex> hold(mu);
  if (cudaFuncGetAttributes(&fa, fk) != cudaSuccess) {
    (void)cudaGetLastError();
    state = -1;
    stateCc = cc;
    stateDev = dev;
    return false;
  }
  if (fa.maxDynamicSharedSizeBytes < bytes) {
    cudaError_t err = std::is_same_v<OT, half>
        ? cudaFuncSetAttribute(flashGrid2R64CrossQk16HalfK, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes)
        : cudaFuncSetAttribute(flashGrid2R64CrossQk16Bf16K, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (err != cudaSuccess) {
      (void)cudaGetLastError();
      state = -1;
      stateCc = cc;
      stateDev = dev;
      return false;
    }
  }
  state = 1;
  stateCc = cc;
  stateDev = dev;
  return true;
}

template <class OT>
inline bool run32(const half* qkvg, const half* bias, int stride, OT* out, int n, int heads, size_t rows,
                  float scale, const float* qBias, size_t rowStride = 0, size_t posStride = 0,
                  size_t outRowStride = 0, size_t outPosStride = 0) {
  static_assert(std::is_same_v<OT, half> || std::is_same_v<OT, __nv_bfloat16>, "OT must be half or __nv_bfloat16");
  const detail::Config& cfg = detail::getConfig();
  const int cc = ccOf();
  if (!cfg.mode || !bf16Kernels() || !detail::ccAllowed(cc) || !bias || qBias ||
      n < cfg.minN || stride < n || heads <= 0 || heads > 65535 || rows == 0 || (stride % 8) != 0)
    return false;
  if (!approxAllowed(2) || !lfmath::allowApprox() || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD)
    return false;
  const size_t W = (size_t)heads * 32;
  if (!posStride) {
    rowStride = (size_t)n * 4 * W; posStride = 4 * W;
    outRowStride = (size_t)n * W; outPosStride = W;
  }
  if ((rowStride % 8) != 0 || (posStride % 8) != 0 || (outRowStride % 8) != 0 || (outPosStride % 8) != 0)
    return false;
  if ((((uintptr_t)qkvg | (uintptr_t)bias | (uintptr_t)out) & 15) != 0) return false;
  constexpr int BYTES = 32768;
  if (!ready<OT>(BYTES, cc)) return false;

  const int runHeads =
#if LF_DEAD_QK_HEADS && defined(LF_AF3_MAIN_TU)
      deadqk::activeHeads(heads);
#else
      heads;
#endif
  if (runHeads <= 0) return false;
  if (rows > SIZE_MAX / ((size_t)n * 16u) ||
      (size_t)runHeads > SIZE_MAX / (rows * (size_t)n * 16u))
    return false;
  const size_t totalPos = rows * (size_t)n;
  const size_t nAB = (size_t)runHeads * 512u;
  const size_t nK16 = (size_t)runHeads * totalPos * 16u;
  const size_t nGramP = (size_t)runHeads * (size_t)detail::G_SPLITS * 2048u;
  const size_t nBadP = (size_t)runHeads * (size_t)detail::G_SPLITS;
  const size_t bytesAB = nAB * sizeof(half);
  const size_t bytesK16 = nK16 * sizeof(half);
  const size_t bytesGramP = nGramP * sizeof(float);
  const size_t bytesBadP = nBadP * sizeof(int);

  // Never grow scratch buffers inside CUDA graph capture (scratchNamed calls _exit(1)).
  if (capturingNow()) {
    const std::string ns = SCRATCH_NS ? std::string(SCRATCH_NS) : std::string();
    auto sized = [&](const char* key, size_t needBytes) -> bool {
      auto it = SCRATCH.find(ns + key);
      return it != SCRATCH.end() && it->second.first != nullptr && it->second.second >= needBytes;
    };
    if (!sized("crossqk.AT", bytesAB) || !sized("crossqk.BT", bytesAB) || !sized("crossqk.K16", bytesK16) ||
        !sized("crossqk.GramP", bytesGramP) || !sized("crossqk.BadP", bytesBadP))
      return false;
  }

  half* atBuf = scratch<half>("crossqk.AT", nAB, false);
  half* btBuf = scratch<half>("crossqk.BT", nAB, false);
  half* k16Buf = scratch<half>("crossqk.K16", nK16, false);
  float* gramPBuf = scratch<float>("crossqk.GramP", nGramP, false);
  int* badPBuf = scratch<int>("crossqk.BadP", nBadP, false);
  if (!atBuf || !btBuf || !k16Buf || !gramPBuf || !badPBuf) return false;

  const float scaleLog2e = scale * LOG2E;
  const bool reuseBasis =
      detail::LAYER.inLayer && detail::LAYER.basisValid &&
      detail::LAYER.n == n && detail::LAYER.heads == heads && detail::LAYER.runHeads == runHeads &&
      detail::LAYER.mode == cfg.mode && detail::LAYER.rank == cfg.rank &&
      detail::LAYER.eps == cfg.eps && detail::LAYER.scaleLog2e == scaleLog2e &&
      detail::LAYER.atBuf == atBuf && detail::LAYER.btBuf == btBuf;

  static LF_TLS bool said = false;
  if (cfg.say && !said) {
    fprintf(stderr, "[crossqk] active v4 cc=%d mode=%d rank=%d eps=%.1e minN=%d n=%d heads=%d rows=%zu splits=%d layer_scope=%d\n",
            cc, cfg.mode, cfg.rank, (double)cfg.eps, cfg.minN, n, runHeads, rows, detail::G_SPLITS, detail::LAYER.inLayer ? 1 : 0);
    said = true;
  }

  fl90::PV_HACC_USED = true;

  if (!reuseBasis) {
    crossQkGramPartialK<<<dim3((unsigned)detail::G_SPLITS, (unsigned)runHeads), 256, 0, STREAM>>>(
        qkvg, gramPBuf, badPBuf, n, heads, rows, rowStride, posStride);

    crossQkGramBasisK<<<(unsigned)runHeads, 512, 0, STREAM>>>(
        gramPBuf, badPBuf, atBuf, btBuf, n, rows, scaleLog2e, cfg.mode, cfg.rank, cfg.eps);

    if (detail::LAYER.inLayer) {
      detail::LAYER.basisValid = true;
      detail::LAYER.n = n;
      detail::LAYER.heads = heads;
      detail::LAYER.runHeads = runHeads;
      detail::LAYER.mode = cfg.mode;
      detail::LAYER.rank = cfg.rank;
      detail::LAYER.eps = cfg.eps;
      detail::LAYER.scaleLog2e = scaleLog2e;
      detail::LAYER.atBuf = atBuf;
      detail::LAYER.btBuf = btBuf;
    }
  }

  const unsigned projBlocksX = (unsigned)((totalPos + 63u) / 64u);
  const unsigned projBlocksY = (unsigned)((runHeads + 3) / 4);
  crossQkProjKK<<<dim3(projBlocksX, projBlocksY), 128, 0, STREAM>>>(
      qkvg, btBuf, k16Buf, n, heads, runHeads, rows, rowStride, posStride);

  const size_t k16RowStride = (size_t)n * 16u;
  const size_t k16HeadStride = rows * k16RowStride;
  const int swRun = n >= 3500 ? 4 : (runHeads < heads && FA2_SW_SMALL < 0 ? 0 : FA2_SW_SMALL);
  const size_t per = (size_t)(65535 / runHeads) * 2;
  for (size_t at = 0; at < rows; at += per) {
    const size_t r = std::min(per, rows - at);
    dim3 grid((unsigned)((n + 63) / 64), (unsigned)((r + 1) / 2 * runHeads));
    if constexpr (std::is_same_v<OT, half>) {
      flashGrid2R64CrossQk16HalfK<<<grid, 128, BYTES, STREAM>>>(
          qkvg + at * rowStride, bias, atBuf, k16Buf + at * k16RowStride,
          stride, out + at * outRowStride, n, heads, r,
          rowStride, posStride, outRowStride, outPosStride,
          k16HeadStride, k16RowStride, swRun);
    } else {
      flashGrid2R64CrossQk16Bf16K<<<grid, 128, BYTES, STREAM>>>(
          qkvg + at * rowStride, bias, atBuf, k16Buf + at * k16RowStride,
          stride, out + at * outRowStride, n, heads, r,
          rowStride, posStride, outRowStride, outPosStride,
          k16HeadStride, k16RowStride, swRun);
    }
  }
  return true;
}

}  // namespace crossqk_sm80

#endif  // LF_TRIATTN_CROSSQK_SM80
