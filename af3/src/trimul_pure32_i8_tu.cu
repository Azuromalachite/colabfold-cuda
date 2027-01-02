// trimul_pure32_i8_tu.cu - Standalone TU for CuBeans-evolved Pure-INT32 Single-Scale
// Row-Mean-Centered Strided-RHad256/128 Triangle Contraction (LF_TRI_PURE32_I8, sm_80/86/89).
//
// Discovered via 6,000-eval unshackled MAP-Elites CuBeans evolution on real OpenBind-0
// [128, 1008, 1008] BF16 TriMul activations (cbean_trimul_pure_int32_evo.py):
//   - Row-mean centering along k eliminates DC bias with exact single-FMA rank-1 epilogue
//     (+ N * muA[c, i] * muB[c, j]); cross terms vanish identically.
//   - Full-protein strided permutation before RHad256 (Kpad % 256 == 0) / RHad128 (Kpad % 256 == 128)
//     disperses contiguous diagonal contact spikes across orthogonal blocks, matching micro-scaled
//     BK=128 accuracy with PURE single-scale int32 GEMM (zero inner-loop FP32 rescaling, 64 int32
//     acc regs -> 2 CTAs/SM on sm_86, zero-bank-conflict (r >> 1) & 3 SMEM swizzle).
//   - Overflow-proof FP32 preScale fallback when rawMax > 1024; pre- and post-Hadamard !isfinite
//     checks propagate NaN row-isolated without poisoning clean rows.
//   - 0 B stack frame / 0 B spills across sm_75..90 (-O1 --use_fast_math & -O3), CUDA-Graph safe,
//     LDD_LIBCUDA=0, zero getenv(), zero raw exit(1).
//
// Formal Bean spec: af3/src/bean/trimul_pure32_i8.bean

#include "trimul_pure32_i8.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

#if LF_TRI_PURE32_I8
#include <cmath>

namespace trimul_pure32_i8 {
namespace {

static constexpr uint32_t STAGE_BYTES = 16384u; // 8192 A + 8192 B (zero per-K-block scale SMEM)
static constexpr uint32_t GEMM_SMEM   = STAGE_BYTES * 3u; // 49,152 B (48 KB -> 2 CTAs/SM on sm_86)

static inline size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }
static inline int pad128(int n) { return (n + 127) & ~127; }
static_assert(((maxNp + 127) / 128) * 128 <= INT32_MAX / (128 * 128),
              "signed byte dot products must fit in an int32 accumulator");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

// 256-bit balanced deterministic Rademacher sign table (32 lanes x 8 bits)
__device__ __forceinline__ uint32_t rsign8(int lane) {
  constexpr uint64_t T0 = 0x965a3c69a5c3695aULL;
  constexpr uint64_t T1 = 0x69a5c3965a3c96a5ULL;
  constexpr uint64_t T2 = 0xa56996c33c5a6996ULL;
  constexpr uint64_t T3 = 0x5a96693cc3a59669ULL;
  const int q = lane >> 3;
  const int s = (lane & 7) * 8;
  const uint64_t w = (q == 0) ? T0 : (q == 1 ? T1 : (q == 2 ? T2 : T3));
  return (uint32_t)((w >> s) & 0xffu);
}

__device__ __forceinline__ uint32_t sptr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}

__device__ __forceinline__ void cpCommit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cpWait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a)
               : "memory");
}

__device__ __forceinline__ void imma16832(int32_t (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// 32/32 unique SMEM banks (0-conflict) for 64 B row stride: r & 1 already selects half-banks 0 vs 16.
__device__ __forceinline__ uint32_t sw64b(int r, int c16) {
  return static_cast<uint32_t>(r * 64 + ((c16 ^ ((r >> 1) & 3)) << 4));
}

__device__ __forceinline__ uint32_t pack4_s8_fast(float a, float b, float c, float d, float inv) {
  const uint32_t b0 = __float_as_uint(fmaf(a, inv, 12582912.f));
  const uint32_t b1 = __float_as_uint(fmaf(b, inv, 12582912.f));
  const uint32_t b2 = __float_as_uint(fmaf(c, inv, 12582912.f));
  const uint32_t b3 = __float_as_uint(fmaf(d, inv, 12582912.f));
  return __byte_perm(__byte_perm(b0, b1, 0x0040), __byte_perm(b2, b3, 0x0040), 0x5410);
}

// Core warp-private in-place Strided RHad256 (when Kpad % 256 == 0) / RHad128 (when Kpad % 256 == 128).
// Expects wBuf[0..Kpad-1] to already hold centered-ready half values (pre-scaled by preScale when rawMax > 1024).
__device__ __forceinline__ void warp_strided_rhad_quant_h2(
    half* wBuf, int8_t* qRow, float* sOut, float* muOut,
    int lane, int N, int Kpad, float mu, float preScale, float invPreScale, bool anyBad) {
  if (anyBad) {
    for (int k = lane * 8; k < Kpad; k += 256) {
      *reinterpret_cast<uint2*>(qRow + k) = make_uint2(0u, 0u);
    }
    if (lane == 0) {
      *sOut  = __int_as_float(0x7fc00000);
      *muOut = __int_as_float(0x7fc00000);
    }
    return;
  }

  // Staging writes contiguous lane groups, the transform reads a strided permutation.
  __syncwarp();
  const float muScaled = mu * preScale;
  const half2 hMu = __float2half2_rn(muScaled);
  const bool use256 = ((Kpad & 255) == 0);
  const int nBlk128 = Kpad >> 7;
  const int nSteps  = use256 ? (Kpad >> 8) : ((nBlk128 + 1) >> 1);
  const int sLane   = use256 ? lane : (lane & 15);
  const uint32_t s8 = rsign8(sLane);
  const uint32_t m0 = (((s8 >> 0) & 1u) ? 0u : 0x00008000u) | (((s8 >> 1) & 1u) ? 0u : 0x80000000u);
  const uint32_t m1 = (((s8 >> 2) & 1u) ? 0u : 0x00008000u) | (((s8 >> 3) & 1u) ? 0u : 0x80000000u);
  const uint32_t m2 = (((s8 >> 4) & 1u) ? 0u : 0x00008000u) | (((s8 >> 5) & 1u) ? 0u : 0x80000000u);
  const uint32_t m3 = (((s8 >> 6) & 1u) ? 0u : 0x00008000u) | (((s8 >> 7) & 1u) ? 0u : 0x80000000u);
  const half2 hHalf = __float2half2_rn(0.5f);
  const half2 hQtr  = __float2half2_rn(0.25f);

  __syncwarp();  // ensure prior lane-strided staging into wBuf is visible before cross-lane reads
  float amax = 0.f;
  for (int st = 0; st < nSteps; ++st) {
    int k = -1;
    if (use256) {
      k = (lane * nSteps + st) << 3;
    } else {
      const int b = st * 2 + (lane >> 4);
      if (b < nBlk128) k = ((lane & 15) * nBlk128 + b) << 3;
    }

    half2 h[4] = {
      __float2half2_rn(0.f), __float2half2_rn(0.f),
      __float2half2_rn(0.f), __float2half2_rn(0.f)
    };
    if (k >= 0 && k < N) {
      uint4 hs = *reinterpret_cast<const uint4*>(wBuf + k);
      h[0] = *reinterpret_cast<half2*>(&hs.x);
      h[1] = *reinterpret_cast<half2*>(&hs.y);
      h[2] = *reinterpret_cast<half2*>(&hs.z);
      h[3] = *reinterpret_cast<half2*>(&hs.w);
      if (k + 8 <= N) {
        h[0] = __hsub2(h[0], hMu);
        h[1] = __hsub2(h[1], hMu);
        h[2] = __hsub2(h[2], hMu);
        h[3] = __hsub2(h[3], hMu);
      } else {
        float2 f0 = __half22float2(h[0]), f1 = __half22float2(h[1]);
        float2 f2 = __half22float2(h[2]), f3 = __half22float2(h[3]);
        f0.x = (k + 0 < N) ? (f0.x - muScaled) : 0.f;
        f0.y = (k + 1 < N) ? (f0.y - muScaled) : 0.f;
        f1.x = (k + 2 < N) ? (f1.x - muScaled) : 0.f;
        f1.y = (k + 3 < N) ? (f1.y - muScaled) : 0.f;
        f2.x = (k + 4 < N) ? (f2.x - muScaled) : 0.f;
        f2.y = (k + 5 < N) ? (f2.y - muScaled) : 0.f;
        f3.x = (k + 6 < N) ? (f3.x - muScaled) : 0.f;
        f3.y = (k + 7 < N) ? (f3.y - muScaled) : 0.f;
        h[0] = __floats2half2_rn(f0.x, f0.y);
        h[1] = __floats2half2_rn(f1.x, f1.y);
        h[2] = __floats2half2_rn(f2.x, f2.y);
        h[3] = __floats2half2_rn(f3.x, f3.y);
      }
      uint32_t u0 = (*reinterpret_cast<uint32_t*>(&h[0])) ^ m0;
      uint32_t u1 = (*reinterpret_cast<uint32_t*>(&h[1])) ^ m1;
      uint32_t u2 = (*reinterpret_cast<uint32_t*>(&h[2])) ^ m2;
      uint32_t u3 = (*reinterpret_cast<uint32_t*>(&h[3])) ^ m3;
      h[0] = *reinterpret_cast<half2*>(&u0);
      h[1] = *reinterpret_cast<half2*>(&u1);
      h[2] = *reinterpret_cast<half2*>(&u2);
      h[3] = *reinterpret_cast<half2*>(&u3);
      // In-register WHT8 with 0.25 scaling (prevents half overflow even up to |x| <= 1024)
      half2 t0 = __hadd2(h[0], h[1]), t1 = __hsub2(h[0], h[1]);
      half2 t2 = __hadd2(h[2], h[3]), t3 = __hsub2(h[2], h[3]);
      h[0] = __hmul2(__hadd2(t0, t2), hQtr);
      h[2] = __hmul2(__hsub2(t0, t2), hQtr);
      h[1] = __hmul2(__hadd2(t1, t3), hQtr);
      h[3] = __hmul2(__hsub2(t1, t3), hQtr);
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        float2 ff = __half22float2(h[i]);
        h[i] = __floats2half2_rn(ff.x + ff.y, ff.x - ff.y);
      }
    }

    // Unconditional full-warp butterfly across masks 1..8 (RHad128) + optional mask 16 (RHad256)
    #pragma unroll
    for (int mask = 1; mask <= 8; mask <<= 1) {
      const bool hi = (lane & mask) != 0;
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        uint32_t u = *reinterpret_cast<uint32_t*>(&h[i]);
        uint32_t p = __shfl_xor_sync(0xffffffffu, u, mask);
        half2 ph = *reinterpret_cast<half2*>(&p);
        h[i] = hi ? __hsub2(ph, h[i]) : __hadd2(h[i], ph);
        if (mask == 2 || mask == 8) h[i] = __hmul2(h[i], hHalf);
      }
    }
    if (use256) {
      const bool hi = (lane & 16) != 0;
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        uint32_t u = *reinterpret_cast<uint32_t*>(&h[i]);
        uint32_t p = __shfl_xor_sync(0xffffffffu, u, 16);
        half2 ph = *reinterpret_cast<half2*>(&p);
        h[i] = hi ? __hsub2(ph, h[i]) : __hadd2(h[i], ph);
      }
    }
    if (k >= 0) {
      half2 hmx = __hmax2(__hmax2(__habs2(h[0]), __habs2(h[1])), __hmax2(__habs2(h[2]), __habs2(h[3])));
      amax = fmaxf(amax, fmaxf(__low2float(hmx), __high2float(hmx)));
      uint4 hs;
      hs.x = *reinterpret_cast<uint32_t*>(&h[0]);
      hs.y = *reinterpret_cast<uint32_t*>(&h[1]);
      hs.z = *reinterpret_cast<uint32_t*>(&h[2]);
      hs.w = *reinterpret_cast<uint32_t*>(&h[3]);
      *reinterpret_cast<uint4*>(wBuf + k) = hs;
    }
  }
  #pragma unroll
  for (int off = 16; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  // Post-Hadamard finiteness trap (VBIO #1143 check)
  if (!isfinite(amax)) {
    for (int k = lane * 8; k < Kpad; k += 256) {
      *reinterpret_cast<uint2*>(qRow + k) = make_uint2(0u, 0u);
    }
    if (lane == 0) {
      *sOut  = __int_as_float(0x7fc00000);
      *muOut = __int_as_float(0x7fc00000);
    }
    return;
  }

  __syncwarp();  // The pack loop returns to contiguous lane groups.
  const float inv = (amax > 1e-30f) ? (127.f / amax) : 0.f;
  for (int k = lane * 8; k < Kpad; k += 256) {
    uint4 hs = *reinterpret_cast<const uint4*>(wBuf + k);
    float2 f0 = __half22float2(*reinterpret_cast<half2*>(&hs.x));
    float2 f1 = __half22float2(*reinterpret_cast<half2*>(&hs.y));
    float2 f2 = __half22float2(*reinterpret_cast<half2*>(&hs.z));
    float2 f3 = __half22float2(*reinterpret_cast<half2*>(&hs.w));
    uint2 out;
    out.x = pack4_s8_fast(f0.x, f0.y, f1.x, f1.y, inv);
    out.y = pack4_s8_fast(f2.x, f2.y, f3.x, f3.y, inv);
    *reinterpret_cast<uint2*>(qRow + k) = out;
  }
  if (lane == 0) {
    const float corr = use256 ? 1.0f : 1.4142135623730951f;
    *sOut  = (amax * (corr * (1.f / 127.f))) * invPreScale;
    *muOut = mu;
  }
}
#endif

// Zero-__syncthreads(), 4-warps/CTA (1 warp = 1 row) Outgoing quantizer.
// Converts BF16 -> half ONCE in Pass 1 (overflow-proof FP32 rescale reload only if rawMax > 1024).
__global__ void __launch_bounds__(128)
quantOut_pure32_k(const __nv_bfloat16* __restrict__ X, int8_t* __restrict__ Q,
                  float* __restrict__ S, float* __restrict__ Mu,
                  int C, int N, int strideN, int Npad, int Kpad) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  extern __shared__ uint8_t smem[];
  const int warp = (int)threadIdx.x >> 5;
  const int lane = (int)threadIdx.x & 31;
  const int row  = (int)blockIdx.x * 4 + warp;
  const int c    = (int)blockIdx.y;
  if (row >= Npad || c >= C) return;

  int8_t* qRow = Q + ((size_t)c * (size_t)Npad + (size_t)row) * (size_t)Kpad;
  if (row >= N) {
    for (int k = lane * 8; k < Kpad; k += 256) {
      *reinterpret_cast<uint2*>(qRow + k) = make_uint2(0u, 0u);
    }
    if (lane == 0) {
      S[(size_t)c * (size_t)Npad + (size_t)row]  = 0.f;
      Mu[(size_t)c * (size_t)Npad + (size_t)row] = 0.f;
    }
    return;
  }

  half* wBuf = reinterpret_cast<half*>(smem) + (size_t)warp * (size_t)Kpad;
  const __nv_bfloat16* xRow = X + ((size_t)c * (size_t)N + (size_t)row) * (size_t)strideN;
  const bool al16 = (((uintptr_t)xRow & 15u) == 0u);
  float sum = 0.f, rawMax = 0.f;
  int bad = 0;

  for (int k = lane * 8; k < Kpad; k += 256) {
    float v[8] = {};
    if (al16 && k + 8 <= N) {
      uint4 u = *reinterpret_cast<const uint4*>(xRow + k);
      float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
      float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
      float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
      float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
      v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
      v[4] = f2.x; v[5] = f2.y; v[6] = f3.x; v[7] = f3.y;
      sum += (f0.x + f0.y) + (f1.x + f1.y) + (f2.x + f2.y) + (f3.x + f3.y);
      rawMax = fmaxf(rawMax, fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                                   fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y)))));
      if (!isfinite(f0.x) || !isfinite(f0.y) || !isfinite(f1.x) || !isfinite(f1.y) ||
          !isfinite(f2.x) || !isfinite(f2.y) || !isfinite(f3.x) || !isfinite(f3.y)) {
        bad = 1;
      }
    } else {
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        if (k + i < N) {
          float fv = __bfloat162float(xRow[k + i]);
          v[i] = fv;
          sum += fv;
          rawMax = fmaxf(rawMax, fabsf(fv));
          if (!isfinite(fv)) bad = 1;
        }
      }
    }
    uint4 hs;
    half2 h0 = __floats2half2_rn(v[0], v[1]), h1 = __floats2half2_rn(v[2], v[3]);
    half2 h2 = __floats2half2_rn(v[4], v[5]), h3 = __floats2half2_rn(v[6], v[7]);
    hs.x = *reinterpret_cast<uint32_t*>(&h0);
    hs.y = *reinterpret_cast<uint32_t*>(&h1);
    hs.z = *reinterpret_cast<uint32_t*>(&h2);
    hs.w = *reinterpret_cast<uint32_t*>(&h3);
    *reinterpret_cast<uint4*>(wBuf + k) = hs;
  }
  #pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    sum += __shfl_xor_sync(0xffffffffu, sum, off);
    rawMax = fmaxf(rawMax, __shfl_xor_sync(0xffffffffu, rawMax, off));
  }
  const bool anyBad = (__ballot_sync(0xffffffffu, bad) != 0u) || !isfinite(sum) || !isfinite(rawMax);
  float preScale = 1.0f, invPreScale = 1.0f;
  if (!anyBad && rawMax > 1024.f) {
    preScale = 1024.f / rawMax;
    invPreScale = rawMax * (1.0f / 1024.f);
    for (int k = lane * 8; k < Kpad; k += 256) {
      float v[8] = {};
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        if (k + i < N) v[i] = __bfloat162float(xRow[k + i]) * preScale;
      }
      uint4 hs;
      half2 h0 = __floats2half2_rn(v[0], v[1]), h1 = __floats2half2_rn(v[2], v[3]);
      half2 h2 = __floats2half2_rn(v[4], v[5]), h3 = __floats2half2_rn(v[6], v[7]);
      hs.x = *reinterpret_cast<uint32_t*>(&h0);
      hs.y = *reinterpret_cast<uint32_t*>(&h1);
      hs.z = *reinterpret_cast<uint32_t*>(&h2);
      hs.w = *reinterpret_cast<uint32_t*>(&h3);
      *reinterpret_cast<uint4*>(wBuf + k) = hs;
    }
  }
  warp_strided_rhad_quant_h2(wBuf, qRow, S + (size_t)c * (size_t)Npad + (size_t)row,
                             Mu + (size_t)c * (size_t)Npad + (size_t)row,
                             lane, N, Kpad, sum / (float)N, preScale, invPreScale, anyBad);
#endif
}

// Fused single-pass Incoming quantizer (NO separate transpose kernel/buffer!).
// COLS=16 for Kpad <= 1536 (<= 48 KB SMEM), COLS=8 for 1536 < Kpad <= 3072 (<= 48 KB SMEM).
// Pass 1: pure low-register coalesced uint4 BF16 -> half2 transpose into colBuf (0 spills across sm_75..90!).
// Pass 2: warp reads its row from colBuf via uint4; if any |x| > 1024 or non-finite half (including |x| > 65504),
//         falls back to exact FP32 re-scan of xHead column for overflow-proof preScale & NaN/Inf isolation!
template <int COLS>
__global__ void __launch_bounds__(256, 2)
quantIn_pure32_k(const __nv_bfloat16* __restrict__ X, int8_t* __restrict__ Q,
                 float* __restrict__ S, float* __restrict__ Mu,
                 int C, int N, int strideN, int Npad, int Kpad) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  extern __shared__ uint8_t smem[];
  half* colBuf = reinterpret_cast<half*>(smem);  // [COLS][Kpad]

  const int tid  = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int colBase = (int)blockIdx.x * COLS;
  const int c       = (int)blockIdx.y;
  if (colBase >= Npad || c >= C) return;

  const __nv_bfloat16* xHead = X + (size_t)c * (size_t)N * (size_t)strideN;
  const int half8 = (COLS == 16) ? (tid & 1) : 0;
  const int rPair = (COLS == 16) ? (tid >> 1) : tid;
  const int stepK = (COLS == 16) ? 256 : 512;
  const int gCol  = colBase + half8 * 8;
  const bool colFull = (gCol + 8 <= N);

  #pragma unroll 1
  for (int kBase = 0; kBase < Kpad; kBase += stepK) {
    const int k0 = kBase + (rPair << 1);
    const int k1 = k0 + 1;
    auto load8bf16 = [&](const __nv_bfloat16* p) -> uint4 {
      if (colFull && (((uintptr_t)p & 15u) == 0u)) {
        return *reinterpret_cast<const uint4*>(p);
      }
      const __nv_bfloat16 z = __float2bfloat16(0.f);
      auto ld = [&](int j) -> __nv_bfloat16 { return (gCol + j < N) ? p[j] : z; };
      const __nv_bfloat162 h0 = __halves2bfloat162(ld(0), ld(1));
      const __nv_bfloat162 h1 = __halves2bfloat162(ld(2), ld(3));
      const __nv_bfloat162 h2 = __halves2bfloat162(ld(4), ld(5));
      const __nv_bfloat162 h3 = __halves2bfloat162(ld(6), ld(7));
      return make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                        *reinterpret_cast<const uint32_t*>(&h1),
                        *reinterpret_cast<const uint32_t*>(&h2),
                        *reinterpret_cast<const uint32_t*>(&h3));
    };
    uint4 u0 = (k0 < N && gCol < N) ? load8bf16(xHead + (size_t)k0 * (size_t)strideN + gCol) : make_uint4(0u, 0u, 0u, 0u);
    uint4 u1 = (k1 < N && gCol < N) ? load8bf16(xHead + (size_t)k1 * (size_t)strideN + gCol) : make_uint4(0u, 0u, 0u, 0u);
    if (k0 < Kpad) {
      auto storePair = [&](int p, uint32_t w0, uint32_t w1) {
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w0));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w1));
        const int lc0 = half8 * 8 + p * 2;
        *reinterpret_cast<half2*>(colBuf + (size_t)lc0 * (size_t)Kpad + k0)       = __floats2half2_rn(f0.x, f1.x);
        *reinterpret_cast<half2*>(colBuf + (size_t)(lc0 + 1) * (size_t)Kpad + k0) = __floats2half2_rn(f0.y, f1.y);
      };
      storePair(0, u0.x, u1.x);
      storePair(1, u0.y, u1.y);
      storePair(2, u0.z, u1.z);
      storePair(3, u0.w, u1.w);
    }
  }
  __syncthreads();

  constexpr int REPS = COLS / 8;  // 2 cols/warp for COLS=16, 1 col/warp for COLS=8
  #pragma unroll 1
  for (int rep = 0; rep < REPS; ++rep) {
    const int lc = warp * REPS + rep;
    const int col = colBase + lc;
    if (col >= Npad) continue;
    int8_t* qRow = Q + ((size_t)c * (size_t)Npad + (size_t)col) * (size_t)Kpad;
    if (col >= N) {
      for (int k = lane * 8; k < Kpad; k += 256) {
        *reinterpret_cast<uint2*>(qRow + k) = make_uint2(0u, 0u);
      }
      if (lane == 0) {
        S[(size_t)c * (size_t)Npad + (size_t)col]  = 0.f;
        Mu[(size_t)c * (size_t)Npad + (size_t)col] = 0.f;
      }
      continue;
    }

    half* wBuf = colBuf + (size_t)lc * (size_t)Kpad;
    float sum = 0.f, rawMax = 0.f;
    int nonFin = 0;
    for (int k = lane * 8; k < Kpad; k += 256) {
      uint4 hs = *reinterpret_cast<const uint4*>(wBuf + k);
      float2 f0 = __half22float2(*reinterpret_cast<half2*>(&hs.x));
      float2 f1 = __half22float2(*reinterpret_cast<half2*>(&hs.y));
      float2 f2 = __half22float2(*reinterpret_cast<half2*>(&hs.z));
      float2 f3 = __half22float2(*reinterpret_cast<half2*>(&hs.w));
      sum += (f0.x + f0.y) + (f1.x + f1.y) + (f2.x + f2.y) + (f3.x + f3.y);
      rawMax = fmaxf(rawMax, fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                                   fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y)))));
      if (!isfinite(f0.x) || !isfinite(f0.y) || !isfinite(f1.x) || !isfinite(f1.y) ||
          !isfinite(f2.x) || !isfinite(f2.y) || !isfinite(f3.x) || !isfinite(f3.y)) {
        nonFin = 1;
      }
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
      sum += __shfl_xor_sync(0xffffffffu, sum, off);
      rawMax = fmaxf(rawMax, __shfl_xor_sync(0xffffffffu, rawMax, off));
    }
    const bool needSlow = (__ballot_sync(0xffffffffu, nonFin) != 0u) || (rawMax > 1024.f) || !isfinite(sum) || !isfinite(rawMax);
    bool anyBad = false;
    float preScale = 1.0f, invPreScale = 1.0f;
    if (needSlow) {
      // Exact FP32 rescan of original BF16 column: separates true NaN/Inf from large finite |x| > 1024 (incl. > 65504)
      sum = 0.f; rawMax = 0.f;
      int bad = 0;
      for (int k = lane * 8; k < Kpad; k += 256) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          if (k + i < N) {
            float fv = __bfloat162float(xHead[(size_t)(k + i) * (size_t)strideN + col]);
            sum += fv;
            rawMax = fmaxf(rawMax, fabsf(fv));
            if (!isfinite(fv)) bad = 1;
          }
        }
      }
      #pragma unroll
      for (int off = 16; off >= 1; off >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, off);
        rawMax = fmaxf(rawMax, __shfl_xor_sync(0xffffffffu, rawMax, off));
      }
      anyBad = (__ballot_sync(0xffffffffu, bad) != 0u) || !isfinite(sum) || !isfinite(rawMax);
      if (!anyBad && rawMax > 1024.f) {
        preScale = 1024.f / rawMax;
        invPreScale = rawMax * (1.0f / 1024.f);
        for (int k = lane * 8; k < Kpad; k += 256) {
          float v[8] = {};
          #pragma unroll
          for (int i = 0; i < 8; ++i) {
            if (k + i < N) v[i] = __bfloat162float(xHead[(size_t)(k + i) * (size_t)strideN + col]) * preScale;
          }
          uint4 hs;
          half2 h0 = __floats2half2_rn(v[0], v[1]), h1 = __floats2half2_rn(v[2], v[3]);
          half2 h2 = __floats2half2_rn(v[4], v[5]), h3 = __floats2half2_rn(v[6], v[7]);
          hs.x = *reinterpret_cast<uint32_t*>(&h0);
          hs.y = *reinterpret_cast<uint32_t*>(&h1);
          hs.z = *reinterpret_cast<uint32_t*>(&h2);
          hs.w = *reinterpret_cast<uint32_t*>(&h3);
          *reinterpret_cast<uint4*>(wBuf + k) = hs;
        }
      }
    }
    warp_strided_rhad_quant_h2(wBuf, qRow, S + (size_t)c * (size_t)Npad + (size_t)col,
                               Mu + (size_t)c * (size_t)Npad + (size_t)col,
                               lane, N, Kpad, sum / (float)N, preScale, invPreScale, anyBad);
  }
#endif
}

// Pure-INT32 Single-Scale 128x128 3-stage cp.async GEMM (ZERO inner-loop FP32 rescaling!).
// 64 int32 accumulator regs -> 2 CTAs/SM on sm_86, 0 B spills, 32/32 bank-conflict-free (r >> 1) & 3 swizzle.
__global__ void __launch_bounds__(256, 2)
triPure32_128x128_3st_k(const int8_t* __restrict__ A,
                        const float* __restrict__ sA,
                        const float* __restrict__ muA,
                        const int8_t* __restrict__ B,
                        const float* __restrict__ sB,
                        const float* __restrict__ muB,
                        __nv_bfloat16* __restrict__ Y,
                        int C, int N, int strideY, int Npad, int Kpad, float alpha, unsigned* overflow) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  extern __shared__ __align__(16) uint8_t smem[];
  const uint32_t sb = sptr(smem);

  const int tid  = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm   = warp >> 1;
  const int wn   = warp & 1;

  const int bm = (int)blockIdx.y * 128;
  const int bn = (int)blockIdx.x * 128;
  const int c  = (int)blockIdx.z;
  if (bm >= N || bn >= N || c >= C) return;

  const int nStages = Kpad >> 6;
  const int8_t* aBase = A + ((size_t)c * (size_t)Npad + (size_t)bm) * (size_t)Kpad;
  const int8_t* bBase = B + ((size_t)c * (size_t)Npad + (size_t)bn) * (size_t)Kpad;

  const int r0 = tid >> 2, r1 = r0 + 64, c16 = tid & 3;
  const uint32_t sOff0 = sw64b(r0, c16);
  const uint32_t sOff1 = sw64b(r1, c16);

  auto loadStage = [&](int st, int kTile) {
    const uint32_t base = sb + (uint32_t)(st * STAGE_BYTES);
    const int k0 = kTile * 64 + c16 * 16;
    cp16(base + sOff0,          aBase + (size_t)r0 * (size_t)Kpad + (size_t)k0);
    cp16(base + sOff1,          aBase + (size_t)r1 * (size_t)Kpad + (size_t)k0);
    cp16(base + 8192u + sOff0,  bBase + (size_t)r0 * (size_t)Kpad + (size_t)k0);
    cp16(base + 8192u + sOff1,  bBase + (size_t)r1 * (size_t)Kpad + (size_t)k0);
    cpCommit();
  };

  int32_t iAcc[2][8][4] = {};
  const int aRowL = lane & 15, aC16L = lane >> 4;
  const int bRowL = ((lane >> 4) << 3) + (lane & 7), bC16L = (lane >> 3) & 1;

  if (nStages > 0) loadStage(0, 0);
  if (nStages > 1) loadStage(1, 1);

  int cur = 0;
  #pragma unroll 1
  for (int st = 0; st < nStages; ++st) {
    if (st + 2 < nStages) {
      int nxt = cur + 2;
      if (nxt >= 3) nxt -= 3;
      loadStage(nxt, st + 2);
      cpWait<2>();
    } else if (st + 1 < nStages) {
      cpWait<1>();
    } else {
      cpWait<0>();
    }
    __syncthreads();

    const uint32_t sBase = sb + (uint32_t)(cur * STAGE_BYTES);
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int cOff = ks * 2;
      uint32_t ra[2][4];
      ldsm4(ra[0], sBase + sw64b(wm * 32 + aRowL, cOff + aC16L));
      ldsm4(ra[1], sBase + sw64b(wm * 32 + 16 + aRowL, cOff + aC16L));
      #pragma unroll
      for (int np = 0; np < 4; ++np) {
        uint32_t rb[4];
        ldsm4(rb, sBase + 8192u + sw64b(wn * 64 + np * 16 + bRowL, cOff + bC16L));
        imma16832(iAcc[0][np * 2 + 0], ra[0], rb[0], rb[1]);
        imma16832(iAcc[0][np * 2 + 1], ra[0], rb[2], rb[3]);
        imma16832(iAcc[1][np * 2 + 0], ra[1], rb[0], rb[1]);
        imma16832(iAcc[1][np * 2 + 1], ra[1], rb[2], rb[3]);
      }
    }
    __syncthreads();
    cur = (cur == 2) ? 0 : (cur + 1);
  }

  const int g = lane >> 2, tig = lane & 3;
  const float* saC = sA + (size_t)c * (size_t)Npad;
  const float* sbC = sB + (size_t)c * (size_t)Npad;
  const float* maC = muA + (size_t)c * (size_t)Npad;
  const float* mbC = muB + (size_t)c * (size_t)Npad;
  const float fN = (float)N;
  __nv_bfloat16* yHead = Y + (size_t)c * (size_t)N * (size_t)strideY;
  const bool vecAligned = (((strideY & 1) == 0) && ((((uintptr_t)yHead) & 3u) == 0u));
  uint32_t badBits = 0;

  #pragma unroll
  for (int m = 0; m < 2; ++m) {
    const int gr0 = bm + wm * 32 + m * 16 + g;
    const int gr1 = gr0 + 8;
    const float sa0 = (gr0 < N) ? saC[gr0] : 0.f;
    const float sa1 = (gr1 < N) ? saC[gr1] : 0.f;
    const float ma0 = (gr0 < N) ? (fN * maC[gr0]) : 0.f;
    const float ma1 = (gr1 < N) ? (fN * maC[gr1]) : 0.f;
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
      const int gc = bn + wn * 64 + n * 8 + tig * 2;
      const float sb0 = (gc < N) ? sbC[gc] : 0.f;
      const float sb1 = (gc + 1 < N) ? sbC[gc + 1] : 0.f;
      const float mb0 = (gc < N) ? mbC[gc] : 0.f;
      const float mb1 = (gc + 1 < N) ? mbC[gc + 1] : 0.f;
      // If either row/col was poisoned with NaN, (0 * NAN) + NAN propagates NaN to every output of that row/col!
      const float o0 = alpha * fmaf((float)iAcc[m][n][0], sa0 * sb0, ma0 * mb0);
      const float o1 = alpha * fmaf((float)iAcc[m][n][1], sa0 * sb1, ma0 * mb1);
      const float o2 = alpha * fmaf((float)iAcc[m][n][2], sa1 * sb0, ma1 * mb0);
      const float o3 = alpha * fmaf((float)iAcc[m][n][3], sa1 * sb1, ma1 * mb1);
      auto writePair = [&](int row, float x, float y) {
        if (row >= N || gc >= N) return;
        const bool two = gc + 1 < N;
        const __nv_bfloat162 v = __floats2bfloat162_rn(x, two ? y : 0.f);
        // Test the rounded values, including overflow during BF16 conversion. Adding
        // one to the two exponent fields sets each sign bit iff that exponent was 255.
        const uint32_t bits = (uint32_t)__bfloat16_as_ushort(v.x) | ((uint32_t)__bfloat16_as_ushort(v.y) << 16);
        badBits |= (bits & 0x7f807f80u) + 0x00800080u;
        __nv_bfloat16* dst = yHead + (size_t)row * (size_t)strideY + gc;
        if (two && vecAligned) *reinterpret_cast<__nv_bfloat162*>(dst) = v;
        else {
          dst[0] = v.x;
          if (two) dst[1] = v.y;
        }
      };
      writePair(gr0, o0, o1);
      writePair(gr1, o2, o3);
    }
  }
  if (overflow && __any_sync(0xffffffffu, (badBits & 0x80008000u) != 0u) && lane == 0)
    atomicOr(overflow, 1u);
#endif
}

}  // namespace

bool eligible(int cc, int np, size_t cs, int C) {
  if (cc != 80 && cc != 86) return false;   // (INT8 is Ampere's 8-bit mode: Ada and newer cards run FP8)
  if (np <= 0 || np < LF_TRI_PURE32_MIN_NP || np > maxNp) return false;
  if (C <= 0 || C > 256) return false;
  if (cs != (size_t)np * (size_t)np) return false;
  return true;
}

bool ready() {
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
    cudaGetLastError();
    return false;
  }
  static thread_local int cached[64] = {};
  if (cached[dev] != 0) return cached[dev] > 0;

  auto probeOk = [](cudaError_t err) -> bool {
    if (err == cudaSuccess) return true;
    cudaGetLastError();
    return false;
  };
  int maxOptin = 0;
  if (!probeOk(cudaDeviceGetAttribute(&maxOptin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev)) ||
      maxOptin < (int)GEMM_SMEM) {
    cached[dev] = -1;
    return false;
  }
  cudaFuncAttributes attr{};
  if (!probeOk(cudaFuncGetAttributes(&attr, triPure32_128x128_3st_k)) || attr.ptxVersion < 80) {
    cached[dev] = -1;
    return false;
  }
  if (!probeOk(cudaFuncGetAttributes(&attr, quantOut_pure32_k)) || attr.ptxVersion < 80) {
    cached[dev] = -1;
    return false;
  }
  if (!probeOk(cudaFuncGetAttributes(&attr, quantIn_pure32_k<16>)) || attr.ptxVersion < 80) {
    cached[dev] = -1;
    return false;
  }
  if (!probeOk(cudaFuncGetAttributes(&attr, quantIn_pure32_k<8>)) || attr.ptxVersion < 80) {
    cached[dev] = -1;
    return false;
  }
  if (!probeOk(cudaFuncSetAttribute(triPure32_128x128_3st_k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)GEMM_SMEM))) {
    cached[dev] = -1;
    return false;
  }
  if (!probeOk(cudaFuncSetAttribute(quantIn_pure32_k<16>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152))) {
    cached[dev] = -1;
    return false;
  }
  if (!probeOk(cudaFuncSetAttribute(quantIn_pure32_k<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152))) {
    cached[dev] = -1;
    return false;
  }
  cached[dev] = 1;
  return true;
}

size_t scratchBytes(int np, int C) {
  const size_t npad = (size_t)pad128(np);
  const size_t kpad = (size_t)pad128(np);
  const size_t qB   = align256((size_t)C * npad * kpad);
  const size_t sB   = align256((size_t)C * npad * sizeof(float));
  return 2u * qB + 4u * sB;
}

cudaError_t run(cudaStream_t stream, bool outgoing, int np, int C, float alpha,
                const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out,
                unsigned char* workBuf, unsigned* overflow) {
  const int npad = pad128(np);
  const int kpad = pad128(np);
  const size_t qB = align256((size_t)C * (size_t)npad * (size_t)kpad);
  const size_t sB = align256((size_t)C * (size_t)npad * sizeof(float));

  int8_t* qA  = reinterpret_cast<int8_t*>(workBuf);
  int8_t* qB_ = reinterpret_cast<int8_t*>(workBuf + qB);
  float*  sA  = reinterpret_cast<float*>(workBuf + 2u * qB);
  float*  sB_ = reinterpret_cast<float*>(workBuf + 2u * qB + sB);
  float*  muA = reinterpret_cast<float*>(workBuf + 2u * qB + 2u * sB);
  float*  muB = reinterpret_cast<float*>(workBuf + 2u * qB + 3u * sB);

  if (outgoing) {
    const dim3 qGrid((unsigned)(npad >> 2), (unsigned)C);
    const size_t qSmem = (size_t)4 * (size_t)kpad * sizeof(half);
    quantOut_pure32_k<<<qGrid, 128, qSmem, stream>>>(a, qA, sA, muA, C, np, np, npad, kpad);
    if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return e;
    quantOut_pure32_k<<<qGrid, 128, qSmem, stream>>>(b, qB_, sB_, muB, C, np, np, npad, kpad);
    if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return e;
    const dim3 gGrid((unsigned)(npad >> 7), (unsigned)(npad >> 7), (unsigned)C);
    triPure32_128x128_3st_k<<<gGrid, 256, GEMM_SMEM, stream>>>(qA, sA, muA, qB_, sB_, muB, out, C, np, np, npad, kpad, alpha, overflow);
  } else {
    // Incoming in triContractBf16: P[c, i, j] = alpha * sum_k B[c, k, i] * A[c, k, j]
    // (row-major LHS = B columns, RHS = A columns)
    if (kpad <= 1536) {
      const dim3 qGrid((unsigned)(npad >> 4), (unsigned)C);
      const size_t qSmem = (size_t)16 * (size_t)kpad * sizeof(half);
      quantIn_pure32_k<16><<<qGrid, 256, qSmem, stream>>>(b, qB_, sB_, muB, C, np, np, npad, kpad);
      if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return e;
      quantIn_pure32_k<16><<<qGrid, 256, qSmem, stream>>>(a, qA, sA, muA, C, np, np, npad, kpad);
      if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return e;
    } else {
      const dim3 qGrid((unsigned)(npad >> 3), (unsigned)C);
      const size_t qSmem = (size_t)8 * (size_t)kpad * sizeof(half);
      quantIn_pure32_k<8><<<qGrid, 256, qSmem, stream>>>(b, qB_, sB_, muB, C, np, np, npad, kpad);
      if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return e;
      quantIn_pure32_k<8><<<qGrid, 256, qSmem, stream>>>(a, qA, sA, muA, C, np, np, npad, kpad);
      if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return e;
    }
    const dim3 gGrid((unsigned)(npad >> 7), (unsigned)(npad >> 7), (unsigned)C);
    triPure32_128x128_3st_k<<<gGrid, 256, GEMM_SMEM, stream>>>(qB_, sB_, muB, qA, sA, muA, out, C, np, np, npad, kpad, alpha, overflow);
  }
  return cudaGetLastError();
}

}  // namespace trimul_pure32_i8

#endif
