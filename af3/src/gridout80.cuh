// Wide-pair Grid Attention Output Projection + BF16/FP16 Residual Add (Wd in {256, 320, 384, 448, 512},
// C multiple of 64, default C >= 320) on Ampere mma.sync (sm_80..sm_88 ONLY: bf16Kernels() && ccOf() >= 80
// && ccOf() < 89). Gated off on Turing (sm_75), Ada (sm_89), Hopper (sm_90), and Blackwell (sm_100/sm_120).
//
// Default OFF (-DLF_GRIDOUT80_I8=0) pending FoldBench accuracy verification; enable with
// --define=LF_GRIDOUT80_I8=1 (and optional --define=LF_GRIDOUT80_MIN_C=320). Ampere sm_80..sm_88 + --fp8 ONLY.
//   - Replaces the wide BF16 cuBLAS output projection (linear<P16,P16> / linearStrided<P16,P16> /
//     linear<T,T> + addGridK) with a single register-fused INT8 IMMA.16832.S8 kernel:
//       * Zero extra O_i8 HBM buffer, zero separate quantRowI8 launch, zero transpose scratch buffer.
//       * Packs W_o [Wd, C] directly from warm segmentHalf into [NT64][KC64][64][64] perm32-ordered int8
//         + float wScale[C] in ONE contiguous heldPool() slab (<= HALF the persistent VRAM of Wbf).
//       * Upfront per-trunk admission via lever("gridout80.i8", extra), all-or-none cold-mirror guard
//         (isWarmHalf incl. file-backed WF check), clean slab eviction + ++MEM_GEN on decline.
//       * Phase 1: per-row dynamic absmax (uint32_t bit-max NaN/Inf-safe, __fdiv_rn) -> symmetric int8
//         into warp-private SMEM -> ldsm4 into register-resident xa[2][KS][4] (0 LDSM(A) during GEMM).
//       * Phase 2: WHOLE_K double-buffered SMEM (128*Wd = 32..64 KB -> 3/3/3/2/2 CTAs/SM on 164 KB
//         sm_80 A100/A30) or BK=64 STAGES=4 continuous cp.async fallback (max(64*Wd+512, 16 KB) =
//         16.5..33 KB -> 3/2 CTAs/SM on 100 KB sm_86).
//       * Direct coalesced LDG.128 + FP32 FMA (+ optional outBias) + STG.128 residual update into
//         pair for CONTIG (row / whole col), TR_CHUNK (chunked col after flashGrid2RDirect), and
//         TR_SCATTER (unfused fallback col).
//       * 0 B stack / 0 B spills across sm_75..sm_120a, CUDA-12.8 explicit types, graph-capture safe.
#pragma once
#include "kshard.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#ifndef __CUDACC_RTC__
#include <climits>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#endif
#ifndef LF_GRIDOUT80_STANDALONE
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <vector>
#endif

#include "tc5_flags.h"
#if LF_TC5_GRIDOUT_WIDE && defined(LF_AF3_MAIN_TU) && !LF_PAIR_FP16 && !defined(LF_GRIDOUT80_STANDALONE)
#include "tc5gridout.h"
#include "tc5optional.cuh"
#endif

#ifndef LF_GRIDOUT80_I8
#define LF_GRIDOUT80_I8 0
#endif
#ifndef LF_GRIDOUT80_MIN_C
#define LF_GRIDOUT80_MIN_C 320
#endif
#ifndef LF_GRIDOUT80_I8_SM89
#define LF_GRIDOUT80_I8_SM89 0
#endif

namespace gridout80 {

constexpr int LAYOUT_CONTIG = 0;     // pair[(r0 * n + r) * C + c] += O[r] @ W_o
constexpr int LAYOUT_TR_CHUNK = 1;   // O[j * chunkRows + rr] -> pair[(j * n + (r0 + rr)) * C + c]
constexpr int LAYOUT_TR_SCATTER = 2; // O[rr * n + j]         -> pair[(j * n + (r0 + rr)) * C + c]

__device__ __forceinline__ uint32_t go80_sm(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}

__device__ __forceinline__ uint32_t go80_absBits(float x) {
  return __float_as_uint(x) & 0x7fffffffu;
}

__device__ __forceinline__ void go80_cp16(uint32_t dst, const void* src, bool ok) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
#else
  (void)dst; (void)src; (void)ok; __trap();
#endif
}

__device__ __forceinline__ void go80_cpCommit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void go80_cpWait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ void go80_ldsm4(uint32_t (&r)[4], uint32_t a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
#else
  (void)r; (void)a; __trap();
#endif
}

__device__ __forceinline__ void go80_mmaS8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)c; (void)a; (void)b0; (void)b1; __trap();
#endif
}

template <int Wd>
__device__ __forceinline__ float go80_fiW(int n) {
  if constexpr (Wd <= 256) return __uint_as_float((uint32_t)(n + 0x400000) | 0x4B000000u) - 12582912.f;
  else return (float)n;
}

__host__ __device__ __forceinline__ int go80_perm32(int cl) {
  return (cl & ~31) + ((cl >> 1) & 3) * 8 + ((cl >> 3) & 3) * 2 + (cl & 1);
}

__device__ __forceinline__ int go80_sw32(int row, int c16) {
  return row * 32 + (c16 ^ (((row >> 2) & 1) << 4));
}

__device__ __forceinline__ int go80_sw64(int row, int c16) {
  return row * 64 + (c16 ^ (((row >> 1) & 3) << 4));
}

__device__ __forceinline__ uint32_t go80_q4s8(float a, float b, float c, float d, float s) {
  auto q = [s](float x) -> uint32_t {
    return __float_as_uint(__fmaf_rn(x, s, 12582912.f)) & 255u;
  };
  return q(a) | (q(b) << 8) | (q(c) << 16) | (q(d) << 24);
}

template <class T16>
__device__ __forceinline__ float2 go80_ld2f(const T16* p) {
  if constexpr (std::is_same_v<T16, __nv_bfloat16>) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p));
#else
    (void)p; __trap(); return make_float2(0.f, 0.f);
#endif
  } else {
    return __half22float2(*reinterpret_cast<const half2*>(p));
  }
}

template <class PT>
__device__ __forceinline__ uint32_t go80_pack2(float a, float b) {
  if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t o;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(o) : "f"(a), "f"(b));
    return o;
#else
    (void)a; (void)b; __trap(); return 0u;
#endif
  } else {
    half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
  }
}

__host__ __device__ constexpr size_t packedWBytes(int Wd, int C) {
  return (size_t)C * (size_t)Wd + (size_t)C * sizeof(float);
}

template <int Wd> __host__ __device__ constexpr int i8MinBlocks() { return Wd <= 256 ? 3 : 2; }

template <int Wd, bool WHOLE_K>
__host__ __device__ constexpr size_t i8Smem() {
  return WHOLE_K ? (size_t)128 * (size_t)Wd
                 : (((size_t)64 * (size_t)Wd + 512 > 16384) ? ((size_t)64 * (size_t)Wd + 512) : 16384);
}

// Pack W_o [Wd, C] (row-major half) into [NT64][KC64][64][64] perm32-ordered int8 + float wScale[C].
// Uses uint32_t bit-max so NaN/Inf (>= 0x7f800000u) strictly propagates and zeroes out bad columns.
template <int Wd>
__global__ void packGout80I8K(const half* __restrict__ Wo, int C, uint8_t* __restrict__ out)
#if LF_OWN(4)
{
  const int bidx = (int)blockIdx.x;
  const int k = (int)threadIdx.x;
  const int t = bidx >> 6, cl = bidx & 63;
  const int srcCol = t * 64 + go80_perm32(cl);
  const float wv = __half2float(Wo[(size_t)k * (size_t)C + (size_t)srcCol]);
  __shared__ uint32_t mxu[Wd];
  mxu[k] = go80_absBits(wv);
  __syncthreads();
  for (int s = Wd; s > 1;) {
    const int h = (s + 1) >> 1;
    if (k < s - h) mxu[k] = max(mxu[k], mxu[k + h]);
    __syncthreads();
    s = h;
  }
  const uint32_t uMax = mxu[0];
  const float mx = __uint_as_float(uMax);
  const bool ok = (uMax > 0x0d800000u && uMax < 0x7f800000u);
  const float sc = ok ? __fdiv_rn(127.f, mx) : 0.f;
  const int8_t qv = ok ? (int8_t)max(-127, min(127, __float2int_rn(wv * sc))) : (int8_t)0;
  const int kc = k >> 6, kl = k & 63;
  const size_t dst = (size_t)t * 64 * (size_t)Wd + ((size_t)kc * 64 + cl) * 64 + kl;
  reinterpret_cast<int8_t*>(out)[dst] = qv;
  if (k == 0) {
    float* wScale = reinterpret_cast<float*>(out + (size_t)C * (size_t)Wd);
    wScale[srcCol] = ok ? (mx * (1.f / 127.f)) : 0.f;
  }
}
#else
;
#endif

template <int Wd, class OT, class PT, int LAYOUT, bool WHOLE_K>
__global__ void __launch_bounds__(128, i8MinBlocks<Wd>())
gridOutI8K80(const OT* __restrict__ O, const uint8_t* __restrict__ packedW,
             const float* __restrict__ outBias, PT* __restrict__ pair,
             int C, int n, size_t r0, size_t chunkRows, size_t prs)
#if LF_OWN(4)
{
#if defined(__CUDA_ARCH__) && ((__CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890) || (LF_GRIDOUT80_I8_SM89 && __CUDA_ARCH__ == 890))
  constexpr int KS = Wd / 32, KC = Wd / 64;
  constexpr int WARP_X = 16 * Wd;
  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t smBase = go80_sm(smem);
  float* sRowScale = reinterpret_cast<float*>(smem + (size_t)(64 * Wd));

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2;
  const int NT64 = C >> 6;
  const size_t row0 = (size_t)blockIdx.x * 128;
  if (row0 >= prs) return;
  const bool full = (row0 + 128 <= prs);

  // Phase 1: Per-row dynamic absmax -> symmetric s8 in warp-private SMEM -> ldsm4 into xa[2][KS][4].
  uint32_t xa[2][KS][4];
  unsigned char* myX = smem + (size_t)warp * WARP_X;
  const uint32_t myXBase = smBase + (uint32_t)(warp * WARP_X);
  const uint32_t aLdOff = (uint32_t)go80_sw32(lane & 15, (lane >> 4) * 16);

  if constexpr (Wd % 256 == 0) {
    constexpr int V8 = Wd / 256;
    constexpr int B = (Wd == 256) ? 4 : 2;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll 1
      for (int rr = 0; rr < 16; rr += B) {
        uint4 w[B][V8];
#pragma unroll
        for (int bi = 0; bi < B; ++bi) {
          const size_t q = row0 + (size_t)(warp * 32 + mt * 16 + rr + bi);
          const bool ok = full || (q < prs);
          const OT* op = O + (ok ? q * (size_t)Wd : 0);
#pragma unroll
          for (int it = 0; it < V8; ++it)
            w[bi][it] = ok ? __ldg(reinterpret_cast<const uint4*>(op + (lane + 32 * it) * 8)) : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (int bi = 0; bi < B; ++bi) {
          const int rl = rr + bi, lr = warp * 32 + mt * 16 + rl;
          const size_t q = row0 + (size_t)lr;
          const bool ok = full || (q < prs);
          float v[V8 * 8];
          uint32_t uMax = 0u;
#pragma unroll
          for (int it = 0; it < V8; ++it) {
            const OT* h = reinterpret_cast<const OT*>(&w[bi][it]);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const float2 f = go80_ld2f<OT>(h + 2 * e);
              v[it * 8 + 2 * e]     = f.x;
              v[it * 8 + 2 * e + 1] = f.y;
              uMax = max(uMax, max(go80_absBits(f.x), go80_absBits(f.y)));
            }
          }
          for (int o = 16; o; o >>= 1) uMax = max(uMax, __shfl_xor_sync(~0u, uMax, o));
          const float mx = __uint_as_float(uMax);
          const bool valid = ok && (uMax > 0x0d800000u && uMax < 0x7f800000u);
          const float qs = valid ? __fdiv_rn(127.f, mx) : 0.f;
          const float rs = valid ? (mx * (1.f / 127.f)) : 0.f;
          if (lane == 0) sRowScale[lr] = rs;
#pragma unroll
          for (int it = 0; it < V8; ++it) {
            const int ch = (lane + 32 * it) * 8, b = it * 8;
            const uint32_t u0 = valid ? go80_q4s8(v[b+0], v[b+1], v[b+2], v[b+3], qs) : 0u;
            const uint32_t u1 = valid ? go80_q4s8(v[b+4], v[b+5], v[b+6], v[b+7], qs) : 0u;
            const int ks = ch >> 5, inK = ch & 31, c16 = inK & 16, sub8 = inK & 8;
            *reinterpret_cast<uint2*>(myX + (size_t)ks * 512 + go80_sw32(rl, c16) + sub8) = make_uint2(u0, u1);
          }
        }
      }
      __syncwarp();
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) go80_ldsm4(xa[mt][ks], myXBase + (uint32_t)(ks * 512) + aLdOff);
      __syncwarp();
    }
  } else {
    constexpr int V8 = Wd / 64; // 5, 6, 7 for 320, 384, 448 (8 lanes x 8 elems = 64 elems = 128B full line!)
    const int sub = lane >> 3, l8 = lane & 7;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll 1
      for (int rr = 0; rr < 16; rr += 4) {
        const int rl = rr + sub, lr = warp * 32 + mt * 16 + rl;
        const size_t q = row0 + (size_t)lr;
        const bool ok = full || (q < prs);
        const OT* op = O + (ok ? q * (size_t)Wd : 0);
        uint4 w[V8];
#pragma unroll
        for (int it = 0; it < V8; ++it)
          w[it] = ok ? __ldg(reinterpret_cast<const uint4*>(op + (l8 + 8 * it) * 8)) : make_uint4(0u, 0u, 0u, 0u);
        float v[V8 * 8];
        uint32_t uMax = 0u;
#pragma unroll
        for (int it = 0; it < V8; ++it) {
          const OT* h = reinterpret_cast<const OT*>(&w[it]);
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float2 f = go80_ld2f<OT>(h + 2 * e);
            v[it * 8 + 2 * e]     = f.x;
            v[it * 8 + 2 * e + 1] = f.y;
            uMax = max(uMax, max(go80_absBits(f.x), go80_absBits(f.y)));
          }
        }
        for (int o = 4; o; o >>= 1) uMax = max(uMax, __shfl_xor_sync(~0u, uMax, o, 8));
        const float mx = __uint_as_float(uMax);
        const bool valid = ok && (uMax > 0x0d800000u && uMax < 0x7f800000u);
        const float qs = valid ? __fdiv_rn(127.f, mx) : 0.f;
        const float rs = valid ? (mx * (1.f / 127.f)) : 0.f;
        if (l8 == 0) sRowScale[lr] = rs;
#pragma unroll
        for (int it = 0; it < V8; ++it) {
          const int ch = (l8 + 8 * it) * 8, b = it * 8;
          const uint32_t u0 = valid ? go80_q4s8(v[b+0], v[b+1], v[b+2], v[b+3], qs) : 0u;
          const uint32_t u1 = valid ? go80_q4s8(v[b+4], v[b+5], v[b+6], v[b+7], qs) : 0u;
          const int ks = ch >> 5, inK = ch & 31, c16 = inK & 16, sub8 = inK & 8;
          *reinterpret_cast<uint2*>(myX + (size_t)ks * 512 + go80_sw32(rl, c16) + sub8) = make_uint2(u0, u1);
        }
      }
      __syncwarp();
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) go80_ldsm4(xa[mt][ks], myXBase + (uint32_t)(ks * 512) + aLdOff);
      __syncwarp();
    }
  }

  // Load this lane's 4 row scales into registers before Phase 2 reuses smem.
  float rxs[2][2];
  rxs[0][0] = sRowScale[warp * 32 + g];
  rxs[0][1] = sRowScale[warp * 32 + g + 8];
  rxs[1][0] = sRowScale[warp * 32 + 16 + g];
  rxs[1][1] = sRowScale[warp * 32 + 16 + g + 8];
  __syncthreads();

  // Phase 2: IMMA.16832.S8 GEMM (BN=64, 4.00 IMMA/LDSM, zero LDSM(A), direct LDG/STG.128 residual add).
  const int pTid = (int)threadIdx.x, pLane = pTid & 31;
  const int rB = pTid >> 2, cB = (pTid & 3) * 16;
  const uint32_t dB0 = (uint32_t)go80_sw64(rB, cB);
  const int8_t* WBase = reinterpret_cast<const int8_t*>(packedW) + pTid * 16;
  const int bRow0 = (pLane & 7) + 8 * (pLane >> 4), bC16 = ((pLane >> 3) & 1) * 16;
  const uint32_t ldB0 = (uint32_t)go80_sw64(bRow0, bC16);
  const uint32_t ldB1 = (uint32_t)go80_sw64(bRow0, bC16 ^ 32);

  auto issueTileWhole = [&](int t, int st) {
    const uint32_t baseDst = smBase + (uint32_t)(st * (64 * Wd)) + dB0;
    const int8_t* baseSrc = WBase + (size_t)t * (64 * Wd);
#pragma unroll
    for (int kc = 0; kc < KC; ++kc) {
      go80_cp16(baseDst + (uint32_t)(kc * 4096), baseSrc + (size_t)kc * 4096, true);
      go80_cp16(baseDst + (uint32_t)(kc * 4096 + 2048), baseSrc + (size_t)kc * 4096 + 2048, true);
    }
    go80_cpCommit();
  };
  const int totalSteps = NT64 * KC;
  auto issueSlice = [&](int step) {
    if (step < totalSteps) {
      const uint32_t dst = smBase + (uint32_t)((step & 3) * 4096) + dB0;
      const int8_t* src = WBase + (size_t)step * 4096;
      go80_cp16(dst, src, true);
      go80_cp16(dst + 2048u, src + 2048, true);
    }
    go80_cpCommit();
  };

  if constexpr (WHOLE_K) {
    issueTileWhole(0, 0);
  } else {
    issueSlice(0);
    issueSlice(1);
    issueSlice(2);
  }

#pragma unroll 1
  for (int t = 0; t < NT64; ++t) {
    int acc[2][8][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[mt][nt][e] = 0;

    if constexpr (WHOLE_K) {
      const int st = t & 1;
      // Wait for tile t in slot `st` AND ensure all warps finished reading slot `st^1` from t-1
      // before issuing tile t+1 into slot `st^1` (overlapped with tile t's MMA + epilogue).
      go80_cpWait<0>();
      __syncthreads();
      if (t + 1 < NT64) issueTileWhole(t + 1, st ^ 1);
      const uint32_t tileBase = smBase + (uint32_t)(st * (64 * Wd));
#pragma unroll
      for (int kc = 0; kc < KC; ++kc) {
        const uint32_t sliceBase = tileBase + (uint32_t)(kc * 4096);
        uint32_t bf[2][4];
#pragma unroll
        for (int jh = 0; jh < 2; ++jh) {
          go80_ldsm4(bf[0], sliceBase + ldB0 + (uint32_t)((jh * 2 + 0) * 1024));
          go80_ldsm4(bf[1], sliceBase + ldB0 + (uint32_t)((jh * 2 + 1) * 1024));
#pragma unroll
          for (int jb = 0; jb < 2; ++jb) {
            const int j = jh * 2 + jb;
            go80_mmaS8(acc[0][2*j],   xa[0][2*kc], bf[jb][0], bf[jb][1]);
            go80_mmaS8(acc[0][2*j+1], xa[0][2*kc], bf[jb][2], bf[jb][3]);
            go80_mmaS8(acc[1][2*j],   xa[1][2*kc], bf[jb][0], bf[jb][1]);
            go80_mmaS8(acc[1][2*j+1], xa[1][2*kc], bf[jb][2], bf[jb][3]);
          }
        }
#pragma unroll
        for (int jh = 0; jh < 2; ++jh) {
          go80_ldsm4(bf[0], sliceBase + ldB1 + (uint32_t)((jh * 2 + 0) * 1024));
          go80_ldsm4(bf[1], sliceBase + ldB1 + (uint32_t)((jh * 2 + 1) * 1024));
#pragma unroll
          for (int jb = 0; jb < 2; ++jb) {
            const int j = jh * 2 + jb;
            go80_mmaS8(acc[0][2*j],   xa[0][2*kc+1], bf[jb][0], bf[jb][1]);
            go80_mmaS8(acc[0][2*j+1], xa[0][2*kc+1], bf[jb][2], bf[jb][3]);
            go80_mmaS8(acc[1][2*j],   xa[1][2*kc+1], bf[jb][0], bf[jb][1]);
            go80_mmaS8(acc[1][2*j+1], xa[1][2*kc+1], bf[jb][2], bf[jb][3]);
          }
        }
      }
    } else {
      const int stepBase = t * KC;
#pragma unroll
      for (int kc = 0; kc < KC; ++kc) {
        const int step = stepBase + kc;
        go80_cpWait<2>();
        __syncthreads();
        issueSlice(step + 3);
        const uint32_t sliceBase = smBase + (uint32_t)((step & 3) * 4096);
        uint32_t bf[2][4];
#pragma unroll
        for (int jh = 0; jh < 2; ++jh) {
          go80_ldsm4(bf[0], sliceBase + ldB0 + (uint32_t)((jh * 2 + 0) * 1024));
          go80_ldsm4(bf[1], sliceBase + ldB0 + (uint32_t)((jh * 2 + 1) * 1024));
#pragma unroll
          for (int jb = 0; jb < 2; ++jb) {
            const int j = jh * 2 + jb;
            go80_mmaS8(acc[0][2*j],   xa[0][2*kc], bf[jb][0], bf[jb][1]);
            go80_mmaS8(acc[0][2*j+1], xa[0][2*kc], bf[jb][2], bf[jb][3]);
            go80_mmaS8(acc[1][2*j],   xa[1][2*kc], bf[jb][0], bf[jb][1]);
            go80_mmaS8(acc[1][2*j+1], xa[1][2*kc], bf[jb][2], bf[jb][3]);
          }
        }
#pragma unroll
        for (int jh = 0; jh < 2; ++jh) {
          go80_ldsm4(bf[0], sliceBase + ldB1 + (uint32_t)((jh * 2 + 0) * 1024));
          go80_ldsm4(bf[1], sliceBase + ldB1 + (uint32_t)((jh * 2 + 1) * 1024));
#pragma unroll
          for (int jb = 0; jb < 2; ++jb) {
            const int j = jh * 2 + jb;
            go80_mmaS8(acc[0][2*j],   xa[0][2*kc+1], bf[jb][0], bf[jb][1]);
            go80_mmaS8(acc[0][2*j+1], xa[0][2*kc+1], bf[jb][2], bf[jb][3]);
            go80_mmaS8(acc[1][2*j],   xa[1][2*kc+1], bf[jb][0], bf[jb][1]);
            go80_mmaS8(acc[1][2*j+1], xa[1][2*kc+1], bf[jb][2], bf[jb][3]);
          }
        }
      }
    }

    const int eTid = (int)threadIdx.x, eWarp = eTid >> 5, eLane = eTid & 31;
    const int eG = eLane >> 2, eTig = eLane & 3;
    const size_t eRow0 = (size_t)blockIdx.x * 128;
    const float* wScale = reinterpret_cast<const float*>(packedW + (size_t)C * (size_t)Wd);
    const int cBase = t * 64;
    const int c0 = cBase + eTig * 8, c1 = cBase + 32 + eTig * 8;
    const unsigned nu = (unsigned)n, cru = (unsigned)chunkRows;

    auto mapOff = [&](size_t q) -> size_t {
      if constexpr (LAYOUT == LAYOUT_CONTIG) {
        return (r0 * (size_t)n + q) * (size_t)C;
      } else if constexpr (LAYOUT == LAYOUT_TR_CHUNK) {
        const unsigned qu = (unsigned)q, j = qu / cru, rr = qu - j * cru;
        return ((size_t)j * nu + (r0 + (size_t)rr)) * (size_t)C;
      } else {
        const unsigned qu = (unsigned)q, rr = qu / nu, j = qu - rr * nu;
        return ((size_t)j * nu + (r0 + (size_t)rr)) * (size_t)C;
      }
    };

    if constexpr (Wd <= 256) {
      auto emitHalf = [&](int cStart, int jOff) {
        const float4 wsA = __ldg(reinterpret_cast<const float4*>(wScale + cStart));
        const float4 wsB = __ldg(reinterpret_cast<const float4*>(wScale + cStart + 4));
        const float4 obA = outBias ? __ldg(reinterpret_cast<const float4*>(outBias + cStart)) : make_float4(0.f, 0.f, 0.f, 0.f);
        const float4 obB = outBias ? __ldg(reinterpret_cast<const float4*>(outBias + cStart + 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
        auto prod = [](int a, float xs, float ws) -> float {
          return a == 0 ? 0.f : (go80_fiW<Wd>(a) * (xs * ws));
        };
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          const size_t qA = eRow0 + (size_t)(eWarp * 32 + mt * 16 + eG);
          if (full || (qA < prs)) {
            const size_t offA = mapOff(qA) + (size_t)cStart;
            const uint4 pA = *reinterpret_cast<const uint4*>(pair + offA);
            const float xs = rxs[mt][0];
            const float2 p0 = go80_ld2f<PT>(reinterpret_cast<const PT*>(&pA.x));
            const float2 p1 = go80_ld2f<PT>(reinterpret_cast<const PT*>(&pA.y));
            const float2 p2 = go80_ld2f<PT>(reinterpret_cast<const PT*>(&pA.z));
            const float2 p3 = go80_ld2f<PT>(reinterpret_cast<const PT*>(&pA.w));
            uint4 out;
            out.x = go80_pack2<PT>(p0.x + prod(acc[mt][jOff+0][0], xs, wsA.x) + obA.x,
                                   p0.y + prod(acc[mt][jOff+0][1], xs, wsA.y) + obA.y);
            out.y = go80_pack2<PT>(p1.x + prod(acc[mt][jOff+1][0], xs, wsA.z) + obA.z,
                                   p1.y + prod(acc[mt][jOff+1][1], xs, wsA.w) + obA.w);
            out.z = go80_pack2<PT>(p2.x + prod(acc[mt][jOff+2][0], xs, wsB.x) + obB.x,
                                   p2.y + prod(acc[mt][jOff+2][1], xs, wsB.y) + obB.y);
            out.w = go80_pack2<PT>(p3.x + prod(acc[mt][jOff+3][0], xs, wsB.z) + obB.z,
                                   p3.y + prod(acc[mt][jOff+3][1], xs, wsB.w) + obB.w);
            *reinterpret_cast<uint4*>(pair + offA) = out;
          }
          const size_t qB = qA + 8;
          if (full || (qB < prs)) {
            const size_t offB = mapOff(qB) + (size_t)cStart;
            const uint4 pB = *reinterpret_cast<const uint4*>(pair + offB);
            const float xs = rxs[mt][1];
            const float2 p0 = go80_ld2f<PT>(reinterpret_cast<const PT*>(&pB.x));
            const float2 p1 = go80_ld2f<PT>(reinterpret_cast<const PT*>(&pB.y));
            const float2 p2 = go80_ld2f<PT>(reinterpret_cast<const PT*>(&pB.z));
            const float2 p3 = go80_ld2f<PT>(reinterpret_cast<const PT*>(&pB.w));
            uint4 out;
            out.x = go80_pack2<PT>(p0.x + prod(acc[mt][jOff+0][2], xs, wsA.x) + obA.x,
                                   p0.y + prod(acc[mt][jOff+0][3], xs, wsA.y) + obA.y);
            out.y = go80_pack2<PT>(p1.x + prod(acc[mt][jOff+1][2], xs, wsA.z) + obA.z,
                                   p1.y + prod(acc[mt][jOff+1][3], xs, wsA.w) + obA.w);
            out.z = go80_pack2<PT>(p2.x + prod(acc[mt][jOff+2][2], xs, wsB.x) + obB.x,
                                   p2.y + prod(acc[mt][jOff+2][3], xs, wsB.y) + obB.y);
            out.w = go80_pack2<PT>(p3.x + prod(acc[mt][jOff+3][2], xs, wsB.z) + obB.z,
                                   p3.y + prod(acc[mt][jOff+3][3], xs, wsB.w) + obB.w);
            *reinterpret_cast<uint4*>(pair + offB) = out;
          }
        }
      };
      emitHalf(c0, 0);
      emitHalf(c1, 4);
    } else {
      auto emitPair = [&](int mt) {
        const size_t qA = eRow0 + (size_t)(eWarp * 32 + mt * 16 + eG);
        const size_t qB = qA + 8;
        const bool okA = full || (qA < prs);
        const bool okB = full || (qB < prs);
        const size_t offA = okA ? mapOff(qA) : 0;
        const size_t offB = okB ? mapOff(qB) : 0;
        // Prefetch all 4 16-byte loads (2 full 128-byte cache lines) in flight together.
        const uint4 pA0 = okA ? *reinterpret_cast<const uint4*>(pair + offA + (size_t)c0) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 pA1 = okA ? *reinterpret_cast<const uint4*>(pair + offA + (size_t)c1) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 pB0 = okB ? *reinterpret_cast<const uint4*>(pair + offB + (size_t)c0) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 pB1 = okB ? *reinterpret_cast<const uint4*>(pair + offB + (size_t)c1) : make_uint4(0u, 0u, 0u, 0u);
        auto prod = [](int a, float x, float w) -> float {
          return a == 0 ? 0.f : (go80_fiW<Wd>(a) * (x * w));
        };
        const float4 ws0A = __ldg(reinterpret_cast<const float4*>(wScale + c0));
        const float4 ws0B = __ldg(reinterpret_cast<const float4*>(wScale + c0 + 4));
        const float4 ob0A = outBias ? __ldg(reinterpret_cast<const float4*>(outBias + c0)) : make_float4(0.f, 0.f, 0.f, 0.f);
        const float4 ob0B = outBias ? __ldg(reinterpret_cast<const float4*>(outBias + c0 + 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
        if (okA) {
          const float xs = rxs[mt][0];
          const float2 f0 = go80_ld2f<PT>(reinterpret_cast<const PT*>(&pA0.x));
          const float2 f1 = go80_ld2f<PT>(reinterpret_cast<const PT*>(&pA0.y));
          const float2 f2 = go80_ld2f<PT>(reinterpret_cast<const PT*>(&pA0.z));
          const float2 f3 = go80_ld2f<PT>(reinterpret_cast<const PT*>(&pA0.w));
          uint4 out;
          out.x = go80_pack2<PT>(f0.x + prod(acc[mt][0][0], xs, ws0A.x) + ob0A.x,
                                 f0.y + prod(acc[mt][0][1], xs, ws0A.y) + ob0A.y);
          out.y = go80_pack2<PT>(f1.x + prod(acc[mt][1][0], xs, ws0A.z) + ob0A.z,
                                 f1.y + prod(acc[mt][1][1], xs, ws0A.w) + ob0A.w);
          out.z = go80_pack2<PT>(f2.x + prod(acc[mt][2][0], xs, ws0B.x) + ob0B.x,
                                 f2.y + prod(acc[mt][2][1], xs, ws0B.y) + ob0B.y);
          out.w = go80_pack2<PT>(f3.x + prod(acc[mt][3][0], xs, ws0B.z) + ob0B.z,
                                 f3.y + prod(acc[mt][3][1], xs, ws0B.w) + ob0B.w);
          *reinterpret_cast<uint4*>(pair + offA + (size_t)c0) = out;
        }
        if (okB) {
          const float xs = rxs[mt][1];
          const float2 f0 = go80_ld2f<PT>(reinterpret_cast<const PT*>(&pB0.x));
          const float2 f1 = go80_ld2f<PT>(reinterpret_cast<const PT*>(&pB0.y));
          const float2 f2 = go80_ld2f<PT>(reinterpret_cast<const PT*>(&pB0.z));
          const float2 f3 = go80_ld2f<PT>(reinterpret_cast<const PT*>(&pB0.w));
          uint4 out;
          out.x = go80_pack2<PT>(f0.x + prod(acc[mt][0][2], xs, ws0A.x) + ob0A.x,
                                 f0.y + prod(acc[mt][0][3], xs, ws0A.y) + ob0A.y);
          out.y = go80_pack2<PT>(f1.x + prod(acc[mt][1][2], xs, ws0A.z) + ob0A.z,
                                 f1.y + prod(acc[mt][1][3], xs, ws0A.w) + ob0A.w);
          out.z = go80_pack2<PT>(f2.x + prod(acc[mt][2][2], xs, ws0B.x) + ob0B.x,
                                 f2.y + prod(acc[mt][2][3], xs, ws0B.y) + ob0B.y);
          out.w = go80_pack2<PT>(f3.x + prod(acc[mt][3][2], xs, ws0B.z) + ob0B.z,
                                 f3.y + prod(acc[mt][3][3], xs, ws0B.w) + ob0B.w);
          *reinterpret_cast<uint4*>(pair + offB + (size_t)c0) = out;
        }
        const float4 ws1A = __ldg(reinterpret_cast<const float4*>(wScale + c1));
        const float4 ws1B = __ldg(reinterpret_cast<const float4*>(wScale + c1 + 4));
        const float4 ob1A = outBias ? __ldg(reinterpret_cast<const float4*>(outBias + c1)) : make_float4(0.f, 0.f, 0.f, 0.f);
        const float4 ob1B = outBias ? __ldg(reinterpret_cast<const float4*>(outBias + c1 + 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
        if (okA) {
          const float xs = rxs[mt][0];
          const float2 f0 = go80_ld2f<PT>(reinterpret_cast<const PT*>(&pA1.x));
          const float2 f1 = go80_ld2f<PT>(reinterpret_cast<const PT*>(&pA1.y));
          const float2 f2 = go80_ld2f<PT>(reinterpret_cast<const PT*>(&pA1.z));
          const float2 f3 = go80_ld2f<PT>(reinterpret_cast<const PT*>(&pA1.w));
          uint4 out;
          out.x = go80_pack2<PT>(f0.x + prod(acc[mt][4][0], xs, ws1A.x) + ob1A.x,
                                 f0.y + prod(acc[mt][4][1], xs, ws1A.y) + ob1A.y);
          out.y = go80_pack2<PT>(f1.x + prod(acc[mt][5][0], xs, ws1A.z) + ob1A.z,
                                 f1.y + prod(acc[mt][5][1], xs, ws1A.w) + ob1A.w);
          out.z = go80_pack2<PT>(f2.x + prod(acc[mt][6][0], xs, ws1B.x) + ob1B.x,
                                 f2.y + prod(acc[mt][6][1], xs, ws1B.y) + ob1B.y);
          out.w = go80_pack2<PT>(f3.x + prod(acc[mt][7][0], xs, ws1B.z) + ob1B.z,
                                 f3.y + prod(acc[mt][7][1], xs, ws1B.w) + ob1B.w);
          *reinterpret_cast<uint4*>(pair + offA + (size_t)c1) = out;
        }
        if (okB) {
          const float xs = rxs[mt][1];
          const float2 f0 = go80_ld2f<PT>(reinterpret_cast<const PT*>(&pB1.x));
          const float2 f1 = go80_ld2f<PT>(reinterpret_cast<const PT*>(&pB1.y));
          const float2 f2 = go80_ld2f<PT>(reinterpret_cast<const PT*>(&pB1.z));
          const float2 f3 = go80_ld2f<PT>(reinterpret_cast<const PT*>(&pB1.w));
          uint4 out;
          out.x = go80_pack2<PT>(f0.x + prod(acc[mt][4][2], xs, ws1A.x) + ob1A.x,
                                 f0.y + prod(acc[mt][4][3], xs, ws1A.y) + ob1A.y);
          out.y = go80_pack2<PT>(f1.x + prod(acc[mt][5][2], xs, ws1A.z) + ob1A.z,
                                 f1.y + prod(acc[mt][5][3], xs, ws1A.w) + ob1A.w);
          out.z = go80_pack2<PT>(f2.x + prod(acc[mt][6][2], xs, ws1B.x) + ob1B.x,
                                 f2.y + prod(acc[mt][6][3], xs, ws1B.y) + ob1B.y);
          out.w = go80_pack2<PT>(f3.x + prod(acc[mt][7][2], xs, ws1B.z) + ob1B.z,
                                 f3.y + prod(acc[mt][7][3], xs, ws1B.w) + ob1B.w);
          *reinterpret_cast<uint4*>(pair + offB + (size_t)c1) = out;
        }
      };
      emitPair(0);
      emitPair(1);
    }
  }
  go80_cpWait<0>();
#else
  (void)O; (void)packedW; (void)outBias; (void)pair; (void)C; (void)n; (void)r0; (void)chunkRows; (void)prs;
  __trap();
#endif
}
#else
;
#endif

// ============================================================================
// HOST DISPATCH & HELD-POOL WEIGHT CACHE (CUDA-12.8 explicit types, graph-safe)
// ============================================================================
#ifndef LF_GRIDOUT80_STANDALONE

#if LF_GRIDOUT80_I8 || LF_GRIDOUT80_I8_SM89
inline bool supportedWd(int Wd) {
  return Wd == 256 || Wd == 320 || Wd == 384 || Wd == 448 || Wd == 512;
}

inline int deviceSms() {
  static LF_TLS int sms = 0;
  if (!sms) {
    int dev = 0, v = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev));
    sms = v;
  }
  return sms;
}

inline bool eligibleAmpereCard() {
  static LF_TLS int ok = -1;
  if (ok < 0) {
    const int cc = ccOf();
    ok = (bf16Kernels() && ((LF_GRIDOUT80_I8 && cc >= 80 && cc < 89) || (LF_GRIDOUT80_I8_SM89 && cc == 89))) ? 1 : 0;
  }
  return ok == 1;
}

inline bool allocHeldPack(uint8_t*& p, size_t bytes, bool& fromPool) {
  p = nullptr;
  fromPool = false;
  ++MEM_GEN;
  cudaError_t e = cudaMallocFromPoolAsync(&p, bytes, heldPool(), STREAM);
  if (e != cudaSuccess) {
    cudaGetLastError();
    trimPool();
    e = cudaMallocFromPoolAsync(&p, bytes, heldPool(), STREAM);
  }
  if (e == cudaSuccess) { fromPool = true; return true; }
  cudaGetLastError();
  if (keptMalloc(&p, bytes) == cudaSuccess) { fromPool = false; return true; }
  cudaGetLastError();
  p = nullptr;
  return false;
}

struct PackCache {
  uint8_t* slab = nullptr;
  size_t   slabBytes = 0;
  bool     fromPool = false;
  std::map<std::tuple<const half*, int, int>, const uint8_t*> entries;
  bool     hooked = false;

  void evict() {
    if (slab) {
      if (fromPool) {
        CK(cudaFreeAsync(slab, STREAM));
        CK(cudaStreamSynchronize(STREAM));
      } else {
        CK(lfDeviceSynchronize());
        CK(lfFree(slab));
      }
      slab = nullptr;
      ++MEM_GEN;
    }
    slabBytes = 0;
    fromPool = false;
    entries.clear();
  }

  void ensureHook() {
    if (hooked) return;
    FORGET_HOOKS.push_back([this] { evict(); });
    hooked = true;
  }
};
inline LF_TLS PackCache CACHE;

// Upfront all-or-none admission for wide gridAttention outputProjection INT8 packs across all
// eligible C >= LF_GRIDOUT80_MIN_C blocks in M.index. Re-asks lever("gridout80.i8", extra) once
// per trunk (counting any resident slab as held so a warm server matches a cold process identically),
// evicts the slab with ++MEM_GEN on decline, allocates ONE contiguous heldPool() slab (matching
// #586 RESIDENT_CACHE_BYTES accounting, with non-fatal keptMalloc fallback), and declines uniformly
// if any eligible block's half mirror is cold.
inline bool admitGridOut() {
  CACHE.ensureHook();
  auto lit = LEVERS.find("gridout80.i8");
  if (lit != LEVERS.end() && lit->second.decided)
    return lit->second.taken && CACHE.slab != nullptr;
  if (capturingNow()) return false;

  auto isWarmHalf = [](const std::string& k) -> bool {
    if (WH.count(k)) return true;
    auto it = M.index.find(k);
    if (it == M.index.end()) return false;
    const Entry& e = it->second;
    if (e.seg < 0 || e.seg >= (int)M.segs.size()) return false;
    const Segment& s = M.segs[e.seg];
    const auto& hm = s.halfMirrors;
    auto mit = hm.find(halfGroup(k));
    if (mit == hm.end() || mit->second == nullptr || !WH_AT.count(k)) return false;
    auto wfit = WF.find(k);
    if (wfit != WF.end()) {
      if (!s.device || e.devOffset == Model::DROPPED || wfit->second != s.device + e.devOffset)
        return false;
    }
    return true;
  };

  auto declineAll = []() -> bool {
    CACHE.evict();
    LEVERS["gridout80.i8"].decided = true;
    LEVERS["gridout80.i8"].taken = false;
    if (LEVERS["gridout80.i8"].phase.empty()) LEVERS["gridout80.i8"].phase = MEM_PHASE;
    return false;
  };

  struct BlockSpec {
    const half* Wo = nullptr;
    int Wd = 0;
    int C = 0;
  };
  std::vector<BlockSpec> specs;
  std::set<std::tuple<const half*, int, int>> seen;
  const bool msaFree = M.flag("trunk.dialect.msaFree");
  static const std::string kSuf1 = ".pairAttention1.outputProjection";
  static const std::string kSuf2 = ".pairAttention2.outputProjection";
  static const std::string kWout = ".outputProjection";

  for (const auto& kv : M.index) {
    const std::string& woutName = kv.first;
    if (!weightOnDevice(woutName, kv.second)) continue;
    const bool m1 = woutName.size() > kSuf1.size() &&
                    woutName.compare(woutName.size() - kSuf1.size(), kSuf1.size(), kSuf1) == 0;
    const bool m2 = !m1 && woutName.size() > kSuf2.size() &&
                    woutName.compare(woutName.size() - kSuf2.size(), kSuf2.size(), kSuf2) == 0;
    if (!m1 && !m2) continue;
    const std::string pre = woutName.substr(0, woutName.size() - kWout.size());
    if (msaFree && pre.compare(0, 16, "trunk.msaBlocks.") == 0) continue;
    if (hasW(pre + ".outputProjectionTransposed")) continue;
    if (!M.has(pre + ".heads") || !M.has(pre + ".dimension")) continue;
    const int Wd = (int)M.meta(pre + ".heads") * (int)M.meta(pre + ".dimension");
    if (!supportedWd(Wd)) continue;
    const size_t wLen = lenW(woutName);
    if (wLen == 0 || (wLen % (size_t)Wd) != 0) continue;
    const size_t cSz = wLen / (size_t)Wd;
    if (cSz < (size_t)LF_GRIDOUT80_MIN_C || cSz > (size_t)INT_MAX) continue;
    const int C = (int)cSz;
    if ((C & 63) != 0) continue;
    if (isDeadGridAttention(pre)) continue;
    // All-or-none: if any eligible wide block has a cold half mirror, decline uniformly
    // instead of triggering a cold segmentHalf() allocation or running a mixed INT8/BF16 trunk.
    if (!isWarmHalf(woutName)) return declineAll();
    const half* Wo = Wh(woutName);
    if (!Wo) return declineAll();
    auto key = std::make_tuple(Wo, Wd, C);
    if (seen.insert(key).second) specs.push_back({ Wo, Wd, C });
  }

  if (specs.empty()) return declineAll();

  size_t totalBytes = 0;
  for (const auto& s : specs) totalBytes += packedWBytes(s.Wd, s.C);
  const size_t heldBytes = CACHE.slab ? CACHE.slabBytes : 0;
  const size_t extra = totalBytes > heldBytes ? totalBytes - heldBytes : 0;
  if (!lever("gridout80.i8", extra)) {
    CACHE.evict();
    return false;
  }

  bool reuse = (CACHE.slab != nullptr && CACHE.slabBytes == totalBytes && CACHE.entries.size() == specs.size());
  if (reuse) {
    for (const auto& s : specs) {
      if (!CACHE.entries.count(std::make_tuple(s.Wo, s.Wd, s.C))) { reuse = false; break; }
    }
  }
  if (reuse) return true;

  CACHE.evict();
  uint8_t* slab = nullptr;
  bool fromPool = false;
  if (!allocHeldPack(slab, totalBytes, fromPool)) return declineAll();

  size_t off = 0;
  for (const auto& s : specs) {
    uint8_t* dst = slab + off;
    off += packedWBytes(s.Wd, s.C);
    switch (s.Wd) {
      case 256: packGout80I8K<256><<<(unsigned)s.C, 256, 0, STREAM>>>(s.Wo, s.C, dst); break;
      case 320: packGout80I8K<320><<<(unsigned)s.C, 320, 0, STREAM>>>(s.Wo, s.C, dst); break;
      case 384: packGout80I8K<384><<<(unsigned)s.C, 384, 0, STREAM>>>(s.Wo, s.C, dst); break;
      case 448: packGout80I8K<448><<<(unsigned)s.C, 448, 0, STREAM>>>(s.Wo, s.C, dst); break;
      case 512: packGout80I8K<512><<<(unsigned)s.C, 512, 0, STREAM>>>(s.Wo, s.C, dst); break;
      default: break;
    }
    CACHE.entries[std::make_tuple(s.Wo, s.Wd, s.C)] = dst;
  }
  pdlMarkPack();
  CACHE.slab = slab;
  CACHE.slabBytes = totalBytes;
  CACHE.fromPool = fromPool;
  return true;
}

template <int Wd, int LAYOUT, bool WHOLE_K, bool O_IS_HALF>
inline bool ensureAttr() {
  constexpr size_t smem = i8Smem<Wd, WHOLE_K>();
  static LF_TLS int state = 0; // 0 = unchecked, 1 = ready, -1 = unavailable
  if (state == 0) {
    if (capturingNow()) return false;
    if (!smHolds(1, smem)) { state = -1; return false; }
    const int needPtx = (ccOf() == 89) ? 89 : 80;
    cudaFuncAttributes a{};
    cudaError_t err = cudaErrorInvalidDeviceFunction;
    if constexpr (O_IS_HALF) {
#if LF_PAIR_FP16
      err = cudaFuncGetAttributes(&a, (gridOutI8K80<Wd, half, half, LAYOUT, WHOLE_K>));
      if (err == cudaSuccess && a.ptxVersion >= needPtx)
        smemAttr((gridOutI8K80<Wd, half, half, LAYOUT, WHOLE_K>), (int)smem);
#else
      err = cudaFuncGetAttributes(&a, (gridOutI8K80<Wd, half, __nv_bfloat16, LAYOUT, WHOLE_K>));
      if (err == cudaSuccess && a.ptxVersion >= needPtx)
        smemAttr((gridOutI8K80<Wd, half, __nv_bfloat16, LAYOUT, WHOLE_K>), (int)smem);
#endif
    } else {
#if LF_PAIR_FP16
      err = cudaFuncGetAttributes(&a, (gridOutI8K80<Wd, half, half, LAYOUT, WHOLE_K>));
      if (err == cudaSuccess && a.ptxVersion >= needPtx)
        smemAttr((gridOutI8K80<Wd, half, half, LAYOUT, WHOLE_K>), (int)smem);
#else
      err = cudaFuncGetAttributes(&a, (gridOutI8K80<Wd, __nv_bfloat16, __nv_bfloat16, LAYOUT, WHOLE_K>));
      if (err == cudaSuccess && a.ptxVersion >= needPtx)
        smemAttr((gridOutI8K80<Wd, __nv_bfloat16, __nv_bfloat16, LAYOUT, WHOLE_K>), (int)smem);
#endif
    }
    if (err != cudaSuccess || a.ptxVersion < needPtx) {
      cudaGetLastError();
      state = -1;
      return false;
    }
    state = 1;
  }
  return state == 1;
}

template <int Wd, int LAYOUT, bool WHOLE_K, bool O_IS_HALF>
inline void launchKernel(const void* O, const uint8_t* pw, const float* outBias, float* pairRaw,
                         int C, int n, size_t r0, size_t chunkRows, size_t prs) {
  constexpr size_t smem = i8Smem<Wd, WHOLE_K>();
  const unsigned grid = (unsigned)((prs + 127) / 128);
  if constexpr (O_IS_HALF) {
#if LF_PAIR_FP16
    gridOutI8K80<Wd, half, half, LAYOUT, WHOLE_K><<<grid, 128, smem, STREAM>>>(
      reinterpret_cast<const half*>(O), pw, outBias, reinterpret_cast<half*>(pairRaw), C, n, r0, chunkRows, prs);
#else
    gridOutI8K80<Wd, half, __nv_bfloat16, LAYOUT, WHOLE_K><<<grid, 128, smem, STREAM>>>(
      reinterpret_cast<const half*>(O), pw, outBias, reinterpret_cast<__nv_bfloat16*>(pairRaw), C, n, r0, chunkRows, prs);
#endif
  } else {
#if LF_PAIR_FP16
    gridOutI8K80<Wd, half, half, LAYOUT, WHOLE_K><<<grid, 128, smem, STREAM>>>(
      reinterpret_cast<const half*>(O), pw, outBias, reinterpret_cast<half*>(pairRaw), C, n, r0, chunkRows, prs);
#else
    gridOutI8K80<Wd, __nv_bfloat16, __nv_bfloat16, LAYOUT, WHOLE_K><<<grid, 128, smem, STREAM>>>(
      reinterpret_cast<const __nv_bfloat16*>(O), pw, outBias, reinterpret_cast<__nv_bfloat16*>(pairRaw), C, n, r0, chunkRows, prs);
#endif
  }
}

template <int Wd, int LAYOUT, bool O_IS_HALF>
inline bool runTypedWidth(const std::string& pre, const void* O, const float* outBias, float* pairRaw,
                          int C, int n, size_t r0, size_t chunkRows, size_t prs) {
  bool useWhole = true;
  if constexpr (Wd >= 448) {
    useWhole = smHolds(i8MinBlocks<Wd>(), i8Smem<Wd, true>());
    const bool attrOk = useWhole ? ensureAttr<Wd, LAYOUT, true, O_IS_HALF>()
                                 : ensureAttr<Wd, LAYOUT, false, O_IS_HALF>();
    if (!attrOk) return false;
  } else {
    if (!ensureAttr<Wd, LAYOUT, true, O_IS_HALF>()) return false;
  }
  if (!admitGridOut()) return false;
  auto wit = WH.find(pre + ".outputProjection");
  if (wit == WH.end() || !wit->second) return false;
  auto cit = CACHE.entries.find(std::make_tuple(wit->second, Wd, C));
  if (cit == CACHE.entries.end() || !cit->second) return false;
  const uint8_t* pw = cit->second;
  if constexpr (Wd >= 448) {
    if (useWhole) launchKernel<Wd, LAYOUT, true,  O_IS_HALF>(O, pw, outBias, pairRaw, C, n, r0, chunkRows, prs);
    else          launchKernel<Wd, LAYOUT, false, O_IS_HALF>(O, pw, outBias, pairRaw, C, n, r0, chunkRows, prs);
  } else {
    launchKernel<Wd, LAYOUT, true, O_IS_HALF>(O, pw, outBias, pairRaw, C, n, r0, chunkRows, prs);
  }
  return true;
}
#endif  // LF_GRIDOUT80_I8 || LF_GRIDOUT80_I8_SM89

#if LF_TC5_GRIDOUT_WIDE && defined(LF_AF3_MAIN_TU) && !LF_PAIR_FP16 && !defined(LF_GRIDOUT80_STANDALONE)
inline bool wideMap(CUtensorMap& map, bool isHalf, const void* ptr, unsigned C, unsigned rows, unsigned tile) {
  const cuuint64_t shape[] = {C, rows}, pitch[] = {2u * C};
  const cuuint32_t box[] = {64, tile}, step[] = {1, 1};
  const auto type = isHalf ? CU_TENSOR_MAP_DATA_TYPE_FLOAT16 : CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
  return tc5opt::encoder()(&map, type, 2, const_cast<void*>(ptr), shape, pitch, box, step,
                         CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                         CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

// Wh and Wbf own the allocations. Cache only the validated descriptor and launch capacity.
// A hit during capture never calls either mirror builder or changes function attributes.
struct WideWeight {
  CUtensorMap map;
  int device, width, clusters;
};

template <bool O_IS_HALF>
inline const WideWeight* wideWeight(const std::string& pre, int C) {
  static LF_TLS std::map<std::string, WideWeight> cache;
  static LF_TLS bool hooked = false;
  int dev;
  if (cudaPeekAtLastError() != cudaSuccess || !tc5opt::probe(cudaGetDevice(&dev))) return nullptr;
  auto it = cache.find(pre);
  if (it != cache.end() && it->second.device == dev && it->second.width == C) return &it->second;
  cudaStreamCaptureStatus status;
  if (!tc5opt::probe(cudaStreamIsCapturing(STREAM, &status)) ||
      status != cudaStreamCaptureStatusNone || !tc5opt::encoder()) return nullptr;
  const std::string name = pre + ".outputProjection";
  if (hasW(pre + ".outputProjectionTransposed") || !hasW(name) || lenW(name) != (size_t)C * C) return nullptr;
  const int clusters = tc5gridout::configure(C, O_IS_HALF);
  if (!clusters) return nullptr;
  const void* w = O_IS_HALF ? (const void*)Wh(name) : (const void*)Wbf(name);
  WideWeight entry{};
  if (!w || ((uintptr_t)w & 15u) || !wideMap(entry.map, O_IS_HALF, w, C, C, 64)) return nullptr;
  entry.device = dev;
  entry.width = C;
  entry.clusters = clusters;
  if (!hooked) {
    FORGET_HOOKS.push_back([] { cache.clear(); });
    hooked = true;
  }
  return &cache.insert_or_assign(pre, entry).first->second;
}

template <bool O_IS_HALF>
inline bool wideRun(int layout, const std::string& pre, const void* O, const float* outBias, float* pairRaw,
                    int Wd, int C, int n, size_t r0, size_t chunkRows, size_t prs) {
  // All seven sites are inside gridAttention<half> (its constexpr fast arm).
  // The scatter fallback uses grid.out16 without bias and grid.out (FP32) with bias.
  if (proc().f32 || !PAIR16 || Wd != C || (C != 256 && C != 320 && C != 384)) return false;
  if (!O || !pairRaw || (((uintptr_t)O | (uintptr_t)pairRaw | (uintptr_t)outBias) & 15u)) return false;
  if (n <= 0 || r0 >= (size_t)n || !chunkRows || chunkRows > (size_t)n - r0 ||
      prs != chunkRows * n || prs > INT_MAX || (size_t)n * n > SIZE_MAX / (2u * C)) return false;
  const WideWeight* w = wideWeight<O_IS_HALF>(pre, C);
  if (!w) return false;
  tc5gridout::Params p{};
  if (!wideMap(p.x, O_IS_HALF, O, C, (unsigned)prs, 128)) return false;
  p.w = w->map;
  p.pair = reinterpret_cast<__nv_bfloat16*>(pairRaw);
  p.bias = outBias;
  p.n = n;
  p.first = (unsigned)r0;
  p.rows = (unsigned)chunkRows;
  p.count = (unsigned)prs;
  p.layout = layout;
  tc5opt::check(tc5gridout::launch(p, C, O_IS_HALF, w->clusters, STREAM), "tc5gridout launch");
  return true;
}
#endif

template <int LAYOUT, bool O_IS_HALF>
inline bool tryRun(const std::string& pre, const void* O, const float* outBias, float* pairRaw,
                   int Wd, int C, int n, size_t r0, size_t chunkRows, size_t prs) {
#if LF_TC5_GRIDOUT_WIDE && defined(LF_AF3_MAIN_TU) && !LF_PAIR_FP16 && !defined(LF_GRIDOUT80_STANDALONE)
  static_assert(LAYOUT_CONTIG == 0 && LAYOUT_TR_CHUNK == 1 && LAYOUT_TR_SCATTER == 2);
  static_assert(LAYOUT >= LAYOUT_CONTIG && LAYOUT <= LAYOUT_TR_SCATTER);
  if (ccOf() == 100)
    return wideRun<O_IS_HALF>(LAYOUT, pre, O, outBias, pairRaw, Wd, C, n, r0, chunkRows, prs);
#endif
#if LF_GRIDOUT80_I8 || LF_GRIDOUT80_I8_SM89
  const bool modeOk = (ccOf() == 89) ? (LF_GRIDOUT80_I8_SM89 && fp8Tensor() && lfmath::allowApprox())
                                     : (LF_GRIDOUT80_I8 && int8Asked());
  if (!eligibleAmpereCard() || !modeOk || !PAIR16) return false;
  if (!supportedWd(Wd) || C < LF_GRIDOUT80_MIN_C || C <= 0 || (C & 63) != 0) return false;
  if (n <= 0 || prs == 0 || prs > (size_t)UINT32_MAX) return false;
  if constexpr (LAYOUT == LAYOUT_TR_CHUNK) {
    if (chunkRows == 0 || chunkRows > (size_t)UINT32_MAX) return false;
  }
  if (hasW(pre + ".outputProjectionTransposed")) return false;
  if (lenW(pre + ".outputProjection") != (size_t)Wd * (size_t)C) return false;
  if ((((uintptr_t)O | (uintptr_t)pairRaw | (uintptr_t)outBias) & 15u) != 0) return false;
  const int minB = (Wd <= 256) ? 3 : 2;
  // (asked of the whole pass, not of this chunk: a short last chunk takes the arithmetic of the others, so a fold's result
  // does not hang on how many rows a chunk holds)
  if (((size_t)n * n + 127) / 128 < (size_t)deviceSms() * (size_t)minB) {
    // Re-ask lever on a warm server even if this pass is small so a tight job evicts any stale slab.
    if (CACHE.slab != nullptr && !LEVERS.count("gridout80.i8") && !capturingNow()) admitGridOut();
    return false;
  }
  switch (Wd) {
    case 256: return runTypedWidth<256, LAYOUT, O_IS_HALF>(pre, O, outBias, pairRaw, C, n, r0, chunkRows, prs);
    case 320: return runTypedWidth<320, LAYOUT, O_IS_HALF>(pre, O, outBias, pairRaw, C, n, r0, chunkRows, prs);
    case 384: return runTypedWidth<384, LAYOUT, O_IS_HALF>(pre, O, outBias, pairRaw, C, n, r0, chunkRows, prs);
    case 448: return runTypedWidth<448, LAYOUT, O_IS_HALF>(pre, O, outBias, pairRaw, C, n, r0, chunkRows, prs);
    case 512: return runTypedWidth<512, LAYOUT, O_IS_HALF>(pre, O, outBias, pairRaw, C, n, r0, chunkRows, prs);
    default:  return false;
  }
#else
  (void)pre; (void)O; (void)outBias; (void)pairRaw;
  (void)Wd; (void)C; (void)n; (void)r0; (void)chunkRows; (void)prs;
  return false;
#endif
}

#endif  // LF_GRIDOUT80_STANDALONE

}  // namespace gridout80
