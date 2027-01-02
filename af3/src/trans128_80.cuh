// Single-kernel fused C=128 SwiGLU pair transition using INT8 IMMA.
// Computes x += SwiGLU(LN(x) W1) W2 in-place with zero extra HBM passes and zero intermediate SMEM spill:
//   1. Vectorized LayerNorm -> dynamic per-row int8 directly into warp-local SMEM -> ldmatrix into xa[4][4].
//   2. W1a/W1b (128 -> 2*I) via mma.sync.aligned.m16n8k32.s8 in NC=64 macro-chunks (2x32-col interleaved
//      stages, zero ldmatrix.trans) with offline 0.5x folded into invWa for 2-op Half-Folded SiLU:
//      silu(a)*b = fmaf(a/2, tanh.approx.f32(a/2), a/2) * b.
//   3. Exact FP32 SwiGLU packed to BF16 in a 16 KB warp-private SMEM buffer (reused for prologue Xs_i8),
//      enabling both 2-stage prologue weight prefetch during LN and literal 0 B stack / 0 B spills at 128 regs
//      (2 CTAs/SM = 16 warps/SM on 164 KB sm_80 and 100 KB sm_86; 41.25 KB SMEM incl. 512 B invW2).
//   4. Quad-reduced per-row-per-64 dynamic int8 quantization (__byte_perm) -> direct m16n8k32 A-fragments
//      via offline kperm32 on W2 -> W2 IMMA (64 -> 128) -> FP32 accumulation -> direct 16 B vectorized
//      residual epilogue via offline nperm32 on W2 output columns (zero Os SMEM staging).
//
// LF_TRANS128_I8_SM80 enables Ampere with --fp8. LF_TRANS128_I8_EXT adds targets in their FP8 mode.
#pragma once
#include "kshard.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#ifndef __CUDACC_RTC__
#include <stddef.h>
#include <stdint.h>
#else
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef unsigned long long size_t;
#endif

#ifndef LF_TRANS128_I8_SM80
#define LF_TRANS128_I8_SM80 0      // (off: see grid128_80.cuh)
#endif

// With LF_TRANS128_I8_SM80, add 1 for Ada, 2 for SM120 and 4 for SM121.
#ifndef LF_TRANS128_I8_EXT
#define LF_TRANS128_I8_EXT 0
#endif
// Only a single digit expands to a second argument. An arithmetic range test accepts expressions.
#define LF_T128_MASK_0_ , 1
#define LF_T128_MASK_1_ , 1
#define LF_T128_MASK_2_ , 1
#define LF_T128_MASK_3_ , 1
#define LF_T128_MASK_4_ , 1
#define LF_T128_MASK_5_ , 1
#define LF_T128_MASK_6_ , 1
#define LF_T128_MASK_7_ , 1
#define LF_T128_SECOND(a, b, ...) b
#define LF_T128_CHECK(...) LF_T128_SECOND(__VA_ARGS__, 0, 0)
#define LF_T128_TOKEN(n) LF_T128_CHECK(LF_T128_MASK_##n##_)
#define LF_T128_VALID(n) LF_T128_TOKEN(n)
#if !LF_T128_VALID(LF_TRANS128_I8_EXT)
#error "LF_TRANS128_I8_EXT must be one decimal digit from 0 through 7"
#endif
#undef LF_T128_VALID
#undef LF_T128_TOKEN
#undef LF_T128_CHECK
#undef LF_T128_SECOND
#undef LF_T128_MASK_7_
#undef LF_T128_MASK_6_
#undef LF_T128_MASK_5_
#undef LF_T128_MASK_4_
#undef LF_T128_MASK_3_
#undef LF_T128_MASK_2_
#undef LF_T128_MASK_1_
#undef LF_T128_MASK_0_

#if defined(__CUDA_ARCH__) && ((__CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890) || \
    (LF_TRANS128_I8_SM80 && ((__CUDA_ARCH__ == 890 && (LF_TRANS128_I8_EXT & 1)) || \
                             (__CUDA_ARCH__ == 1200 && (LF_TRANS128_I8_EXT & 2)) || \
                             (__CUDA_ARCH__ == 1210 && (LF_TRANS128_I8_EXT & 4)))))
#define LF_TRANS128_I8_DEV 1
#else
#define LF_TRANS128_I8_DEV 0
#endif

namespace trans128_80 {

constexpr int C_DIM = 128;
constexpr int NC_MC = 64;
constexpr int WARPS = 8;
constexpr int NTH   = 32 * WARPS;                 // 256 threads/CTA
constexpr int R_CTA = 16 * WARPS;                 // 128 rows/CTA
constexpr uint32_t STG_BYTES = 64u * 128u + 64u * 4u;  // 8,448 B per ring stage (8,192 B int8 + 256 B invW)
constexpr size_t HSM_BYTES   = (size_t)WARPS * 2048u;  // 16,384 B (prologue Xs_i8 / main-loop BF16 h-stash)
constexpr size_t INVW2_BYTES = (size_t)C_DIM * sizeof(float);  // 512 B (resident invW2[128] for K-tile scaling)
constexpr size_t SMEM_BYTES  = (size_t)3u * STG_BYTES + HSM_BYTES + INVW2_BYTES;  // 42,240 B (41.25 KB -> 2 CTAs/SM)

__host__ __device__ constexpr size_t packedBytes(int I) {
  return (size_t)(I >> 6) * 3u * STG_BYTES + (size_t)C_DIM * sizeof(float);
}

template <class A, class B> struct IsSame { static constexpr bool value = false; };
template <class A> struct IsSame<A, A> { static constexpr bool value = true; };
template <int V> struct IntConst { static constexpr int value = V; };

__device__ __forceinline__ int t128_kperm32(int kPhys) {
  const int hi16 = kPhys >> 4;
  const int tig  = (kPhys >> 2) & 3;
  const int sub  = kPhys & 3;
  const int nt   = (hi16 << 1) + (sub >> 1);
  return (nt << 3) + (tig << 1) + (sub & 1);
}
__device__ __forceinline__ int t128_nperm32(int cPhys) {
  const int grp = cPhys & ~31;
  const int p   = cPhys & 31;
  const int nt  = p >> 3;
  const int tig = (p >> 1) & 3;
  return grp + (tig << 3) + (nt << 1) + (p & 1);
}
__device__ __forceinline__ int t128_sw128b(int r, int k16) { return r * 128 + ((k16 ^ (r & 7)) << 4); }
__device__ __forceinline__ int t128_sw64b(int r, int k16)  { return r * 64 + ((k16 ^ ((r >> 1) & 3)) << 4); }

__device__ __forceinline__ void t128_cp16(uint32_t dstSmem, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dstSmem), "l"(src) : "memory");
#else
  (void)dstSmem; (void)src; __trap();
#endif
}

__device__ __forceinline__ void t128_cpCommit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void t128_cpWait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ void t128_ldsm4(uint32_t (&r)[4], uint32_t smemAddr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smemAddr) : "memory");
#else
  (void)r; (void)smemAddr; __trap();
#endif
}

__device__ __forceinline__ void t128_mmaS8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)c; (void)a; (void)b0; (void)b1; __trap();
#endif
}

__device__ __forceinline__ void t128_mmaS8_0(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {0,0,0,0};"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)d; (void)a; (void)b0; (void)b1; __trap();
#endif
}

// Bit-exact int32 -> float for |n| <= 4,194,303 (max W1 dot = 128*127^2 = 2,064,512; W2 = 64*127^2 = 1,032,256).
// Avoids XU/SFU I2F contention with tanh.approx.f32.
__device__ __forceinline__ float t128_i2f(int n) {
  return __uint_as_float((uint32_t)(n + 0x400000) | 0x4B000000u) - 12582912.f;
}

// Fold invW2 into each K-tile partial; predicated PTX guards d == 0 (no 0 * Inf = NaN, no CFG explosion).
__device__ __forceinline__ float t128_fmaScaled(int d, float invH, float invW, float acc) {
  float out = acc;
  const float df = t128_i2f(d);
  const float s = invH * invW;
  asm("{ .reg .pred p; setp.ne.s32 p, %1, 0; @p fma.rn.f32 %0, %2, %3, %0; }"
      : "+f"(out) : "r"(d), "f"(df), "f"(s));
  return out;
}
__device__ __forceinline__ float2 t128_ldSmemF2(uint32_t addr) {
  float2 v;
  asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(v.x), "=f"(v.y) : "r"(addr) : "memory");
  return v;
}

// Half-Folded SiLU: given ha = 0.5 * a (0.5 folded offline into invWa), computes silu(a) = ha * (1 + tanh(ha)).
__device__ __forceinline__ float t128_siluHalf(float ha) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(ha));
  return fmaf(ha, t, ha);
}

// Round-to-nearest-even float -> int8x4 for |x| <= 127 via IEEE-754 magic bias + __byte_perm (0 XU/SFU ops).
__device__ __forceinline__ uint32_t t128_packS8x4(float a, float b, float c, float d) {
  const uint32_t b0 = __float_as_uint(a + 12582912.f);
  const uint32_t b1 = __float_as_uint(b + 12582912.f);
  const uint32_t b2 = __float_as_uint(c + 12582912.f);
  const uint32_t b3 = __float_as_uint(d + 12582912.f);
  return __byte_perm(__byte_perm(b0, b1, 0x0040), __byte_perm(b2, b3, 0x0040), 0x5410);
}

__device__ __forceinline__ uint32_t t128_packBf2(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
#else
  (void)a; (void)b; return 0u;
#endif
}

__device__ __forceinline__ float2 t128_bf2f(uint32_t u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
#else
  (void)u; return make_float2(0.f, 0.f);
#endif
}

template <class PT> __device__ __forceinline__ float4 t128_ld4(const PT* p, size_t off);
template <> __device__ __forceinline__ float4 t128_ld4<__nv_bfloat16>(const __nv_bfloat16* p, size_t off) {
  const uint2 u = *reinterpret_cast<const uint2*>(p + off);
  const float2 a = t128_bf2f(u.x), b = t128_bf2f(u.y);
  return make_float4(a.x, a.y, b.x, b.y);
}
template <> __device__ __forceinline__ float4 t128_ld4<half>(const half* p, size_t off) {
  const uint2 u = *reinterpret_cast<const uint2*>(p + off);
  const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
  const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
  return make_float4(a.x, a.y, b.x, b.y);
}
template <> __device__ __forceinline__ float4 t128_ld4<float>(const float* p, size_t off) {
  return *reinterpret_cast<const float4*>(p + off);
}

// ============================================================================
// Offline Per-Column Weight Packers (run once per layer, cached via keptMalloc)
// ============================================================================

// Pack W1 [128, 2*I] (cols 0..I-1 = W1a gate, cols I..2*I-1 = W1b value) into interleaved [nt=0..3][Wa 8, Wb 8][128 k]
// stages (2 stages per NC=64 macro-chunk) with per-column invWa (with 0.5x folded in) and invWb appended.
__global__ void packW1K(const half* __restrict__ W1, unsigned char* __restrict__ out, int I)
#if LF_OWN(4)
{
#if LF_TRANS128_I8_DEV
  const int gCol = (int)blockIdx.x;
  const int k = (int)threadIdx.x;
  const bool isB = (gCol >= I);
  const int col = isB ? (gCol - I) : gCol;
  const int mc = col >> 6, in64 = col & 63, sub = in64 >> 5, in32 = in64 & 31;
  const int nt = in32 >> 3, n8 = in32 & 7;

  const float w = __half2float(W1[(size_t)k * (size_t)(2 * I) + (size_t)gCol]);
  __shared__ float sm[128];
  sm[k] = fabsf(w);
  __syncthreads();
#pragma unroll
  for (int s = 64; s > 0; s >>= 1) {
    if (k < s) sm[k] = fmaxf(sm[k], sm[k + s]);
    __syncthreads();
  }
  const float mx = sm[0];
  const bool ok = (mx > 1e-30f) && isfinite(mx);
  const float sc = ok ? __fdiv_rn(127.f, mx) : 0.f;
  const float inv = ok ? (isB ? mx * (1.f / 127.f) : mx * (0.5f / 127.f)) : 0.f;

  unsigned char* const stg = out + ((size_t)mc * 3u + (size_t)sub) * STG_BYTES;
  const int r = nt * 16 + (isB ? 8 : 0) + n8;
  const float q = ok ? fminf(fmaxf(w * sc, -127.f), 127.f) : 0.f;
  stg[(size_t)r * 128u + (size_t)k] = (unsigned char)(signed char)__float2int_rn(q);
  if (k == 0) reinterpret_cast<float*>(stg + 64u * 128u)[(isB ? 32 : 0) + in32] = inv;
#else
  (void)W1; (void)out; (void)I;
#endif
}
#else
;
#endif

// Pack W2 [I, 128] into per-macro-chunk [128 c_phys][64 k_phys] int8 stages with offline nperm32 on output
// columns (contiguous 8-col direct uint4 epilogue) and kperm32 on K (direct m16n8k32 A-fragment packing),
// plus a 512 B per-column invW2[128] tail.
__global__ void packW2K(const half* __restrict__ W2, unsigned char* __restrict__ out, int I)
#if LF_OWN(4)
{
#if LF_TRANS128_I8_DEV
  const int cPhys = (int)blockIdx.x;
  const int cLog = t128_nperm32(cPhys);
  const int t = (int)threadIdx.x;

  __shared__ float sm[128];
  float mxLoc = 0.f;
  for (int ii = t; ii < I; ii += 128) mxLoc = fmaxf(mxLoc, fabsf(__half2float(W2[(size_t)ii * 128u + (size_t)cLog])));
  sm[t] = mxLoc;
  __syncthreads();
#pragma unroll
  for (int s = 64; s > 0; s >>= 1) {
    if (t < s) sm[t] = fmaxf(sm[t], sm[t + s]);
    __syncthreads();
  }
  const float mx = sm[0];
  const bool ok = (mx > 1e-30f) && isfinite(mx);
  const float sc = ok ? __fdiv_rn(127.f, mx) : 0.f;
  const float inv = ok ? mx * (1.f / 127.f) : 0.f;

  const int nMC = I >> 6;
  if (t < 64) {
    const int kBase = (t & ~31) + t128_kperm32(t & 31);
    for (int mc = 0; mc < nMC; ++mc) {
      const int kLog = mc * 64 + kBase;
      const float w = __half2float(W2[(size_t)kLog * 128u + (size_t)cLog]);
      unsigned char* const dst = out + ((size_t)mc * 3u + 2u) * STG_BYTES;
      const float q = ok ? fminf(fmaxf(w * sc, -127.f), 127.f) : 0.f;
      dst[(size_t)cPhys * 64u + (size_t)t] = (unsigned char)(signed char)__float2int_rn(q);
    }
  }
  if (t == 0) reinterpret_cast<float*>(out + (size_t)nMC * 3u * STG_BYTES)[cPhys] = inv;
#else
  (void)W2; (void)out; (void)I;
#endif
}
#else
;
#endif

// ============================================================================
// Fused C=128 Pair Transition Kernel (INT8 IMMA)
// ============================================================================
template <class PT>
__global__ void __launch_bounds__(256, 2)
trans128I8K(PT* __restrict__ x, const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
            const unsigned char* __restrict__ Wq, size_t rows, int I)
#if LF_OWN(4)
{
#if LF_TRANS128_I8_DEV
  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t sb = (uint32_t)__cvta_generic_to_shared(smem);
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3, m = lane >> 3;
  const size_t row0 = (size_t)blockIdx.x * (size_t)R_CTA;
  const int nMC = I >> 6;

  const uint32_t cpW1Off = (uint32_t)t128_sw128b(tid >> 3, tid & 7);
  const uint32_t cpW2Dst = sb + 2u * STG_BYTES + (uint32_t)t128_sw64b(tid >> 2, tid & 3);
  const uint32_t tid16   = (uint32_t)tid * 16u;

  auto issueW1 = [&](const unsigned char* src, uint32_t stBase) {
    t128_cp16(stBase + cpW1Off,         src + tid16);
    t128_cp16(stBase + cpW1Off + 4096u, src + tid16 + 4096u);
    if (tid < 16) t128_cp16(stBase + 8192u + tid16, src + 8192u + tid16);
    t128_cpCommit();
  };
  auto issueW2 = [&](const unsigned char* src) {
    t128_cp16(cpW2Dst,         src + tid16);
    t128_cp16(cpW2Dst + 4096u, src + tid16 + 4096u);
    t128_cpCommit();
  };

  // Prefetch mc=0 sub=0 and sub=1 into stages 0 and 1 concurrently with LayerNorm (Xs_i8 uses hSm at 3*STG_BYTES).
  // Also stage invW2[128] (512 B) once into SMEM at 3*STG_BYTES + HSM_BYTES for zero-spill K-tile scaling.
  if (tid < 128) {
    reinterpret_cast<float*>(smem + 3u * STG_BYTES + HSM_BYTES)[tid] =
        reinterpret_cast<const float*>(Wq + (size_t)nMC * 3u * STG_BYTES)[tid];
  }
  issueW1(Wq, sb);
  issueW1(Wq + STG_BYTES, sb + STG_BYTES);

  uint32_t xa[4][4];
  float invA = 0.f, invB = 0.f;
  {
    unsigned char* const warpSm = smem + 3u * STG_BYTES + (size_t)warp * 2048u;
    const float4 sc = *reinterpret_cast<const float4*>(lnScale + lane * 4);
    const float4 of = *reinterpret_cast<const float4*>(lnOffset + lane * 4);
    const int k16w = lane >> 2, wIn16 = lane & 3;
    for (int base = 0; base < 16; base += 4) {
      float4 v[4];
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const size_t r = row0 + (size_t)(warp * 16 + base + b);
        v[b] = (r < rows) ? t128_ld4<PT>(x, r * 128u + (size_t)(lane * 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
      }
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const int rl = base + b;
        const size_t r = row0 + (size_t)(warp * 16 + rl);
        float s = (v[b].x + v[b].y) + (v[b].z + v[b].w);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        const float mean = s * (1.f / 128.f);
        const float d0 = v[b].x - mean, d1 = v[b].y - mean, d2 = v[b].z - mean, d3 = v[b].w - mean;
        float q = (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
        const float rstd = rsqrtf(q * (1.f / 128.f) + 1e-5f);
        float y0 = (r < rows) ? fmaf(d0 * rstd, sc.x, of.x) : 0.f;
        float y1 = (r < rows) ? fmaf(d1 * rstd, sc.y, of.y) : 0.f;
        float y2 = (r < rows) ? fmaf(d2 * rstd, sc.z, of.z) : 0.f;
        float y3 = (r < rows) ? fmaf(d3 * rstd, sc.w, of.w) : 0.f;
        float mx = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        const bool ok = (mx > 1e-30f) && isfinite(mx);
        const float qs = ok ? __fdiv_rn(126.999f, mx) : 0.f;
        const float ir = ok ? mx * (1.f / 126.999f) : 0.f;
        if (rl == g)     invA = ir;
        if (rl == g + 8) invB = ir;
        *reinterpret_cast<uint32_t*>(warpSm + t128_sw128b(rl, k16w) + wIn16 * 4) =
            t128_packS8x4(y0 * qs, y1 * qs, y2 * qs, y3 * qs);
      }
    }
    __syncwarp();
    const uint32_t warpSb = sb + 3u * STG_BYTES + (uint32_t)warp * 2048u;
    const int rLd = lane & 15, k16Ld = lane >> 4;
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) t128_ldsm4(xa[ks], warpSb + (uint32_t)t128_sw128b(rLd, ks * 2 + k16Ld));
  }

  float acc[16][4];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;

  const int rB = (m >> 1) * 8 + (lane & 7), k16B = m & 1;
  const uint32_t w1Base = (uint32_t)t128_sw128b(rB, k16B);
  const uint32_t w2Base = sb + 2u * STG_BYTES + (uint32_t)t128_sw64b(rB, k16B);
  uint4* const hSm4 = reinterpret_cast<uint4*>(smem + 3u * STG_BYTES + (size_t)warp * 2048u);

  const unsigned char* mcPtr = Wq;
  const uint32_t invW2Sb = sb + 3u * STG_BYTES + (uint32_t)HSM_BYTES + (uint32_t)(tig * 8);
  for (int mc = 0; mc < nMC; ++mc, mcPtr += (size_t)3u * STG_BYTES) {
    float mxA = 0.f, mxB = 0.f;

    auto runSub = [&](uint32_t stBase, const float* invW, auto subIC) {
      constexpr int SUB = subIC.value;
      uint32_t prev0 = 0u, prev1 = 0u;
#if __CUDA_ARCH__ >= 1200
      // Limit W1 address and accumulator live ranges on SM12 at 128 registers.
      constexpr int ntUnroll = IsSame<PT, __nv_bfloat16>::value ? 4 : 2;
#pragma unroll ntUnroll
#else
#pragma unroll
#endif
      for (int nt = 0; nt < 4; ++nt) {
        int ha[4], hb[4];
        const uint32_t ntBase = stBase + w1Base + (uint32_t)nt * 2048u;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          uint32_t fb[4];
          t128_ldsm4(fb, ntBase ^ ((uint32_t)ks << 5));
          if (ks == 0) {
            t128_mmaS8_0(ha, xa[0], fb[0], fb[1]);
            t128_mmaS8_0(hb, xa[0], fb[2], fb[3]);
          } else {
            t128_mmaS8(ha, xa[ks], fb[0], fb[1]);
            t128_mmaS8(hb, xa[ks], fb[2], fb[3]);
          }
        }
        const int cn = nt * 8 + tig * 2;
        const float2 ia = *reinterpret_cast<const float2*>(invW + cn);
        const float2 ib = *reinterpret_cast<const float2*>(invW + 32 + cn);
        const float ha0 = t128_i2f(ha[0]) * (invA * ia.x), vb0 = t128_i2f(hb[0]) * (invA * ib.x);
        const float ha1 = t128_i2f(ha[1]) * (invA * ia.y), vb1 = t128_i2f(hb[1]) * (invA * ib.y);
        const float ha2 = t128_i2f(ha[2]) * (invB * ia.x), vb2 = t128_i2f(hb[2]) * (invB * ib.x);
        const float ha3 = t128_i2f(ha[3]) * (invB * ia.y), vb3 = t128_i2f(hb[3]) * (invB * ib.y);
        const float h0 = t128_siluHalf(ha0) * vb0, h1 = t128_siluHalf(ha1) * vb1;
        const float h2 = t128_siluHalf(ha2) * vb2, h3 = t128_siluHalf(ha3) * vb3;
        mxA = fmaxf(mxA, fmaxf(fabsf(h0), fabsf(h1)));
        mxB = fmaxf(mxB, fmaxf(fabsf(h2), fabsf(h3)));
        const uint32_t p0 = t128_packBf2(h0, h1), p1 = t128_packBf2(h2, h3);
        if ((nt & 1) == 0) {
          prev0 = p0;
          prev1 = p1;
        } else {
          hSm4[(SUB * 2 + (nt >> 1)) * 32 + lane] = make_uint4(prev0, p0, prev1, p1);
        }
      }
    };

    // Sub 0 (stage 0) -> prefetch current mc's W2 (stage 2).
    t128_cpWait<1>();
    __syncthreads();
    issueW2(mcPtr + (size_t)2u * STG_BYTES);
    runSub(sb, reinterpret_cast<const float*>(smem + 8192u), IntConst<0>{});

    // Sub 1 (stage 1) -> prefetch next mc's Sub 0 (stage 0).
    t128_cpWait<1>();
    __syncthreads();
    if (mc + 1 < nMC) issueW1(mcPtr + (size_t)3u * STG_BYTES, sb);
    runSub(sb + STG_BYTES, reinterpret_cast<const float*>(smem + STG_BYTES + 8192u), IntConst<1>{});

    // Quad-reduce dynamic per-row-per-64 SwiGLU max across tig = 0..3.
    mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 1));
    mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 2));
    mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 1));
    mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 2));
    const bool okA = (mxA > 1e-30f) && isfinite(mxA), okB = (mxB > 1e-30f) && isfinite(mxB);
    const float sA = okA ? __fdiv_rn(126.999f, mxA) : 0.f, sB = okB ? __fdiv_rn(126.999f, mxB) : 0.f;
    const float invH0 = okA ? mxA * (1.f / 126.999f) : 0.f, invH1 = okB ? mxB * (1.f / 126.999f) : 0.f;

    uint32_t pa[2][4];
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const uint4 q0 = hSm4[(sub * 2 + 0) * 32 + lane];
      const uint4 q1 = hSm4[(sub * 2 + 1) * 32 + lane];
      const float2 a0 = t128_bf2f(q0.x), a1 = t128_bf2f(q0.y), b0 = t128_bf2f(q0.z), b1 = t128_bf2f(q0.w);
      const float2 a2 = t128_bf2f(q1.x), a3 = t128_bf2f(q1.y), b2 = t128_bf2f(q1.z), b3 = t128_bf2f(q1.w);
      pa[sub][0] = t128_packS8x4(a0.x * sA, a0.y * sA, a1.x * sA, a1.y * sA);
      pa[sub][1] = t128_packS8x4(b0.x * sB, b0.y * sB, b1.x * sB, b1.y * sB);
      pa[sub][2] = t128_packS8x4(a2.x * sA, a2.y * sA, a3.x * sA, a3.y * sA);
      pa[sub][3] = t128_packS8x4(b2.x * sB, b2.y * sB, b3.x * sB, b3.y * sB);
    }

    // W2 (stage 2) -> prefetch next mc's Sub 1 (stage 1).
    if (mc + 1 < nMC) t128_cpWait<1>();
    else t128_cpWait<0>();
    __syncthreads();
    if (mc + 1 < nMC) issueW1(mcPtr + (size_t)4u * STG_BYTES, sb + STG_BYTES);

    uint32_t fb[2][4];
    t128_ldsm4(fb[0], w2Base);
#pragma unroll
    for (int et = 0; et < 16; et += 2) {
      int d0[4], d1[4];
      t128_ldsm4(fb[1], (w2Base + (uint32_t)et * 512u) ^ 32u);
      t128_mmaS8_0(d0, pa[0], fb[0][0], fb[0][1]);
      t128_mmaS8_0(d1, pa[0], fb[0][2], fb[0][3]);
      if (et + 2 < 16) t128_ldsm4(fb[0], w2Base + (uint32_t)(et + 2) * 512u);
      t128_mmaS8(d0, pa[1], fb[1][0], fb[1][1]);
      t128_mmaS8(d1, pa[1], fb[1][2], fb[1][3]);
      {
        const float2 iw0 = t128_ldSmemF2(invW2Sb + (uint32_t)(et * 32));
        acc[et][0]     = t128_fmaScaled(d0[0], invH0, iw0.x, acc[et][0]);
        acc[et][1]     = t128_fmaScaled(d0[1], invH0, iw0.y, acc[et][1]);
        acc[et][2]     = t128_fmaScaled(d0[2], invH1, iw0.x, acc[et][2]);
        acc[et][3]     = t128_fmaScaled(d0[3], invH1, iw0.y, acc[et][3]);
      }
      {
        const float2 iw1 = t128_ldSmemF2(invW2Sb + (uint32_t)((et + 1) * 32));
        acc[et + 1][0] = t128_fmaScaled(d1[0], invH0, iw1.x, acc[et + 1][0]);
        acc[et + 1][1] = t128_fmaScaled(d1[1], invH0, iw1.y, acc[et + 1][1]);
        acc[et + 1][2] = t128_fmaScaled(d1[2], invH1, iw1.x, acc[et + 1][2]);
        acc[et + 1][3] = t128_fmaScaled(d1[3], invH1, iw1.y, acc[et + 1][3]);
      }
    }
  }

  // Direct zero-SMEM residual epilogue (invW2 already folded into each K-tile partial).
  const size_t r0 = row0 + (size_t)(warp * 16 + g), r1 = r0 + 8u;
  if constexpr (sizeof(PT) == 2) {
    uint4 p0[4], p1[4];
    if (r0 < rows) {
#pragma unroll
      for (int grp = 0; grp < 4; ++grp) p0[grp] = *reinterpret_cast<const uint4*>(x + r0 * 128u + grp * 32 + tig * 8);
    }
    if (r1 < rows) {
#pragma unroll
      for (int grp = 0; grp < 4; ++grp) p1[grp] = *reinterpret_cast<const uint4*>(x + r1 * 128u + grp * 32 + tig * 8);
    }
#pragma unroll
    for (int grp = 0; grp < 4; ++grp) {
      if (r0 < rows) {
        const uint32_t ps[4] = {p0[grp].x, p0[grp].y, p0[grp].z, p0[grp].w};
        uint32_t os[4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const float a0 = acc[grp * 4 + nt][0], a1 = acc[grp * 4 + nt][1];
          if constexpr (IsSame<PT, __nv_bfloat16>::value) {
            const float2 pv = t128_bf2f(ps[nt]);
            os[nt] = t128_packBf2(a0 + pv.x, a1 + pv.y);
          } else {
            const float2 pv = __half22float2(*reinterpret_cast<const __half2*>(&ps[nt]));
            const __half2 r2 = __floats2half2_rn(a0 + pv.x, a1 + pv.y);
            os[nt] = *reinterpret_cast<const uint32_t*>(&r2);
          }
        }
        *reinterpret_cast<uint4*>(x + r0 * 128u + grp * 32 + tig * 8) = make_uint4(os[0], os[1], os[2], os[3]);
      }
      if (r1 < rows) {
        const uint32_t ps[4] = {p1[grp].x, p1[grp].y, p1[grp].z, p1[grp].w};
        uint32_t os[4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const float a0 = acc[grp * 4 + nt][2], a1 = acc[grp * 4 + nt][3];
          if constexpr (IsSame<PT, __nv_bfloat16>::value) {
            const float2 pv = t128_bf2f(ps[nt]);
            os[nt] = t128_packBf2(a0 + pv.x, a1 + pv.y);
          } else {
            const float2 pv = __half22float2(*reinterpret_cast<const __half2*>(&ps[nt]));
            const __half2 r2 = __floats2half2_rn(a0 + pv.x, a1 + pv.y);
            os[nt] = *reinterpret_cast<const uint32_t*>(&r2);
          }
        }
        *reinterpret_cast<uint4*>(x + r1 * 128u + grp * 32 + tig * 8) = make_uint4(os[0], os[1], os[2], os[3]);
      }
    }
  } else {
#pragma unroll
    for (int grp = 0; grp < 4; ++grp) {
      if (r0 < rows) {
        const size_t o = r0 * 128u + (size_t)(grp * 32 + tig * 8);
        float4 a = *reinterpret_cast<const float4*>(x + o);
        float4 b = *reinterpret_cast<const float4*>(x + o + 4);
        a.x += acc[grp * 4 + 0][0]; a.y += acc[grp * 4 + 0][1];
        a.z += acc[grp * 4 + 1][0]; a.w += acc[grp * 4 + 1][1];
        b.x += acc[grp * 4 + 2][0]; b.y += acc[grp * 4 + 2][1];
        b.z += acc[grp * 4 + 3][0]; b.w += acc[grp * 4 + 3][1];
        *reinterpret_cast<float4*>(x + o) = a;
        *reinterpret_cast<float4*>(x + o + 4) = b;
      }
      if (r1 < rows) {
        const size_t o = r1 * 128u + (size_t)(grp * 32 + tig * 8);
        float4 a = *reinterpret_cast<const float4*>(x + o);
        float4 b = *reinterpret_cast<const float4*>(x + o + 4);
        a.x += acc[grp * 4 + 0][2]; a.y += acc[grp * 4 + 0][3];
        a.z += acc[grp * 4 + 1][2]; a.w += acc[grp * 4 + 1][3];
        b.x += acc[grp * 4 + 2][2]; b.y += acc[grp * 4 + 2][3];
        b.z += acc[grp * 4 + 3][2]; b.w += acc[grp * 4 + 3][3];
        *reinterpret_cast<float4*>(x + o) = a;
        *reinterpret_cast<float4*>(x + o + 4) = b;
      }
    }
  }
#else
  (void)x; (void)lnScale; (void)lnOffset; (void)Wq; (void)rows; (void)I;
#endif
}
#else
;
#endif

#ifndef LF_TRANS128_80_STANDALONE

// ============================================================================
// Host Cache & Dispatcher (Explicit CUDA 12.8 Kernel Types — Zero Local Aliases)
// ============================================================================

struct PackCaptureScope {
  bool capturing = false;
  cudaStreamCaptureMode saved = cudaStreamCaptureModeRelaxed;
  cudaStream_t execStream = nullptr;
  PackCaptureScope() {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    CK(cudaStreamIsCapturing(STREAM, &st));
    capturing = (st != cudaStreamCaptureStatusNone);
    if (capturing) {
      CK(cudaThreadExchangeStreamCaptureMode(&saved));
      static LF_TLS cudaStream_t side = nullptr;
      if (!side) CK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
      execStream = side;
    } else {
      execStream = STREAM;
    }
  }
  void finish() {
    if (capturing) {
      CK(cudaStreamSynchronize(execStream));
      CK(cudaThreadExchangeStreamCaptureMode(&saved));
      capturing = false;
    } else {
      pdlMarkPack();
    }
  }
  ~PackCaptureScope() {
    if (capturing) cudaThreadExchangeStreamCaptureMode(&saved);
  }
  PackCaptureScope(const PackCaptureScope&) = delete;
  PackCaptureScope& operator=(const PackCaptureScope&) = delete;
};

struct WeightKey {
  const half* w1;
  const half* w2;
  int I;
  int device;
  bool operator<(const WeightKey& o) const {
    if (w1 != o.w1) return w1 < o.w1;
    if (w2 != o.w2) return w2 < o.w2;
    if (I != o.I) return I < o.I;
    return device < o.device;
  }
};

inline const unsigned char* packedWeights(const half* W1, const half* W2, int I, int device = -1) {
  static LF_TLS std::map<WeightKey, unsigned char*> cache;
  const WeightKey key{W1, W2, I, device};
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  // Extended builds only pack eagerly. A cold capture must not allocate or wait on a side stream.
  if (device >= 0 && !lfOutsideCapture(STREAM)) return nullptr;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& kv : cache) CK(lfFree(kv.second));
      cache.clear();
    });
    hooked = true;
  }
  const size_t bytes = packedBytes(I);
  if (!roomFor(bytes)) return nullptr;
  PackCaptureScope scope;
  unsigned char* d = nullptr;
  const cudaError_t e = keptMalloc(&d, bytes);
  if (e != cudaSuccess) {
    if (device < 0 || (e == cudaErrorMemoryAllocation && cudaPeekAtLastError() == e)) (void)cudaGetLastError();
    return nullptr;
  }
  packW1K<<<(unsigned)(2 * I), 128u, 0, scope.execStream>>>(W1, d, I);
  CK(cudaGetLastError());
  packW2K<<<128u, 128u, 0, scope.execStream>>>(W2, d, I);
  CK(cudaGetLastError());
  scope.finish();
  return cache.emplace(key, d).first->second;
}

inline bool ensureReadyAndAttr(bool pair16) {
  if (pair16) {
#if LF_PAIR_FP16
    static LF_TLS int ready = -1;
    if (ready < 0) {
      if (capturingNow()) return false;
      cudaFuncAttributes a{};
      const cudaError_t e = cudaFuncGetAttributes(&a, trans128I8K<half>);
      if (e != cudaSuccess) cudaGetLastError();
      ready = (e == cudaSuccess && a.ptxVersion >= 80 && a.ptxVersion < 89) ? 1 : 0;
      if (ready) smemAttrNamed((trans128I8K<half>), SMEM_BYTES, "trans128I8K<half>");
    }
    return ready == 1;
#else
    static LF_TLS int ready = -1;
    if (ready < 0) {
      if (capturingNow()) return false;
      cudaFuncAttributes a{};
      const cudaError_t e = cudaFuncGetAttributes(&a, trans128I8K<__nv_bfloat16>);
      if (e != cudaSuccess) cudaGetLastError();
      ready = (e == cudaSuccess && a.ptxVersion >= 80 && a.ptxVersion < 89) ? 1 : 0;
      if (ready) smemAttrNamed((trans128I8K<__nv_bfloat16>), SMEM_BYTES, "trans128I8K<__nv_bfloat16>");
    }
    return ready == 1;
#endif
  } else {
    static LF_TLS int ready = -1;
    if (ready < 0) {
      if (capturingNow()) return false;
      cudaFuncAttributes a{};
      const cudaError_t e = cudaFuncGetAttributes(&a, trans128I8K<float>);
      if (e != cudaSuccess) cudaGetLastError();
      ready = (e == cudaSuccess && a.ptxVersion >= 80 && a.ptxVersion < 89) ? 1 : 0;
      if (ready) smemAttrNamed((trans128I8K<float>), SMEM_BYTES, "trans128I8K<float>");
    }
    return ready == 1;
  }
}

#if LF_TRANS128_I8_SM80 && LF_TRANS128_I8_EXT
template <class PT>
inline bool ensureReadyAndAttrExt(int& device) {
  const int cc = ccOf();
  if (!((cc == 89 && (LF_TRANS128_I8_EXT & 1)) || (cc == 120 && (LF_TRANS128_I8_EXT & 2)) ||
        (cc == 121 && (LF_TRANS128_I8_EXT & 4)))) return false;
  if (INT8_HELD || MEM_PHASE[0] == 'c' || !fp8Tensor()) return false;
#if LF_PAIRH16_SM86 && defined(LF_AF3_MAIN_TU)
  if (pairh16_sm86_host::CONF_GUARD) return false;
#endif
  if (!bf16Kernels() || !fitsSmem(SMEM_BYTES) || !smHolds(2, SMEM_BYTES)) return false;
  if (cudaPeekAtLastError() != cudaSuccess || cudaGetDevice(&device) != cudaSuccess ||
      device < 0 || device >= 64) return false;
  static std::atomic<int> state[64]{};  // 0 unknown, -1 unavailable, otherwise the verified CC
  const int cached = state[device].load(std::memory_order_acquire);
  if (cached < 0 || (!cached && !lfOutsideCapture(STREAM))) return false;
  if (cached) return cached == cc;

  // ccOf() is process-wide. Verify the current device before admitting its loaded image.
  int major = 0, minor = 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess ||
      major * 10 + minor != cc) return false;
  bool retry = false;
  auto valid = [&](auto kernel) {
    cudaFuncAttributes a{};
    const cudaError_t e = cudaFuncGetAttributes(&a, kernel);
    if (e != cudaSuccess) {
      if (e == cudaErrorInvalidDeviceFunction || e == cudaErrorNoKernelImageForDevice) {
        if (cudaPeekAtLastError() == e) (void)cudaGetLastError();
      } else {
        retry = true;
      }
      return false;
    }
    return a.binaryVersion == cc && a.ptxVersion >= cc && a.numRegs > 4 && a.maxThreadsPerBlock >= NTH;
  };
  const bool ok = valid(packW1K) && valid(packW2K) && valid(trans128I8K<PT>);
  if (retry || cudaPeekAtLastError() != cudaSuccess) return false;
  if (ok) smemAttr(trans128I8K<PT>, SMEM_BYTES);
  state[device].store(ok ? cc : -1, std::memory_order_release);
  return ok;
}
#endif

inline bool run(float* x, size_t rows, int C, int I, const float* lnScale, const float* lnOffset,
                const half* W1, const half* W2) {
#if LF_TRANS128_I8_SM80
  if (C != C_DIM || I <= 0 || (I % NC_MC) != 0 || rows == 0 || !x || !lnScale || !lnOffset || !W1 || !W2)
    return false;
#if LF_TRANS128_I8_EXT
  const int cc = ccOf();
  const bool ampere = cc >= 80 && cc < 89;
  if (ampere) {
    if (!PAIR16 || !bf16Kernels() || !int8Asked()) return false;
    if (!fitsSmem(SMEM_BYTES) || !smHolds(2, SMEM_BYTES)) return false;
  } else {
    // Both the W1 stride and the packer grid use 2 * I as a signed int.
    if (!PAIR16 || I > 0x7fffffff / 2 || (((uintptr_t)W1 | (uintptr_t)W2) & 1)) return false;
  }
#else
  if (!PAIR16 || !bf16Kernels() || ccOf() < 80 || ccOf() >= 89 || !int8Asked()) return false;
  if (!fitsSmem(SMEM_BYTES) || !smHolds(2, SMEM_BYTES)) return false;
#endif
  if ((((uintptr_t)x | (uintptr_t)lnScale | (uintptr_t)lnOffset) & 15) != 0) return false;
  const size_t grid = (rows + (size_t)R_CTA - 1u) / (size_t)R_CTA;
  if (grid == 0 || grid > 0x7fffffffULL) return false;
  int device = -1;
#if LF_TRANS128_I8_EXT
  if (ampere) {
    if (!ensureReadyAndAttr(PAIR16)) return false;
  } else {
    if (!ensureReadyAndAttrExt<P16>(device)) return false;
  }
#else
  if (!ensureReadyAndAttr(PAIR16)) return false;
#endif
  const unsigned char* Wq = packedWeights(W1, W2, I, device);
  if (!Wq) return false;
  if (PAIR16) {
#if LF_PAIR_FP16
    trans128I8K<half><<<(unsigned)grid, NTH, SMEM_BYTES, STREAM>>>(
        reinterpret_cast<half*>(x), lnScale, lnOffset, Wq, rows, I);
#else
    trans128I8K<__nv_bfloat16><<<(unsigned)grid, NTH, SMEM_BYTES, STREAM>>>(
        reinterpret_cast<__nv_bfloat16*>(x), lnScale, lnOffset, Wq, rows, I);
#endif
  } else {
    trans128I8K<float><<<(unsigned)grid, NTH, SMEM_BYTES, STREAM>>>(
        x, lnScale, lnOffset, Wq, rows, I);
  }
  return true;
#else
  (void)x; (void)rows; (void)C; (void)I; (void)lnScale; (void)lnOffset; (void)W1; (void)W2;
  return false;
#endif
}

#endif  // LF_TRANS128_80_STANDALONE

}  // namespace trans128_80

#undef LF_TRANS128_I8_DEV
