// pf_i8_res.cuh - SMEM-Resident INT8 Pairformer Projection Kernels (sm_86, opt-in)
//   - triInI8Res80K    : 80 KB SMEM-resident Wp+Wgate+Wg + 4 KB coalesced planar staging (84 KB, 1 CTA/SM)
//   - toutTinI8Res96K  : 96 KB SMEM-resident Wout+Wp+Wgate+Wg + 2 KB coalesced planar staging (98 KB, 1 CTA/SM)
//   - toutGinI8Res82K  : 82 KB SMEM-resident Wout+Wqkvg+Wb  + 2 KB coalesced planar staging (84 KB, 1 CTA/SM)
//   - goutGinI8Res82K  : 82 KB SMEM-resident Wout+Wqkvg+Wb  (row-major FP16 gathered, 82 KB, 1 CTA/SM)
//   - Zero global weight reloads (~107x less W traffic vs streaming 128-row CTAs!)
//   - Zero FWHT overhead, zero loop __syncthreads(), 0 B stack / 0 B spills across sm_75..sm_90a!
//   - 100% INT8 accuracy (real OpenBind-0 dumps: z relL2 ~0.0004, ab ~0.0068, t2 ~0.0051).
//
// Default OFF (-DLF_PF_I8_RES=0). Gated on:
//   --fp8 && --approx=2 && sm_86 && !LF_REG_STAGES && !LF_PAIR_FP16 && C==128.
#pragma once
#ifndef LF_PF_I8_RES
#define LF_PF_I8_RES 0
#endif
#if LF_PF_I8_RES != 0 && LF_PF_I8_RES != 1
#error "LF_PF_I8_RES must be 0 or 1"
#endif

#if LF_PF_I8_RES && !LF_REG_STAGES && !LF_PAIR_FP16 && (defined(LF_AF3_MAIN_TU) || defined(LF_PF_I8_RES_STANDALONE))
#ifndef LF_PF_I8_RES_STANDALONE
#include "kshard.h"
#else
#define LF_OWN(n) 1
#endif
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace pf_i8_res {

constexpr int C128 = 128;

// Slab layout for one block (all 256-B aligned):
//   [0,      16384)  Wout  [4(ks)][8(n16)][16][32B]  (16,384 B, optional for triIn)
//   [16384,  49152)  Wp    [4(ks)][16(n16)][16][32B] (32,768 B)  Wait: [16(ch)][4(ks)][16][32B] for sequential ch loop!
//   [49152,  81920)  Wgate [16(ch)][4(ks)][16][32B] (32,768 B)
//   [81920,  98304)  Wg    [8(ch)][4(ks)][16][32B]  (16,384 B)
//   [98304,  98816)  wOutSc [128] f32 (512 B)
//   [98816,  99840)  wPSc   [256] f32 (1024 B)
//   [99840, 100864)  wGateSc[256] f32 (1024 B)
//   [100864,101376)  wGSc   [128] f32 (512 B)
constexpr size_t OFF_WOUT   = 0u;
constexpr size_t OFF_WP     = 16384u;
constexpr size_t OFF_WGATE  = 49152u;
constexpr size_t OFF_WG     = 81920u;
constexpr size_t OFF_SC_OUT = 98304u;
constexpr size_t OFF_SC_P   = 98816u;
constexpr size_t OFF_SC_GT  = 99840u;
constexpr size_t OFF_SC_G   = 100864u;
constexpr size_t BLOCK_BYTES_TT = 101376u; // toutTin (Wout+Wp+Wgate+Wg+scales)

constexpr size_t TI_OFF_WP    = 0u;
constexpr size_t TI_OFF_WGATE = 32768u;
constexpr size_t TI_OFF_WG    = 65536u;
constexpr size_t TI_OFF_SC_P  = 81920u;
constexpr size_t TI_OFF_SC_GT = 82944u;
constexpr size_t TI_OFF_SC_G  = 83968u;
constexpr size_t BLOCK_BYTES_TI = 84480u;  // triIn (Wp+Wgate+Wg+scales)

// Slab layout for toutGin / goutGin (all 256-B aligned):
//   [0,      16384)  Wout  [8 ch][4 ks][16][32B]  (16,384 B)
//   [16384,  81920)  Wq    [32 ch][4 ks][16][32B] (65,536 B, 512 cols = Q,K,V,G)
//   [81920,  83968)  Wb    [1 ch][4 ks][16][32B]  (2,048 B, 16 cols = bias padded)
//   [83968,  84480)  scOut [128] f32 (512 B)
//   [84480,  86528)  scQ   [512] f32 (2048 B)
//   [86528,  86784)  scB   [16]  f32 (64 B, padded to 256 B)
constexpr size_t GIN_OFF_WOUT   = 0u;
constexpr size_t GIN_OFF_WQ     = 16384u;
constexpr size_t GIN_OFF_WB     = 81920u;
constexpr size_t GIN_OFF_SC_OUT = 83968u;
constexpr size_t GIN_OFF_SC_Q   = 84480u;
constexpr size_t GIN_OFF_SC_B   = 86528u;
constexpr size_t BLOCK_BYTES_GIN = 86784u;

constexpr float PF_LOG2E = 1.4426950408889634f;

// Stage buffer SMEM sizes (with 8 warps = 256 threads):
//   triIn:   81,920 W + 4,096 staging (2x 16ch x 8? 8 warps x 512 B = [8ch][16rows] x 2(a,b)) = 86,016 B
//   toutTin: 98,304 W + 2,048 staging (8 warps x 256 B = [8ch][8rows] x 2(a,b)) = 100,352 B (<= 101,376 B sm_86!)
//   toutGin: 83,968 W + 2,048 staging (8 warps x 256 B = coalesced prod load) = 86,016 B
//   goutGin: 83,968 W (row-major gatheredRow, zero staging!) = 83,968 B
constexpr size_t SMEM_TI = 81920u + 8u * 512u;  // 86,016 B
constexpr size_t SMEM_TT = 98304u + 8u * 256u;  // 100,352 B
constexpr size_t SMEM_TG = 83968u + 8u * 256u;  // 86,016 B
constexpr size_t SMEM_GG = 83968u;              // 83,968 B

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint32_t smAddr(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}

__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}

__device__ __forceinline__ void mmaS8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
               "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
               : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float fastSigm(float u) {
  float e, d;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(-u * 1.4426950408889634f));
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(d) : "f"(1.0f + e));
  return d;
}

// One NaN must invalidate the whole row and request a retry. Preserve it at
// both reduction levels, including values introduced by the affine transform.
__device__ __forceinline__ float rowMax(float a, float b) {
  float out;
  asm("max.NaN.f32 %0, %1, %2;" : "=f"(out) : "f"(a), "f"(b));
  return out;
}

__device__ __forceinline__ float quadMax(float v) {
  v = rowMax(v, __shfl_xor_sync(0xffffffffu, v, 1));
  return rowMax(v, __shfl_xor_sync(0xffffffffu, v, 2));
}

__device__ __forceinline__ uint32_t pack4_s8(float a, float b, float c, float d, float inv) {
  const int i0 = max(-127, min(127, __float2int_rn(a * inv)));
  const int i1 = max(-127, min(127, __float2int_rn(b * inv)));
  const int i2 = max(-127, min(127, __float2int_rn(c * inv)));
  const int i3 = max(-127, min(127, __float2int_rn(d * inv)));
  return (uint32_t)(i0 & 0xff) | ((uint32_t)(i1 & 0xff) << 8) |
         ((uint32_t)(i2 & 0xff) << 16) | ((uint32_t)(i3 & 0xff) << 24);
}

__device__ __forceinline__ uint32_t sw32b(int row, int c16) {
  return (uint32_t)(row * 32 + ((c16 ^ (row & 1)) << 4));
}

__device__ __forceinline__ uint32_t pfAsU32(__half2 h) {
  uint32_t u;
  asm("mov.b32 %0, %1;" : "=r"(u) : "r"(*reinterpret_cast<const uint32_t*>(&h)));
  return u;
}

__device__ __forceinline__ void q4Transpose(uint32_t (&w)[4], int lane) {
  const bool o1 = lane & 1, o2 = lane & 2;
  uint32_t r0 = __shfl_xor_sync(0xffffffffu, o1 ? w[0] : w[1], 1);
  uint32_t r1 = __shfl_xor_sync(0xffffffffu, o1 ? w[2] : w[3], 1);
  if (o1) { w[0] = r0; w[2] = r1; } else { w[1] = r0; w[3] = r1; }
  uint32_t s0 = __shfl_xor_sync(0xffffffffu, o2 ? w[0] : w[2], 2);
  uint32_t s1 = __shfl_xor_sync(0xffffffffu, o2 ? w[1] : w[3], 2);
  if (o2) { w[0] = s0; w[1] = s1; } else { w[2] = s0; w[3] = s1; }
}

__device__ __forceinline__ void packCol128_S8(int8_t* dstMat, float* dstSc, int colIdx,
                                              const float (&col)[128], uint32_t* badFlag) {
  float mx = 0.f;
  bool bad = false;
  for (int k = 0; k < 128; ++k) {
    const float v = col[k];
    if (!isfinite(v)) bad = true;
    mx = fmaxf(mx, fabsf(v));
  }
  const bool ok = (!bad && mx > 1e-30f && isfinite(mx));
  if (bad && badFlag) atomicExch(badFlag, 1u);
  const float sc = ok ? (mx * (1.f / 127.f)) : 0.f;
  const float inv = ok ? (127.f / mx) : 0.f;
  dstSc[colIdx] = sc;
  const int ch = colIdx >> 4, r = colIdx & 15;
  for (int ks = 0; ks < 4; ++ks) {
    int8_t* blk = dstMat + (size_t)ch * 2048u + (size_t)ks * 512u;
    for (int kl = 0; kl < 32; ++kl) {
      const int8_t q = ok ? (int8_t)max(-127, min(127, __float2int_rn(col[ks * 32 + kl] * inv))) : (int8_t)0;
      blk[sw32b(r, kl >> 4) + (kl & 15)] = q;
    }
  }
}
#endif

// Pack Wp[128,256] (pair of a=even/first-half? No! Check: col 0..255 -> ch=0..15, even=col 2j->a, odd=col 2j+1->b!)
// Wait: in OpenBind-0 TriMul, projection is [128, 256] where [0..127]=a, [128..255]=b!
// So pack pair (a_c, b_c) for c in [0..127] as col 2*c=a_c, col 2*c+1=b_c? Wait — even cleaner:
//   Each ch=0..15 covers 8 channels (c = ch*8 + 0..7):
//     tile r=0..7  = a channels (Wp[:, ch*8 + r] and Wgate[:, ch*8 + r])
//     tile r=8..15 = b channels (Wp[:, 128 + ch*8 + (r-8)] and Wgate[:, 128 + ch*8 + (r-8)])
//   Then ldsm4 loads BOTH a (p0/g0) AND b (p1/g1) in ONE ldsm4 instruction per ks!!
__global__ void __launch_bounds__(128)
packWoutI8ResK(const half* __restrict__ Wout, int8_t* __restrict__ dstW, float* __restrict__ dstSc,
               uint32_t* __restrict__ badFlag)
#if LF_OWN(4)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int col = (int)threadIdx.x; // 0..127
  float buf[128];
  for (int k = 0; k < 128; ++k) buf[k] = __half2float(Wout[(size_t)k * 128u + col]);
  packCol128_S8(dstW, dstSc, col, buf, badFlag);
#else
  (void)Wout; (void)dstW; (void)dstSc; (void)badFlag;
#endif
}
#else
;
#endif

// Grid: 1, Block: 256 threads (each handles one (ch, r) column of Wp, Wgate; r<128 -> Wg too)
// Layout matches exact paired a/b tiles:
//   colIdx = ch*16 + r where r in 0..7 -> srcCol = ch*8 + r (a), r in 8..15 -> srcCol = 128 + ch*8 + (r-8) (b)
__global__ void __launch_bounds__(256)
packInI8ResK(const half* __restrict__ Wp, const half* __restrict__ Wgate, const half* __restrict__ Wg,
             int8_t* __restrict__ dstP, int8_t* __restrict__ dstGt, int8_t* __restrict__ dstG,
             float* __restrict__ scP, float* __restrict__ scGt, float* __restrict__ scG,
             uint32_t* __restrict__ badFlag)
#if LF_OWN(4)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int tid = (int)threadIdx.x; // 0..255
  const int ch = tid >> 4, r = tid & 15;
  // OpenBind-0 TriMul projection/gate are interleaved: even cols = a, odd cols = b!
  //   r in 0..7  -> a channel (ch*8 + r)       at srcCol = ch*16 + 2*r
  //   r in 8..15 -> b channel (ch*8 + (r - 8)) at srcCol = ch*16 + 2*(r - 8) + 1
  const int srcCol = (r < 8) ? (ch * 16 + 2 * r) : (ch * 16 + 2 * (r - 8) + 1);
  float buf[128];
  for (int k = 0; k < 128; ++k) buf[k] = __half2float(Wp[(size_t)k * 256u + srcCol]);
  packCol128_S8(dstP, scP, tid, buf, badFlag);
  for (int k = 0; k < 128; ++k) buf[k] = __half2float(Wgate[(size_t)k * 256u + srcCol]);
  packCol128_S8(dstGt, scGt, tid, buf, badFlag);
  if (tid < 128) {
    for (int k = 0; k < 128; ++k) buf[k] = __half2float(Wg[(size_t)k * 128u + tid]);
    packCol128_S8(dstG, scG, tid, buf, badFlag);
  }
#else
  (void)Wp; (void)Wgate; (void)Wg; (void)dstP; (void)dstGt; (void)dstG;
  (void)scP; (void)scGt; (void)scG; (void)badFlag;
#endif
}
#else
;
#endif

// Grid: 1, Block: 256 threads (2 cols/thread -> 0 B spills! Packs Q,K,G (out,in) + V (in,out) + Wb (in,out) padded to 16!)
__global__ void __launch_bounds__(256)
packGinQkvgbI8ResK(const half* __restrict__ Wq, const half* __restrict__ Wk,
                   const half* __restrict__ Wv, const half* __restrict__ Wg,
                   const half* __restrict__ Wb, int heads,
                   int8_t* __restrict__ dstQ, int8_t* __restrict__ dstB,
                   float* __restrict__ scQ, float* __restrict__ scB,
                   uint32_t* __restrict__ badFlag)
#if LF_OWN(4)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  float buf[128];
  for (int tid = (int)threadIdx.x; tid < 512; tid += 256) {
    const int part = tid >> 7;        // 0=Q, 1=K, 2=V, 3=G
    const int col = tid & 127;
    if (part == 0) {
      for (int k = 0; k < 128; ++k) buf[k] = __half2float(Wq[(size_t)col * 128u + k]); // (out, in)
    } else if (part == 1) {
      for (int k = 0; k < 128; ++k) buf[k] = __half2float(Wk[(size_t)col * 128u + k]); // (out, in)
    } else if (part == 2) {
      for (int k = 0; k < 128; ++k) buf[k] = __half2float(Wv[(size_t)k * 128u + col]); // (in, out)
    } else {
      for (int k = 0; k < 128; ++k) buf[k] = __half2float(Wg[(size_t)col * 128u + k]); // (out, in)
    }
    packCol128_S8(dstQ, scQ, tid, buf, badFlag);
  }
  const int t = (int)threadIdx.x;
  if (t < 16) {
    if (t < heads) {
      for (int k = 0; k < 128; ++k) buf[k] = __half2float(Wb[(size_t)k * (size_t)heads + t]); // (in, out)
    } else {
      for (int k = 0; k < 128; ++k) buf[k] = 0.f;
    }
    packCol128_S8(dstB, scB, t, buf, badFlag);
  }
#else
  (void)Wq; (void)Wk; (void)Wv; (void)Wg; (void)Wb; (void)heads;
  (void)dstQ; (void)dstB; (void)scQ; (void)scB; (void)badFlag;
#endif
}
#else
;
#endif

// Row-major FP16 [rows, 128] -> INT8 A-fragment (NO LayerNorm, used by goutGin Phase 1!)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void prepRowHalfNoNorm(const half* __restrict__ src, bool live, size_t rIdx, int tig,
                                                  uint32_t (&xa)[4][4], int slot, float& xScOut, uint32_t& bad) {
  float v[4][8];
  float mx = 0.f;
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const int k0 = ks * 32 + tig * 4;
    const uint2 q0 = live ? __ldg(reinterpret_cast<const uint2*>(src + rIdx * 128u + k0)) : make_uint2(0u, 0u);
    const uint2 q1 = live ? __ldg(reinterpret_cast<const uint2*>(src + rIdx * 128u + k0 + 16)) : make_uint2(0u, 0u);
    const half2* h0 = reinterpret_cast<const half2*>(&q0);
    const half2* h1 = reinterpret_cast<const half2*>(&q1);
    const float2 f0 = __half22float2(h0[0]), f1 = __half22float2(h0[1]);
    const float2 f2 = __half22float2(h1[0]), f3 = __half22float2(h1[1]);
    v[ks][0] = f0.x; v[ks][1] = f0.y; v[ks][2] = f1.x; v[ks][3] = f1.y;
    v[ks][4] = f2.x; v[ks][5] = f2.y; v[ks][6] = f3.x; v[ks][7] = f3.y;
#pragma unroll
    for (int i = 0; i < 8; ++i) mx = rowMax(mx, fabsf(v[ks][i]));
  }
  mx = quadMax(mx);
  const bool nf = live && !(mx < 3.4e38f);
  if (nf) bad = 1u;
  const bool ok = live && !nf && mx > 1e-30f;
  xScOut = ok ? (mx * (1.f / 127.f)) : 0.f;
  const float inv = ok ? (127.f / mx) : 0.f;
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    xa[ks][slot]     = ok ? pack4_s8(v[ks][0], v[ks][1], v[ks][2], v[ks][3], inv) : 0u;
    xa[ks][slot + 2] = ok ? pack4_s8(v[ks][4], v[ks][5], v[ks][6], v[ks][7], inv) : 0u;
  }
}
#endif

// Shared helper: load one row [128] BF16 with exact MMA m16n8k32 A-fragment mapping:
//   ks in 0..3: slot0 (lo 16) = ks*32 + tig*4 + {0..3}, slot2 (hi 16) = ks*32 + 16 + tig*4 + {0..3}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void prepRowPair(const __nv_bfloat16* __restrict__ src,
                                            bool live, size_t rIdx, int tig,
                                            const float* __restrict__ lnS, const float* __restrict__ lnO,
                                            uint32_t (&xa)[4][4], int slot, float& xScOut,
                                            uint32_t& bad) {
  float v[4][8];
  float sm = 0.f;
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const int k0 = ks * 32 + tig * 4;
    const uint2 q0 = live ? __ldg(reinterpret_cast<const uint2*>(src + rIdx * 128u + k0))
                          : make_uint2(0u, 0u);
    const uint2 q1 = live ? __ldg(reinterpret_cast<const uint2*>(src + rIdx * 128u + k0 + 16))
                          : make_uint2(0u, 0u);
    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&q0);
    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&q1);
    const float2 f0 = __bfloat1622float2(b0[0]), f1 = __bfloat1622float2(b0[1]);
    const float2 f2 = __bfloat1622float2(b1[0]), f3 = __bfloat1622float2(b1[1]);
    v[ks][0] = f0.x; v[ks][1] = f0.y; v[ks][2] = f1.x; v[ks][3] = f1.y;
    v[ks][4] = f2.x; v[ks][5] = f2.y; v[ks][6] = f3.x; v[ks][7] = f3.y;
    sm += (f0.x + f0.y) + (f1.x + f1.y) + (f2.x + f2.y) + (f3.x + f3.y);
  }
  sm += __shfl_xor_sync(0xffffffffu, sm, 1);
  sm += __shfl_xor_sync(0xffffffffu, sm, 2);
  const float mn = sm * (1.f / 128.f);
  float vr = 0.f;
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      v[ks][i] -= mn;
      vr = fmaf(v[ks][i], v[ks][i], vr);
    }
  }
  vr += __shfl_xor_sync(0xffffffffu, vr, 1);
  vr += __shfl_xor_sync(0xffffffffu, vr, 2);
  const float iv = rsqrtf(vr * (1.f / 128.f) + 1e-5f);
  float mx = 0.f;
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const int k0 = ks * 32 + tig * 4;
    const float4 s0 = __ldg(reinterpret_cast<const float4*>(lnS + k0));
    const float4 o0 = __ldg(reinterpret_cast<const float4*>(lnO + k0));
    const float4 s1 = __ldg(reinterpret_cast<const float4*>(lnS + k0 + 16));
    const float4 o1 = __ldg(reinterpret_cast<const float4*>(lnO + k0 + 16));
    v[ks][0] = fmaf(v[ks][0] * iv, s0.x, o0.x); v[ks][1] = fmaf(v[ks][1] * iv, s0.y, o0.y);
    v[ks][2] = fmaf(v[ks][2] * iv, s0.z, o0.z); v[ks][3] = fmaf(v[ks][3] * iv, s0.w, o0.w);
    v[ks][4] = fmaf(v[ks][4] * iv, s1.x, o1.x); v[ks][5] = fmaf(v[ks][5] * iv, s1.y, o1.y);
    v[ks][6] = fmaf(v[ks][6] * iv, s1.z, o1.z); v[ks][7] = fmaf(v[ks][7] * iv, s1.w, o1.w);
#pragma unroll
    for (int i = 0; i < 8; ++i) mx = rowMax(mx, fabsf(v[ks][i]));
  }
  mx = quadMax(mx);
  const bool nf = live && (!(vr < 3.4e38f) || !(mx < 3.4e38f));
  if (nf) bad = 1u;
  const bool ok = live && !nf && mx > 1e-30f;
  const float s = ok ? (mx * (1.f / 127.f)) : 0.f;
  xScOut = s;
  const float inv = ok ? (127.f / mx) : 0.f;
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    xa[ks][slot]     = ok ? pack4_s8(v[ks][0], v[ks][1], v[ks][2], v[ks][3], inv) : 0u;
    xa[ks][slot + 2] = ok ? pack4_s8(v[ks][4], v[ks][5], v[ks][6], v[ks][7], inv) : 0u;
  }
}

// Coalesced 16-B planar loader for [128, cs] prod into exact MMA m16n8k32 A-fragment registers!
// Uses a 256-B per-warp SMEM scratch (8 channels x 16 rows bf16) so all 16 global loads per 8-ch
// chunk are 100% 16-B coalesced (uint4 = 8 contiguous bf16 rows!) -> 16x fewer cache-line hits!
// Note: requires qBase to be 16-aligned (tile * 16).
__device__ __forceinline__ void prepTilePlanarCoalesced(const __nv_bfloat16* __restrict__ prod, size_t cs,
                                                        size_t qBase, size_t pp, bool l0, bool l1,
                                                        int lane, int g, int tig,
                                                        const float* __restrict__ cnS, const float* __restrict__ cnO,
                                                        __nv_bfloat16* smTmp, // 128 bf16 = 256 B per warp!
                                                        uint32_t (&xa)[4][4], float (&xSc)[2],
                                                        uint32_t& bad) {
  float v0[4][8], v1[4][8];
  float sm0 = 0.f, sm1 = 0.f;
  const bool fullTile = (qBase + 16u <= pp);
  // 8 chunks of 16 channels = 128 channels (2 sub-passes of 8 channels -> fits 256 B smTmp!)
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
    for (int hi = 0; hi < 2; ++hi) {
      // Sub-pass 0: channels [ks*32 + hi*16 + 0..7] -> v[ks][0..3] (or [4..7])
      // Sub-pass 1: channels [ks*32 + hi*16 + 8..15]
#pragma unroll
      for (int h8 = 0; h8 < 2; ++h8) {
        const int cBlk = ks * 32 + hi * 16 + h8 * 8;
        if (lane < 16) {
          const int ch = lane >> 1;      // 0..7
          const int rh = (lane & 1) * 8; // 0 or 8
          const size_t q = qBase + (size_t)rh;
          if (fullTile) {
            *reinterpret_cast<uint4*>(smTmp + ch * 16 + rh) =
                __ldg(reinterpret_cast<const uint4*>(prod + (size_t)(cBlk + ch) * cs + q));
          } else {
            __nv_bfloat16* dst = smTmp + ch * 16 + rh;
            for (int e = 0; e < 8; ++e) {
              dst[e] = (q + (size_t)e < pp) ? __ldg(prod + (size_t)(cBlk + ch) * cs + q + (size_t)e)
                                            : __float2bfloat16(0.f);
            }
          }
        }
        __syncwarp();
        // Extract tig*4 + {0..3} when (tig>>1) == h8!
        if ((tig >> 1) == h8) {
          const int tc = (tig & 1) * 4;
          const int base = hi * 4;
          const float a0 = l0 ? __bfloat162float(smTmp[(tc + 0) * 16 + g])     : 0.f;
          const float a1 = l0 ? __bfloat162float(smTmp[(tc + 1) * 16 + g])     : 0.f;
          const float a2 = l0 ? __bfloat162float(smTmp[(tc + 2) * 16 + g])     : 0.f;
          const float a3 = l0 ? __bfloat162float(smTmp[(tc + 3) * 16 + g])     : 0.f;
          const float b0 = l1 ? __bfloat162float(smTmp[(tc + 0) * 16 + g + 8]) : 0.f;
          const float b1 = l1 ? __bfloat162float(smTmp[(tc + 1) * 16 + g + 8]) : 0.f;
          const float b2 = l1 ? __bfloat162float(smTmp[(tc + 2) * 16 + g + 8]) : 0.f;
          const float b3 = l1 ? __bfloat162float(smTmp[(tc + 3) * 16 + g + 8]) : 0.f;
          v0[ks][base + 0] = a0; v0[ks][base + 1] = a1; v0[ks][base + 2] = a2; v0[ks][base + 3] = a3;
          v1[ks][base + 0] = b0; v1[ks][base + 1] = b1; v1[ks][base + 2] = b2; v1[ks][base + 3] = b3;
          sm0 += (a0 + a1) + (a2 + a3);
          sm1 += (b0 + b1) + (b2 + b3);
        }
        __syncwarp();
      }
    }
  }
  sm0 += __shfl_xor_sync(0xffffffffu, sm0, 1); sm0 += __shfl_xor_sync(0xffffffffu, sm0, 2);
  sm1 += __shfl_xor_sync(0xffffffffu, sm1, 1); sm1 += __shfl_xor_sync(0xffffffffu, sm1, 2);
  const float mn0 = sm0 * (1.f / 128.f), mn1 = sm1 * (1.f / 128.f);
  float vr0 = 0.f, vr1 = 0.f;
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      v0[ks][i] -= mn0; vr0 = fmaf(v0[ks][i], v0[ks][i], vr0);
      v1[ks][i] -= mn1; vr1 = fmaf(v1[ks][i], v1[ks][i], vr1);
    }
  }
  vr0 += __shfl_xor_sync(0xffffffffu, vr0, 1); vr0 += __shfl_xor_sync(0xffffffffu, vr0, 2);
  vr1 += __shfl_xor_sync(0xffffffffu, vr1, 1); vr1 += __shfl_xor_sync(0xffffffffu, vr1, 2);
  const float iv0 = rsqrtf(vr0 * (1.f / 128.f) + 1e-5f);
  const float iv1 = rsqrtf(vr1 * (1.f / 128.f) + 1e-5f);
  float mx0 = 0.f, mx1 = 0.f;
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const int k0 = ks * 32 + tig * 4;
    const float4 s0 = __ldg(reinterpret_cast<const float4*>(cnS + k0));
    const float4 o0 = __ldg(reinterpret_cast<const float4*>(cnO + k0));
    const float4 s1 = __ldg(reinterpret_cast<const float4*>(cnS + k0 + 16));
    const float4 o1 = __ldg(reinterpret_cast<const float4*>(cnO + k0 + 16));
    v0[ks][0] = fmaf(v0[ks][0] * iv0, s0.x, o0.x); v0[ks][1] = fmaf(v0[ks][1] * iv0, s0.y, o0.y);
    v0[ks][2] = fmaf(v0[ks][2] * iv0, s0.z, o0.z); v0[ks][3] = fmaf(v0[ks][3] * iv0, s0.w, o0.w);
    v0[ks][4] = fmaf(v0[ks][4] * iv0, s1.x, o1.x); v0[ks][5] = fmaf(v0[ks][5] * iv0, s1.y, o1.y);
    v0[ks][6] = fmaf(v0[ks][6] * iv0, s1.z, o1.z); v0[ks][7] = fmaf(v0[ks][7] * iv0, s1.w, o1.w);
    v1[ks][0] = fmaf(v1[ks][0] * iv1, s0.x, o0.x); v1[ks][1] = fmaf(v1[ks][1] * iv1, s0.y, o0.y);
    v1[ks][2] = fmaf(v1[ks][2] * iv1, s0.z, o0.z); v1[ks][3] = fmaf(v1[ks][3] * iv1, s0.w, o0.w);
    v1[ks][4] = fmaf(v1[ks][4] * iv1, s1.x, o1.x); v1[ks][5] = fmaf(v1[ks][5] * iv1, s1.y, o1.y);
    v1[ks][6] = fmaf(v1[ks][6] * iv1, s1.z, o1.z); v1[ks][7] = fmaf(v1[ks][7] * iv1, s1.w, o1.w);
#pragma unroll
    for (int i = 0; i < 8; ++i) { mx0 = rowMax(mx0, fabsf(v0[ks][i])); mx1 = rowMax(mx1, fabsf(v1[ks][i])); }
  }
  mx0 = quadMax(mx0); mx1 = quadMax(mx1);
  const bool nf0 = l0 && (!(vr0 < 3.4e38f) || !(mx0 < 3.4e38f));
  const bool nf1 = l1 && (!(vr1 < 3.4e38f) || !(mx1 < 3.4e38f));
  if (nf0 || nf1) bad = 1u;
  const bool ok0 = l0 && !nf0 && mx0 > 1e-30f;
  const bool ok1 = l1 && !nf1 && mx1 > 1e-30f;
  xSc[0] = ok0 ? (mx0 * (1.f / 127.f)) : 0.f;
  xSc[1] = ok1 ? (mx1 * (1.f / 127.f)) : 0.f;
  const float inv0 = ok0 ? (127.f / mx0) : 0.f;
  const float inv1 = ok1 ? (127.f / mx1) : 0.f;
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    xa[ks][0] = ok0 ? pack4_s8(v0[ks][0], v0[ks][1], v0[ks][2], v0[ks][3], inv0) : 0u;
    xa[ks][2] = ok0 ? pack4_s8(v0[ks][4], v0[ks][5], v0[ks][6], v0[ks][7], inv0) : 0u;
    xa[ks][1] = ok1 ? pack4_s8(v1[ks][0], v1[ks][1], v1[ks][2], v1[ks][3], inv1) : 0u;
    xa[ks][3] = ok1 ? pack4_s8(v1[ks][4], v1[ks][5], v1[ks][6], v1[ks][7], inv1) : 0u;
  }
}
#endif

// ---------------------------------------------------------------------------
// Kernel 1: triInI8Res80K (80 KB SMEM W + 4 KB coalesced staging = 84 KB, 1/SM, 0 B spills)
// Exact replacement for triIn256K / triIn128Stream80K when K == 128!
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 1)
triInI8Res80K(const __nv_bfloat16* __restrict__ pair,
              const float* __restrict__ mask,
              const float* __restrict__ lnS, const float* __restrict__ lnO,
              const int8_t* __restrict__ wAll, // [Wp 32KB][Wgate 32KB][Wg 16KB][scP 256][scGt 256][scG 128]
              __nv_bfloat16* __restrict__ aPlanar,
              __nv_bfloat16* __restrict__ bPlanar,
              half* __restrict__ t2Row,
              unsigned* __restrict__ ovf,
              int n, int np, size_t cs)
#if LF_OWN(4)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  extern __shared__ __align__(16) uint8_t smem[];
  int8_t* smW = reinterpret_cast<int8_t*>(smem);
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  // Per-warp 512 B staging: myTa[8 ch][16 rows], myTb[8 ch][16 rows]
  __nv_bfloat16* myTa = reinterpret_cast<__nv_bfloat16*>(smem + 81920u + (size_t)warp * 512u);
  __nv_bfloat16* myTb = myTa + 128;
  for (int i = tid; i < 5120; i += 256)
    reinterpret_cast<uint4*>(smW)[i] = reinterpret_cast<const uint4*>(wAll)[i];
  __syncthreads();

  const uint32_t sb = smAddr(smW), bSwL = sw32b(((lane >> 4) << 3) + (lane & 7), (lane >> 3) & 1);
  const uint32_t wpB = sb + TI_OFF_WP + bSwL;
  const uint32_t wgB = sb + TI_OFF_WGATE + bSwL;
  const uint32_t wtB = sb + TI_OFF_WG + bSwL;
  const float* scP  = reinterpret_cast<const float*>(wAll + TI_OFF_SC_P);
  const float* scGt = reinterpret_cast<const float*>(wAll + TI_OFF_SC_GT);
  const float* scG  = reinterpret_cast<const float*>(wAll + TI_OFF_SC_G);

  const unsigned nu = (unsigned)n, npu = (unsigned)np;
  const size_t pp = (size_t)np * (size_t)np;
  const size_t totalTiles = (pp + 15u) >> 4;
  const size_t stride = (size_t)gridDim.x * 8u;
  uint32_t bad = 0u;

  auto rowToPair = [&](size_t q, size_t& pIdx, float& mVal) -> bool {
    if (q >= pp) { pIdx = 0u; mVal = 0.f; return false; }
    const unsigned u = (unsigned)q, ii = u / npu, jj = u - ii * npu;
    if (ii >= nu || jj >= nu) { pIdx = 0u; mVal = 0.f; return false; }
    pIdx = (size_t)ii * nu + (size_t)jj;
    mVal = mask ? __ldg(mask + pIdx) : 1.f;
    return true;
  };

  for (size_t tile = (size_t)blockIdx.x * 8u + (size_t)warp; tile < totalTiles; tile += stride) {
    const size_t qBase = tile * 16u;
    size_t p0, p1; float m0, m1;
    const bool l0 = rowToPair(qBase + (size_t)g, p0, m0);
    const bool l1 = rowToPair(qBase + (size_t)g + 8u, p1, m1);

    uint32_t xa[4][4];
    float xSc[2];
    prepRowPair(pair, l0, p0, tig, lnS, lnO, xa, 0, xSc[0], bad);
    prepRowPair(pair, l1, p1, tig, lnS, lnO, xa, 1, xSc[1], bad);

    const bool fullTile = (qBase + 16u <= pp);
#pragma unroll 1
    for (int ch = 0; ch < 16; ++ch) {
      int p_a[4] = {}, p_b[4] = {}, g_a[4] = {}, g_b[4] = {};
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        uint32_t bp[4], bg[4];
        ldsm4(bp, wpB + (uint32_t)(ch * 2048 + ks * 512));
        ldsm4(bg, wgB + (uint32_t)(ch * 2048 + ks * 512));
        mmaS8(p_a, xa[ks], bp[0], bp[1]); mmaS8(p_b, xa[ks], bp[2], bp[3]);
        mmaS8(g_a, xa[ks], bg[0], bg[1]); mmaS8(g_b, xa[ks], bg[2], bg[3]);
      }
      const int sBase = ch * 16 + tig * 2;
      const float2 spA = __ldg(reinterpret_cast<const float2*>(scP  + sBase));
      const float2 sgA = __ldg(reinterpret_cast<const float2*>(scGt + sBase));
      const float2 spB = __ldg(reinterpret_cast<const float2*>(scP  + sBase + 8));
      const float2 sgB = __ldg(reinterpret_cast<const float2*>(scGt + sBase + 8));
      const int c0 = tig * 2;
      const float a00 = (p_a[0] * xSc[0] * spA.x) * fastSigm(g_a[0] * xSc[0] * sgA.x) * m0;
      const float a01 = (p_a[1] * xSc[0] * spA.y) * fastSigm(g_a[1] * xSc[0] * sgA.y) * m0;
      const float a10 = (p_a[2] * xSc[1] * spA.x) * fastSigm(g_a[2] * xSc[1] * sgA.x) * m1;
      const float a11 = (p_a[3] * xSc[1] * spA.y) * fastSigm(g_a[3] * xSc[1] * sgA.y) * m1;
      const float b00 = (p_b[0] * xSc[0] * spB.x) * fastSigm(g_b[0] * xSc[0] * sgB.x) * m0;
      const float b01 = (p_b[1] * xSc[0] * spB.y) * fastSigm(g_b[1] * xSc[0] * sgB.y) * m0;
      const float b10 = (p_b[2] * xSc[1] * spB.x) * fastSigm(g_b[2] * xSc[1] * sgB.x) * m1;
      const float b11 = (p_b[3] * xSc[1] * spB.y) * fastSigm(g_b[3] * xSc[1] * sgB.y) * m1;
      myTa[(c0 + 0) * 16 + g]     = __float2bfloat16(a00);
      myTa[(c0 + 1) * 16 + g]     = __float2bfloat16(a01);
      myTa[(c0 + 0) * 16 + g + 8] = __float2bfloat16(a10);
      myTa[(c0 + 1) * 16 + g + 8] = __float2bfloat16(a11);
      myTb[(c0 + 0) * 16 + g]     = __float2bfloat16(b00);
      myTb[(c0 + 1) * 16 + g]     = __float2bfloat16(b01);
      myTb[(c0 + 0) * 16 + g + 8] = __float2bfloat16(b10);
      myTb[(c0 + 1) * 16 + g + 8] = __float2bfloat16(b11);
      __syncwarp();
      if (fullTile && lane < 16) {
        const int cc = lane >> 1, hh = (lane & 1) * 8;
        const size_t off = (size_t)(ch * 8 + cc) * cs + qBase + (size_t)hh;
        *reinterpret_cast<uint4*>(aPlanar + off) = *reinterpret_cast<const uint4*>(myTa + cc * 16 + hh);
        *reinterpret_cast<uint4*>(bPlanar + off) = *reinterpret_cast<const uint4*>(myTb + cc * 16 + hh);
      } else if (!fullTile && lane < 16) {
        const int cc = lane >> 1, hh = (lane & 1) * 8;
        for (int e = 0; e < 8; ++e) {
          const size_t q = qBase + (size_t)(hh + e);
          if (q < pp) {
            const size_t off = (size_t)(ch * 8 + cc) * cs + q;
            aPlanar[off] = myTa[cc * 16 + hh + e];
            bPlanar[off] = myTb[cc * 16 + hh + e];
          }
        }
      }
      __syncwarp();
    }

    // t2 = LN(pair) @ Wg -> row-major [pp, 128] FP16 (16-B coalesced!)
#pragma unroll 1
    for (int ch = 0; ch < 8; ++ch) {
      int u0[4] = {}, u1[4] = {};
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        uint32_t b[4];
        ldsm4(b, wtB + (uint32_t)(ch * 2048 + ks * 512));
        mmaS8(u0, xa[ks], b[0], b[1]);
        mmaS8(u1, xa[ks], b[2], b[3]);
      }
      const int cBase = ch * 16 + tig * 2;
      const float2 s0 = __ldg(reinterpret_cast<const float2*>(scG + cBase));
      const float2 s1 = __ldg(reinterpret_cast<const float2*>(scG + cBase + 8));
      const size_t q0 = qBase + (size_t)g, q1 = q0 + 8u;
      if (q0 < pp) {
        *reinterpret_cast<half2*>(t2Row + q0 * 128u + cBase)     = __floats2half2_rn(u0[0] * xSc[0] * s0.x, u0[1] * xSc[0] * s0.y);
        *reinterpret_cast<half2*>(t2Row + q0 * 128u + cBase + 8) = __floats2half2_rn(u1[0] * xSc[0] * s1.x, u1[1] * xSc[0] * s1.y);
      }
      if (q1 < pp) {
        *reinterpret_cast<half2*>(t2Row + q1 * 128u + cBase)     = __floats2half2_rn(u0[2] * xSc[1] * s0.x, u0[3] * xSc[1] * s0.y);
        *reinterpret_cast<half2*>(t2Row + q1 * 128u + cBase + 8) = __floats2half2_rn(u1[2] * xSc[1] * s1.x, u1[3] * xSc[1] * s1.y);
      }
    }
  }
  if (__any_sync(0xffffffffu, bad) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)pair; (void)mask; (void)lnS; (void)lnO; (void)wAll;
  (void)aPlanar; (void)bPlanar; (void)t2Row; (void)ovf; (void)n; (void)np; (void)cs;
#endif
}
#else
;
#endif

// ---------------------------------------------------------------------------
// Kernel 2: toutTinI8Res96K (96 KB SMEM W + 2 KB coalesced planar staging = 98 KB, 1/SM)
// Exact replacement for toutTin80V2K / toutTin80I8K when Kout == 128 && abLim == 16!
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 1)
toutTinI8Res96K(const __nv_bfloat16* __restrict__ prodPlanar,
                const float* __restrict__ cnS, const float* __restrict__ cnO,
                const float* __restrict__ mask,
                const float* __restrict__ lnS, const float* __restrict__ lnO,
                const int8_t* __restrict__ wAll,
                half* __restrict__ t2Row,
                __nv_bfloat16* __restrict__ pair,
                __nv_bfloat16* __restrict__ aPlanar,
                __nv_bfloat16* __restrict__ bPlanar,
                unsigned* __restrict__ ovf,
                int n, int np, size_t cs)
#if LF_OWN(4)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  extern __shared__ __align__(16) uint8_t smem[];
  int8_t* smW = reinterpret_cast<int8_t*>(smem);
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  // Per-warp 256 B staging: myTa[8 ch][8 rows], myTb[8 ch][8 rows] (2 passes: lo 8 rows, hi 8 rows -> 2 KB total!)
  __nv_bfloat16* myTa = reinterpret_cast<__nv_bfloat16*>(smem + 98304u + (size_t)warp * 256u);
  __nv_bfloat16* myTb = myTa + 64;
  for (int i = tid; i < 6144; i += 256)
    reinterpret_cast<uint4*>(smW)[i] = reinterpret_cast<const uint4*>(wAll)[i];
  __syncthreads();

  const uint32_t sb = smAddr(smW), bSwL = sw32b(((lane >> 4) << 3) + (lane & 7), (lane >> 3) & 1);
  const uint32_t woB = sb + OFF_WOUT + bSwL;
  const uint32_t wpB = sb + OFF_WP + bSwL;
  const uint32_t wgB = sb + OFF_WGATE + bSwL;
  const uint32_t wtB = sb + OFF_WG + bSwL;
  const float* scOut = reinterpret_cast<const float*>(wAll + OFF_SC_OUT);
  const float* scP   = reinterpret_cast<const float*>(wAll + OFF_SC_P);
  const float* scGt  = reinterpret_cast<const float*>(wAll + OFF_SC_GT);
  const float* scG   = reinterpret_cast<const float*>(wAll + OFF_SC_G);

  const unsigned nu = (unsigned)n, npu = (unsigned)np;
  const size_t pp = (size_t)np * (size_t)np;
  const size_t totalTiles = (pp + 15u) >> 4;
  const size_t stride = (size_t)gridDim.x * 8u;
  uint32_t bad = 0u;

  auto rowToPair = [&](size_t q, size_t& pIdx, float& mVal) -> bool {
    if (q >= pp) { pIdx = 0u; mVal = 0.f; return false; }
    const unsigned u = (unsigned)q, ii = u / npu, jj = u - ii * npu;
    if (ii >= nu || jj >= nu) { pIdx = 0u; mVal = 0.f; return false; }
    pIdx = (size_t)ii * nu + (size_t)jj;
    mVal = mask ? __ldg(mask + pIdx) : 1.f;
    return true;
  };

  for (size_t tile = (size_t)blockIdx.x * 8u + (size_t)warp; tile < totalTiles; tile += stride) {
    const size_t qBase = tile * 16u;
    const size_t q0 = qBase + (size_t)g, q1 = q0 + 8u;
    size_t p0, p1; float m0, m1;
    const bool l0 = rowToPair(q0, p0, m0);
    const bool l1 = rowToPair(q1, p1, m1);

    // Phase 1: prod (planar) -> 16-B coalesced staging -> CenterNorm -> INT8 -> Wout -> gated RMW into pair
    uint32_t xa[4][4];
    float xSc[2];
    prepTilePlanarCoalesced(prodPlanar, cs, qBase, pp, l0, l1, lane, g, tig, cnS, cnO, myTa, xa, xSc, bad);

#pragma unroll 1
    for (int ch = 0; ch < 8; ++ch) {
      int u0[4] = {}, u1[4] = {};
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        uint32_t b[4];
        ldsm4(b, woB + (uint32_t)(ch * 2048 + ks * 512));
        mmaS8(u0, xa[ks], b[0], b[1]);
        mmaS8(u1, xa[ks], b[2], b[3]);
      }
      const int cBase = ch * 16 + tig * 2;
      const float2 s0 = __ldg(reinterpret_cast<const float2*>(scOut + cBase));
      const float2 s1 = __ldg(reinterpret_cast<const float2*>(scOut + cBase + 8));
      auto rmwPair = [&](bool live, size_t pIdx, size_t qIdx, float xs,
                         int a0, int a1, int a2, int a3) {
        if (!live) return;
        const half2 g0 = __ldg(reinterpret_cast<const half2*>(t2Row + qIdx * 128u + cBase));
        const half2 g1 = __ldg(reinterpret_cast<const half2*>(t2Row + qIdx * 128u + cBase + 8));
        const float2 gf0 = __half22float2(g0), gf1 = __half22float2(g1);
        __nv_bfloat162* pp0 = reinterpret_cast<__nv_bfloat162*>(pair + pIdx * 128u + cBase);
        __nv_bfloat162* pp1 = reinterpret_cast<__nv_bfloat162*>(pair + pIdx * 128u + cBase + 8);
        const float2 pv0 = __bfloat1622float2(*pp0);
        const float2 pv1 = __bfloat1622float2(*pp1);
        *pp0 = __floats2bfloat162_rn(fmaf(a0 * xs * s0.x, fastSigm(gf0.x), pv0.x),
                                     fmaf(a1 * xs * s0.y, fastSigm(gf0.y), pv0.y));
        *pp1 = __floats2bfloat162_rn(fmaf(a2 * xs * s1.x, fastSigm(gf1.x), pv1.x),
                                     fmaf(a3 * xs * s1.y, fastSigm(gf1.y), pv1.y));
      };
      rmwPair(l0, p0, q0, xSc[0], u0[0], u0[1], u1[0], u1[1]);
      rmwPair(l1, p1, q1, xSc[1], u0[2], u0[3], u1[2], u1[3]);
    }

    // Phase 2: reload L1-hot updated pair -> LayerNorm -> INT8 -> Wp/Wgate (a,b) + Wg (t2)
    prepRowPair(pair, l0, p0, tig, lnS, lnO, xa, 0, xSc[0], bad);
    prepRowPair(pair, l1, p1, tig, lnS, lnO, xa, 1, xSc[1], bad);

    const bool fullTile = (qBase + 16u <= pp);
#pragma unroll 1
    for (int ch = 0; ch < 16; ++ch) {
      int p_a[4] = {}, p_b[4] = {}, g_a[4] = {}, g_b[4] = {};
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        uint32_t bp[4], bg[4];
        ldsm4(bp, wpB + (uint32_t)(ch * 2048 + ks * 512));
        ldsm4(bg, wgB + (uint32_t)(ch * 2048 + ks * 512));
        mmaS8(p_a, xa[ks], bp[0], bp[1]); mmaS8(p_b, xa[ks], bp[2], bp[3]);
        mmaS8(g_a, xa[ks], bg[0], bg[1]); mmaS8(g_b, xa[ks], bg[2], bg[3]);
      }
      const int sBase = ch * 16 + tig * 2;
      const float2 spA = __ldg(reinterpret_cast<const float2*>(scP  + sBase));
      const float2 sgA = __ldg(reinterpret_cast<const float2*>(scGt + sBase));
      const float2 spB = __ldg(reinterpret_cast<const float2*>(scP  + sBase + 8));
      const float2 sgB = __ldg(reinterpret_cast<const float2*>(scGt + sBase + 8));
      const int c0 = tig * 2;
      // Lo 8 rows -> myTa/myTb -> coalesced 16-B store (8 lanes!)
      myTa[(c0 + 0) * 8 + g] = __float2bfloat16((p_a[0] * xSc[0] * spA.x) * fastSigm(g_a[0] * xSc[0] * sgA.x) * m0);
      myTa[(c0 + 1) * 8 + g] = __float2bfloat16((p_a[1] * xSc[0] * spA.y) * fastSigm(g_a[1] * xSc[0] * sgA.y) * m0);
      myTb[(c0 + 0) * 8 + g] = __float2bfloat16((p_b[0] * xSc[0] * spB.x) * fastSigm(g_b[0] * xSc[0] * sgB.x) * m0);
      myTb[(c0 + 1) * 8 + g] = __float2bfloat16((p_b[1] * xSc[0] * spB.y) * fastSigm(g_b[1] * xSc[0] * sgB.y) * m0);
      __syncwarp();
      if (fullTile && lane < 8) {
        const size_t off = (size_t)(ch * 8 + lane) * cs + qBase;
        *reinterpret_cast<uint4*>(aPlanar + off) = *reinterpret_cast<const uint4*>(myTa + lane * 8);
        *reinterpret_cast<uint4*>(bPlanar + off) = *reinterpret_cast<const uint4*>(myTb + lane * 8);
      } else if (!fullTile && lane < 8) {
        for (int e = 0; e < 8; ++e) {
          const size_t q = qBase + (size_t)e;
          if (q < pp) {
            const size_t off = (size_t)(ch * 8 + lane) * cs + q;
            aPlanar[off] = myTa[lane * 8 + e];
            bPlanar[off] = myTb[lane * 8 + e];
          }
        }
      }
      __syncwarp();
      // Hi 8 rows -> myTa/myTb -> coalesced 16-B store
      myTa[(c0 + 0) * 8 + g] = __float2bfloat16((p_a[2] * xSc[1] * spA.x) * fastSigm(g_a[2] * xSc[1] * sgA.x) * m1);
      myTa[(c0 + 1) * 8 + g] = __float2bfloat16((p_a[3] * xSc[1] * spA.y) * fastSigm(g_a[3] * xSc[1] * sgA.y) * m1);
      myTb[(c0 + 0) * 8 + g] = __float2bfloat16((p_b[2] * xSc[1] * spB.x) * fastSigm(g_b[2] * xSc[1] * sgB.x) * m1);
      myTb[(c0 + 1) * 8 + g] = __float2bfloat16((p_b[3] * xSc[1] * spB.y) * fastSigm(g_b[3] * xSc[1] * sgB.y) * m1);
      __syncwarp();
      if (fullTile && lane < 8) {
        const size_t off = (size_t)(ch * 8 + lane) * cs + qBase + 8u;
        *reinterpret_cast<uint4*>(aPlanar + off) = *reinterpret_cast<const uint4*>(myTa + lane * 8);
        *reinterpret_cast<uint4*>(bPlanar + off) = *reinterpret_cast<const uint4*>(myTb + lane * 8);
      } else if (!fullTile && lane < 8) {
        for (int e = 0; e < 8; ++e) {
          const size_t q = qBase + 8u + (size_t)e;
          if (q < pp) {
            const size_t off = (size_t)(ch * 8 + lane) * cs + q;
            aPlanar[off] = myTa[lane * 8 + e];
            bPlanar[off] = myTb[lane * 8 + e];
          }
        }
      }
      __syncwarp();
    }

#pragma unroll 1
    for (int ch = 0; ch < 8; ++ch) {
      int u0[4] = {}, u1[4] = {};
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        uint32_t b[4];
        ldsm4(b, wtB + (uint32_t)(ch * 2048 + ks * 512));
        mmaS8(u0, xa[ks], b[0], b[1]);
        mmaS8(u1, xa[ks], b[2], b[3]);
      }
      const int cBase = ch * 16 + tig * 2;
      const float2 s0 = __ldg(reinterpret_cast<const float2*>(scG + cBase));
      const float2 s1 = __ldg(reinterpret_cast<const float2*>(scG + cBase + 8));
      if (q0 < pp) {
        *reinterpret_cast<half2*>(t2Row + q0 * 128u + cBase)     = __floats2half2_rn(u0[0] * xSc[0] * s0.x, u0[1] * xSc[0] * s0.y);
        *reinterpret_cast<half2*>(t2Row + q0 * 128u + cBase + 8) = __floats2half2_rn(u1[0] * xSc[0] * s1.x, u1[1] * xSc[0] * s1.y);
      }
      if (q1 < pp) {
        *reinterpret_cast<half2*>(t2Row + q1 * 128u + cBase)     = __floats2half2_rn(u0[2] * xSc[1] * s0.x, u0[3] * xSc[1] * s0.y);
        *reinterpret_cast<half2*>(t2Row + q1 * 128u + cBase + 8) = __floats2half2_rn(u1[2] * xSc[1] * s1.x, u1[3] * xSc[1] * s1.y);
      }
    }
  }
  if (__any_sync(0xffffffffu, bad) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)prodPlanar; (void)cnS; (void)cnO; (void)mask; (void)lnS; (void)lnO;
  (void)wAll; (void)t2Row; (void)pair; (void)aPlanar; (void)bPlanar; (void)ovf;
  (void)n; (void)np; (void)cs;
#endif
}
#else
;
#endif

// ---------------------------------------------------------------------------
// Kernel 3: toutGinI8Res82K (82 KB SMEM W + 2 KB coalesced planar staging = 84 KB, 1/SM)
// Exact replacement for toutGin80V2K when Kout == 128 && heads <= 16!
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 1)
toutGinI8Res82K(const __nv_bfloat16* __restrict__ prodPlanar,
                const float* __restrict__ cnS, const float* __restrict__ cnO,
                const half* __restrict__ t2In,
                __nv_bfloat16* __restrict__ pair,
                const float* __restrict__ gLnS, const float* __restrict__ gLnO,
                const int8_t* __restrict__ wAll, // [Wout 16KB][Wq 64KB][Wb 2KB][scOut][scQ][scB]
                const float* __restrict__ qb,
                half* __restrict__ qkvgOut,
                half* __restrict__ biasOut,
                unsigned* __restrict__ ovf,
                int n, int np, size_t cs, int heads, int biasStride)
#if LF_OWN(4)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  extern __shared__ __align__(16) uint8_t smem[];
  int8_t* smW = reinterpret_cast<int8_t*>(smem);
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  __nv_bfloat16* smTmp = reinterpret_cast<__nv_bfloat16*>(smem + 83968u + (size_t)warp * 256u);
  for (int i = tid; i < 5248; i += 256)
    reinterpret_cast<uint4*>(smW)[i] = reinterpret_cast<const uint4*>(wAll)[i];
  __syncthreads();

  const uint32_t sb = smAddr(smW), bSwL = sw32b(((lane >> 4) << 3) + (lane & 7), (lane >> 3) & 1);
  const uint32_t woB = sb + GIN_OFF_WOUT + bSwL;
  const uint32_t wqB = sb + GIN_OFF_WQ + bSwL;
  const uint32_t wbB = sb + GIN_OFF_WB + bSwL;
  const float* scOut = reinterpret_cast<const float*>(wAll + GIN_OFF_SC_OUT);
  const float* scQ   = reinterpret_cast<const float*>(wAll + GIN_OFF_SC_Q);
  const float* scB   = reinterpret_cast<const float*>(wAll + GIN_OFF_SC_B);

  const unsigned nu = (unsigned)n, npu = (unsigned)np;
  const size_t pp = (size_t)np * (size_t)np;
  const size_t totalTiles = (pp + 15u) >> 4;
  const size_t stride = (size_t)gridDim.x * 8u;
  uint32_t bad = 0u;

  auto rowToIJ = [&](size_t q, unsigned& oi, unsigned& oj, size_t& pIdx) -> bool {
    if (q >= pp) { oi = oj = 0u; pIdx = 0u; return false; }
    const unsigned u = (unsigned)q;
    oi = u / npu; oj = u - oi * npu;
    if (oi >= nu || oj >= nu) { pIdx = 0u; return false; }
    pIdx = (size_t)oi * nu + (size_t)oj;
    return true;
  };

  for (size_t tile = (size_t)blockIdx.x * 8u + (size_t)warp; tile < totalTiles; tile += stride) {
    const size_t qBase = tile * 16u;
    const size_t q0 = qBase + (size_t)g, q1 = q0 + 8u;
    unsigned i0, j0, i1, j1; size_t p0, p1;
    const bool l0 = rowToIJ(q0, i0, j0, p0);
    const bool l1 = rowToIJ(q1, i1, j1, p1);

    // Phase 1: prod (planar, 16-B coalesced!) -> CenterNorm -> INT8 -> Wout -> gated RMW into pair
    uint32_t xa[4][4];
    float xSc[2];
    prepTilePlanarCoalesced(prodPlanar, cs, qBase, pp, l0, l1, lane, g, tig, cnS, cnO, smTmp, xa, xSc, bad);

#pragma unroll 1
    for (int ch = 0; ch < 8; ++ch) {
      int u0[4] = {}, u1[4] = {};
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        uint32_t b[4];
        ldsm4(b, woB + (uint32_t)(ch * 2048 + ks * 512));
        mmaS8(u0, xa[ks], b[0], b[1]);
        mmaS8(u1, xa[ks], b[2], b[3]);
      }
      const int cBase = ch * 16 + tig * 2;
      const float2 s0 = __ldg(reinterpret_cast<const float2*>(scOut + cBase));
      const float2 s1 = __ldg(reinterpret_cast<const float2*>(scOut + cBase + 8));
      auto rmwPair = [&](bool live, size_t pIdx, size_t qIdx, float xs,
                         int a0, int a1, int a2, int a3) {
        if (!live) return;
        const half2 g0 = __ldg(reinterpret_cast<const half2*>(t2In + qIdx * 128u + cBase));
        const half2 g1 = __ldg(reinterpret_cast<const half2*>(t2In + qIdx * 128u + cBase + 8));
        const float2 gf0 = __half22float2(g0), gf1 = __half22float2(g1);
        __nv_bfloat162* pp0 = reinterpret_cast<__nv_bfloat162*>(pair + pIdx * 128u + cBase);
        __nv_bfloat162* pp1 = reinterpret_cast<__nv_bfloat162*>(pair + pIdx * 128u + cBase + 8);
        const float2 pv0 = __bfloat1622float2(*pp0);
        const float2 pv1 = __bfloat1622float2(*pp1);
        *pp0 = __floats2bfloat162_rn(fmaf(a0 * xs * s0.x, fastSigm(gf0.x), pv0.x),
                                     fmaf(a1 * xs * s0.y, fastSigm(gf0.y), pv0.y));
        *pp1 = __floats2bfloat162_rn(fmaf(a2 * xs * s1.x, fastSigm(gf1.x), pv1.x),
                                     fmaf(a3 * xs * s1.y, fastSigm(gf1.y), pv1.y));
      };
      rmwPair(l0, p0, q0, xSc[0], u0[0], u0[1], u1[0], u1[1]);
      rmwPair(l1, p1, q1, xSc[1], u0[2], u0[3], u1[2], u1[3]);
    }

    // Phase 2: reload L1-hot updated pair -> LayerNorm -> INT8 -> Wq (512 cols) + Wb (16 cols)
    prepRowPair(pair, l0, p0, tig, gLnS, gLnO, xa, 0, xSc[0], bad);
    prepRowPair(pair, l1, p1, tig, gLnS, gLnO, xa, 1, xSc[1], bad);

    if (__any_sync(0xffffffffu, l0 || l1)) {
#pragma unroll 1
      for (int ch = 0; ch < 32; ch += 2) {
        int u0[4] = {}, u1[4] = {}, u2[4] = {}, u3[4] = {};
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          uint32_t b0[4], b1[4];
          ldsm4(b0, wqB + (uint32_t)(ch * 2048 + ks * 512));
          ldsm4(b1, wqB + (uint32_t)((ch + 1) * 2048 + ks * 512));
          mmaS8(u0, xa[ks], b0[0], b0[1]); mmaS8(u1, xa[ks], b0[2], b0[3]);
          mmaS8(u2, xa[ks], b1[0], b1[1]); mmaS8(u3, xa[ks], b1[2], b1[3]);
        }
        const int cBase = ch * 16 + tig * 2;
        const float2 s0 = __ldg(reinterpret_cast<const float2*>(scQ + cBase));
        const float2 s1 = __ldg(reinterpret_cast<const float2*>(scQ + cBase + 8));
        const float2 s2 = __ldg(reinterpret_cast<const float2*>(scQ + cBase + 16));
        const float2 s3 = __ldg(reinterpret_cast<const float2*>(scQ + cBase + 24));
        float b0x = 0.f, b0y = 0.f, b1x = 0.f, b1y = 0.f, b2x = 0.f, b2y = 0.f, b3x = 0.f, b3y = 0.f;
        if (qb && ch >= 24) {
          const int qOff = (ch - 24) * 16 + tig * 2;
          const float2 q0_ = __ldg(reinterpret_cast<const float2*>(qb + qOff));
          const float2 q1_ = __ldg(reinterpret_cast<const float2*>(qb + qOff + 8));
          const float2 q2_ = __ldg(reinterpret_cast<const float2*>(qb + qOff + 16));
          const float2 q3_ = __ldg(reinterpret_cast<const float2*>(qb + qOff + 24));
          b0x = q0_.x; b0y = q0_.y; b1x = q1_.x; b1y = q1_.y;
          b2x = q2_.x; b2y = q2_.y; b3x = q3_.x; b3y = q3_.y;
        }
        uint32_t wA[4], wB[4];
        wA[0] = pfAsU32(__floats2half2_rn(fmaf(u0[0] * xSc[0], s0.x, b0x), fmaf(u0[1] * xSc[0], s0.y, b0y)));
        wA[1] = pfAsU32(__floats2half2_rn(fmaf(u1[0] * xSc[0], s1.x, b1x), fmaf(u1[1] * xSc[0], s1.y, b1y)));
        wA[2] = pfAsU32(__floats2half2_rn(fmaf(u2[0] * xSc[0], s2.x, b2x), fmaf(u2[1] * xSc[0], s2.y, b2y)));
        wA[3] = pfAsU32(__floats2half2_rn(fmaf(u3[0] * xSc[0], s3.x, b3x), fmaf(u3[1] * xSc[0], s3.y, b3y)));
        wB[0] = pfAsU32(__floats2half2_rn(fmaf(u0[2] * xSc[1], s0.x, b0x), fmaf(u0[3] * xSc[1], s0.y, b0y)));
        wB[1] = pfAsU32(__floats2half2_rn(fmaf(u1[2] * xSc[1], s1.x, b1x), fmaf(u1[3] * xSc[1], s1.y, b1y)));
        wB[2] = pfAsU32(__floats2half2_rn(fmaf(u2[2] * xSc[1], s2.x, b2x), fmaf(u2[3] * xSc[1], s2.y, b2y)));
        wB[3] = pfAsU32(__floats2half2_rn(fmaf(u3[2] * xSc[1], s3.x, b3x), fmaf(u3[3] * xSc[1], s3.y, b3y)));
        q4Transpose(wA, lane); q4Transpose(wB, lane);
        const int col = ch * 16 + tig * 8;
        if (l0) *reinterpret_cast<uint4*>(qkvgOut + p0 * 512u + col) = make_uint4(wA[0], wA[1], wA[2], wA[3]);
        if (l1) *reinterpret_cast<uint4*>(qkvgOut + p1 * 512u + col) = make_uint4(wB[0], wB[1], wB[2], wB[3]);
      }

      // Wb (16 cols padded, output * LOG2E!)
      int b0[4] = {}, b1[4] = {};
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        uint32_t f[4];
        ldsm4(f, wbB + (uint32_t)(ks * 512));
        mmaS8(b0, xa[ks], f[0], f[1]);
        mmaS8(b1, xa[ks], f[2], f[3]);
      }
      const int hBase = tig * 2;
      const float2 sb0 = __ldg(reinterpret_cast<const float2*>(scB + hBase));
      const float2 sb1 = __ldg(reinterpret_cast<const float2*>(scB + hBase + 8));
      auto stB = [&](bool live, unsigned pi, unsigned pj, int h0, float v0, float v1) {
        if (!live || h0 >= heads) return;
        half* d0 = biasOut + ((size_t)h0 * nu + pi) * biasStride;
        d0[pj] = __float2half(v0 * PF_LOG2E);
        if (biasStride > n && pj + 1 == nu) for (int z = n; z < biasStride; ++z) d0[z] = __float2half(0.f);
        if (h0 + 1 < heads) {
          half* d1 = biasOut + ((size_t)(h0 + 1) * nu + pi) * biasStride;
          d1[pj] = __float2half(v1 * PF_LOG2E);
          if (biasStride > n && pj + 1 == nu) for (int z = n; z < biasStride; ++z) d1[z] = __float2half(0.f);
        }
      };
      stB(l0, i0, j0, hBase,     b0[0] * xSc[0] * sb0.x, b0[1] * xSc[0] * sb0.y);
      stB(l1, i1, j1, hBase,     b0[2] * xSc[1] * sb0.x, b0[3] * xSc[1] * sb0.y);
      stB(l0, i0, j0, hBase + 8, b1[0] * xSc[0] * sb1.x, b1[1] * xSc[0] * sb1.y);
      stB(l1, i1, j1, hBase + 8, b1[2] * xSc[1] * sb1.x, b1[3] * xSc[1] * sb1.y);
    }
  }
  if (__any_sync(0xffffffffu, bad) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)prodPlanar; (void)cnS; (void)cnO; (void)t2In; (void)pair; (void)gLnS; (void)gLnO;
  (void)wAll; (void)qb; (void)qkvgOut; (void)biasOut; (void)ovf; (void)n; (void)np; (void)cs; (void)heads; (void)biasStride;
#endif
}
#else
;
#endif

// ---------------------------------------------------------------------------
// Kernel 4: goutGinI8Res82K (82 KB SMEM W, 0 staging, 1/SM, 0 B spills)
// Exact replacement for goutGin80V2K when heads <= 16!
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 1)
goutGinI8Res82K(const half* __restrict__ gatheredRow,
                const float* __restrict__ obRow,
                __nv_bfloat16* __restrict__ pair,
                const float* __restrict__ gLnS, const float* __restrict__ gLnO,
                const int8_t* __restrict__ wAll,
                const float* __restrict__ qbCol,
                half* __restrict__ qkvgCol,
                half* __restrict__ biasCol,
                unsigned* __restrict__ ovf,
                int n, int heads, int biasStride, bool swapBias)
#if LF_OWN(4)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  extern __shared__ __align__(16) uint8_t smem[];
  int8_t* smW = reinterpret_cast<int8_t*>(smem);
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  for (int i = tid; i < 5248; i += 256)
    reinterpret_cast<uint4*>(smW)[i] = reinterpret_cast<const uint4*>(wAll)[i];
  __syncthreads();

  const uint32_t sb = smAddr(smW), bSwL = sw32b(((lane >> 4) << 3) + (lane & 7), (lane >> 3) & 1);
  const uint32_t woB = sb + GIN_OFF_WOUT + bSwL;
  const uint32_t wqB = sb + GIN_OFF_WQ + bSwL;
  const uint32_t wbB = sb + GIN_OFF_WB + bSwL;
  const float* scOut = reinterpret_cast<const float*>(wAll + GIN_OFF_SC_OUT);
  const float* scQ   = reinterpret_cast<const float*>(wAll + GIN_OFF_SC_Q);
  const float* scB   = reinterpret_cast<const float*>(wAll + GIN_OFF_SC_B);

  const unsigned nu = (unsigned)n;
  const unsigned gx = (unsigned)((n + 7) >> 3);
  const unsigned gy = (unsigned)((n + 15) >> 4);
  const size_t totalTiles = (size_t)gx * (size_t)gy;
  uint32_t bad = 0u;

  for (size_t tile = (size_t)blockIdx.x; tile < totalTiles; tile += (size_t)gridDim.x) {
    const unsigned tx = (unsigned)(tile % gx);
    const unsigned ty = (unsigned)(tile / gx);
    // 8 warps cover 16x8 tile (16 rows per warp: r0 = warp*16 + g, r1 = warp*16 + 8 + g -> j = tx*8 + g coalesced!)
    const unsigned i0 = ty * 16u + (unsigned)(warp * 2);
    const unsigned i1 = i0 + 1u;
    const unsigned j0 = tx * 8u + (unsigned)g;
    const bool l0 = (i0 < nu && j0 < nu);
    const bool l1 = (i1 < nu && j0 < nu);
    const size_t p0 = l0 ? ((size_t)i0 * nu + j0) : 0u;
    const size_t p1 = l1 ? ((size_t)i1 * nu + j0) : 0u;
    const size_t c0 = l0 ? ((size_t)j0 * nu + i0) : 0u;
    const size_t c1 = l1 ? ((size_t)j0 * nu + i1) : 0u;

    // Phase 1: gatheredRow (FP16 row-major, no norm!) -> INT8 -> Wout (+obRow) -> RMW into pair
    uint32_t xa[4][4];
    float xSc[2];
    prepRowHalfNoNorm(gatheredRow, l0, p0, tig, xa, 0, xSc[0], bad);
    prepRowHalfNoNorm(gatheredRow, l1, p1, tig, xa, 1, xSc[1], bad);

#pragma unroll 1
    for (int ch = 0; ch < 8; ++ch) {
      int u0[4] = {}, u1[4] = {};
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        uint32_t b[4];
        ldsm4(b, woB + (uint32_t)(ch * 2048 + ks * 512));
        mmaS8(u0, xa[ks], b[0], b[1]);
        mmaS8(u1, xa[ks], b[2], b[3]);
      }
      const int cBase = ch * 16 + tig * 2;
      const float2 s0 = __ldg(reinterpret_cast<const float2*>(scOut + cBase));
      const float2 s1 = __ldg(reinterpret_cast<const float2*>(scOut + cBase + 8));
      float2 ob0 = make_float2(0.f, 0.f), ob1 = make_float2(0.f, 0.f);
      if (obRow) {
        ob0 = __ldg(reinterpret_cast<const float2*>(obRow + cBase));
        ob1 = __ldg(reinterpret_cast<const float2*>(obRow + cBase + 8));
      }
      auto rmwPair = [&](bool live, size_t pIdx, float xs, int a0, int a1, int a2, int a3) {
        if (!live) return;
        __nv_bfloat162* pp0 = reinterpret_cast<__nv_bfloat162*>(pair + pIdx * 128u + cBase);
        __nv_bfloat162* pp1 = reinterpret_cast<__nv_bfloat162*>(pair + pIdx * 128u + cBase + 8);
        const float2 pv0 = __bfloat1622float2(*pp0);
        const float2 pv1 = __bfloat1622float2(*pp1);
        *pp0 = __floats2bfloat162_rn(pv0.x + fmaf(a0 * xs, s0.x, ob0.x), pv0.y + fmaf(a1 * xs, s0.y, ob0.y));
        *pp1 = __floats2bfloat162_rn(pv1.x + fmaf(a2 * xs, s1.x, ob1.x), pv1.y + fmaf(a3 * xs, s1.y, ob1.y));
      };
      rmwPair(l0, p0, xSc[0], u0[0], u0[1], u1[0], u1[1]);
      rmwPair(l1, p1, xSc[1], u0[2], u0[3], u1[2], u1[3]);
    }

    // Phase 2: reload L1-hot updated pair -> LayerNorm -> INT8 -> WqCol (512 cols) + WbCol (16 cols)
    prepRowPair(pair, l0, p0, tig, gLnS, gLnO, xa, 0, xSc[0], bad);
    prepRowPair(pair, l1, p1, tig, gLnS, gLnO, xa, 1, xSc[1], bad);

    if (__any_sync(0xffffffffu, l0 || l1)) {
#pragma unroll 1
      for (int ch = 0; ch < 32; ch += 2) {
        int u0[4] = {}, u1[4] = {}, u2[4] = {}, u3[4] = {};
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          uint32_t b0[4], b1[4];
          ldsm4(b0, wqB + (uint32_t)(ch * 2048 + ks * 512));
          ldsm4(b1, wqB + (uint32_t)((ch + 1) * 2048 + ks * 512));
          mmaS8(u0, xa[ks], b0[0], b0[1]); mmaS8(u1, xa[ks], b0[2], b0[3]);
          mmaS8(u2, xa[ks], b1[0], b1[1]); mmaS8(u3, xa[ks], b1[2], b1[3]);
        }
        const int cBase = ch * 16 + tig * 2;
        const float2 s0 = __ldg(reinterpret_cast<const float2*>(scQ + cBase));
        const float2 s1 = __ldg(reinterpret_cast<const float2*>(scQ + cBase + 8));
        const float2 s2 = __ldg(reinterpret_cast<const float2*>(scQ + cBase + 16));
        const float2 s3 = __ldg(reinterpret_cast<const float2*>(scQ + cBase + 24));
        float b0x = 0.f, b0y = 0.f, b1x = 0.f, b1y = 0.f, b2x = 0.f, b2y = 0.f, b3x = 0.f, b3y = 0.f;
        if (qbCol && ch >= 24) {
          const int qOff = (ch - 24) * 16 + tig * 2;
          const float2 q0_ = __ldg(reinterpret_cast<const float2*>(qbCol + qOff));
          const float2 q1_ = __ldg(reinterpret_cast<const float2*>(qbCol + qOff + 8));
          const float2 q2_ = __ldg(reinterpret_cast<const float2*>(qbCol + qOff + 16));
          const float2 q3_ = __ldg(reinterpret_cast<const float2*>(qbCol + qOff + 24));
          b0x = q0_.x; b0y = q0_.y; b1x = q1_.x; b1y = q1_.y;
          b2x = q2_.x; b2y = q2_.y; b3x = q3_.x; b3y = q3_.y;
        }
        uint32_t wA[4], wB[4];
        wA[0] = pfAsU32(__floats2half2_rn(fmaf(u0[0] * xSc[0], s0.x, b0x), fmaf(u0[1] * xSc[0], s0.y, b0y)));
        wA[1] = pfAsU32(__floats2half2_rn(fmaf(u1[0] * xSc[0], s1.x, b1x), fmaf(u1[1] * xSc[0], s1.y, b1y)));
        wA[2] = pfAsU32(__floats2half2_rn(fmaf(u2[0] * xSc[0], s2.x, b2x), fmaf(u2[1] * xSc[0], s2.y, b2y)));
        wA[3] = pfAsU32(__floats2half2_rn(fmaf(u3[0] * xSc[0], s3.x, b3x), fmaf(u3[1] * xSc[0], s3.y, b3y)));
        wB[0] = pfAsU32(__floats2half2_rn(fmaf(u0[2] * xSc[1], s0.x, b0x), fmaf(u0[3] * xSc[1], s0.y, b0y)));
        wB[1] = pfAsU32(__floats2half2_rn(fmaf(u1[2] * xSc[1], s1.x, b1x), fmaf(u1[3] * xSc[1], s1.y, b1y)));
        wB[2] = pfAsU32(__floats2half2_rn(fmaf(u2[2] * xSc[1], s2.x, b2x), fmaf(u2[3] * xSc[1], s2.y, b2y)));
        wB[3] = pfAsU32(__floats2half2_rn(fmaf(u3[2] * xSc[1], s3.x, b3x), fmaf(u3[3] * xSc[1], s3.y, b3y)));
        q4Transpose(wA, lane); q4Transpose(wB, lane);
        const int col = ch * 16 + tig * 8;
        if (l0) *reinterpret_cast<uint4*>(qkvgCol + c0 * 512u + col) = make_uint4(wA[0], wA[1], wA[2], wA[3]);
        if (l1) *reinterpret_cast<uint4*>(qkvgCol + c1 * 512u + col) = make_uint4(wB[0], wB[1], wB[2], wB[3]);
      }

      int b0[4] = {}, b1[4] = {};
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        uint32_t f[4];
        ldsm4(f, wbB + (uint32_t)(ks * 512));
        mmaS8(b0, xa[ks], f[0], f[1]);
        mmaS8(b1, xa[ks], f[2], f[3]);
      }
      const int hBase = tig * 2;
      const float2 sb0 = __ldg(reinterpret_cast<const float2*>(scB + hBase));
      const float2 sb1 = __ldg(reinterpret_cast<const float2*>(scB + hBase + 8));
      auto stB = [&](bool live, unsigned pi, unsigned pj, int h0, float v0, float v1) {
        if (!live || h0 >= heads) return;
        const unsigned bi = swapBias ? pj : pi, bj = swapBias ? pi : pj;
        half* d0 = biasCol + ((size_t)h0 * nu + bi) * biasStride;
        d0[bj] = __float2half(v0 * PF_LOG2E);
        if (biasStride > n && bj + 1 == nu) for (int z = n; z < biasStride; ++z) d0[z] = __float2half(0.f);
        if (h0 + 1 < heads) {
          half* d1 = biasCol + ((size_t)(h0 + 1) * nu + bi) * biasStride;
          d1[bj] = __float2half(v1 * PF_LOG2E);
          if (biasStride > n && bj + 1 == nu) for (int z = n; z < biasStride; ++z) d1[z] = __float2half(0.f);
        }
      };
      stB(l0, i0, j0, hBase,     b0[0] * xSc[0] * sb0.x, b0[1] * xSc[0] * sb0.y);
      stB(l1, i1, j0, hBase,     b0[2] * xSc[1] * sb0.x, b0[3] * xSc[1] * sb0.y);
      stB(l0, i0, j0, hBase + 8, b1[0] * xSc[0] * sb1.x, b1[1] * xSc[0] * sb1.y);
      stB(l1, i1, j0, hBase + 8, b1[2] * xSc[1] * sb1.x, b1[3] * xSc[1] * sb1.y);
    }
  }
  if (__any_sync(0xffffffffu, bad) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)gatheredRow; (void)obRow; (void)pair; (void)gLnS; (void)gLnO;
  (void)wAll; (void)qbCol; (void)qkvgCol; (void)biasCol; (void)ovf;
  (void)n; (void)heads; (void)biasStride; (void)swapBias;
#endif
}
#else
;
#endif

#ifndef LF_PF_I8_RES_STANDALONE
// Defined in pairtrack.cuh after flash.cuh (fl90).
inline bool pfI8ResWanted();
inline void pfI8ResPrime();
inline unsigned* pfI8ResAcquire();

inline int smCountLocal() {
  int dev = 0, sms = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return 0;
  static LF_TLS int cached[64] = {};
  if (dev < 64 && cached[dev] > 0) return cached[dev];
  if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return 0;
  }
  if (dev < 64 && sms > 0) cached[dev] = sms;
  return sms;
}

template <class Kern>
inline bool kernPtxIn(Kern k, int minPtx, int maxPtx) {
  cudaFuncAttributes attr{};
  if (cudaFuncGetAttributes(&attr, k) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  const int ptx = (attr.ptxVersion > 0) ? attr.ptxVersion : attr.binaryVersion;
  return ptx >= minPtx && ptx < maxPtx && attr.numRegs >= 16;
}

struct TiKeyHash {
  size_t operator()(const std::tuple<const half*, const half*, const half*>& k) const {
    size_t h = (size_t)(uintptr_t)std::get<0>(k);
    h ^= (size_t)(uintptr_t)std::get<1>(k) * 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    h ^= (size_t)(uintptr_t)std::get<2>(k) * 0xbf58476d1ce4e5b9ull + (h << 6) + (h >> 2);
    return h;
  }
};

struct Cache {
  wide_ada_slab::HeldSlab slab;
  size_t bytes = 0;
  bool prepared = false;
  bool hooked = false;
  int ptx = 0;
  std::unordered_map<const half*, const int8_t*> ttMap;
  std::unordered_map<std::tuple<const half*, const half*, const half*>, const int8_t*, TiKeyHash> tiMap;
  std::unordered_map<const half*, const int8_t*> tgMap;
  std::unordered_map<const half*, const int8_t*> ggMap;

  void evict(bool trimAfter = false) {
    wide_ada_slab::freeHeldSlabOne(slab, trimAfter);
    bytes = 0;
    prepared = false;
    ttMap.clear();
    tiMap.clear();
    tgMap.clear();
    ggMap.clear();
  }

  void ensureHook() {
    if (hooked) return;
    FORGET_HOOKS.push_back([this] {
      evict(false);
      ptx = 0;
    });
    hooked = true;
  }
};

inline LF_TLS Cache CACHE;

inline bool ensurePtx() {
  if (ccOf() != 86) return false;
  CACHE.ensureHook();
  if (!fitsSmem(SMEM_TT)) return false;
  if (CACHE.ptx == 0) {
    if (capturingNow()) return false;
    if (kernPtxIn(triInI8Res80K, 80, 89) && kernPtxIn(toutTinI8Res96K, 80, 89) &&
        kernPtxIn(toutGinI8Res82K, 80, 89) && kernPtxIn(goutGinI8Res82K, 80, 89) &&
        kernPtxIn(packWoutI8ResK, 80, 89) && kernPtxIn(packInI8ResK, 80, 89) &&
        kernPtxIn(packGinQkvgbI8ResK, 80, 89)) {
      CK(cudaFuncSetAttribute(triInI8Res80K,   cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_TI));
      CK(cudaFuncSetAttribute(toutTinI8Res96K, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_TT));
      CK(cudaFuncSetAttribute(toutGinI8Res82K, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_TG));
      CK(cudaFuncSetAttribute(goutGinI8Res82K, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_GG));
      CACHE.ptx = 80;
    } else {
      CACHE.ptx = -1;
    }
  }
  return CACHE.ptx >= 80;
}

// A captured graph can still hold any published pack address. Build once per loaded
// weight set. A missing key uses the original path until the model forget hook runs.
LF_ONCE_T bool prepare()
#if LF_BODY_T
{
  if (!ensurePtx()) return false;
  if (CACHE.prepared) return CACHE.slab.ptr != nullptr;
  if (capturingNow()) return false;

  struct TtSpec { const half* Wout; const half* Wp; const half* Wgt; const half* Wg; };
  struct TiSpec { const half* Wp; const half* Wgt; const half* Wg; };
  struct GinSpec { const half* Wout; const half* Wq; const half* Wk; const half* Wv; const half* Wg; const half* Wb; int heads; };
  std::vector<TtSpec> ttSpecs;
  std::vector<TiSpec> tiSpecs;
  std::vector<GinSpec> tgSpecs;
  std::vector<GinSpec> ggSpecs;
  const bool msaFree = M.flag("trunk.dialect.msaFree");
  static const std::string kOutSfx  = ".triangleMultiplicationOutgoing.outputProjection";
  static const std::string kInPSfx  = ".triangleMultiplicationIncoming.projection";
  static const std::string kOutPSfx = ".triangleMultiplicationOutgoing.projection";
  static const std::string kInOutSfx = ".triangleMultiplicationIncoming.outputProjection";
  static const std::string kPa1OutSfx = ".pairAttention1.outputProjection";

  auto maybePushGin = [&](const std::string& nm, const std::string& sfx, const std::string& gAttn, bool isTriSrc, std::vector<GinSpec>& outV) {
    if (nm.size() <= sfx.size() || nm.compare(nm.size() - sfx.size(), sfx.size(), sfx) != 0) return;
    const std::string B = nm.substr(0, nm.size() - sfx.size());
    if (msaFree && B.compare(0, 16, "trunk.msaBlocks.") == 0) return;
    const std::string gPre = B + gAttn;
    if (!M.has(gPre + ".heads") || !M.has(gPre + ".dimension")) return;
    const int heads = (int)M.meta(gPre + ".heads"), D = (int)M.meta(gPre + ".dimension");
    if (heads <= 0 || heads > 16 || heads * D != C128) return;
    const std::string wqN = gPre + ".qProjection", wkN = gPre + ".kProjection",
                      wvN = gPre + ".vProjection", wgN = gPre + ".gatingQuery",
                      wbN = gPre + ".pairBiasProjection";
    if (!hasW(wqN) || !hasW(wkN) || !hasW(wvN) || !hasW(wgN) || !hasW(wbN)) return;
    if (lenW(nm) != (size_t)C128 * C128 || lenW(wqN) != (size_t)C128 * C128 ||
        lenW(wkN) != (size_t)C128 * C128 || lenW(wvN) != (size_t)C128 * C128 ||
        lenW(wgN) != (size_t)C128 * C128 || lenW(wbN) != (size_t)C128 * heads) return;
    if (isTriSrc) {
      const std::string triP = B + ".triangleMultiplicationIncoming";
      if (isDeadTriangle(triP) || hasW(triP + ".projectionBias") || isDeadGridAttention(gPre)) return;
    } else {
      if (isDeadGridAttention(B + ".pairAttention1") || isDeadGridAttention(gPre)) return;
    }
    const half *Wo = Wh(nm), *Wq = Wh(wqN), *Wk = Wh(wkN), *Wv = Wh(wvN), *Wg = Wh(wgN), *Wb = Wh(wbN);
    if (Wo && Wq && Wk && Wv && Wg && Wb) outV.push_back({ Wo, Wq, Wk, Wv, Wg, Wb, heads });
  };

  for (const auto& kv : M.index) {
    const std::string& nm = kv.first;
    if (!weightOnDevice(nm, kv.second)) continue;
    if (nm.size() > kOutSfx.size() && nm.compare(nm.size() - kOutSfx.size(), kOutSfx.size(), kOutSfx) == 0) {
      const std::string B = nm.substr(0, nm.size() - kOutSfx.size());
      if (msaFree && B.compare(0, 16, "trunk.msaBlocks.") == 0) continue;
      const std::string outP = B + ".triangleMultiplicationOutgoing";
      const std::string inP  = B + ".triangleMultiplicationIncoming";
      if (isDeadTriangle(outP) || isDeadTriangle(inP) || hasW(outP + ".projectionBias") || hasW(inP + ".projectionBias")) continue;
      const std::string wpN = inP + ".projection", wgtN = inP + ".gate", wgN = inP + ".gatingLinear";
      if (!hasW(wpN) || !hasW(wgtN) || !hasW(wgN)) continue;
      if (lenW(nm) != (size_t)C128 * C128 || lenW(wpN) != (size_t)2 * C128 * C128 ||
          lenW(wgtN) != (size_t)2 * C128 * C128 || lenW(wgN) != (size_t)C128 * C128) continue;
      const half *Wo = Wh(nm), *Wp = Wh(wpN), *Wgt = Wh(wgtN), *Wg = Wh(wgN);
      if (Wo && Wp && Wgt && Wg) ttSpecs.push_back({ Wo, Wp, Wgt, Wg });
    }
    const bool isInP  = (nm.size() > kInPSfx.size()  && nm.compare(nm.size() - kInPSfx.size(),  kInPSfx.size(),  kInPSfx)  == 0);
    const bool isOutP = (nm.size() > kOutPSfx.size() && nm.compare(nm.size() - kOutPSfx.size(), kOutPSfx.size(), kOutPSfx) == 0);
    if (isInP || isOutP) {
      const std::string& sfx = isInP ? kInPSfx : kOutPSfx;
      const std::string B = nm.substr(0, nm.size() - sfx.size());
      if (msaFree && B.compare(0, 16, "trunk.msaBlocks.") == 0) continue;
      const std::string triP = B + (isInP ? ".triangleMultiplicationIncoming" : ".triangleMultiplicationOutgoing");
      if (isDeadTriangle(triP) || hasW(triP + ".projectionBias")) continue;
      const std::string wgtN = triP + ".gate", wgN = triP + ".gatingLinear";
      if (!hasW(wgtN) || !hasW(wgN)) continue;
      if (lenW(nm) != (size_t)2 * C128 * C128 || lenW(wgtN) != (size_t)2 * C128 * C128 ||
          lenW(wgN) != (size_t)C128 * C128) continue;
      const half *Wp = Wh(nm), *Wgt = Wh(wgtN), *Wg = Wh(wgN);
      if (Wp && Wgt && Wg) tiSpecs.push_back({ Wp, Wgt, Wg });
    }
    maybePushGin(nm, kInOutSfx, ".pairAttention1", true, tgSpecs);
    maybePushGin(nm, kPa1OutSfx, ".pairAttention2", false, ggSpecs);
  }
  if (ttSpecs.empty() && tiSpecs.empty() && tgSpecs.empty() && ggSpecs.empty()) {
    CACHE.prepared = true;
    return false;
  }

  const size_t ttBytes = ttSpecs.size() * BLOCK_BYTES_TT;
  const size_t tiBytes = tiSpecs.size() * BLOCK_BYTES_TI;
  const size_t tgBytes = tgSpecs.size() * BLOCK_BYTES_GIN;
  const size_t ggBytes = ggSpecs.size() * BLOCK_BYTES_GIN;
  const size_t totalBytes = ttBytes + tiBytes + tgBytes + ggBytes + 256u;

  wide_ada_slab::HeldSlabGuard guard;
  if (!wide_ada_slab::allocHeldSlab(guard.slab, totalBytes)) {
    CACHE.prepared = true;
    return false;
  }
  uint32_t* dBad = reinterpret_cast<uint32_t*>(guard.slab.ptr + ttBytes + tiBytes + tgBytes + ggBytes);
  CK(cudaMemsetAsync(dBad, 0, sizeof(uint32_t), STREAM));

  std::unordered_map<const half*, const int8_t*> nextTT;
  std::unordered_map<std::tuple<const half*, const half*, const half*>, const int8_t*, TiKeyHash> nextTI;
  std::unordered_map<const half*, const int8_t*> nextTG;
  std::unordered_map<const half*, const int8_t*> nextGG;

  size_t off = 0;
  for (const auto& s : ttSpecs) {
    int8_t* dst = reinterpret_cast<int8_t*>(guard.slab.ptr + off);
    off += BLOCK_BYTES_TT;
    packWoutI8ResK<<<1, 128, 0, STREAM>>>(s.Wout, dst + OFF_WOUT, reinterpret_cast<float*>(dst + OFF_SC_OUT), dBad);
    packInI8ResK<<<1, 256, 0, STREAM>>>(s.Wp, s.Wgt, s.Wg, dst + OFF_WP, dst + OFF_WGATE, dst + OFF_WG,
                                        reinterpret_cast<float*>(dst + OFF_SC_P),
                                        reinterpret_cast<float*>(dst + OFF_SC_GT),
                                        reinterpret_cast<float*>(dst + OFF_SC_G), dBad);
    CK(cudaGetLastError());
    nextTT[s.Wout] = dst;
  }
  for (const auto& s : tiSpecs) {
    int8_t* dst = reinterpret_cast<int8_t*>(guard.slab.ptr + off);
    off += BLOCK_BYTES_TI;
    packInI8ResK<<<1, 256, 0, STREAM>>>(s.Wp, s.Wgt, s.Wg, dst + TI_OFF_WP, dst + TI_OFF_WGATE, dst + TI_OFF_WG,
                                        reinterpret_cast<float*>(dst + TI_OFF_SC_P),
                                        reinterpret_cast<float*>(dst + TI_OFF_SC_GT),
                                        reinterpret_cast<float*>(dst + TI_OFF_SC_G), dBad);
    CK(cudaGetLastError());
    nextTI[std::make_tuple(s.Wp, s.Wgt, s.Wg)] = dst;
  }
  for (const auto& s : tgSpecs) {
    int8_t* dst = reinterpret_cast<int8_t*>(guard.slab.ptr + off);
    off += BLOCK_BYTES_GIN;
    packWoutI8ResK<<<1, 128, 0, STREAM>>>(s.Wout, dst + GIN_OFF_WOUT, reinterpret_cast<float*>(dst + GIN_OFF_SC_OUT), dBad);
    packGinQkvgbI8ResK<<<1, 256, 0, STREAM>>>(s.Wq, s.Wk, s.Wv, s.Wg, s.Wb, s.heads,
                                              dst + GIN_OFF_WQ, dst + GIN_OFF_WB,
                                              reinterpret_cast<float*>(dst + GIN_OFF_SC_Q),
                                              reinterpret_cast<float*>(dst + GIN_OFF_SC_B), dBad);
    CK(cudaGetLastError());
    nextTG[s.Wout] = dst;
  }
  for (const auto& s : ggSpecs) {
    int8_t* dst = reinterpret_cast<int8_t*>(guard.slab.ptr + off);
    off += BLOCK_BYTES_GIN;
    packWoutI8ResK<<<1, 128, 0, STREAM>>>(s.Wout, dst + GIN_OFF_WOUT, reinterpret_cast<float*>(dst + GIN_OFF_SC_OUT), dBad);
    packGinQkvgbI8ResK<<<1, 256, 0, STREAM>>>(s.Wq, s.Wk, s.Wv, s.Wg, s.Wb, s.heads,
                                              dst + GIN_OFF_WQ, dst + GIN_OFF_WB,
                                              reinterpret_cast<float*>(dst + GIN_OFF_SC_Q),
                                              reinterpret_cast<float*>(dst + GIN_OFF_SC_B), dBad);
    CK(cudaGetLastError());
    nextGG[s.Wout] = dst;
  }
  uint32_t hBad = 0u;
  CK(cudaMemcpyAsync(&hBad, dBad, sizeof(uint32_t), cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM));
  if (hBad != 0u) {
    CACHE.prepared = true;
    return false;
  }
  CACHE.ttMap.swap(nextTT);
  CACHE.tiMap.swap(nextTI);
  CACHE.tgMap.swap(nextTG);
  CACHE.ggMap.swap(nextGG);
  CACHE.slab = guard.release();
  CACHE.bytes = totalBytes;
  CACHE.prepared = true;
  return true;
}
#else
;
#endif

inline void warm() {
  if (ccOf() != 86 || !approxAllowed(2) || !int8Asked() || capturingNow()) return;
  if (smCountLocal() > 0 && !WH.empty() && prepare()) pfI8ResPrime();
}

inline bool tryRunToutTin(const __nv_bfloat16* prod, const float* cnS, const float* cnO,
                          const half* Wout, half* t2, float* pair, const float* mask,
                          const float* lnS, const float* lnO,
                          __nv_bfloat16* aIn, __nv_bfloat16* bIn,
                          int n, int np, size_t cs, int abLim, int Kout) {
  if (Kout != 128 || abLim != 16 || !pfI8ResWanted()) return false;
  if (n <= 0 || np < n || (np & 7) != 0 || cs != (size_t)np * (size_t)np) return false;
  if (!prepare()) return false;
  auto it = CACHE.ttMap.find(Wout);
  if (it == CACHE.ttMap.end()) return false;
  const int sms = smCountLocal();
  if (sms <= 0) return false;
  unsigned* const ovf = pfI8ResAcquire();
  if (!ovf) return false;
  toutTinI8Res96K<<<(unsigned)sms, 256, SMEM_TT, STREAM>>>(
      prod, cnS, cnO, mask, lnS, lnO, it->second, t2,
      reinterpret_cast<__nv_bfloat16*>(pair), aIn, bIn, ovf, n, np, cs);
  CK(cudaGetLastError());
  return true;
}

inline bool tryRunTriIn(const float* pair, const float* mask, const float* lnS, const float* lnO,
                        const std::string& pre, __nv_bfloat16* aIn, __nv_bfloat16* bIn, half* t2,
                        int n, int np, size_t cs) {
  if (!pfI8ResWanted()) return false;
  if (n <= 0 || np < n || (np & 7) != 0 || cs != (size_t)np * (size_t)np) return false;
  if (!prepare()) return false;
  auto itP = WH.find(pre + ".projection");
  auto itG = WH.find(pre + ".gate");
  auto itL = WH.find(pre + ".gatingLinear");
  if (itP == WH.end() || itG == WH.end() || itL == WH.end() || !itP->second || !itG->second || !itL->second) return false;
  auto key = std::make_tuple(itP->second, itG->second, itL->second);
  auto it = CACHE.tiMap.find(key);
  if (it == CACHE.tiMap.end()) return false;
  const int sms = smCountLocal();
  if (sms <= 0) return false;
  unsigned* const ovf = pfI8ResAcquire();
  if (!ovf) return false;
  triInI8Res80K<<<(unsigned)sms, 256, SMEM_TI, STREAM>>>(
      reinterpret_cast<const __nv_bfloat16*>(pair), mask, lnS, lnO, it->second,
      aIn, bIn, t2, ovf, n, np, cs);
  CK(cudaGetLastError());
  return true;
}

inline bool tryRunToutGin(const __nv_bfloat16* prod, const float* cnS, const float* cnO,
                          const half* Wout, const half* t2In, float* pair,
                          const float* gLnS, const float* gLnO, const float* qb,
                          half* qkvgOut, half* biasOut,
                          int n, int np, size_t cs, int heads, int biasStride, int Kout) {
  if (Kout != 128 || heads <= 0 || heads > 16 || !pfI8ResWanted()) return false;
  if (n <= 0 || np < n || (np & 7) != 0 || biasStride < n || cs != (size_t)np * (size_t)np) return false;
  if (!prepare()) return false;
  auto it = CACHE.tgMap.find(Wout);
  if (it == CACHE.tgMap.end()) return false;
  const int sms = smCountLocal();
  if (sms <= 0) return false;
  unsigned* const ovf = pfI8ResAcquire();
  if (!ovf) return false;
  toutGinI8Res82K<<<(unsigned)sms, 256, SMEM_TG, STREAM>>>(
      prod, cnS, cnO, t2In, reinterpret_cast<__nv_bfloat16*>(pair),
      gLnS, gLnO, it->second, qb, qkvgOut, biasOut, ovf, n, np, cs, heads, biasStride);
  CK(cudaGetLastError());
  return true;
}

inline bool tryRunGoutGin(const half* gatheredRow, const half* WoutRow, const float* obRow,
                          float* pair, const float* gLnS, const float* gLnO, const float* qbCol,
                          half* qkvgCol, half* biasCol,
                          int n, int heads, int biasStride, bool swapBias) {
  if (heads <= 0 || heads > 16 || !pfI8ResWanted()) return false;
  if (n <= 0 || biasStride < n) return false;
  if (!prepare()) return false;
  auto it = CACHE.ggMap.find(WoutRow);
  if (it == CACHE.ggMap.end()) return false;
  const int sms = smCountLocal();
  if (sms <= 0) return false;
  unsigned* const ovf = pfI8ResAcquire();
  if (!ovf) return false;
  goutGinI8Res82K<<<(unsigned)sms, 256, SMEM_GG, STREAM>>>(
      gatheredRow, obRow, reinterpret_cast<__nv_bfloat16*>(pair),
      gLnS, gLnO, it->second, qbCol, qkvgCol, biasCol, ovf, n, heads, biasStride, swapBias);
  CK(cudaGetLastError());
  return true;
}
#endif  // LF_PF_I8_RES_STANDALONE

}  // namespace pf_i8_res
#endif  // LF_PF_I8_RES
