// Ampere (sm_80..sm_88) INT8 IMMA (--fp8) cross-module pairformer fusion for C=128 PAIR16.
//
// Dissolves the #411 (pairfuse80.cuh 16-bit register fusion) vs #412/#414 (unfused INT8) tradeoff
// by putting mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 INSIDE #411's register-fused kernels:
//   1. toutTin80I8K       (TriOut outgoing -> TriIn incoming)      : M=128, 256t (8w), 35.0 KB SMEM, NC=64 (8-iter, -50% BAR.SYNC), 16 warps/SM
//   2. toutGin80I8K       (TriOut incoming -> GridRow In + bias)   : M=128, 256t (8w), 35.0 KB SMEM, 16 warps/SM, 4x lower L2 weight traffic
//   3. goutGin80I8K       (GridRow Out -> GridCol In + bias)       : M=128 (16x8 2D tile), 256t (8w), 16.0 KB SMEM, 16 warps/SM, 0 Gs SMEM
//   4. goutTrans80I8K<NH> (GridCol Out -> PairTransition SwiGLU    : M=64 (8x8 2D tile), 128t (4w), 41.25 KB SMEM, 3 CTAs/SM on A100/A30,
//                          + optional NH=16 #549 TRANS_HEADS)        2-op pf8_i2f (zero LOP3), hoisted xInv (-512 FMUL/CTA), fmaf quant
//
// Zero-shuffle Phase1 -> LN -> Phase2 handoff via offline k_log(k_phys) + perm32 weight packing.
// Full numerical safety: two-pass centered variance (+1e-5f), uint32_t bit-max NaN detection,
// NaN/Inf propagation in every weight packer and dynamic quantizer (zero vs non-finite separated),
// branchless 2-op FP16-max inline exact-FP32 fixup (0 B spills), CTA-uniform overflow guard in
// goutTrans80I8K (0 B spills), 0 B stack/spills across sm_75..sm_120a, CUDA-Graph safe,
// free-memory-independent upfront Option-A preparation with single contiguous wide_ada_slab::HeldSlab
// slabs (tracked in MODEL_SLAB_HELD_BYTES), peak-VRAM evict-before-alloc replacement, and clean
// decline fallback to 16-bit pairfuse80 on OOM (--serve safe).
// On for OpenBind-0, Boltz-2 and RosettaFold3 since FoldBench passed them on an A100 (--fp8, seeds 42 and 43);
// --define=LF_PAIRFUSE80_I8=0: off. MODEL_ON is set as a model loads.
// The M=128 bridges and transition default to 1. On Ampere their default model gate
// is sm_80 Boltz-2 --fp8 (V2_MODEL_ON in af3.cu). TRANS_HEADS remains opt-in.
// On Ada, m128TransSm89() separately enables the M=128 transition by default except
// on 58-SM cards. Both paths still check model, mode, shared memory and tile counts.
#pragma once
#include "kshard.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#ifndef __CUDACC_RTC__
#include <cstdint>
#include <cstddef>
#else
typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef unsigned long long size_t;
#ifndef SIZE_MAX
#define SIZE_MAX (~(size_t)0)
#endif
#endif
#ifndef LF_PAIRFUSE80_I8_STANDALONE
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <vector>
#endif

#ifndef LF_PAIRFUSE80_I8
#define LF_PAIRFUSE80_I8 1
#endif
#ifndef LF_PAIRFUSE80_I8_SM89
#define LF_PAIRFUSE80_I8_SM89 1
#endif
#ifndef LF_PAIRFUSE80_I8_TRANS_M128_SM89
#define LF_PAIRFUSE80_I8_TRANS_M128_SM89 1
#endif
// (an L4, 58 SMs at 72 W, keeps the transition's smaller tiles: its trunk took 0.5 and 1.3% longer with these at 600 and 800 tokens,
//  RDK's timings; 1 = there as well)
#ifndef LF_PAIRFUSE80_I8_TRANS_M128_L4
#define LF_PAIRFUSE80_I8_TRANS_M128_L4 0
#endif
#define LF_PAIRFUSE80_I8_TRANS_M128_ON (LF_PAIRFUSE80_I8_TRANS_M128 || LF_PAIRFUSE80_I8_TRANS_M128_SM89)
#ifndef LF_PAIRFUSE80_I8_ALL
#define LF_PAIRFUSE80_I8_ALL 0
#endif
#ifndef LF_PAIRFUSE80_I8_V2_ALL
#define LF_PAIRFUSE80_I8_V2_ALL 0
#endif
// Default LF_PAIRFUSE80_I8 (1): scored on sm_80 (A100/A30) Boltz-2 --fp8 (V2_MODEL_ON);
// 0 disables (LF_PAIRFUSE80_I8=0 disables both), 2 (or _V2_ALL=1) opts in sm_86/sm_87 & other MODEL_ON models.
#ifndef LF_PAIRFUSE80_I8_BRIDGES
#define LF_PAIRFUSE80_I8_BRIDGES 1   // (1: on an A100, Boltz-2 --fp8)
#endif
#ifndef LF_PAIRFUSE80_I8_RHAD128
#define LF_PAIRFUSE80_I8_RHAD128 0
#endif
// Remember explicit per-bridge switches before BRIDGES / RHAD128 supply their defaults so
// opting into one bridge (or RHAD128 under --approx) stays local and never enables other
// bridges, TRANS_M128, or V2 transition admission.
#if (defined(LF_PAIRFUSE80_I8_TOUTTIN) && LF_PAIRFUSE80_I8_TOUTTIN) || \
    (defined(LF_PAIRFUSE80_I8_TIN) && LF_PAIRFUSE80_I8_TIN)
#define LF_PAIRFUSE80_I8_TOUTTIN_EXPLICIT 1
#else
#define LF_PAIRFUSE80_I8_TOUTTIN_EXPLICIT 0
#endif
#if (defined(LF_PAIRFUSE80_I8_TOUTGIN) && LF_PAIRFUSE80_I8_TOUTGIN) || \
    (defined(LF_PAIRFUSE80_I8_GIN) && LF_PAIRFUSE80_I8_GIN)
#define LF_PAIRFUSE80_I8_TOUTGIN_EXPLICIT 1
#else
#define LF_PAIRFUSE80_I8_TOUTGIN_EXPLICIT 0
#endif
#if (defined(LF_PAIRFUSE80_I8_GOUTGIN) && LF_PAIRFUSE80_I8_GOUTGIN) || \
    (defined(LF_PAIRFUSE80_I8_GOUT_GIN) && LF_PAIRFUSE80_I8_GOUT_GIN)
#define LF_PAIRFUSE80_I8_GOUTGIN_EXPLICIT 1
#else
#define LF_PAIRFUSE80_I8_GOUTGIN_EXPLICIT 0
#endif
#ifndef LF_PAIRFUSE80_I8_TOUTTIN
#define LF_PAIRFUSE80_I8_TOUTTIN (LF_PAIRFUSE80_I8_BRIDGES || LF_PAIRFUSE80_I8_RHAD128)
#endif
#ifndef LF_PAIRFUSE80_I8_TOUTGIN
#define LF_PAIRFUSE80_I8_TOUTGIN (LF_PAIRFUSE80_I8_BRIDGES || LF_PAIRFUSE80_I8_RHAD128)
#endif
#ifndef LF_PAIRFUSE80_I8_GOUTGIN
#define LF_PAIRFUSE80_I8_GOUTGIN (LF_PAIRFUSE80_I8_BRIDGES || LF_PAIRFUSE80_I8_RHAD128)
#endif
#ifndef LF_PAIRFUSE80_I8_TIN
#define LF_PAIRFUSE80_I8_TIN (LF_PAIRFUSE80_I8_ALL || LF_PAIRFUSE80_I8_TOUTTIN)
#endif
#ifndef LF_PAIRFUSE80_I8_GIN
#define LF_PAIRFUSE80_I8_GIN (LF_PAIRFUSE80_I8_ALL || LF_PAIRFUSE80_I8_TOUTGIN)
#endif
#ifndef LF_PAIRFUSE80_I8_GOUT_GIN
#define LF_PAIRFUSE80_I8_GOUT_GIN (LF_PAIRFUSE80_I8_ALL || LF_PAIRFUSE80_I8_GOUTGIN)
#endif
#ifndef LF_PAIRFUSE80_I8_TRANS
#define LF_PAIRFUSE80_I8_TRANS 1
#endif
#ifndef LF_PAIRFUSE80_I8_TRANS_HEADS
#define LF_PAIRFUSE80_I8_TRANS_HEADS LF_PAIRFUSE80_I8_ALL
#endif
#ifndef LF_PAIRFUSE80_I8_TRANS_V2
#define LF_PAIRFUSE80_I8_TRANS_V2 LF_PAIRFUSE80_I8_ALL
#endif
#ifndef LF_PAIRFUSE80_I8_TRANS_M128
#define LF_PAIRFUSE80_I8_TRANS_M128 1
#endif
#define LF_PAIRFUSE80_I8_TRANS_USES_V2 (LF_PAIRFUSE80_I8_ALL || LF_PAIRFUSE80_I8_V2_ALL || \
                                       LF_PAIRFUSE80_I8_TRANS_HEADS || LF_PAIRFUSE80_I8_TRANS_V2 || LF_PAIRFUSE80_I8_TRANS_M128)
#define LF_PAIRFUSE80_I8_V2_ANY (LF_PAIRFUSE80_I8_ALL || LF_PAIRFUSE80_I8_BRIDGES || LF_PAIRFUSE80_I8_TOUTTIN || LF_PAIRFUSE80_I8_TOUTGIN || LF_PAIRFUSE80_I8_GOUTGIN || LF_PAIRFUSE80_I8_TIN || LF_PAIRFUSE80_I8_GIN || LF_PAIRFUSE80_I8_GOUT_GIN || LF_PAIRFUSE80_I8_TRANS_HEADS || LF_PAIRFUSE80_I8_TRANS_V2 || LF_PAIRFUSE80_I8_TRANS_M128)
#define LF_PAIRFUSE80_I8_TRANS_ON ((LF_PAIRFUSE80_I8 || LF_PAIRFUSE80_I8_SM89 || LF_PAIRFUSE80_I8_ALL || LF_PAIRFUSE80_I8_TRANS_HEADS || LF_PAIRFUSE80_I8_TRANS_V2 || LF_PAIRFUSE80_I8_TRANS_M128) && LF_PAIRFUSE80_I8_TRANS)
#define LF_PAIRFUSE80_I8_ANY (LF_PAIRFUSE80_I8 || LF_PAIRFUSE80_I8_SM89 || LF_PAIRFUSE80_I8_V2_ANY)
#ifndef LN_VEC16
#define LN_VEC16 1
#endif
#ifndef LN_VEC_MIN_K
#define LN_VEC_MIN_K 8
#endif

namespace pairfuse80_i8 {

constexpr int C128 = 128;
constexpr int NQ128 = 512;
constexpr float PF8_LOG2E = 1.4426950408889634074f;

[[maybe_unused]] constexpr size_t SMEM_TOUT_TIN_I8   = 35840; // max(128*136*2 + 1024 = 35840, 2*8192 + 2*16*136*2 = 25088) = 35.0 KB
[[maybe_unused]] constexpr size_t SMEM_TOUT_GIN_I8   = 35840; // max(128*136*2 + 1024 = 35840, 2*8192 = 16384) = 35.0 KB
[[maybe_unused]] constexpr size_t SMEM_GOUT_GIN_I8   = 16384; // 2 * 8192 (0 Gs SMEM) = 16.0 KB
// Build the M=64 transition with a 2-slot ring on sm_86. Each device image
// sizes its own array in this build so an sm_80 image running on an sm_86 GPU
// cannot receive a 32 KiB launch for a 42,240-byte ring layout.
#ifndef LF_GT_2ST_SM86
#define LF_GT_2ST_SM86 0
#endif
#if LF_GT_2ST_SM86 != 0 && LF_GT_2ST_SM86 != 1
#error "LF_GT_2ST_SM86 must be 0 or 1"
#endif
#if LF_GT_2ST_SM86
[[maybe_unused]] constexpr size_t SMEM_GOUT_TRANS_I8 = 0; // all static, no dynamic launch bytes
#else
[[maybe_unused]] constexpr size_t SMEM_GOUT_TRANS_I8 = 42240; // 16384 Zmid + 3 * 8448 ring + 512 invW2 = 41.25 KB (<= 48 KB)
#endif
[[maybe_unused]] constexpr size_t SMEM_GOUT_TRANS_I8_M128 = 46336; // 3 * 8448 ring + 512 invW2 + 16384 hSm + 4096 acc15 = 45.25 KB (<= 48 KB, 2 CTAs/SM on sm_80 & sm_86)

constexpr uint32_t TR_STG_BYTES = 64u * 128u + 64u * 4u; // 8,448 B per transition stage

[[maybe_unused]] constexpr size_t WOUT_PACKED_BYTES = 16384 + 128 * sizeof(float);                           // 16,896 B
[[maybe_unused]] constexpr size_t WTIN_PACKED_BYTES = 20 * 4096 + (256 + 256 + 128) * sizeof(float);         // 84,480 B
[[maybe_unused]] constexpr size_t WGIN_PACKED_BYTES = 65536 + 2048 + (512 + 16) * sizeof(float);             // 69,696 B

__host__ __device__ constexpr size_t transPackedBytes(int I) {
  return (size_t)(I >> 6) * 3u * TR_STG_BYTES + (size_t)C128 * sizeof(float);
}

// -----------------------------------------------------------------------------
// Low-level Ampere PTX & bit helpers
// -----------------------------------------------------------------------------
__device__ __forceinline__ uint32_t pf8_sm(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}

__device__ __forceinline__ void pf8_cp16(uint32_t dst, const void* src, bool ok) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
#else
  (void)dst; (void)src; (void)ok; __trap();
#endif
}

__device__ __forceinline__ void pf8_cpCommit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void pf8_cpWait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ void pf8_ldsm4(uint32_t (&r)[4], uint32_t a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
#else
  (void)r; (void)a; __trap();
#endif
}

__device__ __forceinline__ void pf8_ldsm4t(uint32_t (&r)[4], uint32_t a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
#else
  (void)r; (void)a; __trap();
#endif
}

__device__ __forceinline__ void pf8_mmaS8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)c; (void)a; (void)b0; (void)b1; __trap();
#endif
}

__device__ __forceinline__ void pf8_mmaS8_0(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {0,0,0,0};\n"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)d; (void)a; (void)b0; (void)b1; __trap();
#endif
}

__device__ __forceinline__ void pf8_mmaF16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)c; (void)a; (void)b0; (void)b1; __trap();
#endif
}

__device__ __forceinline__ void pf8_q4Transpose(uint32_t (&w)[4], int lane) {
  const bool o1 = lane & 1, o2 = lane & 2;
  uint32_t r0 = __shfl_xor_sync(~0u, o1 ? w[0] : w[1], 1);
  uint32_t r1 = __shfl_xor_sync(~0u, o1 ? w[2] : w[3], 1);
  if (o1) { w[0] = r0; w[2] = r1; } else { w[1] = r0; w[3] = r1; }
  uint32_t s0 = __shfl_xor_sync(~0u, o2 ? w[0] : w[2], 2);
  uint32_t s1 = __shfl_xor_sync(~0u, o2 ? w[1] : w[3], 2);
  if (o2) { w[0] = s0; w[1] = s1; } else { w[2] = s0; w[3] = s1; }
}

// 2-op exact int32->float for |n| < 2^22 (C=128 max = 128*127^2 = 2,064,512 < 4,194,304):
// single IADD3 + FADD (zero LOP3!). Bit-exact because n + 0x400000 is in [1, 0x7FFFFF].
__device__ __forceinline__ float pf8_i2f(int n) {
  return __uint_as_float((uint32_t)n + 0x4B400000u) - 12582912.f;
}

__device__ __forceinline__ float pf8_sigm(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(x * 0.5f));
  return fmaf(0.5f, t, 0.5f);
}

__device__ __forceinline__ float pf8_rcp(float x) {
  float r;
  asm("rcp.rn.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

// Single-instruction approximate reciprocal (MUFU.RCP, < 2^-23 rel err vs 7-bit int8)
// avoiding ptxas's 14-instruction CALL.REL Newton-Raphson rcp.rn helper in opt-in V2 kernels.
__device__ __forceinline__ float pf8_rcpFast(float x) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ float pf8_magicF(int n) {
  return __uint_as_float((uint32_t)n + 0x4B400000u);
}

__device__ __forceinline__ float pf8_siluHalf(float ha) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(ha));
  return fmaf(ha, t, ha);
}

__device__ __forceinline__ uint32_t pf8_absBits(float v) {
  return __float_as_uint(v) & 0x7fffffffu;
}

__device__ __forceinline__ uint32_t pf8_quadMaxBits(uint32_t u) {
  u = max(u, __shfl_xor_sync(~0u, u, 1));
  u = max(u, __shfl_xor_sync(~0u, u, 2));
  return u;
}

// Round-to-nearest-even float -> int8x4 for |x| <= 127 via IEEE-754 magic bias FMA + __byte_perm.
__device__ __forceinline__ uint32_t pf8_packS8x4(float a, float b, float c, float d, float qs) {
  const uint32_t b0 = __float_as_uint(fmaf(a, qs, 12582912.f));
  const uint32_t b1 = __float_as_uint(fmaf(b, qs, 12582912.f));
  const uint32_t b2 = __float_as_uint(fmaf(c, qs, 12582912.f));
  const uint32_t b3 = __float_as_uint(fmaf(d, qs, 12582912.f));
  return __byte_perm(__byte_perm(b0, b1, 0x0040), __byte_perm(b2, b3, 0x0040), 0x5410);
}

__device__ __forceinline__ uint32_t pf8_packBf2(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&v);
#else
  (void)a; (void)b; return 0u;
#endif
}

__device__ __forceinline__ float2 pf8_bf2f(uint32_t u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
#else
  (void)u; return make_float2(0.f, 0.f);
#endif
}

__device__ __forceinline__ uint32_t pf8_packH2(float a, float b) {
  half2 v = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&v);
}

// Branchless 2-op IEEE-754 half2 Inf/NaN detector (bit 15 or bit 31 set iff either half has exp==31).
__device__ __forceinline__ uint32_t pf8_h2NfBits(uint32_t u) {
  return (u & 0x7C007C00u) + 0x04000400u;
}
__device__ __forceinline__ uint32_t pf8_h1NfBits(half h) {
  return (((uint32_t)__half_as_ushort(h) & 0x7C00u) + 0x0400u);
}

// -----------------------------------------------------------------------------
// Index bijections (verified 1-to-1)
// -----------------------------------------------------------------------------
__host__ __device__ __forceinline__ int pf8_perm32(int cl) {
  return (cl & ~31) + ((cl >> 1) & 3) * 8 + ((cl >> 3) & 3) * 2 + (cl & 1);
}

__host__ __device__ __forceinline__ int pf8_klog128(int kPhys) {
  const int ks = kPhys >> 5, kp = kPhys & 31;
  return (ks << 5) | (((kp >> 2) & 3) << 3) | ((kp >> 4) << 2) | (kp & 3);
}

__host__ __device__ __forceinline__ int pf8_kperm32_w2(int kPhys) {
  const int hi16 = kPhys >> 4, tig = (kPhys >> 2) & 3, sub = kPhys & 3;
  const int nt = (hi16 << 1) + (sub >> 1);
  return (nt << 3) + (tig << 1) + (sub & 1);
}

__host__ __device__ __forceinline__ int pf8_sw32(int r, int c16) {
  return r * 32 + ((c16 ^ ((r >> 2) & 1)) << 4);
}
__host__ __device__ __forceinline__ int pf8_sw128(int r, int c) {
  return r * 128 + (c ^ ((r & 7) << 3));
}
__host__ __device__ __forceinline__ int pf8_sw128b(int r, int c16) {
  return r * 128 + ((c16 ^ (r & 7)) << 4);
}
__host__ __device__ __forceinline__ int pf8_sw64b(int r, int c16) {
  return r * 64 + ((c16 ^ ((r >> 1) & 3)) << 4);
}

// -----------------------------------------------------------------------------
// CuBeans-evolved exact orthogonal RHad128 (Q_128 = H_128 * D_128) helpers for C=128 bridges
// (af3/src/bean/pairfuse80_i8_rhad128.bean):
//   - Offline weight packers apply H_128 * D_128 in SMEM on logK = 0..127 (untouched weights on disk).
//   - Runtime quantizers apply the identical H_128 * D_128 in-register on one row at a time
//     (logK = ks*32 + tig*8 + e): local WHT_8 (e) + 2 quad shuffles (tig) + local WHT_4 (ks).
//   - Phase-2 reloads the just-written L1-hot pair row directly instead of holding zNew[2][16]
//     live across Phase 1 -> Phase 2 (-32 regs), guaranteeing strict 0 B spills on sm_75/80/86!
// -----------------------------------------------------------------------------
static constexpr uint64_t PF8_RHAD128_M0  = 0x965a3c69a5c3695aULL;
static constexpr uint64_t PF8_RHAD128_M1  = 0x3c96a55a693cc3a5ULL;
static constexpr float PF8_INV_SQRT128    = 0.08838834764831845f;

__device__ __forceinline__ float pf8_rhad128_signScale(int logK) {
  const uint64_t m = (logK < 64) ? PF8_RHAD128_M0 : PF8_RHAD128_M1;
  const bool neg = ((m >> (logK & 63)) & 1ULL) != 0ULL;
  return neg ? -PF8_INV_SQRT128 : PF8_INV_SQRT128;
}

__device__ __forceinline__ float pf8_rhad128_pack_smem(float wv, int logK) {
  __shared__ float smW[C128];
  smW[logK] = wv * pf8_rhad128_signScale(logK);
  __syncthreads();
#pragma unroll
  for (int s = 1; s < C128; s <<= 1) {
    const float a = smW[logK];
    const float b = smW[logK ^ s];
    __syncthreads();
    smW[logK] = ((logK & s) != 0) ? (b - a) : (a + b);
    __syncthreads();
  }
  return smW[logK];
}

template <bool FAST_RCP>
__device__ __forceinline__ void pf8_finishRHad128Single(
    float (&v)[4][8], bool isLive, int tig,
    uint32_t& p00, uint32_t& p01, uint32_t& p10, uint32_t& p11,
    uint32_t& p20, uint32_t& p21, uint32_t& p30, uint32_t& p31,
    float& xInvOut) {
  auto bf = [](float& a, float& b) { const float t = a + b; b = a - b; a = t; };
  const bool hi1 = (tig & 1) != 0;
  const bool hi2 = (tig & 2) != 0;
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const uint64_t m = (ks < 2) ? PF8_RHAD128_M0 : PF8_RHAD128_M1;
    const uint32_t s8 = (uint32_t)((m >> (((ks & 1) * 32) + tig * 8)) & 0xffu);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      v[ks][e] *= ((s8 & (1u << e)) ? -PF8_INV_SQRT128 : PF8_INV_SQRT128);
    }
    bf(v[ks][0], v[ks][1]); bf(v[ks][2], v[ks][3]); bf(v[ks][4], v[ks][5]); bf(v[ks][6], v[ks][7]);
    bf(v[ks][0], v[ks][2]); bf(v[ks][1], v[ks][3]); bf(v[ks][4], v[ks][6]); bf(v[ks][5], v[ks][7]);
    bf(v[ks][0], v[ks][4]); bf(v[ks][1], v[ks][5]); bf(v[ks][2], v[ks][6]); bf(v[ks][3], v[ks][7]);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float o1 = __shfl_xor_sync(~0u, v[ks][e], 1);
      v[ks][e] = hi1 ? (o1 - v[ks][e]) : (v[ks][e] + o1);
      const float o2 = __shfl_xor_sync(~0u, v[ks][e], 2);
      v[ks][e] = hi2 ? (o2 - v[ks][e]) : (v[ks][e] + o2);
    }
  }
  uint32_t uMax = 0u;
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    bf(v[0][e], v[1][e]);
    bf(v[2][e], v[3][e]);
    bf(v[0][e], v[2][e]);
    bf(v[1][e], v[3][e]);
    if (isLive) {
      uMax = max(uMax, max(pf8_absBits(v[0][e]), pf8_absBits(v[1][e])));
      uMax = max(uMax, max(pf8_absBits(v[2][e]), pf8_absBits(v[3][e])));
    }
  }
  uMax = pf8_quadMaxBits(uMax);
  const float mx = __uint_as_float(uMax);
  const bool ok = isLive && (uMax > 0x0d800000u && uMax < 0x7f800000u);
  const float qs = ok ? (FAST_RCP ? (126.99f * pf8_rcpFast(mx)) : (126.999f * pf8_rcp(mx))) : 0.f;
  xInvOut = !isLive ? 0.f : (uMax >= 0x7f800000u ? __int_as_float(0x7fc00000)
                                                 : (ok ? mx * (FAST_RCP ? (1.f / 126.99f) : (1.f / 126.999f)) : 0.f));
  p00 = ok ? pf8_packS8x4(v[0][0], v[0][1], v[0][2], v[0][3], qs) : 0u;
  p01 = ok ? pf8_packS8x4(v[0][4], v[0][5], v[0][6], v[0][7], qs) : 0u;
  p10 = ok ? pf8_packS8x4(v[1][0], v[1][1], v[1][2], v[1][3], qs) : 0u;
  p11 = ok ? pf8_packS8x4(v[1][4], v[1][5], v[1][6], v[1][7], qs) : 0u;
  p20 = ok ? pf8_packS8x4(v[2][0], v[2][1], v[2][2], v[2][3], qs) : 0u;
  p21 = ok ? pf8_packS8x4(v[2][4], v[2][5], v[2][6], v[2][7], qs) : 0u;
  p30 = ok ? pf8_packS8x4(v[3][0], v[3][1], v[3][2], v[3][3], qs) : 0u;
  p31 = ok ? pf8_packS8x4(v[3][4], v[3][5], v[3][6], v[3][7], qs) : 0u;
}

template <int LDP>
__device__ __forceinline__ void pf8_quantPs2RowsRHad128(
    const __nv_bfloat16* __restrict__ Ps, const float* __restrict__ stat, int R,
    const float* __restrict__ cnScale, const float* __restrict__ cnOffset,
    int ra, int tig, uint32_t (&xa)[4][4], float (&xInv)[2]) {
#pragma unroll 1
  for (int h = 0; h < 2; ++h) {
    const int r = ra + h * 8;
    const float mean = stat[r];
    const float inv  = stat[R + r];
    float v[4][8];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int cBase = ks * 32 + tig * 8;
      const float4 sc0 = __ldg(reinterpret_cast<const float4*>(cnScale + cBase));
      const float4 sc1 = __ldg(reinterpret_cast<const float4*>(cnScale + cBase + 4));
      const float4 of0 = __ldg(reinterpret_cast<const float4*>(cnOffset + cBase));
      const float4 of1 = __ldg(reinterpret_cast<const float4*>(cnOffset + cBase + 4));
      v[ks][0] = (__bfloat162float(Ps[(cBase + 0) * LDP + r]) - mean) * inv * sc0.x + of0.x;
      v[ks][1] = (__bfloat162float(Ps[(cBase + 1) * LDP + r]) - mean) * inv * sc0.y + of0.y;
      v[ks][2] = (__bfloat162float(Ps[(cBase + 2) * LDP + r]) - mean) * inv * sc0.z + of0.z;
      v[ks][3] = (__bfloat162float(Ps[(cBase + 3) * LDP + r]) - mean) * inv * sc0.w + of0.w;
      v[ks][4] = (__bfloat162float(Ps[(cBase + 4) * LDP + r]) - mean) * inv * sc1.x + of1.x;
      v[ks][5] = (__bfloat162float(Ps[(cBase + 5) * LDP + r]) - mean) * inv * sc1.y + of1.y;
      v[ks][6] = (__bfloat162float(Ps[(cBase + 6) * LDP + r]) - mean) * inv * sc1.z + of1.z;
      v[ks][7] = (__bfloat162float(Ps[(cBase + 7) * LDP + r]) - mean) * inv * sc1.w + of1.w;
    }
    uint32_t p00, p01, p10, p11, p20, p21, p30, p31;
    float xi;
    pf8_finishRHad128Single<true>(v, true, tig, p00, p01, p10, p11, p20, p21, p30, p31, xi);
    if (h == 0) {
      xa[0][0] = p00; xa[0][2] = p01; xa[1][0] = p10; xa[1][2] = p11;
      xa[2][0] = p20; xa[2][2] = p21; xa[3][0] = p30; xa[3][2] = p31;
      xInv[0] = xi;
    } else {
      xa[0][1] = p00; xa[0][3] = p01; xa[1][1] = p10; xa[1][3] = p11;
      xa[2][1] = p20; xa[2][3] = p21; xa[3][1] = p30; xa[3][3] = p31;
      xInv[1] = xi;
    }
  }
}

__device__ __forceinline__ void pf8_quantGath2RowsRHad128(
    const half* __restrict__ gatheredRow, size_t rIdx0, size_t rIdx1, bool live0, bool live1,
    int tig, uint32_t (&xa)[4][4], float (&xInv)[2]) {
#pragma unroll 1
  for (int h = 0; h < 2; ++h) {
    const bool isLive = (h == 0) ? live0 : live1;
    const size_t rowIdx = (h == 0) ? rIdx0 : rIdx1;
    float v[4][8];
    const half* gp = gatheredRow + rowIdx * C128 + tig * 8;
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      if (isLive) {
        const uint4 u = *reinterpret_cast<const uint4*>(gp + ks * 32);
        const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&u.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&u.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&u.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&u.w));
        v[ks][0] = f0.x; v[ks][1] = f0.y; v[ks][2] = f1.x; v[ks][3] = f1.y;
        v[ks][4] = f2.x; v[ks][5] = f2.y; v[ks][6] = f3.x; v[ks][7] = f3.y;
      } else {
        v[ks][0] = 0.f; v[ks][1] = 0.f; v[ks][2] = 0.f; v[ks][3] = 0.f;
        v[ks][4] = 0.f; v[ks][5] = 0.f; v[ks][6] = 0.f; v[ks][7] = 0.f;
      }
    }
    uint32_t p00, p01, p10, p11, p20, p21, p30, p31;
    float xi;
    pf8_finishRHad128Single<true>(v, isLive, tig, p00, p01, p10, p11, p20, p21, p30, p31, xi);
    if (h == 0) {
      xa[0][0] = p00; xa[0][2] = p01; xa[1][0] = p10; xa[1][2] = p11;
      xa[2][0] = p20; xa[2][2] = p21; xa[3][0] = p30; xa[3][2] = p31;
      xInv[0] = xi;
    } else {
      xa[0][1] = p00; xa[0][3] = p01; xa[1][1] = p10; xa[1][3] = p11;
      xa[2][1] = p20; xa[2][3] = p21; xa[3][1] = p30; xa[3][3] = p31;
      xInv[1] = xi;
    }
  }
}

// -----------------------------------------------------------------------------
// Offline Weight Packers (run once per layer outside CUDA Graph capture)
// All packers separate zero/tiny (scale=0.f) from non-finite (scale=NAN) so
// broken weights propagate NaN instead of silently zeroing outputs.
// -----------------------------------------------------------------------------

// 1. Pack Wout [128, 128] row-major half -> 2 chunks of [4 ks][64 r][32 B sw32] int8 (16 KB) + wScale[128] f32.
template <bool RHAD = false>
__global__ void packWoutI8K(const half* __restrict__ Wout, uint8_t* __restrict__ out)
#if LF_OWN(4)
{
  if constexpr (LF_NEVER_80UP || LF_NEVER_CC8) LF_TRAP      // (eligible(): (sm80Ok || sm89Ok) && bf16Kernels())
  const int bidx = (int)blockIdx.x;
  const int kPhys = (int)threadIdx.x;
  const int hh = bidx >> 6, in64 = bidx & 63;
  const int t32 = in64 >> 5, cl = in64 & 31;
  const int logCol = hh * 64 + t32 * 32 + pf8_perm32(cl);
  const int logK = pf8_klog128(kPhys);
  float wv = __half2float(Wout[(size_t)logK * C128 + logCol]);
  if constexpr (RHAD) {
    wv = pf8_rhad128_pack_smem(wv, logK);
  }

  __shared__ uint32_t mxu[C128];
  mxu[kPhys] = pf8_absBits(wv);
  __syncthreads();
#pragma unroll
  for (int s = 64; s > 0; s >>= 1) {
    if (kPhys < s) mxu[kPhys] = max(mxu[kPhys], mxu[kPhys + s]);
    __syncthreads();
  }
  const uint32_t uMax = mxu[0];
  const float mx = __uint_as_float(uMax);
  const bool nonFin = (uMax >= 0x7f800000u);
  const bool ok = (uMax > 0x0d800000u && !nonFin);
  const float sc = ok ? __fdiv_rn(127.f, mx) : 0.f;
  const int8_t qv = ok ? (int8_t)max(-127, min(127, __float2int_rn(wv * sc))) : (int8_t)0;

  const int ks = kPhys >> 5, kl = kPhys & 31;
  reinterpret_cast<int8_t*>(out)[((size_t)hh * 4 + ks) * 2048 + pf8_sw32(in64, kl >> 4) + (kl & 15)] = qv;
  if (kPhys == 0) {
    float* wScale = reinterpret_cast<float*>(out + 16384);
    wScale[logCol] = nonFin ? __int_as_float(0x7fc00000) : (ok ? mx * (1.f / 127.f) : 0.f);
  }
}
#else
;
#endif

// 2a. Pack WtIn (tiled triInTiles layout) -> 20 stages x 4 KB + scales (standalone/compat entry point).
template <bool RHAD = false>
__global__ void packWtInI8K(const half* __restrict__ WtIn, uint8_t* __restrict__ out)
#if LF_OWN(4)
{
  const int bidx = (int)blockIdx.x;
  const int kPhys = (int)threadIdx.x;
  const int stg = bidx >> 5, r = bidx & 31;
  const int logK = pf8_klog128(kPhys);
  float wv = 0.f;
  int scIdx = 0;
  if (stg < 16) {
    const bool isGate = (r >= 16);
    const int c16 = r & 15;
    const size_t segOff = isGate ? (size_t)2 * C128 * C128 : 0u;
    wv = __half2float(WtIn[segOff + ((size_t)stg * C128 + logK) * 16 + c16]);
    scIdx = (isGate ? 256 : 0) + stg * 16 + c16;
  } else {
    const int t4 = stg - 16;
    const int logIn32 = pf8_perm32(r);
    const int sub16 = logIn32 >> 4, c16 = logIn32 & 15;
    const int chunk = t4 * 2 + sub16;
    wv = __half2float(WtIn[(size_t)4 * C128 * C128 + ((size_t)chunk * C128 + logK) * 16 + c16]);
    scIdx = 512 + t4 * 32 + logIn32;
  }
  if constexpr (RHAD) {
    wv = pf8_rhad128_pack_smem(wv, logK);
  }

  __shared__ uint32_t mxu[C128];
  mxu[kPhys] = pf8_absBits(wv);
  __syncthreads();
#pragma unroll
  for (int s = 64; s > 0; s >>= 1) {
    if (kPhys < s) mxu[kPhys] = max(mxu[kPhys], mxu[kPhys + s]);
    __syncthreads();
  }
  const uint32_t uMax = mxu[0];
  const float mx = __uint_as_float(uMax);
  const bool nonFin = (uMax >= 0x7f800000u);
  const bool ok = (uMax > 0x0d800000u && !nonFin);
  const float sc = ok ? __fdiv_rn(127.f, mx) : 0.f;
  const int8_t qv = ok ? (int8_t)max(-127, min(127, __float2int_rn(wv * sc))) : (int8_t)0;

  const int ks = kPhys >> 5, kl = kPhys & 31;
  reinterpret_cast<int8_t*>(out)[((size_t)stg * 4 + ks) * 1024 + pf8_sw32(r, kl >> 4) + (kl & 15)] = qv;
  if (kPhys == 0) {
    float* wScale = reinterpret_cast<float*>(out + 20 * 4096);
    wScale[scIdx] = nonFin ? __int_as_float(0x7fc00000) : (ok ? mx * (1.f / 127.f) : 0.f);
  }
}
#else
;
#endif

// 2b. Pack TriIn directly from raw model weights Wp[128,256], Wgate[128,256], Wg[128,128]
//     (zero extra triInTiles allocation during upfront admission!).
template <bool RHAD = false>
__global__ void packWtInRawI8K(const half* __restrict__ Wp, const half* __restrict__ Wgate,
                               const half* __restrict__ Wg, uint8_t* __restrict__ out)
#if LF_OWN(4)
{
  if constexpr (LF_NEVER_INT8) LF_TRAP      // (eligible() && ccOf() < 89 -> int8Asked() && bf16Kernels())
  const int bidx = (int)blockIdx.x; // 0..639
  const int kPhys = (int)threadIdx.x;
  const int stg = bidx >> 5, r = bidx & 31;
  const int logK = pf8_klog128(kPhys);
  float wv = 0.f;
  int scIdx = 0;
  if (stg < 16) {
    const bool isGate = (r >= 16);
    const int col = stg * 16 + (r & 15);
    wv = __half2float((isGate ? Wgate : Wp)[(size_t)logK * 256 + col]);
    scIdx = (isGate ? 256 : 0) + col;
  } else {
    const int t4 = stg - 16;
    const int logCol = t4 * 32 + pf8_perm32(r);
    wv = __half2float(Wg[(size_t)logK * C128 + logCol]);
    scIdx = 512 + logCol;
  }
  if constexpr (RHAD) {
    wv = pf8_rhad128_pack_smem(wv, logK);
  }

  __shared__ uint32_t mxu[C128];
  mxu[kPhys] = pf8_absBits(wv);
  __syncthreads();
#pragma unroll
  for (int s = 64; s > 0; s >>= 1) {
    if (kPhys < s) mxu[kPhys] = max(mxu[kPhys], mxu[kPhys + s]);
    __syncthreads();
  }
  const uint32_t uMax = mxu[0];
  const float mx = __uint_as_float(uMax);
  const bool nonFin = (uMax >= 0x7f800000u);
  const bool ok = (uMax > 0x0d800000u && !nonFin);
  const float sc = ok ? __fdiv_rn(127.f, mx) : 0.f;
  const int8_t qv = ok ? (int8_t)max(-127, min(127, __float2int_rn(wv * sc))) : (int8_t)0;

  const int ks = kPhys >> 5, kl = kPhys & 31;
  reinterpret_cast<int8_t*>(out)[((size_t)stg * 4 + ks) * 1024 + pf8_sw32(r, kl >> 4) + (kl & 15)] = qv;
  if (kPhys == 0) {
    float* wScale = reinterpret_cast<float*>(out + 20 * 4096);
    wScale[scIdx] = nonFin ? __int_as_float(0x7fc00000) : (ok ? mx * (1.f / 127.f) : 0.f);
  }
}
#else
;
#endif

// 3a. Pack Wq[128,512] + Wb[128,16] row-major half (standalone/compat entry point).
template <bool RHAD = false>
__global__ void packWqkvgWbI8K(const half* __restrict__ Wq, const half* __restrict__ Wb,
                               int heads, uint8_t* __restrict__ out)
#if LF_OWN(4)
{
  const int bidx = (int)blockIdx.x;
  const int kPhys = (int)threadIdx.x;
  const int logK = pf8_klog128(kPhys);
  float wv = 0.f;
  int logCol = 0;
  if (bidx < NQ128) {
    const int j = bidx >> 6, in64 = bidx & 63;
    const int t32 = in64 >> 5, cl = in64 & 31;
    logCol = j * 64 + t32 * 32 + pf8_perm32(cl);
    wv = __half2float(Wq[(size_t)logK * NQ128 + logCol]);
  } else {
    const int h = bidx - NQ128;
    if (h < heads) wv = __half2float(Wb[(size_t)logK * 16 + h]);
  }
  if constexpr (RHAD) {
    wv = pf8_rhad128_pack_smem(wv, logK);
  }

  __shared__ uint32_t mxu[C128];
  mxu[kPhys] = pf8_absBits(wv);
  __syncthreads();
#pragma unroll
  for (int s = 64; s > 0; s >>= 1) {
    if (kPhys < s) mxu[kPhys] = max(mxu[kPhys], mxu[kPhys + s]);
    __syncthreads();
  }
  const uint32_t uMax = mxu[0];
  const float mx = __uint_as_float(uMax);
  const bool nonFin = (uMax >= 0x7f800000u);
  const bool ok = (uMax > 0x0d800000u && !nonFin);
  const float sc = ok ? __fdiv_rn(127.f, mx) : 0.f;
  const int8_t qv = ok ? (int8_t)max(-127, min(127, __float2int_rn(wv * sc))) : (int8_t)0;

  const int ks = kPhys >> 5, kl = kPhys & 31;
  if (bidx < NQ128) {
    const int j = bidx >> 6, in64 = bidx & 63;
    reinterpret_cast<int8_t*>(out)[((size_t)j * 4 + ks) * 2048 + pf8_sw32(in64, kl >> 4) + (kl & 15)] = qv;
    if (kPhys == 0) {
      float* wQSc = reinterpret_cast<float*>(out + 65536 + 2048);
      wQSc[logCol] = nonFin ? __int_as_float(0x7fc00000) : (ok ? mx * (1.f / 127.f) : 0.f);
    }
  } else {
    const int h = bidx - NQ128;
    reinterpret_cast<int8_t*>(out + 65536)[ks * 512 + pf8_sw32(h, kl >> 4) + (kl & 15)] = qv;
    if (kPhys == 0) {
      float* wBSc = reinterpret_cast<float*>(out + 65536 + 2048 + NQ128 * sizeof(float));
      wBSc[h] = nonFin ? __int_as_float(0x7fc00000) : (ok ? mx * (1.f / 127.f) : 0.f);
    }
  }
}
#else
;
#endif

// 3b. Pack GridIn directly from raw model weights:
//     WqProj(out,in), WkProj(out,in), WvProj(in,out), WgProj(out,in), WbRaw(in,heads)
//     (zero concatColumns/paddedColumns FP16 allocation during upfront admission!).
template <bool RHAD = false>
__global__ void packWqkvgWbRawI8K(const half* __restrict__ WqProj, const half* __restrict__ WkProj,
                                  const half* __restrict__ WvProj, const half* __restrict__ WgProj,
                                  const half* __restrict__ WbRaw, int heads, uint8_t* __restrict__ out)
#if LF_OWN(4)
{
  if constexpr (LF_NEVER_INT8) LF_TRAP      // (eligible() && ccOf() < 89 -> int8Asked() && bf16Kernels())
  const int bidx = (int)blockIdx.x; // 0..527
  const int kPhys = (int)threadIdx.x;
  const int logK = pf8_klog128(kPhys);
  float wv = 0.f;
  int logCol = 0;
  if (bidx < NQ128) {
    const int j = bidx >> 6, in64 = bidx & 63;
    const int t32 = in64 >> 5, cl = in64 & 31;
    logCol = j * 64 + t32 * 32 + pf8_perm32(cl);
    const int part = logCol >> 7, col = logCol & 127;
    if (part == 0)      wv = __half2float(WqProj[(size_t)col * C128 + logK]); // transposed
    else if (part == 1) wv = __half2float(WkProj[(size_t)col * C128 + logK]); // transposed
    else if (part == 2) wv = __half2float(WvProj[(size_t)logK * C128 + col]); // non-transposed
    else                wv = __half2float(WgProj[(size_t)col * C128 + logK]); // transposed
  } else {
    const int h = bidx - NQ128;
    if (h < heads) wv = __half2float(WbRaw[(size_t)logK * heads + h]);
  }
  if constexpr (RHAD) {
    wv = pf8_rhad128_pack_smem(wv, logK);
  }

  __shared__ uint32_t mxu[C128];
  mxu[kPhys] = pf8_absBits(wv);
  __syncthreads();
#pragma unroll
  for (int s = 64; s > 0; s >>= 1) {
    if (kPhys < s) mxu[kPhys] = max(mxu[kPhys], mxu[kPhys + s]);
    __syncthreads();
  }
  const uint32_t uMax = mxu[0];
  const float mx = __uint_as_float(uMax);
  const bool nonFin = (uMax >= 0x7f800000u);
  const bool ok = (uMax > 0x0d800000u && !nonFin);
  const float sc = ok ? __fdiv_rn(127.f, mx) : 0.f;
  const int8_t qv = ok ? (int8_t)max(-127, min(127, __float2int_rn(wv * sc))) : (int8_t)0;

  const int ks = kPhys >> 5, kl = kPhys & 31;
  if (bidx < NQ128) {
    const int j = bidx >> 6, in64 = bidx & 63;
    reinterpret_cast<int8_t*>(out)[((size_t)j * 4 + ks) * 2048 + pf8_sw32(in64, kl >> 4) + (kl & 15)] = qv;
    if (kPhys == 0) {
      float* wQSc = reinterpret_cast<float*>(out + 65536 + 2048);
      wQSc[logCol] = nonFin ? __int_as_float(0x7fc00000) : (ok ? mx * (1.f / 127.f) : 0.f);
    }
  } else {
    const int h = bidx - NQ128;
    reinterpret_cast<int8_t*>(out + 65536)[ks * 512 + pf8_sw32(h, kl >> 4) + (kl & 15)] = qv;
    if (kPhys == 0) {
      float* wBSc = reinterpret_cast<float*>(out + 65536 + 2048 + NQ128 * sizeof(float));
      wBSc[h] = nonFin ? __int_as_float(0x7fc00000) : (ok ? mx * (1.f / 127.f) : 0.f);
    }
  }
}
#else
;
#endif

// 4. Pack Transition W1 [128, 2*I] + W2 [I, 128] into NC=64 macro-chunks.
__global__ void packTransW1I8K(const half* __restrict__ W1, uint8_t* __restrict__ out, int I)
#if LF_OWN(4)
{
  const int gCol = (int)blockIdx.x;
  const int kPhys = (int)threadIdx.x;
  const bool isB = (gCol >= I);
  const int col = isB ? (gCol - I) : gCol;
  const int mc = col >> 6, in64 = col & 63, sub = in64 >> 5, in32 = in64 & 31;
  const int nt = in32 >> 3, n8 = in32 & 7;
  const int logK = pf8_klog128(kPhys);
  const float wv = __half2float(W1[(size_t)logK * (size_t)(2 * I) + (size_t)gCol]);

  __shared__ uint32_t mxu[C128];
  mxu[kPhys] = pf8_absBits(wv);
  __syncthreads();
#pragma unroll
  for (int s = 64; s > 0; s >>= 1) {
    if (kPhys < s) mxu[kPhys] = max(mxu[kPhys], mxu[kPhys + s]);
    __syncthreads();
  }
  const uint32_t uMax = mxu[0];
  const float mx = __uint_as_float(uMax);
  const bool nonFin = (uMax >= 0x7f800000u);
  const bool ok = (uMax > 0x0d800000u && !nonFin);
  const float sc = ok ? __fdiv_rn(127.f, mx) : 0.f;
  const float inv = nonFin ? __int_as_float(0x7fc00000)
                           : (ok ? (isB ? mx * (1.f / 127.f) : mx * (0.5f / 127.f)) : 0.f);
  const int8_t qv = ok ? (int8_t)max(-127, min(127, __float2int_rn(wv * sc))) : (int8_t)0;

  uint8_t* stg = out + ((size_t)mc * 3u + (size_t)sub) * TR_STG_BYTES;
  const int r = nt * 16 + (isB ? 8 : 0) + n8;
  const int c16 = kPhys >> 4, kl = kPhys & 15;
  reinterpret_cast<int8_t*>(stg)[pf8_sw128b(r, c16) + kl] = qv;
  if (kPhys == 0) {
    float* invPtr = reinterpret_cast<float*>(stg + 64u * 128u);
    invPtr[r] = inv;
  }
}
#else
;
#endif

__global__ void packTransW2I8K(const half* __restrict__ W2, uint8_t* __restrict__ out, int I)
#if LF_OWN(4)
{
  const int cPhys = (int)blockIdx.x;
  const int tid = (int)threadIdx.x;
  const int logCol = pf8_perm32(cPhys);
  uint32_t uMax = 0u;
  for (int k = tid; k < I; k += 128) {
    const float wv = __half2float(W2[(size_t)k * C128 + logCol]);
    uMax = max(uMax, pf8_absBits(wv));
  }
  __shared__ uint32_t sm[128];
  sm[tid] = uMax;
  __syncthreads();
#pragma unroll
  for (int s = 64; s > 0; s >>= 1) {
    if (tid < s) sm[tid] = max(sm[tid], sm[tid + s]);
    __syncthreads();
  }
  uMax = sm[0];
  const float mx = __uint_as_float(uMax);
  const bool nonFin = (uMax >= 0x7f800000u);
  const bool ok = (uMax > 0x0d800000u && !nonFin);
  const float sc = ok ? __fdiv_rn(127.f, mx) : 0.f;
  const float inv = nonFin ? __int_as_float(0x7fc00000) : (ok ? mx * (1.f / 127.f) : 0.f);
  if (tid == 0) {
    float* invW2 = reinterpret_cast<float*>(out + (size_t)(I >> 6) * 3u * TR_STG_BYTES);
    invW2[logCol] = inv;
  }
  const int chunks = I >> 6;
  for (int mc = 0; mc < chunks; ++mc) {
    uint8_t* stg = out + ((size_t)mc * 3u + 2u) * TR_STG_BYTES;
    if (tid < 64) {
      const int kPhys = tid;
      const int kSub = kPhys >> 5, kIn32 = kPhys & 31;
      const int logK = mc * 64 + kSub * 32 + pf8_kperm32_w2(kIn32);
      const float wv = __half2float(W2[(size_t)logK * C128 + logCol]);
      const int8_t qv = ok ? (int8_t)max(-127, min(127, __float2int_rn(wv * sc))) : (int8_t)0;
      const int c16 = kPhys >> 4, kl = kPhys & 15;
      reinterpret_cast<int8_t*>(stg)[pf8_sw64b(cPhys, c16) + kl] = qv;
    }
  }
}
#else
;
#endif

// -----------------------------------------------------------------------------
// Device helpers: Two-pass centered LN + quad bit-max + k_log128 register quant
// -----------------------------------------------------------------------------
__device__ __forceinline__ void pf8_lnQuantZNew(
    const uint32_t (&zNew)[2][16], const float (&sumZ)[2], const bool (&live)[2],
    const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
    int tig, uint32_t (&xa)[4][4], float (&xInv)[2]) {
  float s0 = sumZ[0], s1 = sumZ[1];
  s0 += __shfl_xor_sync(~0u, s0, 1); s0 += __shfl_xor_sync(~0u, s0, 2);
  s1 += __shfl_xor_sync(~0u, s1, 1); s1 += __shfl_xor_sync(~0u, s1, 2);
  const float mean0 = s0 * (1.f / 128.f), mean1 = s1 * (1.f / 128.f);
  float q0 = 0.f, q1 = 0.f;
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    const float2 v0 = pf8_bf2f(zNew[0][k]);
    const float2 v1 = pf8_bf2f(zNew[1][k]);
    const float d0x = v0.x - mean0, d0y = v0.y - mean0;
    const float d1x = v1.x - mean1, d1y = v1.y - mean1;
    q0 += d0x * d0x + d0y * d0y;
    q1 += d1x * d1x + d1y * d1y;
  }
  q0 += __shfl_xor_sync(~0u, q0, 1); q0 += __shfl_xor_sync(~0u, q0, 2);
  q1 += __shfl_xor_sync(~0u, q1, 1); q1 += __shfl_xor_sync(~0u, q1, 2);
  const float inv0 = rsqrtf(q0 * (1.f / 128.f) + 1e-5f);
  const float inv1 = rsqrtf(q1 * (1.f / 128.f) + 1e-5f);

  uint32_t uMax0 = 0u, uMax1 = 0u;
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
    const int cBase = nC * 32 + tig * 8;
    const float4 sc0 = __ldg(reinterpret_cast<const float4*>(lnScale + cBase));
    const float4 sc1 = __ldg(reinterpret_cast<const float4*>(lnScale + cBase + 4));
    const float4 of0 = __ldg(reinterpret_cast<const float4*>(lnOffset + cBase));
    const float4 of1 = __ldg(reinterpret_cast<const float4*>(lnOffset + cBase + 4));
    const float2 v00 = pf8_bf2f(zNew[0][nC * 4 + 0]), v01 = pf8_bf2f(zNew[0][nC * 4 + 1]);
    const float2 v02 = pf8_bf2f(zNew[0][nC * 4 + 2]), v03 = pf8_bf2f(zNew[0][nC * 4 + 3]);
    const float2 v10 = pf8_bf2f(zNew[1][nC * 4 + 0]), v11 = pf8_bf2f(zNew[1][nC * 4 + 1]);
    const float2 v12 = pf8_bf2f(zNew[1][nC * 4 + 2]), v13 = pf8_bf2f(zNew[1][nC * 4 + 3]);
    if (live[0]) {
      uMax0 = max(uMax0, max(pf8_absBits((v00.x - mean0) * inv0 * sc0.x + of0.x), pf8_absBits((v00.y - mean0) * inv0 * sc0.y + of0.y)));
      uMax0 = max(uMax0, max(pf8_absBits((v01.x - mean0) * inv0 * sc0.z + of0.z), pf8_absBits((v01.y - mean0) * inv0 * sc0.w + of0.w)));
      uMax0 = max(uMax0, max(pf8_absBits((v02.x - mean0) * inv0 * sc1.x + of1.x), pf8_absBits((v02.y - mean0) * inv0 * sc1.y + of1.y)));
      uMax0 = max(uMax0, max(pf8_absBits((v03.x - mean0) * inv0 * sc1.z + of1.z), pf8_absBits((v03.y - mean0) * inv0 * sc1.w + of1.w)));
    }
    if (live[1]) {
      uMax1 = max(uMax1, max(pf8_absBits((v10.x - mean1) * inv1 * sc0.x + of0.x), pf8_absBits((v10.y - mean1) * inv1 * sc0.y + of0.y)));
      uMax1 = max(uMax1, max(pf8_absBits((v11.x - mean1) * inv1 * sc0.z + of0.z), pf8_absBits((v11.y - mean1) * inv1 * sc0.w + of0.w)));
      uMax1 = max(uMax1, max(pf8_absBits((v12.x - mean1) * inv1 * sc1.x + of1.x), pf8_absBits((v12.y - mean1) * inv1 * sc1.y + of1.y)));
      uMax1 = max(uMax1, max(pf8_absBits((v13.x - mean1) * inv1 * sc1.z + of1.z), pf8_absBits((v13.y - mean1) * inv1 * sc1.w + of1.w)));
    }
  }
  uMax0 = pf8_quadMaxBits(uMax0);
  uMax1 = pf8_quadMaxBits(uMax1);
  const float mx0 = __uint_as_float(uMax0), mx1 = __uint_as_float(uMax1);
  const bool ok0 = live[0] && (uMax0 > 0x0d800000u && uMax0 < 0x7f800000u);
  const bool ok1 = live[1] && (uMax1 > 0x0d800000u && uMax1 < 0x7f800000u);
  const float qs0 = ok0 ? (126.999f * pf8_rcp(mx0)) : 0.f;
  const float qs1 = ok1 ? (126.999f * pf8_rcp(mx1)) : 0.f;
  xInv[0] = !live[0] ? 0.f : (uMax0 >= 0x7f800000u ? __int_as_float(0x7fc00000) : (ok0 ? mx0 * (1.f / 126.999f) : 0.f));
  xInv[1] = !live[1] ? 0.f : (uMax1 >= 0x7f800000u ? __int_as_float(0x7fc00000) : (ok1 ? mx1 * (1.f / 126.999f) : 0.f));
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const int cBase = ks * 32 + tig * 8;
    const float4 sc0 = __ldg(reinterpret_cast<const float4*>(lnScale + cBase));
    const float4 sc1 = __ldg(reinterpret_cast<const float4*>(lnScale + cBase + 4));
    const float4 of0 = __ldg(reinterpret_cast<const float4*>(lnOffset + cBase));
    const float4 of1 = __ldg(reinterpret_cast<const float4*>(lnOffset + cBase + 4));
    const float2 v00 = pf8_bf2f(zNew[0][ks * 4 + 0]), v01 = pf8_bf2f(zNew[0][ks * 4 + 1]);
    const float2 v02 = pf8_bf2f(zNew[0][ks * 4 + 2]), v03 = pf8_bf2f(zNew[0][ks * 4 + 3]);
    const float2 v10 = pf8_bf2f(zNew[1][ks * 4 + 0]), v11 = pf8_bf2f(zNew[1][ks * 4 + 1]);
    const float2 v12 = pf8_bf2f(zNew[1][ks * 4 + 2]), v13 = pf8_bf2f(zNew[1][ks * 4 + 3]);
    xa[ks][0] = ok0 ? pf8_packS8x4((v00.x - mean0) * inv0 * sc0.x + of0.x, (v00.y - mean0) * inv0 * sc0.y + of0.y,
                                   (v01.x - mean0) * inv0 * sc0.z + of0.z, (v01.y - mean0) * inv0 * sc0.w + of0.w, qs0) : 0u;
    xa[ks][1] = ok1 ? pf8_packS8x4((v10.x - mean1) * inv1 * sc0.x + of0.x, (v10.y - mean1) * inv1 * sc0.y + of0.y,
                                   (v11.x - mean1) * inv1 * sc0.z + of0.z, (v11.y - mean1) * inv1 * sc0.w + of0.w, qs1) : 0u;
    xa[ks][2] = ok0 ? pf8_packS8x4((v02.x - mean0) * inv0 * sc1.x + of1.x, (v02.y - mean0) * inv0 * sc1.y + of1.y,
                                   (v03.x - mean0) * inv0 * sc1.z + of1.z, (v03.y - mean0) * inv0 * sc1.w + of1.w, qs0) : 0u;
    xa[ks][3] = ok1 ? pf8_packS8x4((v12.x - mean1) * inv1 * sc1.x + of1.x, (v12.y - mean1) * inv1 * sc1.y + of1.y,
                                   (v13.x - mean1) * inv1 * sc1.z + of1.z, (v13.y - mean1) * inv1 * sc1.w + of1.w, qs1) : 0u;
  }
}

__device__ __forceinline__ void pf8_lnQuantZNewFast(
    const uint32_t (&zNew)[2][16], const float (&sumZ)[2], uint32_t liveMask,
    const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
    int tig, uint32_t (&xa)[4][4], float (&xInv)[2]) {
  const bool l0 = (liveMask & 1u) != 0u, l1 = (liveMask & 2u) != 0u;
  float s0 = sumZ[0], s1 = sumZ[1];
  s0 += __shfl_xor_sync(~0u, s0, 1); s0 += __shfl_xor_sync(~0u, s0, 2);
  s1 += __shfl_xor_sync(~0u, s1, 1); s1 += __shfl_xor_sync(~0u, s1, 2);
  const float mean0 = s0 * (1.f / 128.f), mean1 = s1 * (1.f / 128.f);
  float q0 = 0.f, q1 = 0.f;
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    const float2 v0 = pf8_bf2f(zNew[0][k]);
    const float2 v1 = pf8_bf2f(zNew[1][k]);
    const float d0x = v0.x - mean0, d0y = v0.y - mean0;
    const float d1x = v1.x - mean1, d1y = v1.y - mean1;
    q0 += d0x * d0x + d0y * d0y;
    q1 += d1x * d1x + d1y * d1y;
  }
  q0 += __shfl_xor_sync(~0u, q0, 1); q0 += __shfl_xor_sync(~0u, q0, 2);
  q1 += __shfl_xor_sync(~0u, q1, 1); q1 += __shfl_xor_sync(~0u, q1, 2);
  const float inv0 = rsqrtf(q0 * (1.f / 128.f) + 1e-5f);
  const float inv1 = rsqrtf(q1 * (1.f / 128.f) + 1e-5f);

  uint32_t uMax0 = 0u, uMax1 = 0u;
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
    const int cBase = nC * 32 + tig * 8;
    const float4 sc0 = __ldg(reinterpret_cast<const float4*>(lnScale + cBase));
    const float4 sc1 = __ldg(reinterpret_cast<const float4*>(lnScale + cBase + 4));
    const float4 of0 = __ldg(reinterpret_cast<const float4*>(lnOffset + cBase));
    const float4 of1 = __ldg(reinterpret_cast<const float4*>(lnOffset + cBase + 4));
    const float2 v00 = pf8_bf2f(zNew[0][nC * 4 + 0]), v01 = pf8_bf2f(zNew[0][nC * 4 + 1]);
    const float2 v02 = pf8_bf2f(zNew[0][nC * 4 + 2]), v03 = pf8_bf2f(zNew[0][nC * 4 + 3]);
    const float2 v10 = pf8_bf2f(zNew[1][nC * 4 + 0]), v11 = pf8_bf2f(zNew[1][nC * 4 + 1]);
    const float2 v12 = pf8_bf2f(zNew[1][nC * 4 + 2]), v13 = pf8_bf2f(zNew[1][nC * 4 + 3]);
    if (l0) {
      uMax0 = max(uMax0, max(pf8_absBits((v00.x - mean0) * inv0 * sc0.x + of0.x), pf8_absBits((v00.y - mean0) * inv0 * sc0.y + of0.y)));
      uMax0 = max(uMax0, max(pf8_absBits((v01.x - mean0) * inv0 * sc0.z + of0.z), pf8_absBits((v01.y - mean0) * inv0 * sc0.w + of0.w)));
      uMax0 = max(uMax0, max(pf8_absBits((v02.x - mean0) * inv0 * sc1.x + of1.x), pf8_absBits((v02.y - mean0) * inv0 * sc1.y + of1.y)));
      uMax0 = max(uMax0, max(pf8_absBits((v03.x - mean0) * inv0 * sc1.z + of1.z), pf8_absBits((v03.y - mean0) * inv0 * sc1.w + of1.w)));
    }
    if (l1) {
      uMax1 = max(uMax1, max(pf8_absBits((v10.x - mean1) * inv1 * sc0.x + of0.x), pf8_absBits((v10.y - mean1) * inv1 * sc0.y + of0.y)));
      uMax1 = max(uMax1, max(pf8_absBits((v11.x - mean1) * inv1 * sc0.z + of0.z), pf8_absBits((v11.y - mean1) * inv1 * sc0.w + of0.w)));
      uMax1 = max(uMax1, max(pf8_absBits((v12.x - mean1) * inv1 * sc1.x + of1.x), pf8_absBits((v12.y - mean1) * inv1 * sc1.y + of1.y)));
      uMax1 = max(uMax1, max(pf8_absBits((v13.x - mean1) * inv1 * sc1.z + of1.z), pf8_absBits((v13.y - mean1) * inv1 * sc1.w + of1.w)));
    }
  }
  uMax0 = pf8_quadMaxBits(uMax0);
  uMax1 = pf8_quadMaxBits(uMax1);
  const float mx0 = __uint_as_float(uMax0), mx1 = __uint_as_float(uMax1);
  const bool ok0 = l0 && (uMax0 > 0x0d800000u && uMax0 < 0x7f800000u);
  const bool ok1 = l1 && (uMax1 > 0x0d800000u && uMax1 < 0x7f800000u);
  const float qs0 = ok0 ? (126.99f * pf8_rcpFast(mx0)) : 0.f;
  const float qs1 = ok1 ? (126.99f * pf8_rcpFast(mx1)) : 0.f;
  xInv[0] = !l0 ? 0.f : (uMax0 >= 0x7f800000u ? __int_as_float(0x7fc00000) : (ok0 ? mx0 * (1.f / 126.99f) : 0.f));
  xInv[1] = !l1 ? 0.f : (uMax1 >= 0x7f800000u ? __int_as_float(0x7fc00000) : (ok1 ? mx1 * (1.f / 126.99f) : 0.f));
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const int cBase = ks * 32 + tig * 8;
    const float4 sc0 = __ldg(reinterpret_cast<const float4*>(lnScale + cBase));
    const float4 sc1 = __ldg(reinterpret_cast<const float4*>(lnScale + cBase + 4));
    const float4 of0 = __ldg(reinterpret_cast<const float4*>(lnOffset + cBase));
    const float4 of1 = __ldg(reinterpret_cast<const float4*>(lnOffset + cBase + 4));
    const float2 v00 = pf8_bf2f(zNew[0][ks * 4 + 0]), v01 = pf8_bf2f(zNew[0][ks * 4 + 1]);
    const float2 v02 = pf8_bf2f(zNew[0][ks * 4 + 2]), v03 = pf8_bf2f(zNew[0][ks * 4 + 3]);
    const float2 v10 = pf8_bf2f(zNew[1][ks * 4 + 0]), v11 = pf8_bf2f(zNew[1][ks * 4 + 1]);
    const float2 v12 = pf8_bf2f(zNew[1][ks * 4 + 2]), v13 = pf8_bf2f(zNew[1][ks * 4 + 3]);
    xa[ks][0] = ok0 ? pf8_packS8x4((v00.x - mean0) * inv0 * sc0.x + of0.x, (v00.y - mean0) * inv0 * sc0.y + of0.y,
                                   (v01.x - mean0) * inv0 * sc0.z + of0.z, (v01.y - mean0) * inv0 * sc0.w + of0.w, qs0) : 0u;
    xa[ks][1] = ok1 ? pf8_packS8x4((v10.x - mean1) * inv1 * sc0.x + of0.x, (v10.y - mean1) * inv1 * sc0.y + of0.y,
                                   (v11.x - mean1) * inv1 * sc0.z + of0.z, (v11.y - mean1) * inv1 * sc0.w + of0.w, qs1) : 0u;
    xa[ks][2] = ok0 ? pf8_packS8x4((v02.x - mean0) * inv0 * sc1.x + of1.x, (v02.y - mean0) * inv0 * sc1.y + of1.y,
                                   (v03.x - mean0) * inv0 * sc1.z + of1.z, (v03.y - mean0) * inv0 * sc1.w + of1.w, qs0) : 0u;
    xa[ks][3] = ok1 ? pf8_packS8x4((v12.x - mean1) * inv1 * sc1.x + of1.x, (v12.y - mean1) * inv1 * sc1.y + of1.y,
                                   (v13.x - mean1) * inv1 * sc1.z + of1.z, (v13.y - mean1) * inv1 * sc1.w + of1.w, qs1) : 0u;
  }
}

template <bool FAST_RCP>
__device__ __forceinline__ void pf8_lnQuantPair2RowsRHad128(
    const __nv_bfloat16* __restrict__ pair,
    size_t prIdx0, size_t prIdx1, float sumZ0, float sumZ1, bool live0, bool live1,
    const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
    int tig, uint32_t (&xa)[4][4], float (&xInv)[2]) {
#pragma unroll 1
  for (int h = 0; h < 2; ++h) {
    const bool isLive = (h == 0) ? live0 : live1;
    const size_t prIdx = (h == 0) ? prIdx0 : prIdx1;
    float s = (h == 0) ? sumZ0 : sumZ1;
    s += __shfl_xor_sync(~0u, s, 1); s += __shfl_xor_sync(~0u, s, 2);
    const float mean = s * (1.f / 128.f);
    float q = 0.f;
    const __nv_bfloat16* pr = pair + (isLive ? prIdx : 0u) * C128 + tig * 8;
    if (isLive) {
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const uint4 u = *reinterpret_cast<const uint4*>(pr + ks * 32);
        const float2 f0 = pf8_bf2f(u.x);
        const float2 f1 = pf8_bf2f(u.y);
        const float2 f2 = pf8_bf2f(u.z);
        const float2 f3 = pf8_bf2f(u.w);
        const float d0 = f0.x - mean, d1 = f0.y - mean, d2 = f1.x - mean, d3 = f1.y - mean;
        const float d4 = f2.x - mean, d5 = f2.y - mean, d6 = f3.x - mean, d7 = f3.y - mean;
        q += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3 + d4 * d4 + d5 * d5 + d6 * d6 + d7 * d7;
      }
    }
    q += __shfl_xor_sync(~0u, q, 1); q += __shfl_xor_sync(~0u, q, 2);
    const float inv = rsqrtf(q * (1.f / 128.f) + 1e-5f);
    float v[4][8];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      if (isLive) {
        const int cBase = ks * 32 + tig * 8;
        const float4 sc0 = __ldg(reinterpret_cast<const float4*>(lnScale + cBase));
        const float4 sc1 = __ldg(reinterpret_cast<const float4*>(lnScale + cBase + 4));
        const float4 of0 = __ldg(reinterpret_cast<const float4*>(lnOffset + cBase));
        const float4 of1 = __ldg(reinterpret_cast<const float4*>(lnOffset + cBase + 4));
        const uint4 u = *reinterpret_cast<const uint4*>(pr + ks * 32);
        const float2 f0 = pf8_bf2f(u.x);
        const float2 f1 = pf8_bf2f(u.y);
        const float2 f2 = pf8_bf2f(u.z);
        const float2 f3 = pf8_bf2f(u.w);
        v[ks][0] = (f0.x - mean) * inv * sc0.x + of0.x;
        v[ks][1] = (f0.y - mean) * inv * sc0.y + of0.y;
        v[ks][2] = (f1.x - mean) * inv * sc0.z + of0.z;
        v[ks][3] = (f1.y - mean) * inv * sc0.w + of0.w;
        v[ks][4] = (f2.x - mean) * inv * sc1.x + of1.x;
        v[ks][5] = (f2.y - mean) * inv * sc1.y + of1.y;
        v[ks][6] = (f3.x - mean) * inv * sc1.z + of1.z;
        v[ks][7] = (f3.y - mean) * inv * sc1.w + of1.w;
      } else {
        v[ks][0] = 0.f; v[ks][1] = 0.f; v[ks][2] = 0.f; v[ks][3] = 0.f;
        v[ks][4] = 0.f; v[ks][5] = 0.f; v[ks][6] = 0.f; v[ks][7] = 0.f;
      }
    }
    uint32_t p00, p01, p10, p11, p20, p21, p30, p31;
    float xi;
    pf8_finishRHad128Single<FAST_RCP>(v, isLive, tig, p00, p01, p10, p11, p20, p21, p30, p31, xi);
    if (h == 0) {
      xa[0][0] = p00; xa[0][2] = p01; xa[1][0] = p10; xa[1][2] = p11;
      xa[2][0] = p20; xa[2][2] = p21; xa[3][0] = p30; xa[3][2] = p31;
      xInv[0] = xi;
    } else {
      xa[0][1] = p00; xa[0][3] = p01; xa[1][1] = p10; xa[1][3] = p11;
      xa[2][1] = p20; xa[2][3] = p21; xa[3][1] = p30; xa[3][3] = p31;
      xInv[1] = xi;
    }
  }
}

// Cold inline exact-FP32 fixup for GridIn (row or col) when FP16-max overshoot or NaN occurs.
__device__ __forceinline__ void pf8_fixupGinWarp(
    const __nv_bfloat16* __restrict__ pair,
    const float* __restrict__ gLnScale, const float* __restrict__ gLnOffset,
    const half* __restrict__ Wq, const half* __restrict__ Wb, const float* __restrict__ qb,
    half* __restrict__ qkvgOut, half* __restrict__ biasOut,
    int n, int heads, int biasStride, bool swapBias,
    size_t rowIdx0, size_t rowIdx1, size_t outIdx0, size_t outIdx1,
    unsigned pi0, unsigned pj0, unsigned pi1, unsigned pj1,
    bool live0, bool live1, int lane) {
  const int tig = lane & 3;
  const unsigned quadMask = 0xfu << (lane & ~3);
  const unsigned nu = (unsigned)n;
  auto fixOne = [&](size_t rIdx, size_t oIdx, unsigned pi, unsigned pj, bool isLive) {
    if (!isLive) return;
    const __nv_bfloat16* pr = pair + rIdx * C128;
    float s = 0.f;
#pragma unroll 1
    for (int k = 0; k < 32; ++k) s += __bfloat162float(pr[tig * 32 + k]);
    s += __shfl_xor_sync(quadMask, s, 1); s += __shfl_xor_sync(quadMask, s, 2);
    const float mean = s * (1.f / 128.f);
    float q = 0.f;
#pragma unroll 1
    for (int k = 0; k < 32; ++k) { const float d = __bfloat162float(pr[tig * 32 + k]) - mean; q += d * d; }
    q += __shfl_xor_sync(quadMask, q, 1); q += __shfl_xor_sync(quadMask, q, 2);
    const float inv = rsqrtf(q * (1.f / 128.f) + 1e-5f);
#pragma unroll 1
    for (int col = 0; col < NQ128; ++col) {
      float acc = 0.f;
#pragma unroll 1
      for (int k = 0; k < 32; ++k) {
        const int c = tig * 32 + k;
        const float xn = (__bfloat162float(pr[c]) - mean) * inv * __ldg(gLnScale + c) + __ldg(gLnOffset + c);
        acc += xn * __half2float(Wq[(size_t)c * NQ128 + col]);
      }
      acc += __shfl_xor_sync(quadMask, acc, 1); acc += __shfl_xor_sync(quadMask, acc, 2);
      if (tig == 0) {
        if (qb && col >= 384) acc += qb[col - 384];
        qkvgOut[oIdx * NQ128 + col] = __float2half(acc);
      }
    }
    const unsigned bi = swapBias ? pj : pi, bj = swapBias ? pi : pj;
#pragma unroll 1
    for (int hd = 0; hd < heads; ++hd) {
      float acc = 0.f;
#pragma unroll 1
      for (int k = 0; k < 32; ++k) {
        const int c = tig * 32 + k;
        const float xn = (__bfloat162float(pr[c]) - mean) * inv * __ldg(gLnScale + c) + __ldg(gLnOffset + c);
        acc += xn * __half2float(Wb[(size_t)c * 16 + hd]);
      }
      acc += __shfl_xor_sync(quadMask, acc, 1); acc += __shfl_xor_sync(quadMask, acc, 2);
      if (tig == 0) {
        half* d0 = biasOut + ((size_t)hd * nu + bi) * biasStride;
        d0[bj] = __float2half(acc * PF8_LOG2E);
        if (biasStride > n && bj + 1 == nu) for (int z = n; z < biasStride; ++z) d0[z] = __float2half(0.f);
      }
    }
  };
  fixOne(rowIdx0, outIdx0, pi0, pj0, live0);
  fixOne(rowIdx1, outIdx1, pi1, pj1, live1);
}

// Cold inline safe FP32-exact fallback for PairTransition (overflow / non-finite xInv)
// plus optional NH==16 pair logits epilogue so TRANS_HEADS stays 100% sound on adversarial inputs.
template <int NH = 0>
__device__ __forceinline__ void pf8_fixupTransWarp(
    const __nv_bfloat16* __restrict__ Zmid,
    const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
    const half* __restrict__ W1, const half* __restrict__ W2,
    __nv_bfloat16* __restrict__ pair,
    size_t pIdx0, size_t pIdx1, bool live0, bool live1,
    int warp, int lane, int I,
    const float* __restrict__ hScale, const float* __restrict__ hOffset,
    const half* __restrict__ Wh, float* __restrict__ hOut,
    int n) {
  const int g = lane >> 2, tig = lane & 3;
  const unsigned quadMask = 0xfu << (lane & ~3);
  const size_t totalRows = (size_t)n * (size_t)n;
  auto fixOne = [&](size_t pIdx, int sr, bool isLive) {
    if (!isLive) return;
    float s = 0.f;
#pragma unroll 1
    for (int k = 0; k < 32; ++k) s += __bfloat162float(Zmid[pf8_sw128(sr, tig * 32 + k)]);
    s += __shfl_xor_sync(quadMask, s, 1); s += __shfl_xor_sync(quadMask, s, 2);
    const float mean = s * (1.f / 128.f);
    float q = 0.f;
#pragma unroll 1
    for (int k = 0; k < 32; ++k) {
      const float d = __bfloat162float(Zmid[pf8_sw128(sr, tig * 32 + k)]) - mean;
      q += d * d;
    }
    q += __shfl_xor_sync(quadMask, q, 1); q += __shfl_xor_sync(quadMask, q, 2);
    const float inv = rsqrtf(q * (1.f / 128.f) + 1e-5f);
#pragma unroll 1
    for (int cBlk = 0; cBlk < 8; ++cBlk) {
      const int c0 = cBlk * 16 + tig * 4;
      float a0 = __bfloat162float(Zmid[pf8_sw128(sr, c0 + 0)]);
      float a1 = __bfloat162float(Zmid[pf8_sw128(sr, c0 + 1)]);
      float a2 = __bfloat162float(Zmid[pf8_sw128(sr, c0 + 2)]);
      float a3 = __bfloat162float(Zmid[pf8_sw128(sr, c0 + 3)]);
#pragma unroll 1
      for (int j = 0; j < I; ++j) {
        float ha = 0.f, hb = 0.f;
#pragma unroll 1
        for (int k = 0; k < 32; ++k) {
          const int c = tig * 32 + k;
          const float xn = (__bfloat162float(Zmid[pf8_sw128(sr, c)]) - mean) * inv * __ldg(lnScale + c) + __ldg(lnOffset + c);
          ha += xn * __half2float(W1[(size_t)c * (size_t)(2 * I) + j]);
          hb += xn * __half2float(W1[(size_t)c * (size_t)(2 * I) + I + j]);
        }
        ha += __shfl_xor_sync(quadMask, ha, 1); ha += __shfl_xor_sync(quadMask, ha, 2);
        hb += __shfl_xor_sync(quadMask, hb, 1); hb += __shfl_xor_sync(quadMask, hb, 2);
        const float hv = (ha * pf8_sigm(ha)) * hb;
        const float w0 = __half2float(W2[(size_t)j * C128 + c0 + 0]);
        const float w1 = __half2float(W2[(size_t)j * C128 + c0 + 1]);
        const float w2 = __half2float(W2[(size_t)j * C128 + c0 + 2]);
        const float w3 = __half2float(W2[(size_t)j * C128 + c0 + 3]);
        if (w0 != 0.f || !isfinite(hv)) a0 = fmaf(hv, w0, a0);
        if (w1 != 0.f || !isfinite(hv)) a1 = fmaf(hv, w1, a1);
        if (w2 != 0.f || !isfinite(hv)) a2 = fmaf(hv, w2, a2);
        if (w3 != 0.f || !isfinite(hv)) a3 = fmaf(hv, w3, a3);
      }
      pair[pIdx * C128 + c0 + 0] = __float2bfloat16(a0);
      pair[pIdx * C128 + c0 + 1] = __float2bfloat16(a1);
      pair[pIdx * C128 + c0 + 2] = __float2bfloat16(a2);
      pair[pIdx * C128 + c0 + 3] = __float2bfloat16(a3);
    }
    if constexpr (NH > 0) {
      if (!hOut || !hScale || !hOffset || !Wh) return;
      // Order each quad lane's global pair stores (cBlk*16 + 4*tig + 0..3) before reading
      // contiguous channels (tig*32 + 0..31) written by sibling lanes in the same quad.
      __syncwarp(quadMask);
      const __nv_bfloat16* pr = pair + pIdx * C128;
      float hs = 0.f;
#pragma unroll 1
      for (int k = 0; k < 32; ++k) hs += __bfloat162float(pr[tig * 32 + k]);
      hs += __shfl_xor_sync(quadMask, hs, 1); hs += __shfl_xor_sync(quadMask, hs, 2);
      const float hm = hs * (1.f / 128.f);
      float hq = 0.f;
#pragma unroll 1
      for (int k = 0; k < 32; ++k) { const float d = __bfloat162float(pr[tig * 32 + k]) - hm; hq += d * d; }
      hq += __shfl_xor_sync(quadMask, hq, 1); hq += __shfl_xor_sync(quadMask, hq, 2);
      const float hi = rsqrtf(hq * (1.f / 128.f) + 1e-5f);
#pragma unroll 1
      for (int hd = 0; hd < NH; ++hd) {
        float acc = 0.f;
#pragma unroll 1
        for (int k = 0; k < 32; ++k) {
          const int c = tig * 32 + k;
          // Match fast-path pf8_packH2 / HMMA.16816.F32 half rounding before the logit dot product.
          const float xn = __half2float(__float2half_rn((__bfloat162float(pr[c]) - hm) * hi * __ldg(hScale + c) + __ldg(hOffset + c)));
          acc += xn * __half2float(Wh[(size_t)c * NH + hd]);
        }
        acc += __shfl_xor_sync(quadMask, acc, 1); acc += __shfl_xor_sync(quadMask, acc, 2);
        if (tig == 0) hOut[(size_t)hd * totalRows + pIdx] = acc;
      }
    }
  };
  fixOne(pIdx0, warp * 16 + g, live0);
  fixOne(pIdx1, warp * 16 + g + 8, live1);
}

// -----------------------------------------------------------------------------
// Kernel 1: toutTin80I8K — TriOut(outgoing) + TriIn(incoming), C=128 PAIR16 BF16
//   M=128 (8 warps = 256t), 35.0 KB SMEM (2 CTAs/SM = 16 warps/SM on sm_80 & sm_86),
//   NC=64 Phase-2 ab batching (8 iters, -50% BAR.SYNC, 100% active coalesced 16B stores),
//   4.0x lower L2 weight traffic vs #411, 128 regs, 0 B spills.
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 2)
toutTin80I8K(const __nv_bfloat16* __restrict__ prod,
             const float* __restrict__ cnScale, const float* __restrict__ cnOffset,
             const uint8_t* __restrict__ wOutPack, half* __restrict__ t2, float* __restrict__ pair,
             const float* __restrict__ mask,
             const float* __restrict__ inLnScale, const float* __restrict__ inLnOffset,
             const uint8_t* __restrict__ wInPack,
             __nv_bfloat16* __restrict__ aIn, __nv_bfloat16* __restrict__ bIn,
             int n, int np, size_t cs, int abLim
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0 && defined(LF_TRI_JLM0_GRAM) && LF_TRI_JLM0_GRAM > 0
             , unsigned* __restrict__ ovf = nullptr
#endif
             )
#if LF_OWN(4)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  constexpr int C = 128, WARPS = 8, R = 128, NTH = 256, LDP = R + 8, LDT = R + 8;
  constexpr uint32_t ST_8K = 8192u;
  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t sb = pf8_sm(smem);
  __nv_bfloat16* Ps = reinterpret_cast<__nv_bfloat16*>(smem);
  float* stat = reinterpret_cast<float*>(Ps + C * LDP);
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const size_t row0 = (size_t)blockIdx.x * R, pp = (size_t)np * np;
  const unsigned npu = (unsigned)np, nu = (unsigned)n;
  auto pairAt = [&](size_t q) -> size_t {
    if (q >= pp) return SIZE_MAX;
    unsigned u = (unsigned)q, i = u / npu, j = u - i * npu;
    return i < nu && j < nu ? (size_t)i * nu + j : SIZE_MAX;
  };
  for (int t = tid; t < C * (R / 8); t += NTH) {
    int c = t >> 4, r = (t & 15) * 8;
    size_t row = row0 + r;
    pf8_cp16(pf8_sm(Ps + c * LDP + r), prod + (size_t)c * cs + (row < cs ? row : 0), row < cs);
  }
  pf8_cpCommit();
  pf8_cpWait<0>();
  __syncthreads();

  // Exact two-pass centered center-norm statistics (STATS8, W=8, G=4, 8 warps)
  {
    constexpr int W = 8, G = 4;
    auto reduce = [&](float (&s)[G]) {
      s[0] += s[2]; s[1] += s[3]; s[0] += s[1];
      float v = s[0];
      v += __shfl_xor_sync(~0u, v, 4, W);
      v += __shfl_xor_sync(~0u, v, 2, W);
      v += __shfl_xor_sync(~0u, v, 1, W);
      return v;
    };
    for (int base = 0; base < R; base += 2 * WARPS * G) {
      const int r = base + 2 * (warp * G + lane / W);
      uint32_t words[G][4];
#pragma unroll
      for (int j = 0; j < G; ++j)
#pragma unroll
        for (int k = 0; k < 4; ++k)
          words[j][k] = *reinterpret_cast<const uint32_t*>(Ps + (lane % W + W * j + 32 * k) * LDP + r);
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        float sum[G] = {}, sq[G] = {};
#pragma unroll
        for (int j = 0; j < G; ++j)
#pragma unroll
          for (int k = 0; k < 4; ++k) sum[j] += __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&words[j][k])[e]);
        const float mean = reduce(sum) * (1.f / 128.f);
#pragma unroll
        for (int j = 0; j < G; ++j)
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            float x = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&words[j][k])[e]) - mean;
            sq[j] += x * x;
          }
        const float var = reduce(sq) * (1.f / 128.f);
        if (lane % W == 0) { stat[r + e] = mean; stat[R + r + e] = rsqrtf(var + 1e-5f); }
      }
    }
  }
  __syncthreads();

  // Normalize & dynamically quantize prod -> xa[4][4] in k_log128 order
  const int ra = warp * 16 + g, rb = ra + 8;
  float xInv[2];
  uint32_t xa[4][4];
#if LF_PAIRFUSE80_I8_RHAD128
  (void)rb;
  pf8_quantPs2RowsRHad128<LDP>(Ps, stat, R, cnScale, cnOffset, ra, tig, xa, xInv);
#else
  const float ma = stat[ra], ia = stat[R + ra], mb = stat[rb], ib = stat[R + rb];
  uint32_t uMaxA = 0u, uMaxB = 0u;
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const int cBase = ks * 32 + tig * 8;
    const float4 sc0 = __ldg(reinterpret_cast<const float4*>(cnScale + cBase));
    const float4 sc1 = __ldg(reinterpret_cast<const float4*>(cnScale + cBase + 4));
    const float4 of0 = __ldg(reinterpret_cast<const float4*>(cnOffset + cBase));
    const float4 of1 = __ldg(reinterpret_cast<const float4*>(cnOffset + cBase + 4));
    auto nA = [&](int e, float sc, float of) { return (__bfloat162float(Ps[(cBase + e) * LDP + ra]) - ma) * ia * sc + of; };
    auto nB = [&](int e, float sc, float of) { return (__bfloat162float(Ps[(cBase + e) * LDP + rb]) - mb) * ib * sc + of; };
    uMaxA = max(uMaxA, max(pf8_absBits(nA(0, sc0.x, of0.x)), pf8_absBits(nA(1, sc0.y, of0.y))));
    uMaxA = max(uMaxA, max(pf8_absBits(nA(2, sc0.z, of0.z)), pf8_absBits(nA(3, sc0.w, of0.w))));
    uMaxA = max(uMaxA, max(pf8_absBits(nA(4, sc1.x, of1.x)), pf8_absBits(nA(5, sc1.y, of1.y))));
    uMaxA = max(uMaxA, max(pf8_absBits(nA(6, sc1.z, of1.z)), pf8_absBits(nA(7, sc1.w, of1.w))));
    uMaxB = max(uMaxB, max(pf8_absBits(nB(0, sc0.x, of0.x)), pf8_absBits(nB(1, sc0.y, of0.y))));
    uMaxB = max(uMaxB, max(pf8_absBits(nB(2, sc0.z, of0.z)), pf8_absBits(nB(3, sc0.w, of0.w))));
    uMaxB = max(uMaxB, max(pf8_absBits(nB(4, sc1.x, of1.x)), pf8_absBits(nB(5, sc1.y, of1.y))));
    uMaxB = max(uMaxB, max(pf8_absBits(nB(6, sc1.z, of1.z)), pf8_absBits(nB(7, sc1.w, of1.w))));
  }
  uMaxA = pf8_quadMaxBits(uMaxA);
  uMaxB = pf8_quadMaxBits(uMaxB);
  const float mxA = __uint_as_float(uMaxA), mxB = __uint_as_float(uMaxB);
  const bool okA = (uMaxA > 0x0d800000u && uMaxA < 0x7f800000u);
  const bool okB = (uMaxB > 0x0d800000u && uMaxB < 0x7f800000u);
  const float qsA = okA ? (126.99f * pf8_rcpFast(mxA)) : 0.f;
  const float qsB = okB ? (126.99f * pf8_rcpFast(mxB)) : 0.f;
  xInv[0] = (uMaxA >= 0x7f800000u) ? __int_as_float(0x7fc00000) : (okA ? mxA * (1.f / 126.99f) : 0.f);
  xInv[1] = (uMaxB >= 0x7f800000u) ? __int_as_float(0x7fc00000) : (okB ? mxB * (1.f / 126.99f) : 0.f);
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const int cBase = ks * 32 + tig * 8;
    const float4 sc0 = __ldg(reinterpret_cast<const float4*>(cnScale + cBase));
    const float4 sc1 = __ldg(reinterpret_cast<const float4*>(cnScale + cBase + 4));
    const float4 of0 = __ldg(reinterpret_cast<const float4*>(cnOffset + cBase));
    const float4 of1 = __ldg(reinterpret_cast<const float4*>(cnOffset + cBase + 4));
    auto nA = [&](int e, float sc, float of) { return (__bfloat162float(Ps[(cBase + e) * LDP + ra]) - ma) * ia * sc + of; };
    auto nB = [&](int e, float sc, float of) { return (__bfloat162float(Ps[(cBase + e) * LDP + rb]) - mb) * ib * sc + of; };
    xa[ks][0] = okA ? pf8_packS8x4(nA(0, sc0.x, of0.x), nA(1, sc0.y, of0.y), nA(2, sc0.z, of0.z), nA(3, sc0.w, of0.w), qsA) : 0u;
    xa[ks][1] = okB ? pf8_packS8x4(nB(0, sc0.x, of0.x), nB(1, sc0.y, of0.y), nB(2, sc0.z, of0.z), nB(3, sc0.w, of0.w), qsB) : 0u;
    xa[ks][2] = okA ? pf8_packS8x4(nA(4, sc1.x, of1.x), nA(5, sc1.y, of1.y), nA(6, sc1.z, of1.z), nA(7, sc1.w, of1.w), qsA) : 0u;
    xa[ks][3] = okB ? pf8_packS8x4(nB(4, sc1.x, of1.x), nB(5, sc1.y, of1.y), nB(6, sc1.z, of1.z), nB(7, sc1.w, of1.w), qsB) : 0u;
  }
#endif
  __syncthreads();

  auto issue8K = [&](const uint8_t* src, int st) {
    const uint32_t dstBase = sb + (uint32_t)st * ST_8K;
    const uint32_t off0 = (uint32_t)tid * 16u;
    pf8_cp16(dstBase + off0,         src + off0,         true);
    pf8_cp16(dstBase + 4096u + off0, src + 4096u + off0, true);
    pf8_cpCommit();
  };

  const int abPairs = (abLim + 1) >> 1;
  const int steps = abPairs + 2;

  issue8K(wOutPack, 0);
  issue8K(wOutPack + ST_8K, 1);

  size_t prIdx[2];
  bool live[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    prIdx[h] = pairAt(row0 + warp * 16 + g + 8 * h);
    live[h] = prIdx[h] != SIZE_MAX;
  }

  const float* wOutSc = reinterpret_cast<const float*>(wOutPack + 16384);
  const int bRowL = (lane & 7) + ((lane >> 4) << 3), bC16L = (lane >> 3) & 1;
  const uint32_t bSwL = (uint32_t)pf8_sw32(bRowL, bC16L);

#if !LF_PAIRFUSE80_I8_RHAD128
  uint32_t zNew[2][16];
#endif
  float sumZ[2] = { 0.f, 0.f };

#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    uint4 pw[2][2], gw[2][2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      if (live[h]) {
        const size_t row = row0 + warp * 16 + g + 8 * h;
        const __nv_bfloat16* pr = reinterpret_cast<const __nv_bfloat16*>(pair) + prIdx[h] * C + hh * 64 + tig * 8;
        const half* gr = t2 + row * C + hh * 64 + tig * 8;
        gw[h][0] = *reinterpret_cast<const uint4*>(gr);
        gw[h][1] = *reinterpret_cast<const uint4*>(gr + 32);
        pw[h][0] = *reinterpret_cast<const uint4*>(pr);
        pw[h][1] = *reinterpret_cast<const uint4*>(pr + 32);
      }
    }
    if (hh == 0) { pf8_cpWait<1>(); __syncthreads(); }
    else         { pf8_cpWait<0>(); __syncthreads(); issue8K(wInPack + (size_t)(abPairs > 0 ? 0 : 16) * 4096u, 0); }

    const uint32_t wBase = sb + (uint32_t)hh * ST_8K + bSwL;
    int acc[8][4] = {};
    uint32_t fb[4];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
      for (int n2 = 0; n2 < 4; ++n2) {
        pf8_ldsm4(fb, wBase + (uint32_t)(ks * 2048 + n2 * 512));
        pf8_mmaS8(acc[2 * n2],     xa[ks], fb[0], fb[1]);
        pf8_mmaS8(acc[2 * n2 + 1], xa[ks], fb[2], fb[3]);
      }
    }
#pragma unroll
    for (int h4 = 0; h4 < 2; ++h4) {
      const int cBase = hh * 64 + h4 * 32 + tig * 8;
      const float4 ws0 = __ldg(reinterpret_cast<const float4*>(wOutSc + cBase));
      const float4 ws1 = __ldg(reinterpret_cast<const float4*>(wOutSc + cBase + 4));
      const float ws[8] = { ws0.x, ws0.y, ws0.z, ws0.w, ws1.x, ws1.y, ws1.z, ws1.w };
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        if (!live[h]) {
#if !LF_PAIRFUSE80_I8_RHAD128
#pragma unroll
          for (int s = 0; s < 4; ++s) zNew[h][(hh * 2 + h4) * 4 + s] = 0u;
#endif
          continue;
        }
        const uint32_t ps[4] = { pw[h][h4].x, pw[h][h4].y, pw[h][h4].z, pw[h][h4].w };
        const uint32_t gs[4] = { gw[h][h4].x, gw[h][h4].y, gw[h][h4].z, gw[h][h4].w };
        uint32_t o[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const float2 g2 = __half22float2(*reinterpret_cast<const half2*>(&gs[s]));
          float2 v = pf8_bf2f(ps[s]);
          const float ox = pf8_i2f(acc[h4 * 4 + s][2 * h])     * (xInv[h] * ws[2 * s]);
          const float oy = pf8_i2f(acc[h4 * 4 + s][2 * h + 1]) * (xInv[h] * ws[2 * s + 1]);
          v.x += ox * pf8_sigm(g2.x);
          v.y += oy * pf8_sigm(g2.y);
          o[s] = pf8_packBf2(v.x, v.y);
#if !LF_PAIRFUSE80_I8_RHAD128
          zNew[h][(hh * 2 + h4) * 4 + s] = o[s];
#endif
          const float2 zf = pf8_bf2f(o[s]);
          sumZ[h] += zf.x + zf.y;
        }
        *reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(pair) + prIdx[h] * C + cBase) = make_uint4(o[0], o[1], o[2], o[3]);
      }
    }
  }

#if LF_PAIRFUSE80_I8_RHAD128
  pf8_lnQuantPair2RowsRHad128<true>(reinterpret_cast<const __nv_bfloat16*>(pair), prIdx[0], prIdx[1], sumZ[0], sumZ[1], live[0], live[1], inLnScale, inLnOffset, tig, xa, xInv);
#else
  pf8_lnQuantZNew(zNew, sumZ, live, inLnScale, inLnOffset, tig, xa, xInv);
#endif

  // Phase 2: NC=64 (2 x 4KB stages together -> 16 channels per iter, 256 threads = 100% active coalesced stores)
  __nv_bfloat16* Ta = reinterpret_cast<__nv_bfloat16*>(smem + 2u * ST_8K);
  __nv_bfloat16* Tb = Ta + 16 * LDT;
  const float* wInSc = reinterpret_cast<const float*>(wInPack + 20 * 4096);
  const float m0 = live[0] ? (mask ? mask[prIdx[0]] : 1.f) : 0.f;
  const float m1 = live[1] ? (mask ? mask[prIdx[1]] : 1.f) : 0.f;
  const int lr0 = warp * 16 + g, lr1 = lr0 + 8;
  const int ch0 = tid >> 4, r8 = (tid & 15) * 8;

  auto stageOff = [&](int it) -> size_t {
    return (size_t)(it < abPairs ? (2 * it) : (16 + 2 * (it - abPairs))) * 4096u;
  };
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0 && defined(LF_TRI_JLM0_GRAM) && LF_TRI_JLM0_GRAM > 0
  uint32_t nfAcc = 0u;
#endif

  for (int it = 0; it < steps; ++it) {
    const int st = it & 1;
    pf8_cpWait<0>();
    __syncthreads();
    if (it + 1 < steps) issue8K(wInPack + stageOff(it + 1), st ^ 1);

    if (it < abPairs) {
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int j = 2 * it + sub;
        if (j >= abLim) break;
        const uint32_t wBase = sb + (uint32_t)st * ST_8K + (uint32_t)sub * 4096u + bSwL;
        int p[2][4] = {}, q[2][4] = {};
        uint32_t f0[4], f1[4];
        pf8_ldsm4(f0, wBase);
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          pf8_ldsm4(f1, wBase + (uint32_t)(ks * 1024 + 512));
          pf8_mmaS8(p[0], xa[ks], f0[0], f0[1]); pf8_mmaS8(p[1], xa[ks], f0[2], f0[3]);
          if (ks + 1 < 4) pf8_ldsm4(f0, wBase + (uint32_t)((ks + 1) * 1024));
          pf8_mmaS8(q[0], xa[ks], f1[0], f1[1]); pf8_mmaS8(q[1], xa[ks], f1[2], f1[3]);
        }
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          const int ch = sub * 8 + nt * 4 + tig;
          const int col0 = j * 16 + nt * 8 + tig * 2;
          const float2 sp = __ldg(reinterpret_cast<const float2*>(wInSc + col0));
          const float2 sq = __ldg(reinterpret_cast<const float2*>(wInSc + 256 + col0));
          const float p00 = pf8_i2f(p[nt][0]) * (xInv[0] * sp.x), q00 = pf8_i2f(q[nt][0]) * (xInv[0] * sq.x);
          const float p01 = pf8_i2f(p[nt][1]) * (xInv[0] * sp.y), q01 = pf8_i2f(q[nt][1]) * (xInv[0] * sq.y);
          const float p10 = pf8_i2f(p[nt][2]) * (xInv[1] * sp.x), q10 = pf8_i2f(q[nt][2]) * (xInv[1] * sq.x);
          const float p11 = pf8_i2f(p[nt][3]) * (xInv[1] * sp.y), q11 = pf8_i2f(q[nt][3]) * (xInv[1] * sq.y);
          Ta[ch * LDT + lr0] = __float2bfloat16(p00 * pf8_sigm(q00) * m0);
          Tb[ch * LDT + lr0] = __float2bfloat16(p01 * pf8_sigm(q01) * m0);
          Ta[ch * LDT + lr1] = __float2bfloat16(p10 * pf8_sigm(q10) * m1);
          Tb[ch * LDT + lr1] = __float2bfloat16(p11 * pf8_sigm(q11) * m1);
        }
      }
      __syncthreads();
      const int chGlob = it * 16 + ch0;
      if (chGlob < abLim * 8 && row0 + r8 < cs) {
        const size_t at = (size_t)chGlob * cs + row0 + r8;
        const uint4 va = *reinterpret_cast<const uint4*>(Ta + ch0 * LDT + r8);
        const uint4 vb = *reinterpret_cast<const uint4*>(Tb + ch0 * LDT + r8);
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0 && defined(LF_TRI_JLM0_GRAM) && LF_TRI_JLM0_GRAM > 0
        // Keep 128-bit coalesced STG.E.128 (reading .x/.y/.z/.w after operator= scalarizes under -O1).
        asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(aIn + at), "r"(va.x), "r"(va.y), "r"(va.z), "r"(va.w) : "memory");
        asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(bIn + at), "r"(vb.x), "r"(vb.y), "r"(vb.z), "r"(vb.w) : "memory");
        // Branchless per-bf16-lane exp==0xff check (zero carry across halves since bit 15 of masked word is 0).
        auto badP = [](uint32_t u) { return ((u & 0x7f807f80u) + 0x00800080u) & 0x80008000u; };
        nfAcc |= badP(va.x) | badP(va.y) | badP(va.z) | badP(va.w) |
                 badP(vb.x) | badP(vb.y) | badP(vb.z) | badP(vb.w);
#else
        *reinterpret_cast<uint4*>(aIn + at) = va;
        *reinterpret_cast<uint4*>(bIn + at) = vb;
#endif
      }
    } else {
      const int tPair = it - abPairs;
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const uint32_t wBase = sb + (uint32_t)st * ST_8K + (uint32_t)sub * 4096u + bSwL;
        int p[2][4] = {}, q[2][4] = {};
        uint32_t f0[4], f1[4];
        pf8_ldsm4(f0, wBase);
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          pf8_ldsm4(f1, wBase + (uint32_t)(ks * 1024 + 512));
          pf8_mmaS8(p[0], xa[ks], f0[0], f0[1]); pf8_mmaS8(p[1], xa[ks], f0[2], f0[3]);
          if (ks + 1 < 4) pf8_ldsm4(f0, wBase + (uint32_t)((ks + 1) * 1024));
          pf8_mmaS8(q[0], xa[ks], f1[0], f1[1]); pf8_mmaS8(q[1], xa[ks], f1[2], f1[3]);
        }
        const int c0 = (tPair * 2 + sub) * 32;
        const size_t rA = row0 + lr0, rB = row0 + lr1;
        const float4 ws0 = __ldg(reinterpret_cast<const float4*>(wInSc + 512 + c0 + tig * 8));
        const float4 ws1 = __ldg(reinterpret_cast<const float4*>(wInSc + 512 + c0 + tig * 8 + 4));
        uint32_t wA[4] = {
          pf8_packH2(pf8_i2f(p[0][0]) * (xInv[0] * ws0.x), pf8_i2f(p[0][1]) * (xInv[0] * ws0.y)),
          pf8_packH2(pf8_i2f(p[1][0]) * (xInv[0] * ws0.z), pf8_i2f(p[1][1]) * (xInv[0] * ws0.w)),
          pf8_packH2(pf8_i2f(q[0][0]) * (xInv[0] * ws1.x), pf8_i2f(q[0][1]) * (xInv[0] * ws1.y)),
          pf8_packH2(pf8_i2f(q[1][0]) * (xInv[0] * ws1.z), pf8_i2f(q[1][1]) * (xInv[0] * ws1.w))
        };
        uint32_t wB[4] = {
          pf8_packH2(pf8_i2f(p[0][2]) * (xInv[1] * ws0.x), pf8_i2f(p[0][3]) * (xInv[1] * ws0.y)),
          pf8_packH2(pf8_i2f(p[1][2]) * (xInv[1] * ws0.z), pf8_i2f(p[1][3]) * (xInv[1] * ws0.w)),
          pf8_packH2(pf8_i2f(q[0][2]) * (xInv[1] * ws1.x), pf8_i2f(q[0][3]) * (xInv[1] * ws1.y)),
          pf8_packH2(pf8_i2f(q[1][2]) * (xInv[1] * ws1.z), pf8_i2f(q[1][3]) * (xInv[1] * ws1.w))
        };
        if (rA < pp) *reinterpret_cast<uint4*>(t2 + rA * C + c0 + tig * 8) = make_uint4(wA[0], wA[1], wA[2], wA[3]);
        if (rB < pp) *reinterpret_cast<uint4*>(t2 + rB * C + c0 + tig * 8) = make_uint4(wB[0], wB[1], wB[2], wB[3]);
      }
    }
  }
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0 && defined(LF_TRI_JLM0_GRAM) && LF_TRI_JLM0_GRAM > 0
  if (ovf && nfAcc) atomicExch(ovf, 1u);
#endif
#else
  (void)prod; (void)cnScale; (void)cnOffset; (void)wOutPack; (void)t2; (void)pair; (void)mask;
  (void)inLnScale; (void)inLnOffset; (void)wInPack; (void)aIn; (void)bIn; (void)n; (void)np; (void)cs; (void)abLim;
  __trap();
#endif
}
#else
;
#endif

// -----------------------------------------------------------------------------
// Kernel 2: toutGin80I8K — TriOut(incoming) + GridRow In (+bias), C=128 PAIR16
//   M=128 (8 warps = 256t), 35.0 KB SMEM (2 CTAs/SM = 16 warps/SM on sm_80 & sm_86),
//   4.0x lower L2 weight traffic vs #411, 128 regs, 0 B spills.
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 2)
toutGin80I8K(const __nv_bfloat16* __restrict__ prod,
             const float* __restrict__ cnScale, const float* __restrict__ cnOffset,
             const uint8_t* __restrict__ wOutPack, const half* __restrict__ t2In, float* __restrict__ pair,
             const float* __restrict__ gLnScale, const float* __restrict__ gLnOffset,
             const uint8_t* __restrict__ wGinPack, const half* __restrict__ WqRaw, const half* __restrict__ WbRaw,
             const float* __restrict__ qb,
             half* __restrict__ qkvgOut, half* __restrict__ biasOut,
             int n, int np, size_t cs, int heads, int biasStride)
#if LF_OWN(4)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  constexpr int C = 128, NQ = 512, WARPS = 8, R = 128, NTH = 256, LDP = R + 8;
  constexpr uint32_t ST_64 = 8192u;
  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t sb = pf8_sm(smem);
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const size_t row0 = (size_t)blockIdx.x * R, pp = (size_t)np * np;
  const unsigned npu = (unsigned)np, nu = (unsigned)n;
  auto pairAt = [&](size_t q) -> size_t {
    if (q >= pp) return SIZE_MAX;
    unsigned u = (unsigned)q, i = u / npu, j = u - i * npu;
    return i < nu && j < nu ? (size_t)i * nu + j : SIZE_MAX;
  };
  __nv_bfloat16* Ps = reinterpret_cast<__nv_bfloat16*>(smem);
  float* stat = reinterpret_cast<float*>(Ps + C * LDP);
  for (int t = tid; t < C * (R / 8); t += NTH) {
    int c = t >> 4, r = (t & 15) * 8;
    size_t row = row0 + r;
    pf8_cp16(pf8_sm(Ps + c * LDP + r), prod + (size_t)c * cs + (row < cs ? row : 0), row < cs);
  }
  pf8_cpCommit();
  pf8_cpWait<0>();
  __syncthreads();

  {
    constexpr int W = 8, G = 4;
    auto reduce = [&](float (&s)[G]) {
      s[0] += s[2]; s[1] += s[3]; s[0] += s[1];
      float v = s[0];
      v += __shfl_xor_sync(~0u, v, 4, W);
      v += __shfl_xor_sync(~0u, v, 2, W);
      v += __shfl_xor_sync(~0u, v, 1, W);
      return v;
    };
    for (int base = 0; base < R; base += 2 * WARPS * G) {
      const int r = base + 2 * (warp * G + lane / W);
      uint32_t words[G][4];
#pragma unroll
      for (int j = 0; j < G; ++j)
#pragma unroll
        for (int k = 0; k < 4; ++k)
          words[j][k] = *reinterpret_cast<const uint32_t*>(Ps + (lane % W + W * j + 32 * k) * LDP + r);
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        float sum[G] = {}, sq[G] = {};
#pragma unroll
        for (int j = 0; j < G; ++j)
#pragma unroll
          for (int k = 0; k < 4; ++k) sum[j] += __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&words[j][k])[e]);
        const float mean = reduce(sum) * (1.f / 128.f);
#pragma unroll
        for (int j = 0; j < G; ++j)
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            float x = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&words[j][k])[e]) - mean;
            sq[j] += x * x;
          }
        const float var = reduce(sq) * (1.f / 128.f);
        if (lane % W == 0) { stat[r + e] = mean; stat[R + r + e] = rsqrtf(var + 1e-5f); }
      }
    }
  }
  __syncthreads();

  const int ra = warp * 16 + g, rb = ra + 8;
  float xInv[2];
  uint32_t xa[4][4];
#if LF_PAIRFUSE80_I8_RHAD128
  (void)rb;
  pf8_quantPs2RowsRHad128<LDP>(Ps, stat, R, cnScale, cnOffset, ra, tig, xa, xInv);
#else
  const float ma = stat[ra], ia = stat[R + ra], mb = stat[rb], ib = stat[R + rb];
  uint32_t uMaxA = 0u, uMaxB = 0u;
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const int cBase = ks * 32 + tig * 8;
    const float4 sc0 = __ldg(reinterpret_cast<const float4*>(cnScale + cBase));
    const float4 sc1 = __ldg(reinterpret_cast<const float4*>(cnScale + cBase + 4));
    const float4 of0 = __ldg(reinterpret_cast<const float4*>(cnOffset + cBase));
    const float4 of1 = __ldg(reinterpret_cast<const float4*>(cnOffset + cBase + 4));
    auto nA = [&](int e, float sc, float of) { return (__bfloat162float(Ps[(cBase + e) * LDP + ra]) - ma) * ia * sc + of; };
    auto nB = [&](int e, float sc, float of) { return (__bfloat162float(Ps[(cBase + e) * LDP + rb]) - mb) * ib * sc + of; };
    uMaxA = max(uMaxA, max(pf8_absBits(nA(0, sc0.x, of0.x)), pf8_absBits(nA(1, sc0.y, of0.y))));
    uMaxA = max(uMaxA, max(pf8_absBits(nA(2, sc0.z, of0.z)), pf8_absBits(nA(3, sc0.w, of0.w))));
    uMaxA = max(uMaxA, max(pf8_absBits(nA(4, sc1.x, of1.x)), pf8_absBits(nA(5, sc1.y, of1.y))));
    uMaxA = max(uMaxA, max(pf8_absBits(nA(6, sc1.z, of1.z)), pf8_absBits(nA(7, sc1.w, of1.w))));
    uMaxB = max(uMaxB, max(pf8_absBits(nB(0, sc0.x, of0.x)), pf8_absBits(nB(1, sc0.y, of0.y))));
    uMaxB = max(uMaxB, max(pf8_absBits(nB(2, sc0.z, of0.z)), pf8_absBits(nB(3, sc0.w, of0.w))));
    uMaxB = max(uMaxB, max(pf8_absBits(nB(4, sc1.x, of1.x)), pf8_absBits(nB(5, sc1.y, of1.y))));
    uMaxB = max(uMaxB, max(pf8_absBits(nB(6, sc1.z, of1.z)), pf8_absBits(nB(7, sc1.w, of1.w))));
  }
  uMaxA = pf8_quadMaxBits(uMaxA);
  uMaxB = pf8_quadMaxBits(uMaxB);
  const float mxA = __uint_as_float(uMaxA), mxB = __uint_as_float(uMaxB);
  const bool okA = (uMaxA > 0x0d800000u && uMaxA < 0x7f800000u);
  const bool okB = (uMaxB > 0x0d800000u && uMaxB < 0x7f800000u);
  const float qsA = okA ? (126.99f * pf8_rcpFast(mxA)) : 0.f;
  const float qsB = okB ? (126.99f * pf8_rcpFast(mxB)) : 0.f;
  xInv[0] = (uMaxA >= 0x7f800000u) ? __int_as_float(0x7fc00000) : (okA ? mxA * (1.f / 126.99f) : 0.f);
  xInv[1] = (uMaxB >= 0x7f800000u) ? __int_as_float(0x7fc00000) : (okB ? mxB * (1.f / 126.99f) : 0.f);
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const int cBase = ks * 32 + tig * 8;
    const float4 sc0 = __ldg(reinterpret_cast<const float4*>(cnScale + cBase));
    const float4 sc1 = __ldg(reinterpret_cast<const float4*>(cnScale + cBase + 4));
    const float4 of0 = __ldg(reinterpret_cast<const float4*>(cnOffset + cBase));
    const float4 of1 = __ldg(reinterpret_cast<const float4*>(cnOffset + cBase + 4));
    auto nA = [&](int e, float sc, float of) { return (__bfloat162float(Ps[(cBase + e) * LDP + ra]) - ma) * ia * sc + of; };
    auto nB = [&](int e, float sc, float of) { return (__bfloat162float(Ps[(cBase + e) * LDP + rb]) - mb) * ib * sc + of; };
    xa[ks][0] = okA ? pf8_packS8x4(nA(0, sc0.x, of0.x), nA(1, sc0.y, of0.y), nA(2, sc0.z, of0.z), nA(3, sc0.w, of0.w), qsA) : 0u;
    xa[ks][1] = okB ? pf8_packS8x4(nB(0, sc0.x, of0.x), nB(1, sc0.y, of0.y), nB(2, sc0.z, of0.z), nB(3, sc0.w, of0.w), qsB) : 0u;
    xa[ks][2] = okA ? pf8_packS8x4(nA(4, sc1.x, of1.x), nA(5, sc1.y, of1.y), nA(6, sc1.z, of1.z), nA(7, sc1.w, of1.w), qsA) : 0u;
    xa[ks][3] = okB ? pf8_packS8x4(nB(4, sc1.x, of1.x), nB(5, sc1.y, of1.y), nB(6, sc1.z, of1.z), nB(7, sc1.w, of1.w), qsB) : 0u;
  }
#endif
  __syncthreads();

  auto issue64 = [&](const uint8_t* src, int st) {
    const uint32_t dstBase = sb + (uint32_t)st * ST_64;
    const uint32_t off = (uint32_t)tid * 16u;
    pf8_cp16(dstBase + off,         src + off,         true);
    pf8_cp16(dstBase + 4096u + off, src + 4096u + off, true);
    pf8_cpCommit();
  };

  issue64(wOutPack, 0);
  issue64(wOutPack + ST_64, 1);

  size_t prIdx[2];
  bool live[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    prIdx[h] = pairAt(row0 + warp * 16 + g + 8 * h);
    live[h] = prIdx[h] != SIZE_MAX;
  }

  const float* wOutSc = reinterpret_cast<const float*>(wOutPack + 16384);
  const int bRowL = (lane & 7) + ((lane >> 4) << 3), bC16L = (lane >> 3) & 1;
  const uint32_t bSwL = (uint32_t)pf8_sw32(bRowL, bC16L);

#if !LF_PAIRFUSE80_I8_RHAD128
  uint32_t zNew[2][16];
#endif
  float sumZ[2] = { 0.f, 0.f };

#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    uint4 pw[2][2], gw[2][2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      if (live[h]) {
        const size_t row = row0 + warp * 16 + g + 8 * h;
        const __nv_bfloat16* pr = reinterpret_cast<const __nv_bfloat16*>(pair) + prIdx[h] * C + hh * 64 + tig * 8;
        const half* gr = t2In + row * C + hh * 64 + tig * 8;
        gw[h][0] = *reinterpret_cast<const uint4*>(gr);
        gw[h][1] = *reinterpret_cast<const uint4*>(gr + 32);
        pw[h][0] = *reinterpret_cast<const uint4*>(pr);
        pw[h][1] = *reinterpret_cast<const uint4*>(pr + 32);
      }
    }
    if (hh == 0) { pf8_cpWait<1>(); __syncthreads(); }
    else         { pf8_cpWait<0>(); __syncthreads(); issue64(wGinPack, 0); }

    const uint32_t wBase = sb + (uint32_t)hh * ST_64 + bSwL;
    int acc[8][4];
    uint32_t fb[4];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
      for (int n2 = 0; n2 < 4; ++n2) {
        pf8_ldsm4(fb, wBase + (uint32_t)(ks * 2048 + n2 * 512));
        if (ks == 0) {
          pf8_mmaS8_0(acc[2 * n2],     xa[0], fb[0], fb[1]);
          pf8_mmaS8_0(acc[2 * n2 + 1], xa[0], fb[2], fb[3]);
        } else {
          pf8_mmaS8(acc[2 * n2],     xa[ks], fb[0], fb[1]);
          pf8_mmaS8(acc[2 * n2 + 1], xa[ks], fb[2], fb[3]);
        }
      }
    }
#pragma unroll
    for (int h4 = 0; h4 < 2; ++h4) {
      const int cBase = hh * 64 + h4 * 32 + tig * 8;
      const float4 ws0 = __ldg(reinterpret_cast<const float4*>(wOutSc + cBase));
      const float4 ws1 = __ldg(reinterpret_cast<const float4*>(wOutSc + cBase + 4));
      const float ws[8] = { ws0.x, ws0.y, ws0.z, ws0.w, ws1.x, ws1.y, ws1.z, ws1.w };
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        if (!live[h]) {
#if !LF_PAIRFUSE80_I8_RHAD128
#pragma unroll
          for (int s = 0; s < 4; ++s) zNew[h][(hh * 2 + h4) * 4 + s] = 0u;
#endif
          continue;
        }
        const uint32_t ps[4] = { pw[h][h4].x, pw[h][h4].y, pw[h][h4].z, pw[h][h4].w };
        const uint32_t gs[4] = { gw[h][h4].x, gw[h][h4].y, gw[h][h4].z, gw[h][h4].w };
        uint32_t o[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const float2 g2 = __half22float2(*reinterpret_cast<const half2*>(&gs[s]));
          float2 v = pf8_bf2f(ps[s]);
          const float ox = pf8_i2f(acc[h4 * 4 + s][2 * h])     * (xInv[h] * ws[2 * s]);
          const float oy = pf8_i2f(acc[h4 * 4 + s][2 * h + 1]) * (xInv[h] * ws[2 * s + 1]);
          v.x += ox * pf8_sigm(g2.x);
          v.y += oy * pf8_sigm(g2.y);
          o[s] = pf8_packBf2(v.x, v.y);
#if !LF_PAIRFUSE80_I8_RHAD128
          zNew[h][(hh * 2 + h4) * 4 + s] = o[s];
#endif
          const float2 zf = pf8_bf2f(o[s]);
          sumZ[h] += zf.x + zf.y;
        }
        *reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(pair) + prIdx[h] * C + cBase) = make_uint4(o[0], o[1], o[2], o[3]);
      }
    }
  }

#if LF_PAIRFUSE80_I8_RHAD128
  pf8_lnQuantPair2RowsRHad128<true>(reinterpret_cast<const __nv_bfloat16*>(pair), prIdx[0], prIdx[1], sumZ[0], sumZ[1], live[0], live[1], gLnScale, gLnOffset, tig, xa, xInv);
#else
  pf8_lnQuantZNewFast(zNew, sumZ, (live[0] ? 1u : 0u) | (live[1] ? 2u : 0u), gLnScale, gLnOffset, tig, xa, xInv);
#endif

  const float* wQSc = reinterpret_cast<const float*>(wGinPack + 65536 + 2048);
  const float* wBSc = wQSc + NQ;
  uint32_t nfAcc = 0u;
  const bool anyLive = __any_sync(~0u, live[0] || live[1]);

  for (int j = 0; j < 8; ++j) {
    const int st = j & 1;
    pf8_cpWait<0>();
    __syncthreads();
    if (j + 1 < 8) issue64(wGinPack + (size_t)(j + 1) * ST_64, st ^ 1);
    else {
      const uint32_t dstB = sb + (uint32_t)(st ^ 1) * ST_64;
      if (tid < 128) pf8_cp16(dstB + (uint32_t)tid * 16u, wGinPack + 65536 + (size_t)tid * 16u, true);
      pf8_cpCommit();
    }
    const uint32_t wBase = sb + (uint32_t)st * ST_64 + bSwL;
    int acc[8][4];
    uint32_t f[4];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
      for (int n2 = 0; n2 < 4; ++n2) {
        pf8_ldsm4(f, wBase + (uint32_t)(ks * 2048 + n2 * 512));
        if (ks == 0) {
          pf8_mmaS8_0(acc[2 * n2],     xa[0], f[0], f[1]);
          pf8_mmaS8_0(acc[2 * n2 + 1], xa[0], f[2], f[3]);
        } else {
          pf8_mmaS8(acc[2 * n2],     xa[ks], f[0], f[1]);
          pf8_mmaS8(acc[2 * n2 + 1], xa[ks], f[2], f[3]);
        }
      }
    }
    if (anyLive) {
#pragma unroll
      for (int h4 = 0; h4 < 2; ++h4) {
        const int col = j * 64 + h4 * 32 + tig * 8;
        const float4 ws0 = __ldg(reinterpret_cast<const float4*>(wQSc + col));
        const float4 ws1 = __ldg(reinterpret_cast<const float4*>(wQSc + col + 4));
        const float ws[8] = { ws0.x, ws0.y, ws0.z, ws0.w, ws1.x, ws1.y, ws1.z, ws1.w };
        float qbv[8] = {};
        if (qb && j >= 6) {
          const float4 b0 = __ldg(reinterpret_cast<const float4*>(qb + col - 384));
          const float4 b1 = __ldg(reinterpret_cast<const float4*>(qb + col - 384 + 4));
          qbv[0] = b0.x; qbv[1] = b0.y; qbv[2] = b0.z; qbv[3] = b0.w;
          qbv[4] = b1.x; qbv[5] = b1.y; qbv[6] = b1.z; qbv[7] = b1.w;
        }
        uint32_t wA[4], wB[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const float ax = pf8_i2f(acc[h4 * 4 + s][0]) * (xInv[0] * ws[2 * s])     + qbv[2 * s];
          const float ay = pf8_i2f(acc[h4 * 4 + s][1]) * (xInv[0] * ws[2 * s + 1]) + qbv[2 * s + 1];
          const float bx = pf8_i2f(acc[h4 * 4 + s][2]) * (xInv[1] * ws[2 * s])     + qbv[2 * s];
          const float by = pf8_i2f(acc[h4 * 4 + s][3]) * (xInv[1] * ws[2 * s + 1]) + qbv[2 * s + 1];
          wA[s] = pf8_packH2(ax, ay);
          wB[s] = pf8_packH2(bx, by);
          if (live[0]) nfAcc |= pf8_h2NfBits(wA[s]);
          if (live[1]) nfAcc |= pf8_h2NfBits(wB[s]);
        }
        if (live[0]) *reinterpret_cast<uint4*>(qkvgOut + prIdx[0] * NQ + col) = make_uint4(wA[0], wA[1], wA[2], wA[3]);
        if (live[1]) *reinterpret_cast<uint4*>(qkvgOut + prIdx[1] * NQ + col) = make_uint4(wB[0], wB[1], wB[2], wB[3]);
      }
    }
  }

  pf8_cpWait<0>();
  __syncthreads();
  const uint32_t wbBase = sb + bSwL;
  int bacc[2][4] = {};
  uint32_t fb[4];
  if (heads <= 8) {
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      pf8_ldsm4(fb, wbBase + (uint32_t)(ks * 512));
      pf8_mmaS8(bacc[0], xa[ks], fb[0], fb[1]);
    }
  } else {
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      pf8_ldsm4(fb, wbBase + (uint32_t)(ks * 512));
      pf8_mmaS8(bacc[0], xa[ks], fb[0], fb[1]);
      pf8_mmaS8(bacc[1], xa[ks], fb[2], fb[3]);
    }
  }
  for (int nt = 0; nt < 2; ++nt) {
    const int h0 = nt * 8 + tig * 2;
    if (h0 >= heads) continue;
    const float2 bs = __ldg(reinterpret_cast<const float2*>(wBSc + h0));
    auto stB = [&](int h, float v0, float v1) {
      if (!live[h]) return;
      const unsigned pu = (unsigned)prIdx[h], pi = pu / nu, pj = pu - pi * nu;
      half* d0 = biasOut + ((size_t)h0 * nu + pi) * biasStride;
      const half hv0 = __float2half(v0 * PF8_LOG2E);
      d0[pj] = hv0;
      nfAcc |= pf8_h1NfBits(hv0) << 16;
      if (biasStride > n && pj + 1 == nu) for (int z = n; z < biasStride; ++z) d0[z] = __float2half(0.f);
      if (h0 + 1 < heads) {
        half* d1 = biasOut + ((size_t)(h0 + 1) * nu + pi) * biasStride;
        const half hv1 = __float2half(v1 * PF8_LOG2E);
        d1[pj] = hv1;
        nfAcc |= pf8_h1NfBits(hv1) << 16;
        if (biasStride > n && pj + 1 == nu) for (int z = n; z < biasStride; ++z) d1[z] = __float2half(0.f);
      }
    };
    stB(0, pf8_i2f(bacc[nt][0]) * (xInv[0] * bs.x), pf8_i2f(bacc[nt][1]) * (xInv[0] * bs.y));
    stB(1, pf8_i2f(bacc[nt][2]) * (xInv[1] * bs.x), pf8_i2f(bacc[nt][3]) * (xInv[1] * bs.y));
  }
  if (__any_sync(~0u, (nfAcc & 0x80008000u) != 0u)) {
    __syncwarp();
    const unsigned pu0 = live[0] ? (unsigned)prIdx[0] : 0u, pu1 = live[1] ? (unsigned)prIdx[1] : 0u;
    const unsigned pi0 = pu0 / nu, pj0 = pu0 - pi0 * nu;
    const unsigned pi1 = pu1 / nu, pj1 = pu1 - pi1 * nu;
    pf8_fixupGinWarp(reinterpret_cast<const __nv_bfloat16*>(pair), gLnScale, gLnOffset,
                     WqRaw, WbRaw, qb, qkvgOut, biasOut, n, heads, biasStride, false,
                     prIdx[0], prIdx[1], prIdx[0], prIdx[1], pi0, pj0, pi1, pj1, live[0], live[1], lane);
  }
#else
  (void)prod; (void)cnScale; (void)cnOffset; (void)wOutPack; (void)t2In; (void)pair;
  (void)gLnScale; (void)gLnOffset; (void)wGinPack; (void)WqRaw; (void)WbRaw; (void)qb;
  (void)qkvgOut; (void)biasOut; (void)n; (void)np; (void)cs; (void)heads; (void)biasStride;
  __trap();
#endif
}
#else
;
#endif

// -----------------------------------------------------------------------------
// Kernel 3: goutGin80I8K — GridRow Out + GridCol In (+bias), 16x8 2D Tile, C=128
//   M=128 (8 warps = 256t), 16.0 KB SMEM (2 CTAs/SM = 16 warps/SM on sm_80 & sm_86),
//   0 Gs SMEM, 4.0x lower L2 weight traffic vs #411, 16 KB contiguous qkvgCol/j, 128 regs, 0 B spills.
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 2)
goutGin80I8K(const half* __restrict__ gatheredRow, const uint8_t* __restrict__ wOutPack, const float* __restrict__ obRow,
             float* __restrict__ pair,
             const float* __restrict__ gLnScale, const float* __restrict__ gLnOffset,
             const uint8_t* __restrict__ wGinPack, const half* __restrict__ WqColRaw, const half* __restrict__ WbColRaw,
             const float* __restrict__ qbCol,
             half* __restrict__ qkvgCol, half* __restrict__ biasCol,
             int n, int heads, int biasStride, bool swapBias)
#if LF_OWN(4)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  constexpr int C = 128, NQ = 512;
  constexpr uint32_t ST_64 = 8192u;
  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t sb = pf8_sm(smem);
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const unsigned nu = (unsigned)n;

  auto ijOf = [&](int r, unsigned& iOut, unsigned& jOut) -> bool {
    iOut = blockIdx.y * 16u + (unsigned)(r >> 3);
    jOut = blockIdx.x * 8u + (unsigned)(r & 7);
    return iOut < nu && jOut < nu;
  };
  auto issue64 = [&](const uint8_t* src, int st) {
    const uint32_t dstBase = sb + (uint32_t)st * ST_64;
    const uint32_t off = (uint32_t)tid * 16u;
    pf8_cp16(dstBase + off,         src + off,         true);
    pf8_cp16(dstBase + 4096u + off, src + 4096u + off, true);
    pf8_cpCommit();
  };

  issue64(wOutPack, 0);
  issue64(wOutPack + ST_64, 1);

  bool live[2];
  size_t rowIdx[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    unsigned pih, pjh;
    live[h] = ijOf(warp * 16 + g + 8 * h, pih, pjh);
    rowIdx[h] = live[h] ? (size_t)pih * nu + pjh : 0;
  }

  float xInv[2];
  uint32_t xa[4][4];
#if LF_PAIRFUSE80_I8_RHAD128
  pf8_quantGath2RowsRHad128(gatheredRow, rowIdx[0], rowIdx[1], live[0], live[1], tig, xa, xInv);
  asm volatile("" ::: "memory");
#else
  uint4 gv[2][4];
  uint32_t uMax[2] = { 0u, 0u };
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    if (live[h]) {
      const half* gp = gatheredRow + rowIdx[h] * C + tig * 8;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        gv[h][ks] = *reinterpret_cast<const uint4*>(gp + ks * 32);
        const uint32_t w[4] = { gv[h][ks].x, gv[h][ks].y, gv[h][ks].z, gv[h][ks].w };
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const float2 f = __half22float2(*reinterpret_cast<const half2*>(&w[s]));
          uMax[h] = max(uMax[h], max(pf8_absBits(f.x), pf8_absBits(f.y)));
        }
      }
    } else {
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) gv[h][ks] = make_uint4(0, 0, 0, 0);
    }
  }
  uMax[0] = pf8_quadMaxBits(uMax[0]);
  uMax[1] = pf8_quadMaxBits(uMax[1]);
  const float mx0 = __uint_as_float(uMax[0]), mx1 = __uint_as_float(uMax[1]);
  const bool ok0 = live[0] && (uMax[0] > 0x0d800000u && uMax[0] < 0x7f800000u);
  const bool ok1 = live[1] && (uMax[1] > 0x0d800000u && uMax[1] < 0x7f800000u);
  const float qs0 = ok0 ? (126.99f * pf8_rcpFast(mx0)) : 0.f;
  const float qs1 = ok1 ? (126.99f * pf8_rcpFast(mx1)) : 0.f;
  xInv[0] = !live[0] ? 0.f : (uMax[0] >= 0x7f800000u ? __int_as_float(0x7fc00000) : (ok0 ? mx0 * (1.f / 126.99f) : 0.f));
  xInv[1] = !live[1] ? 0.f : (uMax[1] >= 0x7f800000u ? __int_as_float(0x7fc00000) : (ok1 ? mx1 * (1.f / 126.99f) : 0.f));
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const float2 a0 = __half22float2(*reinterpret_cast<const half2*>(&gv[0][ks].x));
    const float2 a1 = __half22float2(*reinterpret_cast<const half2*>(&gv[0][ks].y));
    const float2 a2 = __half22float2(*reinterpret_cast<const half2*>(&gv[0][ks].z));
    const float2 a3 = __half22float2(*reinterpret_cast<const half2*>(&gv[0][ks].w));
    const float2 b0 = __half22float2(*reinterpret_cast<const half2*>(&gv[1][ks].x));
    const float2 b1 = __half22float2(*reinterpret_cast<const half2*>(&gv[1][ks].y));
    const float2 b2 = __half22float2(*reinterpret_cast<const half2*>(&gv[1][ks].z));
    const float2 b3 = __half22float2(*reinterpret_cast<const half2*>(&gv[1][ks].w));
    xa[ks][0] = ok0 ? pf8_packS8x4(a0.x, a0.y, a1.x, a1.y, qs0) : 0u;
    xa[ks][1] = ok1 ? pf8_packS8x4(b0.x, b0.y, b1.x, b1.y, qs1) : 0u;
    xa[ks][2] = ok0 ? pf8_packS8x4(a2.x, a2.y, a3.x, a3.y, qs0) : 0u;
    xa[ks][3] = ok1 ? pf8_packS8x4(b2.x, b2.y, b3.x, b3.y, qs1) : 0u;
  }
#endif

  const float* wOutSc = reinterpret_cast<const float*>(wOutPack + 16384);
  const int bRowL = (lane & 7) + ((lane >> 4) << 3), bC16L = (lane >> 3) & 1;
  const uint32_t bSwL = (uint32_t)pf8_sw32(bRowL, bC16L);

#if !LF_PAIRFUSE80_I8_RHAD128
  uint32_t zNew[2][16];
#endif
  float sumZ[2] = { 0.f, 0.f };

#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
#if !LF_PAIRFUSE80_I8_RHAD128
    uint4 pw[2][2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      if (live[h]) {
        const __nv_bfloat16* pr = reinterpret_cast<const __nv_bfloat16*>(pair) + rowIdx[h] * C + hh * 64 + tig * 8;
        pw[h][0] = *reinterpret_cast<const uint4*>(pr);
        pw[h][1] = *reinterpret_cast<const uint4*>(pr + 32);
      }
    }
#endif
    if (hh == 0) { pf8_cpWait<1>(); __syncthreads(); }
    else         { pf8_cpWait<0>(); __syncthreads(); issue64(wGinPack, 0); }

    const uint32_t wBase = sb + (uint32_t)hh * ST_64 + bSwL;
    int acc[8][4];
    uint32_t f[4];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
      for (int n2 = 0; n2 < 4; ++n2) {
        pf8_ldsm4(f, wBase + (uint32_t)(ks * 2048 + n2 * 512));
        if (ks == 0) {
          pf8_mmaS8_0(acc[2 * n2],     xa[0], f[0], f[1]);
          pf8_mmaS8_0(acc[2 * n2 + 1], xa[0], f[2], f[3]);
        } else {
          pf8_mmaS8(acc[2 * n2],     xa[ks], f[0], f[1]);
          pf8_mmaS8(acc[2 * n2 + 1], xa[ks], f[2], f[3]);
        }
      }
    }
#pragma unroll
    for (int h4 = 0; h4 < 2; ++h4) {
      const int colOff = hh * 64 + h4 * 32 + tig * 8;
      const float4 ws0 = __ldg(reinterpret_cast<const float4*>(wOutSc + colOff));
      const float4 ws1 = __ldg(reinterpret_cast<const float4*>(wOutSc + colOff + 4));
      const float ws[8] = { ws0.x, ws0.y, ws0.z, ws0.w, ws1.x, ws1.y, ws1.z, ws1.w };
      float ob[8] = {};
      if (obRow) {
        const float4 b0 = __ldg(reinterpret_cast<const float4*>(obRow + colOff));
        const float4 b1 = __ldg(reinterpret_cast<const float4*>(obRow + colOff + 4));
        ob[0] = b0.x; ob[1] = b0.y; ob[2] = b0.z; ob[3] = b0.w;
        ob[4] = b1.x; ob[5] = b1.y; ob[6] = b1.z; ob[7] = b1.w;
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        if (!live[h]) {
#if !LF_PAIRFUSE80_I8_RHAD128
#pragma unroll
          for (int s = 0; s < 4; ++s) zNew[h][(hh * 2 + h4) * 4 + s] = 0u;
#endif
          continue;
        }
#if LF_PAIRFUSE80_I8_RHAD128
        const uint4 pwh = *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(pair) + rowIdx[h] * C + colOff);
        const uint32_t ps[4] = { pwh.x, pwh.y, pwh.z, pwh.w };
#else
        const uint32_t ps[4] = { pw[h][h4].x, pw[h][h4].y, pw[h][h4].z, pw[h][h4].w };
#endif
        uint32_t o[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const float2 v = pf8_bf2f(ps[s]);
          const float ox = pf8_i2f(acc[h4 * 4 + s][2 * h])     * (xInv[h] * ws[2 * s])     + ob[2 * s];
          const float oy = pf8_i2f(acc[h4 * 4 + s][2 * h + 1]) * (xInv[h] * ws[2 * s + 1]) + ob[2 * s + 1];
          o[s] = pf8_packBf2(v.x + ox, v.y + oy);
#if !LF_PAIRFUSE80_I8_RHAD128
          zNew[h][(hh * 2 + h4) * 4 + s] = o[s];
#endif
          const float2 zf = pf8_bf2f(o[s]);
          sumZ[h] += zf.x + zf.y;
        }
        *reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(pair) + rowIdx[h] * C + colOff) = make_uint4(o[0], o[1], o[2], o[3]);
      }
    }
  }

#if LF_PAIRFUSE80_I8_RHAD128
  pf8_lnQuantPair2RowsRHad128<true>(reinterpret_cast<const __nv_bfloat16*>(pair), rowIdx[0], rowIdx[1], sumZ[0], sumZ[1], live[0], live[1], gLnScale, gLnOffset, tig, xa, xInv);
#else
  pf8_lnQuantZNewFast(zNew, sumZ, (live[0] ? 1u : 0u) | (live[1] ? 2u : 0u), gLnScale, gLnOffset, tig, xa, xInv);
#endif

  unsigned pi[2], pj[2];
  size_t colIdx[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    (void)ijOf(warp * 16 + g + 8 * h, pi[h], pj[h]);
    colIdx[h] = live[h] ? (size_t)pj[h] * nu + pi[h] : 0;
  }

  const float* wQSc = reinterpret_cast<const float*>(wGinPack + 65536 + 2048);
  const float* wBSc = wQSc + NQ;
  uint32_t nfAcc = 0u;
  const bool anyLive = __any_sync(~0u, live[0] || live[1]);

  for (int j = 0; j < 8; ++j) {
    const int st = j & 1;
    pf8_cpWait<0>();
    __syncthreads();
    if (j + 1 < 8) issue64(wGinPack + (size_t)(j + 1) * ST_64, st ^ 1);
    else {
      const uint32_t dstB = sb + (uint32_t)(st ^ 1) * ST_64;
      if (tid < 128) pf8_cp16(dstB + (uint32_t)tid * 16u, wGinPack + 65536 + (size_t)tid * 16u, true);
      pf8_cpCommit();
    }
    const uint32_t wBase = sb + (uint32_t)st * ST_64 + bSwL;
    int acc[8][4];
    uint32_t f[4];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
      for (int n2 = 0; n2 < 4; ++n2) {
        pf8_ldsm4(f, wBase + (uint32_t)(ks * 2048 + n2 * 512));
        if (ks == 0) {
          pf8_mmaS8_0(acc[2 * n2],     xa[0], f[0], f[1]);
          pf8_mmaS8_0(acc[2 * n2 + 1], xa[0], f[2], f[3]);
        } else {
          pf8_mmaS8(acc[2 * n2],     xa[ks], f[0], f[1]);
          pf8_mmaS8(acc[2 * n2 + 1], xa[ks], f[2], f[3]);
        }
      }
    }
    if (anyLive) {
#pragma unroll
      for (int h4 = 0; h4 < 2; ++h4) {
        const int col = j * 64 + h4 * 32 + tig * 8;
        const float4 ws0 = __ldg(reinterpret_cast<const float4*>(wQSc + col));
        const float4 ws1 = __ldg(reinterpret_cast<const float4*>(wQSc + col + 4));
        const float ws[8] = { ws0.x, ws0.y, ws0.z, ws0.w, ws1.x, ws1.y, ws1.z, ws1.w };
        float qbv[8] = {};
        if (qbCol && j >= 6) {
          const float4 b0 = __ldg(reinterpret_cast<const float4*>(qbCol + col - 384));
          const float4 b1 = __ldg(reinterpret_cast<const float4*>(qbCol + col - 384 + 4));
          qbv[0] = b0.x; qbv[1] = b0.y; qbv[2] = b0.z; qbv[3] = b0.w;
          qbv[4] = b1.x; qbv[5] = b1.y; qbv[6] = b1.z; qbv[7] = b1.w;
        }
        uint32_t wA[4], wB[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const float ax = pf8_i2f(acc[h4 * 4 + s][0]) * (xInv[0] * ws[2 * s])     + qbv[2 * s];
          const float ay = pf8_i2f(acc[h4 * 4 + s][1]) * (xInv[0] * ws[2 * s + 1]) + qbv[2 * s + 1];
          const float bx = pf8_i2f(acc[h4 * 4 + s][2]) * (xInv[1] * ws[2 * s])     + qbv[2 * s];
          const float by = pf8_i2f(acc[h4 * 4 + s][3]) * (xInv[1] * ws[2 * s + 1]) + qbv[2 * s + 1];
          wA[s] = pf8_packH2(ax, ay);
          wB[s] = pf8_packH2(bx, by);
          if (live[0]) nfAcc |= pf8_h2NfBits(wA[s]);
          if (live[1]) nfAcc |= pf8_h2NfBits(wB[s]);
        }
        if (live[0]) *reinterpret_cast<uint4*>(qkvgCol + colIdx[0] * NQ + col) = make_uint4(wA[0], wA[1], wA[2], wA[3]);
        if (live[1]) *reinterpret_cast<uint4*>(qkvgCol + colIdx[1] * NQ + col) = make_uint4(wB[0], wB[1], wB[2], wB[3]);
      }
    }
  }

  pf8_cpWait<0>();
  __syncthreads();
  const uint32_t wbBase = sb + bSwL;
  int bacc[2][4] = {};
  uint32_t fb[4];
  if (heads <= 8) {
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      pf8_ldsm4(fb, wbBase + (uint32_t)(ks * 512));
      pf8_mmaS8(bacc[0], xa[ks], fb[0], fb[1]);
    }
  } else {
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      pf8_ldsm4(fb, wbBase + (uint32_t)(ks * 512));
      pf8_mmaS8(bacc[0], xa[ks], fb[0], fb[1]);
      pf8_mmaS8(bacc[1], xa[ks], fb[2], fb[3]);
    }
  }
  for (int nt = 0; nt < 2; ++nt) {
    const int h0 = nt * 8 + tig * 2;
    if (h0 >= heads) continue;
    const float2 bs = __ldg(reinterpret_cast<const float2*>(wBSc + h0));
    auto stB = [&](int h, float v0, float v1) {
      if (!live[h]) return;
      const unsigned bi = swapBias ? pj[h] : pi[h], bj = swapBias ? pi[h] : pj[h];
      half* d0 = biasCol + ((size_t)h0 * nu + bi) * biasStride;
      const half hv0 = __float2half(v0 * PF8_LOG2E);
      d0[bj] = hv0;
      nfAcc |= pf8_h1NfBits(hv0) << 16;
      if (biasStride > n && bj + 1 == nu) for (int z = n; z < biasStride; ++z) d0[z] = __float2half(0.f);
      if (h0 + 1 < heads) {
        half* d1 = biasCol + ((size_t)(h0 + 1) * nu + bi) * biasStride;
        const half hv1 = __float2half(v1 * PF8_LOG2E);
        d1[bj] = hv1;
        nfAcc |= pf8_h1NfBits(hv1) << 16;
        if (biasStride > n && bj + 1 == nu) for (int z = n; z < biasStride; ++z) d1[z] = __float2half(0.f);
      }
    };
    stB(0, pf8_i2f(bacc[nt][0]) * (xInv[0] * bs.x), pf8_i2f(bacc[nt][1]) * (xInv[0] * bs.y));
    stB(1, pf8_i2f(bacc[nt][2]) * (xInv[1] * bs.x), pf8_i2f(bacc[nt][3]) * (xInv[1] * bs.y));
  }
  if (__any_sync(~0u, (nfAcc & 0x80008000u) != 0u)) {
    __syncwarp();
    pf8_fixupGinWarp(reinterpret_cast<const __nv_bfloat16*>(pair), gLnScale, gLnOffset,
                     WqColRaw, WbColRaw, qbCol, qkvgCol, biasCol, n, heads, biasStride, swapBias,
                     rowIdx[0], rowIdx[1], colIdx[0], colIdx[1], pi[0], pj[0], pi[1], pj[1], live[0], live[1], lane);
  }
#else
  (void)gatheredRow; (void)wOutPack; (void)obRow; (void)pair;
  (void)gLnScale; (void)gLnOffset; (void)wGinPack; (void)WqColRaw; (void)WbColRaw; (void)qbCol;
  (void)qkvgCol; (void)biasCol; (void)n; (void)heads; (void)biasStride; (void)swapBias;
  __trap();
#endif
}
#else
;
#endif

// -----------------------------------------------------------------------------
// Kernel 4: goutTrans80I8K<NH> — GridCol Out + PairTransition (SwiGLU)
//   [+ optional NH=16 #549 TRANS_HEADS bit-exact FP16 pair logits epilogue],
//   8x8 2D Tile, C=128, 41.25 KB SMEM (3 CTAs/SM on 164 KB sm_80, 2 on 100 KB sm_86),
//   4 warps (128t), 168 regs, 0 B spills, 2-op pf8_i2f, xInv hoisted out of hb.
// -----------------------------------------------------------------------------
template <int NH = 0>
__global__ void __launch_bounds__(128, 3)
goutTrans80I8K(const half* __restrict__ gathered, const uint8_t* __restrict__ wOutPack, const float* __restrict__ ob,
               float* __restrict__ pair,
               const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
               const uint8_t* __restrict__ wTrPack, const half* __restrict__ W1Raw, const half* __restrict__ W2Raw,
               int n, size_t r0Chunk, size_t rowsChunk, int I,
               const float* __restrict__ hScale = nullptr, const float* __restrict__ hOffset = nullptr,
               const half* __restrict__ Wh = nullptr, float* __restrict__ hOut = nullptr)
#if LF_OWN(4)
{
#if defined(__CUDA_ARCH__) && ((__CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890) || (LF_PAIRFUSE80_I8_SM89 && __CUDA_ARCH__ == 890))
  static_assert(NH == 0 || NH == 16, "goutTrans80I8K supports NH=0 or NH=16");
#define LF_GT_2ST_ACTIVE (LF_GT_2ST_SM86 && __CUDA_ARCH__ == 860)
  constexpr int C = 128;
  constexpr uint32_t ST_OUT = 8192u;
  constexpr uint32_t RING_OFF = 16384u;
#if !LF_GT_2ST_ACTIVE
  constexpr uint32_t INVW2_OFF = RING_OFF + 3u * TR_STG_BYTES; // 41,728 B
#endif
#if LF_GT_2ST_SM86
  constexpr size_t ringBytes = LF_GT_2ST_ACTIVE ? 2u * ST_OUT : 3u * TR_STG_BYTES + 512u;
  static_assert(RING_OFF + ringBytes <= 48u * 1024u, "static shared memory exceeds 48 KiB");
  __shared__ __align__(16) unsigned char smem[RING_OFF + ringBytes];
#else
  extern __shared__ __align__(16) unsigned char smem[];
#endif
  const uint32_t sb = pf8_sm(smem);
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const unsigned nu = (unsigned)n;

  auto idxOf = [&](int r, size_t& gIdx, size_t& pIdx) -> bool {
    const size_t rl = (size_t)blockIdx.y * 8 + (unsigned)(r >> 3);
    const unsigned j = blockIdx.x * 8u + (unsigned)(r & 7);
    if (rl >= rowsChunk || j >= nu) { gIdx = 0; pIdx = 0; return false; }
    gIdx = rl * nu + j;
    pIdx = (size_t)j * nu + (r0Chunk + rl);
    return true;
  };
  auto issueOut = [&](int hh) {
    const uint32_t dst = sb + RING_OFF + (uint32_t)hh * ST_OUT;
    const uint8_t* src = wOutPack + (size_t)hh * ST_OUT;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const uint32_t off = (uint32_t)(it * 128 + tid) * 16u;
      pf8_cp16(dst + off, src + off, true);
    }
    pf8_cpCommit();
  };

  issueOut(0);
  issueOut(1);
#if !LF_GT_2ST_ACTIVE
  if (tid < 32) {
    pf8_cp16(sb + INVW2_OFF + (uint32_t)tid * 16u,
             wTrPack + (size_t)(I >> 6) * 3u * TR_STG_BYTES + (size_t)tid * 16u, true);
  }
  pf8_cpCommit();
#endif

  size_t gIdx[2], pIdx[2];
  bool live[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) live[h] = idxOf(warp * 16 + g + 8 * h, gIdx[h], pIdx[h]);

  uint4 gv[2][4];
  uint32_t uMax[2] = { 0u, 0u };
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    if (live[h]) {
      const half* gp = gathered + gIdx[h] * C + tig * 8;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        gv[h][ks] = *reinterpret_cast<const uint4*>(gp + ks * 32);
        const uint32_t w[4] = { gv[h][ks].x, gv[h][ks].y, gv[h][ks].z, gv[h][ks].w };
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const float2 f = __half22float2(*reinterpret_cast<const half2*>(&w[s]));
          uMax[h] = max(uMax[h], max(pf8_absBits(f.x), pf8_absBits(f.y)));
        }
      }
    } else {
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) gv[h][ks] = make_uint4(0, 0, 0, 0);
    }
  }
  uMax[0] = pf8_quadMaxBits(uMax[0]);
  uMax[1] = pf8_quadMaxBits(uMax[1]);
  const float mx0 = __uint_as_float(uMax[0]), mx1 = __uint_as_float(uMax[1]);
  const bool ok0 = live[0] && (uMax[0] > 0x0d800000u && uMax[0] < 0x7f800000u);
  const bool ok1 = live[1] && (uMax[1] > 0x0d800000u && uMax[1] < 0x7f800000u);
  const float qs0 = ok0 ? (126.999f * pf8_rcp(mx0)) : 0.f;
  const float qs1 = ok1 ? (126.999f * pf8_rcp(mx1)) : 0.f;
  float xInv[2] = {
    !live[0] ? 0.f : (uMax[0] >= 0x7f800000u ? __int_as_float(0x7fc00000) : (ok0 ? mx0 * (1.f / 126.999f) : 0.f)),
    !live[1] ? 0.f : (uMax[1] >= 0x7f800000u ? __int_as_float(0x7fc00000) : (ok1 ? mx1 * (1.f / 126.999f) : 0.f))
  };
  uint32_t xa[4][4];
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const float2 a0 = __half22float2(*reinterpret_cast<const half2*>(&gv[0][ks].x));
    const float2 a1 = __half22float2(*reinterpret_cast<const half2*>(&gv[0][ks].y));
    const float2 a2 = __half22float2(*reinterpret_cast<const half2*>(&gv[0][ks].z));
    const float2 a3 = __half22float2(*reinterpret_cast<const half2*>(&gv[0][ks].w));
    const float2 b0 = __half22float2(*reinterpret_cast<const half2*>(&gv[1][ks].x));
    const float2 b1 = __half22float2(*reinterpret_cast<const half2*>(&gv[1][ks].y));
    const float2 b2 = __half22float2(*reinterpret_cast<const half2*>(&gv[1][ks].z));
    const float2 b3 = __half22float2(*reinterpret_cast<const half2*>(&gv[1][ks].w));
    xa[ks][0] = ok0 ? pf8_packS8x4(a0.x, a0.y, a1.x, a1.y, qs0) : 0u;
    xa[ks][1] = ok1 ? pf8_packS8x4(b0.x, b0.y, b1.x, b1.y, qs1) : 0u;
    xa[ks][2] = ok0 ? pf8_packS8x4(a2.x, a2.y, a3.x, a3.y, qs0) : 0u;
    xa[ks][3] = ok1 ? pf8_packS8x4(b2.x, b2.y, b3.x, b3.y, qs1) : 0u;
  }

  __nv_bfloat16* Zmid = reinterpret_cast<__nv_bfloat16*>(smem);
  const float* wOutSc = reinterpret_cast<const float*>(wOutPack + 16384);
  const int bRowL = (lane & 7) + ((lane >> 4) << 3), bC16L = (lane >> 3) & 1;
  const uint32_t bSwL = (uint32_t)pf8_sw32(bRowL, bC16L);

  uint32_t zReg[2][16];
  float sumZ[2] = { 0.f, 0.f };

  pf8_cpWait<0>();
  __syncthreads();

#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    uint4 pw[2][2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      if (live[h]) {
        const __nv_bfloat16* pr = reinterpret_cast<const __nv_bfloat16*>(pair) + pIdx[h] * C + hh * 64 + tig * 8;
        pw[h][0] = *reinterpret_cast<const uint4*>(pr);
        pw[h][1] = *reinterpret_cast<const uint4*>(pr + 32);
      }
    }
    const uint32_t wBase = sb + RING_OFF + (uint32_t)hh * ST_OUT + bSwL;
    int acc[8][4] = {};
    uint32_t f[2][4];
    pf8_ldsm4(f[0], wBase);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
      for (int n2 = 0; n2 < 4; ++n2) {
        const int cur = (ks * 4 + n2) & 1;
        if (n2 + 1 < 4) pf8_ldsm4(f[cur ^ 1], wBase + (uint32_t)(ks * 2048 + (n2 + 1) * 512));
        else if (ks + 1 < 4) pf8_ldsm4(f[cur ^ 1], wBase + (uint32_t)((ks + 1) * 2048));
        pf8_mmaS8(acc[2 * n2],     xa[ks], f[cur][0], f[cur][1]);
        pf8_mmaS8(acc[2 * n2 + 1], xa[ks], f[cur][2], f[cur][3]);
      }
    }
#pragma unroll
    for (int h4 = 0; h4 < 2; ++h4) {
      const int cBase = hh * 64 + h4 * 32 + tig * 8;
      const float4 ws0 = __ldg(reinterpret_cast<const float4*>(wOutSc + cBase));
      const float4 ws1 = __ldg(reinterpret_cast<const float4*>(wOutSc + cBase + 4));
      const float ws[8] = { ws0.x, ws0.y, ws0.z, ws0.w, ws1.x, ws1.y, ws1.z, ws1.w };
      float obv[8] = {};
      if (ob) {
        const float4 b0 = __ldg(reinterpret_cast<const float4*>(ob + cBase));
        const float4 b1 = __ldg(reinterpret_cast<const float4*>(ob + cBase + 4));
        obv[0] = b0.x; obv[1] = b0.y; obv[2] = b0.z; obv[3] = b0.w;
        obv[4] = b1.x; obv[5] = b1.y; obv[6] = b1.z; obv[7] = b1.w;
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        if (!live[h]) {
#pragma unroll
          for (int s = 0; s < 4; ++s) zReg[h][(hh * 2 + h4) * 4 + s] = 0u;
          continue;
        }
        const uint32_t ps[4] = { pw[h][h4].x, pw[h][h4].y, pw[h][h4].z, pw[h][h4].w };
        uint32_t o[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const float2 v = pf8_bf2f(ps[s]);
          const float ox = pf8_i2f(acc[h4 * 4 + s][2 * h])     * (xInv[h] * ws[2 * s])     + obv[2 * s];
          const float oy = pf8_i2f(acc[h4 * 4 + s][2 * h + 1]) * (xInv[h] * ws[2 * s + 1]) + obv[2 * s + 1];
          o[s] = pf8_packBf2(v.x + ox, v.y + oy);
          zReg[h][(hh * 2 + h4) * 4 + s] = o[s];
          const float2 zf = pf8_bf2f(o[s]);
          sumZ[h] += zf.x + zf.y;
        }
        *reinterpret_cast<uint4*>(Zmid + pf8_sw128(warp * 16 + g + 8 * h, cBase)) = make_uint4(o[0], o[1], o[2], o[3]);
      }
    }
  }
  __syncthreads();

  pf8_lnQuantZNew(zReg, sumZ, live, lnScale, lnOffset, tig, xa, xInv);

  const bool needSafe = __syncthreads_or(!(xInv[0] < 1024.f) || !(xInv[1] < 1024.f));
  if (needSafe) {
    size_t g0, g1, p0, p1;
    const bool l0 = idxOf(warp * 16 + g, g0, p0);
    const bool l1 = idxOf(warp * 16 + g + 8, g1, p1);
    pf8_fixupTransWarp<NH>(Zmid, lnScale, lnOffset, W1Raw, W2Raw,
                           reinterpret_cast<__nv_bfloat16*>(pair), p0, p1, l0, l1, warp, lane, I,
                           hScale, hOffset, Wh, hOut, n);
    return;
  }

  // Phase 2: Fast NC=64 SwiGLU + W2 via IMMA.16832 (xInv hoisted out of hb -> -512 FMUL/CTA, 2-op pf8_i2f)
  const int chunks = I >> 6;
  const int totalStgs = chunks * 3;
  const uint8_t* wTrCur = wTrPack + (size_t)tid * 16u;
#if LF_GT_2ST_ACTIVE
  auto issueNextTr = [&](int ringSlot) {
    const uint32_t dst = sb + RING_OFF + (uint32_t)ringSlot * ST_OUT + (uint32_t)tid * 16u;
    pf8_cp16(dst,         wTrCur,         true);
    pf8_cp16(dst + 2048u, wTrCur + 2048u, true);
    pf8_cp16(dst + 4096u, wTrCur + 4096u, true);
    pf8_cp16(dst + 6144u, wTrCur + 6144u, true);
    pf8_cpCommit();
    wTrCur += TR_STG_BYTES;
  };
  if (totalStgs > 0) issueNextTr(0);
  auto acquireStage = [&](int stgIdx) {
    const int slot = stgIdx & 1;
    pf8_cpWait<0>();
    __syncthreads(); // Every warp has released the other slot before its refill.
    if (stgIdx + 1 < totalStgs) issueNextTr(slot ^ 1);
    return sb + RING_OFF + (uint32_t)slot * ST_OUT;
  };
#else
  auto issueNextTr = [&](int ringSlot) {
    const uint32_t dst = sb + RING_OFF + (uint32_t)ringSlot * TR_STG_BYTES + (uint32_t)tid * 16u;
    pf8_cp16(dst,         wTrCur,         true);
    pf8_cp16(dst + 2048u, wTrCur + 2048u, true);
    pf8_cp16(dst + 4096u, wTrCur + 4096u, true);
    pf8_cp16(dst + 6144u, wTrCur + 6144u, true);
    if (tid < 16) pf8_cp16(dst + 8192u, wTrCur + 8192u, true);
    pf8_cpCommit();
    wTrCur += TR_STG_BYTES;
  };
  issueNextTr(0);
  if (totalStgs > 1) issueNextTr(1);
#endif

  float acc[16][4] = {};
  for (int mc = 0; mc < chunks; ++mc) {
    uint32_t h0A[4], h0B[4], h1A[4], h1B[4];
    uint32_t uMaxH0 = 0u, uMaxH1 = 0u;

    // sub = 0
    {
      const int stgIdx = mc * 3;
#if LF_GT_2ST_ACTIVE
      const uint32_t base = acquireStage(stgIdx);
      const float* invPtr = reinterpret_cast<const float*>(wTrPack + (size_t)stgIdx * TR_STG_BYTES + 8192u);
#else
      pf8_cpWait<1>();
      __syncthreads();
      if (stgIdx + 2 < totalStgs) issueNextTr(2);
      const uint32_t base = sb + RING_OFF;
      const float* invPtr = reinterpret_cast<const float*>(smem + RING_OFF + 8192u);
#endif
      const int bR = (lane & 7) + ((lane >> 4) << 3), bC = (lane >> 3) & 1;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const uint32_t rOff = base + (uint32_t)(nt * 16 * 128);
        int ha[4], hb[4];
        uint32_t f0[4], f1[4];
        pf8_ldsm4(f0, rOff + (uint32_t)pf8_sw128b(bR, bC));
        pf8_ldsm4(f1, rOff + (uint32_t)pf8_sw128b(bR, 2 + bC));
        pf8_mmaS8_0(ha, xa[0], f0[0], f0[1]);
        pf8_mmaS8_0(hb, xa[0], f0[2], f0[3]);
        pf8_ldsm4(f0, rOff + (uint32_t)pf8_sw128b(bR, 4 + bC));
        pf8_mmaS8(ha, xa[1], f1[0], f1[1]);
        pf8_mmaS8(hb, xa[1], f1[2], f1[3]);
        pf8_ldsm4(f1, rOff + (uint32_t)pf8_sw128b(bR, 6 + bC));
        pf8_mmaS8(ha, xa[2], f0[0], f0[1]);
        pf8_mmaS8(hb, xa[2], f0[2], f0[3]);
        pf8_mmaS8(ha, xa[3], f1[0], f1[1]);
        pf8_mmaS8(hb, xa[3], f1[2], f1[3]);
#if LF_GT_2ST_ACTIVE
        const float2 sa = __ldg(reinterpret_cast<const float2*>(invPtr + nt * 16 + tig * 2));
        const float2 sb_ = __ldg(reinterpret_cast<const float2*>(invPtr + nt * 16 + 8 + tig * 2));
#else
        const float2 sa = *reinterpret_cast<const float2*>(invPtr + nt * 16 + tig * 2);
        const float2 sb_ = *reinterpret_cast<const float2*>(invPtr + nt * 16 + 8 + tig * 2);
#endif
#if LF_PAIRFUSE80_I8_TRANS_V2
        const float a0 = pf8_siluHalf(pf8_i2f(ha[0]) * (xInv[0] * sa.x)) * (pf8_i2f(hb[0]) * sb_.x);
        const float a1 = pf8_siluHalf(pf8_i2f(ha[1]) * (xInv[0] * sa.y)) * (pf8_i2f(hb[1]) * sb_.y);
        const float b0 = pf8_siluHalf(pf8_i2f(ha[2]) * (xInv[1] * sa.x)) * (pf8_i2f(hb[2]) * sb_.x);
        const float b1 = pf8_siluHalf(pf8_i2f(ha[3]) * (xInv[1] * sa.y)) * (pf8_i2f(hb[3]) * sb_.y);
#else
        const float a0 = pf8_siluHalf(pf8_i2f(ha[0]) * (xInv[0] * sa.x)) * (pf8_i2f(hb[0]) * (xInv[0] * sb_.x));
        const float a1 = pf8_siluHalf(pf8_i2f(ha[1]) * (xInv[0] * sa.y)) * (pf8_i2f(hb[1]) * (xInv[0] * sb_.y));
        const float b0 = pf8_siluHalf(pf8_i2f(ha[2]) * (xInv[1] * sa.x)) * (pf8_i2f(hb[2]) * (xInv[1] * sb_.x));
        const float b1 = pf8_siluHalf(pf8_i2f(ha[3]) * (xInv[1] * sa.y)) * (pf8_i2f(hb[3]) * (xInv[1] * sb_.y));
#endif
        h0A[nt] = pf8_packBf2(a0, a1);
        h0B[nt] = pf8_packBf2(b0, b1);
        uMaxH0 = max(uMaxH0, max(pf8_absBits(a0), pf8_absBits(a1)));
        uMaxH1 = max(uMaxH1, max(pf8_absBits(b0), pf8_absBits(b1)));
        asm volatile("" : "+r"(h0A[nt]), "+r"(h0B[nt]), "+r"(uMaxH0), "+r"(uMaxH1));
      }
    }

    // sub = 1
    {
      const int stgIdx = mc * 3 + 1;
#if LF_GT_2ST_ACTIVE
      const uint32_t base = acquireStage(stgIdx);
      const float* invPtr = reinterpret_cast<const float*>(wTrPack + (size_t)stgIdx * TR_STG_BYTES + 8192u);
#else
      pf8_cpWait<1>();
      __syncthreads();
      if (stgIdx + 2 < totalStgs) issueNextTr(0);
      const uint32_t base = sb + RING_OFF + TR_STG_BYTES;
      const float* invPtr = reinterpret_cast<const float*>(smem + RING_OFF + TR_STG_BYTES + 8192u);
#endif
      const int bR = (lane & 7) + ((lane >> 4) << 3), bC = (lane >> 3) & 1;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const uint32_t rOff = base + (uint32_t)(nt * 16 * 128);
        int ha[4], hb[4];
        uint32_t f0[4], f1[4];
        pf8_ldsm4(f0, rOff + (uint32_t)pf8_sw128b(bR, bC));
        pf8_ldsm4(f1, rOff + (uint32_t)pf8_sw128b(bR, 2 + bC));
        pf8_mmaS8_0(ha, xa[0], f0[0], f0[1]);
        pf8_mmaS8_0(hb, xa[0], f0[2], f0[3]);
        pf8_ldsm4(f0, rOff + (uint32_t)pf8_sw128b(bR, 4 + bC));
        pf8_mmaS8(ha, xa[1], f1[0], f1[1]);
        pf8_mmaS8(hb, xa[1], f1[2], f1[3]);
        pf8_ldsm4(f1, rOff + (uint32_t)pf8_sw128b(bR, 6 + bC));
        pf8_mmaS8(ha, xa[2], f0[0], f0[1]);
        pf8_mmaS8(hb, xa[2], f0[2], f0[3]);
        pf8_mmaS8(ha, xa[3], f1[0], f1[1]);
        pf8_mmaS8(hb, xa[3], f1[2], f1[3]);
#if LF_GT_2ST_ACTIVE
        const float2 sa = __ldg(reinterpret_cast<const float2*>(invPtr + nt * 16 + tig * 2));
        const float2 sb_ = __ldg(reinterpret_cast<const float2*>(invPtr + nt * 16 + 8 + tig * 2));
#else
        const float2 sa = *reinterpret_cast<const float2*>(invPtr + nt * 16 + tig * 2);
        const float2 sb_ = *reinterpret_cast<const float2*>(invPtr + nt * 16 + 8 + tig * 2);
#endif
#if LF_PAIRFUSE80_I8_TRANS_V2
        const float a0 = pf8_siluHalf(pf8_i2f(ha[0]) * (xInv[0] * sa.x)) * (pf8_i2f(hb[0]) * sb_.x);
        const float a1 = pf8_siluHalf(pf8_i2f(ha[1]) * (xInv[0] * sa.y)) * (pf8_i2f(hb[1]) * sb_.y);
        const float b0 = pf8_siluHalf(pf8_i2f(ha[2]) * (xInv[1] * sa.x)) * (pf8_i2f(hb[2]) * sb_.x);
        const float b1 = pf8_siluHalf(pf8_i2f(ha[3]) * (xInv[1] * sa.y)) * (pf8_i2f(hb[3]) * sb_.y);
#else
        const float a0 = pf8_siluHalf(pf8_i2f(ha[0]) * (xInv[0] * sa.x)) * (pf8_i2f(hb[0]) * (xInv[0] * sb_.x));
        const float a1 = pf8_siluHalf(pf8_i2f(ha[1]) * (xInv[0] * sa.y)) * (pf8_i2f(hb[1]) * (xInv[0] * sb_.y));
        const float b0 = pf8_siluHalf(pf8_i2f(ha[2]) * (xInv[1] * sa.x)) * (pf8_i2f(hb[2]) * (xInv[1] * sb_.x));
        const float b1 = pf8_siluHalf(pf8_i2f(ha[3]) * (xInv[1] * sa.y)) * (pf8_i2f(hb[3]) * (xInv[1] * sb_.y));
#endif
        h1A[nt] = pf8_packBf2(a0, a1);
        h1B[nt] = pf8_packBf2(b0, b1);
        uMaxH0 = max(uMaxH0, max(pf8_absBits(a0), pf8_absBits(a1)));
        uMaxH1 = max(uMaxH1, max(pf8_absBits(b0), pf8_absBits(b1)));
        asm volatile("" : "+r"(h1A[nt]), "+r"(h1B[nt]), "+r"(uMaxH0), "+r"(uMaxH1));
      }
    }

    // Dynamic per-row-per-64 quantization of h (separating zero from non-finite!)
    uMaxH0 = pf8_quadMaxBits(uMaxH0);
    uMaxH1 = pf8_quadMaxBits(uMaxH1);
    const float mxH0 = __uint_as_float(uMaxH0), mxH1 = __uint_as_float(uMaxH1);
    const bool okH0 = (uMaxH0 > 0x0d800000u && uMaxH0 < 0x7f800000u);
    const bool okH1 = (uMaxH1 > 0x0d800000u && uMaxH1 < 0x7f800000u);
    const float qsH0 = okH0 ? (126.999f * pf8_rcp(mxH0)) : 0.f;
    const float qsH1 = okH1 ? (126.999f * pf8_rcp(mxH1)) : 0.f;
#if LF_PAIRFUSE80_I8_TRANS_V2
    const float invH0 = (uMaxH0 >= 0x7f800000u) ? __int_as_float(0x7fc00000) : (okH0 ? (mxH0 * (1.f / 126.999f)) * xInv[0] : 0.f);
    const float invH1 = (uMaxH1 >= 0x7f800000u) ? __int_as_float(0x7fc00000) : (okH1 ? (mxH1 * (1.f / 126.999f)) * xInv[1] : 0.f);
#else
    const float invH0 = (uMaxH0 >= 0x7f800000u) ? __int_as_float(0x7fc00000) : (okH0 ? mxH0 * (1.f / 126.999f) : 0.f);
    const float invH1 = (uMaxH1 >= 0x7f800000u) ? __int_as_float(0x7fc00000) : (okH1 ? mxH1 * (1.f / 126.999f) : 0.f);
#endif

    const float2 f00 = pf8_bf2f(h0A[0]), f01 = pf8_bf2f(h0A[1]), f02 = pf8_bf2f(h0A[2]), f03 = pf8_bf2f(h0A[3]);
    const float2 g00 = pf8_bf2f(h0B[0]), g01 = pf8_bf2f(h0B[1]), g02 = pf8_bf2f(h0B[2]), g03 = pf8_bf2f(h0B[3]);
    const float2 f10 = pf8_bf2f(h1A[0]), f11 = pf8_bf2f(h1A[1]), f12 = pf8_bf2f(h1A[2]), f13 = pf8_bf2f(h1A[3]);
    const float2 g10 = pf8_bf2f(h1B[0]), g11 = pf8_bf2f(h1B[1]), g12 = pf8_bf2f(h1B[2]), g13 = pf8_bf2f(h1B[3]);
    uint32_t hh[2][4];
    hh[0][0] = okH0 ? pf8_packS8x4(f00.x, f00.y, f01.x, f01.y, qsH0) : 0u;
    hh[0][1] = okH1 ? pf8_packS8x4(g00.x, g00.y, g01.x, g01.y, qsH1) : 0u;
    hh[0][2] = okH0 ? pf8_packS8x4(f02.x, f02.y, f03.x, f03.y, qsH0) : 0u;
    hh[0][3] = okH1 ? pf8_packS8x4(g02.x, g02.y, g03.x, g03.y, qsH1) : 0u;
    hh[1][0] = okH0 ? pf8_packS8x4(f10.x, f10.y, f11.x, f11.y, qsH0) : 0u;
    hh[1][1] = okH1 ? pf8_packS8x4(g10.x, g10.y, g11.x, g11.y, qsH1) : 0u;
    hh[1][2] = okH0 ? pf8_packS8x4(f12.x, f12.y, f13.x, f13.y, qsH0) : 0u;
    hh[1][3] = okH1 ? pf8_packS8x4(g12.x, g12.y, g13.x, g13.y, qsH1) : 0u;

    // w2
    {
      const int stgIdx = mc * 3 + 2;
#if LF_GT_2ST_ACTIVE
      const uint32_t base = acquireStage(stgIdx);
#else
      if (stgIdx + 1 < totalStgs) pf8_cpWait<1>(); else pf8_cpWait<0>();
      __syncthreads();
      if (stgIdx + 2 < totalStgs) issueNextTr(1);
      const uint32_t base = sb + RING_OFF + 2u * TR_STG_BYTES;
#endif
      const int bR = (lane & 7) + ((lane >> 4) << 3), bC = (lane >> 3) & 1;
      const uint32_t w2Sw0 = (uint32_t)pf8_sw64b(bR, bC);
      const uint32_t w2Sw1 = (uint32_t)pf8_sw64b(bR, 2 + bC);
      uint32_t f0[4], f1[4];
      pf8_ldsm4(f0, base + w2Sw0);
#pragma unroll
      for (int et = 0; et < 16; et += 2) {
        const uint32_t rOff = (uint32_t)(et * 8 * 64);
        pf8_ldsm4(f1, base + rOff + w2Sw1);
        int d0[4], d1[4];
        pf8_mmaS8_0(d0, hh[0], f0[0], f0[1]);
        pf8_mmaS8_0(d1, hh[0], f0[2], f0[3]);
        if (et + 2 < 16) pf8_ldsm4(f0, base + (uint32_t)((et + 2) * 8 * 64) + w2Sw0);
        pf8_mmaS8(d0, hh[1], f1[0], f1[1]);
        pf8_mmaS8(d1, hh[1], f1[2], f1[3]);
        acc[et][0]     = fmaf(pf8_i2f(d0[0]), invH0, acc[et][0]);
        acc[et][1]     = fmaf(pf8_i2f(d0[1]), invH0, acc[et][1]);
        acc[et][2]     = fmaf(pf8_i2f(d0[2]), invH1, acc[et][2]);
        acc[et][3]     = fmaf(pf8_i2f(d0[3]), invH1, acc[et][3]);
        acc[et + 1][0] = fmaf(pf8_i2f(d1[0]), invH0, acc[et + 1][0]);
        acc[et + 1][1] = fmaf(pf8_i2f(d1[1]), invH0, acc[et + 1][1]);
        acc[et + 1][2] = fmaf(pf8_i2f(d1[2]), invH1, acc[et + 1][2]);
        acc[et + 1][3] = fmaf(pf8_i2f(d1[3]), invH1, acc[et + 1][3]);
        asm volatile("" : "+f"(acc[et][0]), "+f"(acc[et][1]), "+f"(acc[et][2]), "+f"(acc[et][3]));
      }
    }
  }

  // Epilogue: recompute pIdx/live via fresh %tid.x (prevents predicate CSE -> 0 B spills, STL=0, LDL=0!)
  int eTid;
  asm volatile("mov.u32 %0, %%tid.x;" : "=r"(eTid));
  const int eWarp = eTid >> 5, eLane = eTid & 31, eG = eLane >> 2, eTig = eLane & 3;
  size_t eg0, eg1, epIdx[2];
  bool eLive[2];
  eLive[0] = idxOf(eWarp * 16 + eG, eg0, epIdx[0]);
  eLive[1] = idxOf(eWarp * 16 + eG + 8, eg1, epIdx[1]);

  constexpr int LDH = 24; // 16 + 8 pad: 128 * 24 * 2 = 6,144 B in [16384..22528) (reuses dead ring!)
  half* Hs = reinterpret_cast<half*>(smem + 16384);
  if constexpr (NH > 0) {
    __syncthreads();
    for (int t = eTid; t < C * (NH / 8); t += 128)
      pf8_cp16(pf8_sm(Hs + (t / (NH / 8)) * LDH + (t % (NH / 8)) * 8), Wh + (size_t)t * 8, true);
    pf8_cpCommit();
  }

#if LF_GT_2ST_ACTIVE
  const float* invW2 = reinterpret_cast<const float*>(wTrPack + (size_t)(I >> 6) * 3u * TR_STG_BYTES);
#else
  const float* invW2 = reinterpret_cast<const float*>(smem + INVW2_OFF);
#endif
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
    const int cBase = nC * 32 + eTig * 8;
#if LF_GT_2ST_ACTIVE
    const float4 ws0 = __ldg(reinterpret_cast<const float4*>(invW2 + cBase));
    const float4 ws1 = __ldg(reinterpret_cast<const float4*>(invW2 + cBase + 4));
#else
    const float4 ws0 = *reinterpret_cast<const float4*>(invW2 + cBase);
    const float4 ws1 = *reinterpret_cast<const float4*>(invW2 + cBase + 4);
#endif
#undef LF_GT_2ST_ACTIVE
    const float ws[8] = { ws0.x, ws0.y, ws0.z, ws0.w, ws1.x, ws1.y, ws1.z, ws1.w };
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int sr = eWarp * 16 + eG + 8 * h;
      if (!eLive[h]) {
        if constexpr (NH > 0)
          *reinterpret_cast<uint4*>(Zmid + pf8_sw128(sr, cBase)) = make_uint4(0u, 0u, 0u, 0u);
        continue;
      }
      const uint4 zm = *reinterpret_cast<const uint4*>(Zmid + pf8_sw128(sr, cBase));
      const uint32_t zs[4] = { zm.x, zm.y, zm.z, zm.w };
      uint32_t o[4];
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const float2 z = pf8_bf2f(zs[s]);
        o[s] = pf8_packBf2(fmaf(acc[nC * 4 + s][2 * h],     ws[2 * s],     z.x),
                           fmaf(acc[nC * 4 + s][2 * h + 1], ws[2 * s + 1], z.y));
      }
      *reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(pair) + epIdx[h] * C + cBase) = make_uint4(o[0], o[1], o[2], o[3]);
      if constexpr (NH > 0)
        *reinterpret_cast<uint4*>(Zmid + pf8_sw128(sr, cBase)) = make_uint4(o[0], o[1], o[2], o[3]);
    }
  }

  // Optional #549 TRANS_HEADS epilogue: bit-exact lnHeadsK<128, 16> off the written pair rows in Zmid!
  if constexpr (NH > 0) {
    uint32_t zOut[2][4][4];
#pragma unroll
    for (int nC = 0; nC < 4; ++nC) {
      const int cBase = nC * 32 + eTig * 8;
      const uint4 z0 = *reinterpret_cast<const uint4*>(Zmid + pf8_sw128(eWarp * 16 + eG, cBase));
      const uint4 z1 = *reinterpret_cast<const uint4*>(Zmid + pf8_sw128(eWarp * 16 + eG + 8, cBase));
      zOut[0][nC][0] = z0.x; zOut[0][nC][1] = z0.y; zOut[0][nC][2] = z0.z; zOut[0][nC][3] = z0.w;
      zOut[1][nC][0] = z1.x; zOut[1][nC][1] = z1.y; zOut[1][nC][2] = z1.z; zOut[1][nC][3] = z1.w;
    }
    auto lnStats = [&](int h, float& meanOut, float& invOut) {
      if constexpr (LN_VEC16 && 4 >= LN_VEC_MIN_K) {
        auto reduceVec4 = [&](const float (&a)[4], const float (&b)[4]) {
          float sa = (a[0] + a[2]) + (a[1] + a[3]);
          float sb_ = (b[0] + b[2]) + (b[1] + b[3]);
          sa += __shfl_xor_sync(~0u, sa, 2); sb_ += __shfl_xor_sync(~0u, sb_, 2);
          sa += __shfl_xor_sync(~0u, sa, 1); sb_ += __shfl_xor_sync(~0u, sb_, 1);
          return sa + sb_;
        };
        float sa[4], sb_[4];
#pragma unroll
        for (int nC = 0; nC < 4; ++nC) {
          const float2 f0 = pf8_bf2f(zOut[h][nC][0]), f1 = pf8_bf2f(zOut[h][nC][1]);
          const float2 f2 = pf8_bf2f(zOut[h][nC][2]), f3 = pf8_bf2f(zOut[h][nC][3]);
          sa[nC]  = ((f0.x + f0.y) + f1.x) + f1.y;
          sb_[nC] = ((f2.x + f2.y) + f3.x) + f3.y;
        }
        const float mn = reduceVec4(sa, sb_) / 128.f;
        float qa[4], qb_[4];
#pragma unroll
        for (int nC = 0; nC < 4; ++nC) {
          const float2 f0 = pf8_bf2f(zOut[h][nC][0]), f1 = pf8_bf2f(zOut[h][nC][1]);
          const float2 f2 = pf8_bf2f(zOut[h][nC][2]), f3 = pf8_bf2f(zOut[h][nC][3]);
          const float d0 = f0.x - mn, d1 = f0.y - mn, d2 = f1.x - mn, d3 = f1.y - mn;
          const float d4 = f2.x - mn, d5 = f2.y - mn, d6 = f3.x - mn, d7 = f3.y - mn;
          qa[nC]  = fmaf(d3, d3, fmaf(d2, d2, fmaf(d1, d1, d0 * d0)));
          qb_[nC] = fmaf(d7, d7, fmaf(d6, d6, fmaf(d5, d5, d4 * d4)));
        }
        meanOut = mn;
        invOut = rsqrtf(reduceVec4(qa, qb_) / 128.f + 1e-5f);
      } else {
        auto reduceScalar = [&](float (&u)[8]) {
#pragma unroll
          for (int k = 0; k < 8; ++k) u[k] += __shfl_xor_sync(~0u, u[k], 2);
#pragma unroll
          for (int k = 0; k < 8; ++k) u[k] += __shfl_xor_sync(~0u, u[k], 1);
          float v[4] = { u[0] + u[4], u[1] + u[5], u[2] + u[6], u[3] + u[7] };
          return (v[0] + v[2]) + (v[1] + v[3]);
        };
        float su[8] = {};
#pragma unroll
        for (int nC = 0; nC < 4; ++nC) {
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            const float2 f = pf8_bf2f(zOut[h][nC][s]);
            su[2 * s] += f.x; su[2 * s + 1] += f.y;
          }
        }
        const float mn = reduceScalar(su) / 128.f;
        float qu[8] = {};
#pragma unroll
        for (int nC = 0; nC < 4; ++nC) {
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            const float2 f = pf8_bf2f(zOut[h][nC][s]);
            const float dx = f.x - mn, dy = f.y - mn;
            qu[2 * s] += dx * dx; qu[2 * s + 1] += dy * dy;
          }
        }
        meanOut = mn;
        invOut = rsqrtf(reduceScalar(qu) / 128.f + 1e-5f);
      }
    };
    float mean0, inv0, mean1, inv1;
    lnStats(0, mean0, inv0);
    lnStats(1, mean1, inv1);
    uint32_t xh[8][4];
#pragma unroll
    for (int nC = 0; nC < 4; ++nC) {
      uint32_t hA[4], hB[4];
      const int cBase = nC * 32 + eTig * 8;
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const float2 sc2 = __ldg(reinterpret_cast<const float2*>(hScale + cBase + 2 * s));
        const float2 of2 = __ldg(reinterpret_cast<const float2*>(hOffset + cBase + 2 * s));
        const float2 v0 = pf8_bf2f(zOut[0][nC][s]);
        const float2 v1 = pf8_bf2f(zOut[1][nC][s]);
        hA[s] = eLive[0] ? pf8_packH2((v0.x - mean0) * inv0 * sc2.x + of2.x, (v0.y - mean0) * inv0 * sc2.y + of2.y) : 0u;
        hB[s] = eLive[1] ? pf8_packH2((v1.x - mean1) * inv1 * sc2.x + of2.x, (v1.y - mean1) * inv1 * sc2.y + of2.y) : 0u;
      }
      pf8_q4Transpose(hA, eLane); pf8_q4Transpose(hB, eLane);
      xh[2 * nC][0] = hA[0];     xh[2 * nC][1] = hB[0];     xh[2 * nC][2] = hA[1];     xh[2 * nC][3] = hB[1];
      xh[2 * nC + 1][0] = hA[2]; xh[2 * nC + 1][1] = hB[2]; xh[2 * nC + 1][2] = hA[3]; xh[2 * nC + 1][3] = hB[3];
    }
    pf8_cpWait<0>();
    __syncthreads(); // Hs landed, Zmid [0..16 KB) is free for Os
    const int kl = ((eLane >> 3) & 1) * 8 + (eLane & 7), cl = (eLane >> 4) * 8;
    float ho[2][4] = {};
    uint32_t fh[2][4];
    pf8_ldsm4t(fh[0], pf8_sm(Hs + kl * LDH + cl));
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < 8) pf8_ldsm4t(fh[cur ^ 1], pf8_sm(Hs + ((ks + 1) * 16 + kl) * LDH + cl));
      pf8_mmaF16(ho[0], xh[ks], fh[cur][0], fh[cur][1]);
      pf8_mmaF16(ho[1], xh[ks], fh[cur][2], fh[cur][3]);
    }
    float* Os = reinterpret_cast<float*>(smem); // [16 heads][8 j_loc][9 rl_loc] = 4,608 B
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int h0 = nt * 8 + eTig * 2;
      Os[(h0 * 8 + eG) * 9 + eWarp * 2]           = ho[nt][0];
      Os[((h0 + 1) * 8 + eG) * 9 + eWarp * 2]     = ho[nt][1];
      Os[(h0 * 8 + eG) * 9 + eWarp * 2 + 1]       = ho[nt][2];
      Os[((h0 + 1) * 8 + eG) * 9 + eWarp * 2 + 1] = ho[nt][3];
    }
    __syncthreads();
    const size_t totalRows = (size_t)nu * nu;
    const int rl_loc = eTid & 7;
    const size_t rl = (size_t)blockIdx.y * 8 + (unsigned)rl_loc;
    if (rl < rowsChunk) {
      const size_t iGlob = r0Chunk + rl;
#pragma unroll
      for (int it = 0; it < 8; ++it) {
        const int idx = it * 16 + (eTid >> 3);
        const int hd = idx >> 3, j_loc = idx & 7;
        const unsigned jGlob = blockIdx.x * 8u + (unsigned)j_loc;
        if (jGlob < nu)
          hOut[(size_t)hd * totalRows + (size_t)jGlob * nu + iGlob] = Os[(hd * 8 + j_loc) * 9 + rl_loc];
      }
    }
  }
#else
  (void)gathered; (void)wOutPack; (void)ob; (void)pair;
  (void)lnScale; (void)lnOffset; (void)wTrPack; (void)W1Raw; (void)W2Raw;
  (void)n; (void)r0Chunk; (void)rowsChunk; (void)I;
  (void)hScale; (void)hOffset; (void)Wh; (void)hOut;
  __trap();
#endif
}
#else
;
#endif

// -----------------------------------------------------------------------------
// Kernel 4b: goutTrans80I8M128K<NH> — Opt-in M=128 (16x8 2D Tile) GridCol Out +
//   PairTransition (SwiGLU) [+ optional NH=16 #549 TRANS_HEADS epilogue], C=128.
//   256t (8w), 45.25 KB SMEM (<= 48 KB -> 2 CTAs/SM = 16 warps/SM on sm_80 & sm_86),
//   The Ampere path uses pf8_rcpFast. On Ada, match the M=64 quantization
//   at all three boundaries and keep its activation and fallback choices.
//   The M=128 scheduling, shared accumulator and weight layout are unchanged.
// -----------------------------------------------------------------------------
template <int NH = 0>
__global__ void __launch_bounds__(256, 2)
goutTrans80I8M128K(const half* __restrict__ gathered, const uint8_t* __restrict__ wOutPack, const float* __restrict__ ob,
                   float* __restrict__ pair,
                   const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
                   const uint8_t* __restrict__ wTrPack, const half* __restrict__ W1Raw, const half* __restrict__ W2Raw,
                   int n, size_t r0Chunk, size_t rowsChunk, int I,
                   const float* __restrict__ hScale = nullptr, const float* __restrict__ hOffset = nullptr,
                   const half* __restrict__ Wh = nullptr, float* __restrict__ hOut = nullptr)
#if LF_OWN(4)
{
#if defined(__CUDA_ARCH__) && ((__CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890) || (LF_PAIRFUSE80_I8_SM89 && LF_PAIRFUSE80_I8_TRANS_M128_SM89 && __CUDA_ARCH__ == 890))
  static_assert(NH == 0 || NH == 16, "goutTrans80I8M128K supports NH=0 or NH=16");
  constexpr bool match64 = __CUDA_ARCH__ == 890;
  constexpr float qMax = match64 ? 126.999f : 126.99f;
  auto quantScale = [&](float mx) {
    if constexpr (match64) return qMax * pf8_rcp(mx);
    else return qMax * pf8_rcpFast(mx);
  };
  constexpr int C = 128;
  constexpr uint32_t ST_OUT    = 8192u;
  constexpr uint32_t RING_OFF  = 0u;
  constexpr uint32_t INVW2_OFF = 3u * TR_STG_BYTES;       // 25,344 B
  constexpr uint32_t H_OFF     = INVW2_OFF + 512u;        // 25,856 B (+16,384 B = 42,240 B)
  constexpr uint32_t ACC_OFF   = H_OFF + 16384u;          // 42,240 B (+4,096 B = 46,336 B = 45.25 KB)
  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t sb = pf8_sm(smem);
  const int tid = (int)threadIdx.x;
  const unsigned nu = (unsigned)n;

  auto idxOf = [&](int r, size_t& gIdx, size_t& pIdx) -> bool {
    const size_t rl = (size_t)blockIdx.y * 16 + (unsigned)(r >> 3);
    const unsigned j = blockIdx.x * 8u + (unsigned)(r & 7);
    if (rl >= rowsChunk || j >= nu) { gIdx = 0; pIdx = 0; return false; }
    gIdx = rl * nu + j;
    pIdx = (size_t)j * nu + (r0Chunk + rl);
    return true;
  };
  auto issueOut = [&](int hh) {
    const uint32_t dst = sb + RING_OFF + (uint32_t)hh * ST_OUT;
    const uint8_t* src = wOutPack + (size_t)hh * ST_OUT;
    const uint32_t off = (uint32_t)tid * 16u;
    pf8_cp16(dst + off, src + off, true);
    pf8_cp16(dst + 4096u + off, src + 4096u + off, true);
    pf8_cpCommit();
  };

  issueOut(0);
  issueOut(1);
  if (tid < 32) {
    pf8_cp16(sb + INVW2_OFF + (uint32_t)tid * 16u,
             wTrPack + (size_t)(I >> 6) * 3u * TR_STG_BYTES + (size_t)tid * 16u, true);
  }
  pf8_cpCommit();

  uint32_t xa[4][4];
  float xInv[2];
  {
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      size_t gi, pi;
      const bool lv = idxOf(warp * 16 + g + 8 * h, gi, pi);
      uint4 gv[4];
      uint32_t uM = 0u;
      if (lv) {
        const half* gp = gathered + gi * C + tig * 8;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          gv[ks] = *reinterpret_cast<const uint4*>(gp + ks * 32);
          const uint32_t w[4] = { gv[ks].x, gv[ks].y, gv[ks].z, gv[ks].w };
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            const float2 f = __half22float2(*reinterpret_cast<const half2*>(&w[s]));
            uM = max(uM, max(pf8_absBits(f.x), pf8_absBits(f.y)));
          }
        }
      } else {
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) gv[ks] = make_uint4(0, 0, 0, 0);
      }
      uM = pf8_quadMaxBits(uM);
      const float mx = __uint_as_float(uM);
      const bool ok = lv && (uM > 0x0d800000u && uM < 0x7f800000u);
      const float qs = ok ? quantScale(mx) : 0.f;
      xInv[h] = !lv ? 0.f : (uM >= 0x7f800000u ? __int_as_float(0x7fc00000) : (ok ? mx * (1.f / qMax) : 0.f));
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const float2 a0 = __half22float2(*reinterpret_cast<const half2*>(&gv[ks].x));
        const float2 a1 = __half22float2(*reinterpret_cast<const half2*>(&gv[ks].y));
        const float2 a2 = __half22float2(*reinterpret_cast<const half2*>(&gv[ks].z));
        const float2 a3 = __half22float2(*reinterpret_cast<const half2*>(&gv[ks].w));
        xa[ks][h]     = ok ? pf8_packS8x4(a0.x, a0.y, a1.x, a1.y, qs) : 0u;
        xa[ks][h + 2] = ok ? pf8_packS8x4(a2.x, a2.y, a3.x, a3.y, qs) : 0u;
      }
    }

    const float* wOutSc = reinterpret_cast<const float*>(wOutPack + 16384);
    const int bRowL = (lane & 7) + ((lane >> 4) << 3), bC16L = (lane >> 3) & 1;
    const uint32_t bSwL = (uint32_t)pf8_sw32(bRowL, bC16L);

    uint32_t zReg[2][16];
    float sumZ[2] = { 0.f, 0.f };

    pf8_cpWait<0>();
    __syncthreads();

#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const uint32_t wBase = sb + RING_OFF + (uint32_t)hh * ST_OUT + bSwL;
      int acc1[8][4];
      uint32_t f[4];
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
        for (int n2 = 0; n2 < 4; ++n2) {
          pf8_ldsm4(f, wBase + (uint32_t)(ks * 2048 + n2 * 512));
          if (ks == 0) {
            pf8_mmaS8_0(acc1[2 * n2],     xa[0], f[0], f[1]);
            pf8_mmaS8_0(acc1[2 * n2 + 1], xa[0], f[2], f[3]);
          } else {
            pf8_mmaS8(acc1[2 * n2],     xa[ks], f[0], f[1]);
            pf8_mmaS8(acc1[2 * n2 + 1], xa[ks], f[2], f[3]);
          }
        }
      }
#pragma unroll
      for (int h4 = 0; h4 < 2; ++h4) {
        const int cBase = hh * 64 + h4 * 32 + tig * 8;
        const float4 ws0 = __ldg(reinterpret_cast<const float4*>(wOutSc + cBase));
        const float4 ws1 = __ldg(reinterpret_cast<const float4*>(wOutSc + cBase + 4));
        const float ws[8] = { ws0.x, ws0.y, ws0.z, ws0.w, ws1.x, ws1.y, ws1.z, ws1.w };
        float obv[8] = {};
        if (ob) {
          const float4 b0 = __ldg(reinterpret_cast<const float4*>(ob + cBase));
          const float4 b1 = __ldg(reinterpret_cast<const float4*>(ob + cBase + 4));
          obv[0] = b0.x; obv[1] = b0.y; obv[2] = b0.z; obv[3] = b0.w;
          obv[4] = b1.x; obv[5] = b1.y; obv[6] = b1.z; obv[7] = b1.w;
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          size_t gi, pi;
          if (!idxOf(warp * 16 + g + 8 * h, gi, pi)) {
#pragma unroll
            for (int s = 0; s < 4; ++s) zReg[h][(hh * 2 + h4) * 4 + s] = 0u;
            continue;
          }
          const uint4 pw = *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(pair) + pi * C + cBase);
          const uint32_t ps[4] = { pw.x, pw.y, pw.z, pw.w };
          uint32_t o[4];
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            const float2 v = pf8_bf2f(ps[s]);
            const float ox = pf8_i2f(acc1[h4 * 4 + s][2 * h])     * (xInv[h] * ws[2 * s])     + obv[2 * s];
            const float oy = pf8_i2f(acc1[h4 * 4 + s][2 * h + 1]) * (xInv[h] * ws[2 * s + 1]) + obv[2 * s + 1];
            o[s] = pf8_packBf2(v.x + ox, v.y + oy);
            zReg[h][(hh * 2 + h4) * 4 + s] = o[s];
            const float2 zf = pf8_bf2f(o[s]);
            sumZ[h] += zf.x + zf.y;
          }
          *reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(pair) + pi * C + cBase) = make_uint4(o[0], o[1], o[2], o[3]);
        }
      }
    }
    __syncthreads();

    size_t g0, g1, p0, p1;
    const bool live[2] = {idxOf(warp * 16 + g, g0, p0), idxOf(warp * 16 + g + 8, g1, p1)};
    if constexpr (match64)
      pf8_lnQuantZNew(zReg, sumZ, live, lnScale, lnOffset, tig, xa, xInv);
    else
      pf8_lnQuantZNewFast(zReg, sumZ, (live[0] ? 1u : 0u) | (live[1] ? 2u : 0u), lnScale, lnOffset, tig, xa, xInv);
  }

  // One M=128 CTA covers two independent 8x8 tiles from the M=64 launch.
  // One exceptional row must not switch the other tile to floating-point fallback.
  unsigned fixedTiles = 0;
  const bool unsafeRow = !(xInv[0] < 1024.f) || !(xInv[1] < 1024.f);
  if (__syncthreads_or(unsafeRow)) {
    if constexpr (match64) {
      const int lo = __syncthreads_or(tid < 128 && unsafeRow);
      const int hi = __syncthreads_or(tid >= 128 && unsafeRow);
      fixedTiles = (lo ? 1u : 0u) | (hi ? 2u : 0u);
    } else fixedTiles = 3u;
    const bool fix = (fixedTiles & (1u << (tid >> 7))) != 0;
    __nv_bfloat16* Zmid = reinterpret_cast<__nv_bfloat16*>(smem);
    const int sWarp = tid >> 5, sLane = tid & 31, sG = sLane >> 2, sTig = sLane & 3;
    // A single tile uses the first 16 KiB. Leave the scales at INVW2_OFF intact.
    const int zWarp = fixedTiles == 3u ? sWarp : (sWarp & 3);
    size_t g0, g1, p0, p1;
    const bool l0 = idxOf(sWarp * 16 + sG, g0, p0);
    const bool l1 = idxOf(sWarp * 16 + sG + 8, g1, p1);
    if (fix) {
#pragma unroll
      for (int nC = 0; nC < 4; ++nC) {
        const int cBase = nC * 32 + sTig * 8;
        *reinterpret_cast<uint4*>(Zmid + pf8_sw128(zWarp * 16 + sG, cBase)) =
            l0 ? *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(pair) + p0 * C + cBase) : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(Zmid + pf8_sw128(zWarp * 16 + sG + 8, cBase)) =
            l1 ? *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(pair) + p1 * C + cBase) : make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();
    if (fix) {
      pf8_fixupTransWarp<NH>(Zmid, lnScale, lnOffset, W1Raw, W2Raw,
                             reinterpret_cast<__nv_bfloat16*>(pair), p0, p1, l0, l1, zWarp, sLane, I,
                             hScale, hOffset, Wh, hOut, n);
    }
    if (fixedTiles == 3u) return;
    // Both halves still load weights and participate in every CTA barrier.
    __syncthreads();
  }

  const int chunks = I >> 6;
  const uint8_t* wTrCur = wTrPack + (size_t)tid * 16u;
  auto issueNextTr = [&](int ringSlot) {
    const uint32_t dst = sb + RING_OFF + (uint32_t)ringSlot * TR_STG_BYTES + (uint32_t)tid * 16u;
    pf8_cp16(dst,         wTrCur,         true);
    pf8_cp16(dst + 4096u, wTrCur + 4096u, true);
    if (tid < 16) pf8_cp16(dst + 8192u, wTrCur + 8192u, true);
    pf8_cpCommit();
    wTrCur += TR_STG_BYTES;
  };
  issueNextTr(0);
  if (chunks * 3 > 1) issueNextTr(1);

  float4* accSm = reinterpret_cast<float4*>(smem + ACC_OFF);
  accSm[tid] = make_float4(0.f, 0.f, 0.f, 0.f);

  uint2* hSm = reinterpret_cast<uint2*>(smem + H_OFF);
  const int lane = tid & 31, tig = lane & 3;
  const int bR = (lane & 7) + ((lane >> 4) << 3), bC = (lane >> 3) & 1;
  const uint32_t sw0 = (uint32_t)pf8_sw128b(bR, bC);
  const uint32_t w2Sw0 = (uint32_t)pf8_sw64b(bR, bC);
  float acc[15][4] = {};

  for (int mc = 0; mc < chunks; ++mc) {
    uint32_t uMaxH0 = 0u, uMaxH1 = 0u;

    auto runSub = [&](int sub) {
      const int stgIdx = mc * 3 + sub;
      pf8_cpWait<1>();
      __syncthreads();
      if (stgIdx + 2 < chunks * 3) issueNextTr(sub == 0 ? 2 : 0);
      const uint32_t base = sb + RING_OFF + (uint32_t)sub * TR_STG_BYTES;
      const float* invPtr = reinterpret_cast<const float*>(smem + RING_OFF + (uint32_t)sub * TR_STG_BYTES + 8192u);
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const uint32_t rOff = base + (uint32_t)(nt * 16 * 128);
        int ha[4], hb[4];
        uint32_t f0[4], f1[4];
        pf8_ldsm4(f0, rOff + sw0);
        pf8_ldsm4(f1, rOff + (sw0 ^ 32u));
        pf8_mmaS8_0(ha, xa[0], f0[0], f0[1]);
        pf8_mmaS8_0(hb, xa[0], f0[2], f0[3]);
        pf8_ldsm4(f0, rOff + (sw0 ^ 64u));
        pf8_mmaS8(ha, xa[1], f1[0], f1[1]);
        pf8_mmaS8(hb, xa[1], f1[2], f1[3]);
        pf8_ldsm4(f1, rOff + (sw0 ^ 96u));
        pf8_mmaS8(ha, xa[2], f0[0], f0[1]);
        pf8_mmaS8(hb, xa[2], f0[2], f0[3]);
        pf8_mmaS8(ha, xa[3], f1[0], f1[1]);
        pf8_mmaS8(hb, xa[3], f1[2], f1[3]);
        const float2 sa = *reinterpret_cast<const float2*>(invPtr + nt * 16 + tig * 2);
        const float2 sb_ = *reinterpret_cast<const float2*>(invPtr + nt * 16 + 8 + tig * 2);
#if __CUDA_ARCH__ == 890
#if LF_PAIRFUSE80_I8_TRANS_V2
        const float a0 = pf8_siluHalf(pf8_i2f(ha[0]) * (xInv[0] * sa.x)) * (pf8_i2f(hb[0]) * sb_.x);
        const float a1 = pf8_siluHalf(pf8_i2f(ha[1]) * (xInv[0] * sa.y)) * (pf8_i2f(hb[1]) * sb_.y);
        const float b0 = pf8_siluHalf(pf8_i2f(ha[2]) * (xInv[1] * sa.x)) * (pf8_i2f(hb[2]) * sb_.x);
        const float b1 = pf8_siluHalf(pf8_i2f(ha[3]) * (xInv[1] * sa.y)) * (pf8_i2f(hb[3]) * sb_.y);
#else
        const float a0 = pf8_siluHalf(pf8_i2f(ha[0]) * (xInv[0] * sa.x)) * (pf8_i2f(hb[0]) * (xInv[0] * sb_.x));
        const float a1 = pf8_siluHalf(pf8_i2f(ha[1]) * (xInv[0] * sa.y)) * (pf8_i2f(hb[1]) * (xInv[0] * sb_.y));
        const float b0 = pf8_siluHalf(pf8_i2f(ha[2]) * (xInv[1] * sa.x)) * (pf8_i2f(hb[2]) * (xInv[1] * sb_.x));
        const float b1 = pf8_siluHalf(pf8_i2f(ha[3]) * (xInv[1] * sa.y)) * (pf8_i2f(hb[3]) * (xInv[1] * sb_.y));
#endif
#else
        const float nbX = -12582912.f * sb_.x, nbY = -12582912.f * sb_.y;
        const float a0 = pf8_siluHalf(pf8_i2f(ha[0]) * (xInv[0] * sa.x)) * fmaf(pf8_magicF(hb[0]), sb_.x, nbX);
        const float a1 = pf8_siluHalf(pf8_i2f(ha[1]) * (xInv[0] * sa.y)) * fmaf(pf8_magicF(hb[1]), sb_.y, nbY);
        const float b0 = pf8_siluHalf(pf8_i2f(ha[2]) * (xInv[1] * sa.x)) * fmaf(pf8_magicF(hb[2]), sb_.x, nbX);
        const float b1 = pf8_siluHalf(pf8_i2f(ha[3]) * (xInv[1] * sa.y)) * fmaf(pf8_magicF(hb[3]), sb_.y, nbY);
#endif
        hSm[(sub * 4 + nt) * 256 + tid] = make_uint2(pf8_packBf2(a0, a1), pf8_packBf2(b0, b1));
        uMaxH0 = max(uMaxH0, max(pf8_absBits(a0), pf8_absBits(a1)));
        uMaxH1 = max(uMaxH1, max(pf8_absBits(b0), pf8_absBits(b1)));
      }
    };

    runSub(0);
    runSub(1);

    uMaxH0 = pf8_quadMaxBits(uMaxH0);
    uMaxH1 = pf8_quadMaxBits(uMaxH1);
    const float mxH0 = __uint_as_float(uMaxH0), mxH1 = __uint_as_float(uMaxH1);
    const bool okH0 = (uMaxH0 > 0x0d800000u && uMaxH0 < 0x7f800000u);
    const bool okH1 = (uMaxH1 > 0x0d800000u && uMaxH1 < 0x7f800000u);
    const float qsH0 = okH0 ? quantScale(mxH0) : 0.f;
    const float qsH1 = okH1 ? quantScale(mxH1) : 0.f;
#if __CUDA_ARCH__ == 890 && !LF_PAIRFUSE80_I8_TRANS_V2
    const float invH0 = (uMaxH0 >= 0x7f800000u) ? __int_as_float(0x7fc00000) : (okH0 ? mxH0 * (1.f / qMax) : 0.f);
    const float invH1 = (uMaxH1 >= 0x7f800000u) ? __int_as_float(0x7fc00000) : (okH1 ? mxH1 * (1.f / qMax) : 0.f);
#else
    const float invH0 = (uMaxH0 >= 0x7f800000u) ? __int_as_float(0x7fc00000) : (okH0 ? (mxH0 * (1.f / qMax)) * xInv[0] : 0.f);
    const float invH1 = (uMaxH1 >= 0x7f800000u) ? __int_as_float(0x7fc00000) : (okH1 ? (mxH1 * (1.f / qMax)) * xInv[1] : 0.f);
#endif

    uint32_t hh[2][4];
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const uint2 p0 = hSm[(sub * 4 + 0) * 256 + tid];
      const uint2 p1 = hSm[(sub * 4 + 1) * 256 + tid];
      const uint2 p2 = hSm[(sub * 4 + 2) * 256 + tid];
      const uint2 p3 = hSm[(sub * 4 + 3) * 256 + tid];
      const float2 f0 = pf8_bf2f(p0.x), f1 = pf8_bf2f(p1.x), f2 = pf8_bf2f(p2.x), f3 = pf8_bf2f(p3.x);
      const float2 g0 = pf8_bf2f(p0.y), g1 = pf8_bf2f(p1.y), g2 = pf8_bf2f(p2.y), g3 = pf8_bf2f(p3.y);
      hh[sub][0] = okH0 ? pf8_packS8x4(f0.x, f0.y, f1.x, f1.y, qsH0) : 0u;
      hh[sub][1] = okH1 ? pf8_packS8x4(g0.x, g0.y, g1.x, g1.y, qsH1) : 0u;
      hh[sub][2] = okH0 ? pf8_packS8x4(f2.x, f2.y, f3.x, f3.y, qsH0) : 0u;
      hh[sub][3] = okH1 ? pf8_packS8x4(g2.x, g2.y, g3.x, g3.y, qsH1) : 0u;
    }

    {
      const int stgIdx = mc * 3 + 2;
      if (stgIdx + 1 < chunks * 3) pf8_cpWait<1>(); else pf8_cpWait<0>();
      __syncthreads();
      if (stgIdx + 2 < chunks * 3) issueNextTr(1);
      const uint32_t base = sb + RING_OFF + 2u * TR_STG_BYTES;
      uint32_t f0[4], f1[4];
      pf8_ldsm4(f0, base + w2Sw0);
#pragma unroll
      for (int et = 0; et < 14; et += 2) {
        const uint32_t rOff = (uint32_t)(et * 8 * 64);
        pf8_ldsm4(f1, base + rOff + (w2Sw0 ^ 32u));
        int d0[4], d1[4];
        pf8_mmaS8_0(d0, hh[0], f0[0], f0[1]);
        pf8_mmaS8_0(d1, hh[0], f0[2], f0[3]);
        pf8_ldsm4(f0, base + (uint32_t)((et + 2) * 8 * 64) + w2Sw0);
        pf8_mmaS8(d0, hh[1], f1[0], f1[1]);
        pf8_mmaS8(d1, hh[1], f1[2], f1[3]);
        acc[et][0]     = fmaf(pf8_i2f(d0[0]), invH0, acc[et][0]);
        acc[et][1]     = fmaf(pf8_i2f(d0[1]), invH0, acc[et][1]);
        acc[et][2]     = fmaf(pf8_i2f(d0[2]), invH1, acc[et][2]);
        acc[et][3]     = fmaf(pf8_i2f(d0[3]), invH1, acc[et][3]);
        acc[et + 1][0] = fmaf(pf8_i2f(d1[0]), invH0, acc[et + 1][0]);
        acc[et + 1][1] = fmaf(pf8_i2f(d1[1]), invH0, acc[et + 1][1]);
        acc[et + 1][2] = fmaf(pf8_i2f(d1[2]), invH1, acc[et + 1][2]);
        acc[et + 1][3] = fmaf(pf8_i2f(d1[3]), invH1, acc[et + 1][3]);
      }
      {
        const uint32_t rOff = (uint32_t)(14 * 8 * 64);
        pf8_ldsm4(f1, base + rOff + (w2Sw0 ^ 32u));
        int d0[4], d1[4];
        pf8_mmaS8_0(d0, hh[0], f0[0], f0[1]);
        pf8_mmaS8_0(d1, hh[0], f0[2], f0[3]);
        pf8_mmaS8(d0, hh[1], f1[0], f1[1]);
        pf8_mmaS8(d1, hh[1], f1[2], f1[3]);
        acc[14][0] = fmaf(pf8_i2f(d0[0]), invH0, acc[14][0]);
        acc[14][1] = fmaf(pf8_i2f(d0[1]), invH0, acc[14][1]);
        acc[14][2] = fmaf(pf8_i2f(d0[2]), invH1, acc[14][2]);
        acc[14][3] = fmaf(pf8_i2f(d0[3]), invH1, acc[14][3]);
        float4 a15 = accSm[tid];
        a15.x = fmaf(pf8_i2f(d1[0]), invH0, a15.x); a15.y = fmaf(pf8_i2f(d1[1]), invH0, a15.y);
        a15.z = fmaf(pf8_i2f(d1[2]), invH1, a15.z); a15.w = fmaf(pf8_i2f(d1[3]), invH1, a15.w);
        accSm[tid] = a15;
      }
    }
  }

  int eTid;
  asm volatile("mov.u32 %0, %%tid.x;" : "=r"(eTid));
  const int eWarp = eTid >> 5, eLane = eTid & 31, eG = eLane >> 2, eTig = eLane & 3;
  size_t eg0, eg1, epIdx[2];
  bool eLive[2];
  const bool writePair = (fixedTiles & (1u << (eTid >> 7))) == 0;
  eLive[0] = writePair && idxOf(eWarp * 16 + eG, eg0, epIdx[0]);
  eLive[1] = writePair && idxOf(eWarp * 16 + eG + 8, eg1, epIdx[1]);

  constexpr int LDH = 24;
  half* Hs = reinterpret_cast<half*>(smem + 16384u);
  if constexpr (NH > 0) {
    __syncthreads();
    const int k = eTid >> 1, c8 = (eTid & 1) * 8;
    pf8_cp16(pf8_sm(Hs + k * LDH + c8), Wh + (size_t)k * NH + c8, true);
    pf8_cpCommit();
  }

  const float* invW2 = reinterpret_cast<const float*>(smem + INVW2_OFF);
  const float4 a15 = accSm[eTid];
  uint32_t zOut[2][4][4];
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
    const int cBase = nC * 32 + eTig * 8;
    const float4 ws0 = *reinterpret_cast<const float4*>(invW2 + cBase);
    const float4 ws1 = *reinterpret_cast<const float4*>(invW2 + cBase + 4);
    const float ws[8] = { ws0.x, ws0.y, ws0.z, ws0.w, ws1.x, ws1.y, ws1.z, ws1.w };
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      if (!eLive[h]) {
        if constexpr (NH > 0) {
#pragma unroll
          for (int s = 0; s < 4; ++s) zOut[h][nC][s] = 0u;
        }
        continue;
      }
      const uint4 zm = *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(pair) + epIdx[h] * C + cBase);
      const uint32_t zs[4] = { zm.x, zm.y, zm.z, zm.w };
      uint32_t o[4];
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const float2 z = pf8_bf2f(zs[s]);
        const int idx = nC * 4 + s;
        const float ax = (idx < 15) ? acc[idx][2 * h]     : (h == 0 ? a15.x : a15.z);
        const float ay = (idx < 15) ? acc[idx][2 * h + 1] : (h == 0 ? a15.y : a15.w);
        o[s] = pf8_packBf2(fmaf(ax, ws[2 * s], z.x), fmaf(ay, ws[2 * s + 1], z.y));
        if constexpr (NH > 0) zOut[h][nC][s] = o[s];
      }
      *reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(pair) + epIdx[h] * C + cBase) = make_uint4(o[0], o[1], o[2], o[3]);
    }
  }

  if constexpr (NH > 0) {
    auto lnStats = [&](int h, float& meanOut, float& invOut) {
      auto reduceVec4 = [&](const float (&a)[4], const float (&b)[4]) {
        float sa = (a[0] + a[2]) + (a[1] + a[3]);
        float sb_ = (b[0] + b[2]) + (b[1] + b[3]);
        sa += __shfl_xor_sync(~0u, sa, 2); sb_ += __shfl_xor_sync(~0u, sb_, 2);
        sa += __shfl_xor_sync(~0u, sa, 1); sb_ += __shfl_xor_sync(~0u, sb_, 1);
        return sa + sb_;
      };
      float sa[4], sb_[4];
#pragma unroll
      for (int nC = 0; nC < 4; ++nC) {
        const float2 f0 = pf8_bf2f(zOut[h][nC][0]), f1 = pf8_bf2f(zOut[h][nC][1]);
        const float2 f2 = pf8_bf2f(zOut[h][nC][2]), f3 = pf8_bf2f(zOut[h][nC][3]);
        sa[nC]  = ((f0.x + f0.y) + f1.x) + f1.y;
        sb_[nC] = ((f2.x + f2.y) + f3.x) + f3.y;
      }
      const float mn = reduceVec4(sa, sb_) / 128.f;
      float qa[4], qb_[4];
#pragma unroll
      for (int nC = 0; nC < 4; ++nC) {
        const float2 f0 = pf8_bf2f(zOut[h][nC][0]), f1 = pf8_bf2f(zOut[h][nC][1]);
        const float2 f2 = pf8_bf2f(zOut[h][nC][2]), f3 = pf8_bf2f(zOut[h][nC][3]);
        const float d0 = f0.x - mn, d1 = f0.y - mn, d2 = f1.x - mn, d3 = f1.y - mn;
        const float d4 = f2.x - mn, d5 = f2.y - mn, d6 = f3.x - mn, d7 = f3.y - mn;
        qa[nC]  = fmaf(d3, d3, fmaf(d2, d2, fmaf(d1, d1, d0 * d0)));
        qb_[nC] = fmaf(d7, d7, fmaf(d6, d6, fmaf(d5, d5, d4 * d4)));
      }
      meanOut = mn;
      invOut = rsqrtf(reduceVec4(qa, qb_) / 128.f + 1e-5f);
    };
    float mean0, inv0, mean1, inv1;
    lnStats(0, mean0, inv0);
    lnStats(1, mean1, inv1);
    uint32_t xh[8][4];
#pragma unroll
    for (int nC = 0; nC < 4; ++nC) {
      uint32_t hA[4], hB[4];
      const int cBase = nC * 32 + eTig * 8;
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const float2 sc2 = __ldg(reinterpret_cast<const float2*>(hScale + cBase + 2 * s));
        const float2 of2 = __ldg(reinterpret_cast<const float2*>(hOffset + cBase + 2 * s));
        const float2 v0 = pf8_bf2f(zOut[0][nC][s]);
        const float2 v1 = pf8_bf2f(zOut[1][nC][s]);
        hA[s] = eLive[0] ? pf8_packH2((v0.x - mean0) * inv0 * sc2.x + of2.x, (v0.y - mean0) * inv0 * sc2.y + of2.y) : 0u;
        hB[s] = eLive[1] ? pf8_packH2((v1.x - mean1) * inv1 * sc2.x + of2.x, (v1.y - mean1) * inv1 * sc2.y + of2.y) : 0u;
      }
      pf8_q4Transpose(hA, eLane); pf8_q4Transpose(hB, eLane);
      xh[2 * nC][0] = hA[0];     xh[2 * nC][1] = hB[0];     xh[2 * nC][2] = hA[1];     xh[2 * nC][3] = hB[1];
      xh[2 * nC + 1][0] = hA[2]; xh[2 * nC + 1][1] = hB[2]; xh[2 * nC + 1][2] = hA[3]; xh[2 * nC + 1][3] = hB[3];
    }
    pf8_cpWait<0>();
    __syncthreads();
    const int kl = ((eLane >> 3) & 1) * 8 + (eLane & 7), cl = (eLane >> 4) * 8;
    float ho[2][4] = {};
    uint32_t fh[2][4];
    pf8_ldsm4t(fh[0], pf8_sm(Hs + kl * LDH + cl));
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < 8) pf8_ldsm4t(fh[cur ^ 1], pf8_sm(Hs + ((ks + 1) * 16 + kl) * LDH + cl));
      pf8_mmaF16(ho[0], xh[ks], fh[cur][0], fh[cur][1]);
      pf8_mmaF16(ho[1], xh[ks], fh[cur][2], fh[cur][3]);
    }
    float* Os = reinterpret_cast<float*>(smem);
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int h0 = nt * 8 + eTig * 2;
      Os[(h0 * 8 + eG) * 17 + eWarp * 2]           = ho[nt][0];
      Os[((h0 + 1) * 8 + eG) * 17 + eWarp * 2]     = ho[nt][1];
      Os[(h0 * 8 + eG) * 17 + eWarp * 2 + 1]       = ho[nt][2];
      Os[((h0 + 1) * 8 + eG) * 17 + eWarp * 2 + 1] = ho[nt][3];
    }
    __syncthreads();
    const size_t totalRows = (size_t)nu * nu;
    const int rl_loc = eTid & 15;
    const size_t rl = (size_t)blockIdx.y * 16 + (unsigned)rl_loc;
    // The head stores have redistributed rows across warps.
    if (rl < rowsChunk && !(fixedTiles & (1u << (rl_loc >> 3)))) {
      const size_t iGlob = r0Chunk + rl;
#pragma unroll
      for (int it = 0; it < 8; ++it) {
        const int idx = it * 16 + (eTid >> 4);
        const int hd = idx >> 3, j_loc = idx & 7;
        const unsigned jGlob = blockIdx.x * 8u + (unsigned)j_loc;
        if (jGlob < nu)
          hOut[(size_t)hd * totalRows + (size_t)jGlob * nu + iGlob] = Os[(hd * 8 + j_loc) * 17 + rl_loc];
      }
    }
  }
#else
  (void)gathered; (void)wOutPack; (void)ob; (void)pair;
  (void)lnScale; (void)lnOffset; (void)wTrPack; (void)W1Raw; (void)W2Raw;
  (void)n; (void)r0Chunk; (void)rowsChunk; (void)I;
  (void)hScale; (void)hOffset; (void)Wh; (void)hOut;
  __trap();
#endif
}
#else
;
#endif

// -----------------------------------------------------------------------------
// Host cache & AF3 integration (compiled only inside AF3)
// -----------------------------------------------------------------------------
#ifndef LF_PAIRFUSE80_I8_STANDALONE

inline bool MODEL_ON = false;
inline bool SM89_MODEL_ON = false;      // (...and the models that keep their FoldBench score with it on RTX 40 and L40S)
inline LF_TLS bool V2_MODEL_ON = false; // Ampere M=128 bridges + TRANS_M128 (default: sm_80 Boltz-2 alone)

// True iff goutTrans80I8K uses the V2 HeldSlab admission path (warm + first-use + rescan).
// False preserves the legacy warm-half + lever("pf80.goutTransI8") TransSlabHolder path
// (default for unscored Ampere models, sm_86/sm_87 without explicit opt-in, and Ada sm_89).
inline bool transUsesV2() {
#if LF_PAIRFUSE80_I8_TRANS_USES_V2
  if (LF_PAIRFUSE80_I8_ALL || LF_PAIRFUSE80_I8_TRANS_HEADS || LF_PAIRFUSE80_I8_TRANS_V2) return true;
  return (V2_MODEL_ON || (LF_PAIRFUSE80_I8_TRANS_M128 >= 2)) && ccOf() >= 80 && ccOf() < 89;
#else
  return false;
#endif
}
inline bool rhadBridgesOn() {
  return (LF_PAIRFUSE80_I8_RHAD128 != 0) && lfmath::allowApprox();
}
inline bool toutTinOn() {
  return V2_MODEL_ON || (LF_PAIRFUSE80_I8_BRIDGES >= 2) || (LF_PAIRFUSE80_I8_TOUTTIN_EXPLICIT != 0) || rhadBridgesOn();
}
inline bool toutGinOn() {
  return V2_MODEL_ON || (LF_PAIRFUSE80_I8_BRIDGES >= 2) || (LF_PAIRFUSE80_I8_TOUTGIN_EXPLICIT != 0) || rhadBridgesOn();
}
inline bool goutGinOn() {
  return V2_MODEL_ON || (LF_PAIRFUSE80_I8_BRIDGES >= 2) || (LF_PAIRFUSE80_I8_GOUTGIN_EXPLICIT != 0) || rhadBridgesOn();
}
inline bool m128AmpereOn() {
  return (LF_PAIRFUSE80_I8_TRANS_M128 != 0) && (V2_MODEL_ON || (LF_PAIRFUSE80_I8_TRANS_M128 >= 2));
}
// Hardware/compile/mode eligibility without PAIR16 so warm() can prime ptxReady + smemAttr
// at model load time in a cold process (where PAIR16 is still false).
inline bool eligible() {
#if LF_PAIRFUSE80_I8_ANY && !LF_REG_STAGES && !LF_PAIR_FP16
  const int cc = ccOf();
  const bool sm80Ok = (LF_PAIRFUSE80_I8 || LF_PAIRFUSE80_I8_V2_ANY) && cc >= 80 && cc < 89 && int8Asked();
  const bool sm89Ok = LF_PAIRFUSE80_I8_SM89 && SM89_MODEL_ON && cc == 89 && fp8Tensor() && !lfmath::allowApprox();
  return MODEL_ON && (sm80Ok || sm89Ok) && bf16Kernels();
#else
  return false;
#endif
}

inline bool enabled() {
  return eligible() && PAIR16;
}

template <class Kern>
inline bool ptxReady(Kern k, int minPtx = 80, int maxPtx = 89) {
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, k) != cudaSuccess) { cudaGetLastError(); return false; }
  return a.ptxVersion >= minPtx && a.ptxVersion < maxPtx;
}

inline int smCount();
inline bool m128TransSm89() { return LF_PAIRFUSE80_I8_TRANS_M128_SM89 && (LF_PAIRFUSE80_I8_TRANS_M128_L4 || smCount() != 58); }
inline int smCount() {
  static LF_TLS int s = 0;
  if (s == 0 && !capturingNow()) {
    int dev = 0, v = 0;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && v > 0)
      s = v;
  }
  return s;
}

// Static (shape, card) 2-CTA/SM wave-fill guard for M=128 (256t, 2 CTAs/SM) bridges:
// requires >= 2 full 2-CTA/SM occupancy waves (ctas >= 4*sms), >= 80% 2-CTA/SM wave-slot fill
// (or >= 5 full waves), and >= 85% per-SM load balance (or >= 12 CTAs/SM).
// Rejects N=200 on 108-SM A100 (313/325 CTAs = 1.45/1.50 waves -> M=64 #411 fallback), while
// keeping N>=200 on 56-SM A30 (93.2%/96.7%) and N>=400 on A100 on M=128.
__host__ __device__ inline bool m128WavesOk(size_t ctas, int smsIn) {
  if (smsIn <= 0) return false;
  const size_t sms = (size_t)smsIn;
  const size_t waveCap = 2u * sms;
  if (ctas < 2u * waveCap) return false;
  const size_t waves2 = (ctas + waveCap - 1u) / waveCap;
  const size_t maxPerSm = (ctas + sms - 1u) / sms;
  const bool occFillOk = (ctas * 100u >= waves2 * waveCap * 80u) || (ctas >= 5u * waveCap);
  const bool smBalOk   = (ctas * 100u >= maxPerSm * sms * 85u) || (ctas >= 12u * sms);
  return occFillOk && smBalOk;
}

// KITE #8136786630 conservative shared 1D && 2D M=128 wave-fill predicate:
// unifies 1D (toutTin/toutGin) and 2D (goutGin/goutTrans M128) dispatch across both
// A100 N=289..296 (np=296) and sms=72 np=232 so 1D and 2D never disagree on the boundary.
__host__ __device__ inline bool m128PairWavesOk(int np, int smsIn) {
  if (np <= 0) return false;
  const size_t ctas1d = ((size_t)np * (size_t)np + 127u) / 128u;
  const size_t ctas2d = (size_t)((np + 7) / 8) * (size_t)((np + 15) / 16);
  return m128WavesOk(ctas1d, smsIn) && m128WavesOk(ctas2d, smsIn);
}

inline bool m128WavesOk(size_t ctas) {
  return m128WavesOk(ctas, smCount());
}

inline bool m128PairWavesOk(int np) {
  return m128PairWavesOk(np, smCount());
}

#if LF_PAIRFUSE80_I8_V2_ANY
struct SlabHolder {
  wide_ada_slab::HeldSlab slab;
  size_t   bytes = 0;
  bool     prepared = false;

  uint8_t* ptr() const { return slab.ptr; }

  void evict(bool trimAfter = false) {
    wide_ada_slab::freeHeldSlabOne(slab, trimAfter);
    bytes = 0;
    prepared = false;
  }

  void decline() {
    evict(/*trimAfter=*/true);
    prepared = true;
  }
};
#endif

struct LegacyTransSlabHolder {
  uint8_t* ptr_ = nullptr;
  size_t   bytes = 0;
  bool     fromPool = false;
  bool     prepared = false;

  uint8_t* ptr() const { return ptr_; }

  void evict(bool = false) {
    if (ptr_) {
      if (fromPool) {
        CK(cudaFreeAsync(ptr_, STREAM));
        CK(cudaStreamSynchronize(STREAM));
      } else {
        CK(lfDeviceSynchronize());
        CK(lfFree(ptr_));
      }
      ptr_ = nullptr;
      ++MEM_GEN;
    }
    bytes = 0;
    fromPool = false;
    prepared = false;
  }
};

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

struct PairPackEntry {
  const uint8_t* w0 = nullptr;
  const uint8_t* w1 = nullptr;
};

struct PackCache {
  LegacyTransSlabHolder transSlabLegacy;
#if LF_PAIRFUSE80_I8_TRANS_USES_V2
  SlabHolder transSlabV2;
#endif
  std::map<std::tuple<const half*, const half*, const half*, int>, PairPackEntry> trans;
  int transPtx = 0;
#if LF_PAIRFUSE80_I8_TRANS_M128_ON
  bool transM128Ok = false;
#endif

#if LF_PAIRFUSE80_I8_TIN
  SlabHolder tinSlab;
  std::map<const half*, PairPackEntry> tin; // key: Wout (unique per block)
  int tinPtx = 0;
#endif
#if LF_PAIRFUSE80_I8_GIN
  SlabHolder tginSlab;
  std::map<const half*, PairPackEntry> tgin; // key: WoutIn (unique per block)
  int tginPtx = 0;
#endif
#if LF_PAIRFUSE80_I8_GOUT_GIN
  SlabHolder gginSlab;
  std::map<const half*, PairPackEntry> ggin; // key: WoutRow (unique per block)
  int gginPtx = 0;
#endif
  bool hooked = false;

  void evictTrans() {
    transSlabLegacy.evict();
#if LF_PAIRFUSE80_I8_TRANS_USES_V2
    transSlabV2.evict();
#endif
    trans.clear();
  }
#if LF_PAIRFUSE80_I8_TIN
  void evictTin()   { tinSlab.evict();   tin.clear(); }
#endif
#if LF_PAIRFUSE80_I8_GIN
  void evictTGin()  { tginSlab.evict();  tgin.clear(); }
#endif
#if LF_PAIRFUSE80_I8_GOUT_GIN
  void evictGGin()  { gginSlab.evict();  ggin.clear(); }
#endif

  void ensureHook() {
    if (hooked) return;
    FORGET_HOOKS.push_back([this] {
      evictTrans();
      transPtx = 0;
#if LF_PAIRFUSE80_I8_TRANS_M128_ON
      transM128Ok = false;
#endif
#if LF_PAIRFUSE80_I8_TIN
      evictTin();
      tinPtx = 0;
#endif
#if LF_PAIRFUSE80_I8_GIN
      evictTGin();
      tginPtx = 0;
#endif
#if LF_PAIRFUSE80_I8_GOUT_GIN
      evictGGin();
      gginPtx = 0;
#endif
    });
    hooked = true;
  }
};
inline LF_TLS PackCache CACHE;

LF_ONCE_P bool ensureTransPtx()
#if LF_BODY_P
{
#if LF_PAIRFUSE80_I8_TRANS_ON && !LF_REG_STAGES
  if (!LF_PAIRFUSE80_I8 && !LF_PAIRFUSE80_I8_TRANS_USES_V2 && ccOf() < 89) return false;
  CACHE.ensureHook();
  if (!fitsSmem(SMEM_GOUT_TRANS_I8)) return false;
  const bool isSm89 = LF_PAIRFUSE80_I8_SM89 && (ccOf() == 89);
  const int needPtx = isSm89 ? 89 : 80;
  const int maxPtx  = isSm89 ? 90 : 89;
  if (CACHE.transPtx == 0) {
    if (capturingNow()) return false;
#if LF_PAIRFUSE80_I8_TRANS_HEADS
    const bool ok = ptxReady(goutTrans80I8K<0>, needPtx, maxPtx) &&
                    ptxReady(goutTrans80I8K<16>, needPtx, maxPtx);
#else
    const bool ok = ptxReady(goutTrans80I8K<0>, needPtx, maxPtx);
#endif
    if (ok) {
      smemAttr(goutTrans80I8K<0>, SMEM_GOUT_TRANS_I8);
#if LF_PAIRFUSE80_I8_TRANS_HEADS
      smemAttr(goutTrans80I8K<16>, SMEM_GOUT_TRANS_I8);
#endif
#if LF_PAIRFUSE80_I8_TRANS_M128_ON
      CACHE.transM128Ok = false;
      const bool m128CardOk = (LF_PAIRFUSE80_I8_TRANS_M128 && !isSm89) ||
                              (isSm89 && m128TransSm89());
      if (m128CardOk && fitsSmem(SMEM_GOUT_TRANS_I8_M128)) {
#if LF_PAIRFUSE80_I8_TRANS_HEADS
        const bool ok128 = ptxReady(goutTrans80I8M128K<0>, needPtx, maxPtx) &&
                           ptxReady(goutTrans80I8M128K<16>, needPtx, maxPtx);
#else
        const bool ok128 = ptxReady(goutTrans80I8M128K<0>, needPtx, maxPtx);
#endif
        if (ok128) {
          smemAttr(goutTrans80I8M128K<0>, SMEM_GOUT_TRANS_I8_M128);
#if LF_PAIRFUSE80_I8_TRANS_HEADS
          smemAttr(goutTrans80I8M128K<16>, SMEM_GOUT_TRANS_I8_M128);
#endif
          CACHE.transM128Ok = true;
        }
      }
#endif
      CACHE.transPtx = needPtx;
    } else {
      CACHE.transPtx = -1;
    }
  }
  return CACHE.transPtx >= needPtx;
#else
  return false;
#endif
}
#else
;
#endif

// Upfront admission/preparation for goutTrans80I8K / goutTrans80I8M128K:
// Both paths stay compiled in and are selected consistently by transUsesV2() at warm-up,
// first use, and rescan:
// - Legacy (!transUsesV2()): preserves origin/faster's exact lever("pf80.goutTransI8", extra) +
//   warm-half + LegacyTransSlabHolder + 16-bit fallback behavior untouched (including memory
//   accounting) for unscored Ampere models, sm_86/sm_87 without explicit opt-in, and Ada sm_89.
// - V2 (transUsesV2()): uses free-memory-independent load-time wide_ada_slab::HeldSlab
//   (tracking MODEL_SLAB_HELD_BYTES), pre-builds the lookup map before allocating the GPU slab,
//   evicts stale slabs before replacement, and cleanly declines on OOM.
#if LF_PAIRFUSE80_I8_TRANS_ON && !LF_REG_STAGES
LF_ONCE_T bool prepareGoutTransLegacy()
#if LF_BODY_T
{
  auto lit = LEVERS.find("pf80.goutTransI8");
  if (lit != LEVERS.end() && lit->second.decided)
    return lit->second.taken && CACHE.transSlabLegacy.ptr() != nullptr;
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

  struct BlockSpec {
    const half* Wout = nullptr;
    const half* W1   = nullptr;
    const half* W2   = nullptr;
    int I = 0;
  };
  std::vector<BlockSpec> specs;
  const bool msaFree = M.flag("trunk.dialect.msaFree");
  static const std::string kSuffix = ".pairTransition.transition1";
  for (const auto& kv : M.index) {
    const std::string& name = kv.first;
    if (!weightOnDevice(name, kv.second) || name.size() <= kSuffix.size()) continue;
    if (name.compare(name.size() - kSuffix.size(), kSuffix.size(), kSuffix) != 0) continue;
    const std::string B = name.substr(0, name.size() - kSuffix.size());
    if (msaFree && B.compare(0, 16, "trunk.msaBlocks.") == 0) continue;
    const std::string a2 = B + ".pairAttention2";
    const std::string trP = B + ".pairTransition";
    const std::string woutName = a2 + ".outputProjection";
    const std::string w2Name = trP + ".transition2";
    if (!hasW(woutName) || !hasW(w2Name)) continue;
    if (lenW(woutName) != (size_t)C128 * C128) continue;
    const size_t w1Len = lenW(name);
    if (w1Len == 0 || (w1Len % (2 * (size_t)C128)) != 0) continue;
    const int I = (int)(w1Len / (2 * (size_t)C128));
    if (I <= 0 || (I & 63) != 0) continue;
    if (lenW(w2Name) != (size_t)I * C128) continue;
    if (isDeadGridAttention(a2) || isDeadTransition(trP)) continue;
    if (!isWarmHalf(woutName) || !isWarmHalf(name) || !isWarmHalf(w2Name)) {
      CACHE.evictTrans();
      LEVERS["pf80.goutTransI8"].decided = true;
      LEVERS["pf80.goutTransI8"].taken = false;
      if (LEVERS["pf80.goutTransI8"].phase.empty()) LEVERS["pf80.goutTransI8"].phase = MEM_PHASE;
      return false;
    }
    const half* Wout = Wh(woutName);
    const half* W1   = Wh(name);
    const half* W2   = Wh(w2Name);
    if (!Wout || !W1 || !W2) {
      CACHE.evictTrans();
      LEVERS["pf80.goutTransI8"].decided = true;
      LEVERS["pf80.goutTransI8"].taken = false;
      if (LEVERS["pf80.goutTransI8"].phase.empty()) LEVERS["pf80.goutTransI8"].phase = MEM_PHASE;
      return false;
    }
    specs.push_back({ Wout, W1, W2, I });
  }
  if (specs.empty()) {
    CACHE.evictTrans();
    LEVERS["pf80.goutTransI8"].decided = true;
    LEVERS["pf80.goutTransI8"].taken = false;
    if (LEVERS["pf80.goutTransI8"].phase.empty()) LEVERS["pf80.goutTransI8"].phase = MEM_PHASE;
    return false;
  }

  size_t totalBytes = 0;
  for (const auto& s : specs) totalBytes += WOUT_PACKED_BYTES + transPackedBytes(s.I);
  const size_t heldBytes = CACHE.transSlabLegacy.ptr() ? CACHE.transSlabLegacy.bytes : 0;
  const size_t extra = totalBytes > heldBytes ? totalBytes - heldBytes : 0;
  if (!lever("pf80.goutTransI8", extra)) {
    CACHE.evictTrans();
    return false;
  }

  bool reuse = (CACHE.transSlabLegacy.ptr() != nullptr && CACHE.transSlabLegacy.bytes == totalBytes && CACHE.trans.size() == specs.size());
  if (reuse) {
    for (const auto& s : specs) {
      if (!CACHE.trans.count(std::make_tuple(s.Wout, s.W1, s.W2, s.I))) { reuse = false; break; }
    }
  }
  if (reuse) return true;

  CACHE.evictTrans();
  uint8_t* slab = nullptr;
  bool fromPool = false;
  if (!allocHeldPack(slab, totalBytes, fromPool)) {
    LEVERS["pf80.goutTransI8"].decided = true;
    LEVERS["pf80.goutTransI8"].taken = false;
    return false;
  }

  size_t off = 0;
  for (const auto& s : specs) {
    uint8_t* dOut = slab + off; off += WOUT_PACKED_BYTES;
    uint8_t* dTr  = slab + off; off += transPackedBytes(s.I);
    packWoutI8K<<<128, 128, 0, STREAM>>>(s.Wout, dOut);
    packTransW1I8K<<<(unsigned)(2 * s.I), 128, 0, STREAM>>>(s.W1, dTr, s.I);
    packTransW2I8K<<<128, 128, 0, STREAM>>>(s.W2, dTr, s.I);
    CACHE.trans[std::make_tuple(s.Wout, s.W1, s.W2, s.I)] = { dOut, dTr };
  }
  CACHE.transSlabLegacy.ptr_ = slab;
  CACHE.transSlabLegacy.bytes = totalBytes;
  CACHE.transSlabLegacy.fromPool = fromPool;
  CACHE.transSlabLegacy.prepared = true;
  return true;
}
#else
;
#endif

#if LF_PAIRFUSE80_I8_TRANS_USES_V2
LF_ONCE_T bool prepareGoutTransV2(bool forceRescan)
#if LF_BODY_T
{
  if (CACHE.transSlabV2.prepared && !forceRescan) return CACHE.transSlabV2.ptr() != nullptr;
  if (capturingNow()) return CACHE.transSlabV2.ptr() != nullptr;

  struct BlockSpec {
    const half* Wout = nullptr;
    const half* W1   = nullptr;
    const half* W2   = nullptr;
    int I = 0;
    PairPackEntry* slot = nullptr;
  };
  std::vector<BlockSpec> specs;
  decltype(CACHE.trans) entries;
  const bool msaFree = M.flag("trunk.dialect.msaFree");
  static const std::string kSuffix = ".pairTransition.transition1";
  for (const auto& kv : M.index) {
    const std::string& name = kv.first;
    if (!weightOnDevice(name, kv.second) || name.size() <= kSuffix.size()) continue;
    if (name.compare(name.size() - kSuffix.size(), kSuffix.size(), kSuffix) != 0) continue;
    const std::string B = name.substr(0, name.size() - kSuffix.size());
    if (msaFree && B.compare(0, 16, "trunk.msaBlocks.") == 0) continue;
    const std::string a2 = B + ".pairAttention2";
    const std::string trP = B + ".pairTransition";
    const std::string woutName = a2 + ".outputProjection";
    const std::string w2Name = trP + ".transition2";
    if (!hasW(woutName) || !hasW(w2Name)) continue;
    if (lenW(woutName) != (size_t)C128 * C128) continue;
    const size_t w1Len = lenW(name);
    if (w1Len == 0 || (w1Len % (2 * (size_t)C128)) != 0) continue;
    const int I = (int)(w1Len / (2 * (size_t)C128));
    if (I <= 0 || (I & 63) != 0) continue;
    if (lenW(w2Name) != (size_t)I * C128) continue;
    if (isDeadGridAttention(a2) || isDeadTransition(trP)) continue;
    const half* Wout = Wh(woutName);
    const half* W1   = Wh(name);
    const half* W2   = Wh(w2Name);
    if (!Wout || !W1 || !W2) {
      CACHE.evictTrans();
      CACHE.transSlabV2.decline();
      return false;
    }
    auto key = std::make_tuple(Wout, W1, W2, I);
    auto [it, inserted] = entries.emplace(key, PairPackEntry{});
    if (inserted) specs.push_back({ Wout, W1, W2, I, &it->second });
  }
  if (specs.empty()) {
    CACHE.evictTrans();
    CACHE.transSlabV2.prepared = true;
    return false;
  }

  size_t totalBytes = 0;
  for (const auto& s : specs) totalBytes += WOUT_PACKED_BYTES + transPackedBytes(s.I);

  bool reuse = (CACHE.transSlabV2.ptr() != nullptr && CACHE.transSlabV2.bytes == totalBytes && CACHE.trans.size() == specs.size());
  if (reuse) {
    for (const auto& s : specs) {
      if (!CACHE.trans.count(std::make_tuple(s.Wout, s.W1, s.W2, s.I))) { reuse = false; break; }
    }
  }
  if (reuse) {
    CACHE.transSlabV2.prepared = true;
    return true;
  }

  // Evict stale slab BEFORE allocating replacement so old and new slabs never coexist.
  CACHE.evictTrans();
  wide_ada_slab::HeldSlabGuard guard;
  if (!wide_ada_slab::allocHeldSlab(guard.slab, totalBytes)) {
    CACHE.transSlabV2.decline();
    return false;
  }

  size_t off = 0;
  for (const auto& s : specs) {
    uint8_t* dOut = guard.slab.ptr + off; off += WOUT_PACKED_BYTES;
    uint8_t* dTr  = guard.slab.ptr + off; off += transPackedBytes(s.I);
    packWoutI8K<<<128, 128, 0, STREAM>>>(s.Wout, dOut);
    CK(cudaGetLastError());
    packTransW1I8K<<<(unsigned)(2 * s.I), 128, 0, STREAM>>>(s.W1, dTr, s.I);
    CK(cudaGetLastError());
    packTransW2I8K<<<128, 128, 0, STREAM>>>(s.W2, dTr, s.I);
    CK(cudaGetLastError());
    *s.slot = { dOut, dTr };
  }
  pdlMarkPack();
  CACHE.trans.swap(entries);
  CACHE.transSlabV2.slab = guard.release();
  CACHE.transSlabV2.bytes = totalBytes;
  CACHE.transSlabV2.prepared = true;
  return true;
}
#else
;
#endif
#endif
#endif

inline bool prepareGoutTrans(bool forceRescan = false) {
#if LF_PAIRFUSE80_I8_TRANS_ON && !LF_REG_STAGES
  if (!ensureTransPtx()) return false;
#if LF_PAIRFUSE80_I8_TRANS_USES_V2
  if (transUsesV2()) return prepareGoutTransV2(forceRescan);
#endif
  (void)forceRescan;
  return prepareGoutTransLegacy();
#else
  (void)forceRescan;
  return false;
#endif
}

#if LF_PAIRFUSE80_I8_TIN
inline bool ensureTinPtx() {
  CACHE.ensureHook();
  if (ccOf() >= 89 || !fitsSmem(SMEM_TOUT_TIN_I8)) return false;
  if (CACHE.tinPtx == 0) {
    if (capturingNow()) return false;
    if (ptxReady(toutTin80I8K, 80, 89)) {
      smemAttr(toutTin80I8K, SMEM_TOUT_TIN_I8);
      CACHE.tinPtx = 80;
    } else {
      CACHE.tinPtx = -1;
    }
  }
  return CACHE.tinPtx >= 80;
}

LF_ONCE_T bool prepareToutTin(bool forceRescan = false)
#if LF_BODY_T
{
  if (!ensureTinPtx()) return false;
  if (CACHE.tinSlab.prepared && !forceRescan) return CACHE.tinSlab.ptr() != nullptr;
  if (capturingNow()) return CACHE.tinSlab.ptr() != nullptr;

  struct TinSpec {
    const half* Wout  = nullptr;
    const half* Wp    = nullptr;
    const half* Wgate = nullptr;
    const half* Wg    = nullptr;
    PairPackEntry* slot = nullptr;
  };
  std::vector<TinSpec> specs;
  decltype(CACHE.tin) entries;
  std::map<const half*, std::tuple<const half*, const half*, const half*>> seen;
  const bool msaFree = M.flag("trunk.dialect.msaFree");
  static const std::string kSuffix = ".triangleMultiplicationOutgoing.outputProjection";
  for (const auto& kv : M.index) {
    const std::string& woutName = kv.first;
    if (!weightOnDevice(woutName, kv.second) || woutName.size() <= kSuffix.size()) continue;
    if (woutName.compare(woutName.size() - kSuffix.size(), kSuffix.size(), kSuffix) != 0) continue;
    const std::string B = woutName.substr(0, woutName.size() - kSuffix.size());
    if (msaFree && B.compare(0, 16, "trunk.msaBlocks.") == 0) continue;
    const std::string outPre = B + ".triangleMultiplicationOutgoing";
    const std::string inPre  = B + ".triangleMultiplicationIncoming";
    const std::string wpName = inPre + ".projection";
    const std::string wgtName = inPre + ".gate";
    const std::string wgName = inPre + ".gatingLinear";
    if (!hasW(wpName) || !hasW(wgtName) || !hasW(wgName)) continue;
    if (lenW(woutName) != (size_t)C128 * C128 || lenW(wpName) != (size_t)2 * C128 * C128 ||
        lenW(wgtName) != (size_t)2 * C128 * C128 || lenW(wgName) != (size_t)C128 * C128) continue;
    if (isDeadTriangle(outPre) || isDeadTriangle(inPre) || hasW(outPre + ".projectionBias") || hasW(inPre + ".projectionBias")) continue;
    const half *Wout = Wh(woutName), *Wp = Wh(wpName), *Wgate = Wh(wgtName), *Wg = Wh(wgName);
    if (!Wout || !Wp || !Wgate || !Wg) {
      CACHE.tin.clear();
      CACHE.tinSlab.decline();
      return false;
    }
    auto rhs = std::make_tuple(Wp, Wgate, Wg);
    auto sit = seen.find(Wout);
    if (sit != seen.end()) {
      if (sit->second == rhs) continue;
      CACHE.evictTin();
      CACHE.tinSlab.prepared = true;
      return false;
    }
    seen[Wout] = rhs;
    auto [it, inserted] = entries.emplace(Wout, PairPackEntry{});
    if (inserted) specs.push_back({ Wout, Wp, Wgate, Wg, &it->second });
  }
  if (specs.empty()) {
    CACHE.evictTin();
    CACHE.tinSlab.prepared = true;
    return false;
  }

  const size_t totalBytes = specs.size() * (WOUT_PACKED_BYTES + WTIN_PACKED_BYTES);
  bool reuse = (CACHE.tinSlab.ptr() != nullptr && CACHE.tinSlab.bytes == totalBytes && CACHE.tin.size() == specs.size());
  if (reuse) {
    for (const auto& s : specs) {
      if (!CACHE.tin.count(s.Wout)) { reuse = false; break; }
    }
  }
  if (reuse) {
    CACHE.tinSlab.prepared = true;
    return true;
  }

  CACHE.evictTin();
  wide_ada_slab::HeldSlabGuard guard;
  if (!wide_ada_slab::allocHeldSlab(guard.slab, totalBytes)) {
    CACHE.tinSlab.decline();
    return false;
  }

  size_t off = 0;
  for (const auto& s : specs) {
    uint8_t* dOut = guard.slab.ptr + off; off += WOUT_PACKED_BYTES;
    uint8_t* dIn  = guard.slab.ptr + off; off += WTIN_PACKED_BYTES;
    packWoutI8K<LF_PAIRFUSE80_I8_RHAD128 != 0><<<128, 128, 0, STREAM>>>(s.Wout, dOut);
    CK(cudaGetLastError());
    packWtInRawI8K<LF_PAIRFUSE80_I8_RHAD128 != 0><<<640, 128, 0, STREAM>>>(s.Wp, s.Wgate, s.Wg, dIn);
    CK(cudaGetLastError());
    *s.slot = { dOut, dIn };
  }
  pdlMarkPack();
  CACHE.tin.swap(entries);
  CACHE.tinSlab.slab = guard.release();
  CACHE.tinSlab.bytes = totalBytes;
  CACHE.tinSlab.prepared = true;
  return true;
}
#else
;
#endif
#endif

#if LF_PAIRFUSE80_I8_GIN || LF_PAIRFUSE80_I8_GOUT_GIN
LF_ONCE_T bool prepareGinBoundary(const std::string& woutSuffix,
                               const std::string& gAttnSuffix, bool isTriSource,
                               SlabHolder& slabH, std::map<const half*, PairPackEntry>& cacheMap)
#if LF_BODY_T
{
  struct GinSpec {
    const half* Wout = nullptr;
    const half* Wq = nullptr;
    const half* Wk = nullptr;
    const half* Wv = nullptr;
    const half* Wg = nullptr;
    const half* Wb = nullptr;
    int heads = 0;
    PairPackEntry* slot = nullptr;
  };
  std::vector<GinSpec> specs;
  std::map<const half*, PairPackEntry> entries;
  std::map<const half*, std::tuple<const half*, const half*, const half*, const half*, const half*, int>> seen;
  const bool msaFree = M.flag("trunk.dialect.msaFree");
  for (const auto& kv : M.index) {
    const std::string& woutName = kv.first;
    if (!weightOnDevice(woutName, kv.second) || woutName.size() <= woutSuffix.size()) continue;
    if (woutName.compare(woutName.size() - woutSuffix.size(), woutSuffix.size(), woutSuffix) != 0) continue;
    const std::string B = woutName.substr(0, woutName.size() - woutSuffix.size());
    if (msaFree && B.compare(0, 16, "trunk.msaBlocks.") == 0) continue;
    const std::string gPre = B + gAttnSuffix;
    if (!M.has(gPre + ".heads") || !M.has(gPre + ".dimension")) continue;
    const int heads = (int)M.meta(gPre + ".heads"), D = (int)M.meta(gPre + ".dimension");
    if (heads <= 0 || heads > 16 || heads * D != C128) continue;
    const std::string wqN = gPre + ".qProjection", wkN = gPre + ".kProjection",
                      wvN = gPre + ".vProjection", wgN = gPre + ".gatingQuery",
                      wbN = gPre + ".pairBiasProjection";
    if (!hasW(wqN) || !hasW(wkN) || !hasW(wvN) || !hasW(wgN) || !hasW(wbN)) continue;
    if (lenW(woutName) != (size_t)C128 * C128 || lenW(wqN) != (size_t)C128 * C128 ||
        lenW(wkN) != (size_t)C128 * C128 || lenW(wvN) != (size_t)C128 * C128 ||
        lenW(wgN) != (size_t)C128 * C128 || lenW(wbN) != (size_t)C128 * heads) continue;
    if (isTriSource) {
      const std::string triPre = B + ".triangleMultiplicationIncoming";
      if (isDeadTriangle(triPre) || hasW(triPre + ".projectionBias") || isDeadGridAttention(gPre)) continue;
    } else {
      const std::string rowPre = B + ".pairAttention1";
      if (isDeadGridAttention(rowPre) || isDeadGridAttention(gPre)) continue;
    }
    const half *Wout = Wh(woutName), *Wq = Wh(wqN), *Wk = Wh(wkN), *Wv = Wh(wvN), *Wg = Wh(wgN), *Wb = Wh(wbN);
    if (!Wout || !Wq || !Wk || !Wv || !Wg || !Wb) {
      cacheMap.clear();
      slabH.decline();
      return false;
    }
    auto rhs = std::make_tuple(Wq, Wk, Wv, Wg, Wb, heads);
    auto sit = seen.find(Wout);
    if (sit != seen.end()) {
      if (sit->second == rhs) continue;
      slabH.evict(); cacheMap.clear();
      slabH.prepared = true;
      return false;
    }
    seen[Wout] = rhs;
    auto [it, inserted] = entries.emplace(Wout, PairPackEntry{});
    if (inserted) specs.push_back({ Wout, Wq, Wk, Wv, Wg, Wb, heads, &it->second });
  }
  if (specs.empty()) {
    slabH.evict(); cacheMap.clear();
    slabH.prepared = true;
    return false;
  }

  const size_t totalBytes = specs.size() * (WOUT_PACKED_BYTES + WGIN_PACKED_BYTES);
  bool reuse = (slabH.ptr() != nullptr && slabH.bytes == totalBytes && cacheMap.size() == specs.size());
  if (reuse) {
    for (const auto& s : specs) {
      if (!cacheMap.count(s.Wout)) { reuse = false; break; }
    }
  }
  if (reuse) {
    slabH.prepared = true;
    return true;
  }

  slabH.evict(); cacheMap.clear();
  wide_ada_slab::HeldSlabGuard guard;
  if (!wide_ada_slab::allocHeldSlab(guard.slab, totalBytes)) {
    slabH.decline();
    return false;
  }

  size_t off = 0;
  for (const auto& s : specs) {
    uint8_t* dOut = guard.slab.ptr + off; off += WOUT_PACKED_BYTES;
    uint8_t* dGin = guard.slab.ptr + off; off += WGIN_PACKED_BYTES;
    packWoutI8K<LF_PAIRFUSE80_I8_RHAD128 != 0><<<128, 128, 0, STREAM>>>(s.Wout, dOut);
    CK(cudaGetLastError());
    packWqkvgWbRawI8K<LF_PAIRFUSE80_I8_RHAD128 != 0><<<528, 128, 0, STREAM>>>(s.Wq, s.Wk, s.Wv, s.Wg, s.Wb, s.heads, dGin);
    CK(cudaGetLastError());
    *s.slot = { dOut, dGin };
  }
  pdlMarkPack();
  cacheMap.swap(entries);
  slabH.slab = guard.release();
  slabH.bytes = totalBytes;
  slabH.prepared = true;
  return true;
}
#else
;
#endif
#endif

#if LF_PAIRFUSE80_I8_GIN
inline bool ensureTGinPtx() {
  CACHE.ensureHook();
  if (ccOf() >= 89 || !fitsSmem(SMEM_TOUT_GIN_I8)) return false;
  if (CACHE.tginPtx == 0) {
    if (capturingNow()) return false;
    if (ptxReady(toutGin80I8K, 80, 89)) {
      smemAttr(toutGin80I8K, SMEM_TOUT_GIN_I8);
      CACHE.tginPtx = 80;
    } else {
      CACHE.tginPtx = -1;
    }
  }
  return CACHE.tginPtx >= 80;
}

inline bool prepareToutGin(bool forceRescan = false) {
  if (!ensureTGinPtx()) return false;
  if (CACHE.tginSlab.prepared && !forceRescan) return CACHE.tginSlab.ptr() != nullptr;
  if (capturingNow()) return CACHE.tginSlab.ptr() != nullptr;
  return prepareGinBoundary(".triangleMultiplicationIncoming.outputProjection",
                            ".pairAttention1", true, CACHE.tginSlab, CACHE.tgin);
}
#endif

#if LF_PAIRFUSE80_I8_GOUT_GIN
inline bool ensureGGinPtx() {
  CACHE.ensureHook();
  if (ccOf() >= 89 || !fitsSmem(SMEM_GOUT_GIN_I8)) return false;
  if (CACHE.gginPtx == 0) {
    if (capturingNow()) return false;
    if (ptxReady(goutGin80I8K, 80, 89)) {
      smemAttr(goutGin80I8K, SMEM_GOUT_GIN_I8);
      CACHE.gginPtx = 80;
    } else {
      CACHE.gginPtx = -1;
    }
  }
  return CACHE.gginPtx >= 80;
}

inline bool prepareGoutGin(bool forceRescan = false) {
  if (!ensureGGinPtx()) return false;
  if (CACHE.gginSlab.prepared && !forceRescan) return CACHE.gginSlab.ptr() != nullptr;
  if (capturingNow()) return CACHE.gginSlab.ptr() != nullptr;
  return prepareGinBoundary(".pairAttention1.outputProjection",
                            ".pairAttention2", false, CACHE.gginSlab, CACHE.ggin);
}
#endif

// Capture-safe load-time priming: called outside any CUDA Graph capture once MODEL_ON is set
// (when PAIR16 is still false in a cold process). Uses eligible() (without PAIR16) so ptxReady
// probes + smemAttr always prime at model load; in default mode (!LF_PAIRFUSE80_I8_V2_ANY) no
// slabs are allocated here so lazy lever() admission stays 100% untouched.
inline void warm() {
#if LF_PAIRFUSE80_I8_ANY && !LF_REG_STAGES && !LF_PAIR_FP16
  if (!eligible() || capturingNow()) return;
  (void)smCount();
  CACHE.ensureHook();
#if LF_PAIRFUSE80_I8_TRANS_ON
  (void)ensureTransPtx();
#if LF_PAIRFUSE80_I8_TRANS_USES_V2
  if (transUsesV2() && fitsSmem(SMEM_GOUT_TRANS_I8)) (void)prepareGoutTrans();
#endif
#endif
#if LF_PAIRFUSE80_I8_RHAD128
  if (!lfmath::allowApprox()) return;
#endif
#if LF_PAIRFUSE80_I8_TIN
  if (toutTinOn() && ccOf() < 89 && fitsSmem(SMEM_TOUT_TIN_I8)) { (void)ensureTinPtx(); (void)prepareToutTin(); }
#endif
#if LF_PAIRFUSE80_I8_GIN
  if (toutGinOn() && ccOf() < 89 && fitsSmem(SMEM_TOUT_GIN_I8)) { (void)ensureTGinPtx(); (void)prepareToutGin(); }
#endif
#if LF_PAIRFUSE80_I8_GOUT_GIN
  if (goutGinOn() && ccOf() < 89 && fitsSmem(SMEM_GOUT_GIN_I8)) { (void)ensureGGinPtx(); (void)prepareGoutGin(); }
#endif
#endif
}

LF_ONCE_P bool tryRunToutTin(const __nv_bfloat16* prod, const float* cnScale, const float* cnOffset,
                          const half* Wout, half* t2, float* pair, const float* mask,
                          const float* inLnScale, const float* inLnOffset, const half* WtIn,
                          __nv_bfloat16* aIn, __nv_bfloat16* bIn, int n, int np, size_t cs, int abLim, int Kout
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0 && defined(LF_TRI_JLM0_GRAM) && LF_TRI_JLM0_GRAM > 0
                          , bool* abChecked = nullptr
#endif
                          )
#if LF_BODY_P
{
#if LF_PAIRFUSE80_I8_TIN && !LF_REG_STAGES
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0 && defined(LF_TRI_JLM0_GRAM) && LF_TRI_JLM0_GRAM > 0
  if (abChecked) *abChecked = false;
#endif
  (void)WtIn;
#if LF_PAIRFUSE80_I8_RHAD128
  if (!lfmath::allowApprox()) return false;
#endif
  const size_t ctas = (cs + 127) / 128;
  if (!toutTinOn() || !enabled() || ccOf() >= 89 || !fitsSmem(SMEM_TOUT_TIN_I8) || !m128PairWavesOk(np) || !m128WavesOk(ctas)) return false;
  if (!prepareToutTin()) return false;
  auto it = CACHE.tin.find(Wout);
  if (it == CACHE.tin.end() && !capturingNow() && prepareToutTin(/*forceRescan=*/true))
    it = CACHE.tin.find(Wout);
  if (it == CACHE.tin.end()) return false;
  if (Kout < 128) toutw90::zeroPlanes(const_cast<__nv_bfloat16*>(prod), cs, Kout, 128);
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0 && defined(LF_TRI_JLM0_GRAM) && LF_TRI_JLM0_GRAM > 0
  unsigned* ovf = tri_jlm0::producerOvfSlot(np, cs, 128);
  toutTin80I8K<<<(unsigned)ctas, 256, SMEM_TOUT_TIN_I8, STREAM>>>(
      prod, cnScale, cnOffset, it->second.w0, t2, pair, mask, inLnScale, inLnOffset,
      it->second.w1, aIn, bIn, n, np, cs, abLim, ovf);
  if (abChecked) *abChecked = (ovf != nullptr);
#else
  toutTin80I8K<<<(unsigned)ctas, 256, SMEM_TOUT_TIN_I8, STREAM>>>(
      prod, cnScale, cnOffset, it->second.w0, t2, pair, mask, inLnScale, inLnOffset,
      it->second.w1, aIn, bIn, n, np, cs, abLim);
#endif
  return true;
#else
  (void)prod; (void)cnScale; (void)cnOffset; (void)Wout; (void)t2; (void)pair; (void)mask;
  (void)inLnScale; (void)inLnOffset; (void)WtIn; (void)aIn; (void)bIn; (void)n; (void)np; (void)cs; (void)abLim; (void)Kout;
  return false;
#endif
}
#else
;
#endif

LF_ONCE_P bool tryRunToutGin(const __nv_bfloat16* prod, const float* cnScale, const float* cnOffset,
                          const half* Wout, const half* t2In, float* pair,
                          const float* gLnScale, const float* gLnOffset, const half* Wq, const half* Wb,
                          const float* qb, half* qkvgOut, half* biasOut,
                          int n, int np, size_t cs, int heads, int stride, int Kout)
#if LF_BODY_P
{
#if LF_PAIRFUSE80_I8_GIN && !LF_REG_STAGES
#if LF_PAIRFUSE80_I8_RHAD128
  if (!lfmath::allowApprox()) return false;
#endif
  const size_t ctas = (cs + 127) / 128;
  if (!toutGinOn() || !enabled() || ccOf() >= 89 || !fitsSmem(SMEM_TOUT_GIN_I8) || !m128PairWavesOk(np) || !m128WavesOk(ctas)) return false;
  if (!prepareToutGin()) return false;
  auto it = CACHE.tgin.find(Wout);
  if (it == CACHE.tgin.end() && !capturingNow() && prepareToutGin(/*forceRescan=*/true))
    it = CACHE.tgin.find(Wout);
  if (it == CACHE.tgin.end()) return false;
  if (Kout < 128) toutw90::zeroPlanes(const_cast<__nv_bfloat16*>(prod), cs, Kout, 128);
  toutGin80I8K<<<(unsigned)ctas, 256, SMEM_TOUT_GIN_I8, STREAM>>>(
      prod, cnScale, cnOffset, it->second.w0, t2In, pair, gLnScale, gLnOffset,
      it->second.w1, Wq, Wb, qb, qkvgOut, biasOut, n, np, cs, heads, stride);
  return true;
#else
  (void)prod; (void)cnScale; (void)cnOffset; (void)Wout; (void)t2In; (void)pair;
  (void)gLnScale; (void)gLnOffset; (void)Wq; (void)Wb; (void)qb; (void)qkvgOut; (void)biasOut;
  (void)n; (void)np; (void)cs; (void)heads; (void)stride; (void)Kout;
  return false;
#endif
}
#else
;
#endif

LF_ONCE_P bool tryRunGoutGin(const half* gatheredRow, const half* WoutRow, const float* obRow, float* pair,
                          const float* gLnScale, const float* gLnOffset, const half* WqCol, const half* WbCol,
                          const float* qbCol, half* qkvgCol, half* biasCol,
                          int n, int heads, int stride, bool swapBias)
#if LF_BODY_P
{
#if LF_PAIRFUSE80_I8_GOUT_GIN && !LF_REG_STAGES
#if LF_PAIRFUSE80_I8_RHAD128
  if (!lfmath::allowApprox()) return false;
#endif
  const unsigned gx = (unsigned)((n + 7) / 8), gy = (unsigned)((n + 15) / 16);
  const int np2d = (n + 7) & ~7;
  if (!goutGinOn() || !enabled() || ccOf() >= 89 || !fitsSmem(SMEM_GOUT_GIN_I8) || !m128PairWavesOk(np2d)) return false;
  if (!prepareGoutGin()) return false;
  auto it = CACHE.ggin.find(WoutRow);
  if (it == CACHE.ggin.end() && !capturingNow() && prepareGoutGin(/*forceRescan=*/true))
    it = CACHE.ggin.find(WoutRow);
  if (it == CACHE.ggin.end()) return false;
  const dim3 grid(gx, gy, 1u);
  goutGin80I8K<<<grid, 256, SMEM_GOUT_GIN_I8, STREAM>>>(
      gatheredRow, it->second.w0, obRow, pair, gLnScale, gLnOffset,
      it->second.w1, WqCol, WbCol, qbCol, qkvgCol, biasCol, n, heads, stride, swapBias);
  return true;
#else
  (void)gatheredRow; (void)WoutRow; (void)obRow; (void)pair;
  (void)gLnScale; (void)gLnOffset; (void)WqCol; (void)WbCol; (void)qbCol;
  (void)qkvgCol; (void)biasCol; (void)n; (void)heads; (void)stride; (void)swapBias;
  return false;
#endif
}
#else
;
#endif

LF_ONCE_P bool tryRunGoutTrans(const half* gathered, const half* Wout, const float* ob, float* pair,
                            const float* lnScale, const float* lnOffset, const half* W1, const half* W2,
                            int n, size_t r0Chunk, size_t rowsChunk, int I,
                            const float* hScale = nullptr, const float* hOffset = nullptr,
                            const half* Wh = nullptr, float* hOut = nullptr)
#if LF_BODY_P
{
#if LF_PAIRFUSE80_I8_TRANS_ON && !LF_REG_STAGES
  if (!enabled() || (I & 63) != 0 || !fitsSmem(SMEM_GOUT_TRANS_I8)) return false;
  if (!prepareGoutTrans()) return false;
  auto key = std::make_tuple(Wout, W1, W2, I);
  auto it = CACHE.trans.find(key);
#if LF_PAIRFUSE80_I8_TRANS_USES_V2
  if (transUsesV2() && it == CACHE.trans.end() && !capturingNow() && prepareGoutTrans(/*forceRescan=*/true))
    it = CACHE.trans.find(key);
#endif
  if (it == CACHE.trans.end()) return false;
#if LF_PAIRFUSE80_I8_TRANS_M128_ON
  const unsigned gx128 = (unsigned)((n + 7) / 8), gy128 = (unsigned)((rowsChunk + 15) / 16);
  const int npTrans = (n + 7) & ~7;
  const int ccM = ccOf();
  const bool m128CardOk = (m128AmpereOn() && ccM >= 80 && ccM < 89) ||
                          (LF_PAIRFUSE80_I8_SM89 && ccM == 89 && m128TransSm89());
  // The transition can run on a short final row chunk even for a large square.
  if (m128CardOk && CACHE.transM128Ok && fitsSmem(SMEM_GOUT_TRANS_I8_M128) &&
      m128PairWavesOk(npTrans) && m128WavesOk((size_t)gx128 * gy128)) {
    const dim3 grid128(gx128, gy128, 1u);
#if LF_PAIRFUSE80_I8_TRANS_HEADS
    if (hOut && hScale && hOffset && Wh) {
      goutTrans80I8M128K<16><<<grid128, 256, SMEM_GOUT_TRANS_I8_M128, STREAM>>>(
          gathered, it->second.w0, ob, pair, lnScale, lnOffset, it->second.w1, W1, W2,
          n, r0Chunk, rowsChunk, I, hScale, hOffset, Wh, hOut);
    } else
#else
    (void)hScale; (void)hOffset; (void)Wh; (void)hOut;
#endif
    {
      goutTrans80I8M128K<0><<<grid128, 256, SMEM_GOUT_TRANS_I8_M128, STREAM>>>(
          gathered, it->second.w0, ob, pair, lnScale, lnOffset, it->second.w1, W1, W2,
          n, r0Chunk, rowsChunk, I);
    }
    return true;
  }
#endif
  const dim3 grid((unsigned)((n + 7) / 8), (unsigned)((rowsChunk + 7) / 8), 1u);
#if LF_PAIRFUSE80_I8_TRANS_HEADS
  if (hOut && hScale && hOffset && Wh) {
    goutTrans80I8K<16><<<grid, 128, SMEM_GOUT_TRANS_I8, STREAM>>>(
        gathered, it->second.w0, ob, pair, lnScale, lnOffset, it->second.w1, W1, W2,
        n, r0Chunk, rowsChunk, I, hScale, hOffset, Wh, hOut);
  } else
#else
  (void)hScale; (void)hOffset; (void)Wh; (void)hOut;
#endif
  {
    goutTrans80I8K<0><<<grid, 128, SMEM_GOUT_TRANS_I8, STREAM>>>(
        gathered, it->second.w0, ob, pair, lnScale, lnOffset, it->second.w1, W1, W2,
        n, r0Chunk, rowsChunk, I);
  }
  return true;
#else
  (void)gathered; (void)Wout; (void)ob; (void)pair;
  (void)lnScale; (void)lnOffset; (void)W1; (void)W2;
  (void)n; (void)r0Chunk; (void)rowsChunk; (void)I;
  (void)hScale; (void)hOffset; (void)Wh; (void)hOut;
  return false;
#endif
}
#else
;
#endif

#endif  // LF_PAIRFUSE80_I8_STANDALONE
}  // namespace pairfuse80_i8
