// diffi8.cuh - Ampere (sm_80..sm_88) INT8 IMMA (--fp8) diffusion token-transformer GEMM & fused SwiGLU engine.
//
// On Ampere (A100-40GB 624 TOPS INT8 / A30-24GB 330 TOPS INT8 / sm_86), --fp8 activates INT8 tensor cores
// (mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32) for the trunk's pair track, while diffusion ran 100% FP16
// (60.5-68.3% of diffusion time in QKVg, Out, glu80::upK SwiGLU, and Down).
//
// Design:
//   - Per-row dynamic activation quantization (int8, 127 / row_absmax, zero clipping) fused directly into
//     gatedAddAdaLnSamples80I8K (zero extra launch for QKVg b=1..23 & SwiGLU Up, halving AdaLN output store bytes)
//     plus a zero-SMEM 1-warp/row vectorized quantRowI8K for Out, Down, and non-5-sample / b=0 fallback.
//   - Per-column static weight quantization ([N][K] int8 + [N] float invScale, 127 / col_absmax) packed once
//     outside CUDA graph capture via keptMalloc (CaptureRelaxed) and freed in FORGET_HOOKS via lfFree.
//   - Zero-bank-conflict XOR-swizzled BK=64 SMEM ring (ST=4 64 KB on 164 KB A100/A30, ST=3 48 KB on 100 KB sm_86),
//     precomputed SMEM base addresses with constant +1024 B immediate ldmatrix strides, cross-k32 ldsm4 overlap,
//     exact int32 accumulation with int32 -> float dequantization (float cast exact up to 2^24, i.e. K <= 1040; rare sums > 2^24 at K=1536 round in the cast), and coalesced 16-byte uint4 stores.
//   - Straggler-aware SM wave selector across 128x128 (8w), 128x64 (4w), and 64x64 (4w) tiles.
//   - See eligibleForFold and active for the Ampere and Ada gates, including direct scratch.
//     Boltz-2 (anyUp) keeps QKVg in exact FP16 (matching Hopper/Blackwell). Opt-out: --define=LF_DIFF_I8_SM80=0.
#pragma once
#include "kshard.h"
#include <cstdint>
#include <map>
#include <string>
#include <tuple>
#include <algorithm>
#include "common.cuh"

#ifndef LF_DIFF_I8_SM80
#define LF_DIFF_I8_SM80 1
#endif
#ifndef LF_DIFF_I8_SM89
#define LF_DIFF_I8_SM89 1
#endif
// #1139. Ada OpenBind-0 under --approx, with QKVg still in FP16 by default.
// An explicit LF_DIFF_E8_OB0_SM89=1 selects the E4M3 experiment instead.
#ifndef LF_DIFF_I8_ADA_APPROX_OB0
#define LF_DIFF_I8_ADA_APPROX_OB0 1   // FoldBench on an L40S, six seeds, against 16 bits: DockQ x100 +0.21 [-0.51, +1.00], ligand success +5.4 [+1.6, +9.7]
#endif
// On Ada (sm_89), keep QKVg in exact FP16 by default when LF_DIFF_I8_SM89=1 (running Out,
// SwiGLU Up, and Down in INT8 IMMA). Ablation across 6 complexes x 2 seeds showed V/G INT8 was the
// dominant drift source on OpenBind-0 and Protenix-2; keeping QKVg in FP16 cuts RMSD drift 39-60%
// while staying faster than LF_DIFF_ADA_FP8. Set LF_DIFF_I8_SM89_QKV=1 to restore QKVg/VG INT8.
#ifndef LF_DIFF_I8_SM89_QKV
#define LF_DIFF_I8_SM89_QKV 0
#endif
// Optional mixed-schedule exception for ffwTransition2 alone. On Ada,
// also request LF_DIFF_LOW16_SM89=1 or set a positive LF_DIFF_LOW16_LEVEL.
#ifndef LF_DIFF_LOW16_KEEP_DOWN_I8
#define LF_DIFF_LOW16_KEEP_DOWN_I8 0
#endif
#if LF_DIFF_LOW16_KEEP_DOWN_I8 != 0 && LF_DIFF_LOW16_KEEP_DOWN_I8 != 1
#error "LF_DIFF_LOW16_KEEP_DOWN_I8 must be 0 or 1"
#endif
#define LF_DIFF_I8_ARCH_OK (__CUDA_ARCH__ >= 800 && (__CUDA_ARCH__ < 890 || (LF_DIFF_I8_SM89 && __CUDA_ARCH__ == 890)))
// (Boltz-2 keeps Q and K in FP16 and runs V/G/Out/SwiGLU/Down in INT8 IMMA on sm_80..sm_88 --fp8, and passed FoldBench so. OpenBind-0's whole-INT8
//  denoiser missed the DockQ limit; this form of it is off until it is scored: LF_DIFF_I8_OB0_HYB=1)
#ifndef LF_DIFF_I8_BOLTZ2
#define LF_DIFF_I8_BOLTZ2 1
#endif
#ifndef LF_DIFF_I8_OB0_HYB
#define LF_DIFF_I8_OB0_HYB 1
#endif
// Opt-in switches for FoldBench / A100 evaluation of additional models on Ampere --fp8:
//   LF_DIFF_I8_RF3=1            : enable RosettaFold3 (full INT8 QKVg unless LF_DIFF_I8_RF3_HYB=1; auto-enables 0.1 A low16 on sm_80..sm_88 when LF_DIFF_LOW16_LEVEL < 0)
//   LF_DIFF_I8_RF3_HYB=1        : enable RosettaFold3 with Hybrid FP16 Q/K + INT8 V/G (auto-enables 0.1 A low16 on sm_80..sm_88 when LF_DIFF_LOW16_LEVEL < 0)
//   LF_DIFF_I8_MOL1=1           : enable Mol-1 (full INT8 QKVg unless LF_DIFF_I8_MOL1_HYB=1)
//   LF_DIFF_I8_MOL1_HYB=1       : enable Mol-1 with Hybrid FP16 Q/K + INT8 V/G
//   LF_DIFF_I8_OPENDDE_V2=1         : enable OpenDDE-v2 (full INT8 QKVg unless LF_DIFF_I8_OPENDDE_V2_HYB applies)
//   LF_DIFF_I8_OPENDDE_V2_HYB=0|1|2 : default 0 (off); 1 = sm_80 (A100/A30) OpenDDE-v2 plain --fp8 only
//                                     (Hybrid FP16 Q/K + INT8 V/G; excludes --approx and sm_86/sm_87/sm_89);
//                                     2 = explicit wider Ampere (sm_80..sm_88) OpenDDE-v2 --fp8 (incl. sm_86/sm_87 & --approx)
//   LF_DIFF_I8_ALL=1|2          : enable all non-Chai-1 models (1 = full INT8 except Boltz-2/OB0; 2 = Hybrid FP16 Q/K on newly enabled)
#ifndef LF_DIFF_I8_RF3
#define LF_DIFF_I8_RF3 0
#endif
#ifndef LF_DIFF_I8_RF3_HYB
#define LF_DIFF_I8_RF3_HYB 0
#endif
#ifndef LF_DIFF_I8_MOL1
#define LF_DIFF_I8_MOL1 0
#endif
#ifndef LF_DIFF_I8_MOL1_HYB
#define LF_DIFF_I8_MOL1_HYB 0
#endif
#ifndef LF_DIFF_I8_OPENDDE_V2
#define LF_DIFF_I8_OPENDDE_V2 0
#endif
#ifndef LF_DIFF_I8_OPENDDE_V2_HYB
#define LF_DIFF_I8_OPENDDE_V2_HYB 0
#endif
#if LF_DIFF_I8_OPENDDE_V2_HYB < 0 || LF_DIFF_I8_OPENDDE_V2_HYB > 2
#error "LF_DIFF_I8_OPENDDE_V2_HYB must be 0 (off), 1 (sm_80 plain --fp8), or 2 (wider Ampere --fp8)"
#endif
#ifndef LF_DIFF_I8_ALL
#define LF_DIFF_I8_ALL 0
#endif
// Opt-in consumer-Ada (sm_89) --fp8 --approx fix: let prepared INT8 IMMA (660 TOPS) take
// precedence over E4M3 cuBLASLt (330 TFLOPS) on Out and atomic Up+Down FFN pairs while
// keeping diffE8Lt() intact for FG2R48_E8 and fallback safety.
//   0 (default): off (0/0 SASS invariance)
//   1          : Boltz-2 (existing DIFF_I8_ADA_APPROX models)
//   2          : Boltz-2 + Mol-1/OpenDDE hybrid (keeps qkv8, upgrades Out/Up/Down to INT8)
#ifndef LF_DIFF_I8_ADA_APPROX_FIX
#define LF_DIFF_I8_ADA_APPROX_FIX 0
#endif
#if LF_DIFF_I8_ADA_APPROX_FIX < 0 || LF_DIFF_I8_ADA_APPROX_FIX > 2
#error "LF_DIFF_I8_ADA_APPROX_FIX must be 0 (off), 1 (boltz2), or 2 (+mol1/opendde)"
#endif

#ifndef LF_DIFF_I8_V2
#define LF_DIFF_I8_V2 1
#endif

// Opt-in (default OFF) zero-SMEM in-warp 256-point Walsh-Hadamard rotated INT8 diffusion quantizer
// & weight packer (see af3/src/bean/diffi8_had256.bean). Exact orthogonal identity (X H_256)(H_256^T W) = X W
// slashes INT8 error 1.8x-5.7x across Q/K/V/G, Out, SwiGLU Up, and Down (matching the full 768x768 random
// orthogonal ceiling) and fuses Q,K,V,G into one INT8 IMMA GEMM (eliminating FP16 Q,K cublasGemmEx and
// AdaLN DUAL_OUT writes). Active only when K % 256 == 0.
#ifndef LF_DIFF_I8_HAD256
#define LF_DIFF_I8_HAD256 0
#endif

namespace diffi8 {

#define DI8_DEV __device__ __forceinline__

DI8_DEV uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DI8_DEV int sw64(int row, int c16) { return (row << 6) + ((c16 ^ ((row >> 1) & 3)) << 4); }
DI8_DEV uint32_t packH2(float lo, float hi) {
  __half2 v = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&v);
}
DI8_DEV uint32_t q4f(float a, float b, float c, float d, float s) {
  auto rb = [](float v) { return __float_as_uint(v + 12582912.f) & 255u; };
  return rb(a * s) | (rb(b * s) << 8) | (rb(c * s) << 16) | (rb(d * s) << 24);
}

// Keep the integer data zero on an invalid row or column, but preserve its
// nonfinite status through dequantization so watchStore requests a retry.
// A cached bad weight column must signal again on every use, including replay.
DI8_DEV float storedScale(float mx, bool ok, bool bad) {
  return bad ? __int_as_float(0x7fc00000) : (ok ? mx * (1.f / 127.f) : 0.f);
}

// Signless IEEE bits sort by magnitude, with every Inf and NaN above all
// finite values. Return +Inf for either so a later fmaxf cannot drop a NaN.
DI8_DEV unsigned warpMaxBits(unsigned bits) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  return __reduce_max_sync(0xffffffffu, bits);
#else
#pragma unroll
  for (int o = 16; o; o >>= 1) bits = max(bits, __shfl_xor_sync(0xffffffffu, bits, o));
  return bits;
#endif
}
DI8_DEV float warpMaxHalfBits(unsigned bits) {
  const unsigned peak = min(warpMaxBits(bits), 0x7c00u);
  return __half2float(__ushort_as_half((unsigned short)peak));
}
DI8_DEV float warpMaxHalfPair(__half2 pair) {
  const unsigned lo = __half_as_ushort(__low2half(pair)) & 0x7fffu;
  const unsigned hi = __half_as_ushort(__high2half(pair)) & 0x7fffu;
  return warpMaxHalfBits(max(lo, hi));
}
DI8_DEV float warpMaxAbs8(const float* lo, const float* hi) {
  unsigned bits = 0u;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    bits = max(bits, __float_as_uint(lo[i]) & 0x7fffffffu);
    bits = max(bits, __float_as_uint(hi[i]) & 0x7fffffffu);
  }
  return __uint_as_float(min(warpMaxBits(bits), 0x7f800000u));
}

#if LF_DIFF_I8_HAD256
// Exact in-warp orthonormal 256-point Walsh-Hadamard Transform: y = (1/16) * H_256 * x (0 B SMEM, 0 barriers).
// Layout A (lane8): lane in 0..31 holds 8 consecutive elements [lane*8 + 0..7].
DI8_DEV void wht256_lane8(float (&v)[8], int lane) {
  auto bf = [](float& a, float& b) { const float t = a + b; b = a - b; a = t; };
  bf(v[0], v[1]); bf(v[2], v[3]); bf(v[4], v[5]); bf(v[6], v[7]);
  bf(v[0], v[2]); bf(v[1], v[3]); bf(v[4], v[6]); bf(v[5], v[7]);
  bf(v[0], v[4]); bf(v[1], v[5]); bf(v[2], v[6]); bf(v[3], v[7]);
#pragma unroll
  for (int mask = 1; mask <= 16; mask <<= 1) {
    const bool hi = (lane & mask) != 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float o = __shfl_xor_sync(0xffffffffu, v[j], mask);
      v[j] = hi ? (o - v[j]) : (v[j] + o);
    }
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) v[j] *= 0.0625f;
}

// Layout A-H2 (lane8 half2): 2x fewer SHFL.BFLY + half2 arithmetic, scaling by 0.5 at stages 0, 1, 4, 6
// (total 1/16, safe for normal rows; extreme |x| overflow or tiny <1e-2 rows retry in FP32 via quantRowHadF32Cold).
DI8_DEV void wht256_lane8_h2(uint4& u, int lane) {
  __half2 h[4] = {
    *reinterpret_cast<__half2*>(&u.x), *reinterpret_cast<__half2*>(&u.y),
    *reinterpret_cast<__half2*>(&u.z), *reinterpret_cast<__half2*>(&u.w)
  };
  const __half2 s_pm = __halves2half2(__float2half(0.5f), __float2half(-0.5f));
  const __half2 s_hlf = __float2half2_rn(0.5f);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const __half2 sw = __hmul2(__lowhigh2highlow(h[j]), s_hlf);
    h[j] = __hfma2(h[j], s_pm, sw);
  }
  auto bf2 = [](__half2& a, __half2& b) { const __half2 t = __hadd2(a, b); b = __hsub2(a, b); a = t; };
  bf2(h[0], h[1]); bf2(h[2], h[3]);
#pragma unroll
  for (int j = 0; j < 4; ++j) h[j] = __hmul2(h[j], s_hlf);
  bf2(h[0], h[2]); bf2(h[1], h[3]);
#pragma unroll
  for (int mask = 1; mask <= 16; mask <<= 1) {
    const __half2 sgn = (lane & mask) ? __float2half2_rn(-1.f) : __float2half2_rn(1.f);
    const bool do_hlf = (mask == 2 || mask == 8);
    const __half2 sc = do_hlf ? __hmul2(sgn, s_hlf) : sgn;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t raw = *reinterpret_cast<uint32_t*>(&h[j]);
      const uint32_t peer_raw = __shfl_xor_sync(0xffffffffu, raw, mask);
      const __half2 peer = *reinterpret_cast<const __half2*>(&peer_raw);
      h[j] = __hfma2(h[j], sc, do_hlf ? __hmul2(peer, s_hlf) : peer);
    }
  }
  u.x = *reinterpret_cast<uint32_t*>(&h[0]); u.y = *reinterpret_cast<uint32_t*>(&h[1]);
  u.z = *reinterpret_cast<uint32_t*>(&h[2]); u.w = *reinterpret_cast<uint32_t*>(&h[3]);
}

// Cold FP32 Had256 fallback for extreme-magnitude (FP16 overflow), tiny (<1e-2), or non-finite rows.
static __device__ __noinline__ void quantRowHadF32Cold(const uint4* __restrict__ xr, int8_t* __restrict__ out8,
                                                float* __restrict__ outSc, int row, int K, int lane) {
  const int n8 = K >> 3;
  float mx = 0.f, chk = 0.f;
  for (int i = lane; i < n8; i += 32) {
    const uint4 v = xr[i];
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
    float fv[8] = { f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y };
    wht256_lane8(fv, lane);
#pragma unroll
    for (int j = 0; j < 8; ++j) { chk += fv[j]; mx = fmaxf(mx, fabsf(fv[j])); }
  }
  const int bad = __any_sync(0xffffffffu, !isfinite(chk));
#pragma unroll
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  const bool ok = (!bad && mx > 1e-30f && isfinite(mx));
  const float qSc = ok ? (127.f / mx) : 0.f;
  if (lane == 0) outSc[row] = storedScale(mx, ok, bad);
  uint2* or8 = reinterpret_cast<uint2*>(out8 + (size_t)row * K);
  for (int i = lane; i < n8; i += 32) {
    uint2 q = make_uint2(0u, 0u);
    if (ok) {
      const uint4 v = xr[i];
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
      const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
      const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
      float fv[8] = { f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y };
      wht256_lane8(fv, lane);
      q.x = q4f(fv[0], fv[1], fv[2], fv[3], qSc);
      q.y = q4f(fv[4], fv[5], fv[6], fv[7], qSc);
    }
    or8[i] = q;
  }
}

// Layout B (samples4x2): lane in 0..31 holds h=0 -> [lane*4 + 0..3], h=1 -> [128 + lane*4 + 0..3].
// Keep physical masks in order 1,2,...,128 as in lane8. The h bit is 128.
DI8_DEV void wht256_samples4x2(float (&o)[2][4], int lane) {
  auto bf = [](float& a, float& b) { const float t = a + b; b = a - b; a = t; };
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    bf(o[h][0], o[h][1]); bf(o[h][2], o[h][3]);
    bf(o[h][0], o[h][2]); bf(o[h][1], o[h][3]);
  }
#pragma unroll
  for (int mask = 1; mask <= 16; mask <<= 1) {
    const bool hi = (lane & mask) != 0;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float p = __shfl_xor_sync(0xffffffffu, o[h][j], mask);
        o[h][j] = hi ? (p - o[h][j]) : (o[h][j] + p);
      }
    }
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) bf(o[0][j], o[1][j]);
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int j = 0; j < 4; ++j) o[h][j] *= 0.0625f;
}

// Match the lane8 normalization tree. Each argument covers four channels.
// Add adjacent groups, then the two 128-channel halves, then masks 64..8.
DI8_DEV float sumSamples4x2(float lo, float hi) {
  lo += __shfl_xor_sync(0xffffffffu, lo, 1);
  hi += __shfl_xor_sync(0xffffffffu, hi, 1);
  float s = lo + hi;
#pragma unroll
  for (int mask = 16; mask >= 2; mask >>= 1)
    s += __shfl_xor_sync(0xffffffffu, s, mask);
  return s;
}

// Layout C (cta256): 256 threads/CTA, tid in 0..255 holds 1 element of the 256-block; sW[256] in SMEM.
DI8_DEV float wht256_cta256(float val, int tid, float* sW) {
  const int lane = tid & 31;
#pragma unroll
  for (int mask = 1; mask <= 16; mask <<= 1) {
    const float o = __shfl_xor_sync(0xffffffffu, val, mask);
    val = (lane & mask) ? (o - val) : (val + o);
  }
  sW[tid] = val;
  __syncthreads();
#pragma unroll
  for (int mask = 32; mask <= 128; mask <<= 1) {
    const float o = sW[tid ^ mask];
    __syncthreads();
    val = (tid & mask) ? (o - val) : (val + o);
    sW[tid] = val;
    __syncthreads();
  }
  return val * 0.0625f;
}
#endif

#if defined(__CUDA_ARCH__) && LF_DIFF_I8_ARCH_OK
DI8_DEV void cp16(uint32_t dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
DI8_DEV void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> DI8_DEV void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
DI8_DEV void ldsm4(uint32_t (&r)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
DI8_DEV void mmaS8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#else
DI8_DEV void cp16(uint32_t, const void*, bool) { __trap(); }
DI8_DEV void cp_commit() {}
template <int N> DI8_DEV void cp_wait() {}
DI8_DEV void ldsm4(uint32_t (&)[4], uint32_t) { __trap(); }
DI8_DEV void mmaS8(int (&)[4], const uint32_t (&)[4], uint32_t, uint32_t) { __trap(); }
#endif

// Zero-SMEM 1-warp/row (4 rows/CTA) FP16 -> per-row INT8 quantizer for K in {768, 1536}.
template <int K>
__global__ void __launch_bounds__(128)
quantRowI8K(const half* __restrict__ x, int8_t* __restrict__ out8, float* __restrict__ outSc, int rows)
#if LF_OWN_DIFF_TC
{
#if defined(__CUDA_ARCH__) && LF_DIFF_I8_ARCH_OK
  static_assert(K % 256 == 0, "K multiple of 256");
  constexpr int VECS = K / 256;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp;
  if (row >= rows) return;
  const uint4* xr = reinterpret_cast<const uint4*>(x + (size_t)row * K);
#if LF_DIFF_I8_HAD256
  uint4 v[VECS];
  __half2 mx2 = __float2half2_rn(0.f);
  __half2 chk = __float2half2_rn(0.f);
#pragma unroll
  for (int i = 0; i < VECS; ++i) {
    v[i] = xr[i * 32 + lane];
    wht256_lane8_h2(v[i], lane);
    const __half2 h0 = *reinterpret_cast<const __half2*>(&v[i].x);
    const __half2 h1 = *reinterpret_cast<const __half2*>(&v[i].y);
    const __half2 h2 = *reinterpret_cast<const __half2*>(&v[i].z);
    const __half2 h3 = *reinterpret_cast<const __half2*>(&v[i].w);
    chk = __hadd2(chk, __hadd2(__hadd2(h0, h1), __hadd2(h2, h3)));
    mx2 = __hmax2(mx2, __hmax2(__hmax2(__habs2(h0), __habs2(h1)), __hmax2(__habs2(h2), __habs2(h3))));
  }
  const float2 cf = __half22float2(chk);
  float mx = fmaxf(__low2float(mx2), __high2float(mx2));
#pragma unroll
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  // A nonzero half subnormal can vanish in the first 0.5x butterfly.
  // Retry a rounded zero as well. Genuine zero rows retain scale and bytes 0.
  if (__any_sync(0xffffffffu, !isfinite(cf.x + cf.y)) || mx < 1e-2f) {
    quantRowHadF32Cold(xr, out8, outSc, row, K, lane);
    return;
  }
  const bool ok = (mx > 1e-30f && isfinite(mx));
  const float qSc = ok ? (127.f / mx) : 0.f;
  if (lane == 0) outSc[row] = ok ? (mx * (1.f / 127.f)) : 0.f;
  uint2* or8 = reinterpret_cast<uint2*>(out8 + (size_t)row * K);
#pragma unroll
  for (int i = 0; i < VECS; ++i) {
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v[i].x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v[i].y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v[i].z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&v[i].w));
    uint2 q;
    q.x = ok ? q4f(f0.x, f0.y, f1.x, f1.y, qSc) : 0u;
    q.y = ok ? q4f(f2.x, f2.y, f3.x, f3.y, qSc) : 0u;
    or8[i * 32 + lane] = q;
  }
#else
  uint4 v[VECS];
  __half2 mx2 = __float2half2_rn(0.f);
#pragma unroll
  for (int i = 0; i < VECS; ++i) {
    v[i] = xr[i * 32 + lane];
    const __half2 h0 = __habs2(*reinterpret_cast<const __half2*>(&v[i].x));
    const __half2 h1 = __habs2(*reinterpret_cast<const __half2*>(&v[i].y));
    const __half2 h2 = __habs2(*reinterpret_cast<const __half2*>(&v[i].z));
    const __half2 h3 = __habs2(*reinterpret_cast<const __half2*>(&v[i].w));
    mx2 = __hmax2_nan(mx2, __hmax2_nan(__hmax2_nan(h0, h1), __hmax2_nan(h2, h3)));
  }
  const float mx = warpMaxHalfPair(mx2);
  const bool ok = (mx > 1e-30f && isfinite(mx));
  const float qSc = ok ? (127.f / mx) : 0.f;
  if (lane == 0) outSc[row] = storedScale(mx, ok, !isfinite(mx));
  uint2* or8 = reinterpret_cast<uint2*>(out8 + (size_t)row * K);
#pragma unroll
  for (int i = 0; i < VECS; ++i) {
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v[i].x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v[i].y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v[i].z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&v[i].w));
    uint2 q;
    q.x = ok ? q4f(f0.x, f0.y, f1.x, f1.y, qSc) : 0u;
    q.y = ok ? q4f(f2.x, f2.y, f3.x, f3.y, qSc) : 0u;
    or8[i * 32 + lane] = q;
  }
#endif
#else
  (void)x; (void)out8; (void)outSc; (void)rows; __trap();
#endif
}
#else
;
#endif

// Generic 1-warp/row FP16 -> INT8 quantizer for any K a multiple of 64.
template <int = 0>
__global__ void __launch_bounds__(128)
quantRowI8GenK(const half* __restrict__ x, int8_t* __restrict__ out8, float* __restrict__ outSc, int rows, int K)
#if LF_OWN_DIFF_TC
{
#if defined(__CUDA_ARCH__) && LF_DIFF_I8_ARCH_OK
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp;
  if (row >= rows) return;
  const int n8 = K >> 3;
  const uint4* xr = reinterpret_cast<const uint4*>(x + (size_t)row * K);
#if LF_DIFF_I8_HAD256
  if ((K & 255) == 0) {
    float mx = 0.f;
    int bad = 0;
    for (int i = lane; i < n8; i += 32) {
      const uint4 v = xr[i];
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
      const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
      const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
      float fv[8] = { f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y };
      wht256_lane8(fv, lane);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        if (!isfinite(fv[j])) bad = 1;
        mx = fmaxf(mx, fabsf(fv[j]));
      }
    }
    bad = __any_sync(0xffffffffu, bad);
#pragma unroll
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    const bool ok = (!bad && mx > 1e-30f && isfinite(mx));
    const float qSc = ok ? (127.f / mx) : 0.f;
    if (lane == 0) outSc[row] = storedScale(mx, ok, bad);
    uint2* or8 = reinterpret_cast<uint2*>(out8 + (size_t)row * K);
    for (int i = lane; i < n8; i += 32) {
      uint2 q = make_uint2(0u, 0u);
      if (ok) {
        const uint4 v = xr[i];
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
        float fv[8] = { f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y };
        wht256_lane8(fv, lane);
        q.x = q4f(fv[0], fv[1], fv[2], fv[3], qSc);
        q.y = q4f(fv[4], fv[5], fv[6], fv[7], qSc);
      }
      or8[i] = q;
    }
    return;
  }
#endif
  __half2 mx2 = __float2half2_rn(0.f);
  for (int i = lane; i < n8; i += 32) {
    const uint4 v = xr[i];
    const __half2 h0 = __habs2(*reinterpret_cast<const __half2*>(&v.x));
    const __half2 h1 = __habs2(*reinterpret_cast<const __half2*>(&v.y));
    const __half2 h2 = __habs2(*reinterpret_cast<const __half2*>(&v.z));
    const __half2 h3 = __habs2(*reinterpret_cast<const __half2*>(&v.w));
    mx2 = __hmax2_nan(mx2, __hmax2_nan(__hmax2_nan(h0, h1), __hmax2_nan(h2, h3)));
  }
  const float mx = warpMaxHalfPair(mx2);
  const bool ok = (mx > 1e-30f && isfinite(mx));
  const float qSc = ok ? (127.f / mx) : 0.f;
  if (lane == 0) outSc[row] = storedScale(mx, ok, !isfinite(mx));
  uint2* or8 = reinterpret_cast<uint2*>(out8 + (size_t)row * K);
  for (int i = lane; i < n8; i += 32) {
    const uint4 v = xr[i];
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
    uint2 q;
    q.x = ok ? q4f(f0.x, f0.y, f1.x, f1.y, qSc) : 0u;
    q.y = ok ? q4f(f2.x, f2.y, f3.x, f3.y, qSc) : 0u;
    or8[i] = q;
  }
#else
  (void)x; (void)out8; (void)outSc; (void)rows; (void)K; __trap();
#endif
}
#else
;
#endif

// One-time weight packer helper: transforms a single column W[:, col] (stride ldW) into wq[n, :] + wSc[n].
// When LF_DIFF_I8_HAD256 && (K % 256 == 0), applies block-diagonal orthonormal H_256 along K (2 passes, 0 B spills).
DI8_DEV void packColI8Impl(const half* __restrict__ W, int8_t* __restrict__ dst, float* __restrict__ wSc,
                           int K, int ldW, int col, int n) {
  const int tid = threadIdx.x;
  __shared__ float sm[8];
#if LF_DIFF_I8_HAD256
  __shared__ float sW[256];
  __shared__ int sBad;
  if ((K & 255) == 0) {
    if (tid == 0) sBad = 0;
    __syncthreads();
    float mx = 0.f;
    int bad = 0;
    for (int k0 = 0; k0 < K; k0 += 256) {
      const float v = wht256_cta256(__half2float(W[(size_t)(k0 + tid) * ldW + col]), tid, sW);
      if (!isfinite(v)) bad = 1;
      mx = fmaxf(mx, fabsf(v));
    }
    if (__any_sync(0xffffffffu, bad) && (tid & 31) == 0) atomicOr(&sBad, 1);
#pragma unroll
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((tid & 31) == 0) sm[tid >> 5] = mx;
    __syncthreads();
    if (tid < 32) {
      float v = (tid < 8) ? sm[tid] : 0.f;
#pragma unroll
      for (int o = 4; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
      if (tid == 0) sm[0] = v;
    }
    __syncthreads();
    const float rmx = sm[0];
    const bool ok = (!sBad && rmx > 1e-30f && isfinite(rmx));
    const float qSc = ok ? (127.f / rmx) : 0.f;
    if (tid == 0) wSc[n] = storedScale(rmx, ok, sBad);
    for (int k0 = 0; k0 < K; k0 += 256) {
      if (ok) {
        const float v = wht256_cta256(__half2float(W[(size_t)(k0 + tid) * ldW + col]), tid, sW);
        dst[k0 + tid] = (int8_t)__float2int_rn(v * qSc);
      } else {
        dst[k0 + tid] = (int8_t)0;
      }
    }
    return;
  }
#endif
  unsigned bits = 0u;
  for (int k = tid; k < K; k += 256)
    bits = max(bits, __half_as_ushort(W[(size_t)k * ldW + col]) & 0x7fffu);
  const float mx = warpMaxHalfBits(bits);
  if ((tid & 31) == 0) sm[tid >> 5] = mx;
  __syncthreads();
  if (tid < 32) {
    float v = (tid < 8) ? sm[tid] : 0.f;
#pragma unroll
    for (int o = 4; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    if (tid == 0) sm[0] = v;
  }
  __syncthreads();
  const float rmx = sm[0];
  const bool ok = (rmx > 1e-30f && isfinite(rmx));
  const float qSc = ok ? (127.f / rmx) : 0.f;
  if (tid == 0) wSc[n] = storedScale(rmx, ok, !isfinite(rmx));
  for (int k = tid; k < K; k += 256) {
    dst[k] = ok ? (int8_t)__float2int_rn(__half2float(W[(size_t)k * ldW + col]) * qSc) : (int8_t)0;
  }
}

// One-time weight packer: W [K][N] row-major half -> wq [N][K] int8 + wSc [N] float (invScale = colMax / 127).
// When SWIGLU=true (N = 2*I), interleaves 32 columns of W1a and the matching 32 columns of W1b per 64-col warp slice.
template <bool SWIGLU>
__global__ void __launch_bounds__(256)
packWeightI8K(const half* __restrict__ W, int8_t* __restrict__ wq, float* __restrict__ wSc, int K, int N, int I)
#if LF_OWN_DIFF_TC
{
#if defined(__CUDA_ARCH__) && LF_DIFF_I8_ARCH_OK
  const int n = blockIdx.x;
  if (n >= N) return;
  int col = n;
  if constexpr (SWIGLU) {
    const int tile = n / 128, wcol = (n % 128) / 64, r = n % 64;
    const int h = tile * 64 + wcol * 32 + (r & 31);
    col = (r < 32) ? h : (I + h);
  }
  packColI8Impl(W, wq + (size_t)n * K, wSc, K, N, col, n);
#else
  (void)W; (void)wq; (void)wSc; (void)K; (void)N; (void)I; __trap();
#endif
}
#else
;
#endif

#if LF_DIFF_I8_V2
// One-time weight packer for Boltz-2 3-branch SwiGLU (N = 3*I): interleaves 32 cols of a, 32 cols of b, 32 cols of u
// per 96-column warp slice so each warp computes silu(a)*b*u purely in registers without writing wide[M, 3*I].
__global__ void __launch_bounds__(256)
packWeightI8_3K(const half* __restrict__ W, int8_t* __restrict__ wq, float* __restrict__ wSc, int K, int N, int I)
#if LF_OWN_DIFF_TC
{
#if defined(__CUDA_ARCH__) && LF_DIFF_I8_ARCH_OK
  const int n = blockIdx.x;
  if (n >= N) return;
  const int tile = n / 96, r = n % 96;
  const int branch = r / 32, h = tile * 32 + (r & 31);
  const int col = branch * I + h;
  packColI8Impl(W, wq + (size_t)n * K, wSc, K, N, col, n);
#else
  (void)W; (void)wq; (void)wSc; (void)K; (void)N; (void)I; __trap();
#endif
}
#else
;
#endif

// One-time weight packer for a contiguous column slice [colOff .. colOff + N) of W [K][ldW] row-major half
// (used for Boltz-2 Hybrid QKVg: Q,K stay exact FP16 while V,G [2*Wd .. 4*Wd) run in INT8 IMMA).
__global__ void __launch_bounds__(256)
packWeightI8SliceK(const half* __restrict__ W, int8_t* __restrict__ wq, float* __restrict__ wSc,
                   int K, int ldW, int colOff, int N)
#if LF_OWN_DIFF_TC
{
#if defined(__CUDA_ARCH__) && LF_DIFF_I8_ARCH_OK
  const int n = blockIdx.x;
  if (n >= N) return;
  packColI8Impl(W, wq + (size_t)n * K, wSc, K, ldW, colOff + n, n);
#else
  (void)W; (void)wq; (void)wSc; (void)K; (void)ldW; (void)colOff; (void)N; __trap();
#endif
}
#else
;
#endif
#endif

// Check only the halves that reach live output rows. A rounded Inf can turn the
// entire row into zero when the next projection quantizes it (quantRowI8K).
DI8_DEV uint32_t halfExponentCarry(uint32_t h) {
  return (h & 0x7c007c00u) + 0x04000400u;  // exponent 31 sets the sign bit in either half
}
DI8_DEV uint4 watchStore(uint4 v, uint32_t& bad) {
  bad |= halfExponentCarry(v.x) | halfExponentCarry(v.y) | halfExponentCarry(v.z) | halfExponentCarry(v.w);
  return v;
}

// Unified Ampere INT8 IMMA GEMM (SWIGLU=false) and fused 2-branch SwiGLU Up (SWIGLU=true).
// Zero-bank-conflict BK=64 sw64 ring, precomputed u32 SMEM bases, +1024 B constant ldmatrix strides, cross-k32 overlap.
template <int BM, int BN, int WM, int WN, int ST, bool SWIGLU, int MINB>
__global__ void __launch_bounds__(WM * WN * 32, MINB)
diffI8K(const int8_t* __restrict__ x, const float* __restrict__ xSc,
        const int8_t* __restrict__ wt, const float* __restrict__ wSc,
        half* __restrict__ out, int rows, int K, int N, int ldy, float alpha, unsigned* ovf)
#if LF_OWN_DIFF_TC
{
#if defined(__CUDA_ARCH__) && LF_DIFF_I8_ARCH_OK
  constexpr int BK = 64, NTHR = WM * WN * 32;
  constexpr uint32_t STAGE_BYTES = (uint32_t)((BM + BN) * BK);
  constexpr uint32_t RING_BYTES = (uint32_t)ST * STAGE_BYTES;
  constexpr int WARP_M = BM / WM, WARP_N = BN / WN;
  constexpr int MI = WARP_M / 16, NJ = WARP_N / 8;
  constexpr int NP = ((BM + BN) * 4) / NTHR;
  static_assert(WARP_M % 16 == 0 && WARP_N % 16 == 0, "warp tile multiples");
  static_assert(!SWIGLU || WARP_N == 64, "SwiGLU pairs 32a + 32b per warp");
  static_assert(((BM + BN) * 4) % NTHR == 0, "exact cp.async pieces");

  extern __shared__ __align__(16) uint8_t smem[];
  const uint32_t smBase = su32(smem);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp % WM, wn = warp / WM;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN, kc = K >> 6;
  const int c16 = tid & 3;
  uint32_t smDst[NP];
  const int8_t* gPtr[NP];
  bool valid[NP];
#pragma unroll
  for (int p = 0; p < NP; ++p) {
    const int piece = tid + NTHR * p, row = piece >> 2;
    smDst[p] = smBase + (uint32_t)sw64(row, c16);
    if (row < BM) {
      const int r = m0 + row;
      valid[p] = (r < rows);
      gPtr[p] = x + (size_t)(valid[p] ? r : 0) * K + (c16 << 4);
    } else {
      valid[p] = true;
      gPtr[p] = wt + (size_t)(n0 + row - BM) * K + (c16 << 4);
    }
  }
  uint32_t wrOff = 0u, rdOff = 0u;
  auto issueNext = [&]() {
#pragma unroll
    for (int p = 0; p < NP; ++p) {
      cp16(smDst[p] + wrOff, gPtr[p], valid[p]);
      gPtr[p] += BK;
    }
    wrOff += STAGE_BYTES;
    if (wrOff == RING_BYTES) wrOff = 0u;
  };

  int acc[MI][NJ][4];
#pragma unroll
  for (int i = 0; i < MI; ++i)
#pragma unroll
    for (int j = 0; j < NJ; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[i][j][e] = 0;

  const int aRow0 = wm * WARP_M + (lane & 15), aC16 = (lane >> 4);
  const int bRow0 = wn * WARP_N + (lane & 7) + ((lane >> 4) << 3), bC16 = ((lane >> 3) & 1);
  // ((row + 16) >> 1) & 3 == (row >> 1) & 3, so advancing by 16 rows in sw64 is an exact +1024 B immediate offset.
  const uint32_t aSm0 = smBase + (uint32_t)sw64(aRow0, aC16);
  const uint32_t aSm1 = smBase + (uint32_t)sw64(aRow0, 2 + aC16);
  const uint32_t bSm0 = smBase + (uint32_t)(BM * BK) + (uint32_t)sw64(bRow0, bC16);
  const uint32_t bSm1 = smBase + (uint32_t)(BM * BK) + (uint32_t)sw64(bRow0, 2 + bC16);

#pragma unroll
  for (int s = 0; s < ST - 1; ++s) { if (s < kc) issueNext(); cp_commit(); }
  for (int k = 0; k < kc; ++k) {
    cp_wait<ST - 2>();
    __syncthreads();
    if (k + ST - 1 < kc) issueNext();
    cp_commit();

    uint32_t a0[MI][4], a1[MI][4], b[2][4];
#pragma unroll
    for (int i = 0; i < MI; ++i) ldsm4(a0[i], aSm0 + rdOff + (uint32_t)(i * 1024));
    ldsm4(b[0], bSm0 + rdOff);
#pragma unroll
    for (int jj = 0; jj < NJ / 2; ++jj) {
      if (jj + 1 < NJ / 2) {
        ldsm4(b[(jj + 1) & 1], bSm0 + rdOff + (uint32_t)((jj + 1) * 1024));
      } else {
#pragma unroll
        for (int i = 0; i < MI; ++i) ldsm4(a1[i], aSm1 + rdOff + (uint32_t)(i * 1024));
        ldsm4(b[(jj + 1) & 1], bSm1 + rdOff);
      }
#pragma unroll
      for (int i = 0; i < MI; ++i) {
        mmaS8(acc[i][2 * jj], a0[i], b[jj & 1][0], b[jj & 1][1]);
        mmaS8(acc[i][2 * jj + 1], a0[i], b[jj & 1][2], b[jj & 1][3]);
      }
    }
    constexpr int B1_START = (NJ / 2) & 1;
#pragma unroll
    for (int jj = 0; jj < NJ / 2; ++jj) {
      const int cur = (B1_START + jj) & 1;
      if (jj + 1 < NJ / 2) ldsm4(b[cur ^ 1], bSm1 + rdOff + (uint32_t)((jj + 1) * 1024));
#pragma unroll
      for (int i = 0; i < MI; ++i) {
        mmaS8(acc[i][2 * jj], a1[i], b[cur][0], b[cur][1]);
        mmaS8(acc[i][2 * jj + 1], a1[i], b[cur][2], b[cur][3]);
      }
    }
    rdOff += STAGE_BYTES;
    if (rdOff == RING_BYTES) rdOff = 0u;
  }
  cp_wait<0>();
  __syncthreads();

  const int g = lane >> 2, q = 2 * (lane & 3);
  constexpr int OUT_W = SWIGLU ? (WARP_N / 2) : WARP_N;
  constexpr int LDO = OUT_W * 2 + 16;
  static_assert((size_t)(WM * WN) * 16 * LDO <= (size_t)RING_BYTES, "epilogue fits in SMEM ring");
  uint8_t* Os = smem + (size_t)warp * 16 * LDO;
  uint32_t bad = 0;

  if constexpr (SWIGLU) {
    float2 sa[4], sb[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int na = n0 + wn * 64 + j * 8 + q;
      sa[j] = *reinterpret_cast<const float2*>(wSc + na);
      sb[j] = *reinterpret_cast<const float2*>(wSc + na + 32);
    }
#pragma unroll
    for (int i = 0; i < MI; ++i) {
      const int r0 = m0 + wm * WARP_M + i * 16 + g;
      const float xs0 = (r0 < rows) ? xSc[r0] : 0.f;
      const float xs1 = (r0 + 8 < rows) ? xSc[r0 + 8] : 0.f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float a0_ = (float)acc[i][j][0] * (xs0 * sa[j].x);
        const float a1_ = (float)acc[i][j][1] * (xs0 * sa[j].y);
        const float a2_ = (float)acc[i][j][2] * (xs1 * sa[j].x);
        const float a3_ = (float)acc[i][j][3] * (xs1 * sa[j].y);
        const float b0_ = (float)acc[i][j + 4][0] * (xs0 * sb[j].x);
        const float b1_ = (float)acc[i][j + 4][1] * (xs0 * sb[j].y);
        const float b2_ = (float)acc[i][j + 4][2] * (xs1 * sb[j].x);
        const float b3_ = (float)acc[i][j + 4][3] * (xs1 * sb[j].y);
        *reinterpret_cast<uint32_t*>(Os + g * LDO + (j * 8 + q) * 2)       = packH2(a0_ * sigm(a0_) * b0_, a1_ * sigm(a1_) * b1_);
        *reinterpret_cast<uint32_t*>(Os + (g + 8) * LDO + (j * 8 + q) * 2) = packH2(a2_ * sigm(a2_) * b2_, a3_ * sigm(a3_) * b3_);
      }
      __syncwarp();
      const int rb = r0 - g;
      const int hc0 = blockIdx.x * (BN / 2) + wn * 32;
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int p = lane + k * 32, orow = p >> 2, oc = (p & 3) * 16;
        if (rb + orow < rows)
          *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(out) + ((size_t)(rb + orow) * ldy + hc0) * 2 + oc) =
              watchStore(*reinterpret_cast<const uint4*>(Os + orow * LDO + oc), bad);
      }
      __syncwarp();
    }
  } else {
    float2 sc[NJ];
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
      const float2 v = *reinterpret_cast<const float2*>(wSc + n0 + wn * WARP_N + j * 8 + q);
      sc[j] = make_float2(v.x * alpha, v.y * alpha);
    }
#pragma unroll
    for (int i = 0; i < MI; ++i) {
      const int r0 = m0 + wm * WARP_M + i * 16 + g;
      const float xs0 = (r0 < rows) ? xSc[r0] : 0.f;
      const float xs1 = (r0 + 8 < rows) ? xSc[r0 + 8] : 0.f;
#pragma unroll
      for (int j = 0; j < NJ; ++j) {
        const float y0 = (float)acc[i][j][0] * (xs0 * sc[j].x);
        const float y1 = (float)acc[i][j][1] * (xs0 * sc[j].y);
        const float y2 = (float)acc[i][j][2] * (xs1 * sc[j].x);
        const float y3 = (float)acc[i][j][3] * (xs1 * sc[j].y);
        *reinterpret_cast<uint32_t*>(Os + g * LDO + (j * 8 + q) * 2)       = packH2(y0, y1);
        *reinterpret_cast<uint32_t*>(Os + (g + 8) * LDO + (j * 8 + q) * 2) = packH2(y2, y3);
      }
      __syncwarp();
      const int rb = r0 - g;
      const int oc0 = n0 + wn * WARP_N;
      constexpr int CHUNKS_PER_ROW = OUT_W / 8;
      constexpr int ST_ITERS = (16 * CHUNKS_PER_ROW) / 32;
#pragma unroll
      for (int k = 0; k < ST_ITERS; ++k) {
        const int p = lane + k * 32, orow = p / CHUNKS_PER_ROW, oc = (p % CHUNKS_PER_ROW) * 16;
        if (rb + orow < rows)
          *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(out) + ((size_t)(rb + orow) * ldy + oc0) * 2 + oc) =
              watchStore(*reinterpret_cast<const uint4*>(Os + orow * LDO + oc), bad);
      }
      __syncwarp();
    }
  }
  if (bad & 0x80008000u) atomicExch(ovf, 1u);
#else
  (void)x; (void)xSc; (void)wt; (void)wSc; (void)out; (void)rows; (void)K; (void)N; (void)ldy; (void)alpha; (void)ovf;
  __trap();
#endif
}
#else
;
#endif

#if LF_DIFF_I8_V2
// Fused Ampere INT8 IMMA 3-branch SwiGLU Up for Boltz-2: gated [rows, I] = silu(X Wa) * (X Wb) * (X Wu).
// Eliminates the [rows, 3*I] FP16 intermediate (177-442 GB/fold) and 4,800 swigluK<true> launches per fold.
// 4 warps (BM=128, BN=96, WM=4, WN=1, WARP_M=32, WARP_N=96 = 32a+32b+32u), 0 B spills, STL=0, LDL=0.
template <int BM, int BN, int WM, int WN, int ST, int MINB>
__global__ void __launch_bounds__(WM * WN * 32, MINB)
diffI8Swiglu3K(const int8_t* __restrict__ x, const float* __restrict__ xSc,
               const int8_t* __restrict__ wt, const float* __restrict__ wSc,
               half* __restrict__ out, int rows, int K, int N, int I, unsigned* ovf)
#if LF_OWN_DIFF_TC
{
#if defined(__CUDA_ARCH__) && LF_DIFF_I8_ARCH_OK
  constexpr int BK = 64, NTHR = WM * WN * 32;
  constexpr uint32_t STAGE_BYTES = (uint32_t)((BM + BN) * BK);
  constexpr uint32_t RING_BYTES = (uint32_t)ST * STAGE_BYTES;
  constexpr int WARP_M = BM / WM, WARP_N = BN / WN;
  constexpr int MI = WARP_M / 16, NJ = WARP_N / 8;
  constexpr int NP = ((BM + BN) * 4) / NTHR;
  static_assert(WARP_M % 16 == 0 && WARP_N == 96, "3-branch SwiGLU requires WARP_N=96");
  static_assert(((BM + BN) * 4) % NTHR == 0, "exact cp.async pieces");
  static_assert((NJ / 2) % 2 == 0, "even b-pairs for double-buffer");

  extern __shared__ __align__(16) uint8_t smem[];
  const uint32_t smBase = su32(smem);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp % WM, wn = warp / WM;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN, kc = K >> 6;
  const int c16 = tid & 3;
  uint32_t smDst[NP];
  const int8_t* gPtr[NP];
  bool valid[NP];
#pragma unroll
  for (int p = 0; p < NP; ++p) {
    const int piece = tid + NTHR * p, row = piece >> 2;
    smDst[p] = smBase + (uint32_t)sw64(row, c16);
    if (row < BM) {
      const int r = m0 + row;
      valid[p] = (r < rows);
      gPtr[p] = x + (size_t)(valid[p] ? r : 0) * K + (c16 << 4);
    } else {
      valid[p] = true;
      gPtr[p] = wt + (size_t)(n0 + row - BM) * K + (c16 << 4);
    }
  }
  uint32_t wrOff = 0u, rdOff = 0u;
  auto issueNext = [&]() {
#pragma unroll
    for (int p = 0; p < NP; ++p) {
      cp16(smDst[p] + wrOff, gPtr[p], valid[p]);
      gPtr[p] += BK;
    }
    wrOff += STAGE_BYTES;
    if (wrOff == RING_BYTES) wrOff = 0u;
  };

  int acc[MI][NJ][4];
#pragma unroll
  for (int i = 0; i < MI; ++i)
#pragma unroll
    for (int j = 0; j < NJ; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[i][j][e] = 0;

  const int aRow0 = wm * WARP_M + (lane & 15), aC16 = (lane >> 4);
  const int bRow0 = wn * WARP_N + (lane & 7) + ((lane >> 4) << 3), bC16 = ((lane >> 3) & 1);
  const uint32_t aSm0 = smBase + (uint32_t)sw64(aRow0, aC16);
  const uint32_t aSm1 = smBase + (uint32_t)sw64(aRow0, 2 + aC16);
  const uint32_t bSm0 = smBase + (uint32_t)(BM * BK) + (uint32_t)sw64(bRow0, bC16);
  const uint32_t bSm1 = smBase + (uint32_t)(BM * BK) + (uint32_t)sw64(bRow0, 2 + bC16);

#pragma unroll
  for (int s = 0; s < ST - 1; ++s) { if (s < kc) issueNext(); cp_commit(); }
  for (int k = 0; k < kc; ++k) {
    cp_wait<ST - 2>();
    __syncthreads();
    if (k + ST - 1 < kc) issueNext();
    cp_commit();

    uint32_t a0[MI][4], a1[MI][4], b[2][4];
#pragma unroll
    for (int i = 0; i < MI; ++i) ldsm4(a0[i], aSm0 + rdOff + (uint32_t)(i * 1024));
    ldsm4(b[0], bSm0 + rdOff);
#pragma unroll
    for (int jj = 0; jj < NJ / 2; ++jj) {
      if (jj + 1 < NJ / 2) {
        ldsm4(b[(jj + 1) & 1], bSm0 + rdOff + (uint32_t)((jj + 1) * 1024));
      } else {
#pragma unroll
        for (int i = 0; i < MI; ++i) ldsm4(a1[i], aSm1 + rdOff + (uint32_t)(i * 1024));
        ldsm4(b[0], bSm1 + rdOff);
      }
#pragma unroll
      for (int i = 0; i < MI; ++i) {
        mmaS8(acc[i][2 * jj], a0[i], b[jj & 1][0], b[jj & 1][1]);
        mmaS8(acc[i][2 * jj + 1], a0[i], b[jj & 1][2], b[jj & 1][3]);
      }
    }
#pragma unroll
    for (int jj = 0; jj < NJ / 2; ++jj) {
      const int cur = jj & 1;
      if (jj + 1 < NJ / 2) ldsm4(b[cur ^ 1], bSm1 + rdOff + (uint32_t)((jj + 1) * 1024));
#pragma unroll
      for (int i = 0; i < MI; ++i) {
        mmaS8(acc[i][2 * jj], a1[i], b[cur][0], b[cur][1]);
        mmaS8(acc[i][2 * jj + 1], a1[i], b[cur][2], b[cur][3]);
      }
    }
    rdOff += STAGE_BYTES;
    if (rdOff == RING_BYTES) rdOff = 0u;
  }
  cp_wait<0>();
  __syncthreads();

  const int g = lane >> 2, q = 2 * (lane & 3);
  constexpr int LDO = 32 * 2 + 16;
  static_assert((size_t)(WM * WN) * 16 * LDO <= (size_t)RING_BYTES, "epilogue fits in SMEM ring");
  uint8_t* Os = smem + (size_t)warp * 16 * LDO;
  uint32_t bad = 0;
  float2 sa[4], sb[4], su[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int na = n0 + wn * 96 + j * 8 + q;
    sa[j] = *reinterpret_cast<const float2*>(wSc + na);
    sb[j] = *reinterpret_cast<const float2*>(wSc + na + 32);
    su[j] = *reinterpret_cast<const float2*>(wSc + na + 64);
  }
#pragma unroll
  for (int i = 0; i < MI; ++i) {
    const int r0 = m0 + wm * WARP_M + i * 16 + g;
    const float xs0 = (r0 < rows) ? xSc[r0] : 0.f;
    const float xs1 = (r0 + 8 < rows) ? xSc[r0 + 8] : 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float a0_ = (float)acc[i][j][0] * (xs0 * sa[j].x);
      const float a1_ = (float)acc[i][j][1] * (xs0 * sa[j].y);
      const float a2_ = (float)acc[i][j][2] * (xs1 * sa[j].x);
      const float a3_ = (float)acc[i][j][3] * (xs1 * sa[j].y);
      const float b0_ = (float)acc[i][j + 4][0] * (xs0 * sb[j].x);
      const float b1_ = (float)acc[i][j + 4][1] * (xs0 * sb[j].y);
      const float b2_ = (float)acc[i][j + 4][2] * (xs1 * sb[j].x);
      const float b3_ = (float)acc[i][j + 4][3] * (xs1 * sb[j].y);
      const float u0_ = (float)acc[i][j + 8][0] * (xs0 * su[j].x);
      const float u1_ = (float)acc[i][j + 8][1] * (xs0 * su[j].y);
      const float u2_ = (float)acc[i][j + 8][2] * (xs1 * su[j].x);
      const float u3_ = (float)acc[i][j + 8][3] * (xs1 * su[j].y);
      // Preserve negative-tail SiLU via sigm() (matching diffI8K<SWIGLU=true>); left-to-right avoids 0*Inf.
      *reinterpret_cast<uint32_t*>(Os + g * LDO + (j * 8 + q) * 2) =
          packH2(((a0_ * sigm(a0_)) * b0_) * u0_, ((a1_ * sigm(a1_)) * b1_) * u1_);
      *reinterpret_cast<uint32_t*>(Os + (g + 8) * LDO + (j * 8 + q) * 2) =
          packH2(((a2_ * sigm(a2_)) * b2_) * u2_, ((a3_ * sigm(a3_)) * b3_) * u3_);
    }
    __syncwarp();
    const int rb = r0 - g;
    const int hc0 = blockIdx.x * (BN / 3) + wn * 32;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int p = lane + k * 32, orow = p >> 2, oc = (p & 3) * 16;
      if (rb + orow < rows)
        *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(out) + ((size_t)(rb + orow) * I + hc0) * 2 + oc) =
            watchStore(*reinterpret_cast<const uint4*>(Os + orow * LDO + oc), bad);
    }
    __syncwarp();
  }
  if (bad & 0x80008000u) atomicExch(ovf, 1u);
#else
  (void)x; (void)xSc; (void)wt; (void)wSc; (void)out; (void)rows; (void)K; (void)N; (void)I; (void)ovf;
  __trap();
#endif
}
#else
;
#endif
#endif

inline int smCount() {
  static const int sms = [] {
    int dev = 0, v = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev));
    return v;
  }();
  return sms;
}

#ifndef LF_DIFF_I8_MOL1_ADA
#define LF_DIFF_I8_MOL1_ADA 1       // (Mol-1 in #803's form on an RTX 40 or L40S; LF_DIFF_I8_MOL1 is every card's switch and not scored)
#endif
#ifndef LF_DIFF_I8_ROOM
#define LF_DIFF_I8_ROOM 1
#endif

inline bool qkvEnabled() {
  return ccOf() != 89 || LF_DIFF_I8_SM89_QKV != 0;
}

struct AdaShape { int blocks, perSuper, C, Wd, I; size_t rows; bool ffwE8; };
enum class AdaRoom { Unset, No, Yes };
inline LF_TLS AdaRoom ADA_ROOM = AdaRoom::Unset;
inline void resetFold() { ADA_ROOM = AdaRoom::Unset; }
inline bool prepareAda(const AdaShape& shape);

// Single selection predicate shared by DIFF_I8_MODEL and DIFF_I8_HYB_QK in diffusion_driver_tu.cu
// so the model enable flag and the hybrid Q/K decision always agree:
//   0 (default) : off
//   1           : sm_80 (A100/A30) OpenDDE-v2 plain --fp8 only (excludes --approx and sm_86/sm_87/sm_89)
//   2           : explicit wider Ampere (sm_80..sm_88) OpenDDE-v2 --fp8 (incl. sm_86/sm_87 and --approx)
inline bool openddeV2HybSelected(const std::string& m, int cc, bool int8On, bool approx) {
#if !LF_DIFF_I8_SM80 || LF_DIFF_I8_OPENDDE_V2_HYB == 0
  (void)m; (void)cc; (void)int8On; (void)approx;
  return false;
#elif LF_DIFF_I8_OPENDDE_V2_HYB == 1
  return m == "opendde_v2" && cc == 80 && int8On && !approx;
#else
  (void)approx;
  return m == "opendde_v2" && cc >= 80 && cc < 89 && int8On;
#endif
}

inline bool eligibleForFold(bool lowDown = false) {
#if LF_DIFF_I8_SM80
  const bool sm80Ok = ccOf() >= 80 && ccOf() < 89 && int8Asked();
#if defined(LF_FL90)
  const bool pvSafe = !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
#else
  const bool pvSafe = false;
#endif
  const bool sm89Ok = LF_DIFF_I8_SM89 && DIFF_I8_ADA_MODEL && ccOf() == 89 && fp8Tensor() && (!lfmath::allowApprox() || DIFF_I8_ADA_APPROX);
  const bool precisionOK = !DENOISER16 || (LF_DIFF_LOW16_KEEP_DOWN_I8 && lowDown);
  return pvSafe && DIFF_I8_MODEL && bf16Kernels() && precisionOK && (sm80Ok || sm89Ok);
#else
  return false;
#endif
}

inline bool active(const AdaShape* shape = nullptr, bool lowDown = false) {
#if LF_DIFF_I8_SM80
  if (!eligibleForFold(lowDown)) return false;
#if LF_DIFF_I8_ROOM
  if (!SCRATCH_DIRECT) return true;
  if (ccOf() == 89 && !qkvEnabled()) {
    // The first eligible transformer decides. Later steps repeat that
    // decision even as the allocation generation changes. Overflow still
    // overrides it above, including a retry with FP32 accumulation.
    if (ADA_ROOM == AdaRoom::Unset && shape)
      ADA_ROOM = prepareAda(*shape) ? AdaRoom::Yes : AdaRoom::No;
    return ADA_ROOM == AdaRoom::Yes;
  }
  return roomFor((size_t)256 << 20, { "dt.i8q", "dt.i8o", "dt.i8t", "dt.i8g" });
#else
  return !SCRATCH_DIRECT;
#endif
#else
  return false;
#endif
}

inline void quantRow(const half* x, int8_t* out8, float* outSc, int rows, int K) {
  if (rows <= 0) return;
  const unsigned grid = (unsigned)((rows + 3) / 4);
  if (K == 768) quantRowI8K<768><<<grid, 128, 0, STREAM>>>(x, out8, outSc, rows);
  else if (K == 1536) quantRowI8K<1536><<<grid, 128, 0, STREAM>>>(x, out8, outSc, rows);
  else quantRowI8GenK<0><<<grid, 128, 0, STREAM>>>(x, out8, outSc, rows, K);
}

struct PackedW {
  int8_t* w8 = nullptr;
  float* sc = nullptr;
};

using PackKey = std::tuple<const half*, int, int, int, int, int>;
inline std::map<PackKey, PackedW>& weightCache() {
  static LF_TLS std::map<PackKey, PackedW> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& kv : cache) {
        if (kv.second.w8) CK(lfFree(kv.second.w8));
        if (kv.second.sc) CK(lfFree(kv.second.sc));
      }
      cache.clear();
      resetFold();
    });
    hooked = true;
  }
  return cache;
}

// mode: 0 = linear, 1 = swiglu2 (arg=I), 2 = swiglu3 (arg=I), 3 = column slice [arg..arg+N) of W[K][ldW]
inline const PackedW* packedWeightEx(const half* wPtr, int K, int N, int mode, int arg, int ldW = 0, bool budgeted = false) {
  auto& cache = weightCache();
  const PackKey key(wPtr, K, N, mode, arg, mode == 3 ? ldW : 0);
  auto it = cache.find(key);
  if (it != cache.end()) return &it->second;
  if (capturingNow() || ADA_ROOM == AdaRoom::Yes) return nullptr;
  const size_t wBytes = (size_t)N * K, scBytes = (size_t)N * sizeof(float);
  if (!budgeted && !roomFor(wBytes + scBytes)) return nullptr;
  PackedW e;
  if (keptMalloc(&e.w8, wBytes) != cudaSuccess) { cudaGetLastError(); return nullptr; }
  if (keptMalloc(&e.sc, scBytes) != cudaSuccess) {
    cudaGetLastError();
    CK(lfFree(e.w8)); ++MEM_GEN;
    return nullptr;
  }
  if (mode == 1)      packWeightI8K<true><<<(unsigned)N, 256, 0, STREAM>>>(wPtr, e.w8, e.sc, K, N, arg);
#if LF_DIFF_I8_V2
  else if (mode == 2) packWeightI8_3K<<<(unsigned)N, 256, 0, STREAM>>>(wPtr, e.w8, e.sc, K, N, arg);
  else if (mode == 3) packWeightI8SliceK<<<(unsigned)N, 256, 0, STREAM>>>(wPtr, e.w8, e.sc, K, ldW, arg, N);
#endif
  else                packWeightI8K<false><<<(unsigned)N, 256, 0, STREAM>>>(wPtr, e.w8, e.sc, K, N, 0);
  return &(cache[key] = e);
}

// Only the SM89 path with FP16 QKVg uses this plan. Resolve the ordinary FP16
// sources before asking for room. A cold Boltz-2 may still need its up-gate
// concatenations, whereas a resident worker may already have all the packs.
inline bool prepareAda(const AdaShape& s) {
  if (capturingNow() || s.blocks <= 0 || s.perSuper <= 0 || s.C <= 0 || s.Wd <= 0 || s.I <= 0 ||
      (s.C & 127) || (s.Wd & 63) || (s.I & 63)) return false;
  auto& cache = weightCache();
#if LF_DIFF_I8_ADA_APPROX_FIX
  struct NamedNeed { std::string name; int K, N, mode; };
  std::vector<NamedNeed> missingNames;
  std::set<std::string> coldJoined;
  size_t bytes = 0;
  size_t coldHalfBytes = 0;
  auto need = [&](const std::string& name, int K, int N, int mode = 0) {
    auto whIt = WH.find(name);
    if (whIt != WH.end()) {
      const PackKey key(whIt->second, K, N, mode, mode ? s.I : 0, 0);
      if (cache.count(key)) return;
    } else if (CONCAT.count(name) && coldJoined.insert(name).second) {
      coldHalfBytes += lenW(name) * sizeof(half);
    }
    missingNames.push_back({name, K, N, mode});
    bytes += (size_t)N * (K + sizeof(float));
  };
  for (int b = 0; b < s.blocks; ++b) {
    const std::string B = "diffusion.transformer.superBlocks." + std::to_string(b / s.perSuper) +
                          ".blocks." + std::to_string(b % s.perSuper);
    need(B + ".Transition2", s.Wd, s.C);
    if (s.ffwE8) continue;
    bool up;
    const auto w1 = upGatedTransition1(B, s.C, s.I, up);
    need(w1, s.C, (up ? 3 : 2) * s.I, up ? (LF_DIFF_I8_V2 ? 2 : 0) : 1);
    need(B + ".ffwTransition2", s.I, s.C);
  }
  const size_t o = s.rows * s.Wd, t = s.rows * s.C, g = s.rows * s.I;
  const size_t scratch = std::max((size_t)256 << 20, o + t + g + 3 * (s.rows + 16) * sizeof(float));
  if (!roomFor(bytes + coldHalfBytes + scratch, { {"dt.i8o", o}, {"dt.i8t", t}, {"dt.i8g", g} })) return false;
  std::vector<PackKey> missing;
  missing.reserve(missingNames.size());
  for (const auto& nn : missingNames) {
    const PackKey key(Wh(nn.name), nn.K, nn.N, nn.mode, nn.mode ? s.I : 0, 0);
    if (!cache.count(key)) missing.push_back(key);
  }
#else
  std::vector<PackKey> missing;
  size_t bytes = 0;
  auto need = [&](const std::string& name, int K, int N, int mode = 0) {
    const PackKey key(Wh(name), K, N, mode, mode ? s.I : 0, 0);
    if (cache.count(key)) return;
    missing.push_back(key);
    bytes += (size_t)N * (K + sizeof(float));
  };
  for (int b = 0; b < s.blocks; ++b) {
    const std::string B = "diffusion.transformer.superBlocks." + std::to_string(b / s.perSuper) +
                          ".blocks." + std::to_string(b % s.perSuper);
    // Out can fall back to INT8 for a different sample count. An E4M3
    // transition, in contrast, bypasses both INT8 transition weights.
    need(B + ".Transition2", s.Wd, s.C);
    if (s.ffwE8) continue;
    bool up;
    const auto w1 = upGatedTransition1(B, s.C, s.I, up);
    need(w1, s.C, (up ? 3 : 2) * s.I, up ? (LF_DIFF_I8_V2 ? 2 : 0) : 1);
    need(B + ".ffwTransition2", s.I, s.C);
  }
  const size_t o = s.rows * s.Wd, t = s.rows * s.C, g = s.rows * s.I;
  const size_t scratch = std::max((size_t)256 << 20, o + t + g + 3 * (s.rows + 16) * sizeof(float));
  // A larger shared scratch slot cannot pay for weights that stay resident.
  if (!roomFor(bytes + scratch, { {"dt.i8o", o}, {"dt.i8t", t}, {"dt.i8g", g} })) return false;
#endif
  // All or none before the first INT8 operation. A failed reservation can
  // discard this attempt without touching a previous fold's cached weights.
  for (const auto& key : missing) {
    const auto& [w, K, N, mode, arg, ld] = key;
    if (packedWeightEx(w, K, N, mode, arg, ld, true)) continue;
    for (const auto& added : missing) {
      auto it = cache.find(added);
      if (it == cache.end()) continue;
      CK(lfFree(it->second.w8));
      CK(lfFree(it->second.sc));
      cache.erase(it);
      ++MEM_GEN;
    }
    return false;
  }
  return true;
}

inline const PackedW* packedWeight(const half* wPtr, int K, int N, bool swiglu, int I) {
  return packedWeightEx(wPtr, K, N, swiglu ? 1 : 0, swiglu ? I : 0);
}

inline bool ensureAttrs(bool bigSmem) {
  static LF_TLS bool setBig = false, setSmall = false;
  if (bigSmem) {
    if (setBig) return true;
    if (capturingNow()) return false;
    smemAttrNamed((diffI8K<128, 128, 4, 2, 4, false, 2>), (size_t)4 * 256 * 64, "diffi8::128x128_st4");
    smemAttrNamed((diffI8K<128, 128, 4, 2, 4, true, 2>),  (size_t)4 * 256 * 64, "diffi8::128x128_sw_st4");
    smemAttrNamed((diffI8K<96, 128, 2, 2, 3, true, 3>),   (size_t)3 * 224 * 64, "diffi8::96x128_sw_st3");
    smemAttrNamed((diffI8K<128, 64, 4, 1, 4, false, 3>),  (size_t)4 * 192 * 64, "diffi8::128x64_st4");
    smemAttrNamed((diffI8K<64, 64, 2, 2, 4, false, 4>),   (size_t)4 * 128 * 64, "diffi8::64x64_st4");
#if LF_DIFF_I8_V2
    smemAttrNamed((diffI8Swiglu3K<128, 96, 4, 1, 4, 2>),  (size_t)4 * 224 * 64, "diffi8::sw3_128x96_st4");
#endif
    setBig = true;
    return true;
  }
  if (setSmall) return true;
  if (capturingNow()) return false;
  smemAttrNamed((diffI8K<128, 128, 4, 2, 3, false, 2>), (size_t)3 * 256 * 64, "diffi8::128x128_st3");
  smemAttrNamed((diffI8K<128, 128, 4, 2, 3, true, 2>),  (size_t)3 * 256 * 64, "diffi8::128x128_sw_st3");
  smemAttrNamed((diffI8K<128, 64, 4, 1, 4, false, 2>),  (size_t)4 * 192 * 64, "diffi8::128x64_st4s");
  smemAttrNamed((diffI8K<64, 64, 2, 2, 4, false, 3>),   (size_t)4 * 128 * 64, "diffi8::64x64_st4s");
#if LF_DIFF_I8_V2
  smemAttrNamed((diffI8Swiglu3K<128, 96, 4, 1, 3, 2>),  (size_t)3 * 224 * 64, "diffi8::sw3_128x96_st3");
#endif
  setSmall = true;
  return true;
}

// Prepare (validate + ensure SMEM attrs + lazily pack weights outside capture) BEFORE AdaLN so fused INT8 AdaLN
// is armed only when the subsequent INT8 IMMA kernel is guaranteed to run.
inline const PackedW* prepareLinear(const half* wPtr, int rows, int K, int N, const void* x16, const void* x8, const void* out,
                                     bool lowDown = false) {
  if (!active(nullptr, lowDown) || rows < 64 || K <= 0 || (K & 63) != 0 || N <= 0 || (N & 127) != 0) return nullptr;
  if (!wPtr || !x16 || !x8 || !out || (((uintptr_t)x16 | (uintptr_t)x8 | (uintptr_t)out) & 15) != 0) return nullptr;
  const bool bigSmem = smHolds(2, (size_t)4 * 256 * 64);
  if (!bigSmem && !smHolds(2, (size_t)3 * 256 * 64)) return nullptr;
  if (!ensureAttrs(bigSmem)) return nullptr;
  return packedWeight(wPtr, K, N, false, 0);
}

inline const PackedW* prepareLinearSlice(const half* wPtr, int rows, int K, int ldW, int colOff, int N,
                                         const void* x16, const void* x8, const void* out) {
#if LF_DIFF_I8_V2
  if (!active() || rows < 64 || K <= 0 || (K & 63) != 0 || N <= 0 || (N & 127) != 0 || colOff < 0 || colOff + N > ldW || (ldW & 7) != 0)
    return nullptr;
  if (!wPtr || !x16 || !x8 || !out || (((uintptr_t)x16 | (uintptr_t)x8 | (uintptr_t)out) & 15) != 0) return nullptr;
  const bool bigSmem = smHolds(2, (size_t)4 * 256 * 64);
  if (!bigSmem && !smHolds(2, (size_t)3 * 256 * 64)) return nullptr;
  if (!ensureAttrs(bigSmem)) return nullptr;
  return packedWeightEx(wPtr, K, N, 3, colOff, ldW);
#else
  (void)wPtr; (void)rows; (void)K; (void)ldW; (void)colOff; (void)N; (void)x16; (void)x8; (void)out;
  return nullptr;
#endif
}

inline const PackedW* prepareUpSwiglu(const half* w1Ptr, int rows, int C, int I, const void* x16, const void* x8, const void* gated) {
  if (!active() || rows < 64 || C <= 0 || (C & 63) != 0 || I <= 0 || (I & 63) != 0) return nullptr;
  if (!w1Ptr || !x16 || !x8 || !gated || (((uintptr_t)x16 | (uintptr_t)x8 | (uintptr_t)gated) & 15) != 0) return nullptr;
  const bool bigSmem = smHolds(2, (size_t)4 * 256 * 64);
  if (!bigSmem && !smHolds(2, (size_t)3 * 256 * 64)) return nullptr;
  if (!ensureAttrs(bigSmem)) return nullptr;
  return packedWeight(w1Ptr, C, 2 * I, true, I);
}

inline const PackedW* prepareUpSwiglu3(const half* w1Ptr, int rows, int C, int I, const void* x16, const void* x8, const void* gated) {
#if LF_DIFF_I8_V2
  if (!active() || rows < 64 || C <= 0 || (C & 63) != 0 || I <= 0 || (I & 31) != 0) return nullptr;
  if (!w1Ptr || !x16 || !x8 || !gated || (((uintptr_t)x16 | (uintptr_t)x8 | (uintptr_t)gated) & 15) != 0) return nullptr;
  const bool bigSmem = smHolds(2, (size_t)4 * 256 * 64);
  if (!bigSmem && !smHolds(2, (size_t)3 * 224 * 64)) return nullptr;
  if (!ensureAttrs(bigSmem)) return nullptr;
  return packedWeightEx(w1Ptr, C, 3 * I, 2, I);
#else
  (void)w1Ptr; (void)rows; (void)C; (void)I; (void)x16; (void)x8; (void)gated;
  return nullptr;
#endif
}

// Allocated in af3.cu before capture. Only an actual launch needs a readback.
inline unsigned* launchOverflowFlag() {
#if defined(LF_FL90)
  fl90::PV_HACC_USED = true;
  return fl90::pvOvfDev();
#else
  return nullptr;   // active() is false
#endif
}

#ifndef LF_DIFF_I8_OCC_TAIL_SM80
#define LF_DIFF_I8_OCC_TAIL_SM80 1
#endif
#if LF_DIFF_I8_OCC_TAIL_SM80 < 0 || LF_DIFF_I8_OCC_TAIL_SM80 > 1
#error "LF_DIFF_I8_OCC_TAIL_SM80 must be 0 or 1"
#endif

// On a full A100 the 768-wide output fills one wave at 18 tiles of 128 rows.
// The previous choices are faster through that wave. Use the same cutoff for
// the linear and fused projections, in matrix rows after batching the samples.
inline bool useOccTail80(int rows, int sms) {
  return LF_DIFF_I8_OCC_TAIL_SM80 && ccOf() == 80 && (sms != 108 || rows > 18 * 128);
}

// FALSIFY's 108-SM A100 timing panel. Keep the existing cost model outside
// the measured row range, on other cards and for other matrix shapes.
inline bool useA100Waves(int rows, int K, int N, int sms) {
  return LF_DIFF_I8_OCC_TAIL_SM80 && sms == 108 && K == 768 && N == 3072 &&
         rows >= 1000 && rows <= 5500 && ccOf() == 80;
}
inline int peakA100(int rows, int bm, int bn) {
  return (((rows + bm - 1) / bm) * (3072 / bn) + 107) / 108;
}

// Slowest-SM execution cost accounting for full occupancy waves (`occ` CTAs/SM) plus partial tail wave (`1..occ` CTAs/SM).
inline float occTailCost(int rows, int N, int sms, int bm, int bn, int occ, float effFull, float effOne) {
  const int ctas = (N / bn) * ((rows + bm - 1) / bm);
  if (ctas <= 0 || sms <= 0) return 0.f;
  const int mps = (ctas + sms - 1) / sms;
  const int full = (mps - 1) / occ;
  const int rem = mps - full * occ;
  const float effRem = (rem >= occ) ? effFull
      : (occ <= 1 ? effOne : effOne + (effFull - effOne) * ((float)(rem - 1) / (float)(occ - 1)));
  return (float)(bm * bn) * ((float)(full * occ) / effFull + (float)rem / effRem);
}

// Launch prepared INT8 IMMA Linear: out [rows, N] (row stride ldy, default N) = alpha * X [rows, K] * W [K, N].
// If x8Ready is false, quantizes x16 -> (x8, xSc) first.
inline void launchLinear(const PackedW* pw, const half* x16, int8_t* x8, float* xSc, bool x8Ready,
                         half* out, int rows, int K, int N, float alpha = 1.f, int ldy = 0) {
  if (ldy <= 0) ldy = N;
  if (!x8Ready) quantRow(x16, x8, xSc, rows, K);
  unsigned* const ovf = launchOverflowFlag();
  const bool bigSmem = smHolds(2, (size_t)4 * 256 * 64);

  // Straggler-aware tile selection across 128x128 (8w, occ=2), 128x64 (4w, occ=3/2), and 64x64 (4w, occ=4/3).
  const int sms = smCount();
  float c128, c128x64, c64;
  // A100: the old cost also picks the faster Out and Down tiles beyond
  // the first wave, notably 128x64 instead of 128x128 at 4609..5760 rows.
  const bool keepLinear = sms == 108 && N == 768 && (K == 768 || K == 1536);
  if (bigSmem && useA100Waves(rows, K, N, sms)) {
    // QKV: compare work on the busiest SM in units of a 128x64 tile.
    // Ties go to 128x128. Only these two tiles won on this shape.
    c128 = 2 * peakA100(rows, 128, 128);
    c128x64 = peakA100(rows, 128, 64);
    c64 = c128;  // the 128x128 branch wins every tie with 64x64
  } else if (useOccTail80(rows, sms) && !keepLinear) {
    // Penalize 128x64 (2x A traffic, 12w/SM vs 16w/SM, AI=42.7 vs 64) and 64x64 (2x A + 2x B, AI=32)
    // using real SM occupancy full-wave + partial-tail timing so smaller tiles only win on real SM starvation.
    c128 = occTailCost(rows, N, sms, 128, 128, 2, 1.00f, 0.82f);
    c128x64 = occTailCost(rows, N, sms, 128, 64, bigSmem ? 3 : 2, bigSmem ? 0.78f : 0.69f, 0.55f);
    c64 = occTailCost(rows, N, sms, 64, 64, bigSmem ? 4 : 3, bigSmem ? 0.58f : 0.51f, 0.40f);
  } else {
    auto tileCost = [&](int bm, int bn, float effFull, float effLow) -> float {
      const int ctas = (N / bn) * ((rows + bm - 1) / bm);
      const int maxPerSm = (ctas + sms - 1) / sms;
      const float eff = (maxPerSm >= 2) ? effFull : effLow;
      return (float)(maxPerSm * bm * bn) / eff;
    };
    c128 = tileCost(128, 128, 1.00f, 0.82f);
    c128x64 = tileCost(128, 64, 0.92f, 0.68f);
    c64 = tileCost(64, 64, 0.76f, 0.55f);
  }

  if (c128 <= c128x64 && c128 <= c64) {
    const dim3 g((unsigned)(N / 128), (unsigned)((rows + 127) / 128));
    if (bigSmem)
      diffI8K<128, 128, 4, 2, 4, false, 2><<<g, 256, (size_t)4 * 256 * 64, STREAM>>>(x8, xSc, pw->w8, pw->sc, out, rows, K, N, ldy, alpha, ovf);
    else
      diffI8K<128, 128, 4, 2, 3, false, 2><<<g, 256, (size_t)3 * 256 * 64, STREAM>>>(x8, xSc, pw->w8, pw->sc, out, rows, K, N, ldy, alpha, ovf);
  } else if (c128x64 <= c64) {
    const dim3 g((unsigned)(N / 64), (unsigned)((rows + 127) / 128));
    if (bigSmem)
      diffI8K<128, 64, 4, 1, 4, false, 3><<<g, 128, (size_t)4 * 192 * 64, STREAM>>>(x8, xSc, pw->w8, pw->sc, out, rows, K, N, ldy, alpha, ovf);
    else
      diffI8K<128, 64, 4, 1, 4, false, 2><<<g, 128, (size_t)4 * 192 * 64, STREAM>>>(x8, xSc, pw->w8, pw->sc, out, rows, K, N, ldy, alpha, ovf);
  } else {
    const dim3 g((unsigned)(N / 64), (unsigned)((rows + 63) / 64));
    if (bigSmem)
      diffI8K<64, 64, 2, 2, 4, false, 4><<<g, 128, (size_t)4 * 128 * 64, STREAM>>>(x8, xSc, pw->w8, pw->sc, out, rows, K, N, ldy, alpha, ovf);
    else
      diffI8K<64, 64, 2, 2, 4, false, 3><<<g, 128, (size_t)4 * 128 * 64, STREAM>>>(x8, xSc, pw->w8, pw->sc, out, rows, K, N, ldy, alpha, ovf);
  }
}

// Launch prepared fused INT8 IMMA 2-branch SwiGLU Up: gated [rows, I] = silu(X W1a) * (X W1b), W1 [C, 2*I].
inline void launchUpSwiglu(const PackedW* pw, const half* x16, int8_t* x8, float* xSc, bool x8Ready,
                           half* gated, int rows, int C, int I) {
  if (!x8Ready) quantRow(x16, x8, xSc, rows, C);
  unsigned* const ovf = launchOverflowFlag();
  const bool bigSmem = smHolds(2, (size_t)4 * 256 * 64);
  const int N = 2 * I;
  if (LF_DIFF_I8_OCC_TAIL_SM80 && bigSmem) {
    const int sms = smCount();
    // Up: three resident CTAs for 96x128 and two for 128x128.
    const bool use96 = useA100Waves(rows, C, N, sms)
        ? 2 * peakA100(rows, 96, 128) < 3 * peakA100(rows, 128, 128)
        : useOccTail80(rows, sms) && sms > 0 &&
          occTailCost(rows, N, sms, 96, 128, 3, 0.93f, 0.70f) <
          occTailCost(rows, N, sms, 128, 128, 2, 1.00f, 0.82f);
    if (use96) {
      const dim3 g96((unsigned)(N / 128), (unsigned)((rows + 95) / 96));
      diffI8K<96, 128, 2, 2, 3, true, 3><<<g96, 128, (size_t)3 * 224 * 64, STREAM>>>(
          x8, xSc, pw->w8, pw->sc, gated, rows, C, N, I, 1.f, ovf);
      return;
    }
  }
  const dim3 g((unsigned)(N / 128), (unsigned)((rows + 127) / 128));
  if (bigSmem)
    diffI8K<128, 128, 4, 2, 4, true, 2><<<g, 256, (size_t)4 * 256 * 64, STREAM>>>(x8, xSc, pw->w8, pw->sc, gated, rows, C, N, I, 1.f, ovf);
  else
    diffI8K<128, 128, 4, 2, 3, true, 2><<<g, 256, (size_t)3 * 256 * 64, STREAM>>>(x8, xSc, pw->w8, pw->sc, gated, rows, C, N, I, 1.f, ovf);
}

#if LF_DIFF_I8_V2
// Launch prepared fused INT8 IMMA 3-branch SwiGLU Up (Boltz-2): gated [rows, I] = silu(X Wa) * (X Wb) * (X Wu), W1 [C, 3*I].
inline void launchUpSwiglu3(const PackedW* pw, const half* x16, int8_t* x8, float* xSc, bool x8Ready,
                            half* gated, int rows, int C, int I) {
  if (!x8Ready) quantRow(x16, x8, xSc, rows, C);
  unsigned* const ovf = launchOverflowFlag();
  const bool bigSmem = smHolds(2, (size_t)4 * 256 * 64);
  const int N = 3 * I;
  const dim3 g((unsigned)(N / 96), (unsigned)((rows + 127) / 128));
  if (bigSmem)
    diffI8Swiglu3K<128, 96, 4, 1, 4, 2><<<g, 128, (size_t)4 * 224 * 64, STREAM>>>(x8, xSc, pw->w8, pw->sc, gated, rows, C, N, I, ovf);
  else
    diffI8Swiglu3K<128, 96, 4, 1, 3, 2><<<g, 128, (size_t)3 * 224 * 64, STREAM>>>(x8, xSc, pw->w8, pw->sc, gated, rows, C, N, I, ovf);
}
#endif

inline bool runLinear(const half* x16, int8_t* x8, float* xSc, bool x8Ready,
                      const half* wPtr, half* out, int rows, int K, int N, float alpha = 1.f) {
  const PackedW* pw = prepareLinear(wPtr, rows, K, N, x8Ready ? (const void*)x8 : (const void*)x16, x8, out);
  if (!pw) return false;
  launchLinear(pw, x16, x8, xSc, x8Ready, out, rows, K, N, alpha);
  return true;
}

#undef DI8_DEV
}  // namespace diffi8
