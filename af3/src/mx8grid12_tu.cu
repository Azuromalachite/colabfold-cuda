// mx8grid12_tu.cu - GeForce/Spark Blackwell (sm_120a / sm_121a) L2-chunked 2-pass MXFP8 wide gridIn + trOutChunk gridOut
// (C, Wd in {256, 320, 384, 448, 512}). Guarded strictly by #if defined(__CUDA_ARCH_FEAT_SM120_ALL) ||
// defined(__CUDA_ARCH_FEAT_SM121_ALL) so multi-arch builds (sm_75..121a) compile clean with zero warnings and zero spills.
#include "mx8grid12.h"
#if LF_MXFP8_GRID_SM12
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#if LF_MXFP8_GRID_1PBIG_SM12 && LF_MXFP8_GRID_1PBIG_EXT_SM12
#include <mutex>
#endif
#include "pair16.h"
#include "tu_common.cuh"

namespace mx8g12 {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
#define MX8G12_DEV 1
static __global__ void __launch_bounds__(32) mx8g12ProbeK() {}
#else
#define MX8G12_DEV 0
static __global__ void mx8g12ProbeK() {}
#endif

static_assert((A_BYTES & 511u) == 0 && (B_BYTES & 511u) == 0 && (STG_BYTES & 511u) == 0, "SWIZZLE_64B 512B alignment law");
static_assert(SMEM <= 50176u, "2-CTA/SM sm_120 SMEM budget");
static_assert((size_t)4 * 16 * 72 * 2 <= (size_t)3 * STG_BYTES, "gridIn half epilogue SMEM overlay fits");
static_assert((size_t)4 * 16 * 68 * 4 <= (size_t)3 * STG_BYTES, "gridOut fp32 epilogue SMEM overlay fits");
#if LF_MXFP8_GRID_1P256_SM12
static_assert(SMEM_1P256 <= 50176u, "2-CTA/SM sm_120 single-pass C=256 SMEM budget");
#endif
#if LF_MXFP8_GRID_1PBIG_SM12
static_assert(SMEM_1PBIG_320 <= 101376u && SMEM_1PBIG_384 <= 101376u && SMEM_1PBIG_512 <= 101376u,
              "1-CTA/SM sm_120 single-pass BN=128 SMEM budget");
#if LF_MXFP8_GRID_1PBIG_EXT_SM12 && LF_MXFP8_GRID_1PBIG_448_SM12
static_assert(SMEM_1PBIG_448_128 <= 101376u && SMEM_1PBIG_448_160 <= 101376u,
              "1-CTA/SM sm_120 single-pass C=448 BN=128 SMEM budget");
#endif
#endif

__device__ __forceinline__ uint32_t ue8m0Of(float amax) {
  uint32_t u;
  memcpy(&u, &amax, 4);
  const int code = (int)((u >> 23) & 0xFFu) - 8 + ((u & 0x7FFFFFu) > 0x600000u);
  return (uint32_t)(code < 1 ? 1 : code > 253 ? 253 : code);
}

__device__ __forceinline__ float ue8m0Inv(uint32_t code) {
  const uint32_t b = (254u - code) << 23;
  float f;
  memcpy(&f, &b, 4);
  return f;
}

#if MX8G12_DEV
__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mb_init(uint32_t b, int c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(b), "r"(c) : "memory");
}
__device__ __forceinline__ void mb_expect(uint32_t b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(b), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mb_arrive(uint32_t b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory");
}
__device__ __forceinline__ void mb_wait(uint32_t b, uint32_t par) {
  asm volatile("{\n .reg .pred P1;\n L:\n mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n @P1 bra D;\n bra L;\n D:\n }\n"
               :: "r"(b), "r"(par) : "memory");
}
__device__ __forceinline__ void tma2(uint32_t dst, const CUtensorMap* m, uint32_t bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void ldsm4(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
template <int BID>
__device__ __forceinline__ void mx8(float* c, const uint32_t* a, uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  asm("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%11,0}, %12, {%11,0};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "n"(BID), "r"(sfb));
}
__device__ __forceinline__ uint32_t e4x2(float a, float b) {
  return (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ uint32_t ldCsU32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.cs.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ uint4 ldCsU4(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ void stCsU4(uint4* p, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n"
               :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
#endif

// One-time weight packer: row-major half W[K, N] -> w8[NT*128, K] + sfW[NT, K/64, 128] uint16.
// KITE law: elementwise !isfinite checked across all 32 inputs independent of fmaxf. Zero stack/spills.
#if LF_CHAI_QK32_SM12 && LF_FG2R64_SM12
template <bool COMPACT>
#endif
static __global__ void __launch_bounds__(256)
packRowMajorMx8K(const half* __restrict__ W, uint8_t* __restrict__ w8, uint16_t* __restrict__ sfW,
                 int K, int N, unsigned* __restrict__ ovf) {
#if MX8G12_DEV
  const int NT = (N + 127) >> 7;
  const int NK64 = K >> 6;
  const int nRows = NT * 128;
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= nRows * NK64) return;
  const int rowTot = idx % nRows, kb = idx / nRows;
  const int t = rowTot >> 7, cl = rowTot & 127;
  uint8_t* dst = w8 + (size_t)rowTot * (size_t)K + kb * 64;
  const size_t sfIdx = ((size_t)t * NK64 + kb) * 128 + cl;

  if (rowTot >= N) {
    for (int k = 0; k < 64; ++k) dst[k] = 0;
    sfW[sfIdx] = 0x7F7Fu;
    return;
  }
  int srcStride = N, srcCol = rowTot;
#if LF_CHAI_QK32_SM12 && LF_FG2R64_SM12
  if constexpr (COMPACT) {
    // Q and K each keep lanes 0..31 from four 64-channel heads. V and G stay whole.
    // Each 32-wide output group reads consecutive columns of the original half matrix.
    srcStride = 1024;
    srcCol = rowTot < 256 ? (rowTot >> 5) * 64 + (rowTot & 31) : rowTot + 256;
  }
#endif
  uint16_t sfPair = 0;
  for (int sub = 0; sub < 2; ++sub) {
    const int k0 = kb * 64 + sub * 32;
    bool bad = false;
    float am = 0.f;
    for (int i = 0; i < 32; ++i) {
      const float v = __half2float(W[(size_t)(k0 + i) * (size_t)srcStride + srcCol]);
      bad |= !isfinite(v);
      am = fmaxf(am, fabsf(v));
    }
    if (bad) {
      if (ovf) atomicExch(ovf, 1u);
      for (int i = 0; i < 32; ++i) {
        const float v = __half2float(W[(size_t)(k0 + i) * (size_t)srcStride + srcCol]);
        dst[sub * 32 + i] = !isfinite(v) ? uint8_t(0x7Fu) : uint8_t(0);
      }
      sfPair |= (uint16_t)(0xFFu << (8 * sub));
    } else {
      const uint32_t code = ue8m0Of(am);
      const float inv = ue8m0Inv(code);
      for (int i = 0; i < 32; ++i) {
        const float v = __half2float(W[(size_t)(k0 + i) * (size_t)srcStride + srcCol]);
        dst[sub * 32 + i] = (uint8_t)__nv_cvt_float_to_fp8(v * inv, __NV_SATFINITE, __NV_E4M3);
      }
      sfPair |= (uint16_t)(code << (8 * sub));
    }
  }
  sfW[sfIdx] = sfPair;
#else
  (void)W; (void)w8; (void)sfW; (void)K; (void)N; (void)ovf;
#endif
}

// Pass 1A: Contiguous 16-bit (half or P16) [prs, K] -> L2-hot MXFP8 x8[cntPad, K] + sfX[K/64, cntPad].
// Hoists all NK64 streaming loads BEFORE shuffle/quantize loop for full 8x MLP.
template <int K, class T16>
static __global__ void __launch_bounds__(256, 4)
quant16RowsMx8K(const T16* __restrict__ src, uint8_t* __restrict__ x8, uint16_t* __restrict__ sfX,
                size_t qBase, int cnt, int cntPad, unsigned* __restrict__ ovf) {
#if MX8G12_DEV
  constexpr int NK64 = K / 64;
  const int loc = (int)(blockIdx.x * 8 + (threadIdx.x >> 5));
  const int lane = (int)(threadIdx.x & 31);
  if (loc >= cntPad) return;
  if (loc >= cnt) {
    if (lane == 0) {
#pragma unroll
      for (int kb = 0; kb < NK64; ++kb) sfX[(size_t)kb * cntPad + loc] = 0x7F7Fu;
    }
    return;
  }
  const uint32_t* xp = reinterpret_cast<const uint32_t*>(src + (qBase + (size_t)loc) * (size_t)K);
  uint32_t raw[NK64];
#pragma unroll
  for (int kb = 0; kb < NK64; ++kb) raw[kb] = ldCsU32(xp + kb * 32 + lane);

  uint8_t* dstRow = x8 + (size_t)loc * (size_t)K;
  bool badWarp = false;
#pragma unroll
  for (int kb = 0; kb < NK64; ++kb) {
    float2 f;
    if constexpr (std::is_same_v<T16, half>) {
      f = __half22float2(*reinterpret_cast<const __half2*>(&raw[kb]));
    } else {
      f = p2f(*reinterpret_cast<const P162*>(&raw[kb]));
    }
    // KITE LAW: elementwise !isfinite strictly BEFORE fmaxf
    badWarp |= !(isfinite(f.x) && isfinite(f.y));
    float m = fmaxf(fabsf(f.x), fabsf(f.y));
    m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
    m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
    m = fmaxf(m, __shfl_xor_sync(~0u, m, 4));
    m = fmaxf(m, __shfl_xor_sync(~0u, m, 8));
    const uint32_t code = ue8m0Of(m);
    const float invS = ue8m0Inv(code);
    const uint32_t q16 = e4x2(f.x * invS, f.y * invS);
    const uint32_t peer = __shfl_xor_sync(~0u, q16, 1);
    if ((lane & 1) == 0) *reinterpret_cast<uint32_t*>(dstRow + kb * 64 + lane * 2) = q16 | (peer << 16);
    const uint32_t c0 = __shfl_sync(~0u, code, 0), c1 = __shfl_sync(~0u, code, 16);
    if (lane == 0) sfX[(size_t)kb * cntPad + loc] = (uint16_t)(c0 | (c1 << 8));
  }
  if (__any_sync(~0u, badWarp) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)src; (void)x8; (void)sfX; (void)qBase; (void)cnt; (void)cntPad; (void)ovf;
#endif
}

// Pass 1B: Fused P16 pair -> 2-pass FP32 LayerNorm -> KITE pre-fmaxf !isfinite -> L2-hot MXFP8 x8[cntPad, C] + sfX.
// TR=false: srcRow = r0 * n + (qBase + loc)
// TR=true:  idx = qBase + loc, rl = idx / n, j = idx % n, srcRow = j * n + (r0 + rl)
template <int C, bool TR>
static __global__ void __launch_bounds__(256, 4)
lnQuantPairGridInK(const P16* pair, uint8_t* __restrict__ x8, uint16_t* __restrict__ sfX,
                   const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
                   int n, size_t r0, size_t qBase, int cnt, int cntPad, unsigned* __restrict__ ovf) {
#if MX8G12_DEV
  constexpr int NK64 = C / 64;
  const int loc = (int)(blockIdx.x * 8 + (threadIdx.x >> 5));
  const int lane = (int)(threadIdx.x & 31);
  if (loc >= cntPad) return;
  if (loc >= cnt) {
    if (lane == 0) {
#pragma unroll
      for (int kb = 0; kb < NK64; ++kb) sfX[(size_t)kb * cntPad + loc] = 0x7F7Fu;
    }
    return;
  }
  const size_t idx = qBase + (size_t)loc;
  size_t srcRow;
  if constexpr (!TR) {
    srcRow = r0 * (size_t)n + idx;
  } else {
    const unsigned u = (unsigned)idx, nu = (unsigned)n;
    const unsigned rl = u / nu, j = u - rl * nu;
    srcRow = (size_t)j * (size_t)n + (r0 + (size_t)rl);
  }
  const uint32_t* xp = reinterpret_cast<const uint32_t*>(pair + srcRow * (size_t)C);
  float v0[NK64], v1[NK64], sum = 0.f;
  bool badWarp = false;
#pragma unroll
  for (int kb = 0; kb < NK64; ++kb) {
    const uint32_t raw = ldCsU32(xp + kb * 32 + lane);
    const float2 f = p2f(*reinterpret_cast<const P162*>(&raw));
    badWarp |= !(isfinite(f.x) && isfinite(f.y));
    v0[kb] = f.x; v1[kb] = f.y;
    sum += f.x + f.y;
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
  const float mean = sum * (1.f / (float)C);
  float var = 0.f;
#pragma unroll
  for (int kb = 0; kb < NK64; ++kb) {
    const float d0 = v0[kb] - mean, d1 = v1[kb] - mean;
    v0[kb] = d0; v1[kb] = d1;
    var = fmaf(d0, d0, var);
    var = fmaf(d1, d1, var);
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) var += __shfl_xor_sync(~0u, var, o);
  badWarp |= !(isfinite(mean) && isfinite(var));
  const float inv = (var == 0.f && isfinite(mean)) ? rsqrtf(1e-5f) : rsqrtf(var * (1.f / (float)C) + 1e-5f);
  constexpr bool RECOMP_DST = !TR && (C == 512);
  uint8_t* dstRow = RECOMP_DST ? nullptr : (x8 + (size_t)loc * (size_t)C);
#pragma unroll
  for (int kb = 0; kb < NK64; ++kb) {
    const int c = kb * 64 + lane * 2;
    const float2 s2 = __ldg(reinterpret_cast<const float2*>(lnScale + c));
    const float2 o2 = __ldg(reinterpret_cast<const float2*>(lnOffset + c));
    const float y0 = fmaf(v0[kb] * inv, s2.x, o2.x);
    const float y1 = fmaf(v1[kb] * inv, s2.y, o2.y);
    badWarp |= !(isfinite(y0) && isfinite(y1));
    float m = fmaxf(fabsf(y0), fabsf(y1));
    m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
    m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
    m = fmaxf(m, __shfl_xor_sync(~0u, m, 4));
    m = fmaxf(m, __shfl_xor_sync(~0u, m, 8));
    const uint32_t code = ue8m0Of(m);
    const float invS = ue8m0Inv(code);
    const uint32_t q16 = e4x2(y0 * invS, y1 * invS);
    const uint32_t peer = __shfl_xor_sync(~0u, q16, 1);
    if ((lane & 1) == 0) *reinterpret_cast<uint32_t*>((RECOMP_DST ? (x8 + (size_t)loc * (size_t)C) : dstRow) + c) = q16 | (peer << 16);
    const uint32_t c0 = __shfl_sync(~0u, code, 0), c1 = __shfl_sync(~0u, code, 16);
    if (lane == 0) sfX[(size_t)kb * cntPad + loc] = (uint16_t)(c0 | (c1 << 8));
  }
  if (__any_sync(~0u, badWarp) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)pair; (void)x8; (void)sfX; (void)lnScale; (void)lnOffset;
  (void)n; (void)r0; (void)qBase; (void)cnt; (void)cntPad; (void)ovf;
#endif
}

#if LF_MXFP8_GRID_BIAS_SM12
// One-time bias weight packer: row-major half Wb[C, heads] -> transposed half wbT[hPad, C] (rows >= heads zeroed).
static __global__ void __launch_bounds__(256)
packBiasWeightsK(const half* __restrict__ Wb, half* __restrict__ wbT, int C, int heads, int hPad,
                 unsigned* __restrict__ ovf) {
#if MX8G12_DEV
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  const int total = hPad * C;
  if (idx >= total) return;
  const int h = idx / C, c = idx - h * C;
  if (h >= heads) {
    wbT[idx] = __float2half(0.f);
    return;
  }
  const half hv = Wb[(size_t)c * (size_t)heads + (size_t)h];
  const float v = __half2float(hv);
  if (!isfinite(v) && ovf) atomicExch(ovf, 1u);
  wbT[idx] = hv;   // (kept as it is: the packed copy outlives this job, and the kernel's own check then sees it in the next one too)
#else
  (void)Wb; (void)wbT; (void)C; (void)heads; (void)hPad; (void)ovf;
#endif
}

// Butterfly reduction of HMAX head accumulators in registers -> lane h (< HMAX) receives sum_over_warp(bAcc[h]).
template <int HMAX>
__device__ __forceinline__ float reduceBiasHeads(const float* bAcc, int lane) {
  if constexpr (HMAX == 4) {
    const bool b0 = (lane & 1) != 0;
    float q0 = (b0 ? bAcc[1] : bAcc[0]) + __shfl_xor_sync(~0u, b0 ? bAcc[0] : bAcc[1], 1);
    float q1 = (b0 ? bAcc[3] : bAcc[2]) + __shfl_xor_sync(~0u, b0 ? bAcc[2] : bAcc[3], 1);
    const bool b1 = (lane & 2) != 0;
    float myB = (b1 ? q1 : q0) + __shfl_xor_sync(~0u, b1 ? q0 : q1, 2);
    myB += __shfl_xor_sync(~0u, myB, 4);
    myB += __shfl_xor_sync(~0u, myB, 8);
    myB += __shfl_xor_sync(~0u, myB, 16);
    return myB;
  } else if constexpr (HMAX == 8) {
    const bool b0 = (lane & 1) != 0;
    float q0 = (b0 ? bAcc[1] : bAcc[0]) + __shfl_xor_sync(~0u, b0 ? bAcc[0] : bAcc[1], 1);
    float q1 = (b0 ? bAcc[3] : bAcc[2]) + __shfl_xor_sync(~0u, b0 ? bAcc[2] : bAcc[3], 1);
    float q2 = (b0 ? bAcc[5] : bAcc[4]) + __shfl_xor_sync(~0u, b0 ? bAcc[4] : bAcc[5], 1);
    float q3 = (b0 ? bAcc[7] : bAcc[6]) + __shfl_xor_sync(~0u, b0 ? bAcc[6] : bAcc[7], 1);
    const bool b1 = (lane & 2) != 0;
    float r0 = (b1 ? q1 : q0) + __shfl_xor_sync(~0u, b1 ? q0 : q1, 2);
    float r1 = (b1 ? q3 : q2) + __shfl_xor_sync(~0u, b1 ? q2 : q3, 2);
    const bool b2 = (lane & 4) != 0;
    float myB = (b2 ? r1 : r0) + __shfl_xor_sync(~0u, b2 ? r0 : r1, 4);
    myB += __shfl_xor_sync(~0u, myB, 8);
    myB += __shfl_xor_sync(~0u, myB, 16);
    return myB;
  } else {
    float myB = 0.f;
#pragma unroll
    for (int h = 0; h < HMAX; ++h) {
      float s = bAcc[h];
#pragma unroll
      for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
      if (lane == h) myB = s;
    }
    return myB;
  }
}

// Coalesced bias store epilogue for 8 warps (8 consecutive loc = blkLoc0 .. blkLoc0+7).
// Uniform barrier: all 256 threads in the CTA execute __syncthreads() unconditionally.
template <bool TR>
__device__ __forceinline__ void storeCoalescedBias(const half* sB, half* __restrict__ biasOut,
                                                   int heads, int n, int biasStride, bool biasSwap,
                                                   size_t qBase, int blkLoc0, int cnt) {
  __syncthreads();
  const int tid = (int)threadIdx.x;
  const unsigned nu = (unsigned)n;
  if (biasSwap == TR) {
    const size_t idx0 = qBase + (size_t)blkLoc0;
    const unsigned u0 = (unsigned)idx0, rl0 = u0 / nu, j0 = u0 - rl0 * nu;
    const bool fast16B = (blkLoc0 + 8 <= cnt) && (j0 + 8u <= nu) && ((j0 & 7u) == 0u);
    if (fast16B) {
      if (tid < heads) {
        half* dstB = biasOut + ((size_t)tid * (size_t)nu + (size_t)rl0) * (size_t)biasStride + j0;
        *reinterpret_cast<uint4*>(dstB) = *reinterpret_cast<const uint4*>(sB + tid * 8);
        if (biasStride > n && j0 + 8u == nu) {
          for (int pk = n; pk < biasStride; ++pk) dstB[pk - j0] = __float2half(0.f);
        }
      }
    } else {
      const int h = tid >> 3, w = tid & 7;
      if (h < heads && blkLoc0 + w < cnt) {
        const size_t idxw = qBase + (size_t)(blkLoc0 + w);
        const unsigned uw = (unsigned)idxw, rlw = uw / nu, jw = uw - rlw * nu;
        half* dstB = biasOut + ((size_t)h * (size_t)nu + (size_t)rlw) * (size_t)biasStride;
        dstB[jw] = sB[h * 8 + w];
        if (biasStride > n && jw + 1u == nu) {
          for (int pk = n; pk < biasStride; ++pk) dstB[pk] = __float2half(0.f);
        }
      }
    }
  } else {
    const int h = tid >> 3, w = tid & 7;
    if (h < heads && blkLoc0 + w < cnt) {
      const size_t idxw = qBase + (size_t)(blkLoc0 + w);
      const unsigned uw = (unsigned)idxw, rlw = uw / nu, jw = uw - rlw * nu;
      const unsigned piw = TR ? jw : rlw, pjw = TR ? rlw : jw;
      const unsigned biw = biasSwap ? pjw : piw, bjw = biasSwap ? piw : pjw;
      half* dstB = biasOut + ((size_t)h * (size_t)nu + (size_t)biw) * (size_t)biasStride;
      dstB[bjw] = sB[h * 8 + w];
      if (biasStride > n && bjw + 1u == nu) {
        for (int pk = n; pk < biasStride; ++pk) dstB[pk] = __float2half(0.f);
      }
    }
  }
}

// Pass 1B+Bias (whole-pair R == n): Fused P16 pair -> 2-pass FP32 LN -> exact FP32-accum bias + bit-identical
// MXFP8 x8/sfX. wbT[HMAX, C] halves stay L1-resident (<= 16 KB, zero SMEM weight reload, 0 B spills).
// For HMAX in {12, 16}, a second pass (H2 = HMAX - 8 heads) reuses v0/v1 in registers (zero extra DRAM reads).
template <int C, bool TR, int HMAX>
static __global__ void __launch_bounds__(256, (C <= 320 && HMAX <= 8) ? 4 : ((C <= 320 && HMAX == 12) ? 3 : 2))
lnQuantBiasPairGridInK(const P16* pair, uint8_t* __restrict__ x8, uint16_t* __restrict__ sfX,
                       const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
                       const half* __restrict__ wbT, half* __restrict__ biasOut,
                       int heads, int n, int biasStride, bool biasSwap, float biasScale,
                       size_t qBase, int cnt, int cntPad, unsigned* __restrict__ ovf) {
#if MX8G12_DEV
  constexpr int NK64 = C / 64;
  constexpr int H1 = HMAX <= 8 ? HMAX : 8;
  constexpr int H2 = HMAX > 8 ? (HMAX - 8) : 0;
  __shared__ __align__(16) half sB[HMAX * 8];
  const int warp = (int)(threadIdx.x >> 5), lane = (int)(threadIdx.x & 31);
  const int blkLoc0 = (int)(blockIdx.x * 8);
  const int loc = blkLoc0 + warp;
  bool badWarp = false;

  if (loc < cnt) {
    const size_t idx = qBase + (size_t)loc;
    size_t srcRow;
    if constexpr (!TR) {
      srcRow = idx;
    } else {
      const unsigned u = (unsigned)idx, nu = (unsigned)n;
      const unsigned rl = u / nu, j = u - rl * nu;
      srcRow = (size_t)j * (size_t)n + (size_t)rl;
    }
    const uint32_t* xp = reinterpret_cast<const uint32_t*>(pair + srcRow * (size_t)C);
    float v0[NK64], v1[NK64], sum = 0.f;
#pragma unroll
    for (int kb = 0; kb < NK64; ++kb) {
      const uint32_t raw = ldCsU32(xp + kb * 32 + lane);
      const float2 f = p2f(*reinterpret_cast<const P162*>(&raw));
      badWarp |= !(isfinite(f.x) && isfinite(f.y));
      v0[kb] = f.x; v1[kb] = f.y;
      sum += f.x + f.y;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
    const float mean = sum * (1.f / (float)C);
    float var = 0.f;
#pragma unroll
    for (int kb = 0; kb < NK64; ++kb) {
      const float d0 = v0[kb] - mean, d1 = v1[kb] - mean;
      v0[kb] = d0; v1[kb] = d1;
      var = fmaf(d0, d0, var);
      var = fmaf(d1, d1, var);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) var += __shfl_xor_sync(~0u, var, o);
    badWarp |= !(isfinite(mean) && isfinite(var));
    const float inv = (var == 0.f && isfinite(mean)) ? rsqrtf(1e-5f) : rsqrtf(var * (1.f / (float)C) + 1e-5f);

    float bAcc[H1];
#pragma unroll
    for (int h = 0; h < H1; ++h) bAcc[h] = 0.f;

    uint8_t* dstRow = x8 + (size_t)loc * (size_t)C;
#pragma unroll
    for (int kb = 0; kb < NK64; ++kb) {
      const int c = kb * 64 + lane * 2;
      const float2 s2 = __ldg(reinterpret_cast<const float2*>(lnScale + c));
      const float2 o2 = __ldg(reinterpret_cast<const float2*>(lnOffset + c));
      const float y0 = fmaf(v0[kb] * inv, s2.x, o2.x);
      const float y1 = fmaf(v1[kb] * inv, s2.y, o2.y);
      badWarp |= !(isfinite(y0) && isfinite(y1));
#pragma unroll
      for (int h = 0; h < H1; ++h) {
        const __half2 wh = __ldg(reinterpret_cast<const __half2*>(wbT + h * C + c));
        const float2 wf = __half22float2(wh);
        bAcc[h] = fmaf(y0, wf.x, fmaf(y1, wf.y, bAcc[h]));
      }
      float m = fmaxf(fabsf(y0), fabsf(y1));
      m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
      m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
      m = fmaxf(m, __shfl_xor_sync(~0u, m, 4));
      m = fmaxf(m, __shfl_xor_sync(~0u, m, 8));
      const uint32_t code = ue8m0Of(m);
      const float invS = ue8m0Inv(code);
      const uint32_t q16 = e4x2(y0 * invS, y1 * invS);
      const uint32_t peer = __shfl_xor_sync(~0u, q16, 1);
      if ((lane & 1) == 0) *reinterpret_cast<uint32_t*>(dstRow + c) = q16 | (peer << 16);
      const uint32_t c0 = __shfl_sync(~0u, code, 0), c1 = __shfl_sync(~0u, code, 16);
      if (lane == 0) sfX[(size_t)kb * cntPad + loc] = (uint16_t)(c0 | (c1 << 8));
    }
    const float myB = reduceBiasHeads<H1>(bAcc, lane);
    const int hLim = heads < H1 ? heads : H1;
    if (lane < hLim) {
      const float sb = biasScale * myB;
      const half hb = __float2half(sb);
      badWarp |= !isfinite(__half2float(hb));
      sB[lane * 8 + warp] = hb;
    }
    if constexpr (H2 > 0) {
#pragma unroll
      for (int h = 0; h < H2; ++h) bAcc[h] = 0.f;
#pragma unroll
      for (int kb = 0; kb < NK64; ++kb) {
        const int c = kb * 64 + lane * 2;
        const float2 s2 = __ldg(reinterpret_cast<const float2*>(lnScale + c));
        const float2 o2 = __ldg(reinterpret_cast<const float2*>(lnOffset + c));
        const float y0 = fmaf(v0[kb] * inv, s2.x, o2.x);
        const float y1 = fmaf(v1[kb] * inv, s2.y, o2.y);
#pragma unroll
        for (int h = 0; h < H2; ++h) {
          const __half2 wh = __ldg(reinterpret_cast<const __half2*>(wbT + (8 + h) * C + c));
          const float2 wf = __half22float2(wh);
          bAcc[h] = fmaf(y0, wf.x, fmaf(y1, wf.y, bAcc[h]));
        }
      }
      const float myB2 = reduceBiasHeads<H2>(bAcc, lane);
      if (lane < H2 && 8 + lane < heads) {
        const float sb = biasScale * myB2;
        const half hb = __float2half(sb);
        badWarp |= !isfinite(__half2float(hb));
        sB[(8 + lane) * 8 + warp] = hb;
      }
    }
  } else if (loc < cntPad && lane == 0) {
#pragma unroll
    for (int kb = 0; kb < NK64; ++kb) sfX[(size_t)kb * cntPad + loc] = 0x7F7Fu;
  }
  storeCoalescedBias<TR>(sB, biasOut, heads, n, biasStride, biasSwap, qBase, blkLoc0, cnt);
  if (__any_sync(~0u, badWarp) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)pair; (void)x8; (void)sfX; (void)lnScale; (void)lnOffset;
  (void)wbT; (void)biasOut; (void)heads; (void)n; (void)biasStride; (void)biasSwap; (void)biasScale;
  (void)qBase; (void)cnt; (void)cntPad; (void)ovf;
#endif
}
#endif

// Pass 2 (gridIn): 2-CTA/SM 128x128x64 2D-TMA SWIZZLE_64B MXFP8 GEMM -> half qkvgOut[prs, N] (+ optional gateBias).
template <int K>
static __global__ void __launch_bounds__(128, 2)
mx8GridInGemm2PK(const __grid_constant__ CUtensorMap tmX, const __grid_constant__ CUtensorMap tmW,
                 const uint16_t* __restrict__ sfX, const uint16_t* __restrict__ sfW,
                 const float* __restrict__ gateBias, half* __restrict__ qkvgOut,
                 int N, int Wd, size_t qBase, int cnt, int cntPad, unsigned* __restrict__ ovf) {
#if MX8G12_DEV
  constexpr int NK64 = K / 64, ST = 3, NW = 4, WM = 64, MT = 4, NT = 8;
  extern __shared__ __align__(512) uint8_t smraw[];
  const uint32_t s0 = su(smraw);
  const uint32_t pad = (512u - (s0 & 511u)) & 511u;
  const uint32_t sbase = s0 + pad;
  uint8_t* sg = smraw + pad;
  const uint32_t bars = sbase + (uint32_t)(ST * STG_BYTES);

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;
  const int t = (int)blockIdx.x;
  const int loc0 = (int)blockIdx.y * 128;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      mb_init(bars + 8 * s, 1);
      mb_init(bars + 8 * (ST + s), NW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  auto issue = [&](int kb) {
    const int s = kb % ST;
    const uint32_t st = sbase + (uint32_t)(s * STG_BYTES), fb = bars + (uint32_t)(8 * s);
    mb_expect(fb, STG_BYTES);
    tma2(st, &tmX, fb, kb * 64, loc0);
    tma2(st + A_BYTES, &tmW, fb, kb * 64, t * 128);
  };
  if (tid == 0) {
#pragma unroll
    for (int kb = 0; kb < ST; ++kb) if (kb < NK64) issue(kb);
  }

  float af[MT][NT][4];
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < NT; ++j) af[i][j][0] = af[i][j][1] = af[i][j][2] = af[i][j][3] = 0.f;

  auto offA = [&](int mt, int kk) -> uint32_t {
    const int row = wm * WM + mt * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ch16 = kk * 2 + (lane >> 4);
    return (uint32_t)(row * 64 + ((ch16 ^ ((row >> 1) & 3)) << 4));
  };
  auto offB = [&](int np_, int kk) -> uint32_t {
    const int row = wn * 64 + np_ * 8 + (lane >> 4) * 8 + (lane & 7);
    const int ch16 = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 64 + ((ch16 ^ ((row >> 1) & 3)) << 4));
  };

  const int rA0 = loc0 + wm * WM + g + ((lane & 1) << 3);
  const int rB0 = wn * 64 + g;
  uint32_t sA[MT], sB[NT], sA_next[MT], sB_next[NT];
  auto loadSF = [&](int kb, uint32_t* dA, uint32_t* dB) {
    const uint16_t* pA = sfX + (size_t)kb * cntPad + rA0;
    const uint16_t* pB = sfW + ((size_t)t * NK64 + kb) * 128 + rB0;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) dA[mt] = (uint32_t)__ldg(pA + mt * 16);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) dB[nt] = (uint32_t)__ldg(pB + nt * 8);
  };
  loadSF(0, sA, sB);
  if (1 < NK64) loadSF(1, sA_next, sB_next);

  for (int kb = 0; kb < NK64; ++kb) {
    const int s = kb % ST;
    if (tid == 0 && kb >= 1 && kb - 1 + ST < NK64) {
      mb_wait(bars + 8 * (ST + (kb - 1) % ST), (uint32_t)(((kb - 1) / ST) & 1));
      issue(kb - 1 + ST);
    }
    __syncwarp();
    mb_wait(bars + 8 * s, (uint32_t)((kb / ST) & 1));
    const uint32_t aT = sbase + (uint32_t)(s * STG_BYTES), bT = aT + A_BYTES;
    uint32_t bReg[NT][2];
    uint32_t aReg[2][4];
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
      for (int np_ = 0; np_ < NT; np_ += 2) {
        uint32_t r[4];
        ldsm4(r, bT + offB(np_, kk));
        bReg[np_][0] = r[0]; bReg[np_][1] = r[1];
        bReg[np_ + 1][0] = r[2]; bReg[np_ + 1][1] = r[3];
      }
      ldsm4(aReg[0], aT + offA(0, kk));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int cur = mt & 1, nxt = cur ^ 1;
        if (mt + 1 < MT) ldsm4(aReg[nxt], aT + offA(mt + 1, kk));
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          if (kk == 0) mx8<0>(af[mt][nt], aReg[cur], bReg[nt][0], bReg[nt][1], sA[mt], sB[nt]);
          else         mx8<1>(af[mt][nt], aReg[cur], bReg[nt][0], bReg[nt][1], sA[mt], sB[nt]);
        }
      }
    }
    fence_async_smem();
    __syncwarp();
    if (lane == 0) mb_arrive(bars + 8 * (ST + s));
    if (kb + 1 < NK64) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) sA[mt] = sA_next[mt];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) sB[nt] = sB_next[nt];
      if (kb + 2 < NK64) loadSF(kb + 2, sA_next, sB_next);
    }
  }

  __syncthreads();
  const int cBase = t * 128 + wn * 64;
  if (cBase >= N) return;
  constexpr int LDO = 72;
  half* Os = reinterpret_cast<half*>(sg) + (size_t)warp * (16 * LDO);
  const int c8 = (lane & 7) * 8, rL = lane >> 3;
#if LF_CHAI_QK32_SM12 && LF_FG2R64_SM12
  const int gateStart = N - Wd;
#else
  const int gateStart = 3 * Wd;
#endif
  const bool hasGB = (gateBias != nullptr) && (cBase + 64 > gateStart);
  bool badEpi = false;

#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int locBaseMt = loc0 + wm * WM + mt * 16;
    const bool live0 = (locBaseMt + g < cnt);
    const bool live1 = (locBaseMt + g + 8 < cnt);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int col = j * 8 + tig * 2;
      float f0 = af[mt][j][0], f1 = af[mt][j][1], f2 = af[mt][j][2], f3 = af[mt][j][3];
      if (hasGB) {
        const int gc = cBase + col;
        if (gc >= gateStart && gc + 1 < N) {
          const float2 gb = __ldg(reinterpret_cast<const float2*>(gateBias + (gc - gateStart)));
          f0 += gb.x; f1 += gb.y; f2 += gb.x; f3 += gb.y;
        }
      }
      const __half2 h0 = __floats2half2_rn(f0, f1);
      const __half2 h1 = __floats2half2_rn(f2, f3);
      uint32_t u0, u1;
      memcpy(&u0, &h0, 4);
      memcpy(&u1, &h1, 4);
      if (live0) badEpi |= ((u0 & 0x7C00u) == 0x7C00u) || ((u0 & 0x7C000000u) == 0x7C000000u);
      if (live1) badEpi |= ((u1 & 0x7C00u) == 0x7C00u) || ((u1 & 0x7C000000u) == 0x7C000000u);
      *reinterpret_cast<__half2*>(Os + g * LDO + col) = h0;
      *reinterpret_cast<__half2*>(Os + (g + 8) * LDO + col) = h1;
    }
    __syncwarp();
    if (cBase + c8 < N) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int rr = k * 4 + rL;
        const int loc = locBaseMt + rr;
        if (loc < cnt) {
          const size_t qG = qBase + (size_t)loc;
          stCsU4(reinterpret_cast<uint4*>(qkvgOut + qG * (size_t)N + cBase + c8),
                 *reinterpret_cast<const uint4*>(Os + rr * LDO + c8));
        }
      }
    }
    if (mt < MT - 1) __syncwarp();
  }
  if (__any_sync(~0u, badEpi) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)tmX; (void)tmW; (void)sfX; (void)sfW; (void)gateBias; (void)qkvgOut;
  (void)N; (void)Wd; (void)qBase; (void)cnt; (void)cntPad; (void)ovf;
#endif
}

// Pass 2 (gridOut trOutChunk): 2-CTA/SM 128x128x64 2D-TMA SWIZZLE_64B MXFP8 GEMM -> P16 pair += residual.
// qG = qBase + loc (< prs <= INT_MAX), b = qG / rows, r = qG % rows, pairIdx = b * n + r0 + r.
// Inner k=0..3 loop steps r by +4 with zero integer divisions for rows >= 4.
template <int WD>
static __global__ void __launch_bounds__(128, 2)
mx8GridOutTrChunkGemm2PK(const __grid_constant__ CUtensorMap tmX, const __grid_constant__ CUtensorMap tmW,
                         const uint16_t* __restrict__ sfX, const uint16_t* __restrict__ sfW,
                         P16* pairPtr, int C, int n, size_t r0, uint32_t rowsU,
                         size_t qBase, int cnt, int cntPad, unsigned* __restrict__ ovf) {
#if MX8G12_DEV
  constexpr int NK64 = WD / 64, ST = 3, NW = 4, WM = 64, MT = 4, NT = 8;
  extern __shared__ __align__(512) uint8_t smraw[];
  const uint32_t s0 = su(smraw);
  const uint32_t pad = (512u - (s0 & 511u)) & 511u;
  const uint32_t sbase = s0 + pad;
  uint8_t* sg = smraw + pad;
  const uint32_t bars = sbase + (uint32_t)(ST * STG_BYTES);

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;
  const int t = (int)blockIdx.x;
  const int loc0 = (int)blockIdx.y * 128;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      mb_init(bars + 8 * s, 1);
      mb_init(bars + 8 * (ST + s), NW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  auto issue = [&](int kb) {
    const int s = kb % ST;
    const uint32_t st = sbase + (uint32_t)(s * STG_BYTES), fb = bars + (uint32_t)(8 * s);
    mb_expect(fb, STG_BYTES);
    tma2(st, &tmX, fb, kb * 64, loc0);
    tma2(st + A_BYTES, &tmW, fb, kb * 64, t * 128);
  };
  if (tid == 0) {
#pragma unroll
    for (int kb = 0; kb < ST; ++kb) if (kb < NK64) issue(kb);
  }

  float af[MT][NT][4];
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < NT; ++j) af[i][j][0] = af[i][j][1] = af[i][j][2] = af[i][j][3] = 0.f;

  auto offA = [&](int mt, int kk) -> uint32_t {
    const int row = wm * WM + mt * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ch16 = kk * 2 + (lane >> 4);
    return (uint32_t)(row * 64 + ((ch16 ^ ((row >> 1) & 3)) << 4));
  };
  auto offB = [&](int np_, int kk) -> uint32_t {
    const int row = wn * 64 + np_ * 8 + (lane >> 4) * 8 + (lane & 7);
    const int ch16 = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 64 + ((ch16 ^ ((row >> 1) & 3)) << 4));
  };

  const int rA0 = loc0 + wm * WM + g + ((lane & 1) << 3);
  const int rB0 = wn * 64 + g;
  uint32_t sA[MT], sB[NT], sA_next[MT], sB_next[NT];
  auto loadSF = [&](int kb, uint32_t* dA, uint32_t* dB) {
    const uint16_t* pA = sfX + (size_t)kb * cntPad + rA0;
    const uint16_t* pB = sfW + ((size_t)t * NK64 + kb) * 128 + rB0;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) dA[mt] = (uint32_t)__ldg(pA + mt * 16);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) dB[nt] = (uint32_t)__ldg(pB + nt * 8);
  };
  loadSF(0, sA, sB);
  if (1 < NK64) loadSF(1, sA_next, sB_next);

  for (int kb = 0; kb < NK64; ++kb) {
    const int s = kb % ST;
    if (tid == 0 && kb >= 1 && kb - 1 + ST < NK64) {
      mb_wait(bars + 8 * (ST + (kb - 1) % ST), (uint32_t)(((kb - 1) / ST) & 1));
      issue(kb - 1 + ST);
    }
    __syncwarp();
    mb_wait(bars + 8 * s, (uint32_t)((kb / ST) & 1));
    const uint32_t aT = sbase + (uint32_t)(s * STG_BYTES), bT = aT + A_BYTES;
    uint32_t bReg[NT][2];
    uint32_t aReg[2][4];
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
      for (int np_ = 0; np_ < NT; np_ += 2) {
        uint32_t r[4];
        ldsm4(r, bT + offB(np_, kk));
        bReg[np_][0] = r[0]; bReg[np_][1] = r[1];
        bReg[np_ + 1][0] = r[2]; bReg[np_ + 1][1] = r[3];
      }
      ldsm4(aReg[0], aT + offA(0, kk));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int cur = mt & 1, nxt = cur ^ 1;
        if (mt + 1 < MT) ldsm4(aReg[nxt], aT + offA(mt + 1, kk));
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          if (kk == 0) mx8<0>(af[mt][nt], aReg[cur], bReg[nt][0], bReg[nt][1], sA[mt], sB[nt]);
          else         mx8<1>(af[mt][nt], aReg[cur], bReg[nt][0], bReg[nt][1], sA[mt], sB[nt]);
        }
      }
    }
    fence_async_smem();
    __syncwarp();
    if (lane == 0) mb_arrive(bars + 8 * (ST + s));
    if (kb + 1 < NK64) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) sA[mt] = sA_next[mt];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) sB[nt] = sB_next[nt];
      if (kb + 2 < NK64) loadSF(kb + 2, sA_next, sB_next);
    }
  }

  __syncthreads();
  const int cBase = t * 128 + wn * 64;
  if (cBase >= C) return;
  constexpr int LDO = 68;
  float* Os = reinterpret_cast<float*>(sg) + (size_t)warp * (16 * LDO);
  const int c8 = (lane & 7) * 8, rL = lane >> 3;
  bool badEpi = false;

#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int locBaseMt = loc0 + wm * WM + mt * 16;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int col = j * 8 + tig * 2;
      *reinterpret_cast<float2*>(Os + g * LDO + col) = make_float2(af[mt][j][0], af[mt][j][1]);
      *reinterpret_cast<float2*>(Os + (g + 8) * LDO + col) = make_float2(af[mt][j][2], af[mt][j][3]);
    }
    __syncwarp();
    if (cBase + c8 < C && locBaseMt + rL < cnt) {
      const uint32_t qFirst = (uint32_t)(qBase + (size_t)(locBaseMt + rL));
      uint32_t bCur = qFirst / rowsU;
      uint32_t rCur = qFirst - bCur * rowsU;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int rr = k * 4 + rL;
        const int loc = locBaseMt + rr;
        if (loc < cnt) {
          const size_t pairIdx = (size_t)bCur * (size_t)n + r0 + (size_t)rCur;
          uint4* dstPtr = reinterpret_cast<uint4*>(pairPtr + pairIdx * (size_t)C + cBase + c8);
          const uint4 oldP = ldCsU4(dstPtr);
          const float4 a0 = *reinterpret_cast<const float4*>(Os + rr * LDO + c8);
          const float4 a1 = *reinterpret_cast<const float4*>(Os + rr * LDO + c8 + 4);
          const float2 p0 = p2f(*reinterpret_cast<const P162*>(&oldP.x));
          const float2 p1 = p2f(*reinterpret_cast<const P162*>(&oldP.y));
          const float2 p2 = p2f(*reinterpret_cast<const P162*>(&oldP.z));
          const float2 p3 = p2f(*reinterpret_cast<const P162*>(&oldP.w));
          const float s0 = p0.x + a0.x, s1 = p0.y + a0.y, s2 = p1.x + a0.z, s3 = p1.y + a0.w;
          const float s4 = p2.x + a1.x, s5 = p2.y + a1.y, s6 = p3.x + a1.z, s7 = p3.y + a1.w;
          uint4 outP;
          const P162 b0 = f2p(s0, s1);
          const P162 b1 = f2p(s2, s3);
          const P162 b2 = f2p(s4, s5);
          const P162 b3 = f2p(s6, s7);
          memcpy(&outP.x, &b0, 4);
          memcpy(&outP.y, &b1, 4);
          memcpy(&outP.z, &b2, 4);
          memcpy(&outP.w, &b3, 4);
#if LF_PAIR_FP16
          constexpr uint32_t P16_EXP_LO = 0x7C00u, P16_EXP_HI = 0x7C000000u;
#else
          constexpr uint32_t P16_EXP_LO = 0x7F80u, P16_EXP_HI = 0x7F800000u;
#endif
          badEpi |= ((outP.x & P16_EXP_LO) == P16_EXP_LO) || ((outP.x & P16_EXP_HI) == P16_EXP_HI) ||
                    ((outP.y & P16_EXP_LO) == P16_EXP_LO) || ((outP.y & P16_EXP_HI) == P16_EXP_HI) ||
                    ((outP.z & P16_EXP_LO) == P16_EXP_LO) || ((outP.z & P16_EXP_HI) == P16_EXP_HI) ||
                    ((outP.w & P16_EXP_LO) == P16_EXP_LO) || ((outP.w & P16_EXP_HI) == P16_EXP_HI);
          stCsU4(dstPtr, outP);
        }
        if (k < 3) {
          rCur += 4u;
          if (rCur >= rowsU) {
            if (rowsU >= 4u) { rCur -= rowsU; ++bCur; }
            else { bCur += rCur / rowsU; rCur %= rowsU; }
          }
        }
      }
    }
    if (mt < MT - 1) __syncwarp();
  }
  if (__any_sync(~0u, badEpi) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)tmX; (void)tmW; (void)sfX; (void)sfW; (void)pairPtr;
  (void)C; (void)n; (void)r0; (void)rowsU; (void)qBase; (void)cnt; (void)cntPad; (void)ovf;
#endif
}

#if LF_MXFP8_GRID_1P256_SM12
// Single-pass zero-scratch C=256 MXFP8 wide gridIn (+ optional fused exact FP32-accum pair bias for HMAX in {4, 8}):
//   - 4-stage power-of-2 2D-TMA SWIZZLE_64B weight ring (ST=4, BM=128, BN=64, 4x2=8w, 2 CTAs/SM <= 49.7 KB SMEM)
//   - Prologue fuses LayerNorm + KITE pre-fmaxf !isfinite + per-32 UE8M0 quant into 32 KB SWIZZLE_64B sX
//     (overlaying 1 KB sSfX + <= 2 KB sB onto stage 3 of sW before stage 3 is issued)
//   - Zero-SMEM, zero-__syncwarp() register-shuffle turn() epilogue -> 120 regs, 0 B stack/spills, 0-ULP bit-exact.
template <bool TR, int HMAX>
static __global__ void __launch_bounds__(256, 2)
mx8GridIn1P256K(const __grid_constant__ CUtensorMap tmW,
                const P16* __restrict__ pair,
                const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
                const uint16_t* __restrict__ sfW,
                const float* __restrict__ gateBias, half* __restrict__ qkvgOut,
                const half* __restrict__ wbT, half* __restrict__ biasOut,
                int heads, int n, int biasStride, bool biasSwap, float biasScale,
                size_t r0, size_t prs, int N, int Wd, unsigned* __restrict__ ovf) {
#if MX8G12_DEV
  constexpr int C = 256, NK64 = 4, BM = 128, BN = 64, WM_W = 4, WN_W = 2, NW = WM_W * WN_W;
  constexpr int WM = BM / WM_W, WN = BN / WN_W, MT = WM / 16, NT = WN / 8, ST = 4;
  constexpr uint32_t X_BYTES = (uint32_t)(NK64 * BM * 64);
  constexpr uint32_t B_BYTES = (uint32_t)(BN * 64);
  static_assert((B_BYTES & 511u) == 0 && (X_BYTES & 511u) == 0, "SWIZZLE_64B 512B alignment");
  static_assert(B_BYTES >= (uint32_t)(NK64 * BM * 2 + HMAX * BM * 2), "sSfX + sB fit in stage 3");

  extern __shared__ __align__(512) uint8_t smraw[];
  const uint32_t s0 = su(smraw), pad = (512u - (s0 & 511u)) & 511u, sbase = s0 + pad;
  uint8_t* sWraw = smraw + pad;
  const uint32_t sWbase = sbase;
  const uint32_t sXbase = sWbase + (uint32_t)(ST * B_BYTES);
  uint8_t* sX = sWraw + (size_t)ST * B_BYTES;
  uint8_t* sTmp = sWraw + (size_t)3 * B_BYTES;
  uint16_t* sSfX = reinterpret_cast<uint16_t*>(sTmp);
  const uint32_t bars = sXbase + X_BYTES;

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;
  const size_t qBase = (size_t)blockIdx.x * BM;
  const int nt64 = (N + 63) >> 6;
  const int gSteps = nt64 * NK64;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      mb_init(bars + 8 * s, 1);
      mb_init(bars + 8 * (ST + s), NW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  auto issueW = [&](int gStep) {
    const int s = gStep & 3;
    const int t64 = gStep >> 2, kb = gStep & 3;
    const uint32_t st = sWbase + (uint32_t)(s * B_BYTES), fb = bars + (uint32_t)(8 * s);
    mb_expect(fb, B_BYTES);
    tma2(st, &tmW, fb, kb * 64, t64 * BN);
  };
  if (tid == 0) {
#pragma unroll
    for (int gs = 0; gs < 3; ++gs) if (gs < gSteps) issueW(gs);
  }

  constexpr int RPW = BM / NW;
  float sc0[NK64], sc1[NK64], of0[NK64], of1[NK64];
#pragma unroll
  for (int kb = 0; kb < NK64; ++kb) {
    const int c = kb * 64 + lane * 2;
    const float2 s2 = __ldg(reinterpret_cast<const float2*>(lnScale + c));
    const float2 o2 = __ldg(reinterpret_cast<const float2*>(lnOffset + c));
    sc0[kb] = s2.x; sc1[kb] = s2.y; of0[kb] = o2.x; of1[kb] = o2.y;
  }

  bool badProl = false;
  for (int rp = 0; rp < RPW; ++rp) {
    const int r = warp + rp * NW;
    const size_t idx = qBase + (size_t)r;
    if (idx < prs) {
      size_t srcRow;
      if constexpr (!TR) {
        srcRow = r0 * (size_t)n + idx;
      } else {
        const unsigned u = (unsigned)idx, nu = (unsigned)n, rl = u / nu, j = u - rl * nu;
        srcRow = (size_t)j * (size_t)n + (r0 + (size_t)rl);
      }
      const uint32_t* xp = reinterpret_cast<const uint32_t*>(pair + srcRow * (size_t)C);
      float v0[NK64], v1[NK64], sum = 0.f;
#pragma unroll
      for (int kb = 0; kb < NK64; ++kb) {
        const uint32_t raw = ldCsU32(xp + kb * 32 + lane);
        const float2 f = p2f(*reinterpret_cast<const P162*>(&raw));
        badProl |= !(isfinite(f.x) && isfinite(f.y));
        v0[kb] = f.x; v1[kb] = f.y;
        sum += f.x + f.y;
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
      const float mean = sum * (1.f / 256.f);
      float var = 0.f;
#pragma unroll
      for (int kb = 0; kb < NK64; ++kb) {
        const float d0 = v0[kb] - mean, d1 = v1[kb] - mean;
        v0[kb] = d0; v1[kb] = d1;
        var = fmaf(d0, d0, var);
        var = fmaf(d1, d1, var);
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) var += __shfl_xor_sync(~0u, var, o);
      badProl |= !(isfinite(mean) && isfinite(var));
      const float inv = (var == 0.f && isfinite(mean)) ? rsqrtf(1e-5f) : rsqrtf(var * (1.f / 256.f) + 1e-5f);

#if LF_MXFP8_GRID_BIAS_SM12
      float bAcc[HMAX > 0 ? HMAX : 1];
      (void)bAcc;
      if constexpr (HMAX > 0) {
#pragma unroll
        for (int h = 0; h < HMAX; ++h) bAcc[h] = 0.f;
      }
#endif

      const int swRow = (r >> 1) & 3;
      const int ch16 = lane >> 3, in16 = (lane & 7) * 2;
      const int swCol = ((ch16 ^ swRow) << 4) + in16;
#pragma unroll
      for (int kb = 0; kb < NK64; ++kb) {
        const float y0 = fmaf(v0[kb] * inv, sc0[kb], of0[kb]);
        const float y1 = fmaf(v1[kb] * inv, sc1[kb], of1[kb]);
        badProl |= !(isfinite(y0) && isfinite(y1));
#if LF_MXFP8_GRID_BIAS_SM12
        if constexpr (HMAX > 0) {
          const int c = kb * 64 + lane * 2;
#pragma unroll
          for (int h = 0; h < HMAX; ++h) {
            const __half2 wh = __ldg(reinterpret_cast<const __half2*>(wbT + h * C + c));
            const float2 wf = __half22float2(wh);
            bAcc[h] = fmaf(y0, wf.x, fmaf(y1, wf.y, bAcc[h]));
          }
        }
#endif
        float m = fmaxf(fabsf(y0), fabsf(y1));
        m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
        m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
        m = fmaxf(m, __shfl_xor_sync(~0u, m, 4));
        m = fmaxf(m, __shfl_xor_sync(~0u, m, 8));
        const uint32_t code = ue8m0Of(m);
        const float invS = ue8m0Inv(code);
        const uint32_t q16 = e4x2(y0 * invS, y1 * invS);
        const uint32_t peer = __shfl_xor_sync(~0u, q16, 1);
        if ((lane & 1) == 0) *reinterpret_cast<uint32_t*>(sX + kb * (BM * 64) + r * 64 + swCol) = q16 | (peer << 16);
        const uint32_t c0 = __shfl_sync(~0u, code, 0), c1 = __shfl_sync(~0u, code, 16);
        if (lane == 0) sSfX[kb * BM + r] = (uint16_t)(c0 | (c1 << 8));
      }
#if LF_MXFP8_GRID_BIAS_SM12
      if constexpr (HMAX > 0) {
        half* sB = reinterpret_cast<half*>(sTmp + NK64 * BM * 2);
        const float myB = reduceBiasHeads<HMAX>(bAcc, lane);
        const int hLim = heads < HMAX ? heads : HMAX;
        if (lane < hLim) {
          const float sb = biasScale * myB;
          const half hb = __float2half(sb);
          badProl |= !isfinite(__half2float(hb));
          sB[lane * BM + r] = hb;
        }
      }
#endif
    } else {
      const int swRow = (r >> 1) & 3;
      const int ch16 = lane >> 3, in16 = (lane & 7) * 2;
      const int swCol = ((ch16 ^ swRow) << 4) + in16;
      if ((lane & 1) == 0) {
#pragma unroll
        for (int kb = 0; kb < NK64; ++kb)
          *reinterpret_cast<uint32_t*>(sX + kb * (BM * 64) + r * 64 + swCol) = 0u;
      }
      if (lane == 0) {
#pragma unroll
        for (int kb = 0; kb < NK64; ++kb) sSfX[kb * BM + r] = 0x7F7Fu;
      }
    }
  }
  if (__any_sync(~0u, badProl) && lane == 0 && ovf) atomicExch(ovf, 1u);
  __syncthreads();

#if LF_MXFP8_GRID_BIAS_SM12
  if constexpr (HMAX > 0) {
    const half* sB = reinterpret_cast<const half*>(sTmp + NK64 * BM * 2);
    const unsigned nu = (unsigned)n;
    if (biasSwap == TR) {
      for (int p = tid; p < heads * 16; p += 256) {
        const int h = p >> 4, grp8 = p & 15;
        const int rStart = grp8 * 8;
        const size_t idx0 = qBase + (size_t)rStart;
        if (idx0 >= prs) continue;
        const unsigned u0 = (unsigned)idx0, rl0 = u0 / nu, j0 = u0 - rl0 * nu;
        const bool fast16B = (idx0 + 8 <= prs) && (j0 + 8u <= nu) && ((j0 & 7u) == 0u);
        if (fast16B) {
          half* dstB = biasOut + ((size_t)h * (size_t)nu + (size_t)rl0) * (size_t)biasStride + j0;
          *reinterpret_cast<uint4*>(dstB) = *reinterpret_cast<const uint4*>(sB + h * BM + rStart);
          if (biasStride > n && j0 + 8u == nu) {
            for (int pk = n; pk < biasStride; ++pk) dstB[pk - j0] = __float2half(0.f);
          }
        } else {
          for (int k = 0; k < 8; ++k) {
            const size_t idxk = idx0 + (size_t)k;
            if (idxk >= prs) break;
            const unsigned uk = (unsigned)idxk, rlk = uk / nu, jk = uk - rlk * nu;
            half* dstB = biasOut + ((size_t)h * (size_t)nu + (size_t)rlk) * (size_t)biasStride;
            dstB[jk] = sB[h * BM + rStart + k];
            if (biasStride > n && jk + 1u == nu) {
              for (int pk = n; pk < biasStride; ++pk) dstB[pk] = __float2half(0.f);
            }
          }
        }
      }
    } else {
      for (int p = tid; p < heads * BM; p += 256) {
        const int h = p >> 7, r = p & 127;
        const size_t idxk = qBase + (size_t)r;
        if (idxk >= prs) continue;
        const unsigned uk = (unsigned)idxk, rlk = uk / nu, jk = uk - rlk * nu;
        const unsigned piw = TR ? jk : rlk, pjw = TR ? rlk : jk;
        const unsigned biw = biasSwap ? pjw : piw, bjw = biasSwap ? piw : pjw;
        half* dstB = biasOut + ((size_t)h * (size_t)nu + (size_t)biw) * (size_t)biasStride;
        dstB[bjw] = sB[h * BM + r];
        if (biasStride > n && bjw + 1u == nu) {
          for (int pk = n; pk < biasStride; ++pk) dstB[pk] = __float2half(0.f);
        }
      }
    }
  } else {
    (void)wbT; (void)biasOut; (void)heads; (void)biasStride; (void)biasSwap; (void)biasScale;
  }
#else
  (void)wbT; (void)biasOut; (void)heads; (void)biasStride; (void)biasSwap; (void)biasScale;
#endif

  uint32_t sA[NK64][MT];
  const int rA0 = wm * WM + g + ((lane & 1) << 3);
#pragma unroll
  for (int kb = 0; kb < NK64; ++kb)
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) sA[kb][mt] = (uint32_t)sSfX[kb * BM + rA0 + mt * 16];
  fence_async_smem();
  __syncthreads();

  if (tid == 0 && 3 < gSteps) issueW(3);

  auto offA = [&](int kb, int mt, int kk) -> uint32_t {
    const int row = wm * WM + mt * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ch16 = kk * 2 + (lane >> 4);
    return (uint32_t)(kb * (BM * 64) + row * 64 + ((ch16 ^ ((row >> 1) & 3)) << 4));
  };
  auto offB = [&](int np_, int kk) -> uint32_t {
    const int row = wn * WN + np_ * 8 + (lane >> 4) * 8 + (lane & 7);
    const int ch16 = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 64 + ((ch16 ^ ((row >> 1) & 3)) << 4));
  };
  auto turn = [&](uint32_t (&w)[4]) {
    const bool o1 = lane & 1, o2 = lane & 2;
    const uint32_t r0 = __shfl_xor_sync(~0u, o1 ? w[0] : w[1], 1), r1 = __shfl_xor_sync(~0u, o1 ? w[2] : w[3], 1);
    if (o1) { w[0] = r0; w[2] = r1; } else { w[1] = r0; w[3] = r1; }
    const uint32_t s0 = __shfl_xor_sync(~0u, o2 ? w[0] : w[2], 2), s1 = __shfl_xor_sync(~0u, o2 ? w[1] : w[3], 2);
    if (o2) { w[0] = s0; w[1] = s1; } else { w[2] = s0; w[3] = s1; }
  };

  const int rB0 = wn * WN + g;
  uint32_t sBReg[NT];
#if LF_CHAI_QK32_SM12 && LF_FG2R64_SM12
  const int gateStart = N - Wd;
#else
  const int gateStart = 3 * Wd;
#endif
  bool badEpi = false;

  for (int t64 = 0; t64 < nt64; ++t64) {
    float af[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
      for (int j = 0; j < NT; ++j) af[i][j][0] = af[i][j][1] = af[i][j][2] = af[i][j][3] = 0.f;

#pragma unroll
    for (int kb = 0; kb < NK64; ++kb) {
      const int gs = t64 * NK64 + kb;
      const int s = gs & 3;
      if (tid == 0 && gs >= 1 && gs - 1 + ST < gSteps) {
        const int prev = gs - 1;
        mb_wait(bars + 8 * (ST + (prev & 3)), (uint32_t)((prev >> 2) & 1));
        issueW(prev + ST);
      }
      const uint16_t* pB = sfW + ((size_t)(t64 >> 1) * NK64 + kb) * 128 + ((t64 & 1) << 6) + rB0;
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) sBReg[nt] = (uint32_t)__ldg(pB + nt * 8);
      __syncwarp();
      mb_wait(bars + 8 * s, (uint32_t)((gs >> 2) & 1));
      const uint32_t bT = sWbase + (uint32_t)(s * B_BYTES);
      uint32_t bReg[NT][2], aReg[2][4];
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
        for (int np_ = 0; np_ < NT; np_ += 2) {
          uint32_t r[4];
          ldsm4(r, bT + offB(np_, kk));
          bReg[np_][0] = r[0]; bReg[np_][1] = r[1];
          bReg[np_ + 1][0] = r[2]; bReg[np_ + 1][1] = r[3];
        }
        ldsm4(aReg[0], sXbase + offA(kb, 0, kk));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const int cur = mt & 1, nxt = cur ^ 1;
          if (mt + 1 < MT) ldsm4(aReg[nxt], sXbase + offA(kb, mt + 1, kk));
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            if (kk == 0) mx8<0>(af[mt][nt], aReg[cur], bReg[nt][0], bReg[nt][1], sA[kb][mt], sBReg[nt]);
            else         mx8<1>(af[mt][nt], aReg[cur], bReg[nt][0], bReg[nt][1], sA[kb][mt], sBReg[nt]);
          }
        }
      }
      fence_async_smem();
      __syncwarp();
      if (lane == 0) mb_arrive(bars + 8 * (ST + s));
    }

    const int cBase = t64 * BN + wn * WN;
    if (cBase < N) {
      const bool hasGB = (gateBias != nullptr) && (cBase + WN > gateStart);
      float2 gbV[NT];
      if (hasGB) {
#pragma unroll
        for (int j = 0; j < NT; ++j) {
          const int gc = cBase + j * 8 + tig * 2;
          gbV[j] = (gc >= gateStart && gc + 1 < N)
              ? __ldg(reinterpret_cast<const float2*>(gateBias + (gc - gateStart)))
              : make_float2(0.f, 0.f);
        }
      }
      const int cDst = cBase + tig * 8;
      const bool colOk = (cDst < N);
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const size_t qBaseMt = qBase + (size_t)(wm * WM + mt * 16);
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
          const size_t qRow = qBaseMt + (size_t)(hr * 8 + g);
          const bool liveRow = (qRow < prs);
          uint32_t hw[4];
#pragma unroll
          for (int j = 0; j < NT; ++j) {
            const float* fv = af[mt][j];
            float f0 = hr == 0 ? fv[0] : fv[2];
            float f1 = hr == 0 ? fv[1] : fv[3];
            if (hasGB) { f0 += gbV[j].x; f1 += gbV[j].y; }
            const __half2 h = __floats2half2_rn(f0, f1);
            uint32_t u;
            memcpy(&u, &h, 4);
            if (liveRow && colOk) badEpi |= ((u & 0x7C00u) == 0x7C00u) || ((u & 0x7C000000u) == 0x7C000000u);
            hw[j] = u;
          }
          turn(hw);
          if (liveRow && colOk) {
            stCsU4(reinterpret_cast<uint4*>(qkvgOut + qRow * (size_t)N + cDst),
                   make_uint4(hw[0], hw[1], hw[2], hw[3]));
          }
        }
      }
    }
  }
  if (__any_sync(~0u, badEpi) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)tmW; (void)pair; (void)lnScale; (void)lnOffset; (void)sfW; (void)gateBias; (void)qkvgOut;
  (void)wbT; (void)biasOut; (void)heads; (void)n; (void)biasStride; (void)biasSwap; (void)biasScale;
  (void)r0; (void)prs; (void)N; (void)Wd; (void)ovf;
#endif
}
#endif

#if LF_MXFP8_GRID_1PWIDE_SM12
// Single-pass zero-scratch C in {320, 384} wide gridIn (BM=96, BN=64, 3x2=6w=192th, 2 CTAs/SM <= 49.7 KB SMEM,
// 0 spills, 128-143 regs): C=320 uses ST=4 (47,680 B), C=384 uses ST=3 (49,712 B).
// 0-ULP bit-exact to 2-pass lnQuantPairGridInK/lnQuantBiasPairGridInK + mx8GridInGemm2PK.
template <int C, bool TR, int HMAX>
static __global__ void __launch_bounds__(192, 2)
mx8GridIn1PWideK(const __grid_constant__ CUtensorMap tmW,
                 const P16* __restrict__ pair, const float* __restrict__ lnScale,
                 const float* __restrict__ lnOffset, const uint16_t* __restrict__ sfW,
                 const float* __restrict__ gateBias, half* __restrict__ qkvgOut,
                 const half* __restrict__ wbT, half* __restrict__ biasOut,
                 int heads, int n, int biasStride, bool biasSwap, float biasScale,
                 size_t r0, size_t prs, int N, int Wd, unsigned* __restrict__ ovf) {
#if MX8G12_DEV
  constexpr int NK64 = C / 64, BM = 96, BN = 64, WM_W = 3, WN_W = 2, NW = WM_W * WN_W;
  constexpr int WM = BM / WM_W, WN = BN / WN_W, MT = WM / 16, NT = WN / 8;
  constexpr int ST = (C <= 320) ? 4 : 3;
  constexpr uint32_t X_BYTES = (uint32_t)(NK64 * BM * 64);
  constexpr uint32_t B_BYTES = (uint32_t)(BN * 64);
  static_assert((B_BYTES & 511u) == 0 && (X_BYTES & 511u) == 0, "SWIZZLE_64B 512B alignment");
  static_assert(B_BYTES >= (uint32_t)(NK64 * BM * 2 + HMAX * BM * 2), "sSfX + sB fit in last stage");

  extern __shared__ __align__(512) uint8_t smraw[];
  const uint32_t s0 = su(smraw), pad = (512u - (s0 & 511u)) & 511u, sbase = s0 + pad;
  uint8_t* sWraw = smraw + pad;
  const uint32_t sWbase = sbase;
  const uint32_t sXbase = sWbase + (uint32_t)(ST * B_BYTES);
  uint8_t* sX = sWraw + (size_t)ST * B_BYTES;
  uint8_t* sTmp = sWraw + (size_t)(ST - 1) * B_BYTES;
  uint16_t* sSfX = reinterpret_cast<uint16_t*>(sTmp);
  const uint32_t bars = sXbase + X_BYTES;

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;
  const size_t qBase = (size_t)blockIdx.x * BM;
  const int nt64 = (N + 63) >> 6;
  const int gSteps = nt64 * NK64;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      mb_init(bars + 8 * s, 1);
      mb_init(bars + 8 * (ST + s), NW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  auto issueW = [&](int s, int t64, int kb) {
    const uint32_t st = sWbase + (uint32_t)(s * B_BYTES), fb = bars + (uint32_t)(8 * s);
    mb_expect(fb, B_BYTES);
    tma2(st, &tmW, fb, kb * 64, t64 * BN);
  };
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST - 1; ++s) if (s < gSteps) issueW(s, 0, s);
  }

  constexpr int RPW = BM / NW;
  float sc0[NK64], sc1[NK64], of0[NK64], of1[NK64];
#pragma unroll
  for (int kb = 0; kb < NK64; ++kb) {
    const int c = kb * 64 + lane * 2;
    const float2 s2 = __ldg(reinterpret_cast<const float2*>(lnScale + c));
    const float2 o2 = __ldg(reinterpret_cast<const float2*>(lnOffset + c));
    sc0[kb] = s2.x; sc1[kb] = s2.y; of0[kb] = o2.x; of1[kb] = o2.y;
  }

  bool badProl = false;
  for (int rp = 0; rp < RPW; ++rp) {
    const int r = warp + rp * NW;
    const size_t idx = qBase + (size_t)r;
    if (idx < prs) {
      size_t srcRow;
      if constexpr (!TR) {
        srcRow = r0 * (size_t)n + idx;
      } else {
        const unsigned u = (unsigned)idx, nu = (unsigned)n, rl = u / nu, j = u - rl * nu;
        srcRow = (size_t)j * (size_t)n + (r0 + (size_t)rl);
      }
      const uint32_t* xp = reinterpret_cast<const uint32_t*>(pair + srcRow * (size_t)C);
      float v0[NK64], v1[NK64], sum = 0.f;
#pragma unroll
      for (int kb = 0; kb < NK64; ++kb) {
        const uint32_t raw = ldCsU32(xp + kb * 32 + lane);
        const float2 f = p2f(*reinterpret_cast<const P162*>(&raw));
        badProl |= !(isfinite(f.x) && isfinite(f.y));
        v0[kb] = f.x; v1[kb] = f.y;
        sum += f.x + f.y;
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
      const float mean = sum * (1.f / (float)C);
      float var = 0.f;
#pragma unroll
      for (int kb = 0; kb < NK64; ++kb) {
        const float d0 = v0[kb] - mean, d1 = v1[kb] - mean;
        v0[kb] = d0; v1[kb] = d1;
        var = fmaf(d0, d0, var);
        var = fmaf(d1, d1, var);
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) var += __shfl_xor_sync(~0u, var, o);
      badProl |= !(isfinite(mean) && isfinite(var));
      const float inv = (var == 0.f && isfinite(mean)) ? rsqrtf(1e-5f) : rsqrtf(var * (1.f / (float)C) + 1e-5f);

#if LF_MXFP8_GRID_BIAS_SM12
      float bAcc[HMAX > 0 ? HMAX : 1];
      (void)bAcc;
      if constexpr (HMAX > 0) {
#pragma unroll
        for (int h = 0; h < HMAX; ++h) bAcc[h] = 0.f;
      }
#endif

      const int swRow = (r >> 1) & 3;
      const int ch16 = lane >> 3, in16 = (lane & 7) * 2;
      const int swCol = ((ch16 ^ swRow) << 4) + in16;
#pragma unroll
      for (int kb = 0; kb < NK64; ++kb) {
        const float y0 = fmaf(v0[kb] * inv, sc0[kb], of0[kb]);
        const float y1 = fmaf(v1[kb] * inv, sc1[kb], of1[kb]);
        badProl |= !(isfinite(y0) && isfinite(y1));
#if LF_MXFP8_GRID_BIAS_SM12
        if constexpr (HMAX > 0) {
          const int c = kb * 64 + lane * 2;
#pragma unroll
          for (int h = 0; h < HMAX; ++h) {
            const __half2 wh = __ldg(reinterpret_cast<const __half2*>(wbT + h * C + c));
            const float2 wf = __half22float2(wh);
            bAcc[h] = fmaf(y0, wf.x, fmaf(y1, wf.y, bAcc[h]));
          }
        }
#endif
        float m = fmaxf(fabsf(y0), fabsf(y1));
        m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
        m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
        m = fmaxf(m, __shfl_xor_sync(~0u, m, 4));
        m = fmaxf(m, __shfl_xor_sync(~0u, m, 8));
        const uint32_t code = ue8m0Of(m);
        const float invS = ue8m0Inv(code);
        const uint32_t q16 = e4x2(y0 * invS, y1 * invS);
        const uint32_t peer = __shfl_xor_sync(~0u, q16, 1);
        if ((lane & 1) == 0) *reinterpret_cast<uint32_t*>(sX + kb * (BM * 64) + r * 64 + swCol) = q16 | (peer << 16);
        const uint32_t c0 = __shfl_sync(~0u, code, 0), c1 = __shfl_sync(~0u, code, 16);
        if (lane == 0) sSfX[kb * BM + r] = (uint16_t)(c0 | (c1 << 8));
      }
#if LF_MXFP8_GRID_BIAS_SM12
      if constexpr (HMAX > 0) {
        half* sB = reinterpret_cast<half*>(sTmp + NK64 * BM * 2);
        const float myB = reduceBiasHeads<HMAX>(bAcc, lane);
        const int hLim = heads < HMAX ? heads : HMAX;
        if (lane < hLim) {
          const float sb = biasScale * myB;
          const half hb = __float2half(sb);
          badProl |= !isfinite(__half2float(hb));
          sB[lane * BM + r] = hb;
        }
      }
#endif
    } else {
      const int swRow = (r >> 1) & 3;
      const int ch16 = lane >> 3, in16 = (lane & 7) * 2;
      const int swCol = ((ch16 ^ swRow) << 4) + in16;
      if ((lane & 1) == 0) {
#pragma unroll
        for (int kb = 0; kb < NK64; ++kb)
          *reinterpret_cast<uint32_t*>(sX + kb * (BM * 64) + r * 64 + swCol) = 0u;
      }
      if (lane == 0) {
#pragma unroll
        for (int kb = 0; kb < NK64; ++kb) sSfX[kb * BM + r] = 0x7F7Fu;
      }
    }
  }
  if (__any_sync(~0u, badProl) && lane == 0 && ovf) atomicExch(ovf, 1u);
  __syncthreads();

#if LF_MXFP8_GRID_BIAS_SM12
  if constexpr (HMAX > 0) {
    const half* sB = reinterpret_cast<const half*>(sTmp + NK64 * BM * 2);
    const unsigned nu = (unsigned)n;
    if (biasSwap == TR) {
      for (int p = tid; p < heads * (BM / 8); p += NW * 32) {
        const int h = p / (BM / 8), grp8 = p - h * (BM / 8);
        const int rStart = grp8 * 8;
        const size_t idx0 = qBase + (size_t)rStart;
        if (idx0 >= prs) continue;
        const unsigned u0 = (unsigned)idx0, rl0 = u0 / nu, j0 = u0 - rl0 * nu;
        const bool fast16B = (idx0 + 8 <= prs) && (j0 + 8u <= nu) && ((j0 & 7u) == 0u);
        if (fast16B) {
          half* dstB = biasOut + ((size_t)h * (size_t)nu + (size_t)rl0) * (size_t)biasStride + j0;
          *reinterpret_cast<uint4*>(dstB) = *reinterpret_cast<const uint4*>(sB + h * BM + rStart);
          if (biasStride > n && j0 + 8u == nu) {
            for (int pk = n; pk < biasStride; ++pk) dstB[pk - j0] = __float2half(0.f);
          }
        } else {
          for (int k = 0; k < 8; ++k) {
            const size_t idxk = idx0 + (size_t)k;
            if (idxk >= prs) break;
            const unsigned uk = (unsigned)idxk, rlk = uk / nu, jk = uk - rlk * nu;
            half* dstB = biasOut + ((size_t)h * (size_t)nu + (size_t)rlk) * (size_t)biasStride;
            dstB[jk] = sB[h * BM + rStart + k];
            if (biasStride > n && jk + 1u == nu) {
              for (int pk = n; pk < biasStride; ++pk) dstB[pk] = __float2half(0.f);
            }
          }
        }
      }
    } else {
      for (int p = tid; p < heads * BM; p += NW * 32) {
        const int h = p / BM, r = p - h * BM;
        const size_t idxk = qBase + (size_t)r;
        if (idxk >= prs) continue;
        const unsigned uk = (unsigned)idxk, rlk = uk / nu, jk = uk - rlk * nu;
        const unsigned piw = TR ? jk : rlk, pjw = TR ? rlk : jk;
        const unsigned biw = biasSwap ? pjw : piw, bjw = biasSwap ? piw : pjw;
        half* dstB = biasOut + ((size_t)h * (size_t)nu + (size_t)biw) * (size_t)biasStride;
        dstB[bjw] = sB[h * BM + r];
        if (biasStride > n && bjw + 1u == nu) {
          for (int pk = n; pk < biasStride; ++pk) dstB[pk] = __float2half(0.f);
        }
      }
    }
  } else {
    (void)wbT; (void)biasOut; (void)heads; (void)biasStride; (void)biasSwap; (void)biasScale;
  }
#else
  (void)wbT; (void)biasOut; (void)heads; (void)biasStride; (void)biasSwap; (void)biasScale;
#endif

  uint32_t sA[NK64][MT];
  const int rA0 = wm * WM + g + ((lane & 1) << 3);
#pragma unroll
  for (int kb = 0; kb < NK64; ++kb)
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) sA[kb][mt] = (uint32_t)sSfX[kb * BM + rA0 + mt * 16];
  fence_async_smem();
  __syncthreads();

  if (tid == 0 && (ST - 1) < gSteps) issueW(ST - 1, 0, ST - 1);

  auto offA = [&](int kb, int mt, int kk) -> uint32_t {
    const int row = wm * WM + mt * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ch16 = kk * 2 + (lane >> 4);
    return (uint32_t)(kb * (BM * 64) + row * 64 + ((ch16 ^ ((row >> 1) & 3)) << 4));
  };
  auto offB = [&](int np_, int kk) -> uint32_t {
    const int row = wn * WN + np_ * 8 + (lane >> 4) * 8 + (lane & 7);
    const int ch16 = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 64 + ((ch16 ^ ((row >> 1) & 3)) << 4));
  };
  auto turn = [&](uint32_t (&w)[4]) {
    const bool o1 = lane & 1, o2 = lane & 2;
    const uint32_t r0 = __shfl_xor_sync(~0u, o1 ? w[0] : w[1], 1), r1 = __shfl_xor_sync(~0u, o1 ? w[2] : w[3], 1);
    if (o1) { w[0] = r0; w[2] = r1; } else { w[1] = r0; w[3] = r1; }
    const uint32_t s0 = __shfl_xor_sync(~0u, o2 ? w[0] : w[2], 2), s1 = __shfl_xor_sync(~0u, o2 ? w[1] : w[3], 2);
    if (o2) { w[0] = s0; w[1] = s1; } else { w[2] = s0; w[3] = s1; }
  };

  const int rB0 = wn * WN + g;
  uint32_t sBReg[NT];
  const int gateStart = 3 * Wd;
  bool badEpi = false;

  int curS = 0, curPh = 0, prevS = 0, prevPh = 0;
  int nextT = 0, nextK = ST;
  while (nextK >= NK64) { nextK -= NK64; ++nextT; }

  for (int t64 = 0; t64 < nt64; ++t64) {
    float af[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
      for (int j = 0; j < NT; ++j) af[i][j][0] = af[i][j][1] = af[i][j][2] = af[i][j][3] = 0.f;

#pragma unroll
    for (int kb = 0; kb < NK64; ++kb) {
      const int gs = t64 * NK64 + kb;
      if (tid == 0 && gs >= 1 && nextT < nt64) {
        mb_wait(bars + 8 * (ST + prevS), (uint32_t)prevPh);
        issueW(prevS, nextT, nextK);
        if (++nextK == NK64) { nextK = 0; ++nextT; }
      }
      const uint16_t* pB = sfW + ((size_t)(t64 >> 1) * NK64 + kb) * 128 + ((t64 & 1) << 6) + rB0;
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) sBReg[nt] = (uint32_t)__ldg(pB + nt * 8);
      __syncwarp();
      mb_wait(bars + 8 * curS, (uint32_t)curPh);
      const uint32_t bT = sWbase + (uint32_t)(curS * B_BYTES);
      uint32_t bReg[NT][2], aReg[2][4];
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
        for (int np_ = 0; np_ < NT; np_ += 2) {
          uint32_t r[4];
          ldsm4(r, bT + offB(np_, kk));
          bReg[np_][0] = r[0]; bReg[np_][1] = r[1];
          bReg[np_ + 1][0] = r[2]; bReg[np_ + 1][1] = r[3];
        }
        ldsm4(aReg[0], sXbase + offA(kb, 0, kk));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const int cur = mt & 1, nxt = cur ^ 1;
          if (mt + 1 < MT) ldsm4(aReg[nxt], sXbase + offA(kb, mt + 1, kk));
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            if (kk == 0) mx8<0>(af[mt][nt], aReg[cur], bReg[nt][0], bReg[nt][1], sA[kb][mt], sBReg[nt]);
            else         mx8<1>(af[mt][nt], aReg[cur], bReg[nt][0], bReg[nt][1], sA[kb][mt], sBReg[nt]);
          }
        }
      }
      fence_async_smem();
      __syncwarp();
      if (lane == 0) mb_arrive(bars + 8 * (ST + curS));
      prevS = curS; prevPh = curPh;
      if (++curS == ST) { curS = 0; curPh ^= 1; }
    }

    const int cBase = t64 * BN + wn * WN;
    if (cBase < N) {
      const bool hasGB = (gateBias != nullptr) && (cBase + WN > gateStart);
      float2 gbV[NT];
      if (hasGB) {
#pragma unroll
        for (int j = 0; j < NT; ++j) {
          const int gc = cBase + j * 8 + tig * 2;
          gbV[j] = (gc >= gateStart && gc + 1 < N)
              ? __ldg(reinterpret_cast<const float2*>(gateBias + (gc - gateStart)))
              : make_float2(0.f, 0.f);
        }
      }
      const int cDst = cBase + tig * 8;
      const bool colOk = (cDst < N);
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const size_t qBaseMt = qBase + (size_t)(wm * WM + mt * 16);
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
          const size_t qRow = qBaseMt + (size_t)(hr * 8 + g);
          const bool liveRow = (qRow < prs);
          uint32_t hw[4];
#pragma unroll
          for (int j = 0; j < NT; ++j) {
            const float* fv = af[mt][j];
            float f0 = hr == 0 ? fv[0] : fv[2];
            float f1 = hr == 0 ? fv[1] : fv[3];
            if (hasGB) { f0 += gbV[j].x; f1 += gbV[j].y; }
            const __half2 h = __floats2half2_rn(f0, f1);
            uint32_t u;
            memcpy(&u, &h, 4);
            if (liveRow && colOk) badEpi |= ((u & 0x7C00u) == 0x7C00u) || ((u & 0x7C000000u) == 0x7C000000u);
            hw[j] = u;
          }
          turn(hw);
          if (liveRow && colOk) {
            stCsU4(reinterpret_cast<uint4*>(qkvgOut + qRow * (size_t)N + cDst),
                   make_uint4(hw[0], hw[1], hw[2], hw[3]));
          }
        }
      }
    }
  }
  if (__any_sync(~0u, badEpi) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)tmW; (void)pair; (void)lnScale; (void)lnOffset; (void)sfW; (void)gateBias; (void)qkvgOut;
  (void)wbT; (void)biasOut; (void)heads; (void)n; (void)biasStride; (void)biasSwap; (void)biasScale;
  (void)r0; (void)prs; (void)N; (void)Wd; (void)ovf;
#endif
}
#endif

#if LF_MXFP8_GRID_1PBIG_SM12
// 1-CTA/SM BN=128 single-pass zero-scratch wide gridIn for C in {320, 384, 512} (+ C=448 & heads 9..16 under 1PBIG_EXT):
//   C=320: BM=192, BN=128, 3x4=12w (384th), ST=3 -> 86,576 B SMEM, 0 B spills
//   C=384: BM=192, BN=128, 3x4=12w (384th), ST=3 -> 98,864 B SMEM, 0 B spills
//   C=448: BM=128 (4x4=16w, 82,480 B) / BM=160 (5x4=20w, 96,816 B), ST=3, 0 B spills (1PBIG_EXT)
//   C=512: BM=128, BN=128, 4x4=16w (512th), ST=3 -> 90,672 B SMEM, 0 B spills
// Reuses existing 128-row tmW; sSfX + sB (<= 8,064 B) overlay stage 2 (8,192 B) before stage 2 is issued.
// 0-ULP bit-exact to 2-pass lnQuantPairGridInK / lnQuantBiasPairGridInK + mx8GridInGemm2PK.
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
struct Vt8Pad16Div {
  uint32_t mul;
  uint32_t shr;
  int n16;
  uint32_t rows;
};
#if LF_MXFP8_GRID_1PBIG_EXT_SM12
static inline Vt8Pad16Div makeVt8Pad16Div(int n16, uint32_t rows) {
  Vt8Pad16Div fd{0u, 0u, n16, rows};
  const uint32_t d = (uint32_t)n16;
  if (d <= 1u) return fd;
  uint32_t l = 0u;
  while ((1ull << l) < (uint64_t)d) ++l;
  const uint64_t m = ((1ull << (32u + l)) + (uint64_t)d - 1ull) / (uint64_t)d;
  fd.mul = (uint32_t)(m - (1ull << 32));
  fd.shr = l;
  return fd;
}
#endif
__device__ __forceinline__ uint32_t vt8Pad16DivU32(uint32_t u, uint32_t mul, uint32_t shr) {
  const uint32_t t = __umulhi(u, mul);
  return (t + ((u - t) >> 1)) >> (shr - 1u);
}
#endif

template <int C, bool TR, int HMAX, int BM_OVR = 0
#if LF_MOL1_F8L128_SM12
          , bool F8OUT = false
#endif
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
          , bool PAD16 = false
#endif
         >
static __global__ void __launch_bounds__(((BM_OVR ? (BM_OVR / 32) : (C == 512 ? 4 : 3)) * 4) * 32, 1)
mx8GridIn1PBigK(const __grid_constant__ CUtensorMap tmW,
                const P16* __restrict__ pair, const float* __restrict__ lnScale,
                const float* __restrict__ lnOffset, const uint16_t* __restrict__ sfW,
                const float* __restrict__ gateBias, half* __restrict__ qkvgOut,
                const half* __restrict__ wbT, half* __restrict__ biasOut,
                int heads, int n, int biasStride, bool biasSwap, float biasScale,
                size_t r0, size_t prs, int N, int Wd, unsigned* __restrict__ ovf
#if LF_MOL1_F8L128_SM12
                , uint8_t* __restrict__ q8Out = nullptr, uint8_t* __restrict__ k8Out = nullptr,
                uint8_t* __restrict__ v8Out = nullptr, half* __restrict__ g16Out = nullptr, float qScale8 = 1.f
#if LF_MOL1_F8L128_VT8_SM12
                , uint8_t* __restrict__ vt8Out = nullptr, int nk = 0
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
                , Vt8Pad16Div p16d = {0u, 0u, 0, 0u}
#endif
#endif
#endif
               ) {
#if MX8G12_DEV
  constexpr int NK64 = C / 64, BM = BM_OVR ? BM_OVR : ((C == 512) ? 128 : 192), BN = 128;
  constexpr int WM_W = BM_OVR ? (BM_OVR / 32) : ((C == 512) ? 4 : 3), WN_W = 4, NW = WM_W * WN_W;
  constexpr int WM = BM / WM_W, WN = BN / WN_W, MT = WM / 16, NT = WN / 8, ST = 3;
#if LF_MXFP8_GRID_BIAS_SM12
  constexpr int H1 = HMAX <= 8 ? HMAX : 8;
#endif
  constexpr uint32_t X_BYTES = (uint32_t)(NK64 * BM * 64);
  constexpr uint32_t B_BYTES = (uint32_t)(BN * 64);
  static_assert(WN == 32 && NT == 4, "WN=32 register-shuffle epilogue");
  static_assert((B_BYTES & 511u) == 0 && (X_BYTES & 511u) == 0, "SWIZZLE_64B 512B alignment");
  static_assert(((NK64 * BM * 2) & 15u) == 0, "sB 16B alignment for vectorized bias store");
  static_assert(B_BYTES >= (uint32_t)(NK64 * BM * 2 + HMAX * BM * 2), "sSfX + sB fit in stage ST-1");

  extern __shared__ __align__(512) uint8_t smraw[];
  const uint32_t s0 = su(smraw), pad = (512u - (s0 & 511u)) & 511u, sbase = s0 + pad;
  uint8_t* sWraw = smraw + pad;
  const uint32_t sWbase = sbase;
  const uint32_t sXbase = sWbase + (uint32_t)(ST * B_BYTES);
  uint8_t* sX = sWraw + (size_t)ST * B_BYTES;
  uint8_t* sTmp = sWraw + (size_t)(ST - 1) * B_BYTES;
  uint16_t* sSfX = reinterpret_cast<uint16_t*>(sTmp);
  const uint32_t bars = sXbase + X_BYTES;

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp >> 2, wn = warp & 3;
  const size_t qBase = (size_t)blockIdx.x * BM;
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
#ifndef LF_WIDE_F8L128_SM12
#define LF_WIDE_F8L128_SM12 0
#endif
  constexpr bool USE_PAD16 = PAD16 && F8OUT && (C == 320 || (C == 448 && BM == 128) || ((LF_WIDE_F8L128_SM12 & 1) && C == 256) || ((LF_WIDE_F8L128_SM12 & 4) && C == 512));
  constexpr size_t OFF_P16 = (size_t)ST * B_BYTES + (size_t)X_BYTES + (size_t)(2 * ST) * 8u;
  constexpr size_t OFF_SV_CHK = ((OFF_P16 + 511u) & ~(size_t)511u);
  static_assert(!USE_PAD16 || (((OFF_P16 & 15u) == 0u) && (OFF_P16 + 16u <= OFF_SV_CHK)), "sP16 fits in post-bars gap");
  uint4* sP16 = reinterpret_cast<uint4*>(sWraw + OFF_P16);
  auto loadP16 = [&]() -> uint4 { return *reinterpret_cast<const uint4*>(sP16); };
  auto mapLocalP = [&](uint4 p16, int rLoc, size_t& realIdx, unsigned& rlOut, unsigned& jOut) -> bool {
    if ((uint32_t)rLoc >= p16.w) return false;
    const bool in0 = ((uint32_t)rLoc < p16.z);
    rlOut = in0 ? p16.x : (p16.x + 1u);
    jOut  = in0 ? (p16.y + (uint32_t)rLoc) : ((uint32_t)rLoc - p16.z);
    if (jOut >= (uint32_t)n) return false;
    realIdx = (size_t)rlOut * (size_t)n + (size_t)jOut;
    return true;
  };
  auto mapLiveP = [&](uint4 p16, int rLoc) -> bool {
    if ((uint32_t)rLoc >= p16.w) return false;
    const uint32_t jOut = ((uint32_t)rLoc < p16.z) ? (p16.y + (uint32_t)rLoc) : ((uint32_t)rLoc - p16.z);
    return jOut < (uint32_t)n;
  };
  (void)sP16; (void)loadP16; (void)mapLocalP; (void)mapLiveP;
#endif
  const int nt128 = (N + 127) >> 7;
  const int gSteps = nt128 * NK64;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      mb_init(bars + 8 * s, 1);
      mb_init(bars + 8 * (ST + s), NW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
    if constexpr (USE_PAD16) {
      const uint32_t n16u = (uint32_t)p16d.n16;
      const size_t vPrs = (size_t)p16d.rows * (size_t)n16u;
      const uint32_t vRl0 = vt8Pad16DivU32((uint32_t)qBase, p16d.mul, p16d.shr);
      const uint32_t vPos0 = (uint32_t)qBase - vRl0 * n16u;
      const uint32_t vSplit = n16u - vPos0;  // uncapped (KITE #8245568490)
      const uint32_t vRem = (vPrs > qBase) ? (uint32_t)((vPrs - qBase < (size_t)BM) ? (vPrs - qBase) : (size_t)BM) : 0u;
      *sP16 = make_uint4(vRl0, vPos0, vSplit, vRem);
    }
#endif
  }
  __syncthreads();

  auto issueW = [&](int s, int tB, int kb) {
    const uint32_t st = sWbase + (uint32_t)(s * B_BYTES), fb = bars + (uint32_t)(8 * s);
    mb_expect(fb, B_BYTES);
    tma2(st, &tmW, fb, kb * 64, tB * BN);
  };
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST - 1; ++s) if (s < gSteps) issueW(s, 0, s);
  }

  constexpr int RPW = BM / NW;
  float sc0[NK64], sc1[NK64], of0[NK64], of1[NK64];
#pragma unroll
  for (int kb = 0; kb < NK64; ++kb) {
    const int c = kb * 64 + lane * 2;
    const float2 s2 = __ldg(reinterpret_cast<const float2*>(lnScale + c));
    const float2 o2 = __ldg(reinterpret_cast<const float2*>(lnOffset + c));
    sc0[kb] = s2.x; sc1[kb] = s2.y; of0[kb] = o2.x; of1[kb] = o2.y;
  }

#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
  const uint4 p16_ph1 = USE_PAD16 ? loadP16() : make_uint4(0u, 0u, 0u, 0u);
  (void)p16_ph1;
#endif
  bool badProl = false;
  for (int rp = 0; rp < RPW; ++rp) {
    const int r = warp + rp * NW;
    size_t idx = qBase + (size_t)r;
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
    unsigned rlP = 0u, jP = 0u;
    bool okP1;
    if constexpr (USE_PAD16) okP1 = mapLocalP(p16_ph1, r, idx, rlP, jP);
    else okP1 = (idx < prs);
    if (okP1) {
      size_t srcRow;
      if constexpr (USE_PAD16) {
        srcRow = TR ? ((size_t)jP * (size_t)n + (r0 + (size_t)rlP)) : (r0 * (size_t)n + idx);
      } else if constexpr (!TR) {
        srcRow = r0 * (size_t)n + idx;
      } else {
        const unsigned u = (unsigned)idx, nu = (unsigned)n, rl = u / nu, j = u - rl * nu;
        srcRow = (size_t)j * (size_t)n + (r0 + (size_t)rl);
      }
#else
    if (idx < prs) {
      size_t srcRow;
      if constexpr (!TR) {
        srcRow = r0 * (size_t)n + idx;
      } else {
        const unsigned u = (unsigned)idx, nu = (unsigned)n, rl = u / nu, j = u - rl * nu;
        srcRow = (size_t)j * (size_t)n + (r0 + (size_t)rl);
      }
#endif
      const uint32_t* xp = reinterpret_cast<const uint32_t*>(pair + srcRow * (size_t)C);
      float v0[NK64], v1[NK64], sum = 0.f;
#pragma unroll
      for (int kb = 0; kb < NK64; ++kb) {
        const uint32_t raw = ldCsU32(xp + kb * 32 + lane);
        const float2 f = p2f(*reinterpret_cast<const P162*>(&raw));
        badProl |= !(isfinite(f.x) && isfinite(f.y));
        v0[kb] = f.x; v1[kb] = f.y;
        sum += f.x + f.y;
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
      const float mean = sum * (1.f / (float)C);
      float var = 0.f;
#pragma unroll
      for (int kb = 0; kb < NK64; ++kb) {
        const float d0 = v0[kb] - mean, d1 = v1[kb] - mean;
        v0[kb] = d0; v1[kb] = d1;
        var = fmaf(d0, d0, var);
        var = fmaf(d1, d1, var);
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) var += __shfl_xor_sync(~0u, var, o);
      badProl |= !(isfinite(mean) && isfinite(var));
      const float inv = (var == 0.f && isfinite(mean)) ? rsqrtf(1e-5f) : rsqrtf(var * (1.f / (float)C) + 1e-5f);

#if LF_MXFP8_GRID_BIAS_SM12
      float bAcc[H1 > 0 ? H1 : 1];
      (void)bAcc;
      if constexpr (H1 > 0) {
#pragma unroll
        for (int h = 0; h < H1; ++h) bAcc[h] = 0.f;
      }
#endif

      const int swRow = (r >> 1) & 3;
      const int ch16 = lane >> 3, in16 = (lane & 7) * 2;
      const int swCol = ((ch16 ^ swRow) << 4) + in16;
#pragma unroll
      for (int kb = 0; kb < NK64; ++kb) {
        const float y0 = fmaf(v0[kb] * inv, sc0[kb], of0[kb]);
        const float y1 = fmaf(v1[kb] * inv, sc1[kb], of1[kb]);
        badProl |= !(isfinite(y0) && isfinite(y1));
#if LF_MXFP8_GRID_BIAS_SM12
        if constexpr (H1 > 0) {
          const int c = kb * 64 + lane * 2;
#pragma unroll
          for (int h = 0; h < H1; ++h) {
            const __half2 wh = __ldg(reinterpret_cast<const __half2*>(wbT + h * C + c));
            const float2 wf = __half22float2(wh);
            bAcc[h] = fmaf(y0, wf.x, fmaf(y1, wf.y, bAcc[h]));
          }
        }
#endif
        float m = fmaxf(fabsf(y0), fabsf(y1));
        m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
        m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
        m = fmaxf(m, __shfl_xor_sync(~0u, m, 4));
        m = fmaxf(m, __shfl_xor_sync(~0u, m, 8));
        const uint32_t code = ue8m0Of(m);
        const float invS = ue8m0Inv(code);
        const uint32_t q16 = e4x2(y0 * invS, y1 * invS);
        const uint32_t peer = __shfl_xor_sync(~0u, q16, 1);
        if ((lane & 1) == 0) *reinterpret_cast<uint32_t*>(sX + kb * (BM * 64) + r * 64 + swCol) = q16 | (peer << 16);
        const uint32_t c0 = __shfl_sync(~0u, code, 0), c1 = __shfl_sync(~0u, code, 16);
        if (lane == 0) sSfX[kb * BM + r] = (uint16_t)(c0 | (c1 << 8));
      }
#if LF_MXFP8_GRID_BIAS_SM12
      if constexpr (H1 > 0) {
        half* sB = reinterpret_cast<half*>(sTmp + NK64 * BM * 2);
        const float myB = reduceBiasHeads<H1>(bAcc, lane);
        const int hLim = heads < H1 ? heads : H1;
        if (lane < hLim) {
          const float sb = biasScale * myB;
          const half hb = __float2half(sb);
          badProl |= !isfinite(__half2float(hb));
          sB[lane * BM + r] = hb;
        }
#if LF_MXFP8_GRID_1PBIG_EXT_SM12
        if constexpr (HMAX > 8) {
          constexpr int H2 = HMAX - 8;
#pragma unroll
          for (int h = 0; h < H2; ++h) bAcc[h] = 0.f;
#pragma unroll
          for (int kb = 0; kb < NK64; ++kb) {
            const int c = kb * 64 + lane * 2;
            const float y0 = fmaf(v0[kb] * inv, sc0[kb], of0[kb]);
            const float y1 = fmaf(v1[kb] * inv, sc1[kb], of1[kb]);
#pragma unroll
            for (int h = 0; h < H2; ++h) {
              if constexpr (BM_OVR == 160) {
                if (8 + h < heads) {
                  const __half2 wh = __ldg(reinterpret_cast<const __half2*>(wbT + (8 + h) * C + c));
                  const float2 wf = __half22float2(wh);
                  bAcc[h] = fmaf(y0, wf.x, fmaf(y1, wf.y, bAcc[h]));
                }
              } else {
                const __half2 wh = __ldg(reinterpret_cast<const __half2*>(wbT + (8 + h) * C + c));
                const float2 wf = __half22float2(wh);
                bAcc[h] = fmaf(y0, wf.x, fmaf(y1, wf.y, bAcc[h]));
              }
            }
          }
          const float myB2 = reduceBiasHeads<H2>(bAcc, lane);
          if (lane < H2 && 8 + lane < heads) {
            const float sb = biasScale * myB2;
            const half hb = __float2half(sb);
            badProl |= !isfinite(__half2float(hb));
            sB[(8 + lane) * BM + r] = hb;
          }
        }
#endif
      }
#endif
    } else {
      const int swRow = (r >> 1) & 3;
      const int ch16 = lane >> 3, in16 = (lane & 7) * 2;
      const int swCol = ((ch16 ^ swRow) << 4) + in16;
      if ((lane & 1) == 0) {
#pragma unroll
        for (int kb = 0; kb < NK64; ++kb)
          *reinterpret_cast<uint32_t*>(sX + kb * (BM * 64) + r * 64 + swCol) = 0u;
      }
      if (lane == 0) {
#pragma unroll
        for (int kb = 0; kb < NK64; ++kb) sSfX[kb * BM + r] = 0x7F7Fu;
      }
    }
  }
  if (__any_sync(~0u, badProl) && lane == 0 && ovf) atomicExch(ovf, 1u);
  __syncthreads();

#if LF_MXFP8_GRID_BIAS_SM12
  if constexpr (HMAX > 0) {
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
    const uint4 p16_b = USE_PAD16 ? loadP16() : make_uint4(0u, 0u, 0u, 0u);
    (void)p16_b;
#endif
    const half* sB = reinterpret_cast<const half*>(sTmp + NK64 * BM * 2);
    const unsigned nu = (unsigned)n;
    if (biasSwap == TR) {
      for (int p = tid; p < heads * (BM / 8); p += NW * 32) {
        const int h = p / (BM / 8), grp8 = p - h * (BM / 8);
        const int rStart = grp8 * 8;
        const size_t vIdx0 = qBase + (size_t)rStart; (void)vIdx0;
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
        size_t idx0 = vIdx0; unsigned rl0 = 0u, j0 = 0u;
        bool fast16B;
        if constexpr (USE_PAD16) {
          if (!mapLocalP(p16_b, rStart, idx0, rl0, j0)) continue;
          fast16B = ((uint32_t)rStart + 8u <= p16_b.w) && (j0 + 8u <= nu) && ((j0 & 7u) == 0u);
        } else {
          if (idx0 >= prs) continue;
          const unsigned u0 = (unsigned)idx0; rl0 = u0 / nu; j0 = u0 - rl0 * nu;
          fast16B = (idx0 + 8 <= prs) && (j0 + 8u <= nu) && ((j0 & 7u) == 0u);
        }
#else
        const size_t idx0 = vIdx0;
        if (idx0 >= prs) continue;
        const unsigned u0 = (unsigned)idx0, rl0 = u0 / nu, j0 = u0 - rl0 * nu;
        const bool fast16B = (idx0 + 8 <= prs) && (j0 + 8u <= nu) && ((j0 & 7u) == 0u);
#endif
        if (fast16B) {
          half* dstB = biasOut + ((size_t)h * (size_t)nu + (size_t)rl0) * (size_t)biasStride + j0;
          *reinterpret_cast<uint4*>(dstB) = *reinterpret_cast<const uint4*>(sB + h * BM + rStart);
          if (biasStride > n && j0 + 8u == nu) {
            for (int pk = n; pk < biasStride; ++pk) dstB[pk - j0] = __float2half(0.f);
          }
        } else {
          for (int k = 0; k < 8; ++k) {
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
            size_t idxk = 0; unsigned rlk = 0u, jk = 0u;
            if constexpr (USE_PAD16) {
              if (!mapLocalP(p16_b, rStart + k, idxk, rlk, jk)) continue;
            } else {
              idxk = idx0 + (size_t)k;
              if (idxk >= prs) break;
              const unsigned uk = (unsigned)idxk; rlk = uk / nu; jk = uk - rlk * nu;
            }
            (void)idxk;
#else
            const size_t idxk = idx0 + (size_t)k;
            if (idxk >= prs) break;
            const unsigned uk = (unsigned)idxk, rlk = uk / nu, jk = uk - rlk * nu;
#endif
            half* dstB = biasOut + ((size_t)h * (size_t)nu + (size_t)rlk) * (size_t)biasStride;
            dstB[jk] = sB[h * BM + rStart + k];
            if (biasStride > n && jk + 1u == nu) {
              for (int pk = n; pk < biasStride; ++pk) dstB[pk] = __float2half(0.f);
            }
          }
        }
      }
    } else {
      for (int p = tid; p < heads * BM; p += NW * 32) {
        const int h = p / BM, r = p - h * BM;
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
        size_t idxk = 0; unsigned rlk = 0u, jk = 0u;
        if constexpr (USE_PAD16) {
          if (!mapLocalP(p16_b, r, idxk, rlk, jk)) continue;
        } else {
          idxk = qBase + (size_t)r;
          if (idxk >= prs) continue;
          const unsigned uk = (unsigned)idxk; rlk = uk / nu; jk = uk - rlk * nu;
        }
        (void)idxk;
#else
        const size_t idxk = qBase + (size_t)r;
        if (idxk >= prs) continue;
        const unsigned uk = (unsigned)idxk, rlk = uk / nu, jk = uk - rlk * nu;
#endif
        const unsigned piw = TR ? jk : rlk, pjw = TR ? rlk : jk;
        const unsigned biw = biasSwap ? pjw : piw, bjw = biasSwap ? piw : pjw;
        half* dstB = biasOut + ((size_t)h * (size_t)nu + (size_t)biw) * (size_t)biasStride;
        dstB[bjw] = sB[h * BM + r];
        if (biasStride > n && bjw + 1u == nu) {
          for (int pk = n; pk < biasStride; ++pk) dstB[pk] = __float2half(0.f);
        }
      }
    }
  } else {
    (void)wbT; (void)biasOut; (void)heads; (void)biasStride; (void)biasSwap; (void)biasScale;
  }
#else
  (void)wbT; (void)biasOut; (void)heads; (void)biasStride; (void)biasSwap; (void)biasScale;
#endif

#if LF_MOL1_F8L128_SM12
  constexpr bool PACK_SA = F8OUT && ((C == 320 && HMAX == 0) || ((LF_WIDE_F8L128_SM12 & 1) && C == 256));
#else
  constexpr bool PACK_SA = false;
#endif
  uint32_t sA[NK64][PACK_SA ? (MT + 1) / 2 : MT];
  const int rA0 = wm * WM + g + ((lane & 1) << 3);
#pragma unroll
  for (int kb = 0; kb < NK64; ++kb) {
    if constexpr (PACK_SA) {
#pragma unroll
      for (int mp = 0; mp < (MT + 1) / 2; ++mp) {
        const uint32_t lo = (uint32_t)sSfX[kb * BM + rA0 + (mp * 2) * 16];
        const uint32_t hi = (mp * 2 + 1 < MT) ? (uint32_t)sSfX[kb * BM + rA0 + (mp * 2 + 1) * 16] : 0u;
        sA[kb][mp] = lo | (hi << 16);
      }
    } else {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) sA[kb][mt] = (uint32_t)sSfX[kb * BM + rA0 + mt * 16];
    }
  }
  fence_async_smem();
  __syncthreads();

  if (tid == 0 && (ST - 1) < gSteps) issueW(ST - 1, 0, ST - 1);

  auto offA = [&](int kb, int mt, int kk) -> uint32_t {
    const int row = wm * WM + mt * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ch16 = kk * 2 + (lane >> 4);
    return (uint32_t)(kb * (BM * 64) + row * 64 + ((ch16 ^ ((row >> 1) & 3)) << 4));
  };
  auto offB = [&](int np_, int kk) -> uint32_t {
    const int row = wn * WN + np_ * 8 + (lane >> 4) * 8 + (lane & 7);
    const int ch16 = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 64 + ((ch16 ^ ((row >> 1) & 3)) << 4));
  };
  auto turn = [&](uint32_t (&w)[4]) {
    const bool o1 = lane & 1, o2 = lane & 2;
    const uint32_t r0 = __shfl_xor_sync(~0u, o1 ? w[0] : w[1], 1), r1 = __shfl_xor_sync(~0u, o1 ? w[2] : w[3], 1);
    if (o1) { w[0] = r0; w[2] = r1; } else { w[1] = r0; w[3] = r1; }
    const uint32_t s0 = __shfl_xor_sync(~0u, o2 ? w[0] : w[2], 2), s1 = __shfl_xor_sync(~0u, o2 ? w[1] : w[3], 2);
    if (o2) { w[0] = s0; w[1] = s1; } else { w[2] = s0; w[3] = s1; }
  };

  const int rB0 = wn * WN + g;
  uint32_t sBReg[NT];
  const int gateStart = 3 * Wd;
  bool badEpi = false;

  int curS = 0, curPh = 0, prevS = 0, prevPh = 0;
  int nextT = 0, nextK = ST;
  while (nextK >= NK64) { nextK -= NK64; ++nextT; }

  for (int tB = 0; tB < nt128; ++tB) {
    float af[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
      for (int j = 0; j < NT; ++j) af[i][j][0] = af[i][j][1] = af[i][j][2] = af[i][j][3] = 0.f;

#pragma unroll
    for (int kb = 0; kb < NK64; ++kb) {
      const int gs = tB * NK64 + kb;
      if (tid == 0 && gs >= 1 && nextT < nt128) {
        mb_wait(bars + 8 * (ST + prevS), (uint32_t)prevPh);
        issueW(prevS, nextT, nextK);
        if (++nextK == NK64) { nextK = 0; ++nextT; }
      }
      const uint16_t* pB = sfW + ((size_t)tB * NK64 + kb) * 128 + rB0;
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) sBReg[nt] = (uint32_t)__ldg(pB + nt * 8);
      __syncwarp();
      mb_wait(bars + 8 * curS, (uint32_t)curPh);
      const uint32_t bT = sWbase + (uint32_t)(curS * B_BYTES);
      uint32_t bReg[NT][2], aReg[2][4];
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
        for (int np_ = 0; np_ < NT; np_ += 2) {
          uint32_t r[4];
          ldsm4(r, bT + offB(np_, kk));
          bReg[np_][0] = r[0]; bReg[np_][1] = r[1];
          bReg[np_ + 1][0] = r[2]; bReg[np_ + 1][1] = r[3];
        }
        ldsm4(aReg[0], sXbase + offA(kb, 0, kk));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const int cur = mt & 1, nxt = cur ^ 1;
          if (mt + 1 < MT) ldsm4(aReg[nxt], sXbase + offA(kb, mt + 1, kk));
          uint32_t sAmt;
          if constexpr (PACK_SA) sAmt = (mt & 1) ? (sA[kb][mt >> 1] >> 16) : (sA[kb][mt >> 1] & 0xFFFFu);
          else                   sAmt = sA[kb][mt];
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            if (kk == 0) mx8<0>(af[mt][nt], aReg[cur], bReg[nt][0], bReg[nt][1], sAmt, sBReg[nt]);
            else         mx8<1>(af[mt][nt], aReg[cur], bReg[nt][0], bReg[nt][1], sAmt, sBReg[nt]);
          }
        }
      }
      fence_async_smem();
      __syncwarp();
      if (lane == 0) mb_arrive(bars + 8 * (ST + curS));
      prevS = curS; prevPh = curPh;
      if (++curS == ST) { curS = 0; curPh ^= 1; }
    }

    const int cBase = tB * BN + wn * WN;
    if (cBase < N) {
#if LF_MOL1_F8L128_SM12
      if constexpr (F8OUT) {
        static_assert(WN == 32, "role stays constant within a warp tile when Wd is a multiple of 32");
        int role = 0;
        int cRel = cBase;
        if (cRel >= Wd) { cRel -= Wd; ++role; }
        if (cRel >= Wd) { cRel -= Wd; ++role; }
        if (cRel >= Wd) { cRel -= Wd; ++role; }
        const int cLocal = cRel + tig * 8;
        const bool colOk = (cBase + tig * 8 < N);
#if LF_MOL1_F8L128_VT8_SM12
        bool wroteVt8 = false;
        if constexpr (C == 320 || (C == 448 && BM == 128) || ((LF_WIDE_F8L128_SM12 & 1) && C == 256) || ((LF_WIDE_F8L128_SM12 & 4) && C == 512)) {
          if (role == 2 && vt8Out != nullptr) {
            constexpr int LD_V4 = BM / 4 + 1;
            constexpr size_t OFF_SV = (((size_t)ST * B_BYTES + (size_t)X_BYTES + (size_t)(2 * ST) * 8u + 511u) & ~(size_t)511u);
            static_assert(512u + OFF_SV + 4u * 16u * (size_t)LD_V4 * 4u <=
                              ((C == 320 || C == 512) ? 99584u : (C == 256 ? 87296u : 91392u)),
                          "sV4 fits");
            uint32_t* sVw4 = reinterpret_cast<uint32_t*>(sWraw + OFF_SV) + (size_t)wn * (16u * (size_t)LD_V4);
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
            const uint4 p16_v = USE_PAD16 ? loadP16() : make_uint4(0u, 0u, 0u, 0u);
            (void)p16_v;
#endif
            uint32_t vp0[MT][2], vp1[MT][2];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              const size_t qBaseMt = qBase + (size_t)(wm * WM + mt * 16);
#pragma unroll
              for (int hr = 0; hr < 2; ++hr) {
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
                bool liveRow;
                if constexpr (USE_PAD16) { (void)qBaseMt; liveRow = mapLiveP(p16_v, wm * WM + mt * 16 + hr * 8 + g); }
                else { const size_t qRow = qBaseMt + (size_t)(hr * 8 + g); liveRow = (qRow < prs); }
#else
                const size_t qRow = qBaseMt + (size_t)(hr * 8 + g);
                const bool liveRow = (qRow < prs);
#endif
                uint32_t hw[4];
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                  const float* fv = af[mt][j];
                  const __half2 h = __floats2half2_rn(hr == 0 ? fv[0] : fv[2], hr == 0 ? fv[1] : fv[3]);
                  uint32_t u; memcpy(&u, &h, 4);
                  if (liveRow && colOk) badEpi |= ((u & 0x7C00u) == 0x7C00u) || ((u & 0x7C000000u) == 0x7C000000u);
                  hw[j] = u;
                }
                turn(hw);
                uint32_t p0 = 0u, p1 = 0u;
                asm("{\n .reg .b16 a, b;\n cvt.rn.satfinite.e4m3x2.f16x2 a, %1;\n cvt.rn.satfinite.e4m3x2.f16x2 b, %2;\n mov.b32 %0, {a, b};\n}"
                    : "=r"(p0) : "r"(hw[0]), "r"(hw[1]));
                asm("{\n .reg .b16 a, b;\n cvt.rn.satfinite.e4m3x2.f16x2 a, %1;\n cvt.rn.satfinite.e4m3x2.f16x2 b, %2;\n mov.b32 %0, {a, b};\n}"
                    : "=r"(p1) : "r"(hw[2]), "r"(hw[3]));
                vp0[mt][hr] = p0; vp1[mt][hr] = p1;
              }
            }
            const int cBaseLocal = cRel;
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
            uint32_t rl0; int pos0, ctaLen, nSeg, split;
            if constexpr (USE_PAD16) {
              rl0 = p16_v.x;
              pos0 = (int)p16_v.y;
              ctaLen = (int)p16_v.w;
              const int segLim = p16d.n16;
              nSeg = (pos0 + ctaLen <= segLim) ? 1 : 2;
              split = (nSeg == 1) ? ctaLen : (int)p16_v.z;
            } else {
              const size_t qEnd = (qBase + (size_t)BM < prs) ? (qBase + (size_t)BM) : prs;
              rl0 = (uint32_t)(qBase / (size_t)n);
              pos0 = (int)(qBase - (size_t)rl0 * (size_t)n);
              ctaLen = (int)(qEnd - qBase);
              nSeg = (pos0 + ctaLen <= n) ? 1 : 2;
              split = (nSeg == 1) ? ctaLen : (n - pos0);
            }
#else
            const size_t qEnd = (qBase + (size_t)BM < prs) ? (qBase + (size_t)BM) : prs;
            const uint32_t rl0 = (uint32_t)(qBase / (size_t)n);
            const int pos0 = (int)(qBase - (size_t)rl0 * (size_t)n);
            const int ctaLen = (int)(qEnd - qBase);
            const int nSeg = (pos0 + ctaLen <= n) ? 1 : 2;
            const int split = (nSeg == 1) ? ctaLen : (n - pos0);
#endif
            const uint32_t barId = (uint32_t)(wn + 1);
            constexpr int NTH_COL = WM_W * 32;
            const int gMod = g & 3;
            const int csTrans = tig * 4 + (((gMod & 1) << 1) | ((gMod >> 1) & 1));
            const int wtid = wm * 32 + lane;
            auto xposeStore = [&](int sub) {
#pragma unroll
              for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
                for (int hr = 0; hr < 2; ++hr) {
                  uint32_t x = sub ? vp1[mt][hr] : vp0[mt][hr];
                  const uint32_t p = __shfl_xor_sync(~0u, x, 4);
                  x = ((gMod & 1) == 0) ? __byte_perm(x, p, 0x5140u) : __byte_perm(p, x, 0x7362u);
                  const uint32_t q = __shfl_xor_sync(~0u, x, 8);
                  x = ((gMod & 2) == 0) ? __byte_perm(x, q, 0x5410u) : __byte_perm(q, x, 0x7632u);
                  const int r4 = (wm * WM + mt * 16 + hr * 8 + (g & 4)) >> 2;
                  if (colOk) sVw4[csTrans * LD_V4 + r4] = x;
                }
              }
            };
            auto vt8Rec = [](int ns) -> uint32_t {
              switch (ns) {
                case 1: return 65536u; case 2: return 32768u; case 3: return 21846u; case 4: return 16384u;
                case 5: return 13108u; case 6: return 10923u; case 7: return 9363u;  case 8: return 8192u;
                case 9: return 7282u;  case 10: return 6554u; case 11: return 5958u; case 12: return 5462u;
                case 13: return 5042u; case 14: return 4682u; case 15: return 4370u; default: return 0u;
              }
            };
            auto flushHalf = [&](int sub) {
              xposeStore(sub);
              asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(barId), "n"(NTH_COL) : "memory");
              const int subOff = sub ? 4 : 0;
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
              if constexpr (USE_PAD16) {
                for (int seg = 0; seg < nSeg; ++seg) {
                  const uint32_t rl = rl0 + (uint32_t)seg;
                  const int segR0 = (seg == 0) ? 0 : split;
                  const int segStart = (seg == 0) ? pos0 : 0;
                  const int segRawEnd = (seg == 0) ? (pos0 + split) : (ctaLen - split);
                  const bool atRowEnd = (segRawEnd >= n);
                  const int segEnd = (segRawEnd < n) ? segRawEnd : n;
                  if (segStart >= segEnd) continue;
                  const int pEnd = atRowEnd ? nk : segEnd;
                  const int nSlots = (pEnd - segStart) >> 4;
                  const uint32_t recNs = vt8Rec(nSlots);
                  const size_t rowBase = (size_t)rl * (size_t)Wd * (size_t)nk;
                  for (int u = wtid; u < 16 * nSlots; u += NTH_COL) {
                    const int cs = recNs ? (int)(((uint32_t)u * recNs) >> 16) : (u / nSlots);
                    const int sl = u - cs * nSlots;
                    const int ch = cBaseLocal + ((cs >> 2) * 8) + subOff + (cs & 3);
                    if (ch >= Wd) continue;
                    const int p0 = segStart + sl * 16;
                    uint8_t* dstP = vt8Out + rowBase + (size_t)ch * (size_t)nk + (size_t)p0;
                    if (p0 + 16 <= segEnd) {
                      const uint32_t* sv = sVw4 + cs * LD_V4 + ((segR0 + (p0 - segStart)) >> 2);
                      const uint32_t x0 = sv[0], x1 = sv[1], x2 = sv[2], x3 = sv[3];
                      const uint32_t w0 = __byte_perm(x0, x2, 0x5410u);
                      const uint32_t w1 = __byte_perm(x0, x2, 0x7632u);
                      const uint32_t w2 = __byte_perm(x1, x3, 0x5410u);
                      const uint32_t w3 = __byte_perm(x1, x3, 0x7632u);
                      asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                                   :: "l"(dstP), "r"(w0), "r"(w1), "r"(w2), "r"(w3) : "memory");
                    } else {
                      const int nValid = (n > p0) ? (n - p0) : 0;
                      uint32_t x0 = 0u, x1 = 0u, x2 = 0u, x3 = 0u;
                      if (nValid > 0) {
                        const uint32_t* sv = sVw4 + cs * LD_V4 + ((segR0 + (p0 - segStart)) >> 2);
                        x0 = sv[0];
                        if (nValid > 4)  x1 = sv[1];
                        if (nValid > 8)  x2 = sv[2];
                        if (nValid > 12) x3 = sv[3];
                        if (nValid < 4)       { x0 &= (1u << (nValid * 8)) - 1u; x1 = x2 = x3 = 0u; }
                        else if (nValid < 8)  { x1 &= (1u << ((nValid - 4) * 8)) - 1u; x2 = x3 = 0u; }
                        else if (nValid < 12) { x2 &= (1u << ((nValid - 8) * 8)) - 1u; x3 = 0u; }
                        else if (nValid < 16) { x3 &= (1u << ((nValid - 12) * 8)) - 1u; }
                      }
                      const uint32_t w0 = __byte_perm(x0, x2, 0x5410u);
                      const uint32_t w1 = __byte_perm(x0, x2, 0x7632u);
                      const uint32_t w2 = __byte_perm(x1, x3, 0x5410u);
                      const uint32_t w3 = __byte_perm(x1, x3, 0x7632u);
                      asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                                   :: "l"(dstP), "r"(w0), "r"(w1), "r"(w2), "r"(w3) : "memory");
                    }
                  }
                }
                asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(barId), "n"(NTH_COL) : "memory");
              } else {
              const uint8_t* sByte = reinterpret_cast<const uint8_t*>(sVw4);
              for (int seg = 0; seg < nSeg; ++seg) {
                const uint32_t rl = rl0 + (uint32_t)seg;
                const int segR0 = (seg == 0) ? 0 : split;
                const int segStart = (seg == 0) ? pos0 : 0;
                const int segEnd = (seg == 0) ? (pos0 + split) : (ctaLen - split);
                const bool atRowEnd = (segEnd == n);
                const int pStart = segStart & ~15;
                const int pEnd = atRowEnd ? nk : ((segEnd + 15) & ~15);
                const int nSlots = (pEnd - pStart) >> 4;
                const uint32_t recNs = vt8Rec(nSlots);
                const size_t rowBase = (size_t)rl * (size_t)Wd * (size_t)nk;
                const uint32_t sh = (uint32_t)((segR0 - segStart) & 3) * 8u;
                for (int u = wtid; u < 16 * nSlots; u += NTH_COL) {
                  const int cs = recNs ? (int)(((uint32_t)u * recNs) >> 16) : (u / nSlots);
                  const int sl = u - cs * nSlots;
                  const int ch = cBaseLocal + ((cs >> 2) * 8) + subOff + (cs & 3);
                  if (ch >= Wd) continue;
                  const int p0 = pStart + sl * 16;
                  uint8_t* dstP = vt8Out + rowBase + (size_t)ch * (size_t)nk + (size_t)p0;
                  const bool fastInner = (p0 >= segStart) && (p0 + 16 <= segEnd);
                  if (fastInner) {
                    const uint32_t* sv = sVw4 + cs * LD_V4 + ((segR0 + (p0 - segStart)) >> 2);
                    uint32_t x0 = sv[0], x1 = sv[1], x2 = sv[2], x3 = sv[3];
                    if (sh) {
                      const uint32_t x4 = sv[4];
                      x0 = __funnelshift_r(x0, x1, sh);
                      x1 = __funnelshift_r(x1, x2, sh);
                      x2 = __funnelshift_r(x2, x3, sh);
                      x3 = __funnelshift_r(x3, x4, sh);
                    }
                    const uint32_t w0 = __byte_perm(x0, x2, 0x5410u);
                    const uint32_t w1 = __byte_perm(x0, x2, 0x7632u);
                    const uint32_t w2 = __byte_perm(x1, x3, 0x5410u);
                    const uint32_t w3 = __byte_perm(x1, x3, 0x7632u);
                    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                                 :: "l"(dstP), "r"(w0), "r"(w1), "r"(w2), "r"(w3) : "memory");
                  } else {
                    const int gBase = p0 & ~31;
                    const int qBase16 = p0 & 16;
                    if (p0 >= segStart && atRowEnd) {
                      const int nValid = (n > p0) ? (n - p0) : 0;
                      uint32_t x0 = 0u, x1 = 0u, x2 = 0u, x3 = 0u;
                      if (nValid > 0) {
                        const int byteOff = segR0 + (p0 - segStart);
                        const int wOff = byteOff >> 2;
                        const int endW = (byteOff + nValid - 1) >> 2;
                        const uint32_t* sv = sVw4 + cs * LD_V4 + wOff;
                        x0 = sv[0];
                        if (wOff + 1 <= endW) x1 = sv[1];
                        if (wOff + 2 <= endW) x2 = sv[2];
                        if (wOff + 3 <= endW) x3 = sv[3];
                        if (sh) {
                          const uint32_t x4 = (wOff + 4 <= endW) ? sv[4] : 0u;
                          x0 = __funnelshift_r(x0, x1, sh);
                          x1 = __funnelshift_r(x1, x2, sh);
                          x2 = __funnelshift_r(x2, x3, sh);
                          x3 = __funnelshift_r(x3, x4, sh);
                        }
                        if (nValid < 4) { x0 &= (1u << (nValid * 8)) - 1u; x1 = x2 = x3 = 0u; }
                        else if (nValid < 8) { x1 &= (1u << ((nValid - 4) * 8)) - 1u; x2 = x3 = 0u; }
                        else if (nValid < 12) { x2 &= (1u << ((nValid - 8) * 8)) - 1u; x3 = 0u; }
                        else if (nValid < 16) { x3 &= (1u << ((nValid - 12) * 8)) - 1u; }
                      }
                      const uint32_t w0 = __byte_perm(x0, x2, 0x5410u);
                      const uint32_t w1 = __byte_perm(x0, x2, 0x7632u);
                      const uint32_t w2 = __byte_perm(x1, x3, 0x5410u);
                      const uint32_t w3 = __byte_perm(x1, x3, 0x7632u);
                      asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                                   :: "l"(dstP), "r"(w0), "r"(w1), "r"(w2), "r"(w3) : "memory");
                    } else {
                      const uint8_t* sr = sByte + cs * (LD_V4 * 4);
#pragma unroll
                      for (int h = 0; h < 8; ++h) {
                        const int q0 = qBase16 + h * 2;
                        const int p_ = gBase + ((q0 & 16) | ((q0 & 2) << 2) | ((q0 & 12) >> 1));
                        const bool l0 = (p_ >= segStart && p_ < segEnd);
                        const bool l1 = (p_ + 1 >= segStart && p_ + 1 < segEnd);
                        const bool z0 = (atRowEnd && p_ >= n);
                        const bool z1 = (atRowEnd && p_ + 1 >= n);
                        if ((l0 || z0) && (l1 || z1)) {
                          const uint16_t v0 = l0 ? (uint16_t)sr[segR0 + (p_ - segStart)] : 0u;
                          const uint16_t v1 = l1 ? (uint16_t)sr[segR0 + (p_ + 1 - segStart)] : 0u;
                          const uint16_t pv = (uint16_t)(v0 | (v1 << 8));
                          asm volatile("st.global.cs.u16 [%0], %1;" :: "l"(dstP + h * 2), "h"(pv) : "memory");
                        } else {
                          if (l0) dstP[h * 2] = sr[segR0 + (p_ - segStart)];
                          else if (z0) dstP[h * 2] = 0u;
                          if (l1) dstP[h * 2 + 1] = sr[segR0 + (p_ + 1 - segStart)];
                          else if (z1) dstP[h * 2 + 1] = 0u;
                        }
                      }
                    }
                  }
                }
              }
              asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(barId), "n"(NTH_COL) : "memory");
              }
#else
              const uint8_t* sByte = reinterpret_cast<const uint8_t*>(sVw4);
              for (int seg = 0; seg < nSeg; ++seg) {
                const uint32_t rl = rl0 + (uint32_t)seg;
                const int segR0 = (seg == 0) ? 0 : split;
                const int segStart = (seg == 0) ? pos0 : 0;
                const int segEnd = (seg == 0) ? (pos0 + split) : (ctaLen - split);
                const bool atRowEnd = (segEnd == n);
                const int pStart = segStart & ~15;
                const int pEnd = atRowEnd ? nk : ((segEnd + 15) & ~15);
                const int nSlots = (pEnd - pStart) >> 4;
                const uint32_t recNs = vt8Rec(nSlots);
                const size_t rowBase = (size_t)rl * (size_t)Wd * (size_t)nk;
                const uint32_t sh = (uint32_t)((segR0 - segStart) & 3) * 8u;
                for (int u = wtid; u < 16 * nSlots; u += NTH_COL) {
                  const int cs = recNs ? (int)(((uint32_t)u * recNs) >> 16) : (u / nSlots);
                  const int sl = u - cs * nSlots;
                  const int ch = cBaseLocal + ((cs >> 2) * 8) + subOff + (cs & 3);
                  if (ch >= Wd) continue;
                  const int p0 = pStart + sl * 16;
                  uint8_t* dstP = vt8Out + rowBase + (size_t)ch * (size_t)nk + (size_t)p0;
                  const bool fastInner = (p0 >= segStart) && (p0 + 16 <= segEnd);
                  if (fastInner) {
                    const uint32_t* sv = sVw4 + cs * LD_V4 + ((segR0 + (p0 - segStart)) >> 2);
                    uint32_t x0 = sv[0], x1 = sv[1], x2 = sv[2], x3 = sv[3];
                    if (sh) {
                      const uint32_t x4 = sv[4];
                      x0 = __funnelshift_r(x0, x1, sh);
                      x1 = __funnelshift_r(x1, x2, sh);
                      x2 = __funnelshift_r(x2, x3, sh);
                      x3 = __funnelshift_r(x3, x4, sh);
                    }
                    const uint32_t w0 = __byte_perm(x0, x2, 0x5410u);
                    const uint32_t w1 = __byte_perm(x0, x2, 0x7632u);
                    const uint32_t w2 = __byte_perm(x1, x3, 0x5410u);
                    const uint32_t w3 = __byte_perm(x1, x3, 0x7632u);
                    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                                 :: "l"(dstP), "r"(w0), "r"(w1), "r"(w2), "r"(w3) : "memory");
                  } else {
                    const int gBase = p0 & ~31;
                    const int qBase16 = p0 & 16;
                    if (p0 >= segStart && atRowEnd) {
                      const int nValid = (n > p0) ? (n - p0) : 0;
                      uint32_t x0 = 0u, x1 = 0u, x2 = 0u, x3 = 0u;
                      if (nValid > 0) {
                        const int byteOff = segR0 + (p0 - segStart);
                        const int wOff = byteOff >> 2;
                        const int endW = (byteOff + nValid - 1) >> 2;
                        const uint32_t* sv = sVw4 + cs * LD_V4 + wOff;
                        x0 = sv[0];
                        if (wOff + 1 <= endW) x1 = sv[1];
                        if (wOff + 2 <= endW) x2 = sv[2];
                        if (wOff + 3 <= endW) x3 = sv[3];
                        if (sh) {
                          const uint32_t x4 = (wOff + 4 <= endW) ? sv[4] : 0u;
                          x0 = __funnelshift_r(x0, x1, sh);
                          x1 = __funnelshift_r(x1, x2, sh);
                          x2 = __funnelshift_r(x2, x3, sh);
                          x3 = __funnelshift_r(x3, x4, sh);
                        }
                        if (nValid < 4) { x0 &= (1u << (nValid * 8)) - 1u; x1 = x2 = x3 = 0u; }
                        else if (nValid < 8) { x1 &= (1u << ((nValid - 4) * 8)) - 1u; x2 = x3 = 0u; }
                        else if (nValid < 12) { x2 &= (1u << ((nValid - 8) * 8)) - 1u; x3 = 0u; }
                        else if (nValid < 16) { x3 &= (1u << ((nValid - 12) * 8)) - 1u; }
                      }
                      const uint32_t w0 = __byte_perm(x0, x2, 0x5410u);
                      const uint32_t w1 = __byte_perm(x0, x2, 0x7632u);
                      const uint32_t w2 = __byte_perm(x1, x3, 0x5410u);
                      const uint32_t w3 = __byte_perm(x1, x3, 0x7632u);
                      asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                                   :: "l"(dstP), "r"(w0), "r"(w1), "r"(w2), "r"(w3) : "memory");
                    } else {
                      const uint8_t* sr = sByte + cs * (LD_V4 * 4);
#pragma unroll
                      for (int h = 0; h < 8; ++h) {
                        const int q0 = qBase16 + h * 2;
                        const int p_ = gBase + ((q0 & 16) | ((q0 & 2) << 2) | ((q0 & 12) >> 1));
                        const bool l0 = (p_ >= segStart && p_ < segEnd);
                        const bool l1 = (p_ + 1 >= segStart && p_ + 1 < segEnd);
                        const bool z0 = (atRowEnd && p_ >= n);
                        const bool z1 = (atRowEnd && p_ + 1 >= n);
                        if ((l0 || z0) && (l1 || z1)) {
                          const uint16_t v0 = l0 ? (uint16_t)sr[segR0 + (p_ - segStart)] : 0u;
                          const uint16_t v1 = l1 ? (uint16_t)sr[segR0 + (p_ + 1 - segStart)] : 0u;
                          const uint16_t pv = (uint16_t)(v0 | (v1 << 8));
                          asm volatile("st.global.cs.u16 [%0], %1;" :: "l"(dstP + h * 2), "h"(pv) : "memory");
                        } else {
                          if (l0) dstP[h * 2] = sr[segR0 + (p_ - segStart)];
                          else if (z0) dstP[h * 2] = 0u;
                          if (l1) dstP[h * 2 + 1] = sr[segR0 + (p_ + 1 - segStart)];
                          else if (z1) dstP[h * 2 + 1] = 0u;
                        }
                      }
                    }
                  }
                }
              }
              asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(barId), "n"(NTH_COL) : "memory");
#endif
            };
            flushHalf(0);
            flushHalf(1);
            (void)v8Out;
            wroteVt8 = true;
          }
        }
        if (wroteVt8) {
        } else
#endif
        if (role < 3) {
          uint8_t* dstRole = (role == 0) ? q8Out : ((role == 1) ? k8Out : v8Out);
          const float sc = (role == 0) ? qScale8 : 1.f;
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
          const uint4 p16_e = USE_PAD16 ? loadP16() : make_uint4(0u, 0u, 0u, 0u); (void)p16_e;
#endif
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            const size_t qBaseMt = qBase + (size_t)(wm * WM + mt * 16);
#pragma unroll
            for (int hr = 0; hr < 2; ++hr) {
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
              size_t qRow = qBaseMt + (size_t)(hr * 8 + g);
              bool liveRow;
              if constexpr (USE_PAD16) { unsigned dRl = 0u, dJ = 0u; liveRow = mapLocalP(p16_e, wm * WM + mt * 16 + hr * 8 + g, qRow, dRl, dJ); }
              else liveRow = (qRow < prs);
#else
              const size_t qRow = qBaseMt + (size_t)(hr * 8 + g);
              const bool liveRow = (qRow < prs);
#endif
              uint32_t hw[4];
#pragma unroll
              for (int j = 0; j < NT; ++j) {
                const float* fv = af[mt][j];
                const __half2 h = __floats2half2_rn((hr == 0 ? fv[0] : fv[2]) * sc,
                                                    (hr == 0 ? fv[1] : fv[3]) * sc);
                uint32_t u;
                memcpy(&u, &h, 4);
                if (liveRow && colOk) badEpi |= ((u & 0x7C00u) == 0x7C00u) || ((u & 0x7C000000u) == 0x7C000000u);
                hw[j] = u;
              }
              turn(hw);
              if (liveRow && colOk) {
                uint32_t p0, p1;
                asm("{\n .reg .b16 a, b;\n cvt.rn.satfinite.e4m3x2.f16x2 a, %1;\n cvt.rn.satfinite.e4m3x2.f16x2 b, %2;\n mov.b32 %0, {a, b};\n}"
                    : "=r"(p0) : "r"(hw[0]), "r"(hw[1]));
                asm("{\n .reg .b16 a, b;\n cvt.rn.satfinite.e4m3x2.f16x2 a, %1;\n cvt.rn.satfinite.e4m3x2.f16x2 b, %2;\n mov.b32 %0, {a, b};\n}"
                    : "=r"(p1) : "r"(hw[2]), "r"(hw[3]));
                asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};"
                             :: "l"(dstRole + qRow * (size_t)Wd + cLocal), "r"(p0), "r"(p1) : "memory");
              }
            }
          }
        } else {
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
          const uint4 p16_e = USE_PAD16 ? loadP16() : make_uint4(0u, 0u, 0u, 0u); (void)p16_e;
#endif
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            const size_t qBaseMt = qBase + (size_t)(wm * WM + mt * 16);
#pragma unroll
            for (int hr = 0; hr < 2; ++hr) {
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
              size_t qRow = qBaseMt + (size_t)(hr * 8 + g);
              bool liveRow;
              if constexpr (USE_PAD16) { unsigned dRl = 0u, dJ = 0u; liveRow = mapLocalP(p16_e, wm * WM + mt * 16 + hr * 8 + g, qRow, dRl, dJ); }
              else liveRow = (qRow < prs);
#else
              const size_t qRow = qBaseMt + (size_t)(hr * 8 + g);
              const bool liveRow = (qRow < prs);
#endif
              uint32_t hw[4];
#pragma unroll
              for (int j = 0; j < NT; ++j) {
                const float* fv = af[mt][j];
                float f0 = hr == 0 ? fv[0] : fv[2];
                float f1 = hr == 0 ? fv[1] : fv[3];
                if (gateBias) {
                  const int gc = cBase + j * 8 + tig * 2;
                  if (gc >= gateStart && gc + 1 < N) {
                    const float2 gb = __ldg(reinterpret_cast<const float2*>(gateBias + (gc - gateStart)));
                    f0 += gb.x; f1 += gb.y;
                  }
                }
                const __half2 h = __floats2half2_rn(f0, f1);
                uint32_t u;
                memcpy(&u, &h, 4);
                if (liveRow && colOk) badEpi |= ((u & 0x7C00u) == 0x7C00u) || ((u & 0x7C000000u) == 0x7C000000u);
                hw[j] = u;
              }
              turn(hw);
              if (liveRow && colOk) {
                stCsU4(reinterpret_cast<uint4*>(g16Out + qRow * (size_t)Wd + cLocal),
                       make_uint4(hw[0], hw[1], hw[2], hw[3]));
              }
            }
          }
        }
      } else
#endif
      {
#if LF_MOL1_F8L128_SM12
        (void)q8Out; (void)k8Out; (void)v8Out; (void)g16Out; (void)qScale8;
#endif
        const bool hasGB = (gateBias != nullptr) && (cBase + WN > gateStart);
        float2 gbV[NT];
        if (hasGB) {
#pragma unroll
          for (int j = 0; j < NT; ++j) {
            const int gc = cBase + j * 8 + tig * 2;
            gbV[j] = (gc >= gateStart && gc + 1 < N)
                ? __ldg(reinterpret_cast<const float2*>(gateBias + (gc - gateStart)))
                : make_float2(0.f, 0.f);
          }
        }
        const int cDst = cBase + tig * 8;
        const bool colOk = (cDst < N);
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
        const uint4 p16_e = USE_PAD16 ? loadP16() : make_uint4(0u, 0u, 0u, 0u); (void)p16_e;
#endif
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const size_t qBaseMt = qBase + (size_t)(wm * WM + mt * 16);
#pragma unroll
          for (int hr = 0; hr < 2; ++hr) {
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
            size_t qRow = qBaseMt + (size_t)(hr * 8 + g);
            bool liveRow;
            if constexpr (USE_PAD16) { unsigned dRl = 0u, dJ = 0u; liveRow = mapLocalP(p16_e, wm * WM + mt * 16 + hr * 8 + g, qRow, dRl, dJ); }
            else liveRow = (qRow < prs);
#else
            const size_t qRow = qBaseMt + (size_t)(hr * 8 + g);
            const bool liveRow = (qRow < prs);
#endif
            uint32_t hw[4];
#pragma unroll
            for (int j = 0; j < NT; ++j) {
              const float* fv = af[mt][j];
              float f0 = hr == 0 ? fv[0] : fv[2];
              float f1 = hr == 0 ? fv[1] : fv[3];
              if (hasGB) { f0 += gbV[j].x; f1 += gbV[j].y; }
              const __half2 h = __floats2half2_rn(f0, f1);
              uint32_t u;
              memcpy(&u, &h, 4);
              if (liveRow && colOk) badEpi |= ((u & 0x7C00u) == 0x7C00u) || ((u & 0x7C000000u) == 0x7C000000u);
              hw[j] = u;
            }
            turn(hw);
            if (liveRow && colOk) {
              stCsU4(reinterpret_cast<uint4*>(qkvgOut + qRow * (size_t)N + cDst),
                     make_uint4(hw[0], hw[1], hw[2], hw[3]));
            }
          }
        }
      }
    }
  }
  if (__any_sync(~0u, badEpi) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)tmW; (void)pair; (void)lnScale; (void)lnOffset; (void)sfW; (void)gateBias; (void)qkvgOut;
  (void)wbT; (void)biasOut; (void)heads; (void)n; (void)biasStride; (void)biasSwap; (void)biasScale;
  (void)r0; (void)prs; (void)N; (void)Wd; (void)ovf;
#if LF_MOL1_F8L128_SM12
  (void)q8Out; (void)k8Out; (void)v8Out; (void)g16Out; (void)qScale8;
#if LF_MOL1_F8L128_VT8_SM12
  (void)vt8Out; (void)nk;
#endif
#endif
#endif
}
#endif

static bool encode2D(CUtensorMap* out, const uint8_t* ptr, int cols, int rows, uint32_t boxRows = 128u) {
  if (!ptr || (((uintptr_t)ptr) & 15u) != 0 || cols <= 0 || (cols & 15) != 0 || rows <= 0) return false;
  const cuuint64_t dims[2] = { (cuuint64_t)cols, (cuuint64_t)rows };
  const cuuint64_t strides[1] = { (cuuint64_t)cols };
  const cuuint32_t box[2] = { 64u, boxRows };
  const cuuint32_t elem[2] = { 1u, 1u };
  const CUresult r = lf_tu::tmaEncoder()(
      out, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<uint8_t*>(ptr), dims, strides, box, elem,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return r == CUDA_SUCCESS;
}

#if LF_MXFP8_GRID_1P256_SM12
// Match ensureReady's lifetime. The optional kernels can fail independently of the chunked path.
static LF_TLS bool ready1P256 = false;
static bool prep1P256() {
  cudaFuncAttributes a{};
  auto k00 = mx8GridIn1P256K<false, 0>;
  auto k10 = mx8GridIn1P256K<true, 0>;
  if (cudaFuncGetAttributes(&a, k00) != cudaSuccess || cudaFuncGetAttributes(&a, k10) != cudaSuccess ||
      cudaFuncSetAttribute(k00, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_1P256) != cudaSuccess ||
      cudaFuncSetAttribute(k10, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_1P256) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
#if LF_MXFP8_GRID_BIAS_SM12
  auto k04 = mx8GridIn1P256K<false, 4>;
  auto k14 = mx8GridIn1P256K<true, 4>;
  auto k08 = mx8GridIn1P256K<false, 8>;
  auto k18 = mx8GridIn1P256K<true, 8>;
  if (cudaFuncGetAttributes(&a, k04) != cudaSuccess || cudaFuncGetAttributes(&a, k14) != cudaSuccess ||
      cudaFuncGetAttributes(&a, k08) != cudaSuccess || cudaFuncGetAttributes(&a, k18) != cudaSuccess ||
      cudaFuncSetAttribute(k04, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_1P256) != cudaSuccess ||
      cudaFuncSetAttribute(k14, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_1P256) != cudaSuccess ||
      cudaFuncSetAttribute(k08, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_1P256) != cudaSuccess ||
      cudaFuncSetAttribute(k18, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_1P256) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
#endif
  return true;
}
#endif

#if LF_MXFP8_GRID_1PWIDE_SM12
static LF_TLS bool ready1P320 = false;
static LF_TLS bool ready1P384 = false;
template <int C>
static bool prep1PWide() {
  constexpr size_t sm = smem1PWide(C);
  constexpr int NTH = 192;
  auto prep = [](auto k) {
    cudaFuncAttributes a{};
    int blocks = 0;
    return cudaFuncGetAttributes(&a, k) == cudaSuccess &&
           cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm) == cudaSuccess &&
           cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, k, NTH, sm) == cudaSuccess &&
           blocks >= 1;
  };
  if (!prep(mx8GridIn1PWideK<C, false, 0>) || !prep(mx8GridIn1PWideK<C, true, 0>)) {
    (void)cudaGetLastError();
    return false;
  }
#if LF_MXFP8_GRID_BIAS_SM12
  if (!prep(mx8GridIn1PWideK<C, false, 4>) || !prep(mx8GridIn1PWideK<C, true, 4>) ||
      !prep(mx8GridIn1PWideK<C, false, 8>) || !prep(mx8GridIn1PWideK<C, true, 8>)) {
    (void)cudaGetLastError();
    return false;
  }
#endif
  return true;
}
#endif

#if LF_MXFP8_GRID_1PBIG_SM12
static LF_TLS int ready1PBigMask = 0;
#if LF_MOL1_F8L128_SM12 && LF_MXFP8_GRID_1PBIG_EXT_SM12
static LF_TLS int ready1PBigF8Mask = 0;
#endif
#if !LF_MXFP8_GRID_1PBIG_EXT_SM12 || LF_WIDE_F8_MODELS_SM12
template <int C>
static bool prep1PBig() {
  constexpr size_t sm = smem1PBig(C);
  constexpr int NTH = (C == 512 ? 16 : 12) * 32;
  // Opting in to dynamic shared memory does not check the register budget of
  // the native or JIT-selected kernel for this block size.
  auto prep = [](auto k) {
    cudaFuncAttributes a{};
    int blocks = 0;
    return cudaFuncGetAttributes(&a, k) == cudaSuccess &&
           cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm) == cudaSuccess &&
           cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, k, NTH, sm) == cudaSuccess &&
           blocks >= 1;
  };
  if (!prep(mx8GridIn1PBigK<C, false, 0>) || !prep(mx8GridIn1PBigK<C, true, 0>)) {
    (void)cudaGetLastError();
    return false;
  }
#if LF_MXFP8_GRID_BIAS_SM12
  if (!prep(mx8GridIn1PBigK<C, false, 4>) || !prep(mx8GridIn1PBigK<C, true, 4>) ||
      !prep(mx8GridIn1PBigK<C, false, 8>) || !prep(mx8GridIn1PBigK<C, true, 8>)) {
    (void)cudaGetLastError();
    return false;
  }
#endif
  return true;
}
#endif
#if LF_MXFP8_GRID_1PBIG_EXT_SM12
template <int C, int HMAX, int BM_OVR, size_t SM
#if LF_MOL1_F8L128_SM12
          , bool F8OUT = false
#endif
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
          , bool PAD16 = false
#endif
         >
static bool prep1PBigExtPair(int targetBin, size_t maxSmem) {
  if (SM > maxSmem) return false;
  constexpr int NTH = ((BM_OVR ? (BM_OVR / 32) : (C == 512 ? 4 : 3)) * 4) * 32;
  auto checkOne = [&](auto k) -> bool {
    cudaFuncAttributes a{};
    if (cudaFuncGetAttributes(&a, k) != cudaSuccess ||
        a.binaryVersion != targetBin || a.ptxVersion < 120 || a.numRegs <= 4 ||
        (size_t)a.sharedSizeBytes + SM > maxSmem) {
      (void)cudaGetLastError();
      return false;
    }
    {
      static std::mutex mu;
      std::lock_guard<std::mutex> lk(mu);
      if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SM) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
      }
    }
    int blocks = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, k, NTH, SM) != cudaSuccess || blocks < 1) {
      (void)cudaGetLastError();
      return false;
    }
    return true;
  };
#if LF_MOL1_F8L128_SM12
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
  return checkOne(mx8GridIn1PBigK<C, false, HMAX, BM_OVR, F8OUT, PAD16>) &&
         checkOne(mx8GridIn1PBigK<C, true,  HMAX, BM_OVR, F8OUT, PAD16>);
#else
  return checkOne(mx8GridIn1PBigK<C, false, HMAX, BM_OVR, F8OUT>) &&
         checkOne(mx8GridIn1PBigK<C, true,  HMAX, BM_OVR, F8OUT>);
#endif
#else
  return checkOne(mx8GridIn1PBigK<C, false, HMAX, BM_OVR>) &&
         checkOne(mx8GridIn1PBigK<C, true,  HMAX, BM_OVR>);
#endif
}
template <int C, size_t SM>
static bool prep1PBigExtBase(int targetBin, size_t maxSmem) {
  if (!prep1PBigExtPair<C, 0, 0, SM>(targetBin, maxSmem)) return false;
#if LF_MXFP8_GRID_BIAS_SM12
  if (!prep1PBigExtPair<C, 4, 0, SM>(targetBin, maxSmem) ||
      !prep1PBigExtPair<C, 8, 0, SM>(targetBin, maxSmem))
    return false;
#endif
  return true;
}
#if LF_MXFP8_GRID_1PBIG_448_SM12
template <int BM_OVR, size_t SM>
static bool prep1PBig448(int targetBin, size_t maxSmem) {
  if (!prep1PBigExtPair<448, 0, BM_OVR, SM>(targetBin, maxSmem)) return false;
#if LF_MXFP8_GRID_BIAS_SM12
  if (!prep1PBigExtPair<448, 4, BM_OVR, SM>(targetBin, maxSmem) ||
      !prep1PBigExtPair<448, 8, BM_OVR, SM>(targetBin, maxSmem))
    return false;
  if constexpr (BM_OVR != 160) {
    if (!prep1PBigExtPair<448, 12, BM_OVR, SM>(targetBin, maxSmem)) return false;
  }
  if (!prep1PBigExtPair<448, 16, BM_OVR, SM>(targetBin, maxSmem)) return false;
#endif
  return true;
}
#endif
#endif
#endif

template <int K>
static bool prepWidth() {
  cudaFuncAttributes a{};
  auto kIn = mx8GridInGemm2PK<K>;
  auto kOut = mx8GridOutTrChunkGemm2PK<K>;
  if (cudaFuncGetAttributes(&a, kIn) != cudaSuccess || cudaFuncGetAttributes(&a, kOut) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (cudaFuncSetAttribute(kIn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) != cudaSuccess ||
      cudaFuncSetAttribute(kOut, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

bool ready() {
  cudaFuncAttributes p{};
  if (cudaFuncGetAttributes(&p, mx8g12ProbeK) != cudaSuccess || p.maxThreadsPerBlock != 32) {
    (void)cudaGetLastError();
    return false;
  }
  if (!lf_tu::tmaEncoder()) return false;
#if LF_MXFP8_GRID_1P256_SM12
  ready1P256 = prep1P256();
#endif
#if LF_MXFP8_GRID_1PWIDE_SM12
  ready1P320 = prep1PWide<320>();
  ready1P384 = prep1PWide<384>();
#endif
#if LF_MXFP8_GRID_1PBIG_SM12
  ready1PBigMask = 0;
#if LF_MXFP8_GRID_1PBIG_EXT_SM12
  {
    int dev = 0, maj = 0, min = 0, maxSmem = 0;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&maxSmem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess &&
        maj == 12 && (min == 0 || (!LF_WIDE_F8_MODELS_SM12 && min == 1)) && maxSmem > 0) {
      const int targetBin = maj * 10 + min;
      const size_t maxSm = (size_t)maxSmem;
#if LF_WIDE_F8_MODELS_SM12
      // Retain the ordinary half-output readiness check, even with a JIT-selected image.
      // The additional high-head and FP8 variants below still require native code.
      ready1PBigMask = (prep1PBig<320>() ? 1 : 0) | (prep1PBig<384>() ? 2 : 0) | (prep1PBig<512>() ? 4 : 0);
#else
      ready1PBigMask = (prep1PBigExtBase<320, SMEM_1PBIG_320>(targetBin, maxSm) ? 1 : 0) |
                       (prep1PBigExtBase<384, SMEM_1PBIG_384>(targetBin, maxSm) ? 2 : 0) |
                       (prep1PBigExtBase<512, SMEM_1PBIG_512>(targetBin, maxSm) ? 4 : 0);
#endif
#if LF_MXFP8_GRID_BIAS_SM12
      if (prep1PBigExtPair<320, 12, 0, SMEM_1PBIG_320>(targetBin, maxSm) &&
          prep1PBigExtPair<320, 16, 0, SMEM_1PBIG_320>(targetBin, maxSm))
        ready1PBigMask |= (1 << 3);
      if (prep1PBigExtPair<384, 12, 0, SMEM_1PBIG_384>(targetBin, maxSm))
        ready1PBigMask |= (1 << 4);
      if (prep1PBigExtPair<512, 12, 0, SMEM_1PBIG_512>(targetBin, maxSm) &&
          prep1PBigExtPair<512, 16, 0, SMEM_1PBIG_512>(targetBin, maxSm))
        ready1PBigMask |= (1 << 5);
#endif
#if LF_MXFP8_GRID_1PBIG_448_SM12
      if (prep1PBig448<128, SMEM_1PBIG_448_128>(targetBin, maxSm)) ready1PBigMask |= (1 << 6);
      if (prep1PBig448<160, SMEM_1PBIG_448_160>(targetBin, maxSm)) ready1PBigMask |= (1 << 7);
#endif
#if LF_MOL1_F8L128_SM12
      ready1PBigF8Mask = 0;
#if LF_MXFP8_GRID_BIAS_SM12
      if (prep1PBigExtPair<320, 12, 0, LF_MOL1_F8L128_VT8_SM12 ? 99584u : SMEM_1PBIG_320, true>(targetBin, maxSm)
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
          && prep1PBigExtPair<320, 12, 0, 99584u, true, true>(targetBin, maxSm)
#endif
         ) ready1PBigF8Mask |= (1 << 0);
#endif
#if LF_MXFP8_GRID_1PBIG_448_SM12
      if (prep1PBigExtPair<448, 0, 128, LF_MOL1_F8L128_VT8_SM12 ? 91392u : SMEM_1PBIG_448_128, true>(targetBin, maxSm)
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
          && prep1PBigExtPair<448, 0, 128, 91392u, true, true>(targetBin, maxSm)
#endif
         ) ready1PBigF8Mask |= (1 << 1);
#endif
      if (prep1PBigExtPair<320, 0, 0, LF_MOL1_F8L128_VT8_SM12 ? 99584u : SMEM_1PBIG_320, true>(targetBin, maxSm)
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
          && prep1PBigExtPair<320, 0, 0, 99584u, true, true>(targetBin, maxSm)
#endif
         ) ready1PBigF8Mask |= (1 << 2);
#if LF_WIDE_F8L128_SM12 & 2
      if (prep1PBigExtPair<384, 0, 0, SMEM_1PBIG_384, true>(targetBin, maxSm)) ready1PBigF8Mask |= (1 << 3);
#endif
#if LF_WIDE_F8L128_SM12 & 4
      if (prep1PBigExtPair<512, 0, 0, LF_MOL1_F8L128_VT8_SM12 ? 99584u : SMEM_1PBIG_512, true>(targetBin, maxSm)
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
          && prep1PBigExtPair<512, 0, 0, 99584u, true, true>(targetBin, maxSm)
#endif
         ) ready1PBigF8Mask |= (1 << 4);
#endif
#if LF_WIDE_F8L128_SM12 & 1
      if (prep1PBigExtPair<256, 0, 0, LF_MOL1_F8L128_VT8_SM12 ? 87296u : 74288u, true>(targetBin, maxSm)
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
          && prep1PBigExtPair<256, 0, 0, 87296u, true, true>(targetBin, maxSm)
#endif
         ) ready1PBigF8Mask |= (1 << 5);
#endif
#if LF_MXFP8_GRID_BIAS_SM12
#if LF_WIDE_F8L128_SM12 & 1
      if (prep1PBigExtPair<256, 8, 0, LF_MOL1_F8L128_VT8_SM12 ? 87296u : 74288u, true>(targetBin, maxSm)
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
          && prep1PBigExtPair<256, 8, 0, 87296u, true, true>(targetBin, maxSm)
#endif
         ) ready1PBigF8Mask |= (1 << 6);
#endif
#if LF_WIDE_F8L128_SM12 & 2
      if (prep1PBigExtPair<384, 12, 0, SMEM_1PBIG_384, true>(targetBin, maxSm)) ready1PBigF8Mask |= (1 << 7);
#endif
#endif
#endif
    } else {
      (void)cudaGetLastError();
    }
  }
#else
  {
    int dev = 0, maj = 0, min = 0;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
        maj == 12 && min == 0) {
      ready1PBigMask = (prep1PBig<320>() ? 1 : 0) | (prep1PBig<384>() ? 2 : 0) | (prep1PBig<512>() ? 4 : 0);
    } else {
      (void)cudaGetLastError();
    }
  }
#endif
#endif
  return prepWidth<256>() && prepWidth<320>() && prepWidth<384>() && prepWidth<448>() && prepWidth<512>();
}

bool encodeWeightMap(CUtensorMap* out, const uint8_t* w8, int K, int N) {
  const int nT = (N + 127) >> 7;
  return encode2D(out, w8, K, nT * 128, 128u);
}

#if LF_MXFP8_GRID_1P256_SM12 || LF_MXFP8_GRID_1PWIDE_SM12
bool encodeWeightMap64(CUtensorMap* out, const uint8_t* w8, int K, int N) {
  bool ok = false;
#if LF_MXFP8_GRID_1P256_SM12
  if (K == 256) ok = ready1P256;
#endif
#if LF_MXFP8_GRID_1PWIDE_SM12
  if (K == 320) ok = ready1P320;
  else if (K == 384) ok = ready1P384;
#endif
  if (!ok) return false;
  const int nT = (N + 127) >> 7;
  return encode2D(out, w8, K, nT * 128, 64u);
}
#endif

void packWeights(const half* W, uint8_t* w8, uint16_t* sfW, int K, int N, unsigned* ovf, cudaStream_t stream) {
  const int nT = (N + 127) >> 7;
  const int nk64 = K >> 6;
  const int total = nT * 128 * nk64;
  if (total <= 0) return;
#if LF_CHAI_QK32_SM12 && LF_FG2R64_SM12
  packRowMajorMx8K<false><<<(unsigned)((total + 255) / 256), 256, 0, stream>>>(W, w8, sfW, K, N, ovf);
#else
  packRowMajorMx8K<<<(unsigned)((total + 255) / 256), 256, 0, stream>>>(W, w8, sfW, K, N, ovf);
#endif
}
#if LF_CHAI_QK32_SM12 && LF_FG2R64_SM12
void packWeightsQk32(const half* W, uint8_t* w8, uint16_t* sfW, unsigned* ovf, cudaStream_t stream) {
  constexpr int K = 256, N = 768;
  constexpr int total = N * (K / 64);
  packRowMajorMx8K<true><<<(total + 255) / 256, 256, 0, stream>>>(W, w8, sfW, K, N, ovf);
}
#endif

template <int C>
static bool launchInActW(const half* act, const CUtensorMap& tmW, const uint16_t* sfW,
                         const float* gateBias, half* qkvgOut, uint8_t* x8, uint16_t* sfX,
                         size_t prs, int N, int Wd, int rChunk, unsigned* ovf, cudaStream_t st) {
  if (prs == 0) return true;
  const int fullCnt = (int)std::min<size_t>((size_t)rChunk, prs);
  const int tailCnt = (int)(prs % (size_t)rChunk);
  CUtensorMap tmFull{}, tmTail{};
  if (!encode2D(&tmFull, x8, C, fullCnt)) return false;
  if (tailCnt > 0 && tailCnt != fullCnt) {
    if (!encode2D(&tmTail, x8, C, tailCnt)) return false;
  }
  const int nT = (N + 127) >> 7;
  for (size_t q0 = 0; q0 < prs; q0 += (size_t)rChunk) {
    const int cnt = (int)std::min<size_t>((size_t)rChunk, prs - q0);
    const int cntPad = (cnt + 127) & ~127;
    const CUtensorMap& tmX = (cnt == fullCnt) ? tmFull : tmTail;
    quant16RowsMx8K<C, half><<<(unsigned)((cntPad + 7) / 8), 256, 0, st>>>(act, x8, sfX, q0, cnt, cntPad, ovf);
    mx8GridInGemm2PK<C><<<dim3((unsigned)nT, (unsigned)(cntPad / 128)), 128, SMEM, st>>>(
        tmX, tmW, sfX, sfW, gateBias, qkvgOut, N, Wd, q0, cnt, cntPad, ovf);
  }
  return true;
}

bool launchGridInAct(int C, const half* act, const CUtensorMap* tmW, const uint16_t* sfW,
                     const float* gateBias, half* qkvgOut, uint8_t* x8, uint16_t* sfX,
                     size_t prs, int N, int Wd, int rChunk, unsigned* ovf, cudaStream_t stream) {
  if (!tmW) return false;
  switch (C) {
    case 256: return launchInActW<256>(act, *tmW, sfW, gateBias, qkvgOut, x8, sfX, prs, N, Wd, rChunk, ovf, stream);
    case 320: return launchInActW<320>(act, *tmW, sfW, gateBias, qkvgOut, x8, sfX, prs, N, Wd, rChunk, ovf, stream);
    case 384: return launchInActW<384>(act, *tmW, sfW, gateBias, qkvgOut, x8, sfX, prs, N, Wd, rChunk, ovf, stream);
    case 448: return launchInActW<448>(act, *tmW, sfW, gateBias, qkvgOut, x8, sfX, prs, N, Wd, rChunk, ovf, stream);
    case 512: return launchInActW<512>(act, *tmW, sfW, gateBias, qkvgOut, x8, sfX, prs, N, Wd, rChunk, ovf, stream);
    default:  return false;
  }
}

template <int C, bool TR>
static bool launchInPairW(const P16* pair, const float* lnScale, const float* lnOffset,
                          const CUtensorMap& tmW, const uint16_t* sfW, const float* gateBias, half* qkvgOut,
                          uint8_t* x8, uint16_t* sfX, int n, size_t r0, size_t rows, int N, int Wd, int rChunk,
                          unsigned* ovf, cudaStream_t st) {
  const size_t prs = rows * (size_t)n;
  if (prs == 0) return true;
  const int fullCnt = (int)std::min<size_t>((size_t)rChunk, prs);
  const int tailCnt = (int)(prs % (size_t)rChunk);
  CUtensorMap tmFull{}, tmTail{};
  if (!encode2D(&tmFull, x8, C, fullCnt)) return false;
  if (tailCnt > 0 && tailCnt != fullCnt) {
    if (!encode2D(&tmTail, x8, C, tailCnt)) return false;
  }
  const int nT = (N + 127) >> 7;
  for (size_t q0 = 0; q0 < prs; q0 += (size_t)rChunk) {
    const int cnt = (int)std::min<size_t>((size_t)rChunk, prs - q0);
    const int cntPad = (cnt + 127) & ~127;
    const CUtensorMap& tmX = (cnt == fullCnt) ? tmFull : tmTail;
    lnQuantPairGridInK<C, TR><<<(unsigned)((cntPad + 7) / 8), 256, 0, st>>>(
        pair, x8, sfX, lnScale, lnOffset, n, r0, q0, cnt, cntPad, ovf);
    mx8GridInGemm2PK<C><<<dim3((unsigned)nT, (unsigned)(cntPad / 128)), 128, SMEM, st>>>(
        tmX, tmW, sfX, sfW, gateBias, qkvgOut, N, Wd, q0, cnt, cntPad, ovf);
  }
  return true;
}

bool launchGridInPair(int C, bool tr, const void* pairP16, const float* lnScale, const float* lnOffset,
                      const CUtensorMap* tmW, const uint16_t* sfW, const float* gateBias, half* qkvgOut,
                      uint8_t* x8, uint16_t* sfX, int n, size_t r0, size_t rows, int N, int Wd, int rChunk,
                      unsigned* ovf, cudaStream_t stream) {
  if (!tmW) return false;
  const P16* pair = reinterpret_cast<const P16*>(pairP16);
  auto go = [&](auto cTag) -> bool {
    constexpr int CC = decltype(cTag)::value;
    if (tr) return launchInPairW<CC, true>(pair, lnScale, lnOffset, *tmW, sfW, gateBias, qkvgOut, x8, sfX, n, r0, rows, N, Wd, rChunk, ovf, stream);
    return launchInPairW<CC, false>(pair, lnScale, lnOffset, *tmW, sfW, gateBias, qkvgOut, x8, sfX, n, r0, rows, N, Wd, rChunk, ovf, stream);
  };
  switch (C) {
    case 256: return go(std::integral_constant<int, 256>{});
    case 320: return go(std::integral_constant<int, 320>{});
    case 384: return go(std::integral_constant<int, 384>{});
    case 448: return go(std::integral_constant<int, 448>{});
    case 512: return go(std::integral_constant<int, 512>{});
    default:  return false;
  }
}

#if LF_MXFP8_GRID_1P256_SM12
bool launchGridInPair1P256(bool tr, const void* pairP16, const float* lnScale, const float* lnOffset,
                           const CUtensorMap* tmW64, const uint16_t* sfW, const float* gateBias, half* qkvgOut,
                           int n, size_t r0, size_t rows, int N, int Wd, unsigned* ovf, cudaStream_t stream) {
  if (!ready1P256 || !tmW64 || !pairP16 || !lnScale || !lnOffset || !sfW || !qkvgOut) return false;
#if LF_CHAI_QK32_SM12 && LF_FG2R64_SM12
  if (n <= 0 || Wd <= 0 || N <= 0 || (N != 4 * Wd && !(Wd == 256 && N == 768)) || (N & 31) != 0) return false;
#else
  if (n <= 0 || Wd <= 0 || N <= 0 || N != 4 * Wd || (N & 31) != 0) return false;
#endif
  if ((((uintptr_t)qkvgOut) & 15u) != 0) return false;
  const size_t prs = rows * (size_t)n;
  if (prs == 0) return true;
  if (prs > (size_t)UINT32_MAX) return false;
  const P16* pair = reinterpret_cast<const P16*>(pairP16);
  const unsigned grid = (unsigned)((prs + 127u) >> 7);
  if (tr)
    mx8GridIn1P256K<true, 0><<<grid, 256, SMEM_1P256, stream>>>(
        *tmW64, pair, lnScale, lnOffset, sfW, gateBias, qkvgOut, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf);
  else
    mx8GridIn1P256K<false, 0><<<grid, 256, SMEM_1P256, stream>>>(
        *tmW64, pair, lnScale, lnOffset, sfW, gateBias, qkvgOut, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf);
  return true;
}
#endif
#if LF_MXFP8_GRID_1PWIDE_SM12 || LF_MXFP8_GRID_1PBIG_SM12
static bool rangesOverlap(const void* a, size_t aBytes, const void* b, size_t bBytes) {
  const uintptr_t a0 = reinterpret_cast<uintptr_t>(a), a1 = a0 + aBytes;
  const uintptr_t b0 = reinterpret_cast<uintptr_t>(b), b1 = b0 + bBytes;
  return a1 < a0 || b1 < b0 || (a0 < b1 && b0 < a1);
}

static bool check1PLaunch(cudaStream_t stream) {
  const cudaError_t e = cudaPeekAtLastError();
  if (e == cudaSuccess) return true;
  if (e == cudaErrorLaunchOutOfResources || e == cudaErrorInvalidConfiguration) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap == cudaStreamCaptureStatusNone) {
      (void)cudaGetLastError();
    }
  }
  return false;
}
#endif
#if LF_MXFP8_GRID_1PWIDE_SM12
bool launchGridInPair1PWide(int C, bool tr, const void* pairP16, const float* lnScale, const float* lnOffset,
                            const CUtensorMap* tmW64, const uint16_t* sfW, const float* gateBias, half* qkvgOut,
                            int n, size_t r0, size_t rows, int N, int Wd, unsigned* ovf, cudaStream_t stream) {
  if (!((C == 320 && ready1P320) || (C == 384 && ready1P384))) return false;
  if (!tmW64 || !pairP16 || !lnScale || !lnOffset || !sfW || !qkvgOut) return false;
  if (n <= 0 || Wd <= 0 || N <= 0 || 4 * Wd != N || (N & 31) != 0) return false;
  if ((((uintptr_t)pairP16 | (uintptr_t)qkvgOut) & 15u) != 0) return false;
  if ((((uintptr_t)lnScale | (uintptr_t)lnOffset) & 7u) != 0) return false;
  if (gateBias && (((uintptr_t)gateBias) & 7u) != 0) return false;
  if (rows == 0) return true;
  if (rows > (size_t)UINT32_MAX / (size_t)n) return false;
  const size_t prs = rows * (size_t)n;
  const size_t gridSz = (prs + 95u) / 96u;
  if (gridSz > (size_t)UINT32_MAX) return false;
  if (r0 > SIZE_MAX / (size_t)n || r0 * (size_t)n > SIZE_MAX - prs) return false;
  if (tr && ((size_t)n > SIZE_MAX / (size_t)n || r0 > (size_t)n || rows > (size_t)n - r0)) return false;
  const size_t pairElems = tr ? ((size_t)n * (size_t)n) : (r0 * (size_t)n + prs);
  if (pairElems > SIZE_MAX / ((size_t)C * sizeof(P16)) || prs > SIZE_MAX / ((size_t)N * sizeof(half))) return false;
  if (rangesOverlap(pairP16, pairElems * (size_t)C * sizeof(P16), qkvgOut, prs * (size_t)N * sizeof(half))) return false;
  const P16* pair = reinterpret_cast<const P16*>(pairP16);
  const unsigned grid = (unsigned)gridSz;
  if (C == 320) {
    if (tr)
      mx8GridIn1PWideK<320, true, 0><<<grid, 192, SMEM_1P320, stream>>>(
          *tmW64, pair, lnScale, lnOffset, sfW, gateBias, qkvgOut, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf);
    else
      mx8GridIn1PWideK<320, false, 0><<<grid, 192, SMEM_1P320, stream>>>(
          *tmW64, pair, lnScale, lnOffset, sfW, gateBias, qkvgOut, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf);
  } else {
    if (tr)
      mx8GridIn1PWideK<384, true, 0><<<grid, 192, SMEM_1P384, stream>>>(
          *tmW64, pair, lnScale, lnOffset, sfW, gateBias, qkvgOut, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf);
    else
      mx8GridIn1PWideK<384, false, 0><<<grid, 192, SMEM_1P384, stream>>>(
          *tmW64, pair, lnScale, lnOffset, sfW, gateBias, qkvgOut, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf);
  }
  return check1PLaunch(stream);
}
#endif

#if LF_MXFP8_GRID_1PBIG_SM12
bool launchGridInPair1PBig(int C, bool tr, const void* pairP16, const float* lnScale, const float* lnOffset,
                           const CUtensorMap* tmW, const uint16_t* sfW, const float* gateBias, half* qkvgOut,
                           int n, size_t r0, size_t rows, int N, int Wd, unsigned* ovf, cudaStream_t stream) {
#if LF_MXFP8_GRID_1PBIG_EXT_SM12 && LF_MXFP8_GRID_1PBIG_448_SM12
  const int cMask = (C == 320) ? 1 : (C == 384 ? 2 : (C == 512 ? 4 : (C == 448 ? ((1 << 6) | (1 << 7)) : 0)));
#else
  const int cMask = (C == 320) ? 1 : (C == 384 ? 2 : (C == 512 ? 4 : 0));
#endif
  if (!cMask || !(ready1PBigMask & cMask)) return false;
  if (!tmW || !pairP16 || !lnScale || !lnOffset || !sfW || !qkvgOut) return false;
  if (n <= 0 || Wd <= 0 || N <= 0 || 4 * Wd != N || (N & 31) != 0) return false;
  if ((((uintptr_t)pairP16 | (uintptr_t)qkvgOut) & 15u) != 0) return false;
  if ((((uintptr_t)lnScale | (uintptr_t)lnOffset) & 7u) != 0) return false;
  if (gateBias && (((uintptr_t)gateBias) & 7u) != 0) return false;
  if (rows == 0) return true;
  if (rows > (size_t)UINT32_MAX / (size_t)n) return false;
  const size_t prs = rows * (size_t)n;
#if LF_MXFP8_GRID_1PBIG_EXT_SM12 && LF_MXFP8_GRID_1PBIG_448_SM12
  const bool use448Big = (C == 448) &&
                         (prs >= (size_t)LF_MXFP8_GRID_1PBIG_448_BIG_MIN_N * (size_t)LF_MXFP8_GRID_1PBIG_448_BIG_MIN_N) &&
                         ((ready1PBigMask & (1 << 7)) != 0);
  if (C == 448 && !use448Big && !(ready1PBigMask & (1 << 6))) return false;
  const size_t bm = (C == 448) ? (use448Big ? 160u : 128u) : ((C == 512) ? 128u : 192u);
#else
  const size_t bm = (C == 512) ? 128u : 192u;
#endif
  const size_t gridSz = (prs + bm - 1u) / bm;
  if (gridSz > (size_t)UINT32_MAX) return false;
  if (r0 > SIZE_MAX / (size_t)n || r0 * (size_t)n > SIZE_MAX - prs) return false;
  if (tr && ((size_t)n > SIZE_MAX / (size_t)n || r0 > (size_t)n || rows > (size_t)n - r0)) return false;
  const size_t pairElems = tr ? ((size_t)n * (size_t)n) : (r0 * (size_t)n + prs);
  if (pairElems > SIZE_MAX / ((size_t)C * sizeof(P16)) || prs > SIZE_MAX / ((size_t)N * sizeof(half))) return false;
  if (rangesOverlap(pairP16, pairElems * (size_t)C * sizeof(P16), qkvgOut, prs * (size_t)N * sizeof(half))) return false;
  const P16* pair = reinterpret_cast<const P16*>(pairP16);
  const unsigned grid = (unsigned)gridSz;
  auto go = [&](auto cTag) {
    constexpr int CC = decltype(cTag)::value;
    constexpr int NTH = (CC == 512 ? 16 : 12) * 32;
    constexpr size_t sm = smem1PBig(CC);
    if (tr)
      mx8GridIn1PBigK<CC, true, 0><<<grid, NTH, sm, stream>>>(
          *tmW, pair, lnScale, lnOffset, sfW, gateBias, qkvgOut, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf);
    else
      mx8GridIn1PBigK<CC, false, 0><<<grid, NTH, sm, stream>>>(
          *tmW, pair, lnScale, lnOffset, sfW, gateBias, qkvgOut, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf);
  };
  if (C == 320)      go(std::integral_constant<int, 320>{});
  else if (C == 384) go(std::integral_constant<int, 384>{});
#if LF_MXFP8_GRID_1PBIG_EXT_SM12 && LF_MXFP8_GRID_1PBIG_448_SM12
  else if (C == 448) {
    if (use448Big) {
      if (tr) mx8GridIn1PBigK<448, true,  0, 160><<<grid, 20 * 32, SMEM_1PBIG_448_160, stream>>>(
          *tmW, pair, lnScale, lnOffset, sfW, gateBias, qkvgOut, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf);
      else    mx8GridIn1PBigK<448, false, 0, 160><<<grid, 20 * 32, SMEM_1PBIG_448_160, stream>>>(
          *tmW, pair, lnScale, lnOffset, sfW, gateBias, qkvgOut, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf);
    } else {
      if (tr) mx8GridIn1PBigK<448, true,  0, 128><<<grid, 16 * 32, SMEM_1PBIG_448_128, stream>>>(
          *tmW, pair, lnScale, lnOffset, sfW, gateBias, qkvgOut, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf);
      else    mx8GridIn1PBigK<448, false, 0, 128><<<grid, 16 * 32, SMEM_1PBIG_448_128, stream>>>(
          *tmW, pair, lnScale, lnOffset, sfW, gateBias, qkvgOut, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf);
    }
  }
#endif
  else               go(std::integral_constant<int, 512>{});
  return check1PLaunch(stream);
}
#endif

template <int WD>
static bool launchOutTrW(const P16* g16, const CUtensorMap& tmW, const uint16_t* sfW,
                         P16* pairPtr, uint8_t* x8, uint16_t* sfX,
                         int C, int n, size_t r0, size_t rows, int rChunk, unsigned* ovf, cudaStream_t st) {
  const size_t prs = rows * (size_t)n;
  if (prs == 0) return true;
  if (prs > (size_t)INT32_MAX || rows == 0 || rows > (size_t)UINT32_MAX) return false;
  const int fullCnt = (int)std::min<size_t>((size_t)rChunk, prs);
  const int tailCnt = (int)(prs % (size_t)rChunk);
  CUtensorMap tmFull{}, tmTail{};
  if (!encode2D(&tmFull, x8, WD, fullCnt)) return false;
  if (tailCnt > 0 && tailCnt != fullCnt) {
    if (!encode2D(&tmTail, x8, WD, tailCnt)) return false;
  }
  const int nT = (C + 127) >> 7;
  const uint32_t rowsU = (uint32_t)rows;
  for (size_t q0 = 0; q0 < prs; q0 += (size_t)rChunk) {
    const int cnt = (int)std::min<size_t>((size_t)rChunk, prs - q0);
    const int cntPad = (cnt + 127) & ~127;
    const CUtensorMap& tmX = (cnt == fullCnt) ? tmFull : tmTail;
    quant16RowsMx8K<WD, P16><<<(unsigned)((cntPad + 7) / 8), 256, 0, st>>>(g16, x8, sfX, q0, cnt, cntPad, ovf);
    mx8GridOutTrChunkGemm2PK<WD><<<dim3((unsigned)nT, (unsigned)(cntPad / 128)), 128, SMEM, st>>>(
        tmX, tmW, sfX, sfW, pairPtr, C, n, r0, rowsU, q0, cnt, cntPad, ovf);
  }
  return true;
}

bool launchGridOutTrChunk(int Wd, const void* g16P16, const CUtensorMap* tmW, const uint16_t* sfW,
                          void* pairP16, uint8_t* x8, uint16_t* sfX, int C, int n, size_t r0, size_t rows,
                          int rChunk, unsigned* ovf, cudaStream_t stream) {
  if (!tmW) return false;
  const P16* g16 = reinterpret_cast<const P16*>(g16P16);
  P16* pairPtr = reinterpret_cast<P16*>(pairP16);
  switch (Wd) {
    case 256: return launchOutTrW<256>(g16, *tmW, sfW, pairPtr, x8, sfX, C, n, r0, rows, rChunk, ovf, stream);
    case 320: return launchOutTrW<320>(g16, *tmW, sfW, pairPtr, x8, sfX, C, n, r0, rows, rChunk, ovf, stream);
    case 384: return launchOutTrW<384>(g16, *tmW, sfW, pairPtr, x8, sfX, C, n, r0, rows, rChunk, ovf, stream);
    case 448: return launchOutTrW<448>(g16, *tmW, sfW, pairPtr, x8, sfX, C, n, r0, rows, rChunk, ovf, stream);
    case 512: return launchOutTrW<512>(g16, *tmW, sfW, pairPtr, x8, sfX, C, n, r0, rows, rChunk, ovf, stream);
    default:  return false;
  }
}

#if LF_MXFP8_GRID_BIAS_SM12
void packBiasWeights(const half* Wb, half* wbT, int C, int heads, int hPad, unsigned* ovf, cudaStream_t stream) {
  const int total = hPad * C;
  if (total <= 0) return;
  packBiasWeightsK<<<(unsigned)((total + 255) / 256), 256, 0, stream>>>(Wb, wbT, C, heads, hPad, ovf);
}

template <int C, bool TR, int HMAX>
static bool launchInPairBiasW(const P16* pair, const float* lnScale, const float* lnOffset,
                              const CUtensorMap& tmW, const uint16_t* sfW, const float* gateBias, half* qkvgOut,
                              const half* wbT, half* biasOut, int heads, int biasStride, bool biasSwap, float biasScale,
                              uint8_t* x8, uint16_t* sfX, int n, int N, int Wd, int rChunk,
                              unsigned* ovf, cudaStream_t st) {
  const size_t prs = (size_t)n * (size_t)n;
  if (prs == 0) return true;
  const int fullCnt = (int)std::min<size_t>((size_t)rChunk, prs);
  const int tailCnt = (int)(prs % (size_t)rChunk);
  CUtensorMap tmFull{}, tmTail{};
  if (!encode2D(&tmFull, x8, C, fullCnt)) return false;
  if (tailCnt > 0 && tailCnt != fullCnt) {
    if (!encode2D(&tmTail, x8, C, tailCnt)) return false;
  }
  const int nT = (N + 127) >> 7;
  for (size_t q0 = 0; q0 < prs; q0 += (size_t)rChunk) {
    const int cnt = (int)std::min<size_t>((size_t)rChunk, prs - q0);
    const int cntPad = (cnt + 127) & ~127;
    const CUtensorMap& tmX = (cnt == fullCnt) ? tmFull : tmTail;
    lnQuantBiasPairGridInK<C, TR, HMAX><<<(unsigned)((cntPad + 7) / 8), 256, 0, st>>>(
        pair, x8, sfX, lnScale, lnOffset, wbT, biasOut, heads, n, biasStride, biasSwap, biasScale,
        q0, cnt, cntPad, ovf);
    mx8GridInGemm2PK<C><<<dim3((unsigned)nT, (unsigned)(cntPad / 128)), 128, SMEM, st>>>(
        tmX, tmW, sfX, sfW, gateBias, qkvgOut, N, Wd, q0, cnt, cntPad, ovf);
  }
  return true;
}

bool launchGridInPairBias(int C, bool tr, const void* pairP16, const float* lnScale, const float* lnOffset,
                          const CUtensorMap* tmW, const uint16_t* sfW, const float* gateBias, half* qkvgOut,
                          const half* wbT, half* biasOut, int heads, int biasStride, bool biasSwap, float biasScale,
                          uint8_t* x8, uint16_t* sfX, int n, int N, int Wd, int rChunk,
                          unsigned* ovf, cudaStream_t stream) {
  if (!tmW || !wbT || !biasOut || heads <= 0 || heads > 16 || n <= 0) return false;
  const P16* pair = reinterpret_cast<const P16*>(pairP16);
  auto goH = [&](auto cTag, auto trTag) -> bool {
    constexpr int CC = decltype(cTag)::value;
    constexpr bool TRV = decltype(trTag)::value;
    if (heads <= 4)
      return launchInPairBiasW<CC, TRV, 4>(pair, lnScale, lnOffset, *tmW, sfW, gateBias, qkvgOut, wbT, biasOut,
                                           heads, biasStride, biasSwap, biasScale, x8, sfX, n, N, Wd, rChunk, ovf, stream);
    if (heads <= 8)
      return launchInPairBiasW<CC, TRV, 8>(pair, lnScale, lnOffset, *tmW, sfW, gateBias, qkvgOut, wbT, biasOut,
                                           heads, biasStride, biasSwap, biasScale, x8, sfX, n, N, Wd, rChunk, ovf, stream);
    if (heads <= 12)
      return launchInPairBiasW<CC, TRV, 12>(pair, lnScale, lnOffset, *tmW, sfW, gateBias, qkvgOut, wbT, biasOut,
                                            heads, biasStride, biasSwap, biasScale, x8, sfX, n, N, Wd, rChunk, ovf, stream);
    return launchInPairBiasW<CC, TRV, 16>(pair, lnScale, lnOffset, *tmW, sfW, gateBias, qkvgOut, wbT, biasOut,
                                          heads, biasStride, biasSwap, biasScale, x8, sfX, n, N, Wd, rChunk, ovf, stream);
  };
  auto go = [&](auto cTag) -> bool {
    return tr ? goH(cTag, std::true_type{}) : goH(cTag, std::false_type{});
  };
  switch (C) {
    case 256: return go(std::integral_constant<int, 256>{});
    case 320: return go(std::integral_constant<int, 320>{});
    case 384: return go(std::integral_constant<int, 384>{});
    case 448: return go(std::integral_constant<int, 448>{});
    case 512: return go(std::integral_constant<int, 512>{});
    default:  return false;
  }
}

#if LF_MXFP8_GRID_1P256_SM12
bool launchGridInPairBias1P256(bool tr, const void* pairP16, const float* lnScale, const float* lnOffset,
                               const CUtensorMap* tmW64, const uint16_t* sfW, const float* gateBias, half* qkvgOut,
                               const half* wbT, half* biasOut, int heads, int biasStride, bool biasSwap, float biasScale,
                               int n, int N, int Wd, unsigned* ovf, cudaStream_t stream) {
  if (!ready1P256 || !tmW64 || !pairP16 || !lnScale || !lnOffset || !sfW || !qkvgOut || !wbT || !biasOut) return false;
#if LF_CHAI_QK32_SM12 && LF_FG2R64_SM12
  if (heads <= 0 || heads > 8 || n <= 0 || Wd <= 0 || N <= 0 || (N != 4 * Wd && !(Wd == 256 && N == 768)) || (N & 31) != 0) return false;
#else
  if (heads <= 0 || heads > 8 || n <= 0 || Wd <= 0 || N <= 0 || N != 4 * Wd || (N & 31) != 0) return false;
#endif
  if (biasStride < n || (biasStride & 7) != 0) return false;
  if ((((uintptr_t)qkvgOut | (uintptr_t)biasOut) & 15u) != 0) return false;
  const size_t prs = (size_t)n * (size_t)n;
  if (prs == 0) return true;
  if (prs > (size_t)UINT32_MAX) return false;
  const P16* pair = reinterpret_cast<const P16*>(pairP16);
  const unsigned grid = (unsigned)((prs + 127u) >> 7);
  if (heads <= 4) {
    if (tr)
      mx8GridIn1P256K<true, 4><<<grid, 256, SMEM_1P256, stream>>>(
          *tmW64, pair, lnScale, lnOffset, sfW, gateBias, qkvgOut, wbT, biasOut, heads, n, biasStride, biasSwap, biasScale, 0, prs, N, Wd, ovf);
    else
      mx8GridIn1P256K<false, 4><<<grid, 256, SMEM_1P256, stream>>>(
          *tmW64, pair, lnScale, lnOffset, sfW, gateBias, qkvgOut, wbT, biasOut, heads, n, biasStride, biasSwap, biasScale, 0, prs, N, Wd, ovf);
  } else {
    if (tr)
      mx8GridIn1P256K<true, 8><<<grid, 256, SMEM_1P256, stream>>>(
          *tmW64, pair, lnScale, lnOffset, sfW, gateBias, qkvgOut, wbT, biasOut, heads, n, biasStride, biasSwap, biasScale, 0, prs, N, Wd, ovf);
    else
      mx8GridIn1P256K<false, 8><<<grid, 256, SMEM_1P256, stream>>>(
          *tmW64, pair, lnScale, lnOffset, sfW, gateBias, qkvgOut, wbT, biasOut, heads, n, biasStride, biasSwap, biasScale, 0, prs, N, Wd, ovf);
  }
  return true;
}
#endif
#if LF_MXFP8_GRID_1PWIDE_SM12
bool launchGridInPairBias1PWide(int C, bool tr, const void* pairP16, const float* lnScale, const float* lnOffset,
                                const CUtensorMap* tmW64, const uint16_t* sfW, const float* gateBias, half* qkvgOut,
                                const half* wbT, half* biasOut, int heads, int biasStride, bool biasSwap, float biasScale,
                                int n, int N, int Wd, unsigned* ovf, cudaStream_t stream) {
  if (!((C == 320 && ready1P320) || (C == 384 && ready1P384))) return false;
  if (!tmW64 || !pairP16 || !lnScale || !lnOffset || !sfW || !qkvgOut || !wbT || !biasOut) return false;
  if (heads <= 0 || heads > 8 || n <= 0 || Wd <= 0 || N <= 0 || 4 * Wd != N || (N & 31) != 0) return false;
  if (biasStride < n || (biasStride & 7) != 0) return false;
  if ((((uintptr_t)pairP16 | (uintptr_t)qkvgOut | (uintptr_t)biasOut) & 15u) != 0) return false;
  if ((((uintptr_t)lnScale | (uintptr_t)lnOffset) & 7u) != 0) return false;
  if (gateBias && (((uintptr_t)gateBias) & 7u) != 0) return false;
  if ((size_t)n > (size_t)UINT32_MAX / (size_t)n) return false;
  const size_t prs = (size_t)n * (size_t)n;
  if (prs == 0) return true;
  const size_t gridSz = (prs + 95u) / 96u;
  if (gridSz > (size_t)UINT32_MAX) return false;
  if (prs > SIZE_MAX / ((size_t)C * sizeof(P16)) || prs > SIZE_MAX / ((size_t)N * sizeof(half))) return false;
  if ((size_t)heads * (size_t)n > SIZE_MAX / ((size_t)biasStride * sizeof(half))) return false;
  const size_t pairBytes = prs * (size_t)C * sizeof(P16);
  const size_t qBytes = prs * (size_t)N * sizeof(half);
  const size_t bBytes = (size_t)heads * (size_t)n * (size_t)biasStride * sizeof(half);
  if (rangesOverlap(pairP16, pairBytes, qkvgOut, qBytes) ||
      rangesOverlap(pairP16, pairBytes, biasOut, bBytes) ||
      rangesOverlap(qkvgOut, qBytes, biasOut, bBytes))
    return false;
  const P16* pair = reinterpret_cast<const P16*>(pairP16);
  const unsigned grid = (unsigned)gridSz;
  auto go = [&](auto cTag) {
    constexpr int CC = decltype(cTag)::value;
    constexpr size_t sm = smem1PWide(CC);
    if (heads <= 4) {
      if (tr)
        mx8GridIn1PWideK<CC, true, 4><<<grid, 192, sm, stream>>>(
            *tmW64, pair, lnScale, lnOffset, sfW, gateBias, qkvgOut, wbT, biasOut, heads, n, biasStride, biasSwap, biasScale, 0, prs, N, Wd, ovf);
      else
        mx8GridIn1PWideK<CC, false, 4><<<grid, 192, sm, stream>>>(
            *tmW64, pair, lnScale, lnOffset, sfW, gateBias, qkvgOut, wbT, biasOut, heads, n, biasStride, biasSwap, biasScale, 0, prs, N, Wd, ovf);
    } else {
      if (tr)
        mx8GridIn1PWideK<CC, true, 8><<<grid, 192, sm, stream>>>(
            *tmW64, pair, lnScale, lnOffset, sfW, gateBias, qkvgOut, wbT, biasOut, heads, n, biasStride, biasSwap, biasScale, 0, prs, N, Wd, ovf);
      else
        mx8GridIn1PWideK<CC, false, 8><<<grid, 192, sm, stream>>>(
            *tmW64, pair, lnScale, lnOffset, sfW, gateBias, qkvgOut, wbT, biasOut, heads, n, biasStride, biasSwap, biasScale, 0, prs, N, Wd, ovf);
    }
  };
  if (C == 320) go(std::integral_constant<int, 320>{});
  else          go(std::integral_constant<int, 384>{});
  return check1PLaunch(stream);
}
#endif
#if LF_MXFP8_GRID_1PBIG_SM12
bool launchGridInPairBias1PBig(int C, bool tr, const void* pairP16, const float* lnScale, const float* lnOffset,
                               const CUtensorMap* tmW, const uint16_t* sfW, const float* gateBias, half* qkvgOut,
                               const half* wbT, half* biasOut, int heads, int biasStride, bool biasSwap, float biasScale,
                               int n, int N, int Wd, unsigned* ovf, cudaStream_t stream) {
#if LF_MXFP8_GRID_1PBIG_EXT_SM12
#if LF_MXFP8_GRID_1PBIG_448_SM12
  const bool use448Big = (C == 448) && (n >= LF_MXFP8_GRID_1PBIG_448_BIG_MIN_N) && ((ready1PBigMask & (1 << 7)) != 0);
  const int bit = (C == 320) ? (heads <= 8 ? 1 : (1 << 3))
                : (C == 384 ? (heads <= 8 ? 2 : (1 << 4))
                : (C == 512 ? (heads <= 8 ? 4 : (1 << 5))
                : (C == 448 ? (use448Big ? (1 << 7) : (1 << 6)) : 0)));
#else
  const int bit = (C == 320) ? (heads <= 8 ? 1 : (1 << 3))
                : (C == 384 ? (heads <= 8 ? 2 : (1 << 4))
                : (C == 512 ? (heads <= 8 ? 4 : (1 << 5)) : 0));
#endif
  const int maxH = (C == 384) ? 12 : 16;
#else
  const int maxH = 8;
  const int bit = (C == 320) ? 1 : (C == 384 ? 2 : (C == 512 ? 4 : 0));
#endif
  if (!bit || !(ready1PBigMask & bit)) return false;
  if (!tmW || !pairP16 || !lnScale || !lnOffset || !sfW || !qkvgOut || !wbT || !biasOut) return false;
  if (heads <= 0 || heads > maxH || n <= 0 || Wd <= 0 || N <= 0 || 4 * Wd != N || (N & 31) != 0) return false;
  if (biasStride < n || (biasStride & 7) != 0) return false;
  if ((((uintptr_t)pairP16 | (uintptr_t)qkvgOut | (uintptr_t)biasOut) & 15u) != 0) return false;
  if ((((uintptr_t)lnScale | (uintptr_t)lnOffset) & 7u) != 0) return false;
  if ((((uintptr_t)wbT) & 3u) != 0) return false;
  if (gateBias && (((uintptr_t)gateBias) & 7u) != 0) return false;
  if ((size_t)n > (size_t)UINT32_MAX / (size_t)n) return false;
  const size_t prs = (size_t)n * (size_t)n;
  if (prs == 0) return true;
#if LF_MXFP8_GRID_1PBIG_EXT_SM12 && LF_MXFP8_GRID_1PBIG_448_SM12
  const size_t bm = (C == 448) ? (use448Big ? 160u : 128u) : ((C == 512) ? 128u : 192u);
#else
  const size_t bm = (C == 512) ? 128u : 192u;
#endif
  const size_t gridSz = (prs + bm - 1u) / bm;
  if (gridSz > (size_t)UINT32_MAX) return false;
  if (prs > SIZE_MAX / ((size_t)C * sizeof(P16)) || prs > SIZE_MAX / ((size_t)N * sizeof(half))) return false;
  if ((size_t)heads * (size_t)n > SIZE_MAX / ((size_t)biasStride * sizeof(half))) return false;
  const size_t pairBytes = prs * (size_t)C * sizeof(P16);
  const size_t qBytes = prs * (size_t)N * sizeof(half);
  const size_t bBytes = (size_t)heads * (size_t)n * (size_t)biasStride * sizeof(half);
  if (rangesOverlap(pairP16, pairBytes, qkvgOut, qBytes) ||
      rangesOverlap(pairP16, pairBytes, biasOut, bBytes) ||
      rangesOverlap(qkvgOut, qBytes, biasOut, bBytes))
    return false;
  const P16* pair = reinterpret_cast<const P16*>(pairP16);
  const unsigned grid = (unsigned)gridSz;
  auto goH = [&](auto cTag, auto bmTag, size_t sm) {
    constexpr int CC = decltype(cTag)::value;
    constexpr int BMO = decltype(bmTag)::value;
    constexpr int NTH = ((BMO ? (BMO / 32) : (CC == 512 ? 4 : 3)) * 4) * 32;
    if (heads <= 4) {
      if (tr) mx8GridIn1PBigK<CC, true,  4, BMO><<<grid, NTH, sm, stream>>>(
          *tmW, pair, lnScale, lnOffset, sfW, gateBias, qkvgOut, wbT, biasOut, heads, n, biasStride, biasSwap, biasScale, 0, prs, N, Wd, ovf);
      else    mx8GridIn1PBigK<CC, false, 4, BMO><<<grid, NTH, sm, stream>>>(
          *tmW, pair, lnScale, lnOffset, sfW, gateBias, qkvgOut, wbT, biasOut, heads, n, biasStride, biasSwap, biasScale, 0, prs, N, Wd, ovf);
    } else if (heads <= 8) {
      if (tr) mx8GridIn1PBigK<CC, true,  8, BMO><<<grid, NTH, sm, stream>>>(
          *tmW, pair, lnScale, lnOffset, sfW, gateBias, qkvgOut, wbT, biasOut, heads, n, biasStride, biasSwap, biasScale, 0, prs, N, Wd, ovf);
      else    mx8GridIn1PBigK<CC, false, 8, BMO><<<grid, NTH, sm, stream>>>(
          *tmW, pair, lnScale, lnOffset, sfW, gateBias, qkvgOut, wbT, biasOut, heads, n, biasStride, biasSwap, biasScale, 0, prs, N, Wd, ovf);
    }
#if LF_MXFP8_GRID_1PBIG_EXT_SM12
    else if (heads <= 12 && BMO != 160) {
      if constexpr (BMO != 160) {
        if (tr) mx8GridIn1PBigK<CC, true,  12, BMO><<<grid, NTH, sm, stream>>>(
            *tmW, pair, lnScale, lnOffset, sfW, gateBias, qkvgOut, wbT, biasOut, heads, n, biasStride, biasSwap, biasScale, 0, prs, N, Wd, ovf);
        else    mx8GridIn1PBigK<CC, false, 12, BMO><<<grid, NTH, sm, stream>>>(
            *tmW, pair, lnScale, lnOffset, sfW, gateBias, qkvgOut, wbT, biasOut, heads, n, biasStride, biasSwap, biasScale, 0, prs, N, Wd, ovf);
      }
    } else {
      if constexpr (CC != 384) {
        if (tr) mx8GridIn1PBigK<CC, true,  16, BMO><<<grid, NTH, sm, stream>>>(
            *tmW, pair, lnScale, lnOffset, sfW, gateBias, qkvgOut, wbT, biasOut, heads, n, biasStride, biasSwap, biasScale, 0, prs, N, Wd, ovf);
        else    mx8GridIn1PBigK<CC, false, 16, BMO><<<grid, NTH, sm, stream>>>(
            *tmW, pair, lnScale, lnOffset, sfW, gateBias, qkvgOut, wbT, biasOut, heads, n, biasStride, biasSwap, biasScale, 0, prs, N, Wd, ovf);
      }
    }
#endif
  };
  if (C == 320)      goH(std::integral_constant<int, 320>{}, std::integral_constant<int, 0>{}, SMEM_1PBIG_320);
  else if (C == 384) goH(std::integral_constant<int, 384>{}, std::integral_constant<int, 0>{}, SMEM_1PBIG_384);
#if LF_MXFP8_GRID_1PBIG_EXT_SM12 && LF_MXFP8_GRID_1PBIG_448_SM12
  else if (C == 448) {
    if (use448Big) goH(std::integral_constant<int, 448>{}, std::integral_constant<int, 160>{}, SMEM_1PBIG_448_160);
    else           goH(std::integral_constant<int, 448>{}, std::integral_constant<int, 128>{}, SMEM_1PBIG_448_128);
  }
#endif
  else               goH(std::integral_constant<int, 512>{}, std::integral_constant<int, 0>{}, SMEM_1PBIG_512);
  return check1PLaunch(stream);
}
#endif
#endif
#include "mx8grid12_mpfa.inc"
#if LF_MOL1_F8L128_SM12 && LF_MXFP8_GRID_1PBIG_SM12 && LF_MXFP8_GRID_1PBIG_EXT_SM12
bool launchGridInPair1PBigF8(int C, bool tr, const void* pairP16, const float* lnScale, const float* lnOffset,
                             const CUtensorMap* tmW, const uint16_t* sfW, const float* gateBias, const F8Out& f8,
                             int n, size_t r0, size_t rows, int N, int Wd, unsigned* ovf, cudaStream_t stream) {
#if LF_WIDE_F8L128_SM12
  if (C != 320 && !(LF_MXFP8_GRID_1PBIG_448_SM12 && C == 448) &&
      !((LF_WIDE_F8L128_SM12 & 1) && C == 256) &&
      !((LF_WIDE_F8L128_SM12 & 2) && C == 384) &&
      !((LF_WIDE_F8L128_SM12 & 4) && C == 512)) return false;
#elif LF_MXFP8_GRID_1PBIG_448_SM12
  if (C != 320 && C != 448) return false;
#else
  if (C != 320) return false;
#endif
  if (!tmW || !pairP16 || !lnScale || !lnOffset || !sfW || !f8.q8 || !f8.k8 || !f8.v8 || !f8.g16) return false;
  if (!std::isfinite(f8.qScale8) || f8.qScale8 <= 0.f) return false;
  if (n <= 0 || Wd <= 0 || N <= 0 || 4 * Wd != N || (Wd & 31) != 0) return false;
  if ((((uintptr_t)pairP16 | (uintptr_t)f8.q8 | (uintptr_t)f8.k8 | (uintptr_t)f8.v8 | (uintptr_t)f8.g16) & 15u) != 0) return false;
  if ((((uintptr_t)lnScale | (uintptr_t)lnOffset) & 7u) != 0) return false;
  if (gateBias && (((uintptr_t)gateBias) & 7u) != 0) return false;
  if (rows == 0) return true;
  if (rows > (size_t)UINT32_MAX / (size_t)n) return false;
  const size_t prs = rows * (size_t)n;
  const bool is256 = (C == 256);
  const bool is320 = (C == 320);
  const bool is384 = (C == 384);
  const bool is512 = (C == 512);
  const int rbit = is256 ? (1 << 5) : (is320 ? (1 << 2) : (is384 ? (1 << 3) : (is512 ? (1 << 4) : (1 << 1))));
  if (!(ready1PBigF8Mask & rbit)) return false;
#if LF_MOL1_F8L128_VT8_SM12
  if (is384 && f8.vt8 != nullptr) return false;
#endif
  const size_t bm = (is256 || is320 || is384) ? 192u : 128u;
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
  const bool useP16 = (f8.vt8 != nullptr) && (n >= (int)bm) && ((n & 15) != 0);
  // A partial grid can have just one row. Bound the signed roundup too.
  if (useP16 && n > INT32_MAX - 15) return false;
  const int n16h = useP16 ? ((n + 15) & ~15) : n;
  if (rows > (size_t)UINT32_MAX / (size_t)n16h) return false;
  const Vt8Pad16Div p16d = useP16 ? makeVt8Pad16Div(n16h, (uint32_t)rows) : Vt8Pad16Div{0u, 0u, 0, 0u};
  const size_t gridSz = (rows * (size_t)n16h + bm - 1u) / bm;
#else
  const size_t gridSz = (prs + bm - 1u) / bm;
#endif
  if (gridSz > (size_t)UINT32_MAX) return false;
  if (r0 > SIZE_MAX / (size_t)n || r0 * (size_t)n > SIZE_MAX - prs) return false;
  if (tr && ((size_t)n > SIZE_MAX / (size_t)n || r0 > (size_t)n || rows > (size_t)n - r0)) return false;
  const size_t pairElems = tr ? ((size_t)n * (size_t)n) : (r0 * (size_t)n + prs);
  if (pairElems > SIZE_MAX / ((size_t)C * sizeof(P16)) || prs > SIZE_MAX / ((size_t)Wd * sizeof(half))) return false;
  const size_t pairBytes = pairElems * (size_t)C * sizeof(P16);
  const size_t pBytes = prs * (size_t)Wd;
  const size_t gBytes = pBytes * sizeof(half);
  if (rangesOverlap(pairP16, pairBytes, f8.q8, pBytes) ||
      rangesOverlap(pairP16, pairBytes, f8.k8, pBytes) ||
      rangesOverlap(pairP16, pairBytes, f8.v8, pBytes) ||
      rangesOverlap(pairP16, pairBytes, f8.g16, gBytes)) return false;
  const P16* pair = reinterpret_cast<const P16*>(pairP16);
  const unsigned grid = (unsigned)gridSz;
#if LF_MOL1_F8L128_VT8_SM12
  if (f8.vt8) {
    if (n < (int)bm || f8.nk < n || (f8.nk & 63) != 0 || (((uintptr_t)f8.vt8) & 15u) != 0 ||
        rows > SIZE_MAX / ((size_t)Wd * (size_t)f8.nk)) return false;
    const size_t vtBytes = rows * (size_t)Wd * (size_t)f8.nk;
    if (rangesOverlap(pairP16, pairBytes, f8.vt8, vtBytes) ||
        rangesOverlap(f8.vt8, vtBytes, f8.q8, pBytes) ||
        rangesOverlap(f8.vt8, vtBytes, f8.k8, pBytes) ||
        rangesOverlap(f8.vt8, vtBytes, f8.g16, gBytes)) return false;
  }
  if (is320) {
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
    if (useP16) {
      if (tr) mx8GridIn1PBigK<320, true,  0, 0, true, true><<<grid, 12 * 32, 99584u, stream>>>(
          *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf,
          f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8, f8.vt8, f8.nk, p16d);
      else    mx8GridIn1PBigK<320, false, 0, 0, true, true><<<grid, 12 * 32, 99584u, stream>>>(
          *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf,
          f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8, f8.vt8, f8.nk, p16d);
    } else
#endif
    if (tr) mx8GridIn1PBigK<320, true,  0, 0, true><<<grid, 12 * 32, 99584u, stream>>>(
        *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf,
        f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8, f8.vt8, f8.nk);
    else    mx8GridIn1PBigK<320, false, 0, 0, true><<<grid, 12 * 32, 99584u, stream>>>(
        *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf,
        f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8, f8.vt8, f8.nk);
#if LF_WIDE_F8L128_SM12 & 1
  } else if (is256) {
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
    if (useP16) {
      if (tr) mx8GridIn1PBigK<256, true,  0, 0, true, true><<<grid, 12 * 32, 87296u, stream>>>(
          *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf,
          f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8, f8.vt8, f8.nk, p16d);
      else    mx8GridIn1PBigK<256, false, 0, 0, true, true><<<grid, 12 * 32, 87296u, stream>>>(
          *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf,
          f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8, f8.vt8, f8.nk, p16d);
    } else
#endif
    if (tr) mx8GridIn1PBigK<256, true,  0, 0, true><<<grid, 12 * 32, 87296u, stream>>>(
        *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf,
        f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8, f8.vt8, f8.nk);
    else    mx8GridIn1PBigK<256, false, 0, 0, true><<<grid, 12 * 32, 87296u, stream>>>(
        *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf,
        f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8, f8.vt8, f8.nk);
#endif
#if LF_WIDE_F8L128_SM12 & 2
  } else if (is384) {
    if (tr) mx8GridIn1PBigK<384, true,  0, 0, true><<<grid, 12 * 32, SMEM_1PBIG_384, stream>>>(
        *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf,
        f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8, nullptr, 0);
    else    mx8GridIn1PBigK<384, false, 0, 0, true><<<grid, 12 * 32, SMEM_1PBIG_384, stream>>>(
        *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf,
        f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8, nullptr, 0);
#endif
#if LF_WIDE_F8L128_SM12 & 4
  } else if (is512) {
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
    if (useP16) {
      if (tr) mx8GridIn1PBigK<512, true,  0, 0, true, true><<<grid, 16 * 32, 99584u, stream>>>(
          *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf,
          f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8, f8.vt8, f8.nk, p16d);
      else    mx8GridIn1PBigK<512, false, 0, 0, true, true><<<grid, 16 * 32, 99584u, stream>>>(
          *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf,
          f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8, f8.vt8, f8.nk, p16d);
    } else
#endif
    if (tr) mx8GridIn1PBigK<512, true,  0, 0, true><<<grid, 16 * 32, 99584u, stream>>>(
        *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf,
        f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8, f8.vt8, f8.nk);
    else    mx8GridIn1PBigK<512, false, 0, 0, true><<<grid, 16 * 32, 99584u, stream>>>(
        *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf,
        f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8, f8.vt8, f8.nk);
#endif
  } else {
#if LF_MXFP8_GRID_1PBIG_448_SM12
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
    if (useP16) {
      if (tr) mx8GridIn1PBigK<448, true,  0, 128, true, true><<<grid, 16 * 32, 91392u, stream>>>(
          *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf,
          f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8, f8.vt8, f8.nk, p16d);
      else    mx8GridIn1PBigK<448, false, 0, 128, true, true><<<grid, 16 * 32, 91392u, stream>>>(
          *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf,
          f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8, f8.vt8, f8.nk, p16d);
    } else
#endif
    if (tr) mx8GridIn1PBigK<448, true,  0, 128, true><<<grid, 16 * 32, 91392u, stream>>>(
        *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf,
        f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8, f8.vt8, f8.nk);
    else    mx8GridIn1PBigK<448, false, 0, 128, true><<<grid, 16 * 32, 91392u, stream>>>(
        *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf,
        f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8, f8.vt8, f8.nk);
#endif
  }
#else
  if (is320) {
    if (tr) mx8GridIn1PBigK<320, true,  0, 0, true><<<grid, 12 * 32, SMEM_1PBIG_320, stream>>>(
        *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf,
        f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8);
    else    mx8GridIn1PBigK<320, false, 0, 0, true><<<grid, 12 * 32, SMEM_1PBIG_320, stream>>>(
        *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf,
        f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8);
#if LF_WIDE_F8L128_SM12 & 1
  } else if (is256) {
    if (tr) mx8GridIn1PBigK<256, true,  0, 0, true><<<grid, 12 * 32, 74288u, stream>>>(
        *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf,
        f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8);
    else    mx8GridIn1PBigK<256, false, 0, 0, true><<<grid, 12 * 32, 74288u, stream>>>(
        *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf,
        f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8);
#endif
#if LF_WIDE_F8L128_SM12 & 2
  } else if (is384) {
    if (tr) mx8GridIn1PBigK<384, true,  0, 0, true><<<grid, 12 * 32, SMEM_1PBIG_384, stream>>>(
        *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf,
        f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8);
    else    mx8GridIn1PBigK<384, false, 0, 0, true><<<grid, 12 * 32, SMEM_1PBIG_384, stream>>>(
        *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf,
        f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8);
#endif
#if LF_WIDE_F8L128_SM12 & 4
  } else if (is512) {
    if (tr) mx8GridIn1PBigK<512, true,  0, 0, true><<<grid, 16 * 32, SMEM_1PBIG_512, stream>>>(
        *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf,
        f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8);
    else    mx8GridIn1PBigK<512, false, 0, 0, true><<<grid, 16 * 32, SMEM_1PBIG_512, stream>>>(
        *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf,
        f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8);
#endif
  } else {
#if LF_MXFP8_GRID_1PBIG_448_SM12
    if (tr) mx8GridIn1PBigK<448, true,  0, 128, true><<<grid, 16 * 32, SMEM_1PBIG_448_128, stream>>>(
        *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf,
        f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8);
    else    mx8GridIn1PBigK<448, false, 0, 128, true><<<grid, 16 * 32, SMEM_1PBIG_448_128, stream>>>(
        *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf,
        f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8);
#endif
  }
#endif
  return check1PLaunch(stream);
}
#if LF_MXFP8_GRID_BIAS_SM12
bool launchGridInPairBias1PBigF8(int C, bool tr, const void* pairP16, const float* lnScale, const float* lnOffset,
                                 const CUtensorMap* tmW, const uint16_t* sfW, const float* gateBias, const F8Out& f8,
                                 const half* wbT, half* biasOut, int heads, int biasStride, bool biasSwap, float biasScale,
                                 int n, int N, int Wd, unsigned* ovf, cudaStream_t stream) {
#if LF_WIDE_F8L128_SM12
  const bool okCfg = (C == 320 && (ready1PBigF8Mask & (1 << 0)) && heads > 8 && heads <= 12) ||
                     ((LF_WIDE_F8L128_SM12 & 1) && C == 256 && (ready1PBigF8Mask & (1 << 6)) && heads > 0 && heads <= 8) ||
                     ((LF_WIDE_F8L128_SM12 & 2) && C == 384 && (ready1PBigF8Mask & (1 << 7)) && heads > 8 && heads <= 12);
  if (!okCfg) return false;
#if LF_MOL1_F8L128_VT8_SM12
  if (C == 384 && f8.vt8 != nullptr) return false;
#endif
#else
  if (C != 320 || !(ready1PBigF8Mask & (1 << 0)) || heads <= 8 || heads > 12) return false;
#endif
  if (!tmW || !pairP16 || !lnScale || !lnOffset || !sfW || !wbT || !biasOut || !f8.q8 || !f8.k8 || !f8.v8 || !f8.g16) return false;
  if (!std::isfinite(f8.qScale8) || f8.qScale8 <= 0.f) return false;
  if (n <= 0 || Wd <= 0 || N <= 0 || 4 * Wd != N || (Wd & 31) != 0 || biasStride < n || (biasStride & 7) != 0) return false;
  if ((((uintptr_t)pairP16 | (uintptr_t)biasOut | (uintptr_t)f8.q8 | (uintptr_t)f8.k8 | (uintptr_t)f8.v8 | (uintptr_t)f8.g16) & 15u) != 0) return false;
  if ((((uintptr_t)lnScale | (uintptr_t)lnOffset) & 7u) != 0 || (((uintptr_t)wbT) & 3u) != 0) return false;
  if (gateBias && (((uintptr_t)gateBias) & 7u) != 0) return false;
  if ((size_t)n > (size_t)UINT32_MAX / (size_t)n) return false;
  const size_t prs = (size_t)n * (size_t)n;
  if (prs == 0) return true;
  const size_t bm = (C == 512) ? 128u : 192u;
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
  const bool useP16 = (f8.vt8 != nullptr) && (n >= (int)bm) && ((n & 15) != 0);
  if (useP16 && n > INT32_MAX - 15) return false;
  const int n16h = useP16 ? ((n + 15) & ~15) : n;
  if ((size_t)n > (size_t)UINT32_MAX / (size_t)n16h) return false;
  const Vt8Pad16Div p16d = useP16 ? makeVt8Pad16Div(n16h, (uint32_t)n) : Vt8Pad16Div{0u, 0u, 0, 0u};
  const size_t gridSz = ((size_t)n * (size_t)n16h + bm - 1u) / bm;
#else
  const size_t gridSz = (prs + bm - 1u) / bm;
#endif
  if (gridSz > (size_t)UINT32_MAX) return false;
  if (prs > SIZE_MAX / ((size_t)C * sizeof(P16)) || prs > SIZE_MAX / ((size_t)Wd * sizeof(half))) return false;
  if ((size_t)heads > SIZE_MAX / (size_t)n || (size_t)heads * (size_t)n > SIZE_MAX / ((size_t)biasStride * sizeof(half))) return false;
  const size_t pairBytes = prs * (size_t)C * sizeof(P16);
  const size_t bBytes = (size_t)heads * (size_t)n * (size_t)biasStride * sizeof(half);
  const size_t pBytes = prs * (size_t)Wd;
  const size_t gBytes = pBytes * sizeof(half);
  if (rangesOverlap(pairP16, pairBytes, f8.q8, pBytes) ||
      rangesOverlap(pairP16, pairBytes, f8.k8, pBytes) ||
      rangesOverlap(pairP16, pairBytes, f8.v8, pBytes) ||
      rangesOverlap(pairP16, pairBytes, f8.g16, gBytes) ||
      rangesOverlap(pairP16, pairBytes, biasOut, bBytes) ||
      rangesOverlap(biasOut, bBytes, f8.q8, pBytes) ||
      rangesOverlap(biasOut, bBytes, f8.k8, pBytes) ||
      rangesOverlap(biasOut, bBytes, f8.v8, pBytes) ||
      rangesOverlap(biasOut, bBytes, f8.g16, gBytes)) return false;
  const P16* pair = reinterpret_cast<const P16*>(pairP16);
#if LF_MOL1_F8L128_VT8_SM12
  if (f8.vt8) {
    if (n < (int)bm || f8.nk < n || (f8.nk & 63) != 0 || (((uintptr_t)f8.vt8) & 15u) != 0 ||
        (size_t)n > SIZE_MAX / ((size_t)Wd * (size_t)f8.nk)) return false;
    const size_t vtBytes = (size_t)n * (size_t)Wd * (size_t)f8.nk;
    if (rangesOverlap(pairP16, pairBytes, f8.vt8, vtBytes) ||
        rangesOverlap(biasOut, bBytes, f8.vt8, vtBytes) ||
        rangesOverlap(f8.vt8, vtBytes, f8.q8, pBytes) ||
        rangesOverlap(f8.vt8, vtBytes, f8.k8, pBytes) ||
        rangesOverlap(f8.vt8, vtBytes, f8.g16, gBytes)) return false;
  }
  auto goB = [&](auto cTag, auto hTag, size_t sm) {
    constexpr int CC = decltype(cTag)::value;
    constexpr int HH = decltype(hTag)::value;
    constexpr int NTH = (CC == 512 ? 16 : 12) * 32;
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
    if (useP16) {
      if (tr) mx8GridIn1PBigK<CC, true,  HH, 0, true, true><<<(unsigned)gridSz, NTH, sm, stream>>>(
          *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, wbT, biasOut, heads, n, biasStride, biasSwap, biasScale, 0, prs, N, Wd, ovf,
          f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8, f8.vt8, f8.nk, p16d);
      else    mx8GridIn1PBigK<CC, false, HH, 0, true, true><<<(unsigned)gridSz, NTH, sm, stream>>>(
          *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, wbT, biasOut, heads, n, biasStride, biasSwap, biasScale, 0, prs, N, Wd, ovf,
          f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8, f8.vt8, f8.nk, p16d);
      return;
    }
#endif
    if (tr) mx8GridIn1PBigK<CC, true,  HH, 0, true><<<(unsigned)gridSz, NTH, sm, stream>>>(
        *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, wbT, biasOut, heads, n, biasStride, biasSwap, biasScale, 0, prs, N, Wd, ovf,
        f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8, f8.vt8, f8.nk);
    else    mx8GridIn1PBigK<CC, false, HH, 0, true><<<(unsigned)gridSz, NTH, sm, stream>>>(
        *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, wbT, biasOut, heads, n, biasStride, biasSwap, biasScale, 0, prs, N, Wd, ovf,
        f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8, f8.vt8, f8.nk);
  };
  if (C == 320)      goB(std::integral_constant<int, 320>{}, std::integral_constant<int, 12>{}, 99584u);
#if LF_WIDE_F8L128_SM12
  else if (C == 256) { if constexpr ((LF_WIDE_F8L128_SM12 & 1) != 0) goB(std::integral_constant<int, 256>{}, std::integral_constant<int, 8>{},  87296u); }
  else if (C == 384) { if constexpr ((LF_WIDE_F8L128_SM12 & 2) != 0) goB(std::integral_constant<int, 384>{}, std::integral_constant<int, 12>{}, SMEM_1PBIG_384); }
#endif
#else
  auto goB0 = [&](auto cTag, auto hTag, size_t sm) {
    constexpr int CC = decltype(cTag)::value;
    constexpr int HH = decltype(hTag)::value;
    constexpr int NTH = (CC == 512 ? 16 : 12) * 32;
    if (tr) mx8GridIn1PBigK<CC, true,  HH, 0, true><<<(unsigned)gridSz, NTH, sm, stream>>>(
        *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, wbT, biasOut, heads, n, biasStride, biasSwap, biasScale, 0, prs, N, Wd, ovf,
        f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8);
    else    mx8GridIn1PBigK<CC, false, HH, 0, true><<<(unsigned)gridSz, NTH, sm, stream>>>(
        *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, wbT, biasOut, heads, n, biasStride, biasSwap, biasScale, 0, prs, N, Wd, ovf,
        f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8);
  };
  if (C == 320)      goB0(std::integral_constant<int, 320>{}, std::integral_constant<int, 12>{}, SMEM_1PBIG_320);
#if LF_WIDE_F8L128_SM12
  else if (C == 256) { if constexpr ((LF_WIDE_F8L128_SM12 & 1) != 0) goB0(std::integral_constant<int, 256>{}, std::integral_constant<int, 8>{},  74288u); }
  else if (C == 384) { if constexpr ((LF_WIDE_F8L128_SM12 & 2) != 0) goB0(std::integral_constant<int, 384>{}, std::integral_constant<int, 12>{}, SMEM_1PBIG_384); }
#endif
#endif
  return check1PLaunch(stream);
}
#endif
#endif
}  // namespace mx8g12
#endif
