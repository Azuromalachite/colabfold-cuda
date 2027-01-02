// mx8grid12_dev.cuh - Shared device primitives and tiny host helpers for mx8grid12*_tu.cu (sm_120a / sm_121a).
#pragma once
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
#else
#define MX8G12_DEV 0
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

#if LF_MXFP8_GRID_BIAS_SM12 || LF_MPFA12_SM12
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
#endif

static inline bool encode2D(CUtensorMap* out, const uint8_t* ptr, int cols, int rows, uint32_t boxRows = 128u) {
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

#if LF_MXFP8_GRID_1PWIDE_SM12 || LF_MXFP8_GRID_1PBIG_SM12
static inline bool rangesOverlap(const void* a, size_t aBytes, const void* b, size_t bBytes) {
  const uintptr_t a0 = reinterpret_cast<uintptr_t>(a), a1 = a0 + aBytes;
  const uintptr_t b0 = reinterpret_cast<uintptr_t>(b), b1 = b0 + bBytes;
  return a1 < a0 || b1 < b0 || (a0 < b1 && b0 < a1);
}

static inline bool check1PLaunch(cudaStream_t stream) {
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

#if LF_MXFP8_GRID_1PBIG_SM12
void init1PBigReady();
#endif
}  // namespace mx8g12
#endif
