// mx8diff2_12_tu.cu - Blackwell (sm_120a / sm_121a) Multi-CTA <= 49.7 KB MXFP8 Diffusion Suite.
// Guarded strictly by #if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
// so 9-arch builds (sm_75..121a + compute_100) compile with 0 warnings and 0 B spills.
// Zero -lcuda dependency (runtime cuTensorMapEncodeTiled via cudaGetDriverEntryPointByVersion).
#include "mx8diff2_12.h"
#include "mx8diff12.h"      // (launchFew)
#include "dtf16_12.h"       // (LF_DT_F16_BN192_SM12)
#if LF_MXFP8_DIFF2_SM12
#include <cuda.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstring>
#include <type_traits>
#include "mx8upgrid12.cuh"

namespace mx8df2 {

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
#define MX8DF2_DEV 1
static __global__ void __launch_bounds__(32) mx8df2ProbeK() {}
#else
#define MX8DF2_DEV 0
static __global__ void mx8df2ProbeK() {}
#endif

struct RelaxedCaptureGuard {
  cudaStreamCaptureMode prev = cudaStreamCaptureModeRelaxed;
  bool swapped = false;
  RelaxedCaptureGuard() {
    swapped = (cudaThreadExchangeStreamCaptureMode(&prev) == cudaSuccess);
    if (!swapped) (void)cudaGetLastError();
  }
  ~RelaxedCaptureGuard() {
    if (swapped) {
      if (cudaThreadExchangeStreamCaptureMode(&prev) != cudaSuccess) (void)cudaGetLastError();
    }
  }
  RelaxedCaptureGuard(const RelaxedCaptureGuard&) = delete;
  RelaxedCaptureGuard& operator=(const RelaxedCaptureGuard&) = delete;
};

using TmaEncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
                                 const cuuint64_t*, const cuuint64_t*, const cuuint32_t*, const cuuint32_t*,
                                 CUtensorMapInterleave, CUtensorMapSwizzle,
                                 CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

static TmaEncodeFn resolveTmaEncoder() {
  static const TmaEncodeFn fn = []() -> TmaEncodeFn {      // (once for the process: --multi's lanes ask at the same time)
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q{};
#if CUDART_VERSION >= 12050
    const cudaError_t e = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
#else
    const cudaError_t e = cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q);
#endif
    if (e == cudaSuccess && q == cudaDriverEntryPointSuccess && p) return reinterpret_cast<TmaEncodeFn>(p);
    (void)cudaGetLastError();
    return nullptr;
  }();
  return fn;
}

static int deviceSmCount() {
  static std::atomic<int> cache[64]{};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return 0;
  }
  if (dev >= 0 && dev < 64) {
    const int cached = cache[dev].load(std::memory_order_relaxed);
    if (cached > 0) return cached;
  }
  int sms = 0;
  if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return 0;
  }
  if (dev >= 0 && dev < 64 && sms > 0) cache[dev].store(sms, std::memory_order_relaxed);
  return sms;
}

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

__device__ __forceinline__ bool isFiniteBit(float x) {
  uint32_t u;
  memcpy(&u, &x, 4);
  return (u & 0x7F800000u) != 0x7F800000u;
}

#if MX8DF2_DEV
__device__ __forceinline__ uint32_t e4x4(float a, float b, float c, float d) {
  const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return lo | (hi << 16);
}
__device__ __forceinline__ uint32_t e4x2(float a, float b) {
  return (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ float siluT(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return x * fmaf(0.5f, t, 0.5f);
}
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
__device__ __forceinline__ void stsm4(uint32_t a, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
               :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
template <int BID>
__device__ __forceinline__ void mx8(float* c, const uint32_t* a, uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  asm("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%11,0}, %12, {%11,0};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "n"(BID), "r"(sfb));
}
#if LF_MX8DF2_1P_SM12
template <int BID_B>
__device__ __forceinline__ void mx8_a0b(float* c, const uint32_t* a, uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  asm("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {%12,0};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb), "n"(BID_B));
}
__device__ __forceinline__ void turn4(uint32_t (&w)[4], int tig) {
  const bool b0 = (tig & 1) != 0;
  uint32_t p0 = __shfl_xor_sync(~0u, b0 ? w[0] : w[1], 1);
  uint32_t p2 = __shfl_xor_sync(~0u, b0 ? w[2] : w[3], 1);
  uint32_t t0 = b0 ? p0 : w[0], t1 = b0 ? w[1] : p0;
  uint32_t t2 = b0 ? p2 : w[2], t3 = b0 ? w[3] : p2;
  const bool b1 = (tig & 2) != 0;
  uint32_t q0 = __shfl_xor_sync(~0u, b1 ? t0 : t2, 2);
  uint32_t q1 = __shfl_xor_sync(~0u, b1 ? t1 : t3, 2);
  w[0] = b1 ? q0 : t0; w[1] = b1 ? q1 : t1;
  w[2] = b1 ? t2 : q0; w[3] = b1 ? t3 : q1;
}
#endif
#endif

// ============================================================================
// 1. ACTIVATION QUANTIZERS (KITE-safe bitwise non-finite check BEFORE FMNMX)
// ============================================================================
static __global__ void __launch_bounds__(256)
quantF16BaseK(const half* src, uint8_t* q8, uint32_t* sf, int rows, int rows_pad, int K, unsigned* ovf) {
#if MX8DF2_DEV
  const int nk128 = K >> 7;
  const int w = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
  const int lane = (int)(threadIdx.x & 31);
  if (w >= rows_pad * nk128) return;
  const int r = w / nk128, kb = w - r * nk128;
  if (r >= rows) {
    if (lane == 0) sf[(size_t)kb * rows_pad + r] = 0x7F7F7F7Fu;
    return;
  }
  const uint2 h4 = *reinterpret_cast<const uint2*>(src + (size_t)r * K + kb * 128 + lane * 4);
  const bool bad = (__vcmpeq2(h4.x & 0x7C007C00u, 0x7C007C00u) != 0) ||
                   (__vcmpeq2(h4.y & 0x7C007C00u, 0x7C007C00u) != 0);
  if (__any_sync(~0u, bad) && lane == 0 && ovf) atomicExch(ovf, 1u);
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h4.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h4.y));
  float m = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
  m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
  m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
  m = fmaxf(m, __shfl_xor_sync(~0u, m, 4));
  const uint32_t code = ue8m0Of(m);
  const float inv = ue8m0Inv(code);
  const uint32_t q = e4x4(f0.x * inv, f0.y * inv, f1.x * inv, f1.y * inv);
  *reinterpret_cast<uint32_t*>(q8 + (size_t)r * K + kb * 128 + lane * 4) = q;
  const uint32_t c0 = __shfl_sync(~0u, code, 0), c1 = __shfl_sync(~0u, code, 8);
  const uint32_t c2 = __shfl_sync(~0u, code, 16), c3 = __shfl_sync(~0u, code, 24);
  if (lane == 0) sf[(size_t)kb * rows_pad + r] = c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
#else
  (void)src; (void)q8; (void)sf; (void)rows; (void)rows_pad; (void)K; (void)ovf;
#endif
}

// Vectorized 128-bit load / 64-bit store quantizer for K % 256 == 0 (768, 1536):
// 4 lanes = 32 elements (2 shuffles), 1 warp = 256 elements = 2 kb scale words.
static __global__ void __launch_bounds__(256)
quantF16VecK(const half* src, uint8_t* q8, uint32_t* sf, int rows, int rows_pad, int K, unsigned* ovf) {
#if MX8DF2_DEV
  const int nk256 = K >> 8;
  const int w = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
  const int lane = (int)(threadIdx.x & 31);
  if (w >= rows_pad * nk256) return;
  const int r = w / nk256, kb2 = w - r * nk256;
  const int kbBase = kb2 << 1;
  if (r >= rows) {
    if (lane < 2) sf[(size_t)(kbBase + lane) * rows_pad + r] = 0x7F7F7F7Fu;
    return;
  }
  const uint4 h8 = *reinterpret_cast<const uint4*>(src + (size_t)r * K + kb2 * 256 + lane * 8);
  const bool bad = (__vcmpeq2(h8.x & 0x7C007C00u, 0x7C007C00u) != 0) ||
                   (__vcmpeq2(h8.y & 0x7C007C00u, 0x7C007C00u) != 0) ||
                   (__vcmpeq2(h8.z & 0x7C007C00u, 0x7C007C00u) != 0) ||
                   (__vcmpeq2(h8.w & 0x7C007C00u, 0x7C007C00u) != 0);
  if (__any_sync(~0u, bad) && lane == 0 && ovf) atomicExch(ovf, 1u);
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h8.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h8.y));
  const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h8.z));
  const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&h8.w));
  float m = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                  fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
  m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
  m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
  const uint32_t code = ue8m0Of(m);
  const float inv = ue8m0Inv(code);
  const uint2 q = make_uint2(e4x4(f0.x * inv, f0.y * inv, f1.x * inv, f1.y * inv),
                             e4x4(f2.x * inv, f2.y * inv, f3.x * inv, f3.y * inv));
  *reinterpret_cast<uint2*>(q8 + (size_t)r * K + kb2 * 256 + lane * 8) = q;
  const int baseLane = lane & 16;
  const uint32_t c0 = __shfl_sync(~0u, code, baseLane);
  const uint32_t c1 = __shfl_sync(~0u, code, baseLane + 4);
  const uint32_t c2 = __shfl_sync(~0u, code, baseLane + 8);
  const uint32_t c3 = __shfl_sync(~0u, code, baseLane + 12);
  if ((lane & 15) == 0) {
    sf[(size_t)(kbBase + (lane >> 4)) * rows_pad + r] = c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
  }
#else
  (void)src; (void)q8; (void)sf; (void)rows; (void)rows_pad; (void)K; (void)ovf;
#endif
}

// ============================================================================
// 2. ONE-TIME KITE-SAFE WEIGHT PACKERS (pre-FMNMX bitwise check + 0x7F/0xFF NaN)
// ============================================================================
static __global__ void __launch_bounds__(256)
quantWeightKM2K(const half* wInOut, uint8_t* w8, uint32_t* sfW,
                int inK, int outN, int Np, int ldw, int colOff, unsigned* ovf) {
#if MX8DF2_DEV
  const int nk128 = inK >> 7;
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= Np * nk128) return;
  const int n = idx / nk128, kb = idx - n * nk128;
  if (n >= outN) {
    sfW[(size_t)kb * Np + n] = 0x7F7F7F7Fu;
    return;
  }
  uint32_t word = 0u;
  bool bad = false;
  for (int sub = 0; sub < 4; ++sub) {
    const int k0 = kb * 128 + sub * 32;
    float am = 0.f;
    bool subBad = false;
    for (int i = 0; i < 32; ++i) {
      const half h = wInOut[(size_t)(k0 + i) * ldw + colOff + n];
      unsigned short hu;
      memcpy(&hu, &h, 2);
      if ((hu & 0x7C00u) == 0x7C00u) subBad = true;
      am = fmaxf(am, fabsf(__half2float(h)));
    }
    bad |= subBad;
    const uint32_t code = subBad ? 0xFFu : ue8m0Of(am);
    const float inv = subBad ? 0.f : ue8m0Inv(code);
    for (int i = 0; i < 32; ++i) {
      const half h = wInOut[(size_t)(k0 + i) * ldw + colOff + n];
      unsigned short hu;
      memcpy(&hu, &h, 2);
      w8[(size_t)n * inK + k0 + i] = ((hu & 0x7C00u) == 0x7C00u)
          ? 0x7Fu
          : (uint8_t)__nv_cvt_float_to_fp8(__half2float(h) * inv, __NV_SATFINITE, __NV_E4M3);
    }
    word |= code << (8 * sub);
  }
  if (bad && ovf) atomicExch(ovf, 1u);
  sfW[(size_t)kb * Np + n] = word;
#else
  (void)wInOut; (void)w8; (void)sfW; (void)inK; (void)outN; (void)Np; (void)ldw; (void)colOff; (void)ovf;
#endif
}

static __global__ void __launch_bounds__(256)
quantUpSwiglu2WK(const half* w1, uint8_t* w8, uint32_t* sfW, int inK, int I, int Np, unsigned* ovf) {
#if MX8DF2_DEV
  const int outN = 2 * I;
  const int nk128 = inK >> 7;
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= Np * nk128) return;
  const int n = idx / nk128, kb = idx - n * nk128;
  if (n >= outN) {
    sfW[(size_t)kb * Np + n] = 0x7F7F7F7Fu;
    return;
  }
  const int ob = n >> 6, isB = (n >> 5) & 1, r32 = n & 31;
  const int srcCol = isB * I + ob * 32 + r32;
  uint32_t word = 0u;
  bool bad = false;
  for (int sub = 0; sub < 4; ++sub) {
    const int k0 = kb * 128 + sub * 32;
    float am = 0.f;
    bool subBad = false;
    for (int i = 0; i < 32; ++i) {
      const half h = w1[(size_t)(k0 + i) * outN + srcCol];
      unsigned short hu;
      memcpy(&hu, &h, 2);
      if ((hu & 0x7C00u) == 0x7C00u) subBad = true;
      am = fmaxf(am, fabsf(__half2float(h)));
    }
    bad |= subBad;
    const uint32_t code = subBad ? 0xFFu : ue8m0Of(am);
    const float inv = subBad ? 0.f : ue8m0Inv(code);
    for (int i = 0; i < 32; ++i) {
      const half h = w1[(size_t)(k0 + i) * outN + srcCol];
      unsigned short hu;
      memcpy(&hu, &h, 2);
      w8[(size_t)n * inK + k0 + i] = ((hu & 0x7C00u) == 0x7C00u)
          ? 0x7Fu
          : (uint8_t)__nv_cvt_float_to_fp8(__half2float(h) * inv, __NV_SATFINITE, __NV_E4M3);
    }
    word |= code << (8 * sub);
  }
  if (bad && ovf) atomicExch(ovf, 1u);
  sfW[(size_t)kb * Np + n] = word;
#else
  (void)w1; (void)w8; (void)sfW; (void)inK; (void)I; (void)Np; (void)ovf;
#endif
}

// ============================================================================
// 3. MULTI-CTA <= 49.7 KB MXFP8 GEMM (128x128 ST3 & 64x128 ST3, kt+=2 unrolled)
// ============================================================================
template <int BM, int BN, int BK, int ST>
__host__ __device__ constexpr size_t gemmSmem() {
  return (size_t)(8 * BK) + (size_t)ST * (BM + BN) * BK + 2 * ST * 8;
}

template <int BM, int BN, int WM_W, int WN_W, int ST, int MINB, int GRP>
static __global__ void __launch_bounds__(WM_W * WN_W * 32, MINB)
mx8DiffGemm2K(const __grid_constant__ CUtensorMap tmA, const __grid_constant__ CUtensorMap tmB,
              const uint32_t* sfA, const uint32_t* sfB,
              half* Y, int M, int N, int K, int Mp, int Np, int ldy, float alpha, unsigned* ovf) {
#if MX8DF2_DEV
  constexpr int BK = 64, NW = WM_W * WN_W, WM = BM / WM_W, WN = BN / WN_W, MT = WM / 16, NT = WN / 8;
  constexpr int A_BYTES = BM * BK, B_BYTES = BN * BK, STG = A_BYTES + B_BYTES;
  constexpr int PITCH = WN * 2 + 16;
  constexpr uint32_t ALIGN = 512u;
  static_assert(NT % 2 == 0 && WM % 16 == 0 && NW * WM * PITCH <= ST * STG, "tile/epilogue layout");
  static_assert(gemmSmem<BM, BN, BK, ST>() <= 50176u, "2-CTA sm_120/121 SMEM budget");
  extern __shared__ __align__(1024) uint8_t smraw[];
  const uint32_t s0 = su(smraw);
  const uint32_t pad = (ALIGN - (s0 & (ALIGN - 1u))) & (ALIGN - 1u);
  const uint32_t sbase = s0 + pad;
  uint8_t* sg = smraw + pad;
  const uint32_t bars = sbase + (uint32_t)(ST * STG);
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2;
  const int wm = warp / WN_W, wn = warp % WN_W;
  const int gridM = (M + BM - 1) / BM, gridN = (N + BN - 1) / BN;
  const int lin = (int)blockIdx.x;
  const int grpTiles = GRP * gridN;
  const int grpId = lin / grpTiles, grpRem = lin - grpId * grpTiles;
  const int mStart = grpId * GRP, mSpan = min(GRP, gridM - mStart);
  const int bm = mStart + (grpRem % mSpan), bn = grpRem / mSpan;
  const int m0 = bm * BM, n0 = bn * BN;
  const int nk = K >> 6, nk128 = K >> 7;
  if (tid == 0) {
    for (int s = 0; s < ST; ++s) { mb_init(bars + 8 * s, 1); mb_init(bars + 8 * (ST + s), NW); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  auto issue = [&](int kt) {
    const int s = kt % ST;
    const uint32_t st = sbase + (uint32_t)(s * STG), fb = bars + (uint32_t)(8 * s);
    mb_expect(fb, STG);
    tma2(st, &tmA, fb, kt << 6, m0);
    tma2(st + A_BYTES, &tmB, fb, kt << 6, n0);
  };
  if (tid == 0) {
#pragma unroll
    for (int kt = 0; kt < ST; ++kt) if (kt < nk) issue(kt);
  }
  uint32_t sA[MT], sB[NT], sA_next[MT], sB_next[NT];
  const int rA_base = m0 + wm * WM + g + ((lane & 1) << 3);
  const int rB_base = n0 + wn * WN + g;
  auto loadSF = [&](int kb, uint32_t* dstA, uint32_t* dstB) {
    // With BM=96 even the first row of the last warp tile can exceed Mp.
    // Clamp the row before forming the pointer, as in mx8diff12_tu.cu.
    const uint32_t* pA = sfA + (size_t)kb * Mp;
    const uint32_t* pB = sfB + (size_t)kb * Np + rB_base;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int row = rA_base + mt * 16;
      dstA[mt] = __ldg(pA + (128 % BM ? min(row, Mp - 1) : row));
    }
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) dstB[nt] = __ldg(pB + nt * 8);
  };
  loadSF(0, sA, sB);
  if (1 < nk128) loadSF(1, sA_next, sB_next);

  float af[MT][NT][4];
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < NT; ++j) af[i][j][0] = af[i][j][1] = af[i][j][2] = af[i][j][3] = 0.f;

  auto offA = [&](int mt, int kk) -> uint32_t {
    const int row = wm * WM + mt * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ch = kk * 2 + (lane >> 4);
    return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
  };
  auto offB = [&](int np, int kk) -> uint32_t {
    const int row = wn * WN + np * 8 + (lane >> 4) * 8 + (lane & 7);
    const int ch = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
  };

  auto step64 = [&](int kt, auto bid0Tag, auto bid1Tag) {
    constexpr int B0 = decltype(bid0Tag)::value;
    constexpr int B1 = decltype(bid1Tag)::value;
    const int s = kt % ST;
    if (tid == 0 && kt >= 1 && kt - 1 + ST < nk) {
      const int prev = kt - 1;
      mb_wait(bars + 8 * (ST + prev % ST), (uint32_t)((prev / ST) & 1));
      issue(prev + ST);
    }
    __syncwarp();
    mb_wait(bars + 8 * s, (uint32_t)((kt / ST) & 1));
    const uint32_t aT = sbase + (uint32_t)(s * STG), bT = aT + A_BYTES;
    uint32_t a0[MT][4], b0[NT][2], a1[MT][4], b1[NT][2];
#pragma unroll
    for (int np = 0; np < NT; np += 2) {
      uint32_t r[4]; ldsm4(r, bT + offB(np, 0));
      b0[np][0] = r[0]; b0[np][1] = r[1]; b0[np + 1][0] = r[2]; b0[np + 1][1] = r[3];
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) ldsm4(a0[mt], aT + offA(mt, 0));
#pragma unroll
    for (int np = 0; np < NT; np += 2) {
      uint32_t r[4]; ldsm4(r, bT + offB(np, 1));
      b1[np][0] = r[0]; b1[np][1] = r[1]; b1[np + 1][0] = r[2]; b1[np + 1][1] = r[3];
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) ldsm4(a1[mt], aT + offA(mt, 1));
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) mx8<B0>(af[mt][nt], a0[mt], b0[nt][0], b0[nt][1], sA[mt], sB[nt]);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) mx8<B1>(af[mt][nt], a1[mt], b1[nt][0], b1[nt][1], sA[mt], sB[nt]);
    fence_async_smem();
    __syncwarp();
    if (lane == 0) mb_arrive(bars + 8 * (ST + s));
  };

  for (int kb = 0; kb < nk128; ++kb) {
    const int kt = kb << 1;
    step64(kt, std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});
    step64(kt + 1, std::integral_constant<int, 2>{}, std::integral_constant<int, 3>{});
    if (kb + 1 < nk128) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) sA[mt] = sA_next[mt];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) sB[nt] = sB_next[nt];
      if (kb + 2 < nk128) loadSF(kb + 2, sA_next, sB_next);
    }
  }

  uint32_t pk[MT][NT][2];
  bool bad = false;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int r0 = m0 + wm * WM + mt * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int c0 = n0 + wn * WN + nt * 8;
      const bool ok0 = (r0 < M && c0 < N), ok1 = (r1 < M && c0 < N);
      const float x0 = af[mt][nt][0] * alpha, y0 = af[mt][nt][1] * alpha;
      const float x1 = af[mt][nt][2] * alpha, y1 = af[mt][nt][3] * alpha;
      const __half2 h0 = __floats2half2_rn(x0, y0), h1 = __floats2half2_rn(x1, y1);
      uint32_t u0, u1; memcpy(&u0, &h0, 4); memcpy(&u1, &h1, 4);
      if (ok0) bad |= ((u0 & 0x7C00u) == 0x7C00u) || ((u0 & 0x7C000000u) == 0x7C000000u);
      if (ok1) bad |= ((u1 & 0x7C00u) == 0x7C00u) || ((u1 & 0x7C000000u) == 0x7C000000u);
      pk[mt][nt][0] = u0; pk[mt][nt][1] = u1;
    }
  }
  if (__any_sync(~0u, bad) && lane == 0 && ovf) atomicExch(ovf, 1u);
  __syncthreads();
  const uint32_t sw = sbase + (uint32_t)(warp * WM * PITCH);
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int np = 0; np < NT; np += 2) {
      const int mi = lane >> 3, row = mt * 16 + (mi & 1) * 8 + (lane & 7), cb = (np * 8 + (mi >> 1) * 8) * 2;
      stsm4(sw + (uint32_t)(row * PITCH + cb), pk[mt][np][0], pk[mt][np][1], pk[mt][np + 1][0], pk[mt][np + 1][1]);
    }
  __syncwarp();
  constexpr int CPR = WN / 8;
  for (int i = lane; i < WM * CPR; i += 32) {
    const int r = i / CPR, c = i % CPR, m = m0 + wm * WM + r, n = n0 + wn * WN + c * 8;
    if (m < M && n < N) {
      const uint4 v = *reinterpret_cast<const uint4*>(sg + warp * WM * PITCH + r * PITCH + c * 16);
      *reinterpret_cast<uint4*>(Y + (size_t)m * ldy + n) = v;
    }
  }
#else
  (void)tmA; (void)tmB; (void)sfA; (void)sfB; (void)Y; (void)M; (void)N; (void)K; (void)Mp; (void)Np; (void)ldy; (void)alpha; (void)ovf;
#endif
}

// ============================================================================
// 4. MULTI-CTA 49.7 KB FUSED 2-WAY Up+SwiGLU+MXFP8-Quant (U2_128x128_ST3)
// ============================================================================
template <int GRP>
static __global__ void __launch_bounds__(128, 2)
mx8UpSwiglu2K(const __grid_constant__ CUtensorMap tmA, const __grid_constant__ CUtensorMap tmB,
              const uint32_t* sfA, const uint32_t* sfB,
              uint8_t* G8, uint32_t* sfG,
              int M, int I, int K, int Mp, int Np, unsigned* ovf) {
#if MX8DF2_DEV
  constexpr int BM = 128, BN = 128, BK = 64, ST = 3, NW = 4, WM = 64, WN = 64, MT = 4, NT = 8;
  constexpr int A_BYTES = BM * BK, B_BYTES = BN * BK, STG = A_BYTES + B_BYTES;
  constexpr int EPITCH = 48;
  constexpr uint32_t ALIGN = 512u;
  static_assert(gemmSmem<BM, BN, BK, ST>() <= 50176u, "2-CTA sm_120/121 SMEM budget");
  static_assert(NW * WM * EPITCH + BM * 2 <= ST * STG, "epilogue fits in SMEM");
  extern __shared__ __align__(1024) uint8_t smraw[];
  const uint32_t s0 = su(smraw);
  const uint32_t pad = (ALIGN - (s0 & (ALIGN - 1u))) & (ALIGN - 1u);
  const uint32_t sbase = s0 + pad;
  uint8_t* sg = smraw + pad;
  const uint32_t bars = sbase + (uint32_t)(ST * STG);
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;
  const int gridM = Mp / BM, gridN = I / 64;
  const int lin = (int)blockIdx.x;
  const int grpTiles = GRP * gridN;
  const int grpId = lin / grpTiles, grpRem = lin - grpId * grpTiles;
  const int mStart = grpId * GRP, mSpan = min(GRP, gridM - mStart);
  const int bm = mStart + (grpRem % mSpan), bn = grpRem / mSpan;
  const int m0 = bm * BM, n0 = bn * BN;
  const int nk = K >> 6, nk128 = K >> 7;
  if (tid == 0) {
    for (int s = 0; s < ST; ++s) { mb_init(bars + 8 * s, 1); mb_init(bars + 8 * (ST + s), NW); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  auto issue = [&](int kt) {
    const int s = kt % ST;
    const uint32_t st = sbase + (uint32_t)(s * STG), fb = bars + (uint32_t)(8 * s);
    mb_expect(fb, STG);
    tma2(st, &tmA, fb, kt << 6, m0);
    tma2(st + A_BYTES, &tmB, fb, kt << 6, n0);
  };
  if (tid == 0) {
#pragma unroll
    for (int kt = 0; kt < ST; ++kt) if (kt < nk) issue(kt);
  }
  uint32_t sA[MT], sB[NT], sA_next[MT], sB_next[NT];
  const int rA_base = m0 + wm * WM + g + ((lane & 1) << 3);
  const int rB_base = n0 + wn * WN + g;
  auto loadSF = [&](int kb, uint32_t* dstA, uint32_t* dstB) {
    const uint32_t* pA = sfA + (size_t)kb * Mp + rA_base;
    const uint32_t* pB = sfB + (size_t)kb * Np + rB_base;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) dstA[mt] = __ldg(pA + mt * 16);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) dstB[nt] = __ldg(pB + nt * 8);
  };
  loadSF(0, sA, sB);
  if (1 < nk128) loadSF(1, sA_next, sB_next);

  float af[MT][NT][4];
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < NT; ++j) af[i][j][0] = af[i][j][1] = af[i][j][2] = af[i][j][3] = 0.f;

  auto offA = [&](int mt, int kk) -> uint32_t {
    const int row = wm * WM + mt * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ch = kk * 2 + (lane >> 4);
    return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
  };
  auto offB = [&](int np, int kk) -> uint32_t {
    const int row = wn * WN + np * 8 + (lane >> 4) * 8 + (lane & 7);
    const int ch = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
  };

  auto step64 = [&](int kt, auto bid0Tag, auto bid1Tag) {
    constexpr int B0 = decltype(bid0Tag)::value;
    constexpr int B1 = decltype(bid1Tag)::value;
    const int s = kt % ST;
    if (tid == 0 && kt >= 1 && kt - 1 + ST < nk) {
      const int prev = kt - 1;
      mb_wait(bars + 8 * (ST + prev % ST), (uint32_t)((prev / ST) & 1));
      issue(prev + ST);
    }
    __syncwarp();
    mb_wait(bars + 8 * s, (uint32_t)((kt / ST) & 1));
    const uint32_t aT = sbase + (uint32_t)(s * STG), bT = aT + A_BYTES;
    uint32_t a0[MT][4], b0[NT][2], a1[MT][4], b1[NT][2];
#pragma unroll
    for (int np = 0; np < NT; np += 2) {
      uint32_t r[4]; ldsm4(r, bT + offB(np, 0));
      b0[np][0] = r[0]; b0[np][1] = r[1]; b0[np + 1][0] = r[2]; b0[np + 1][1] = r[3];
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) ldsm4(a0[mt], aT + offA(mt, 0));
#pragma unroll
    for (int np = 0; np < NT; np += 2) {
      uint32_t r[4]; ldsm4(r, bT + offB(np, 1));
      b1[np][0] = r[0]; b1[np][1] = r[1]; b1[np + 1][0] = r[2]; b1[np + 1][1] = r[3];
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) ldsm4(a1[mt], aT + offA(mt, 1));
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) mx8<B0>(af[mt][nt], a0[mt], b0[nt][0], b0[nt][1], sA[mt], sB[nt]);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) mx8<B1>(af[mt][nt], a1[mt], b1[nt][0], b1[nt][1], sA[mt], sB[nt]);
    fence_async_smem();
    __syncwarp();
    if (lane == 0) mb_arrive(bars + 8 * (ST + s));
  };

  for (int kb = 0; kb < nk128; ++kb) {
    const int kt = kb << 1;
    step64(kt, std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});
    step64(kt + 1, std::integral_constant<int, 2>{}, std::integral_constant<int, 3>{});
    if (kb + 1 < nk128) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) sA[mt] = sA_next[mt];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) sB[nt] = sB_next[nt];
      if (kb + 2 < nk128) loadSF(kb + 2, sA_next, sB_next);
    }
  }

  __syncthreads();
  uint8_t* ew = sg + warp * WM * EPITCH;
  uint8_t* sScale = sg + NW * WM * EPITCH;
  const int colBase0 = ((t & 1) << 3) | ((t & 2) << 1);
  bool bad = false;

#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    float mlo = 0.f, mhi = 0.f;
    bool nfLo = false, nfHi = false;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float v0 = siluT(af[mt][k][0]) * af[mt][k + 4][0];
      const float v1 = siluT(af[mt][k][1]) * af[mt][k + 4][1];
      const float v2 = siluT(af[mt][k][2]) * af[mt][k + 4][2];
      const float v3 = siluT(af[mt][k][3]) * af[mt][k + 4][3];
      af[mt][k][0] = v0; af[mt][k][1] = v1; af[mt][k][2] = v2; af[mt][k][3] = v3;
      nfLo |= !(isFiniteBit(v0) && isFiniteBit(v1));
      nfHi |= !(isFiniteBit(v2) && isFiniteBit(v3));
      mlo = fmaxf(mlo, fmaxf(fabsf(v0), fabsf(v1)));
      mhi = fmaxf(mhi, fmaxf(fabsf(v2), fabsf(v3)));
    }
    const int rl0 = mt * 16 + g, rl1 = rl0 + 8;
    const int gr0 = m0 + wm * WM + rl0, gr1 = m0 + wm * WM + rl1;
    if (gr0 < M) bad |= nfLo;
    if (gr1 < M) bad |= nfHi;
    mlo = fmaxf(mlo, __shfl_xor_sync(~0u, mlo, 1));
    mlo = fmaxf(mlo, __shfl_xor_sync(~0u, mlo, 2));
    mhi = fmaxf(mhi, __shfl_xor_sync(~0u, mhi, 1));
    mhi = fmaxf(mhi, __shfl_xor_sync(~0u, mhi, 2));
    const uint32_t clo = (gr0 < M) ? ue8m0Of(mlo) : 127u;
    const uint32_t chi = (gr1 < M) ? ue8m0Of(mhi) : 127u;
    const float ilo = ue8m0Inv(clo), ihi = ue8m0Inv(chi);
    if (t == 0) {
      sScale[(wm * WM + rl0) * 2 + wn] = (uint8_t)clo;
      sScale[(wm * WM + rl1) * 2 + wn] = (uint8_t)chi;
    }
    auto storeRow = [&](int rl, int sub, float inv) {
      const uint32_t q0 = e4x2(af[mt][0][sub] * inv, af[mt][0][sub + 1] * inv);
      const uint32_t q1 = e4x2(af[mt][1][sub] * inv, af[mt][1][sub + 1] * inv);
      const uint32_t q2 = e4x2(af[mt][2][sub] * inv, af[mt][2][sub + 1] * inv);
      const uint32_t q3 = e4x2(af[mt][3][sub] * inv, af[mt][3][sub + 1] * inv);
      const uint32_t p01 = __shfl_xor_sync(~0u, (t & 1) ? q0 : q1, 1);
      const uint32_t p23 = __shfl_xor_sync(~0u, (t & 1) ? q2 : q3, 1);
      const uint32_t w0 = (t & 1) ? (p01 | (q1 << 16)) : (q0 | (p01 << 16));
      const uint32_t w1 = (t & 1) ? (p23 | (q3 << 16)) : (q2 | (p23 << 16));
      *reinterpret_cast<uint32_t*>(ew + rl * EPITCH + colBase0)      = w0;
      *reinterpret_cast<uint32_t*>(ew + rl * EPITCH + colBase0 + 16) = w1;
    };
    storeRow(rl0, 0, ilo);
    storeRow(rl1, 2, ihi);
  }
  if (__any_sync(~0u, bad) && lane == 0 && ovf) atomicExch(ovf, 1u);
  __syncwarp();
  const int outCol0 = bn * 64 + wn * 32;
  for (int i = lane; i < WM * 2; i += 32) {
    const int r = i >> 1, c16 = i & 1;
    const int m = m0 + wm * WM + r;
    if (m < M) {
      const uint4 v = *reinterpret_cast<const uint4*>(ew + r * EPITCH + c16 * 16);
      *reinterpret_cast<uint4*>(G8 + (size_t)m * I + outCol0 + c16 * 16) = v;
    }
  }
  __syncthreads();
  uint16_t* sfG16 = reinterpret_cast<uint16_t*>(sfG + (size_t)(bn >> 1) * Mp);
  for (int r = tid; r < BM; r += NW * 32) {
    const uint16_t pair = (uint16_t)sScale[r * 2] | ((uint16_t)sScale[r * 2 + 1] << 8);
    sfG16[(size_t)(m0 + r) * 2 + (bn & 1)] = pair;
  }
#else
  (void)tmA; (void)tmB; (void)sfA; (void)sfB; (void)G8; (void)sfG; (void)M; (void)I; (void)K; (void)Mp; (void)Np; (void)ovf;
#endif
}

// ============================================================================
// 5. HOST LAUNCH ENTRY POINTS
// ============================================================================
static constexpr size_t SM_128x128 = gemmSmem<128, 128, 64, 3>();  // 49,712 B (2 CTAs/SM)
static constexpr size_t SM_64x128  = gemmSmem<64, 128, 64, 3>();   // 37,424 B (2 CTAs/SM)
static_assert(SM_128x128 <= 50176u && SM_64x128 <= 50176u, "2-CTA sm_120/121 SMEM budget");

#if LF_MX8DF2_UP160_SM12
// Multi-CTA BM-parameterized Fused 2-way Up+SwiGLU+MXFP8-Quant for sms >= 170 wave-tail elimination.
// 0-ULP bit-exact to mx8UpSwiglu2K<4>, zero weight-packing changes, 0 B stack/spills.
template <int BM, int ST, int GRP>
static __global__ void __launch_bounds__(128, (BM <= 96 && ST <= 2) ? 3 : 2)
mx8UpSwiglu2BMK(const __grid_constant__ CUtensorMap tmA, const __grid_constant__ CUtensorMap tmB,
                const uint32_t* sfA, const uint32_t* sfB,
                uint8_t* G8, uint32_t* sfG,
                int M, int I, int K, int Mp, int Np, unsigned* ovf) {
#if MX8DF2_DEV
  constexpr int BN = 128, BK = 64, NW = 4, WM = BM / 2, WN = 64, MT = WM / 16, NT = 8;
  constexpr int A_BYTES = BM * BK, B_BYTES = BN * BK, STG = A_BYTES + B_BYTES;
  constexpr int EPITCH = 48;
  constexpr uint32_t ALIGN = 512u;
  static_assert(BM % 32 == 0, "BM must be multiple of 32");
  static_assert(gemmSmem<BM, BN, BK, ST>() <= 50176u, "2-CTA sm_120/121 SMEM budget");
  static_assert(NW * WM * EPITCH + BM * 2 <= ST * STG, "epilogue fits in SMEM");
  extern __shared__ __align__(1024) uint8_t smraw[];
  const uint32_t s0 = su(smraw);
  const uint32_t pad = (ALIGN - (s0 & (ALIGN - 1u))) & (ALIGN - 1u);
  const uint32_t sbase = s0 + pad;
  uint8_t* sg = smraw + pad;
  const uint32_t bars = sbase + (uint32_t)(ST * STG);
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;
  const int gridM = mx8upgrid::rows<2, BM>(M, Mp), gridN = I / 64;
  const int lin = (int)blockIdx.x;
  const int grpTiles = GRP * gridN;
  const int grpId = lin / grpTiles, grpRem = lin - grpId * grpTiles;
  const int mStart = grpId * GRP, mSpan = min(GRP, gridM - mStart);
  const int bm = mStart + (grpRem % mSpan), bn = grpRem / mSpan;
  const int m0 = bm * BM, n0 = bn * BN;
  const int nk = K >> 6, nk128 = K >> 7;
  if (tid == 0) {
    for (int s = 0; s < ST; ++s) { mb_init(bars + 8 * s, 1); mb_init(bars + 8 * (ST + s), NW); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  auto issue = [&](int kt) {
    const int s = kt % ST;
    const uint32_t st = sbase + (uint32_t)(s * STG), fb = bars + (uint32_t)(8 * s);
    mb_expect(fb, STG);
    tma2(st, &tmA, fb, kt << 6, m0);
    tma2(st + A_BYTES, &tmB, fb, kt << 6, n0);
  };
  if (tid == 0) {
#pragma unroll
    for (int kt = 0; kt < ST; ++kt) if (kt < nk) issue(kt);
  }
  uint32_t sA[MT], sB[NT];
  const int rA_base = m0 + wm * WM + g + ((lane & 1) << 3);
  const int rB_base = n0 + wn * WN + g;
  auto loadSF = [&](int kb) {
    const uint32_t* pA = sfA + (size_t)kb * Mp;
    const uint32_t* pB = sfB + (size_t)kb * Np + rB_base;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int ra = rA_base + mt * 16;
      sA[mt] = (ra < Mp) ? __ldg(pA + ra) : 0x7F7F7F7Fu;
    }
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) sB[nt] = __ldg(pB + nt * 8);
  };

  float af[MT][NT][4];
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < NT; ++j) af[i][j][0] = af[i][j][1] = af[i][j][2] = af[i][j][3] = 0.f;

  auto offA = [&](int mt, int kk) -> uint32_t {
    const int row = wm * WM + mt * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ch = kk * 2 + (lane >> 4);
    return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
  };
  auto offB = [&](int np, int kk) -> uint32_t {
    const int row = wn * WN + np * 8 + (lane >> 4) * 8 + (lane & 7);
    const int ch = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
  };

  auto step64 = [&](int kt, auto bid0Tag, auto bid1Tag) {
    constexpr int B0 = decltype(bid0Tag)::value;
    constexpr int B1 = decltype(bid1Tag)::value;
    const int s = kt % ST;
    if (tid == 0 && kt >= 1 && kt - 1 + ST < nk) {
      const int prev = kt - 1;
      mb_wait(bars + 8 * (ST + prev % ST), (uint32_t)((prev / ST) & 1));
      issue(prev + ST);
    }
    __syncwarp();
    mb_wait(bars + 8 * s, (uint32_t)((kt / ST) & 1));
    const uint32_t aT = sbase + (uint32_t)(s * STG), bT = aT + A_BYTES;
    uint32_t b0[NT][2];
#pragma unroll
    for (int np = 0; np < NT; np += 2) {
      uint32_t r[4]; ldsm4(r, bT + offB(np, 0));
      b0[np][0] = r[0]; b0[np][1] = r[1]; b0[np + 1][0] = r[2]; b0[np + 1][1] = r[3];
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      uint32_t a0[4]; ldsm4(a0, aT + offA(mt, 0));
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) mx8<B0>(af[mt][nt], a0, b0[nt][0], b0[nt][1], sA[mt], sB[nt]);
    }
#pragma unroll
    for (int np = 0; np < NT; np += 2) {
      uint32_t r[4]; ldsm4(r, bT + offB(np, 1));
      b0[np][0] = r[0]; b0[np][1] = r[1]; b0[np + 1][0] = r[2]; b0[np + 1][1] = r[3];
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      uint32_t a0[4]; ldsm4(a0, aT + offA(mt, 1));
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) mx8<B1>(af[mt][nt], a0, b0[nt][0], b0[nt][1], sA[mt], sB[nt]);
    }
    fence_async_smem();
    __syncwarp();
    if (lane == 0) mb_arrive(bars + 8 * (ST + s));
  };

  for (int kb = 0; kb < nk128; ++kb) {
    loadSF(kb);
    const int kt = kb << 1;
    step64(kt, std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});
    step64(kt + 1, std::integral_constant<int, 2>{}, std::integral_constant<int, 3>{});
  }

  __syncthreads();
  uint8_t* ew = sg + warp * WM * EPITCH;
  uint8_t* sScale = sg + NW * WM * EPITCH;
  const int colBase0 = ((t & 1) << 3) | ((t & 2) << 1);
  bool bad = false;

#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    float mlo = 0.f, mhi = 0.f;
    bool nfLo = false, nfHi = false;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float v0 = siluT(af[mt][k][0]) * af[mt][k + 4][0];
      const float v1 = siluT(af[mt][k][1]) * af[mt][k + 4][1];
      const float v2 = siluT(af[mt][k][2]) * af[mt][k + 4][2];
      const float v3 = siluT(af[mt][k][3]) * af[mt][k + 4][3];
      af[mt][k][0] = v0; af[mt][k][1] = v1; af[mt][k][2] = v2; af[mt][k][3] = v3;
      nfLo |= !(isFiniteBit(v0) && isFiniteBit(v1));
      nfHi |= !(isFiniteBit(v2) && isFiniteBit(v3));
      mlo = fmaxf(mlo, fmaxf(fabsf(v0), fabsf(v1)));
      mhi = fmaxf(mhi, fmaxf(fabsf(v2), fabsf(v3)));
    }
    const int rl0 = mt * 16 + g, rl1 = rl0 + 8;
    const int gr0 = m0 + wm * WM + rl0, gr1 = m0 + wm * WM + rl1;
    if (gr0 < M) bad |= nfLo;
    if (gr1 < M) bad |= nfHi;
    mlo = fmaxf(mlo, __shfl_xor_sync(~0u, mlo, 1));
    mlo = fmaxf(mlo, __shfl_xor_sync(~0u, mlo, 2));
    mhi = fmaxf(mhi, __shfl_xor_sync(~0u, mhi, 1));
    mhi = fmaxf(mhi, __shfl_xor_sync(~0u, mhi, 2));
    const uint32_t clo = (gr0 < M) ? ue8m0Of(mlo) : 127u;
    const uint32_t chi = (gr1 < M) ? ue8m0Of(mhi) : 127u;
    const float ilo = ue8m0Inv(clo), ihi = ue8m0Inv(chi);
    if (t == 0) {
      sScale[(wm * WM + rl0) * 2 + wn] = (uint8_t)clo;
      sScale[(wm * WM + rl1) * 2 + wn] = (uint8_t)chi;
    }
    auto storeRow = [&](int rl, int sub, float inv) {
      const uint32_t q0 = e4x2(af[mt][0][sub] * inv, af[mt][0][sub + 1] * inv);
      const uint32_t q1 = e4x2(af[mt][1][sub] * inv, af[mt][1][sub + 1] * inv);
      const uint32_t q2 = e4x2(af[mt][2][sub] * inv, af[mt][2][sub + 1] * inv);
      const uint32_t q3 = e4x2(af[mt][3][sub] * inv, af[mt][3][sub + 1] * inv);
      const uint32_t p01 = __shfl_xor_sync(~0u, (t & 1) ? q0 : q1, 1);
      const uint32_t p23 = __shfl_xor_sync(~0u, (t & 1) ? q2 : q3, 1);
      const uint32_t w0 = (t & 1) ? (p01 | (q1 << 16)) : (q0 | (p01 << 16));
      const uint32_t w1 = (t & 1) ? (p23 | (q3 << 16)) : (q2 | (p23 << 16));
      *reinterpret_cast<uint32_t*>(ew + rl * EPITCH + colBase0)      = w0;
      *reinterpret_cast<uint32_t*>(ew + rl * EPITCH + colBase0 + 16) = w1;
    };
    storeRow(rl0, 0, ilo);
    storeRow(rl1, 2, ihi);
  }
  if (__any_sync(~0u, bad) && lane == 0 && ovf) atomicExch(ovf, 1u);
  __syncwarp();
  const int outCol0 = bn * 64 + wn * 32;
  for (int i = lane; i < WM * 2; i += 32) {
    const int r = i >> 1, c16 = i & 1;
    const int m = m0 + wm * WM + r;
    if (m < M) {
      const uint4 v = *reinterpret_cast<const uint4*>(ew + r * EPITCH + c16 * 16);
      *reinterpret_cast<uint4*>(G8 + (size_t)m * I + outCol0 + c16 * 16) = v;
    }
  }
  __syncthreads();
  uint16_t* sfG16 = reinterpret_cast<uint16_t*>(sfG + (size_t)(bn >> 1) * Mp);
  for (int r = tid; r < BM; r += NW * 32) {
    if (m0 + r < Mp) {
      const uint16_t pair = (uint16_t)sScale[r * 2] | ((uint16_t)sScale[r * 2 + 1] << 8);
      sfG16[(size_t)(m0 + r) * 2 + (bn & 1)] = pair;
    }
  }
  mx8upgrid::finish<2, BM>(sfG16, bn, m0, M, Mp);
#else
  (void)tmA; (void)tmB; (void)sfA; (void)sfB; (void)G8; (void)sfG; (void)M; (void)I; (void)K; (void)Mp; (void)Np; (void)ovf;
#endif
}

static constexpr size_t SM_160x128 = gemmSmem<160, 128, 64, 2>();  // 37,408 B (2 CTAs/SM)
static_assert(SM_160x128 <= 50176u, "2-CTA sm_120/121 SMEM budget");
#if LF_MX8DF2_SHORT_SM12
static constexpr size_t SM_96x128_ST2 = gemmSmem<96, 128, 64, 2>();  // 29,216 B (3 CTAs/SM)
static_assert(SM_96x128_ST2 <= 33792u, "3-CTA sm_120/121 SMEM budget");
#endif
#endif

#if LF_MX8DF2_SHORT_SM12
// Multi-CTA BK=128 (SWIZZLE_128B) MXFP8 GEMM for narrow-N / short-M grids (e.g. 80x64 at M<=1000, N=768).
// 0-ULP bit-exact to mx8DiffGemm2K (identical k=0..31,32..63,64..95,96..127 MMA order and FP32 accumulation).
template <int BM, int BN, int WM_W, int WN_W, int ST, int MINB, int GRP>
static __global__ void __launch_bounds__(WM_W * WN_W * 32, MINB)
mx8DiffGemmK128K(const __grid_constant__ CUtensorMap tmA, const __grid_constant__ CUtensorMap tmB,
                 const uint32_t* sfA, const uint32_t* sfB,
                 half* Y, int M, int N, int K, int Mp, int Np, int ldy, float alpha, unsigned* ovf) {
#if MX8DF2_DEV
  constexpr int BK = 128, NW = WM_W * WN_W, WM = BM / WM_W, WN = BN / WN_W, MT = WM / 16, NT = WN / 8;
  constexpr int A_BYTES = BM * BK, B_BYTES = BN * BK, STG = A_BYTES + B_BYTES;
  constexpr int PITCH = WN * 2 + 16;
  constexpr uint32_t ALIGN = 1024u;
  static_assert(NT % 2 == 0 && WM % 16 == 0 && NW * WM * PITCH <= ST * STG, "tile/epilogue layout");
  static_assert(gemmSmem<BM, BN, BK, ST>() <= 50176u, "2-CTA sm_120/121 SMEM budget");
  extern __shared__ __align__(1024) uint8_t smraw[];
  const uint32_t s0 = su(smraw);
  const uint32_t pad = (ALIGN - (s0 & (ALIGN - 1u))) & (ALIGN - 1u);
  const uint32_t sbase = s0 + pad;
  uint8_t* sg = smraw + pad;
  const uint32_t bars = sbase + (uint32_t)(ST * STG);
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2;
  const int wm = warp / WN_W, wn = warp % WN_W;
  const int gridM = (M + BM - 1) / BM, gridN = (N + BN - 1) / BN;
  const int lin = (int)blockIdx.x;
  const int grpTiles = GRP * gridN;
  const int grpId = lin / grpTiles, grpRem = lin - grpId * grpTiles;
  const int mStart = grpId * GRP, mSpan = min(GRP, gridM - mStart);
  const int bm = mStart + (grpRem % mSpan), bn = grpRem / mSpan;
  const int m0 = bm * BM, n0 = bn * BN;
  const int nk128 = K >> 7;
  if (tid == 0) {
    for (int s = 0; s < ST; ++s) { mb_init(bars + 8 * s, 1); mb_init(bars + 8 * (ST + s), NW); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  auto issue = [&](int kb) {
    const int s = kb % ST;
    const uint32_t st = sbase + (uint32_t)(s * STG), fb = bars + (uint32_t)(8 * s);
    mb_expect(fb, STG);
    tma2(st, &tmA, fb, kb << 7, m0);
    tma2(st + A_BYTES, &tmB, fb, kb << 7, n0);
  };
  if (tid == 0) {
#pragma unroll
    for (int kb = 0; kb < ST; ++kb) if (kb < nk128) issue(kb);
  }
  uint32_t sA[MT], sB[NT], sA_next[MT], sB_next[NT];
  const int rA_base = m0 + wm * WM + g + ((lane & 1) << 3);
  const int rB_base = n0 + wn * WN + g;
  auto loadSF = [&](int kb, uint32_t* dstA, uint32_t* dstB) {
    const uint32_t* pA = sfA + (size_t)kb * Mp;
    const uint32_t* pB = sfB + (size_t)kb * Np;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int row = rA_base + mt * 16;
      dstA[mt] = __ldg(pA + min(row, Mp - 1));
    }
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int col = rB_base + nt * 8;
      dstB[nt] = __ldg(pB + min(col, Np - 1));
    }
  };
  loadSF(0, sA, sB);
  if (1 < nk128) loadSF(1, sA_next, sB_next);
  float af[MT][NT][4];
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < NT; ++j) af[i][j][0] = af[i][j][1] = af[i][j][2] = af[i][j][3] = 0.f;
  auto offA = [&](int mt, int kk) -> uint32_t {
    const int row = wm * WM + mt * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ch = kk * 2 + (lane >> 4);
    return (uint32_t)(row * 128 + ((ch ^ (row & 7)) << 4));
  };
  auto offB = [&](int np, int kk) -> uint32_t {
    const int row = wn * WN + np * 8 + (lane >> 4) * 8 + (lane & 7);
    const int ch = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 128 + ((ch ^ (row & 7)) << 4));
  };

  for (int kb = 0; kb < nk128; ++kb) {
    const int s = kb % ST;
    if (tid == 0 && kb >= 1 && kb - 1 + ST < nk128) {
      const int prev = kb - 1;
      mb_wait(bars + 8 * (ST + prev % ST), (uint32_t)((prev / ST) & 1));
      issue(prev + ST);
    }
    __syncwarp();
    mb_wait(bars + 8 * s, (uint32_t)((kb / ST) & 1));
    const uint32_t aT = sbase + (uint32_t)(s * STG), bT = aT + A_BYTES;
    uint32_t aReg[2][MT][4], bReg[2][NT][2];
    auto loadSlice = [&](int kk, int slot) {
#pragma unroll
      for (int np = 0; np < NT; np += 2) {
        uint32_t r[4]; ldsm4(r, bT + offB(np, kk));
        bReg[slot][np][0] = r[0]; bReg[slot][np][1] = r[1]; bReg[slot][np + 1][0] = r[2]; bReg[slot][np + 1][1] = r[3];
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) ldsm4(aReg[slot][mt], aT + offA(mt, kk));
    };
    loadSlice(0, 0);
    loadSlice(1, 1);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) mx8<0>(af[mt][nt], aReg[0][mt], bReg[0][nt][0], bReg[0][nt][1], sA[mt], sB[nt]);
    loadSlice(2, 0);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) mx8<1>(af[mt][nt], aReg[1][mt], bReg[1][nt][0], bReg[1][nt][1], sA[mt], sB[nt]);
    loadSlice(3, 1);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) mx8<2>(af[mt][nt], aReg[0][mt], bReg[0][nt][0], bReg[0][nt][1], sA[mt], sB[nt]);
    fence_async_smem();
    __syncwarp();
    if (lane == 0) mb_arrive(bars + 8 * (ST + s));
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) mx8<3>(af[mt][nt], aReg[1][mt], bReg[1][nt][0], bReg[1][nt][1], sA[mt], sB[nt]);
    if (kb + 1 < nk128) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) sA[mt] = sA_next[mt];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) sB[nt] = sB_next[nt];
      if (kb + 2 < nk128) loadSF(kb + 2, sA_next, sB_next);
    }
  }

  uint32_t pk[MT][NT][2];
  bool bad = false;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int r0 = m0 + wm * WM + mt * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int c0 = n0 + wn * WN + nt * 8;
      const bool ok0 = (r0 < M && c0 < N), ok1 = (r1 < M && c0 < N);
      const float x0 = af[mt][nt][0] * alpha, y0 = af[mt][nt][1] * alpha;
      const float x1 = af[mt][nt][2] * alpha, y1 = af[mt][nt][3] * alpha;
      const __half2 h0 = __floats2half2_rn(x0, y0), h1 = __floats2half2_rn(x1, y1);
      uint32_t u0, u1; memcpy(&u0, &h0, 4); memcpy(&u1, &h1, 4);
      if (ok0) bad |= ((u0 & 0x7C00u) == 0x7C00u) || ((u0 & 0x7C000000u) == 0x7C000000u);
      if (ok1) bad |= ((u1 & 0x7C00u) == 0x7C00u) || ((u1 & 0x7C000000u) == 0x7C000000u);
      pk[mt][nt][0] = u0; pk[mt][nt][1] = u1;
    }
  }
  if (__any_sync(~0u, bad) && lane == 0 && ovf) atomicExch(ovf, 1u);
  __syncthreads();
  const uint32_t sw = sbase + (uint32_t)(warp * WM * PITCH);
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int np = 0; np < NT; np += 2) {
      const int mi = lane >> 3, row = mt * 16 + (mi & 1) * 8 + (lane & 7), cb = (np * 8 + (mi >> 1) * 8) * 2;
      stsm4(sw + (uint32_t)(row * PITCH + cb), pk[mt][np][0], pk[mt][np][1], pk[mt][np + 1][0], pk[mt][np + 1][1]);
    }
  __syncwarp();
  constexpr int CPR = WN / 8;
  for (int i = lane; i < WM * CPR; i += 32) {
    const int r = i / CPR, c = i % CPR, m = m0 + wm * WM + r, n = n0 + wn * WN + c * 8;
    if (m < M && n < N) {
      const uint4 v = *reinterpret_cast<const uint4*>(sg + warp * WM * PITCH + r * PITCH + c * 16);
      *reinterpret_cast<uint4*>(Y + (size_t)m * ldy + n) = v;
    }
  }
#else
  (void)tmA; (void)tmB; (void)sfA; (void)sfB; (void)Y; (void)M; (void)N; (void)K; (void)Mp; (void)Np; (void)ldy; (void)alpha; (void)ovf;
#endif
}

static constexpr size_t SM_64x128_ST2 = gemmSmem<64, 128, 64, 2>();   // 25,120 B (3 CTAs/SM)
static constexpr size_t SM_80x64_K128 = gemmSmem<80, 64, 128, 2>();   // 37,920 B (2 CTAs/SM)
static_assert(SM_64x128_ST2 <= 33792u && SM_80x64_K128 <= 50176u, "2/3-CTA sm_120/121 SMEM budget");
#endif

#if LF_MX8DF2_1P_SM12
template <int BM, int BN, int ST>
__host__ __device__ constexpr size_t gemm1PSmem() {
  return 1024u + (size_t)ST * ((size_t)BM * 128u + (size_t)BN * 64u) + 64u;
}
static constexpr size_t SM_1P_32x192 = gemm1PSmem<32, 192, 2>();  // 33,856 B (2 CTAs/SM)
static constexpr size_t SM_1P_64x192 = gemm1PSmem<64, 192, 2>();  // 42,048 B (2 CTAs/SM)
static_assert(SM_1P_32x192 <= 49712u && SM_1P_64x192 <= 49712u, "2-CTA 1P sm_120/121 SMEM budget");

// Single-pass zero-scratch 2-CTA TMA half->MXFP8 GEMM:
//   tmA (SWIZZLE_128B, half X [M, K], 128 B = 64 halfs/stage), tmB (SWIZZLE_64B, e4m3 W [N, K]).
//   Quantizes half X on-the-fly in registers (overlapping k1 quant with k0 MMAs), zero A-scratch,
//   zero epilogue SMEM (turn4 -> coalesced uint4), 0-ULP bit-exact to quantF16 + mx8DiffGemm2K.
template <int BM, int BN, int WM_W, int WN_W, int ST, int MINB, int GRP>
static __global__ void __launch_bounds__(WM_W * WN_W * 32, MINB)
mx8DiffGemm1PK(const __grid_constant__ CUtensorMap tmA, const __grid_constant__ CUtensorMap tmB,
               const uint32_t* __restrict__ sfB, half* __restrict__ Y,
               int M, int N, int K, int Np, int ldy, float alpha, unsigned* ovf) {
#if MX8DF2_DEV
  constexpr int NW = WM_W * WN_W, WM = BM / WM_W, WN = BN / WN_W, MT = WM / 16, NT = WN / 8;
  constexpr int A_BYTES = BM * 128, B_BYTES = BN * 64, STG = A_BYTES + B_BYTES;
  static_assert(NT % 4 == 0 && WM % 16 == 0, "turn4 epilogue requires NT % 4 == 0");

  extern __shared__ __align__(1024) uint8_t smraw[];
  const uint32_t s0 = su(smraw);
  const uint32_t pad = (1024u - (s0 & 1023u)) & 1023u;
  const uint32_t sbase = s0 + pad;
  const uint8_t* sg = smraw + pad;
  const uint32_t bars = sbase + (uint32_t)(ST * STG);

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp / WN_W, wn = warp % WN_W;

  const int gridM = (M + BM - 1) / BM, gridN = (N + BN - 1) / BN;
  const int lin = (int)blockIdx.x;
  const int grpTiles = GRP * gridN;
  const int grpId = lin / grpTiles, grpRem = lin - grpId * grpTiles;
  const int mStart = grpId * GRP, mSpan = min(GRP, gridM - mStart);
  const int bm = mStart + (grpRem % mSpan), bn = grpRem / mSpan;
  const int m0 = bm * BM, n0 = bn * BN;
  const int nk = K >> 6, nk128 = K >> 7;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) { mb_init(bars + 8 * s, 1); mb_init(bars + 8 * (ST + s), NW); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  auto issue = [&](int kt) {
    const int s = kt % ST;
    const uint32_t st = sbase + (uint32_t)(s * STG), fb = bars + (uint32_t)(8 * s);
    mb_expect(fb, (uint32_t)STG);
    tma2(st, &tmA, fb, kt << 7, m0);
    tma2(st + A_BYTES, &tmB, fb, kt << 6, n0);
  };
  if (tid == 0) {
#pragma unroll
    for (int kt = 0; kt < ST; ++kt) if (kt < nk) issue(kt);
  }

  uint32_t sB[NT], sB_next[NT];
  const int rB_base = n0 + wn * WN + g;
  auto loadSFB = [&](int kb, uint32_t* dstB) {
    const uint32_t* pB = sfB + (size_t)kb * Np;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int col = rB_base + nt * 8;
      dstB[nt] = __ldg(pB + (col < Np ? col : Np - 1));
    }
  };
  loadSFB(0, sB);
  if (1 < nk128) loadSFB(1, sB_next);

  float af[MT][NT][4];
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < NT; ++j) af[i][j][0] = af[i][j][1] = af[i][j][2] = af[i][j][3] = 0.f;

  const int c16_0 = tig >> 1, b8 = (tig & 1) << 3;
  const int sw0_k0 = ((c16_0 ^ g) << 4) + b8;
  const int sw2_k0 = (((c16_0 + 2) ^ g) << 4) + b8;
  const int sw0_k1 = (((c16_0 + 4) ^ g) << 4) + b8;
  const int sw2_k1 = (((c16_0 + 6) ^ g) << 4) + b8;
  const int rowBaseA = wm * WM + g;

  auto offB = [&](int np, int kk) -> uint32_t {
    const int row = wn * WN + np * 8 + (lane >> 4) * 8 + (lane & 7);
    const int ch = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
  };

  uint32_t badInMask = 0u;
  auto quantRegs = [&](const uint2 (&u0)[MT], const uint2 (&u1)[MT], const uint2 (&u2)[MT], const uint2 (&u3)[MT],
                       uint32_t (&aOut)[MT][4], uint32_t (&sAOut)[MT]) {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      badInMask |= __vcmpeq2(u0[mt].x & 0x7C007C00u, 0x7C007C00u) |
                   __vcmpeq2(u0[mt].y & 0x7C007C00u, 0x7C007C00u) |
                   __vcmpeq2(u2[mt].x & 0x7C007C00u, 0x7C007C00u) |
                   __vcmpeq2(u2[mt].y & 0x7C007C00u, 0x7C007C00u) |
                   __vcmpeq2(u1[mt].x & 0x7C007C00u, 0x7C007C00u) |
                   __vcmpeq2(u1[mt].y & 0x7C007C00u, 0x7C007C00u) |
                   __vcmpeq2(u3[mt].x & 0x7C007C00u, 0x7C007C00u) |
                   __vcmpeq2(u3[mt].y & 0x7C007C00u, 0x7C007C00u);
      const float2 f00 = __half22float2(*reinterpret_cast<const __half2*>(&u0[mt].x));
      const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&u0[mt].y));
      const float2 f02 = __half22float2(*reinterpret_cast<const __half2*>(&u2[mt].x));
      const float2 f03 = __half22float2(*reinterpret_cast<const __half2*>(&u2[mt].y));
      float m0_ = fmaxf(fmaxf(fmaxf(fabsf(f00.x), fabsf(f00.y)), fmaxf(fabsf(f01.x), fabsf(f01.y))),
                        fmaxf(fmaxf(fabsf(f02.x), fabsf(f02.y)), fmaxf(fabsf(f03.x), fabsf(f03.y))));
      m0_ = fmaxf(m0_, __shfl_xor_sync(~0u, m0_, 1));
      m0_ = fmaxf(m0_, __shfl_xor_sync(~0u, m0_, 2));
      const uint32_t c0 = ue8m0Of(m0_);
      const float inv0 = ue8m0Inv(c0);

      const float2 f10 = __half22float2(*reinterpret_cast<const __half2*>(&u1[mt].x));
      const float2 f11 = __half22float2(*reinterpret_cast<const __half2*>(&u1[mt].y));
      const float2 f12 = __half22float2(*reinterpret_cast<const __half2*>(&u3[mt].x));
      const float2 f13 = __half22float2(*reinterpret_cast<const __half2*>(&u3[mt].y));
      float m1_ = fmaxf(fmaxf(fmaxf(fabsf(f10.x), fabsf(f10.y)), fmaxf(fabsf(f11.x), fabsf(f11.y))),
                        fmaxf(fmaxf(fabsf(f12.x), fabsf(f12.y)), fmaxf(fabsf(f13.x), fabsf(f13.y))));
      m1_ = fmaxf(m1_, __shfl_xor_sync(~0u, m1_, 1));
      m1_ = fmaxf(m1_, __shfl_xor_sync(~0u, m1_, 2));
      const uint32_t c1 = ue8m0Of(m1_);
      const float inv1 = ue8m0Inv(c1);

      aOut[mt][0] = e4x4(f00.x * inv0, f00.y * inv0, f01.x * inv0, f01.y * inv0);
      aOut[mt][1] = e4x4(f10.x * inv1, f10.y * inv1, f11.x * inv1, f11.y * inv1);
      aOut[mt][2] = e4x4(f02.x * inv0, f02.y * inv0, f03.x * inv0, f03.y * inv0);
      aOut[mt][3] = e4x4(f12.x * inv1, f12.y * inv1, f13.x * inv1, f13.y * inv1);
      sAOut[mt] = (lane & 1) ? c1 : c0;
    }
  };

  auto step64 = [&](int kt, auto bid0Tag, auto bid1Tag) {
    constexpr int B0 = decltype(bid0Tag)::value;
    constexpr int B1 = decltype(bid1Tag)::value;
    const int s = kt % ST;
    if (tid == 0 && kt >= 1 && kt - 1 + ST < nk) {
      const int prev = kt - 1;
      mb_wait(bars + 8 * (ST + prev % ST), (uint32_t)((prev / ST) & 1));
      issue(prev + ST);
    }
    __syncwarp();
    mb_wait(bars + 8 * s, (uint32_t)((kt / ST) & 1));
    const uint8_t* aPtr = sg + (size_t)s * STG;
    const uint32_t bT = sbase + (uint32_t)(s * STG + A_BYTES);

    uint2 u0[MT], u1[MT], u2[MT], u3[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int rA = (rowBaseA + mt * 16) * 128, rB = rA + 8 * 128;
      u0[mt] = *reinterpret_cast<const uint2*>(aPtr + rA + sw0_k0);
      u2[mt] = *reinterpret_cast<const uint2*>(aPtr + rA + sw2_k0);
      u1[mt] = *reinterpret_cast<const uint2*>(aPtr + rB + sw0_k0);
      u3[mt] = *reinterpret_cast<const uint2*>(aPtr + rB + sw2_k0);
    }
    uint32_t b0[NT][2], b1[NT][2];
#pragma unroll
    for (int np = 0; np < NT; np += 2) {
      uint32_t r[4]; ldsm4(r, bT + offB(np, 0));
      b0[np][0] = r[0]; b0[np][1] = r[1]; b0[np + 1][0] = r[2]; b0[np + 1][1] = r[3];
    }
    uint32_t a0[MT][4], sA0[MT];
    quantRegs(u0, u1, u2, u3, a0, sA0);

#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int rA = (rowBaseA + mt * 16) * 128, rB = rA + 8 * 128;
      u0[mt] = *reinterpret_cast<const uint2*>(aPtr + rA + sw0_k1);
      u2[mt] = *reinterpret_cast<const uint2*>(aPtr + rA + sw2_k1);
      u1[mt] = *reinterpret_cast<const uint2*>(aPtr + rB + sw0_k1);
      u3[mt] = *reinterpret_cast<const uint2*>(aPtr + rB + sw2_k1);
    }
#pragma unroll
    for (int np = 0; np < NT; np += 2) {
      uint32_t r[4]; ldsm4(r, bT + offB(np, 1));
      b1[np][0] = r[0]; b1[np][1] = r[1]; b1[np + 1][0] = r[2]; b1[np + 1][1] = r[3];
    }
    fence_async_smem();
    __syncwarp();
    if (lane == 0) mb_arrive(bars + 8 * (ST + s));

#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) mx8_a0b<B0>(af[mt][nt], a0[mt], b0[nt][0], b0[nt][1], sA0[mt], sB[nt]);

    uint32_t a1[MT][4], sA1[MT];
    quantRegs(u0, u1, u2, u3, a1, sA1);

#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) mx8_a0b<B1>(af[mt][nt], a1[mt], b1[nt][0], b1[nt][1], sA1[mt], sB[nt]);
  };

  for (int kb = 0; kb < nk128; ++kb) {
    const int kt = kb << 1;
    step64(kt,     std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});
    step64(kt + 1, std::integral_constant<int, 2>{}, std::integral_constant<int, 3>{});
    if (kb + 1 < nk128) {
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) sB[nt] = sB_next[nt];
      if (kb + 2 < nk128) loadSFB(kb + 2, sB_next);
    }
  }

  const bool scaleAlpha = (alpha != 1.f);
  uint32_t badOutMask = 0u;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int r0 = m0 + wm * WM + mt * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int ng = 0; ng < NT; ng += 4) {
      uint32_t w0[4], w1[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int nt = ng + k;
        float x0 = af[mt][nt][0], y0 = af[mt][nt][1], x1 = af[mt][nt][2], y1 = af[mt][nt][3];
        if (scaleAlpha) { x0 *= alpha; y0 *= alpha; x1 *= alpha; y1 *= alpha; }
        const __half2 h0 = __floats2half2_rn(x0, y0), h1 = __floats2half2_rn(x1, y1);
        memcpy(&w0[k], &h0, 4); memcpy(&w1[k], &h1, 4);
        const int c0 = n0 + wn * WN + nt * 8;
        if (r0 < M && c0 < N) badOutMask |= __vcmpeq2(w0[k] & 0x7C007C00u, 0x7C007C00u);
        if (r1 < M && c0 < N) badOutMask |= __vcmpeq2(w1[k] & 0x7C007C00u, 0x7C007C00u);
      }
      turn4(w0, tig); turn4(w1, tig);
      const int col = n0 + wn * WN + ng * 8 + tig * 8;
      if (col < N) {
        if (r0 < M) *reinterpret_cast<uint4*>(Y + (size_t)r0 * (size_t)ldy + col) = make_uint4(w0[0], w0[1], w0[2], w0[3]);
        if (r1 < M) *reinterpret_cast<uint4*>(Y + (size_t)r1 * (size_t)ldy + col) = make_uint4(w1[0], w1[1], w1[2], w1[3]);
      }
    }
  }
  if (__any_sync(~0u, (badInMask | badOutMask) != 0u) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)tmA; (void)tmB; (void)sfB; (void)Y; (void)M; (void)N; (void)K; (void)Np; (void)ldy; (void)alpha; (void)ovf;
#endif
}

static bool encode2D128B(CUtensorMap* m, const void* p, int Kbytes, int rows, uint32_t boxR,
                         CUtensorMapL2promotion l2p) {
  auto fn = resolveTmaEncoder();
  if (!fn || !p || (((uintptr_t)p) & 15u) != 0 || Kbytes <= 0 || (Kbytes & 127) != 0 || rows <= 0) return false;
  const cuuint64_t dim[2] = {(cuuint64_t)Kbytes, (cuuint64_t)rows}, st[1] = {(cuuint64_t)Kbytes};
  const cuuint32_t box[2] = {128u, boxR}, es[2] = {1u, 1u};
  return fn(m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(p), dim, st, box, es,
            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
            l2p, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}
#endif

static bool encode2D(CUtensorMap* m, const void* p, int K, int rows, uint32_t boxK, uint32_t boxR,
                     CUtensorMapL2promotion l2p) {
  auto fn = resolveTmaEncoder();
  if (!fn || !p || (((uintptr_t)p) & 15u) != 0 || K <= 0 || (K & 15) != 0 || rows <= 0) return false;
  const cuuint64_t dim[2] = {(cuuint64_t)K, (cuuint64_t)rows}, st[1] = {(cuuint64_t)K};
  const cuuint32_t box[2] = {boxK, boxR}, es[2] = {1u, 1u};
#if LF_MX8DF2_SHORT_SM12
  const CUtensorMapSwizzle swz = (boxK == 128u) ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B;
#else
  const CUtensorMapSwizzle swz = CU_TENSOR_MAP_SWIZZLE_64B;
#endif
  return fn(m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(p), dim, st, box, es,
            CU_TENSOR_MAP_INTERLEAVE_NONE, swz,
            l2p, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

#if LF_MX8DF2_1P_SM12
static std::atomic<uint64_t> g_ready1PMask{0};

static bool ready1PForCurrentDevice() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
    (void)cudaGetLastError();
    return false;
  }
  return ((g_ready1PMask.load(std::memory_order_acquire) >> (unsigned)dev) & 1ULL) != 0ULL;
}
#endif

bool ready() {
  RelaxedCaptureGuard capGuard;
  cudaFuncAttributes p{}, a{};
  if (cudaFuncGetAttributes(&p, mx8df2ProbeK) != cudaSuccess || p.maxThreadsPerBlock != 32) {
    (void)cudaGetLastError();
    return false;
  }
  if (!resolveTmaEncoder() || deviceSmCount() <= 0) return false;
  auto g128 = mx8DiffGemm2K<128, 128, 2, 2, 3, 2, 4>;
  auto g64  = mx8DiffGemm2K<64, 128, 2, 2, 3, 2, 4>;
  auto u2   = mx8UpSwiglu2K<4>;
  if (cudaFuncGetAttributes(&a, g128) != cudaSuccess || cudaFuncGetAttributes(&a, g64) != cudaSuccess ||
      cudaFuncGetAttributes(&a, u2) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (cudaFuncSetAttribute(g128, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SM_128x128) != cudaSuccess ||
      cudaFuncSetAttribute(g64,  cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SM_64x128)  != cudaSuccess ||
      cudaFuncSetAttribute(u2,   cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SM_128x128) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
#if LF_DT_TILES12
  for (auto k : {mx8DiffGemm2K<64, 96, 2, 2, 3, 2, 4>, mx8DiffGemm2K<96, 96, 2, 2, 3, 2, 4>, mx8DiffGemm2K<128, 96, 2, 2, 3, 2, 4>})
    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SM_128x128) != cudaSuccess) { (void)cudaGetLastError(); return false; }
#endif
#if LF_MX8DF2_UP160_SM12
  auto u160 = mx8UpSwiglu2BMK<160, 2, 4>;
  if (cudaFuncGetAttributes(&a, u160) != cudaSuccess ||
      cudaFuncSetAttribute(u160, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SM_160x128) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
#if LF_MX8DF2_SHORT_SM12
  auto u96 = mx8UpSwiglu2BMK<96, 2, 4>;
  if (cudaFuncGetAttributes(&a, u96) != cudaSuccess ||
      cudaFuncSetAttribute(u96, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SM_96x128_ST2) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
#endif
#endif
#if LF_MX8DF2_SHORT_SM12
  auto g64s2 = mx8DiffGemm2K<64, 128, 2, 2, 2, 3, 4>;
  auto g80k  = mx8DiffGemmK128K<80, 64, 1, 4, 2, 2, 4>;
  if (cudaFuncGetAttributes(&a, g64s2) != cudaSuccess ||
      cudaFuncGetAttributes(&a, g80k)  != cudaSuccess ||
      cudaFuncSetAttribute(g64s2, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SM_64x128_ST2) != cudaSuccess ||
      cudaFuncSetAttribute(g80k,  cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SM_80x64_K128) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
#endif
#if LF_MX8DF2_1P_SM12
  {
    int dev = 0;
    const bool devOk = (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64);
    if (!devOk) (void)cudaGetLastError();
    auto g1p32 = mx8DiffGemm1PK<32, 192, 2, 3, 2, 2, 4>;
    auto g1p64 = mx8DiffGemm1PK<64, 192, 2, 2, 2, 2, 4>;
    const bool ok1P = devOk &&
        cudaFuncGetAttributes(&a, g1p32) == cudaSuccess &&
        cudaFuncGetAttributes(&a, g1p64) == cudaSuccess &&
        cudaFuncSetAttribute(g1p32, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SM_1P_32x192) == cudaSuccess &&
        cudaFuncSetAttribute(g1p64, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SM_1P_64x192) == cudaSuccess;
    if (ok1P) {
      g_ready1PMask.fetch_or(1ULL << (unsigned)dev, std::memory_order_release);
    } else {
      (void)cudaGetLastError();
      if (devOk) g_ready1PMask.fetch_and(~(1ULL << (unsigned)dev), std::memory_order_release);
    }
  }
#endif
  return true;
}

void quantF16(const half* src, uint8_t* q8, uint32_t* sf, int rows, int rows_pad, int K,
              unsigned* ovf, cudaStream_t stream) {
  if (!src || !q8 || !sf || rows_pad <= 0 || K <= 0 || (K & 127) != 0) return;
  const bool vecOk = ((K & 255) == 0) && ((((uintptr_t)src) & 15u) == 0) && ((((uintptr_t)q8) & 7u) == 0);
  if (vecOk) {
    const int totalW = rows_pad * (K >> 8);
    if (totalW > 0) quantF16VecK<<<(unsigned)((totalW + 7) / 8), 256, 0, stream>>>(src, q8, sf, rows, rows_pad, K, ovf);
  } else {
    const int totalW = rows_pad * (K >> 7);
    if (totalW > 0) quantF16BaseK<<<(unsigned)((totalW + 7) / 8), 256, 0, stream>>>(src, q8, sf, rows, rows_pad, K, ovf);
  }
}

void quantWeightKM(const half* wInOut, uint8_t* w8, uint32_t* sfW, int inK, int outN, int Np,
                   int ldw, int colOff, unsigned* ovf, cudaStream_t stream) {
  if (!wInOut || !w8 || !sfW || inK <= 0 || (inK & 127) != 0 || outN <= 0 || Np < outN) return;
  const int total = Np * (inK >> 7);
  if (total <= 0) return;
  quantWeightKM2K<<<(unsigned)((total + 255) / 256), 256, 0, stream>>>(wInOut, w8, sfW, inK, outN, Np, ldw, colOff, ovf);
}

void quantUpSwiglu2W(const half* w1, uint8_t* w8, uint32_t* sfW, int inK, int I, int Np,
                     unsigned* ovf, cudaStream_t stream) {
  if (!w1 || !w8 || !sfW || inK <= 0 || (inK & 127) != 0 || I <= 0 || Np < 2 * I) return;
  const int total = Np * (inK >> 7);
  if (total <= 0) return;
  quantUpSwiglu2WK<<<(unsigned)((total + 255) / 256), 256, 0, stream>>>(w1, w8, sfW, inK, I, Np, ovf);
}

bool launchGemm(const uint8_t* x8, const uint32_t* sfX, const uint8_t* w8, const uint32_t* sfW,
                half* Y, int M, int N, int K, int Mp, int Np, int ldy, float alpha,
                unsigned* ovf, cudaStream_t stream, bool side) {
  if (!x8 || !sfX || !w8 || !sfW || !Y || M <= 0 || N <= 0 || K < 128 ||
      (K & 127) != 0 || (N & 15) != 0 || (ldy & 7) != 0 || ldy < N ||
      (((uintptr_t)Y) & 15u) != 0 || Mp < ((M + 127) & ~127) || Np < ((N + 127) & ~127))
    return false;
#if LF_MXFP8_DIFF_SM12 && LF_DT_TILES12
  if (mx8df12::launchFew(x8, sfX, w8, sfW, Y, M, N, K, Mp, Np, ldy, alpha, ovf, stream)) return true;
#endif
  const int sms = deviceSmCount();
  const int tiles128 = ((M + 127) / 128) * ((N + 127) / 128);
  const bool use64 = (sms > 0) && (tiles128 < sms);
  CUtensorMap tmA, tmB;
#if LF_DT_TILES12
  // Exactly 70 SMs (RTX PRO 4000), over launchFew's 704 rows, 768 -> 768: the tile with the least cost, a full wave of 140 blocks and a last one of 70 or fewer (tenths of a us).
  // 5 to 12% less at 705 to 1,088 rows, 18 to 22% at 1,409 to 1,632, 9 to 14% to 2,176; between them the 128 columns below
  if (!side && sms == 70 && N == 768 && K == 768 && M <= 3008) {
    auto cost = [&](int bm, int bn, int full, int half) { const int w = ((M + bm - 1) / bm * (768 / bn) + 69) / 70; return w / 2 * full + w % 2 * half; };
    const int today = use64 ? cost(64, 128, 123, 88) : cost(128, 128, 212, 110);
    const int c64 = cost(64, 96, 110, 78), c96 = cost(96, 96, 155, 93), c128 = cost(128, 96, 185, 130), best = std::min({c64, c96, c128});
    if (best < today) {
      const int bm = best == c64 ? 64 : best == c96 ? 96 : 128;
      if (!encode2D(&tmA, x8, K, M, 64u, (uint32_t)bm, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
          !encode2D(&tmB, w8, K, N, 64u, 96u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B)) return false;
      const auto k = bm == 64 ? mx8DiffGemm2K<64, 96, 2, 2, 3, 2, 4> : bm == 96 ? mx8DiffGemm2K<96, 96, 2, 2, 3, 2, 4> : mx8DiffGemm2K<128, 96, 2, 2, 3, 2, 4>;
      k<<<(unsigned)((M + bm - 1) / bm * 8), 128, SM_128x128, stream>>>(tmA, tmB, sfX, sfW, Y, M, N, K, Mp, Np, ldy, alpha, ovf);
      return true;
    }
  }
#if LF_MX8DF2_WAVES_SM12
#if LF_MX8DF2_SHORT_SM12
  // High-SM sm_120 (RTX 5090 170 SMs, RTX PRO 6000 188 SMs), diffusion Out (768->768), V+G (768->1536),
  // and Down (1536->768): general (M, N, K, sms, maxB) wave-cost selector across 0-ULP bit-exact tiles
  // {80x64 K128 ST2 (2C), 64x96 ST3 (2C), 64x128 ST2 (3C), 96x96 ST3 (2C), 128x96 ST3 (2C), 128x128 ST3 (2C)}.
  // When side==true on a concurrent QKVg graph fork, prefer 2-CTA tiles (96x96 / 128x96 / 128x128) so
  // Q+K and V+G pack into complementary SM slots without oversubscription.
  if (sms >= 170 && ((K == 768 && (N == 768 || N == 1536)) || (K == 1536 && N == 768))) {
    auto wc2 = [&](int tiles, int w1, int w2) -> int {
      const int slots = sms * 2, full = tiles / slots, rem = tiles - full * slots;
      return full * w2 + (rem == 0 ? 0 : (rem <= sms ? w1 : w2));
    };
    auto wc3 = [&](int tiles, int w1, int w2, int w3) -> int {
      const int slots = sms * 3, full = tiles / slots, rem = tiles - full * slots;
      return full * w3 + (rem == 0 ? 0 : (rem <= sms ? w1 : (rem <= 2 * sms ? w2 : w3)));
    };
    const int t80x64  = ((M + 79) / 80) * (N / 64);
    const int t64x96  = ((M + 63) / 64) * (N / 96);
    const int t64x128 = ((M + 63) / 64) * (N / 128);
    const int t96x96  = ((M + 95) / 96) * (N / 96);
    const int t128x96 = ((M + 127) / 128) * (N / 96);
    const int c128x128 = (K == 768) ? wc2(tiles128, 109, 163) : wc2(tiles128, 185, 282);
    const int c96x96   = (K == 768) ? wc2(t96x96, 79, 113)    : wc2(t96x96, 134, 198);
    const int c128x96  = (K == 768) ? wc2(t128x96, 93, 139)   : wc2(t128x96, 155, 228);
    const int c64x96   = (K == 768) ? wc2(t64x96, 68, 105)    : wc2(t64x96, 115, 167);
    const int c64x128  = (K == 768) ? wc3(t64x128, 71, 106, 152) : wc3(t64x128, 121, 168, 244);
    const int c80x64   = (K == 768) ? wc2(t80x64, 61, 92)     : wc2(t80x64, 94, 139);
    // 0: 64x128 ST2 (3C), 1: 128x128 ST3 (2C), 2: 96x96 ST3 (2C), 3: 128x96 ST3 (2C), 4: 80x64 K128 ST2 (2C), 5: 64x96 ST3 (2C)
    int best = 1, bestC = c128x128;
    if (c96x96 < bestC)  { bestC = c96x96;  best = 2; }
    if (c128x96 < bestC) { bestC = c128x96; best = 3; }
    if (!side) {
      if (c64x128 < bestC) { bestC = c64x128; best = 0; }
      if (c64x96 < bestC)  { bestC = c64x96;  best = 5; }
      if (c80x64 < bestC)  { bestC = c80x64;  best = 4; }
    }
    if (best == 4) {
      if (!encode2D(&tmA, x8, K, M, 128u, 80u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
          !encode2D(&tmB, w8, K, N, 128u, 64u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B))
        return false;
      mx8DiffGemmK128K<80, 64, 1, 4, 2, 2, 4><<<(unsigned)t80x64, 128, SM_80x64_K128, stream>>>(
          tmA, tmB, sfX, sfW, Y, M, N, K, Mp, Np, ldy, alpha, ovf);
      return true;
    }
    if (best == 5) {
      if (!encode2D(&tmA, x8, K, M, 64u, 64u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
          !encode2D(&tmB, w8, K, N, 64u, 96u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B))
        return false;
      mx8DiffGemm2K<64, 96, 2, 2, 3, 2, 4><<<(unsigned)t64x96, 128, SM_128x128, stream>>>(
          tmA, tmB, sfX, sfW, Y, M, N, K, Mp, Np, ldy, alpha, ovf);
      return true;
    }
    if (best == 0) {
      if (!encode2D(&tmA, x8, K, M, 64u, 64u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
          !encode2D(&tmB, w8, K, N, 64u, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B))
        return false;
      mx8DiffGemm2K<64, 128, 2, 2, 2, 3, 4><<<(unsigned)t64x128, 128, SM_64x128_ST2, stream>>>(
          tmA, tmB, sfX, sfW, Y, M, N, K, Mp, Np, ldy, alpha, ovf);
      return true;
    }
    if (best >= 2) {
      const int bm = (best == 2) ? 96 : 128;
      if (!encode2D(&tmA, x8, K, M, 64u, (uint32_t)bm, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
          !encode2D(&tmB, w8, K, N, 64u, 96u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B))
        return false;
      const unsigned tiles96 = (unsigned)(((M + bm - 1) / bm) * (N / 96));
      if (best == 2) {
        mx8DiffGemm2K<96, 96, 2, 2, 3, 2, 4><<<tiles96, 128, SM_128x128, stream>>>(
            tmA, tmB, sfX, sfW, Y, M, N, K, Mp, Np, ldy, alpha, ovf);
      } else {
        mx8DiffGemm2K<128, 96, 2, 2, 3, 2, 4><<<tiles96, 128, SM_128x128, stream>>>(
            tmA, tmB, sfX, sfW, Y, M, N, K, Mp, Np, ldy, alpha, ovf);
      }
      return true;
    }
    if (!encode2D(&tmA, x8, K, M, 64u, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
        !encode2D(&tmB, w8, K, N, 64u, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B))
      return false;
    mx8DiffGemm2K<128, 128, 2, 2, 3, 2, 4><<<(unsigned)tiles128, 128, SM_128x128, stream>>>(
        tmA, tmB, sfX, sfW, Y, M, N, K, Mp, Np, ldy, alpha, ovf);
    return true;
  }
#else
  // High-SM sm_120 (RTX 5090 170 SMs, RTX PRO 6000 188 SMs), diffusion Out (768->768), V+G (768->1536),
  // and Down (1536->768): pick the lowest wave-cost tile among the already-compiled 2-CTA kernels
  // {64x128, 128x128, 96x96, 128x96} (0-ulp bit-exact, zero new kernels).
  if (!side && sms >= 170 && ((K == 768 && (N == 768 || N == 1536)) || (K == 1536 && N == 768))) {
    auto wc = [&](int bm, int bn, int full, int half) {
      const int w = (((M + bm - 1) / bm) * (N / bn) + sms - 1) / sms;
      return (w / 2) * full + (w % 2) * half;
    };
    int best = 1;  // 0: 64x128, 1: 128x128, 2: 96x96, 3: 128x96
    if (K == 768 && tiles128 > sms && tiles128 <= sms + sms / 16) {
      best = 1;  // tiny 2nd-CTA spillover on short K=768 stays on 128x128
    } else {
      const int c0 = (K == 768) ? wc(64, 128, 126, 112)  : wc(64, 128, 200, 135);
      const int c1 = (K == 768) ? wc(128, 128, 188, 134) : wc(128, 128, 305, 225);
      const int c2 = (K == 768) ? wc(96, 96, 140, 118)   : wc(96, 96, 230, 150);
      const int c3 = (K == 768) ? wc(128, 96, 160, 124)  : wc(128, 96, 275, 178);
      int bestC = c1;
      if (c0 < bestC) { bestC = c0; best = 0; }
      if (c2 < bestC) { bestC = c2; best = 2; }
      if (c3 < bestC) { best = 3; }
    }
    if (best >= 2) {
      const int bm = (best == 2) ? 96 : 128;
      if (!encode2D(&tmA, x8, K, M, 64u, (uint32_t)bm, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
          !encode2D(&tmB, w8, K, N, 64u, 96u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B))
        return false;
      const unsigned tiles96 = (unsigned)(((M + bm - 1) / bm) * (N / 96));
      if (best == 2) {
        mx8DiffGemm2K<96, 96, 2, 2, 3, 2, 4><<<tiles96, 128, SM_128x128, stream>>>(
            tmA, tmB, sfX, sfW, Y, M, N, K, Mp, Np, ldy, alpha, ovf);
      } else {
        mx8DiffGemm2K<128, 96, 2, 2, 3, 2, 4><<<tiles96, 128, SM_128x128, stream>>>(
            tmA, tmB, sfX, sfW, Y, M, N, K, Mp, Np, ldy, alpha, ovf);
      }
      return true;
    }
    const uint32_t boxM = (best == 0) ? 64u : 128u;
    if (!encode2D(&tmA, x8, K, M, 64u, boxM, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
        !encode2D(&tmB, w8, K, N, 64u, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B))
      return false;
    if (best == 0) {
      const unsigned tiles64 = (unsigned)(((M + 63) / 64) * ((N + 127) / 128));
      mx8DiffGemm2K<64, 128, 2, 2, 3, 2, 4><<<tiles64, 128, SM_64x128, stream>>>(
          tmA, tmB, sfX, sfW, Y, M, N, K, Mp, Np, ldy, alpha, ovf);
    } else {
      mx8DiffGemm2K<128, 128, 2, 2, 3, 2, 4><<<(unsigned)tiles128, 128, SM_128x128, stream>>>(
          tmA, tmB, sfX, sfW, Y, M, N, K, Mp, Np, ldy, alpha, ovf);
    }
    return true;
  }
#endif
#elif LF_MX8DF2_DOWN96_SM12
  // High-SM sm_120 (RTX 5090 170 SMs, RTX PRO 6000 188 SMs), FFW Down (1536 -> 768):
  // when 128x128 spills into wave 2 (tiles128 > sms) while 128x96 stays strictly inside two waves
  // (tiles96 < 2 * sms), 128x96 trims wave-2 tail cost (0-ulp bit-exact to 128x128).
  if (!side && sms >= 170 && N == 768 && K == 1536 && tiles128 > sms) {
    const int tiles96 = ((M + 127) / 128) * 8;
    if (tiles96 < 2 * sms) {
      if (!encode2D(&tmA, x8, K, M, 64u, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
          !encode2D(&tmB, w8, K, N, 64u, 96u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B))
        return false;
      mx8DiffGemm2K<128, 96, 2, 2, 3, 2, 4><<<(unsigned)tiles96, 128, SM_128x128, stream>>>(
          tmA, tmB, sfX, sfW, Y, M, N, K, Mp, Np, ldy, alpha, ovf);
      return true;
    }
  }
#endif
#endif
  const uint32_t boxM = use64 ? 64u : 128u;
  if (!encode2D(&tmA, x8, K, M, 64u, boxM, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
      !encode2D(&tmB, w8, K, N, 64u, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B))
    return false;
  if (use64) {
    const unsigned tiles64 = (unsigned)(((M + 63) / 64) * ((N + 127) / 128));
    mx8DiffGemm2K<64, 128, 2, 2, 3, 2, 4><<<tiles64, 128, SM_64x128, stream>>>(
        tmA, tmB, sfX, sfW, Y, M, N, K, Mp, Np, ldy, alpha, ovf);
  } else {
    mx8DiffGemm2K<128, 128, 2, 2, 3, 2, 4><<<(unsigned)tiles128, 128, SM_128x128, stream>>>(
        tmA, tmB, sfX, sfW, Y, M, N, K, Mp, Np, ldy, alpha, ovf);
  }
  return true;
}

bool launchUpSwiglu2(const uint8_t* x8, const uint32_t* sfX, const uint8_t* w8, const uint32_t* sfW,
                     uint8_t* G8, uint32_t* sfG, int M, int I, int K, int Mp, int Np,
                     unsigned* ovf, cudaStream_t stream) {
  if (!x8 || !sfX || !w8 || !sfW || !G8 || !sfG || M <= 0 || I < 128 || K < 128 ||
      (K & 127) != 0 || (I & 127) != 0 || (Mp & 127) != 0 ||
      (((uintptr_t)G8) & 15u) != 0 || Mp < ((M + 127) & ~127) || Np < ((2 * I + 127) & ~127))
    return false;
  const int gridN = I / 64;
  const unsigned tiles = (unsigned)((Mp / 128) * gridN);
  CUtensorMap tmA, tmB;
#if LF_MX8DF2_UP160_SM12
  // High-SM sm_120 (RTX 5090 170 SMs, RTX PRO 6000 188 SMs):
  const int sms = deviceSmCount();
#if LF_MX8DF2_SHORT_SM12
  // General (M, I, sms, maxB) wave-cost selector across 0-ULP bit-exact UpSwiglu2 tiles:
  //   BM=128 ST=3 (2C), BM=160 ST=2 (2C), BM=96 ST=2 (3C).
  if (sms >= 170) {
    auto wc2 = [&](int t, int w1, int w2) -> int {
      const int slots = sms * 2, full = t / slots, rem = t - full * slots;
      return full * w2 + (rem == 0 ? 0 : (rem <= sms ? w1 : w2));
    };
    auto wc3 = [&](int t, int w1, int w2, int w3) -> int {
      const int slots = sms * 3, full = t / slots, rem = t - full * slots;
      return full * w3 + (rem == 0 ? 0 : (rem <= sms ? w1 : (rem <= 2 * sms ? w2 : w3)));
    };
    const int tiles160 = mx8upgrid::rows<2, 160>(M, Mp) * gridN;
    const int tiles96  = mx8upgrid::rows<2, 96>(M, Mp) * gridN;
    const int c128 = wc2((int)tiles, 110, 148);
    const int c160 = wc2(tiles160, 117, 178);
    const int c96  = wc3(tiles96, 85, 120, 176);
    if (c96 < c128 && c96 < c160) {
      if (!encode2D(&tmA, x8, K, M, 64u, 96u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
          !encode2D(&tmB, w8, K, 2 * I, 64u, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B))
        return false;
      mx8UpSwiglu2BMK<96, 2, 4><<<(unsigned)tiles96, 128, SM_96x128_ST2, stream>>>(
          tmA, tmB, sfX, sfW, G8, sfG, M, I, K, Mp, Np, ovf);
      return true;
    }
    if (c160 < c128) {
      if (!encode2D(&tmA, x8, K, M, 64u, 160u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
          !encode2D(&tmB, w8, K, 2 * I, 64u, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B))
        return false;
      mx8UpSwiglu2BMK<160, 2, 4><<<(unsigned)tiles160, 128, SM_160x128, stream>>>(
          tmA, tmB, sfX, sfW, G8, sfG, M, I, K, Mp, Np, ovf);
      return true;
    }
  }
#else
  if (sms >= 170) {
    const int tiles160 = mx8upgrid::rows<2, 160>(M, Mp) * gridN;
    const int w2 = 2 * sms;
    if ((tiles160 + w2 - 1) / w2 < ((int)tiles + w2 - 1) / w2) {
      if (!encode2D(&tmA, x8, K, M, 64u, 160u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
          !encode2D(&tmB, w8, K, 2 * I, 64u, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B))
        return false;
      mx8UpSwiglu2BMK<160, 2, 4><<<(unsigned)tiles160, 128, SM_160x128, stream>>>(
          tmA, tmB, sfX, sfW, G8, sfG, M, I, K, Mp, Np, ovf);
      return true;
    }
  }
#endif
#endif
  if (!encode2D(&tmA, x8, K, M, 64u, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
      !encode2D(&tmB, w8, K, 2 * I, 64u, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B))
    return false;
  mx8UpSwiglu2K<4><<<tiles, 128, SM_128x128, stream>>>(
      tmA, tmB, sfX, sfW, G8, sfG, M, I, K, Mp, Np, ovf);
  return true;
}

#if LF_MX8DF2_SHORT_SM12
bool wantQkvFork(int M, int N, int K) {
  const int sms = deviceSmCount();
  if (sms < 170 || K != 768 || N != 1536 || M < 256) return false;
  // Estimate exact dtf16_12 Q+K CTA count & occupancy (mirrors dtf16_12_tu.cu:325-360 wave12 rule)
  // and mx8df2 2-CTA V+G CTA count (side=true picks among 2-CTA tiles 96x96/128x96/128x128).
  auto wc2 = [&](int tiles, int w1, int w2) -> int {
    const int slots = sms * 2, full = tiles / slots, rem = tiles - full * slots;
    return full * w2 + (rem == 0 ? 0 : (rem <= sms ? w1 : w2));
  };
  auto wc3 = [&](int tiles, int w1, int w2, int w3) -> int {
    const int slots = sms * 3, full = tiles / slots, rem = tiles - full * slots;
    return full * w3 + (rem == 0 ? 0 : (rem <= sms ? w1 : (rem <= 2 * sms ? w2 : w3)));
  };
  const int q0 = ((M + 95) / 96) * ((N + 95) / 96);
  const int q1 = ((M + 95) / 96) * ((N + 127) / 128);
  const int q2 = ((M + 63) / 64) * ((N + 127) / 128);
  const int q3 = ((M + 127) / 128) * ((N + 127) / 128);
  if (q2 < (sms * 2) / 3) return false;
  const int cq0 = wc3(q0, 155, 240, 340), cq1 = wc2(q1, 150, 260);
  const int cq2 = wc3(q2, 145, 215, 335), cq3 = wc2(q3, 185, 315);
  int tQK = q0, bestQ = cq0, qMaxB = 3;
  if (cq1 < bestQ) { bestQ = cq1; tQK = q1; qMaxB = 2; }
  if (cq2 < bestQ) { bestQ = cq2; tQK = q2; qMaxB = 3; }
  if (cq3 < bestQ) { tQK = q3; qMaxB = 2; }
#if LF_DT_F16_SM12 && LF_DT_F16_BN192_SM12
  if (dtf16_12::bn192Ready() && N >= 192 && (N % 192) == 0) {
    const int q4 = ((M + 63) / 64) * (N / 192);
    const int cq4 = wc2(q4, 170, 305);
    if (cq4 < (cq3 < bestQ ? cq3 : bestQ)) { tQK = q4; qMaxB = 2; }
  }
#endif

  const int v128 = ((M + 127) / 128) * (N / 128);
  const int v96  = ((M + 95) / 96) * (N / 96);
  const int v128x96 = ((M + 127) / 128) * (N / 96);
  int tVG = v128, bestV = wc2(v128, 109, 163);
  if (const int c = wc2(v96, 79, 113); c < bestV) { bestV = c; tVG = v96; }
  if (const int c = wc2(v128x96, 93, 139); c < bestV) { tVG = v128x96; }

  // General wave-tail packing rule: fork Q+K (FP16) concurrently with V+G (MXFP8) when BOTH
  // leave >= 20% idle SM slots in their tail wave (avoiding full-wave SM/L2 contention).
  const int sQ = qMaxB * sms, sV = 2 * sms;
  const int remQ = (tQK % sQ == 0) ? sQ : (tQK % sQ);
  const int remV = (tVG % sV == 0) ? sV : (tVG % sV);
  return remQ <= (sQ * 4) / 5 && remV <= (sV * 4) / 5;
}
#endif

#if LF_MX8DF2_1P_SM12
bool launchGemm1P(const half* X, const uint8_t* w8, const uint32_t* sfW,
                  half* Y, int M, int N, int K, int Np, int ldy, float alpha,
                  unsigned* ovf, cudaStream_t stream, bool side) {
  if (side || !X || !w8 || !sfW || !Y || !ready1PForCurrentDevice())
    return false;
  if (M <= 0 || N < 192 || (N % 192) != 0 || K < 128 || (K & 127) != 0 ||
      K > (INT_MAX / 2) || ldy < N || (ldy & 7) != 0 || Np < N ||
      (((uintptr_t)X | (uintptr_t)w8 | (uintptr_t)Y) & 15u) != 0)
    return false;
  const int Kbytes = 2 * K;
  if (M > INT_MAX / std::max(Kbytes, ldy)) return false;
  const size_t xBytes = (size_t)M * (size_t)K * sizeof(half);
  const size_t yBytes = ((size_t)(M - 1) * (size_t)ldy + (size_t)N) * sizeof(half);
  const uintptr_t x0 = reinterpret_cast<uintptr_t>(X), x1 = x0 + xBytes;
  const uintptr_t y0 = reinterpret_cast<uintptr_t>(Y), y1 = y0 + yBytes;
  if (x1 < x0 || y1 < y0 || (x0 < y1 && y0 < x1)) return false;
  const int sms = deviceSmCount();
  if (sms < 170) return false;
  const int gridN = N / 192;
  const int tiles64 = ((M + 63) / 64) * gridN;
  if (tiles64 > 2 * sms) return false;
  const int tiles32 = ((M + 31) / 32) * gridN;
  const bool use32 = (tiles32 <= sms);
  CUtensorMap tmA, tmB;
  if (!encode2D128B(&tmA, X, Kbytes, M, use32 ? 32u : 64u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
      !encode2D(&tmB, w8, K, N, 64u, 192u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B))
    return false;
  if (use32) {
    mx8DiffGemm1PK<32, 192, 2, 3, 2, 2, 4><<<(unsigned)tiles32, 192, SM_1P_32x192, stream>>>(
        tmA, tmB, sfW, Y, M, N, K, Np, ldy, alpha, ovf);
  } else {
    mx8DiffGemm1PK<64, 192, 2, 2, 2, 2, 4><<<(unsigned)tiles64, 128, SM_1P_64x192, stream>>>(
        tmA, tmB, sfW, Y, M, N, K, Np, ldy, alpha, ovf);
  }
  return true;
}
#endif

}  // namespace mx8df2
#endif
