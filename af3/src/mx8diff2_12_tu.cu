// mx8diff2_12_tu.cu - Blackwell (sm_120a / sm_121a) Multi-CTA <= 49.7 KB MXFP8 Diffusion Suite.
// Guarded strictly by #if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
// so 9-arch builds (sm_75..121a + compute_100) compile with 0 warnings and 0 B spills.
// Zero -lcuda dependency (runtime cuTensorMapEncodeTiled via cudaGetDriverEntryPointByVersion).
#include "mx8diff2_12.h"
#if LF_MXFP8_DIFF2_SM12
#include <cuda.h>
#include <cuda_fp8.h>
#include <cmath>
#include <cstring>
#include <type_traits>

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
  int dev = 0, sms = 0;
  if (cudaGetDevice(&dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return 0;
  }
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

static bool encode2D(CUtensorMap* m, const void* p, int K, int rows, uint32_t boxK, uint32_t boxR,
                     CUtensorMapL2promotion l2p) {
  auto fn = resolveTmaEncoder();
  if (!fn || !p || (((uintptr_t)p) & 15u) != 0 || K <= 0 || (K & 15) != 0 || rows <= 0) return false;
  const cuuint64_t dim[2] = {(cuuint64_t)K, (cuuint64_t)rows}, st[1] = {(cuuint64_t)K};
  const cuuint32_t box[2] = {boxK, boxR}, es[2] = {1u, 1u};
  return fn(m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(p), dim, st, box, es,
            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
            l2p, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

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
                unsigned* ovf, cudaStream_t stream) {
  if (!x8 || !sfX || !w8 || !sfW || !Y || M <= 0 || N <= 0 || K < 128 ||
      (K & 127) != 0 || (N & 15) != 0 || (ldy & 7) != 0 || ldy < N ||
      (((uintptr_t)Y) & 15u) != 0 || Mp < ((M + 127) & ~127) || Np < ((N + 127) & ~127))
    return false;
  const int sms = deviceSmCount();
  const int tiles128 = ((M + 127) / 128) * ((N + 127) / 128);
  const bool use64 = (sms > 0) && (tiles128 < sms);
  CUtensorMap tmA, tmB;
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
  CUtensorMap tmA, tmB;
  if (!encode2D(&tmA, x8, K, M, 64u, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
      !encode2D(&tmB, w8, K, 2 * I, 64u, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B))
    return false;
  const unsigned tiles = (unsigned)((Mp / 128) * (I / 64));
  mx8UpSwiglu2K<4><<<tiles, 128, SM_128x128, stream>>>(
      tmA, tmB, sfX, sfW, G8, sfG, M, I, K, Mp, Np, ovf);
  return true;
}

}  // namespace mx8df2
#endif
