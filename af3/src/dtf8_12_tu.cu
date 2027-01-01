// dtf8_12_tu.cu - Blackwell (sm_120a / sm_121a) full-rate kind::mxf8f6f4 unity-scale (0x7F7Fu)
// TMA E4M3->FP32->FP16 GEMM and fused 2-way/3-way Up+SwiGLU->E4M3 kernels for AF3 diffusion.
// Guarded strictly by #if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
// so multi-arch builds (sm_70..121a + compute_100) compile with 0 warnings and 0 B spills.
// Zero -lcuda dependency (runtime cuTensorMapEncodeTiled via cudaGetDriverEntryPointByVersion).
#include "dtf8_12.h"
#if LF_DT_F8_SM12
#include <cuda.h>
#include <cuda_fp8.h>
#include <atomic>
#include <climits>
#include <cstdint>
#if LF_DT_F8_SM12_TEST_ENV
#include <cstdlib>
#endif
#include <cstring>

namespace dtf8_12 {

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
#define DTF8_12_DEV 1
static __global__ void __launch_bounds__(32) dtf8_12ProbeK() {}
#else
#define DTF8_12_DEV 0
static __global__ void dtf8_12ProbeK() {}
#endif

// Optional single-binary runtime env switch (compiled out with zero getenv() unless
// -DLF_DT_F8_SM12_TEST_ENV=1 is passed):
//   unset : 1 (full suite: plain GEMM + fused 2-way/3-way Up+SwiGLU->E4M3)
//   "1"   : 1 (full suite)
//   "2"   : 2 (plain GEMM only; unfused swigluK)
//   "0" / empty / unparseable : 0 (off; fail-closed to stock fp8GemmTN + swigluK)
#if LF_DT_F8_SM12_TEST_ENV
static int runtimeMode() {
  static const int mode = []() -> int {
    const char* v = std::getenv("LF_DT_F8_SM12");
    if (!v) return 1;
    const int x = std::atoi(v);
    return (x == 1 || x == 2) ? x : 0;
  }();
  return mode;
}
#else
static constexpr int runtimeMode() { return 1; }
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
  static const TmaEncodeFn fn = []() -> TmaEncodeFn {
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

static bool mulSizeOk(size_t a, size_t b, size_t& out) {
  if (a != 0 && b > SIZE_MAX / a) return false;
  out = a * b;
  return true;
}

static bool rangesOverlap(const void* a, size_t ab, const void* b, size_t bb) {
  if (!a || !b || ab == 0 || bb == 0) return false;
  const uintptr_t pa = reinterpret_cast<uintptr_t>(a);
  const uintptr_t pb = reinterpret_cast<uintptr_t>(b);
  if (pa > UINTPTR_MAX - ab || pb > UINTPTR_MAX - bb) return true;
  return (pa < pb + bb) && (pb < pa + ab);
}

#if DTF8_12_DEV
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
  asm volatile("{\n .reg .pred P1;\n L_%=:\n mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n @P1 bra D_%=;\n bra L_%=;\n D_%=:\n }\n"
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
__device__ __forceinline__ void mx8Unit(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  const uint32_t unit = 0x7F7Fu;
  asm("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %10, {0,0};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(unit));
}
__device__ __forceinline__ float sigmApproxH(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return fmaf(0.5f, t, 0.5f);
}
__device__ __forceinline__ uint32_t e4x2(float a, float b) {
  const __nv_fp8x2_e4m3 e(make_float2(a, b));
  uint16_t r;
  memcpy(&r, &e, 2);
  return (uint32_t)r;
}
#endif

// Direct half [K, (UP3?3:2)*I] -> interleaved E4M3 [(UP3?3:2)*I, K] packer.
// Exact E4M3 rounding match to transW1e4K: __nv_fp8_e4m3(__half2float(h) * scale).
template <bool UP3>
static __global__ void __launch_bounds__(256)
packUpSwigluW8K(const half* __restrict__ src, uint8_t* __restrict__ dst, int K, int I, float scale) {
#if DTF8_12_DEV
  const int outN = UP3 ? (3 * I) : (2 * I);
  const size_t tot = (size_t)outN * (size_t)K;
  const size_t stride = (size_t)gridDim.x * (size_t)blockDim.x;
  for (size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + threadIdx.x; idx < tot; idx += stride) {
    const int r = (int)(idx / (size_t)K);
    const int k = (int)(idx - (size_t)r * (size_t)K);
    int srcCol;
    if constexpr (UP3) {
      const int blk = r / 192;
      const int rem192 = r - blk * 192;
      const int wn = rem192 / 96;
      const int rem96 = rem192 - wn * 96;
      const int part = rem96 >> 5;  // 0=a, 1=b, 2=u
      const int h = blk * 64 + wn * 32 + (rem96 & 31);
      srcCol = part * I + h;
    } else {
      const int ob = r >> 6;
      const int isB = (r >> 5) & 1;
      const int r32 = r & 31;
      srcCol = isB * I + ob * 32 + r32;
    }
    const half hv = src[(size_t)k * (size_t)outN + (size_t)srcCol];
    const __nv_fp8_e4m3 v(__half2float(hv) * scale);
    uint8_t b;
    memcpy(&b, &v, 1);
    dst[idx] = b;
  }
#else
  (void)src; (void)dst; (void)K; (void)I; (void)scale;
#endif
}

template <int BM, int BN, int BK, int ST>
__host__ __device__ constexpr size_t dtf8Smem() {
  return (size_t)(8 * BK) + (size_t)ST * (BM + BN) * BK + 2 * ST * 8;
}

// Unified 2-CTA/3-CTA <= 49.7 KB TMA E4M3->FP32 GEMM (FUSE=0: FP16 out, FUSE=1: 2-way SwiGLU->E4M3,
// FUSE=2: 3-way Boltz-2 SwiGLU->E4M3). Zero scale-factor loads, constant 0x7F7Fu unity scale.
template <int BM, int BN, int WM_W, int WN_W, int ST, int MINB, int GRP, int FUSE = 0>
static __global__ void __launch_bounds__(WM_W * WN_W * 32, MINB)
dtF8Gemm12K(const __grid_constant__ CUtensorMap tmA, const __grid_constant__ CUtensorMap tmB,
            void* __restrict__ Yraw, int M, int N, int K, int ldy, float alpha, float downScale) {
#if DTF8_12_DEV
  constexpr int BK = 64, NW = WM_W * WN_W, WM = BM / WM_W, WN = BN / WN_W, MT = WM / 16, NT = WN / 8;
  constexpr int A_BYTES = BM * BK, B_BYTES = BN * BK, STG = A_BYTES + B_BYTES;
  constexpr int PITCH = (FUSE == 0) ? (WN * 2 + 16) : 48;
  constexpr uint32_t ALIGN = 512u;
  static_assert(WM % 16 == 0, "WM multiple of 16");
  static_assert(FUSE != 0 || (NT % 2 == 0), "FUSE=0 requires even NT for stsm4");
  static_assert(FUSE != 1 || (BN == 128 && WN_W == 2 && NT == 8), "FUSE=1 requires BN=128, WN_W=2");
  static_assert(FUSE != 2 || (BN == 192 && WN_W == 2 && NT == 12), "FUSE=2 requires BN=192, WN_W=2");
  static_assert(NW * WM * PITCH <= ST * STG, "epilogue fits in TMA stage buffer");
  static_assert(dtf8Smem<BM, BN, BK, ST>() <= 50176u, "2-CTA sm_120/121 SMEM budget");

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
  const int nk = K >> 6;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      mb_init(bars + 8 * s, 1);
      mb_init(bars + 8 * (ST + s), NW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  auto issue = [&](int kt) {
    const int s = kt % ST;
    const uint32_t st = sbase + (uint32_t)(s * STG), fb = bars + (uint32_t)(8 * s);
    mb_expect(fb, (uint32_t)STG);
    tma2(st, &tmA, fb, kt << 6, m0);
    tma2(st + A_BYTES, &tmB, fb, kt << 6, n0);
  };
  if (tid == 0) {
#pragma unroll
    for (int kt = 0; kt < ST; ++kt) {
      if (kt < nk) issue(kt);
    }
  }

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

#pragma unroll 1
  for (int kt = 0; kt < nk; ++kt) {
    const int s = kt % ST;
    if (tid == 0 && kt >= 1 && kt - 1 + ST < nk) {
      const int prev = kt - 1;
      mb_wait(bars + 8 * (ST + prev % ST), (uint32_t)((prev / ST) & 1));
      issue(prev + ST);
    }
    __syncwarp();
    mb_wait(bars + 8 * s, (uint32_t)((kt / ST) & 1));
    const uint32_t aT = sbase + (uint32_t)(s * STG), bT = aT + A_BYTES;

    // Slice kk = 0 (bytes 0..31)
    uint32_t bReg[NT][2];
#pragma unroll
    for (int np = 0; np < NT; np += 2) {
      uint32_t r[4];
      ldsm4(r, bT + offB(np, 0));
      bReg[np][0] = r[0]; bReg[np][1] = r[1];
      bReg[np + 1][0] = r[2]; bReg[np + 1][1] = r[3];
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      uint32_t aReg[4];
      ldsm4(aReg, aT + offA(mt, 0));
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) mx8Unit(af[mt][nt], aReg, bReg[nt][0], bReg[nt][1]);
    }

    // Slice kk = 1 (bytes 32..63)
#pragma unroll
    for (int np = 0; np < NT; np += 2) {
      uint32_t r[4];
      ldsm4(r, bT + offB(np, 1));
      bReg[np][0] = r[0]; bReg[np][1] = r[1];
      bReg[np + 1][0] = r[2]; bReg[np + 1][1] = r[3];
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      uint32_t aReg[4];
      ldsm4(aReg, aT + offA(mt, 1));
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) mx8Unit(af[mt][nt], aReg, bReg[nt][0], bReg[nt][1]);
    }

    fence_async_smem();
    __syncwarp();
    if (lane == 0) mb_arrive(bars + 8 * (ST + s));
  }

  if constexpr (FUSE == 0) {
    (void)downScale;
    uint32_t pk[MT][NT][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        const __half2 h0 = __floats2half2_rn(af[mt][nt][0] * alpha, af[mt][nt][1] * alpha);
        const __half2 h1 = __floats2half2_rn(af[mt][nt][2] * alpha, af[mt][nt][3] * alpha);
        memcpy(&pk[mt][nt][0], &h0, 4);
        memcpy(&pk[mt][nt][1], &h1, 4);
      }
    }
    __syncthreads();
    const uint32_t sw = sbase + (uint32_t)(warp * WM * PITCH);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
      for (int np = 0; np < NT; np += 2) {
        const int mi = lane >> 3;
        const int row = mt * 16 + (mi & 1) * 8 + (lane & 7);
        const int cb = (np * 8 + (mi >> 1) * 8) * 2;
        stsm4(sw + (uint32_t)(row * PITCH + cb), pk[mt][np][0], pk[mt][np][1], pk[mt][np + 1][0], pk[mt][np + 1][1]);
      }
    }
    __syncwarp();
    half* Y = reinterpret_cast<half*>(Yraw);
    constexpr int CPR = WN / 8;
    for (int i = lane; i < WM * CPR; i += 32) {
      const int r = i / CPR, c = i % CPR;
      const int m = m0 + wm * WM + r, n = n0 + wn * WN + c * 8;
      if (m < M && n < N) {
        const uint4 v = *reinterpret_cast<const uint4*>(sg + warp * WM * PITCH + r * PITCH + c * 16);
        *reinterpret_cast<uint4*>(Y + (size_t)m * (size_t)ldy + (size_t)n) = v;
      }
    }
  } else {
    // FUSE == 1 (2-way) or FUSE == 2 (3-way Boltz-2): exact FP16-rounded wide intermediates ->
    // SwiGLU -> E4M3 at downScale, written directly to G8[M, I] (ldy = I).
    const int t = lane & 3;
    const int colBase0 = ((t & 1) << 3) | ((t & 2) << 1);
    __syncthreads();
    uint8_t* ew = sg + warp * WM * PITCH;
    auto roundF16Pair = [](float x, float y) -> float2 {
      return __half22float2(__floats2half2_rn(x, y));
    };
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      uint32_t qLo[4], qHi[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 a0 = roundF16Pair(af[mt][k][0] * alpha,     af[mt][k][1] * alpha);
        const float2 b0 = roundF16Pair(af[mt][k + 4][0] * alpha, af[mt][k + 4][1] * alpha);
        const float2 a1 = roundF16Pair(af[mt][k][2] * alpha,     af[mt][k][3] * alpha);
        const float2 b1 = roundF16Pair(af[mt][k + 4][2] * alpha, af[mt][k + 4][3] * alpha);
        float x0 = a0.x * sigmApproxH(a0.x) * b0.x;
        float y0 = a0.y * sigmApproxH(a0.y) * b0.y;
        float x1 = a1.x * sigmApproxH(a1.x) * b1.x;
        float y1 = a1.y * sigmApproxH(a1.y) * b1.y;
        if constexpr (FUSE == 2) {
          const float2 u0 = roundF16Pair(af[mt][k + 8][0] * alpha, af[mt][k + 8][1] * alpha);
          const float2 u1 = roundF16Pair(af[mt][k + 8][2] * alpha, af[mt][k + 8][3] * alpha);
          x0 *= u0.x; y0 *= u0.y;
          x1 *= u1.x; y1 *= u1.y;
        }
        qLo[k] = e4x2(x0 * downScale, y0 * downScale);
        qHi[k] = e4x2(x1 * downScale, y1 * downScale);
      }
      auto storeRow = [&](int rl, const uint32_t q[4]) {
        const uint32_t p01 = __shfl_xor_sync(~0u, (t & 1) ? q[0] : q[1], 1);
        const uint32_t p23 = __shfl_xor_sync(~0u, (t & 1) ? q[2] : q[3], 1);
        const uint32_t w0 = (t & 1) ? (p01 | (q[1] << 16)) : (q[0] | (p01 << 16));
        const uint32_t w1 = (t & 1) ? (p23 | (q[3] << 16)) : (q[2] | (p23 << 16));
        *reinterpret_cast<uint32_t*>(ew + rl * PITCH + colBase0)      = w0;
        *reinterpret_cast<uint32_t*>(ew + rl * PITCH + colBase0 + 16) = w1;
      };
      const int rl0 = mt * 16 + g, rl1 = rl0 + 8;
      storeRow(rl0, qLo);
      storeRow(rl1, qHi);
    }
    __syncwarp();
    uint8_t* G8 = reinterpret_cast<uint8_t*>(Yraw);
    const int outCol0 = bn * 64 + wn * 32;
    for (int i = lane; i < WM * 2; i += 32) {
      const int r = i >> 1, c16 = i & 1;
      const int m = m0 + wm * WM + r;
      if (m < M) {
        const uint4 v = *reinterpret_cast<const uint4*>(ew + r * PITCH + c16 * 16);
        *reinterpret_cast<uint4*>(G8 + (size_t)m * (size_t)ldy + (size_t)(outCol0 + c16 * 16)) = v;
      }
    }
  }
#else
  (void)tmA; (void)tmB; (void)Yraw; (void)M; (void)N; (void)K; (void)ldy; (void)alpha; (void)downScale;
#endif
}

static constexpr size_t SM_128x128    = dtf8Smem<128, 128, 64, 3>();  // 49,712 B (2 CTAs/SM)
static constexpr size_t SM_96x128_ST2 = dtf8Smem<96,  128, 64, 2>();  // 29,216 B (3 CTAs/SM)
static constexpr size_t SM_64x128_ST2 = dtf8Smem<64,  128, 64, 2>();  // 25,120 B (3 CTAs/SM)
static constexpr size_t SM_160x128    = dtf8Smem<160, 128, 64, 2>();  // 37,408 B (2 CTAs/SM)
static constexpr size_t SM_128x96     = dtf8Smem<128, 96,  64, 3>();  // 43,568 B (2 CTAs/SM)
static constexpr size_t SM_96x96      = dtf8Smem<96,  96,  64, 3>();  // 37,424 B (2 CTAs/SM)
static constexpr size_t SM_64x96      = dtf8Smem<64,  96,  64, 3>();  // 31,280 B (3 CTAs/SM)
static constexpr size_t SM_64x192     = dtf8Smem<64,  192, 64, 3>();  // 49,712 B (2 CTAs/SM)
static constexpr size_t SM_96x192     = dtf8Smem<96,  192, 64, 2>();  // 37,408 B (2 CTAs/SM)
static constexpr size_t SM_128x192    = dtf8Smem<128, 192, 64, 2>();  // 41,504 B (2 CTAs/SM)
static_assert(SM_128x128 <= 50176u && SM_64x192 <= 50176u && SM_128x192 <= 50176u, "2-CTA SMEM");
static_assert(SM_64x128_ST2 <= 33792u && SM_96x128_ST2 <= 33792u && SM_64x96 <= 33792u, "3-CTA SMEM");

static bool encode2D(CUtensorMap* m, const void* p, int rowBytes, int rows, uint32_t boxB, uint32_t boxR,
                     CUtensorMapL2promotion l2p) {
  auto fn = resolveTmaEncoder();
  if (!fn || !p || (((uintptr_t)p) & 15u) != 0 || rowBytes <= 0 || (rowBytes & 15) != 0 || rows <= 0) return false;
  const cuuint64_t dim[2] = {(cuuint64_t)rowBytes, (cuuint64_t)rows}, st[1] = {(cuuint64_t)rowBytes};
  const cuuint32_t box[2] = {boxB, boxR}, es[2] = {1u, 1u};
  return fn(m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(p), dim, st, box, es,
            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
            l2p, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

// Per-device isolated readiness bitmask: 0 = unprobed, -1 = unavailable, bit 0 = plain GEMM, bit 1 = fused Up.
static std::atomic<int> sMaskCache[64]{};

static int probeMaskForCurrentDevice() {
  if (runtimeMode() == 0) return -1;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return -1;
  }
  if (dev >= 0 && dev < 64) {
    const int c = sMaskCache[dev].load(std::memory_order_acquire);
    if (c != 0) return c;
  }
  const int sms = deviceSmCount();
  if (sms <= 0) {
    if (dev >= 0 && dev < 64) sMaskCache[dev].store(-1, std::memory_order_release);
    return -1;
  }
  RelaxedCaptureGuard capGuard;
  cudaFuncAttributes p{}, a{};
  if (cudaFuncGetAttributes(&p, dtf8_12ProbeK) != cudaSuccess || p.maxThreadsPerBlock != 32 ||
      (p.ptxVersion != 120 && p.ptxVersion != 121)) {
    (void)cudaGetLastError();
    if (dev >= 0 && dev < 64) sMaskCache[dev].store(-1, std::memory_order_release);
    return -1;
  }
  if (!resolveTmaEncoder()) {
    if (dev >= 0 && dev < 64) sMaskCache[dev].store(-1, std::memory_order_release);
    return -1;
  }
  auto prep = [&](auto* k, size_t sm) {
    return cudaFuncGetAttributes(&a, k) == cudaSuccess &&
           cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm) == cudaSuccess;
  };
  int mask = 0;
  if (prep(dtF8Gemm12K<128, 128, 2, 2, 3, 2, 4, 0>, SM_128x128) &&
      prep(dtF8Gemm12K<96,  128, 2, 2, 2, 3, 4, 0>, SM_96x128_ST2) &&
      prep(dtF8Gemm12K<64,  128, 2, 2, 2, 3, 4, 0>, SM_64x128_ST2) &&
      prep(dtF8Gemm12K<128, 96,  2, 2, 3, 2, 4, 0>, SM_128x96) &&
      prep(dtF8Gemm12K<96,  96,  2, 2, 3, 2, 4, 0>, SM_96x96) &&
      prep(dtF8Gemm12K<64,  96,  2, 2, 3, 3, 4, 0>, SM_64x96) &&
      prep(dtF8Gemm12K<64,  192, 2, 2, 3, 2, 4, 0>, SM_64x192)) {
    mask |= 1;
  } else {
    (void)cudaGetLastError();
  }
  if ((mask & 1) && runtimeMode() == 1) {
    if (prep(dtF8Gemm12K<64,  128, 2, 2, 2, 3, 4, 1>, SM_64x128_ST2) &&
        prep(dtF8Gemm12K<96,  128, 2, 2, 2, 3, 4, 1>, SM_96x128_ST2) &&
        prep(dtF8Gemm12K<128, 128, 2, 2, 3, 2, 4, 1>, SM_128x128) &&
        prep(dtF8Gemm12K<160, 128, 2, 2, 2, 2, 4, 1>, SM_160x128) &&
        prep(dtF8Gemm12K<64,  192, 2, 2, 3, 2, 4, 2>, SM_64x192) &&
        prep(dtF8Gemm12K<96,  192, 2, 2, 2, 2, 4, 2>, SM_96x192) &&
        prep(dtF8Gemm12K<128, 192, 4, 2, 2, 2, 4, 2>, SM_128x192)) {
      mask |= 2;
    } else {
      (void)cudaGetLastError();
    }
  }
  const int res = mask ? mask : -1;
  if (dev >= 0 && dev < 64) sMaskCache[dev].store(res, std::memory_order_release);
  return res;
}

bool ready() {
  const int m = probeMaskForCurrentDevice();
  return m > 0 && (m & 1) != 0;
}
bool readyUp() {
  const int m = probeMaskForCurrentDevice();
  return m > 0 && (m & 2) != 0;
}

void packUpSwigluW8(const half* wInOut, uint8_t* w8Out, int K, int I, bool up3, float scale, cudaStream_t stream) {
  if (!wInOut || !w8Out || K < 64 || (K & 63) != 0 || I < 64 || (I & 63) != 0) return;
  const size_t tot = (size_t)(up3 ? 3 * I : 2 * I) * (size_t)K;
  const unsigned blks = (unsigned)min((tot + 255u) / 256u, (size_t)65535u);
  if (up3) packUpSwigluW8K<true><<<blks, 256, 0, stream>>>(wInOut, w8Out, K, I, scale);
  else     packUpSwigluW8K<false><<<blks, 256, 0, stream>>>(wInOut, w8Out, K, I, scale);
}

bool launchGemm(const uint8_t* X, const uint8_t* W, half* Y, int M, int N, int K, int ldy,
                float alpha, cudaStream_t stream) {
  if (!ready() || !X || !W || !Y || M <= 0 || N <= 0 || K < 64 || (K & 63) != 0 ||
      (N & 15) != 0 || (ldy & 7) != 0 || ldy < N ||
      ((((uintptr_t)X | (uintptr_t)W | (uintptr_t)Y) & 15u) != 0))
    return false;
  size_t xBytes = 0, wBytes = 0, yElems = 0, yBytes = 0;
  if (!mulSizeOk((size_t)M, (size_t)K, xBytes) ||
      !mulSizeOk((size_t)N, (size_t)K, wBytes) ||
      !mulSizeOk((size_t)M, (size_t)ldy, yElems) ||
      !mulSizeOk(yElems, sizeof(half), yBytes))
    return false;
  if (rangesOverlap(Y, yBytes, X, xBytes) || rangesOverlap(Y, yBytes, W, wBytes)) return false;

  const int sms = deviceSmCount();
  if (sms <= 0) return false;
  const int t64x128 = ((M + 63) / 64) * ((N + 127) / 128);
  // Under-filled grids (< 2/3 of SMs, e.g. NS=1 or M<=1000, N=768) are faster on cuBLAS Split-K.
  if (t64x128 < (sms * 2) / 3) return false;
  const int tiles128 = ((M + 127) / 128) * ((N + 127) / 128);
  CUtensorMap tmA, tmB;

  // Wave-cost selector parameterized continuously by sms (no SM-count cliff).
  // Per-wave costs (0.1 us/wave units at K=768) measured directly on NVIDIA RTX PRO 6000
  // Blackwell Server Edition (sm_120a, 188 SMs, 300 W SW cap, CUDA 12.9.86) across
  // M=1000..10000, N=768/3072, K=768/1536.
  auto wc2 = [&](int tiles, int w1, int w2) -> int {
    const int slots = sms * 2, full = tiles / slots, rem = tiles - full * slots;
    return full * w2 + (rem == 0 ? 0 : (rem <= sms ? w1 : w2));
  };
  auto wc3 = [&](int tiles, int w1, int w2, int w3) -> int {
    const int slots = sms * 3, full = tiles / slots, rem = tiles - full * slots;
    return full * w3 + (rem == 0 ? 0 : (rem <= sms ? w1 : (rem <= 2 * sms ? w2 : w3)));
  };
  const int t96x128  = ((M + 95) / 96) * ((N + 127) / 128);
  const int c128x128 = wc2(tiles128, 102, 134);
  const int c96x128  = wc3(t96x128,   88, 113, 166);
  const int c64x128  = wc3(t64x128,   71,  94, 140);
  int best = 0, bestC = c128x128;
  if (c96x128 < bestC) { bestC = c96x128; best = 1; }
  if (c64x128 < bestC) { bestC = c64x128; best = 2; }
  if ((N % 96) == 0) {
    const int t128x96 = ((M + 127) / 128) * (N / 96);
    const int t96x96  = ((M + 95) / 96) * (N / 96);
    const int t64x96  = ((M + 63) / 64) * (N / 96);
    const int c128x96 = wc2(t128x96, 88, 122);
    const int c96x96  = wc2(t96x96,  75, 105);
    const int c64x96  = wc3(t64x96,  68,  91, 136);
    if (c128x96 < bestC) { bestC = c128x96; best = 3; }
    if (c96x96  < bestC) { bestC = c96x96;  best = 4; }
    if (c64x96  < bestC) { bestC = c64x96;  best = 5; }
  }
  if ((N % 192) == 0) {
    const int t64x192 = ((M + 63) / 64) * (N / 192);
    const int c64x192 = wc2(t64x192, 92, 126);
    if (c64x192 < bestC) { bestC = c64x192; best = 6; }
  }
  const int bm = (best == 0 || best == 3) ? 128 : ((best == 1 || best == 4) ? 96 : 64);
  const int bn = (best <= 2) ? 128 : ((best <= 5) ? 96 : 192);
  if (!encode2D(&tmA, X, K, M, 64u, (uint32_t)bm, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
      !encode2D(&tmB, W, K, N, 64u, (uint32_t)bn, CU_TENSOR_MAP_L2_PROMOTION_L2_256B))
    return false;
  const unsigned ctas = (unsigned)(((M + bm - 1) / bm) * ((N + bn - 1) / bn));
  if (best == 0)      dtF8Gemm12K<128, 128, 2, 2, 3, 2, 4, 0><<<ctas, 128, SM_128x128, stream>>>(tmA, tmB, Y, M, N, K, ldy, alpha, 0.f);
  else if (best == 1) dtF8Gemm12K<96,  128, 2, 2, 2, 3, 4, 0><<<ctas, 128, SM_96x128_ST2, stream>>>(tmA, tmB, Y, M, N, K, ldy, alpha, 0.f);
  else if (best == 2) dtF8Gemm12K<64,  128, 2, 2, 2, 3, 4, 0><<<ctas, 128, SM_64x128_ST2, stream>>>(tmA, tmB, Y, M, N, K, ldy, alpha, 0.f);
  else if (best == 3) dtF8Gemm12K<128, 96,  2, 2, 3, 2, 4, 0><<<ctas, 128, SM_128x96, stream>>>(tmA, tmB, Y, M, N, K, ldy, alpha, 0.f);
  else if (best == 4) dtF8Gemm12K<96,  96,  2, 2, 3, 2, 4, 0><<<ctas, 128, SM_96x96, stream>>>(tmA, tmB, Y, M, N, K, ldy, alpha, 0.f);
  else if (best == 5) dtF8Gemm12K<64,  96,  2, 2, 3, 3, 4, 0><<<ctas, 128, SM_64x96, stream>>>(tmA, tmB, Y, M, N, K, ldy, alpha, 0.f);
  else                dtF8Gemm12K<64,  192, 2, 2, 3, 2, 4, 0><<<ctas, 128, SM_64x192, stream>>>(tmA, tmB, Y, M, N, K, ldy, alpha, 0.f);
  return true;
}

bool launchUpSwiglu2(const uint8_t* X, const uint8_t* W, uint8_t* G8, int M, int I, int K,
                     float upAlpha, float downScale, cudaStream_t stream) {
  if (!readyUp() || !X || !W || !G8 || M <= 0 || I < 64 || (I & 63) != 0 ||
      K < 64 || (K & 63) != 0 ||
      ((((uintptr_t)X | (uintptr_t)W | (uintptr_t)G8) & 15u) != 0))
    return false;
  const int N = 2 * I;
  size_t xBytes = 0, wBytes = 0, gBytes = 0;
  if (!mulSizeOk((size_t)M, (size_t)K, xBytes) ||
      !mulSizeOk((size_t)N, (size_t)K, wBytes) ||
      !mulSizeOk((size_t)M, (size_t)I, gBytes))
    return false;
  if (rangesOverlap(G8, gBytes, X, xBytes) || rangesOverlap(G8, gBytes, W, wBytes)) return false;

  const int sms = deviceSmCount();
  if (sms <= 0) return false;
  const int gridN = I / 64;
  const int t64 = ((M + 63) / 64) * gridN;
  if (t64 < (sms * 2) / 3) return false;
  const int tiles128 = ((M + 127) / 128) * gridN;
  CUtensorMap tmA, tmB;

  // Per-wave costs (0.1 us/wave units at N=3072, K=768) measured on RTX PRO 6000 (188 SMs, 300 W cap).
  auto wc2 = [&](int t, int w1, int w2) -> int {
    const int slots = sms * 2, full = t / slots, rem = t - full * slots;
    return full * w2 + (rem == 0 ? 0 : (rem <= sms ? w1 : w2));
  };
  auto wc3 = [&](int t, int w1, int w2, int w3) -> int {
    const int slots = sms * 3, full = t / slots, rem = t - full * slots;
    return full * w3 + (rem == 0 ? 0 : (rem <= sms ? w1 : (rem <= 2 * sms ? w2 : w3)));
  };
  const int t96  = ((M + 95)  / 96)  * gridN;
  const int t160 = ((M + 159) / 160) * gridN;
  const int c128 = wc2(tiles128,  95, 138);
  const int c160 = wc2(t160,     116, 158);
  const int c96  = wc3(t96,       85, 112, 174);
  const int c64  = wc3(t64,       72,  98, 146);
  int best = 0, bestC = c128;
  if (c96  < bestC) { bestC = c96;  best = 1; }
  if (c160 < bestC) { bestC = c160; best = 2; }
  if (c64  < bestC) { bestC = c64;  best = 3; }
  const int bm = (best == 0) ? 128 : (best == 1 ? 96 : (best == 2 ? 160 : 64));
  if (!encode2D(&tmA, X, K, M, 64u, (uint32_t)bm, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
      !encode2D(&tmB, W, K, N, 64u, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B))
    return false;
  const unsigned ctas = (unsigned)(((M + bm - 1) / bm) * gridN);
  if (best == 0)      dtF8Gemm12K<128, 128, 2, 2, 3, 2, 4, 1><<<ctas, 128, SM_128x128, stream>>>(tmA, tmB, G8, M, N, K, I, upAlpha, downScale);
  else if (best == 1) dtF8Gemm12K<96,  128, 2, 2, 2, 3, 4, 1><<<ctas, 128, SM_96x128_ST2, stream>>>(tmA, tmB, G8, M, N, K, I, upAlpha, downScale);
  else if (best == 2) dtF8Gemm12K<160, 128, 2, 2, 2, 2, 4, 1><<<ctas, 128, SM_160x128, stream>>>(tmA, tmB, G8, M, N, K, I, upAlpha, downScale);
  else                dtF8Gemm12K<64,  128, 2, 2, 2, 3, 4, 1><<<ctas, 128, SM_64x128_ST2, stream>>>(tmA, tmB, G8, M, N, K, I, upAlpha, downScale);
  return true;
}

bool launchUpSwiglu3(const uint8_t* X, const uint8_t* W, uint8_t* G8, int M, int I, int K,
                     float upAlpha, float downScale, cudaStream_t stream) {
  if (!readyUp() || !X || !W || !G8 || M <= 0 || I < 64 || (I & 63) != 0 ||
      K < 64 || (K & 63) != 0 ||
      ((((uintptr_t)X | (uintptr_t)W | (uintptr_t)G8) & 15u) != 0))
    return false;
  const int N = 3 * I;
  size_t xBytes = 0, wBytes = 0, gBytes = 0;
  if (!mulSizeOk((size_t)M, (size_t)K, xBytes) ||
      !mulSizeOk((size_t)N, (size_t)K, wBytes) ||
      !mulSizeOk((size_t)M, (size_t)I, gBytes))
    return false;
  if (rangesOverlap(G8, gBytes, X, xBytes) || rangesOverlap(G8, gBytes, W, wBytes)) return false;

  const int sms = deviceSmCount();
  if (sms <= 0) return false;
  const int gridN = I / 64;
  const int t64 = ((M + 63) / 64) * gridN;
  if (t64 < (sms * 2) / 3) return false;
  CUtensorMap tmA, tmB;

  // Per-wave costs (0.1 us/wave units at N=4608, K=768) measured on RTX PRO 6000 (188 SMs, 300 W cap).
  auto wc2 = [&](int t, int w1, int w2) -> int {
    const int slots = sms * 2, full = t / slots, rem = t - full * slots;
    return full * w2 + (rem == 0 ? 0 : (rem <= sms ? w1 : w2));
  };
  const int t96  = ((M + 95)  / 96)  * gridN;
  const int t128 = ((M + 127) / 128) * gridN;
  const int c64  = wc2(t64,   88, 134);
  const int c96  = wc2(t96,  105, 154);
  const int c128 = wc2(t128, 115, 197);
  int best = 0, bestC = c64;
  if (c96  < bestC) { bestC = c96;  best = 1; }
  if (c128 < bestC) { bestC = c128; best = 2; }
  const int bm = (best == 0) ? 64 : (best == 1 ? 96 : 128);
  if (!encode2D(&tmA, X, K, M, 64u, (uint32_t)bm, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
      !encode2D(&tmB, W, K, N, 64u, 192u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B))
    return false;
  const unsigned ctas = (unsigned)(((M + bm - 1) / bm) * gridN);
  if (best == 0)      dtF8Gemm12K<64,  192, 2, 2, 3, 2, 4, 2><<<ctas, 128, SM_64x192, stream>>>(tmA, tmB, G8, M, N, K, I, upAlpha, downScale);
  else if (best == 1) dtF8Gemm12K<96,  192, 2, 2, 2, 2, 4, 2><<<ctas, 128, SM_96x192, stream>>>(tmA, tmB, G8, M, N, K, I, upAlpha, downScale);
  else                dtF8Gemm12K<128, 192, 4, 2, 2, 2, 4, 2><<<ctas, 256, SM_128x192, stream>>>(tmA, tmB, G8, M, N, K, I, upAlpha, downScale);
  return true;
}

}  // namespace dtf8_12
#endif
