// dtf16_12_tu.cu - Blackwell (sm_120a / sm_121a) exact FP16-input / FP32-accum TMA GEMMs
// for diffusion token transformer linear projections.
// Guarded strictly by #if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
// so multi-arch builds (sm_75..121a + compute_100) compile with 0 warnings and 0 B spills.
// Zero -lcuda dependency (runtime cuTensorMapEncodeTiled via cudaGetDriverEntryPointByVersion).
#include "dtf16_12.h"
#if LF_DT_F16_SM12
#include <cuda.h>
#include <atomic>
#include <climits>
#include <cstdint>
#include <cstring>

namespace dtf16_12 {

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
#define DTF16_12_DEV 1
static __global__ void __launch_bounds__(32) dtf16_12ProbeK() {}
#else
#define DTF16_12_DEV 0
static __global__ void dtf16_12ProbeK() {}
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

#if DTF16_12_DEV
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
__device__ __forceinline__ void mf16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float sigmApproxH(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return fmaf(0.5f, t, 0.5f);
}
#endif

static __global__ void __launch_bounds__(256)
packSliceK(const half* __restrict__ src, half* __restrict__ dst, int K, int N, int ldw, int colOff) {
#if DTF16_12_DEV
  const size_t tot = (size_t)N * (size_t)K;
  const size_t stride = (size_t)gridDim.x * (size_t)blockDim.x;
  for (size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < tot; i += stride) {
    const int n = (int)(i / (size_t)K);
    const int k = (int)(i - (size_t)n * (size_t)K);
    dst[i] = src[(size_t)k * (size_t)ldw + (size_t)(colOff + n)];
  }
#else
  (void)src; (void)dst; (void)K; (void)N; (void)ldw; (void)colOff;
#endif
}

#if LF_DT_F16_UP_SM12
static __global__ void __launch_bounds__(256)
packUpSwiglu2K(const half* __restrict__ src, half* __restrict__ dst, int K, int I) {
#if DTF16_12_DEV
  const size_t tot = (size_t)(2 * I) * (size_t)K;
  const size_t stride = (size_t)gridDim.x * (size_t)blockDim.x;
  const size_t ldw = (size_t)(2 * I);
  for (size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < tot; i += stride) {
    const int r = (int)(i / (size_t)K);
    const int k = (int)(i - (size_t)r * (size_t)K);
    const int blk16 = r >> 5;
    const int br = (r >> 4) & 1;
    const int h = (blk16 << 4) + (r & 15);
    dst[i] = src[(size_t)k * ldw + (size_t)(br * I + h)];
  }
#else
  (void)src; (void)dst; (void)K; (void)I;
#endif
}

static __global__ void __launch_bounds__(256)
packUpSwiglu3K(const half* __restrict__ src, half* __restrict__ dst, int K, int I) {
#if DTF16_12_DEV
  const size_t tot = (size_t)(3 * I) * (size_t)K;
  const size_t stride = (size_t)gridDim.x * (size_t)blockDim.x;
  const size_t ldw = (size_t)(3 * I);
  for (size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < tot; i += stride) {
    const int r = (int)(i / (size_t)K);
    const int k = (int)(i - (size_t)r * (size_t)K);
    const int blk16 = r / 48;
    const int rem = r - blk16 * 48;
    const int br = rem >> 4;
    const int h = (blk16 << 4) + (rem & 15);
    dst[i] = src[(size_t)k * ldw + (size_t)(br * I + h)];
  }
#else
  (void)src; (void)dst; (void)K; (void)I;
#endif
}
#endif

template <int BM, int BN, int BK, int ST>
__host__ __device__ constexpr size_t gemmSmem() {
  return (size_t)(8 * BK) + (size_t)ST * (BM + BN) * BK + 2 * ST * 8;
}

#if LF_DT_F16_WIDE192_SM12
// Only the plain 96/128 x 192 stages need the tight epilogue. The fused
// 3-way epilogue writes just 64 columns and keeps its old pitch and bars.
template <int BM>
__host__ __device__ constexpr size_t wide192Data() {
  constexpr size_t stages = 2u * (BM + 192) * 64;
  constexpr size_t stores = BM * 192u * sizeof(half);
  return stages > stores ? stages : stores;
}
template <int BM>
__host__ __device__ constexpr size_t wide192Smem() {
  return 512 + wide192Data<BM>() + 2 * 2 * 8;
}
static_assert(wide192Smem<96>() == 37408 && wide192Smem<128>() == 49696, "plain WIDE192 storage");
#endif

// BK is in bytes (64 B = 32 FP16 elements, 64B TMA swizzle). Kbytes = 2 * K.
// FUSE: 0 = plain GEMM (BN_OUT = BN), 1 = 2-way SwiGLU (BN_OUT = BN/2, 0-ULP vs diffglu80::upSwiglu80K),
//       2 = 3-way SwiGLU (BN_OUT = BN/3, 0-ULP vs dtF16Gemm12K + swigluK<half, true>).
template <int BM, int BN, int WM_W, int WN_W, int ST, int MINB, int GRP, int FUSE = 0>
static __global__ void __launch_bounds__(WM_W * WN_W * 32, MINB)
dtF16Gemm12K(const __grid_constant__ CUtensorMap tmA, const __grid_constant__ CUtensorMap tmB,
             half* __restrict__ Y, int M, int N, int Kbytes, int ldy, float alpha) {
#if DTF16_12_DEV
  constexpr int BK = 64, KS = 2;
  constexpr int DIV = (FUSE == 0) ? 1 : (FUSE == 1 ? 2 : 3);
  constexpr int NW = WM_W * WN_W, WM = BM / WM_W, WN = BN / WN_W, MT = WM / 16, NT = WN / 8;
  constexpr int WN_OUT = WN / DIV, NT_OUT = NT / DIV, BN_OUT = BN / DIV;
  constexpr int A_BYTES = BM * BK, B_BYTES = BN * BK, STG = A_BYTES + B_BYTES;
#if LF_DT_F16_WIDE192_SM12
  constexpr bool WIDE = FUSE == 0 && BN == 192 && ST == 2 && (BM == 96 || BM == 128);
  constexpr int PITCH = WN_OUT * 2 + (WIDE ? 0 : 16);
  constexpr uint32_t BAR_OFF = WIDE ? (uint32_t)wide192Data<BM>() : (uint32_t)(ST * STG);
#else
  constexpr int PITCH = WN_OUT * 2 + 16;
  constexpr uint32_t BAR_OFF = (uint32_t)(ST * STG);
#endif
  constexpr uint32_t ALIGN = 512u;
  static_assert(NT_OUT % 2 == 0 && WM % 16 == 0 && (FUSE != 2 || WN == 48), "tile/epilogue layout");
  static_assert(NW * WM * PITCH <= BAR_OFF, "epilogue fits in SMEM");
  static_assert(gemmSmem<BM, BN, BK, ST>() <= 50176u, "multi-CTA sm_120/121 SMEM budget");
  extern __shared__ __align__(1024) uint8_t smraw[];
  const uint32_t s0 = su(smraw);
  const uint32_t pad = (ALIGN - (s0 & (ALIGN - 1u))) & (ALIGN - 1u);
  const uint32_t sbase = s0 + pad;
  uint8_t* sg = smraw + pad;
  const uint32_t bars = sbase + BAR_OFF;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp / WN_W, wn = warp % WN_W;
  const int gridM = (M + BM - 1) / BM, gridN = (N + BN_OUT - 1) / BN_OUT;
  const int lin = (int)blockIdx.x;
  const int grpTiles = GRP * gridN;
  const int grpId = lin / grpTiles, grpRem = lin - grpId * grpTiles;
  const int mStart = grpId * GRP, mSpan = min(GRP, gridM - mStart);
  const int bm = mStart + (grpRem % mSpan), bn = grpRem / mSpan;
  const int m0 = bm * BM, n0W = bn * BN, n0Out = bn * BN_OUT;
  const int nk = Kbytes >> 6;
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
    tma2(st + A_BYTES, &tmB, fb, kt << 6, n0W);
  };
  if (tid == 0) {
#pragma unroll
    for (int kt = 0; kt < ST; ++kt) if (kt < nk) issue(kt);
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

  for (int kt = 0; kt < nk; ++kt) {
    const int s = kt % ST;
    if (tid == 0 && kt >= 1 && kt - 1 + ST < nk) {
      mb_wait(bars + 8 * (ST + (kt - 1) % ST), (uint32_t)(((kt - 1) / ST) & 1));
      issue(kt - 1 + ST);
    }
    __syncwarp();
    mb_wait(bars + 8 * s, (uint32_t)((kt / ST) & 1));
    const uint32_t aT = sbase + (uint32_t)(s * STG), bT = aT + A_BYTES;
    uint32_t aReg[2][MT][4], bReg[2][NT][2];
#pragma unroll
    for (int np = 0; np < NT; np += 2) {
      uint32_t r[4]; ldsm4(r, bT + offB(np, 0));
      bReg[0][np][0] = r[0]; bReg[0][np][1] = r[1]; bReg[0][np + 1][0] = r[2]; bReg[0][np + 1][1] = r[3];
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) ldsm4(aReg[0][mt], aT + offA(mt, 0));
#pragma unroll
    for (int kk = 0; kk < KS; ++kk) {
      const int cur = kk & 1, nxt = cur ^ 1;
      if (kk + 1 < KS) {
#pragma unroll
        for (int np = 0; np < NT; np += 2) {
          uint32_t r[4]; ldsm4(r, bT + offB(np, kk + 1));
          bReg[nxt][np][0] = r[0]; bReg[nxt][np][1] = r[1]; bReg[nxt][np + 1][0] = r[2]; bReg[nxt][np + 1][1] = r[3];
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) ldsm4(aReg[nxt][mt], aT + offA(mt, kk + 1));
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) mf16(af[mt][nt], aReg[cur][mt], bReg[cur][nt][0], bReg[cur][nt][1]);
    }
    fence_async_smem();
    __syncwarp();
    if (lane == 0) mb_arrive(bars + 8 * (ST + s));
  }

  constexpr int CPR = WN_OUT / 8;
  const bool scaleAlpha = (FUSE == 0) && (alpha != 1.f);
  uint32_t pk[MT][NT_OUT][2];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT_OUT; ++nt) {
      float x0, y0, x1, y1;
      if constexpr (FUSE == 0) {
        x0 = af[mt][nt][0]; y0 = af[mt][nt][1]; x1 = af[mt][nt][2]; y1 = af[mt][nt][3];
        if (scaleAlpha) { x0 *= alpha; y0 *= alpha; x1 *= alpha; y1 *= alpha; }
      } else if constexpr (FUSE == 1) {
        const int g16 = nt >> 1, sub = nt & 1;
        const float* pa = af[mt][g16 * 4 + sub];
        const float* pb = af[mt][g16 * 4 + 2 + sub];
        const float2 ga0 = __half22float2(__floats2half2_rn(pa[0], pa[1]));
        const float2 gb0 = __half22float2(__floats2half2_rn(pb[0], pb[1]));
        const float2 ga1 = __half22float2(__floats2half2_rn(pa[2], pa[3]));
        const float2 gb1 = __half22float2(__floats2half2_rn(pb[2], pb[3]));
        x0 = ga0.x * sigmApproxH(ga0.x) * gb0.x;
        y0 = ga0.y * sigmApproxH(ga0.y) * gb0.y;
        x1 = ga1.x * sigmApproxH(ga1.x) * gb1.x;
        y1 = ga1.y * sigmApproxH(ga1.y) * gb1.y;
      } else {
        const float* pa = af[mt][nt];
        const float* pb = af[mt][nt + 2];
        const float* pu = af[mt][nt + 4];
        const float2 ga0 = __half22float2(__floats2half2_rn(pa[0], pa[1]));
        const float2 gb0 = __half22float2(__floats2half2_rn(pb[0], pb[1]));
        const float2 gu0 = __half22float2(__floats2half2_rn(pu[0], pu[1]));
        const float2 ga1 = __half22float2(__floats2half2_rn(pa[2], pa[3]));
        const float2 gb1 = __half22float2(__floats2half2_rn(pb[2], pb[3]));
        const float2 gu1 = __half22float2(__floats2half2_rn(pu[2], pu[3]));
        x0 = ga0.x * sigmApproxH(ga0.x) * gb0.x * gu0.x;
        y0 = ga0.y * sigmApproxH(ga0.y) * gb0.y * gu0.y;
        x1 = ga1.x * sigmApproxH(ga1.x) * gb1.x * gu1.x;
        y1 = ga1.y * sigmApproxH(ga1.y) * gb1.y * gu1.y;
      }
      const __half2 h0 = __floats2half2_rn(x0, y0);
      const __half2 h1 = __floats2half2_rn(x1, y1);
      memcpy(&pk[mt][nt][0], &h0, 4);
      memcpy(&pk[mt][nt][1], &h1, 4);
    }
  __syncthreads();
  const uint32_t sw = sbase + (uint32_t)(warp * WM * PITCH);
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int np = 0; np < NT_OUT; np += 2) {
      const int mi = lane >> 3, row = mt * 16 + (mi & 1) * 8 + (lane & 7), cb = (np * 8 + (mi >> 1) * 8) * 2;
      stsm4(sw + (uint32_t)(row * PITCH + cb), pk[mt][np][0], pk[mt][np][1], pk[mt][np + 1][0], pk[mt][np + 1][1]);
    }
  __syncwarp();
  for (int i = lane; i < WM * CPR; i += 32) {
    const int r = i / CPR, c = i % CPR, m = m0 + wm * WM + r, n = n0Out + wn * WN_OUT + c * 8;
    if (m < M && n < N) {
      const uint4 v = *reinterpret_cast<const uint4*>(sg + warp * WM * PITCH + r * PITCH + c * 16);
      *reinterpret_cast<uint4*>(Y + (size_t)m * (size_t)ldy + (size_t)n) = v;
    }
  }
#else
  (void)tmA; (void)tmB; (void)Y; (void)M; (void)N; (void)Kbytes; (void)ldy; (void)alpha;
#endif
}

static constexpr size_t SM_96x96_3C   = gemmSmem<96, 96, 64, 2>();   // 25,120 B (3 CTAs/SM)
static constexpr size_t SM_96x128_2C  = gemmSmem<96, 128, 64, 3>();  // 43,568 B (2 CTAs/SM)
static constexpr size_t SM_64x128_3C  = gemmSmem<64, 128, 64, 2>();  // 25,120 B (3 CTAs/SM)
static constexpr size_t SM_128x128_2C = gemmSmem<128, 128, 64, 3>(); // 49,712 B (2 CTAs/SM)
static constexpr size_t SM_160x128_2C = gemmSmem<160, 128, 64, 2>(); // 37,408 B (2 CTAs/SM)
static constexpr size_t SM_64x192_2C  = gemmSmem<64, 192, 64, 3>();  // 49,712 B (2 CTAs/SM)
static constexpr size_t SM_96x192_2C  = gemmSmem<96, 192, 64, 2>();  // 37,408 B (2 CTAs/SM)
static constexpr size_t SM_128x192_2C = gemmSmem<128, 192, 64, 2>(); // 41,504 B (2 CTAs/SM)
static_assert(SM_96x96_3C <= 33792u && SM_64x128_3C <= 33792u &&
              SM_96x128_2C <= 50176u && SM_128x128_2C <= 50176u &&
              SM_160x128_2C <= 50176u && SM_64x192_2C <= 50176u &&
              SM_96x192_2C <= 50176u && SM_128x192_2C <= 50176u, "sm_120/121 SMEM budget");

static bool encode2D(CUtensorMap* m, const void* p, int Kbytes, int rows, uint32_t boxR,
                     CUtensorMapL2promotion l2p) {
  auto fn = resolveTmaEncoder();
  if (!fn || !p || (((uintptr_t)p) & 15u) != 0 || Kbytes <= 0 || (Kbytes & 63) != 0 || rows <= 0) return false;
  const cuuint64_t dim[2] = {(cuuint64_t)Kbytes, (cuuint64_t)rows}, st[1] = {(cuuint64_t)Kbytes};
  const cuuint32_t box[2] = {64u, boxR}, es[2] = {1u, 1u};
  return fn(m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(p), dim, st, box, es,
            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
            l2p, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

template <class Fn>
static bool prepKernel(Fn k, size_t smem) {
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, k) != cudaSuccess ||
      cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

static constexpr int kMaxDevs = 64;
// Per-device readiness bitmask: 0=uninit, -1=stock unavailable,
// bit 1=stock tiles ok, bit 2=BN192 ok, bit 4=UP ok, bit 8=UP failed, bit 16=plain WIDE192 ok.
static std::atomic<int> sMaskCache[kMaxDevs]{};

static int currentDeviceIdx() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevs) {
    (void)cudaGetLastError();
    return -1;
  }
  return dev;
}

static bool mulSizeOk(size_t a, size_t b, size_t& out) {
  if (a == 0 || b == 0) { out = 0; return true; }
  if (a > SIZE_MAX / b) return false;
  out = a * b;
  return true;
}

static bool rangesOverlap(const void* a, size_t aBytes, const void* b, size_t bBytes) {
  if (aBytes == 0 || bBytes == 0) return false;
  const uintptr_t a0 = (uintptr_t)a, b0 = (uintptr_t)b;
  if (a0 > UINTPTR_MAX - aBytes || b0 > UINTPTR_MAX - bBytes) return true;
  const uintptr_t a1 = a0 + aBytes, b1 = b0 + bBytes;
  return a0 < b1 && b0 < a1;
}

static int initBaseMask(int dev) {
  const int cur = sMaskCache[dev].load(std::memory_order_acquire);
  if (cur != 0) return cur;
  RelaxedCaptureGuard capGuard;
  cudaFuncAttributes p{};
  if (cudaFuncGetAttributes(&p, dtf16_12ProbeK) != cudaSuccess || p.maxThreadsPerBlock != 32 ||
      (p.ptxVersion != 120 && p.ptxVersion != 121)) {
    (void)cudaGetLastError();
    sMaskCache[dev].store(-1, std::memory_order_release);
    return -1;
  }
  if (!resolveTmaEncoder() || deviceSmCount() <= 0 ||
      !prepKernel(dtF16Gemm12K<96, 96, 2, 2, 2, 3, 4, 0>, SM_96x96_3C) ||
      !prepKernel(dtF16Gemm12K<96, 128, 2, 4, 3, 2, 4, 0>, SM_96x128_2C) ||
      !prepKernel(dtF16Gemm12K<64, 128, 2, 2, 2, 3, 4, 0>, SM_64x128_3C) ||
      !prepKernel(dtF16Gemm12K<128, 128, 2, 4, 3, 2, 4, 0>, SM_128x128_2C)) {
    (void)cudaGetLastError();
    sMaskCache[dev].store(-1, std::memory_order_release);
    return -1;
  }
  int mask = 1;
#if LF_DT_F16_BN192_SM12
  if (bn192RuntimeOn()) {
    if (prepKernel(dtF16Gemm12K<64, 192, 2, 4, 3, 2, 4, 0>, SM_64x192_2C)) mask |= 2;
    else (void)cudaGetLastError();
  }
#endif
#if LF_DT_F16_WIDE192_SM12
  if (wide192Card(deviceSmCount()) &&
      prepKernel(dtF16Gemm12K<96, 192, 2, 4, 2, 2, 4, 0>, wide192Smem<96>()) &&
      prepKernel(dtF16Gemm12K<128, 192, 2, 4, 2, 1, 4, 0>, wide192Smem<128>())) mask |= 16;
#endif
  int expected = 0;
  if (!sMaskCache[dev].compare_exchange_strong(expected, mask, std::memory_order_acq_rel)) {
    return (expected > 0) ? (sMaskCache[dev].fetch_or(mask, std::memory_order_acq_rel) | mask) : expected;
  }
  return mask;
}

bool ready() {
  const int dev = currentDeviceIdx();
  if (dev < 0) return false;
  const int mask = initBaseMask(dev);
  return mask > 0 && (mask & 1) != 0;
}

#if LF_DT_F16_BN192_SM12
bool bn192Ready() {
  if (!bn192RuntimeOn()) return false;
  const int dev = currentDeviceIdx();
  if (dev < 0) return false;
  const int mask = sMaskCache[dev].load(std::memory_order_acquire);
  return mask > 0 && (mask & 2) != 0;
}
#endif

#if LF_DT_F16_UP_SM12
bool readyUp() {
  if (!upRuntimeOn()) return false;
  const int dev = currentDeviceIdx();
  if (dev < 0) return false;
  const int base = initBaseMask(dev);
  if (base <= 0 || (base & 1) == 0) return false;
  if (base & 4) return true;
  if (base & 8) return false;
  RelaxedCaptureGuard capGuard;
  const bool ok =
      prepKernel(dtF16Gemm12K<64, 128, 2, 2, 2, 3, 4, 1>, SM_64x128_3C) &&
      prepKernel(dtF16Gemm12K<96, 128, 2, 4, 3, 2, 4, 1>, SM_96x128_2C) &&
      prepKernel(dtF16Gemm12K<128, 128, 2, 4, 3, 2, 4, 1>, SM_128x128_2C) &&
      prepKernel(dtF16Gemm12K<160, 128, 2, 4, 2, 2, 4, 1>, SM_160x128_2C) &&
      prepKernel(dtF16Gemm12K<96, 96, 2, 2, 2, 3, 4, 2>, SM_96x96_3C) &&
      prepKernel(dtF16Gemm12K<64, 192, 2, 4, 3, 2, 4, 2>, SM_64x192_2C) &&
      prepKernel(dtF16Gemm12K<96, 192, 2, 4, 2, 2, 4, 2>, SM_96x192_2C) &&
      prepKernel(dtF16Gemm12K<128, 192, 2, 4, 2, 2, 4, 2>, SM_128x192_2C);
  if (!ok) (void)cudaGetLastError();
  sMaskCache[dev].fetch_or(ok ? 4 : 8, std::memory_order_acq_rel);
  return ok;
}
#endif

void packWeightSlice(const half* wInOut, half* wtOut, int K, int N, int ldw, int colOff, cudaStream_t stream) {
  if (!wInOut || !wtOut || K <= 0 || N <= 0 || ldw < colOff + N || colOff < 0) return;
  const size_t tot = (size_t)N * (size_t)K;
  const unsigned grid = (unsigned)((tot + 255u) / 256u > 65535u ? 65535u : (tot + 255u) / 256u);
  packSliceK<<<grid, 256, 0, stream>>>(wInOut, wtOut, K, N, ldw, colOff);
}

#if LF_DT_F16_UP_SM12
void packUpSwiglu2(const half* wInOut, half* wtOut, int K, int I, cudaStream_t stream) {
  if (!wInOut || !wtOut || K <= 0 || I <= 0 || (I & 15) != 0) return;
  const size_t tot = (size_t)(2 * I) * (size_t)K;
  const unsigned grid = (unsigned)((tot + 255u) / 256u > 65535u ? 65535u : (tot + 255u) / 256u);
  packUpSwiglu2K<<<grid, 256, 0, stream>>>(wInOut, wtOut, K, I);
}

void packUpSwiglu3(const half* wInOut, half* wtOut, int K, int I, cudaStream_t stream) {
  if (!wInOut || !wtOut || K <= 0 || I <= 0 || (I & 15) != 0) return;
  const size_t tot = (size_t)(3 * I) * (size_t)K;
  const unsigned grid = (unsigned)((tot + 255u) / 256u > 65535u ? 65535u : (tot + 255u) / 256u);
  packUpSwiglu3K<<<grid, 256, 0, stream>>>(wInOut, wtOut, K, I);
}
#endif

static int waveCost2(int sms, int tiles, int w1, int w2) {
  const int slots = sms * 2;
  const int full = tiles / slots, rem = tiles - full * slots;
  const int tail = (rem == 0) ? 0 : (rem <= sms ? w1 : w2);
  return full * w2 + tail;
}

static int waveCost3(int sms, int tiles, int w1, int w2, int w3) {
  const int slots = sms * 3;
  const int full = tiles / slots, rem = tiles - full * slots;
  const int tail = (rem == 0) ? 0 : (rem <= sms ? w1 : (rem <= 2 * sms ? w2 : w3));
  return full * w3 + tail;
}

#if LF_DT_F16_WIDE192_SM12
bool wide192Ready() {
  const int dev = currentDeviceIdx();
  if (dev < 0) return false;
  const int mask = sMaskCache[dev].load(std::memory_order_acquire);
  return mask > 0 && (mask & 16) != 0;
}

int launchWide192(const half* X, const half* Wt, half* Y, int M, int N, int K, int ldy,
                  float alpha, cudaStream_t stream) {
  const int bm = wide192Tile(M, N, K, ldy, deviceSmCount());
  if (!bm || !wide192Ready() || !X || !Wt || !Y ||
      (((uintptr_t)X | (uintptr_t)Wt | (uintptr_t)Y) & 15u)) return 0;
  // The selector bounds all dimensions, including M <= 8192.
  const size_t yBytes = ((size_t)(M - 1) * ldy + N) * sizeof(half);
  if (rangesOverlap(Y, yBytes, X, (size_t)M * K * sizeof(half)) ||
      rangesOverlap(Y, yBytes, Wt, (size_t)N * K * sizeof(half))) return 0;
  CUtensorMap tmA{}, tmB{};
  const int Kbytes = K * 2;
  if (!encode2D(&tmA, X, Kbytes, M, (unsigned)bm, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
      !encode2D(&tmB, Wt, Kbytes, N, 192u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B)) return 0;
  const unsigned tiles = (unsigned)((M + bm - 1) / bm * (N / 192));
  if (bm == 96)
    dtF16Gemm12K<96, 192, 2, 4, 2, 2, 4, 0><<<tiles, 256, wide192Smem<96>(), stream>>>(
        tmA, tmB, Y, M, N, Kbytes, ldy, alpha);
  else
    dtF16Gemm12K<128, 192, 2, 4, 2, 1, 4, 0><<<tiles, 256, wide192Smem<128>(), stream>>>(
        tmA, tmB, Y, M, N, Kbytes, ldy, alpha);
  return bm;
}
#endif

bool launchGemm(const half* X, const half* Wt, half* Y, int M, int N, int K, int ldy, float alpha, cudaStream_t stream) {
  if (!X || !Wt || !Y || M <= 0 || N <= 0 || K <= 0 || K > (INT_MAX / 2) || (K & 31) != 0 || (N & 7) != 0 ||
      ldy < N || (ldy & 7) != 0 || ((((uintptr_t)X | (uintptr_t)Wt | (uintptr_t)Y) & 15u) != 0))
    return false;
  size_t xBytes = 0, wBytes = 0, ySpan = 0, yBytes = 0;
  if (!mulSizeOk((size_t)M, (size_t)K * sizeof(half), xBytes) ||
      !mulSizeOk((size_t)N, (size_t)K * sizeof(half), wBytes) ||
      !mulSizeOk((size_t)(M - 1), (size_t)ldy, ySpan) ||
      ySpan > SIZE_MAX - (size_t)N ||
      !mulSizeOk(ySpan + (size_t)N, sizeof(half), yBytes) ||
      rangesOverlap(Y, yBytes, X, xBytes) || rangesOverlap(Y, yBytes, Wt, wBytes))
    return false;
  const int sms = deviceSmCount();
  if (sms <= 0) return false;

  const int t2 = ((M + 63) / 64) * ((N + 127) / 128);
  // Under-filled grids (< 2/3 of SMs, e.g. NS=1) are faster on cuBLAS Split-K.
  if (t2 < (sms * 2) / 3) return false;

  const int t0 = ((M + 95) / 96) * ((N + 95) / 96);
  const int t1 = ((M + 95) / 96) * ((N + 127) / 128);
  const int t3 = ((M + 127) / 128) * ((N + 127) / 128);

#if LF_DT_F16_WAVE12
  // Recalibrated sm_120a wave costs (ST=2 3-CTA 64x128/96x96 vs ST=3 2-CTA 96x128/128x128;
  // upstream commits 9abde05a4 / 9d9e84e89), gated to high-SM sm_120 (sms >= 170: RTX 5090 /
  // PRO 6000); sms == 70 and 148 keep stock weights.
  const bool wave12 = (sms >= 170);
  const int c0 = wave12 ? waveCost3(sms, t0, 155, 240, 340) : waveCost3(sms, t0, 155, 238, 318);
  const int c1 = wave12 ? waveCost2(sms, t1, 150, 260)      : waveCost2(sms, t1, 150, 285);
  const int c2 = wave12 ? waveCost3(sms, t2, 145, 215, 335) : waveCost3(sms, t2, 135, 205, 280);
  const int c3 = wave12 ? waveCost2(sms, t3, 185, 315)      : waveCost2(sms, t3, 198, 373);
#else
  const int c0 = waveCost3(sms, t0, 155, 238, 318);
  const int c1 = waveCost2(sms, t1, 150, 285);
  const int c2 = waveCost3(sms, t2, 135, 205, 280);
  const int c3 = waveCost2(sms, t3, 198, 373);
#endif

  int pick = 0, best = c0;
  if (c1 < best) { pick = 1; best = c1; }
  if (c2 < best) { pick = 2; best = c2; }
  if (c3 < best) { pick = 3; best = c3; }
#if LF_DT_F16_BN192_SM12
  // 64x192 2-CTA ST=3 wave costs (170, 305) measured on NVIDIA RTX PRO 6000 Blackwell Server
  // (sm_120a, 188 SMs, 300 W SW cap, CUDA 12.9.86) on M=1000..5000, N=768/1536/3072/4608, K=768
  // relative to the existing upstream wave12 scale (150/260 for 96x128, 185/315 for 128x128).
  int t4 = 0;
  if (bn192Ready() && sms >= 170 && N >= 192 && (N % 192) == 0) {
    t4 = ((M + 63) / 64) * (N / 192);
    const int c4 = waveCost2(sms, t4, 170, 305);
    if (c4 < best) { pick = 4; best = c4; }
  }
#endif
  // (GB10, 48 SMs: 128x128 2-CTA tiles beat the stock wave-cost choice on every measured
  //  diffusion layout; retain the stock choice when that grid is under-filled)
  if (sms <= 48 && t3 >= (sms * 2) / 3) pick = 3;

  const int Kbytes = 2 * K;
  CUtensorMap tmA, tmB;
  if (pick == 0) {
    if (!encode2D(&tmA, X, Kbytes, M, 96u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
        !encode2D(&tmB, Wt, Kbytes, N, 96u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B))
      return false;
    dtF16Gemm12K<96, 96, 2, 2, 2, 3, 4, 0><<<(unsigned)t0, 128, SM_96x96_3C, stream>>>(
        tmA, tmB, Y, M, N, Kbytes, ldy, alpha);
  } else if (pick == 1) {
    if (!encode2D(&tmA, X, Kbytes, M, 96u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
        !encode2D(&tmB, Wt, Kbytes, N, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B))
      return false;
    dtF16Gemm12K<96, 128, 2, 4, 3, 2, 4, 0><<<(unsigned)t1, 256, SM_96x128_2C, stream>>>(
        tmA, tmB, Y, M, N, Kbytes, ldy, alpha);
  } else if (pick == 2) {
    if (!encode2D(&tmA, X, Kbytes, M, 64u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
        !encode2D(&tmB, Wt, Kbytes, N, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B))
      return false;
    dtF16Gemm12K<64, 128, 2, 2, 2, 3, 4, 0><<<(unsigned)t2, 128, SM_64x128_3C, stream>>>(
        tmA, tmB, Y, M, N, Kbytes, ldy, alpha);
  } else if (pick == 3) {
    if (!encode2D(&tmA, X, Kbytes, M, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
        !encode2D(&tmB, Wt, Kbytes, N, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B))
      return false;
    dtF16Gemm12K<128, 128, 2, 4, 3, 2, 4, 0><<<(unsigned)t3, 256, SM_128x128_2C, stream>>>(
        tmA, tmB, Y, M, N, Kbytes, ldy, alpha);
#if LF_DT_F16_BN192_SM12
  } else {
    if (!encode2D(&tmA, X, Kbytes, M, 64u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
        !encode2D(&tmB, Wt, Kbytes, N, 192u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B))
      return false;
    dtF16Gemm12K<64, 192, 2, 4, 3, 2, 4, 0><<<(unsigned)t4, 256, SM_64x192_2C, stream>>>(
        tmA, tmB, Y, M, N, Kbytes, ldy, alpha);
#endif
  }
  return true;
}

#if LF_DT_F16_UP_SM12
bool launchUpSwiglu2(const half* X, const half* Wt, half* Y, int M, int I, int K, cudaStream_t stream) {
  if (!X || !Wt || !Y || M <= 0 || I < 64 || I > (INT_MAX / 2) || K <= 0 || K > (INT_MAX / 2) ||
      (K & 31) != 0 || (I & 63) != 0 ||
      ((((uintptr_t)X | (uintptr_t)Wt | (uintptr_t)Y) & 15u) != 0))
    return false;
  size_t xBytes = 0, wBytes = 0, yBytes = 0;
  if (!mulSizeOk((size_t)M, (size_t)K * sizeof(half), xBytes) ||
      !mulSizeOk((size_t)(2 * I), (size_t)K * sizeof(half), wBytes) ||
      !mulSizeOk((size_t)M, (size_t)I * sizeof(half), yBytes) ||
      rangesOverlap(Y, yBytes, X, xBytes) || rangesOverlap(Y, yBytes, Wt, wBytes))
    return false;
  const int sms = deviceSmCount();
  if (sms <= 0) return false;
  const int nTiles = I / 64;
  const int t0 = ((M + 63) / 64) * nTiles;
  if (t0 < (sms * 2) / 3) return false;
  const int t1 = ((M + 95) / 96) * nTiles;
  const int t2 = ((M + 127) / 128) * nTiles;
  const int t3 = ((M + 159) / 160) * nTiles;
  // 2-way fused SwiGLU inherits upstream wave12 tile costs (64x128/96x128/128x128); 160x128 ST=2
  // costs (200, 370) measured on RTX PRO 6000 (188 SMs, 300 W SW cap, CUDA 12.9.86) at I=1536, K=768.
  const bool wave12 = (sms >= 170);
  const int c0 = wave12 ? waveCost3(sms, t0, 145, 215, 335) : waveCost3(sms, t0, 135, 205, 280);
  const int c1 = wave12 ? waveCost2(sms, t1, 150, 260)      : waveCost2(sms, t1, 150, 285);
  const int c2 = wave12 ? waveCost2(sms, t2, 185, 315)      : waveCost2(sms, t2, 198, 373);
  int pick = 0, best = c0;
  if (c1 < best) { pick = 1; best = c1; }
  if (c2 < best) { pick = 2; best = c2; }
  if (wave12) {
    const int c3 = waveCost2(sms, t3, 200, 370);
    if (c3 < best) { pick = 3; best = c3; }
  }
  if (sms <= 48 && t2 >= (sms * 2) / 3) pick = 2;

  const int Kbytes = 2 * K;
  CUtensorMap tmA, tmB;
  if (pick == 0) {
    if (!encode2D(&tmA, X, Kbytes, M, 64u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
        !encode2D(&tmB, Wt, Kbytes, 2 * I, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B))
      return false;
    dtF16Gemm12K<64, 128, 2, 2, 2, 3, 4, 1><<<(unsigned)t0, 128, SM_64x128_3C, stream>>>(
        tmA, tmB, Y, M, I, Kbytes, I, 1.f);
  } else if (pick == 1) {
    if (!encode2D(&tmA, X, Kbytes, M, 96u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
        !encode2D(&tmB, Wt, Kbytes, 2 * I, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B))
      return false;
    dtF16Gemm12K<96, 128, 2, 4, 3, 2, 4, 1><<<(unsigned)t1, 256, SM_96x128_2C, stream>>>(
        tmA, tmB, Y, M, I, Kbytes, I, 1.f);
  } else if (pick == 2) {
    if (!encode2D(&tmA, X, Kbytes, M, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
        !encode2D(&tmB, Wt, Kbytes, 2 * I, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B))
      return false;
    dtF16Gemm12K<128, 128, 2, 4, 3, 2, 4, 1><<<(unsigned)t2, 256, SM_128x128_2C, stream>>>(
        tmA, tmB, Y, M, I, Kbytes, I, 1.f);
  } else {
    if (!encode2D(&tmA, X, Kbytes, M, 160u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
        !encode2D(&tmB, Wt, Kbytes, 2 * I, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B))
      return false;
    dtF16Gemm12K<160, 128, 2, 4, 2, 2, 4, 1><<<(unsigned)t3, 256, SM_160x128_2C, stream>>>(
        tmA, tmB, Y, M, I, Kbytes, I, 1.f);
  }
  return true;
}

bool launchUpSwiglu3(const half* X, const half* Wt, half* Y, int M, int I, int K, cudaStream_t stream) {
  if (!X || !Wt || !Y || M <= 0 || I < 32 || I > (INT_MAX / 3) || K <= 0 || K > (INT_MAX / 2) ||
      (K & 31) != 0 || (I & 31) != 0 ||
      ((((uintptr_t)X | (uintptr_t)Wt | (uintptr_t)Y) & 15u) != 0))
    return false;
  size_t xBytes = 0, wBytes = 0, yBytes = 0;
  if (!mulSizeOk((size_t)M, (size_t)K * sizeof(half), xBytes) ||
      !mulSizeOk((size_t)(3 * I), (size_t)K * sizeof(half), wBytes) ||
      !mulSizeOk((size_t)M, (size_t)I * sizeof(half), yBytes) ||
      rangesOverlap(Y, yBytes, X, xBytes) || rangesOverlap(Y, yBytes, Wt, wBytes))
    return false;
  const int sms = deviceSmCount();
  if (sms <= 0) return false;
  const int t0 = ((M + 95) / 96) * (I / 32);
  if (t0 < (sms * 2) / 3) return false;
  // 3-way fused SwiGLU (Boltz-2) tile costs (96x96 3C vs 64/96/128x192 2C) measured on
  // NVIDIA RTX PRO 6000 Blackwell Server (188 SMs, 300 W SW cap, CUDA 12.9.86) at M=1000..5000,
  // I=1536 (N=4608), K=768 on the same relative unit scale as upstream wave12.
  int pick = 0, best = waveCost3(sms, t0, 150, 235, 340);
  int t1 = 0, t2 = 0, t3 = 0;
  if ((I & 63) == 0) {
    const int n64 = I / 64;
    t1 = ((M + 63) / 64) * n64;
    t2 = ((M + 95) / 96) * n64;
    t3 = ((M + 127) / 128) * n64;
    const int c1 = waveCost2(sms, t1, 170, 290);
    const int c2 = waveCost2(sms, t2, 200, 355);
    const int c3 = waveCost2(sms, t3, 265, 465);
    if (c1 < best) { pick = 1; best = c1; }
    if (c2 < best) { pick = 2; best = c2; }
    if (c3 < best) { pick = 3; best = c3; }
  }
  const int Kbytes = 2 * K;
  CUtensorMap tmA, tmB;
  if (pick == 0) {
    if (!encode2D(&tmA, X, Kbytes, M, 96u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
        !encode2D(&tmB, Wt, Kbytes, 3 * I, 96u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B))
      return false;
    dtF16Gemm12K<96, 96, 2, 2, 2, 3, 4, 2><<<(unsigned)t0, 128, SM_96x96_3C, stream>>>(
        tmA, tmB, Y, M, I, Kbytes, I, 1.f);
  } else if (pick == 1) {
    if (!encode2D(&tmA, X, Kbytes, M, 64u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
        !encode2D(&tmB, Wt, Kbytes, 3 * I, 192u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B))
      return false;
    dtF16Gemm12K<64, 192, 2, 4, 3, 2, 4, 2><<<(unsigned)t1, 256, SM_64x192_2C, stream>>>(
        tmA, tmB, Y, M, I, Kbytes, I, 1.f);
  } else if (pick == 2) {
    if (!encode2D(&tmA, X, Kbytes, M, 96u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
        !encode2D(&tmB, Wt, Kbytes, 3 * I, 192u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B))
      return false;
    dtF16Gemm12K<96, 192, 2, 4, 2, 2, 4, 2><<<(unsigned)t2, 256, SM_96x192_2C, stream>>>(
        tmA, tmB, Y, M, I, Kbytes, I, 1.f);
  } else {
    if (!encode2D(&tmA, X, Kbytes, M, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
        !encode2D(&tmB, Wt, Kbytes, 3 * I, 192u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B))
      return false;
    dtF16Gemm12K<128, 192, 2, 4, 2, 2, 4, 2><<<(unsigned)t3, 256, SM_128x192_2C, stream>>>(
        tmA, tmB, Y, M, I, Kbytes, I, 1.f);
  }
  return true;
}
#endif

}  // namespace dtf16_12
#endif
