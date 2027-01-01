// mx8glu3_12_tu.cu - Blackwell (sm_120a / sm_121a) 2-CTA/SM 49.7 KB 0-ULP bit-exact fused
// 3-way Up+SwiGLU+MXFP8-Quant kernel for up-gated diffusion FFNs (Boltz-2).
// Guarded strictly by #if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
// so multi-arch builds (sm_75..121a + compute_100) compile with 0 warnings and 0 B spills.
// Zero -lcuda dependency (runtime cuTensorMapEncodeTiled via cudaGetDriverEntryPointByVersion).
#include "mx8glu3_12.h"
#if LF_MX8_GLU3_SM12
#include <cuda.h>
#include <cuda_fp8.h>
#include <atomic>
#include <cmath>
#include <cstring>
#include <type_traits>
#include "mx8upgrid12.cuh"

namespace mx8glu3_12 {

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
#define MX8GLU3_DEV 1
static __global__ void __launch_bounds__(32) mx8glu3ProbeK() {}
#else
#define MX8GLU3_DEV 0
static __global__ void mx8glu3ProbeK() {}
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

#if LF_MX8_GLU3_TILES_SM12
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

#if MX8GLU3_DEV
__device__ __forceinline__ uint32_t e4x2(float a, float b) {
  return (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ float sigmH(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return fmaf(0.5f, t, 0.5f);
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
template <int BID>
__device__ __forceinline__ void mx8(float* c, const uint32_t* a, uint32_t b0, uint32_t b1,
                                    uint32_t sa, uint32_t sb) {
  asm("mma.sync.aligned.block_scale.m16n8k32.row.col.kind::mxf8f6f4.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%12,0}, %11, {%12,0};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
        "r"(sa), "r"(sb), "n"(BID));
}
#endif

// One-time KITE-safe 3-way Up weight packer: W1[inK, 3*I] -> 96-row blocks [32 a, 32 b, 32 u].
static __global__ void __launch_bounds__(256)
quantUpSwiglu3WK(const half* w1, uint8_t* w8, uint32_t* sfW, int inK, int I, int Np, unsigned* ovf) {
#if MX8GLU3_DEV
  const int nk128 = inK >> 7;
  const int outN = 3 * I;
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= Np * nk128) return;
  const int r = idx / nk128, kb = idx - r * nk128;
  if (r >= outN) {
    sfW[(size_t)kb * Np + r] = 0x7F7F7F7Fu;
    return;
  }
  const int blk = r / 192;
  const int rem192 = r - blk * 192;
  const int wn = rem192 / 96;
  const int rem96 = rem192 - wn * 96;
  const int part = rem96 >> 5;  // 0=a, 1=b, 2=u
  const int h = blk * 64 + wn * 32 + (rem96 & 31);
  const int srcCol = part * I + h;
  uint32_t word = 0u;
  bool bad = false;
  for (int sub = 0; sub < 4; ++sub) {
    const int k0 = kb * 128 + sub * 32;
    float am = 0.f;
    bool subBad = false;
    for (int i = 0; i < 32; ++i) {
      const half hv = w1[(size_t)(k0 + i) * outN + srcCol];
      unsigned short hu;
      memcpy(&hu, &hv, 2);
      if ((hu & 0x7C00u) == 0x7C00u) subBad = true;
      am = fmaxf(am, fabsf(__half2float(hv)));
    }
    bad |= subBad;
    const uint32_t code = subBad ? 0xFFu : ue8m0Of(am);
    const float inv = subBad ? 0.f : ue8m0Inv(code);
    for (int i = 0; i < 32; ++i) {
      const half hv = w1[(size_t)(k0 + i) * outN + srcCol];
      unsigned short hu;
      memcpy(&hu, &hv, 2);
      w8[(size_t)r * inK + k0 + i] = ((hu & 0x7C00u) == 0x7C00u)
          ? 0x7Fu
          : (uint8_t)__nv_cvt_float_to_fp8(__half2float(hv) * inv, __NV_SATFINITE, __NV_E4M3);
    }
    word |= (code << (sub * 8));
  }
  if (bad && ovf) atomicExch(ovf, 1u);
  sfW[(size_t)kb * Np + r] = word;
#else
  (void)w1; (void)w8; (void)sfW; (void)inK; (void)I; (void)Np; (void)ovf;
#endif
}

template <int BM, int BN, int BK, int ST>
__host__ __device__ constexpr size_t glu3Smem() {
  return (size_t)(8 * BK) + (size_t)ST * (BM + BN) * BK + 2 * ST * 8;
}

// 2-CTA/SM 49.7 KB Fused 3-way Up + FP16-exact SwiGLU + Per-32 UE8M0 MXFP8 Quantizer (64x192 ST3).
// 0-ULP bit-exact to stock mx8df12(W1) + swigluK<half, true> + mx8df12::quantF16K.
template <int GRP>
static __global__ void __launch_bounds__(128, 2)
mx8UpSwiglu3K(const __grid_constant__ CUtensorMap tmA, const __grid_constant__ CUtensorMap tmB,
              const uint32_t* sfA, const uint32_t* sfB,
              uint8_t* G8, uint32_t* sfG,
              int M, int I, int K, int Mp, int Np, unsigned* ovf) {
#if MX8GLU3_DEV
  constexpr int BM = 64, BN = 192, BK = 64, ST = 3, NW = 4, WM = 32, WN = 96, MT = 2, NT = 12;
  constexpr int A_BYTES = BM * BK, B_BYTES = BN * BK, STG = A_BYTES + B_BYTES;
  constexpr int EPITCH = 48;
  constexpr uint32_t ALIGN = 512u;
  static_assert(glu3Smem<BM, BN, BK, ST>() <= 50176u, "2-CTA sm_120/121 SMEM budget");
  static_assert(NW * WM * EPITCH + BM * 2 <= ST * STG, "epilogue fits in SMEM");
  extern __shared__ __align__(1024) uint8_t smraw[];
  const uint32_t s0 = su(smraw);
  const uint32_t pad = (ALIGN - (s0 & (ALIGN - 1u))) & (ALIGN - 1u);
  const uint32_t sbase = s0 + pad;
  uint8_t* sg = smraw + pad;
  const uint32_t bars = sbase + (uint32_t)(ST * STG);
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;
  const int gridM = mx8upgrid::rows<3, BM>(M, Mp), gridN = I / 64;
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

  auto roundF16Pair = [](float x, float y, bool& nf) -> float2 {
    const __half2 h = __floats2half2_rn(x, y);
    uint32_t u;
    memcpy(&u, &h, 4);
    nf |= ((u & 0x7C00u) == 0x7C00u) || ((u & 0x7C000000u) == 0x7C000000u);
    return __half22float2(h);
  };

#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    float mlo = 0.f, mhi = 0.f;
    bool nfLo = false, nfHi = false;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      // Match stock mx8df12(W1 -> half wide) + swigluK<half, true>(wide -> half gated) + quantF16K bit-for-bit.
      const float2 a0 = roundF16Pair(af[mt][k][0],     af[mt][k][1],     nfLo);
      const float2 b0 = roundF16Pair(af[mt][k + 4][0], af[mt][k + 4][1], nfLo);
      const float2 u0 = roundF16Pair(af[mt][k + 8][0], af[mt][k + 8][1], nfLo);
      const float2 g0 = roundF16Pair((a0.x * sigmH(a0.x) * b0.x) * u0.x,
                                     (a0.y * sigmH(a0.y) * b0.y) * u0.y, nfLo);
      const float2 a1 = roundF16Pair(af[mt][k][2],     af[mt][k][3],     nfHi);
      const float2 b1 = roundF16Pair(af[mt][k + 4][2], af[mt][k + 4][3], nfHi);
      const float2 u1 = roundF16Pair(af[mt][k + 8][2], af[mt][k + 8][3], nfHi);
      const float2 g1 = roundF16Pair((a1.x * sigmH(a1.x) * b1.x) * u1.x,
                                     (a1.y * sigmH(a1.y) * b1.y) * u1.y, nfHi);
      af[mt][k][0] = g0.x; af[mt][k][1] = g0.y; af[mt][k][2] = g1.x; af[mt][k][3] = g1.y;
      mlo = fmaxf(mlo, fmaxf(fabsf(g0.x), fabsf(g0.y)));
      mhi = fmaxf(mhi, fmaxf(fabsf(g1.x), fabsf(g1.y)));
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
  mx8upgrid::finish<3, BM>(sfG16, bn, m0, M, Mp);
#else
  (void)tmA; (void)tmB; (void)sfA; (void)sfB; (void)G8; (void)sfG; (void)M; (void)I; (void)K; (void)Mp; (void)Np; (void)ovf;
#endif
}

static constexpr size_t SM_64x192 = glu3Smem<64, 192, 64, 3>();  // 49,712 B (2 CTAs/SM)
static_assert(SM_64x192 <= 50176u, "2-CTA sm_120/121 SMEM budget");

#if LF_MX8_GLU3_TILES_SM12
// 2-CTA/SM ST=2 BM=96 (37,408 B) and BM=128 (41,504 B) variants for sms >= 170 wave reduction.
// 0-ULP bit-exact to mx8UpSwiglu3K<4>, zero weight-packing changes, 0 B stack/spills.
template <int BM, int ST, int GRP>
static __global__ void __launch_bounds__(128, 2)
mx8UpSwiglu3BMK(const __grid_constant__ CUtensorMap tmA, const __grid_constant__ CUtensorMap tmB,
                const uint32_t* sfA, const uint32_t* sfB,
                uint8_t* G8, uint32_t* sfG,
                int M, int I, int K, int Mp, int Np, unsigned* ovf) {
#if MX8GLU3_DEV
  constexpr int BN = 192, BK = 64, NW = 4, WM = BM / 2, WN = 96, MT = WM / 16, NT = 12;
  constexpr int A_BYTES = BM * BK, B_BYTES = BN * BK, STG = A_BYTES + B_BYTES;
  constexpr int EPITCH = 48;
  constexpr uint32_t ALIGN = 512u;
  static_assert(BM % 32 == 0, "BM multiple of 32");
  static_assert(glu3Smem<BM, BN, BK, ST>() <= 50176u, "2-CTA sm_120/121 SMEM budget");
  static_assert(NW * WM * EPITCH + BM * 2 <= ST * STG, "epilogue fits in SMEM");
  extern __shared__ __align__(1024) uint8_t smraw[];
  const uint32_t s0 = su(smraw);
  const uint32_t pad = (ALIGN - (s0 & (ALIGN - 1u))) & (ALIGN - 1u);
  const uint32_t sbase = s0 + pad;
  uint8_t* sg = smraw + pad;
  const uint32_t bars = sbase + (uint32_t)(ST * STG);
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;
  const int gridM = mx8upgrid::rows<3, BM>(M, Mp), gridN = I / 64;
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
    uint32_t a0[MT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) ldsm4(a0[mt], aT + offA(mt, 0));
#pragma unroll
    for (int np = 0; np < NT; np += 2) {
      uint32_t r[4]; ldsm4(r, bT + offB(np, 0));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        mx8<B0>(af[mt][np],     a0[mt], r[0], r[1], sA[mt], sB[np]);
        mx8<B0>(af[mt][np + 1], a0[mt], r[2], r[3], sA[mt], sB[np + 1]);
      }
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) ldsm4(a0[mt], aT + offA(mt, 1));
#pragma unroll
    for (int np = 0; np < NT; np += 2) {
      uint32_t r[4]; ldsm4(r, bT + offB(np, 1));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        mx8<B1>(af[mt][np],     a0[mt], r[0], r[1], sA[mt], sB[np]);
        mx8<B1>(af[mt][np + 1], a0[mt], r[2], r[3], sA[mt], sB[np + 1]);
      }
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

  auto roundF16Pair = [](float x, float y, bool& nf) -> float2 {
    const __half2 h = __floats2half2_rn(x, y);
    uint32_t u;
    memcpy(&u, &h, 4);
    nf |= ((u & 0x7C00u) == 0x7C00u) || ((u & 0x7C000000u) == 0x7C000000u);
    return __half22float2(h);
  };

#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    float mlo = 0.f, mhi = 0.f;
    bool nfLo = false, nfHi = false;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 a0 = roundF16Pair(af[mt][k][0],     af[mt][k][1],     nfLo);
      const float2 b0 = roundF16Pair(af[mt][k + 4][0], af[mt][k + 4][1], nfLo);
      const float2 u0 = roundF16Pair(af[mt][k + 8][0], af[mt][k + 8][1], nfLo);
      const float2 g0 = roundF16Pair((a0.x * sigmH(a0.x) * b0.x) * u0.x,
                                     (a0.y * sigmH(a0.y) * b0.y) * u0.y, nfLo);
      const float2 a1 = roundF16Pair(af[mt][k][2],     af[mt][k][3],     nfHi);
      const float2 b1 = roundF16Pair(af[mt][k + 4][2], af[mt][k + 4][3], nfHi);
      const float2 u1 = roundF16Pair(af[mt][k + 8][2], af[mt][k + 8][3], nfHi);
      const float2 g1 = roundF16Pair((a1.x * sigmH(a1.x) * b1.x) * u1.x,
                                     (a1.y * sigmH(a1.y) * b1.y) * u1.y, nfHi);
      af[mt][k][0] = g0.x; af[mt][k][1] = g0.y; af[mt][k][2] = g1.x; af[mt][k][3] = g1.y;
      mlo = fmaxf(mlo, fmaxf(fabsf(g0.x), fabsf(g0.y)));
      mhi = fmaxf(mhi, fmaxf(fabsf(g1.x), fabsf(g1.y)));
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
  mx8upgrid::finish<3, BM>(sfG16, bn, m0, M, Mp);
#else
  (void)tmA; (void)tmB; (void)sfA; (void)sfB; (void)G8; (void)sfG; (void)M; (void)I; (void)K; (void)Mp; (void)Np; (void)ovf;
#endif
}

static constexpr size_t SM_96x192  = glu3Smem<96, 192, 64, 2>();   // 37,408 B (2 CTAs/SM)
static constexpr size_t SM_128x192 = glu3Smem<128, 192, 64, 2>();  // 41,504 B (2 CTAs/SM)
static_assert(SM_96x192 <= 50176u && SM_128x192 <= 50176u, "2-CTA sm_120/121 SMEM budget");
#endif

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
  if (cudaFuncGetAttributes(&p, mx8glu3ProbeK) != cudaSuccess || p.maxThreadsPerBlock != 32 ||
      (p.ptxVersion != 120 && p.ptxVersion != 121)) {
    (void)cudaGetLastError();
    return false;
  }
  if (!resolveTmaEncoder()) return false;
  auto k = mx8UpSwiglu3K<4>;
  if (cudaFuncGetAttributes(&a, k) != cudaSuccess ||
      cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SM_64x192) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
#if LF_MX8_GLU3_TILES_SM12
  auto k96  = mx8UpSwiglu3BMK<96, 2, 4>;
  auto k128 = mx8UpSwiglu3BMK<128, 2, 4>;
  if (cudaFuncGetAttributes(&a, k96) != cudaSuccess || cudaFuncGetAttributes(&a, k128) != cudaSuccess ||
      cudaFuncSetAttribute(k96,  cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SM_96x192)  != cudaSuccess ||
      cudaFuncSetAttribute(k128, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SM_128x192) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
#endif
  return true;
}

void quantUpSwiglu3W(const half* w1, uint8_t* w8, uint32_t* sfW, int inK, int I, int Np,
                     unsigned* ovf, cudaStream_t stream) {
  if (!w1 || !w8 || !sfW || inK <= 0 || (inK & 127) != 0 || I <= 0 || (I & 63) != 0 || Np < 3 * I) return;
  const int tot = Np * (inK >> 7);
  quantUpSwiglu3WK<<<(unsigned)((tot + 255) / 256), 256, 0, stream>>>(w1, w8, sfW, inK, I, Np, ovf);
}

bool launchUpSwiglu3(const uint8_t* x8, const uint32_t* sfX, const uint8_t* w8, const uint32_t* sfW,
                     uint8_t* G8, uint32_t* sfG, int M, int I, int K, int Mp, int Np,
                     unsigned* ovf, cudaStream_t stream) {
  if (!x8 || !sfX || !w8 || !sfW || !G8 || !sfG || M <= 0 || I <= 0 || (I & 127) != 0 ||
      K <= 0 || (K & 127) != 0 || Mp < M || (Mp & 127) != 0 || Np < 3 * I ||
      ((((uintptr_t)x8 | (uintptr_t)w8 | (uintptr_t)G8) & 15u) != 0))
    return false;
  const int gridN = I / 64;
  const unsigned ctas = (unsigned)(mx8upgrid::rows<3, 64>(M, Mp) * gridN);
  CUtensorMap tmA, tmB;
#if LF_MX8_GLU3_TILES_SM12
  // High-SM sm_120 (RTX 5090 170 SMs, RTX PRO 6000 188 SMs): pick the smallest BM in {64, 96, 128}
  // that achieves the minimum 2-CTA/SM full-wave count (0-ulp bit-exact to stock BM=64 ST=3).
  const int sms = deviceSmCount();
  if (sms >= 170) {
    const int w2 = 2 * sms;
    const int ctas96  = mx8upgrid::rows<3, 96>(M, Mp) * gridN;
    const int ctas128 = (Mp / 128) * gridN;
    const int fw64  = ((int)ctas + w2 - 1) / w2;
    const int fw96  = (ctas96 + w2 - 1) / w2;
    const int fw128 = (ctas128 + w2 - 1) / w2;
    if (fw128 < fw96) {
      if (!encode2D(&tmA, x8, K, M, 64u, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
          !encode2D(&tmB, w8, K, 3 * I, 64u, 192u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B))
        return false;
      mx8UpSwiglu3BMK<128, 2, 4><<<(unsigned)ctas128, 128, SM_128x192, stream>>>(
          tmA, tmB, sfX, sfW, G8, sfG, M, I, K, Mp, Np, ovf);
      return true;
    }
    if (fw96 < fw64) {
      if (!encode2D(&tmA, x8, K, M, 64u, 96u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
          !encode2D(&tmB, w8, K, 3 * I, 64u, 192u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B))
        return false;
      mx8UpSwiglu3BMK<96, 2, 4><<<(unsigned)ctas96, 128, SM_96x192, stream>>>(
          tmA, tmB, sfX, sfW, G8, sfG, M, I, K, Mp, Np, ovf);
      return true;
    }
  }
#endif
  if (!encode2D(&tmA, x8, K, M, 64u, 64u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
      !encode2D(&tmB, w8, K, 3 * I, 64u, 192u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B))
    return false;
  mx8UpSwiglu3K<4><<<ctas, 128, SM_64x192, stream>>>(tmA, tmB, sfX, sfW, G8, sfG, M, I, K, Mp, Np, ovf);
  return true;
}

}  // namespace mx8glu3_12
#endif
