// mx8gout12_tu.cu - GeForce/Workstation/Spark Blackwell (sm_120a / sm_121a) zero-scratch single-pass MXFP8
// contiguous wide gridOut (Wd in {256, 320, 384, 448, 512}, C >= 256 multiple of 64, P16 pair).
// Guarded strictly by #if LF_MXFP8_GOUT_SM12 and __CUDA_ARCH_FEAT_SM120_ALL / __CUDA_ARCH_FEAT_SM121_ALL
// so multi-arch builds (sm_75..sm_121a, LF_PAIR_FP16=0/1, -O2/--use_fast_math and -O1) compile with
// 0 warnings, 0 B stack frame, 0 B spills, and 0 -lcuda linkage.
#include "mx8gout12.h"
#if LF_MXFP8_GOUT_SM12
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include "pair16.h"

namespace mx8go12 {

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
#define MX8GO12_DEV 1
static __global__ void __launch_bounds__(32) mx8go12ProbeK() {}
#else
#define MX8GO12_DEV 0
static __global__ void mx8go12ProbeK() {}
#endif

static_assert((W_STG & 511u) == 0, "SWIZZLE_64B 512B alignment law");
static_assert(smemBytes(512) <= 49152u, "2 CTAs/SM <= 48 KB SMEM budget on sm_120 / sm_121");

using TmaEncodeFn = CUresult (*)(
    CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
    const cuuint64_t*, const cuuint64_t*, const cuuint32_t*, const cuuint32_t*,
    CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

static TmaEncodeFn resolveTmaEncoder() {
  static const TmaEncodeFn fn = []() -> TmaEncodeFn {
    void* sym = nullptr;
#if CUDART_VERSION >= 12050
    cudaDriverEntryPointQueryResult st{};
    const cudaError_t e = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &sym, 12000, cudaEnableDefault, &st);
    if (e != cudaSuccess) {
      (void)cudaGetLastError();
      return nullptr;
    }
    return (st == cudaDriverEntryPointSuccess && sym) ? reinterpret_cast<TmaEncodeFn>(sym) : nullptr;
#elif CUDART_VERSION >= 12000
    cudaDriverEntryPointQueryResult st{};
    const cudaError_t e = cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &sym, cudaEnableDefault, &st);
    if (e != cudaSuccess) {
      (void)cudaGetLastError();
      return nullptr;
    }
    return (st == cudaDriverEntryPointSuccess && sym) ? reinterpret_cast<TmaEncodeFn>(sym) : nullptr;
#else
    return nullptr;
#endif
  }();
  return fn;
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

// Bijection within each 32-element MXFP8 K block: maps MMA k_mma -> canonical k_canon
// matching 128-bit coalesced uint4 loads of 8 contiguous P16 elements per lane t in [0..3].
__device__ __forceinline__ int kperm32(int k_mma) {
  return (k_mma & ~31) + (((k_mma >> 2) & 3) << 3) + (((k_mma >> 4) & 1) << 2) + (k_mma & 3);
}

// Bijection within each 32-element N block: maps MMA n_mma -> canonical n_canon
// matching 128-bit coalesced uint4 read-modify-write epilogue of 8 contiguous P16 columns per lane t.
__device__ __forceinline__ int nperm32(int c) {
  const int b = c & ~31;
  const int p = c & 31;
  return b + (((p >> 1) & 3) << 3) + ((p >> 3) << 1) + (p & 1);
}

__device__ __forceinline__ bool packedP162NonFinite(uint32_t w) {
#if LF_PAIR_FP16
  constexpr uint32_t LO_EXP = 0x7C00u;
  constexpr uint32_t HI_EXP = 0x7C000000u;
#else
  constexpr uint32_t LO_EXP = 0x7F80u;
  constexpr uint32_t HI_EXP = 0x7F800000u;
#endif
  return ((w & LO_EXP) == LO_EXP) || ((w & HI_EXP) == HI_EXP);
}

#if MX8GO12_DEV
__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

__device__ __forceinline__ float2 unpackP162(uint32_t w) {
  return p2f(*reinterpret_cast<const P162*>(&w));
}

__device__ __forceinline__ uint32_t packP162(float a, float b) {
  const P162 v = f2p(a, b);
  uint32_t r;
  memcpy(&r, &v, 4);
  return r;
}

__device__ __forceinline__ uint32_t e4x4(float a, float b, float c, float d) {
  const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return lo | (hi << 16);
}

__device__ __forceinline__ void ldsm4(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}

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
  asm volatile("{\n .reg .pred P1;\n L_mb_%=:\n mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n @P1 bra D_mb_%=;\n bra L_mb_%=;\n D_mb_%=:\n }\n"
               :: "r"(b), "r"(par) : "memory");
}
__device__ __forceinline__ void tma2(uint32_t dst, const CUtensorMap* m, uint32_t bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }

template <int BID>
__device__ __forceinline__ void mx8(float* c, const uint32_t* a, uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  asm("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%11,0}, %12, {%11,0};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "n"(BID), "r"(sfb));
}
#endif

// One-time direct-FP32 weight packer (avoids FP16 double-rounding; checks !isfinite before fmaxf + 0x7Fu/0xFFu poison).
static __global__ void __launch_bounds__(256)
packWoutF32K(const float* W, uint8_t* W8, uint16_t* sfW16, int K, int N, unsigned* ovf) {
#if MX8GO12_DEV
  const int k64 = K >> 6;
  const int total = N * k64;
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= total) return;
  const int kb = idx % k64;
  const int n_mma = idx / k64;
  const int n_canon = nperm32(n_mma);
  const int nb = n_mma >> 6;
  const int nt = (n_mma >> 3) & 7;
  const int g  = n_mma & 7;

  uint32_t s16 = 0u;
  for (int kk = 0; kk < 2; ++kk) {
    const int k0 = kb * 64 + kk * 32;
    bool nf = false;
#pragma unroll 1
    for (int i = 0; i < 32; ++i)
      nf |= !isfinite(W[(size_t)kperm32(k0 + i) * (size_t)N + (size_t)n_canon]);
    if (nf && ovf) atomicExch(ovf, 1u);
    float am = 0.f;
#pragma unroll 1
    for (int i = 0; i < 32; ++i)
      am = fmaxf(am, fabsf(W[(size_t)kperm32(k0 + i) * (size_t)N + (size_t)n_canon]));
    const uint32_t code = nf ? 0xFFu : ue8m0Of(am);
    const float inv = ue8m0Inv(nf ? 127u : code);
#pragma unroll 1
    for (int i = 0; i < 32; ++i) {
      const float v = W[(size_t)kperm32(k0 + i) * (size_t)N + (size_t)n_canon];
      W8[(size_t)n_mma * (size_t)K + (size_t)(k0 + i)] = !isfinite(v)
          ? (uint8_t)0x7Fu
          : (uint8_t)__nv_cvt_float_to_fp8(v * inv, __NV_SATFINITE, __NV_E4M3);
    }
    s16 |= (code << (8 * kk));
  }
  sfW16[((size_t)(nb * k64 + kb) * 8u + (size_t)g) * 8u + (size_t)nt] = (uint16_t)s16;
#else
  (void)W; (void)W8; (void)sfW16; (void)K; (void)N; (void)ovf;
#endif
}

// Single-pass zero-scratch TMA MXFP8 contiguous gridOut (NW=4, R=64, MINB=2 -> <= 47.7 KB SMEM, 0 B stack/spills!).
// NOTE: No __restrict__ on pointer arguments for alias safety.
template <int K>
static __global__ void __launch_bounds__(NW * 32, MINB)
mx8GridOut1PK(const __grid_constant__ CUtensorMap tmW, const uint4* sfW,
              const P16* g16, P16* pairDst, size_t prs, int C, unsigned* ovf
#if LF_GOUT_IF2_SM12
              , const uint8_t* __restrict__ sfG8 = nullptr
#endif
              ) {
#if MX8GO12_DEV
  static_assert(K == 256 || K == 320 || K == 384 || K == 448 || K == 512, "wide K");
  constexpr int K32 = K / 32;
  constexpr int KB = K / 64;
  constexpr size_t OFF_BAR = (size_t)NST * W_STG;
  constexpr size_t OFF_XA  = OFF_BAR + 64u;
  constexpr size_t OFF_SFA = OFF_XA + (size_t)R_TILE * (size_t)K;

  extern __shared__ __align__(1024) uint8_t smraw[];
  const uint32_t s0 = su(smraw);
  const uint32_t pad = (512u - (s0 & 511u)) & 511u;
  const uint32_t sbase = s0 + pad;
  const uint32_t bars = sbase + (uint32_t)OFF_BAR;
  uint4* xaSm = reinterpret_cast<uint4*>(smraw + pad + OFF_XA);
  uint16_t* sfaSm = reinterpret_cast<uint16_t*>(smraw + pad + OFF_SFA);

  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int nBlocks = C >> 6;
  const int totalTiles = nBlocks * KB;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < NST; ++s) {
      mb_init(bars + 8u * (uint32_t)s, 1);
      mb_init(bars + 8u * (uint32_t)(NST + s), NW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  auto issueTile = [&](int nb, int kb, int s) {
    const uint32_t d = sbase + (uint32_t)(s * W_STG);
    const uint32_t fb = bars + (uint32_t)(8 * s);
    mb_expect(fb, (uint32_t)W_STG);
    tma2(d, &tmW, fb, kb * 64, nb * 64);
  };
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < NST; ++s) {
      if (s < totalTiles) {
        const int nb0 = s / KB;
        const int kb0 = s - nb0 * KB;
        issueTile(nb0, kb0, s);
      }
    }
  }

  // ---- Phase 1: Coalesced 128-bit g16 loads -> on-the-fly MXFP8 quant into SMEM (0 B stack, overlaps TMA!) ----
  const size_t row0 = (size_t)blockIdx.x * (size_t)R_TILE;
  const size_t rowA = row0 + (size_t)warp * 16u + (size_t)g;
  const size_t rowB = rowA + 8u;
  const bool liveA = (rowA < prs);
  const bool liveB = (rowB < prs);

  const P16* gA = g16 + (liveA ? rowA * (size_t)K : 0) + t * 8;
  const P16* gB = g16 + (liveB ? rowB * (size_t)K : 0) + t * 8;

  bool badIn = false;
#if LF_GOUT_IF2_SM12
  if constexpr (K == 512) if (sfG8) {
    const uint8_t* gA8 = reinterpret_cast<const uint8_t*>(g16) + (liveA ? rowA * (size_t)K : 0) + t * 8;
    const uint8_t* gB8 = reinterpret_cast<const uint8_t*>(g16) + (liveB ? rowB * (size_t)K : 0) + t * 8;
    const uint4 sA4 = liveA ? *reinterpret_cast<const uint4*>(sfG8 + rowA * 16u) : make_uint4(0x7F7F7F7Fu,0x7F7F7F7Fu,0x7F7F7F7Fu,0x7F7F7F7Fu);
    const uint4 sB4 = liveB ? *reinterpret_cast<const uint4*>(sfG8 + rowB * 16u) : make_uint4(0x7F7F7F7Fu,0x7F7F7F7Fu,0x7F7F7F7Fu,0x7F7F7F7Fu);
#pragma unroll 1
    for (int kb = 0; kb < KB; ++kb) {
      const uint32_t wA = (kb < 2) ? sA4.x : ((kb < 4) ? sA4.y : ((kb < 6) ? sA4.z : sA4.w));
      const uint32_t wB = (kb < 2) ? sB4.x : ((kb < 4) ? sB4.y : ((kb < 6) ? sB4.z : sB4.w));
      const uint32_t shBase = (uint32_t)((kb & 1) * 16);
      uint32_t sfWord = 0u;
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const int k32 = kb * 2 + kk;
        const uint2 va = liveA ? *reinterpret_cast<const uint2*>(gA8 + k32 * 32) : make_uint2(0u, 0u);
        const uint2 vb = liveB ? *reinterpret_cast<const uint2*>(gB8 + k32 * 32) : make_uint2(0u, 0u);
        xaSm[(warp * K32 + k32) * 32 + lane] = make_uint4(va.x, vb.x, va.y, vb.y);
        const uint32_t sh = shBase + (uint32_t)(kk * 8);
        const uint32_t cA = (wA >> sh) & 0xFFu;
        const uint32_t cB = (wB >> sh) & 0xFFu;
        badIn |= (liveA && cA == 0xFFu) || (liveB && cB == 0xFFu);
        sfWord |= (((lane & 1) ? cB : cA) << (8 * kk));
      }
      sfaSm[(warp * KB + kb) * 32 + lane] = (uint16_t)sfWord;
    }
  }
  if (!sfG8 || K != 512)
#endif
#pragma unroll 1
  for (int kb = 0; kb < KB; ++kb) {
    uint32_t sfWord = 0u;
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int k32 = kb * 2 + kk;
      const uint4 va = liveA ? *reinterpret_cast<const uint4*>(gA + k32 * 32) : make_uint4(0u, 0u, 0u, 0u);
      const uint4 vb = liveB ? *reinterpret_cast<const uint4*>(gB + k32 * 32) : make_uint4(0u, 0u, 0u, 0u);
      const uint32_t ra[4] = {va.x, va.y, va.z, va.w};
      const uint32_t rb[4] = {vb.x, vb.y, vb.z, vb.w};
      float yA[8], yB[8];
      bool nfA = false, nfB = false;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 fa = unpackP162(ra[j]);
        const float2 fb = unpackP162(rb[j]);
        yA[2 * j] = fa.x; yA[2 * j + 1] = fa.y;
        yB[2 * j] = fb.x; yB[2 * j + 1] = fb.y;
        nfA |= !(isfinite(fa.x) && isfinite(fa.y));
        nfB |= !(isfinite(fb.x) && isfinite(fb.y));
      }
      // Record elementwise !isfinite strictly BEFORE fmaxf reduction (FMNMX drops NaN).
      badIn |= (liveA && nfA) || (liveB && nfB);
      float mA = 0.f, mB = 0.f;
      if (liveA) {
#pragma unroll
        for (int i = 0; i < 8; ++i) mA = fmaxf(mA, fabsf(yA[i]));
      }
      if (liveB) {
#pragma unroll
        for (int i = 0; i < 8; ++i) mB = fmaxf(mB, fabsf(yB[i]));
      }
      mA = fmaxf(mA, __shfl_xor_sync(~0u, mA, 1));
      mA = fmaxf(mA, __shfl_xor_sync(~0u, mA, 2));
      mB = fmaxf(mB, __shfl_xor_sync(~0u, mB, 1));
      mB = fmaxf(mB, __shfl_xor_sync(~0u, mB, 2));
      const uint32_t cA = liveA ? ue8m0Of(mA) : 127u;
      const uint32_t cB = liveB ? ue8m0Of(mB) : 127u;
      const float iA = ue8m0Inv(cA), iB = ue8m0Inv(cB);
      const uint32_t q0 = liveA ? e4x4(yA[0] * iA, yA[1] * iA, yA[2] * iA, yA[3] * iA) : 0u;
      const uint32_t q1 = liveB ? e4x4(yB[0] * iB, yB[1] * iB, yB[2] * iB, yB[3] * iB) : 0u;
      const uint32_t q2 = liveA ? e4x4(yA[4] * iA, yA[5] * iA, yA[6] * iA, yA[7] * iA) : 0u;
      const uint32_t q3 = liveB ? e4x4(yB[4] * iB, yB[5] * iB, yB[6] * iB, yB[7] * iB) : 0u;
      xaSm[(warp * K32 + k32) * 32 + lane] = make_uint4(q0, q1, q2, q3);
      const uint32_t sCode = (lane & 1) ? cB : cA;
      sfWord |= (sCode << (8 * kk));
    }
    sfaSm[(warp * KB + kb) * 32 + lane] = (uint16_t)sfWord;
  }
  if (__any_sync(~0u, badIn) && lane == 0 && ovf) atomicExch(ovf, 1u);

  P16* prA = liveA ? (pairDst + rowA * (size_t)C + t * 8) : nullptr;
  P16* prB = liveB ? (pairDst + rowB * (size_t)C + t * 8) : nullptr;

  auto offB = [&](int rowBase, int kk) -> uint32_t {
    const int row = rowBase + (lane >> 4) * 8 + (lane & 7);
    const int ch = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
  };

  // ---- Phase 2: Explicit ring stage/parity counters (no % or div -> 0 -O1 spills) ----
  int st = 0, par = 0;
  int pst = 0, ppar = 0;
  int issNb = NST / KB, issKb = NST % KB;
  int issued = NST;
  int step = 0;
  bool badOut = false;

  for (int nb = 0; nb < nBlocks; ++nb) {
    float acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;

#pragma unroll
    for (int kb = 0; kb < KB; ++kb) {
      if (tid == 0 && step >= 1 && issued < totalTiles) {
        mb_wait(bars + 8u * (uint32_t)(NST + pst), (uint32_t)ppar);
        issueTile(issNb, issKb, pst);
        ++issued;
        if (++issKb == KB) { issKb = 0; ++issNb; }
        if (++pst == NST) { pst = 0; ppar ^= 1; }
      }
      __syncwarp();
      mb_wait(bars + 8u * (uint32_t)st, (uint32_t)par);
      const uint32_t wT = sbase + (uint32_t)(st * W_STG);
      const uint4 sw = __ldg(sfW + (nb * KB + kb) * 8 + g);
      const uint32_t sb[8] = {
        sw.x, sw.x >> 16, sw.y, sw.y >> 16,
        sw.z, sw.z >> 16, sw.w, sw.w >> 16
      };
      const uint32_t sA = (uint32_t)sfaSm[(warp * KB + kb) * 32 + lane];
      const uint4 v0 = xaSm[(warp * K32 + kb * 2 + 0) * 32 + lane];
      const uint4 v1 = xaSm[(warp * K32 + kb * 2 + 1) * 32 + lane];
      const uint32_t a0[4] = {v0.x, v0.y, v0.z, v0.w};
      const uint32_t a1[4] = {v1.x, v1.y, v1.z, v1.w};
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        uint32_t b0[4], b1[4];
        ldsm4(b0, wT + offB(p * 16, 0));
        ldsm4(b1, wT + offB(p * 16, 1));
        mx8<0>(acc[2 * p],     a0, b0[0], b0[1], sA, sb[2 * p]);
        mx8<0>(acc[2 * p + 1], a0, b0[2], b0[3], sA, sb[2 * p + 1]);
        mx8<1>(acc[2 * p],     a1, b1[0], b1[1], sA, sb[2 * p]);
        mx8<1>(acc[2 * p + 1], a1, b1[2], b1[3], sA, sb[2 * p + 1]);
      }
      fence_async_smem();
      __syncwarp();
      if (lane == 0) mb_arrive(bars + 8u * (uint32_t)(NST + st));
      if (++st == NST) { st = 0; par ^= 1; }
      ++step;
    }

    uint4 pwA0, pwA1, pwB0, pwB1;
    if (liveA) {
      pwA0 = *reinterpret_cast<const uint4*>(prA + nb * 64 + 0);
      pwA1 = *reinterpret_cast<const uint4*>(prA + nb * 64 + 32);
    }
    if (liveB) {
      pwB0 = *reinterpret_cast<const uint4*>(prB + nb * 64 + 0);
      pwB1 = *reinterpret_cast<const uint4*>(prB + nb * 64 + 32);
    }
    auto epil8 = [&](P16* dst8, uint4 pw, int qBase, int sub) {
      const uint32_t ps[4] = {pw.x, pw.y, pw.z, pw.w};
      uint32_t o[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 v = unpackP162(ps[k]);
        o[k] = packP162(v.x + acc[qBase + k][sub], v.y + acc[qBase + k][sub + 1]);
        badOut |= packedP162NonFinite(o[k]);
      }
      *reinterpret_cast<uint4*>(dst8) = make_uint4(o[0], o[1], o[2], o[3]);
    };
    if (liveA) {
      epil8(prA + nb * 64 + 0,  pwA0, 0, 0);
      epil8(prA + nb * 64 + 32, pwA1, 4, 0);
    }
    if (liveB) {
      epil8(prB + nb * 64 + 0,  pwB0, 0, 2);
      epil8(prB + nb * 64 + 32, pwB1, 4, 2);
    }
  }
  if (__any_sync(~0u, badOut) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)tmW; (void)sfW; (void)g16; (void)pairDst; (void)prs; (void)C; (void)ovf;
#endif
}

#if LF_GOUT_IF2_SM12
struct GoFd32 {
  uint32_t d, m, s;
#if MX8GO12_DEV
  __device__ __forceinline__ void divmod(uint32_t n, uint32_t& q, uint32_t& r) const {
    q = (d == 1u) ? n : ((__umulhi(n, m) + n) >> s);
    r = n - q * d;
  }
#endif
};
static inline GoFd32 makeGoFd(uint32_t d) {
  GoFd32 fd{d, 0u, 0u};
  if (d <= 1u) return fd;
  uint32_t l = 0u;
  while ((1ULL << l) < (uint64_t)d) ++l;
  fd.s = l;
  fd.m = (uint32_t)((((1ULL << (32u + l)) - ((uint64_t)d << 32u)) / d) + 1ULL);
  return fd;
}
#if MX8GO12_DEV
__device__ __forceinline__ uint32_t go_nv4_ue4m3_code(float amax) {
  if (!(amax > 0.f) || !isfinite(amax)) return 0x38u;
  const float tgt = fmaxf(amax / 6.0f, 1.0f / 512.0f);
  const __half2 h = __float2half2_rn(tgt);
  uint32_t hu; memcpy(&hu, &h, 4);
  uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(r) : "r"(hu));
  uint32_t c = (uint32_t)r & 0xFFu;
  if (c == 0x7Fu) c = 0x7Eu;
  if (c == 0x00u) c = 0x01u;
  return c;
}
__device__ __forceinline__ float go_nv4_ue4m3_f(uint32_t c) {
  uint32_t b; asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(b) : "h"((uint16_t)c));
  __half2 h; memcpy(&h, &b, 4); return __low2float(h);
}
__device__ __forceinline__ uint32_t go_nv4_pack_e2m1x8(
    float f0, float f1, float f2, float f3, float f4, float f5, float f6, float f7) {
  uint32_t out;
  asm("{\n.reg .b8 b0,b1,b2,b3;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
      "mov.b32 %0, {b0,b1,b2,b3};\n}\n"
      : "=r"(out) : "f"(f0), "f"(f1), "f"(f2), "f"(f3), "f"(f4), "f"(f5), "f"(f6), "f"(f7));
  return out;
}
__device__ __forceinline__ void goStCsU1(uint32_t* p, uint32_t v) {
  asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void goStCsU2(uint2* p, uint2 v) {
  asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};" :: "l"(p), "r"(v.x), "r"(v.y) : "memory");
}
#endif

static __global__ void __launch_bounds__(NW * 32, MINB)
mx8GridOut1PRowColInK(const __grid_constant__ CUtensorMap tmW, const uint4* sfW,
                      const P16* g16, P16* pairDst, int n, int nPad, int rChunk, int allocPad,
                      GoFd32 fdN, GoFd32 fdCh, unsigned* ovf,
                      const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
                      const half* __restrict__ wbT, half* __restrict__ preBias,
                      int biasStride, bool biasSwap, float biasScale,
                      uint8_t* __restrict__ preX8, uint16_t* __restrict__ preSfX8,
                      uint32_t* __restrict__ preSfX4 = nullptr, float* __restrict__ preInvAX = nullptr,
                      const uint8_t* __restrict__ sfG8 = nullptr) {
#if MX8GO12_DEV
  constexpr int K = 512, C = 512, K32 = 16, KB = 8, HMAX = 8;
  constexpr size_t OFF_BAR = (size_t)NST * W_STG;
  constexpr size_t OFF_XA  = OFF_BAR + 64u;
  constexpr size_t OFF_SFA = OFF_XA + (size_t)R_TILE * (size_t)K;
  extern __shared__ __align__(1024) uint8_t smraw[];
  const uint32_t s0 = su(smraw), pad = (512u - (s0 & 511u)) & 511u, sbase = s0 + pad;
  const uint32_t bars = sbase + (uint32_t)OFF_BAR;
  uint4* xaSm = reinterpret_cast<uint4*>(smraw + pad + OFF_XA);
  uint16_t* sfaSm = reinterpret_cast<uint16_t*>(smraw + pad + OFF_SFA);
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  constexpr int nBlocks = 8, totalTiles = 64;
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < NST; ++s) { mb_init(bars + 8u * (uint32_t)s, 1); mb_init(bars + 8u * (uint32_t)(NST + s), NW); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  auto issueTile = [&](int nb, int kb, int s) {
    const uint32_t d = sbase + (uint32_t)(s * W_STG), fb = bars + (uint32_t)(8 * s);
    mb_expect(fb, (uint32_t)W_STG);
    tma2(d, &tmW, fb, kb * 64, nb * 64);
  };
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < NST; ++s) issueTile(0, s, s);
  }
  const size_t prs = (size_t)n * (size_t)n;
  const size_t prsPad = (size_t)n * (size_t)nPad;
  const size_t row0 = (size_t)blockIdx.x * (size_t)R_TILE;
  const size_t rowA = row0 + (size_t)warp * 16u + (size_t)g;
  const size_t rowB = rowA + 8u;
  const bool liveA = (rowA < prs), liveB = (rowB < prs);
  const P16* gA = g16 + (liveA ? rowA * (size_t)K : 0) + t * 8;
  const P16* gB = g16 + (liveB ? rowB * (size_t)K : 0) + t * 8;
  bool badIn = false;
  if (sfG8) {
    const uint8_t* gA8 = reinterpret_cast<const uint8_t*>(g16) + (liveA ? rowA * (size_t)K : 0) + t * 8;
    const uint8_t* gB8 = reinterpret_cast<const uint8_t*>(g16) + (liveB ? rowB * (size_t)K : 0) + t * 8;
    const uint4 sA4 = liveA ? *reinterpret_cast<const uint4*>(sfG8 + rowA * 16u) : make_uint4(0x7F7F7F7Fu,0x7F7F7F7Fu,0x7F7F7F7Fu,0x7F7F7F7Fu);
    const uint4 sB4 = liveB ? *reinterpret_cast<const uint4*>(sfG8 + rowB * 16u) : make_uint4(0x7F7F7F7Fu,0x7F7F7F7Fu,0x7F7F7F7Fu,0x7F7F7F7Fu);
#pragma unroll 1
    for (int kb = 0; kb < KB; ++kb) {
      const uint32_t wA = (kb < 2) ? sA4.x : ((kb < 4) ? sA4.y : ((kb < 6) ? sA4.z : sA4.w));
      const uint32_t wB = (kb < 2) ? sB4.x : ((kb < 4) ? sB4.y : ((kb < 6) ? sB4.z : sB4.w));
      const uint32_t shBase = (uint32_t)((kb & 1) * 16);
      uint32_t sfWord = 0u;
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const int k32 = kb * 2 + kk;
        const uint2 va = liveA ? *reinterpret_cast<const uint2*>(gA8 + k32 * 32) : make_uint2(0u, 0u);
        const uint2 vb = liveB ? *reinterpret_cast<const uint2*>(gB8 + k32 * 32) : make_uint2(0u, 0u);
        xaSm[(warp * K32 + k32) * 32 + lane] = make_uint4(va.x, vb.x, va.y, vb.y);
        const uint32_t sh = shBase + (uint32_t)(kk * 8);
        const uint32_t cA = (wA >> sh) & 0xFFu;
        const uint32_t cB = (wB >> sh) & 0xFFu;
        badIn |= (liveA && cA == 0xFFu) || (liveB && cB == 0xFFu);
        sfWord |= (((lane & 1) ? cB : cA) << (8 * kk));
      }
      sfaSm[(warp * KB + kb) * 32 + lane] = (uint16_t)sfWord;
    }
  } else
#pragma unroll 1
  for (int kb = 0; kb < KB; ++kb) {
    uint32_t sfWord = 0u;
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int k32 = kb * 2 + kk;
      const uint4 va = liveA ? *reinterpret_cast<const uint4*>(gA + k32 * 32) : make_uint4(0u, 0u, 0u, 0u);
      const uint4 vb = liveB ? *reinterpret_cast<const uint4*>(gB + k32 * 32) : make_uint4(0u, 0u, 0u, 0u);
      const uint32_t ra[4] = {va.x, va.y, va.z, va.w}, rb[4] = {vb.x, vb.y, vb.z, vb.w};
      float yA[8], yB[8]; bool nfA = false, nfB = false;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 fa = unpackP162(ra[j]), fb = unpackP162(rb[j]);
        yA[2*j] = fa.x; yA[2*j+1] = fa.y; yB[2*j] = fb.x; yB[2*j+1] = fb.y;
        nfA |= !(isfinite(fa.x) && isfinite(fa.y)); nfB |= !(isfinite(fb.x) && isfinite(fb.y));
      }
      badIn |= (liveA && nfA) || (liveB && nfB);
      float mA = 0.f, mB = 0.f;
      if (liveA) { for (int i = 0; i < 8; ++i) mA = fmaxf(mA, fabsf(yA[i])); }
      if (liveB) { for (int i = 0; i < 8; ++i) mB = fmaxf(mB, fabsf(yB[i])); }
      mA = fmaxf(mA, __shfl_xor_sync(~0u, mA, 1)); mA = fmaxf(mA, __shfl_xor_sync(~0u, mA, 2));
      mB = fmaxf(mB, __shfl_xor_sync(~0u, mB, 1)); mB = fmaxf(mB, __shfl_xor_sync(~0u, mB, 2));
      const uint32_t cA = liveA ? ue8m0Of(mA) : 127u, cB = liveB ? ue8m0Of(mB) : 127u;
      const float iA = ue8m0Inv(cA), iB = ue8m0Inv(cB);
      xaSm[(warp * K32 + k32) * 32 + lane] = make_uint4(
          liveA ? e4x4(yA[0]*iA, yA[1]*iA, yA[2]*iA, yA[3]*iA) : 0u,
          liveB ? e4x4(yB[0]*iB, yB[1]*iB, yB[2]*iB, yB[3]*iB) : 0u,
          liveA ? e4x4(yA[4]*iA, yA[5]*iA, yA[6]*iA, yA[7]*iA) : 0u,
          liveB ? e4x4(yB[4]*iB, yB[5]*iB, yB[6]*iB, yB[7]*iB) : 0u);
      sfWord |= (((lane & 1) ? cB : cA) << (8 * kk));
    }
    sfaSm[(warp * KB + kb) * 32 + lane] = (uint16_t)sfWord;
  }
  if (__any_sync(~0u, badIn) && lane == 0 && ovf) atomicExch(ovf, 1u);
  P16* prA = liveA ? (pairDst + rowA * (size_t)C + t * 8) : nullptr;
  P16* prB = liveB ? (pairDst + rowB * (size_t)C + t * 8) : nullptr;
  auto offB = [&](int rowBase, int kk) -> uint32_t {
    const int row = rowBase + (lane >> 4) * 8 + (lane & 7), ch = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
  };
  int step = 0, st = 0, par = 0, issued = NST, issNb = 0, issKb = NST, pst = 0, ppar = 0;
  if (issKb >= KB) { issNb += issKb / KB; issKb %= KB; }
  bool badOut = false;
  float sumA = 0.f, sqA = 0.f, sumB = 0.f, sqB = 0.f;
  for (int nb = 0; nb < nBlocks; ++nb) {
    float acc[8][4] = {};
#pragma unroll 1
    for (int kb = 0; kb < KB; ++kb) {
      if (tid == 0 && step >= 1 && issued < totalTiles) {
        mb_wait(bars + 8u * (uint32_t)(NST + pst), (uint32_t)ppar);
        issueTile(issNb, issKb, pst); ++issued;
        if (++issKb == KB) { issKb = 0; ++issNb; }
        if (++pst == NST) { pst = 0; ppar ^= 1; }
      }
      __syncwarp();
      mb_wait(bars + 8u * (uint32_t)st, (uint32_t)par);
      const uint32_t wT = sbase + (uint32_t)(st * W_STG);
      const uint4 sw = __ldg(sfW + (nb * KB + kb) * 8 + g);
      const uint32_t sb[8] = {sw.x, sw.x >> 16, sw.y, sw.y >> 16, sw.z, sw.z >> 16, sw.w, sw.w >> 16};
      const uint32_t sA = (uint32_t)sfaSm[(warp * KB + kb) * 32 + lane];
      const uint4 v0 = xaSm[(warp * K32 + kb * 2 + 0) * 32 + lane];
      const uint4 v1 = xaSm[(warp * K32 + kb * 2 + 1) * 32 + lane];
      const uint32_t a0[4] = {v0.x, v0.y, v0.z, v0.w}, a1[4] = {v1.x, v1.y, v1.z, v1.w};
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        uint32_t b0[4], b1[4];
        ldsm4(b0, wT + offB(p * 16, 0)); ldsm4(b1, wT + offB(p * 16, 1));
        mx8<0>(acc[2 * p], a0, b0[0], b0[1], sA, sb[2 * p]);
        mx8<0>(acc[2 * p + 1], a0, b0[2], b0[3], sA, sb[2 * p + 1]);
        mx8<1>(acc[2 * p], a1, b1[0], b1[1], sA, sb[2 * p]);
        mx8<1>(acc[2 * p + 1], a1, b1[2], b1[3], sA, sb[2 * p + 1]);
      }
      fence_async_smem(); __syncwarp();
      if (lane == 0) mb_arrive(bars + 8u * (uint32_t)(NST + st));
      if (++st == NST) { st = 0; par ^= 1; }
      ++step;
    }
    uint4 pwA0, pwA1, pwB0, pwB1;
    if (liveA) { pwA0 = *reinterpret_cast<const uint4*>(prA + nb * 64); pwA1 = *reinterpret_cast<const uint4*>(prA + nb * 64 + 32); }
    if (liveB) { pwB0 = *reinterpret_cast<const uint4*>(prB + nb * 64); pwB1 = *reinterpret_cast<const uint4*>(prB + nb * 64 + 32); }
    auto epil8 = [&](P16* dst8, uint4 pw, int qBase, int sub, float& sSum, float& sSq) {
      const uint32_t ps[4] = {pw.x, pw.y, pw.z, pw.w}; uint32_t o[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 v = unpackP162(ps[k]);
        o[k] = packP162(v.x + acc[qBase + k][sub], v.y + acc[qBase + k][sub + 1]);
        badOut |= packedP162NonFinite(o[k]);
        const float2 q = unpackP162(o[k]);
        sSum += q.x + q.y;
        sSq = fmaf(q.x, q.x, fmaf(q.y, q.y, sSq));
      }
      *reinterpret_cast<uint4*>(dst8) = make_uint4(o[0], o[1], o[2], o[3]);
    };
    if (liveA) { epil8(prA + nb * 64, pwA0, 0, 0, sumA, sqA); epil8(prA + nb * 64 + 32, pwA1, 4, 0, sumA, sqA); }
    if (liveB) { epil8(prB + nb * 64, pwB0, 0, 2, sumB, sqB); epil8(prB + nb * 64 + 32, pwB1, 4, 2, sumB, sqB); }
  }
  sumA += __shfl_xor_sync(~0u, sumA, 1); sumA += __shfl_xor_sync(~0u, sumA, 2);
  sqA  += __shfl_xor_sync(~0u, sqA,  1); sqA  += __shfl_xor_sync(~0u, sqA,  2);
  sumB += __shfl_xor_sync(~0u, sumB, 1); sumB += __shfl_xor_sync(~0u, sumB, 2);
  sqB  += __shfl_xor_sync(~0u, sqB,  1); sqB  += __shfl_xor_sync(~0u, sqB,  2);
  auto emitColIn = [&](bool live, size_t row, float sum, float sq) {
    if (!live) return;
    uint32_t ii, jj; fdN.divmod((uint32_t)row, ii, jj);
    const uint32_t qG = jj * (uint32_t)nPad + ii;
    uint32_t ch, loc; fdCh.divmod(qG, ch, loc);
    const size_t chBase = (size_t)ch * (size_t)rChunk;
    const int cnt = (int)min((size_t)rChunk, prsPad - chBase);
    const int cntPad = (cnt + 127) & ~127;
    const float mean = sum * (1.f / 512.f);
    const float rawVar = sq * (1.f / 512.f) - mean * mean;
    const bool varOk = isfinite(sum) && isfinite(sq) && isfinite(mean) && isfinite(rawVar);
    const float var = varOk ? fmaxf(0.f, rawVar) : rawVar;
    badOut |= !varOk;
    const float inv = varOk ? rsqrtf(var + 1e-5f) : NAN;
    const P16* pr = pairDst + row * (size_t)C + t * 8;
    __half2 bAcc2[HMAX];
#pragma unroll
    for (int h = 0; h < HMAX; ++h) bAcc2[h] = __float2half2_rn(0.f);
    if (preSfX4 && preInvAX) {
      const int baseLane = lane & ~3;
      float rmax = 0.f;
#pragma unroll 1
      for (int kb = 0; kb < KB; ++kb) {
        const int c0 = kb * 64 + t * 8, c1 = c0 + 32;
        const uint4 w0 = *reinterpret_cast<const uint4*>(pr + kb * 64);
        const uint4 w1 = *reinterpret_cast<const uint4*>(pr + kb * 64 + 32);
        const uint32_t u0[4] = {w0.x, w0.y, w0.z, w0.w}, u1[4] = {w1.x, w1.y, w1.z, w1.w};
        float y0[8], y1[8];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float2 f0 = unpackP162(u0[k]), f1 = unpackP162(u1[k]);
          const float2 s0_ = __ldg(reinterpret_cast<const float2*>(lnScale + c0 + k * 2));
          const float2 o0_ = __ldg(reinterpret_cast<const float2*>(lnOffset + c0 + k * 2));
          const float2 s1_ = __ldg(reinterpret_cast<const float2*>(lnScale + c1 + k * 2));
          const float2 o1_ = __ldg(reinterpret_cast<const float2*>(lnOffset + c1 + k * 2));
          y0[2*k]   = fmaf((f0.x - mean) * inv, s0_.x, o0_.x);
          y0[2*k+1] = fmaf((f0.y - mean) * inv, s0_.y, o0_.y);
          y1[2*k]   = fmaf((f1.x - mean) * inv, s1_.x, o1_.x);
          y1[2*k+1] = fmaf((f1.y - mean) * inv, s1_.y, o1_.y);
          badOut |= !(isfinite(y0[2*k]) && isfinite(y0[2*k+1]) && isfinite(y1[2*k]) && isfinite(y1[2*k+1]));
          rmax = fmaxf(rmax, fmaxf(fmaxf(fabsf(y0[2*k]), fabsf(y0[2*k+1])), fmaxf(fabsf(y1[2*k]), fabsf(y1[2*k+1]))));
        }
        const __half2 yh0[4] = {
            __floats2half2_rn(y0[0], y0[1]), __floats2half2_rn(y0[2], y0[3]),
            __floats2half2_rn(y0[4], y0[5]), __floats2half2_rn(y0[6], y0[7])};
        const __half2 yh1[4] = {
            __floats2half2_rn(y1[0], y1[1]), __floats2half2_rn(y1[2], y1[3]),
            __floats2half2_rn(y1[4], y1[5]), __floats2half2_rn(y1[6], y1[7])};
#pragma unroll
        for (int h = 0; h < HMAX; ++h) {
          const uint4 wb0 = __ldg(reinterpret_cast<const uint4*>(wbT + h * C + c0));
          const uint4 wb1 = __ldg(reinterpret_cast<const uint4*>(wbT + h * C + c1));
          const uint32_t wv0[4] = {wb0.x, wb0.y, wb0.z, wb0.w}, wv1[4] = {wb1.x, wb1.y, wb1.z, wb1.w};
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            bAcc2[h] = __hfma2(yh0[k], *reinterpret_cast<const __half2*>(&wv0[k]), bAcc2[h]);
            bAcc2[h] = __hfma2(yh1[k], *reinterpret_cast<const __half2*>(&wv1[k]), bAcc2[h]);
          }
        }
      }
      rmax = fmaxf(rmax, __shfl_xor_sync((0xFu << (lane & ~3)), rmax, 1));
      rmax = fmaxf(rmax, __shfl_xor_sync((0xFu << (lane & ~3)), rmax, 2));
      const float aX = (rmax > 0.f && isfinite(rmax)) ? fmaxf(1e-6f, fminf(1536.f, 2688.f / rmax)) : 1.0f;
      if (t == 0) preInvAX[qG] = 1.0f / aX;
      uint8_t* x4r = preX8 + (size_t)qG * 256u;
      uint32_t* sf4Base = preSfX4 + (size_t)ch * (size_t)KB * (size_t)allocPad;
#pragma unroll 1
      for (int kb = 0; kb < KB; ++kb) {
        const int c0 = kb * 64 + t * 8, c1 = c0 + 32;
        const uint4 w0 = *reinterpret_cast<const uint4*>(pr + kb * 64);
        const uint4 w1 = *reinterpret_cast<const uint4*>(pr + kb * 64 + 32);
        const uint32_t u0[4] = {w0.x, w0.y, w0.z, w0.w}, u1[4] = {w1.x, w1.y, w1.z, w1.w};
        float y0[8], y1[8]; float m0 = 0.f, m1 = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float2 f0 = unpackP162(u0[k]), f1 = unpackP162(u1[k]);
          const float2 s0_ = __ldg(reinterpret_cast<const float2*>(lnScale + c0 + k * 2));
          const float2 o0_ = __ldg(reinterpret_cast<const float2*>(lnOffset + c0 + k * 2));
          const float2 s1_ = __ldg(reinterpret_cast<const float2*>(lnScale + c1 + k * 2));
          const float2 o1_ = __ldg(reinterpret_cast<const float2*>(lnOffset + c1 + k * 2));
          y0[2*k]   = fmaf((f0.x - mean) * inv, s0_.x, o0_.x) * aX;
          y0[2*k+1] = fmaf((f0.y - mean) * inv, s0_.y, o0_.y) * aX;
          y1[2*k]   = fmaf((f1.x - mean) * inv, s1_.x, o1_.x) * aX;
          y1[2*k+1] = fmaf((f1.y - mean) * inv, s1_.y, o1_.y) * aX;
          m0 = fmaxf(m0, fmaxf(fabsf(y0[2*k]), fabsf(y0[2*k+1])));
          m1 = fmaxf(m1, fmaxf(fabsf(y1[2*k]), fabsf(y1[2*k+1])));
        }
        m0 = fmaxf(m0, __shfl_xor_sync((0xFu << (lane & ~3)), m0, 1));
        m1 = fmaxf(m1, __shfl_xor_sync((0xFu << (lane & ~3)), m1, 1));
        const uint32_t cLo = go_nv4_ue4m3_code(m0), cHi = go_nv4_ue4m3_code(m1);
        const float iLo = 1.0f / go_nv4_ue4m3_f(cLo), iHi = 1.0f / go_nv4_ue4m3_f(cHi);
        goStCsU1(reinterpret_cast<uint32_t*>(x4r + kb * 32 + t * 4), go_nv4_pack_e2m1x8(
            y0[0]*iLo, y0[1]*iLo, y0[2]*iLo, y0[3]*iLo, y0[4]*iLo, y0[5]*iLo, y0[6]*iLo, y0[7]*iLo));
        goStCsU1(reinterpret_cast<uint32_t*>(x4r + kb * 32 + 16 + t * 4), go_nv4_pack_e2m1x8(
            y1[0]*iHi, y1[1]*iHi, y1[2]*iHi, y1[3]*iHi, y1[4]*iHi, y1[5]*iHi, y1[6]*iHi, y1[7]*iHi));
        const uint32_t b0 = __shfl_sync((0xFu << (lane & ~3)), cLo, baseLane), b1 = __shfl_sync((0xFu << (lane & ~3)), cLo, baseLane + 2);
        const uint32_t b2 = __shfl_sync((0xFu << (lane & ~3)), cHi, baseLane), b3 = __shfl_sync((0xFu << (lane & ~3)), cHi, baseLane + 2);
        if (t == 0) sf4Base[(size_t)kb * (size_t)cntPad + loc] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
      }
    } else {
    uint8_t* x8r = preX8 + (size_t)qG * (size_t)C;
    uint16_t* sfBase = preSfX8 + (size_t)ch * (size_t)KB * (size_t)allocPad;
#pragma unroll 1
    for (int kb = 0; kb < KB; ++kb) {
      const int c0 = kb * 64 + t * 8, c1 = c0 + 32;
      const uint4 w0 = *reinterpret_cast<const uint4*>(pr + kb * 64);
      const uint4 w1 = *reinterpret_cast<const uint4*>(pr + kb * 64 + 32);
      const uint32_t u0[4] = {w0.x, w0.y, w0.z, w0.w}, u1[4] = {w1.x, w1.y, w1.z, w1.w};
      float y0[8], y1[8]; float m0 = 0.f, m1 = 0.f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 f0 = unpackP162(u0[k]), f1 = unpackP162(u1[k]);
        const float2 s0_ = __ldg(reinterpret_cast<const float2*>(lnScale + c0 + k * 2));
        const float2 o0_ = __ldg(reinterpret_cast<const float2*>(lnOffset + c0 + k * 2));
        const float2 s1_ = __ldg(reinterpret_cast<const float2*>(lnScale + c1 + k * 2));
        const float2 o1_ = __ldg(reinterpret_cast<const float2*>(lnOffset + c1 + k * 2));
        y0[2*k]   = fmaf((f0.x - mean) * inv, s0_.x, o0_.x);
        y0[2*k+1] = fmaf((f0.y - mean) * inv, s0_.y, o0_.y);
        y1[2*k]   = fmaf((f1.x - mean) * inv, s1_.x, o1_.x);
        y1[2*k+1] = fmaf((f1.y - mean) * inv, s1_.y, o1_.y);
        badOut |= !(isfinite(y0[2*k]) && isfinite(y0[2*k+1]) && isfinite(y1[2*k]) && isfinite(y1[2*k+1]));
        m0 = fmaxf(m0, fmaxf(fabsf(y0[2*k]), fabsf(y0[2*k+1])));
        m1 = fmaxf(m1, fmaxf(fabsf(y1[2*k]), fabsf(y1[2*k+1])));
      }
      const __half2 yh0[4] = {
          __floats2half2_rn(y0[0], y0[1]), __floats2half2_rn(y0[2], y0[3]),
          __floats2half2_rn(y0[4], y0[5]), __floats2half2_rn(y0[6], y0[7])};
      const __half2 yh1[4] = {
          __floats2half2_rn(y1[0], y1[1]), __floats2half2_rn(y1[2], y1[3]),
          __floats2half2_rn(y1[4], y1[5]), __floats2half2_rn(y1[6], y1[7])};
#pragma unroll
      for (int h = 0; h < HMAX; ++h) {
        const uint4 wb0 = __ldg(reinterpret_cast<const uint4*>(wbT + h * C + c0));
        const uint4 wb1 = __ldg(reinterpret_cast<const uint4*>(wbT + h * C + c1));
        const uint32_t wv0[4] = {wb0.x, wb0.y, wb0.z, wb0.w}, wv1[4] = {wb1.x, wb1.y, wb1.z, wb1.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          bAcc2[h] = __hfma2(yh0[k], *reinterpret_cast<const __half2*>(&wv0[k]), bAcc2[h]);
          bAcc2[h] = __hfma2(yh1[k], *reinterpret_cast<const __half2*>(&wv1[k]), bAcc2[h]);
        }
      }
      m0 = fmaxf(m0, __shfl_xor_sync((0xFu << (lane & ~3)), m0, 1)); m0 = fmaxf(m0, __shfl_xor_sync((0xFu << (lane & ~3)), m0, 2));
      m1 = fmaxf(m1, __shfl_xor_sync((0xFu << (lane & ~3)), m1, 1)); m1 = fmaxf(m1, __shfl_xor_sync((0xFu << (lane & ~3)), m1, 2));
      const uint32_t cLo = ue8m0Of(m0), cHi = ue8m0Of(m1);
      const float iLo = ue8m0Inv(cLo), iHi = ue8m0Inv(cHi);
      goStCsU2(reinterpret_cast<uint2*>(x8r + kb * 64 + t * 8), make_uint2(
          e4x4(y0[0]*iLo, y0[1]*iLo, y0[2]*iLo, y0[3]*iLo),
          e4x4(y0[4]*iLo, y0[5]*iLo, y0[6]*iLo, y0[7]*iLo)));
      goStCsU2(reinterpret_cast<uint2*>(x8r + kb * 64 + 32 + t * 8), make_uint2(
          e4x4(y1[0]*iHi, y1[1]*iHi, y1[2]*iHi, y1[3]*iHi),
          e4x4(y1[4]*iHi, y1[5]*iHi, y1[6]*iHi, y1[7]*iHi)));
      if (t == 0) sfBase[(size_t)kb * (size_t)cntPad + loc] = (uint16_t)(cLo | (cHi << 8));
    }
    }
    const unsigned biw = biasSwap ? jj : ii, bjw = biasSwap ? ii : jj;
#pragma unroll
    for (int h = 0; h < HMAX; ++h) {
      const float2 bf = __half22float2(bAcc2[h]);
      float bv = bf.x + bf.y;
      bv += __shfl_xor_sync((0xFu << (lane & ~3)), bv, 1); bv += __shfl_xor_sync((0xFu << (lane & ~3)), bv, 2);
      if (t == 0) {
        half* dstB = preBias + ((size_t)h * (size_t)n + (size_t)biw) * (size_t)biasStride;
        dstB[bjw] = __float2half(bv * biasScale);
        if (biasStride > n && bjw + 1u == (unsigned)n) {
          for (int pk = n; pk < biasStride; ++pk) dstB[pk] = __float2half(0.f);
        }
      }
    }
    // Zero padded colN in [n, nPad) when emitting the last column ii == n - 1
    if ((int)ii == n - 1 && n < nPad && t == 0) {
      for (int pcol = n; pcol < nPad; ++pcol) {
        const uint32_t pq = jj * (uint32_t)nPad + (uint32_t)pcol;
        uint32_t pch, ploc; fdCh.divmod(pq, pch, ploc);
        const int pcnt = (int)min((size_t)rChunk, prsPad - (size_t)pch * (size_t)rChunk);
        const int pcntPad = (pcnt + 127) & ~127;
        if (preSfX4 && preInvAX) {
          uint8_t* px = preX8 + (size_t)pq * 256u;
          for (int vi = 0; vi < 16; ++vi) reinterpret_cast<uint4*>(px)[vi] = make_uint4(0u, 0u, 0u, 0u);
          uint32_t* psf = preSfX4 + (size_t)pch * (size_t)KB * (size_t)allocPad;
          for (int kb = 0; kb < KB; ++kb) psf[(size_t)kb * (size_t)pcntPad + ploc] = 0x38383838u;
          preInvAX[pq] = 1.0f;
        } else {
          uint8_t* px = preX8 + (size_t)pq * (size_t)C;
          for (int vi = 0; vi < C / 16; ++vi) reinterpret_cast<uint4*>(px)[vi] = make_uint4(0u, 0u, 0u, 0u);
          uint16_t* psf = preSfX8 + (size_t)pch * (size_t)KB * (size_t)allocPad;
          for (int kb = 0; kb < KB; ++kb) psf[(size_t)kb * (size_t)pcntPad + ploc] = 0x7F7Fu;
        }
      }
    }
  };
  emitColIn(liveA, rowA, sumA, sqA);
  emitColIn(liveB, rowB, sumB, sqB);
  if (__any_sync(~0u, badOut) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)tmW; (void)sfW; (void)g16; (void)pairDst; (void)n; (void)nPad; (void)rChunk; (void)allocPad;
  (void)fdN; (void)fdCh; (void)ovf; (void)lnScale; (void)lnOffset; (void)wbT; (void)preBias;
  (void)biasStride; (void)biasSwap; (void)biasScale; (void)preX8; (void)preSfX8; (void)preSfX4; (void)preInvAX;
#endif
}

#endif  // LF_GOUT_IF2_SM12

template <int K>
static bool prepKernel() {
  cudaFuncAttributes a{};
  auto k = mx8GridOut1PK<K>;
  if (cudaFuncGetAttributes(&a, k) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smemBytes(K)) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

bool ready() {
  cudaFuncAttributes p{};
  if (cudaFuncGetAttributes(&p, mx8go12ProbeK) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (p.maxThreadsPerBlock != 32 || p.binaryVersion < 120) return false;
  if (!resolveTmaEncoder()) return false;
#if LF_GOUT_IF2_SM12
  auto prepExt = [](auto k) {
    cudaFuncAttributes a{};
    if (cudaFuncGetAttributes(&a, k) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    if (a.binaryVersion < 120 || a.maxThreadsPerBlock < NW * 32) return false;
    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smemBytes(512)) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    return true;
  };
  return prepKernel<256>() && prepKernel<320>() && prepKernel<384>() &&
         prepKernel<448>() && prepKernel<512>() &&
         prepExt(mx8GridOut1PRowColInK);
#else
  return prepKernel<256>() && prepKernel<320>() && prepKernel<384>() &&
         prepKernel<448>() && prepKernel<512>();
#endif
}

bool encodeWeightMap(CUtensorMap* out, uint8_t* w8, int K, int N) {
  auto fn = resolveTmaEncoder();
  if (!fn || !out || !w8 || (K % 64) != 0 || (N % 64) != 0) return false;
  const cuuint64_t gdim[2] = {(cuuint64_t)K, (cuuint64_t)N};
  const cuuint64_t gstr[1] = {(cuuint64_t)K};
  const cuuint32_t bdim[2] = {64u, 64u};
  const cuuint32_t estr[2] = {1u, 1u};
  return fn(out, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, w8, gdim, gstr, bdim, estr,
            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
            CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

void packWeightsF32(const float* W, uint8_t* w8, uint16_t* sfW16, int K, int N, unsigned* ovf, cudaStream_t stream) {
  const int total = N * (K >> 6);
  const unsigned grid = (unsigned)((total + 255) / 256);
  packWoutF32K<<<grid, 256, 0, stream>>>(W, w8, sfW16, K, N, ovf);
}

bool launchContig(int K, const CUtensorMap* tmW, const uint4* sfW,
                  const void* g16, void* pairDst, size_t prs, int C, unsigned* ovf, cudaStream_t stream
#if LF_GOUT_IF2_SM12
                  , const uint8_t* sfG8
#endif
                  ) {
  if (!tmW || !sfW || !g16 || !pairDst || prs == 0 || (C % 64) != 0) return false;
  const unsigned grid = (unsigned)((prs + (size_t)R_TILE - 1u) / (size_t)R_TILE);
  const size_t sm = smemBytes(K);
  const P16* gPtr = reinterpret_cast<const P16*>(g16);
  P16* pPtr = reinterpret_cast<P16*>(pairDst);
  switch (K) {
    case 256: mx8GridOut1PK<256><<<grid, NW * 32, sm, stream>>>(*tmW, sfW, gPtr, pPtr, prs, C, ovf); return true;
    case 320: mx8GridOut1PK<320><<<grid, NW * 32, sm, stream>>>(*tmW, sfW, gPtr, pPtr, prs, C, ovf); return true;
    case 384: mx8GridOut1PK<384><<<grid, NW * 32, sm, stream>>>(*tmW, sfW, gPtr, pPtr, prs, C, ovf); return true;
    case 448: mx8GridOut1PK<448><<<grid, NW * 32, sm, stream>>>(*tmW, sfW, gPtr, pPtr, prs, C, ovf); return true;
#if LF_GOUT_IF2_SM12
    case 512: mx8GridOut1PK<512><<<grid, NW * 32, sm, stream>>>(*tmW, sfW, gPtr, pPtr, prs, C, ovf, sfG8); return true;
#else
    case 512: mx8GridOut1PK<512><<<grid, NW * 32, sm, stream>>>(*tmW, sfW, gPtr, pPtr, prs, C, ovf); return true;
#endif
    default:  return false;
  }
}

#if LF_GOUT_IF2_SM12
bool launchContigRowColIn(const CUtensorMap* tmW, const uint4* sfW,
                          const void* g16, void* pairDst, int n, int nPad, int rChunk, int allocPad,
                          unsigned* ovf, const float* lnScale, const float* lnOffset,
                          const void* wbT, void* preBias, int biasStride, bool biasSwap, float biasScale,
                          uint8_t* preX8, uint16_t* preSfX8, cudaStream_t stream,
                          uint32_t* preSfX4, float* preInvAX, const uint8_t* sfG8,
                          cudaError_t* launchErr) {
  if (launchErr) *launchErr = cudaSuccess;
  if (!tmW || !sfW || !g16 || !pairDst || n <= 0 || nPad < n || rChunk <= 0 || allocPad <= 0 ||
      biasStride < n || ((preSfX4 != nullptr) != (preInvAX != nullptr)) ||
      !lnScale || !lnOffset || !wbT || !preBias || !preX8 || !preSfX8) return false;
  const size_t prs = (size_t)n * (size_t)n;
  const unsigned grid = (unsigned)((prs + (size_t)R_TILE - 1u) / (size_t)R_TILE);
  mx8GridOut1PRowColInK<<<grid, NW * 32, smemBytes(512), stream>>>(
      *tmW, sfW, reinterpret_cast<const P16*>(g16), reinterpret_cast<P16*>(pairDst),
      n, nPad, rChunk, allocPad, makeGoFd((uint32_t)n), makeGoFd((uint32_t)rChunk), ovf,
      lnScale, lnOffset, reinterpret_cast<const half*>(wbT), reinterpret_cast<half*>(preBias),
      biasStride, biasSwap, biasScale, preX8, preSfX8, preSfX4, preInvAX, sfG8);
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    if (launchErr) *launchErr = err;
    return false;
  }
  return true;
}
#endif


#if LF_CHAI_JOIN_GOUT_SM12
// 0-ULP fused Chai-1 C=256 GridRow + GridCol MXFP8 output:
//   dst_1 = P16(dst_0 + g16Row * WoutRow)  (kept in registers, ZERO HBM store)
//   dst_2 = P16(dst_1 + g16Col * WoutCol)  (single HBM RMW into pairDst)
// 100% 0-BYTE EXACT to running mx8GridOut1PK<256> (Row) then mx8GridOut1PK<256> (Col).
// Uses smemBytes(512) = 47,680 B (<= 48 KB -> 2 CTAs/SM, 0 B stack / 0 B spills).
static_assert(512u + (size_t)NST * W_STG + 64u + 2u * (size_t)R_TILE * 256u +
                  2u * (size_t)NW * 4u * 32u * sizeof(uint16_t) == smemBytes(512),
              "joined 256+256 SMEM matches smemBytes(512)");
static __global__ void __launch_bounds__(NW * 32, MINB)
mx8GridOutJoined256K(const __grid_constant__ CUtensorMap tmWRow, const uint4* sfWRow, const P16* g16Row,
                     const __grid_constant__ CUtensorMap tmWCol, const uint4* sfWCol, const P16* g16Col,
                     P16* pairDst, size_t prs, unsigned* ovf) {
#if MX8GO12_DEV
  constexpr int K = 256;
  constexpr int C = 256;
  constexpr int K32 = K / 32;  // 8
  constexpr int KB = K / 64;   // 4
  constexpr int NBLOCKS = C / 64;  // 4
  constexpr int TOTAL_TILES = NBLOCKS * (2 * KB);  // 32
  constexpr size_t OFF_BAR = (size_t)NST * W_STG;
  constexpr size_t OFF_XA_ROW = OFF_BAR + 64u;
  constexpr size_t OFF_XA_COL = OFF_XA_ROW + (size_t)R_TILE * (size_t)K;
  constexpr size_t OFF_SFA_ROW = OFF_XA_COL + (size_t)R_TILE * (size_t)K;
  constexpr size_t OFF_SFA_COL = OFF_SFA_ROW + (size_t)NW * (size_t)KB * 32u * sizeof(uint16_t);

  extern __shared__ __align__(1024) uint8_t smraw[];
  const uint32_t s0 = su(smraw);
  const uint32_t pad = (512u - (s0 & 511u)) & 511u;
  const uint32_t sbase = s0 + pad;
  const uint32_t bars = sbase + (uint32_t)OFF_BAR;
  uint4* xaSmRow = reinterpret_cast<uint4*>(smraw + pad + OFF_XA_ROW);
  uint4* xaSmCol = reinterpret_cast<uint4*>(smraw + pad + OFF_XA_COL);
  uint16_t* sfaSmRow = reinterpret_cast<uint16_t*>(smraw + pad + OFF_SFA_ROW);
  uint16_t* sfaSmCol = reinterpret_cast<uint16_t*>(smraw + pad + OFF_SFA_COL);

  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < NST; ++s) {
      mb_init(bars + 8u * (uint32_t)s, 1);
      mb_init(bars + 8u * (uint32_t)(NST + s), NW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  auto issueTile = [&](int nb, int sub, int s) {
    const uint32_t d = sbase + (uint32_t)(s * W_STG);
    const uint32_t fb = bars + (uint32_t)(8 * s);
    mb_expect(fb, (uint32_t)W_STG);
    if (sub < KB) tma2(d, &tmWRow, fb, sub * 64, nb * 64);
    else          tma2(d, &tmWCol, fb, (sub - KB) * 64, nb * 64);
  };
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < NST; ++s) issueTile(0, s, s);
  }

  const size_t row0 = (size_t)blockIdx.x * (size_t)R_TILE;
  const size_t rowA = row0 + (size_t)warp * 16u + (size_t)g;
  const size_t rowB = rowA + 8u;
  const bool liveA = (rowA < prs);
  const bool liveB = (rowB < prs);

  bool badIn = false;
  auto quantPass = [&](const P16* gSrc, uint4* xaDst, uint16_t* sfaDst) {
    const P16* gA = gSrc + (liveA ? rowA * (size_t)K : 0) + t * 8;
    const P16* gB = gSrc + (liveB ? rowB * (size_t)K : 0) + t * 8;
#pragma unroll 1
    for (int kb = 0; kb < KB; ++kb) {
      uint32_t sfWord = 0u;
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const int k32 = kb * 2 + kk;
        const uint4 va = liveA ? *reinterpret_cast<const uint4*>(gA + k32 * 32) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 vb = liveB ? *reinterpret_cast<const uint4*>(gB + k32 * 32) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t ra[4] = {va.x, va.y, va.z, va.w};
        const uint32_t rb[4] = {vb.x, vb.y, vb.z, vb.w};
        float yA[8], yB[8];
        bool nfA = false, nfB = false;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 fa = unpackP162(ra[j]);
          const float2 fb = unpackP162(rb[j]);
          yA[2 * j] = fa.x; yA[2 * j + 1] = fa.y;
          yB[2 * j] = fb.x; yB[2 * j + 1] = fb.y;
          nfA |= !(isfinite(fa.x) && isfinite(fa.y));
          nfB |= !(isfinite(fb.x) && isfinite(fb.y));
        }
        badIn |= (liveA && nfA) || (liveB && nfB);
        float mA = 0.f, mB = 0.f;
        if (liveA) {
#pragma unroll
          for (int i = 0; i < 8; ++i) mA = fmaxf(mA, fabsf(yA[i]));
        }
        if (liveB) {
#pragma unroll
          for (int i = 0; i < 8; ++i) mB = fmaxf(mB, fabsf(yB[i]));
        }
        mA = fmaxf(mA, __shfl_xor_sync(~0u, mA, 1));
        mA = fmaxf(mA, __shfl_xor_sync(~0u, mA, 2));
        mB = fmaxf(mB, __shfl_xor_sync(~0u, mB, 1));
        mB = fmaxf(mB, __shfl_xor_sync(~0u, mB, 2));
        const uint32_t cA = liveA ? ue8m0Of(mA) : 127u;
        const uint32_t cB = liveB ? ue8m0Of(mB) : 127u;
        const float iA = ue8m0Inv(cA), iB = ue8m0Inv(cB);
        const uint32_t q0 = liveA ? e4x4(yA[0] * iA, yA[1] * iA, yA[2] * iA, yA[3] * iA) : 0u;
        const uint32_t q1 = liveB ? e4x4(yB[0] * iB, yB[1] * iB, yB[2] * iB, yB[3] * iB) : 0u;
        const uint32_t q2 = liveA ? e4x4(yA[4] * iA, yA[5] * iA, yA[6] * iA, yA[7] * iA) : 0u;
        const uint32_t q3 = liveB ? e4x4(yB[4] * iB, yB[5] * iB, yB[6] * iB, yB[7] * iB) : 0u;
        xaDst[(warp * K32 + k32) * 32 + lane] = make_uint4(q0, q1, q2, q3);
        const uint32_t sCode = (lane & 1) ? cB : cA;
        sfWord |= (sCode << (8 * kk));
      }
      sfaDst[(warp * KB + kb) * 32 + lane] = (uint16_t)sfWord;
    }
  };

  quantPass(g16Row, xaSmRow, sfaSmRow);
  quantPass(g16Col, xaSmCol, sfaSmCol);
  if (__any_sync(~0u, badIn) && lane == 0 && ovf) atomicExch(ovf, 1u);

  P16* prA = liveA ? (pairDst + rowA * (size_t)C + t * 8) : nullptr;
  P16* prB = liveB ? (pairDst + rowB * (size_t)C + t * 8) : nullptr;

  auto offB = [&](int rowBase, int kk) -> uint32_t {
    const int row = rowBase + (lane >> 4) * 8 + (lane & 7);
    const int ch = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
  };

  int st = 0, par = 0;
  int pst = 0, ppar = 0;
  int issNb = 0, issSub = NST;
  int issued = NST;
  int step = 0;
  bool badOut = false;

  auto runSubPass = [&](int nb, const uint4* sfWPtr, const uint4* xaSrc, const uint16_t* sfaSrc, float acc[8][4]) {
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;
#pragma unroll
    for (int kb = 0; kb < KB; ++kb) {
      if (tid == 0 && step >= 1 && issued < TOTAL_TILES) {
        mb_wait(bars + 8u * (uint32_t)(NST + pst), (uint32_t)ppar);
        issueTile(issNb, issSub, pst);
        ++issued;
        if (++issSub == 2 * KB) { issSub = 0; ++issNb; }
        if (++pst == NST) { pst = 0; ppar ^= 1; }
      }
      __syncwarp();
      mb_wait(bars + 8u * (uint32_t)st, (uint32_t)par);
      const uint32_t wT = sbase + (uint32_t)(st * W_STG);
      const uint4 sw = __ldg(sfWPtr + (nb * KB + kb) * 8 + g);
      const uint32_t sb[8] = {
        sw.x, sw.x >> 16, sw.y, sw.y >> 16,
        sw.z, sw.z >> 16, sw.w, sw.w >> 16
      };
      const uint32_t sA = (uint32_t)sfaSrc[(warp * KB + kb) * 32 + lane];
      const uint4 v0 = xaSrc[(warp * K32 + kb * 2 + 0) * 32 + lane];
      const uint4 v1 = xaSrc[(warp * K32 + kb * 2 + 1) * 32 + lane];
      const uint32_t a0[4] = {v0.x, v0.y, v0.z, v0.w};
      const uint32_t a1[4] = {v1.x, v1.y, v1.z, v1.w};
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        uint32_t b0[4], b1[4];
        ldsm4(b0, wT + offB(p * 16, 0));
        ldsm4(b1, wT + offB(p * 16, 1));
        mx8<0>(acc[2 * p],     a0, b0[0], b0[1], sA, sb[2 * p]);
        mx8<0>(acc[2 * p + 1], a0, b0[2], b0[3], sA, sb[2 * p + 1]);
        mx8<1>(acc[2 * p],     a1, b1[0], b1[1], sA, sb[2 * p]);
        mx8<1>(acc[2 * p + 1], a1, b1[2], b1[3], sA, sb[2 * p + 1]);
      }
      fence_async_smem();
      __syncwarp();
      if (lane == 0) mb_arrive(bars + 8u * (uint32_t)(NST + st));
      if (++st == NST) { st = 0; par ^= 1; }
      ++step;
    }
  };

  auto addP16 = [&](uint4 pw, const float acc[8][4], int qBase, int sub) -> uint4 {
    const uint32_t ps[4] = {pw.x, pw.y, pw.z, pw.w};
    uint32_t o[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 v = unpackP162(ps[k]);
      o[k] = packP162(v.x + acc[qBase + k][sub], v.y + acc[qBase + k][sub + 1]);
      badOut |= packedP162NonFinite(o[k]);
    }
    return make_uint4(o[0], o[1], o[2], o[3]);
  };

  for (int nb = 0; nb < NBLOCKS; ++nb) {
    float acc[8][4];
    // Pass A: GridRow (exact P16 rounding in registers, no store)
    runSubPass(nb, sfWRow, xaSmRow, sfaSmRow, acc);
    uint4 pwA0{}, pwA1{}, pwB0{}, pwB1{};
    if (liveA) {
      pwA0 = addP16(*reinterpret_cast<const uint4*>(prA + nb * 64 + 0),  acc, 0, 0);
      pwA1 = addP16(*reinterpret_cast<const uint4*>(prA + nb * 64 + 32), acc, 4, 0);
    }
    if (liveB) {
      pwB0 = addP16(*reinterpret_cast<const uint4*>(prB + nb * 64 + 0),  acc, 0, 2);
      pwB1 = addP16(*reinterpret_cast<const uint4*>(prB + nb * 64 + 32), acc, 4, 2);
    }
    // Pass B: GridCol (adds onto exact dst_1 in registers, single store to pairDst)
    runSubPass(nb, sfWCol, xaSmCol, sfaSmCol, acc);
    if (liveA) {
      *reinterpret_cast<uint4*>(prA + nb * 64 + 0)  = addP16(pwA0, acc, 0, 0);
      *reinterpret_cast<uint4*>(prA + nb * 64 + 32) = addP16(pwA1, acc, 4, 0);
    }
    if (liveB) {
      *reinterpret_cast<uint4*>(prB + nb * 64 + 0)  = addP16(pwB0, acc, 0, 2);
      *reinterpret_cast<uint4*>(prB + nb * 64 + 32) = addP16(pwB1, acc, 4, 2);
    }
  }
  if (__any_sync(~0u, badOut) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)tmWRow; (void)sfWRow; (void)g16Row; (void)tmWCol; (void)sfWCol; (void)g16Col;
  (void)pairDst; (void)prs; (void)ovf;
#endif
}

bool readyJoined256() {
  if (!resolveTmaEncoder()) return false;
  cudaFuncAttributes pa{};
  if (cudaFuncGetAttributes(&pa, mx8go12ProbeK) != cudaSuccess ||
      pa.maxThreadsPerBlock != 32 || (pa.ptxVersion != 120 && pa.ptxVersion != 121)) {
    (void)cudaGetLastError();
    return false;
  }
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, mx8GridOutJoined256K) != cudaSuccess ||
      a.binaryVersion < 120 || (a.ptxVersion != 120 && a.ptxVersion != 121) ||
      a.maxThreadsPerBlock < NW * 32) {
    (void)cudaGetLastError();
    return false;
  }
  if (cudaFuncSetAttribute(mx8GridOutJoined256K, cudaFuncAttributeMaxDynamicSharedMemorySize,
                           (int)smemBytes(512)) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

bool launchJoined256(const CUtensorMap* tmWRow, const uint4* sfWRow, const void* g16Row,
                     const CUtensorMap* tmWCol, const uint4* sfWCol, const void* g16Col,
                     void* pairDst, size_t prs, unsigned* ovf, cudaStream_t stream) {
  if (!tmWRow || !sfWRow || !g16Row || !tmWCol || !sfWCol || !g16Col || !pairDst || prs == 0) return false;
  const unsigned grid = (unsigned)((prs + (size_t)R_TILE - 1u) / (size_t)R_TILE);
  mx8GridOutJoined256K<<<grid, NW * 32, smemBytes(512), stream>>>(
      *tmWRow, sfWRow, reinterpret_cast<const P16*>(g16Row),
      *tmWCol, sfWCol, reinterpret_cast<const P16*>(g16Col),
      reinterpret_cast<P16*>(pairDst), prs, ovf);
  return true;
}
#endif

}  // namespace mx8go12
#endif
