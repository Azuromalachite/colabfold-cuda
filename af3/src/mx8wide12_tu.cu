// mx8wide12_tu.cu - GeForce/Spark Blackwell (sm_120a / sm_121a) MXFP8 wide-model pair transitions
// (C in {320, 384, 448, 512}, I > 0 && I % 64 == 0: Mol-1, OpenDDE, IntelliFold-2).
//
// Two complementary native kind::mxf8f6f4 (e4m3 + ue8m0/32, native FP32 accum) + SWIZZLE_64B TMA engines:
//   - Single-pass fused (`mx8Wide1PassK`): zero G8 HBM traffic, zero scratch VRAM, unified 8 KB TMA weight ring;
//     instantiated for C=384 (BM=64, 8w, NST=3 -> OpenDDE refiner I <= 768).
//   - L2-chunked 2-pass fused (`lnQuantWide12K` + `mx8WideUpSwiglu12K` + `mx8WideDownRes12K<128>`):
//     4-warp 128x128 (64x64/warp, 4.00 MMAs/ldsm, 49,712 B -> 2 CTAs/SM), BK=64 (zero K-padding for C=320/448),
//     TMA hardware OOB zero-fill on N for C=320/448, covers Mol-1 (320/448), OpenDDE trunk (384), IntelliFold-2 (512).
//
// Guarded strictly by #if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) so multi-arch builds
// (sm_75..121a) stay 100% clean. Zero stack frame / zero spills / KITE pre-fmaxf !isfinite traps across all kernels & packers.
#include "mx8wide12.h"
#if LF_MXFP8_WIDE_SM12
#if LF_MXFP8_WIDE_2P16W_SM12
#include <atomic>
#include <mutex>
#endif
#include <cuda.h>
#include <cuda_fp8.h>
#include <cmath>
#include <cstring>
#include <algorithm>
#if LF_MXFP8_WIDE_BM96_384_SM12 && (LF_MXFP8_WIDE_BM96_SM12 || LF_GOUT_MX8WIDE_SM12)
#include <mutex>
#endif
#include "pair16.h"
#include "tu_common.cuh"

namespace mx8w12 {

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
#define MX8W12_DEV 1
static __global__ void __launch_bounds__(32) mx8w12ProbeK() {}
#else
#define MX8W12_DEV 0
static __global__ void mx8w12ProbeK() {}
#endif

__device__ __forceinline__ uint32_t ue8m0Of(float amax) {
  uint32_t u; memcpy(&u, &amax, 4);
  const int code = (int)((u >> 23) & 0xFFu) - 8 + ((u & 0x7FFFFFu) > 0x600000u);
  return (uint32_t)(code < 1 ? 1 : code > 253 ? 253 : code);
}
__device__ __forceinline__ float ue8m0Inv(uint32_t code) {
  const uint32_t b = (254u - code) << 23; float f; memcpy(&f, &b, 4); return f;
}

#if MX8W12_DEV
__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ float2 ldP16x2(const void* p) { return p2f(*reinterpret_cast<const P162*>(p)); }
__device__ __forceinline__ bool packedP162Bad(uint32_t u) {
#if LF_PAIR_FP16
  return ((u & 0x7C00u) == 0x7C00u) || ((u & 0x7C000000u) == 0x7C000000u);
#else
  return ((u & 0x7F80u) == 0x7F80u) || ((u & 0x7F800000u) == 0x7F800000u);
#endif
}
__device__ __forceinline__ float siluT(float x) {
  float t; asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return x * fmaf(0.5f, t, 0.5f);
}
__device__ __forceinline__ uint32_t e4x2(float a, float b) {
  return (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ uint32_t e4x4(float a, float b, float c, float d) {
  const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return lo | (hi << 16);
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
#endif

// ============================================================================
// FAMILY 1: SINGLE-PASS FUSED WIDE MXFP8 (C=384 BM=64 for I <= 768)
// ============================================================================
__global__ void __launch_bounds__(256)
packW1_1PK(const half* __restrict__ W1, uint8_t* __restrict__ W1_8, uint4* __restrict__ sfW1,
           int C, int I, unsigned* __restrict__ ovf) {
#if MX8W12_DEV
  const int KC = C / 64, nch = I / 64;
  const int total = nch * KC * 16;
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= total) return;
  const int g = idx & 7;
  int rem = idx >> 3;
  const int wn = rem & 1; rem >>= 1;
  const int kc = rem % KC;
  const int j = rem / KC;
  auto packPair = [&](int isB, int ntPair) -> uint32_t {
    uint32_t out32 = 0u;
    for (int sub = 0; sub < 2; ++sub) {
      const int nt = 2 * ntPair + sub;
      const int r32 = nt * 8 + g;
      const int w1Row = j * 128 + wn * 64 + isB * 32 + r32;
      const int srcCol = isB * I + j * 64 + wn * 32 + r32;
      uint32_t s16 = 0u;
      for (int kk = 0; kk < 2; ++kk) {
        const int k0 = kc * 64 + kk * 32;
        // KITE LAW: elementwise !isfinite() + trap strictly BEFORE fmaxf reduction!
        bool nf = false;
#pragma unroll 1
        for (int i = 0; i < 32; ++i)
          nf |= !isfinite(__half2float(W1[(size_t)(k0 + i) * (2 * I) + srcCol]));
        if (nf) {
          if (ovf) atomicExch(ovf, 1u);
#pragma unroll 1
          for (int i = 0; i < 32; ++i) {
            const float v = __half2float(W1[(size_t)(k0 + i) * (2 * I) + srcCol]);
            W1_8[(size_t)w1Row * C + k0 + i] = !isfinite(v) ? uint8_t(0x7Fu) : uint8_t(0);
          }
          s16 |= 0xFFu << (8 * kk);
        } else {
          float am = 0.f;
#pragma unroll 1
          for (int i = 0; i < 32; ++i)
            am = fmaxf(am, fabsf(__half2float(W1[(size_t)(k0 + i) * (2 * I) + srcCol])));
          const uint32_t code = ue8m0Of(am);
          const float inv = ue8m0Inv(code);
#pragma unroll 1
          for (int i = 0; i < 32; ++i)
            W1_8[(size_t)w1Row * C + k0 + i] =
                (uint8_t)__nv_cvt_float_to_fp8(__half2float(W1[(size_t)(k0 + i) * (2 * I) + srcCol]) * inv, __NV_SATFINITE, __NV_E4M3);
          s16 |= code << (8 * kk);
        }
      }
      if (sub) out32 |= (s16 << 16);
      else     out32 |= s16;
    }
    return out32;
  };
  const uint32_t p0 = packPair(0, 0);
  const uint32_t p1 = packPair(0, 1);
  const uint32_t p2 = packPair(1, 0);
  const uint32_t p3 = packPair(1, 1);
  sfW1[idx] = make_uint4(p0, p1, p2, p3);
#else
  (void)W1; (void)W1_8; (void)sfW1; (void)C; (void)I; (void)ovf;
#endif
}

template <int C>
__global__ void __launch_bounds__(256)
packW2_1PK(const half* __restrict__ W2, uint8_t* __restrict__ W2_8, uint32_t* __restrict__ sfW2,
           int I, unsigned* __restrict__ ovf) {
#if MX8W12_DEV
#if LF_MXFP8_WIDE256_SM12
  static_assert((C % 128) == 0, "1P W2 packer supports 128-multiple C (256, 384)");
#else
  static_assert((C % 128) == 0, "1P W2 packer supports 128-multiple C (384)");
#endif
  constexpr int W2_TILE_N = 128, W2_NTILES = C / W2_TILE_N, W2_WN = 64, NP = 4;
  const int nch = I / 64;
  const int total = nch * W2_NTILES * 2 * NP * 8;
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= total) return;
  const int g = idx & 7;
  int rem = idx >> 3;
  const int ltp = rem % NP; rem /= NP;
  const int wn = rem & 1; rem >>= 1;
  const int wt = rem % W2_NTILES;
  const int j = rem / W2_NTILES;
  uint32_t packed = 0u;
  for (int pair = 0; pair < 2; ++pair) {
    const int col = wt * W2_TILE_N + wn * W2_WN + (2 * ltp + pair) * 8 + g;
    uint32_t s16 = 0u;
    for (int kk = 0; kk < 2; ++kk) {
      const int k0 = j * 64 + kk * 32;
      bool nf = false;
#pragma unroll 1
      for (int i = 0; i < 32; ++i)
        nf |= !isfinite(__half2float(W2[(size_t)(k0 + i) * C + col]));
      if (nf) {
        if (ovf) atomicExch(ovf, 1u);
#pragma unroll 1
        for (int i = 0; i < 32; ++i) {
          const float v = __half2float(W2[(size_t)(k0 + i) * C + col]);
          W2_8[(size_t)col * I + k0 + i] = !isfinite(v) ? uint8_t(0x7Fu) : uint8_t(0);
        }
        s16 |= 0xFFu << (8 * kk);
      } else {
        float am = 0.f;
#pragma unroll 1
        for (int i = 0; i < 32; ++i)
          am = fmaxf(am, fabsf(__half2float(W2[(size_t)(k0 + i) * C + col])));
        const uint32_t code = ue8m0Of(am);
        const float inv = ue8m0Inv(code);
#pragma unroll 1
        for (int i = 0; i < 32; ++i)
          W2_8[(size_t)col * I + k0 + i] =
              (uint8_t)__nv_cvt_float_to_fp8(__half2float(W2[(size_t)(k0 + i) * C + col]) * inv, __NV_SATFINITE, __NV_E4M3);
        s16 |= code << (8 * kk);
      }
    }
    if (pair) packed |= (s16 << 16);
    else      packed |= s16;
  }
  sfW2[idx] = packed;
#else
  (void)W2; (void)W2_8; (void)sfW2; (void)I; (void)ovf;
#endif
}

template <int C, int BM, int WM_W, int NST>
struct Cfg1P {
  static constexpr int KC = C / 64;
  static constexpr int WN_W = 2;
  static constexpr int NW = WM_W * WN_W;
  static constexpr int NTH = NW * 32;
  static constexpr int RM = BM / WM_W;
  static constexpr int MT = RM / 16;
  static constexpr int W2_TILE_N = 128;
  static constexpr int W2_NTILES = C / W2_TILE_N;
  static constexpr int W2_WN = W2_TILE_N / 2;
  static constexpr int HW = C / 2;
  static constexpr int NT_W2 = HW / 8;
  static constexpr int W_STG = 128 * 64;       // 8,192 B
  static constexpr int W1_BYTES = 128 * 64;    // 8,192 B
  static constexpr int W2_BYTES = W2_TILE_N * 64;
  static constexpr size_t OFF_W   = 0;
  static constexpr size_t OFF_SX  = (size_t)NST * W_STG;
  static constexpr size_t OFF_SH  = OFF_SX + (size_t)KC * BM * 64;
  static constexpr size_t OFF_SFX = OFF_SH + (size_t)BM * 64;
  static constexpr size_t OFF_SFH = OFF_SFX + (size_t)KC * BM * 2;
  static constexpr size_t OFF_BAR = (OFF_SFH + (size_t)BM * 2 + 15u) & ~size_t(15);
  static constexpr size_t BODY    = OFF_BAR + (size_t)2 * NST * 8;
  static constexpr size_t SMEM    = BODY + 512;
  static_assert((OFF_W & 511) == 0 && (W_STG & 511) == 0, "SWIZZLE_64B TMA base must be 512B-aligned");
  static_assert((C % 128) == 0 && (BM % (WM_W * 16)) == 0 && (BM % NW) == 0, "tile divisibility");
  static_assert((size_t)NW * 16 * 32 * 4 <= OFF_BAR, "epilogue staging fits in SMEM");
};
#if LF_MXFP8_WIDE256_SM12
static_assert(Cfg1P<256,  64, 4, 3>::SMEM == SMEM_1P_256, "SMEM_1P_256 mismatch");
#endif
static_assert(Cfg1P<384,  64, 4, 3>::SMEM == SMEM_1P_384, "SMEM_1P_384 mismatch");

template <int C, int BM, int WM_W, int NST, int MINB>
__global__ void __launch_bounds__(WM_W * 2 * 32, MINB)
mx8Wide1PassK(const __grid_constant__ CUtensorMap tmW1, const __grid_constant__ CUtensorMap tmW2,
              const uint4* __restrict__ sfW1, const uint32_t* __restrict__ sfW2,
              const P16* x, P16* dst,
              const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
              size_t rows, int I, unsigned* __restrict__ ovf) {
#if MX8W12_DEV
  using G = Cfg1P<C, BM, WM_W, NST>;
  constexpr int KC = G::KC, NW = G::NW, RM = G::RM, MT = G::MT;
  constexpr int W2_TILE_N = G::W2_TILE_N, W2_NTILES = G::W2_NTILES, W2_WN = G::W2_WN;
  constexpr int NT_W2 = G::NT_W2, W_STG = G::W_STG;
  constexpr int TILES_PER_CH = KC + W2_NTILES;
  constexpr int N8 = C / 8;

  extern __shared__ __align__(1024) uint8_t smraw[];
  const uint32_t s0 = su(smraw);
  const uint32_t pad = (512u - (s0 & 511u)) & 511u;
  const uint32_t sbase = s0 + pad;
  uint8_t* sg = smraw + pad;

  const uint32_t sW_u  = sbase + (uint32_t)G::OFF_W;
  const uint32_t sX_u  = sbase + (uint32_t)G::OFF_SX;
  const uint32_t sH_u  = sbase + (uint32_t)G::OFF_SH;
  uint8_t*  sX_p  = sg + G::OFF_SX;
  uint8_t*  sH_p  = sg + G::OFF_SH;
  uint16_t* sSfX  = reinterpret_cast<uint16_t*>(sg + G::OFF_SFX);
  uint16_t* sSfH  = reinterpret_cast<uint16_t*>(sg + G::OFF_SFH);
  const uint32_t bars = sbase + (uint32_t)G::OFF_BAR;

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;
  const size_t row0 = (size_t)blockIdx.x * BM;
  const int nch = I / 64;
  const int totalTiles = nch * TILES_PER_CH;

  if (tid == 0) {
    for (int s = 0; s < NST; ++s) {
      mb_init(bars + 8 * s, 1);
      mb_init(bars + 8 * (NST + s), NW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  auto issueTile = [&](int tileIdx, int s) {
    const int j = tileIdx / TILES_PER_CH;
    const int sub = tileIdx - j * TILES_PER_CH;
    const uint32_t d = sW_u + (uint32_t)(s * W_STG);
    const uint32_t fb = bars + (uint32_t)(8 * s);
    if (sub < KC) {
      mb_expect(fb, (uint32_t)G::W1_BYTES);
      tma2(d, &tmW1, fb, sub * 64, j * 128);
    } else {
      const int wt = sub - KC;
      mb_expect(fb, (uint32_t)G::W2_BYTES);
      tma2(d, &tmW2, fb, j * 64, wt * W2_TILE_N);
    }
  };

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < NST; ++s) {
      if (s < totalTiles) issueTile(s, s);
    }
  }

  // ---- Prologue: Fused 2-Pass FP32 LayerNorm + KITE Pre-fmaxf NaN Check + Per-32 MXFP8 Quant -> sX ----
  bool bad = false;
  {
    constexpr int RPW = BM / NW;
    float sc0[8], of0[8], sc1[8], of1[8];
    (void)sc1; (void)of1;
    auto loadParam8 = [](const float* p, int idx8, float (&dst8)[8]) {
      const float4 a = __ldg(reinterpret_cast<const float4*>(p + idx8 * 8));
      const float4 b = __ldg(reinterpret_cast<const float4*>(p + idx8 * 8 + 4));
      dst8[0]=a.x; dst8[1]=a.y; dst8[2]=a.z; dst8[3]=a.w;
      dst8[4]=b.x; dst8[5]=b.y; dst8[6]=b.z; dst8[7]=b.w;
    };
    if (lane < N8) { loadParam8(lnScale, lane, sc0); loadParam8(lnOffset, lane, of0); }
    if constexpr (N8 > 32) {
      if (lane + 32 < N8) { loadParam8(lnScale, lane + 32, sc1); loadParam8(lnOffset, lane + 32, of1); }
    }
    auto unpack8 = [](uint4 u, float (&v)[8]) {
      const uint32_t w[4] = {u.x, u.y, u.z, u.w};
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = ldP16x2(&w[i]);
        v[2 * i] = f.x; v[2 * i + 1] = f.y;
        ss += f.x + f.y;
      }
      return ss;
    };
#pragma unroll 1
    for (int r = 0; r < RPW; ++r) {
      const int rl = warp * RPW + r;
      const size_t gr = row0 + (size_t)rl;
      const bool liveRow = (gr < rows);
      float v0[8], v1[8];
      float sum = 0.f;
      if (liveRow) {
        const uint4* xr = reinterpret_cast<const uint4*>(x + gr * (size_t)C);
        if (lane < N8) sum += unpack8(xr[lane], v0);
        if constexpr (N8 > 32) { if (lane + 32 < N8) sum += unpack8(xr[lane + 32], v1); }
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) { v0[i] = 0.f; v1[i] = 0.f; }
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
      const float mean = sum * (1.f / (float)C);
      float qd = 0.f;
      if (liveRow) {
        if (lane < N8) {
#pragma unroll
          for (int i = 0; i < 8; ++i) { const float d = v0[i] - mean; qd += d * d; }
        }
        if constexpr (N8 > 32) {
          if (lane + 32 < N8) {
#pragma unroll
            for (int i = 0; i < 8; ++i) { const float d = v1[i] - mean; qd += d * d; }
          }
        }
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) qd += __shfl_xor_sync(~0u, qd, o);
      const float inv = (qd == 0.f && isfinite(mean)) ? 0.f : rsqrtf(qd * (1.f / (float)C) + 1e-5f);

      auto quantStore8 = [&](int idx8, const float (&v)[8], const float (&sc)[8], const float (&of)[8], bool activeCol) {
        float y[8];
        bool nf = liveRow && !isfinite(qd);
        if (liveRow && activeCol) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            y[i] = fmaf((v[i] - mean) * inv, sc[i], of[i]);
            nf |= !isfinite(y[i]);
          }
        } else {
#pragma unroll
          for (int i = 0; i < 8; ++i) y[i] = 0.f;
        }
        if (__any_sync(~0u, nf)) { if (lane == 0 && ovf) atomicExch(ovf, 1u); }
        float m = 0.f;
        if (liveRow && activeCol) {
#pragma unroll
          for (int i = 0; i < 8; ++i) m = fmaxf(m, fabsf(y[i]));
        }
        m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
        m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
        const uint32_t code = (liveRow && activeCol) ? ue8m0Of(m) : 127u;
        const float scInv = ue8m0Inv(code);
        const uint32_t qlo = (liveRow && activeCol) ? e4x4(y[0]*scInv, y[1]*scInv, y[2]*scInv, y[3]*scInv) : 0u;
        const uint32_t qhi = (liveRow && activeCol) ? e4x4(y[4]*scInv, y[5]*scInv, y[6]*scInv, y[7]*scInv) : 0u;
        if (activeCol) {
          const int kc = idx8 >> 3;
          const int sub8 = idx8 & 7;
          const int ch16 = sub8 >> 1;
          const int sw = ((ch16 ^ ((rl >> 1) & 3)) << 4) + ((sub8 & 1) << 3);
          *reinterpret_cast<uint2*>(sX_p + (size_t)kc * BM * 64 + rl * 64 + sw) = make_uint2(qlo, qhi);
          if ((idx8 & 3) == 0) {
            reinterpret_cast<uint8_t*>(sSfX + kc * BM + rl)[(idx8 >> 2) & 1] = (uint8_t)code;
          }
        }
      };
      quantStore8(lane, v0, sc0, of0, lane < N8);
      if constexpr (N8 > 32) {
        quantStore8(lane + 32, v1, sc1, of1, lane + 32 < N8);
      }
    }
  }
  __syncthreads();

  float acc[MT][NT_W2][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT_W2; ++nt)
      acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;

  auto offA = [&](int mt, int kk) -> uint32_t {
    const int row = wm * RM + mt * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ch = kk * 2 + (lane >> 4);
    return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
  };
  auto offB = [&](int rowBase, int kk) -> uint32_t {
    const int row = rowBase + (lane >> 4) * 8 + (lane & 7);
    const int ch = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
  };
  const int rA_sf = wm * RM + g + ((lane & 1) << 3);
  const int colOff0 = ((t & 1) << 3) | ((t & 2) << 1);

  int tileIdx = 0;
  auto stepWaitPrefetch = [&](int& sOut, uint32_t& phOut) {
    if (tid == 0 && tileIdx >= 1 && tileIdx - 1 + NST < totalTiles) {
      const int ps = (tileIdx - 1) % NST;
      mb_wait(bars + 8 * (NST + ps), (uint32_t)(((tileIdx - 1) / NST) & 1));
      issueTile(tileIdx - 1 + NST, ps);
    }
    __syncwarp();
    sOut = tileIdx % NST;
    phOut = (uint32_t)((tileIdx / NST) & 1);
    mb_wait(bars + 8 * sOut, phOut);
  };
  auto stepRelease = [&](int s) {
    fence_async_smem();
    __syncwarp();
    if (lane == 0) mb_arrive(bars + 8 * (NST + s));
    ++tileIdx;
  };

  for (int j = 0; j < nch; ++j) {
    float ha[MT][4][4], hb[MT][4][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        ha[mt][k][0] = ha[mt][k][1] = ha[mt][k][2] = ha[mt][k][3] = 0.f;
        hb[mt][k][0] = hb[mt][k][1] = hb[mt][k][2] = hb[mt][k][3] = 0.f;
      }

    for (int kc = 0; kc < KC; ++kc) {
      int s; uint32_t ph;
      stepWaitPrefetch(s, ph);
      const uint32_t wT = sW_u + (uint32_t)(s * W_STG);
      const uint32_t xT = sX_u + (uint32_t)(kc * BM * 64);
      const uint4 sw1 = __ldg(sfW1 + ((j * KC + kc) * 2 + wn) * 8 + g);
      uint32_t sA[MT];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) sA[mt] = (uint32_t)sSfX[kc * BM + rA_sf + mt * 16];

#if LF_MXFP8_WIDE256_SM12
      if constexpr (MINB > 1) {
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          uint32_t aReg[MT][4];
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) ldsm4(aReg[mt], xT + offA(mt, kk));
          uint32_t b[4];
          ldsm4(b, wT + offB(wn * 64 + 0, kk));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            if (kk == 0) { mx8<0>(ha[mt][0], aReg[mt], b[0], b[1], sA[mt], sw1.x); mx8<0>(ha[mt][1], aReg[mt], b[2], b[3], sA[mt], sw1.x >> 16); }
            else         { mx8<1>(ha[mt][0], aReg[mt], b[0], b[1], sA[mt], sw1.x); mx8<1>(ha[mt][1], aReg[mt], b[2], b[3], sA[mt], sw1.x >> 16); }
          }
          ldsm4(b, wT + offB(wn * 64 + 16, kk));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            if (kk == 0) { mx8<0>(ha[mt][2], aReg[mt], b[0], b[1], sA[mt], sw1.y); mx8<0>(ha[mt][3], aReg[mt], b[2], b[3], sA[mt], sw1.y >> 16); }
            else         { mx8<1>(ha[mt][2], aReg[mt], b[0], b[1], sA[mt], sw1.y); mx8<1>(ha[mt][3], aReg[mt], b[2], b[3], sA[mt], sw1.y >> 16); }
          }
          ldsm4(b, wT + offB(wn * 64 + 32, kk));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            if (kk == 0) { mx8<0>(hb[mt][0], aReg[mt], b[0], b[1], sA[mt], sw1.z); mx8<0>(hb[mt][1], aReg[mt], b[2], b[3], sA[mt], sw1.z >> 16); }
            else         { mx8<1>(hb[mt][0], aReg[mt], b[0], b[1], sA[mt], sw1.z); mx8<1>(hb[mt][1], aReg[mt], b[2], b[3], sA[mt], sw1.z >> 16); }
          }
          ldsm4(b, wT + offB(wn * 64 + 48, kk));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            if (kk == 0) { mx8<0>(hb[mt][2], aReg[mt], b[0], b[1], sA[mt], sw1.w); mx8<0>(hb[mt][3], aReg[mt], b[2], b[3], sA[mt], sw1.w >> 16); }
            else         { mx8<1>(hb[mt][2], aReg[mt], b[0], b[1], sA[mt], sw1.w); mx8<1>(hb[mt][3], aReg[mt], b[2], b[3], sA[mt], sw1.w >> 16); }
          }
        }
      } else {
#endif
        const uint32_t sa0 = sw1.x, sa1 = sw1.x >> 16, sa2 = sw1.y, sa3 = sw1.y >> 16;
        const uint32_t sb0 = sw1.z, sb1 = sw1.z >> 16, sb2 = sw1.w, sb3 = sw1.w >> 16;

#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          uint32_t aReg[MT][4];
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) ldsm4(aReg[mt], xT + offA(mt, kk));
          uint32_t b0[4], b1[4], b2[4], b3[4];
          ldsm4(b0, wT + offB(wn * 64 + 0,  kk));
          ldsm4(b1, wT + offB(wn * 64 + 16, kk));
          ldsm4(b2, wT + offB(wn * 64 + 32, kk));
          ldsm4(b3, wT + offB(wn * 64 + 48, kk));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            if (kk == 0) {
              mx8<0>(ha[mt][0], aReg[mt], b0[0], b0[1], sA[mt], sa0);
              mx8<0>(ha[mt][1], aReg[mt], b0[2], b0[3], sA[mt], sa1);
              mx8<0>(ha[mt][2], aReg[mt], b1[0], b1[1], sA[mt], sa2);
              mx8<0>(ha[mt][3], aReg[mt], b1[2], b1[3], sA[mt], sa3);
              mx8<0>(hb[mt][0], aReg[mt], b2[0], b2[1], sA[mt], sb0);
              mx8<0>(hb[mt][1], aReg[mt], b2[2], b2[3], sA[mt], sb1);
              mx8<0>(hb[mt][2], aReg[mt], b3[0], b3[1], sA[mt], sb2);
              mx8<0>(hb[mt][3], aReg[mt], b3[2], b3[3], sA[mt], sb3);
            } else {
              mx8<1>(ha[mt][0], aReg[mt], b0[0], b0[1], sA[mt], sa0);
              mx8<1>(ha[mt][1], aReg[mt], b0[2], b0[3], sA[mt], sa1);
              mx8<1>(ha[mt][2], aReg[mt], b1[0], b1[1], sA[mt], sa2);
              mx8<1>(ha[mt][3], aReg[mt], b1[2], b1[3], sA[mt], sa3);
              mx8<1>(hb[mt][0], aReg[mt], b2[0], b2[1], sA[mt], sb0);
              mx8<1>(hb[mt][1], aReg[mt], b2[2], b2[3], sA[mt], sb1);
              mx8<1>(hb[mt][2], aReg[mt], b3[0], b3[1], sA[mt], sb2);
              mx8<1>(hb[mt][3], aReg[mt], b3[2], b3[3], sA[mt], sb3);
            }
          }
        }
#if LF_MXFP8_WIDE256_SM12
      }
#endif
      stepRelease(s);
    }

#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int rl0 = wm * RM + mt * 16 + g, rl1 = rl0 + 8;
      const size_t gr0 = row0 + (size_t)rl0, gr1 = row0 + (size_t)rl1;
      bool nfLo = false, nfHi = false;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float v0 = siluT(ha[mt][k][0]) * hb[mt][k][0];
        const float v1 = siluT(ha[mt][k][1]) * hb[mt][k][1];
        const float v2 = siluT(ha[mt][k][2]) * hb[mt][k][2];
        const float v3 = siluT(ha[mt][k][3]) * hb[mt][k][3];
        ha[mt][k][0] = v0; ha[mt][k][1] = v1; ha[mt][k][2] = v2; ha[mt][k][3] = v3;
        nfLo |= !(isfinite(v0) && isfinite(v1));
        nfHi |= !(isfinite(v2) && isfinite(v3));
      }
      const bool rowBad = ((gr0 < rows) && nfLo) || ((gr1 < rows) && nfHi);
      if (__any_sync(~0u, rowBad)) { if (lane == 0 && ovf) atomicExch(ovf, 1u); }
      float mlo = 0.f, mhi = 0.f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        mlo = fmaxf(mlo, fmaxf(fabsf(ha[mt][k][0]), fabsf(ha[mt][k][1])));
        mhi = fmaxf(mhi, fmaxf(fabsf(ha[mt][k][2]), fabsf(ha[mt][k][3])));
      }
      mlo = fmaxf(mlo, __shfl_xor_sync(~0u, mlo, 1));
      mlo = fmaxf(mlo, __shfl_xor_sync(~0u, mlo, 2));
      mhi = fmaxf(mhi, __shfl_xor_sync(~0u, mhi, 1));
      mhi = fmaxf(mhi, __shfl_xor_sync(~0u, mhi, 2));
      const uint32_t clo = (gr0 < rows) ? ue8m0Of(mlo) : 127u;
      const uint32_t chi = (gr1 < rows) ? ue8m0Of(mhi) : 127u;
      const float ilo = ue8m0Inv(clo), ihi = ue8m0Inv(chi);
      if (t == 0) {
        reinterpret_cast<uint8_t*>(sSfH)[rl0 * 2 + wn] = (uint8_t)clo;
        reinterpret_cast<uint8_t*>(sSfH)[rl1 * 2 + wn] = (uint8_t)chi;
      }
      auto storeHRow = [&](int rl, int sub, float inv) {
        const uint32_t q0 = e4x2(ha[mt][0][sub] * inv, ha[mt][0][sub + 1] * inv);
        const uint32_t q1 = e4x2(ha[mt][1][sub] * inv, ha[mt][1][sub + 1] * inv);
        const uint32_t q2 = e4x2(ha[mt][2][sub] * inv, ha[mt][2][sub + 1] * inv);
        const uint32_t q3 = e4x2(ha[mt][3][sub] * inv, ha[mt][3][sub + 1] * inv);
        const uint32_t p01 = __shfl_xor_sync(~0u, (t & 1) ? q0 : q1, 1);
        const uint32_t p23 = __shfl_xor_sync(~0u, (t & 1) ? q2 : q3, 1);
        const uint32_t w0 = (t & 1) ? (p01 | (q1 << 16)) : (q0 | (p01 << 16));
        const uint32_t w1 = (t & 1) ? (p23 | (q3 << 16)) : (q2 | (p23 << 16));
        const int sw0 = ((wn * 2)     ^ ((rl >> 1) & 3)) << 4;
        const int sw1 = ((wn * 2 + 1) ^ ((rl >> 1) & 3)) << 4;
        *reinterpret_cast<uint32_t*>(sH_p + rl * 64 + sw0 + colOff0) = w0;
        *reinterpret_cast<uint32_t*>(sH_p + rl * 64 + sw1 + colOff0) = w1;
      };
      storeHRow(rl0, 0, ilo);
      storeHRow(rl1, 2, ihi);
    }
    auto pairBar = [&]() {
      if (wm == 0)      asm volatile("barrier.cta.sync 1, 64;\n" ::: "memory");
      else if (wm == 1) asm volatile("barrier.cta.sync 2, 64;\n" ::: "memory");
      else if (wm == 2) asm volatile("barrier.cta.sync 3, 64;\n" ::: "memory");
      else              asm volatile("barrier.cta.sync 4, 64;\n" ::: "memory");
    };
    pairBar();

    uint32_t hReg[2][MT][4];
    uint32_t sH_sf[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      sH_sf[mt] = (uint32_t)sSfH[rA_sf + mt * 16];
      ldsm4(hReg[0][mt], sH_u + offA(mt, 0));
      ldsm4(hReg[1][mt], sH_u + offA(mt, 1));
    }
    pairBar();

    constexpr int W2_N8 = W2_WN / 8;
    constexpr int W2_NP = W2_WN / 16;
    for (int wt = 0; wt < W2_NTILES; ++wt) {
      int s; uint32_t ph;
      stepWaitPrefetch(s, ph);
      const uint32_t wT = sW_u + (uint32_t)(s * W_STG);
      const uint32_t* sf2Base = sfW2 + ((j * W2_NTILES + wt) * 2 + wn) * (W2_NP * 8) + g;
#if LF_MXFP8_WIDE256_SM12
      if constexpr (MINB > 1) {
#pragma unroll
        for (int p = 0; p < W2_NP; ++p) {
          const uint32_t sf2p = __ldg(sf2Base + p * 8);
          const int nt0 = wt * W2_N8 + 2 * p;
          uint32_t b[4];
          ldsm4(b, wT + offB(wn * W2_WN + p * 16, 0));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            mx8<0>(acc[mt][nt0],     hReg[0][mt], b[0], b[1], sH_sf[mt], sf2p);
            mx8<0>(acc[mt][nt0 + 1], hReg[0][mt], b[2], b[3], sH_sf[mt], sf2p >> 16);
          }
          ldsm4(b, wT + offB(wn * W2_WN + p * 16, 1));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            mx8<1>(acc[mt][nt0],     hReg[1][mt], b[0], b[1], sH_sf[mt], sf2p);
            mx8<1>(acc[mt][nt0 + 1], hReg[1][mt], b[2], b[3], sH_sf[mt], sf2p >> 16);
          }
        }
      } else {
#endif
        uint32_t sf2[W2_NP];
#pragma unroll
        for (int p = 0; p < W2_NP; ++p) sf2[p] = __ldg(sf2Base + p * 8);

#pragma unroll
        for (int p = 0; p < W2_NP; ++p) {
          const uint32_t sfb0 = sf2[p], sfb1 = sf2[p] >> 16;
          const int nt0 = wt * W2_N8 + 2 * p;
          uint32_t b0[4], b1[4];
          ldsm4(b0, wT + offB(wn * W2_WN + p * 16, 0));
          ldsm4(b1, wT + offB(wn * W2_WN + p * 16, 1));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            mx8<0>(acc[mt][nt0],     hReg[0][mt], b0[0], b0[1], sH_sf[mt], sfb0);
            mx8<0>(acc[mt][nt0 + 1], hReg[0][mt], b0[2], b0[3], sH_sf[mt], sfb1);
            mx8<1>(acc[mt][nt0],     hReg[1][mt], b1[0], b1[1], sH_sf[mt], sfb0);
            mx8<1>(acc[mt][nt0 + 1], hReg[1][mt], b1[2], b1[3], sH_sf[mt], sfb1);
          }
        }
#if LF_MXFP8_WIDE256_SM12
      }
#endif
      stepRelease(s);
    }
  }

  __syncthreads();
  float* Ys = reinterpret_cast<float*>(sg) + warp * 16 * 32;
  constexpr int W2_N8 = W2_WN / 8;
  constexpr int W2_Q32 = W2_WN / 32;

#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
    for (int wt = 0; wt < W2_NTILES; ++wt) {
#pragma unroll
      for (int q = 0; q < W2_Q32; ++q) {
        const int ntBase = wt * W2_N8 + q * 4;
        const int colBase = wt * W2_TILE_N + wn * W2_WN + q * 32;
#pragma unroll
        for (int e8 = 0; e8 < 4; ++e8) {
          const int c = (e8 * 8 + 2 * t) ^ ((g & 3) << 3);
          *reinterpret_cast<float2*>(Ys + g * 32 + c)       = make_float2(acc[mt][ntBase + e8][0], acc[mt][ntBase + e8][1]);
          *reinterpret_cast<float2*>(Ys + (g + 8) * 32 + c) = make_float2(acc[mt][ntBase + e8][2], acc[mt][ntBase + e8][3]);
        }
        __syncwarp();
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int rl = i * 4 + (lane >> 3), cl = (lane & 7) * 4;
          const int clSw = ((lane & 7) ^ ((rl & 3) << 1)) * 4;
          const size_t row = row0 + (size_t)(wm * RM + mt * 16 + rl);
          if (row < rows) {
            const float4 a4 = *reinterpret_cast<const float4*>(Ys + rl * 32 + clSw);
            uint2* dp = reinterpret_cast<uint2*>(dst + row * (size_t)C + colBase + cl);
            const uint2 cur = *dp;
            const float2 f0 = ldP16x2(&cur.x);
            const float2 f1 = ldP16x2(&cur.y);
            const float v0 = f0.x + a4.x, v1 = f0.y + a4.y, v2 = f1.x + a4.z, v3 = f1.y + a4.w;
            const P162 o0 = f2p(v0, v1);
            const P162 o1 = f2p(v2, v3);
            uint2 out2;
            memcpy(&out2.x, &o0, 4); memcpy(&out2.y, &o1, 4);
            bad |= packedP162Bad(out2.x) || packedP162Bad(out2.y);
            *dp = out2;
          }
        }
        __syncwarp();
      }
    }
  }
  if (__any_sync(~0u, bad) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)tmW1; (void)tmW2; (void)sfW1; (void)sfW2; (void)x; (void)dst; (void)lnScale; (void)lnOffset; (void)rows; (void)I; (void)ovf;
#endif
}

#if LF_MXFP8_WIDE320_1P_SM12
// KITE-safe W2 packer for C=320 single-pass (2 full 128-col tiles + 1 balanced 64-col tail tile: wn=0 [256..287], wn=1 [288..319]).
static __global__ void __launch_bounds__(256)
packW2_1P320K(const half* __restrict__ W2, uint8_t* __restrict__ W2_8, uint32_t* __restrict__ sfW2,
              int I, unsigned* __restrict__ ovf) {
#if MX8W12_DEV
  constexpr int C = 320, W2_NTILES = 3, NP = 4;
  const int nch = I / 64;
  const int total = nch * W2_NTILES * 2 * NP * 8;
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= total) return;
  const int g = idx & 7;
  int rem = idx >> 3;
  const int ltp = rem % NP; rem /= NP;
  const int wn = rem & 1; rem >>= 1;
  const int wt = rem % W2_NTILES;
  const int j = rem / W2_NTILES;
  const int tileCols = (wt < 2) ? 128 : 64;
  const int wnCols = tileCols >> 1;
  const int wnNp = wnCols >> 4;
  if (ltp >= wnNp) { sfW2[idx] = 0x7F7F7F7Fu; return; }
  uint32_t packed = 0u;
  for (int pair = 0; pair < 2; ++pair) {
    const int col = wt * 128 + wn * wnCols + (2 * ltp + pair) * 8 + g;
    uint32_t s16 = 0u;
    for (int kk = 0; kk < 2; ++kk) {
      const int k0 = j * 64 + kk * 32;
      bool nf = false;
#pragma unroll 1
      for (int i = 0; i < 32; ++i)
        nf |= !isfinite(__half2float(W2[(size_t)(k0 + i) * C + col]));
      if (nf) {
        if (ovf) atomicExch(ovf, 1u);
#pragma unroll 1
        for (int i = 0; i < 32; ++i) {
          const float v = __half2float(W2[(size_t)(k0 + i) * C + col]);
          W2_8[(size_t)col * I + k0 + i] = !isfinite(v) ? uint8_t(0x7Fu) : uint8_t(0);
        }
        s16 |= 0xFFu << (8 * kk);
      } else {
        float am = 0.f;
#pragma unroll 1
        for (int i = 0; i < 32; ++i)
          am = fmaxf(am, fabsf(__half2float(W2[(size_t)(k0 + i) * C + col])));
        const uint32_t code = ue8m0Of(am);
        const float inv = ue8m0Inv(code);
#pragma unroll 1
        for (int i = 0; i < 32; ++i)
          W2_8[(size_t)col * I + k0 + i] =
              (uint8_t)__nv_cvt_float_to_fp8(__half2float(W2[(size_t)(k0 + i) * C + col]) * inv, __NV_SATFINITE, __NV_E4M3);
        s16 |= code << (8 * kk);
      }
    }
    if (pair) packed |= (s16 << 16);
    else      packed |= s16;
  }
  sfW2[idx] = packed;
#else
  (void)W2; (void)W2_8; (void)sfW2; (void)I; (void)ovf;
#endif
}

struct Cfg1P320 {
  static constexpr int C = 320, BM = 48, WM_W = 3, WN_W = 2, NW = 6, NST = 3;
  static constexpr int KC = 5, RM = 16, W2_NTILES = 3, NT_W2 = 20, W_STG = 128 * 64;
  static constexpr size_t OFF_W   = 0;
  static constexpr size_t OFF_SX  = (size_t)NST * W_STG;
  static constexpr size_t OFF_SH  = OFF_SX + (size_t)KC * BM * 64;
  static constexpr size_t OFF_SFX = OFF_SH + (size_t)BM * 64;
  static constexpr size_t OFF_SFH = OFF_SFX + (size_t)KC * BM * 2;
  static constexpr size_t OFF_BAR = (OFF_SFH + (size_t)BM * 2 + 15u) & ~size_t(15);
  static constexpr size_t BODY    = OFF_BAR + (size_t)2 * NST * 8;
  static constexpr size_t SMEM    = BODY + 512;
  static_assert((OFF_W & 511) == 0 && (W_STG & 511) == 0, "SWIZZLE_64B 512B align");
  static_assert((size_t)NW * 16 * 32 * 4 <= OFF_BAR, "epilogue staging fits");
};
static_assert(Cfg1P320::SMEM == SMEM_1P_320 && SMEM_1P_320 <= 50176u, "SMEM_1P_320 2-CTA/SM budget");

// Single-pass zero-scratch 2-CTA/SM MXFP8 transition for Mol-1 (C=320, BM=48, 3x2=6w, NST=3, 168 regs, 0 B spills).
// 0-ULP bit-exact to 2P_L2 (same LN, SwiGLU, UE8M0 quantization, and kind::mxf8f6f4 MMA accumulation order).
static __global__ void __launch_bounds__(192, 2)
mx8Wide1Pass320K(const __grid_constant__ CUtensorMap tmW1, const __grid_constant__ CUtensorMap tmW2,
                 const uint4* __restrict__ sfW1, const uint32_t* __restrict__ sfW2,
                 const P16* x, P16* dst,
                 const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
                 size_t rows, int I, unsigned* __restrict__ ovf) {
#if MX8W12_DEV
  using G = Cfg1P320;
  constexpr int C = G::C, BM = G::BM, KC = G::KC, NW = G::NW, RM = G::RM, NST = G::NST;
  constexpr int W2_NTILES = G::W2_NTILES, NT_W2 = G::NT_W2, W_STG = G::W_STG;
  constexpr int TILES_PER_CH = KC + W2_NTILES, N8 = C / 8;

  extern __shared__ __align__(1024) uint8_t smraw[];
  const uint32_t s0 = su(smraw), pad = (512u - (s0 & 511u)) & 511u, sbase = s0 + pad;
  uint8_t* sg = smraw + pad;
  const uint32_t bars = sbase + (uint32_t)G::OFF_BAR;

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;
  const size_t row0 = (size_t)blockIdx.x * BM;
  const int nch = I / 64, totalTiles = nch * TILES_PER_CH;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < NST; ++s) {
      mb_init(bars + 8 * s, 1);
      mb_init(bars + 8 * (NST + s), NW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  auto issueJS = [&](int j, int sub, int s) {
    const uint32_t d = sbase + (uint32_t)(s * W_STG), fb = bars + (uint32_t)(8 * s);
    mb_expect(fb, (uint32_t)W_STG);
    if (sub < KC) tma2(d, &tmW1, fb, sub * 64, j * 128);
    else          tma2(d, &tmW2, fb, j * 64, (sub - KC) * 128);
  };
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < NST; ++s) if (s < totalTiles) issueJS(0, s, s);
  }

  bool bad = false;
  {
    uint8_t* sX_p = sg + G::OFF_SX;
    uint16_t* sSfX = reinterpret_cast<uint16_t*>(sg + G::OFF_SFX);
    constexpr int RPW = BM / NW;
    float sc0[8], of0[8], sc1[8], of1[8];
    (void)sc1; (void)of1;
    auto loadParam8 = [](const float* p, int idx8, float (&dst8)[8]) {
      const float4 a = __ldg(reinterpret_cast<const float4*>(p + idx8 * 8));
      const float4 b = __ldg(reinterpret_cast<const float4*>(p + idx8 * 8 + 4));
      dst8[0]=a.x; dst8[1]=a.y; dst8[2]=a.z; dst8[3]=a.w;
      dst8[4]=b.x; dst8[5]=b.y; dst8[6]=b.z; dst8[7]=b.w;
    };
    loadParam8(lnScale, lane, sc0); loadParam8(lnOffset, lane, of0);
    if (lane + 32 < N8) { loadParam8(lnScale, lane + 32, sc1); loadParam8(lnOffset, lane + 32, of1); }
    auto unpack8 = [](uint4 u, float (&v)[8]) {
      const uint32_t w[4] = {u.x, u.y, u.z, u.w};
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = ldP16x2(&w[i]);
        v[2 * i] = f.x; v[2 * i + 1] = f.y;
        ss += f.x + f.y;
      }
      return ss;
    };
#pragma unroll 1
    for (int r = 0; r < RPW; ++r) {
      const int rl = warp * RPW + r;
      const size_t gr = row0 + (size_t)rl;
      const bool liveRow = (gr < rows);
      float v0[8], v1[8], sum = 0.f;
      (void)v1;
      if (liveRow) {
        const uint4* xr = reinterpret_cast<const uint4*>(x + gr * (size_t)C);
        sum += unpack8(xr[lane], v0);
        if (lane + 32 < N8) sum += unpack8(xr[lane + 32], v1);
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) { v0[i] = 0.f; v1[i] = 0.f; }
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
      const float mean = sum * (1.f / (float)C);
      float qd = 0.f;
      if (liveRow) {
#pragma unroll
        for (int i = 0; i < 8; ++i) { const float d = v0[i] - mean; qd += d * d; }
        if (lane + 32 < N8) {
#pragma unroll
          for (int i = 0; i < 8; ++i) { const float d = v1[i] - mean; qd += d * d; }
        }
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) qd += __shfl_xor_sync(~0u, qd, o);
      const float inv = (qd == 0.f && isfinite(mean)) ? 0.f : rsqrtf(qd * (1.f / (float)C) + 1e-5f);
      auto quantStore8 = [&](int idx8, const float (&v)[8], const float (&sc)[8], const float (&of)[8], bool activeCol) {
        float y[8];
        bool nf = liveRow && !isfinite(qd);
        if (liveRow && activeCol) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            y[i] = fmaf((v[i] - mean) * inv, sc[i], of[i]);
            nf |= !isfinite(y[i]);
          }
        } else {
#pragma unroll
          for (int i = 0; i < 8; ++i) y[i] = 0.f;
        }
        if (__any_sync(~0u, nf) && lane == 0 && ovf) atomicExch(ovf, 1u);
        float m = 0.f;
        if (liveRow && activeCol) {
#pragma unroll
          for (int i = 0; i < 8; ++i) m = fmaxf(m, fabsf(y[i]));
        }
        m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
        m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
        const uint32_t code = (liveRow && activeCol) ? ue8m0Of(m) : 127u;
        const float scInv = ue8m0Inv(code);
        const uint32_t qlo = (liveRow && activeCol) ? e4x4(y[0]*scInv, y[1]*scInv, y[2]*scInv, y[3]*scInv) : 0u;
        const uint32_t qhi = (liveRow && activeCol) ? e4x4(y[4]*scInv, y[5]*scInv, y[6]*scInv, y[7]*scInv) : 0u;
        if (activeCol) {
          const int kc = idx8 >> 3, sub8 = idx8 & 7, ch16 = sub8 >> 1;
          const int sw = ((ch16 ^ ((rl >> 1) & 3)) << 4) + ((sub8 & 1) << 3);
          *reinterpret_cast<uint2*>(sX_p + (size_t)kc * BM * 64 + rl * 64 + sw) = make_uint2(qlo, qhi);
          if ((idx8 & 3) == 0) reinterpret_cast<uint8_t*>(sSfX + kc * BM + rl)[(idx8 >> 2) & 1] = (uint8_t)code;
        }
      };
      quantStore8(lane, v0, sc0, of0, true);
      quantStore8(lane + 32, v1, sc1, of1, lane + 32 < N8);
    }
  }
  __syncthreads();

  float acc[NT_W2][4];
#pragma unroll
  for (int nt = 0; nt < NT_W2; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;

  auto offA = [&](int kk) -> uint32_t {
    const int row = wm * RM + ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ch = kk * 2 + (lane >> 4);
    return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
  };
  auto offB = [&](int rowBase, int kk) -> uint32_t {
    const int row = rowBase + (lane >> 4) * 8 + (lane & 7);
    const int ch = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
  };
  const int rA_sf = wm * RM + g + ((lane & 1) << 3);
  const int colOff0 = ((t & 1) << 3) | ((t & 2) << 1);

  int curS = 0, prvS = 0, issJ = 0, issSub = NST, step = 0;
  uint32_t curPar = 0, prvPar = 0;
  auto stepWait = [&]() -> int {
    if (tid == 0 && step >= 1 && issJ < nch) {
      mb_wait(bars + 8 * (NST + prvS), prvPar);
      issueJS(issJ, issSub, prvS);
      if (++issSub == TILES_PER_CH) { issSub = 0; ++issJ; }
    }
    __syncwarp();
    mb_wait(bars + 8 * curS, curPar);
    return curS;
  };
  auto stepRel = [&](int s) {
    fence_async_smem();
    __syncwarp();
    if (lane == 0) mb_arrive(bars + 8 * (NST + s));
    prvS = curS; prvPar = curPar;
    if (++curS == NST) { curS = 0; curPar ^= 1u; }
    ++step;
  };

#pragma unroll 1
  for (int j = 0; j < nch; ++j) {
    float ha[4][4], hb[4][4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      ha[k][0] = ha[k][1] = ha[k][2] = ha[k][3] = 0.f;
      hb[k][0] = hb[k][1] = hb[k][2] = hb[k][3] = 0.f;
    }

#pragma unroll 1
    for (int kc = 0; kc < KC; ++kc) {
      const int s = stepWait();
      const uint32_t wT = sbase + (uint32_t)(s * W_STG);
      const uint32_t xT = sbase + (uint32_t)G::OFF_SX + (uint32_t)(kc * BM * 64);
      const uint4 sw1 = __ldg(sfW1 + ((j * KC + kc) * 2 + wn) * 8 + g);
      const uint32_t sA0 = (uint32_t)reinterpret_cast<const uint16_t*>(sg + G::OFF_SFX)[kc * BM + rA_sf];
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        uint32_t aReg[4];
        ldsm4(aReg, xT + offA(kk));
        uint32_t b[4];
        ldsm4(b, wT + offB(wn * 64 + 0, kk));
        if (kk == 0) { mx8<0>(ha[0], aReg, b[0], b[1], sA0, sw1.x); mx8<0>(ha[1], aReg, b[2], b[3], sA0, sw1.x >> 16); }
        else         { mx8<1>(ha[0], aReg, b[0], b[1], sA0, sw1.x); mx8<1>(ha[1], aReg, b[2], b[3], sA0, sw1.x >> 16); }
        ldsm4(b, wT + offB(wn * 64 + 16, kk));
        if (kk == 0) { mx8<0>(ha[2], aReg, b[0], b[1], sA0, sw1.y); mx8<0>(ha[3], aReg, b[2], b[3], sA0, sw1.y >> 16); }
        else         { mx8<1>(ha[2], aReg, b[0], b[1], sA0, sw1.y); mx8<1>(ha[3], aReg, b[2], b[3], sA0, sw1.y >> 16); }
        ldsm4(b, wT + offB(wn * 64 + 32, kk));
        if (kk == 0) { mx8<0>(hb[0], aReg, b[0], b[1], sA0, sw1.z); mx8<0>(hb[1], aReg, b[2], b[3], sA0, sw1.z >> 16); }
        else         { mx8<1>(hb[0], aReg, b[0], b[1], sA0, sw1.z); mx8<1>(hb[1], aReg, b[2], b[3], sA0, sw1.z >> 16); }
        ldsm4(b, wT + offB(wn * 64 + 48, kk));
        if (kk == 0) { mx8<0>(hb[2], aReg, b[0], b[1], sA0, sw1.w); mx8<0>(hb[3], aReg, b[2], b[3], sA0, sw1.w >> 16); }
        else         { mx8<1>(hb[2], aReg, b[0], b[1], sA0, sw1.w); mx8<1>(hb[3], aReg, b[2], b[3], sA0, sw1.w >> 16); }
      }
      stepRel(s);
    }

    {
      uint8_t* sH_p = sg + G::OFF_SH;
      uint16_t* sSfH = reinterpret_cast<uint16_t*>(sg + G::OFF_SFH);
      const int rl0 = wm * RM + g, rl1 = rl0 + 8;
      const size_t gr0 = row0 + (size_t)rl0, gr1 = row0 + (size_t)rl1;
      bool nfLo = false, nfHi = false;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float v0 = siluT(ha[k][0]) * hb[k][0], v1 = siluT(ha[k][1]) * hb[k][1];
        const float v2 = siluT(ha[k][2]) * hb[k][2], v3 = siluT(ha[k][3]) * hb[k][3];
        ha[k][0] = v0; ha[k][1] = v1; ha[k][2] = v2; ha[k][3] = v3;
        nfLo |= !(isfinite(v0) && isfinite(v1));
        nfHi |= !(isfinite(v2) && isfinite(v3));
      }
      if (__any_sync(~0u, ((gr0 < rows) && nfLo) || ((gr1 < rows) && nfHi)) && lane == 0 && ovf) atomicExch(ovf, 1u);
      float mlo = 0.f, mhi = 0.f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        mlo = fmaxf(mlo, fmaxf(fabsf(ha[k][0]), fabsf(ha[k][1])));
        mhi = fmaxf(mhi, fmaxf(fabsf(ha[k][2]), fabsf(ha[k][3])));
      }
      mlo = fmaxf(mlo, __shfl_xor_sync(~0u, mlo, 1)); mlo = fmaxf(mlo, __shfl_xor_sync(~0u, mlo, 2));
      mhi = fmaxf(mhi, __shfl_xor_sync(~0u, mhi, 1)); mhi = fmaxf(mhi, __shfl_xor_sync(~0u, mhi, 2));
      const uint32_t clo = (gr0 < rows) ? ue8m0Of(mlo) : 127u;
      const uint32_t chi = (gr1 < rows) ? ue8m0Of(mhi) : 127u;
      const float ilo = ue8m0Inv(clo), ihi = ue8m0Inv(chi);
      if (t == 0) {
        reinterpret_cast<uint8_t*>(sSfH)[rl0 * 2 + wn] = (uint8_t)clo;
        reinterpret_cast<uint8_t*>(sSfH)[rl1 * 2 + wn] = (uint8_t)chi;
      }
      auto storeHRow = [&](int rl, int sub, float inv) {
        const uint32_t q0 = e4x2(ha[0][sub] * inv, ha[0][sub + 1] * inv);
        const uint32_t q1 = e4x2(ha[1][sub] * inv, ha[1][sub + 1] * inv);
        const uint32_t q2 = e4x2(ha[2][sub] * inv, ha[2][sub + 1] * inv);
        const uint32_t q3 = e4x2(ha[3][sub] * inv, ha[3][sub + 1] * inv);
        const uint32_t p01 = __shfl_xor_sync(~0u, (t & 1) ? q0 : q1, 1);
        const uint32_t p23 = __shfl_xor_sync(~0u, (t & 1) ? q2 : q3, 1);
        const uint32_t w0 = (t & 1) ? (p01 | (q1 << 16)) : (q0 | (p01 << 16));
        const uint32_t w1 = (t & 1) ? (p23 | (q3 << 16)) : (q2 | (p23 << 16));
        const int sw0 = ((wn * 2)     ^ ((rl >> 1) & 3)) << 4;
        const int sw1 = ((wn * 2 + 1) ^ ((rl >> 1) & 3)) << 4;
        *reinterpret_cast<uint32_t*>(sH_p + rl * 64 + sw0 + colOff0) = w0;
        *reinterpret_cast<uint32_t*>(sH_p + rl * 64 + sw1 + colOff0) = w1;
      };
      storeHRow(rl0, 0, ilo);
      storeHRow(rl1, 2, ihi);
    }
    auto pairBar = [&]() {
      if (wm == 0)      asm volatile("barrier.cta.sync 1, 64;\n" ::: "memory");
      else if (wm == 1) asm volatile("barrier.cta.sync 2, 64;\n" ::: "memory");
      else              asm volatile("barrier.cta.sync 3, 64;\n" ::: "memory");
    };
    pairBar();

    uint32_t hReg0[4], hReg1[4];
    const uint32_t sH_sf0 = (uint32_t)reinterpret_cast<const uint16_t*>(sg + G::OFF_SFH)[rA_sf];
    const uint32_t sH_u = sbase + (uint32_t)G::OFF_SH;
    ldsm4(hReg0, sH_u + offA(0));
    ldsm4(hReg1, sH_u + offA(1));
    pairBar();

#pragma unroll
    for (int wt = 0; wt < W2_NTILES; ++wt) {
      const int s = stepWait();
      const uint32_t wT = sbase + (uint32_t)(s * W_STG);
      const int wnCols = (wt < 2) ? 64 : 32;
      const int wnNp = (wt < 2) ? 4 : 2;
      const uint32_t* sf2Base = sfW2 + ((j * W2_NTILES + wt) * 2 + wn) * (4 * 8) + g;
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        if (p < wnNp) {
          const uint32_t sf2p = __ldg(sf2Base + p * 8);
          const int nt0 = wt * 8 + 2 * p;
          uint32_t b[4];
          ldsm4(b, wT + offB(wn * wnCols + p * 16, 0));
          mx8<0>(acc[nt0],     hReg0, b[0], b[1], sH_sf0, sf2p);
          mx8<0>(acc[nt0 + 1], hReg0, b[2], b[3], sH_sf0, sf2p >> 16);
          ldsm4(b, wT + offB(wn * wnCols + p * 16, 1));
          mx8<1>(acc[nt0],     hReg1, b[0], b[1], sH_sf0, sf2p);
          mx8<1>(acc[nt0 + 1], hReg1, b[2], b[3], sH_sf0, sf2p >> 16);
        }
      }
      stepRel(s);
    }
  }

  __syncthreads();
  float* Ys = reinterpret_cast<float*>(sg) + warp * 16 * 32;
#pragma unroll
  for (int wt = 0; wt < W2_NTILES; ++wt) {
    const int wnCols = (wt < 2) ? 64 : 32;
    const int wnQ32 = (wt < 2) ? 2 : 1;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      if (q >= wnQ32) continue;
      const int ntBase = wt * 8 + q * 4;
      const int colBase = wt * 128 + wn * wnCols + q * 32;
#pragma unroll
      for (int e8 = 0; e8 < 4; ++e8) {
        const int c = (e8 * 8 + 2 * t) ^ ((g & 3) << 3);
        *reinterpret_cast<float2*>(Ys + g * 32 + c)       = make_float2(acc[ntBase + e8][0], acc[ntBase + e8][1]);
        *reinterpret_cast<float2*>(Ys + (g + 8) * 32 + c) = make_float2(acc[ntBase + e8][2], acc[ntBase + e8][3]);
      }
      __syncwarp();
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int rl = i * 4 + (lane >> 3), cl = (lane & 7) * 4;
        const int clSw = ((lane & 7) ^ ((rl & 3) << 1)) * 4;
        const size_t row = row0 + (size_t)(wm * RM + rl);
        if (row < rows) {
          const float4 a4 = *reinterpret_cast<const float4*>(Ys + rl * 32 + clSw);
          uint2* dp = reinterpret_cast<uint2*>(dst + row * (size_t)C + colBase + cl);
          const uint2 cur = *dp;
          const float2 f0 = ldP16x2(&cur.x);
          const float2 f1 = ldP16x2(&cur.y);
          const P162 o0 = f2p(f0.x + a4.x, f0.y + a4.y);
          const P162 o1 = f2p(f1.x + a4.z, f1.y + a4.w);
          uint2 out2;
          memcpy(&out2.x, &o0, 4); memcpy(&out2.y, &o1, 4);
          bad |= packedP162Bad(out2.x) || packedP162Bad(out2.y);
          *dp = out2;
        }
      }
      __syncwarp();
    }
  }
  if (__any_sync(~0u, bad) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)tmW1; (void)tmW2; (void)sfW1; (void)sfW2; (void)x; (void)dst; (void)lnScale; (void)lnOffset; (void)rows; (void)I; (void)ovf;
#endif
}
#endif

// ============================================================================
// FAMILY 2: L2-CHUNKED 2-PASS FUSED WIDE MXFP8 (C in {320, 384, 448, 512})
//   - Pass 0: lnQuantWide12K<C>      : x -> X8[r, C] + sfX[C/64, rp] (uint16_t)
//   - Pass 1: mx8WideUpSwiglu12K<4>  : 128x128 (64x64/warp, 49,712 B -> 2 CTAs/SM) -> G8[r, I] + sfG[I/64, rp]
//   - Pass 2: mx8WideDownRes12K<128> : 128x128 (64x64/warp, 49,712 B -> 2 CTAs/SM, TMA OOB mask for C=320/448) -> dst += G8 @ W2
// ============================================================================
__global__ void __launch_bounds__(256)
packW1_2PK(const half* __restrict__ W1, uint8_t* __restrict__ w8, uint16_t* __restrict__ sfW,
           int C, int I, int Np, unsigned* __restrict__ ovf) {
#if MX8W12_DEV
  const int outN = 2 * I, nk64 = C / 64;
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= Np * nk64) return;
  const int n = idx / nk64, kb = idx - n * nk64;
  if (n >= outN) { sfW[(size_t)kb * Np + n] = 0x7F7Fu; return; }
  const int ob = n >> 6, isB = (n >> 5) & 1, r32 = n & 31;
  const int srcCol = isB * I + ob * 32 + r32;
  uint16_t word = 0u;
  for (int kk = 0; kk < 2; ++kk) {
    const int k0 = kb * 64 + kk * 32;
    bool nf = false;
#pragma unroll 1
    for (int i = 0; i < 32; ++i)
      nf |= !isfinite(__half2float(W1[(size_t)(k0 + i) * outN + srcCol]));
    if (nf) {
      if (ovf) atomicExch(ovf, 1u);
#pragma unroll 1
      for (int i = 0; i < 32; ++i) {
        const float v = __half2float(W1[(size_t)(k0 + i) * outN + srcCol]);
        w8[(size_t)n * C + k0 + i] = !isfinite(v) ? uint8_t(0x7Fu) : uint8_t(0);
      }
      word |= (uint16_t)(0xFFu << (8 * kk));
    } else {
      float am = 0.f;
#pragma unroll 1
      for (int i = 0; i < 32; ++i)
        am = fmaxf(am, fabsf(__half2float(W1[(size_t)(k0 + i) * outN + srcCol])));
      const uint32_t code = ue8m0Of(am);
      const float inv = ue8m0Inv(code);
#pragma unroll 1
      for (int i = 0; i < 32; ++i)
        w8[(size_t)n * C + k0 + i] =
            (uint8_t)__nv_cvt_float_to_fp8(__half2float(W1[(size_t)(k0 + i) * outN + srcCol]) * inv, __NV_SATFINITE, __NV_E4M3);
      word |= (uint16_t)(code << (8 * kk));
    }
  }
  sfW[(size_t)kb * Np + n] = word;
#else
  (void)W1; (void)w8; (void)sfW; (void)C; (void)I; (void)Np; (void)ovf;
#endif
}

__global__ void __launch_bounds__(256)
packW2_2PK(const half* __restrict__ W2, uint8_t* __restrict__ w8, uint16_t* __restrict__ sfW,
           int I, int C, int Np, unsigned* __restrict__ ovf) {
#if MX8W12_DEV
  const int nk64 = I / 64;
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= Np * nk64) return;
  const int n = idx / nk64, kb = idx - n * nk64;
  if (n >= C) { sfW[(size_t)kb * Np + n] = 0x7F7Fu; return; }
  uint16_t word = 0u;
  for (int kk = 0; kk < 2; ++kk) {
    const int k0 = kb * 64 + kk * 32;
    bool nf = false;
#pragma unroll 1
    for (int i = 0; i < 32; ++i)
      nf |= !isfinite(__half2float(W2[(size_t)(k0 + i) * C + n]));
    if (nf) {
      if (ovf) atomicExch(ovf, 1u);
#pragma unroll 1
      for (int i = 0; i < 32; ++i) {
        const float v = __half2float(W2[(size_t)(k0 + i) * C + n]);
        w8[(size_t)n * I + k0 + i] = !isfinite(v) ? uint8_t(0x7Fu) : uint8_t(0);
      }
      word |= (uint16_t)(0xFFu << (8 * kk));
    } else {
      float am = 0.f;
#pragma unroll 1
      for (int i = 0; i < 32; ++i)
        am = fmaxf(am, fabsf(__half2float(W2[(size_t)(k0 + i) * C + n])));
      const uint32_t code = ue8m0Of(am);
      const float inv = ue8m0Inv(code);
#pragma unroll 1
      for (int i = 0; i < 32; ++i)
        w8[(size_t)n * I + k0 + i] =
            (uint8_t)__nv_cvt_float_to_fp8(__half2float(W2[(size_t)(k0 + i) * C + n]) * inv, __NV_SATFINITE, __NV_E4M3);
      word |= (uint16_t)(code << (8 * kk));
    }
  }
  sfW[(size_t)kb * Np + n] = word;
#else
  (void)W2; (void)w8; (void)sfW; (void)I; (void)C; (void)Np; (void)ovf;
#endif
}

template <int C>
__global__ void __launch_bounds__(256, 4)
lnQuantWide12K(const P16* __restrict__ x, uint8_t* __restrict__ X8, uint16_t* __restrict__ sfX,
               const float* __restrict__ sc, const float* __restrict__ of,
               int rows, int Mp, unsigned* __restrict__ ovf) {
#if MX8W12_DEV
  static_assert((C % 64) == 0 && (C / 8) <= 64, "C multiple of 64 <= 512");
  constexpr int N8 = C / 8, KC = C / 64;
  const int r = (int)(blockIdx.x * 8 + (threadIdx.x >> 5));
  const int lane = (int)(threadIdx.x & 31);
  if (r >= Mp) return;
  if (r >= rows) {
    if (lane < KC) sfX[(size_t)lane * Mp + r] = 0x7F7Fu;
    return;
  }
  const uint4* xr = reinterpret_cast<const uint4*>(x + (size_t)r * C);
  float v0[8], v1[8];
  float s = 0.f;
  auto unpack8 = [](uint4 u, float (&v)[8]) {
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = ldP16x2(&w[i]);
      v[2 * i] = f.x; v[2 * i + 1] = f.y;
      ss += f.x + f.y;
    }
    return ss;
  };
  if (lane < N8) s += unpack8(xr[lane], v0);
  if constexpr (N8 > 32) { if (lane + 32 < N8) s += unpack8(xr[lane + 32], v1); }
#pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  const float mean = s * (1.f / (float)C);
  float qd = 0.f;
  if (lane < N8) {
#pragma unroll
    for (int i = 0; i < 8; ++i) { const float d = v0[i] - mean; qd += d * d; }
  }
  if constexpr (N8 > 32) {
    if (lane + 32 < N8) {
#pragma unroll
      for (int i = 0; i < 8; ++i) { const float d = v1[i] - mean; qd += d * d; }
    }
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) qd += __shfl_xor_sync(~0u, qd, o);
  const float inv = (qd == 0.f && isfinite(mean)) ? 0.f : rsqrtf(qd * (1.f / (float)C) + 1e-5f);

  auto quant8 = [&](int idx8, const float (&v)[8], bool activeCol) {
    float y[8];
    bool nf = !isfinite(qd);
    if (activeCol) {
      const int c = idx8 * 8;
      const float4 s0 = __ldg(reinterpret_cast<const float4*>(sc + c));
      const float4 s1 = __ldg(reinterpret_cast<const float4*>(sc + c + 4));
      const float4 o0 = __ldg(reinterpret_cast<const float4*>(of + c));
      const float4 o1 = __ldg(reinterpret_cast<const float4*>(of + c + 4));
      y[0] = fmaf((v[0] - mean) * inv, s0.x, o0.x); y[1] = fmaf((v[1] - mean) * inv, s0.y, o0.y);
      y[2] = fmaf((v[2] - mean) * inv, s0.z, o0.z); y[3] = fmaf((v[3] - mean) * inv, s0.w, o0.w);
      y[4] = fmaf((v[4] - mean) * inv, s1.x, o1.x); y[5] = fmaf((v[5] - mean) * inv, s1.y, o1.y);
      y[6] = fmaf((v[6] - mean) * inv, s1.z, o1.z); y[7] = fmaf((v[7] - mean) * inv, s1.w, o1.w);
#pragma unroll
      for (int i = 0; i < 8; ++i) nf |= !isfinite(y[i]);
    }
    if (__any_sync(~0u, nf)) { if (lane == 0 && ovf) atomicExch(ovf, 1u); }
    float m = 0.f;
    if (activeCol) {
#pragma unroll
      for (int i = 0; i < 8; ++i) m = fmaxf(m, fabsf(y[i]));
    }
    m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
    m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
    const uint32_t code = activeCol ? ue8m0Of(m) : 127u;
    const uint32_t codeHi = __shfl_xor_sync(~0u, code, 4);
    if (activeCol) {
      const float scInv = ue8m0Inv(code);
      const uint32_t qlo = e4x4(y[0]*scInv, y[1]*scInv, y[2]*scInv, y[3]*scInv);
      const uint32_t qhi = e4x4(y[4]*scInv, y[5]*scInv, y[6]*scInv, y[7]*scInv);
      *reinterpret_cast<uint2*>(X8 + (size_t)r * C + idx8 * 8) = make_uint2(qlo, qhi);
      if ((idx8 & 7) == 0) {
        sfX[(size_t)(idx8 >> 3) * Mp + r] = (uint16_t)(code | (codeHi << 8));
      }
    }
  };
  quant8(lane, v0, lane < N8);
  if constexpr (N8 > 32) quant8(lane + 32, v1, lane + 32 < N8);
#else
  (void)x; (void)X8; (void)sfX; (void)sc; (void)of; (void)rows; (void)Mp; (void)ovf;
#endif
}

template <int GRP = 4>
__global__ void __launch_bounds__(128, 2)
mx8WideUpSwiglu12K(const __grid_constant__ CUtensorMap tmA, const __grid_constant__ CUtensorMap tmB,
                   const uint16_t* __restrict__ sfA, const uint16_t* __restrict__ sfB,
                   uint8_t* __restrict__ G8, uint16_t* __restrict__ sfG,
                   int M, int I, int K, int Mp, int Np, unsigned* __restrict__ ovf) {
#if MX8W12_DEV
  constexpr int BM = 128, BN = 128, BK = 64, NW = 4, ST = 3;
  constexpr int WM = 64, WN = 64, MT = 4, NT = 8;
  constexpr int A_BYTES = BM * BK, B_BYTES = BN * BK, STG = A_BYTES + B_BYTES;
  constexpr int EPITCH = 48;
  static_assert((A_BYTES & 511) == 0 && (B_BYTES & 511) == 0 && (STG & 511) == 0, "SWIZZLE_64B 512B align");
  static_assert((size_t)512 + (size_t)ST * STG + 2 * ST * 8 == SMEM_2P, "SMEM_2P layout");
  static_assert(NW * WM * EPITCH + BM * 2 <= ST * STG, "epilogue fits");
  extern __shared__ __align__(1024) uint8_t smraw[];
  const uint32_t s0 = su(smraw);
  const uint32_t pad = (512u - (s0 & 511u)) & 511u;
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
  const int nk = K / BK;

  if (tid == 0) {
    for (int s = 0; s < ST; ++s) { mb_init(bars + 8 * s, 1); mb_init(bars + 8 * (ST + s), NW); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  auto issue = [&](int kt) {
    const int s = kt % ST;
    const uint32_t st = sbase + (uint32_t)(s * STG), fb = bars + (uint32_t)(8 * s);
    mb_expect(fb, STG);
    tma2(st, &tmA, fb, kt * BK, m0);
    tma2(st + A_BYTES, &tmB, fb, kt * BK, n0);
  };
  if (tid == 0) {
#pragma unroll
    for (int kt = 0; kt < ST; ++kt) if (kt < nk) issue(kt);
  }

  uint32_t sA[MT], sB[NT], sA_next[MT], sB_next[NT];
  const int rA_base = m0 + wm * WM + g + ((lane & 1) << 3);
  const int rB_base = n0 + wn * WN + g;
  auto loadSF = [&](int kb, uint32_t* dstA, uint32_t* dstB) {
    const uint16_t* pA = sfA + (size_t)kb * Mp + rA_base;
    const uint16_t* pB = sfB + (size_t)kb * Np + rB_base;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) dstA[mt] = (uint32_t)__ldg(pA + mt * 16);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) dstB[nt] = (uint32_t)__ldg(pB + nt * 8);
  };
  loadSF(0, sA, sB);
  if (1 < nk) loadSF(1, sA_next, sB_next);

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
    for (int kk = 0; kk < 2; ++kk) {
      const int cur = kk, nxt = kk ^ 1;
      if (kk == 0) {
#pragma unroll
        for (int np = 0; np < NT; np += 2) {
          uint32_t r[4]; ldsm4(r, bT + offB(np, 1));
          bReg[nxt][np][0] = r[0]; bReg[nxt][np][1] = r[1]; bReg[nxt][np + 1][0] = r[2]; bReg[nxt][np + 1][1] = r[3];
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) ldsm4(aReg[nxt][mt], aT + offA(mt, 1));
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          if (kk == 0) mx8<0>(af[mt][nt], aReg[cur][mt], bReg[cur][nt][0], bReg[cur][nt][1], sA[mt], sB[nt]);
          else         mx8<1>(af[mt][nt], aReg[cur][mt], bReg[cur][nt][0], bReg[cur][nt][1], sA[mt], sB[nt]);
        }
    }
    fence_async_smem();
    __syncwarp();
    if (lane == 0) mb_arrive(bars + 8 * (ST + s));
    if (kt + 1 < nk) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) sA[mt] = sA_next[mt];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) sB[nt] = sB_next[nt];
      if (kt + 2 < nk) loadSF(kt + 2, sA_next, sB_next);
    }
  }

  __syncthreads();
  uint8_t* ew = sg + warp * WM * EPITCH;
  uint8_t* sScale = sg + NW * WM * EPITCH;
  const int colBase0 = ((t & 1) << 3) | ((t & 2) << 1);

#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int rl0 = mt * 16 + g, rl1 = rl0 + 8;
    const int gr0 = m0 + wm * WM + rl0, gr1 = m0 + wm * WM + rl1;
    bool nfLo = false, nfHi = false;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float v0 = siluT(af[mt][k][0]) * af[mt][k + 4][0];
      const float v1 = siluT(af[mt][k][1]) * af[mt][k + 4][1];
      const float v2 = siluT(af[mt][k][2]) * af[mt][k + 4][2];
      const float v3 = siluT(af[mt][k][3]) * af[mt][k + 4][3];
      af[mt][k][0] = v0; af[mt][k][1] = v1; af[mt][k][2] = v2; af[mt][k][3] = v3;
      nfLo |= !(isfinite(v0) && isfinite(v1));
      nfHi |= !(isfinite(v2) && isfinite(v3));
    }
    const bool rowBad = ((gr0 < M) && nfLo) || ((gr1 < M) && nfHi);
    if (__any_sync(~0u, rowBad)) { if (lane == 0 && ovf) atomicExch(ovf, 1u); }
    float mlo = 0.f, mhi = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      mlo = fmaxf(mlo, fmaxf(fabsf(af[mt][k][0]), fabsf(af[mt][k][1])));
      mhi = fmaxf(mhi, fmaxf(fabsf(af[mt][k][2]), fabsf(af[mt][k][3])));
    }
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
  for (int r = tid; r < BM; r += NW * 32) {
    sfG[(size_t)bn * Mp + m0 + r] = (uint16_t)sScale[r * 2] | ((uint16_t)sScale[r * 2 + 1] << 8);
  }
#else
  (void)tmA; (void)tmB; (void)sfA; (void)sfB; (void)G8; (void)sfG; (void)M; (void)I; (void)K; (void)Mp; (void)Np; (void)ovf;
#endif
}

template <int BN = 128, int GRP = 4>
__global__ void __launch_bounds__(128, 2)
mx8WideDownRes12K(const __grid_constant__ CUtensorMap tmA, const __grid_constant__ CUtensorMap tmB,
                  const uint16_t* __restrict__ sfA, const uint16_t* __restrict__ sfB,
                  P16* __restrict__ dst, int M, int N, int K, int Mp, int Np, unsigned* __restrict__ ovf) {
#if MX8W12_DEV
  constexpr int BM = 128, BK = 64, WM_W = 2, WN_W = 2, NW = 4, ST = 3;
  constexpr int WM = BM / WM_W, WN = BN / WN_W, MT = WM / 16, NT = WN / 8;
  constexpr int A_BYTES = BM * BK, B_BYTES = BN * BK, STG = A_BYTES + B_BYTES;
  static_assert((A_BYTES & 511) == 0 && (B_BYTES & 511) == 0 && (STG & 511) == 0, "SWIZZLE_64B 512B align");
  static_assert((size_t)512 + (size_t)ST * STG + 2 * ST * 8 == SMEM_2P, "SMEM_2P layout");
  static_assert(NW * 16 * 32 * 4 <= ST * STG, "epilogue fits");
  extern __shared__ __align__(1024) uint8_t smraw[];
  const uint32_t s0 = su(smraw);
  const uint32_t pad = (512u - (s0 & 511u)) & 511u;
  const uint32_t sbase = s0 + pad;
  uint8_t* sg = smraw + pad;
  const uint32_t bars = sbase + (uint32_t)(ST * STG);

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;
  const int gridM = (M + BM - 1) / BM, gridN = (N + BN - 1) / BN;
  const int lin = (int)blockIdx.x;
  const int grpTiles = GRP * gridN;
  const int grpId = lin / grpTiles, grpRem = lin - grpId * grpTiles;
  const int mStart = grpId * GRP, mSpan = min(GRP, gridM - mStart);
  const int bm = mStart + (grpRem % mSpan), bn = grpRem / mSpan;
  const int m0 = bm * BM, n0 = bn * BN;
  const int nk = K / BK;

  if (tid == 0) {
    for (int s = 0; s < ST; ++s) { mb_init(bars + 8 * s, 1); mb_init(bars + 8 * (ST + s), NW); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  auto issue = [&](int kt) {
    const int s = kt % ST;
    const uint32_t st = sbase + (uint32_t)(s * STG), fb = bars + (uint32_t)(8 * s);
    mb_expect(fb, STG);
    tma2(st, &tmA, fb, kt * BK, m0);
    tma2(st + A_BYTES, &tmB, fb, kt * BK, n0);
  };
  if (tid == 0) {
#pragma unroll
    for (int kt = 0; kt < ST; ++kt) if (kt < nk) issue(kt);
  }

  uint32_t sA[MT], sB[NT], sA_next[MT], sB_next[NT];
  const int rA_base = m0 + wm * WM + g + ((lane & 1) << 3);
  const int rB_base = n0 + wn * WN + g;
  auto loadSF = [&](int kb, uint32_t* dstA, uint32_t* dstB) {
    const uint16_t* pA = sfA + (size_t)kb * Mp + rA_base;
    const uint16_t* pB = sfB + (size_t)kb * Np + rB_base;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) dstA[mt] = (uint32_t)__ldg(pA + mt * 16);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) dstB[nt] = (uint32_t)__ldg(pB + nt * 8);
  };
  loadSF(0, sA, sB);
  if (1 < nk) loadSF(1, sA_next, sB_next);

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
    for (int kk = 0; kk < 2; ++kk) {
      const int cur = kk, nxt = kk ^ 1;
      if (kk == 0) {
#pragma unroll
        for (int np = 0; np < NT; np += 2) {
          uint32_t r[4]; ldsm4(r, bT + offB(np, 1));
          bReg[nxt][np][0] = r[0]; bReg[nxt][np][1] = r[1]; bReg[nxt][np + 1][0] = r[2]; bReg[nxt][np + 1][1] = r[3];
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) ldsm4(aReg[nxt][mt], aT + offA(mt, 1));
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          if (kk == 0) mx8<0>(af[mt][nt], aReg[cur][mt], bReg[cur][nt][0], bReg[cur][nt][1], sA[mt], sB[nt]);
          else         mx8<1>(af[mt][nt], aReg[cur][mt], bReg[cur][nt][0], bReg[cur][nt][1], sA[mt], sB[nt]);
        }
    }
    fence_async_smem();
    __syncwarp();
    if (lane == 0) mb_arrive(bars + 8 * (ST + s));
    if (kt + 1 < nk) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) sA[mt] = sA_next[mt];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) sB[nt] = sB_next[nt];
      if (kt + 2 < nk) loadSF(kt + 2, sA_next, sB_next);
    }
  }

  __syncthreads();
  float* Ys = reinterpret_cast<float*>(sg) + warp * 16 * 32;
  bool bad = false;
  constexpr int Q32 = WN / 32;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
    for (int q = 0; q < Q32; ++q) {
      const int colBase = n0 + wn * WN + q * 32;
#pragma unroll
      for (int e8 = 0; e8 < 4; ++e8) {
        const int c = (e8 * 8 + 2 * t) ^ ((g & 3) << 3);
        *reinterpret_cast<float2*>(Ys + g * 32 + c)       = make_float2(af[mt][q * 4 + e8][0], af[mt][q * 4 + e8][1]);
        *reinterpret_cast<float2*>(Ys + (g + 8) * 32 + c) = make_float2(af[mt][q * 4 + e8][2], af[mt][q * 4 + e8][3]);
      }
      __syncwarp();
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int rl = i * 4 + (lane >> 3), cl = (lane & 7) * 4;
        const int clSw = ((lane & 7) ^ ((rl & 3) << 1)) * 4;
        const int m = m0 + wm * WM + mt * 16 + rl;
        if (m < M && colBase + cl < N) {
          const float4 a4 = *reinterpret_cast<const float4*>(Ys + rl * 32 + clSw);
          uint2* dp = reinterpret_cast<uint2*>(dst + (size_t)m * N + colBase + cl);
          const uint2 cur = *dp;
          const float2 f0 = ldP16x2(&cur.x);
          const float2 f1 = ldP16x2(&cur.y);
          const float v0 = f0.x + a4.x, v1 = f0.y + a4.y, v2 = f1.x + a4.z, v3 = f1.y + a4.w;
          const P162 o0 = f2p(v0, v1);
          const P162 o1 = f2p(v2, v3);
          uint2 out2;
          memcpy(&out2.x, &o0, 4); memcpy(&out2.y, &o1, 4);
          bad |= packedP162Bad(out2.x) || packedP162Bad(out2.y);
          *dp = out2;
        }
      }
      __syncwarp();
    }
  }
  if (__any_sync(~0u, bad) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)tmA; (void)tmB; (void)sfA; (void)sfB; (void)dst; (void)M; (void)N; (void)K; (void)Mp; (void)Np; (void)ovf;
#endif
}

#if LF_MXFP8_WIDE_2P16W_SM12
#if MX8W12_DEV
__device__ __forceinline__ uint4 ldCsU4_2P(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}
#endif

// 0-ULP bit-exact coalesced lnQuant for 2P_L2 (C in {320, 384, 448, 512}):
// streams pair via ld.global.cs.v4.u32 (keeps L2 clean for X8/G8), caches sc/of via __ldg,
// matches stock lnQuantWide12K pairwise sum & OOB TMA row handling (never writes past rows * C in X8),
// and pairs adjacent lanes via __shfl_xor_sync for coalesced 16-byte uint4 stores to X8.
template <int C>
static __global__ void __launch_bounds__(256, 4)
lnQuantWide16w12K(const P16* __restrict__ x, uint8_t* __restrict__ X8, uint16_t* __restrict__ sfX,
                  const float* __restrict__ sc, const float* __restrict__ of,
                  int rows, int Mp, unsigned* __restrict__ ovf) {
#if MX8W12_DEV
  constexpr int N8 = C / 8, KC = C / 64;
  static_assert((N8 & 1) == 0 && (C & 63) == 0, "C multiple of 64 => even N8 for uint4 lane pairing");
  const int warp = (int)(threadIdx.x >> 5), lane = (int)(threadIdx.x & 31);
  const int r = (int)blockIdx.x * 8 + warp;
  if (r >= Mp) return;
  if (r >= rows) {
    if (lane < KC) sfX[(size_t)lane * Mp + r] = 0x7F7Fu;
    return;
  }
  const uint4* xr = reinterpret_cast<const uint4*>(x + (size_t)r * C);
  float v0[8], v1[8];
  float s = 0.f;
  auto unpack8 = [](uint4 u, float (&v)[8]) {
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = ldP16x2(&w[i]);
      v[2 * i] = f.x; v[2 * i + 1] = f.y;
      ss += f.x + f.y;
    }
    return ss;
  };
  if (lane < N8) s += unpack8(ldCsU4_2P(xr + lane), v0);
  if constexpr (N8 > 32) {
    if (lane + 32 < N8) s += unpack8(ldCsU4_2P(xr + lane + 32), v1);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(~0u, s, off);
  const float mean = s * (1.f / (float)C);
  float qd = 0.f;
  if (lane < N8) {
#pragma unroll
    for (int i = 0; i < 8; ++i) { const float d = v0[i] - mean; qd += d * d; }
  }
  if constexpr (N8 > 32) {
    if (lane + 32 < N8) {
#pragma unroll
      for (int i = 0; i < 8; ++i) { const float d = v1[i] - mean; qd += d * d; }
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) qd += __shfl_xor_sync(~0u, qd, off);
  const float inv = (qd == 0.f && isfinite(mean)) ? 0.f : rsqrtf(qd * (1.f / (float)C) + 1e-5f);
  uint8_t* dst = X8 + (size_t)r * C;
  auto quant8 = [&](int blk, const float (&v)[8], bool active) {
    float y[8];
    bool bad = !isfinite(qd);
    if (active) {
      const float4 s0 = __ldg(reinterpret_cast<const float4*>(sc + blk * 8));
      const float4 s1 = __ldg(reinterpret_cast<const float4*>(sc + blk * 8) + 1);
      const float4 o0 = __ldg(reinterpret_cast<const float4*>(of + blk * 8));
      const float4 o1 = __ldg(reinterpret_cast<const float4*>(of + blk * 8) + 1);
      y[0] = fmaf((v[0] - mean) * inv, s0.x, o0.x); y[1] = fmaf((v[1] - mean) * inv, s0.y, o0.y);
      y[2] = fmaf((v[2] - mean) * inv, s0.z, o0.z); y[3] = fmaf((v[3] - mean) * inv, s0.w, o0.w);
      y[4] = fmaf((v[4] - mean) * inv, s1.x, o1.x); y[5] = fmaf((v[5] - mean) * inv, s1.y, o1.y);
      y[6] = fmaf((v[6] - mean) * inv, s1.z, o1.z); y[7] = fmaf((v[7] - mean) * inv, s1.w, o1.w);
#pragma unroll
      for (int i = 0; i < 8; ++i) bad |= !isfinite(y[i]);
    }
    if (__any_sync(~0u, bad) && lane == 0 && ovf) atomicExch(ovf, 1u);
    float amax = 0.f;
    if (active) {
#pragma unroll
      for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(y[i]));
    }
    amax = fmaxf(amax, __shfl_xor_sync(~0u, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(~0u, amax, 2));
    const uint32_t code = active ? ue8m0Of(amax) : 127u;
    const float scInv = ue8m0Inv(code);
    uint32_t q0 = 0u, q1 = 0u;
    if (active) {
      q0 = e4x4(y[0] * scInv, y[1] * scInv, y[2] * scInv, y[3] * scInv);
      q1 = e4x4(y[4] * scInv, y[5] * scInv, y[6] * scInv, y[7] * scInv);
    }
    const uint32_t p0 = __shfl_xor_sync(~0u, q0, 1);
    const uint32_t p1 = __shfl_xor_sync(~0u, q1, 1);
    if (active && (lane & 1) == 0) {
      *reinterpret_cast<uint4*>(dst + blk * 8) = make_uint4(q0, q1, p0, p1);
    }
    const uint32_t hiCode = __shfl_xor_sync(~0u, code, 4);
    if (active && (blk & 7) == 0) sfX[(size_t)(blk >> 3) * Mp + r] = (uint16_t)(code | (hiCode << 8));
  };
  quant8(lane, v0, lane < N8);
  if constexpr (N8 > 32) {
    quant8(lane + 32, v1, lane + 32 < N8);
  }
#else
  (void)x; (void)X8; (void)sfX; (void)sc; (void)of; (void)rows; (void)Mp; (void)ovf;
#endif
}

// 0-ULP bit-exact 8-warp (4x2, 256 th, 2 CTAs/SM = 16 warps/SM, 49,712 B SMEM, <=115 reg NOLB floor)
// DownRes kernel for 2P_L2: doubles SM warp occupancy vs stock 4w, skips dead padded warps on C=448/320,
// and performs coalesced 16-byte uint4 residual read-modify-write into dst.
template <int GRP = 4>
static __global__ void __launch_bounds__(256, 2)
mx8WideDownRes16w12K(const __grid_constant__ CUtensorMap tmA, const __grid_constant__ CUtensorMap tmB,
                     const uint16_t* __restrict__ sfA, const uint16_t* __restrict__ sfB,
                     P16* __restrict__ dst, int M, int N, int K, int Mp, int Np, unsigned* __restrict__ ovf) {
#if MX8W12_DEV
  constexpr int BM = 128, BN = 128, BK = 64, WM_W = 4, WN_W = 2, NW = 8, ST = 3;
  constexpr int WM = BM / WM_W, WN = BN / WN_W, MT = WM / 16, NT = WN / 8;
  constexpr int A_BYTES = BM * BK, B_BYTES = BN * BK, STG = A_BYTES + B_BYTES;
  static_assert((A_BYTES & 511) == 0 && (B_BYTES & 511) == 0 && (STG & 511) == 0, "SWIZZLE_64B 512B align");
  static_assert((size_t)512 + (size_t)ST * STG + 2 * ST * 8 == SMEM_2P, "SMEM_2P layout");
  static_assert(NW * 16 * 32 * 4 <= ST * STG, "epilogue fits");
  extern __shared__ __align__(1024) uint8_t smraw[];
  const uint32_t s0 = su(smraw), pad = (512u - (s0 & 511u)) & 511u, sbase = s0 + pad;
  uint8_t* sg = smraw + pad;
  const uint32_t bars = sbase + (uint32_t)(ST * STG);

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;
  const int gridM = (M + BM - 1) / BM, gridN = (N + BN - 1) / BN;
  const int lin = (int)blockIdx.x;
  const int grpTiles = GRP * gridN;
  const int grpId = lin / grpTiles, grpRem = lin - grpId * grpTiles;
  const int mStart = grpId * GRP, mSpan = min(GRP, gridM - mStart);
  const int bm = mStart + (grpRem % mSpan), bn = grpRem / mSpan;
  const int m0 = bm * BM, n0 = bn * BN;
  const int nk = K / BK;
  const bool warpLive = (n0 + wn * WN < N);

  if (tid == 0) {
    for (int s = 0; s < ST; ++s) { mb_init(bars + 8 * s, 1); mb_init(bars + 8 * (ST + s), NW); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  auto issue = [&](int kt) {
    const int s = kt % ST;
    const uint32_t st = sbase + (uint32_t)(s * STG), fb = bars + (uint32_t)(8 * s);
    mb_expect(fb, STG);
    tma2(st, &tmA, fb, kt * BK, m0);
    tma2(st + A_BYTES, &tmB, fb, kt * BK, n0);
  };
  if (tid == 0) {
#pragma unroll
    for (int kt = 0; kt < ST; ++kt) if (kt < nk) issue(kt);
  }

  const int rA_base = m0 + wm * WM + g + ((lane & 1) << 3);
  const int rB_base = n0 + wn * WN + g;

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
    uint32_t sA0 = 0u, sA1 = 0u, sB[NT];
    if (warpLive) {
      const uint16_t* pA = sfA + (size_t)kt * Mp + rA_base;
      const uint16_t* pB = sfB + (size_t)kt * Np + rB_base;
      sA0 = (uint32_t)__ldg(pA);
      sA1 = (uint32_t)__ldg(pA + 16);
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) sB[nt] = (uint32_t)__ldg(pB + nt * 8);
    }
    __syncwarp();
    mb_wait(bars + 8 * s, (uint32_t)((kt / ST) & 1));
    if (warpLive) {
      const uint32_t aT = sbase + (uint32_t)(s * STG), bT = aT + A_BYTES;
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        uint32_t a0[4], a1[4];
        ldsm4(a0, aT + offA(0, kk));
        ldsm4(a1, aT + offA(1, kk));
#pragma unroll
        for (int np = 0; np < NT; np += 2) {
          uint32_t br[4];
          ldsm4(br, bT + offB(np, kk));
          if (kk == 0) {
            mx8<0>(af[0][np],     a0, br[0], br[1], sA0, sB[np]);
            mx8<0>(af[0][np + 1], a0, br[2], br[3], sA0, sB[np + 1]);
            mx8<0>(af[1][np],     a1, br[0], br[1], sA1, sB[np]);
            mx8<0>(af[1][np + 1], a1, br[2], br[3], sA1, sB[np + 1]);
          } else {
            mx8<1>(af[0][np],     a0, br[0], br[1], sA0, sB[np]);
            mx8<1>(af[0][np + 1], a0, br[2], br[3], sA0, sB[np + 1]);
            mx8<1>(af[1][np],     a1, br[0], br[1], sA1, sB[np]);
            mx8<1>(af[1][np + 1], a1, br[2], br[3], sA1, sB[np + 1]);
          }
        }
      }
      fence_async_smem();
    }
    __syncwarp();
    if (lane == 0) mb_arrive(bars + 8 * (ST + s));
  }

  __syncthreads();
  if (!warpLive) return;
  float* Ys = reinterpret_cast<float*>(sg) + warp * 16 * 32;
  bool bad = false;
  constexpr int Q32 = WN / 32;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
    for (int q = 0; q < Q32; ++q) {
      const int colBase = n0 + wn * WN + q * 32;
#pragma unroll
      for (int e8 = 0; e8 < 4; ++e8) {
        const int c = (e8 * 8 + 2 * t) ^ ((g & 3) << 3);
        *reinterpret_cast<float2*>(Ys + g * 32 + c)       = make_float2(af[mt][q * 4 + e8][0], af[mt][q * 4 + e8][1]);
        *reinterpret_cast<float2*>(Ys + (g + 8) * 32 + c) = make_float2(af[mt][q * 4 + e8][2], af[mt][q * 4 + e8][3]);
      }
      __syncwarp();
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int rl = p * 8 + (lane >> 2);
        const int c8 = (lane & 3);
        const int cl = c8 * 8;
        const int sw0 = ((c8 * 2) ^ ((rl & 3) << 1)) * 4;
        const int sw1 = ((c8 * 2 + 1) ^ ((rl & 3) << 1)) * 4;
        const int m = m0 + wm * WM + mt * 16 + rl;
        if (m < M && colBase + cl < N) {
          const float4 a0 = *reinterpret_cast<const float4*>(Ys + rl * 32 + sw0);
          const float4 a1 = *reinterpret_cast<const float4*>(Ys + rl * 32 + sw1);
          uint4* dp = reinterpret_cast<uint4*>(dst + (size_t)m * N + colBase + cl);
          const uint4 cur = *dp;
          const float2 f0 = ldP16x2(&cur.x), f1 = ldP16x2(&cur.y);
          const float2 f2 = ldP16x2(&cur.z), f3 = ldP16x2(&cur.w);
          const P162 o0 = f2p(f0.x + a0.x, f0.y + a0.y), o1 = f2p(f1.x + a0.z, f1.y + a0.w);
          const P162 o2 = f2p(f2.x + a1.x, f2.y + a1.y), o3 = f2p(f3.x + a1.z, f3.y + a1.w);
          uint4 out4;
          memcpy(&out4.x, &o0, 4); memcpy(&out4.y, &o1, 4);
          memcpy(&out4.z, &o2, 4); memcpy(&out4.w, &o3, 4);
          bad |= packedP162Bad(out4.x) || packedP162Bad(out4.y) || packedP162Bad(out4.z) || packedP162Bad(out4.w);
          *dp = out4;
        }
      }
      __syncwarp();
    }
  }
  if (__any_sync(~0u, bad) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)tmA; (void)tmB; (void)sfA; (void)sfB; (void)dst; (void)M; (void)N; (void)K; (void)Mp; (void)Np; (void)ovf;
#endif
}

static __global__ void __launch_bounds__(32) mx8w12Down16wProbeK(float* out) {
#if MX8W12_DEV
  if (out) {
    float c[4] = {0.f, 0.f, 0.f, 0.f};
    uint32_t a[4] = {threadIdx.x, threadIdx.x + 1u, threadIdx.x + 2u, threadIdx.x + 3u};
    mx8<0>(c, a, threadIdx.x, threadIdx.x + 4u, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
    out[threadIdx.x] = c[0] + c[1] + c[2] + c[3];
  }
#else
  (void)out;
#endif
}

static std::atomic<uint64_t> gDown16wReadyMask{0};

static bool prepDown16w() {
  int dev = 0, maj = 0, min = 0, maxOpt = 0;
  if (cudaGetDevice(&dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&maxOpt, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (dev < 0 || dev >= 64 || maj != 12 || (min != 0 && min != 1) || maxOpt <= 0) return false;
  const int targetBin = maj * 10 + min;
  cudaFuncAttributes pa{};
  if (cudaFuncGetAttributes(&pa, mx8w12Down16wProbeK) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (pa.binaryVersion != targetBin || pa.ptxVersion < 120 || pa.maxThreadsPerBlock != 32 || pa.numRegs <= 4)
    return false;
  auto k = mx8WideDownRes16w12K<4>;
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, k) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (a.binaryVersion != targetBin || a.ptxVersion < 120 || a.numRegs <= 4 ||
      (size_t)a.sharedSizeBytes + SMEM_2P > (size_t)maxOpt)
    return false;
  {
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_2P) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
  }
  int blocks = 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, k, 256, SMEM_2P) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (blocks < 2) return false;
  gDown16wReadyMask.fetch_or(1ull << dev, std::memory_order_release);
  return true;
}
#endif

// ============================================================================
// HOST ENTRY POINTS
// ============================================================================
static bool encode2D_sw64(CUtensorMap* m, const void* p, int K, int rows, uint32_t boxK, uint32_t boxR) {
  auto fn = lf_tu::tmaEncoder();
  if (!fn) return false;
  const cuuint64_t dim[2] = {(uint64_t)K, (uint64_t)rows}, st[1] = {(uint64_t)K};
  const cuuint32_t box[2] = {boxK, boxR}, es[2] = {1, 1};
  return fn(m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(p), dim, st, box, es,
            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
            CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

int readyMask() {
  cudaFuncAttributes p{};
  if (cudaFuncGetAttributes(&p, mx8w12ProbeK) != cudaSuccess || p.maxThreadsPerBlock != 32) {
    (void)cudaGetLastError();
    return 0;
  }
  if (!lf_tu::tmaEncoder()) return 0;
  auto prep = [](auto k, size_t bytes) {
    cudaFuncAttributes a{};
    if (cudaFuncGetAttributes(&a, k) == cudaSuccess &&
        cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes) == cudaSuccess) return true;
    (void)cudaGetLastError();
    return false;
  };
  int mask = 0;
#if LF_MXFP8_WIDE256_SM12
  if (prep(mx8Wide1PassK<256, 64, 4, 3, 2>, SMEM_1P_256)) mask |= onePassBit(256);
#endif
#if LF_MXFP8_WIDE320_1P_SM12
  if (prep(mx8Wide1Pass320K, SMEM_1P_320)) mask |= onePassBit(320);
#endif
  if (prep(mx8Wide1PassK<384, 64, 4, 3, 1>, SMEM_1P_384)) mask |= onePassBit(384);
  if (prep(mx8WideUpSwiglu12K<4>, SMEM_2P) && prep(mx8WideDownRes12K<128, 4>, SMEM_2P)) {
    mask |= TWO_PASS_BIT;
#if LF_MXFP8_WIDE_2P16W_SM12
    (void)prepDown16w();
#endif
  }
  return mask;
}

bool ready() {
  int all = TWO_PASS_BIT | onePassBit(384);
#if LF_MXFP8_WIDE256_SM12
  all |= onePassBit(256);
#endif
#if LF_MXFP8_WIDE320_1P_SM12
  all |= onePassBit(320);
#endif
  return readyMask() == all;
}

void pack1P(const half* W1, const half* W2, uint8_t* w1_8, uint4* sf1, uint8_t* w2_8, uint32_t* sf2,
            int C, int I, unsigned* ovf, cudaStream_t stream) {
  const bool okC = (C == 384)
#if LF_MXFP8_WIDE256_SM12
      || (C == 256)
#endif
#if LF_MXFP8_WIDE320_1P_SM12
      || (C == 320)
#endif
      ;
  if (!okC) return;
  const size_t n1 = sf1Count1P(C, I);
  const size_t n2 = sf2Count1P(C, I);
  packW1_1PK<<<(unsigned)((n1 + 255) / 256), 256, 0, stream>>>(W1, w1_8, sf1, C, I, ovf);
#if LF_MXFP8_WIDE256_SM12
  if (C == 256) {
    packW2_1PK<256><<<(unsigned)((n2 + 255) / 256), 256, 0, stream>>>(W2, w2_8, sf2, I, ovf);
    return;
  }
#endif
#if LF_MXFP8_WIDE320_1P_SM12
  if (C == 320) {
    packW2_1P320K<<<(unsigned)((n2 + 255) / 256), 256, 0, stream>>>(W2, w2_8, sf2, I, ovf);
    return;
  }
#endif
  packW2_1PK<384><<<(unsigned)((n2 + 255) / 256), 256, 0, stream>>>(W2, w2_8, sf2, I, ovf);
}

void pack2P(const half* W1, const half* W2, uint8_t* w1_8, uint16_t* sf1, uint8_t* w2_8, uint16_t* sf2,
            int C, int I, unsigned* ovf, cudaStream_t stream) {
  const int Np1 = 2 * I;
  const int Np2 = (C + 127) & ~127;
  const size_t n1 = (size_t)Np1 * (size_t)(C / 64);
  const size_t n2 = (size_t)Np2 * (size_t)(I / 64);
  if (W1 && w1_8 && sf1) packW1_2PK<<<(unsigned)((n1 + 255) / 256), 256, 0, stream>>>(W1, w1_8, sf1, C, I, Np1, ovf);
  if (W2 && w2_8 && sf2) packW2_2PK<<<(unsigned)((n2 + 255) / 256), 256, 0, stream>>>(W2, w2_8, sf2, I, C, Np2, ovf);
}

bool launch1P(const float* x, float* dst, const float* lnScale, const float* lnOffset,
              const uint8_t* w1_8, const uint4* sf1, const uint8_t* w2_8, const uint32_t* sf2,
              size_t rows, int C, int I, unsigned* ovf, cudaStream_t stream) {
  const bool okC = (C == 384)
#if LF_MXFP8_WIDE256_SM12
      || (C == 256)
#endif
#if LF_MXFP8_WIDE320_1P_SM12
      || (C == 320)
#endif
      ;
  if (rows == 0 || !okC || I <= 0 || (I % 64) != 0) return false;
  if (x != dst) {   // (in place is fine: a row is read before it is written. Two buffers that overlap in part are not)
    if (rows > SIZE_MAX / ((size_t)C * sizeof(P16))) return false;
    const size_t bytes = rows * (size_t)C * sizeof(P16);
    const uintptr_t x0 = reinterpret_cast<uintptr_t>(x), x1 = x0 + bytes;
    const uintptr_t d0 = reinterpret_cast<uintptr_t>(dst), d1 = d0 + bytes;
    if (x1 < x0 || d1 < d0 || (x0 < d1 && d0 < x1)) return false;
  }
  CUtensorMap tmW1, tmW2;
  if (!encode2D_sw64(&tmW1, w1_8, C, 2 * I, 64u, 128u) ||
      !encode2D_sw64(&tmW2, w2_8, I, C, 64u, 128u))
    return false;
  const P16* xp = reinterpret_cast<const P16*>(x);
  P16* dp = reinterpret_cast<P16*>(dst);
#if LF_MXFP8_WIDE256_SM12
  if (C == 256) {
    const unsigned grid = (unsigned)((rows + 63) / 64);
    mx8Wide1PassK<256, 64, 4, 3, 2><<<grid, 256, SMEM_1P_256, stream>>>(
        tmW1, tmW2, sf1, sf2, xp, dp, lnScale, lnOffset, rows, I, ovf);
    return true;
  }
#endif
#if LF_MXFP8_WIDE320_1P_SM12
  if (C == 320) {
    const size_t blocks = (rows + 47u) / 48u;
    if (blocks > (size_t)UINT32_MAX) return false;
    mx8Wide1Pass320K<<<(unsigned)blocks, 192, SMEM_1P_320, stream>>>(
        tmW1, tmW2, sf1, sf2, xp, dp, lnScale, lnOffset, rows, I, ovf);
    return true;
  }
#endif
  const unsigned grid = (unsigned)((rows + 63) / 64);
  mx8Wide1PassK<384, 64, 4, 3, 1><<<grid, 256, SMEM_1P_384, stream>>>(
      tmW1, tmW2, sf1, sf2, xp, dp, lnScale, lnOffset, rows, I, ovf);
  return true;
}

bool launch2P(const float* x, float* dst, const float* lnScale, const float* lnOffset,
              const uint8_t* w1_8, const uint16_t* sf1, const uint8_t* w2_8, const uint16_t* sf2,
              uint8_t* X8, uint16_t* sfX, uint8_t* G8, uint16_t* sfG,
              size_t rows, size_t chunkRows, int C, int I, unsigned* ovf, cudaStream_t stream) {
  if (rows == 0 || chunkRows == 0 || I <= 0 || (I % 64) != 0) return false;
  if (C != 320 && C != 384 && C != 448 && C != 512) return false;
  CUtensorMap tmW1, tmW2;
  if (!encode2D_sw64(&tmW1, w1_8, C, 2 * I, 64u, 128u) ||
      !encode2D_sw64(&tmW2, w2_8, I, C, 64u, 128u))
    return false;

  const P16* xBase = reinterpret_cast<const P16*>(x);
  P16* dBase = reinterpret_cast<P16*>(dst);
  const int Np1 = 2 * I;
  const int Np2 = (C + 127) & ~127;
  const int gridNUp = I / 64;
  const int gridNDn = (C + 127) / 128;

  // Pre-encode both full-chunk and tail-chunk TMA maps before launching any chunk so an encode failure
  // cannot leave dst partially updated before returning false.
  const size_t fullR = std::min(rows, chunkRows);
  const size_t tailR = rows % chunkRows;
#if LF_MXFP8_WIDE_2P16W_SM12
  bool use16w = false;
  if ((((uintptr_t)x | (uintptr_t)dst | (uintptr_t)X8) & 15u) == 0) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
      (void)cudaGetLastError();
    } else if (dev >= 0 && dev < 64) {
      use16w = ((gDown16wReadyMask.load(std::memory_order_acquire) & (1ull << dev)) != 0);
    }
  }
#endif
  CUtensorMap tmXFull{}, tmGFull{}, tmXTail{}, tmGTail{};
  if (!encode2D_sw64(&tmXFull, X8, C, (int)fullR, 64u, 128u) ||
      !encode2D_sw64(&tmGFull, G8, I, (int)fullR, 64u, 128u))
    return false;
  if (tailR > 0 && tailR != fullR) {
    if (!encode2D_sw64(&tmXTail, X8, C, (int)tailR, 64u, 128u) ||
        !encode2D_sw64(&tmGTail, G8, I, (int)tailR, 64u, 128u))
      return false;
  }
  for (size_t r0 = 0; r0 < rows; r0 += chunkRows) {
    const int r = (int)std::min(chunkRows, rows - r0);
    const int rp = (r + 127) & ~127;
    const CUtensorMap& tmX = ((size_t)r == fullR) ? tmXFull : tmXTail;
    const CUtensorMap& tmG = ((size_t)r == fullR) ? tmGFull : tmGTail;
    const P16* xr = xBase + r0 * (size_t)C;
    P16* dr = dBase + r0 * (size_t)C;
    const unsigned lnGrid = (unsigned)((rp + 7) / 8);
#if LF_MXFP8_WIDE_2P16W_SM12
    if (use16w) {
      if (C == 320)      lnQuantWide16w12K<320><<<lnGrid, 256, 0, stream>>>(xr, X8, sfX, lnScale, lnOffset, r, rp, ovf);
      else if (C == 384) lnQuantWide16w12K<384><<<lnGrid, 256, 0, stream>>>(xr, X8, sfX, lnScale, lnOffset, r, rp, ovf);
      else if (C == 448) lnQuantWide16w12K<448><<<lnGrid, 256, 0, stream>>>(xr, X8, sfX, lnScale, lnOffset, r, rp, ovf);
      else               lnQuantWide16w12K<512><<<lnGrid, 256, 0, stream>>>(xr, X8, sfX, lnScale, lnOffset, r, rp, ovf);
    } else
#endif
    {
      if (C == 320)      lnQuantWide12K<320><<<lnGrid, 256, 0, stream>>>(xr, X8, sfX, lnScale, lnOffset, r, rp, ovf);
      else if (C == 384) lnQuantWide12K<384><<<lnGrid, 256, 0, stream>>>(xr, X8, sfX, lnScale, lnOffset, r, rp, ovf);
      else if (C == 448) lnQuantWide12K<448><<<lnGrid, 256, 0, stream>>>(xr, X8, sfX, lnScale, lnOffset, r, rp, ovf);
      else               lnQuantWide12K<512><<<lnGrid, 256, 0, stream>>>(xr, X8, sfX, lnScale, lnOffset, r, rp, ovf);
    }

    const unsigned gridUp = (unsigned)((rp / 128) * gridNUp);
    mx8WideUpSwiglu12K<4><<<gridUp, 128, SMEM_2P, stream>>>(
        tmX, tmW1, sfX, sf1, G8, sfG, r, I, C, rp, Np1, ovf);

    const unsigned gridDn = (unsigned)((rp / 128) * gridNDn);
#if LF_MXFP8_WIDE_2P16W_SM12
    if (use16w) {
      mx8WideDownRes16w12K<4><<<gridDn, 256, SMEM_2P, stream>>>(
          tmG, tmW2, sfG, sf2, dr, r, C, I, rp, Np2, ovf);
    } else
#endif
    {
      mx8WideDownRes12K<128, 4><<<gridDn, 128, SMEM_2P, stream>>>(
          tmG, tmW2, sfG, sf2, dr, r, C, I, rp, Np2, ovf);
    }
  }
  return true;
}

#if (LF_MXFP8_WIDE256_SM12 || LF_MXFP8_WIDE320_1P_SM12 || LF_MXFP8_WIDE_BM96_384_SM12) && (LF_MXFP8_WIDE_BM96_SM12 || LF_GOUT_MX8WIDE_SM12)
// ============================================================================
// FAMILY 3: 1-CTA/SM BM=96 NW=12 (6x2 warps, 384 th) L2-RESIDENT STANDALONE 1P
//           AND FUSED GRIDCOL OUT (mx8go12) + 1P TRANSITION (mx8w12)
//           FOR C IN {256, 320} (+ C=384 under BM96_384; + OPTIONAL NH=16 lnNormHeadsK<256,4>)
// ============================================================================
#if MX8W12_DEV
__device__ __forceinline__ uint32_t packP162B(float a, float b) {
  const P162 v = f2p(a, b); uint32_t r; memcpy(&r, &v, 4); return r;
}
__device__ __forceinline__ uint4 ldCsU4B(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ void ldsm4tB(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void cpAsync16B(void* dst, const void* src) {
  const uint32_t a = su(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(a), "l"(src) : "memory");
}
__device__ __forceinline__ void cpCommitB() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void cpWait0B()  { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }
__device__ __forceinline__ void mma16816B(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif

template <int C>
struct CfgBM96 {
  static constexpr int BM = 96, WM_W = 6, NW = 12, RM = 16, NST = 3;
  static constexpr int KC = C / 64, K32 = C / 32, N8 = C / 8;
  static constexpr int W1_STG = 4096, W2_STG = 8192;
  static constexpr int W2_NTILES = (C == 256) ? 2 : 3;
  static constexpr int NT_W2 = (C == 256) ? 16 : 20;
  static constexpr int TILES_PER_CH = KC + W2_NTILES;
  static constexpr size_t OFF_W   = 0;
  static constexpr size_t OFF_SX  = (size_t)NST * W2_STG;                         // 24,576
  static constexpr size_t OFF_SH  = OFF_SX + (size_t)KC * BM * 64;                // 49,152 (256) | 55,296 (320)
  static constexpr size_t OFF_SFX = OFF_SH + (size_t)BM * 64;                     // 55,296 (256) | 61,440 (320)
  static constexpr size_t OFF_SFH = OFF_SFX + (size_t)KC * BM * 2;                // 56,064 (256) | 62,400 (320)
  static constexpr size_t OFF_B1  = (OFF_SFH + (size_t)BM * 2 + 15u) & ~size_t(15); // 56,256 (256) | 62,592 (320)
  static constexpr size_t OFF_B2  = OFF_B1 + (size_t)(2 * NST) * 8u;              // 56,304 (256) | 62,640 (320)
  static constexpr size_t SMEM    = OFF_B2 + (size_t)(2 * NST) * 8u + 512u;       // 56,864 (256) | 63,200 (320)
  // Phase 4 (C == 256, HAS_HEADS): XsH [0..49,152), bars [56,256..56,352) untouched,
  // WsH [56,352..64,544), Os [64,544..70,944) (+512 = 71,456 B <= 101,376 B)
  static constexpr size_t OFF_WH     = OFF_B2 + (size_t)(2 * NST) * 8u;           // 56,352 (disjoint from bars1/bars2!)
  static constexpr size_t OFF_OS     = OFF_WH + 256u * 16u * 2u;                  // 64,544
  static constexpr size_t SMEM_HEADS = OFF_OS + 16u * (size_t)(BM + 4) * 4u + 512u; // 71,456
  static_assert((OFF_W & 511u) == 0 && (W2_STG & 511u) == 0 && (OFF_SX & 511u) == 0, "SWIZZLE_64B 512B alignment");
  static_assert((size_t)NW * 16 * 32 * 4 <= OFF_SX, "Ys epilogue fits in dead sW");
  static_assert(C != 256 || ((size_t)NW * 16 * 32 * 4 <= OFF_WH && OFF_WH >= (size_t)BM * 256u * 2u && OFF_WH >= OFF_B2 + (size_t)(2 * NST) * 8u), "Phase 3/4 SMEM disjoint from XsH and mbarriers");
};
#if LF_MXFP8_WIDE256_SM12
static_assert(CfgBM96<256>::SMEM == SMEM_BM96_256 && CfgBM96<256>::SMEM_HEADS == SMEM_BM96_256_HEADS, "SMEM_BM96_256 mismatch");
#endif
#if LF_MXFP8_WIDE320_1P_SM12
static_assert(CfgBM96<320>::SMEM == SMEM_BM96_320, "SMEM_BM96_320 mismatch");
#endif

// Note: CUtensorMap __grid_constant__ parameters grouped first for 64-byte .param alignment;
// no __restrict__ on g16 / xIn / dst for alias safety (supports xIn == dst in-place and xIn != dst).
template <int C, bool FUSE_GOUT, bool HAS_HEADS>
static __global__ void __launch_bounds__(384, 1)
mx8WideBM96K(const __grid_constant__ CUtensorMap tmWout,
             const __grid_constant__ CUtensorMap tmW1,
             const __grid_constant__ CUtensorMap tmW2,
             const uint4* __restrict__ sfWout,
             const uint4* __restrict__ sfW1,
             const uint32_t* __restrict__ sfW2,
             const P16* g16,
             const P16* xIn,
             P16* dst,
             const float* __restrict__ lnScale,
             const float* __restrict__ lnOffset,
             size_t rows, int I, unsigned* __restrict__ ovf,
             const float* __restrict__ hScale,
             const float* __restrict__ hOffset,
             const half* __restrict__ hW,
             float* __restrict__ hOut) {
#if MX8W12_DEV
  static_assert(C == 256 || C == 320, "mx8WideBM96K supports C in {256, 320}");
  static_assert(!HAS_HEADS || (C == 256 && FUSE_GOUT), "HAS_HEADS only for fused C=256");
  using G = CfgBM96<C>;
  constexpr int BM = G::BM, KC = G::KC, K32 = G::K32, N8 = G::N8, NW = G::NW, RM = G::RM, NST = G::NST;
  constexpr int W1_STG = G::W1_STG, W2_STG = G::W2_STG, W2_NTILES = G::W2_NTILES, NT_W2 = G::NT_W2;
  constexpr int TILES_PER_CH = G::TILES_PER_CH;
  (void)K32; (void)N8; (void)W1_STG;

  extern __shared__ __align__(1024) uint8_t smraw[];
  const uint32_t s0 = su(smraw), pad = (512u - (s0 & 511u)) & 511u, sbase = s0 + pad;
  uint8_t* sg = smraw + pad;
  const uint32_t bars2 = sbase + (uint32_t)G::OFF_B2;

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;
  const size_t row0 = (size_t)blockIdx.x * (size_t)BM;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < NST; ++s) {
      if constexpr (FUSE_GOUT) {
        const uint32_t b1 = sbase + (uint32_t)G::OFF_B1;
        mb_init(b1 + 8u * s, 1);
        mb_init(b1 + 8u * (NST + s), NW);
      }
      mb_init(bars2 + 8u * s, 1);
      mb_init(bars2 + 8u * (NST + s), NW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  auto offB = [&](int rowBase, int kk) -> uint32_t {
    const int row = rowBase + (lane >> 4) * 8 + (lane & 7);
    const int ch = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
  };

  // ---- Phase 1 (FUSE_GOUT): Exact 0-ULP mx8go12::launchContig -> Z_mid written to dst (L1/L2-hot!) ----
  if constexpr (FUSE_GOUT) {
    const uint32_t bars1 = sbase + (uint32_t)G::OFF_B1;
    uint4*    xaSm  = reinterpret_cast<uint4*>(sg + G::OFF_SX);
    uint16_t* sfaSm = reinterpret_cast<uint16_t*>(sg + G::OFF_SH);
    constexpr int totalTiles1 = KC * KC;
    auto issue1 = [&](int nb, int kb, int s) {
      const uint32_t d = sbase + (uint32_t)(s * W1_STG), fb = bars1 + (uint32_t)(8 * s);
      mb_expect(fb, (uint32_t)W1_STG);
      tma2(d, &tmWout, fb, kb * 64, nb * 64);
    };
    if (tid == 0) {
#pragma unroll
      for (int s = 0; s < NST; ++s) issue1(0, s, s);
    }

    const size_t rowA = row0 + (size_t)(wm * 16 + g), rowB = rowA + 8u;
    const bool liveA = (rowA < rows), liveB = (rowB < rows);
    const P16* gA = g16 + (liveA ? rowA * (size_t)C : 0) + t * 8;
    const P16* gB = g16 + (liveB ? rowB * (size_t)C : 0) + t * 8;
    bool bad1 = false;
    const int kbStart = (C == 256) ? (wn * 2) : (wn == 0 ? 0 : 3);
    const int kbEnd   = (C == 256) ? (wn * 2 + 2) : (wn == 0 ? 3 : 5);
#pragma unroll 1
    for (int kb = kbStart; kb < kbEnd; ++kb) {
      uint32_t sfWord = 0u;
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const int k32 = kb * 2 + kk;
        const uint4 va = liveA ? ldCsU4B(reinterpret_cast<const uint4*>(gA + k32 * 32)) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 vb = liveB ? ldCsU4B(reinterpret_cast<const uint4*>(gB + k32 * 32)) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t ra[4] = {va.x, va.y, va.z, va.w}, rb[4] = {vb.x, vb.y, vb.z, vb.w};
        float yA[8], yB[8];
        bool nfA = false, nfB = false;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 fa = ldP16x2(&ra[j]), fb = ldP16x2(&rb[j]);
          yA[2 * j] = fa.x; yA[2 * j + 1] = fa.y; yB[2 * j] = fb.x; yB[2 * j + 1] = fb.y;
          nfA |= !(isfinite(fa.x) && isfinite(fa.y)); nfB |= !(isfinite(fb.x) && isfinite(fb.y));
        }
        bad1 |= (liveA && nfA) || (liveB && nfB);
        float mA = 0.f, mB = 0.f;
        if (liveA) {
#pragma unroll
          for (int i = 0; i < 8; ++i) mA = fmaxf(mA, fabsf(yA[i]));
        }
        if (liveB) {
#pragma unroll
          for (int i = 0; i < 8; ++i) mB = fmaxf(mB, fabsf(yB[i]));
        }
        mA = fmaxf(mA, __shfl_xor_sync(~0u, mA, 1)); mA = fmaxf(mA, __shfl_xor_sync(~0u, mA, 2));
        mB = fmaxf(mB, __shfl_xor_sync(~0u, mB, 1)); mB = fmaxf(mB, __shfl_xor_sync(~0u, mB, 2));
        const uint32_t cA = liveA ? ue8m0Of(mA) : 127u, cB = liveB ? ue8m0Of(mB) : 127u;
        const float iA = ue8m0Inv(cA), iB = ue8m0Inv(cB);
        xaSm[(wm * K32 + k32) * 32 + lane] = make_uint4(
            liveA ? e4x4(yA[0] * iA, yA[1] * iA, yA[2] * iA, yA[3] * iA) : 0u,
            liveB ? e4x4(yB[0] * iB, yB[1] * iB, yB[2] * iB, yB[3] * iB) : 0u,
            liveA ? e4x4(yA[4] * iA, yA[5] * iA, yA[6] * iA, yA[7] * iA) : 0u,
            liveB ? e4x4(yB[4] * iB, yB[5] * iB, yB[6] * iB, yB[7] * iB) : 0u);
        sfWord |= (((lane & 1) ? cB : cA) << (8 * kk));
      }
      sfaSm[(wm * KC + kb) * 32 + lane] = (uint16_t)sfWord;
    }
    __syncthreads();

    const int colHalf = wn * 32;
    P16* prA = dst + (liveA ? rowA * (size_t)C : 0) + colHalf + t * 8;
    P16* prB = dst + (liveB ? rowB * (size_t)C : 0) + colHalf + t * 8;
    int st1 = 0, par1 = 0, pst1 = 0, ppar1 = 0, issNb = 0, issKb = NST, issued1 = NST, step1 = 0;
#pragma unroll 1
    for (int nb = 0; nb < KC; ++nb) {
      float acc1[4][4];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) acc1[nt][0] = acc1[nt][1] = acc1[nt][2] = acc1[nt][3] = 0.f;
      uint4 pwA = make_uint4(0u, 0u, 0u, 0u), pwB = make_uint4(0u, 0u, 0u, 0u);
      if (liveA) pwA = *reinterpret_cast<const uint4*>(prA + nb * 64);
      if (liveB) pwB = *reinterpret_cast<const uint4*>(prB + nb * 64);
#pragma unroll 1
      for (int kb = 0; kb < KC; ++kb) {
        if (tid == 0 && step1 >= 1 && issued1 < totalTiles1) {
          mb_wait(bars1 + 8u * (NST + pst1), (uint32_t)ppar1);
          issue1(issNb, issKb, pst1);
          ++issued1;
          if (++issKb == KC) { issKb = 0; ++issNb; }
        }
        __syncwarp();
        mb_wait(bars1 + 8u * st1, (uint32_t)par1);
        const uint32_t wT = sbase + (uint32_t)(st1 * W1_STG);
        const uint4 sw = __ldg(sfWout + (nb * KC + kb) * 8 + g);
        const uint32_t sb[4] = {
          wn ? sw.z : sw.x, wn ? (sw.z >> 16) : (sw.x >> 16),
          wn ? sw.w : sw.y, wn ? (sw.w >> 16) : (sw.y >> 16)
        };
        const uint32_t sA = (uint32_t)sfaSm[(wm * KC + kb) * 32 + lane];
        const uint4 a0v = xaSm[(wm * K32 + kb * 2 + 0) * 32 + lane];
        const uint4 a1v = xaSm[(wm * K32 + kb * 2 + 1) * 32 + lane];
        const uint32_t a0[4] = {a0v.x, a0v.y, a0v.z, a0v.w};
        const uint32_t a1[4] = {a1v.x, a1v.y, a1v.z, a1v.w};
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          uint32_t b0[4], b1[4];
          ldsm4(b0, wT + offB(colHalf + p * 16, 0));
          ldsm4(b1, wT + offB(colHalf + p * 16, 1));
          mx8<0>(acc1[2 * p],     a0, b0[0], b0[1], sA, sb[2 * p]);
          mx8<0>(acc1[2 * p + 1], a0, b0[2], b0[3], sA, sb[2 * p + 1]);
          mx8<1>(acc1[2 * p],     a1, b1[0], b1[1], sA, sb[2 * p]);
          mx8<1>(acc1[2 * p + 1], a1, b1[2], b1[3], sA, sb[2 * p + 1]);
        }
        fence_async_smem();
        __syncwarp();
        if (lane == 0) mb_arrive(bars1 + 8u * (NST + st1));
        pst1 = st1; ppar1 = par1;
        if (++st1 == NST) { st1 = 0; par1 ^= 1; }
        ++step1;
      }
      auto storeZ = [&](P16* dst8, uint4 pw, int sub) {
        const uint32_t ps[4] = {pw.x, pw.y, pw.z, pw.w};
        uint32_t o[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float2 v = ldP16x2(&ps[k]);
          o[k] = packP162B(v.x + acc1[k][sub], v.y + acc1[k][sub + 1]);
          bad1 |= packedP162Bad(o[k]);
        }
        *reinterpret_cast<uint4*>(dst8) = make_uint4(o[0], o[1], o[2], o[3]);
      };
      if (liveA) storeZ(prA + nb * 64, pwA, 0);
      if (liveB) storeZ(prB + nb * 64, pwB, 2);
    }
    if (__any_sync(~0u, bad1) && lane == 0 && ovf) atomicExch(ovf, 1u);
    __syncthreads();
  }

  // ---- Phase 1.5 + Phase 2: Exact 0-ULP mx8Wide1Pass at BM=96, NW=12 ----
  const int nch = I / 64, totalTiles2 = nch * TILES_PER_CH;
  auto issue2 = [&](int j, int sub, int s) {
    const uint32_t d = sbase + (uint32_t)(s * W2_STG), fb = bars2 + (uint32_t)(8 * s);
    mb_expect(fb, (uint32_t)W2_STG);
    if (sub < KC) tma2(d, &tmW1, fb, sub * 64, j * 128);
    else          tma2(d, &tmW2, fb, j * 64, (sub - KC) * 128);
  };
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < NST; ++s) if (s < totalTiles2) issue2(0, s, s);
  }

  {
    uint8_t*  sX_p = sg + G::OFF_SX;
    uint16_t* sSfX = reinterpret_cast<uint16_t*>(sg + G::OFF_SFX);
    constexpr int RPW = BM / NW;  // 8 rows/warp
    const P16* lnSrc = FUSE_GOUT ? dst : xIn;
    float sc0[8], of0[8], sc1[8], of1[8];
    (void)sc1; (void)of1;
    auto loadParam8 = [](const float* p, int idx8, float (&dst8)[8]) {
      const float4 a = __ldg(reinterpret_cast<const float4*>(p + idx8 * 8));
      const float4 b = __ldg(reinterpret_cast<const float4*>(p + idx8 * 8 + 4));
      dst8[0]=a.x; dst8[1]=a.y; dst8[2]=a.z; dst8[3]=a.w;
      dst8[4]=b.x; dst8[5]=b.y; dst8[6]=b.z; dst8[7]=b.w;
    };
    loadParam8(lnScale, lane, sc0);
    loadParam8(lnOffset, lane, of0);
    if constexpr (C == 320) {
      if (lane + 32 < N8) { loadParam8(lnScale, lane + 32, sc1); loadParam8(lnOffset, lane + 32, of1); }
    }
    auto unpack8 = [](uint4 u, float (&v)[8]) {
      const uint32_t w[4] = {u.x, u.y, u.z, u.w};
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = ldP16x2(&w[i]);
        v[2 * i] = f.x; v[2 * i + 1] = f.y; ss += f.x + f.y;
      }
      return ss;
    };
#pragma unroll 1
    for (int r = 0; r < RPW; ++r) {
      const int rl = warp * RPW + r;
      const size_t gr = row0 + (size_t)rl;
      const bool liveRow = (gr < rows);
      float v0[8], v1[8], sum = 0.f;
      (void)v1;
      if (liveRow) {
        const uint4* xr = reinterpret_cast<const uint4*>(lnSrc + gr * (size_t)C);
        sum += unpack8(xr[lane], v0);
        if constexpr (C == 320) {
          if (lane + 32 < N8) sum += unpack8(xr[lane + 32], v1);
        }
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) { v0[i] = 0.f; if constexpr (C == 320) v1[i] = 0.f; }
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
      const float mean = sum * (1.f / (float)C);
      float qd = 0.f;
      if (liveRow) {
#pragma unroll
        for (int i = 0; i < 8; ++i) { const float d = v0[i] - mean; qd += d * d; }
        if constexpr (C == 320) {
          if (lane + 32 < N8) {
#pragma unroll
            for (int i = 0; i < 8; ++i) { const float d = v1[i] - mean; qd += d * d; }
          }
        }
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) qd += __shfl_xor_sync(~0u, qd, o);
      const float inv = (qd == 0.f && isfinite(mean)) ? 0.f : rsqrtf(qd * (1.f / (float)C) + 1e-5f);
      auto quantStore8 = [&](int idx8, const float (&v)[8], const float (&sc)[8], const float (&of)[8], bool activeCol) {
        float y[8];
        bool nf = liveRow && !isfinite(qd);
        if (liveRow && activeCol) {
#pragma unroll
          for (int i = 0; i < 8; ++i) { y[i] = fmaf((v[i] - mean) * inv, sc[i], of[i]); nf |= !isfinite(y[i]); }
        } else {
#pragma unroll
          for (int i = 0; i < 8; ++i) y[i] = 0.f;
        }
        if (__any_sync(~0u, nf) && lane == 0 && ovf) atomicExch(ovf, 1u);
        float m = 0.f;
        if (liveRow && activeCol) {
#pragma unroll
          for (int i = 0; i < 8; ++i) m = fmaxf(m, fabsf(y[i]));
        }
        m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
        m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
        const uint32_t code = (liveRow && activeCol) ? ue8m0Of(m) : 127u;
        const float scInv = ue8m0Inv(code);
        const uint32_t qlo = (liveRow && activeCol) ? e4x4(y[0] * scInv, y[1] * scInv, y[2] * scInv, y[3] * scInv) : 0u;
        const uint32_t qhi = (liveRow && activeCol) ? e4x4(y[4] * scInv, y[5] * scInv, y[6] * scInv, y[7] * scInv) : 0u;
        if (activeCol) {
          const int kc = idx8 >> 3, sub8 = idx8 & 7, ch16 = sub8 >> 1;
          const int sw = ((ch16 ^ ((rl >> 1) & 3)) << 4) + ((sub8 & 1) << 3);
          *reinterpret_cast<uint2*>(sX_p + (size_t)kc * BM * 64 + rl * 64 + sw) = make_uint2(qlo, qhi);
          if ((idx8 & 3) == 0) reinterpret_cast<uint8_t*>(sSfX + kc * BM + rl)[(idx8 >> 2) & 1] = (uint8_t)code;
        }
      };
      quantStore8(lane, v0, sc0, of0, true);
      if constexpr (C == 320) quantStore8(lane + 32, v1, sc1, of1, lane + 32 < N8);
    }
  }
  __syncthreads();

  float acc[NT_W2][4];
#pragma unroll
  for (int nt = 0; nt < NT_W2; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;

  auto offA = [&](int kk) -> uint32_t {
    const int row = wm * RM + ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ch = kk * 2 + (lane >> 4);
    return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
  };
  const int rA_sf = wm * RM + g + ((lane & 1) << 3);
  const int colOff0 = ((t & 1) << 3) | ((t & 2) << 1);

  int curS = 0, prvS = 0, issJ = 0, issSub = NST, step = 0;
  uint32_t curPar = 0, prvPar = 0;
  auto stepWait = [&]() -> int {
    if (tid == 0 && step >= 1 && issJ < nch) {
      mb_wait(bars2 + 8u * (NST + prvS), prvPar);
      issue2(issJ, issSub, prvS);
      if (++issSub == TILES_PER_CH) { issSub = 0; ++issJ; }
    }
    __syncwarp();
    mb_wait(bars2 + 8u * curS, curPar);
    return curS;
  };
  auto stepRel = [&](int s) {
    fence_async_smem();
    __syncwarp();
    if (lane == 0) mb_arrive(bars2 + 8u * (NST + s));
    prvS = curS; prvPar = curPar;
    if (++curS == NST) { curS = 0; curPar ^= 1u; }
    ++step;
  };

#pragma unroll 1
  for (int j = 0; j < nch; ++j) {
    float ha[4][4], hb[4][4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      ha[k][0] = ha[k][1] = ha[k][2] = ha[k][3] = 0.f;
      hb[k][0] = hb[k][1] = hb[k][2] = hb[k][3] = 0.f;
    }
#pragma unroll 1
    for (int kc = 0; kc < KC; ++kc) {
      const int s = stepWait();
      const uint32_t wT = sbase + (uint32_t)(s * W2_STG);
      const uint32_t xT = sbase + (uint32_t)G::OFF_SX + (uint32_t)(kc * BM * 64);
      const uint4 sw1 = __ldg(sfW1 + ((j * KC + kc) * 2 + wn) * 8 + g);
      const uint32_t sA0 = (uint32_t)reinterpret_cast<const uint16_t*>(sg + G::OFF_SFX)[kc * BM + rA_sf];
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        uint32_t aReg[4], b[4];
        ldsm4(aReg, xT + offA(kk));
        ldsm4(b, wT + offB(wn * 64 + 0, kk));
        if (kk == 0) { mx8<0>(ha[0], aReg, b[0], b[1], sA0, sw1.x); mx8<0>(ha[1], aReg, b[2], b[3], sA0, sw1.x >> 16); }
        else         { mx8<1>(ha[0], aReg, b[0], b[1], sA0, sw1.x); mx8<1>(ha[1], aReg, b[2], b[3], sA0, sw1.x >> 16); }
        ldsm4(b, wT + offB(wn * 64 + 16, kk));
        if (kk == 0) { mx8<0>(ha[2], aReg, b[0], b[1], sA0, sw1.y); mx8<0>(ha[3], aReg, b[2], b[3], sA0, sw1.y >> 16); }
        else         { mx8<1>(ha[2], aReg, b[0], b[1], sA0, sw1.y); mx8<1>(ha[3], aReg, b[2], b[3], sA0, sw1.y >> 16); }
        ldsm4(b, wT + offB(wn * 64 + 32, kk));
        if (kk == 0) { mx8<0>(hb[0], aReg, b[0], b[1], sA0, sw1.z); mx8<0>(hb[1], aReg, b[2], b[3], sA0, sw1.z >> 16); }
        else         { mx8<1>(hb[0], aReg, b[0], b[1], sA0, sw1.z); mx8<1>(hb[1], aReg, b[2], b[3], sA0, sw1.z >> 16); }
        ldsm4(b, wT + offB(wn * 64 + 48, kk));
        if (kk == 0) { mx8<0>(hb[2], aReg, b[0], b[1], sA0, sw1.w); mx8<0>(hb[3], aReg, b[2], b[3], sA0, sw1.w >> 16); }
        else         { mx8<1>(hb[2], aReg, b[0], b[1], sA0, sw1.w); mx8<1>(hb[3], aReg, b[2], b[3], sA0, sw1.w >> 16); }
      }
      stepRel(s);
    }

    {
      uint8_t*  sH_p = sg + G::OFF_SH;
      uint16_t* sSfH = reinterpret_cast<uint16_t*>(sg + G::OFF_SFH);
      const int rl0 = wm * RM + g, rl1 = rl0 + 8;
      const size_t gr0 = row0 + (size_t)rl0, gr1 = row0 + (size_t)rl1;
      bool nfLo = false, nfHi = false;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float v0 = siluT(ha[k][0]) * hb[k][0], v1 = siluT(ha[k][1]) * hb[k][1];
        const float v2 = siluT(ha[k][2]) * hb[k][2], v3 = siluT(ha[k][3]) * hb[k][3];
        ha[k][0] = v0; ha[k][1] = v1; ha[k][2] = v2; ha[k][3] = v3;
        nfLo |= !(isfinite(v0) && isfinite(v1)); nfHi |= !(isfinite(v2) && isfinite(v3));
      }
      if (__any_sync(~0u, ((gr0 < rows) && nfLo) || ((gr1 < rows) && nfHi)) && lane == 0 && ovf) atomicExch(ovf, 1u);
      float mlo = 0.f, mhi = 0.f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        mlo = fmaxf(mlo, fmaxf(fabsf(ha[k][0]), fabsf(ha[k][1])));
        mhi = fmaxf(mhi, fmaxf(fabsf(ha[k][2]), fabsf(ha[k][3])));
      }
      mlo = fmaxf(mlo, __shfl_xor_sync(~0u, mlo, 1)); mlo = fmaxf(mlo, __shfl_xor_sync(~0u, mlo, 2));
      mhi = fmaxf(mhi, __shfl_xor_sync(~0u, mhi, 1)); mhi = fmaxf(mhi, __shfl_xor_sync(~0u, mhi, 2));
      const uint32_t clo = (gr0 < rows) ? ue8m0Of(mlo) : 127u;
      const uint32_t chi = (gr1 < rows) ? ue8m0Of(mhi) : 127u;
      const float ilo = ue8m0Inv(clo), ihi = ue8m0Inv(chi);
      if (t == 0) {
        reinterpret_cast<uint8_t*>(sSfH)[rl0 * 2 + wn] = (uint8_t)clo;
        reinterpret_cast<uint8_t*>(sSfH)[rl1 * 2 + wn] = (uint8_t)chi;
      }
      auto storeHRow = [&](int rl, int sub, float inv) {
        const uint32_t q0 = e4x2(ha[0][sub] * inv, ha[0][sub + 1] * inv);
        const uint32_t q1 = e4x2(ha[1][sub] * inv, ha[1][sub + 1] * inv);
        const uint32_t q2 = e4x2(ha[2][sub] * inv, ha[2][sub + 1] * inv);
        const uint32_t q3 = e4x2(ha[3][sub] * inv, ha[3][sub + 1] * inv);
        const uint32_t p01 = __shfl_xor_sync(~0u, (t & 1) ? q0 : q1, 1);
        const uint32_t p23 = __shfl_xor_sync(~0u, (t & 1) ? q2 : q3, 1);
        const uint32_t w0 = (t & 1) ? (p01 | (q1 << 16)) : (q0 | (p01 << 16));
        const uint32_t w1 = (t & 1) ? (p23 | (q3 << 16)) : (q2 | (p23 << 16));
        const int sw0 = ((wn * 2)     ^ ((rl >> 1) & 3)) << 4;
        const int sw1 = ((wn * 2 + 1) ^ ((rl >> 1) & 3)) << 4;
        *reinterpret_cast<uint32_t*>(sH_p + rl * 64 + sw0 + colOff0) = w0;
        *reinterpret_cast<uint32_t*>(sH_p + rl * 64 + sw1 + colOff0) = w1;
      };
      storeHRow(rl0, 0, ilo);
      storeHRow(rl1, 2, ihi);
    }
    auto pairBar = [&]() {
      if (wm == 0)      asm volatile("barrier.cta.sync 1, 64;\n" ::: "memory");
      else if (wm == 1) asm volatile("barrier.cta.sync 2, 64;\n" ::: "memory");
      else if (wm == 2) asm volatile("barrier.cta.sync 3, 64;\n" ::: "memory");
      else if (wm == 3) asm volatile("barrier.cta.sync 4, 64;\n" ::: "memory");
      else if (wm == 4) asm volatile("barrier.cta.sync 5, 64;\n" ::: "memory");
      else              asm volatile("barrier.cta.sync 6, 64;\n" ::: "memory");
    };
    pairBar();

    uint32_t hReg0[4], hReg1[4];
    const uint32_t sH_sf0 = (uint32_t)reinterpret_cast<const uint16_t*>(sg + G::OFF_SFH)[rA_sf];
    const uint32_t sH_u = sbase + (uint32_t)G::OFF_SH;
    ldsm4(hReg0, sH_u + offA(0));
    ldsm4(hReg1, sH_u + offA(1));
    pairBar();

#pragma unroll
    for (int wt = 0; wt < W2_NTILES; ++wt) {
      const int s = stepWait();
      const uint32_t wT = sbase + (uint32_t)(s * W2_STG);
      const int wnCols = (C == 256 || wt < 2) ? 64 : 32;
      const int wnNp   = (C == 256 || wt < 2) ? 4 : 2;
      const uint32_t* sf2Base = sfW2 + ((j * W2_NTILES + wt) * 2 + wn) * (4 * 8) + g;
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        if (p < wnNp) {
          const uint32_t sf2p = __ldg(sf2Base + p * 8);
          const int nt0 = wt * 8 + 2 * p;
          uint32_t b[4];
          ldsm4(b, wT + offB(wn * wnCols + p * 16, 0));
          mx8<0>(acc[nt0],     hReg0, b[0], b[1], sH_sf0, sf2p);
          mx8<0>(acc[nt0 + 1], hReg0, b[2], b[3], sH_sf0, sf2p >> 16);
          ldsm4(b, wT + offB(wn * wnCols + p * 16, 1));
          mx8<1>(acc[nt0],     hReg1, b[0], b[1], sH_sf0, sf2p);
          mx8<1>(acc[nt0 + 1], hReg1, b[2], b[3], sH_sf0, sf2p >> 16);
        }
      }
      stepRel(s);
    }
  }

  // ---- Phase 3: Residual epilogue (Ys in dead sW [0..24,576)) + async prefetch of hW if HAS_HEADS ----
  __syncthreads();
  if constexpr (HAS_HEADS) {
    half* WsH = reinterpret_cast<half*>(sg + G::OFF_WH);
    auto swW = [](int k, int c0) { return k * 16 + (c0 ^ ((k & 4) << 1)); };
    if (tid < 256) {
      const int k0 = tid >> 1, c0 = (tid & 1) * 8;
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int k = k0 + it * 128;
        cpAsync16B(WsH + swW(k, c0), hW + (size_t)k * 16 + c0);
      }
    }
    cpCommitB();
  }

  float* Ys = reinterpret_cast<float*>(sg) + warp * 16 * 32;
  bool badE = false;
#pragma unroll
  for (int wt = 0; wt < W2_NTILES; ++wt) {
    const int wnCols = (C == 256 || wt < 2) ? 64 : 32;
    const int wnQ32  = (C == 256 || wt < 2) ? 2 : 1;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      if (q >= wnQ32) continue;
      const int ntBase = wt * 8 + q * 4;
      const int colBase = wt * 128 + wn * wnCols + q * 32;
#pragma unroll
      for (int e8 = 0; e8 < 4; ++e8) {
        const int c = (e8 * 8 + 2 * t) ^ ((g & 3) << 3);
        *reinterpret_cast<float2*>(Ys + g * 32 + c)       = make_float2(acc[ntBase + e8][0], acc[ntBase + e8][1]);
        *reinterpret_cast<float2*>(Ys + (g + 8) * 32 + c) = make_float2(acc[ntBase + e8][2], acc[ntBase + e8][3]);
      }
      __syncwarp();
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int rl = i * 4 + (lane >> 3), cl = (lane & 7) * 4;
        const int clSw = ((lane & 7) ^ ((rl & 3) << 1)) * 4;
        const size_t row = row0 + (size_t)(wm * RM + rl);
        if (row < rows) {
          const float4 a4 = *reinterpret_cast<const float4*>(Ys + rl * 32 + clSw);
          uint2* dp = reinterpret_cast<uint2*>(dst + row * (size_t)C + colBase + cl);
          const uint2 cur = *dp;
          const float2 f0 = ldP16x2(&cur.x), f1 = ldP16x2(&cur.y);
          const uint32_t o0 = packP162B(f0.x + a4.x, f0.y + a4.y);
          const uint32_t o1 = packP162B(f1.x + a4.z, f1.y + a4.w);
          badE |= packedP162Bad(o0) || packedP162Bad(o1);
          *dp = make_uint2(o0, o1);
        }
      }
      __syncwarp();
    }
  }

  // ---- Phase 4 (C == 256, HAS_HEADS): Exact 0-ULP NH=16 lnNormHeadsK<256,4,P16> off L1/L2-hot dst ----
  if constexpr (HAS_HEADS) {
    __syncthreads();
    half* XsH = reinterpret_cast<half*>(sg);
    half* WsH = reinterpret_cast<half*>(sg + G::OFF_WH);
    auto swX = [](int r, int c) { return r * 256 + (c ^ ((r & 7) << 3)); };
    auto swW = [](int k, int c0) { return k * 16 + (c0 ^ ((k & 4) << 1)); };

    float hsc[8], hof[8];
    {
      const int ch = lane * 8;
      *reinterpret_cast<float4*>(hsc + 0) = __ldg(reinterpret_cast<const float4*>(hScale + ch + 0));
      *reinterpret_cast<float4*>(hsc + 4) = __ldg(reinterpret_cast<const float4*>(hScale + ch + 4));
      *reinterpret_cast<float4*>(hof + 0) = __ldg(reinterpret_cast<const float4*>(hOffset + ch + 0));
      *reinterpret_cast<float4*>(hof + 4) = __ldg(reinterpret_cast<const float4*>(hOffset + ch + 4));
    }
#pragma unroll 1
    for (int r = 0; r < 8; ++r) {
      const int rl = warp * 8 + r;
      const size_t gr = row0 + (size_t)rl;
      const bool live = (gr < rows);
      float v[8], s = 0.f, ss = 0.f;
      if (live) {
        const uint4 u = reinterpret_cast<const uint4*>(dst + gr * 256u)[lane];
        const uint32_t rw[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 f = ldP16x2(&rw[e]);
          v[2 * e] = f.x; v[2 * e + 1] = f.y;
          s += f.x + f.y; ss += f.x * f.x + f.y * f.y;
        }
      } else {
#pragma unroll
        for (int e = 0; e < 8; ++e) v[e] = 0.f;
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
      // A finite BF16 residual can square to infinity and silently zero the inverse.
      badE |= live && !isfinite(ss);
      const float mean = s / 256.f, inv = rsqrtf(fmaxf(ss / 256.f - mean * mean, 0.f) + 1e-5f);
      uint4 o4 = make_uint4(0u, 0u, 0u, 0u);
      if (live) {
        half2* oh = reinterpret_cast<half2*>(&o4);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          oh[e] = __floats2half2_rn((v[2 * e] - mean) * inv * hsc[2 * e] + hof[2 * e],
                                    (v[2 * e + 1] - mean) * inv * hsc[2 * e + 1] + hof[2 * e + 1]);
        }
      }
      *reinterpret_cast<uint4*>(XsH + swX(rl, lane * 8)) = o4;
    }
    cpWait0B();
    __syncthreads();

    constexpr int LDO = BM + 4;
    float* Os = reinterpret_cast<float*>(sg + G::OFF_OS);
    {
      float hacc[4] = {};
      const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
      uint32_t xa[2][4], f[2][4];
      ldsm4(xa[0], su(XsH + swX(wm * 16 + (lane & 15), cl)));
      ldsm4tB(f[0], su(WsH + swW(kl, cl)));
#pragma unroll
      for (int ks = 0; ks < 16; ++ks) {
        const int cur = ks & 1;
        if (ks + 1 < 16) {
          ldsm4(xa[cur ^ 1], su(XsH + swX(wm * 16 + (lane & 15), (ks + 1) * 16 + cl)));
          ldsm4tB(f[cur ^ 1], su(WsH + swW((ks + 1) * 16 + kl, cl)));
        }
        if (wn == 0) mma16816B(hacc, xa[cur], f[cur][0], f[cur][1]);
        else         mma16816B(hacc, xa[cur], f[cur][2], f[cur][3]);
      }
      const int r0 = wm * 16 + g, r1 = r0 + 8;
      const int h = wn * 8 + t * 2;
      Os[h * LDO + r0] = hacc[0]; Os[h * LDO + r1] = hacc[2];
      Os[(h + 1) * LDO + r0] = hacc[1]; Os[(h + 1) * LDO + r1] = hacc[3];
    }
    __syncthreads();
    for (int h = warp; h < 16; h += NW) {
#pragma unroll
      for (int r = lane; r < BM; r += 32) {
        if (row0 + (size_t)r < rows) {
          const float logit = Os[h * LDO + r];
          badE |= !isfinite(logit);
          hOut[(size_t)h * rows + row0 + (size_t)r] = logit;
        }
      }
    }
  }
  if (__any_sync(~0u, badE) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)tmWout; (void)tmW1; (void)tmW2; (void)sfWout; (void)sfW1; (void)sfW2;
  (void)g16; (void)xIn; (void)dst; (void)lnScale; (void)lnOffset; (void)rows; (void)I; (void)ovf;
  (void)hScale; (void)hOffset; (void)hW; (void)hOut;
#endif
}

#if LF_MXFP8_WIDE_BM96_384_SM12
// 1-CTA/SM BM=96 NW=12 (384 th) single-pass + optional fused GridCol Out for C=384 (OpenDDE trunk & refiner).
// Keeps 22 (standalone) or 20 (FUSE_GOUT) of 24 W2 accumulator tiles in registers and stashes the tail tiles in
// bank-conflict-free SMEM sAcc (12,288 B / 24,576 B) so both variants compile at 0 B stack / 0 B spills with
// comfortable register headroom across CUDA 12.9 and CUDA 13.5 (81,824 B / 94,112 B SMEM <= 101,376 B).
template <bool FUSE_GOUT>
struct CfgBM96_384 {
  static constexpr int C = 384, BM = 96, WM_W = 6, NW = 12, NTH = 384, RM = 16, NST = 3;
  static constexpr int KC = 6, K32 = 12, N8 = 48;
  static constexpr int W1_STG = 4096, W2_STG = 8192, W2_NTILES = 3, NT_W2 = 24;
  static constexpr int STASH_WT = FUSE_GOUT ? 4 : 2, NT_REG = NT_W2 - STASH_WT;
  static constexpr int TILES_PER_CH = KC + W2_NTILES;
  static constexpr size_t OFF_W    = 0;
  static constexpr size_t OFF_SX   = (size_t)NST * W2_STG;                               // 24,576
  static constexpr size_t OFF_SH   = OFF_SX + (size_t)KC * BM * 64;                      // 61,440
  static constexpr size_t OFF_SFX  = OFF_SH + (size_t)BM * 64;                           // 67,584
  static constexpr size_t OFF_SFH  = OFF_SFX + (size_t)KC * BM * 2;                      // 68,736
  static constexpr size_t OFF_B1   = (OFF_SFH + (size_t)BM * 2 + 15u) & ~size_t(15);     // 68,928
  static constexpr size_t OFF_B2   = OFF_B1 + (size_t)(2 * NST) * 8u;                    // 68,976
  static constexpr size_t OFF_SACC = (OFF_B2 + (size_t)(2 * NST) * 8u + 15u) & ~size_t(15); // 69,024
  static constexpr size_t SACC_BYTES = (size_t)STASH_WT * 4u * (size_t)NTH * sizeof(float); // 12,288 / 24,576
  static constexpr size_t SMEM     = OFF_SACC + SACC_BYTES + 512u;                       // 81,824 / 94,112
  static_assert((OFF_W & 511u) == 0 && (W2_STG & 511u) == 0 && (OFF_SX & 511u) == 0, "SWIZZLE_64B 512B alignment");
  static_assert((size_t)NW * 16 * 32 * 4 <= OFF_SX, "Ys epilogue fits in dead sW");
  static_assert((size_t)WM_W * K32 * 32 * 16 == OFF_SH - OFF_SX, "Phase 1 xaSm fits sX");
  static_assert((size_t)WM_W * KC * 32 * 2 <= OFF_SFX - OFF_SH, "Phase 1 sfaSm fits sH");
  static_assert((STASH_WT & 1) == 0 && NT_REG > 0 && NT_REG < NT_W2, "even STASH_WT keeps tile pairs aligned");
  static_assert(SMEM == (FUSE_GOUT ? SMEM_BM96_384_GOUT : SMEM_BM96_384) && SMEM <= 101376u, "SMEM_BM96_384 mismatch");
};

template <bool FUSE_GOUT>
static __global__ void __launch_bounds__(384, 1)
mx8WideBM96_384K(const __grid_constant__ CUtensorMap tmWout,
                 const __grid_constant__ CUtensorMap tmW1,
                 const __grid_constant__ CUtensorMap tmW2,
                 const uint4* __restrict__ sfWout,
                 const uint4* __restrict__ sfW1,
                 const uint32_t* __restrict__ sfW2,
                 const P16* g16, const P16* xIn, P16* dst,
                 const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
                 size_t rows, int I, unsigned* __restrict__ ovf) {
#if MX8W12_DEV
  using G = CfgBM96_384<FUSE_GOUT>;
  constexpr int C = G::C, BM = G::BM, KC = G::KC, K32 = G::K32, N8 = G::N8;
  constexpr int NW = G::NW, NTH = G::NTH, RM = G::RM, NST = G::NST;
  constexpr int W1_STG = G::W1_STG, W2_STG = G::W2_STG, W2_NTILES = G::W2_NTILES;
  constexpr int NT_REG = G::NT_REG, STASH_WT = G::STASH_WT, TILES_PER_CH = G::TILES_PER_CH;
  (void)K32; (void)W1_STG;

  extern __shared__ __align__(1024) uint8_t smraw[];
  const uint32_t s0 = su(smraw), pad = (512u - (s0 & 511u)) & 511u, sbase = s0 + pad;

  if (threadIdx.x == 0) {
    const uint32_t b2 = sbase + (uint32_t)G::OFF_B2;
#pragma unroll
    for (int s = 0; s < NST; ++s) {
      if constexpr (FUSE_GOUT) {
        const uint32_t b1 = sbase + (uint32_t)G::OFF_B1;
        mb_init(b1 + 8u * s, 1);
        mb_init(b1 + 8u * (NST + s), NW);
      }
      mb_init(b2 + 8u * s, 1);
      mb_init(b2 + 8u * (NST + s), NW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  auto offB = [](int rowBase, int kk, int lane) -> uint32_t {
    const int row = rowBase + (lane >> 4) * 8 + (lane & 7);
    const int ch = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
  };

  if constexpr (FUSE_GOUT) {
    uint8_t* sg = smraw + ((512u - (su(smraw) & 511u)) & 511u);
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wm = warp >> 1, wn = warp & 1;
    const size_t row0 = (size_t)blockIdx.x * (size_t)BM;
    const uint32_t bars1 = sbase + (uint32_t)G::OFF_B1;
    uint4*    xaSm  = reinterpret_cast<uint4*>(sg + G::OFF_SX);
    uint16_t* sfaSm = reinterpret_cast<uint16_t*>(sg + G::OFF_SH);
    constexpr int totalTiles1 = KC * KC;
    auto issue1 = [&](int nb, int kb, int s) {
      const uint32_t d = sbase + (uint32_t)(s * W1_STG), fb = bars1 + (uint32_t)(8 * s);
      mb_expect(fb, (uint32_t)W1_STG);
      tma2(d, &tmWout, fb, kb * 64, nb * 64);
    };
    if (tid == 0) {
#pragma unroll
      for (int s = 0; s < NST; ++s) issue1(0, s, s);
    }
    const size_t rowA = row0 + (size_t)(wm * 16 + g), rowB = rowA + 8u;
    const bool liveA = (rowA < rows), liveB = (rowB < rows);
    const P16* gA = g16 + (liveA ? rowA * (size_t)C : 0) + t * 8;
    const P16* gB = g16 + (liveB ? rowB * (size_t)C : 0) + t * 8;
    bool bad1 = false;
    const int kbStart = wn * 3, kbEnd = kbStart + 3;
#pragma unroll 1
    for (int kb = kbStart; kb < kbEnd; ++kb) {
      uint32_t sfWord = 0u;
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const int k32 = kb * 2 + kk;
        const uint4 va = liveA ? ldCsU4B(reinterpret_cast<const uint4*>(gA + k32 * 32)) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 vb = liveB ? ldCsU4B(reinterpret_cast<const uint4*>(gB + k32 * 32)) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t ra[4] = {va.x, va.y, va.z, va.w}, rb[4] = {vb.x, vb.y, vb.z, vb.w};
        float yA[8], yB[8];
        bool nfA = false, nfB = false;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 fa = ldP16x2(&ra[j]), fb = ldP16x2(&rb[j]);
          yA[2 * j] = fa.x; yA[2 * j + 1] = fa.y; yB[2 * j] = fb.x; yB[2 * j + 1] = fb.y;
          nfA |= !(isfinite(fa.x) && isfinite(fa.y)); nfB |= !(isfinite(fb.x) && isfinite(fb.y));
        }
        bad1 |= (liveA && nfA) || (liveB && nfB);
        float mA = 0.f, mB = 0.f;
        if (liveA) {
#pragma unroll
          for (int i = 0; i < 8; ++i) mA = fmaxf(mA, fabsf(yA[i]));
        }
        if (liveB) {
#pragma unroll
          for (int i = 0; i < 8; ++i) mB = fmaxf(mB, fabsf(yB[i]));
        }
        mA = fmaxf(mA, __shfl_xor_sync(~0u, mA, 1)); mA = fmaxf(mA, __shfl_xor_sync(~0u, mA, 2));
        mB = fmaxf(mB, __shfl_xor_sync(~0u, mB, 1)); mB = fmaxf(mB, __shfl_xor_sync(~0u, mB, 2));
        const uint32_t cA = liveA ? ue8m0Of(mA) : 127u, cB = liveB ? ue8m0Of(mB) : 127u;
        const float iA = ue8m0Inv(cA), iB = ue8m0Inv(cB);
        xaSm[(wm * K32 + k32) * 32 + lane] = make_uint4(
            liveA ? e4x4(yA[0] * iA, yA[1] * iA, yA[2] * iA, yA[3] * iA) : 0u,
            liveB ? e4x4(yB[0] * iB, yB[1] * iB, yB[2] * iB, yB[3] * iB) : 0u,
            liveA ? e4x4(yA[4] * iA, yA[5] * iA, yA[6] * iA, yA[7] * iA) : 0u,
            liveB ? e4x4(yB[4] * iB, yB[5] * iB, yB[6] * iB, yB[7] * iB) : 0u);
        sfWord |= (((lane & 1) ? cB : cA) << (8 * kk));
      }
      sfaSm[(wm * KC + kb) * 32 + lane] = (uint16_t)sfWord;
    }
    __syncthreads();

    const int colHalf = wn * 32;
    P16* prA = dst + (liveA ? rowA * (size_t)C : 0) + colHalf + t * 8;
    P16* prB = dst + (liveB ? rowB * (size_t)C : 0) + colHalf + t * 8;
    int st1 = 0, par1 = 0, pst1 = 0, ppar1 = 0, issNb = 0, issKb = NST, issued1 = NST, step1 = 0;
#pragma unroll 1
    for (int nb = 0; nb < KC; ++nb) {
      float acc1[4][4];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) acc1[nt][0] = acc1[nt][1] = acc1[nt][2] = acc1[nt][3] = 0.f;
      uint4 pwA = make_uint4(0u, 0u, 0u, 0u), pwB = make_uint4(0u, 0u, 0u, 0u);
      if (liveA) pwA = *reinterpret_cast<const uint4*>(prA + nb * 64);
      if (liveB) pwB = *reinterpret_cast<const uint4*>(prB + nb * 64);
#pragma unroll 1
      for (int kb = 0; kb < KC; ++kb) {
        if (tid == 0 && step1 >= 1 && issued1 < totalTiles1) {
          mb_wait(bars1 + 8u * (NST + pst1), (uint32_t)ppar1);
          issue1(issNb, issKb, pst1);
          ++issued1;
          if (++issKb == KC) { issKb = 0; ++issNb; }
        }
        __syncwarp();
        mb_wait(bars1 + 8u * st1, (uint32_t)par1);
        const uint32_t wT = sbase + (uint32_t)(st1 * W1_STG);
        const uint4 sw = __ldg(sfWout + (nb * KC + kb) * 8 + g);
        const uint32_t sb[4] = {
          wn ? sw.z : sw.x, wn ? (sw.z >> 16) : (sw.x >> 16),
          wn ? sw.w : sw.y, wn ? (sw.w >> 16) : (sw.y >> 16)
        };
        const uint32_t sA = (uint32_t)sfaSm[(wm * KC + kb) * 32 + lane];
        const uint4 a0v = xaSm[(wm * K32 + kb * 2 + 0) * 32 + lane];
        const uint4 a1v = xaSm[(wm * K32 + kb * 2 + 1) * 32 + lane];
        const uint32_t a0[4] = {a0v.x, a0v.y, a0v.z, a0v.w};
        const uint32_t a1[4] = {a1v.x, a1v.y, a1v.z, a1v.w};
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          uint32_t b0[4], b1[4];
          ldsm4(b0, wT + offB(colHalf + p * 16, 0, lane));
          ldsm4(b1, wT + offB(colHalf + p * 16, 1, lane));
          mx8<0>(acc1[2 * p],     a0, b0[0], b0[1], sA, sb[2 * p]);
          mx8<0>(acc1[2 * p + 1], a0, b0[2], b0[3], sA, sb[2 * p + 1]);
          mx8<1>(acc1[2 * p],     a1, b1[0], b1[1], sA, sb[2 * p]);
          mx8<1>(acc1[2 * p + 1], a1, b1[2], b1[3], sA, sb[2 * p + 1]);
        }
        fence_async_smem();
        __syncwarp();
        if (lane == 0) mb_arrive(bars1 + 8u * (NST + st1));
        pst1 = st1; ppar1 = par1;
        if (++st1 == NST) { st1 = 0; par1 ^= 1; }
        ++step1;
      }
      auto storeZ = [&](P16* dst8, uint4 pw, int sub) {
        const uint32_t ps[4] = {pw.x, pw.y, pw.z, pw.w};
        uint32_t o[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float2 v = ldP16x2(&ps[k]);
          o[k] = packP162B(v.x + acc1[k][sub], v.y + acc1[k][sub + 1]);
          bad1 |= packedP162Bad(o[k]);
        }
        *reinterpret_cast<uint4*>(dst8) = make_uint4(o[0], o[1], o[2], o[3]);
      };
      if (liveA) storeZ(prA + nb * 64, pwA, 0);
      if (liveB) storeZ(prB + nb * 64, pwB, 2);
    }
    if (__any_sync(~0u, bad1) && lane == 0 && ovf) atomicExch(ovf, 1u);
    __syncthreads();
  }

  // Phase 1.5: LN + quant (isolated scope so LN params/values die before Phase 2 acc!)
  {
    uint8_t* sg = smraw + ((512u - (su(smraw) & 511u)) & 511u);
    const int nch = I / 64, totalTiles2 = nch * TILES_PER_CH;
    if (threadIdx.x == 0) {
      const uint32_t b2 = sbase + (uint32_t)G::OFF_B2;
#pragma unroll
      for (int s = 0; s < NST; ++s) {
        if (s < totalTiles2) {
          const uint32_t d = sbase + (uint32_t)(s * W2_STG), fb = b2 + (uint32_t)(8 * s);
          mb_expect(fb, (uint32_t)W2_STG);
          tma2(d, &tmW1, fb, s * 64, 0);
        }
      }
    }
    const int warp = (int)threadIdx.x >> 5, lane = (int)threadIdx.x & 31;
    const size_t row0 = (size_t)blockIdx.x * (size_t)BM;
    uint8_t*  sX_p = sg + G::OFF_SX;
    uint16_t* sSfX = reinterpret_cast<uint16_t*>(sg + G::OFF_SFX);
    constexpr int RPW = BM / NW;
    const P16* lnSrc = FUSE_GOUT ? dst : xIn;
    float sc0[8], of0[8], sc1[8], of1[8];
    auto loadParam8 = [](const float* p, int idx8, float (&dst8)[8]) {
      const float4 a = __ldg(reinterpret_cast<const float4*>(p + idx8 * 8));
      const float4 b = __ldg(reinterpret_cast<const float4*>(p + idx8 * 8 + 4));
      dst8[0]=a.x; dst8[1]=a.y; dst8[2]=a.z; dst8[3]=a.w;
      dst8[4]=b.x; dst8[5]=b.y; dst8[6]=b.z; dst8[7]=b.w;
    };
    loadParam8(lnScale, lane, sc0); loadParam8(lnOffset, lane, of0);
    if (lane + 32 < N8) { loadParam8(lnScale, lane + 32, sc1); loadParam8(lnOffset, lane + 32, of1); }
    auto unpack8 = [](uint4 u, float (&v)[8]) {
      const uint32_t w[4] = {u.x, u.y, u.z, u.w};
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = ldP16x2(&w[i]);
        v[2 * i] = f.x; v[2 * i + 1] = f.y; ss += f.x + f.y;
      }
      return ss;
    };
#pragma unroll 1
    for (int r = 0; r < RPW; ++r) {
      const int rl = warp * RPW + r;
      const size_t gr = row0 + (size_t)rl;
      const bool liveRow = (gr < rows);
      float v0[8], v1[8], sum = 0.f;
      if (liveRow) {
        const uint4* xr = reinterpret_cast<const uint4*>(lnSrc + gr * (size_t)C);
        sum += unpack8(xr[lane], v0);
        if (lane + 32 < N8) sum += unpack8(xr[lane + 32], v1);
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) { v0[i] = 0.f; v1[i] = 0.f; }
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
      const float mean = sum * (1.f / (float)C);
      float qd = 0.f;
      if (liveRow) {
#pragma unroll
        for (int i = 0; i < 8; ++i) { const float d = v0[i] - mean; qd += d * d; }
        if (lane + 32 < N8) {
#pragma unroll
          for (int i = 0; i < 8; ++i) { const float d = v1[i] - mean; qd += d * d; }
        }
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) qd += __shfl_xor_sync(~0u, qd, o);
      const float inv = (qd == 0.f && isfinite(mean)) ? 0.f : rsqrtf(qd * (1.f / (float)C) + 1e-5f);
      auto quantStore8 = [&](int idx8, const float (&v)[8], const float (&sc)[8], const float (&of)[8], bool activeCol) {
        float y[8];
        bool nf = liveRow && !isfinite(qd);
        if (liveRow && activeCol) {
#pragma unroll
          for (int i = 0; i < 8; ++i) { y[i] = fmaf((v[i] - mean) * inv, sc[i], of[i]); nf |= !isfinite(y[i]); }
        } else {
#pragma unroll
          for (int i = 0; i < 8; ++i) y[i] = 0.f;
        }
        if (__any_sync(~0u, nf) && lane == 0 && ovf) atomicExch(ovf, 1u);
        float m = 0.f;
        if (liveRow && activeCol) {
#pragma unroll
          for (int i = 0; i < 8; ++i) m = fmaxf(m, fabsf(y[i]));
        }
        m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
        m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
        const uint32_t code = (liveRow && activeCol) ? ue8m0Of(m) : 127u;
        const float scInv = ue8m0Inv(code);
        const uint32_t qlo = (liveRow && activeCol) ? e4x4(y[0] * scInv, y[1] * scInv, y[2] * scInv, y[3] * scInv) : 0u;
        const uint32_t qhi = (liveRow && activeCol) ? e4x4(y[4] * scInv, y[5] * scInv, y[6] * scInv, y[7] * scInv) : 0u;
        if (activeCol) {
          const int kc = idx8 >> 3, sub8 = idx8 & 7, ch16 = sub8 >> 1;
          const int sw = ((ch16 ^ ((rl >> 1) & 3)) << 4) + ((sub8 & 1) << 3);
          *reinterpret_cast<uint2*>(sX_p + (size_t)kc * BM * 64 + rl * 64 + sw) = make_uint2(qlo, qhi);
          if ((idx8 & 3) == 0) reinterpret_cast<uint8_t*>(sSfX + kc * BM + rl)[(idx8 >> 2) & 1] = (uint8_t)code;
        }
      };
      quantStore8(lane, v0, sc0, of0, true);
      quantStore8(lane + 32, v1, sc1, of1, lane + 32 < N8);
    }
    float* sAcc = reinterpret_cast<float*>(sg + G::OFF_SACC);
    const int tid = (int)threadIdx.x;
#pragma unroll
    for (int k = 0; k < STASH_WT * 4; ++k) sAcc[k * NTH + tid] = 0.f;
  }
  __syncthreads();

  // Phase 2: 0-spill main loop (22 tiles in regs + 2 tiles in bank-free sAcc)
  float acc[NT_REG][4];
#pragma unroll
  for (int nt = 0; nt < NT_REG; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;

  int step = 0;
  auto stepWait = [&]() -> int {
    const uint32_t b2 = sbase + (uint32_t)G::OFF_B2;
    const int curS = step % NST;
    const uint32_t curPar = (uint32_t)((step / NST) & 1);
    if (threadIdx.x == 0 && step >= 1) {
      const int issStep = step - 1 + NST;
      const int issJ = issStep / TILES_PER_CH;
      if (issJ < (I >> 6)) {
        const int issSub = issStep - issJ * TILES_PER_CH;
        const int prvS = (step - 1) % NST;
        const uint32_t prvPar = (uint32_t)(((step - 1) / NST) & 1);
        mb_wait(b2 + 8u * (NST + prvS), prvPar);
        const uint32_t d = sbase + (uint32_t)(prvS * W2_STG), fb = b2 + (uint32_t)(8 * prvS);
        mb_expect(fb, (uint32_t)W2_STG);
        if (issSub < KC) tma2(d, &tmW1, fb, issSub * 64, issJ * 128);
        else             tma2(d, &tmW2, fb, issJ * 64, (issSub - KC) * 128);
      }
    }
    __syncwarp();
    mb_wait(b2 + 8u * curS, curPar);
    return curS;
  };
  auto stepRel = [&](int s) {
    fence_async_smem();
    __syncwarp();
    if ((threadIdx.x & 31) == 0) mb_arrive(sbase + (uint32_t)G::OFF_B2 + 8u * (NST + s));
    ++step;
  };

#pragma unroll 1
  for (int j = 0; j < (I >> 6); ++j) {
    const int warp = (int)threadIdx.x >> 5, lane = (int)threadIdx.x & 31;
    const int wm = warp >> 1, wn = warp & 1, g = lane >> 2;
    const int rA_sf = wm * RM + g + ((lane & 1) << 3);
    auto offA = [&](int kk) -> uint32_t {
      const int row = wm * RM + ((lane >> 3) & 1) * 8 + (lane & 7);
      const int ch = kk * 2 + (lane >> 4);
      return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
    };

    {
      float ha[4][4], hb[4][4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        ha[k][0] = ha[k][1] = ha[k][2] = ha[k][3] = 0.f;
        hb[k][0] = hb[k][1] = hb[k][2] = hb[k][3] = 0.f;
      }
#pragma unroll 1
      for (int kc = 0; kc < KC; ++kc) {
        const int s = stepWait();
        const uint32_t wT = sbase + (uint32_t)(s * W2_STG);
        const uint32_t xT = sbase + (uint32_t)G::OFF_SX + (uint32_t)(kc * BM * 64);
        const uint4 sw1 = __ldg(sfW1 + ((j * KC + kc) * 2 + wn) * 8 + g);
        uint32_t sA0;
        {
          const uint32_t sfAddr = sbase + (uint32_t)G::OFF_SFX + (uint32_t)((kc * BM + rA_sf) * 2);
          asm volatile("ld.shared.u16 %0, [%1];\n" : "=r"(sA0) : "r"(sfAddr));
        }
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          uint32_t aReg[4], b[4];
          ldsm4(aReg, xT + offA(kk));
          ldsm4(b, wT + offB(wn * 64 + 0, kk, lane));
          if (kk == 0) { mx8<0>(ha[0], aReg, b[0], b[1], sA0, sw1.x); mx8<0>(ha[1], aReg, b[2], b[3], sA0, sw1.x >> 16); }
          else         { mx8<1>(ha[0], aReg, b[0], b[1], sA0, sw1.x); mx8<1>(ha[1], aReg, b[2], b[3], sA0, sw1.x >> 16); }
          ldsm4(b, wT + offB(wn * 64 + 16, kk, lane));
          if (kk == 0) { mx8<0>(ha[2], aReg, b[0], b[1], sA0, sw1.y); mx8<0>(ha[3], aReg, b[2], b[3], sA0, sw1.y >> 16); }
          else         { mx8<1>(ha[2], aReg, b[0], b[1], sA0, sw1.y); mx8<1>(ha[3], aReg, b[2], b[3], sA0, sw1.y >> 16); }
          ldsm4(b, wT + offB(wn * 64 + 32, kk, lane));
          if (kk == 0) { mx8<0>(hb[0], aReg, b[0], b[1], sA0, sw1.z); mx8<0>(hb[1], aReg, b[2], b[3], sA0, sw1.z >> 16); }
          else         { mx8<1>(hb[0], aReg, b[0], b[1], sA0, sw1.z); mx8<1>(hb[1], aReg, b[2], b[3], sA0, sw1.z >> 16); }
          ldsm4(b, wT + offB(wn * 64 + 48, kk, lane));
          if (kk == 0) { mx8<0>(hb[2], aReg, b[0], b[1], sA0, sw1.w); mx8<0>(hb[3], aReg, b[2], b[3], sA0, sw1.w >> 16); }
          else         { mx8<1>(hb[2], aReg, b[0], b[1], sA0, sw1.w); mx8<1>(hb[3], aReg, b[2], b[3], sA0, sw1.w >> 16); }
        }
        stepRel(s);
      }

      uint8_t* sg = smraw + ((512u - (su(smraw) & 511u)) & 511u);
      uint8_t*  sH_p = sg + G::OFF_SH;
      uint16_t* sSfH = reinterpret_cast<uint16_t*>(sg + G::OFF_SFH);
      const int rl0 = wm * RM + g, rl1 = rl0 + 8, t = lane & 3;
      const size_t row0 = (size_t)blockIdx.x * (size_t)BM;
      const size_t gr0 = row0 + (size_t)rl0, gr1 = row0 + (size_t)rl1;
      bool nfLo = false, nfHi = false;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float v0 = siluT(ha[k][0]) * hb[k][0], v1 = siluT(ha[k][1]) * hb[k][1];
        const float v2 = siluT(ha[k][2]) * hb[k][2], v3 = siluT(ha[k][3]) * hb[k][3];
        ha[k][0] = v0; ha[k][1] = v1; ha[k][2] = v2; ha[k][3] = v3;
        nfLo |= !(isfinite(v0) && isfinite(v1)); nfHi |= !(isfinite(v2) && isfinite(v3));
      }
      if (__any_sync(~0u, ((gr0 < rows) && nfLo) || ((gr1 < rows) && nfHi)) && lane == 0 && ovf) atomicExch(ovf, 1u);
      float mlo = 0.f, mhi = 0.f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        mlo = fmaxf(mlo, fmaxf(fabsf(ha[k][0]), fabsf(ha[k][1])));
        mhi = fmaxf(mhi, fmaxf(fabsf(ha[k][2]), fabsf(ha[k][3])));
      }
      mlo = fmaxf(mlo, __shfl_xor_sync(~0u, mlo, 1)); mlo = fmaxf(mlo, __shfl_xor_sync(~0u, mlo, 2));
      mhi = fmaxf(mhi, __shfl_xor_sync(~0u, mhi, 1)); mhi = fmaxf(mhi, __shfl_xor_sync(~0u, mhi, 2));
      const uint32_t clo = (gr0 < rows) ? ue8m0Of(mlo) : 127u;
      const uint32_t chi = (gr1 < rows) ? ue8m0Of(mhi) : 127u;
      const float ilo = ue8m0Inv(clo), ihi = ue8m0Inv(chi);
      if (t == 0) {
        reinterpret_cast<uint8_t*>(sSfH)[rl0 * 2 + wn] = (uint8_t)clo;
        reinterpret_cast<uint8_t*>(sSfH)[rl1 * 2 + wn] = (uint8_t)chi;
      }
      const int colOff0 = ((t & 1) << 3) | ((t & 2) << 1);
      auto storeHRow = [&](int rl, int sub, float inv) {
        const uint32_t q0 = e4x2(ha[0][sub] * inv, ha[0][sub + 1] * inv);
        const uint32_t q1 = e4x2(ha[1][sub] * inv, ha[1][sub + 1] * inv);
        const uint32_t q2 = e4x2(ha[2][sub] * inv, ha[2][sub + 1] * inv);
        const uint32_t q3 = e4x2(ha[3][sub] * inv, ha[3][sub + 1] * inv);
        const uint32_t p01 = __shfl_xor_sync(~0u, (t & 1) ? q0 : q1, 1);
        const uint32_t p23 = __shfl_xor_sync(~0u, (t & 1) ? q2 : q3, 1);
        const uint32_t w0 = (t & 1) ? (p01 | (q1 << 16)) : (q0 | (p01 << 16));
        const uint32_t w1 = (t & 1) ? (p23 | (q3 << 16)) : (q2 | (p23 << 16));
        const int sw0 = ((wn * 2)     ^ ((rl >> 1) & 3)) << 4;
        const int sw1 = ((wn * 2 + 1) ^ ((rl >> 1) & 3)) << 4;
        *reinterpret_cast<uint32_t*>(sH_p + rl * 64 + sw0 + colOff0) = w0;
        *reinterpret_cast<uint32_t*>(sH_p + rl * 64 + sw1 + colOff0) = w1;
      };
      storeHRow(rl0, 0, ilo);
      storeHRow(rl1, 2, ihi);
    }

    auto pairBar = [&]() {
      if (wm == 0)      asm volatile("barrier.cta.sync 1, 64;\n" ::: "memory");
      else if (wm == 1) asm volatile("barrier.cta.sync 2, 64;\n" ::: "memory");
      else if (wm == 2) asm volatile("barrier.cta.sync 3, 64;\n" ::: "memory");
      else if (wm == 3) asm volatile("barrier.cta.sync 4, 64;\n" ::: "memory");
      else if (wm == 4) asm volatile("barrier.cta.sync 5, 64;\n" ::: "memory");
      else              asm volatile("barrier.cta.sync 6, 64;\n" ::: "memory");
    };
    pairBar();
    uint32_t hReg0[4], hReg1[4], sH_sf0;
    {
      const uint32_t sfAddr = sbase + (uint32_t)G::OFF_SFH + (uint32_t)(rA_sf * 2);
      asm volatile("ld.shared.u16 %0, [%1];\n" : "=r"(sH_sf0) : "r"(sfAddr));
    }
    const uint32_t sH_u = sbase + (uint32_t)G::OFF_SH;
    ldsm4(hReg0, sH_u + offA(0));
    ldsm4(hReg1, sH_u + offA(1));
    pairBar();

#pragma unroll
    for (int wt = 0; wt < W2_NTILES; ++wt) {
      const int s = stepWait();
      const uint32_t wT = sbase + (uint32_t)(s * W2_STG);
      const uint32_t* sf2Base = sfW2 + ((j * W2_NTILES + wt) * 2 + wn) * (4 * 8) + g;
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const uint32_t sf2p = __ldg(sf2Base + p * 8);
        const int nt0 = wt * 8 + 2 * p;
        uint32_t b0[4], b1[4];
        ldsm4(b0, wT + offB(wn * 64 + p * 16, 0, lane));
        ldsm4(b1, wT + offB(wn * 64 + p * 16, 1, lane));
        if (nt0 >= NT_REG) {
          uint8_t* sg = smraw + ((512u - (su(smraw) & 511u)) & 511u);
          float* sAcc = reinterpret_cast<float*>(sg + G::OFF_SACC);
          const int tid = (int)threadIdx.x;
          const int st = nt0 - NT_REG;
          float tmp0[4], tmp1[4];
#pragma unroll
          for (int k = 0; k < 4; ++k) tmp0[k] = sAcc[((st + 0) * 4 + k) * NTH + tid];
#pragma unroll
          for (int k = 0; k < 4; ++k) tmp1[k] = sAcc[((st + 1) * 4 + k) * NTH + tid];
          mx8<0>(tmp0, hReg0, b0[0], b0[1], sH_sf0, sf2p);
          mx8<0>(tmp1, hReg0, b0[2], b0[3], sH_sf0, sf2p >> 16);
          mx8<1>(tmp0, hReg1, b1[0], b1[1], sH_sf0, sf2p);
          mx8<1>(tmp1, hReg1, b1[2], b1[3], sH_sf0, sf2p >> 16);
#pragma unroll
          for (int k = 0; k < 4; ++k) sAcc[((st + 0) * 4 + k) * NTH + tid] = tmp0[k];
#pragma unroll
          for (int k = 0; k < 4; ++k) sAcc[((st + 1) * 4 + k) * NTH + tid] = tmp1[k];
        } else {
          mx8<0>(acc[nt0],     hReg0, b0[0], b0[1], sH_sf0, sf2p);
          mx8<0>(acc[nt0 + 1], hReg0, b0[2], b0[3], sH_sf0, sf2p >> 16);
          mx8<1>(acc[nt0],     hReg1, b1[0], b1[1], sH_sf0, sf2p);
          mx8<1>(acc[nt0 + 1], hReg1, b1[2], b1[3], sH_sf0, sf2p >> 16);
        }
      }
      stepRel(s);
    }
  }

  // Phase 3: Residual epilogue (Ys in dead sW [0..24,576))
  __syncthreads();
  uint8_t* sg = smraw + ((512u - (su(smraw) & 511u)) & 511u);
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;
  const size_t row0 = (size_t)blockIdx.x * (size_t)BM;
  float* Ys = reinterpret_cast<float*>(sg) + warp * 16 * 32;
  bool badE = false;
#pragma unroll
  for (int wt = 0; wt < W2_NTILES; ++wt) {
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int ntBase = wt * 8 + q * 4;
      const int colBase = wt * 128 + wn * 64 + q * 32;
#pragma unroll
      for (int e8 = 0; e8 < 4; ++e8) {
        const int c = (e8 * 8 + 2 * t) ^ ((g & 3) << 3);
        const int ntIdx = ntBase + e8;
        float r0, r1, r2, r3;
        if (ntIdx >= NT_REG) {
          const float* sAcc = reinterpret_cast<const float*>(sg + G::OFF_SACC);
          const int st = ntIdx - NT_REG;
          r0 = sAcc[(st * 4 + 0) * NTH + tid]; r1 = sAcc[(st * 4 + 1) * NTH + tid];
          r2 = sAcc[(st * 4 + 2) * NTH + tid]; r3 = sAcc[(st * 4 + 3) * NTH + tid];
        } else {
          r0 = acc[ntIdx][0]; r1 = acc[ntIdx][1]; r2 = acc[ntIdx][2]; r3 = acc[ntIdx][3];
        }
        *reinterpret_cast<float2*>(Ys + g * 32 + c)       = make_float2(r0, r1);
        *reinterpret_cast<float2*>(Ys + (g + 8) * 32 + c) = make_float2(r2, r3);
      }
      __syncwarp();
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int rl = i * 4 + (lane >> 3), cl = (lane & 7) * 4;
        const int clSw = ((lane & 7) ^ ((rl & 3) << 1)) * 4;
        const size_t row = row0 + (size_t)(wm * RM + rl);
        if (row < rows) {
          const float4 a4 = *reinterpret_cast<const float4*>(Ys + rl * 32 + clSw);
          uint2* dp = reinterpret_cast<uint2*>(dst + row * (size_t)C + colBase + cl);
          const uint2 cur = *dp;
          const float2 f0 = ldP16x2(&cur.x), f1 = ldP16x2(&cur.y);
          const uint32_t o0 = packP162B(f0.x + a4.x, f0.y + a4.y);
          const uint32_t o1 = packP162B(f1.x + a4.z, f1.y + a4.w);
          badE |= packedP162Bad(o0) || packedP162Bad(o1);
          *dp = make_uint2(o0, o1);
        }
      }
      __syncwarp();
    }
  }
  if (__any_sync(~0u, badE) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)tmWout; (void)tmW1; (void)tmW2; (void)sfWout; (void)sfW1; (void)sfW2;
  (void)g16; (void)xIn; (void)dst; (void)lnScale; (void)lnOffset; (void)rows; (void)I; (void)ovf;
#endif
}
#endif

int readyBM96Mask() {
  cudaFuncAttributes p{};
  if (cudaFuncGetAttributes(&p, mx8w12ProbeK) != cudaSuccess || p.maxThreadsPerBlock != 32) {
    (void)cudaGetLastError();
    return 0;
  }
  if (!lf_tu::tmaEncoder()) return 0;
  int dev = 0, maj = 0, min = 0, maxSmem = 0;
  if (cudaGetDevice(&dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&maxSmem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return 0;
  }
  if (maj != 12 || (min != 0 && min != 1) || maxSmem <= 0) return 0;
  int mask = 0;
#if LF_MXFP8_WIDE256_SM12 || LF_MXFP8_WIDE320_1P_SM12
  if (min == 0) {
    auto prep = [](auto k, size_t bytes) {
      cudaFuncAttributes a{};
      int resident = 0;
      if (cudaFuncGetAttributes(&a, k) == cudaSuccess && a.maxThreadsPerBlock >= 384 &&
          cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes) == cudaSuccess &&
          cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, k, 384, bytes) == cudaSuccess)
        return resident > 0;
      (void)cudaGetLastError();
      return false;
    };
#if LF_MXFP8_WIDE256_SM12
#if LF_MXFP8_WIDE_BM96_SM12
    if (prep(mx8WideBM96K<256, false, false>, SMEM_BM96_256)) mask |= BM96_1P_256_BIT;
#endif
#if LF_GOUT_MX8WIDE_SM12
    bool ok256 = prep(mx8WideBM96K<256, true, false>, SMEM_BM96_256);
#if LF_GOUT_MX8WIDE_HEADS_SM12
    ok256 = ok256 && prep(mx8WideBM96K<256, true, true>, SMEM_BM96_256_HEADS);
#endif
    if (ok256) mask |= BM96_GOUT_256_BIT;
#endif
#endif
#if LF_MXFP8_WIDE320_1P_SM12
#if LF_MXFP8_WIDE_BM96_SM12
    if (prep(mx8WideBM96K<320, false, false>, SMEM_BM96_320)) mask |= BM96_1P_320_BIT;
#endif
#if LF_GOUT_MX8WIDE_SM12
    if (prep(mx8WideBM96K<320, true, false>, SMEM_BM96_320)) mask |= BM96_GOUT_320_BIT;
#endif
#endif
  }
#endif
#if LF_MXFP8_WIDE_BM96_384_SM12
  {
    const int targetBin = maj * 10 + min;
    const size_t maxSm = (size_t)maxSmem;
    auto prepHard = [&](auto k, size_t bytes) -> bool {
      if (bytes > maxSm) return false;
      cudaFuncAttributes a{};
      if (cudaFuncGetAttributes(&a, k) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
      }
      if (a.binaryVersion != targetBin || a.ptxVersion < 120 || a.numRegs <= 4 ||
          a.maxThreadsPerBlock < 384 || (size_t)a.sharedSizeBytes + bytes > maxSm) {
        return false;
      }
      {
        static std::mutex mu;
        std::lock_guard<std::mutex> lk(mu);
        if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes) != cudaSuccess) {
          (void)cudaGetLastError();
          return false;
        }
      }
      int resident = 0;
      if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, k, 384, bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
      }
      return resident >= 1;
    };
#if LF_MXFP8_WIDE_BM96_SM12
    if (prepHard(mx8WideBM96_384K<false>, SMEM_BM96_384)) mask |= BM96_1P_384_BIT;
#endif
#if LF_GOUT_MX8WIDE_SM12
    if (prepHard(mx8WideBM96_384K<true>, SMEM_BM96_384_GOUT)) mask |= BM96_GOUT_384_BIT;
#endif
  }
#endif
  return mask;
}

#if LF_MXFP8_WIDE_BM96_SM12
bool launch1PBM96(const float* x, float* dst, const float* lnScale, const float* lnOffset,
                  const uint8_t* w1_8, const uint4* sf1, const uint8_t* w2_8, const uint32_t* sf2,
                  size_t rows, int C, int I, unsigned* ovf, cudaStream_t stream) {
  const bool okC =
#if LF_MXFP8_WIDE256_SM12
      (C == 256) ||
#endif
#if LF_MXFP8_WIDE320_1P_SM12
      (C == 320) ||
#endif
#if LF_MXFP8_WIDE_BM96_384_SM12
      (C == 384) ||
#endif
      false;
  if (!okC || !x || !dst || !lnScale || !lnOffset || !w1_8 || !sf1 || !w2_8 || !sf2) return false;
  if (rows == 0 || I <= 0 || (I % 64) != 0) return false;
  if (rows > SIZE_MAX / ((size_t)C * sizeof(P16))) return false;
  if (rows > (size_t)INT32_MAX * 96u) return false;
  const size_t blocks = (rows + 95u) / 96u;
  if (blocks > (size_t)INT32_MAX) return false;
  if ((((uintptr_t)x | (uintptr_t)dst | (uintptr_t)lnScale | (uintptr_t)lnOffset) & 15u) != 0) return false;
  if (x != dst) {
    const size_t bytes = rows * (size_t)C * sizeof(P16);
    const uintptr_t x0 = reinterpret_cast<uintptr_t>(x), x1 = x0 + bytes;
    const uintptr_t d0 = reinterpret_cast<uintptr_t>(dst), d1 = d0 + bytes;
    if (x1 < x0 || d1 < d0 || (x0 < d1 && d0 < x1)) return false;
  }
  CUtensorMap tmW1{}, tmW2{};
  if (!encode2D_sw64(&tmW1, w1_8, C, 2 * I, 64u, 128u) ||
      !encode2D_sw64(&tmW2, w2_8, I, C, 64u, 128u))
    return false;
  const P16* xp = reinterpret_cast<const P16*>(x);
  P16* dp = reinterpret_cast<P16*>(dst);
#if LF_MXFP8_WIDE256_SM12
  if (C == 256) {
    mx8WideBM96K<256, false, false><<<(unsigned)blocks, 384, SMEM_BM96_256, stream>>>(
        tmW1, tmW1, tmW2, nullptr, sf1, sf2, nullptr, xp, dp, lnScale, lnOffset,
        rows, I, ovf, nullptr, nullptr, nullptr, nullptr);
    return true;
  }
#endif
#if LF_MXFP8_WIDE320_1P_SM12
  if (C == 320) {
    mx8WideBM96K<320, false, false><<<(unsigned)blocks, 384, SMEM_BM96_320, stream>>>(
        tmW1, tmW1, tmW2, nullptr, sf1, sf2, nullptr, xp, dp, lnScale, lnOffset,
        rows, I, ovf, nullptr, nullptr, nullptr, nullptr);
    return true;
  }
#endif
#if LF_MXFP8_WIDE_BM96_384_SM12
  if (C == 384) {
    mx8WideBM96_384K<false><<<(unsigned)blocks, 384, SMEM_BM96_384, stream>>>(
        tmW1, tmW1, tmW2, nullptr, sf1, sf2, nullptr, xp, dp, lnScale, lnOffset,
        rows, I, ovf);
    return true;
  }
#endif
  return false;
}
#endif

#if LF_GOUT_MX8WIDE_SM12
bool launchGoutWide(int C, const CUtensorMap* tmWout, const uint4* sfWout,
                    const uint8_t* w1_8, const uint4* sf1, const uint8_t* w2_8, const uint32_t* sf2,
                    const void* g16, void* pair, const float* lnScale, const float* lnOffset,
                    size_t rows, int I, unsigned* ovf, cudaStream_t stream,
                    const float* hScale, const float* hOffset, const half* hW, float* hOut) {
  const bool okC =
#if LF_MXFP8_WIDE256_SM12
      (C == 256) ||
#endif
#if LF_MXFP8_WIDE320_1P_SM12
      (C == 320) ||
#endif
#if LF_MXFP8_WIDE_BM96_384_SM12
      (C == 384) ||
#endif
      false;
  if (!okC || !tmWout || !sfWout || !w1_8 || !sf1 || !w2_8 || !sf2 || !g16 || !pair || !lnScale || !lnOffset)
    return false;
  if (rows == 0 || I <= 0 || (I % 64) != 0) return false;
  if (rows > SIZE_MAX / ((size_t)C * sizeof(P16))) return false;
  if (rows > (size_t)INT32_MAX * 96u) return false;
  const size_t blocks = (rows + 95u) / 96u;
  if (blocks > (size_t)INT32_MAX) return false;
  if ((((uintptr_t)g16 | (uintptr_t)pair | (uintptr_t)lnScale | (uintptr_t)lnOffset) & 15u) != 0)
    return false;
  const size_t bytes = rows * (size_t)C * sizeof(P16);
  const uintptr_t g0 = reinterpret_cast<uintptr_t>(g16), g1 = g0 + bytes;
  const uintptr_t p0 = reinterpret_cast<uintptr_t>(pair), p1 = p0 + bytes;
  if (g1 < g0 || p1 < p0 || (g0 < p1 && p0 < g1)) return false;

  const bool wantH = (hOut != nullptr);
  if (wantH) {
#if LF_GOUT_MX8WIDE_HEADS_SM12
    if (C != 256 || !hScale || !hOffset || !hW) return false;
    if ((((uintptr_t)hScale | (uintptr_t)hOffset | (uintptr_t)hW) & 15u) != 0) return false;
    if (((uintptr_t)hOut & 3u) != 0) return false;
#else
    return false;
#endif
  }

  CUtensorMap tmW1{}, tmW2{};
  if (!encode2D_sw64(&tmW1, w1_8, C, 2 * I, 64u, 128u) ||
      !encode2D_sw64(&tmW2, w2_8, I, C, 64u, 128u))
    return false;

  const P16* gp = reinterpret_cast<const P16*>(g16);
  P16* pp = reinterpret_cast<P16*>(pair);
#if LF_MXFP8_WIDE256_SM12
  if (C == 256) {
#if LF_GOUT_MX8WIDE_HEADS_SM12
    if (wantH) {
      mx8WideBM96K<256, true, true><<<(unsigned)blocks, 384, SMEM_BM96_256_HEADS, stream>>>(
          *tmWout, tmW1, tmW2, sfWout, sf1, sf2, gp, pp, pp, lnScale, lnOffset,
          rows, I, ovf, hScale, hOffset, hW, hOut);
      return true;
    }
#endif
    mx8WideBM96K<256, true, false><<<(unsigned)blocks, 384, SMEM_BM96_256, stream>>>(
        *tmWout, tmW1, tmW2, sfWout, sf1, sf2, gp, pp, pp, lnScale, lnOffset,
        rows, I, ovf, nullptr, nullptr, nullptr, nullptr);
    return true;
  }
#endif
#if LF_MXFP8_WIDE320_1P_SM12
  if (C == 320) {
    mx8WideBM96K<320, true, false><<<(unsigned)blocks, 384, SMEM_BM96_320, stream>>>(
        *tmWout, tmW1, tmW2, sfWout, sf1, sf2, gp, pp, pp, lnScale, lnOffset,
        rows, I, ovf, nullptr, nullptr, nullptr, nullptr);
    return true;
  }
#endif
#if LF_MXFP8_WIDE_BM96_384_SM12
  if (C == 384) {
    mx8WideBM96_384K<true><<<(unsigned)blocks, 384, SMEM_BM96_384_GOUT, stream>>>(
        *tmWout, tmW1, tmW2, sfWout, sf1, sf2, gp, pp, pp, lnScale, lnOffset,
        rows, I, ovf);
    return true;
  }
#endif
  return false;
}
#endif
#endif

#include "mx8wide12_up8dn4.inc"

}  // namespace mx8w12
#endif
