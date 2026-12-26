// af2msatr12_tu.cu - Separate TU for Blackwell (sm_120 / sm_121) single-pass TMA C=256 ReLU+bias MSA transition (cf-af2).
//   - TMA_64_8W: BM=64, 8 warps (2 CTA/SM = 16 warps/SM), 45,616 B SMEM, <=128 regs, 0 B spills, 0 B extra VRAM.
//   - Stock-identical E4M3 quantization (XN_SCALE=16, MID_SCALE=8, bit-exact to f8m::transition8K).
//   - Native on sm_120/sm_120a/sm_121/sm_121a; empty stub on sm_75..sm_100a.
//   - Zero pointer aliasing hints, zero libcuda, pre-ReLU / pre-fmaxf !isfinite traps in LN, ReLU, and epilogue.
#include "af2msatr12.h"
#if LF_AF2_MSATR12
#include <cmath>
#include <cstring>

namespace af2tr12 {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define AF2TR12_DEV 1
static __global__ void __launch_bounds__(32) af2Tr12ProbeK() {}
#else
#define AF2TR12_DEV 0
static __global__ void af2Tr12ProbeK() {}
#endif

using B16  = __nv_bfloat16;
using B162 = __nv_bfloat162;
using F8   = __nv_fp8_e4m3;

#if AF2TR12_DEV
constexpr float XN_SCALE = 16.f;
constexpr float MID_SCALE = 8.f;
#endif

using TmaEncodeFn = CUresult (*)(
    CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
    const cuuint64_t*, const cuuint64_t*, const cuuint32_t*, const cuuint32_t*,
    CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

static TmaEncodeFn resolveTmaEncoder() {
  static const TmaEncodeFn fn = []() -> TmaEncodeFn {
    void* sym = nullptr;
#if CUDART_VERSION >= 12050
    cudaDriverEntryPointQueryResult st{};
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &sym, 12000, cudaEnableDefault, &st) == cudaSuccess &&
        st == cudaDriverEntryPointSuccess && sym) {
      return reinterpret_cast<TmaEncodeFn>(sym);
    }
    cudaGetLastError();
#elif CUDART_VERSION >= 12000
    cudaDriverEntryPointQueryResult st{};
    if (cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &sym, cudaEnableDefault, &st) == cudaSuccess &&
        st == cudaDriverEntryPointSuccess && sym) {
      return reinterpret_cast<TmaEncodeFn>(sym);
    }
    cudaGetLastError();
#endif
    return nullptr;
  }();
  return fn;
}

static bool encodeTma2d64B(CUtensorMap* out, const uint8_t* ptr, uint64_t dim0, uint64_t dim1, uint32_t box0, uint32_t box1) {
  TmaEncodeFn fn = resolveTmaEncoder();
  if (!fn || !out || !ptr || ((uintptr_t)ptr & 15) != 0) return false;
  const cuuint64_t gDim[2] = { dim0, dim1 };
  const cuuint64_t gStr[1] = { dim0 };
  const cuuint32_t bDim[2] = { box0, box1 };
  const cuuint32_t eStr[2] = { 1u, 1u };
  return fn(out, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2u, const_cast<uint8_t*>(ptr),
            gDim, gStr, bDim, eStr,
            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

__device__ __forceinline__ float2 ldBf16x2(const void* p) {
  return __bfloat1622float2(*reinterpret_cast<const B162*>(p));
}
__device__ __forceinline__ uint32_t e4x2(float a, float b) {
  return (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ uint32_t e4x4(float a, float b, float c, float d) {
  const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return lo | (hi << 16);
}

#if AF2TR12_DEV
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
__device__ __forceinline__ void qmma8f(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif

struct Cfg64_8W {
  static constexpr int C = 256, KC = 4, NST = 3, WM_W = 4, WN_W = 2, NW = 8, NTH = 256;
  static constexpr int RM = 16;
  static constexpr int W2_TILE_N = 128, W2_NTILES = 2, W2_WN = 64, NT_W2 = 16, W_STG = 128 * 64;
  static constexpr size_t OFF_W   = 0;
  static constexpr size_t OFF_SX  = (size_t)NST * W_STG;
  static constexpr size_t OFF_SH  = OFF_SX + (size_t)KC * BM * 64;
  static constexpr size_t OFF_BAR = (OFF_SH + (size_t)BM * 64 + 15u) & ~size_t(15);
  static constexpr size_t BODY    = OFF_BAR + (size_t)2 * NST * 8;
  static constexpr size_t SMEM_CHK = BODY + 512;
  static_assert((OFF_W & 511) == 0 && (W_STG & 511) == 0, "SWIZZLE_64B 512B align");
  static_assert(SMEM_CHK == SMEM && SMEM <= 49152, "2 CTA/SM SMEM budget");
  static_assert((size_t)NW * 16 * 32 * 4 <= OFF_BAR, "epilogue staging fits");
};

static __global__ void __launch_bounds__(256, 2)
af2MsaTr1P_64_8WK(const __grid_constant__ CUtensorMap tmW1, const __grid_constant__ CUtensorMap tmW2,
                  const F8* xn8, B16* x,
                  const float* lnScale, const float* lnOffset,
                  const float* b1, const float* b2,
                  float s1, float s2,
                  size_t rows, int I, unsigned* ovf) {
#if AF2TR12_DEV
  using G = Cfg64_8W;
  constexpr int C = G::C, NST = G::NST, NW = G::NW, RM = G::RM;
  constexpr int W2_TILE_N = G::W2_TILE_N, W2_NTILES = G::W2_NTILES, W2_WN = G::W2_WN, NT_W2 = G::NT_W2, W_STG = G::W_STG;
  constexpr int TILES_PER_CH = 2 + W2_NTILES;

  extern __shared__ __align__(1024) uint8_t smraw[];
  const uint32_t s0 = su(smraw);
  const uint32_t pad = (512u - (s0 & 511u)) & 511u;
  const uint32_t sbase = s0 + pad;
  uint8_t* sg = smraw + pad;

  const uint32_t sW_u = sbase + (uint32_t)G::OFF_W;
  const uint32_t sX_u = sbase + (uint32_t)G::OFF_SX;
  const uint32_t sH_u = sbase + (uint32_t)G::OFF_SH;
  const uint32_t bars = sbase + (uint32_t)G::OFF_BAR;

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;
  const size_t row0 = (size_t)blockIdx.x * BM;
  const int nch = I / 64;
  const int totalTiles = nch * TILES_PER_CH;

  if (tid == 0) {
#pragma unroll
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
    mb_expect(fb, (uint32_t)W_STG);
    if (sub < 2) {
      const int kc0 = sub * 2;
      tma2(d,        &tmW1, fb, kc0 * 64,       j * 64);
      tma2(d + 4096, &tmW1, fb, (kc0 + 1) * 64, j * 64);
    } else {
      const int wt = sub - 2;
      tma2(d, &tmW2, fb, j * 64, wt * W2_TILE_N);
    }
  };

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < NST; ++s) {
      if (s < totalTiles) issueTile(s, s);
    }
  }

  // ---- Prologue: Direct emittedF8 load OR fused 2-pass FP32 LN + !isfinite trap ----
  {
    constexpr int RPW = BM / NW;
    const int kc = lane >> 3;
    const int sub8 = lane & 7;
    const int ch16 = sub8 >> 1;
    if (xn8) {
#pragma unroll 1
      for (int r = 0; r < RPW; ++r) {
        const int rl = warp * RPW + r;
        const size_t gr = row0 + (size_t)rl;
        const uint2 u = (gr < rows) ? *reinterpret_cast<const uint2*>(xn8 + gr * (size_t)C + lane * 8) : make_uint2(0u, 0u);
        const int sw = ((ch16 ^ ((rl >> 1) & 3)) << 4) + ((sub8 & 1) << 3);
        *reinterpret_cast<uint2*>(sg + G::OFF_SX + (size_t)kc * BM * 64 + rl * 64 + sw) = u;
      }
    } else {
      const float4 scA = __ldg(reinterpret_cast<const float4*>(lnScale  + lane * 8));
      const float4 scB = __ldg(reinterpret_cast<const float4*>(lnScale  + lane * 8 + 4));
      const float4 ofA = __ldg(reinterpret_cast<const float4*>(lnOffset + lane * 8));
      const float4 ofB = __ldg(reinterpret_cast<const float4*>(lnOffset + lane * 8 + 4));
      const float sc[8] = { scA.x, scA.y, scA.z, scA.w, scB.x, scB.y, scB.z, scB.w };
      const float of[8] = { ofA.x, ofA.y, ofA.z, ofA.w, ofB.x, ofB.y, ofB.z, ofB.w };
#pragma unroll 1
      for (int r = 0; r < RPW; ++r) {
        const int rl = warp * RPW + r;
        const size_t gr = row0 + (size_t)rl;
        const bool liveRow = (gr < rows);
        float v[8];
        float sum = 0.f;
        bool nfIn = false;
        if (liveRow) {
          const uint4 u = reinterpret_cast<const uint4*>(x + gr * (size_t)C)[lane];
          const uint32_t w[4] = { u.x, u.y, u.z, u.w };
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float2 f = ldBf16x2(&w[i]);
            v[2 * i] = f.x; v[2 * i + 1] = f.y;
            nfIn |= !(isfinite(f.x) && isfinite(f.y));
            sum += f.x; sum += f.y;                 // (one at a time, as fp8msa.cuh sums them: pairs first can move the mean's last digit)
          }
        } else {
#pragma unroll
          for (int i = 0; i < 8; ++i) v[i] = 0.f;
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
        const float mean = sum * (1.f / 256.f);
        float qd = 0.f;
        if (liveRow) {
#pragma unroll
          for (int i = 0; i < 8; ++i) { const float d = v[i] - mean; qd = fmaf(d, d, qd); }
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) qd += __shfl_xor_sync(~0u, qd, o);
        const bool badStat = liveRow && (nfIn || !isfinite(mean) || !isfinite(qd));
        const float inv = rsqrtf(qd * (1.f / 256.f) + 1e-5f);
        float y[8];
        bool nfY = badStat;
        if (liveRow) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            y[i] = fmaf((v[i] - mean) * inv, sc[i], of[i]) * XN_SCALE;
            nfY |= !isfinite(y[i]);
          }
        } else {
#pragma unroll
          for (int i = 0; i < 8; ++i) y[i] = 0.f;
        }
        if (__any_sync(~0u, nfY)) { if (lane == 0 && ovf) atomicExch(ovf, 1u); }
        const uint32_t qlo = liveRow ? e4x4(y[0], y[1], y[2], y[3]) : 0u;
        const uint32_t qhi = liveRow ? e4x4(y[4], y[5], y[6], y[7]) : 0u;
        const int sw = ((ch16 ^ ((rl >> 1) & 3)) << 4) + ((sub8 & 1) << 3);
        *reinterpret_cast<uint2*>(sg + G::OFF_SX + (size_t)kc * BM * 64 + rl * 64 + sw) = make_uint2(qlo, qhi);
      }
    }
  }
  __syncthreads();

  float acc[NT_W2][4];
#pragma unroll
  for (int nt = 0; nt < NT_W2; ++nt)
    acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;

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
    float ha[4][4];
#pragma unroll
    for (int k = 0; k < 4; ++k)
      ha[k][0] = ha[k][1] = ha[k][2] = ha[k][3] = 0.f;

    // 1) W1 GEMM: 2 paired stages covering kc = {0,1} and {2,3}
    for (int pSt = 0; pSt < 2; ++pSt) {
      int s; uint32_t ph;
      stepWaitPrefetch(s, ph);
      const uint32_t wT0 = sW_u + (uint32_t)(s * W_STG);
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int kc = pSt * 2 + sub;
        const uint32_t wT = wT0 + (uint32_t)(sub * 4096);
        const uint32_t xT = sX_u + (uint32_t)(kc * BM * 64);
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          uint32_t aReg[4], b0[4], b1[4];
          ldsm4(aReg, xT + offA(kk));
          ldsm4(b0, wT + offB(wn * 32 + 0,  kk));
          ldsm4(b1, wT + offB(wn * 32 + 16, kk));
          qmma8f(ha[0], aReg, b0[0], b0[1]);
          qmma8f(ha[1], aReg, b0[2], b0[3]);
          qmma8f(ha[2], aReg, b1[0], b1[1]);
          qmma8f(ha[3], aReg, b1[2], b1[3]);
        }
      }
      stepRelease(s);
    }

    // 2) Bias + pre-ReLU !isfinite trap + ReLU + MID_SCALE -> E4M3 -> sH
    float b1v[4][2];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int c = j * 64 + wn * 32 + k * 8 + 2 * t;
      const float2 bf = __ldg(reinterpret_cast<const float2*>(b1 + c));
      b1v[k][0] = bf.x; b1v[k][1] = bf.y;
    }

    {
      const int rl0 = wm * RM + g, rl1 = rl0 + 8;
      const size_t gr0 = row0 + (size_t)rl0, gr1 = row0 + (size_t)rl1;
      bool nfLo = false, nfHi = false;
      float rLo[4][2], rHi[4][2];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float u0 = fmaf(ha[k][0], s1, b1v[k][0]);
        const float u1 = fmaf(ha[k][1], s1, b1v[k][1]);
        const float u2 = fmaf(ha[k][2], s1, b1v[k][0]);
        const float u3 = fmaf(ha[k][3], s1, b1v[k][1]);
        nfLo |= !(isfinite(u0) && isfinite(u1));
        nfHi |= !(isfinite(u2) && isfinite(u3));
        rLo[k][0] = u0; rLo[k][1] = u1; rHi[k][0] = u2; rHi[k][1] = u3;
      }
      const bool rowBad = ((gr0 < rows) && nfLo) || ((gr1 < rows) && nfHi);
      if (__any_sync(~0u, rowBad)) { if (lane == 0 && ovf) atomicExch(ovf, 1u); }

      auto storeHRow = [&](int rl, float (&rv)[4][2]) {
        const uint32_t q0 = e4x2(fmaxf(rv[0][0], 0.f) * MID_SCALE, fmaxf(rv[0][1], 0.f) * MID_SCALE);
        const uint32_t q1 = e4x2(fmaxf(rv[1][0], 0.f) * MID_SCALE, fmaxf(rv[1][1], 0.f) * MID_SCALE);
        const uint32_t q2 = e4x2(fmaxf(rv[2][0], 0.f) * MID_SCALE, fmaxf(rv[2][1], 0.f) * MID_SCALE);
        const uint32_t q3 = e4x2(fmaxf(rv[3][0], 0.f) * MID_SCALE, fmaxf(rv[3][1], 0.f) * MID_SCALE);
        const uint32_t p01 = __shfl_xor_sync(~0u, (t & 1) ? q0 : q1, 1);
        const uint32_t p23 = __shfl_xor_sync(~0u, (t & 1) ? q2 : q3, 1);
        const uint32_t w0 = (t & 1) ? (p01 | (q1 << 16)) : (q0 | (p01 << 16));
        const uint32_t w1 = (t & 1) ? (p23 | (q3 << 16)) : (q2 | (p23 << 16));
        const int sw0 = ((wn * 2)     ^ ((rl >> 1) & 3)) << 4;
        const int sw1 = ((wn * 2 + 1) ^ ((rl >> 1) & 3)) << 4;
        *reinterpret_cast<uint32_t*>(sg + G::OFF_SH + rl * 64 + sw0 + colOff0) = w0;
        *reinterpret_cast<uint32_t*>(sg + G::OFF_SH + rl * 64 + sw1 + colOff0) = w1;
      };
      storeHRow(rl0, rLo);
      storeHRow(rl1, rHi);
    }

    auto pairBar = [&]() {
      // PTX ISA §9.7.15.1: sub-CTA named barrier MUST use non-.aligned barrier.cta.sync with constant IDs (5 barriers -> 2 CTA/SM).
      if (wm == 0)      asm volatile("barrier.cta.sync 1, 64;\n" ::: "memory");
      else if (wm == 1) asm volatile("barrier.cta.sync 2, 64;\n" ::: "memory");
      else if (wm == 2) asm volatile("barrier.cta.sync 3, 64;\n" ::: "memory");
      else              asm volatile("barrier.cta.sync 4, 64;\n" ::: "memory");
    };
    pairBar();

    uint32_t hReg[2][4];
    ldsm4(hReg[0], sH_u + offA(0));
    ldsm4(hReg[1], sH_u + offA(1));
    pairBar();

    // 3) W2 GEMM: 2 TMA stages (128x64 each)
    constexpr int W2_N8 = W2_WN / 8;
    constexpr int W2_NP = W2_WN / 16;
    for (int wt = 0; wt < W2_NTILES; ++wt) {
      int s; uint32_t ph;
      stepWaitPrefetch(s, ph);
      const uint32_t wT = sW_u + (uint32_t)(s * W_STG);
#pragma unroll
      for (int p = 0; p < W2_NP; ++p) {
        const int nt0 = wt * W2_N8 + 2 * p;
        uint32_t b0[4];
        ldsm4(b0, wT + offB(wn * W2_WN + p * 16, 0));
        qmma8f(acc[nt0],     hReg[0], b0[0], b0[1]);
        qmma8f(acc[nt0 + 1], hReg[0], b0[2], b0[3]);
        ldsm4(b0, wT + offB(wn * W2_WN + p * 16, 1));
        qmma8f(acc[nt0],     hReg[1], b0[0], b0[1]);
        qmma8f(acc[nt0 + 1], hReg[1], b0[2], b0[3]);
      }
      stepRelease(s);
    }
  }

  // ---- Epilogue: XOR-swizzled SMEM staging + b2 + BF16 residual RMW + !isfinite ----
  __syncthreads();
  float* Ys = reinterpret_cast<float*>(sg) + warp * 16 * 32;
  constexpr int W2_N8 = W2_WN / 8;
  constexpr int W2_Q32 = W2_WN / 32;
  bool bad = false;

#pragma unroll
  for (int wt = 0; wt < W2_NTILES; ++wt) {
#pragma unroll
    for (int q = 0; q < W2_Q32; ++q) {
      const int ntBase = wt * W2_N8 + q * 4;
      const int colBase = wt * W2_TILE_N + wn * W2_WN + q * 32;
      const float4 b2_4 = __ldg(reinterpret_cast<const float4*>(b2 + colBase + (lane & 7) * 4));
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
          uint2* dp = reinterpret_cast<uint2*>(x + row * (size_t)C + colBase + cl);
          const uint2 cur = *dp;
          const float2 f0 = ldBf16x2(&cur.x);
          const float2 f1 = ldBf16x2(&cur.y);
          const float v0 = f0.x + fmaf(a4.x, s2, b2_4.x), v1 = f0.y + fmaf(a4.y, s2, b2_4.y);
          const float v2 = f1.x + fmaf(a4.z, s2, b2_4.z), v3 = f1.y + fmaf(a4.w, s2, b2_4.w);
          bad |= !(isfinite(v0) && isfinite(v1) && isfinite(v2) && isfinite(v3));
          const B162 o0 = __floats2bfloat162_rn(v0, v1);
          const B162 o1 = __floats2bfloat162_rn(v2, v3);
          uint2 out2;
          memcpy(&out2.x, &o0, 4); memcpy(&out2.y, &o1, 4);
          *dp = out2;
          bad |= (((((out2.x & 0x7f807f80u) + 0x00800080u) | ((out2.y & 0x7f807f80u) + 0x00800080u)) & 0x80008000u) != 0);
        }
      }
      __syncwarp();
    }
  }
  if (__any_sync(~0u, bad)) { if (lane == 0 && ovf) atomicExch(ovf, 1u); }
#else
  (void)tmW1; (void)tmW2; (void)xn8; (void)x; (void)lnScale; (void)lnOffset;
  (void)b1; (void)b2; (void)s1; (void)s2; (void)rows; (void)I; (void)ovf;
#endif
}

bool ready() {
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, af2Tr12ProbeK) != cudaSuccess) { cudaGetLastError(); return false; }
  if (a.maxThreadsPerBlock != 32 || !resolveTmaEncoder()) return false;
  if (cudaFuncSetAttribute(af2MsaTr1P_64_8WK, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  return true;
}

bool encodeMaps(const uint8_t* w1, const uint8_t* w2, int I, Maps& out) {
  if (!w1 || !w2 || I < 64 || (I & 63) != 0) return false;
  if ((((uintptr_t)w1 | (uintptr_t)w2) & 15) != 0) return false;
  Maps m{};
  if (!encodeTma2d64B(&m.tmW1, w1, C_WIDTH, (uint64_t)I, 64, 64) ||
      !encodeTma2d64B(&m.tmW2, w2, (uint64_t)I, C_WIDTH, 64, 128)) {
    return false;
  }
  m.I = I;
  out = m;
  return true;
}

void launch(const Maps& m, const __nv_fp8_e4m3* xn8, __nv_bfloat16* x,
            const float* lnScale, const float* lnOffset,
            const float* b1, const float* b2,
            float s1, float s2, size_t rows, unsigned* ovf, cudaStream_t stream) {
  if (!x || !b1 || !b2 || rows == 0 || m.I < 64 || (m.I & 63) != 0) return;
  if (!xn8 && (!lnScale || !lnOffset)) return;
  const unsigned grid = (unsigned)((rows + BM - 1) / BM);
  af2MsaTr1P_64_8WK<<<grid, 256, SMEM, stream>>>(
      m.tmW1, m.tmW2, xn8, x, lnScale, lnOffset, b1, b2, s1, s2, rows, m.I, ovf);
}

}  // namespace af2tr12
#endif
