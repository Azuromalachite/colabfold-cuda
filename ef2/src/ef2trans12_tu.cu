// ef2trans12_tu.cu - Separate TU for Blackwell (sm_120 / sm_121) single-pass zero-scratch C=256 SwiGLU pair transition.
//   - E8_64_8W: BM=64, 8 warps (2 CTA/SM = 16 warps/SM), 45,616 B SMEM, <=128 regs, 0 B spills, 0 B scratch VRAM.
//   - Stock-identical per-tensor E4M3 quantization (448/amax on W1 & W2, unscaled LN->E4M3 & SwiGLU->E4M3, FP32 accum).
//   - Uses 4x-rate QMMA.F32 + SWIZZLE_64B TMA on sm_120/sm_120a/sm_121/sm_121a; empty stub on sm_75..sm_100a.
//   - Zero restrict pointers, zero libcuda, pre-fmaxf !isfinite traps in weight packer, LN prologue, SwiGLU, and epilogue.
#include "ef2trans12.h"
#if LF_EF2_TRANS12
#include <cuda_fp8.h>
#include <cmath>
#include <cstring>

namespace ef2tr12 {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define EF2TR12_DEV 1
static __global__ void __launch_bounds__(32) ef2Tr12ProbeK() {}
#else
#define EF2TR12_DEV 0
static __global__ void ef2Tr12ProbeK() {}
#endif

using B16  = __nv_bfloat16;
using B162 = __nv_bfloat162;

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
__device__ __forceinline__ float siluT(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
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

#if EF2TR12_DEV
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

// ---- Weight Packers (elementwise !isfinite strictly BEFORE fmaxf reduction!) ----
static __global__ void __launch_bounds__(256)
absMaxHalfSafeK(const half* w, size_t n, uint32_t* outBits, unsigned* ovf) {
  bool nf = false;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    nf |= !isfinite(__half2float(w[i]));
  }
  if (__any_sync(~0u, nf)) { if ((threadIdx.x & 31) == 0 && ovf) atomicExch(ovf, 1u); }
  float m = 0.f;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const float fv = __half2float(w[i]);
    if (isfinite(fv)) m = fmaxf(m, fabsf(fv));
  }
  for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
  if ((threadIdx.x & 31) == 0) atomicMax(outBits, __float_as_uint(m));
}

// Pack W1 [256][2*I] half -> E4M3 W1_8 [(I/64)*128][256]
static __global__ void __launch_bounds__(256)
packW1_E8K(const half* W1, uint8_t* W1_8, int I, float sc1) {
  constexpr int C = 256;
  const int nch = I / 64;
  const size_t total = (size_t)nch * 128 * C;
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int k = (int)(idx & 255u);
  const int wRow = (int)(idx >> 8);
  const int j = wRow >> 7;
  const int loc = wRow & 127;
  const int wn = loc >> 6;
  const int isB = (loc >> 5) & 1;
  const int r32 = loc & 31;
  const int srcCol = isB * I + j * 64 + wn * 32 + r32;
  const float raw = __half2float(W1[(size_t)k * (2 * I) + srcCol]);
  W1_8[idx] = isfinite(raw) ? (uint8_t)__nv_cvt_float_to_fp8(raw * sc1, __NV_SATFINITE, __NV_E4M3) : 0x7Fu;
}

// Pack W2 [I][256] half -> E4M3 W2_8 [256][I]
static __global__ void __launch_bounds__(256)
packW2_E8K(const half* W2, uint8_t* W2_8, int I, float sc2) {
  constexpr int C = 256;
  const size_t total = (size_t)C * I;
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int col = (int)(idx / (size_t)I);
  const int k   = (int)(idx - (size_t)col * (size_t)I);
  const float raw = __half2float(W2[(size_t)k * C + col]);
  W2_8[idx] = isfinite(raw) ? (uint8_t)__nv_cvt_float_to_fp8(raw * sc2, __NV_SATFINITE, __NV_E4M3) : 0x7Fu;
}

// ---- Single-Pass Zero-Scratch E8_64_8W Kernel (2 CTA/SM = 16 warps/SM, 45,616 B, <=128 regs, 0 B spills) ----
struct Cfg64_8W {
  static constexpr int C = 256, KC = 4, NST = 3, WM_W = 4, WN_W = 2, NW = 8, NTH = 256;
  static constexpr int RM = 16, MT = 1;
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
ef2Trans1PE8_64_8WK(const __grid_constant__ CUtensorMap tmW1, const __grid_constant__ CUtensorMap tmW2,
                    float invS1, float invS2,
                    B16* pair, const float* lnScale, const float* lnOffset,
                    size_t rows, int I, unsigned* ovf) {
#if EF2TR12_DEV
  using G = Cfg64_8W;
  constexpr int C = G::C, KC = G::KC, NST = G::NST, NW = G::NW, RM = G::RM;
  constexpr int W2_TILE_N = G::W2_TILE_N, W2_NTILES = G::W2_NTILES, W2_WN = G::W2_WN, NT_W2 = G::NT_W2, W_STG = G::W_STG;
  constexpr int TILES_PER_CH = KC + W2_NTILES;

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
    if (sub < KC) {
      tma2(d, &tmW1, fb, sub * 64, j * 128);
    } else {
      const int wt = sub - KC;
      tma2(d, &tmW2, fb, j * 64, wt * W2_TILE_N);
    }
  };

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < NST; ++s) {
      if (s < totalTiles) issueTile(s, s);
    }
  }

  // ---- Prologue: Exact 2-Pass FP32 LayerNorm + !isfinite trap ----
  bool bad = false;
  {
    constexpr int RPW = BM / NW;
    const float4 scA = __ldg(reinterpret_cast<const float4*>(lnScale  + lane * 8));
    const float4 scB = __ldg(reinterpret_cast<const float4*>(lnScale  + lane * 8 + 4));
    const float4 ofA = __ldg(reinterpret_cast<const float4*>(lnOffset + lane * 8));
    const float4 ofB = __ldg(reinterpret_cast<const float4*>(lnOffset + lane * 8 + 4));
    const float sc[8] = { scA.x, scA.y, scA.z, scA.w, scB.x, scB.y, scB.z, scB.w };
    const float of[8] = { ofA.x, ofA.y, ofA.z, ofA.w, ofB.x, ofB.y, ofB.z, ofB.w };

    const int kc = lane >> 3;
    const int sub8 = lane & 7;
    const int ch16 = sub8 >> 1;

#pragma unroll 1
    for (int r = 0; r < RPW; ++r) {
      const int rl = warp * RPW + r;
      const size_t gr = row0 + (size_t)rl;
      const bool liveRow = (gr < rows);
      float v[8];
      float sum = 0.f;
      bool nfIn = false;
      if (liveRow) {
        const uint4 u = reinterpret_cast<const uint4*>(pair + gr * (size_t)C)[lane];
        const uint32_t w[4] = { u.x, u.y, u.z, u.w };
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 f = ldBf16x2(&w[i]);
          v[2 * i] = f.x; v[2 * i + 1] = f.y;
          nfIn |= !(isfinite(f.x) && isfinite(f.y));
          sum += f.x + f.y;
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
          y[i] = fmaf((v[i] - mean) * inv, sc[i], of[i]);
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
    float ha[4][4], hb[4][4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      ha[k][0] = ha[k][1] = ha[k][2] = ha[k][3] = 0.f;
      hb[k][0] = hb[k][1] = hb[k][2] = hb[k][3] = 0.f;
    }

    for (int kc = 0; kc < KC; ++kc) {
      int s; uint32_t ph;
      stepWaitPrefetch(s, ph);
      const uint32_t wT = sW_u + (uint32_t)(s * W_STG);
      const uint32_t xT = sX_u + (uint32_t)(kc * BM * 64);

#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        uint32_t aReg[4], b0[4], b1[4];
        ldsm4(aReg, xT + offA(kk));
        ldsm4(b0, wT + offB(wn * 64 + 0,  kk));
        ldsm4(b1, wT + offB(wn * 64 + 16, kk));
        qmma8f(ha[0], aReg, b0[0], b0[1]);
        qmma8f(ha[1], aReg, b0[2], b0[3]);
        qmma8f(ha[2], aReg, b1[0], b1[1]);
        qmma8f(ha[3], aReg, b1[2], b1[3]);
        ldsm4(b0, wT + offB(wn * 64 + 32, kk));
        ldsm4(b1, wT + offB(wn * 64 + 48, kk));
        qmma8f(hb[0], aReg, b0[0], b0[1]);
        qmma8f(hb[1], aReg, b0[2], b0[3]);
        qmma8f(hb[2], aReg, b1[0], b1[1]);
        qmma8f(hb[3], aReg, b1[2], b1[3]);
      }
      stepRelease(s);
    }

    // SwiGLU + !isfinite + E4M3 store to sH
    {
      const int rl0 = wm * RM + g, rl1 = rl0 + 8;
      const size_t gr0 = row0 + (size_t)rl0, gr1 = row0 + (size_t)rl1;
      bool nfLo = false, nfHi = false;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float v0 = siluT(ha[k][0] * invS1) * (hb[k][0] * invS1);
        const float v1 = siluT(ha[k][1] * invS1) * (hb[k][1] * invS1);
        const float v2 = siluT(ha[k][2] * invS1) * (hb[k][2] * invS1);
        const float v3 = siluT(ha[k][3] * invS1) * (hb[k][3] * invS1);
        ha[k][0] = v0; ha[k][1] = v1; ha[k][2] = v2; ha[k][3] = v3;
        nfLo |= !(isfinite(v0) && isfinite(v1));
        nfHi |= !(isfinite(v2) && isfinite(v3));
      }
      const bool rowBad = ((gr0 < rows) && nfLo) || ((gr1 < rows) && nfHi);
      if (__any_sync(~0u, rowBad)) { if (lane == 0 && ovf) atomicExch(ovf, 1u); }

      auto storeHRow = [&](int rl, int sub) {
        const uint32_t q0 = e4x2(ha[0][sub], ha[0][sub + 1]);
        const uint32_t q1 = e4x2(ha[1][sub], ha[1][sub + 1]);
        const uint32_t q2 = e4x2(ha[2][sub], ha[2][sub + 1]);
        const uint32_t q3 = e4x2(ha[3][sub], ha[3][sub + 1]);
        const uint32_t p01 = __shfl_xor_sync(~0u, (t & 1) ? q0 : q1, 1);
        const uint32_t p23 = __shfl_xor_sync(~0u, (t & 1) ? q2 : q3, 1);
        const uint32_t w0 = (t & 1) ? (p01 | (q1 << 16)) : (q0 | (p01 << 16));
        const uint32_t w1 = (t & 1) ? (p23 | (q3 << 16)) : (q2 | (p23 << 16));
        const int sw0 = ((wn * 2)     ^ ((rl >> 1) & 3)) << 4;
        const int sw1 = ((wn * 2 + 1) ^ ((rl >> 1) & 3)) << 4;
        *reinterpret_cast<uint32_t*>(sg + G::OFF_SH + rl * 64 + sw0 + colOff0) = w0;
        *reinterpret_cast<uint32_t*>(sg + G::OFF_SH + rl * 64 + sw1 + colOff0) = w1;
      };
      storeHRow(rl0, 0);
      storeHRow(rl1, 2);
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

  // ---- Epilogue: XOR-swizzled SMEM staging + BF16 residual RMW + !isfinite ----
  __syncthreads();
  float* Ys = reinterpret_cast<float*>(sg) + warp * 16 * 32;
  constexpr int W2_N8 = W2_WN / 8;
  constexpr int W2_Q32 = W2_WN / 32;

#pragma unroll
  for (int wt = 0; wt < W2_NTILES; ++wt) {
#pragma unroll
    for (int q = 0; q < W2_Q32; ++q) {
      const int ntBase = wt * W2_N8 + q * 4;
      const int colBase = wt * W2_TILE_N + wn * W2_WN + q * 32;
#pragma unroll
      for (int e8 = 0; e8 < 4; ++e8) {
        const int c = (e8 * 8 + 2 * t) ^ ((g & 3) << 3);
        *reinterpret_cast<float2*>(Ys + g * 32 + c)       = make_float2(acc[ntBase + e8][0] * invS2, acc[ntBase + e8][1] * invS2);
        *reinterpret_cast<float2*>(Ys + (g + 8) * 32 + c) = make_float2(acc[ntBase + e8][2] * invS2, acc[ntBase + e8][3] * invS2);
      }
      __syncwarp();
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int rl = i * 4 + (lane >> 3), cl = (lane & 7) * 4;
        const int clSw = ((lane & 7) ^ ((rl & 3) << 1)) * 4;
        const size_t row = row0 + (size_t)(wm * RM + rl);
        if (row < rows) {
          const float4 a4 = *reinterpret_cast<const float4*>(Ys + rl * 32 + clSw);
          uint2* dp = reinterpret_cast<uint2*>(pair + row * (size_t)C + colBase + cl);
          const uint2 cur = *dp;
          const float2 f0 = ldBf16x2(&cur.x);
          const float2 f1 = ldBf16x2(&cur.y);
          const float v0 = f0.x + a4.x, v1 = f0.y + a4.y, v2 = f1.x + a4.z, v3 = f1.y + a4.w;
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
  (void)tmW1; (void)tmW2; (void)invS1; (void)invS2;
  (void)pair; (void)lnScale; (void)lnOffset; (void)rows; (void)I; (void)ovf;
#endif
}

// ---- Host Entry Points ----
bool ready() {
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, ef2Tr12ProbeK) != cudaSuccess) { cudaGetLastError(); return false; }
  if (a.maxThreadsPerBlock != 32 || !resolveTmaEncoder()) return false;
  if (cudaFuncSetAttribute(ef2Trans1PE8_64_8WK, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  return true;
}

bool packWeights(const half* dW1, const half* dW2, int I,
                 uint8_t* w1Dst, uint8_t* w2Dst,
                 PackedW& out, unsigned* dOvf, cudaStream_t packStream,
                 uint32_t* dTmp3) {
  if (!dW1 || !dW2 || !w1Dst || !w2Dst || I < 64 || (I & 63) != 0) return false;
  if ((((uintptr_t)w1Dst | (uintptr_t)w2Dst) & 15) != 0) return false;
  const int nch = I / 64;
  uint32_t* tmp = dTmp3;
  bool ownedTmp = false;
  if (!tmp) {
    if (cudaMalloc(&tmp, 3 * sizeof(uint32_t)) != cudaSuccess) { cudaGetLastError(); return false; }
    ownedTmp = true;
  }
  if (cudaMemsetAsync(tmp, 0, 3 * sizeof(uint32_t), packStream) != cudaSuccess) {
    cudaGetLastError();
    if (ownedTmp) cudaFree(tmp);
    return false;
  }
  absMaxHalfSafeK<<<256, 256, 0, packStream>>>(dW1, (size_t)C_WIDTH * 2 * I, tmp, tmp + 2);
  absMaxHalfSafeK<<<256, 256, 0, packStream>>>(dW2, (size_t)I * C_WIDTH, tmp + 1, tmp + 2);
  uint32_t hTmp[3] = {};
  const bool copyOk =
      (cudaMemcpyAsync(hTmp, tmp, 3 * sizeof(uint32_t), cudaMemcpyDeviceToHost, packStream) == cudaSuccess) &&
      (cudaStreamSynchronize(packStream) == cudaSuccess);
  if (ownedTmp) cudaFree(tmp);
  if (!copyOk) {
    cudaGetLastError();
    return false;
  }
  if (hTmp[2] != 0) {
    if (dOvf) {
      const unsigned one = 1u;
      (void)cudaMemcpyAsync(dOvf, &one, 4, cudaMemcpyHostToDevice, packStream);
      (void)cudaStreamSynchronize(packStream);
    }
    return false;
  }
  float m1 = 0.f, m2 = 0.f;
  memcpy(&m1, &hTmp[0], 4);
  memcpy(&m2, &hTmp[1], 4);
  if (!std::isfinite(m1) || !std::isfinite(m2)) return false;
  const float sc1 = m1 > 0.f ? 448.f / m1 : 1.f;
  const float sc2 = m2 > 0.f ? 448.f / m2 : 1.f;
  packW1_E8K<<<(unsigned)(((size_t)nch * 128 * C_WIDTH + 255) / 256), 256, 0, packStream>>>(dW1, w1Dst, I, sc1);
  packW2_E8K<<<(unsigned)(((size_t)C_WIDTH * I + 255) / 256), 256, 0, packStream>>>(dW2, w2Dst, I, sc2);
  if (cudaStreamSynchronize(packStream) != cudaSuccess) { cudaGetLastError(); return false; }

  PackedW pw{};
  pw.w1 = w1Dst;
  pw.w2 = w2Dst;
  pw.invS1 = 1.f / sc1;
  pw.invS2 = 1.f / sc2;
  pw.I = I;
  if (!encodeTma2d64B(&pw.tmW1, pw.w1, C_WIDTH, (uint64_t)nch * 128, 64, 128) ||
      !encodeTma2d64B(&pw.tmW2, pw.w2, (uint64_t)I, C_WIDTH, 64, 128)) {
    return false;
  }
  out = pw;
  return true;
}

void launch(const PackedW& pw, __nv_bfloat16* pair,
            const float* lnScale, const float* lnOffset,
            size_t rows, unsigned* dOvf, cudaStream_t stream) {
  if (!pair || !lnScale || !lnOffset || rows == 0 || pw.I < 64 || (pw.I & 63) != 0) return;
  const unsigned grid = (unsigned)((rows + BM - 1) / BM);
  ef2Trans1PE8_64_8WK<<<grid, 256, SMEM, stream>>>(
      pw.tmW1, pw.tmW2, pw.invS1, pw.invS2, pair, lnScale, lnOffset, rows, pw.I, dOvf);
}

}  // namespace ef2tr12
#endif
