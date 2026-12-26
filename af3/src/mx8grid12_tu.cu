// mx8grid12_tu.cu - GeForce/Spark Blackwell (sm_120a / sm_121a) L2-chunked 2-pass MXFP8 wide gridIn + trOutChunk gridOut
// (C, Wd in {256, 320, 384, 448, 512}). Guarded strictly by #if defined(__CUDA_ARCH_FEAT_SM120_ALL) ||
// defined(__CUDA_ARCH_FEAT_SM121_ALL) so multi-arch builds (sm_75..121a) compile clean with zero warnings and zero spills.
#include "mx8grid12.h"
#if LF_MXFP8_GRID_SM12
#include <algorithm>
#include <cmath>
#include <cstring>
#include "pair16.h"
#include "tu_common.cuh"

namespace mx8g12 {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
#define MX8G12_DEV 1
static __global__ void __launch_bounds__(32) mx8g12ProbeK() {}
#else
#define MX8G12_DEV 0
static __global__ void mx8g12ProbeK() {}
#endif

static_assert((A_BYTES & 511u) == 0 && (B_BYTES & 511u) == 0 && (STG_BYTES & 511u) == 0, "SWIZZLE_64B 512B alignment law");
static_assert(SMEM <= 50176u, "2-CTA/SM sm_120 SMEM budget");
static_assert((size_t)4 * 16 * 72 * 2 <= (size_t)3 * STG_BYTES, "gridIn half epilogue SMEM overlay fits");
static_assert((size_t)4 * 16 * 68 * 4 <= (size_t)3 * STG_BYTES, "gridOut fp32 epilogue SMEM overlay fits");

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

// One-time weight packer: row-major half W[K, N] -> w8[NT*128, K] + sfW[NT, K/64, 128] uint16.
// KITE law: elementwise !isfinite checked across all 32 inputs independent of fmaxf. Zero stack/spills.
static __global__ void __launch_bounds__(256)
packRowMajorMx8K(const half* __restrict__ W, uint8_t* __restrict__ w8, uint16_t* __restrict__ sfW,
                 int K, int N, unsigned* __restrict__ ovf) {
#if MX8G12_DEV
  const int NT = (N + 127) >> 7;
  const int NK64 = K >> 6;
  const int nRows = NT * 128;
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= nRows * NK64) return;
  const int rowTot = idx % nRows, kb = idx / nRows;
  const int t = rowTot >> 7, cl = rowTot & 127;
  uint8_t* dst = w8 + (size_t)rowTot * (size_t)K + kb * 64;
  const size_t sfIdx = ((size_t)t * NK64 + kb) * 128 + cl;

  if (rowTot >= N) {
    for (int k = 0; k < 64; ++k) dst[k] = 0;
    sfW[sfIdx] = 0x7F7Fu;
    return;
  }
  uint16_t sfPair = 0;
  for (int sub = 0; sub < 2; ++sub) {
    const int k0 = kb * 64 + sub * 32;
    bool bad = false;
    float am = 0.f;
    for (int i = 0; i < 32; ++i) {
      const float v = __half2float(W[(size_t)(k0 + i) * (size_t)N + rowTot]);
      bad |= !isfinite(v);
      am = fmaxf(am, fabsf(v));
    }
    if (bad) {
      if (ovf) atomicExch(ovf, 1u);
      for (int i = 0; i < 32; ++i) {
        const float v = __half2float(W[(size_t)(k0 + i) * (size_t)N + rowTot]);
        dst[sub * 32 + i] = !isfinite(v) ? uint8_t(0x7Fu) : uint8_t(0);
      }
      sfPair |= (uint16_t)(0xFFu << (8 * sub));
    } else {
      const uint32_t code = ue8m0Of(am);
      const float inv = ue8m0Inv(code);
      for (int i = 0; i < 32; ++i) {
        const float v = __half2float(W[(size_t)(k0 + i) * (size_t)N + rowTot]);
        dst[sub * 32 + i] = (uint8_t)__nv_cvt_float_to_fp8(v * inv, __NV_SATFINITE, __NV_E4M3);
      }
      sfPair |= (uint16_t)(code << (8 * sub));
    }
  }
  sfW[sfIdx] = sfPair;
#else
  (void)W; (void)w8; (void)sfW; (void)K; (void)N; (void)ovf;
#endif
}

// Pass 1A: Contiguous 16-bit (half or P16) [prs, K] -> L2-hot MXFP8 x8[cntPad, K] + sfX[K/64, cntPad].
// Hoists all NK64 streaming loads BEFORE shuffle/quantize loop for full 8x MLP.
template <int K, class T16>
static __global__ void __launch_bounds__(256, 4)
quant16RowsMx8K(const T16* __restrict__ src, uint8_t* __restrict__ x8, uint16_t* __restrict__ sfX,
                size_t qBase, int cnt, int cntPad, unsigned* __restrict__ ovf) {
#if MX8G12_DEV
  constexpr int NK64 = K / 64;
  const int loc = (int)(blockIdx.x * 8 + (threadIdx.x >> 5));
  const int lane = (int)(threadIdx.x & 31);
  if (loc >= cntPad) return;
  if (loc >= cnt) {
    if (lane == 0) {
#pragma unroll
      for (int kb = 0; kb < NK64; ++kb) sfX[(size_t)kb * cntPad + loc] = 0x7F7Fu;
    }
    return;
  }
  const uint32_t* xp = reinterpret_cast<const uint32_t*>(src + (qBase + (size_t)loc) * (size_t)K);
  uint32_t raw[NK64];
#pragma unroll
  for (int kb = 0; kb < NK64; ++kb) raw[kb] = ldCsU32(xp + kb * 32 + lane);

  uint8_t* dstRow = x8 + (size_t)loc * (size_t)K;
  bool badWarp = false;
#pragma unroll
  for (int kb = 0; kb < NK64; ++kb) {
    float2 f;
    if constexpr (std::is_same_v<T16, half>) {
      f = __half22float2(*reinterpret_cast<const __half2*>(&raw[kb]));
    } else {
      f = p2f(*reinterpret_cast<const P162*>(&raw[kb]));
    }
    // KITE LAW: elementwise !isfinite strictly BEFORE fmaxf
    badWarp |= !(isfinite(f.x) && isfinite(f.y));
    float m = fmaxf(fabsf(f.x), fabsf(f.y));
    m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
    m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
    m = fmaxf(m, __shfl_xor_sync(~0u, m, 4));
    m = fmaxf(m, __shfl_xor_sync(~0u, m, 8));
    const uint32_t code = ue8m0Of(m);
    const float invS = ue8m0Inv(code);
    const uint32_t q16 = e4x2(f.x * invS, f.y * invS);
    const uint32_t peer = __shfl_xor_sync(~0u, q16, 1);
    if ((lane & 1) == 0) *reinterpret_cast<uint32_t*>(dstRow + kb * 64 + lane * 2) = q16 | (peer << 16);
    const uint32_t c0 = __shfl_sync(~0u, code, 0), c1 = __shfl_sync(~0u, code, 16);
    if (lane == 0) sfX[(size_t)kb * cntPad + loc] = (uint16_t)(c0 | (c1 << 8));
  }
  if (__any_sync(~0u, badWarp) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)src; (void)x8; (void)sfX; (void)qBase; (void)cnt; (void)cntPad; (void)ovf;
#endif
}

// Pass 1B: Fused P16 pair -> 2-pass FP32 LayerNorm -> KITE pre-fmaxf !isfinite -> L2-hot MXFP8 x8[cntPad, C] + sfX.
// TR=false: srcRow = r0 * n + (qBase + loc)
// TR=true:  idx = qBase + loc, rl = idx / n, j = idx % n, srcRow = j * n + (r0 + rl)
template <int C, bool TR>
static __global__ void __launch_bounds__(256, 4)
lnQuantPairGridInK(const P16* pair, uint8_t* __restrict__ x8, uint16_t* __restrict__ sfX,
                   const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
                   int n, size_t r0, size_t qBase, int cnt, int cntPad, unsigned* __restrict__ ovf) {
#if MX8G12_DEV
  constexpr int NK64 = C / 64;
  const int loc = (int)(blockIdx.x * 8 + (threadIdx.x >> 5));
  const int lane = (int)(threadIdx.x & 31);
  if (loc >= cntPad) return;
  if (loc >= cnt) {
    if (lane == 0) {
#pragma unroll
      for (int kb = 0; kb < NK64; ++kb) sfX[(size_t)kb * cntPad + loc] = 0x7F7Fu;
    }
    return;
  }
  const size_t idx = qBase + (size_t)loc;
  size_t srcRow;
  if constexpr (!TR) {
    srcRow = r0 * (size_t)n + idx;
  } else {
    const unsigned u = (unsigned)idx, nu = (unsigned)n;
    const unsigned rl = u / nu, j = u - rl * nu;
    srcRow = (size_t)j * (size_t)n + (r0 + (size_t)rl);
  }
  const uint32_t* xp = reinterpret_cast<const uint32_t*>(pair + srcRow * (size_t)C);
  float v0[NK64], v1[NK64], sum = 0.f;
  bool badWarp = false;
#pragma unroll
  for (int kb = 0; kb < NK64; ++kb) {
    const uint32_t raw = ldCsU32(xp + kb * 32 + lane);
    const float2 f = p2f(*reinterpret_cast<const P162*>(&raw));
    badWarp |= !(isfinite(f.x) && isfinite(f.y));
    v0[kb] = f.x; v1[kb] = f.y;
    sum += f.x + f.y;
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
  const float mean = sum * (1.f / (float)C);
  float var = 0.f;
#pragma unroll
  for (int kb = 0; kb < NK64; ++kb) {
    const float d0 = v0[kb] - mean, d1 = v1[kb] - mean;
    v0[kb] = d0; v1[kb] = d1;
    var = fmaf(d0, d0, var);
    var = fmaf(d1, d1, var);
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) var += __shfl_xor_sync(~0u, var, o);
  badWarp |= !(isfinite(mean) && isfinite(var));
  const float inv = (var == 0.f && isfinite(mean)) ? rsqrtf(1e-5f) : rsqrtf(var * (1.f / (float)C) + 1e-5f);
  uint8_t* dstRow = x8 + (size_t)loc * (size_t)C;
#pragma unroll
  for (int kb = 0; kb < NK64; ++kb) {
    const int c = kb * 64 + lane * 2;
    const float2 s2 = __ldg(reinterpret_cast<const float2*>(lnScale + c));
    const float2 o2 = __ldg(reinterpret_cast<const float2*>(lnOffset + c));
    const float y0 = fmaf(v0[kb] * inv, s2.x, o2.x);
    const float y1 = fmaf(v1[kb] * inv, s2.y, o2.y);
    badWarp |= !(isfinite(y0) && isfinite(y1));
    float m = fmaxf(fabsf(y0), fabsf(y1));
    m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
    m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
    m = fmaxf(m, __shfl_xor_sync(~0u, m, 4));
    m = fmaxf(m, __shfl_xor_sync(~0u, m, 8));
    const uint32_t code = ue8m0Of(m);
    const float invS = ue8m0Inv(code);
    const uint32_t q16 = e4x2(y0 * invS, y1 * invS);
    const uint32_t peer = __shfl_xor_sync(~0u, q16, 1);
    if ((lane & 1) == 0) *reinterpret_cast<uint32_t*>(dstRow + c) = q16 | (peer << 16);
    const uint32_t c0 = __shfl_sync(~0u, code, 0), c1 = __shfl_sync(~0u, code, 16);
    if (lane == 0) sfX[(size_t)kb * cntPad + loc] = (uint16_t)(c0 | (c1 << 8));
  }
  if (__any_sync(~0u, badWarp) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)pair; (void)x8; (void)sfX; (void)lnScale; (void)lnOffset;
  (void)n; (void)r0; (void)qBase; (void)cnt; (void)cntPad; (void)ovf;
#endif
}

// Pass 2 (gridIn): 2-CTA/SM 128x128x64 2D-TMA SWIZZLE_64B MXFP8 GEMM -> half qkvgOut[prs, N] (+ optional gateBias).
template <int K>
static __global__ void __launch_bounds__(128, 2)
mx8GridInGemm2PK(const __grid_constant__ CUtensorMap tmX, const __grid_constant__ CUtensorMap tmW,
                 const uint16_t* __restrict__ sfX, const uint16_t* __restrict__ sfW,
                 const float* __restrict__ gateBias, half* __restrict__ qkvgOut,
                 int N, int Wd, size_t qBase, int cnt, int cntPad, unsigned* __restrict__ ovf) {
#if MX8G12_DEV
  constexpr int NK64 = K / 64, ST = 3, NW = 4, WM = 64, MT = 4, NT = 8;
  extern __shared__ __align__(512) uint8_t smraw[];
  const uint32_t s0 = su(smraw);
  const uint32_t pad = (512u - (s0 & 511u)) & 511u;
  const uint32_t sbase = s0 + pad;
  uint8_t* sg = smraw + pad;
  const uint32_t bars = sbase + (uint32_t)(ST * STG_BYTES);

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;
  const int t = (int)blockIdx.x;
  const int loc0 = (int)blockIdx.y * 128;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      mb_init(bars + 8 * s, 1);
      mb_init(bars + 8 * (ST + s), NW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  auto issue = [&](int kb) {
    const int s = kb % ST;
    const uint32_t st = sbase + (uint32_t)(s * STG_BYTES), fb = bars + (uint32_t)(8 * s);
    mb_expect(fb, STG_BYTES);
    tma2(st, &tmX, fb, kb * 64, loc0);
    tma2(st + A_BYTES, &tmW, fb, kb * 64, t * 128);
  };
  if (tid == 0) {
#pragma unroll
    for (int kb = 0; kb < ST; ++kb) if (kb < NK64) issue(kb);
  }

  float af[MT][NT][4];
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < NT; ++j) af[i][j][0] = af[i][j][1] = af[i][j][2] = af[i][j][3] = 0.f;

  auto offA = [&](int mt, int kk) -> uint32_t {
    const int row = wm * WM + mt * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ch16 = kk * 2 + (lane >> 4);
    return (uint32_t)(row * 64 + ((ch16 ^ ((row >> 1) & 3)) << 4));
  };
  auto offB = [&](int np_, int kk) -> uint32_t {
    const int row = wn * 64 + np_ * 8 + (lane >> 4) * 8 + (lane & 7);
    const int ch16 = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 64 + ((ch16 ^ ((row >> 1) & 3)) << 4));
  };

  const int rA0 = loc0 + wm * WM + g + ((lane & 1) << 3);
  const int rB0 = wn * 64 + g;
  uint32_t sA[MT], sB[NT], sA_next[MT], sB_next[NT];
  auto loadSF = [&](int kb, uint32_t* dA, uint32_t* dB) {
    const uint16_t* pA = sfX + (size_t)kb * cntPad + rA0;
    const uint16_t* pB = sfW + ((size_t)t * NK64 + kb) * 128 + rB0;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) dA[mt] = (uint32_t)__ldg(pA + mt * 16);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) dB[nt] = (uint32_t)__ldg(pB + nt * 8);
  };
  loadSF(0, sA, sB);
  if (1 < NK64) loadSF(1, sA_next, sB_next);

  for (int kb = 0; kb < NK64; ++kb) {
    const int s = kb % ST;
    if (tid == 0 && kb >= 1 && kb - 1 + ST < NK64) {
      mb_wait(bars + 8 * (ST + (kb - 1) % ST), (uint32_t)(((kb - 1) / ST) & 1));
      issue(kb - 1 + ST);
    }
    __syncwarp();
    mb_wait(bars + 8 * s, (uint32_t)((kb / ST) & 1));
    const uint32_t aT = sbase + (uint32_t)(s * STG_BYTES), bT = aT + A_BYTES;
    uint32_t bReg[NT][2];
    uint32_t aReg[2][4];
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
      for (int np_ = 0; np_ < NT; np_ += 2) {
        uint32_t r[4];
        ldsm4(r, bT + offB(np_, kk));
        bReg[np_][0] = r[0]; bReg[np_][1] = r[1];
        bReg[np_ + 1][0] = r[2]; bReg[np_ + 1][1] = r[3];
      }
      ldsm4(aReg[0], aT + offA(0, kk));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int cur = mt & 1, nxt = cur ^ 1;
        if (mt + 1 < MT) ldsm4(aReg[nxt], aT + offA(mt + 1, kk));
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          if (kk == 0) mx8<0>(af[mt][nt], aReg[cur], bReg[nt][0], bReg[nt][1], sA[mt], sB[nt]);
          else         mx8<1>(af[mt][nt], aReg[cur], bReg[nt][0], bReg[nt][1], sA[mt], sB[nt]);
        }
      }
    }
    fence_async_smem();
    __syncwarp();
    if (lane == 0) mb_arrive(bars + 8 * (ST + s));
    if (kb + 1 < NK64) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) sA[mt] = sA_next[mt];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) sB[nt] = sB_next[nt];
      if (kb + 2 < NK64) loadSF(kb + 2, sA_next, sB_next);
    }
  }

  __syncthreads();
  const int cBase = t * 128 + wn * 64;
  if (cBase >= N) return;
  constexpr int LDO = 72;
  half* Os = reinterpret_cast<half*>(sg) + (size_t)warp * (16 * LDO);
  const int c8 = (lane & 7) * 8, rL = lane >> 3;
  const int gateStart = 3 * Wd;
  const bool hasGB = (gateBias != nullptr) && (cBase + 64 > gateStart);
  bool badEpi = false;

#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int locBaseMt = loc0 + wm * WM + mt * 16;
    const bool live0 = (locBaseMt + g < cnt);
    const bool live1 = (locBaseMt + g + 8 < cnt);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int col = j * 8 + tig * 2;
      float f0 = af[mt][j][0], f1 = af[mt][j][1], f2 = af[mt][j][2], f3 = af[mt][j][3];
      if (hasGB) {
        const int gc = cBase + col;
        if (gc >= gateStart && gc + 1 < N) {
          const float2 gb = __ldg(reinterpret_cast<const float2*>(gateBias + (gc - gateStart)));
          f0 += gb.x; f1 += gb.y; f2 += gb.x; f3 += gb.y;
        }
      }
      const __half2 h0 = __floats2half2_rn(f0, f1);
      const __half2 h1 = __floats2half2_rn(f2, f3);
      uint32_t u0, u1;
      memcpy(&u0, &h0, 4);
      memcpy(&u1, &h1, 4);
      if (live0) badEpi |= ((u0 & 0x7C00u) == 0x7C00u) || ((u0 & 0x7C000000u) == 0x7C000000u);
      if (live1) badEpi |= ((u1 & 0x7C00u) == 0x7C00u) || ((u1 & 0x7C000000u) == 0x7C000000u);
      *reinterpret_cast<__half2*>(Os + g * LDO + col) = h0;
      *reinterpret_cast<__half2*>(Os + (g + 8) * LDO + col) = h1;
    }
    __syncwarp();
    if (cBase + c8 < N) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int rr = k * 4 + rL;
        const int loc = locBaseMt + rr;
        if (loc < cnt) {
          const size_t qG = qBase + (size_t)loc;
          stCsU4(reinterpret_cast<uint4*>(qkvgOut + qG * (size_t)N + cBase + c8),
                 *reinterpret_cast<const uint4*>(Os + rr * LDO + c8));
        }
      }
    }
    if (mt < MT - 1) __syncwarp();
  }
  if (__any_sync(~0u, badEpi) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)tmX; (void)tmW; (void)sfX; (void)sfW; (void)gateBias; (void)qkvgOut;
  (void)N; (void)Wd; (void)qBase; (void)cnt; (void)cntPad; (void)ovf;
#endif
}

// Pass 2 (gridOut trOutChunk): 2-CTA/SM 128x128x64 2D-TMA SWIZZLE_64B MXFP8 GEMM -> P16 pair += residual.
// qG = qBase + loc (< prs <= INT_MAX), b = qG / rows, r = qG % rows, pairIdx = b * n + r0 + r.
// Inner k=0..3 loop steps r by +4 with zero integer divisions for rows >= 4.
template <int WD>
static __global__ void __launch_bounds__(128, 2)
mx8GridOutTrChunkGemm2PK(const __grid_constant__ CUtensorMap tmX, const __grid_constant__ CUtensorMap tmW,
                         const uint16_t* __restrict__ sfX, const uint16_t* __restrict__ sfW,
                         P16* pairPtr, int C, int n, size_t r0, uint32_t rowsU,
                         size_t qBase, int cnt, int cntPad, unsigned* __restrict__ ovf) {
#if MX8G12_DEV
  constexpr int NK64 = WD / 64, ST = 3, NW = 4, WM = 64, MT = 4, NT = 8;
  extern __shared__ __align__(512) uint8_t smraw[];
  const uint32_t s0 = su(smraw);
  const uint32_t pad = (512u - (s0 & 511u)) & 511u;
  const uint32_t sbase = s0 + pad;
  uint8_t* sg = smraw + pad;
  const uint32_t bars = sbase + (uint32_t)(ST * STG_BYTES);

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;
  const int t = (int)blockIdx.x;
  const int loc0 = (int)blockIdx.y * 128;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      mb_init(bars + 8 * s, 1);
      mb_init(bars + 8 * (ST + s), NW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  auto issue = [&](int kb) {
    const int s = kb % ST;
    const uint32_t st = sbase + (uint32_t)(s * STG_BYTES), fb = bars + (uint32_t)(8 * s);
    mb_expect(fb, STG_BYTES);
    tma2(st, &tmX, fb, kb * 64, loc0);
    tma2(st + A_BYTES, &tmW, fb, kb * 64, t * 128);
  };
  if (tid == 0) {
#pragma unroll
    for (int kb = 0; kb < ST; ++kb) if (kb < NK64) issue(kb);
  }

  float af[MT][NT][4];
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < NT; ++j) af[i][j][0] = af[i][j][1] = af[i][j][2] = af[i][j][3] = 0.f;

  auto offA = [&](int mt, int kk) -> uint32_t {
    const int row = wm * WM + mt * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ch16 = kk * 2 + (lane >> 4);
    return (uint32_t)(row * 64 + ((ch16 ^ ((row >> 1) & 3)) << 4));
  };
  auto offB = [&](int np_, int kk) -> uint32_t {
    const int row = wn * 64 + np_ * 8 + (lane >> 4) * 8 + (lane & 7);
    const int ch16 = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 64 + ((ch16 ^ ((row >> 1) & 3)) << 4));
  };

  const int rA0 = loc0 + wm * WM + g + ((lane & 1) << 3);
  const int rB0 = wn * 64 + g;
  uint32_t sA[MT], sB[NT], sA_next[MT], sB_next[NT];
  auto loadSF = [&](int kb, uint32_t* dA, uint32_t* dB) {
    const uint16_t* pA = sfX + (size_t)kb * cntPad + rA0;
    const uint16_t* pB = sfW + ((size_t)t * NK64 + kb) * 128 + rB0;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) dA[mt] = (uint32_t)__ldg(pA + mt * 16);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) dB[nt] = (uint32_t)__ldg(pB + nt * 8);
  };
  loadSF(0, sA, sB);
  if (1 < NK64) loadSF(1, sA_next, sB_next);

  for (int kb = 0; kb < NK64; ++kb) {
    const int s = kb % ST;
    if (tid == 0 && kb >= 1 && kb - 1 + ST < NK64) {
      mb_wait(bars + 8 * (ST + (kb - 1) % ST), (uint32_t)(((kb - 1) / ST) & 1));
      issue(kb - 1 + ST);
    }
    __syncwarp();
    mb_wait(bars + 8 * s, (uint32_t)((kb / ST) & 1));
    const uint32_t aT = sbase + (uint32_t)(s * STG_BYTES), bT = aT + A_BYTES;
    uint32_t bReg[NT][2];
    uint32_t aReg[2][4];
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
      for (int np_ = 0; np_ < NT; np_ += 2) {
        uint32_t r[4];
        ldsm4(r, bT + offB(np_, kk));
        bReg[np_][0] = r[0]; bReg[np_][1] = r[1];
        bReg[np_ + 1][0] = r[2]; bReg[np_ + 1][1] = r[3];
      }
      ldsm4(aReg[0], aT + offA(0, kk));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int cur = mt & 1, nxt = cur ^ 1;
        if (mt + 1 < MT) ldsm4(aReg[nxt], aT + offA(mt + 1, kk));
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          if (kk == 0) mx8<0>(af[mt][nt], aReg[cur], bReg[nt][0], bReg[nt][1], sA[mt], sB[nt]);
          else         mx8<1>(af[mt][nt], aReg[cur], bReg[nt][0], bReg[nt][1], sA[mt], sB[nt]);
        }
      }
    }
    fence_async_smem();
    __syncwarp();
    if (lane == 0) mb_arrive(bars + 8 * (ST + s));
    if (kb + 1 < NK64) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) sA[mt] = sA_next[mt];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) sB[nt] = sB_next[nt];
      if (kb + 2 < NK64) loadSF(kb + 2, sA_next, sB_next);
    }
  }

  __syncthreads();
  const int cBase = t * 128 + wn * 64;
  if (cBase >= C) return;
  constexpr int LDO = 68;
  float* Os = reinterpret_cast<float*>(sg) + (size_t)warp * (16 * LDO);
  const int c8 = (lane & 7) * 8, rL = lane >> 3;
  bool badEpi = false;

#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int locBaseMt = loc0 + wm * WM + mt * 16;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int col = j * 8 + tig * 2;
      *reinterpret_cast<float2*>(Os + g * LDO + col) = make_float2(af[mt][j][0], af[mt][j][1]);
      *reinterpret_cast<float2*>(Os + (g + 8) * LDO + col) = make_float2(af[mt][j][2], af[mt][j][3]);
    }
    __syncwarp();
    if (cBase + c8 < C && locBaseMt + rL < cnt) {
      const uint32_t qFirst = (uint32_t)(qBase + (size_t)(locBaseMt + rL));
      uint32_t bCur = qFirst / rowsU;
      uint32_t rCur = qFirst - bCur * rowsU;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int rr = k * 4 + rL;
        const int loc = locBaseMt + rr;
        if (loc < cnt) {
          const size_t pairIdx = (size_t)bCur * (size_t)n + r0 + (size_t)rCur;
          uint4* dstPtr = reinterpret_cast<uint4*>(pairPtr + pairIdx * (size_t)C + cBase + c8);
          const uint4 oldP = ldCsU4(dstPtr);
          const float4 a0 = *reinterpret_cast<const float4*>(Os + rr * LDO + c8);
          const float4 a1 = *reinterpret_cast<const float4*>(Os + rr * LDO + c8 + 4);
          const float2 p0 = p2f(*reinterpret_cast<const P162*>(&oldP.x));
          const float2 p1 = p2f(*reinterpret_cast<const P162*>(&oldP.y));
          const float2 p2 = p2f(*reinterpret_cast<const P162*>(&oldP.z));
          const float2 p3 = p2f(*reinterpret_cast<const P162*>(&oldP.w));
          const float s0 = p0.x + a0.x, s1 = p0.y + a0.y, s2 = p1.x + a0.z, s3 = p1.y + a0.w;
          const float s4 = p2.x + a1.x, s5 = p2.y + a1.y, s6 = p3.x + a1.z, s7 = p3.y + a1.w;
          uint4 outP;
          const P162 b0 = f2p(s0, s1);
          const P162 b1 = f2p(s2, s3);
          const P162 b2 = f2p(s4, s5);
          const P162 b3 = f2p(s6, s7);
          memcpy(&outP.x, &b0, 4);
          memcpy(&outP.y, &b1, 4);
          memcpy(&outP.z, &b2, 4);
          memcpy(&outP.w, &b3, 4);
#if LF_PAIR_FP16
          constexpr uint32_t P16_EXP_LO = 0x7C00u, P16_EXP_HI = 0x7C000000u;
#else
          constexpr uint32_t P16_EXP_LO = 0x7F80u, P16_EXP_HI = 0x7F800000u;
#endif
          badEpi |= ((outP.x & P16_EXP_LO) == P16_EXP_LO) || ((outP.x & P16_EXP_HI) == P16_EXP_HI) ||
                    ((outP.y & P16_EXP_LO) == P16_EXP_LO) || ((outP.y & P16_EXP_HI) == P16_EXP_HI) ||
                    ((outP.z & P16_EXP_LO) == P16_EXP_LO) || ((outP.z & P16_EXP_HI) == P16_EXP_HI) ||
                    ((outP.w & P16_EXP_LO) == P16_EXP_LO) || ((outP.w & P16_EXP_HI) == P16_EXP_HI);
          stCsU4(dstPtr, outP);
        }
        if (k < 3) {
          rCur += 4u;
          if (rCur >= rowsU) {
            if (rowsU >= 4u) { rCur -= rowsU; ++bCur; }
            else { bCur += rCur / rowsU; rCur %= rowsU; }
          }
        }
      }
    }
    if (mt < MT - 1) __syncwarp();
  }
  if (__any_sync(~0u, badEpi) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)tmX; (void)tmW; (void)sfX; (void)sfW; (void)pairPtr;
  (void)C; (void)n; (void)r0; (void)rowsU; (void)qBase; (void)cnt; (void)cntPad; (void)ovf;
#endif
}

static bool encode2D(CUtensorMap* out, const uint8_t* ptr, int cols, int rows) {
  if (!ptr || (((uintptr_t)ptr) & 15u) != 0 || cols <= 0 || (cols & 15) != 0 || rows <= 0) return false;
  const cuuint64_t dims[2] = { (cuuint64_t)cols, (cuuint64_t)rows };
  const cuuint64_t strides[1] = { (cuuint64_t)cols };
  const cuuint32_t box[2] = { 64u, 128u };
  const cuuint32_t elem[2] = { 1u, 1u };
  const CUresult r = lf_tu::tmaEncoder()(
      out, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<uint8_t*>(ptr), dims, strides, box, elem,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return r == CUDA_SUCCESS;
}

template <int K>
static bool prepWidth() {
  cudaFuncAttributes a{};
  auto kIn = mx8GridInGemm2PK<K>;
  auto kOut = mx8GridOutTrChunkGemm2PK<K>;
  if (cudaFuncGetAttributes(&a, kIn) != cudaSuccess || cudaFuncGetAttributes(&a, kOut) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (cudaFuncSetAttribute(kIn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) != cudaSuccess ||
      cudaFuncSetAttribute(kOut, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

bool ready() {
  cudaFuncAttributes p{};
  if (cudaFuncGetAttributes(&p, mx8g12ProbeK) != cudaSuccess || p.maxThreadsPerBlock != 32) {
    (void)cudaGetLastError();
    return false;
  }
  if (!lf_tu::tmaEncoder()) return false;
  return prepWidth<256>() && prepWidth<320>() && prepWidth<384>() && prepWidth<448>() && prepWidth<512>();
}

bool encodeWeightMap(CUtensorMap* out, const uint8_t* w8, int K, int N) {
  const int nT = (N + 127) >> 7;
  return encode2D(out, w8, K, nT * 128);
}

void packWeights(const half* W, uint8_t* w8, uint16_t* sfW, int K, int N, unsigned* ovf, cudaStream_t stream) {
  const int nT = (N + 127) >> 7;
  const int nk64 = K >> 6;
  const int total = nT * 128 * nk64;
  if (total <= 0) return;
  packRowMajorMx8K<<<(unsigned)((total + 255) / 256), 256, 0, stream>>>(W, w8, sfW, K, N, ovf);
}

template <int C>
static bool launchInActW(const half* act, const CUtensorMap& tmW, const uint16_t* sfW,
                         const float* gateBias, half* qkvgOut, uint8_t* x8, uint16_t* sfX,
                         size_t prs, int N, int Wd, int rChunk, unsigned* ovf, cudaStream_t st) {
  if (prs == 0) return true;
  const int fullCnt = (int)std::min<size_t>((size_t)rChunk, prs);
  const int tailCnt = (int)(prs % (size_t)rChunk);
  CUtensorMap tmFull{}, tmTail{};
  if (!encode2D(&tmFull, x8, C, fullCnt)) return false;
  if (tailCnt > 0 && tailCnt != fullCnt) {
    if (!encode2D(&tmTail, x8, C, tailCnt)) return false;
  }
  const int nT = (N + 127) >> 7;
  for (size_t q0 = 0; q0 < prs; q0 += (size_t)rChunk) {
    const int cnt = (int)std::min<size_t>((size_t)rChunk, prs - q0);
    const int cntPad = (cnt + 127) & ~127;
    const CUtensorMap& tmX = (cnt == fullCnt) ? tmFull : tmTail;
    quant16RowsMx8K<C, half><<<(unsigned)((cntPad + 7) / 8), 256, 0, st>>>(act, x8, sfX, q0, cnt, cntPad, ovf);
    mx8GridInGemm2PK<C><<<dim3((unsigned)nT, (unsigned)(cntPad / 128)), 128, SMEM, st>>>(
        tmX, tmW, sfX, sfW, gateBias, qkvgOut, N, Wd, q0, cnt, cntPad, ovf);
  }
  return true;
}

bool launchGridInAct(int C, const half* act, const CUtensorMap* tmW, const uint16_t* sfW,
                     const float* gateBias, half* qkvgOut, uint8_t* x8, uint16_t* sfX,
                     size_t prs, int N, int Wd, int rChunk, unsigned* ovf, cudaStream_t stream) {
  if (!tmW) return false;
  switch (C) {
    case 256: return launchInActW<256>(act, *tmW, sfW, gateBias, qkvgOut, x8, sfX, prs, N, Wd, rChunk, ovf, stream);
    case 320: return launchInActW<320>(act, *tmW, sfW, gateBias, qkvgOut, x8, sfX, prs, N, Wd, rChunk, ovf, stream);
    case 384: return launchInActW<384>(act, *tmW, sfW, gateBias, qkvgOut, x8, sfX, prs, N, Wd, rChunk, ovf, stream);
    case 448: return launchInActW<448>(act, *tmW, sfW, gateBias, qkvgOut, x8, sfX, prs, N, Wd, rChunk, ovf, stream);
    case 512: return launchInActW<512>(act, *tmW, sfW, gateBias, qkvgOut, x8, sfX, prs, N, Wd, rChunk, ovf, stream);
    default:  return false;
  }
}

template <int C, bool TR>
static bool launchInPairW(const P16* pair, const float* lnScale, const float* lnOffset,
                          const CUtensorMap& tmW, const uint16_t* sfW, const float* gateBias, half* qkvgOut,
                          uint8_t* x8, uint16_t* sfX, int n, size_t r0, size_t rows, int N, int Wd, int rChunk,
                          unsigned* ovf, cudaStream_t st) {
  const size_t prs = rows * (size_t)n;
  if (prs == 0) return true;
  const int fullCnt = (int)std::min<size_t>((size_t)rChunk, prs);
  const int tailCnt = (int)(prs % (size_t)rChunk);
  CUtensorMap tmFull{}, tmTail{};
  if (!encode2D(&tmFull, x8, C, fullCnt)) return false;
  if (tailCnt > 0 && tailCnt != fullCnt) {
    if (!encode2D(&tmTail, x8, C, tailCnt)) return false;
  }
  const int nT = (N + 127) >> 7;
  for (size_t q0 = 0; q0 < prs; q0 += (size_t)rChunk) {
    const int cnt = (int)std::min<size_t>((size_t)rChunk, prs - q0);
    const int cntPad = (cnt + 127) & ~127;
    const CUtensorMap& tmX = (cnt == fullCnt) ? tmFull : tmTail;
    lnQuantPairGridInK<C, TR><<<(unsigned)((cntPad + 7) / 8), 256, 0, st>>>(
        pair, x8, sfX, lnScale, lnOffset, n, r0, q0, cnt, cntPad, ovf);
    mx8GridInGemm2PK<C><<<dim3((unsigned)nT, (unsigned)(cntPad / 128)), 128, SMEM, st>>>(
        tmX, tmW, sfX, sfW, gateBias, qkvgOut, N, Wd, q0, cnt, cntPad, ovf);
  }
  return true;
}

bool launchGridInPair(int C, bool tr, const void* pairP16, const float* lnScale, const float* lnOffset,
                      const CUtensorMap* tmW, const uint16_t* sfW, const float* gateBias, half* qkvgOut,
                      uint8_t* x8, uint16_t* sfX, int n, size_t r0, size_t rows, int N, int Wd, int rChunk,
                      unsigned* ovf, cudaStream_t stream) {
  if (!tmW) return false;
  const P16* pair = reinterpret_cast<const P16*>(pairP16);
  auto go = [&](auto cTag) -> bool {
    constexpr int CC = decltype(cTag)::value;
    if (tr) return launchInPairW<CC, true>(pair, lnScale, lnOffset, *tmW, sfW, gateBias, qkvgOut, x8, sfX, n, r0, rows, N, Wd, rChunk, ovf, stream);
    return launchInPairW<CC, false>(pair, lnScale, lnOffset, *tmW, sfW, gateBias, qkvgOut, x8, sfX, n, r0, rows, N, Wd, rChunk, ovf, stream);
  };
  switch (C) {
    case 256: return go(std::integral_constant<int, 256>{});
    case 320: return go(std::integral_constant<int, 320>{});
    case 384: return go(std::integral_constant<int, 384>{});
    case 448: return go(std::integral_constant<int, 448>{});
    case 512: return go(std::integral_constant<int, 512>{});
    default:  return false;
  }
}

template <int WD>
static bool launchOutTrW(const P16* g16, const CUtensorMap& tmW, const uint16_t* sfW,
                         P16* pairPtr, uint8_t* x8, uint16_t* sfX,
                         int C, int n, size_t r0, size_t rows, int rChunk, unsigned* ovf, cudaStream_t st) {
  const size_t prs = rows * (size_t)n;
  if (prs == 0) return true;
  if (prs > (size_t)INT32_MAX || rows == 0 || rows > (size_t)UINT32_MAX) return false;
  const int fullCnt = (int)std::min<size_t>((size_t)rChunk, prs);
  const int tailCnt = (int)(prs % (size_t)rChunk);
  CUtensorMap tmFull{}, tmTail{};
  if (!encode2D(&tmFull, x8, WD, fullCnt)) return false;
  if (tailCnt > 0 && tailCnt != fullCnt) {
    if (!encode2D(&tmTail, x8, WD, tailCnt)) return false;
  }
  const int nT = (C + 127) >> 7;
  const uint32_t rowsU = (uint32_t)rows;
  for (size_t q0 = 0; q0 < prs; q0 += (size_t)rChunk) {
    const int cnt = (int)std::min<size_t>((size_t)rChunk, prs - q0);
    const int cntPad = (cnt + 127) & ~127;
    const CUtensorMap& tmX = (cnt == fullCnt) ? tmFull : tmTail;
    quant16RowsMx8K<WD, P16><<<(unsigned)((cntPad + 7) / 8), 256, 0, st>>>(g16, x8, sfX, q0, cnt, cntPad, ovf);
    mx8GridOutTrChunkGemm2PK<WD><<<dim3((unsigned)nT, (unsigned)(cntPad / 128)), 128, SMEM, st>>>(
        tmX, tmW, sfX, sfW, pairPtr, C, n, r0, rowsU, q0, cnt, cntPad, ovf);
  }
  return true;
}

bool launchGridOutTrChunk(int Wd, const void* g16P16, const CUtensorMap* tmW, const uint16_t* sfW,
                          void* pairP16, uint8_t* x8, uint16_t* sfX, int C, int n, size_t r0, size_t rows,
                          int rChunk, unsigned* ovf, cudaStream_t stream) {
  if (!tmW) return false;
  const P16* g16 = reinterpret_cast<const P16*>(g16P16);
  P16* pairPtr = reinterpret_cast<P16*>(pairP16);
  switch (Wd) {
    case 256: return launchOutTrW<256>(g16, *tmW, sfW, pairPtr, x8, sfX, C, n, r0, rows, rChunk, ovf, stream);
    case 320: return launchOutTrW<320>(g16, *tmW, sfW, pairPtr, x8, sfX, C, n, r0, rows, rChunk, ovf, stream);
    case 384: return launchOutTrW<384>(g16, *tmW, sfW, pairPtr, x8, sfX, C, n, r0, rows, rChunk, ovf, stream);
    case 448: return launchOutTrW<448>(g16, *tmW, sfW, pairPtr, x8, sfX, C, n, r0, rows, rChunk, ovf, stream);
    case 512: return launchOutTrW<512>(g16, *tmW, sfW, pairPtr, x8, sfX, C, n, r0, rows, rChunk, ovf, stream);
    default:  return false;
  }
}
}  // namespace mx8g12
#endif
