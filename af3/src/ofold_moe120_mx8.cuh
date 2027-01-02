// ofold_moe120_mx8.cuh - Default-OFF Blackwell (sm_120a) native MXFP8 MoE engine
// using QMMA.SF.16832.F32.E4M3.E4M3.E8 (scale_vec::1X, exact mode-3 PTX lane packing)
// + fused routeAndPrep->MXFP8 + register-only fused SwiGLU->MXFP8 + BF16 Yb deterministic combine.
// Zero edits to #1533, C033-R2, or existing Ampere/FP16 ofold_moe.cuh code; zero getenv().
// Included inside namespace ofo (after namespace moe80); system/CUDA headers live at top of ofold_moe.cuh.
#pragma once

#include "ofold_moe_flags.h"
#if LF_OFOLD_MOE120_MX8 < 0 || LF_OFOLD_MOE120_MX8 > 1
#error "LF_OFOLD_MOE120_MX8 must be 0 or 1"
#endif
#ifndef LF_OFOLD_MOE120_MX8_USE_MX8
#define LF_OFOLD_MOE120_MX8_USE_MX8 LF_OFOLD_MOE120_MX8
#endif
#if LF_OFOLD_MOE120_MX8_USE_MX8 < 0 || LF_OFOLD_MOE120_MX8_USE_MX8 > 1
#error "LF_OFOLD_MOE120_MX8_USE_MX8 must be 0 or 1"
#endif
#ifndef LF_OFOLD_MOE120_MX8_R2
#define LF_OFOLD_MOE120_MX8_R2 0
#endif
#if LF_OFOLD_MOE120_MX8_R2 < 0 || LF_OFOLD_MOE120_MX8_R2 > 1
#error "LF_OFOLD_MOE120_MX8_R2 must be 0 or 1"
#endif
#ifndef LF_OFOLD_MOE120_MX8_YB_MODE
#define LF_OFOLD_MOE120_MX8_YB_MODE 0
#endif
#if LF_OFOLD_MOE120_MX8_YB_MODE < 0 || LF_OFOLD_MOE120_MX8_YB_MODE > 1
#error "LF_OFOLD_MOE120_MX8_YB_MODE must be 0 or 1"
#endif
#ifndef LF_OFOLD_MOE120_MX8_L2_PAGE
#define LF_OFOLD_MOE120_MX8_L2_PAGE 0
#endif
#if LF_OFOLD_MOE120_MX8_L2_PAGE < 0 || LF_OFOLD_MOE120_MX8_L2_PAGE > 1
#error "LF_OFOLD_MOE120_MX8_L2_PAGE must be 0 or 1"
#endif
#ifndef LF_OFOLD_TRI_ROUTE_FUSE
#define LF_OFOLD_TRI_ROUTE_FUSE 0
#endif
#if LF_OFOLD_TRI_ROUTE_FUSE < 0 || LF_OFOLD_TRI_ROUTE_FUSE > 1
#error "LF_OFOLD_TRI_ROUTE_FUSE must be 0 or 1"
#endif

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
#define OFOLD_MOE120_CUDA_OK 1
#else
#define OFOLD_MOE120_CUDA_OK 0
#endif
#if defined(__CUDACC_VER_MAJOR__) && defined(__CUDACC_VER_MINOR__) && \
    ((__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__) >= 1208)
#define OFOLD_MOE120_PTX_OK 1
#else
#define OFOLD_MOE120_PTX_OK 0
#endif
#if LF_OFOLD_MOE120_MX8 && OFOLD_MOE120_CUDA_OK && \
    (!LF_OFOLD_MOE120_MX8_USE_MX8 || OFOLD_MOE120_PTX_OK) && \
    defined(LF_OFOLD_MOE80_V2_ANY) && LF_OFOLD_MOE80_V2_ANY && \
    (LF_OFOLD_MOE120_MX8_USE_MX8 || (defined(LF_OFOLD_MOE80_V3_ANY) && LF_OFOLD_MOE80_V3_ANY))
#define OFOLD_MOE120_ACTIVE 1
#else
#define OFOLD_MOE120_ACTIVE 0
#endif
#if LF_OFOLD_TRI_ROUTE_FUSE && OFOLD_MOE120_ACTIVE && LF_OFOLD_MOE120_MX8_USE_MX8
#define OFOLD_MOE120_TRI_ROUTE_OK 1
#else
#define OFOLD_MOE120_TRI_ROUTE_OK 0
#endif

namespace moe120 {

// Set once at startup before any jobs. Default to the existing expert path
// even for a caller that did not go through configurePrecision().
inline bool& enabled() { static bool v = false; return v; }

#if OFOLD_MOE120_ACTIVE

inline bool& skip() { static LF_TLS bool v = false; return v; }
struct SkipGuard {
  bool prev;
  explicit SkipGuard(bool on) : prev(skip()) { skip() = on; }
  ~SkipGuard() { skip() = prev; }
};

__device__ __forceinline__ uint32_t absBitsF32M(float x) { return __float_as_uint(x) & 0x7fffffffu; }
__device__ __forceinline__ int sw64b(int row, int c16) { return row * 64 + (c16 ^ (((row >> 1) & 3) << 4)); }
__device__ __forceinline__ uint32_t ue8m0OfM(float amax) {
  const uint32_t u = __float_as_uint(amax);
  if ((u & 0x7fffffffu) >= 0x7f800000u) return 0xFFu;
  const int code = (int)((u >> 23) & 0xFFu) - 8 + ((u & 0x7FFFFFu) > 0x600000u);
  return (uint32_t)(code < 1 ? 1 : (code > 253 ? 253 : code));
}
__device__ __forceinline__ float ue8m0InvM(uint32_t code) {
  return (code >= 1u && code <= 253u) ? __uint_as_float((254u - code) << 23) : 0.f;
}
__device__ __forceinline__ float ue8m0DecM(uint32_t code) {
  if (code == 0xFFu) return __int_as_float(0x7fc00000);
  return (code >= 1u && code <= 253u) ? __uint_as_float(code << 23) : 0.f;
}
__device__ __forceinline__ uint32_t packE4m3x4(float a, float b, float c, float d, uint32_t code, float inv) {
  if (code == 0xFFu) return 0x7f7f7f7fu;
  if (code < 1u || code > 253u) return 0u;
  __nv_fp8x2_e4m3 p0(make_float2(a * inv, b * inv));
  __nv_fp8x2_e4m3 p1(make_float2(c * inv, d * inv));
  return (uint32_t)(*reinterpret_cast<const uint16_t*>(&p0)) |
         ((uint32_t)(*reinterpret_cast<const uint16_t*>(&p1)) << 16);
}
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) && OFOLD_MOE120_PTX_OK
__device__ __forceinline__ void mmaMx8_1x(float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1,
                                          uint32_t sfa, uint32_t sfb) {
  asm volatile(
    "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}
#endif

// Vectorized row-major half [M, K] (K%32==0, 16B aligned) -> E4M3 [M, K] + plain row-major UE8M0 [M, K/32].
__global__ void __launch_bounds__(256)
quantRowHalfPlainVec8ToMx8K(const half* __restrict__ X, uint8_t* __restrict__ Q, uint8_t* __restrict__ Sc,
                            size_t M, int K) 
#if LF_OFOLD_OWN(9)
{
  const size_t row = (size_t)blockIdx.x * 8u + (size_t)(threadIdx.x >> 5);
  if (row >= M) return;
  const int lane = (int)(threadIdx.x & 31);
  const int g = lane >> 2, sub = lane & 3, nKb = K >> 5;
  const uint4* xRow = reinterpret_cast<const uint4*>(X + row * (size_t)K);
  uint2* qRow = reinterpret_cast<uint2*>(Q + row * (size_t)K);
  uint8_t* sRow = Sc + row * (size_t)nKb;
  for (int kb0 = 0; kb0 < nKb; kb0 += 8) {
    const int kb = kb0 + g;
    if (kb < nKb) {
      const int idx = kb * 4 + sub;
      const uint4 raw = xRow[idx];
      const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
      const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&raw.z));
      const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&raw.w));
      uint32_t mu = max(max(max(absBitsF32M(f0.x), absBitsF32M(f0.y)),
                                max(absBitsF32M(f1.x), absBitsF32M(f1.y))),
                            max(max(absBitsF32M(f2.x), absBitsF32M(f2.y)),
                                max(absBitsF32M(f3.x), absBitsF32M(f3.y))));
      mu = max(mu, __shfl_xor_sync(0xffffffffu, mu, 1));
      mu = max(mu, __shfl_xor_sync(0xffffffffu, mu, 2));
      const uint32_t code = ue8m0OfM(__uint_as_float(mu));
      const float inv = ue8m0InvM(code);
      uint2 qo;
      qo.x = packE4m3x4(f0.x, f0.y, f1.x, f1.y, code, inv);
      qo.y = packE4m3x4(f2.x, f2.y, f3.x, f3.y, code, inv);
      qRow[idx] = qo;
      if (sub == 0) sRow[kb] = (uint8_t)code;
    }
  }
}
#else
;
#endif

// Fused FP16-TC router (exact match to moe80::routeAndPrep80TcK: cp16 wRouterH, ldsm4, mmaH,
// FP32 accumulators & top-7 selection) + fused FP32->E4M3/UE8M0(32) xQ/xSc with 0x00 padding.
// Requires C % 32 == 0 and 16B-aligned xp, wRouterH, rbias, gbias.
template <int BM_R>
__global__ void __launch_bounds__(128, 4)
routeAndPrep120Mx8K(const float* __restrict__ xp, const half* __restrict__ wRouterH,
                    const int* __restrict__ groups, const float* __restrict__ valid,
                    const float* __restrict__ rbias, const float* __restrict__ gbias,
                    int* __restrict__ sel, float* __restrict__ wsel, int* __restrict__ counts,
                    uint8_t* __restrict__ xQ, uint8_t* __restrict__ xSc,
                    size_t P, int C) 
#if LF_OFOLD_OWN(9)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int WM_WARPS = (BM_R == 32) ? 2 : 1;
  constexpr int WN_WARPS = 4 / WM_WARPS;
  constexpr int NJ = (NE / WN_WARPS) / 16;  // 2 for BM_R=32, 1 for BM_R=16
  constexpr uint32_t SB_STAGE_B = (uint32_t)(NE * 32 * 2);

  __shared__ __align__(16) union {
    struct {
      half sA[BM_R * 32];
      half sB[2][NE * 32];
    } tc;
    float sLogits[BM_R][NE];
  } sm;
  __shared__ float sGb[NE];
  __shared__ int sCounts[NE];
  __shared__ uint8_t sValid[BM_R];

  const int tid = threadIdx.x;
  const size_t pBase = (size_t)blockIdx.x * (size_t)BM_R;
  if (tid < NE) { sGb[tid] = gbias[tid]; sCounts[tid] = 0; }
  if (tid < BM_R) {
    const size_t p = pBase + (size_t)tid;
    sValid[tid] = (p < P && (!valid || valid[p] != 0.f)) ? 1u : 0u;
  }
  __syncthreads();

  const int warp = tid >> 5, lane = tid & 31;
  const int wm = warp % WM_WARPS, wn = warp / WM_WARPS;
  const int kc = C >> 5;
  const int nKb = kc;

  // Cooperative load coordinates for wRouterH[64, 32] via cp.async.cg (2x cp16 per thread).
  const int rB = tid >> 2;
  const int cB8 = (tid & 3) << 3;
  const half* gB0 = wRouterH + (size_t)rB * (size_t)C + cB8;
  const half* gB1 = wRouterH + (size_t)(rB + 32) * (size_t)C + cB8;
  const uint32_t smB0 = moe80::su32(sm.tc.sB[0]) + (uint32_t)(moe80::sw32(rB, cB8) * 2);
  const uint32_t smB1 = moe80::su32(sm.tc.sB[0]) + (uint32_t)(moe80::sw32(rB + 32, cB8) * 2);

  const int aRow = wm * 16 + (lane & 15), aCol = (lane >> 4) << 3;
  const int bRow = wn * (NJ * 16) + (lane & 7) + ((lane >> 4) << 3), bCol = ((lane >> 3) & 1) << 3;
  const uint32_t aOff0 = moe80::su32(sm.tc.sA) + (uint32_t)(moe80::sw32(aRow, aCol) * 2);
  const uint32_t aOff1 = moe80::su32(sm.tc.sA) + (uint32_t)(moe80::sw32(aRow, aCol + 16) * 2);
  const uint32_t bOff0 = moe80::su32(sm.tc.sB[0]) + (uint32_t)(moe80::sw32(bRow, bCol) * 2);
  const uint32_t bOff1 = moe80::su32(sm.tc.sB[0]) + (uint32_t)(moe80::sw32(bRow, bCol + 16) * 2);

  if (kc > 0) {
    moe80::cp16(smB0, gB0, true);
    moe80::cp16(smB1, gB1, true);
  }
  moe80::cp_commit();

  float acc[2 * NJ][4] = {};
  const int lr16 = tid >> 3;
  const int lc4 = (tid & 7) << 2;
  const int sw16Off = moe80::sw32(lr16, lc4 & ~7) + (lc4 & 4);
  const int sw32Off = moe80::sw32(rB, cB8);

#pragma unroll 1
  for (int k = 0; k < kc; ++k) {
    const uint32_t rdStageB = (k & 1) ? SB_STAGE_B : 0u;
    const uint32_t wrStageB = (k & 1) ? 0u : SB_STAGE_B;
    if (k + 1 < kc) {
      const size_t kNext = (size_t)(k + 1) * 32u;
      moe80::cp16(smB0 + wrStageB, gB0 + kNext, true);
      moe80::cp16(smB1 + wrStageB, gB1 + kNext, true);
    }
    moe80::cp_commit();

    const size_t kOff = (size_t)k * 32u;
    if constexpr (BM_R == 32) {
      const size_t p = pBase + (size_t)rB;
      float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f);
      float4 v1 = make_float4(0.f, 0.f, 0.f, 0.f);
      const bool ok = (sValid[rB] != 0u);
      if (ok) {
        const float* src = xp + p * (size_t)C + kOff + cB8;
        v0 = *reinterpret_cast<const float4*>(src);
        v1 = *reinterpret_cast<const float4*>(src + 4);
      }
      const half2 h0 = __floats2half2_rn(v0.x, v0.y);
      const half2 h1 = __floats2half2_rn(v0.z, v0.w);
      const half2 h2 = __floats2half2_rn(v1.x, v1.y);
      const half2 h3 = __floats2half2_rn(v1.z, v1.w);
      uint4 u;
      u.x = *reinterpret_cast<const uint32_t*>(&h0);
      u.y = *reinterpret_cast<const uint32_t*>(&h1);
      u.z = *reinterpret_cast<const uint32_t*>(&h2);
      u.w = *reinterpret_cast<const uint32_t*>(&h3);
      *reinterpret_cast<uint4*>(sm.tc.sA + sw32Off) = u;

      // 4 lanes x 8 floats = 1 row x 32 consecutive elems (1 exact MXFP8 block).
      uint32_t mu = max(max(max(absBitsF32M(v0.x), absBitsF32M(v0.y)),
                                max(absBitsF32M(v0.z), absBitsF32M(v0.w))),
                            max(max(absBitsF32M(v1.x), absBitsF32M(v1.y)),
                                max(absBitsF32M(v1.z), absBitsF32M(v1.w))));
      mu = max(mu, __shfl_xor_sync(0xffffffffu, mu, 2, 4));
      mu = max(mu, __shfl_xor_sync(0xffffffffu, mu, 1, 4));
      if (p < P) {
        if (ok) {
          const uint32_t code = ue8m0OfM(__uint_as_float(mu));
          const float inv = ue8m0InvM(code);
          uint2 qo;
          qo.x = packE4m3x4(v0.x, v0.y, v0.z, v0.w, code, inv);
          qo.y = packE4m3x4(v1.x, v1.y, v1.z, v1.w, code, inv);
          *reinterpret_cast<uint2*>(xQ + p * (size_t)C + kOff + cB8) = qo;
          if (cB8 == 0) xSc[p * (size_t)nKb + (size_t)k] = (uint8_t)code;
        } else {
          *reinterpret_cast<uint2*>(xQ + p * (size_t)C + kOff + cB8) = make_uint2(0u, 0u);
          if (cB8 == 0) xSc[p * (size_t)nKb + (size_t)k] = 0u;
        }
      }
    } else {
      const size_t p = pBase + (size_t)lr16;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      const bool ok = (sValid[lr16] != 0u);
      if (ok) {
        v = *reinterpret_cast<const float4*>(xp + p * (size_t)C + kOff + lc4);
      }
      const half2 h0 = __floats2half2_rn(v.x, v.y);
      const half2 h1 = __floats2half2_rn(v.z, v.w);
      uint2 u;
      u.x = *reinterpret_cast<const uint32_t*>(&h0);
      u.y = *reinterpret_cast<const uint32_t*>(&h1);
      *reinterpret_cast<uint2*>(sm.tc.sA + sw16Off) = u;

      // 8 lanes x 4 floats = 1 row x 32 consecutive elems (1 exact MXFP8 block).
      uint32_t mu = max(max(absBitsF32M(v.x), absBitsF32M(v.y)),
                            max(absBitsF32M(v.z), absBitsF32M(v.w)));
      mu = max(mu, __shfl_xor_sync(0xffffffffu, mu, 4, 8));
      mu = max(mu, __shfl_xor_sync(0xffffffffu, mu, 2, 8));
      mu = max(mu, __shfl_xor_sync(0xffffffffu, mu, 1, 8));
      if (p < P) {
        if (ok) {
          const uint32_t code = ue8m0OfM(__uint_as_float(mu));
          const float inv = ue8m0InvM(code);
          *reinterpret_cast<uint32_t*>(xQ + p * (size_t)C + kOff + lc4) =
              packE4m3x4(v.x, v.y, v.z, v.w, code, inv);
          if (lc4 == 0) xSc[p * (size_t)nKb + (size_t)k] = (uint8_t)code;
        } else {
          *reinterpret_cast<uint32_t*>(xQ + p * (size_t)C + kOff + lc4) = 0u;
          if (lc4 == 0) xSc[p * (size_t)nKb + (size_t)k] = 0u;
        }
      }
    }

    moe80::cp_wait<1>();
    __syncthreads();

    uint32_t af0[4], af1[4];
    moe80::ldsm4(af0, aOff0);
    moe80::ldsm4(af1, aOff1);
#pragma unroll
    for (int nj = 0; nj < NJ; ++nj) {
      uint32_t bf0[4], bf1[4];
      moe80::ldsm4(bf0, bOff0 + rdStageB + (uint32_t)(nj * 1024));
      moe80::ldsm4(bf1, bOff1 + rdStageB + (uint32_t)(nj * 1024));
      moe80::mmaH(acc[2 * nj],     af0, bf0[0], bf0[1]);
      moe80::mmaH(acc[2 * nj + 1], af0, bf0[2], bf0[3]);
      moe80::mmaH(acc[2 * nj],     af1, bf1[0], bf1[1]);
      moe80::mmaH(acc[2 * nj + 1], af1, bf1[2], bf1[3]);
    }
    __syncthreads();
  }
  moe80::cp_wait<0>();

  // Stage FP32 logits into sm.sLogits[BM_R][64] and run exact FP32 sigmoid + bias + top-7 selection.
  const int g = lane >> 2, tig = lane & 3;
  const int rA = wm * 16 + g, rB_out = rA + 8;
#pragma unroll
  for (int nj = 0; nj < 2 * NJ; ++nj) {
    const int col = wn * (NJ * 16) + nj * 8 + tig * 2;
    sm.sLogits[rA][col]         = acc[nj][0];
    sm.sLogits[rA][col + 1]     = acc[nj][1];
    sm.sLogits[rB_out][col]     = acc[nj][2];
    sm.sLogits[rB_out][col + 1] = acc[nj][3];
  }
  __syncthreads();

  const int sub = lane >> 3, sl = lane & 7, eBase = sl * 8;
  const unsigned subMask = 0xffu << (sub * 8);
  const float4 g0 = reinterpret_cast<const float4*>(sGb + eBase)[0];
  const float4 g1 = reinterpret_cast<const float4*>(sGb + eBase)[1];
  const float gArr[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
  auto encKey = [](float v, int e) -> uint64_t {
    uint64_t ord = 0x100000000ull;
    if (v == v) {
      if (v == 0.f) v = 0.f;
      const int32_t bits = __float_as_int(v);
      const uint32_t u = (bits >= 0) ? ((uint32_t)bits | 0x80000000u) : (~(uint32_t)bits);
      ord = (uint64_t)u + 1ull;
    }
    return (ord << 6) | (uint64_t)(63 - e);
  };
#pragma unroll
  for (int pass = 0; pass < BM_R / 16; ++pass) {
    const int rLoc = pass * 16 + (tid >> 3);
    const size_t p = pBase + (size_t)rLoc;
    if (p < P) {
      if (!sValid[rLoc]) {
        if (sl < TOPK) { sel[p * TOPK + sl] = -1; wsel[p * TOPK + sl] = 0.f; }
      } else {
        const float* lg = &sm.sLogits[rLoc][eBase];
        const float* rb = rbias + (size_t)groups[p] * NE + eBase;
        const float4 l0 = reinterpret_cast<const float4*>(lg)[0], l1 = reinterpret_cast<const float4*>(lg)[1];
        const float4 r0 = reinterpret_cast<const float4*>(rb)[0], r1 = reinterpret_cast<const float4*>(rb)[1];
        const float lArr[8] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};
        const float rArr[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
        float sc[8]; uint64_t pk[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float s = 1.f / (1.f + expf(-lArr[i]));
          sc[i] = s;
          pk[i] = encKey((s + rArr[i]) + gArr[i], eBase + i);
        }
        int chosen[TOPK]; float csc[TOPK];
#pragma unroll
        for (int k = 0; k < TOPK; ++k) {
          uint64_t best = pk[0];
#pragma unroll
          for (int i = 1; i < 8; ++i) best = (pk[i] > best) ? pk[i] : best;
#pragma unroll
          for (int off = 4; off > 0; off >>= 1) {
            const uint64_t ov = __shfl_xor_sync(subMask, best, off, 8);
            if (ov > best) best = ov;
          }
          const int win = 63 - (int)(best & 63u), owner = win >> 3, loc = win & 7;
          float wsc = 0.f;
          if (sl == owner) {
#pragma unroll
            for (int i = 0; i < 8; ++i) if (loc == i) { wsc = sc[i]; pk[i] = 0ull; }
          }
          wsc = __shfl_sync(subMask, wsc, (sub << 3) | owner);
          if (sl == 0) { chosen[k] = win; csc[k] = wsc; }
        }
        if (sl == 0) {
          for (int a = 1; a < TOPK; ++a)
            for (int b = a; b > 0 && chosen[b - 1] > chosen[b]; --b) {
              const int ti = chosen[b]; chosen[b] = chosen[b - 1]; chosen[b - 1] = ti;
              const float tf = csc[b]; csc[b] = csc[b - 1]; csc[b - 1] = tf;
            }
          float s = 0.f;
#pragma unroll
          for (int k = 0; k < TOPK; ++k) s += csc[k];
          s = fmaxf(s, 1.17549435e-38f);
#pragma unroll
          for (int k = 0; k < TOPK; ++k) {
            sel[p * TOPK + k] = chosen[k];
            wsel[p * TOPK + k] = csc[k] / s;
            atomicAdd(&sCounts[chosen[k]], 1);
          }
        }
      }
    }
  }
  __syncthreads();
  if (tid < NE && sCounts[tid]) atomicAdd(&counts[tid], sCounts[tid]);
#else
  (void)xp; (void)wRouterH; (void)groups; (void)valid; (void)rbias; (void)gbias;
  (void)sel; (void)wsel; (void)counts; (void)xQ; (void)xSc; (void)P; (void)C;
  __trap();
#endif
}
#else
;
#endif

// Native sm_120a MXFP8 fused Up+SwiGLU+MXFP8 quant kernel (BK=64, 8KB smem coalesced uint4 Hb store!).
// SPLIT128=true: sub-tiles a BM=128 slotPos layout into two 64-row CTAs without touching scan80V2K/assign80K!
template <int BM, int BN, int ST, int MINB, bool SHARED, bool SPLIT128, bool TILE_X>
__global__ void __launch_bounds__((BM == 128 && BN == 64) || (BM == 64 && BN == 128) ? 256 : 128, MINB)
groupedUp120Mx8K(const uint8_t* __restrict__ A, const uint8_t* __restrict__ ASc,
                 const int* __restrict__ slotPos,
                 const uint8_t* __restrict__ W1, const uint8_t* __restrict__ W1Sc,
                 const uint8_t* __restrict__ W2, const uint8_t* __restrict__ W2Sc,
                 long long wStride, long long wsStride,
                 int N, int C, const int* __restrict__ tileExpert, const int* __restrict__ nTiles,
                 size_t sharedP, uint8_t* __restrict__ Hb, uint8_t* __restrict__ HbSc) 
#if LF_OFOLD_OWN(9)
{
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) && OFOLD_MOE120_PTX_OK
  constexpr int NTHR = ((BM == 128 && BN == 64) || (BM == 64 && BN == 128)) ? 256 : 128;
  constexpr int WM_WARPS = (BM == 128) ? 4 : 2;
  constexpr int WN_WARPS = (NTHR / 32) / WM_WARPS;
  constexpr int MI = (BM / WM_WARPS) / 16;
  constexpr int NJ = (BN / WN_WARPS) / 16;
  constexpr int R_STEP = NTHR >> 2;
  constexpr int PA = BM / R_STEP, PB = BN / R_STEP;
  constexpr uint32_t SA_B = BM * 64, SB_B = BN * 64, STAGE_B = SA_B + 2u * SB_B, RING_B = ST * STAGE_B;

  const int n0 = (TILE_X ? (int)blockIdx.y : (int)blockIdx.x) * BN;
  const int tileY = TILE_X ? (int)blockIdx.x : (int)blockIdx.y;
  const int tileParent = SPLIT128 ? (tileY >> 1) : tileY;
  const size_t sBase = SPLIT128 ? ((size_t)tileParent * 128u + (size_t)(tileY & 1) * 64u)
                                : ((size_t)tileY * (size_t)BM);
  if constexpr (!SHARED) {
    if (tileParent >= *nTiles) return;
  } else {
    if (sBase >= sharedP) return;
  }
  const int e = SHARED ? 0 : tileExpert[tileParent];
  const uint8_t *w1 = W1 + (long long)e * wStride, *w2 = W2 + (long long)e * wStride;
  const uint8_t *w1s = W1Sc + (long long)e * wsStride, *w2s = W2Sc + (long long)e * wsStride;

  extern __shared__ __align__(64) uint8_t dynSmem[];
  uint8_t* stagePtr = dynSmem;
  __shared__ uint16_t smScA[ST][BM], smScB1[ST][BN], smScB2[ST][BN];
  __shared__ int rows[BM];
  const int tid = (int)threadIdx.x;
  if (tid < BM) {
    const size_t s = sBase + (size_t)tid;
    rows[tid] = SHARED ? (s < sharedP ? (int)s : -1) : slotPos[s];
  }
  __syncthreads();

  const int warp = tid >> 5, lane = tid & 31, wm = warp % WM_WARPS, wn = warp / WM_WARPS;
  const int g = lane >> 2, tig = lane & 3, kc = C >> 6, nKb = C >> 5;
  const uint32_t smBase = moe80::su32(stagePtr);
  const int c16 = (tid & 3) << 4, r0 = tid >> 2;
  const uint32_t dA0 = smBase + sw64b(r0, c16), dB10 = smBase + SA_B + sw64b(r0, c16), dB20 = dB10 + SB_B;
  const uint8_t *gA[PA], *gAs[PA], *gB1[PB], *gB2[PB], *gB1s[PB], *gB2s[PB];
  bool okA[PA], okB[PB];
#pragma unroll
  for (int p = 0; p < PA; ++p) {
    const int r = rows[r0 + p * R_STEP]; okA[p] = (r >= 0);
    gA[p] = A + (size_t)(okA[p] ? r : 0) * (size_t)C + c16;
    gAs[p] = ASc + (size_t)(okA[p] ? r : 0) * (size_t)nKb;
  }
#pragma unroll
  for (int p = 0; p < PB; ++p) {
    const int n = n0 + r0 + p * R_STEP; okB[p] = (n < N);
    const size_t off = (size_t)(okB[p] ? n : 0) * (size_t)C + c16;
    gB1[p] = w1 + off; gB2[p] = w2 + off;
    gB1s[p] = w1s + (size_t)(okB[p] ? n : 0) * (size_t)nKb;
    gB2s[p] = w2s + (size_t)(okB[p] ? n : 0) * (size_t)nKb;
  }
  const int aRow0 = wm * (MI * 16) + (lane & 15), aCol = (lane >> 4) << 4;
  const int bRow0 = wn * (NJ * 16) + (lane & 7) + ((lane >> 4) << 3), bCol = ((lane >> 3) & 1) << 4;
  const uint32_t aOff0 = smBase + sw64b(aRow0, aCol);
  const uint32_t b1Off0 = smBase + SA_B + sw64b(bRow0, bCol), b2Off0 = b1Off0 + SB_B;
  auto nextOff = [](uint32_t o) { o += STAGE_B; return (o == RING_B) ? 0u : o; };
  auto issue = [&](uint32_t stByte, int stIdx, int k) {
    const size_t kOff = (size_t)k * 64u;
#pragma unroll
    for (int p = 0; p < PA; ++p) moe80::cp16(dA0 + stByte + (uint32_t)(p * R_STEP * 64), gA[p] + kOff, okA[p]);
#pragma unroll
    for (int p = 0; p < PB; ++p) {
      moe80::cp16(dB10 + stByte + (uint32_t)(p * R_STEP * 64), gB1[p] + kOff, okB[p]);
      moe80::cp16(dB20 + stByte + (uint32_t)(p * R_STEP * 64), gB2[p] + kOff, okB[p]);
    }
    if ((tid & 3) == 0) {
      const int kb0 = k * 2;
#pragma unroll
      for (int p = 0; p < PA; ++p)
        smScA[stIdx][r0 + p * R_STEP] = okA[p] ? *reinterpret_cast<const uint16_t*>(gAs[p] + kb0) : 0u;
#pragma unroll
      for (int p = 0; p < PB; ++p) {
        smScB1[stIdx][r0 + p * R_STEP] = okB[p] ? *reinterpret_cast<const uint16_t*>(gB1s[p] + kb0) : 0u;
        smScB2[stIdx][r0 + p * R_STEP] = okB[p] ? *reinterpret_cast<const uint16_t*>(gB2s[p] + kb0) : 0u;
      }
    }
  };
  float c1[MI][2 * NJ][4] = {}, c2[MI][2 * NJ][4] = {};
  uint32_t wrOff = 0u, rdOff = 0u; int wrIdx = 0, rdIdx = 0;
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) {
    if (s < kc) { issue(wrOff, wrIdx, s); wrOff = nextOff(wrOff); wrIdx = (wrIdx + 1 == ST) ? 0 : wrIdx + 1; }
    moe80::cp_commit();
  }
  const int aScIdx0 = wm * (MI * 16) + g + (tig == 1 ? 8 : 0), bScBase = wn * (NJ * 16) + g;
#pragma unroll 1
  for (int k = 0; k < kc; ++k) {
    moe80::cp_wait<ST - 2>(); __syncthreads();
    if (k + ST - 1 < kc) { issue(wrOff, wrIdx, k + ST - 1); wrOff = nextOff(wrOff); wrIdx = (wrIdx + 1 == ST) ? 0 : wrIdx + 1; }
    moe80::cp_commit();
    uint32_t saPack[MI], sb1Pack[2 * NJ], sb2Pack[2 * NJ];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) saPack[mi] = (tig < 2) ? (uint32_t)smScA[rdIdx][aScIdx0 + mi * 16] : 0u;
#pragma unroll
    for (int nj = 0; nj < NJ; ++nj) {
      sb1Pack[2 * nj]     = (tig == 0) ? (uint32_t)smScB1[rdIdx][bScBase + nj * 16] : 0u;
      sb1Pack[2 * nj + 1] = (tig == 0) ? (uint32_t)smScB1[rdIdx][bScBase + nj * 16 + 8] : 0u;
      sb2Pack[2 * nj]     = (tig == 0) ? (uint32_t)smScB2[rdIdx][bScBase + nj * 16] : 0u;
      sb2Pack[2 * nj + 1] = (tig == 0) ? (uint32_t)smScB2[rdIdx][bScBase + nj * 16 + 8] : 0u;
    }
#pragma unroll
    for (int sk = 0; sk < 2; ++sk) {
      const uint32_t dCol = (uint32_t)(sk * 32);
      const int sh = sk * 8;
      uint32_t af[MI][4];
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) moe80::ldsm4(af[mi], (aOff0 ^ dCol) + rdOff + (uint32_t)(mi * 1024));
#pragma unroll
      for (int nj = 0; nj < NJ; ++nj) {
        uint32_t bf[4];
        moe80::ldsm4(bf, (b1Off0 ^ dCol) + rdOff + (uint32_t)(nj * 1024));
#pragma unroll
        for (int mi = 0; mi < MI; ++mi) {
          mmaMx8_1x(c1[mi][2 * nj],     af[mi], bf[0], bf[1], (saPack[mi] >> sh) & 0xffu, (sb1Pack[2 * nj] >> sh) & 0xffu);
          mmaMx8_1x(c1[mi][2 * nj + 1], af[mi], bf[2], bf[3], (saPack[mi] >> sh) & 0xffu, (sb1Pack[2 * nj + 1] >> sh) & 0xffu);
        }
        moe80::ldsm4(bf, (b2Off0 ^ dCol) + rdOff + (uint32_t)(nj * 1024));
#pragma unroll
        for (int mi = 0; mi < MI; ++mi) {
          mmaMx8_1x(c2[mi][2 * nj],     af[mi], bf[0], bf[1], (saPack[mi] >> sh) & 0xffu, (sb2Pack[2 * nj] >> sh) & 0xffu);
          mmaMx8_1x(c2[mi][2 * nj + 1], af[mi], bf[2], bf[3], (saPack[mi] >> sh) & 0xffu, (sb2Pack[2 * nj + 1] >> sh) & 0xffu);
        }
      }
    }
    rdOff = nextOff(rdOff);
    rdIdx = (rdIdx + 1 == ST) ? 0 : rdIdx + 1;
  }
  moe80::cp_wait<0>();
  __syncthreads();
  uint8_t* smQ = dynSmem;
  const int nKbOut = N >> 5;
  constexpr int NBLK32 = (NJ * 2) / 4;
#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
    const int rA = wm * (MI * 16) + mi * 16 + g, rB = rA + 8;
    const bool okA0 = (rows[rA] >= 0), okB0 = (rows[rB] >= 0);
    const size_t sA = sBase + (size_t)rA, sB = sBase + (size_t)rB;
#pragma unroll
    for (int blk = 0; blk < NBLK32; ++blk) {
      const int lcol0 = wn * (NJ * 16) + blk * 32, col0 = n0 + lcol0;
      float va[8], vb[8];
      uint32_t mua = 0u, mub = 0u;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int nj = blk * 4 + q;
        const float x0 = c1[mi][nj][0], x1 = c1[mi][nj][1], x2 = c1[mi][nj][2], x3 = c1[mi][nj][3];
        va[q * 2]     = (x0 * __fdividef(1.f, 1.f + __expf(-x0))) * c2[mi][nj][0];
        va[q * 2 + 1] = (x1 * __fdividef(1.f, 1.f + __expf(-x1))) * c2[mi][nj][1];
        vb[q * 2]     = (x2 * __fdividef(1.f, 1.f + __expf(-x2))) * c2[mi][nj][2];
        vb[q * 2 + 1] = (x3 * __fdividef(1.f, 1.f + __expf(-x3))) * c2[mi][nj][3];
        mua = max(mua, max(absBitsF32M(va[q * 2]), absBitsF32M(va[q * 2 + 1])));
        mub = max(mub, max(absBitsF32M(vb[q * 2]), absBitsF32M(vb[q * 2 + 1])));
      }
      mua = max(mua, __shfl_xor_sync(0xffffffffu, mua, 1)); mua = max(mua, __shfl_xor_sync(0xffffffffu, mua, 2));
      mub = max(mub, __shfl_xor_sync(0xffffffffu, mub, 1)); mub = max(mub, __shfl_xor_sync(0xffffffffu, mub, 2));
      const uint32_t ca = ue8m0OfM(__uint_as_float(mua)), cb = ue8m0OfM(__uint_as_float(mub));
      const float inva = ue8m0InvM(ca), invb = ue8m0InvM(cb);
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        uint16_t pa = 0u, pb = 0u;
        if (ca >= 1u && ca <= 253u) { __nv_fp8x2_e4m3 p2(make_float2(va[q * 2] * inva, va[q * 2 + 1] * inva)); pa = *reinterpret_cast<const uint16_t*>(&p2); }
        else if (ca == 0xFFu) pa = 0x7f7fu;
        if (cb >= 1u && cb <= 253u) { __nv_fp8x2_e4m3 p2(make_float2(vb[q * 2] * invb, vb[q * 2 + 1] * invb)); pb = *reinterpret_cast<const uint16_t*>(&p2); }
        else if (cb == 0xFFu) pb = 0x7f7fu;
        *reinterpret_cast<uint16_t*>(&smQ[rA * BN + lcol0 + q * 8 + tig * 2]) = pa;
        *reinterpret_cast<uint16_t*>(&smQ[rB * BN + lcol0 + q * 8 + tig * 2]) = pb;
      }
      if (okA0 && col0 < N && tig == 0) HbSc[sA * (size_t)nKbOut + (size_t)(col0 >> 5)] = (uint8_t)ca;
      if (okB0 && col0 < N && tig == 0) HbSc[sB * (size_t)nKbOut + (size_t)(col0 >> 5)] = (uint8_t)cb;
    }
  }
  __syncthreads();
  constexpr int VPR = BN / 16;
  for (int q = tid; q < BM * VPR; q += NTHR) {
    const int r = q / VPR, c = (q % VPR) * 16;
    if (rows[r] >= 0 && n0 + c < N) {
      *reinterpret_cast<uint4*>(Hb + (sBase + (size_t)r) * (size_t)N + (size_t)(n0 + c)) =
          *reinterpret_cast<const uint4*>(&smQ[r * BN + c]);
    }
  }
#else
  (void)A; (void)ASc; (void)slotPos; (void)W1; (void)W1Sc; (void)W2; (void)W2Sc;
  (void)wStride; (void)wsStride; (void)N; (void)C; (void)tileExpert; (void)nTiles;
  (void)sharedP; (void)Hb; (void)HbSc; __trap();
#endif
}
#else
;
#endif

// Native sm_120a MXFP8 Down-projection (OUT_BF16=true for routed Yb -> L2-resident combine, false for shared FP32 out).
template <int BM, int BN, int ST, int MINB, bool SHARED, bool SPLIT128, bool TILE_X, bool OUT_BF16>
__global__ void __launch_bounds__((BM == 128) ? 256 : 128, MINB)
groupedDown120Mx8K(const uint8_t* __restrict__ Hb, const uint8_t* __restrict__ HbSc,
                   const int* __restrict__ slotPos,
                   const uint8_t* __restrict__ W3, const uint8_t* __restrict__ W3Sc,
                   long long wStride, long long wsStride, int N, int K,
                   const int* __restrict__ tileExpert, const int* __restrict__ nTiles,
                   size_t sharedP, void* __restrict__ out) 
#if LF_OFOLD_OWN(9)
{
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) && OFOLD_MOE120_PTX_OK
  constexpr int NTHR = (BM == 128) ? 256 : 128;
  constexpr int WM_WARPS = (BM == 128) ? 4 : 2;
  constexpr int WN_WARPS = (NTHR / 32) / WM_WARPS;
  constexpr int MI = (BM / WM_WARPS) / 16;
  constexpr int NJ = (BN / WN_WARPS) / 16;
  constexpr int R_STEP = NTHR >> 2;
  constexpr int PA = BM / R_STEP, PB = BN / R_STEP;
  constexpr uint32_t SA_B = BM * 64, SB_B = BN * 64, STAGE_B = SA_B + SB_B, RING_B = ST * STAGE_B;

  const int n0 = (TILE_X ? (int)blockIdx.y : (int)blockIdx.x) * BN;
  const int tileY = TILE_X ? (int)blockIdx.x : (int)blockIdx.y;
  const int tileParent = SPLIT128 ? (tileY >> 1) : tileY;
  const size_t sBase = SPLIT128 ? ((size_t)tileParent * 128u + (size_t)(tileY & 1) * 64u)
                                : ((size_t)tileY * (size_t)BM);
  if constexpr (!SHARED) {
    if (tileParent >= *nTiles) return;
  } else {
    if (sBase >= sharedP) return;
  }
  const int e = SHARED ? 0 : tileExpert[tileParent];
  const uint8_t* w3 = W3 + (long long)e * wStride;
  const uint8_t* w3s = W3Sc + (long long)e * wsStride;

  extern __shared__ __align__(64) uint8_t dynSmem[];
  uint8_t* stagePtr = dynSmem;
  __shared__ uint16_t smScA[ST][BM], smScB[ST][BN];
  __shared__ int rows[BM];
  const int tid = (int)threadIdx.x;
  if (tid < BM) {
    const size_t s = sBase + (size_t)tid;
    rows[tid] = SHARED ? (s < sharedP ? (int)s : -1) : slotPos[s];
  }
  __syncthreads();

  const int warp = tid >> 5, lane = tid & 31, wm = warp % WM_WARPS, wn = warp / WM_WARPS;
  const int g = lane >> 2, tig = lane & 3, kc = K >> 6, nKb = K >> 5;
  const uint32_t smBase = moe80::su32(stagePtr);
  const int c16 = (tid & 3) << 4, r0 = tid >> 2;
  const uint32_t dA0 = smBase + sw64b(r0, c16), dB0 = smBase + SA_B + sw64b(r0, c16);
  const uint8_t *gA[PA], *gAs[PA], *gB[PB], *gBs[PB];
  bool okA[PA], okB[PB];
#pragma unroll
  for (int p = 0; p < PA; ++p) {
    const int lr = r0 + p * R_STEP; okA[p] = (rows[lr] >= 0);
    gA[p] = Hb + (sBase + (size_t)lr) * (size_t)K + c16;
    gAs[p] = HbSc + (sBase + (size_t)lr) * (size_t)nKb;
  }
#pragma unroll
  for (int p = 0; p < PB; ++p) {
    const int n = n0 + r0 + p * R_STEP; okB[p] = (n < N);
    gB[p] = w3 + (size_t)(okB[p] ? n : 0) * (size_t)K + c16;
    gBs[p] = w3s + (size_t)(okB[p] ? n : 0) * (size_t)nKb;
  }
  const int aRow0 = wm * (MI * 16) + (lane & 15), aCol = (lane >> 4) << 4;
  const int bRow0 = wn * (NJ * 16) + (lane & 7) + ((lane >> 4) << 3), bCol = ((lane >> 3) & 1) << 4;
  const uint32_t aOff0 = smBase + sw64b(aRow0, aCol);
  const uint32_t bOff0 = smBase + SA_B + sw64b(bRow0, bCol);
  auto nextOff = [](uint32_t o) { o += STAGE_B; return (o == RING_B) ? 0u : o; };
  auto issue = [&](uint32_t stByte, int stIdx, int k) {
    const size_t kOff = (size_t)k * 64u;
#pragma unroll
    for (int p = 0; p < PA; ++p) moe80::cp16(dA0 + stByte + (uint32_t)(p * R_STEP * 64), gA[p] + kOff, okA[p]);
#pragma unroll
    for (int p = 0; p < PB; ++p) moe80::cp16(dB0 + stByte + (uint32_t)(p * R_STEP * 64), gB[p] + kOff, okB[p]);
    if ((tid & 3) == 0) {
      const int kb0 = k * 2;
#pragma unroll
      for (int p = 0; p < PA; ++p) smScA[stIdx][r0 + p * R_STEP] = okA[p] ? *reinterpret_cast<const uint16_t*>(gAs[p] + kb0) : 0u;
#pragma unroll
      for (int p = 0; p < PB; ++p) smScB[stIdx][r0 + p * R_STEP] = okB[p] ? *reinterpret_cast<const uint16_t*>(gBs[p] + kb0) : 0u;
    }
  };
  float acc[MI][2 * NJ][4] = {};
  uint32_t wrOff = 0u, rdOff = 0u; int wrIdx = 0, rdIdx = 0;
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) {
    if (s < kc) { issue(wrOff, wrIdx, s); wrOff = nextOff(wrOff); wrIdx = (wrIdx + 1 == ST) ? 0 : wrIdx + 1; }
    moe80::cp_commit();
  }
  const int aScIdx0 = wm * (MI * 16) + g + (tig == 1 ? 8 : 0), bScBase = wn * (NJ * 16) + g;
#pragma unroll 1
  for (int k = 0; k < kc; ++k) {
    moe80::cp_wait<ST - 2>(); __syncthreads();
    if (k + ST - 1 < kc) { issue(wrOff, wrIdx, k + ST - 1); wrOff = nextOff(wrOff); wrIdx = (wrIdx + 1 == ST) ? 0 : wrIdx + 1; }
    moe80::cp_commit();
    uint32_t saPack[MI];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) saPack[mi] = (tig < 2) ? (uint32_t)smScA[rdIdx][aScIdx0 + mi * 16] : 0u;
    uint32_t af0[MI][4], af1[MI][4];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) {
      moe80::ldsm4(af0[mi], aOff0 + rdOff + (uint32_t)(mi * 1024));
      moe80::ldsm4(af1[mi], (aOff0 ^ 32u) + rdOff + (uint32_t)(mi * 1024));
    }
#pragma unroll
    for (int nj = 0; nj < NJ; ++nj) {
      uint32_t bf0[4], bf1[4];
      moe80::ldsm4(bf0, bOff0 + rdOff + (uint32_t)(nj * 1024));
      moe80::ldsm4(bf1, (bOff0 ^ 32u) + rdOff + (uint32_t)(nj * 1024));
      const uint32_t sb0 = (tig == 0) ? (uint32_t)smScB[rdIdx][bScBase + nj * 16] : 0u;
      const uint32_t sb1 = (tig == 0) ? (uint32_t)smScB[rdIdx][bScBase + nj * 16 + 8] : 0u;
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        mmaMx8_1x(acc[mi][2 * nj],     af0[mi], bf0[0], bf0[1], saPack[mi] & 0xffu, sb0 & 0xffu);
        mmaMx8_1x(acc[mi][2 * nj + 1], af0[mi], bf0[2], bf0[3], saPack[mi] & 0xffu, sb1 & 0xffu);
        mmaMx8_1x(acc[mi][2 * nj],     af1[mi], bf1[0], bf1[1], saPack[mi] >> 8,    sb0 >> 8);
        mmaMx8_1x(acc[mi][2 * nj + 1], af1[mi], bf1[2], bf1[3], saPack[mi] >> 8,    sb1 >> 8);
      }
    }
    rdOff = nextOff(rdOff);
    rdIdx = (rdIdx + 1 == ST) ? 0 : rdIdx + 1;
  }
  moe80::cp_wait<0>(); __syncthreads();
  if constexpr (OUT_BF16) {
    __nv_bfloat16* epiPtr = reinterpret_cast<__nv_bfloat16*>(dynSmem);
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) {
      const int rA = wm * (MI * 16) + mi * 16 + g, rB = rA + 8;
#pragma unroll
      for (int nj = 0; nj < 2 * NJ; ++nj) {
        const int col = wn * (NJ * 16) + nj * 8 + tig * 2;
        *reinterpret_cast<__nv_bfloat162*>(&epiPtr[rA * BN + col]) = __floats2bfloat162_rn(acc[mi][nj][0], acc[mi][nj][1]);
        *reinterpret_cast<__nv_bfloat162*>(&epiPtr[rB * BN + col]) = __floats2bfloat162_rn(acc[mi][nj][2], acc[mi][nj][3]);
      }
    }
    __syncthreads();
    __nv_bfloat16* outB = reinterpret_cast<__nv_bfloat16*>(out);
    for (int q = tid; q < BM * (BN / 8); q += NTHR) {
      const int r = q / (BN / 8), c = (q % (BN / 8)) * 8;
      if (rows[r] >= 0 && n0 + c < N) {
        *reinterpret_cast<uint4*>(outB + (sBase + (size_t)r) * (size_t)N + (size_t)(n0 + c)) =
            *reinterpret_cast<const uint4*>(&epiPtr[r * BN + c]);
      }
    }
  } else {
    float* epiPtr = reinterpret_cast<float*>(dynSmem);
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) {
      const int rA = wm * (MI * 16) + mi * 16 + g, rB = rA + 8;
#pragma unroll
      for (int nj = 0; nj < 2 * NJ; ++nj) {
        const int col = wn * (NJ * 16) + nj * 8 + tig * 2;
        epiPtr[rA * BN + col]     = acc[mi][nj][0];
        epiPtr[rA * BN + col + 1] = acc[mi][nj][1];
        epiPtr[rB * BN + col]     = acc[mi][nj][2];
        epiPtr[rB * BN + col + 1] = acc[mi][nj][3];
      }
    }
    __syncthreads();
    float* outF = reinterpret_cast<float*>(out);
    for (int q = tid; q < BM * (BN / 4); q += NTHR) {
      const int r = q / (BN / 4), c = (q % (BN / 4)) * 4;
      if (rows[r] >= 0 && n0 + c < N) {
        *reinterpret_cast<float4*>(outF + (sBase + (size_t)r) * (size_t)N + (size_t)(n0 + c)) =
            *reinterpret_cast<const float4*>(&epiPtr[r * BN + c]);
      }
    }
  }
#else
  (void)Hb; (void)HbSc; (void)slotPos; (void)W3; (void)W3Sc;
  (void)wStride; (void)wsStride; (void)N; (void)K; (void)tileExpert; (void)nTiles;
  (void)sharedP; (void)out; __trap();
#endif
}
#else
;
#endif

// Native sm_120a MXFP8 Down-projection emitting MXFP8 Yb (E4M3 + UE8M0(32)) via 8KB SMEM coalesced uint4 stores.
// Halves Yb footprint (64.9 MB < 96 MB L2 at P=16384, C=512!) so combine80Mx8K hits L2 at full page width.
template <int BM, int BN, int ST, int MINB, bool SPLIT128, bool TILE_X>
__global__ void __launch_bounds__((BM == 128) ? 256 : 128, MINB)
groupedDown120Mx8Y8K(const uint8_t* __restrict__ Hb, const uint8_t* __restrict__ HbSc,
                     const int* __restrict__ slotPos,
                     const uint8_t* __restrict__ W3, const uint8_t* __restrict__ W3Sc,
                     long long wStride, long long wsStride, int N, int K,
                     const int* __restrict__ tileExpert, const int* __restrict__ nTiles,
                     uint8_t* __restrict__ outQ, uint8_t* __restrict__ outSc) 
#if LF_OFOLD_OWN(9)
{
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) && OFOLD_MOE120_PTX_OK
  constexpr int NTHR = (BM == 128) ? 256 : 128;
  constexpr int WM_WARPS = (BM == 128) ? 4 : 2;
  constexpr int WN_WARPS = (NTHR / 32) / WM_WARPS;
  constexpr int MI = (BM / WM_WARPS) / 16;
  constexpr int NJ = (BN / WN_WARPS) / 16;
  constexpr int R_STEP = NTHR >> 2;
  constexpr int PA = BM / R_STEP, PB = BN / R_STEP;
  constexpr uint32_t SA_B = BM * 64, SB_B = BN * 64, STAGE_B = SA_B + SB_B, RING_B = ST * STAGE_B;

  const int n0 = (TILE_X ? (int)blockIdx.y : (int)blockIdx.x) * BN;
  const int tileY = TILE_X ? (int)blockIdx.x : (int)blockIdx.y;
  const int tileParent = SPLIT128 ? (tileY >> 1) : tileY;
  const size_t sBase = SPLIT128 ? ((size_t)tileParent * 128u + (size_t)(tileY & 1) * 64u)
                                : ((size_t)tileY * (size_t)BM);
  if (tileParent >= *nTiles) return;
  const int e = tileExpert[tileParent];
  const uint8_t* w3 = W3 + (long long)e * wStride;
  const uint8_t* w3s = W3Sc + (long long)e * wsStride;

  extern __shared__ __align__(64) uint8_t dynSmem[];
  uint8_t* stagePtr = dynSmem;
  __shared__ uint16_t smScA[ST][BM], smScB[ST][BN];
  __shared__ int rows[BM];
  const int tid = (int)threadIdx.x;
  if (tid < BM) rows[tid] = slotPos[sBase + (size_t)tid];
  __syncthreads();

  const int warp = tid >> 5, lane = tid & 31, wm = warp % WM_WARPS, wn = warp / WM_WARPS;
  const int g = lane >> 2, tig = lane & 3, kc = K >> 6, nKb = K >> 5;
  const uint32_t smBase = moe80::su32(stagePtr);
  const int c16 = (tid & 3) << 4, r0 = tid >> 2;
  const uint32_t dA0 = smBase + sw64b(r0, c16), dB0 = smBase + SA_B + sw64b(r0, c16);
  const uint8_t *gA[PA], *gAs[PA], *gB[PB], *gBs[PB];
  bool okA[PA], okB[PB];
#pragma unroll
  for (int p = 0; p < PA; ++p) {
    const int lr = r0 + p * R_STEP; okA[p] = (rows[lr] >= 0);
    gA[p] = Hb + (sBase + (size_t)lr) * (size_t)K + c16;
    gAs[p] = HbSc + (sBase + (size_t)lr) * (size_t)nKb;
  }
#pragma unroll
  for (int p = 0; p < PB; ++p) {
    const int n = n0 + r0 + p * R_STEP; okB[p] = (n < N);
    gB[p] = w3 + (size_t)(okB[p] ? n : 0) * (size_t)K + c16;
    gBs[p] = w3s + (size_t)(okB[p] ? n : 0) * (size_t)nKb;
  }
  const int aRow0 = wm * (MI * 16) + (lane & 15), aCol = (lane >> 4) << 4;
  const int bRow0 = wn * (NJ * 16) + (lane & 7) + ((lane >> 4) << 3), bCol = ((lane >> 3) & 1) << 4;
  const uint32_t aOff0 = smBase + sw64b(aRow0, aCol);
  const uint32_t bOff0 = smBase + SA_B + sw64b(bRow0, bCol);
  auto nextOff = [](uint32_t o) { o += STAGE_B; return (o == RING_B) ? 0u : o; };
  auto issue = [&](uint32_t stByte, int stIdx, int k) {
    const size_t kOff = (size_t)k * 64u;
#pragma unroll
    for (int p = 0; p < PA; ++p) moe80::cp16(dA0 + stByte + (uint32_t)(p * R_STEP * 64), gA[p] + kOff, okA[p]);
#pragma unroll
    for (int p = 0; p < PB; ++p) moe80::cp16(dB0 + stByte + (uint32_t)(p * R_STEP * 64), gB[p] + kOff, okB[p]);
    if ((tid & 3) == 0) {
      const int kb0 = k * 2;
#pragma unroll
      for (int p = 0; p < PA; ++p) smScA[stIdx][r0 + p * R_STEP] = okA[p] ? *reinterpret_cast<const uint16_t*>(gAs[p] + kb0) : 0u;
#pragma unroll
      for (int p = 0; p < PB; ++p) smScB[stIdx][r0 + p * R_STEP] = okB[p] ? *reinterpret_cast<const uint16_t*>(gBs[p] + kb0) : 0u;
    }
  };
  float acc[MI][2 * NJ][4] = {};
  uint32_t wrOff = 0u, rdOff = 0u; int wrIdx = 0, rdIdx = 0;
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) {
    if (s < kc) { issue(wrOff, wrIdx, s); wrOff = nextOff(wrOff); wrIdx = (wrIdx + 1 == ST) ? 0 : wrIdx + 1; }
    moe80::cp_commit();
  }
  const int aScIdx0 = wm * (MI * 16) + g + (tig == 1 ? 8 : 0), bScBase = wn * (NJ * 16) + g;
#pragma unroll 1
  for (int k = 0; k < kc; ++k) {
    moe80::cp_wait<ST - 2>(); __syncthreads();
    if (k + ST - 1 < kc) { issue(wrOff, wrIdx, k + ST - 1); wrOff = nextOff(wrOff); wrIdx = (wrIdx + 1 == ST) ? 0 : wrIdx + 1; }
    moe80::cp_commit();
    uint32_t saPack[MI];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) saPack[mi] = (tig < 2) ? (uint32_t)smScA[rdIdx][aScIdx0 + mi * 16] : 0u;
    uint32_t af0[MI][4], af1[MI][4];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) {
      moe80::ldsm4(af0[mi], aOff0 + rdOff + (uint32_t)(mi * 1024));
      moe80::ldsm4(af1[mi], (aOff0 ^ 32u) + rdOff + (uint32_t)(mi * 1024));
    }
#pragma unroll
    for (int nj = 0; nj < NJ; ++nj) {
      uint32_t bf0[4], bf1[4];
      moe80::ldsm4(bf0, bOff0 + rdOff + (uint32_t)(nj * 1024));
      moe80::ldsm4(bf1, (bOff0 ^ 32u) + rdOff + (uint32_t)(nj * 1024));
      const uint32_t sb0 = (tig == 0) ? (uint32_t)smScB[rdIdx][bScBase + nj * 16] : 0u;
      const uint32_t sb1 = (tig == 0) ? (uint32_t)smScB[rdIdx][bScBase + nj * 16 + 8] : 0u;
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        mmaMx8_1x(acc[mi][2 * nj],     af0[mi], bf0[0], bf0[1], saPack[mi] & 0xffu, sb0 & 0xffu);
        mmaMx8_1x(acc[mi][2 * nj + 1], af0[mi], bf0[2], bf0[3], saPack[mi] & 0xffu, sb1 & 0xffu);
        mmaMx8_1x(acc[mi][2 * nj],     af1[mi], bf1[0], bf1[1], saPack[mi] >> 8,    sb0 >> 8);
        mmaMx8_1x(acc[mi][2 * nj + 1], af1[mi], bf1[2], bf1[3], saPack[mi] >> 8,    sb1 >> 8);
      }
    }
    rdOff = nextOff(rdOff);
    rdIdx = (rdIdx + 1 == ST) ? 0 : rdIdx + 1;
  }
  moe80::cp_wait<0>(); __syncthreads();
  uint8_t* smQ = dynSmem;
  const int nKbOut = N >> 5;
  constexpr int NBLK32 = (NJ * 2) / 4;
#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
    const int rA = wm * (MI * 16) + mi * 16 + g, rB = rA + 8;
    const bool okA0 = (rows[rA] >= 0), okB0 = (rows[rB] >= 0);
    const size_t sA = sBase + (size_t)rA, sB = sBase + (size_t)rB;
#pragma unroll
    for (int blk = 0; blk < NBLK32; ++blk) {
      const int lcol0 = wn * (NJ * 16) + blk * 32, col0 = n0 + lcol0;
      uint32_t mua = 0u, mub = 0u;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int nj = blk * 4 + q;
        mua = max(mua, max(absBitsF32M(acc[mi][nj][0]), absBitsF32M(acc[mi][nj][1])));
        mub = max(mub, max(absBitsF32M(acc[mi][nj][2]), absBitsF32M(acc[mi][nj][3])));
      }
      mua = max(mua, __shfl_xor_sync(0xffffffffu, mua, 1)); mua = max(mua, __shfl_xor_sync(0xffffffffu, mua, 2));
      mub = max(mub, __shfl_xor_sync(0xffffffffu, mub, 1)); mub = max(mub, __shfl_xor_sync(0xffffffffu, mub, 2));
      const uint32_t ca = ue8m0OfM(__uint_as_float(mua)), cb = ue8m0OfM(__uint_as_float(mub));
      const float inva = ue8m0InvM(ca), invb = ue8m0InvM(cb);
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int nj = blk * 4 + q;
        uint16_t pa = 0u, pb = 0u;
        if (ca >= 1u && ca <= 253u) { __nv_fp8x2_e4m3 p2(make_float2(acc[mi][nj][0] * inva, acc[mi][nj][1] * inva)); pa = *reinterpret_cast<const uint16_t*>(&p2); }
        else if (ca == 0xFFu) pa = 0x7f7fu;
        if (cb >= 1u && cb <= 253u) { __nv_fp8x2_e4m3 p2(make_float2(acc[mi][nj][2] * invb, acc[mi][nj][3] * invb)); pb = *reinterpret_cast<const uint16_t*>(&p2); }
        else if (cb == 0xFFu) pb = 0x7f7fu;
        *reinterpret_cast<uint16_t*>(&smQ[rA * BN + lcol0 + q * 8 + tig * 2]) = pa;
        *reinterpret_cast<uint16_t*>(&smQ[rB * BN + lcol0 + q * 8 + tig * 2]) = pb;
      }
      if (okA0 && col0 < N && tig == 0) outSc[sA * (size_t)nKbOut + (size_t)(col0 >> 5)] = (uint8_t)ca;
      if (okB0 && col0 < N && tig == 0) outSc[sB * (size_t)nKbOut + (size_t)(col0 >> 5)] = (uint8_t)cb;
    }
  }
  __syncthreads();
  constexpr int VPR = BN / 16;
  for (int q = tid; q < BM * VPR; q += NTHR) {
    const int r = q / VPR, c = (q % VPR) * 16;
    if (rows[r] >= 0 && n0 + c < N) {
      *reinterpret_cast<uint4*>(outQ + (sBase + (size_t)r) * (size_t)N + (size_t)(n0 + c)) =
          *reinterpret_cast<const uint4*>(&smQ[r * BN + c]);
    }
  }
#else
  (void)Hb; (void)HbSc; (void)slotPos; (void)W3; (void)W3Sc;
  (void)wStride; (void)wsStride; (void)N; (void)K; (void)tileExpert; (void)nTiles;
  (void)outQ; (void)outSc; __trap();
#endif
}
#else
;
#endif

// FP16 Down-projection writing BF16 Yb (for isolated BF16-Yb ablation via LF_OFOLD_MOE120_MX8_USE_MX8=0).
template <int BM, int BN, int ST, bool TILE_X>
__global__ void __launch_bounds__((BM == 128) ? 256 : 128, (BM == 64 && BN == 128) ? 4 : 2)
groupedDown80Bf16K(const half* __restrict__ Hb, const int* __restrict__ slotPos,
                   const half* __restrict__ W3, long long wStride, int N, int K,
                   const int* __restrict__ tileExpert, const int* __restrict__ nTiles,
                   __nv_bfloat16* __restrict__ out) 
#if LF_OFOLD_OWN(9)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int NTHR = (BM == 128) ? 256 : 128;
  constexpr int NWARP = NTHR >> 5;
  constexpr int WM_WARPS = (BM == 128) ? 4 : 2;
  constexpr int WN_WARPS = NWARP / WM_WARPS;
  constexpr int MI = (BM / WM_WARPS) / 16;
  constexpr int NJ = (BN / WN_WARPS) / 16;
  constexpr int R_STEP = NTHR >> 2;
  constexpr int PA = BM / R_STEP, PB = BN / R_STEP, BK = 32;
  constexpr uint32_t SA_B = (uint32_t)(BM * BK * 2), SB_B = (uint32_t)(BN * BK * 2);
  constexpr uint32_t STAGE_B = SA_B + SB_B, RING_B = (uint32_t)ST * STAGE_B;
  const int n0 = (TILE_X ? (int)blockIdx.y : (int)blockIdx.x) * BN;
  const int tile = TILE_X ? (int)blockIdx.x : (int)blockIdx.y;
  if (tile >= *nTiles) return;
  const int e = tileExpert[tile];
  const half* w3 = W3 + (long long)e * wStride;
  extern __shared__ __align__(64) uint8_t dynSmem[];
  __shared__ __align__(16) half staticSmem[(BM == 128) ? 16 : (ST * (BM + BN) * BK)];
  half* stagePtr = (BM == 128) ? reinterpret_cast<half*>(dynSmem) : staticSmem;
  __nv_bfloat16* epiPtr = reinterpret_cast<__nv_bfloat16*>(stagePtr);
  __shared__ int rows[BM];
  const int tid = (int)threadIdx.x;
  if (tid < BM) rows[tid] = slotPos[(size_t)tile * (size_t)BM + (size_t)tid];
  __syncthreads();
  const int warp = tid >> 5, lane = tid & 31, wm = warp % WM_WARPS, wn = warp / WM_WARPS, kc = K >> 5;
  const uint32_t smBase = moe80::su32(stagePtr);
  const int c8 = (tid & 3) << 3, r0 = tid >> 2;
  const uint32_t dA0 = smBase + (uint32_t)(moe80::sw32(r0, c8) * 2);
  const uint32_t dB0 = smBase + SA_B + (uint32_t)(moe80::sw32(r0, c8) * 2);
  const half *gA[PA], *gB[PB]; bool okA[PA], okB[PB];
#pragma unroll
  for (int p = 0; p < PA; ++p) {
    const int lr = r0 + p * R_STEP; okA[p] = (rows[lr] >= 0);
    gA[p] = Hb + ((size_t)tile * (size_t)BM + (size_t)lr) * (size_t)K + c8;
  }
#pragma unroll
  for (int p = 0; p < PB; ++p) {
    const int n = n0 + r0 + p * R_STEP; okB[p] = (n < N);
    gB[p] = w3 + (size_t)(okB[p] ? n : 0) * (size_t)K + c8;
  }
  const int aRow0 = wm * (MI * 16) + (lane & 15), aCol = (lane >> 4) << 3;
  const int bRow0 = wn * (NJ * 16) + (lane & 7) + ((lane >> 4) << 3), bCol = ((lane >> 3) & 1) << 3;
  const uint32_t aOff0 = smBase + (uint32_t)(moe80::sw32(aRow0, aCol) * 2);
  const uint32_t aOff1 = smBase + (uint32_t)(moe80::sw32(aRow0, aCol + 16) * 2);
  const uint32_t bOff0 = smBase + SA_B + (uint32_t)(moe80::sw32(bRow0, bCol) * 2);
  const uint32_t bOff1 = smBase + SA_B + (uint32_t)(moe80::sw32(bRow0, bCol + 16) * 2);
  auto nextOff = [](uint32_t o) { o += STAGE_B; return (o == RING_B) ? 0u : o; };
  auto issue = [&](uint32_t stByte, int k) {
    const size_t kOff = (size_t)k * 32u;
#pragma unroll
    for (int p = 0; p < PA; ++p) moe80::cp16(dA0 + stByte + (uint32_t)(p * R_STEP * 64), gA[p] + kOff, okA[p]);
#pragma unroll
    for (int p = 0; p < PB; ++p) moe80::cp16(dB0 + stByte + (uint32_t)(p * R_STEP * 64), gB[p] + kOff, okB[p]);
  };
  float acc[MI][2 * NJ][4] = {};
  uint32_t wrOff = 0u, rdOff = 0u;
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) { if (s < kc) { issue(wrOff, s); wrOff = nextOff(wrOff); } moe80::cp_commit(); }
  auto step16 = [&](uint32_t aB, uint32_t bB) {
    uint32_t af[MI][4];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) moe80::ldsm4(af[mi], aB + (uint32_t)(mi * 1024));
#pragma unroll
    for (int nj = 0; nj < NJ; ++nj) {
      uint32_t bf[4]; moe80::ldsm4(bf, bB + (uint32_t)(nj * 1024));
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        moe80::mmaH(acc[mi][2 * nj],     af[mi], bf[0], bf[1]);
        moe80::mmaH(acc[mi][2 * nj + 1], af[mi], bf[2], bf[3]);
      }
    }
  };
#pragma unroll 1
  for (int k = 0; k < kc; ++k) {
    moe80::cp_wait<ST - 2>(); __syncthreads();
    if (k + ST - 1 < kc) { issue(wrOff, k + ST - 1); wrOff = nextOff(wrOff); }
    moe80::cp_commit();
    step16(aOff0 + rdOff, bOff0 + rdOff);
    step16(aOff1 + rdOff, bOff1 + rdOff);
    rdOff = nextOff(rdOff);
  }
  moe80::cp_wait<0>(); __syncthreads();
  const int g = lane >> 2, tig = lane & 3;
#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
    const int rA = wm * (MI * 16) + mi * 16 + g, rB = rA + 8;
#pragma unroll
    for (int nj = 0; nj < 2 * NJ; ++nj) {
      const int col = wn * (NJ * 16) + nj * 8 + tig * 2;
      *reinterpret_cast<__nv_bfloat162*>(&epiPtr[rA * BN + col]) = __floats2bfloat162_rn(acc[mi][nj][0], acc[mi][nj][1]);
      *reinterpret_cast<__nv_bfloat162*>(&epiPtr[rB * BN + col]) = __floats2bfloat162_rn(acc[mi][nj][2], acc[mi][nj][3]);
    }
  }
  __syncthreads();
  for (int q = tid; q < BM * (BN / 8); q += NTHR) {
    const int r = q / (BN / 8), c = (q % (BN / 8)) * 8;
    if (rows[r] >= 0 && n0 + c < N)
      *reinterpret_cast<uint4*>(out + ((size_t)tile * (size_t)BM + (size_t)r) * (size_t)N + (size_t)(n0 + c)) =
          *reinterpret_cast<const uint4*>(&epiPtr[r * BN + c]);
  }
#else
  (void)Hb; (void)slotPos; (void)W3; (void)wStride; (void)N; (void)K;
  (void)tileExpert; (void)nTiles; (void)out; __trap();
#endif
}
#else
;
#endif

// 100% deterministic fixed-order combine reading BF16 Yb (2x less traffic -> fits 96MB L2 on RTX 5090!).
template <bool USE_LDCS>
__global__ void __launch_bounds__(128, 4)
combine80Bf16TK(float* __restrict__ out, const __nv_bfloat16* __restrict__ Y,
                const int* __restrict__ posSlot, const float* __restrict__ wsel,
                const float* __restrict__ valid, size_t P, int C) 
#if LF_OFOLD_OWN(9)
{
  const int tid = (int)threadIdx.x, sl = tid & 31, localPos = tid >> 5;
  const size_t p = (size_t)blockIdx.x * 4u + (size_t)localPos;
  if (p >= P) return;
  const int c4Max = C >> 2;
  float4* out4 = reinterpret_cast<float4*>(out + p * (size_t)C);
  if (valid && valid[p] == 0.f) {
    const float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int c4 = sl; c4 < c4Max; c4 += 32) out4[c4] = z;
    return;
  }
  const int sLane = (sl < TOPK) ? posSlot[p * (size_t)TOPK + (size_t)sl] : -1;
  const float wLane = (sl < TOPK) ? wsel[p * (size_t)TOPK + (size_t)sl] : 0.f;
  int sArr[TOPK]; float wArr[TOPK];
#pragma unroll
  for (int k = 0; k < TOPK; ++k) {
    sArr[k] = __shfl_sync(0xffffffffu, sLane, k);
    wArr[k] = __shfl_sync(0xffffffffu, wLane, k);
  }
  const int c8Max = C >> 3;
  const uint4* y8 = reinterpret_cast<const uint4*>(Y);
  for (int c8 = sl; c8 < c8Max; c8 += 32) {
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
      const int s = sArr[k];
      if (s >= 0) {
        const float w = wArr[k];
        const uint4* ptr = y8 + (size_t)s * (size_t)c8Max + (size_t)c8;
        const uint4 raw = USE_LDCS ? __ldcs(ptr) : __ldg(ptr);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
        a0 += w * f0.x; a1 += w * f0.y; a2 += w * f1.x; a3 += w * f1.y;
        a4 += w * f2.x; a5 += w * f2.y; a6 += w * f3.x; a7 += w * f3.y;
      }
    }
    const float4 o0 = out4[c8 * 2], o1 = out4[c8 * 2 + 1];
    out4[c8 * 2]     = make_float4(o0.x + a0, o0.y + a1, o0.z + a2, o0.w + a3);
    out4[c8 * 2 + 1] = make_float4(o1.x + a4, o1.y + a5, o1.z + a6, o1.w + a7);
  }
}
#else
;
#endif
__global__ void __launch_bounds__(128, 4)
combine80Bf16K(float* __restrict__ out, const __nv_bfloat16* __restrict__ Y,
               const int* __restrict__ posSlot, const float* __restrict__ wsel,
               const float* __restrict__ valid, size_t P, int C) 
#if LF_OFOLD_OWN(9)
{
  const int tid = (int)threadIdx.x, sl = tid & 31, localPos = tid >> 5;
  const size_t p = (size_t)blockIdx.x * 4u + (size_t)localPos;
  if (p >= P) return;
  const int c4Max = C >> 2;
  float4* out4 = reinterpret_cast<float4*>(out + p * (size_t)C);
  if (valid && valid[p] == 0.f) {
    const float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int c4 = sl; c4 < c4Max; c4 += 32) out4[c4] = z;
    return;
  }
  const int sLane = (sl < TOPK) ? posSlot[p * (size_t)TOPK + (size_t)sl] : -1;
  const float wLane = (sl < TOPK) ? wsel[p * (size_t)TOPK + (size_t)sl] : 0.f;
  int sArr[TOPK]; float wArr[TOPK];
#pragma unroll
  for (int k = 0; k < TOPK; ++k) {
    sArr[k] = __shfl_sync(0xffffffffu, sLane, k);
    wArr[k] = __shfl_sync(0xffffffffu, wLane, k);
  }
  const int c8Max = C >> 3;
  const uint4* y8 = reinterpret_cast<const uint4*>(Y);
  for (int c8 = sl; c8 < c8Max; c8 += 32) {
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
      const int s = sArr[k];
      if (s >= 0) {
        const float w = wArr[k];
        const uint4 raw = __ldg(y8 + (size_t)s * (size_t)c8Max + (size_t)c8);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
        a0 += w * f0.x; a1 += w * f0.y; a2 += w * f1.x; a3 += w * f1.y;
        a4 += w * f2.x; a5 += w * f2.y; a6 += w * f3.x; a7 += w * f3.y;
      }
    }
    const float4 o0 = out4[c8 * 2], o1 = out4[c8 * 2 + 1];
    out4[c8 * 2]     = make_float4(o0.x + a0, o0.y + a1, o0.z + a2, o0.w + a3);
    out4[c8 * 2 + 1] = make_float4(o1.x + a4, o1.y + a5, o1.z + a6, o1.w + a7);
  }
}
#else
;
#endif

// 100% deterministic fixed-order combine reading MXFP8 Yb (64.9 MB < 96 MB L2 at P=16384, C=512!).
__global__ void __launch_bounds__(128, 4)
combine80Mx8K(float* __restrict__ out, const uint8_t* __restrict__ Yq, const uint8_t* __restrict__ Ysc,
              const int* __restrict__ posSlot, const float* __restrict__ wsel,
              const float* __restrict__ valid, size_t P, int C) 
#if LF_OFOLD_OWN(9)
{
  const int tid = (int)threadIdx.x, sl = tid & 31, localPos = tid >> 5;
  const size_t p = (size_t)blockIdx.x * 4u + (size_t)localPos;
  if (p >= P) return;
  const int c4Max = C >> 2;
  float4* out4 = reinterpret_cast<float4*>(out + p * (size_t)C);
  if (valid && valid[p] == 0.f) {
    const float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int c4 = sl; c4 < c4Max; c4 += 32) out4[c4] = z;
    return;
  }
  const int sLane = (sl < TOPK) ? posSlot[p * (size_t)TOPK + (size_t)sl] : -1;
  const float wLane = (sl < TOPK) ? wsel[p * (size_t)TOPK + (size_t)sl] : 0.f;
  int sArr[TOPK]; float wArr[TOPK];
#pragma unroll
  for (int k = 0; k < TOPK; ++k) {
    sArr[k] = __shfl_sync(0xffffffffu, sLane, k);
    wArr[k] = __shfl_sync(0xffffffffu, wLane, k);
  }
  const int c16Max = C >> 4;
  const int nKb = C >> 5;
  const uint4* y16 = reinterpret_cast<const uint4*>(Yq);
  for (int c16 = sl; c16 < c16Max; c16 += 32) {
    float a[16] = {};
    const int kb = c16 >> 1;
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
      const int s = sArr[k];
      if (s >= 0) {
        const float ws = wArr[k] * ue8m0DecM((uint32_t)__ldcs(Ysc + (size_t)s * (size_t)nKb + (size_t)kb));
        const uint4 raw = __ldcs(y16 + (size_t)s * (size_t)c16Max + (size_t)c16);
        const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const uint16_t lo = (uint16_t)words[i], hi = (uint16_t)(words[i] >> 16);
          const float2 f0 = (float2)(*reinterpret_cast<const __nv_fp8x2_e4m3*>(&lo));
          const float2 f1 = (float2)(*reinterpret_cast<const __nv_fp8x2_e4m3*>(&hi));
          a[i * 4 + 0] += ws * f0.x; a[i * 4 + 1] += ws * f0.y;
          a[i * 4 + 2] += ws * f1.x; a[i * 4 + 3] += ws * f1.y;
        }
      }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float4 o = out4[c16 * 4 + i];
      out4[c16 * 4 + i] = make_float4(o.x + a[i * 4 + 0], o.y + a[i * 4 + 1], o.z + a[i * 4 + 2], o.w + a[i * 4 + 3]);
    }
  }
}
#else
;
#endif

// Both sm_120 targets report binaryVersion 120. Only the device pass
// with the MXFP8 instructions sets the probe's 32-thread launch bound.
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) && OFOLD_MOE120_PTX_OK
__global__ void __launch_bounds__(32) moe120Sm120aProbeK() 
#if LF_OFOLD_OWN(9)
{}
#else
;
#endif
#else
__global__ void moe120Sm120aProbeK() 
#if LF_OFOLD_OWN(9)
{}
#else
;
#endif
#endif

inline bool probeSm120aBuild() {
  cudaFuncAttributes pa{};
  if (cudaFuncGetAttributes(&pa, moe120Sm120aProbeK) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return pa.maxThreadsPerBlock == 32 && pa.ptxVersion >= 120 && pa.binaryVersion >= 120;
}

template <class K>
inline bool probeKernel120(K k, const cudaDeviceProp& pr, int minThreads, int dynSmemBytes, int minVer) {
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, k) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  if (a.ptxVersion < minVer || a.binaryVersion < minVer) return false;
  // Also decline individual stub kernels, including entries in the BF16-only arm.
  if (a.numRegs <= 4 || a.maxThreadsPerBlock < minThreads) return false;
  if (a.sharedSizeBytes + (size_t)dynSmemBytes > (size_t)pr.sharedMemPerBlockOptin) return false;
  if (dynSmemBytes > 0) {
    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, dynSmemBytes) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
  }
  return true;
}

struct WPack { uint8_t* q = nullptr; uint8_t* sc = nullptr; size_t rows = 0; int K = 0; bool ok = false; };
struct State {
  std::map<std::tuple<const half*, size_t, int>, WPack> wCache;
  int boundDev = -1;
  int devOk = 0;
  bool hooked = false;
  void clear() {
    for (auto& kv : wCache) {
      if (kv.second.q) CK(lfFree(kv.second.q));
      if (kv.second.sc) CK(lfFree(kv.second.sc));
    }
    wCache.clear();
    devOk = 0;
    boundDev = -1;
  }
  bool ready() {
    if (!enabled()) return false;
    int dev = 0;
    CK(cudaGetDevice(&dev));
    if (dev != boundDev) {
      if (capturingNow()) return false;
      clear();
      boundDev = dev;
    }
    if (devOk != 0) return devOk > 0;
    if (capturingNow()) return false;
    cudaDeviceProp pr{};
    CK(cudaGetDeviceProperties(&pr, dev));
    if (!(pr.major == 12 && pr.minor == 0)) { devOk = -1; return false; }
    // Verify loaded cubin/PTX capabilities and configure dynamic shared memory outside capture.
#if LF_OFOLD_MOE120_MX8_USE_MX8
    const bool ok =
        probeSm120aBuild() &&
        probeKernel120(quantRowHalfPlainVec8ToMx8K, pr, 256, 0, 80) &&
        probeKernel120(routeAndPrep120Mx8K<16>, pr, 128, 0, 80) &&
        probeKernel120(routeAndPrep120Mx8K<32>, pr, 128, 0, 80) &&
        probeKernel120(groupedUp120Mx8K<64, 128, 2, 2, false, true,  true>,  pr, 256, 2 * 20480, 120) &&
        probeKernel120(groupedUp120Mx8K<64, 128, 2, 2, false, false, true>,  pr, 256, 2 * 20480, 120) &&
        probeKernel120(groupedUp120Mx8K<64, 128, 2, 2, true,  false, true>,  pr, 256, 2 * 20480, 120) &&
        probeKernel120(groupedUp120Mx8K<128, 64, 3, 2, false, false, false>, pr, 256, 3 * 16384, 120) &&
        probeKernel120(groupedUp120Mx8K<64,  64, 3, 4, false, false, true>,  pr, 128, 3 * 12288, 120) &&
        probeKernel120(groupedUp120Mx8K<64,  64, 3, 4, true,  false, true>,  pr, 128, 3 * 12288, 120) &&
        probeKernel120(groupedDown120Mx8K<64, 128, 3, 3, false, true,  true,  true>,  pr, 128, 3 * 12288, 120) &&
        probeKernel120(groupedDown120Mx8K<64, 128, 3, 3, false, false, true,  true>,  pr, 128, 3 * 12288, 120) &&
        probeKernel120(groupedDown120Mx8K<64, 128, 3, 3, true,  false, true,  false>, pr, 128, 3 * 12288, 120) &&
#if LF_OFOLD_MOE120_MX8_R2
        probeKernel120(groupedUp120Mx8K<128, 64, 2, 2, false, false, true>, pr, 256, 2 * 16384, 120) &&
        probeKernel120(groupedDown120Mx8K<64, 128, 2, 3, false, true,  false, true>, pr, 128, 2 * 12288, 120) &&
        probeKernel120(groupedDown120Mx8K<64, 128, 2, 3, false, false, false, true>, pr, 128, 2 * 12288, 120) &&
        probeKernel120(groupedDown120Mx8Y8K<64, 128, 2, 3, true,  false>, pr, 128, 2 * 12288, 120) &&
        probeKernel120(groupedDown120Mx8Y8K<64, 128, 2, 3, false, false>, pr, 128, 2 * 12288, 120) &&
        probeKernel120(combine80Bf16TK<true>, pr, 128, 0, 80) &&
        probeKernel120(combine80Mx8K, pr, 128, 0, 80) &&
#endif
        probeKernel120(combine80Bf16K, pr, 128, 0, 80) &&
        probeKernel120(moe80::scan80V2K, pr, 256, 0, 80) &&
        probeKernel120(moe80::assign80K, pr, 128, 0, 80);
#else
    const bool ok =
        moe80::ready80() &&
        probeKernel120(moe80::routeAndPrep80TcK<16, false>, pr, 128, 0, 80) &&
        probeKernel120(moe80::routeAndPrep80TcK<32, false>, pr, 128, 0, 80) &&
        probeKernel120(moe80::scan80V2K, pr, 256, 0, 80) &&
        probeKernel120(moe80::assign80K, pr, 128, 0, 80) &&
        probeKernel120(moe80::groupedUp80V3K<128, 64, 3, true>,  pr, 256, 49152, 80) &&
        probeKernel120(moe80::groupedUp80V3K<64,  64, 3, true>,  pr, 128, 0, 80) &&
        probeKernel120(moe80::groupedUp80V3K<32,  64, 3, true>,  pr, 128, 0, 80) &&
        probeKernel120(moe80::groupedUp80V3K<16,  32, 3, true>,  pr, 64,  0, 80) &&
        probeKernel120(moe80::groupedUp80V3K<128, 64, 3, false>, pr, 256, 49152, 80) &&
        probeKernel120(moe80::groupedUp80V3K<64,  64, 3, false>, pr, 128, 0, 80) &&
        probeKernel120(groupedDown80Bf16K<128, 128, 3, false>, pr, 256, 49152, 80) &&
        probeKernel120(groupedDown80Bf16K<128, 128, 3, true>,  pr, 256, 49152, 80) &&
        probeKernel120(groupedDown80Bf16K<64,  128, 3, true>,  pr, 128, 0, 80) &&
        probeKernel120(combine80Bf16K, pr, 128, 0, 80);
#endif
    if (!ok) { devOk = -1; return false; }
    if (!hooked) { FORGET_HOOKS.push_back([this] { this->clear(); }); hooked = true; }
    devOk = 1;
    return true;
  }
  const WPack* getWeight(const half* wH, size_t rows, int K) {
    auto key = std::make_tuple(wH, rows, K);
    auto it = wCache.find(key);
    if (it != wCache.end()) return it->second.ok ? &it->second : nullptr;
    if (capturingNow() || !wH || (K & 31) != 0 || (((uintptr_t)wH & 15u) != 0)) return nullptr;
    WPack wp{}; wp.rows = rows; wp.K = K;
    const size_t qBytes = rows * (size_t)K;
    const size_t sBytes = rows * (size_t)(K >> 5);
    cudaError_t e1 = keptMalloc(&wp.q, qBytes);
    cudaError_t e2 = (e1 == cudaSuccess) ? keptMalloc(&wp.sc, sBytes) : e1;
    if (e1 != cudaSuccess || e2 != cudaSuccess) {
      (void)cudaGetLastError();
      if (wp.q) CK(lfFree(wp.q));
      if (wp.sc) CK(lfFree(wp.sc));
      return nullptr;
    }
    quantRowHalfPlainVec8ToMx8K<<<(unsigned)((rows + 7u) / 8u), 256, 0, STREAM>>>(wH, wp.q, wp.sc, rows, K);
    wp.ok = true;
    it = wCache.emplace(key, wp).first;
    return &it->second;
  }
};
inline State& st() { static LF_TLS State s; return s; }

// The page cap limits the request. Acquire the four scratch buffers
// before routing the first row. A capture miss still propagates to the graph
// owner, while a refused eager allocation leaves the ordinary MoE path usable.
template <class T> struct PageBuffer {
  T* p;
  explicit PageBuffer(size_t count) : p(tmp<T>(count, true)) {}
  PageBuffer(const PageBuffer&) = delete;
  PageBuffer& operator=(const PageBuffer&) = delete;
  ~PageBuffer() { fr(p); }
};

#if LF_OFOLD_TRI_ROUTE_FUSE
struct PreRoute120 {
  int* sel = nullptr;
  float* wsel = nullptr;
  int* counts = nullptr;
  uint8_t* xQ = nullptr;
  uint8_t* xSc = nullptr;
  size_t page = 0;
  int qMode = 0;  // 0 = MXFP8 (C, C/32), 1 = NVFP4 (C/2, C/16)
  const half* wRouterH = nullptr;
  const float* rbias = nullptr;
  const float* gbias = nullptr;
};
inline bool validPreRoute120(const PreRoute120* pre) {
  return pre && pre->sel && pre->wsel && pre->counts && pre->xQ && pre->xSc &&
         pre->page > 0u && pre->page <= 16384u && (pre->page & 127u) == 0u;
}
#endif

#include "ofold_moe120_nv4.cuh"

inline bool moeSwiglu120(const L& ff, const float* x, float* out, size_t P, int C, int Hd,
                         const Wp& w1, const Wp& w2, const Wp& w3, const int* groups, const float* valid
#if LF_OFOLD_TRI_ROUTE_FUSE
                         , const PreRoute120* pre = nullptr
#endif
                         ) {
  if (EXACT || skip() || !groups || !st().ready()) return false;
#if LF_OFOLD_TRI_ROUTE_FUSE
  if (pre && !validPreRoute120(pre)) return false;
#endif
#if defined(LF_OFOLD_MOE120_NV4_MODE) && LF_OFOLD_MOE120_NV4_MODE > 0 && LF_OFOLD_MOE120_MX8_USE_MX8 && OFOLD_MOE120_PTX_OK
#if LF_OFOLD_TRI_ROUTE_FUSE
  if (moeSwiglu120Nv4(ff, x, out, P, C, Hd, w1, w2, w3, groups, valid, pre)) return true;
  if (pre && pre->qMode == 1) lfFailJob("ofold: pre-routed NVFP4 moeSwiglu120Nv4 declined unexpectedly");
#else
  if (moeSwiglu120Nv4(ff, x, out, P, C, Hd, w1, w2, w3, groups, valid)) return true;
#endif
#endif
  if ((C % 128) != 0 || (Hd % 64) != 0 || C < 128 || Hd < 64) return false;
#if LF_OFOLD_TRI_ROUTE_FUSE
  if (pre && pre->qMode != 0) return false;
  if ((!pre && !x) || (((uintptr_t)(pre ? reinterpret_cast<const void*>(pre->xQ) : reinterpret_cast<const void*>(x)) | (uintptr_t)out) & 15u) != 0) return false;
#else
  if ((((uintptr_t)x | (uintptr_t)out) & 15u) != 0) return false;
#endif
  const L se = ff.sub("shared_expert");
  const Wp sw1 = se("gate_projection/weight");
  const Wp sw2 = se("value_projection/weight");
  const Wp sw3 = se("output_projection/weight");
  const Wp wRouter = ff("router/weight");
  const Wp rbW = ff("routing_bias"), gbW = ff("global_routing_bias");
  if (!w1.h || !w2.h || !w3.h || !sw1.h || !sw2.h || !sw3.h || !wRouter.h || !rbW.f || !gbW.f) return false;
  if ((((uintptr_t)wRouter.h | (uintptr_t)rbW.f | (uintptr_t)gbW.f) & 15u) != 0) return false;

  const int bm0 = moe80::chooseBM80(std::min<size_t>(P, 16384u), C, Hd);
  if (bm0 != 64 && bm0 != 128) return false;

#if LF_OFOLD_MOE120_MX8_USE_MX8
  const WPack* pw1 = st().getWeight(w1.h, (size_t)NE * (size_t)Hd, C);
  const WPack* pw2 = st().getWeight(w2.h, (size_t)NE * (size_t)Hd, C);
  const WPack* pw3 = st().getWeight(w3.h, (size_t)NE * (size_t)C, Hd);
  const WPack* psw1 = st().getWeight(sw1.h, (size_t)Hd, C);
  const WPack* psw2 = st().getWeight(sw2.h, (size_t)Hd, C);
  const WPack* psw3 = st().getWeight(sw3.h, (size_t)C, Hd);
  if (!pw1 || !pw2 || !pw3 || !psw1 || !psw2 || !psw3) return false;

  const size_t cap = (size_t)192 << 20;
  const size_t fixed = 8192 + (size_t)(NE + 1) * 128 * (4 + 2 * (size_t)C + (size_t)Hd + (size_t)(Hd >> 5));
  const size_t perRow = 4 * (2 * (size_t)TOPK + 1) + 4 * (size_t)TOPK
                      + (size_t)C + (size_t)(C >> 5)
                      + (size_t)TOPK * (2 * (size_t)C + (size_t)Hd + (size_t)(Hd >> 5));
  if (fixed >= cap || perRow > cap - fixed) return false;
#if LF_OFOLD_MOE120_MX8_R2 && LF_OFOLD_MOE120_MX8_L2_PAGE && !LF_OFOLD_MOE120_MX8_YB_MODE
  const size_t maxPgYb = std::max<size_t>(4096u, ((size_t)76 << 20) / ((size_t)TOPK * (size_t)C * 2u));
  const size_t calcPage = std::max<size_t>(1, std::min<size_t>(P, std::min<size_t>(maxPgYb, std::min<size_t>(16384u, (cap - fixed) / perRow))));
#else
  const size_t calcPage = std::max<size_t>(1, std::min<size_t>(P, std::min<size_t>(16384u, (cap - fixed) / perRow)));
#endif
#if LF_OFOLD_TRI_ROUTE_FUSE
  const size_t page = pre ? pre->page : calcPage;
#else
  const size_t page = calcPage;
#endif
  const int maxBm = (moe80::chooseBM80(page, C, Hd) == 128) ? 128 : 64;
  const size_t maxSlots = ((page * TOPK + (size_t)NE * maxBm + maxBm - 1u) / maxBm) * maxBm;
  const size_t maxTileCap = (page * TOPK + (size_t)NE * 16 + 15u) / 16u;
  auto align64 = [](size_t n) -> size_t { return (n + 63u) & ~size_t(63u); };
  const size_t nMeta = align64((size_t)(3 * NE + 1) + maxTileCap);
#if LF_OFOLD_TRI_ROUTE_FUSE
  const size_t nSel = pre ? 0u : align64(page * TOPK);
#else
  const size_t nSel = align64(page * TOPK);
#endif
  const size_t nSlots = align64(maxSlots);
  PageBuffer<int> iBufPage(nMeta + nSel + nSlots);
  int* iBuf = iBufPage.p;
  if (!iBuf) return false;
  int* meta = iBuf; int* sel = meta + nMeta; int* slotPos = sel + nSel;
  int *counts = meta, *offset = meta + NE, *cursor = meta + 2 * NE, *nTiles = meta + 3 * NE, *tileExpert = meta + 3 * NE + 1;
#if LF_OFOLD_TRI_ROUTE_FUSE
  PageBuffer<float> wselPage(pre ? 0u : align64(page * TOPK));
  float* wsel = pre ? nullptr : wselPage.p;
  if (!pre && !wsel) return false;
#else
  PageBuffer<float> wselPage(align64(page * TOPK));
  float* wsel = wselPage.p;
  if (!wsel) return false;
#endif
#if LF_OFOLD_MOE120_MX8_R2 && LF_OFOLD_MOE120_MX8_YB_MODE
  const size_t nYbq = align64(maxSlots * (size_t)C);
  const size_t nYbsc = align64(maxSlots * (size_t)(C >> 5));
  PageBuffer<uint8_t> yBufPage(nYbq + nYbsc);
  uint8_t* yBuf = yBufPage.p;
  if (!yBuf) return false;
  uint8_t* YbQ = yBuf; uint8_t* YbSc = yBuf + nYbq;
#else
  PageBuffer<__nv_bfloat16> YbPage(align64(maxSlots * (size_t)C));
  __nv_bfloat16* Yb = YbPage.p;
  if (!Yb) return false;
#endif
#if LF_OFOLD_TRI_ROUTE_FUSE
  const size_t nXq = pre ? 0u : align64(page * (size_t)C);
  const size_t nXsc = pre ? 0u : align64(page * (size_t)(C >> 5));
#else
  const size_t nXq = align64(page * (size_t)C);
  const size_t nXsc = align64(page * (size_t)(C >> 5));
#endif
  const size_t hbRows = std::max(maxSlots, (page + 63u) & ~size_t(63u));
  const size_t nHbq = align64(hbRows * (size_t)Hd);
  const size_t nHbsc = align64(hbRows * (size_t)(Hd >> 5));
  PageBuffer<uint8_t> qBufPage(nXq + nXsc + nHbq + nHbsc);
  uint8_t* qBuf = qBufPage.p;
  if (!qBuf) return false;
  uint8_t* xQ = qBuf; uint8_t* xSc = xQ + nXq; uint8_t* HbQ = xSc + nXsc; uint8_t* HbSc = HbQ + nHbq;

  for (size_t p0 = 0; p0 < P; p0 += page) {
    const size_t np = std::min(page, P - p0);
    float* op = out + p0 * (size_t)C;
    const float* vp = valid ? valid + p0 : nullptr;
    const int bm = (moe80::chooseBM80(np, C, Hd) == 128) ? 128 : 64;
    const unsigned tiles = (unsigned)((np * TOPK + (size_t)NE * bm) / bm);
#if LF_OFOLD_TRI_ROUTE_FUSE
    if (pre) {
      const size_t subIdx = p0 / page;
      counts = pre->counts + subIdx * (size_t)NE;
      sel = pre->sel + p0 * (size_t)TOPK;
      wsel = pre->wsel + p0 * (size_t)TOPK;
      xQ = pre->xQ + p0 * (size_t)C;
      xSc = pre->xSc + p0 * (size_t)(C >> 5);
    } else
#endif
    {
      const float* xp = x + p0 * (size_t)C;
      zero(counts, NE * 4);
#if LF_OFOLD_MOE120_MX8_R2
      if (np < 4096u) {
        routeAndPrep120Mx8K<16><<<blocks(np, 16), 128, 0, STREAM>>>(
            xp, wRouter.h, groups + p0, vp, rbW.f, gbW.f,
            sel, wsel, counts, xQ, xSc, np, C);
      } else {
        routeAndPrep120Mx8K<32><<<blocks(np, 32), 128, 0, STREAM>>>(
            xp, wRouter.h, groups + p0, vp, rbW.f, gbW.f,
            sel, wsel, counts, xQ, xSc, np, C);
      }
#else
      if (np <= 8192u) {
        routeAndPrep120Mx8K<16><<<blocks(np, 16), 128, 0, STREAM>>>(
            xp, wRouter.h, groups + p0, vp, rbW.f, gbW.f,
            sel, wsel, counts, xQ, xSc, np, C);
      } else {
        routeAndPrep120Mx8K<32><<<blocks(np, 32), 128, 0, STREAM>>>(
            xp, wRouter.h, groups + p0, vp, rbW.f, gbW.f,
            sel, wsel, counts, xQ, xSc, np, C);
      }
#endif
    }
    moe80::scan80V2K<<<1, 256, 0, STREAM>>>(counts, offset, cursor, tileExpert, nTiles, slotPos, moe80::bmShiftOf(bm));
    moe80::assign80K<<<blocks(np * TOPK, 128), 128, 0, STREAM>>>(sel, offset, cursor, slotPos, (uint32_t)(np * TOPK));

    // Shared expert (MXFP8 up + MXFP8 down -> FP32 op)
    const unsigned sTiles = (unsigned)((np + 63u) / 64u);
    if ((Hd % 128) == 0) {
      groupedUp120Mx8K<64, 128, 2, 2, true, false, true><<<dim3(sTiles, (unsigned)(Hd / 128)), 256, 2 * 20480, STREAM>>>(
          xQ, xSc, nullptr, psw1->q, psw1->sc, psw2->q, psw2->sc, 0, 0, Hd, C, nullptr, nullptr, np, HbQ, HbSc);
    } else {
      groupedUp120Mx8K<64, 64, 3, 4, true, false, true><<<dim3(sTiles, (unsigned)(Hd / 64)), 128, 3 * 12288, STREAM>>>(
          xQ, xSc, nullptr, psw1->q, psw1->sc, psw2->q, psw2->sc, 0, 0, Hd, C, nullptr, nullptr, np, HbQ, HbSc);
    }
    groupedDown120Mx8K<64, 128, 3, 3, true, false, true, false><<<dim3(sTiles, (unsigned)(C / 128)), 128, 3 * 12288, STREAM>>>(
        HbQ, HbSc, nullptr, psw3->q, psw3->sc, 0, 0, C, Hd, nullptr, nullptr, np, op);

    // Routed experts (MXFP8 up -> MXFP8 down -> BF16/MXFP8 Yb -> deterministic FP32 combine)
    const long long wUpSt = (long long)Hd * C, wsUpSt = (long long)Hd * (C >> 5);
    const long long wDnSt = (long long)C * Hd, wsDnSt = (long long)C * (Hd >> 5);
#if LF_OFOLD_MOE120_MX8_R2
    if (bm == 128) {
      groupedUp120Mx8K<128, 64, 2, 2, false, false, true><<<dim3(tiles, (unsigned)(Hd / 64)), 256, 2 * 16384, STREAM>>>(
          xQ, xSc, slotPos, pw1->q, pw1->sc, pw2->q, pw2->sc, wUpSt, wsUpSt, Hd, C, tileExpert, nTiles, 0, HbQ, HbSc);
#if LF_OFOLD_MOE120_MX8_YB_MODE
      groupedDown120Mx8Y8K<64, 128, 2, 3, true, false><<<dim3((unsigned)(C / 128), tiles * 2u), 128, 2 * 12288, STREAM>>>(
          HbQ, HbSc, slotPos, pw3->q, pw3->sc, wDnSt, wsDnSt, C, Hd, tileExpert, nTiles, YbQ, YbSc);
#else
      groupedDown120Mx8K<64, 128, 2, 3, false, true, false, true><<<dim3((unsigned)(C / 128), tiles * 2u), 128, 2 * 12288, STREAM>>>(
          HbQ, HbSc, slotPos, pw3->q, pw3->sc, wDnSt, wsDnSt, C, Hd, tileExpert, nTiles, 0, Yb);
#endif
    } else {
      if ((Hd % 128) == 0) {
        groupedUp120Mx8K<64, 128, 2, 2, false, false, true><<<dim3(tiles, (unsigned)(Hd / 128)), 256, 2 * 20480, STREAM>>>(
            xQ, xSc, slotPos, pw1->q, pw1->sc, pw2->q, pw2->sc, wUpSt, wsUpSt, Hd, C, tileExpert, nTiles, 0, HbQ, HbSc);
      } else {
        groupedUp120Mx8K<64, 64, 3, 4, false, false, true><<<dim3(tiles, (unsigned)(Hd / 64)), 128, 3 * 12288, STREAM>>>(
            xQ, xSc, slotPos, pw1->q, pw1->sc, pw2->q, pw2->sc, wUpSt, wsUpSt, Hd, C, tileExpert, nTiles, 0, HbQ, HbSc);
      }
#if LF_OFOLD_MOE120_MX8_YB_MODE
      groupedDown120Mx8Y8K<64, 128, 2, 3, false, false><<<dim3((unsigned)(C / 128), tiles), 128, 2 * 12288, STREAM>>>(
          HbQ, HbSc, slotPos, pw3->q, pw3->sc, wDnSt, wsDnSt, C, Hd, tileExpert, nTiles, YbQ, YbSc);
#else
      groupedDown120Mx8K<64, 128, 2, 3, false, false, false, true><<<dim3((unsigned)(C / 128), tiles), 128, 2 * 12288, STREAM>>>(
          HbQ, HbSc, slotPos, pw3->q, pw3->sc, wDnSt, wsDnSt, C, Hd, tileExpert, nTiles, 0, Yb);
#endif
    }
#if LF_OFOLD_MOE120_MX8_YB_MODE
    combine80Mx8K<<<blocks(np, 4), 128, 0, STREAM>>>(op, YbQ, YbSc, sel, wsel, vp, np, C);
#else
    combine80Bf16TK<true><<<blocks(np, 4), 128, 0, STREAM>>>(op, Yb, sel, wsel, vp, np, C);
#endif
#else
    if (bm == 128) {
      if ((Hd % 128) == 0) {
        groupedUp120Mx8K<64, 128, 2, 2, false, true, true><<<dim3(tiles * 2u, (unsigned)(Hd / 128)), 256, 2 * 20480, STREAM>>>(
            xQ, xSc, slotPos, pw1->q, pw1->sc, pw2->q, pw2->sc, wUpSt, wsUpSt, Hd, C, tileExpert, nTiles, 0, HbQ, HbSc);
      } else {
        groupedUp120Mx8K<128, 64, 3, 2, false, false, false><<<dim3((unsigned)(Hd / 64), tiles), 256, 3 * 16384, STREAM>>>(
            xQ, xSc, slotPos, pw1->q, pw1->sc, pw2->q, pw2->sc, wUpSt, wsUpSt, Hd, C, tileExpert, nTiles, 0, HbQ, HbSc);
      }
      groupedDown120Mx8K<64, 128, 3, 3, false, true, true, true><<<dim3(tiles * 2u, (unsigned)(C / 128)), 128, 3 * 12288, STREAM>>>(
          HbQ, HbSc, slotPos, pw3->q, pw3->sc, wDnSt, wsDnSt, C, Hd, tileExpert, nTiles, 0, Yb);
    } else {
      if ((Hd % 128) == 0) {
        groupedUp120Mx8K<64, 128, 2, 2, false, false, true><<<dim3(tiles, (unsigned)(Hd / 128)), 256, 2 * 20480, STREAM>>>(
            xQ, xSc, slotPos, pw1->q, pw1->sc, pw2->q, pw2->sc, wUpSt, wsUpSt, Hd, C, tileExpert, nTiles, 0, HbQ, HbSc);
      } else {
        groupedUp120Mx8K<64, 64, 3, 4, false, false, true><<<dim3(tiles, (unsigned)(Hd / 64)), 128, 3 * 12288, STREAM>>>(
            xQ, xSc, slotPos, pw1->q, pw1->sc, pw2->q, pw2->sc, wUpSt, wsUpSt, Hd, C, tileExpert, nTiles, 0, HbQ, HbSc);
      }
      groupedDown120Mx8K<64, 128, 3, 3, false, false, true, true><<<dim3(tiles, (unsigned)(C / 128)), 128, 3 * 12288, STREAM>>>(
          HbQ, HbSc, slotPos, pw3->q, pw3->sc, wDnSt, wsDnSt, C, Hd, tileExpert, nTiles, 0, Yb);
    }
    combine80Bf16K<<<blocks(np, 4), 128, 0, STREAM>>>(op, Yb, sel, wsel, vp, np, C);
#endif
  }
  return true;
#else
  // Isolated BF16-Yb-only ablation: stock FP16 routeAndPrep + groupedUp80V3K + BF16 groupedDown80Bf16K + combine80Bf16K.
  const size_t cap = (size_t)192 << 20;
  const size_t fixed = 8192 + (size_t)(NE + 1) * 128 * (4 + 2 * (size_t)C + 2 * (size_t)Hd);
  const size_t perRow = 4 * (2 * (size_t)TOPK + 1) + 4 * (size_t)TOPK
                      + 2 * ((size_t)C + (size_t)TOPK * ((size_t)C + (size_t)Hd));
  if (fixed >= cap || perRow > cap - fixed) return false;
  const size_t page = std::max<size_t>(1, std::min<size_t>(P, std::min<size_t>(16384u, (cap - fixed) / perRow)));
  const int maxBm = (moe80::chooseBM80(page, C, Hd) == 128) ? 128 : 64;
  const size_t maxSlots = ((page * TOPK + (size_t)NE * maxBm + maxBm - 1u) / maxBm) * maxBm;
  const size_t maxTileCap = (page * TOPK + (size_t)NE * 16 + 15u) / 16u;
  auto align64 = [](size_t n) -> size_t { return (n + 63u) & ~size_t(63u); };
  const size_t nMeta = align64((size_t)(3 * NE + 1) + maxTileCap);
  const size_t nSel = align64(page * TOPK);
  const size_t nSlots = align64(maxSlots);
  PageBuffer<int> iBufPage(nMeta + nSel + nSlots);
  int* iBuf = iBufPage.p;
  if (!iBuf) return false;
  int* meta = iBuf; int* sel = meta + nMeta; int* slotPos = sel + nSel;
  int *counts = meta, *offset = meta + NE, *cursor = meta + 2 * NE, *nTiles = meta + 3 * NE, *tileExpert = meta + 3 * NE + 1;
  PageBuffer<float> wselPage(align64(page * TOPK));
  float* wsel = wselPage.p;
  if (!wsel) return false;
  PageBuffer<__nv_bfloat16> YbPage(align64(maxSlots * (size_t)C));
  __nv_bfloat16* Yb = YbPage.p;
  if (!Yb) return false;
  const size_t nXph = align64(page * (size_t)C);
  const size_t hbElems = align64(std::max(page * (size_t)Hd, maxSlots * (size_t)Hd));
  PageBuffer<half> hBufPage(nXph + hbElems);
  half* hBuf = hBufPage.p;
  if (!hBuf) return false;
  half* xph = hBuf; half* Hb = xph + nXph;
  for (size_t p0 = 0; p0 < P; p0 += page) {
    const size_t np = std::min(page, P - p0);
    const float* xp = x + p0 * (size_t)C;
    float* op = out + p0 * (size_t)C;
    const float* vp = valid ? valid + p0 : nullptr;
    const int bm = (moe80::chooseBM80(np, C, Hd) == 128) ? 128 : 64;
    const unsigned tiles = (unsigned)((np * TOPK + (size_t)NE * bm) / bm);
    zero(counts, NE * 4);
    if (np <= 8192u) {
      moe80::routeAndPrep80TcK<16, false><<<blocks(np, 16), 128, 0, STREAM>>>(
          xp, wRouter.h, groups + p0, vp, rbW.f, gbW.f,
          sel, wsel, counts, xph, nullptr, nullptr, np, C);
    } else {
      moe80::routeAndPrep80TcK<32, false><<<blocks(np, 32), 128, 0, STREAM>>>(
          xp, wRouter.h, groups + p0, vp, rbW.f, gbW.f,
          sel, wsel, counts, xph, nullptr, nullptr, np, C);
    }
    moe80::scan80V2K<<<1, 256, 0, STREAM>>>(counts, offset, cursor, tileExpert, nTiles, slotPos, moe80::bmShiftOf(bm));
    moe80::assign80K<<<blocks(np * TOPK, 128), 128, 0, STREAM>>>(sel, offset, cursor, slotPos, (uint32_t)(np * TOPK));
    const int sbm = moe80::chooseSharedBM80(np, C, Hd);
    const unsigned sTiles = (unsigned)((np + (size_t)sbm - 1u) / (size_t)sbm);
    if (sbm == 128) moe80::groupedUp80V3K<128, 64, 3, true><<<dim3((unsigned)(Hd / 64), sTiles), 256, 49152, STREAM>>>(xph, nullptr, sw1.h, sw2.h, 0, Hd, C, nullptr, nullptr, np, Hb);
    else if (sbm == 64) moe80::groupedUp80V3K<64, 64, 3, true><<<dim3((unsigned)(Hd / 64), sTiles), 128, 0, STREAM>>>(xph, nullptr, sw1.h, sw2.h, 0, Hd, C, nullptr, nullptr, np, Hb);
    else if (sbm == 32) moe80::groupedUp80V3K<32, 64, 3, true><<<dim3((unsigned)(Hd / 64), sTiles), 128, 0, STREAM>>>(xph, nullptr, sw1.h, sw2.h, 0, Hd, C, nullptr, nullptr, np, Hb);
    else moe80::groupedUp80V3K<16, 32, 3, true><<<dim3((unsigned)((Hd + 31) / 32), sTiles), 64, 0, STREAM>>>(xph, nullptr, sw1.h, sw2.h, 0, Hd, C, nullptr, nullptr, np, Hb);
    gemm(Hb, sw3, op, np, Hd, C);
    if (bm == 128) {
      moe80::groupedUp80V3K<128, 64, 3, false><<<dim3((unsigned)(Hd / 64), tiles), 256, 49152, STREAM>>>(
          xph, slotPos, w1.h, w2.h, (long long)Hd * C, Hd, C, tileExpert, nTiles, 0, Hb);
      if (Hd >= 256)
        groupedDown80Bf16K<128, 128, 3, false><<<dim3((unsigned)(C / 128), tiles), 256, 49152, STREAM>>>(
            Hb, slotPos, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, Yb);
      else
        groupedDown80Bf16K<128, 128, 3, true><<<dim3(tiles, (unsigned)(C / 128)), 256, 49152, STREAM>>>(
            Hb, slotPos, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, Yb);
    } else {
      moe80::groupedUp80V3K<64, 64, 3, false><<<dim3((unsigned)(Hd / 64), tiles), 128, 0, STREAM>>>(
          xph, slotPos, w1.h, w2.h, (long long)Hd * C, Hd, C, tileExpert, nTiles, 0, Hb);
      groupedDown80Bf16K<64, 128, 3, true><<<dim3(tiles, (unsigned)(C / 128)), 128, 0, STREAM>>>(
          Hb, slotPos, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, Yb);
    }
    combine80Bf16K<<<blocks(np, 4), 128, 0, STREAM>>>(op, Yb, sel, wsel, vp, np, C);
  }
  return true;
#endif
}

#if LF_OFOLD_TRI_ROUTE_FUSE && LF_OFOLD_MOE120_MX8_USE_MX8
inline bool canPreRoute120(const L& ff, size_t P, int C, PreRoute120& pr) {
  pr = PreRoute120{};
  if (EXACT || skip() || C != 512 || P < 128u || !st().ready()) return false;
  const int Hd = ff.dim("gate_weight", 1);
  if ((Hd % 64) != 0 || Hd < 64) return false;
  const Wp w1 = ff("gate_weight"), w2 = ff("value_weight"), w3 = ff("output_weight");
  const L se = ff.sub("shared_expert");
  const Wp sw1 = se("gate_projection/weight"), sw2 = se("value_projection/weight"), sw3 = se("output_projection/weight");
  const Wp wRouter = ff("router/weight"), rbW = ff("routing_bias"), gbW = ff("global_routing_bias");
  if (!w1.h || !w2.h || !w3.h || !sw1.h || !sw2.h || !sw3.h || !wRouter.h || !rbW.f || !gbW.f) return false;
  if ((((uintptr_t)wRouter.h | (uintptr_t)rbW.f | (uintptr_t)gbW.f) & 15u) != 0) return false;
#if defined(LF_OFOLD_MOE120_NV4_MODE) && LF_OFOLD_MOE120_NV4_MODE > 0 && OFOLD_MOE120_PTX_OK
  if (nv4St().ready() && moe80::chooseBM80(std::min<size_t>(P, 16384u), C, Hd) == 128) {
#if LF_OFOLD_MOE120_NV4_MODE == 1
    const bool okW = st().getWeight(w1.h, (size_t)NE * (size_t)Hd, C) && st().getWeight(w2.h, (size_t)NE * (size_t)Hd, C) &&
                     st().getWeight(sw1.h, (size_t)Hd, C) && st().getWeight(sw2.h, (size_t)Hd, C) &&
                     nv4St().getWeightNv4(w3.h, (size_t)NE * (size_t)C, Hd) && nv4St().getWeightNv4(sw3.h, (size_t)C, Hd);
#else
    const bool okW = nv4St().getWeightNv4(w1.h, (size_t)NE * (size_t)Hd, C) && nv4St().getWeightNv4(w2.h, (size_t)NE * (size_t)Hd, C) &&
                     nv4St().getWeightNv4(sw1.h, (size_t)Hd, C) && nv4St().getWeightNv4(sw2.h, (size_t)Hd, C) &&
                     nv4St().getWeightNv4(w3.h, (size_t)NE * (size_t)C, Hd) && nv4St().getWeightNv4(sw3.h, (size_t)C, Hd);
#endif
    if (okW) {
      const size_t cap = (size_t)192 << 20;
      const size_t fixed = 8192 + (size_t)(NE + 1) * 128 * (4 + (size_t)C + (size_t)Hd);
      const size_t perRow = 4 * (2 * (size_t)TOPK + 1) + 4 * (size_t)TOPK
                          + (size_t)C + (size_t)(C >> 4)
                          + (size_t)TOPK * ((size_t)C + (size_t)(C >> 5) + (size_t)(Hd >> 1) + (size_t)(Hd >> 4));
      if (fixed < cap && perRow <= cap - fixed) {
        const size_t pg = std::max<size_t>(1, std::min<size_t>(P, std::min<size_t>(16384u, (cap - fixed) / perRow)));
        if (pg >= 128u && (pg & 127u) == 0) {
          pr.page = pg;
          pr.qMode = (LF_OFOLD_MOE120_NV4_MODE == 2) ? 1 : 0;
          pr.wRouterH = wRouter.h; pr.rbias = rbW.f; pr.gbias = gbW.f;
          return true;
        }
      }
    }
  }
#endif
  const int bm0 = moe80::chooseBM80(std::min<size_t>(P, 16384u), C, Hd);
  if (bm0 != 64 && bm0 != 128) return false;
  if (!st().getWeight(w1.h, (size_t)NE * (size_t)Hd, C) || !st().getWeight(w2.h, (size_t)NE * (size_t)Hd, C) ||
      !st().getWeight(w3.h, (size_t)NE * (size_t)C, Hd) || !st().getWeight(sw1.h, (size_t)Hd, C) ||
      !st().getWeight(sw2.h, (size_t)Hd, C) || !st().getWeight(sw3.h, (size_t)C, Hd)) return false;
  const size_t cap = (size_t)192 << 20;
  const size_t fixed = 8192 + (size_t)(NE + 1) * 128 * (4 + 2 * (size_t)C + (size_t)Hd + (size_t)(Hd >> 5));
  const size_t perRow = 4 * (2 * (size_t)TOPK + 1) + 4 * (size_t)TOPK
                      + (size_t)C + (size_t)(C >> 5)
                      + (size_t)TOPK * (2 * (size_t)C + (size_t)Hd + (size_t)(Hd >> 5));
  if (fixed >= cap || perRow > cap - fixed) return false;
#if LF_OFOLD_MOE120_MX8_R2 && LF_OFOLD_MOE120_MX8_L2_PAGE && !LF_OFOLD_MOE120_MX8_YB_MODE
  const size_t maxPgYb = std::max<size_t>(4096u, ((size_t)76 << 20) / ((size_t)TOPK * (size_t)C * 2u));
  const size_t pg = std::max<size_t>(1, std::min<size_t>(P, std::min<size_t>(maxPgYb, std::min<size_t>(16384u, (cap - fixed) / perRow))));
#else
  const size_t pg = std::max<size_t>(1, std::min<size_t>(P, std::min<size_t>(16384u, (cap - fixed) / perRow)));
#endif
  if (pg < 128u || (pg & 127u) != 0) return false;
  pr.page = pg; pr.qMode = 0;
  pr.wRouterH = wRouter.h; pr.rbias = rbW.f; pr.gbias = gbW.f;
  return true;
}

inline void moeSwigluPreRouted(const L& ff, const PreRoute120& pre, float* out, size_t P, int C,
                               const int* groups, const float* valid) {
  const int Hd = ff.dim("gate_weight", 1);
  const Wp w1 = ff("gate_weight"), w2 = ff("value_weight"), w3 = ff("output_weight");
  if (!moeSwiglu120(ff, nullptr, out, P, C, Hd, w1, w2, w3, groups, valid, &pre)) {
    lfFailJob("ofold: moeSwigluPreRouted failed unexpectedly");
  }
}
#endif
#else
#if LF_OFOLD_TRI_ROUTE_FUSE
struct PreRoute120 {
  int* sel = nullptr;
  float* wsel = nullptr;
  int* counts = nullptr;
  uint8_t* xQ = nullptr;
  uint8_t* xSc = nullptr;
  size_t page = 0;
  int qMode = 0;
  const half* wRouterH = nullptr;
  const float* rbias = nullptr;
  const float* gbias = nullptr;
};
inline bool canPreRoute120(const L&, size_t, int, PreRoute120& pr) { pr = PreRoute120{}; return false; }
inline void moeSwigluPreRouted(const L&, const PreRoute120&, float*, size_t, int, const int*, const float*) {
  lfFailJob("ofold: moeSwigluPreRouted called when moe120 inactive");
}
#endif
inline bool ready() { return false; }
struct SkipGuard { explicit SkipGuard(bool) {} };
struct State { bool ready() { return false; } };
inline State& st() { static LF_TLS State s; return s; }
inline bool moeSwiglu120(const L&, const float*, float*, size_t, int, int,
                         const Wp&, const Wp&, const Wp&, const int*, const float*) { return false; }
#endif
}  // namespace moe120
#undef OFOLD_MOE120_ACTIVE
#undef OFOLD_MOE120_PTX_OK
#undef OFOLD_MOE120_CUDA_OK
