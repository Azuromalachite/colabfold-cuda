// ofold_moe120_nv4.cuh - Default-OFF Blackwell (sm_120a) native NVFP4 (E2M1, scale_vec::4X, UE4M3 blk=16)
// MoE kernels using OMMA.SF.16864.F32.E2M1.E2M1.E4M3 (2,020 TF/s) + hw cvt.rn.satfinite.e2m1x2.f32.
// NO-Had layout: empirically strictly beats Had32/Had64 on real af3am-ofold weights (kurt(W)=3.0, kurt(H)=23.45:
//   H NV4 relRMS NO-Had=0.0847 vs Had64=0.0964; Up 71.6 us vs 136.1 us!).
// Included inside namespace ofo::moe120 (after r2_fp8y helpers); zero getenv().
#pragma once

#ifndef LF_OFOLD_MOE120_NV4_MODE
// 0 = off (exact r2_fp8y), 1 = P1 (MX8 Up + NVFP4 Dn), 2 = P2 (NVFP4 Up + NVFP4 Dn)
#define LF_OFOLD_MOE120_NV4_MODE 2
#endif
#if LF_OFOLD_MOE120_NV4_MODE < 0 || LF_OFOLD_MOE120_NV4_MODE > 2
#error "LF_OFOLD_MOE120_NV4_MODE must be 0, 1, or 2"
#endif
#ifndef LF_OFOLD_MOE120_COMBINE_DUALLN
#define LF_OFOLD_MOE120_COMBINE_DUALLN 0
#endif
#if LF_OFOLD_MOE120_COMBINE_DUALLN < 0 || LF_OFOLD_MOE120_COMBINE_DUALLN > 1
#error "LF_OFOLD_MOE120_COMBINE_DUALLN must be 0 or 1"
#endif
#ifndef LF_OFOLD_MOE120_SHARED_BF16
#define LF_OFOLD_MOE120_SHARED_BF16 0
#endif
#if LF_OFOLD_MOE120_SHARED_BF16 < 0 || LF_OFOLD_MOE120_SHARED_BF16 > 1
#error "LF_OFOLD_MOE120_SHARED_BF16 must be 0 or 1"
#endif
#ifndef LF_OFOLD_NV4_FUSE_SHARED
#define LF_OFOLD_NV4_FUSE_SHARED 0
#endif
#if LF_OFOLD_NV4_FUSE_SHARED < 0 || LF_OFOLD_NV4_FUSE_SHARED > 1
#error "LF_OFOLD_NV4_FUSE_SHARED must be 0 or 1"
#elif LF_OFOLD_NV4_FUSE_SHARED == 1 && !(OFOLD_MOE120_ACTIVE && OFOLD_MOE120_PTX_OK && LF_OFOLD_MOE120_MX8_USE_MX8 && LF_OFOLD_MOE120_NV4_MODE == 2 && LF_OFOLD_MOE120_SHARED_BF16 && LF_OFOLD_MOE120_COMBINE_DUALLN)
#warning "LF_OFOLD_NV4_FUSE_SHARED=1 requires sm_120a NVFP4 mode 2 with LF_OFOLD_MOE120_SHARED_BF16=1 and LF_OFOLD_MOE120_COMBINE_DUALLN=1; ignored"
#endif

#if LF_OFOLD_MOE120_COMBINE_DUALLN
struct CombineDualLnHook {
  using Fn = bool (*)(void* ctx, size_t p0, size_t np, size_t totalP, const float* sharedO,
                      const uint8_t* Yq, const uint8_t* Ysc, const int* posSlot, const float* wsel, const float* valid);
  Fn fn = nullptr;
  void* ctx = nullptr;
  size_t rowsDone = 0;
#if LF_OFOLD_MOE120_SHARED_BF16
  bool opIsBf16 = false;
#endif
};
inline CombineDualLnHook& cdlHook() { static LF_TLS CombineDualLnHook h; return h; }
struct ScopedCombineDualLn {
  CombineDualLnHook prev;
  explicit ScopedCombineDualLn(CombineDualLnHook::Fn fn, void* ctx) : prev(cdlHook()) {
#if LF_OFOLD_MOE120_SHARED_BF16
    cdlHook() = {fn, ctx, 0u, false};
#else
    cdlHook() = {fn, ctx, 0u};
#endif
  }
  size_t rowsDone() const { return cdlHook().rowsDone; }
  ~ScopedCombineDualLn() { cdlHook() = prev; }
  ScopedCombineDualLn(const ScopedCombineDualLn&) = delete;
  ScopedCombineDualLn& operator=(const ScopedCombineDualLn&) = delete;
};
#endif

#ifndef LF_OFOLD_MOE120_NV4_BM32
#define LF_OFOLD_MOE120_NV4_BM32 0
#endif
#if LF_OFOLD_MOE120_NV4_BM32 < 0 || LF_OFOLD_MOE120_NV4_BM32 > 1
#error "LF_OFOLD_MOE120_NV4_BM32 must be 0 or 1"
#endif

#if OFOLD_MOE120_ACTIVE && OFOLD_MOE120_PTX_OK && LF_OFOLD_MOE120_MX8_USE_MX8 && LF_OFOLD_MOE120_NV4_MODE > 0
#if LF_OFOLD_MOE120_COMBINE_DUALLN
#define OFOLD_MOE120_COMBINE_DUALLN_OK 1
#endif

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) && OFOLD_MOE120_PTX_OK
// PTX cvt.rn.satfinite.e2m1x2.f32 d, hi, lo -> lo in bits [3:0], hi in bits [7:4].
__device__ __forceinline__ uint8_t cvtE2m1x2(float lo, float hi) {
  uint32_t out;
  asm volatile("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %1, %2; cvt.u32.u8 %0, t; }\n"
               : "=r"(out) : "f"(hi), "f"(lo));
  return (uint8_t)out;
}
// Fast UE4M3 scale-up using native sm_120a cvt.e4m3x2 + cvt.f16x2.e4m3x2 (0x7f NaN sentinel, 0x00 zero/pad).
__device__ __forceinline__ uint8_t ue4m3ScaleFast(uint32_t maxAbsU, float& invOut) {
  if (maxAbsU >= 0x7f800000u) { invOut = 0.f; return 0x7fu; }
  const float amax = __uint_as_float(maxAbsU);
  if (amax <= 0.f) { invOut = 0.f; return 0u; }
  const float t = fminf(amax * (1.f / 6.f), 448.f);
  uint32_t b;
  asm volatile("{ .reg .b16 r; cvt.rn.satfinite.e4m3x2.f32 r, 0.0, %1; cvt.u32.u16 %0, r; }\n" : "=r"(b) : "f"(t));
  b &= 0xffu;
  if (b == 0u) { invOut = 0.f; return 0u; }
  uint32_t hv;
  asm volatile("{ .reg .b16 q; cvt.u16.u32 q, %1; cvt.rn.f16x2.e4m3x2 %0, q; }\n" : "=r"(hv) : "r"(b));
  const float qf = __half22float2(*reinterpret_cast<const half2*>(&hv)).x;
  invOut = (qf > 0.f) ? __fdividef(1.f, qf) : 0.f;
  return (uint8_t)b;
}
__device__ __forceinline__ void mmaNv4_4x(float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1,
                                          uint32_t sfa, uint32_t sfb) {
  asm volatile(
    "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}
#endif

// Vectorized row-major half [rows, K] (K%64==0, 16B aligned) -> NVFP4 E2M1 [rows, K/2] + UE4M3 [rows, K/16].
// 1 warp per row; 4 lanes x 4 half = 16 elems (1 exact NVFP4 block).
__global__ void __launch_bounds__(256)
quantRowHalfToNv4K(const half* __restrict__ X, uint8_t* __restrict__ Q, uint8_t* __restrict__ Sc,
                   size_t rows, int K) 
#if LF_OFOLD_OWN(9)
{
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) && OFOLD_MOE120_PTX_OK
  const size_t row = (size_t)blockIdx.x * 8u + (size_t)(threadIdx.x >> 5);
  if (row >= rows) return;
  const int lane = (int)(threadIdx.x & 31);
  const int blk = lane >> 2, sub = lane & 3, nBlk = K >> 4;
  const uint2* xRow = reinterpret_cast<const uint2*>(X + row * (size_t)K);
  uint16_t* qRow = reinterpret_cast<uint16_t*>(Q + row * (size_t)(K >> 1));
  uint8_t* sRow = Sc + row * (size_t)nBlk;
  for (int b0 = 0; b0 < nBlk; b0 += 8) {
    const int b = b0 + blk;
    if (b < nBlk) {
      const int idx = b * 4 + sub;
      const uint2 raw = xRow[idx];
      const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
      uint32_t mu = max(max(absBitsF32M(f0.x), absBitsF32M(f0.y)), max(absBitsF32M(f1.x), absBitsF32M(f1.y)));
      mu = max(mu, __shfl_xor_sync(0xffffffffu, mu, 1));
      mu = max(mu, __shfl_xor_sync(0xffffffffu, mu, 2));
      float inv = 0.f;
      const uint8_t sc = ue4m3ScaleFast(mu, inv);
      uint16_t qp = 0x7777u;
      if (sc != 0x7fu) {
        const uint8_t lo = cvtE2m1x2(f0.x * inv, f0.y * inv);
        const uint8_t hi = cvtE2m1x2(f1.x * inv, f1.y * inv);
        qp = (uint16_t)lo | ((uint16_t)hi << 8);
      }
      qRow[idx] = qp;
      if (sub == 0) sRow[b] = sc;
    }
  }
#else
  (void)X; (void)Q; (void)Sc; (void)rows; (void)K; __trap();
#endif
}
#else
;
#endif

// Fused FP16-TC router (exact match to routeAndPrep80TcK) + fused FP32->NVFP4(4X) xQ [P,C/2] + xSc [P,C/16].
template <int BM_R>
__global__ void __launch_bounds__(128, 4)
routeAndPrep120Nv4K(const float* __restrict__ xp, const half* __restrict__ wRouterH,
                    const int* __restrict__ groups, const float* __restrict__ valid,
                    const float* __restrict__ rbias, const float* __restrict__ gbias,
                    int* __restrict__ sel, float* __restrict__ wsel, int* __restrict__ counts,
                    uint8_t* __restrict__ xQ, uint8_t* __restrict__ xSc,
                    size_t P, int C) 
#if LF_OFOLD_OWN(9)
{
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) && OFOLD_MOE120_PTX_OK
  constexpr int WM_WARPS = (BM_R == 32) ? 2 : 1;
  constexpr int WN_WARPS = 4 / WM_WARPS;
  constexpr int NJ = (NE / WN_WARPS) / 16;
  constexpr uint32_t SB_STAGE_B = (uint32_t)(NE * 32 * 2);

  __shared__ __align__(16) union {
    struct { half sA[BM_R * 32]; half sB[2][NE * 32]; } tc;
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
  const int kc = C >> 5, nBlk = C >> 4, hC = C >> 1;
  const int rB = tid >> 2, cB8 = (tid & 3) << 3;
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

  if (kc > 0) { moe80::cp16(smB0, gB0, true); moe80::cp16(smB1, gB1, true); }
  moe80::cp_commit();

  float acc[2 * NJ][4] = {};
  const int lr16 = tid >> 3, lc4 = (tid & 7) << 2;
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
      float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f), v1 = make_float4(0.f, 0.f, 0.f, 0.f);
      const bool ok = (sValid[rB] != 0u);
      if (ok) {
        const float* src = xp + p * (size_t)C + kOff + cB8;
        v0 = *reinterpret_cast<const float4*>(src);
        v1 = *reinterpret_cast<const float4*>(src + 4);
      }
      const half2 h0 = __floats2half2_rn(v0.x, v0.y), h1 = __floats2half2_rn(v0.z, v0.w);
      const half2 h2 = __floats2half2_rn(v1.x, v1.y), h3 = __floats2half2_rn(v1.z, v1.w);
      uint4 u{*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
              *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3)};
      *reinterpret_cast<uint4*>(sm.tc.sA + sw32Off) = u;

      // 2 lanes x 8 floats = 16 contiguous elems (1 exact NVFP4 block)!
      uint32_t mu = max(max(max(absBitsF32M(v0.x), absBitsF32M(v0.y)), max(absBitsF32M(v0.z), absBitsF32M(v0.w))),
                        max(max(absBitsF32M(v1.x), absBitsF32M(v1.y)), max(absBitsF32M(v1.z), absBitsF32M(v1.w))));
      mu = max(mu, __shfl_xor_sync(0xffffffffu, mu, 1, 2));
      if (p < P) {
        if (ok) {
          float inv = 0.f;
          const uint8_t sc = ue4m3ScaleFast(mu, inv);
          uint32_t q4 = 0x77777777u;
          if (sc != 0x7fu) {
            q4 = (uint32_t)cvtE2m1x2(v0.x * inv, v0.y * inv)
               | ((uint32_t)cvtE2m1x2(v0.z * inv, v0.w * inv) << 8)
               | ((uint32_t)cvtE2m1x2(v1.x * inv, v1.y * inv) << 16)
               | ((uint32_t)cvtE2m1x2(v1.z * inv, v1.w * inv) << 24);
          }
          *reinterpret_cast<uint32_t*>(xQ + p * (size_t)hC + ((kOff + cB8) >> 1)) = q4;
          if ((tid & 1) == 0) xSc[p * (size_t)nBlk + (size_t)(k * 2 + ((tid >> 1) & 1))] = sc;
        } else {
          *reinterpret_cast<uint32_t*>(xQ + p * (size_t)hC + ((kOff + cB8) >> 1)) = 0u;
          if ((tid & 1) == 0) xSc[p * (size_t)nBlk + (size_t)(k * 2 + ((tid >> 1) & 1))] = 0u;
        }
      }
    } else {
      const size_t p = pBase + (size_t)lr16;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      const bool ok = (sValid[lr16] != 0u);
      if (ok) v = *reinterpret_cast<const float4*>(xp + p * (size_t)C + kOff + lc4);
      const half2 h0 = __floats2half2_rn(v.x, v.y), h1 = __floats2half2_rn(v.z, v.w);
      uint2 u{*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1)};
      *reinterpret_cast<uint2*>(sm.tc.sA + sw16Off) = u;

      // 4 lanes x 4 floats = 16 contiguous elems (1 exact NVFP4 block)!
      uint32_t mu = max(max(absBitsF32M(v.x), absBitsF32M(v.y)), max(absBitsF32M(v.z), absBitsF32M(v.w)));
      mu = max(mu, __shfl_xor_sync(0xffffffffu, mu, 2, 4));
      mu = max(mu, __shfl_xor_sync(0xffffffffu, mu, 1, 4));
      if (p < P) {
        if (ok) {
          float inv = 0.f;
          const uint8_t sc = ue4m3ScaleFast(mu, inv);
          uint16_t q2 = 0x7777u;
          if (sc != 0x7fu) {
            q2 = (uint16_t)cvtE2m1x2(v.x * inv, v.y * inv) | ((uint16_t)cvtE2m1x2(v.z * inv, v.w * inv) << 8);
          }
          *reinterpret_cast<uint16_t*>(xQ + p * (size_t)hC + ((kOff + lc4) >> 1)) = q2;
          if ((tid & 3) == 0) xSc[p * (size_t)nBlk + (size_t)(k * 2 + ((tid >> 2) & 1))] = sc;
        } else {
          *reinterpret_cast<uint16_t*>(xQ + p * (size_t)hC + ((kOff + lc4) >> 1)) = 0u;
          if ((tid & 3) == 0) xSc[p * (size_t)nBlk + (size_t)(k * 2 + ((tid >> 2) & 1))] = 0u;
        }
      }
    }
    moe80::cp_wait<1>();
    __syncthreads();
    uint32_t af0[4], af1[4];
    moe80::ldsm4(af0, aOff0); moe80::ldsm4(af1, aOff1);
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
  (void)sel; (void)wsel; (void)counts; (void)xQ; (void)xSc; (void)P; (void)C; __trap();
#endif
}
#else
;
#endif

// Register-only NO-Had hw cvt.e2m1x2 epilogue shared by both MX8->NV4 and NV4->NV4 Up kernels!
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) && OFOLD_MOE120_PTX_OK
template <int BM, int NTHR>
__device__ __forceinline__ void epiSwigluToNv4NoHad(float c1[2][4][4], float c2[2][4][4],
                                                    const int rows[BM], int wm, int wn, int g, int tig,
                                                    int tid, size_t sBase, int n0, int N,
                                                    uint8_t* smQ, uint8_t* __restrict__ HbQ, uint8_t* __restrict__ HbSc) {
  const int hN = N >> 1, sN = N >> 4;
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int rA = wm * 32 + mi * 16 + g, rB = rA + 8;
#pragma unroll
    for (int blk = 0; blk < 2; ++blk) {
      const int lc = wn * 32 + blk * 16;
      float va[4], vb[4]; uint32_t ma = 0u, mb = 0u;
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const int nj = blk * 2 + q;
        const float x0 = c1[mi][nj][0], x1 = c1[mi][nj][1], x2 = c1[mi][nj][2], x3 = c1[mi][nj][3];
        va[q * 2]     = (x0 * __fdividef(1.f, 1.f + __expf(-x0))) * c2[mi][nj][0];
        va[q * 2 + 1] = (x1 * __fdividef(1.f, 1.f + __expf(-x1))) * c2[mi][nj][1];
        vb[q * 2]     = (x2 * __fdividef(1.f, 1.f + __expf(-x2))) * c2[mi][nj][2];
        vb[q * 2 + 1] = (x3 * __fdividef(1.f, 1.f + __expf(-x3))) * c2[mi][nj][3];
        ma = max(ma, max(absBitsF32M(va[q * 2]), absBitsF32M(va[q * 2 + 1])));
        mb = max(mb, max(absBitsF32M(vb[q * 2]), absBitsF32M(vb[q * 2 + 1])));
      }
      ma = max(ma, __shfl_xor_sync(0xffffffffu, ma, 1)); ma = max(ma, __shfl_xor_sync(0xffffffffu, ma, 2));
      mb = max(mb, __shfl_xor_sync(0xffffffffu, mb, 1)); mb = max(mb, __shfl_xor_sync(0xffffffffu, mb, 2));
      float ia = 0.f, ib = 0.f;
      const uint8_t sa = ue4m3ScaleFast(ma, ia), sb = ue4m3ScaleFast(mb, ib);
      smQ[rA * 32 + (lc >> 1) + tig]     = (sa == 0x7fu) ? 0x77u : cvtE2m1x2(va[0] * ia, va[1] * ia);
      smQ[rA * 32 + (lc >> 1) + 4 + tig] = (sa == 0x7fu) ? 0x77u : cvtE2m1x2(va[2] * ia, va[3] * ia);
      smQ[rB * 32 + (lc >> 1) + tig]     = (sb == 0x7fu) ? 0x77u : cvtE2m1x2(vb[0] * ib, vb[1] * ib);
      smQ[rB * 32 + (lc >> 1) + 4 + tig] = (sb == 0x7fu) ? 0x77u : cvtE2m1x2(vb[2] * ib, vb[3] * ib);
      if (tig == 0 && rows[rA] >= 0 && n0 + lc < N) HbSc[(sBase + (size_t)rA) * (size_t)sN + (size_t)((n0 + lc) >> 4)] = sa;
      if (tig == 0 && rows[rB] >= 0 && n0 + lc < N) HbSc[(sBase + (size_t)rB) * (size_t)sN + (size_t)((n0 + lc) >> 4)] = sb;
    }
  }
  __syncthreads();
  for (int q = tid; q < BM * 2; q += NTHR) {
    const int r = q >> 1, c16 = (q & 1) << 4;
    if (rows[r] >= 0 && n0 < N)
      *reinterpret_cast<uint4*>(HbQ + (sBase + (size_t)r) * (size_t)hN + (size_t)(n0 >> 1) + (size_t)c16) =
          *reinterpret_cast<const uint4*>(smQ + r * 32 + c16);
  }
}
#endif

// P1: MXFP8 Up<128, 64, 2, 2> -> register-only NO-Had hw-cvt NVFP4(4X) HbQ/HbSc!
template <bool SHARED>
__global__ void __launch_bounds__(256, 2)
groupedUp120Mx8ToNv4K(const uint8_t* __restrict__ A, const uint8_t* __restrict__ ASc,
                      const int* __restrict__ slotPos,
                      const uint8_t* __restrict__ W1, const uint8_t* __restrict__ W1Sc,
                      const uint8_t* __restrict__ W2, const uint8_t* __restrict__ W2Sc,
                      long long wStride, long long wsStride,
                      int N, int C, const int* __restrict__ tileExpert, const int* __restrict__ nTiles,
                      size_t sharedP, uint8_t* __restrict__ HbQ, uint8_t* __restrict__ HbSc) 
#if LF_OFOLD_OWN(9)
{
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) && OFOLD_MOE120_PTX_OK
  constexpr int BM = 128, BN = 64, ST = 2;
  constexpr uint32_t SA_B = BM * 64, SB_B = BN * 64, STAGE_B = SA_B + 2u * SB_B, RING_B = ST * STAGE_B;
  const int n0 = (int)blockIdx.y * BN, tile = (int)blockIdx.x;
  const size_t sBase = (size_t)tile * (size_t)BM;
  if constexpr (!SHARED) { if (tile >= *nTiles) return; }
  else { if (sBase >= sharedP) return; }
  const int e = SHARED ? 0 : tileExpert[tile];
  const uint8_t *w1 = W1 + (long long)e * wStride, *w2 = W2 + (long long)e * wStride;
  const uint8_t *w1s = W1Sc + (long long)e * wsStride, *w2s = W2Sc + (long long)e * wsStride;

  extern __shared__ __align__(64) uint8_t dynSmem[];
  __shared__ uint16_t smScA[ST][BM], smScB1[ST][BN], smScB2[ST][BN];
  __shared__ int rows[BM];
  const int tid = (int)threadIdx.x;
  if (tid < BM) {
    const size_t s = sBase + (size_t)tid;
    rows[tid] = SHARED ? (s < sharedP ? (int)s : -1) : slotPos[s];
  }
  __syncthreads();
  const int warp = tid >> 5, lane = tid & 31, wm = warp % 4, wn = warp / 4;
  const int g = lane >> 2, tig = lane & 3, kc = C >> 6, nKb = C >> 5;
  const uint32_t smBase = moe80::su32(dynSmem);
  const int c16 = (tid & 3) << 4, r0 = tid >> 2;
  const uint32_t dA0 = smBase + sw64b(r0, c16), dB10 = smBase + SA_B + sw64b(r0, c16), dB20 = dB10 + SB_B;
  const uint8_t *gA[2], *gAs[2], *gB1, *gB2, *gB1s, *gB2s; bool okA[2];
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int r = rows[r0 + p * 64]; okA[p] = (r >= 0);
    gA[p] = A + (size_t)(okA[p] ? r : 0) * (size_t)C + c16;
    gAs[p] = ASc + (size_t)(okA[p] ? r : 0) * (size_t)nKb;
  }
  const int nb = n0 + r0; const bool okB = (nb < N);
  const size_t bOff = (size_t)(okB ? nb : 0) * (size_t)C + c16;
  gB1 = w1 + bOff; gB2 = w2 + bOff;
  gB1s = w1s + (size_t)(okB ? nb : 0) * (size_t)nKb;
  gB2s = w2s + (size_t)(okB ? nb : 0) * (size_t)nKb;
  const uint32_t aOff0 = smBase + sw64b(wm * 32 + (lane & 15), (lane >> 4) << 4);
  const uint32_t b1Off0 = smBase + SA_B + sw64b(wn * 32 + (lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);
  const uint32_t b2Off0 = b1Off0 + SB_B;
  auto issue = [&](uint32_t stByte, int stIdx, int k) {
    const size_t kOff = (size_t)k * 64u;
    moe80::cp16(dA0 + stByte, gA[0] + kOff, okA[0]);
    moe80::cp16(dA0 + stByte + 64u * 64u, gA[1] + kOff, okA[1]);
    moe80::cp16(dB10 + stByte, gB1 + kOff, okB);
    moe80::cp16(dB20 + stByte, gB2 + kOff, okB);
    if ((tid & 3) == 0) {
      const int kb0 = k * 2;
      smScA[stIdx][r0] = okA[0] ? *reinterpret_cast<const uint16_t*>(gAs[0] + kb0) : 0u;
      smScA[stIdx][r0 + 64] = okA[1] ? *reinterpret_cast<const uint16_t*>(gAs[1] + kb0) : 0u;
      smScB1[stIdx][r0] = okB ? *reinterpret_cast<const uint16_t*>(gB1s + kb0) : 0u;
      smScB2[stIdx][r0] = okB ? *reinterpret_cast<const uint16_t*>(gB2s + kb0) : 0u;
    }
  };
  float c1[2][4][4] = {}, c2[2][4][4] = {};
  uint32_t wrOff = 0u, rdOff = 0u; int wrIdx = 0, rdIdx = 0;
  if (kc > 0) { issue(0u, 0, 0); wrOff = STAGE_B; wrIdx = 1; }
  moe80::cp_commit();
  const int aScIdx0 = wm * 32 + g + (tig == 1 ? 8 : 0), bScBase = wn * 32 + g;
#pragma unroll 1
  for (int k = 0; k < kc; ++k) {
    moe80::cp_wait<0>(); __syncthreads();
    if (k + 1 < kc) { issue(wrOff, wrIdx, k + 1); wrOff = (wrOff + STAGE_B == RING_B) ? 0u : wrOff + STAGE_B; wrIdx ^= 1; }
    moe80::cp_commit();
    uint32_t saPack[2], sb1Pack[4], sb2Pack[4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) saPack[mi] = (tig < 2) ? (uint32_t)smScA[rdIdx][aScIdx0 + mi * 16] : 0u;
#pragma unroll
    for (int nj = 0; nj < 2; ++nj) {
      sb1Pack[2 * nj]     = (tig == 0) ? (uint32_t)smScB1[rdIdx][bScBase + nj * 16] : 0u;
      sb1Pack[2 * nj + 1] = (tig == 0) ? (uint32_t)smScB1[rdIdx][bScBase + nj * 16 + 8] : 0u;
      sb2Pack[2 * nj]     = (tig == 0) ? (uint32_t)smScB2[rdIdx][bScBase + nj * 16] : 0u;
      sb2Pack[2 * nj + 1] = (tig == 0) ? (uint32_t)smScB2[rdIdx][bScBase + nj * 16 + 8] : 0u;
    }
#pragma unroll
    for (int sk = 0; sk < 2; ++sk) {
      const uint32_t dCol = (uint32_t)(sk * 32); const int sh = sk * 8;
      uint32_t af[2][4];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) moe80::ldsm4(af[mi], (aOff0 ^ dCol) + rdOff + (uint32_t)(mi * 1024));
#pragma unroll
      for (int nj = 0; nj < 2; ++nj) {
        uint32_t bf[4]; moe80::ldsm4(bf, (b1Off0 ^ dCol) + rdOff + (uint32_t)(nj * 1024));
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          mmaMx8_1x(c1[mi][2 * nj],     af[mi], bf[0], bf[1], (saPack[mi] >> sh) & 0xffu, (sb1Pack[2 * nj] >> sh) & 0xffu);
          mmaMx8_1x(c1[mi][2 * nj + 1], af[mi], bf[2], bf[3], (saPack[mi] >> sh) & 0xffu, (sb1Pack[2 * nj + 1] >> sh) & 0xffu);
        }
        moe80::ldsm4(bf, (b2Off0 ^ dCol) + rdOff + (uint32_t)(nj * 1024));
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          mmaMx8_1x(c2[mi][2 * nj],     af[mi], bf[0], bf[1], (saPack[mi] >> sh) & 0xffu, (sb2Pack[2 * nj] >> sh) & 0xffu);
          mmaMx8_1x(c2[mi][2 * nj + 1], af[mi], bf[2], bf[3], (saPack[mi] >> sh) & 0xffu, (sb2Pack[2 * nj + 1] >> sh) & 0xffu);
        }
      }
    }
    rdOff = (rdOff + STAGE_B == RING_B) ? 0u : rdOff + STAGE_B; rdIdx ^= 1;
  }
  moe80::cp_wait<0>(); __syncthreads();
  epiSwigluToNv4NoHad<BM, 256>(c1, c2, rows, wm, wn, g, tig, tid, sBase, n0, N, dynSmem, HbQ, HbSc);
#else
  (void)A; (void)ASc; (void)slotPos; (void)W1; (void)W1Sc; (void)W2; (void)W2Sc;
  (void)wStride; (void)wsStride; (void)N; (void)C; (void)tileExpert; (void)nTiles;
  (void)sharedP; (void)HbQ; (void)HbSc; __trap();
#endif
}
#else
;
#endif

// P2: Native NVFP4(4X) Up<128, 64, 2> (OMMA.SF.16864, 71.6 us!) -> register-only NO-Had hw-cvt NVFP4(4X)!
template <bool SHARED>
__global__ void __launch_bounds__(256, 2)
groupedUp120Nv4K(const uint8_t* __restrict__ AQ, const uint8_t* __restrict__ ASc,
                 const int* __restrict__ slotPos,
                 const uint8_t* __restrict__ W1Q, const uint8_t* __restrict__ W1Sc,
                 const uint8_t* __restrict__ W2Q, const uint8_t* __restrict__ W2Sc,
                 long long wStride, long long wsStride,
                 int N, int C, const int* __restrict__ tileExpert, const int* __restrict__ nTiles,
                 size_t sharedP, uint8_t* __restrict__ HbQ, uint8_t* __restrict__ HbSc) 
#if LF_OFOLD_OWN(9)
{
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) && OFOLD_MOE120_PTX_OK
  constexpr int BM = 128, BN = 64, ST = 2;
  constexpr uint32_t SA_B = BM * 64, SB_B = BN * 64, STAGE_B = SA_B + 2u * SB_B, RING_B = ST * STAGE_B;
  const int n0 = (int)blockIdx.y * BN, tile = (int)blockIdx.x;
  const size_t sBase = (size_t)tile * (size_t)BM;
  if constexpr (!SHARED) { if (tile >= *nTiles) return; }
  else { if (sBase >= sharedP) return; }
  const int e = SHARED ? 0 : tileExpert[tile];
  const uint8_t *w1 = W1Q + (long long)e * wStride, *w2 = W2Q + (long long)e * wStride;
  const uint8_t *w1s = W1Sc + (long long)e * wsStride, *w2s = W2Sc + (long long)e * wsStride;

  extern __shared__ __align__(64) uint8_t dynSmem[];
  __shared__ uint2 smScA[ST][BM], smScB1[ST][BN], smScB2[ST][BN];
  __shared__ int rows[BM];
  const int tid = (int)threadIdx.x;
  if (tid < BM) {
    const size_t s = sBase + (size_t)tid;
    rows[tid] = SHARED ? (s < sharedP ? (int)s : -1) : slotPos[s];
  }
  __syncthreads();
  const int warp = tid >> 5, lane = tid & 31, wm = warp % 4, wn = warp / 4;
  const int g = lane >> 2, tig = lane & 3, hC = C >> 1, sC = C >> 4, kc = (C + 127) >> 7;
  const uint32_t smBase = moe80::su32(dynSmem);
  const int c16 = (tid & 3) << 4, r0 = tid >> 2;
  const uint32_t dA0 = smBase + sw64b(r0, c16), dB10 = smBase + SA_B + sw64b(r0, c16), dB20 = dB10 + SB_B;
  const uint8_t *gA[2], *gAs[2], *gB1, *gB2, *gB1s, *gB2s; bool okA[2];
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int r = rows[r0 + p * 64]; okA[p] = (r >= 0);
    gA[p] = AQ + (size_t)(okA[p] ? r : 0) * (size_t)hC + c16;
    gAs[p] = ASc + (size_t)(okA[p] ? r : 0) * (size_t)sC;
  }
  const int nb = n0 + r0; const bool okB = (nb < N);
  const size_t bOff = (size_t)(okB ? nb : 0) * (size_t)hC + c16;
  gB1 = w1 + bOff; gB2 = w2 + bOff;
  gB1s = w1s + (size_t)(okB ? nb : 0) * (size_t)sC;
  gB2s = w2s + (size_t)(okB ? nb : 0) * (size_t)sC;
  const uint32_t aOff0 = smBase + sw64b(wm * 32 + (lane & 15), (lane >> 4) << 4);
  const uint32_t b1Off0 = smBase + SA_B + sw64b(wn * 32 + (lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);
  const uint32_t b2Off0 = b1Off0 + SB_B;
  auto issue = [&](uint32_t stByte, int stIdx, int k) {
    const int kByte = k * 64, kb0 = k * 8;
    const bool okK = (kByte + c16 < hC), okScHi = (kb0 + 4 < sC);
    moe80::cp16(dA0 + stByte, gA[0] + kByte, okA[0] && okK);
    moe80::cp16(dA0 + stByte + 64u * 64u, gA[1] + kByte, okA[1] && okK);
    moe80::cp16(dB10 + stByte, gB1 + kByte, okB && okK);
    moe80::cp16(dB20 + stByte, gB2 + kByte, okB && okK);
    if ((tid & 3) == 0) {
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        uint2 sv = make_uint2(0u, 0u);
        if (okA[p]) { sv.x = *reinterpret_cast<const uint32_t*>(gAs[p] + kb0); if (okScHi) sv.y = *reinterpret_cast<const uint32_t*>(gAs[p] + kb0 + 4); }
        smScA[stIdx][r0 + p * 64] = sv;
      }
      uint2 s1 = make_uint2(0u, 0u), s2 = make_uint2(0u, 0u);
      if (okB) {
        s1.x = *reinterpret_cast<const uint32_t*>(gB1s + kb0); if (okScHi) s1.y = *reinterpret_cast<const uint32_t*>(gB1s + kb0 + 4);
        s2.x = *reinterpret_cast<const uint32_t*>(gB2s + kb0); if (okScHi) s2.y = *reinterpret_cast<const uint32_t*>(gB2s + kb0 + 4);
      }
      smScB1[stIdx][r0] = s1; smScB2[stIdx][r0] = s2;
    }
  };
  float c1[2][4][4] = {}, c2[2][4][4] = {};
  uint32_t wrOff = 0u, rdOff = 0u; int wrIdx = 0, rdIdx = 0;
  if (kc > 0) { issue(0u, 0, 0); wrOff = STAGE_B; wrIdx = 1; }
  moe80::cp_commit();
  const int aScIdx0 = wm * 32 + g + (tig == 1 ? 8 : 0), bScBase = wn * 32 + g;
#pragma unroll 1
  for (int k = 0; k < kc; ++k) {
    moe80::cp_wait<0>(); __syncthreads();
    if (k + 1 < kc) { issue(wrOff, wrIdx, k + 1); wrOff = (wrOff + STAGE_B == RING_B) ? 0u : wrOff + STAGE_B; wrIdx ^= 1; }
    moe80::cp_commit();
#pragma unroll
    for (int sk = 0; sk < 2; ++sk) {
      const uint32_t dCol = (uint32_t)(sk * 32);
      uint32_t af[2][4], sa[2];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        moe80::ldsm4(af[mi], (aOff0 ^ dCol) + rdOff + (uint32_t)(mi * 1024));
        const uint2 sv = (tig < 2) ? smScA[rdIdx][aScIdx0 + mi * 16] : make_uint2(0u, 0u);
        sa[mi] = sk ? sv.y : sv.x;
      }
#pragma unroll
      for (int nj = 0; nj < 2; ++nj) {
        const uint2 s1 = (tig == 0) ? smScB1[rdIdx][bScBase + nj * 16]     : make_uint2(0u, 0u);
        const uint2 s2 = (tig == 0) ? smScB1[rdIdx][bScBase + nj * 16 + 8] : make_uint2(0u, 0u);
        uint32_t bf[4]; moe80::ldsm4(bf, (b1Off0 ^ dCol) + rdOff + (uint32_t)(nj * 1024));
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          mmaNv4_4x(c1[mi][2 * nj],     af[mi], bf[0], bf[1], sa[mi], sk ? s1.y : s1.x);
          mmaNv4_4x(c1[mi][2 * nj + 1], af[mi], bf[2], bf[3], sa[mi], sk ? s2.y : s2.x);
        }
        const uint2 t1 = (tig == 0) ? smScB2[rdIdx][bScBase + nj * 16]     : make_uint2(0u, 0u);
        const uint2 t2 = (tig == 0) ? smScB2[rdIdx][bScBase + nj * 16 + 8] : make_uint2(0u, 0u);
        moe80::ldsm4(bf, (b2Off0 ^ dCol) + rdOff + (uint32_t)(nj * 1024));
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          mmaNv4_4x(c2[mi][2 * nj],     af[mi], bf[0], bf[1], sa[mi], sk ? t1.y : t1.x);
          mmaNv4_4x(c2[mi][2 * nj + 1], af[mi], bf[2], bf[3], sa[mi], sk ? t2.y : t2.x);
        }
      }
    }
    rdOff = (rdOff + STAGE_B == RING_B) ? 0u : rdOff + STAGE_B; rdIdx ^= 1;
  }
  moe80::cp_wait<0>(); __syncthreads();
  epiSwigluToNv4NoHad<BM, 256>(c1, c2, rows, wm, wn, g, tig, tid, sBase, n0, N, dynSmem, HbQ, HbSc);
#else
  (void)AQ; (void)ASc; (void)slotPos; (void)W1Q; (void)W1Sc; (void)W2Q; (void)W2Sc;
  (void)wStride; (void)wsStride; (void)N; (void)C; (void)tileExpert; (void)nTiles;
  (void)sharedP; (void)HbQ; (void)HbSc; __trap();
#endif
}
#else
;
#endif

#if LF_OFOLD_NV4_FUSE_SHARED && LF_OFOLD_MOE120_NV4_MODE == 2 && LF_OFOLD_MOE120_SHARED_BF16 && LF_OFOLD_MOE120_COMBINE_DUALLN
// Fused shared+routed NVFP4(4X) Up<128, 64, 2, 2> with blockIdx.x = nTile (4x xQ L2 reuse).
__global__ void __launch_bounds__(256, 2)
groupedUp120Nv4FusedK(const uint8_t* __restrict__ AQ, const uint8_t* __restrict__ ASc,
                      const int* __restrict__ slotPos,
                      const uint8_t* __restrict__ W1Q, const uint8_t* __restrict__ W1Sc,
                      const uint8_t* __restrict__ W2Q, const uint8_t* __restrict__ W2Sc,
                      const uint8_t* __restrict__ SW1Q, const uint8_t* __restrict__ SW1Sc,
                      const uint8_t* __restrict__ SW2Q, const uint8_t* __restrict__ SW2Sc,
                      long long wStride, long long wsStride,
                      int N, int C, const int* __restrict__ tileExpert, const int* __restrict__ nTiles,
                      size_t sharedP, unsigned sTiles128, size_t hbSharedOff,
                      uint8_t* __restrict__ HbQ, uint8_t* __restrict__ HbSc)
#if LF_OFOLD_OWN(9)
{
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) && OFOLD_MOE120_PTX_OK
  constexpr int BM = 128, BN = 64, ST = 2;
  constexpr uint32_t SA_B = BM * 64, SB_B = BN * 64, STAGE_B = SA_B + 2u * SB_B, RING_B = ST * STAGE_B;
  const int n0 = (int)blockIdx.x * BN;
  const unsigned by = (unsigned)blockIdx.y;
  const bool isShared = (by < sTiles128);
  const int tile = isShared ? (int)by : (int)(by - sTiles128);
  const size_t sBase = (size_t)tile * (size_t)BM;
  if (!isShared) { if (tile >= *nTiles) return; }
  else { if (sBase >= sharedP) return; }
  const int e = isShared ? 0 : tileExpert[tile];
  const uint8_t *w1 = isShared ? SW1Q : (W1Q + (long long)e * wStride);
  const uint8_t *w2 = isShared ? SW2Q : (W2Q + (long long)e * wStride);
  const uint8_t *w1s = isShared ? SW1Sc : (W1Sc + (long long)e * wsStride);
  const uint8_t *w2s = isShared ? SW2Sc : (W2Sc + (long long)e * wsStride);

  extern __shared__ __align__(64) uint8_t dynSmem[];
  __shared__ uint2 smScA[ST][BM], smScB1[ST][BN], smScB2[ST][BN];
  __shared__ int rows[BM];
  const int tid = (int)threadIdx.x;
  if (tid < BM) {
    const size_t s = sBase + (size_t)tid;
    rows[tid] = isShared ? (s < sharedP ? (int)s : -1) : slotPos[s];
  }
  __syncthreads();
  const int warp = tid >> 5, lane = tid & 31, wm = warp % 4, wn = warp / 4;
  const int g = lane >> 2, tig = lane & 3, hC = C >> 1, sC = C >> 4, kc = (C + 127) >> 7;
  const uint32_t smBase = moe80::su32(dynSmem);
  const int c16 = (tid & 3) << 4, r0 = tid >> 2;
  const uint32_t dA0 = smBase + sw64b(r0, c16), dB10 = smBase + SA_B + sw64b(r0, c16), dB20 = dB10 + SB_B;
  const uint8_t *gA[2], *gAs[2], *gB1, *gB2, *gB1s, *gB2s; bool okA[2];
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int r = rows[r0 + p * 64]; okA[p] = (r >= 0);
    gA[p] = AQ + (size_t)(okA[p] ? r : 0) * (size_t)hC + c16;
    gAs[p] = ASc + (size_t)(okA[p] ? r : 0) * (size_t)sC;
  }
  const int nb = n0 + r0; const bool okB = (nb < N);
  gB1 = w1 + (size_t)(okB ? nb : 0) * (size_t)hC + c16; gB2 = w2 + (size_t)(okB ? nb : 0) * (size_t)hC + c16;
  gB1s = w1s + (size_t)(okB ? nb : 0) * (size_t)sC; gB2s = w2s + (size_t)(okB ? nb : 0) * (size_t)sC;
  const uint32_t aOff0 = smBase + sw64b(wm * 32 + (lane & 15), (lane >> 4) << 4);
  const uint32_t b1Off0 = smBase + SA_B + sw64b(wn * 32 + (lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);
  const uint32_t b2Off0 = b1Off0 + SB_B;
  auto issue = [&](uint32_t stByte, int stIdx, int k) {
    const int kByte = k * 64, kb0 = k * 8;
    const bool okK = (kByte + c16 < hC), okScHi = (kb0 + 4 < sC);
    moe80::cp16(dA0 + stByte, gA[0] + kByte, okA[0] && okK);
    moe80::cp16(dA0 + stByte + 64u * 64u, gA[1] + kByte, okA[1] && okK);
    moe80::cp16(dB10 + stByte, gB1 + kByte, okB && okK);
    moe80::cp16(dB20 + stByte, gB2 + kByte, okB && okK);
    if ((tid & 3) == 0) {
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        uint2 sv = make_uint2(0u, 0u);
        if (okA[p]) { sv.x = *reinterpret_cast<const uint32_t*>(gAs[p] + kb0); if (okScHi) sv.y = *reinterpret_cast<const uint32_t*>(gAs[p] + kb0 + 4); }
        smScA[stIdx][r0 + p * 64] = sv;
      }
      uint2 s1 = make_uint2(0u, 0u), s2 = make_uint2(0u, 0u);
      if (okB) {
        s1.x = *reinterpret_cast<const uint32_t*>(gB1s + kb0); if (okScHi) s1.y = *reinterpret_cast<const uint32_t*>(gB1s + kb0 + 4);
        s2.x = *reinterpret_cast<const uint32_t*>(gB2s + kb0); if (okScHi) s2.y = *reinterpret_cast<const uint32_t*>(gB2s + kb0 + 4);
      }
      smScB1[stIdx][r0] = s1; smScB2[stIdx][r0] = s2;
    }
  };
  float c1[2][4][4] = {}, c2[2][4][4] = {};
  uint32_t wrOff = 0u, rdOff = 0u; int wrIdx = 0, rdIdx = 0;
  if (kc > 0) { issue(0u, 0, 0); wrOff = STAGE_B; wrIdx = 1; }
  moe80::cp_commit();
  const int aScIdx0 = wm * 32 + g + (tig == 1 ? 8 : 0), bScBase = wn * 32 + g;
#pragma unroll 1
  for (int k = 0; k < kc; ++k) {
    moe80::cp_wait<0>(); __syncthreads();
    if (k + 1 < kc) { issue(wrOff, wrIdx, k + 1); wrOff = (wrOff + STAGE_B == RING_B) ? 0u : wrOff + STAGE_B; wrIdx ^= 1; }
    moe80::cp_commit();
#pragma unroll
    for (int sk = 0; sk < 2; ++sk) {
      const uint32_t dCol = (uint32_t)(sk * 32);
      uint32_t af[2][4], sa[2];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        moe80::ldsm4(af[mi], (aOff0 ^ dCol) + rdOff + (uint32_t)(mi * 1024));
        const uint2 sv = (tig < 2) ? smScA[rdIdx][aScIdx0 + mi * 16] : make_uint2(0u, 0u);
        sa[mi] = sk ? sv.y : sv.x;
      }
#pragma unroll
      for (int nj = 0; nj < 2; ++nj) {
        const uint2 s1 = (tig == 0) ? smScB1[rdIdx][bScBase + nj * 16]     : make_uint2(0u, 0u);
        const uint2 s2 = (tig == 0) ? smScB1[rdIdx][bScBase + nj * 16 + 8] : make_uint2(0u, 0u);
        uint32_t bf[4]; moe80::ldsm4(bf, (b1Off0 ^ dCol) + rdOff + (uint32_t)(nj * 1024));
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          mmaNv4_4x(c1[mi][2 * nj],     af[mi], bf[0], bf[1], sa[mi], sk ? s1.y : s1.x);
          mmaNv4_4x(c1[mi][2 * nj + 1], af[mi], bf[2], bf[3], sa[mi], sk ? s2.y : s2.x);
        }
        const uint2 t1 = (tig == 0) ? smScB2[rdIdx][bScBase + nj * 16]     : make_uint2(0u, 0u);
        const uint2 t2 = (tig == 0) ? smScB2[rdIdx][bScBase + nj * 16 + 8] : make_uint2(0u, 0u);
        moe80::ldsm4(bf, (b2Off0 ^ dCol) + rdOff + (uint32_t)(nj * 1024));
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          mmaNv4_4x(c2[mi][2 * nj],     af[mi], bf[0], bf[1], sa[mi], sk ? t1.y : t1.x);
          mmaNv4_4x(c2[mi][2 * nj + 1], af[mi], bf[2], bf[3], sa[mi], sk ? t2.y : t2.x);
        }
      }
    }
    rdOff = (rdOff + STAGE_B == RING_B) ? 0u : rdOff + STAGE_B; rdIdx ^= 1;
  }
  moe80::cp_wait<0>(); __syncthreads();
  epiSwigluToNv4NoHad<BM, 256>(c1, c2, rows, wm, wn, g, tig, tid, isShared ? (hbSharedOff + sBase) : sBase, n0, N, dynSmem, HbQ, HbSc);
#else
  (void)AQ; (void)ASc; (void)slotPos; (void)W1Q; (void)W1Sc; (void)W2Q; (void)W2Sc;
  (void)SW1Q; (void)SW1Sc; (void)SW2Q; (void)SW2Sc; (void)wStride; (void)wsStride;
  (void)N; (void)C; (void)tileExpert; (void)nTiles; (void)sharedP; (void)sTiles128; (void)hbSharedOff;
  (void)HbQ; (void)HbSc; __trap();
#endif
}
#else
;
#endif

// Fused shared(BF16 op)+routed(MXFP8 YbQ/YbSc) NVFP4(4X) Down<128, 128, 2, 2> (unsplit: 1x W3 read, 256 thr, 2 CTAs/SM).
__global__ void __launch_bounds__(256, 2)
groupedDown120Nv4Y8FusedK(const uint8_t* __restrict__ HbQ, const uint8_t* __restrict__ HbSc,
                          const int* __restrict__ slotPos,
                          const uint8_t* __restrict__ W3Q, const uint8_t* __restrict__ W3Sc,
                          const uint8_t* __restrict__ SW3Q, const uint8_t* __restrict__ SW3Sc,
                          long long wStride, long long wsStride, int N, int K,
                          const int* __restrict__ tileExpert, const int* __restrict__ nTiles,
                          size_t sharedP, unsigned sTiles128, size_t hbSharedOff,
                          void* __restrict__ sharedOutB, uint8_t* __restrict__ YbQ, uint8_t* __restrict__ YbSc)
#if LF_OFOLD_OWN(9)
{
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) && OFOLD_MOE120_PTX_OK
  constexpr int BM = 128, BN = 128, ST = 2, NTHR = 256;
  constexpr int WM_WARPS = 4, MI = 2, NJ = 4, R_STEP = 64, PA = 2, PB = 2;
  constexpr uint32_t SA_B = BM * 64, SB_B = BN * 64, STAGE_B = SA_B + SB_B, RING_B = ST * STAGE_B;
  const int n0 = (int)blockIdx.x * BN;
  const unsigned by = (unsigned)blockIdx.y;
  const bool isShared = (by < sTiles128);
  const int tileParent = isShared ? (int)by : (int)(by - sTiles128);
  const size_t sBase = (size_t)tileParent * (size_t)BM;
  if (!isShared) { if (tileParent >= *nTiles) return; }
  else { if (sBase >= sharedP) return; }
  const int e = isShared ? 0 : tileExpert[tileParent];
  const uint8_t* w3 = isShared ? SW3Q : (W3Q + (long long)e * wStride);
  const uint8_t* w3s = isShared ? SW3Sc : (W3Sc + (long long)e * wsStride);

  extern __shared__ __align__(64) uint8_t dynSmem[];
  __shared__ uint2 smScA[ST][BM], smScB[ST][BN];
  __shared__ int rows[BM];
  const int tid = (int)threadIdx.x;
  if (tid < BM) {
    const size_t s = sBase + (size_t)tid;
    rows[tid] = isShared ? (s < sharedP ? (int)s : -1) : slotPos[s];
  }
  __syncthreads();
  const int warp = tid >> 5, lane = tid & 31, wm = warp % WM_WARPS, wn = warp / WM_WARPS;
  const int g = lane >> 2, tig = lane & 3, hK = K >> 1, sK = K >> 4, kc = (K + 127) >> 7;
  const uint32_t smBase = moe80::su32(dynSmem);
  const int c16 = (tid & 3) << 4, r0 = tid >> 2;
  const uint32_t dA0 = smBase + sw64b(r0, c16), dB0 = smBase + SA_B + sw64b(r0, c16);
  const size_t hbBase = isShared ? (hbSharedOff + sBase) : sBase;
  const uint8_t *gA[PA], *gAs[PA], *gB[PB], *gBs[PB]; bool okA[PA], okB[PB];
#pragma unroll
  for (int p = 0; p < PA; ++p) {
    const int lr = r0 + p * R_STEP; okA[p] = (rows[lr] >= 0);
    gA[p] = HbQ + (hbBase + (size_t)lr) * (size_t)hK + c16;
    gAs[p] = HbSc + (hbBase + (size_t)lr) * (size_t)sK;
  }
#pragma unroll
  for (int p = 0; p < PB; ++p) {
    const int n = n0 + r0 + p * R_STEP; okB[p] = (n < N);
    gB[p] = w3 + (size_t)(okB[p] ? n : 0) * (size_t)hK + c16;
    gBs[p] = w3s + (size_t)(okB[p] ? n : 0) * (size_t)sK;
  }
  const uint32_t aOff0 = smBase + sw64b(wm * (MI * 16) + (lane & 15), (lane >> 4) << 4);
  const uint32_t bOff0 = smBase + SA_B + sw64b(wn * (NJ * 16) + (lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);
  auto issue = [&](uint32_t stByte, int stIdx, int k) {
    const int kByte = k * 64, kb0 = k * 8;
    const bool okK = (kByte + c16 < hK), okScHi = (kb0 + 4 < sK);
#pragma unroll
    for (int p = 0; p < PA; ++p) moe80::cp16(dA0 + stByte + (uint32_t)(p * R_STEP * 64), gA[p] + kByte, okA[p] && okK);
#pragma unroll
    for (int p = 0; p < PB; ++p) moe80::cp16(dB0 + stByte + (uint32_t)(p * R_STEP * 64), gB[p] + kByte, okB[p] && okK);
    if ((tid & 3) == 0) {
#pragma unroll
      for (int p = 0; p < PA; ++p) {
        uint2 sv = make_uint2(0u, 0u);
        if (okA[p]) { sv.x = *reinterpret_cast<const uint32_t*>(gAs[p] + kb0); if (okScHi) sv.y = *reinterpret_cast<const uint32_t*>(gAs[p] + kb0 + 4); }
        smScA[stIdx][r0 + p * R_STEP] = sv;
      }
#pragma unroll
      for (int p = 0; p < PB; ++p) {
        uint2 sv = make_uint2(0u, 0u);
        if (okB[p]) { sv.x = *reinterpret_cast<const uint32_t*>(gBs[p] + kb0); if (okScHi) sv.y = *reinterpret_cast<const uint32_t*>(gBs[p] + kb0 + 4); }
        smScB[stIdx][r0 + p * R_STEP] = sv;
      }
    }
  };
  float acc[MI][2 * NJ][4] = {};
  uint32_t wrOff = 0u, rdOff = 0u; int wrIdx = 0, rdIdx = 0;
  if (kc > 0) { issue(0u, 0, 0); wrOff = STAGE_B; wrIdx = 1; }
  moe80::cp_commit();
  const int aScIdx0 = wm * (MI * 16) + g + (tig == 1 ? 8 : 0), bScBase = wn * (NJ * 16) + g;
#pragma unroll 1
  for (int k = 0; k < kc; ++k) {
    moe80::cp_wait<0>(); __syncthreads();
    if (k + 1 < kc) { issue(wrOff, wrIdx, k + 1); wrOff = (wrOff + STAGE_B == RING_B) ? 0u : wrOff + STAGE_B; wrIdx ^= 1; }
    moe80::cp_commit();
#pragma unroll
    for (int sk = 0; sk < 2; ++sk) {
      const uint32_t dCol = (uint32_t)(sk * 32);
      uint32_t af[MI][4], sa[MI];
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        moe80::ldsm4(af[mi], (aOff0 ^ dCol) + rdOff + (uint32_t)(mi * 1024));
        const uint2 sv = (tig < 2) ? smScA[rdIdx][aScIdx0 + mi * 16] : make_uint2(0u, 0u);
        sa[mi] = sk ? sv.y : sv.x;
      }
#pragma unroll
      for (int nj = 0; nj < NJ; ++nj) {
        uint32_t bf[4];
        moe80::ldsm4(bf, (bOff0 ^ dCol) + rdOff + (uint32_t)(nj * 1024));
        const uint2 sb0 = (tig == 0) ? smScB[rdIdx][bScBase + nj * 16]     : make_uint2(0u, 0u);
        const uint2 sb1 = (tig == 0) ? smScB[rdIdx][bScBase + nj * 16 + 8] : make_uint2(0u, 0u);
#pragma unroll
        for (int mi = 0; mi < MI; ++mi) {
          mmaNv4_4x(acc[mi][2 * nj],     af[mi], bf[0], bf[1], sa[mi], sk ? sb0.y : sb0.x);
          mmaNv4_4x(acc[mi][2 * nj + 1], af[mi], bf[2], bf[3], sa[mi], sk ? sb1.y : sb1.x);
        }
      }
    }
    rdOff = (rdOff + STAGE_B == RING_B) ? 0u : rdOff + STAGE_B; rdIdx ^= 1;
  }
  moe80::cp_wait<0>(); __syncthreads();
  if (!isShared) {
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
        if (okA0 && col0 < N && tig == 0) YbSc[sA * (size_t)nKbOut + (size_t)(col0 >> 5)] = (uint8_t)ca;
        if (okB0 && col0 < N && tig == 0) YbSc[sB * (size_t)nKbOut + (size_t)(col0 >> 5)] = (uint8_t)cb;
      }
    }
    __syncthreads();
    constexpr int VPR = BN / 16;
    for (int q = tid; q < BM * VPR; q += NTHR) {
      const int r = q / VPR, c = (q % VPR) * 16;
      if (rows[r] >= 0 && n0 + c < N)
        *reinterpret_cast<uint4*>(YbQ + (sBase + (size_t)r) * (size_t)N + (size_t)(n0 + c)) =
            *reinterpret_cast<const uint4*>(&smQ[r * BN + c]);
    }
  } else {
    __nv_bfloat16* epiB = reinterpret_cast<__nv_bfloat16*>(dynSmem);
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) {
      const int rA = wm * (MI * 16) + mi * 16 + g, rB = rA + 8;
#pragma unroll
      for (int nj = 0; nj < 2 * NJ; ++nj) {
        const int col = wn * (NJ * 16) + nj * 8 + tig * 2;
        *reinterpret_cast<__nv_bfloat162*>(&epiB[rA * BN + col]) = __floats2bfloat162_rn(acc[mi][nj][0], acc[mi][nj][1]);
        *reinterpret_cast<__nv_bfloat162*>(&epiB[rB * BN + col]) = __floats2bfloat162_rn(acc[mi][nj][2], acc[mi][nj][3]);
      }
    }
    __syncthreads();
    __nv_bfloat16* outB = reinterpret_cast<__nv_bfloat16*>(sharedOutB);
    constexpr int VPR = BN / 8;
    for (int q = tid; q < BM * VPR; q += NTHR) {
      const int r = q / VPR, c = (q % VPR) * 8;
      if (rows[r] >= 0 && n0 + c < N)
        *reinterpret_cast<uint4*>(outB + (sBase + (size_t)r) * (size_t)N + (size_t)(n0 + c)) =
            *reinterpret_cast<const uint4*>(&epiB[r * BN + c]);
    }
  }
#else
  (void)HbQ; (void)HbSc; (void)slotPos; (void)W3Q; (void)W3Sc; (void)SW3Q; (void)SW3Sc;
  (void)wStride; (void)wsStride; (void)N; (void)K; (void)tileExpert; (void)nTiles;
  (void)sharedP; (void)sTiles128; (void)hbSharedOff; (void)sharedOutB; (void)YbQ; (void)YbSc; __trap();
#endif
}
#else
;
#endif
#endif

// Native sm_120a NVFP4(4X) Down<64, 128, 2, 3> (62.0 us!) emitting MXFP8 Yb (64.9MB < 96MB L2!) or FP32 shared out.
template <bool SHARED, bool SPLIT128, bool OUT_MX8, bool OUT_BF16 = false>
__global__ void __launch_bounds__(128, 3)
groupedDown120Nv4Y8K(const uint8_t* __restrict__ HbQ, const uint8_t* __restrict__ HbSc,
                     const int* __restrict__ slotPos,
                     const uint8_t* __restrict__ W3Q, const uint8_t* __restrict__ W3Sc,
                     long long wStride, long long wsStride, int N, int K,
                     const int* __restrict__ tileExpert, const int* __restrict__ nTiles,
                     size_t sharedP, void* __restrict__ outQ, uint8_t* __restrict__ outSc) 
#if LF_OFOLD_OWN(9)
{
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) && OFOLD_MOE120_PTX_OK
  constexpr int BM = 64, BN = 128, ST = 2, NTHR = 128;
  constexpr int WM_WARPS = 2, MI = 2, NJ = 4, R_STEP = 32, PA = 2, PB = 4;
  constexpr uint32_t SA_B = BM * 64, SB_B = BN * 64, STAGE_B = SA_B + SB_B, RING_B = ST * STAGE_B;
  const int n0 = (int)blockIdx.x * BN, tileY = (int)blockIdx.y;
  const int tileParent = SPLIT128 ? (tileY >> 1) : tileY;
  const size_t sBase = SPLIT128 ? ((size_t)tileParent * 128u + (size_t)(tileY & 1) * 64u)
                                : ((size_t)tileY * (size_t)BM);
  if constexpr (!SHARED) { if (tileParent >= *nTiles) return; }
  else { if (sBase >= sharedP) return; }
  const int e = SHARED ? 0 : tileExpert[tileParent];
  const uint8_t* w3 = W3Q + (long long)e * wStride;
  const uint8_t* w3s = W3Sc + (long long)e * wsStride;

  extern __shared__ __align__(64) uint8_t dynSmem[];
  __shared__ uint2 smScA[ST][BM], smScB[ST][BN];
  __shared__ int rows[BM];
  const int tid = (int)threadIdx.x;
  if (tid < BM) {
    const size_t s = sBase + (size_t)tid;
    rows[tid] = SHARED ? (s < sharedP ? (int)s : -1) : slotPos[s];
  }
  __syncthreads();
  const int warp = tid >> 5, lane = tid & 31, wm = warp % WM_WARPS, wn = warp / WM_WARPS;
  const int g = lane >> 2, tig = lane & 3, hK = K >> 1, sK = K >> 4, kc = (K + 127) >> 7;
  const uint32_t smBase = moe80::su32(dynSmem);
  const int c16 = (tid & 3) << 4, r0 = tid >> 2;
  const uint32_t dA0 = smBase + sw64b(r0, c16), dB0 = smBase + SA_B + sw64b(r0, c16);
  const uint8_t *gA[PA], *gAs[PA], *gB[PB], *gBs[PB]; bool okA[PA], okB[PB];
#pragma unroll
  for (int p = 0; p < PA; ++p) {
    const int lr = r0 + p * R_STEP; okA[p] = (rows[lr] >= 0);
    gA[p] = HbQ + (sBase + (size_t)lr) * (size_t)hK + c16;
    gAs[p] = HbSc + (sBase + (size_t)lr) * (size_t)sK;
  }
#pragma unroll
  for (int p = 0; p < PB; ++p) {
    const int n = n0 + r0 + p * R_STEP; okB[p] = (n < N);
    gB[p] = w3 + (size_t)(okB[p] ? n : 0) * (size_t)hK + c16;
    gBs[p] = w3s + (size_t)(okB[p] ? n : 0) * (size_t)sK;
  }
  const uint32_t aOff0 = smBase + sw64b(wm * (MI * 16) + (lane & 15), (lane >> 4) << 4);
  const uint32_t bOff0 = smBase + SA_B + sw64b(wn * (NJ * 16) + (lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);
  auto issue = [&](uint32_t stByte, int stIdx, int k) {
    const int kByte = k * 64, kb0 = k * 8;
    const bool okK = (kByte + c16 < hK), okScHi = (kb0 + 4 < sK);
#pragma unroll
    for (int p = 0; p < PA; ++p) moe80::cp16(dA0 + stByte + (uint32_t)(p * R_STEP * 64), gA[p] + kByte, okA[p] && okK);
#pragma unroll
    for (int p = 0; p < PB; ++p) moe80::cp16(dB0 + stByte + (uint32_t)(p * R_STEP * 64), gB[p] + kByte, okB[p] && okK);
    if ((tid & 3) == 0) {
#pragma unroll
      for (int p = 0; p < PA; ++p) {
        uint2 sv = make_uint2(0u, 0u);
        if (okA[p]) { sv.x = *reinterpret_cast<const uint32_t*>(gAs[p] + kb0); if (okScHi) sv.y = *reinterpret_cast<const uint32_t*>(gAs[p] + kb0 + 4); }
        smScA[stIdx][r0 + p * R_STEP] = sv;
      }
#pragma unroll
      for (int p = 0; p < PB; ++p) {
        uint2 sv = make_uint2(0u, 0u);
        if (okB[p]) { sv.x = *reinterpret_cast<const uint32_t*>(gBs[p] + kb0); if (okScHi) sv.y = *reinterpret_cast<const uint32_t*>(gBs[p] + kb0 + 4); }
        smScB[stIdx][r0 + p * R_STEP] = sv;
      }
    }
  };
  float acc[MI][2 * NJ][4] = {};
  uint32_t wrOff = 0u, rdOff = 0u; int wrIdx = 0, rdIdx = 0;
  if (kc > 0) { issue(0u, 0, 0); wrOff = STAGE_B; wrIdx = 1; }
  moe80::cp_commit();
  const int aScIdx0 = wm * (MI * 16) + g + (tig == 1 ? 8 : 0), bScBase = wn * (NJ * 16) + g;
#pragma unroll 1
  for (int k = 0; k < kc; ++k) {
    moe80::cp_wait<0>(); __syncthreads();
    if (k + 1 < kc) { issue(wrOff, wrIdx, k + 1); wrOff = (wrOff + STAGE_B == RING_B) ? 0u : wrOff + STAGE_B; wrIdx ^= 1; }
    moe80::cp_commit();
    uint2 saPack[MI];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) saPack[mi] = (tig < 2) ? smScA[rdIdx][aScIdx0 + mi * 16] : make_uint2(0u, 0u);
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
      const uint2 sb0 = (tig == 0) ? smScB[rdIdx][bScBase + nj * 16]     : make_uint2(0u, 0u);
      const uint2 sb1 = (tig == 0) ? smScB[rdIdx][bScBase + nj * 16 + 8] : make_uint2(0u, 0u);
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        mmaNv4_4x(acc[mi][2 * nj],     af0[mi], bf0[0], bf0[1], saPack[mi].x, sb0.x);
        mmaNv4_4x(acc[mi][2 * nj + 1], af0[mi], bf0[2], bf0[3], saPack[mi].x, sb1.x);
        mmaNv4_4x(acc[mi][2 * nj],     af1[mi], bf1[0], bf1[1], saPack[mi].y, sb0.y);
        mmaNv4_4x(acc[mi][2 * nj + 1], af1[mi], bf1[2], bf1[3], saPack[mi].y, sb1.y);
      }
    }
    rdOff = (rdOff + STAGE_B == RING_B) ? 0u : rdOff + STAGE_B; rdIdx ^= 1;
  }
  moe80::cp_wait<0>(); __syncthreads();
  if constexpr (OUT_MX8) {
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
    uint8_t* dstQ = reinterpret_cast<uint8_t*>(outQ);
    constexpr int VPR = BN / 16;
    for (int q = tid; q < BM * VPR; q += NTHR) {
      const int r = q / VPR, c = (q % VPR) * 16;
      if (rows[r] >= 0 && n0 + c < N)
        *reinterpret_cast<uint4*>(dstQ + (sBase + (size_t)r) * (size_t)N + (size_t)(n0 + c)) =
            *reinterpret_cast<const uint4*>(&smQ[r * BN + c]);
    }
  } else if constexpr (OUT_BF16) {
#if LF_OFOLD_MOE120_SHARED_BF16
    // Single-pass BF16 epilogue: 64x128x2 = 16 KB (fits inside 24 KB dynSmem), uint4 coalesced stores!
    __nv_bfloat16* epiB = reinterpret_cast<__nv_bfloat16*>(dynSmem);
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) {
      const int rA = wm * (MI * 16) + mi * 16 + g, rB = rA + 8;
#pragma unroll
      for (int nj = 0; nj < 2 * NJ; ++nj) {
        const int col = wn * (NJ * 16) + nj * 8 + tig * 2;
        *reinterpret_cast<__nv_bfloat162*>(&epiB[rA * BN + col]) = __floats2bfloat162_rn(acc[mi][nj][0], acc[mi][nj][1]);
        *reinterpret_cast<__nv_bfloat162*>(&epiB[rB * BN + col]) = __floats2bfloat162_rn(acc[mi][nj][2], acc[mi][nj][3]);
      }
    }
    __syncthreads();
    __nv_bfloat16* outB = reinterpret_cast<__nv_bfloat16*>(outQ);
    constexpr int VPR = BN / 8;
    for (int q = tid; q < BM * VPR; q += NTHR) {
      const int r = q / VPR, c = (q % VPR) * 8;
      if (rows[r] >= 0 && n0 + c < N)
        *reinterpret_cast<uint4*>(outB + (sBase + (size_t)r) * (size_t)N + (size_t)(n0 + c)) =
            *reinterpret_cast<const uint4*>(&epiB[r * BN + c]);
    }
#endif
  } else {
    float* epiPtr = reinterpret_cast<float*>(dynSmem);
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        const int rA = wm * (MI * 16) + mi * 16 + g, rB = rA + 8;
        if ((rA >> 5) == pass) {
#pragma unroll
          for (int nj = 0; nj < 2 * NJ; ++nj) {
            const int col = wn * (NJ * 16) + nj * 8 + tig * 2;
            epiPtr[(rA & 31) * BN + col]     = acc[mi][nj][0];
            epiPtr[(rA & 31) * BN + col + 1] = acc[mi][nj][1];
            epiPtr[(rB & 31) * BN + col]     = acc[mi][nj][2];
            epiPtr[(rB & 31) * BN + col + 1] = acc[mi][nj][3];
          }
        }
      }
      __syncthreads();
      float* outF = reinterpret_cast<float*>(outQ);
      for (int q = tid; q < 32 * (BN / 4); q += NTHR) {
        const int r = (pass * 32) + (q / (BN / 4)), c = (q % (BN / 4)) * 4;
        if (rows[r] >= 0 && n0 + c < N)
          *reinterpret_cast<float4*>(outF + (sBase + (size_t)r) * (size_t)N + (size_t)(n0 + c)) =
              *reinterpret_cast<const float4*>(&epiPtr[(r & 31) * BN + c]);
      }
      __syncthreads();
    }
  }
#else
  (void)HbQ; (void)HbSc; (void)slotPos; (void)W3Q; (void)W3Sc;
  (void)wStride; (void)wsStride; (void)N; (void)K; (void)tileExpert; (void)nTiles;
  (void)sharedP; (void)outQ; (void)outSc; __trap();
#endif
}
#else
;
#endif

#if LF_OFOLD_MOE120_NV4_BM32 && LF_OFOLD_MOE120_NV4_MODE == 2
// Small-batch Blackwell NVFP4(4X) BM=32 Up/Down kernels for token_encoder (P<=1500, C=768, Hd=192):
// W_NV4 = 15.9 MB vs W_FP16 = 56.6 MB (3.56x smaller, fits L2!). ST=2 static SMEM = 23.2 KB (4 CTAs/SM, 0 spills).
template <bool SHARED>
__global__ void __launch_bounds__(128, 4)
groupedUp120Nv4Bm32K(const uint8_t* __restrict__ AQ, const uint8_t* __restrict__ ASc,
                     const int* __restrict__ slotPos,
                     const uint8_t* __restrict__ W1Q, const uint8_t* __restrict__ W1Sc,
                     const uint8_t* __restrict__ W2Q, const uint8_t* __restrict__ W2Sc,
                     long long wStride, long long wsStride, int N, int C,
                     const int* __restrict__ tileExpert, const int* __restrict__ nTiles,
                     size_t sharedP, uint8_t* __restrict__ HbQ, uint8_t* __restrict__ HbSc) 
#if LF_OFOLD_OWN(9)
{
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) && OFOLD_MOE120_PTX_OK
  constexpr int BM = 32, BN = 64, ST = 2, NTHR = 128;
  constexpr uint32_t SA_B = BM * 64, SB_B = BN * 64, STAGE_B = SA_B + 2u * SB_B, RING_B = ST * STAGE_B;
  const int n0 = (int)blockIdx.x * BN, tile = (int)blockIdx.y;
  const size_t sBase = (size_t)tile * (size_t)BM;
  if constexpr (!SHARED) { if (tile >= *nTiles) return; }
  else { if (sBase >= sharedP) return; }
  const int e = SHARED ? 0 : tileExpert[tile];
  const uint8_t *w1 = W1Q + (long long)e * wStride, *w2 = W2Q + (long long)e * wStride;
  const uint8_t *w1s = W1Sc + (long long)e * wsStride, *w2s = W2Sc + (long long)e * wsStride;

  __shared__ __align__(64) uint8_t smem[RING_B];
  __shared__ uint2 smScA[ST][BM], smScB1[ST][BN], smScB2[ST][BN];
  __shared__ int rows[BM];
  const int tid = (int)threadIdx.x;
  if (tid < BM) {
    const size_t s = sBase + (size_t)tid;
    rows[tid] = SHARED ? (s < sharedP ? (int)s : -1) : slotPos[s];
  }
  __syncthreads();
  const int warp = tid >> 5, lane = tid & 31, wm = warp & 1, wn = warp >> 1;
  const int g = lane >> 2, tig = lane & 3, hC = C >> 1, sC = C >> 4, kc = (C + 127) >> 7;
  const uint32_t smBase = moe80::su32(smem);
  const int c16 = (tid & 3) << 4, r0 = tid >> 2;
  const uint32_t dA0 = smBase + sw64b(r0, c16), dB10 = smBase + SA_B + sw64b(r0, c16), dB20 = dB10 + SB_B;
  const int rr = rows[r0];
  const bool okA = (rr >= 0);
  const uint8_t* gA  = AQ  + (size_t)(okA ? rr : 0) * (size_t)hC + c16;
  const uint8_t* gAs = ASc + (size_t)(okA ? rr : 0) * (size_t)sC;
  const uint8_t *gB1[2], *gB2[2], *gB1s[2], *gB2s[2]; bool okB[2];
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int nb = n0 + r0 + p * 32; okB[p] = (nb < N);
    const size_t bo = (size_t)(okB[p] ? nb : 0) * (size_t)hC + c16;
    gB1[p] = w1 + bo; gB2[p] = w2 + bo;
    gB1s[p] = w1s + (size_t)(okB[p] ? nb : 0) * (size_t)sC;
    gB2s[p] = w2s + (size_t)(okB[p] ? nb : 0) * (size_t)sC;
  }
  const uint32_t aOff0  = smBase + sw64b(wm * 16 + (lane & 15), (lane >> 4) << 4);
  const uint32_t b1Off0 = smBase + SA_B + sw64b(wn * 32 + (lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);
  const uint32_t b2Off0 = b1Off0 + SB_B;
  auto issue = [&](uint32_t stByte, int stIdx, int k) {
    const int kByte = k * 64, kb0 = k * 8;
    const bool okK = (kByte + c16 < hC), okScHi = (kb0 + 4 < sC);
    moe80::cp16(dA0 + stByte, gA + kByte, okA && okK);
    moe80::cp16(dB10 + stByte, gB1[0] + kByte, okB[0] && okK);
    moe80::cp16(dB10 + stByte + 32u * 64u, gB1[1] + kByte, okB[1] && okK);
    moe80::cp16(dB20 + stByte, gB2[0] + kByte, okB[0] && okK);
    moe80::cp16(dB20 + stByte + 32u * 64u, gB2[1] + kByte, okB[1] && okK);
    if ((tid & 3) == 0) {
      uint2 sa = make_uint2(0u, 0u);
      if (okA) { sa.x = *reinterpret_cast<const uint32_t*>(gAs + kb0); if (okScHi) sa.y = *reinterpret_cast<const uint32_t*>(gAs + kb0 + 4); }
      smScA[stIdx][r0] = sa;
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        uint2 s1 = make_uint2(0u, 0u), s2 = make_uint2(0u, 0u);
        if (okB[p]) {
          s1.x = *reinterpret_cast<const uint32_t*>(gB1s[p] + kb0); if (okScHi) s1.y = *reinterpret_cast<const uint32_t*>(gB1s[p] + kb0 + 4);
          s2.x = *reinterpret_cast<const uint32_t*>(gB2s[p] + kb0); if (okScHi) s2.y = *reinterpret_cast<const uint32_t*>(gB2s[p] + kb0 + 4);
        }
        smScB1[stIdx][r0 + p * 32] = s1; smScB2[stIdx][r0 + p * 32] = s2;
      }
    }
  };
  float c1[4][4] = {}, c2[4][4] = {};
  uint32_t wrOff = 0u, rdOff = 0u; int wrIdx = 0, rdIdx = 0;
  if (kc > 0) { issue(0u, 0, 0); wrOff = STAGE_B; wrIdx = 1; }
  moe80::cp_commit();
  const int aScIdx0 = wm * 16 + g + (tig == 1 ? 8 : 0), bScBase = wn * 32 + g;
#pragma unroll 1
  for (int k = 0; k < kc; ++k) {
    moe80::cp_wait<0>(); __syncthreads();
    if (k + 1 < kc) { issue(wrOff, wrIdx, k + 1); wrOff = (wrOff + STAGE_B == RING_B) ? 0u : wrOff + STAGE_B; wrIdx ^= 1; moe80::cp_commit(); }
#pragma unroll
    for (int sk = 0; sk < 2; ++sk) {
      const uint32_t dCol = (uint32_t)(sk * 32);
      uint32_t af[4]; moe80::ldsm4(af, (aOff0 ^ dCol) + rdOff);
      const uint2 sv = (tig < 2) ? smScA[rdIdx][aScIdx0] : make_uint2(0u, 0u);
      const uint32_t sa = sk ? sv.y : sv.x;
#pragma unroll
      for (int nj = 0; nj < 2; ++nj) {
        const uint2 s1 = (tig == 0) ? smScB1[rdIdx][bScBase + nj * 16]     : make_uint2(0u, 0u);
        const uint2 s2 = (tig == 0) ? smScB1[rdIdx][bScBase + nj * 16 + 8] : make_uint2(0u, 0u);
        uint32_t bf[4]; moe80::ldsm4(bf, (b1Off0 ^ dCol) + rdOff + (uint32_t)(nj * 1024));
        mmaNv4_4x(c1[2 * nj],     af, bf[0], bf[1], sa, sk ? s1.y : s1.x);
        mmaNv4_4x(c1[2 * nj + 1], af, bf[2], bf[3], sa, sk ? s2.y : s2.x);
        const uint2 t1 = (tig == 0) ? smScB2[rdIdx][bScBase + nj * 16]     : make_uint2(0u, 0u);
        const uint2 t2 = (tig == 0) ? smScB2[rdIdx][bScBase + nj * 16 + 8] : make_uint2(0u, 0u);
        moe80::ldsm4(bf, (b2Off0 ^ dCol) + rdOff + (uint32_t)(nj * 1024));
        mmaNv4_4x(c2[2 * nj],     af, bf[0], bf[1], sa, sk ? t1.y : t1.x);
        mmaNv4_4x(c2[2 * nj + 1], af, bf[2], bf[3], sa, sk ? t2.y : t2.x);
      }
    }
    rdOff = (rdOff + STAGE_B == RING_B) ? 0u : rdOff + STAGE_B; rdIdx ^= 1;
  }
  __syncthreads();
  const int hN = N >> 1, sN = N >> 4;
  const int rA = wm * 16 + g, rB = rA + 8;
#pragma unroll
  for (int blk = 0; blk < 2; ++blk) {
    const int lc = wn * 32 + blk * 16;
    float va[4], vb[4]; uint32_t ma = 0u, mb = 0u;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int nj = blk * 2 + q;
      const float x0 = c1[nj][0], x1 = c1[nj][1], x2 = c1[nj][2], x3 = c1[nj][3];
      va[q * 2]     = (x0 * __fdividef(1.f, 1.f + __expf(-x0))) * c2[nj][0];
      va[q * 2 + 1] = (x1 * __fdividef(1.f, 1.f + __expf(-x1))) * c2[nj][1];
      vb[q * 2]     = (x2 * __fdividef(1.f, 1.f + __expf(-x2))) * c2[nj][2];
      vb[q * 2 + 1] = (x3 * __fdividef(1.f, 1.f + __expf(-x3))) * c2[nj][3];
      ma = max(ma, max(absBitsF32M(va[q * 2]), absBitsF32M(va[q * 2 + 1])));
      mb = max(mb, max(absBitsF32M(vb[q * 2]), absBitsF32M(vb[q * 2 + 1])));
    }
    ma = max(ma, __shfl_xor_sync(0xffffffffu, ma, 1)); ma = max(ma, __shfl_xor_sync(0xffffffffu, ma, 2));
    mb = max(mb, __shfl_xor_sync(0xffffffffu, mb, 1)); mb = max(mb, __shfl_xor_sync(0xffffffffu, mb, 2));
    float ia = 0.f, ib = 0.f;
    const uint8_t sa = ue4m3ScaleFast(ma, ia), sb = ue4m3ScaleFast(mb, ib);
    smem[rA * 32 + (lc >> 1) + tig]     = (sa == 0x7fu) ? 0x77u : cvtE2m1x2(va[0] * ia, va[1] * ia);
    smem[rA * 32 + (lc >> 1) + 4 + tig] = (sa == 0x7fu) ? 0x77u : cvtE2m1x2(va[2] * ia, va[3] * ia);
    smem[rB * 32 + (lc >> 1) + tig]     = (sb == 0x7fu) ? 0x77u : cvtE2m1x2(vb[0] * ib, vb[1] * ib);
    smem[rB * 32 + (lc >> 1) + 4 + tig] = (sb == 0x7fu) ? 0x77u : cvtE2m1x2(vb[2] * ib, vb[3] * ib);
    if (tig == 0 && rows[rA] >= 0 && n0 + lc < N) HbSc[(sBase + (size_t)rA) * (size_t)sN + (size_t)((n0 + lc) >> 4)] = sa;
    if (tig == 0 && rows[rB] >= 0 && n0 + lc < N) HbSc[(sBase + (size_t)rB) * (size_t)sN + (size_t)((n0 + lc) >> 4)] = sb;
  }
  __syncthreads();
  for (int q = tid; q < BM * 2; q += NTHR) {
    const int r = q >> 1, c16o = (q & 1) << 4;
    if (rows[r] >= 0 && n0 < N)
      *reinterpret_cast<uint4*>(HbQ + (sBase + (size_t)r) * (size_t)hN + (size_t)(n0 >> 1) + (size_t)c16o) =
          *reinterpret_cast<const uint4*>(smem + r * 32 + c16o);
  }
#else
  (void)AQ; (void)ASc; (void)slotPos; (void)W1Q; (void)W1Sc; (void)W2Q; (void)W2Sc;
  (void)wStride; (void)wsStride; (void)N; (void)C; (void)tileExpert; (void)nTiles;
  (void)sharedP; (void)HbQ; (void)HbSc; __trap();
#endif
}
#else
;
#endif

template <bool SHARED, bool OUT_MX8>
__global__ void __launch_bounds__(128, 4)
groupedDown120Nv4Bm32K(const uint8_t* __restrict__ HbQ, const uint8_t* __restrict__ HbSc,
                       const int* __restrict__ slotPos,
                       const uint8_t* __restrict__ W3Q, const uint8_t* __restrict__ W3Sc,
                       long long wStride, long long wsStride, int N, int K,
                       const int* __restrict__ tileExpert, const int* __restrict__ nTiles,
                       size_t sharedP, void* __restrict__ outQ, uint8_t* __restrict__ outSc) 
#if LF_OFOLD_OWN(9)
{
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) && OFOLD_MOE120_PTX_OK
  constexpr int BM = 32, BN = 128, ST = 2, NTHR = 128, NJ = 4;
  constexpr uint32_t SA_B = BM * 64, SB_B = BN * 64, STAGE_B = SA_B + SB_B, RING_B = ST * STAGE_B;
  const int tile = (int)blockIdx.x, n0 = (int)blockIdx.y * BN;
  const size_t sBase = (size_t)tile * (size_t)BM;
  if constexpr (!SHARED) { if (tile >= *nTiles) return; }
  else { if (sBase >= sharedP) return; }
  const int e = SHARED ? 0 : tileExpert[tile];
  const uint8_t* w3 = W3Q + (long long)e * wStride;
  const uint8_t* w3s = W3Sc + (long long)e * wsStride;

  __shared__ __align__(64) uint8_t smem[RING_B];
  __shared__ uint2 smScA[ST][BM], smScB[ST][BN];
  __shared__ int rows[BM];
  const int tid = (int)threadIdx.x;
  if (tid < BM) {
    const size_t s = sBase + (size_t)tid;
    rows[tid] = SHARED ? (s < sharedP ? (int)s : -1) : slotPos[s];
  }
  __syncthreads();
  const int warp = tid >> 5, lane = tid & 31, wm = warp & 1, wn = warp >> 1;
  const int g = lane >> 2, tig = lane & 3, hK = K >> 1, sK = K >> 4, kc = (K + 127) >> 7;
  const uint32_t smBase = moe80::su32(smem);
  const int c16 = (tid & 3) << 4, r0 = tid >> 2;
  const uint32_t dA0 = smBase + sw64b(r0, c16), dB0 = smBase + SA_B + sw64b(r0, c16);
  const bool okA = (rows[r0] >= 0);
  const uint8_t* gA  = HbQ  + (sBase + (size_t)r0) * (size_t)hK + c16;
  const uint8_t* gAs = HbSc + (sBase + (size_t)r0) * (size_t)sK;
  const uint8_t *gB[4], *gBs[4]; bool okB[4];
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const int n = n0 + r0 + p * 32; okB[p] = (n < N);
    gB[p]  = w3  + (size_t)(okB[p] ? n : 0) * (size_t)hK + c16;
    gBs[p] = w3s + (size_t)(okB[p] ? n : 0) * (size_t)sK;
  }
  const uint32_t aOff0 = smBase + sw64b(wm * 16 + (lane & 15), (lane >> 4) << 4);
  const uint32_t bOff0 = smBase + SA_B + sw64b(wn * 64 + (lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);
  auto issue = [&](uint32_t stByte, int stIdx, int k) {
    const int kByte = k * 64, kb0 = k * 8;
    const bool okK = (kByte + c16 < hK), okScHi = (kb0 + 4 < sK);
    moe80::cp16(dA0 + stByte, gA + kByte, okA && okK);
#pragma unroll
    for (int p = 0; p < 4; ++p) moe80::cp16(dB0 + stByte + (uint32_t)(p * 32 * 64), gB[p] + kByte, okB[p] && okK);
    if ((tid & 3) == 0) {
      uint2 sa = make_uint2(0u, 0u);
      if (okA) { sa.x = *reinterpret_cast<const uint32_t*>(gAs + kb0); if (okScHi) sa.y = *reinterpret_cast<const uint32_t*>(gAs + kb0 + 4); }
      smScA[stIdx][r0] = sa;
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        uint2 sv = make_uint2(0u, 0u);
        if (okB[p]) { sv.x = *reinterpret_cast<const uint32_t*>(gBs[p] + kb0); if (okScHi) sv.y = *reinterpret_cast<const uint32_t*>(gBs[p] + kb0 + 4); }
        smScB[stIdx][r0 + p * 32] = sv;
      }
    }
  };
  float acc[2 * NJ][4] = {};
  uint32_t wrOff = 0u, rdOff = 0u; int wrIdx = 0, rdIdx = 0;
  if (kc > 0) { issue(0u, 0, 0); wrOff = STAGE_B; wrIdx = 1; }
  moe80::cp_commit();
  const int aScIdx0 = wm * 16 + g + (tig == 1 ? 8 : 0), bScBase = wn * 64 + g;
#pragma unroll 1
  for (int k = 0; k < kc; ++k) {
    moe80::cp_wait<0>(); __syncthreads();
    if (k + 1 < kc) { issue(wrOff, wrIdx, k + 1); wrOff = (wrOff + STAGE_B == RING_B) ? 0u : wrOff + STAGE_B; wrIdx ^= 1; moe80::cp_commit(); }
    const uint2 saPack = (tig < 2) ? smScA[rdIdx][aScIdx0] : make_uint2(0u, 0u);
#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
      const uint32_t xSw = kh ? 32u : 0u;
      uint32_t af[4]; moe80::ldsm4(af, (aOff0 ^ xSw) + rdOff);
      const uint32_t sak = kh ? saPack.y : saPack.x;
#pragma unroll
      for (int nj = 0; nj < NJ; ++nj) {
        uint32_t bf[4]; moe80::ldsm4(bf, (bOff0 ^ xSw) + rdOff + (uint32_t)(nj * 1024));
        const uint2 sb0 = (tig == 0) ? smScB[rdIdx][bScBase + nj * 16]     : make_uint2(0u, 0u);
        const uint2 sb1 = (tig == 0) ? smScB[rdIdx][bScBase + nj * 16 + 8] : make_uint2(0u, 0u);
        mmaNv4_4x(acc[2 * nj],     af, bf[0], bf[1], sak, kh ? sb0.y : sb0.x);
        mmaNv4_4x(acc[2 * nj + 1], af, bf[2], bf[3], sak, kh ? sb1.y : sb1.x);
      }
    }
    rdOff = (rdOff + STAGE_B == RING_B) ? 0u : rdOff + STAGE_B; rdIdx ^= 1;
  }
  __syncthreads();
  if constexpr (OUT_MX8) {
    const int nKbOut = N >> 5;
    const int rA = wm * 16 + g, rB = rA + 8;
    uint32_t scA = 0u, scB = 0u;
#pragma unroll
    for (int blk = 0; blk < 2; ++blk) {
      const int lcol0 = wn * 64 + blk * 32;
      uint32_t mua = 0u, mub = 0u;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int nj = blk * 4 + q;
        mua = max(mua, max(absBitsF32M(acc[nj][0]), absBitsF32M(acc[nj][1])));
        mub = max(mub, max(absBitsF32M(acc[nj][2]), absBitsF32M(acc[nj][3])));
      }
      mua = max(mua, __shfl_xor_sync(0xffffffffu, mua, 1)); mua = max(mua, __shfl_xor_sync(0xffffffffu, mua, 2));
      mub = max(mub, __shfl_xor_sync(0xffffffffu, mub, 1)); mub = max(mub, __shfl_xor_sync(0xffffffffu, mub, 2));
      const uint32_t ca = ue8m0OfM(__uint_as_float(mua)), cb = ue8m0OfM(__uint_as_float(mub));
      const float inva = ue8m0InvM(ca), invb = ue8m0InvM(cb);
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int nj = blk * 4 + q;
        uint16_t pa = 0u, pb = 0u;
        if (ca >= 1u && ca <= 253u) { __nv_fp8x2_e4m3 p2(make_float2(acc[nj][0] * inva, acc[nj][1] * inva)); pa = *reinterpret_cast<const uint16_t*>(&p2); }
        else if (ca == 0xFFu) pa = 0x7f7fu;
        if (cb >= 1u && cb <= 253u) { __nv_fp8x2_e4m3 p2(make_float2(acc[nj][2] * invb, acc[nj][3] * invb)); pb = *reinterpret_cast<const uint16_t*>(&p2); }
        else if (cb == 0xFFu) pb = 0x7f7fu;
        *reinterpret_cast<uint16_t*>(&smem[rA * BN + lcol0 + q * 8 + tig * 2]) = pa;
        *reinterpret_cast<uint16_t*>(&smem[rB * BN + lcol0 + q * 8 + tig * 2]) = pb;
      }
      scA |= (ca << (blk * 8)); scB |= (cb << (blk * 8));
    }
    const int colBase = n0 + wn * 64;
    if (rows[rA] >= 0 && colBase < N && tig == 0) *reinterpret_cast<uint16_t*>(&outSc[(sBase + (size_t)rA) * (size_t)nKbOut + (size_t)(colBase >> 5)]) = (uint16_t)scA;
    if (rows[rB] >= 0 && colBase < N && tig == 0) *reinterpret_cast<uint16_t*>(&outSc[(sBase + (size_t)rB) * (size_t)nKbOut + (size_t)(colBase >> 5)]) = (uint16_t)scB;
    __syncthreads();
    uint8_t* dstQ = reinterpret_cast<uint8_t*>(outQ);
    constexpr int VPR = BN / 16;
    for (int q = tid; q < BM * VPR; q += NTHR) {
      const int r = q / VPR, c = (q % VPR) * 16;
      if (rows[r] >= 0 && n0 + c < N)
        *reinterpret_cast<uint4*>(dstQ + (sBase + (size_t)r) * (size_t)N + (size_t)(n0 + c)) =
            *reinterpret_cast<const uint4*>(&smem[r * BN + c]);
    }
  } else {
    float* epiPtr = reinterpret_cast<float*>(smem);
    const int rA = wm * 16 + g, rB = rA + 8;
#pragma unroll
    for (int nj = 0; nj < 2 * NJ; ++nj) {
      const int col = wn * 64 + nj * 8 + tig * 2;
      epiPtr[rA * BN + col]     = acc[nj][0];
      epiPtr[rA * BN + col + 1] = acc[nj][1];
      epiPtr[rB * BN + col]     = acc[nj][2];
      epiPtr[rB * BN + col + 1] = acc[nj][3];
    }
    __syncthreads();
    float* outF = reinterpret_cast<float*>(outQ);
    for (int q = tid; q < BM * (BN / 4); q += NTHR) {
      const int r = q / (BN / 4), c = (q % (BN / 4)) * 4;
      if (rows[r] >= 0 && n0 + c < N)
        *reinterpret_cast<float4*>(outF + (sBase + (size_t)r) * (size_t)N + (size_t)(n0 + c)) =
            *reinterpret_cast<const float4*>(&epiPtr[r * BN + c]);
    }
  }
#else
  (void)HbQ; (void)HbSc; (void)slotPos; (void)W3Q; (void)W3Sc;
  (void)wStride; (void)wsStride; (void)N; (void)K; (void)tileExpert; (void)nTiles;
  (void)sharedP; (void)outQ; (void)outSc; __trap();
#endif
}
#else
;
#endif
#endif  // LF_OFOLD_MOE120_NV4_BM32 && LF_OFOLD_MOE120_NV4_MODE == 2

struct Nv4State {
  std::map<std::tuple<const half*, size_t, int>, WPack> wCache;
  int boundDev = -1, devOk = 0; bool hooked = false;
  void clear() {
    for (auto& kv : wCache) { if (kv.second.q) CK(lfFree(kv.second.q)); if (kv.second.sc) CK(lfFree(kv.second.sc)); }
    wCache.clear(); devOk = 0; boundDev = -1;
  }
  bool ready() {
    if (userNoFp8()) return false;
    int dev = 0; CK(cudaGetDevice(&dev));
    if (dev != boundDev) { if (capturingNow()) return false; clear(); boundDev = dev; }
    if (devOk != 0) return devOk > 0;
    if (capturingNow()) return false;
    cudaDeviceProp pr{}; CK(cudaGetDeviceProperties(&pr, dev));
    if (!(pr.major == 12 && pr.minor == 0)) { devOk = -1; return false; }
    // Verify loaded cubin/PTX capabilities and configure dynamic shared memory outside capture.
    const bool ok =
        probeSm120aBuild() &&
        probeKernel120(quantRowHalfToNv4K, pr, 256, 0, 120) &&
        probeKernel120(routeAndPrep120Nv4K<16>, pr, 128, 0, 120) &&
        probeKernel120(routeAndPrep120Nv4K<32>, pr, 128, 0, 120) &&
#if LF_OFOLD_MOE120_NV4_MODE == 1
        probeKernel120(groupedUp120Mx8ToNv4K<false>, pr, 256, 2 * 16384, 120) &&
        probeKernel120(groupedUp120Mx8ToNv4K<true>,  pr, 256, 2 * 16384, 120) &&
#elif LF_OFOLD_MOE120_NV4_MODE == 2
        probeKernel120(groupedUp120Nv4K<false>, pr, 256, 2 * 16384, 120) &&
        probeKernel120(groupedUp120Nv4K<true>,  pr, 256, 2 * 16384, 120) &&
#endif
        probeKernel120(groupedDown120Nv4Y8K<false, true,  true>,  pr, 128, 2 * 12288, 120) &&
        probeKernel120(groupedDown120Nv4Y8K<true,  false, false>, pr, 128, 2 * 12288, 120) &&
#if LF_OFOLD_MOE120_SHARED_BF16 && LF_OFOLD_MOE120_COMBINE_DUALLN
        probeKernel120(groupedDown120Nv4Y8K<true,  false, false, true>, pr, 128, 2 * 12288, 120) &&
#if LF_OFOLD_NV4_FUSE_SHARED && LF_OFOLD_MOE120_NV4_MODE == 2 && LF_OFOLD_MOE120_SHARED_BF16 && LF_OFOLD_MOE120_COMBINE_DUALLN
        probeKernel120(groupedUp120Nv4FusedK, pr, 256, 2 * 16384, 120) &&
        probeKernel120(groupedDown120Nv4Y8FusedK, pr, 256, 2 * 16384, 120) &&
#endif
#endif
#if LF_OFOLD_MOE120_NV4_BM32 && LF_OFOLD_MOE120_NV4_MODE == 2
        probeKernel120(groupedUp120Nv4Bm32K<false>, pr, 128, 0, 120) &&
        probeKernel120(groupedUp120Nv4Bm32K<true>,  pr, 128, 0, 120) &&
        probeKernel120(groupedDown120Nv4Bm32K<false, true>,  pr, 128, 0, 120) &&
        probeKernel120(groupedDown120Nv4Bm32K<true,  false>, pr, 128, 0, 120) &&
#endif
        probeKernel120(combine80Mx8K, pr, 128, 0, 80);
    if (!ok) { devOk = -1; return false; }
    if (!hooked) { FORGET_HOOKS.push_back([this] { this->clear(); }); hooked = true; }
    devOk = 1; return true;
  }
  const WPack* getWeightNv4(const half* wH, size_t rows, int K) {
    auto key = std::make_tuple(wH, rows, K);
    auto it = wCache.find(key);
    if (it != wCache.end()) return it->second.ok ? &it->second : nullptr;
    if (capturingNow() || !wH || (K & 63) != 0 || (((uintptr_t)wH & 15u) != 0)) return nullptr;
    WPack wp{}; wp.rows = rows; wp.K = K;
    const size_t qBytes = rows * (size_t)(K >> 1), sBytes = rows * (size_t)(K >> 4);
    cudaError_t e1 = keptMalloc(&wp.q, qBytes);
    cudaError_t e2 = (e1 == cudaSuccess) ? keptMalloc(&wp.sc, sBytes) : e1;
    if (e1 != cudaSuccess || e2 != cudaSuccess) {
      (void)cudaGetLastError();
      if (wp.q) CK(lfFree(wp.q)); if (wp.sc) CK(lfFree(wp.sc));
      return nullptr;
    }
    quantRowHalfToNv4K<<<(unsigned)((rows + 7u) / 8u), 256, 0, STREAM>>>(wH, wp.q, wp.sc, rows, K);
    wp.ok = true;
    it = wCache.emplace(key, wp).first;
    return &it->second;
  }
};
inline Nv4State& nv4St() { static LF_TLS Nv4State s; return s; }

inline bool moeSwiglu120Nv4(const L& ff, const float* x, float* out, size_t P, int C, int Hd,
                            const Wp& w1, const Wp& w2, const Wp& w3, const int* groups, const float* valid
#if LF_OFOLD_TRI_ROUTE_FUSE
                            , const PreRoute120* pre = nullptr
#endif
                            ) {
  if (EXACT || skip() || !groups || !st().ready() || !nv4St().ready()) return false;
  if ((C % 128) != 0 || (Hd % 64) != 0 || C < 128 || Hd < 64) return false;
#if LF_OFOLD_TRI_ROUTE_FUSE
  constexpr int kWantQMode = (LF_OFOLD_MOE120_NV4_MODE == 2) ? 1 : 0;
  if (pre && (!validPreRoute120(pre) || pre->qMode != kWantQMode)) return false;
  if ((!pre && !x) || (((uintptr_t)(pre ? reinterpret_cast<const void*>(pre->xQ) : reinterpret_cast<const void*>(x)) | (uintptr_t)out) & 15u) != 0) return false;
#else
  if ((((uintptr_t)x | (uintptr_t)out) & 15u) != 0) return false;
#endif
  const L se = ff.sub("shared_expert");
  const Wp sw1 = se("gate_projection/weight"), sw2 = se("value_projection/weight"), sw3 = se("output_projection/weight");
  const Wp wRouter = ff("router/weight"), rbW = ff("routing_bias"), gbW = ff("global_routing_bias");
  if (!w1.h || !w2.h || !w3.h || !sw1.h || !sw2.h || !sw3.h || !wRouter.h || !rbW.f || !gbW.f) return false;
  if ((((uintptr_t)wRouter.h | (uintptr_t)rbW.f | (uintptr_t)gbW.f) & 15u) != 0) return false;
  const int bm0 = moe80::chooseBM80(std::min<size_t>(P, 16384u), C, Hd);
#if LF_OFOLD_MOE120_NV4_BM32 && LF_OFOLD_MOE120_NV4_MODE == 2
#if LF_OFOLD_TRI_ROUTE_FUSE
  const bool useBm32 = (bm0 == 32 && !pre && P <= 1500u);
#else
  const bool useBm32 = (bm0 == 32 && P <= 1500u);
#endif
  if (bm0 != 128 && !useBm32) return false;
#else
  if (bm0 != 128) return false;
#endif

#if LF_OFOLD_MOE120_NV4_MODE == 1
  const WPack* pw1 = st().getWeight(w1.h, (size_t)NE * (size_t)Hd, C);
  const WPack* pw2 = st().getWeight(w2.h, (size_t)NE * (size_t)Hd, C);
  const WPack* psw1 = st().getWeight(sw1.h, (size_t)Hd, C);
  const WPack* psw2 = st().getWeight(sw2.h, (size_t)Hd, C);
#else
  const WPack* pw1 = nv4St().getWeightNv4(w1.h, (size_t)NE * (size_t)Hd, C);
  const WPack* pw2 = nv4St().getWeightNv4(w2.h, (size_t)NE * (size_t)Hd, C);
  const WPack* psw1 = nv4St().getWeightNv4(sw1.h, (size_t)Hd, C);
  const WPack* psw2 = nv4St().getWeightNv4(sw2.h, (size_t)Hd, C);
#endif
  const WPack* pw3 = nv4St().getWeightNv4(w3.h, (size_t)NE * (size_t)C, Hd);
  const WPack* psw3 = nv4St().getWeightNv4(sw3.h, (size_t)C, Hd);
  if (!pw1 || !pw2 || !pw3 || !psw1 || !psw2 || !psw3) return false;

  const size_t cap = (size_t)192 << 20;
  const size_t fixed = 8192 + (size_t)(NE + 1) * 128 * (4 + (size_t)C + (size_t)Hd);
  const size_t perRow = 4 * (2 * (size_t)TOPK + 1) + 4 * (size_t)TOPK
                      + (size_t)C + (size_t)(C >> 4)
                      + (size_t)TOPK * ((size_t)C + (size_t)(C >> 5) + (size_t)(Hd >> 1) + (size_t)(Hd >> 4));
  if (fixed >= cap || perRow > cap - fixed) return false;
  size_t calcPage = std::max<size_t>(1, std::min<size_t>(P, std::min<size_t>(16384u, (cap - fixed) / perRow)));
#if LF_OFOLD_MOE120_COMBINE_DUALLN
  if (cdlHook().fn && calcPage >= 128u && calcPage < P) calcPage &= ~size_t(127u);
#endif
#if LF_OFOLD_TRI_ROUTE_FUSE
  const size_t page = pre ? pre->page : calcPage;
#else
  const size_t page = calcPage;
#endif
#if LF_OFOLD_MOE120_NV4_BM32 && LF_OFOLD_MOE120_NV4_MODE == 2
  const int maxBm = useBm32 ? 32 : 128;
#else
  const int maxBm = 128;
#endif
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
  const size_t nYbq = align64(maxSlots * (size_t)C), nYbsc = align64(maxSlots * (size_t)(C >> 5));
  PageBuffer<uint8_t> yBufPage(nYbq + nYbsc);
  uint8_t* yBuf = yBufPage.p;
  if (!yBuf) return false;
  uint8_t* YbQ = yBuf; uint8_t* YbSc = yBuf + nYbq;
#if LF_OFOLD_MOE120_NV4_MODE == 1
  const size_t xQStride = (size_t)C, xScStride = (size_t)(C >> 5);
  const long long wUpSt = (long long)Hd * C, wsUpSt = (long long)Hd * (C >> 5);
#else
  const size_t xQStride = (size_t)(C >> 1), xScStride = (size_t)(C >> 4);
  const long long wUpSt = (long long)Hd * (C >> 1), wsUpSt = (long long)Hd * (C >> 4);
#endif
#if LF_OFOLD_TRI_ROUTE_FUSE
  const size_t nXq = pre ? 0u : align64(page * xQStride), nXsc = pre ? 0u : align64(page * xScStride);
#else
  const size_t nXq = align64(page * xQStride), nXsc = align64(page * xScStride);
#endif
#if LF_OFOLD_NV4_FUSE_SHARED && LF_OFOLD_MOE120_NV4_MODE == 2 && LF_OFOLD_MOE120_SHARED_BF16 && LF_OFOLD_MOE120_COMBINE_DUALLN
  const size_t hbSharedOff = maxSlots;
  // Fused Up must retain both hidden matrices until Down. The ordinary
  // page estimate budgets one. Keep the serial route for a page (including
  // a pre-routed one) where the second allocation would exceed the cap.
  const size_t sharedRows = (page + 127u) & ~size_t(127u);
  const size_t fusedRows = maxSlots + sharedRows;
  const size_t otherBytes = (nMeta + nSel + nSlots) * sizeof(int) + nSel * sizeof(float)
                          + nYbq + nYbsc + nXq + nXsc;
  const bool fusedRoom = maxBm == 128 && cdlHook().fn && C == 512 && otherBytes <= cap &&
      align64(fusedRows * (size_t)(Hd >> 1)) + align64(fusedRows * (size_t)(Hd >> 4)) <= cap - otherBytes;
  const size_t hbRows = fusedRoom ? fusedRows : std::max(maxSlots, sharedRows);
#else
  const size_t hbRows = std::max(maxSlots, (page + 127u) & ~size_t(127u));
#endif
  const size_t nHbq = align64(hbRows * (size_t)(Hd >> 1)), nHbsc = align64(hbRows * (size_t)(Hd >> 4));
  PageBuffer<uint8_t> qBufPage(nXq + nXsc + nHbq + nHbsc);
  uint8_t* qBuf = qBufPage.p;
  if (!qBuf) return false;
  uint8_t* xQ = qBuf; uint8_t* xSc = xQ + nXq; uint8_t* HbQ = xSc + nXsc; uint8_t* HbSc = HbQ + nHbq;
  const long long wDnSt = (long long)C * (Hd >> 1), wsDnSt = (long long)C * (Hd >> 4);

  for (size_t p0 = 0; p0 < P; p0 += page) {
    const size_t np = std::min(page, P - p0);
    float* op = out + p0 * (size_t)C;
    const float* vp = valid ? valid + p0 : nullptr;
#if LF_OFOLD_MOE120_NV4_BM32 && LF_OFOLD_MOE120_NV4_MODE == 2
    const int bm = useBm32 ? 32 : 128;
#else
    const int bm = 128;
#endif
    const unsigned tiles = (unsigned)((np * TOPK + (size_t)NE * bm) / bm);
#if LF_OFOLD_MOE120_SHARED_BF16 && LF_OFOLD_MOE120_COMBINE_DUALLN
    bool useSharedBf16 = false;
#endif
#if LF_OFOLD_TRI_ROUTE_FUSE
    if (pre) {
      const size_t subIdx = p0 / page;
      counts = pre->counts + subIdx * (size_t)NE;
      sel = pre->sel + p0 * (size_t)TOPK;
      wsel = pre->wsel + p0 * (size_t)TOPK;
      xQ = pre->xQ + p0 * xQStride;
      xSc = pre->xSc + p0 * xScStride;
    } else
#endif
    {
      const float* xp = x + p0 * (size_t)C;
      zero(counts, NE * 4);
#if LF_OFOLD_MOE120_NV4_MODE == 1
      if (np < 4096u) routeAndPrep120Mx8K<16><<<blocks(np, 16), 128, 0, STREAM>>>(xp, wRouter.h, groups + p0, vp, rbW.f, gbW.f, sel, wsel, counts, xQ, xSc, np, C);
      else            routeAndPrep120Mx8K<32><<<blocks(np, 32), 128, 0, STREAM>>>(xp, wRouter.h, groups + p0, vp, rbW.f, gbW.f, sel, wsel, counts, xQ, xSc, np, C);
#else
      if (np < 4096u) routeAndPrep120Nv4K<16><<<blocks(np, 16), 128, 0, STREAM>>>(xp, wRouter.h, groups + p0, vp, rbW.f, gbW.f, sel, wsel, counts, xQ, xSc, np, C);
      else            routeAndPrep120Nv4K<32><<<blocks(np, 32), 128, 0, STREAM>>>(xp, wRouter.h, groups + p0, vp, rbW.f, gbW.f, sel, wsel, counts, xQ, xSc, np, C);
#endif
    }
    moe80::scan80V2K<<<1, 256, 0, STREAM>>>(counts, offset, cursor, tileExpert, nTiles, slotPos, moe80::bmShiftOf(bm));
    moe80::assign80K<<<blocks(np * TOPK, 128), 128, 0, STREAM>>>(sel, offset, cursor, slotPos, (uint32_t)(np * TOPK));
#if LF_OFOLD_MOE120_NV4_BM32 && LF_OFOLD_MOE120_NV4_MODE == 2
    if (useBm32) {
      const unsigned sTiles32 = (unsigned)((np + 31u) / 32u);
      groupedUp120Nv4Bm32K<true><<<dim3((unsigned)(Hd / 64), sTiles32), 128, 0, STREAM>>>(xQ, xSc, nullptr, psw1->q, psw1->sc, psw2->q, psw2->sc, 0, 0, Hd, C, nullptr, nullptr, np, HbQ, HbSc);
      groupedDown120Nv4Bm32K<true, false><<<dim3(sTiles32, (unsigned)(C / 128)), 128, 0, STREAM>>>(HbQ, HbSc, nullptr, psw3->q, psw3->sc, 0, 0, C, Hd, nullptr, nullptr, np, op, nullptr);
      groupedUp120Nv4Bm32K<false><<<dim3((unsigned)(Hd / 64), tiles), 128, 0, STREAM>>>(xQ, xSc, slotPos, pw1->q, pw1->sc, pw2->q, pw2->sc, wUpSt, wsUpSt, Hd, C, tileExpert, nTiles, 0, HbQ, HbSc);
      groupedDown120Nv4Bm32K<false, true><<<dim3(tiles, (unsigned)(C / 128)), 128, 0, STREAM>>>(HbQ, HbSc, slotPos, pw3->q, pw3->sc, wDnSt, wsDnSt, C, Hd, tileExpert, nTiles, 0, YbQ, YbSc);
    } else
#endif
    {
      const unsigned sTiles128 = (unsigned)((np + 127u) / 128u), sTiles64 = (unsigned)((np + 63u) / 64u);
#if LF_OFOLD_NV4_FUSE_SHARED && LF_OFOLD_MOE120_NV4_MODE == 2 && LF_OFOLD_MOE120_SHARED_BF16 && LF_OFOLD_MOE120_COMBINE_DUALLN
      useSharedBf16 = (cdlHook().fn && C == 512 && cdlHook().rowsDone == p0 &&
                                  (p0 & 127u) == 0 && (p0 + np == P || (np & 127u) == 0) &&
                                  (((uintptr_t)op | (uintptr_t)YbQ) & 15u) == 0);
      if (fusedRoom && useSharedBf16 && (size_t)sTiles128 + tiles <= 65535u) {
        groupedUp120Nv4FusedK<<<dim3((unsigned)(Hd / 64), sTiles128 + tiles), 256, 2 * 16384, STREAM>>>(
            xQ, xSc, slotPos, pw1->q, pw1->sc, pw2->q, pw2->sc, psw1->q, psw1->sc, psw2->q, psw2->sc,
            wUpSt, wsUpSt, Hd, C, tileExpert, nTiles, np, sTiles128, hbSharedOff, HbQ, HbSc);
        groupedDown120Nv4Y8FusedK<<<dim3((unsigned)(C / 128), sTiles128 + tiles), 256, 2 * 16384, STREAM>>>(
            HbQ, HbSc, slotPos, pw3->q, pw3->sc, psw3->q, psw3->sc,
            wDnSt, wsDnSt, C, Hd, tileExpert, nTiles, np, sTiles128, hbSharedOff, op, YbQ, YbSc);
      } else
#endif
      {
#if LF_OFOLD_MOE120_NV4_MODE == 1
        groupedUp120Mx8ToNv4K<true><<<dim3(sTiles128, (unsigned)(Hd / 64)), 256, 2 * 16384, STREAM>>>(xQ, xSc, nullptr, psw1->q, psw1->sc, psw2->q, psw2->sc, 0, 0, Hd, C, nullptr, nullptr, np, HbQ, HbSc);
#else
        groupedUp120Nv4K<true><<<dim3(sTiles128, (unsigned)(Hd / 64)), 256, 2 * 16384, STREAM>>>(xQ, xSc, nullptr, psw1->q, psw1->sc, psw2->q, psw2->sc, 0, 0, Hd, C, nullptr, nullptr, np, HbQ, HbSc);
#endif
#if LF_OFOLD_MOE120_SHARED_BF16 && LF_OFOLD_MOE120_COMBINE_DUALLN
        useSharedBf16 = (cdlHook().fn && C == 512 && cdlHook().rowsDone == p0 &&
                                    (p0 & 127u) == 0 && (p0 + np == P || (np & 127u) == 0) &&
                                    (((uintptr_t)op | (uintptr_t)YbQ) & 15u) == 0);
        if (useSharedBf16) {
          groupedDown120Nv4Y8K<true, false, false, true><<<dim3((unsigned)(C / 128), sTiles64), 128, 2 * 12288, STREAM>>>(HbQ, HbSc, nullptr, psw3->q, psw3->sc, 0, 0, C, Hd, nullptr, nullptr, np, op, nullptr);
        } else
#endif
        groupedDown120Nv4Y8K<true, false, false><<<dim3((unsigned)(C / 128), sTiles64), 128, 2 * 12288, STREAM>>>(HbQ, HbSc, nullptr, psw3->q, psw3->sc, 0, 0, C, Hd, nullptr, nullptr, np, op, nullptr);
#if LF_OFOLD_MOE120_NV4_MODE == 1
        groupedUp120Mx8ToNv4K<false><<<dim3(tiles, (unsigned)(Hd / 64)), 256, 2 * 16384, STREAM>>>(xQ, xSc, slotPos, pw1->q, pw1->sc, pw2->q, pw2->sc, wUpSt, wsUpSt, Hd, C, tileExpert, nTiles, 0, HbQ, HbSc);
#else
        groupedUp120Nv4K<false><<<dim3(tiles, (unsigned)(Hd / 64)), 256, 2 * 16384, STREAM>>>(xQ, xSc, slotPos, pw1->q, pw1->sc, pw2->q, pw2->sc, wUpSt, wsUpSt, Hd, C, tileExpert, nTiles, 0, HbQ, HbSc);
#endif
        groupedDown120Nv4Y8K<false, true, true><<<dim3((unsigned)(C / 128), tiles * 2u), 128, 2 * 12288, STREAM>>>(HbQ, HbSc, slotPos, pw3->q, pw3->sc, wDnSt, wsDnSt, C, Hd, tileExpert, nTiles, 0, YbQ, YbSc);
      }
    }
#if LF_OFOLD_MOE120_COMBINE_DUALLN
    {
      auto& ch = cdlHook();
#if LF_OFOLD_MOE120_SHARED_BF16
      if (useSharedBf16) {
        ch.opIsBf16 = true;
        const bool okCdl = ch.fn(ch.ctx, p0, np, P, op, YbQ, YbSc, sel, wsel, vp);
        ch.opIsBf16 = false;
        if (!okCdl) lfFailJob("ofold: cdlHook declined after BF16 shared expert write");
        ch.rowsDone += np;
        continue;
      }
#endif
      if (ch.fn && C == 512 && ch.rowsDone == p0 &&
          ch.fn(ch.ctx, p0, np, P, op, YbQ, YbSc, sel, wsel, vp)) {
        ch.rowsDone += np;
        continue;
      }
    }
#endif
    combine80Mx8K<<<blocks(np, 4), 128, 0, STREAM>>>(op, YbQ, YbSc, sel, wsel, vp, np, C);
  }
  return true;
}

#else
inline bool moeSwiglu120Nv4(const L&, const float*, float*, size_t, int, int,
                            const Wp&, const Wp&, const Wp&, const int*, const float*) { return false; }
#endif  // OFOLD_MOE120_ACTIVE && OFOLD_MOE120_PTX_OK && LF_OFOLD_MOE120_MX8_USE_MX8 && LF_OFOLD_MOE120_NV4_MODE > 0
