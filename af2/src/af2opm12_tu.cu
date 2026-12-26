// af2opm12_tu.cu - Separate TU for Blackwell (sm_120a / sm_121a) single-kernel fused MXFP8 deep OPM (O=32, C=128) in cf-af2.
//   - Single GRP=8 template, 8 warps, 84,048 B SMEM, <=211 regs, 0 B spills, zero Pm DRAM traffic.
//   - 4x kind::mxf8f6f4 block-scaled MMA (native FP32 accum) on sm_120a/sm_121a; empty stub on sm_75..sm_100a & plain sm_120/121.
//   - Zero pointer aliasing hints, zero libcuda, C++17 thread-safe TMA resolver, pre-encoded tmL/tmR before launch.
//   - Overflow/NaN invariants: pre-fmaxf !isfinite traps, post-cast BF16 0x7f807f80u tie trap, zero-sync 0x7F/0xFF NaN poisoning in packer.
#include "af2opm12.h"
#if LF_AF2_OPM12
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cmath>
#include <cstring>
#include <type_traits>

namespace af2opm12 {

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
#define AF2OPM12_MX8_DEV 1
static __global__ void __launch_bounds__(32) af2Opm12ProbeK() {}
#else
#define AF2OPM12_MX8_DEV 0
static __global__ void af2Opm12ProbeK() {}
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

#if AF2OPM12_MX8_DEV
__device__ __forceinline__ uint32_t ue8m0Of(float amax) {
  uint32_t u; memcpy(&u, &amax, 4);
  const int code = (int)((u >> 23) & 0xFFu) - 8 + ((u & 0x7FFFFFu) > 0x600000u);
  return (uint32_t)(code < 1 ? 1 : code > 253 ? 253 : code);
}
__device__ __forceinline__ float ue8m0Inv(uint32_t code) {
  const uint32_t b = (254u - code) << 23; float f; memcpy(&f, &b, 4); return f;
}
__device__ __forceinline__ int permE(int kp) {
  return ((kp & 6) << 2) + ((kp >> 3) << 1) + (kp & 1);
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
__device__ __forceinline__ uint32_t e4x4(float a, float b, float c, float d) {
  const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return lo | (hi << 16);
}
template <int BID>
__device__ __forceinline__ void mx8(float* c, const uint32_t* a, uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  asm("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%11,0}, %12, {%11,0};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "n"(BID), "r"(sfb));
}
#endif

// 1. Pack L, R [S][n][32] f16 -> transposed TMA layouts (MXFP8) with pre-fmaxf !isfinite trap
static __global__ void __launch_bounds__(256)
opmPackLRMx8K(const half* L, const half* R,
              uint8_t* Lt8, uint32_t* sfL,
              uint8_t* Rt8, uint32_t* sfR,
              int n, int S, int Sp, int nI, int nJ, unsigned* ovf) {
#if AF2OPM12_MX8_DEV
  __shared__ __align__(16) half sm[2][128][40];
  const int tok = (int)blockIdx.x, kb = (int)blockIdx.y;
  const int s0 = kb * 128;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int side = warp >> 2, wloc = warp & 3;
  const int nLrows = nI * 512, nRrows = nJ * 128;

  if (tok >= n) {
    const int ib = tok >> 4, il = tok & 15;
    const int jb = tok >> 2, jl = tok & 3;
    if (side == 0 && ib < nI) {
      for (int c = wloc; c < 32; c += 4) {
        const size_t rL = (size_t)(ib * 4 + (c >> 3)) * 128 + il * 8 + (c & 7);
        *reinterpret_cast<uint32_t*>(Lt8 + rL * Sp + s0 + lane * 4) = 0u;
        if (lane == 0) sfL[(size_t)kb * nLrows + rL] = 0x7F7F7F7Fu;
      }
    } else if (side == 1 && jb < nJ) {
      for (int e = wloc; e < 32; e += 4) {
        const size_t rR = (size_t)jb * 128 + jl * 32 + e;
        *reinterpret_cast<uint32_t*>(Rt8 + rR * Sp + s0 + lane * 4) = 0u;
        if (lane == 0) sfR[(size_t)kb * nRrows + rR] = 0x7F7F7F7Fu;
      }
    }
    return;
  }

  const int ltid = tid & 127;
  const half* srcBase = (side == 0 ? L : R) + (size_t)tok * 32;
  const size_t sStride = (size_t)n * 32;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int idx = ltid + i * 128;
    const int sr = idx >> 2, c8 = (idx & 3) * 8;
    const int s = s0 + sr;
    const uint4 v = (s < S) ? *reinterpret_cast<const uint4*>(srcBase + (size_t)s * sStride + c8)
                            : make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(&sm[side][sr][c8]) = v;
  }
  __syncthreads();

  const int ib = tok >> 4, il = tok & 15;
  const int jb = tok >> 2, jl = tok & 3;
#pragma unroll
  for (int ch = wloc; ch < 32; ch += 4) {
    const float f0 = __half2float(sm[side][lane * 4 + 0][ch]);
    const float f1 = __half2float(sm[side][lane * 4 + 1][ch]);
    const float f2 = __half2float(sm[side][lane * 4 + 2][ch]);
    const float f3 = __half2float(sm[side][lane * 4 + 3][ch]);
    // emit warp-voted !isfinite trap strictly before any fmaxf reduction!
    const bool nf = !(isfinite(f0) && isfinite(f1) && isfinite(f2) && isfinite(f3));
    if (__any_sync(~0u, nf)) { if (lane == 0 && ovf) atomicExch(ovf, 1u); }
    float m = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
    m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
    m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
    m = fmaxf(m, __shfl_xor_sync(~0u, m, 4));
    const uint32_t code = ue8m0Of(m);
    const float inv = ue8m0Inv(code);
    const uint32_t q = e4x4(f0 * inv, f1 * inv, f2 * inv, f3 * inv);
    const uint32_t c0 = __shfl_sync(~0u, code, 0), c1 = __shfl_sync(~0u, code, 8);
    const uint32_t c2 = __shfl_sync(~0u, code, 16), c3 = __shfl_sync(~0u, code, 24);
    if (side == 0) {
      const size_t rL = (size_t)(ib * 4 + (ch >> 3)) * 128 + il * 8 + (ch & 7);
      *reinterpret_cast<uint32_t*>(Lt8 + rL * Sp + s0 + lane * 4) = q;
      if (lane == 0) sfL[(size_t)kb * nLrows + rL] = c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
    } else {
      const size_t rR = (size_t)jb * 128 + jl * 32 + ch;
      *reinterpret_cast<uint32_t*>(Rt8 + rR * Sp + s0 + lane * 4) = q;
      if (lane == 0) sfR[(size_t)kb * nRrows + rR] = c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
    }
  }
#else
  (void)L; (void)R; (void)Lt8; (void)sfL; (void)Rt8; (void)sfR; (void)n; (void)S; (void)Sp; (void)nI; (void)nJ; (void)ovf;
#endif
}

// 2. Zero-sync async W_out [1024][128] f16 -> w8 [128][1024] e4m3 (permuted e) + sfW [8][128] uint32.
//    non-finite weights set *ovf=1 AND poison w8=0x7F (E4M3 NaN) + sfW byte=0xFF (UE8M0 NaN)
//    so persistent resident caches propagate NaN on every subsequent call even with zero activations!
static __global__ void __launch_bounds__(256)
quantOpmOutWMx8K(const half* wOut, uint8_t* w8, uint32_t* sfW, unsigned* ovf) {
#if AF2OPM12_MX8_DEV
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= 128 * 8) return;
  const int col = idx >> 3, kb = idx & 7;
  uint32_t word = 0u;
  for (int sub = 0; sub < 4; ++sub) {
    const int c = kb * 4 + sub;
    bool nf = false;
#pragma unroll 1
    for (int e = 0; e < 32; ++e) nf |= !isfinite(__half2float(wOut[(size_t)(c * 32 + e) * 128 + col]));
    if (nf && ovf) atomicExch(ovf, 1u);
    float am = 0.f;
#pragma unroll 1
    for (int e = 0; e < 32; ++e) {
      const float fv = __half2float(wOut[(size_t)(c * 32 + e) * 128 + col]);
      if (isfinite(fv)) am = fmaxf(am, fabsf(fv));
    }
    const uint32_t code = nf ? 0xFFu : ue8m0Of(am);
    const float inv = nf ? 1.f : ue8m0Inv(code);
#pragma unroll 1
    for (int kp = 0; kp < 32; ++kp) {
      const int e = permE(kp);
      const float fv = __half2float(wOut[(size_t)(c * 32 + e) * 128 + col]);
      w8[(size_t)col * 1024 + c * 32 + kp] = isfinite(fv)
          ? (uint8_t)__nv_cvt_float_to_fp8(fv * inv, __NV_SATFINITE, __NV_E4M3)
          : 0x7Fu;
    }
    word |= code << (8 * sub);
  }
  sfW[(size_t)kb * 128 + col] = word;
#else
  (void)wOut; (void)w8; (void)sfW; (void)ovf;
#endif
}

// 3. Single-Kernel Fused MXFP8 OPM (BI=16, BJ=4, 64 pairs/CTA, 8 warps, GRP=8, 84,048 B SMEM)
constexpr int MX_ST_LR = 3, MX_ST_W = 2;
constexpr int MX_LR_A = 128 * 64, MX_LR_B = 128 * 64, MX_LR_STG = MX_LR_A + MX_LR_B;
constexpr int MX_SLAB_P = 64 * 64 + 64;
constexpr int MX_W_STG = 128 * 64;
constexpr size_t MX_OFF_LR   = 0;
constexpr size_t MX_OFF_P    = MX_OFF_LR + MX_ST_LR * MX_LR_STG;
constexpr size_t MX_OFF_W    = (MX_OFF_P + 4 * MX_SLAB_P + 511) & ~(size_t)511;
constexpr size_t MX_OFF_SFP  = MX_OFF_W + MX_ST_W * MX_W_STG;
constexpr size_t MX_OFF_BIAS = MX_OFF_SFP + 512;
constexpr size_t MX_OFF_BAR  = MX_OFF_BIAS + 512;
constexpr size_t MX_SMEM_CHK = 512 + MX_OFF_BAR + (2 * MX_ST_LR + 2 * MX_ST_W) * 8;
static_assert(MX_SMEM_CHK == MX_SMEM && MX_SMEM <= 101376 && (MX_OFF_LR & 511) == 0 && (MX_OFF_W & 511) == 0,
              "af2OpmFusedMx8K smem layout");

template <class PT>
static __global__ void __launch_bounds__(256, 1)
af2OpmFusedMx8K(const __grid_constant__ CUtensorMap tmL, const __grid_constant__ CUtensorMap tmR,
                const __grid_constant__ CUtensorMap tmW,
                const uint32_t* sfL, const uint32_t* sfR, const uint32_t* sfW,
                const float* bias, const float* norm, float invNorm,
                float* pair, int n, int Sp, int nI, int nJ, unsigned* ovf) {
#if AF2OPM12_MX8_DEV
  extern __shared__ __align__(1024) uint8_t smraw[];
  const uint32_t s0 = su(smraw);
  const uint32_t pad = (512u - (s0 & 511u)) & 511u;
  const uint32_t sb = s0 + pad;
  uint8_t* sg = smraw + pad;
  const uint32_t bars = sb + (uint32_t)MX_OFF_BAR;
  const uint32_t lrFull = bars, lrEmpty = bars + 8 * MX_ST_LR;
  const uint32_t wFull = lrEmpty + 8 * MX_ST_LR, wEmpty = wFull + 8 * MX_ST_W;

  constexpr int GRP = 8;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int lin = (int)blockIdx.x;
  const int grpTiles = GRP * nJ;
  const int grpId = lin / grpTiles, grpRem = lin - grpId * grpTiles;
  const int iStart = grpId * GRP, iSpan = min(GRP, nI - iStart);
  const int ib = iStart + (grpRem % iSpan), jb = grpRem / iSpan;
  const int i0 = ib * 16, j0 = jb * 4;
  const int nk = Sp >> 6, nk128 = Sp >> 7;
  const int nLrows = nI * 512, nRrows = nJ * 128;

  float* sBias = reinterpret_cast<float*>(sg + MX_OFF_BIAS);
  if (tid < 128) sBias[tid] = bias[tid];
  if (tid == 0) {
    for (int s = 0; s < MX_ST_LR; ++s) { mb_init(lrFull + 8 * s, 1); mb_init(lrEmpty + 8 * s, 8); }
    for (int s = 0; s < MX_ST_W; ++s)  { mb_init(wFull + 8 * s, 1);  mb_init(wEmpty + 8 * s, 8); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  const int wmC = warp >> 1, wnC = warp & 1;
  const int wmY = warp >> 2, wnY = warp & 3;

  float accY[2][4][4];
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) accY[i][j][0] = accY[i][j][1] = accY[i][j][2] = accY[i][j][3] = 0.f;

  auto off64A = [&](int rowBase, int mt, int kk) -> uint32_t {
    const int row = rowBase + mt * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ch = kk * 2 + (lane >> 4);
    return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
  };
  auto off64B = [&](int rowBase, int np, int kk) -> uint32_t {
    const int row = rowBase + np * 8 + (lane >> 4) * 8 + (lane & 7);
    const int ch = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
  };

  int uLR = 0, uW = 0;
  auto issueLR = [&](int slot, int lRow0, int ks) {
    const uint32_t st = sb + (uint32_t)(MX_OFF_LR + slot * MX_LR_STG);
    const uint32_t fb = lrFull + (uint32_t)(8 * slot);
    mb_expect(fb, MX_LR_STG);
    tma2(st, &tmL, fb, ks * 64, lRow0);
    tma2(st + MX_LR_A, &tmR, fb, ks * 64, jb * 128);
  };
  auto issueW = [&](int slot, int kOff) {
    const uint32_t st = sb + (uint32_t)(MX_OFF_W + slot * MX_W_STG);
    const uint32_t fb = wFull + (uint32_t)(8 * slot);
    mb_expect(fb, MX_W_STG);
    tma2(st, &tmW, fb, kOff, 0);
  };

  if (tid == 0) {
    const int lRow0 = (ib * 4) * 128;
#pragma unroll
    for (int p = 0; p < MX_ST_LR; ++p) {
      if (p < nk) issueLR(p, lRow0, p);
    }
  }

  uint8_t* sP = sg + MX_OFF_P;
  uint8_t* sSfP = sg + MX_OFF_SFP;
  bool bad = false;

  for (int cb = 0; cb < 4; ++cb) {
    const int lRow0 = (ib * 4 + cb) * 128;
    uint32_t sA[2], sB[8], sA_nxt[2], sB_nxt[8];
    const int rA0 = lRow0 + wmC * 32 + g + ((lane & 1) << 3);
    const int rB0 = jb * 128 + wnC * 64 + g;
    auto loadLRsf = [&](int kb, uint32_t* dA, uint32_t* dB) {
      const uint32_t* pA = sfL + (size_t)kb * nLrows + rA0;
      const uint32_t* pB = sfR + (size_t)kb * nRrows + rB0;
      dA[0] = __ldg(pA); dA[1] = __ldg(pA + 16);
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) dB[nt] = __ldg(pB + nt * 8);
    };
    loadLRsf(0, sA, sB);
    if (1 < nk128) loadLRsf(1, sA_nxt, sB_nxt);

    float accP[2][8][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int j = 0; j < 8; ++j) accP[i][j][0] = accP[i][j][1] = accP[i][j][2] = accP[i][j][3] = 0.f;

    for (int ks = 0; ks < nk; ++ks) {
      const int idx = uLR + ks, slot = idx % MX_ST_LR;
      if (tid == 0 && ks >= 1 && ks - 1 + MX_ST_LR < nk) {
        const int prevIdx = idx - 1, nxtSlot = prevIdx % MX_ST_LR;
        mb_wait(lrEmpty + 8 * nxtSlot, (uint32_t)((prevIdx / MX_ST_LR) & 1));
        issueLR(nxtSlot, lRow0, ks - 1 + MX_ST_LR);
      }
      __syncwarp();
      mb_wait(lrFull + 8 * slot, (uint32_t)((idx / MX_ST_LR) & 1));
      const uint32_t aT = sb + (uint32_t)(MX_OFF_LR + slot * MX_LR_STG), bT = aT + MX_LR_A;

      uint32_t aReg[2][2][4], bReg[2][8][2];
#pragma unroll
      for (int np = 0; np < 8; np += 2) {
        uint32_t r[4]; ldsm4(r, bT + off64B(wnC * 64, np, 0));
        bReg[0][np][0] = r[0]; bReg[0][np][1] = r[1]; bReg[0][np + 1][0] = r[2]; bReg[0][np + 1][1] = r[3];
      }
      ldsm4(aReg[0][0], aT + off64A(wmC * 32, 0, 0));
      ldsm4(aReg[0][1], aT + off64A(wmC * 32, 1, 0));
#pragma unroll
      for (int np = 0; np < 8; np += 2) {
        uint32_t r[4]; ldsm4(r, bT + off64B(wnC * 64, np, 1));
        bReg[1][np][0] = r[0]; bReg[1][np][1] = r[1]; bReg[1][np + 1][0] = r[2]; bReg[1][np + 1][1] = r[3];
      }
      ldsm4(aReg[1][0], aT + off64A(wmC * 32, 0, 1));
      ldsm4(aReg[1][1], aT + off64A(wmC * 32, 1, 1));

      if ((ks & 1) == 0) {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
          for (int nt = 0; nt < 8; ++nt) {
            mx8<0>(accP[mt][nt], aReg[0][mt], bReg[0][nt][0], bReg[0][nt][1], sA[mt], sB[nt]);
            mx8<1>(accP[mt][nt], aReg[1][mt], bReg[1][nt][0], bReg[1][nt][1], sA[mt], sB[nt]);
          }
      } else {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
          for (int nt = 0; nt < 8; ++nt) {
            mx8<2>(accP[mt][nt], aReg[0][mt], bReg[0][nt][0], bReg[0][nt][1], sA[mt], sB[nt]);
            mx8<3>(accP[mt][nt], aReg[1][mt], bReg[1][nt][0], bReg[1][nt][1], sA[mt], sB[nt]);
          }
      }
      fence_async_smem();
      __syncwarp();
      if (lane == 0) mb_arrive(lrEmpty + 8 * slot);
      if ((ks & 1) == 1) {
        const int nextKb = (ks >> 1) + 1;
        if (nextKb < nk128) {
          sA[0] = sA_nxt[0]; sA[1] = sA_nxt[1];
#pragma unroll
          for (int nt = 0; nt < 8; ++nt) sB[nt] = sB_nxt[nt];
          if (nextKb + 1 < nk128) loadLRsf(nextKb + 1, sA_nxt, sB_nxt);
        }
      }
    }
    uLR += nk;

    if (tid == 0) {
#pragma unroll
      for (int p = 0; p < MX_ST_W; ++p) {
        const int idx = uW + p, slot = idx % MX_ST_W;
        if (idx >= MX_ST_W) mb_wait(wEmpty + 8 * slot, (uint32_t)(((idx / MX_ST_W) - 1) & 1));
        issueW(slot, cb * 256 + p * 64);
      }
    }
    __syncwarp();
    const int slP = g >> 1, k64P = (g & 1) * 32 + t * 8, chP = k64P >> 4, sub8P = k64P & 15;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int iLoc = wmC * 4 + mt * 2 + sub;
        const bool iOk = (i0 + iLoc) < n;
#pragma unroll
        for (int jh = 0; jh < 2; ++jh) {
          const int jLoc = wnC * 2 + jh;
          const int pairId = iLoc * 4 + jLoc;
          const float v0 = accP[mt][jh * 4 + 0][sub * 2 + 0], v1 = accP[mt][jh * 4 + 0][sub * 2 + 1];
          const float v2 = accP[mt][jh * 4 + 1][sub * 2 + 0], v3 = accP[mt][jh * 4 + 1][sub * 2 + 1];
          const float v4 = accP[mt][jh * 4 + 2][sub * 2 + 0], v5 = accP[mt][jh * 4 + 2][sub * 2 + 1];
          const float v6 = accP[mt][jh * 4 + 3][sub * 2 + 0], v7 = accP[mt][jh * 4 + 3][sub * 2 + 1];
          // check !isfinite strictly BEFORE fmaxf reduction!
          const bool livePair = iOk && ((j0 + jLoc) < n);
          const bool nfP = livePair && !(isfinite(v0) && isfinite(v1) && isfinite(v2) && isfinite(v3) &&
                                         isfinite(v4) && isfinite(v5) && isfinite(v6) && isfinite(v7));
          if (__any_sync(~0u, nfP)) { if (lane == 0 && ovf) atomicExch(ovf, 1u); }
          float m = fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                          fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
          m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
          m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
          const uint32_t code = livePair ? ue8m0Of(m) : 127u;
          const float inv = ue8m0Inv(code);
          const uint2 q2 = livePair
              ? make_uint2(e4x4(v0 * inv, v1 * inv, v2 * inv, v3 * inv),
                           e4x4(v4 * inv, v5 * inv, v6 * inv, v7 * inv))
              : make_uint2(0u, 0u);
          const int swOff = slP * MX_SLAB_P + pairId * 64 + ((chP ^ ((pairId >> 1) & 3)) << 4) + sub8P;
          *reinterpret_cast<uint2*>(sP + swOff) = q2;
          if (t == 0) sSfP[pairId * 8 + g] = (uint8_t)code;
        }
      }
    }
    __syncthreads();

    if (tid == 0 && cb < 3) {
      const int nxtLRow0 = (ib * 4 + cb + 1) * 128;
#pragma unroll
      for (int p = 0; p < MX_ST_LR; ++p) {
        if (p < nk) {
          const int idx = uLR + p, slot = idx % MX_ST_LR;
          if (idx >= MX_ST_LR) mb_wait(lrEmpty + 8 * slot, (uint32_t)(((idx / MX_ST_LR) - 1) & 1));
          issueLR(slot, nxtLRow0, p);
        }
      }
    }

    const uint32_t* sSfP32 = reinterpret_cast<const uint32_t*>(sSfP);
    const int pRowBase = wmY * 32 + g + ((lane & 1) << 3);
    const int wColBase = wnY * 32 + g;
    for (int sl = 0; sl < 4; ++sl) {
      const int idx = uW + sl, slot = idx % MX_ST_W;
      if (tid == 0 && sl >= 1 && sl - 1 + MX_ST_W < 4) {
        const int prevIdx = idx - 1, nxtSlot = prevIdx % MX_ST_W;
        mb_wait(wEmpty + 8 * nxtSlot, (uint32_t)((prevIdx / MX_ST_W) & 1));
        issueW(nxtSlot, cb * 256 + (sl - 1 + MX_ST_W) * 64);
      }
      __syncwarp();
      mb_wait(wFull + 8 * slot, (uint32_t)((idx / MX_ST_W) & 1));
      const uint32_t pT = sb + (uint32_t)(MX_OFF_P + sl * MX_SLAB_P);
      const uint32_t wT = sb + (uint32_t)(MX_OFF_W + slot * MX_W_STG);
      const int kHalf = sl >> 1;
      const uint32_t sP0 = sSfP32[(pRowBase + 0) * 2 + kHalf];
      const uint32_t sP1 = sSfP32[(pRowBase + 16) * 2 + kHalf];
      const uint32_t* pSfW = sfW + (size_t)(cb * 2 + kHalf) * 128 + wColBase;
      uint32_t sW[4];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) sW[nt] = __ldg(pSfW + nt * 8);

      uint32_t pReg[2][2][4], wReg[2][4][2];
#pragma unroll
      for (int np = 0; np < 4; np += 2) {
        uint32_t r[4]; ldsm4(r, wT + off64B(wnY * 32, np, 0));
        wReg[0][np][0] = r[0]; wReg[0][np][1] = r[1]; wReg[0][np + 1][0] = r[2]; wReg[0][np + 1][1] = r[3];
      }
      ldsm4(pReg[0][0], pT + off64A(wmY * 32, 0, 0));
      ldsm4(pReg[0][1], pT + off64A(wmY * 32, 1, 0));
#pragma unroll
      for (int np = 0; np < 4; np += 2) {
        uint32_t r[4]; ldsm4(r, wT + off64B(wnY * 32, np, 1));
        wReg[1][np][0] = r[0]; wReg[1][np][1] = r[1]; wReg[1][np + 1][0] = r[2]; wReg[1][np + 1][1] = r[3];
      }
      ldsm4(pReg[1][0], pT + off64A(wmY * 32, 0, 1));
      ldsm4(pReg[1][1], pT + off64A(wmY * 32, 1, 1));

      if ((sl & 1) == 0) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          mx8<0>(accY[0][nt], pReg[0][0], wReg[0][nt][0], wReg[0][nt][1], sP0, sW[nt]);
          mx8<1>(accY[0][nt], pReg[1][0], wReg[1][nt][0], wReg[1][nt][1], sP0, sW[nt]);
          mx8<0>(accY[1][nt], pReg[0][1], wReg[0][nt][0], wReg[0][nt][1], sP1, sW[nt]);
          mx8<1>(accY[1][nt], pReg[1][1], wReg[1][nt][0], wReg[1][nt][1], sP1, sW[nt]);
        }
      } else {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          mx8<2>(accY[0][nt], pReg[0][0], wReg[0][nt][0], wReg[0][nt][1], sP0, sW[nt]);
          mx8<3>(accY[0][nt], pReg[1][0], wReg[1][nt][0], wReg[1][nt][1], sP0, sW[nt]);
          mx8<2>(accY[1][nt], pReg[0][1], wReg[0][nt][0], wReg[0][nt][1], sP1, sW[nt]);
          mx8<3>(accY[1][nt], pReg[1][1], wReg[1][nt][0], wReg[1][nt][1], sP1, sW[nt]);
        }
      }
      fence_async_smem();
      __syncwarp();
      if (lane == 0) mb_arrive(wEmpty + 8 * slot);
    }
    uW += 4;
    if (cb < 3) __syncthreads();
  }

  // 4) Epilogue: XOR-swizzled SMEM staging + AF2 exact (b + a) / (1e-3f + norm) [or fast * invNorm] + pair RMW
  __syncthreads();
  constexpr int YLD = 32;
  float* Ys = reinterpret_cast<float*>(sg) + warp * 32 * YLD;
  const int c4 = (lane & 7) * 4;
  const int colBase = wnY * 32 + c4;
  const float4 b4 = *reinterpret_cast<const float4*>(sBias + colBase);
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
    for (int e8 = 0; e8 < 4; ++e8) {
      const int c = (e8 * 8 + 2 * t) ^ ((g & 3) << 3);
      *reinterpret_cast<float2*>(Ys + (mt * 16 + g) * YLD + c)     = make_float2(accY[mt][e8][0], accY[mt][e8][1]);
      *reinterpret_cast<float2*>(Ys + (mt * 16 + g + 8) * YLD + c) = make_float2(accY[mt][e8][2], accY[mt][e8][3]);
    }
  }
  __syncwarp();
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int rl = i * 4 + (lane >> 3);
    const int pairId = wmY * 32 + rl;
    const int pi = i0 + (pairId >> 2), pj = j0 + (pairId & 3);
    if (pi < n && pj < n) {
      const int clSw = ((lane & 7) ^ ((rl & 3) << 1)) * 4;
      const float4 a4 = *reinterpret_cast<const float4*>(Ys + rl * YLD + clSw);
      const size_t ij = (size_t)pi * n + pj;
      float4 v;
      if (norm) {
        const float d = 1e-3f + __ldg(norm + ij);
        v = make_float4((b4.x + a4.x) / d, (b4.y + a4.y) / d, (b4.z + a4.z) / d, (b4.w + a4.w) / d);
      } else {
        v = make_float4((b4.x + a4.x) * invNorm, (b4.y + a4.y) * invNorm, (b4.z + a4.z) * invNorm, (b4.w + a4.w) * invNorm);
      }
      bad |= !(isfinite(v.x) && isfinite(v.y) && isfinite(v.z) && isfinite(v.w));
      const size_t at = ij * 128 + colBase;
      if constexpr (std::is_same_v<PT, float>) {
        float4 p4 = *reinterpret_cast<const float4*>(pair + at);
        p4.x += v.x; p4.y += v.y; p4.z += v.z; p4.w += v.w;
        bad |= !(isfinite(p4.x) && isfinite(p4.y) && isfinite(p4.z) && isfinite(p4.w));
        *reinterpret_cast<float4*>(pair + at) = p4;
      } else {
        uint2 w = *reinterpret_cast<const uint2*>(reinterpret_cast<const B16*>(pair) + at);
        const float2 lo = __bfloat1622float2(*reinterpret_cast<const B162*>(&w.x));
        const float2 hi = __bfloat1622float2(*reinterpret_cast<const B162*>(&w.y));
        const B162 nlo = __floats2bfloat162_rn(lo.x + v.x, lo.y + v.y);
        const B162 nhi = __floats2bfloat162_rn(hi.x + v.z, hi.y + v.w);
        memcpy(&w.x, &nlo, 4); memcpy(&w.y, &nhi, 4);
        *reinterpret_cast<uint2*>(reinterpret_cast<B16*>(pair) + at) = w;
        // post-cast 16-bit exponent check catches both rounding-to-Inf ties (0x7f7f8000) & NaN/Inf.
        bad |= (((((w.x & 0x7f807f80u) + 0x00800080u) | ((w.y & 0x7f807f80u) + 0x00800080u)) & 0x80008000u) != 0);
      }
    }
  }
  if (__any_sync(~0u, bad) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)tmL; (void)tmR; (void)tmW; (void)sfL; (void)sfR; (void)sfW; (void)bias; (void)norm; (void)invNorm;
  (void)pair; (void)n; (void)Sp; (void)nI; (void)nJ; (void)ovf;
#endif
}

bool ready() {
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, af2Opm12ProbeK) != cudaSuccess) { cudaGetLastError(); return false; }
  if (a.maxThreadsPerBlock != 32 || !resolveTmaEncoder()) return false;
  if (cudaFuncSetAttribute(af2OpmFusedMx8K<B16>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)MX_SMEM) != cudaSuccess ||
      cudaFuncSetAttribute(af2OpmFusedMx8K<float>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)MX_SMEM) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  return true;
}

bool packWOut(const half* wOut, uint8_t* w8, uint32_t* sfW, PackedW& out, unsigned* ovf, cudaStream_t stream) {
  if (!wOut || !w8 || !sfW) return false;
  if ((((uintptr_t)w8 | (uintptr_t)sfW) & 15) != 0) return false;
  PackedW pw{};
  pw.w8 = w8;
  pw.sfW = sfW;
  if (!encodeTma2d64B(&pw.tmW, w8, 1024, 128, 64, 128)) return false;
  quantOpmOutWMx8K<<<(128 * 8 + 255) / 256, 256, 0, stream>>>(wOut, w8, sfW, ovf);
  out = pw;
  return true;
}

bool run(bool pair16, const half* L, const half* R, uint8_t* lrBuf, uint32_t* sfBuf,
         const PackedW& pw, const float* bias, const float* norm, float* pair,
         int n, int S, unsigned* ovf, cudaStream_t stream) {
  if (!L || !R || !lrBuf || !sfBuf || !pw.w8 || !pw.sfW || !bias || !pair || n < 1 || S < 1) return false;
  if ((((uintptr_t)L | (uintptr_t)R | (uintptr_t)lrBuf | (uintptr_t)sfBuf | (uintptr_t)bias) & 15) != 0) return false;
  if (((uintptr_t)pair & (pair16 ? 7 : 15)) != 0) return false;
  const int nI = (n + 15) / 16, nJ = (n + 3) / 4;
  const int Sp = (S + 127) & ~127;
  const int nLrows = nI * 512, nRrows = nJ * 128;
  uint8_t* Lt8 = lrBuf;
  uint8_t* Rt8 = lrBuf + (size_t)nLrows * (size_t)Sp;
  uint32_t* sfL = sfBuf;
  uint32_t* sfR = sfBuf + (size_t)(Sp >> 7) * (size_t)nLrows;
  // Pre-encode ALL TMA descriptors before launching any kernel.
  CUtensorMap tmL{}, tmR{};
  if (!encodeTma2d64B(&tmL, Lt8, (uint64_t)Sp, (uint64_t)nLrows, 64, 128) ||
      !encodeTma2d64B(&tmR, Rt8, (uint64_t)Sp, (uint64_t)nRrows, 64, 128)) {
    return false;
  }
  opmPackLRMx8K<<<dim3((unsigned)(nI * 16), (unsigned)(Sp >> 7)), 256, 0, stream>>>(
      L, R, Lt8, sfL, Rt8, sfR, n, S, Sp, nI, nJ, ovf);
  const float invNorm = 1.f / (1e-3f + (float)S);
  if (pair16) {
    af2OpmFusedMx8K<B16><<<(unsigned)(nI * nJ), 256, MX_SMEM, stream>>>(
        tmL, tmR, pw.tmW, sfL, sfR, pw.sfW, bias, norm, invNorm, pair, n, Sp, nI, nJ, ovf);
  } else {
    af2OpmFusedMx8K<float><<<(unsigned)(nI * nJ), 256, MX_SMEM, stream>>>(
        tmL, tmR, pw.tmW, sfL, sfR, pw.sfW, bias, norm, invNorm, pair, n, Sp, nI, nJ, ovf);
  }
  return true;
}

}  // namespace af2opm12
#endif
