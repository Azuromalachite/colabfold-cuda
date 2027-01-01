// triprod16_sm12_tu.cu - Blackwell (sm_120a / sm_121a) 0-ULP bit-exact 3D TMA BF16 batched
// triangle contraction engine (both TN outgoing and NT incoming).
//
// Design:
//   - TN (outgoing): P[b, i, j] = alpha * sum_k A[b, i, k] * B[b, j, k]
//       3D TMA SWIZZLE_64B (BK=32 BF16 = 64 B/row, 512 B aligned), ST=3, zero-SMEM 4-lane butterfly epilogue.
//       Tiles: 128x128x32 (4 warps, 2 CTAs/SM, 48 KB) for np <= 640; 128x256x32 (8 warps, 1 CTA/SM, 74 KB) for np > 640.
//   - NT (incoming): P[b, i, j] = alpha * sum_k B[b, k, i] * A[b, k, j]
//       3D TMA SWIZZLE_128B (64-BF16 = 128 B slabs x BK=32 rows, 1024 B aligned) + ldmatrix.x4.trans,
//       ST=3, zero-SMEM 4-lane butterfly epilogue.
//       Tiles: 128x128x32 (4 warps, 2 CTAs/SM, 50,048 B) for np <= 640; 128x256x32 (8 warps, 1 CTA/SM, 74 KB) for np > 640.
//   - Exact sequential k=0..np-1 accumulation via mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
//     (zero Split-K, TMA hardware OOB zero-fill -> 0-ULP bit-identical to cuBLASLt BF16 for all np % 16 == 0;
//     for unpadded np % 16 != 0, CUTLASS orders the k_residue slice differently giving <=1 BF16 ULP diff
//     where both are equally accurate vs FP64).
//   - Strictly arch-guarded by __CUDA_ARCH_FEAT_SM120_ALL || __CUDA_ARCH_FEAT_SM121_ALL so non-Blackwell
//     and plain sm_120 builds compile to clean empty stubs with 0 warnings, 0 B stack, and 0 B spills.
#include "triprod16_sm12.h"
#if LF_TRIPROD16_SM12 && !defined(LF_BUILD_NO_SM120)
#include <cuda.h>
#include <cuda_bf16.h>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <mutex>
#include "tu_common.cuh"

namespace triprod16sm12 {
namespace {

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
#define TP16SM12_DEV 1
static __global__ void __launch_bounds__(32) tp16Sm12ProbeK(int* out) {
  __shared__ volatile int s[512];
  s[threadIdx.x] = (int)threadIdx.x;
  __syncthreads();
  if (out) out[threadIdx.x] = s[(threadIdx.x + 1) & 31];
}
#else
#define TP16SM12_DEV 0
static __global__ void tp16Sm12ProbeK(int* out) { (void)out; }
#endif

#if TP16SM12_DEV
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
  asm volatile("{\n .reg .pred P1;\n L_tp16_%=:\n mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n @P1 bra D_tp16_%=;\n bra L_tp16_%=;\n D_tp16_%=:\n }\n"
               :: "r"(b), "r"(par) : "memory");
}
__device__ __forceinline__ void tma3(uint32_t dst, const CUtensorMap* m, uint32_t bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(bar), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void ldsm4(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void ldsm4t(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void mma16816bf(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void stCsU4(uint4* p, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n"
               :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ void turn4(uint32_t (&w)[4], int lane) {
  const bool o1 = lane & 1, o2 = lane & 2;
  const uint32_t r0 = __shfl_xor_sync(~0u, o1 ? w[0] : w[1], 1);
  const uint32_t r1 = __shfl_xor_sync(~0u, o1 ? w[2] : w[3], 1);
  if (o1) { w[0] = r0; w[2] = r1; } else { w[1] = r0; w[3] = r1; }
  const uint32_t s0 = __shfl_xor_sync(~0u, o2 ? w[0] : w[2], 2);
  const uint32_t s1 = __shfl_xor_sync(~0u, o2 ? w[1] : w[3], 2);
  if (o2) { w[0] = s0; w[1] = s1; } else { w[2] = s0; w[3] = s1; }
}
#endif

// =========================================================================
// 1) Outgoing (TN) 3D TMA BF16 kernel (BK=32, SWIZZLE_64B, 512 B aligned)
// =========================================================================
template <int BM, int BN, int WM_W, int WN_W, int ST, int MINB>
__global__ void __launch_bounds__(WM_W * WN_W * 32, MINB)
triProd16TnSm12K(const __grid_constant__ CUtensorMap tmA, const __grid_constant__ CUtensorMap tmB,
                 __nv_bfloat16* __restrict__ P, int np, int ldC, size_t csC, float alpha) {
#if TP16SM12_DEV
  constexpr int BK = 32, NW = WM_W * WN_W;
  constexpr int WM = BM / WM_W, WN = BN / WN_W, MT = WM / 16, NT = WN / 8;
  constexpr uint32_t A_BYTES = (uint32_t)(BM * BK * 2);
  constexpr uint32_t B_BYTES = (uint32_t)(BN * BK * 2);
  constexpr uint32_t STG_BYTES = A_BYTES + B_BYTES;
  static_assert((A_BYTES & 511u) == 0 && (B_BYTES & 511u) == 0, "SWIZZLE_64B 512 B align");
  static_assert((WM % 16) == 0 && (WN % 32) == 0 && (BN % 32) == 0, "MMA/ldsm4/butterfly4 tile");

  extern __shared__ __align__(128) uint8_t smraw[];
  const uint32_t s0 = su(smraw), pad = (512u - (s0 & 511u)) & 511u, sbase = s0 + pad;
  const uint32_t bars = sbase + (uint32_t)(ST * STG_BYTES);

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp / WN_W, wn = warp % WN_W;
  const int m0 = (int)blockIdx.x * BM, n0 = (int)blockIdx.y * BN, b = (int)blockIdx.z;
  const int nK = (np + BK - 1) / BK;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) { mb_init(bars + 8 * s, 1); mb_init(bars + 8 * (ST + s), NW); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  auto issue = [&](int kt) {
    const int s = kt % ST;
    const uint32_t st = sbase + (uint32_t)(s * STG_BYTES), fb = bars + (uint32_t)(8 * s);
    mb_expect(fb, STG_BYTES);
    tma3(st, &tmA, fb, kt * BK, m0, b);
    tma3(st + A_BYTES, &tmB, fb, kt * BK, n0, b);
  };
  if (tid == 0) {
#pragma unroll
    for (int kt = 0; kt < ST; ++kt) if (kt < nK) issue(kt);
  }

  float af[MT][NT][4];
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < NT; ++j) af[i][j][0] = af[i][j][1] = af[i][j][2] = af[i][j][3] = 0.f;

  const int rA0 = wm * WM + ((lane >> 3) & 1) * 8 + (lane & 7);
  const int rB0 = wn * WN + (lane >> 4) * 8 + (lane & 7);
  auto offA = [&](int mt, int kk) -> uint32_t {
    const int row = rA0 + mt * 16;
    const int ch16 = kk * 2 + (lane >> 4);
    return (uint32_t)(row * 64 + ((ch16 ^ ((row >> 1) & 3)) << 4));
  };
  auto offB = [&](int np_, int kk) -> uint32_t {
    const int row = rB0 + np_ * 8;
    const int ch16 = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 64 + ((ch16 ^ ((row >> 1) & 3)) << 4));
  };

  for (int kt = 0; kt < nK; ++kt) {
    const int s = kt % ST;
    if (tid == 0 && kt >= 1 && kt - 1 + ST < nK) {
      mb_wait(bars + 8 * (ST + (kt - 1) % ST), (uint32_t)(((kt - 1) / ST) & 1));
      issue(kt - 1 + ST);
    }
    __syncwarp();
    mb_wait(bars + 8 * s, (uint32_t)((kt / ST) & 1));
    const uint32_t aT = sbase + (uint32_t)(s * STG_BYTES), bT = aT + A_BYTES;
    uint32_t bReg[NT][2], aReg[2][4];
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
      for (int np_ = 0; np_ < NT; np_ += 2) {
        uint32_t r[4]; ldsm4(r, bT + offB(np_, kk));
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
          mma16816bf(af[mt][nt], aReg[cur], bReg[nt][0], bReg[nt][1]);
        }
      }
    }
    fence_async_smem(); __syncwarp();
    if (lane == 0) mb_arrive(bars + 8 * (ST + s));
  }

  __nv_bfloat16* pBase = P + (size_t)b * csC;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      const int row = m0 + wm * WM + mt * 16 + hr * 8 + g;
      const bool rowLive = (row < np);
#pragma unroll
      for (int ng = 0; ng + 3 < NT; ng += 4) {
        const int col = n0 + wn * WN + ng * 8 + tig * 8;
        uint32_t w[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float f0 = (hr ? af[mt][ng + j][2] : af[mt][ng + j][0]) * alpha;
          const float f1 = (hr ? af[mt][ng + j][3] : af[mt][ng + j][1]) * alpha;
          const __nv_bfloat162 bv = __floats2bfloat162_rn(f0, f1);
          memcpy(&w[j], &bv, 4);
        }
        turn4(w, lane);
        if (!rowLive) continue;
        if (col + 7 < np) {
          stCsU4(reinterpret_cast<uint4*>(pBase + (size_t)row * (size_t)ldC + col), make_uint4(w[0], w[1], w[2], w[3]));
        } else if (col < np) {
          const uint32_t ws[4] = {w[0], w[1], w[2], w[3]};
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            if (col + 2 * k + 1 < np)
              *reinterpret_cast<uint32_t*>(pBase + (size_t)row * (size_t)ldC + col + 2 * k) = ws[k];
            else if (col + 2 * k < np)
              pBase[(size_t)row * (size_t)ldC + col + 2 * k] = *reinterpret_cast<const __nv_bfloat16*>(&ws[k]);
          }
        }
      }
    }
  }
#else
  (void)tmA; (void)tmB; (void)P; (void)np; (void)ldC; (void)csC; (void)alpha;
#endif
}

// =========================================================================
// 2) Incoming (NT) 3D TMA BF16 kernel (BK=32, SWIZZLE_128B 64-BF16 slabs, ldmatrix.trans)
//    Places mbarrier array in alignment slack when pad >= 64 so 128x128 ST=3 fits 50,048 B (2 CTAs/SM).
// =========================================================================
template <int BM, int BN, int WM_W, int WN_W, int ST, int MINB>
__global__ void __launch_bounds__(WM_W * WN_W * 32, MINB)
triProd16NtSm12K(const __grid_constant__ CUtensorMap tmX, const __grid_constant__ CUtensorMap tmY,
                 __nv_bfloat16* __restrict__ P, int np, int ldC, size_t csC, float alpha) {
#if TP16SM12_DEV
  constexpr int BK = 32, NW = WM_W * WN_W;
  constexpr int WM = BM / WM_W, WN = BN / WN_W, MT = WM / 16, NT = WN / 8;
  constexpr int X_SLABS = BM / 64, Y_SLABS = BN / 64;
  constexpr uint32_t SLAB_BYTES = (uint32_t)(BK * 128);
  constexpr uint32_t X_BYTES = (uint32_t)(X_SLABS * SLAB_BYTES);
  constexpr uint32_t Y_BYTES = (uint32_t)(Y_SLABS * SLAB_BYTES);
  constexpr uint32_t STG_BYTES = X_BYTES + Y_BYTES;
  static_assert((BM % 64) == 0 && (BN % 64) == 0 && (WM % 16) == 0 && (WN % 32) == 0, "slab/MMA/butterfly4 tile");

  extern __shared__ __align__(128) uint8_t smraw[];
  const uint32_t s0 = su(smraw), pad = (1024u - (s0 & 1023u)) & 1023u, sbase = s0 + pad;
  // bars needs 2 * ST * 8 = 48 B (8-byte aligned). Both s0 (128B aligned) and sbase + ST*STG_BYTES (1024B aligned) satisfy it.
  const uint32_t bars = (pad >= (uint32_t)(ST * 16)) ? s0 : (sbase + (uint32_t)(ST * STG_BYTES));

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp / WN_W, wn = warp % WN_W;
  const int m0 = (int)blockIdx.x * BM, n0 = (int)blockIdx.y * BN, b = (int)blockIdx.z;
  const int nK = (np + BK - 1) / BK;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) { mb_init(bars + 8 * s, 1); mb_init(bars + 8 * (ST + s), NW); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  auto issue = [&](int kt) {
    const int s = kt % ST;
    const uint32_t st = sbase + (uint32_t)(s * STG_BYTES), fb = bars + (uint32_t)(8 * s);
    mb_expect(fb, STG_BYTES);
#pragma unroll
    for (int sx = 0; sx < X_SLABS; ++sx)
      tma3(st + (uint32_t)(sx * SLAB_BYTES), &tmX, fb, m0 + sx * 64, kt * BK, b);
#pragma unroll
    for (int sy = 0; sy < Y_SLABS; ++sy)
      tma3(st + X_BYTES + (uint32_t)(sy * SLAB_BYTES), &tmY, fb, n0 + sy * 64, kt * BK, b);
  };
  if (tid == 0) {
#pragma unroll
    for (int kt = 0; kt < ST; ++kt) if (kt < nK) issue(kt);
  }

  float af[MT][NT][4];
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < NT; ++j) af[i][j][0] = af[i][j][1] = af[i][j][2] = af[i][j][3] = 0.f;

  auto offX = [&](int mt, int kk) -> uint32_t {
    const int mLocal = wm * WM + mt * 16 + ((lane >> 3) & 1) * 8;
    const int slab = mLocal >> 6;
    const int ch16 = (mLocal & 63) >> 3;
    const int krow = kk * 16 + (lane >> 4) * 8 + (lane & 7);
    return (uint32_t)(slab * SLAB_BYTES + krow * 128 + ((ch16 ^ (krow & 7)) << 4));
  };
  auto offY = [&](int np_, int kk) -> uint32_t {
    const int nLocal = wn * WN + np_ * 8 + (lane >> 4) * 8;
    const int slab = nLocal >> 6;
    const int ch16 = (nLocal & 63) >> 3;
    const int krow = kk * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
    return (uint32_t)(slab * SLAB_BYTES + krow * 128 + ((ch16 ^ (krow & 7)) << 4));
  };

  for (int kt = 0; kt < nK; ++kt) {
    const int s = kt % ST;
    if (tid == 0 && kt >= 1 && kt - 1 + ST < nK) {
      mb_wait(bars + 8 * (ST + (kt - 1) % ST), (uint32_t)(((kt - 1) / ST) & 1));
      issue(kt - 1 + ST);
    }
    __syncwarp();
    mb_wait(bars + 8 * s, (uint32_t)((kt / ST) & 1));
    const uint32_t xT = sbase + (uint32_t)(s * STG_BYTES), yT = xT + X_BYTES;
    uint32_t bReg[NT][2], aReg[2][4];
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
      for (int np_ = 0; np_ < NT; np_ += 2) {
        uint32_t r[4]; ldsm4t(r, yT + offY(np_, kk));
        bReg[np_][0] = r[0]; bReg[np_][1] = r[1];
        bReg[np_ + 1][0] = r[2]; bReg[np_ + 1][1] = r[3];
      }
      ldsm4t(aReg[0], xT + offX(0, kk));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int cur = mt & 1, nxt = cur ^ 1;
        if (mt + 1 < MT) ldsm4t(aReg[nxt], xT + offX(mt + 1, kk));
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          mma16816bf(af[mt][nt], aReg[cur], bReg[nt][0], bReg[nt][1]);
        }
      }
    }
    fence_async_smem(); __syncwarp();
    if (lane == 0) mb_arrive(bars + 8 * (ST + s));
  }

  __nv_bfloat16* pBase = P + (size_t)b * csC;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      const int row = m0 + wm * WM + mt * 16 + hr * 8 + g;
      const bool rowLive = (row < np);
#pragma unroll
      for (int ng = 0; ng + 3 < NT; ng += 4) {
        const int col = n0 + wn * WN + ng * 8 + tig * 8;
        uint32_t w[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float f0 = (hr ? af[mt][ng + j][2] : af[mt][ng + j][0]) * alpha;
          const float f1 = (hr ? af[mt][ng + j][3] : af[mt][ng + j][1]) * alpha;
          const __nv_bfloat162 bv = __floats2bfloat162_rn(f0, f1);
          memcpy(&w[j], &bv, 4);
        }
        turn4(w, lane);
        if (!rowLive) continue;
        if (col + 7 < np) {
          stCsU4(reinterpret_cast<uint4*>(pBase + (size_t)row * (size_t)ldC + col), make_uint4(w[0], w[1], w[2], w[3]));
        } else if (col < np) {
          const uint32_t ws[4] = {w[0], w[1], w[2], w[3]};
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            if (col + 2 * k + 1 < np)
              *reinterpret_cast<uint32_t*>(pBase + (size_t)row * (size_t)ldC + col + 2 * k) = ws[k];
            else if (col + 2 * k < np)
              pBase[(size_t)row * (size_t)ldC + col + 2 * k] = *reinterpret_cast<const __nv_bfloat16*>(&ws[k]);
          }
        }
      }
    }
  }
#else
  (void)tmX; (void)tmY; (void)P; (void)np; (void)ldC; (void)csC; (void)alpha;
#endif
}

// Dynamic SMEM budgets:
//   TN 128x128 ST3: 3 * 256 * 64 = 49,152 B + 48 B bars + 512 B align = 49,712 B (<= 50,176 -> 2 CTAs/SM)
//   TN 128x256 ST3: 3 * 384 * 64 = 73,728 B + 48 B bars + 512 B align = 74,288 B (<= 101,376 -> 1 CTA/SM)
//   NT 128x128 ST3: max(49,152 + 896, 49,152 + 48) = 50,048 B (<= 50,176 -> 2 CTAs/SM; bars share slack when pad >= 48)
//   NT 128x256 ST3: 73,728 B + 1,024 B = 74,752 B (<= 101,376 -> 1 CTA/SM)
constexpr size_t SMEM_TN_128 = 3u * (128u + 128u) * 64u + 3u * 16u + 512u;
constexpr size_t SMEM_TN_256 = 3u * (128u + 256u) * 64u + 3u * 16u + 512u;
constexpr size_t SMEM_NT_128 = 3u * (2u + 2u) * 32u * 128u + 896u;
constexpr size_t SMEM_NT_256 = 3u * (2u + 4u) * 32u * 128u + 1024u;

static_assert(SMEM_TN_128 <= 50176u && SMEM_NT_128 <= 50176u, "2-CTA/SM SMEM budget");
static_assert(SMEM_TN_256 <= 101376u && SMEM_NT_256 <= 101376u, "1-CTA/SM SMEM budget");

static lf_tu::TmaEncodeFn lookupTmaEncoderNonFatal() {
  static const lf_tu::TmaEncodeFn fn = []() -> lf_tu::TmaEncodeFn {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q{};
#if CUDART_VERSION >= 12050
    const cudaError_t e = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
#else
    const cudaError_t e = cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q);
#endif
    if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || !p) {
      (void)cudaGetLastError();
      return nullptr;
    }
    return reinterpret_cast<lf_tu::TmaEncodeFn>(p);
  }();
  return fn;
}

static bool encodeTmaTn(CUtensorMap* out, const __nv_bfloat16* ptr,
                        uint64_t np, uint64_t ldA, uint64_t B, uint64_t csA, uint32_t boxRows) {
  auto fn = lookupTmaEncoderNonFatal();
  if (!fn || !out || !ptr || (((uintptr_t)ptr) & 15u) != 0) return false;
  if (np == 0 || ldA < np || B == 0 || (ldA & 7u) != 0 || (csA & 7u) != 0) return false;
  const cuuint64_t gDim[3] = { np, np, B };
  const cuuint64_t gStr[2] = { ldA * 2u, csA * 2u };
  const cuuint32_t bDim[3] = { 32u, boxRows, 1u };
  const cuuint32_t eStr[3] = { 1u, 1u, 1u };
  return fn(out, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3u, const_cast<__nv_bfloat16*>(ptr),
            gDim, gStr, bDim, eStr,
            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

static bool encodeTmaNt(CUtensorMap* out, const __nv_bfloat16* ptr,
                        uint64_t np, uint64_t ldA, uint64_t B, uint64_t csA) {
  auto fn = lookupTmaEncoderNonFatal();
  if (!fn || !out || !ptr || (((uintptr_t)ptr) & 15u) != 0) return false;
  if (np == 0 || ldA < np || B == 0 || (ldA & 7u) != 0 || (csA & 7u) != 0) return false;
  const cuuint64_t gDim[3] = { np, np, B };
  const cuuint64_t gStr[2] = { ldA * 2u, csA * 2u };
  const cuuint32_t bDim[3] = { 64u, 32u, 1u };
  const cuuint32_t eStr[3] = { 1u, 1u, 1u };
  return fn(out, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3u, const_cast<__nv_bfloat16*>(ptr),
            gDim, gStr, bDim, eStr,
            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

constexpr int READY_TN_128 = 1 << 0;
constexpr int READY_TN_256 = 1 << 1;
constexpr int READY_NT_128 = 1 << 2;
constexpr int READY_NT_256 = 1 << 3;
constexpr int MAX_DEVS = 64;
static std::atomic<int> sMaskCache[MAX_DEVS]{};  // 0=uninit, -1=unavailable, >0=bitmask

static bool streamCapturing(cudaStream_t stream) {
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess) {
    (void)cudaGetLastError();
    return true;
  }
  return cap != cudaStreamCaptureStatusNone;
}

static int currentDeviceSafe() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= MAX_DEVS) {
    (void)cudaGetLastError();
    return -1;
  }
  return dev;
}

static int initMaskDev(int dev, cudaStream_t stream) {
  if (dev < 0 || dev >= MAX_DEVS) return 0;
  static std::mutex sInitMu;
  std::lock_guard<std::mutex> lock(sInitMu);
  const int cached = sMaskCache[dev].load(std::memory_order_acquire);
  if (cached != 0) return cached > 0 ? cached : 0;
  if (streamCapturing(stream)) return 0;

  int maj = 0, min = 0, optin = 0, sms = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    sMaskCache[dev].store(-1, std::memory_order_release);
    return 0;
  }
  if (maj != 12 || (min != 0 && min != 1) || sms < LF_TRIPROD16_SM12_MIN_SMS) {
    sMaskCache[dev].store(-1, std::memory_order_release);
    return 0;
  }
  cudaFuncAttributes attr{};
  if (cudaFuncGetAttributes(&attr, tp16Sm12ProbeK) != cudaSuccess ||
      attr.maxThreadsPerBlock != 32 || attr.sharedSizeBytes < 2048 || attr.numRegs <= 4 ||
      (attr.ptxVersion != 120 && attr.ptxVersion != 121)) {
    (void)cudaGetLastError();
    sMaskCache[dev].store(-1, std::memory_order_release);
    return 0;
  }
  if (!lookupTmaEncoderNonFatal()) {
    sMaskCache[dev].store(-1, std::memory_order_release);
    return 0;
  }
  const int targetBin = maj * 10 + min;
  auto prep = [targetBin, optin](auto fn, int nth, size_t sm, int minb) {
    if ((size_t)optin < sm) return false;
    cudaFuncAttributes a{};
    int blocks = 0;
    if (cudaFuncGetAttributes(&a, fn) == cudaSuccess &&
        a.numRegs > 4 && a.binaryVersion == targetBin &&
        (size_t)a.sharedSizeBytes + sm <= (size_t)optin &&
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm) == cudaSuccess &&
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, fn, nth, sm) == cudaSuccess &&
        blocks >= minb)
      return true;
    (void)cudaGetLastError();
    return false;
  };

  int mask = 0;
  if (prep(triProd16TnSm12K<128, 128, 2, 2, 3, 2>, 128, SMEM_TN_128, 2)) mask |= READY_TN_128;
  if (prep(triProd16TnSm12K<128, 256, 2, 4, 3, 1>, 256, SMEM_TN_256, 1)) mask |= READY_TN_256;
  if (prep(triProd16NtSm12K<128, 128, 2, 2, 3, 2>, 128, SMEM_NT_128, 2)) mask |= READY_NT_128;
  if (prep(triProd16NtSm12K<128, 256, 2, 4, 3, 1>, 256, SMEM_NT_256, 1)) mask |= READY_NT_256;

  sMaskCache[dev].store(mask ? mask : -1, std::memory_order_release);
  return mask;
}

static bool validArgs(int np, int ldA, size_t csA, int ldC, size_t csC, int C,
                      const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* p) {
  if (C <= 0 || C > 65535 || np < 16 || ldA < np || ldC < np || !a || !b || !p) return false;
  if ((ldA & 7) != 0 || (ldC & 7) != 0 || (csA & 7u) != 0 || (csC & 7u) != 0) return false;
  if (csA < (size_t)ldA * (size_t)np || csC < (size_t)ldC * (size_t)np) return false;
  if ((((uintptr_t)a | (uintptr_t)b | (uintptr_t)p) & 15u) != 0) return false;
  return true;
}

}  // namespace

void warm() {
  const int dev = currentDeviceSafe();
  if (dev < 0) return;
  if (sMaskCache[dev].load(std::memory_order_acquire) == 0) (void)initMaskDev(dev, 0);
}

bool ready() {
  const int dev = currentDeviceSafe();
  if (dev < 0) return false;
  const int cached = sMaskCache[dev].load(std::memory_order_acquire);
  if (cached != 0) return cached > 0;
  return initMaskDev(dev, 0) != 0;
}

bool launchTN(int np, int ldA, size_t csA, int ldC, size_t csC, int C, float alpha,
              const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* p, cudaStream_t stream) {
  if (!validArgs(np, ldA, csA, ldC, csC, C, a, b, p)) return false;
  const int dev = currentDeviceSafe();
  if (dev < 0) return false;
  int mask = sMaskCache[dev].load(std::memory_order_acquire);
  if (mask == 0) mask = initMaskDev(dev, stream);
  if (mask <= 0) return false;

  const bool want256 = (np > 640) && ((mask & READY_TN_256) != 0);
  const bool use128 = (!want256) && ((mask & READY_TN_128) != 0);
  if (!want256 && !use128) {
    if ((mask & READY_TN_256) == 0) return false;
  }

  CUtensorMap tmA{}, tmB{};
  if (use128) {
    if (!encodeTmaTn(&tmA, a, (uint64_t)np, (uint64_t)ldA, (uint64_t)C, (uint64_t)csA, 128u)) return false;
    if (!encodeTmaTn(&tmB, b, (uint64_t)np, (uint64_t)ldA, (uint64_t)C, (uint64_t)csA, 128u)) return false;
    const dim3 grid((unsigned)((np + 127) / 128), (unsigned)((np + 127) / 128), (unsigned)C);
    triProd16TnSm12K<128, 128, 2, 2, 3, 2><<<grid, 128, SMEM_TN_128, stream>>>(tmA, tmB, p, np, ldC, csC, alpha);
    return true;
  }
  if (!encodeTmaTn(&tmA, a, (uint64_t)np, (uint64_t)ldA, (uint64_t)C, (uint64_t)csA, 128u)) return false;
  if (!encodeTmaTn(&tmB, b, (uint64_t)np, (uint64_t)ldA, (uint64_t)C, (uint64_t)csA, 256u)) return false;
  const dim3 grid((unsigned)((np + 127) / 128), (unsigned)((np + 255) / 256), (unsigned)C);
  triProd16TnSm12K<128, 256, 2, 4, 3, 1><<<grid, 256, SMEM_TN_256, stream>>>(tmA, tmB, p, np, ldC, csC, alpha);
  return true;
}

bool launchNT(int np, int ldA, size_t csA, int ldC, size_t csC, int C, float alpha,
              const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* p, cudaStream_t stream) {
  if (!validArgs(np, ldA, csA, ldC, csC, C, a, b, p)) return false;
  const int dev = currentDeviceSafe();
  if (dev < 0) return false;
  int mask = sMaskCache[dev].load(std::memory_order_acquire);
  if (mask == 0) mask = initMaskDev(dev, stream);
  if (mask <= 0) return false;

  const bool want256 = (np > 640) && ((mask & READY_NT_256) != 0);
  const bool use128 = (!want256) && ((mask & READY_NT_128) != 0);
  if (!want256 && !use128) {
    if ((mask & READY_NT_256) == 0) return false;
  }

  // Incoming: P[b, i, j] = alpha * sum_k B[b, k, i] * A[b, k, j] -> tmX encodes b (M-side), tmY encodes a (N-side).
  CUtensorMap tmX{}, tmY{};
  if (!encodeTmaNt(&tmX, b, (uint64_t)np, (uint64_t)ldA, (uint64_t)C, (uint64_t)csA)) return false;
  if (!encodeTmaNt(&tmY, a, (uint64_t)np, (uint64_t)ldA, (uint64_t)C, (uint64_t)csA)) return false;
  if (use128) {
    const dim3 grid((unsigned)((np + 127) / 128), (unsigned)((np + 127) / 128), (unsigned)C);
    triProd16NtSm12K<128, 128, 2, 2, 3, 2><<<grid, 128, SMEM_NT_128, stream>>>(tmX, tmY, p, np, ldC, csC, alpha);
    return true;
  }
  const dim3 grid((unsigned)((np + 127) / 128), (unsigned)((np + 255) / 256), (unsigned)C);
  triProd16NtSm12K<128, 256, 2, 4, 3, 1><<<grid, 256, SMEM_NT_256, stream>>>(tmX, tmY, p, np, ldC, csC, alpha);
  return true;
}

}  // namespace triprod16sm12
#endif
