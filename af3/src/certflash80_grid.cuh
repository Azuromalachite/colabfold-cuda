// certflash80_grid.cuh - Certified Q.K+B Seeded Sparse Flash Grid Attention for Ampere sm_80
// (A100-40GB / A30-24GB, --approx ONLY, C=128 narrow pair track: heads=4, D=32, N >= 512).
//
// Solves bias-only sparse tile selection's Q.K-spike blind spot:
//   - Every key tile kb in [0, tiles) has its EXACT S = Q.K + B evaluated via HMMA.16816.F16 Tensor
//     Cores (ZERO Q.K-spike blind spots, ZERO bias-only tile dropping).
//   - A 1-sync shared-bias pre-kernel (certGridBiasSeedK, ~5-15 us, amortized across all R = N rows,
//     preallocated 8 KB buffer via lfMalloc outside CUDA Graph capture) finds the top-2 non-diagonal
//     high-bias BK=64 tiles per (head, qb) block.
//   - Restricted strictly to C=128 narrow pair tracks (heads == 4, D == 32: openbind0, boltz2,
//     rosettafold3), leaving wide C >= 256 tracks (protenix2, mol1, opendde_v2) 100% untouched.
//   - certFlashGrid80_64k_128x2_bk64K visits diagonal tiles {d0, d1} + top-2 bias seed tiles
//     {seed0, seed1} FIRST via an O(1) disjoint-transposition cyclic bijection (CertTileMap) over
//     [0, nFull), while peeling any partial tail tile (n % 64 != 0) to the final gate-overlapped
//     iteration so the hot loop runs with compile-time isLast=false.
//   - The seeds try to raise the reference early. It can lag the maximum seen
//     so far. For finite scores this makes the per-key cutoff conservative.
//     Many small weights can still add up to appreciable probability mass.
//   - Unordered comparisons keep NaN differences live. A tile with any
//     nonfinite V entry also takes the ordinary PV path.
//   - 64 KB 2-stage double-buffered SMEM (2 CTAs/SM = 16 warps/SM on 164 KB sm_80), <= 128 regs,
//     0 B stack/spills, STL=0 / LDL=0, composes cleanly with HYB_EXP=1 (25% HFMA2 minimax exp2).
//
// Compile-time switches (pass via build.sh --define=NAME=VALUE; default OFF -> identical to base):
//   LF_CERTFLASH80_GRID         : 0 (compiled out), 1 (RoseTTAFold-3, --approx, C=128)
//   LF_CERTFLASH80_GRID_OB_B2   : additionally test OpenBind-0 and Boltz-2
//   LF_CERTFLASH80_GRID_TAU     : log2 skip threshold in [6, 16] (default 8)
//   LF_CERTFLASH80_GRID_MIN_N   : minimum sequence length n (default 512)
//   LF_CERTFLASH80_GRID_HYB_EXP : 0=pure hardware ex2h2, 1=25% HFMA2 minimax exp2 (default 1)
#pragma once
#include "kshard.h"

#ifndef LF_CERTFLASH80_GRID
#define LF_CERTFLASH80_GRID 0
#endif
#ifndef LF_CERTFLASH80_GRID_OB_B2
#define LF_CERTFLASH80_GRID_OB_B2 0
#endif
#ifndef LF_CERTFLASH80_GRID_TAU
#define LF_CERTFLASH80_GRID_TAU 8
#endif
#ifndef LF_CERTFLASH80_GRID_MIN_N
#define LF_CERTFLASH80_GRID_MIN_N 512
#endif
#ifndef LF_CERTFLASH80_GRID_HYB_EXP
#define LF_CERTFLASH80_GRID_HYB_EXP 1
#endif

#if LF_CERTFLASH80_GRID

// flash.cuh includes flash90.cuh, which defines these flags, after this file.
namespace fl90 { extern LF_TLS bool PV_HACC_OFF, PV_HACC_HOLD; }

namespace certflash80_grid {

inline LF_TLS bool MODEL_ON = false;

__device__ __forceinline__ void cf80Cp16(uint32_t d, const void* s, bool ok) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(s), "r"(ok ? 16 : 0) : "memory");
#else
  (void)d; (void)s; (void)ok;
#endif
}

__device__ __forceinline__ void cf80StZero16(uint32_t d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  asm volatile("st.shared.v4.u32 [%0], {0, 0, 0, 0};" :: "r"(d) : "memory");
#else
  (void)d;
#endif
}

__device__ __forceinline__ void cf80Cp16z(uint32_t d, const void* s, bool ok) {
  if (ok) cf80Cp16(d, s, true);
  else cf80StZero16(d);
}

__device__ __forceinline__ void cf80Ldsm4(uint32_t* r, uint32_t a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
#else
  (void)r; (void)a;
#endif
}

__device__ __forceinline__ void cf80Ldsm4t(uint32_t* r, uint32_t a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
#else
  (void)r; (void)a;
#endif
}

__device__ __forceinline__ void cf80MmaPairAccLsum(
    uint32_t* o2, uint32_t* o3, uint32_t& ls0, uint32_t& ls1,
    const uint32_t* pa, uint32_t vb0, uint32_t vb1, uint32_t vb2, uint32_t vb3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  asm volatile(
    "{\n\t"
    ".reg .b32 t0, t1;\n\t"
    "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%6,%7,%8,%9}, {%10,%11}, {%0,%1};\n\t"
    "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%2,%3}, {%6,%7,%8,%9}, {%12,%13}, {%2,%3};\n\t"
    "add.f16x2 t0, %6, %8;\n\t"
    "add.f16x2 t1, %7, %9;\n\t"
    "add.f16x2 %4, %4, t0;\n\t"
    "add.f16x2 %5, %5, t1;\n\t"
    "}"
    : "+r"(o2[0]), "+r"(o2[1]), "+r"(o3[0]), "+r"(o3[1]),
      "+r"(ls0), "+r"(ls1)
    : "r"(pa[0]), "r"(pa[1]), "r"(pa[2]), "r"(pa[3]),
      "r"(vb0), "r"(vb1), "r"(vb2), "r"(vb3));
#else
  (void)o2; (void)o3; (void)ls0; (void)ls1; (void)pa; (void)vb0; (void)vb1; (void)vb2; (void)vb3;
#endif
}

// NaN-preserving FP16 exp2(d - 8) on HFMA2 pipe (--approx ONLY, parallel to MUFU.EX2 SFU).
__device__ __forceinline__ uint32_t cf80Ex2FmaM8(uint32_t d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  const __half2 u = __hmax2_nan(asH2(d), asH2(0xCB80CB80u));  // -15.0h -> exp2n = +0.0h
  const __half2 magic = asH2(0x640F640Fu);                    // 1039.0h = 1024 + 15
  const __half2 t = __hadd2(u, magic);
  const __half2 f = __hsub2(u, __hsub2(t, magic));
  __half2 p = __hfma2(asH2(0x13B013B0u), f, asH2(0x198C198Cu));
  p = __hfma2(p, f, asH2(0x1C001C00u));
  const uint32_t exp2n = (asU32(t) & 0x001F001Fu) << 10;
  return asU32(__hmul2(p, asH2(exp2n)));
#else
  return d;
#endif
}

// Rule-1 non-finite check for the full 64-key x 32-dim V tile in SMEM (4096 B = 8x uint4 per lane).
// Conflict-free LDS.128 + HMNMX2.NAN on |v|; executed ONLY on skipped tiles (0% cost when dense).
__device__ __forceinline__ bool cf80VTileNonFinite(uint32_t V, int lane) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  __half2 acc = asH2(0u);
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    uint32_t a0, a1, a2, a3;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(V + (uint32_t)(s * 512 + lane * 16)));
    const __half2 m0 = __hmax2_nan(__habs2(asH2(a0)), __habs2(asH2(a1)));
    const __half2 m1 = __hmax2_nan(__habs2(asH2(a2)), __habs2(asH2(a3)));
    acc = __hmax2_nan(acc, __hmax2_nan(m0, m1));
  }
  const uint32_t mx = asU32(acc);
  const bool bad = ((mx & 0x7FFFu) >= 0x7C00u) || (((mx >> 16) & 0x7FFFu) >= 0x7C00u);
  return __any_sync(~0u, bad);
#else
  (void)V; (void)lane;
  return true;
#endif
}

template <bool ANTI_CSE, int BQ, int RR>
__device__ __forceinline__ void cf80DecodeBlock(unsigned perHead, int heads, int sw,
                                                int& h, uint32_t& bRow, int& q0) {
  unsigned by = blockIdx.y, bx = blockIdx.x;
  if constexpr (ANTI_CSE) {
    asm volatile("" : "+r"(by), "+r"(bx));
  }
  unsigned b = by, qt = bx;
  if (sw > 0) {
    const unsigned nq = gridDim.x, L = by * nq + bx, phb = perHead * nq;
    const unsigned r = L % phb, group = r / ((unsigned)sw * nq), within = r % ((unsigned)sw * nq);
    const unsigned left = perHead - group * (unsigned)sw, gsz = left < (unsigned)sw ? left : (unsigned)sw;
    b = (L / phb) * perHead + group * (unsigned)sw + within % gsz; qt = within / gsz;
  } else if (sw < 0) {
    b = (by % (unsigned)heads) * perHead + by / (unsigned)heads; qt = bx;
  }
  h = (int)(b / perHead);
  bRow = (uint32_t)(b % perHead) * (uint32_t)RR;
  q0 = (int)qt * BQ;
}

// O(1) exact bijection over [0, nFull): cyclic shift starting at diagonal d0 = min(2*qb, nFull-1),
// composed with up to 2 disjoint transpositions (p2 <-> s2) and (p3 <-> s3) so that diagonal tiles
// {d0, d1} and top-2 non-diagonal bias seed tiles {seed0, seed1} are ALWAYS visited in steps 0..3.
// Packed into ONE uint32_t (10b d0 | 10b (s2+1) | 10b (s3+1), supports nFull <= 1022 -> N <= 65408)
// so live loop register footprint is minimal (<= 128 regs, 0 B stack/spills on sm_80).
struct CertTileMap {
  uint32_t packed;  // bits 0..9: d0, bits 10..19: s2+1 (0=unused), bits 20..29: s3+1 (0=unused)

  __host__ __device__ __forceinline__ void init(int qb, int nf, uint16_t seed0, uint16_t seed1) {
    const int d0 = (2 * qb < nf) ? (2 * qb) : (nf - 1);
    const int d1 = (d0 + 1 < nf) ? (d0 + 1) : 0;
    const int q2 = (d0 + 2 < nf) ? (d0 + 2) : (d0 + 2 - nf);
    const int q3 = (d0 + 3 < nf) ? (d0 + 3) : (d0 + 3 - nf);
    int a = ((int)seed0 < nf && (int)seed0 != d0 && (int)seed0 != d1) ? (int)seed0 : -1;
    int b = ((int)seed1 < nf && (int)seed1 != d0 && (int)seed1 != d1 && (int)seed1 != a) ? (int)seed1 : -1;
    int s2 = -1, s3 = -1;
    if (a == q2) {
      if (b >= 0 && b != q3) s3 = b;
    } else if (a == q3) {
      if (b >= 0 && b != q2) s2 = b;
    } else if (b == q2) {
      if (a >= 0) s3 = a;
    } else if (b == q3) {
      if (a >= 0) s2 = a;
    } else {
      s2 = a;
      s3 = b;
    }
    packed = ((uint32_t)d0 & 0x3FFu)
           | (((uint32_t)(s2 + 1) & 0x3FFu) << 10)
           | (((uint32_t)(s3 + 1) & 0x3FFu) << 20);
  }

  __host__ __device__ __forceinline__ int at(int step, int nf) const {
    const int d0 = (int)(packed & 0x3FFu);
    const int s2 = (int)((packed >> 10) & 0x3FFu) - 1;
    const int s3 = (int)((packed >> 20) & 0x3FFu) - 1;
    const int p2 = (d0 + 2 < nf) ? (d0 + 2) : (d0 + 2 - nf);
    const int p3 = (d0 + 3 < nf) ? (d0 + 3) : (d0 + 3 - nf);
    int kb = d0 + step;
    if (kb >= nf) kb -= nf;
    if (s2 >= 0) kb = (kb == p2) ? s2 : ((kb == s2) ? p2 : kb);
    if (s3 >= 0) kb = (kb == p3) ? s3 : ((kb == s3) ? p3 : kb);
    return kb;
  }
};

// =========================================================================
// 1-Sync Shared-Bias Top-2 Non-Diagonal Seed Finder (runs ONCE per gridAttn call, shared across
// all R rows). Each of the 8 warps scans disjoint BK=64 key tiles with pure warp-shuffle reduction
// (ZERO __syncthreads() inside the loop), merging top-2 across 8 warps in ONE final barrier.
//   Grid: (nq = ceil(n/128), heads), Block: 256 threads, 96 B static SMEM, 0 B spills.
//   Portable across sm_75, sm_80, sm_86 (no arch-specific PTX).
// =========================================================================
__global__ void __launch_bounds__(256, 2)
certGridBiasSeedK(const half* __restrict__ bias, int biasStride,
                  uint16_t* __restrict__ seedOut, int n, int heads)
#if LF_OWN(4)
{
  const int qb = (int)blockIdx.x;
  const int h = (int)blockIdx.y;
  const int nq = (n + 127) >> 7;
  if (qb >= nq || h >= heads) return;

  const int nFull = n >> 6;
  const int tid = (int)threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int q0 = qb << 7;
  const int diag0 = (2 * qb < nFull) ? (2 * qb) : (nFull - 1);
  const int diag1 = (diag0 + 1 < nFull) ? (diag0 + 1) : 0;

  const half* biasHead = bias + (size_t)h * (size_t)n * (size_t)biasStride;
  const int rBase = lane >> 3;        // 0..3 (4 rows per step x 32 steps = 128 rows)
  const int col8 = (lane & 7) << 3;   // 0, 8, ..., 56 (8 lanes cover 64 cols = 128 B coalesced)

  float bestV0 = -1e30f, bestV1 = -1e30f;
  uint16_t bestK0 = 0xFFFFu, bestK1 = 0xFFFFu;

  for (int kb = warp; kb < nFull; kb += 8) {
    if (kb == diag0 || kb == diag1) continue;
    const int k0 = (kb << 6) + col8;
    float tmax = -1e30f;
    for (int s = 0; s < 32; ++s) {
      const int qi = q0 + rBase + (s << 2);
      if (qi < n) {
        const uint4 v = *reinterpret_cast<const uint4*>(biasHead + (size_t)qi * (size_t)biasStride + k0);
        const uint32_t ws[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&ws[i]));
          if (isfinite(f2.x)) tmax = fmaxf(tmax, f2.x);
          if (isfinite(f2.y)) tmax = fmaxf(tmax, f2.y);
        }
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      tmax = fmaxf(tmax, __shfl_xor_sync(~0u, tmax, off));
    }
    if (lane == 0) {
      if (tmax > bestV0) {
        bestV1 = bestV0; bestK1 = bestK0;
        bestV0 = tmax;   bestK0 = (uint16_t)kb;
      } else if (tmax > bestV1) {
        bestV1 = tmax;   bestK1 = (uint16_t)kb;
      }
    }
  }

  __shared__ float sVal[16];
  __shared__ uint16_t sKey[16];
  if (lane == 0) {
    sVal[warp * 2 + 0] = bestV0;
    sKey[warp * 2 + 0] = bestK0;
    sVal[warp * 2 + 1] = bestV1;
    sKey[warp * 2 + 1] = bestK1;
  }
  __syncthreads();

  if (tid == 0) {
    float gV0 = -1e30f, gV1 = -1e30f;
    uint16_t gK0 = 0xFFFFu, gK1 = 0xFFFFu;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float v = sVal[i];
      const uint16_t k = sKey[i];
      if (k == 0xFFFFu) continue;
      if (v > gV0) {
        gV1 = gV0; gK1 = gK0;
        gV0 = v;   gK0 = k;
      } else if (v > gV1) {
        gV1 = v;   gK1 = k;
      }
    }
    const size_t outIdx = ((size_t)h * (size_t)nq + (size_t)qb) * 2u;
    seedOut[outIdx + 0u] = gK0;
    seedOut[outIdx + 1u] = gK1;
  }
}
#else
;
#endif

// =========================================================================
// 64 KB 1-BAR 2-Stage 128x2 BK=64 Certified Seeded Sparse Kernel
//   256 threads = 2 CTAs/SM = 16 warps/SM on 164 KB sm_80, <= 128 regs, 0 B stack/spills,
//   STL=0 / LDL=0. Requires n >= 256 (caller enforces n >= LF_CERTFLASH80_GRID_MIN_N >= 512).
// =========================================================================
template <class OT, int TAU_LOG2, int HYB_EXP>
__global__ void __launch_bounds__(256, fitBlocks(2, 65536))
certFlashGrid80_64k_128x2_bk64K(const half* __restrict__ qkvg, const half* __restrict__ bias,
    int biasStride, OT* __restrict__ out, const uint16_t* __restrict__ seedKb,
    int n, int heads, float scale,
    size_t rowsTotal, size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride, int sw)
#if LF_OWN(4)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  constexpr int D = 32, RR = 2, MT = 2, BK = 64, BQ = 128, LDK = 32, LDB = 64;
  constexpr int KV_STEP = 32, KV_K = 2, B_STEP = 32, B_K = 4;
  constexpr size_t KV_BYTES = (size_t)RR * 2 * BK * LDK * 2;  // 16,384 B
  constexpr size_t B_BYTES  = (size_t)BQ * LDB * 2;           // 16,384 B
  constexpr size_t STAGE    = KV_BYTES + B_BYTES;             // 32,768 B
  static_assert(2 * STAGE == 65536, "exact 64 KB (2c/16w on 164 KB sm_80)");
  static_assert((size_t)RR * BQ * D * 2 <= STAGE, "gate buffer fits in idle stage");
  static_assert((size_t)8 * (16 * MT) * (D + 8) * 2 <= STAGE, "output staging fits in idle stage");
  extern __shared__ __align__(16) unsigned char smem[];

  const int tid = (int)threadIdx.x;
  const int rg = tid >> 7, tr = tid & 127;
  const int warp = tr >> 5, lane = tid & 31;
  const uint32_t smBase = (uint32_t)__cvta_generic_to_shared(smem);

  const half* kvBase;
  const half* bBase;
  uint32_t bMask;
  uint32_t qa[MT][2][4];
  CertTileMap tmap;
  {
    int h, q0; uint32_t bRow;
    cf80DecodeBlock<false, BQ, RR>((unsigned)((rowsTotal + RR - 1) / RR), heads, sw, h, bRow, q0);
    uint32_t rl = bRow + (uint32_t)rg;
    if ((size_t)rl >= rowsTotal) rl = (uint32_t)(rowsTotal - 1);
    const int Wd = heads * D;
    const int kvRow0 = tr >> 2, kvCol0 = (tr & 3) * 8;
    const int bQi0 = tid >> 3, bCol0 = (tid & 7) * 8;
    const int nFull0 = n >> 6;
    const int qb = q0 >> 7;
    const int nq = (n + 127) >> 7;
    uint16_t sd0 = 0xFFFFu, sd1 = 0xFFFFu;
    if (seedKb != nullptr) {
      const size_t sIdx = ((size_t)h * (size_t)nq + (size_t)qb) * 2u;
      sd0 = seedKb[sIdx + 0u];
      sd1 = seedKb[sIdx + 1u];
    }
    tmap.init(qb, nFull0, sd0, sd1);
    tmap.packed = __shfl_sync(~0u, tmap.packed, 0);
    bMask = (((q0 + warp * 32) < n) ? 16u : 0u)
          | ((q0 + bQi0      < n) ? 1u : 0u)
          | ((q0 + bQi0 + 32 < n) ? 2u : 0u)
          | ((q0 + bQi0 + 64 < n) ? 4u : 0u)
          | ((q0 + bQi0 + 96 < n) ? 8u : 0u);
    const half* base = qkvg + (size_t)rl * rowStride + h * D;
    kvBase = base + (size_t)kvRow0 * posStride + Wd + kvCol0;
    bBase  = bias + (size_t)h * (size_t)n * (size_t)biasStride
           + (size_t)(q0 + bQi0 < n ? q0 + bQi0 : 0) * (size_t)biasStride + bCol0;

    const int j0 = tmap.at(0, nFull0) * BK;

    const uint32_t kvSm0 = smBase + (uint32_t)((rg * 2 * BK * LDK + fa2Kv<D>(kvRow0, kvCol0)) * 2);
    const uint32_t bSm0  = smBase + (uint32_t)KV_BYTES + (uint32_t)((bQi0 * 64 + (((bCol0 >> 3) ^ (bQi0 & 7)) << 3)) * 2);
    const size_t stepKV = (size_t)KV_STEP * posStride, stepB = (size_t)B_STEP * biasStride;
    const half* kvPtr = kvBase + (size_t)j0 * posStride;
    const half* bPtr  = bBase + j0;
#pragma unroll
    for (int k = 0; k < KV_K; ++k) {
      const half* p = kvPtr + (size_t)k * stepKV;
      const uint32_t dst = kvSm0 + (uint32_t)(k * KV_STEP * 32 * 2);
      cf80Cp16(dst, p, true);
      cf80Cp16(dst + (uint32_t)(BK * LDK * 2), p + Wd, true);
    }
#pragma unroll
    for (int k = 0; k < B_K; ++k) {
      const bool ok = (bMask & (1u << k)) != 0u;
      cf80Cp16z(bSm0 + (uint32_t)(k * B_STEP * 64 * 2), bPtr + (size_t)k * stepB, ok);
    }
    cpCommit();

    half* Qs = (half*)(smem + STAGE) + rg * BQ * D;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int qr = kvRow0 + k * KV_STEP, i = q0 + qr;
      const uint4 v = (i < n) ? *reinterpret_cast<const uint4*>(base + (size_t)i * posStride + kvCol0)
                              : make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4*>(Qs + fa2Kv<D>(qr, kvCol0)) = v;
    }
    __syncthreads();
    const __half2 hsc = __float2half2_rn(scale * LOG2E);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int qr = warp * 32 + mt * 16 + (lane & 15);
      ldsm4(qa[mt][0], Qs + fa2Kv<D>(qr, (lane >> 4) * 8));
      ldsm4(qa[mt][1], Qs + fa2Kv<D>(qr, 16 + (lane >> 4) * 8));
#pragma unroll
      for (int ks = 0; ks < 2; ++ks)
#pragma unroll
        for (int e = 0; e < 4; ++e) qa[mt][ks][e] = asU32(__hmul2(asH2(qa[mt][ks][e]), hsc));
    }
  }

  auto issueFast = [&](int kb, int st) {
    const int j0 = kb * BK;
    const int Wd = heads * D;
    const int kvRow0 = tr >> 2, kvCol0 = (tr & 3) * 8;
    const uint32_t stOff = st ? (uint32_t)STAGE : 0u;
    const uint32_t kvSm = smBase + stOff + (uint32_t)((rg * 2 * BK * LDK + fa2Kv<D>(kvRow0, kvCol0)) * 2);
    const size_t stepKV = (size_t)KV_STEP * posStride;
    const half* kvPtr = kvBase + (size_t)j0 * posStride;
#pragma unroll
    for (int k = 0; k < KV_K; ++k) {
      const half* p = kvPtr + (size_t)k * stepKV;
      const uint32_t dst = kvSm + (uint32_t)(k * KV_STEP * 32 * 2);
      cf80Cp16(dst, p, true);
      cf80Cp16(dst + (uint32_t)(BK * LDK * 2), p + Wd, true);
    }
    const int bQi0 = tid >> 3, bCol0 = (tid & 7) * 8;
    const uint32_t bSm = smBase + stOff + (uint32_t)KV_BYTES
                       + (uint32_t)((bQi0 * 64 + (((bCol0 >> 3) ^ (bQi0 & 7)) << 3)) * 2);
    const size_t stepB = (size_t)B_STEP * biasStride;
    const half* bPtr = bBase + j0;
#pragma unroll
    for (int k = 0; k < B_K; ++k) {
      const bool ok = (bMask & (1u << k)) != 0u;
      cf80Cp16(bSm + (uint32_t)(k * B_STEP * 64 * 2), ok ? bPtr : bBase, ok);
      bPtr += stepB;
    }
    cpCommit();
  };

  auto issueLast = [&](int j0, int st) {
    const int Wd = heads * D;
    const int kvRow0 = tr >> 2, kvCol0 = (tr & 3) * 8;
    const uint32_t stOff = st ? (uint32_t)STAGE : 0u;
    const uint32_t kvSm = smBase + stOff + (uint32_t)((rg * 2 * BK * LDK + fa2Kv<D>(kvRow0, kvCol0)) * 2);
    const size_t stepKV = (size_t)KV_STEP * posStride;
    const half* kvPtr = kvBase + (size_t)j0 * posStride;
#pragma unroll
    for (int k = 0; k < KV_K; ++k) {
      const bool ok = j0 + kvRow0 + k * KV_STEP < n;
      const half* p = kvPtr + (size_t)k * stepKV;
      const uint32_t dst = kvSm + (uint32_t)(k * KV_STEP * 32 * 2);
      cf80Cp16z(dst, p, ok);
      cf80Cp16z(dst + (uint32_t)(BK * LDK * 2), p + Wd, ok);
    }
    const int bQi0 = tid >> 3, bCol0 = (tid & 7) * 8;
    const uint32_t bSm = smBase + stOff + (uint32_t)KV_BYTES
                       + (uint32_t)((bQi0 * 64 + (((bCol0 >> 3) ^ (bQi0 & 7)) << 3)) * 2);
    const size_t stepB = (size_t)B_STEP * biasStride;
    const half* bPtr = bBase + j0;
#pragma unroll
    for (int k = 0; k < B_K; ++k) {
      const bool ok = ((bMask & (1u << k)) != 0u) && (j0 + bCol0 < n);
      cf80Cp16z(bSm + (uint32_t)(k * B_STEP * 64 * 2), bPtr + (size_t)k * stepB, ok);
    }
    cpCommit();
  };

  uint32_t o[MT][4][2] = {};
  float l0[MT] = {}, l1[MT] = {};
  __half2 mxh[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) mxh[mt] = asH2(0xFBFFFBFFu);

  auto computeTile = [&](int st, bool isFirst, bool isLast, int j0) {
    const uint32_t stBase = smBase + (st ? (uint32_t)STAGE : 0u);
    const uint32_t K = stBase + (uint32_t)(rg * 2 * BK * LDK * 2);
    const uint32_t V = K + (uint32_t)(BK * LDK * 2);
    const uint32_t B = stBase + (uint32_t)KV_BYTES;
    uint32_t sh[MT][8][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int brow = warp * 32 + mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
      for (int nt = 0; nt < 8; nt += 2) {
        uint32_t r4[4];
        cf80Ldsm4(r4, B + (uint32_t)((brow * 64 + (((nt + (lane >> 4)) ^ (brow & 7)) << 3)) * 2));
        sh[mt][nt][0] = r4[0]; sh[mt][nt][1] = r4[1]; sh[mt][nt + 1][0] = r4[2]; sh[mt][nt + 1][1] = r4[3];
      }
    }
    const uint32_t kLaneOff = (uint32_t)(fa2Kv<D>(lane & 7, (lane >> 3) * 8) * 2);
    uint32_t kb[2][4];
    cf80Ldsm4(kb[0], K + kLaneOff);
    if (isLast) {
      const int tig = lane & 3;
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const int jg = j0 + nt * 8 + tig * 2;
          if (jg >= n) { sh[mt][nt][0] = 0xFC00FC00u; sh[mt][nt][1] = 0xFC00FC00u; }
          else if (jg + 1 >= n) {
            sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u;
            sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u;
          }
        }
    }
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int cur = nt & 1;
      if (nt + 1 < 8) cf80Ldsm4(kb[cur ^ 1], K + (uint32_t)((nt + 1) * 8 * 32 * 2) + kLaneOff);
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        mma16816h(sh[mt][nt], qa[mt][0], kb[cur][0], kb[cur][1]);
        mma16816h(sh[mt][nt], qa[mt][1], kb[cur][2], kb[cur][3]);
      }
    }

    const __half2 h4 = __float2half2_rn(LF_SPEC_RISE16);
    const __half2 hSkip = __float2half2_rn(-(float)TAU_LOG2);
    uint32_t bm[MT], overBits = 0u, liveBits = 0u;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      __half2 x0 = asH2(sh[mt][0][0]), x1 = asH2(sh[mt][0][1]);
#pragma unroll
      for (int nt = 1; nt < 8; ++nt) {
        x0 = __hmax2_nan(x0, asH2(sh[mt][nt][0]));
        x1 = __hmax2_nan(x1, asH2(sh[mt][nt][1]));
      }
      bm[mt] = asU32(__hmax2_nan(asH2(__byte_perm(asU32(x0), asU32(x1), 0x5410u)),
                                 asH2(__byte_perm(asU32(x0), asU32(x1), 0x7632u))));
      const __half2 diff = __hsub2(asH2(bm[mt]), mxh[mt]);
      overBits |= asU32(__hgtu2(diff, h4));
      // Keep rounded ties. A gap just below 8 can round to exactly 8 in FP16.
      liveBits |= asU32(__hgeu2(diff, hSkip));
    }

    // Certified Warp-32 x BK=64 L2 SFU+PV skip with strict Rule-1 V finite verification.
    if (!isFirst && !__any_sync(~0u, liveBits != 0u)) {
      if (!cf80VTileNonFinite(V, lane)) return;
    }

    if (isFirst || __any_sync(~0u, overBits != 0u)) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        uint32_t m = bm[mt];
        m = asU32(__hmax2_nan(asH2(m), asH2(__shfl_xor_sync(~0u, m, 1))));
        m = asU32(__hmax2_nan(asH2(m), asH2(__shfl_xor_sync(~0u, m, 2))));
        const __half2 nm = isFirst ? asH2(m) : __hmax2_nan(mxh[mt], asH2(m));
        if (!isFirst) {
          const uint32_t sc2 = ex2h2(asU32(__hsub2(mxh[mt], nm)));
          const __half2 hc0 = asH2(__byte_perm(sc2, sc2, 0x1010u));
          const __half2 hc1 = asH2(__byte_perm(sc2, sc2, 0x3232u));
#pragma unroll
          for (int et = 0; et < 4; ++et) {
            o[mt][et][0] = asU32(__hmul2(asH2(o[mt][et][0]), hc0));
            o[mt][et][1] = asU32(__hmul2(asH2(o[mt][et][1]), hc1));
          }
          const float2 cf = __half22float2(asH2(sc2));
          l0[mt] *= cf.x;
          l1[mt] *= cf.y;
        }
        mxh[mt] = nm;
      }
    }
    uint32_t vb[2][4];
    cf80Ldsm4t(vb[0], V + (uint32_t)(fa2Kv<D>(((lane >> 3) & 1) * 8 + (lane & 7), (lane >> 4) * 8) * 2));
    __half2 hm[MT][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const uint32_t nm = asU32(mxh[mt]);
      hm[mt][0] = asH2(__byte_perm(nm, nm, 0x1010u));
      hm[mt][1] = asH2(__byte_perm(nm, nm, 0x3232u));
    }
    const __half2 h8 = __float2half2_rn(8.f);
    uint32_t tSum0[MT] = {}, tSum1[MT] = {};
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      uint32_t pa[MT][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        pa[mt][0] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2 * t][0]),     hm[mt][0]), h8)));
        pa[mt][1] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2 * t][1]),     hm[mt][1]), h8)));
        pa[mt][2] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2 * t + 1][0]), hm[mt][0]), h8)));
        if constexpr (HYB_EXP >= 1) {
          pa[mt][3] = cf80Ex2FmaM8(asU32(__hsub2(asH2(sh[mt][2 * t + 1][1]), hm[mt][1])));
        } else {
          pa[mt][3] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2 * t + 1][1]), hm[mt][1]), h8)));
        }
      }
      cf80Ldsm4t(vb[1], V + (uint32_t)(fa2Kv<D>(t * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), (2 + (lane >> 4)) * 8) * 2));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        mma16816h(o[mt][0], pa[mt], vb[0][0], vb[0][1]);
        mma16816h(o[mt][1], pa[mt], vb[0][2], vb[0][3]);
      }
      if (t + 1 < 4) cf80Ldsm4t(vb[0], V + (uint32_t)(fa2Kv<D>((t + 1) * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), (lane >> 4) * 8) * 2));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        cf80MmaPairAccLsum(o[mt][2], o[mt][3], tSum0[mt], tSum1[mt], pa[mt], vb[1][0], vb[1][1], vb[1][2], vb[1][3]);
      }
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const float2 f0 = __half22float2(asH2(tSum0[mt]));
      const float2 f1 = __half22float2(asH2(tSum1[mt]));
      l0[mt] += f0.x + f0.y;
      l1[mt] += f1.x + f1.y;
    }
  };

  // Hot counted loop over steps 0..tiles-2 (compile-time isLast=false -> compact 2-copy kernel, 0 B spills).
  const int nFull = n >> 6;
  const int tiles = (n + BK - 1) >> 6;
  const bool nTail = (tiles > nFull);
  for (int step = 0; step < tiles - 1; ++step) {
    const int st = step & 1;
    cpWait<0>(); __syncthreads();
    if (nTail && step == tiles - 2)
      issueLast(nFull * BK, st ^ 1);
    else
      issueFast(tmap.at(step + 1, nFull), st ^ 1);
    if (bMask & 16u) computeTile(st, step == 0, false, 0);
  }

  // Final tile overlapped with Gate G prefetch into idle stage (st ^ 1).
  {
    const int last = tiles - 1, st = last & 1;
    cpWait<0>(); __syncthreads();
    {
      int h_g, q0_g; uint32_t bRow_g;
      cf80DecodeBlock<true, BQ, RR>((unsigned)((rowsTotal + RR - 1) / RR), heads, sw, h_g, bRow_g, q0_g);
      (void)h_g; (void)bRow_g;
      const int Wd = heads * D;
      const int kvRow0 = tr >> 2, kvCol0 = (tr & 3) * 8;
      const half* gPtr0 = kvBase + 2 * Wd + (size_t)q0_g * posStride;
      const uint32_t gBase = smBase + ((st ^ 1) ? (uint32_t)STAGE : 0u) + (uint32_t)(rg * BQ * D * 2);
      const size_t stepKV = (size_t)KV_STEP * posStride;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int qr = kvRow0 + k * KV_STEP;
        const bool ok = (q0_g + qr) < n;
        cf80Cp16z(gBase + (uint32_t)((qr * D + kvCol0) * 2), gPtr0 + (size_t)k * stepKV, ok);
      }
      cpCommit();
    }
    if (bMask & 16u) computeTile(st, false, nTail, nFull * BK);
  }
  cpWait<0>(); __syncthreads();
  int h_ep, q0_ep; uint32_t bRow_ep;
  cf80DecodeBlock<true, BQ, RR>((unsigned)((rowsTotal + RR - 1) / RR), heads, sw, h_ep, bRow_ep, q0_ep);
  const uint32_t rl_ep = bRow_ep + (uint32_t)rg;
  if (!(bMask & 16u) || (size_t)rl_ep >= rowsTotal) return;
  const half* G = (const half*)(smem + (size_t)(tiles & 1) * STAGE) + (size_t)rg * BQ * D;
  half* Ys = (half*)(smem + (size_t)((tiles - 1) & 1) * STAGE) + (size_t)(tid >> 5) * 32 * (D + 8);
  const int g = lane >> 2, tig = lane & 3;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    float s0 = l0[mt], s1 = l1[mt];
    s0 += __shfl_xor_sync(~0u, s0, 1); s0 += __shfl_xor_sync(~0u, s0, 2);
    s1 += __shfl_xor_sync(~0u, s1, 1); s1 += __shfl_xor_sync(~0u, s1, 2);
    const float inv0 = 1.f / s0, inv1 = 1.f / s1;
    const int r0 = warp * 32 + mt * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 o0 = __half22float2(asH2(o[mt][et][0])), o1 = __half22float2(asH2(o[mt][et][1]));
      const float2 a = __half22float2(*reinterpret_cast<const half2*>(G + r0 * D + e));
      const float2 b2 = __half22float2(*reinterpret_cast<const half2*>(G + r1 * D + e));
      const float y00 = o0.x * inv0 * sigmH(a.x), y01 = o0.y * inv0 * sigmH(a.y);
      const float y10 = o1.x * inv1 * sigmH(b2.x), y11 = o1.y * inv1 * sigmH(b2.y);
      if constexpr (std::is_same_v<OT, half>) {
        *reinterpret_cast<half2*>(Ys + (mt * 16 + g) * (D + 8) + e)     = __floats2half2_rn(y00, y01);
        *reinterpret_cast<half2*>(Ys + (mt * 16 + g + 8) * (D + 8) + e) = __floats2half2_rn(y10, y11);
      } else {
        *reinterpret_cast<__nv_bfloat162*>(Ys + (mt * 16 + g) * (D + 8) + e)     = __floats2bfloat162_rn(y00, y01);
        *reinterpret_cast<__nv_bfloat162*>(Ys + (mt * 16 + g + 8) * (D + 8) + e) = __floats2bfloat162_rn(y10, y11);
      }
    }
  }
  __syncwarp();
#pragma unroll
  for (int r0 = 0; r0 < 32; r0 += 8) {
    const int r = r0 + (lane >> 2), c = (lane & 3) * 8;
    const int i = q0_ep + warp * 32 + r;
    if (i < n)
      *reinterpret_cast<uint4*>(out + (size_t)rl_ep * outRowStride + (size_t)i * outPosStride + h_ep * D + c) =
          *reinterpret_cast<const uint4*>(Ys + r * (D + 8) + c);
  }
#else
  (void)qkvg; (void)bias; (void)biasStride; (void)out; (void)seedKb; (void)n; (void)heads; (void)scale;
  (void)rowsTotal; (void)rowStride; (void)posStride; (void)outRowStride; (void)outPosStride; (void)sw;
  __trap();
#endif
}
#else
;
#endif

constexpr int SEED_MAX_PAIRS = 2048;  // 2048 x 2 uint16_t = 8 KB (supports H=4, N <= 65536)
constexpr size_t SEED_BUF_BYTES = (size_t)SEED_MAX_PAIRS * 2 * sizeof(uint16_t);
inline LF_TLS uint16_t* SEED_BUF = nullptr;

// Probe loaded device code (ptxVersion in [80, 89)), 2-CTA/SM SMEM capacity (>= 128 KB/SM),
// set dynamic SMEM attributes, and preallocate 8 KB seed buffer via lfMalloc outside CUDA Graph
// capture. Strict Rule-2 & Rule-4 compliance: SEED_BUF is preallocated once outside capture;
// if unavailable, ready64() returns false so tile-visit order is always deterministic &
// free-memory-independent.
inline bool ready64() {
  static LF_TLS int state = -1;
  if (state >= 0) return state != 0;
  if (capturingNow()) return false;
  const int cc = ccOf();
  if (!bf16Kernels() || cc < 80 || cc >= 89 || !fitsSmem(65536)) {
    state = 0;
    return false;
  }
  int dev = 0, perSm = 0;
  if (cudaGetDevice(&dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&perSm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev) != cudaSuccess ||
      (size_t)perSm < (size_t)2 * 65536) {
    (void)cudaGetLastError();
    state = 0;
    return false;
  }
  cudaFuncAttributes aH{}, aB{}, aS{};
  const bool ok =
      cudaFuncGetAttributes(&aH, certFlashGrid80_64k_128x2_bk64K<half, LF_CERTFLASH80_GRID_TAU, LF_CERTFLASH80_GRID_HYB_EXP>) == cudaSuccess &&
      cudaFuncGetAttributes(&aB, certFlashGrid80_64k_128x2_bk64K<__nv_bfloat16, LF_CERTFLASH80_GRID_TAU, LF_CERTFLASH80_GRID_HYB_EXP>) == cudaSuccess &&
      cudaFuncGetAttributes(&aS, certGridBiasSeedK) == cudaSuccess &&
      aH.ptxVersion >= 80 && aH.ptxVersion < 89 &&
      aB.ptxVersion >= 80 && aB.ptxVersion < 89;
  if (!ok) {
    (void)cudaGetLastError();
    state = 0;
    return false;
  }
  smemAttr((certFlashGrid80_64k_128x2_bk64K<half, LF_CERTFLASH80_GRID_TAU, LF_CERTFLASH80_GRID_HYB_EXP>), 65536);
  smemAttr((certFlashGrid80_64k_128x2_bk64K<__nv_bfloat16, LF_CERTFLASH80_GRID_TAU, LF_CERTFLASH80_GRID_HYB_EXP>), 65536);
  if (!SEED_BUF) {
    uint16_t* p = nullptr;
    if (lfMalloc(&p, SEED_BUF_BYTES) != cudaSuccess) {
      (void)cudaGetLastError();
      state = 0;
      return false;
    }
    SEED_BUF = p;
  }
  state = 1;
  return true;
}

inline void warm() { (void)ready64(); }

template <class OT>
inline bool run32(const half* qkvg, const half* bias, int stride, OT* out, int n, int heads, size_t rows,
                  float scale, const float* qBias, size_t rowStride = 0, size_t posStride = 0,
                  size_t outRowStride = 0, size_t outPosStride = 0) {
  static_assert(std::is_same_v<OT, half> || std::is_same_v<OT, __nv_bfloat16>, "OT must be half or __nv_bfloat16");
  // Strictly --approx ONLY and C=128 narrow pair track (heads == 4, D == 32):
  // exact mode (--approx=0) and wide C>=256 tracks (heads >= 8) NEVER enter this path.
  if (!MODEL_ON || !lfmath::allowApprox() || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return false;
  if (!bias || qBias || n < LF_CERTFLASH80_GRID_MIN_N || n < 256 || n > 65408 ||
      heads != 4 || rows < 16 || stride < n || (stride % 8) != 0)
    return false;
  const int nq = (n + 127) / 128;
  if ((size_t)heads * (size_t)nq > (size_t)SEED_MAX_PAIRS) return false;
  const size_t W = (size_t)heads * 32;
  if (!posStride) {
    rowStride = (size_t)n * 4 * W; posStride = 4 * W;
    outRowStride = (size_t)n * W; outPosStride = W;
  }
  if ((rowStride % 8) != 0 || (posStride % 8) != 0 || (outRowStride % 8) != 0 || (outPosStride % 8) != 0)
    return false;
  if ((((uintptr_t)qkvg | (uintptr_t)bias | (uintptr_t)out) & 15) != 0) return false;
  if (!ready64()) return false;

  dim3 seedGrid((unsigned)nq, (unsigned)heads);
  certGridBiasSeedK<<<seedGrid, 256, 0, STREAM>>>(bias, stride, SEED_BUF, n, heads);

  const int sw = n >= 3500 ? 4 : FA2_SW_SMALL;
  const size_t per = (size_t)(65535 / heads) * 2;
  for (size_t at = 0; at < rows; at += per) {
    const size_t r = std::min(per, rows - at);
    dim3 grid((unsigned)nq, (unsigned)((r + 1) / 2 * heads));
    if constexpr (std::is_same_v<OT, half>) {
      certFlashGrid80_64k_128x2_bk64K<half, LF_CERTFLASH80_GRID_TAU, LF_CERTFLASH80_GRID_HYB_EXP><<<grid, 256, 65536, STREAM>>>(
          qkvg + at * rowStride, bias, stride, out + at * outRowStride, SEED_BUF, n, heads, scale, r,
          rowStride, posStride, outRowStride, outPosStride, sw);
    } else {
      certFlashGrid80_64k_128x2_bk64K<__nv_bfloat16, LF_CERTFLASH80_GRID_TAU, LF_CERTFLASH80_GRID_HYB_EXP><<<grid, 256, 65536, STREAM>>>(
          qkvg + at * rowStride, bias, stride, out + at * outRowStride, SEED_BUF, n, heads, scale, r,
          rowStride, posStride, outRowStride, outPosStride, sw);
    }
  }
  return true;
}

}  // namespace certflash80_grid

#endif  // LF_CERTFLASH80_GRID
