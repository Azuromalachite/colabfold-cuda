// opm_rhad64_i4.cuh - CuBeans-Evolved Micro-Scaled BK=128 Rademacher-Had64 INT4
// Outer Product Mean (OPM) Contraction (sm_80..sm_88).
//
// Discovered via 4,000-eval unshackled CuBeans PT-EMC evolution (evolve_opm_sm86.py)
// on real OpenBind-0 OPM dumps (2e7z train; unseen 1sx3 & 5lc8 val):
//   - Zero dropped MSA sequences, zero mean-centering, zero SVD.
//   - Deterministic +/-1 Rademacher sign-flip + orthogonal H_64 rotation along zero-padded
//     K_pad = ceil(K / 128) * 128 spreads late-layer MSA crest spikes (25x-32x in c03),
//     enabling symmetric micro-scaled INT4 ([-7, 7]) with native Ampere
//     mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 (568 TOPS = 4x FP16 peak!).
//   - 3-stage cp.async 128x128 fused FP16 epilogue (zero int32 temp buffer, 20 MB scratch
//     vs 167 MB for opmhad64_i8 at n=1050).
//   - Default OFF (-DLF_OPM_RHAD64_I4=0), gated on --fp8 && --approx && sm_80..sm_88,
//     !PV_HACC_OFF && !PV_HACC_HOLD, sets PV_HACC_USED=true + bitwise pvOvfSlot.
//   - 0 B stack / 0 B spills across sm_75/80/86/89/90a, CUDA-Graph safe, LDD_LIBCUDA=0.
//
// Formal Bean spec: af3/src/bean/opm_rhad64_i4.bean (fp=4aa458f3bec76c97).
#pragma once
#include "kshard.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <atomic>
#include <cstddef>
#include <cstdint>

#ifndef LF_OPM_RHAD64_I4
#define LF_OPM_RHAD64_I4 0
#endif
#if LF_OPM_RHAD64_I4 != 0 && LF_OPM_RHAD64_I4 != 1
#error "LF_OPM_RHAD64_I4 must be 0 or 1"
#endif

#ifndef LF_OPM_RHAD64_I4_MIN_S
#define LF_OPM_RHAD64_I4_MIN_S 512
#endif

#ifndef LF_OPM_RHAD64_I4_MIN_M
#define LF_OPM_RHAD64_I4_MIN_M 8192
#endif

namespace opm_rhad64_i4 {

#if LF_OPM_RHAD64_I4 || defined(LF_OPM_RHAD64_I4_STANDALONE)

static constexpr uint64_t RAD64_SIGN = 0x965a3c69a5c3695aULL;
static constexpr uint32_t ST_BYTES   = 17408u; // 8192 A + 8192 B + 512 sA + 512 sB
static constexpr uint32_t OFF_B      = 8192u;
static constexpr uint32_t OFF_SA     = 16384u;
static constexpr uint32_t OFF_SB     = 16896u;
static constexpr uint32_t SMEM_BYTES = ST_BYTES * 3u; // 52,224 B

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint32_t sptr(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void cp16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cpCommit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N> __device__ __forceinline__ void cpWait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void imma16864_s4(int32_t (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t sw64b(int r, int c16) {
  return (uint32_t)(r * 64 + ((c16 ^ ((r >> 1) & 3)) << 4));
}
__device__ __forceinline__ void wht8_r(float (&v)[8]) {
  auto bf = [](float& a, float& b) { const float t = a + b; b = a - b; a = t; };
  bf(v[0], v[1]); bf(v[2], v[3]); bf(v[4], v[5]); bf(v[6], v[7]);
  bf(v[0], v[2]); bf(v[1], v[3]); bf(v[4], v[6]); bf(v[5], v[7]);
  bf(v[0], v[4]); bf(v[1], v[5]); bf(v[2], v[6]); bf(v[3], v[7]);
}
__device__ __forceinline__ uint32_t pack8_s4(const float (&v)[8], float inv) {
  uint32_t out = 0u;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    int q = __float2int_rn(v[i] * inv);
    q = max(-7, min(7, q));
    out |= ((uint32_t)(q & 0xF)) << (i * 4);
  }
  return out;
}
#endif

// Coalesced SMEM-transposed OPM RHad64 + BK=128 symmetric INT4 quantizer.
// Input: col-major X(rows, K) with ld=ldX (element (r, k) = X[k * ldX + r]).
// Output: row-major packed s4 Q4(Rpad, Kpad/2 B), FP32 scales S(Kpad/128, Rpad).
__global__ void __launch_bounds__(256)
quantOpmI4_128K(const half* __restrict__ X, uint32_t* __restrict__ Q4, float* __restrict__ S,
                unsigned* __restrict__ ovf, int rows, int K, int ldX, int Rpad, int Kpad)
#if LF_OWN(3)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __shared__ half smT[64][36];
  const int rBase = (int)blockIdx.x * 32;
  const int kb    = (int)blockIdx.y;
  const int kBase = kb * 128;
  const int tid   = (int)threadIdx.x;
  const int sub   = tid & 7;
  const int rLoc  = tid >> 3;
  const int gRow  = rBase + rLoc;

  float h0[8], h1[8];
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int k0 = kBase + p * 64;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int idx = tid + i * 256;
      const int kk  = idx >> 5;
      const int rr  = idx & 31;
      const int gr  = rBase + rr;
      const int gk  = k0 + kk;
      smT[kk][rr] = (gr < rows && gk < K) ? X[(size_t)gk * (size_t)ldX + (size_t)gr] : __float2half(0.f);
    }
    __syncthreads();
    float v[8];
    const uint32_t s8 = (uint32_t)((RAD64_SIGN >> (sub * 8)) & 0xffu);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float fv = __half2float(smT[sub * 8 + i][rLoc]);
      v[i] = ((s8 >> i) & 1u) ? -fv : fv;
    }
    wht8_r(v);
#pragma unroll
    for (int st = 1; st <= 4; st <<= 1) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float peer = __shfl_xor_sync(~0u, v[i], st);
        v[i] = (sub & st) ? (peer - v[i]) : (v[i] + peer);
      }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (p == 0) {
        h0[i] = v[i] * 0.125f;
      } else {
        h1[i] = v[i] * 0.125f;
      }
    }
    __syncthreads();
  }

  uint32_t uMax = 0u;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    uMax = max(uMax, __float_as_uint(fabsf(h0[i])));
    uMax = max(uMax, __float_as_uint(fabsf(h1[i])));
  }
#pragma unroll
  for (int o = 4; o >= 1; o >>= 1) {
    uMax = max(uMax, __shfl_xor_sync(~0u, uMax, o));
  }
  const bool nonFin = (uMax >= 0x7f800000u);
  const float mx = __uint_as_float(uMax);
  const bool ok = (!nonFin && uMax > 0x0d800000u);
  const float scF = nonFin ? __int_as_float(0x7fc00000) : (ok ? (mx * (1.f / 7.f)) : 0.f);
  const float inv = ok ? (7.f / mx) : 0.f;
  if (sub == 0 && gRow < Rpad) {
    S[(size_t)kb * (size_t)Rpad + (size_t)gRow] = scF;
    if (nonFin && ovf) {
      atomicOr(ovf, 1u);
    }
  }
  if (gRow < Rpad) {
    uint32_t* dst = Q4 + ((size_t)gRow * (size_t)Kpad + (size_t)kBase) / 8;
    dst[sub]     = ok ? pack8_s4(h0, inv) : 0u;
    dst[8 + sub] = ok ? pack8_s4(h1, inv) : 0u;
  }
#else
  (void)X; (void)Q4; (void)S; (void)ovf; (void)rows; (void)K; (void)ldX; (void)Rpad; (void)Kpad;
#endif
}
#else
;
#endif

// 3-Stage cp.async 128x128 8-warp (4x2) Micro-Scaled BK=128 INT4 GEMM with fused FP16 epilogue.
// Output: col-major P(M, N) ld=ldP directly in FP16 (0 B int32 temp buffer).
__global__ void __launch_bounds__(256, 1)
opmI4_128x128_3st_128K(const uint32_t* __restrict__ A4, const uint32_t* __restrict__ B4,
                       const float* __restrict__ sA, const float* __restrict__ sB,
                       half* __restrict__ P, unsigned* __restrict__ ovf,
                       int M, int N, int ldP, int Mpad, int Npad, int Kpad, float down)
#if LF_OWN(3)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  extern __shared__ __align__(16) uint8_t smem[];
  const uint32_t sb = sptr(smem);
  const int nM = Mpad / 128;
  const int nN = Npad / 128;
  const int flat = (int)blockIdx.x;
  const int grp = 4;
  const int grpSize = grp * nN;
  const int gId = flat / grpSize;
  const int firstM = gId * grp;
  const int gM = min(grp, nM - firstM);
  const int rem = flat - gId * grpSize;
  const int bm = (firstM + (rem % gM)) * 128;
  const int bn = (rem / gM) * 128;

  const int tid  = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm   = warp >> 1;
  const int wn   = warp & 1;
  const int kU32 = Kpad >> 3;
  const int nStages = Kpad >> 7;
  const int rowStrideB = Kpad >> 1;

  const uint8_t* aB = reinterpret_cast<const uint8_t*>(A4 + (size_t)bm * (size_t)kU32);
  const uint8_t* bB = reinterpret_cast<const uint8_t*>(B4 + (size_t)bn * (size_t)kU32);
  const float* saB = sA + bm;
  const float* sbB = sB + bn;

  const int r0 = tid >> 2;
  const int r1 = r0 + 64;
  const int c16 = tid & 3;
  const uint32_t sOff0 = sw64b(r0, c16);
  const uint32_t sOff1 = sw64b(r1, c16);

  auto loadSt = [&](int st, int kt) {
    const uint32_t base = sb + (uint32_t)(st * ST_BYTES);
    const int kOffB = kt * 64 + c16 * 16;
    cp16(base + sOff0,         aB + (size_t)r0 * (size_t)rowStrideB + (size_t)kOffB);
    cp16(base + sOff1,         aB + (size_t)r1 * (size_t)rowStrideB + (size_t)kOffB);
    cp16(base + OFF_B + sOff0, bB + (size_t)r0 * (size_t)rowStrideB + (size_t)kOffB);
    cp16(base + OFF_B + sOff1, bB + (size_t)r1 * (size_t)rowStrideB + (size_t)kOffB);
    if (tid < 32) {
      cp16(base + OFF_SA + (uint32_t)(tid * 16), saB + (size_t)kt * (size_t)Mpad + (size_t)(tid * 4));
    } else if (tid < 64) {
      const int j = tid - 32;
      cp16(base + OFF_SB + (uint32_t)(j * 16), sbB + (size_t)kt * (size_t)Npad + (size_t)(j * 4));
    }
    cpCommit();
  };

  float acc[2][8][4];
#pragma unroll
  for (int m = 0; m < 2; ++m) {
#pragma unroll
    for (int n = 0; n < 8; ++n) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        acc[m][n][e] = 0.f;
      }
    }
  }

  const int aRowL = lane & 15;
  const int aC16L = lane >> 4;
  const int bRowL = ((lane >> 4) << 3) + (lane & 7);
  const int bC16L = (lane >> 3) & 1;
  const int g     = lane >> 2;
  const int tig   = lane & 3;

  if (nStages > 0) {
    loadSt(0, 0);
  }
  if (nStages > 1) {
    loadSt(1, 1);
  }

  int cur = 0;
  for (int st = 0; st < nStages; ++st) {
    if (st + 1 < nStages) {
      cpWait<1>();
    } else {
      cpWait<0>();
    }
    __syncthreads();
    if (st + 2 < nStages) {
      const int nxt = (cur == 0) ? 2 : (cur - 1);
      loadSt(nxt, st + 2);
    }

    const uint32_t sBase = sb + (uint32_t)(cur * ST_BYTES);
    int32_t iAcc[2][8][4];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
#pragma unroll
      for (int n = 0; n < 8; ++n) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          iAcc[m][n][e] = 0;
        }
      }
    }

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int cOff = ks * 2;
      uint32_t ra[2][4];
      ldsm4(ra[0], sBase + sw64b(wm * 32 + aRowL, cOff + aC16L));
      ldsm4(ra[1], sBase + sw64b(wm * 32 + 16 + aRowL, cOff + aC16L));
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        uint32_t rb[4];
        ldsm4(rb, sBase + OFF_B + sw64b(wn * 64 + np * 16 + bRowL, cOff + bC16L));
        imma16864_s4(iAcc[0][np * 2 + 0], ra[0], rb[0], rb[1]);
        imma16864_s4(iAcc[0][np * 2 + 1], ra[0], rb[2], rb[3]);
        imma16864_s4(iAcc[1][np * 2 + 0], ra[1], rb[0], rb[1]);
        imma16864_s4(iAcc[1][np * 2 + 1], ra[1], rb[2], rb[3]);
      }
    }

    const float* smSA = reinterpret_cast<const float*>(smem + (size_t)(cur * ST_BYTES) + OFF_SA);
    const float* smSB = reinterpret_cast<const float*>(smem + (size_t)(cur * ST_BYTES) + OFF_SB);
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      const float sa0 = smSA[wm * 32 + m * 16 + g];
      const float sa1 = smSA[wm * 32 + m * 16 + g + 8];
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        const float2 sb2 = *reinterpret_cast<const float2*>(smSB + wn * 64 + n * 8 + tig * 2);
        acc[m][n][0] = fmaf(sa0 * sb2.x, (float)iAcc[m][n][0], acc[m][n][0]);
        acc[m][n][1] = fmaf(sa0 * sb2.y, (float)iAcc[m][n][1], acc[m][n][1]);
        acc[m][n][2] = fmaf(sa1 * sb2.x, (float)iAcc[m][n][2], acc[m][n][2]);
        acc[m][n][3] = fmaf(sa1 * sb2.y, (float)iAcc[m][n][3], acc[m][n][3]);
      }
    }
    cur = (cur == 2) ? 0 : (cur + 1);
  }

  int anyBad = 0;
#pragma unroll
  for (int m = 0; m < 2; ++m) {
    const int gr0 = bm + wm * 32 + m * 16 + g;
    const int gr1 = gr0 + 8;
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      const int gc = bn + wn * 64 + n * 8 + tig * 2;
      const float o0 = acc[m][n][0] * down;
      const float o1 = acc[m][n][1] * down;
      const float o2 = acc[m][n][2] * down;
      const float o3 = acc[m][n][3] * down;
      if (gc < N) {
        if (gr0 < M) {
          const half h0 = __float2half_rn(o0);
          if (!isfinite(__half2float(h0))) { anyBad = 1; }
          P[(size_t)gc * (size_t)ldP + (size_t)gr0] = h0;
        }
        if (gr1 < M) {
          const half h2 = __float2half_rn(o2);
          if (!isfinite(__half2float(h2))) { anyBad = 1; }
          P[(size_t)gc * (size_t)ldP + (size_t)gr1] = h2;
        }
      }
      if (gc + 1 < N) {
        if (gr0 < M) {
          const half h1 = __float2half_rn(o1);
          if (!isfinite(__half2float(h1))) { anyBad = 1; }
          P[(size_t)(gc + 1) * (size_t)ldP + (size_t)gr0] = h1;
        }
        if (gr1 < M) {
          const half h3 = __float2half_rn(o3);
          if (!isfinite(__half2float(h3))) { anyBad = 1; }
          P[(size_t)(gc + 1) * (size_t)ldP + (size_t)gr1] = h3;
        }
      }
    }
  }
  if (ovf && anyBad) {
    atomicOr(ovf, 1u);
  }
#else
  (void)A4; (void)B4; (void)sA; (void)sB; (void)P; (void)ovf;
  (void)M; (void)N; (void)ldP; (void)Mpad; (void)Npad; (void)Kpad; (void)down;
#endif
}
#else
;
#endif

inline bool eligible(int cc, int M, int N, int K) {
  return cc >= 80 && cc < 89 && M >= LF_OPM_RHAD64_I4_MIN_M && N >= 256 && K >= LF_OPM_RHAD64_I4_MIN_S && K <= 65536;
}

inline size_t align256(size_t n) {
  return (n + 255u) & ~size_t(255u);
}

inline size_t scratchBytes(int M, int N, int K) {
  const size_t Mp = (size_t)((M + 127) & ~127);
  const size_t Np = (size_t)((N + 127) & ~127);
  const size_t Kp = (size_t)((K + 127) & ~127);
  const size_t nk = Kp >> 7;
  return align256((Mp * Kp) >> 1) + align256((Np * Kp) >> 1) +
         align256(nk * Mp * sizeof(float)) + align256(nk * Np * sizeof(float));
}

#ifndef LF_OPM_RHAD64_I4_STANDALONE
// A private name, like opm8.work. A different family can grow or reuse a
// shared slot. Its presence alone would not prove this optional path ran.
constexpr const char* workKey = "opm4.work";
inline unsigned char* workspace(size_t bytes) {
  if (SCRATCH_NS) return nullptr;
  if (capturingNow()) {
    const auto plan = LEVERS.find(workKey);
    const auto held = SCRATCH.find(workKey);
    if (plan == LEVERS.end() || !plan->second.taken || plan->second.reserved < bytes ||
        held == SCRATCH.end() || !held->second.first || held->second.second < bytes) return nullptr;
  } else if (!leverForScratch(workKey, {{workKey, bytes}})) {
    return nullptr;
  }
  auto* buf = scratch<unsigned char>(workKey, bytes, false);
  if (!buf) {
    LEVERS[workKey].taken = false;
    SCRATCH_ASKED.erase(workKey);  // no retry of the optional buffer before capture
  }
  return buf;
}
#endif

inline bool probeOk(cudaError_t st) {
  if (st == cudaSuccess) return true;
  if (st != cudaErrorInvalidValue && st != cudaErrorInvalidDeviceFunction &&
      st != cudaErrorNoKernelImageForDevice && st != cudaErrorNotSupported) {
#ifndef LF_OPM_RHAD64_I4_STANDALONE
    CK(st);
#endif
  }
  (void)cudaGetLastError();
  return false;
}

inline bool ready() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
  static std::atomic<int> cached[64]{};
  const int v = cached[dev].load(std::memory_order_relaxed);
  if (v != 0) return v > 0;
#ifndef LF_OPM_RHAD64_I4_STANDALONE
  if (capturingNow()) return false;
#endif
  int maxOpt = 0;
  if (!probeOk(cudaDeviceGetAttribute(&maxOpt, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev)) ||
      maxOpt < (int)SMEM_BYTES) {
    cached[dev].store(-1, std::memory_order_relaxed);
    return false;
  }
  cudaFuncAttributes attr{}, qAttr{};
  if (!probeOk(cudaFuncGetAttributes(&attr, opmI4_128x128_3st_128K)) ||
      !probeOk(cudaFuncGetAttributes(&qAttr, quantOpmI4_128K))) {
    cached[dev].store(-1, std::memory_order_relaxed);
    return false;
  }
  const int eff = (attr.ptxVersion > 0) ? attr.ptxVersion : attr.binaryVersion;
  const int qEff = (qAttr.ptxVersion > 0) ? qAttr.ptxVersion : qAttr.binaryVersion;
  if (eff < 80 || eff >= 89 || attr.numRegs < 32 || qEff < 80 || qEff >= 89 || qAttr.numRegs <= 4) {
    cached[dev].store(-1, std::memory_order_relaxed);
    return false;
  }
  if (!probeOk(cudaFuncSetAttribute(opmI4_128x128_3st_128K, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    (int)SMEM_BYTES))) {
    cached[dev].store(-1, std::memory_order_relaxed);
    return false;
  }
  cached[dev].store(1, std::memory_order_relaxed);
  return true;
}

inline void run(cudaStream_t stream, int M, int N, int K, float down,
                const half* R, int ldR, const half* L, int ldL,
                half* P, int ldP, unsigned char* ws, bool quantR = true, unsigned* ovf = nullptr) {
  const int Mp = (M + 127) & ~127;
  const int Np = (N + 127) & ~127;
  const int Kp = (K + 127) & ~127;
  const int nk = Kp >> 7;
  size_t off = 0;
  // Place R (A4, sA) first so its offsets are 100% invariant across tail chunks bi < Bi!
  uint32_t* dA4 = reinterpret_cast<uint32_t*>(ws + off); off += align256(((size_t)Mp * (size_t)Kp) >> 1);
  float*    dSA = reinterpret_cast<float*>(ws + off);    off += align256((size_t)nk * (size_t)Mp * sizeof(float));
  uint32_t* dB4 = reinterpret_cast<uint32_t*>(ws + off); off += align256(((size_t)Np * (size_t)Kp) >> 1);
  float*    dSB = reinterpret_cast<float*>(ws + off);
  if (quantR) {
    quantOpmI4_128K<<<dim3((unsigned)(Mp / 32), (unsigned)nk), 256, 0, stream>>>(R, dA4, dSA, ovf, M, K, ldR, Mp, Kp);
  }
  quantOpmI4_128K<<<dim3((unsigned)(Np / 32), (unsigned)nk), 256, 0, stream>>>(L, dB4, dSB, ovf, N, K, ldL, Np, Kp);
  opmI4_128x128_3st_128K<<<(unsigned)((Mp / 128) * (Np / 128)), 256, SMEM_BYTES, stream>>>(
      dA4, dB4, dSA, dSB, P, ovf, M, N, ldP, Mp, Np, Kp, down);
}

#else

inline bool eligible(int, int, int, int) { return false; }
inline bool ready() { return false; }
inline size_t scratchBytes(int, int, int) { return 0; }

#endif  // LF_OPM_RHAD64_I4 || LF_OPM_RHAD64_I4_STANDALONE

}  // namespace opm_rhad64_i4
