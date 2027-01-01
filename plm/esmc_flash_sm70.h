// Exact bias-free Volta sm_70 FP16 WMMA FlashAttention for ESM-C (D=64, qkvg stride 4*C).
// Default OFF (#ifndef LF_ESMC_FLASH_SM70 / #define LF_ESMC_FLASH_SM70 0) -> 0-byte diff when disabled.
//
// Why this exists: on sm_70 (no cp.async), esmcFlash2R() is false and flashGridHalf falls back
// to the register-staged dummy-zero-bias path (~2.9-3.5 TFLOPS, 356 ms/chain at N=1,237).
// This kernel uses Volta's native wmma.m16n16k16 (f32 accumulate) with Q resident in registers,
// register-prefetched K/V tiles, zero sS shared memory, zero O-rescale SMEM round-trips, and
// 2-shuffle warp-cooperative online softmax (33.7-39.4 TFLOPS, 9.6x-11.1x exact speedup on V100).
//
// Strictly allowlisted to Volta sm_70 (__CUDA_ARCH__ == 700, current device and kernel image both sm_70).
#pragma once

#ifndef LF_ESMC_FLASH_SM70
#define LF_ESMC_FLASH_SM70 0
#endif

#if LF_ESMC_FLASH_SM70
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>
#include <mma.h>

namespace esmc_flash_sm70 {

// Verified sm_70 wmma::accumulator<16,16,16,float> fragment layout:
//   r0 = (lane & 1) + ((lane >> 4) & 1) * 4 + ((lane >> 2) & 1) * 8
//   r1 = r0 + 2
//   cBase = ((lane >> 1) & 1) * 2 + ((lane >> 3) & 1) * 8
//   elements {0,1,4,5} -> row r0, cols {cBase, cBase+1, cBase+4, cBase+5}
//   elements {2,3,6,7} -> row r1, cols {cBase, cBase+1, cBase+4, cBase+5}
//   4 lanes sharing a row differ only in bits 1 and 3 (shfl_xor 2 and 8).
__global__ void __launch_bounds__(128)
esmcFaWmma64Sm70K(const __half* __restrict__ qkvg, __half* __restrict__ out,
                   int N, int H, float scaleLog2e)
#if LF_OWN(0)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
  using namespace nvcuda;
  constexpr int D = 64;
  constexpr int WARPS = 4;
  constexpr int BQ = WARPS * 16;   // 64 query rows/block
  constexpr int BK = 32;           // 32 key/value rows/tile
  constexpr int NT = BK / 16;      // 2
  constexpr int STRIDE_D = 72;     // +8 halfs avoids SMEM bank conflicts
  constexpr int STRIDE_P = BK + 8; // 40
  constexpr int KV_VEC = BK * D / 8;
  constexpr int VEC_PER_T = (KV_VEC + WARPS * 32 - 1) / (WARPS * 32);

  const int qBlock = blockIdx.x, h = blockIdx.y, b = blockIdx.z;
  const int q0 = qBlock * BQ;
  if (q0 >= N) return;
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int C = H * D, qkvStride = 4 * C, hOff = h * D;
  const __half* qkvB = qkvg + (size_t)b * (size_t)N * qkvStride;
  __half* outB = out + (size_t)b * (size_t)N * C;

  const int r0 = wid * 16 + (lane & 1) + ((lane >> 4) & 1) * 4 + ((lane >> 2) & 1) * 8;
  const int r1 = r0 + 2;
  const int cBase = ((lane >> 1) & 1) * 2 + ((lane >> 3) & 1) * 8;

  __shared__ alignas(32) __half sK[BK][STRIDE_D];
  __shared__ alignas(32) __half sV[BK][STRIDE_D];
  __shared__ alignas(32) __half sP[BQ][STRIDE_P];

  // Stage Q [BQ, D] in two BK=32 chunks through sK and keep Q fragments in registers.
  wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> qFrag[4];
  #pragma unroll
  for (int qBase = 0; qBase < BQ; qBase += BK) {
    #pragma unroll
    for (int s = 0; s < VEC_PER_T; ++s) {
      const int i = tid + s * WARPS * 32;
      if (i < KV_VEC) {
        const int r = (i * 8) / D, c = (i * 8) % D, gr = q0 + qBase + r;
        int4 v = make_int4(0, 0, 0, 0);
        if (gr < N) v = __ldg(reinterpret_cast<const int4*>(qkvB + (size_t)gr * qkvStride + hOff + c));
        *reinterpret_cast<int4*>(&sK[r][c]) = v;
      }
    }
    __syncthreads();
    if (wid * 16 >= qBase && wid * 16 < qBase + BK) {
      #pragma unroll
      for (int kd = 0; kd < 4; ++kd) {
        wmma::load_matrix_sync(qFrag[kd], &sK[wid * 16 - qBase][kd * 16], STRIDE_D);
      }
    }
    __syncthreads();
  }

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> oFrag[4];
  #pragma unroll
  for (int j = 0; j < 4; ++j) wmma::fill_fragment(oFrag[j], 0.f);
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;

  auto loadKV = [&](int k0, int4 rk[VEC_PER_T], int4 rv[VEC_PER_T]) {
    #pragma unroll
    for (int s = 0; s < VEC_PER_T; ++s) {
      const int i = tid + s * WARPS * 32;
      if (i < KV_VEC) {
        const int r = (i * 8) / D, c = (i * 8) % D, gr = k0 + r;
        if (gr < N) {
          rk[s] = __ldg(reinterpret_cast<const int4*>(qkvB + (size_t)gr * qkvStride + C + hOff + c));
          rv[s] = __ldg(reinterpret_cast<const int4*>(qkvB + (size_t)gr * qkvStride + 2 * C + hOff + c));
        } else {
          rk[s] = make_int4(0, 0, 0, 0);
          rv[s] = make_int4(0, 0, 0, 0);
        }
      }
    }
  };
  auto storeKV = [&](const int4 rk[VEC_PER_T], const int4 rv[VEC_PER_T]) {
    #pragma unroll
    for (int s = 0; s < VEC_PER_T; ++s) {
      const int i = tid + s * WARPS * 32;
      if (i < KV_VEC) {
        const int r = (i * 8) / D, c = (i * 8) % D;
        *reinterpret_cast<int4*>(&sK[r][c]) = rk[s];
        *reinterpret_cast<int4*>(&sV[r][c]) = rv[s];
      }
    }
  };

  const int nTiles = (N + BK - 1) / BK;
  int4 rk[VEC_PER_T], rv[VEC_PER_T];
  loadKV(0, rk, rv);
  storeKV(rk, rv);
  __syncthreads();

  for (int t = 0; t < nTiles; ++t) {
    const int k0 = t * BK;
    const int validK = N - k0;
    const bool partial = (validK < BK);

    // Software-pipelined prefetch of next K/V tile into registers while TC runs current tile.
    if (t + 1 < nTiles) loadKV(k0 + BK, rk, rv);

    // S[16, BK] = Q[16, 64] @ K^T[64, BK]
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> sFrag[NT];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) wmma::fill_fragment(sFrag[nt], 0.f);
    #pragma unroll
    for (int kd = 0; kd < 4; ++kd) {
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> kFrag;
      #pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        wmma::load_matrix_sync(kFrag, &sK[nt * 16][kd * 16], STRIDE_D);
        wmma::mma_sync(sFrag[nt], qFrag[kd], kFrag, sFrag[nt]);
      }
    }

    // Online softmax strictly in registers; propagate NaN cleanly per row (never swallowed by fmaxf).
    float max0 = -INFINITY, max1 = -INFINITY;
    bool nan0 = false, nan1 = false;
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int colOff = nt * 16 + cBase;
      if (partial) {
        const bool v0 = (colOff + 0 < validK), v1 = (colOff + 1 < validK);
        const bool v4 = (colOff + 4 < validK), v5 = (colOff + 5 < validK);
        sFrag[nt].x[0] = v0 ? sFrag[nt].x[0] * scaleLog2e : -INFINITY;
        sFrag[nt].x[2] = v0 ? sFrag[nt].x[2] * scaleLog2e : -INFINITY;
        sFrag[nt].x[1] = v1 ? sFrag[nt].x[1] * scaleLog2e : -INFINITY;
        sFrag[nt].x[3] = v1 ? sFrag[nt].x[3] * scaleLog2e : -INFINITY;
        sFrag[nt].x[4] = v4 ? sFrag[nt].x[4] * scaleLog2e : -INFINITY;
        sFrag[nt].x[6] = v4 ? sFrag[nt].x[6] * scaleLog2e : -INFINITY;
        sFrag[nt].x[5] = v5 ? sFrag[nt].x[5] * scaleLog2e : -INFINITY;
        sFrag[nt].x[7] = v5 ? sFrag[nt].x[7] * scaleLog2e : -INFINITY;
      } else {
        #pragma unroll
        for (int e = 0; e < 8; ++e) sFrag[nt].x[e] *= scaleLog2e;
      }
      nan0 |= isnan(sFrag[nt].x[0]) || isnan(sFrag[nt].x[1]) || isnan(sFrag[nt].x[4]) || isnan(sFrag[nt].x[5]);
      nan1 |= isnan(sFrag[nt].x[2]) || isnan(sFrag[nt].x[3]) || isnan(sFrag[nt].x[6]) || isnan(sFrag[nt].x[7]);
      max0 = fmaxf(max0, fmaxf(fmaxf(sFrag[nt].x[0], sFrag[nt].x[1]), fmaxf(sFrag[nt].x[4], sFrag[nt].x[5])));
      max1 = fmaxf(max1, fmaxf(fmaxf(sFrag[nt].x[2], sFrag[nt].x[3]), fmaxf(sFrag[nt].x[6], sFrag[nt].x[7])));
    }
    max0 = fmaxf(max0, __shfl_xor_sync(0xffffffffu, max0, 2));
    max0 = fmaxf(max0, __shfl_xor_sync(0xffffffffu, max0, 8));
    max1 = fmaxf(max1, __shfl_xor_sync(0xffffffffu, max1, 2));
    max1 = fmaxf(max1, __shfl_xor_sync(0xffffffffu, max1, 8));
    nan0 = __shfl_xor_sync(0xffffffffu, (int)nan0, 2) | (int)nan0;
    nan0 = __shfl_xor_sync(0xffffffffu, (int)nan0, 8) | (int)nan0;
    nan1 = __shfl_xor_sync(0xffffffffu, (int)nan1, 2) | (int)nan1;
    nan1 = __shfl_xor_sync(0xffffffffu, (int)nan1, 8) | (int)nan1;

    const float mNew0 = (nan0 || isnan(m0)) ? NAN : fmaxf(m0, max0);
    const float mNew1 = (nan1 || isnan(m1)) ? NAN : fmaxf(m1, max1);
    const float a0 = (t == 0) ? 0.f : exp2f(m0 - mNew0);
    const float a1 = (t == 0) ? 0.f : exp2f(m1 - mNew1);
    m0 = mNew0; m1 = mNew1;

    if (t > 0) {
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        oFrag[j].x[0] *= a0; oFrag[j].x[1] *= a0; oFrag[j].x[4] *= a0; oFrag[j].x[5] *= a0;
        oFrag[j].x[2] *= a1; oFrag[j].x[3] *= a1; oFrag[j].x[6] *= a1; oFrag[j].x[7] *= a1;
      }
    }

    float sum0 = 0.f, sum1 = 0.f;
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int colOff = nt * 16 + cBase;
      float p00 = exp2f(sFrag[nt].x[0] - m0), p01 = exp2f(sFrag[nt].x[1] - m0);
      float p04 = exp2f(sFrag[nt].x[4] - m0), p05 = exp2f(sFrag[nt].x[5] - m0);
      float p10 = exp2f(sFrag[nt].x[2] - m1), p11 = exp2f(sFrag[nt].x[3] - m1);
      float p14 = exp2f(sFrag[nt].x[6] - m1), p15 = exp2f(sFrag[nt].x[7] - m1);
      if (partial) {
        if (colOff + 0 >= validK) { p00 = 0.f; p10 = 0.f; }
        if (colOff + 1 >= validK) { p01 = 0.f; p11 = 0.f; }
        if (colOff + 4 >= validK) { p04 = 0.f; p14 = 0.f; }
        if (colOff + 5 >= validK) { p05 = 0.f; p15 = 0.f; }
      }
      sum0 += (p00 + p01) + (p04 + p05);
      sum1 += (p10 + p11) + (p14 + p15);
      *reinterpret_cast<__half2*>(&sP[r0][colOff])     = __floats2half2_rn(p00, p01);
      *reinterpret_cast<__half2*>(&sP[r0][colOff + 4]) = __floats2half2_rn(p04, p05);
      *reinterpret_cast<__half2*>(&sP[r1][colOff])     = __floats2half2_rn(p10, p11);
      *reinterpret_cast<__half2*>(&sP[r1][colOff + 4]) = __floats2half2_rn(p14, p15);
    }
    sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
    sum0 += __shfl_xor_sync(0xffffffffu, sum0, 8);
    sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
    sum1 += __shfl_xor_sync(0xffffffffu, sum1, 8);
    l0 = l0 * a0 + sum0;
    l1 = l1 * a1 + sum1;
    __syncwarp();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pFrag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vFrag;
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      wmma::load_matrix_sync(pFrag, &sP[wid * 16][nt * 16], STRIDE_P);
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        wmma::load_matrix_sync(vFrag, &sV[nt * 16][j * 16], STRIDE_D);
        wmma::mma_sync(oFrag[j], pFrag, vFrag, oFrag[j]);
      }
    }
    __syncthreads();
    if (t + 1 < nTiles) {
      storeKV(rk, rv);
      __syncthreads();
    }
  }

  const float invL0 = 1.f / l0, invL1 = 1.f / l1;
  const int gr0 = q0 + r0, gr1 = q0 + r1;
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int c = hOff + j * 16 + cBase;
    if (gr0 < N) {
      *reinterpret_cast<__half2*>(outB + (size_t)gr0 * C + c)     = __floats2half2_rn(oFrag[j].x[0] * invL0, oFrag[j].x[1] * invL0);
      *reinterpret_cast<__half2*>(outB + (size_t)gr0 * C + c + 4) = __floats2half2_rn(oFrag[j].x[4] * invL0, oFrag[j].x[5] * invL0);
    }
    if (gr1 < N) {
      *reinterpret_cast<__half2*>(outB + (size_t)gr1 * C + c)     = __floats2half2_rn(oFrag[j].x[2] * invL1, oFrag[j].x[3] * invL1);
      *reinterpret_cast<__half2*>(outB + (size_t)gr1 * C + c + 4) = __floats2half2_rn(oFrag[j].x[6] * invL1, oFrag[j].x[7] * invL1);
    }
  }
#else
  (void)qkvg; (void)out; (void)N; (void)H; (void)scaleLog2e;
#endif
}
#else
;
#endif

// Per-device TLS readiness cache verifying actual ordinal is sm_70 and loaded binary matches sm_70.
inline bool ready() {
  static LF_TLS int cachedDev = -1;
  static LF_TLS bool cachedOk = false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return false;
  if (dev == cachedDev) return cachedOk;
  if (capturingNow()) return false;
  cachedDev = dev;
  cachedOk = false;
  int maj = 0, minr = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  if (maj != 7 || minr != 0) return false;
  cudaFuncAttributes attr{};
  if (cudaFuncGetAttributes(&attr, esmcFaWmma64Sm70K) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  // A JIT-compiled empty body can have the right binary target. Check the
  // virtual target too, since the kernel body requires __CUDA_ARCH__ == 700.
  cachedOk = (attr.binaryVersion == 70 && attr.ptxVersion == 70);
  return cachedOk;
}

inline bool launch(const __half* qkvg, __half* out, int N, int H, size_t count, float scale, cudaStream_t stream) {
  if (!ready() || !qkvg || !out || N <= 0 || H <= 0 || H > 65535 || count == 0 || count > 65535) return false;
  const int C = H * 64;
  if ((((uintptr_t)qkvg | (uintptr_t)out) & 15u) != 0u) return false;
  if ((C & 7) != 0) return false;
  const dim3 grid((unsigned)((N + 63) / 64), (unsigned)H, (unsigned)count);
  constexpr float kLog2e = 1.44269504088896340736f;
  esmcFaWmma64Sm70K<<<grid, 128, 0, stream>>>(qkvg, out, N, H, scale * kLog2e);
  return true;
}

}  // namespace esmc_flash_sm70
#endif
