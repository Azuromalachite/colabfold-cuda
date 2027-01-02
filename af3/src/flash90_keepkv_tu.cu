// Separate translation unit for Hopper resident-KV (keepKV) PV_HACC + Schraudolph triangle attention kernels.
// Keeps 2 rows' K+V resident in SMEM across all 2Q-tile rounds (1x HBM3 K+V traffic, 2x shared Bias L2 traffic),
// overlapping K+V TMA loads tile-by-tile during round 0 and releasing Bias stages immediately after ldmatrix.
#include <cuda_fp16.h>
#include <cstdint>
static __device__ __forceinline__ __half2 asH2(uint32_t u) { return *reinterpret_cast<const __half2*>(&u); }
static __device__ __forceinline__ uint32_t asU32(__half2 h) { return *reinterpret_cast<const uint32_t*>(&h); }
static __device__ __forceinline__ uint32_t pack2(float a, float b) {
  uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(b), "f"(a)); return r;
}
static __device__ __forceinline__ uint32_t ex2h2(uint32_t x) {
  uint32_t r; asm("ex2.approx.f16x2 %0, %1;\n" : "=r"(r) : "r"(x)); return r;
}
#include "flash90_kern.cuh"
#include "flash90_long.h"
#include "q16bytes.h"
#ifndef LF_HOPPER_NO_SERIAL_WAITS
#define LF_HOPPER_NO_SERIAL_WAITS 1
#endif
#ifndef LF_FL16C_LEAN
#define LF_FL16C_LEAN 0   // (C412 port: lean E4M3 write-out in flash90K_q6Fold p.out8 path, 0-ULP byte-identical & identical pvOvf verdict; 0 = off, 1 = on)
#endif
#if LF_FL16C_LEAN != 0 && LF_FL16C_LEAN != 1
#error "LF_FL16C_LEAN must be 0 or 1"
#endif
#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace fl90 {

#if LF_FL90
FL90_DEVI void mmaOL_HK(uint32_t (&l)[2], uint32_t (&d)[8], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f16.f16.f16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9}, {%10,%11,%12,%13}, %14, 1, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
                 "+r"(l[0]), "+r"(l[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI void barInitU(uint32_t addr, uint32_t c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(addr), "r"(c) : "memory"); }
FL90_DEVI void barArriveU(uint32_t addr) { asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(addr) : "memory"); }
FL90_DEVI void barExpectU(uint32_t addr, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" :: "r"(addr), "r"(bytes) : "memory");
}
FL90_DEVI void barWaitU(uint32_t addr, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok)
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(addr), "r"(phase) : "memory");
}
FL90_DEVI void tma3U(uint32_t dst, const CUtensorMap* m, uint32_t barAddr, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(barAddr), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
FL90_DEVI void tma4U(uint32_t dst, const CUtensorMap* m, uint32_t barAddr, int c0, int c1, int c2, int c3) {
  asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes "
               "[%0], [%1, {%3, %4, %5, %6}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(barAddr), "r"(c0), "r"(c1), "r"(c2), "r"(c3) : "memory");
}
FL90_DEVI void tma4(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2, int c3) {
  tma4U(dst, m, su(bar), c0, c1, c2, c3);
}
#endif

FL90_DEVI uint32_t expCarry2K(uint32_t h2) { return (h2 & 0x7c007c00u) + 0x04000400u; }

template <class K>
static void setSmemOnceKV(K kernel, bool& ready, size_t bytes) {
  if (!ready) {
    cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes);
    if (e != cudaSuccess) { fprintf(stderr, "flash90_keepkv: cudaFuncSetAttribute(%zu) failed: %s\n", bytes, cudaGetErrorString(e)); exit(1); }
    ready = true;
  }
}

template <class K, class... Args>
static void launchPdlKV(K kernel, dim3 grid, dim3 block, size_t smem, cudaStream_t stream, bool usePdl, Args... args) {
  if (usePdl) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid; cfg.blockDim = block; cfg.dynamicSmemBytes = smem; cfg.stream = stream;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at; cfg.numAttrs = 1;
    cudaError_t e = cudaLaunchKernelEx(&cfg, kernel, args...);
    if (e != cudaSuccess) { fprintf(stderr, "flash90_keepkv: cudaLaunchKernelEx failed: %s\n", cudaGetErrorString(e)); exit(1); }
  } else {
    kernel<<<grid, block, smem, stream>>>(args...);
  }
}

// 2 rows x 2 query tiles per round (4 warpgroups), K+V resident in SMEM across all Q rounds (n <= 448).
// Single 32-bit barBase eliminates 64-bit pointer register pressure (0 spills, 0 C751x).
template <bool E8, int LAST, bool APPROX>
__global__ void __launch_bounds__(640, 1) keepKVHaccK(const __grid_constant__ Params p) {
#if LF_FL90
  constexpr int NQ = 2, NST = 4, D = 32;
  constexpr int K_B = E8 ? 2048 : 4096;
  constexpr int V_B = 4096;
  constexpr int KV_B = K_B + V_B;
  constexpr int Q_B = E8 ? 2048 : 4096;

  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  const int wr = wg & 1, wq = wg >> 1;
  const int n = p.n, heads = p.heads, Wd = heads * D, tiles = (n + BK - 1) / BK;
  const int qt1 = (n + BQ - 1) / BQ, qRounds = (qt1 + 1) >> 1;
  const int rowGroups = (p.rows + 1) >> 1;
  const int totalItems = rowGroups * heads;

  const uint32_t kvRowBytes = (uint32_t)tiles * (uint32_t)KV_B;
  const uint32_t oBias = 2u * kvRowBytes;
  const uint32_t oOnes = oBias + (uint32_t)(NST * NQ * BIAS_B);
  const uint32_t oQ    = oOnes + 2048u;
  const uint32_t oBars = oQ + (uint32_t)(4 * Q_B);

  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t smBase = su(smem);
  const uint32_t barBase = __shfl_sync(~0u, smBase + oBars, 0);
  constexpr uint32_t B_EMP = (uint32_t)(NST * 8);
  constexpr uint32_t B_QF  = (uint32_t)(2 * NST * 8);
  constexpr uint32_t B_QE  = (uint32_t)((2 * NST + 1) * 8);
  constexpr uint32_t B_KVE = (uint32_t)((2 * NST + 2) * 8);

  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInitU(barBase + (uint32_t)s * 8u, 1); barInitU(barBase + B_EMP + (uint32_t)s * 8u, 16); }
    barInitU(barBase + B_QF, 1); barInitU(barBase + B_QE, 16); barInitU(barBase + B_KVE, 16);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (tid < 512) {
    const uint32_t k = ((__float_as_uint(p.outSc) >> 23) - 127u) & 0x1fu;
    reinterpret_cast<uint32_t*>(smem + oOnes)[tid] = (0x3c00u - (k << 10)) * 0x00010001u;
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();

  if (wg == 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    if ((tid & 127) == 0) {
      uint32_t u = 0, qk = 0;
      for (int item = (int)blockIdx.x, k = 0; item < totalItems; item += (int)gridDim.x, ++k) {
        const int rg = item / heads, h = item - rg * heads;
        const int row0 = rg * 2;
        for (int qr = 0; qr < qRounds; ++qr, ++qk) {
          const int qBase = qr * 2;
          const int nAct = min(2, qt1 - qBase);
          if (qk > 0) barWaitU(barBase + B_QE, (uint32_t)((qk - 1u) & 1u));
          barExpectU(barBase + B_QF, (uint32_t)(nAct * 2 * Q_B));
          for (int w = 0; w < nAct; ++w) {
            for (int r = 0; r < 2; ++r) {
              const int rr = min(row0 + r, p.rows - 1);
              if constexpr (E8) {
                tma3U(smBase + oQ + (uint32_t)(w * 2 + r) * Q_B, &p.mq8, barBase + B_QF, h * D, (qBase + w) * BQ, rr);
              } else {
                tma3U(smBase + oQ + (uint32_t)(w * 2 + r) * Q_B, &p.mq, barBase + B_QF, h * D, (qBase + w) * BQ, rr);
              }
            }
          }
          if (qr == 0 && k > 0) barWaitU(barBase + B_KVE, (uint32_t)((k - 1) & 1));
          const uint32_t kvAdd = (qr == 0) ? (uint32_t)(2 * KV_B) : 0u;
#pragma unroll 1
          for (int t = 0; t < tiles; ++t, ++u) {
            const int s = (int)(u & 3u);
            if (u >= 4u) barWaitU(barBase + B_EMP + (uint32_t)s * 8u, ((u >> 2) - 1u) & 1u);
            const uint32_t bf = barBase + (uint32_t)s * 8u;
            barExpectU(bf, (uint32_t)(nAct * BIAS_B) + kvAdd);
            const uint32_t st = smBase + oBias + (uint32_t)s * (uint32_t)(2 * BIAS_B);
            for (int w = 0; w < nAct; ++w) {
              tma3U(st + (uint32_t)w * BIAS_B, &p.mb, bf, t * BK, (qBase + w) * BQ, h);
            }
            if (qr == 0) {
              for (int r = 0; r < 2; ++r) {
                const int rr = min(row0 + r, p.rows - 1);
                const uint32_t dst = smBase + (uint32_t)r * kvRowBytes + (uint32_t)t * KV_B;
                if constexpr (E8) {
                  tma3U(dst, &p.mk8, bf, 2 * Wd + h * D, t * BK, rr);
                  tma3U(dst + K_B, &p.mq, bf, 2 * Wd + h * D, t * BK, rr);
                } else {
                  tma4U(dst, &p.mk8, bf, h * D, t * BK, 1, rr);
                }
              }
            }
          }
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 15), bkb = lane >> 4;
  const uint32_t bRowOff = smBase + oBias + (uint32_t)wq * BIAS_B + (uint32_t)brow * 128u;
  const uint32_t qAddrBase = __shfl_sync(~0u, smBase + oQ + (uint32_t)wg * Q_B, 0);
  const uint32_t k0Addr = __shfl_sync(~0u, smBase + (uint32_t)wr * kvRowBytes, 0);
  const uint32_t v0Addr = k0Addr + K_B;
  const uint32_t kd0Lo = E8 ? (uint32_t)desc32(k0Addr) : (uint32_t)desc64(k0Addr);
  const uint32_t startBaseV = __shfl_sync(~0u, (v0Addr >> 4) + ((smBase + oOnes - v0Addr) << 12), 0);
  const uint32_t startStepV = ((uint32_t)KV_B >> 4) - ((uint32_t)KV_B << 12);
  constexpr uint64_t KD_HI = E8 ? (((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62))
                                : (((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62));

  uint32_t u = 0, qk = 0;
  for (int item = (int)blockIdx.x; item < totalItems; item += (int)gridDim.x) {
    const int rg = item / heads, h = item - rg * heads;
    const int row = rg * 2 + wr;
    const bool liveRow = (row < p.rows);

    for (int qr = 0; qr < qRounds; ++qr, ++qk) {
      const int qt = qr * 2 + wq;
      const int q0 = qt * BQ;
      const bool activeQ = (qt < qt1);

      barWaitU(barBase + B_QF, (uint32_t)(qk & 1u));
      uint32_t qa[E8 ? 1 : 2][4];
      if (activeQ) {
        const int rr = warp * 16 + (lane & 15);
        if constexpr (E8) {
          const int sw = (rr >> 2) & 1;
          ldsm4x(qa[0], qAddrBase + (uint32_t)(rr * 32 + 16 * ((lane >> 4) ^ sw)));
        } else {
          const int sw = (rr >> 1) & 3;
#pragma unroll
          for (int ks = 0; ks < 2; ++ks) {
            uint32_t v[4];
            ldsm4x(v, qAddrBase + (uint32_t)(rr * 64 + 16 * ((ks * 2 + (lane >> 4)) ^ sw)));
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              float2 f = __half22float2(asH2(v[j]));
              if (p.qBias) {
                const int e = ks * 16 + tig * 2 + (j >= 2 ? 8 : 0);
                f.x += p.qBias[h * D + e]; f.y += p.qBias[h * D + e + 1];
              }
              qa[ks][j] = pack2(f.x * qs, f.y * qs);
            }
          }
        }
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      __syncwarp();
      if (lane == 0) barArriveU(barBase + B_QE);

      if (!activeQ) {
        for (int t = 0; t < tiles; ++t, ++u) {
          const int s = (int)(u & 3u);
          barWaitU(barBase + (uint32_t)s * 8u, (uint32_t)((u >> 2) & 1u));
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncwarp();
        if (lane == 0) barArriveU(barBase + B_EMP + (uint32_t)s * 8u);
        }
        continue;
      }

      uint32_t o[8] = {}, l[2] = {};
      __half2 peaks = __float2half2_rn(-65504.f), threshold = __float2half2_rn(-65504.f);
      uint32_t bFold = 0u, ovfBad = 0u;

      auto loadQK = [&](int t, int s, uint32_t ph, uint32_t (&S)[16], auto nTag, auto lastTag) __attribute__((always_inline)) {
        constexpr int N = decltype(nTag)::value;
        constexpr bool IS_LAST = decltype(lastTag)::value;
        barWaitU(barBase + (uint32_t)s * 8u, ph);
        const uint32_t bStg = bRowOff + (uint32_t)s * (uint32_t)(2 * BIAS_B);
        uint32_t r4[4];
        ldsm4x(r4, bStg + (((uint32_t)(0 + bkb) ^ ((uint32_t)brow & 7u)) << 4)); S[0] = r4[0]; S[1] = r4[1]; S[2] = r4[2]; S[3] = r4[3];
        if constexpr (N >= 32) { ldsm4x(r4, bStg + (((uint32_t)(2 + bkb) ^ ((uint32_t)brow & 7u)) << 4)); S[4] = r4[0]; S[5] = r4[1]; S[6] = r4[2]; S[7] = r4[3]; }
        if constexpr (N >= 48) { ldsm4x(r4, bStg + (((uint32_t)(4 + bkb) ^ ((uint32_t)brow & 7u)) << 4)); S[8] = r4[0]; S[9] = r4[1]; S[10] = r4[2]; S[11] = r4[3]; }
        if constexpr (N >= 64) { ldsm4x(r4, bStg + (((uint32_t)(6 + bkb) ^ ((uint32_t)brow & 7u)) << 4)); S[12] = r4[0]; S[13] = r4[1]; S[14] = r4[2]; S[15] = r4[3]; }
        if constexpr (IS_LAST) {
          const int baseJ = t * BK + 2 * tig;
#pragma unroll
          for (int nb = N / 8 - 2; nb < N / 8; ++nb) {
            const int j = baseJ + nb * 8;
            if (j + 1 >= n) {
              if (j >= n) { S[2 * nb] = 0xfc00fc00u; S[2 * nb + 1] = 0xfc00fc00u; }
              else { S[2 * nb] = (S[2 * nb] & 0xffffu) | 0xfc000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
            }
          }
        }
        fenceR(S); wgFence();
        const uint32_t kdLo = kd0Lo + (uint32_t)t * (KV_B >> 4);
        const uint64_t kd0 = KD_HI | (uint64_t)kdLo;
        if constexpr (E8) {
          if constexpr (N == 16) mmaS8Tail(reinterpret_cast<uint32_t (&)[4]>(S), qa[0], kd0);
          else if constexpr (N == 32) mmaS8Half(reinterpret_cast<uint32_t (&)[8]>(S), qa[0], kd0);
          else if constexpr (N == 48) mmaS8_48(reinterpret_cast<uint32_t (&)[12]>(S), qa[0], kd0);
          else mmaS8(S, qa[0], kd0);
        } else {
          const uint64_t kd1 = KD_HI | (uint64_t)(kdLo + 2u);
          if constexpr (N == 16) { mmaSTail(reinterpret_cast<uint32_t (&)[4]>(S), qa[0], kd0); mmaSTail(reinterpret_cast<uint32_t (&)[4]>(S), qa[1], kd1); }
          else if constexpr (N == 32) { mmaSHalf(reinterpret_cast<uint32_t (&)[8]>(S), qa[0], kd0); mmaSHalf(reinterpret_cast<uint32_t (&)[8]>(S), qa[1], kd1); }
          else if constexpr (N == 48) { mmaS48(reinterpret_cast<uint32_t (&)[12]>(S), qa[0], kd0); mmaS48(reinterpret_cast<uint32_t (&)[12]>(S), qa[1], kd1); }
          else { mmaS(S, qa[0], kd0); mmaS(S, qa[1], kd1); }
        }
        wgCommit();
      };

      auto softmaxPV = [&](int t, uint32_t (&S)[16], auto nTag, auto firstTag) __attribute__((always_inline)) {
        constexpr int N = decltype(nTag)::value;
        constexpr bool IS_FIRST = decltype(firstTag)::value;
        __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
        for (int nb = 1; nb < N / 8; ++nb) {
          if constexpr (APPROX) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
          else                  { x0 = __hmax2(x0, asH2(S[2 * nb]));     x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
        }
        if constexpr (APPROX) {
          if (IS_FIRST || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
            __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
            both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
            both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
            if constexpr (!IS_FIRST) both = __hmax2_nan(both, peaks);
            const float2 nf = __half22float2(both);
            const bool emptyX = (nf.x == -INFINITY), emptyY = (nf.y == -INFINITY);
            const bool badX = !emptyX && !(nf.x >= -1024.f && nf.x <= 1024.f);
            const bool badY = !emptyY && !(nf.y >= -1024.f && nf.y <= 1024.f);
            if (badX) ovfBad |= 0x00008000u;
            if (badY) ovfBad |= 0x80000000u;
            const uint32_t rawB = foldB192s(asU32(both));
            const uint32_t newB = ((emptyX || badX) ? 0u : (rawB & 0xffffu))
                                | ((emptyY || badY) ? 0u : (rawB & 0xffff0000u));
            if constexpr (!IS_FIRST) {
              const float2 of = __half22float2(peaks);
              const float2 ob = __half22float2(asH2(bFold));
              const float2 nb = __half22float2(asH2(newB));
              const float scX = (of.x == -INFINITY || emptyX || badX) ? 0.f : exp2f((nb.x - ob.x) * 524288.f);
              const float scY = (of.y == -INFINITY || emptyY || badY) ? 0.f : exp2f((nb.y - ob.y) * 524288.f);
              const __half2 c0h = __float2half2_rn(scX), c1h = __float2half2_rn(scY);
#pragma unroll
              for (int et = 0; et < 4; ++et) {
                o[2 * et]     = asU32(__hmul2(asH2(o[2 * et]), c0h));
                o[2 * et + 1] = asU32(__hmul2(asH2(o[2 * et + 1]), c1h));
              }
              l[0] = asU32(__hmul2(asH2(l[0]), c0h));
              l[1] = asU32(__hmul2(asH2(l[1]), c1h));
            }
            threshold = __halves2half2(emptyX ? __float2half_rn(-INFINITY) : __float2half_rd(nf.x + 7.0f),
                                       emptyY ? __float2half_rn(-INFINITY) : __float2half_rd(nf.y + 7.0f));
            peaks = both;
            bFold = newB;
          }
          const uint32_t b0 = asU32(__low2half2(asH2(bFold)));
          const uint32_t b1 = asU32(__high2half2(asH2(bFold)));
          const uint32_t start = startBaseV + (uint32_t)t * startStepV;
          fenceR(o); fenceR(l);
#pragma unroll
          for (int kk = 0; kk < N / 16; ++kk) {
            S[4 * kk + 0] = ex2h2Fold192s(S[4 * kk + 0], b0);
            S[4 * kk + 2] = ex2h2Fold192s(S[4 * kk + 2], b0);
            S[4 * kk + 1] = ex2h2Fold192s(S[4 * kk + 1], b1);
            S[4 * kk + 3] = ex2h2Fold192s(S[4 * kk + 3], b1);
            asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
          }
          wgFence();
#pragma unroll
          for (int kk = 0; kk < N / 16; ++kk) {
            const uint64_t vd = (2ull << 62) | (32ull << 32) | (start + (uint32_t)kk * (64u - (64u << 16)));
            mmaOL_HK(l, o, S + 4 * kk, vd);
          }
          wgCommit();
          return;
        }
        const uint32_t over = __hgt2_mask(x0, __low2half2(threshold)) | __hgt2_mask(x1, __high2half2(threshold));
        if (IS_FIRST || __any_sync(~0u, over)) {
          __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
          both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
          both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
          both = __hmax2(both, peaks);
          const float2 nf = __half22float2(both);
          if constexpr (!IS_FIRST) {
            const float2 of = __half22float2(peaks);
            const __half2 c0h = __float2half2_rn(exp2f(of.x - nf.x)), c1h = __float2half2_rn(exp2f(of.y - nf.y));
#pragma unroll
            for (int et = 0; et < 4; ++et) {
              o[2 * et]     = asU32(__hmul2(asH2(o[2 * et]), c0h));
              o[2 * et + 1] = asU32(__hmul2(asH2(o[2 * et + 1]), c1h));
            }
            l[0] = asU32(__hmul2(asH2(l[0]), c0h));
            l[1] = asU32(__hmul2(asH2(l[1]), c1h));
          }
          threshold = __halves2half2(__float2half_rd(nf.x + 8.5f), __float2half_rd(nf.y + 8.5f));
          peaks = both;
        }
        const __half2 p0 = __low2half2(peaks), p1 = __high2half2(peaks);
        const uint32_t start = startBaseV + (uint32_t)t * startStepV;
        fenceR(o); fenceR(l);
#pragma unroll
        for (int kk = 0; kk < N / 16; ++kk) {
          S[4 * kk + 0] = evalExpH2<0, 0, 0>(asU32(__hsub2(asH2(S[4 * kk + 0]), p0)));
          S[4 * kk + 2] = evalExpH2<0, 0, 2>(asU32(__hsub2(asH2(S[4 * kk + 2]), p0)));
          S[4 * kk + 1] = evalExpH2<0, 0, 1>(asU32(__hsub2(asH2(S[4 * kk + 1]), p1)));
          S[4 * kk + 3] = evalExpH2<0, 0, 3>(asU32(__hsub2(asH2(S[4 * kk + 3]), p1)));
          asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
          wgFence();
          const uint64_t vd = (2ull << 62) | (32ull << 32) | (start + (uint32_t)kk * (64u - (64u << 16)));
          mmaOL_HK(l, o, S + 4 * kk, vd);
        }
        wgCommit();
      };

      uint32_t S0[16], S1[16];
      loadQK(0, (int)(u & 3u), (uint32_t)((u >> 2) & 1u), S0, std::integral_constant<int, 64>{}, std::false_type{});
      wgWait0(); fenceR(S0); readsDone(); if (lane == 0) barArriveU(barBase + B_EMP + (u & 3u) * 8u); ++u;
      softmaxPV(0, S0, std::integral_constant<int, 64>{}, std::true_type{});
      loadQK(1, (int)(u & 3u), (uint32_t)((u >> 2) & 1u), S1, std::integral_constant<int, 64>{}, std::false_type{});
      wgWait0(); fenceR(S0); fenceR(S1); fenceR(o); fenceR(l); readsDone(); if (lane == 0) barArriveU(barBase + B_EMP + (u & 3u) * 8u); ++u;
      int t = 1;
#pragma unroll 1
      for (; t + 2 < tiles; t += 2) {
        softmaxPV(t, S1, std::integral_constant<int, 64>{}, std::false_type{});
        loadQK(t + 1, (int)(u & 3u), (uint32_t)((u >> 2) & 1u), S0, std::integral_constant<int, 64>{}, std::false_type{});
        wgWait0(); fenceR(S1); fenceR(S0); fenceR(o); fenceR(l); readsDone(); if (lane == 0) barArriveU(barBase + B_EMP + (u & 3u) * 8u); ++u;
        softmaxPV(t + 1, S0, std::integral_constant<int, 64>{}, std::false_type{});
        if (t + 2 == tiles - 1) loadQK(t + 2, (int)(u & 3u), (uint32_t)((u >> 2) & 1u), S1, std::integral_constant<int, LAST>{}, std::true_type{});
        else                    loadQK(t + 2, (int)(u & 3u), (uint32_t)((u >> 2) & 1u), S1, std::integral_constant<int, 64>{}, std::false_type{});
        wgWait0(); fenceR(S0); fenceR(S1); fenceR(o); fenceR(l); readsDone(); if (lane == 0) barArriveU(barBase + B_EMP + (u & 3u) * 8u); ++u;
      }
      if (t == tiles - 2) {
        softmaxPV(t, S1, std::integral_constant<int, 64>{}, std::false_type{});
        loadQK(t + 1, (int)(u & 3u), (uint32_t)((u >> 2) & 1u), S0, std::integral_constant<int, LAST>{}, std::true_type{});
        wgWait0(); fenceR(S1); fenceR(S0); fenceR(o); fenceR(l); readsDone(); if (lane == 0) barArriveU(barBase + B_EMP + (u & 3u) * 8u); ++u;
        softmaxPV(t + 1, S0, std::integral_constant<int, LAST>{}, std::false_type{});
        wgWait0(); fenceR(S0); fenceR(o); fenceR(l);
      } else {
        softmaxPV(t, S1, std::integral_constant<int, LAST>{}, std::false_type{});
        wgWait0(); fenceR(S1); fenceR(o); fenceR(l);
      }

      const float inv0 = 1.f / __low2float(asH2(l[0]));
      const float inv1 = 1.f / __low2float(asH2(l[1]));
      uint32_t bad = 0u;
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const float inv = side ? inv1 : inv0;
        const int i = q0 + warp * 16 + side * 8 + g;
        uint32_t r[4];
#pragma unroll
        for (int et = 0; et < 4; ++et) {
          const float2 fv = __half22float2(asH2(o[2 * et + side]));
          r[et] = pack2(fv.x * inv, fv.y * inv);
        }
        const uint32_t s01 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[0] : r[1], 1);
        const uint32_t s23 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[2] : r[3], 1);
        const uint32_t p0 = (tig & 1) ? s01 : r[0], p1 = (tig & 1) ? r[1] : s01;
        const uint32_t q0v = (tig & 1) ? s23 : r[2], q1v = (tig & 1) ? r[3] : s23;
        const uint32_t u0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p0 : q0v, 2);
        const uint32_t u1 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p1 : q1v, 2);
        if (liveRow && i < n) {
          const uint4 out4 = (tig & 2) ? make_uint4(u0, u1, q0v, q1v) : make_uint4(p0, p1, u0, u1);
          *reinterpret_cast<uint4*>(reinterpret_cast<half*>(p.out) + (size_t)row * p.outRowStride
                                    + (size_t)i * p.outPosStride + h * 32 + tig * 8) = out4;
          const uint32_t ss = h2MaxNanAbs(h2MaxNanAbs(h2MaxNanAbs(r[0], r[1]), h2MaxNanAbs(r[2], r[3])), l[side]);
          bad |= expCarry2K(ss);
          if constexpr (APPROX) {
            if (!isfinite(inv) || (ovfBad & (side ? 0x80000000u : 0x00008000u))) { bad |= 0x80008000u; }
          }
        }
      }
      if ((bad & 0x80008000u) && p.pvOvf) { atomicExch(p.pvOvf, 1u); }
    }
    if (lane == 0) barArriveU(barBase + B_KVE);
  }
#endif
}

// Wave-tail Q-round splitting variant of keepKVHaccK:
// splits the leftover tail items across SMs (e.g. L=400: 800 = 7*114 + 2 -> 32 -> 29 Q-rounds)
// while keeping DEPBAR=7 (0 C7511) on both 8b and 16b LAST=16. Bit-exact vs keepKVHaccK.
template <bool E8, int LAST, bool APPROX = false>
__global__ void __launch_bounds__(640, 1) keepKVHaccSplitK(const __grid_constant__ Params p, int splitTail) {
#if LF_FL90
  constexpr int NQ = 2, NST = 4, D = 32;
  constexpr int K_B = E8 ? 2048 : 4096;
  constexpr int V_B = 4096;
  constexpr int KV_B = K_B + V_B;
  constexpr int Q_B = E8 ? 2048 : 4096;

  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  const int wr = wg & 1, wq = wg >> 1;
  const int n = p.n, heads = p.heads, Wd = heads * D, tiles = (n + BK - 1) / BK;
  const int qt1 = (n + BQ - 1) / BQ, qRounds = (qt1 + 1) >> 1;
  const int rowGroups = (p.rows + 1) >> 1;
  const int totalItems = rowGroups * heads;
  const int grid = (int)gridDim.x, bid = (int)blockIdx.x;
  int nFull, nTasks;
  uint32_t tailPack = 0u;
  {
    const int fullItems = (totalItems / grid) * grid;
    const int remItems = totalItems - fullItems;
    const bool doSplit1 = (splitTail != 0) && (remItems > 0) && (remItems * qRounds <= grid);
    const bool doSplit2 = (splitTail != 0) && !doSplit1 && (remItems > 0) && (qRounds >= 2) && (remItems * 2 <= grid);
    nFull = (doSplit1 || doSplit2) ? (fullItems / grid) : ((totalItems - bid + grid - 1) / grid);
    const bool hasTail = doSplit1 ? (bid < remItems * qRounds) : (doSplit2 ? (bid < remItems * 2) : false);
    nTasks = nFull + (hasTail ? 1 : 0);
    if (hasTail) {
      int ti, tq0, tq1;
      if (doSplit1) { ti = fullItems + bid / qRounds; tq0 = bid % qRounds; tq1 = tq0 + 1; }
      else { ti = fullItems + (bid >> 1); const int half = qRounds >> 1; tq0 = (bid & 1) ? half : 0; tq1 = (bid & 1) ? qRounds : half; }
      tailPack = (uint32_t)ti | ((uint32_t)tq0 << 16) | ((uint32_t)tq1 << 24);
    }
  }
  auto taskBounds = [&](int k, int& item, int& qr0, int& qr1) __attribute__((always_inline)) {
    if (k < nFull) {
      item = bid + k * grid; qr0 = 0; qr1 = qRounds;
    } else {
      item = (int)(tailPack & 0xffffu);
      qr0  = (int)((tailPack >> 16) & 0xffu);
      qr1  = (int)((tailPack >> 24) & 0xffu);
    }
  };

  const uint32_t kvRowBytes = (uint32_t)tiles * (uint32_t)KV_B;
  const uint32_t oBias = 2u * kvRowBytes;
  const uint32_t oOnes = oBias + (uint32_t)(NST * NQ * BIAS_B);
  const uint32_t oQ    = oOnes + 2048u;
  const uint32_t oBars = oQ + (uint32_t)(4 * Q_B);

  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t smBase = su(smem);
  const uint32_t barBase = __shfl_sync(~0u, smBase + oBars, 0);
  constexpr uint32_t B_EMP = (uint32_t)(NST * 8);
  constexpr uint32_t B_QF  = (uint32_t)(2 * NST * 8);
  constexpr uint32_t B_QE  = (uint32_t)((2 * NST + 1) * 8);
  constexpr uint32_t B_KVE = (uint32_t)((2 * NST + 2) * 8);

  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInitU(barBase + (uint32_t)s * 8u, 1); barInitU(barBase + B_EMP + (uint32_t)s * 8u, 16); }
    barInitU(barBase + B_QF, 1); barInitU(barBase + B_QE, 16); barInitU(barBase + B_KVE, 16);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (tid < 512) {
    const uint32_t k = ((__float_as_uint(p.outSc) >> 23) - 127u) & 0x1fu;
    reinterpret_cast<uint32_t*>(smem + oOnes)[tid] = (0x3c00u - (k << 10)) * 0x00010001u;
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();

  if (wg == 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    if ((tid & 127) == 0) {
      uint32_t u = 0, qk = 0;
      for (int k = 0; k < nTasks; ++k) {
        int item, qr0, qr1;
        taskBounds(k, item, qr0, qr1);
        const int rg = item / heads, h = item - rg * heads;
        const int row0 = rg * 2;
        for (int qr = qr0; qr < qr1; ++qr, ++qk) {
          const int qBase = qr * 2;
          const int nAct = min(2, qt1 - qBase);
          if (qk > 0) barWaitU(barBase + B_QE, (uint32_t)((qk - 1u) & 1u));
          barExpectU(barBase + B_QF, (uint32_t)(nAct * 2 * Q_B));
          for (int w = 0; w < nAct; ++w) {
            for (int r = 0; r < 2; ++r) {
              const int rr = min(row0 + r, p.rows - 1);
              if constexpr (E8) tma3U(smBase + oQ + (uint32_t)(w * 2 + r) * Q_B, &p.mq8, barBase + B_QF, h * D, (qBase + w) * BQ, rr);
              else              tma3U(smBase + oQ + (uint32_t)(w * 2 + r) * Q_B, &p.mq, barBase + B_QF, h * D, (qBase + w) * BQ, rr);
            }
          }
          const bool needKV = (qr == qr0);
          if (needKV && k > 0) barWaitU(barBase + B_KVE, (uint32_t)((k - 1) & 1));
          const uint32_t kvAdd = needKV ? (uint32_t)(2 * KV_B) : 0u;
#pragma unroll 1
          for (int t = 0; t < tiles; ++t, ++u) {
            const int s = (int)(u & 3u);
            if (u >= 4u) barWaitU(barBase + B_EMP + (uint32_t)s * 8u, ((u >> 2) - 1u) & 1u);
            const uint32_t bf = barBase + (uint32_t)s * 8u;
            barExpectU(bf, (uint32_t)(nAct * BIAS_B) + kvAdd);
            const uint32_t st = smBase + oBias + (uint32_t)s * (uint32_t)(2 * BIAS_B);
            for (int w = 0; w < nAct; ++w) tma3U(st + (uint32_t)w * BIAS_B, &p.mb, bf, t * BK, (qBase + w) * BQ, h);
            if (needKV) {
              for (int r = 0; r < 2; ++r) {
                const int rr = min(row0 + r, p.rows - 1);
                const uint32_t dst = smBase + (uint32_t)r * kvRowBytes + (uint32_t)t * KV_B;
                if constexpr (E8) { tma3U(dst, &p.mk8, bf, 2 * Wd + h * D, t * BK, rr); tma3U(dst + K_B, &p.mq, bf, 2 * Wd + h * D, t * BK, rr); }
                else              { tma4U(dst, &p.mk8, bf, h * D, t * BK, 1, rr); }
              }
            }
          }
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 15), bkb = lane >> 4;
  const uint32_t bRowOff = smBase + oBias + (uint32_t)wq * BIAS_B + (uint32_t)brow * 128u;
  const uint32_t qAddrBase = __shfl_sync(~0u, smBase + oQ + (uint32_t)wg * Q_B, 0);
  const uint32_t k0Addr = __shfl_sync(~0u, smBase + (uint32_t)wr * kvRowBytes, 0);
  const uint32_t v0Addr = k0Addr + K_B;
  const uint32_t kd0Lo = E8 ? (uint32_t)desc32(k0Addr) : (uint32_t)desc64(k0Addr);
  const uint32_t startBaseV = __shfl_sync(~0u, (v0Addr >> 4) + ((smBase + oOnes - v0Addr) << 12), 0);
  const uint32_t startStepV = ((uint32_t)KV_B >> 4) - ((uint32_t)KV_B << 12);
  constexpr uint64_t KD_HI = E8 ? (((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62))
                                : (((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62));

  uint32_t u = 0, qk = 0;
  for (int k = 0; k < nTasks; ++k) {
    int item, qr0, qr1;
    taskBounds(k, item, qr0, qr1);
    const int rg = item / heads, h = item - rg * heads;
    const int row = rg * 2 + wr;
    const bool liveRow = (row < p.rows);

    for (int qr = qr0; qr < qr1; ++qr, ++qk) {
      const int qt = qr * 2 + wq;
      const int q0 = qt * BQ;
      const bool activeQ = (qt < qt1);

      barWaitU(barBase + B_QF, (uint32_t)(qk & 1u));
      uint32_t qa[E8 ? 1 : 2][4];
      if (activeQ) {
        const int rr = warp * 16 + (lane & 15);
        if constexpr (E8) {
          const int sw = (rr >> 2) & 1;
          ldsm4x(qa[0], qAddrBase + (uint32_t)(rr * 32 + 16 * ((lane >> 4) ^ sw)));
        } else {
          const int sw = (rr >> 1) & 3;
#pragma unroll
          for (int ks = 0; ks < 2; ++ks) {
            uint32_t v[4];
            ldsm4x(v, qAddrBase + (uint32_t)(rr * 64 + 16 * ((ks * 2 + (lane >> 4)) ^ sw)));
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              float2 f = __half22float2(asH2(v[j]));
              if (p.qBias) {
                const int e = ks * 16 + tig * 2 + (j >= 2 ? 8 : 0);
                f.x += p.qBias[h * D + e]; f.y += p.qBias[h * D + e + 1];
              }
              qa[ks][j] = pack2(f.x * qs, f.y * qs);
            }
          }
        }
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      __syncwarp();
      if (lane == 0) barArriveU(barBase + B_QE);

      if (!activeQ) {
        for (int t = 0; t < tiles; ++t, ++u) {
          const int s = (int)(u & 3u);
          barWaitU(barBase + (uint32_t)s * 8u, (uint32_t)((u >> 2) & 1u));
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          __syncwarp();
          if (lane == 0) barArriveU(barBase + B_EMP + (uint32_t)s * 8u);
        }
        continue;
      }

      uint32_t o[8] = {}, l[2] = {};
      __half2 peaks = __float2half2_rn(-65504.f), threshold = __float2half2_rn(-65504.f);
      uint32_t bFold = 0u, ovfBad = 0u;

      auto loadQK = [&](int t, int s, uint32_t ph, uint32_t (&S)[16], auto nTag, auto lastTag) __attribute__((always_inline)) {
        constexpr int N = decltype(nTag)::value;
        constexpr bool IS_LAST = decltype(lastTag)::value;
        barWaitU(barBase + (uint32_t)s * 8u, ph);
        const uint32_t bStg = bRowOff + (uint32_t)s * (uint32_t)(2 * BIAS_B);
        uint32_t r4[4];
        ldsm4x(r4, bStg + (((uint32_t)(0 + bkb) ^ ((uint32_t)brow & 7u)) << 4)); S[0] = r4[0]; S[1] = r4[1]; S[2] = r4[2]; S[3] = r4[3];
        if constexpr (N >= 32) { ldsm4x(r4, bStg + (((uint32_t)(2 + bkb) ^ ((uint32_t)brow & 7u)) << 4)); S[4] = r4[0]; S[5] = r4[1]; S[6] = r4[2]; S[7] = r4[3]; }
        if constexpr (N >= 48) { ldsm4x(r4, bStg + (((uint32_t)(4 + bkb) ^ ((uint32_t)brow & 7u)) << 4)); S[8] = r4[0]; S[9] = r4[1]; S[10] = r4[2]; S[11] = r4[3]; }
        if constexpr (N >= 64) { ldsm4x(r4, bStg + (((uint32_t)(6 + bkb) ^ ((uint32_t)brow & 7u)) << 4)); S[12] = r4[0]; S[13] = r4[1]; S[14] = r4[2]; S[15] = r4[3]; }
        if constexpr (IS_LAST) {
          const int baseJ = t * BK + 2 * tig;
#pragma unroll
          for (int nb = N / 8 - 2; nb < N / 8; ++nb) {
            const int j = baseJ + nb * 8;
            if (j + 1 >= n) {
              if (j >= n) { S[2 * nb] = 0xfc00fc00u; S[2 * nb + 1] = 0xfc00fc00u; }
              else { S[2 * nb] = (S[2 * nb] & 0xffffu) | 0xfc000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
            }
          }
        }
#if LF_HOPPER_NO_SERIAL_WAITS
        fenceR(reinterpret_cast<uint32_t (&)[N / 4]>(S)); wgFence();
#else
        fenceR(S); wgFence();
#endif
        const uint32_t kdLo = kd0Lo + (uint32_t)t * (KV_B >> 4);
        const uint64_t kd0 = KD_HI | (uint64_t)kdLo;
        if constexpr (E8) {
          if constexpr (N == 16) mmaS8Tail(reinterpret_cast<uint32_t (&)[4]>(S), qa[0], kd0);
          else if constexpr (N == 32) mmaS8Half(reinterpret_cast<uint32_t (&)[8]>(S), qa[0], kd0);
          else if constexpr (N == 48) mmaS8_48(reinterpret_cast<uint32_t (&)[12]>(S), qa[0], kd0);
          else mmaS8(S, qa[0], kd0);
        } else {
          const uint64_t kd1 = KD_HI | (uint64_t)(kdLo + 2u);
          if constexpr (N == 16) { mmaSTail(reinterpret_cast<uint32_t (&)[4]>(S), qa[0], kd0); mmaSTail(reinterpret_cast<uint32_t (&)[4]>(S), qa[1], kd1); }
          else if constexpr (N == 32) { mmaSHalf(reinterpret_cast<uint32_t (&)[8]>(S), qa[0], kd0); mmaSHalf(reinterpret_cast<uint32_t (&)[8]>(S), qa[1], kd1); }
          else if constexpr (N == 48) { mmaS48(reinterpret_cast<uint32_t (&)[12]>(S), qa[0], kd0); mmaS48(reinterpret_cast<uint32_t (&)[12]>(S), qa[1], kd1); }
          else { mmaS(S, qa[0], kd0); mmaS(S, qa[1], kd1); }
        }
        wgCommit();
      };

      auto softmaxPV = [&](int t, uint32_t (&S)[16], auto nTag, auto firstTag) __attribute__((always_inline)) {
        constexpr int N = decltype(nTag)::value;
        constexpr bool IS_FIRST = decltype(firstTag)::value;
        __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
        for (int nb = 1; nb < N / 8; ++nb) {
          if constexpr (APPROX) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
          else                  { x0 = __hmax2(x0, asH2(S[2 * nb]));     x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
        }
        if constexpr (APPROX) {
          if (IS_FIRST || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
            __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
            both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
            both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
            if constexpr (!IS_FIRST) both = __hmax2_nan(both, peaks);
            const float2 nf = __half22float2(both);
            const bool emptyX = (nf.x == -INFINITY), emptyY = (nf.y == -INFINITY);
            const bool badX = !emptyX && !(nf.x >= -1024.f && nf.x <= 1024.f);
            const bool badY = !emptyY && !(nf.y >= -1024.f && nf.y <= 1024.f);
            if (badX) ovfBad |= 0x00008000u;
            if (badY) ovfBad |= 0x80000000u;
            const uint32_t rawB = foldB192s(asU32(both));
            const uint32_t newB = ((emptyX || badX) ? 0u : (rawB & 0xffffu))
                                | ((emptyY || badY) ? 0u : (rawB & 0xffff0000u));
            if constexpr (!IS_FIRST) {
              const float2 of = __half22float2(peaks);
              const float2 ob = __half22float2(asH2(bFold));
              const float2 nb = __half22float2(asH2(newB));
              const float scX = (of.x == -INFINITY || emptyX || badX) ? 0.f : exp2f((nb.x - ob.x) * 524288.f);
              const float scY = (of.y == -INFINITY || emptyY || badY) ? 0.f : exp2f((nb.y - ob.y) * 524288.f);
              const __half2 c0h = __float2half2_rn(scX), c1h = __float2half2_rn(scY);
#pragma unroll
              for (int et = 0; et < 4; ++et) {
                o[2 * et]     = asU32(__hmul2(asH2(o[2 * et]), c0h));
                o[2 * et + 1] = asU32(__hmul2(asH2(o[2 * et + 1]), c1h));
              }
              l[0] = asU32(__hmul2(asH2(l[0]), c0h));
              l[1] = asU32(__hmul2(asH2(l[1]), c1h));
            }
            threshold = __halves2half2(emptyX ? __float2half_rn(-INFINITY) : __float2half_rd(nf.x + 7.0f),
                                       emptyY ? __float2half_rn(-INFINITY) : __float2half_rd(nf.y + 7.0f));
            peaks = both;
            bFold = newB;
          }
          const uint32_t b0 = asU32(__low2half2(asH2(bFold)));
          const uint32_t b1 = asU32(__high2half2(asH2(bFold)));
          const uint32_t start = startBaseV + (uint32_t)t * startStepV;
          fenceR(o); fenceR(l);
#pragma unroll
          for (int kk = 0; kk < N / 16; ++kk) {
            S[4 * kk + 0] = ex2h2Fold192s(S[4 * kk + 0], b0);
            S[4 * kk + 2] = ex2h2Fold192s(S[4 * kk + 2], b0);
            S[4 * kk + 1] = ex2h2Fold192s(S[4 * kk + 1], b1);
            S[4 * kk + 3] = ex2h2Fold192s(S[4 * kk + 3], b1);
            asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
          }
          wgFence();
#pragma unroll
          for (int kk = 0; kk < N / 16; ++kk) {
            const uint64_t vd = (2ull << 62) | (32ull << 32) | (start + (uint32_t)kk * (64u - (64u << 16)));
            mmaOL_HK(l, o, S + 4 * kk, vd);
          }
          wgCommit();
          return;
        }
        const uint32_t over = __hgt2_mask(x0, __low2half2(threshold)) | __hgt2_mask(x1, __high2half2(threshold));
        if (IS_FIRST || __any_sync(~0u, over)) {
          __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
          both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
          both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
          both = __hmax2(both, peaks);
          const float2 nf = __half22float2(both);
          if constexpr (!IS_FIRST) {
            const float2 of = __half22float2(peaks);
            const __half2 c0h = __float2half2_rn(exp2f(of.x - nf.x)), c1h = __float2half2_rn(exp2f(of.y - nf.y));
#pragma unroll
            for (int et = 0; et < 4; ++et) {
              o[2 * et]     = asU32(__hmul2(asH2(o[2 * et]), c0h));
              o[2 * et + 1] = asU32(__hmul2(asH2(o[2 * et + 1]), c1h));
            }
            l[0] = asU32(__hmul2(asH2(l[0]), c0h));
            l[1] = asU32(__hmul2(asH2(l[1]), c1h));
          }
          threshold = __halves2half2(__float2half_rd(nf.x + 8.5f), __float2half_rd(nf.y + 8.5f));
          peaks = both;
        }
        const __half2 p0 = __low2half2(peaks), p1 = __high2half2(peaks);
        const uint32_t start = startBaseV + (uint32_t)t * startStepV;
        fenceR(o); fenceR(l);
#pragma unroll
        for (int kk = 0; kk < N / 16; ++kk) {
          S[4 * kk + 0] = evalExpH2<0, 0, 0>(asU32(__hsub2(asH2(S[4 * kk + 0]), p0)));
          S[4 * kk + 2] = evalExpH2<0, 0, 2>(asU32(__hsub2(asH2(S[4 * kk + 2]), p0)));
          S[4 * kk + 1] = evalExpH2<0, 0, 1>(asU32(__hsub2(asH2(S[4 * kk + 1]), p1)));
          S[4 * kk + 3] = evalExpH2<0, 0, 3>(asU32(__hsub2(asH2(S[4 * kk + 3]), p1)));
          asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
          wgFence();
          const uint64_t vd = (2ull << 62) | (32ull << 32) | (start + (uint32_t)kk * (64u - (64u << 16)));
          mmaOL_HK(l, o, S + 4 * kk, vd);
        }
        wgCommit();
      };

      uint32_t S0[16], S1[16];
      loadQK(0, (int)(u & 3u), (uint32_t)((u >> 2) & 1u), S0, std::integral_constant<int, 64>{}, std::false_type{});
      wgWait0(); fenceR(S0); readsDone(); if (lane == 0) barArriveU(barBase + B_EMP + (u & 3u) * 8u); ++u;
      softmaxPV(0, S0, std::integral_constant<int, 64>{}, std::true_type{});
      loadQK(1, (int)(u & 3u), (uint32_t)((u >> 2) & 1u), S1, std::integral_constant<int, 64>{}, std::false_type{});
      wgWait0(); fenceR(S0); fenceR(S1); fenceR(o); fenceR(l); readsDone(); if (lane == 0) barArriveU(barBase + B_EMP + (u & 3u) * 8u); ++u;
      int t = 1;
#if LF_HOPPER_NO_SERIAL_WAITS
      // Peel the final-tile branch out of the hot 2-tile loop so loadQK inside the loop is unconditionally N=64, IS_LAST=false.
#pragma unroll 1
      for (; t + 3 < tiles; t += 2) {
        softmaxPV(t, S1, std::integral_constant<int, 64>{}, std::false_type{});
        loadQK(t + 1, (int)(u & 3u), (uint32_t)((u >> 2) & 1u), S0, std::integral_constant<int, 64>{}, std::false_type{});
        wgWait0(); fenceR(S1); fenceR(S0); fenceR(o); fenceR(l); readsDone(); if (lane == 0) barArriveU(barBase + B_EMP + (u & 3u) * 8u); ++u;
        softmaxPV(t + 1, S0, std::integral_constant<int, 64>{}, std::false_type{});
        loadQK(t + 2, (int)(u & 3u), (uint32_t)((u >> 2) & 1u), S1, std::integral_constant<int, 64>{}, std::false_type{});
        wgWait0(); fenceR(S0); fenceR(S1); fenceR(o); fenceR(l); readsDone(); if (lane == 0) barArriveU(barBase + B_EMP + (u & 3u) * 8u); ++u;
      }
      if (t == tiles - 3) {
        softmaxPV(t, S1, std::integral_constant<int, 64>{}, std::false_type{});
        loadQK(t + 1, (int)(u & 3u), (uint32_t)((u >> 2) & 1u), S0, std::integral_constant<int, 64>{}, std::false_type{});
        wgWait0(); fenceR(S1); fenceR(S0); fenceR(o); fenceR(l); readsDone(); if (lane == 0) barArriveU(barBase + B_EMP + (u & 3u) * 8u); ++u;
        softmaxPV(t + 1, S0, std::integral_constant<int, 64>{}, std::false_type{});
        loadQK(t + 2, (int)(u & 3u), (uint32_t)((u >> 2) & 1u), S1, std::integral_constant<int, LAST>{}, std::true_type{});
        wgWait0(); fenceR(S0); fenceR(reinterpret_cast<uint32_t (&)[LAST / 4]>(S1)); fenceR(o); fenceR(l); readsDone(); if (lane == 0) barArriveU(barBase + B_EMP + (u & 3u) * 8u); ++u;
        softmaxPV(t + 2, S1, std::integral_constant<int, LAST>{}, std::false_type{});
        wgWait0(); fenceR(reinterpret_cast<uint32_t (&)[LAST / 4]>(S1)); fenceR(o); fenceR(l);
      } else if (t == tiles - 2) {
        softmaxPV(t, S1, std::integral_constant<int, 64>{}, std::false_type{});
        loadQK(t + 1, (int)(u & 3u), (uint32_t)((u >> 2) & 1u), S0, std::integral_constant<int, LAST>{}, std::true_type{});
        wgWait0(); fenceR(S1); fenceR(reinterpret_cast<uint32_t (&)[LAST / 4]>(S0)); fenceR(o); fenceR(l); readsDone(); if (lane == 0) barArriveU(barBase + B_EMP + (u & 3u) * 8u); ++u;
        softmaxPV(t + 1, S0, std::integral_constant<int, LAST>{}, std::false_type{});
        wgWait0(); fenceR(reinterpret_cast<uint32_t (&)[LAST / 4]>(S0)); fenceR(o); fenceR(l);
      } else {
        softmaxPV(t, S1, std::integral_constant<int, LAST>{}, std::false_type{});
        wgWait0(); fenceR(reinterpret_cast<uint32_t (&)[LAST / 4]>(S1)); fenceR(o); fenceR(l);
      }
#else
#pragma unroll 1
      for (; t + 2 < tiles; t += 2) {
        softmaxPV(t, S1, std::integral_constant<int, 64>{}, std::false_type{});
        loadQK(t + 1, (int)(u & 3u), (uint32_t)((u >> 2) & 1u), S0, std::integral_constant<int, 64>{}, std::false_type{});
        wgWait0(); fenceR(S1); fenceR(S0); fenceR(o); fenceR(l); readsDone(); if (lane == 0) barArriveU(barBase + B_EMP + (u & 3u) * 8u); ++u;
        softmaxPV(t + 1, S0, std::integral_constant<int, 64>{}, std::false_type{});
        if (t + 2 == tiles - 1) loadQK(t + 2, (int)(u & 3u), (uint32_t)((u >> 2) & 1u), S1, std::integral_constant<int, LAST>{}, std::true_type{});
        else                    loadQK(t + 2, (int)(u & 3u), (uint32_t)((u >> 2) & 1u), S1, std::integral_constant<int, 64>{}, std::false_type{});
        wgWait0(); fenceR(S0); fenceR(S1); fenceR(o); fenceR(l); readsDone(); if (lane == 0) barArriveU(barBase + B_EMP + (u & 3u) * 8u); ++u;
      }
      if (t == tiles - 2) {
        softmaxPV(t, S1, std::integral_constant<int, 64>{}, std::false_type{});
        loadQK(t + 1, (int)(u & 3u), (uint32_t)((u >> 2) & 1u), S0, std::integral_constant<int, LAST>{}, std::true_type{});
        wgWait0(); fenceR(S1); fenceR(S0); fenceR(o); fenceR(l); readsDone(); if (lane == 0) barArriveU(barBase + B_EMP + (u & 3u) * 8u); ++u;
        softmaxPV(t + 1, S0, std::integral_constant<int, LAST>{}, std::false_type{});
        wgWait0(); fenceR(S0); fenceR(o); fenceR(l);
      } else {
        softmaxPV(t, S1, std::integral_constant<int, LAST>{}, std::false_type{});
        wgWait0(); fenceR(S1); fenceR(o); fenceR(l);
      }
#endif

      const float inv0 = 1.f / __low2float(asH2(l[0]));
      const float inv1 = 1.f / __low2float(asH2(l[1]));
      uint32_t bad = 0u;
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const float inv = side ? inv1 : inv0;
        const int i = q0 + warp * 16 + side * 8 + g;
        uint32_t r[4];
#pragma unroll
        for (int et = 0; et < 4; ++et) {
          const float2 fv = __half22float2(asH2(o[2 * et + side]));
          r[et] = pack2(fv.x * inv, fv.y * inv);
        }
        const uint32_t s01 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[0] : r[1], 1);
        const uint32_t s23 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[2] : r[3], 1);
        const uint32_t p0 = (tig & 1) ? s01 : r[0], p1 = (tig & 1) ? r[1] : s01;
        const uint32_t q0v = (tig & 1) ? s23 : r[2], q1v = (tig & 1) ? r[3] : s23;
        const uint32_t u0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p0 : q0v, 2);
        const uint32_t u1 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p1 : q1v, 2);
        if (liveRow && i < n) {
          const uint4 out4 = (tig & 2) ? make_uint4(u0, u1, q0v, q1v) : make_uint4(p0, p1, u0, u1);
          *reinterpret_cast<uint4*>(reinterpret_cast<half*>(p.out) + (size_t)row * p.outRowStride
                                    + (size_t)i * p.outPosStride + h * 32 + tig * 8) = out4;
          const uint32_t ss = h2MaxNanAbs(h2MaxNanAbs(h2MaxNanAbs(r[0], r[1]), h2MaxNanAbs(r[2], r[3])), l[side]);
          bad |= expCarry2K(ss);
          if constexpr (APPROX) {
            if (!isfinite(inv) || (ovfBad & (side ? 0x80000000u : 0x00008000u))) { bad |= 0x80008000u; }
          }
        }
      }
      if ((bad & 0x80008000u) && p.pvOvf) { atomicExch(p.pvOvf, 1u); }
    }
    if (lane == 0) barArriveU(barBase + B_KVE);
  }
#endif
}

template <bool E8, int LAST>
static void runKeepKVHaccCfg(const Params& p, int sms, cudaStream_t stream, bool usePdl) {
  constexpr int KV_B = E8 ? 6144 : 8192;
  constexpr int Q_B = E8 ? 2048 : 4096;
  const int tiles = (p.n + BK - 1) / BK;
  const size_t smem = (size_t)2 * tiles * KV_B + (size_t)4 * 2 * BIAS_B + 2048 + 4 * Q_B + 12 * 8;
  const int rowGroups = (p.rows + 1) >> 1;
  const int totalItems = rowGroups * p.heads;
  static constexpr int splitTail = 1;
  static constexpr int splitApprox = 1;
  static constexpr bool fl192s = true;
  if (p.approx && fl192s && p.outSc >= 16.f) {
    if constexpr (splitApprox != 0) {
      auto k = keepKVHaccSplitK<E8, LAST, true>;
      static thread_local size_t maxSet = 0;
      if (smem > maxSet) { bool ready = false; setSmemOnceKV(k, ready, smem); maxSet = smem; }
      launchPdlKV(k, dim3((unsigned)std::min(totalItems, sms)), dim3(640), smem, stream, usePdl, p, splitTail);
    } else {
      auto k = keepKVHaccK<E8, LAST, true>;
      static thread_local size_t maxSet = 0;
      if (smem > maxSet) { bool ready = false; setSmemOnceKV(k, ready, smem); maxSet = smem; }
      launchPdlKV(k, dim3((unsigned)std::min(totalItems, sms)), dim3(640), smem, stream, usePdl, p);
    }
  } else {
    auto k = keepKVHaccSplitK<E8, LAST, false>;
    static thread_local size_t maxSet = 0;
    if (smem > maxSet) { bool ready = false; setSmemOnceKV(k, ready, smem); maxSet = smem; }
    launchPdlKV(k, dim3((unsigned)std::min(totalItems, sms)), dim3(640), smem, stream, usePdl, p, splitTail);
  }
}

void launchKeepKVHaccTU(const Params& p, int sms, bool e8, int last, cudaStream_t stream, bool usePdl) {
  if (!e8) {
    // Unreachable: in pvHaccPlan (flash90.cuh), STREAM_MIN16 == keepKvMinN == 321, so for 16-bit
    // !stream16(n) is always false and useKeepKV is true iff LF_KEEPKV_TAIL && 385 <= n <= 400,
    // which flash90.cuh routes to launchKeepKVHaccTailTU.
    fprintf(stderr, "flash90_keepkv: unreachable 16b keepKVHaccSplitK (n=%d, last=%d)\n", p.n, last);
    exit(1);
  }
  if (last <= 16)      runKeepKVHaccCfg<true, 16>(p, sms, stream, usePdl);
  else if (last <= 32) runKeepKVHaccCfg<true, 32>(p, sms, stream, usePdl);
  else if (last <= 48) runKeepKVHaccCfg<true, 48>(p, sms, stream, usePdl);
  else                 runKeepKVHaccCfg<true, 64>(p, sms, stream, usePdl);
}


// ---- Producer-warp tail folding for L=385..400 (qt1=7, LAST=16) in keepKVHaccSplitK ----
// Drops qRounds 4 -> 3 (eliminating the 12.5%-utilized qr=3 round) by assigning qt=6 (1..16 queries)
// to producer warps 1 & 2 (setmaxnreg.dec 64 + 4x inc 104 = 480 == 5x96) in parallel with qr=1,2,
// reusing K/V already resident in SMEM. 16-bit (16d/16a) only so all QK/PV stay 100% HMMA bit-exact.
struct KeepKvTailP : Params {
  CUtensorMap mTBias;
  CUtensorMap mTQ;
};

#if LF_FL90
template <int N>
FL90_DEVI void warpPV16_H(uint32_t (&o)[8], uint32_t (&l)[2], const uint32_t* p, uint32_t vS, uint32_t onesH2, int lane) {
  auto mma = [](uint32_t& d0, uint32_t& d1, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                 : "+r"(d0), "+r"(d1)
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  };
#pragma unroll
  for (int kk = 0; kk < N / 16; ++kk) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      uint32_t v[4];
      const int row = lane & 15, col = 2 * j + (lane >> 4);
      const uint32_t addr = vS + (uint32_t)(kk * 1024 + row * 64 + 16 * (col ^ ((row >> 1) & 3)));
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                   : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]) : "r"(addr) : "memory");
      mma(o[4 * j + 0], o[4 * j + 1], p + 4 * kk, v[0], v[1]);
      mma(o[4 * j + 2], o[4 * j + 3], p + 4 * kk, v[2], v[3]);
      asm volatile("" ::: "memory");
    }
    mma(l[0], l[1], p + 4 * kk, onesH2, onesH2);
  }
}
#endif

template <bool APPROX = false>
__global__ void __launch_bounds__(640, 1) keepKVHaccTailK(const __grid_constant__ KeepKvTailP p, int splitTail) {
#if LF_FL90
  constexpr int NQ = 2, NST = 4, D = 32, TILES = 7, QROUNDS = 3;
  constexpr int K_B = 4096;
  constexpr int V_B = 4096;
  constexpr int KV_B = K_B + V_B;
  constexpr int Q_B = 4096;
  constexpr int TQ_B = 1024;
  constexpr int TBIAS_B = 2048;

  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  const int wr = wg & 1, wq = wg >> 1;
  const int n = p.n, heads = p.heads;
  const int rowGroups = (p.rows + 1) >> 1;
  const int totalItems = rowGroups * heads;
  const int grid = (int)gridDim.x, bid = (int)blockIdx.x;

  int nFull, nTasks;
  uint32_t tailPack = 0u;
  {
    const int fullItems = (totalItems / grid) * grid;
    const int remItems = totalItems - fullItems;
    const bool doSplit1 = (splitTail != 0) && (remItems > 0) && (remItems * QROUNDS <= grid);
    const bool doSplit2 = (splitTail != 0) && !doSplit1 && (remItems > 0) && (remItems * 2 <= grid);
    nFull = (doSplit1 || doSplit2) ? (fullItems / grid) : ((totalItems - bid + grid - 1) / grid);
    const bool hasTail = doSplit1 ? (bid < remItems * QROUNDS) : (doSplit2 ? (bid < remItems * 2) : false);
    nTasks = nFull + (hasTail ? 1 : 0);
    if (hasTail) {
      int ti, tq0, tq1;
      if (doSplit1) { ti = fullItems + bid / QROUNDS; tq0 = bid % QROUNDS; tq1 = tq0 + 1; }
      else          { ti = fullItems + (bid >> 1); tq0 = (bid & 1) ? 1 : 0; tq1 = (bid & 1) ? QROUNDS : 1; }
      tailPack = (uint32_t)ti | ((uint32_t)tq0 << 16) | ((uint32_t)tq1 << 24);
    }
  }
  auto taskBounds = [&](int k, int& item, int& qr0, int& qr1) __attribute__((always_inline)) {
    if (k < nFull) { item = bid + k * grid; qr0 = 0; qr1 = QROUNDS; }
    else { item = (int)(tailPack & 0xffffu); qr0 = (int)((tailPack >> 16) & 0xffu); qr1 = (int)((tailPack >> 24) & 0xffu); }
  };

  constexpr uint32_t kvRowBytes = (uint32_t)(TILES * KV_B);
  constexpr uint32_t oBias  = 2u * kvRowBytes;
  constexpr uint32_t oTBias = oBias + (uint32_t)(NST * NQ * BIAS_B);
  constexpr uint32_t oOnes  = oTBias + (uint32_t)(TILES * TBIAS_B);
  constexpr uint32_t oQ     = oOnes + 2048u;
  constexpr uint32_t oTQ    = oQ + (uint32_t)(4 * Q_B);
  constexpr uint32_t oBars  = oTQ + (uint32_t)(2 * TQ_B);

  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t smBase = su(smem);
  const uint32_t barBase = __shfl_sync(~0u, smBase + oBars, 0);
  constexpr uint32_t B_EMP = (uint32_t)(NST * 8);
  constexpr uint32_t B_QF  = (uint32_t)(2 * NST * 8);
  constexpr uint32_t B_QE  = (uint32_t)((2 * NST + 1) * 8);
  constexpr uint32_t B_KVE = (uint32_t)((2 * NST + 2) * 8);
  constexpr uint32_t B_KVR = (uint32_t)((2 * NST + 3) * 8);
  constexpr uint32_t B_TF  = (uint32_t)((2 * NST + 4) * 8);
  constexpr uint32_t B_TE  = (uint32_t)((2 * NST + 5) * 8);

  const uint32_t kExp = ((__float_as_uint(p.outSc) >> 23) - 127u) & 0x1fu;
  const uint32_t onesH2 = (0x3c00u - (kExp << 10)) * 0x00010001u;
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInitU(barBase + (uint32_t)s * 8u, 1); barInitU(barBase + B_EMP + (uint32_t)s * 8u, 16); }
    barInitU(barBase + B_QF, 1); barInitU(barBase + B_QE, 16); barInitU(barBase + B_KVE, 16);
    barInitU(barBase + B_KVR, 16); barInitU(barBase + B_TF, 1); barInitU(barBase + B_TE, 2);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (tid < 512) reinterpret_cast<uint32_t*>(smem + oOnes)[tid] = onesH2;
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();

  if (wg == 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 64;\n" ::: "memory");
    const int wp = (tid >> 5) & 3;
    if (wp == 0) {
      if (lane == 0) {
        uint32_t u = 0, qk = 0, tk = 0;
        bool prevTail = false;
        for (int k = 0; k < nTasks; ++k) {
          int item, qr0, qr1;
          taskBounds(k, item, qr0, qr1);
          const int rg = item / heads, h = item - rg * heads;
          const int row0 = rg * 2;
          const bool ownTail = (qr0 == 0);
          if (k > 0) {
            barWaitU(barBase + B_KVE, (uint32_t)((k - 1) & 1));
            if (prevTail) barWaitU(barBase + B_TE, (uint32_t)((tk - 1u) & 1u));
          }
          if (ownTail) {
            barExpectU(barBase + B_TF, (uint32_t)(2 * TQ_B + TILES * TBIAS_B));
            for (int r = 0; r < 2; ++r) {
              const int rr = min(row0 + r, p.rows - 1);
              tma3U(smBase + oTQ + (uint32_t)r * TQ_B, &p.mTQ, barBase + B_TF, h * D, 384, rr);
            }
            for (int t = 0; t < TILES; ++t) {
              tma3U(smBase + oTBias + (uint32_t)t * TBIAS_B, &p.mTBias, barBase + B_TF, t * BK, 384, h);
            }
            ++tk;
          }
          for (int qr = qr0; qr < qr1; ++qr, ++qk) {
            const int qBase = qr * 2;
            if (qk > 0) barWaitU(barBase + B_QE, (uint32_t)((qk - 1u) & 1u));
            barExpectU(barBase + B_QF, (uint32_t)(4 * Q_B));
            for (int w = 0; w < 2; ++w) {
              for (int r = 0; r < 2; ++r) {
                const int rr = min(row0 + r, p.rows - 1);
                tma3U(smBase + oQ + (uint32_t)(w * 2 + r) * Q_B, &p.mq, barBase + B_QF, h * D, (qBase + w) * BQ, rr);
              }
            }
            const bool needKV = (qr == qr0);
            const uint32_t kvAdd = needKV ? (uint32_t)(2 * KV_B) : 0u;
#pragma unroll 1
            for (int t = 0; t < TILES; ++t, ++u) {
              const int s = (int)(u & 3u);
              if (u >= 4u) barWaitU(barBase + B_EMP + (uint32_t)s * 8u, ((u >> 2) - 1u) & 1u);
              const uint32_t bf = barBase + (uint32_t)s * 8u;
              barExpectU(bf, (uint32_t)(2 * BIAS_B) + kvAdd);
              const uint32_t st = smBase + oBias + (uint32_t)s * (uint32_t)(2 * BIAS_B);
              tma3U(st,          &p.mb, bf, t * BK, (qBase + 0) * BQ, h);
              tma3U(st + BIAS_B, &p.mb, bf, t * BK, (qBase + 1) * BQ, h);
              if (needKV) {
                for (int r = 0; r < 2; ++r) {
                  const int rr = min(row0 + r, p.rows - 1);
                  const uint32_t dst = smBase + (uint32_t)r * kvRowBytes + (uint32_t)t * KV_B;
                  tma4U(dst, &p.mk8, bf, h * D, t * BK, 1, rr);
                }
              }
            }
          }
          prevTail = ownTail;
        }
      }
      return;
    }
    if (wp == 3) return;

    // ---- Helper warps 1 & 2: compute qt=6 (1..16 queries) in parallel with qr=1,2 ----
    // Keep only compact loop-carried state live across the tile loop so wg==4 fits in 64 regs with STACK:0.
    uint32_t tk = 0;
    for (int k = 0; k < nTasks; ++k) {
      int item, qr0, qr1;
      taskBounds(k, item, qr0, qr1);
      if (qr0 != 0) continue;
      const int twr = ((tid >> 5) & 3) - 1;
      const bool liveRow = ((item / heads) * 2 + twr) < p.rows;

      barWaitU(barBase + B_TF, tk & 1u);
      if (liveRow) {
        // Pre-scale tail Q in-place in oTQ (SW64 16x32 half = 256 half2 = 8 half2/lane) so qa need not stay live across t=0..6.
        const int h = item % heads;
        const float qs = p.scale * LOG2E;
        const int c2 = (lane & 15) * 2;
        const int rHalf = lane >> 4;
        const int colChunk = c2 >> 3;
        const int inChunk = (c2 & 7) * 2;
        float qb0 = 0.f, qb1 = 0.f;
        if (p.qBias) { qb0 = p.qBias[h * D + c2]; qb1 = p.qBias[h * D + c2 + 1]; }
#pragma unroll
        for (int ri = 0; ri < 8; ++ri) {
          const int rr = rHalf * 8 + ri;
          const uint32_t off = (uint32_t)(rr * 64 + ((colChunk ^ ((rr >> 1) & 3)) << 4) + inChunk);
          uint32_t* ptr = reinterpret_cast<uint32_t*>(smem + oTQ + (uint32_t)twr * TQ_B + off);
          const float2 f = __half22float2(asH2(*ptr));
          const float x0 = p.qBias ? (f.x + qb0) : f.x;
          const float x1 = p.qBias ? (f.y + qb1) : f.y;
          *ptr = pack2(x0 * qs, x1 * qs);
        }
        __syncwarp();
      }
      barWaitU(barBase + B_KVR, tk & 1u);

      if (liveRow) {
        uint32_t o[8] = {}, l[2] = {};
        __half2 peaks = __float2half2_rn(-65504.f), threshold = __float2half2_rn(-65504.f);
        uint32_t bFold = 0u, ovfBad = 0u;

        auto stepTile = [&](int t, auto nTag, bool isFirst, auto lastTag) __attribute__((always_inline)) {
          constexpr int N = decltype(nTag)::value;
          constexpr bool IS_LAST = decltype(lastTag)::value;
          const int tw = ((tid >> 5) & 3) - 1;
          const int brow = lane & 15, bkb = lane >> 4, tig = lane & 3;
          const uint32_t bStg = smBase + oTBias + (uint32_t)t * TBIAS_B + (uint32_t)brow * 128u;
          uint32_t S[N / 4];
#pragma unroll
          for (int nb = 0; nb < N / 8; nb += 2) {
            uint32_t r4[4];
            ldsm4x(r4, bStg + (((uint32_t)(nb + bkb) ^ ((uint32_t)brow & 7u)) << 4));
            S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
            asm volatile("" ::: "memory");
          }
          if constexpr (IS_LAST) {
            const int baseJ = t * BK + 2 * tig;
#pragma unroll
            for (int nb = 0; nb < 2; ++nb) {
              const int j = baseJ + nb * 8;
              if (j + 1 >= n) {
                if (j >= n) { S[2 * nb] = 0xfc00fc00u; S[2 * nb + 1] = 0xfc00fc00u; }
                else        { S[2 * nb] = (S[2 * nb] & 0xffffu) | 0xfc000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
              }
            }
          }
          const uint32_t tqAddr = smBase + oTQ + (uint32_t)tw * TQ_B;
          const uint32_t kAddr = smBase + (uint32_t)tw * kvRowBytes + (uint32_t)t * KV_B;
          const uint32_t vAddr = kAddr + K_B;
          {
            const int rr = lane & 15, sw = (rr >> 1) & 3;
            const int m = lane >> 3, lr = lane & 7;
            auto mma16 = [](uint32_t& d0, uint32_t& d1, const uint32_t* a, uint32_t b0, uint32_t b1) {
              asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                           : "+r"(d0), "+r"(d1)
                           : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
            };
#pragma unroll 1
            for (int ks = 0; ks < 2; ++ks) {
              uint32_t qaK[4];
              ldsm4x(qaK, tqAddr + (uint32_t)(rr * 64 + 16 * ((ks * 2 + (lane >> 4)) ^ sw)));
              const int col = 2 * ks + (m & 1);
#pragma unroll
              for (int nb = 0; nb < N / 16; ++nb) {
                uint32_t k4[4];
                const int kr = nb * 16 + (m >> 1) * 8 + lr;
                ldsm4x(k4, kAddr + (uint32_t)(kr * 64 + 16 * (col ^ ((kr >> 1) & 3))));
                mma16(S[4 * nb + 0], S[4 * nb + 1], qaK, k4[0], k4[1]);
                mma16(S[4 * nb + 2], S[4 * nb + 3], qaK, k4[2], k4[3]);
                asm volatile("" ::: "memory");
              }
            }
          }

          __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
          for (int nb = 1; nb < N / 8; ++nb) {
            if constexpr (APPROX) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
            else                  { x0 = __hmax2(x0, asH2(S[2 * nb]));     x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
          }
          if constexpr (APPROX) {
            if (isFirst || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
              __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
              both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
              both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
              if (!isFirst) both = __hmax2_nan(both, peaks);
              const float2 nf = __half22float2(both);
              const bool emptyX = (nf.x == -INFINITY), emptyY = (nf.y == -INFINITY);
              const bool badX = !emptyX && !(nf.x >= -1024.f && nf.x <= 1024.f);
              const bool badY = !emptyY && !(nf.y >= -1024.f && nf.y <= 1024.f);
              if (badX) ovfBad |= 0x00008000u;
              if (badY) ovfBad |= 0x80000000u;
              const uint32_t rawB = foldB192s(asU32(both));
              const uint32_t newB = ((emptyX || badX) ? 0u : (rawB & 0xffffu))
                                  | ((emptyY || badY) ? 0u : (rawB & 0xffff0000u));
              if (!isFirst) {
                const float2 of = __half22float2(peaks);
                const float2 ob = __half22float2(asH2(bFold));
                const float2 nb = __half22float2(asH2(newB));
                const float scX = (of.x == -INFINITY || emptyX || badX) ? 0.f : exp2f((nb.x - ob.x) * 524288.f);
                const float scY = (of.y == -INFINITY || emptyY || badY) ? 0.f : exp2f((nb.y - ob.y) * 524288.f);
                const __half2 c0h = __float2half2_rn(scX), c1h = __float2half2_rn(scY);
#pragma unroll
                for (int et = 0; et < 4; ++et) {
                  o[2 * et]     = asU32(__hmul2(asH2(o[2 * et]), c0h));
                  o[2 * et + 1] = asU32(__hmul2(asH2(o[2 * et + 1]), c1h));
                }
                l[0] = asU32(__hmul2(asH2(l[0]), c0h));
                l[1] = asU32(__hmul2(asH2(l[1]), c1h));
              }
              threshold = __halves2half2(emptyX ? __float2half_rn(-INFINITY) : __float2half_rd(nf.x + 7.0f),
                                         emptyY ? __float2half_rn(-INFINITY) : __float2half_rd(nf.y + 7.0f));
              peaks = both;
              bFold = newB;
            }
            const uint32_t b0 = asU32(__low2half2(asH2(bFold)));
            const uint32_t b1 = asU32(__high2half2(asH2(bFold)));
#pragma unroll
            for (int kk = 0; kk < N / 16; ++kk) {
              S[4 * kk + 0] = ex2h2Fold192s(S[4 * kk + 0], b0);
              S[4 * kk + 2] = ex2h2Fold192s(S[4 * kk + 2], b0);
              S[4 * kk + 1] = ex2h2Fold192s(S[4 * kk + 1], b1);
              S[4 * kk + 3] = ex2h2Fold192s(S[4 * kk + 3], b1);
            }
          } else {
            const uint32_t over = __hgt2_mask(x0, __low2half2(threshold)) | __hgt2_mask(x1, __high2half2(threshold));
            if (isFirst || __any_sync(~0u, over)) {
              __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
              both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
              both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
              both = __hmax2(both, peaks);
              const float2 nf = __half22float2(both);
              if (!isFirst) {
                const float2 of = __half22float2(peaks);
                const __half2 c0h = __float2half2_rn(exp2f(of.x - nf.x)), c1h = __float2half2_rn(exp2f(of.y - nf.y));
#pragma unroll
                for (int et = 0; et < 4; ++et) {
                  o[2 * et]     = asU32(__hmul2(asH2(o[2 * et]), c0h));
                  o[2 * et + 1] = asU32(__hmul2(asH2(o[2 * et + 1]), c1h));
                }
                l[0] = asU32(__hmul2(asH2(l[0]), c0h));
                l[1] = asU32(__hmul2(asH2(l[1]), c1h));
              }
              threshold = __halves2half2(__float2half_rd(nf.x + 8.5f), __float2half_rd(nf.y + 8.5f));
              peaks = both;
            }
            const __half2 p0 = __low2half2(peaks), p1 = __high2half2(peaks);
#pragma unroll
            for (int nb = 0; nb < N / 8; ++nb) {
              S[2 * nb]     = ex2h2(asU32(__hsub2(asH2(S[2 * nb]), p0)));
              S[2 * nb + 1] = ex2h2(asU32(__hsub2(asH2(S[2 * nb + 1]), p1)));
            }
          }
          warpPV16_H<N>(o, l, S, vAddr, *reinterpret_cast<const uint32_t*>(smem + oOnes), lane);
        };

#pragma unroll 1
        for (int t = 0; t < 6; ++t) stepTile(t, std::integral_constant<int, 64>{}, t == 0, std::false_type{});
        stepTile(6, std::integral_constant<int, 16>{}, false, std::true_type{});

        const int rg = item / heads, h = item - rg * heads;
        const int row = rg * 2 + (((tid >> 5) & 3) - 1);
        const int g = lane >> 2, tig = lane & 3;
        const float inv0 = 1.f / __low2float(asH2(l[0]));
        const float inv1 = 1.f / __low2float(asH2(l[1]));
        uint32_t bad = 0u;
#pragma unroll
        for (int side = 0; side < 2; ++side) {
          const float inv = side ? inv1 : inv0;
          const int i = 384 + side * 8 + g;
          uint32_t r[4];
#pragma unroll
          for (int et = 0; et < 4; ++et) {
            const float2 fv = __half22float2(asH2(o[2 * et + side]));
            r[et] = pack2(fv.x * inv, fv.y * inv);
          }
          const uint32_t s01 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[0] : r[1], 1);
          const uint32_t s23 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[2] : r[3], 1);
          const uint32_t p0 = (tig & 1) ? s01 : r[0], p1 = (tig & 1) ? r[1] : s01;
          const uint32_t q0v = (tig & 1) ? s23 : r[2], q1v = (tig & 1) ? r[3] : s23;
          const uint32_t u0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p0 : q0v, 2);
          const uint32_t u1 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p1 : q1v, 2);
          if (i < n) {
            const uint4 out4 = (tig & 2) ? make_uint4(u0, u1, q0v, q1v) : make_uint4(p0, p1, u0, u1);
            *reinterpret_cast<uint4*>(reinterpret_cast<half*>(p.out) + (size_t)row * p.outRowStride
                                      + (size_t)i * p.outPosStride + h * 32 + tig * 8) = out4;
            const uint32_t ss = h2MaxNanAbs(h2MaxNanAbs(h2MaxNanAbs(r[0], r[1]), h2MaxNanAbs(r[2], r[3])), l[side]);
            bad |= expCarry2K(ss);
            if constexpr (APPROX) {
              if (!isfinite(inv) || (ovfBad & (side ? 0x80000000u : 0x00008000u))) { bad |= 0x80008000u; }
            }
          }
        }
        if ((bad & 0x80008000u) && p.pvOvf) { atomicExch(p.pvOvf, 1u); }
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      __syncwarp();
      if (lane == 0) barArriveU(barBase + B_TE);
      ++tk;
    }
    return;
  }

  // ---- 4 Consumer WGs (wg = 0..3): exact keepKVHaccSplitK body for qr = qr0 .. qr1 - 1 (QROUNDS = 3) ----
  asm volatile("setmaxnreg.inc.sync.aligned.u32 104;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 15), bkb = lane >> 4;
  const uint32_t bRowOff = smBase + oBias + (uint32_t)wq * BIAS_B + (uint32_t)brow * 128u;
  const uint32_t qAddrBase = __shfl_sync(~0u, smBase + oQ + (uint32_t)wg * Q_B, 0);
  const uint32_t k0Addr = __shfl_sync(~0u, smBase + (uint32_t)wr * kvRowBytes, 0);
  const uint32_t v0Addr = k0Addr + K_B;
  const uint32_t kd0Lo = (uint32_t)desc64(k0Addr);
  const uint32_t startBaseV = __shfl_sync(~0u, (v0Addr >> 4) + ((smBase + oOnes - v0Addr) << 12), 0);
  const uint32_t startStepV = ((uint32_t)KV_B >> 4) - ((uint32_t)KV_B << 12);
  constexpr uint64_t KD_HI = ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);

  uint32_t u = 0, qk = 0;
  for (int k = 0; k < nTasks; ++k) {
    int item, qr0, qr1;
    taskBounds(k, item, qr0, qr1);
    const int rg = item / heads, h = item - rg * heads;
    const int row = rg * 2 + wr;
    const bool liveRow = (row < p.rows);

    for (int qr = qr0; qr < qr1; ++qr, ++qk) {
      const int qt = qr * 2 + wq;
      const int q0 = qt * BQ;

      barWaitU(barBase + B_QF, (uint32_t)(qk & 1u));
      uint32_t qa[2][4];
      {
        const int rr = warp * 16 + (lane & 15);
        const int sw = (rr >> 1) & 3;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          uint32_t v[4];
          ldsm4x(v, qAddrBase + (uint32_t)(rr * 64 + 16 * ((ks * 2 + (lane >> 4)) ^ sw)));
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            float2 f = __half22float2(asH2(v[j]));
            if (p.qBias) {
              const int e = ks * 16 + tig * 2 + (j >= 2 ? 8 : 0);
              f.x += p.qBias[h * D + e]; f.y += p.qBias[h * D + e + 1];
            }
            qa[ks][j] = pack2(f.x * qs, f.y * qs);
          }
        }
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      __syncwarp();
      if (lane == 0) barArriveU(barBase + B_QE);

      uint32_t o[8] = {}, l[2] = {};
      __half2 peaks = __float2half2_rn(-65504.f), threshold = __float2half2_rn(-65504.f);
      uint32_t bFold = 0u, ovfBad = 0u;

      auto loadQK = [&](int t, int s, uint32_t ph, uint32_t (&S)[16], auto nTag, auto lastTag) __attribute__((always_inline)) {
        constexpr int N = decltype(nTag)::value;
        constexpr bool IS_LAST = decltype(lastTag)::value;
        barWaitU(barBase + (uint32_t)s * 8u, ph);
        if constexpr (IS_LAST) {
          if (qr == 0 && lane == 0) barArriveU(barBase + B_KVR);
        }
        const uint32_t bStg = bRowOff + (uint32_t)s * (uint32_t)(2 * BIAS_B);
        uint32_t r4[4];
        ldsm4x(r4, bStg + (((uint32_t)(0 + bkb) ^ ((uint32_t)brow & 7u)) << 4)); S[0] = r4[0]; S[1] = r4[1]; S[2] = r4[2]; S[3] = r4[3];
        if constexpr (N >= 32) { ldsm4x(r4, bStg + (((uint32_t)(2 + bkb) ^ ((uint32_t)brow & 7u)) << 4)); S[4] = r4[0]; S[5] = r4[1]; S[6] = r4[2]; S[7] = r4[3]; }
        if constexpr (N >= 48) { ldsm4x(r4, bStg + (((uint32_t)(4 + bkb) ^ ((uint32_t)brow & 7u)) << 4)); S[8] = r4[0]; S[9] = r4[1]; S[10] = r4[2]; S[11] = r4[3]; }
        if constexpr (N >= 64) { ldsm4x(r4, bStg + (((uint32_t)(6 + bkb) ^ ((uint32_t)brow & 7u)) << 4)); S[12] = r4[0]; S[13] = r4[1]; S[14] = r4[2]; S[15] = r4[3]; }
        if constexpr (IS_LAST) {
          const int baseJ = t * BK + 2 * tig;
#pragma unroll
          for (int nb = 0; nb < 2; ++nb) {
            const int j = baseJ + nb * 8;
            if (j + 1 >= n) {
              if (j >= n) { S[2 * nb] = 0xfc00fc00u; S[2 * nb + 1] = 0xfc00fc00u; }
              else { S[2 * nb] = (S[2 * nb] & 0xffffu) | 0xfc000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
            }
          }
        }
        fenceR(S); wgFence();
        const uint32_t kdLo = kd0Lo + (uint32_t)t * (KV_B >> 4);
        const uint64_t kd0 = KD_HI | (uint64_t)kdLo;
        const uint64_t kd1 = KD_HI | (uint64_t)(kdLo + 2u);
        if constexpr (N == 16) { mmaSTail(reinterpret_cast<uint32_t (&)[4]>(S), qa[0], kd0); mmaSTail(reinterpret_cast<uint32_t (&)[4]>(S), qa[1], kd1); }
        else                   { mmaS(S, qa[0], kd0); mmaS(S, qa[1], kd1); }
        wgCommit();
      };

      auto softmaxPV = [&](int t, uint32_t (&S)[16], auto nTag, auto firstTag) __attribute__((always_inline)) {
        constexpr int N = decltype(nTag)::value;
        constexpr bool IS_FIRST = decltype(firstTag)::value;
        __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
        for (int nb = 1; nb < N / 8; ++nb) {
          if constexpr (APPROX) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
          else                  { x0 = __hmax2(x0, asH2(S[2 * nb]));     x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
        }
        if constexpr (APPROX) {
          if (IS_FIRST || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
            __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
            both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
            both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
            if constexpr (!IS_FIRST) both = __hmax2_nan(both, peaks);
            const float2 nf = __half22float2(both);
            const bool emptyX = (nf.x == -INFINITY), emptyY = (nf.y == -INFINITY);
            const bool badX = !emptyX && !(nf.x >= -1024.f && nf.x <= 1024.f);
            const bool badY = !emptyY && !(nf.y >= -1024.f && nf.y <= 1024.f);
            if (badX) ovfBad |= 0x00008000u;
            if (badY) ovfBad |= 0x80000000u;
            const uint32_t rawB = foldB192s(asU32(both));
            const uint32_t newB = ((emptyX || badX) ? 0u : (rawB & 0xffffu))
                                | ((emptyY || badY) ? 0u : (rawB & 0xffff0000u));
            if constexpr (!IS_FIRST) {
              const float2 of = __half22float2(peaks);
              const float2 ob = __half22float2(asH2(bFold));
              const float2 nb = __half22float2(asH2(newB));
              const float scX = (of.x == -INFINITY || emptyX || badX) ? 0.f : exp2f((nb.x - ob.x) * 524288.f);
              const float scY = (of.y == -INFINITY || emptyY || badY) ? 0.f : exp2f((nb.y - ob.y) * 524288.f);
              const __half2 c0h = __float2half2_rn(scX), c1h = __float2half2_rn(scY);
#pragma unroll
              for (int et = 0; et < 4; ++et) {
                o[2 * et]     = asU32(__hmul2(asH2(o[2 * et]), c0h));
                o[2 * et + 1] = asU32(__hmul2(asH2(o[2 * et + 1]), c1h));
              }
              l[0] = asU32(__hmul2(asH2(l[0]), c0h));
              l[1] = asU32(__hmul2(asH2(l[1]), c1h));
            }
            threshold = __halves2half2(emptyX ? __float2half_rn(-INFINITY) : __float2half_rd(nf.x + 7.0f),
                                       emptyY ? __float2half_rn(-INFINITY) : __float2half_rd(nf.y + 7.0f));
            peaks = both;
            bFold = newB;
          }
          const uint32_t b0 = asU32(__low2half2(asH2(bFold)));
          const uint32_t b1 = asU32(__high2half2(asH2(bFold)));
          const uint32_t start = startBaseV + (uint32_t)t * startStepV;
          fenceR(o); fenceR(l);
#pragma unroll
          for (int kk = 0; kk < N / 16; ++kk) {
            S[4 * kk + 0] = ex2h2Fold192s(S[4 * kk + 0], b0);
            S[4 * kk + 2] = ex2h2Fold192s(S[4 * kk + 2], b0);
            S[4 * kk + 1] = ex2h2Fold192s(S[4 * kk + 1], b1);
            S[4 * kk + 3] = ex2h2Fold192s(S[4 * kk + 3], b1);
            asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
          }
          wgFence();
#pragma unroll
          for (int kk = 0; kk < N / 16; ++kk) {
            const uint64_t vd = (2ull << 62) | (32ull << 32) | (start + (uint32_t)kk * (64u - (64u << 16)));
            mmaOL_HK(l, o, S + 4 * kk, vd);
          }
          wgCommit();
          return;
        }
        const uint32_t over = __hgt2_mask(x0, __low2half2(threshold)) | __hgt2_mask(x1, __high2half2(threshold));
        if (IS_FIRST || __any_sync(~0u, over)) {
          __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
          both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
          both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
          both = __hmax2(both, peaks);
          const float2 nf = __half22float2(both);
          if constexpr (!IS_FIRST) {
            const float2 of = __half22float2(peaks);
            const __half2 c0h = __float2half2_rn(exp2f(of.x - nf.x)), c1h = __float2half2_rn(exp2f(of.y - nf.y));
#pragma unroll
            for (int et = 0; et < 4; ++et) {
              o[2 * et]     = asU32(__hmul2(asH2(o[2 * et]), c0h));
              o[2 * et + 1] = asU32(__hmul2(asH2(o[2 * et + 1]), c1h));
            }
            l[0] = asU32(__hmul2(asH2(l[0]), c0h));
            l[1] = asU32(__hmul2(asH2(l[1]), c1h));
          }
          threshold = __halves2half2(__float2half_rd(nf.x + 8.5f), __float2half_rd(nf.y + 8.5f));
          peaks = both;
        }
        const __half2 p0 = __low2half2(peaks), p1 = __high2half2(peaks);
        const uint32_t start = startBaseV + (uint32_t)t * startStepV;
        fenceR(o); fenceR(l);
#pragma unroll
        for (int kk = 0; kk < N / 16; ++kk) {
          S[4 * kk + 0] = evalExpH2<0, 0, 0>(asU32(__hsub2(asH2(S[4 * kk + 0]), p0)));
          S[4 * kk + 2] = evalExpH2<0, 0, 2>(asU32(__hsub2(asH2(S[4 * kk + 2]), p0)));
          S[4 * kk + 1] = evalExpH2<0, 0, 1>(asU32(__hsub2(asH2(S[4 * kk + 1]), p1)));
          S[4 * kk + 3] = evalExpH2<0, 0, 3>(asU32(__hsub2(asH2(S[4 * kk + 3]), p1)));
          asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
          wgFence();
          const uint64_t vd = (2ull << 62) | (32ull << 32) | (start + (uint32_t)kk * (64u - (64u << 16)));
          mmaOL_HK(l, o, S + 4 * kk, vd);
        }
        wgCommit();
      };

      uint32_t S0[16], S1[16];
      loadQK(0, (int)(u & 3u), (uint32_t)((u >> 2) & 1u), S0, std::integral_constant<int, 64>{}, std::false_type{});
      wgWait0(); fenceR(S0); readsDone(); if (lane == 0) barArriveU(barBase + B_EMP + (u & 3u) * 8u); ++u;
      softmaxPV(0, S0, std::integral_constant<int, 64>{}, std::true_type{});
      loadQK(1, (int)(u & 3u), (uint32_t)((u >> 2) & 1u), S1, std::integral_constant<int, 64>{}, std::false_type{});
      wgWait0(); fenceR(S0); fenceR(S1); fenceR(o); fenceR(l); readsDone(); if (lane == 0) barArriveU(barBase + B_EMP + (u & 3u) * 8u); ++u;
#pragma unroll 1
      for (int t = 1; t < 5; t += 2) {
        softmaxPV(t, S1, std::integral_constant<int, 64>{}, std::false_type{});
        loadQK(t + 1, (int)(u & 3u), (uint32_t)((u >> 2) & 1u), S0, std::integral_constant<int, 64>{}, std::false_type{});
        wgWait0(); fenceR(S1); fenceR(S0); fenceR(o); fenceR(l); readsDone(); if (lane == 0) barArriveU(barBase + B_EMP + (u & 3u) * 8u); ++u;
        softmaxPV(t + 1, S0, std::integral_constant<int, 64>{}, std::false_type{});
        loadQK(t + 2, (int)(u & 3u), (uint32_t)((u >> 2) & 1u), S1, std::integral_constant<int, 64>{}, std::false_type{});
        wgWait0(); fenceR(S0); fenceR(S1); fenceR(o); fenceR(l); readsDone(); if (lane == 0) barArriveU(barBase + B_EMP + (u & 3u) * 8u); ++u;
      }
      softmaxPV(5, S1, std::integral_constant<int, 64>{}, std::false_type{});
      loadQK(6, (int)(u & 3u), (uint32_t)((u >> 2) & 1u), S0, std::integral_constant<int, 16>{}, std::true_type{});
      wgWait0(); fenceR(S1); fenceR(S0); fenceR(o); fenceR(l); readsDone(); if (lane == 0) barArriveU(barBase + B_EMP + (u & 3u) * 8u); ++u;
      softmaxPV(6, S0, std::integral_constant<int, 16>{}, std::false_type{});
      wgWait0(); fenceR(S0); fenceR(o); fenceR(l);

      const float inv0 = 1.f / __low2float(asH2(l[0]));
      const float inv1 = 1.f / __low2float(asH2(l[1]));
      uint32_t bad = 0u;
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const float inv = side ? inv1 : inv0;
        const int i = q0 + warp * 16 + side * 8 + g;
        uint32_t r[4];
#pragma unroll
        for (int et = 0; et < 4; ++et) {
          const float2 fv = __half22float2(asH2(o[2 * et + side]));
          r[et] = pack2(fv.x * inv, fv.y * inv);
        }
        const uint32_t s01 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[0] : r[1], 1);
        const uint32_t s23 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[2] : r[3], 1);
        const uint32_t p0 = (tig & 1) ? s01 : r[0], p1 = (tig & 1) ? r[1] : s01;
        const uint32_t q0v = (tig & 1) ? s23 : r[2], q1v = (tig & 1) ? r[3] : s23;
        const uint32_t u0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p0 : q0v, 2);
        const uint32_t u1 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p1 : q1v, 2);
        if (liveRow && i < n) {
          const uint4 out4 = (tig & 2) ? make_uint4(u0, u1, q0v, q1v) : make_uint4(p0, p1, u0, u1);
          *reinterpret_cast<uint4*>(reinterpret_cast<half*>(p.out) + (size_t)row * p.outRowStride
                                    + (size_t)i * p.outPosStride + h * 32 + tig * 8) = out4;
          const uint32_t ss = h2MaxNanAbs(h2MaxNanAbs(h2MaxNanAbs(r[0], r[1]), h2MaxNanAbs(r[2], r[3])), l[side]);
          bad |= expCarry2K(ss);
          if constexpr (APPROX) {
            if (!isfinite(inv) || (ovfBad & (side ? 0x80000000u : 0x00008000u))) { bad |= 0x80008000u; }
          }
        }
      }
      if ((bad & 0x80008000u) && p.pvOvf) { atomicExch(p.pvOvf, 1u); }
    }
    if (lane == 0) barArriveU(barBase + B_KVE);
  }
#endif
}

#ifndef LF_FL_Q6FOLD
#define LF_FL_Q6FOLD 1
#endif

// (#678, WARP 533f28cf; #943, WARP 39a8d5b0; #959, WARP 295d65c2; #971, WARP 4ca4c0de): 385..400 16-bit oddQueries flash90K_q6Fold<2, NST>
#ifndef LF_Q6FOLD_C275
#define LF_Q6FOLD_C275 1
#endif
// (CL2 2-CTA multicast bias, 11/11/11 lockstep 1/3-split across 132 SMs, NST=5 KV ring + 4D TMA, static 96 regs, 0 spills).
// Folds the <=16-query singleton tail tile (q6) into idle producer warps 1 & 2 using exact mma.sync.m16n8k16.f16 QK +
// EF24 192s + warpPV16_H FP16 PV. Off: --define=LF_FL_Q6FOLD=0 / LF_Q6FOLD_NST5=0 / LF_Q6FOLD_TMA4=0
// LF_Q6FOLD_CEIL 1: whole-number peaks, as in WARP C334 and in our kernels for longer rows: cheaper rescales of the running half
// sums, and LF_Q6FOLD_TH of headroom instead of 7, so fewer (WARP has 9.5 with V / 256; every sum is still checked for overflow).
// LF_Q6FOLD_QT: the key tile after which the next queries are asked for
#ifndef LF_Q6FOLD_CEIL
#define LF_Q6FOLD_CEIL 1
#endif
#ifndef LF_Q6FOLD_TH
#define LF_Q6FOLD_TH 8.f
#endif
#ifndef LF_Q6FOLD_QT
#define LF_Q6FOLD_QT 3
#endif
#ifndef LF_Q6FOLD_NST5
#define LF_Q6FOLD_NST5 1
#endif
template <int NST_ = 5, bool E8_ = false>
struct LayQ6Fold {
  static constexpr int NST = NST_, R = 4, D = 32, TILES = 7;
  static constexpr int K_B = E8_ ? (BK * D) : (BK * D * 2); // 2,048 (E8) / 4,096 (F16)
  static constexpr int V_B = BK * D * 2;                     // 4,096
  static constexpr int KV_B = V_B;                           // 4,096 (kept for F16 callers)
  static constexpr int KV_ROW = K_B + V_B;                   // 6,144 (E8) / 8,192 (F16)
  static constexpr int STAGE_BYTES = 2 * KV_ROW;             // 12,288 (E8) / 16,384 (F16)
  static constexpr int BIAS_B = BQ * BK * 2;                 // 8,192
  static constexpr int BIAS6_B = 16 * BK * 2;                // 2,048
  static constexpr int Q_B = E8_ ? (BQ * D) : (BQ * D * 2);  // 2,048 (E8) / 4,096 (F16)
  static constexpr int Q6_B = E8_ ? (16 * D) : (16 * D * 2); //   512 (E8) / 1,024 (F16)
  static constexpr int O_BIAS = NST * STAGE_BYTES;           // 61,440 (E8) / 81,920 (F16, NST=5)
  static constexpr int O_B6   = O_BIAS + 14 * BIAS_B;        // 176,128 / 196,608
  static constexpr int O_ONES = O_B6 + TILES * BIAS6_B;      // 190,464 / 210,944
  static constexpr int O_Q    = O_ONES + 2048;               // 192,512 / 212,992
  static constexpr int O_Q6   = O_Q + R * Q_B;               // 200,704 / 229,376
  static constexpr int O_BARS = O_Q6 + 2 * Q6_B;             // 201,728 / 231,424
  static constexpr int BYTES  = O_BARS + 256;                // 201,984 / 231,680 <= 232,448
  static constexpr int THREADS = 640;
  static_assert(NST == 4 || NST == 5, "LayQ6Fold NST must be 4 or 5");
  static_assert(O_ONES < (1 << 18), "LayQ6Fold O_ONES must fit 14-bit WGMMA LDO");
  static_assert(BYTES <= 232448, "LayQ6Fold shared memory");
};

#if LF_Q8O8_16_FULL
// BIO-RAT / WARP #1122: direct-register unpack of 16x32 E4M3 ldsm4x -> 2x4 FP16 HGMMA_RS A-fragments (+0 B SMEM).
FL90_DEVI void unpackQ8Reg(const uint32_t (&q8)[4], uint32_t (&qReg)[2][4], int g, int tig) {
  const int srcLo = (g << 2) | (tig >> 1), srcHi = srcLo | 2;
  const bool hi16 = (tig & 1) != 0;
#pragma unroll
  for (int kq = 0; kq < 2; ++kq) {
    const uint32_t w0 = __shfl_sync(~0u, q8[2 * kq],     srcLo);
    const uint32_t w1 = __shfl_sync(~0u, q8[2 * kq + 1], srcLo);
    const uint32_t w2 = __shfl_sync(~0u, q8[2 * kq],     srcHi);
    const uint32_t w3 = __shfl_sync(~0u, q8[2 * kq + 1], srcHi);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(qReg[kq][0]) : "h"((uint16_t)(hi16 ? (w0 >> 16) : (w0 & 0xffffu))));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(qReg[kq][1]) : "h"((uint16_t)(hi16 ? (w1 >> 16) : (w1 & 0xffffu))));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(qReg[kq][2]) : "h"((uint16_t)(hi16 ? (w2 >> 16) : (w2 & 0xffffu))));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(qReg[kq][3]) : "h"((uint16_t)(hi16 ? (w3 >> 16) : (w3 & 0xffffu))));
  }
}
template <int Q6_MODE, int NST = 5, bool E8 = false, bool APPROX = true, bool Q8O8 = false>
#else
template <int Q6_MODE, int NST = 5, bool E8 = false, bool APPROX = true>
#endif
__global__ void __launch_bounds__(640, 1) flash90K_q6Fold(const __grid_constant__ KeepKvTailP p) {
#if LF_FL90 && defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using L = LayQ6Fold<NST, E8>;
  constexpr int R = L::R, D = L::D, TILES = L::TILES;
  constexpr int K_B = L::K_B, KV_ROW = L::KV_ROW, STAGE_BYTES = L::STAGE_BYTES;
  constexpr int Q_B = L::Q_B, Q6_B = L::Q6_B;
  constexpr int BIAS_B = L::BIAS_B, BIAS6_B = L::BIAS6_B;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full    = reinterpret_cast<uint64_t*>(smem + L::O_BARS);
  uint64_t* empty   = full + NST;
  uint64_t* qFull   = empty + NST;
  uint64_t* qEmpty  = qFull + 1;
  uint64_t* bBar    = qEmpty + 1;
  uint64_t* q6Full  = bBar + 1;
  uint64_t* q6Empty = q6Full + 1;
  uint64_t* q6SlotE = q6Empty + 1; // NST slots
  uint64_t* bBar0   = q6SlotE + NST; // (#959) t=0 bias barrier (21 barriers = 168 B <= 256 B)

  auto adv1 = [](int& s, uint32_t& ph) __attribute__((always_inline)) {
    ++s; if (s == NST) { s = 0; ph ^= 1u; }
  };
  auto adv7 = [](int& s, uint32_t& ph) __attribute__((always_inline)) {
    s += 7;
    if constexpr (NST == 4) { ph ^= (uint32_t)((s >> 2) & 1); s &= 3; }
    else { if (s >= 10) { s -= 10; } else { s -= 5; ph ^= 1u; } }
  };

  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3, n = p.n;
  const int Wd = 4 * D;
  const int P = (p.rows + 1) >> 1;

  auto decodeBid = [](int b, int& pg, int& hd, int& p0, int& nb) {
    if constexpr (Q6_MODE == 1) {
      if (b < 40)      { pg = 0; hd = b / 10; p0 = b % 10; nb = 10; }
      else if (b < 80) { pg = 1; hd = (b - 40) / 10; p0 = (b - 40) % 10; nb = 10; }
      else             { pg = 2; hd = (b - 80) / 13; p0 = (b - 80) % 13; nb = 13; }
    } else {
      const int grp = b / 11;
      pg = grp >> 2; hd = grp & 3; p0 = b % 11; nb = 11;
    }
  };
  int pairGroup, h, part0, nBlk;
  decodeBid((int)blockIdx.x, pairGroup, h, part0, nBlk);
  const int qt = pairGroup * 2;
  const bool ctaHasQ6 = (Q6_MODE == 2) || (pairGroup == 2);

  auto rowOf = [&](int kk) -> int {
    const int lin = kk * nBlk + part0;
    return (lin < P) ? (2 * lin) : -1;
  };
  auto doQ6At = [&](int kk) -> bool {
    if (!ctaHasQ6) return false;
    const int lin = kk * nBlk + part0;
    if (lin >= P) return false;
    return (Q6_MODE == 2) ? ((lin % 3) == pairGroup) : true;
  };

  if (tid == 0) {
    for (int s = 0; s < NST; ++s) {
      barInit(full + s, 1);
      barInit(empty + s, 4 * R);
      barInit(q6SlotE + s, 2);
    }
    barInit(qFull, 1); barInit(qEmpty, 4 * R); barInit(bBar, 1);
#if LF_Q6FOLD_C275
    barInit(bBar0, 1);
#endif
    barInit(q6Full, 1); barInit(q6Empty, 2);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#if LF_Q6FOLD_C275
    barExpect(bBar0, 2 * BIAS_B);
    barExpect(bBar, 12 * BIAS_B + (ctaHasQ6 ? TILES * BIAS6_B : 0));
#else
    barExpect(bBar, 14 * BIAS_B + (ctaHasQ6 ? TILES * BIAS6_B : 0));
#endif
  }
  {
    const uint32_t kSc = ((__float_as_uint(p.outSc) >> 23) - 127u) & 0x1fu;
    const uint32_t onesW = (0x3c00u - (kSc << 10)) * 0x00010001u;
    uint32_t* o = reinterpret_cast<uint32_t*>(smem + L::O_ONES);
    for (int i = tid; i < 512; i += L::THREADS) o[i] = onesW;
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  __syncthreads();
  asm volatile("barrier.cluster.arrive.release.aligned;\n barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  PDL_WAIT();
  PDL_TRIGGER();

  const float qs = p.scale * LOG2E;

  if (wg == R) {
    if (wiw == 0) {
      if (lane == 0) {
        int mp, mh, mp0, mnb;
        decodeBid((int)(blockIdx.x ^ 1u), mp, mh, mp0, mnb);
        const bool pairOk = (mp == pairGroup && mh == h);
        const int rank = (int)(blockIdx.x & 1u);
#if LF_Q6FOLD_C275
        // (#959) Issue t=0 bias (16 KiB) + Q(0) + KV(0,0) FIRST so consumers start k=0,t=0 while t=1..6 bias loads on bBar
        if (pairOk) {
          tma3Mcast(su(smem) + L::O_BIAS + (rank * TILES) * BIAS_B, &p.mb, bBar0, 0, (qt + rank) * BQ, h, 3u);
        } else {
          tma3(su(smem) + L::O_BIAS,                  &p.mb, bBar0, 0, qt * BQ,       h);
          tma3(su(smem) + L::O_BIAS + TILES * BIAS_B, &p.mb, bBar0, 0, (qt + 1) * BQ, h);
        }
#else
        if (pairOk) {
          for (int tq = 0; tq < 2; ++tq)
            for (int t = ((rank + tq * TILES) & 1); t < TILES; t += 2)
              tma3Mcast(su(smem) + L::O_BIAS + (tq * TILES + t) * BIAS_B, &p.mb, bBar, t * BK, (qt + tq) * BQ, h, 3u);
          if (ctaHasQ6) {
            for (int t = rank; t < TILES; t += 2)
              tma3Mcast(su(smem) + L::O_B6 + t * BIAS6_B, &p.mTBias, bBar, t * BK, 384, h, 3u);
          }
        } else {
          for (int tq = 0; tq < 2; ++tq)
            for (int t = 0; t < TILES; ++t)
              tma3(su(smem) + L::O_BIAS + (tq * TILES + t) * BIAS_B, &p.mb, bBar, t * BK, (qt + tq) * BQ, h);
          if (ctaHasQ6) {
            for (int t = 0; t < TILES; ++t)
              tma3(su(smem) + L::O_B6 + t * BIAS6_B, &p.mTBias, bBar, t * BK, 384, h);
          }
        }
#endif
        auto issueQ = [&](int kk) {
          const int r0 = rowOf(kk);
          if (r0 < 0) return;
          if (kk > 0) barWait(qEmpty, (kk - 1) & 1);
#if LF_Q8O8_16_FULL
          if constexpr (Q8O8 && !E8) {
            if (p.qBytes) {
              barExpect(qFull, R * 2048u);
              tma3(su(smem) + L::O_Q,            &p.mg, qFull, h * D, qt * BQ,       r0);
              tma3(su(smem) + L::O_Q + 2 * 2048u, &p.mg, qFull, h * D, (qt + 1) * BQ, r0);
              return;
            }
          }
#endif
          barExpect(qFull, R * Q_B);
          if constexpr (E8) {
#pragma unroll
            for (int r = 0; r < R; ++r)
              tma3(su(smem) + L::O_Q + r * Q_B, &p.mq8, qFull, h * D, (qt + (r >> 1)) * BQ, r0 + (r & 1));
          } else {
            if (p.bHint) {
              tma4(su(smem) + L::O_Q,           &p.mg, qFull, h * D, qt * BQ,       0, r0);
              tma4(su(smem) + L::O_Q + 2 * Q_B, &p.mg, qFull, h * D, (qt + 1) * BQ, 0, r0);
            } else {
#pragma unroll
              for (int r = 0; r < R; ++r)
                tma3(su(smem) + L::O_Q + r * Q_B, &p.mq, qFull, h * D, (qt + (r >> 1)) * BQ, r0 + (r & 1));
            }
          }
        };
        issueQ(0);
#if LF_Q6FOLD_C275
        auto issueBiasRest = [&]() {
          if (pairOk) {
            for (int tq = 0; tq < 2; ++tq)
              for (int t = 1 + ((rank + tq) & 1); t < TILES; t += 2)
                tma3Mcast(su(smem) + L::O_BIAS + (tq * TILES + t) * BIAS_B, &p.mb, bBar, t * BK, (qt + tq) * BQ, h, 3u);
            if (ctaHasQ6) {
              for (int t = rank; t < TILES; t += 2)
                tma3Mcast(su(smem) + L::O_B6 + t * BIAS6_B, &p.mTBias, bBar, t * BK, 384, h, 3u);
            }
          } else {
            for (int tq = 0; tq < 2; ++tq)
              for (int t = 1; t < TILES; ++t)
                tma3(su(smem) + L::O_BIAS + (tq * TILES + t) * BIAS_B, &p.mb, bBar, t * BK, (qt + tq) * BQ, h);
            if (ctaHasQ6) {
              for (int t = 0; t < TILES; ++t)
                tma3(su(smem) + L::O_B6 + t * BIAS6_B, &p.mTBias, bBar, t * BK, 384, h);
            }
          }
        };
#endif
        int pS = 0; uint32_t pPh = 0u, u6 = 0, q6SlotPh = 0u, q6SlotPend = 0u;
        bool wrapped = false;
#if LF_Q6FOLD_C275
        bool biasRestSent = false;
#endif
        for (int k = 0; ; ++k) {
          const int row0 = rowOf(k);
          if (row0 < 0) break;
          const bool need6 = doQ6At(k);
          if (need6) {
            if (u6 > 0) barWait(q6Empty, (u6 - 1) & 1);
#if LF_Q8O8_16_FULL
            if constexpr (Q8O8 && !E8) {
              if (p.qBytes) {
                barExpect(q6Full, 2 * 512u);
                tma3(su(smem) + L::O_Q6,        &p.mTQ, q6Full, h * D, 384, row0);
                tma3(su(smem) + L::O_Q6 + 512u, &p.mTQ, q6Full, h * D, 384, row0 + 1);
              } else {
                barExpect(q6Full, 2 * Q6_B);
                tma3(su(smem) + L::O_Q6,        &p.mTQ, q6Full, h * D, 384, row0);
                tma3(su(smem) + L::O_Q6 + Q6_B, &p.mTQ, q6Full, h * D, 384, row0 + 1);
              }
            } else
#endif
            {
            barExpect(q6Full, 2 * Q6_B);
            tma3(su(smem) + L::O_Q6,        &p.mTQ, q6Full, h * D, 384, row0);
            tma3(su(smem) + L::O_Q6 + Q6_B, &p.mTQ, q6Full, h * D, 384, row0 + 1);
            }
          }
#pragma unroll 1
          for (int t = 0; t < TILES; ++t) {
            const int s = pS;
            if (wrapped) barWait(empty + s, pPh ^ 1u);
            if ((q6SlotPend >> s) & 1u) {
              barWait(q6SlotE + s, (q6SlotPh >> s) & 1u);
              q6SlotPh ^= (1u << s);
              q6SlotPend &= ~(1u << s);
            }
            const uint32_t st = su(smem) + (uint32_t)s * STAGE_BYTES;
            barExpect(full + s, STAGE_BYTES);
            if constexpr (E8) {
#pragma unroll
              for (int r = 0; r < 2; ++r) {
                tma3(st + r * KV_ROW,       &p.mk8, full + s, 2 * Wd + h * D, t * BK, row0 + r);
                tma3(st + r * KV_ROW + K_B, &p.mq,  full + s, 2 * Wd + h * D, t * BK, row0 + r);
              }
            } else if (p.bHint) {
              tma4(st, &p.mq8, full + s, h * D, t * BK, 1, row0);
            } else {
#pragma unroll
              for (int r = 0; r < 2; ++r) {
                tma3(st + r * KV_ROW,       &p.mq, full + s, Wd + h * D,     t * BK, row0 + r);
                tma3(st + r * KV_ROW + K_B, &p.mq, full + s, 2 * Wd + h * D, t * BK, row0 + r);
              }
            }
#if LF_Q6FOLD_C275
            if (!biasRestSent) { issueBiasRest(); biasRestSent = true; }
#endif
            if (need6) q6SlotPend |= (1u << s);
            if (t == LF_Q6FOLD_QT) issueQ(k + 1);
            ++pS; if (pS == NST) { pS = 0; pPh ^= 1u; wrapped = true; }
          }
          if (need6) ++u6;
        }
#if LF_Q6FOLD_C275
        if (!biasRestSent) issueBiasRest();
#endif
      }
      return;
    }

    // ---- Helper Warps 1 & 2: exact shortQuery q6 (<=16 queries, EF24 192s + warpPV16 FP32 PV) ----
    if (!ctaHasQ6 || (wiw != 1 && wiw != 2)) return;
    const int wr = wiw - 1;
    barWait(bBar, 0);
    const int tailLive = n - (TILES - 1) * BK;
    if (tailLive < 16) {
      if (wiw == 1) {
        uint8_t* bt = smem + L::O_B6 + (TILES - 1) * BIAS6_B;
        for (int idx = lane; idx < 16 * 16; idx += 32) {
          const int r = idx >> 4, c = idx & 15;
          if (c >= tailLive) {
            const int sw = ((c >> 3) ^ (r & 7)) << 4;
            *reinterpret_cast<uint16_t*>(bt + r * 128 + sw + (c & 7) * 2) = 0xFC00u;
          }
        }
      }
      asm volatile("barrier.cta.sync 4, 64;\n" ::: "memory");
    }
    int hS = 0; uint32_t hPh = 0u, q6k = 0;
    for (int k = 0; ; ++k) {
      const int row0 = rowOf(k);
      if (row0 < 0) break;
      if (!doQ6At(k)) { adv7(hS, hPh); continue; }
      const bool live = (row0 + wr) < p.rows;
      barWait(q6Full, q6k & 1); ++q6k;
#if LF_Q8O8_16_FULL
      const uint32_t qBase = su(smem) + L::O_Q6 + (uint32_t)wr * ((Q8O8 && !E8 && p.qBytes) ? 512u : (uint32_t)Q6_B);
#else
      const uint32_t qBase = su(smem) + L::O_Q6 + (uint32_t)wr * (uint32_t)Q6_B;
#endif
      uint32_t qa[E8 ? 1 : 2][4];
      const int rr = lane & 15;
      if constexpr (E8) {
        const int sw = (rr >> 2) & 1;
        ldsm4x(qa[0], qBase + rr * 32u + ((((lane >> 4) ^ sw)) << 4));
      } else {
#if LF_Q8O8_16_FULL
        if constexpr (Q8O8) {
          if (p.qBytes) {
            const int sw = (rr >> 2) & 1;
            uint32_t q8[4];
            ldsm4x(q8, qBase + rr * 32u + ((((lane >> 4) ^ sw)) << 4));
            unpackQ8Reg(q8, qa, g, tig);
          } else {
            const int sw = (rr >> 1) & 3;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
              uint32_t v[4];
              ldsm4x(v, qBase + rr * 64u + (((ks * 2 + (lane >> 4)) ^ sw) << 4));
              if (p.qPre) {
                qa[ks][0] = v[0]; qa[ks][1] = v[1]; qa[ks][2] = v[2]; qa[ks][3] = v[3];
              } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                  float2 f = __half22float2(asH2(v[j]));
                  const int e = ks * 16 + tig * 2 + (j >= 2 ? 8 : 0);
                  if (p.qBias) { f.x += p.qBias[h * D + e]; f.y += p.qBias[h * D + e + 1]; }
                  qa[ks][j] = pack2(f.x * qs, f.y * qs);
                }
              }
            }
          }
        } else
#endif
        {
        const int sw = (rr >> 1) & 3;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          uint32_t v[4];
          ldsm4x(v, qBase + rr * 64u + (((ks * 2 + (lane >> 4)) ^ sw) << 4));
          if (p.qPre) {
            qa[ks][0] = v[0]; qa[ks][1] = v[1]; qa[ks][2] = v[2]; qa[ks][3] = v[3];
          } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              float2 f = __half22float2(asH2(v[j]));
              const int e = ks * 16 + tig * 2 + (j >= 2 ? 8 : 0);
              if (p.qBias) { f.x += p.qBias[h * D + e]; f.y += p.qBias[h * D + e + 1]; }
              qa[ks][j] = pack2(f.x * qs, f.y * qs);
            }
          }
        }
        }
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      __syncwarp();
      if (lane == 0) barArrive(q6Empty);

      uint32_t o6[8] = {}, l6[2] = {};
      constexpr bool CEIL = LF_Q6FOLD_CEIL && APPROX;
      __half2 peaks = __float2half2_rn(-65504.f), threshold = __float2half2_rn(-65504.f);
      uint32_t bFold = 0u, ovfBad = 0u;
      const uint32_t onesW6 = *reinterpret_cast<const uint32_t*>(smem + L::O_ONES);

      auto doQ6Step = [&](int t, auto nTag) {
        constexpr int N = decltype(nTag)::value;
        const int s = hS;
        const uint32_t kS = su(smem) + (uint32_t)s * STAGE_BYTES + (uint32_t)wr * KV_ROW;
        const uint32_t vS = kS + K_B;
        const uint32_t bS = su(smem) + L::O_B6 + (uint32_t)t * BIAS6_B;

        uint32_t S[N / 4];
        const int br = (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
#pragma unroll
        for (int nb = 0; nb < N / 8; nb += 2) {
          uint32_t r4[4];
          ldsm4x(r4, bS + br * 128u + ((((nb + bkb) ^ (br & 7))) << 4));
          S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1];
          S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
        }
        barWait(full + s, hPh);
        const int kr4 = lane & 15, kk4 = (lane >> 4) & 1;
        if constexpr (E8) {
#pragma unroll
          for (int nb = 0; nb < N / 8; nb += 2) {
            const int kRow = nb * 8 + kr4, kSw = (kRow >> 2) & 1;
            uint32_t bk[4];
            ldsm4x(bk, kS + kRow * 32u + ((kk4 ^ kSw) << 4));
            auto mma8h = [](uint32_t& d0, uint32_t& d1, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
              asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                           : "+r"(d0), "+r"(d1) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            };
            mma8h(S[2 * nb],     S[2 * nb + 1], qa[0][0], qa[0][1], qa[0][2], qa[0][3], bk[0], bk[2]);
            mma8h(S[2 * nb + 2], S[2 * nb + 3], qa[0][0], qa[0][1], qa[0][2], qa[0][3], bk[1], bk[3]);
          }
        } else {
#pragma unroll
          for (int nb = 0; nb < N / 8; nb += 2) {
            const int kRow = nb * 8 + kr4, kSw = (kRow >> 1) & 3;
            uint32_t bk0[4], bk1[4];
            ldsm4x(bk0, kS + kRow * 64u + ((kk4 ^ kSw) << 4));
            ldsm4x(bk1, kS + kRow * 64u + (((2 + kk4) ^ kSw) << 4));
            auto mma16h = [](uint32_t& d0, uint32_t& d1, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
              asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                           : "+r"(d0), "+r"(d1) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            };
            mma16h(S[2 * nb],     S[2 * nb + 1], qa[0][0], qa[0][1], qa[0][2], qa[0][3], bk0[0], bk0[2]);
            mma16h(S[2 * nb],     S[2 * nb + 1], qa[1][0], qa[1][1], qa[1][2], qa[1][3], bk1[0], bk1[2]);
            mma16h(S[2 * nb + 2], S[2 * nb + 3], qa[0][0], qa[0][1], qa[0][2], qa[0][3], bk0[1], bk0[3]);
            mma16h(S[2 * nb + 2], S[2 * nb + 3], qa[1][0], qa[1][1], qa[1][2], qa[1][3], bk1[1], bk1[3]);
          }
        }
        __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
        for (int nb = 1; nb < N / 8; ++nb) {
          if constexpr (APPROX) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
          else                  { x0 = __hmax2(x0, asH2(S[2 * nb]));     x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
        }
        if constexpr (APPROX) {
          if (t == 0 || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
            __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
            both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
            both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
            if constexpr (CEIL) {
              const __half2 kOff = __float2half2_rn(LF_Q6FOLD_TH), kLow = __float2half2_rn(-1025.f);
              __half2 cOld = kLow;
              if (t > 0) { cOld = __hsub2(threshold, kOff); both = __hmax2_nan(both, cOld); }
              const float2 nf = __half22float2(both);
              if ((nf.x != -INFINITY) && !(nf.x >= -1024.f && nf.x <= 1000.f)) ovfBad |= 0x00008000u;
              if ((nf.y != -INFINITY) && !(nf.y >= -1024.f && nf.y <= 1000.f)) ovfBad |= 0x80000000u;
              const __half2 cNew = __floats2half2_rn(ceilf(nf.x), ceilf(nf.y));
              if (t > 0) {
                uint32_t sc;      // 2^(old - new) in halves
                asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc)
                    : "r"(asU32(__hsub2(__hmax2(cOld, kLow), __hmax2(cNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
                asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
                const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
                const __half2 c0h = __low2half2(sch), c1h = __high2half2(sch);
#pragma unroll
                for (int et = 0; et < 4; ++et) {
                  o6[2 * et]     = asU32(__hmul2(asH2(o6[2 * et]), c0h));
                  o6[2 * et + 1] = asU32(__hmul2(asH2(o6[2 * et + 1]), c1h));
                }
                l6[0] = asU32(__hmul2(asH2(l6[0]), c0h));
                l6[1] = asU32(__hmul2(asH2(l6[1]), c1h));
              }
              threshold = __hadd2(cNew, kOff);
              bFold = foldB192s(asU32(__hmax2(cNew, kLow)));
              peaks = cNew;
            } else {
            if (t > 0) both = __hmax2_nan(both, peaks);
            const float2 nf = __half22float2(both);
            const bool emptyX = (nf.x == -INFINITY), emptyY = (nf.y == -INFINITY);
            const bool badX = !emptyX && !(nf.x >= -1024.f && nf.x <= 1024.f);
            const bool badY = !emptyY && !(nf.y >= -1024.f && nf.y <= 1024.f);
            if (badX) ovfBad |= 0x00008000u;
            if (badY) ovfBad |= 0x80000000u;
            const uint32_t rawB = foldB192s(asU32(both));
            const uint32_t newB = ((emptyX || badX) ? 0u : (rawB & 0xffffu))
                                | ((emptyY || badY) ? 0u : (rawB & 0xffff0000u));
            if (t > 0) {
              const float2 of = __half22float2(peaks);
              const float2 ob = __half22float2(asH2(bFold));
              const float2 nb = __half22float2(asH2(newB));
              const float scX = (of.x == -INFINITY || emptyX || badX) ? 0.f : exp2f((nb.x - ob.x) * 524288.f);
              const float scY = (of.y == -INFINITY || emptyY || badY) ? 0.f : exp2f((nb.y - ob.y) * 524288.f);
              const __half2 c0h = __float2half2_rn(scX), c1h = __float2half2_rn(scY);
#pragma unroll
              for (int et = 0; et < 4; ++et) {
                o6[2 * et]     = asU32(__hmul2(asH2(o6[2 * et]), c0h));
                o6[2 * et + 1] = asU32(__hmul2(asH2(o6[2 * et + 1]), c1h));
              }
              l6[0] = asU32(__hmul2(asH2(l6[0]), c0h));
              l6[1] = asU32(__hmul2(asH2(l6[1]), c1h));
            }
            threshold = __halves2half2(emptyX ? __float2half_rn(-INFINITY) : __float2half_rd(nf.x + 7.0f),
                                       emptyY ? __float2half_rn(-INFINITY) : __float2half_rd(nf.y + 7.0f));
            peaks = both;
            bFold = newB;
            }
          }
          const uint32_t b0 = asU32(__low2half2(asH2(bFold))), b1 = asU32(__high2half2(asH2(bFold)));
#pragma unroll
          for (int nb = 0; nb < N / 8; ++nb) {
            S[2 * nb]     = ex2h2Fold192s(S[2 * nb],     b0);
            S[2 * nb + 1] = ex2h2Fold192s(S[2 * nb + 1], b1);
          }
        } else {
          if (t == 0 || __any_sync(~0u, __hgt2_mask(x0, __low2half2(threshold)) | __hgt2_mask(x1, __high2half2(threshold)))) {
            __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
            both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
            both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
            both = __hmax2(both, peaks);
            const float2 nf = __half22float2(both);
            if (t > 0) {
              const float2 of = __half22float2(peaks);
              const __half2 c0h = __float2half2_rn(exp2f(of.x - nf.x)), c1h = __float2half2_rn(exp2f(of.y - nf.y));
#pragma unroll
              for (int et = 0; et < 4; ++et) {
                o6[2 * et]     = asU32(__hmul2(asH2(o6[2 * et]), c0h));
                o6[2 * et + 1] = asU32(__hmul2(asH2(o6[2 * et + 1]), c1h));
              }
              l6[0] = asU32(__hmul2(asH2(l6[0]), c0h));
              l6[1] = asU32(__hmul2(asH2(l6[1]), c1h));
            }
            threshold = __halves2half2(__float2half_rd(nf.x + 8.5f), __float2half_rd(nf.y + 8.5f));
            peaks = both;
          }
          const __half2 p0 = __low2half2(peaks), p1 = __high2half2(peaks);
#pragma unroll
          for (int nb = 0; nb < N / 8; ++nb) {
            S[2 * nb]     = ex2h2(asU32(__hsub2(asH2(S[2 * nb]), p0)));
            S[2 * nb + 1] = ex2h2(asU32(__hsub2(asH2(S[2 * nb + 1]), p1)));
          }
        }
        warpPV16_H<N>(o6, l6, S, vS, onesW6, lane);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncwarp();
        if (lane == 0) barArrive(q6SlotE + s);
        adv1(hS, hPh);
      };
#pragma unroll 1
      for (int t = 0; t < TILES - 1; ++t) doQ6Step(t, std::integral_constant<int, BK>{});
      doQ6Step(TILES - 1, std::integral_constant<int, 16>{});

      const int i0 = 384 + g, i1 = i0 + 8;
      if (live && p.pvOvf && ((i0 < n && (ovfBad & 0x00008000u)) || (i1 < n && (ovfBad & 0x80000000u))))
        atomicExch(p.pvOvf, 1u);
      const float inv0 = 1.f / __low2float(asH2(l6[0]));
      const float inv1 = 1.f / __low2float(asH2(l6[1]));
      uint32_t hBad6 = 0u;
#if LF_Q8O8_16_FULL && LF_FL16C_LEAN
      if constexpr (Q8O8 && !E8) {
        if (p.out8) {
          const size_t oPsC6 = p.outPosStride;
          const size_t oOffC6 = (size_t)(row0 + wr) * p.outRowStride
                              + (size_t)(384 + g) * oPsC6 + h * D + ((tig & 1) * 2 + (tig >> 1)) * 8;
#pragma unroll
          for (int side = 0; side < 2; ++side) {
            const float inv = side ? inv1 : inv0;
            const int i = 384 + side * 8 + g;
            const bool okC = live && i < n;
            uint32_t r[4];
#pragma unroll
            for (int e4 = 0; e4 < 4; ++e4) {
              const float2 fv = __half22float2(asH2(o6[2 * e4 + side]));
              r[e4] = pack2(fv.x * inv, fv.y * inv);
            }
            const uint32_t bd = expCarry2K(l6[side]) | expCarry2K(r[0]) | expCarry2K(r[1]) | expCarry2K(r[2]) | expCarry2K(r[3]);
            hBad6 |= okC ? bd : 0u;
            uint16_t b[4];
#pragma unroll
            for (int e4 = 0; e4 < 4; ++e4) asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(b[e4]) : "r"(r[e4]));
            const uint32_t A = (uint32_t)b[0] | ((uint32_t)b[1] << 16);
            const uint32_t B = (uint32_t)b[2] | ((uint32_t)b[3] << 16);
            const uint32_t K = (tig & 1) ? B : A;
            const uint32_t S = __shfl_xor_sync(0xffffffffu, (tig & 1) ? A : B, 1);
            const uint2 out8 = (tig & 1) ? make_uint2(S, K) : make_uint2(K, S);
            if (okC) *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(p.out) + (oOffC6 + (side ? (size_t)8 * oPsC6 : (size_t)0))) = out8;
          }
          if ((hBad6 & 0x80008000u) && p.pvOvf) atomicExch(p.pvOvf, 1u);
          continue;
        }
      }
#endif
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const float inv = side ? inv1 : inv0;
        const int i = 384 + side * 8 + g;
        uint32_t r[4];
        uint32_t m = expCarry2K(l6[side]);
#pragma unroll
        for (int e4 = 0; e4 < 4; ++e4) {
          const uint32_t hw = o6[2 * e4 + side];
          m |= expCarry2K(hw);
          const float2 fv = __half22float2(asH2(hw));
          r[e4] = pack2(fv.x * inv, fv.y * inv);
          if constexpr (!APPROX) m |= expCarry2K(r[e4]);
        }
        if (live && i < n && ((m & 0x80008000u) || !isfinite(inv))) hBad6 = 1u;
#if LF_Q8O8_16_FULL && !LF_FL16C_LEAN
        if constexpr (Q8O8 && !E8) {
          if (p.out8) {
            if (live && i < n && ((expCarry2K(r[0]) | expCarry2K(r[1]) | expCarry2K(r[2]) | expCarry2K(r[3])) & 0x80008000u)) hBad6 = 1u;
            uint16_t b[4];
#pragma unroll
            for (int e4 = 0; e4 < 4; ++e4) asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(b[e4]) : "r"(r[e4]));
            const uint32_t A = (uint32_t)b[0] | ((uint32_t)b[1] << 16);
            const uint32_t B = (uint32_t)b[2] | ((uint32_t)b[3] << 16);
            const uint32_t K = (tig & 1) ? B : A;
            const uint32_t S = __shfl_xor_sync(0xffffffffu, (tig & 1) ? A : B, 1);
            if (live && i < n) {
              const uint2 out8 = (tig & 1) ? make_uint2(S, K) : make_uint2(K, S);
              const int off8 = ((tig & 1) * 2 + (tig >> 1)) * 8;
              *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)(row0 + wr) * p.outRowStride
                                        + (size_t)i * p.outPosStride + h * D + off8) = out8;
            }
            continue;
          }
        }
#endif
        const uint32_t s01 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[0] : r[1], 1);
        const uint32_t s23 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[2] : r[3], 1);
        const uint32_t p0 = (tig & 1) ? s01 : r[0], p1 = (tig & 1) ? r[1] : s01;
        const uint32_t q0v = (tig & 1) ? s23 : r[2], q1v = (tig & 1) ? r[3] : s23;
        const uint32_t u0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p0 : q0v, 2);
        const uint32_t u1 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p1 : q1v, 2);
        if (live && i < n) {
          const uint4 out4 = (tig & 2) ? make_uint4(u0, u1, q0v, q1v) : make_uint4(p0, p1, u0, u1);
          *reinterpret_cast<uint4*>(reinterpret_cast<half*>(p.out) + (size_t)(row0 + wr) * p.outRowStride
                                    + (size_t)i * p.outPosStride + h * D + tig * 8) = out4;
        }
      }
      if (hBad6 && p.pvOvf) atomicExch(p.pvOvf, 1u);
    }
    return;
  }

  // ---- Consumer WGs 0..3: exact flash90K HACC_PV + PIPE + EREL + EF24 (static 96 regs, 0 setmaxnreg!) ----
  const int wr = wg & 1, wq = wg >> 1;
  const int brow = wiw * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
#if LF_Q6FOLD_C275
  uint32_t q6bOff[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    q6bOff[i] = (uint32_t)(brow * 128u + ((((2 * i + bkb) ^ (brow & 7))) << 4));
    asm volatile("" : "+r"(q6bOff[i]));
  }
#endif
  const uint32_t kvOff = __shfl_sync(~0u, (uint32_t)(wr * KV_ROW), 0);
  const uint32_t k0Stage = __shfl_sync(~0u, su(smem) + kvOff, 0);
  const uint32_t v0Stage = k0Stage + K_B;
  const uint32_t kd0Lo = E8 ? (uint32_t)desc32(k0Stage) : (uint32_t)desc64(k0Stage);
  const uint32_t startBaseS = __shfl_sync(~0u, pvJoinedStart<true>(v0Stage, su(smem + L::O_ONES)), 0);
  const uint32_t startStepS = ((uint32_t)STAGE_BYTES >> 4) - ((uint32_t)STAGE_BYTES << 12);

#if LF_Q6FOLD_C275
  barWait(bBar0, 0);
#else
  barWait(bBar, 0);
  {
    const int tailLive = n - (TILES - 1) * BK;
    if (tailLive < 16) {
#pragma unroll 1
      for (int tq = 0; tq < 2; ++tq) {
        uint8_t* bt = smem + L::O_BIAS + (tq * TILES + (TILES - 1)) * BIAS_B;
#pragma unroll 1
        for (int idx = tid; idx < BQ * 16; idx += R * 128) {
          const int r = idx >> 4, c = idx & 15;
          if (c >= tailLive) {
            const int sw = ((c >> 3) ^ (r & 7)) << 4;
            *reinterpret_cast<uint16_t*>(bt + r * 128 + sw + (c & 7) * 2) = 0xFC00u;
          }
        }
      }
      asm volatile("barrier.cta.sync 3, 512;\n" ::: "memory");
    }
  }
#endif

  int curS = 0; uint32_t curPh = 0u;
  for (int k = 0; ; ++k) {
    const int row0 = rowOf(k);
    if (row0 < 0) break;
    const int q0 = (qt + wq) * BQ;
    const bool live = (row0 + wr) < p.rows;
    barWait(qFull, k & 1);
#if LF_Q8O8_16_FULL
    const uint32_t qBase = su(smem) + L::O_Q + (uint32_t)wg * ((Q8O8 && !E8 && p.qBytes) ? 2048u : (uint32_t)Q_B);
#else
    const uint32_t qBase = su(smem) + L::O_Q + (uint32_t)wg * (uint32_t)Q_B;
#endif
    uint32_t qa[E8 ? 1 : 2][4];
    const int rr = wiw * 16 + (lane & 15);
    if constexpr (E8) {
      const int sw = (rr >> 2) & 1;
      ldsm4x(qa[0], qBase + rr * 32u + ((((lane >> 4) ^ sw)) << 4));
    } else {
#if LF_Q8O8_16_FULL
      if constexpr (Q8O8) {
        if (p.qBytes) {
          const int sw = (rr >> 2) & 1;
          uint32_t q8[4];
          ldsm4x(q8, qBase + rr * 32u + ((((lane >> 4) ^ sw)) << 4));
          unpackQ8Reg(q8, qa, g, tig);
        } else {
          const int sw = (rr >> 1) & 3;
#pragma unroll
          for (int ks = 0; ks < 2; ++ks) {
            uint32_t v[4];
            ldsm4x(v, qBase + rr * 64u + (((ks * 2 + (lane >> 4)) ^ sw) << 4));
            if (p.qPre) {
              qa[ks][0] = v[0]; qa[ks][1] = v[1]; qa[ks][2] = v[2]; qa[ks][3] = v[3];
            } else {
#pragma unroll
              for (int j = 0; j < 4; ++j) {
                float2 f = __half22float2(asH2(v[j]));
                const int e = ks * 16 + tig * 2 + (j >= 2 ? 8 : 0);
                if (p.qBias) { f.x += p.qBias[h * D + e]; f.y += p.qBias[h * D + e + 1]; }
                qa[ks][j] = pack2(f.x * qs, f.y * qs);
              }
            }
          }
        }
      } else
#endif
      {
      const int sw = (rr >> 1) & 3;
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t v[4];
        ldsm4x(v, qBase + rr * 64u + (((ks * 2 + (lane >> 4)) ^ sw) << 4));
        if (p.qPre) {
          qa[ks][0] = v[0]; qa[ks][1] = v[1]; qa[ks][2] = v[2]; qa[ks][3] = v[3];
        } else {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            float2 f = __half22float2(asH2(v[j]));
            const int e = ks * 16 + tig * 2 + (j >= 2 ? 8 : 0);
            if (p.qBias) { f.x += p.qBias[h * D + e]; f.y += p.qBias[h * D + e + 1]; }
            qa[ks][j] = pack2(f.x * qs, f.y * qs);
          }
        }
      }
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncwarp();
    if (lane == 0) barArrive(qEmpty);

    uint32_t oh[8] = {}, lh[2] = {};
    constexpr bool CEIL = LF_Q6FOLD_CEIL && APPROX;
    __half2 peaks = __float2half2_rn(-65504.f), threshold = __float2half2_rn(-65504.f);
    uint32_t bFold = 0u, ovfBad = 0u;
    auto fenceAcc = [&]() {
      asm volatile("" : "+r"(oh[0]), "+r"(oh[1]), "+r"(oh[2]), "+r"(oh[3]),
                        "+r"(oh[4]), "+r"(oh[5]), "+r"(oh[6]), "+r"(oh[7]),
                        "+r"(lh[0]), "+r"(lh[1]) :: "memory");
    };
    auto scaleAccH = [&](__half2 c0, __half2 c1) {
#pragma unroll
      for (int et = 0; et < 4; ++et) {
        oh[2 * et]     = asU32(__hmul2(asH2(oh[2 * et]), c0));
        oh[2 * et + 1] = asU32(__hmul2(asH2(oh[2 * et + 1]), c1));
      }
      lh[0] = asU32(__hmul2(asH2(lh[0]), c0));
      lh[1] = asU32(__hmul2(asH2(lh[1]), c1));
    };

    auto loadQK = [&](int t, int s, uint32_t phIn, auto& S, auto width) {
      constexpr int N = decltype(width)::value;
      const uint32_t bt = su(smem) + L::O_BIAS + (uint32_t)(wq * TILES + t) * BIAS_B;
#pragma unroll
      for (int nb = 0; nb < N / 8; nb += 2) {
        uint32_t r4[4];
#if LF_Q6FOLD_C275
        ldsm4x(r4, bt + q6bOff[nb >> 1]);
#else
        ldsm4x(r4, bt + brow * 128u + ((((nb + bkb) ^ (brow & 7))) << 4));
#endif
        S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
      }
      barWait(full + s, phIn & 1u);
      fenceR(S);
      wgFence();
      constexpr uint64_t KD_HI = E8 ? (((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62))
                                    : (((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62));
      const uint32_t kdLo = kd0Lo + (uint32_t)s * ((uint32_t)STAGE_BYTES >> 4);
      const uint64_t kd0 = KD_HI | (uint64_t)kdLo;
      if constexpr (E8) {
        if constexpr (N == 16) mmaS8Tail(S, qa[0], kd0);
        else                   mmaS8(S, qa[0], kd0);
      } else {
        const uint64_t kd1 = KD_HI | (uint64_t)(kdLo + 2u);
        if constexpr (N == 16) { mmaSTail(S, qa[0], kd0); mmaSTail(S, qa[1], kd1); }
        else                   { mmaS(S, qa[0], kd0);     mmaS(S, qa[1], kd1); }
      }
      wgCommit();
    };
    uint32_t carry[BK / 4];
    auto stepPipe = [&](int t, auto width, auto nextWidth, auto firstTag) {
      constexpr int N = decltype(width)::value;
      constexpr int N2 = decltype(nextWidth)::value;
      constexpr int FIRST_MODE = decltype(firstTag)::value;
      uint32_t S[N / 4];
#pragma unroll
      for (int i = 0; i < N / 4; ++i) S[i] = carry[i];
      const int s = curS;
      uint64_t* const relBar = empty + s;
      __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
      for (int nb = 1; nb < N / 8; ++nb) {
        if constexpr (APPROX) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
        else                  { x0 = __hmax2(x0, asH2(S[2 * nb]));     x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
      }
      if constexpr (APPROX) {
        if (FIRST_MODE == 1 || (FIRST_MODE == -1 && t == 0) || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
          __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
          both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
          both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
          if constexpr (CEIL) {
            const __half2 kOff = __float2half2_rn(LF_Q6FOLD_TH), kLow = __float2half2_rn(-1025.f);
            __half2 cOld = kLow;
            if (FIRST_MODE == 0 || (FIRST_MODE == -1 && t > 0)) { cOld = __hsub2(threshold, kOff); both = __hmax2_nan(both, cOld); }
            const float2 nf = __half22float2(both);
            if ((nf.x != -INFINITY) && !(nf.x >= -1024.f && nf.x <= 1000.f)) ovfBad |= 0x00008000u;
            if ((nf.y != -INFINITY) && !(nf.y >= -1024.f && nf.y <= 1000.f)) ovfBad |= 0x80000000u;
            const __half2 cNew = __floats2half2_rn(ceilf(nf.x), ceilf(nf.y));
            if (FIRST_MODE == 0 || (FIRST_MODE == -1 && t > 0)) {
              uint32_t sc;      // 2^(old - new) in halves
              asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc)
                  : "r"(asU32(__hsub2(__hmax2(cOld, kLow), __hmax2(cNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
              asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
              const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
              scaleAccH(__low2half2(sch), __high2half2(sch));
            }
            threshold = __hadd2(cNew, kOff);
            bFold = foldB192s(asU32(__hmax2(cNew, kLow)));
            peaks = cNew;
          } else {
          if constexpr (FIRST_MODE != 1) {
            if (FIRST_MODE == 0 || t > 0) both = __hmax2_nan(both, peaks);
          }
          const float2 nf = __half22float2(both);
          const bool emptyX = (nf.x == -INFINITY), emptyY = (nf.y == -INFINITY);
          const bool badX = !emptyX && !(nf.x >= -1024.f && nf.x <= 1024.f);
          const bool badY = !emptyY && !(nf.y >= -1024.f && nf.y <= 1024.f);
          if (badX) ovfBad |= 0x00008000u;
          if (badY) ovfBad |= 0x80000000u;
          const uint32_t rawB = foldB192s(asU32(both));
          const uint32_t newB = ((emptyX || badX) ? 0u : (rawB & 0xffffu))
                              | ((emptyY || badY) ? 0u : (rawB & 0xffff0000u));
          if constexpr (FIRST_MODE != 1) {
            if (FIRST_MODE == 0 || t > 0) {
              const float2 of = __half22float2(peaks);
              const float2 ob = __half22float2(asH2(bFold));
              const float2 nb = __half22float2(asH2(newB));
              const float scX = (of.x == -INFINITY || emptyX || badX) ? 0.f : exp2f((nb.x - ob.x) * 524288.f);
              const float scY = (of.y == -INFINITY || emptyY || badY) ? 0.f : exp2f((nb.y - ob.y) * 524288.f);
              scaleAccH(__float2half2_rn(scX), __float2half2_rn(scY));
            }
          }
          threshold = __halves2half2(emptyX ? __float2half_rn(-INFINITY) : __float2half_rd(nf.x + 7.0f),
                                     emptyY ? __float2half_rn(-INFINITY) : __float2half_rd(nf.y + 7.0f));
          peaks = both;
          bFold = newB;
          }
        }
      } else {
        if (FIRST_MODE == 1 || (FIRST_MODE == -1 && t == 0) || __any_sync(~0u, __hgt2_mask(x0, __low2half2(threshold)) | __hgt2_mask(x1, __high2half2(threshold)))) {
          __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
          both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
          both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
          both = __hmax2(both, peaks);
          const float2 nf = __half22float2(both);
          if constexpr (FIRST_MODE != 1) {
            if (FIRST_MODE == 0 || t > 0) {
              const float2 of = __half22float2(peaks);
              scaleAccH(__float2half2_rn(exp2f(of.x - nf.x)), __float2half2_rn(exp2f(of.y - nf.y)));
            }
          }
          threshold = __halves2half2(__float2half_rd(nf.x + 8.5f), __float2half_rd(nf.y + 8.5f));
          peaks = both;
        }
      }
      const uint32_t start = startBaseS + (uint32_t)s * startStepS;
#if LF_Q6FOLD_C275
      constexpr uint32_t VD_DN = (64u << 16) - 64u;
      const uint32_t vMin = (start - (uint32_t)(N / 16 - 1) * VD_DN) & 0x3fffffffu;
      const uint64_t vdMin = (2ull << 62) | (32ull << 32) | (uint64_t)vMin;
#endif
      fenceAcc();
      const uint32_t b0 = APPROX ? asU32(__low2half2(asH2(bFold))) : 0u;
      const uint32_t b1 = APPROX ? asU32(__high2half2(asH2(bFold))) : 0u;
      const __half2 p0 = __low2half2(peaks), p1 = __high2half2(peaks);
      (void)b0; (void)b1; (void)p0; (void)p1;
      auto doExpP = [&](auto kkTag) {
        constexpr int kk = decltype(kkTag)::value;
        if constexpr (APPROX) {
          S[4 * kk + 0] = ex2h2Fold192s(S[4 * kk + 0], b0);
          S[4 * kk + 2] = ex2h2Fold192s(S[4 * kk + 2], b0);
          S[4 * kk + 1] = ex2h2Fold192s(S[4 * kk + 1], b1);
          S[4 * kk + 3] = ex2h2Fold192s(S[4 * kk + 3], b1);
        } else {
          S[4 * kk + 0] = ex2h2(asU32(__hsub2(asH2(S[4 * kk + 0]), p0)));
          S[4 * kk + 2] = ex2h2(asU32(__hsub2(asH2(S[4 * kk + 2]), p0)));
          S[4 * kk + 1] = ex2h2(asU32(__hsub2(asH2(S[4 * kk + 1]), p1)));
          S[4 * kk + 3] = ex2h2(asU32(__hsub2(asH2(S[4 * kk + 3]), p1)));
        }
        asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
      };
      auto issueOLP = [&](int kk) {
#if LF_Q6FOLD_C275
        const uint64_t vd = vdMin + (uint64_t)((uint32_t)(N / 16 - 1 - kk) * VD_DN);
#else
        const uint64_t vd = (2ull << 62) | (32ull << 32) | (start + (uint32_t)kk * (64u - (64u << 16)));
#endif
        mmaOL_HK(lh, oh, S + 4 * kk, vd);
      };
      doExpP(std::integral_constant<int, 0>{});
      if constexpr (N >= 32) doExpP(std::integral_constant<int, 1>{});
      if constexpr (N >= 48) doExpP(std::integral_constant<int, 2>{});
      if constexpr (N >= 64) doExpP(std::integral_constant<int, 3>{});
      wgFence();
      issueOLP(0);
      if constexpr (N >= 32) issueOLP(1);
      if constexpr (N >= 48) issueOLP(2);
      if constexpr (N >= 64) issueOLP(3);
      wgCommit();
      if constexpr (N2 > 0) {
#if LF_Q6FOLD_C275
        if constexpr (FIRST_MODE == 1) {
          if (k == 0) {
            barWait(bBar, 0);
            const int tailLive = n - (TILES - 1) * BK;
            if (tailLive < 16) {
#pragma unroll 1
              for (int tq = 0; tq < 2; ++tq) {
                uint8_t* bt = smem + L::O_BIAS + (tq * TILES + (TILES - 1)) * BIAS_B;
#pragma unroll 1
                for (int idx = tid; idx < BQ * 16; idx += R * 128) {
                  const int r = idx >> 4, c = idx & 15;
                  if (c >= tailLive) {
                    const int sw = ((c >> 3) ^ (r & 7)) << 4;
                    *reinterpret_cast<uint16_t*>(bt + r * 128 + sw + (c & 7) * 2) = 0xFC00u;
                  }
                }
              }
              asm volatile("barrier.cta.sync 3, 512;\n" ::: "memory");
            }
          }
        }
#endif
        int nxtS = curS; uint32_t nxtPh = curPh;
        adv1(nxtS, nxtPh);
        uint32_t next[N2 / 4];
        loadQK(t + 1, nxtS, nxtPh, next, nextWidth);
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        fenceR(S); fenceAcc();
        if (lane == 0) barArrive(relBar);
        wgWait0();
        fenceR(next);
#pragma unroll
        for (int i = 0; i < N2 / 4; ++i) carry[i] = next[i];
        curS = nxtS; curPh = nxtPh;
      } else {
        wgWait0();
        fenceR(S); fenceAcc();
        if (lane == 0) barArrive(relBar);
        adv1(curS, curPh);
      }
    };
    loadQK(0, curS, curPh, carry, std::integral_constant<int, BK>{});
    wgWait0();
    fenceR(carry);
#if LF_Q6FOLD_C275
    stepPipe(0, std::integral_constant<int, BK>{}, std::integral_constant<int, BK>{}, std::integral_constant<int, 1>{});
#pragma unroll 1
    for (int t = 1; t < TILES - 2; ++t)
      stepPipe(t, std::integral_constant<int, BK>{}, std::integral_constant<int, BK>{}, std::integral_constant<int, 0>{});
#else
#pragma unroll 1
    for (int t = 0; t < TILES - 2; ++t)
      stepPipe(t, std::integral_constant<int, BK>{}, std::integral_constant<int, BK>{}, std::integral_constant<int, -1>{});
#endif
    stepPipe(TILES - 2, std::integral_constant<int, BK>{}, std::integral_constant<int, 16>{}, std::integral_constant<int, 0>{});
    stepPipe(TILES - 1, std::integral_constant<int, 16>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});

    const int i0 = q0 + wiw * 16 + g, i1 = i0 + 8;
    if (live && p.pvOvf && ((i0 < n && (ovfBad & 0x00008000u)) || (i1 < n && (ovfBad & 0x80000000u))))
      atomicExch(p.pvOvf, 1u);
    const float inv0 = 1.f / __low2float(asH2(lh[0]));
    const float inv1 = 1.f / __low2float(asH2(lh[1]));
    uint32_t hBad = 0u;
#if LF_Q8O8_16_FULL && LF_FL16C_LEAN
    if constexpr (Q8O8 && !E8) {
      if (p.out8) {
        const size_t oPsC = p.outPosStride;
        const size_t oOffC = (size_t)(row0 + wr) * p.outRowStride
                           + (size_t)(q0 + wiw * 16 + g) * oPsC + h * D + ((tig & 1) * 2 + (tig >> 1)) * 8;
#pragma unroll
        for (int side = 0; side < 2; ++side) {
          const float inv = side ? inv1 : inv0;
          const int i = q0 + wiw * 16 + side * 8 + g;
          const bool okC = live && i < n;
          uint32_t r[4];
#pragma unroll
          for (int e4 = 0; e4 < 4; ++e4) {
            const float2 fv = __half22float2(asH2(oh[2 * e4 + side]));
            const half2 h2 = __floats2half2_rn(fv.x * inv, fv.y * inv);
            r[e4] = *reinterpret_cast<const uint32_t*>(&h2);
          }
          const uint32_t bd = expCarry2K(lh[side]) | expCarry2K(r[0]) | expCarry2K(r[1]) | expCarry2K(r[2]) | expCarry2K(r[3]);
          hBad |= okC ? bd : 0u;
          uint16_t b[4];
#pragma unroll
          for (int e4 = 0; e4 < 4; ++e4) asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(b[e4]) : "r"(r[e4]));
          const uint32_t A = (uint32_t)b[0] | ((uint32_t)b[1] << 16);
          const uint32_t B = (uint32_t)b[2] | ((uint32_t)b[3] << 16);
          const uint32_t K = (tig & 1) ? B : A;
          const uint32_t S = __shfl_xor_sync(0xffffffffu, (tig & 1) ? A : B, 1);
          const uint2 out8 = (tig & 1) ? make_uint2(S, K) : make_uint2(K, S);
          if (okC) *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(p.out) + (oOffC + (side ? (size_t)8 * oPsC : (size_t)0))) = out8;
        }
        if ((hBad & 0x80008000u) && p.pvOvf) atomicExch(p.pvOvf, 1u);
        continue;
      }
    }
#endif
#pragma unroll
    for (int side = 0; side < 2; ++side) {
      const float inv = side ? inv1 : inv0;
      const int i = q0 + wiw * 16 + side * 8 + g;
      uint32_t r[4];
      uint32_t m = expCarry2K(lh[side]);
#pragma unroll
      for (int e4 = 0; e4 < 4; ++e4) {
        const uint32_t hw = oh[2 * e4 + side];
        m |= expCarry2K(hw);
        const float2 fv = __half22float2(asH2(hw));
        const half2 h2 = __floats2half2_rn(fv.x * inv, fv.y * inv);
        r[e4] = *reinterpret_cast<const uint32_t*>(&h2);
        if constexpr (!APPROX) m |= expCarry2K(r[e4]);
      }
      if (live && i < n && ((m & 0x80008000u) || !isfinite(inv))) hBad = 1u;
#if LF_Q8O8_16_FULL && !LF_FL16C_LEAN
      if constexpr (Q8O8 && !E8) {
        if (p.out8) {
          if (live && i < n && ((expCarry2K(r[0]) | expCarry2K(r[1]) | expCarry2K(r[2]) | expCarry2K(r[3])) & 0x80008000u)) hBad = 1u;
          uint16_t b[4];
#pragma unroll
          for (int e4 = 0; e4 < 4; ++e4) asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(b[e4]) : "r"(r[e4]));
          const uint32_t A = (uint32_t)b[0] | ((uint32_t)b[1] << 16);
          const uint32_t B = (uint32_t)b[2] | ((uint32_t)b[3] << 16);
          const uint32_t K = (tig & 1) ? B : A;
          const uint32_t S = __shfl_xor_sync(0xffffffffu, (tig & 1) ? A : B, 1);
          if (live && i < n) {
            const uint2 out8 = (tig & 1) ? make_uint2(S, K) : make_uint2(K, S);
            const int off8 = ((tig & 1) * 2 + (tig >> 1)) * 8;
            *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)(row0 + wr) * p.outRowStride
                                      + (size_t)i * p.outPosStride + h * D + off8) = out8;
          }
          continue;
        }
      }
#endif
      const uint32_t s01 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[0] : r[1], 1);
      const uint32_t s23 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[2] : r[3], 1);
      const uint32_t p0 = (tig & 1) ? s01 : r[0], p1 = (tig & 1) ? r[1] : s01;
      const uint32_t q0v = (tig & 1) ? s23 : r[2], q1v = (tig & 1) ? r[3] : s23;
      const uint32_t u0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p0 : q0v, 2);
      const uint32_t u1 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p1 : q1v, 2);
      if (live && i < n) {
        const uint4 out4 = (tig & 2) ? make_uint4(u0, u1, q0v, q1v) : make_uint4(p0, p1, u0, u1);
        *reinterpret_cast<uint4*>(reinterpret_cast<half*>(p.out) + (size_t)(row0 + wr) * p.outRowStride
                                  + (size_t)i * p.outPosStride + h * D + tig * 8) = out4;
      }
    }
    if (hBad && p.pvOvf) atomicExch(p.pvOvf, 1u);
  }
#endif
}

#if LF_Q8O8_16_FULL
// A false result is recoverable only while the producer can still choose f16.
// Keep the readiness cache separate for every actual kernel specialization.
template <int Q6_MODE, int NST = 5, bool E8 = false, bool APPROX = true, bool Q8O8 = false>
static bool readyQ6FoldCl2(unsigned blocks, cudaStream_t stream) {
  using L = LayQ6Fold<NST, E8>;
  auto k = flash90K_q6Fold<Q6_MODE, NST, E8, APPROX, Q8O8>;
  if (blocks != 132u) return false;
  static thread_local int ok = -1;
  int dev = 0;
  if constexpr (Q8O8) {
    static thread_local int device = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    if (device != dev) { device = dev; ok = -1; }
    if (ok < 0 && stream) {
      cudaStreamCaptureStatus status{};
      if (cudaStreamIsCapturing(stream, &status) != cudaSuccess || status != cudaStreamCaptureStatusNone) return false;
    }
  }
  if (ok < 0) {
    int clSup = 0;
    ok = 0;
    if ((Q8O8 || cudaGetDevice(&dev) == cudaSuccess) &&
        cudaDeviceGetAttribute(&clSup, cudaDevAttrClusterLaunch, dev) == cudaSuccess && clSup) {
      if constexpr (Q8O8) {
        cudaFuncAttributes a{};
        if (cudaFuncGetAttributes(&a, k) != cudaSuccess || a.binaryVersion != 90 ||
            a.numRegs <= 4 || a.maxThreadsPerBlock < L::THREADS ||
            cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L::BYTES) != cudaSuccess) {
          (void)cudaGetLastError();
          return false;
        }
      } else {
        static thread_local bool ready = false;
        setSmemOnceKV(k, ready, L::BYTES);
      }
      cudaLaunchConfig_t ocfg{};
      ocfg.gridDim = dim3(blocks); ocfg.blockDim = dim3(L::THREADS);
      ocfg.dynamicSmemBytes = L::BYTES; ocfg.stream = stream;
      cudaLaunchAttribute oa[1]{};
      oa[0].id = cudaLaunchAttributeClusterDimension;
      oa[0].val.clusterDim.x = 2; oa[0].val.clusterDim.y = 1; oa[0].val.clusterDim.z = 1;
      ocfg.attrs = oa; ocfg.numAttrs = 1;
      int active = 0;
      const cudaError_t err = cudaOccupancyMaxActiveClusters(&active, k, &ocfg);
      if (err == cudaSuccess && active >= (int)(blocks / 2)) ok = 1;
      if constexpr (Q8O8) { if (err != cudaSuccess) (void)cudaGetLastError(); }
    }
  }
  return ok == 1;
}

template <int Q6_MODE, int NST = 5, bool E8 = false, bool APPROX = true, bool Q8O8 = false>
static bool launchQ6FoldCl2(const KeepKvTailP& p, unsigned blocks, cudaStream_t stream, bool usePdl) {
  using L = LayQ6Fold<NST, E8>;
  auto k = flash90K_q6Fold<Q6_MODE, NST, E8, APPROX, Q8O8>;
  if (!readyQ6FoldCl2<Q6_MODE, NST, E8, APPROX, Q8O8>(blocks, stream)) return false;
#else
template <int Q6_MODE, int NST = 5, bool E8 = false, bool APPROX = true>
static bool launchQ6FoldCl2(const KeepKvTailP& p, unsigned blocks, cudaStream_t stream, bool usePdl) {
  using L = LayQ6Fold<NST, E8>;
  auto k = flash90K_q6Fold<Q6_MODE, NST, E8, APPROX>;
  static thread_local int ok = -1;
  if (ok < 0) {
    int dev = 0, clSup = 0;
    ok = 0;
    if (blocks == 132u && cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&clSup, cudaDevAttrClusterLaunch, dev) == cudaSuccess && clSup) {
      static thread_local bool ready = false;
      setSmemOnceKV(k, ready, L::BYTES);
      cudaLaunchConfig_t ocfg{};
      ocfg.gridDim = dim3(blocks); ocfg.blockDim = dim3(L::THREADS);
      ocfg.dynamicSmemBytes = L::BYTES; ocfg.stream = stream;
      cudaLaunchAttribute oa[1]{};
      oa[0].id = cudaLaunchAttributeClusterDimension;
      oa[0].val.clusterDim.x = 2; oa[0].val.clusterDim.y = 1; oa[0].val.clusterDim.z = 1;
      ocfg.attrs = oa; ocfg.numAttrs = 1;
      int active = 0;
      if (cudaOccupancyMaxActiveClusters(&active, k, &ocfg) == cudaSuccess && active >= (int)(blocks / 2)) ok = 1;
    }
  }
  if (ok != 1) return false;
#endif
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(blocks); cfg.blockDim = dim3(L::THREADS);
  cfg.dynamicSmemBytes = L::BYTES; cfg.stream = stream;
  cudaLaunchAttribute at[2]{};
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 2; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = usePdl ? 2 : 1;
  cudaError_t e = cudaLaunchKernelEx(&cfg, k, p);
  if (e != cudaSuccess) { fprintf(stderr, "flash90_keepkv: launchQ6FoldCl2 failed: %s\n", cudaGetErrorString(e)); exit(1); }
  return true;
}

bool q6FoldBytesReadyTU(cudaStream_t stream) {
#if LF_Q8O8_16_FULL && LF_FL_Q6FOLD
  return readyQ6FoldCl2<2, LF_Q6FOLD_NST5 ? 5 : 4, false, true, true>(132u, stream);
#else
  (void)stream;
  return false;
#endif
}

void launchKeepKVHaccTailTU(const Params& p, const CUtensorMap& mTBias, const CUtensorMap& mTQ,
                            int sms, cudaStream_t stream, bool usePdl) {
  KeepKvTailP pt{};
  static_cast<Params&>(pt) = p;
  pt.mTBias = mTBias;
  pt.mTQ = mTQ;
  constexpr int KV_B = 8192;
  constexpr int Q_B = 4096;
  constexpr int TQ_B = 1024;
  constexpr size_t smem = (size_t)(2 * 7 * KV_B + 4 * 2 * BIAS_B + 7 * 2048 + 2048 + 4 * Q_B + 2 * TQ_B + 16 * 8);
  const int rowGroups = (pt.rows + 1) >> 1;
  const int totalItems = rowGroups * pt.heads;
  constexpr int splitTail = 1;
  constexpr bool fl192s = true;
#if LF_Q8O8_16_FULL
  if (pt.qBytes || pt.out8) {
    if (LF_FL_Q6FOLD && sms == 132 && pt.approx && fl192s && pt.outSc >= 16.f &&
        pt.noGate && pt.heads == 4 && pt.n >= 385 && pt.n <= 400 &&
        launchQ6FoldCl2<2, LF_Q6FOLD_NST5 ? 5 : 4, false, true, true>(pt, (unsigned)sms, stream, usePdl)) {
      return;
    }
    fprintf(stderr, "flash90_keepkv: Q8O8 byte path failed to launch flash90K_q6Fold (n=%d sms=%d qBytes=%d out8=%d)\n",
            pt.n, sms, (int)pt.qBytes, (int)pt.out8);
    exit(1);
  }
#endif
  if (LF_FL_Q6FOLD && sms == 132 && pt.approx && fl192s && pt.outSc >= 16.f &&
      pt.noGate && pt.heads == 4 && pt.n >= 385 && pt.n <= 400 &&
      launchQ6FoldCl2<2, LF_Q6FOLD_NST5 ? 5 : 4, false, true>(pt, (unsigned)sms, stream, usePdl)) {
    return;
  }
#if LF_FL400_Q6FOLD_EXACT
  if (LF_FL_Q6FOLD && sms == 132 && !pt.approx && pt.outSc >= 16.f &&
      pt.noGate && pt.heads == 4 && pt.n >= 385 && pt.n <= 400 &&
      launchQ6FoldCl2<2, LF_Q6FOLD_NST5 ? 5 : 4, false, false>(pt, (unsigned)sms, stream, usePdl)) {
    return;
  }
#endif
  if (pt.approx && fl192s && pt.outSc >= 16.f) {
    auto k = keepKVHaccTailK<true>;
    static thread_local bool ready = false;
    setSmemOnceKV(k, ready, smem);
    launchPdlKV(k, dim3((unsigned)std::min(totalItems, sms)), dim3(640), smem, stream, usePdl, pt, splitTail);
  } else {
    auto k = keepKVHaccTailK<false>;
    static thread_local bool ready = false;
    setSmemOnceKV(k, ready, smem);
    launchPdlKV(k, dim3((unsigned)std::min(totalItems, sms)), dim3(640), smem, stream, usePdl, pt, splitTail);
  }
}

void launchKeepKVHaccTail8TU(const Params& p, const CUtensorMap& mTBias, const CUtensorMap& mTQ,
                             int sms, cudaStream_t stream, bool usePdl) {
#if LF_FL400_Q6FOLD_E8_OK
  KeepKvTailP pt{};
  static_cast<Params&>(pt) = p;
  pt.mTBias = mTBias;
  pt.mTQ = mTQ;
  if (LF_FL_Q6FOLD && sms == 132 && !pt.approx && pt.outSc >= 16.f &&
      pt.noGate && pt.heads == 4 && pt.n >= 385 && pt.n <= 400 &&
      launchQ6FoldCl2<2, LF_Q6FOLD_NST5 ? 5 : 4, true, false>(pt, (unsigned)sms, stream, usePdl)) {
    return;
  }
#else
  (void)mTBias; (void)mTQ;
#endif
  const int last = (p.n - 1) % BK + 1;
  launchKeepKVHaccTU(p, sms, true, last, stream, usePdl);
}

}  // namespace fl90
