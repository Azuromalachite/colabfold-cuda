// H100 projection from 768 or 1536 E4M3 channels to 768 half channels.
// Adapted from cc113bd5's transposed projection with a fixed six-panel
// reduction and no producer warp. Include after denoisegemm90.cuh.
#pragma once

namespace outproj90 {
using namespace dgemm90;

template <int NW, int BM, bool PIPE, int K = 768, int ST = 6, bool CHAIN = false>
__device__ __forceinline__ void project(const CtP& p, int n0, int m0) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BW = 64 * NW, BK = 128, WB = BW * BK, XB = BM * BK, SB = WB + XB;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sW = sm;
  uint8_t* sX = sm + ST * WB;
  uint64_t* fullB = reinterpret_cast<uint64_t*>(sm + ST * SB);
  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
  // In the captured chain, start resident weights while the previous
  // block produces activations. Preserve the eager path for short grids.
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) mbar_init(fullB + s, 1);
    fence_barrier_init();
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      mbar_expect(fullB + s, SB);
      tma_load_2d(sW + s * WB, &p.tmW, fullB + s, s * BK, n0);
      if constexpr (!CHAIN) tma_load_2d(sX + s * XB, &p.tmX, fullB + s, s * BK, m0);
    }
  }
  __syncthreads();
#ifdef LF_AF3_DIFF_PDL
  if constexpr (CHAIN) {
    diffpdl::depend();
    // In a mixed grid the fourth warpgroup only participates in setup.
    if (wg >= NW) return;
    if (tid == 0) {
#pragma unroll
      for (int s = 0; s < ST; ++s)
        tma_load_2d(sX + s * XB, &p.tmX, fullB + s, s * BK, m0);
    }
  }
#endif
  const uint32_t sw = smem_u32(sW) + wg * 64 * BK, sx = smem_u32(sX);
  // Match cuBLASLt's FP32 additions between panels. With two live
  // fragments, add the previous one while the current WGMMA runs.
  float acc[BM / 2] = {};
  if constexpr (CHAIN && PIPE) {
    // Match cuBLASLt's FP32 additions between 128-channel panels.
    // Refill only after all warpgroups retire the previous fragment.
    static_assert(K == 1536 && ST == 4 && BM == 112 && NW == 2);
    float tmp[2][BM / 2];
#pragma unroll
    for (int ch = 0; ch < K / 128; ++ch) {
      const int cur = ch % ST;
      mbar_wait(fullB + cur, (ch / ST) & 1);
      stepFp8<BM, 0>(tmp[ch % 2], sw + cur * WB, sx + cur * XB);
      if (ch > 0) {
        wgmma_wait<1>();
        const int next = ch - 1 + ST;
        if (next < K / 128) {
          __syncthreads();
          if (tid == 0) {
            const int slot = next % ST;
            mbar_expect(fullB + slot, SB);
            tma_load_2d(sW + slot * WB, &p.tmW, fullB + slot, next * BK, n0);
            tma_load_2d(sX + slot * XB, &p.tmX, fullB + slot, next * BK, m0);
          }
        }
#pragma unroll
        for (int i = 0; i < BM / 2; ++i) acc[i] += tmp[(ch - 1) % 2][i];
      }
    }
    wgmma_wait<0>();
#pragma unroll
    for (int i = 0; i < BM / 2; ++i) acc[i] += tmp[1][i];
  } else if constexpr (CHAIN) {
    // NEON b1cbd973. Carry the WGMMA accumulator across panels.
    // This changes rounding, so use only for approximate folds.
    static_assert(K % 128 == 0 && ST <= K / 128);
    mbar_wait(fullB, 0);
    stepFp8<BM, 0>(acc, sw, sx);
#pragma unroll
    for (int ch = 1; ch < K / 128; ++ch) {
      const int cur = ch % ST;
      mbar_wait(fullB + cur, (ch / ST) & 1);
      stepFp8<BM, 1>(acc, sw + cur * WB, sx + cur * XB);
      const int next = ch - 1 + ST;
      if (next < K / 128) {
        // All warpgroups must retire the old panel before TMA refills it.
        wgmma_wait<1>();
        __syncthreads();
        if (tid == 0) {
          const int slot = next % ST;
          mbar_expect(fullB + slot, SB);
          tma_load_2d(sW + slot * WB, &p.tmW, fullB + slot, next * BK, n0);
          tma_load_2d(sX + slot * XB, &p.tmX, fullB + slot, next * BK, m0);
        }
      }
    }
    wgmma_wait<0>();
  } else {
    float tmp[PIPE ? 2 : 1][BM / 2];
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      mbar_wait(fullB + s, 0);
      auto& t = tmp[PIPE ? s % 2 : 0];
      if constexpr (BM == 152) {
        wgmma_fence();
        wgmma_fp8_n152<0>(t, desc_sw128(sw + s * WB), desc_sw128(sx + s * XB));
#pragma unroll
        for (int k = 32; k < 128; k += 32)
          wgmma_fp8_n152<1>(t, desc_sw128(sw + s * WB + k), desc_sw128(sx + s * XB + k));
        wgmma_commit();
      } else {
        stepFp8<BM, 0>(t, sw + s * WB, sx + s * XB);
      }
      if (!PIPE || s) {
        wgmma_wait<PIPE ? 1 : 0>();
#pragma unroll
        for (int i = 0; i < BM / 2; ++i) acc[i] += tmp[PIPE ? (s - 1) % 2 : 0][i];
      }
    }
    if constexpr (PIPE) {
      wgmma_wait<0>();
#pragma unroll
      for (int i = 0; i < BM / 2; ++i) acc[i] += tmp[1][i];
    }
  }
  // At 112 rows the pack is too short to hide the extra TMA commits.
  constexpr bool localStore = CHAIN && BM != 112;
  constexpr int NBLK = (BM + 63) / 64;
  // After wait<0>, each warpgroup can reuse its own 64x128 weight
  // stripe in each retired stage. No other group reads that stripe.
  static_assert(NBLK <= ST);
  if constexpr (localStore) {
    asm volatile("barrier.cta.sync %0, 128;" :: "r"(wg + 1) : "memory");
  } else {
    __syncthreads();
  }
  constexpr int stride = localStore ? WB : 8192;
  uint8_t* sOutBase = sm + wg * (localStore ? 8192 : NBLK * 8192);
  const int mtx = lane >> 3;
  const uint32_t gran = (uint32_t)(2 * wiw + (mtx & 1));
  const float al = p.alpha;
#pragma unroll
  for (int rb = 0; rb < NBLK; ++rb) {
    const int rOff = rb * 64, rLim = (BM - rOff) < 64 ? (BM - rOff) : 64, n16 = rLim >> 4;
    const uint32_t sO_u = smem_u32(sOutBase + rb * stride);
#pragma unroll
    for (int c2 = 0; c2 < 4; ++c2) {
      if (c2 < n16) {
        const int g0 = (rOff >> 3) + 2 * c2;
        const uint32_t hA0 = pack_h2(acc[4 * g0] * al, acc[4 * g0 + 1] * al);
        const uint32_t hB0 = pack_h2(acc[4 * g0 + 2] * al, acc[4 * g0 + 3] * al);
        const uint32_t hA1 = pack_h2(acc[4 * (g0 + 1)] * al, acc[4 * (g0 + 1) + 1] * al);
        const uint32_t hB1 = pack_h2(acc[4 * (g0 + 1) + 2] * al, acc[4 * (g0 + 1) + 3] * al);
        const int srow = 16 * c2 + 8 * (mtx >> 1) + (lane & 7);
        stsm_x4_t(sO_u + (uint32_t)srow * 128u + ((gran ^ (uint32_t)(srow & 7)) << 4), hA0, hB0, hA1, hB1);
      }
    }
    if ((rLim & 15) == 8) {
      const int g0 = (rOff >> 3) + 2 * n16;
      const uint32_t hA0 = pack_h2(acc[4 * g0] * al, acc[4 * g0 + 1] * al);
      const uint32_t hB0 = pack_h2(acc[4 * g0 + 2] * al, acc[4 * g0 + 3] * al);
      const int srow = 16 * n16 + (lane & 7);
      stsm_x2_t(sO_u + (uint32_t)srow * 128u + ((gran ^ (uint32_t)(srow & 7)) << 4), hA0, hB0);
    }
    if constexpr (localStore) {
      // Start the transfer while the next panel is being packed.
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("barrier.cta.sync %0, 128;" :: "r"(wg + 1) : "memory");
      if (wiw == 0 && lane == 0) {
        tma_store_2d(rLim == 64 ? &p.tmOut64 : &p.tmOutTail, sOutBase + rb * stride, n0 + wg * 64, m0 + rOff);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }
    }
  }
  if constexpr (localStore) {
    if (wiw == 0 && lane == 0) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
    return;
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  if (wiw == 0 && lane == 0) {
#pragma unroll
    for (int rb = 0; rb < NBLK; ++rb) {
      const int rOff = rb * 64, rLim = (BM - rOff) < 64 ? (BM - rOff) : 64;
      tma_store_2d(rLim == 64 ? &p.tmOut64 : &p.tmOutTail, sOutBase + rb * 8192, n0 + wg * 64, m0 + rOff);
    }
    asm volatile("cp.async.bulk.commit_group;\n cp.async.bulk.wait_group.read 0;\n" ::: "memory");
  }
#endif
}

template <int NW, int BM, bool PIPE, int K, int ST, bool CHAIN>
__global__ void __launch_bounds__(128 * NW, 1)
projK(const __grid_constant__ CtP p) {
  project<NW, BM, PIPE, K, ST, CHAIN>(p, blockIdx.x * (64 * NW), blockIdx.y * BM);
}

template<int NW, int BM, int K>
inline CtP maps(const uint8_t* x8, const uint8_t* w8, half* out, int M, float alpha) {
  constexpr int N = 768, BW = 64 * NW, BK = 128;
  const int tailR = (BM % 64) ? (BM % 64) : 64;
  CtP p{};
  makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_UINT8, w8, K, N, (size_t)K, BK, BW);
  makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_UINT8, x8, K, M, (size_t)K, BK, BM);
  makeMap2D(&p.tmOut64, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, out, N, M, (size_t)N * 2, 64, 64);
  makeMap2D(&p.tmOutTail, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, out, N, M, (size_t)N * 2, 64, tailR);
  p.M = M; p.N = N; p.K = K; p.alpha = alpha;
  return p;
}

template <int NW, int BM, bool PIPE, int K = 768, int ST = 6, bool CHAIN = false>
inline void launch(const uint8_t* x8, const uint8_t* w8, half* out, int M, float alpha) {
  constexpr int N = 768, BW = 64 * NW, BK = 128;
  constexpr int smem = ST * (BW + BM) * BK + 256;
  static_assert(smem <= 232448 && N % BW == 0);
  static_assert(CHAIN || BM == 112 || BM == 96 || BM == 128 || BM == 152);
  static LF_TLS bool attrSet = false;
  if (!attrSet) {
    CK(cudaFuncSetAttribute(projK<NW, BM, PIPE, K, ST, CHAIN>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    attrSet = true;
  }
  CtP p = maps<NW, BM, K>(x8, w8, out, M, alpha);
  dim3 gr((unsigned)(N / BW), (unsigned)((M + BM - 1) / BM));
#ifdef LF_AF3_DIFF_PDL
  if constexpr (CHAIN)
    return diffpdl::launch(diffpdl::Projection, projK<NW, BM, PIPE, K, ST, CHAIN>, gr, 128 * NW, smem, p);
#else
  static_assert(!CHAIN);
#endif
  projK<NW, BM, PIPE, K, ST, CHAIN><<<gr, 128 * NW, smem, STREAM>>>(p);
}

#ifdef LF_AF3_DIFF_PDL
// WARP #7901099340. Both shapes use 384 bytes per depth element.
// Launch the square tiles first, covering the rows above the split.
// 5,056 rows use 36 square and 78 rectangular blocks, split at 3,328.
// 5,440 rows use 108 square and 6 rectangular blocks, split at 256.
template<int K, bool Tail>
__global__ void __launch_bounds__(512, 1)
mixedK(const __grid_constant__ CtP a, const __grid_constant__ CtP b) {
  constexpr int square = Tail ? 108 : 36;
  constexpr int split = Tail ? 256 : 3328;
  int i = blockIdx.x;
  if (i < square)
    project<3, 192, false, K, 4, true>(a, (i % 4) * 192, split + (i / 4) * 192);
  else
    project<4, 128, false, K, 4, true>(b, ((i - square) % 3) * 256, ((i - square) / 3) * 128);
}

template<int K, bool Tail = false>
inline void mixed(const uint8_t* x, const uint8_t* w, half* out, int rows, float alpha) {
  constexpr int smem = 4 * 384 * 128 + 256;
  static LF_TLS bool ready = false;
  if (!ready) {
    CK(cudaFuncSetAttribute((mixedK<K, Tail>), cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    ready = true;
  }
  diffpdl::launch(diffpdl::Projection, mixedK<K, Tail>, 114, 512, smem,
                  maps<3, 192, K>(x, w, out, rows, alpha), maps<4, 128, K>(x, w, out, rows, alpha));
}

template<int K>
inline void wave(const uint8_t* x, const uint8_t* w, half* out, int rows, float alpha) {
  if (rows <= 19 * 112) launch<2, 112, false, K, 5, true>(x, w, out, rows, alpha);
  else if (rows <= 3040) launch<2, 160, false, K, 6, true>(x, w, out, rows, alpha);
  else if (rows <= 4032) launch<3, 144, false, K, 5, true>(x, w, out, rows, alpha);
  else if (rows <= 5040) mixed<K>(x, w, out, rows, alpha);
  else if (rows <= 5440) mixed<K, true>(x, w, out, rows, alpha);
  else if (rows <= 6080) launch<4, 160, false, K, 4, true>(x, w, out, rows, alpha);
  else launch<4, 192, false, K, 4, true>(x, w, out, rows, alpha);
}
#endif
}  // namespace outproj90
