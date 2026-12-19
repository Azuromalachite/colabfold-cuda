// H100 projection from 768 E4M3 channels to 768 half channels.
// Adapted from cc113bd5's transposed projection with a fixed six-panel
// reduction and no producer warp. Include after denoisegemm90.cuh.
#pragma once

namespace outproj90 {
using namespace dgemm90;

template <int NW, int BM, bool PIPE>
__global__ void __launch_bounds__(128 * NW, 1)
projK(const __grid_constant__ CtP p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int ST = 6, BW = 64 * NW, BK = 128, WB = BW * BK, XB = BM * BK, SB = WB + XB;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sW = sm;
  uint8_t* sX = sm + ST * WB;
  uint64_t* fullB = reinterpret_cast<uint64_t*>(sm + ST * SB);
  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int n0 = (int)blockIdx.x * BW, m0 = (int)blockIdx.y * BM;
  // Every 128-channel panel fits at once. Issue both operands together
  // so the first multiply can start before later panels are ready.
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) mbar_init(fullB + s, 1);
    fence_barrier_init();
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      mbar_expect(fullB + s, SB);
      tma_load_2d(sW + s * WB, &p.tmW, fullB + s, s * BK, n0);
      tma_load_2d(sX + s * XB, &p.tmX, fullB + s, s * BK, m0);
    }
  }
  __syncthreads();
  const uint32_t sw = smem_u32(sW) + wg * 64 * BK, sx = smem_u32(sX);
  // Match cuBLASLt's FP32 additions between panels. With two live
  // fragments, add the previous one while the current WGMMA runs.
  float acc[BM / 2] = {}, tmp[PIPE ? 2 : 1][BM / 2];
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
  __syncthreads();

  constexpr int NBLK = (BM + 63) / 64;
  uint8_t* sOutBase = sm + wg * (NBLK * 8192);
  const int mtx = lane >> 3;
  const uint32_t gran = (uint32_t)(2 * wiw + (mtx & 1));
  const float al = p.alpha;
#pragma unroll
  for (int rb = 0; rb < NBLK; ++rb) {
    const int rOff = rb * 64, rLim = (BM - rOff) < 64 ? (BM - rOff) : 64, n16 = rLim >> 4;
    const uint32_t sO_u = smem_u32(sOutBase + rb * 8192);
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

template <int NW, int BM, bool PIPE>
inline void launch(const uint8_t* x8, const uint8_t* w8, half* out, int M, float alpha) {
  constexpr int K = 768, N = 768, ST = 6, BW = 64 * NW, BK = 128;
  constexpr int smem = ST * (BW + BM) * BK + 256;
  static_assert(smem <= 232448 && N % BW == 0);
  static_assert(BM == 112 || BM == 96 || BM == 128 || BM == 152);
  static bool attrSet = false;
  if (!attrSet) {
    CK(cudaFuncSetAttribute(projK<NW, BM, PIPE>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    attrSet = true;
  }
  const int tailR = (BM % 64) ? (BM % 64) : 64;
  CtP p{};
  makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_UINT8, w8, K, N, (size_t)K, BK, BW);
  makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_UINT8, x8, K, M, (size_t)K, BK, BM);
  makeMap2D(&p.tmOut64, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, out, N, M, (size_t)N * 2, 64, 64);
  makeMap2D(&p.tmOutTail, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, out, N, M, (size_t)N * 2, 64, tailR);
  p.M = M; p.N = N; p.K = K; p.alpha = alpha;
  dim3 gr((unsigned)(N / BW), (unsigned)((M + BM - 1) / BM));
  projK<NW, BM, PIPE><<<gr, 128 * NW, smem, STREAM>>>(p);
}

}  // namespace outproj90
