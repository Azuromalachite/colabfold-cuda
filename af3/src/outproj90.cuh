// H100 projection from 768 E4M3 channels to 768 half channels.
// Adapted from cc113bd5's transposed projection with a fixed six-panel
// reduction and no producer warp. Include after denoisegemm90.cuh.
#pragma once

namespace outproj90 {
using namespace dgemm90;

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
template <int SD> __device__ __forceinline__ void mma152(float (&d)[76], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n152k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
    "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75}, %76, %77, %78, 1, 1;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
      "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),
      "+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),
      "+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75])
    : "l"(da), "l"(db), "n"(SD));
}
#endif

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
      mma152<0>(t, desc_sw128(sw + s * WB), desc_sw128(sx + s * XB));
#pragma unroll
      for (int k = 32; k < 128; k += 32)
        mma152<1>(t, desc_sw128(sw + s * WB + k), desc_sw128(sx + s * XB + k));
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
  static_assert(BM == 96 || BM == 128 || BM == 152);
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
