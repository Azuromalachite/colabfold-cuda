// Hopper triangle contraction for 208 and 272 wide planes, adapted from
// 4bac800d and 9abdfce. Two warpgroups keep both operands resident.
// E4M3 restarts the FP32 sum every 128 values. BF16 uses one FP32 chain.
#pragma once
#include "flash_tc5.cuh"

namespace tc272 {
constexpr int NWG = 2, NTHR = 128 * NWG, A_T = 64 * 128;
template <int N, bool BF> struct Shape {
  static_assert(N == 208 || (N == 272 && !BF));
  static constexpr int ROWS = (N + 63) / 64;
  static constexpr int K = BF ? 416 : N == 208 ? 256 : 288;
  static constexpr int SMEM = (ROWS * 64 + N) * K + 64 * N * 2 + 16 * 8 + 1024;
  static_assert(SMEM <= 232448, "tc272 shared memory");
};
struct Params { CUtensorMap ma, ma2, mb, mb2, mp; int full; float alpha; };
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void barInit(uint64_t* b, uint32_t c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(b)), "r"(c) : "memory"); }
__device__ __forceinline__ void barExpect(uint64_t* b, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" :: "r"(su(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void barWait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok)
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(su(b)), "r"(phase) : "memory");
}
__device__ __forceinline__ void tma3(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__device__ __forceinline__ uint64_t desc128(uint32_t a) { return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62); }
__device__ __forceinline__ uint64_t desc32(uint32_t a) { return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)1 << 16) | ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62); }
__device__ __forceinline__ uint32_t packB(float lo, float hi) { uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
__device__ __forceinline__ void mma0(float (&d)[68], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n136k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67}, %68, %69, 0, 1, 1;\n"
    : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]), "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]), "=f"(d[40]), "=f"(d[41]), "=f"(d[42]), "=f"(d[43]), "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47]), "=f"(d[48]), "=f"(d[49]), "=f"(d[50]), "=f"(d[51]), "=f"(d[52]), "=f"(d[53]), "=f"(d[54]), "=f"(d[55]), "=f"(d[56]), "=f"(d[57]), "=f"(d[58]), "=f"(d[59]), "=f"(d[60]), "=f"(d[61]), "=f"(d[62]), "=f"(d[63]), "=f"(d[64]), "=f"(d[65]), "=f"(d[66]), "=f"(d[67])
    : "l"(da), "l"(db));
}
__device__ __forceinline__ void mma1(float (&d)[68], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n136k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67}, %68, %69, 1, 1, 1;\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67])
    : "l"(da), "l"(db));
}
__device__ __forceinline__ void mma0(float (&d)[52], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n104k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51}, %52, %53, 0, 1, 1;\n"
    : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]), "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]), "=f"(d[40]), "=f"(d[41]), "=f"(d[42]), "=f"(d[43]), "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47]), "=f"(d[48]), "=f"(d[49]), "=f"(d[50]), "=f"(d[51])
    : "l"(da), "l"(db));
}
__device__ __forceinline__ void mma1(float (&d)[52], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n104k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51}, %52, %53, 1, 1, 1;\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51])
    : "l"(da), "l"(db));
}
__device__ __forceinline__ void bfMma0(float (&d)[52], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n104k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51}, %52, %53, 0, 1, 1, 0, 0;\n"
    : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]), "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]), "=f"(d[40]), "=f"(d[41]), "=f"(d[42]), "=f"(d[43]), "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47]), "=f"(d[48]), "=f"(d[49]), "=f"(d[50]), "=f"(d[51])
    : "l"(da), "l"(db));
}
__device__ __forceinline__ void bfMma1(float (&d)[52], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n104k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51}, %52, %53, 1, 1, 1, 0, 0;\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51])
    : "l"(da), "l"(db));
}
template <int Steps = 4, int D>
__device__ __forceinline__ void slice128(float (&d)[D], uint32_t a, uint32_t b) {
  mma0(d, desc128(a), desc128(b));
#pragma unroll
  for (int k = 1; k < Steps; ++k) mma1(d, desc128(a + 32 * k), desc128(b + 32 * k));
}
template <int D>
__device__ __forceinline__ void addSlice(float (&d)[D], float (&partial)[D]) {
  asm volatile("wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
  for (int i = 0; i < D; ++i) {
    asm volatile("" : "+f"(d[i]), "+f"(partial[i]) :: "memory");
    d[i] += partial[i];
  }
}
#endif

template <int N, bool BF>
__global__ void __launch_bounds__(NTHR, 1) contractK(const __grid_constant__ Params p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BROWS = N / 2, ROWS = Shape<N, BF>::ROWS;
  constexpr int B_T = N * 128, B_ALL = N * Shape<N, BF>::K;
  constexpr int A_STAGE = 64 * Shape<N, BF>::K, C_BUF = 64 * BROWS * 2;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* sA = smem_raw + ((1024u - (su(smem_raw) & 1023u)) & 1023u);
  uint8_t* sB = sA + ROWS * A_STAGE;
  uint8_t* sC = sB + B_ALL;
  uint64_t* bFull = reinterpret_cast<uint64_t*>(sC + NWG * C_BUF);
  uint64_t* aFull = bFull + 4;
  const int tid = threadIdx.x, wg = tid >> 7, id = blockIdx.x;
  // One plane per SM for complete waves. Split each remaining plane
  // over ROWS CTAs so the last wave handles one 64-row tile per CTA.
  const int c = id < p.full ? id : p.full + (id - p.full) / ROWS;
  const int start = id < p.full ? 0 : (id - p.full) % ROWS;
  const int rows = id < p.full ? ROWS : 1;
  if (tid == 0) {
    barInit(bFull, 1);
    for (int i = 0; i < rows; ++i) barInit(aFull + i, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  // Separate warps issue B and A. TMA fills the padding beyond N with zeros.
  if (tid == 0) {
    barExpect(bFull, (uint32_t)B_ALL);
    // BF16 fits one full 208-row box for each slice.
    for (int kt = 0; kt < (BF ? 4 : N == 208 ? 2 : 3); ++kt) {
      const bool tail = kt == (BF ? 3 : 2);
      const CUtensorMap* m = tail ? &p.mb2 : &p.mb;
      tma3(su(sB) + kt * B_T, m, bFull, kt * (BF ? 64 : 128), 0, c);
      if constexpr (!BF)
        tma3(su(sB) + kt * B_T + BROWS * (tail ? 32 : 128), m, bFull, kt * 128, BROWS, c);
    }
  }
  if (tid == 32) {
    for (int rb = 0; rb < rows; ++rb) {
      uint64_t* bar = aFull + rb;
      barExpect(bar, A_STAGE);
      const uint32_t dst = su(sA) + rb * A_STAGE;
#pragma unroll
      for (int kt = 0; kt < (BF ? 3 : 2); ++kt)
        tma3(dst + kt * A_T, &p.ma, bar, kt * (BF ? 64 : 128), (rb + start) * 64, c);
      if constexpr (BF || N == 272)
        tma3(dst + (BF ? 3 : 2) * A_T, &p.ma2, bar, BF ? 192 : 256, (rb + start) * 64, c);
    }
  }
  const int lane = tid & 31, wiw = (tid >> 5) & 3, g = lane >> 2, q = lane & 3;
  const bool issuer = (tid & 127) == 0;
  uint8_t* myC = sC + wg * C_BUF;
  const uint32_t bh = su(sB) + wg * BROWS * 128, bh2 = su(sB) + (BF ? 3 : 2) * B_T + wg * BROWS * 32;
  barWait(bFull, 0);
  for (int rb = 0; rb < rows; ++rb) {
    barWait(aFull + rb, 0);
    const uint32_t a0 = su(sA) + rb * A_STAGE;
    float d[N / 4];
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    if constexpr (BF) {
      bfMma0(d, desc128(a0), desc128(bh));
#pragma unroll
      for (int k = 1; k < 12; ++k)
        bfMma1(d, desc128(a0 + k / 4 * A_T + k % 4 * 32), desc128(bh + k / 4 * B_T + k % 4 * 32));
      bfMma1(d, desc32(a0 + 3 * A_T), desc32(bh2));
      asm volatile("wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
      for (int i = 0; i < N / 4; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
    } else {
      float partial[N / 4];
      slice128(d, a0, bh);
      // At 208, the last 32 of 256 loaded K positions are entirely
      // zero-filled by TMA. The live tail fits three k32 instructions.
      slice128<N == 208 ? 3 : 4>(partial, a0 + A_T, bh + B_T);
      addSlice(d, partial);
      if constexpr (N == 272) {
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
        mma0(partial, desc32(a0 + 2 * A_T), desc32(bh2));
        addSlice(d, partial);
      }
    }

    // Reuse the output buffer once the previous TMA store has read it.
    if (rb && issuer) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    asm volatile("bar.sync %0, 128;\n" :: "r"(1 + wg) : "memory");
    const uint32_t rr = (uint32_t)(16 * wiw + g);
#pragma unroll
    for (int j = 0; j < N / 16; ++j) {
      *reinterpret_cast<uint32_t*>(myC + rr * N + (8 * j + 2 * q) * 2) = packB(p.alpha * d[4 * j], p.alpha * d[4 * j + 1]);
      *reinterpret_cast<uint32_t*>(myC + (rr + 8) * N + (8 * j + 2 * q) * 2) = packB(p.alpha * d[4 * j + 2], p.alpha * d[4 * j + 3]);
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("bar.sync %0, 128;\n" :: "r"(1 + wg) : "memory");
    if (issuer) {
      asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                     :: "l"(&p.mp), "r"(su(myC)), "r"(wg * BROWS), "r"((rb + start) * 64), "r"(c) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
#endif
}

template <int N = 272, bool BF = false> inline bool enabled() {
  return (BF ? hopperKernels() : fp8TriHopper()) && tri90::smCount() == 114 && fitsSmem(Shape<N, BF>::SMEM);
}

template <int N = 272, bool BF = false>
inline void contract(int C, float alpha, const void* a, const void* b, __nv_bfloat16* p, int live = N) {
  constexpr int BROWS = N / 2, SMEM = Shape<N, BF>::SMEM;
  Params pr{};
  constexpr std::array<uint64_t, 2> strA = {N * (BF ? 2 : 1), N * N * (BF ? 2 : 1)}, strC = {2 * N, 2 * N * N};
  // Gated consumers read only live rows. Other callers still get the
  // full padded plane. Keep complete 32-byte sectors on output.
  const std::array<uint64_t, 3> dims = {N, (uint64_t)live, (uint64_t)C};
  constexpr auto type = BF ? CU_TENSOR_MAP_DATA_TYPE_BFLOAT16 : CU_TENSOR_MAP_DATA_TYPE_UINT8;
  constexpr uint32_t width = BF ? 64 : 128, rows = BF ? N : BROWS;
  pr.ma = tc5a::map3(type, a, dims, strA, {width, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  pr.mb = tc5a::map3(type, b, dims, strA, {width, rows, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  if constexpr (BF || N == 272) {
    pr.ma2 = tc5a::map3(type, a, dims, strA, {width / 4, 64, 1}, CU_TENSOR_MAP_SWIZZLE_32B);
    pr.mb2 = tc5a::map3(type, b, dims, strA, {width / 4, rows, 1}, CU_TENSOR_MAP_SWIZZLE_32B);
  }
  pr.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, p, dims, strC, { (uint32_t)BROWS, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  pr.full = C / 114 * 114;
  pr.alpha = alpha;
  static LF_TLS bool attr = false;
  if (!attr) { smemAttrNamed(contractK<N, BF>, SMEM, "tc272::contractK"); attr = true; }
  contractK<N, BF><<<pr.full + Shape<N, BF>::ROWS * (C - pr.full), NTHR, SMEM, STREAM>>>(pr);
}
}  // namespace tc272
