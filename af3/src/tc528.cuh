// 128-channel E4M3 triangle product for 385..400 and 513..528 tokens on 114 SMs.
// Adapted from neon 7b554438 and tc272. Keep a column strip of B resident
// while streaming 128-row blocks of A, with a separate sum per 128 K values.
#pragma once
#include "tc272.cuh"

namespace tc528 {
constexpr int M = 128, THREADS = 384, BAR_BYTES = 128, A_TILE = M * 128;
template <int N> struct Shape {
  static_assert(N == 400 || N == 528);
  static constexpr int B = N == 400 ? 200 : 176, NS = N / 128 + 1;
  static constexpr int B_TILE = B * 128;
  static constexpr int A_BYTES = (NS - 1) * A_TILE + M * 32;
  // Align A to the 1 KiB boundary assumed by desc128 after the 32-byte tail.
  static constexpr int B_BYTES = ((NS - 1) * B_TILE + B * 32 + 1023) & ~1023;
  static constexpr int SMEM = A_BYTES + B_BYTES + BAR_BYTES + M * B * 2;
  static_assert(SMEM <= 232448 && N % B == 0 && NS * 2 * sizeof(uint64_t) <= BAR_BYTES);
  // Fill the last wave by dividing the remaining strips into four single
  // row blocks at 400, or two groups of three and two row blocks at 528.
  static constexpr int STRIPS = 128 * (N / B), FULL = STRIPS / 114 * 114;
  static constexpr int SPLIT = N == 400 ? 4 : 2;
  static constexpr int BLOCKS = FULL + (STRIPS - FULL) * SPLIT;
};
struct Params {
  CUtensorMap a, aTail, b, bTail, out;
  float alpha;
};
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
using tc272::su;
using tc272::barInit;
using tc272::barWait;
using tc272::barExpect;
using tc272::tma3;
using tc272::desc128;
using tc272::desc32;
using tc272::packB;
template <int SD>
__device__ __forceinline__ void mma(float (&d)[88], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n176k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
    "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
    "%80,%81,%82,%83,%84,%85,%86,%87}, %88, %89, %90, 1, 1;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
      "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),
      "+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),
      "+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),
      "+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD>
__device__ __forceinline__ void mma(float (&d)[100], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n200k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
    "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
    "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
    "%96,%97,%98,%99}, %100, %101, %102, 1, 1;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
      "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),
      "+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),
      "+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),
      "+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),
      "+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95]),
      "+f"(d[96]),"+f"(d[97]),"+f"(d[98]),"+f"(d[99])
    : "l"(da), "l"(db), "n"(SD));
}
#endif

template <int N>
__global__ void __launch_bounds__(THREADS, 1) contractK(const __grid_constant__ Params p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using S = Shape<N>;
  constexpr int B = S::B, NS = S::NS, B_TILE = S::B_TILE, FULL = S::FULL;
  constexpr int A_BYTES = S::A_BYTES, B_BYTES = S::B_BYTES;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* b = smem;
  uint8_t* a = b + B_BYTES;
  auto full = reinterpret_cast<uint64_t*>(a + A_BYTES);
  auto empty = full + NS;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), lane = tid & 31;
  const int bid = blockIdx.x;
  const int item = bid < FULL ? bid : FULL + (bid - FULL) / S::SPLIT;
  const int begin = bid < FULL ? 0 : (bid - FULL) % S::SPLIT * (N == 400 ? 1 : 3);
  const int end = bid < FULL ? NS : N == 400 ? begin + 1 : (begin ? NS : 3);
  const int channel = item / (N / B), col = (item % (N / B)) * B;
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&p.a));
    asm volatile("prefetch.tensormap [%0];" :: "l"(&p.b));
    asm volatile("prefetch.tensormap [%0];" :: "l"(&p.aTail));
    asm volatile("prefetch.tensormap [%0];" :: "l"(&p.bTail));
#pragma unroll
    for (int k = 0; k < NS; ++k) { barInit(full + k, 1); barInit(empty + k, 2); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (wg == 2) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
    if (tid == 256) {
      for (int i = begin; i < end; ++i) {
#pragma unroll
        for (int k = 0; k < NS; ++k) {
          const bool tail = k == NS - 1;
          const int width = tail ? 32 : 128;
          if (i != begin) barWait(empty + k, (i - begin - 1) & 1);
          barExpect(full + k, width * (M + (i == begin ? B : 0)));
          tma3(su(a) + k * A_TILE, tail ? &p.aTail : &p.a, full + k, k * 128, i * M, channel);
          if (i == begin)
            tma3(su(b) + k * B_TILE, tail ? &p.bTail : &p.b, full + k, k * 128, col, channel);
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
  const int warp = (tid >> 5) & 3;
  const bool issuer = warp == 0 && lane == 0;
  auto dst = reinterpret_cast<uint32_t*>(a + A_BYTES + BAR_BYTES) + wg * 64 * (B / 2);
  for (int i = begin; i < end; ++i) {
    // The final block contains just 16 live rows or fewer. Neither
    // consumer needs to release those slots for another iteration.
    if (i == NS - 1 && wg == 1) break;
    // Keep both arrays live across slices to avoid spills on CUDA 12.8.
    float acc[B / 2]{}, partial[B / 2]{};
#pragma unroll
    for (int k = 0; k < NS; ++k) {
      barWait(full + k, (i - begin) & 1);
      // Match the cuBLASLt reduction. Each group of 128 products starts
      // at zero, then its result is added to the running FP32 sum.
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      if (k < NS - 1) {
        const uint64_t da = desc128(su(a) + k * A_TILE + wg * 64 * 128);
        const uint64_t db = desc128(su(b) + k * B_TILE);
        auto& v = k ? partial : acc;
        mma<0>(v, da, db);
        mma<1>(v, da + 2, db + 2);
        mma<1>(v, da + 4, db + 4);
        mma<1>(v, da + 6, db + 6);
      } else {
        mma<0>(partial, desc32(su(a) + k * A_TILE + wg * 64 * 32), desc32(su(b) + k * B_TILE));
      }
      asm volatile("wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;" ::: "memory");
      if (issuer && i + 1 < end)
        asm volatile("{ .reg .b64 st; mbarrier.arrive.shared::cta.b64 st, [%0]; }" :: "r"(su(empty + k)) : "memory");
      if (k) {
#pragma unroll
        for (int j = 0; j < B / 2; ++j) {
          asm volatile("" : "+f"(acc[j]), "+f"(partial[j]) :: "memory");
          acc[j] += partial[j];
        }
      }
    }
    if (issuer && i > begin) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    asm volatile("bar.sync %0, 128;" :: "r"(1 + wg) : "memory");
#pragma unroll
    for (int q = 0; q < B / 8; ++q) {
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const int row = warp * 16 + (lane >> 2) + 8 * side, j = 4 * q + 2 * side;
        dst[row * (B / 2) + 4 * q + (lane & 3)] = packB(acc[j] * p.alpha, acc[j + 1] * p.alpha);
      }
    }
    asm volatile("fence.proxy.async.shared::cta; bar.sync %0, 128;" :: "r"(1 + wg) : "memory");
    if (issuer) {
      asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];"
                   "cp.async.bulk.commit_group;" :: "l"(&p.out), "r"(su(dst)), "r"(col),
                   "r"(i * M + wg * 64), "r"(channel) : "memory");
    }
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
#endif
}

template <int N>
inline void contract(int n, int ld, float alpha, const void* a, const void* b, __nv_bfloat16* out) {
  constexpr int B = Shape<N>::B, SMEM = Shape<N>::SMEM;
  constexpr int pitch = N == 400 ? 416 : N;
  Params p;
  // tin90 permutes K within groups of 16. The last live value can
  // occupy column N - 1 even when n is smaller. Clip only the row axis.
  const auto map = [&](const void* src, uint32_t rows, uint32_t width) {
    return tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, src, {N, (uint64_t)n, 128},
                      {(uint64_t)ld, (uint64_t)ld * ld}, {width, rows, 1},
                      width == 128 ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_32B);
  };
  p.a = map(a, M, 128); p.aTail = map(a, M, 32);
  p.b = map(b, B, 128); p.bTail = map(b, B, 32);
  p.out = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, out, {N, (uint64_t)n, 128},
                     {pitch * 2, pitch * pitch * 2}, {B, 64, 1}, CU_TENSOR_MAP_SWIZZLE_NONE);
  p.alpha = alpha;
  static LF_TLS bool attr = false;
  if (!attr) { smemAttrNamed(contractK<N>, SMEM, "tc528::contractK"); attr = true; }
  contractK<N><<<Shape<N>::BLOCKS, THREADS, SMEM, STREAM>>>(p);
}
}  // namespace tc528
