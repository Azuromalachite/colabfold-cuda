// 128-channel BF16 triangle product at 257..272 tokens on 114 SMs.
// Two consumer warpgroups share a 64-row block of A. Each keeps half
// of B resident for the full loop. Accumulate all 17 steps in FP32.
#pragma once
#include "tc272.cuh"

namespace tc272bf {
constexpr int N = 272, M = 64, B = 136, NS = 5, THREADS = 384;
constexpr int A_TILE = M * 128, B_TILE = N * 128;
constexpr int A_BYTES = 4 * A_TILE + M * 32, B_BYTES = (4 * B_TILE + N * 32 + 1023) & ~1023;
constexpr int BAR_BYTES = 128;
constexpr int SMEM = A_BYTES + B_BYTES + BAR_BYTES + M * N * 2;
static_assert(SMEM <= 232448 && N == 2 * B && NS * 2 * sizeof(uint64_t) <= BAR_BYTES);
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
__device__ __forceinline__ void mma136(float (&d)[68], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n136k16.f32.bf16.bf16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67}, %68, %69, %70, 1, 1, 0, 0;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),"+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67])
    : "l"(da), "l"(db), "n"(SD));
}
#endif

// One full wave of complete channels, then split each of the last
// 14 channels over five CTAs to reduce time waiting for the tail.
constexpr int FULL = 114, BLOCKS = FULL + (128 - FULL) * 5;
__global__ void __launch_bounds__(THREADS, 1) contractK(const __grid_constant__ Params p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* b = smem;
  uint8_t* a = b + B_BYTES;
  auto full = reinterpret_cast<uint64_t*>(a + A_BYTES);
  auto empty = full + NS;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), lane = tid & 31;
  const int bid = blockIdx.x;
  const int item = bid < FULL ? bid : FULL + (bid - FULL) / 5;
  const int begin = bid < FULL ? 0 : (bid - FULL) % 5;
  const int end = bid < FULL ? 5 : begin + 1;
  const int channel = item, col = wg * B;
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
          barExpect(full + k, width * (M + (i == begin ? N : 0)));
          tma3(su(a) + k * A_TILE, tail ? &p.aTail : &p.a, full + k, k * 64, i * M, channel);
          if (i == begin) {
#pragma unroll
            for (int j = 0; j < 2; ++j)
              tma3(su(b) + k * B_TILE + j * B * width, tail ? &p.bTail : &p.b, full + k, k * 64, j * B, channel);
          }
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
    // Release slice k - 1 once at most the newest group can still be active.
    float acc[68]{};
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
    for (int k = 0; k < NS; ++k) {
      barWait(full + k, (i - begin) & 1);
      if (k < 4) {
        const uint64_t da = desc128(su(a) + k * A_TILE);
        const uint64_t db = desc128(su(b) + k * B_TILE + wg * B * 128);
        if (k == 0) mma136<0>(acc, da, db); else mma136<1>(acc, da, db);
#pragma unroll
        for (int x = 1; x < 4; ++x) mma136<1>(acc, da + x * 2, db + x * 2);
      } else mma136<1>(acc, desc32(su(a) + 4 * A_TILE), desc32(su(b) + 4 * B_TILE + wg * B * 32));
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      if (k) {
        asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
        if (issuer && i + 1 < end)
          asm volatile("{ .reg .b64 st; mbarrier.arrive.shared::cta.b64 st, [%0]; }" :: "r"(su(empty + k - 1)) : "memory");
      }
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    if (issuer && i + 1 < end)
      asm volatile("{ .reg .b64 st; mbarrier.arrive.shared::cta.b64 st, [%0]; }" :: "r"(su(empty + 4)) : "memory");
#pragma unroll
    for (int j = 0; j < 68; ++j) asm volatile("" : "+f"(acc[j]) :: "memory");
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
                   "r"(i * M), "r"(channel) : "memory");
    }
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
#endif
}

template <int C> inline void contract(int n, float alpha, const void* a, const void* b, __nv_bfloat16* out) {
  static_assert(C == 128);
  Params p;
  // tin90 permutes K within groups of 16. The last live value can
  // occupy column 271 even when n is smaller. Clip only the row axis.
  const auto map = [&](const void* src, uint32_t rows, uint32_t width) {
    return tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, src, {N, (uint64_t)n, C},
                      {N * 2, N * N * 2}, {width / 2, rows, 1},
                      width == 128 ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_32B);
  };
  p.a = map(a, M, 128); p.aTail = map(a, M, 32);
  p.b = map(b, B, 128); p.bTail = map(b, B, 32);
  p.out = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, out, {N, (uint64_t)n, C},
                     {N * 2, N * N * 2}, {B, 64, 1}, CU_TENSOR_MAP_SWIZZLE_NONE);
  p.alpha = alpha;
  static LF_TLS bool attr = false;
  if (!attr) { smemAttrNamed(contractK, SMEM, "tc272bf::contractK"); attr = true; }
  contractK<<<BLOCKS, THREADS, SMEM, STREAM>>>(p);
}
}  // namespace tc272bf
