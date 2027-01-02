// ginw90many.cuh - the wide 8-bit input projection (ginw90K256) with three consumer warpgroups in place of two: the same products, sums and
// stores, so the same bytes. The products are a seventh of ginw90K256's time; the rest is its two warpgroups scaling, converting and storing
// what they multiplied, and normalising the next rows. Here three do that side by side, 64 rows each, a 128-column block at a time (64 sums a
// thread in place of 128), and store a block's two halves in one round. The weights come in 128 x 128 slots (Params::tm_w's box).
// H100 SXM, 1,000 tokens: 256 channels -13%, 320 -7%, 384 -8%, 448 -5% (8-bit keys packed for the attention). Four warpgroups were level
// at 256 to 384 channels and slower above. (ginw90_tu.cu's: after ginw90.cuh.)
#pragma once
#include "ginmoments.cuh"   // (the per-width moment switches; included directly so the file stands alone)
#ifndef LF_GINW90_COEFF_SMEM
#define LF_GINW90_COEFF_SMEM 1
#endif
#ifndef LF_GINW90_FAST
#define LF_GINW90_FAST 1
#endif
#ifndef LF_GOUTW384_BRIDGE
#define LF_GOUTW384_BRIDGE 0
#endif
#ifndef LF_WIDE90_PRUNE_DEAD
#define LF_WIDE90_PRUNE_DEAD 1
#endif
#if LF_WIDE90_PRUNE_DEAD != 0 && LF_WIDE90_PRUNE_DEAD != 1
#error "LF_WIDE90_PRUNE_DEAD must be 0 or 1"
#endif

namespace ginw90 {
#if LF_GINW90_W40K
template <int C, int NW, bool PACK_E8 = false, bool JOIN = false, bool W40K = false, bool COMPACT = false> struct LayMany {
  static constexpr int CP = (C + 127) & ~127, ROWS = 64 * NW, NTH = 128 * (NW + 1);
  // JOIN first reads padded row activations and three 16 KiB TMA tiles per
  // output block. The column input then reuses each slot for a 40 KiB copy.
  // The packed row projection can also use the column ring's 40 KiB
  // slots. Its final K slab fits in 4 KiB per consumer, without padding.
  static_assert(!COMPACT || (JOIN && W40K && C == 320 && NW == 2));
  static constexpr int X = ROWS * (W40K && (!JOIN || COMPACT) ? C : CP);
  static constexpr int SLOT_B = W40K ? 128 * (JOIN && !COMPACT ? CP : C) : 16384;
  static_assert(!W40K || !JOIN || (C == 320 && NW == 2));
#else
template <int C, int NW, bool PACK_E8 = false, bool JOIN = false> struct LayMany {
  static constexpr int CP = (C + 127) & ~127, ROWS = 64 * NW, NTH = 128 * (NW + 1), X = ROWS * CP;
  static constexpr int SLOT_B = 16384;
#endif
  static constexpr int STG_HALF = (LF_GINW90_FAST && PACK_E8) ? 4096 : STG_BUF;
  static constexpr int STG_PING = (LF_GINW90_FAST && PACK_E8 && C <= 384) ? 2 : 1;
  // Joined blocks hold the BF16 pair until LayerNorm has consumed it.
  // Reuse each group's own space for its Q/K/V/G staging buffers.
  static constexpr int GROUP = JOIN ? C * 128 : STG_PING * 2 * STG_HALF;
  static constexpr int STG = NW * GROUP, AUX = 256 + (JOIN ? ROWS * sizeof(float2) : 0);
#if LF_GINW90_W40K
  static constexpr int room = (232448 - AUX - X - STG - (W40K && NW == 3 && LF_GINW90_COEFF_SMEM ? 3 * C * 4 : 0)) / SLOT_B;
  static constexpr int NSL = W40K ? (room < 2 ? room : 2) : (room < 6 ? room : 6);
  static_assert(!W40K || (NSL == 2 && (X % 1024) == 0 && (SLOT_B % 1024) == 0), "ginw90 W40K layout");
#else
  static constexpr int room = (232448 - AUX - X - STG) / 16384;
  static constexpr int NSL = room < 6 ? room : 6;
#endif
  static_assert(!JOIN || (NSL >= 2 && STG_PING * 2 * STG_HALF <= GROUP));
#if LF_GINW90_COEFF_SMEM
  // Cache the target widths without shrinking the weight ring; compact 4 KB e4m3 staging frees 24 KiB at 448/512.
  static constexpr bool CACHE_COEFF = NW == 3 && (C == 320 || C == 384 || (LF_GINW90_FAST && PACK_E8 && (C == 448 || C == 512)));
  static constexpr int COEFF_O = X + NSL * SLOT_B + STG + AUX;
  static constexpr int SMEM = COEFF_O + (CACHE_COEFF ? 3 * C * 4 : 0);
  static_assert(!CACHE_COEFF || (COEFF_O > 232448 / 2 && SMEM <= 232448), "ginw90 coefficient cache: one CTA/SM");
  static_assert(!CACHE_COEFF || (COEFF_O % 16 == 0 && (C % 4) == 0), "ginw90 coefficient cache: 16B alignment");
#else
  static constexpr int SMEM = X + NSL * SLOT_B + STG + AUX;
#endif
};
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
template <int OA, int OB>
GW90_DEVI void mma128s8z(float (&d)[64], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  asm volatile(
    "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %64, %68;\nadd.u32 lb, %66, %69;\n"
    "mov.b64 da, {la, %65};\nmov.b64 db, {lb, %67};\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, da, db, 0, 1, 1;\n}\n"
    : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),
      "=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),
      "=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),
      "=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31]),
      "=f"(d[32]),"=f"(d[33]),"=f"(d[34]),"=f"(d[35]),"=f"(d[36]),"=f"(d[37]),"=f"(d[38]),"=f"(d[39]),
      "=f"(d[40]),"=f"(d[41]),"=f"(d[42]),"=f"(d[43]),"=f"(d[44]),"=f"(d[45]),"=f"(d[46]),"=f"(d[47]),
      "=f"(d[48]),"=f"(d[49]),"=f"(d[50]),"=f"(d[51]),"=f"(d[52]),"=f"(d[53]),"=f"(d[54]),"=f"(d[55]),
      "=f"(d[56]),"=f"(d[57]),"=f"(d[58]),"=f"(d[59]),"=f"(d[60]),"=f"(d[61]),"=f"(d[62]),"=f"(d[63])
    : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OA >> 4), "n"(OB >> 4));
}
GW90_DEVI void chunk128s8z(float (&acc)[64], uint64_t da, uint64_t db) {
  const uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32), blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
  mma128s8z<0, 0>(acc, alo, ahi, blo, bhi);
  mma128s8<32, 32, 1>(acc, alo, ahi, blo, bhi);
  mma128s8<64, 64, 1>(acc, alo, ahi, blo, bhi);
  mma128s8<96, 96, 1>(acc, alo, ahi, blo, bhi);
}
GW90_DEVI void chunk128s8Half(float (&acc)[64], uint64_t da, uint64_t db) {
  const uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32), blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
  mma128s8<0, 0, 1>(acc, alo, ahi, blo, bhi);
  mma128s8<32, 32, 1>(acc, alo, ahi, blo, bhi);
}
#if (LF_GINW90_COL_WRES && LF_GOUTW_LN90) || (LF_TOUTW90_GIN8 && LF_GINW90_W40K)
GW90_DEVI void wgmma_wait2() { asm volatile("wgmma.wait_group.sync.aligned 2;\n" ::: "memory"); }
template <int OA, int OB, int SD = 1>
GW90_DEVI void mma64s8(float (&d)[32], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %32, %36;\nadd.u32 lb, %34, %37;\n"
      "mov.b64 da, {la, %33};\nmov.b64 db, {lb, %35};\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, da, db, 0, 1, 1;\n}\n"
      : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),
        "=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),
        "=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),
        "=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OA >> 4), "n"(OB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %32, %36;\nadd.u32 lb, %34, %37;\n"
      "mov.b64 da, {la, %33};\nmov.b64 db, {lb, %35};\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, da, db, 1, 1, 1;\n}\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
        "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
        "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
        "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OA >> 4), "n"(OB >> 4));
  }
}
GW90_DEVI void chunk64s8z(float (&acc)[32], uint64_t da, uint64_t db) {
  const uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32), blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
  mma64s8<0, 0, 0>(acc, alo, ahi, blo, bhi);
  mma64s8<32, 32, 1>(acc, alo, ahi, blo, bhi);
  mma64s8<64, 64, 1>(acc, alo, ahi, blo, bhi);
  mma64s8<96, 96, 1>(acc, alo, ahi, blo, bhi);
}
GW90_DEVI void chunk64s8(float (&acc)[32], uint64_t da, uint64_t db) {
  const uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32), blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
  mma64s8<0, 0, 1>(acc, alo, ahi, blo, bhi);
  mma64s8<32, 32, 1>(acc, alo, ahi, blo, bhi);
  mma64s8<64, 64, 1>(acc, alo, ahi, blo, bhi);
  mma64s8<96, 96, 1>(acc, alo, ahi, blo, bhi);
}
GW90_DEVI void chunk64s8Half(float (&acc)[32], uint64_t da, uint64_t db) {
  const uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32), blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
  mma64s8<0, 0, 1>(acc, alo, ahi, blo, bhi);
  mma64s8<32, 32, 1>(acc, alo, ahi, blo, bhi);
}
#endif
#endif

// Preserve the ordinary kernel signatures in default builds.
#if LF_GINW90_ROW2_COMPACT
template <int C, int NW, bool K8Q8, bool PACK = false, bool STATSIN = false, bool VERIFY = false, bool VBIAS = false, bool JOIN = false, bool COLUMN = false, bool W40K = false, bool COMPACT = false>
__global__ void __launch_bounds__(LayMany<C, NW, K8Q8 && PACK, JOIN, W40K, COMPACT>::NTH, 1) ginw90ManyK(const __grid_constant__ Params p) {
#elif LF_GINW90_W40K
template <int C, int NW, bool K8Q8, bool PACK = false, bool STATSIN = false, bool VERIFY = false, bool VBIAS = false, bool JOIN = false, bool COLUMN = false, bool W40K = false>
__global__ void __launch_bounds__(LayMany<C, NW, K8Q8 && PACK, JOIN, W40K>::NTH, 1) ginw90ManyK(const __grid_constant__ Params p) {
#else
template <int C, int NW, bool K8Q8, bool PACK = false, bool STATSIN = false, bool VERIFY = false, bool VBIAS = false, bool JOIN = false, bool COLUMN = false>
__global__ void __launch_bounds__(LayMany<C, NW, K8Q8 && PACK, JOIN>::NTH, 1) ginw90ManyK(const __grid_constant__ Params p) {
#endif
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#if LF_GINW90_W40K
#if !LF_GINW90_ROW2_COMPACT
  constexpr bool COMPACT = false;
#endif
  using LY = LayMany<C, NW, K8Q8 && PACK, JOIN, W40K, COMPACT>;
#else
  using LY = LayMany<C, NW, K8Q8 && PACK, JOIN>;
  constexpr bool W40K = false, COMPACT = false;
#endif
  constexpr bool PACK_E8 = K8Q8 && PACK;
  constexpr bool V_STM = PACK && LF_GINW90_V_STMATRIX;
  constexpr int CP = (C + 127) & ~127;
  constexpr int KC = CP / 128;
#if LF_GINW90_W40K
  constexpr int K_FULL = C / 128;
  // Each join consumer owns its tail until row projection completes.
  // Compact uses a 64-byte swizzle and needs only 4 KiB per group.
  constexpr int X_TAIL = JOIN && !COMPACT ? 8192 : 4096;
#endif
  constexpr int NSL64 = C / 64;         // 5, 6, 7, or 8
  constexpr int NB = (4 * C) / 128, NSL = LY::NSL, SLOT = LY::SLOT_B, ROWS = LY::ROWS;
  constexpr int STG_HALF = LY::STG_HALF, STG_PING = LY::STG_PING;
  constexpr uint32_t SLAB = ROWS * 128u;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX = smem;                             // ROWS rows of CP (or C when W40K) e4m3
  uint8_t* sW = sX + LY::X;                       // weight slots
  uint8_t* sStage = sW + NSL * SLOT;              // two halves of a block (x STG_PING) a warpgroup
  uint64_t* bars = reinterpret_cast<uint64_t*>(sStage + LY::STG);
  uint64_t *wFull = bars, *wEmpty = bars + NSL;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int t64 = PACK && !COLUMN ? (int)p.packRows * ((p.n + 63) / 64) : (int)((p.rows + 63) / 64), tiles = (t64 + NW - 1) / NW;
  const int nIter = tiles > (int)blockIdx.x ? (tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x : 0;
#if LF_GINW90_COEFF_SMEM
  float* const sCoeff = reinterpret_cast<float*>(smem + LY::COEFF_O);
  if constexpr (LY::CACHE_COEFF) {
    // Immutable model coefficients, published by the existing CTA barrier below; no prescaling or rounding.
    if (nIter > 0) {
      for (int ch = tid; ch < C; ch += LY::NTH) {
        sCoeff[ch] = p.gamma[ch];
        sCoeff[C + ch] = p.beta[ch];
        if (p.qb) sCoeff[2 * C + ch] = p.qb[ch];
      }
    }
  }
#endif
  if (tid == 0) {
    for (int s = 0; s < NSL; ++s) { mbar_init(wFull + s, 1); mbar_init(wEmpty + s, 4 * NW); }
    if constexpr (JOIN) for (int i = 0; i < (COMPACT ? 2 : 1) * NW; ++i) mbar_init(bars + 2 * NSL + i, 1);
    fence_barrier_init();
    prefetch_map(&p.tm_o);
#if LF_GOUTW_GIN90 && LF_GINW90_W40K_ROW
      if constexpr (JOIN && W40K) {
        if constexpr (!COMPACT) prefetch_map(&p.rowW);
#if LF_GINW90_ROW2_COMPACT
        if constexpr (COMPACT) prefetch_map(&p.rowX64);
#endif
        prefetch_map(&p.rowX);
      }
#endif
#if LF_GOUTW_LN90
    if constexpr (COLUMN) {
      prefetch_map(&p.rowW); prefetch_map(&p.rowX);
    } else
#endif
    {
      if constexpr (!W40K) { prefetch_map(&p.tm_w); }
      if constexpr (K8Q8) { prefetch_map(&p.tm_o8); }
      if constexpr (!W40K) { if (p.bias) { prefetch_map(&p.tm_wb); } }
      if constexpr (PACK) { prefetch_map(&p.tm_vt); }
    }
  }
  __syncthreads();

  if (wg == 0) {
    // COLUMN has only the output ring and LN. Keep the 384-thread
    // register split uniform. A 24-register producer spills when ptxas
    // unrolls the nine or sixteen weight loads and their wait loops.
    if constexpr (!COLUMN) setmaxnreg_dec<LF_GINW90_FAST && NW == 3 ? 32 : 24>();
    if (warp == 0 && lane == 0) {
#if LF_GINW90_FAST
      uint64_t polLast;
      asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(polLast));
      auto tmaLoadW = [&](void* dst, const CUtensorMap* tm, uint64_t* bar, int c0, int c1) {
        asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6;\n"
                     :: "r"(smem_u32(dst)), "l"(tm), "r"(smem_u32(bar)), "r"(c0), "r"(c1), "r"(0), "l"(polLast) : "memory");
      };
#else
      auto tmaLoadW = [&](void* dst, const CUtensorMap* tm, uint64_t* bar, int c0, int c1) {
        tma_load_3d(dst, tm, bar, c0, c1, 0);
      };
#endif
#if LF_GINW90_W40K
      if constexpr (W40K) {
        auto bulkLoadW = [&](void* dst, const void* src, uint64_t* bar, uint32_t bytes) {
#if LF_GINW90_FAST
          asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                       :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(polLast) : "memory");
#else
          asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                       :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
#endif
        };
        uint32_t w = 0;
        for (int t = 0; t < nIter; ++t) {
          const size_t row0 = ((size_t)blockIdx.x + (size_t)t * gridDim.x) * ROWS;
          const int b0 = JOIN ? -KC : (row0 < p.wRows ? 0 : NB), b1 = p.bias ? NB + 1 : NB;
          for (int b = b0; b < b1; ++b, ++w) {
            const int s = (int)(w & 1u);
            const uint32_t u = w >> 1;
            if (u > 0) { mbar_wait(wEmpty + s, (u - 1) & 1); }
#if LF_GOUTW_GIN90 && LF_GINW90_W40K_ROW
            if (JOIN && b < 0) {
#if LF_GINW90_ROW2_COMPACT
              if constexpr (COMPACT) {
                // packSwzColWres320K stores 128, 128, then 64 output columns.
                const uint32_t bytes = (b == -1) ? SLOT / 2 : SLOT;
                mbar_expect(wFull + s, bytes);
                bulkLoadW(sW + s * SLOT, p.colWres + (b + KC) * SLOT, wFull + s, bytes);
                continue;
              }
#endif
              mbar_expect(wFull + s, (uint32_t)SLOT);
#pragma unroll
              for (int kc = 0; kc < KC; ++kc)
                tmaLoadW(sW + s * SLOT + kc * 16384, &p.rowW, wFull + s, 128 * kc, 128 * (b + KC));
              continue;
            }
#endif
            if (b == NB) {
              mbar_expect(wFull + s, (uint32_t)(16 * C));
              bulkLoadW(sW + s * SLOT, p.w40k + (size_t)4 * C * C, wFull + s, (uint32_t)(16 * C));
            } else {
              constexpr int bytes = 128 * C;
              mbar_expect(wFull + s, (uint32_t)bytes);
              bulkLoadW(sW + s * SLOT, p.w40k + (size_t)b * bytes, wFull + s, (uint32_t)bytes);
            }
          }
        }
      } else
#endif
      {
      uint32_t w = 0;
      for (int t = 0; t < nIter; ++t) {
        const size_t row0 = ((size_t)blockIdx.x + (size_t)t * gridDim.x) * ROWS;
        const int b0 = JOIN ? -KC : (row0 < p.wRows ? 0 : NB), b1 = COLUMN ? 0 : (p.bias ? NB + 1 : NB);
        for (int b = b0; b < b1; ++b) {
          const bool isB = (b == NB);
#pragma unroll
          for (int kc = 0; kc < KC; ++kc, ++w) {
            const int s = w % NSL; const uint32_t u = w / NSL;
            if (u > 0) { mbar_wait(wEmpty + s, (u - 1) & 1); }
            if (isB) {
              mbar_expect(wFull + s, 2048u);
              tmaLoadW(sW + s * SLOT, &p.tm_wb, wFull + s, 128 * kc, 0);
            } else {
              mbar_expect(wFull + s, SLOT);
#if LF_GOUTW_GIN90 || LF_GOUTW_LN90
              if (JOIN && b < 0)
                tmaLoadW(sW + s * SLOT, &p.rowW, wFull + s, 128 * kc, 128 * (b + KC));
              else
#endif
                tmaLoadW(sW + s * SLOT, &p.tm_w, wFull + s, 128 * kc, 128 * b);
            }
          }
        }
      }
      }
    }
    __syncwarp();
    return;
  }

  // JOIN has two consumers. Match ginw90K256's 384-thread split.
  // (24 + 2 * 240) * 128 = 64,512 registers, averaging 168 per lane.
  if constexpr (!COLUMN) { setmaxnreg_inc<JOIN ? (NW == 3 ? 160 : 240) : (NW == 4 ? 112 : 160)>(); }
  const int cw = wg - 1, wiw = warp & 3, g = lane >> 2, q = lane & 3;
  const int sg = lane >> 3, slane = lane & 7;
  const unsigned sgMask = 0xffu << (sg * 8);
  const uint32_t sX_u = smem_u32(sX), sW_u = smem_u32(sW);
  const int bar = 1 + cw;
  const bool elect = wiw == 0 && lane == 0;
  const unsigned n = (unsigned)p.n;
  const float scQ = COLUMN ? 1.f : scaleOf(p.mxQBits), inv = 1.f / (16.f * scQ);
  const float invQ = inv * (p.qScaleLog2e * (LF_QK_BALANCE ? 2.0f : 0.25f)), invK = inv * (LF_QK_BALANCE ? 0.5f : 4.f), invG = inv * 16.f;
  const float invV = PACK ? inv * 0.0625f : K8Q8 ? inv * p.vs : inv;   // (with 8-bit Q, K and G this store writes V alone)
  const float invB = p.bias ? (1.4426950408889634f / (16.f * scaleOf(p.mxBBits))) : 0.f;
  uint32_t w = 0;

  for (int t = 0; t < nIter; ++t) {
    const size_t row0 = ((size_t)blockIdx.x + (size_t)t * gridDim.x) * ROWS;
    const size_t wg0 = row0 + 64 * cw;
    const unsigned KT = (n + 63u) / 64u, wt = (unsigned)(wg0 >> 6), prel = PACK && !COLUMN ? wt / KT : 0u, kt = PACK && !COLUMN ? wt - prel * KT : 0u;
    const unsigned prow = PACK && !COLUMN ? p.pr0 + prel : 0u;   // (absolute pair row; prel indexes the chunk's stores)
    const unsigned pHi = PACK && !COLUMN ? p.prHi : n;             // (rows that store; unpacked and column launches never set prHi)
    if (t > 0) {
      // A padded group still writes both stages but skips every store commit.
      // With no new commit, wait_group.read 1 can leave the last live store reading stage 1.
      if constexpr (STG_PING == 2 || JOIN) {
        if (elect && (JOIN || prow >= pHi)) tma_wait_all();
      }
      named_bar_sync(bar, 128);
    }

    uint8_t* const residual = sStage + cw * LY::GROUP;
    auto* const moments = JOIN ? reinterpret_cast<float2*>(bars + 32) + 64 * cw : nullptr;
    auto products = [&](auto&& one) {
#if LF_GOUTW_GIN90 && LF_GINW90_W40K && LF_GINW90_W40K_ROW
      if constexpr (JOIN && W40K) {
        const int s = (int)(w & 1u);
        mbar_wait(wFull + s, (w >> 1) & 1u);
        wgmma_fence();
#pragma unroll
        for (int kc = 0; kc < KC; ++kc)
          one(kc, smem_desc128(sX_u + (uint32_t)kc * SLAB + (uint32_t)(cw * 8192)),
                  smem_desc128(sW_u + (uint32_t)(s * SLOT + kc * 16384)));
        wgmma_commit();
        wgmma_wait0();
        __syncwarp();
        if (lane == 0) { mbar_arrive(wEmpty + s); }
        ++w;
        return;
      }
#endif
#pragma unroll
      for (int kc = 0; kc < KC; ++kc, ++w) {
        const int s = w % NSL;
        mbar_wait(wFull + s, (w / NSL) & 1);
        wgmma_fence();
        one(kc, smem_desc128(sX_u + (uint32_t)kc * SLAB + (uint32_t)(cw * 8192)), smem_desc128(sW_u + (uint32_t)(s * SLOT)));
        wgmma_commit();
        if (kc) {
          wgmma_wait1();
          __syncwarp();
          if (lane == 0) { mbar_arrive(wEmpty + (w - 1) % NSL); }
        }
      }
      wgmma_wait0();
      __syncwarp();
      if (lane == 0) { mbar_arrive(wEmpty + (w - 1) % NSL); }
    };

#if LF_GOUTW_GIN90 || LF_GOUTW_LN90
    // The row-to-column join gathers strided columns. The column output
    // is already in physical pair order, so both of its maps are flat.
    if constexpr (JOIN) {
      static_assert(PACK_E8 && !VERIFY &&
                    ((NW == 3 && C == 256) ||
                     (NW == 2 && (C == 320 || C == 448 || (LF_GOUTW384_BRIDGE && C == 384)))));
      auto* ready = bars + 2 * NSL + cw;
      const int p1 = COLUMN ? (int)wg0 : (int)prow, p2 = COLUMN ? 0 : (int)(kt * 64);
      if (elect) {
        auto* resReady = COMPACT ? ready + NW : ready;
        mbar_expect(ready, COMPACT ? C * 64 : (KC + NSL64) * 8192);
#pragma unroll
        for (int kc = 0; kc < (COMPACT ? KC - 1 : KC); ++kc)
          tma_load_3d(sX + kc * SLAB + cw * 8192, &p.rowX, ready, kc * 128, p1, p2);
#if LF_GINW90_ROW2_COMPACT
        if constexpr (COMPACT) {
          tma_load_3d(sX + 2 * SLAB + cw * X_TAIL, &p.rowX64, ready, 256, p1, p2);
          mbar_expect(resReady, NSL64 * 8192);
        }
#endif
#pragma unroll
        for (int sl = 0; sl < NSL64; ++sl)
          tma_load_3d(residual + sl * 8192, &p.tm_o, resReady, sl * 64, p1, p2);
      }
      mbar_wait(ready, t & 1);
      const int y = 16 * wiw + g;
      float s0 = 0.f, ss0 = 0.f, s1 = 0.f, ss1 = 0.f;
      auto addResidual = [&](int b, auto& acc) {
        // Match goutw90K's increasing block order, BF16 rounding and
        // four-lane reduction. Only the 64 live columns of the tail exist.
#pragma unroll
        for (int j = 0; j < int(sizeof(acc) / (4 * sizeof(float))); ++j) {
          if constexpr ((C % 128) == 64) { if (b == KC - 1 && j >= 8) { break; } }
          auto* lo = reinterpret_cast<uint32_t*>(residual + (2 * b + j / 8) * 8192 +
                                                  swz128(y, (j & 7) * 16) + 4 * q);
          auto write = [&](uint32_t* dst, int elem, float& s, float& ss) {
            const uint32_t old = *dst;
            const float a = bflo(old) + (acc[elem] * p.rowAlpha + 0.f);
            const float d = bfhi(old) + (acc[elem + 1] * p.rowAlpha + 0.f);
            uint32_t out;
            asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(d), "f"(a));
            *dst = out;
            if constexpr (STATSIN) {
              const float x = bflo(out), z = bfhi(out);
              s += x + z;
              ss = fmaf(x, x, fmaf(z, z, ss));
            }
          };
          write(lo, 4 * j, s0, ss0);
          write(lo + 8 * 128 / 4, 4 * j + 2, s1, ss1);
        }
      };
#if LF_GINW90_ROW2_COMPACT
      if constexpr (COMPACT) {
        const uint64_t a0 = smem_desc128(sX_u + cw * 8192u);
        const uint64_t a1 = smem_desc128(sX_u + SLAB + cw * 8192u);
        const uint64_t a2 = smem_desc64(sX_u + 2 * SLAB + cw * X_TAIL);
        // Keep the ring phase continuous into the column projection.
        auto project = [&](int b, auto& acc) {
          const unsigned slot = w & 1u;
          const uint32_t base = sW_u + slot * SLOT;
          mbar_wait(wFull + slot, (w >> 1) & 1u);
          wgmma_fence();
          if constexpr (sizeof(acc) == 64 * sizeof(float)) {
            chunk128s8z(acc, a0, smem_desc128(base));
            chunk128s8<0>(acc, a1, smem_desc128(base + 16384));
            chunk128s8Half(acc, a2, smem_desc64(base + 32768));
          } else {
            chunk64s8z(acc, a0, smem_desc128(base));
            chunk64s8(acc, a1, smem_desc128(base + 8192));
            chunk64s8Half(acc, a2, smem_desc64(base + 16384));
          }
          wgmma_commit();
          wgmma_wait0();
          fence_regs(acc);
          __syncwarp();
          if (lane == 0) mbar_arrive(wEmpty + slot);
          ++w;
          if (b == 0) mbar_wait(ready + NW, t & 1);
          addResidual(b, acc);
        };
        float full[64], tail[32];
        project(0, full);
        project(1, full);
        project(2, tail);
      } else
#endif
      {
#pragma unroll 1
      for (int b = 0; b < KC; ++b) {
        float acc[64];
        products([&](int kc, uint64_t dx, uint64_t dw) {
          if (!kc) { chunk128s8z(acc, dx, dw); }
          else if constexpr ((C % 128) == 64) {
            if (kc == KC - 1) { chunk128s8Half(acc, dx, dw); }
            else { chunk128s8<0>(acc, dx, dw); }
          } else { chunk128s8<0>(acc, dx, dw); }
        });
        fence_regs(acc);
        addResidual(b, acc);
      }
      }
      if constexpr (STATSIN) {
#pragma unroll
        for (int o = 1; o <= 2; o <<= 1) {
          s0 += __shfl_xor_sync(~0u, s0, o); ss0 += __shfl_xor_sync(~0u, ss0, o);
          s1 += __shfl_xor_sync(~0u, s1, o); ss1 += __shfl_xor_sync(~0u, ss1, o);
        }
        if (!q) {
          moments[y] = make_float2(s0, ss0);
          moments[y + 8] = make_float2(s1, ss1);
        }
      }
      fence_proxy_async();
      named_bar_sync(bar, 128);
      // Overlap the pair store with read-only normalization.
      if (elect && (COLUMN ? wg0 < p.rows : prow < n)) {
#pragma unroll
        for (int sl = 0; sl < NSL64; ++sl)
          tma_store_3d(&p.tm_o, residual + sl * 8192, sl * 64, p1, p2);
        tma_commit();
      }
      if constexpr (COLUMN) {
        // lnPairE4K<320,448> assigns one warp per row and one BF16 pair
        // per lane per slab. Keep its two reductions and affine order.
        // All reads of this group's X have retired. Stage the normalized
        // bytes there and put them back over the same disjoint flat rows.
        float2 gain[NSL64], offset[NSL64];
#pragma unroll
        for (int sl = 0; sl < NSL64; ++sl) {
          const int ch = 64 * sl + 2 * lane;
          gain[sl] = __ldg(reinterpret_cast<const float2*>(p.gamma + ch));
          offset[sl] = __ldg(reinterpret_cast<const float2*>(p.beta + ch));
        }
#pragma unroll 2
        for (int row = wiw; row < 64; row += 4) {
          float v[2 * NSL64], s = 0.f, ss = 0.f;
#pragma unroll
          for (int sl = 0; sl < NSL64; ++sl) {
            const auto raw = *reinterpret_cast<const uint32_t*>(residual + sl * 8192 + swz128(row, 4 * lane));
            v[2 * sl] = bflo(raw); v[2 * sl + 1] = bfhi(raw);
          }
#pragma unroll
          for (int e = 0; e < 2 * NSL64; ++e) s += v[e];
#pragma unroll
          for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
          const float mean = s * (1.f / C);
#pragma unroll
          for (int e = 0; e < 2 * NSL64; ++e) { const float d = v[e] - mean; ss = fmaf(d, d, ss); }
#pragma unroll
          for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(~0u, ss, o);
          const float r = rsqrtf(ss * (1.f / C) + 1e-5f), nmr = -mean * r;
#pragma unroll
          for (int sl = 0; sl < NSL64; ++sl) {
            const uint16_t val = (uint16_t)cvt_e4x2(
                fmaf(fmaf(v[2 * sl], r, nmr), gain[sl].x, offset[sl].x) * 16.f,
                fmaf(fmaf(v[2 * sl + 1], r, nmr), gain[sl].y, offset[sl].y) * 16.f);
            const uint32_t col = (sl & 1) * 64 + lane * 2;
            *reinterpret_cast<uint16_t*>(sX + (sl >> 1) * SLAB + cw * 8192 + swz128(row, col)) = val;
          }
        }
        fence_proxy_async();
        named_bar_sync(bar, 128);
        if (elect && wg0 < p.rows) {
#pragma unroll
          for (int kc = 0; kc < KC; ++kc)
            tma_store_3d(&p.rowX, sX + kc * SLAB + cw * 8192, kc * 128, (int)wg0, 0);
          tma_commit();
        }
        // The next iteration and the kernel exit drain both stores.
        continue;
      }
    }
#endif

    // ---- 8-lane/row LDG.128 -> STS.64 fused bf16->e4m3 LayerNorm (4 rows/warp in parallel, zero STS.16!)
    {
      const size_t base = wg0 + 16 * wiw;
      constexpr int BURST = (LF_GINW90_FAST && !VERIFY && STATSIN && C <= 384) ? 2 : 1;
#if LF_GINW90_FAST
      uint64_t polFirst = 0ull;
      if constexpr (STATSIN) {
        asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(polFirst));
      }
      auto loadPair16 = [&](const __nv_bfloat16* ptr) -> uint4 {
        if constexpr (STATSIN) {
          uint4 v;
          asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n"
                       : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr), "l"(polFirst));
          return v;
        } else {
          return __ldg(reinterpret_cast<const uint4*>(ptr));
        }
      };
#else
      auto loadPair16 = [&](const __nv_bfloat16* ptr) -> uint4 {
        return __ldg(reinterpret_cast<const uint4*>(ptr));
      };
#endif
#pragma unroll 1
      for (int u0 = 0; u0 < 16; u0 += 4 * BURST) {
        uint4 rawB[BURST][NSL64];
#pragma unroll
        for (int br = 0; br < BURST; ++br) {
          const int u4 = u0 + 4 * br;
          const size_t qq = base + u4 + sg;
          size_t src = p.q0 + qq;
          bool ok = qq < p.rows;
          const int key = 4 * sg + u4 / 4;
          if constexpr (PACK) {
            const unsigned tok = V_STM ? kt * 64u + 16u * wiw + key : kt * 64u + 16u * wiw + u4 + sg;
            ok = tok < n && prow < n;
            src = p.tr ? (size_t)tok * n + prow : (size_t)prow * n + tok;
          } else if (p.tr) { const unsigned U = (unsigned)src, a = U / n; src = (size_t)(U - a * n) * n + a; }
          const __nv_bfloat16* rp = p.pair + src * C;
#pragma unroll
          for (int sl = 0; sl < NSL64; ++sl) {
            if constexpr (JOIN) {
              const int y = 16 * wiw + (V_STM ? key : u4 + sg);
              const uint8_t* tile = residual + sl * 8192;
              rawB[br][sl] = *reinterpret_cast<const uint4*>(tile + swz128(y, 16 * slane));
            } else {
              rawB[br][sl] = ok ? loadPair16(rp + sl * 64 + (slane << 3)) : make_uint4(0u, 0u, 0u, 0u);
            }
          }
        }
#pragma unroll
        for (int br = 0; br < BURST; ++br) {
        const int u4 = u0 + 4 * br;
        const size_t qq = base + u4 + sg;
        size_t src = p.q0 + qq;
        bool ok = qq < p.rows;
        const int key = 4 * sg + u4 / 4;
        if constexpr (PACK) {
          const unsigned tok = V_STM ? kt * 64u + 16u * wiw + key : kt * 64u + 16u * wiw + u4 + sg;
          ok = tok < n && prow < n;
          src = p.tr ? (size_t)tok * n + prow : (size_t)prow * n + tok;
        } else if (p.tr) { const unsigned U = (unsigned)src, a = U / n; src = (size_t)(U - a * n) * n + a; }
        const uint4 (&raw)[NSL64] = rawB[br];
        float s = 0.f, ss = 0.f;
#pragma unroll
        for (int sl = 0; sl < NSL64; ++sl) {
          const uint4 x = raw[sl];
          auto add = [&](uint32_t u) { const float a = bflo(u), b = bfhi(u); s += a; ss = fmaf(a, a, ss); s += b; ss = fmaf(b, b, ss); };
          // STATSIN: the producing gout already summed and squared these channels. VERIFY keeps the
          // reduction so the output stays bit-identical and the two can be compared.
          if constexpr (!STATSIN) { add(x.x); add(x.y); add(x.z); add(x.w); }
          else { (void)add; }
        }
        if constexpr (STATSIN) {
          // The eight lanes of a row group share src, so this is ONE broadcast load per row, not
          // eight, and it replaces the whole eight-lane butterfly below. Loaded after the transpose
          // that produced src, and guarded by ok, so it indexes the row being normalised (KITE,
          // issue 5 #8107967882).
          if constexpr (JOIN) {
            const int y = 16 * wiw + (V_STM ? key : u4 + sg);
            const float2 st = moments[y];
            s = st.x; ss = st.y;
          } else {
            if (ok) { const float2 st = __ldg(p.statsIn + src); s = st.x; ss = st.y; }
          }
        } else {
#pragma unroll
          for (int o = 4; o; o >>= 1) {
            s += __shfl_xor_sync(sgMask, s, o);
            ss += __shfl_xor_sync(sgMask, ss, o);
          }
        }
        // VERIFY (LF_GIN_VERIFY): the reduction above ran and IS used, so output is bit-identical
        // to stock; the moments are loaded only to be compared. A transposed read is in bounds and
        // exact in either tree, so an A/B's md5 cannot tell a correct reader from a wrong one -
        // this can. It also answers the stale-sink case without knowing where the schedule chunks
        // (KITE, issue 5 #8110502435): rows compared is reported alongside mismatches, so a run
        // that never armed is distinguishable from one that armed and agreed.
        // A tolerance on the MOMENTS is not a tolerance on what the moments are used for
        // (KITE, issue 5 #8112777578). At C=320 a row [1.5, 1, ..., 1] has (320.5, 321.25) and
        // its all-ones neighbour (320, 320): 0.156% and 0.389% apart, both inside 1%, yet the
        // variance is a small difference of two large numbers and goes 7.788e-4 -> 0, so the
        // first channel normalises to 17.7470 instead of 158.1139, a difference of 140.3669 (the
        // 1e-5f below is in BOTH variances, as the consumer has it). The check that matters is on the
        // normalised channel, so that is what is measured here; the moment check is kept, with
        // its comparisons inverted so that a NaN fails them instead of passing.
        if constexpr (VERIFY) {
          if (ok && p.statsIn) {
            // The injected swap moves ONLY what the comparison reads, so the kernel's own output
            // is untouched and the arm stays a pure measurement of the predicate. XOR 1 takes the
            // neighbouring pair element, guarded so an odd n cannot step past the plane.
            const size_t vsrc = (p.statsSwap && (src ^ (size_t)1) < (size_t)p.n * (size_t)p.n)
                                    ? (src ^ (size_t)1) : src;
            const float2 st = __ldg(p.statsIn + vsrc);
            // Counted HERE, before the warp max and before anything derived from st
            // (KITE, issue 5 #8112820000): a NaN moment makes every difference below NaN, and
            // fmaxf returns its finite operand, so the maximum would quietly drop it.
            const bool nf = !isfinite(st.x) || !isfinite(st.y);
            if (nf && slane == 0) atomicAdd(p.vcnt + 2, 1ull);
            const float mR = st.x * (1.f / C);
            const float rR = rsqrtf(fmaxf(st.y * (1.f / C) - mR * mR, 0.f) + 1e-5f), nR = -mR * rR;
            const float mL = s * (1.f / C);
            const float rL = rsqrtf(fmaxf(ss * (1.f / C) - mL * mL, 0.f) + 1e-5f), nL = -mL * rL;
            float worst = 0.f;
#pragma unroll
            for (int sl = 0; sl < NSL64; ++sl) {
              auto d = [&](uint32_t u) {
                const float a = bflo(u), b = bfhi(u);
                worst = fmaxf(worst, fabsf(fmaf(a, rR, nR) - fmaf(a, rL, nL)));
                worst = fmaxf(worst, fabsf(fmaf(b, rR, nR) - fmaf(b, rL, nL)));
              };
              d(raw[sl].x); d(raw[sl].y); d(raw[sl].z); d(raw[sl].w);
            }
#pragma unroll
            for (int o = 4; o; o >>= 1) worst = fmaxf(worst, __shfl_xor_sync(sgMask, worst, o));
            if (slane == 0) {
              atomicAdd(p.vcnt + 0, 1ull);                       // rows compared, the coverage count
              // worst normalised-channel difference over the whole run, as an ordered bit
              // pattern (valid for non-negative floats; a NaN sorts above every finite one)
              if (worst > 0.f || isnan(worst))
                atomicMax(p.vcnt + 3, (unsigned long long)__float_as_uint(worst));
              const bool bad = nf || !(fabsf(st.x - s) <= 1e-2f * fmaxf(1.f, fabsf(s))) ||
                                     !(fabsf(st.y - ss) <= 1e-2f * fmaxf(1.f, fabsf(ss)));
              if (bad) {
                const unsigned long long m = atomicAdd(p.vcnt + 1, 1ull);
                if (m < 5) printf("GIN-VERIFY MISMATCH src=%llu reduced=(%.4f,%.4f) stats=(%.4f,%.4f) worstNorm=%.4f\n",
                                  (unsigned long long)src, s, ss, st.x, st.y, worst);
              }
            }
          }
        }
        const float mean = s * (1.f / C);
        const float r = rsqrtf(fmaxf(ss * (1.f / C) - mean * mean, 0.f) + 1e-5f);
        const float nmr = -mean * r;
        const uint32_t trow = V_STM ? 64 * cw + 16 * wiw + packSlot(key) : 64 * cw + 16 * wiw + u4 + sg;
#pragma unroll
        for (int sl = 0; sl < NSL64; ++sl) {
          const int ch = sl * 64 + (slane << 3);
#if LF_GINW90_COEFF_SMEM
          const float4 g0 = LY::CACHE_COEFF ? *reinterpret_cast<const float4*>(sCoeff + ch) : __ldg(reinterpret_cast<const float4*>(p.gamma + ch));
          const float4 g1 = LY::CACHE_COEFF ? *reinterpret_cast<const float4*>(sCoeff + ch + 4) : __ldg(reinterpret_cast<const float4*>(p.gamma + ch + 4));
          const float4 b0 = LY::CACHE_COEFF ? *reinterpret_cast<const float4*>(sCoeff + C + ch) : __ldg(reinterpret_cast<const float4*>(p.beta + ch));
          const float4 b1 = LY::CACHE_COEFF ? *reinterpret_cast<const float4*>(sCoeff + C + ch + 4) : __ldg(reinterpret_cast<const float4*>(p.beta + ch + 4));
#else
          const float4 g0 = __ldg(reinterpret_cast<const float4*>(p.gamma + ch));
          const float4 g1 = __ldg(reinterpret_cast<const float4*>(p.gamma + ch + 4));
          const float4 b0 = __ldg(reinterpret_cast<const float4*>(p.beta + ch));
          const float4 b1 = __ldg(reinterpret_cast<const float4*>(p.beta + ch + 4));
#endif
          const uint32_t w0 = cvt_e4x2(fmaf(fmaf(bflo(raw[sl].x), r, nmr), g0.x, b0.x) * 16.f, fmaf(fmaf(bfhi(raw[sl].x), r, nmr), g0.y, b0.y) * 16.f) |
                              (cvt_e4x2(fmaf(fmaf(bflo(raw[sl].y), r, nmr), g0.z, b0.z) * 16.f, fmaf(fmaf(bfhi(raw[sl].y), r, nmr), g0.w, b0.w) * 16.f) << 16);
          const uint32_t w1 = cvt_e4x2(fmaf(fmaf(bflo(raw[sl].z), r, nmr), g1.x, b1.x) * 16.f, fmaf(fmaf(bfhi(raw[sl].z), r, nmr), g1.y, b1.y) * 16.f) |
                              (cvt_e4x2(fmaf(fmaf(bflo(raw[sl].w), r, nmr), g1.z, b1.z) * 16.f, fmaf(fmaf(bfhi(raw[sl].w), r, nmr), g1.w, b1.w) * 16.f) << 16);
          const uint32_t s128 = (uint32_t)(sl >> 1), h64 = (uint32_t)(sl & 1);
#if LF_GINW90_W40K
          if constexpr (W40K) {
            if (sl < 2 * K_FULL) {
              const uint32_t cb = h64 * 64u + (uint32_t)(slane << 3);
              const uint32_t off = swz128(trow, cb & ~15u) + (cb & 15u);
              asm volatile("st.shared.v2.b32 [%0], {%1,%2};\n"
                           :: "r"(sX_u + s128 * SLAB + off), "r"(w0), "r"(w1) : "memory");
            } else {
              if constexpr ((C & 127) != 0) {
                const uint32_t off = swz64(trow, (uint32_t)(slane << 3)) + (JOIN && !COMPACT ? (uint32_t)cw * 4096u : 0u);
                asm volatile("st.shared.v2.b32 [%0], {%1,%2};\n"
                             :: "r"(sX_u + (uint32_t)K_FULL * SLAB + off), "r"(w0), "r"(w1) : "memory");
              }
            }
          } else
#endif
          {
            const uint32_t cb = h64 * 64u + (uint32_t)(slane << 3);
            const uint32_t off = swz128(trow, cb & ~15u) + (cb & 15u);
            asm volatile("st.shared.v2.b32 [%0], {%1,%2};\n"
                         :: "r"(sX_u + s128 * SLAB + off), "r"(w0), "r"(w1) : "memory");
          }
        }
        if constexpr (!W40K && (C == 320 || C == 448)) {
          const uint32_t cbz = 64u + (uint32_t)(slane << 3);
          const uint32_t offz = swz128(trow, cbz & ~15u) + (cbz & 15u);
          asm volatile("st.shared.v2.b32 [%0], {%1,%2};\n"
                       :: "r"(sX_u + (uint32_t)(KC - 1) * SLAB + offz), "r"(0u), "r"(0u) : "memory");
        }
        }
      }
    }
    // Every lane has loaded the residual. Drain its async store before
    // any warp reuses the same bytes for a packed output.
    if constexpr (JOIN) if (elect) tma_wait_all();
    fence_proxy_async();
    named_bar_sync(bar, 128);

    auto epilogue128 = [&](float (&acc)[64], int b, auto&& mid, auto&& post) {
      fence_regs(acc);
      const int mtx = lane >> 3;
      const int srow = V_STM ? 16 * wiw + packRow(lane & 15) : 16 * wiw + (lane & 7) + 8 * (mtx & 1);
      const int ping = (STG_PING == 2) ? (b & 1) : 0;
      const uint32_t sw64 = (uint32_t)((srow >> 1) & 3);
      [[maybe_unused]] const uint32_t sw128 = (uint32_t)(srow & 7);
      // TMA and bulk stores must read the very stage that the lanes wrote.
      uint8_t* const stage = residual + ping * 2 * STG_HALF;
      const uint32_t sb_u = smem_u32(stage);
      const bool wide = prow < pHi;
      auto secOf = [&](int h) { return (128 * b + 64 * h) / C; };
      uint32_t o[2][PACK_E8 ? 8 : 16];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int col0 = 128 * b + 64 * h, sec = secOf(h), loc0 = col0 - sec * C;
        if (K8Q8 && sec != 2) {
          const float sc = (sec == 0) ? invQ : (sec == 1 ? invK : invG);
          const bool gate = (sec == 3) && (p.qb != nullptr);
#pragma unroll
          for (int c = 0; c < 8; c += 2) {
            const int cc = 8 * h + c;
            float b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
            if (gate) {
#if LF_GINW90_COEFF_SMEM
              const float4 bv = LY::CACHE_COEFF ? *reinterpret_cast<const float4*>(sCoeff + 2 * C + loc0 + 8 * c + 4 * q) : __ldg(reinterpret_cast<const float4*>(p.qb + loc0 + 8 * c + 4 * q));
#else
              const float4 bv = __ldg(reinterpret_cast<const float4*>(p.qb + loc0 + 8 * c + 4 * q));
#endif
              b0 = bv.x * 16.f; b1 = bv.y * 16.f; b2 = bv.z * 16.f; b3 = bv.w * 16.f;
            }
            const uint32_t eA0 = cvt_e4x2(fmaf(acc[4 * cc], sc, b0), fmaf(acc[4 * cc + 1], sc, b1));
            const uint32_t eB0 = cvt_e4x2(fmaf(acc[4 * cc + 2], sc, b0), fmaf(acc[4 * cc + 3], sc, b1));
            const uint32_t eA1 = cvt_e4x2(fmaf(acc[4 * (cc + 1)], sc, b2), fmaf(acc[4 * (cc + 1) + 1], sc, b3));
            const uint32_t eB1 = cvt_e4x2(fmaf(acc[4 * (cc + 1) + 2], sc, b2), fmaf(acc[4 * (cc + 1) + 3], sc, b3));
            o[h][c] = eA0 | (eA1 << 16);
            o[h][c + 1] = eB0 | (eB1 << 16);
          }
        } else if (PACK) {       // (as ginw90K256: a head's 32 channels x 64 keys of e4m3, 2 KB, the keys in a fragment's order)
#pragma unroll
          for (int c = 0; c < 8; ++c) {
            const int cc = 8 * h + c;
            const uint32_t v = packV<VBIAS>(acc + 4 * cc, invV, g, p, loc0 + 8 * c + 2 * q);
#if LF_GINW90_V_STMATRIX
            o[h][c] = v;
#else
            const uint32_t x = __shfl_xor_sync(0xffffffffu, v, 4);
            o[h][c] = (g & 1) ? __byte_perm(x, v, 0x7351u) : __byte_perm(v, x, 0x6240u);
#endif
          }
        } else {
          const bool gate = !K8Q8 && (sec == 3) && (p.qb != nullptr);
#pragma unroll
          for (int c = 0; c < 8; ++c) {
            const int cc = 8 * h + c;
            float b0 = 0.f, b1 = 0.f;
            if (gate) {
#if LF_GINW90_COEFF_SMEM
              const float2 bv = LY::CACHE_COEFF ? *reinterpret_cast<const float2*>(sCoeff + 2 * C + loc0 + 8 * c + 2 * q) : __ldg(reinterpret_cast<const float2*>(p.qb + loc0 + 8 * c + 2 * q));
#else
              const float2 bv = __ldg(reinterpret_cast<const float2*>(p.qb + loc0 + 8 * c + 2 * q));
#endif
              b0 = bv.x; b1 = bv.y;
            }
            if constexpr (!PACK_E8) {
              o[h][2 * c] = pack_h2(fmaf(acc[4 * cc], invV, b0), fmaf(acc[4 * cc + 1], invV, b1));
              o[h][2 * c + 1] = pack_h2(fmaf(acc[4 * cc + 2], invV, b0), fmaf(acc[4 * cc + 3], invV, b1));
            }
          }
        }
      }
      mid();
      if constexpr (STG_PING == 2) { tma_wait_read1(); }
      else { tma_wait_all(); }
      named_bar_sync(bar, 128);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int sec = secOf(h);
        const uint32_t sb = sb_u + (uint32_t)(h * STG_HALF);
        if (K8Q8 && sec != 2) {
#pragma unroll
          for (int c2 = 0; c2 < 2; ++c2) {
            const uint32_t gran = (uint32_t)(2 * c2 + (mtx >> 1));
            const uint32_t at = PACK && sec == 1 ? (uint32_t)c2 * 2048u + (uint32_t)srow * 32u + (((uint32_t)(mtx >> 1) ^ (((uint32_t)srow >> 2) & 1u)) << 4)
                                                 : (uint32_t)srow * 64u + ((gran ^ sw64) << 4);
            stsm_x4(sb + at, o[h][4 * c2], o[h][4 * c2 + 1], o[h][4 * c2 + 2], o[h][4 * c2 + 3]);
          }
        } else if (PACK) {
#if LF_GINW90_V_STMATRIX
          storeV(sb, wiw, lane, o[h]);
#else
          const uint32_t kOff = (uint32_t)(16 * wiw + 4 * (g >> 1));
#pragma unroll
          for (int c = 0; c < 8; ++c) {
            const uint32_t chan = (uint32_t)(8 * (c & 3) + 2 * q + (g & 1));
            asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(sb + (uint32_t)(c >> 2) * 2048u + chan * 64u + (kOff ^ (((chan >> 1) & 3u) << 4))), "r"(o[h][c]) : "memory");
          }
#endif
        } else {
          if constexpr (!PACK_E8) {
#pragma unroll
            for (int c2 = 0; c2 < 4; ++c2) {
              const uint32_t gran = (uint32_t)(2 * c2 + (mtx >> 1));
              stsm_x4(sb + (uint32_t)srow * 128u + ((gran ^ sw128) << 4), o[h][4 * c2], o[h][4 * c2 + 1], o[h][4 * c2 + 2], o[h][4 * c2 + 3]);
            }
          }
        }
      }
      fence_proxy_async();
      named_bar_sync(bar, 128);
      post();
      if (elect && wide) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int col0 = 128 * b + 64 * h, sec = secOf(h), loc0 = col0 - sec * C;
          [[maybe_unused]] const uint32_t sb = sb_u + (uint32_t)(h * STG_HALF);
          const void* sp = stage + h * STG_HALF;
          if constexpr (PACK) {
#ifndef LF_GINW90_ST_EF
#define LF_GINW90_ST_EF 0
#endif
#if LF_GINW90_ST_EF
            uint64_t stPolEf;
            asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(stPolEf));
            if (sec == 1) {
              const uint64_t d = (uint64_t)(p.kvPack + (((size_t)(prel >> 2) * KT + kt) * p.heads + (loc0 >> 5)) * 16384u + (prel & 3u) * 2048u);
              asm volatile("cp.async.bulk.global.shared::cta.bulk_group.L2::cache_hint [%0], [%1], %2, %3;\n" :: "l"(d), "r"(sb), "r"(2048u), "l"(stPolEf) : "memory");
              asm volatile("cp.async.bulk.global.shared::cta.bulk_group.L2::cache_hint [%0], [%1], %2, %3;\n" :: "l"(d + 16384u), "r"(sb + 2048u), "r"(2048u), "l"(stPolEf) : "memory");
            } else if (sec == 2) {
              asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group.L2::cache_hint [%0, {%2, %3, %4}], [%1], %5;\n" :: "l"(&p.tm_vt), "r"(smem_u32(sp)), "r"((int)((prel & 3u) * 128u)), "r"(0), "r"((int)(((prel >> 2) * KT + kt) * (unsigned)p.heads) + (loc0 >> 5)), "l"(stPolEf) : "memory");
            } else {
              asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group.L2::cache_hint [%0, {%2, %3, %4}], [%1], %5;\n" :: "l"(&p.tm_o8), "r"(smem_u32(sp)), "r"((sec == 0 ? 0 : C) + loc0), "r"((int)(kt * 64u)), "r"((int)prel), "l"(stPolEf) : "memory");
            }
#else
            if (sec == 1) {
              const uint64_t d = (uint64_t)(p.kvPack + (((size_t)(prel >> 2) * KT + kt) * p.heads + (loc0 >> 5)) * 16384u + (prel & 3u) * 2048u);
              bulk_store(d, sb, 2048u); bulk_store(d + 16384u, sb + 2048u, 2048u);
            } else if (sec == 2) {
              tma_store_3d(&p.tm_vt, sp, (int)((prel & 3u) * 128u), 0, (int)(((prel >> 2) * KT + kt) * (unsigned)p.heads) + (loc0 >> 5));
            } else {
              tma_store_3d(&p.tm_o8, sp, (sec == 0 ? 0 : C) + loc0, (int)(kt * 64u), (int)prel);
            }
#endif
          } else if (K8Q8 && sec != 2) {
            tma_store_3d(&p.tm_o8, sp, (sec == 0) ? loc0 : (sec == 1 ? (2 * C + loc0) : (6 * C + loc0)), (int)wg0, 0);
          } else {
            tma_store_3d(&p.tm_o, sp, col0, (int)wg0, 0);
          }
        }
        tma_commit();
      }
    };

    auto storeBias16 = [&](float (&acc)[8]) {
      fence_regs(acc);
#if LF_GINW90_BIAS_RES
      restoreBias<C>(p, acc, q);
#endif
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const size_t row = wg0 + 16 * wiw + g + 8 * rr;
        unsigned qa, qb_;
        if constexpr (PACK) {
          qa = prow;
          qb_ = V_STM ? kt * 64u + 16u * wiw + packRow(g + 8 * rr) : kt * 64u + 16u * wiw + g + 8u * rr;
          if (qb_ >= n || qa >= n) { continue; }
        } else {
          if (row >= p.rows) { continue; }
          const unsigned Q = (unsigned)(p.q0 + row); qa = Q / n; qb_ = Q - qa * n;
        }
        const unsigned a = p.tr ? qb_ : qa, b_ = p.tr ? qa : qb_;
        const size_t i = p.swap ? b_ : a, jj = p.swap ? a : b_;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int h = 8 * c + 2 * q + e;
            if (h < p.heads) { p.bias[((size_t)h * n + i) * p.stride + jj] = __float2half(invB * acc[4 * c + 2 * rr + e]); }
          }
        }
      }
    };

    if (row0 < p.wRows) {
      float acc[64];
#if LF_GINW90_W40K
      if constexpr (W40K) {
        auto issue40 = [&]() {
          const int s = (int)(w & 1u);
          mbar_wait(wFull + s, (w >> 1) & 1u);
          wgmma_fence();
#pragma unroll
          for (int kc = 0; kc < K_FULL; ++kc) {
            const uint64_t dx = smem_desc128(sX_u + (uint32_t)kc * SLAB + (uint32_t)(cw * 8192));
            const uint64_t dw = smem_desc128(sW_u + (uint32_t)(s * SLOT + kc * 16384));
            if (kc == 0) chunk128s8z(acc, dx, dw);
            else chunk128s8<0>(acc, dx, dw);
          }
          if constexpr ((C & 127) != 0) {
            const uint64_t dx = smem_desc64(sX_u + (uint32_t)K_FULL * SLAB + (uint32_t)(cw * X_TAIL));
            const uint64_t dw = smem_desc64(sW_u + (uint32_t)(s * SLOT + K_FULL * 16384));
            chunk128s8Half(acc, dx, dw);
          }
          wgmma_commit();
          ++w;
        };
        auto retire40 = [&]() {
          wgmma_wait0();
          __syncwarp();
          if (lane == 0) { mbar_arrive(wEmpty + ((w - 1) & 1u)); }
        };
        issue40();
        retire40();
#pragma unroll 1
        for (int b = 0; b < NB - 1; ++b) epilogue128(acc, b, issue40, retire40);
        epilogue128(acc, NB - 1, [] {}, [] {});
      } else
#endif
      {
      auto issue = [&]() {
#pragma unroll
        for (int kc = 0; kc < KC; ++kc, ++w) {
          const int s = w % NSL;
          mbar_wait(wFull + s, (w / NSL) & 1);
          wgmma_fence();
          const uint64_t dx = smem_desc128(sX_u + (uint32_t)kc * SLAB + (uint32_t)(cw * 8192)), dw = smem_desc128(sW_u + (uint32_t)(s * SLOT));
          if (kc == 0) chunk128s8z(acc, dx, dw);
          else if ((C % 128) == 64 && kc == KC - 1) chunk128s8Half(acc, dx, dw);
          else chunk128s8<0>(acc, dx, dw);
          wgmma_commit();
        }
      };
      auto retire = [&]() {
        wgmma_wait0();
        __syncwarp();
        if (lane == 0) {
#pragma unroll
          for (int k = KC; k >= 1; --k) mbar_arrive(wEmpty + (w - k) % NSL);
        }
      };
      if constexpr (NSL >= (LF_GINW90_FAST ? KC + 1 : 2 * KC)) {     // producer stays ahead of consumer epilogue across all widths (256..512)
        issue();
        retire();
#pragma unroll 1
        for (int b = 0; b < NB - 1; ++b) epilogue128(acc, b, issue, retire);
        epilogue128(acc, NB - 1, [] {}, [] {});
      } else {                           // 448/512: KC=4 in five slots - holding a block's slots starves the ring
#pragma unroll 1
        for (int b = 0; b < NB; ++b) {
          products([&](int kc, uint64_t dx, uint64_t dw) {
            if (kc == 0) chunk128s8z(acc, dx, dw);
            else if ((C % 128) == 64 && kc == KC - 1) chunk128s8Half(acc, dx, dw);
            else chunk128s8<0>(acc, dx, dw);
          });
          epilogue128(acc, b, [] {}, [] {});
        }
      }
      }
    }
    if (p.bias) {
      float acc[8];
#if LF_GINW90_W40K
      if constexpr (W40K) {
        const int s = (int)(w & 1u);
        mbar_wait(wFull + s, (w >> 1) & 1u);
        wgmma_fence();
#pragma unroll
        for (int kc = 0; kc < K_FULL; ++kc) {
          const uint64_t dx = smem_desc128(sX_u + (uint32_t)kc * SLAB + (uint32_t)(cw * 8192));
          const uint64_t dw = smem_desc128(sW_u + (uint32_t)(s * SLOT + kc * 2048));
          if (kc == 0) chunk16s8<1>(acc, dx, dw);
          else chunk16s8<0>(acc, dx, dw);
        }
        if constexpr ((C & 127) != 0) {
          const uint64_t dx = smem_desc64(sX_u + (uint32_t)K_FULL * SLAB + (uint32_t)(cw * X_TAIL));
          const uint64_t dw = smem_desc64(sW_u + (uint32_t)(s * SLOT + K_FULL * 2048));
          chunk16s8Half(acc, dx, dw);
        }
        wgmma_commit();
        wgmma_wait0();
        __syncwarp();
        if (lane == 0) { mbar_arrive(wEmpty + s); }
        ++w;
      } else
#endif
      {
        products([&](int kc, uint64_t dx, uint64_t dw) { if (kc == 0) chunk16s8<1>(acc, dx, dw); else chunk16s8<0>(acc, dx, dw); });
      }
      storeBias16(acc);
    }
  }
  if (elect) tma_wait_all();
#else
  if (threadIdx.x == 0) __trap();
#endif
}


#if LF_GOUTW_GIN90 && LF_GINW90_ROW3 && LF_GINW90_W40K && LF_GINW90_W40K_ROW && LF_GINW90_COL_WRES && LF_GOUTW_LN90
struct LayRowJoin320 {
  static constexpr int C = 320, NW = 3, NTH = 128 * (NW + 1);
  static constexpr int K_FULL = 2, NSL64 = 5, NB = (4 * C) / 128;
  static constexpr int ROWS = 64 * NW;
  static constexpr uint32_t SLAB = ROWS * 128u;        // 24,576 B
  static constexpr int X_TAIL = 4096;
  static constexpr int SLOT_W = 128 * C;               // 40,960 B (40 KiB)
  static constexpr int STG_HALF = 4096, STG_PING = 2, STG_WG = STG_PING * 2 * STG_HALF; // 16,384 B
  static constexpr int RES_WG = NSL64 * 8192;          // 40,960 B
  static constexpr int TAIL_O = NW * 20480;            // 61,440 B (sX[3]: 2x24K + 12K = 60 KiB)
  static constexpr int RES_O = TAIL_O;                 // 61,440 B ([60..180K): sRes[3] = 120 KiB)
  static constexpr int W_O0 = TAIL_O + 2 * SLOT_W;     // 143,360 B ([140..180K): sW_gin[0])
  static constexpr int W_O1 = TAIL_O + 3 * SLOT_W;     // 184,320 B ([180..220K): sW_gin[1] / sW_row)
  static constexpr int BAR_O = TAIL_O + 4 * SLOT_W;    // 225,280 B (512 B bars)
  static constexpr int MOM_O = BAR_O + 512;            // 225,792 B (3x64x8 = 1,536 B moments)
  static constexpr int COEFF_O = MOM_O + NW * 64 * 8;  // 227,328 B (3x320x4 = 3,840 B gamma/beta/qb)
  static constexpr int SMEM = COEFF_O + 3 * C * 4;     // 231,168 B <= 232,448 B
  static_assert((TAIL_O % 1024) == 0 && (W_O0 % 1024) == 0 && (W_O1 % 1024) == 0 &&
                (TAIL_O + NW * STG_WG) <= W_O0 && (RES_O + NW * RES_WG) == W_O1 && SMEM <= 232448,
                "LayRowJoin320");
};

template <bool VBIAS>
__global__ void __launch_bounds__(LayRowJoin320::NTH, 1)
rowJoinGin320K(const __grid_constant__ Params p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using L = LayRowJoin320;
  constexpr int C = L::C, NW = L::NW, NTH = L::NTH;
  constexpr int K_FULL = L::K_FULL, NSL64 = L::NSL64, NB = L::NB;
  constexpr int SLOT_W = L::SLOT_W, STG_HALF = L::STG_HALF, STG_WG = L::STG_WG;
  constexpr uint32_t SLAB = L::SLAB;
  constexpr bool V_STM = LF_GINW90_V_STMATRIX != 0;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const unsigned n = (unsigned)p.n;
  const unsigned KT = (n + 63u) >> 6;
  const int t64 = (int)(n * KT);
  const int items = (t64 + NW - 1) / NW;
  const int nIter = items > (int)blockIdx.x ? (items - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x : 0;
  if (nIter <= 0) { return; }

  extern __shared__ __align__(1024) uint8_t sm[];
  uint64_t* const bars = reinterpret_cast<uint64_t*>(sm + L::BAR_O);
  float2* const sMom0 = reinterpret_cast<float2*>(sm + L::MOM_O);
  float* const sCoeff = reinterpret_cast<float*>(sm + L::COEFF_O);

  constexpr int O_WF  = 0;   // [2] sW_gin full (slot 0, slot 1)
  constexpr int O_WE  = 2;   // [2] sW_gin empty
  constexpr int O_RWF = 4;   // [1] sW_row full (at W_O1)
  constexpr int O_RWE = 5;   // [1] sW_row empty
  constexpr int O_XF  = 6;   // [3] sX[cw] rowX TMA full
  constexpr int O_RF  = 9;   // [3] sRes[cw] pair TMA full
  constexpr int O_P1D = 12;  // [1] Phase 1 done (all 3 WGs stored sRes & normalized sX)
  constexpr int O_IF  = 13;  // [1] Iter done (all 3 WGs finished Phase 2)

  for (int ch = tid; ch < C; ch += NTH) {
    sCoeff[ch] = p.gamma[ch];
    sCoeff[C + ch] = p.beta[ch];
    if (p.qb) { sCoeff[2 * C + ch] = p.qb[ch]; }
  }
  if (tid == 0) {
    mbar_init(bars + O_WF + 0, 1); mbar_init(bars + O_WF + 1, 1);
    mbar_init(bars + O_WE + 0, 4 * NW); mbar_init(bars + O_WE + 1, 4 * NW);
    mbar_init(bars + O_RWF, 1); mbar_init(bars + O_RWE, 4 * NW);
    for (int i = 0; i < NW; ++i) {
      mbar_init(bars + O_XF + i, 1);
      mbar_init(bars + O_RF + i, 1);
    }
    mbar_init(bars + O_P1D, NW);
    mbar_init(bars + O_IF, NW);
    fence_barrier_init();
    prefetch_map(&p.rowX); prefetch_map(&p.rowX64);
    prefetch_map(&p.tm_o); prefetch_map(&p.tm_o8); prefetch_map(&p.tm_vt);
  }
  __syncthreads();

  const uint32_t sW_u0 = smem_u32(sm + L::W_O0);
  const uint32_t sW_u1 = smem_u32(sm + L::W_O1);

  if (wg == 0) {
    setmaxnreg_dec<32>();
    if (warp == 0 && lane == 0) {
      uint64_t polLast;
      asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(polLast));
      uint32_t rPh = 0u, wPh0 = 0u, wPh1 = 0u;
      bool wU0 = false, wU1 = false;
      auto bulkW = [&](uint32_t dst, const uint8_t* src, uint32_t bytes, uint64_t* bar) {
        mbar_expect(bar, bytes);
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                     :: "r"(dst), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(polLast) : "memory");
      };
      auto issueWSlot = [&](int b) {
        const uint32_t bytes = (b == NB) ? (uint32_t)(16 * C) : (uint32_t)SLOT_W;
        const uint8_t* src = (b == NB) ? (p.w40k + (size_t)4 * C * C) : (p.w40k + (size_t)b * SLOT_W);
        if ((b & 1) == 0) {
          if (wU1) { mbar_wait(bars + O_WE + 1, wPh1 ^ 1u); }
          bulkW(sW_u1, src, bytes, bars + O_WF + 1);
          wPh1 ^= 1u; wU1 = true;
        } else {
          if (wU0) { mbar_wait(bars + O_WE + 0, wPh0 ^ 1u); }
          bulkW(sW_u0, src, bytes, bars + O_WF + 0);
          wPh0 ^= 1u; wU0 = true;
        }
      };

      const int b1 = p.bias ? NB + 1 : NB;
      for (int it = 0; it < nIter; ++it) {
        if (it > 0) { mbar_wait(bars + O_IF, (it - 1) & 1); }
        // Phase 1: stream colWres b=0 (40K), b=1 (40K), b=2 (20K) into sW_u1 [180..220K)
        bulkW(sW_u1, p.colWres, 40960u, bars + O_RWF);
        mbar_wait(bars + O_RWE, rPh); rPh ^= 1u;
        bulkW(sW_u1, p.colWres + 40960u, 40960u, bars + O_RWF);
        mbar_wait(bars + O_RWE, rPh); rPh ^= 1u;
        bulkW(sW_u1, p.colWres + 81920u, 20480u, bars + O_RWF);
        mbar_wait(bars + O_RWE, rPh); rPh ^= 1u;

        // Immediately prefetch Phase 2 b=0 into sW_u1 [180..220K) hidden behind sRes store + LN!
        issueWSlot(0);
        mbar_wait(bars + O_P1D, it & 1);
        for (int b = 1; b < b1; ++b) {
          issueWSlot(b);
        }
      }
    }
    __syncwarp();
    return;
  }

  setmaxnreg_inc<160>();
  const int cw = wg - 1, wiw = warp & 3, g = lane >> 2, q = lane & 3;
  const int sg = lane >> 3, slane = lane & 7;
  const int bar = 1 + cw;
  const bool elect = (wiw == 0 && lane == 0);
  const int y = 16 * wiw + g;

  const uint32_t sX_u = smem_u32(sm);
  uint8_t* const mySRes = sm + L::RES_O + cw * L::RES_WG;
  float2* const myMom = sMom0 + cw * 64;
  uint8_t* const myStageBase = sm + L::TAIL_O + cw * STG_WG;

  uint64_t polFirst;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(polFirst));
  auto tmaLoad3Evict = [&](void* dst, const CUtensorMap* tm, uint64_t* m, int c0, int c1, int c2) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6;\n"
                 :: "r"(smem_u32(dst)), "l"(tm), "r"(smem_u32(m)), "r"(c0), "r"(c1), "r"(c2), "l"(polFirst) : "memory");
  };

  uint32_t rCPh = 0u, cPh0 = 0u, cPh1 = 0u;
  const float alpha = p.rowAlpha;
  const float scQ = scaleOf(p.mxQBits), inv = 1.f / (16.f * scQ);
  const float invQ = inv * (p.qScaleLog2e * (LF_QK_BALANCE ? 2.0f : 0.25f));
  const float invK = inv * (LF_QK_BALANCE ? 0.5f : 4.f), invG = inv * 16.f, invV = inv * 0.0625f;

  for (int it = 0; it < nIter; ++it) {
    if (it > 0) { mbar_wait(bars + O_IF, (it - 1) & 1); }
    const int myTile = ((int)blockIdx.x + it * (int)gridDim.x) * NW + cw;
    const bool validTile = (myTile < t64);
    const unsigned prow = validTile ? (unsigned)(myTile / (int)KT) : n;
    const unsigned kt   = validTile ? (unsigned)(myTile % (int)KT) : 0u;
    const int p1 = (int)prow, p2 = (int)(kt * 64u);

    // Phase 1: load rowX (20K) into sX[cw] and pair residual (40K) into sRes[cw]
    if (elect) {
      mbar_expect(bars + O_XF + cw, 20480u);
      tmaLoad3Evict(sm + 0 * SLAB + cw * 8192,      &p.rowX,   bars + O_XF + cw, 0,   p1, p2);
      tmaLoad3Evict(sm + 1 * SLAB + cw * 8192,      &p.rowX,   bars + O_XF + cw, 128, p1, p2);
      tmaLoad3Evict(sm + 2 * SLAB + cw * L::X_TAIL, &p.rowX64, bars + O_XF + cw, 256, p1, p2);
      mbar_expect(bars + O_RF + cw, (uint32_t)L::RES_WG);
#pragma unroll
      for (int sl = 0; sl < NSL64; ++sl) {
        tmaLoad3Evict(mySRes + sl * 8192, &p.tm_o, bars + O_RF + cw, sl * 64, p1, p2);
      }
    }
    mbar_wait(bars + O_XF + cw, it & 1);

    const uint64_t da0 = smem_desc128(sX_u + (uint32_t)(cw * 8192));
    const uint64_t da1 = smem_desc128(sX_u + SLAB + (uint32_t)(cw * 8192));
    const uint64_t da2 = smem_desc64(sX_u + 2u * SLAB + (uint32_t)(cw * L::X_TAIL));

    float s0 = 0.f, ss0 = 0.f, s1 = 0.f, ss1 = 0.f;
    // b = 0, 1 (128 cols each)
#pragma unroll 1
    for (int b = 0; b < 2; ++b) {
      float acc[64];
      mbar_wait(bars + O_RWF, rCPh); rCPh ^= 1u;
      wgmma_fence();
      chunk128s8z(acc,    da0, smem_desc128(sW_u1));
      chunk128s8<0>(acc,  da1, smem_desc128(sW_u1 + 16384u));
      chunk128s8Half(acc, da2, smem_desc64(sW_u1 + 32768u));
      wgmma_commit();
      wgmma_wait0();
      fence_regs(acc);
      __syncwarp();
      if (lane == 0) { mbar_arrive(bars + O_RWE); }
      if (b == 0) { mbar_wait(bars + O_RF + cw, it & 1); }
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        auto* lo = reinterpret_cast<uint32_t*>(mySRes + (2 * b + (j >> 3)) * 8192 + swz128(y, (j & 7) * 16) + 4 * q);
        auto write = [&](uint32_t* dst, int elem, float& sv, float& ssv) {
          const uint32_t old = *dst;
          const float a = bflo(old) + (acc[elem] * alpha + 0.f);
          const float d = bfhi(old) + (acc[elem + 1] * alpha + 0.f);
          uint32_t out;
          asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(d), "f"(a));
          *dst = out;
          const float x = bflo(out), z = bfhi(out);
          sv += x + z;
          ssv = fmaf(x, x, fmaf(z, z, ssv));
        };
        write(lo, 4 * j, s0, ss0);
        write(lo + 8 * 128 / 4, 4 * j + 2, s1, ss1);
      }
    }
    // b = 2 (64 cols, m64n64k32)
    {
      float acc2[32];
      mbar_wait(bars + O_RWF, rCPh); rCPh ^= 1u;
      wgmma_fence();
      chunk64s8z(acc2,    da0, smem_desc128(sW_u1));
      chunk64s8(acc2,     da1, smem_desc128(sW_u1 + 8192u));
      chunk64s8Half(acc2, da2, smem_desc64(sW_u1 + 16384u));
      wgmma_commit();
      wgmma_wait0();
      fence_regs(acc2);
      __syncwarp();
      if (lane == 0) { mbar_arrive(bars + O_RWE); }
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        auto* lo = reinterpret_cast<uint32_t*>(mySRes + 4 * 8192 + swz128(y, j * 16) + 4 * q);
        auto write = [&](uint32_t* dst, int elem, float& sv, float& ssv) {
          const uint32_t old = *dst;
          const float a = bflo(old) + (acc2[elem] * alpha + 0.f);
          const float d = bfhi(old) + (acc2[elem + 1] * alpha + 0.f);
          uint32_t out;
          asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(d), "f"(a));
          *dst = out;
          const float x = bflo(out), z = bfhi(out);
          sv += x + z;
          ssv = fmaf(x, x, fmaf(z, z, ssv));
        };
        write(lo, 4 * j, s0, ss0);
        write(lo + 8 * 128 / 4, 4 * j + 2, s1, ss1);
      }
    }
#pragma unroll
    for (int o = 1; o <= 2; o <<= 1) {
      s0 += __shfl_xor_sync(~0u, s0, o); ss0 += __shfl_xor_sync(~0u, ss0, o);
      s1 += __shfl_xor_sync(~0u, s1, o); ss1 += __shfl_xor_sync(~0u, ss1, o);
    }
    if (!q) {
      myMom[y] = make_float2(s0, ss0);
      myMom[y + 8] = make_float2(s1, ss1);
    }
    fence_proxy_async();
    named_bar_sync(bar, 128);
    if (elect && prow < n) {
#pragma unroll
      for (int sl = 0; sl < NSL64; ++sl) {
        tma_store_3d(&p.tm_o, mySRes + sl * 8192, sl * 64, p1, p2);
      }
      tma_commit();
    }

    // Normalize sRes -> sX (overlapped with sRes TMA store!)
#pragma unroll 1
    for (int u = 0; u < 16; u += 4) {
      const int key = 4 * sg + (u >> 2);
      const int yRow = 16 * wiw + (V_STM ? key : (u + sg));
      const float2 st = myMom[yRow];
      const float mean = st.x * (1.f / C);
      const float r = rsqrtf(fmaxf(st.y * (1.f / C) - mean * mean, 0.f) + 1e-5f);
      const float nmr = -mean * r;
      const uint32_t trow = (uint32_t)(V_STM ? (64 * cw + 16 * wiw + packSlot(key)) : (64 * cw + 16 * wiw + u + sg));
#pragma unroll
      for (int sl = 0; sl < NSL64; ++sl) {
        const uint4 raw = *reinterpret_cast<const uint4*>(mySRes + sl * 8192 + swz128(yRow, 16 * slane));
        const int ch = sl * 64 + (slane << 3);
        const float4 g0 = *reinterpret_cast<const float4*>(sCoeff + ch);
        const float4 g1 = *reinterpret_cast<const float4*>(sCoeff + ch + 4);
        const float4 b0 = *reinterpret_cast<const float4*>(sCoeff + C + ch);
        const float4 b1 = *reinterpret_cast<const float4*>(sCoeff + C + ch + 4);
        const uint32_t w0 = cvt_e4x2(fmaf(fmaf(bflo(raw.x), r, nmr), g0.x, b0.x) * 16.f, fmaf(fmaf(bfhi(raw.x), r, nmr), g0.y, b0.y) * 16.f) |
                            (cvt_e4x2(fmaf(fmaf(bflo(raw.y), r, nmr), g0.z, b0.z) * 16.f, fmaf(fmaf(bfhi(raw.y), r, nmr), g0.w, b0.w) * 16.f) << 16);
        const uint32_t w1 = cvt_e4x2(fmaf(fmaf(bflo(raw.z), r, nmr), g1.x, b1.x) * 16.f, fmaf(fmaf(bfhi(raw.z), r, nmr), g1.y, b1.y) * 16.f) |
                            (cvt_e4x2(fmaf(fmaf(bflo(raw.w), r, nmr), g1.z, b1.z) * 16.f, fmaf(fmaf(bfhi(raw.w), r, nmr), g1.w, b1.w) * 16.f) << 16);
        const uint32_t s128 = (uint32_t)(sl >> 1), h64 = (uint32_t)(sl & 1);
        if (sl < 2 * K_FULL) {
          const uint32_t cb = h64 * 64u + (uint32_t)(slane << 3);
          const uint32_t off = swz128(trow, cb & ~15u) + (cb & 15u);
          asm volatile("st.shared.v2.b32 [%0], {%1,%2};\n"
                       :: "r"(sX_u + s128 * SLAB + off), "r"(w0), "r"(w1) : "memory");
        } else {
          const uint32_t off = swz64(trow, (uint32_t)(slane << 3));
          asm volatile("st.shared.v2.b32 [%0], {%1,%2};\n"
                       :: "r"(sX_u + (uint32_t)K_FULL * SLAB + off), "r"(w0), "r"(w1) : "memory");
        }
      }
    }
    if (elect) { tma_wait_all(); }
    fence_proxy_async();
    named_bar_sync(bar, 128);
    if (elect) { mbar_arrive(bars + O_P1D); }

    // Phase 2: exact ginw90ManyK<320,3,PACK,W40K> WGMMA + Q8/K8/V8/G/B epilogue
    auto epilogue128 = [&](float (&acc)[64], int b, auto&& mid, auto&& post) {
      fence_regs(acc);
      const int mtx = lane >> 3;
      const int srow = V_STM ? 16 * wiw + packRow(lane & 15) : 16 * wiw + (lane & 7) + 8 * (mtx & 1);
      const int ping = b & 1;
      const uint32_t sw64 = (uint32_t)((srow >> 1) & 3);
      uint8_t* const stage = myStageBase + ping * 2 * STG_HALF;
      const uint32_t sb_u = smem_u32(stage);
      const bool wide = (prow < n);
      auto secOf = [&](int h) { return (128 * b + 64 * h) / C; };
      uint32_t o[2][8];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int col0 = 128 * b + 64 * h, sec = secOf(h), loc0 = col0 - sec * C;
        if (sec != 2) {
          const float sc = (sec == 0) ? invQ : (sec == 1 ? invK : invG);
          const bool gate = (sec == 3) && (p.qb != nullptr);
#pragma unroll
          for (int c = 0; c < 8; c += 2) {
            const int cc = 8 * h + c;
            float b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
            if (gate) {
              const float4 bv = *reinterpret_cast<const float4*>(sCoeff + 2 * C + loc0 + 8 * c + 4 * q);
              b0 = bv.x * 16.f; b1 = bv.y * 16.f; b2 = bv.z * 16.f; b3 = bv.w * 16.f;
            }
            const uint32_t eA0 = cvt_e4x2(fmaf(acc[4 * cc], sc, b0), fmaf(acc[4 * cc + 1], sc, b1));
            const uint32_t eB0 = cvt_e4x2(fmaf(acc[4 * cc + 2], sc, b0), fmaf(acc[4 * cc + 3], sc, b1));
            const uint32_t eA1 = cvt_e4x2(fmaf(acc[4 * (cc + 1)], sc, b2), fmaf(acc[4 * (cc + 1) + 1], sc, b3));
            const uint32_t eB1 = cvt_e4x2(fmaf(acc[4 * (cc + 1) + 2], sc, b2), fmaf(acc[4 * (cc + 1) + 3], sc, b3));
            o[h][c] = eA0 | (eA1 << 16);
            o[h][c + 1] = eB0 | (eB1 << 16);
          }
        } else {
#pragma unroll
          for (int c = 0; c < 8; ++c) {
            const int cc = 8 * h + c;
            const uint32_t v = packV<VBIAS>(acc + 4 * cc, invV, g, p, loc0 + 8 * c + 2 * q);
#if LF_GINW90_V_STMATRIX
            o[h][c] = v;
#else
            const uint32_t x = __shfl_xor_sync(0xffffffffu, v, 4);
            o[h][c] = (g & 1) ? __byte_perm(x, v, 0x7351u) : __byte_perm(v, x, 0x6240u);
#endif
          }
        }
      }
      mid();
      tma_wait_read1();
      named_bar_sync(bar, 128);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int sec = secOf(h);
        const uint32_t sb = sb_u + (uint32_t)(h * STG_HALF);
        if (sec != 2) {
#pragma unroll
          for (int c2 = 0; c2 < 2; ++c2) {
            const uint32_t gran = (uint32_t)(2 * c2 + (mtx >> 1));
            const uint32_t at = (sec == 1) ? (uint32_t)c2 * 2048u + (uint32_t)srow * 32u + (((uint32_t)(mtx >> 1) ^ (((uint32_t)srow >> 2) & 1u)) << 4)
                                           : (uint32_t)srow * 64u + ((gran ^ sw64) << 4);
            stsm_x4(sb + at, o[h][4 * c2], o[h][4 * c2 + 1], o[h][4 * c2 + 2], o[h][4 * c2 + 3]);
          }
        } else {
#if LF_GINW90_V_STMATRIX
          storeV(sb, wiw, lane, o[h]);
#else
          const uint32_t kOff = (uint32_t)(16 * wiw + 4 * (g >> 1));
#pragma unroll
          for (int c = 0; c < 8; ++c) {
            const uint32_t chan = (uint32_t)(8 * (c & 3) + 2 * q + (g & 1));
            asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(sb + (uint32_t)(c >> 2) * 2048u + chan * 64u + (kOff ^ (((chan >> 1) & 3u) << 4))), "r"(o[h][c]) : "memory");
          }
#endif
        }
      }
      fence_proxy_async();
      named_bar_sync(bar, 128);
      post();
      if (elect && wide) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int col0 = 128 * b + 64 * h, sec = secOf(h), loc0 = col0 - sec * C;
          const uint32_t sb = sb_u + (uint32_t)(h * STG_HALF);
          const void* sp = stage + h * STG_HALF;
          if (sec == 1) {
            const uint64_t d = (uint64_t)(p.kvPack + (((size_t)(prow >> 2) * KT + kt) * p.heads + (loc0 >> 5)) * 16384u + (prow & 3u) * 2048u);
            bulk_store(d, sb, 2048u); bulk_store(d + 16384u, sb + 2048u, 2048u);
          } else if (sec == 2) {
            tma_store_3d(&p.tm_vt, sp, (int)((prow & 3u) * 128u), 0, (int)(((prow >> 2) * KT + kt) * (unsigned)p.heads) + (loc0 >> 5));
          } else {
            tma_store_3d(&p.tm_o8, sp, (sec == 0 ? 0 : C) + loc0, (int)(kt * 64u), (int)prow);
          }
        }
        tma_commit();
      }
    };

    {
      float acc[64];
      auto issue40 = [&](int bIn) {
        const int s = (bIn & 1) ^ 1;
        if (s == 1) { mbar_wait(bars + O_WF + 1, cPh1); cPh1 ^= 1u; }
        else { mbar_wait(bars + O_WF + 0, cPh0); cPh0 ^= 1u; }
        wgmma_fence();
        chunk128s8z(acc,    da0, smem_desc128(sW_u0 + (uint32_t)(s * SLOT_W)));
        chunk128s8<0>(acc,  da1, smem_desc128(sW_u0 + (uint32_t)(s * SLOT_W + 16384)));
        chunk128s8Half(acc, da2, smem_desc64(sW_u0 + (uint32_t)(s * SLOT_W + 32768)));
        wgmma_commit();
      };
      auto retire40 = [&](int bIn) {
        wgmma_wait0();
        __syncwarp();
        if (lane == 0) { mbar_arrive(bars + O_WE + ((bIn & 1) ^ 1)); }
      };
      issue40(0);
      retire40(0);
#pragma unroll 1
      for (int b = 0; b < NB - 1; ++b) { epilogue128(acc, b, [&] { issue40(b + 1); }, [&] { retire40(b + 1); }); }
      epilogue128(acc, NB - 1, [] {}, [] {});
    }
    if (p.bias) {
      const float invB = 1.4426950408889634f / (16.f * scaleOf(p.mxBBits));
      float acc[8];
      constexpr int s = (NB & 1) ^ 1;
      if constexpr (s == 1) { mbar_wait(bars + O_WF + 1, cPh1); cPh1 ^= 1u; }
      else { mbar_wait(bars + O_WF + 0, cPh0); cPh0 ^= 1u; }
      wgmma_fence();
      chunk16s8<1>(acc, da0, smem_desc128(sW_u0 + (uint32_t)(s * SLOT_W)));
      chunk16s8<0>(acc, da1, smem_desc128(sW_u0 + (uint32_t)(s * SLOT_W + 2048)));
      chunk16s8Half(acc, da2, smem_desc64(sW_u0 + (uint32_t)(s * SLOT_W + 4096)));
      wgmma_commit();
      wgmma_wait0();
      fence_regs(acc);
      __syncwarp();
      if (lane == 0) { mbar_arrive(bars + O_WE + s); }
#if LF_GINW90_BIAS_RES
      restoreBias<C>(p, acc, q);
#endif
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const unsigned qa = prow;
        const unsigned qb_ = V_STM ? kt * 64u + 16u * wiw + packRow(g + 8 * rr) : kt * 64u + 16u * wiw + g + 8u * rr;
        if (qb_ >= n || qa >= n) { continue; }
        const unsigned a = p.tr ? qb_ : qa, b_ = p.tr ? qa : qb_;
        const size_t i = p.swap ? b_ : a, jj = p.swap ? a : b_;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int h = 8 * c + 2 * q + e;
            if (h < p.heads) { p.bias[((size_t)h * n + i) * p.stride + jj] = __float2half(invB * acc[4 * c + 2 * rr + e]); }
          }
        }
      }
    }
    if (elect) { tma_wait_all(); }
    named_bar_sync(bar, 128);
    if (elect) { mbar_arrive(bars + O_IF); }
  }
#else
  if (threadIdx.x == 0) { __trap(); }
#endif
}
#endif

#if LF_GOUTW_GIN90
void launchE4_RowTU(int C, unsigned grid, const Params& p, cudaStream_t stream) {
#if LF_GINW90_ROW3 && LF_GINW90_W40K && LF_GINW90_W40K_ROW && LF_GINW90_COL_WRES && LF_GOUTW_LN90
  if (C == 320 && p.colWres && p.w40k) {
    const unsigned kt = ((unsigned)p.n + 63u) >> 6;
    const unsigned items = ((unsigned)p.n * kt + 2u) / 3u;
    const unsigned g3 = std::min(items, grid);
    dispatchPackV<320>(p, [&](auto tag) {
      constexpr bool VB = decltype(tag)::value;
      static LF_TLS bool a = false;
      lf_tu::setSmemOnce((rowJoinGin320K<VB>), a, (size_t)LayRowJoin320::SMEM, "ginw90::rowJoinGin320K");
      rowJoinGin320K<VB><<<g3, LayRowJoin320::NTH, LayRowJoin320::SMEM, stream>>>(p);
    });
    return;
  }
#endif
  auto launch = [&](auto c) {
    constexpr int CC = decltype(c)::value;
    using L = LayMany<CC, 2, true, true>;
    static_assert(L::SMEM <= 232448);
    dispatchPackV<CC>(p, [&](auto tag) {
      constexpr bool VB = decltype(tag)::value, stats = ginmoments::at(CC);
#if LF_GINW90_W40K && LF_GINW90_W40K_ROW
      // W40K joins only at 320 channels (LayMany's own static_assert). nvcc 12.2 instantiates this
      // discarded branch at CC=448 and fails on that assertion, so name the width it is guarded on.
      constexpr int CW = CC == 320 ? CC : 320;
      if constexpr (CC == 320) {
        if (p.w40k) {
#if LF_GINW90_ROW2_COMPACT
          if (p.colWres) {
            using LC = LayMany<CW, 2, true, true, true, true>;
            static_assert(LC::SLOT_B == 40960 && LC::SMEM <= 232448);
            static LF_TLS bool attrC = false;
            lf_tu::setSmemOnce((ginw90ManyK<CW, 2, true, true, stats, false, VB, true, false, true, true>), attrC,
                               (size_t)LC::SMEM, "ginw90::ginw90ManyK<row,compact>");
            ginw90ManyK<CW, 2, true, true, stats, false, VB, true, false, true, true><<<grid, LC::NTH, LC::SMEM, stream>>>(p);
            return;
          }
#endif
          using LW = LayMany<CW, 2, true, true, true>;
          static_assert(LW::SMEM <= 232448);
          static LF_TLS bool attrW = false;
          lf_tu::setSmemOnce((ginw90ManyK<CW, 2, true, true, stats, false, VB, true, false, true>), attrW,
                             (size_t)LW::SMEM, "ginw90::ginw90ManyK<row,W40K>");
          ginw90ManyK<CW, 2, true, true, stats, false, VB, true, false, true><<<grid, LW::NTH, LW::SMEM, stream>>>(p);
          return;
        }
      }
#endif
      static LF_TLS bool attr = false;
      lf_tu::setSmemOnce((ginw90ManyK<CC, 2, true, true, stats, false, VB, true>), attr,
                         (size_t)L::SMEM, "ginw90::ginw90ManyK<row>");
      ginw90ManyK<CC, 2, true, true, stats, false, VB, true><<<grid, L::NTH, L::SMEM, stream>>>(p);
    });
  };
#if LF_PAIR_BRIDGE_256
  if (C == 256) {
    using L = LayMany<256, 3, true, true>;
    static_assert(L::SMEM <= 232448);
    dispatchPackV<256>(p, [&](auto tag) {
      constexpr bool VB = decltype(tag)::value, stats = ginmoments::at(256);
      static LF_TLS bool attr = false;
      lf_tu::setSmemOnce((ginw90ManyK<256, 3, true, true, stats, false, VB, true>), attr,
                         (size_t)L::SMEM, "ginw90::ginw90ManyK<256,row>");
      ginw90ManyK<256, 3, true, true, stats, false, VB, true><<<grid, L::NTH, L::SMEM, stream>>>(p);
    });
    return;
  }
#endif
  if (C == 320) launch(std::integral_constant<int, 320>{});
#if LF_GOUTW384_BRIDGE
  else if (C == 384) launch(std::integral_constant<int, 384>{});
#endif
  else          launch(std::integral_constant<int, 448>{});
}
#endif

#if LF_GOUTW_LN90
#if LF_GINW90_COL_WRES
// Resident 100 KiB Wout + compact 40 KiB sX + 80 KiB sRes for C=320 column-out + residual + LayerNorm.
// 2 independent consumer WGs (256 threads, 0 producer WG, 0 loop weight loads, 0 __syncthreads() in loop),
// sRes TMA load overlapped behind all 3 WGMMAs (acc0[64], acc1[64], acc2[32] m64n64k32), exact lnPairE4K order.
struct LayColWres320 {
  static constexpr int C = 320, NW = 2, NTH = 256, NSL64 = 5;
  static constexpr int W_BYTES = C * C;              // 102,400 B (100 KiB, 1024B-aligned)
  static constexpr int X_WG    = 20480;              // 2x8K SW128 + 4K SW64 (1024B-aligned)
  static constexpr int RES_WG  = NSL64 * 8192;       // 40,960 B (40 KiB, 1024B-aligned)
  static constexpr int X_O     = W_BYTES;            // 102,400
  static constexpr int RES_O   = X_O + NW * X_WG;    // 143,360
  static constexpr int GAM_O   = RES_O + NW * RES_WG;// 225,280
  static constexpr int BET_O   = GAM_O + C * 4;      // 226,560
  static constexpr int BAR_O   = BET_O + C * 4;      // 227,840
  static constexpr int SMEM    = BAR_O + 64;         // 227,904 <= 232,448
  static_assert((W_BYTES % 1024) == 0 && (X_WG % 1024) == 0 && (RES_WG % 1024) == 0 && SMEM <= 232448, "LayColWres320");
};

__global__ void __launch_bounds__(LayColWres320::NTH, 1) ginw90ColWres320K(const __grid_constant__ Params p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using L = LayColWres320;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* const sW     = smem;
  uint8_t* const sX0    = smem + L::X_O;
  uint8_t* const sRes0  = smem + L::RES_O;
  float* const sGamma   = reinterpret_cast<float*>(smem + L::GAM_O);
  float* const sBeta    = reinterpret_cast<float*>(smem + L::BET_O);
  uint64_t* const bars  = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t* const bW    = bars;          // [1]
  uint64_t* const bX    = bars + 1;      // [2]
  uint64_t* const bRes  = bars + 3;      // [2]

  const int tid = threadIdx.x, cw = tid >> 7, wt = tid & 127, wiw = wt >> 5, lane = wt & 31;
  const int g = lane >> 2, q = lane & 3, y = 16 * wiw + g;
  const int bar = 1 + cw;
  const bool elect = (wiw == 0 && lane == 0);

  for (int ch = tid; ch < L::C; ch += L::NTH) {
    sGamma[ch] = p.gamma[ch];
    sBeta[ch]  = p.beta[ch];
  }
  if (tid == 0) {
    mbar_init(bW, 1);
    for (int i = 0; i < L::NW; ++i) { mbar_init(bX + i, 1); mbar_init(bRes + i, 1); }
    fence_barrier_init();
    prefetch_map(&p.tm_o);
    prefetch_map(&p.rowX);
    prefetch_map(&p.rowX64);
    uint64_t polLast;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(polLast));
    mbar_expect(bW, (uint32_t)L::W_BYTES);
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                 :: "r"(smem_u32(sW)), "l"(p.colWres), "r"((uint32_t)L::W_BYTES), "r"(smem_u32(bW)), "l"(polLast) : "memory");
  }
  __syncthreads();
  mbar_wait(bW, 0);

  const int t64 = (int)((p.rows + 63) / 64), tiles = (t64 + L::NW - 1) / L::NW;
  const int nIter = tiles > (int)blockIdx.x ? (tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x : 0;
  uint8_t* const mySX   = sX0 + cw * L::X_WG;
  uint8_t* const mySRes = sRes0 + cw * L::RES_WG;
  const uint32_t sW_u   = smem_u32(sW);
  const uint32_t sX_u   = smem_u32(mySX);
  const float alpha     = p.rowAlpha;

  uint64_t polFirst;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(polFirst));
  auto tmaLoadEvict = [&](void* dst, const CUtensorMap* tm, uint64_t* m, int c0, int c1) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6;\n"
                 :: "r"(smem_u32(dst)), "l"(tm), "r"(smem_u32(m)), "r"(c0), "r"(c1), "r"(0), "l"(polFirst) : "memory");
  };

  float2 gain[L::NSL64], offset[L::NSL64];
#pragma unroll
  for (int sl = 0; sl < L::NSL64; ++sl) {
    const int ch = 64 * sl + 2 * lane;
    gain[sl]   = *reinterpret_cast<const float2*>(sGamma + ch);
    offset[sl] = *reinterpret_cast<const float2*>(sBeta + ch);
  }

  for (int t = 0; t < nIter; ++t) {
    const size_t wg0 = ((size_t)blockIdx.x + (size_t)t * gridDim.x) * (64 * L::NW) + (size_t)(64 * cw);
    if (wg0 >= p.rows) break;
    if (t > 0) {
      if (elect) tma_wait_all();
      named_bar_sync(bar, 128);
    }
    if (elect) {
      mbar_expect(bX + cw, (uint32_t)L::X_WG);
      tmaLoadEvict(mySX,         &p.rowX,   bX + cw, 0,   (int)wg0);
      tmaLoadEvict(mySX + 8192,  &p.rowX,   bX + cw, 128, (int)wg0);
      tmaLoadEvict(mySX + 16384, &p.rowX64, bX + cw, 256, (int)wg0);
      mbar_expect(bRes + cw, (uint32_t)L::RES_WG);
#pragma unroll
      for (int sl = 0; sl < L::NSL64; ++sl) {
        tmaLoadEvict(mySRes + sl * 8192, &p.tm_o, bRes + cw, sl * 64, (int)wg0);
      }
    }
    mbar_wait(bX + cw, t & 1);

    float acc0[64], acc1[64], acc2[32];
    const uint64_t da0 = smem_desc128(sX_u);
    const uint64_t da1 = smem_desc128(sX_u + 8192u);
    const uint64_t da2 = smem_desc64(sX_u + 16384u);
    wgmma_fence();
    // b = 0 (cols 0..127)
    chunk128s8z(acc0,    da0, smem_desc128(sW_u));
    chunk128s8<0>(acc0,  da1, smem_desc128(sW_u + 16384u));
    chunk128s8Half(acc0, da2, smem_desc64(sW_u + 32768u));
    wgmma_commit();
    // b = 1 (cols 128..255)
    chunk128s8z(acc1,    da0, smem_desc128(sW_u + 40960u));
    chunk128s8<0>(acc1,  da1, smem_desc128(sW_u + 40960u + 16384u));
    chunk128s8Half(acc1, da2, smem_desc64(sW_u + 40960u + 32768u));
    wgmma_commit();
    // b = 2 (cols 256..319, m64n64k32)
    chunk64s8z(acc2,    da0, smem_desc128(sW_u + 81920u));
    chunk64s8(acc2,     da1, smem_desc128(sW_u + 81920u + 8192u));
    chunk64s8Half(acc2, da2, smem_desc64(sW_u + 81920u + 16384u));
    wgmma_commit();

    mbar_wait(bRes + cw, t & 1);

    auto addBlk128 = [&](int b, float (&acc)[64]) {
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        auto* lo = reinterpret_cast<uint32_t*>(mySRes + (2 * b + (j >> 3)) * 8192 + swz128(y, (j & 7) * 16) + 4 * q);
        auto* hi = lo + 8 * 128 / 4;
        const uint32_t o0 = *lo, o1 = *hi;
        uint32_t out0, out1;
        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(out0) : "f"(bfhi(o0) + (acc[4 * j + 1] * alpha + 0.f)), "f"(bflo(o0) + (acc[4 * j] * alpha + 0.f)));
        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(out1) : "f"(bfhi(o1) + (acc[4 * j + 3] * alpha + 0.f)), "f"(bflo(o1) + (acc[4 * j + 2] * alpha + 0.f)));
        *lo = out0;
        *hi = out1;
      }
    };
    wgmma_wait2();
    fence_regs(acc0);
    addBlk128(0, acc0);

    wgmma_wait1();
    fence_regs(acc1);
    addBlk128(1, acc1);

    wgmma_wait0();
    fence_regs(acc2);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      auto* lo = reinterpret_cast<uint32_t*>(mySRes + 4 * 8192 + swz128(y, j * 16) + 4 * q);
      auto* hi = lo + 8 * 128 / 4;
      const uint32_t o0 = *lo, o1 = *hi;
      uint32_t out0, out1;
      asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(out0) : "f"(bfhi(o0) + (acc2[4 * j + 1] * alpha + 0.f)), "f"(bflo(o0) + (acc2[4 * j] * alpha + 0.f)));
      asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(out1) : "f"(bfhi(o1) + (acc2[4 * j + 3] * alpha + 0.f)), "f"(bflo(o1) + (acc2[4 * j + 2] * alpha + 0.f)));
      *lo = out0;
      *hi = out1;
    }

    fence_proxy_async();
    named_bar_sync(bar, 128);
    if (elect) {
#pragma unroll
      for (int sl = 0; sl < L::NSL64; ++sl) {
        tma_store_3d(&p.tm_o, mySRes + sl * 8192, sl * 64, (int)wg0, 0);
      }
      tma_commit();
    }

    // Exact lnPairE4K warp-per-row LayerNorm (bit-identical reduction order), writing compact SW128+SW64 sX.
#pragma unroll 2
    for (int row = wiw; row < 64; row += 4) {
      float v[2 * L::NSL64], s = 0.f, ss = 0.f;
#pragma unroll
      for (int sl = 0; sl < L::NSL64; ++sl) {
        const auto raw = *reinterpret_cast<const uint32_t*>(mySRes + sl * 8192 + swz128(row, 4 * lane));
        v[2 * sl] = bflo(raw); v[2 * sl + 1] = bfhi(raw);
      }
#pragma unroll
      for (int e = 0; e < 2 * L::NSL64; ++e) s += v[e];
#pragma unroll
      for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
      const float mean = s * (1.f / L::C);
#pragma unroll
      for (int e = 0; e < 2 * L::NSL64; ++e) { const float d = v[e] - mean; ss = fmaf(d, d, ss); }
#pragma unroll
      for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(~0u, ss, o);
      const float r = rsqrtf(ss * (1.f / L::C) + 1e-5f), nmr = -mean * r;
#pragma unroll
      for (int sl = 0; sl < 4; ++sl) {
        const uint16_t val = (uint16_t)cvt_e4x2(
            fmaf(fmaf(v[2 * sl], r, nmr), gain[sl].x, offset[sl].x) * 16.f,
            fmaf(fmaf(v[2 * sl + 1], r, nmr), gain[sl].y, offset[sl].y) * 16.f);
        const uint32_t col = (sl & 1) * 64 + lane * 2;
        *reinterpret_cast<uint16_t*>(mySX + (sl >> 1) * 8192 + swz128(row, col)) = val;
      }
      {
        const uint16_t val = (uint16_t)cvt_e4x2(
            fmaf(fmaf(v[8], r, nmr), gain[4].x, offset[4].x) * 16.f,
            fmaf(fmaf(v[9], r, nmr), gain[4].y, offset[4].y) * 16.f);
        *reinterpret_cast<uint16_t*>(mySX + 16384 + swz64(row, lane * 2)) = val;
      }
    }
    fence_proxy_async();
    named_bar_sync(bar, 128);
    if (elect) {
      tma_store_3d(&p.rowX,   mySX,         0,   (int)wg0, 0);
      tma_store_3d(&p.rowX,   mySX + 8192,  128, (int)wg0, 0);
      tma_store_3d(&p.rowX64, mySX + 16384, 256, (int)wg0, 0);
      tma_commit();
    }
  }
  if (elect) tma_wait_all();
#else
  if (threadIdx.x == 0) __trap();
#endif
}
#endif

void launchE4_ColumnTU(int C, unsigned grid, const Params& p, cudaStream_t stream) {
#if LF_GINW90_COL_WRES
  if (C == 320 && p.colWres) {
    constexpr int sm = LayColWres320::SMEM;
    static LF_TLS bool attrW = false;
    lf_tu::setSmemOnce(ginw90ColWres320K, attrW, (size_t)sm, "ginw90::ginw90ColWres320K");
    ginw90ColWres320K<<<grid, LayColWres320::NTH, sm, stream>>>(p);
    return;
  }
#endif
  auto launch = [&](auto c) {
    constexpr int CC = decltype(c)::value;
    using L = LayMany<CC, 2, true, true>;
    static_assert(L::SMEM <= 232448);
    static LF_TLS bool attr = false;
    lf_tu::setSmemOnce((ginw90ManyK<CC, 2, true, true, false, false, false, true, true>), attr,
                       (size_t)L::SMEM, "ginw90::ginw90ManyK<column>");
    ginw90ManyK<CC, 2, true, true, false, false, false, true, true><<<grid, L::NTH, L::SMEM, stream>>>(p);
  };
  if (C == 320) launch(std::integral_constant<int, 320>{});
#if LF_GOUTW384_BRIDGE
  else if (C == 384) launch(std::integral_constant<int, 384>{});
#endif
  else          launch(std::integral_constant<int, 448>{});
}
#endif

void launchE4_ManyTU(int C, unsigned grid, bool pack, const Params& p, cudaStream_t stream) {
  auto go = [&](auto c) {
    constexpr int CC = decltype(c)::value;
    if (pack) {
#if LF_GINW90_W40K
      if constexpr (CC == 320 || (CC == 448 && LF_GINW90_FAST) || (LF_W40K_384 && CC == 384)) {
        if (p.w40k) {
          using LW = LayMany<CC, 3, true, false, true>;
          dispatchPackV<CC>(p, [&](auto tag) {
            constexpr bool VBIAS = decltype(tag)::value;
            if constexpr (ginmoments::at(CC)) {
#if LF_GIN_MOMENTS_DEBUG
              if (p.statsIn && p.vcnt) {
                static LF_TLS bool av = false;
                lf_tu::setSmemOnce((ginw90ManyK<CC, 3, true, true, false, true, VBIAS, false, false, true>), av, (size_t)LW::SMEM, "ginw90::ginw90ManyK<C,3,1,PACK,VERIFY,W40K>");
                ginw90ManyK<CC, 3, true, true, false, true, VBIAS, false, false, true><<<grid, LW::NTH, LW::SMEM, stream>>>(p);
                return;
              }
#endif
              if (p.statsIn) {
                static LF_TLS bool as = false;
                lf_tu::setSmemOnce((ginw90ManyK<CC, 3, true, true, true, false, VBIAS, false, false, true>), as, (size_t)LW::SMEM, "ginw90::ginw90ManyK<C,3,1,PACK,STATSIN,W40K>");
                ginw90ManyK<CC, 3, true, true, true, false, VBIAS, false, false, true><<<grid, LW::NTH, LW::SMEM, stream>>>(p);
                return;
              }
            }
            static LF_TLS bool a = false;
            lf_tu::setSmemOnce((ginw90ManyK<CC, 3, true, true, false, false, VBIAS, false, false, true>), a, (size_t)LW::SMEM, "ginw90::ginw90ManyK<C,3,1,PACK,W40K>");
            ginw90ManyK<CC, 3, true, true, false, false, VBIAS, false, false, true><<<grid, LW::NTH, LW::SMEM, stream>>>(p);
          });
          return;
        }
      }
#endif
#if LF_WIDE90_PRUNE_DEAD && LF_GINW90_W40K
      if constexpr (CC == 320 || (CC == 448 && LF_GINW90_FAST)) {
        fprintf(stderr, "ginw90::launchE4_ManyTU: W40K=false pruned for C=%d (LF_WIDE90_PRUNE_DEAD)\n", CC);
        exit(1);
      } else {
        using LP = LayMany<CC, 3, true>;
        dispatchPackV<CC>(p, [&](auto tag) {
          constexpr bool VBIAS = decltype(tag)::value;
          if constexpr (ginmoments::at(CC)) {
#if LF_GIN_MOMENTS_DEBUG
            if (p.statsIn && p.vcnt) {
              static LF_TLS bool av = false;
              lf_tu::setSmemOnce((ginw90ManyK<CC, 3, true, true, false, true, VBIAS>), av, (size_t)LP::SMEM, "ginw90::ginw90ManyK<C,3,1,PACK,VERIFY>");
              ginw90ManyK<CC, 3, true, true, false, true, VBIAS><<<grid, LP::NTH, LP::SMEM, stream>>>(p);
              return;
            }
#endif
            if (p.statsIn) {
              static LF_TLS bool as = false;
              lf_tu::setSmemOnce((ginw90ManyK<CC, 3, true, true, true, false, VBIAS>), as, (size_t)LP::SMEM, "ginw90::ginw90ManyK<C,3,1,PACK,STATSIN>");
              ginw90ManyK<CC, 3, true, true, true, false, VBIAS><<<grid, LP::NTH, LP::SMEM, stream>>>(p);
              return;
            }
          }
          static LF_TLS bool a = false;
          lf_tu::setSmemOnce((ginw90ManyK<CC, 3, true, true, false, false, VBIAS>), a, (size_t)LP::SMEM, "ginw90::ginw90ManyK<C,3,1,PACK>");
          ginw90ManyK<CC, 3, true, true, false, false, VBIAS><<<grid, LP::NTH, LP::SMEM, stream>>>(p);
        });
      }
#else
      using LP = LayMany<CC, 3, true>;
      dispatchPackV<CC>(p, [&](auto tag) {
        constexpr bool VBIAS = decltype(tag)::value;
        // The moment reader, at the widths whose producer publishes them. The VERIFY arm takes
        // precedence and keeps STATSIN false, so its output is the stock output.
        if constexpr (ginmoments::at(CC)) {
#if LF_GIN_MOMENTS_DEBUG
          if (p.statsIn && p.vcnt) {
            static LF_TLS bool av = false;
            lf_tu::setSmemOnce((ginw90ManyK<CC, 3, true, true, false, true, VBIAS>), av, (size_t)LP::SMEM, "ginw90::ginw90ManyK<C,3,1,PACK,VERIFY>");
            ginw90ManyK<CC, 3, true, true, false, true, VBIAS><<<grid, LP::NTH, LP::SMEM, stream>>>(p);
            return;
          }
#endif
          if (p.statsIn) {
            static LF_TLS bool as = false;
            lf_tu::setSmemOnce((ginw90ManyK<CC, 3, true, true, true, false, VBIAS>), as, (size_t)LP::SMEM, "ginw90::ginw90ManyK<C,3,1,PACK,STATSIN>");
            ginw90ManyK<CC, 3, true, true, true, false, VBIAS><<<grid, LP::NTH, LP::SMEM, stream>>>(p);
            return;
          }
        }
        static LF_TLS bool a = false;
        lf_tu::setSmemOnce((ginw90ManyK<CC, 3, true, true, false, false, VBIAS>), a, (size_t)LP::SMEM, "ginw90::ginw90ManyK<C,3,1,PACK>");
        ginw90ManyK<CC, 3, true, true, false, false, VBIAS><<<grid, LP::NTH, LP::SMEM, stream>>>(p);
      });
#endif
    } else {
      using L = LayMany<CC, 3, false>;
      static LF_TLS bool a = false;
      lf_tu::setSmemOnce((ginw90ManyK<CC, 3, true>), a, (size_t)L::SMEM, "ginw90::ginw90ManyK<C,3,1>");
      ginw90ManyK<CC, 3, true><<<grid, L::NTH, L::SMEM, stream>>>(p);
    }
  };
  if (C == 256) go(std::integral_constant<int, 256>{});
  else if (C == 320) go(std::integral_constant<int, 320>{});
  else if (C == 384) go(std::integral_constant<int, 384>{});
  else if (C == 448) go(std::integral_constant<int, 448>{});
  else go(std::integral_constant<int, 512>{});
}

#if LF_TOUTW90_GIN8 && LF_GINW90_W40K
struct LayToutGin320 {
  static constexpr int C = 320, NW = 3, NTH = 128 * (NW + 1);
  static constexpr int K_FULL = 2, NSL64 = 5, NBLK = 3, NB = (4 * C) / 128;
  static constexpr int ROWS = 64 * NW;
  static constexpr uint32_t SLAB = ROWS * 128u;      // 24,576 B
  static constexpr int X_TAIL = 4096;
  static constexpr int W_STG_OUT = 2, NSL_W = 2;
  static constexpr int SLOT_W = 128 * C;             // 40,960 B (40 KiB)
  static constexpr int STG_HALF = 4096, STG_PING = 2, STG_WG = STG_PING * 2 * STG_HALF; // 16,384 B
  static constexpr int PAIR_WG = NSL64 * 8192;       // 40,960 B
  static constexpr int TAIL_O = NW * 20480;          // 61,440 B (60 KiB: sAout[3]+sWout[2]=56K / sX[3]=60K)
  static constexpr int OVERLAY = NW * PAIR_WG + SLOT_W; // 163,840 B (160 KiB: [60..220K])
  static constexpr int BAR_O = TAIL_O + OVERLAY;     // 225,280 B
  static constexpr int TG_O = BAR_O + 512;           // 225,792 B (sTGamma + sTBeta)
  static constexpr int COEFF_O = TG_O + 2 * C * 4;   // 228,352 B (sGamma + sBeta + sQb)
  static constexpr int SMEM = COEFF_O + 3 * C * 4;   // 232,192 B <= 232,448 B
  static_assert((TAIL_O % 1024) == 0 && (OVERLAY % 1024) == 0 && (NW * STG_WG + NW * 8192 + 8192 + NSL_W * SLOT_W) <= OVERLAY && SMEM <= 232448, "LayToutGin320");
};

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
GW90_DEVI void tg_ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}
GW90_DEVI void tg_ldsm_x4_t(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}
GW90_DEVI void tg_tma_load_2d_hint(void* dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4}], [%2], %5;\n"
               :: "r"(smem_u32(dst)), "l"(m), "r"(smem_u32(bar)), "r"(c0), "r"(c1), "l"(pol) : "memory");
}
GW90_DEVI uint32_t tg_packB(float a, float b) {
  uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(b), "f"(a)); return r;
}
GW90_DEVI float tg_sigmH(float v) {
  float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f);
}
GW90_DEVI void tg_fence_regs32(float (&d)[32]) {
#pragma unroll
  for (int i = 0; i < 32; ++i) { asm volatile("" : "+f"(d[i])); }
}
#endif

template <bool VBIAS, int N_OUT>
__global__ void __launch_bounds__(LayToutGin320::NTH, 1)
toutGinW90Fp8K(const __grid_constant__ ParamsToutGin ptg) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using L = LayToutGin320;
  constexpr int C = L::C, NW = L::NW, NTH = L::NTH;
  constexpr int K_FULL = L::K_FULL, NSL64 = L::NSL64, NBLK = L::NBLK, NB = L::NB;
  constexpr int W_STG_OUT = L::W_STG_OUT, SLOT_W = L::SLOT_W;
  constexpr int STG_HALF = L::STG_HALF, STG_WG = L::STG_WG;
  constexpr uint32_t SLAB = L::SLAB;
  constexpr bool V_STM = LF_GINW90_V_STMATRIX != 0;

  const Params& p = ptg.g;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const unsigned n = (unsigned)p.n;
  const unsigned KT = (n + 63u) >> 6;
  const int t64 = (int)(n * KT);
  const int items = (t64 + NW - 1) / NW;
  const int nIter = items > (int)blockIdx.x ? (items - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x : 0;
  if (nIter <= 0) { return; }

  extern __shared__ __align__(1024) uint8_t sm[];
  // Overlay [60..220K] (160 KiB, sTail = sm + 60K):
  //   Phase 1A: sProd[3] at [108..132K] (N_OUT=1, prefetched during Phase 2B of it-1!) or [108..156K] (N_OUT=2), ZERO sAtmp!
  //   Phase 1B: sPair[3] at [60..180K] (split per-nb!) + sT2[3] at [180..204K]
  //   Phase 2A: sPair[3] + mp TMA store at [60..180K], OVERLAPPED with sW[1] (b=0) prefetch at [180..220K]!
  //   Phase 2B: myStageBase[3] at [60..108K] + sProd(it+1) at [108..132K] (N_OUT=1) + sW[0..1] at [140..220K]
  // Offsets within bars[] (33 uint64_t = 264 B <= 512 B):
  constexpr int O_PROD = 0, O_PRODE = 6, O_WOF = 7, O_WOE = 9, O_TPF = 11, O_T2E = 14;
  constexpr int O_PF0 = 17, O_PF1 = 20, O_PF2 = 23, O_P1BD = 26, O_P2AD = 27, O_WF = 28, O_WE = 30, O_IF = 32;
  uint64_t* const bars = reinterpret_cast<uint64_t*>(sm + L::BAR_O);

  if (tid < C) {
    float* const sTGamma = reinterpret_cast<float*>(sm + L::TG_O);
    float* const sCoeff  = reinterpret_cast<float*>(sm + L::COEFF_O);
    sTGamma[tid] = ptg.tGamma[tid];
    sTGamma[C + tid] = ptg.tBeta[tid];
    sCoeff[tid] = p.gamma[tid];
    sCoeff[C + tid] = p.beta[tid];
    if (p.qb) { sCoeff[2 * C + tid] = p.qb[tid]; }
  }
  if (tid == 0) {
    for (int i = 0; i < NW * 2; ++i) { mbar_init(bars + O_PROD + i, 1); }
    mbar_init(bars + O_PRODE, NW);
    for (int i = 0; i < W_STG_OUT; ++i) { mbar_init(bars + O_WOF + i, 1); mbar_init(bars + O_WOE + i, 4 * NW); }
    for (int i = 0; i < NW; ++i) {
      mbar_init(bars + O_TPF + i, 1); mbar_init(bars + O_T2E + i, 1);
      mbar_init(bars + O_PF0 + i, 1); mbar_init(bars + O_PF1 + i, 1); mbar_init(bars + O_PF2 + i, 1);
    }
    mbar_init(bars + O_P1BD, NW);
    mbar_init(bars + O_P2AD, NW);
    for (int i = 0; i < L::NSL_W; ++i) { mbar_init(bars + O_WF + i, 1); mbar_init(bars + O_WE + i, 4 * NW); }
    mbar_init(bars + O_IF, NW);
    fence_barrier_init();
    prefetch_map(&ptg.mp);
    prefetch_map(&p.tm_o8);
    prefetch_map(&p.tm_vt);
  }
  __syncthreads();

  if (wg == 0) {
    setmaxnreg_dec<32>();
    if (tid == 0) {
      uint64_t polLast;
      asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(polLast));
      uint8_t* const sWout  = sm + NW * 8192;
      uint8_t* const sTail  = sm + L::TAIL_O;
      uint8_t* const sProd0 = sTail + NW * STG_WG;
      uint8_t* const sPair0 = sTail;
      uint8_t* const sT2_0  = sTail + NW * L::PAIR_WG;
      const uint32_t sW_u0  = smem_u32(sTail + 2 * SLOT_W);
      uint32_t wOutIdx = 0;
      int t2EmptyPh = 0;
      uint32_t wPh0 = 0u, wPh1 = 0u;
      bool wU0 = false, wU1 = false;

      auto issueProd = [&](int iterIdx) {
        const int bTile = ((int)blockIdx.x + iterIdx * (int)gridDim.x) * NW;
#pragma unroll
        for (int sl = 0; sl < N_OUT; ++sl) {
#pragma unroll
          for (int w = 0; w < NW; ++w) {
            const int tw = bTile + w;
            const int myI = tw / (int)KT, myJ0 = (tw % (int)KT) * 64;
            mbar_expect(bars + O_PROD + w * 2 + sl, 8192u);
            tma_load_3d(sProd0 + (w * N_OUT + sl) * 8192, &ptg.mprod, bars + O_PROD + w * 2 + sl, myJ0, myI, sl * 64);
          }
        }
      };

      if constexpr (N_OUT == 1) { issueProd(0); }

      for (int it = 0; it < nIter; ++it) {
        if (it > 0) { mbar_wait(bars + O_IF, (it - 1) & 1); }
        const int baseTile = ((int)blockIdx.x + it * (int)gridDim.x) * NW;
        auto tileIJ = [&](int w, int& myI, int& myJ0) {
          const int tw = baseTile + w;
          myI = tw / (int)KT;
          myJ0 = (tw % (int)KT) * 64;
        };

        if constexpr (N_OUT == 2) { issueProd(it); }

        auto issueWout = [&](int nb) {
          const uint32_t st = wOutIdx & 1u, cyc = wOutIdx >> 1;
          if (cyc > 0) { mbar_wait(bars + O_WOE + st, (cyc - 1) & 1u); }
          mbar_expect(bars + O_WOF + st, 16384u);
          tg_tma_load_2d_hint(sWout + st * 16384, &ptg.mwOut, bars + O_WOF + st, 0, nb * 128, polLast);
          ++wOutIdx;
        };
        auto issueT2 = [&](int nb, bool fullBlk) {
          const uint32_t bytes = fullBlk ? 8192u : 4096u;
#pragma unroll
          for (int w = 0; w < NW; ++w) {
            int myI, myJ0; tileIJ(w, myI, myJ0);
            mbar_expect(bars + O_TPF + w, bytes);
            tma_load_3d(sT2_0 + w * 8192, &ptg.mt2, bars + O_TPF + w, nb * 128, myJ0, myI);
            if (fullBlk) { tma_load_3d(sT2_0 + w * 8192 + 4096, &ptg.mt2, bars + O_TPF + w, nb * 128 + 64, myJ0, myI); }
          }
        };
        issueWout(0);
        issueWout(1);
        issueT2(0, true);

        // Wait until consumers finish ldsm_x4_t reading sProd (~15 cycles into it!)
        mbar_wait(bars + O_PRODE, it & 1);

        // Burst sPair[0..2] SPLIT PER-nb (nb=0 first so WGs start updatePair after 48 KiB instead of 120 KiB!)
#pragma unroll
        for (int w = 0; w < NW; ++w) {
          int myI, myJ0; tileIJ(w, myI, myJ0);
          if (baseTile + w >= t64) { myI = (int)n; myJ0 = 0; }
          mbar_expect(bars + O_PF0 + w, 16384u);
          tma_load_3d(sPair0 + w * L::PAIR_WG + 0 * 8192, &ptg.mp, bars + O_PF0 + w, 0, myJ0, myI);
          tma_load_3d(sPair0 + w * L::PAIR_WG + 1 * 8192, &ptg.mp, bars + O_PF0 + w, 64, myJ0, myI);
        }
#pragma unroll
        for (int w = 0; w < NW; ++w) {
          int myI, myJ0; tileIJ(w, myI, myJ0);
          if (baseTile + w >= t64) { myI = (int)n; myJ0 = 0; }
          mbar_expect(bars + O_PF1 + w, 16384u);
          tma_load_3d(sPair0 + w * L::PAIR_WG + 2 * 8192, &ptg.mp, bars + O_PF1 + w, 128, myJ0, myI);
          tma_load_3d(sPair0 + w * L::PAIR_WG + 3 * 8192, &ptg.mp, bars + O_PF1 + w, 192, myJ0, myI);
        }
#pragma unroll
        for (int w = 0; w < NW; ++w) {
          int myI, myJ0; tileIJ(w, myI, myJ0);
          if (baseTile + w >= t64) { myI = (int)n; myJ0 = 0; }
          mbar_expect(bars + O_PF2 + w, 8192u);
          tma_load_3d(sPair0 + w * L::PAIR_WG + 4 * 8192, &ptg.mp, bars + O_PF2 + w, 256, myJ0, myI);
        }
        issueWout(2);
#pragma unroll
        for (int nb = 1; nb < NBLK; ++nb) {
#pragma unroll
          for (int w = 0; w < NW; ++w) { mbar_wait(bars + O_T2E + w, t2EmptyPh & 1); }
          ++t2EmptyPh;
          issueT2(nb, nb < K_FULL);
        }

        auto issueWSlot = [&](int b) {
          const uint32_t bytes = (b == NB) ? (uint32_t)(16 * C) : (uint32_t)SLOT_W;
          const uint8_t* src = (b == NB) ? (p.w40k + (size_t)4 * C * C) : (p.w40k + (size_t)b * SLOT_W);
          if ((b & 1) == 0) {
            if (wU1) { mbar_wait(bars + O_WE + 1, wPh1 ^ 1u); }
            mbar_expect(bars + O_WF + 1, bytes);
            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                         :: "r"(sW_u0 + (uint32_t)SLOT_W), "l"(src), "r"(bytes), "r"(smem_u32(bars + O_WF + 1)), "l"(polLast) : "memory");
            wPh1 ^= 1u; wU1 = true;
          } else {
            if (wU0) { mbar_wait(bars + O_WE + 0, wPh0 ^ 1u); }
            mbar_expect(bars + O_WF + 0, bytes);
            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                         :: "r"(sW_u0), "l"(src), "r"(bytes), "r"(smem_u32(bars + O_WF + 0)), "l"(polLast) : "memory");
            wPh0 ^= 1u; wU0 = true;
          }
        };

        // Wait until Phase 1B finishes reading sT2 [180..204K] -> IMMEDIATELY prefetch sW(b=0) into slot 1 [180..220K] during Phase 2A!
        mbar_wait(bars + O_P1BD, it & 1);
        issueWSlot(0);

        mbar_wait(bars + O_P2AD, it & 1);

        const int b1 = p.bias ? NB + 1 : NB;
        for (int b = 1; b < b1; ++b) {
          issueWSlot(b);
        }

        // Cross-iteration prefetch (N_OUT == 1): load sProd of it+1 into [108..132K] completely hidden behind last WGMMAs of it!
        if constexpr (N_OUT == 1) {
          if (it + 1 < nIter) { issueProd(it + 1); }
        }
      }
    }
    __syncwarp();
    return;
  }

  setmaxnreg_inc<160>();
  const int cw = wg - 1, wiw = warp & 3, g = lane >> 2, q = lane & 3;
  const int bar = 1 + cw;
  const bool elect = (wiw == 0 && lane == 0);

  uint32_t wOutIdx = 0;
  int tpFullPh = 0;
  uint32_t cPh0 = 0u, cPh1 = 0u;

  for (int it = 0; it < nIter; ++it) {
    const int myTile = ((int)blockIdx.x + it * (int)gridDim.x) * NW + cw;
    const bool validTile = (myTile < t64);
    const unsigned prow = validTile ? (unsigned)(myTile / (int)KT) : n;
    const unsigned kt   = validTile ? (unsigned)(myTile % (int)KT) : 0u;
    const int myJ0 = (int)(kt * 64u);

    // -----------------------------------------------------------------
    // Phase 1A: Zero-sAtmp register transpose of mprod (N_OUT slabs) + CenterNorm -> E4M3 sAout[cw]
    // -----------------------------------------------------------------
    {
      const int m = lane >> 3, r8 = lane & 7;
      const uint32_t rl = (uint32_t)(16 * wiw + g);
      uint8_t* const mySAout = sm + cw * 8192;
      const uint32_t sProd_u = smem_u32(sm + L::TAIL_O + NW * STG_WG + cw * N_OUT * 8192);
      const float* const sTGamma = reinterpret_cast<const float*>(sm + L::TG_O);
      const float* const sTBeta  = sTGamma + C;
      const float invC = 1.f / (float)C;
      const float scA = ptg.tScA;
      uint32_t rx[N_OUT][4][4];
      float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
#pragma unroll
      for (int sl = 0; sl < N_OUT; ++sl) {
        mbar_wait(bars + O_PROD + cw * 2 + sl, it & 1);
        const uint32_t slabP = sProd_u + (uint32_t)(sl * 8192);
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          const uint32_t ch = 16 * ks + 8 * (m >> 1) + r8;
          const uint32_t chunk = 2 * wiw + (m & 1);
          uint32_t r0, r1, r2, r3;
          tg_ldsm_x4_t(r0, r1, r2, r3, slabP + ch * 128u + ((chunk ^ (ch & 7u)) << 4));
          rx[sl][ks][0] = r0; rx[sl][ks][1] = r1; rx[sl][ks][2] = r2; rx[sl][ks][3] = r3;
        }
      }
      // Immediately release sProd so Producer bursts sPair[0..2] BEFORE reduction + quantization!
      named_bar_sync(bar, 128);
      if (elect) { mbar_arrive(bars + O_PRODE); }

#pragma unroll
      for (int sl = 0; sl < N_OUT; ++sl) {
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          const float a0 = bflo(rx[sl][ks][0]), a1 = bfhi(rx[sl][ks][0]), a2 = bflo(rx[sl][ks][2]), a3 = bfhi(rx[sl][ks][2]);
          const float b0 = bflo(rx[sl][ks][1]), b1 = bfhi(rx[sl][ks][1]), b2 = bflo(rx[sl][ks][3]), b3 = bfhi(rx[sl][ks][3]);
          sa += (a0 + a1) + (a2 + a3);
          sb += (b0 + b1) + (b2 + b3);
          va = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, va))));
          vb = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, fmaf(b3, b3, vb))));
        }
      }
      sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
      sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
      va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
      vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
      const float mA = sa * invC, mB = sb * invC;
      const float rA = rsqrtf(fmaxf(va * invC - mA * mA, 0.f) + 1e-5f) * scA;
      const float rB = rsqrtf(fmaxf(vb * invC - mB * mB, 0.f) + 1e-5f) * scA;

#pragma unroll
      for (int half2 = 0; half2 < 2; ++half2) {
        uint32_t e0[4], e1[4];
        if constexpr (N_OUT == 2) {
#pragma unroll
          for (int ks = 0; ks < 4; ++ks) {
            const uint32_t r0 = rx[half2][ks][0], r1 = rx[half2][ks][1], r2 = rx[half2][ks][2], r3 = rx[half2][ks][3];
            const int k0 = half2 * 64 + ks * 16 + 2 * q;
            const float2 g0 = *reinterpret_cast<const float2*>(sTGamma + k0);
            const float2 c0 = *reinterpret_cast<const float2*>(sTBeta  + k0);
            const float2 g1 = *reinterpret_cast<const float2*>(sTGamma + k0 + 8);
            const float2 c1 = *reinterpret_cast<const float2*>(sTBeta  + k0 + 8);
            const uint32_t a0 = cvt_e4x2(fmaf((bflo(r0) - mA) * rA, g0.x, c0.x * scA), fmaf((bfhi(r0) - mA) * rA, g0.y, c0.y * scA));
            const uint32_t a1 = cvt_e4x2(fmaf((bflo(r2) - mA) * rA, g1.x, c1.x * scA), fmaf((bfhi(r2) - mA) * rA, g1.y, c1.y * scA));
            const uint32_t b0 = cvt_e4x2(fmaf((bflo(r1) - mB) * rB, g0.x, c0.x * scA), fmaf((bfhi(r1) - mB) * rB, g0.y, c0.y * scA));
            const uint32_t b1 = cvt_e4x2(fmaf((bflo(r3) - mB) * rB, g1.x, c1.x * scA), fmaf((bfhi(r3) - mB) * rB, g1.y, c1.y * scA));
            e0[ks] = a0 | (a1 << 16);
            e1[ks] = b0 | (b1 << 16);
          }
        } else {
          if (half2 == 0) {
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
              const uint32_t r0 = rx[0][ks][0], r1 = rx[0][ks][1], r2 = rx[0][ks][2], r3 = rx[0][ks][3];
              const int k0 = ks * 16 + 2 * q;
              const float2 g0 = *reinterpret_cast<const float2*>(sTGamma + k0);
              const float2 c0 = *reinterpret_cast<const float2*>(sTBeta  + k0);
              const float2 g1 = *reinterpret_cast<const float2*>(sTGamma + k0 + 8);
              const float2 c1 = *reinterpret_cast<const float2*>(sTBeta  + k0 + 8);
              const uint32_t a0 = cvt_e4x2(fmaf((bflo(r0) - mA) * rA, g0.x, c0.x * scA), fmaf((bfhi(r0) - mA) * rA, g0.y, c0.y * scA));
              const uint32_t a1 = cvt_e4x2(fmaf((bflo(r2) - mA) * rA, g1.x, c1.x * scA), fmaf((bfhi(r2) - mA) * rA, g1.y, c1.y * scA));
              const uint32_t b0 = cvt_e4x2(fmaf((bflo(r1) - mB) * rB, g0.x, c0.x * scA), fmaf((bfhi(r1) - mB) * rB, g0.y, c0.y * scA));
              const uint32_t b1 = cvt_e4x2(fmaf((bflo(r3) - mB) * rB, g1.x, c1.x * scA), fmaf((bfhi(r3) - mB) * rB, g1.y, c1.y * scA));
              e0[ks] = a0 | (a1 << 16);
              e1[ks] = b0 | (b1 << 16);
            }
          } else {
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) { e0[ks] = 0u; e1[ks] = 0u; }
          }
        }
        // Wait until all 3 WGs have finished reading sX [0..60K] of it-1 before writing mySAout [0..24K]
        if constexpr (N_OUT == 1) {
          if (half2 == 0 && it > 0) { mbar_wait(bars + O_IF, (it - 1) & 1); }
        }
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          const uint32_t col0 = (uint32_t)(half2 * 64 + ks * 16 + 2 * q);
          const uint32_t oA0 = swz128(rl, col0), oA1 = swz128(rl, col0 + 8);
          *reinterpret_cast<uint16_t*>(mySAout + oA0) = (uint16_t)(e0[ks] & 0xffffu);
          *reinterpret_cast<uint16_t*>(mySAout + oA1) = (uint16_t)(e0[ks] >> 16);
          *reinterpret_cast<uint16_t*>(mySAout + oA0 + 1024) = (uint16_t)(e1[ks] & 0xffffu);
          *reinterpret_cast<uint16_t*>(mySAout + oA1 + 1024) = (uint16_t)(e1[ks] >> 16);
        }
      }
      fence_proxy_async();
      named_bar_sync(bar, 128);
    }

    // -----------------------------------------------------------------
    // Phase 1B: Wout WGMMA + per-nb gate*out + residual into sPair[cw] + mp TMA store
    // -----------------------------------------------------------------
    {
      const float alphaOut = 1.f / (ptg.tScA * scaleOf(ptg.tMxBits));
      const uint32_t rl = (uint32_t)(16 * wiw + g);
      const uint32_t sAout_u = smem_u32(sm + cw * 8192);
      const uint32_t sWout_u = smem_u32(sm + NW * 8192);
      uint8_t* const mySPair = sm + L::TAIL_O + cw * L::PAIR_WG;
      uint8_t* const myST2   = sm + L::TAIL_O + NW * L::PAIR_WG + cw * 8192;
      const uint64_t da = smem_desc128(sAout_u);
      const uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32);

      auto updatePair = [&](uint8_t* sP, const float* accPtr, int nCols8) {
#pragma unroll
        for (int c8 = 0; c8 < 16; ++c8) {
          if (c8 >= nCols8) { break; }
          const uint32_t off = (uint32_t)(c8 >> 3) * 8192u + swz128(rl, (uint32_t)((c8 & 7) * 16)) + 4u * q;
          const uint32_t toff = (uint32_t)(c8 >> 3) * 4096u + rl * 64u + (uint32_t)((c8 & 7) * 8) + 2u * q;
          const uint16_t ea = *reinterpret_cast<const uint16_t*>(myST2 + toff);
          const uint16_t eb = *reinterpret_cast<const uint16_t*>(myST2 + toff + 512u);
          uint32_t ha, hb;
          asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(ha) : "h"(ea));
          asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(hb) : "h"(eb));
          const float2 ga = __half22float2(*reinterpret_cast<const __half2*>(&ha));
          const float2 gb = __half22float2(*reinterpret_cast<const __half2*>(&hb));
          uint32_t* r0 = reinterpret_cast<uint32_t*>(sP + off);
          uint32_t* r1 = r0 + 8 * 128 / 4;
          const uint32_t x0 = *r0, x1 = *r1;
          *r0 = tg_packB(bflo(x0) + accPtr[4 * c8 + 0] * alphaOut * tg_sigmH(ga.x),
                         bfhi(x0) + accPtr[4 * c8 + 1] * alphaOut * tg_sigmH(ga.y));
          *r1 = tg_packB(bflo(x1) + accPtr[4 * c8 + 2] * alphaOut * tg_sigmH(gb.x),
                         bfhi(x1) + accPtr[4 * c8 + 3] * alphaOut * tg_sigmH(gb.y));
        }
      };

#pragma unroll
      for (int nb = 0; nb < NBLK; ++nb) {
        const bool fullBlk = (nb < K_FULL);
        const uint32_t st = wOutIdx & 1u, ph = (wOutIdx >> 1) & 1u;
        mbar_wait(bars + O_WOF + st, ph);
        const uint64_t db = smem_desc128(sWout_u + st * 16384u);
        const uint32_t blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
        uint8_t* const sP = mySPair + nb * 16384;
        if (fullBlk) {
          float acc[64];
          if constexpr (N_OUT == 1) {
            wgmma_fence();
            mma128s8z<0, 0>(acc, alo, ahi, blo, bhi);
            mma128s8<32, 32, 1>(acc, alo, ahi, blo, bhi);
            wgmma_commit();
          } else {
            wgmma_fence();
            chunk128s8z(acc, da, db);
            wgmma_commit();
          }
          wgmma_wait0();
          fence_regs(acc);
          __syncwarp();
          if (lane == 0) { mbar_arrive(bars + O_WOE + st); }
          ++wOutIdx;
          if (nb == 0) { mbar_wait(bars + O_PF0 + cw, it & 1); }
          else { mbar_wait(bars + O_PF1 + cw, it & 1); }
          mbar_wait(bars + O_TPF + cw, tpFullPh & 1);
          ++tpFullPh;
          updatePair(sP, acc, 16);
        } else {
          float acc[32];
          if constexpr (N_OUT == 1) {
            wgmma_fence();
            mma64s8<0, 0, 0>(acc, alo, ahi, blo, bhi);
            mma64s8<32, 32, 1>(acc, alo, ahi, blo, bhi);
            wgmma_commit();
          } else {
            wgmma_fence();
            chunk64s8z(acc, da, db);
            wgmma_commit();
          }
          wgmma_wait0();
          tg_fence_regs32(acc);
          __syncwarp();
          if (lane == 0) { mbar_arrive(bars + O_WOE + st); }
          ++wOutIdx;
          mbar_wait(bars + O_PF2 + cw, it & 1);
          mbar_wait(bars + O_TPF + cw, tpFullPh & 1);
          ++tpFullPh;
          updatePair(sP, acc, 8);
        }
        fence_proxy_async();
        named_bar_sync(bar, 128);
        if (elect) {
          if (nb + 1 < NBLK) { mbar_arrive(bars + O_T2E + cw); }
          if (validTile) {
            tma_store_3d(&ptg.mp, sP, nb * 128, myJ0, (int)prow);
            if (fullBlk) { tma_store_3d(&ptg.mp, sP + 8192, nb * 128 + 64, myJ0, (int)prow); }
            tma_commit();
          }
        }
      }
      if (elect) { mbar_arrive(bars + O_P1BD); }
      mbar_wait(bars + O_P1BD, it & 1);
    }

    // -----------------------------------------------------------------
    // Phase 2A: Exact ginw90ManyK LayerNorm from sPair[cw] -> compact sX (overlaps mp TMA store!)
    // -----------------------------------------------------------------
    {
      const int sg = lane >> 3, slane = lane & 7;
      const unsigned sgMask = 0xffu << (sg * 8);
      const uint8_t* const mySPair = sm + L::TAIL_O + cw * L::PAIR_WG;
      const float* const sCoeff = reinterpret_cast<const float*>(sm + L::COEFF_O);
      const uint32_t sX_u = smem_u32(sm);
#pragma unroll 1
      for (int u4 = 0; u4 < 16; u4 += 4) {
        const int key = 4 * sg + (u4 >> 2);
        const int y = 16 * wiw + (V_STM ? key : u4 + sg);
        const unsigned tok = kt * 64u + (unsigned)y;
        const bool ok = (tok < n) && (prow < n);
        uint4 raw[NSL64];
#pragma unroll
        for (int sl = 0; sl < NSL64; ++sl) {
          raw[sl] = ok ? *reinterpret_cast<const uint4*>(mySPair + sl * 8192 + swz128((uint32_t)y, (uint32_t)(slane << 4)))
                       : make_uint4(0u, 0u, 0u, 0u);
        }
        float s = 0.f, ss = 0.f;
#pragma unroll
        for (int sl = 0; sl < NSL64; ++sl) {
          const uint4 x = raw[sl];
          auto add = [&](uint32_t u) { const float a = bflo(u), b = bfhi(u); s += a; ss = fmaf(a, a, ss); s += b; ss = fmaf(b, b, ss); };
          add(x.x); add(x.y); add(x.z); add(x.w);
        }
#pragma unroll
        for (int o = 4; o; o >>= 1) {
          s += __shfl_xor_sync(sgMask, s, o);
          ss += __shfl_xor_sync(sgMask, ss, o);
        }
        const float mean = s * (1.f / C);
        const float r = rsqrtf(fmaxf(ss * (1.f / C) - mean * mean, 0.f) + 1e-5f);
        const float nmr = -mean * r;
        const uint32_t trow = (uint32_t)(V_STM ? (64 * cw + 16 * wiw + packSlot(key)) : (64 * cw + 16 * wiw + u4 + sg));
#pragma unroll
        for (int sl = 0; sl < NSL64; ++sl) {
          const int ch = sl * 64 + (slane << 3);
          const float4 g0 = *reinterpret_cast<const float4*>(sCoeff + ch);
          const float4 g1 = *reinterpret_cast<const float4*>(sCoeff + ch + 4);
          const float4 b0 = *reinterpret_cast<const float4*>(sCoeff + C + ch);
          const float4 b1 = *reinterpret_cast<const float4*>(sCoeff + C + ch + 4);
          const uint32_t w0 = cvt_e4x2(fmaf(fmaf(bflo(raw[sl].x), r, nmr), g0.x, b0.x) * 16.f, fmaf(fmaf(bfhi(raw[sl].x), r, nmr), g0.y, b0.y) * 16.f) |
                              (cvt_e4x2(fmaf(fmaf(bflo(raw[sl].y), r, nmr), g0.z, b0.z) * 16.f, fmaf(fmaf(bfhi(raw[sl].y), r, nmr), g0.w, b0.w) * 16.f) << 16);
          const uint32_t w1 = cvt_e4x2(fmaf(fmaf(bflo(raw[sl].z), r, nmr), g1.x, b1.x) * 16.f, fmaf(fmaf(bfhi(raw[sl].z), r, nmr), g1.y, b1.y) * 16.f) |
                              (cvt_e4x2(fmaf(fmaf(bflo(raw[sl].w), r, nmr), g1.z, b1.z) * 16.f, fmaf(fmaf(bfhi(raw[sl].w), r, nmr), g1.w, b1.w) * 16.f) << 16);
          const uint32_t s128 = (uint32_t)(sl >> 1), h64 = (uint32_t)(sl & 1);
          if (sl < 2 * K_FULL) {
            const uint32_t cb = h64 * 64u + (uint32_t)(slane << 3);
            const uint32_t off = swz128(trow, cb & ~15u) + (cb & 15u);
            asm volatile("st.shared.v2.b32 [%0], {%1,%2};\n"
                         :: "r"(sX_u + s128 * SLAB + off), "r"(w0), "r"(w1) : "memory");
          } else {
            const uint32_t off = swz64(trow, (uint32_t)(slane << 3));
            asm volatile("st.shared.v2.b32 [%0], {%1,%2};\n"
                         :: "r"(sX_u + (uint32_t)K_FULL * SLAB + off), "r"(w0), "r"(w1) : "memory");
          }
        }
      }
      if (elect) { tma_wait_all(); }
      fence_proxy_async();
      named_bar_sync(bar, 128);
      if (elect) { mbar_arrive(bars + O_P2AD); }
    }

    // -----------------------------------------------------------------
    // Phase 2B: Exact ginw90ManyK<320,3,PACK,W40K> WGMMA + Q8/K8/V8/G/B epilogue
    // -----------------------------------------------------------------
    {
      const uint32_t sX_u = smem_u32(sm);
      const uint32_t sW_u = smem_u32(sm + L::TAIL_O + 2 * SLOT_W);
      uint8_t* const myStageBase = sm + L::TAIL_O + cw * STG_WG;
      const float* const sCoeff = reinterpret_cast<const float*>(sm + L::COEFF_O);
      const float scQ = scaleOf(p.mxQBits), inv = 1.f / (16.f * scQ);
      const float invQ = inv * (p.qScaleLog2e * (LF_QK_BALANCE ? 2.0f : 0.25f));
      const float invK = inv * (LF_QK_BALANCE ? 0.5f : 4.f), invG = inv * 16.f, invV = inv * 0.0625f;

      auto epilogue128 = [&](float (&acc)[64], int b, auto&& mid, auto&& post) {
        fence_regs(acc);
        const int mtx = lane >> 3;
        const int srow = V_STM ? 16 * wiw + packRow(lane & 15) : 16 * wiw + (lane & 7) + 8 * (mtx & 1);
        const int ping = b & 1;
        const uint32_t sw64 = (uint32_t)((srow >> 1) & 3);
        uint8_t* const stage = myStageBase + ping * 2 * STG_HALF;
        const uint32_t sb_u = smem_u32(stage);
        const bool wide = (prow < n);
        auto secOf = [&](int h) { return (128 * b + 64 * h) / C; };
        uint32_t o[2][8];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int col0 = 128 * b + 64 * h, sec = secOf(h), loc0 = col0 - sec * C;
          if (sec != 2) {
            const float sc = (sec == 0) ? invQ : (sec == 1 ? invK : invG);
            const bool gate = (sec == 3) && (p.qb != nullptr);
#pragma unroll
            for (int c = 0; c < 8; c += 2) {
              const int cc = 8 * h + c;
              float b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
              if (gate) {
                const float4 bv = *reinterpret_cast<const float4*>(sCoeff + 2 * C + loc0 + 8 * c + 4 * q);
                b0 = bv.x * 16.f; b1 = bv.y * 16.f; b2 = bv.z * 16.f; b3 = bv.w * 16.f;
              }
              const uint32_t eA0 = cvt_e4x2(fmaf(acc[4 * cc], sc, b0), fmaf(acc[4 * cc + 1], sc, b1));
              const uint32_t eB0 = cvt_e4x2(fmaf(acc[4 * cc + 2], sc, b0), fmaf(acc[4 * cc + 3], sc, b1));
              const uint32_t eA1 = cvt_e4x2(fmaf(acc[4 * (cc + 1)], sc, b2), fmaf(acc[4 * (cc + 1) + 1], sc, b3));
              const uint32_t eB1 = cvt_e4x2(fmaf(acc[4 * (cc + 1) + 2], sc, b2), fmaf(acc[4 * (cc + 1) + 3], sc, b3));
              o[h][c] = eA0 | (eA1 << 16);
              o[h][c + 1] = eB0 | (eB1 << 16);
            }
          } else {
#pragma unroll
            for (int c = 0; c < 8; ++c) {
              const int cc = 8 * h + c;
              const uint32_t v = packV<VBIAS>(acc + 4 * cc, invV, g, p, loc0 + 8 * c + 2 * q);
#if LF_GINW90_V_STMATRIX
              o[h][c] = v;
#else
              const uint32_t x = __shfl_xor_sync(0xffffffffu, v, 4);
              o[h][c] = (g & 1) ? __byte_perm(x, v, 0x7351u) : __byte_perm(v, x, 0x6240u);
#endif
            }
          }
        }
        mid();
        tma_wait_read1();
        named_bar_sync(bar, 128);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int sec = secOf(h);
          const uint32_t sb = sb_u + (uint32_t)(h * STG_HALF);
          if (sec != 2) {
#pragma unroll
            for (int c2 = 0; c2 < 2; ++c2) {
              const uint32_t gran = (uint32_t)(2 * c2 + (mtx >> 1));
              const uint32_t at = (sec == 1) ? (uint32_t)c2 * 2048u + (uint32_t)srow * 32u + (((uint32_t)(mtx >> 1) ^ (((uint32_t)srow >> 2) & 1u)) << 4)
                                             : (uint32_t)srow * 64u + ((gran ^ sw64) << 4);
              stsm_x4(sb + at, o[h][4 * c2], o[h][4 * c2 + 1], o[h][4 * c2 + 2], o[h][4 * c2 + 3]);
            }
          } else {
#if LF_GINW90_V_STMATRIX
            storeV(sb, wiw, lane, o[h]);
#else
            const uint32_t kOff = (uint32_t)(16 * wiw + 4 * (g >> 1));
#pragma unroll
            for (int c = 0; c < 8; ++c) {
              const uint32_t chan = (uint32_t)(8 * (c & 3) + 2 * q + (g & 1));
              asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(sb + (uint32_t)(c >> 2) * 2048u + chan * 64u + (kOff ^ (((chan >> 1) & 3u) << 4))), "r"(o[h][c]) : "memory");
            }
#endif
          }
        }
        fence_proxy_async();
        named_bar_sync(bar, 128);
        post();
        if (elect && wide) {
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int col0 = 128 * b + 64 * h, sec = secOf(h), loc0 = col0 - sec * C;
            const uint32_t sb = sb_u + (uint32_t)(h * STG_HALF);
            const void* sp = stage + h * STG_HALF;
            if (sec == 1) {
              const uint64_t d = (uint64_t)(p.kvPack + (((size_t)(prow >> 2) * KT + kt) * p.heads + (loc0 >> 5)) * 16384u + (prow & 3u) * 2048u);
              bulk_store(d, sb, 2048u); bulk_store(d + 16384u, sb + 2048u, 2048u);
            } else if (sec == 2) {
              tma_store_3d(&p.tm_vt, sp, (int)((prow & 3u) * 128u), 0, (int)(((prow >> 2) * KT + kt) * (unsigned)p.heads) + (loc0 >> 5));
            } else {
              tma_store_3d(&p.tm_o8, sp, (sec == 0 ? 0 : C) + loc0, (int)(kt * 64u), (int)prow);
            }
          }
          tma_commit();
        }
      };

      {
        float acc[64];
        auto issue40 = [&](int bIn) {
          const int s = (bIn & 1) ^ 1;
          if (s == 1) { mbar_wait(bars + O_WF + 1, cPh1); cPh1 ^= 1u; }
          else { mbar_wait(bars + O_WF + 0, cPh0); cPh0 ^= 1u; }
          wgmma_fence();
#pragma unroll
          for (int kc = 0; kc < K_FULL; ++kc) {
            const uint64_t dx = smem_desc128(sX_u + (uint32_t)kc * SLAB + (uint32_t)(cw * 8192));
            const uint64_t dw = smem_desc128(sW_u + (uint32_t)(s * SLOT_W + kc * 16384));
            if (kc == 0) { chunk128s8z(acc, dx, dw); }
            else { chunk128s8<0>(acc, dx, dw); }
          }
          {
            const uint64_t dx = smem_desc64(sX_u + (uint32_t)K_FULL * SLAB + (uint32_t)(cw * L::X_TAIL));
            const uint64_t dw = smem_desc64(sW_u + (uint32_t)(s * SLOT_W + K_FULL * 16384));
            chunk128s8Half(acc, dx, dw);
          }
          wgmma_commit();
        };
        auto retire40 = [&](int bIn) {
          wgmma_wait0();
          __syncwarp();
          if (lane == 0) { mbar_arrive(bars + O_WE + ((bIn & 1) ^ 1)); }
        };
        issue40(0);
        retire40(0);
#pragma unroll 1
        for (int b = 0; b < NB - 1; ++b) { epilogue128(acc, b, [&] { issue40(b + 1); }, [&] { retire40(b + 1); }); }
        epilogue128(acc, NB - 1, [] {}, [] {});
      }
      if (p.bias) {
        const float invB = 1.4426950408889634f / (16.f * scaleOf(p.mxBBits));
        float acc[8];
        constexpr int s = (NB & 1) ^ 1;  // NB = 10 -> even -> slot 1
        if constexpr (s == 1) { mbar_wait(bars + O_WF + 1, cPh1); cPh1 ^= 1u; }
        else { mbar_wait(bars + O_WF + 0, cPh0); cPh0 ^= 1u; }
        wgmma_fence();
#pragma unroll
        for (int kc = 0; kc < K_FULL; ++kc) {
          const uint64_t dx = smem_desc128(sX_u + (uint32_t)kc * SLAB + (uint32_t)(cw * 8192));
          const uint64_t dw = smem_desc128(sW_u + (uint32_t)(s * SLOT_W + kc * 2048));
          if (kc == 0) { chunk16s8<1>(acc, dx, dw); }
          else { chunk16s8<0>(acc, dx, dw); }
        }
        {
          const uint64_t dx = smem_desc64(sX_u + (uint32_t)K_FULL * SLAB + (uint32_t)(cw * L::X_TAIL));
          const uint64_t dw = smem_desc64(sW_u + (uint32_t)(s * SLOT_W + K_FULL * 2048));
          chunk16s8Half(acc, dx, dw);
        }
        wgmma_commit();
        wgmma_wait0();
        fence_regs(acc);
        __syncwarp();
        if (lane == 0) { mbar_arrive(bars + O_WE + s); }
#if LF_GINW90_BIAS_RES
        restoreBias<C>(p, acc, q);
#endif
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
          const unsigned qa = prow;
          const unsigned qb_ = V_STM ? kt * 64u + 16u * wiw + packRow(g + 8 * rr) : kt * 64u + 16u * wiw + g + 8u * rr;
          if (qb_ >= n || qa >= n) { continue; }
#pragma unroll
          for (int c = 0; c < 2; ++c) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              const int h = 8 * c + 2 * q + e;
              if (h < p.heads) { p.bias[((size_t)h * n + qa) * p.stride + qb_] = __float2half(invB * acc[4 * c + 2 * rr + e]); }
            }
          }
        }
      }
    }
    if (elect) { tma_wait_all(); }
    named_bar_sync(bar, 128);
    if (elect) { mbar_arrive(bars + O_IF); }
  }
#else
  if (threadIdx.x == 0) { __trap(); }
#endif
}

void launchE4_ToutGinTU(int C, unsigned grid, const ParamsToutGin& ptg, cudaStream_t stream) {
  (void)C;
  dispatchPackV<320>(ptg.g, [&](auto tag) {
    constexpr bool VBIAS = decltype(tag)::value;
    if (ptg.tSlabs == 1) {
      static LF_TLS bool a1 = false;
      lf_tu::setSmemOnce((toutGinW90Fp8K<VBIAS, 1>), a1, (size_t)LayToutGin320::SMEM, "ginw90::toutGinW90Fp8K<1>");
      toutGinW90Fp8K<VBIAS, 1><<<grid, LayToutGin320::NTH, LayToutGin320::SMEM, stream>>>(ptg);
    } else {
      static LF_TLS bool a2 = false;
      lf_tu::setSmemOnce((toutGinW90Fp8K<VBIAS, 2>), a2, (size_t)LayToutGin320::SMEM, "ginw90::toutGinW90Fp8K<2>");
      toutGinW90Fp8K<VBIAS, 2><<<grid, LayToutGin320::NTH, LayToutGin320::SMEM, stream>>>(ptg);
    }
  });
}
#endif
}  // namespace ginw90
