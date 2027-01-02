// outln90.cuh - AlphaFold 2's MSA16 attention output projection + residual + next LayerNorm on Hopper (sm_90a):
//   msa[r] = bf16(O[r] W + bias + msa[r]);  xn[r] = LN(msa[r])   (emitted as bf16, half, or e4m3 at OLN_F8_SCALE)
// Persistent CTAs of three warpgroups (1 producer + 2 consumers, 128 rows/tile): W [256 n][256 k] bf16 (128 KB) is
// loaded ONCE per CTA into resident SMEM, O [128 m][256 k] bf16 (64 KB) is streamed via TMA, and msa residual rows
// are prefetched via cp.async.cg into warp-private SMEM overlapped with both gemmChain (h=0) and h=0 LN epilogue (h=1).
// Total SMEM = 231,552 B <= 232,448 B. Preserves exact BF16/FP32 outLnK math; keeps outLn16K, Drop, VG, TI=half, T4,
// and non-Hopper GPUs untouched. Off: --define=LF_AF2_OUTLN90=0.
#pragma once
#include "../../af3/src/kshard.h"
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <algorithm>
#include <map>
#include <utility>

#ifndef LF_AF2_OUTLN90
#define LF_AF2_OUTLN90 1
#endif

#ifndef LF_AF2_OUTLN90_RESIDUAL_MATRIX
#define LF_AF2_OUTLN90_RESIDUAL_MATRIX 1
#endif
#ifndef LF_AF2_EXACT_HALVELAST
#define LF_AF2_EXACT_HALVELAST 0
#endif
#ifndef LF_AF2_OUTLN90_FAST
#define LF_AF2_OUTLN90_FAST 0
#endif
#if LF_AF2_OUTLN90_FAST != 0 && LF_AF2_OUTLN90_FAST != 1
#error "LF_AF2_OUTLN90_FAST must be 0 or 1"
#endif

namespace outln90 {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define LF_OUTLN90_DEV 1
#else
#define LF_OUTLN90_DEV 0
#endif

constexpr int C = 256, BM = 128, KS = C / 16;
constexpr int NCWG = 2, NTHR = 128 * (NCWG + 1);
constexpr int W_BYTES = C * C * 2;                         // 128 KB resident W: 4 slabs of [256 n][64 k] bf16, 128B swizzle
constexpr int O_BYTES = BM * C * 2;                        // 64 KB O tile: 4 slabs of [128 m][64 k] bf16, 128B swizzle
constexpr int LDV = C + 8;                                 // 264 bf16/row (bank-conflict-free)
constexpr int V_WG = 32 * LDV * 2;                         // 32 rows/pass (8 rows/warp) per consumer WG = 16,896 B
constexpr int B_BYTES = C * 4;                             // 1 KB cached bias in SMEM
constexpr int SMEM = W_BYTES + O_BYTES + NCWG * V_WG + B_BYTES + 128;
static_assert(SMEM <= 232448, "outln90 shared memory");

template <class TO>
struct Params {
  CUtensorMap tm_o;          // O bf16 [rows][256]: dims {256, rows, 1}, box {64, 128, 1}, 128B swizzle
  CUtensorMap tm_w;          // W K-major bf16 [256 n][256 k]: dims {256, 256, 1}, box {64, 256, 1}, 128B swizzle
  const float* bias;
  __nv_bfloat16* msa;
  const float* lnS; const float* lnO;
  TO* xn;
  long long rows; int tiles;
#if LF_AF2_EXACT_HALVELAST
  int half0;
#endif
  int N, L;                  // when TRANS_MODE != 0: [N][L][256] <-> [L][N][256]
};

#if LF_OUTLN90_DEV
#define OL90_DEVI __device__ __forceinline__
OL90_DEVI uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
OL90_DEVI void barInit(uint64_t* b, uint32_t c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(b)), "r"(c) : "memory"); }
OL90_DEVI void barInitFence() { asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
OL90_DEVI void barArrive(uint64_t* b) { asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(su(b)) : "memory"); }
OL90_DEVI void barExpect(uint64_t* b, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" :: "r"(su(b)), "r"(bytes) : "memory");
}
OL90_DEVI void barWait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok)
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(su(b)), "r"(phase) : "memory");
}
OL90_DEVI void tma3(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(0) : "memory");
}
OL90_DEVI void cpAsync16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(su(dst)), "l"(src) : "memory");
}
OL90_DEVI void cpAsyncCommit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
OL90_DEVI void cpAsyncWait0() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }
OL90_DEVI void prefetchMap(const CUtensorMap* m) { asm volatile("prefetch.tensormap [%0];\n" :: "l"(m) : "memory"); }
template <int N> OL90_DEVI void regsInc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(N)); }
template <int N> OL90_DEVI void regsDec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(N)); }
OL90_DEVI void wgFence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
OL90_DEVI void wgCommit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
OL90_DEVI void wgWait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
template <int N> OL90_DEVI void fenceF(float (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}
OL90_DEVI uint64_t desc(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
OL90_DEVI uint32_t e8x2(float lo, float hi) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(r) : "f"(lo), "f"(hi));
  return (uint32_t)r;
}

template <int OFFA, int OFFB, int SD>
OL90_DEVI void mmaBf256(float (&d)[128], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %128, %132;\nadd.u32 lb, %130, %133;\n"
      "mov.b64 da, {la, %129};\nmov.b64 db, {lb, %131};\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,"
      "%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,"
      "%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
      "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,"
      "%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,"
      "%127}, da, db, 0, 1, 1, 0, 0;\n}\n"
      : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),
        "=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),
        "=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),
        "=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31]),
        "=f"(d[32]),"=f"(d[33]),"=f"(d[34]),"=f"(d[35]),"=f"(d[36]),"=f"(d[37]),"=f"(d[38]),"=f"(d[39]),
        "=f"(d[40]),"=f"(d[41]),"=f"(d[42]),"=f"(d[43]),"=f"(d[44]),"=f"(d[45]),"=f"(d[46]),"=f"(d[47]),
        "=f"(d[48]),"=f"(d[49]),"=f"(d[50]),"=f"(d[51]),"=f"(d[52]),"=f"(d[53]),"=f"(d[54]),"=f"(d[55]),
        "=f"(d[56]),"=f"(d[57]),"=f"(d[58]),"=f"(d[59]),"=f"(d[60]),"=f"(d[61]),"=f"(d[62]),"=f"(d[63]),
        "=f"(d[64]),"=f"(d[65]),"=f"(d[66]),"=f"(d[67]),"=f"(d[68]),"=f"(d[69]),"=f"(d[70]),"=f"(d[71]),
        "=f"(d[72]),"=f"(d[73]),"=f"(d[74]),"=f"(d[75]),"=f"(d[76]),"=f"(d[77]),"=f"(d[78]),"=f"(d[79]),
        "=f"(d[80]),"=f"(d[81]),"=f"(d[82]),"=f"(d[83]),"=f"(d[84]),"=f"(d[85]),"=f"(d[86]),"=f"(d[87]),
        "=f"(d[88]),"=f"(d[89]),"=f"(d[90]),"=f"(d[91]),"=f"(d[92]),"=f"(d[93]),"=f"(d[94]),"=f"(d[95]),
        "=f"(d[96]),"=f"(d[97]),"=f"(d[98]),"=f"(d[99]),"=f"(d[100]),"=f"(d[101]),"=f"(d[102]),"=f"(d[103]),
        "=f"(d[104]),"=f"(d[105]),"=f"(d[106]),"=f"(d[107]),"=f"(d[108]),"=f"(d[109]),"=f"(d[110]),"=f"(d[111]),
        "=f"(d[112]),"=f"(d[113]),"=f"(d[114]),"=f"(d[115]),"=f"(d[116]),"=f"(d[117]),"=f"(d[118]),"=f"(d[119]),
        "=f"(d[120]),"=f"(d[121]),"=f"(d[122]),"=f"(d[123]),"=f"(d[124]),"=f"(d[125]),"=f"(d[126]),"=f"(d[127])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %128, %132;\nadd.u32 lb, %130, %133;\n"
      "mov.b64 da, {la, %129};\nmov.b64 db, {lb, %131};\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,"
      "%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,"
      "%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
      "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,"
      "%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,"
      "%127}, da, db, 1, 1, 1, 0, 0;\n}\n"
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
        "+f"(d[96]),"+f"(d[97]),"+f"(d[98]),"+f"(d[99]),"+f"(d[100]),"+f"(d[101]),"+f"(d[102]),"+f"(d[103]),
        "+f"(d[104]),"+f"(d[105]),"+f"(d[106]),"+f"(d[107]),"+f"(d[108]),"+f"(d[109]),"+f"(d[110]),"+f"(d[111]),
        "+f"(d[112]),"+f"(d[113]),"+f"(d[114]),"+f"(d[115]),"+f"(d[116]),"+f"(d[117]),"+f"(d[118]),"+f"(d[119]),
        "+f"(d[120]),"+f"(d[121]),"+f"(d[122]),"+f"(d[123]),"+f"(d[124]),"+f"(d[125]),"+f"(d[126]),"+f"(d[127])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  }
}
template <int... Is>
OL90_DEVI void gemmChain_(float (&acc)[128], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi, std::integer_sequence<int, Is...>) {
  (mmaBf256<(Is >> 2) * 16384 + (Is & 3) * 32, (Is >> 2) * 32768 + (Is & 3) * 32, Is == 0 ? 0 : 1>(acc, alo, ahi, blo, bhi), ...);
}
OL90_DEVI void gemmChain(float (&acc)[128], uint64_t da, uint64_t db) {
  gemmChain_(acc, (uint32_t)da, (uint32_t)(da >> 32), (uint32_t)db, (uint32_t)(db >> 32), std::make_integer_sequence<int, KS>{});
}
#endif

__global__ void transposeBf16_256K(const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst)
#if LF_OWN(0)
{
  __shared__ __nv_bfloat16 tile[32][33];
  const int k0 = blockIdx.y * 32, n0 = blockIdx.x * 32;
#pragma unroll
  for (int y = threadIdx.y; y < 32; y += 8) tile[y][threadIdx.x] = src[(k0 + y) * C + (n0 + threadIdx.x)];
  __syncthreads();
#pragma unroll
  for (int y = threadIdx.y; y < 32; y += 8) dst[(n0 + y) * C + (k0 + threadIdx.x)] = tile[threadIdx.x][y];
}
#else
;
#endif

template <class TO, int TRANS_MODE = 0>
__global__ void __launch_bounds__(NTHR, 1) outLn90K(const __grid_constant__ Params<TO> p)
#if LF_OWN_AF2(1, 7)
{
#if LF_OUTLN90_DEV
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sW = smem;
  uint8_t* sO = smem + W_BYTES;
  __nv_bfloat16* sV = reinterpret_cast<__nv_bfloat16*>(sO + O_BYTES);
  float* sB = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(sV) + NCWG * V_WG);
  uint64_t* bars = reinterpret_cast<uint64_t*>(sB + C);
  uint64_t *wRes = bars, *oFull = bars + 1, *oEmpty = bars + 2;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int nIter = (p.tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;

  if (tid < C) sB[tid] = p.bias[tid];
  if (tid == 0) {
    barInit(wRes, 1); barInit(oFull, 1); barInit(oEmpty, NCWG);
    barInitFence();
    prefetchMap(&p.tm_o); prefetchMap(&p.tm_w);
    barExpect(wRes, W_BYTES);
#pragma unroll
    for (int kc = 0; kc < 4; ++kc) tma3(su(sW) + kc * 32768, &p.tm_w, wRes, 64 * kc, 0);
  }
  __syncthreads();

  if (wg == 0) {
    regsDec<40>();
    if (warp == 0 && lane == 0) {
      const uint32_t sOu = su(sO);
      for (int t = 0; t < nIter; ++t) {
#if LF_AF2_EXACT_HALVELAST
        const int tile = (int)blockIdx.x + t * (int)gridDim.x;
        const int row0 = (p.half0 && tile >= p.half0)
            ? (p.half0 + ((tile - p.half0) >> 1)) * BM + ((tile - p.half0) & 1) * 64
            : tile * BM;
#else
        const int row0 = ((int)blockIdx.x + t * (int)gridDim.x) * BM;
#endif
        if (t > 0) barWait(oEmpty, (t - 1) & 1);
        barExpect(oFull, O_BYTES);
#pragma unroll
        for (int kc = 0; kc < 4; ++kc) tma3(sOu + kc * 16384, &p.tm_o, oFull, 64 * kc, row0);
      }
    }
    __syncwarp();
    return;
  }

  regsInc<232>();
  const int cw = wg - 1, wiw = warp & 3, g = lane >> 2, q = lane & 3;
  const uint64_t doa = desc(su(sO) + (uint32_t)(cw * 8192));
  const uint64_t dwb = desc(su(sW));
  __nv_bfloat16* Vw = sV + (cw * 4 + wiw) * 8 * LDV;
  const int c0 = lane * 8;

  barWait(wRes, 0);
#if LF_AF2_EXACT_HALVELAST
  const bool idle = cw && p.half0 && nIter > 0 && ((int)blockIdx.x + (nIter - 1) * (int)gridDim.x) >= p.half0;
  const int mine = nIter - (idle ? 1 : 0);
  for (int t = 0; t < mine; ++t) {
    const int tile = (int)blockIdx.x + t * (int)gridDim.x;
    const long long row0 = (p.half0 && tile >= p.half0)
        ? (long long)(p.half0 + ((tile - p.half0) >> 1)) * BM + ((tile - p.half0) & 1) * 64
        : (long long)tile * BM;
    const long long rowBase = row0 + 64 * cw + 16 * wiw;
#else
  for (int t = 0; t < nIter; ++t) {
    const long long rowBase = ((long long)blockIdx.x + (long long)t * gridDim.x) * BM + 64 * cw + 16 * wiw;
#endif
    float out[128];
    barWait(oFull, t & 1);
    wgFence();
    gemmChain(out, doa, dwb);
    wgCommit();
    auto msaRowOf = [&](long long r) __attribute__((always_inline)) -> size_t {
      if constexpr (TRANS_MODE == 2) {
        const size_t col = (size_t)r / (size_t)p.N;
        const size_t rn  = (size_t)r - col * (size_t)p.N;
        return rn * (size_t)p.L + col;
      } else {
        return (size_t)r;
      }
    };
    // Prefetch h=0 residual rows of msa into warp-private Vw while gemmChain runs on tensor cores
#pragma unroll
    for (int r8 = 0; r8 < 8; ++r8) {
      const long long row = rowBase + r8;
      if (row < p.rows) cpAsync16(Vw + r8 * LDV + c0, p.msa + msaRowOf(row) * C + c0);
      else *reinterpret_cast<uint4*>(Vw + r8 * LDV + c0) = make_uint4(0, 0, 0, 0);
    }
    cpAsyncCommit();
    wgWait0();
    fenceF(out);
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
    if (wiw == 0 && lane == 0) barArrive(oEmpty);

    // Load this lane's LN scale/offset via L1-cached __ldg after WGMMA retires
    float sc[8], of[8];
    *reinterpret_cast<float4*>(sc)     = __ldg(reinterpret_cast<const float4*>(p.lnS + c0));
    *reinterpret_cast<float4*>(sc + 4) = __ldg(reinterpret_cast<const float4*>(p.lnS + c0 + 4));
    *reinterpret_cast<float4*>(of)     = __ldg(reinterpret_cast<const float4*>(p.lnO + c0));
    *reinterpret_cast<float4*>(of + 4) = __ldg(reinterpret_cast<const float4*>(p.lnO + c0 + 4));

    // Warp-private 2-pass epilogue: h=0 handles rows [0..7], h=1 handles rows [8..15] of this warp
#if LF_AF2_OUTLN90_FAST
    size_t srH = 0, lrH = 0;
    if constexpr (TRANS_MODE == 1) {
      if (rowBase < p.rows) {
        if ((unsigned long long)p.rows <= 0xffffffffull) {
          const uint32_t r32 = (uint32_t)rowBase, l32 = (uint32_t)p.L;
          const uint32_t s32 = r32 / l32;
          srH = (size_t)s32;
          lrH = (size_t)(r32 - s32 * l32);
        } else {
          srH = (size_t)rowBase / (size_t)p.L;
          lrH = (size_t)rowBase - srH * (size_t)p.L;
        }
      }
    }
#endif
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      if (h == 1 && rowBase + 8 >= p.rows) break;
      cpAsyncWait0();
      __syncwarp();
      // 2. Add accumulator + bias + residual, round once to bf16 in place
#if LF_AF2_OUTLN90_RESIDUAL_MATRIX
      // Address lane 8*m+r supplies row r of matrix m (m = g >> 1).
      // Each x4 instruction gives data lane 4*g+q four pairs in row g.
      const uint32_t base = su(Vw + (lane & 7) * LDV + (g >> 1) * 8);
#pragma unroll
      for (int cc = 0; cc < 32; cc += 8) {
        // Keep two independent x4 loads in flight without staging all 32 pairs.
        uint32_t v[8];
#pragma unroll
        for (int i = 0; i < 8; i += 4)
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                       : "=r"(v[i]), "=r"(v[i + 1]), "=r"(v[i + 2]), "=r"(v[i + 3])
                       : "r"(base + (cc + i) * 16) : "memory");
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int col = 8 * (cc + i) + 2 * q;
          const float2 bf = *reinterpret_cast<const float2*>(sB + col);
          const int k = 4 * (cc + i) + 2 * h;
          const float a = (out[k]     + bf.x) + __uint_as_float(v[i] << 16);
          const float b = (out[k + 1] + bf.y) + __uint_as_float(v[i] & 0xffff0000u);
          asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(v[i]) : "f"(b), "f"(a));
        }
#pragma unroll
        for (int i = 0; i < 8; i += 4)
          asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                       :: "r"(base + (cc + i) * 16), "r"(v[i]), "r"(v[i + 1]), "r"(v[i + 2]), "r"(v[i + 3]) : "memory");
      }
#else
#pragma unroll
      for (int cc = 0; cc < 32; ++cc) {
        const int col = 8 * cc + 2 * q;
        const float2 bf = *reinterpret_cast<const float2*>(sB + col);
        __nv_bfloat162* vp = reinterpret_cast<__nv_bfloat162*>(Vw + g * LDV + col);
        const float2 rf = __bfloat1622float2(*vp);
        const float a = (out[4 * cc + 2 * h]     + bf.x) + rf.x;
        const float b = (out[4 * cc + 2 * h + 1] + bf.y) + rf.y;
        *vp = __floats2bfloat162_rn(a, b);
      }
#endif
      __syncwarp();
#if LF_AF2_OUTLN90_FAST
      // 3. Warp-per-row: store msa, prefetch h=1 msa into freed Vw slot, exact 2-pass LN, store xn
#pragma unroll 1
      for (int r8 = 0; r8 < 8; ++r8) {
        const long long row = rowBase + 8 * h + r8;
        if (row >= p.rows) break;
        const uint4 ob = *reinterpret_cast<const uint4*>(Vw + r8 * LDV + c0);
        if (h == 0) {
          const long long row1 = rowBase + 8 + r8;
          if (row1 < p.rows) cpAsync16(Vw + r8 * LDV + c0, p.msa + msaRowOf(row1) * C + c0);
          else *reinterpret_cast<uint4*>(Vw + r8 * LDV + c0) = make_uint4(0, 0, 0, 0);
        }
        const size_t mRow = msaRowOf(row);
        *reinterpret_cast<uint4*>(p.msa + mRow * C + c0) = ob;
        float v[8];
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&ob);
#pragma unroll
        for (int e = 0; e < 4; ++e) { const float2 f = __bfloat1622float2(bp[e]); v[2 * e] = f.x; v[2 * e + 1] = f.y; }
        float s = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) s += v[e];
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
        const float mean = s / C;
        float q2 = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) { const float d = v[e] - mean; q2 += d * d; }
        for (int o = 16; o; o >>= 1) q2 += __shfl_xor_sync(~0u, q2, o);
        const float inv = rsqrtf(q2 / C + 1e-5f);
        size_t dstRow = mRow;
        if constexpr (TRANS_MODE == 1) {
          dstRow = lrH * (size_t)p.N + srH;
          if (++lrH == (size_t)p.L) { lrH = 0; ++srH; }
        }
        if constexpr (std::is_same_v<TO, __nv_fp8_e4m3>) {
          const float k0 = (v[0] - mean) * inv * sc[0] + of[0], k1 = (v[1] - mean) * inv * sc[1] + of[1];
          const float k2 = (v[2] - mean) * inv * sc[2] + of[2], k3 = (v[3] - mean) * inv * sc[3] + of[3];
          const float k4 = (v[4] - mean) * inv * sc[4] + of[4], k5 = (v[5] - mean) * inv * sc[5] + of[5];
          const float k6 = (v[6] - mean) * inv * sc[6] + of[6], k7 = (v[7] - mean) * inv * sc[7] + of[7];
          const uint32_t p0 = e8x2(k0 * OLN_F8_SCALE, k1 * OLN_F8_SCALE) | (e8x2(k2 * OLN_F8_SCALE, k3 * OLN_F8_SCALE) << 16);
          const uint32_t p1 = e8x2(k4 * OLN_F8_SCALE, k5 * OLN_F8_SCALE) | (e8x2(k6 * OLN_F8_SCALE, k7 * OLN_F8_SCALE) << 16);
          *reinterpret_cast<uint2*>(p.xn + dstRow * C + c0) = make_uint2(p0, p1);
        } else {
          uint4 xo;
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float a = (v[2 * e]     - mean) * inv * sc[2 * e]     + of[2 * e];
            const float b = (v[2 * e + 1] - mean) * inv * sc[2 * e + 1] + of[2 * e + 1];
            if constexpr (std::is_same_v<TO, half>) {
              reinterpret_cast<half2*>(&xo)[e] = __floats2half2_rn(a, b);
            } else {
              reinterpret_cast<__nv_bfloat162*>(&xo)[e] = __floats2bfloat162_rn(a, b);
            }
          }
          *reinterpret_cast<uint4*>(p.xn + dstRow * C + c0) = xo;
        }
      }
#else
      // 3. Warp-per-row: store msa, prefetch h=1 msa into freed Vw slot, exact 2-pass LN, store xn
#pragma unroll 1
      for (int r8 = 0; r8 < 8; ++r8) {
        const long long row = rowBase + 8 * h + r8;
        if (row >= p.rows) break;
        const uint4 ob = *reinterpret_cast<const uint4*>(Vw + r8 * LDV + c0);
        if (h == 0) {
          const long long row1 = rowBase + 8 + r8;
          if (row1 < p.rows) cpAsync16(Vw + r8 * LDV + c0, p.msa + msaRowOf(row1) * C + c0);
          else *reinterpret_cast<uint4*>(Vw + r8 * LDV + c0) = make_uint4(0, 0, 0, 0);
        }
        const size_t mRow = msaRowOf(row);
        *reinterpret_cast<uint4*>(p.msa + mRow * C + c0) = ob;
        float v[8];
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&ob);
#pragma unroll
        for (int e = 0; e < 4; ++e) { const float2 f = __bfloat1622float2(bp[e]); v[2 * e] = f.x; v[2 * e + 1] = f.y; }
        float s = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) s += v[e];
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
        const float mean = s / C;
        float q2 = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) { const float d = v[e] - mean; q2 += d * d; }
        for (int o = 16; o; o >>= 1) q2 += __shfl_xor_sync(~0u, q2, o);
        const float inv = rsqrtf(q2 / C + 1e-5f);
        if constexpr (std::is_same_v<TO, __nv_fp8_e4m3>) {
          const float k0 = (v[0] - mean) * inv * sc[0] + of[0], k1 = (v[1] - mean) * inv * sc[1] + of[1];
          const float k2 = (v[2] - mean) * inv * sc[2] + of[2], k3 = (v[3] - mean) * inv * sc[3] + of[3];
          const float k4 = (v[4] - mean) * inv * sc[4] + of[4], k5 = (v[5] - mean) * inv * sc[5] + of[5];
          const float k6 = (v[6] - mean) * inv * sc[6] + of[6], k7 = (v[7] - mean) * inv * sc[7] + of[7];
          const uint32_t p0 = e8x2(k0 * OLN_F8_SCALE, k1 * OLN_F8_SCALE) | (e8x2(k2 * OLN_F8_SCALE, k3 * OLN_F8_SCALE) << 16);
          const uint32_t p1 = e8x2(k4 * OLN_F8_SCALE, k5 * OLN_F8_SCALE) | (e8x2(k6 * OLN_F8_SCALE, k7 * OLN_F8_SCALE) << 16);
          size_t dstRow = mRow;
          if constexpr (TRANS_MODE == 1) {
            const size_t sr = (size_t)row / (size_t)p.L;
            const size_t lr = (size_t)row - sr * (size_t)p.L;
            dstRow = lr * (size_t)p.N + sr;
          }
          *reinterpret_cast<uint2*>(p.xn + dstRow * C + c0) = make_uint2(p0, p1);
        } else {
          uint4 xo;
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float a = (v[2 * e]     - mean) * inv * sc[2 * e]     + of[2 * e];
            const float b = (v[2 * e + 1] - mean) * inv * sc[2 * e + 1] + of[2 * e + 1];
            if constexpr (std::is_same_v<TO, half>)
              reinterpret_cast<half2*>(&xo)[e] = __floats2half2_rn(a, b);
            else
              reinterpret_cast<__nv_bfloat162*>(&xo)[e] = __floats2bfloat162_rn(a, b);
          }
          size_t dstRow = mRow;
          if constexpr (TRANS_MODE == 1) {
            const size_t sr = (size_t)row / (size_t)p.L;
            const size_t lr = (size_t)row - sr * (size_t)p.L;
            dstRow = lr * (size_t)p.N + sr;
          }
          *reinterpret_cast<uint4*>(p.xn + dstRow * C + c0) = xo;
        }
      }
#endif
      if (h == 0) cpAsyncCommit();
    }
  }
#else
  if (threadIdx.x == 0) __trap();
#endif
}
#else
;
#endif

#ifndef OUTLN90_NO_HOST
inline bool on() { static const bool h = LF_AF2_OUTLN90 && hopperKernels(); return h; }
inline const __nv_bfloat16* wKmOf(const __nv_bfloat16* W) {
  static LF_TLS std::map<const __nv_bfloat16*, __nv_bfloat16*> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { cache.clear(); }); hooked = true; }
  auto it = cache.find(W);
  if (it != cache.end()) return it->second;
  cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(STREAM, &cs) == cudaSuccess && cs != cudaStreamCaptureStatusNone) return nullptr;
  __nv_bfloat16* dst = wpool<__nv_bfloat16>((size_t)C * C);
  transposeBf16_256K<<<dim3(8, 8), dim3(32, 8), 0, STREAM>>>(W, dst);
  CK(cudaGetLastError());
  return cache[W] = dst;
}
inline void warm(const __nv_bfloat16* W) { if (on() && W) wKmOf(W); }

template <class TO>
inline bool run(const __nv_bfloat16* O, const __nv_bfloat16* W, const float* bias, __nv_bfloat16* msa,
                const float* lnS, const float* lnO, TO* xn, size_t rows, int transN = 0, int transL = 0, int transMode = -1) {
  if (!on() || !O || !W || !bias || !msa || !lnS || !lnO || !xn || rows <= 2048 || rows > (size_t)0x7fffffff) return false;
  Params<TO> p;
  const __nv_bfloat16* wk = wKmOf(W);
  if (!wk) return false;
  p.tm_w = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, wk, { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 },
                      { 64, 256, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_o = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, O, { (uint64_t)C, rows, 1 }, { (uint64_t)C * 2, rows * C * 2 },
                      { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.bias = bias; p.msa = msa; p.lnS = lnS; p.lnO = lnO; p.xn = xn;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  p.rows = (long long)rows;
#if LF_AF2_EXACT_HALVELAST
  {
    const int orig = (int)((rows + BM - 1) / BM);
    const int full = (sms > 0) ? (orig / sms) * sms : 0;
    const int rest = orig - full;
    if (full > 0 && rest > 0 && 2 * rest <= sms) {
      p.half0 = full;
      p.tiles = full + 2 * rest;
    } else {
      p.half0 = 0;
      p.tiles = orig;
    }
  }
#else
  p.tiles = (int)((rows + BM - 1) / BM);
#endif
  p.N = transN; p.L = transL;
  const int tm = (transMode >= 0) ? transMode : ((transN > 0 && transL > 0) ? 1 : 0);
  if (tm == 2) {
    static LF_TLS bool attrTI = false;
    if (!attrTI) { smemAttrNamed(outLn90K<TO, 2>, (size_t)SMEM, "outln90::outLn90K<TI>"); attrTI = true; }
    outLn90K<TO, 2><<<(unsigned)std::min(p.tiles, sms), NTHR, SMEM, STREAM>>>(p);
  } else if (tm == 1) {
    static LF_TLS bool attrT = false;
    if (!attrT) { smemAttrNamed(outLn90K<TO, 1>, (size_t)SMEM, "outln90::outLn90K<T>"); attrT = true; }
    outLn90K<TO, 1><<<(unsigned)std::min(p.tiles, sms), NTHR, SMEM, STREAM>>>(p);
  } else {
    static LF_TLS bool attr = false;
    if (!attr) { smemAttrNamed(outLn90K<TO, 0>, (size_t)SMEM, "outln90::outLn90K"); attr = true; }
    outLn90K<TO, 0><<<(unsigned)std::min(p.tiles, sms), NTHR, SMEM, STREAM>>>(p);
  }
  CK(cudaGetLastError());
  return true;
}
#endif
}  // namespace outln90
