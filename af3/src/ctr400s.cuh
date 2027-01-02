// ctr400s.cuh - Hopper 16-bit triangle contraction on 400- and 416-row planes (L=385..416):
//   p[c][r][s] = alpha sum_k x[c][r][k] y[c][s][k]   (x, y bf16 [C][ldA][ldA], K contiguous; p bf16 [C][ldC][ldC], out-of-place; f32 accum)
// Persistent warp-specialized wgmma GEMM with 128 x 208 tiles (2 x 208 = 416 cols; TMA zero-pads/clamps past np),
// 4-stage [128x64 | 208x64] 128B-swizzled ring, 1 TMA loader + 2 consumer warpgroups (m64n208k16), overlapped TMA stores.
// Same k16 f32 accumulation order as cuBLASLt -> byte-identical output.
// Compile with -DLF_CTR400S=0 to fall back to cuBLASLt.
#pragma once
#include "kshard.h"
#include "tc8_90.cuh"

#ifndef LF_CTR400S
#define LF_CTR400S 1
#endif
// KITE's two 200-column tiles at 400 only. Requires the rotated schedule.
// The independent six-tile tail experiment takes precedence if enabled.
#ifndef LF_CTR400S_N200
#define LF_CTR400S_N200 0
#endif
#if LF_CTR400S_N200 != 0 && LF_CTR400S_N200 != 1
#error "LF_CTR400S_N200 must be 0 or 1"
#endif
#ifndef LF_CTR400S_TAIL
#define LF_CTR400S_TAIL 0
#endif
#if LF_CTR400S_TAIL != 0 && LF_CTR400S_TAIL != 1
#error "LF_CTR400S_TAIL must be 0 or 1"
#endif
#ifndef LF_CTR400S_ROT
#define LF_CTR400S_ROT 1
#endif

namespace ctr4s {
using namespace tc8;
#define CTR4S_DEVI __device__ __forceinline__
#if LF_TC8
CTR4S_DEVI void initN(float (&d)[104], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n208k16.f32.bf16.bf16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
    "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
    "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
    "%96,%97,%98,%99,%100,%101,%102,%103}, %104, %105, 0, 1, 1, 0, 0;\n"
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
      "=f"(d[96]),"=f"(d[97]),"=f"(d[98]),"=f"(d[99]),"=f"(d[100]),"=f"(d[101]),"=f"(d[102]),"=f"(d[103])
    : "l"(da), "l"(db));
}
CTR4S_DEVI void accumN(float (&d)[104], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n208k16.f32.bf16.bf16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
    "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
    "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
    "%96,%97,%98,%99,%100,%101,%102,%103}, %104, %105, 1, 1, 1, 0, 0;\n"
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
      "+f"(d[96]),"+f"(d[97]),"+f"(d[98]),"+f"(d[99]),"+f"(d[100]),"+f"(d[101]),"+f"(d[102]),"+f"(d[103])
    : "l"(da), "l"(db));
}
#if LF_CTR400S_N200 && LF_CTR400S_ROT && !LF_CTR400S_TAIL
CTR4S_DEVI void initN(float (&d)[100], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n200k16.f32.bf16.bf16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
    "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
    "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
    "%96,%97,%98,%99}, %100, %101, 0, 1, 1, 0, 0;\n"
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
      "=f"(d[96]),"=f"(d[97]),"=f"(d[98]),"=f"(d[99])
    : "l"(da), "l"(db));
}
CTR4S_DEVI void accumN(float (&d)[100], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n200k16.f32.bf16.bf16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
    "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
    "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
    "%96,%97,%98,%99}, %100, %101, 1, 1, 1, 0, 0;\n"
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
    : "l"(da), "l"(db));
}
#endif
#endif

constexpr int BM = 128, BN = 208, A_T = BM * 128, B_T = BN * 128, NST = 4;
#if LF_CTR400S_N200 && LF_CTR400S_ROT && !LF_CTR400S_TAIL
constexpr int BN400 = 200;
#else
constexpr int BN400 = BN;
#endif

// Keep producer, consumers, launch attributes and output TMA pitch in agreement.
// For scalar packed stores the bank is (g * N/2 + q + constant) % 32.
// Across one warp this visits all 32 banks for N=200, 16 for N=208.
template <int N> struct FourStage {
  static constexpr int stage = A_T + N * 128;
  static constexpr int output = NST * stage;
  static constexpr int barriers = output + BM * N * 2;
  static constexpr int bytes = barriers + 2 * NST * 8 + 1024;
  static_assert((N == 200 || N == 208) && stage % 1024 == 0 && bytes <= 232448, "ctr4s shared memory");
};
constexpr int SMEM = FourStage<BN>::bytes, SMEM400 = FourStage<BN400>::bytes;
static_assert(2 * BN400 >= 400 && 2 * BN == 416, "ctr4s two N tiles");

struct Params { CUtensorMap ma, mb, mp; int MT, NT, tiles, kt, trig; float alpha; };

inline bool applies(int np, int ldA, size_t csA, int ldC, size_t csC,
                    const __nv_bfloat16* x, const __nv_bfloat16* y, const __nv_bfloat16* p) {
  return LF_CTR400S && (np == 400 || np == 416) &&
         (ldA & 7) == 0 && (ldC & 7) == 0 && (csA & 7) == 0 && (csC & 7) == 0 &&
         ldA >= np && ldC >= np && p != x && p != y && hopperKernels();
}

template <int LAST_KS>
__global__ void __launch_bounds__(384, 1) contract4sK(const __grid_constant__ Params p)
#if LF_OWN(0)
{
#if LF_TC8
  constexpr int N = LAST_KS == 1 ? BN400 : BN;
  using L = FourStage<N>;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::barriers);
  uint64_t* empty = full + NST;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  if (tid == 0) {
    pfTmaps(&p.ma, &p.mb, &p.mp);
    for (int i = 0; i < NST; ++i) { barInit(full + i, 1); barInit(empty + i, 2); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  PDL_WAIT();
  if (p.trig == 1) { PDL_TRIGGER(); }
  const int per = p.MT * p.NT;
  auto decodeTile = [&](int t, int& c, int& mt, int& nt) __attribute__((always_inline)) {
    if constexpr (LF_CTR400S_ROT) {
      // M-fast tile order with rotated M per plane (WARP/KITE): adjacent CTAs share 208-row B tiles,
      // and mt==3 rotates across passes so the alternating tail owner balances both consumer WGs.
      c = t >> 3;
      const int r = t & 7;
      nt = (r >> 2) & 1;
      mt = (r & 3) ^ (nt << 1) ^ (c & 1);
    } else {
      c = t / per;
      const int r = t % per;
      mt = r / p.NT;
      nt = r % p.NT;
    }
  };
  if (wg == 2) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (tid == 256) {
      int slot = 0, lap = 0, cnt = 0;
      for (int t = blockIdx.x; t < p.tiles; t += gridDim.x) {
        int c, mt, nt; decodeTile(t, c, mt, nt);
        for (int kt = 0; kt < p.kt; ++kt) {
          if (cnt >= NST) barWait(empty + slot, (uint32_t)((lap - 1) & 1));
          const uint32_t st = su(smem) + (uint32_t)(slot * L::stage);
          barExpect(full + slot, (uint32_t)L::stage);
          tma3(st, &p.ma, full + slot, kt * 64, mt * BM, c);
          tma3(st + A_T, &p.mb, full + slot, kt * 64, nt * N, c);
          ++cnt; slot = (slot + 1 == NST) ? 0 : slot + 1; lap += (slot == 0);
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
  const int w = wg, g = lane >> 2, q = lane & 3;
  const bool lead = wiw == 0 && lane == 0;
  uint8_t* stg = smem + L::output + w * (64 * N * 2);
  const float al = p.alpha;
  int slot = 0, lap = 0, pass = 0;
  bool stored = false;
  for (int t = blockIdx.x; t < p.tiles; t += gridDim.x, ++pass) {
    int c, mt, nt; decodeTile(t, c, mt, nt);
    if constexpr (LF_CTR400S_ROT) {
      // On mt == 3 (rows 384..447, at most 32 valid rows for np <= 416), rows 448..511 are empty.
      // Alternate which physical WG owns the valid half every 4 passes (KITE); the idle WG skips wgmma+epilogue.
      if (mt == 3 && w != ((pass >> 2) & 1)) {
        // (one thread waits and releases, and the group joins after: with all 128 waiting and one releasing, a warp two laps late
        //  would find its slot's phase come round again and wait for ever - CODEX)
        for (int kt = 0; kt < p.kt; ++kt) {
          if (lead) { barWait(full + slot, (uint32_t)(lap & 1)); barArrive(empty + slot); }
          slot = (slot + 1 == NST) ? 0 : slot + 1; lap += (slot == 0);
        }
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + w) : "memory");
        continue;
      }
    }
    const int logicalW = (LF_CTR400S_ROT && mt == 3) ? 0 : w;
    float d[N / 2];
    {
      barWait(full + slot, (uint32_t)(lap & 1));
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      const uint32_t a0 = su(smem) + (uint32_t)(slot * L::stage) + (uint32_t)(logicalW * 64 * 128);
      const uint32_t b0 = su(smem) + (uint32_t)(slot * L::stage + A_T);
      initN(d, desc128(a0),      desc128(b0));
      accumN(d, desc128(a0 + 32), desc128(b0 + 32));
      accumN(d, desc128(a0 + 64), desc128(b0 + 64));
      accumN(d, desc128(a0 + 96), desc128(b0 + 96));
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      slot = (slot + 1 == NST) ? 0 : slot + 1; lap += (slot == 0);
    }
    for (int kt = 1; kt < p.kt - 1; ++kt) {
      barWait(full + slot, (uint32_t)(lap & 1));
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      const uint32_t a0 = su(smem) + (uint32_t)(slot * L::stage) + (uint32_t)(logicalW * 64 * 128);
      const uint32_t b0 = su(smem) + (uint32_t)(slot * L::stage + A_T);
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) accumN(d, desc128(a0 + ks * 32), desc128(b0 + ks * 32));
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
      if (lead) barArrive(empty + (slot == 0 ? NST - 1 : slot - 1));
      slot = (slot + 1 == NST) ? 0 : slot + 1; lap += (slot == 0);
    }
    {
      // Last K group (k = 384..np-1): only LAST_KS k16 sub-steps are non-zero (1 for 400, 2 for 416).
      barWait(full + slot, (uint32_t)(lap & 1));
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      const uint32_t a0 = su(smem) + (uint32_t)(slot * L::stage) + (uint32_t)(logicalW * 64 * 128);
      const uint32_t b0 = su(smem) + (uint32_t)(slot * L::stage + A_T);
#pragma unroll
      for (int ks = 0; ks < LAST_KS; ++ks) accumN(d, desc128(a0 + ks * 32), desc128(b0 + ks * 32));
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
      if (lead) barArrive(empty + (slot == 0 ? NST - 1 : slot - 1));
      slot = (slot + 1 == NST) ? 0 : slot + 1; lap += (slot == 0);
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    if (lead) barArrive(empty + (slot == 0 ? NST - 1 : slot - 1));
#pragma unroll
    for (int i = 0; i < N / 2; ++i) { asm volatile("" : "+f"(d[i]) :: "memory"); }
    if (stored && lead) { asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); }
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + w) : "memory");
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      uint32_t* row = reinterpret_cast<uint32_t*>(stg + (16 * wiw + g + 8 * hr) * (N * 2) + 4 * q);
#pragma unroll
      for (int j = 0; j < N / 8; ++j) {
        const float v0 = d[4 * j + 2 * hr], v1 = d[4 * j + 2 * hr + 1];
        row[4 * j] = (al == 1.f) ? packB(v0, v1) : packB(al * v0, al * v1);
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + w) : "memory");
    if (lead) {
      asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                   :: "l"(&p.mp), "r"(su(stg)), "r"(nt * N), "r"(mt * BM + 64 * logicalW), "r"(c) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
    stored = true;
  }
  if (lead) { asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory"); }
#endif
}
#else
;
#endif

#if LF_CTR400S_TAIL && LF_CTR400S && LF_CTR400S_ROT
// WARP C393. For a 400-row plane, pull rows 384..399 into the tile at 256, so each
// channel needs six tiles instead of eight. This branch writes BF16. Three input stages
// leave room for an independent 80-row output per consumer, including its own tail.
struct TailParams { CUtensorMap ma, mat, mb, mp, mpt; int tiles; float alpha; };
constexpr int TNST = 3, TA = 144 * 128, TSTAGE = TA + B_T, TOC = TNST * TSTAGE;
constexpr int TOUT = 80 * BN * 2, TBAR = TOC + 2 * TOUT, TSMEM = TBAR + 2 * TNST * 8 + 1024;
static_assert(BM == 128 && BN == 208 && TSMEM <= 232448 && TSTAGE % 1024 == 0, "ctr4s tail layout");

#if LF_TC8
// Transposed tail. Each product covers 64 Y rows and the same last 16 X rows.
// Use the same K order as contract4sK and transpose the output registers at the store.
// D layout, PTX ISA figure 152: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-register-fragment-wgmma-64n16
template <bool FIRST>
CTR4S_DEVI void s16tail(float* d, uint64_t y, uint64_t x) {
  if constexpr (FIRST) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, 0, 1, 1, 0, 0;\n"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7])
                 : "l"(y), "l"(x));
  } else {
    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, 1, 1, 1, 0, 0;\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "l"(y), "l"(x));
  }
}

template <bool TAIL, bool FIRST>
CTR4S_DEVI void step400(float (&d)[104], float* e, uint32_t a, uint32_t b, uint32_t x) {
  if constexpr (FIRST) { initN(d, desc128(a), desc128(b)); }
  else { accumN(d, desc128(a), desc128(b)); }
  if constexpr (TAIL) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int y = i == 3 ? 144 : 64 * i;
      s16tail<FIRST>(e + 8 * i, desc128(b + y * 128), desc128(x));
    }
  }
}

template <bool TAIL>
CTR4S_DEVI void tile400(const TailParams& p, uint8_t* smem, int c, int mt, int nt, int w, int logical,
                       int& slot, int& lap, bool stored) {
  const int wiw = (threadIdx.x >> 5) & 3, lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3;
  const bool lead = wiw == 0 && lane == 0;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + TBAR);
  uint64_t* empty = full + TNST;
  float d[BN / 2], e[TAIL ? 32 : 1];
  for (int kt = 0; kt < 7; ++kt) {
    barWait(full + slot, (uint32_t)(lap & 1));
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    const uint32_t st = su(smem) + (uint32_t)(slot * TSTAGE);
    const uint32_t a = st + (uint32_t)(logical * 64 * 128), b = st + TA, x = st + A_T;
    if (kt == 0) { step400<TAIL, true>(d, e, a, b, x); }
    else { step400<TAIL, false>(d, e, a, b, x); }
    if (kt < 6) {
#pragma unroll
      for (int k = 32; k < 128; k += 32) step400<TAIL, false>(d, e, a + k, b + k, x + k);
    }
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    if (kt) {
      asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
      if (lead) barArrive(empty + (slot == 0 ? TNST - 1 : slot - 1));
    }
    slot = (slot + 1 == TNST) ? 0 : slot + 1;
    lap += (slot == 0);
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  if (lead) barArrive(empty + (slot == 0 ? TNST - 1 : slot - 1));
#pragma unroll
  for (int i = 0; i < BN / 2; ++i) { asm volatile("" : "+f"(d[i]) :: "memory"); }
  if constexpr (TAIL) {
#pragma unroll
    for (int i = 0; i < 32; ++i) { asm volatile("" : "+f"(e[i]) :: "memory"); }
  }
  // Wait on the last store from this physical warpgroup before reusing its own output.
  if (stored && lead) { asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); }
  asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + w) : "memory");
  uint8_t* stage = smem + TOC + w * TOUT;
  const float al = p.alpha;
#pragma unroll
  for (int hr = 0; hr < 2; ++hr) {
    uint32_t* row = reinterpret_cast<uint32_t*>(stage + (16 * wiw + g + 8 * hr) * (BN * 2) + 4 * q);
#pragma unroll
    for (int j = 0; j < BN / 8; ++j) {
      const float v0 = d[4 * j + 2 * hr], v1 = d[4 * j + 2 * hr + 1];
      row[4 * j] = (al == 1.f) ? packB(v0, v1) : packB(al * v0, al * v1);
    }
  }
  if constexpr (TAIL) {
    auto* last = reinterpret_cast<uint16_t*>(stage) + 64 * BN;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      // Only the final warp adds new columns (192..207) in the overlapping fourth block.
      if (i == 3 && wiw != 3) break;
      const int j = (i == 3 ? 144 : i * 64) + 16 * wiw + g;
#pragma unroll
      for (int z = 0; z < 4; ++z) {
        const float v0 = e[i * 8 + 2 * z], v1 = e[i * 8 + 2 * z + 1];
        const uint32_t packed = (al == 1.f) ? packB(v0, v1) : packB(al * v0, al * v1);
        const int pos = (8 * (z >> 1) + 2 * q) * BN + j + 8 * (z & 1);
        last[pos] = (uint16_t)packed;
        last[pos + BN] = (uint16_t)(packed >> 16);
      }
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + w) : "memory");
  if (lead) {
    asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                 :: "l"(TAIL ? &p.mpt : &p.mp), "r"(su(stage)), "r"(nt * BN), "r"(mt * BM + 64 * logical), "r"(c) : "memory");
    asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
  }
}
#endif

__global__ void __launch_bounds__(384, 1) contract4sTailK(const __grid_constant__ TailParams p)
#if LF_OWN(0)
{
#if LF_TC8
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + TBAR);
  uint64_t* empty = full + TNST;
  const int tid = threadIdx.x, w = __shfl_sync(~0u, tid >> 7, 0);
  if (tid == 0) {
    pfTmaps(&p.ma, &p.mat, &p.mb, &p.mp, &p.mpt);
    for (int i = 0; i < TNST; ++i) { barInit(full + i, 1); barInit(empty + i, 2); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  PDL_WAIT();
  auto decode = [](int t, int& c, int& mt, int& nt) {
    c = t / 6;
    const int r = t - 6 * c;
    nt = r >= 3;
    mt = (r - 3 * nt + c) % 3;
  };
  int slot = 0, lap = 0;
  if (w == 2) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (tid == 256) {
      for (int t = blockIdx.x; t < p.tiles; t += gridDim.x) {
        int c, mt, nt;
        decode(t, c, mt, nt);
        for (int kt = 0; kt < 7; ++kt) {
          if (lap) barWait(empty + slot, (uint32_t)((lap - 1) & 1));
          const uint32_t st = su(smem) + (uint32_t)(slot * TSTAGE);
          barExpect(full + slot, (uint32_t)((mt == 2 ? TA : A_T) + B_T));
          tma3(st, mt == 2 ? &p.mat : &p.ma, full + slot, kt * 64, mt * BM, c);
          tma3(st + TA, &p.mb, full + slot, kt * 64, nt * BN, c);
          slot = (slot + 1 == TNST) ? 0 : slot + 1;
          lap += (slot == 0);
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
  const bool turns = gridDim.x % 6 == 0 && gridDim.x % 18 != 0;
  int pass = 0;
  for (int t = blockIdx.x; t < p.tiles; t += gridDim.x, ++pass) {
    int c, mt, nt;
    decode(t, c, mt, nt);
    // On a repeated three-tile cycle alternate the high rows. Otherwise WG 0 always owns the tail.
    const int logical = mt == 2 ? (w == (turns ? ((pass / 3) & 1) : 0)) : w;
    if (mt == 2 && logical) { tile400<true>(p, smem, c, mt, nt, w, logical, slot, lap, pass != 0); }
    else { tile400<false>(p, smem, c, mt, nt, w, logical, slot, lap, pass != 0); }
  }
  if ((tid & 127) == 0) { asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory"); }
#endif
}
#else
;
#endif
#endif

LF_ONCE_T bool contract(int np, int ldA, size_t csA, int ldC, size_t csC, int C, float alpha,
                     const __nv_bfloat16* x, const __nv_bfloat16* y, __nv_bfloat16* p)
#if LF_BODY_T
{
  if (!applies(np, ldA, csA, ldC, csC, x, y, p)) return false;
  Params q;
  const std::array<uint64_t, 3> dims = { (uint64_t)np, (uint64_t)np, (uint64_t)C };
  const std::array<uint64_t, 2> strA = { (uint64_t)ldA * 2, (uint64_t)csA * 2 };
  const std::array<uint64_t, 2> strC = { (uint64_t)ldC * 2, (uint64_t)csC * 2 };
  const auto T = CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
  const int width = np == 400 ? BN400 : BN;
  q.ma = tc5a::map3(T, x, dims, strA, { 64, (uint32_t)BM, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  q.mb = tc5a::map3(T, y, dims, strA, { 64, (uint32_t)width, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  q.mp = tc5a::map3(T, p, dims, strC, { (uint32_t)width, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  q.MT = (np + BM - 1) / BM; q.NT = (np + width - 1) / width; q.tiles = C * q.MT * q.NT; q.kt = (np + 63) / 64;
  q.trig = 0; q.alpha = alpha;
  static const int sms = [] { int dev = 0, k = 114; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&k, cudaDevAttrMultiProcessorCount, dev)); return k; }();
#if LF_CTR400S_TAIL && LF_CTR400S && LF_CTR400S_ROT
  if (np == 400 && C > 0) {
    TailParams z{};
    z.ma = q.ma;
    z.mat = tc5a::map3(T, x, dims, strA, { 64, 144, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    z.mb = q.mb;
    z.mp = q.mp;
    z.mpt = tc5a::map3(T, p, dims, strC, { (uint32_t)BN, 80, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
    z.tiles = 6 * C;
    z.alpha = alpha;
    static LF_TLS bool readyTail = false;
    if (!readyTail) {
      smemAttrNamed(contract4sTailK, (size_t)TSMEM, "ctr4s::contract4sTailK");
      readyTail = true;
    }
    pdlLaunch(contract4sTailK, dim3((unsigned)std::min(z.tiles, sms)), dim3(384), (size_t)TSMEM, z);
    return true;
  }
#endif
  if constexpr (LF_CTR400S_ROT) {
    if (np == 400) {
      static LF_TLS bool a1 = false;
      if (!a1) { smemAttrNamed(contract4sK<1>, (size_t)SMEM400, "ctr4s::contract4sK<1>"); a1 = true; }
      pdlLaunch(contract4sK<1>, dim3((unsigned)std::min(q.tiles, sms)), dim3(384), (size_t)SMEM400, q);
    } else {
      static LF_TLS bool a2 = false;
      if (!a2) { smemAttrNamed(contract4sK<2>, (size_t)SMEM, "ctr4s::contract4sK<2>"); a2 = true; }
      pdlLaunch(contract4sK<2>, dim3((unsigned)std::min(q.tiles, sms)), dim3(384), (size_t)SMEM, q);
    }
  } else {
    static LF_TLS bool a4 = false;
    if (!a4) { smemAttrNamed(contract4sK<4>, (size_t)SMEM, "ctr4s::contract4sK<4>"); a4 = true; }
    pdlLaunch(contract4sK<4>, dim3((unsigned)std::min(q.tiles, sms)), dim3(384), (size_t)SMEM, q);
  }
  return true;
}
#else
;
#endif

#undef CTR4S_DEVI
}  // namespace ctr4s
