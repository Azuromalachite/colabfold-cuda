// ctr16pp.cuh - Hopper 16-bit triangle contraction for 193..208-row planes in ping-pong form:
//   p[c][r][s] = alpha sum_k x[c][r][k] y[c][s][k]   (x, y bf16 [C][ldA][ldA], K contiguous; p bf16 [C][ldC][ldC]; f32 accum)
// Two consumer warpgroups each own whole 64-row blocks (m64n208k16), alternating products and swizzled TMA stores so
// the epilogue stays off the tensor cores' path; K stops at 208 (three 64-wide 128B-swizzled tiles + one 16-wide 32B tile).
// Every output element is the same k16 MMA chain as tc16::contractRK minus trailing exact +0 steps, producing identical bytes.
// In-place (p == x) holds because each 64-row block is stored only after all k tiles of those rows of x have been read.
// Compile with -DLF_CTR16_PP=0 to fall back to tc16::contractRK.
#pragma once
#include "kshard.h"
#include "tc8_90.cuh"

#ifndef LF_CTR16_PP
#define LF_CTR16_PP 1
#endif

namespace ctrpp {
using namespace tc8;
#define CTRPP_DEVI __device__ __forceinline__
#if LF_TC8
CTRPP_DEVI void m208a(float (&d)[104], uint64_t da, uint64_t db) {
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
CTRPP_DEVI void m208b(float (&d)[104], uint64_t da, uint64_t db) {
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
#endif

constexpr int NB = 208;
constexpr int KF = 3;
constexpr int KT = KF + 1;
constexpr int B_T = NB * 128, B_T4 = NB * 32;
constexpr int B_ALL = KF * B_T + B_T4;         // 86,528 B
constexpr int A_T = 64 * 128;                  // one ring stage: a [64][64]
constexpr int NST = 4;                         // ring stages per consumer warpgroup
constexpr int C_T = 64 * 64 * 2, C_T4 = 64 * 16 * 2, C_ALL = 3 * C_T + C_T4;   // 26,624 B
constexpr int OFF_A = (B_ALL + 1023) & ~1023;  // 87,040
constexpr int OFF_C = OFF_A + 2 * NST * A_T;   // 152,576
constexpr int OFF_BAR = OFF_C + 2 * C_ALL;     // 205,824
constexpr int NBAR = 2 * 2 * NST + KT + 3;
constexpr int SMEM = OFF_BAR + NBAR * 8 + 1024;
static_assert(SMEM <= 232448 && (B_T % 1024) == 0 && (C_T % 1024) == 0 && (OFF_C % 1024) == 0, "ctrpp shared memory");

struct Params { CUtensorMap ma, ma4, mb, mb4, mpA, mpC; int items, R, trig, order; float alpha; };

inline bool applies(int ne, int ldA, size_t csA, int ldC, size_t csC) {
  return LF_CTR16_PP && ne > 192 && ne <= NB &&
         (ldA & 7) == 0 && (ldC & 7) == 0 && (csA & 7) == 0 && (csC & 7) == 0 &&
         ldA >= ne && ldC >= ne && hopperKernels();
}

#if LF_TC8
CTRPP_DEVI void consumer(const Params& p, uint8_t* smem, int w, int wiw, int g, int q, bool lead) {
  const uint32_t sB = su(smem), sA = su(smem + OFF_A) + (uint32_t)(w * NST * A_T);
  uint8_t* myC = smem + OFF_C + w * C_ALL;
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + OFF_BAR);
  uint64_t* aFull = bars + w * 2 * NST;
  uint64_t* aEmpty = aFull + NST;
  uint64_t* bFull = bars + 4 * NST;
  uint64_t* bFree = bFull + KT;
  const int bid = (int)blockIdx.x, gridN = (int)gridDim.x;
  const int nItems = (p.items - bid + gridN - 1) / gridN;
  const float al = p.alpha;
  int slot = 0, lap = 0;
  uint64_t* turn = bFree + 1;
  int j = 0;
  bool stored = false;
  for (int it = 0; it < nItems; ++it) {
    const int c = bid + it * gridN;
    bool first = true;
    for (int rb = w; rb < p.R; rb += 2) {
      float d[NB / 2];
      if (p.order) { if (w == 1) barWait(turn + 1, (uint32_t)(j & 1)); else if (j > 0) barWait(turn, (uint32_t)((j - 1) & 1)); }
#pragma unroll
      for (int kt = 0; kt < KT; ++kt) {
        if (first) barWait(bFull + kt, (uint32_t)(it & 1));
        barWait(aFull + slot, (uint32_t)(lap & 1));
        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
        const uint32_t a0 = sA + (uint32_t)(slot * A_T);
        if (kt < KF) {
          const uint32_t b0 = sB + (uint32_t)(kt * B_T);
#pragma unroll
          for (int ks = 0; ks < 4; ++ks) {
            const uint64_t da = desc128(a0 + ks * 32), db = desc128(b0 + ks * 32);
            if (kt == 0 && ks == 0) { m208a(d, da, db); } else { m208b(d, da, db); }
          }
        } else {
          const uint64_t da = desc32(a0), db = desc32(sB + (uint32_t)(KF * B_T));
          m208b(d, da, db);
        }
        asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
        if (kt >= 1) {
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          if (lead) barArrive(aEmpty + (slot == 0 ? NST - 1 : slot - 1));
        }
        slot = (slot + 1 == NST) ? 0 : slot + 1; lap += (slot == 0);
      }
      asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
      if (lead) barArrive(aEmpty + (slot == 0 ? NST - 1 : slot - 1));
      if (p.order && lead) barArrive(turn + (1 - w));
      ++j;
      first = false;
      const bool lastOfItem = rb + 2 >= p.R;
      if (lastOfItem && lead) barArrive(bFree);
      if (p.trig == 2 && lastOfItem && it + 1 == nItems) { PDL_TRIGGER(); }
#pragma unroll
      for (int i = 0; i < NB / 2; ++i) { asm volatile("" : "+f"(d[i]) :: "memory"); }
      if (stored && lead) { asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); }
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + w) : "memory");
      {
        const int L = 4 * g + q, mi = L & 7, mj = L >> 4;
        const uint32_t row = (uint32_t)(16 * wiw + 8 * ((L >> 3) & 1) + mi);
        const uint32_t cBase = su(myC);
#pragma unroll
        for (int cg = 0; cg < NB / 8; cg += 2) {
          const int jj = cg + mj;
          uint32_t addr;
          if (cg < 24) addr = cBase + (uint32_t)((jj >> 3) * C_T) + row * 128u + (uint32_t)(((jj & 7) ^ mi) << 4);
          else addr = cBase + (uint32_t)(3 * C_T) + row * 32u + (uint32_t)(((jj & 1) ^ (mi >> 2)) << 4);
          float v[8];
#pragma unroll
          for (int e = 0; e < 8; ++e) v[e] = (al == 1.f) ? d[4 * cg + e] : al * d[4 * cg + e];
          const uint32_t r0 = packB(v[0], v[1]), r1 = packB(v[2], v[3]), r2 = packB(v[4], v[5]), r3 = packB(v[6], v[7]);
          asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                       :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
        }
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + w) : "memory");
      if (lead) {
#pragma unroll
        for (int bx = 0; bx < 3; ++bx)
          asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                       :: "l"(&p.mpA), "r"(su(myC) + (uint32_t)(bx * C_T)), "r"(64 * bx), "r"(rb * 64), "r"(c) : "memory");
        asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                     :: "l"(&p.mpC), "r"(su(myC) + (uint32_t)(3 * C_T)), "r"(192), "r"(rb * 64), "r"(c) : "memory");
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }
      stored = true;
    }
  }
  if (lead) { asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory"); }
}
#endif

__global__ void __launch_bounds__(384, 1) contractPPK(const __grid_constant__ Params p)
#if LF_OWN(0)
{
#if LF_TC8
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + OFF_BAR);
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  if (tid == 0) {
    pfTmaps(&p.ma, &p.ma4, &p.mb, &p.mb4, &p.mpA, &p.mpC);
    for (int i = 0; i < 4 * NST; ++i) barInit(bars + i, 1);
    for (int i = 0; i < KT; ++i) barInit(bars + 4 * NST + i, 1);
    barInit(bars + 4 * NST + KT, 2);
    barInit(bars + 4 * NST + KT + 1, 1); barInit(bars + 4 * NST + KT + 2, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  PDL_WAIT();
  if (p.trig == 1) { PDL_TRIGGER(); }
  if (wg == 2) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (tid == 256) {
      uint64_t* bFull = bars + 4 * NST;
      uint64_t* bFree = bFull + KT;
      const uint32_t sB = su(smem), sA0 = su(smem + OFF_A);
      const int bid = (int)blockIdx.x, gridN = (int)gridDim.x;
      const int nItems = (p.items - bid + gridN - 1) / gridN;
      int slot[2] = { 0, 0 }, lap[2] = { 0, 0 }, cnt[2] = { 0, 0 };
      for (int it = 0; it < nItems; ++it) {
        const int c = bid + it * gridN;
        if (it > 0) barWait(bFree, (uint32_t)((it - 1) & 1));
        for (int pr = 0; 2 * pr < p.R; ++pr) {
          for (int kt = 0; kt < KT; ++kt) {
            if (pr == 0) {
              barExpect(bFull + kt, (uint32_t)(kt < KF ? B_T : B_T4));
              if (kt < KF) tma3(sB + (uint32_t)(kt * B_T), &p.mb, bFull + kt, kt * 64, 0, c);
              else tma3(sB + (uint32_t)(KF * B_T), &p.mb4, bFull + kt, KF * 64, 0, c);
            }
            for (int w = 0; w < 2; ++w) {
              const int rb = 2 * pr + w;
              if (rb >= p.R) continue;
              uint64_t* aFull = bars + w * 2 * NST;
              uint64_t* aEmpty = aFull + NST;
              if (cnt[w] >= NST) barWait(aEmpty + slot[w], (uint32_t)((lap[w] - 1) & 1));
              const uint32_t dst = sA0 + (uint32_t)((w * NST + slot[w]) * A_T);
              barExpect(aFull + slot[w], (uint32_t)(kt < KF ? A_T : 64 * 32));
              if (kt < KF) tma3(dst, &p.ma, aFull + slot[w], kt * 64, rb * 64, c);
              else tma3(dst, &p.ma4, aFull + slot[w], KF * 64, rb * 64, c);
              ++cnt[w];
              slot[w] = (slot[w] + 1 == NST) ? 0 : slot[w] + 1; lap[w] += (slot[w] == 0);
            }
          }
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
  const bool lead = (wiw == 0 && lane == 0);
  consumer(p, smem, wg, wiw, lane >> 2, lane & 3, lead);
#endif
}
#else
;
#endif

LF_ONCE_T bool contract(int ne, int ldA, size_t csA, int ldC, size_t csC, int C, float alpha,
                     const __nv_bfloat16* x, const __nv_bfloat16* y, __nv_bfloat16* p)
#if LF_BODY_T
{
  if (!applies(ne, ldA, csA, ldC, csC)) return false;
  Params q;
  const std::array<uint64_t, 3> dims = { (uint64_t)ne, (uint64_t)ne, (uint64_t)C };
  const std::array<uint64_t, 2> strA = { (uint64_t)ldA * 2, (uint64_t)csA * 2 };
  const std::array<uint64_t, 2> strC = { (uint64_t)ldC * 2, (uint64_t)csC * 2 };
  const auto T = CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
  q.ma  = tc5a::map3(T, x, dims, strA, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  q.ma4 = tc5a::map3(T, x, dims, strA, { 16, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
  q.mb  = tc5a::map3(T, y, dims, strA, { 64, (uint32_t)NB, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  q.mb4 = tc5a::map3(T, y, dims, strA, { 16, (uint32_t)NB, 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
  q.mpA = tc5a::map3(T, p, dims, strC, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  q.mpC = tc5a::map3(T, p, dims, strC, { 16, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
  static const int trig16 = pdlTrigMode("AF3_TC16_TRIG");
  q.items = C; q.R = (ne + 63) / 64; q.trig = trig16; q.order = 0; q.alpha = alpha;
  static const int sms = [] { int dev = 0, n = 114; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev)); return n; }();
  static LF_TLS bool attr = false;
  if (!attr) { smemAttrNamed(contractPPK, (size_t)SMEM, "ctrpp::contractPPK"); attr = true; }
  pdlLaunch(contractPPK, dim3((unsigned)std::min(C, sms)), dim3(384), (size_t)SMEM, q);
  return true;
}
#else
;
#endif

#undef CTRPP_DEVI
}  // namespace ctrpp
