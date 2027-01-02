// tokw8.cuh - the denoiser's token attention at 577 to 1,408 tokens with every operand in bytes: Q, K and V^T in e4m3, the pair bias in a
// u8 code of its own (a row's largest less each entry, four bits of mantissa: encodeBias8K), the weights in e5m2 or e4m3, the output in e4m3,
// FP16 sums. WARP's tok90_{7wg600,5s3q,6wg2q}_pv8tK (opus-55-opt-h100, 9c4de55c) with its launch rules; its unit is tokw8_tu.cu.
// Hopper, 128 SMs or more, --fp8 --approx: LF_TOKW8, diffusion.cuh. Five samples, sixteen heads of 48.
#pragma once
#include "kshard.h"
// Precision control. Leave P on the original byte grid and widen it for f16 PV.
// Define across the diffusion, projection and attention translation units.
#ifndef LF_TOKW8_V16
#define LF_TOKW8_V16 0
#endif
#ifndef LF_TOK_BIAS_HOIST
#define LF_TOK_BIAS_HOIST 1
#endif
#ifndef LF_TOKW8_PAIR_EARLY
#define LF_TOKW8_PAIR_EARLY 0
#endif
// Match WARP C334's row-shifted E4M3 bias. This also changes the producer in diffusion.cuh.
#ifndef LF_TOKW8_B4
#define LF_TOKW8_B4 0
#endif
#ifndef LF_HOPPER_NO_SERIAL_WAITS
#define LF_HOPPER_NO_SERIAL_WAITS 1
#endif
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
namespace tokw8 {
struct Job {
  const half* qkvg;            // [5][n][4 x 768] f16: the gate's columns alone are read
  const uint8_t* qk8;          // [5][n][2048] e4m3 Q and K, the query bias and the logits' scale in them
  const uint8_t* vt8;          // [5 x 16][n / 64][3072] e4m3 V^T, or [5][n][768] half for LF_TOKW8_V16
  const uint8_t* bias8; int stride8;
  uint8_t* out; int n; float e8, vtScale; bool biasPre; unsigned* pvOvf;
  const uint8_t* g8 = nullptr;  // [5][n][768] round(255 sigmoid(gate)); null: the gate is read from qkvg
};
// (tokens: the query tiles each of the three kernels has a plan for)
inline bool takesTokens(int n, int sms) {
  if (n < 577 || n > 1408 || sms < 128) return false;
  return (n + 63) / 64 != 19 || sms >= 132;
}
#if (defined(LF_AF3_MAIN_TU) || defined(LF_TOKW8_TU)) && !defined(LF_BUILD_NO_H90_ATTN)
void launch(const Job& j, int sms, cudaStream_t stream, bool usePdl);
#else
inline void launch(const Job&, int, cudaStream_t, bool) { fprintf(stderr, "tokw8: not in this program\n"); exit(1); }
#endif
}  // namespace tokw8

#ifdef LF_TOKW8_TU
namespace tokw8 {
using namespace fl90;
constexpr int D = 48, PL = BK * 16 * 2, PL32 = BK * 32 * 2, KV_B = 3 * PL;
struct Params {
  CUtensorMap mq32;          // Q / K e4m3 [5][n][2048]: box {64, 64, 1}, 64B swizzle
  CUtensorMap mq;            // (unused where Q and K are bytes)
  CUtensorMap mb;            // the bias code [16][n][stride8]: box {64, 64, 1}, 64B swizzle
  CUtensorMap mg;            // the gate's f16 columns, box {48, 64, 1}
  CUtensorMap mvt;           // [5 x 16][n / 64 x 24][128 B] V^T
  half* out; const float* qBias;
  size_t outRowStride, outPosStride;
  unsigned* pvOvf;
  int n, heads, rows, items; float scale, e8, vtScale, pv8Shift;
  int g8;
  bool biasPre, halfEpi;
};
using VtParams = Params;
#if LF_FL90
FL90_DEVI void wgWait1() { asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); }
FL90_DEVI void tma4(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2, int c3) {
  asm volatile("cp.async.bulk.tensor.4d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5, %6}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2), "r"(c3) : "memory");
}
template <bool APPROX>
FL90_DEVI void tokCheckApproxOvf(__half2 peaks, float l0, float l1, int i0, int i1, int n, unsigned* ovf) {
  const uint32_t pc = fl90::expCarry2Kern(asU32(peaks));
  const bool bad0 = (i0 < n) && ((pc & 0x00008000u) || !isfinite(l0) || !(l0 > 0.f));
  const bool bad1 = (i1 < n) && ((pc & 0x80000000u) || !isfinite(l1) || !(l1 > 0.f));
  if ((bad0 || bad1) && ovf) atomicExch(ovf, 1u);
}
// A finite positive sum can give an infinite half reciprocal. Check the
// actual broadcast scale, since multiple keys at the same peak can be safe.
FL90_DEVI void tokCheckHalfInv(__half2 a, __half2 b, int i0, int i1, int n, unsigned* ovf) {
  const bool bad0 = i0 < n && (asU32(a) & 0x7c00u) == 0x7c00u;
  const bool bad1 = i1 < n && (asU32(b) & 0x7c00u) == 0x7c00u;
  if ((bad0 || bad1) && ovf) atomicExch(ovf, 1u);
}
FL90_DEVI uint16_t pack_e4m3x2(float a, float b) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(b), "f"(a));
  return r;
}
FL90_DEVI __half2 tokSigH2(__half2 g) {
  const __half2 hHalf = __float2half2_rn(0.5f);
  uint32_t t;
  asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t) : "r"(asU32(__hmul2(g, hHalf))));
  return __hfma2(asH2(t), hHalf, hHalf);
}
FL90_DEVI __half2 tokDecG8H2(uint16_t u) {
  uint32_t h;
  asm("prmt.b32 %0, %1, 0x00640064, 0x6140;\n" : "=r"(h) : "r"((uint32_t)u));
  return __hfma2(asH2(h), __float2half2_rn(1.f / 255.f), __float2half2_rn(-1024.f / 255.f));
}
FL90_DEVI uint16_t tokPackE8H2(__half2 y) {
  uint16_t e;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e) : "r"(asU32(y)));
  return e;
}
FL90_DEVI uint32_t tokUnpackE8H2(uint16_t e) {
  uint32_t h;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h) : "h"(e));
  return h;
}
FL90_DEVI void tokDecB8Pair(uint32_t r, uint32_t& lo, uint32_t& hi) {
#if LF_TOKW8_B4
  asm("{\n.reg .b16 a, b;\nmov.b32 {a, b}, %2;\ncvt.rn.f16x2.e4m3x2 %0, a;\ncvt.rn.f16x2.e4m3x2 %1, b;\n}\n"
      : "=r"(lo), "=r"(hi) : "r"(r));
#else
  auto unpack = [&](uint32_t sel) __attribute__((always_inline)) -> uint32_t {
    uint32_t v;
    asm("prmt.b32 %0, %1, 0, %2;\n" : "=r"(v) : "r"(r), "r"(sel));
    return v * 64u + 0x94009400u;
  };
  lo = unpack(0x4140u);
  hi = unpack(0x4342u);
#endif
}
template <int KEYS>
FL90_DEVI void tokLoadBiasB8(uint32_t bS, int brow, int bkb, uint32_t (&S)[KEYS / 4]) {
  static_assert(KEYS == 16 || KEYS == 32 || KEYS == 48 || KEYS == 64, "tokLoadBiasB8 KEYS");
  {
    uint32_t r0, r1, r2, r3;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(bS + brow * 64 + ((bkb ^ ((brow >> 1) & 3)) << 4)));
    tokDecB8Pair(r0, S[0], S[2]);
    tokDecB8Pair(r1, S[1], S[3]);
    if constexpr (KEYS >= 32) {
      tokDecB8Pair(r2, S[4], S[6]);
      tokDecB8Pair(r3, S[5], S[7]);
    }
  }
  if constexpr (KEYS > 32) {
    uint32_t r0, r1, r2, r3;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(bS + brow * 64 + (((2 + bkb) ^ ((brow >> 1) & 3)) << 4)));
    tokDecB8Pair(r0, S[8], S[10]);
    tokDecB8Pair(r1, S[9], S[11]);
    if constexpr (KEYS == 64) {
      tokDecB8Pair(r2, S[12], S[14]);
      tokDecB8Pair(r3, S[13], S[15]);
    }
  }
}
#endif
// 7-WG Producerless 72-Reg SS-WGMMA Token Attention for N in [577, 640] (QT=10, ChatGPT #182a, AF3_TOK_7WG_600):
// 7 WGs x 72 regs = 504 <= 512 (no setmaxnreg, no dedicated producer WG). Distributed TMA across WGs with 2-stage
// lookahead (NST=3, 56 KiB/stage, 211 KiB SMEM). Non-persistent 128-CTA launch = 1 WAVE on >=128 SMs vs C99's 208 CTAs (2 waves).
struct WgRole7 { uint8_t active, row, qt, bIdx, sIdx, tmaKind, tmaSlot, tmaCoord; };
#if LF_FL90
FL90_DEVI void decodeRole600(int loc, int wg, WgRole7& rl, int& nBias) {
  if (loc == 0) {
    nBias = 4;
    const uint8_t r = (uint8_t)(wg >= 4), q = (uint8_t)(wg < 4 ? wg : wg - 4);
    const uint8_t tk = (uint8_t)(wg < 4 ? 1 : (wg < 6 ? 2 : 0));
    const uint8_t ts = (uint8_t)(tk ? (wg < 4 ? wg : wg - 4) : 0);
    rl = {1, r, q, q, r, tk, ts, ts};
  } else if (loc == 1) {
    nBias = 4;
    const uint8_t r = (uint8_t)(wg >= 3), q = (uint8_t)(wg < 3 ? wg + 4 : wg);
    const uint8_t tk = (uint8_t)(wg < 4 ? 1 : (wg < 6 ? 2 : 0));
    const uint8_t ts = (uint8_t)(tk ? (wg < 4 ? wg : wg - 4) : 0);
    const uint8_t tc = (uint8_t)(tk == 1 ? wg + 3 : (tk == 2 ? wg - 4 : 0));
    rl = {1, r, q, (uint8_t)(q - 3), r, tk, ts, tc};
  } else if (loc == 2) {
    nBias = 3;
    if (wg == 6) { rl = {0,0,0,0,0, 0,0,0}; return; }
    const uint8_t r = (uint8_t)(wg >= 3), b = (uint8_t)(wg < 3 ? wg : wg - 3);
    const uint8_t tk = (uint8_t)(wg < 3 ? 1 : (wg < 5 ? 2 : 0));
    const uint8_t ts = (uint8_t)(tk ? b : 0);
    const uint8_t tc = (uint8_t)(tk == 1 ? 7 + wg : (tk == 2 ? wg - 3 : 0));
    rl = {1, r, (uint8_t)(7 + b), b, r, tk, ts, tc};
  } else {
    nBias = 2;
    if (wg == 6) { rl = {0,0,0,0,0, 0,0,0}; return; }
    const uint8_t p2 = (uint8_t)((loc - 3) * 2), s = (uint8_t)(wg >> 1), b = (uint8_t)(wg & 1);
    const uint8_t tk = (uint8_t)(wg < 2 ? 1 : (wg < 5 ? 2 : 0));
    const uint8_t ts = (uint8_t)(tk == 1 ? wg : (tk == 2 ? wg - 2 : 0));
    const uint8_t tc = (uint8_t)(tk == 1 ? p2 + wg : (tk == 2 ? wg : 0));
    rl = {1, (uint8_t)(2 + s), (uint8_t)(p2 + b), b, s, tk, ts, tc};
  }
}
#endif
static constexpr int VT_RAW = 48 * 64;             // 3,072 B per (sample, head, 64-key tile)
static constexpr int VT_SLAB = 512 + VT_RAW;       // 3,584 B: 512 B permanent e4m3 ONES (0x20=0.125) + 3,072 B V^T
#if LF_FL90
FL90_DEVI void fenceR14(uint32_t (&d)[14]) {
  asm volatile("" : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),
                    "+r"(d[7]),"+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]));
}
#if LF_TOKW8_V16
// SW128 stores [V, 1/8] instead of [1/8, V^T]. Keep the accumulator's row sum at d[0:2].
FL90_DEVI void mmaO56_V16(uint32_t (&d)[14], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f16.f16.f16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13}, {%14,%15,%16,%17}, %18, 1, 1, 1, 1;\n"
               : "+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),"+r"(d[8]),
                 "+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[0]),"+r"(d[1])
               : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(b));
}
#endif
FL90_DEVI void mmaO56_E8(uint32_t (&d)[14], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n56k32.f16.e4m3.e4m3 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13}, {%14,%15,%16,%17}, %18, 1, 1, 1;\n"
               : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),
                 "+r"(d[7]),"+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13])
               : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(b));
}
FL90_DEVI void mmaO56_E5E4(uint32_t (&d)[14], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n56k32.f16.e5m2.e4m3 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13}, {%14,%15,%16,%17}, %18, 1, 1, 1;\n"
               : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),
                 "+r"(d[7]),"+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13])
               : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(b));
}
FL90_DEVI uint32_t ex2_e4m3_pack4(uint32_t sLo, uint32_t sHi, uint32_t b) {
  uint32_t r0, r1, out;
  asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r0) : "r"(sLo), "r"(0x00080008u), "r"(b));
  asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r1) : "r"(sHi), "r"(0x00080008u), "r"(b));
  asm("prmt.b32 %0, %1, %2, 0x6420;" : "=r"(out) : "r"(r0), "r"(r1));
  return out;
}
FL90_DEVI uint32_t ex2_e5m2_pack4(uint32_t sLo, uint32_t sHi, uint32_t b) {
  uint32_t r0, r1, out;
  asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r0) : "r"(sLo), "r"(0x00040004u), "r"(b));
  asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r1) : "r"(sHi), "r"(0x00040004u), "r"(b));
  asm("prmt.b32 %0, %1, %2, 0x6420;" : "=r"(out) : "r"(r0), "r"(r1));
  return out;
}
#endif

// ---- Gemini PV8T L=600 (7wg600, QT==10, 128 CTAs) & L=400 (R3, NTILES=7, 240 CTAs = 2 CTAs/SM) ----
struct Lay7WgVT {
  static constexpr int NST = 3;
  static constexpr int FRONT = 4 * BIAS_B + 2 * KV_B;            // 45,056 B (covers both 4B+2K=45,056 & 2B+3K=34,816 across decodeRole600!)
  static constexpr int STAGE = 56320;                            // ceil1024(45,056 + 3*3,584 = 55,808) = 55 * 1024, 1024-aligned!
  static_assert((STAGE & 1023) == 0 && FRONT + 3 * VT_SLAB <= STAGE, "Lay7WgVT STAGE 1024-aligned & fits 3 VT slabs");
  static constexpr int QONLY = 7 * KV_B;                         // 43,008 B (42 * 1024)
  static constexpr int QGS = NST * STAGE;                        // 168,960 B
  static constexpr int BARS = QGS + QONLY;                       // 211,968 B
  static constexpr int BYTES = BARS + (2 * NST + 1) * 8 + 1024;  // 213,048 B <= 232,448 B
  static constexpr int THREADS = 7 * 128;                        // 896 thr (REG:72 STACK:0)
};
static_assert(Lay7WgVT::BYTES <= 232448, "Lay7WgVT smem");

// WARP #1226. Keep the four-mantissa-bit bias encoding used by faster.
#ifndef LF_TOKW8_NEXT7
#define LF_TOKW8_NEXT7 0
#endif
template <bool E8, int LAST_W, bool QK8 = false, bool PV8_E5 = false>
__global__ void __launch_bounds__(Lay7WgVT::THREADS, 1) tok90_7wg600_pv8tK(const __grid_constant__ VtParams p)
#if LF_OWN_DIFF_TC
{
#if LF_FL90
  using L = Lay7WgVT;
  constexpr int NST = L::NST;
  constexpr int Q_B = QK8 ? 4096 : KV_B;
  constexpr bool B8 = (LAST_W >= 100); constexpr int LW = LAST_W % 100; constexpr int B_STR = B8 ? 4096 : BIAS_B;
  static_assert(LW == 16 || LW == 32 || LW == 48 || LW == 64, "tok90_7wg600_pv8tK LAST_W");
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* empty = full + NST;
  uint64_t* qFull = empty + NST;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), lane = tid & 31, warp = (tid >> 5) & 3;
  const int g = lane >> 2, tig = lane & 3, n = p.n;
  const bool is11 = (n > 640);
  const int tiles = is11 ? 11 : 10, Wd = p.heads * D;
  const int item = (int)blockIdx.x;
  const int h = item >> 3, loc = item & 7;
  WgRole7 rl; int nBias;
  if (is11) {
    const uint8_t sb = (loc >= 4) ? 2u : 0u;
    const uint8_t qb = (uint8_t)((0x96308520u >> (loc * 4)) & 0xfu);
    const uint16_t m = (loc == 0) ? ((7u)|(7u<<3)|(1u<<6)) :
                       (loc == 1) ? ((2u)|(7u<<3)|(7u<<6)) :
                       (loc == 2) ? ((3u)|(7u<<3)|(3u<<6)) :
                       (loc == 3) ? ((7u)|(3u<<3)|(3u<<6)) :
                       (loc <= 5) ? ((6u)|(6u<<3)|(7u<<6)) :
                       (loc == 6) ? ((6u)|(7u<<3)|(6u<<6)) : ((7u)|(7u<<3));
    nBias = (loc == 7) ? 2 : 3;
    if (loc == 7 && wg == 6) {
      rl = {0,0,0,0,0, 0,0,0};
    } else {
      int cnt = 0, bFound = 0, sFound = 0;
#pragma unroll
      for (int bb = 0; bb < 3; ++bb) {
        const int bm = (m >> (3 * bb)) & 7;
#pragma unroll
        for (int ss = 0; ss < 3; ++ss) {
          if (bm & (1 << ss)) {
            if (cnt == wg) { bFound = bb; sFound = ss; }
            ++cnt;
          }
        }
      }
      const uint8_t tk = (uint8_t)(wg < nBias ? 1 : (wg < nBias + 3 ? 2 : 0));
      const uint8_t ts = (uint8_t)(tk == 1 ? wg : (tk == 2 ? wg - nBias : 0));
      const uint8_t tc = (uint8_t)(tk == 1 ? (qb + wg) : (tk == 2 ? (sb + wg - nBias) : 0));
      rl = {1, (uint8_t)(sb + sFound), (uint8_t)(qb + bFound), (uint8_t)bFound, (uint8_t)sFound, tk, ts, tc};
    }
  } else {
    decodeRole600(loc, wg, rl, nBias);
  }
  const uint32_t kvBaseOff = (uint32_t)(nBias * BIAS_B);
  const bool wgLead = ((tid & 127) == 0);
  const int actWgs = is11 ? (loc < 7 ? 7 : 6) : ((loc < 2) ? 7 : 6);

  if (tid < NST * 3 * 32) {
    const int st = tid / 96, rem = tid - st * 96, smp = rem >> 5, off = rem & 31;
    reinterpret_cast<uint4*>(smem + st * L::STAGE + L::FRONT + smp * VT_SLAB)[off] =
        make_uint4(0x20202020u, 0x20202020u, 0x20202020u, 0x20202020u);
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  // When QK8 && E8, Q uses [0, 4096) and epilogue Ys (half* + warp*16*D) skips [3840, 4608), leaving [4096, 4608)
  // free for per-WG Q barriers (qFullW[0..6], 56 B). All tmaKind==1 WGs preload stages 0 & 1 bias before PDL_WAIT().
  constexpr bool SPLIT_Q = QK8 && E8;
  constexpr int PRE_BVT = 2;
  uint64_t* qFullW = reinterpret_cast<uint64_t*>(smem + L::QGS + 6 * KV_B + 4096);
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n prefetch.tensormap [%2];\n prefetch.tensormap [%3];\n"
                 :: "l"(&p.mb), "l"(&p.mq32), "l"(&p.mvt), "l"(&p.mg));
    for (int s = 0; s < NST; ++s) { barInit(full + s, actWgs); barInit(empty + s, 4 * actWgs); }
    if constexpr (SPLIT_Q) {
      for (int w = 0; w < 7; ++w) barInit(qFullW + w, 1);
    } else {
      barInit(qFull, actWgs);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  const bool bPre = p.biasPre;
  if (bPre && rl.active && wgLead) {
    if (rl.tmaKind == 1) {
#pragma unroll
      for (int s = 0; s < PRE_BVT; ++s) {
        const uint32_t st = su(smem) + (uint32_t)s * (uint32_t)L::STAGE;
        barExpect(full + s, B_STR);
        tma3(st + rl.tmaSlot * B_STR, &p.mb, full + s, s * BK, rl.tmaCoord * BQ, h);
      }
    } else if (rl.tmaKind == 0) {
#pragma unroll
      for (int s = 0; s < PRE_BVT; ++s) barArrive(full + s);
    }
  }
  PDL_WAIT(); PDL_TRIGGER();
  if (!rl.active) return;

  auto issueStage = [&](int s, int t) __attribute__((always_inline)) {
    if (!wgLead) return;
    const bool preDone = bPre && (t < PRE_BVT);
    const uint32_t st = su(smem) + (uint32_t)s * (uint32_t)L::STAGE;
    if (rl.tmaKind == 1) {
      if (preDone) return;
      barExpect(full + s, B_STR);
      tma3(st + rl.tmaSlot * B_STR, &p.mb, full + s, t * BK, rl.tmaCoord * BQ, h);
    } else if (rl.tmaKind == 2) {
      barExpect(full + s, Q_B + VT_RAW);
      const uint32_t kDst = st + kvBaseOff + rl.tmaSlot * KV_B;
      if constexpr (QK8) {
        tma3(kDst, &p.mq32, full + s, 1024 + h * 64, t * BK, rl.tmaCoord);
      } else {
        tma3(kDst,        &p.mq32, full + s, Wd + h * D,      t * BK, rl.tmaCoord);
        tma3(kDst + PL32, &p.mq,   full + s, Wd + h * D + 32, t * BK, rl.tmaCoord);
      }
      tma3(st + L::FRONT + rl.tmaSlot * VT_SLAB + 512, &p.mvt, full + s, 0, t * 24, rl.tmaCoord * p.heads + h);
    } else {
      if (preDone) return;
      barArrive(full + s);
    }
  };
  if (wgLead) {
    const uint32_t qDst = su(smem) + L::QGS + wg * KV_B;
    uint64_t* qbBar = SPLIT_Q ? (qFullW + wg) : qFull;
    barExpect(qbBar, Q_B);
    if constexpr (QK8) {
      tma3(qDst, &p.mq32, qbBar, h * 64, rl.qt * BQ, rl.row);
    } else {
      tma3(qDst,        &p.mq32, qbBar, h * D,      rl.qt * BQ, rl.row);
      tma3(qDst + PL32, &p.mq,   qbBar, h * D + 32, rl.qt * BQ, rl.row);
    }
  }
  issueStage(0, 0);
  issueStage(1, 1);
  barWait(SPLIT_Q ? (qFullW + wg) : qFull, 0);

  const float qs = p.scale * LOG2E;
  const int ql = warp * 16 + g;
  half* qp32 = reinterpret_cast<half*>(smem + L::QGS + wg * KV_B);
  if constexpr (!QK8) {
    const float* qb = p.qBias ? (p.qBias + h * D) : nullptr;
    half* qp16 = reinterpret_cast<half*>(smem + L::QGS + wg * KV_B + PL32);
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
      const int r = ql + rr * 8, col = (tig ^ ((r >> 1) & 3)) * 8;
      uint4 v = *reinterpret_cast<const uint4*>(qp32 + r * 32 + tig * 8);
      uint32_t* u4 = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 f = __half22float2(asH2(u4[j]));
        if (qb) { float2 qbv = __ldg(reinterpret_cast<const float2*>(qb + col + 2 * j)); f.x += qbv.x; f.y += qbv.y; }
        u4[j] = pack2(f.x * qs, f.y * qs);
      }
      *reinterpret_cast<uint4*>(qp32 + r * 32 + tig * 8) = v;
    }
    {
      const int r = warp * 16 + (lane >> 1), ch = lane & 1, col = 32 + (ch ^ ((r >> 2) & 1)) * 8;
      uint4 v = *reinterpret_cast<const uint4*>(qp16 + r * 16 + ch * 8);
      uint32_t* u4 = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 f = __half22float2(asH2(u4[j]));
        if (qb) { float2 qbv = __ldg(reinterpret_cast<const float2*>(qb + col + 2 * j)); f.x += qbv.x; f.y += qbv.y; }
        u4[j] = pack2(f.x * qs, f.y * qs);
      }
      *reinterpret_cast<uint4*>(qp16 + r * 16 + ch * 8) = v;
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
  }

  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  constexpr uint64_t D64_HI = ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
  constexpr uint64_t D32_HI = ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62);
  constexpr uint64_t DVT_HI = (8ull << 16) | (32ull << 32);
  constexpr uint32_t STAGE_B = (uint32_t)L::STAGE, STAGE_D = STAGE_B >> 4;
  const uint32_t qBaseU = __shfl_sync(~0u, su(smem) + L::QGS + wg * KV_B, 0);
  const uint64_t dq0 = desc64(qBaseU), dq1 = desc64(qBaseU) + 2ull, dq2 = desc32(qBaseU + PL32);
  const uint32_t bOffStage = (uint32_t)rl.bIdx * B_STR;
#if LF_TOK_BIAS_HOIST
  uint32_t bA0 = 0u, bA1 = 0u;
  if constexpr (B8) {
    bA0 = su(smem) + bOffStage + (uint32_t)(brow * 64 + ((bkb ^ ((brow >> 1) & 3)) << 4));
    bA1 = su(smem) + bOffStage + (uint32_t)(brow * 64 + (((2 + bkb) ^ ((brow >> 1) & 3)) << 4));
    asm volatile("" : "+r"(bA0), "+r"(bA1));
  }
#endif
  const uint32_t k0Base = __shfl_sync(~0u, su(smem) + kvBaseOff + (uint32_t)rl.sIdx * KV_B, 0);
  const uint32_t kd64_0 = (uint32_t)desc64(k0Base), kd32_0 = (uint32_t)desc32(k0Base + PL32);
  const uint32_t vd0 = __shfl_sync(~0u, ((su(smem) + L::FRONT + (uint32_t)rl.sIdx * VT_SLAB) >> 4) & 0x3fffu, 0);

  uint32_t acc[14];
#pragma unroll
  for (int i = 0; i < 14; ++i) acc[i] = 0u;
  __half2 peaks = __float2half2_rn(-INFINITY), threshold{};
  uint32_t bFold = 0u;
  int cs = 0; uint32_t cph = 0, cStOff = 0, cSD = 0;

  // Only the first four words move above the PV wait. The second LDSM stays in the consumer.
  constexpr bool AHEAD = B8 && LF_TOKW8_NEXT7;
  uint32_t raw[4];
  auto loadRaw = [&](int s, uint32_t ph, uint32_t off) __attribute__((always_inline)) {
    barWait(full + s, ph);
#if LF_TOK_BIAS_HOIST
    ldsm4x(raw, bA0 + off);
#else
    ldsm4x(raw, su(smem) + bOffStage + off + brow * 64 + ((bkb ^ ((brow >> 1) & 3)) << 4));
#endif
  };
  auto doStep = [&](int t, auto keysTag, auto firstTag, auto lastTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value;
    constexpr int FIRST_M = decltype(firstTag)::value;
    constexpr int LAST_M = decltype(lastTag)::value;
    uint32_t S[keys / 4];
    if constexpr (!AHEAD) barWait(full + cs, cph);
    const uint32_t bS = su(smem) + cStOff + bOffStage;
    if constexpr (B8) {
      auto load16 = [&](int nb0) __attribute__((always_inline)) {
        uint32_t r4[4];
        if (AHEAD && nb0 == 0) {
#pragma unroll
          for (int i = 0; i < 4; ++i) r4[i] = raw[i];
        } else {
#if LF_TOK_BIAS_HOIST
          ldsm4x(r4, (nb0 == 0 ? bA0 : bA1) + cStOff);
#else
          ldsm4x(r4, bS + brow * 64 + ((((nb0 >> 1) + bkb) ^ ((brow >> 1) & 3)) << 4));
#endif
        }
        tokDecB8Pair(r4[0], S[2 * nb0 + 0], S[2 * nb0 + 2]);
        tokDecB8Pair(r4[1], S[2 * nb0 + 1], S[2 * nb0 + 3]);
        if (nb0 + 2 < keys / 8) {
          tokDecB8Pair(r4[2], S[2 * nb0 + 4], S[2 * nb0 + 6]);
          tokDecB8Pair(r4[3], S[2 * nb0 + 5], S[2 * nb0 + 7]);
        }
      };
      load16(0);
      if constexpr (keys > 32) load16(4);
    } else {
#pragma unroll
      for (int nb = 0; nb < keys / 8; nb += 2) {
        uint32_t r4[4];
        ldsm4x(r4, bS + brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4));
        S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
      }
    }
    if constexpr (LAST_M == 1) {
      constexpr int firstMask = keys / 8 - 2;
#pragma unroll
      for (int nb = firstMask; nb < keys / 8; ++nb) {
        const int jg = t * BK + nb * 8 + tig * 2;
        if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
        if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
      }
    }
    fenceR(S); wgFence();
    const uint32_t k64Lo = kd64_0 + cSD;
    const uint64_t dk0 = D64_HI | (uint64_t)k64Lo, dk1 = D64_HI | (uint64_t)(k64Lo + 2u);
    if constexpr (QK8) {
      if constexpr (keys == 16) { mmaS8Tail_SS(S, dq0, dk0); mmaS8Tail_SS(S, dq1, dk1); }
      else if constexpr (keys == 32) { mmaS8Half_SS(S, dq0, dk0); mmaS8Half_SS(S, dq1, dk1); }
      else if constexpr (keys == 48) { mmaS8_48_SS(S, dq0, dk0); mmaS8_48_SS(S, dq1, dk1); }
      else { mmaS8_SS(S, dq0, dk0); mmaS8_SS(S, dq1, dk1); }
    } else {
      const uint64_t dk2 = D32_HI | (uint64_t)(kd32_0 + cSD);
      if constexpr (keys == 16) { mmaSTail_SS(S, dq0, dk0); mmaSTail_SS(S, dq1, dk1); mmaSTail_SS(S, dq2, dk2); }
      else if constexpr (keys == 32) { mmaSHalf_SS(S, dq0, dk0); mmaSHalf_SS(S, dq1, dk1); mmaSHalf_SS(S, dq2, dk2); }
      else if constexpr (keys == 48) { mmaS48_SS(S, dq0, dk0); mmaS48_SS(S, dq1, dk1); mmaS48_SS(S, dq2, dk2); }
      else { mmaS_SS(S, dq0, dk0); mmaS_SS(S, dq1, dk1); mmaS_SS(S, dq2, dk2); }
    }
    wgCommit();
    if (t + 2 < tiles) {
      int ns = cs + 2; if (ns >= NST) ns -= NST;
      if (t >= 1) {
        barWait(empty + ns, ((t + 2) / NST - 1) & 1);
        if (wgLead && rl.tmaKind == 1) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      }
      issueStage(ns, t + 2);  // #627b: behind the QK wait
    }
    wgWait0(); fenceR(S);
    __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
    for (int nb = 1; nb < keys / 8; ++nb) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
    if (FIRST_M || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
      __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
      both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1)); both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
      const float2 sf = __half22float2(both);
      const __half2 uTile = __halves2half2(__float2half_ru(ceilf(sf.x) - p.pv8Shift), __float2half_ru(ceilf(sf.y) - p.pv8Shift));
      const __half2 uNew = FIRST_M ? uTile : __hmax2_nan(peaks, uTile);
      const float2 uf = __half22float2(uNew); const __half2 kLow = __float2half2_rn(-2048.f);
      if constexpr (!FIRST_M) {
        uint32_t sc;
        asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc) : "r"(asU32(__hsub2(__hmax2(peaks, kLow), __hmax2(uNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
        asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
        const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
        const __half2 c0h = __low2half2(sch), c1h = __high2half2(sch);
#pragma unroll
        for (int et = 0; et < 7; ++et) { acc[2 * et] = asU32(__hmul2(asH2(acc[2 * et]), c0h)); acc[2 * et + 1] = asU32(__hmul2(asH2(acc[2 * et + 1]), c1h)); }
      }
      threshold = __halves2half2(__float2half_rd(uf.x + (PV8_E5 ? 22.5f : 14.5f)), __float2half_rd(uf.y + (PV8_E5 ? 22.5f : 14.5f)));
      asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(bFold) : "r"(asU32(__hmax2(uNew, kLow))), "r"(PV8_E5 ? 0x80048004u : 0x80088008u));
      peaks = uNew;
    }
    const uint32_t b0 = asU32(__low2half2(asH2(bFold))), b1 = asU32(__high2half2(asH2(bFold)));
    auto pk4 = [&](uint32_t lo, uint32_t hi, uint32_t b) __attribute__((always_inline)) {
      if constexpr (PV8_E5) return ex2_e5m2_pack4(lo, hi, b);
      else                  return ex2_e4m3_pack4(lo, hi, b);
    };
    uint32_t p8[8];
    p8[0] = pk4(S[0], S[2], b0); p8[1] = pk4(S[1], S[3], b1);
    if constexpr (keys >= 32) { p8[2] = pk4(S[4], S[6], b0); p8[3] = pk4(S[5], S[7], b1); }
    else { p8[2] = 0u; p8[3] = 0u; }
    if constexpr (keys == 64) {
      p8[4] = pk4(S[8], S[10], b0);  p8[5] = pk4(S[9], S[11], b1);
      p8[6] = pk4(S[12], S[14], b0); p8[7] = pk4(S[13], S[15], b1);
    } else if constexpr (keys == 48) {
      p8[4] = pk4(S[8], S[10], b0); p8[5] = pk4(S[9], S[11], b1);
      p8[6] = 0u; p8[7] = 0u;
    } else { p8[4] = 0u; p8[5] = 0u; p8[6] = 0u; p8[7] = 0u; }
    fenceR14(acc); fenceR(p8); wgFence();
    const uint32_t vLo = vd0 + cSD;
    if constexpr (PV8_E5) {
      mmaO56_E5E4(acc, p8 + 0, DVT_HI | (uint64_t)vLo);
      if constexpr (keys > 32) mmaO56_E5E4(acc, p8 + 4, DVT_HI | (uint64_t)(vLo + 16u));
    } else {
      mmaO56_E8(acc, p8 + 0, DVT_HI | (uint64_t)vLo);
      if constexpr (keys > 32) mmaO56_E8(acc, p8 + 4, DVT_HI | (uint64_t)(vLo + 16u));
    }
    wgCommit();
    if constexpr (AHEAD && !LAST_M) {
      const bool wrap = cs + 1 == NST;
      loadRaw(wrap ? 0 : cs + 1, wrap ? cph ^ 1u : cph, wrap ? 0u : cStOff + STAGE_B);
    }
    wgWait0(); fenceR14(acc);
    if (lane == 0) barArrive(empty + cs);
    if (++cs == NST) { cs = 0; cph ^= 1u; cStOff = 0u; cSD = 0u; } else { cStOff += STAGE_B; cSD += STAGE_D; }
  };
  if constexpr (AHEAD) loadRaw(0, 0u, 0u);
  doStep(0, std::integral_constant<int, BK>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{});
#pragma unroll 1
  for (int t = 1; t < tiles - 2; ++t)
    doStep(t, std::integral_constant<int, BK>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
  if (wgLead) {
    const int gStg = is11 ? 2 : 1;
    barWait(empty + gStg, 0);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    const bool useG8 = B8 && p.g8;
    barExpect(full + gStg, useG8 ? (KV_B / 2) : KV_B);
    tma3(su(smem) + (uint32_t)gStg * L::STAGE + (uint32_t)wg * KV_B, &p.mg, full + gStg, useG8 ? (h * D) : (3 * Wd + h * D), rl.qt * BQ, rl.row);
  }
  doStep(tiles - 2, std::integral_constant<int, BK>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
  doStep(tiles - 1, std::integral_constant<int, LW>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});

  const int q0 = rl.qt * BQ, i0 = q0 + ql, i1 = q0 + ql + 8;
  uint32_t ovf0 = 0u, ovf1 = 0u;
#pragma unroll
  for (int j = 0; j < 7; ++j) {
    ovf0 |= ((acc[2 * j]     & 0x7c007c00u) + 0x04000400u);
    ovf1 |= ((acc[2 * j + 1] & 0x7c007c00u) + 0x04000400u);
  }
  const float l0 = __low2float(asH2(acc[0])), l1 = __low2float(asH2(acc[1]));
  if (((i0 < n) && ((ovf0 & 0x80008000u) || !isfinite(l0) || l0 <= 0.f)) ||
      ((i1 < n) && ((ovf1 & 0x80008000u) || !isfinite(l1) || l1 <= 0.f))) {
    if (p.pvOvf) atomicExch(p.pvOvf, 1u);
  }
  tokCheckApproxOvf<true>(peaks, l0, l1, i0, i1, n, p.pvOvf);
  const float scV = (E8 ? p.e8 : 1.f) * 0.125f * p.vtScale;
  const float inv0 = scV / l0, inv1 = scV / l1;
  const int gStgW = is11 ? 2 : 1;
  barWait(full + gStgW, 1);
  const half* Gs = reinterpret_cast<const half*>(smem + (uint32_t)gStgW * L::STAGE + (uint32_t)wg * KV_B);
  half* Ys = qp32 + (size_t)warp * 16 * D;
  asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
  if (B8 && p.g8) {
    const __half2 inv0h = __float2half2_rn(inv0), inv1h = __float2half2_rn(inv1);
    tokCheckHalfInv(inv0h, inv1h, i0, i1, n, p.pvOvf);
    const uint8_t* Gs8 = reinterpret_cast<const uint8_t*>(Gs);
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      const int e = et * 8 + tig * 2;
      const __half2 sA = tokDecG8H2(*reinterpret_cast<const uint16_t*>(Gs8 + ql * D + e));
      const __half2 sB = tokDecG8H2(*reinterpret_cast<const uint16_t*>(Gs8 + (ql + 8) * D + e));
      const __half2 yA = __hmul2(__hmul2(asH2(acc[2 + 2 * et]), inv0h), sA);
      const __half2 yB = __hmul2(__hmul2(asH2(acc[2 + 2 * et + 1]), inv1h), sB);
      if constexpr (E8) {
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = tokPackE8H2(yA);
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = tokPackE8H2(yB);
        continue;
      }
      *reinterpret_cast<half2*>(Ys + g * D + e) = yA;
      *reinterpret_cast<half2*>(Ys + (g + 8) * D + e) = yB;
    }
  } else   if (p.halfEpi) {
    const __half2 inv0h = __float2half2_rn(inv0), inv1h = __float2half2_rn(inv1);
    tokCheckHalfInv(inv0h, inv1h, i0, i1, n, p.pvOvf);
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      const int e = et * 8 + tig * 2;
      const __half2 gA = *reinterpret_cast<const half2*>(Gs + ql * D + e);
      const __half2 gB = *reinterpret_cast<const half2*>(Gs + (ql + 8) * D + e);
      const __half2 yA = __hmul2(__hmul2(asH2(acc[2 + 2 * et]), inv0h), tokSigH2(gA));
      const __half2 yB = __hmul2(__hmul2(asH2(acc[2 + 2 * et + 1]), inv1h), tokSigH2(gB));
      if constexpr (E8) {
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = tokPackE8H2(yA);
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = tokPackE8H2(yB);
        continue;
      }
      *reinterpret_cast<half2*>(Ys + g * D + e) = yA;
      *reinterpret_cast<half2*>(Ys + (g + 8) * D + e) = yB;
    }
  } else {
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 a = __half22float2(*reinterpret_cast<const half2*>(Gs + ql * D + e));
      const float2 b = __half22float2(*reinterpret_cast<const half2*>(Gs + (ql + 8) * D + e));
      const float2 p0 = __half22float2(asH2(acc[2 + 2 * et]));
      const float2 p1 = __half22float2(asH2(acc[2 + 2 * et + 1]));
      auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
      if constexpr (E8) {
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = pack_e4m3x2(p0.x * inv0 * sg(a.x), p0.y * inv0 * sg(a.y));
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = pack_e4m3x2(p1.x * inv1 * sg(b.x), p1.y * inv1 * sg(b.y));
        continue;
      }
      *reinterpret_cast<half2*>(Ys + g * D + e) = __floats2half2_rn(p0.x * inv0 * sg(a.x), p0.y * inv0 * sg(a.y));
      *reinterpret_cast<half2*>(Ys + (g + 8) * D + e) = __floats2half2_rn(p1.x * inv1 * sg(b.x), p1.y * inv1 * sg(b.y));
    }
  }
  __syncwarp();
  if constexpr (E8) {
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int uu = kk * 32 + lane, r = uu / 3, c0 = (uu % 3) * 16, i = q0 + warp * 16 + r;
      if (uu < 48 && i < n)
        *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)rl.row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c0) =
            *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(Ys) + r * D + c0);
    }
  } else {
#pragma unroll
    for (int kk = 0; kk < 3; ++kk) {
      const int uu = kk * 32 + lane, r = uu / 6, c0 = (uu % 6) * 8, i = q0 + warp * 16 + r;
      if (i < n)
        *reinterpret_cast<uint4*>(p.out + (size_t)rl.row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c0) =
            *reinterpret_cast<const uint4*>(Ys + r * D + c0);
    }
  }
#endif
}
#else
;
#endif

// ---- Gemini + ChatGPT #348 ALL-SS 5s3q_pv8tK (8a L=1400, QT==22, 128 CTAs = 1 FULL WAVE, -43.3% staged bytes!) ----
// Layout: 4 rolling SW128 bias slots (32 KiB) + 2 x 48 KiB KV+VT slots (96 KiB, 1024-aligned!) + 15 SS Q tiles (90 KiB) = 218 KiB <= 227 KiB!
// Zero Q registers -> 58 live regs <= 88 regs -> ZERO C7512, ZERO hot spills! GTMA in dead KV/bias slots!
template <bool QK8 = false>
struct Lay5s3qVT {
  static constexpr int NB = 4;
  static constexpr bool V16 = QK8 && LF_TOKW8_V16;
  static constexpr int NKV = QK8 && !V16 ? 3 : 2;
  static constexpr int Q_B = QK8 ? 4096 : KV_B;
  static constexpr int BIAS_RING = NB * BIAS_B;                   // 32,768 B (offset 0, 1024-aligned!)
  static constexpr int V_STEP = V16 ? 8192 : VT_SLAB;
  static constexpr int V_TX = V16 ? KV_B : VT_RAW;
  static constexpr int KV_SLOT = 5 * (Q_B + V_STEP) + (V16 ? 0 : 512);
  static_assert((KV_SLOT & 1023) == 0, "Lay5s3qVT KV_SLOT 1024-aligned");
  static constexpr int KV_TX = 5 * (Q_B + V_TX);
  static constexpr int KV_OFF = BIAS_RING;                        // 32,768 B
  static constexpr int Q_OFF = KV_OFF + NKV * KV_SLOT;
  static constexpr int QONLY = 5 * 3 * Q_B;                       // 92,160 B (f16) or 61,440 B (QK8)
  static constexpr int BARS = Q_OFF + QONLY;
  static constexpr int BYTES = BARS + (2 * NB + 2 * NKV + 4) * 8 + 1024; // <= 232,448 B
  static constexpr int THREADS = 6 * 128;                         // 768 thr (5x88 + 1x40 = 61,440)
};
static_assert(Lay5s3qVT<false>::BYTES <= 232448, "Lay5s3qVT<false> smem");
static_assert(Lay5s3qVT<true>::BYTES <= 232448, "Lay5s3qVT<true> smem");

// WARP #1226. The pair-only path has a different consumer order and stays unchanged.
#ifndef LF_TOKW8_NEXT5
#define LF_TOKW8_NEXT5 0
#endif
template <bool E8, int LAST_W, bool W4 = false, bool QK8 = false, bool PV8_E5 = false>
__global__ void __launch_bounds__(Lay5s3qVT<QK8>::THREADS, 1) tok90_5s3q_pv8tK(const __grid_constant__ VtParams p)
#if LF_OWN_DIFF_TC
{
#if LF_FL90
  using L = Lay5s3qVT<QK8>;
  constexpr int NB = L::NB, NKV = L::NKV, Q_B = L::Q_B;
  constexpr bool B8 = (LAST_W >= 100);
  constexpr int LW = LAST_W % 100;
  constexpr int B_STR = B8 ? 4096 : BIAS_B;
  static_assert(LW == 16 || LW == 32 || LW == 48 || LW == 64, "tok90_5s3q_pv8tK LAST_W");
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint64_t* bFull  = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* bEmpty = bFull + NB;
  uint64_t* kvFull = bEmpty + NB;
  uint64_t* kvEmpty = kvFull + NKV;
  uint64_t* qFull  = kvEmpty + NKV;
  uint64_t* g0Full = qFull + 1;
  uint64_t* g1Full = g0Full + 1;
  uint64_t* g2Full = g1Full + 1;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), lane = tid & 31, n = p.n;
  const int QT = (n + BQ - 1) / BQ, tiles = (n + BK - 1) / BK, Wd = p.heads * D;
  const bool pairPlan = W4 || QT == 16 || QT == 13;
  const int nPair = pairPlan ? ((QT + 1) / 2) : ((3 - (QT % 3)) % 3);
  const int nTri = pairPlan ? 0 : ((QT - 2 * nPair) / 3), perH = nTri + nPair;

  const int item = (int)blockIdx.x;
  if (item >= p.items) return;
  const int h = item / perH, loc = item - h * perH;
  const bool isPair = (loc >= nTri);
  const int qt0 = isPair ? (nTri * 3 + (loc - nTri) * 2) : (loc * 3);
  const bool hasQ1 = (qt0 + 1 < QT);
  const int qt1 = hasQ1 ? (qt0 + 1) : qt0, qt2 = qt0 + 2;
  constexpr bool PAIR_ONLY = W4;
  const bool hasQ2 = !PAIR_ONLY && !isPair;
  const int nq = hasQ2 ? 3 : 2;
  constexpr bool BS = PAIR_ONLY;

  if constexpr (L::V16) {
    // SW128 places V in chunks 0..5. Chunk 6 supplies the same 1/8 as the FP8 slab.
    for (int i = tid; i < NKV * 5 * BK; i += L::THREADS) {
      const int slot = i / (5 * BK), smp = i / BK % 5, r = i % BK;
      uint8_t* dst = smem + L::KV_OFF + slot * L::KV_SLOT + 5 * Q_B + smp * L::V_STEP;
      *reinterpret_cast<uint4*>(dst + r * 128 + ((r & 7) ^ 6) * 16) =
          make_uint4(0x30003000u, 0x30003000u, 0x30003000u, 0x30003000u);
    }
  } else {
    for (int s = 0; s < NKV; ++s) {
      for (int smp = 0; smp < 5; ++smp) {
        if (tid < 128) reinterpret_cast<uint32_t*>(smem + L::KV_OFF + s * L::KV_SLOT + 5 * Q_B + smp * VT_SLAB)[tid] = 0x20202020u;
      }
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  if (tid == 0) {
    if constexpr (BS) {
      for (int s = 0; s < NB; ++s) {
        barInit(bFull + s, 1);
        const int cnt = hasQ2 ? ((s < 2) ? 8 : ((s == 2) ? 12 : 20)) : 12;
        barInit(bEmpty + s, cnt);
      }
    } else {
      for (int s = 0; s < NB; ++s) { barInit(bFull + s, 1); barInit(bEmpty + s, 20); }
    }
    for (int s = 0; s < NKV; ++s) { barInit(kvFull + s, W4 ? 3 : 1); barInit(kvEmpty + s, 20); }
    barInit(qFull, W4 ? 4 : 1); barInit(g0Full, 1); barInit(g1Full, 1); barInit(g2Full, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  // #519 (ChatGPT, after ASTRA): the bias is made before the steps (p.biasPre): its first tile - the producer's first
  // request in both forms, slot 0 / bFull[0], (key tile 0, qt0, h) - is asked for before the PDL wait
  const bool bPre0 = p.biasPre;
  if (bPre0 && tid == 640) {
    for (int tq = 0; tq < nq; ++tq) {
      const int qt = (tq == 0) ? qt0 : ((tq == 1) ? qt1 : qt2);
      barExpect(bFull + tq, B_STR);
      tma3(su(smem) + (uint32_t)tq * B_STR, &p.mb, bFull + tq, 0, qt * BQ, h);
    }
  }
  PDL_WAIT(); PDL_TRIGGER();

  if (wg == 5) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    auto ldQ5 = [&](uint32_t dst, int qt, int s) __attribute__((always_inline)) {
      if constexpr (QK8) {
        tma3(dst, &p.mq32, qFull, h * 64, qt * BQ, s);
      } else {
        tma3(dst,        &p.mq32, qFull, h * D,      qt * BQ, s);
        tma3(dst + PL32, &p.mq,   qFull, h * D + 32, qt * BQ, s);
      }
    };
    auto ldK5 = [&](uint32_t dst, uint64_t* bar, int t, int s) __attribute__((always_inline)) {
      if constexpr (QK8) {
        tma3(dst, &p.mq32, bar, 1024 + h * 64, t * BK, s);
      } else {
        tma3(dst,        &p.mq32, bar, Wd + h * D,      t * BK, s);
        tma3(dst + PL32, &p.mq,   bar, Wd + h * D + 32, t * BK, s);
      }
    };
    auto ldV5 = [&](uint32_t vt, uint64_t* bar, int t, int s) __attribute__((always_inline)) {
      if constexpr (L::V16) tma3(vt + s * L::V_STEP, &p.mvt, bar, h * D, t * BK, s);
      else tma3(vt + s * VT_SLAB + 512, &p.mvt, bar, 0, t * 24, s * p.heads + h);
    };
    if constexpr (W4) {
      if (lane == 0) {
        const int pw = (tid >> 5) & 3;
        const uint32_t qg = su(smem) + L::Q_OFF;
        const int qsBeg = (pw == 0) ? 0 : (pw + 1), qsEnd = (pw == 0) ? 2 : (pw + 2);
        barExpect(qFull, (uint32_t)((qsEnd - qsBeg) * nq * Q_B));
        for (int s = qsBeg; s < qsEnd; ++s) {
          ldQ5(qg + (3 * s + 0) * Q_B, qt0, s);
          ldQ5(qg + (3 * s + 1) * Q_B, qt1, s);
          if (hasQ2) ldQ5(qg + (3 * s + 2) * Q_B, qt2, s);
        }
        if (pw == 0) {
          uint32_t bu = 0;
          for (int t = 0; t < tiles; ++t) {
            for (int tq = 0; tq < nq; ++tq) {
              const int bs = (int)(bu & 3u);
              const uint32_t bph = (bu >> 2) & 1u;
              if (bu >= (uint32_t)NB) barWait(bEmpty + bs, bph ^ 1u);
              const int qt = (tq == 0) ? qt0 : ((tq == 1) ? qt1 : qt2);
              if (!(bPre0 && bu < (uint32_t)nq)) {
                barExpect(bFull + bs, B_STR);
                tma3(su(smem) + (uint32_t)bs * B_STR, &p.mb, bFull + bs, t * BK, qt * BQ, h);
              }
              ++bu;
            }
          }
          uint32_t ku = (uint32_t)tiles;
          if (!hasQ2 && !QK8) {
            const uint32_t dst1 = su(smem) + L::Q_OFF;
            barExpect(g1Full, 5 * KV_B);
#pragma unroll
            for (int s = 0; s < 5; ++s) tma3(dst1 + (3 * s + 2) * KV_B, &p.mg, g1Full, 3 * Wd + h * D, qt1 * BQ, s);
          }
          const bool useG8 = B8 && p.g8;
          const uint32_t gTx5 = useG8 ? (5 * (KV_B / 2)) : (5 * KV_B);
          const int gCol = useG8 ? (h * D) : (3 * Wd + h * D);
          const int gs0 = (int)(ku % (uint32_t)NKV);
          const uint32_t gph0 = (ku / (uint32_t)NKV) & 1u;
          if (ku >= (uint32_t)NKV) barWait(kvEmpty + gs0, gph0 ^ 1u);
          const uint32_t dst0 = su(smem) + L::KV_OFF + (uint32_t)gs0 * L::KV_SLOT;
          barExpect(g0Full, gTx5);
#pragma unroll
          for (int s = 0; s < 5; ++s) tma3(dst0 + s * KV_B, &p.mg, g0Full, gCol, qt0 * BQ, s);
          ++ku;
          if (hasQ2 || QK8) {
            const int gs1 = (int)(ku % (uint32_t)NKV);
            const uint32_t gph1 = (ku / (uint32_t)NKV) & 1u;
            if (ku >= (uint32_t)NKV) barWait(kvEmpty + gs1, gph1 ^ 1u);
            const uint32_t dst1 = su(smem) + L::KV_OFF + (uint32_t)gs1 * L::KV_SLOT;
            barExpect(g1Full, gTx5);
#pragma unroll
            for (int s = 0; s < 5; ++s) tma3(dst1 + s * KV_B, &p.mg, g1Full, gCol, qt1 * BQ, s);
          }
          if (hasQ2) {
            for (int i = 0; i < 4; ++i) {
              const uint32_t uSlot = bu - 4u + (uint32_t)i;
              barWait(bEmpty + (uSlot & 3u), (uSlot >> 2) & 1u);
            }
            const uint32_t dst2 = su(smem);
            barExpect(g2Full, gTx5);
#pragma unroll
            for (int s = 0; s < 5; ++s) tma3(dst2 + s * KV_B, &p.mg, g2Full, gCol, qt2 * BQ, s);
          }
        } else {
          const int sBeg = (pw == 1) ? 0 : ((pw == 2) ? 2 : 4);
          const int sEnd = (pw == 1) ? 2 : ((pw == 2) ? 4 : 5);
          const uint32_t tx = (uint32_t)((sEnd - sBeg) * (Q_B + L::V_TX));
          int ks = 0; uint32_t kph = 0;
          for (uint32_t ku = 0; ku < (uint32_t)tiles; ++ku) {
            if (ku >= (uint32_t)NKV) barWait(kvEmpty + ks, kph ^ 1u);
            const uint32_t kvSt = su(smem) + L::KV_OFF + (uint32_t)ks * L::KV_SLOT;
            const uint32_t vt = kvSt + 5 * Q_B;
            barExpect(kvFull + ks, tx);
            for (int s = sBeg; s < sEnd; ++s) {
              ldK5(kvSt + s * Q_B, kvFull + ks, (int)ku, s);
              ldV5(vt, kvFull + ks, (int)ku, s);
            }
            if (++ks == NKV) { ks = 0; kph ^= 1u; }
          }
        }
      }
      return;
    }
    if ((tid & 127) == 0) {
      const uint32_t qg = su(smem) + L::Q_OFF;
      barExpect(qFull, (uint32_t)(5 * nq * Q_B));
#pragma unroll
      for (int s = 0; s < 5; ++s) {
        ldQ5(qg + (3 * s + 0) * Q_B, qt0, s);
        ldQ5(qg + (3 * s + 1) * Q_B, qt1, s);
        if (hasQ2) ldQ5(qg + (3 * s + 2) * Q_B, qt2, s);
      }
      uint32_t bu = 0, ku = 0;
      int ks = 0; uint32_t kph = 0;
      for (int t = 0; t < tiles; ++t) {
        if (ku >= (uint32_t)NKV) barWait(kvEmpty + ks, kph ^ 1u);
        const uint32_t kvSt = su(smem) + L::KV_OFF + (uint32_t)ks * L::KV_SLOT;
        barExpect(kvFull + ks, L::KV_TX);
#pragma unroll
        for (int s = 0; s < 5; ++s) ldK5(kvSt + s * Q_B, kvFull + ks, t, s);
        const uint32_t vt = kvSt + 5 * Q_B;
#pragma unroll
        for (int s = 0; s < 5; ++s) ldV5(vt, kvFull + ks, t, s);
        ++ku; if (++ks == NKV) { ks = 0; kph ^= 1u; }
        if constexpr (BS) {
          if (hasQ2) {
            const uint32_t bph = (uint32_t)(t & 1);
            for (int tq = 0; tq < 3; ++tq) {
              if (t > 0) barWait(bEmpty + tq, bph ^ 1u);
              const int qt = (tq == 0) ? qt0 : ((tq == 1) ? qt1 : qt2);
              if (!(bPre0 && t == 0 && tq == 0)) {
                barExpect(bFull + tq, B_STR);
                tma3(su(smem) + (uint32_t)tq * B_STR, &p.mb, bFull + tq, t * BK, qt * BQ, h);
              }
            }
          } else {
            for (int tq = 0; tq < 2; ++tq) {
              const int bs = (int)(bu & 3u);
              const uint32_t bph = (bu >> 2) & 1u;
              if (bu >= (uint32_t)NB) barWait(bEmpty + bs, bph ^ 1u);
              const int qt = (tq == 0) ? qt0 : qt1;
              barExpect(bFull + bs, B_STR);
              tma3(su(smem) + (uint32_t)bs * B_STR, &p.mb, bFull + bs, t * BK, qt * BQ, h);
              ++bu;
            }
          }
        } else {
          for (int tq = 0; tq < nq; ++tq) {
            const int bs = (int)(bu & 3u);
            const uint32_t bph = (bu >> 2) & 1u;
            if (bu >= (uint32_t)NB) {
              barWait(bEmpty + bs, bph ^ 1u);
              if constexpr (E8) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            }
            const int qt = (tq == 0) ? qt0 : ((tq == 1) ? qt1 : qt2);
            if (!(bPre0 && bu < (uint32_t)nq)) {
              barExpect(bFull + bs, B_STR);
              tma3(su(smem) + (uint32_t)bs * B_STR, &p.mb, bFull + bs, t * BK, qt * BQ, h);
            }
            ++bu;
          }
        }
      }
      {
        if (!hasQ2 && !QK8) {
          const uint32_t dst1 = su(smem) + L::Q_OFF;
          barExpect(g1Full, 5 * KV_B);
#pragma unroll
          for (int s = 0; s < 5; ++s) tma3(dst1 + (3 * s + 2) * KV_B, &p.mg, g1Full, 3 * Wd + h * D, qt1 * BQ, s);
        }
        const bool useG8 = B8 && p.g8;
        const uint32_t gTx5 = useG8 ? (5 * (KV_B / 2)) : (5 * KV_B);
        const int gCol = useG8 ? (h * D) : (3 * Wd + h * D);
        if (ku >= (uint32_t)NKV) barWait(kvEmpty + ks, kph ^ 1u);
        const uint32_t dst0 = su(smem) + L::KV_OFF + (uint32_t)ks * L::KV_SLOT;
        barExpect(g0Full, gTx5);
#pragma unroll
        for (int s = 0; s < 5; ++s) tma3(dst0 + s * KV_B, &p.mg, g0Full, gCol, qt0 * BQ, s);
        ++ku; if (++ks == NKV) { ks = 0; kph ^= 1u; }
        if (hasQ2 || QK8) {
          if (ku >= (uint32_t)NKV) barWait(kvEmpty + ks, kph ^ 1u);
          const uint32_t dst1 = su(smem) + L::KV_OFF + (uint32_t)ks * L::KV_SLOT;
          barExpect(g1Full, gTx5);
#pragma unroll
          for (int s = 0; s < 5; ++s) tma3(dst1 + s * KV_B, &p.mg, g1Full, gCol, qt1 * BQ, s);
        }
        if (hasQ2) {
          if constexpr (BS) {
            const uint32_t lastPh = (uint32_t)((tiles - 1) & 1);
            for (int i = 0; i < 3; ++i) barWait(bEmpty + i, lastPh);
          } else {
            for (int i = 0; i < 4; ++i) {
              const uint32_t uSlot = bu - 4u + (uint32_t)i;
              barWait(bEmpty + (uSlot & 3u), (uSlot >> 2) & 1u);
            }
            if constexpr (E8) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          }
          const uint32_t dst2 = su(smem);
          barExpect(g2Full, gTx5);
#pragma unroll
          for (int s = 0; s < 5; ++s) tma3(dst2 + s * KV_B, &p.mg, g2Full, gCol, qt2 * BQ, s);
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 88;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  constexpr uint64_t D64_HI = ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
  constexpr uint64_t D32_HI = ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62);
  constexpr uint64_t DVT_HI = (8ull << 16) | (32ull << 32);
  constexpr uint32_t KV_D = (uint32_t)L::KV_SLOT >> 4;
  const uint32_t smBaseV = __shfl_sync(~0u, su(smem), 0);
#if LF_TOK_BIAS_HOIST
#if LF_HOPPER_NO_SERIAL_WAITS
  // smBaseV is 1024-aligned and brow*64 is 64-aligned; bkb in {0,1}, so ((2+bkb)^sw)<<4 == ((bkb^sw)<<4) ^ 32u.
  // Recomputing bA1 as bA0 ^ 32u frees 1 pinned register across the 80-reg consumer loop (avoids C7512 on LAST_W=132).
  uint32_t bA0 = 0u;
  if constexpr (B8) {
    bA0 = smBaseV + (uint32_t)(brow * 64 + ((bkb ^ ((brow >> 1) & 3)) << 4));
    asm volatile("" : "+r"(bA0));
  }
#else
  uint32_t bA0 = 0u, bA1 = 0u;
  if constexpr (B8) {
    bA0 = smBaseV + (uint32_t)(brow * 64 + ((bkb ^ ((brow >> 1) & 3)) << 4));
    bA1 = smBaseV + (uint32_t)(brow * 64 + (((2 + bkb) ^ ((brow >> 1) & 3)) << 4));
    asm volatile("" : "+r"(bA0), "+r"(bA1));
  }
#endif
#endif
  const int ql = warp * 16 + g;
  half* qp0_32 = reinterpret_cast<half*>(smem + L::Q_OFF + (3 * wg + 0) * Q_B);
  half* Ys = qp0_32 + (size_t)warp * 16 * D;

  barWait(qFull, 0);
  if constexpr (!QK8) {
    const float* qb = p.qBias ? (p.qBias + h * D) : nullptr;
    auto scaleQ = [&](half* qp32) __attribute__((always_inline)) {
      half* qp16 = qp32 + (PL32 / 2);
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const int r = ql + rr * 8;
        const int col = (tig ^ ((r >> 1) & 3)) * 8;
        uint4 v = *reinterpret_cast<const uint4*>(qp32 + r * 32 + tig * 8);
        uint32_t* u4 = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 f = __half22float2(asH2(u4[j]));
          if (qb) { float2 qbv = __ldg(reinterpret_cast<const float2*>(qb + col + 2 * j)); f.x += qbv.x; f.y += qbv.y; }
          u4[j] = pack2(f.x * qs, f.y * qs);
        }
        *reinterpret_cast<uint4*>(qp32 + r * 32 + tig * 8) = v;
      }
      {
        const int r = warp * 16 + (lane >> 1), ch = lane & 1;
        const int col = 32 + (ch ^ ((r >> 2) & 1)) * 8;
        uint4 v = *reinterpret_cast<const uint4*>(qp16 + r * 16 + ch * 8);
        uint32_t* u4 = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 f = __half22float2(asH2(u4[j]));
          if (qb) { float2 qbv = __ldg(reinterpret_cast<const float2*>(qb + col + 2 * j)); f.x += qbv.x; f.y += qbv.y; }
          u4[j] = pack2(f.x * qs, f.y * qs);
        }
        *reinterpret_cast<uint4*>(qp16 + r * 16 + ch * 8) = v;
      }
    };
    scaleQ(qp0_32);
    scaleQ(qp0_32 + (KV_B / 2));
    if (hasQ2) scaleQ(qp0_32 + KV_B);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    if constexpr (BS) asm volatile("barrier.cta.sync 1, 640;\n" ::: "memory");
    else asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
  }

  auto mkQd64 = [&](int s, int tq) __attribute__((always_inline)) -> uint32_t {
    return (uint32_t)desc64(smBaseV + (uint32_t)(L::Q_OFF + (3 * s + tq) * Q_B));
  };
  auto mkQd32 = [&](int s, int tq) __attribute__((always_inline)) -> uint32_t {
    return (uint32_t)desc32(smBaseV + (uint32_t)(L::Q_OFF + (3 * s + tq) * Q_B + PL32));
  };
  auto mkKd64 = [&](int s) __attribute__((always_inline)) -> uint32_t {
    return (uint32_t)desc64(smBaseV + (uint32_t)(L::KV_OFF + s * Q_B));
  };
  auto mkKd32 = [&](int s) __attribute__((always_inline)) -> uint32_t {
    return (uint32_t)desc32(smBaseV + (uint32_t)(L::KV_OFF + s * Q_B + PL32));
  };
  auto mkVd = [&](int s) __attribute__((always_inline)) -> uint32_t {
    return (uint32_t)(((smBaseV + (uint32_t)(L::KV_OFF + 5 * Q_B + s * L::V_STEP)) >> 4) & 0x3fffu);
  };

  constexpr bool AHEAD = B8 && !PAIR_ONLY && LF_TOKW8_NEXT5;
  uint32_t raw[4];
  auto loadRaw = [&](uint32_t u) __attribute__((always_inline)) {
    const uint32_t bs = u & 3u;
    barWait(bFull + bs, (u >> 2) & 1u);
#if LF_TOK_BIAS_HOIST
    ldsm4x(raw, bA0 + bs * 4096u);
#else
    ldsm4x(raw, smBaseV + bs * 4096u + brow * 64 + ((bkb ^ ((brow >> 1) & 3)) << 4));
#endif
  };
  auto loadBiasVT = [&](int bs, uint32_t bph, int t, auto& S, auto keysTag, auto lastTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value, LAST_M = decltype(lastTag)::value;
    if constexpr (!AHEAD) barWait(bFull + bs, bph);
    if constexpr (B8) {
      const uint32_t bS = smBaseV + (uint32_t)bs * 4096u;
      auto load16 = [&](int nb0) __attribute__((always_inline)) {
        uint32_t r4[4];
        if (AHEAD && nb0 == 0) {
#pragma unroll
          for (int i = 0; i < 4; ++i) r4[i] = raw[i];
        } else {
#if LF_TOK_BIAS_HOIST
#if LF_HOPPER_NO_SERIAL_WAITS
          ldsm4x(r4, (nb0 == 0 ? bA0 : (bA0 ^ 32u)) + (uint32_t)bs * 4096u);
#else
          ldsm4x(r4, (nb0 == 0 ? bA0 : bA1) + (uint32_t)bs * 4096u);
#endif
#else
          ldsm4x(r4, bS + brow * 64 + ((((nb0 >> 1) + bkb) ^ ((brow >> 1) & 3)) << 4));
#endif
        }
        tokDecB8Pair(r4[0], S[2 * nb0 + 0], S[2 * nb0 + 2]);
        tokDecB8Pair(r4[1], S[2 * nb0 + 1], S[2 * nb0 + 3]);
        if (nb0 + 2 < keys / 8) {
          tokDecB8Pair(r4[2], S[2 * nb0 + 4], S[2 * nb0 + 6]);
          tokDecB8Pair(r4[3], S[2 * nb0 + 5], S[2 * nb0 + 7]);
        }
      };
      load16(0);
      if constexpr (keys > 32) load16(4);
    } else {
      const uint32_t bS = smBaseV + (uint32_t)bs * BIAS_B;
#pragma unroll
      for (int nb = 0; nb < keys / 8; nb += 2) {
        uint32_t r4[4]; ldsm4x(r4, bS + brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4));
        S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
      }
    }
    if constexpr (W4 || !E8) {
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      __syncwarp();
      if (lane == 0) barArrive(bEmpty + bs);
    }
    if constexpr (LAST_M == 1) {
#pragma unroll
      for (int nb = keys / 8 - 2; nb < keys / 8; ++nb) {
        const int jg = t * BK + nb * 8 + tig * 2;
        if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
        if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
      }
    }
  };
  auto runQKVT = [&](uint32_t q64, uint32_t q32, uint32_t k64, uint32_t k32, uint32_t kSD, auto& S, auto keysTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value;
    fenceR(S); wgFence();
    const uint32_t k64Lo = k64 + kSD;
    const uint64_t dk0 = D64_HI | (uint64_t)k64Lo, dk1 = D64_HI | (uint64_t)(k64Lo + 2u);
    const uint64_t qd0 = D64_HI | (uint64_t)q64,   qd1 = D64_HI | (uint64_t)(q64 + 2u);
    if constexpr (QK8) {
      if constexpr (keys == 16)      { mmaS8Tail_SS(S, qd0, dk0); mmaS8Tail_SS(S, qd1, dk1); }
      else if constexpr (keys == 32) { mmaS8Half_SS(S, qd0, dk0); mmaS8Half_SS(S, qd1, dk1); }
      else if constexpr (keys == 48) { mmaS8_48_SS(S, qd0, dk0);  mmaS8_48_SS(S, qd1, dk1); }
      else                           { mmaS8_SS(S, qd0, dk0);     mmaS8_SS(S, qd1, dk1); }
    } else {
      const uint64_t dk2 = D32_HI | (uint64_t)(k32 + kSD);
      const uint64_t qd2 = D32_HI | (uint64_t)q32;
      if constexpr (keys == 16)      { mmaSTail_SS(S, qd0, dk0); mmaSTail_SS(S, qd1, dk1); mmaSTail_SS(S, qd2, dk2); }
      else if constexpr (keys == 32) { mmaSHalf_SS(S, qd0, dk0); mmaSHalf_SS(S, qd1, dk1); mmaSHalf_SS(S, qd2, dk2); }
      else if constexpr (keys == 48) { mmaS48_SS(S, qd0, dk0);   mmaS48_SS(S, qd1, dk1);   mmaS48_SS(S, qd2, dk2); }
      else                           { mmaS_SS(S, qd0, dk0);     mmaS_SS(S, qd1, dk1);     mmaS_SS(S, qd2, dk2); }
    }
    wgCommit();
  };
  auto runSoftPVVT = [&](uint32_t vLo, auto& S, uint32_t (&acc)[14], __half2& peaks, __half2& threshold, uint32_t& bFold,
                         auto keysTag, auto firstTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value, FIRST_M = decltype(firstTag)::value;
    __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
    for (int nb = 1; nb < keys / 8; ++nb) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
    if (FIRST_M || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
      __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
      both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1)); both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
      const float2 sf = __half22float2(both);
      const __half2 uTile = __halves2half2(__float2half_ru(ceilf(sf.x) - p.pv8Shift), __float2half_ru(ceilf(sf.y) - p.pv8Shift));
      const __half2 uNew = FIRST_M ? uTile : __hmax2_nan(peaks, uTile);
      const float2 uf = __half22float2(uNew); const __half2 kLow = __float2half2_rn(-2048.f);
      if constexpr (!FIRST_M) {
        uint32_t sc;
        asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc) : "r"(asU32(__hsub2(__hmax2(peaks, kLow), __hmax2(uNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
        asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
        const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
        const __half2 c0h = __low2half2(sch), c1h = __high2half2(sch);
#pragma unroll
        for (int et = 0; et < 7; ++et) { acc[2 * et] = asU32(__hmul2(asH2(acc[2 * et]), c0h)); acc[2 * et + 1] = asU32(__hmul2(asH2(acc[2 * et + 1]), c1h)); }
      }
      threshold = __halves2half2(__float2half_rd(uf.x + (PV8_E5 ? 22.5f : 14.5f)), __float2half_rd(uf.y + (PV8_E5 ? 22.5f : 14.5f)));
#if LF_HOPPER_NO_SERIAL_WAITS
      if constexpr (PAIR_ONLY) {
        asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(bFold) : "r"(asU32(__hmax2(uNew, kLow))), "r"(PV8_E5 ? 0x80048004u : 0x80088008u));
      }
#else
      asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(bFold) : "r"(asU32(__hmax2(uNew, kLow))), "r"(PV8_E5 ? 0x80048004u : 0x80088008u));
#endif
      peaks = uNew;
    }
#if LF_HOPPER_NO_SERIAL_WAITS
    uint32_t bFoldCur = bFold;
    if constexpr (!PAIR_ONLY) {
      const __half2 kLow2 = __float2half2_rn(-2048.f);
      asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(bFoldCur) : "r"(asU32(__hmax2(peaks, kLow2))), "r"(PV8_E5 ? 0x80048004u : 0x80088008u));
    }
    const uint32_t b0 = asU32(__low2half2(asH2(bFoldCur))), b1 = asU32(__high2half2(asH2(bFoldCur)));
#else
    const uint32_t b0 = asU32(__low2half2(asH2(bFold))), b1 = asU32(__high2half2(asH2(bFold)));
#endif
    auto pk4 = [&](uint32_t lo, uint32_t hi, uint32_t b) __attribute__((always_inline)) {
      if constexpr (PV8_E5) return ex2_e5m2_pack4(lo, hi, b);
      else                  return ex2_e4m3_pack4(lo, hi, b);
    };
#if LF_HOPPER_NO_SERIAL_WAITS && !LF_TOKW8_V16
    // Size p8 to the active K-halves (4 regs for keys<=32, 8 regs for keys>32) so fenceR(p8)
    // does not pin 4 unused zero regs across wgFence/mmaO56 (avoids ptxas C7512 on LAST_W=132).
    uint32_t p8[keys > 32 ? 8 : 4];
    p8[0] = pk4(S[0], S[2], b0); p8[1] = pk4(S[1], S[3], b1);
    if constexpr (keys >= 32) { p8[2] = pk4(S[4], S[6], b0); p8[3] = pk4(S[5], S[7], b1); }
    else { p8[2] = 0u; p8[3] = 0u; }
    if constexpr (keys == 64) {
      p8[4] = pk4(S[8], S[10], b0);  p8[5] = pk4(S[9], S[11], b1);
      p8[6] = pk4(S[12], S[14], b0); p8[7] = pk4(S[13], S[15], b1);
    } else if constexpr (keys == 48) {
      p8[4] = pk4(S[8], S[10], b0); p8[5] = pk4(S[9], S[11], b1);
      p8[6] = 0u; p8[7] = 0u;
    }
#else
    uint32_t p8[8];
    p8[0] = pk4(S[0], S[2], b0); p8[1] = pk4(S[1], S[3], b1);
    if constexpr (keys >= 32) { p8[2] = pk4(S[4], S[6], b0); p8[3] = pk4(S[5], S[7], b1); }
    else { p8[2] = 0u; p8[3] = 0u; }
    if constexpr (keys == 64) {
      p8[4] = pk4(S[8], S[10], b0);  p8[5] = pk4(S[9], S[11], b1);
      p8[6] = pk4(S[12], S[14], b0); p8[7] = pk4(S[13], S[15], b1);
    } else if constexpr (keys == 48) {
      p8[4] = pk4(S[8], S[10], b0); p8[5] = pk4(S[9], S[11], b1);
      p8[6] = 0u; p8[7] = 0u;
    } else { p8[4] = 0u; p8[5] = 0u; p8[6] = 0u; p8[7] = 0u; }
#endif
#if LF_TOKW8_V16
    // Each k16 uses the original p8 lanes in (low A, low B, high A, high B) order.
    // The high byte of a half is exactly the E5M2 encoding of that byte widened to half.
    uint32_t z[keys / 4];
#pragma unroll
    for (int kk = 0; kk < keys / 16; ++kk) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const uint32_t r = p8[2 * kk + j];
        if constexpr (PV8_E5) {
          z[4 * kk + j]     = __byte_perm(r, 0u, 0x1404);
          z[4 * kk + j + 2] = __byte_perm(r, 0u, 0x3424);
        } else {
          z[4 * kk + j]     = tokUnpackE8H2((uint16_t)r);
          z[4 * kk + j + 2] = tokUnpackE8H2((uint16_t)(r >> 16));
        }
      }
    }
    constexpr uint64_t D128_HI = (1ull << 62) | (64ull << 32);
    fenceR14(acc); fenceR(z); wgFence();
#pragma unroll
    for (int kk = 0; kk < keys / 16; ++kk)
      mmaO56_V16(acc, z + 4 * kk, D128_HI | (uint64_t)(vLo + kk * 128u));
#else
    fenceR14(acc); fenceR(p8); wgFence();
    if constexpr (PV8_E5) {
      mmaO56_E5E4(acc, p8 + 0, DVT_HI | (uint64_t)vLo);
      if constexpr (keys > 32) mmaO56_E5E4(acc, p8 + 4, DVT_HI | (uint64_t)(vLo + 16u));
    } else {
      mmaO56_E8(acc, p8 + 0, DVT_HI | (uint64_t)vLo);
      if constexpr (keys > 32) mmaO56_E8(acc, p8 + 4, DVT_HI | (uint64_t)(vLo + 16u));
    }
#endif
    wgCommit();
  };

  auto writeOut = [&](int outRow, int qOff, const half* Gs, const uint32_t (&acc)[14], __half2 peaks) __attribute__((always_inline)) {
    const int i0 = qOff + ql, i1 = i0 + 8;
    uint32_t ovf0 = 0u, ovf1 = 0u;
#pragma unroll
    for (int j = 0; j < 7; ++j) {
      ovf0 |= ((acc[2 * j]     & 0x7c007c00u) + 0x04000400u);
      ovf1 |= ((acc[2 * j + 1] & 0x7c007c00u) + 0x04000400u);
    }
    const float l0 = __low2float(asH2(acc[0])), l1 = __low2float(asH2(acc[1]));
    if (((i0 < n) && ((ovf0 & 0x80008000u) || !isfinite(l0) || l0 <= 0.f)) ||
        ((i1 < n) && ((ovf1 & 0x80008000u) || !isfinite(l1) || l1 <= 0.f))) {
      if (p.pvOvf) atomicExch(p.pvOvf, 1u);
    }
    tokCheckApproxOvf<true>(peaks, l0, l1, i0, i1, n, p.pvOvf);
    const float scV = (E8 ? p.e8 : 1.f) * 0.125f * p.vtScale;
    const float inv0 = scV / l0, inv1 = scV / l1;
    if (B8 && p.g8) {
      const __half2 inv0h = __float2half2_rn(inv0), inv1h = __float2half2_rn(inv1);
      tokCheckHalfInv(inv0h, inv1h, i0, i1, n, p.pvOvf);
      const uint8_t* Gs8 = reinterpret_cast<const uint8_t*>(Gs);
#pragma unroll
      for (int et = 0; et < 6; ++et) {
        const int e = et * 8 + tig * 2;
        const __half2 sA = tokDecG8H2(*reinterpret_cast<const uint16_t*>(Gs8 + ql * D + e));
        const __half2 sB = tokDecG8H2(*reinterpret_cast<const uint16_t*>(Gs8 + (ql + 8) * D + e));
        const __half2 yA = __hmul2(__hmul2(asH2(acc[2 + 2 * et]), inv0h), sA);
        const __half2 yB = __hmul2(__hmul2(asH2(acc[2 + 2 * et + 1]), inv1h), sB);
        if constexpr (E8) {
          *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = tokPackE8H2(yA);
          *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = tokPackE8H2(yB);
          continue;
        }
        *reinterpret_cast<half2*>(Ys + g * D + e) = yA;
        *reinterpret_cast<half2*>(Ys + (g + 8) * D + e) = yB;
      }
    } else     if (p.halfEpi) {
      const __half2 inv0h = __float2half2_rn(inv0), inv1h = __float2half2_rn(inv1);
      tokCheckHalfInv(inv0h, inv1h, i0, i1, n, p.pvOvf);
#pragma unroll
      for (int et = 0; et < 6; ++et) {
        const int e = et * 8 + tig * 2;
        const __half2 gA = *reinterpret_cast<const half2*>(Gs + ql * D + e);
        const __half2 gB = *reinterpret_cast<const half2*>(Gs + (ql + 8) * D + e);
        const __half2 yA = __hmul2(__hmul2(asH2(acc[2 + 2 * et]), inv0h), tokSigH2(gA));
        const __half2 yB = __hmul2(__hmul2(asH2(acc[2 + 2 * et + 1]), inv1h), tokSigH2(gB));
        if constexpr (E8) {
          *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = tokPackE8H2(yA);
          *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = tokPackE8H2(yB);
          continue;
        }
        *reinterpret_cast<half2*>(Ys + g * D + e) = yA;
        *reinterpret_cast<half2*>(Ys + (g + 8) * D + e) = yB;
      }
    } else {
#pragma unroll
      for (int et = 0; et < 6; ++et) {
        const int e = et * 8 + tig * 2;
        const float2 a = __half22float2(*reinterpret_cast<const half2*>(Gs + ql * D + e));
        const float2 b = __half22float2(*reinterpret_cast<const half2*>(Gs + (ql + 8) * D + e));
        const float2 p0 = __half22float2(asH2(acc[2 + 2 * et]));
        const float2 p1 = __half22float2(asH2(acc[2 + 2 * et + 1]));
        auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
        if constexpr (E8) {
          *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = pack_e4m3x2(p0.x * inv0 * sg(a.x), p0.y * inv0 * sg(a.y));
          *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = pack_e4m3x2(p1.x * inv1 * sg(b.x), p1.y * inv1 * sg(b.y));
          continue;
        }
        *reinterpret_cast<half2*>(Ys + g * D + e) = __floats2half2_rn(p0.x * inv0 * sg(a.x), p0.y * inv0 * sg(a.y));
        *reinterpret_cast<half2*>(Ys + (g + 8) * D + e) = __floats2half2_rn(p1.x * inv1 * sg(b.x), p1.y * inv1 * sg(b.y));
      }
    }
    __syncwarp();
    if constexpr (E8) {
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const int uu = kk * 32 + lane, r = uu / 3, c0 = (uu % 3) * 16, i = qOff + warp * 16 + r;
        if (uu < 48 && i < n)
          *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)outRow * p.outRowStride + (size_t)i * p.outPosStride + h * D + c0) =
              *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(Ys) + r * D + c0);
      }
    } else {
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        const int uu = kk * 32 + lane, r = uu / 6, c0 = (uu % 6) * 8, i = qOff + warp * 16 + r;
        if (i < n)
          *reinterpret_cast<uint4*>(p.out + (size_t)outRow * p.outRowStride + (size_t)i * p.outPosStride + h * D + c0) =
              *reinterpret_cast<const uint4*>(Ys + r * D + c0);
      }
    }
    __syncwarp();
  };

  if constexpr (BS && PAIR_ONLY) {
    const int tqA = (wg == 2 || wg == 3) ? 1 : 0;
    const int tqB = (wg >= 2) ? 1 : 0;
    const int sA  = (wg == 4) ? 4 : ((wg & 1) ? 2 : 0);
    const int sB  = (wg == 4) ? 4 : (sA + 1);
    const bool sameQ = (wg < 4);
    const uint32_t q64A = mkQd64(sA, tqA), q32A = mkQd32(sA, tqA);
    const uint32_t q64B = mkQd64(sB, tqB), q32B = mkQd32(sB, tqB);
    const uint32_t k64A = mkKd64(sA), k32A = mkKd32(sA), vdA = mkVd(sA);
    const uint32_t k64B = mkKd64(sB), k32B = mkKd32(sB), vdB = mkVd(sB);
    uint32_t acc0[14] = {0}, acc1[14] = {0};
    __half2 peaks0 = __float2half2_rn(-INFINITY), thresh0{}; uint32_t bFold0 = 0u;
    __half2 peaks1 = __float2half2_rn(-INFINITY), thresh1{}; uint32_t bFold1 = 0u;
    int cks = 0; uint32_t ckph = 0;
    auto doStepP = [&](int t, auto keysTag, auto firstTag, auto lastTag) __attribute__((always_inline)) {
      constexpr int keys = decltype(keysTag)::value;
      const uint32_t kSD = (uint32_t)cks * KV_D;
      const int bs0 = ((t & 1) << 1) + tqA, bs1 = ((t & 1) << 1) + tqB;
      const uint32_t bph = (uint32_t)((t >> 1) & 1);
      uint32_t S0[keys / 4], S1[keys / 4];
#if LF_TOKW8_PAIR_EARLY
      // Producer warp 0 fills the bias ring independently of the three K/V warps.
      // Consume and release this tile before waiting on K/V. Only WG 4 needs two biases.
      loadBiasVT(bs0, bph, t, S0, keysTag, lastTag);
      if (sameQ) {
#pragma unroll
        for (int i = 0; i < keys / 4; ++i)
          asm volatile("mov.b32 %0, %1;" : "=r"(S1[i]) : "r"(S0[i]));
      }
      barWait(kvFull + cks, ckph);
      runQKVT(q64A, q32A, k64A, k32A, kSD, S0, keysTag);
      if (!sameQ) loadBiasVT(bs1, bph, t, S1, keysTag, lastTag);
      runQKVT(q64B, q32B, k64B, k32B, kSD, S1, keysTag);
#else
      barWait(kvFull + cks, ckph);
      if (sameQ) {
        loadBiasVT(bs0, bph, t, S0, keysTag, lastTag);
#pragma unroll
        for (int i = 0; i < keys / 4; ++i)
          asm volatile("mov.b32 %0, %1;" : "=r"(S1[i]) : "r"(S0[i]));
        runQKVT(q64A, q32A, k64A, k32A, kSD, S0, keysTag);
        runQKVT(q64B, q32B, k64B, k32B, kSD, S1, keysTag);
      } else {
        loadBiasVT(bs0, bph, t, S0, keysTag, lastTag);
        runQKVT(q64A, q32A, k64A, k32A, kSD, S0, keysTag);
        loadBiasVT(bs1, bph, t, S1, keysTag, lastTag);
        runQKVT(q64B, q32B, k64B, k32B, kSD, S1, keysTag);
      }
#endif
      asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
      fenceR(S0);
      runSoftPVVT(vdA + kSD, S0, acc0, peaks0, thresh0, bFold0, keysTag, firstTag);
      asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
      fenceR(S1);
      runSoftPVVT(vdB + kSD, S1, acc1, peaks1, thresh1, bFold1, keysTag, firstTag);
      wgWait0(); fenceR14(acc0); fenceR14(acc1);
      if (lane == 0) barArrive(kvEmpty + cks);
      if (++cks == NKV) { cks = 0; ckph ^= 1u; }
    };
    doStepP(0, std::integral_constant<int, 64>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{});
#pragma unroll 1
    for (int t = 1; t < tiles - 1; ++t)
      doStepP(t, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
    doStepP(tiles - 1, std::integral_constant<int, LW>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});
    asm volatile("barrier.cta.sync 1, 640;\n" ::: "memory");
    const int gs0 = cks;
    const int gs1 = (cks + 1 == NKV) ? 0 : (cks + 1);
    auto g1Ptr = [&](int s) __attribute__((always_inline)) -> const half* {
      return QK8 ? reinterpret_cast<const half*>(smem + L::KV_OFF + (uint32_t)gs1 * L::KV_SLOT + s * KV_B)
                 : reinterpret_cast<const half*>(smem + L::Q_OFF + (3 * s + 2) * KV_B);
    };
    if (tqA == 0) {
      barWait(g0Full, 0);
      writeOut(sA, qt0 * BQ, reinterpret_cast<const half*>(smem + L::KV_OFF + (uint32_t)gs0 * L::KV_SLOT + sA * KV_B), acc0, peaks0);
    } else if (hasQ1) {
      barWait(g1Full, 0);
      writeOut(sA, qt1 * BQ, g1Ptr(sA), acc0, peaks0);
    }
    if (tqB == 0) {
      writeOut(sB, qt0 * BQ, reinterpret_cast<const half*>(smem + L::KV_OFF + (uint32_t)gs0 * L::KV_SLOT + sB * KV_B), acc1, peaks1);
    } else if (hasQ1) {
      if (tqA == 0) barWait(g1Full, 0);
      writeOut(sB, qt1 * BQ, g1Ptr(sB), acc1, peaks1);
    }
    return;
  }

  // Non-W4 triple/pair path (e.g. L=1400 QT=22): exact C147 0-spill rolling-bias loop
  const uint32_t kd64_0 = mkKd64(wg), kd32_0 = mkKd32(wg), vd0 = mkVd(wg);
  const uint32_t qd64_0 = mkQd64(wg, 0), qd32_0 = mkQd32(wg, 0);
  uint32_t acc0[14] = {0}, acc1[14] = {0}, acc2[14] = {0};
  __half2 peaks0 = __float2half2_rn(-INFINITY), thresh0{}; uint32_t bFold0 = 0u;
  __half2 peaks1 = __float2half2_rn(-INFINITY), thresh1{}; uint32_t bFold1 = 0u;
  __half2 peaks2 = __float2half2_rn(-INFINITY), thresh2{}; uint32_t bFold2 = 0u;
  uint32_t bu = 0; int cks = 0; uint32_t ckph = 0;

  auto doQ = [&](int tq, int t, uint32_t kSD, uint32_t (&acc)[14], __half2& peaks, __half2& threshold, uint32_t& bFold,
                 auto keysTag, auto firstTag, auto lastTag, bool more) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value;
    const int bs = (int)(bu & 3u);
    const uint32_t bph = (bu >> 2) & 1u;
    ++bu;
    uint32_t S[keys / 4];
    loadBiasVT(bs, bph, t, S, keysTag, lastTag);
    const uint32_t qStep = (uint32_t)tq * (uint32_t)(Q_B >> 4);
    runQKVT(qd64_0 + qStep, qd32_0 + qStep, kd64_0, kd32_0, kSD, S, keysTag);
    wgWait0(); fenceR(S);
    if constexpr (E8) {
      // (no proxy fence here: the bias rows are accumulator inputs of the QK wgmma this warp has just waited for, so every load is done)
      __syncwarp();
      if (lane == 0) barArrive(bEmpty + bs);
    }
    runSoftPVVT(vd0 + kSD, S, acc, peaks, threshold, bFold, keysTag, firstTag);
    if constexpr (AHEAD) { if (more) loadRaw(bu); }
    wgWait0(); fenceR14(acc);
  };
  auto doStep = [&](int t, auto keysTag, auto firstTag, auto lastTag) __attribute__((always_inline)) {
    const uint32_t kSD = (uint32_t)cks * KV_D;
    barWait(kvFull + cks, ckph);
    doQ(0, t, kSD, acc0, peaks0, thresh0, bFold0, keysTag, firstTag, lastTag, true);
    doQ(1, t, kSD, acc1, peaks1, thresh1, bFold1, keysTag, firstTag, lastTag, hasQ2 || !decltype(lastTag)::value);
    if (hasQ2) doQ(2, t, kSD, acc2, peaks2, thresh2, bFold2, keysTag, firstTag, lastTag, !decltype(lastTag)::value);
    if (lane == 0) barArrive(kvEmpty + cks);
    if (++cks == NKV) { cks = 0; ckph ^= 1u; }
  };
  if constexpr (AHEAD) loadRaw(0u);
  doStep(0, std::integral_constant<int, 64>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{});
#pragma unroll 1
  for (int t = 1; t < tiles - 1; ++t)
    doStep(t, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
  doStep(tiles - 1, std::integral_constant<int, LW>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});

  asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
  const int gs0 = cks;
  const int gs1 = (cks + 1 == NKV) ? 0 : (cks + 1);
  barWait(g0Full, 0);
  writeOut(wg, qt0 * BQ, reinterpret_cast<const half*>(smem + L::KV_OFF + (uint32_t)gs0 * L::KV_SLOT + wg * KV_B), acc0, peaks0);
  barWait(g1Full, 0);
  const half* gs1Ptr = (hasQ2 || QK8) ? reinterpret_cast<const half*>(smem + L::KV_OFF + (uint32_t)gs1 * L::KV_SLOT + wg * KV_B)
                                      : reinterpret_cast<const half*>(smem + L::Q_OFF + (3 * wg + 2) * KV_B);
  if (hasQ1) writeOut(wg, qt1 * BQ, gs1Ptr, acc1, peaks1);
  if (hasQ2) {
    barWait(g2Full, 0);
    writeOut(wg, qt2 * BQ, reinterpret_cast<const half*>(smem + wg * KV_B), acc2, peaks2);
  }
#endif
}
#else
;
#endif

// ---- Gemini + ChatGPT #469v2 6wg2q_pv8tK (L=1200 QT=19 8a2 QK8: 132 CTAs 1-wave, 6 consumer WGs x <=2 Q-blocks/WG, NB=6 DB bias!) ----
struct Lay6Wg2qVT {
  static constexpr int NB = 6;
  static constexpr int NKV = 3;
  static constexpr int Q_B = 4096;
  static constexpr int BIAS_RING = NB * BIAS_B;                      // 49,152 B (offset 0, 1024-aligned!)
  static constexpr int KV_SLOT = 5 * Q_B + 5 * VT_SLAB + 512;        // 38,912 B (1024-aligned!)
  static_assert((KV_SLOT & 1023) == 0, "Lay6Wg2qVT KV_SLOT 1024-aligned");
  static constexpr int KV_OFF = BIAS_RING;                           // 49,152 B
  static constexpr int Q_OFF = KV_OFF + NKV * KV_SLOT;               // 165,888 B
  static constexpr int QONLY = 12 * Q_B;                             // 49,152 B
  static constexpr int BARS = Q_OFF + QONLY;                         // 215,040 B
  static constexpr int BYTES = BARS + (2 * NB + 2 * NKV + 3) * 8 + 1024; // 216,232 B <= 232,448 B!
  static constexpr int THREADS = 7 * 128;                            // 896 thr (6x80 + 1x24 = 504 regs!)
};
static_assert(Lay6Wg2qVT::BYTES <= 232448, "Lay6Wg2qVT #469v2 smem");

// WARP #1226. 1 prefetches the packed bias, 2 also reuses it for the same query.
#ifndef LF_TOKW8_NEXT6
#define LF_TOKW8_NEXT6 2
#endif
template <int LAST_W, bool PV8_E5 = false>
__global__ void __launch_bounds__(Lay6Wg2qVT::THREADS, 1) tok90_6wg2q_pv8tK(const __grid_constant__ VtParams p)
#if LF_OWN_DIFF_TC
{
#if LF_FL90
  using L = Lay6Wg2qVT;
  constexpr int NB = L::NB, NKV = L::NKV, Q_B = L::Q_B;
  constexpr bool ALL_WG4 = (LAST_W < 200);
  constexpr bool B8 = (LAST_W >= 100);
  constexpr int LW = LAST_W % 100;
  constexpr int B_STR = B8 ? 4096 : BIAS_B;
  uint64_t polB = 0;   // (#799: the bias boxes leave L2 first, so the fresh Q / K / V / gate lines stay; the 8-bit plane only)
  if constexpr (B8) asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(polB));
  static_assert(LW == 16 || LW == 32 || LW == 48 || LW == 64, "tok90_6wg2q_pv8tK LAST_W");
  extern __shared__ uint8_t smem_raw_6wg2qv[];
  uint8_t* smem = smem_raw_6wg2qv + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw_6wg2qv) & 1023u)) & 1023u);
  uint64_t* bFull   = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* bEmpty  = bFull + NB;
  uint64_t* kvFull  = bEmpty + NB;
  uint64_t* kvEmpty = kvFull + NKV;
  uint64_t* qFull   = kvEmpty + NKV;
  uint64_t* g0Full  = qFull + 1;
  uint64_t* g1Full  = g0Full + 1;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), lane = tid & 31, n = p.n;
  const int tiles = (n + BK - 1) / BK, Wd = p.heads * D;
  const int item = (int)blockIdx.x;
  if (item >= p.items) return;
  const bool isSpill = (item >= 128);
  const int hReg = item >> 3, bReg = item & 7;
  const int baseH = (item - 128) * 4;
  const int qt0 = 2 * bReg, qt1 = 2 * bReg + 1;
  const int qt2 = (bReg < 6) ? (16 + (bReg >> 1)) : (10 + bReg);
  const int e0 = (bReg < 6) ? (2 * (bReg & 1)) : 4;
  const bool hasWg4 = ALL_WG4 || (qt2 < tiles);
  const bool wg4HasB = hasWg4 && (bReg < 6);

  for (int s = 0; s < NKV; ++s) {
    for (int smp = 0; smp < 5; ++smp) {
      if (tid < 128) reinterpret_cast<uint32_t*>(smem + L::KV_OFF + s * L::KV_SLOT + 5 * Q_B + smp * VT_SLAB)[tid] = 0x20202020u;
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  if (tid == 0) {
    if (isSpill) {
      for (int j = 0; j < 4; ++j) { barInit(bFull + j, 1); barInit(bEmpty + j, 4); }
      for (int s = 0; s < NKV; ++s) { barInit(kvFull + s, 2); barInit(kvEmpty + s, 16); }
    } else {
      for (int p2 = 0; p2 < 2; ++p2) {
        barInit(bFull + p2 * 3 + 0, 1); barInit(bEmpty + p2 * 3 + 0, 12);
        barInit(bFull + p2 * 3 + 1, 1); barInit(bEmpty + p2 * 3 + 1, 12);
        barInit(bFull + p2 * 3 + 2, 1); barInit(bEmpty + p2 * 3 + 2, 4);
      }
      for (int s = 0; s < NKV; ++s) { barInit(kvFull + s, 3); barInit(kvEmpty + s, hasWg4 ? 24 : 20); }
    }
    barInit(qFull, 1); barInit(g0Full, 1); barInit(g1Full, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  // #521: the 128 regular CTAs' first bias request (bFull[0], slot 0, (0, qt0, hReg)) before the wait; spill CTAs stock
  const bool bPre0 = p.biasPre;
  if (bPre0 && tid == 768) {
    if (isSpill) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        barExpect(bFull + j, B_STR);
        tma3H(B8, polB, su(smem) + (uint32_t)j * B_STR, &p.mb, bFull + j, 0, 18 * BQ, baseH + j);
      }
    } else {
      for (int t = 0; t < 2 && t < tiles; ++t) {
        const int s0 = t * 3 + 0, s1 = t * 3 + 1, s2 = t * 3 + 2;
        barExpect(bFull + s0, B_STR);
        tma3H(B8, polB, su(smem) + (uint32_t)s0 * B_STR, &p.mb, bFull + s0, t * BK, qt0 * BQ, hReg);
        barExpect(bFull + s1, B_STR);
        tma3H(B8, polB, su(smem) + (uint32_t)s1 * B_STR, &p.mb, bFull + s1, t * BK, qt1 * BQ, hReg);
        if (hasWg4) {
          barExpect(bFull + s2, B_STR);
          tma3H(B8, polB, su(smem) + (uint32_t)s2 * B_STR, &p.mb, bFull + s2, t * BK, qt2 * BQ, hReg);
        }
      }
    }
  }
  PDL_WAIT(); PDL_TRIGGER();

  if (wg == 6) {
    if (lane == 0) {
      const int pw = (tid >> 5) & 3;
      const uint32_t qg = su(smem) + L::Q_OFF;
      if (isSpill) {
        if (pw == 0) {
          barExpect(qFull, 4 * Q_B);
#pragma unroll
          for (int j = 0; j < 4; ++j) tma3(qg + (2 * j) * Q_B, &p.mq32, qFull, (baseH + j) * 64, 18 * BQ, 4);
          for (int t = 0; t < tiles; ++t) {
            const uint32_t prevPh = (uint32_t)((t - 1) & 1);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              if (t > 0) barWait(bEmpty + j, prevPh);
              if (!(bPre0 && t == 0)) {
                barExpect(bFull + j, B_STR);
                tma3H(B8, polB, su(smem) + (uint32_t)j * B_STR, &p.mb, bFull + j, t * BK, 18 * BQ, baseH + j);
              }
            }
          }
          const uint32_t ku = (uint32_t)tiles;
          const int gs0 = (int)(ku % (uint32_t)NKV);
          const uint32_t gph0 = (ku / (uint32_t)NKV) & 1u;
          if (ku >= (uint32_t)NKV) barWait(kvEmpty + gs0, gph0 ^ 1u);
          const bool useG8 = B8 && p.g8;
          const uint32_t dst0 = su(smem) + L::KV_OFF + (uint32_t)gs0 * L::KV_SLOT;
          barExpect(g0Full, useG8 ? (4 * (KV_B / 2)) : (4 * KV_B));
#pragma unroll
          for (int j = 0; j < 4; ++j) tma3(dst0 + j * KV_B, &p.mg, g0Full, useG8 ? ((baseH + j) * D) : (3 * Wd + (baseH + j) * D), 18 * BQ, 4);
        } else if (pw == 1 || pw == 2) {
          const int j0 = (pw == 1) ? 0 : 2;
          const uint32_t tx = (uint32_t)(2 * (Q_B + VT_RAW));
          int ks = 0; uint32_t kph = 0;
          for (uint32_t ku = 0; ku < (uint32_t)tiles; ++ku) {
            if (ku >= (uint32_t)NKV) barWait(kvEmpty + ks, kph ^ 1u);
            const uint32_t kvSt = su(smem) + L::KV_OFF + (uint32_t)ks * L::KV_SLOT;
            const uint32_t vt = kvSt + 5 * Q_B;
            barExpect(kvFull + ks, tx);
#pragma unroll
            for (int dj = 0; dj < 2; ++dj) {
              const int j = j0 + dj;
              tma3(kvSt + j * Q_B, &p.mq32, kvFull + ks, 1024 + (baseH + j) * 64, (int)ku * BK, 4);
              tma3(vt + j * VT_SLAB + 512, &p.mvt, kvFull + ks, 0, (int)ku * 24, 4 * p.heads + baseH + j);
            }
            if (++ks == NKV) { ks = 0; kph ^= 1u; }
          }
        }
      } else {
        if (pw == 0) {
          barExpect(qFull, (uint32_t)((hasWg4 ? (wg4HasB ? 12 : 11) : 10) * Q_B));
          tma3(qg + 0u  * Q_B, &p.mq32, qFull, hReg * 64, qt0 * BQ, 0);
          tma3(qg + 1u  * Q_B, &p.mq32, qFull, hReg * 64, qt0 * BQ, 1);
          tma3(qg + 2u  * Q_B, &p.mq32, qFull, hReg * 64, qt0 * BQ, 2);
          tma3(qg + 3u  * Q_B, &p.mq32, qFull, hReg * 64, qt0 * BQ, 3);
          tma3(qg + 4u  * Q_B, &p.mq32, qFull, hReg * 64, qt1 * BQ, 0);
          tma3(qg + 5u  * Q_B, &p.mq32, qFull, hReg * 64, qt1 * BQ, 1);
          tma3(qg + 6u  * Q_B, &p.mq32, qFull, hReg * 64, qt1 * BQ, 2);
          tma3(qg + 7u  * Q_B, &p.mq32, qFull, hReg * 64, qt1 * BQ, 3);
          if (hasWg4)  tma3(qg + 8u * Q_B, &p.mq32, qFull, hReg * 64, qt2 * BQ, e0);
          if (wg4HasB) tma3(qg + 9u * Q_B, &p.mq32, qFull, hReg * 64, qt2 * BQ, e0 + 1);
          tma3(qg + 10u * Q_B, &p.mq32, qFull, hReg * 64, qt0 * BQ, 4);
          tma3(qg + 11u * Q_B, &p.mq32, qFull, hReg * 64, qt1 * BQ, 4);
          for (int t = 0; t < tiles; ++t) {
            const int p2 = t & 1;
            const uint32_t bph = (uint32_t)((t >> 1) & 1);
            const int s0 = p2 * 3 + 0, s1 = p2 * 3 + 1, s2 = p2 * 3 + 2;
            if (t >= 2) barWait(bEmpty + s0, bph ^ 1u);
            if (!(bPre0 && t < 2)) {
              barExpect(bFull + s0, B_STR);
              tma3H(B8, polB, su(smem) + (uint32_t)s0 * B_STR, &p.mb, bFull + s0, t * BK, qt0 * BQ, hReg);
            }
            if (t >= 2) barWait(bEmpty + s1, bph ^ 1u);
            if (!(bPre0 && t < 2)) {
              barExpect(bFull + s1, B_STR);
              tma3H(B8, polB, su(smem) + (uint32_t)s1 * B_STR, &p.mb, bFull + s1, t * BK, qt1 * BQ, hReg);
            }
            if (hasWg4) {
              if (t >= 2) barWait(bEmpty + s2, bph ^ 1u);
              if (!(bPre0 && t < 2)) {
                barExpect(bFull + s2, B_STR);
                tma3H(B8, polB, su(smem) + (uint32_t)s2 * B_STR, &p.mb, bFull + s2, t * BK, qt2 * BQ, hReg);
              }
            }
          }
          uint32_t ku = (uint32_t)tiles;
          const int gs0 = (int)(ku % (uint32_t)NKV);
          const uint32_t gph0 = (ku / (uint32_t)NKV) & 1u;
          if (ku >= (uint32_t)NKV) barWait(kvEmpty + gs0, gph0 ^ 1u);
          const bool useG8 = B8 && p.g8;
          const uint32_t gTileB = useG8 ? (KV_B / 2) : KV_B;
          const int gCol = useG8 ? (hReg * D) : (3 * Wd + hReg * D);
          const uint32_t dst0 = su(smem) + L::KV_OFF + (uint32_t)gs0 * L::KV_SLOT;
          barExpect(g0Full, (uint32_t)((hasWg4 ? 6 : 5) * gTileB));
          tma3(dst0 + 0u * KV_B, &p.mg, g0Full, gCol, qt0 * BQ, 0);
          tma3(dst0 + 1u * KV_B, &p.mg, g0Full, gCol, qt0 * BQ, 2);
          tma3(dst0 + 2u * KV_B, &p.mg, g0Full, gCol, qt1 * BQ, 0);
          tma3(dst0 + 3u * KV_B, &p.mg, g0Full, gCol, qt1 * BQ, 2);
          if (hasWg4) tma3(dst0 + 4u * KV_B, &p.mg, g0Full, gCol, qt2 * BQ, e0);
          tma3(dst0 + 5u * KV_B, &p.mg, g0Full, gCol, qt0 * BQ, 4);
          ++ku;
          const int gs1 = (int)(ku % (uint32_t)NKV);
          const uint32_t gph1 = (ku / (uint32_t)NKV) & 1u;
          if (ku >= (uint32_t)NKV) barWait(kvEmpty + gs1, gph1 ^ 1u);
          const uint32_t dst1 = su(smem) + L::KV_OFF + (uint32_t)gs1 * L::KV_SLOT;
          barExpect(g1Full, (uint32_t)((wg4HasB ? 6 : 5) * gTileB));
          tma3(dst1 + 0u * KV_B, &p.mg, g1Full, gCol, qt0 * BQ, 1);
          tma3(dst1 + 1u * KV_B, &p.mg, g1Full, gCol, qt0 * BQ, 3);
          tma3(dst1 + 2u * KV_B, &p.mg, g1Full, gCol, qt1 * BQ, 1);
          tma3(dst1 + 3u * KV_B, &p.mg, g1Full, gCol, qt1 * BQ, 3);
          if (wg4HasB) tma3(dst1 + 4u * KV_B, &p.mg, g1Full, gCol, qt2 * BQ, e0 + 1);
          tma3(dst1 + 5u * KV_B, &p.mg, g1Full, gCol, qt1 * BQ, 4);
        } else {
          const int sBeg = (pw == 1) ? 0 : ((pw == 2) ? 2 : 4);
          const int sEnd = (pw == 1) ? 2 : ((pw == 2) ? 4 : 5);
          const uint32_t tx = (uint32_t)((sEnd - sBeg) * (Q_B + VT_RAW));
          int ks = 0; uint32_t kph = 0;
          for (uint32_t ku = 0; ku < (uint32_t)tiles; ++ku) {
            if (ku >= (uint32_t)NKV) barWait(kvEmpty + ks, kph ^ 1u);
            const uint32_t kvSt = su(smem) + L::KV_OFF + (uint32_t)ks * L::KV_SLOT;
            const uint32_t vt = kvSt + 5 * Q_B;
            barExpect(kvFull + ks, tx);
            for (int s = sBeg; s < sEnd; ++s) {
              tma3(kvSt + s * Q_B, &p.mq32, kvFull + ks, 1024 + hReg * 64, (int)ku * BK, s);
              tma3(vt + s * VT_SLAB + 512, &p.mvt, kvFull + ks, 0, (int)ku * 24, s * p.heads + hReg);
            }
            if (++ks == NKV) { ks = 0; kph ^= 1u; }
          }
        }
      }
    }
    return;
  }

  if ((isSpill && wg >= 4) || (!isSpill && !hasWg4 && wg == 4)) return;
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  constexpr uint64_t D64_HI = ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
  constexpr uint64_t DVT_HI = (8ull << 16) | (32ull << 32);
  constexpr uint32_t KV_D = (uint32_t)L::KV_SLOT >> 4;
  const uint32_t smBaseV = __shfl_sync(~0u, su(smem), 0);
#if LF_TOK_BIAS_HOIST
  uint32_t bA0 = 0u, bA1 = 0u;
  if constexpr (B8) {
    bA0 = smBaseV + (uint32_t)(brow * 64 + ((bkb ^ ((brow >> 1) & 3)) << 4));
    bA1 = smBaseV + (uint32_t)(brow * 64 + (((2 + bkb) ^ ((brow >> 1) & 3)) << 4));
    asm volatile("" : "+r"(bA0), "+r"(bA1));
  }
#endif
  const int h = isSpill ? (baseH + wg) : hReg;
  const int qA = isSpill ? 18 : ((wg < 2 || wg == 5) ? qt0 : ((wg < 4) ? qt1 : qt2));
  const int qB = isSpill ? 18 : ((wg < 2) ? qt0 : ((wg < 4 || wg == 5) ? qt1 : qt2));
  const int sA = isSpill ? 4 : ((wg == 0 || wg == 2) ? 0 : ((wg == 1 || wg == 3) ? 2 : ((wg == 4) ? e0 : 4)));
  const int sB = isSpill ? 4 : ((wg == 0 || wg == 2) ? 1 : ((wg == 1 || wg == 3) ? 3 : ((wg == 4) ? (e0 + 1) : 4)));
  const bool hasB = !isSpill && (wg != 4 || wg4HasB);
  const bool sameQ = !isSpill && (wg < 5) && hasB;
  const int bjA = isSpill ? wg : ((wg < 2 || wg == 5) ? 0 : ((wg < 4) ? 1 : 2));
  const int kvA = isSpill ? wg : sA;
  const int kvB = isSpill ? wg : sB;
  const uint32_t q64A = (uint32_t)desc64(smBaseV + (uint32_t)(L::Q_OFF + (2 * wg + 0) * Q_B));
  const uint32_t q64B = (uint32_t)desc64(smBaseV + (uint32_t)(L::Q_OFF + (2 * wg + 1) * Q_B));
  const uint32_t k64A = (uint32_t)desc64(smBaseV + (uint32_t)(L::KV_OFF + kvA * Q_B));
  const uint32_t k64B = (uint32_t)desc64(smBaseV + (uint32_t)(L::KV_OFF + kvB * Q_B));
  const uint32_t vdA  = (uint32_t)(((smBaseV + (uint32_t)(L::KV_OFF + 5 * Q_B + kvA * VT_SLAB)) >> 4) & 0x3fffu);
  const uint32_t vdB  = (uint32_t)(((smBaseV + (uint32_t)(L::KV_OFF + 5 * Q_B + kvB * VT_SLAB)) >> 4) & 0x3fffu);
  const int ql = warp * 16 + g;
  uint8_t* Ys8 = smem + L::Q_OFF + (2 * wg) * Q_B + warp * 768;

  barWait(qFull, 0);

  constexpr bool AHEAD = B8 && LF_TOKW8_NEXT6;
  uint32_t raw[4], raw2[4];
  auto loadRaw = [&](int bs, uint32_t ph) __attribute__((always_inline)) {
    barWait(bFull + bs, ph);
    const uint32_t off = (uint32_t)bs * 4096u;
#if LF_TOK_BIAS_HOIST
    ldsm4x(raw, bA0 + off);
    ldsm4x(raw2, bA1 + off);
#else
    const uint32_t row = smBaseV + off + brow * 64;
    ldsm4x(raw, row + ((bkb ^ ((brow >> 1) & 3)) << 4));
    ldsm4x(raw2, row + (((2 + bkb) ^ ((brow >> 1) & 3)) << 4));
#endif
  };
  auto loadBiasVT = [&](int bs, uint32_t bph, int t, auto& S, auto keysTag, auto lastTag, bool relB) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value, LAST_M = decltype(lastTag)::value;
    if constexpr (!AHEAD) barWait(bFull + bs, bph);
    if constexpr (B8) {
      const uint32_t bS = smBaseV + (uint32_t)bs * 4096u;
      auto load16 = [&](int nb0) __attribute__((always_inline)) {
        uint32_t r4[4];
        if constexpr (AHEAD) {
#pragma unroll
          for (int i = 0; i < 4; ++i) r4[i] = nb0 == 0 ? raw[i] : raw2[i];
        } else {
#if LF_TOK_BIAS_HOIST
          ldsm4x(r4, (nb0 == 0 ? bA0 : bA1) + (uint32_t)bs * 4096u);
#else
          ldsm4x(r4, bS + brow * 64 + ((((nb0 >> 1) + bkb) ^ ((brow >> 1) & 3)) << 4));
#endif
        }
        tokDecB8Pair(r4[0], S[2 * nb0 + 0], S[2 * nb0 + 2]);
        tokDecB8Pair(r4[1], S[2 * nb0 + 1], S[2 * nb0 + 3]);
        if (nb0 + 2 < keys / 8) {
          tokDecB8Pair(r4[2], S[2 * nb0 + 4], S[2 * nb0 + 6]);
          tokDecB8Pair(r4[3], S[2 * nb0 + 5], S[2 * nb0 + 7]);
        }
      };
      load16(0);
      if constexpr (keys > 32) load16(4);
    } else {
      const uint32_t bS = smBaseV + (uint32_t)bs * BIAS_B;
#pragma unroll
      for (int nb = 0; nb < keys / 8; nb += 2) {
        uint32_t r4[4]; ldsm4x(r4, bS + brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4));
        S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
      }
    }
    if (relB) {
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      __syncwarp();
      if (lane == 0) barArrive(bEmpty + bs);
    }
    if constexpr (LAST_M == 1) {
#pragma unroll
      for (int nb = keys / 8 - 2; nb < keys / 8; ++nb) {
        const int jg = t * BK + nb * 8 + tig * 2;
        if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
        if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
      }
    }
  };
  auto runQK8 = [&](uint32_t q64, uint32_t k64, uint32_t kSD, auto& S, auto keysTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value;
    fenceR(S); wgFence();
    const uint32_t k64Lo = k64 + kSD;
    const uint64_t dk0 = D64_HI | (uint64_t)k64Lo, dk1 = D64_HI | (uint64_t)(k64Lo + 2u);
    const uint64_t qd0 = D64_HI | (uint64_t)q64,   qd1 = D64_HI | (uint64_t)(q64 + 2u);
    if constexpr (keys == 16)      { mmaS8Tail_SS(S, qd0, dk0); mmaS8Tail_SS(S, qd1, dk1); }
    else if constexpr (keys == 32) { mmaS8Half_SS(S, qd0, dk0); mmaS8Half_SS(S, qd1, dk1); }
    else if constexpr (keys == 48) { mmaS8_48_SS(S, qd0, dk0);  mmaS8_48_SS(S, qd1, dk1); }
    else                           { mmaS8_SS(S, qd0, dk0);     mmaS8_SS(S, qd1, dk1); }
    wgCommit();
  };
  auto runSoftPVVT = [&](uint32_t vLo, auto& S, uint32_t (&acc)[14], __half2& peaks, __half2& threshold, uint32_t& bFold,
                         auto keysTag, auto firstTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value, FIRST_M = decltype(firstTag)::value;
    __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
    for (int nb = 1; nb < keys / 8; ++nb) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
    if (FIRST_M || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
      __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
      both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1)); both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
      const float2 sf = __half22float2(both);
      const __half2 uTile = __halves2half2(__float2half_ru(ceilf(sf.x) - p.pv8Shift), __float2half_ru(ceilf(sf.y) - p.pv8Shift));
      const __half2 uNew = FIRST_M ? uTile : __hmax2_nan(peaks, uTile);
      const float2 uf = __half22float2(uNew); const __half2 kLow = __float2half2_rn(-2048.f);
      if constexpr (!FIRST_M) {
        uint32_t sc;
        asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc) : "r"(asU32(__hsub2(__hmax2(peaks, kLow), __hmax2(uNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
        asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
        const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
        const __half2 c0h = __low2half2(sch), c1h = __high2half2(sch);
#pragma unroll
        for (int et = 0; et < 7; ++et) { acc[2 * et] = asU32(__hmul2(asH2(acc[2 * et]), c0h)); acc[2 * et + 1] = asU32(__hmul2(asH2(acc[2 * et + 1]), c1h)); }
      }
      threshold = __halves2half2(__float2half_rd(uf.x + (PV8_E5 ? 22.5f : 14.5f)), __float2half_rd(uf.y + (PV8_E5 ? 22.5f : 14.5f)));
      asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(bFold) : "r"(asU32(__hmax2(uNew, kLow))), "r"(PV8_E5 ? 0x80048004u : 0x80088008u));
      peaks = uNew;
    }
    const uint32_t b0 = asU32(__low2half2(asH2(bFold))), b1 = asU32(__high2half2(asH2(bFold)));
    auto pk4 = [&](uint32_t lo, uint32_t hi, uint32_t b) __attribute__((always_inline)) {
      if constexpr (PV8_E5) return ex2_e5m2_pack4(lo, hi, b);
      else                  return ex2_e4m3_pack4(lo, hi, b);
    };
    uint32_t p8[8];
    p8[0] = pk4(S[0], S[2], b0); p8[1] = pk4(S[1], S[3], b1);
    if constexpr (keys >= 32) { p8[2] = pk4(S[4], S[6], b0); p8[3] = pk4(S[5], S[7], b1); }
    else { p8[2] = 0u; p8[3] = 0u; }
    if constexpr (keys == 64) {
      p8[4] = pk4(S[8], S[10], b0);  p8[5] = pk4(S[9], S[11], b1);
      p8[6] = pk4(S[12], S[14], b0); p8[7] = pk4(S[13], S[15], b1);
    } else if constexpr (keys == 48) {
      p8[4] = pk4(S[8], S[10], b0); p8[5] = pk4(S[9], S[11], b1);
      p8[6] = 0u; p8[7] = 0u;
    } else { p8[4] = 0u; p8[5] = 0u; p8[6] = 0u; p8[7] = 0u; }
    fenceR14(acc); fenceR(p8); wgFence();
    if constexpr (PV8_E5) {
      mmaO56_E5E4(acc, p8 + 0, DVT_HI | (uint64_t)vLo);
      if constexpr (keys > 32) mmaO56_E5E4(acc, p8 + 4, DVT_HI | (uint64_t)(vLo + 16u));
    } else {
      mmaO56_E8(acc, p8 + 0, DVT_HI | (uint64_t)vLo);
      if constexpr (keys > 32) mmaO56_E8(acc, p8 + 4, DVT_HI | (uint64_t)(vLo + 16u));
    }
    wgCommit();
  };

  uint32_t acc0[14] = {0}, acc1[14] = {0};
  __half2 peaks0 = __float2half2_rn(-INFINITY), thresh0{}; uint32_t bFold0 = 0u;
  __half2 peaks1 = __float2half2_rn(-INFINITY), thresh1{}; uint32_t bFold1 = 0u;
  int cks = 0; uint32_t ckph = 0;
  auto loadFirst = [&](int t) __attribute__((always_inline)) {
    loadRaw(isSpill ? bjA : (t & 1) * 3 + bjA, isSpill ? (t & 1) : ((t >> 1) & 1));
  };
  auto doStep = [&](int t, auto keysTag, auto firstTag, auto lastTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value;
    const uint32_t kSD = (uint32_t)cks * KV_D;
    const int bsA = isSpill ? bjA : ((t & 1) * 3 + bjA);
    const uint32_t bph = isSpill ? (uint32_t)(t & 1) : (uint32_t)((t >> 1) & 1);
    uint32_t S[keys / 4];
    barWait(kvFull + cks, ckph);
    loadBiasVT(bsA, bph, t, S, keysTag, lastTag, !sameQ);
    runQK8(q64A, k64A, kSD, S, keysTag);
    wgWait0(); fenceR(S);
    runSoftPVVT(vdA + kSD, S, acc0, peaks0, thresh0, bFold0, keysTag, firstTag);
    if constexpr (AHEAD) {
      if (hasB) {
        // For sameQ the first use holds the tile (relB=false). Only the second use releases it.
        if (!sameQ || LF_TOKW8_NEXT6 < 2) loadRaw(sameQ ? bsA : (t & 1) * 3 + 1, bph);
      } else if (!decltype(lastTag)::value) loadFirst(t + 1);
    }
    wgWait0(); fenceR14(acc0);
    if (hasB) {
      loadBiasVT(sameQ ? bsA : ((t & 1) * 3 + 1), bph, t, S, keysTag, lastTag, true);
      runQK8(q64B, k64B, kSD, S, keysTag);
      wgWait0(); fenceR(S);
      runSoftPVVT(vdB + kSD, S, acc1, peaks1, thresh1, bFold1, keysTag, firstTag);
      if constexpr (AHEAD && !decltype(lastTag)::value) loadFirst(t + 1);
      wgWait0(); fenceR14(acc1);
    }
    if (lane == 0) barArrive(kvEmpty + cks);
    if (++cks == NKV) { cks = 0; ckph ^= 1u; }
  };
  if constexpr (AHEAD) loadFirst(0);
  doStep(0, std::integral_constant<int, 64>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{});
#pragma unroll 1
  for (int t = 1; t < tiles - 1; ++t)
    doStep(t, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
  doStep(tiles - 1, std::integral_constant<int, LW>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});

  asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
  auto writeOut = [&](int outRow, int qOff, const half* Gs, const uint32_t (&acc)[14], __half2 peaks) __attribute__((always_inline)) {
    const int i0 = qOff + ql, i1 = i0 + 8;
    uint32_t ovf0 = 0u, ovf1 = 0u;
#pragma unroll
    for (int j = 0; j < 7; ++j) {
      ovf0 |= ((acc[2 * j]     & 0x7c007c00u) + 0x04000400u);
      ovf1 |= ((acc[2 * j + 1] & 0x7c007c00u) + 0x04000400u);
    }
    const float l0 = __low2float(asH2(acc[0])), l1 = __low2float(asH2(acc[1]));
    if (((i0 < n) && ((ovf0 & 0x80008000u) || !isfinite(l0) || l0 <= 0.f)) ||
        ((i1 < n) && ((ovf1 & 0x80008000u) || !isfinite(l1) || l1 <= 0.f))) {
      if (p.pvOvf) atomicExch(p.pvOvf, 1u);
    }
    tokCheckApproxOvf<true>(peaks, l0, l1, i0, i1, n, p.pvOvf);
    const float scV = p.e8 * 0.125f * p.vtScale;
    const float inv0 = scV / l0, inv1 = scV / l1;
    if (B8 && p.g8) {
      const __half2 inv0h = __float2half2_rn(inv0), inv1h = __float2half2_rn(inv1);
      tokCheckHalfInv(inv0h, inv1h, i0, i1, n, p.pvOvf);
      const uint8_t* Gs8 = reinterpret_cast<const uint8_t*>(Gs);
#pragma unroll
      for (int et = 0; et < 6; ++et) {
        const int e = et * 8 + tig * 2;
        const __half2 sA = tokDecG8H2(*reinterpret_cast<const uint16_t*>(Gs8 + ql * D + e));
        const __half2 sB = tokDecG8H2(*reinterpret_cast<const uint16_t*>(Gs8 + (ql + 8) * D + e));
        *reinterpret_cast<uint16_t*>(Ys8 + g * D + e) = tokPackE8H2(__hmul2(__hmul2(asH2(acc[2 + 2 * et]), inv0h), sA));
        *reinterpret_cast<uint16_t*>(Ys8 + (g + 8) * D + e) = tokPackE8H2(__hmul2(__hmul2(asH2(acc[2 + 2 * et + 1]), inv1h), sB));
      }
    } else     if (p.halfEpi) {
      const __half2 inv0h = __float2half2_rn(inv0), inv1h = __float2half2_rn(inv1);
      tokCheckHalfInv(inv0h, inv1h, i0, i1, n, p.pvOvf);
#pragma unroll
      for (int et = 0; et < 6; ++et) {
        const int e = et * 8 + tig * 2;
        const __half2 gA = *reinterpret_cast<const half2*>(Gs + ql * D + e);
        const __half2 gB = *reinterpret_cast<const half2*>(Gs + (ql + 8) * D + e);
        *reinterpret_cast<uint16_t*>(Ys8 + g * D + e) = tokPackE8H2(__hmul2(__hmul2(asH2(acc[2 + 2 * et]), inv0h), tokSigH2(gA)));
        *reinterpret_cast<uint16_t*>(Ys8 + (g + 8) * D + e) = tokPackE8H2(__hmul2(__hmul2(asH2(acc[2 + 2 * et + 1]), inv1h), tokSigH2(gB)));
      }
    } else {
#pragma unroll
      for (int et = 0; et < 6; ++et) {
        const int e = et * 8 + tig * 2;
        const float2 a = __half22float2(*reinterpret_cast<const half2*>(Gs + ql * D + e));
        const float2 b = __half22float2(*reinterpret_cast<const half2*>(Gs + (ql + 8) * D + e));
        const float2 p0 = __half22float2(asH2(acc[2 + 2 * et]));
        const float2 p1 = __half22float2(asH2(acc[2 + 2 * et + 1]));
        auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
        *reinterpret_cast<uint16_t*>(Ys8 + g * D + e) = pack_e4m3x2(p0.x * inv0 * sg(a.x), p0.y * inv0 * sg(a.y));
        *reinterpret_cast<uint16_t*>(Ys8 + (g + 8) * D + e) = pack_e4m3x2(p1.x * inv1 * sg(b.x), p1.y * inv1 * sg(b.y));
      }
    }
    __syncwarp();
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int uu = kk * 32 + lane, r = uu / 3, c0 = (uu % 3) * 16, i = qOff + warp * 16 + r;
      if (uu < 48 && i < n)
        *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)outRow * p.outRowStride + (size_t)i * p.outPosStride + h * D + c0) =
            *reinterpret_cast<const uint4*>(Ys8 + r * D + c0);
    }
    __syncwarp();
  };
  const int gs0 = cks;
  const int gs1 = (cks + 1 == NKV) ? 0 : (cks + 1);
  barWait(g0Full, 0);
  writeOut(sA, qA * BQ, reinterpret_cast<const half*>(smem + L::KV_OFF + (uint32_t)gs0 * L::KV_SLOT + wg * KV_B), acc0, peaks0);
  if (hasB) {
    barWait(g1Full, 0);
    writeOut(sB, qB * BQ, reinterpret_cast<const half*>(smem + L::KV_OFF + (uint32_t)gs1 * L::KV_SLOT + wg * KV_B), acc1, peaks1);
  }
#endif
}
#else
;
#endif
inline CUtensorMap map3(CUtensorMapDataType t, const void* ptr, std::array<uint64_t, 3> dims, std::array<uint64_t, 2> strides,
                        std::array<uint32_t, 3> box, CUtensorMapSwizzle sw, CUtensorMapL2promotion l2p) {
  CUtensorMap m;
  const cuuint32_t es[3] = { 1, 1, 1 };
  const CUresult r = tc5a::encoder()(&m, t, 3, const_cast<void*>(ptr), dims.data(), strides.data(), box.data(), es,
                                     CU_TENSOR_MAP_INTERLEAVE_NONE, sw, l2p, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) { fprintf(stderr, "tokw8: a tensor map failed (%d)\n", (int)r); exit(1); }
  return m;
}
template <class F> inline void byLast(int last, F&& f) {
  if (last <= 16)      f(std::integral_constant<int, 16>{});
  else if (last <= 32) f(std::integral_constant<int, 32>{});
  else if (last <= 48) f(std::integral_constant<int, 48>{});
  else                 f(std::integral_constant<int, 64>{});
}
template <class L, class K> inline void go(K kernel, bool& ready, unsigned grid, const Params& p) {
  if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L::BYTES)); ready = true; }
  pdlLaunch(kernel, dim3(grid), dim3(L::THREADS), (size_t)L::BYTES, p);
}
void launch(const Job& j, int sms, cudaStream_t stream, bool usePdl) {
  gStream = stream; gPdl = usePdl;
  constexpr int heads = 16, rows = 5, W = heads * D;
  const int n = j.n, QT = (n + 63) / 64, last = (n - 1) % 64 + 1;
  if (!takesTokens(n, sms) || (j.stride8 & 63) || j.stride8 < n) { fprintf(stderr, "tokw8: %d tokens on %d SMs\n", n, sms); exit(1); }
#ifndef LF_TOKW8_L2
#define LF_TOKW8_L2 0
#endif
#if LF_TOKW8_L2
  // Match WARP C334 for the byte maps. takesTokens already checks the SM count.
  const auto l2 = (n <= 832 || (n > 896 && n <= 1024)) ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B : CU_TENSOR_MAP_L2_PROMOTION_NONE;
#else
  const auto l2 = n <= 1024 ? CU_TENSOR_MAP_L2_PROMOTION_L2_256B : CU_TENSOR_MAP_L2_PROMOTION_NONE;
#endif
  Params p{};
  const uint64_t un = (uint64_t)n, pitch = 4 * W, s8 = (uint64_t)j.stride8, nT = (uint64_t)QT;
  p.mq32 = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, j.qk8, { 2048, un, rows }, { 2048, un * 2048 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_64B, l2);
  p.mb   = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, j.bias8, { s8, un, heads }, { s8, un * s8 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_64B, l2);
  p.mg   = map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, j.qkvg, { pitch, un, rows }, { pitch * 2, un * pitch * 2 }, { D, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE, l2);
  if (j.g8) { p.mg = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, j.g8, { W, un, rows }, { W, un * W }, { D, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE, l2); p.g8 = 1; }
#if LF_TOKW8_V16
  p.mvt = map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, j.vt8, { W, un, rows }, { W * 2, un * W * 2 }, { D, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, l2);
#else
  p.mvt  = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, j.vt8, { 128, nT * 24, rows * heads }, { 128, nT * VT_RAW }, { 128, 24, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE, l2);
#endif
  p.out = reinterpret_cast<half*>(j.out); p.outRowStride = (size_t)n * W; p.outPosStride = W;
  p.n = n; p.heads = heads; p.rows = rows; p.e8 = j.e8; p.vtScale = j.vtScale; p.pv8Shift = 9.f;
  p.biasPre = j.biasPre; p.halfEpi = true; p.pvOvf = j.pvOvf;
  constexpr bool E5 = LF_TOKW8_E5 != 0;
  // The pair/triple schedule covers the entire range, including QT=10,11,17..19.
#if !LF_TOKW8_V16
  if (QT <= 11) {
    byLast(last, [&](auto lw) { static LF_TLS bool r = false; go<Lay7WgVT>(tok90_7wg600_pv8tK<true, 100 + decltype(lw)::value, true, E5>, r, 128u, p); });
  } else if (QT == 19 || QT == 17 || QT == 18) {
    p.items = QT == 19 ? 132 : 128;
    if (QT == 19) byLast(last, [&](auto lw) { static LF_TLS bool r = false; go<Lay6Wg2qVT>(tok90_6wg2q_pv8tK<100 + decltype(lw)::value, E5>, r, 132u, p); });
    else          byLast(last, [&](auto lw) { static LF_TLS bool r = false; go<Lay6Wg2qVT>(tok90_6wg2q_pv8tK<200 + decltype(lw)::value, E5>, r, 128u, p); });
  } else
#endif
  {
    const bool w4 = QT <= 16, pairs = w4 || QT == 16;
    const int nPair = pairs ? (QT + 1) / 2 : (3 - QT % 3) % 3;
    p.items = heads * (pairs ? nPair : (QT - 2 * nPair) / 3 + nPair);
    using L = Lay5s3qVT<true>;
    if (w4) byLast(last, [&](auto lw) { static LF_TLS bool r = false; go<L>(tok90_5s3q_pv8tK<true, 100 + decltype(lw)::value, true, true, E5>, r, (unsigned)p.items, p); });
    else    byLast(last, [&](auto lw) { static LF_TLS bool r = false; go<L>(tok90_5s3q_pv8tK<true, 100 + decltype(lw)::value, false, true, E5>, r, (unsigned)p.items, p); });
  }
}
}  // namespace tokw8
#endif
