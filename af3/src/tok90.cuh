// tok90.cuh - the diffusion transformer's token attention (48-wide heads, a sample a batch row) on Hopper (sm_90a): flash90.cuh's
// arithmetic - f16 scores seeded from the pair bias, the speculative softmax in f16 pairs, f32 row sums, O in
// f32 under the gate - for a grid whose rows are few (the samples) where flash90's are many.
//
// A block: one sample, one head, R query tiles of 64 SHARING the K and V tiles (flash90's rows share the bias tile; here every
// warpgroup has a bias tile of its own). The two-query single-item schedule uses one SW128 box for K/V.
// Other layouts split the 48 channels as 32 + 16 channels (64B + 32B swizzles): 2 joint K/V transfers on
// the single-item grid or 4 loads on the persistent grid, Q K^T in three k-steps (two on desc64, one on desc32), P V in four m64n32k16 + four m64n16k16,
// and the row sum l in f32 ALU registers overlapped with P V (no mmaL or ONES buffer), freeing SMEM for NST = 4 stages.
#pragma once
#include "flash90.cuh"

namespace tk90 {
using namespace fl90;
constexpr int D = 48, PL = BK * 16 * 2, PL32 = BK * 32 * 2, KV_B = 3 * PL;  // 32-ch plane 4 KB + 16-ch plane 2 KB = 6 KB
template <int R, int NST, bool QKV = false, bool SINGLE = false> struct Lay {
  // TMA transfers 96 bytes per row even when the shared stride is 128.
  static constexpr bool wide = SINGLE && R == 2 && !QKV;
  static constexpr int PAYLOAD = R * BIAS_B + 2 * KV_B;
  static constexpr int STAGE = wide ? R * BIAS_B + 2 * BK * 128 : PAYLOAD;
  // A single-item consumer loads Q into registers, then reuses that
  // 6 KiB plane for the gate and finally for its own output rows.
  static constexpr int QSTR = (QKV || SINGLE ? 1 : 2) * KV_B;
  static constexpr int QG = R * QSTR;
  static constexpr int QGS = NST * STAGE, YS = QGS + (SINGLE ? 0 : 2 * QG);
  static constexpr int BARS = YS + (SINGLE ? QG : R * BQ * D * 2);
  static constexpr int BYTES = BARS + (2 * NST + 4 + (R == 2 && !QKV ? NST : 0)) * 8;
  static constexpr int THREADS = R * 128 + (SINGLE && R == 2 ? 128 : 32);
};

// NEON X115. One 48-channel transfer per operand and one FP32
// accumulator instruction per 16 keys. Only the shared stride is padded.
#if LF_FL90
FL90_DEVI uint64_t desc128Tok(uint32_t a) {
  return ((uint64_t)1 << 62) | ((uint64_t)(1024 >> 4) << 32) | ((a >> 4) & 0x3fffu);
}
FL90_DEVI void mmaO48_F(float (&o0)[16], float (&o1)[8], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.f16.f16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%24,%25,%26,%27}, %28, 1, 1, 1, 1;\n"
               : "+f"(o0[0]), "+f"(o0[1]), "+f"(o0[2]), "+f"(o0[3]), "+f"(o0[4]), "+f"(o0[5]), "+f"(o0[6]), "+f"(o0[7]),
                 "+f"(o0[8]), "+f"(o0[9]), "+f"(o0[10]), "+f"(o0[11]), "+f"(o0[12]), "+f"(o0[13]), "+f"(o0[14]), "+f"(o0[15]),
                 "+f"(o1[0]), "+f"(o1[1]), "+f"(o1[2]), "+f"(o1[3]), "+f"(o1[4]), "+f"(o1[5]), "+f"(o1[6]), "+f"(o1[7])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
#endif

struct Params {
  CUtensorMap mq32;          // qkvg f16 [rows][n][4W]: box {32, 64, 1}, 64B swizzle (channels 0..31 of K or V)
  CUtensorMap mq;            // qkvg f16 [rows][n][4W]: box {16, 64, 1}, 32B swizzle (channels 32..47 of K or V)
  CUtensorMap mb;            // bias f16 [heads][n][stride]: box {64, 64, 1}, 128B swizzle
  CUtensorMap mg;            // qkvg again, box {48, 64, 1} unswizzled: an item's q and gate tiles
  half* out; const float* qBias;
  size_t outRowStride, outPosStride;
  int n, heads, rows, items; float scale;
  bool linear, earlyBias;
  float e8;                  // > 0: the output e4m3 at that scale, a byte an element (the FP8 output projection's operand)
};
// (set around a call by the caller that wants e4m3 out; RAN says the kernel took it)
inline LF_TLS float TOK90_E8 = 0.f;
inline LF_TLS uint8_t* vtInput = nullptr;
inline LF_TLS bool vtBiasReady = false;
inline LF_TLS uint8_t* vtQK = nullptr;
inline LF_TLS bool linearPV = false;
inline LF_TLS bool TOK90_RAN = false;

#if LF_FL90
#ifdef LF_AF3_RING
// Adapted from WARP #207. For x <= 8 the encoded lanes are at most 1780, so
// shifting the packed word by four cannot carry between lanes.
FL90_DEVI uint32_t expTokenPacked(uint32_t x) {
  uint32_t z, t;
  asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(z) : "r"(x), "r"(0x00400040u), "r"(0x04f404f4u));
  asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(t) : "r"(z));
  return t;
}
#endif
FL90_DEVI void wgWait1() { asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); }
FL90_DEVI uint16_t pack_e4m3x2(float a, float b) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(b), "f"(a));
  return r;
}
#endif

// (E8: the output e4m3 at p.e8 - a template parameter: tested at run time it cost every launch)
template <int R, int NST, int MB, bool E8 = false, bool QKV = false, bool PIPE = false, int LAST_K = BK, bool SAMPLES_FIRST = false, bool Early = false>
__global__ void __launch_bounds__(R * 128 + (R == 2 && MB == 2 ? 128 : 32), MB) tok90K(const __grid_constant__ Params p) {
#if LF_FL90
#ifdef LF_AF3_DIFF_PDL
  if constexpr (Early) diffpdl::depend();
#endif
  // In the long two-query schedule, let QK and softmax proceed once
  // bias and K land. Keep one empty barrier for the entire stage so
  // neither query group can lose V before its final PV completes.
  constexpr bool SPLIT_V = R == 2 && SAMPLES_FIRST && !PIPE && !QKV;
  constexpr bool SHORT_K = LAST_K < BK;
  constexpr bool paired = R == 2 && MB == 2;
  constexpr bool SINGLE = MB == 4 || paired;
  static_assert(!SINGLE || !SPLIT_V);
  using L = Lay<R, NST, QKV, SINGLE>;
  static_assert(L::THREADS == R * 128 + (R == 2 && MB == 2 ? 128 : 32));
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* empty = full + NST;
  uint64_t* vFull = empty + NST;
  uint64_t* qFull = vFull + (SPLIT_V ? NST : 0);
  uint64_t* qEmpty = qFull + 2;
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31, n = p.n;
  const int QT = (n + BQ - 1) / BQ, QGN = (QT + R - 1) / R;
  const int tiles = (n + BK - 1) / BK, Wd = p.heads * D;
  // A pair with no second query tile needs just four empty-barrier
  // arrivals. Its second consumer exits after shared initialization.
  static_assert(!paired || PIPE);
  constexpr bool headsFirst = paired && !SAMPLES_FIRST;
  const int group = headsFirst ? blockIdx.z : SAMPLES_FIRST ? blockIdx.y : blockIdx.x;
  const int live = paired && (group * 2 + 1) * BQ >= n ? 1 : R;
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 4 * live); }
    if constexpr (SPLIT_V) for (int s = 0; s < NST; ++s) barInit(vFull + s, 1);
    for (int s = 0; s < 2; ++s) { barInit(qFull + s, 1); barInit(qEmpty + s, 4 * live); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if (paired && wg == 1 && live == 1) return;
  // Group the five samples of a query tile so they fetch the same
  // bias together. Keep adjacent query groups on the same head for K/V.
  auto locate = [&](int item, int& qg0, int& h, int& row) {
    if constexpr (SINGLE) {
      qg0 = group * R;
      h = headsFirst ? blockIdx.x : SAMPLES_FIRST ? blockIdx.z : blockIdx.y;
      row = headsFirst ? blockIdx.y : SAMPLES_FIRST ? blockIdx.x : blockIdx.z;
    } else if constexpr (SAMPLES_FIRST) {
      const int group = item / 5;
      qg0 = (group % QGN) * R;
      h = group / QGN;
      row = item % 5;
    } else {
      const int rest = item / QGN;
      qg0 = (item % QGN) * R;
      h = rest % p.heads;
      row = rest / p.heads;
    }
  };
  if (wg == R) {                          // ---- the loads
    // Two resident blocks, 80 registers per thread on average.
    // The full loader group gives each consumer 24 more (32 + 104 + 104).
    if constexpr (paired) asm volatile("setmaxnreg.dec.sync.aligned.u32 32;" ::: "memory");
    if (tid == R * 128) {
      uint32_t u = 0, k = 0;
      auto issueQG = [&](int item, uint32_t kk) {
        int qg0, h, row;
        locate(item, qg0, h, row);
        if (kk >= 2) barWait(qEmpty + (kk & 1), ((kk >> 1) - 1) & 1);
        const uint32_t qg = su(smem) + L::QGS + (kk & 1) * L::QG;
        // Single-item blocks reuse the second Q slot's barrier for the gate.
        // Only Q must be ready before starting the first score tile.
        barExpect(qFull + (kk & 1), live * (QKV || SINGLE ? 1 : 2) * KV_B);
        if constexpr (SINGLE && !QKV) barExpect(qFull + 1, live * KV_B);
#pragma unroll
        for (int r = 0; r < R; ++r) if (r < live) {
          tma3(qg + r * L::QSTR, &p.mg, qFull + (kk & 1), h * D, (qg0 + r) * BQ, row);
          if constexpr (!QKV && !SINGLE) tma3(qg + r * 2 * KV_B + KV_B, &p.mg, qFull + (kk & 1), 3 * Wd + h * D, (qg0 + r) * BQ, row);
        }
      };
      if ((int)blockIdx.x < p.items) issueQG(blockIdx.x, 0);
      for (int item = blockIdx.x; item < p.items; item += gridDim.x, ++k) {
        int qg0, h, row;
        locate(item, qg0, h, row);
        if (!SINGLE && item + (int)gridDim.x < p.items) issueQG(item + gridDim.x, k + 1);
        // Only live consumers count toward qEmpty. A paired block
        // issues its gates before the last tile, a lone query after it.
        auto issueGate = [&] {
          barWait(qEmpty, 0);
#pragma unroll
          for (int r = 0; r < R; ++r) if (r < live)
            tma3(su(smem) + L::QGS + r * KV_B, &p.mg, qFull + 1, 3 * Wd + h * D, (qg0 + r) * BQ, row);
        };
        for (int t = 0; t < tiles; ++t, ++u) {
          const int s = u % NST;
          if (u >= NST) barWait(empty + s, ((u / NST) - 1) & 1);
          const uint32_t st = su(smem) + s * L::STAGE;
          uint64_t* vReady = (SPLIT_V ? vFull : full) + s;
          barExpect(full + s, L::PAYLOAD - (R - live) * BIAS_B - (SPLIT_V ? KV_B : 0));
          if constexpr (SPLIT_V) barExpect(vReady, KV_B);
          auto loadBias = [&] {
#pragma unroll
            for (int r = 0; r < R; ++r) if (r < live)
              tma3(st + r * BIAS_B, &p.mb, full + s, t * BK, (qg0 + r) * BQ, h);
          };
          const uint32_t kv = st + R * BIAS_B;
          if constexpr (SINGLE) {
            // One box per channel plane. Axis 2 walks from K to V.
            auto bothPlanes = [&](uint32_t dst, const CUtensorMap* map, int col) {
              asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes "
                           "[%0], [%1, {%3, %4, %5, %6}], [%2];"
                           :: "r"(dst), "l"(map), "r"(su(full + s)), "r"(col), "r"(t * BK), "r"(1), "r"(row) : "memory");
            };
            bothPlanes(kv, &p.mq32, h * D);
            loadBias();
            if constexpr (!L::wide) bothPlanes(kv + 2 * PL32, &p.mq, h * D + 32);
          } else {
            auto loadK = [&] {
              tma3(kv, &p.mq32, full + s, Wd + h * D, t * BK, row);
              tma3(kv + PL32, &p.mq, full + s, Wd + h * D + 32, t * BK, row);
            };
            if constexpr (SPLIT_V) loadK();
            loadBias();
            if constexpr (!SPLIT_V) loadK();
            tma3(kv + KV_B, &p.mq32, vReady, 2 * Wd + h * D, t * BK, row);
            tma3(kv + KV_B + PL32, &p.mq, vReady, 2 * Wd + h * D + 32, t * BK, row);
          }
          if constexpr (paired && !QKV) {
            if (t == max(0, tiles - 2)) issueGate();
          }
        }
        if constexpr (SINGLE && !paired && !QKV) issueGate();
        if constexpr (SINGLE) break;
      }
    }
    return;
  }
  // ---- query tile wg's softmax: this thread rows g and g + 8 of the warp's 16 queries, columns 2 tig (+1) of each 8-key block
  if constexpr (paired) asm volatile("setmaxnreg.inc.sync.aligned.u32 104;" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  half* Ys = reinterpret_cast<half*>(smem + L::YS) + (size_t)(wg * 4 + warp) * 16 * D;
  uint32_t u = 0, k = 0;
  for (int item = blockIdx.x; item < p.items; item += gridDim.x, ++k) {
    int qg0, h, row;
    locate(item, qg0, h, row);
    const int q0 = (qg0 + wg) * BQ;
    barWait(qFull + (k & 1), (k >> 1) & 1);
    const half* Qs = reinterpret_cast<const half*>(smem + L::QGS + (k & 1) * L::QG + wg * L::QSTR);
    const int ql = warp * 16 + g;
    // On the overlapped short grid, one matrix load gives both rows
    // and both channel pairs in the order required by register QK.
    constexpr bool shortGrid = Early && (LAST_K == 16 || LAST_K == 64);
    auto scaleQ = [&](uint32_t pair, int e) -> uint32_t {
      float2 f = __half22float2(asH2(pair));
      if (p.qBias) { f.x += p.qBias[h * D + e]; f.y += p.qBias[h * D + e + 1]; }
      return pack2(f.x * qs, f.y * qs);
    };
    uint32_t qa[3][4];
#pragma unroll
    for (int ks = 0; ks < 3; ++ks) {
      const int e = ks * 16 + tig * 2;
      if constexpr (shortGrid) {
        ldsm4x(qa[ks], su(Qs) + brow * D * 2 + ks * 32 + bkb * 16);
#pragma unroll
        for (int j = 0; j < 4; ++j) qa[ks][j] = scaleQ(qa[ks][j], e + (j >> 1) * 8);
      } else {
        auto q2 = [&](int r, int col) {
          return scaleQ(*reinterpret_cast<const uint32_t*>(Qs + r * D + col), col);
        };
        qa[ks][0] = q2(ql, e); qa[ks][1] = q2(ql + 8, e); qa[ks][2] = q2(ql, e + 8); qa[ks][3] = q2(ql + 8, e + 8);
      }
    }
    if constexpr (SINGLE && !QKV) {
      // Publish every Q read before the producer can overwrite it via TMA.
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      __syncwarp();
      if (lane == 0) barArrive(qEmpty);
    }
    uint32_t ga[6], gb[6];
    const half* gate = SINGLE ? Qs : Qs + BQ * D;
    auto loadGate = [&] {
#pragma unroll
      for (int et = 0; et < 6; ++et) {
        const int e = et * 8 + tig * 2;
        ga[et] = QKV ? 0u : *reinterpret_cast<const uint32_t*>(gate + ql * D + e);
        gb[et] = QKV ? 0u : *reinterpret_cast<const uint32_t*>(gate + (ql + 8) * D + e);
      }
    };
    if constexpr (!SINGLE) loadGate();
    if (!SINGLE && lane == 0) barArrive(qEmpty + (k & 1));
    float o0[16], o1[8];
#pragma unroll
    for (int i = 0; i < 16; ++i) o0[i] = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) o1[i] = 0.f;
    float l0 = 0.f, l1 = 0.f;
    __half2 running = __float2half2_rn(-INFINITY), limit{};

    auto loadAndQK = [&](auto& S, uint32_t st, int t) {
      constexpr int keys = sizeof(S) / sizeof(uint32_t) * 4;
      const uint32_t bS = st + wg * BIAS_B, kS = st + R * BIAS_B;
#pragma unroll
      for (int nb = 0; nb < keys / 8; nb += 2) {
        uint32_t r4[4];
        ldsm4x(r4, bS + brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4));
        S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
      }
      if (keys < BK || (!SHORT_K && t == tiles - 1)) {                 // keys past n: -inf
#pragma unroll
        for (int nb = keys == 48 ? 4 : 0; nb < keys / 8; ++nb) {
          const int jg = t * BK + nb * 8 + tig * 2;
          if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
          if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
        }
      }
      fenceR(S);
      wgFence();
      const uint64_t dk0 = L::wide ? desc128Tok(kS) : desc64(kS);
      const uint64_t dk1 = dk0 + 2;
      const uint64_t dk2 = L::wide ? dk0 + 4 : desc32(kS + (SINGLE ? 2 * PL32 : PL32));
      if constexpr (keys == 16) {
        mmaSTail(S, qa[0], dk0);
        mmaSTail(S, qa[1], dk1);
        mmaSTail(S, qa[2], dk2);
      } else if constexpr (keys == 32) {
        mmaSHalf(S, qa[0], dk0);
        mmaSHalf(S, qa[1], dk1);
        mmaSHalf(S, qa[2], dk2);
      } else if constexpr (keys == 48) {
        mmaS48(S, qa[0], dk0);
        mmaS48(S, qa[1], dk1);
        mmaS48(S, qa[2], dk2);
      } else {
        mmaS(S, qa[0], dk0);
        mmaS(S, qa[1], dk1);
        mmaS(S, qa[2], dk2);
      }
      wgCommit();
    };
    auto softmaxAndScale = [&](auto& S, int t) {
      constexpr int keys = sizeof(S) / sizeof(uint32_t) * 4;
      fenceR(S);
      __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
      for (int nb = 1; nb < keys / 8; ++nb) { x0 = __hmax2(x0, asH2(S[2 * nb])); x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
      // Each lane owns scores for two rows. Reduce both in one shuffle
      // pair and keep the running half maxima packed across tiles.
      __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
      // Compare in float here to avoid carrying two spilled half
      // thresholds across PV. Keep the same strict test and warp vote.
      auto exceeds = [&] {
        if constexpr (shortGrid)
          return __low2float(both) > __low2float(running) + 8.f ||
                 __high2float(both) > __high2float(running) + 8.f;
        else return __hgt2_mask(both, limit) != 0;
      };
      if (t == 0 || __any_sync(~0u, exceeds())) {
        both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
        both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
        if (t != 0) {
          both = __hmax2(both, running);
          const float c0 = exp2f(__low2float(running) - __low2float(both));
          const float c1 = exp2f(__high2float(running) - __high2float(both));
#pragma unroll
          for (int et = 0; et < 4; ++et) { o0[4 * et] *= c0; o0[4 * et + 1] *= c0; o0[4 * et + 2] *= c1; o0[4 * et + 3] *= c1; }
#pragma unroll
          for (int et = 0; et < 2; ++et) { o1[4 * et] *= c0; o1[4 * et + 1] *= c0; o1[4 * et + 2] *= c1; o1[4 * et + 3] *= c1; }
          l0 *= c0; l1 *= c1;
        }
        running = both;
        // Scores are half. Rounding the threshold down preserves the
        // strict comparison against running + 8 evaluated in float.
        if constexpr (!shortGrid)
          limit = __halves2half2(__float2half_rd(__low2float(both) + 8.f),
                                 __float2half_rd(__high2float(both) + 8.f));
      }
      const __half2 hn0 = __low2half2(running), hn1 = __high2half2(running);
#ifdef LF_AF3_RING
      // Speculative peak updates allow score minus peak up to +8.
      // The common scale of 29 cancels between numerator and denominator.
      // Eight weights fit a half sum even at the maximum of 7424.
      if (p.linear) {
#pragma unroll
        for (int nb = 0; nb < keys / 8; ++nb) {
          S[2 * nb] = expTokenPacked(asU32(__hsub2(asH2(S[2 * nb]), hn0)));
          S[2 * nb + 1] = expTokenPacked(asU32(__hsub2(asH2(S[2 * nb + 1]), hn1)));
        }
      } else
#endif
      {
#pragma unroll
        for (int nb = 0; nb < keys / 8; ++nb) {
          S[2 * nb] = ex2h2(asU32(__hsub2(asH2(S[2 * nb]), hn0)));
          S[2 * nb + 1] = ex2h2(asU32(__hsub2(asH2(S[2 * nb + 1]), hn1)));
        }
      }
    };
    auto issuePVAndSumL = [&](auto& S, uint32_t st) {
      constexpr int keys = sizeof(S) / sizeof(uint32_t) * 4;
      const uint32_t vS = st + R * BIAS_B + (L::wide ? BK * 128 : SINGLE ? PL32 : KV_B);
      if constexpr (keys == 16) {
        // The three omitted 16-key groups have zero probability.
        const float2 a = __half22float2(__hadd2(asH2(S[0]), asH2(S[2])));
        const float2 b = __half22float2(__hadd2(asH2(S[1]), asH2(S[3])));
        l0 += a.x + a.y;
        l1 += b.x + b.y;
      } else if constexpr (keys == 32) {
        // Preserve the first half of the 64-key reduction tree.
        __half2 a0 = __hadd2(asH2(S[0]), asH2(S[2])), a1 = __hadd2(asH2(S[4]), asH2(S[6]));
        __half2 b0 = __hadd2(asH2(S[1]), asH2(S[3])), b1 = __hadd2(asH2(S[5]), asH2(S[7]));
        float2 fa = __half22float2(__hadd2(a0, a1)), fb = __half22float2(__hadd2(b0, b1));
        l0 += fa.x + fa.y;
        l1 += fb.x + fb.y;
      } else if constexpr (keys == 48) {
        __half2 a0 = __hadd2(asH2(S[0]), asH2(S[2])), a1 = __hadd2(asH2(S[4]), asH2(S[6]));
        __half2 a2 = __hadd2(asH2(S[8]), asH2(S[10]));
        __half2 b0 = __hadd2(asH2(S[1]), asH2(S[3])), b1 = __hadd2(asH2(S[5]), asH2(S[7]));
        __half2 b2 = __hadd2(asH2(S[9]), asH2(S[11]));
        float2 fa0 = __half22float2(__hadd2(a0, a1)), fa1 = __half22float2(a2);
        float2 fb0 = __half22float2(__hadd2(b0, b1)), fb1 = __half22float2(b2);
        l0 += (fa0.x + fa0.y) + (fa1.x + fa1.y);
        l1 += (fb0.x + fb0.y) + (fb1.x + fb1.y);
      } else {
        __half2 a0 = __hadd2(asH2(S[0]), asH2(S[2])), a1 = __hadd2(asH2(S[4]), asH2(S[6]));
        __half2 a2 = __hadd2(asH2(S[8]), asH2(S[10])), a3 = __hadd2(asH2(S[12]), asH2(S[14]));
        __half2 b0 = __hadd2(asH2(S[1]), asH2(S[3])), b1 = __hadd2(asH2(S[5]), asH2(S[7]));
        __half2 b2 = __hadd2(asH2(S[9]), asH2(S[11])), b3 = __hadd2(asH2(S[13]), asH2(S[15]));
        float2 fa0 = __half22float2(__hadd2(a0, a1)), fa1 = __half22float2(__hadd2(a2, a3));
        float2 fb0 = __half22float2(__hadd2(b0, b1)), fb1 = __half22float2(__hadd2(b2, b3));
        l0 += (fa0.x + fa0.y) + (fa1.x + fa1.y);
        l1 += (fb0.x + fb0.y) + (fb1.x + fb1.y);
      }
      // Finish the scalar reads of S before handing it to asynchronous PV.
      fenceR(S); fenceF(o0); fenceF(o1);
      wgFence();
#pragma unroll
      for (int kk = 0; kk < keys / 16; ++kk) {
        if constexpr (L::wide) {
          mmaO48_F(o0, o1, S + 4 * kk, desc128Tok(vS + kk * 2048));
        } else {
          mmaO(o0,   S + 4 * kk, desc64(vS + kk * 1024));
          mmaO16(o1, S + 4 * kk, desc32(vS + (SINGLE ? KV_B : PL32) + kk * 512));
        }
      }
      wgCommit();
    };

    // Start the short QK while the preceding PV is in flight. Keeping
    // both in this loop was faster than carrying PV across the exit.
    constexpr bool overlapTail = SHORT_K && (R == 2 && (QKV || PIPE));
    const int fullTiles = tiles - int(SHORT_K);
    if constexpr (R == 1 || QKV || PIPE) {
      // Pipelined PV(t) + QK(t+1): overlaps tile t+1's bias ldmatrix + Q K^T with tile t's P V (zero C751x, zero spills)
      int sCur = u % NST;
      barWait(full + sCur, (u / NST) & 1);
      uint32_t stCur = su(smem) + sCur * L::STAGE;
      uint32_t Scur[16];
      loadAndQK(Scur, stCur, 0);
      wgWait0();
      softmaxAndScale(Scur, 0);
      for (int t = 0; t < fullTiles; ++t, ++u) {
        issuePVAndSumL(Scur, stCur);
        if (t + 1 < fullTiles) {
          const int sNxt = (u + 1) % NST;
          barWait(full + sNxt, ((u + 1) / NST) & 1);
          const uint32_t stNxt = su(smem) + sNxt * L::STAGE;
          uint32_t Snxt[16];
          loadAndQK(Snxt, stNxt, t + 1);
          wgWait1();
          fenceF(o0); fenceF(o1);
          if (lane == 0) barArrive(empty + sCur);
          wgWait0();
          softmaxAndScale(Snxt, t + 1);
#pragma unroll
          for (int i = 0; i < 16; ++i) Scur[i] = Snxt[i];
          sCur = sNxt; stCur = stNxt;
        } else if constexpr (overlapTail) {
          const int last = (u + 1) % NST;
          barWait(full + last, ((u + 1) / NST) & 1);
          const uint32_t st = su(smem) + last * L::STAGE;
          uint32_t tail[LAST_K / 4];
          loadAndQK(tail, st, fullTiles);
          wgWait1();
          fenceF(o0); fenceF(o1);
          if (lane == 0) barArrive(empty + sCur);
          wgWait0();
          softmaxAndScale(tail, fullTiles);
          issuePVAndSumL(tail, st);
          wgWait0();
          fenceF(o0); fenceF(o1);
          if (lane == 0) barArrive(empty + last);
          ++u;  // Count the tail in addition to the loop increment.
        } else {
          wgWait0();
          fenceF(o0); fenceF(o1);
          if (lane == 0) barArrive(empty + sCur);
        }
      }
    } else {
      for (int t = 0; t < fullTiles; ++t, ++u) {
        const int s = u % NST;
        barWait(full + s, (u / NST) & 1);
        const uint32_t st = su(smem) + s * L::STAGE;
        uint32_t S[16];
        loadAndQK(S, st, t);
        wgWait0();
        softmaxAndScale(S, t);
        if constexpr (SPLIT_V) barWait(vFull + s, (u / NST) & 1);
        issuePVAndSumL(S, st);
        wgWait0();
        fenceF(o0); fenceF(o1);
        if (lane == 0) barArrive(empty + s);
      }
    }
    if constexpr (SHORT_K && !overlapTail) {
      // Consume the same ring slot as a full tile. Omitted columns
      // have zero probability, so they contribute nothing to PV or L.
      const int s = u % NST;
      barWait(full + s, (u / NST) & 1);
      const uint32_t st = su(smem) + s * L::STAGE;
      uint32_t S[LAST_K / 4];
      loadAndQK(S, st, fullTiles);
      wgWait0();
      softmaxAndScale(S, fullTiles);
      if constexpr (SPLIT_V) barWait(vFull + s, (u / NST) & 1);
      issuePVAndSumL(S, st);
      wgWait0();
      fenceF(o0); fenceF(o1);
      if (lane == 0) barArrive(empty + s);
      ++u;
    }
    if constexpr (SINGLE && !QKV) barWait(qFull + 1, 0);
    if constexpr (SINGLE) {
      loadGate();
      // Each warp writes only its own 16 rows, after every gate load.
      if constexpr (!QKV) __syncwarp();
    }
    l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
    l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
    const float inv0 = (E8 ? p.e8 : 1.f) / l0, inv1 = (E8 ? p.e8 : 1.f) / l1;
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 a = __half22float2(asH2(ga[et])), b = __half22float2(asH2(gb[et]));
      const float* op = et < 4 ? (o0 + 4 * et) : (o1 + 4 * (et - 4));
      auto sg = [](float v) { if constexpr (QKV) return 0.5f; float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
      if constexpr (E8) {
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = pack_e4m3x2(op[0] * inv0 * sg(a.x), op[1] * inv0 * sg(a.y));
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = pack_e4m3x2(op[2] * inv1 * sg(b.x), op[3] * inv1 * sg(b.y));
        continue;
      }
      *reinterpret_cast<half2*>(Ys + g * D + e) = __floats2half2_rn(op[0] * inv0 * sg(a.x), op[1] * inv0 * sg(a.y));
      *reinterpret_cast<half2*>(Ys + (g + 8) * D + e) = __floats2half2_rn(op[2] * inv1 * sg(b.x), op[3] * inv1 * sg(b.y));
    }
    __syncwarp();
    if constexpr (E8) {                    // (a row is three pieces of 16 bytes)
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const int uu = kk * 32 + lane, r = uu / 3, c = (uu % 3) * 16, i = q0 + warp * 16 + r;
        if (uu < 48 && i < n)
          *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
              *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(Ys) + r * D + c);
      }
    } else {
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {     // (a row is six pieces of 16 bytes)
        const int uu = kk * 32 + lane, r = uu / 6, c = (uu % 6) * 8, i = q0 + warp * 16 + r;
        if (i < n)
          *reinterpret_cast<uint4*>(p.out + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
              *reinterpret_cast<const uint4*>(Ys + r * D + c);
      }
    }
    __syncwarp();
    if constexpr (SINGLE) break;
  }
#endif
}

#if defined(LF_AF3_RING) && defined(LF_AF3_DIFF_PDL)
#include "tok90six.cuh"
#endif

template <int R, int NST, int MB, bool QKV = false>
void runR(const half* qkvg, const half* bias, int stride, half* out, int n, int heads, size_t rows, float scale, const float* qBias) {
  constexpr bool paired = R == 2 && MB == 2;
  constexpr bool SINGLE = MB == 4 || paired;
  using L = Lay<R, NST, QKV, SINGLE>;
  static_assert(L::BYTES * MB <= 232448, "tok90 shared memory");
  const size_t W = (size_t)heads * D;
  if (stride % 8) { fprintf(stderr, "tok90: bias stride %d not a multiple of 8\n", stride); lfExit(1); }
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  Params p;
  const uint64_t pitch = (QKV ? 3 : 4) * W;
  const std::array<uint64_t, 3> dims = { pitch, (uint64_t)n, rows };
  const std::array<uint64_t, 2> strides = { pitch * 2, n * pitch * 2 };
  if constexpr (SINGLE) {
    // A head occupies 96 consecutive bytes. Limit L2 promotion
    // for the private projections while retaining the shared bias map.
    auto encode = [&](CUtensorMap& map, unsigned width, CUtensorMapSwizzle swizzle, bool kv) {
      const cuuint64_t shape[] = {kv ? W : pitch, (cuuint64_t)n, kv ? pitch / W : rows, rows};
      const cuuint64_t bytes[] = {2 * pitch, kv ? 2 * W : 2 * pitch * n, 2 * pitch * n};
      const cuuint32_t box[] = {width, BK, kv ? 2u : 1u, 1}, step[] = {1, 1, 1, 1};
      const CUresult rc = tc5a::encoder()(&map, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, kv ? 4 : 3,
          const_cast<half*>(qkvg), shape, bytes, box, step, CU_TENSOR_MAP_INTERLEAVE_NONE,
          swizzle, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
      if (rc != CUDA_SUCCESS) { fprintf(stderr, "tok90 tensor map failed (%d)\n", (int)rc); lfExit(1); }
    };
    if constexpr (L::wide) {
      encode(p.mq32, D, CU_TENSOR_MAP_SWIZZLE_128B, true);
    } else {
      encode(p.mq32, 32, CU_TENSOR_MAP_SWIZZLE_64B, true);
      encode(p.mq, 16, CU_TENSOR_MAP_SWIZZLE_32B, true);
    }
    encode(p.mg, D, CU_TENSOR_MAP_SWIZZLE_NONE, false);
  } else {
    p.mq32 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_64B);
    p.mq = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 16, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
    p.mg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { (uint32_t)D, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  }
  p.mb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                    { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.out = out; p.qBias = qBias; p.outRowStride = (size_t)n * W; p.outPosStride = W;
  p.linear = linearPV && !QKV && rows == 5 && heads == 16 && sms == 114 && n >= 193 && n <= 1400;
  p.n = n; p.heads = heads; p.rows = (int)rows; p.scale = scale; p.e8 = TOK90_E8; TOK90_RAN = true;
  const int QT = (n + BQ - 1) / BQ;
  p.items = (int)((size_t)((QT + R - 1) / R) * heads * rows);

  auto launch = [&](auto e8Tag, auto pipeTag) {
    constexpr bool E8 = decltype(e8Tag)::value, PIPE = decltype(pipeTag)::value;
    auto dispatch = [&](auto tail, auto samplesFirst) {
      constexpr bool headsFirst = paired && !decltype(samplesFirst)::value;
      const dim3 grid = headsFirst ? dim3(heads, rows, (QT + 1) / 2) :
          !SINGLE ? dim3(std::min(p.items, sms * MB)) :
          (decltype(samplesFirst)::value ? dim3(rows, (QT + R - 1) / R, heads) : dim3(QT, heads, rows));
      auto kernel = tok90K<R, NST, MB, E8, QKV, PIPE, decltype(tail)::value, decltype(samplesFirst)::value>;
#ifdef LF_AF3_DIFF_PDL
      constexpr bool shortPair = paired && E8 && !QKV && decltype(tail)::value == 16;
      if constexpr ((R == 1 && MB == 4 && !QKV) || shortPair) {
        if (diffpdl::specialized) {
          auto early = tok90K<R, NST, MB, E8, QKV, PIPE, decltype(tail)::value, decltype(samplesFirst)::value, true>;
          static LF_TLS bool configured = false;
          if (!configured) { CK(cudaFuncSetAttribute(early, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L::BYTES)); configured = true; }
          return diffpdl::launch(diffpdl::Attention, early, grid, L::THREADS, L::BYTES, p);
        }
      }
#endif
      static LF_TLS bool ready = false;
      if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L::BYTES)); ready = true; }
      kernel<<<grid, L::THREADS, L::BYTES, STREAM>>>(p);
    };
    auto go = [&](auto tail) {
      if constexpr (paired) {
        if constexpr (E8 && !QKV && decltype(tail)::value == 16)
          if (QT == 5) return dispatch(tail, std::false_type{});
        dispatch(tail, std::true_type{});
      } else {
        if constexpr (R == 2) {
          if (sms == 114 && rows == 5 && heads == 16 && n >= 385)
            return dispatch(tail, std::true_type{});
        }
        dispatch(tail, std::false_type{});
      }
    };
    if (sms == 114 && n >= 128) {
      const int last = (n - 1) % BK + 1;
      if (last <= 16) return go(std::integral_constant<int, 16>{});
      if constexpr (!QKV && (MB != 2 || paired)) {
        if (last <= 32 && rows == 5 && heads == 16) return go(std::integral_constant<int, 32>{});
        if (last <= 48 && rows == 5 && heads == 16) return go(std::integral_constant<int, 48>{});
      }
    }
    go(std::integral_constant<int, BK>{});
  };
  if constexpr (R == 2 && !QKV) {
    if (sms == 114 && rows == 5 && n <= 800) {
      if (p.e8 > 0.f && n >= 321) return launch(std::true_type{}, std::true_type{});
      if (p.e8 <= 0.f && heads == 16 && n >= 385) return launch(std::false_type{}, std::true_type{});
    }
  }
  if (p.e8 > 0.f) launch(std::true_type{}, std::bool_constant<paired>{});
  else launch(std::false_type{}, std::bool_constant<paired>{});
}
#if defined(LF_AF3_RING) && defined(LF_AF3_DIFF_PDL)
#include "tokshort90.cuh"
#endif
// the shipped forms, by test_tok90 on a GH200 (us a call over 24 back to back, against flashGridHalf's 64-key form; one sample):
// one query tile a block and two blocks an SM - 256 tokens 6.0 / 9.1, 384 7.5 / 11.7, 512 8.8 / 13.9, 768 13.8 / 23.8,
// 1,024 17.9 / 30.1 - and from 896 tokens, or past four work items an SM, two query tiles a block (1,024: 17.0; five samples at
// 512 27.2 / 39.3, at 1,024 77.2 / 118.7). Four tiles a block were behind at every length (1,024: 26.9), one block an SM of one
// tile level to 512 and behind from 768 (20.1). relRMS from an f32 reference 5.5e-4 against 3.7e-4: the scores are f16 here.
template <bool QKV = false>
inline void run(const half* qkvg, const half* bias, int stride, half* out, int n, int heads, size_t rows, float scale, const float* qBias) {
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  // Five samples at 16 heads give 80 items per query tile. Four blocks
  // per SM cover five tiles in one wave. From seven tiles, two
  // independent blocks per SM each share three K/V stages across
  // two queries. Adjacent samples fetch the same bias from L2.
  if (sms == 114 && rows == 5 && heads == 16) {
    // Opus paired queries with Neon's three-stage pipeline. Put the
    // short fifth tile last across all heads, after the two full pairs.
    if constexpr (!QKV) {
#if defined(LF_AF3_RING) && defined(LF_AF3_DIFF_PDL)
      // Each head needs 6, 14 or 19 blocks. The last two ranges
      // occupy two or three waves across 114 SMs.
      // Five samples share one bias tile. Seven and thirteen query
      // tiles per head take one and two waves respectively on 114 SMs.
      // In warm folds the packed E4M3 path at seven tiles still
      // favors six consumers. At thirteen, keep the paired kernel
      // for the ordinary exponential.
      // At 10–14 query tiles, 80–112 blocks cover all five samples
      // in one wave. The smaller grids favor the previous schedules.
      // linearPV is enabled only for eligible --approx protein jobs.
      if (vtInput) {
        // A 16-tile grid fits six consumer warpgroups per block.
        // Leave the half-input blocks on the three-query schedule.
        static const bool sixPacked = !getenv("AF3_DISABLE_VT_SIX_QK8");
        if (n > 21 * BQ || (sixPacked && vtQK && n > 15 * BQ && n <= 16 * BQ))
          return runSix(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
        return runVT(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
      }
      if (linearPV && n > 9 * BQ && n <= 14 * BQ &&
          !getenv("AF3_DISABLE_TOK_DUAL"))
        return runDual(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
      const bool five = (n >= 385 && n <= 448 && (!linearPV || TOK90_E8 <= 0.f)) ||
                        (n >= 769 && n <= 832 && linearPV);
      if (five && !getenv("AF3_DISABLE_TOK5"))
        return runFive(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
      const bool six = (n >= 385 && n <= 448) || (n >= 961 && n <= 1024) ||
                       (n >= 1345 && n <= 1400);
      if (six && !getenv("AF3_DISABLE_TOK6"))
        return runSix(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
      if (n >= 193 && n <= 208 && residentBias)
        return runR4OneWave(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
#endif
      if (TOK90_E8 > 0.f && n >= 257 && n <= 272)
        return runR<2, 3, 2, QKV>(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
    }
    if (n >= 193 && n <= 384) return runR<1, 2, 4, QKV>(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
    if (n >= 385) return runR<2, 3, 2, QKV>(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
  }
  if (n <= 1024 && rows * heads * ((n + BQ - 1) / BQ) <= (size_t)4 * sms) runR<1, 4, 2, QKV>(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
  else runR<2, 4, 1, QKV>(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
}
// tok90 beats flashGridHalf at every tested shape on both GH200 and H100 PCIe (test_tok90 with run's <2,3,1>:
// on H100 PCIe 1,024x5 122.7 vs 164.6 us, 1,024x8 180.7 vs 260.6, 1,664x5 329.9 vs 414.0, 2,048x5 470.7 vs 605.5;
// hopper-sync's slower H100 numbers matched test_tok90's <1,3,1> default, which run() never dispatches)
inline bool use(int n, size_t rows) {
  static const bool on = hopperKernels();
  return on && n >= 64 && rows * n < ((size_t)1 << 24);
}
}  // namespace tk90
