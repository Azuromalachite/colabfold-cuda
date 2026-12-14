// opmout90.cuh - fused outerProductMean tail on Hopper (sm_90a): replaces opmPermuteHK + linear(Pp -> X) + scaleK + opmAddK.
// Reads P[bi][O=32][n][O=32] (half) directly via 3D TMA box {32, 64, 4} (64B swizzle, 4 c-planes = 16 KB per K-step),
// runs SS-mode wgmma m64n128k16 against a 3-slot 32 KB ring of kMajor(outputW) [channels][1024], applies up / norm + outputB,
// and updates bf16 pair[i0..i0+bi][n][channels] in place via 128B-swizzled TMA load/store. Eliminates Pp, X, and 3 extra passes.
#pragma once
#include "gout90.cuh"

namespace opmOut90 {
constexpr int O = 32, C = 128, NCWG = 2, NTHR = (1 + NCWG) * 128, NSLOT_W = 3;
struct Lay {
  static constexpr int W_O = 0;                               // 3 slots x 32 KB = 96 KB
  static constexpr int IN_O = W_O + NSLOT_W * 32768;          // 2 stages x 2 WGs x 16 KB = 64 KB
  static constexpr int P_O = IN_O + 2 * NCWG * 16384;         // 2 stages x 2 WGs x 16 KB = 64 KB
  static constexpr int BIAS_O = P_O + 2 * NCWG * 16384;       // 128 floats = 512 B
  static constexpr int BAR_O = BIAS_O + C * 4;                // pFull(2)+pEmpty(2)+inFull(2)+inEmpty(2)+wFull(3)+wEmpty(3) = 14 bars
  static constexpr int SMEM = BAR_O + (4 + 4 + 2 * NSLOT_W) * 8 + 16;
  static_assert(SMEM <= 232448, "opmOut90K shared memory");
};

struct Params {
  CUtensorMap mpIn;          // P half [bi*32][n][32]: dims {32, n, bi*32}, box {32, 64, 4}, 64B swizzle
  CUtensorMap mw;            // kMajor(outputW) half [channels][1024]: dims {1024, channels, 1}, box {64, 128, 1}, 128B swizzle
  CUtensorMap mp;            // pair bf16 [n][n][channels]: dims {channels, n, n}, box {64, 64, 1}, 128B swizzle
  const float* bias;
  const float* norm;
  int i0, bi, n, tilesRow, tiles, pairs;
  float up;
  bool after;
};

#if LF_GIN90
TR90_DEVI uint64_t desc64(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
template <int OFFA, int OFFB, int SD>
TR90_DEVI void mmaSS128(float (&d)[64], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\n"
      "add.u32 la, %64, %68;\nmov.b64 da, {la, %65};\n"
      "add.u32 lb, %66, %69;\nmov.b64 db, {lb, %67};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, da, db, 0, 1, 1, 0, 0;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]),
        "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]),
        "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]),
        "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]),
        "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]),
        "=f"(d[40]), "=f"(d[41]), "=f"(d[42]), "=f"(d[43]), "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47]),
        "=f"(d[48]), "=f"(d[49]), "=f"(d[50]), "=f"(d[51]), "=f"(d[52]), "=f"(d[53]), "=f"(d[54]), "=f"(d[55]),
        "=f"(d[56]), "=f"(d[57]), "=f"(d[58]), "=f"(d[59]), "=f"(d[60]), "=f"(d[61]), "=f"(d[62]), "=f"(d[63])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\n"
      "add.u32 la, %64, %68;\nmov.b64 da, {la, %65};\n"
      "add.u32 lb, %66, %69;\nmov.b64 db, {lb, %67};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, da, db, 1, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
        "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
        "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
        "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  }
}
#endif

// Assign one block row per 128 output channels. At 384 channels
// the three rows walk the same input tiles in parallel via L2.
template <int Groups>
__global__ void __launch_bounds__(NTHR, 1) opmOut90K(const __grid_constant__ Params p) {
#if LF_GIN90
  using namespace tr90;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sW = smem + Lay::W_O;
  uint8_t* sIn = smem + Lay::IN_O;
  uint8_t* sP = smem + Lay::P_O;
  float* sBias = reinterpret_cast<float*>(smem + Lay::BIAS_O);
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + Lay::BAR_O);
  uint64_t *pFull = bars, *pEmpty = bars + 2;
  uint64_t *inFull = bars + 4, *inEmpty = bars + 6;
  uint64_t *wFull = bars + 8, *wEmpty = bars + 8 + NSLOT_W;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int ch = Groups == 1 ? 0 : opmOut90::C * (int)blockIdx.y;
  const int stride = (int)gridDim.x, first = (int)blockIdx.x;
  const int nIter = first < p.pairs ? (p.pairs - first + stride - 1) / stride : 0;

  for (int i = tid; i < opmOut90::C; i += NTHR) sBias[i] = p.bias[ch + i];
  if (tid == 0) {
    for (int s = 0; s < 2; ++s) {
      barInit(pFull + s, 1); barInit(pEmpty + s, NCWG);
      barInit(inFull + s, 1); barInit(inEmpty + s, 4 * NCWG);
    }
    for (int s = 0; s < NSLOT_W; ++s) {
      barInit(wFull + s, 1); barInit(wEmpty + s, 4 * NCWG);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    if (warp == 0 && lane == 0) {
      for (int it = 0; it < nIter; ++it) {
        const int ps = it & 1;
        if (it >= 2) barWait(pEmpty + ps, ((it - 2) >> 1) & 1);
        const int pr = first + it * stride;
        barExpect(pFull + ps, NCWG * 16384);
#pragma unroll
        for (int c = 0; c < NCWG; ++c) {
          const int t = min(2 * pr + c, p.tiles - 1);
          const int gi = p.i0 + t / p.tilesRow, j0 = (t % p.tilesRow) * 64;
          const uint32_t dst = su(sP) + (uint32_t)((ps * NCWG + c) * 16384);
          asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                       :: "r"(dst), "l"(&p.mp), "r"(su(pFull + ps)), "r"(ch), "r"(j0), "r"(gi) : "memory");
          asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                       :: "r"(dst + 8192), "l"(&p.mp), "r"(su(pFull + ps)), "r"(ch + 64), "r"(j0), "r"(gi) : "memory");
        }
      }
    } else if (warp == 1 && lane == 0) {
      uint32_t u = 0;
      for (int it = 0; it < nIter; ++it) {
        const int pr = first + it * stride;
        for (int cg = 0; cg < 8; ++cg, ++u) {
          const int is = u & 1;
          if (u >= 2) barWait(inEmpty + is, ((u - 2) >> 1) & 1);
          barExpect(inFull + is, NCWG * 16384);
#pragma unroll
          for (int c = 0; c < NCWG; ++c) {
            const int t = min(2 * pr + c, p.tiles - 1);
            const int bi_i = t / p.tilesRow, j0 = (t % p.tilesRow) * 64;
            const uint32_t dst = su(sIn) + (uint32_t)((is * NCWG + c) * 16384);
            asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                         :: "r"(dst), "l"(&p.mpIn), "r"(su(inFull + is)), "r"(0), "r"(j0), "r"(bi_i * 32 + 4 * cg) : "memory");
          }
        }
      }
    } else if (warp == 2 && lane == 0) {
      const uint32_t total = (uint32_t)nIter * 8;
      for (uint32_t u = 0; u < total; ++u) {
        const int ws = (int)(u % NSLOT_W);
        const uint32_t ph = u / NSLOT_W;
        if (ph > 0) barWait(wEmpty + ws, (ph - 1) & 1);
        const int cg = (int)(u & 7);
        const uint32_t dst = su(sW) + (uint32_t)(ws * 32768);
        barExpect(wFull + ws, 32768);
        tma3(dst, &p.mw, wFull + ws, 128 * cg, ch);
        tma3(dst + 16384, &p.mw, wFull + ws, 128 * cg + 64, ch);
      }
    }
    __syncwarp();
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 168;\n" ::: "memory");
  const int cw = wg - 1, wiw = warp & 3, g = lane >> 2, q = lane & 3;
  const uint32_t rl = 16 * wiw + g;
  const bool elect = wiw == 0 && lane == 0;
  uint32_t u = 0;

  for (int it = 0; it < nIter; ++it) {
    const int ps = it & 1, pr = first + it * stride, tIdx = 2 * pr + cw;
    const bool valid = tIdx < p.tiles;
    const int tUse = valid ? tIdx : (p.tiles - 1);
    const int gi = p.i0 + tUse / p.tilesRow, j0 = (tUse % p.tilesRow) * 64;
    if (it > 0 && elect) {
      asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      barArrive(pEmpty + (ps ^ 1));
    }

    float acc[64];
#pragma unroll
    for (int cg = 0; cg < 8; ++cg, ++u) {
      const int is = u & 1, ws = (int)(u % NSLOT_W);
      barWait(inFull + is, (u >> 1) & 1);
      barWait(wFull + ws, (u / NSLOT_W) & 1);
      const uint64_t da = desc64(su(sIn) + (uint32_t)((is * NCWG + cw) * 16384));
      const uint64_t db = desc(su(sW) + (uint32_t)(ws * 32768));
      const uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32);
      const uint32_t blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
      wgFence();
      if (cg == 0) mmaSS128<0, 0, 0>(acc, alo, ahi, blo, bhi);
      else         mmaSS128<0, 0, 1>(acc, alo, ahi, blo, bhi);
      mmaSS128<32, 32, 1>(acc, alo, ahi, blo, bhi);
      mmaSS128<4096, 64, 1>(acc, alo, ahi, blo, bhi);
      mmaSS128<4096 + 32, 96, 1>(acc, alo, ahi, blo, bhi);
      mmaSS128<8192, 16384, 1>(acc, alo, ahi, blo, bhi);
      mmaSS128<8192 + 32, 16384 + 32, 1>(acc, alo, ahi, blo, bhi);
      mmaSS128<12288, 16384 + 64, 1>(acc, alo, ahi, blo, bhi);
      mmaSS128<12288 + 32, 16384 + 96, 1>(acc, alo, ahi, blo, bhi);
      wgCommit();
      wgWait0();
      __syncwarp();
      if (lane == 0) {
        barArrive(inEmpty + is);
        barArrive(wEmpty + ws);
      }
    }
    fenceF(acc);

    barWait(pFull + ps, (it >> 1) & 1);
    uint8_t* sPw = sP + (ps * NCWG + cw) * 16384;
    const int jA = j0 + (int)rl, jB = jA + 8;
    const float nA = (gi < p.n && jA < p.n) ? __ldg(p.norm + (size_t)gi * p.n + jA) : 0.f;
    const float nB = (gi < p.n && jB < p.n) ? __ldg(p.norm + (size_t)gi * p.n + jB) : 0.f;
    const float dA = p.after ? fmaxf(nA, 1.f) : (1e-3f + nA);
    const float dB = p.after ? fmaxf(nB, 1.f) : (1e-3f + nB);
    const float invA = 1.f / dA, invB = 1.f / dB;
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      uint32_t* r0 = reinterpret_cast<uint32_t*>(sPw + (nb >> 3) * 8192 + swz(rl, (uint32_t)((nb & 7) * 16)) + 4 * q);
      uint32_t* r1 = r0 + 8 * 128 / 4;
      const uint32_t x0 = *r0, x1 = *r1;
      const float2 b = *reinterpret_cast<const float2*>(sBias + 8 * nb + 2 * q);
      float v0, v1, v2, v3;
      if (p.after) {
        v0 = p.up * acc[4 * nb] * invA + b.x;     v1 = p.up * acc[4 * nb + 1] * invA + b.y;
        v2 = p.up * acc[4 * nb + 2] * invB + b.x; v3 = p.up * acc[4 * nb + 3] * invB + b.y;
      } else {
        v0 = (b.x + p.up * acc[4 * nb]) * invA;     v1 = (b.y + p.up * acc[4 * nb + 1]) * invA;
        v2 = (b.x + p.up * acc[4 * nb + 2]) * invB; v3 = (b.y + p.up * acc[4 * nb + 3]) * invB;
      }
      *r0 = packB(bflo(x0) + v0, bfhi(x0) + v1);
      *r1 = packB(bflo(x1) + v2, bfhi(x1) + v3);
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + cw);
    if (elect && valid) {
      asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                   :: "l"(&p.mp), "r"(su(sPw)), "r"(ch), "r"(j0), "r"(gi) : "memory");
      asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                   :: "l"(&p.mp), "r"(su(sPw) + 8192), "r"(ch + 64), "r"(j0), "r"(gi) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
  }
  if (elect) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
#else
  if (threadIdx.x == 0) __trap();
#endif
}

inline bool canRun(bool pair16, int n, int oCh, int cCh) {
  static const bool hopper = hopperKernels();
  static const bool on = !(getenv("AF3_OPM_OUT90") && !atoi(getenv("AF3_OPM_OUT90")));
  return on && hopper && pair16 && n >= 64 && oCh == O && (cCh == C || cCh == 3 * C);
}

template <int Groups = 1>
inline void run(const half* P, const half* Wout, const float* bias, const float* norm, float* pair,
                int i0, int bi, int n, float up, bool after) {
  Params p{};
  p.mpIn = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, P, { (uint64_t)O, (uint64_t)n, (uint64_t)(bi * O) },
                      { (uint64_t)O * 2, (uint64_t)n * O * 2 }, { 32, 64, 4 }, CU_TENSOR_MAP_SWIZZLE_64B);
  constexpr int channels = Groups * C;
  p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(Wout, O * O, channels), { (uint64_t)(O * O), (uint64_t)channels, 1 },
                    { (uint64_t)(O * O) * 2, (uint64_t)channels * O * O * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)channels, (uint64_t)n, (uint64_t)n },
                    { (uint64_t)channels * 2, (uint64_t)n * channels * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.bias = bias; p.norm = norm;
  p.i0 = i0; p.bi = bi; p.n = n;
  p.tilesRow = (n + 63) / 64;
  p.tiles = bi * p.tilesRow;
  p.pairs = (p.tiles + 1) / 2;
  p.up = up; p.after = after;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  static LF_TLS bool attr = false;
  if (!attr) { smemAttrNamed(opmOut90K<Groups>, (size_t)Lay::SMEM, "opmOut90::opmOut90K"); attr = true; }
  const dim3 grid(std::min(p.pairs, std::max(1, sms / Groups)), Groups);
  opmOut90K<Groups><<<grid, NTHR, Lay::SMEM, STREAM>>>(p);
}
}  // namespace opmOut90
