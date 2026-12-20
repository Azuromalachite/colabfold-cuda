// goutggin90.cuh - fused row goutg90K + column gin90K on Hopper (sm_90a), included inside namespace gout90 (gout90.cuh).
// Keeps the residual store and removes the strided bf16 pair reread, separate launch and bias memset between
// pairAttention1 (row, tr=false) and pairAttention2 (col, tr=true):
//   - 100%-resident weights (zero weight reloads): sWout (32 KB) + sWg (32 KB) + sWqkv (96 KB) + sWb[8][128] (2 KB) = 162 KB.
//   - 2 warpgroups (256 threads, up to 255 regs/thread), each owning 16 KB sP + 16 KB sXY (sX gathered, reused as sY for Q/K/V).
//   - Double-pipelined with 1 stage via split pFull/xFull barriers: next tile's sP loads during Q/K/V WGMMAs; next tile's sX loads
//     during next tile's Phase 1a (gate LN + Wg WGMMA).
//   - EDGE mode (1 <= n % 64 <= 16, e.g. 261 tail=5, 522 tail=10): packs 4 consecutive rows of the short tail into one 64-row tile
//     ({64, 16, 4} loads/pair store, 4x {128, 1, 16}/{64, 1, 16} transposed qkvgOut stores), cutting 261-tok tiles 1305 -> 1110 (-15%).
#pragma once

struct LayGG {
  static constexpr int RW = 2, NTHR = RW * 128, HTILE = 16384;
  static constexpr int WOUT_O = 0, WG_O = 32768, WQKV_O = 65536;
  static constexpr int P_O = WQKV_O + 3 * 32768;             // 163,840: 2 * 16 KB
  static constexpr int XY_O = P_O + RW * HTILE;              // 196,608: 2 * 16 KB (sX -> sY)
  static constexpr int WB_O = XY_O + RW * HTILE;             // 229,376: 8 * 128 * 2 = 2,048 B
  static constexpr int BAR_O = WB_O + 2048;                  // 231,424: wBar + pFull[2] + xFull[2] = 40 B
  static constexpr int SMEM = BAR_O + 64;                    // 231,488 <= 232,448
  static_assert(SMEM <= 232448, "goutgGin90K shared memory");
};

struct ParamsGG {
  CUtensorMap mx;       // gathered f16 [pairs][C]: dims {C, pairs, 1}, box {64, 64, 1}, 128B swizzle
  CUtensorMap mp;       // pair bf16 [n][n][C]: dims {C, n, n}, box {64, 64, 1}, 128B swizzle
  CUtensorMap mw;       // Wout_row K-major f16 [C][C]: box {64, 128, 1}, 128B swizzle
  CUtensorMap mwg;      // Wq_row K-major f16 [512][C]: gate at row 384, box {64, 128, 1}, 128B swizzle
  CUtensorMap mwqkv;    // Wq_col K-major f16 [512][C]: Q/K/V at rows 0/128/256, box {64, 128, 1}, 128B swizzle
  CUtensorMap mo;       // col qkvgOut f16 [n (b)][n (a)][512]: dims {512, n, n}, box {64, 1, 64}, 128B swizzle
  CUtensorMap mo8;      // col qkvgOut bytes [n (b)][n (a)][1024]: dims {1024, n, n}, box {128, 1, 64}, 128B swizzle
  CUtensorMap mwb;
  const float *gmG, *btG, *gmQ, *btQ;
  half* bias;
  int n, tilesRow, tiles, stride;
  bool swap;
  float q8s, vs;
};

// Read 64 consecutive a positions for one b. Each warpgroup then owns
// one complete tile of keys for the next (column) attention.
struct ParamsGGVT : ParamsGG { CUtensorMap packedK; bool packed; };
struct ParamsGGMixed : ParamsGGVT {};

struct ParamsGGE : ParamsGG {
  CUtensorMap mxEdge;   // gathered f16 [n][n][C]: box {64, 16, 4}, 128B swizzle
  CUtensorMap mpEdge;   // pair bf16 [n][n][C]: box {64, 16, 4}, 128B swizzle
  CUtensorMap moEdge;   // col qkvgOut f16 [n][n][512]: box {64, 1, 16}, 128B swizzle
  CUtensorMap mo8Edge;  // col qkvgOut bytes [n][n][1024]: box {128, 1, 16}, 128B swizzle
  int bodyTiles;
};

#if LF_GIN90
TR90_DEVI void chainRS128(float (&acc)[64], const uint32_t (&af)[8][4], uint64_t dw) {
  const uint32_t lo = (uint32_t)dw, hi = (uint32_t)(dw >> 32);
  tr90::mmaRS0<0>(acc, af[0], lo, hi);         tr90::mmaRS<32>(acc, af[1], lo, hi);
  tr90::mmaRS<64>(acc, af[2], lo, hi);         tr90::mmaRS<96>(acc, af[3], lo, hi);
  tr90::mmaRS<16384>(acc, af[4], lo, hi);      tr90::mmaRS<16384 + 32>(acc, af[5], lo, hi);
  tr90::mmaRS<16384 + 64>(acc, af[6], lo, hi); tr90::mmaRS<16384 + 96>(acc, af[7], lo, hi);
}
#endif

template <bool K8, bool Q8, typename PT = ParamsGG, bool RETAIN = false, bool PREFETCH = false, bool FOLD = false, bool QUAD = false, bool X8 = false>
__global__ void __launch_bounds__(LayGG::NTHR, 1) goutgGin90K(const __grid_constant__ PT p) {
#if LF_GIN90
  using namespace tr90;
  using L = LayGG;
  constexpr bool VT = std::is_base_of_v<ParamsGGVT, PT>;
  constexpr bool MIXED = std::is_same_v<PT, ParamsGGMixed>;
  constexpr bool EDGE = std::is_same_v<PT, ParamsGGE>;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sWout = smem + L::WOUT_O;
  uint8_t* sWg   = smem + L::WG_O;
  uint8_t* sWqkv = smem + L::WQKV_O;
  uint8_t* sPAll = smem + L::P_O;
  uint8_t* sXYAll = smem + L::XY_O;
  half*    sWb   = reinterpret_cast<half*>(smem + L::WB_O);
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t* wBar = bars;
  uint64_t* pFull = bars + 1;
  uint64_t* xFull = bars + 1 + L::RW;

  const int tid = threadIdx.x, cw = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  const bool issuer = (wiw == 0 && lane == 0);

  if (tid == 0) {
    barInit(wBar, 1);
    for (int w = 0; w < L::RW; ++w) { barInit(pFull + w, 1); barInit(xFull + w, 1); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wBar, 5 * 32768 + 2048);
    tma3(su(sWb), &p.mwb, wBar, 0, 0);
    tma3(su(sWb) + 1024, &p.mwb, wBar, 64, 0);
    tma3(su(sWout), &p.mw, wBar, 0, 0);         tma3(su(sWout) + 16384, &p.mw, wBar, 64, 0);
    tma3(su(sWg),   &p.mwg, wBar, 0, FOLD ? 0 : 384);      tma3(su(sWg) + 16384,   &p.mwg, wBar, 64, FOLD ? 0 : 384);
#pragma unroll
    for (int b = 0; b < 3; ++b) {
      tma3(su(sWqkv) + b * 32768,         &p.mwqkv, wBar,  0, 128 * b);
      tma3(su(sWqkv) + b * 32768 + 16384, &p.mwqkv, wBar, 64, 128 * b);
    }
  }
  __syncthreads();

  uint8_t* sP  = sPAll + cw * L::HTILE;
  uint8_t* sXY = sXYAll + cw * L::HTILE;
  const uint32_t sPu = su(sP), sXYu = su(sXY);
  const int stride = (int)gridDim.x * L::RW, first = (int)blockIdx.x * L::RW + cw;
  const int nIter = first < p.tiles ? (p.tiles - first + stride - 1) / stride : 0;

  auto tileCoords = [&](int k, int& ar, int& b0, bool& isEdge) {
    const int t = first + k * stride;
    if constexpr (VT) {
      isEdge = false;
      ar = (t / p.n) * 64;
      b0 = t % p.n;
      return;
    }
    if constexpr (EDGE) {
      if (t < p.bodyTiles) { isEdge = true; ar = t * 4; b0 = p.tilesRow * 64; return; }
      const int tb = t - p.bodyTiles;
      isEdge = false; ar = tb / p.tilesRow; b0 = (tb % p.tilesRow) * 64; return;
    }
    isEdge = false; ar = t / p.tilesRow; b0 = (t % p.tilesRow) * 64;
  };

  auto issueP = [&](int k) {
    int ar, b0; bool isEdge;
    tileCoords(k, ar, b0, isEdge);
    barExpect(pFull + cw, L::HTILE);
    const CUtensorMap* mpMap = &p.mp;
    if constexpr (EDGE) { if (isEdge) mpMap = &p.mpEdge; }
#pragma unroll
    for (int sl = 0; sl < 2; ++sl)
      asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                   :: "r"(sPu + sl * 8192u), "l"(mpMap), "r"(su(pFull + cw)), "r"(64 * sl), "r"(b0), "r"(ar) : "memory");
  };
  auto issueX = [&](int k) {
    int ar, b0; bool isEdge;
    tileCoords(k, ar, b0, isEdge);
    barExpect(xFull + cw, X8 ? 8192 : L::HTILE);
    if constexpr (EDGE) {
      if (isEdge) {
#pragma unroll
        for (int sl = 0; sl < 2; ++sl)
          asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                       :: "r"(sXYu + sl * 8192u), "l"(&p.mxEdge), "r"(su(xFull + cw)), "r"(64 * sl), "r"(b0), "r"(ar) : "memory");
        return;
      }
    }
    if constexpr (VT) {
#pragma unroll
      for (int sl = 0; sl < (X8 ? 1 : 2); ++sl)
        asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                     :: "r"(sXYu + sl * 8192u), "l"(&p.mx), "r"(su(xFull + cw)), "r"(64 * sl), "r"(b0), "r"(ar) : "memory");
      return;
    }
    tma3(sXYu,         &p.mx, xFull + cw,  0, ar * p.n + b0);
    tma3(sXYu + 8192u, &p.mx, xFull + cw, 64, ar * p.n + b0);
  };

  if (issuer && nIter > 0) { issueP(0); issueX(0); }
  if (p.stride > p.n) {
    for (int z = blockIdx.x * blockDim.x + tid; z < 4 * p.n * 8; z += gridDim.x * blockDim.x) {
      const int j = p.n + (z & 7);
      if (j < p.stride) p.bias[(size_t)(z >> 3) * p.stride + j] = __float2half(0.f);
    }
  }
  barWait(wBar, 0);

  const uint64_t dwOut = desc(su(sWout)), dwG = desc(su(sWg));
  const uint64_t dwQ = desc(su(sWqkv)), dwK = desc(su(sWqkv) + 32768u), dwV = desc(su(sWqkv) + 65536u);
  const uint32_t rl = 16 * wiw + g;
  auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };

  uint32_t xr0[16], xr1[16];   // the gathered tile's words, as phase 1b reads them
  // A warp owns two rows per four-lane group in the WGMMA layout.
  auto quadStats = [](const uint32_t (&x0)[16], const uint32_t (&x1)[16],
                      float& m0, float& m1, float& i0, float& i1) {
    float s0 = 0.f, s1 = 0.f;
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      s0 += bflo(x0[nb]) + bfhi(x0[nb]); s1 += bflo(x1[nb]) + bfhi(x1[nb]);
    }
    s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
    s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
    m0 = s0 * (1.f / 128.f); m1 = s1 * (1.f / 128.f);
    float v0 = 0.f, v1 = 0.f;
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      const float a = bflo(x0[nb]) - m0, b = bfhi(x0[nb]) - m0, c = bflo(x1[nb]) - m1, d = bfhi(x1[nb]) - m1;
      v0 = fmaf(a, a, v0); v0 = fmaf(b, b, v0); v1 = fmaf(c, c, v1); v1 = fmaf(d, d, v1);
    }
    v0 += __shfl_xor_sync(0xffffffffu, v0, 1); v0 += __shfl_xor_sync(0xffffffffu, v0, 2);
    v1 += __shfl_xor_sync(0xffffffffu, v1, 1); v1 += __shfl_xor_sync(0xffffffffu, v1, 2);
    i0 = rsqrtf(v0 * (1.f / 128.f) + 1e-5f); i1 = rsqrtf(v1 * (1.f / 128.f) + 1e-5f);
  };
  auto loadX = [&] {
    if constexpr (X8) {
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const uint32_t row = 16 * wiw + (lane & 15);
        const uint32_t col = 32 * u + (lane >> 4) * 16;
        const uint32_t ptr = sXYu + swz(row, col);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(xr0[2 * u]), "=r"(xr1[2 * u]), "=r"(xr0[2 * u + 1]), "=r"(xr1[2 * u + 1])
                     : "r"(ptr) : "memory");
      }
    } else if constexpr (QUAD) {
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const uint32_t row = 16 * wiw + (lane & 15);
        const uint32_t col = (u & 3) * 32 + (lane >> 4) * 16;
        const uint32_t ptr = su(sXY) + (u >> 2) * 8192 + swz(row, col);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(xr0[2 * u]), "=r"(xr1[2 * u]), "=r"(xr0[2 * u + 1]), "=r"(xr1[2 * u + 1])
                     : "r"(ptr) : "memory");
      }
    } else {
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const uint32_t* r0 = reinterpret_cast<const uint32_t*>(sXY + (nb >> 3) * 8192 + swz(rl, (uint32_t)((nb & 7) * 16)) + 4 * q);
        xr0[nb] = r0[0]; xr1[nb] = r0[8 * 128 / 4];
      }
    }
  };
  for (int k = 0; k < nIter; ++k) {
    int ar, b0; bool isEdge;
    tileCoords(k, ar, b0, isEdge);
    const int ph = k & 1;

    // ---- Phase 1a: wait for sP, quad-lane LN1(pair) -> af[8][4] -> Wg WGMMA (sX still arriving!)
    barWait(pFull + cw, ph);
    uint32_t af[8][4];
    // Keep the original pair fragments across both products for the
    // residual. Each thread owns two channel pairs in two rows.
    uint32_t x0[16], x1[16];
    {
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const uint32_t row = 16 * wiw + (lane & 15);
        const uint32_t col = (u & 3) * 32 + (lane >> 4) * 16;
        const uint32_t ptr = sPu + (u >> 2) * 8192 + swz(row, col);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(x0[2 * u]), "=r"(x1[2 * u]), "=r"(x0[2 * u + 1]), "=r"(x1[2 * u + 1])
                     : "r"(ptr) : "memory");
      }
      float m0, m1, i0, i1;
      quadStats(x0, x1, m0, m1, i0, i1);
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        if constexpr (FOLD) {
          af[nb >> 1][(nb & 1) * 2]     = packH(fmaf(bflo(x0[nb]), i0, fmaf(-m0, i0, 0.25f)), fmaf(bfhi(x0[nb]), i0, fmaf(-m0, i0, 0.25f)));
          af[nb >> 1][(nb & 1) * 2 + 1] = packH(fmaf(bflo(x1[nb]), i1, fmaf(-m1, i1, 0.25f)), fmaf(bfhi(x1[nb]), i1, fmaf(-m1, i1, 0.25f)));
        } else {
          const float2 gm = __ldg(reinterpret_cast<const float2*>(p.gmG + 8 * nb + 2 * q));
          const float2 bt = __ldg(reinterpret_cast<const float2*>(p.btG + 8 * nb + 2 * q));
          af[nb >> 1][(nb & 1) * 2]     = packH(fmaf((bflo(x0[nb]) - m0) * i0, gm.x, bt.x), fmaf((bfhi(x0[nb]) - m0) * i0, gm.y, bt.y));
          af[nb >> 1][(nb & 1) * 2 + 1] = packH(fmaf((bflo(x1[nb]) - m1) * i1, gm.x, bt.x), fmaf((bfhi(x1[nb]) - m1) * i1, gm.y, bt.y));
        }
      }
    }
    float accA[64];
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    wgFence();
    chainRS128(accA, af, dwG);
    wgCommit();
    wgWait0();
    fenceF(accA);
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);

    // ---- Phase 1b: wait for sX (gathered), gate into af[8][4], run Wout WGMMA
    if (!PREFETCH || k == 0) {
      barWait(xFull + cw, ph);
      loadX();
    }
    // Opus 0f232ccd. The first tile needs a fence after all warps
    // read it. Later tiles have already crossed the store barriers.
    // Even on the last tile, Q reuses the buffer read by the
    // previous V store. Wait before the pair-store warpgroup barrier,
    // which orders every warp's Q writes after that read.
    if (PREFETCH) {
      if (k == 0 && nIter > 1) {
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        barSync(1 + cw);
      }
      if (issuer) {
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        if (k + 1 < nIter) issueX(k + 1);
      }
    }
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      auto unpack = [&](const uint32_t* x) {
        uint32_t v;
        if constexpr (X8) {
          const uint16_t e = x[nb >> 1] >> ((nb & 1) * 16);
          asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(v) : "h"(e));
        } else v = x[nb];
        return __half22float2(*reinterpret_cast<const __half2*>(&v));
      };
      const float2 a = unpack(xr0), b = unpack(xr1);
      af[nb >> 1][(nb & 1) * 2]     = packH(a.x * sg(accA[4 * nb]),     a.y * sg(accA[4 * nb + 1]));
      af[nb >> 1][(nb & 1) * 2 + 1] = packH(b.x * sg(accA[4 * nb + 2]), b.y * sg(accA[4 * nb + 3]));
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    wgFence();
    chainRS128(accA, af, dwOut);
    wgCommit();
    wgWait0();
    fenceF(accA);
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);

    // ---- Update pair in sP + keep exact bf16-rounded values in p0/p1 for col LN2
    uint32_t p0[16], p1[16];
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      uint32_t* r0 = reinterpret_cast<uint32_t*>(sP + (nb >> 3) * 8192 + swz(rl, (uint32_t)((nb & 7) * 16)) + 4 * q);
      uint32_t* r1 = r0 + 8 * 128 / 4;
      const uint32_t n0 = packB(bflo(x0[nb]) + accA[4 * nb],     bfhi(x0[nb]) + accA[4 * nb + 1]);
      const uint32_t n1 = packB(bflo(x1[nb]) + accA[4 * nb + 2], bfhi(x1[nb]) + accA[4 * nb + 3]);
      if constexpr (!QUAD) { *r0 = n0; *r1 = n1; }
      p0[nb] = n0; p1[nb] = n1;
    }
    if constexpr (QUAD) {
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const uint32_t row = 16 * wiw + (lane & 15);
        const uint32_t col = (u & 3) * 32 + (lane >> 4) * 16;
        const uint32_t ptr = sPu + (u >> 2) * 8192 + swz(row, col);
        asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
                     :: "r"(ptr), "r"(p0[2 * u]), "r"(p1[2 * u]), "r"(p0[2 * u + 1]), "r"(p1[2 * u + 1])
                     : "memory");
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + cw);
    if (issuer) {
      const CUtensorMap* mpMap = &p.mp;
      if constexpr (EDGE) { if (isEdge) mpMap = &p.mpEdge; }
      if constexpr (RETAIN) {
        // Keep the updated BF16 pair available across column attention.
        // This is a per-store hint and reserves no cache capacity.
        uint64_t policy;
        asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
#pragma unroll
        for (int sl = 0; sl < 2; ++sl)
          asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group.L2::cache_hint [%0, {%2, %3, %4}], [%1], %5;"
                       :: "l"(mpMap), "r"(sPu + sl * 8192u), "r"(64 * sl), "r"(b0), "r"(ar), "l"(policy) : "memory");
      } else {
#pragma unroll
        for (int sl = 0; sl < 2; ++sl)
          asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                       :: "l"(mpMap), "r"(sPu + sl * 8192u), "r"(64 * sl), "r"(b0), "r"(ar) : "memory");
      }
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }

    {
      float m0, m1, i0, i1;
      if constexpr (QUAD) {
        // Reuse the BF16-rounded registers. This changes FP32 reduction order.
        quadStats(p0, p1, m0, m1, i0, i1);
      } else {
        // Match gin90's half-warp LayerNorm on the rounded pair.
        const int l16 = lane & 15;
        float savedM = 0.f, savedR = 0.f;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          const int row = 16 * wiw + u + (lane >> 4) * 8;
          const uint32_t off = (l16 >> 3) * 8192 + swz(row, (l16 & 7) * 16);
          const uint4 x = *reinterpret_cast<const uint4*>(sP + off);
          const float v[8] = {bflo(x.x), bfhi(x.x), bflo(x.y), bfhi(x.y),
                              bflo(x.z), bfhi(x.z), bflo(x.w), bfhi(x.w)};
          float sum = 0.f;
#pragma unroll
          for (int e = 0; e < 8; ++e) sum += v[e];
#pragma unroll
          for (int delta = 8; delta; delta >>= 1) sum += __shfl_xor_sync(~0u, sum, delta);
          const float mean = sum * (1.f / 128);
          float ss = 0.f;
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            const float d = v[e] - mean;
            ss = fmaf(d, d, ss);
          }
#pragma unroll
          for (int delta = 8; delta; delta >>= 1) ss += __shfl_xor_sync(~0u, ss, delta);
          const float inv = rsqrtf(ss * (1.f / 128) + 1e-5f);
          if (l16 == u) { savedM = mean; savedR = inv; }
        }
        m0 = __shfl_sync(~0u, savedM, g); m1 = __shfl_sync(~0u, savedM, g + 16);
        i0 = __shfl_sync(~0u, savedR, g); i1 = __shfl_sync(~0u, savedR, g + 16);
      }
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        if constexpr (FOLD) {
          const uint32_t h0 = packH(fmaf(bflo(p0[nb]), i0, fmaf(-m0, i0, 0.25f)), fmaf(bfhi(p0[nb]), i0, fmaf(-m0, i0, 0.25f)));
          const uint32_t h1 = packH(fmaf(bflo(p1[nb]), i1, fmaf(-m1, i1, 0.25f)), fmaf(bfhi(p1[nb]), i1, fmaf(-m1, i1, 0.25f)));
          af[nb >> 1][(nb & 1) * 2]     = h0;
          af[nb >> 1][(nb & 1) * 2 + 1] = h1;
        } else {
          const int c = 8 * nb + 2 * q;
          const float2 gm = __ldg(reinterpret_cast<const float2*>(p.gmQ + c));
          const float2 bt = __ldg(reinterpret_cast<const float2*>(p.btQ + c));
          const uint32_t h0 = packH(fmaf((bflo(p0[nb]) - m0) * i0, gm.x, bt.x), fmaf((bfhi(p0[nb]) - m0) * i0, gm.y, bt.y));
          const uint32_t h1 = packH(fmaf((bflo(p1[nb]) - m1) * i1, gm.x, bt.x), fmaf((bfhi(p1[nb]) - m1) * i1, gm.y, bt.y));
          af[nb >> 1][(nb & 1) * 2]     = h0;
          af[nb >> 1][(nb & 1) * 2 + 1] = h1;
        }
      }
    }

    // ---- Phase 2b: col Q, K, V WGMMAs (2 in flight), 3D TMA transposed scatter into col qkvgOut
    float accB[64];
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    wgFence();
    chainRS128(accA, af, dwQ); wgCommit();
    chainRS128(accB, af, dwK); wgCommit();

    auto epiStore = [&](int blk, float (&acc)[64], bool needWait, bool startNextP) {
      fenceF(acc);
      uint8_t* Ys = (K8 && Q8 && blk == 1) ? (sXY + 8192) : sXY;
      if (needWait) {
        if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        barSync(1 + cw);
      }
      if constexpr (VT) if ((MIXED || p.packed) && (blk == 1 || blk == 2)) {
        if (blk == 1) gin90::packKeys(Ys, acc, rl, q);
        else if constexpr (MIXED) gin90::halfTile(su(Ys), acc, 1.f, wiw, lane);
        else gin90::packTransposedV(Ys, acc, p.vs, wiw, g, q);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        barSync(1 + cw);
        if (issuer) {
          if (MIXED && blk == 2) gin90::storeMixedV(&p.mo, su(Ys), b0, ar, p.tilesRow);
          else gin90::storePacked(blk == 1 ? &p.packedK : &p.mo, su(Ys), b0, ar, p.tilesRow, blk == 1);
        }
        return;
      }
      if (K8 && (blk == 1 || (Q8 && blk == 0))) {
        const float sc8 = blk ? 4.f : p.q8s;
        const uint32_t sw = (uint32_t)(rl & 7);
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const uint32_t off = (((uint32_t)(nb >> 1) ^ sw) << 4) + ((uint32_t)(nb & 1) << 3) + 2u * q;
          const __nv_fp8x2_e4m3 e0(make_float2(sc8 * acc[4 * nb],     sc8 * acc[4 * nb + 1])),
                                e1(make_float2(sc8 * acc[4 * nb + 2], sc8 * acc[4 * nb + 3]));
          *reinterpret_cast<uint16_t*>(Ys + rl * 128 + off)       = *reinterpret_cast<const uint16_t*>(&e0);
          *reinterpret_cast<uint16_t*>(Ys + (rl + 8) * 128 + off) = *reinterpret_cast<const uint16_t*>(&e1);
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        barSync(1 + cw);
        if (issuer) {
          if constexpr (EDGE) {
            if (isEdge) {
#pragma unroll
              for (int r = 0; r < 4; ++r) {
                if (ar + r < p.n)
                  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                               :: "l"(&p.mo8Edge), "r"(su(Ys) + (uint32_t)(r * 2048)), "r"(256 * blk), "r"(ar + r), "r"(b0) : "memory");
              }
            } else {
              asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                           :: "l"(&p.mo8), "r"(su(Ys)), "r"(256 * blk), "r"(ar), "r"(b0) : "memory");
            }
          } else {
            asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                         :: "l"(&p.mo8), "r"(su(Ys)), "r"(256 * blk), "r"(ar), "r"(b0) : "memory");
          }
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
          if (startNextP && k + 1 < nIter) {
            asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
            issueP(k + 1);
          }
        }
        return;
      }
      if constexpr (VT) if (blk == 2) {
        gin90::packTransposedV(Ys, acc, p.vs, wiw, g, q);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        barSync(1 + cw);
        if (issuer) {
          asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                       :: "l"(&p.mo), "r"(su(Ys)), "r"(0), "r"(ar * 2), "r"(b0) : "memory");
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        }
        return;
      }

      const float vs = blk == 2 ? p.vs : 1.f;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const uint32_t off = (uint32_t)(nb >> 3) * 8192u + ((uint32_t)((nb & 7) ^ (rl & 7)) << 4) + 4u * q;
        *reinterpret_cast<uint32_t*>(Ys + off + rl * 128)       = packH(vs * acc[4 * nb],     vs * acc[4 * nb + 1]);
        *reinterpret_cast<uint32_t*>(Ys + off + (rl + 8) * 128) = packH(vs * acc[4 * nb + 2], vs * acc[4 * nb + 3]);
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      barSync(1 + cw);
      if (issuer) {
        if constexpr (EDGE) {
          if (isEdge) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
              if (ar + r < p.n) {
                asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                             :: "l"(&p.moEdge), "r"(su(Ys) + (uint32_t)(r * 2048)),         "r"(blk * 128),      "r"(ar + r), "r"(b0) : "memory");
                asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                             :: "l"(&p.moEdge), "r"(su(Ys) + 8192u + (uint32_t)(r * 2048)), "r"(blk * 128 + 64), "r"(ar + r), "r"(b0) : "memory");
              }
            }
          } else {
            asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                         :: "l"(&p.mo), "r"(su(Ys)),         "r"(blk * 128),      "r"(ar), "r"(b0) : "memory");
            asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                         :: "l"(&p.mo), "r"(su(Ys) + 8192u), "r"(blk * 128 + 64), "r"(ar), "r"(b0) : "memory");
          }
        } else {
          asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                       :: "l"(&p.mo), "r"(su(Ys)),         "r"(blk * 128),      "r"(ar), "r"(b0) : "memory");
          asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                       :: "l"(&p.mo), "r"(su(Ys) + 8192u), "r"(blk * 128 + 64), "r"(ar), "r"(b0) : "memory");
        }
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        if (startNextP && k + 1 < nIter) {
          asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
          issueP(k + 1);
        }
      }
    };

    // Move the prefetched tile into registers before reusing its
    // shared buffer for Q, K and V stores.
    if (PREFETCH && k + 1 < nIter) {
      barWait(xFull + cw, (k + 1) & 1);
      loadX();
      barSync(1 + cw);
    }
    wgWait1();
    epiStore(0, accA, false, true);

    wgFence();
    chainRS128(accA, af, dwV); wgCommit();

    wgWait1();
    epiStore(1, accB, !(K8 && Q8), false);

    float ab[4];
    const uint64_t dwb = desc(su(sWb));
    wgFence();
    gin90::chainRS8(ab, af, (uint32_t)dwb, (uint32_t)(dwb >> 32));
    wgCommit();
    wgWait1();
    epiStore(2, accA, true, false);
    wgWait0();
    fenceF(ab);
    // Bias is indexed by the original pair coordinates, independently
    // of which axis spans the tile. Packed VT can defer the transpose.
    const int i = VT ? b0 : ar + ((EDGE && isEdge) ? wiw : 0);
    if (q < 2 && i < p.n) {
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const int j = (VT ? ar : b0) + ((EDGE && isEdge) ? g : (int)rl) + 8 * r;
        if (j < p.n) {
          const int ii = p.swap ? j : i, jj = p.swap ? i : j;
#pragma unroll
          for (int e = 0; e < 2; ++e)
            p.bias[((size_t)(2*q + e) * p.n + ii) * p.stride + jj] = __float2half(LOG2E * ab[2*r + e]);
        }
      }
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    if (!PREFETCH && issuer && k + 1 < nIter) {
      asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      issueX(k + 1);
    }
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
#endif
}

template <bool K8, bool Q8, bool RETAIN, bool PREFETCH = RETAIN, bool FOLD = false, bool QUAD = false, bool X8 = false, class P>
inline void launchGG(const P& p, unsigned grid) {
  static LF_TLS bool attr = false;
  if (!attr) {
    smemAttrNamed((goutgGin90K<K8, Q8, P, RETAIN, PREFETCH, FOLD, QUAD, X8>), (size_t)LayGG::SMEM, "gout90::goutgGin90K");
    attr = true;
  }
  goutgGin90K<K8, Q8, P, RETAIN, PREFETCH, FOLD, QUAD, X8><<<grid, LayGG::NTHR, LayGG::SMEM, STREAM>>>(p);
}

inline LF_TLS bool foldBridge = false;
inline bool runGateGin(const half* gathered, const half* Wout, float* pair, int n, bool swapBias, gin90::FuseGin& col) {
  const size_t rows = (size_t)n * n;
  const fl90::GateOut& go = fl90::GATE_OUT;
  if (!go.att || go.qb || n < 64 || col.heads != 4 || !col.out || !col.bias) return false;
  static const bool k8on = fp8TriHopper() && !(getenv("AF3_K8") && !atoi(getenv("AF3_K8")));
  static const bool q8on = !(getenv("AF3_Q8") && !atoi(getenv("AF3_Q8")));
  const bool k8 = k8on;
  const bool q8 = k8 && q8on && col.qs > 0.f;
  const int tail = n & 63;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  const int wavesPlain = (n * ((n + 63) / 64) + LayGG::RW * sms - 1) / (LayGG::RW * sms);
  const int wavesEdge  = (n * (n / 64) + (n + 3) / 4 + LayGG::RW * sms - 1) / (LayGG::RW * sms);
  const bool useEdge = (tail >= 1 && tail <= 16 && n >= 64 && wavesEdge < wavesPlain);

  static const bool allowColVT = !getenv("AF3_DISABLE_COL_PV8T");
  const bool vt = go.transposedV && k8 && q8 && allowColVT;
  if (go.gathered8 && (!vt || go.mixedKV || sms != 114 || !fl90::packedKV(n) || getenv("AF3_DISABLE_GG_QUAD"))) return false;
  const bool fold = foldBridge && sms == 114 && n >= 200 && (!k8 || q8) &&
                    (n <= 272 || (gin90::foldGrid && vt && n <= 1400));
  auto fillBase = [&](auto& p, int tilesRow, int tiles) {
    constexpr bool VT = std::is_base_of_v<ParamsGGVT, std::decay_t<decltype(p)>>;
    constexpr bool MIXED = std::is_same_v<std::decay_t<decltype(p)>, ParamsGGMixed>;
    const uint64_t N = n;
    if constexpr (VT) {
      // The input and updated pair share [a][b][128] coordinates.
      if (go.gathered8)
        p.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gathered, {128, N, N},
                          {128, N * 128}, {128, 1, 64}, CU_TENSOR_MAP_SWIZZLE_128B);
      else
        p.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gathered, {128, N, N},
                          {256, N * 256}, {64, 1, 64}, CU_TENSOR_MAP_SWIZZLE_128B);
      p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {128, N, N},
                        {256, N * 256}, {64, 1, 64}, CU_TENSOR_MAP_SWIZZLE_128B);
    } else {
      p.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gathered,
                        { (uint64_t)C, rows, 1 }, { (uint64_t)C * 2, rows * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
      p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair,
                        { (uint64_t)C, (uint64_t)n, (uint64_t)n }, { (uint64_t)C * 2, (uint64_t)n * C * 2 },
                        { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    }
    p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(Wout, C, C),
                      { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    if (fold) {
      p.mwg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gin90::foldZeroSumRows(go.Wq, gin90::NQ, 384, 128, go.gamma, go.beta),
                         { (uint64_t)C, (uint64_t)128, 1 }, { (uint64_t)C * 2, (uint64_t)128 * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
      p.mwqkv = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gin90::foldZeroSumRows(col.Wq, gin90::NQ, 0, 384, col.g_gin, col.b_gin),
                           { (uint64_t)C, (uint64_t)384, 1 }, { (uint64_t)C * 2, (uint64_t)384 * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    } else {
      p.mwg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(go.Wq, C, gin90::NQ),
                         { (uint64_t)C, (uint64_t)gin90::NQ, 1 }, { (uint64_t)C * 2, (uint64_t)gin90::NQ * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
      p.mwqkv = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(col.Wq, C, gin90::NQ),
                           { (uint64_t)C, (uint64_t)gin90::NQ, 1 }, { (uint64_t)C * 2, (uint64_t)gin90::NQ * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    }
    if constexpr (MIXED) {
      p.packed = true;
      col.mixedKV = gin90::mixedMaps(p.mo8, p.packedK, p.mo, col.out, N);
    } else if constexpr (VT) {
      // Q/K are contiguous in a. Use the half-output descriptor slot
      // for V in [b][key tile][channel][permuted key] order.
      p.mo8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, col.out, {1024, N, N},
                         {1024, 1024 * N}, {128, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
      const uint64_t nt = tilesRow;
      p.packed = fl90::packedKV(n);
      if (p.packed) {
        p.mo8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, col.out, {128, N, N},
                           {128, 128 * N}, {128, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
        gin90::packedMaps(p.packedK, p.mo, col.transposedV, N * nt);
      }
      else p.mo = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, col.transposedV, {64, 128 * nt, N},
                        {64, 8192 * nt}, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_64B);
    } else {
      p.mo = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, col.out,
                        { (uint64_t)gin90::NQ, (uint64_t)n, (uint64_t)n },
                        { (uint64_t)gin90::NQ * 2, (uint64_t)n * gin90::NQ * 2 },
                        { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
      if (k8) {
        p.mo8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, col.out,
                           { (uint64_t)gin90::NQ * 2, (uint64_t)n, (uint64_t)n },
                           { (uint64_t)gin90::NQ * 2, (uint64_t)n * gin90::NQ * 2 },
                           { 128, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
      }
    }
    if (fold) {
      p.mwb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gin90::foldZeroSumRows(col.Wb, 16, 0, 8, col.g_gin, col.b_gin),
                         {128, 8, 1}, {256, 2048}, {64, 8, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    } else {
      p.mwb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(col.Wb, C, 16),
                         {128, 16, 1}, {256, 4096}, {64, 8, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    }
    p.gmG = go.gamma; p.btG = go.beta; p.gmQ = col.g_gin; p.btQ = col.b_gin;
    p.bias = col.bias;
    p.n = n; p.tilesRow = tilesRow; p.tiles = tiles; p.stride = col.stride;
    p.vs = gin90::vScale(n, sms, k8, q8);
    col.scaledV = p.vs != 1.f;
    // With packed column K/V, write adjacent bias elements and let
    // the consumer transpose its shared-memory fragments on load.
    col.biasT = VT && !swapBias && fl90::packedKV(n) && !getenv("AF3_DISABLE_BIAS_T");
    p.swap = (swapBias != VT) && !col.biasT; p.q8s = q8 ? (0.25f * col.qs) : 0.f;
  };

  // At 272 tokens the pair takes just over 18 MiB of the 50 MiB L2.
  const bool retain = sms == 114 && n >= 200 && n <= 272;
  // Gather prefetch wins consistently through 544 tokens on H100 PCIe.
  const bool look = sms == 114 && n >= 200 && n <= 544;
  auto dispatch = [&](auto& p) {
    const unsigned grid = (unsigned)std::min((p.tiles + LayGG::RW - 1) / LayGG::RW, sms);
    if (fold && k8) launchGG<true, true, true, true, true>(p, grid);
    else if (fold) launchGG<false, false, true, true, true>(p, grid);
    else if (k8 && !q8) launchGG<true, false, false>(p, grid);
    else if (retain && k8) launchGG<true, true, true>(p, grid);
    else if (retain) launchGG<false, false, true>(p, grid);
    else if (look && k8) launchGG<true, true, false, true>(p, grid);
    else if (look) launchGG<false, false, false, true>(p, grid);
    else if (k8) launchGG<true, true, false>(p, grid);
    else launchGG<false, false, false>(p, grid);
  };

  // Keep the original weight and normalization path. Only the
  // output layout and the direction of the 64-position tiles change.
  if (go.mixedKV && k8 && q8) {
    ParamsGGMixed p{};
    const int tiles = (n + 63) / 64;
    fillBase(p, tiles, n * tiles);
    launchGG<true, true, false, true>(p, sms);
    col.k8 = k8; col.q8 = q8; col.done = true;
    return true;
  }
  // The row kernel has finished reading its V tile on this stream.
  // Its non-null pointer also proves full-grid scaled 8-bit --approx
  // eligibility, including AF3_DISABLE_PV8T and the 114-SM check.
  if (vt) {
    ParamsGGVT p{};
    const uint64_t tiles = (n + 63) / 64;
    col.transposedV = go.transposedV;
    fillBase(p, tiles, n * tiles);
#ifdef LF_AF3_RING
    if (fl90::approx && sms == 114 && p.packed && !getenv("AF3_DISABLE_GG_QUAD")) {
      if (go.gathered8) {
        if (fold) launchGG<true, true, false, true, true, true, true>(p, sms);
        else launchGG<true, true, false, true, false, true, true>(p, sms);
      } else if (fold) launchGG<true, true, false, true, true, true>(p, sms);
      else launchGG<true, true, false, true, false, true>(p, sms);
    } else
#endif
    if (fold) launchGG<true, true, false, true, true>(p, sms);
    else launchGG<true, true, false, true>(p, sms);
    col.k8 = k8; col.q8 = q8; col.done = true;
    return true;
  }
  if (useEdge) {
    ParamsGGE p{};
    const int bodyTilesRow = n / 64, bodyTiles = n * bodyTilesRow, edgeTiles = (n + 3) / 4;
    fillBase(p, bodyTilesRow, bodyTiles + edgeTiles);
    p.bodyTiles = edgeTiles;   // edge tiles run first (t < edgeTiles) so they never sit in the tail wave
    p.mxEdge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gathered,
                          { (uint64_t)C, (uint64_t)n, (uint64_t)n }, { (uint64_t)C * 2, (uint64_t)n * C * 2 },
                          { 64, 16, 4 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mpEdge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair,
                          { (uint64_t)C, (uint64_t)n, (uint64_t)n }, { (uint64_t)C * 2, (uint64_t)n * C * 2 },
                          { 64, 16, 4 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.moEdge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, col.out,
                          { (uint64_t)gin90::NQ, (uint64_t)n, (uint64_t)n },
                          { (uint64_t)gin90::NQ * 2, (uint64_t)n * gin90::NQ * 2 },
                          { 64, 1, 16 }, CU_TENSOR_MAP_SWIZZLE_128B);
    if (k8) {
      p.mo8Edge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, col.out,
                             { (uint64_t)gin90::NQ * 2, (uint64_t)n, (uint64_t)n },
                             { (uint64_t)gin90::NQ * 2, (uint64_t)n * gin90::NQ * 2 },
                             { 128, 1, 16 }, CU_TENSOR_MAP_SWIZZLE_128B);
    }
    dispatch(p);
    col.k8 = k8; col.q8 = q8; col.done = true;
    return true;
  }

  ParamsGG p{};
  const int tilesRow = (n + 63) / 64;
  fillBase(p, tilesRow, n * tilesRow);
  dispatch(p);
  col.k8 = k8; col.q8 = q8; col.done = true;
  return true;
}
