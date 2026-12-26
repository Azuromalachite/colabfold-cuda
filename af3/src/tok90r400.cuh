// Token attention at 385 to 400 tokens with --approx, five samples and 16 heads, on a card of 132 SMs or more: seven query tiles
// by five samples by 16 heads in 128 blocks, one an SM - one wave - where three query tiles a block take 240 and two take
// more waves. Each block holds two or three query tiles' bias and one or two samples' K and V, chosen so that the fewest
// bytes are read (a block's list below); weights and sums in 16 bits under the overflow check, V at 1/512 and the sum of the
// weights from a column of ones at 1/512 beside it. E8: the output e4m3 at p.e8, for an FP8 output projection.
// From the H100 branch: tok90R400_128ctaK (2316db6c, with Zhen Cao's fence, 29ff53d5). Made by a script from its source.
// (included by tok90.cuh inside namespace tk90, a card's own units only)
namespace r400 {
struct LayR400_128 {
  static constexpr int K_SZ   = 8192;                     // 64 rows x 128 B (48-ch SW128 one-box K)
  static constexpr int V_SZ   = 8192;                     // 64 rows x 128 B (48-ch SW128 one-box V + chunk-6 1/256 ONES)
  static constexpr int KV_SZ  = K_SZ + V_SZ;              // 16,384 B
  static constexpr int STAGE  = 5 * BIAS_B + KV_SZ;       // 57,344 B (covers both 5 bias+1 KV and 3 bias+2 KV = 57,344 B)
  static constexpr int BIAS_T = BQ * 16 * 2;              //  2,048 B
  static constexpr int K_T    = 2048;                     // 16 rows x 128 B (SW128 tail K)
  static constexpr int V_T    = 2048;                     // 16 rows x 128 B (SW128 tail V + chunk-6 1/256 ONES)
  static constexpr int KV_T   = K_T + V_T;                //  4,096 B
  static constexpr int TAIL   = 5 * BIAS_T + KV_T;        // 14,336 B (covers 3*2048 + 2*4096 = 14,336 B)
  static constexpr int OFF_T  = 3 * STAGE;                // 172,032 B
  static constexpr int QGS    = OFF_T + TAIL;             // 186,368 B
  static constexpr int BARS   = QGS + 5 * KV_B;           // 217,088 B
  static constexpr int BYTES  = BARS + 64;                // 217,152 B <= 232,448 B
  static constexpr int THREADS = 640;                     // 5 consumer WGs, 1 CTA/SM, 96 regs/t native
};
__host__ __device__ constexpr uint32_t r400PackA(int nB, int q0, int q1, int q2, int q3, int q4, int nS, int s0, int s1, int nAct) {
  return (uint32_t)nB | ((uint32_t)q0 << 3) | ((uint32_t)q1 << 6) | ((uint32_t)q2 << 9) |
         ((uint32_t)q3 << 12) | ((uint32_t)q4 << 15) | ((uint32_t)nS << 18) |
         ((uint32_t)s0 << 20) | ((uint32_t)s1 << 23) | ((uint32_t)nAct << 26);
}
__host__ __device__ constexpr uint32_t r400PackB(int s0, int s1, int s2, int s3, int s4, int b0, int b1, int b2, int b3, int b4) {
  return (uint32_t)(s0 | (s1 << 1) | (s2 << 2) | (s3 << 3) | (s4 << 4)) |
         ((uint32_t)b0 << 5) | ((uint32_t)b1 << 8) | ((uint32_t)b2 << 11) | ((uint32_t)b3 << 14) | ((uint32_t)b4 << 17);
}
#if LF_FL90
// 2^(s - u - 18), u the row's whole-number peak folded into b (b = -u 2^-18): a relu fused multiply-add that lands on the
// bits of a half, then a shift into its exponent
FL90_DEVI uint32_t ex2Fold(uint32_t s, uint32_t b) {
  uint32_t r, q;
  asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(s), "r"(0x00400040u), "r"(b));
  asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(q) : "r"(r));
  return q;
}
struct Acc {
  uint32_t o0[8], o1[4], ol[2];
  FL90_DEVI void zero() {
#pragma unroll
    for (int i = 0; i < 8; ++i) o0[i] = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) o1[i] = 0u;
    ol[0] = 0u; ol[1] = 0u;
  }
  FL90_DEVI void fence() { tokFenceH8(o0); fenceH4(o1); asm volatile("" : "+r"(ol[0]), "+r"(ol[1])); }
  FL90_DEVI void scaleH(__half2 c0h, __half2 c1h) {
#pragma unroll
    for (int et = 0; et < 4; ++et) { o0[2 * et] = asU32(__hmul2(asH2(o0[2 * et]), c0h)); o0[2 * et + 1] = asU32(__hmul2(asH2(o0[2 * et + 1]), c1h)); }
#pragma unroll
    for (int et = 0; et < 2; ++et) { o1[2 * et] = asU32(__hmul2(asH2(o1[2 * et]), c0h)); o1[2 * et + 1] = asU32(__hmul2(asH2(o1[2 * et + 1]), c1h)); }
    ol[0] = asU32(__hmul2(asH2(ol[0]), c0h));
    ol[1] = asU32(__hmul2(asH2(ol[1]), c1h));
  }
  FL90_DEVI void scale(float c0, float c1) { scaleH(__float2half2_rn(c0), __float2half2_rn(c1)); }
  FL90_DEVI void mma56(const uint32_t* z, uint64_t dv128) { mmaO56_H(o0, o1, ol, z, dv128); }
  FL90_DEVI void checkOvf(uint32_t ovfBad = 0u, int i0 = 0, int i1 = 0, int n = 1, unsigned* pvOvf = nullptr) const {
    auto leaf = [](uint32_t a, uint32_t b) { return __hmax2_nan(__habs2(asH2(a)), __habs2(asH2(b))); };
    auto step = [](__half2 acc, uint32_t a, uint32_t b) { return __hmax2_nan(__hmax2_nan(__habs2(asH2(a)), __habs2(asH2(b))), acc); };
    uint32_t oBad = 0u;
    if (i0 < n) {
      const __half2 m0 = __hmax2_nan(__hmax2_nan(step(leaf(o0[0], o0[2]), o0[4], o0[6]), leaf(o1[0], o1[2])), __habs2(asH2(ol[0])));
      oBad |= tokExpCarry2(asU32(m0));
    }
    if (i1 < n) {
      const __half2 m1 = __hmax2_nan(__hmax2_nan(step(leaf(o0[1], o0[3]), o0[5], o0[7]), leaf(o1[1], o1[3])), __habs2(asH2(ol[1])));
      oBad |= tokExpCarry2(asU32(m1));
    }
    if (((oBad | ovfBad) & 0x80008000u) && pvOvf) atomicExch(pvOvf, 1u);
  }
  FL90_DEVI void loadL(float& l0, float& l1) const {
    l0 = __low2float(asH2(ol[0]));
    l1 = __low2float(asH2(ol[1]));
  }
  FL90_DEVI void load4(int et, float& a0, float& a1, float& b0, float& b1) const {
    const float2 p0 = __half22float2(asH2(et < 4 ? o0[2 * et]     : o1[2 * (et - 4)]));
    const float2 p1 = __half22float2(asH2(et < 4 ? o0[2 * et + 1] : o1[2 * (et - 4) + 1]));
    a0 = p0.x; a1 = p0.y; b0 = p1.x; b1 = p1.y;
  }
};
template <int KEYS, int FIRST_M>
FL90_DEVI void softmaxPV(uint32_t* S, Acc& acc,
                                __half2& peaks, __half2& threshold, uint32_t& bFold, uint32_t& ovfBad,
                                uint32_t v64Lo, int i0, int i1, int n) {
  __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
  for (int nb = 1; nb < KEYS / 8; ++nb) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
  if (FIRST_M || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
    __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
    both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
    both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
    const float2 sf = __half22float2(both);
    const __half2 uTile = __halves2half2(__float2half_ru(ceilf(sf.x) - 18.f), __float2half_ru(ceilf(sf.y) - 18.f));
    const __half2 uNew = FIRST_M ? uTile : __hmax2_nan(peaks, uTile);
    const float2 uf = __half22float2(uNew);
    const bool b0 = (uf.x != -INFINITY) && !(uf.x >= -8176.f && uf.x <= 32720.f);
    const bool b1 = (uf.y != -INFINITY) && !(uf.y >= -8176.f && uf.y <= 32720.f);
    if (b0 && i0 < n) ovfBad |= 0x00008000u;
    if (b1 && i1 < n) ovfBad |= 0x80000000u;
    const __half2 kLow = __float2half2_rn(-8192.f);
    if constexpr (!FIRST_M) {
      uint32_t sc;
      asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc)
          : "r"(asU32(__hsub2(__hmax2(peaks, kLow), __hmax2(uNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
      asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
      const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
      acc.scaleH(__low2half2(sch), __high2half2(sch));
    }
    threshold = __halves2half2(__float2half_rd(uf.x + 22.5f), __float2half_rd(uf.y + 22.5f));
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(bFold) : "r"(asU32(__hmax2(uNew, kLow))), "r"(0x80408040u));
    peaks = uNew;
  }
  const uint32_t b0 = asU32(__low2half2(asH2(bFold)));
  const uint32_t b1 = asU32(__high2half2(asH2(bFold)));
  acc.fence();
#pragma unroll
  for (int kk = 0; kk < KEYS / 16; ++kk) {
    uint32_t* z = S + 4 * kk;
    z[0] = ex2Fold(z[0], b0);
    z[1] = ex2Fold(z[1], b1);
    z[2] = ex2Fold(z[2], b0);
    z[3] = ex2Fold(z[3], b1);
    asm volatile("" : "+r"(z[0]), "+r"(z[1]), "+r"(z[2]), "+r"(z[3]) :: "memory");
    wgFence();
    // (the V tile in one 128-byte-swizzled box, the ones in its spare chunk: 16 rows = 128 units a step)
    constexpr uint64_t D128_HI = ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
    acc.mma56(z, D128_HI | (uint64_t)(v64Lo + (uint32_t)(kk * 128)));
  }
  wgCommit();
}
#endif
template <bool E8>
__global__ void __launch_bounds__(LayR400_128::THREADS, 1) tok90R400_128ctaK(const __grid_constant__ R2TailParams p) {
#if LF_FL90
  using L = LayR400_128;
  constexpr int Wd = 16 * D;
  constexpr int KV_T_BYTES = 16 * D * 2; // 1,536 B transferred by {48, 16, 1} f16 TMA
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full  = reinterpret_cast<uint64_t*>(smem + L::BARS); // 0..2 full stages, 3 tail
  uint64_t* qFull = full + 4;                                    // 0: Q full, 1: G full
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), warp = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int n = p.n, h = (int)blockIdx.x, blk = (int)blockIdx.y;

  // ChatGPT bias-minimal 3;3+2;2+2 cover (5-WG blocks first)
  uint32_t pa, pb;
  switch (blk) {
    case 0: pa = r400PackA(3, 0,1,2,0,0, 2, 0,3, 5); pb = r400PackB(0,0,0,1,1, 0,1,2,1,2); break; // A012 / D12
    case 1: pa = r400PackA(3, 0,1,6,0,0, 2, 1,3, 5); pb = r400PackB(0,0,0,1,1, 0,1,2,0,2); break; // B016 / D06
    case 2: pa = r400PackA(3, 2,3,4,0,0, 2, 0,2, 5); pb = r400PackB(0,0,1,1,1, 1,2,0,1,2); break; // A34 / C234
    case 3: pa = r400PackA(3, 3,4,5,0,0, 2, 1,3, 5); pb = r400PackB(0,0,1,1,1, 1,2,0,1,2); break; // B45 / D345
    case 4: pa = r400PackA(2, 5,6,0,0,0, 2, 0,2, 4); pb = r400PackB(0,0,1,1,0, 0,1,0,1,0); break; // A56 / C56
    case 5: pa = r400PackA(2, 2,3,0,0,0, 2, 1,4, 4); pb = r400PackB(0,0,1,1,0, 0,1,0,1,0); break; // B23 / E23
    case 6: pa = r400PackA(2, 0,1,0,0,0, 2, 2,4, 4); pb = r400PackB(0,0,1,1,0, 0,1,0,1,0); break; // C01 / E01
    default:pa = r400PackA(3, 4,5,6,0,0, 1, 4,0, 3); pb = r400PackB(0,0,0,0,0, 0,1,2,0,0); break; // E456
  }
  const int nB   = (int)(pa & 7u);
  const int nS   = (int)((pa >> 18) & 3u);
  const int nAct = (int)((pa >> 26) & 7u);
  auto bQtOf  = [&](int i) { return (int)((pa >> (3 + 3 * i)) & 7u); };
  auto sRowOf = [&](int s) { return (int)((pa >> (20 + 3 * s)) & 7u); };
  auto wgSOf  = [&](int w) { return (int)((pb >> w) & 1u); };
  auto wgBOf  = [&](int w) { return (int)((pb >> (5 + 3 * w)) & 7u); };

  const int bOffFull = nB * BIAS_B;
  const int bOffTail = nB * L::BIAS_T;
  const int myS = (wg < nAct) ? wgSOf(wg) : 0;
  const int myB = (wg < nAct) ? wgBOf(wg) : 0;
  const int row = sRowOf(myS);
  const int qt  = bQtOf(myB);
  const int q0  = qt * BQ;
  const bool bPre = p.biasPre;

  // Seed chunk 6 (ones at 1/512) in all 3 full stages + 1 tail stage ONCE at startup
  for (int idx = tid; idx < nS * 208; idx += L::THREADS) {
    const int sv = idx / 208, rr = idx - sv * 208;
    int rowV; uint32_t base;
    if (rr < 192) { rowV = rr & 63; base = (uint32_t)((rr >> 6) * L::STAGE + bOffFull + sv * L::KV_SZ + L::K_SZ); }
    else          { rowV = rr - 192; base = (uint32_t)(L::OFF_T + bOffTail + sv * L::KV_T + L::K_T); }
    *reinterpret_cast<uint4*>(smem + base + rowV * 128 + ((6 ^ (rowV & 7)) << 4)) =
        make_uint4(0x18001800u, 0x18001800u, 0x18001800u, 0x18001800u);
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");

  const uint32_t fullTx = (uint32_t)(nB * BIAS_B + nS * 2 * KV_B);
  const uint32_t tailTx = (uint32_t)(nB * L::BIAS_T + nS * 2 * KV_T_BYTES);

  auto issueFull = [&](int t, int sl, bool needBias) {
    const uint32_t st = su(smem) + (uint32_t)(sl * L::STAGE);
    if (needBias) {
      barExpect(full + sl, fullTx);
      for (int i = 0; i < nB; ++i)
        tma3(st + (uint32_t)(i * BIAS_B), &p.mb, full + sl, t * BK, bQtOf(i) * BQ, h);
    }
    for (int s = 0; s < nS; ++s) {
      const uint32_t kv = st + (uint32_t)(bOffFull + s * L::KV_SZ);
      tma3(kv,           &p.mq48, full + sl, Wd + h * D,     t * BK, sRowOf(s));
      tma3(kv + L::K_SZ, &p.mq48, full + sl, 2 * Wd + h * D, t * BK, sRowOf(s));
    }
  };
  auto issueTail = [&](bool needBias) {
    const uint32_t stT = su(smem) + (uint32_t)L::OFF_T;
    if (needBias) {
      barExpect(full + 3, tailTx);
      for (int i = 0; i < nB; ++i)
        tma3(stT + (uint32_t)(i * L::BIAS_T), &p.mbT, full + 3, 6 * BK, bQtOf(i) * BQ, h);
    }
    for (int s = 0; s < nS; ++s) {
      const uint32_t kv = stT + (uint32_t)(bOffTail + s * L::KV_T);
      tma3(kv,          &p.mq48T, full + 3, Wd + h * D,     6 * BK, sRowOf(s));
      tma3(kv + L::K_T, &p.mq48T, full + 3, 2 * Wd + h * D, 6 * BK, sRowOf(s));
    }
  };

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n prefetch.tensormap [%2];\n"
                 "prefetch.tensormap [%3];\n prefetch.tensormap [%4];\n"
                 :: "l"(&p.mb), "l"(&p.mg), "l"(&p.mq48), "l"(&p.mbT), "l"(&p.mq48T));
#pragma unroll
    for (int i = 0; i < 4; ++i) barInit(full + i, 1);
    barInit(qFull + 0, 1);
    barInit(qFull + 1, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if (bPre) {
      // the first keys' bias only; the later ones leave with their keys and values, behind the queries (DANIAL, from WARP's #1081, #1088)
      barExpect(full, fullTx);
      for (int i = 0; i < nB; ++i)
        tma3(su(smem) + (uint32_t)(i * BIAS_B), &p.mb, full, 0, bQtOf(i) * BQ, h);
    }
  }
  __syncthreads();
  PDL_WAIT(); PDL_TRIGGER();
  if (wg >= nAct) return;

  if (tid == 0) {
    barExpect(qFull, (uint32_t)(nAct * KV_B));
    for (int w = 0; w < nAct; ++w)
      tma3(su(smem) + (uint32_t)(L::QGS + w * KV_B), &p.mg, qFull, h * D, bQtOf(wgBOf(w)) * BQ, sRowOf(wgSOf(w)));
  }
  if (tid == 32) {
    issueFull(0, 0, !bPre);
  }

  float2 qbb[6];
#pragma unroll
  for (int i = 0; i < 6; ++i)
    qbb[i] = p.qBias ? __ldg(reinterpret_cast<const float2*>(p.qBias + h * D + tig * 2) + i * 4) : make_float2(0.f, 0.f);
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  barWait(qFull, 0);
  if (tid == 64) { issueFull(1, 1, true); }
  uint32_t qa[3][4];
  const uint32_t qSu = su(smem) + (uint32_t)(L::QGS + wg * KV_B);
#pragma unroll
  for (int ks = 0; ks < 3; ++ks) {
    uint32_t r4[4];
    ldsm4x(r4, qSu + (uint32_t)(brow * 96 + 32 * ks + 16 * bkb));
    const float2 qb0 = qbb[2 * ks], qb1 = qbb[2 * ks + 1];
    auto sc2 = [&](uint32_t raw, float2 qb) -> uint32_t {
      const float2 f = __half22float2(asH2(raw));
      return pack2((f.x + qb.x) * qs, (f.y + qb.y) * qs);
    };
    qa[ks][0] = sc2(r4[0], qb0); qa[ks][1] = sc2(r4[1], qb0);
    qa[ks][2] = sc2(r4[2], qb1); qa[ks][3] = sc2(r4[3], qb1);
  }
  auto syncAct = [&]() {
    if (nAct == 5) __syncthreads();
    else asm volatile("barrier.cta.sync 1, %0;\n" :: "r"(nAct * 128) : "memory");
  };
  syncAct();
  if (tid == 0) {
    issueFull(2, 2, true);
  }
  if (tid == 32) {
    // (fable #766, CZ: every consumer thread has read its Q fragment from these bytes through the generic proxy and passed the
    //  barrier above; one proxy fence in the issuing thread orders those reads before the TMA write into the same bytes)
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barExpect(qFull + 1, (uint32_t)(nAct * KV_B));
    for (int w = 0; w < nAct; ++w)
      tma3(su(smem) + (uint32_t)(L::QGS + w * KV_B), &p.mg, qFull + 1, 3 * Wd + h * D, bQtOf(wgBOf(w)) * BQ, sRowOf(wgSOf(w)));
  }
  if (tid == 64) {
    issueTail(true);
  }

  Acc acc; acc.zero();
  float l0 = 0.f, l1 = 0.f;
  __half2 peaks = __float2half2_rn(-INFINITY), thresholdH{};
  uint32_t bFold = 0u, ovfBad = 0u;

  auto loadAndQK = [&](auto& S, uint32_t st, int t) {
    constexpr int keys = sizeof(S) / sizeof(uint32_t) * 4;
    constexpr bool compactT = (keys == 16);
    const uint32_t bS = st + (uint32_t)(myB * (compactT ? L::BIAS_T : BIAS_B));
    const uint32_t kS = st + (uint32_t)((compactT ? bOffTail : bOffFull) + myS * (compactT ? L::KV_T : L::KV_SZ));
    if constexpr (compactT) {
      uint32_t r4[4]; ldsm4x(r4, bS + brow * 32 + (((bkb ^ ((brow >> 2) & 1))) << 4));
      S[0] = r4[0]; S[1] = r4[1]; S[2] = r4[2]; S[3] = r4[3];
    } else {
#pragma unroll
      for (int nb = 0; nb < 8; nb += 2) {
        uint32_t r4[4]; ldsm4x(r4, bS + brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4));
        S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
      }
    }
    if constexpr (keys < BK) {
#pragma unroll
      for (int nb = 0; nb < 2; ++nb) {
        const int jg = t * BK + nb * 8 + tig * 2;
        if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
        if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
      }
    }
    fenceR(S); wgFence();
    const uint64_t dk = desc128(kS);
    if constexpr (keys == 16) { mmaSTail(S, qa[0], dk); mmaSTail(S, qa[1], dk + 2ull); mmaSTail(S, qa[2], dk + 4ull); }
    else                      { mmaS(S, qa[0], dk); mmaS(S, qa[1], dk + 2ull); mmaS(S, qa[2], dk + 4ull); }
    wgCommit();
  };
  auto doPV = [&](auto& S, uint32_t st, auto keysTag, auto firstTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value;
    constexpr int FIRST_M = decltype(firstTag)::value;
    constexpr bool compactT = (keys == 16);
    fenceR(S);
    const uint32_t vS = st + (uint32_t)((compactT ? bOffTail : bOffFull) + myS * (compactT ? L::KV_T : L::KV_SZ) + (compactT ? L::K_T : L::K_SZ));
    softmaxPV<keys, FIRST_M>(S, acc, peaks, thresholdH, bFold, ovfBad, (uint32_t)desc128(vS),
                                                q0 + warp * 16 + g, q0 + warp * 16 + g + 8, n);
  };

  const uint32_t st0 = su(smem), st1 = st0 + (uint32_t)L::STAGE, st2 = st0 + (uint32_t)(2 * L::STAGE), stT = st0 + (uint32_t)L::OFF_T;
  uint32_t S0[16], S1[16];

  barWait(full + 0, 0); loadAndQK(S0, st0, 0); wgWait0();
  doPV(S0, st0, std::integral_constant<int, 64>{}, std::integral_constant<int, 1>{});

  barWait(full + 1, 0); loadAndQK(S1, st1, 1); wgWait1(); acc.fence(); syncAct();
  if (tid == 0) { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); issueFull(3, 0, true); }
  wgWait0();
  doPV(S1, st1, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{});

  barWait(full + 2, 0); loadAndQK(S0, st2, 2); wgWait1(); acc.fence(); syncAct();
  if (tid == 0) { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); issueFull(4, 1, true); }
  wgWait0();
  doPV(S0, st2, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{});

  barWait(full + 0, 1); loadAndQK(S1, st0, 3); wgWait1(); acc.fence(); syncAct();
  if (tid == 0) { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); issueFull(5, 2, true); }
  wgWait0();
  doPV(S1, st0, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{});

  barWait(full + 1, 1); loadAndQK(S0, st1, 4); wgWait0(); acc.fence();
  doPV(S0, st1, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{});

  barWait(full + 2, 1); loadAndQK(S1, st2, 5); wgWait0(); acc.fence();
  doPV(S1, st2, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{});

  barWait(full + 3, 0);
  uint32_t St[4];
  loadAndQK(St, stT, 6); wgWait0(); acc.fence();
  doPV(St, stT, std::integral_constant<int, 16>{}, std::integral_constant<int, 0>{});

  barWait(qFull + 1, 0);
  uint32_t ga[6], gb[6];
#pragma unroll
  for (int ks = 0; ks < 3; ++ks) {
    uint32_t r4[4]; ldsm4x(r4, qSu + (uint32_t)(brow * 96 + 32 * ks + 16 * bkb));
    ga[2 * ks] = r4[0]; gb[2 * ks] = r4[1]; ga[2 * ks + 1] = r4[2]; gb[2 * ks + 1] = r4[3];
  }
  wgWait0(); acc.fence();
  acc.checkOvf(ovfBad, q0 + warp * 16 + g, q0 + warp * 16 + g + 8, n, p.pvOvf);
  acc.loadL(l0, l1);
  tokCheckApproxOvf<true>(peaks, l0, l1, q0 + warp * 16 + g, q0 + warp * 16 + g + 8, n, p.pvOvf);
  const float inv0 = (E8 ? p.e8 : 1.f) / l0, inv1 = (E8 ? p.e8 : 1.f) / l1;
  __syncwarp();
  uint8_t* Ys = smem + L::QGS + wg * KV_B + (size_t)warp * 16 * D * 2;
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 a = __half22float2(asH2(ga[et])), b = __half22float2(asH2(gb[et]));
      float op0, op1, op2, op3; acc.load4(et, op0, op1, op2, op3);
      auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
      if constexpr (E8) {
        *reinterpret_cast<uint16_t*>(Ys + g * D + e)       = pack_e4m3x2(op0 * inv0 * sg(a.x), op1 * inv0 * sg(a.y));
        *reinterpret_cast<uint16_t*>(Ys + (g + 8) * D + e) = pack_e4m3x2(op2 * inv1 * sg(b.x), op3 * inv1 * sg(b.y));
      } else {
        const int ex = e ^ ((g & 4) << 1);
        *reinterpret_cast<half2*>(Ys + (g * D + ex) * 2)       = __floats2half2_rn(op0 * inv0 * sg(a.x), op1 * inv0 * sg(a.y));
        *reinterpret_cast<half2*>(Ys + ((g + 8) * D + ex) * 2) = __floats2half2_rn(op2 * inv1 * sg(b.x), op3 * inv1 * sg(b.y));
      }
    }
  __syncwarp();
  if constexpr (E8) {
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int uu = kk * 32 + lane, r = uu / 3, c = (uu % 3) * 16, i = q0 + warp * 16 + r;
      if (uu < 48 && i < n)
        *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
            *reinterpret_cast<const uint4*>(Ys + r * D + c);
    }
    return;
  }
#pragma unroll
  for (int kk = 0; kk < 3; ++kk) {
    const int uu = kk * 32 + lane, r = uu / 6, c = (uu % 6) * 8, i = q0 + warp * 16 + r;
    if (i < n)
      *reinterpret_cast<uint4*>(p.out + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
          *reinterpret_cast<const uint4*>(Ys + (r * D + (c ^ ((r & 4) << 1))) * 2);
  }
#endif
}
}  // namespace r400
