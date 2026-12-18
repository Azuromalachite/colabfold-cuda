// Adapted from NEON 0c253fd9 and OPUS fa6d67a1 / ca76ec26.
// Four rows reuse each bias tile. Two query tiles reuse their K/V loads.
// Store the scaled queries in shared memory and accumulate PV in FP32.
inline LF_TLS bool pairStream = false;
#if LF_FL90
FL90_DEVI void mmaS_SS(uint32_t* d, uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, 1, 1, 1, 0, 0;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]),
                 "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]) : "l"(a), "l"(b));
}
FL90_DEVI void mmaSHalf_SS(uint32_t* d, uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, 1, 1, 1, 0, 0;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]) : "l"(a), "l"(b));
}
// Use hardware exp2 for the last tile. Padded keys have score -inf
// and must have zero probability even when a polynomial clamps its input.
template<int N, int K, int J>
FL90_DEVI uint32_t pairExp(uint32_t arg) {
  constexpr bool quad = (K & 1) ? (J == 1 || J == 2) : (J == ((K & 2) ? 2 : 1));
  return N == 64 && quad ? ex2h2Quadratic(arg) : ex2h2(arg);
}
#endif
template <int LAST, bool ODD_SOLO>
__global__ void __launch_bounds__(640, 1) streamRows16_4x2K(const __grid_constant__ Params p) {
#if LF_FL90
  constexpr int D = 32, NST = 3, QSLOTS = 2;
  constexpr int KV_ROW = BK * D * 4;
  constexpr int STG = 2 * BIAS_B + 4 * KV_ROW;
  constexpr int Q_TILE = 4 * BQ * D * 2;
  constexpr int Q_PAIR = 2 * Q_TILE;
  constexpr int O_ONES = NST * STG;
  constexpr int O_Q = O_ONES + 2048;
  constexpr int O_BARS = O_Q + QSLOTS * Q_PAIR;
  constexpr int TOTAL_B = O_BARS + (2 * NST + 2 * QSLOTS) * 8;
  static_assert(TOTAL_B == 215120, "streamRows16_4x2K smem");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full   = reinterpret_cast<uint64_t*>(smem + O_BARS);
  uint64_t* empty  = full + NST;
  uint64_t* qFull  = empty + NST;
  uint64_t* qEmpty = qFull + QSLOTS;
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  const int n = p.n, heads = p.heads, tiles = (n + BK - 1) / BK;
  const int qt1 = (n + BQ - 1) / BQ, qtp = (qt1 + 1) / 2;
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 16); }
    for (int s = 0; s < QSLOTS; ++s) { barInit(qFull + s, 1); barInit(qEmpty + s, 16); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (tid < 512) reinterpret_cast<uint32_t*>(smem + O_ONES)[tid] = 0x3c003c00u;
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();

  // The supported grids have 5 or 7 query pairs, both coprime to
  // the 114 resident blocks. The last solo query rotates across blocks.
  const int G = (int)gridDim.x;
  auto itemAt = [&](int k, int& q0, int& row0, int& h) -> bool {
    const int item = (int)blockIdx.x + k * G;
    if (item >= p.items) return false;
    const int rg = item / (heads * qtp), rem = item - rg * (heads * qtp);
    h = rem / qtp;
    q0 = (rem - h * qtp) * (2 * BQ);
    row0 = rg * 4;
    return true;
  };
  if (wg == 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    if ((tid & 127) == 0) {
      auto issueQ = [&](int kk) {
        int q0, row0, h;
        if (!itemAt(kk, q0, row0, h)) return;
        const int qs = kk & 1;
        if (kk >= QSLOTS) barWait(qEmpty + qs, ((uint32_t)(kk >> 1) - 1u) & 1u);
        const uint32_t dst = su(smem) + O_Q + (uint32_t)qs * Q_PAIR;
        if constexpr (ODD_SOLO) {
          const bool soloQ = (q0 + BQ >= n);
          barExpect(qFull + qs, soloQ ? Q_TILE : Q_PAIR);
          tma3(dst, &p.mq8, qFull + qs, h * D, q0, row0);
          if (!soloQ) tma3(dst + Q_TILE, &p.mq8, qFull + qs, h * D, q0 + BQ, row0);
        } else {
          const int q1 = (q0 + BQ < n) ? (q0 + BQ) : q0;
          barExpect(qFull + qs, Q_PAIR);
          tma3(dst,          &p.mq8, qFull + qs, h * D, q0, row0);
          tma3(dst + Q_TILE, &p.mq8, qFull + qs, h * D, q1, row0);
        }
      };
      issueQ(0);
      uint32_t u = 0;
      int q0, row0, h;
      for (int k = 0; itemAt(k, q0, row0, h); ++k) {
        issueQ(k + 1);
        const bool solo = ODD_SOLO && (q0 + BQ >= n);
        const int q1 = (q0 + BQ < n) ? (q0 + BQ) : q0;
        const uint32_t stgBytes = solo ? (uint32_t)(STG - BIAS_B) : (uint32_t)STG;
#pragma unroll 1
        for (int t = 0; t < tiles; ++t, ++u) {
          const int s = (int)(u % NST);
          if (u >= NST) barWait(empty + s, ((u / NST) - 1u) & 1u);
          const uint32_t st = su(smem) + (uint32_t)s * STG;
          barExpect(full + s, stgBytes);
          tma3(st, &p.mb, full + s, t * BK, q0, h);
          if (!solo) tma3(st + BIAS_B, &p.mb, full + s, t * BK, q1, h);
          asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes "
                       "[%0], [%1, {%3, %4, %5, %6}], [%2];\n"
                       :: "r"(st + 2 * BIAS_B), "l"(&p.mk8), "r"(su(full + s)),
                          "r"(h * D), "r"(t * BK), "r"(1), "r"(row0) : "memory");
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 15), bkb = lane >> 4;
  const uint32_t smBase = su(smem);
  const uint32_t bBase0 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(0 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase1 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(2 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase2 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(4 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase3 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(6 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t qBaseAddr = __shfl_sync(~0u, smBase + O_Q + (uint32_t)wg * 4096u, 0);
  const uint32_t k0Stage = __shfl_sync(~0u, smBase + (uint32_t)(2 * BIAS_B + wg * KV_ROW), 0);
  const uint32_t v0Stage = k0Stage + 4096u;
  const uint32_t kd0Lo = (uint32_t)desc64(k0Stage);
  const uint32_t startBaseS = __shfl_sync(~0u, (v0Stage >> 4) + ((su(smem + O_ONES) - v0Stage) << 12), 0);
  const uint32_t startStepS = ((uint32_t)STG >> 4) - ((uint32_t)STG << 12);
  constexpr uint64_t KD_HI = ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
  uint32_t u = 0;
  int q0, row0, h;
  for (int k = 0; itemAt(k, q0, row0, h); ++k) {
    const int qSlot = k & 1;
    barWait(qFull + qSlot, (uint32_t)(k >> 1) & 1u);
    const uint32_t q0Off = O_Q + (uint32_t)qSlot * Q_PAIR + (uint32_t)wg * 4096u;
    const uint32_t q0Addr = qBaseAddr + (uint32_t)qSlot * Q_PAIR;
    const uint32_t q1Addr = q0Addr + Q_TILE;
    auto scaleQTile = [&](uint32_t byteOff) {
      half* qp = reinterpret_cast<half*>(smem + byteOff);
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const int r = warp * 16 + g + rr * 8;
        const int col = (tig ^ ((r >> 1) & 3)) * 8;
        uint4 v = *reinterpret_cast<const uint4*>(qp + r * D + tig * 8);
        uint32_t* u4 = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 f = __half22float2(asH2(u4[j]));
          if (p.qBias) { f.x += p.qBias[h * D + col + 2 * j]; f.y += p.qBias[h * D + col + 2 * j + 1]; }
          u4[j] = asU32(__floats2half2_rn(f.x * qs, f.y * qs));
        }
        *reinterpret_cast<uint4*>(qp + r * D + tig * 8) = v;
      }
    };
    struct Acc { float o[16]; float l[4]; };
    auto fenceAcc = [&](Acc& a) {
      fenceF(a.o); fenceF(a.l);
    };
    auto writeOut = [&](int qOff, const Acc& a) {
      const bool live = row0 + wg < p.rows;
      float inv0, inv1;
      inv0 = 1.f / a.l[0]; inv1 = 1.f / a.l[2];
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const float inv = side ? inv1 : inv0;
        const int i = qOff + warp * 16 + side * 8 + g;
        uint32_t r[4];
#pragma unroll
        for (int et = 0; et < 4; ++et) {
          const int pos = 4 * et + 2 * side;
          r[et] = asU32(__floats2half2_rn(a.o[pos] * inv, a.o[pos + 1] * inv));
        }
        const uint32_t s01 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[0] : r[1], 1);
        const uint32_t s23 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[2] : r[3], 1);
        const uint32_t p0 = (tig & 1) ? s01 : r[0], p1 = (tig & 1) ? r[1] : s01;
        const uint32_t q0v = (tig & 1) ? s23 : r[2], q1v = (tig & 1) ? r[3] : s23;
        const uint32_t u0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p0 : q0v, 2);
        const uint32_t u1 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p1 : q1v, 2);
        if (live && i < n) {
          const uint4 out4 = (tig & 2) ? make_uint4(u0, u1, q0v, q1v) : make_uint4(p0, p1, u0, u1);
          *reinterpret_cast<uint4*>(reinterpret_cast<half*>(p.out) + (size_t)(row0 + wg) * p.outRowStride
                                    + (size_t)i * p.outPosStride + h * D + tig * 8) = out4;

        }
      }
    };
    constexpr auto W64 = std::integral_constant<int, 64>{};
    constexpr auto WL  = std::integral_constant<int, LAST>{};
    if constexpr (ODD_SOLO) {
      if (q0 + BQ >= n) {
        scaleQTile(q0Off);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
        const uint64_t qd0_0 = desc64(q0Addr), qd0_1 = desc64(q0Addr + 32u);
        Acc as{};
        __half2 ps = __float2half2_rn(-65504.f), ts = __float2half2_rn(-65504.f);
        uint32_t c0[16], c1[16];
        auto loadQK0 = [&](int t, int s, uint32_t ph, uint32_t (&S)[16], auto widthTag, auto lastTag) {
          constexpr int N = decltype(widthTag)::value;
          constexpr bool IS_LAST = decltype(lastTag)::value;
          barWait(full + s, ph);
          const uint32_t bStg = (uint32_t)s * STG;
          auto loadB = [&](int off, uint32_t addr) {
            uint32_t r4[4]; ldsm4x(r4, addr);
            S[off] = r4[0]; S[off + 1] = r4[1]; S[off + 2] = r4[2]; S[off + 3] = r4[3];
          };
          loadB(0, bBase0 + bStg);
          if constexpr (N >= 32) loadB(4, bBase1 + bStg);
          if constexpr (N >= 48) loadB(8, bBase2 + bStg);
          if constexpr (N >= 64) loadB(12, bBase3 + bStg);
          if constexpr (IS_LAST) {
            const int baseJ = t * BK + 2 * tig;
#pragma unroll
            for (int nb = N / 8 - 2; nb < N / 8; ++nb) {
              const int j = baseJ + nb * 8;
              if (j + 1 >= n) {
                if (j >= n) { S[2 * nb] = 0xfc00fc00u; S[2 * nb + 1] = 0xfc00fc00u; }
                else { S[2 * nb] = (S[2 * nb] & 0xffffu) | 0xfc000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
              }
            }
          }
          fenceR(S); wgFence();
          const uint32_t kdLo = kd0Lo + (uint32_t)s * (STG >> 4);
          const uint64_t kd0 = KD_HI | (uint64_t)kdLo, kd1 = KD_HI | (uint64_t)(kdLo + 2u);
          if constexpr (N == 32) { mmaSHalf_SS(S, qd0_0, kd0); mmaSHalf_SS(S, qd0_1, kd1); }
          else { mmaS_SS(S, qd0_0, kd0); mmaS_SS(S, qd0_1, kd1); }
          wgCommit();
        };
        auto softmaxPV0 = [&](int s, uint32_t (&S)[16], auto firstTag, auto widthTag) {
          constexpr bool IS_FIRST = decltype(firstTag)::value;
          constexpr int N = decltype(widthTag)::value;
          __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
          for (int nb = 1; nb < N / 8; ++nb) { x0 = __hmax2(x0, asH2(S[2 * nb])); x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
          if (IS_FIRST || __any_sync(~0u, __hgt2_mask(x0, __low2half2(ts)) | __hgt2_mask(x1, __high2half2(ts)))) {
            __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
            both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
            both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
            both = __hmax2(both, ps);
            const float2 nf = __half22float2(both);
            if constexpr (!IS_FIRST) {
              const float2 of = __half22float2(ps);
              const float c0s = exp2f(of.x - nf.x), c1s = exp2f(of.y - nf.y);
#pragma unroll
              for (int et = 0; et < 4; ++et) { as.o[4 * et] *= c0s; as.o[4 * et + 1] *= c0s; as.o[4 * et + 2] *= c1s; as.o[4 * et + 3] *= c1s; }
              as.l[0] *= c0s; as.l[1] *= c0s; as.l[2] *= c1s; as.l[3] *= c1s;
            }
            constexpr float thOff = 8.f;
            ts = __halves2half2(__float2half_rd(nf.x + thOff), __float2half_rd(nf.y + thOff));
            ps = both;
          }
          const __half2 p0 = __low2half2(ps), p1 = __high2half2(ps);
          const uint32_t start = startBaseS + (uint32_t)s * startStepS;
          fenceAcc(as);
          auto doKk = [&](auto kkTag) {
            constexpr int kk = decltype(kkTag)::value;
            const uint32_t d0 = asU32(__hsub2(asH2(S[4 * kk + 0]), p0));
            const uint32_t d1 = asU32(__hsub2(asH2(S[4 * kk + 1]), p1));
            const uint32_t d2 = asU32(__hsub2(asH2(S[4 * kk + 2]), p0));
            const uint32_t d3 = asU32(__hsub2(asH2(S[4 * kk + 3]), p1));
            S[4 * kk + 0] = p.hardwareExp ? ex2h2(d0) : pairExp<N, kk, 0>(d0);
            S[4 * kk + 2] = p.hardwareExp ? ex2h2(d2) : pairExp<N, kk, 2>(d2);
            S[4 * kk + 1] = p.hardwareExp ? ex2h2(d1) : pairExp<N, kk, 1>(d1);
            S[4 * kk + 3] = p.hardwareExp ? ex2h2(d3) : pairExp<N, kk, 3>(d3);
            asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
            wgFence();
            const uint64_t vd = (2ull << 62) | (32ull << 32) | (start + (uint32_t)kk * (64u - (64u << 16)));
            mmaOL(as.l, as.o, S + 4 * kk, vd);
          };
          doKk(std::integral_constant<int, 0>{});
          if constexpr (N >= 32) doKk(std::integral_constant<int, 1>{});
          if constexpr (N >= 48) doKk(std::integral_constant<int, 2>{});
          if constexpr (N >= 64) doKk(std::integral_constant<int, 3>{});
          wgCommit();
        };
        int curS = (int)(u % NST);
        uint32_t curPh = (u / NST) & 1u;
        loadQK0(0, curS, curPh, c0, W64, std::false_type{});
        wgWait0();
        fenceR(c0);
        auto runSolo = [&](int t, auto firstTag, auto curW, auto hasNext, auto nxtW, auto nxtLast) {
          if constexpr (!decltype(hasNext)::value) {
            if (lane == 0) barArrive(qEmpty + qSlot);
          }
          softmaxPV0(curS, c0, firstTag, curW);
          if constexpr (decltype(hasNext)::value) {
            int nxtS = curS + 1; uint32_t nxtPh = curPh;
            if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; }
            loadQK0(t + 1, nxtS, nxtPh, c1, nxtW, nxtLast);
            asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
            fenceR(c0); fenceAcc(as);
            if (lane == 0) barArrive(empty + curS);
            wgWait0();
            fenceR(c1);
#pragma unroll
            for (int i = 0; i < 16; ++i) c0[i] = c1[i];
            curS = nxtS; curPh = nxtPh;
          } else {
            wgWait0();
            fenceR(c0); fenceAcc(as);
            if (lane == 0) barArrive(empty + curS);
          }
        };
        runSolo(0, std::true_type{}, W64, std::true_type{}, W64, std::false_type{});
        ++u;
#pragma unroll 1
        for (int t = 1; t < tiles - 2; ++t, ++u)
          runSolo(t, std::false_type{}, W64, std::true_type{}, W64, std::false_type{});
        runSolo(tiles - 2, std::false_type{}, W64, std::true_type{}, WL, std::true_type{});
        ++u;
        runSolo(tiles - 1, std::false_type{}, WL, std::false_type{}, WL, std::true_type{});
        ++u;
        writeOut(q0, as);
        continue;
      }
    }
    scaleQTile(q0Off);
    scaleQTile(q0Off + Q_TILE);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
    const uint64_t qd0_0 = desc64(q0Addr), qd0_1 = desc64(q0Addr + 32u);
    const uint64_t qd1_0 = desc64(q1Addr), qd1_1 = desc64(q1Addr + 32u);
    Acc a0{}, a1{};
    __half2 peaks0 = __float2half2_rn(-65504.f), thresh0 = __float2half2_rn(-65504.f);
    __half2 peaks1 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
    auto loadQK_Q = [&](int tq, int t, int s, uint32_t ph, uint32_t (&S)[16], auto widthTag, auto lastTag) {
      constexpr int N = decltype(widthTag)::value;
      constexpr bool IS_LAST = decltype(lastTag)::value;
      if (tq == 0) barWait(full + s, ph);
      const uint32_t bStg = (uint32_t)s * STG + (uint32_t)tq * BIAS_B;
      auto loadB = [&](int off, uint32_t addr) {
        uint32_t r4[4];
        ldsm4x(r4, addr);
        S[off] = r4[0]; S[off + 1] = r4[1]; S[off + 2] = r4[2]; S[off + 3] = r4[3];
      };
      loadB(0, bBase0 + bStg);
      if constexpr (N >= 32) loadB(4, bBase1 + bStg);
      if constexpr (N >= 48) loadB(8, bBase2 + bStg);
      if constexpr (N >= 64) loadB(12, bBase3 + bStg);
      if constexpr (IS_LAST) {
        const int baseJ = t * BK + 2 * tig;
#pragma unroll
        for (int nb = N / 8 - 2; nb < N / 8; ++nb) {
          const int j = baseJ + nb * 8;
          if (j + 1 >= n) {
            if (j >= n) { S[2 * nb] = 0xfc00fc00u; S[2 * nb + 1] = 0xfc00fc00u; }
            else { S[2 * nb] = (S[2 * nb] & 0xffffu) | 0xfc000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
          }
        }
      }
      fenceR(S);
      wgFence();
      const uint32_t kdLo = kd0Lo + (uint32_t)s * (STG >> 4);
      const uint64_t kd0 = KD_HI | (uint64_t)kdLo, kd1 = KD_HI | (uint64_t)(kdLo + 2u);
      const uint64_t qa0 = tq == 0 ? qd0_0 : qd1_0, qa1 = tq == 0 ? qd0_1 : qd1_1;
      if constexpr (N == 32) { mmaSHalf_SS(S, qa0, kd0); mmaSHalf_SS(S, qa1, kd1); }
      else { mmaS_SS(S, qa0, kd0); mmaS_SS(S, qa1, kd1); }
      wgCommit();
    };
    auto softmaxPV = [&](int s, uint32_t (&S)[16], Acc& a,
                         __half2& peaks, __half2& threshold, auto firstTag, auto widthTag) {
      constexpr bool IS_FIRST = decltype(firstTag)::value;
      constexpr int N = decltype(widthTag)::value;
      __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
      for (int nb = 1; nb < N / 8; ++nb) { x0 = __hmax2(x0, asH2(S[2 * nb])); x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
      if (IS_FIRST || __any_sync(~0u, __hgt2_mask(x0, __low2half2(threshold)) | __hgt2_mask(x1, __high2half2(threshold)))) {
        __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
        both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
        both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
        both = __hmax2(both, peaks);
        const float2 nf = __half22float2(both);
        if constexpr (!IS_FIRST) {
          const float2 of = __half22float2(peaks);
          const float c0 = exp2f(of.x - nf.x), c1 = exp2f(of.y - nf.y);
#pragma unroll
          for (int et = 0; et < 4; ++et) { a.o[4 * et] *= c0; a.o[4 * et + 1] *= c0; a.o[4 * et + 2] *= c1; a.o[4 * et + 3] *= c1; }
          a.l[0] *= c0; a.l[1] *= c0; a.l[2] *= c1; a.l[3] *= c1;
        }
        constexpr float thOff = 8.f;
        threshold = __halves2half2(__float2half_rd(nf.x + thOff), __float2half_rd(nf.y + thOff));
        peaks = both;
      }
      const __half2 p0 = __low2half2(peaks), p1 = __high2half2(peaks);
      const uint32_t start = startBaseS + (uint32_t)s * startStepS;
      fenceAcc(a);
      auto doKk = [&](auto kkTag) {
        constexpr int kk = decltype(kkTag)::value;
        const uint32_t d0 = asU32(__hsub2(asH2(S[4 * kk + 0]), p0));
        const uint32_t d1 = asU32(__hsub2(asH2(S[4 * kk + 1]), p1));
        const uint32_t d2 = asU32(__hsub2(asH2(S[4 * kk + 2]), p0));
        const uint32_t d3 = asU32(__hsub2(asH2(S[4 * kk + 3]), p1));
        S[4 * kk + 0] = p.hardwareExp ? ex2h2(d0) : pairExp<N, kk, 0>(d0);
        S[4 * kk + 2] = p.hardwareExp ? ex2h2(d2) : pairExp<N, kk, 2>(d2);
        S[4 * kk + 1] = p.hardwareExp ? ex2h2(d1) : pairExp<N, kk, 1>(d1);
        S[4 * kk + 3] = p.hardwareExp ? ex2h2(d3) : pairExp<N, kk, 3>(d3);
        asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
        wgFence();
        const uint64_t vd = (2ull << 62) | (32ull << 32) | (start + (uint32_t)kk * (64u - (64u << 16)));
        mmaOL(a.l, a.o, S + 4 * kk, vd);
      };
      doKk(std::integral_constant<int, 0>{});
      if constexpr (N >= 32) doKk(std::integral_constant<int, 1>{});
      if constexpr (N >= 48) doKk(std::integral_constant<int, 2>{});
      if constexpr (N >= 64) doKk(std::integral_constant<int, 3>{});
      wgCommit();
    };
    uint32_t carry[16], next[16];
    int curS = (int)(u % NST);
    uint32_t curPh = (u / NST) & 1u;
    loadQK_Q(0, 0, curS, curPh, carry, W64, std::false_type{});
    wgWait0();
    fenceR(carry);
    auto runStep = [&](int t, auto firstTag, auto curW, auto curLast, auto hasNext, auto nxtW, auto nxtLast) {
      softmaxPV(curS, carry, a0, peaks0, thresh0, firstTag, curW);
      loadQK_Q(1, t, curS, curPh, next, curW, curLast);
      wgWait0();
      fenceR(carry); fenceR(next); fenceAcc(a0);
      if constexpr (!decltype(hasNext)::value) {
        if (lane == 0) barArrive(qEmpty + qSlot);
      }
      softmaxPV(curS, next, a1, peaks1, thresh1, firstTag, curW);
      if constexpr (decltype(hasNext)::value) {
        int nxtS = curS + 1; uint32_t nxtPh = curPh;
        if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; }
        loadQK_Q(0, t + 1, nxtS, nxtPh, carry, nxtW, nxtLast);
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        fenceR(next); fenceAcc(a1);
        if (lane == 0) barArrive(empty + curS);
        wgWait0();
        fenceR(carry);
        curS = nxtS; curPh = nxtPh;
      } else {
        wgWait0();
        fenceR(next); fenceAcc(a1);
        if (lane == 0) barArrive(empty + curS);
      }
    };
    runStep(0, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
    ++u;
#pragma unroll 1
    for (int t = 1; t < tiles - 2; ++t, ++u)
      runStep(t, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
    runStep(tiles - 2, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{});
    ++u;
    runStep(tiles - 1, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{});
    ++u;
    writeOut(q0,      a0);
    writeOut(q0 + BQ, a1);
  }
#endif
}


template <int LAST, bool SOLO>
inline void launchPairStream(Params& p, int sms) {
  static_assert(LAST == 32);
  constexpr int bytes = 215120;
  auto kernel = streamRows16_4x2K<LAST, SOLO>;
  static LF_TLS bool ready = false;
  if (!ready) {
    CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    ready = true;
  }
  kernel<<<sms, 640, bytes, STREAM>>>(p);
}
