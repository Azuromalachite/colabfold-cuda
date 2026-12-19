// Adapted from NEON 31088e8d and OPUS ca76ec26 / 30143ced for AF3.
// Four consumer warpgroups each process one row. Two 64-query tiles
// share each K/V load. Q and gate fragments live in registers while the
// producer fills the next slot. Both modes use hardware half exponentials.
inline LF_TLS bool templatePair = false;
constexpr int templatePairBytes = 198752;

#if LF_FL90
FL90_DEVI void mmaOL16(float (&l)[4], float* d, const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, 1, 1, 1, 1;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(l[0]), "+f"(l[1]), "+f"(l[2]), "+f"(l[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
#endif
template <int LAST>
__global__ void __launch_bounds__(640, 1) streamRows16_D16_4x2K(const __grid_constant__ Params p) {
#if LF_FL90
  constexpr int D = 16, NST = 4, QSLOTS = 2;
  constexpr int KV_ROW = BK * D * 4;
  constexpr int STG = 2 * BIAS_B + 4 * KV_ROW;
  constexpr int Q_TILE = 4 * BQ * D * 2;
  constexpr int Q_PAIR = 4 * Q_TILE;
  constexpr int O_ONES = NST * STG;
  constexpr int O_Q = O_ONES + 2048;
  constexpr int O_BARS = O_Q + QSLOTS * Q_PAIR;
  constexpr int TOTAL_B = O_BARS + (2 * NST + 2 * QSLOTS) * 8;
  static_assert(TOTAL_B == templatePairBytes, "streamRows16_D16_4x2K smem");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full   = reinterpret_cast<uint64_t*>(smem + O_BARS);
  uint64_t* empty  = full + NST;
  uint64_t* qFull  = empty + NST;
  uint64_t* qEmpty = qFull + QSLOTS;
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  const int n = p.n, heads = p.heads, Wd = heads * D, tiles = (n + BK - 1) / BK;
  const int qt1 = (n + BQ - 1) / BQ, qtp = (qt1 + 1) / 2;
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 16); }
    for (int s = 0; s < QSLOTS; ++s) { barInit(qFull + s, 1); barInit(qEmpty + s, 16); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (tid < 512) reinterpret_cast<uint32_t*>(smem + O_ONES)[tid] = 0x3c003c00u;
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  auto itemAt = [&](int k, int& q0, int& row0, int& h) -> bool {
    const int item = (int)blockIdx.x + k * (int)gridDim.x;
    if (item >= p.items) return false;
    const int rg = item / (heads * qtp), rem = item - rg * (heads * qtp);
    h = rem / qtp;
    q0 = (rem - h * qtp) * (2 * BQ);
    row0 = rg * 4;
    return true;
  };
  // For an odd tile count, duplicate the last query load. The second
  // store remains out of range and every warp still arrives at each barrier.
  if (wg == 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    if ((tid & 127) == 0) {
      auto issueQ = [&](int kk) {
        int q0, row0, h;
        if (!itemAt(kk, q0, row0, h)) return;
        const int qs = kk & 1;
        if (kk >= QSLOTS) barWait(qEmpty + qs, ((uint32_t)(kk >> 1) - 1u) & 1u);
        const uint32_t dst = su(smem) + O_Q + (uint32_t)qs * Q_PAIR;
        const int q1 = (q0 + BQ < n) ? (q0 + BQ) : q0;
        barExpect(qFull + qs, Q_PAIR);
        tma3(dst + 0 * Q_TILE, &p.mq8, qFull + qs, h * D,          q0, row0);
        tma3(dst + 1 * Q_TILE, &p.mq8, qFull + qs, 3 * Wd + h * D, q0, row0);
        tma3(dst + 2 * Q_TILE, &p.mq8, qFull + qs, h * D,          q1, row0);
        tma3(dst + 3 * Q_TILE, &p.mq8, qFull + qs, 3 * Wd + h * D, q1, row0);
      };
      issueQ(0);
      uint32_t u = 0;
      int q0, row0, h;
      for (int k = 0; itemAt(k, q0, row0, h); ++k) {
        issueQ(k + 1);
        const int q1 = (q0 + BQ < n) ? (q0 + BQ) : q0;
#pragma unroll 1
        for (int t = 0; t < tiles; ++t, ++u) {
          const int s = (int)(u & 3u);
          if (u >= NST) barWait(empty + s, ((u >> 2) - 1u) & 1u);
          const uint32_t st = su(smem) + (uint32_t)s * STG;
          barExpect(full + s, STG);
          tma3(st,          &p.mb, full + s, t * BK, q0, h);
          tma3(st + BIAS_B, &p.mb, full + s, t * BK, q1, h);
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
  const int ql = warp * 16 + g, qe = tig * 2;
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 15), bkb = lane >> 4;
  const uint32_t smBase = su(smem);
  const uint32_t bBase0 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(0 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase1 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(2 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase2 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(4 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase3 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(6 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t k0Stage = __shfl_sync(~0u, smBase + (uint32_t)(2 * BIAS_B + wg * KV_ROW), 0);
  const uint32_t v0Stage = k0Stage + 2048u;
  const uint32_t kd0Lo = (uint32_t)desc32(k0Stage);
  const uint32_t startBaseS = __shfl_sync(~0u, (v0Stage >> 4) + ((su(smem + O_ONES) - v0Stage) << 12), 0);
  const uint32_t startStepS = ((uint32_t)STG >> 4) - ((uint32_t)STG << 12);
  constexpr uint64_t KD32_HI = ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62);
  uint32_t u = 0;
  int q0, row0, h;
  for (int k = 0; itemAt(k, q0, row0, h); ++k) {
    const int qSlot = k & 1;
    barWait(qFull + qSlot, (uint32_t)(k >> 1) & 1u);
    const uint32_t qSlotOff = O_Q + (uint32_t)qSlot * Q_PAIR + (uint32_t)wg * 2048u;
    const half* Q0s = reinterpret_cast<const half*>(smem + qSlotOff + 0 * Q_TILE);
    const half* G0s = reinterpret_cast<const half*>(smem + qSlotOff + 1 * Q_TILE);
    const half* Q1s = reinterpret_cast<const half*>(smem + qSlotOff + 2 * Q_TILE);
    const half* G1s = reinterpret_cast<const half*>(smem + qSlotOff + 3 * Q_TILE);
    auto q2 = [&](const half* Qp, int r, int e) -> uint32_t {
      float2 f = __half22float2(*reinterpret_cast<const half2*>(Qp + r * D + e));
      if (p.qBias) { f.x += p.qBias[h * D + e]; f.y += p.qBias[h * D + e + 1]; }
      return pack2(f.x * qs, f.y * qs);
    };
    uint32_t qa0[4], qa1[4], ga0[2], gb0[2], ga1[2], gb1[2];
    qa0[0] = q2(Q0s, ql, qe);     qa0[1] = q2(Q0s, ql + 8, qe);
    qa0[2] = q2(Q0s, ql, qe + 8); qa0[3] = q2(Q0s, ql + 8, qe + 8);
    qa1[0] = q2(Q1s, ql, qe);     qa1[1] = q2(Q1s, ql + 8, qe);
    qa1[2] = q2(Q1s, ql, qe + 8); qa1[3] = q2(Q1s, ql + 8, qe + 8);
    if (!p.noGate) {
#pragma unroll
      for (int et = 0; et < 2; ++et) {
        const int e = et * 8 + qe;
        ga0[et] = *reinterpret_cast<const uint32_t*>(G0s + ql * D + e);
        gb0[et] = *reinterpret_cast<const uint32_t*>(G0s + (ql + 8) * D + e);
        ga1[et] = *reinterpret_cast<const uint32_t*>(G1s + ql * D + e);
        gb1[et] = *reinterpret_cast<const uint32_t*>(G1s + (ql + 8) * D + e);
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncwarp();
    if (lane == 0) barArrive(qEmpty + qSlot);
    float o0[8] = {}, l0[4] = {}, o1[8] = {}, l1[4] = {};
    __half2 peaks0 = __float2half2_rn(-65504.f), thresh0 = __float2half2_rn(-65504.f);
    __half2 peaks1 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
    auto loadQK_Q = [&](int tq, int t, int s, uint32_t ph, uint32_t (&S)[16], auto widthTag, auto lastTag) {
      constexpr int N = decltype(widthTag)::value;
      constexpr bool IS_LAST = decltype(lastTag)::value;
      if (tq == 0) barWait(full + s, ph);
      const uint32_t bStg = (uint32_t)s * STG + (uint32_t)tq * BIAS_B;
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
      const uint64_t kd = KD32_HI | (uint64_t)(kd0Lo + (uint32_t)s * (STG >> 4));
      const uint32_t* qa = tq == 0 ? qa0 : qa1;
      if constexpr (N == 16) mmaSTail(reinterpret_cast<uint32_t(&)[4]>(S), qa, kd);
      else if constexpr (N == 32) mmaSHalf(reinterpret_cast<uint32_t(&)[8]>(S), qa, kd);
      else if constexpr (N == 48) mmaS48(reinterpret_cast<uint32_t(&)[12]>(S), qa, kd);
      else mmaS(S, qa, kd);
      wgCommit();
    };
    auto softmaxPV = [&](int s, uint32_t (&S)[16], float (&o)[8], float (&l)[4],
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
          for (int et = 0; et < 2; ++et) { o[4 * et] *= c0; o[4 * et + 1] *= c0; o[4 * et + 2] *= c1; o[4 * et + 3] *= c1; }
          l[0] *= c0; l[1] *= c0; l[2] *= c1; l[3] *= c1;
        }
        threshold = __halves2half2(__float2half_rd(nf.x + 8.f), __float2half_rd(nf.y + 8.f));
        peaks = both;
      }
      const __half2 p0 = __low2half2(peaks), p1 = __high2half2(peaks);
      const uint32_t start = startBaseS + (uint32_t)s * startStepS;
      fenceF(o); fenceF(l);
      auto doKk = [&](auto kkTag) {
        constexpr int kk = decltype(kkTag)::value;
        const uint32_t d0 = asU32(__hsub2(asH2(S[4 * kk + 0]), p0));
        const uint32_t d1 = asU32(__hsub2(asH2(S[4 * kk + 1]), p1));
        const uint32_t d2 = asU32(__hsub2(asH2(S[4 * kk + 2]), p0));
        const uint32_t d3 = asU32(__hsub2(asH2(S[4 * kk + 3]), p1));
        S[4 * kk + 0] = ex2h2(d0);
        S[4 * kk + 2] = ex2h2(d2);
        S[4 * kk + 1] = ex2h2(d1);
        S[4 * kk + 3] = ex2h2(d3);
        asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
        wgFence();
        const uint64_t vd = (3ull << 62) | (16ull << 32) | (start + (uint32_t)kk * (32u - (32u << 16)));
        mmaOL16(l, o, S + 4 * kk, vd);
      };
      doKk(std::integral_constant<int, 0>{});
      if constexpr (N >= 32) doKk(std::integral_constant<int, 1>{});
      if constexpr (N >= 48) doKk(std::integral_constant<int, 2>{});
      if constexpr (N >= 64) doKk(std::integral_constant<int, 3>{});
      wgCommit();
    };
    uint32_t carry[16], next[16];
    constexpr auto W64 = std::integral_constant<int, 64>{};
    constexpr auto WL  = std::integral_constant<int, LAST>{};
    int curS = (int)(u & 3u);
    uint32_t curPh = (u >> 2) & 1u;
    loadQK_Q(0, 0, curS, curPh, carry, W64, std::false_type{});
    wgWait0();
    fenceR(carry);
    // Interleave PV for one query with QK for the other. Release the
    // current K/V stage after the last PV, while the next QK runs.
    auto runStep = [&](int t, auto firstTag, auto curW, auto curLast, auto hasNext, auto nxtW, auto nxtLast) {
      softmaxPV(curS, carry, o0, l0, peaks0, thresh0, firstTag, curW);
      loadQK_Q(1, t, curS, curPh, next, curW, curLast);
      wgWait0();
      fenceR(carry); fenceR(next); fenceF(o0); fenceF(l0);
      softmaxPV(curS, next, o1, l1, peaks1, thresh1, firstTag, curW);
      if constexpr (decltype(hasNext)::value) {
        const int nxtS = (curS + 1) & 3;
        const uint32_t nxtPh = curPh ^ (uint32_t)(nxtS == 0);
        loadQK_Q(0, t + 1, nxtS, nxtPh, carry, nxtW, nxtLast);
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        fenceR(next); fenceF(o1); fenceF(l1);
        if (lane == 0) barArrive(empty + curS);
        wgWait0();
        fenceR(carry);
        curS = nxtS; curPh = nxtPh;
      } else {
        wgWait0();
        fenceR(next); fenceF(o1); fenceF(l1);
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
    const bool live = row0 + wg < p.rows;
    auto writeOut = [&](int qOff, const float (&o)[8], const float (&l)[4], const uint32_t (&ga)[2], const uint32_t (&gb)[2]) {
      const float inv0 = 1.f / l[0], inv1 = 1.f / l[2];
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const float inv = side ? inv1 : inv0;
        const int i = qOff + warp * 16 + side * 8 + g;
        uint32_t r[2];
#pragma unroll
        for (int et = 0; et < 2; ++et) {
          const int pos = 4 * et + 2 * side;
          auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
          if (p.noGate) {
            r[et] = asU32(__floats2half2_rn(o[pos] * inv, o[pos + 1] * inv));
          } else {
            const float2 gv = __half22float2(asH2(side ? gb[et] : ga[et]));
            r[et] = asU32(__floats2half2_rn(o[pos] * inv * sg(gv.x), o[pos + 1] * inv * sg(gv.y)));
          }
        }
        const uint32_t ex = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[0] : r[1], 1);
        if (live && i < n) {
          const uint2 out2 = (tig & 1) ? make_uint2(ex, r[1]) : make_uint2(r[0], ex);
          *reinterpret_cast<uint2*>(reinterpret_cast<half*>(p.out) + (size_t)(row0 + wg) * p.outRowStride
                                    + (size_t)i * p.outPosStride + h * D + 4 * (tig >> 1) + 8 * (tig & 1)) = out2;
        }
      }
    };
    writeOut(q0,      o0, l0, ga0, gb0);
    writeOut(q0 + BQ, o1, l1, ga1, gb1);
  }
#endif
}

template <int LAST>
inline void launchTemplatePair(const Params& p, int sms) {
  auto kernel = streamRows16_D16_4x2K<LAST>;
  static LF_TLS bool ready = false;
  if (!ready) {
    CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, templatePairBytes));
    ready = true;
  }
  kernel<<<std::min(p.items, sms), 640, templatePairBytes, STREAM>>>(p);
}
