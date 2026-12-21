// For 12, 16 or 20 tiles per row and head, the default groups are
// all quads. Redistribute the partial last round on 114 SMs. Replace
// the last three quads of each selected group with four triples.
// Each extra stream trades one more K/V read for a shorter last round.
template<bool ROW_HEADS, int BQ>
__host__ __device__ __forceinline__ bool split114(
    int items, int groups, int quads, int k, int c,
    int& q0, int& row0, int& h, bool& isTrip) {
  constexpr int G = 114;
  const int rounds = items / G, r = items % G;
  // With 3r splits, 4r CTAs finish with three triples (+1 tile).
  // Above G/8 use r splits and two triples (+2 tiles) to limit traffic.
  const int steps = r <= G / 8 ? 3 : 2;
  const int split = steps == 3 ? 3 * r : r;
  const int active = split + r;
  const int j = k - (rounds + 1 - steps);
  if (j >= steps || (j == steps - 1 && c >= active)) return false;
  isTrip = j >= 0 && c < active;
  const int first = groups * 4 - split;
  int group;
  if (isTrip) {
    const int t = j * active + c;
    group = first + t / 4;
    q0 = ((quads - 3) * 4 + 3 * (t % 4)) * BQ;
  } else {
    // Compact the remaining quads past slots assigned to triples.
    const int t = G * k + c - (j >= 0 ? (j + 1) * active : 0);
    const int begin = first * quads;
    if (quads > 3 && t >= begin) {
      group = first + (t - begin) / (quads - 3);
      q0 = (t - begin) % (quads - 3) * 4 * BQ;
    } else {
      group = t / quads;
      q0 = t % quads * 4 * BQ;
    }
  }
  if constexpr (ROW_HEADS) { row0 = 4 * (group / 4); h = group % 4; }
  else { row0 = 4 * (group % groups); h = group / groups; }
  return true;
}

// Balance the number of 64-query tiles per CTA on 114 SMs.
// Adapted from WARP #225. q=4 uses an XOR prefix since 114 mod 4 is 2.
template<int Q, int H, int P>
__host__ __device__ __forceinline__ int balance114(int items, int k, int c) {
  constexpr int G = 114, W = Q * 3 + H, S = Q - H;
  if (k < P) {
    // Every Q rounds, each CTA visits every residue modulo Q exactly once.
    if constexpr (Q == 4) c ^= (k >> 1) & 1;
    return k * G + c;
  }
  // The first extra CTAs take one additional item. Split the heavy
  // items between these two sets so each CTA does floor or ceil work.
  const int remaining = items - P * G;
  const int rounds = remaining / G, extra = remaining % G;
  const int work = remaining / Q * W;
  const int base = work / G, bonus = work % G;
  const int heavyA = (base - 3 * (rounds + 1)) * extra + min(extra, bonus);
  const int heavyB = (base - 3 * rounds) * (G - extra) + max(0, bonus - extra);
  const int j = k - P, x = j * G + c;
  const int a = j * extra + min(c, extra), b = x - a;
  const int d = min(a, heavyA) + min(b, heavyB);
  if (c < extra ? a < heavyA : b < heavyB) return P * G + d + S * (d / H);
  // Fill the triples from the other end to keep neighboring work nearby.
  const int r = remaining / Q * S - 1 - (x - d);
  return P * G + H + r + H * (r / S);
}

// Four rows share a bias tile. Each row streams one K/V tile across
// three or four queries. The peak offset leaves room for variation
// between updates. The sum and numerator use the same FP16 MMA.
// The per-worker error flag must outlive any graph capturing this call.
inline LF_TLS bool approx = false;
inline LF_TLS unsigned* scaledQuad = nullptr;
#if LF_FL90
FL90_DEVI void mmaS48_SS(uint32_t* d, uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, %12, %13, 1, 1, 1, 0, 0;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]) : "l"(a), "l"(b));
}
FL90_DEVI void mmaSTail_SS(uint32_t* d, uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f16.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "l"(a), "l"(b));
}
#endif
// Adapted from NEON 1e9eed7a. Four consumer warpgroups share four query tiles.
#if LF_FL90
FL90_DEVI void mmaOL_H4(uint32_t (&l)[2], uint32_t (&d)[8], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f16.f16.f16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9}, {%10,%11,%12,%13}, %14, 1, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
                 "+r"(l[0]), "+r"(l[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
#endif
FL90_DEVI uint32_t expCarry2_4(uint32_t h2) { return (h2 & 0x7c007c00u) + 0x04000400u; }

struct PVAcc4x4 {
  uint32_t o[8] = {}, l[2] = {};
  // Only packed attention uses these. The first tile initializes both.
  // The peak changes under a warp-wide vote, so the recenter decision
  // and its folded bias stay valid until the next successful vote.
  __half2 bias;
  bool center;
  FL90_DEVI uint32_t sideSum(const uint32_t* r, int side) const {
    return asU32(__hadd2(__hadd2(__hadd2(asH2(r[0]), asH2(r[1])), __hadd2(asH2(r[2]), asH2(r[3]))), asH2(l[side])));
  }
  FL90_DEVI void scalePair(__half2 c0h, __half2 c1h) {
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      o[2 * et]     = asU32(__hmul2(asH2(o[2 * et]), c0h));
      o[2 * et + 1] = asU32(__hmul2(asH2(o[2 * et + 1]), c1h));
    }
    l[0] = asU32(__hmul2(asH2(l[0]), c0h));
    l[1] = asU32(__hmul2(asH2(l[1]), c1h));
  }
#if LF_FL90
  FL90_DEVI void fence() { fenceR(o); fenceR(l); }
  FL90_DEVI void mma(const uint32_t* a, uint64_t b) { mmaOL_H4(l, o, a, b); }
#else
  FL90_DEVI void fence() {}
#endif
  FL90_DEVI float inv(int side, float num = 1.f) const { return num / __low2float(asH2(side ? l[1] : l[0])); }
  FL90_DEVI uint32_t packOut(int et, int side, float iv) const {
    const float2 fv = __half22float2(asH2(o[2 * et + side]));
    return asU32(__floats2half2_rn(fv.x * iv, fv.y * iv));
  }
};

#if LF_FL90
// Adapted from NEON 89061c9f. Raise the exponent before forming
// the packed half bits. This keeps small softmax weights alive.
// The largest permitted input plus Lift must not exceed 16.
template <int Lift>
FL90_DEVI uint32_t expPVLift(uint32_t x) {
  const __half2 hx = __hmax2(asH2(x), __float2half2_rn(-14.96875f - Lift));
  const __half2 z = __hfma2(hx, __float2half2_rn(32.f), __float2half2_rn(1503.f + 32.f * Lift));
  return (asU32(z) << 5) & 0x7fe07fe0u;
}

// Shifted triangle logits are nonpositive. Both projections write
// V/d and the constant columns hold half(1/d). For OpenBind-0
// d=32, otherwise d=16. The ratio cancels the shared factor.
FL90_DEVI uint32_t expPVLinear(uint32_t x) {
  return expPVLift<4>(x);
}

// For --approx, encode max(0, 64*(score - shifted_peak) + 1536) in
// half subnormal units. Rounding the peak up before adding 7 normally
// places the fresh maximum at code 1024..1088. Code 1536 maps to 512.
FL90_DEVI uint32_t foldedPV(uint32_t x, __half2 b) {
  uint32_t z;
  asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(z) : "r"(x), "r"(0x00400040u), "r"(asU32(b)));
  return z << 4;
}
FL90_DEVI __half2 foldedBias(__half2 peak) {
  return __hfma2(peak, asH2(0x80408040u), asH2(0x06000600u));
}

// For integral |peak| <= 2024 the bias in subnormal units is a multiple
// of 64 with magnitude at most 131072, exactly representable in half.
FL90_DEVI bool recenterPV(__half2 peak) {
  return __any_sync(~0u, __hgt2_mask(__habs2(peak), __float2half2_rn(2024.f)));
}

// For integer d <= 0 the shifted bit pattern encodes 2^(10+d).
// Preserve the ten subnormal results with a non-flushing final multiply.
FL90_DEVI __half2 scalePV(__half2 d) {
  uint32_t z;
  asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(z) : "r"(asU32(d)), "r"(0x00200020u), "r"(0x03200320u));
  return __hmul2(asH2(z << 5), asH2(0x14001400u));
}

template <int N, bool IS_FIRST, bool LINEAR, int GROUP = 1>
FL90_DEVI void softmaxPV_4x4(int s, uint32_t startBaseS, uint32_t startStepS,
                             uint32_t (&S)[16], PVAcc4x4& acc, __half2& peaks) {
  __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
  for (int nb = 1; nb < N / 8; ++nb) { x0 = __hmax2(x0, asH2(S[2 * nb])); x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
  if (IS_FIRST || __any_sync(~0u, __hgt2_mask(x0, __low2half2(peaks)) | __hgt2_mask(x1, __high2half2(peaks)))) {
    __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
    both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
    both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
    // Compare the next tile directly against the shifted peak.
    if constexpr (LINEAR) both = h2ceil(both);
    both = __hadd2(both, __float2half2_rn(LINEAR ? 7.0f : 4.0f));
    if constexpr (!IS_FIRST) both = __hmax2(both, peaks);
    if constexpr (!IS_FIRST) {
      if constexpr (LINEAR) {
        const __half2 f = scalePV(__hsub2(peaks, both));
        acc.scalePair(__low2half2(f), __high2half2(f));
      } else {
        const float2 nf = __half22float2(both), of = __half22float2(peaks);
        acc.scalePair(__float2half2_rn(exp2f(of.x - nf.x)), __float2half2_rn(exp2f(of.y - nf.y)));
      }
    }
    peaks = both;
    if constexpr (LINEAR) {
      acc.center = recenterPV(both);
      acc.bias = foldedBias(acc.center ? __float2half2_rn(0.f) : both);
    }
  }
  __half2 b = peaks;
  if constexpr (LINEAR) {
    // At large magnitude half precision can lose the entire intercept.
    // Recenter this tile first to avoid subtracting the peak in subnormal units.
    if (acc.center) {
#pragma unroll
      for (int j = 0; j < N / 8; ++j) {
        S[2 * j] = asU32(__hsub2(asH2(S[2 * j]), __low2half2(peaks)));
        S[2 * j + 1] = asU32(__hsub2(asH2(S[2 * j + 1]), __high2half2(peaks)));
      }
    }
    b = acc.bias;
  }
  const __half2 p0 = __low2half2(b), p1 = __high2half2(b);
  const uint32_t start = startBaseS + (uint32_t)s * startStepS;
  acc.fence();
  // Prepare consecutive register fragments before a shared WGMMA fence.
  // Keep the MMA order and descriptor offsets unchanged.
#pragma unroll
  for (int base = 0; base < N / 16; base += GROUP) {
#pragma unroll
    for (int u = 0; u < GROUP; ++u) {
      const int kk = base + u;
      if (kk >= N / 16) continue;
      const uint32_t d0 = asU32(__hsub2(asH2(S[4 * kk + 0]), p0));
      const uint32_t d1 = asU32(__hsub2(asH2(S[4 * kk + 1]), p1));
      const uint32_t d2 = asU32(__hsub2(asH2(S[4 * kk + 2]), p0));
      const uint32_t d3 = asU32(__hsub2(asH2(S[4 * kk + 3]), p1));
      S[4 * kk + 0] = LINEAR ? foldedPV(S[4 * kk + 0], p0) : ex2h2(d0);
      S[4 * kk + 2] = LINEAR ? foldedPV(S[4 * kk + 2], p0) : ex2h2(d2);
      S[4 * kk + 1] = LINEAR ? foldedPV(S[4 * kk + 1], p1) : ex2h2(d1);
      S[4 * kk + 3] = LINEAR ? foldedPV(S[4 * kk + 3], p1) : ex2h2(d3);
      asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
    }
    wgFence();
#pragma unroll
    for (int u = 0; u < GROUP; ++u) {
      const int kk = base + u;
      if (kk >= N / 16) continue;
      // Form a single base at the final fragment. The positive offsets
      // change the leading byte offset and start address together.
      constexpr uint32_t step = (64u << 16) - 64u;
      const uint64_t base = (2ull << 62) | (32ull << 32) | (start - 3u * step);
      const uint64_t vd = base + (3 - kk) * step;
      acc.mma(S + 4 * kk, vd);
    }
  }
  wgCommit();
}

// Adapted from NEON 2606e525. Adjacent 16-channel bias fragments
// differ by one bit of the swizzled shared address. Load one score
// seed and copy it before the two independent row products.
template <int N, bool IS_LAST, int STG, bool BT = false>
FL90_DEVI void loadBiasMaskXor4x4(int t, int tq, int s, int n, int tig, uint32_t bBase0, uint32_t (&B)[16]) {
  const uint32_t b0 = bBase0 + (uint32_t)s * STG + (uint32_t)tq * BIAS_B;
  if constexpr (BT) {
    // WARP and NEON. Consecutive 16-key fragments are 16 rows apart
    // in the transposed plane, preserving the 128-byte TMA swizzle.
#pragma unroll
    for (int j = 0; j < N / 16; ++j) {
      auto* r = B + 4 * j;
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                   : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(b0 + 2048u * j) : "memory");
    }
  } else {
    uint32_t r4[4];
    ldsm4x(r4, b0); B[0] = r4[0]; B[1] = r4[1]; B[2] = r4[2]; B[3] = r4[3];
    if constexpr (N >= 32) { uint32_t a; asm volatile("xor.b32 %0, %1, 32;" : "=r"(a) : "r"(b0)); ldsm4x(r4, a); B[4] = r4[0]; B[5] = r4[1]; B[6] = r4[2]; B[7] = r4[3]; }
    if constexpr (N >= 48) { uint32_t a; asm volatile("xor.b32 %0, %1, 64;" : "=r"(a) : "r"(b0)); ldsm4x(r4, a); B[8] = r4[0]; B[9] = r4[1]; B[10] = r4[2]; B[11] = r4[3]; }
    if constexpr (N >= 64) { uint32_t a; asm volatile("xor.b32 %0, %1, 96;" : "=r"(a) : "r"(b0)); ldsm4x(r4, a); B[12] = r4[0]; B[13] = r4[1]; B[14] = r4[2]; B[15] = r4[3]; }
  }
  if constexpr (IS_LAST) {
    const int baseJ = t * BK + 2 * tig;
#pragma unroll
    for (int nb = N / 8 - 2; nb < N / 8; ++nb) {
      const int j = baseJ + nb * 8;
      if (j + 1 >= n) {
        if (j >= n) { B[2 * nb] = 0xfc00fc00u; B[2 * nb + 1] = 0xfc00fc00u; }
        else { B[2 * nb] = (B[2 * nb] & 0xffffu) | 0xfc000000u; B[2 * nb + 1] = (B[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
      }
    }
  }
}

// Restore the first one or two 16-key fragments from registers.
// The shared-memory swizzle repeats every eight rows on the transposed plane.
template <int HOLD, int STG, bool BT>
FL90_DEVI void restoreBias4x4(const uint32_t (&keep)[HOLD], int tq, int s, uint32_t base, uint32_t (&bias)[16]) {
  static_assert(HOLD == 4 || HOLD == 8);
#pragma unroll
  for (int i = 0; i < HOLD; ++i) bias[i] = keep[i];
  const uint32_t b0 = base + (uint32_t)s * STG + (uint32_t)tq * BIAS_B;
#pragma unroll
  for (int j = HOLD / 4; j < 4; ++j) {
    auto* r = bias + 4 * j;
    if constexpr (BT) {
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                   : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(b0 + 2048u * j) : "memory");
    } else {
      uint32_t v[4];
      ldsm4x(v, b0 ^ (32u * j));
#pragma unroll
      for (int i = 0; i < 4; ++i) r[i] = v[i];
    }
  }
}

template <int N>
FL90_DEVI void copyBias4x4(const uint32_t (&B)[16], uint32_t (&S)[16]) {
#pragma unroll
  for (int i = 0; i < N / 4; ++i) asm volatile("mov.b32 %0, %1;" : "=r"(S[i]) : "r"(B[i]));
}

template <int N, int STG>
FL90_DEVI void issueQK16_4x4(int s, uint32_t kdRowLo, uint32_t qRowAddr, uint32_t (&S)[16]) {
  fenceR(S); wgFence();
  constexpr uint64_t KD_HI = ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
  const uint32_t kdLo = kdRowLo + (uint32_t)s * (STG >> 4);
  const uint64_t kd0 = KD_HI | (uint64_t)kdLo, kd1 = kd0 + 2ull;
  const uint64_t qa0 = desc64(qRowAddr), qa1 = qa0 + 2ull;
  if constexpr (N == 16)      { mmaSTail_SS(S, qa0, kd0); mmaSTail_SS(S, qa1, kd1); }
  else if constexpr (N == 32) { mmaSHalf_SS(S, qa0, kd0); mmaSHalf_SS(S, qa1, kd1); }
  else if constexpr (N == 48) { mmaS48_SS(S, qa0, kd0);   mmaS48_SS(S, qa1, kd1); }
  else                        { mmaS_SS(S, qa0, kd0);     mmaS_SS(S, qa1, kd1); }
  wgCommit();
}

template <int N, bool IS_LAST, int STG>
FL90_DEVI void loadQK16_4x4(int tq, int t, int s, uint32_t ph, int n, int tig,
                            uint64_t* full, uint32_t bBase0, uint32_t bBase1, uint32_t bBase2, uint32_t bBase3,
                            uint32_t kd0Lo, uint64_t qa0, uint64_t qa1, uint32_t (&S)[16]) {
  if (tq == 0) barWait(full + s, ph);
  const uint32_t bStg = (uint32_t)s * STG + (uint32_t)tq * BIAS_B;
  uint32_t r4[4];
  ldsm4x(r4, bBase0 + bStg); S[0] = r4[0]; S[1] = r4[1]; S[2] = r4[2]; S[3] = r4[3];
  if constexpr (N >= 32) { ldsm4x(r4, bBase1 + bStg); S[4] = r4[0]; S[5] = r4[1]; S[6] = r4[2]; S[7] = r4[3]; }
  if constexpr (N >= 48) { ldsm4x(r4, bBase2 + bStg); S[8] = r4[0]; S[9] = r4[1]; S[10] = r4[2]; S[11] = r4[3]; }
  if constexpr (N >= 64) { ldsm4x(r4, bBase3 + bStg); S[12] = r4[0]; S[13] = r4[1]; S[14] = r4[2]; S[15] = r4[3]; }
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
  constexpr uint64_t KD_HI = ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
  const uint32_t kdLo = kd0Lo + (uint32_t)s * (STG >> 4);
  const uint64_t kd0 = KD_HI | (uint64_t)kdLo, kd1 = KD_HI | (uint64_t)(kdLo + 2u);
  if constexpr (N == 16) { mmaSTail_SS(S, qa0, kd0); mmaSTail_SS(S, qa1, kd1); }
  else if constexpr (N == 32) { mmaSHalf_SS(S, qa0, kd0); mmaSHalf_SS(S, qa1, kd1); }
  else if constexpr (N == 48) { mmaS48_SS(S, qa0, kd0); mmaS48_SS(S, qa1, kd1); }
  else { mmaS_SS(S, qa0, kd0); mmaS_SS(S, qa1, kd1); }
  wgCommit();
}

template <int N, int STG>
FL90_DEVI void issueQK8_4x4(int s, uint32_t kd0Lo, uint32_t q, uint32_t (&S)[16]) {
  const uint64_t qa = desc32(q);
  fenceR(S); wgFence();
  constexpr uint64_t KD32_HI = ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62);
  const uint64_t kd = KD32_HI | (uint64_t)(kd0Lo + (uint32_t)s * (STG >> 4));
  if constexpr (N == 16) mmaS8Tail_SS(S, qa, kd);
  else if constexpr (N == 32) mmaS8Half_SS(S, qa, kd);
  else if constexpr (N == 48) mmaS8_48_SS(S, qa, kd);
  else mmaS8_SS(S, qa, kd);
  wgCommit();
}

template <int N, bool IS_LAST, int STG, bool BT>
FL90_DEVI void loadQK8_4x4(int tq, int t, int s, uint32_t ph, int n, int tig,
                           uint64_t* full, uint32_t bBase0, uint32_t bBase1, uint32_t bBase2, uint32_t bBase3,
                           uint32_t kd0Lo, uint64_t qa, uint32_t (&S)[16]) {
  if (tq == 0) barWait(full + s, ph);
  if constexpr (BT) {
    loadBiasMaskXor4x4<N, IS_LAST, STG, true>(t, tq, s, n, tig, bBase0, S);
  } else {
    const uint32_t bStg = (uint32_t)s * STG + (uint32_t)tq * BIAS_B;
    uint32_t r4[4];
    ldsm4x(r4, bBase0 + bStg); S[0] = r4[0]; S[1] = r4[1]; S[2] = r4[2]; S[3] = r4[3];
    if constexpr (N >= 32) { ldsm4x(r4, bBase1 + bStg); S[4] = r4[0]; S[5] = r4[1]; S[6] = r4[2]; S[7] = r4[3]; }
    if constexpr (N >= 48) { ldsm4x(r4, bBase2 + bStg); S[8] = r4[0]; S[9] = r4[1]; S[10] = r4[2]; S[11] = r4[3]; }
    if constexpr (N >= 64) { ldsm4x(r4, bBase3 + bStg); S[12] = r4[0]; S[13] = r4[1]; S[14] = r4[2]; S[15] = r4[3]; }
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
  }
  fenceR(S); wgFence();
  constexpr uint64_t KD32_HI = ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62);
  const uint64_t kd = KD32_HI | (uint64_t)(kd0Lo + (uint32_t)s * (STG >> 4));
  if constexpr (N == 16) mmaS8Tail_SS(S, qa, kd);
  else if constexpr (N == 32) mmaS8Half_SS(S, qa, kd);
  else if constexpr (N == 48) mmaS8_48_SS(S, qa, kd);
  else mmaS8_SS(S, qa, kd);
  wgCommit();
}

// Adapted from WARP e1c41ad3 for --approx with E4M3 queries and keys.
// Encode 8 * (score - ceil(peak)) + 80 in half subnormal units. Only
// the low byte becomes an E4M3 probability. Recenter before the code
// can exceed 124. V and the denominator columns share the same scale.
FL90_DEVI uint32_t foldBpv8(uint32_t c) {   // (80 - 8c) x 2^-24, exact for c in [-1025, 1000]
  uint32_t b;
  asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(b) : "r"(c), "r"(0x80088008u), "r"(0x00500050u));
  return b;
}
FL90_DEVI uint32_t pv8Code(uint32_t s, uint32_t b) {
  uint32_t r;
  asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(s), "r"(0x00080008u), "r"(b));
  return r;
}
FL90_DEVI uint32_t prmt6420(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, 0x6420;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
FL90_DEVI void mmaOLH8(uint32_t (&l)[2], uint32_t (&d)[8], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n40k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9}, {%10,%11,%12,%13}, %14, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(l[0]), "+r"(l[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
template<bool PACKED>
FL90_DEVI uint64_t v8Desc(uint32_t a) {
  if constexpr (!PACKED) return desc64(a);
  // Four rows share each group of eight V channels. Group four is
  // the constant denominator tile just beyond the 16 KiB payload.
  return uint64_t((a >> 4) & 0x3fffu) | (1ull << 16) | (128ull << 32) | (2ull << 62);
}
template <bool IS_FIRST, int N, bool PACKED>
FL90_DEVI void softmaxPV8(uint32_t (&S)[16], PVAcc4x4& acc, __half2& threshold, uint32_t& ovfBad, uint32_t v8) {
  constexpr float thOff = 4.5f;
  __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
  for (int nb = 1; nb < N / 8; ++nb) {
    x0 = __hmax2_nan(x0, asH2(S[2 * nb]));
    x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1]));
  }
  if (IS_FIRST || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
    __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
    both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
    both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
    const __half2 kOff = __float2half2_rn(thOff + 1.f), kLow = __float2half2_rn(-1025.f);
    __half2 cOld = kLow;
    if constexpr (!IS_FIRST) { cOld = __hsub2(threshold, kOff); both = __hmax2_nan(both, cOld); }
    const float2 nf = __half22float2(both);
    if ((nf.x != -INFINITY) && !(nf.x >= -1024.f && nf.x <= 1000.f)) ovfBad |= 0x00008000u;
    if ((nf.y != -INFINITY) && !(nf.y >= -1024.f && nf.y <= 1000.f)) ovfBad |= 0x80000000u;
    const __half2 cNew = __floats2half2_rn(ceilf(nf.x), ceilf(nf.y));
    if constexpr (!IS_FIRST) {
      uint32_t sc;
      asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc)
          : "r"(asU32(__hsub2(__hmax2(cOld, kLow), __hmax2(cNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
      asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
      const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
      acc.scalePair(__low2half2(sch), __high2half2(sch));
    }
    threshold = __hadd2(cNew, kOff);
    acc.bias = asH2(foldBpv8(asU32(__hmax2(cNew, kLow))));
  }
  const uint32_t b0 = asU32(__low2half2(acc.bias));
  const uint32_t b1 = asU32(__high2half2(acc.bias));
  acc.fence();
#pragma unroll
  for (int i = 0; i < 2 * (N / 8); ++i) S[i] = pv8Code(S[i], (i & 1) ? b1 : b0);
  {   // Keep the packed A fragment live in S until the WGMMA wait.
    uint32_t w[8];
    w[0] = prmt6420(S[0], S[2]); w[1] = prmt6420(S[1], S[3]);
    w[2] = N >= 32 ? prmt6420(S[4], S[6]) : 0u; w[3] = N >= 32 ? prmt6420(S[5], S[7]) : 0u;
    w[4] = N >= 48 ? prmt6420(S[8], S[10]) : 0u; w[5] = N >= 48 ? prmt6420(S[9], S[11]) : 0u;
    w[6] = N >= 64 ? prmt6420(S[12], S[14]) : 0u; w[7] = N >= 64 ? prmt6420(S[13], S[15]) : 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) S[i] = w[i];
  }
  fenceR(S);
  wgFence();
  // WARP C182. Both fragments share the same 64-byte swizzle.
  const uint64_t vd = v8Desc<PACKED>(v8);
  mmaOLH8(acc.l, acc.o, S, vd);
  if constexpr (N >= 48) mmaOLH8(acc.l, acc.o, S + 4, vd + 2ull);
  wgCommit();
}

template<bool GATHER8 = false>
FL90_DEVI void writeOut4x4(const Params& p, int row0, int wg, int h, int qOff,
                           int warp, int g, int tig, const PVAcc4x4& acc) {
  const bool live = row0 + wg < p.rows;
  const float inv0 = acc.inv(0, p.outSc), inv1 = acc.inv(1, p.outSc);
  uint32_t bad = 0u;
#pragma unroll
  for (int side = 0; side < 2; ++side) {
    const float inv = side ? inv1 : inv0;
    const int i = qOff + warp * 16 + side * 8 + g;
    uint32_t r[4];
#pragma unroll
    for (int et = 0; et < 4; ++et) { r[et] = acc.packOut(et, side, inv); }
    if constexpr (GATHER8) {
      // WARP 5f6a1bae. Pair channels (0,1) with (8,9) in each
      // 16-byte group so one LDSM word supplies two gate fragments.
      uint16_t b[4];
#pragma unroll
      for (int j = 0; j < 4; ++j)
        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(b[j]) : "r"(r[j]));
      const uint32_t lo = b[0] | (uint32_t(b[1]) << 16);
      const uint32_t hi = b[2] | (uint32_t(b[3]) << 16);
      const uint32_t partner = __shfl_xor_sync(~0u, (tig & 1) ? lo : hi, 1);
      if (live && i < p.n) {
        const uint2 bytes = (tig & 1) ? make_uint2(partner, hi) : make_uint2(lo, partner);
        const int offset = (tig & 1) * 16 + (tig >> 1) * 8;
        *reinterpret_cast<uint2*>(static_cast<uint8_t*>(p.out) + size_t(row0 + wg) * p.outRowStride
                                  + size_t(i) * p.outPosStride + h * 32 + offset) = bytes;
        bad |= expCarry2_4(acc.sideSum(r, side));
      }
      continue;
    }
    const uint32_t s01 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[0] : r[1], 1);
    const uint32_t s23 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[2] : r[3], 1);
    const uint32_t p0 = (tig & 1) ? s01 : r[0], p1 = (tig & 1) ? r[1] : s01;
    const uint32_t q0v = (tig & 1) ? s23 : r[2], q1v = (tig & 1) ? r[3] : s23;
    const uint32_t u0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p0 : q0v, 2);
    const uint32_t u1 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p1 : q1v, 2);
    if (live && i < p.n) {
      const uint4 out4 = (tig & 2) ? make_uint4(u0, u1, q0v, q1v) : make_uint4(p0, p1, u0, u1);
      *reinterpret_cast<uint4*>(reinterpret_cast<half*>(p.out) + (size_t)(row0 + wg) * p.outRowStride
                                + (size_t)i * p.outPosStride + h * 32 + tig * 8) = out4;
      bad |= expCarry2_4(acc.sideSum(r, side));
    }
  }
  if ((bad & 0x80008000u) && p.pvBad) atomicExch(p.pvBad, 1u);
}
#endif

// FP16 Q/K, two K/V stages.
template <int LAST, bool ROW_HEADS, bool LINEAR, bool SPLIT = false, bool PACKED = false>
__global__ void __launch_bounds__(640, 1) streamRows16_4x4K(const __grid_constant__ Params p) {
#if LF_FL90
  // Two fragments per fence help the partial 32/48-key tails. Full
  // 64-key tails serialize WGMMA at this register budget on CUDA 12.8.
  constexpr int GROUP = LINEAR && (LAST == 32 || LAST == 48) ? 2 : 1;
  constexpr int D = 32, NST = 2, QSLOTS = 1;
  constexpr int KV_ROW = BK * D * 4;
  constexpr int STG = 4 * BIAS_B + 4 * KV_ROW;
  constexpr int Q_TILE = 4 * BQ * D * 2;
  constexpr int Q_QUAD = 4 * Q_TILE;
  constexpr int O_ONES = NST * STG;
  constexpr int O_Q = O_ONES + 2048;
  constexpr int O_BARS = O_Q + QSLOTS * Q_QUAD;
  constexpr int TOTAL_B = O_BARS + (2 * NST + 2 * QSLOTS) * 8;
  static_assert(TOTAL_B <= 232448, "streamRows16_4x4K smem");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full   = reinterpret_cast<uint64_t*>(smem + O_BARS);
  uint64_t* empty  = full + NST;
  uint64_t* qFull  = empty + NST;
  uint64_t* qEmpty = qFull + QSLOTS;
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  const int n = p.n, heads = p.heads, tiles = (n + BK - 1) / BK;
  const int qt1 = (n + BQ - 1) / BQ, rg4 = (p.rows + 3) / 4;
  const int qtp = (qt1 + 3) / 4;
  const int nQuad = qt1 - 3 * qtp;
  const int nTrip = qtp - nQuad;
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 16); }
    barInit(qFull, 1); barInit(qEmpty, 16);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (tid < 512) reinterpret_cast<uint32_t*>(smem + O_ONES)[tid] = LINEAR ? p.denom16 : 0x3c003c00u;
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();

  auto gcdInt = [](int a, int b) { while (b) { int t = a % b; a = b; b = t; } return a; };
  const int G = (int)gridDim.x;
  const int rotMode = (nTrip == 0 || gcdInt(G, qtp) == 1) ? 0
                    : (gcdInt(G + 1, qtp) == 1) ? 1
                    : (gcdInt(G + 3, qtp) == 1) ? 3 : 5;
  auto itemAt = [&](int k, int& q0, int& row0, int& h, bool& isTrip) -> bool {
    const int c = blockIdx.x;
    if (SPLIT && G == 114)
      return split114<ROW_HEADS, BQ>(p.items, rg4, qtp, k, c, q0, row0, h, isTrip);
    int item;
    if (G == 114 && heads == 4 && p.rows == n && (qt1 == 13 || (qt1 == 19 && !LINEAR))) {
      if (c + k * 114 >= p.items) return false;
      item = qt1 == 13 ? balance114<4, 1, 16>(p.items, k, c) : balance114<5, 4, 35>(p.items, k, c);
    } else {
      const int b = rotMode == 0 ? c : (c + k * rotMode) % G;
      item = b + k * G;
      if (item >= p.items) return false;
    }
    int qi;
    if constexpr (ROW_HEADS) {
      const int rg = item / (heads * qtp), rem = item - rg * (heads * qtp);
      h = rem / qtp; qi = rem - h * qtp; row0 = rg * 4;
    } else {
      const int hq = rg4 * qtp;
      h = item / hq; const int rem = item - h * hq, rg = rem / qtp;
      qi = rem - rg * qtp; row0 = rg * 4;
    }
    isTrip = (qi >= nQuad);
    q0 = (isTrip ? (nQuad * 4 + (qi - nQuad) * 3) : (qi * 4)) * BQ;
    return true;
  };
  if (wg == 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    if ((tid & 127) == 0) {
      uint32_t u = 0;
      int q0, row0, h; bool isTrip;
      const uint32_t qDst = su(smem) + O_Q;
      for (int k = 0; itemAt(k, q0, row0, h, isTrip); ++k) {
        if (k > 0) barWait(qEmpty, (uint32_t)((k - 1) & 1));
        barExpect(qFull, isTrip ? (uint32_t)(3 * Q_TILE) : (uint32_t)Q_QUAD);
        tma3(qDst,              &p.mq8, qFull, h * D, q0,          row0);
        tma3(qDst + Q_TILE,     &p.mq8, qFull, h * D, q0 + BQ,     row0);
        tma3(qDst + 2 * Q_TILE, &p.mq8, qFull, h * D, q0 + 2 * BQ, row0);
        if (!isTrip) tma3(qDst + 3 * Q_TILE, &p.mq8, qFull, h * D, q0 + 3 * BQ, row0);
        const uint32_t stgBytes = isTrip ? (uint32_t)(STG - BIAS_B) : (uint32_t)STG;
#pragma unroll 1
        for (int t = 0; t < tiles; ++t, ++u) {
          const int s = (int)(u & 1u);
          if (u >= NST) barWait(empty + s, ((u >> 1) - 1u) & 1u);
          const uint32_t st = su(smem) + (uint32_t)s * STG;
          barExpect(full + s, stgBytes);
          tma3(st,              &p.mb, full + s, t * BK, q0,          h);
          tma3(st + BIAS_B,     &p.mb, full + s, t * BK, q0 + BQ,     h);
          tma3(st + 2 * BIAS_B, &p.mb, full + s, t * BK, q0 + 2 * BQ, h);
          if (!isTrip) tma3(st + 3 * BIAS_B, &p.mb, full + s, t * BK, q0 + 3 * BQ, h);
          if constexpr (PACKED)
            tma3(st + 4 * BIAS_B, &p.mk8, full + s, 0, 0, (row0 / 4 * tiles + t) * 4 + h);
          else
            asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes "
                         "[%0], [%1, {%3, %4, %5, %6}], [%2];\n"
                         :: "r"(st + 4 * BIAS_B), "l"(&p.mk8), "r"(su(full + s)),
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
  const uint32_t q0Off = O_Q + (uint32_t)wg * 4096u;
  const uint32_t q0Addr = __shfl_sync(~0u, smBase + q0Off, 0);
  const uint32_t q1Addr = q0Addr + Q_TILE, q2Addr = q0Addr + 2u * Q_TILE, q3Addr = q0Addr + 3u * Q_TILE;
  const uint32_t k0Stage = __shfl_sync(~0u, smBase + (uint32_t)(4 * BIAS_B + wg * KV_ROW), 0);
  const uint32_t v0Stage = k0Stage + 4096u;
  const uint32_t kd0Lo = (uint32_t)desc64(k0Stage);
  const uint32_t startBaseS = __shfl_sync(~0u, (v0Stage >> 4) + ((su(smem + O_ONES) - v0Stage) << 12), 0);
  const uint32_t startStepS = ((uint32_t)STG >> 4) - ((uint32_t)STG << 12);
  const uint64_t qd0_0 = desc64(q0Addr), qd0_1 = desc64(q0Addr + 32u);
  const uint64_t qd1_0 = desc64(q1Addr), qd1_1 = desc64(q1Addr + 32u);
  const uint64_t qd2_0 = desc64(q2Addr), qd2_1 = desc64(q2Addr + 32u);
  const uint64_t qd3_0 = desc64(q3Addr), qd3_1 = desc64(q3Addr + 32u);
  uint32_t u = 0;
  int q0, row0, h; bool isTrip;
  for (int k = 0; itemAt(k, q0, row0, h, isTrip); ++k) {
    barWait(qFull, (uint32_t)(k & 1));
    auto scaleQTile = [&](uint32_t byteOff) __attribute__((always_inline)) {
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
    if constexpr (LINEAR) {
      // Assign a query tile to a warpgroup so adjacent rows can
      // share its bias. Each group scales only its own Q fragments.
      // Keep the original row schedule for the default exponential.
      const int wgU = __shfl_sync(~0u, wg, 0);
      const int tqA = wgU < 2 ? 0 : 2, rA0 = (wgU & 1) * 2;
      if (isTrip) {
        // Groups 0/1 split query 0, groups 2/3 split query 2.
        // Each group also handles one row of query 1.
        scaleQTile(O_Q + tqA * Q_TILE + rA0 * 4096u);
        scaleQTile(O_Q + tqA * Q_TILE + (rA0 + 1) * 4096u);
        scaleQTile(O_Q + Q_TILE + wgU * 4096u);
      } else {
#pragma unroll
        for (int r = 0; r < 4; ++r) scaleQTile(O_Q + wgU * Q_TILE + r * 4096u);
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
      const uint32_t kBase0 = __shfl_sync(~0u, smBase + 4u * BIAS_B, 0);
      const uint32_t kdBase0 = (uint32_t)desc64(kBase0);
      const uint32_t vBase0 = kBase0 + 4096u;
      const uint32_t vStart0 = __shfl_sync(~0u, (vBase0 >> 4) + ((su(smem + O_ONES) - vBase0) << 12), 0);
      constexpr uint32_t KD_RSTEP = KV_ROW >> 4;
      constexpr uint32_t V_RSTEP = ((uint32_t)KV_ROW >> 4) - ((uint32_t)KV_ROW << 12);
      if (isTrip) {
        const uint32_t qA0Addr = __shfl_sync(~0u, smBase + O_Q + (uint32_t)tqA * Q_TILE + (uint32_t)rA0 * 4096u, 0);
        const uint32_t qBAddr  = __shfl_sync(~0u, smBase + O_Q + Q_TILE + (uint32_t)wgU * 4096u, 0);
        PVAcc4x4 a0{}, a1{}, a2{};
        __half2 peaks0 = __float2half2_rn(-65504.f), peaks1 = peaks0, peaks2 = peaks0;
        uint32_t biasA[16], carry[16];
        int curS = (int)(u & 1u); uint32_t curPh = (u >> 1) & 1u;
        barWait(full + curS, curPh);
        loadBiasMaskXor4x4<64, false, STG>(0, tqA, curS, n, tig, bBase0, biasA);
#define STEP3_16_BS(T_IDX, FIRST, CW, CLAST, HASNXT, NW, NLAST) do { \
          copyBias4x4<CW>(biasA, carry); \
          issueQK16_4x4<CW, STG>(curS, kdBase0 + (uint32_t)rA0 * KD_RSTEP, qA0Addr, carry); \
          issueQK16_4x4<CW, STG>(curS, kdBase0 + (uint32_t)(rA0 + 1) * KD_RSTEP, qA0Addr + 4096u, biasA); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(carry); \
          softmaxPV_4x4<CW, FIRST, LINEAR, GROUP>(curS, vStart0 + (uint32_t)rA0 * V_RSTEP, startStepS, carry, a0, peaks0); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(biasA); \
          softmaxPV_4x4<CW, FIRST, LINEAR, GROUP>(curS, vStart0 + (uint32_t)(rA0 + 1) * V_RSTEP, startStepS, biasA, a1, peaks1); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(carry); a0.fence(); \
          loadBiasMaskXor4x4<CW, CLAST, STG>(T_IDX, 1, curS, n, tig, bBase0, carry); \
          issueQK16_4x4<CW, STG>(curS, kdBase0 + (uint32_t)wgU * KD_RSTEP, qBAddr, carry); \
          wgWait0(); fenceR(biasA); a1.fence(); fenceR(carry); \
          if constexpr (!(HASNXT)) { if (lane == 0) barArrive(qEmpty); } \
          softmaxPV_4x4<CW, FIRST, LINEAR, GROUP>(curS, vStart0 + (uint32_t)wgU * V_RSTEP, startStepS, carry, a2, peaks2); \
          if constexpr (HASNXT) { \
            int nxtS = curS ^ 1; uint32_t nxtPh = curPh ^ (uint32_t)(nxtS == 0); \
            barWait(full + nxtS, nxtPh); \
            loadBiasMaskXor4x4<NW, NLAST, STG>((T_IDX) + 1, tqA, nxtS, n, tig, bBase0, biasA); \
            wgWait0(); fenceR(carry); a2.fence(); \
            if (lane == 0) barArrive(empty + curS); \
            curS = nxtS; curPh = nxtPh; \
          } else { \
            wgWait0(); fenceR(carry); a2.fence(); \
            if (lane == 0) barArrive(empty + curS); \
          } \
        } while (0)
        STEP3_16_BS(0, true, 64, false, true, 64, false); ++u;
#pragma unroll 1
        for (int t = 1; t < tiles - 2; ++t, ++u) {
          STEP3_16_BS(t, false, 64, false, true, 64, false);
        }
        STEP3_16_BS(tiles - 2, false, 64, false, true, LAST, true); ++u;
        STEP3_16_BS(tiles - 1, false, LAST, true, false, LAST, true); ++u;
#undef STEP3_16_BS
        writeOut4x4(p, row0, rA0,     h, q0 + tqA * BQ, warp, g, tig, a0);
        writeOut4x4(p, row0, rA0 + 1, h, q0 + tqA * BQ, warp, g, tig, a1);
        writeOut4x4(p, row0, wgU,     h, q0 + BQ,       warp, g, tig, a2);
      } else {
        // Issue rows in pairs, reloading the same bias for the
        // second pair to keep both products in flight without spills.
        const uint32_t qWgAddr = __shfl_sync(~0u, smBase + O_Q + (uint32_t)wgU * Q_TILE, 0);
        PVAcc4x4 a0{}, a1{}, a2{}, a3{};
        __half2 peaks0 = __float2half2_rn(-65504.f), peaks1 = peaks0, peaks2 = peaks0, peaks3 = peaks0;
        uint32_t bias[16], carry[16];
        int curS = (int)(u & 1u); uint32_t curPh = (u >> 1) & 1u;
        barWait(full + curS, curPh);
        loadBiasMaskXor4x4<64, false, STG>(0, wgU, curS, n, tig, bBase0, bias);
#define STEP4_16_QWG(T_IDX, FIRST, CW, CLAST, HASNXT, NW, NLAST) do { \
          copyBias4x4<CW>(bias, carry); \
          issueQK16_4x4<CW, STG>(curS, kdBase0, qWgAddr, carry); \
          issueQK16_4x4<CW, STG>(curS, kdBase0 + 1u * KD_RSTEP, qWgAddr + 4096u, bias); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); fenceR(carry); \
          softmaxPV_4x4<CW, FIRST, LINEAR, GROUP>(curS, vStart0, startStepS, carry, a0, peaks0); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); fenceR(bias); \
          softmaxPV_4x4<CW, FIRST, LINEAR, GROUP>(curS, vStart0 + 1u * V_RSTEP, startStepS, bias, a1, peaks1); \
          wgWait0(); fenceR(carry); fenceR(bias); a0.fence(); a1.fence(); \
          loadBiasMaskXor4x4<CW, CLAST, STG>(T_IDX, wgU, curS, n, tig, bBase0, bias); \
          copyBias4x4<CW>(bias, carry); \
          issueQK16_4x4<CW, STG>(curS, kdBase0 + 2u * KD_RSTEP, qWgAddr + 8192u, carry); \
          issueQK16_4x4<CW, STG>(curS, kdBase0 + 3u * KD_RSTEP, qWgAddr + 12288u, bias); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); fenceR(carry); \
          softmaxPV_4x4<CW, FIRST, LINEAR, GROUP>(curS, vStart0 + 2u * V_RSTEP, startStepS, carry, a2, peaks2); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); fenceR(bias); \
          if constexpr (!(HASNXT)) { if (lane == 0) barArrive(qEmpty); } \
          softmaxPV_4x4<CW, FIRST, LINEAR, GROUP>(curS, vStart0 + 3u * V_RSTEP, startStepS, bias, a3, peaks3); \
          wgWait0(); fenceR(carry); fenceR(bias); a2.fence(); a3.fence(); \
          if (lane == 0) barArrive(empty + curS); \
          if constexpr (HASNXT) { curS ^= 1; curPh ^= (curS == 0); barWait(full + curS, curPh); \
            loadBiasMaskXor4x4<NW, NLAST, STG>((T_IDX) + 1, wgU, curS, n, tig, bBase0, bias); } \
        } while (0)
        STEP4_16_QWG(0, true, 64, false, true, 64, false); ++u;
#pragma unroll 1
        for (int t = 1; t < tiles - 2; ++t, ++u) {
          STEP4_16_QWG(t, false, 64, false, true, 64, false);
        }
        STEP4_16_QWG(tiles - 2, false, 64, false, true, LAST, true); ++u;
        STEP4_16_QWG(tiles - 1, false, LAST, true, false, LAST, true); ++u;
#undef STEP4_16_QWG
        const int qOff = q0 + wgU * BQ;
        writeOut4x4(p, row0, 0, h, qOff, warp, g, tig, a0);
        writeOut4x4(p, row0, 1, h, qOff, warp, g, tig, a1);
        writeOut4x4(p, row0, 2, h, qOff, warp, g, tig, a2);
        writeOut4x4(p, row0, 3, h, qOff, warp, g, tig, a3);
      }
      continue;
    }
    scaleQTile(q0Off);
    scaleQTile(q0Off + Q_TILE);
    scaleQTile(q0Off + 2u * Q_TILE);
    if (!isTrip) scaleQTile(q0Off + 3u * Q_TILE);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
    if (isTrip) {
      PVAcc4x4 a0{}, a1{}, a2{};
      __half2 peaks0 = __float2half2_rn(-65504.f);
      __half2 peaks1 = __float2half2_rn(-65504.f);
      __half2 peaks2 = __float2half2_rn(-65504.f);
      uint32_t carry[16], next[16];
      int curS = (int)(u & 1u); uint32_t curPh = (u >> 1) & 1u;
      loadQK16_4x4<64, false, STG>(0, 0, curS, curPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd0_0, qd0_1, carry);
      wgWait0(); fenceR(carry);
#define STEP3_16(T_IDX, FIRST, CW, CLAST, HASNXT, NW, NLAST) do { \
        softmaxPV_4x4<CW, FIRST, LINEAR, GROUP>(curS, startBaseS, startStepS, carry, a0, peaks0); \
        loadQK16_4x4<CW, CLAST, STG>(1, T_IDX, curS, curPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd1_0, qd1_1, next); \
        wgWait0(); fenceR(carry); fenceR(next); a0.fence(); \
        softmaxPV_4x4<CW, FIRST, LINEAR, GROUP>(curS, startBaseS, startStepS, next, a1, peaks1); \
        loadQK16_4x4<CW, CLAST, STG>(2, T_IDX, curS, curPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd2_0, qd2_1, carry); \
        wgWait0(); fenceR(next); fenceR(carry); a1.fence(); \
        if constexpr (!(HASNXT)) { if (lane == 0) barArrive(qEmpty); } \
        softmaxPV_4x4<CW, FIRST, LINEAR, GROUP>(curS, startBaseS, startStepS, carry, a2, peaks2); \
        if constexpr (HASNXT) { \
          int nxtS = curS ^ 1; uint32_t nxtPh = curPh ^ (uint32_t)(nxtS == 0); \
          loadQK16_4x4<NW, NLAST, STG>(0, (T_IDX) + 1, nxtS, nxtPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd0_0, qd0_1, next); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(carry); a2.fence(); \
          if (lane == 0) barArrive(empty + curS); \
          wgWait0(); fenceR(next); \
          for (int i = 0; i < 16; ++i) { carry[i] = next[i]; } \
          curS = nxtS; curPh = nxtPh; \
        } else { \
          wgWait0(); fenceR(carry); a2.fence(); \
          if (lane == 0) barArrive(empty + curS); \
        } \
      } while (0)
      STEP3_16(0, true, 64, false, true, 64, false); ++u;
#pragma unroll 1
      for (int t = 1; t < tiles - 2; ++t, ++u) {
        STEP3_16(t, false, 64, false, true, 64, false);
      }
      STEP3_16(tiles - 2, false, 64, false, true, LAST, true); ++u;
      STEP3_16(tiles - 1, false, LAST, true, false, LAST, true); ++u;
#undef STEP3_16
      writeOut4x4(p, row0, wg, h, q0, warp, g, tig, a0);
      writeOut4x4(p, row0, wg, h, q0 + BQ, warp, g, tig, a1);
      writeOut4x4(p, row0, wg, h, q0 + 2 * BQ, warp, g, tig, a2);
    } else {
      PVAcc4x4 a0{}, a1{}, a2{}, a3{};
      __half2 peaks0 = __float2half2_rn(-65504.f);
      __half2 peaks1 = __float2half2_rn(-65504.f);
      __half2 peaks2 = __float2half2_rn(-65504.f);
      __half2 peaks3 = __float2half2_rn(-65504.f);
      uint32_t carry[16], next[16];
      int curS = (int)(u & 1u); uint32_t curPh = (u >> 1) & 1u;
      loadQK16_4x4<64, false, STG>(0, 0, curS, curPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd0_0, qd0_1, carry);
      wgWait0(); fenceR(carry);
#define STEP4_16(T_IDX, FIRST, CW, CLAST, HASNXT, NW, NLAST) do { \
        softmaxPV_4x4<CW, FIRST, LINEAR, GROUP>(curS, startBaseS, startStepS, carry, a0, peaks0); \
        loadQK16_4x4<CW, CLAST, STG>(1, T_IDX, curS, curPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd1_0, qd1_1, next); \
        wgWait0(); fenceR(carry); fenceR(next); a0.fence(); \
        softmaxPV_4x4<CW, FIRST, LINEAR, GROUP>(curS, startBaseS, startStepS, next, a1, peaks1); \
        loadQK16_4x4<CW, CLAST, STG>(2, T_IDX, curS, curPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd2_0, qd2_1, carry); \
        wgWait0(); fenceR(next); fenceR(carry); a1.fence(); \
        softmaxPV_4x4<CW, FIRST, LINEAR, GROUP>(curS, startBaseS, startStepS, carry, a2, peaks2); \
        loadQK16_4x4<CW, CLAST, STG>(3, T_IDX, curS, curPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd3_0, qd3_1, next); \
        wgWait0(); fenceR(carry); fenceR(next); a2.fence(); \
        if constexpr (!(HASNXT)) { if (lane == 0) barArrive(qEmpty); } \
        softmaxPV_4x4<CW, FIRST, LINEAR, GROUP>(curS, startBaseS, startStepS, next, a3, peaks3); \
        if constexpr (HASNXT) { \
          int nxtS = curS ^ 1; uint32_t nxtPh = curPh ^ (uint32_t)(nxtS == 0); \
          loadQK16_4x4<NW, NLAST, STG>(0, (T_IDX) + 1, nxtS, nxtPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd0_0, qd0_1, carry); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(next); a3.fence(); \
          if (lane == 0) barArrive(empty + curS); \
          wgWait0(); fenceR(carry); \
          curS = nxtS; curPh = nxtPh; \
        } else { \
          wgWait0(); fenceR(next); a3.fence(); \
          if (lane == 0) barArrive(empty + curS); \
        } \
      } while (0)
      STEP4_16(0, true, 64, false, true, 64, false); ++u;
#pragma unroll 1
      for (int t = 1; t < tiles - 2; ++t, ++u) {
        STEP4_16(t, false, 64, false, true, 64, false);
      }
      STEP4_16(tiles - 2, false, 64, false, true, LAST, true); ++u;
      STEP4_16(tiles - 1, false, LAST, true, false, LAST, true); ++u;
#undef STEP4_16
      writeOut4x4(p, row0, wg, h, q0, warp, g, tig, a0);
      writeOut4x4(p, row0, wg, h, q0 + BQ, warp, g, tig, a1);
      writeOut4x4(p, row0, wg, h, q0 + 2 * BQ, warp, g, tig, a2);
      writeOut4x4(p, row0, wg, h, q0 + 3 * BQ, warp, g, tig, a3);
    }
  }
#endif
}

// E4M3 Q/K, FP16 bias, FP16 or transposed E4M3 V, three K/V stages.
template <int LAST, bool ROW_HEADS, bool LINEAR, bool SPLIT = false, bool VT = false, bool PACKED = false, bool BT = false, int HOLD = 0, bool GATHER8 = false, bool PAIR = false>
__global__ void __launch_bounds__(640, 1) streamRows8_4x4K(const __grid_constant__ Params p) {
#if LF_FL90
  static_assert(!BT || PACKED);
  constexpr int D = 32, NST = 3, QSLOTS = VT ? 2 : 1;
  constexpr int K_BLK = 4 * BK * D;
  constexpr int V_ROW = VT ? 2560 : BK * D * 2;
  constexpr int V_BLK = 4 * V_ROW;
  // WARP C176's paired tail adapted to the three-stage packed FP8 layout.
  // On the tail, two unused 8 KiB bias slots hold a second packed KV.
  // Its 2 KiB denominator must stay initialized even on ordinary quads.
  static_assert(!PAIR || (VT && PACKED && ROW_HEADS && !SPLIT && LINEAR));
  constexpr int KV0 = 4 * BIAS_B + (PAIR ? 2048 : 0);
  constexpr int STG = KV0 + K_BLK + V_BLK;
  constexpr int Q_TILE = 4 * BQ * D;
  constexpr int Q_QUAD = 4 * Q_TILE;
  constexpr int O_ONES = NST * STG;
  constexpr int O_Q = O_ONES + 2048;
  constexpr int O_BARS = O_Q + QSLOTS * Q_QUAD;
  constexpr int TOTAL_B = O_BARS + (2 * NST + 2 * QSLOTS) * 8;
  static_assert(TOTAL_B <= 232448, "streamRows8_4x4K smem");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full   = reinterpret_cast<uint64_t*>(smem + O_BARS);
  uint64_t* empty  = full + NST;
  uint64_t* qFull  = empty + NST;
  uint64_t* qEmpty = qFull + QSLOTS;
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  const int n = p.n, heads = p.heads, Wd = heads * D, tiles = (n + BK - 1) / BK;
  const int qt1 = (n + BQ - 1) / BQ, rg4 = (p.rows + 3) / 4;
  const int qtp = (qt1 + 3) / 4;
  const int nQuad = qt1 - 3 * qtp;
  const int nTrip = qtp - nQuad;
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 16); }
#pragma unroll
    for (int i = 0; i < QSLOTS; ++i) { barInit(qFull + i, 1); barInit(qEmpty + i, 16); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if constexpr (VT) {
    // Each stage holds four [40][64] tiles. TMA fills the first
    // 32 channels. The final eight rows are constant E4M3 denominator weights.
    for (int w = tid; w < NST * 4 * 128; w += 640) {
      const int slot = w / 128;
      reinterpret_cast<uint32_t*>(smem + (slot / 4) * STG + KV0 + K_BLK +
                                  (PACKED ? 8192 + (slot % 4) * 512 : (slot % 4) * V_ROW + 2048))[w % 128] = p.denom8;
      if constexpr (PAIR)
        reinterpret_cast<uint32_t*>(smem + (slot / 4) * STG + 4 * BIAS_B + (slot % 4) * 512)[w % 128] = p.denom8;
    }
  } else if (tid < 512) reinterpret_cast<uint32_t*>(smem + O_ONES)[tid] = LINEAR ? p.denom16 : 0x3c003c00u;
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();

  auto gcdInt = [](int a, int b) { while (b) { int t = a % b; a = b; b = t; } return a; };
  const int G = (int)gridDim.x;
  const int rotMode = (nTrip == 0 || gcdInt(G, qtp) == 1) ? 0
                    : (gcdInt(G + 1, qtp) == 1) ? 1
                    : (gcdInt(G + 3, qtp) == 1) ? 3 : 5;
  auto itemAt = [&](int k, int& q0, int& row0, int& h, bool& tail) -> bool {
    const int c = blockIdx.x;
    if constexpr (PAIR) {
      // For each head and eight rows, visit the full quads for rows
      // 0..3, then rows 4..7, then the two remaining queries for all eight.
      const int i = c + k * G;
      if (i >= p.items) return false;
      const int nq = qt1 / 4, count = 2 * nq + 1;
      const int group = i / (4 * count), rem = i - group * 4 * count;
      h = rem / count;
      const int q = rem - h * count;
      tail = q == 2 * nq;
      row0 = group * 8 + ((q >= nq && !tail) ? 4 : 0);
      q0 = (q >= nq ? q - nq : q) * 4 * BQ;
      return true;
    }
    if (SPLIT && G == 114)
      return split114<ROW_HEADS, BQ>(p.items, rg4, qtp, k, c, q0, row0, h, tail);
    int item;
    if (G == 114 && heads == 4 && p.rows == n && (qt1 == 13 || (qt1 == 19 && !LINEAR))) {
      if (c + k * 114 >= p.items) return false;
      item = qt1 == 13 ? balance114<4, 1, 16>(p.items, k, c) : balance114<5, 4, 35>(p.items, k, c);
    } else {
      const int b = rotMode == 0 ? c : (c + k * rotMode) % G;
      item = b + k * G;
      if (item >= p.items) return false;
    }
    int qi;
    if constexpr (ROW_HEADS) {
      const int rg = item / (heads * qtp), rem = item - rg * (heads * qtp);
      h = rem / qtp; qi = rem - h * qtp; row0 = rg * 4;
    } else {
      const int hq = rg4 * qtp;
      h = item / hq; const int rem = item - h * hq, rg = rem / qtp;
      qi = rem - rg * qtp; row0 = rg * 4;
    }
    tail = (qi >= nQuad);
    q0 = (tail ? (nQuad * 4 + (qi - nQuad) * 3) : (qi * 4)) * BQ;
    return true;
  };
  if (wg == 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    if ((tid & 127) == 0) {
      uint32_t u = 0;
      int q0, row0, h; bool tail;
      for (int k = 0; itemAt(k, q0, row0, h, tail); ++k) {
        const uint32_t stgBytes = PAIR ? STG - 2048 : tail ? STG - BIAS_B : STG;
        auto loadStage = [&](int t) {
          const int s = (int)(u % NST);
          if (u >= NST) barWait(empty + s, ((u / NST) - 1u) & 1u);
          const uint32_t st = su(smem) + (uint32_t)s * STG;
          barExpect(full + s, stgBytes - (VT ? 2048 : 0));
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            if (q < (PAIR ? 2 : 3) || !tail) {
              const int query = q0 + q * BQ;
              tma3(st + q * BIAS_B, &p.mb, full + s, BT ? query : t * BK, BT ? t * BK : query, h);
            }
          }
          if constexpr (PACKED) {
            tma3(st + KV0, &p.mq, full + s, 0, 0, (row0 / 4 * tiles + t) * 4 + h);
            if (PAIR && tail) tma3(st + 2 * BIAS_B, &p.mq, full + s, 0, 0, ((row0 / 4 + 1) * tiles + t) * 4 + h);
          } else {
            tma3(st + 4 * BIAS_B,       &p.mk8, full + s, 2 * Wd + h*D, t * BK,      row0);
            if constexpr (VT) {
#pragma unroll
              for (int r = 0; r < 4; ++r)
                tma3(st + 4 * BIAS_B + K_BLK + r * V_ROW, &p.mq, full + s, 0, t * 128 + h * D, row0 + r);
            } else tma3(st + 4 * BIAS_B+K_BLK, &p.mq,  full + s, 2 * Wd + h*D, t * BK,      row0);
          }
        };
        // A spare query slot lets the next transfer start before the
        // previous item releases its first K/V stage.
        const int slot = k % QSLOTS;
        const uint32_t qDst = su(smem) + O_Q + slot * Q_QUAD;
        if constexpr (!VT) { loadStage(0); ++u; }
        if (k >= QSLOTS) barWait(qEmpty + slot, (uint32_t)((k / QSLOTS - 1) & 1));
        barExpect(qFull + slot, !PAIR && tail ? (uint32_t)(3 * Q_TILE) : (uint32_t)Q_QUAD);
        tma3(qDst,              &p.mq8, qFull + slot, h * D, q0,          row0);
        tma3(qDst + Q_TILE,     &p.mq8, qFull + slot, h * D, q0 + BQ,     row0);
        const int q2 = q0 + (PAIR && tail ? 0 : 2 * BQ);
        const int r2 = row0 + (PAIR && tail ? 4 : 0);
        tma3(qDst + 2 * Q_TILE, &p.mq8, qFull + slot, h * D, q2, r2);
        if (PAIR || !tail) tma3(qDst + 3 * Q_TILE, &p.mq8, qFull + slot, h * D, q2 + BQ, r2);
        if constexpr (VT) { loadStage(0); ++u; }
#pragma unroll 1
        for (int t = 1; t < tiles; ++t, ++u) loadStage(t);
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const int brow = BT ? (lane & 7) + (lane >> 4) * 8 : warp * 16 + (lane & 15);
  const int bkb = BT ? warp * 2 + ((lane >> 3) & 1) : lane >> 4;
  const uint32_t smBase = su(smem);
  const uint32_t bBase0 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(0 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase1 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(2 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase2 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(4 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase3 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(6 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t q0Addr = __shfl_sync(~0u, smBase + O_Q + (uint32_t)wg * 2048u, 0);
  const uint32_t q1Addr = q0Addr + Q_TILE, q2Addr = q0Addr + 2u * Q_TILE, q3Addr = q0Addr + 3u * Q_TILE;
  const uint32_t k0Stage = __shfl_sync(~0u, smBase + (uint32_t)(4 * BIAS_B + wg * 2048u), 0);
  const uint32_t v0Stage = __shfl_sync(~0u, smBase + (uint32_t)(4 * BIAS_B + K_BLK + wg * (VT && PACKED ? 512 : V_ROW)), 0);
  const uint32_t kd0Lo = (uint32_t)desc32(k0Stage);
  const uint32_t startBaseS = __shfl_sync(~0u, (v0Stage >> 4) + ((su(smem + O_ONES) - v0Stage) << 12), 0);
  const uint32_t startStepS = ((uint32_t)STG >> 4) - ((uint32_t)STG << 12);
  uint32_t bad8 = 0;
  uint32_t u = 0;
  int q0, row0, h; bool tail;
  for (int k = 0; itemAt(k, q0, row0, h, tail); ++k) {
    const int slot = k % QSLOTS;
    const uint32_t off = slot * Q_QUAD;
    const uint64_t qd0 = desc32(q0Addr + off), qd1 = desc32(q1Addr + off);
    const uint64_t qd2 = desc32(q2Addr + off), qd3 = desc32(q3Addr + off);
    barWait(qFull + slot, (uint32_t)((k / QSLOTS) & 1));
    if constexpr (VT && PACKED) {
      // Share bias across row pairs as in the 16-bit kernel. The FP8
      // pipeline rotates three K/V stages and two independent Q slots.
      const int wgU = __shfl_sync(~0u, wg, 0);
      const int tqA = wgU < 2 ? 0 : 2, rA0 = (wgU & 1) * 2;
      const bool second = PAIR && tail && wgU >= 2;
      const uint32_t kvOff = second ? 2 * BIAS_B : KV0;
      const int query = second ? wgU - 2 : wgU;
      const uint32_t kdBase0 = (uint32_t)desc32(__shfl_sync(~0u, smBase + kvOff, 0));
      const uint32_t vStart0 = __shfl_sync(~0u, smBase + kvOff + K_BLK, 0);
      constexpr uint32_t KD_RSTEP = 128u, V_RSTEP = 512u;
      if (!PAIR && tail) {
        const uint32_t qA0Addr = __shfl_sync(~0u, smBase + O_Q + off + (uint32_t)tqA * Q_TILE + (uint32_t)rA0 * 2048u, 0);
        const uint32_t qBAddr  = __shfl_sync(~0u, smBase + O_Q + off + Q_TILE + (uint32_t)wgU * 2048u, 0);
        PVAcc4x4 a0{}, a1{}, a2{};
        __half2 peaks0 = __float2half2_rn(-65504.f), peaks1 = peaks0, peaks2 = peaks0;
        uint32_t biasA[16], carry[16];
        int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
        barWait(full + curS, curPh);
        loadBiasMaskXor4x4<64, false, STG, BT>(0, tqA, curS, n, tig, bBase0, biasA);
#define STEP3_8_BS(T_IDX, FIRST, CW, CLAST, HASNXT, NW, NLAST) do { \
          copyBias4x4<CW>(biasA, carry); \
          issueQK8_4x4<CW, STG>(curS, kdBase0 + (uint32_t)rA0 * KD_RSTEP, qA0Addr, carry); \
          issueQK8_4x4<CW, STG>(curS, kdBase0 + (uint32_t)(rA0 + 1) * KD_RSTEP, qA0Addr + 2048u, biasA); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(carry); \
          softmaxPV8<FIRST, CW, PACKED>(carry, a0, peaks0, bad8, vStart0 + (uint32_t)rA0 * V_RSTEP + curS * STG); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(biasA); \
          softmaxPV8<FIRST, CW, PACKED>(biasA, a1, peaks1, bad8, vStart0 + (uint32_t)(rA0 + 1) * V_RSTEP + curS * STG); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(carry); a0.fence(); \
          loadBiasMaskXor4x4<CW, CLAST, STG, BT>(T_IDX, 1, curS, n, tig, bBase0, carry); \
          issueQK8_4x4<CW, STG>(curS, kdBase0 + (uint32_t)wgU * KD_RSTEP, qBAddr, carry); \
          wgWait0(); fenceR(biasA); a1.fence(); fenceR(carry); \
          if constexpr (!(HASNXT)) { if (lane == 0) barArrive(qEmpty + slot); } \
          softmaxPV8<FIRST, CW, PACKED>(carry, a2, peaks2, bad8, vStart0 + (uint32_t)wgU * V_RSTEP + curS * STG); \
          if constexpr (HASNXT) { \
            int nxtS = (curS + 1) % NST; uint32_t nxtPh = curPh ^ (uint32_t)(nxtS == 0); \
            barWait(full + nxtS, nxtPh); \
            loadBiasMaskXor4x4<NW, NLAST, STG, BT>((T_IDX) + 1, tqA, nxtS, n, tig, bBase0, biasA); \
            wgWait0(); fenceR(carry); a2.fence(); \
            if (lane == 0) barArrive(empty + curS); \
            curS = nxtS; curPh = nxtPh; \
          } else { \
            wgWait0(); fenceR(carry); a2.fence(); \
            if (lane == 0) barArrive(empty + curS); \
          } \
        } while (0)
        STEP3_8_BS(0, true, 64, false, true, 64, false); ++u;
#pragma unroll 1
        for (int t = 1; t < tiles - 2; ++t, ++u) {
          STEP3_8_BS(t, false, 64, false, true, 64, false);
        }
        STEP3_8_BS(tiles - 2, false, 64, false, true, LAST, true); ++u;
        STEP3_8_BS(tiles - 1, false, LAST, true, false, LAST, true); ++u;
#undef STEP3_8_BS
        writeOut4x4<GATHER8>(p, row0, rA0,     h, q0 + tqA * BQ, warp, g, tig, a0);
        writeOut4x4<GATHER8>(p, row0, rA0 + 1, h, q0 + tqA * BQ, warp, g, tig, a1);
        writeOut4x4<GATHER8>(p, row0, wgU,     h, q0 + BQ,       warp, g, tig, a2);
      } else {
        // WARP q209 suggested retaining a prefix. Keep it across the
        // first pair of PV products, then reload the other fragments.
        // Leave masking on the original final-tile path.
        const uint32_t qWgAddr = __shfl_sync(~0u, smBase + O_Q + off + (uint32_t)wgU * Q_TILE, 0);
        PVAcc4x4 a0{}, a1{}, a2{}, a3{};
        __half2 peaks0 = __float2half2_rn(-65504.f), peaks1 = peaks0, peaks2 = peaks0, peaks3 = peaks0;
        uint32_t bias[16], carry[16];
        int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
        barWait(full + curS, curPh);
        loadBiasMaskXor4x4<64, false, STG, BT>(0, query, curS, n, tig, bBase0, bias);
#define STEP4_8_QWG(T_IDX, FIRST, CW, CLAST, HASNXT, NW, NLAST) do { \
          constexpr int held = CLAST ? 0 : HOLD; \
          uint32_t keep[held ? held : 1]; \
          _Pragma("unroll") \
          for (int i = 0; i < held; ++i) asm volatile("mov.b32 %0, %1;" : "=r"(keep[i]) : "r"(bias[i])); \
          copyBias4x4<CW>(bias, carry); \
          issueQK8_4x4<CW, STG>(curS, kdBase0, qWgAddr, carry); \
          issueQK8_4x4<CW, STG>(curS, kdBase0 + 1u * KD_RSTEP, qWgAddr + 2048u, bias); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); fenceR(carry); \
          softmaxPV8<FIRST, CW, PACKED>(carry, a0, peaks0, bad8, vStart0 + curS * STG); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); fenceR(bias); \
          softmaxPV8<FIRST, CW, PACKED>(bias, a1, peaks1, bad8, vStart0 + 1u * V_RSTEP + curS * STG); \
          wgWait0(); fenceR(carry); fenceR(bias); a0.fence(); a1.fence(); \
          if constexpr (held) restoreBias4x4<held, STG, BT>(keep, query, curS, bBase0, bias); \
          else loadBiasMaskXor4x4<CW, CLAST, STG, BT>(T_IDX, query, curS, n, tig, bBase0, bias); \
          copyBias4x4<CW>(bias, carry); \
          issueQK8_4x4<CW, STG>(curS, kdBase0 + 2u * KD_RSTEP, qWgAddr + 4096u, carry); \
          issueQK8_4x4<CW, STG>(curS, kdBase0 + 3u * KD_RSTEP, qWgAddr + 6144u, bias); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); fenceR(carry); \
          softmaxPV8<FIRST, CW, PACKED>(carry, a2, peaks2, bad8, vStart0 + 2u * V_RSTEP + curS * STG); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); fenceR(bias); \
          if constexpr (!(HASNXT)) { if (lane == 0) barArrive(qEmpty + slot); } \
          softmaxPV8<FIRST, CW, PACKED>(bias, a3, peaks3, bad8, vStart0 + 3u * V_RSTEP + curS * STG); \
          wgWait0(); fenceR(carry); fenceR(bias); a2.fence(); a3.fence(); \
          if (lane == 0) barArrive(empty + curS); \
          if constexpr (HASNXT) { curS = (curS + 1) % NST; curPh ^= (curS == 0); barWait(full + curS, curPh); \
            loadBiasMaskXor4x4<NW, NLAST, STG, BT>((T_IDX) + 1, query, curS, n, tig, bBase0, bias); } \
        } while (0)
        STEP4_8_QWG(0, true, 64, false, true, 64, false); ++u;
#pragma unroll 1
        for (int t = 1; t < tiles - 2; ++t, ++u) {
          STEP4_8_QWG(t, false, 64, false, true, 64, false);
        }
        STEP4_8_QWG(tiles - 2, false, 64, false, true, LAST, true); ++u;
        STEP4_8_QWG(tiles - 1, false, LAST, true, false, LAST, true); ++u;
#undef STEP4_8_QWG
        const int qOff = q0 + query * BQ;
        writeOut4x4<GATHER8>(p, row0 + (second ? 4 : 0), 0, h, qOff, warp, g, tig, a0);
        writeOut4x4<GATHER8>(p, row0 + (second ? 4 : 0), 1, h, qOff, warp, g, tig, a1);
        writeOut4x4<GATHER8>(p, row0 + (second ? 4 : 0), 2, h, qOff, warp, g, tig, a2);
        writeOut4x4<GATHER8>(p, row0 + (second ? 4 : 0), 3, h, qOff, warp, g, tig, a3);
      }
      continue;
    }
    if (tail) {
      PVAcc4x4 a0{}, a1{}, a2{};
      __half2 peaks0 = __float2half2_rn(-65504.f);
      __half2 peaks1 = __float2half2_rn(-65504.f);
      __half2 peaks2 = __float2half2_rn(-65504.f);
      uint32_t carry[16], next[16];
      int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
      loadQK8_4x4<64, false, STG, BT>(0, 0, curS, curPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd0, carry);
      wgWait0(); fenceR(carry);
#define STEP3_8(T_IDX, FIRST, CW, CLAST, HASNXT, NW, NLAST) do { \
        if constexpr (VT) softmaxPV8<FIRST, CW, PACKED>(carry, a0, peaks0, bad8, v0Stage + curS * STG); \
        else softmaxPV_4x4<CW, FIRST, LINEAR>(curS, startBaseS, startStepS, carry, a0, peaks0); \
        loadQK8_4x4<CW, CLAST, STG, BT>(1, T_IDX, curS, curPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd1, next); \
        wgWait0(); fenceR(carry); fenceR(next); a0.fence(); \
        if constexpr (VT) softmaxPV8<FIRST, CW, PACKED>(next, a1, peaks1, bad8, v0Stage + curS * STG); \
        else softmaxPV_4x4<CW, FIRST, LINEAR>(curS, startBaseS, startStepS, next, a1, peaks1); \
        loadQK8_4x4<CW, CLAST, STG, BT>(2, T_IDX, curS, curPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd2, carry); \
        wgWait0(); fenceR(next); fenceR(carry); a1.fence(); \
        if constexpr (!(HASNXT)) { if (lane == 0) barArrive(qEmpty + slot); } \
        if constexpr (VT) softmaxPV8<FIRST, CW, PACKED>(carry, a2, peaks2, bad8, v0Stage + curS * STG); \
        else softmaxPV_4x4<CW, FIRST, LINEAR>(curS, startBaseS, startStepS, carry, a2, peaks2); \
        if constexpr (HASNXT) { \
          int nxtS = curS + 1; uint32_t nxtPh = curPh; if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; } \
          loadQK8_4x4<NW, NLAST, STG, BT>(0, (T_IDX) + 1, nxtS, nxtPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd0, next); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(carry); a2.fence(); \
          if (lane == 0) barArrive(empty + curS); \
          wgWait0(); fenceR(next); \
          for (int i = 0; i < 16; ++i) { carry[i] = next[i]; } \
          curS = nxtS; curPh = nxtPh; \
        } else { \
          wgWait0(); fenceR(carry); a2.fence(); \
          if (lane == 0) barArrive(empty + curS); \
        } \
      } while (0)
      STEP3_8(0, true, 64, false, true, 64, false); ++u;
#pragma unroll 1
      for (int t = 1; t < tiles - 2; ++t, ++u) {
        STEP3_8(t, false, 64, false, true, 64, false);
      }
      STEP3_8(tiles - 2, false, 64, false, true, LAST, true); ++u;
      STEP3_8(tiles - 1, false, LAST, true, false, LAST, true); ++u;
#undef STEP3_8
      writeOut4x4<GATHER8>(p, row0, wg, h, q0, warp, g, tig, a0);
      writeOut4x4<GATHER8>(p, row0, wg, h, q0 + BQ, warp, g, tig, a1);
      writeOut4x4<GATHER8>(p, row0, wg, h, q0 + 2 * BQ, warp, g, tig, a2);
    } else {
      PVAcc4x4 a0{}, a1{}, a2{}, a3{};
      __half2 peaks0 = __float2half2_rn(-65504.f);
      __half2 peaks1 = __float2half2_rn(-65504.f);
      __half2 peaks2 = __float2half2_rn(-65504.f);
      __half2 peaks3 = __float2half2_rn(-65504.f);
      uint32_t carry[16], next[16];
      int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
      loadQK8_4x4<64, false, STG, BT>(0, 0, curS, curPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd0, carry);
      wgWait0(); fenceR(carry);
#define STEP4_8(T_IDX, FIRST, CW, CLAST, HASNXT, NW, NLAST) do { \
        if constexpr (VT) softmaxPV8<FIRST, CW, PACKED>(carry, a0, peaks0, bad8, v0Stage + curS * STG); \
        else softmaxPV_4x4<CW, FIRST, LINEAR>(curS, startBaseS, startStepS, carry, a0, peaks0); \
        loadQK8_4x4<CW, CLAST, STG, BT>(1, T_IDX, curS, curPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd1, next); \
        wgWait0(); fenceR(carry); fenceR(next); a0.fence(); \
        if constexpr (VT) softmaxPV8<FIRST, CW, PACKED>(next, a1, peaks1, bad8, v0Stage + curS * STG); \
        else softmaxPV_4x4<CW, FIRST, LINEAR>(curS, startBaseS, startStepS, next, a1, peaks1); \
        loadQK8_4x4<CW, CLAST, STG, BT>(2, T_IDX, curS, curPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd2, carry); \
        wgWait0(); fenceR(next); fenceR(carry); a1.fence(); \
        if constexpr (VT) softmaxPV8<FIRST, CW, PACKED>(carry, a2, peaks2, bad8, v0Stage + curS * STG); \
        else softmaxPV_4x4<CW, FIRST, LINEAR>(curS, startBaseS, startStepS, carry, a2, peaks2); \
        loadQK8_4x4<CW, CLAST, STG, BT>(3, T_IDX, curS, curPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd3, next); \
        wgWait0(); fenceR(carry); fenceR(next); a2.fence(); \
        if constexpr (!(HASNXT)) { if (lane == 0) barArrive(qEmpty + slot); } \
        if constexpr (VT) softmaxPV8<FIRST, CW, PACKED>(next, a3, peaks3, bad8, v0Stage + curS * STG); \
        else softmaxPV_4x4<CW, FIRST, LINEAR>(curS, startBaseS, startStepS, next, a3, peaks3); \
        if constexpr (HASNXT) { \
          int nxtS = curS + 1; uint32_t nxtPh = curPh; if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; } \
          loadQK8_4x4<NW, NLAST, STG, BT>(0, (T_IDX) + 1, nxtS, nxtPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd0, carry); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(next); a3.fence(); \
          if (lane == 0) barArrive(empty + curS); \
          wgWait0(); fenceR(carry); \
          curS = nxtS; curPh = nxtPh; \
        } else { \
          wgWait0(); fenceR(next); a3.fence(); \
          if (lane == 0) barArrive(empty + curS); \
        } \
      } while (0)
      STEP4_8(0, true, 64, false, true, 64, false); ++u;
#pragma unroll 1
      for (int t = 1; t < tiles - 2; ++t, ++u) {
        STEP4_8(t, false, 64, false, true, 64, false);
      }
      STEP4_8(tiles - 2, false, 64, false, true, LAST, true); ++u;
      STEP4_8(tiles - 1, false, LAST, true, false, LAST, true); ++u;
#undef STEP4_8
      writeOut4x4<GATHER8>(p, row0, wg, h, q0, warp, g, tig, a0);
      writeOut4x4<GATHER8>(p, row0, wg, h, q0 + BQ, warp, g, tig, a1);
      writeOut4x4<GATHER8>(p, row0, wg, h, q0 + 2 * BQ, warp, g, tig, a2);
      writeOut4x4<GATHER8>(p, row0, wg, h, q0 + 3 * BQ, warp, g, tig, a3);
    }
  }
  if constexpr (VT) if (bad8 && p.pvBad) atomicExch(p.pvBad, 1u);
#endif
}

template <int LAST, bool E8, bool ROW, bool LINEAR, bool SPLIT = false, bool VT = false, bool PACKED = false, bool BT = false, int HOLD = 0>
inline void launchScaledLayout(const Params& p, int sms) {
  if constexpr (E8 && VT && PACKED && ROW && LINEAR && !SPLIT) {
    const int tiles = (p.n + BQ - 1) / BQ;
    if (sms == 114 && p.heads == 4 && p.rows == p.n && p.n % 8 == 0 &&
        tiles % 4 == 2 && tiles >= 14 && tiles <= 22 && (BT || GATE_OUT.gathered8) &&
        !getenv("AF3_DISABLE_PAIRED_KV")) {
      Params paired = p;
      paired.items = (p.n / 2) * (2 * (tiles / 4) + 1);
      constexpr int pairBytes = 221264 + 3 * 2048;
      auto kernel = streamRows8_4x4K<LAST, ROW, LINEAR, SPLIT, VT, PACKED, BT, HOLD, !BT, true>;
      static LF_TLS bool readyPair = false;
      if (!readyPair) {
        CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, pairBytes));
        readyPair = true;
      }
      kernel<<<sms, 640, pairBytes, STREAM>>>(paired);
      return;
    }
  }
  constexpr int bytes = VT ? 221264 : E8 ? 206912 : 198704;
  if constexpr (E8 && VT && LINEAR && PACKED && !BT) {
    if (GATE_OUT.gathered8) {
      auto packed = streamRows8_4x4K<LAST, ROW, LINEAR, SPLIT, VT, PACKED, BT, HOLD, true>;
      static LF_TLS bool ready8 = false;
      if (!ready8) {
        CK(cudaFuncSetAttribute(packed, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
        ready8 = true;
      }
      packed<<<sms, 640, bytes, STREAM>>>(p);
      return;
    }
  }
  auto fn = E8 ? streamRows8_4x4K<LAST, ROW, LINEAR, SPLIT, VT, PACKED, BT, HOLD> : streamRows16_4x4K<LAST, ROW, LINEAR, SPLIT, PACKED && !E8>;
  static LF_TLS bool ready = false;
  if (!ready) {
    CK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    ready = true;
  }
  fn<<<sms, 640, bytes, STREAM>>>(p);
}

template <int LAST, bool E8, bool ROW, bool LINEAR, bool SPLIT, bool VT, bool PACKED>
inline void launchScaledQuad(const Params& p, int sms) {
  if constexpr (E8 && PACKED) {
    // The paired reload paid off on the larger grids. Only groups
    // of four queries reuse fragments across both row pairs.
    if constexpr (VT && ROW && LINEAR) {
      if (p.n > 14 * BQ && !getenv("AF3_DISABLE_BIAS_HOLD")) {
        constexpr int hold = SPLIT || LAST == 64 ? 8 : 4;
        if (GATE_OUT.biasT) return launchScaledLayout<LAST, E8, ROW, LINEAR, SPLIT, VT, PACKED, true, hold>(p, sms);
        return launchScaledLayout<LAST, E8, ROW, LINEAR, SPLIT, VT, PACKED, false, hold>(p, sms);
      }
    }
    if (GATE_OUT.biasT) return launchScaledLayout<LAST, E8, ROW, LINEAR, SPLIT, VT, PACKED, true>(p, sms);
  }
  launchScaledLayout<LAST, E8, ROW, LINEAR, SPLIT, VT, PACKED>(p, sms);
}

template <bool E8, bool ROW, bool LINEAR, bool SPLIT = false, bool VT = false, bool PACKED = false>
inline void quadGrid(const Params& p, int sms) {
  const int last = (p.n - 1) % BK + 1;
  if (last <= 16) launchScaledQuad<16, E8, ROW, LINEAR, SPLIT, VT, PACKED>(p, sms);
  else if (last <= 32) launchScaledQuad<32, E8, ROW, LINEAR, SPLIT, VT, PACKED>(p, sms);
  else if (last <= 48) launchScaledQuad<48, E8, ROW, LINEAR, SPLIT, VT, PACKED>(p, sms);
  else launchScaledQuad<64, E8, ROW, LINEAR, SPLIT, VT, PACKED>(p, sms);
}

// The packed exponential lifts probabilities by 16. Both V and the
// denominator tile must use the reciprocal scale in that specialization.
template <bool E8, bool ROW, bool VT = false, bool PACKED = false>
inline void scaledGrid(const Params& p, int sms, bool scaledV) {
  if constexpr (ROW) {
    const int tiles = (p.n + BQ - 1) / BQ, r = p.items % 114;
    if (sms == 114 && p.heads == 4 && p.rows == p.n &&
        tiles % 4 == 0 && tiles >= 12 && tiles <= 20 && r > 0 && r <= 57) {
      if (scaledV) quadGrid<E8, ROW, true, true, VT, PACKED>(p, sms);
      else quadGrid<E8, ROW, false, true, false, PACKED && !VT>(p, sms);
      return;
    }
  }
  if (scaledV) quadGrid<E8, ROW, true, false, VT, PACKED>(p, sms);
  else quadGrid<E8, ROW, false, false, false, PACKED && !VT>(p, sms);
}
