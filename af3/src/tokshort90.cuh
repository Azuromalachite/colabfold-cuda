// Adapted from NEON 5fb4edd1. Included in tk90 for AF3 on Hopper.
// Both layouts require resident pair bias.
inline LF_TLS bool residentBias = false;
struct ShortParams : Params {
  CUtensorMap mq48T;         // 48 live channels in a 128-byte row, 16 keys
  CUtensorMap mbT;           // bias f16 box {16, 64, 1}, 32B swizzle (2,048 B)
};
template <bool Grouped> struct ShortLayout {
  static constexpr int R = Grouped ? 3 : 4, THREADS = R * 128;
  static constexpr int PAD = BK * 128, PAD_T = 16 * 128, KV_T = 16 * D * 2, BIAS_T = BQ * 16 * 2;
  static constexpr int B = Grouped ? 2 : 4, KV = Grouped ? 2 : 1;
  static constexpr int STAGE = B * BIAS_B + 2 * KV * PAD;
  static constexpr int TAIL_STAGE = B * BIAS_T + 2 * KV * PAD_T;
  static constexpr int OFF_T3 = 3 * STAGE;
  static constexpr int QGS = OFF_T3 + TAIL_STAGE;
  static constexpr int GGS = QGS + R * KV_B;
  static constexpr int BARS = GGS + R * KV_B;
  static constexpr int BYTES = BARS + 64;  // four K/V barriers plus Q and gate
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

// WARP proposed covering the 5 samples x 4 query tiles per head with
// six L-shaped triples and one pair. A triple shares a sample (K/V)
// between groups 0 and 2, and a query (bias) between groups 0 and 1.
// Grid X varies within a head, so all seven CTAs can reuse its bias.
// The original 80-block path shares one sample across four queries.
template <bool E8, bool Packed, bool Grouped>
__global__ void __launch_bounds__(Grouped ? 384 : 512, 1) tok90R4OneWaveK(const __grid_constant__ ShortParams p) {
#if LF_FL90
  using L = ShortLayout<Grouped>;
  constexpr int R = L::R, Wd = 16 * D;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* qFull = full + 4;
  uint64_t* gFull = qFull + 1;
  const int tid = threadIdx.x, wg = tid >> 7, warp = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int n = p.n, h = Grouped ? blockIdx.y : blockIdx.x;
  const int b = Grouped ? blockIdx.x : blockIdx.y;
  // Each anchor (sample,query) adds one neighbor on each axis.
  // The final block handles the two remaining queries for sample 4.
  const int first = b < 2 ? 0 : b < 4 ? 2 : b == 6 ? 4 : 3;
  // Query anchors 0, 2, 1, 3, 0, 3, 1 from low to high nibble. A local
  // array costs 32 bytes of stack per thread with nvcc 12.8.
  const int q = (0x01303120u >> (4 * b)) & 3;
  const int ds = (b == 2 || b == 3) ? -1 : 1;
  const int dq = (b == 2 || b == 3 || b == 5) ? -1 : 1;
  const int count = Grouped && b == 6 ? 2 : R;
  const int nkv = Grouped && b != 6 ? 2 : 1;
  const int kvIndex = Grouped && wg == 1 && b != 6;
  const int biasIndex = Grouped && b != 6 ? (wg == 2) : wg;
  const int row = Grouped ? first + kvIndex * ds : b;
  const int q0 = Grouped ? (q + biasIndex * dq) * BQ : wg * BQ;

  float2 qbb[6];
#pragma unroll
  for (int i = 0; i < 6; ++i)
    qbb[i] = p.qBias ? __ldg(reinterpret_cast<const float2*>(p.qBias + h * D + tig * 2) + i * 4) : make_float2(0.f, 0.f);

  auto issueKV = [&](int t) {
    const bool tail = t == 3;
    const int kb = tail ? L::PAD_T : L::PAD;
    const uint32_t dst = su(smem) + t * L::STAGE + L::B * (tail ? L::BIAS_T : BIAS_B) + 2 * kvIndex * kb;
    const auto* map = tail ? &p.mq48T : &p.mq;
    tma3(dst,      map, full + t,     Wd + h * D, t * BK, row);
    tma3(dst + kb, map, full + t, 2 * Wd + h * D, t * BK, row);
  };

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0]; prefetch.tensormap [%1]; prefetch.tensormap [%2];"
                 "prefetch.tensormap [%3]; prefetch.tensormap [%4];"
                 :: "l"(&p.mb), "l"(&p.mg), "l"(&p.mq), "l"(&p.mbT), "l"(&p.mq48T));
#pragma unroll
    for (int t = 0; t < 4; ++t) barInit(full + t, 1);
    barInit(qFull, 1); barInit(gFull, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    // Only the bias can be loaded before the projection finishes.
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int bb = t == 3 ? L::BIAS_T : BIAS_B;
      barExpect(full + t, L::B * bb + 2 * nkv * (t == 3 ? L::KV_T : KV_B));
#pragma unroll
      for (int r = 0; r < L::B; ++r)
        tma3(su(smem) + t * L::STAGE + r * bb, t == 3 ? &p.mbT : &p.mb,
             full + t, t * BK, (Grouped ? q + r * dq : r) * BQ, h);
    }
    if constexpr (Grouped) {
      barExpect(qFull, count * KV_B);
      barExpect(gFull, count * KV_B);
    }
  }
  __syncthreads();
  diffpdl::depend();
  if constexpr (Grouped) {
    if (wg >= count) return;
    if ((tid & 127) == 0) {
      tma3(su(smem) + L::QGS + wg * KV_B, &p.mg, qFull, h * D, q0, row);
      if (wg < nkv) {
#pragma unroll
        for (int t = 0; t < 4; ++t) issueKV(t);
      }
      tma3(su(smem) + L::GGS + wg * KV_B, &p.mg, gFull, 3 * Wd + h * D, q0, row);
    }
  } else if (tid == 0) {
    barExpect(qFull, R * KV_B);
#pragma unroll
    for (int r = 0; r < R; ++r)
      tma3(su(smem) + L::QGS + r * KV_B, &p.mg, qFull, h * D, r * BQ, row);
#pragma unroll
    for (int t = 0; t < 4; ++t) issueKV(t);
    barExpect(gFull, R * KV_B);
#pragma unroll
    for (int r = 0; r < R; ++r)
      tma3(su(smem) + L::GGS + r * KV_B, &p.mg, gFull, 3 * Wd + h * D, r * BQ, row);
  }

  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  barWait(qFull, 0);
  const uint32_t qSu = su(smem) + (uint32_t)(L::QGS + wg * KV_B);
  uint32_t qa[3][4];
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

  float o0[16], o1[8];
#pragma unroll
  for (int i = 0; i < 16; ++i) o0[i] = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) o1[i] = 0.f;
  float l0 = 0.f, l1 = 0.f;
  __half2 hn0 = __float2half2_rn(-INFINITY), hn1 = hn0;
  uint32_t threshold = 0u;

  auto loadAndQK = [&](auto& S, uint32_t st, int t) {
    constexpr int keys = sizeof(S) / sizeof(uint32_t) * 4;
    constexpr bool compactT = (keys == 16);
    const uint32_t bS = st + biasIndex * (compactT ? L::BIAS_T : BIAS_B);
    const uint32_t kS = st + L::B * (compactT ? L::BIAS_T : BIAS_B) + 2 * kvIndex * (compactT ? L::PAD_T : L::PAD);
    if constexpr (compactT) {
      uint32_t r4[4];
      ldsm4x(r4, bS + brow * 32 + (((bkb ^ ((brow >> 2) & 1))) << 4));
      S[0] = r4[0]; S[1] = r4[1]; S[2] = r4[2]; S[3] = r4[3];
    } else {
#pragma unroll
      for (int nb = 0; nb < keys / 8; nb += 2) {
        uint32_t r4[4];
        ldsm4x(r4, bS + brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4));
        S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
      }
    }
    if constexpr (keys < BK) {
#pragma unroll
      for (int nb = 0; nb < keys / 8; ++nb) {
        const int jg = t * BK + nb * 8 + tig * 2;
        if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
        if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
      }
    }
    fenceR(S); wgFence();
    const uint64_t dk128 = desc128Tok(kS);
    if constexpr (keys == 16) {
      mmaSTail(S, qa[0], dk128); mmaSTail(S, qa[1], dk128 + 2ull); mmaSTail(S, qa[2], dk128 + 4ull);
    } else {
      mmaS(S, qa[0], dk128); mmaS(S, qa[1], dk128 + 2ull); mmaS(S, qa[2], dk128 + 4ull);
    }
    wgCommit();
  };
  auto softmaxAndScale = [&](auto& S, int t) {
    constexpr int keys = sizeof(S) / sizeof(uint32_t) * 4;
    fenceR(S);
    __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
    for (int nb = 1; nb < keys / 8; ++nb) { x0 = __hmax2(x0, asH2(S[2 * nb])); x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
    __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
    const uint32_t over = __hgt2_mask(both, asH2(threshold));
    if (t == 0 || __any_sync(~0u, over)) {
      both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
      both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
      const float t0 = __low2float(both), t1 = __high2float(both);
      float mx0 = __low2float(hn0), mx1 = __low2float(hn1);
      if (t == 0) { mx0 = __half2float(__float2half(t0)); mx1 = __half2float(__float2half(t1)); }
      else {
        const float n0 = __half2float(__float2half(fmaxf(mx0, t0)));
        const float n1 = __half2float(__float2half(fmaxf(mx1, t1)));
        const float c0 = exp2f(mx0 - n0), c1 = exp2f(mx1 - n1);
        mx0 = n0; mx1 = n1;
#pragma unroll
        for (int et = 0; et < 4; ++et) { o0[4 * et] *= c0; o0[4 * et + 1] *= c0; o0[4 * et + 2] *= c1; o0[4 * et + 3] *= c1; }
#pragma unroll
        for (int et = 0; et < 2; ++et) { o1[4 * et] *= c0; o1[4 * et + 1] *= c0; o1[4 * et + 2] *= c1; o1[4 * et + 3] *= c1; }
        l0 *= c0; l1 *= c1;
      }
      threshold = asU32(__halves2half2(__float2half_rd(mx0 + 8.f), __float2half_rd(mx1 + 8.f)));
      hn0 = __float2half2_rn(mx0); hn1 = __float2half2_rn(mx1);
    }
  };
  auto issuePVAndSumL = [&](auto& S, uint32_t st) {
    constexpr int keys = sizeof(S) / sizeof(uint32_t) * 4;
    constexpr bool compactT = (keys == 16);
    const uint32_t vS = st + L::B * (compactT ? L::BIAS_T : BIAS_B) + 2 * kvIndex * (compactT ? L::PAD_T : L::PAD) + (compactT ? L::PAD_T : L::PAD);
    float p0, p1;
    __half2 a[keys / 16], b[keys / 16];
    const uint64_t dv = desc128Tok(vS);
    fenceF(o0); fenceF(o1);
#pragma unroll
    for (int kk = 0; kk < keys / 16; ++kk) {
      auto z = S + kk * 4;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t d = asU32(__hsub2(asH2(z[j]), j & 1 ? hn1 : hn0));
        z[j] = Packed ? expTokenPacked(d) : ex2h2(d);
      }
      a[kk] = __hadd2(asH2(z[0]), asH2(z[2]));
      b[kk] = __hadd2(asH2(z[1]), asH2(z[3]));
      asm volatile("" : "+r"(z[0]), "+r"(z[1]), "+r"(z[2]), "+r"(z[3]) :: "memory");
      wgFence();
      mmaO48_F(o0, o1, z, dv + kk * 128ull);
    }
    wgCommit();
    if constexpr (keys == 16) {
      const float2 fa = __half22float2(a[0]), fb = __half22float2(b[0]);
      p0 = fa.x + fa.y; p1 = fb.x + fb.y;
    } else {
      float2 fa0 = __half22float2(__hadd2(a[0], a[1])), fa1 = __half22float2(__hadd2(a[2], a[3]));
      float2 fb0 = __half22float2(__hadd2(b[0], b[1])), fb1 = __half22float2(__hadd2(b[2], b[3]));
      p0 = (fa0.x + fa0.y) + (fa1.x + fa1.y); p1 = (fb0.x + fb0.y) + (fb1.x + fb1.y);
    }
    l0 += p0; l1 += p1;
  };

  const uint32_t st0 = su(smem);
  const uint32_t st1 = st0 + (uint32_t)L::STAGE;
  const uint32_t st2 = st0 + (uint32_t)(2 * L::STAGE);
  const uint32_t st3 = st0 + (uint32_t)L::OFF_T3;

  // Tile 0 QK -> overlapped PV0 + QK1 -> overlapped PV1 + QK2 -> overlapped PV2 + QK3 -> PV3 + Gate load!
  uint32_t S0[16], S1[16];
  barWait(full + 0, 0);
  loadAndQK(S0, st0, 0);
  wgWait0();
  softmaxAndScale(S0, 0);

  issuePVAndSumL(S0, st0);
  barWait(full + 1, 0);
  loadAndQK(S1, st1, 1);
  wgWait0();
  fenceF(o0); fenceF(o1);
  softmaxAndScale(S1, 1);

  issuePVAndSumL(S1, st1);
  barWait(full + 2, 0);
  loadAndQK(S0, st2, 2);
  wgWait0();
  fenceF(o0); fenceF(o1);
  softmaxAndScale(S0, 2);

  issuePVAndSumL(S0, st2);
  barWait(full + 3, 0);
  uint32_t S3[4];
  loadAndQK(S3, st3, 3);
  wgWait0();
  fenceF(o0); fenceF(o1);
  softmaxAndScale(S3, 3);

  issuePVAndSumL(S3, st3);
  l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
  l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
  const float inv0 = (E8 ? p.e8 : 1.f) / l0, inv1 = (E8 ? p.e8 : 1.f) / l1;
  barWait(gFull, 0);
  const uint32_t gSu = su(smem) + (uint32_t)(L::GGS + wg * KV_B);
  uint32_t ga[6], gb[6];
#pragma unroll
  for (int ks = 0; ks < 3; ++ks) {
    uint32_t r4[4];
    ldsm4x(r4, gSu + (uint32_t)(brow * 96 + 32 * ks + 16 * bkb));
    ga[2 * ks] = r4[0]; gb[2 * ks] = r4[1]; ga[2 * ks + 1] = r4[2]; gb[2 * ks + 1] = r4[3];
  }
  wgWait0();
  fenceF(o0); fenceF(o1);
  __syncwarp();
  half* Ys = reinterpret_cast<half*>(smem + L::GGS + wg * KV_B) + (size_t)warp * 16 * D;
#pragma unroll
  for (int et = 0; et < 6; ++et) {
    const int e = et * 8 + tig * 2;
    const float2 a = __half22float2(asH2(ga[et])), b = __half22float2(asH2(gb[et]));
    const float* op = et < 4 ? (o0 + 4 * et) : (o1 + 4 * (et - 4));
    auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
    if constexpr (E8) {
      *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = pack_e4m3x2(op[0] * inv0 * sg(a.x), op[1] * inv0 * sg(a.y));
      *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = pack_e4m3x2(op[2] * inv1 * sg(b.x), op[3] * inv1 * sg(b.y));
    } else {
      const int ex = e ^ ((g & 4) << 1);
      *reinterpret_cast<half2*>(Ys + g * D + ex) = __floats2half2_rn(op[0] * inv0 * sg(a.x), op[1] * inv0 * sg(a.y));
      *reinterpret_cast<half2*>(Ys + (g + 8) * D + ex) = __floats2half2_rn(op[2] * inv1 * sg(b.x), op[3] * inv1 * sg(b.y));
    }
  }
  __syncwarp();
  if constexpr (E8) {
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int uu = kk * 32 + lane, r = uu / 3, c = (uu % 3) * 16, i = q0 + warp * 16 + r;
      if (uu < 48 && i < n)
        *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
            *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(Ys) + r * D + c);
    }
  } else {
#pragma unroll
    for (int kk = 0; kk < 3; ++kk) {
      const int uu = kk * 32 + lane, r = uu / 6, c = (uu % 6) * 8, i = q0 + warp * 16 + r;
      if (i < n)
        *reinterpret_cast<uint4*>(p.out + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
            *reinterpret_cast<const uint4*>(Ys + r * D + (c ^ ((r & 4) << 1)));
    }
  }
#endif
}

inline void runR4OneWave(const half* qkvg, const half* bias, int stride, half* out, int n, int heads, size_t rows, float scale, const float* qBias) {
  static_assert(ShortLayout<true>::BYTES == 196672 && ShortLayout<false>::BYTES == 208960);
  const size_t W = (size_t)heads * D;
  if (stride % 8) { fprintf(stderr, "tok90: bias stride %d not a multiple of 8\n", stride); lfExit(1); }
  ShortParams pt{};
  const uint64_t pitch = 4 * W;
  const std::array<uint64_t, 3> dims = { pitch, (uint64_t)n, rows };
  const std::array<uint64_t, 2> strides = { pitch * 2, n * pitch * 2 };
  pt.mq    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 48, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  pt.mg    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { (uint32_t)D, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  pt.mb    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                        { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  pt.mq48T = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 48, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  pt.mbT   = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                        { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 16, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
  pt.out = out; pt.qBias = qBias; pt.outRowStride = (size_t)n * W; pt.outPosStride = W;
  pt.n = n; pt.heads = heads; pt.rows = (int)rows; pt.scale = scale; pt.e8 = TOK90_E8; TOK90_RAN = true;
  auto go = [&](auto e8Tag, auto apTag, auto layout) {
    constexpr bool grouped = decltype(layout)::value;
    using L = ShortLayout<grouped>;
    const dim3 grid = grouped ? dim3(7, heads) : dim3(heads, rows);
    constexpr bool E8 = decltype(e8Tag)::value, AP = decltype(apTag)::value;
    auto k = tok90R4OneWaveK<E8, AP, grouped>;
    static LF_TLS bool ready = false;
    if (!ready) {
      CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L::BYTES));
      ready = true;
    }
    diffpdl::launch(diffpdl::Attention, k, grid, dim3(L::THREADS), (size_t)L::BYTES, pt);
  };
  static const bool grouped = !getenv("AF3_DISABLE_TOK112");
  auto select = [&](auto e8Tag, auto apTag) {
    if (grouped) go(e8Tag, apTag, std::true_type{});
    else go(e8Tag, apTag, std::false_type{});
  };
  if (pt.e8 > 0.f && linearPV) select(std::true_type{}, std::true_type{});
  else if (linearPV) select(std::false_type{}, std::true_type{});
  else if (pt.e8 > 0.f) select(std::true_type{}, std::false_type{});
  else select(std::false_type{}, std::false_type{});
}
