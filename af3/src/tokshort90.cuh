// Adapted from NEON 5fb4edd1. Included in tk90 for AF3 on Hopper.
// One CTA per sample and head. Only launch with resident pair bias.
inline LF_TLS bool residentBias = false;
struct ShortParams : Params {
  CUtensorMap mq32T;         // qkvg f16 box {32, 16, 1}, 64B swizzle (1,024 B)
  CUtensorMap mqT;           // qkvg f16 box {16, 16, 1}, 32B swizzle (512 B)
  CUtensorMap mbT;           // bias f16 box {16, 64, 1}, 32B swizzle (2,048 B)
};
struct LayR4W {
  static constexpr int R = 4, THREADS = R * 128;
  static constexpr int PL32_T = 16 * 32 * 2, KV_T = 16 * D * 2, BIAS_T = BQ * 16 * 2;
  static constexpr int STAGE = R * BIAS_B + 2 * KV_B;           // 45,056 B per full 64-key tile
  static constexpr int TAIL_STAGE = R * BIAS_T + 2 * KV_T;      // 11,264 B for compact 16-key tile 3
  static constexpr int OFF_T3 = 3 * STAGE;                      // 135,168 B
  static constexpr int QGS = OFF_T3 + TAIL_STAGE;               // 146,432 B: Q (4 * 6144 = 24,576 B)
  static constexpr int GGS = QGS + R * KV_B;                    // 171,008 B: G (4 * 6144 = 24,576 B, disjoint from Q!)
  static constexpr int BARS = GGS + R * KV_B;                   // 195,584 B: 4 full + qFull + gFull = 6 bars
  static constexpr int BYTES = BARS + 64;                       // 195,648 B (191.1 KiB <= 196 KiB carveout)
};

// Four warpgroups share three full key tiles and one 16-key tail.
// At five samples and 16 heads the 80 CTAs fit in one wave on 114 SMs.
// Load resident bias before waiting for the QKVG projection.
template <bool E8, bool Packed>
__global__ void __launch_bounds__(512, 1) tok90R4OneWaveK(const __grid_constant__ ShortParams p) {
#if LF_FL90
  using L = LayR4W;
  constexpr int R = L::R, Wd = 16 * D;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* qFull = full + 4;
  uint64_t* gFull = qFull + 1;
  const int tid = threadIdx.x, wg = tid >> 7, warp = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int n = p.n, h = (int)blockIdx.x, row = (int)blockIdx.y;
  const int q0 = wg * BQ;

  float2 qbb[6];
#pragma unroll
  for (int i = 0; i < 6; ++i)
    qbb[i] = p.qBias ? __ldg(reinterpret_cast<const float2*>(p.qBias + h * D + tig * 2) + i * 4) : make_float2(0.f, 0.f);

  auto issueFullKV = [&](int t) {
    const uint32_t st = su(smem) + (uint32_t)(t * L::STAGE);

    tma3(st + R * BIAS_B,               &p.mq32, full + t, Wd + h * D,          t * BK, row);
    tma3(st + R * BIAS_B + PL32,        &p.mq,   full + t, Wd + h * D + 32,     t * BK, row);
    tma3(st + R * BIAS_B + KV_B,        &p.mq32, full + t, 2 * Wd + h * D,      t * BK, row);
    tma3(st + R * BIAS_B + KV_B + PL32, &p.mq,   full + t, 2 * Wd + h * D + 32, t * BK, row);
  };
  auto issueTailKV = [&]() {
    const uint32_t stT = su(smem) + (uint32_t)L::OFF_T3;

    tma3(stT + R * L::BIAS_T,                       &p.mq32T, full + 3, Wd + h * D,          3 * BK, row);
    tma3(stT + R * L::BIAS_T + L::PL32_T,           &p.mqT,   full + 3, Wd + h * D + 32,     3 * BK, row);
    tma3(stT + R * L::BIAS_T + L::KV_T,             &p.mq32T, full + 3, 2 * Wd + h * D,      3 * BK, row);
    tma3(stT + R * L::BIAS_T + L::KV_T + L::PL32_T, &p.mqT,   full + 3, 2 * Wd + h * D + 32, 3 * BK, row);
  };

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n prefetch.tensormap [%2];\n prefetch.tensormap [%3];\n"
                 "prefetch.tensormap [%4];\n prefetch.tensormap [%5];\n prefetch.tensormap [%6];\n"
                 :: "l"(&p.mb), "l"(&p.mg), "l"(&p.mq32), "l"(&p.mq), "l"(&p.mbT), "l"(&p.mq32T), "l"(&p.mqT));
#pragma unroll
    for (int t = 0; t < 4; ++t) barInit(full + t, 1);
    barInit(qFull, 1); barInit(gFull, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    {
#pragma unroll
      for (int t = 0; t < 3; ++t) {
        const uint32_t st = su(smem) + (uint32_t)(t * L::STAGE);
        barExpect(full + t, (uint32_t)L::STAGE);
        tma3(st,              &p.mb, full + t, t * BK, 0,      h);
        tma3(st + BIAS_B,     &p.mb, full + t, t * BK, BQ,     h);
        tma3(st + 2 * BIAS_B, &p.mb, full + t, t * BK, 2 * BQ, h);
        tma3(st + 3 * BIAS_B, &p.mb, full + t, t * BK, 3 * BQ, h);
      }
      const uint32_t stT = su(smem) + (uint32_t)L::OFF_T3;
      barExpect(full + 3, (uint32_t)L::TAIL_STAGE);
      tma3(stT,                 &p.mbT, full + 3, 3 * BK, 0,      h);
      tma3(stT + L::BIAS_T,     &p.mbT, full + 3, 3 * BK, BQ,     h);
      tma3(stT + 2 * L::BIAS_T, &p.mbT, full + 3, 3 * BK, 2 * BQ, h);
      tma3(stT + 3 * L::BIAS_T, &p.mbT, full + 3, 3 * BK, 3 * BQ, h);
    }
  }
  __syncthreads();
  diffpdl::depend();
  if (tid == 0) {
    barExpect(qFull, (uint32_t)(R * KV_B));
#pragma unroll
    for (int r = 0; r < 4; ++r)
      tma3(su(smem) + L::QGS + r * KV_B, &p.mg, qFull, h * D, r * BQ, row);
    issueFullKV(0);
    issueFullKV(1);
    issueFullKV(2);
    issueTailKV();
    barExpect(gFull, (uint32_t)(R * KV_B));
#pragma unroll
    for (int r = 0; r < 4; ++r)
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
    const uint32_t bS = st + wg * (compactT ? L::BIAS_T : BIAS_B);
    const uint32_t kS = st + R * (compactT ? L::BIAS_T : BIAS_B);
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
    const uint64_t dk64 = desc64(kS);
    if constexpr (keys == 16) {
      mmaSTail(S, qa[0], dk64); mmaSTail(S, qa[1], dk64 + 2ull); mmaSTail(S, qa[2], desc32(kS + L::PL32_T));
    } else {
      mmaS(S, qa[0], dk64); mmaS(S, qa[1], dk64 + 2ull); mmaS(S, qa[2], desc32(kS + PL32));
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
    const uint32_t vS = st + R * (compactT ? L::BIAS_T : BIAS_B) + (compactT ? L::KV_T : KV_B);
    float p0, p1;
    __half2 a[keys / 16], b[keys / 16];
    const uint64_t dv64 = desc64(vS), dv32 = desc32(vS + (compactT ? L::PL32_T : PL32));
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
      mmaO(o0, z, dv64 + (uint64_t)(kk * 64));
      mmaO16(o1, z, dv32 + (uint64_t)(kk * 32));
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
  using L = LayR4W;
  static_assert(L::BYTES <= 232448, "tok90R4OneWave shared memory");
  const size_t W = (size_t)heads * D;
  if (stride % 8) { fprintf(stderr, "tok90: bias stride %d not a multiple of 8\n", stride); lfExit(1); }
  ShortParams pt{};
  const uint64_t pitch = 4 * W;
  const std::array<uint64_t, 3> dims = { pitch, (uint64_t)n, rows };
  const std::array<uint64_t, 2> strides = { pitch * 2, n * pitch * 2 };
  pt.mq32  = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_64B);
  pt.mq    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 16, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
  pt.mg    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { (uint32_t)D, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  pt.mb    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                        { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  pt.mq32T = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 32, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_64B);
  pt.mqT   = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 16, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
  pt.mbT   = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                        { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 16, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
  pt.out = out; pt.qBias = qBias; pt.outRowStride = (size_t)n * W; pt.outPosStride = W;
  pt.n = n; pt.heads = heads; pt.rows = (int)rows; pt.scale = scale; pt.e8 = TOK90_E8; TOK90_RAN = true;
  const dim3 grid((unsigned)heads, (unsigned)rows, 1u);
  auto go = [&](auto e8Tag, auto apTag) {
    constexpr bool E8 = decltype(e8Tag)::value, AP = decltype(apTag)::value;
    auto k = tok90R4OneWaveK<E8, AP>;
    static LF_TLS bool ready = false;
    if (!ready) {
      CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L::BYTES));
      ready = true;
    }
    diffpdl::launch(diffpdl::Attention, k, grid, dim3(L::THREADS), (size_t)L::BYTES, pt);
  };
  if (pt.e8 > 0.f && linearPV) go(std::true_type{}, std::true_type{});
  else if (linearPV) go(std::false_type{}, std::true_type{});
  else if (pt.e8 > 0.f) go(std::true_type{}, std::false_type{});
  else go(std::false_type{}, std::false_type{});
}
