// Adapted from OPUS 401b8269 for 114 SMs. Transpose the products so each CTA handles
// 80 or 96 atoms as WGMMA columns. At 10,560 atoms this takes 110 CTAs in one wave, down
// from 165 in two. W^T is the A operand. stmatrix.trans puts the SwiGLU result in
// shared memory for use as B in the down projection. K order and precision stay fixed.
#pragma once
// (included inside namespace affn90 by atomffn90ln.cuh, after atomFfn90LnK)

#define AFT_DEVI __device__ __forceinline__
#if LF_TRI90
template <int SD>
AFT_DEVI void mmaSST(float (&d)[40], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n80k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39}, %40, %41, %42, 1, 1, 0, 0;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39])
    : "l"(da), "l"(db), "n"(SD));
}

template <int SD>
AFT_DEVI void mmaSST(float (&d)[48], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n96k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, %48, %49, %50, 1, 1, 0, 0;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47])
    : "l"(da), "l"(db), "n"(SD));
}

// four 8x8 f16 matrices, stored transposed: lane L names row (L & 7) of matrix (L >> 3)
AFT_DEVI void stmT4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
               :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
#endif

template <int NA, bool HAS_TR2> struct TLay {
  static constexpr int NST = 3;
  static constexpr int XS = NA * 128;                         // one 64-channel k-slab of [NA atoms][128 ch] f16
  static constexpr int O_X = NST * STG_B;                      // 147,456
  static constexpr int O_H = O_X + 2 * XS;                     // h^T [NA][64 hidden] f16, one a consumer warpgroup
  static constexpr int ATT_STR = 272;                          // bytes a row of att [NA][128 ch] f16 (+16 B pad)
  static constexpr int O_ATT = O_H + 2 * XS;
  static constexpr int O_BARS = O_ATT + (HAS_TR2 ? NA * ATT_STR : 0);
  static constexpr int SMEM = O_BARS + 256;
  static constexpr int OSTR = 132;                             // epilogue f32 [NA][132] a warpgroup, over the stages
  static_assert(NA % 16 == 0 && XS % 1024 == 0 && O_X % 1024 == 0, "atomFfn90LnTK tiles");
  static_assert(SMEM <= 232448, "atomFfn90LnTK shared memory");
  static_assert(2 * NA * OSTR * 4 <= O_X, "atomFfn90LnTK epilogue scratch");
};

// Interleave five near-equal runs of tiles to share conditioning in L2.
// Keep the original tile count so a padded last tile cannot add a wave.
template <bool GROUP>
AFT_DEVI int atomTileIndex() {
  if constexpr (!GROUP) return blockIdx.x;
  const unsigned s = blockIdx.x % 5;
  return s * (gridDim.x / 5) + min(s, gridDim.x % 5) + blockIdx.x / 5;
}

// A transposed tile can straddle two samples. With exactly five samples
// the quotient is in [0,4], so three comparisons suffice for each live row.
template <bool FIVE>
AFT_DEVI int atomLocalRow(int row, int stride) {
  if constexpr (!FIVE) return row < stride ? row : row % stride;
  const int lo = row >= 2 * stride ? row - 2 * stride : row;
  return row >= 4 * stride ? row - 4 * stride : lo >= stride ? lo - stride : lo;
}

// Keep all five samples of a position together (Opus 42252ea8).
// At 96 columns each group has one extra row. Five blocks cover
// 80 positions from all samples plus 16 tail positions per sample.
// This preserves the 110-block grid for 10,560 atoms on PCIe.
template <int NA>
AFT_DEVI int bundlePosition(int local) {
  constexpr int runs = NA / 16;
  const int block = local % runs == 5 ? gridDim.x + blockIdx.x / 5 : blockIdx.x;
  return block * 16 + local / runs;
}

template <int NA, bool BUNDLE>
AFT_DEVI int atomGlobalRow(int local, int base, int stride) {
  if constexpr (!BUNDLE) return base + local;
  const int lane = local % (NA / 16);
  const int sample = lane == 5 ? blockIdx.x % 5 : lane;
  return sample * stride + bundlePosition<NA>(local);
}

template <int NA>
inline bool bundleSamples(int q1) {
  return q1 % (NA == 96 ? 96 : 16) == 0;
}

template <bool HAS_TR2, int NA, bool FIVE = false, bool BUNDLE = false, bool FOLD = false>
__global__ void __launch_bounds__(384, 1) atomFfn90LnTK(const __grid_constant__ LnParams p) {
#if LF_TRI90
  static_assert(NA == 80 || NA == 96, "unsupported atom tile");
  using L = TLay<NA, HAS_TR2>;
  constexpr int NST = L::NST, XS = L::XS, RW = NA / 8;   // RW: atom rows a consumer warp in the prologue / epilogue
  extern __shared__ __align__(1024) uint8_t smem[];
  // The folded 256-channel FFN has four chunks. Chunk 3 reuses
  // chunk 0's up weights while its down product can still be in flight.
  // Place the last down tile in the retired attention output instead.
  static_assert(!FOLD || (NST == 3 && NA * L::ATT_STR >= STG_B - WUP_B));
  uint8_t* sStg = smem;
  auto downTile = [&](int h, uint32_t st) {
    return FOLD && h == 3 ? su(smem + L::O_ATT) : st + (uint32_t)WUP_B;
  };
  uint8_t* sX = smem + L::O_X;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::O_BARS);
  uint64_t* empty = full + NST;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wg_all = tid >> 7;
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 4); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if (wg_all == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    if (warp == 0 && lane == 0) {
      if constexpr (HAS_TR2) {
        const uint32_t st = su(sStg);
        barExpect(full, WUP_B);
        tma3(st, &p.tm_up, full, 0, 0, 0);
        tma3(st + 16384u, &p.tm_up, full, 64, 0, 0);
      }
      for (int h = 0; h < (FOLD ? 4 : p.nChunks); ++h) {
        const int hi = h + (HAS_TR2 ? 1 : 0);
        const int s = hi % NST, u = hi / NST;
        if (u > 0) barWait(empty + s, (u - 1) & 1);
        const uint32_t st = su(sStg + s * STG_B);
        barExpect(full + s, STG_B);
        tma3(st, &p.tm_up, full + s, 0, 0, hi);
        tma3(st + 16384u, &p.tm_up, full + s, 64, 0, hi);
        tma3(downTile(h, st), &p.tm_dn, full + s, 0, 0, h);
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 240;\n" ::: "memory");
  const int wg = wg_all - 1, cwarp = warp - 4, w4 = cwarp & 3;
  // At 96 columns the projected FFN benefits from the original order.
  const int a0 = atomTileIndex<FIVE && NA == 80>() * NA;
  const uint32_t sX_u = su(sX);
  const uint32_t slab = (uint32_t)(lane >> 4), col8 = (uint32_t)(lane & 15);
  const uint32_t gran = col8 >> 1, sub = (col8 & 1u) << 3;
  auto xoff = [&](int srow) { return slab * (uint32_t)XS + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub; };
  // stmatrix .trans addressing: lane L stores row (L & 7) of matrix (L >> 3); matrices 2i / 2i+1 are the accumulator's
  // rows 16 w4 + 0..7 / + 8..15 of 8-column block (2 j + i)
  const int mi = lane >> 3, mj = lane & 7;
  auto rowsT = [&](float (&d)[NA / 2], int j, auto&& store) {         // block pair j: columns 16 j .. 16 j + 15
    const int c0 = 2 * j;
    const uint32_t r0 = pack2h(d[4 * c0 + 0], d[4 * c0 + 1]), r1 = pack2h(d[4 * c0 + 2], d[4 * c0 + 3]);
    const uint32_t r2 = pack2h(d[4 * c0 + 4], d[4 * c0 + 5]), r3 = pack2h(d[4 * c0 + 6], d[4 * c0 + 7]);
    const int atom = 8 * (c0 + (mi >> 1)) + mj, row0 = 16 * w4 + 8 * (mi & 1);
    store(atom, row0, r0, r1, r2, r3);
  };

  // Five samples share two positions per warp. Keep one float4 gate
  // per position and the updated FP32 activation through the FFN.
  static_assert(!FOLD || (NA == 80 && HAS_TR2 && BUNDLE && FIVE));
  float4 residual[RW], tg[2];
  // ---- the residual, the adaptive LayerNorm -> sX (and, HAS_TR2, the attention's output projection first)
  if constexpr (HAS_TR2) {
    // Two positions per consumer warp. At width 96 each also
    // contributes a sixth row from the tail of a different position.
    constexpr int NP = NA == 96 ? 4 : 2;
    struct Cond { float4 gv, sc, sh; };
    Cond cond[NP];
    if constexpr (BUNDLE) {
#pragma unroll
      for (int j = 0; j < NP; ++j) {
        const int pr = bundlePosition<NA>(cwarp * RW + j % 2 * (NA / 16) + j / 2 * 5);
        if constexpr (FOLD) tg[j] = __ldg(reinterpret_cast<const float4*>(p.tg + (size_t)pr * 128) + lane);
        cond[j].gv = __ldg(reinterpret_cast<const float4*>(p.gate + (size_t)pr * 128) + lane);
        cond[j].sc = __ldg(reinterpret_cast<const float4*>(p.scale + (size_t)pr * 128) + lane);
        cond[j].sh = __ldg(reinterpret_cast<const float4*>(p.shift + (size_t)pr * 128) + lane);
      }
    }
#ifdef LF_AF3_DIFF_PDL
    // The producer only stages weights. Consumers wait for attention
    // after fetching the fixed gates and normalization parameters.
    if constexpr (FOLD) diffpdl::depend();
#endif
    uint8_t* sAtt = smem + L::O_ATT;
#pragma unroll
    for (int r = 0; r < RW; ++r) {
      const int srow = cwarp * RW + r, row = atomGlobalRow<NA, BUNDLE>(srow, a0, p.q1);
      // Each lane owns these residuals through the final store. Start
      // their global reads alongside Y, before the attention product.
      if constexpr (FOLD)
        residual[r] = reinterpret_cast<const float4*>(p.act + (size_t)row * 128)[lane];
      const uint2 y = (BUNDLE || row < p.A) ? __ldg(reinterpret_cast<const uint2*>(p.y + (size_t)row * 128) + lane) : make_uint2(0u, 0u);
      *reinterpret_cast<uint2*>(sX + xoff(srow)) = y;
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
    barWait(full, 0);
    const uint32_t st = su(sStg) + (uint32_t)wg * 8192u;              // W_tr2^T rows 64 wg .. 64 wg + 63 (output channels)
    float att[NA / 2];
    fenceF(att);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    mmaSST<0>(att, desc128(st + 0u),          desc128(sX_u + 0u));
    mmaSST<1>(att, desc128(st + 32u),         desc128(sX_u + 32u));
    mmaSST<1>(att, desc128(st + 64u),         desc128(sX_u + 64u));
    mmaSST<1>(att, desc128(st + 96u),         desc128(sX_u + 96u));
    mmaSST<1>(att, desc128(st + 16384u + 0u), desc128(sX_u + XS + 0u));
    mmaSST<1>(att, desc128(st + 16384u + 32u),desc128(sX_u + XS + 32u));
    mmaSST<1>(att, desc128(st + 16384u + 64u),desc128(sX_u + XS + 64u));
    mmaSST<1>(att, desc128(st + 16384u + 96u),desc128(sX_u + XS + 96u));
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    fenceF(att);
    const uint32_t sAtt_u = su(sAtt);
#pragma unroll
    for (int j = 0; j < NA / 16; ++j) {
      rowsT(att, j, [&](int atom, int row0, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
        stmT4(sAtt_u + (uint32_t)(atom * L::ATT_STR + (64 * wg + row0) * 2), r0, r1, r2, r3);
      });
    }
    asm volatile("bar.sync 1, 256;\n" ::: "memory");                 // (both halves of att; both warpgroups done with stage 0 and sX)
    if (wg == 0 && lane == 0) barArrive(empty);
    constexpr int unrollRows = BUNDLE ? RW : 2;
#pragma unroll unrollRows
    for (int r = 0; r < RW; ++r) {
      const int srow = cwarp * RW + r, row = atomGlobalRow<NA, BUNDLE>(srow, a0, p.q1);
      uint2 h2 = make_uint2(0u, 0u);
      if (BUNDLE || row < p.A) {
        const int ci = r / (NA / 16) + 2 * ((r % (NA / 16)) == 5);
        const int pr = BUNDLE ? bundlePosition<NA>(srow) : atomLocalRow<FIVE>(row, p.q1);
        float4 v = FOLD ? residual[r] : reinterpret_cast<const float4*>(p.act + (size_t)row * 128)[lane];
        const float4 gv = BUNDLE ? cond[ci].gv : __ldg(reinterpret_cast<const float4*>(p.gate + (size_t)pr * 128) + lane);
        const float4 sc = BUNDLE ? cond[ci].sc : __ldg(reinterpret_cast<const float4*>(p.scale + (size_t)pr * 128) + lane);
        const float4 sh = BUNDLE ? cond[ci].sh : __ldg(reinterpret_cast<const float4*>(p.shift + (size_t)pr * 128) + lane);
        const float4 dv = u2f4(*reinterpret_cast<const uint2*>(sAtt + srow * L::ATT_STR + lane * 8));
        v.x += dv.x * gv.x; v.y += dv.y * gv.y; v.z += dv.z * gv.z; v.w += dv.w * gv.w;
        if constexpr (FOLD) residual[r] = v;
        else reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = v;
        float sum = (v.x + v.y) + (v.z + v.w);
#pragma unroll
        for (int o = 16; o; o >>= 1) { sum += __shfl_xor_sync(~0u, sum, o); }
        const float mean = sum * (1.f / 128.f);
        v.x -= mean; v.y -= mean; v.z -= mean; v.w -= mean;
        float ss = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
#pragma unroll
        for (int o = 16; o; o >>= 1) { ss += __shfl_xor_sync(~0u, ss, o); }
        const float inv = rsqrtf(ss * (1.f / 128.f) + p.eps);
        h2 = make_uint2(pack2h(sc.x * (v.x * inv) + sh.x, sc.y * (v.y * inv) + sh.y),
                        pack2h(sc.z * (v.z * inv) + sh.z, sc.w * (v.w * inv) + sh.w));
      }
      *reinterpret_cast<uint2*>(sX + xoff(srow)) = h2;
    }
  } else {
#pragma unroll 2
    for (int r = 0; r < RW; ++r) {
      const int srow = cwarp * RW + r, row = atomGlobalRow<NA, BUNDLE>(srow, a0, p.q1);
      uint2 h2 = make_uint2(0u, 0u);
      if (row < p.A) {
        const int pr = BUNDLE ? bundlePosition<NA>(srow) : atomLocalRow<FIVE>(row, p.q1);
        float4 v = reinterpret_cast<const float4*>(p.act + (size_t)row * 128)[lane];
        const uint2 y = __ldg(reinterpret_cast<const uint2*>(p.y + (size_t)row * 128) + lane);
        const float4 gv = __ldg(reinterpret_cast<const float4*>(p.gate + (size_t)pr * 128) + lane);
        const float4 sc = __ldg(reinterpret_cast<const float4*>(p.scale + (size_t)pr * 128) + lane);
        const float4 sh = __ldg(reinterpret_cast<const float4*>(p.shift + (size_t)pr * 128) + lane);
        const float4 dv = u2f4(y);
        v.x += dv.x * gv.x; v.y += dv.y * gv.y; v.z += dv.z * gv.z; v.w += dv.w * gv.w;
        reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = v;
        float sum = (v.x + v.y) + (v.z + v.w);
#pragma unroll
        for (int o = 16; o; o >>= 1) { sum += __shfl_xor_sync(~0u, sum, o); }
        const float mean = sum * (1.f / 128.f);
        v.x -= mean; v.y -= mean; v.z -= mean; v.w -= mean;
        float ss = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
#pragma unroll
        for (int o = 16; o; o >>= 1) { ss += __shfl_xor_sync(~0u, ss, o); }
        const float inv = rsqrtf(ss * (1.f / 128.f) + p.eps);
        h2 = make_uint2(pack2h(sc.x * (v.x * inv) + sh.x, sc.y * (v.y * inv) + sh.y),
                        pack2h(sc.z * (v.z * inv) + sh.z, sc.w * (v.w * inv) + sh.w));
      }
      *reinterpret_cast<uint2*>(sX + xoff(srow)) = h2;
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  asm volatile("bar.sync 1, 256;\n" ::: "memory");

  // ---- the hidden chunks, alternating between the two consumer warpgroups: g^T, v^T [64 hidden][NA] -> h^T -> o^T += W_dn^T h^T
  float o0[NA / 2], o1[NA / 2];
  if constexpr (!FOLD) {
#pragma unroll
    for (int i = 0; i < NA / 2; ++i) { o0[i] = 0.f; o1[i] = 0.f; }
  }
  uint8_t* sH = smem + L::O_H + wg * XS;
  const uint32_t sH_u = su(sH);
  int prevS = -1;
  // Folded 256-channel blocks always have four hidden chunks.
  // Each consumer handles two, starting its sum with the first product.
  constexpr int passes = FOLD ? 2 : 1;
#pragma unroll passes
  for (int iter = 0; iter < (FOLD ? 2 : (p.nChunks + 1 - wg) / 2); ++iter) {
    const int h = wg + 2 * iter;
    const int hi = h + (HAS_TR2 ? 1 : 0), s = hi % NST;
    barWait(full + s, (hi / NST) & 1);
    const uint32_t st = su(sStg + s * STG_B);
    float gv[NA / 2], vv[NA / 2];
    fenceF(gv); fenceF(vv);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint32_t wa = st + (uint32_t)(ks * 16384 + kk * 32), xb = sX_u + (uint32_t)(ks * XS + kk * 32);
        if (ks == 0 && kk == 0) {
          mmaSST<0>(gv, desc128(wa), desc128(xb));
          mmaSST<0>(vv, desc128(wa + 8192u), desc128(xb));
        } else {
          mmaSST<1>(gv, desc128(wa), desc128(xb));
          mmaSST<1>(vv, desc128(wa + 8192u), desc128(xb));
        }
      }
    }
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");   // (this chunk's up, and the previous chunk's down)
    fenceF(gv); fenceF(vv);
    if (!FOLD || iter) { fenceF(o0); fenceF(o1); }
    if constexpr (FOLD) {
      // Only slot 1 wraps again. Both consumer groups finished reading
      // attention scratch before the proxy fence and barrier above.
      if (h == 0 && lane == 0) barArrive(empty + 1);
    } else if (prevS >= 0 && lane == 0) barArrive(empty + prevS);
#pragma unroll
    for (int i = 0; i < NA / 2; ++i) { const float g = gv[i]; gv[i] = g * sigm(g) * vv[i]; }
    // Each consumer reads both hidden tiles below. Wait for the
    // other consumer's previous down product before reusing either.
    if (FOLD && iter) asm volatile("bar.sync 1, 256;\n" ::: "memory");
#pragma unroll
    for (int j = 0; j < NA / 16; ++j) {
      rowsT(gv, j, [&](int atom, int row0, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
        stmT4(sH_u + (uint32_t)(atom * 128 + ((((row0 >> 3) ^ (atom & 7))) << 4)), r0, r1, r2, r3);
      });
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    uint32_t w0, w1, h0, h1;
    if constexpr (FOLD) {
      // Exchange hidden tiles instead of two FP32 output planes.
      // Each group owns 64 output channels and accumulates the same
      // two partial sums as before (chunks 0+2 and 1+3).
      asm volatile("bar.sync 1, 256;\n" ::: "memory");
      const uint32_t even = su(sStg + (iter ? 0 : STG_B));
      const uint32_t odd = su(sStg + (iter ? STG_B : 2 * STG_B));
      w0 = downTile(2 * iter, even) + wg * 8192u;
      w1 = downTile(2 * iter + 1, odd) + wg * 8192u;
      h0 = su(smem + L::O_H);
      h1 = h0 + XS;
    } else {
      asm volatile("bar.sync %0, 128;\n" :: "r"(2 + wg) : "memory");
      w0 = downTile(h, st);
      w1 = w0 + 8192u;
      h0 = h1 = sH_u;
    }
    if (FOLD && !iter) { fenceF(o0); fenceF(o1); }
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const uint32_t k = kk * 32;
      if (FOLD && !iter && !kk) {
        mmaSST<0>(o0, desc128(w0), desc128(h0));
        mmaSST<0>(o1, desc128(w1), desc128(h1));
      } else {
        mmaSST<1>(o0, desc128(w0 + k), desc128(h0 + k));
        mmaSST<1>(o1, desc128(w1 + k), desc128(h1 + k));
      }
    }
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    if constexpr (!FOLD) prevS = s;
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  fenceF(o0); fenceF(o1);
  if (prevS >= 0 && lane == 0) barArrive(empty + prevS);

  // ---- epilogue: both warpgroups' o^T -> f32 [NA][OSTR] over the stages, summed a row at a time
  asm volatile("bar.sync 1, 256;\n" ::: "memory");
  constexpr int OSTR = L::OSTR;
  float* sO0 = reinterpret_cast<float*>(smem);
  float* sO1 = sO0 + NA * OSTR;
  float* myO = FOLD ? sO0 + 64 * wg : (wg ? sO1 : sO0);
  {
    const int g = lane >> 2, q = lane & 3;
#pragma unroll
    for (int c = 0; c < NA / 8; ++c) {
      const int at = 8 * c + 2 * q, ch = 16 * w4 + g;
      if constexpr (FOLD) {
        myO[at * OSTR + ch] = o0[4 * c] + o1[4 * c];
        myO[(at + 1) * OSTR + ch] = o0[4 * c + 1] + o1[4 * c + 1];
        myO[at * OSTR + ch + 8] = o0[4 * c + 2] + o1[4 * c + 2];
        myO[(at + 1) * OSTR + ch + 8] = o0[4 * c + 3] + o1[4 * c + 3];
      } else {
        myO[at * OSTR + ch] = o0[4 * c + 0];            myO[(at + 1) * OSTR + ch] = o0[4 * c + 1];
        myO[at * OSTR + ch + 8] = o0[4 * c + 2];        myO[(at + 1) * OSTR + ch + 8] = o0[4 * c + 3];
        myO[at * OSTR + ch + 64] = o1[4 * c + 0];       myO[(at + 1) * OSTR + ch + 64] = o1[4 * c + 1];
        myO[at * OSTR + ch + 72] = o1[4 * c + 2];       myO[(at + 1) * OSTR + ch + 72] = o1[4 * c + 3];
      }
    }
  }
  asm volatile("bar.sync 1, 256;\n" ::: "memory");
  constexpr int epilogueRows = FOLD ? RW : 2;
#pragma unroll epilogueRows
  for (int r = 0; r < RW; ++r) {
    const int srow = cwarp * RW + r, row = atomGlobalRow<NA, BUNDLE>(srow, a0, p.q1);
    if (FOLD || row < p.A) {
      float4 v0 = reinterpret_cast<const float4*>(sO0 + srow * OSTR)[lane];
      if constexpr (!FOLD) {
        const float4 u = reinterpret_cast<const float4*>(sO1 + srow * OSTR)[lane];
        v0.x += u.x; v0.y += u.y; v0.z += u.z; v0.w += u.w;
      }
      if (!FOLD && p.out) {
        const __half2 q0 = __floats2half2_rn(v0.x, v0.y), q1 = __floats2half2_rn(v0.z, v0.w);
        reinterpret_cast<uint2*>(p.out + (size_t)row * 128)[lane] =
            make_uint2(*reinterpret_cast<const unsigned*>(&q0), *reinterpret_cast<const unsigned*>(&q1));
      } else {
        const int pr = BUNDLE ? bundlePosition<NA>(srow) : atomLocalRow<FIVE>(row, p.q1);
        float4 xv = FOLD ? residual[r] : reinterpret_cast<const float4*>(p.act + (size_t)row * 128)[lane];
        const float4 tgv = FOLD ? tg[r / 5] : __ldg(reinterpret_cast<const float4*>(p.tg + (size_t)pr * 128) + lane);
        if (FOLD && p.out) {
          // Match the half intermediate that QKV would have consumed.
          const float4 yy = u2f4(make_uint2(pack2h(v0.x, v0.y), pack2h(v0.z, v0.w)));
          xv.x += yy.x * tgv.x; xv.y += yy.y * tgv.y; xv.z += yy.z * tgv.z; xv.w += yy.w * tgv.w;
        } else {
          xv.x += v0.x * tgv.x; xv.y += v0.y * tgv.y;
          xv.z += v0.z * tgv.z; xv.w += v0.w * tgv.w;
        }
        if (p.postMask) {
          const float m = __ldg(p.postMask + pr);
          xv.x *= m; xv.y *= m; xv.z *= m; xv.w *= m;
        }
        reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = xv;
        if (p.aggregate)
          reinterpret_cast<uint2*>(p.aggregate + (size_t)row * 128)[lane] =
              make_uint2(pack2h(xv.x, xv.y), pack2h(xv.z, xv.w));
      }
    }
  }
#else
  if (threadIdx.x == 0) __trap();
#endif
}

// atomQkv90LnK transposed the same way: q|g from the q-normed atoms, k|v from the k-normed, each warpgroup one 128-channel
// slice as two m64nNA products (channels 0-63 / 64-127 of W^T), stmatrix .trans back to [atom][channel], 80- or 96-atom tiles.
template <bool PRE_NORMED, int NA, bool FIVE = false, bool BUNDLE = false>
__global__ void __launch_bounds__(512, 1) atomQkv90LnTK(const __grid_constant__ QkvLnParams p) {
#if LF_TRI90
  static_assert(NA == 80 || NA == 96, "unsupported atom tile");
  constexpr int XS = NA * 128, RW = NA / 16, OST = 272;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sXq = smem;
  uint8_t* sXk = smem + 2 * XS;
  uint8_t* sW = smem + 4 * XS;
  uint64_t* full = reinterpret_cast<uint64_t*>(sW + 4 * WUP_B);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wg = tid >> 7;
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < 4; ++s) { barInit(full + s, 1); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint32_t st = su(sW + s * WUP_B);
      barExpect(full + s, WUP_B);
      tma3(st, &p.tm_w, full + s, 0, 0, s);
      tma3(st + 16384u, &p.tm_w, full + s, 64, 0, s);
    }
  }
  const int a0 = atomTileIndex<FIVE>() * NA;
  {
    const uint32_t slab = (uint32_t)(lane >> 4), col8 = (uint32_t)(lane & 15);
    const uint32_t gran = col8 >> 1, sub = (col8 & 1u) << 3;
    // A bundled warp owns the five samples of one position and,
    // at width 96, one extra position. Fetch conditioning once per
    // position. Each sample still receives a separate normalization.
    constexpr int NP = NA == 96 ? 2 : 1;
    struct Cond { float4 qs, qh, ks, kh, pg; };
    Cond cond[NP];
    if constexpr (BUNDLE) {
#pragma unroll
      for (int j = 0; j < NP; ++j) {
        const int pr = bundlePosition<NA>(warp * RW + j * 5);
        cond[j].qs = __ldg(reinterpret_cast<const float4*>(p.qScale + (size_t)pr * 128) + lane);
        cond[j].qh = __ldg(reinterpret_cast<const float4*>(p.qShift + (size_t)pr * 128) + lane);
        cond[j].ks = __ldg(reinterpret_cast<const float4*>(p.kScale + (size_t)pr * 128) + lane);
        cond[j].kh = __ldg(reinterpret_cast<const float4*>(p.kShift + (size_t)pr * 128) + lane);
        if (p.prevY) cond[j].pg = __ldg(reinterpret_cast<const float4*>(p.prevGate + (size_t)pr * 128) + lane);
      }
    }
#ifdef LF_AF3_DIFF_PDL
    // Start the weight transfers before waiting for the residual.
    if constexpr (NA == 80) diffpdl::depend();
#endif
#pragma unroll
    for (int r = 0; r < RW; ++r) {
      const int srow = warp * RW + r, row = atomGlobalRow<NA, BUNDLE>(srow, a0, p.q1);
      uint2 hq = make_uint2(0u, 0u), hk = make_uint2(0u, 0u);
      if (BUNDLE || row < p.A) {
        if constexpr (PRE_NORMED) {
          hq = __ldg(reinterpret_cast<const uint2*>(p.xqIn + (size_t)row * 128) + lane);
          hk = __ldg(reinterpret_cast<const uint2*>(p.xkIn + (size_t)row * 128) + lane);
        } else {
          const int pr = BUNDLE ? bundlePosition<NA>(srow) : atomLocalRow<FIVE>(row, p.q1);
          float4 v = reinterpret_cast<const float4*>(p.act + (size_t)row * 128)[lane];
          if (p.prevY) {
            // Match the half intermediate that QKV would have consumed.
          const float4 yy = u2f4(__ldg(reinterpret_cast<const uint2*>(p.prevY + (size_t)row * 128) + lane));
            const float4 pg = BUNDLE ? cond[r / 5].pg : __ldg(reinterpret_cast<const float4*>(p.prevGate + (size_t)pr * 128) + lane);
            v.x += yy.x * pg.x; v.y += yy.y * pg.y; v.z += yy.z * pg.z; v.w += yy.w * pg.w;
            if (p.prevMask) {
              const float pm = __ldg(p.prevMask + pr);
              v.x *= pm; v.y *= pm; v.z *= pm; v.w *= pm;
            }
            reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = v;
          }
          float sum = (v.x + v.y) + (v.z + v.w);
#pragma unroll
          for (int o = 16; o; o >>= 1) { sum += __shfl_xor_sync(~0u, sum, o); }
          const float mean = sum * (1.f / 128.f);
          v.x -= mean; v.y -= mean; v.z -= mean; v.w -= mean;
          float ss = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
#pragma unroll
          for (int o = 16; o; o >>= 1) { ss += __shfl_xor_sync(~0u, ss, o); }
          const float inv = rsqrtf(ss * (1.f / 128.f) + p.eps);
          v.x *= inv; v.y *= inv; v.z *= inv; v.w *= inv;
          const float4 qs = BUNDLE ? cond[r / 5].qs : __ldg(reinterpret_cast<const float4*>(p.qScale + (size_t)pr * 128) + lane);
          const float4 qh = BUNDLE ? cond[r / 5].qh : __ldg(reinterpret_cast<const float4*>(p.qShift + (size_t)pr * 128) + lane);
          const float4 ks = BUNDLE ? cond[r / 5].ks : __ldg(reinterpret_cast<const float4*>(p.kScale + (size_t)pr * 128) + lane);
          const float4 kh = BUNDLE ? cond[r / 5].kh : __ldg(reinterpret_cast<const float4*>(p.kShift + (size_t)pr * 128) + lane);
          hq = make_uint2(pack2h(qs.x * v.x + qh.x, qs.y * v.y + qh.y), pack2h(qs.z * v.z + qh.z, qs.w * v.w + qh.w));
          hk = make_uint2(pack2h(ks.x * v.x + kh.x, ks.y * v.y + kh.y), pack2h(ks.z * v.z + kh.z, ks.w * v.w + kh.w));
        }
      }
      const uint32_t off = slab * (uint32_t)XS + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
      *reinterpret_cast<uint2*>(sXq + off) = hq;
      *reinterpret_cast<uint2*>(sXk + off) = hk;
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();

  barWait(full + wg, 0);
  const uint32_t sX_u = su(wg < 2 ? sXq : sXk);
  const uint32_t st = su(sW + wg * WUP_B);
  float acc0[NA / 2], acc1[NA / 2];
  fenceF(acc0); fenceF(acc1);
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
  for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const uint32_t wa = st + (uint32_t)(ks * 16384 + kk * 32), xb = sX_u + (uint32_t)(ks * XS + kk * 32);
      if (ks == 0 && kk == 0) {
        mmaSST<0>(acc0, desc128(wa), desc128(xb));
        mmaSST<0>(acc1, desc128(wa + 8192u), desc128(xb));
      } else {
        mmaSST<1>(acc0, desc128(wa), desc128(xb));
        mmaSST<1>(acc1, desc128(wa + 8192u), desc128(xb));
      }
    }
  }
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  fenceF(acc0); fenceF(acc1);
  __syncthreads();  // every warpgroup done with sW: it becomes the [atom][channel] staging

  const int w4 = warp & 3, mi = lane >> 3, mj = lane & 7;
  const uint32_t sO_u = su(sW) + (uint32_t)(wg * NA * OST);
#pragma unroll
  for (int j = 0; j < NA / 16; ++j) {
    const int c0 = 2 * j;
    const int atom = 8 * (c0 + (mi >> 1)) + mj, row0 = 16 * w4 + 8 * (mi & 1);
    stmT4(sO_u + (uint32_t)(atom * OST + row0 * 2),
          pack2h(acc0[4 * c0 + 0], acc0[4 * c0 + 1]), pack2h(acc0[4 * c0 + 2], acc0[4 * c0 + 3]),
          pack2h(acc0[4 * c0 + 4], acc0[4 * c0 + 5]), pack2h(acc0[4 * c0 + 6], acc0[4 * c0 + 7]));
    stmT4(sO_u + (uint32_t)(atom * OST + (64 + row0) * 2),
          pack2h(acc1[4 * c0 + 0], acc1[4 * c0 + 1]), pack2h(acc1[4 * c0 + 2], acc1[4 * c0 + 3]),
          pack2h(acc1[4 * c0 + 4], acc1[4 * c0 + 5]), pack2h(acc1[4 * c0 + 6], acc1[4 * c0 + 7]));
  }
  asm volatile("bar.sync %0, 128;\n" :: "r"(2 + wg) : "memory");
  const uint8_t* sO = sW + wg * NA * OST;
  half* dstBase = (wg < 2) ? p.qg : p.kv;
  const int colOff = (wg & 1) * 128;
#pragma unroll 4
  for (int r = 0; r < NA / 4; ++r) {
    const int srow = w4 * (NA / 4) + r, row = atomGlobalRow<NA, BUNDLE>(srow, a0, p.q1);
    if (row < p.A) {
      reinterpret_cast<uint2*>(dstBase + (size_t)row * 256 + colOff)[lane] = *reinterpret_cast<const uint2*>(sO + srow * OST + lane * 8);
    }
  }
#else
  if (threadIdx.x == 0) __trap();
#endif
}
#undef AFT_DEVI

inline int atomSms() {
  static const int sms = [] {
    int d, n;
    CK(cudaGetDevice(&d));
    CK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d));
    return n;
  }();
  return sms;
}

// An automatic choice is restricted to the two measured bands on PCIe.
// Override either projection with 0 (original), 80 or 96 for benchmarking.
inline int atomTile(int A, int mode) {
  if (mode != 1) return mode == 80 || mode == 96 ? mode : 0;
  const int sms = atomSms();
  if (sms != 114) return 0;
  if (A > 64 * sms && A <= 96 * sms) return A <= 80 * sms ? 80 : 96;
  // At the first partial third wave the 64-row kernel still ties or wins.
  if (A >= 15360 && A <= 160 * sms) return 80;
  return 0;
}

template <int NA, bool FIVE = false, bool BUNDLE = false>
inline void launchQkvT(const QkvLnParams& p, bool preNormed) {
  if constexpr (!FIVE) {
    if (!preNormed && p.A == 5LL * p.q1 && atomSms() == 114) {
      if (bundleSamples<NA>(p.q1)) return launchQkvT<NA, true, true>(p, preNormed);
      return launchQkvT<NA, true>(p, preNormed);
    }
  }
  constexpr int bytes = 4 * NA * 128 + 4 * WUP_B + 256;
  static_assert(4 * NA * 272 <= 4 * WUP_B, "atomQkv90LnTK staging");
  static const bool configured = [] {
    CK(cudaFuncSetAttribute(atomQkv90LnTK<false, NA, FIVE, BUNDLE>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    CK(cudaFuncSetAttribute(atomQkv90LnTK<true, NA>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    return true;
  }();
  (void)configured;
  const unsigned grid = (p.A + NA - 1) / NA;
#ifdef LF_AF3_DIFF_PDL
  auto k = preNormed ? atomQkv90LnTK<true, NA> : atomQkv90LnTK<false, NA, FIVE, BUNDLE>;
  diffpdl::launch(NA == 80 ? diffpdl::AtomQ : diffpdl::Serial, k, grid, 512, bytes, p);
#else
  if (preNormed) atomQkv90LnTK<true, NA><<<grid, 512, bytes, STREAM>>>(p);
  else           atomQkv90LnTK<false, NA, FIVE, BUNDLE><<<grid, 512, bytes, STREAM>>>(p);
#endif
}

template <int NA, bool FIVE = false, bool BUNDLE = false>
inline void launchFfnT(const LnParams& p, bool hasTr2) {
  if constexpr (!FIVE) {
    if (p.A == 5LL * p.q1 && atomSms() == 114) {
      if (bundleSamples<NA>(p.q1)) return launchFfnT<NA, true, true>(p, hasTr2);
      return launchFfnT<NA, true>(p, hasTr2);
    }
  }
  using L0 = TLay<NA, false>;
  using L1 = TLay<NA, true>;
  static const bool configured = [] {
    CK(cudaFuncSetAttribute(atomFfn90LnTK<false, NA, FIVE, BUNDLE>, cudaFuncAttributeMaxDynamicSharedMemorySize, L0::SMEM));
    CK(cudaFuncSetAttribute(atomFfn90LnTK<true, NA, FIVE, BUNDLE>, cudaFuncAttributeMaxDynamicSharedMemorySize, L1::SMEM));
    return true;
  }();
  (void)configured;
  const unsigned grid = (p.A + NA - 1) / NA;
  if (hasTr2) atomFfn90LnTK<true, NA, FIVE, BUNDLE><<<grid, 384, L1::SMEM, STREAM>>>(p);
  else        atomFfn90LnTK<false, NA, FIVE, BUNDLE><<<grid, 384, L0::SMEM, STREAM>>>(p);
}
