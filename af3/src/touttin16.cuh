// Two-warpgroup schedule adapted from NEON df360f2c for --approx.
// Keep the rounded BF16 residual on chip for incoming LayerNorm.
// The product is transposed by exchanging operands in the outgoing GEMM.
#pragma once
namespace tr90 {
template <int OFF>
TR90_DEVI void mmaRSH(uint32_t (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
    "wgmma.mma_async.sync.aligned.m64n128k16.f16.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, ds, 1, 1, 1, 0;\n}\n"
    : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]), "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]), "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
template <int OFF>
TR90_DEVI void mmaRSH0(uint32_t (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
    "wgmma.mma_async.sync.aligned.m64n128k16.f16.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, ds, 0, 1, 1, 0;\n}\n"
    : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]), "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15]), "=r"(d[16]), "=r"(d[17]), "=r"(d[18]), "=r"(d[19]), "=r"(d[20]), "=r"(d[21]), "=r"(d[22]), "=r"(d[23]), "=r"(d[24]), "=r"(d[25]), "=r"(d[26]), "=r"(d[27]), "=r"(d[28]), "=r"(d[29]), "=r"(d[30]), "=r"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
template <int N> TR90_DEVI void fenceU(uint32_t (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+r"(a[i]) :: "memory");
}
}
namespace tout90 {
__device__ __forceinline__ void chainRS128H(uint32_t (&acc)[32], const uint32_t (&ax)[KS][4], uint32_t lo, uint32_t hi) {
  tr90::mmaRSH0<0>(acc, ax[0], lo, hi);         tr90::mmaRSH<32>(acc, ax[1], lo, hi);
  tr90::mmaRSH<64>(acc, ax[2], lo, hi);         tr90::mmaRSH<96>(acc, ax[3], lo, hi);
  tr90::mmaRSH<16384>(acc, ax[4], lo, hi);      tr90::mmaRSH<16384 + 32>(acc, ax[5], lo, hi);
  tr90::mmaRSH<16384 + 64>(acc, ax[6], lo, hi); tr90::mmaRSH<16384 + 96>(acc, ax[7], lo, hi);
}
struct LayTT16 {
  static constexpr int R = 2, NST = 2, WSLOT = 32768;
  static constexpr int SPROD_O = 0;            // 65,536 (R=2 * NST=2 * 16 KB double-buffered sProd/sOut)
  static constexpr int SP_O    = 65536;        // 32,768 (WG0: 64K..80K, WG1: 80K..96K)
  static constexpr int WG_O    = 98304;        // 32,768 (resident Wg — zero per-iter reload!)
  static constexpr int WO_O    = 131072;       // 32,768 (resident Wo)
  static constexpr int WIN_O   = 163840;       // 65,536 (2-slot 32 KB streaming ring for Win)
  static constexpr int BAR_O   = 229376;       // 12 barriers (96 B, padded to 128 B)
  static constexpr int AF_O    = BAR_O + 128;  // 229,504: sOb (512) + sGb (256)
  static constexpr int SMEM    = AF_O + 768;   // 230,272 <= 232,448
  static constexpr int NTHR    = R * 128;
};
static_assert(LayTT16::SMEM <= 232448, "toutgTin90K16 shared memory");

struct ParamsTT16 {
  CUtensorMap mprod, mprodE, mp, mpE, mwo, mwg, mwin, ma, mb, maE, mbE;
  const float *bc, *bi;
  int L, bodyCols, bodyTiles, edgeTiles, tiles;
};

template <bool EDGE>
__global__ void __launch_bounds__(256, 1) toutgTin90K16(const __grid_constant__ ParamsTT16 p) {
#if LF_GIN90
  using namespace tr90;
  constexpr int R = LayTT16::R, NST = LayTT16::NST;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sWgAll = smem + LayTT16::WG_O;
  uint8_t* sWo    = smem + LayTT16::WO_O;
  uint8_t* sWin   = smem + LayTT16::WIN_O;
  uint64_t* fullP    = reinterpret_cast<uint64_t*>(smem + LayTT16::BAR_O);
  uint64_t* fullProd = fullP + R;              // R * NST = 4
  uint64_t* wBarG    = fullProd + R * NST;     // 1
  uint64_t* wBarO    = wBarG + 1;              // 1
  uint64_t* wInFull  = wBarO + 1;              // 2
  uint32_t* wDone    = reinterpret_cast<uint32_t*>(wInFull + 2); // 2 (8 B)
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  float* sOb   = reinterpret_cast<float*>(smem + LayTT16::AF_O);
  uint32_t* sGb = reinterpret_cast<uint32_t*>(smem + LayTT16::AF_O + 512);
  if (tid < tout90::C) {
    sOb[tid] = p.bc[tid];
  } else {
    if (tid < tout90::C + 64) {
      const int c = 2 * (tid - tout90::C);
      sGb[c / 2] = packH(0.5f * p.bi[c], 0.5f * p.bi[c + 1]);
    }
  }
  const int stride = (int)gridDim.x * R, first0 = (int)blockIdx.x, first = first0 + wg * (int)gridDim.x;
  const int maxIter = first0 < p.tiles ? (p.tiles - first0 + stride - 1) / stride : 0;
  const int nIter = first < p.tiles ? (p.tiles - first + stride - 1) / stride : 0;
  uint64_t polFirst, polLast;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(polFirst));
  asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(polLast));
  auto tma3Hint = [&](uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2, uint64_t pol) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6;\n"
                 :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
  };
  auto store3Hint = [&](const CUtensorMap* m, uint32_t src, int c0, int c1, int c2, uint64_t pol) {
    asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group.L2::cache_hint [%0, {%2, %3, %4}], [%1], %5;\n"
                 :: "l"(m), "r"(src), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
  };
  auto issueWin = [&](int pc, int sl) {
    const uint32_t dst = su(sWin) + (uint32_t)sl * LayTT16::WSLOT;
    barExpect(wInFull + sl, 32768);
    tma3Hint(dst,         &p.mwin, wInFull + sl, 0,  128 * pc, 0, polLast);
    tma3Hint(dst + 16384, &p.mwin, wInFull + sl, 64, 128 * pc, 0, polLast);
  };
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n prefetch.tensormap [%2];\n prefetch.tensormap [%3];\n prefetch.tensormap [%4];\n prefetch.tensormap [%5];\n prefetch.tensormap [%6];\n"
                 :: "l"(&p.mprod), "l"(&p.mprodE), "l"(&p.mp), "l"(&p.mpE), "l"(&p.mwo), "l"(&p.mwg), "l"(&p.mwin));
    for (int s = 0; s < R; ++s) barInit(fullP + s, 1);
    for (int s = 0; s < R * NST; ++s) barInit(fullProd + s, 1);
    barInit(wBarG, 1); barInit(wBarO, 1);
    for (int s = 0; s < 2; ++s) { barInit(wInFull + s, 1); wDone[s] = 0u; }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wBarG, 32768);
    tma3(su(sWgAll), &p.mwg, wBarG, 0, 0); tma3(su(sWgAll) + 16384, &p.mwg, wBarG, 64, 0);
    barExpect(wBarO, 32768);
    tma3(su(sWo), &p.mwo, wBarO, 0, 0); tma3(su(sWo) + 16384, &p.mwo, wBarO, 64, 0);
    if (maxIter > 0) {
      issueWin(0, 0);
      issueWin(1, 1);
    }
  }
  __syncthreads();
  const bool issuer = wiw == 0 && lane == 0;
  uint8_t* sP = smem + LayTT16::SP_O + wg * 16384;
  const uint32_t sPu = su(sP);

  auto load3 = [&](uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                 :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
  };
  auto store3 = [&](const CUtensorMap* m, uint32_t src, int c0, int c1, int c2) {
    asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                 :: "l"(m), "r"(src), "r"(c0), "r"(c1), "r"(c2) : "memory");
  };
  auto issueP = [&](int k) {
    const int t = first + k * stride;
    barExpect(fullP + wg, 16384);
    if constexpr (EDGE) {
      if (t >= p.bodyTiles) {
        const int j = (t - p.bodyTiles) * 4, i0 = p.bodyCols * 64;
        load3(sPu, &p.mpE, fullP + wg, 0, i0, j);
        load3(sPu + 8192u, &p.mpE, fullP + wg, 64, i0, j);
        return;
      }
    }
    const int j = t / p.bodyCols, i0 = (t % p.bodyCols) * 64;
    load3(sPu, &p.mp, fullP + wg, 0, j, i0);
    load3(sPu + 8192u, &p.mp, fullP + wg, 64, j, i0);
  };
  auto issueProd = [&](int k) {
    const int t = first + k * stride;
    const int ps = k & 1;
    const int bidx = wg * NST + ps;
    const uint32_t dst = su(smem + LayTT16::SPROD_O + bidx * 16384);
    barExpect(fullProd + bidx, 16384);
    if constexpr (EDGE) {
      if (t >= p.bodyTiles) {
        const int j = (t - p.bodyTiles) * 4, i0 = p.bodyCols * 64;
#pragma unroll
        for (int w = 0; w < 4; ++w) { tma3Hint(dst + w * 4096u, &p.mprodE, fullProd + bidx, i0, j + w, 0, polFirst); }
        return;
      }
    }
    const int j = t / p.bodyCols, i0 = (t % p.bodyCols) * 64;
    tma3Hint(dst, &p.mprod, fullProd + bidx, i0, j, 0, polFirst);
  };

  if (issuer && nIter > 0) {
    issueP(0);
    issueProd(0);
  }
  const uint64_t dwo = desc(su(sWo)), dwg = desc(su(sWgAll));
  const uint64_t dwin0 = desc(su(sWin)), dwin1 = desc(su(sWin) + LayTT16::WSLOT);
  const uint32_t wolo = (uint32_t)dwo, wohi = (uint32_t)(dwo >> 32);
  const uint32_t wglo = (uint32_t)dwg, wghi = (uint32_t)(dwg >> 32);
  const uint32_t winlo0 = (uint32_t)dwin0, winhi0 = (uint32_t)(dwin0 >> 32);
  const uint32_t winlo1 = (uint32_t)dwin1, winhi1 = (uint32_t)(dwin1 >> 32);

  const uint32_t totWinSteps = (uint32_t)(4 * maxIter);
  auto releaseAndRefill = [&](uint32_t step) {
    const int sl = (int)(step & 1u);
    barSync(1 + wg);
    if (issuer) {
      uint32_t prev;
      asm volatile("atom.acq_rel.cta.shared::cta.add.u32 %0, [%1], 1;\n" : "=r"(prev) : "r"(su(wDone + sl)) : "memory");
      if ((prev & 1u) == 1u && step + 2u < totWinSteps) {
        issueWin((int)((step + 2u) & 3u), sl);
      }
    }
  };

  for (int k = 0; k < maxIter; ++k) {
    const bool active = (k < nIter);
    const int ps = k & 1;
    const int bidx = wg * NST + ps;
    const uint32_t sYu = su(smem + LayTT16::SPROD_O + bidx * 16384);
    const int t = first + k * stride;
    const bool isEdge = EDGE && (t >= p.bodyTiles);
    const int j = isEdge ? ((t - p.bodyTiles) * 4) : (t / p.bodyCols);
    const int i0 = isEdge ? (p.bodyCols * 64) : ((t % p.bodyCols) * 64);

    if (!active) {
      const uint32_t st0 = (uint32_t)(4 * k);
#pragma unroll
      for (uint32_t d = 0; d < 4; ++d) {
        const uint32_t st = st0 + d;
        const int sl = (int)(st & 1u);
        barWait(wInFull + sl, (st >> 1) & 1u);
        releaseAndRefill(st);
      }
      continue;
    }

    uint32_t g16[32];
    uint32_t accAH[32];
    barWait(fullP + wg, k & 1);
    uint32_t af[KS][4];
    {
      const int m = lane >> 3, r8 = lane & 7;
      const uint32_t row = 16 * wiw + 8 * (m & 1) + r8;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const uint32_t chunk = 2 * (ks & 3) + (m >> 1);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(af[ks][0]), "=r"(af[ks][1]), "=r"(af[ks][2]), "=r"(af[ks][3])
                     : "r"(sPu + (ks >> 2) * 8192 + row * 128 + ((chunk ^ (row & 7)) << 4)) : "memory");
      }
      float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const float a0 = bflo(af[ks][0]), a1 = bfhi(af[ks][0]), a2 = bflo(af[ks][2]), a3 = bfhi(af[ks][2]);
        const float b0 = bflo(af[ks][1]), b1 = bfhi(af[ks][1]), b2 = bflo(af[ks][3]), b3 = bfhi(af[ks][3]);
        sa += (a0 + a1) + (a2 + a3); va = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, va))));
        sb += (b0 + b1) + (b2 + b3); vb = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, fmaf(b3, b3, vb))));
      }
      sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
      sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
      va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
      vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
      const float mA = sa * (1.f / tout90::C), mB = sb * (1.f / tout90::C);
      const float rA = rsqrtf(fmaxf(fmaf(-mA, mA, va * (1.f / tout90::C)), 0.f) + 1e-5f);
      const float rB = rsqrtf(fmaxf(fmaf(-mB, mB, vb * (1.f / tout90::C)), 0.f) + 1e-5f);
      const float mArA = -mA * rA, mBrB = -mB * rB;
      {
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          af[ks][0] = packH(fmaf(bflo(af[ks][0]), rA, mArA), fmaf(bfhi(af[ks][0]), rA, mArA));
          af[ks][1] = packH(fmaf(bflo(af[ks][1]), rB, mBrB), fmaf(bfhi(af[ks][1]), rB, mBrB));
          af[ks][2] = packH(fmaf(bflo(af[ks][2]), rA, mArA), fmaf(bfhi(af[ks][2]), rA, mArA));
          af[ks][3] = packH(fmaf(bflo(af[ks][3]), rB, mBrB), fmaf(bfhi(af[ks][3]), rB, mBrB));
          fenceR4(af[ks]);
        }
      }
    }
    if (k == 0) barWait(wBarG, 0);
    wgFence();
    chainRS128H(accAH, af, wglo, wghi);
    wgCommit();

    barWait(fullProd + bidx, (k >> 1) & 1);
    uint32_t fa[KS][4];
    {
      const int m = lane >> 3, r8 = lane & 7;
      if (isEdge) {
        const uint32_t baseE = sYu + wiw * 4096u + ((uint32_t)(m & 1) << 4);
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          const uint32_t ch = 16 * ks + 8 * (m >> 1) + r8;
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(fa[ks][0]), "=r"(fa[ks][1]), "=r"(fa[ks][2]), "=r"(fa[ks][3])
                       : "r"(baseE + ch * 32u) : "memory");
        }
      } else {
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          const uint32_t ch = 16 * ks + 8 * (m >> 1) + r8, chunk = 2 * wiw + (m & 1);
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(fa[ks][0]), "=r"(fa[ks][1]), "=r"(fa[ks][2]), "=r"(fa[ks][3])
                       : "r"(sYu + ch * 128 + ((chunk ^ (ch & 7)) << 4)) : "memory");
        }
      }
      if (issuer && k + 1 < nIter) {
        if (k > 0) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        issueProd(k + 1);
      }
      float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const float a0 = bflo(fa[ks][0]), a1 = bfhi(fa[ks][0]), a2 = bflo(fa[ks][2]), a3 = bfhi(fa[ks][2]);
        const float b0 = bflo(fa[ks][1]), b1 = bfhi(fa[ks][1]), b2 = bflo(fa[ks][3]), b3 = bfhi(fa[ks][3]);
        sa += (a0 + a1) + (a2 + a3); va = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, va))));
        sb += (b0 + b1) + (b2 + b3); vb = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, fmaf(b3, b3, vb))));
      }
      sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
      sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
      va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
      vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
      const float mA = sa * (1.f / tout90::C), mB = sb * (1.f / tout90::C);
      const float rA = rsqrtf(fmaxf(fmaf(-mA, mA, va * (1.f / tout90::C)), 0.f) + 1e-5f);
      const float rB = rsqrtf(fmaxf(fmaf(-mB, mB, vb * (1.f / tout90::C)), 0.f) + 1e-5f);
      const float mArA = -mA * rA, mBrB = -mB * rB;
      {
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          fa[ks][0] = packH(fmaf(bflo(fa[ks][0]), rA, mArA), fmaf(bfhi(fa[ks][0]), rA, mArA));
          fa[ks][1] = packH(fmaf(bflo(fa[ks][1]), rB, mBrB), fmaf(bfhi(fa[ks][1]), rB, mBrB));
          fa[ks][2] = packH(fmaf(bflo(fa[ks][2]), rA, mArA), fmaf(bfhi(fa[ks][2]), rA, mArA));
          fa[ks][3] = packH(fmaf(bflo(fa[ks][3]), rB, mBrB), fmaf(bfhi(fa[ks][3]), rB, mBrB));
          fenceR4(fa[ks]);
        }
      }
    }
    wgWait0();
    fenceU(accAH);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(af[ks]);
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      g16[2 * nb] = accAH[2 * nb];
      g16[2 * nb + 1] = accAH[2 * nb + 1];
    }
    if (k == 0) barWait(wBarO, 0);
    wgFence();
    chainRS128H(accAH, fa, wolo, wohi);
    wgCommit();
#pragma unroll
    for (int gi = 0; gi < 32; ++gi) {
      uint32_t h, t;
      asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(h) : "r"(g16[gi]), "r"(0x38003800u), "r"(sGb[4 * (gi >> 1) + q]));
      asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t) : "r"(h));
      asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(g16[gi]) : "r"(t), "r"(0x38003800u));
    }
    wgWait0();
    fenceU(accAH);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);

    float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int nb0 = 2 * ks, nb1 = nb0 + 1;
      const uint32_t mm = (uint32_t)lane >> 3, nbm = 2u * ks + (mm >> 1), row = 16u * wiw + 8u * (mm & 1u) + (lane & 7u);
      const uint32_t addr = sPu + (nbm >> 3) * 8192u + row * 128u + (((nbm & 7u) ^ (row & 7u)) << 4);
      uint32_t x0a, x0b, x1a, x1b;
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                   : "=r"(x0a), "=r"(x0b), "=r"(x1a), "=r"(x1b) : "r"(addr) : "memory");
      uint32_t n0, n1, n2, n3;
      const float2 o0 = *reinterpret_cast<const float2*>(sOb + 8 * nb0 + 2 * q), o1 = *reinterpret_cast<const float2*>(sOb + 8 * nb1 + 2 * q);
      const float2 g0a = __half22float2(*reinterpret_cast<const __half2*>(&g16[2 * nb0]));
      const float2 g0b = __half22float2(*reinterpret_cast<const __half2*>(&g16[2 * nb0 + 1]));
      const float2 g1a = __half22float2(*reinterpret_cast<const __half2*>(&g16[2 * nb1]));
      const float2 g1b = __half22float2(*reinterpret_cast<const __half2*>(&g16[2 * nb1 + 1]));
      const float2 a0a = __half22float2(*reinterpret_cast<const __half2*>(&accAH[2 * nb0]));
      const float2 a0b = __half22float2(*reinterpret_cast<const __half2*>(&accAH[2 * nb0 + 1]));
      const float2 a1a = __half22float2(*reinterpret_cast<const __half2*>(&accAH[2 * nb1]));
      const float2 a1b = __half22float2(*reinterpret_cast<const __half2*>(&accAH[2 * nb1 + 1]));
      n0 = packB(fmaf(a0a.x + o0.x, g0a.x, bflo(x0a)), fmaf(a0a.y + o0.y, g0a.y, bfhi(x0a)));
      n1 = packB(fmaf(a0b.x + o0.x, g0b.x, bflo(x0b)), fmaf(a0b.y + o0.y, g0b.y, bfhi(x0b)));
      n2 = packB(fmaf(a1a.x + o1.x, g1a.x, bflo(x1a)), fmaf(a1a.y + o1.y, g1a.y, bfhi(x1a)));
      n3 = packB(fmaf(a1b.x + o1.x, g1b.x, bflo(x1b)), fmaf(a1b.y + o1.y, g1b.y, bfhi(x1b)));
      asm volatile("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1,%2,%3,%4};\n"
                   :: "r"(addr), "r"(n0), "r"(n1), "r"(n2), "r"(n3) : "memory");
      fa[ks][0] = n0; fa[ks][1] = n1; fa[ks][2] = n2; fa[ks][3] = n3;
      const float a0 = bflo(n0), a1 = bfhi(n0), a2 = bflo(n2), a3 = bfhi(n2);
      const float b0 = bflo(n1), b1 = bfhi(n1), b2 = bflo(n3), b3 = bfhi(n3);
      sa += (a0 + a1) + (a2 + a3);
      sb += (b0 + b1) + (b2 + b3);
      va = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, va))));
      vb = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, fmaf(b3, b3, vb))));
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + wg);
    if (issuer) {
      if (isEdge) { store3Hint(&p.mpE, sPu, 0, i0, j, polFirst); store3Hint(&p.mpE, sPu + 8192u, 64, i0, j, polFirst); }
      else        { store3Hint(&p.mp,  sPu, 0, j, i0, polFirst); store3Hint(&p.mp,  sPu + 8192u, 64, j, i0, polFirst); }
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }

    sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
    sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
    const float mA = sa * (1.f / tout90::C), mB = sb * (1.f / tout90::C);
    va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
    vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
    const float rA = rsqrtf(fmaxf(fmaf(-mA, mA, va * (1.f / tout90::C)), 0.f) + 1e-5f);
    const float rB = rsqrtf(fmaxf(fmaf(-mB, mB, vb * (1.f / tout90::C)), 0.f) + 1e-5f);
    {
      const float mArA = fmaf(-mA, rA, 0.25f), mBrB = fmaf(-mB, rB, 0.25f);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        fa[ks][0] = packH(fmaf(bflo(fa[ks][0]), rA, mArA), fmaf(bfhi(fa[ks][0]), rA, mArA));
        fa[ks][1] = packH(fmaf(bflo(fa[ks][1]), rB, mBrB), fmaf(bfhi(fa[ks][1]), rB, mBrB));
        fa[ks][2] = packH(fmaf(bflo(fa[ks][2]), rA, mArA), fmaf(bfhi(fa[ks][2]), rA, mArA));
        fa[ks][3] = packH(fmaf(bflo(fa[ks][3]), rB, mBrB), fmaf(bfhi(fa[ks][3]), rB, mBrB));
        fenceR4(fa[ks]);
      }
    }
    const int colJ = j + (isEdge ? wiw : 0);
    const int iA = i0 + (isEdge ? 0 : 16 * wiw) + g, iB = iA + 8;
    // Live columns need zeros through the padded reduction dimension.
    // The maps clip stores at L in the other dimension.
    const float mkA = float(colJ < p.L && iA < p.L), mkB = float(colJ < p.L && iB < p.L);

    const uint32_t st0 = (uint32_t)(4 * k);
    auto packPiece = [&](auto tag, auto& acc) {
      constexpr int piece = decltype(tag)::value;
      constexpr int blk = piece / 2, off = (piece & 1) * 8;
      constexpr bool doStore = (piece & 1);
      fenceU(acc);
      const uint32_t mrow = lane & 7, mch = mrow >> 1;
      if constexpr (piece == 0) {
        if (issuer && k + 1 < nIter) {
          asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
          issueP(k + 1);
        }
      }
      if constexpr (piece == 2) {
        if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        barSync(1 + wg);
      }
      const uint32_t* gatesH = acc + 16;
      const uint32_t hmA = packH(0.5f * mkA, 0.5f * mkA), hmB = packH(0.5f * mkB, 0.5f * mkB);
      auto gate2h = [](uint32_t v, uint32_t gg, uint32_t hm) {
        uint32_t t, r;
        asm("{\n .reg .b32 h;\n mul.rn.f16x2 h, %1, %2;\n tanh.approx.f16x2 %0, h;\n}\n" : "=r"(t) : "r"(gg), "r"(0x38003800u));
        asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(t) : "r"(t), "r"(hm));
        asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(v), "r"(t));
        return r;
      };
#pragma unroll
      for (int n4 = 0; n4 < 8; n4 += 4) {
        uint32_t hA[4], hB[4], pA[4], pB[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          const int nb = n4 + m;
          hA[m] = (mkA != 0.f) ? gate2h(acc[2 * nb],     gatesH[2 * nb],     hmA) : 0u;
          hB[m] = (mkB != 0.f) ? gate2h(acc[2 * nb + 1], gatesH[2 * nb + 1], hmB) : 0u;
        }
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          uint32_t a16, b16;
          asm("prmt.b32 %0, %1, %2, 0x7610;" : "=r"(a16) : "r"(hA[m]), "r"(hA[m ^ 1]));
          asm("prmt.b32 %0, %1, %2, 0x7610;" : "=r"(b16) : "r"(hB[m]), "r"(hB[m ^ 1]));
          const float2 fa2 = __half22float2(*reinterpret_cast<const __half2*>(&a16));
          const float2 fb2 = __half22float2(*reinterpret_cast<const __half2*>(&b16));
            pA[m] = packB(fa2.x, fa2.y);
            pB[m] = packB(fb2.x, fb2.y);
        }
        const uint32_t chLoc = (4u * (uint32_t)(lane >> 3) + mch) ^ (4u * (mrow & 1));
        const uint32_t ch = 4u * (uint32_t)(off + n4) + chLoc;
        const uint32_t rowBase = sYu + ((mrow & 1) ? 8192u : 0u) + ch * 128u;
        const uint32_t colA = (2u * wiw) ^ (isEdge ? 0u : (chLoc & 7u));
        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(rowBase + 16u * colA), "r"(pA[0]), "r"(pA[1]), "r"(pA[2]), "r"(pA[3]) : "memory");
        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(rowBase + 16u * (colA ^ 1u)), "r"(pB[0]), "r"(pB[1]), "r"(pB[2]), "r"(pB[3]) : "memory");
      }
      if constexpr (doStore) {
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        barSync(1 + wg);
        if (issuer) {
          store3(isEdge ? &p.maE : &p.ma, sYu, i0, j, 64 * blk);
          store3(isEdge ? &p.mbE : &p.mb, sYu + 8192u, i0, j, 64 * blk);
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        }
      }
    };

    uint32_t accBH[32];
    barWait(wInFull + 0, (st0 >> 1) & 1u);
    wgFence();
    chainRS128H(accAH, fa, winlo0, winhi0); wgCommit();
    barWait(wInFull + 1, ((st0 + 1u) >> 1) & 1u);
    wgFence();
    chainRS128H(accBH, fa, winlo1, winhi1); wgCommit();
    wgWait1();
    releaseAndRefill(st0 + 0u);
    packPiece(std::integral_constant<int, 0>{}, accAH);
    barWait(wInFull + 0, ((st0 + 2u) >> 1) & 1u);
    wgFence();
    chainRS128H(accAH, fa, winlo0, winhi0); wgCommit();
    wgWait1();
    releaseAndRefill(st0 + 1u);
    packPiece(std::integral_constant<int, 1>{}, accBH);
    barWait(wInFull + 1, ((st0 + 3u) >> 1) & 1u);
    wgFence();
    chainRS128H(accBH, fa, winlo1, winhi1); wgCommit();
    wgWait1();
    releaseAndRefill(st0 + 2u);
    packPiece(std::integral_constant<int, 2>{}, accAH);
    wgWait0();
    releaseAndRefill(st0 + 3u);
    packPiece(std::integral_constant<int, 3>{}, accBH);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
#endif
}

inline void runGatedTin16(FuseTin& f, const __nv_bfloat16* prodT, float* pair, int L, int Lp) {
  const uint64_t plane = (uint64_t)Lp * Lp;
  const bool useEdge = (L % 64) >= 1 && (L % 64) <= 16;
  ParamsTT16 p{};
  p.mprod  = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prodT, { (uint64_t)L, (uint64_t)L, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 },
                        { 64, 1, 128 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mprodE = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prodT, { (uint64_t)L, (uint64_t)L, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 },
                        { 16, 1, 128 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  p.mp     = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)L, (uint64_t)L }, { (uint64_t)C * 2, (uint64_t)L * C * 2 },
                        { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
  const uint64_t fast = C * 2, slow = fast * (uint64_t)L;
  p.mpE    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)L, (uint64_t)L }, { slow, fast },
                        { 64, 16, 4 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwo    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, f.fo.w, { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 },
                        { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwg    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, f.fg.w, { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 },
                        { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwin   = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, f.packedWin, { (uint64_t)C, 512, 1 }, { (uint64_t)C * 2, (uint64_t)512 * C * 2 },
                        { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  const uint64_t pitch = f.pitch;
  p.ma     = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, f.a16, { (uint64_t)Lp, (uint64_t)L, (uint64_t)C }, { pitch * 2, pitch * Lp * 2 },
                        { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mb     = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, f.b16, { (uint64_t)Lp, (uint64_t)L, (uint64_t)C }, { pitch * 2, pitch * Lp * 2 },
                        { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.maE    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, f.a16, { (uint64_t)Lp, (uint64_t)L, (uint64_t)C }, { pitch * 2, pitch * Lp * 2 },
                        { 16, 4, 64 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  p.mbE    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, f.b16, { (uint64_t)Lp, (uint64_t)L, (uint64_t)C }, { pitch * 2, pitch * Lp * 2 },
                        { 16, 4, 64 }, CU_TENSOR_MAP_SWIZZLE_NONE);

  p.bc = f.fo.bias; p.bi = f.fg.bias;
  p.L = L;
  p.bodyCols = useEdge ? (L / 64) : ((Lp + 63) / 64);
  p.bodyTiles = L * p.bodyCols;
  p.edgeTiles = useEdge ? ((L + 3) / 4) : 0;
  p.tiles = p.bodyTiles + p.edgeTiles;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  const unsigned grid = (unsigned)std::min((p.tiles + LayTT16::R - 1) / LayTT16::R, sms);

  auto launch = [&](auto edge) {
    auto kernel = toutgTin90K16<decltype(edge)::value>;
    static LF_TLS bool ready = false;
    if (!ready) {
      smemAttrNamed(kernel, LayTT16::SMEM, "tout90::toutgTin90K16");
      ready = true;
    }
    kernel<<<grid, LayTT16::NTHR, LayTT16::SMEM, STREAM>>>(p);
  };
  if (useEdge) launch(std::true_type{});
  else launch(std::false_type{});
  f.done = true;
}
}  // namespace tout90
