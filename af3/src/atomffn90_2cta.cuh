// atomffn90_2cta.cuh - 2-CTA/SM Hopper (sm_90a) FP16 atom QKV kernel (NA=64, HACC=true, 100% bit-exact with atomQkv90LnTK).
// Included inside namespace affn90 by atomffn90ln.cuh after atomffn90t.cuh.
#pragma once
#include "kshard.h"

#if !defined(LF_AF3_MAIN_TU)
#if LF_TRI90
template <int SD>
AFT_DEVI void mmaSST64h(uint32_t (&d)[16], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, 0, 1, 1, 0, 0;\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),
        "=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15])
      : "l"(da), "l"(db));
  } else {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, 1, 1, 1, 0, 0;\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
        "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15])
      : "l"(da), "l"(db));
  }
}

template <int N>
AFT_DEVI float4 sel2F4(const float4 (&a)[N], int c) {
  if constexpr (N == 1) return a[0];
  else if constexpr (N == 2) return (c == 0) ? a[0] : a[1];
  else return a[c];
}
template <int N>
AFT_DEVI uint2 sel2U2(const uint2 (&a)[N], int c) {
  if constexpr (N == 1) return a[0];
  else if constexpr (N == 2) return (c == 0) ? a[0] : a[1];
  else return a[c];
}
#endif

// 2-CTA/SM exact FP16 atom QKV (NA=64, 512 thr, REG<=64 STACK=0, 96.25 KiB SMEM):
// Each WG stages one 16 KiB K-half ([128 n][64 k] f16) at a time into its own sW[wg] slot,
// then reuses sW[wg] as two 8 KiB SWIZZLE_128B output halves -> ZERO __syncthreads() after prologue!
struct Qkv2Lay64 {
  static constexpr int NA = 64;
  static constexpr int XS = NA * 128;                 // 8,192 B per 64-k slab
  static constexpr int W_HALF_B = 16384;              // 16,384 B: [128 n][64 k] f16
  static constexpr int O_XK = 2 * XS;                 // 16,384 B
  static constexpr int O_W  = 4 * XS;                 // 32,768 B
  static constexpr int O_BARS = O_W + 4 * W_HALF_B;   // 98,304 B
  static constexpr int SMEM = O_BARS + 256;           // 98,560 B (2 CTAs/SM = 197,120 <= 232,448)
  static_assert(2 * SMEM <= 232448, "atomQkv90Ln2K<64> fits 2 CTAs/SM");
};

template <bool PRE_NORMED, bool FULL, bool S5, bool C16, bool OUT8 = false>
__global__ void __launch_bounds__(512, 2) atomQkv90Ln2K(const __grid_constant__ QkvLnParams p)
#if LF_OWN(3)
{
#if LF_TRI90
  static_assert(!S5 || !PRE_NORMED, "atomQkv90Ln2K S5 requires !PRE_NORMED");
  static_assert(!C16 || S5, "atomQkv90Ln2K C16 requires S5");
  using L = Qkv2Lay64;
  constexpr int NA = L::NA, XS = L::XS, RW = NA / 16; // RW = 4
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sXq = smem;
  uint8_t* sXk = smem + L::O_XK;
  uint8_t* sW  = smem + L::O_W;
  uint64_t* full0 = reinterpret_cast<uint64_t*>(smem + L::O_BARS);
  uint64_t* full1 = full0 + 4;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wg = __shfl_sync(~0u, tid >> 7, 0);
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n" :: "l"(&p.tm_w));
#pragma unroll
    for (int s = 0; s < 4; ++s) { barInit(full0 + s, 1); barInit(full1 + s, 1); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint32_t st = su(sW + s * L::W_HALF_B);
      barExpect(full0 + s, L::W_HALF_B);
      tma3(st, &p.tm_w, full0 + s, 0, 0, s);
    }
  }
  const int a0 = (S5 ? (int)blockIdx.x : atomTileIdx5(p.A, p.q1)) * NA;
  const uint32_t slab = (uint32_t)(lane >> 4), col8 = (uint32_t)(lane & 15);
  const uint32_t gran = col8 >> 1, sub = (col8 & 1u) << 3;

  if constexpr (PRE_NORMED) {
    PDL_WAIT();
    PDL_TRIGGER();
    uint2 xqR[RW], xkR[RW];
#pragma unroll
    for (int r = 0; r < RW; ++r) {
      const int row = a0 + warp * RW + r;
      if (FULL || row < p.A) {
        xqR[r] = __ldg(reinterpret_cast<const uint2*>(p.xqIn + (size_t)row * 128) + lane);
        xkR[r] = __ldg(reinterpret_cast<const uint2*>(p.xkIn + (size_t)row * 128) + lane);
      } else {
        xqR[r] = make_uint2(0u, 0u); xkR[r] = make_uint2(0u, 0u);
      }
    }
#pragma unroll
    for (int r = 0; r < RW; ++r) {
      const int srow = warp * RW + r;
      const uint32_t off = slab * (uint32_t)XS + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
      *reinterpret_cast<uint2*>(sXq + off) = xqR[r];
      *reinterpret_cast<uint2*>(sXk + off) = xkR[r];
    }
  } else if constexpr (S5) {
    constexpr int NC = 2;
    const int idx0 = a0 + warp * RW;
    const int pos0 = idx0 / 5;
    const int rem0 = idx0 - pos0 * 5;
    const int Q = p.q1;
    float4 qs5[C16 ? 1 : NC], qh5[C16 ? 1 : NC], ks5[C16 ? 1 : NC], kh5[C16 ? 1 : NC];
    uint2 qs5h[C16 ? NC : 1], qh5b[C16 ? NC : 1], ks5h[C16 ? NC : 1], kh5b[C16 ? NC : 1];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
      const int pr = pos0 + c;
      if constexpr (C16) {
        if (pr < Q) {
          qs5h[c] = __ldca(reinterpret_cast<const uint2*>(p.qScale16 + (size_t)pr * 128) + lane);
          qh5b[c] = __ldca(reinterpret_cast<const uint2*>(p.qShift16 + (size_t)pr * 128) + lane);
          ks5h[c] = __ldca(reinterpret_cast<const uint2*>(p.kScale16 + (size_t)pr * 128) + lane);
          kh5b[c] = __ldca(reinterpret_cast<const uint2*>(p.kShift16 + (size_t)pr * 128) + lane);
        } else {
          qs5h[c] = qh5b[c] = ks5h[c] = kh5b[c] = make_uint2(0u, 0u);
        }
      } else {
        if (pr < Q) {
          qs5[c] = __ldca(reinterpret_cast<const float4*>(p.qScale + (size_t)pr * 128) + lane);
          qh5[c] = __ldca(reinterpret_cast<const float4*>(p.qShift + (size_t)pr * 128) + lane);
          ks5[c] = __ldca(reinterpret_cast<const float4*>(p.kScale + (size_t)pr * 128) + lane);
          kh5[c] = __ldca(reinterpret_cast<const float4*>(p.kShift + (size_t)pr * 128) + lane);
        } else {
          qs5[c] = qh5[c] = ks5[c] = kh5[c] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
      }
    }
    PDL_WAIT();
    PDL_TRIGGER();
    float4 vR[RW];
#pragma unroll
    for (int r = 0; r < RW; ++r) {
      if (FULL || (idx0 + r) < p.A) {
        const int d = (rem0 + r >= 5) ? 1 : 0, smp = (rem0 + r) - 5 * d;
        const int row = smp * Q + pos0 + d;
        if constexpr (C16) {
          vR[r] = p.actIn16 ? bf2f4(reinterpret_cast<const uint2*>(p.actBf16 + (size_t)row * 128)[lane])
                            : reinterpret_cast<const float4*>(p.act + (size_t)row * 128)[lane];
        } else {
          vR[r] = reinterpret_cast<const float4*>(p.act + (size_t)row * 128)[lane];
        }
      } else {
        vR[r] = make_float4(0.f, 0.f, 0.f, 0.f);
      }
    }
#pragma unroll
    for (int r = 0; r < RW; ++r) {
      const int srow = warp * RW + r;
      uint2 hq = make_uint2(0u, 0u), hk = make_uint2(0u, 0u);
      if (FULL || (idx0 + r) < p.A) {
        const float4 v = vR[r];
        const int c = (rem0 + r >= 5) ? 1 : 0;
        float sum = (v.x + v.y) + (v.z + v.w);
        float ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w)));
#pragma unroll
        for (int o = 16; o; o >>= 1) { sum += __shfl_xor_sync(~0u, sum, o); ss += __shfl_xor_sync(~0u, ss, o); }
        const float mean = sum * (1.f / 128.f);
        const float inv = rsqrtf(fmaxf(fmaf(-mean, mean, ss * (1.f / 128.f)), 0.f) + p.eps);
        const float mi = -mean * inv;
        const float n0 = fmaf(v.x, inv, mi), n1 = fmaf(v.y, inv, mi), n2 = fmaf(v.z, inv, mi), n3 = fmaf(v.w, inv, mi);
        float4 qs, qh, ks, kh;
        if constexpr (C16) {
          qs = u2f4(sel2U2<NC>(qs5h, c)); qh = bf2f4(sel2U2<NC>(qh5b, c));
          ks = u2f4(sel2U2<NC>(ks5h, c)); kh = bf2f4(sel2U2<NC>(kh5b, c));
        } else {
          qs = sel2F4<NC>(qs5, c); qh = sel2F4<NC>(qh5, c);
          ks = sel2F4<NC>(ks5, c); kh = sel2F4<NC>(kh5, c);
        }
        hq = make_uint2(pack2h(fmaf(qs.x, n0, qh.x), fmaf(qs.y, n1, qh.y)),
                        pack2h(fmaf(qs.z, n2, qh.z), fmaf(qs.w, n3, qh.w)));
        hk = make_uint2(pack2h(fmaf(ks.x, n0, kh.x), fmaf(ks.y, n1, kh.y)),
                        pack2h(fmaf(ks.z, n2, kh.z), fmaf(ks.w, n3, kh.w)));
      }
      const uint32_t off = slab * (uint32_t)XS + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
      *reinterpret_cast<uint2*>(sXq + off) = hq;
      *reinterpret_cast<uint2*>(sXk + off) = hk;
    }
  } else {
    PDL_WAIT();
    PDL_TRIGGER();
    const int Q = p.q1;
#pragma unroll
    for (int r = 0; r < RW; ++r) {
      const int srow = warp * RW + r, row = a0 + srow;
      uint2 hq = make_uint2(0u, 0u), hk = make_uint2(0u, 0u);
      if (FULL || row < p.A) {
        const int pr = fastMod(row, Q, p.invQ);
        const float4 v = reinterpret_cast<const float4*>(p.act + (size_t)row * 128)[lane];
        const float4 qs = __ldca(reinterpret_cast<const float4*>(p.qScale + (size_t)pr * 128) + lane);
        const float4 qh = __ldca(reinterpret_cast<const float4*>(p.qShift + (size_t)pr * 128) + lane);
        const float4 ks = __ldca(reinterpret_cast<const float4*>(p.kScale + (size_t)pr * 128) + lane);
        const float4 kh = __ldca(reinterpret_cast<const float4*>(p.kShift + (size_t)pr * 128) + lane);
        float sum = (v.x + v.y) + (v.z + v.w);
        float ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w)));
#pragma unroll
        for (int o = 16; o; o >>= 1) { sum += __shfl_xor_sync(~0u, sum, o); ss += __shfl_xor_sync(~0u, ss, o); }
        const float mean = sum * (1.f / 128.f);
        const float inv = rsqrtf(fmaxf(fmaf(-mean, mean, ss * (1.f / 128.f)), 0.f) + p.eps);
        const float mi = -mean * inv;
        const float n0 = fmaf(v.x, inv, mi), n1 = fmaf(v.y, inv, mi), n2 = fmaf(v.z, inv, mi), n3 = fmaf(v.w, inv, mi);
        hq = make_uint2(pack2h(fmaf(qs.x, n0, qh.x), fmaf(qs.y, n1, qh.y)),
                        pack2h(fmaf(qs.z, n2, qh.z), fmaf(qs.w, n3, qh.w)));
        hk = make_uint2(pack2h(fmaf(ks.x, n0, kh.x), fmaf(ks.y, n1, kh.y)),
                        pack2h(fmaf(ks.z, n2, kh.z), fmaf(ks.w, n3, kh.w)));
      }
      const uint32_t off = slab * (uint32_t)XS + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
      *reinterpret_cast<uint2*>(sXq + off) = hq;
      *reinterpret_cast<uint2*>(sXk + off) = hk;
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();

  barWait(full0 + wg, 0);
  const uint32_t sX_u = su(wg < 2 ? sXq : sXk);
  const uint32_t st = su(sW + wg * L::W_HALF_B);
  const uint64_t dSt = desc128(st), dSx = desc128(sX_u);
  const int w4 = warp & 3, mi = lane >> 3, mj = lane & 7;
  uint32_t acc0H[16], acc1H[16];
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
  mmaSST64h<0>(acc0H, dSt + 0u,        dSx + 0u);
  mmaSST64h<0>(acc1H, dSt + 512u + 0u, dSx + 0u);
  mmaSST64h<1>(acc0H, dSt + 2u,        dSx + 2u);
  mmaSST64h<1>(acc1H, dSt + 512u + 2u, dSx + 2u);
  mmaSST64h<1>(acc0H, dSt + 4u,        dSx + 4u);
  mmaSST64h<1>(acc1H, dSt + 512u + 4u, dSx + 4u);
  mmaSST64h<1>(acc0H, dSt + 6u,        dSx + 6u);
  mmaSST64h<1>(acc1H, dSt + 512u + 6u, dSx + 6u);
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(2 + wg) : "memory");
  if (w4 == 0 && lane == 0) {
    barExpect(full1 + wg, L::W_HALF_B);
    tma3(st, &p.tm_w, full1 + wg, 64, 0, wg);
  }
  barWait(full1 + wg, 0);
  fenceR(acc0H); fenceR(acc1H);
  const uint64_t dSx1 = dSx + 512u;
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
  mmaSST64h<1>(acc0H, dSt + 0u,        dSx1 + 0u);
  mmaSST64h<1>(acc1H, dSt + 512u + 0u, dSx1 + 0u);
  mmaSST64h<1>(acc0H, dSt + 2u,        dSx1 + 2u);
  mmaSST64h<1>(acc1H, dSt + 512u + 2u, dSx1 + 2u);
  mmaSST64h<1>(acc0H, dSt + 4u,        dSx1 + 4u);
  mmaSST64h<1>(acc1H, dSt + 512u + 4u, dSx1 + 4u);
  mmaSST64h<1>(acc0H, dSt + 6u,        dSx1 + 6u);
  mmaSST64h<1>(acc1H, dSt + 512u + 6u, dSx1 + 6u);
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  fenceR(acc0H); fenceR(acc1H);

  // Reuse WG's own 16 KiB sW[wg] slice as two 8 KiB SWIZZLE_128B output halves: WG-local barrier only!
  asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(2 + wg) : "memory");
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int c0 = 2 * j;
    const int atom = 8 * (c0 + (mi >> 1)) + mj;
    const int g16 = (2 * w4 + (mi & 1)) ^ (atom & 7);
    const uint32_t off = (uint32_t)(atom * 128 + (g16 << 4));
    stmT4(st + off,         acc0H[2 * c0 + 0], acc0H[2 * c0 + 1], acc0H[2 * c0 + 2], acc0H[2 * c0 + 3]);
    stmT4(st + 8192u + off, acc1H[2 * c0 + 0], acc1H[2 * c0 + 1], acc1H[2 * c0 + 2], acc1H[2 * c0 + 3]);
  }
  asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(2 + wg) : "memory");
  const uint8_t* sO = sW + wg * L::W_HALF_B;
  half* dstBase = (wg < 2) ? p.qg : p.kv;
  const int colOff = (wg & 1) * 128;
  auto epRow = [&](int srow) {
    const int idx = a0 + srow;
    if constexpr (!S5) return idx;
    const int pos = idx / 5, smp = idx - pos * 5;
    return smp * p.q1 + pos;
  };
#if LF_ATOM_ATT_E8 && defined(LF_ATOM90_TU)
  if constexpr (OUT8) {
    const int col = (lane & 15) * 8;
#pragma unroll 2
    for (int j = 0; j < NA / 8; ++j) {
      const int srow = w4 * (NA / 4) + 2 * j + (lane >> 4);
      if (a0 + srow >= p.A) continue;
      const int off = (col >> 6) * 8192 + srow * 128 + (((lane & 7) ^ (srow & 7)) << 4);
      uint4 v = *reinterpret_cast<const uint4*>(sO + off);
      atomatt90::bytes::storeHalf<S5>(p, wg, a0 + srow, col, v);
    }
    return;
  }
#endif
  if (FULL || (a0 + NA <= p.A && (((uintptr_t)dstBase & 15) == 0))) {
    const int halfSide = (lane & 15) >> 3;
    const int gCol = lane & 7;
    const int col8 = (lane & 15) * 8;
    const int sub16 = lane >> 4;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int srow = w4 * 16 + 2 * j + sub16;
      const uint32_t off = (uint32_t)(halfSide * 8192 + srow * 128 + ((gCol ^ (srow & 7)) << 4));
      const int row = epRow(srow);
      *reinterpret_cast<uint4*>(dstBase + (size_t)row * 256 + colOff + col8) =
          *reinterpret_cast<const uint4*>(sO + off);
    }
  } else {
    const int halfSide = lane >> 4;
    const int gCol = (lane >> 1) & 7;
    const int sub8 = (lane & 1) << 3;
#pragma unroll 4
    for (int r = 0; r < 16; ++r) {
      const int srow = w4 * 16 + r;
      if (a0 + srow < p.A) {
        const uint32_t off = (uint32_t)(halfSide * 8192 + srow * 128 + ((gCol ^ (srow & 7)) << 4) + sub8);
        const int row = epRow(srow);
        reinterpret_cast<uint2*>(dstBase + (size_t)row * 256 + colOff)[lane] =
            *reinterpret_cast<const uint2*>(sO + off);
      }
    }
  }
#else
  if (threadIdx.x == 0) __trap();
#endif
}
#else
;
#endif
#endif // !LF_AF3_MAIN_TU
