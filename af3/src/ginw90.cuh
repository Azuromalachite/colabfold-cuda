// ginw90.cuh - Hopper (sm_90a) wide-pair grid-attention input projection (C = 384, 512; NQ = 4*C):
// OpenDDE (C=384, heads=12, D=32), OpenDDE-v2 (C=512, heads=8, D=64), IntelliFold-2 (C=512, heads=8, D=64).
// Fuses bf16 LayerNorm (row or transposed column) + e4m3 wgmma Q/K/V/G projection + gate bias + pair bias layout
// into one persistent TMA+wgmma kernel, optionally writing K8/Q8/G8 directly into flash90's gated e4m3 path.
// Controls: AF3_GINW90=0 disables; AF3_GINW90_Q8=0 writes f16 Q/K/V/G instead of e4m3 Q/K/G + f16 V.
#pragma once

namespace ginw90 {

constexpr int BM = 128, BN = 128, BK = 128;
constexpr int NCWG = 2, NTHR = 128 * (NCWG + 1);
constexpr int NSLOT = 6, SLOT_BYTES = BN * BK;          // 6 x 16 KB = 96 KB weight ring
constexpr int STG_BUF = 8192, STG_N = 3;                // 3-deep 8 KB staging ring per compute WG (48 KB total)
constexpr int STAGE_BYTES = NCWG * STG_N * STG_BUF;
constexpr int MAX_HEADS = 16;

template <int C> __host__ __device__ constexpr int smemBytes() {
  return BM * C + NSLOT * SLOT_BYTES + STAGE_BYTES + 2 * C * 4 + 256;
}
static_assert(smemBytes<384>() <= 232448 && smemBytes<512>() <= 232448, "ginw90 shared memory");

struct Params {
  CUtensorMap tm_w;
  CUtensorMap tm_o;
  CUtensorMap tm_o8;
  const __nv_bfloat16* pair;
  const float* gamma;
  const float* beta;
  const float* qb;
  half* bias;
  const unsigned* mxQBits;
  const unsigned* mxBBits;
  float qScaleLog2e;
  size_t q0, rows, wRows;
  int n, heads, stride, tiles;
  bool tr, swap;
};

#define GW90_DEVI __device__ __forceinline__
GW90_DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
GW90_DEVI uint32_t swz128(uint32_t r, uint32_t cb) { return r * 128u + (cb ^ ((r & 7u) << 4)); }
GW90_DEVI uint64_t smem_desc128(uint32_t s) { return ((uint64_t)(s >> 4) & 0x3fffULL) | (64ULL << 32) | (1ULL << 62); }
GW90_DEVI float bflo(uint32_t u) { return __uint_as_float(u << 16); }
GW90_DEVI float bfhi(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }
GW90_DEVI uint32_t pack_h2(float a, float b) { __half2 h = __floats2half2_rn(a, b); return *reinterpret_cast<uint32_t*>(&h); }
GW90_DEVI float scaleOf(const unsigned* bits) {
  float mx = __uint_as_float(__ldg(bits));
  return mx > 0.f ? exp2f(floorf(log2f(448.f / mx))) : 1.f;
}
GW90_DEVI float2 lds64f(uint32_t a) {
  float2 v;
  asm volatile("ld.shared.v2.f32 {%0,%1}, [%2];\n" : "=f"(v.x), "=f"(v.y) : "r"(a));
  return v;
}

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
GW90_DEVI uint32_t cvt_e4x2(float a, float b) {
  uint16_t e;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(e) : "f"(b), "f"(a));
  return (uint32_t)e;
}
GW90_DEVI void mbar_init(uint64_t* b, int cnt) { asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" :: "r"(smem_u32(b)), "r"(cnt) : "memory"); }
GW90_DEVI void fence_barrier_init() { asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
GW90_DEVI void mbar_expect(uint64_t* b, uint32_t nb) { asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;\n" :: "r"(smem_u32(b)), "r"(nb) : "memory"); }
GW90_DEVI void mbar_arrive(uint64_t* b) { asm volatile("mbarrier.arrive.shared.b64 _, [%0];\n" :: "r"(smem_u32(b)) : "memory"); }
GW90_DEVI void mbar_wait(uint64_t* b, uint32_t ph) {
  uint32_t a = smem_u32(b);
  asm volatile("{\n.reg .pred p;\nL_WAIT:\nmbarrier.try_wait.parity.shared.b64 p, [%0], %1, 10000000;\n@!p bra L_WAIT;\n}\n" :: "r"(a), "r"(ph) : "memory");
}
GW90_DEVI void named_bar_sync(int id, int cnt) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(cnt) : "memory"); }
GW90_DEVI void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
GW90_DEVI void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
GW90_DEVI void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
GW90_DEVI void wgmma_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
GW90_DEVI void wgmma_wait1() { asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); }
template <int N> GW90_DEVI void setmaxnreg_dec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(N)); }
template <int N> GW90_DEVI void setmaxnreg_inc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(N)); }
GW90_DEVI void prefetch_map(const CUtensorMap* tm) { asm volatile("prefetch.tensormap [%0];\n" :: "l"(tm)); }
GW90_DEVI void tma_load_3d(void* dst, const CUtensorMap* tm, uint64_t* bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(smem_u32(dst)), "l"(tm), "r"(smem_u32(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
GW90_DEVI void tma_store_3d(const CUtensorMap* tm, const void* src, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group [%0, {%2, %3, %4}], [%1];\n"
               :: "l"(tm), "r"(smem_u32(src)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
GW90_DEVI void tma_commit() { asm volatile("cp.async.bulk.commit_group;\n" ::: "memory"); }
GW90_DEVI void tma_wait_read1() { asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory"); }
GW90_DEVI void tma_wait_all() { asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); }
GW90_DEVI void stsm_x4(uint32_t a, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
template <int N> GW90_DEVI void fence_regs(float (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}

template <int OA, int OB, int SD>
GW90_DEVI void mma128s8(float (&d)[64], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  asm volatile(
    "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %64, %68;\nadd.u32 lb, %66, %69;\n"
    "mov.b64 da, {la, %65};\nmov.b64 db, {lb, %67};\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, da, db, %70, 1, 1;\n}\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
      "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63])
    : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OA >> 4), "n"(OB >> 4), "n"(SD));
}
template <int FIRST>
GW90_DEVI void chunk128s8(float (&acc)[64], uint64_t da, uint64_t db) {
  const uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32);
  const uint32_t blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
  mma128s8<0,  0,  FIRST ? 0 : 1>(acc, alo, ahi, blo, bhi);
  mma128s8<32, 32, 1>(acc, alo, ahi, blo, bhi);
  mma128s8<64, 64, 1>(acc, alo, ahi, blo, bhi);
  mma128s8<96, 96, 1>(acc, alo, ahi, blo, bhi);
}
#endif

template <int C, bool K8Q8>
__global__ void __launch_bounds__(NTHR, 1) ginw90K(const __grid_constant__ Params p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int KC = C / 128;          // 3 (C=384) or 4 (C=512)
  constexpr int NQ = 4 * C;            // 1536 or 2048
  constexpr int NB = NQ / 128;         // 12 or 16
  constexpr int Q_NB = NB / 4;         // 3 or 4
  constexpr int E_PER_LANE = C / 32;   // 12 or 16
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX = smem;                                     // 48/64 KB: KC slabs of [128 rows][128 ch] e4m3
  uint8_t* sW = sX + BM * C;                              // 6 x 16 KB = 96 KB weight ring
  uint8_t* sStage = sW + NSLOT * SLOT_BYTES;              // 2 x 3 x 8 KB = 48 KB staging ring
  float* sG = reinterpret_cast<float*>(sStage + STAGE_BYTES);
  float* sB = sG + C;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sB + C);
  uint64_t *wFull = bars, *wEmpty = bars + NSLOT;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int nIter = (p.tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
  for (int i = tid; i < C; i += NTHR) { sG[i] = 16.f * p.gamma[i]; sB[i] = 16.f * p.beta[i]; }
  if (tid == 0) {
    for (int s = 0; s < NSLOT; ++s) { mbar_init(wFull + s, 1); mbar_init(wEmpty + s, 4 * NCWG); }
    fence_barrier_init();
    prefetch_map(&p.tm_w); prefetch_map(&p.tm_o);
    if constexpr (K8Q8) prefetch_map(&p.tm_o8);
  }
  __syncthreads();

  if (wg == 0) {
    setmaxnreg_dec<24>();
    if (warp == 0 && lane == 0) {
      uint32_t w = 0;
      for (int t = 0; t < nIter; ++t) {
        const size_t row0 = ((size_t)blockIdx.x + (size_t)t * gridDim.x) * BM;
        const int b0 = row0 < p.wRows ? 0 : NB, b1 = p.bias ? NB + 1 : NB;
        for (int b = b0; b < b1; ++b) {
#pragma unroll
          for (int kc = 0; kc < KC; ++kc, ++w) {
            const int s = w % NSLOT; const uint32_t u = w / NSLOT;
            if (u > 0) { mbar_wait(wEmpty + s, (u - 1) & 1); }
            mbar_expect(wFull + s, SLOT_BYTES);
            tma_load_3d(sW + s * SLOT_BYTES, &p.tm_w, wFull + s, 128 * kc, 128 * b, 0);
          }
        }
      }
    }
    __syncwarp();
    return;
  }

  setmaxnreg_inc<240>();
  const int cw = wg - 1, wiw = warp & 3, g = lane >> 2, q = lane & 3;
  const uint32_t sX_u = smem_u32(sX), sW_u = smem_u32(sW);
  const int bar = 1 + cw;
  const bool elect = wiw == 0 && lane == 0;
  const unsigned n = (unsigned)p.n;
  const float scQ = scaleOf(p.mxQBits), inv = 1.f / (16.f * scQ);
  const float invQ = inv * (p.qScaleLog2e * 0.25f), invK = inv * 4.f, invG = inv * 16.f;
  const float invB = p.bias ? (1.4426950408889634f / (16.f * scaleOf(p.mxBBits))) : 0.f;
  uint32_t w = 0, eb = 0;

  float gm[E_PER_LANE], bt[E_PER_LANE];
  if constexpr (C == 512) {
    const uint32_t c0 = (uint32_t)(lane << 3), c1 = 256u + c0;
#pragma unroll
    for (int e = 0; e < 8; e += 2) {
      const float2 g0 = lds64f(smem_u32(sG) + 4u * (c0 + e)), b0 = lds64f(smem_u32(sB) + 4u * (c0 + e));
      const float2 g1 = lds64f(smem_u32(sG) + 4u * (c1 + e)), b1 = lds64f(smem_u32(sB) + 4u * (c1 + e));
      gm[e] = g0.x; gm[e + 1] = g0.y; bt[e] = b0.x; bt[e + 1] = b0.y;
      gm[8 + e] = g1.x; gm[9 + e] = g1.y; bt[8 + e] = b1.x; bt[9 + e] = b1.y;
    }
  } else {
#pragma unroll
    for (int sl = 0; sl < 3; ++sl) {
      const uint32_t ch = (uint32_t)(sl * 128 + lane * 4);
      const float2 g0 = lds64f(smem_u32(sG) + 4u * (ch + 0)), b0 = lds64f(smem_u32(sB) + 4u * (ch + 0));
      const float2 g1 = lds64f(smem_u32(sG) + 4u * (ch + 2)), b1 = lds64f(smem_u32(sB) + 4u * (ch + 2));
      gm[4 * sl + 0] = g0.x; gm[4 * sl + 1] = g0.y; bt[4 * sl + 0] = b0.x; bt[4 * sl + 1] = b0.y;
      gm[4 * sl + 2] = g1.x; gm[4 * sl + 3] = g1.y; bt[4 * sl + 2] = b1.x; bt[4 * sl + 3] = b1.y;
    }
  }

  for (int t = 0; t < nIter; ++t) {
    const size_t row0 = ((size_t)blockIdx.x + (size_t)t * gridDim.x) * BM;
    const size_t wg0 = row0 + 64 * cw;
    if (t > 0) named_bar_sync(bar, 128);

    // ---- 4-row batched LayerNorm into swizzled e4m3 sX (x16)
    {
      const size_t base = wg0 + 16 * wiw;
#pragma unroll
      for (int u4 = 0; u4 < 16; u4 += 4) {
        float v[4][E_PER_LANE], s[4], ss[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const size_t qq = base + u4 + k;
          size_t src = p.q0 + qq;
          if (p.tr) { const unsigned U = (unsigned)src, a = U / n; src = (size_t)(U - a * n) * n + a; }
          const bool ok = qq < p.rows;
          const __nv_bfloat16* rp = p.pair + src * C;
          if constexpr (C == 512) {
            const uint4 x0 = ok ? __ldg(reinterpret_cast<const uint4*>(rp + (lane << 3))) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 x1 = ok ? __ldg(reinterpret_cast<const uint4*>(rp + 256 + (lane << 3))) : make_uint4(0u, 0u, 0u, 0u);
            v[k][0] = bflo(x0.x); v[k][1] = bfhi(x0.x); v[k][2] = bflo(x0.y); v[k][3] = bfhi(x0.y);
            v[k][4] = bflo(x0.z); v[k][5] = bfhi(x0.z); v[k][6] = bflo(x0.w); v[k][7] = bfhi(x0.w);
            v[k][8] = bflo(x1.x); v[k][9] = bfhi(x1.x); v[k][10] = bflo(x1.y); v[k][11] = bfhi(x1.y);
            v[k][12] = bflo(x1.z); v[k][13] = bfhi(x1.z); v[k][14] = bflo(x1.w); v[k][15] = bfhi(x1.w);
          } else {
            const uint2 x0 = ok ? __ldg(reinterpret_cast<const uint2*>(rp + (lane << 2))) : make_uint2(0u, 0u);
            const uint2 x1 = ok ? __ldg(reinterpret_cast<const uint2*>(rp + 128 + (lane << 2))) : make_uint2(0u, 0u);
            const uint2 x2 = ok ? __ldg(reinterpret_cast<const uint2*>(rp + 256 + (lane << 2))) : make_uint2(0u, 0u);
            v[k][0] = bflo(x0.x); v[k][1] = bfhi(x0.x); v[k][2] = bflo(x0.y); v[k][3] = bfhi(x0.y);
            v[k][4] = bflo(x1.x); v[k][5] = bfhi(x1.x); v[k][6] = bflo(x1.y); v[k][7] = bfhi(x1.y);
            v[k][8] = bflo(x2.x); v[k][9] = bfhi(x2.x); v[k][10] = bflo(x2.y); v[k][11] = bfhi(x2.y);
          }
          s[k] = 0.f; ss[k] = 0.f;
#pragma unroll
          for (int e = 0; e < E_PER_LANE; ++e) { s[k] += v[k][e]; ss[k] = fmaf(v[k][e], v[k][e], ss[k]); }
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) {
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            s[k] += __shfl_xor_sync(0xffffffffu, s[k], o);
            ss[k] += __shfl_xor_sync(0xffffffffu, ss[k], o);
          }
        }
        float r[4], nmr[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float mean = s[k] * (1.f / C);
          r[k] = rsqrtf(fmaxf(ss[k] * (1.f / C) - mean * mean, 0.f) + 1e-5f);
          nmr[k] = -mean * r[k];
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const uint32_t trow = (uint32_t)(64 * cw + 16 * wiw + u4 + k);
          if constexpr (C == 512) {
            const uint32_t slab0 = (uint32_t)(lane >> 4), cb = (uint32_t)((lane & 15) * 8);
            const uint32_t w0 = cvt_e4x2(fmaf(fmaf(v[k][0], r[k], nmr[k]), gm[0], bt[0]), fmaf(fmaf(v[k][1], r[k], nmr[k]), gm[1], bt[1])) |
                                (cvt_e4x2(fmaf(fmaf(v[k][2], r[k], nmr[k]), gm[2], bt[2]), fmaf(fmaf(v[k][3], r[k], nmr[k]), gm[3], bt[3])) << 16);
            const uint32_t w1 = cvt_e4x2(fmaf(fmaf(v[k][4], r[k], nmr[k]), gm[4], bt[4]), fmaf(fmaf(v[k][5], r[k], nmr[k]), gm[5], bt[5])) |
                                (cvt_e4x2(fmaf(fmaf(v[k][6], r[k], nmr[k]), gm[6], bt[6]), fmaf(fmaf(v[k][7], r[k], nmr[k]), gm[7], bt[7])) << 16);
            const uint32_t w2 = cvt_e4x2(fmaf(fmaf(v[k][8], r[k], nmr[k]), gm[8], bt[8]), fmaf(fmaf(v[k][9], r[k], nmr[k]), gm[9], bt[9])) |
                                (cvt_e4x2(fmaf(fmaf(v[k][10], r[k], nmr[k]), gm[10], bt[10]), fmaf(fmaf(v[k][11], r[k], nmr[k]), gm[11], bt[11])) << 16);
            const uint32_t w3 = cvt_e4x2(fmaf(fmaf(v[k][12], r[k], nmr[k]), gm[12], bt[12]), fmaf(fmaf(v[k][13], r[k], nmr[k]), gm[13], bt[13])) |
                                (cvt_e4x2(fmaf(fmaf(v[k][14], r[k], nmr[k]), gm[14], bt[14]), fmaf(fmaf(v[k][15], r[k], nmr[k]), gm[15], bt[15])) << 16);
            const uint32_t off = swz128(trow, cb & ~15u) + (cb & 15u);
            asm volatile("st.shared.v2.b32 [%0], {%1,%2};\n" :: "r"(sX_u + slab0 * 16384u + off), "r"(w0), "r"(w1) : "memory");
            asm volatile("st.shared.v2.b32 [%0], {%1,%2};\n" :: "r"(sX_u + (slab0 + 2u) * 16384u + off), "r"(w2), "r"(w3) : "memory");
          } else {
            const uint32_t cb = (uint32_t)(lane * 4);
            const uint32_t off = swz128(trow, cb & ~15u) + (cb & 15u);
#pragma unroll
            for (int sl = 0; sl < 3; ++sl) {
              const uint32_t wv =
                  cvt_e4x2(fmaf(fmaf(v[k][4 * sl + 0], r[k], nmr[k]), gm[4 * sl + 0], bt[4 * sl + 0]),
                           fmaf(fmaf(v[k][4 * sl + 1], r[k], nmr[k]), gm[4 * sl + 1], bt[4 * sl + 1])) |
                  (cvt_e4x2(fmaf(fmaf(v[k][4 * sl + 2], r[k], nmr[k]), gm[4 * sl + 2], bt[4 * sl + 2]),
                            fmaf(fmaf(v[k][4 * sl + 3], r[k], nmr[k]), gm[4 * sl + 3], bt[4 * sl + 3])) << 16);
              asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(sX_u + (uint32_t)sl * 16384u + off), "r"(wv) : "memory");
            }
          }
        }
      }
    }
    fence_proxy_async();
    named_bar_sync(bar, 128);

    auto runOne = [&](float (&a)[64]) {
      const int s0 = w % NSLOT;
      mbar_wait(wFull + s0, (w / NSLOT) & 1);
      wgmma_fence();
      chunk128s8<1>(a, smem_desc128(sX_u + (uint32_t)(cw * 8192)), smem_desc128(sW_u + (uint32_t)(s0 * SLOT_BYTES)));
      wgmma_commit();
      ++w;
#pragma unroll
      for (int kc = 1; kc < KC; ++kc, ++w) {
        const int s = w % NSLOT, ps = (w - 1) % NSLOT;
        mbar_wait(wFull + s, (w / NSLOT) & 1);
        wgmma_fence();
        chunk128s8<0>(a, smem_desc128(sX_u + (uint32_t)(kc * 16384 + cw * 8192)), smem_desc128(sW_u + (uint32_t)(s * SLOT_BYTES)));
        wgmma_commit();
        wgmma_wait1();
        __syncwarp();
        if (lane == 0) { mbar_arrive(wEmpty + ps); }
      }
      wgmma_wait0();
      __syncwarp();
      if (lane == 0) { mbar_arrive(wEmpty + (w - 1) % NSLOT); }
    };

    auto epilogue8 = [&](float (&acc)[64], int b, int kind) {
      fence_regs(acc);
      uint8_t* sbuf = sStage + (cw * STG_N + (eb % STG_N)) * STG_BUF;
      ++eb;
      const uint32_t sb_u = smem_u32(sbuf);
      const float sc = (kind == 0) ? invQ : (kind == 1 ? invK : invG);
      const int gateOff = 128 * (b - 3 * Q_NB);
      uint32_t pA[8], pB[8];
#pragma unroll
      for (int c = 0; c < 16; c += 2) {
        float b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
        if (kind == 2 && p.qb) {
          const float2 bv0 = *reinterpret_cast<const float2*>(p.qb + gateOff + 8 * c + 2 * q);
          const float2 bv1 = *reinterpret_cast<const float2*>(p.qb + gateOff + 8 * (c + 1) + 2 * q);
          b0 = bv0.x * 16.f; b1 = bv0.y * 16.f; b2 = bv1.x * 16.f; b3 = bv1.y * 16.f;
        }
        const uint32_t eA0 = cvt_e4x2(fmaf(acc[4 * c], sc, b0), fmaf(acc[4 * c + 1], sc, b1));
        const uint32_t eB0 = cvt_e4x2(fmaf(acc[4 * c + 2], sc, b0), fmaf(acc[4 * c + 3], sc, b1));
        const uint32_t eA1 = cvt_e4x2(fmaf(acc[4 * (c + 1)], sc, b2), fmaf(acc[4 * (c + 1) + 1], sc, b3));
        const uint32_t eB1 = cvt_e4x2(fmaf(acc[4 * (c + 1) + 2], sc, b2), fmaf(acc[4 * (c + 1) + 3], sc, b3));
        pA[c >> 1] = eA0 | (eA1 << 16);
        pB[c >> 1] = eB0 | (eB1 << 16);
      }
      const int src0 = (lane & ~3) | ((q & 1) << 1);
      const uint32_t sel = (q & 2) ? 0x7632u : 0x5410u;
      auto pack4 = [&](uint32_t v) {
        const uint32_t u0 = __shfl_sync(0xffffffffu, v, src0);
        const uint32_t u1 = __shfl_sync(0xffffffffu, v, src0 | 1);
        return __byte_perm(u0, u1, sel);
      };
      const int mtx = lane >> 3, srow = 16 * wiw + (lane & 7) + 8 * (mtx & 1);
      const uint32_t sw = (uint32_t)(srow & 7);
#pragma unroll
      for (int c2 = 0; c2 < 4; ++c2) {
        const uint32_t gran = (uint32_t)(2 * c2 + (mtx >> 1));
        stsm_x4(sb_u + (uint32_t)srow * 128u + ((gran ^ sw) << 4),
                pack4(pA[2 * c2]), pack4(pB[2 * c2]), pack4(pA[2 * c2 + 1]), pack4(pB[2 * c2 + 1]));
      }
      fence_proxy_async();
      if (elect) tma_wait_read1();
      named_bar_sync(bar, 128);
      const int col8 = (kind == 0) ? (128 * b) : (kind == 1 ? (2 * C + 128 * (b - Q_NB)) : (6 * C + 128 * (b - 3 * Q_NB)));
      if (elect) { tma_store_3d(&p.tm_o8, sbuf, col8, (int)wg0, 0); tma_commit(); }
    };

    auto epilogue16 = [&](float (&acc)[64], int b, bool checkGate) {
      fence_regs(acc);
      const bool gate = checkGate && p.qb && b >= 3 * Q_NB;
      const int gateOff = 128 * (b - 3 * Q_NB);
      const int mtx = lane >> 3, srow = 16 * wiw + (lane & 7) + 8 * (mtx & 1);
      const uint32_t sw = (uint32_t)(srow & 7);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint8_t* sbuf = sStage + (cw * STG_N + (eb % STG_N)) * STG_BUF;
        ++eb;
        const uint32_t sb_u = smem_u32(sbuf);
        uint32_t hA[8], hB[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          const int cc = 8 * h + c;
          float b0 = 0.f, b1 = 0.f;
          if (gate) {
            const float2 bv = *reinterpret_cast<const float2*>(p.qb + gateOff + 8 * cc + 2 * q);
            b0 = bv.x; b1 = bv.y;
          }
          hA[c] = pack_h2(fmaf(acc[4 * cc], inv, b0), fmaf(acc[4 * cc + 1], inv, b1));
          hB[c] = pack_h2(fmaf(acc[4 * cc + 2], inv, b0), fmaf(acc[4 * cc + 3], inv, b1));
        }
#pragma unroll
        for (int c2 = 0; c2 < 4; ++c2) {
          const uint32_t gran = (uint32_t)(2 * c2 + (mtx >> 1));
          stsm_x4(sb_u + (uint32_t)srow * 128u + ((gran ^ sw) << 4),
                  hA[2 * c2], hB[2 * c2], hA[2 * c2 + 1], hB[2 * c2 + 1]);
        }
        fence_proxy_async();
        if (elect) { tma_wait_read1(); }
        named_bar_sync(bar, 128);
        if (elect) { tma_store_3d(&p.tm_o, sbuf, 128 * b + 64 * h, (int)wg0, 0); tma_commit(); }
      }
    };

    auto storeBias = [&](float (&acc)[64]) {
      fence_regs(acc);
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const size_t row = wg0 + 16 * wiw + g + 8 * rr;
        if (row >= p.rows) { continue; }
        const unsigned Q = (unsigned)(p.q0 + row), qa = Q / n, qb_ = Q - qa * n;
        const unsigned a = p.tr ? qb_ : qa, b_ = p.tr ? qa : qb_;
        const size_t i = p.swap ? b_ : a, jj = p.swap ? a : b_;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int h = 8 * c + 2 * q + e;
            if (h < p.heads) { p.bias[((size_t)h * n + i) * p.stride + jj] = __float2half(invB * acc[4 * c + 2 * rr + e]); }
          }
        }
      }
    };

    float acc[64];
    if (row0 < p.wRows) {
      if constexpr (K8Q8) {
#pragma unroll 1
        for (int b = 0; b < Q_NB; ++b) { runOne(acc); epilogue8(acc, b, 0); }
#pragma unroll 1
        for (int b = Q_NB; b < 2 * Q_NB; ++b) { runOne(acc); epilogue8(acc, b, 1); }
#pragma unroll 1
        for (int b = 2 * Q_NB; b < 3 * Q_NB; ++b) { runOne(acc); epilogue16(acc, b, false); }
#pragma unroll 1
        for (int b = 3 * Q_NB; b < NB; ++b) { runOne(acc); epilogue8(acc, b, 2); }
      } else {
#pragma unroll 1
        for (int b = 0; b < NB; ++b) { runOne(acc); epilogue16(acc, b, true); }
      }
    }
    if (p.bias) { runOne(acc); storeBias(acc); }
  }
  if (elect) tma_wait_all();
#else
  if (threadIdx.x == 0) __trap();
#endif
}

__global__ void absMaxK(const half* __restrict__ w, size_t n, unsigned* __restrict__ out) {
  float m = 0.f;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    m = fmaxf(m, fabsf(__half2float(w[i])));
  for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  if ((threadIdx.x & 31) == 0 && m > 0.f) atomicMax(out, __float_as_uint(m));
}

__global__ void packTransposeE4K(const half* __restrict__ src, uint8_t* __restrict__ dst, int C, int N, const unsigned* __restrict__ mxBits) {
  const float sc = scaleOf(mxBits);
  const size_t tot = (size_t)N * C;
  for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < tot; idx += (size_t)gridDim.x * blockDim.x) {
    const int n = (int)(idx / C), k = (int)(idx - (size_t)n * C);
    __nv_fp8_e4m3 e(__half2float(src[(size_t)k * N + n]) * sc);
    dst[idx] = e.__x;
  }
}

struct PackedW {
  uint8_t* w8 = nullptr;
  unsigned* mx = nullptr; // [0] = mxQ, [1] = mxB
};

inline bool use(int C, int NQ, size_t rows, int heads) {
  static const bool on = fp8TriHopper() && !(getenv("AF3_GINW90") && !atoi(getenv("AF3_GINW90")));
  return on && PAIR16 && (C == 384 || C == 512) && NQ == 4 * C &&
         rows >= (size_t)h90Min() * h90Min() && heads > 0 && heads <= MAX_HEADS && !(rows >> 32);
}

inline bool run(const float* pair, const float* lnScale, const float* lnOffset, const half* Wq, int C, int NQ,
                const float* gateBias, half* out, int n, size_t q0, size_t rows, bool tr, const half* Wb, half* bias,
                int heads, int stride, bool swap, size_t whi, float qScaleLog2e = 0.f) {
  if ((C != 384 && C != 512) || NQ != 4 * C || heads <= 0 || heads > MAX_HEADS || ((q0 + rows) >> 32)) return false;
  static std::map<std::pair<const half*, const half*>, PackedW> packed;
  static const bool hook = (FORGET_HOOKS.push_back([] { packed.clear(); }), true);
  (void)hook;
  auto& pw = packed[{Wq, Wb}];
  if (!pw.w8) {
    const size_t eQ = (size_t)NQ * C, eB = (size_t)heads * C;
    pw.w8 = wpool<uint8_t>(eQ + (size_t)128 * C);
    pw.mx = wpool<unsigned>(2);
    CK(cudaMemsetAsync(pw.mx, 0, 2 * sizeof(unsigned), STREAM));
    CK(cudaMemsetAsync(pw.w8 + eQ, 0, (size_t)128 * C, STREAM));
    absMaxK<<<std::min<unsigned>(256u, (unsigned)((eQ + 255) / 256)), 256, 0, STREAM>>>(Wq, eQ, pw.mx);
    absMaxK<<<std::min<unsigned>(64u, (unsigned)((eB + 255) / 256)), 256, 0, STREAM>>>(Wb, eB, pw.mx + 1);
    packTransposeE4K<<<std::min<unsigned>(512u, (unsigned)((eQ + 255) / 256)), 256, 0, STREAM>>>(Wq, pw.w8, C, NQ, pw.mx);
    packTransposeE4K<<<std::min<unsigned>(64u, (unsigned)((eB + 255) / 256)), 256, 0, STREAM>>>(Wb, pw.w8 + eQ, C, heads, pw.mx + 1);
  }
  const size_t wRows = whi < rows ? whi : rows;
  const bool k8q8 = qScaleLog2e > 0.f;
  Params p{};
  p.tm_w = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, pw.w8, {(uint64_t)C, (uint64_t)(NQ + 128), 1},
                      {(uint64_t)C, (uint64_t)(NQ + 128) * C}, {128, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_o = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, out, {(uint64_t)NQ, wRows, 1},
                      {(uint64_t)NQ * 2, wRows * NQ * 2}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  if (k8q8) {
    p.tm_o8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, out, {(uint64_t)(2 * NQ), wRows, 1},
                         {(uint64_t)(2 * NQ), wRows * 2 * NQ}, {128, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  }
  p.pair = reinterpret_cast<const __nv_bfloat16*>(pair);
  p.gamma = lnScale; p.beta = lnOffset; p.qb = gateBias; p.bias = bias;
  p.mxQBits = pw.mx; p.mxBBits = pw.mx + 1; p.qScaleLog2e = qScaleLog2e;
  p.q0 = q0; p.rows = rows; p.wRows = wRows;
  p.n = n; p.heads = heads; p.stride = stride;
  p.tiles = (int)((rows + BM - 1) / BM);
  p.tr = tr; p.swap = swap;

  const unsigned grid = (unsigned)std::min(p.tiles, tri90::smCount());
  if (C == 384) {
    constexpr int sm = smemBytes<384>();
    if (k8q8) {
      static bool a = false;
      if (!a) { smemAttrNamed((ginw90K<384, true>), (size_t)sm, "ginw90::ginw90K<384,1>"); a = true; }
      ginw90K<384, true><<<grid, NTHR, sm, STREAM>>>(p);
    } else {
      static bool a = false;
      if (!a) { smemAttrNamed((ginw90K<384, false>), (size_t)sm, "ginw90::ginw90K<384,0>"); a = true; }
      ginw90K<384, false><<<grid, NTHR, sm, STREAM>>>(p);
    }
  } else {
    constexpr int sm = smemBytes<512>();
    if (k8q8) {
      static bool a = false;
      if (!a) { smemAttrNamed((ginw90K<512, true>), (size_t)sm, "ginw90::ginw90K<512,1>"); a = true; }
      ginw90K<512, true><<<grid, NTHR, sm, STREAM>>>(p);
    } else {
      static bool a = false;
      if (!a) { smemAttrNamed((ginw90K<512, false>), (size_t)sm, "ginw90::ginw90K<512,0>"); a = true; }
      ginw90K<512, false><<<grid, NTHR, sm, STREAM>>>(p);
    }
  }
  return true;
}

} // namespace ginw90
