// lnh90.cuh - the single track's pair logits on Hopper (sm_90a), lnHeadsK's contract (fusedtriangle.cuh) at 128 channels and 16 heads
// for a bf16 pair: out[h][row] = (LN(pair row) W)[h] (+ rowBias[row]), f32, head-major. Persistent blocks of four warpgroups, each
// streaming 64-row tiles through two stages of its own (TMA), the rows into registers by ldmatrix as the A fragments, the LayerNorm
// there, one m64n16 product against the resident weight, the tile's [16 heads][64 rows] staged and stored by TMA.
#pragma once
#include "kshard.h"
#include "gin90.cuh"

namespace lnh90 {
constexpr int C = 128, N = 16, KS = C / 16, R = 4, NTHR = R * 128, STG = 16384, YS = 4096;
constexpr int Y_O = R * 2 * STG, W_O = Y_O + R * YS, GB_O = W_O + 4096, BAR_O = GB_O + 2 * C * 4, SMEM = BAR_O + (R * 2 + 1) * 8 + 1024;

struct Params {
  CUtensorMap mp;            // the pair bf16 [rows][C]: dims {C, rows, 1}, box {64, 64, 1}, 128B swizzle
  CUtensorMap mo;            // out f32 [N][rows]: dims {rows, N, 1}, box {64, 16, 1}
  CUtensorMap mw;            // W K-major f16 [N (n)][C (k)]: dims {C, N, 1}, box {64, 16, 1}, 128B swizzle
  const float* gamma; const float* beta; const float* rowBias;
  long long rows; int tiles;
};

template <bool OUT16 = false>
__global__ void __launch_bounds__(NTHR, 1) lnh90K(const __grid_constant__ Params p)
#if LF_OWN(1)
{
#if LF_GIN90
  using namespace tr90;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint8_t* sW = smem + W_O;
  float* sG = reinterpret_cast<float*>(smem + GB_O);
  float* sB = sG + lnh90::C;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + BAR_O);
  uint64_t* wBar = full + R * 2;
  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  for (int i = tid; i < lnh90::C; i += NTHR) { sG[i] = p.gamma[i]; sB[i] = p.beta[i]; }
  if (tid == 0) {
    for (int s = 0; s < R * 2; ++s) barInit(full + s, 1);
    barInit(wBar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wBar, 4096);
    tma3(su(sW), &p.mw, wBar, 0, 0); tma3(su(sW) + 2048, &p.mw, wBar, 64, 0);
  }
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  const int stride = (int)gridDim.x * R, first = (int)blockIdx.x * R + wg;
  const int nIter = first < p.tiles ? (p.tiles - first + stride - 1) / stride : 0;
  const bool issuer = wiw == 0 && lane == 0;
  auto issue = [&](int k) {
    const int t = first + k * stride, s = wg * 2 + (k & 1);
    const uint32_t st = su(smem) + s * STG;
    barExpect(full + s, STG);
    tma3(st, &p.mp, full + s, 0, t * 64); tma3(st + 8192, &p.mp, full + s, 64, t * 64);
  };
  if (issuer) { if (nIter > 0) issue(0); if (nIter > 1) issue(1); }
  barWait(wBar, 0);
  const uint64_t dw = desc(su(sW));
  const uint32_t wlo = (uint32_t)dw, whi = (uint32_t)(dw >> 32);
  float* Ys = reinterpret_cast<float*>(smem + Y_O + wg * YS);      // [16 heads][64 rows]
  half* Ys16 = reinterpret_cast<half*>(smem + Y_O + wg * YS);      // [16 heads][64 rows] f16 (OUT16)
  for (int k = 0; k < nIter; ++k) {
    const int t = first + k * stride, s = wg * 2 + (k & 1);
    const uint32_t st = su(smem) + s * STG;
    const long long rA = (long long)t * 64 + 16 * wiw + g, rB = rA + 8;
    const float bA = p.rowBias && rA < p.rows ? p.rowBias[rA] : 0.f, bB = p.rowBias && rB < p.rows ? p.rowBias[rB] : 0.f;
    float acc[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[e] = 0.f;
    fenceF(acc);
    barWait(full + s, (k >> 1) & 1);
    uint32_t fa[KS][4];
    {
      const int m = lane >> 3, r8 = lane & 7;
      const uint32_t row = 16 * wiw + 8 * (m & 1) + r8;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const uint32_t chunk = 2 * (ks & 3) + (m >> 1);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(fa[ks][0]), "=r"(fa[ks][1]), "=r"(fa[ks][2]), "=r"(fa[ks][3]) : "r"(st + (ks >> 2) * 8192 + row * 128 + ((chunk ^ (row & 7)) << 4)) : "memory");
      }
      float sa = 0.f, sb = 0.f;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        sa += (bflo(fa[ks][0]) + bfhi(fa[ks][0])) + (bflo(fa[ks][2]) + bfhi(fa[ks][2]));
        sb += (bflo(fa[ks][1]) + bfhi(fa[ks][1])) + (bflo(fa[ks][3]) + bfhi(fa[ks][3]));
      }
      sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
      sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
      const float meanA = sa * (1.f / lnh90::C), meanB = sb * (1.f / lnh90::C);
      float va = 0.f, vb = 0.f;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        float d;
        d = bflo(fa[ks][0]) - meanA; va = fmaf(d, d, va); d = bfhi(fa[ks][0]) - meanA; va = fmaf(d, d, va);
        d = bflo(fa[ks][2]) - meanA; va = fmaf(d, d, va); d = bfhi(fa[ks][2]) - meanA; va = fmaf(d, d, va);
        d = bflo(fa[ks][1]) - meanB; vb = fmaf(d, d, vb); d = bfhi(fa[ks][1]) - meanB; vb = fmaf(d, d, vb);
        d = bflo(fa[ks][3]) - meanB; vb = fmaf(d, d, vb); d = bfhi(fa[ks][3]) - meanB; vb = fmaf(d, d, vb);
      }
      va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
      vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
      const float rA = rsqrtf(va * (1.f / lnh90::C) + 1e-5f), rB = rsqrtf(vb * (1.f / lnh90::C) + 1e-5f);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const int k0 = 16 * ks + 2 * q;
        const float2 g0 = *reinterpret_cast<const float2*>(sG + k0), c0 = *reinterpret_cast<const float2*>(sB + k0);
        const float2 g1 = *reinterpret_cast<const float2*>(sG + k0 + 8), c1 = *reinterpret_cast<const float2*>(sB + k0 + 8);
        fa[ks][0] = packH(fmaf((bflo(fa[ks][0]) - meanA) * rA, g0.x, c0.x), fmaf((bfhi(fa[ks][0]) - meanA) * rA, g0.y, c0.y));
        fa[ks][1] = packH(fmaf((bflo(fa[ks][1]) - meanB) * rB, g0.x, c0.x), fmaf((bfhi(fa[ks][1]) - meanB) * rB, g0.y, c0.y));
        fa[ks][2] = packH(fmaf((bflo(fa[ks][2]) - meanA) * rA, g1.x, c1.x), fmaf((bfhi(fa[ks][2]) - meanA) * rA, g1.y, c1.y));
        fa[ks][3] = packH(fmaf((bflo(fa[ks][3]) - meanB) * rB, g1.x, c1.x), fmaf((bfhi(fa[ks][3]) - meanB) * rB, g1.y, c1.y));
      }
    }
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);
    wgFence();
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const uint32_t off = (uint32_t)((ks >> 2) * 2048 + (ks & 3) * 32) >> 4;
      asm volatile("{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %12, %14;\nmov.b64 ds, {l, %13};\n"
                   "wgmma.mma_async.sync.aligned.m64n16k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, ds, 1, 1, 1, 0;\n}\n"
                   : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7])
                   : "r"(fa[ks][0]), "r"(fa[ks][1]), "r"(fa[ks][2]), "r"(fa[ks][3]), "r"(wlo), "r"(whi), "r"(off));
    }
    wgCommit();
    if (k + 2 < nIter) {                   // (all four warps have read the stage, and those reads are ordered before the load that refills it - CZ)
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      barSync(1 + wg);
      if (issuer) issue(k + 2);
    }
    if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");      // (the last store has read Ys)
    wgWait0();
    fenceF(acc);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);
    barSync(1 + wg);
    const int rl = 16 * wiw + g;
#pragma unroll
    for (int nb = 0; nb < 2; ++nb) {
      const int h = 8 * nb + 2 * q;
      if constexpr (OUT16) {
        constexpr float L2E = 1.4426950408889634f;
        Ys16[h * 64 + rl]       = __float2half_rn((acc[4 * nb]     + bA) * L2E);
        Ys16[(h + 1) * 64 + rl] = __float2half_rn((acc[4 * nb + 1] + bA) * L2E);
        Ys16[h * 64 + rl + 8]       = __float2half_rn((acc[4 * nb + 2] + bB) * L2E);
        Ys16[(h + 1) * 64 + rl + 8] = __float2half_rn((acc[4 * nb + 3] + bB) * L2E);
      } else {
        Ys[h * 64 + rl] = acc[4 * nb] + bA; Ys[(h + 1) * 64 + rl] = acc[4 * nb + 1] + bA;
        Ys[h * 64 + rl + 8] = acc[4 * nb + 2] + bB; Ys[(h + 1) * 64 + rl + 8] = acc[4 * nb + 3] + bB;
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + wg);
    if (issuer) {
      asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                   :: "l"(&p.mo), "r"(su(OUT16 ? (void*)Ys16 : (void*)Ys)), "r"(t * 64), "r"(0), "r"(0) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
#endif
}
#else
;
#endif

// where it runs: a Hopper card in a build that holds the kernel, a bf16 pair, enough rows to fill the persistent blocks
// outStride: per-head float stride in `out` (0 -> rows); only needs to be a multiple of 4 floats (16 B TMA stride alignment).
LF_ONCE_H bool run(bool pair16, const float* x, const float* scale, const float* offset, const half* W, float* out, size_t rows, const float* rowBias, size_t outStride)
#if LF_BODY_H
{
  static const bool hopper = hopperKernels();
  static const bool on = true;
  const size_t stride = outStride ? outStride : rows;
  if (!on || !hopper || !pair16 || rows < (size_t)h90Min() * h90Min() || (stride & 3) || (rows >> 31)) return false;
  Params p;
  p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, x, { (uint64_t)C, rows, 1 }, { (uint64_t)C * 2, rows * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mo = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT32, out, { rows, (uint64_t)N, 1 }, { stride * 4, stride * N * 4 }, { 64, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(W, C, N), { (uint64_t)C, (uint64_t)N, 1 }, { (uint64_t)C * 2, (uint64_t)N * C * 2 },
                    { 64, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.gamma = scale; p.beta = offset; p.rowBias = rowBias; p.rows = (long long)rows; p.tiles = (int)((rows + 63) / 64);
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  static LF_TLS bool attr = false;
  if (!attr) { smemAttrNamed(lnh90K<false>, (size_t)SMEM, "lnh90::lnh90K"); attr = true; }
  trunkPdlLaunch<6>(lnh90K<false>, dim3((unsigned)std::min((p.tiles + R - 1) / R, sms)), dim3(NTHR), (size_t)SMEM, p);
  return true;
}
#else
;
#endif
inline bool run16(bool pair16, const float* x, const float* scale, const float* offset, const half* W, half* out, size_t rows, const float* rowBias, size_t outStride) {
  static const bool hopper = hopperKernels();
  static const bool on = true;
  const size_t stride = outStride ? outStride : rows;
  if (!on || !hopper || !pair16 || rows < (size_t)h90Min() * h90Min() || (stride & 7) || (rows >> 31)) return false;
  Params p;
  p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, x, { (uint64_t)C, rows, 1 }, { (uint64_t)C * 2, rows * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mo = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, out, { rows, (uint64_t)N, 1 }, { stride * 2, stride * N * 2 }, { 64, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(W, C, N), { (uint64_t)C, (uint64_t)N, 1 }, { (uint64_t)C * 2, (uint64_t)N * C * 2 },
                    { 64, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.gamma = scale; p.beta = offset; p.rowBias = rowBias; p.rows = (long long)rows; p.tiles = (int)((rows + 63) / 64);
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  static LF_TLS bool attr16 = false;
  if (!attr16) { smemAttrNamed(lnh90K<true>, (size_t)SMEM, "lnh90::lnh90K<f16>"); attr16 = true; }
  trunkPdlLaunch<6>(lnh90K<true>, dim3((unsigned)std::min((p.tiles + R - 1) / R, sms)), dim3(NTHR), (size_t)SMEM, p);
  return true;
}
inline bool run(bool pair16, const float* x, const float* scale, const float* offset, const half* W, float* out, size_t rows, const float* rowBias) {
  return run(pair16, x, scale, offset, W, out, rows, rowBias, 0);
}

#ifndef LF_LNH90_WIDE
#define LF_LNH90_WIDE 1
#endif
#if LF_LNH90_WIDE
#ifndef LF_NO_WIDE90
#define LF_NO_WIDE90 0
#endif
#if LF_NO_WIDE90 != 0 && LF_NO_WIDE90 != 1
#error "LF_NO_WIDE90 must be 0 or 1"
#endif
#if !LF_NO_WIDE90
struct ParamsW {
  CUtensorMap mp;            // the pair bf16 [rows][CW]: dims {CW, rows, 1}, box {64, 64, 1}, 128B swizzle
  CUtensorMap mw;            // W K-major f16 [16 (n)][CW (k)]: dims {CW, 16, 1}, box {64, 16, 1}, 128B swizzle
  const float* gamma; const float* beta; float* out;
  long long rows; int tiles, heads;
#if LF_STRUCTURAL_FAST
  const float* extraBias;
#endif
};

template <int CW, int RW, int NST> struct LayW {
  static constexpr int NSL = CW / 64, SLAB = 8192, STG = NSL * SLAB, YS = 4096;
  static constexpr int NTHR = RW * 128;
  static constexpr int Y_O = RW * NST * STG;
  static constexpr int W_O = Y_O + RW * YS;
  static constexpr int GB_O = W_O + NSL * 2048;
  static constexpr int BAR_O = GB_O + 2 * CW * 4;
  static constexpr int SMEM = BAR_O + (RW * NST + 1) * 8 + 1024;
};

template <int CW, int RW, int NST>
__global__ void __launch_bounds__(RW * 128, 1) lnh90WK(const __grid_constant__ ParamsW p)
#if LF_OWN(2)
{
#if LF_GIN90
  using namespace tr90;
  using L = LayW<CW, RW, NST>;
  constexpr int NSL = L::NSL, STG = L::STG, NTHR = L::NTHR;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint8_t* sW = smem + L::W_O;
  float* sG = reinterpret_cast<float*>(smem + L::GB_O);
  float* sB = sG + CW;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t* wBar = full + RW * NST;
  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  for (int i = tid; i < CW; i += NTHR) { sG[i] = p.gamma[i]; sB[i] = p.beta[i]; }
  if (tid == 0) {
    for (int s = 0; s < RW * NST; ++s) barInit(full + s, 1);
    barInit(wBar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wBar, NSL * 2048);
#pragma unroll
    for (int sl = 0; sl < NSL; ++sl) tma3(su(sW) + sl * 2048, &p.mw, wBar, 64 * sl, 0);
  }
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  const int stride = (int)gridDim.x * RW, first = (int)blockIdx.x * RW + wg;
  const int nIter = first < p.tiles ? (p.tiles - first + stride - 1) / stride : 0;
  const bool issuer = wiw == 0 && lane == 0;
  auto issue = [&](int k) {
    const int t = first + k * stride;
    const int s = wg * NST + (NST == 2 ? (k & 1) : 0);
    const uint32_t st = su(smem) + s * STG;
    barExpect(full + s, STG);
#pragma unroll
    for (int sl = 0; sl < NSL; ++sl) tma3(st + sl * 8192, &p.mp, full + s, 64 * sl, t * 64);
  };
  if (issuer) { if (nIter > 0) issue(0); if constexpr (NST == 2) { if (nIter > 1) issue(1); } }
  barWait(wBar, 0);
  const uint64_t dw = desc(su(sW));
  const uint32_t wlo = (uint32_t)dw, whi = (uint32_t)(dw >> 32);
  float* Ys = reinterpret_cast<float*>(smem + L::Y_O + wg * L::YS);
  const int m = lane >> 3, r8 = lane & 7;
  const uint32_t rowLd = 16u * wiw + 8u * (m & 1) + r8;
  const int rl = 16 * wiw + g;
  for (int k = 0; k < nIter; ++k) {
    const int t = first + k * stride;
    const int s = wg * NST + (NST == 2 ? (k & 1) : 0);
    const int ph = (NST == 2) ? ((k >> 1) & 1) : (k & 1);
    const uint32_t st = su(smem) + s * STG;
    barWait(full + s, ph);
    // Pass 1a: mean across all NSL 64-channel slabs
    float sa = 0.f, sb = 0.f;
#pragma unroll
    for (int sl = 0; sl < NSL; ++sl) {
      const uint32_t slabBase = st + (uint32_t)sl * 8192u + rowLd * 128u;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const uint32_t chunk = (uint32_t)(2 * ks + (m >> 1));
        uint32_t x0, x1, x2, x3;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(x0), "=r"(x1), "=r"(x2), "=r"(x3) : "r"(slabBase + ((chunk ^ (rowLd & 7u)) << 4)) : "memory");
        sa += (bflo(x0) + bfhi(x0)) + (bflo(x2) + bfhi(x2));
        sb += (bflo(x1) + bfhi(x1)) + (bflo(x3) + bfhi(x3));
      }
    }
    sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
    sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
    constexpr float invC = 1.f / (float)CW;
    const float meanA = sa * invC, meanB = sb * invC;
    // Pass 1b: centered variance across all NSL slabs
    float va = 0.f, vb = 0.f;
#pragma unroll
    for (int sl = 0; sl < NSL; ++sl) {
      const uint32_t slabBase = st + (uint32_t)sl * 8192u + rowLd * 128u;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const uint32_t chunk = (uint32_t)(2 * ks + (m >> 1));
        uint32_t x0, x1, x2, x3;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(x0), "=r"(x1), "=r"(x2), "=r"(x3) : "r"(slabBase + ((chunk ^ (rowLd & 7u)) << 4)) : "memory");
        float d;
        d = bflo(x0) - meanA; va = fmaf(d, d, va); d = bfhi(x0) - meanA; va = fmaf(d, d, va);
        d = bflo(x2) - meanA; va = fmaf(d, d, va); d = bfhi(x2) - meanA; va = fmaf(d, d, va);
        d = bflo(x1) - meanB; vb = fmaf(d, d, vb); d = bfhi(x1) - meanB; vb = fmaf(d, d, vb);
        d = bflo(x3) - meanB; vb = fmaf(d, d, vb); d = bfhi(x3) - meanB; vb = fmaf(d, d, vb);
      }
    }
    va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
    vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
    const float rA = rsqrtf(va * invC + 1e-5f), rB = rsqrtf(vb * invC + 1e-5f);

    // Pass 2: double-buffered register A-fragments + pipelined wgmma.m64n16k16
    float acc[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[e] = 0.f;
    fenceF(acc);
    uint32_t fa[2][4][4];
#pragma unroll
    for (int sl = 0; sl < NSL; ++sl) {
      const int b = sl & 1;
      if (sl >= 2) {
        wgWait1();
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) fenceR4(fa[b][ks]);
      }
      const uint32_t slabBase = st + (uint32_t)sl * 8192u + rowLd * 128u;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const uint32_t chunk = (uint32_t)(2 * ks + (m >> 1));
        uint32_t x0, x1, x2, x3;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(x0), "=r"(x1), "=r"(x2), "=r"(x3) : "r"(slabBase + ((chunk ^ (rowLd & 7u)) << 4)) : "memory");
        const int k0 = sl * 64 + 16 * ks + 2 * q;
        const float2 g0 = *reinterpret_cast<const float2*>(sG + k0), c0 = *reinterpret_cast<const float2*>(sB + k0);
        const float2 g1 = *reinterpret_cast<const float2*>(sG + k0 + 8), c1 = *reinterpret_cast<const float2*>(sB + k0 + 8);
        fa[b][ks][0] = packH(fmaf((bflo(x0) - meanA) * rA, g0.x, c0.x), fmaf((bfhi(x0) - meanA) * rA, g0.y, c0.y));
        fa[b][ks][1] = packH(fmaf((bflo(x1) - meanB) * rB, g0.x, c0.x), fmaf((bfhi(x1) - meanB) * rB, g0.y, c0.y));
        fa[b][ks][2] = packH(fmaf((bflo(x2) - meanA) * rA, g1.x, c1.x), fmaf((bfhi(x2) - meanA) * rA, g1.y, c1.y));
        fa[b][ks][3] = packH(fmaf((bflo(x3) - meanB) * rB, g1.x, c1.x), fmaf((bfhi(x3) - meanB) * rB, g1.y, c1.y));
        fenceR4(fa[b][ks]);
      }
      wgFence();
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const uint32_t off = (uint32_t)(sl * 2048 + ks * 32) >> 4;
        asm volatile("{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %12, %14;\nmov.b64 ds, {l, %13};\n"
                     "wgmma.mma_async.sync.aligned.m64n16k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, ds, 1, 1, 1, 0;\n}\n"
                     : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7])
                     : "r"(fa[b][ks][0]), "r"(fa[b][ks][1]), "r"(fa[b][ks][2]), "r"(fa[b][ks][3]), "r"(wlo), "r"(whi), "r"(off));
      }
      wgCommit();
    }
    if (k + NST < nIter) {
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      barSync(1 + wg);
      if (issuer) issue(k + NST);
    }
    wgWait0();
    fenceF(acc);
#pragma unroll
    for (int b = 0; b < 2; ++b)
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) fenceR4(fa[b][ks]);
    barSync(1 + wg);
#pragma unroll
    for (int nb = 0; nb < 2; ++nb) {
      const int h = 8 * nb + 2 * q;
      Ys[h * 64 + rl]           = acc[4 * nb];
      Ys[(h + 1) * 64 + rl]     = acc[4 * nb + 1];
      Ys[h * 64 + rl + 8]       = acc[4 * nb + 2];
      Ys[(h + 1) * 64 + rl + 8] = acc[4 * nb + 3];
    }
    barSync(1 + wg);
    const long long r0 = (long long)t * 64 + lane, r1 = r0 + 32;
#if LF_STRUCTURAL_FAST
    const bool eb = p.extraBias != nullptr;      // (no "+ 0" without one: it would turn -0 into 0)
    const float eb0 = (eb && r0 < p.rows) ? p.extraBias[r0] : 0.f;
    const float eb1 = (eb && r1 < p.rows) ? p.extraBias[r1] : 0.f;
    for (int h = wiw; h < p.heads; h += 4) {
      if (r0 < p.rows) p.out[(size_t)h * p.rows + r0] = eb ? Ys[h * 64 + lane] + eb0 : Ys[h * 64 + lane];
      if (r1 < p.rows) p.out[(size_t)h * p.rows + r1] = eb ? Ys[h * 64 + lane + 32] + eb1 : Ys[h * 64 + lane + 32];
    }
#else
    for (int h = wiw; h < p.heads; h += 4) {
      if (r0 < p.rows) p.out[(size_t)h * p.rows + r0] = Ys[h * 64 + lane];
      if (r1 < p.rows) p.out[(size_t)h * p.rows + r1] = Ys[h * 64 + lane + 32];
    }
#endif
  }
#endif
}
#else
;
#endif

template <int CW>
inline bool runWideImpl(const float* x, const float* scale, const float* offset, const half* W, float* out, size_t rows, int heads
#if LF_STRUCTURAL_FAST
                        , const float* extraBias = nullptr
#endif
                        ) {
  constexpr int RW = 2, NST = (CW <= 384) ? 2 : 1;
  using L = LayW<CW, RW, NST>;
  static_assert(L::SMEM <= 232448, "lnh90WK shared memory");
  ParamsW p{};
  p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, x, { (uint64_t)CW, rows, 1 }, { (uint64_t)CW * 2, rows * CW * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(W, CW, 16), { (uint64_t)CW, 16, 1 }, { (uint64_t)CW * 2, (uint64_t)16 * CW * 2 },
                    { 64, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.gamma = scale; p.beta = offset; p.out = out; p.rows = (long long)rows; p.tiles = (int)((rows + 63) / 64); p.heads = heads;
#if LF_STRUCTURAL_FAST
  p.extraBias = extraBias;
#endif
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  static LF_TLS bool attr = false;
  if (!attr) { smemAttrNamed((lnh90WK<CW, RW, NST>), (size_t)L::SMEM, "lnh90::lnh90WK"); attr = true; }
  trunkPdlLaunch<6>((lnh90WK<CW, RW, NST>), dim3((unsigned)std::min((p.tiles + RW - 1) / RW, sms)), dim3(L::NTHR), (size_t)L::SMEM, p);
  return true;
}
#endif  // !LF_NO_WIDE90

inline bool canRunWide(bool pair16, int CW, const float* x, size_t rows, int heads) {
  static const bool hopper = hopperKernels();
  if (CW != 256 && CW != 320 && CW != 384 && CW != 448 && CW != 512) return false;
  if (!hopper || !pair16 || LF_PAIR_FP16 || heads <= 0 || heads > 16 || rows < (size_t)h90Min() * h90Min() || (rows >> 31) ||
      rows > ((1ULL << 40) - 1) / (2ULL * (uint64_t)CW) || (((uintptr_t)x & 15) != 0))
    return false;
  return true;
}

inline bool runWide(bool pair16, int CW, const float* x, const float* scale, const float* offset, const half* W, float* out, size_t rows, int heads
#if LF_STRUCTURAL_FAST
                    , const float* extraBias = nullptr
#endif
                    ) {
  if (!canRunWide(pair16, CW, x, rows, heads)) return false;
#if LF_NO_WIDE90
  fprintf(stderr, "wide90: unexpected lnh90::runWide launch (C=%d, rows=%zu) with LF_NO_WIDE90=1. Rebuild with --define=LF_NO_WIDE90=0\n",
          CW, rows);
  lfExit(1);
#else
  switch (CW) {
#if LF_STRUCTURAL_FAST
    case 256: return runWideImpl<256>(x, scale, offset, W, out, rows, heads, extraBias);
    case 320: return runWideImpl<320>(x, scale, offset, W, out, rows, heads, extraBias);
    case 384: return runWideImpl<384>(x, scale, offset, W, out, rows, heads, extraBias);
    case 448: return runWideImpl<448>(x, scale, offset, W, out, rows, heads, extraBias);
    case 512: return runWideImpl<512>(x, scale, offset, W, out, rows, heads, extraBias);
#else
    case 256: return runWideImpl<256>(x, scale, offset, W, out, rows, heads);
    case 320: return runWideImpl<320>(x, scale, offset, W, out, rows, heads);
    case 384: return runWideImpl<384>(x, scale, offset, W, out, rows, heads);
    case 448: return runWideImpl<448>(x, scale, offset, W, out, rows, heads);
    case 512: return runWideImpl<512>(x, scale, offset, W, out, rows, heads);
#endif
    default: return false;
  }
#endif
}
#else
inline bool canRunWide(bool, int, const float*, size_t, int) { return false; }
inline bool runWide(bool, int, const float*, const float*, const float*, const half*, float*, size_t, int
#if LF_STRUCTURAL_FAST
                    , const float* = nullptr
#endif
                    ) { return false; }
#endif

#ifndef LF_LNH90_H8
#define LF_LNH90_H8 1
#endif
#if LF_LNH90_H8
struct ParamsH8 {
  CUtensorMap mp;            // pair bf16 [rows][128]: dims {128, rows, 1}, box {64, 64, 1}, 128B swizzle
  CUtensorMap mo;            // out f16 [8][rows] when TMA_OUT: dims {rows, 8, 1}, box {64, 8, 1}
  CUtensorMap mw;            // W K-major f16 [16][128]: dims {128, 16, 1}, box {64, 16, 1}, 128B swizzle
  const float* gamma; const float* beta; half* out;
  long long rows; int tiles, L, stride;
};

template <bool TMA_OUT>
__global__ void __launch_bounds__(NTHR, 1) lnh90H8K(const __grid_constant__ ParamsH8 p)
#if LF_OWN(1)
{
#if LF_GIN90
  using namespace tr90;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint8_t* sW = smem + W_O;
  float* sG = reinterpret_cast<float*>(smem + GB_O);
  float* sB = sG + lnh90::C;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + BAR_O);
  uint64_t* wBar = full + R * 2;
  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  for (int i = tid; i < lnh90::C; i += NTHR) { sG[i] = p.gamma[i]; sB[i] = p.beta[i]; }
  if (tid == 0) {
    for (int s = 0; s < R * 2; ++s) barInit(full + s, 1);
    barInit(wBar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wBar, 4096);
    tma3(su(sW), &p.mw, wBar, 0, 0); tma3(su(sW) + 2048, &p.mw, wBar, 64, 0);
  }
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  const int stride = (int)gridDim.x * R, first = (int)blockIdx.x * R + wg;
  const int nIter = first < p.tiles ? (p.tiles - first + stride - 1) / stride : 0;
  const bool issuer = wiw == 0 && lane == 0;
  auto issue = [&](int k) {
    const int t = first + k * stride, s = wg * 2 + (k & 1);
    const uint32_t st = su(smem) + s * STG;
    barExpect(full + s, STG);
    tma3(st, &p.mp, full + s, 0, t * 64); tma3(st + 8192, &p.mp, full + s, 64, t * 64);
  };
  if (issuer) { if (nIter > 0) issue(0); if (nIter > 1) issue(1); }
  barWait(wBar, 0);
  const uint64_t dw = desc(su(sW));
  const uint32_t wlo = (uint32_t)dw, whi = (uint32_t)(dw >> 32);
  half* Ys16 = reinterpret_cast<half*>(smem + Y_O + wg * YS);      // [8 heads][64 rows] f16
  for (int k = 0; k < nIter; ++k) {
    const int t = first + k * stride, s = wg * 2 + (k & 1);
    const uint32_t st = su(smem) + s * STG;
    float acc[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[e] = 0.f;
    fenceF(acc);
    barWait(full + s, (k >> 1) & 1);
    uint32_t fa[KS][4];
    {
      const int m = lane >> 3, r8 = lane & 7;
      const uint32_t row = 16 * wiw + 8 * (m & 1) + r8;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const uint32_t chunk = 2 * (ks & 3) + (m >> 1);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(fa[ks][0]), "=r"(fa[ks][1]), "=r"(fa[ks][2]), "=r"(fa[ks][3])
                     : "r"(st + (ks >> 2) * 8192 + row * 128 + ((chunk ^ (row & 7)) << 4)) : "memory");
      }
      float sa = 0.f, sb = 0.f;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        sa += (bflo(fa[ks][0]) + bfhi(fa[ks][0])) + (bflo(fa[ks][2]) + bfhi(fa[ks][2]));
        sb += (bflo(fa[ks][1]) + bfhi(fa[ks][1])) + (bflo(fa[ks][3]) + bfhi(fa[ks][3]));
      }
      sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
      sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
      const float meanA = sa * (1.f / lnh90::C), meanB = sb * (1.f / lnh90::C);
      float va = 0.f, vb = 0.f;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        float d;
        d = bflo(fa[ks][0]) - meanA; va = fmaf(d, d, va); d = bfhi(fa[ks][0]) - meanA; va = fmaf(d, d, va);
        d = bflo(fa[ks][2]) - meanA; va = fmaf(d, d, va); d = bfhi(fa[ks][2]) - meanA; va = fmaf(d, d, va);
        d = bflo(fa[ks][1]) - meanB; vb = fmaf(d, d, vb); d = bfhi(fa[ks][1]) - meanB; vb = fmaf(d, d, vb);
        d = bflo(fa[ks][3]) - meanB; vb = fmaf(d, d, vb); d = bfhi(fa[ks][3]) - meanB; vb = fmaf(d, d, vb);
      }
      va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
      vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
      const float rA = rsqrtf(va * (1.f / lnh90::C) + 1e-5f), rB = rsqrtf(vb * (1.f / lnh90::C) + 1e-5f);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const int k0 = 16 * ks + 2 * q;
        const float2 g0 = *reinterpret_cast<const float2*>(sG + k0), c0 = *reinterpret_cast<const float2*>(sB + k0);
        const float2 g1 = *reinterpret_cast<const float2*>(sG + k0 + 8), c1 = *reinterpret_cast<const float2*>(sB + k0 + 8);
        fa[ks][0] = packH(fmaf((bflo(fa[ks][0]) - meanA) * rA, g0.x, c0.x), fmaf((bfhi(fa[ks][0]) - meanA) * rA, g0.y, c0.y));
        fa[ks][1] = packH(fmaf((bflo(fa[ks][1]) - meanB) * rB, g0.x, c0.x), fmaf((bfhi(fa[ks][1]) - meanB) * rB, g0.y, c0.y));
        fa[ks][2] = packH(fmaf((bflo(fa[ks][2]) - meanA) * rA, g1.x, c1.x), fmaf((bfhi(fa[ks][2]) - meanA) * rA, g1.y, c1.y));
        fa[ks][3] = packH(fmaf((bflo(fa[ks][3]) - meanB) * rB, g1.x, c1.x), fmaf((bfhi(fa[ks][3]) - meanB) * rB, g1.y, c1.y));
      }
    }
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);
    wgFence();
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const uint32_t off = (uint32_t)((ks >> 2) * 2048 + (ks & 3) * 32) >> 4;
      asm volatile("{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %12, %14;\nmov.b64 ds, {l, %13};\n"
                   "wgmma.mma_async.sync.aligned.m64n16k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, ds, 1, 1, 1, 0;\n}\n"
                   : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7])
                   : "r"(fa[ks][0]), "r"(fa[ks][1]), "r"(fa[ks][2]), "r"(fa[ks][3]), "r"(wlo), "r"(whi), "r"(off));
    }
    wgCommit();
    if (k + 2 < nIter) {
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      barSync(1 + wg);
      if (issuer) issue(k + 2);
    }
    if constexpr (TMA_OUT) {
      if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
    }
    wgWait0();
    fenceF(acc);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);
    barSync(1 + wg);
    const int rl = 16 * wiw + g;
    constexpr float L2E = 1.4426950408889634f;
    const int h = 2 * q;
    Ys16[h * 64 + rl]           = __float2half_rn(fmaxf(acc[0] * L2E, -6e4f));
    Ys16[(h + 1) * 64 + rl]     = __float2half_rn(fmaxf(acc[1] * L2E, -6e4f));
    Ys16[h * 64 + rl + 8]       = __float2half_rn(fmaxf(acc[2] * L2E, -6e4f));
    Ys16[(h + 1) * 64 + rl + 8] = __float2half_rn(fmaxf(acc[3] * L2E, -6e4f));
    if constexpr (TMA_OUT) {
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      barSync(1 + wg);
      if (issuer) {
        asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                     :: "l"(&p.mo), "r"(su(Ys16)), "r"(t * 64), "r"(0), "r"(0) : "memory");
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }
    } else {
      barSync(1 + wg);
      const unsigned ul = (unsigned)p.L;
#pragma unroll
      for (int halfTile = 0; halfTile < 2; ++halfTile) {
        const int r = lane + halfTile * 32;
        const long long idx = (long long)t * 64 + r;
        if (idx < p.rows) {
          const unsigned ij = (unsigned)idx, i = ij / ul, j = ij - i * ul;
          for (int hh = wiw; hh < 8; hh += 4) {
            p.out[((size_t)hh * p.L + i) * p.stride + j] = Ys16[hh * 64 + r];
            if (j == ul - 1) {
              for (int pad = p.L; pad < p.stride; ++pad)
                p.out[((size_t)hh * p.L + i) * p.stride + pad] = __float2half(0.f);
            }
          }
        }
      }
    }
  }
  if constexpr (TMA_OUT) {
    if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
  }
#endif
}
#else
;
#endif

LF_ONCE_H bool run16H8(bool pair16, const float* x, const float* scale, const float* offset, const half* W, half* out, size_t rows, int L, int stride)
#if LF_BODY_H
{
  static const bool hopper = hopperKernels();
  if (!hopper || !pair16 || L <= 0 || stride < L || rows < (size_t)h90Min() * h90Min() || (rows >> 31) ||
      rows != (size_t)L * L || rows > ((1ULL << 40) - 1) / (2ULL * (uint64_t)C) || (((uintptr_t)x & 15) != 0))
    return false;
  ParamsH8 p{};
  p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, x, { (uint64_t)C, rows, 1 }, { (uint64_t)C * 2, rows * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(W, C, N), { (uint64_t)C, (uint64_t)N, 1 }, { (uint64_t)C * 2, (uint64_t)N * C * 2 },
                    { 64, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.gamma = scale; p.beta = offset; p.out = out; p.rows = (long long)rows; p.tiles = (int)((rows + 63) / 64); p.L = L; p.stride = stride;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  if (stride == L && (rows & 7) == 0 && (((uintptr_t)out & 15) == 0)) {
    p.mo = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, out, { rows, 8, 1 }, { rows * 2, rows * 8 * 2 }, { 64, 8, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
    static LF_TLS bool attrT = false;
    if (!attrT) { smemAttrNamed(lnh90H8K<true>, (size_t)SMEM, "lnh90::lnh90H8K<TMA>"); attrT = true; }
    trunkPdlLaunch<6>(lnh90H8K<true>, dim3((unsigned)std::min((p.tiles + R - 1) / R, sms)), dim3(NTHR), (size_t)SMEM, p);
  } else {
    static LF_TLS bool attrS = false;
    if (!attrS) { smemAttrNamed(lnh90H8K<false>, (size_t)SMEM, "lnh90::lnh90H8K<STR>"); attrS = true; }
    trunkPdlLaunch<6>(lnh90H8K<false>, dim3((unsigned)std::min((p.tiles + R - 1) / R, sms)), dim3(NTHR), (size_t)SMEM, p);
  }
  return true;
}
#else
;
#endif
#else
inline bool run16H8(bool, const float*, const float*, const float*, const half*, half*, size_t, int, int) { return false; }
#endif
}  // namespace lnh90
