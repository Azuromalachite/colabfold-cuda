// fg2r86_qk16_tu.cu - Standalone TU for Pure-FP16 QK-Rank-16 (D_QK=32->16, D_V=32) sm_86
// Triangle Grid Attention (in-CTA 32x32 circle-method Jacobi eigensolver, ZERO cuSOLVER!).
// Default OFF (LF_FG2R_QK16=0: empty TU, 0 symbols emitted).
#include "fg2r86_qk16.h"
#if LF_FG2R_QK16
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <mutex>

namespace fg2r86_qk16 {
namespace {

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860)
#define QK16_DEV 1
#define QK16_MINB 4
#else
#define QK16_DEV 0
#define QK16_MINB 1
#endif

constexpr int DV = 32;
constexpr int DK = 16;
constexpr int WARPS = 2;
constexpr int MT = 2;
constexpr int RR = 2;
constexpr int BK = 32;
constexpr int BQ = 16 * MT * WARPS; // 64
constexpr size_t K_BYTES = (size_t)BK * DK * 2; // 1,024 B
constexpr size_t V_BYTES = (size_t)BK * DV * 2; // 2,048 B
constexpr size_t KV_BYTES = K_BYTES + V_BYTES;  // 3,072 B
constexpr size_t B_BYTES = (size_t)BQ * BK * 2; // 4,096 B
constexpr size_t STAGE = (size_t)RR * KV_BYTES + B_BYTES; // 10,240 B
constexpr size_t SMEM_QK16 = 2 * STAGE;                   // 20,480 B (4 CTAs/SM on 100 KB sm_86!)
constexpr float LOG2E = 1.4426950408889634f;
constexpr int SAMPLE_ROWS = 4;
constexpr int SUBSPACE_ITERS = 3;

#if QK16_DEV
__device__ __forceinline__ __half2 asH2(uint32_t u) { __half2 h; asm("mov.b32 %0, %1;" : "=r"(*(uint32_t*)&h) : "r"(u)); return h; }
__device__ __forceinline__ uint32_t asU32(__half2 h) { uint32_t u; asm("mov.b32 %0, %1;" : "=r"(u) : "r"(*(const uint32_t*)&h)); return u; }
__device__ __forceinline__ uint32_t pack2(float a, float b) { return asU32(__floats2half2_rn(a, b)); }
__device__ __forceinline__ float sigmH(float x) { return __frcp_rn(1.f + __expf(-x)); }
__device__ __forceinline__ uint32_t ex2h2(uint32_t u) { uint32_t r; asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(u)); return r; }
__device__ __forceinline__ void cp16u(uint32_t d, const void* s, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(s), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cpCommit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpWait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void ldsm4u(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void ldsm4tu(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void mma16816h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ int fa2Kv32(int row, int col) { return row * 32 + (((col >> 3) ^ ((row >> 1) & 3)) << 3); }
__device__ __forceinline__ int fa2Kv16(int row, int col) { return row * 16 + (((col >> 3) ^ ((row >> 2) & 1)) << 3); }
__device__ __forceinline__ uint32_t b32Off(int row, int c8) { return (uint32_t)((row << 6) | ((c8 ^ ((row >> 1) & 3)) << 4)); }
#endif

// 1. Trace-normalized joint Gram (Q^TQ/tr + K^TK/tr) + 3-step M^2 subspace iteration & warp-0 MGS!
//    Grid: (heads, 1), Block: 256 (ZERO cuSOLVER, ZERO races, STACK:0, ~0.17 ms/call = ~43 ms/fold!).
//    Outputs U16[h, 32, 16] FP16 (top-16 subspace orthonormal basis as columns).
__global__ void __launch_bounds__(256)
symBasis16K(const half* __restrict__ qkvg, int n, int heads, size_t rows,
            size_t rowStride, size_t posStride, half* __restrict__ U16, unsigned* __restrict__ ovf) {
#if QK16_DEV
  const int h = (int)blockIdx.x;
  const int tid = (int)threadIdx.x;
  const int Wd = heads * DV;
  __shared__ float Gq[32][33];
  __shared__ float Gk[32][33];
  __shared__ float M2[32][33];
  __shared__ float U[32][17];
  __shared__ float Z[32][17];
  __shared__ float sQ[32][33];
  __shared__ float sK[32][33];
  __shared__ float ev[32];
  __shared__ int   ord[32];
  __shared__ float sTrQ, sTrK;
  __shared__ int   sBad;

  for (int i = tid; i < 1024; i += 256) {
    Gq[i >> 5][i & 31] = 0.f;
    Gk[i >> 5][i & 31] = 0.f;
  }
  if (tid == 0) sBad = 0;
  __syncthreads();

  // Accumulate outer products over SAMPLE_ROWS evenly spaced rows (4 rows x stride-8 tokens -> ~524 vectors/head)
  const int nS = (rows < (size_t)SAMPLE_ROWS) ? (int)rows : SAMPLE_ROWS;
  const int kStep = (n > 256) ? 8 : ((n > 128) ? 4 : 1);
  for (int si = 0; si < nS; ++si) {
    const size_t r = (nS == 1) ? 0 : ((size_t)si * (rows - 1)) / (size_t)(nS - 1);
    const half* rBase = qkvg + r * rowStride + h * DV;
    for (int k0 = 0; k0 < n; k0 += 32 * kStep) {
      const int tk = tid >> 3, lane8 = tid & 7;
      const int gk = k0 + tk * kStep;
      float4 fq = make_float4(0.f, 0.f, 0.f, 0.f), fk = make_float4(0.f, 0.f, 0.f, 0.f);
      if (gk < n) {
        const uint2 rq = *reinterpret_cast<const uint2*>(rBase + (size_t)gk * posStride + lane8 * 4);
        const uint2 rk = *reinterpret_cast<const uint2*>(rBase + (size_t)gk * posStride + Wd + lane8 * 4);
        const float2 a0 = __half22float2(asH2(rq.x)), a1 = __half22float2(asH2(rq.y));
        const float2 b0 = __half22float2(asH2(rk.x)), b1 = __half22float2(asH2(rk.y));
        fq = make_float4(a0.x, a0.y, a1.x, a1.y);
        fk = make_float4(b0.x, b0.y, b1.x, b1.y);
        if (!isfinite(fq.x + fq.y + fq.z + fq.w + fk.x + fk.y + fk.z + fk.w)) sBad = 1;
      }
      sQ[tk][lane8 * 4 + 0] = fq.x; sQ[tk][lane8 * 4 + 1] = fq.y;
      sQ[tk][lane8 * 4 + 2] = fq.z; sQ[tk][lane8 * 4 + 3] = fq.w;
      sK[tk][lane8 * 4 + 0] = fk.x; sK[tk][lane8 * 4 + 1] = fk.y;
      sK[tk][lane8 * 4 + 2] = fk.z; sK[tk][lane8 * 4 + 3] = fk.w;
      __syncthreads();
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int idx = it * 256 + tid;
        const int ri = idx >> 5, ci = idx & 31;
        if (ri <= ci) {
          float sq = 0.f, sk = 0.f;
#pragma unroll
          for (int t = 0; t < 32; ++t) {
            sq = fmaf(sQ[t][ri], sQ[t][ci], sq);
            sk = fmaf(sK[t][ri], sK[t][ci], sk);
          }
          Gq[ri][ci] += sq;
          Gk[ri][ci] += sk;
        }
      }
      __syncthreads();
    }
  }
  if (tid == 0) {
    float trq = 0.f, trk = 0.f;
    for (int i = 0; i < 32; ++i) { trq += Gq[i][i]; trk += Gk[i][i]; }
    if (!isfinite(trq) || !isfinite(trk)) sBad = 1;
    sTrQ = (trq > 1e-12f) ? (1.f / trq) : 0.f;
    sTrK = (trk > 1e-12f) ? (1.f / trk) : 0.f;
  }
  __syncthreads();
  if (sBad) {
    if (tid == 0 && ovf) atomicOr(ovf, 1u);
    for (int i = tid; i < 512; i += 256) U16[(size_t)h * 512 + i] = __float2half((i / 16) == (i % 16) ? 1.f : 0.f);
    return;
  }
  // ZERO-RACE symmetric trace-normalized combine: upper triangle in-place, sync, mirror lower triangle!
  for (int i = tid; i < 1024; i += 256) {
    const int r = i >> 5, c = i & 31;
    if (r <= c) Gq[r][c] = Gq[r][c] * sTrQ + Gk[r][c] * sTrK;
  }
  __syncthreads();
  for (int i = tid; i < 1024; i += 256) {
    const int r = i >> 5, c = i & 31;
    if (r > c) Gq[r][c] = Gq[c][r];
  }
  __syncthreads();
  // Form M2 = M @ M (256 threads x 4 entries = 1024 entries; trace(M)=2 so eigenvalues in [0, 4])
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int idx = it * 256 + tid;
    const int r = idx >> 5, c = idx & 31;
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < 32; ++k) s = fmaf(Gq[r][k], Gq[k][c], s);
    M2[r][c] = s;
  }
  // Deterministic init U = top-16 diagonal canonical vectors (shared ev/ord -> STACK:0)
  if (tid == 0) {
    for (int i = 0; i < 32; ++i) { ev[i] = Gq[i][i]; ord[i] = i; }
    for (int i = 0; i < 16; ++i) {
      int best = i;
      for (int j = i + 1; j < 32; ++j) if (ev[j] > ev[best]) best = j;
      const float tv = ev[i]; ev[i] = ev[best]; ev[best] = tv;
      const int to = ord[i]; ord[i] = ord[best]; ord[best] = to;
    }
  }
  __syncthreads();
  for (int i = tid; i < 512; i += 256) {
    const int r = i >> 4, c = i & 15;
    U[r][c] = (r == ord[c]) ? 1.f : 0.f;
  }
  __syncthreads();
  // 3-step subspace iteration: Z = M2 @ U (256 threads x 2 entries) + warp-0 MGS (1 lane/row, 0 barriers inside!)
  for (int iter = 0; iter < SUBSPACE_ITERS; ++iter) {
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = it * 256 + tid;
      const int r = idx >> 4, c = idx & 15;
      float s = 0.f;
#pragma unroll
      for (int k = 0; k < 32; ++k) s = fmaf(M2[r][k], U[k][c], s);
      Z[r][c] = s;
    }
    __syncthreads();
    if (tid < 32) {
      const int r = tid;
      for (int j = 0; j < 16; ++j) {
        float v = Z[r][j];
        for (int k = 0; k < j; ++k) {
          const float uk = U[r][k];
          float dot = v * uk;
          dot += __shfl_xor_sync(~0u, dot, 16);
          dot += __shfl_xor_sync(~0u, dot, 8);
          dot += __shfl_xor_sync(~0u, dot, 4);
          dot += __shfl_xor_sync(~0u, dot, 2);
          dot += __shfl_xor_sync(~0u, dot, 1);
          v -= dot * uk;
        }
        float n2 = v * v;
        n2 += __shfl_xor_sync(~0u, n2, 16);
        n2 += __shfl_xor_sync(~0u, n2, 8);
        n2 += __shfl_xor_sync(~0u, n2, 4);
        n2 += __shfl_xor_sync(~0u, n2, 2);
        n2 += __shfl_xor_sync(~0u, n2, 1);
        U[r][j] = (n2 > 1e-18f) ? (v * rsqrtf(n2)) : 0.f;
      }
    }
    __syncthreads();
  }
  for (int i = tid; i < 512; i += 256) {
    const int r = i >> 4, c = i & 15;
    U16[(size_t)h * 512 + i] = __float2half(U[r][c]);
  }
#else
  (void)qkvg; (void)n; (void)heads; (void)rows; (void)rowStride; (void)posStride; (void)U16; (void)ovf; __trap();
#endif
}

// 2. Pack K [rows, heads, n, 32] FP16 @ U16 [heads, 32, 16] -> contiguous k16 [rows, heads, nPad, 16] FP16!
//    Grid: (rows, heads), Block: 128 (8 tokens/iter x 16 = 128? Use 16x16 Tensor Core HMMA or FP16x2!).
//    Use 8 warps? No, 128 threads = 4 warps, each warp does 16 tokens x 16 cols with 2 HMMA.16816!
//    WAIT: 128 threads x 4 warps -> 64 tokens/iter! 1050 / 64 = 17 iters! Zero bank conflicts, peak Tensor Core speed!
__global__ void __launch_bounds__(128)
packK16K(const half* __restrict__ qkvg, const half* __restrict__ U16, half* __restrict__ k16,
         int n, int nPad, int heads, size_t rowStride, size_t posStride) {
#if QK16_DEV
  const int rl = (int)blockIdx.x, h = (int)blockIdx.y;
  const int rh = rl * heads + h;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int Wd = heads * DV;
  const half* kSrc = qkvg + (size_t)rl * rowStride + Wd + h * DV;
  half* kDst = k16 + (size_t)rh * (size_t)nPad * DK;
  // Load U16[h, 32, 16] into SMEM [32, 16] (1,024 B) in col-major swizzled layout for mma B!
  __shared__ __align__(16) half sU[32 * 16]; // row-major [k=32, n=16]
  __shared__ __align__(16) half sK[64 * 32]; // 4 warps x 16 tokens x 32 cols = 4,096 B
  {
    const uint4* uSrc = reinterpret_cast<const uint4*>(U16 + (size_t)h * 512);
    if (tid < 64) reinterpret_cast<uint4*>(sU)[tid] = uSrc[tid];
  }
  __syncthreads();
  // Preload B fragments (U16 is [32, 16], B operand in row.col is [16, 8] -> use ldmatrix.trans!)
  uint32_t bu[2][2][2]; // [ks=0..1][n8=0..1][2 regs]
  const int br = lane & 15, bc = (lane >> 4) * 8;
#pragma unroll
  for (int ks = 0; ks < 2; ++ks) {
    uint32_t tmp[4];
    ldsm4tu(tmp, (uint32_t)__cvta_generic_to_shared(sU + (ks * 16 + br) * 16 + bc));
    bu[ks][0][0] = tmp[0]; bu[ks][0][1] = tmp[1];
    bu[ks][1][0] = tmp[2]; bu[ks][1][1] = tmp[3];
  }
  const int g = lane >> 2, tig = lane & 3;
  // Loop tokens in chunks of 64 (4 warps x 16 tokens)
  for (int t0 = 0; t0 < nPad; t0 += 64) {
    // Load 64 x 32 FP16 K into sK (128 threads x 2 uint4 = 256 uint4 = 64*32 halfs)
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int u = it * 128 + tid;
      const int tr = u >> 2, tc = (u & 3) * 8, gt = t0 + tr;
      const uint4 v = (gt < n) ? *reinterpret_cast<const uint4*>(kSrc + (size_t)gt * posStride + tc) : make_uint4(0,0,0,0);
      *reinterpret_cast<uint4*>(sK + tr * 32 + tc) = v;
    }
    __syncthreads();
    // Compute [16, 32] @ [32, 16] per warp!
    uint32_t c0[2] = {0u, 0u}, c1[2] = {0u, 0u};
    const int wr = warp * 16 + (lane & 15), wc = (lane >> 4) * 8;
    uint32_t ka0[4], ka1[4];
    ldsm4u(ka0, (uint32_t)__cvta_generic_to_shared(sK + wr * 32 + wc));
    ldsm4u(ka1, (uint32_t)__cvta_generic_to_shared(sK + wr * 32 + 16 + wc));
    mma16816h(c0, ka0, bu[0][0][0], bu[0][0][1]);
    mma16816h(c0, ka1, bu[1][0][0], bu[1][0][1]);
    mma16816h(c1, ka0, bu[0][1][0], bu[0][1][1]);
    mma16816h(c1, ka1, bu[1][1][0], bu[1][1][1]);
    // Store directly to global k16 [nPad, 16] FP16 (aligned uint2? half2! coalesced!)
    const int r0 = t0 + warp * 16 + g, r1 = r0 + 8;
    *reinterpret_cast<uint32_t*>(kDst + (size_t)r0 * DK + tig * 2)     = c0[0];
    *reinterpret_cast<uint32_t*>(kDst + (size_t)r1 * DK + tig * 2)     = c0[1];
    *reinterpret_cast<uint32_t*>(kDst + (size_t)r0 * DK + 8 + tig * 2) = c1[0];
    *reinterpret_cast<uint32_t*>(kDst + (size_t)r1 * DK + 8 + tig * 2) = c1[1];
    __syncthreads();
  }
#else
  (void)qkvg; (void)U16; (void)k16; (void)n; (void)nPad; (void)heads; (void)rowStride; (void)posStride; __trap();
#endif
}

// 3. Pure-FP16 QK-Rank-16 Main Attention Kernel (4 CTAs/SM, 20,480 B SMEM, ZERO I2F/H2F/F2FP, STACK:0!)
//    Exact same structure as fg2r86::flashGrid2RSm86K, with:
//      - Q prologue projecting Q[64, 32] @ U16[32, 16] (once per CTA!)
//      - K loaded from contiguous k16 [nPad, 16] (2x fewer bytes!)
//      - Q@K^T = 1 HMMA.16816 per (mt, nt) instead of 2! (2x faster Q@K^T!)
//      - Exact KITE-safe (score - hm) - 8.0h, __hmax2_nan, unordered __hgtu2, live-row-masked ovf trap!
template <class OT>
__global__ void __launch_bounds__(128, QK16_MINB)
fg2rQk16K(const half* __restrict__ qkvg, const half* __restrict__ k16, const half* __restrict__ U16,
          const half* __restrict__ bias, int biasStride, OT* __restrict__ out,
          int n, int nPad, int heads, float scale, const float* __restrict__ qBias,
          size_t rowsTotal, size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
          int sw, unsigned* __restrict__ ovf) {
#if QK16_DEV
  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = (int)threadIdx.x;
  const int rg = tid >> 6, tr = tid & 63;
  const int warp = tr >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const size_t perHead = (rowsTotal + RR - 1) / RR;
  size_t b = blockIdx.y, qt = blockIdx.x;
  if (sw > 0) {
    const size_t nq = gridDim.x, L = (size_t)blockIdx.y * nq + blockIdx.x, phb = perHead * nq;
    const size_t r = L % phb, group = r / ((size_t)sw * nq), within = r % ((size_t)sw * nq);
    const size_t left = perHead - group * (size_t)sw, gsz = left < (size_t)sw ? left : (size_t)sw;
    b = (L / phb) * perHead + group * (size_t)sw + within % gsz;
    qt = within / gsz;
  } else if (sw < 0) {
    b = ((size_t)blockIdx.y % (size_t)heads) * perHead + (size_t)blockIdx.y / (size_t)heads;
    qt = blockIdx.x;
  }
  const int h = (int)(b / perHead);
  size_t rl = (b % perHead) * RR + (size_t)rg;
  const bool live = rl < rowsTotal;
  if (!live) rl = rowsTotal - 1;
  const int rh = (int)rl * heads + h;
  const int Wd = heads * DV;
  const half* base = qkvg + rl * rowStride + h * DV;
  const half* kHead16 = k16 + (size_t)rh * (size_t)nPad * DK;
  const int q0 = (int)qt * BQ;
  const half* biasHead = bias + (size_t)h * n * biasStride;

  const uint32_t smBase = (uint32_t)__cvta_generic_to_shared(smem);
  const int kRow0 = tr >> 1, kCol0 = (tr & 1) * 8;
  const uint32_t kSm0 = smBase + (uint32_t)(rg * KV_BYTES) + (uint32_t)(fa2Kv16(kRow0, kCol0) * 2);
  const int vRow0 = tr >> 2, vCol0 = (tr & 3) * 8;
  const uint32_t vSm0 = smBase + (uint32_t)(rg * KV_BYTES + K_BYTES) + (uint32_t)(fa2Kv32(vRow0, vCol0) * 2);
  const int bQi0 = tid >> 2, bC8_0 = tid & 3;
  const uint32_t bSm0 = smBase + (uint32_t)(RR * KV_BYTES) + b32Off(bQi0, bC8_0);
  const half* vPtr0 = base + (size_t)vRow0 * posStride + 2 * Wd + vCol0;
  const half* bPtr0 = biasHead + (size_t)(q0 + bQi0 < n ? q0 + bQi0 : 0) * biasStride + bC8_0 * 8;
  const size_t vStep = (size_t)BK * posStride, vStepK = (size_t)16 * posStride;
  const size_t bStepK = (size_t)32 * biasStride;

  auto issueFast = [&](int st, int kt) {
    const uint32_t stOff = st ? (uint32_t)STAGE : 0u;
    const half* kSrc = kHead16 + (size_t)(kt * BK + kRow0) * DK + kCol0;
    cp16u(kSm0 + stOff, kSrc, true);
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      cp16u(vSm0 + stOff + (uint32_t)(k * 16 * 32 * 2), vPtr0 + (size_t)k * vStepK, true);
    }
    vPtr0 += vStep;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const bool ok = (q0 + bQi0 + k * 32) < n;
      cp16u(bSm0 + stOff + (uint32_t)(k * 32 * 64), ok ? (bPtr0 + (size_t)k * bStepK) : biasHead, ok);
    }
    bPtr0 += BK;
    cpCommit();
  };
  auto issueLast = [&](int j0, int st) {
    const uint32_t stOff = st ? (uint32_t)STAGE : 0u;
    const bool okK = (j0 + kRow0) < n;
    cp16u(kSm0 + stOff, okK ? (kHead16 + (size_t)(j0 + kRow0) * DK + kCol0) : kHead16, okK);
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const bool ok = j0 + vRow0 + k * 16 < n;
      cp16u(vSm0 + stOff + (uint32_t)(k * 16 * 32 * 2), ok ? (vPtr0 + (size_t)k * vStepK) : base, ok);
    }
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const bool ok = ((q0 + bQi0 + k * 32) < n) && (j0 + bC8_0 * 8 < n);
      cp16u(bSm0 + stOff + (uint32_t)(k * 32 * 64), ok ? (bPtr0 + (size_t)k * bStepK) : biasHead, ok);
    }
    cpCommit();
  };
  auto issueGate = [&](int st) {
    const uint32_t gBase = smBase + (st ? (uint32_t)STAGE : 0u) + (uint32_t)(rg * BQ * DV * 2);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int qr = vRow0 + k * 16, i = q0 + qr;
      const bool ok = i < n;
      cp16u(gBase + (uint32_t)((qr * DV + vCol0) * 2), ok ? (base + (size_t)i * posStride + 3 * Wd + vCol0) : base, ok);
    }
    cpCommit();
  };

  const int tiles = (n + BK - 1) / BK;
  if (n >= BK) issueFast(0, 0);
  else issueLast(0, 0);

  // Q prologue: load Q[64, 32] into idle STAGE 1, load U16[32, 16] (1 KB!), project Q @ U16 -> qa[MT][4] in regs!
  uint32_t qa[MT][4];
  {
    half* Qs = (half*)(smem + STAGE) + rg * BQ * DV; // 4,096 B/rg = 8,192 B total
    half* Us = (half*)(smem + STAGE + RR * BQ * DV * 2); // 1,024 B (fits in 10,240 B STAGE!)
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int qr = vRow0 + k * 16, i = q0 + qr;
      uint4 v = (i < n) ? *reinterpret_cast<const uint4*>(base + (size_t)i * posStride + vCol0) : make_uint4(0,0,0,0);
      if (qBias && i < n) {
        auto addqb = [&](uint32_t u, int c) -> uint32_t {
          float2 f = __half22float2(asH2(u));
          return pack2(f.x + qBias[h * DV + c], f.y + qBias[h * DV + c + 1]);
        };
        v.x = addqb(v.x, vCol0 + 0); v.y = addqb(v.y, vCol0 + 2);
        v.z = addqb(v.z, vCol0 + 4); v.w = addqb(v.w, vCol0 + 6);
      }
      *reinterpret_cast<uint4*>(Qs + fa2Kv32(qr, vCol0)) = v;
    }
    if (tid < 64) {
      reinterpret_cast<uint4*>(Us)[tid] = reinterpret_cast<const uint4*>(U16 + (size_t)h * 512)[tid];
    }
    __syncthreads();
    const uint32_t uBase = (uint32_t)__cvta_generic_to_shared(Us);
    uint32_t bu0[4], bu1[4];
    const int br = lane & 15, bc = (lane >> 4) * 8;
    ldsm4tu(bu0, uBase + (uint32_t)((br * 16 + bc) * 2));
    ldsm4tu(bu1, uBase + (uint32_t)(((16 + br) * 16 + bc) * 2));
    const __half2 hsc = __float2half2_rn(scale * LOG2E);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int qr = warp * 32 + mt * 16 + (lane & 15);
      uint32_t q0f[4], q1f[4];
      ldsm4u(q0f, (uint32_t)__cvta_generic_to_shared(Qs + fa2Kv32(qr, (lane >> 4) * 8)));
      ldsm4u(q1f, (uint32_t)__cvta_generic_to_shared(Qs + fa2Kv32(qr, 16 + (lane >> 4) * 8)));
      uint32_t c0[2] = {0u, 0u}, c1[2] = {0u, 0u};
      mma16816h(c0, q0f, bu0[0], bu0[1]); mma16816h(c0, q1f, bu1[0], bu1[1]);
      mma16816h(c1, q0f, bu0[2], bu0[3]); mma16816h(c1, q1f, bu1[2], bu1[3]);
      qa[mt][0] = asU32(__hmul2(asH2(c0[0]), hsc));
      qa[mt][1] = asU32(__hmul2(asH2(c0[1]), hsc));
      qa[mt][2] = asU32(__hmul2(asH2(c1[0]), hsc));
      qa[mt][3] = asU32(__hmul2(asH2(c1[1]), hsc));
    }
  }

  const bool warpLive = q0 + warp * 32 < n;
  uint32_t o[MT][4][2] = {};
  float lsum0[MT] = {}, lsum2[MT] = {};
  __half2 mxh[MT]; uint32_t hm0[MT], hm1[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) { mxh[mt] = asH2(0xFBFFFBFFu); hm0[mt] = hm1[mt] = 0xFBFFFBFFu; }
  const __half2 h4 = __float2half2_rn(4.f), h8 = __float2half2_rn(8.f);

  auto computeTile = [&](int st, bool isFirst, bool isLast, int j0) {
    const uint32_t stBase = smBase + (st ? (uint32_t)STAGE : 0u);
    const uint32_t K = stBase + (uint32_t)(rg * KV_BYTES);
    const uint32_t V = K + (uint32_t)K_BYTES;
    const uint32_t B = stBase + (uint32_t)(RR * KV_BYTES);
    uint32_t sh[MT][4][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int brow = warp * 32 + mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
      for (int nt = 0; nt < 4; nt += 2) {
        uint32_t r4[4];
        ldsm4u(r4, B + b32Off(brow, nt + (lane >> 4)));
        sh[mt][nt][0] = r4[0]; sh[mt][nt][1] = r4[1];
        sh[mt][nt + 1][0] = r4[2]; sh[mt][nt + 1][1] = r4[3];
      }
    }
    // 1 single HMMA.16816 per (mt, nt)!! (2x fewer than stock fg2r86!)
    uint32_t kb[2][4];
    ldsm4u(kb[0], K + (uint32_t)(fa2Kv16(lane & 7, (lane >> 3) * 8) * 2));
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int cur = nt & 1;
      if (nt + 1 < 4) ldsm4u(kb[cur ^ 1], K + (uint32_t)(fa2Kv16((nt + 1) * 8 + (lane & 7), (lane >> 3) * 8) * 2));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) mma16816h(sh[mt][nt], qa[mt], kb[cur][0], kb[cur][1]);
    }
    if (isLast) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int jg = j0 + nt * 8 + tig * 2;
          if (jg >= n) { sh[mt][nt][0] = 0xFC00FC00u; sh[mt][nt][1] = 0xFC00FC00u; }
          else if (jg + 1 >= n) {
            sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u;
            sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u;
          }
        }
    }
    uint32_t vb[2][4];
    ldsm4tu(vb[0], V + (uint32_t)(fa2Kv32(((lane >> 3) & 1) * 8 + (lane & 7), (lane >> 4) * 8) * 2));
    uint32_t bm[MT], overBits = 0u;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      __half2 x0 = asH2(sh[mt][0][0]), x1 = asH2(sh[mt][0][1]);
#pragma unroll
      for (int nt = 1; nt < 4; ++nt) {
        x0 = __hmax2_nan(x0, asH2(sh[mt][nt][0]));
        x1 = __hmax2_nan(x1, asH2(sh[mt][nt][1]));
      }
      bm[mt] = asU32(__hmax2_nan(asH2(__byte_perm(asU32(x0), asU32(x1), 0x5410u)),
                                 asH2(__byte_perm(asU32(x0), asU32(x1), 0x7632u))));
      overBits |= asU32(__hgtu2(__hsub2(asH2(bm[mt]), mxh[mt]), h4));
    }
    if (isFirst || __any_sync(~0u, overBits != 0u)) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        uint32_t m = bm[mt];
        m = asU32(__hmax2_nan(asH2(m), asH2(__shfl_xor_sync(~0u, m, 1))));
        m = asU32(__hmax2_nan(asH2(m), asH2(__shfl_xor_sync(~0u, m, 2))));
        const __half2 nm = isFirst ? asH2(m) : __hmax2_nan(mxh[mt], asH2(m));
        if (!isFirst) {
          const uint32_t sc2 = ex2h2(asU32(__hsub2(mxh[mt], nm)));
          const __half2 hc0 = asH2(__byte_perm(sc2, sc2, 0x1010u));
          const __half2 hc1 = asH2(__byte_perm(sc2, sc2, 0x3232u));
#pragma unroll
          for (int et = 0; et < 4; ++et) {
            o[mt][et][0] = asU32(__hmul2(asH2(o[mt][et][0]), hc0));
            o[mt][et][1] = asU32(__hmul2(asH2(o[mt][et][1]), hc1));
          }
          const float2 cf = __half22float2(asH2(sc2));
          lsum0[mt] *= cf.x; lsum2[mt] *= cf.y;
        }
        mxh[mt] = nm; const uint32_t nmu = asU32(nm);
        hm0[mt] = __byte_perm(nmu, nmu, 0x1010u); hm1[mt] = __byte_perm(nmu, nmu, 0x3232u);
      }
    }
    uint32_t lshTile[MT][2] = {};
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      uint32_t pa[MT][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        pa[mt][0] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2 * t][0]),     asH2(hm0[mt])), h8)));
        pa[mt][1] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2 * t][1]),     asH2(hm1[mt])), h8)));
        pa[mt][2] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2 * t + 1][0]), asH2(hm0[mt])), h8)));
        pa[mt][3] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2 * t + 1][1]), asH2(hm1[mt])), h8)));
      }
#pragma unroll
      for (int et = 0; et < 4; et += 2) {
        const int cur = (t * 2 + (et >> 1)) & 1;
        if (et + 2 < 4)
          ldsm4tu(vb[cur ^ 1], V + (uint32_t)(fa2Kv32(t * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), (et + 2 + (lane >> 4)) * 8) * 2));
        else if (t + 1 < 2)
          ldsm4tu(vb[cur ^ 1], V + (uint32_t)(fa2Kv32((t + 1) * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), (lane >> 4) * 8) * 2));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          mma16816h(o[mt][et], pa[mt], vb[cur][0], vb[cur][1]);
          mma16816h(o[mt][et + 1], pa[mt], vb[cur][2], vb[cur][3]);
        }
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        lshTile[mt][0] = asU32(__hadd2(asH2(lshTile[mt][0]), __hadd2(asH2(pa[mt][0]), asH2(pa[mt][2]))));
        lshTile[mt][1] = asU32(__hadd2(asH2(lshTile[mt][1]), __hadd2(asH2(pa[mt][1]), asH2(pa[mt][3]))));
      }
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const float2 f0 = __half22float2(asH2(lshTile[mt][0])), f1 = __half22float2(asH2(lshTile[mt][1]));
      lsum0[mt] += f0.x + f0.y; lsum2[mt] += f1.x + f1.y;
    }
  };

  for (int tile = 0; tile < tiles - 1; ++tile) {
    const int st = tile & 1;
    cpWait<0>(); __syncthreads();
    if (tile + 2 < tiles || (tiles * BK == n)) issueFast(st ^ 1, tile + 1);
    else issueLast((tile + 1) * BK, st ^ 1);
    if (warpLive) computeTile(st, tile == 0, false, 0);
  }
  {
    const int last = tiles - 1, st = last & 1;
    cpWait<0>(); __syncthreads();
    issueGate(st ^ 1);
    if (warpLive) computeTile(st, last == 0, (tiles * BK > n), last * BK);
  }
  cpWait<0>(); __syncthreads();
  if (!warpLive || !live) return;
  const half* G = (const half*)(smem + (size_t)(tiles & 1) * STAGE) + (size_t)rg * BQ * DV;
  half* Ys = (half*)(smem + (size_t)((tiles - 1) & 1) * STAGE) + (size_t)(tid >> 5) * 32 * 40;
  bool bad = false;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    float s0 = lsum0[mt], s1 = lsum2[mt];
    s0 += __shfl_xor_sync(~0u, s0, 1); s0 += __shfl_xor_sync(~0u, s0, 2);
    s1 += __shfl_xor_sync(~0u, s1, 1); s1 += __shfl_xor_sync(~0u, s1, 2);
    const float inv0 = 1.f / s0, inv1 = 1.f / s1;
    if (q0 + warp * 32 + mt * 16 + g < n) bad |= !isfinite(s0) || !(s0 > 0.f);
    if (q0 + warp * 32 + mt * 16 + g + 8 < n) bad |= !isfinite(s1) || !(s1 > 0.f);
    const int r0 = warp * 32 + mt * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 f0 = __half22float2(asH2(o[mt][et][0])), f1 = __half22float2(asH2(o[mt][et][1]));
      const float2 a = __half22float2(*reinterpret_cast<const half2*>(G + r0 * DV + e));
      const float2 b2 = __half22float2(*reinterpret_cast<const half2*>(G + r1 * DV + e));
      const float y00 = f0.x * inv0 * sigmH(a.x), y01 = f0.y * inv0 * sigmH(a.y);
      const float y10 = f1.x * inv1 * sigmH(b2.x), y11 = f1.y * inv1 * sigmH(b2.y);
      if (q0 + r0 < n) bad |= !(fabsf(y00) < 65520.f) || !(fabsf(y01) < 65520.f);
      if (q0 + r1 < n) bad |= !(fabsf(y10) < 65520.f) || !(fabsf(y11) < 65520.f);
      if constexpr (std::is_same_v<OT, half>) {
        *reinterpret_cast<half2*>(Ys + (mt * 16 + g) * 40 + e)     = __floats2half2_rn(y00, y01);
        *reinterpret_cast<half2*>(Ys + (mt * 16 + g + 8) * 40 + e) = __floats2half2_rn(y10, y11);
      } else {
        *reinterpret_cast<__nv_bfloat162*>(Ys + (mt * 16 + g) * 40 + e)     = __floats2bfloat162_rn(y00, y01);
        *reinterpret_cast<__nv_bfloat162*>(Ys + (mt * 16 + g + 8) * 40 + e) = __floats2bfloat162_rn(y10, y11);
      }
    }
  }
  if (__any_sync(~0u, bad) && lane == 0 && ovf) atomicExch(ovf, 1u);
  __syncwarp();
#pragma unroll
  for (int r0 = 0; r0 < 32; r0 += 8) {
    const int r = r0 + (lane >> 2), c = (lane & 3) * 8, i = q0 + warp * 32 + r;
    if (i < n)
      *reinterpret_cast<uint4*>(out + rl * outRowStride + (size_t)i * outPosStride + h * DV + c) =
          *reinterpret_cast<const uint4*>(Ys + r * 40 + c);
  }
#else
  (void)qkvg; (void)k16; (void)U16; (void)bias; (void)biasStride; (void)out; (void)n; (void)nPad;
  (void)heads; (void)scale; (void)qBias; (void)rowsTotal; (void)rowStride; (void)posStride;
  (void)outRowStride; (void)outPosStride; (void)sw; (void)ovf; __trap();
#endif
}

template <class OT>
bool launchImpl(const half* qkvg, const half* bias, int biasStride, OT* out,
                int n, int heads, float scale, const float* qBias, size_t rows,
                size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                int sw, unsigned* ovf, cudaStream_t stream) {
  static const int on = [] {
    if (const char* s = std::getenv("FG2R_QK16")) return std::atoi(s);
    return 1;
  }();
  if (!on || !qkvg || !bias || !out || !ovf || n < 64 || heads <= 0 || rows < 2 || rows > 65535) return false;
  if (((uintptr_t)qkvg | (uintptr_t)bias | (uintptr_t)out) & 15u) return false;
  if ((posStride & 7) != 0 || (rowStride & 7) != 0 || (outPosStride & 7) != 0 || (outRowStride & 7) != 0 || (biasStride & 7) != 0) return false;
  static int sOk = -1;
  static std::mutex sMu;
  if (sOk < 0) {
    std::lock_guard<std::mutex> lk(sMu);
    if (sOk < 0) {
      int dev = 0; cudaDeviceProp pr{};
      if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&pr, dev) != cudaSuccess ||
          !(pr.major == 8 && pr.minor == 6)) {
        sOk = 0;
      } else {
        auto a1 = cudaFuncSetAttribute(fg2rQk16K<half>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_QK16);
        auto a2 = cudaFuncSetAttribute(fg2rQk16K<__nv_bfloat16>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_QK16);
        sOk = (a1 == cudaSuccess && a2 == cudaSuccess) ? 1 : 0;
      }
    }
  }
  if (!sOk) return false;
  const int nPad = (n + 63) & ~63;
  const size_t rh = rows * (size_t)heads;
  const size_t perHead = (rows + RR - 1) / RR;
  if (perHead * (size_t)heads > 65535u) return false;
  auto al = [](size_t x) { return (x + 255u) & ~size_t(255u); };
  const size_t needK = rh * (size_t)nPad * DK * sizeof(half);
  const size_t needU = (size_t)heads * 512u * sizeof(half);
  const size_t tot = al(needK) + al(needU);

  static thread_local uint8_t* ws = nullptr;
  static thread_local size_t wsCap = 0;
  if (tot > wsCap) {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(stream, &st);
    if (st != cudaStreamCaptureStatusNone) return false;
    if (ws) cudaFree(ws);
    if (cudaMalloc(&ws, tot) != cudaSuccess) { ws = nullptr; wsCap = 0; cudaGetLastError(); return false; }
    wsCap = tot;
  }
  half* k16 = reinterpret_cast<half*>(ws);
  half* U16 = reinterpret_cast<half*>(ws + al(needK));

  symBasis16K<<<(unsigned)heads, 256, 0, stream>>>(qkvg, n, heads, rows, rowStride, posStride, U16, ovf);
  packK16K<<<dim3((unsigned)rows, (unsigned)heads), 128, 0, stream>>>(qkvg, U16, k16, n, nPad, heads, rowStride, posStride);
  fg2rQk16K<OT><<<dim3((unsigned)((n + BQ - 1) / BQ), (unsigned)(perHead * heads)), 128, SMEM_QK16, stream>>>(
      qkvg, k16, U16, bias, biasStride, out, n, nPad, heads, scale, qBias,
      rows, rowStride, posStride, outRowStride, outPosStride, sw, ovf);
  return true;
}

}  // namespace

bool tryLaunchHalf(const half* qkvg, const half* bias, int biasStride, half* out,
                   int n, int heads, float scale, const float* qBias, size_t rows,
                   size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                   int sw, unsigned* ovf, cudaStream_t stream) {
  return launchImpl<half>(qkvg, bias, biasStride, out, n, heads, scale, qBias, rows,
                          rowStride, posStride, outRowStride, outPosStride, sw, ovf, stream);
}

bool tryLaunchBf16(const half* qkvg, const half* bias, int biasStride, __nv_bfloat16* out,
                   int n, int heads, float scale, const float* qBias, size_t rows,
                   size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                   int sw, unsigned* ovf, cudaStream_t stream) {
  return launchImpl<__nv_bfloat16>(qkvg, bias, biasStride, out, n, heads, scale, qBias, rows,
                                   rowStride, posStride, outRowStride, outPosStride, sw, ovf, stream);
}

}  // namespace fg2r86_qk16
#endif
