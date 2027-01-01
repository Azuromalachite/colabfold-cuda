// diffattn80_pvi8_tu.cu - Standalone TU for CuBeans-Evolved Ampere/Ada 4x-Rate
// IMMA.16832.U8S8 P@V Diffusion Attention (D=48, sm_80 / sm_86 / sm_87 / sm_89).
//
// Gated strictly behind LF_DIFF_ATTN80_PVI8 (default 0: compiles to empty TU, 0 kernels).
// Bean v0.5.3 spec: af3/src/bean/diffattn80_pvi8.bean
//
// Pareto winner discovered by CuBeans Stage-2 PT-EMC evolution (fp=adb0254f):
//   - MT=1 (BQ=64), BK=64, KV2B1=0 (Full 2-Stage 26,624 B dyn SMEM, 0 B static SMEM, 1 BAR/tile)
//   - 154 regs, 0 B stack/spills in the original build. Check the register limit as well as SMEM.
//     A100_TEST's sm_80 build used 156 regs per thread. Four 128-thread blocks would need
//     79,872 registers before allocation rounding, so the A100's 65,536 limit allows at most three.
//   - 100% full-compute (zero tile skip, linear tile order) with fused BK=64 tile-local P_tile in [0..255]
//   - Live-row-masked bitwise non-finite pvOvf trap (exact fl90::PV_HACC_OFF rerun contract)
#include "diffattn80_pvi8.h"
#include <atomic>
#include <cmath>
#include <cstring>
#include <mutex>

#if LF_DIFF_ATTN80_PVI8

namespace diffattn80_pvi8 {
namespace {

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (__CUDA_ARCH__ < 900)
#define PVI8_DEV 1
#else
#define PVI8_DEV 0
#endif

[[maybe_unused]] constexpr int D = 48;
[[maybe_unused]] constexpr int MT = 1;
constexpr int BQ = 64 * MT;
constexpr int BK = 64;
[[maybe_unused]] constexpr int NT8 = BK / 8;
[[maybe_unused]] constexpr int NK32 = BK / 32;
[[maybe_unused]] constexpr float LOG2E = 1.44269504088896340736f;

constexpr uint32_t KA_BYTES = (uint32_t)(BK * 64);
constexpr uint32_t KB_BYTES = (uint32_t)(BK * 32);
constexpr uint32_t K_BYTES  = KA_BYTES + KB_BYTES;
constexpr uint32_t V_BYTES  = (uint32_t)(BK * 48);
constexpr uint32_t KV_BYTES = K_BYTES + V_BYTES;
constexpr uint32_t B_BYTES  = (uint32_t)(BQ * BK);
constexpr uint32_t Q_BYTES  = (uint32_t)(BQ * 96);
constexpr uint32_t ST_BYTES = KV_BYTES + B_BYTES;
constexpr size_t SMEM_PVI8 = (size_t)((2u * ST_BYTES > (ST_BYTES + Q_BYTES)) ? (2u * ST_BYTES) : (ST_BYTES + Q_BYTES));

[[maybe_unused]] constexpr int V_CHUNKS = 8;

struct PvI8Args {
  const half*   qkvg;
  const int8_t* biasI8Perm16;
  const half*   biasSc;
  const float*  qBias;
  half*         out;
  int8_t*       vI8T;
  float*        vSc;
  float*        vMu;
  half2*        partMnMx;  // [2, rows * V_CHUNKS, Wd/2] (min then max)
  unsigned*     ovf;
  int n, nPad, heads, rows, biasStride8;
  float scale;
};

#if PVI8_DEV
__device__ __forceinline__ int freshTid() { int r; asm volatile("mov.u32 %0, %%tid.x;" : "=r"(r)); return r; }
__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cpCommit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpWait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void ldsm4(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void mmaH16(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mmaU8S8(int* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mmaU8S8z(int* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {0,0,0,0};\n"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ __half2 asH2(uint32_t u) { __half2 h; asm("mov.b32 %0, %1;" : "=r"(*(uint32_t*)&h) : "r"(u)); return h; }
__device__ __forceinline__ uint32_t asU32(__half2 h) { uint32_t u; asm("mov.b32 %0, %1;" : "=r"(u) : "r"(*(const uint32_t*)&h)); return u; }
__device__ __forceinline__ uint32_t ex2h2(uint32_t u) { uint32_t r; asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(u)); return r; }
__device__ __forceinline__ uint32_t packH2(float a, float b) { return asU32(__floats2half2_rn(a, b)); }
__device__ __forceinline__ float sigmF(float x) { return __frcp_rn(1.f + exp2f(-x * LOG2E)); }
__device__ __forceinline__ int8_t cvtS8(float v) { return (int8_t)max(-127, min(127, __float2int_rn(v))); }
__device__ __forceinline__ bool h2NonFin(uint32_t u) {
  return ((u & 0x7C00u) == 0x7C00u) || ((u & 0x7C000000u) == 0x7C000000u);
}
__device__ __forceinline__ bool fNonFin(float x) {
  return (__float_as_uint(x) & 0x7F800000u) == 0x7F800000u;
}
__device__ __forceinline__ uint32_t packH2toU8x4(uint32_t eLo, uint32_t eHi) {
  const __half2 h255 = __float2half2_rn(255.0f), h1024 = __float2half2_rn(1024.0f);
  const uint32_t u0 = asU32(__hfma2(asH2(eLo), h255, h1024));
  const uint32_t u1 = asU32(__hfma2(asH2(eHi), h255, h1024));
  return __byte_perm(u0, u1, 0x6420u);
}
__device__ __forceinline__ int offA32(int r, int c8) { return r * 32 + ((c8 ^ ((r >> 1) & 3)) << 3); }
__device__ __forceinline__ int offB16(int r, int c8) { return r * 16 + ((c8 ^ ((r >> 2) & 1)) << 3); }
__device__ __forceinline__ int offA32_8(int r, int c16) { return r * 32 + ((c16 ^ ((r >> 2) & 1)) << 4); }
__device__ __forceinline__ uint32_t sw32B(int r, int c16) { return (uint32_t)(r * 32 + ((c16 ^ ((r >> 2) & 1)) << 4)); }
#endif

// ============================================================================
// 1. One-time static perm16 bias quantizer (runs once per fold in prepareTransformer)
// ============================================================================
__global__ void __launch_bounds__(128)
quantBiasPerm16K(const half* __restrict__ biasHalf, int stride16,
                 int8_t* __restrict__ biasI8, half* __restrict__ biasSc, int stride8,
                 int n, int heads) {
#if PVI8_DEV
  const int warp = (int)threadIdx.x >> 5, lane = (int)threadIdx.x & 31;
  const int row = (int)blockIdx.x * 4 + warp;
  if (row >= heads * n) return;
  const half* src = biasHalf + (size_t)row * stride16;
  const int n16 = stride8 >> 4;
  float mx = 0.f;
  uint32_t bad = 0u;
  for (int c16 = lane; c16 < n16; c16 += 32) {
    const int k0 = c16 * 16;
    if (k0 < n) {
      const uint4 v0 = *reinterpret_cast<const uint4*>(src + k0);
      const uint4 v1 = (k0 + 8 < n) ? *reinterpret_cast<const uint4*>(src + k0 + 8) : make_uint4(0, 0, 0, 0);
      auto chk = [&](uint32_t u, int idx) {
        const float2 f = __half22float2(asH2(u));
        if (idx < n) {
          if (fNonFin(f.x)) bad = 1u;
          else mx = fmaxf(mx, fabsf(f.x));
        }
        if (idx + 1 < n) {
          if (fNonFin(f.y)) bad = 1u;
          else mx = fmaxf(mx, fabsf(f.y));
        }
      };
      chk(v0.x, k0 + 0); chk(v0.y, k0 + 2); chk(v0.z, k0 + 4); chk(v0.w, k0 + 6);
      chk(v1.x, k0 + 8); chk(v1.y, k0 + 10); chk(v1.z, k0 + 12); chk(v1.w, k0 + 14);
    }
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) {
    mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
    bad |= __shfl_xor_sync(~0u, bad, o);
  }
  const bool rowBad = (bad != 0u);
  const bool ok = !rowBad && (mx > 1e-6f && !fNonFin(mx));
  const half invH = rowBad ? __ushort_as_half(0x7E00u)
                           : (ok ? __float2half(fminf(mx * (1.f / 127.f), 515.5f)) : __float2half(0.f));
  if (lane == 0) biasSc[row] = invH;
  const float invF = __half2float(invH);
  const bool useSc = ok && (invF > 0.f) && !fNonFin(invF);
  const float qScExact = useSc ? (1.f / invF) : 0.f;

  auto q1 = [&](float v, bool inb) -> uint32_t {
    if (!inb || !useSc) return 0u;
    int q = max(-127, min(127, __float2int_rn(v * qScExact)));
    return (uint32_t)(q & 0xff);
  };
  int8_t* dst = biasI8 + (size_t)row * stride8;
  for (int c16 = lane; c16 < n16; c16 += 32) {
    const int k0 = c16 * 16;
    uint4 out4 = make_uint4(0, 0, 0, 0);
    if (k0 < n) {
      const uint4 v0 = *reinterpret_cast<const uint4*>(src + k0);
      const uint4 v1 = (k0 + 8 < n) ? *reinterpret_cast<const uint4*>(src + k0 + 8) : make_uint4(0, 0, 0, 0);
      auto packP = [&](uint32_t uLo, uint32_t uHi, int iLo, int iHi) -> uint32_t {
        const float2 a = __half22float2(asH2(uLo));
        const float2 b = __half22float2(asH2(uHi));
        return q1(a.x, iLo < n) | (q1(a.y, iLo + 1 < n) << 8) |
               (q1(b.x, iHi < n) << 16) | (q1(b.y, iHi + 1 < n) << 24);
      };
      out4.x = packP(v0.x, v1.x, k0 + 0, k0 + 8);
      out4.y = packP(v0.y, v1.y, k0 + 2, k0 + 10);
      out4.z = packP(v0.z, v1.z, k0 + 4, k0 + 12);
      out4.w = packP(v0.w, v1.w, k0 + 6, k0 + 14);
    }
    *reinterpret_cast<uint4*>(dst + k0) = out4;
  }
#else
  (void)biasHalf; (void)stride16; (void)biasI8; (void)biasSc; (void)stride8; (void)n; (void)heads;
  __trap();
#endif
}

// ============================================================================
// 2. Split-K Coalesced uint4 half2 MinMax V stats + bitwise pvOvf check
//    Grid: (rows * V_CHUNKS, ceil(Wd / 128)) -> 240 CTAs at S=5 H=16.
// ============================================================================
__global__ void __launch_bounds__(256)
statsDiffVK(const PvI8Args p) {
#if PVI8_DEV
  const int rc = (int)blockIdx.x;
  const int rl = rc / V_CHUNKS, ck = rc % V_CHUNKS;
  const int cBase = (int)blockIdx.y * 128;
  const int tid = (int)threadIdx.x;
  const int cLane = tid & 15, tLane = tid >> 4;
  const int Wd = p.heads * D, W4 = 4 * Wd;
  const int cOff = cBase + cLane * 8;
  const half* vRow = p.qkvg + (size_t)rl * (size_t)p.n * W4 + 2 * Wd;
  const int tStart = (ck * p.n) / V_CHUNKS;
  const int tEnd   = ((ck + 1) * p.n) / V_CHUNKS;

  __half2 mn0 = __float2half2_rn(65504.f), mn1 = mn0, mn2 = mn0, mn3 = mn0;
  __half2 mx0 = __float2half2_rn(-65504.f), mx1 = mx0, mx2 = mx0, mx3 = mx0;
  uint32_t bad = 0u;
  if (cOff < Wd) {
    for (int t = tStart + tLane; t < tEnd; t += 16) {
      const uint4 raw = *reinterpret_cast<const uint4*>(vRow + (size_t)t * W4 + cOff);
      if (h2NonFin(raw.x) || h2NonFin(raw.y) || h2NonFin(raw.z) || h2NonFin(raw.w)) bad = 1u;
      const __half2 h0 = asH2(raw.x), h1 = asH2(raw.y), h2 = asH2(raw.z), h3 = asH2(raw.w);
      mn0 = __hmin2(mn0, h0); mx0 = __hmax2(mx0, h0);
      mn1 = __hmin2(mn1, h1); mx1 = __hmax2(mx1, h1);
      mn2 = __hmin2(mn2, h2); mx2 = __hmax2(mx2, h2);
      mn3 = __hmin2(mn3, h3); mx3 = __hmax2(mx3, h3);
    }
  }
  __shared__ __half2 sMn[16][64], sMx[16][64];
  const int c4 = cLane * 4;
  sMn[tLane][c4 + 0] = mn0; sMn[tLane][c4 + 1] = mn1; sMn[tLane][c4 + 2] = mn2; sMn[tLane][c4 + 3] = mn3;
  sMx[tLane][c4 + 0] = mx0; sMx[tLane][c4 + 1] = mx1; sMx[tLane][c4 + 2] = mx2; sMx[tLane][c4 + 3] = mx3;
  if (__syncthreads_or(bad != 0u)) {
    if (tid == 0 && p.ovf) atomicOr(p.ovf, 1u);
  }
  if (tid < 64 && (cBase + tid * 2) < Wd) {
    __half2 rMn = sMn[0][tid], rMx = sMx[0][tid];
#pragma unroll
    for (int r = 1; r < 16; ++r) {
      rMn = __hmin2(rMn, sMn[r][tid]);
      rMx = __hmax2(rMx, sMx[r][tid]);
    }
    const size_t wd2 = (size_t)(Wd >> 1);
    const size_t outBase = (size_t)(rl * V_CHUNKS + ck) * wd2 + (size_t)((cBase >> 1) + tid);
    const size_t tot = (size_t)p.rows * (size_t)V_CHUNKS * wd2;
    p.partMnMx[outBase] = rMn;
    p.partMnMx[tot + outBase] = rMx;
  }
#else
  (void)p;
  __trap();
#endif
}

// ============================================================================
// 3. Coalesced uint4-in -> 4x4 __byte_perm transpose -> coalesced perm32 uint4-out
//    V packer (NH=1, KT=2 -> 96 threads, 2 KB SMEM).
//    Reduces V_CHUNKS partial (min, max) directly in-CTA (exact midpoint affine
//    quantization vMu = 0.5*(mn+mx), vAm = 0.5*(mx-mn), zero extra reduce kernel).
// ============================================================================
__global__ void __launch_bounds__(96)
packDiffVK(const PvI8Args p) {
#if PVI8_DEV
  const int nk32 = p.nPad / 32;
  const int nTileK = (nk32 + 1) / 2;
  const int rb = (int)blockIdx.x;
  const int rl = rb / nTileK, tkb = rb % nTileK;
  const int h = (int)blockIdx.y;
  const int rh = rl * p.heads + h;
  const int tid = (int)threadIdx.x;
  const int Wd = p.heads * D, W4 = 4 * Wd;
  const size_t wd2 = (size_t)(Wd >> 1);
  const size_t tot = (size_t)p.rows * (size_t)V_CHUNKS * wd2;

  __shared__ float sInv[48], sBias[48];
  if (tid < 24) {
    const size_t c2 = (size_t)h * 24u + (size_t)tid;
    __half2 mn = __float2half2_rn(65504.f), mx = __float2half2_rn(-65504.f);
#pragma unroll
    for (int ck = 0; ck < V_CHUNKS; ++ck) {
      const size_t idx = (size_t)(rl * V_CHUNKS + ck) * wd2 + c2;
      mn = __hmin2(mn, p.partMnMx[idx]);
      mx = __hmax2(mx, p.partMnMx[tot + idx]);
    }
    const float2 fmn = __half22float2(mn), fmx = __half22float2(mx);
    const float mu0 = 0.5f * (fmn.x + fmx.x), am0 = 0.5f * (fmx.x - fmn.x);
    const float mu1 = 0.5f * (fmn.y + fmx.y), am1 = 0.5f * (fmx.y - fmn.y);
    const bool ok0 = (am0 > 1e-8f && !fNonFin(am0) && !fNonFin(mu0));
    const bool ok1 = (am1 > 1e-8f && !fNonFin(am1) && !fNonFin(mu1));
    const float inv0 = ok0 ? (127.0f / am0) : 0.f;
    const float inv1 = ok1 ? (127.0f / am1) : 0.f;
    sInv[tid * 2 + 0]  = inv0;
    sInv[tid * 2 + 1]  = inv1;
    sBias[tid * 2 + 0] = ok0 ? (-mu0 * inv0) : 0.f;
    sBias[tid * 2 + 1] = ok1 ? (-mu1 * inv1) : 0.f;
    if (tkb == 0) {
      if (fNonFin(mu0) || fNonFin(am0) || fNonFin(mu1) || fNonFin(am1)) {
        if (p.ovf) atomicOr(p.ovf, 1u);
      }
      const size_t gOff = (size_t)rh * 48u + (size_t)(tid * 2);
      p.vMu[gOff + 0] = fNonFin(mu0) ? 0.f : mu0;
      p.vMu[gOff + 1] = fNonFin(mu1) ? 0.f : mu1;
      p.vSc[gOff + 0] = ok0 ? (am0 / (127.0f * 255.0f)) : 0.f;
      p.vSc[gOff + 1] = ok1 ? (am1 / (127.0f * 255.0f)) : 0.f;
    }
  }
  __syncthreads();

  // Bank-conflict-free layout (12*k + 8*(k>>3) + g = 416 words = 1,664 B):
  // partitions the 32 SMEM banks into 8 disjoint 4-bank groups during the transpose
  // and keeps every 2-word producer write 8-byte aligned for a single uint2 (STS.64).
  __shared__ __align__(8) uint32_t smQ[416];
  const int uLane = tid % 6, tLane = tid / 6;  // 6 uint4/tok x 16 tok-lanes = 96 threads
  const int c0 = uLane * 8;
  float inv[8], bias[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) { inv[i] = sInv[c0 + i]; bias[i] = sBias[c0 + i]; }

  const half* vBase = p.qkvg + (size_t)rl * (size_t)p.n * W4 + 2 * Wd + h * D + c0;
  const int ch = tid >> 1, c16 = tid & 1;
  const int cGrp = ch >> 2, sub = ch & 3;
  const int baseLane = (tid & 24) | c16;
  const int permTokOff = ((sub & 2) << 2) | (sub & 1);  // exact perm32 order: {0, 1, 8, 9}
  const uint32_t sel01 = 0x0040u + (uint32_t)sub * 0x0011u;

  auto qPack4 = [](float v0, float inv0, float b0, float v1, float inv1, float b1,
                   float v2, float inv2, float b2, float v3, float inv3, float b3) -> uint32_t {
    const uint32_t q0 = (uint32_t)(uint8_t)cvtS8(fmaf(v0, inv0, b0));
    const uint32_t q1 = (uint32_t)(uint8_t)cvtS8(fmaf(v1, inv1, b1));
    const uint32_t q2 = (uint32_t)(uint8_t)cvtS8(fmaf(v2, inv2, b2));
    const uint32_t q3 = (uint32_t)(uint8_t)cvtS8(fmaf(v3, inv3, b3));
    return q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
  };

#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int kb = tkb * 2 + pass;
    if (kb >= nk32) break;
    const int k0 = kb * 32;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int kk = tLane + it * 16, tk = k0 + kk;
      uint32_t qLo = 0u, qHi = 0u;
      if (tk < p.n) {
        const uint4 raw = *reinterpret_cast<const uint4*>(vBase + (size_t)tk * W4);
        const float2 f0 = __half22float2(asH2(raw.x)), f1 = __half22float2(asH2(raw.y));
        const float2 f2 = __half22float2(asH2(raw.z)), f3 = __half22float2(asH2(raw.w));
        qLo = qPack4(f0.x, inv[0], bias[0], f0.y, inv[1], bias[1], f1.x, inv[2], bias[2], f1.y, inv[3], bias[3]);
        qHi = qPack4(f2.x, inv[4], bias[4], f2.y, inv[5], bias[5], f3.x, inv[6], bias[6], f3.y, inv[7], bias[7]);
      }
      const int wOff = 12 * kk + 8 * (kk >> 3) + uLane * 2;
      *reinterpret_cast<uint2*>(&smQ[wOff]) = make_uint2(qLo, qHi);
    }
    __syncthreads();
    const int half16 = c16 * 16;
    uint32_t outW[4];
#pragma unroll
    for (int t4 = 0; t4 < 4; ++t4) {
      const int kk = half16 + 2 * t4 + permTokOff;
      const uint32_t v = smQ[12 * kk + 8 * (kk >> 3) + cGrp];
      const uint32_t r0 = __shfl_sync(~0u, v, baseLane + 0);
      const uint32_t r1 = __shfl_sync(~0u, v, baseLane + 2);
      const uint32_t r2 = __shfl_sync(~0u, v, baseLane + 4);
      const uint32_t r3 = __shfl_sync(~0u, v, baseLane + 6);
      const uint32_t b01 = __byte_perm(r0, r1, sel01);
      const uint32_t b23 = __byte_perm(r2, r3, sel01);
      outW[t4] = __byte_perm(b01, b23, 0x5410u);
    }
    int8_t* vDst = p.vI8T + ((size_t)rh * (size_t)nk32 + (size_t)kb) * (48u * 32u);
    *reinterpret_cast<uint4*>(vDst + ch * 32 + c16 * 16) = make_uint4(outW[0], outW[1], outW[2], outW[3]);
    if (pass == 0) __syncthreads();
  }
#else
  (void)p;
  __trap();
#endif
}

// ============================================================================
// 4. CuBeans-Evolved Main Attention Kernel (0 B static SMEM, 0 B spills, 154 regs)
// ============================================================================
__global__ void __launch_bounds__(128, 3)
diffAttnPvI8K(const PvI8Args p) {
#if PVI8_DEV
  extern __shared__ __align__(16) uint8_t smem[];
  const uint32_t sb = su(smem);
  const int rl  = (int)blockIdx.y;
  const int hqt = (int)blockIdx.x;
  const int nq = (p.n + BQ - 1) / BQ;
  const int h = hqt / nq, qt = hqt - h * nq, q0 = qt * BQ;
  const int rh = rl * p.heads + h;
  const int tid = freshTid(), warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int Wd = p.heads * D, W4 = 4 * Wd;
  const half* base = p.qkvg + (size_t)rl * (size_t)p.n * W4 + h * D;
  const int8_t* biasHead = p.biasI8Perm16 + (size_t)h * (size_t)p.n * p.biasStride8;
  const half* bScHead = p.biasSc + (size_t)h * (size_t)p.n;
  const int nk32 = p.nPad / 32;
  const int8_t* vHead8 = p.vI8T + (size_t)rh * (size_t)nk32 * 48 * 32;
  const int nTiles = (p.n + BK - 1) / BK;

  const int rA0 = tid >> 2, cA = tid & 3;
  const int rB  = tid >> 1, cB = tid & 1;
  const uint32_t offKA = (uint32_t)(offA32(rA0, cA) * 2);
  const uint32_t offKB = KA_BYTES + (uint32_t)(offB16(rB, cB) * 2);
  const uint32_t offBA8 = (uint32_t)offA32_8(rB, cB);
  const int vSub0 = tid / 96, vLoc0 = tid - vSub0 * 96;
  const uint32_t offV0 = K_BYTES + (uint32_t)vSub0 * 1536u + sw32B(vLoc0 >> 1, vLoc0 & 1);
  const int vLoc1 = (tid + 128) - 96;
  const uint32_t offV1 = K_BYTES + 1536u + sw32B(vLoc1 >> 1, vLoc1 & 1);
  const bool bOk0 = (q0 + rB) < p.n;

  const half* kPtrA0 = base + (size_t)rA0 * (uint32_t)W4 + Wd + cA * 8;
  const half* kPtrB0 = base + (size_t)rB  * (uint32_t)W4 + Wd + 32 + cB * 8;
  const int8_t* bPtr0 = biasHead + (size_t)(bOk0 ? (q0 + rB) : 0) * (uint32_t)p.biasStride8 + cB * 16;
  const uint32_t kStep32 = 32u * (uint32_t)W4;

  auto issueKVFast = [&](int st, int kt) {
    const uint32_t s = sb + (st ? ST_BYTES : 0u);
    const size_t jOff = (size_t)(kt * BK) * (uint32_t)W4;
    const half* pKA = kPtrA0 + jOff;
    const half* pKB = kPtrB0 + jOff;
    cp16(s + offKA, pKA, true);
    if constexpr (BK == 64) {
      cp16(s + 2048u + offKA, pKA + kStep32, true);
      cp16(s + offKB, pKB, true);
    } else {
      if (tid < 64) cp16(s + offKB, pKB, true);
    }
    const int8_t* vSrc = vHead8 + (size_t)(kt * NK32) * 48 * 32;
    if constexpr (BK == 64) {
      cp16(s + offV0, vSrc + (size_t)tid * 16, true);
      if (tid < 64) cp16(s + offV1, vSrc + (size_t)(tid + 128) * 16, true);
    } else {
      if (tid < 96) cp16(s + offV0, vSrc + (size_t)tid * 16, true);
    }
  };
  auto issueKVLast = [&](int st, int kt) {
    const uint32_t s = sb + (st ? ST_BYTES : 0u);
    const int j0 = kt * BK;
    const size_t jOff = (size_t)j0 * (uint32_t)W4;
    const bool okA0 = j0 + rA0 < p.n;
    cp16(s + offKA, okA0 ? (kPtrA0 + jOff) : base, okA0);
    if constexpr (BK == 64) {
      const bool okA1 = j0 + 32 + rA0 < p.n;
      const bool okB  = j0 + rB < p.n;
      cp16(s + 2048u + offKA, okA1 ? (kPtrA0 + jOff + kStep32) : base, okA1);
      cp16(s + offKB, okB ? (kPtrB0 + jOff) : base, okB);
    } else {
      if (tid < 64) { const bool okB = j0 + rB < p.n; cp16(s + offKB, okB ? (kPtrB0 + jOff) : base, okB); }
    }
    const int8_t* vSrc = vHead8 + (size_t)(kt * NK32) * 48 * 32;
    if constexpr (BK == 64) {
      cp16(s + offV0, vSrc + (size_t)tid * 16, true);
      if (tid < 64) cp16(s + offV1, vSrc + (size_t)(tid + 128) * 16, true);
    } else {
      if (tid < 96) cp16(s + offV0, vSrc + (size_t)tid * 16, true);
    }
  };
  auto issueB8Fast = [&](int st, int kt) {
    const uint32_t dB = sb + (st ? ST_BYTES : 0u) + KV_BYTES;
    const int8_t* pA = bPtr0 + kt * BK;
#pragma unroll
    for (int sub = 0; sub < NK32; ++sub) {
      cp16(dB + (uint32_t)(sub * BQ * 32) + offBA8, bOk0 ? (pA + sub * 32) : biasHead, bOk0);
    }
  };
  auto issueB8Last = [&](int st, int kt) {
    const uint32_t dB = sb + (st ? ST_BYTES : 0u) + KV_BYTES;
    const int j0 = kt * BK;
    const int8_t* pA = bPtr0 + j0;
#pragma unroll
    for (int sub = 0; sub < NK32; ++sub) {
      const bool ok = bOk0 && ((j0 + sub * 32 + cB * 16) < p.n);
      cp16(dB + (uint32_t)(sub * BQ * 32) + offBA8, ok ? (pA + sub * 32) : biasHead, ok);
    }
  };
  auto issueGate = [&](int st) {
    const uint32_t gBase = sb + (st ? ST_BYTES : 0u);
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int qr = rA0 + k * 32, i = q0 + qr;
      cp16(gBase + (uint32_t)((qr * 48 + cA * 8) * 2), i < p.n ? (base + (size_t)i * W4 + 3 * Wd + cA * 8) : base, i < p.n);
    }
    const int iB = q0 + rB;
    cp16(gBase + (uint32_t)((rB * 48 + 32 + cB * 8) * 2), iB < p.n ? (base + (size_t)iB * W4 + 3 * Wd + 32 + cB * 8) : base, iB < p.n);
    cpCommit();
  };

  // Prefetch tile 0 overlapped with coalesced Q prologue
  {
    if (BK <= p.n) { issueKVFast(0, 0); issueB8Fast(0, 0); }
    else           { issueKVLast(0, 0); issueB8Last(0, 0); }
    cpCommit();
  }

  constexpr uint32_t Q_OFF = ST_BYTES;
  constexpr uint32_t QA_BYTES = (uint32_t)(BQ * 64);
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int qr = rA0 + k * 32, i = q0 + qr;
    *reinterpret_cast<uint4*>(smem + Q_OFF + (size_t)offA32(qr, cA) * 2) =
        (i < p.n) ? *reinterpret_cast<const uint4*>(base + (size_t)i * W4 + cA * 8) : make_uint4(0, 0, 0, 0);
  }
  {
    const int iB = q0 + rB;
    *reinterpret_cast<uint4*>(smem + Q_OFF + QA_BYTES + (size_t)offB16(rB, cB) * 2) =
        (iB < p.n) ? *reinterpret_cast<const uint4*>(base + (size_t)iB * W4 + 32 + cB * 8) : make_uint4(0, 0, 0, 0);
  }
  __syncthreads();

  uint32_t qa[3][4];
  const float qsc = p.scale * LOG2E;
  const int qRowL = (lane & 7) + ((lane >> 3) & 1) * 8, qColL = lane >> 4;
  {
    float2 qb[3][2];
    if (p.qBias) {
#pragma unroll
      for (int ks = 0; ks < 3; ++ks) {
        const int e = h * D + ks * 16 + tig * 2;
        qb[ks][0] = make_float2(p.qBias[e], p.qBias[e + 1]);
        qb[ks][1] = make_float2(p.qBias[e + 8], p.qBias[e + 9]);
      }
    }
    const __half2 hsc = __float2half2_rn(qsc);
    const int qr = warp * 16 + qRowL;
    ldsm4(qa[0], sb + Q_OFF + (uint32_t)(offA32(qr, qColL) * 2));
    ldsm4(qa[1], sb + Q_OFF + (uint32_t)(offA32(qr, 2 + qColL) * 2));
    ldsm4(qa[2], sb + Q_OFF + QA_BYTES + (uint32_t)(offB16(qr, qColL) * 2));
    if (p.qBias) {
#pragma unroll
      for (int ks = 0; ks < 3; ++ks)
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          float2 f0 = __half22float2(asH2(qa[ks][r])), f1 = __half22float2(asH2(qa[ks][r + 2]));
          qa[ks][r]     = packH2((f0.x + qb[ks][0].x) * qsc, (f0.y + qb[ks][0].y) * qsc);
          qa[ks][r + 2] = packH2((f1.x + qb[ks][1].x) * qsc, (f1.y + qb[ks][1].y) * qsc);
        }
    } else {
#pragma unroll
      for (int ks = 0; ks < 3; ++ks)
#pragma unroll
        for (int e = 0; e < 4; ++e) qa[ks][e] = asU32(__hmul2(asH2(qa[ks][e]), hsc));
    }
  }
  const int g0 = q0 + warp * 16 + g, g1 = g0 + 8;
  const bool live0 = g0 < p.n, live1 = g1 < p.n;
  const __half2 bSc0 = live0 ? __half2half2(bScHead[g0]) : __float2half2_rn(0.f);
  const __half2 bSc1 = live1 ? __half2half2(bScHead[g1]) : __float2half2_rn(0.f);
  const bool warpLive = q0 + warp * 16 < p.n;

  uint32_t nonFin = 0u;
  if (live0 && h2NonFin(asU32(bSc0))) nonFin = 1u;
  if (live1 && h2NonFin(asU32(bSc1))) nonFin = 1u;

  float o[6][4] = {};
  float lsum0 = 0.f, lsum2 = 0.f;
  __half2 mxh = asH2(0xFBFFFBFFu);

  const uint32_t kRdA_off = (uint32_t)(offA32(lane & 7, lane >> 3) * 2);
  const uint32_t kRdB_off = KA_BYTES + (uint32_t)(offB16((lane >> 4) * 8 + (lane & 7), (lane >> 3) & 1) * 2);
  const int bRowL = (lane & 7) + ((lane >> 4) << 3), bC16L = (lane >> 3) & 1;
  const __half2 h1152 = __float2half2_rn(1152.f);

  auto dec2 = [&](uint32_t r, __half2 sc, uint32_t& outLo, uint32_t& outHi) {
    const uint32_t u = r ^ 0x80808080u;
    outLo = asU32(__hmul2(__hsub2(asH2(__byte_perm(u, 0x64006400u, 0x7150u)), h1152), sc));
    outHi = asU32(__hmul2(__hsub2(asH2(__byte_perm(u, 0x64006400u, 0x7352u)), h1152), sc));
  };
  auto loadBias8 = [&](uint32_t bBase, uint32_t (&sh)[NT8][2]) {
    const int qr = warp * 16 + qRowL;
#pragma unroll
    for (int sub = 0; sub < NK32; ++sub) {
      uint32_t rA[4];
      ldsm4(rA, bBase + (uint32_t)(sub * BQ * 32) + (uint32_t)offA32_8(qr, qColL));
      const int nt0 = sub * 4;
      dec2(rA[0], bSc0, sh[nt0 + 0][0], sh[nt0 + 1][0]);
      dec2(rA[1], bSc1, sh[nt0 + 0][1], sh[nt0 + 1][1]);
      dec2(rA[2], bSc0, sh[nt0 + 2][0], sh[nt0 + 3][0]);
      dec2(rA[3], bSc1, sh[nt0 + 2][1], sh[nt0 + 3][1]);
    }
  };

  auto computeTile = [&](uint32_t (&sh)[NT8][2], uint32_t stBase, int kt, bool isFirst, bool doMask) {
    // 1) Stock-exact FP16 Q@K^T seeded from perm16 biasI8
    uint32_t ka0[4], ka1[4], kb[4];
    ldsm4(ka0, stBase + kRdA_off);
    ldsm4(kb,  stBase + kRdB_off);
#pragma unroll
    for (int nt = 0; nt < NT8; nt += 2) {
      ldsm4(ka1, stBase + kRdA_off + (uint32_t)((nt + 1) * 512));
      mmaH16(sh[nt], qa[0], ka0[0], ka0[1]);
      mmaH16(sh[nt], qa[1], ka0[2], ka0[3]);
      mmaH16(sh[nt], qa[2], kb[0],  kb[1]);
      if (nt + 2 < NT8) ldsm4(ka0, stBase + kRdA_off + (uint32_t)((nt + 2) * 512));
      mmaH16(sh[nt + 1], qa[0], ka1[0], ka1[1]);
      mmaH16(sh[nt + 1], qa[1], ka1[2], ka1[3]);
      mmaH16(sh[nt + 1], qa[2], kb[2],  kb[3]);
      if (nt + 2 < NT8) ldsm4(kb, stBase + kRdB_off + (uint32_t)((nt + 2) * 256));
    }

    // Live-masked non-finite logit check + partial tail masking
    const int j0 = kt * BK;
    if (doMask) {
#pragma unroll
      for (int nt = 0; nt < NT8; ++nt) {
        const int jg = j0 + nt * 8 + tig * 2;
        if (jg >= p.n) {
          sh[nt][0] = 0xFC00FC00u; sh[nt][1] = 0xFC00FC00u;
        } else if (jg + 1 >= p.n) {
          if (live0 && ((sh[nt][0] & 0x7C00u) == 0x7C00u)) nonFin = 1u;
          if (live1 && ((sh[nt][1] & 0x7C00u) == 0x7C00u)) nonFin = 1u;
          sh[nt][0] = (sh[nt][0] & 0xFFFFu) | 0xFC000000u;
          sh[nt][1] = (sh[nt][1] & 0xFFFFu) | 0xFC000000u;
        } else {
          if (live0 && h2NonFin(sh[nt][0])) nonFin = 1u;
          if (live1 && h2NonFin(sh[nt][1])) nonFin = 1u;
        }
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < NT8; ++nt) {
        if (live0 && h2NonFin(sh[nt][0])) nonFin = 1u;
        if (live1 && h2NonFin(sh[nt][1])) nonFin = 1u;
      }
    }

    // 2) Exact per-row tile max + online FP32 softmax rescale (100% full-compute, zero speculative >8 max!)
    __half2 x0 = asH2(sh[0][0]), x1 = asH2(sh[0][1]);
#pragma unroll
    for (int nt = 1; nt < NT8; ++nt) {
      x0 = __hmax2(x0, asH2(sh[nt][0]));
      x1 = __hmax2(x1, asH2(sh[nt][1]));
    }
    uint32_t m = asU32(__hmax2(asH2(__byte_perm(asU32(x0), asU32(x1), 0x5410u)),
                               asH2(__byte_perm(asU32(x0), asU32(x1), 0x7632u))));
    m = asU32(__hmax2(asH2(m), asH2(__shfl_xor_sync(~0u, m, 1))));
    m = asU32(__hmax2(asH2(m), asH2(__shfl_xor_sync(~0u, m, 2))));
    const __half2 tileM = asH2(m);

    const __half2 nm = isFirst ? tileM : __hmax2(mxh, tileM);
    const float2 mf = __half22float2(mxh), nf = __half22float2(nm), tf = __half22float2(tileM);
    if (!isFirst && (nf.x > mf.x || nf.y > mf.y)) {
      const float c0 = exp2f(mf.x - nf.x), c1 = exp2f(mf.y - nf.y);
#pragma unroll
      for (int et = 0; et < 6; ++et) {
        o[et][0] *= c0; o[et][1] *= c0;
        o[et][2] *= c1; o[et][3] *= c1;
      }
      lsum0 *= c0; lsum2 *= c1;
    }
    mxh = nm;
    const float wAdd0 = exp2f(tf.x - nf.x), wAdd1 = exp2f(tf.y - nf.y);

    // 3) Pack tile-local P_tile in [0..255] -> u8x4 + 4x-rate IMMA.16832.U8S8 P@V!
    const uint32_t um = asU32(tileM);
    const __half2 h0 = asH2(__byte_perm(um, um, 0x1010u));
    const __half2 h1 = asH2(__byte_perm(um, um, 0x3232u));
    __half2 sH0 = asH2(0u), sH1 = asH2(0u);
    uint32_t pa[NK32][4];
#pragma unroll
    for (int sub = 0; sub < NK32; ++sub) {
      const int nt0 = sub * 4;
      const uint32_t e00 = ex2h2(asU32(__hsub2(asH2(sh[nt0 + 0][0]), h0)));
      const uint32_t e01 = ex2h2(asU32(__hsub2(asH2(sh[nt0 + 1][0]), h0)));
      const uint32_t e02 = ex2h2(asU32(__hsub2(asH2(sh[nt0 + 2][0]), h0)));
      const uint32_t e03 = ex2h2(asU32(__hsub2(asH2(sh[nt0 + 3][0]), h0)));
      const uint32_t e10 = ex2h2(asU32(__hsub2(asH2(sh[nt0 + 0][1]), h1)));
      const uint32_t e11 = ex2h2(asU32(__hsub2(asH2(sh[nt0 + 1][1]), h1)));
      const uint32_t e12 = ex2h2(asU32(__hsub2(asH2(sh[nt0 + 2][1]), h1)));
      const uint32_t e13 = ex2h2(asU32(__hsub2(asH2(sh[nt0 + 3][1]), h1)));
      sH0 = __hadd2(sH0, __hadd2(__hadd2(asH2(e00), asH2(e01)), __hadd2(asH2(e02), asH2(e03))));
      sH1 = __hadd2(sH1, __hadd2(__hadd2(asH2(e10), asH2(e11)), __hadd2(asH2(e12), asH2(e13))));
      pa[sub][0] = packH2toU8x4(e00, e01);
      pa[sub][1] = packH2toU8x4(e10, e11);
      pa[sub][2] = packH2toU8x4(e02, e03);
      pa[sub][3] = packH2toU8x4(e12, e13);
    }
    const float2 f0 = __half22float2(sH0), f1 = __half22float2(sH1);
    lsum0 = fmaf(f0.x + f0.y, wAdd0, lsum0);
    lsum2 = fmaf(f1.x + f1.y, wAdd1, lsum2);

    const uint32_t vBase = stBase + K_BYTES;
#pragma unroll
    for (int e2 = 0; e2 < 3; ++e2) {
      uint32_t vb0[4], vb1[4];
      ldsm4(vb0, vBase + sw32B(e2 * 16 + bRowL, bC16L));
      if constexpr (NK32 == 2) ldsm4(vb1, vBase + 1536u + sw32B(e2 * 16 + bRowL, bC16L));
      int d0[4], d1[4];
      mmaU8S8z(d0, pa[0], vb0[0], vb0[1]);
      mmaU8S8z(d1, pa[0], vb0[2], vb0[3]);
      if constexpr (NK32 == 2) {
        mmaU8S8(d0, pa[1], vb1[0], vb1[1]);
        mmaU8S8(d1, pa[1], vb1[2], vb1[3]);
      }
      o[2 * e2][0]     = fmaf((float)d0[0], wAdd0, o[2 * e2][0]);
      o[2 * e2][1]     = fmaf((float)d0[1], wAdd0, o[2 * e2][1]);
      o[2 * e2][2]     = fmaf((float)d0[2], wAdd1, o[2 * e2][2]);
      o[2 * e2][3]     = fmaf((float)d0[3], wAdd1, o[2 * e2][3]);
      o[2 * e2 + 1][0] = fmaf((float)d1[0], wAdd0, o[2 * e2 + 1][0]);
      o[2 * e2 + 1][1] = fmaf((float)d1[1], wAdd0, o[2 * e2 + 1][1]);
      o[2 * e2 + 1][2] = fmaf((float)d1[2], wAdd1, o[2 * e2 + 1][2]);
      o[2 * e2 + 1][3] = fmaf((float)d1[3], wAdd1, o[2 * e2 + 1][3]);
    }
  };

  // Hot loop: tiles 0 .. nTiles-2 (1 BAR/tile, Full 2-Stage, 0 tail mask branches!)
  for (int tile = 0; tile < nTiles - 1; ++tile) {
    const int st = tile & 1, ktNext = tile + 1;
    cpWait<0>(); __syncthreads();
    const uint32_t stBase = sb + (st ? ST_BYTES : 0u);
    if (ktNext * BK + BK <= p.n) { issueKVFast(st ^ 1, ktNext); issueB8Fast(st ^ 1, ktNext); }
    else                         { issueKVLast(st ^ 1, ktNext); issueB8Last(st ^ 1, ktNext); }
    cpCommit();
    if (!warpLive) continue;
    uint32_t sh[NT8][2];
    loadBias8(stBase + KV_BYTES, sh);
    computeTile(sh, stBase, tile, tile == 0, false);
  }

  // Peeled last tile (overlaps Gate prefetch!)
  {
    const int last = nTiles - 1, st = last & 1;
    cpWait<0>(); __syncthreads();
    const uint32_t stBase = sb + (st ? ST_BYTES : 0u);
    issueGate(st ^ 1);
    if (warpLive) {
      uint32_t sh[NT8][2];
      loadBias8(stBase + KV_BYTES, sh);
      computeTile(sh, stBase, last, last == 0, nTiles * BK > p.n);
    }
  }

  // Coalesced SMEM Gate epilogue + uint4 stores + live-masked pvOvf trap
  cpWait<0>(); __syncthreads();
  if (!warpLive) return;
  half* G = reinterpret_cast<half*>(smem + ((nTiles & 1) ? ST_BYTES : 0u)) + (size_t)warp * 16 * 48;
  const float* vScH = p.vSc + (size_t)rh * 48;
  const float* vMuH = p.vMu + (size_t)rh * 48;
  lsum0 += __shfl_xor_sync(~0u, lsum0, 1); lsum0 += __shfl_xor_sync(~0u, lsum0, 2);
  lsum2 += __shfl_xor_sync(~0u, lsum2, 1); lsum2 += __shfl_xor_sync(~0u, lsum2, 2);
  if (live0 && (fNonFin(lsum0) || lsum0 <= 0.f)) nonFin = 1u;
  if (live1 && (fNonFin(lsum2) || lsum2 <= 0.f)) nonFin = 1u;
  const float inv0 = (lsum0 > 1e-20f) ? __frcp_rn(lsum0) : 0.f;
  const float inv1 = (lsum2 > 1e-20f) ? __frcp_rn(lsum2) : 0.f;

#pragma unroll
  for (int et = 0; et < 6; ++et) {
    const int e = et * 8 + tig * 2;
    const uint32_t rawG0 = *reinterpret_cast<const uint32_t*>(G + g * 48 + e);
    const uint32_t rawG1 = *reinterpret_cast<const uint32_t*>(G + (g + 8) * 48 + e);
    if (live0 && h2NonFin(rawG0)) nonFin = 1u;
    if (live1 && h2NonFin(rawG1)) nonFin = 1u;
    const float2 a  = __half22float2(asH2(rawG0));
    const float2 b2 = __half22float2(asH2(rawG1));
    const float2 vs = *reinterpret_cast<const float2*>(vScH + e);
    const float2 vm = *reinterpret_cast<const float2*>(vMuH + e);
    const uint32_t out0 = packH2(fmaf(o[et][0] * inv0, vs.x, vm.x) * sigmF(a.x),
                                 fmaf(o[et][1] * inv0, vs.y, vm.y) * sigmF(a.y));
    const uint32_t out1 = packH2(fmaf(o[et][2] * inv1, vs.x, vm.x) * sigmF(b2.x),
                                 fmaf(o[et][3] * inv1, vs.y, vm.y) * sigmF(b2.y));
    if (live0 && h2NonFin(out0)) nonFin = 1u;
    if (live1 && h2NonFin(out1)) nonFin = 1u;
    *reinterpret_cast<uint32_t*>(G + g * 48 + e)       = out0;
    *reinterpret_cast<uint32_t*>(G + (g + 8) * 48 + e) = out1;
  }
  if (__any_sync(~0u, nonFin != 0u)) {
    if (lane == 0 && p.ovf) atomicOr(p.ovf, 1u);
  }
  __syncwarp();
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    const int u = k * 32 + lane, rq = u / 6, c = (u % 6) * 8, i = q0 + warp * 16 + rq;
    if (i < p.n) {
      *reinterpret_cast<uint4*>(p.out + ((size_t)rl * p.n + i) * Wd + h * D + c) =
          *reinterpret_cast<const uint4*>(G + rq * 48 + c);
    }
  }
#else
  (void)p;
  __trap();
#endif
}

#if LF_PVI8_QKI8
#include "diffattn80_qki8.inc"
#endif

constexpr int MAX_DEVS = 64;
std::atomic<int> gReady[MAX_DEVS];
std::mutex gReadyMu;

}  // namespace

bool ready(int cc) {
  if (!(cc == 80 || cc == 86 || cc == 87 || cc == 89)) return false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= MAX_DEVS) return false;
  const int cur = gReady[dev].load(std::memory_order_acquire);
  if (cur != 0) return cur > 0;
  std::lock_guard<std::mutex> lk(gReadyMu);
  const int cur2 = gReady[dev].load(std::memory_order_acquire);
  if (cur2 != 0) return cur2 > 0;
  auto okKernel = [](const void* fn) -> bool {
    cudaFuncAttributes attr{};
    if (cudaFuncGetAttributes(&attr, fn) != cudaSuccess) return false;
    return attr.ptxVersion >= 80 && attr.ptxVersion < 90 &&
           attr.binaryVersion >= 80 && attr.binaryVersion < 90 &&
           attr.numRegs > 4;
  };
  // (below compute_80 the kernels hold only a trap: a fatbin that stops at an older target must not take this path)
  if (!okKernel(reinterpret_cast<const void*>(diffAttnPvI8K)) ||
      !okKernel(reinterpret_cast<const void*>(statsDiffVK)) ||
      !okKernel(reinterpret_cast<const void*>(packDiffVK)) ||
      !okKernel(reinterpret_cast<const void*>(quantBiasPerm16K)) ||
      cudaFuncSetAttribute(diffAttnPvI8K, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_PVI8) != cudaSuccess) {
    cudaGetLastError();
    gReady[dev].store(-1, std::memory_order_release);
    return false;
  }
#if LF_PVI8_QKI8
  // 1 = original path, 2 = also ready for QKI8. Never change attributes in a captured call.
  int state = 1;
  if (cc == 86) {
    if (okKernel(reinterpret_cast<const void*>(packDiffK8K)) &&
        okKernel(reinterpret_cast<const void*>(diffAttnQki8K)) &&
        cudaFuncSetAttribute(diffAttnQki8K, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)SMEM_QKI8) == cudaSuccess)
      state = 2;
    else
      cudaGetLastError();
  }
  gReady[dev].store(state, std::memory_order_release);
#else
  gReady[dev].store(1, std::memory_order_release);
#endif
  return true;
}

#if LF_PVI8_QKI8
bool qki8Ready(int cc) {
  int dev = 0;
  return cc == 86 && cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < MAX_DEVS &&
         gReady[dev].load(std::memory_order_acquire) == 2;
}
#endif

void quantizeBias8(const half* biasHalf, int stride16, int8_t* blockBuf,
                   int n, int heads, cudaStream_t stream) {
  const int stride8 = bias8Stride(n);
  half* sc = reinterpret_cast<half*>(blockBuf + bias8DataBytes(heads, n));
  const unsigned qGrid = (unsigned)(((size_t)heads * (size_t)n + 3u) / 4u);
  quantBiasPerm16K<<<qGrid, 128, 0, stream>>>(biasHalf, stride16, blockBuf, sc, stride8, n, heads);
}

bool run(const half* qkvg, const int8_t* biasI8Block, int biasStride8,
         const float* qBias, half* out, uint8_t* ws,
         int n, int heads, int rows, float scale,
         unsigned* ovf, cudaStream_t stream
#if LF_PVI8_QKI8
         , bool qki8
#endif
         ) {
  auto isAligned16 = [](const void* ptr) -> bool {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
  };
  if (!qkvg || !biasI8Block || !out || !ws || !ovf || n <= 0 || heads <= 0 || rows <= 0 || rows > 65535) return false;
  if (!isAligned16(qkvg) || !isAligned16(biasI8Block) || !isAligned16(out) || !isAligned16(ws)) return false;
  if (biasStride8 < bias8Stride(n) || (biasStride8 & 15) != 0) return false;
  const int nq = (n + BQ - 1) / BQ;
  if ((size_t)nq * (size_t)heads > 65535u) return false;
  const int np = nPad64(n);
  const int Wd = heads * D;
  const size_t rh = (size_t)rows * (size_t)heads;
  const size_t vI8B = align256(rh * (size_t)(np / 32) * 48u * 32u);
  const size_t scB  = align256(rh * 48u * sizeof(float));
  const size_t muB  = align256(rh * 48u * sizeof(float));

  PvI8Args a{};
  a.qkvg = qkvg;
  a.biasI8Perm16 = biasI8Block;
  a.biasSc = reinterpret_cast<const half*>(biasI8Block + bias8DataBytes(heads, n));
  a.qBias = qBias;
  a.out = out;
  a.vI8T     = reinterpret_cast<int8_t*>(ws);
  a.vSc      = reinterpret_cast<float*>(ws + vI8B);
  a.vMu      = reinterpret_cast<float*>(ws + vI8B + scB);
  a.partMnMx = reinterpret_cast<half2*>(ws + vI8B + scB + muB);
  a.ovf  = ovf;
  a.n = n; a.nPad = np; a.heads = heads; a.rows = rows; a.biasStride8 = biasStride8;
  a.scale = scale;

  statsDiffVK<<<dim3((unsigned)(rows * V_CHUNKS), (unsigned)((Wd + 127) / 128)), 256, 0, stream>>>(a);
  packDiffVK<<<dim3((unsigned)(rows * (np / 64)), (unsigned)heads), 96, 0, stream>>>(a);
#if LF_PVI8_QKI8
  if (qki8) {
    // All V packing reads of partMnMx precede this write on the same stream.
    uint8_t* const k = ws + vI8B + scB + muB;
    Qki8Args qa{a, reinterpret_cast<int8_t*>(k), reinterpret_cast<float*>(k + packedKBytes(rh, n))};
    packDiffK8K<<<dim3((unsigned)rows, (unsigned)heads), 256, 0, stream>>>(qa);
    diffAttnQki8K<<<dim3((unsigned)(nq * heads), (unsigned)rows), 128, SMEM_QKI8, stream>>>(qa);
    return true;
  }
#endif
  const dim3 grid((unsigned)(nq * heads), (unsigned)rows);
  diffAttnPvI8K<<<grid, 128, SMEM_PVI8, stream>>>(a);
  return true;
}

}  // namespace diffattn80_pvi8

#endif
