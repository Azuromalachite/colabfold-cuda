// ESMFold2's triangle input kernel at 256 channels on the e4m3 tensor cores (triIn8K256): triIn256K's form (af3/src/fused256.cuh
// - the LayerNorm, the a/b projection and its gate, the interleaved split into padded planes, the gating linear) with the
// LayerNorm'd rows e4m3 at XN_SCALE as A fragments of m16n8k32 e4m3 MMAs (4 registers a 32-wide k step where f16's took 4
// a 16-wide one: half the fragments, half the stage bytes), the weights e4m3 at a power-of-two scale and K-contiguous
// ([tile][16 n][C k]: every fragment a plain ldmatrix over 16-byte pieces), f32 accumulators scaled back by alpha; the
// epilogues triIn256K's own (the gated a/b planes e4m3, t2 e4m3, a rectangle read transposed under rm.T). af2's
// triIn8K (af2/src/fp8pair.cu) is the same kernel at 128 channels with AlphaFold 2's biases.
//
// 🔴 A TRANSLATION UNIT OF ITS OWN, with the few device helpers it uses copied in and nothing of the port's headers: with
// two such kernels in af2.cu, nvcc compiled their NEIGHBOURS differently and the fold lost what they gained (dev/af2.md).
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cstddef>
#include <atomic>
#include <type_traits>
#include "fp8tri.h"
#include "../../af3/src/fp8smem.cuh"
#include "fp8peak.cuh"
#ifndef LF_EF2_TRIIN8_AB_STMATRIX
#define LF_EF2_TRIIN8_AB_STMATRIX 1
#endif
// Additional TILES4 targets under LF_EF2_TRIIN8_AB_STMATRIX.
// Bit 0 adds f32 sums on sm_120 and newer. Bit 1 adds both sums on sm_100.
#ifndef LF_EF2_TRIIN8_AB_STMATRIX_EXT
#define LF_EF2_TRIIN8_AB_STMATRIX_EXT 0
#endif
#if (LF_EF2_TRIIN8_AB_STMATRIX_EXT) < 0 || (LF_EF2_TRIIN8_AB_STMATRIX_EXT) > 3
#error "LF_EF2_TRIIN8_AB_STMATRIX_EXT must be a mask in 0..3"
#endif
// Check the value seen by the preprocessor, which treats unknown names as zero.
static_assert(
    !std::is_same_v<std::remove_cv_t<decltype((LF_EF2_TRIIN8_AB_STMATRIX_EXT))>, bool> &&
    (LF_EF2_TRIIN8_AB_STMATRIX_EXT) >= 0 && (LF_EF2_TRIIN8_AB_STMATRIX_EXT) <= 3 &&
    (LF_EF2_TRIIN8_AB_STMATRIX_EXT) == (
#if (LF_EF2_TRIIN8_AB_STMATRIX_EXT) & 1
      1 +
#endif
#if (LF_EF2_TRIIN8_AB_STMATRIX_EXT) & 2
      2 +
#endif
      0),
    "LF_EF2_TRIIN8_AB_STMATRIX_EXT must be a mask in 0..3");
namespace f8t {
using F8 = __nv_fp8_e4m3;
constexpr int C = 256, NC = 16, CH = NC / 2, KS = C / 32;
__device__ __forceinline__ void cpAsync16(void* dst, const void* src, bool valid) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(src), "r"(valid ? 16 : 0) : "memory");
#else
  *reinterpret_cast<uint4*>(dst) = valid ? *reinterpret_cast<const uint4*>(src) : make_uint4(0, 0, 0, 0);
#endif
}
__device__ __forceinline__ void cpCommit() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
template <int N> __device__ __forceinline__ void cpWait() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
#endif
}
__device__ __forceinline__ void ldsm4(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890 && __CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1204
#define LF_T8_DEVICE 1
#ifndef LF_SM12_MX8_UNIT_MMA
#define LF_SM12_MX8_UNIT_MMA 0
#endif
__device__ __forceinline__ void mma8f(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if LF_SM12_MX8_UNIT_MMA && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
  asm volatile("{\n .reg .b32 s;\n mov.b32 s, 0x7F7F;\n "
               "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, s, {0,0}, s, {0,0};\n}"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
#if __CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1208
#define LF_T8H_DEVICE 1
__device__ __forceinline__ void mma8h(uint32_t* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
    : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#else
#define LF_T8H_DEVICE 0
#endif
#else
#define LF_T8_DEVICE 0
#define LF_T8H_DEVICE 0
#endif
__device__ __forceinline__ float sigmH(float x) {
  float t; asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x)); return fmaf(0.5f, t, 0.5f);
}
__device__ __forceinline__ uint32_t h2e4(uint32_t h) {    // two f16 (a half2 word) -> two e4m3 in the low 16 bits
  __half2_raw r; r.x = (unsigned short)(h & 0xFFFF); r.y = (unsigned short)(h >> 16);
  return __nv_cvt_halfraw2_to_fp8x2(r, __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ void t2St(F8* p, float x, float y) {
  *reinterpret_cast<unsigned short*>(p) = __nv_cvt_float2_to_fp8x2(make_float2(x, y), __NV_SATFINITE, __NV_E4M3);
}
// a 256-byte e4m3 row's 16-byte chunks XOR-swizzled by the row (ldmatrix over 16 consecutive rows conflict-free)
__device__ __forceinline__ int swx(int r, int c) { return r * C + ((((c >> 4) ^ r) & 15) << 4) + (c & 15); }
// an e4m3 [16 n][C k] tile's fragments for a k32 step: lanes 0-7 rows n0..7 at k lo, 8-15 the same rows at k hi, 16-23
// rows n0+8..15 at k lo, 24-31 at k hi -> {b0, b1} of n-tile 0, {b0, b1} of n-tile 1
__device__ __forceinline__ void ldB8(uint32_t* fb, const unsigned char* Ws, int ks, int lane) {
  const int n = (lane & 7) + ((lane >> 4) << 3);
  ldsm4(fb, Ws + swx(n, ks * 32 + ((lane >> 3) & 1) * 16));
}
__device__ __forceinline__ void ldA8(uint32_t* xa, const unsigned char* Xs, int r0, int ks, int lane) {
  ldsm4(xa, Xs + swx(r0 + (lane & 15), ks * 32 + (lane >> 4) * 16));
}
// R rows LayerNorm'd into Xs e4m3 at XN_SCALE, a warp a row, eight channels a lane (lane + 32 k)
template <int R, int WARPS, class PT, bool HACC = false, class RowOf>
__device__ __forceinline__ void ln8Rows(const float* __restrict__ x, RowOf rowOf, const float* __restrict__ scale,
                                        const float* __restrict__ offset, unsigned char* Xs, int warp, int lane) {
  constexpr int K = C / 32, RPW = R / WARPS, B = RPW % 4 == 0 ? 4 : (RPW % 2 == 0 ? 2 : 1);
  static_assert(R % WARPS == 0, "whole rows a warp");
  float sc[K], of[K];
#pragma unroll
  for (int k = 0; k < K; ++k) { sc[k] = scale[lane + 32 * k]; of[k] = offset[lane + 32 * k]; }
  for (int base = 0; base < RPW; base += B) {
    PT w[B][K];
#pragma unroll
    for (int b = 0; b < B; ++b) {
      size_t row = rowOf(warp + (base + b) * WARPS);
      const PT* xp = reinterpret_cast<const PT*>(x) + (row != SIZE_MAX ? row * C + lane : 0);
#pragma unroll
      for (int k = 0; k < K; ++k) w[b][k] = row != SIZE_MAX ? xp[32 * k] : PT(0.f);
    }
#pragma unroll
    for (int b = 0; b < B; ++b) {
      float v[K], s = 0.f;
#pragma unroll
      for (int k = 0; k < K; ++k) { v[k] = (float)w[b][k]; s += v[k]; }
      for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
      const float mean = s / C;
      float q = 0.f;
#pragma unroll
      for (int k = 0; k < K; ++k) { const float d = v[k] - mean; q += d * d; }
      for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
      const float inv = rsqrtf(q / C + 1e-5f);
      const int r = warp + (base + b) * WARPS;
#pragma unroll
      for (int k = 0; k < K; ++k) {
        const int c = lane + 32 * k;
        const float y = ((v[k] - mean) * inv * sc[k] + of[k]) * (HACC ? XN_SCALE_H : XN_SCALE);
        Xs[swx(r, c)] = (unsigned char)__nv_cvt_float_to_fp8(y, __NV_SATFINITE, __NV_E4M3);
      }
    }
  }
}
constexpr size_t STAGE = (size_t)2 * NC * C;        // two e4m3 tiles [16 n][C k]
template <int WARPS, int MT, int XROUNDS> constexpr size_t smemOf() {
  constexpr int R = 16 * WARPS * MT, XR = R / XROUNDS, LDT = R + 8;
  constexpr size_t rows = (size_t)XR * C, ab = (size_t)2 * CH * LDT, ys = (size_t)WARPS * 16 * 32 * 2;
  constexpr size_t tail = ab > ys ? ab : ys;
  return XROUNDS == 1 ? (rows > 2 * STAGE + tail ? rows : 2 * STAGE + tail) : 2 * STAGE + (rows > tail ? rows : tail);
}
// WARPS warps of MT 16-row tiles each; XROUNDS > 1: the rows normed R / XROUNDS at a time beside the stages (each
// round's warps taking their fragments before the next), as triIn256K's rounds; XROUNDS 1: all the rows at once, the
// stages and the a/b staging taking their memory afterwards
template <int WARPS, int MT, int XROUNDS, class PT, bool HACC, bool SPLIT_LD = false>
__device__ __forceinline__ void triIn8Body(const float* __restrict__ pair, const float* __restrict__ mask,
    const float* __restrict__ lnScale, const float* __restrict__ lnOffset, const F8* __restrict__ Wt8, float alpha,
    F8* __restrict__ a, F8* __restrict__ b, F8* __restrict__ t2, int n, int np, size_t cs, Rect rm, unsigned* ovf
#if LF_EF2_LD_PAD32_SM89
    , int ldAB = 0
#endif
    ) {
#if LF_T8_DEVICE
  static_assert(MT == 1 || XROUNDS == 1, "row tiles a warp, or rounds");
  constexpr int R = 16 * WARPS * MT, NTH = 32 * WARPS, LDT = R + 8, XR = R / XROUNDS;
  static_assert(XR % 16 == 0 && XR % WARPS == 0 && (XROUNDS == 1 || XR % 16 == 0), "whole warps' rows a round");
  const unsigned pp = rm.J ? (unsigned)rm.size : (unsigned)np * (unsigned)np;
  if (rm.J) cs = rm.size;
  const unsigned Jr = rm.J ? (unsigned)rm.J : (unsigned)np;
  auto pairOf = [&](unsigned q) -> size_t {
    if (q >= pp) return SIZE_MAX;
    unsigned u = q, iq = u / Jr, i = rm.i0 + iq, j = rm.j0 + (u - iq * Jr);
    if (rm.T) { unsigned x = i; i = j; j = x; }
    return i < (unsigned)n && j < (unsigned)n ? (size_t)i * n + j : SIZE_MAX;
  };
  auto t2Row = [&](unsigned q) -> size_t {
    if (!rm.T) return q;
    unsigned u = q, iq = u / Jr; return (size_t)(u - iq * Jr) * (pp / Jr) + iq;
  };
  extern __shared__ __align__(16) unsigned char smem[];
  unsigned char* Xs = XROUNDS == 1 ? smem : smem + 2 * STAGE;      // the rows: whole (then the stages' memory), or a round's beside them
  auto W0 = [&](int s) { return smem + s * STAGE; };
  auto W1 = [&](int s) { return W0(s) + NC * C; };
  F8* Ta = (F8*)(smem + 2 * STAGE);
  F8* Tb = Ta + CH * LDT;
#if LF_EF2_TRIIN8_AB_STMATRIX && LF_T8H_DEVICE
  constexpr bool PACK_AB = WARPS == 4 && MT == 2 && NC == 16 &&
      ((__CUDA_ARCH__ >= 1200 && (HACC || ((LF_EF2_TRIIN8_AB_STMATRIX_EXT) & 1))) ||
       (__CUDA_ARCH__ == 1000 && ((LF_EF2_TRIIN8_AB_STMATRIX_EXT) & 2)));
#else
  constexpr bool PACK_AB = false;
#endif
  // One uint4 per channel and eight rows. Two extra vectors per channel
  // give the eight address lanes of each matrix distinct groups of four banks.
  constexpr int LDAB = R / 8 + 2;
  static_assert(!PACK_AB || CH * LDAB * sizeof(uint4) <= WARPS * 16 * 32 * 2, "A/B staging fits in the gate scratch");
  uint4* Tab = reinterpret_cast<uint4*>(Ta);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const unsigned row0 = blockIdx.x * R;
  const int abSteps = C / CH;
  const int ab0 = rm.ab0, nAb = (rm.ab1 < 0 ? abSteps : rm.ab1) - rm.ab0;
  const int steps = nAb + (t2 ? C / NC / 2 : 0);
  auto stepOf = [&](int i) { return i < nAb ? ab0 + i : abSteps + (i - nAb); };
  // step j's two tiles: a/b step j -> the projection's tile j and the gate's (2 C / NC on); a gating step -> the gating
  // linear's tiles 4 C / NC + 2 (j - abSteps) and + 1
  constexpr int PIECES = NC * (C / 16);
  auto issue = [&](int j, int st) {
    const size_t t0 = j < abSteps ? (size_t)j : (size_t)4 * C / NC + 2 * (j - abSteps);
    const size_t t1 = j < abSteps ? (size_t)2 * C / NC + j : t0 + 1;
    for (int t = (int)threadIdx.x; t < PIECES; t += NTH) {
      const int nn = t / (C / 16), c = (t % (C / 16)) * 16;
      cpAsync16(W0(st) + swx(nn, c), Wt8 + (t0 * NC + nn) * C + c, true);
      cpAsync16(W1(st) + swx(nn, c), Wt8 + (t1 * NC + nn) * C + c, true);
    }
    cpCommit();
  };
  uint32_t xa[MT][KS][4];
  if constexpr (XROUNDS == 1) {
    ln8Rows<R, WARPS, PT, HACC>(pair, [&](int r) { return pairOf(row0 + r); }, lnScale, lnOffset, Xs, warp, lane);
    __syncthreads();
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) ldA8(xa[mt][ks], Xs, (warp * MT + mt) * 16, ks, lane);
    __syncthreads();                    // every warp has its fragments: the stages take the rows' memory
    issue(stepOf(0), 0);
  } else {
    issue(stepOf(0), 0);                // (the stages have memory of their own here)
#pragma unroll 1
    for (int rd = 0; rd < XROUNDS; ++rd) {
      ln8Rows<XR, WARPS, PT, HACC>(pair, [&](int r) { return pairOf(row0 + rd * XR + r); }, lnScale, lnOffset, Xs, warp, lane);
      __syncthreads();
      if (warp * 16 / XR == rd) {
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) ldA8(xa[0][ks], Xs, warp * 16 - rd * XR, ks, lane);
      }
      __syncthreads();                  // the round's warps have their fragments: the next round's rows go there
    }
  }
  const int lrBase = warp * (16 * MT) + g;
#if LF_EF2_LD_PAD32_SM89
  // For SPLIT_LD, R=128 <= np guarantees row0..row0+R-1 crosses at most one logical row boundary.
  const unsigned i0Blk = SPLIT_LD ? (row0 / Jr) : 0u;
  const unsigned j0Blk = SPLIT_LD ? (row0 - i0Blk * Jr) : 0u;
  const size_t baseOffBlk = SPLIT_LD ? ((size_t)i0Blk * (unsigned)ldAB) : 0u;
  const unsigned padDiff = SPLIT_LD ? (unsigned)(ldAB - np) : 0u;
#endif
  float m0[MT], m1[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int lr0 = lrBase + mt * 16, lr1 = lr0 + 8;
    const size_t pr0 = pairOf(row0 + lr0), pr1 = pairOf(row0 + lr1);
    m0[mt] = pr0 != SIZE_MAX ? (mask ? mask[pr0] : 1.f) : 0.f; m1[mt] = pr1 != SIZE_MAX ? (mask ? mask[pr1] : 1.f) : 0.f;
  }
  float peak[MT][2] = {};
  for (int it = 0; it < steps; ++it) {
    const int j = stepOf(it), st = it & 1;
    const bool gating = j >= abSteps;
    cpWait<0>();
    __syncthreads();
    if (it + 1 < steps) issue(stepOf(it + 1), st ^ 1);
    const unsigned char *w0 = W0(st), *w1 = W1(st);
    float p[MT][NC / 8][4], q[MT][NC / 8][4];
    if constexpr (HACC) {
#if LF_T8H_DEVICE
      uint32_t ph[MT][NC / 8][2] = {}, qh[MT][NC / 8][2] = {};
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        uint32_t f0[4], f1[4];
        ldB8(f0, w0, ks, lane); ldB8(f1, w1, ks, lane);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          mma8h(ph[mt][0], xa[mt][ks], f0[0], f0[1]); mma8h(ph[mt][1], xa[mt][ks], f0[2], f0[3]);
          mma8h(qh[mt][0], xa[mt][ks], f1[0], f1[1]); mma8h(qh[mt][1], xa[mt][ks], f1[2], f1[3]);
        }
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NC / 8; ++nt) {
          float2 p0 = __half22float2(*reinterpret_cast<const half2*>(&ph[mt][nt][0]));
          float2 p1 = __half22float2(*reinterpret_cast<const half2*>(&ph[mt][nt][1]));
          float2 q0 = __half22float2(*reinterpret_cast<const half2*>(&qh[mt][nt][0]));
          float2 q1 = __half22float2(*reinterpret_cast<const half2*>(&qh[mt][nt][1]));
          p[mt][nt][0] = p0.x * alpha; p[mt][nt][1] = p0.y * alpha; p[mt][nt][2] = p1.x * alpha; p[mt][nt][3] = p1.y * alpha;
          q[mt][nt][0] = q0.x * alpha; q[mt][nt][1] = q0.y * alpha; q[mt][nt][2] = q1.x * alpha; q[mt][nt][3] = q1.y * alpha;
        }
#else
      __trap();
#endif
    } else {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NC / 8; ++nt)
#pragma unroll
          for (int e = 0; e < 4; ++e) { p[mt][nt][e] = 0.f; q[mt][nt][e] = 0.f; }
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        uint32_t f0[4], f1[4];
        ldB8(f0, w0, ks, lane); ldB8(f1, w1, ks, lane);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          mma8f(p[mt][0], xa[mt][ks], f0[0], f0[1]); mma8f(p[mt][1], xa[mt][ks], f0[2], f0[3]);
          mma8f(q[mt][0], xa[mt][ks], f1[0], f1[1]); mma8f(q[mt][1], xa[mt][ks], f1[2], f1[3]);
        }
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NC / 8; ++nt)
#pragma unroll
          for (int e = 0; e < 4; ++e) { p[mt][nt][e] *= alpha; q[mt][nt][e] *= alpha; }
    }
    if (gating) {
      const int c0 = 2 * (j - abSteps) * NC;                   // p the first tile's columns, q the second's
      if (!rm.T) {
        half* Ys = reinterpret_cast<half*>(smem + 2 * STAGE) + warp * 16 * 32;
        const int sw0 = (g >> 1) & 3;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
          for (int nt = 0; nt < NC / 8; ++nt) {
            const int c8p = (nt ^ sw0) * 8 + tig * 2, c8q = ((nt + 2) ^ sw0) * 8 + tig * 2;
            *reinterpret_cast<half2*>(Ys + g * 32 + c8p) = __floats2half2_rn(p[mt][nt][0], p[mt][nt][1]);
            *reinterpret_cast<half2*>(Ys + (g + 8) * 32 + c8p) = __floats2half2_rn(p[mt][nt][2], p[mt][nt][3]);
            *reinterpret_cast<half2*>(Ys + g * 32 + c8q) = __floats2half2_rn(q[mt][nt][0], q[mt][nt][1]);
            *reinterpret_cast<half2*>(Ys + (g + 8) * 32 + c8q) = __floats2half2_rn(q[mt][nt][2], q[mt][nt][3]);
          }
          __syncwarp();
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int r = i * 8 + g, c = tig * 8, csw = (tig ^ sw0) * 8;
            const unsigned qa = row0 + (warp * MT + mt) * 16 + r;
            if (qa < pp) {
              const uint4 h = *reinterpret_cast<const uint4*>(Ys + r * 32 + csw);
              if constexpr (HACC) ef2peak::addHalf8(peak[mt][i], h);
              *reinterpret_cast<uint2*>(t2 + (size_t)qa * C + c0 + c) = make_uint2(h2e4(h.x) | h2e4(h.y) << 16, h2e4(h.z) | h2e4(h.w) << 16);
            }
          }
          __syncwarp();
        }
      } else {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const int lr0 = lrBase + mt * 16, lr1 = lr0 + 8;
#pragma unroll
          for (int nt = 0; nt < NC / 8; ++nt) {
            const int c = c0 + nt * 8 + tig * 2;
            const unsigned qa = row0 + lr0, qb = row0 + lr1;
            const size_t ra = t2Row(qa), rb = t2Row(qb);
            if constexpr (HACC) {
#pragma unroll
              for (int side = 0; side < 2; ++side) {
                ef2peak::add(peak[mt][side], p[mt][nt][2 * side], p[mt][nt][2 * side + 1]);
                ef2peak::add(peak[mt][side], q[mt][nt][2 * side], q[mt][nt][2 * side + 1]);
              }
            }
            if (qa < pp) t2St(t2 + ra * C + c, p[mt][nt][0], p[mt][nt][1]);
            if (qb < pp) t2St(t2 + rb * C + c, p[mt][nt][2], p[mt][nt][3]);
            if (qa < pp) t2St(t2 + ra * C + c + NC, q[mt][nt][0], q[mt][nt][1]);
            if (qb < pp) t2St(t2 + rb * C + c + NC, q[mt][nt][2], q[mt][nt][3]);
          }
        }
      }
    } else {
      // column 2ch is a's channel ch, 2ch+1 b's: the thread's columns nt*8 + 2 tig are channel nt*4 + tig
      uint32_t packed[4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int lr0 = lrBase + mt * 16, lr1 = lr0 + 8;
#pragma unroll
        for (int nt = 0; nt < NC / 8; ++nt) {
          const int ch = nt * 4 + tig;
          const float a0 = p[mt][nt][0] * sigmH(q[mt][nt][0]) * m0[mt];
          const float b0 = p[mt][nt][1] * sigmH(q[mt][nt][1]) * m0[mt];
          const float a1 = p[mt][nt][2] * sigmH(q[mt][nt][2]) * m1[mt];
          const float b1 = p[mt][nt][3] * sigmH(q[mt][nt][3]) * m1[mt];
          if constexpr (HACC) {
            // Check the actual pre-store values and the gate sums. The sigmoid
            // alone maps +/-infinity back to a finite 1 or 0.
            ef2peak::add(peak[mt][0], q[mt][nt][0], q[mt][nt][1]);
            ef2peak::add(peak[mt][1], q[mt][nt][2], q[mt][nt][3]);
            ef2peak::add(peak[mt][0], a0, b0);
            ef2peak::add(peak[mt][1], a1, b1);
          }
          if constexpr (PACK_AB) {
            const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a0, b0), __NV_SATFINITE, __NV_E4M3);
            const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(a1, b1), __NV_SATFINITE, __NV_E4M3);
            packed[2 * mt + nt] = lo | (hi << 16);
          } else {
            Ta[ch * LDT + lr0] = F8(a0);
            Tb[ch * LDT + lr0] = F8(b0);
            Ta[ch * LDT + lr1] = F8(a1);
            Tb[ch * LDT + lr1] = F8(b1);
          }
        }
      }
      if constexpr (PACK_AB) {
        // Lane 4*g+tig has (a,b) pairs for rows g and g+8. After transpose
        // address lane 8*(2*mt+nt)+2*tig+side names channel 4*nt+tig
        // and the eight rows starting at 32*warp+16*mt+8*side.
        const int ch = (lane >> 1) & 7, vec = 4 * warp + 2 * (lane >> 4) + (lane & 1);
        const uint32_t addr = (uint32_t)__cvta_generic_to_shared(Tab + ch * LDAB + vec);
        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};"
                     :: "r"(addr), "r"(packed[0]), "r"(packed[1]), "r"(packed[2]), "r"(packed[3]) : "memory");
      }
      __syncthreads();
      for (int t = (int)threadIdx.x; t < CH * (R / 8); t += NTH) {
        const int ch = t / (R / 8), rr = (t % (R / 8)) * 8;
        const unsigned row = row0 + rr;
#if LF_EF2_LD_PAD32_SM89
        const size_t rowLim = SPLIT_LD ? (size_t)pp : cs;
        if (row < rowLim) {
          size_t off;
          if constexpr (SPLIT_LD) {
            const unsigned d = j0Blk + (unsigned)rr;
            off = baseOffBlk + d + (d >= Jr ? padDiff : 0u);
          } else {
            off = row;
          }
          const size_t at = (size_t)(j * CH + ch) * cs + off;
#else
        if (row < cs) {
          const size_t at = (size_t)(j * CH + ch) * cs + row;
#endif
          if constexpr (PACK_AB) {
            const uint4 v = Tab[ch * LDAB + rr / 8];
            if (a) *reinterpret_cast<uint2*>(a + at) = make_uint2(__byte_perm(v.x, v.y, 0x6420), __byte_perm(v.z, v.w, 0x6420));
            if (b) *reinterpret_cast<uint2*>(b + at) = make_uint2(__byte_perm(v.x, v.y, 0x7531), __byte_perm(v.z, v.w, 0x7531));
          } else {
            if (a) *reinterpret_cast<uint2*>(a + at) = *reinterpret_cast<const uint2*>(Ta + ch * LDT + rr);
            if (b) *reinterpret_cast<uint2*>(b + at) = *reinterpret_cast<const uint2*>(Tb + ch * LDT + rr);
          }
        }
      }
    }
  }
  if constexpr (HACC) {
    bool failed = false;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        if (ef2peak::bad(peak[mt][side]) && pairOf(row0 + lrBase + 16 * mt + 8 * side) != SIZE_MAX) failed = true;
      }
    }
    if (failed) atomicExch(ovf, 1u);
  }
#endif
}

// The extra argument belongs only to the half-sum entry.
template <int WARPS, int MT, int XROUNDS, int MINB, class PT, bool HACC = false>
__global__ void __launch_bounds__(WARPS * 32, MINB) triIn8K256(const float* __restrict__ pair, const float* __restrict__ mask,
    const float* __restrict__ lnScale, const float* __restrict__ lnOffset, const F8* __restrict__ Wt8, float alpha,
    F8* __restrict__ a, F8* __restrict__ b, F8* __restrict__ t2, int n, int np, size_t cs, Rect rm) {
  static_assert(!HACC, "half sums need an overflow flag");
  triIn8Body<WARPS, MT, XROUNDS, PT, false>(pair, mask, lnScale, lnOffset, Wt8, alpha, a, b, t2, n, np, cs, rm, nullptr);
}

template <int WARPS, int MT, int XROUNDS, int MINB, class PT>
__global__ void __launch_bounds__(WARPS * 32, MINB) triIn8HalfK256(const float* __restrict__ pair, const float* __restrict__ mask,
    const float* __restrict__ lnScale, const float* __restrict__ lnOffset, const F8* __restrict__ Wt8, float alpha,
    F8* __restrict__ a, F8* __restrict__ b, F8* __restrict__ t2, int n, int np, size_t cs, Rect rm, unsigned* ovf) {
  triIn8Body<WARPS, MT, XROUNDS, PT, true>(pair, mask, lnScale, lnOffset, Wt8, alpha, a, b, t2, n, np, cs, rm, ovf);
}
#if LF_EF2_LD_PAD32_SM89
__global__ void __launch_bounds__(4 * 32, 3) triIn8LdK256(const float* __restrict__ pair, const float* __restrict__ mask,
    const float* __restrict__ lnScale, const float* __restrict__ lnOffset, const F8* __restrict__ Wt8, float alpha,
    F8* __restrict__ a, F8* __restrict__ b, F8* __restrict__ t2, int n, int np, size_t cs, Rect rm, int ldAB) {
  triIn8Body<4, 2, 1, __nv_bfloat16, false, true>(pair, mask, lnScale, lnOffset, Wt8, alpha, a, b, t2, n, np, cs, rm, nullptr, ldAB);
}
__global__ void __launch_bounds__(4 * 32, 3) triIn8HalfLdK256(const float* __restrict__ pair, const float* __restrict__ mask,
    const float* __restrict__ lnScale, const float* __restrict__ lnOffset, const F8* __restrict__ Wt8, float alpha,
    F8* __restrict__ a, F8* __restrict__ b, F8* __restrict__ t2, int n, int np, size_t cs, Rect rm, unsigned* ovf, int ldAB) {
  triIn8Body<4, 2, 1, __nv_bfloat16, true, true>(pair, mask, lnScale, lnOffset, Wt8, alpha, a, b, t2, n, np, cs, rm, ovf, ldAB);
}
#endif

__global__ void triTiles8K(const half* __restrict__ wt, F8* __restrict__ out, int Cc, float s) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)5 * Cc * Cc) return;
  const int tile = (int)(t / ((size_t)16 * Cc)), rem = (int)(t % ((size_t)16 * Cc)), nn = rem / Cc, k = rem % Cc;
  out[t] = F8(__half2float(wt[(size_t)tile * Cc * 16 + (size_t)k * 16 + nn]) * s);
}
__global__ void absMaxHalfK(const half* __restrict__ w, size_t n, unsigned* __restrict__ out) {
  float m = 0.f;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) m = fmaxf(m, fabsf(__half2float(w[i])));
  for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
  if ((threadIdx.x & 31) == 0) atomicMax(out, __float_as_uint(m));
}
void launchTriTiles8(const half* wt, F8* out, int Cc, float s, cudaStream_t stream) {
  const size_t n = (size_t)5 * Cc * Cc;
  triTiles8K<<<(unsigned)((n + 255) / 256), 256, 0, stream>>>(wt, out, Cc, s);
}
void launchAbsMaxHalf(const half* w, size_t n, unsigned* out, cudaStream_t stream) { absMaxHalfK<<<256, 256, 0, stream>>>(w, n, out); }
size_t triIn8Smem256(int form) {
  return form == ROUNDS16 ? smemOf<16, 1, 8>() : form == WHOLE8 ? smemOf<8, 1, 1>() : smemOf<4, 2, 1>();
}
cudaError_t launchTriIn8_256(int form, bool pairBf16, unsigned* ovf, const float* pair, const float* mask, const float* lnScale,
                      const float* lnOffset, const F8* Wt8, float inv, F8* a, F8* b, F8* t2, int n, int np, size_t cs, Rect rm,
                      cudaStream_t stream
#if LF_EF2_LD_PAD32_SM89
                      , int ldAB
#endif
                      ) {
  cudaError_t status = cudaSuccess;
#if LF_EF2_LD_PAD32_SM89
  if (ldAB > 0 && ldAB != np) {
    if (form != TILES4 || !pairBf16 || rm.J != 0 || ldAB < np || (ldAB & 15) || (np & 15) || np < 128) {
      return cudaErrorInvalidValue;
    }
    const size_t pp = (size_t)np * np;
    const size_t smem = smemOf<4, 2, 1>();
    const unsigned grid = (unsigned)((pp + 127) / 128);
#if LF_EF2_TRIIN8_H16 && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1208)
    if (ovf) {
      const float alphaH = inv / XN_SCALE_H;
      static thread_local size_t readyH = 0;
#if LF_EF2_MMA8H_SM89
      static std::atomic<int> hReadyLd[64]{};
      int dev = -1;
      const cudaError_t devErr = cudaGetDevice(&dev);
      const bool gotDev = (devErr == cudaSuccess && dev >= 0 && dev < 64);
      if (!gotDev && devErr != cudaSuccess) (void)cudaGetLastError();
      int st = gotDev ? hReadyLd[dev].load(std::memory_order_acquire) : -1;
      if (gotDev && st == 0) {
        cudaFuncAttributes attr{};
        int maxOptin = 0;
        cudaError_t err = cudaFuncGetAttributes(&attr, triIn8HalfLdK256);
        if (err == cudaSuccess) err = cudaDeviceGetAttribute(&maxOptin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        const bool okAttr = (err == cudaSuccess && attr.ptxVersion >= 89 && attr.binaryVersion >= 89 &&
                             attr.numRegs > 4 && attr.maxThreadsPerBlock >= 128 &&
                             attr.localSizeBytes == 0 && (size_t)attr.sharedSizeBytes + smem <= (size_t)maxOptin);
        if (okAttr) err = lf_fp8::smemOnce(triIn8HalfLdK256, readyH, smem);
        if (okAttr && err == cudaSuccess) st = 1;
        else { if (err != cudaSuccess) (void)cudaGetLastError(); st = -1; }
        hReadyLd[dev].store(st, std::memory_order_release);
      }
      if (st != 1) {
        static thread_local size_t readyLdFb = 0;
        if ((status = lf_fp8::smemOnce(triIn8LdK256, readyLdFb, smem)) != cudaSuccess) return status;
        triIn8LdK256<<<grid, 128, smem, stream>>>(pair, mask, lnScale, lnOffset, Wt8, inv / XN_SCALE, a, b, t2, n, np, cs, rm, ldAB);
        return status;
      }
      triIn8HalfLdK256<<<grid, 128, smem, stream>>>(pair, mask, lnScale, lnOffset, Wt8, alphaH, a, b, t2, n, np, cs, rm, ovf, ldAB);
      return status;
#else
      if ((status = lf_fp8::smemOnce(triIn8HalfLdK256, readyH, smem)) != cudaSuccess) return status;
      triIn8HalfLdK256<<<grid, 128, smem, stream>>>(pair, mask, lnScale, lnOffset, Wt8, alphaH, a, b, t2, n, np, cs, rm, ovf, ldAB);
      return status;
#endif
    }
#endif
    static thread_local size_t readyLd = 0;
    if ((status = lf_fp8::smemOnce(triIn8LdK256, readyLd, smem)) != cudaSuccess) return status;
    triIn8LdK256<<<grid, 128, smem, stream>>>(pair, mask, lnScale, lnOffset, Wt8, inv / XN_SCALE, a, b, t2, n, np, cs, rm, ldAB);
    return status;
  }
#endif
  auto go = [&](auto wtag, auto mtag, auto xtag, auto btag, auto ptag, auto htag) {
    constexpr int WARPS = decltype(wtag)::value, MT = decltype(mtag)::value, XROUNDS = decltype(xtag)::value, MINB = decltype(btag)::value;
    constexpr bool HACC = decltype(htag)::value;
    using PT = typename decltype(ptag)::type;
    constexpr int R = 16 * WARPS * MT;
    const size_t smem = smemOf<WARPS, MT, XROUNDS>();
    const float alpha = inv / (HACC ? XN_SCALE_H : XN_SCALE);
    static thread_local size_t ready = 0;
    if constexpr (HACC) {
#if LF_EF2_MMA8H_SM89
      static std::atomic<int> hReady[64]{};
      int dev = -1;
      const cudaError_t devErr = cudaGetDevice(&dev);
      const bool gotDev = (devErr == cudaSuccess && dev >= 0 && dev < 64);
      if (!gotDev && devErr != cudaSuccess) (void)cudaGetLastError();
      int st = gotDev ? hReady[dev].load(std::memory_order_acquire) : -1;
      if (gotDev && st == 0) {
        cudaFuncAttributes a{};
        int maxOptin = 0;
        cudaError_t err = cudaFuncGetAttributes(&a, triIn8HalfK256<WARPS, MT, XROUNDS, MINB, PT>);
        if (err == cudaSuccess) {
          err = cudaDeviceGetAttribute(&maxOptin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        }
        const bool okAttr = (err == cudaSuccess && a.ptxVersion >= 89 && a.binaryVersion >= 89 &&
                             a.numRegs > 4 && a.maxThreadsPerBlock >= 32 * WARPS &&
                             a.localSizeBytes == 0 && (size_t)a.sharedSizeBytes + smem <= (size_t)maxOptin);
        if (okAttr) {
          err = lf_fp8::smemOnce(triIn8HalfK256<WARPS, MT, XROUNDS, MINB, PT>, ready, smem);
        }
        if (okAttr && err == cudaSuccess) {
          st = 1;
        } else {
          if (err != cudaSuccess) (void)cudaGetLastError();
          st = -1;
        }
        hReady[dev].store(st, std::memory_order_release);
      }
      if (st != 1) {
        static thread_local size_t readyFallback = 0;
        if ((status = lf_fp8::smemOnce(triIn8K256<WARPS, MT, XROUNDS, MINB, PT, false>, readyFallback, smem)) != cudaSuccess) return;
        triIn8K256<WARPS, MT, XROUNDS, MINB, PT, false><<<(unsigned)((cs + R - 1) / R), 32 * WARPS, smem, stream>>>(
          pair, mask, lnScale, lnOffset, Wt8, inv / XN_SCALE, a, b, t2, n, np, cs, rm);
        return;
      }
      triIn8HalfK256<WARPS, MT, XROUNDS, MINB, PT><<<(unsigned)((cs + R - 1) / R), 32 * WARPS, smem, stream>>>(
        pair, mask, lnScale, lnOffset, Wt8, alpha, a, b, t2, n, np, cs, rm, ovf);
#else
      if ((status = lf_fp8::smemOnce(triIn8HalfK256<WARPS, MT, XROUNDS, MINB, PT>, ready, smem)) != cudaSuccess) return;
      triIn8HalfK256<WARPS, MT, XROUNDS, MINB, PT><<<(unsigned)((cs + R - 1) / R), 32 * WARPS, smem, stream>>>(
        pair, mask, lnScale, lnOffset, Wt8, alpha, a, b, t2, n, np, cs, rm, ovf);
#endif
    } else {
      if ((status = lf_fp8::smemOnce(triIn8K256<WARPS, MT, XROUNDS, MINB, PT, HACC>, ready, smem)) != cudaSuccess) return;
      triIn8K256<WARPS, MT, XROUNDS, MINB, PT, HACC><<<(unsigned)((cs + R - 1) / R), 32 * WARPS, smem, stream>>>(
        pair, mask, lnScale, lnOffset, Wt8, alpha, a, b, t2, n, np, cs, rm);
    }
  };
  struct BF { using type = __nv_bfloat16; }; struct FL { using type = float; };
  auto types = [&](auto f) {
    if (pairBf16) f(BF{});
    else f(FL{});
  };
  using I = std::integral_constant<int, 1>; using I2 = std::integral_constant<int, 2>; using I4 = std::integral_constant<int, 4>;
  using I8 = std::integral_constant<int, 8>; using I16 = std::integral_constant<int, 16>; using I3 = std::integral_constant<int, 3>;
  using F = std::false_type;
#if !(LF_EF2_TRIIN8_H16 && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1208))
  (void)ovf;
#endif
  if (form == ROUNDS16) types([&](auto pt) { go(I16{}, I{}, I8{}, I{}, pt, F{}); });
  else if (form == WHOLE8) types([&](auto pt) { go(I8{}, I{}, I{}, I2{}, pt, F{}); });
#if LF_EF2_TRIIN8_H16 && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1208)
  else if (ovf) types([&](auto pt) { go(I4{}, I2{}, I{}, I3{}, pt, std::true_type{}); });
#endif
  else types([&](auto pt) { go(I4{}, I2{}, I{}, I3{}, pt, F{}); });
  return status;
}
}  // namespace f8t
