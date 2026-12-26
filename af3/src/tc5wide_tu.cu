// tc5wide_tu.cu - Separate translation unit for B200 (sm_100a, tcgen05) wide-pair triangle kernels.
// Auto-globbed by build.sh. Guarded by LF_TC5_WIDE (default 1; 0 compiles to an empty TU) and
// __CUDA_ARCH_FEAT_SM100_ALL (empty stubs on non-sm_100a architectures; ready() probes maxThreadsPerBlock==32
// on sm_100a so plain compute_100 PTX stays cleanly off). Zero -lcuda, zero pointer-aliasing qualifiers.
// V2 upgrades C>=320 triOut and all C=256..512 triIn to native 2-CTA TMA (UTMALDG.3D.2CTA), single-arrive aFull,
// and relaxed dFree (purging K-loop MEMBAR.ALL.GPU/ERRBAR/CGAERRBAR), keeps V1 sync for HBM-bound C=256 triOut,
// and hardens LN (0x1p-72f overflow retry), negative-tail sigmoid, and capture-safe multi-GPU ready().
#include "tc5wide.h"

#if LF_TC5_WIDE
#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace tc5wide {

#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
#define LF_TC5WIDE_DEV 1
#else
#define LF_TC5WIDE_DEV 0
#endif

namespace {

using B16  = __nv_bfloat16;
using B162 = __nv_bfloat162;

#if LF_TC5WIDE_DEV
__global__ void __launch_bounds__(32) tc5wideProbeK() {}
#else
__global__ void __launch_bounds__(1) tc5wideProbeK() {}
#endif

__global__ void kMajorExactK(const half* w, half* t, int K, int N) {
  const unsigned e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= (unsigned)K * (unsigned)N) return;
  const unsigned n = e / (unsigned)K, k = e - n * (unsigned)K;
  t[e] = w[(size_t)k * N + n];
}

#if LF_TC5WIDE_DEV
constexpr uint32_t SW128 = 2u;

__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ constexpr uint32_t idesc(int M, int N) {
  return (1u << 4) | ((uint32_t)(N >> 3) << 17) | ((uint32_t)(M >> 4) << 24);
}
__device__ __forceinline__ uint64_t sdesc(uint32_t addr, uint32_t lbo, uint32_t sbo, uint32_t layout = 0) {
  return ((uint64_t)(addr >> 4) & 0x3fff) | ((uint64_t)((lbo >> 4) & 0x3fff) << 16) |
         ((uint64_t)((sbo >> 4) & 0x3fff) << 32) | (1ull << 46) | ((uint64_t)layout << 61);
}
// 1-MUFU exact negative-tail sigmoid down to x=-87 (max rel err 1.0e-5, NaN/Inf-safe, zero MUFU.RCP/branches).
__device__ __forceinline__ float sigmFast(float x) {
  const float y = 1.f + __expf(-x);
  float r = __uint_as_float(0x7EF311C2u - __float_as_uint(y));
  r = fmaf(r, fmaf(-y, r, 1.f), r);
  r = fmaf(r, fmaf(-y, r, 1.f), r);
  return (x <= -87.f) ? 0.f : r;
}
__device__ __forceinline__ float2 bf2f(uint32_t w) {
  return __bfloat1622float2(*reinterpret_cast<const B162*>(&w));
}
__device__ __forceinline__ uint32_t f2bf2(float a, float b) {
  const B162 v = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&v);
}
__device__ __forceinline__ uint16_t f2bf1(float a) {
  const B16 v = __float2bfloat16_rn(a);
  return *reinterpret_cast<const uint16_t*>(&v);
}
__device__ __forceinline__ uint32_t f16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ uint16_t e4m3x2(float lo, float hi) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ void stCs16(void* dst, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ void stCs8(void* dst, uint2 v) {
  asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" :: "l"(dst), "r"(v.x), "r"(v.y) : "memory");
}
__device__ __forceinline__ void barInit(uint64_t* m, int n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(su(m)), "r"(n) : "memory");
}
__device__ __forceinline__ void barArrive(uint64_t* m) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(su(m)) : "memory");
}
__device__ __forceinline__ void barArriveRelaxed(uint64_t* m) {
  asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];" :: "r"(su(m)) : "memory");
}
__device__ __forceinline__ void barExpect(uint64_t* m, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(su(m)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void barWait(uint64_t* m, uint32_t parity) {
  asm volatile("{\n\t.reg .pred p;\n\tW: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1, %2;\n\t@!p bra W;\n\t}\n"
               :: "r"(su(m)), "r"(parity), "r"(0x989680u) : "memory");
}
__device__ __forceinline__ void fenceBefore() { asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void fenceAfter()  { asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void fenceProxy()  { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void epiSync()     { asm volatile("barrier.cta.sync 1, 128;" ::: "memory"); }
__device__ __forceinline__ void lnSync()      { asm volatile("barrier.cta.sync 2, 128;" ::: "memory"); }
__device__ __forceinline__ void clusterSync() {
  asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ void arriveEvenRel(uint64_t* m) {
  asm volatile("{\n\t.reg .b32 a;\n\tmapa.shared::cluster.u32 a, %0, 0;\n\tmbarrier.arrive.release.cluster.shared::cluster.b64 _, [a];\n\t}\n"
               :: "r"(su(m)) : "memory");
}
__device__ __forceinline__ void arriveEvenRelaxed(uint64_t* m) {
  asm volatile("{\n\t.reg .b32 a;\n\tmapa.shared::cluster.u32 a, %0, 0;\n\tmbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [a];\n\t}\n"
               :: "r"(su(m)) : "memory");
}
__device__ __forceinline__ void tma3(void* dst, const CUtensorMap* map, int c0, int c1, int c2, uint64_t* m) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
               :: "r"(su(dst)), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(c2), "r"(su(m)) : "memory");
}
// Native 2-CTA TMA load: each CTA lands its half into local SMEM and signals rank 0's mbarrier.
__device__ __forceinline__ void tma3_2cta(void* dst, const CUtensorMap* map, int c0, int c1, int c2, uint64_t* m) {
  asm volatile("{\n\t.reg .b32 a;\n\tmapa.shared::cluster.u32 a, %5, 0;\n\t"
               "cp.async.bulk.tensor.3d.cta_group::2.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [a];\n\t}\n"
               :: "r"(su(dst)), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(c2), "r"(su(m)) : "memory");
}
__device__ __forceinline__ void tmaStore3(const CUtensorMap* map, const void* src, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];"
               :: "l"((uint64_t)map), "r"(su(src)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__device__ __forceinline__ void bulkCommit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void bulkWaitRead() {
  asm volatile("cp.async.bulk.wait_group.read %0;" :: "n"(N) : "memory");
}
template <int N> __device__ __forceinline__ void bulkWait() {
  asm volatile("cp.async.bulk.wait_group %0;" :: "n"(N) : "memory");
}
__device__ __forceinline__ void mma2F16(uint32_t d, uint64_t a, uint64_t b, uint32_t id, bool acc) {
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p;\n\t}\n"
               :: "r"(d), "l"(a), "l"(b), "r"(id), "r"((uint32_t)acc));
}
__device__ __forceinline__ void commit2(uint64_t* m) {
  asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;"
               :: "r"(su(m)), "h"((uint16_t)3) : "memory");
}
#define TC5W_R32(r) "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]), \
  "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]), \
  "=r"(r[16]), "=r"(r[17]), "=r"(r[18]), "=r"(r[19]), "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]), \
  "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]), "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31])
__device__ __forceinline__ void ld32(uint32_t addr, uint32_t* r) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
               "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
               : TC5W_R32(r) : "r"(addr));
}
__device__ __forceinline__ void ldWait() { asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory"); }
#undef TC5W_R32

// In-place 3-pass exact CenterNorm over sA (loaded as kch slabs of [64 ch][128 rows] bf16 ->
// transposed in-place slab-by-slab via lnSync into [128 rows][64 ch] f16 SW128). Zero sProd SMEM!
// Uses __fdiv_rn mean and retries with 0x1p-72f scaling on !isfinite(mean/q0/q1) so full BF16 range +-3.38e38
// stays exact and NaN/Inf-free while keeping the normal path untouched and lnSync() completely uniform.
template <int C, int RUN_R, int LN_STRIDE>
__device__ __forceinline__ void centerNormInPlace(unsigned char* sA, const float* lnS, int kch, int K, int r) {
  const int rSw = r & 7;
  const int prodOff = (RUN_R == 128) ? (r * 2) : ((r >> 6) * 8192 + (r & 63) * 2);
  constexpr int chStride = (RUN_R == 128) ? 256 : 128;
  constexpr float invC = 1.f / (float)C;
  const float deadCnt = (float)(C - K);

  float sum0 = 0.f, sum1 = 0.f;
  for (int k = 0; k < kch; ++k) {
    const unsigned char* sb = sA + (uint32_t)k * 16384u + prodOff;
#pragma unroll 4
    for (int ch = 0; ch < 64; ch += 2) {
      const uint16_t lo = *reinterpret_cast<const uint16_t*>(sb + ch * chStride);
      const uint16_t hi = *reinterpret_cast<const uint16_t*>(sb + (ch + 1) * chStride);
      const float2 f = bf2f((uint32_t)lo | ((uint32_t)hi << 16));
      sum0 += f.x; sum1 += f.y;
    }
  }
  float mean = __fdiv_rn(fmaf(0.5f, sum0, 0.5f * sum1), (float)(C / 2));

  float q0 = (K < C) ? ((deadCnt * mean) * mean) : 0.f, q1 = 0.f;
  for (int k = 0; k < kch; ++k) {
    const unsigned char* sb = sA + (uint32_t)k * 16384u + prodOff;
#pragma unroll 4
    for (int ch = 0; ch < 64; ch += 2) {
      const uint16_t lo = *reinterpret_cast<const uint16_t*>(sb + ch * chStride);
      const uint16_t hi = *reinterpret_cast<const uint16_t*>(sb + (ch + 1) * chStride);
      const float2 f = bf2f((uint32_t)lo | ((uint32_t)hi << 16));
      const float d0 = f.x - mean, d1 = f.y - mean;
      q0 = fmaf(d0, d0, q0);
      q1 = fmaf(d1, d1, q1);
    }
  }
  float inv = rsqrtf(fmaf(q0, invC, fmaf(q1, invC, 1e-5f)));
  float dScale = 1.f;

  if (__builtin_expect(!(isfinite(mean) && isfinite(q0) && isfinite(q1)), 0)) {
    constexpr float S = 0x1p-72f;
    float s0 = 0.f, s1 = 0.f;
#pragma unroll 1
    for (int k = 0; k < kch; ++k) {
      const unsigned char* sb = sA + (uint32_t)k * 16384u + prodOff;
#pragma unroll 1
      for (int ch = 0; ch < 64; ch += 2) {
        const uint16_t lo = *reinterpret_cast<const uint16_t*>(sb + ch * chStride);
        const uint16_t hi = *reinterpret_cast<const uint16_t*>(sb + (ch + 1) * chStride);
        const float2 f = bf2f((uint32_t)lo | ((uint32_t)hi << 16));
        s0 += f.x * S; s1 += f.y * S;
      }
    }
    mean = __fdiv_rn(fmaf(0.5f, s0, 0.5f * s1), (float)(C / 2));
    q0 = (K < C) ? ((deadCnt * mean) * mean) : 0.f;
    q1 = 0.f;
#pragma unroll 1
    for (int k = 0; k < kch; ++k) {
      const unsigned char* sb = sA + (uint32_t)k * 16384u + prodOff;
#pragma unroll 1
      for (int ch = 0; ch < 64; ch += 2) {
        const uint16_t lo = *reinterpret_cast<const uint16_t*>(sb + ch * chStride);
        const uint16_t hi = *reinterpret_cast<const uint16_t*>(sb + (ch + 1) * chStride);
        const float2 f = bf2f((uint32_t)lo | ((uint32_t)hi << 16));
        const float d0 = fmaf(f.x, S, -mean), d1 = fmaf(f.y, S, -mean);
        q0 = fmaf(d0, d0, q0);
        q1 = fmaf(d1, d1, q1);
      }
    }
    const float eps = (q0 > 0.f || q1 > 0.f) ? 0.f : 1e-5f;
    inv = rsqrtf(fmaf(q0, invC, fmaf(q1, invC, eps)));
    dScale = S;
  }

  for (int k = 0; k < kch; ++k) {
    unsigned char* slab = sA + (uint32_t)k * 16384u;
    const unsigned char* sb = slab + prodOff;
    uint32_t v[32];
#pragma unroll
    for (int e = 0; e < 32; ++e) {
      const uint16_t lo = *reinterpret_cast<const uint16_t*>(sb + (2 * e) * chStride);
      const uint16_t hi = *reinterpret_cast<const uint16_t*>(sb + (2 * e + 1) * chStride);
      v[e] = (uint32_t)lo | ((uint32_t)hi << 16);
    }
    lnSync();
    unsigned char* dstRow = slab + (uint32_t)r * 128u;
#pragma unroll
    for (int c8 = 0; c8 < 8; ++c8) {
      const int ch0 = k * 64 + c8 * 8;
      const float4 sc0 = *reinterpret_cast<const float4*>(lnS + ch0);
      const float4 sc1 = *reinterpret_cast<const float4*>(lnS + ch0 + 4);
      const float4 of0 = *reinterpret_cast<const float4*>(lnS + LN_STRIDE + ch0);
      const float4 of1 = *reinterpret_cast<const float4*>(lnS + LN_STRIDE + ch0 + 4);
      const float2 f0 = bf2f(v[4 * c8 + 0]), f1 = bf2f(v[4 * c8 + 1]);
      const float2 f2 = bf2f(v[4 * c8 + 2]), f3 = bf2f(v[4 * c8 + 3]);
      const uint32_t o0 = f16x2(fmaf(f0.x, dScale, -mean) * inv * sc0.x + of0.x,
                                fmaf(f0.y, dScale, -mean) * inv * sc0.y + of0.y);
      const uint32_t o1 = f16x2(fmaf(f1.x, dScale, -mean) * inv * sc0.z + of0.z,
                                fmaf(f1.y, dScale, -mean) * inv * sc0.w + of0.w);
      const uint32_t o2 = f16x2(fmaf(f2.x, dScale, -mean) * inv * sc1.x + of1.x,
                                fmaf(f2.y, dScale, -mean) * inv * sc1.y + of1.y);
      const uint32_t o3 = f16x2(fmaf(f3.x, dScale, -mean) * inv * sc1.z + of1.z,
                                fmaf(f3.y, dScale, -mean) * inv * sc1.w + of1.w);
      *reinterpret_cast<uint4*>(dstRow + ((c8 ^ rSw) << 4)) = make_uint4(o0, o1, o2, o3);
    }
  }
}

// Exact 2-pass FP32 LayerNorm in-place (BF16 -> FP16 SW128) with 0x1p-72f retry on !isfinite(mean/q0/q1).
template <int C>
__device__ __forceinline__ void lnInPlaceF16(unsigned char* aBuf, const float* lnS, int r) {
  constexpr int KCH = C / 64;
  constexpr float invC = 1.f / (float)C;
  const int rSw = r & 7;

  float sum0 = 0.f, sum1 = 0.f;
  for (int k = 0; k < KCH; ++k) {
    const unsigned char* slab = aBuf + (uint32_t)k * 16384u + (uint32_t)r * 128u;
#pragma unroll 2
    for (int c8 = 0; c8 < 8; ++c8) {
      const uint4 w = *reinterpret_cast<const uint4*>(slab + ((c8 ^ rSw) << 4));
      const float2 f0 = bf2f(w.x), f1 = bf2f(w.y), f2 = bf2f(w.z), f3 = bf2f(w.w);
      sum0 += (f0.x + f1.x) + (f2.x + f3.x);
      sum1 += (f0.y + f1.y) + (f2.y + f3.y);
    }
  }
  float mean = __fdiv_rn(fmaf(0.5f, sum0, 0.5f * sum1), (float)(C / 2));

  float q0 = 0.f, q1 = 0.f;
  for (int k = 0; k < KCH; ++k) {
    const unsigned char* slab = aBuf + (uint32_t)k * 16384u + (uint32_t)r * 128u;
#pragma unroll 2
    for (int c8 = 0; c8 < 8; ++c8) {
      const uint4 w = *reinterpret_cast<const uint4*>(slab + ((c8 ^ rSw) << 4));
      const float2 f0 = bf2f(w.x), f1 = bf2f(w.y), f2 = bf2f(w.z), f3 = bf2f(w.w);
      const float d0 = f0.x - mean, d1 = f0.y - mean, d2 = f1.x - mean, d3 = f1.y - mean;
      const float d4 = f2.x - mean, d5 = f2.y - mean, d6 = f3.x - mean, d7 = f3.y - mean;
      q0 = fmaf(d0, d0, fmaf(d2, d2, fmaf(d4, d4, fmaf(d6, d6, q0))));
      q1 = fmaf(d1, d1, fmaf(d3, d3, fmaf(d5, d5, fmaf(d7, d7, q1))));
    }
  }
  float inv = rsqrtf(fmaf(q0, invC, fmaf(q1, invC, 1e-5f)));
  float dScale = 1.f;

  if (__builtin_expect(!(isfinite(mean) && isfinite(q0) && isfinite(q1)), 0)) {
    constexpr float S = 0x1p-72f;
    float s0 = 0.f, s1 = 0.f;
#pragma unroll 1
    for (int k = 0; k < KCH; ++k) {
      const unsigned char* slab = aBuf + (uint32_t)k * 16384u + (uint32_t)r * 128u;
#pragma unroll 1
      for (int c8 = 0; c8 < 8; ++c8) {
        const uint4 w = *reinterpret_cast<const uint4*>(slab + ((c8 ^ rSw) << 4));
        const float2 f0 = bf2f(w.x), f1 = bf2f(w.y), f2 = bf2f(w.z), f3 = bf2f(w.w);
        s0 += (f0.x * S + f1.x * S) + (f2.x * S + f3.x * S);
        s1 += (f0.y * S + f1.y * S) + (f2.y * S + f3.y * S);
      }
    }
    mean = __fdiv_rn(fmaf(0.5f, s0, 0.5f * s1), (float)(C / 2));
    q0 = 0.f; q1 = 0.f;
#pragma unroll 1
    for (int k = 0; k < KCH; ++k) {
      const unsigned char* slab = aBuf + (uint32_t)k * 16384u + (uint32_t)r * 128u;
#pragma unroll 1
      for (int c8 = 0; c8 < 8; ++c8) {
        const uint4 w = *reinterpret_cast<const uint4*>(slab + ((c8 ^ rSw) << 4));
        const float2 f0 = bf2f(w.x), f1 = bf2f(w.y), f2 = bf2f(w.z), f3 = bf2f(w.w);
        const float d0 = fmaf(f0.x, S, -mean), d1 = fmaf(f0.y, S, -mean);
        const float d2 = fmaf(f1.x, S, -mean), d3 = fmaf(f1.y, S, -mean);
        const float d4 = fmaf(f2.x, S, -mean), d5 = fmaf(f2.y, S, -mean);
        const float d6 = fmaf(f3.x, S, -mean), d7 = fmaf(f3.y, S, -mean);
        q0 = fmaf(d0, d0, fmaf(d2, d2, fmaf(d4, d4, fmaf(d6, d6, q0))));
        q1 = fmaf(d1, d1, fmaf(d3, d3, fmaf(d5, d5, fmaf(d7, d7, q1))));
      }
    }
    const float eps = (q0 > 0.f || q1 > 0.f) ? 0.f : 1e-5f;
    inv = rsqrtf(fmaf(q0, invC, fmaf(q1, invC, eps)));
    dScale = S;
  }

  for (int k = 0; k < KCH; ++k) {
    unsigned char* slab = aBuf + (uint32_t)k * 16384u + (uint32_t)r * 128u;
#pragma unroll 2
    for (int c8 = 0; c8 < 8; ++c8) {
      uint4* ptr = reinterpret_cast<uint4*>(slab + ((c8 ^ rSw) << 4));
      const uint4 w = *ptr;
      const int ch0 = k * 64 + c8 * 8;
      const float4 sc0 = *reinterpret_cast<const float4*>(lnS + ch0);
      const float4 sc1 = *reinterpret_cast<const float4*>(lnS + ch0 + 4);
      const float4 of0 = *reinterpret_cast<const float4*>(lnS + 512 + ch0);
      const float4 of1 = *reinterpret_cast<const float4*>(lnS + 512 + ch0 + 4);
      const float2 f0 = bf2f(w.x), f1 = bf2f(w.y), f2 = bf2f(w.z), f3 = bf2f(w.w);
      const uint32_t o0 = f16x2(fmaf(f0.x, dScale, -mean) * inv * sc0.x + of0.x,
                                fmaf(f0.y, dScale, -mean) * inv * sc0.y + of0.y);
      const uint32_t o1 = f16x2(fmaf(f1.x, dScale, -mean) * inv * sc0.z + of0.z,
                                fmaf(f1.y, dScale, -mean) * inv * sc0.w + of0.w);
      const uint32_t o2 = f16x2(fmaf(f2.x, dScale, -mean) * inv * sc1.x + of1.x,
                                fmaf(f2.y, dScale, -mean) * inv * sc1.y + of1.y);
      const uint32_t o3 = f16x2(fmaf(f3.x, dScale, -mean) * inv * sc1.z + of1.z,
                                fmaf(f3.y, dScale, -mean) * inv * sc1.w + of1.w);
      *ptr = make_uint4(o0, o1, o2, o3);
    }
  }
}
#endif

// =================================================================================================
// 1. Wide triangleOut:
//    - C=256: V1 resident-Wout (NA=2) kept to preserve HBM-bound L=400 performance (0 regression)
//    - C=320: V2 resident-Wout with SMEM obS, single-arrive aFull, relaxed dFree (MB_GPU=3)
//    - C=384, 448, 512: V2 streamed 2-CTA TMA W (N_STG=5/4/3, 0 wBoth/aBoth/rank-1 warp-9, MB_GPU=3)
// =================================================================================================
constexpr int TOUT_NTHR = 352;

struct TriOutParams {
  CUtensorMap mapProd;
  CUtensorMap mapW0;
  CUtensorMap mapW1;
  CUtensorMap mapP;
  CUtensorMap mapT2;
  const float* cnScale;
  const float* cnOffset;
  const float* ob;
  int L, K;
};

struct TriOutRes256Lay {
  static constexpr int NA = 2;
  static constexpr uint32_t A_ONE = 256u * 256u;
  static constexpr uint32_t W0_B  = 256u * 256u;
  static constexpr uint32_t A     = 0u;
  static constexpr uint32_t W0    = A + (uint32_t)NA * A_ONE;
  static constexpr uint32_t PR    = W0 + W0_B;
  static constexpr uint32_t T2    = PR + 16384u;
  static constexpr uint32_t LN    = T2 + 16384u;
  static constexpr uint32_t BAR   = LN + 2048u;
  static constexpr uint32_t BYTES = BAR + 512u;
  static_assert((A & 1023u) == 0u && (W0 & 1023u) == 0u, "1024B align");
  static_assert((PR & 511u) == 0u && (T2 & 511u) == 0u, "512B SW64 align");
  static_assert(BYTES <= 232448u, "TriOutRes256Lay exceeds 227 KB");
};

template <int RUN_R>
__global__ void __launch_bounds__(TOUT_NTHR, 1)
triOutWideRes256K(const __grid_constant__ TriOutParams p) {
#if LF_TC5WIDE_DEV
  static_assert(RUN_R == 64 || RUN_R == 128, "RUN_R");
  constexpr int C = 256;
  using L = TriOutRes256Lay;
  constexpr int NA = L::NA;
  constexpr int RUNS_PER_CTA = 128 / RUN_R;
  constexpr int LN_STRIDE = 256;

  extern __shared__ __align__(1024) unsigned char sm[];
  uint64_t* bar = reinterpret_cast<uint64_t*>(sm + L::BAR);
  uint64_t* aRaw   = bar;
  uint64_t* aFull  = aRaw + 2;
  uint64_t* aBoth  = aFull + 2;
  uint64_t* aFree  = aBoth + 2;
  uint64_t* dFull  = aFree + 2;
  uint64_t* dFree  = dFull + 2;
  uint64_t* epFull = dFree + 2;
  uint64_t* epFree = epFull + 2;
  uint64_t* wInit  = epFree + 2;
  uint32_t& tmBase = *reinterpret_cast<uint32_t*>(wInit + 1);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rank = blockIdx.x & 1, cid = blockIdx.x >> 1, ncl = gridDim.x >> 1;
  const int kch = p.K >> 6;
  const int nbt = (p.L + RUN_R - 1) / RUN_R;
  const size_t totalRuns = (size_t)p.L * (size_t)nbt;
  const size_t ctaTiles = (totalRuns + RUNS_PER_CTA - 1) / RUNS_PER_CTA;
  const size_t pairsTot = (ctaTiles + 1) / 2;
  const int mine = pairsTot > (size_t)cid ? (int)((pairsTot - (size_t)cid + (size_t)ncl - 1) / (size_t)ncl) : 0;

  if (warp == 9) {
    asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(su(&tmBase)));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;");
  }
  if (tid == 0) {
    for (int i = 0; i < 2; ++i) {
      barInit(aRaw + i, 1); barInit(aFull + i, 4); barInit(aBoth + i, 2); barInit(aFree + i, 1);
      barInit(dFull + i, 1); barInit(dFree + i, 8);
      barInit(epFull + i, 1); barInit(epFree + i, 1);
    }
    barInit(wInit, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  float* lnS = reinterpret_cast<float*>(sm + L::LN);
  for (int i = tid; i < C; i += TOUT_NTHR) {
    lnS[i]             = (i < p.K) ? p.cnScale[i] : 0.f;
    lnS[LN_STRIDE + i] = (i < p.K) ? p.cnOffset[i] : 0.f;
  }
  __syncthreads();
  if (tid == 0) {
    const uint32_t wBytes = (uint32_t)kch * 16384u;
    barExpect(wInit, wBytes);
    for (int k = 0; k < kch; ++k) {
      tma3(sm + L::W0 + (uint32_t)k * 16384u, &p.mapW0, 64 * k, 128 * rank, 0, wInit);
    }
    barWait(wInit, 0);
  }
  fenceProxy(); fenceBefore(); __syncthreads(); clusterSync(); fenceAfter();

  const uint32_t tm = tmBase, base = su(sm);

  auto decodeRuns = [&](int t, int& i0, int& j0, bool& vt0, int& i1, int& j1, bool& vt1) {
    const size_t ct = ((size_t)cid + (size_t)t * (size_t)ncl) * 2 + (size_t)rank;
    const size_t r0 = ct * (size_t)RUNS_PER_CTA;
    vt0 = (r0 < totalRuns);
    const size_t c0 = vt0 ? r0 : (totalRuns - 1);
    i0 = (int)(c0 / (size_t)nbt); j0 = (int)(c0 % (size_t)nbt) * RUN_R;
    if constexpr (RUNS_PER_CTA == 2) {
      const size_t r1 = r0 + 1;
      vt1 = (r1 < totalRuns);
      const size_t c1 = vt1 ? r1 : (totalRuns - 1);
      i1 = (int)(c1 / (size_t)nbt); j1 = (int)(c1 % (size_t)nbt) * RUN_R;
    } else { i1 = i0; j1 = j0; vt1 = false; }
  };

  if (warp == 8) {
    if (lane == 0) {
      for (int t = 0; t < mine; ++t) {
        int i0, j0, i1, j1; bool vt0, vt1;
        decodeRuns(t, i0, j0, vt0, i1, j1, vt1);
        const int ab = t & 1;
        if (t >= NA) barWait(aFree + ab, ((t - NA) / NA) & 1);
        barExpect(aRaw + ab, (uint32_t)kch * 16384u);
        unsigned char* sA = sm + L::A + (uint32_t)ab * L::A_ONE;
        for (int k = 0; k < kch; ++k) {
          unsigned char* sp = sA + (uint32_t)k * 16384u;
          if constexpr (RUN_R == 128) {
            tma3(sp, &p.mapProd, j0, vt0 ? i0 : p.L, 64 * k, aRaw + ab);
          } else {
            tma3(sp,         &p.mapProd, j0, vt0 ? i0 : p.L, 64 * k, aRaw + ab);
            tma3(sp + 8192u, &p.mapProd, j1, vt1 ? i1 : p.L, 64 * k, aRaw + ab);
          }
        }
      }
    }
  } else if (warp == 9) {
    if (lane == 0 && rank == 1) {
      for (int t = 0; t < mine; ++t) {
        const int ab = t & 1;
        barWait(aFull + ab, (t / NA) & 1);
        arriveEvenRel(aBoth + ab);
      }
    }
    if (lane == 0 && rank == 0) {
      constexpr uint32_t ID0 = idesc(256, 256);
      for (int t = 0; t < mine; ++t) {
        const int ab = t & 1;
        barWait(aFull + ab, (t / NA) & 1);
        arriveEvenRel(aBoth + ab);
        barWait(aBoth + ab, (t / NA) & 1);
        const uint32_t aBase = base + L::A + (uint32_t)ab * L::A_ONE;
        const int db = t & 1;
        if (t >= 2) barWait(dFree + db, ((t - 2) >> 1) & 1);
        fenceAfter();
        const uint32_t dCol = tm + 256u * (uint32_t)db;
        const uint32_t wBase = base + L::W0;
        for (int k = 0; k < kch; ++k) {
          const uint32_t xa = aBase + (uint32_t)k * 16384u;
          const uint32_t wa = wBase + (uint32_t)k * 16384u;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            mma2F16(dCol, sdesc(xa + 32u * j, 16, 1024, SW128), sdesc(wa + 32u * j, 16, 1024, SW128), ID0, k + j > 0);
          }
        }
        commit2(dFull + db);
        commit2(aFree + ab);
      }
    }
  } else if (warp >= 4 && warp <= 7) {
    const int r = (warp - 4) * 32 + lane;
    for (int t = 0; t < mine; ++t) {
      const int ab = t & 1;
      barWait(aRaw + ab, (t / NA) & 1);
      centerNormInPlace<C, RUN_R, LN_STRIDE>(sm + L::A + (uint32_t)ab * L::A_ONE, lnS, kch, p.K, r);
      fenceProxy(); __syncwarp();
      if (lane == 0) barArrive(aFull + ab);
    }
  } else if (warp == 10) {
    if (lane == 0) {
      int epIdx = 0;
      for (int t = 0; t < mine; ++t) {
        int i0, j0, i1, j1; bool vt0, vt1;
        decodeRuns(t, i0, j0, vt0, i1, j1, vt1);
        for (int c32 = 0; c32 < C / 32; ++c32, ++epIdx) {
          const int es = epIdx & 1;
          if (epIdx >= 2) barWait(epFree + es, ((epIdx - 2) >> 1) & 1);
          barExpect(epFull + es, 16384u);
          unsigned char* sP = sm + L::PR + (uint32_t)es * 8192u;
          unsigned char* sT = sm + L::T2 + (uint32_t)es * 8192u;
          const int col0 = c32 * 32;
          const int p0 = vt0 ? i0 : p.L;
          const int p1 = vt1 ? i1 : p.L;
          if constexpr (RUN_R == 128) {
            tma3(sP, &p.mapP,  col0, j0, p0, epFull + es);
            tma3(sT, &p.mapT2, col0, j0, p0, epFull + es);
          } else {
            tma3(sP,         &p.mapP,  col0, j0, p0, epFull + es);
            tma3(sP + 4096u, &p.mapP,  col0, j1, p1, epFull + es);
            tma3(sT,         &p.mapT2, col0, j0, p0, epFull + es);
            tma3(sT + 4096u, &p.mapT2, col0, j1, p1, epFull + es);
          }
        }
      }
    }
  } else if (warp < 4) {
    const int rl = tid;
    const uint32_t lane0 = (uint32_t)(warp * 32) << 16;
    const int swRow = (rl >> 1) & 3;
    const bool T0 = (tid == 0);
    const bool hasOb = (p.ob != nullptr);
    int epIdx = 0;
    for (int t = 0; t < mine; ++t) {
      int i0, j0, i1, j1; bool vt0, vt1;
      decodeRuns(t, i0, j0, vt0, i1, j1, vt1);
      const bool anyStore = vt0 || vt1;
      const int db = t & 1;
      barWait(dFull + db, (t >> 1) & 1);
      fenceAfter();
      for (int c = 0; c < 8; ++c, ++epIdx) {
        uint32_t x[32];
        ld32(tm + 256u * (uint32_t)db + (uint32_t)(32 * c) + lane0, x);
        ldWait();
        if (c == 7) {
          fenceBefore(); __syncwarp();
          if (lane == 0) { if (rank == 0) barArriveRelaxed(dFree + db); else arriveEvenRelaxed(dFree + db); }
        }
        const int es = epIdx & 1;
        const int col0 = 32 * c;
        barWait(epFull + es, (epIdx >> 1) & 1);
        unsigned char* sP = sm + L::PR + (uint32_t)es * 8192u;
        unsigned char* sT = sm + L::T2 + (uint32_t)es * 8192u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t off = (uint32_t)rl * 64u + ((uint32_t)(j ^ swRow) << 4);
          uint4* pp = reinterpret_cast<uint4*>(sP + off);
          const uint4 pw = *pp;
          const uint4 gw = *reinterpret_cast<const uint4*>(sT + off);
          uint32_t o[4];
          const uint32_t ps[4] = {pw.x, pw.y, pw.z, pw.w};
          const uint32_t gs[4] = {gw.x, gw.y, gw.z, gw.w};
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int ii = 8 * j + 2 * e;
            const int ch = col0 + ii;
            const float2 pf = bf2f(ps[e]);
            const float2 gf = __half22float2(*reinterpret_cast<const half2*>(&gs[e]));
            const float b0 = hasOb ? __ldg(p.ob + ch) : 0.f;
            const float b1 = hasOb ? __ldg(p.ob + ch + 1) : 0.f;
            o[e] = f2bf2(pf.x + (__uint_as_float(x[ii]) + b0) * sigmFast(gf.x),
                         pf.y + (__uint_as_float(x[ii + 1]) + b1) * sigmFast(gf.y));
          }
          *pp = make_uint4(o[0], o[1], o[2], o[3]);
        }
        fenceProxy(); epiSync();
        if (T0) {
          if constexpr (RUN_R == 128) {
            if (vt0) { tmaStore3(&p.mapP, sP, col0, j0, i0); bulkCommit(); }
          } else {
            if (vt0) tmaStore3(&p.mapP, sP,         col0, j0, i0);
            if (vt1) tmaStore3(&p.mapP, sP + 4096u, col0, j1, i1);
            if (anyStore) bulkCommit();
          }
          if (epIdx >= 1) {
            if (anyStore) bulkWaitRead<1>();
            else bulkWaitRead<0>();
            barArrive(epFree + (es ^ 1));
          }
        }
      }
    }
    if (T0) bulkWait<0>();
  }

  fenceBefore(); __syncthreads(); clusterSync();
  if (warp == 9) {
    fenceAfter();
    asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, 512;" :: "r"(tm));
  }
#else
  (void)p;
#endif
}

struct TriOutRes320V2Lay {
  static constexpr uint32_t A_ONE = 320u * 256u;
  static constexpr uint32_t W0_B  = 320u * 256u;
  static constexpr uint32_t W1_B  = 20480u;
  static constexpr uint32_t A     = 0u;
  static constexpr uint32_t W0    = A + A_ONE;
  static constexpr uint32_t W1    = W0 + W0_B;
  static constexpr uint32_t PR    = W1 + W1_B;
  static constexpr uint32_t T2    = PR + 16384u;
  static constexpr uint32_t LN    = T2 + 16384u;
  static constexpr uint32_t OB    = LN + 4096u;
  static constexpr uint32_t BAR   = OB + 320u * 4u;
  static constexpr uint32_t BYTES = BAR + 256u;
  static_assert((A & 1023u) == 0u && (W0 & 1023u) == 0u, "1024B align");
  static_assert((PR & 511u) == 0u && (T2 & 511u) == 0u, "512B SW64 align");
  static_assert((BAR & 7u) == 0u, "mbarrier align");
  static_assert(BYTES <= 232448u, "TriOutRes320V2Lay exceeds 227 KB");
};

template <int RUN_R>
__global__ void __launch_bounds__(TOUT_NTHR, 1)
triOutWideRes320V2K(const __grid_constant__ TriOutParams p) {
#if LF_TC5WIDE_DEV
  static_assert(RUN_R == 64 || RUN_R == 128, "RUN_R");
  constexpr int C = 320;
  using L = TriOutRes320V2Lay;
  constexpr int N_TILES = 2;
  constexpr int N1 = C - 256;
  constexpr int NHALF1 = N1 / 2;
  constexpr int RUNS_PER_CTA = 128 / RUN_R;
  constexpr int LN_STRIDE = 512;

  extern __shared__ __align__(1024) unsigned char sm[];
  uint64_t* bar = reinterpret_cast<uint64_t*>(sm + L::BAR);
  uint64_t* aRaw   = bar;
  uint64_t* aFull  = aRaw + 1;
  uint64_t* aFree  = aFull + 1;
  uint64_t* dFull  = aFree + 1;
  uint64_t* dFree  = dFull + 2;
  uint64_t* epFull = dFree + 2;
  uint64_t* epFree = epFull + 2;
  uint64_t* wInit  = epFree + 2;
  uint32_t& tmBase = *reinterpret_cast<uint32_t*>(wInit + 1);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rank = blockIdx.x & 1, cid = blockIdx.x >> 1, ncl = gridDim.x >> 1;
  const int kch = p.K >> 6;
  const int nbt = (p.L + RUN_R - 1) / RUN_R;
  const size_t totalRuns = (size_t)p.L * (size_t)nbt;
  const size_t ctaTiles = (totalRuns + RUNS_PER_CTA - 1) / RUNS_PER_CTA;
  const size_t pairsTot = (ctaTiles + 1) / 2;
  const int mine = pairsTot > (size_t)cid ? (int)((pairsTot - (size_t)cid + (size_t)ncl - 1) / (size_t)ncl) : 0;

  if (warp == 9) {
    asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(su(&tmBase)));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;");
  }
  if (tid == 0) {
    barInit(aRaw, 1); barInit(aFull, 2); barInit(aFree, 1);
    for (int i = 0; i < 2; ++i) {
      barInit(dFull + i, 1); barInit(dFree + i, 8);
      barInit(epFull + i, 1); barInit(epFree + i, 1);
    }
    barInit(wInit, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  float* lnS = reinterpret_cast<float*>(sm + L::LN);
  float* obS = reinterpret_cast<float*>(sm + L::OB);
  for (int i = tid; i < C; i += TOUT_NTHR) {
    lnS[i]             = (i < p.K) ? p.cnScale[i] : 0.f;
    lnS[LN_STRIDE + i] = (i < p.K) ? p.cnOffset[i] : 0.f;
    obS[i]             = p.ob ? p.ob[i] : 0.f;
  }
  __syncthreads();
  if (tid == 0) {
    const uint32_t wBytes = (uint32_t)kch * (16384u + 4096u);
    barExpect(wInit, wBytes);
    for (int k = 0; k < kch; ++k) {
      tma3(sm + L::W0 + (uint32_t)k * 16384u, &p.mapW0, 64 * k, 128 * rank, 0, wInit);
      tma3(sm + L::W1 + (uint32_t)k * 4096u,  &p.mapW1, 64 * k, 256 + NHALF1 * rank, 0, wInit);
    }
    barWait(wInit, 0);
  }
  fenceProxy(); fenceBefore(); __syncthreads(); clusterSync(); fenceAfter();

  const uint32_t tm = tmBase, base = su(sm);

  auto decodeRuns = [&](int t, int& i0, int& j0, bool& vt0, int& i1, int& j1, bool& vt1) {
    const size_t ct = ((size_t)cid + (size_t)t * (size_t)ncl) * 2 + (size_t)rank;
    const size_t r0 = ct * (size_t)RUNS_PER_CTA;
    vt0 = (r0 < totalRuns);
    const size_t c0 = vt0 ? r0 : (totalRuns - 1);
    i0 = (int)(c0 / (size_t)nbt); j0 = (int)(c0 % (size_t)nbt) * RUN_R;
    if constexpr (RUNS_PER_CTA == 2) {
      const size_t r1 = r0 + 1;
      vt1 = (r1 < totalRuns);
      const size_t c1 = vt1 ? r1 : (totalRuns - 1);
      i1 = (int)(c1 / (size_t)nbt); j1 = (int)(c1 % (size_t)nbt) * RUN_R;
    } else { i1 = i0; j1 = j0; vt1 = false; }
  };

  if (warp == 8) {
    if (lane == 0) {
      for (int t = 0; t < mine; ++t) {
        int i0, j0, i1, j1; bool vt0, vt1;
        decodeRuns(t, i0, j0, vt0, i1, j1, vt1);
        if (t > 0) barWait(aFree, (t - 1) & 1);
        barExpect(aRaw, (uint32_t)kch * 16384u);
        for (int k = 0; k < kch; ++k) {
          unsigned char* sp = sm + L::A + (uint32_t)k * 16384u;
          if constexpr (RUN_R == 128) {
            tma3(sp, &p.mapProd, j0, vt0 ? i0 : p.L, 64 * k, aRaw);
          } else {
            tma3(sp,         &p.mapProd, j0, vt0 ? i0 : p.L, 64 * k, aRaw);
            tma3(sp + 8192u, &p.mapProd, j1, vt1 ? i1 : p.L, 64 * k, aRaw);
          }
        }
      }
    }
  } else if (warp == 9) {
    if (lane == 0 && rank == 0) {
      constexpr uint32_t ID0 = idesc(256, 256);
      constexpr uint32_t ID1 = idesc(256, N1);
      int dseq = 0;
      for (int t = 0; t < mine; ++t) {
        barWait(aFull, t & 1);
        fenceAfter();
        for (int nt = 0; nt < N_TILES; ++nt, ++dseq) {
          const int db = dseq & 1;
          if (dseq >= 2) { barWait(dFree + db, ((dseq - 2) >> 1) & 1); fenceAfter(); }
          const uint32_t id = (nt == 0) ? ID0 : ID1;
          const uint32_t dCol = tm + 256u * (uint32_t)db;
          const uint32_t wBase = base + ((nt == 0) ? L::W0 : L::W1);
          const uint32_t wStride = (nt == 0) ? 16384u : 4096u;
          for (int k = 0; k < kch; ++k) {
            const uint32_t xa = base + L::A + (uint32_t)k * 16384u;
            const uint32_t wa = wBase + (uint32_t)k * wStride;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              mma2F16(dCol, sdesc(xa + 32u * j, 16, 1024, SW128), sdesc(wa + 32u * j, 16, 1024, SW128), id, k + j > 0);
            }
          }
          commit2(dFull + db);
        }
        commit2(aFree);
      }
    }
  } else if (warp >= 4 && warp <= 7) {
    const int r = (warp - 4) * 32 + lane;
    for (int t = 0; t < mine; ++t) {
      barWait(aRaw, t & 1);
      centerNormInPlace<C, RUN_R, LN_STRIDE>(sm + L::A, lnS, kch, p.K, r);
      fenceProxy(); lnSync();
      if (warp == 4 && lane == 0) {
        if (rank == 0) barArrive(aFull); else arriveEvenRel(aFull);
      }
    }
  } else if (warp == 10) {
    if (lane == 0) {
      int epIdx = 0;
      for (int t = 0; t < mine; ++t) {
        int i0, j0, i1, j1; bool vt0, vt1;
        decodeRuns(t, i0, j0, vt0, i1, j1, vt1);
        for (int c32 = 0; c32 < C / 32; ++c32, ++epIdx) {
          const int es = epIdx & 1;
          if (epIdx >= 2) barWait(epFree + es, ((epIdx - 2) >> 1) & 1);
          barExpect(epFull + es, 16384u);
          unsigned char* sP = sm + L::PR + (uint32_t)es * 8192u;
          unsigned char* sT = sm + L::T2 + (uint32_t)es * 8192u;
          const int col0 = c32 * 32;
          const int p0 = vt0 ? i0 : p.L;
          const int p1 = vt1 ? i1 : p.L;
          if constexpr (RUN_R == 128) {
            tma3(sP, &p.mapP,  col0, j0, p0, epFull + es);
            tma3(sT, &p.mapT2, col0, j0, p0, epFull + es);
          } else {
            tma3(sP,         &p.mapP,  col0, j0, p0, epFull + es);
            tma3(sP + 4096u, &p.mapP,  col0, j1, p1, epFull + es);
            tma3(sT,         &p.mapT2, col0, j0, p0, epFull + es);
            tma3(sT + 4096u, &p.mapT2, col0, j1, p1, epFull + es);
          }
        }
      }
    }
  } else if (warp < 4) {
    const int rl = tid;
    const uint32_t lane0 = (uint32_t)(warp * 32) << 16;
    const int swRow = (rl >> 1) & 3;
    const bool T0 = (tid == 0);
    int dseq = 0, epIdx = 0;
    for (int t = 0; t < mine; ++t) {
      int i0, j0, i1, j1; bool vt0, vt1;
      decodeRuns(t, i0, j0, vt0, i1, j1, vt1);
      const bool anyStore = vt0 || vt1;
      for (int nt = 0; nt < N_TILES; ++nt, ++dseq) {
        const int db = dseq & 1;
        const int colBase = (nt == 0) ? 0 : 256;
        const int nChunks = (nt == 0) ? 8 : (N1 / 32);
        barWait(dFull + db, (dseq >> 1) & 1);
        fenceAfter();
        for (int c = 0; c < nChunks; ++c, ++epIdx) {
          uint32_t x[32];
          ld32(tm + 256u * (uint32_t)db + (uint32_t)(32 * c) + lane0, x);
          ldWait();
          if (c + 1 == nChunks) {
            fenceBefore(); __syncwarp();
            if (lane == 0) { if (rank == 0) barArriveRelaxed(dFree + db); else arriveEvenRelaxed(dFree + db); }
          }
          const int es = epIdx & 1;
          const int col0 = colBase + 32 * c;
          barWait(epFull + es, (epIdx >> 1) & 1);
          unsigned char* sP = sm + L::PR + (uint32_t)es * 8192u;
          unsigned char* sT = sm + L::T2 + (uint32_t)es * 8192u;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const uint32_t off = (uint32_t)rl * 64u + ((uint32_t)(j ^ swRow) << 4);
            uint4* pp = reinterpret_cast<uint4*>(sP + off);
            const uint4 pw = *pp;
            const uint4 gw = *reinterpret_cast<const uint4*>(sT + off);
            uint32_t o[4];
            const uint32_t ps[4] = {pw.x, pw.y, pw.z, pw.w};
            const uint32_t gs[4] = {gw.x, gw.y, gw.z, gw.w};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const int ii = 8 * j + 2 * e;
              const int ch = col0 + ii;
              const float2 pf = bf2f(ps[e]);
              const float2 gf = __half22float2(*reinterpret_cast<const half2*>(&gs[e]));
              o[e] = f2bf2(pf.x + (__uint_as_float(x[ii]) + obS[ch]) * sigmFast(gf.x),
                           pf.y + (__uint_as_float(x[ii + 1]) + obS[ch + 1]) * sigmFast(gf.y));
            }
            *pp = make_uint4(o[0], o[1], o[2], o[3]);
          }
          fenceProxy(); epiSync();
          if (T0) {
            if constexpr (RUN_R == 128) {
              if (vt0) { tmaStore3(&p.mapP, sP, col0, j0, i0); bulkCommit(); }
            } else {
              if (vt0) tmaStore3(&p.mapP, sP,         col0, j0, i0);
              if (vt1) tmaStore3(&p.mapP, sP + 4096u, col0, j1, i1);
              if (anyStore) bulkCommit();
            }
            if (epIdx >= 1) {
              if (anyStore) bulkWaitRead<1>();
              else bulkWaitRead<0>();
              barArrive(epFree + (es ^ 1));
            }
          }
        }
      }
    }
    if (T0) bulkWait<0>();
  }

  fenceBefore(); __syncthreads(); clusterSync();
  if (warp == 9) {
    fenceAfter();
    asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, 512;" :: "r"(tm));
  }
#else
  (void)p;
#endif
}

template <int C>
struct TriOutStrV2Lay {
  static constexpr int N_STG = (C == 384) ? 5 : ((C == 448) ? 4 : 3);
  static constexpr uint32_t A_BYTES = (uint32_t)C * 256u;
  static constexpr uint32_t A   = 0u;
  static constexpr uint32_t W   = A + A_BYTES;
  static constexpr uint32_t PR  = W + (uint32_t)N_STG * 16384u;
  static constexpr uint32_t T2  = PR + 16384u;
  static constexpr uint32_t LN  = T2 + 16384u;
  static constexpr uint32_t OB  = LN + 4096u;
  static constexpr uint32_t BAR = OB + (uint32_t)C * 4u;
  static constexpr uint32_t BYTES = BAR + 256u;
  static_assert((A & 1023u) == 0u && (W & 1023u) == 0u, "1024B align");
  static_assert((PR & 511u) == 0u && (T2 & 511u) == 0u, "512B SW64 align");
  static_assert((BAR & 7u) == 0u, "mbarrier align");
  static_assert((3 + 2 * N_STG + 8) * 8 + 4 <= 256, "BAR region");
  static_assert(BYTES <= 232448u, "TriOutStrV2Lay exceeds 227 KB");
};

template <int C, int RUN_R>
__global__ void __launch_bounds__(TOUT_NTHR, 1)
triOutWideStrV2K(const __grid_constant__ TriOutParams p) {
#if LF_TC5WIDE_DEV
  static_assert(C == 384 || C == 448 || C == 512, "StrV2K supports 384, 448, 512");
  static_assert(RUN_R == 64 || RUN_R == 128, "RUN_R");
  using L = TriOutStrV2Lay<C>;
  constexpr int N_STG = L::N_STG;
  constexpr int N_TILES = 2;
  constexpr int N1 = C - 256;
  constexpr int NHALF1 = N1 / 2;
  constexpr int RUNS_PER_CTA = 128 / RUN_R;

  extern __shared__ __align__(1024) unsigned char sm[];
  uint64_t* bar = reinterpret_cast<uint64_t*>(sm + L::BAR);
  uint64_t* aRaw   = bar;
  uint64_t* aFull  = aRaw + 1;
  uint64_t* aFree  = aFull + 1;
  uint64_t* wFull  = aFree + 1;
  uint64_t* wFree  = wFull + N_STG;
  uint64_t* dFull  = wFree + N_STG;
  uint64_t* dFree  = dFull + 2;
  uint64_t* epFull = dFree + 2;
  uint64_t* epFree = epFull + 2;
  uint32_t& tmBase = *reinterpret_cast<uint32_t*>(epFree + 2);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rank = blockIdx.x & 1, cid = blockIdx.x >> 1, ncl = gridDim.x >> 1;
  const int kch = p.K >> 6;
  const int nbt = (p.L + RUN_R - 1) / RUN_R;
  const size_t totalRuns = (size_t)p.L * (size_t)nbt;
  const size_t ctaTiles = (totalRuns + RUNS_PER_CTA - 1) / RUNS_PER_CTA;
  const size_t pairsTot = (ctaTiles + 1) / 2;
  const int mine = pairsTot > (size_t)cid ? (int)((pairsTot - (size_t)cid + (size_t)ncl - 1) / (size_t)ncl) : 0;

  if (warp == 9) {
    asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(su(&tmBase)));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;");
  }
  if (tid == 0) {
    barInit(aRaw, 1); barInit(aFull, 2); barInit(aFree, 1);
    for (int i = 0; i < N_STG; ++i) { barInit(wFull + i, 1); barInit(wFree + i, 1); }
    for (int i = 0; i < 2; ++i) { barInit(dFull + i, 1); barInit(dFree + i, 8); barInit(epFull + i, 1); barInit(epFree + i, 1); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  float* lnS = reinterpret_cast<float*>(sm + L::LN);
  float* obS = reinterpret_cast<float*>(sm + L::OB);
  for (int i = tid; i < C; i += TOUT_NTHR) {
    lnS[i]       = (i < p.K) ? p.cnScale[i] : 0.f;
    lnS[512 + i] = (i < p.K) ? p.cnOffset[i] : 0.f;
    obS[i]       = p.ob ? p.ob[i] : 0.f;
  }
  fenceProxy(); fenceBefore(); __syncthreads(); clusterSync(); fenceAfter();

  const uint32_t tm = tmBase, base = su(sm);

  auto decodeRuns = [&](int t, int& i0, int& j0, bool& vt0, int& i1, int& j1, bool& vt1) {
    const size_t ct = ((size_t)cid + (size_t)t * (size_t)ncl) * 2 + (size_t)rank;
    const size_t r0 = ct * (size_t)RUNS_PER_CTA;
    vt0 = (r0 < totalRuns);
    const size_t c0 = vt0 ? r0 : (totalRuns - 1);
    i0 = (int)(c0 / (size_t)nbt); j0 = (int)(c0 % (size_t)nbt) * RUN_R;
    if constexpr (RUNS_PER_CTA == 2) {
      const size_t r1 = r0 + 1;
      vt1 = (r1 < totalRuns);
      const size_t c1 = vt1 ? r1 : (totalRuns - 1);
      i1 = (int)(c1 / (size_t)nbt); j1 = (int)(c1 % (size_t)nbt) * RUN_R;
    } else { i1 = i0; j1 = j0; vt1 = false; }
  };

  if (warp == 8) {
    if (lane == 0) {
      int wseq = 0;
      for (int t = 0; t < mine; ++t) {
        int i0, j0, i1, j1; bool vt0, vt1;
        decodeRuns(t, i0, j0, vt0, i1, j1, vt1);
        if (t > 0) barWait(aFree, (t - 1) & 1);
        barExpect(aRaw, (uint32_t)kch * 16384u);
        for (int k = 0; k < kch; ++k) {
          unsigned char* sp = sm + L::A + (uint32_t)k * 16384u;
          if constexpr (RUN_R == 128) {
            tma3(sp, &p.mapProd, j0, vt0 ? i0 : p.L, 64 * k, aRaw);
          } else {
            tma3(sp,         &p.mapProd, j0, vt0 ? i0 : p.L, 64 * k, aRaw);
            tma3(sp + 8192u, &p.mapProd, j1, vt1 ? i1 : p.L, 64 * k, aRaw);
          }
        }
        for (int nt = 0; nt < N_TILES; ++nt) {
          const CUtensorMap* mw = (nt == 0) ? &p.mapW0 : &p.mapW1;
          const int nHalf = (nt == 0) ? 128 : NHALF1;
          const int colBase = (nt == 0) ? 0 : 256;
          const uint32_t wBytes = (uint32_t)(64 * nHalf * 2);
          for (int k = 0; k < kch; ++k, ++wseq) {
            const int ws = wseq % N_STG;
            if (wseq >= N_STG) barWait(wFree + ws, (wseq / N_STG - 1) & 1);
            if (rank == 0) barExpect(wFull + ws, 2u * wBytes);
            tma3_2cta(sm + L::W + (uint32_t)ws * 16384u, mw, 64 * k, colBase + nHalf * rank, 0, wFull + ws);
          }
        }
      }
    }
  } else if (warp == 9) {
    if (lane == 0 && rank == 0) {
      constexpr uint32_t ID0 = idesc(256, 256), ID1 = idesc(256, N1);
      int wseq = 0, dseq = 0;
      for (int t = 0; t < mine; ++t) {
        barWait(aFull, t & 1);
        fenceAfter();
        for (int nt = 0; nt < N_TILES; ++nt, ++dseq) {
          const int db = dseq & 1;
          if (dseq >= 2) { barWait(dFree + db, ((dseq - 2) >> 1) & 1); fenceAfter(); }
          const uint32_t id = (nt == 0) ? ID0 : ID1;
          const uint32_t dCol = tm + 256u * (uint32_t)db;
          for (int k = 0; k < kch; ++k, ++wseq) {
            const int ws = wseq % N_STG;
            barWait(wFull + ws, (wseq / N_STG) & 1);
            fenceAfter();
            const uint32_t xa = base + L::A + (uint32_t)k * 16384u;
            const uint32_t wa = base + L::W + (uint32_t)ws * 16384u;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              mma2F16(dCol, sdesc(xa + 32u * j, 16, 1024, SW128), sdesc(wa + 32u * j, 16, 1024, SW128), id, k + j > 0);
            }
            commit2(wFree + ws);
          }
          commit2(dFull + db);
        }
        commit2(aFree);
      }
    }
  } else if (warp >= 4 && warp <= 7) {
    const int r = (warp - 4) * 32 + lane;
    for (int t = 0; t < mine; ++t) {
      barWait(aRaw, t & 1);
      centerNormInPlace<C, RUN_R, 512>(sm + L::A, lnS, kch, p.K, r);
      fenceProxy(); lnSync();
      if (warp == 4 && lane == 0) {
        if (rank == 0) barArrive(aFull); else arriveEvenRel(aFull);
      }
    }
  } else if (warp == 10) {
    if (lane == 0) {
      int epIdx = 0;
      for (int t = 0; t < mine; ++t) {
        int i0, j0, i1, j1; bool vt0, vt1;
        decodeRuns(t, i0, j0, vt0, i1, j1, vt1);
        for (int c32 = 0; c32 < C / 32; ++c32, ++epIdx) {
          const int es = epIdx & 1;
          if (epIdx >= 2) barWait(epFree + es, ((epIdx - 2) >> 1) & 1);
          barExpect(epFull + es, 16384u);
          unsigned char* sP = sm + L::PR + (uint32_t)es * 8192u;
          unsigned char* sT = sm + L::T2 + (uint32_t)es * 8192u;
          const int col0 = c32 * 32;
          const int p0 = vt0 ? i0 : p.L;
          const int p1 = vt1 ? i1 : p.L;
          if constexpr (RUN_R == 128) {
            tma3(sP, &p.mapP,  col0, j0, p0, epFull + es);
            tma3(sT, &p.mapT2, col0, j0, p0, epFull + es);
          } else {
            tma3(sP,         &p.mapP,  col0, j0, p0, epFull + es);
            tma3(sP + 4096u, &p.mapP,  col0, j1, p1, epFull + es);
            tma3(sT,         &p.mapT2, col0, j0, p0, epFull + es);
            tma3(sT + 4096u, &p.mapT2, col0, j1, p1, epFull + es);
          }
        }
      }
    }
  } else if (warp < 4) {
    const int rl = tid;
    const uint32_t lane0 = (uint32_t)(warp * 32) << 16;
    const int swRow = (rl >> 1) & 3;
    const bool T0 = (tid == 0);
    int dseq = 0, epIdx = 0;
    for (int t = 0; t < mine; ++t) {
      int i0, j0, i1, j1; bool vt0, vt1;
      decodeRuns(t, i0, j0, vt0, i1, j1, vt1);
      const bool anyStore = vt0 || vt1;
      for (int nt = 0; nt < N_TILES; ++nt, ++dseq) {
        const int db = dseq & 1;
        const int colBase = (nt == 0) ? 0 : 256;
        const int nChunks = (nt == 0) ? 8 : (N1 / 32);
        barWait(dFull + db, (dseq >> 1) & 1);
        fenceAfter();
        for (int c = 0; c < nChunks; ++c, ++epIdx) {
          uint32_t x[32];
          ld32(tm + 256u * (uint32_t)db + (uint32_t)(32 * c) + lane0, x);
          ldWait();
          if (c + 1 == nChunks) {
            fenceBefore(); __syncwarp();
            if (lane == 0) { if (rank == 0) barArriveRelaxed(dFree + db); else arriveEvenRelaxed(dFree + db); }
          }
          const int es = epIdx & 1;
          const int col0 = colBase + 32 * c;
          barWait(epFull + es, (epIdx >> 1) & 1);
          unsigned char* sP = sm + L::PR + (uint32_t)es * 8192u;
          unsigned char* sT = sm + L::T2 + (uint32_t)es * 8192u;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const uint32_t off = (uint32_t)rl * 64u + ((uint32_t)(j ^ swRow) << 4);
            uint4* pp = reinterpret_cast<uint4*>(sP + off);
            const uint4 pw = *pp;
            const uint4 gw = *reinterpret_cast<const uint4*>(sT + off);
            uint32_t o[4];
            const uint32_t ps[4] = {pw.x, pw.y, pw.z, pw.w};
            const uint32_t gs[4] = {gw.x, gw.y, gw.z, gw.w};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const int ii = 8 * j + 2 * e;
              const int ch = col0 + ii;
              const float2 pf = bf2f(ps[e]);
              const float2 gf = __half22float2(*reinterpret_cast<const half2*>(&gs[e]));
              o[e] = f2bf2(pf.x + (__uint_as_float(x[ii]) + obS[ch]) * sigmFast(gf.x),
                           pf.y + (__uint_as_float(x[ii + 1]) + obS[ch + 1]) * sigmFast(gf.y));
            }
            *pp = make_uint4(o[0], o[1], o[2], o[3]);
          }
          fenceProxy(); epiSync();
          if (T0) {
            if constexpr (RUN_R == 128) {
              if (vt0) { tmaStore3(&p.mapP, sP, col0, j0, i0); bulkCommit(); }
            } else {
              if (vt0) tmaStore3(&p.mapP, sP,         col0, j0, i0);
              if (vt1) tmaStore3(&p.mapP, sP + 4096u, col0, j1, i1);
              if (anyStore) bulkCommit();
            }
            if (epIdx >= 1) {
              if (anyStore) bulkWaitRead<1>();
              else bulkWaitRead<0>();
              barArrive(epFree + (es ^ 1));
            }
          }
        }
      }
    }
    if (T0) bulkWait<0>();
  }

  fenceBefore(); __syncthreads(); clusterSync();
  if (warp == 9) {
    fenceAfter();
    asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, 512;" :: "r"(tm));
  }
#else
  (void)p;
#endif
}

// =================================================================================================
// 2. Wide Activation-Stationary triangleIn V2 (native 2-CTA TMA W, SA=2 at C=256, NW=4/7/6/5/4,
//    single-arrive aFull, relaxed dFree, ST.CS streaming a/b stores, MB_GPU=3)
// =================================================================================================
constexpr int TIN_NTHR = 320;

template <int C>
struct TriInV2Lay {
  static constexpr int SA = (C == 256) ? 2 : 1;
  static constexpr int NW = (C == 256) ? 4 : ((C == 320) ? 7 : ((C == 384) ? 6 : ((C == 448) ? 5 : 4)));
  static constexpr uint32_t A_ONE = (uint32_t)C * 256u;
  static constexpr uint32_t A   = 0u;
  static constexpr uint32_t W   = A + (uint32_t)SA * A_ONE;
  static constexpr uint32_t EPI = W + (uint32_t)NW * 16384u;
  static constexpr uint32_t LN  = EPI + 16384u;
  static constexpr uint32_t BAR = LN + 4096u;
  static constexpr uint32_t BYTES = BAR + 1024u;
  static_assert((A & 1023u) == 0u && (W & 1023u) == 0u, "1024B align");
  static_assert((EPI & 511u) == 0u, "512B SW64 align");
  static_assert(BYTES <= 232448u, "TriInV2Lay exceeds 227 KB");
};

struct TriInParams {
  CUtensorMap mapP;
  CUtensorMap mapWp;
  CUtensorMap mapWg;
  CUtensorMap mapWl0;
  CUtensorMap mapWl1;
  CUtensorMap mapT2;
  const float* mask;
  const float* lnScale;
  const float* lnOffset;
  void* aOut;
  void* bOut;
  size_t cs;
  int n, np, K, T;
};

template <int C, bool OUT_F8, int RUN_R>
__global__ void __launch_bounds__(TIN_NTHR, 1)
triInWideTcV2K(const __grid_constant__ TriInParams p) {
#if LF_TC5WIDE_DEV
  static_assert(C == 256 || C == 320 || C == 384 || C == 448 || C == 512, "supported wide C");
  static_assert(RUN_R == 64 || RUN_R == 128, "supported RUN_R");
  using L = TriInV2Lay<C>;
  constexpr int SA = L::SA;
  constexpr int NW = L::NW;
  constexpr int KCH = C / 64;
  constexpr int T2_GROUPS = (C == 256) ? 1 : 2;
  constexpr int N1 = (C > 256) ? (C - 256) : 0;
  constexpr int NHALF1 = N1 / 2;
  constexpr int RUNS_PER_CTA = 128 / RUN_R;

  extern __shared__ __align__(1024) unsigned char sm[];
  uint64_t* bar = reinterpret_cast<uint64_t*>(sm + L::BAR);
  uint64_t* aRaw  = bar;
  uint64_t* aFull = aRaw + SA;
  uint64_t* aFree = aFull + SA;
  uint64_t* wFull = aFree + SA;
  uint64_t* wFree = wFull + NW;
  uint64_t* dFull = wFree + NW;
  uint64_t* dFree = dFull + 2;
  uint32_t& tmBase = *reinterpret_cast<uint32_t*>(dFree + 2);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rank = blockIdx.x & 1, cid = blockIdx.x >> 1, ncl = gridDim.x >> 1;
  const int abGroups = p.K >> 6;
  const int totalGroups = abGroups + T2_GROUPS;
  const int nbt = (p.np + RUN_R - 1) / RUN_R;
  const size_t totalRuns = (size_t)p.np * (size_t)nbt;
  const size_t ctaTiles = (totalRuns + RUNS_PER_CTA - 1) / RUNS_PER_CTA;
  const size_t pairsTot = (ctaTiles + 1) / 2;
  const int mine = pairsTot > (size_t)cid ? (int)((pairsTot - (size_t)cid + (size_t)ncl - 1) / (size_t)ncl) : 0;

  if (warp == 9) {
    asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(su(&tmBase)));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;");
  }
  if (tid == 0) {
    for (int i = 0; i < SA; ++i) { barInit(aRaw + i, 1); barInit(aFull + i, 2); barInit(aFree + i, 1); }
    for (int i = 0; i < NW; ++i) { barInit(wFull + i, 1); barInit(wFree + i, 1); }
    for (int i = 0; i < 2; ++i) { barInit(dFull + i, 1); barInit(dFree + i, 8); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  float* lnS = reinterpret_cast<float*>(sm + L::LN);
  for (int i = tid; i < C; i += TIN_NTHR) {
    lnS[i]       = p.lnScale[i];
    lnS[512 + i] = p.lnOffset[i];
  }
  fenceProxy(); fenceBefore(); __syncthreads(); clusterSync(); fenceAfter();

  const uint32_t tm = tmBase, base = su(sm);

  auto decodeRuns = [&](int t, int& i0, int& j0, bool& vt0, int& i1, int& j1, bool& vt1) {
    const size_t ct = ((size_t)cid + (size_t)t * (size_t)ncl) * 2 + (size_t)rank;
    const size_t r0 = ct * (size_t)RUNS_PER_CTA;
    vt0 = (r0 < totalRuns);
    const size_t c0 = vt0 ? r0 : (totalRuns - 1);
    i0 = (int)(c0 / (size_t)nbt); j0 = (int)(c0 % (size_t)nbt) * RUN_R;
    if constexpr (RUNS_PER_CTA == 2) {
      const size_t r1 = r0 + 1;
      vt1 = (r1 < totalRuns);
      const size_t c1 = vt1 ? r1 : (totalRuns - 1);
      i1 = (int)(c1 / (size_t)nbt); j1 = (int)(c1 % (size_t)nbt) * RUN_R;
    } else { i1 = i0; j1 = j0; vt1 = false; }
  };

  if (warp == 8) {
    if (lane == 0) {
      auto loadA = [&](int t) {
        int i0, j0, i1, j1; bool vt0, vt1;
        decodeRuns(t, i0, j0, vt0, i1, j1, vt1);
        const int ab = (SA == 2) ? (t & 1) : 0;
        if (t >= SA) barWait(aFree + ab, ((t - SA) / SA) & 1);
        barExpect(aRaw + ab, L::A_ONE);
        for (int k = 0; k < KCH; ++k) {
          unsigned char* dst = sm + L::A + (uint32_t)ab * L::A_ONE + (uint32_t)k * 16384u;
          if constexpr (RUN_R == 128) {
            tma3(dst, &p.mapP, 64 * k, j0, vt0 ? i0 : p.n, aRaw + ab);
          } else {
            tma3(dst,         &p.mapP, 64 * k, j0, vt0 ? i0 : p.n, aRaw + ab);
            tma3(dst + 8192u, &p.mapP, 64 * k, j1, vt1 ? i1 : p.n, aRaw + ab);
          }
        }
      };
      if constexpr (SA == 2) { if (mine > 0) loadA(0); }
      int wseq = 0;
      for (int t = 0; t < mine; ++t) {
        if constexpr (SA == 2) { if (t + 1 < mine) loadA(t + 1); } else { loadA(t); }
        for (int g = 0; g < totalGroups; ++g) {
          const bool isAb = (g < abGroups);
          const int t2g = g - abGroups;
          const CUtensorMap* mw = isAb ? (rank ? &p.mapWg : &p.mapWp) : ((t2g == 0) ? &p.mapWl0 : &p.mapWl1);
          const int nHalf = (isAb || t2g == 0) ? 128 : NHALF1;
          const int col0 = isAb ? (128 * g) : ((t2g == 0) ? (128 * rank) : (256 + NHALF1 * rank));
          const uint32_t wBytes = (uint32_t)(64 * nHalf * 2);
          for (int k = 0; k < KCH; ++k, ++wseq) {
            const int ws = wseq % NW;
            if (wseq >= NW) barWait(wFree + ws, (wseq / NW - 1) & 1);
            if (rank == 0) barExpect(wFull + ws, 2u * wBytes);
            tma3_2cta(sm + L::W + (uint32_t)ws * 16384u, mw, 64 * k, col0, 0, wFull + ws);
          }
        }
      }
    }
  } else if (warp == 9) {
    if (lane == 0 && rank == 0) {
      constexpr uint32_t ID256 = idesc(256, 256);
      constexpr uint32_t ID1   = (N1 > 0) ? idesc(256, N1) : ID256;
      int wseq = 0, dseq = 0;
      for (int t = 0; t < mine; ++t) {
        const int ab = (SA == 2) ? (t & 1) : 0;
        barWait(aFull + ab, (t / SA) & 1);
        fenceAfter();
        const uint32_t aBase = base + L::A + (uint32_t)ab * L::A_ONE;
        for (int g = 0; g < totalGroups; ++g, ++dseq) {
          const int db = dseq & 1;
          if (dseq >= 2) { barWait(dFree + db, ((dseq - 2) >> 1) & 1); fenceAfter(); }
          const uint32_t id = (g == abGroups + 1) ? ID1 : ID256;
          const uint32_t dCol = tm + 256u * (uint32_t)db;
          for (int k = 0; k < KCH; ++k, ++wseq) {
            const int ws = wseq % NW;
            barWait(wFull + ws, (wseq / NW) & 1);
            fenceAfter();
            const uint32_t xa = aBase + (uint32_t)k * 16384u;
            const uint32_t wa = base + L::W + (uint32_t)ws * 16384u;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              mma2F16(dCol, sdesc(xa + 32u * j, 16, 1024, SW128), sdesc(wa + 32u * j, 16, 1024, SW128), id, k + j > 0);
            }
            commit2(wFree + ws);
          }
          commit2(dFull + db);
        }
        commit2(aFree + ab);
      }
    }
  } else if (warp >= 4 && warp <= 7) {
    const int r = (warp - 4) * 32 + lane;
    for (int t = 0; t < mine; ++t) {
      int i0, j0, i1, j1; bool vt0, vt1;
      decodeRuns(t, i0, j0, vt0, i1, j1, vt1);
      const int ab = (SA == 2) ? (t & 1) : 0;
      const int ir = (RUN_R == 128) ? i0 : ((r < 64) ? i0 : i1);
      const int jr = (RUN_R == 128) ? (j0 + r) : (((r < 64) ? j0 : j1) + (r & 63));
      const bool vr = (RUN_R == 128) ? vt0 : ((r < 64) ? vt0 : vt1);
      const bool validReal = vr && (ir < p.n && jr < p.n);
      barWait(aRaw + ab, (t / SA) & 1);
      if (validReal) {
        lnInPlaceF16<C>(sm + L::A + (uint32_t)ab * L::A_ONE, lnS, r);
      }
      fenceProxy(); lnSync();
      if (warp == 4 && lane == 0) {
        if (rank == 0) barArrive(aFull + ab); else arriveEvenRel(aFull + ab);
      }
    }
  } else {
    const int rl = tid;
    const uint32_t lane0 = (uint32_t)(warp * 32) << 16;
    const int swRow = (rl >> 1) & 3;
    const bool T0 = (tid == 0);
    int dseq = 0, t2Chunk = 0;

    for (int t = 0; t < mine; ++t) {
      int i0, j0, i1, j1; bool vt0, vt1;
      decodeRuns(t, i0, j0, vt0, i1, j1, vt1);
      const int ir = (RUN_R == 128) ? i0 : ((rl < 64) ? i0 : i1);
      const int jr = (RUN_R == 128) ? (j0 + rl) : (((rl < 64) ? j0 : j1) + (rl & 63));
      const bool vr = (RUN_R == 128) ? vt0 : ((rl < 64) ? vt0 : vt1);
      const bool validReal = vr && (ir < p.n && jr < p.n);
      float m = 0.f;
      if (validReal) {
        m = p.mask ? p.mask[p.T ? ((size_t)jr * p.n + ir) : ((size_t)ir * p.n + jr)] : 1.f;
      }

      int abStep = 0;
      for (int g = 0; g < abGroups; ++g, ++dseq) {
        const int db = dseq & 1;
        barWait(dFull + db, (dseq >> 1) & 1);
        fenceAfter();
        for (int c4 = 0; c4 < 4; ++c4, ++abStep) {
          uint32_t vp[32], vg[32];
          ld32(tm + 256u * (uint32_t)db + (uint32_t)(32 * c4) + lane0, vp);
          ld32(tm + 256u * (uint32_t)db + 128u + (uint32_t)(32 * c4) + lane0, vg);
          ldWait();
          if (c4 == 3) {
            fenceBefore(); __syncwarp();
            if (lane == 0) { if (rank == 0) barArriveRelaxed(dFree + db); else arriveEvenRelaxed(dFree + db); }
          }
          const int slot = abStep & 1;
          unsigned char* sBuf = sm + L::EPI + (uint32_t)slot * 8192u;
          const int chBase = 64 * g + 16 * c4;

          if constexpr (OUT_F8) {
            uint8_t* sAout = sBuf;
            uint8_t* sBout = sBuf + 2048u;
#pragma unroll
            for (int e = 0; e < 16; ++e) {
              uint16_t ab = 0u;
              if (validReal) {
                const float va = __uint_as_float(vp[2 * e])     * sigmFast(__uint_as_float(vg[2 * e]))     * m;
                const float vb = __uint_as_float(vp[2 * e + 1]) * sigmFast(__uint_as_float(vg[2 * e + 1])) * m;
                ab = e4m3x2(va, vb);
              }
              sAout[e * 128 + rl] = (uint8_t)(ab & 0xFFu);
              sBout[e * 128 + rl] = (uint8_t)(ab >> 8);
            }
            epiSync();
            const int chL = tid >> 3;
            const int rOff = (tid & 7) * 16;
            const int sub = (RUN_R == 64) ? (rOff >> 6) : 0;
            const bool vt = (RUN_R == 64) ? (sub ? vt1 : vt0) : vt0;
            const int iOut = (RUN_R == 64) ? (sub ? i1 : i0) : i0;
            const int jOut = ((RUN_R == 64) ? (sub ? j1 : j0) : j0) + ((RUN_R == 64) ? (rOff & 63) : rOff);
            if (vt && jOut < p.np) {
              const uint4 va4 = *reinterpret_cast<const uint4*>(sAout + chL * 128 + rOff);
              const uint4 vb4 = *reinterpret_cast<const uint4*>(sBout + chL * 128 + rOff);
              const size_t dstOff = (size_t)(chBase + chL) * p.cs + (size_t)iOut * (size_t)p.np + (size_t)jOut;
              uint8_t* aPtr = reinterpret_cast<uint8_t*>(p.aOut) + dstOff;
              uint8_t* bPtr = reinterpret_cast<uint8_t*>(p.bOut) + dstOff;
              if (((p.np & 15) == 0) && (jOut + 16 <= p.np)) {
                stCs16(aPtr, va4);
                stCs16(bPtr, vb4);
              } else {
                stCs8(aPtr, make_uint2(va4.x, va4.y));
                stCs8(bPtr, make_uint2(vb4.x, vb4.y));
                if (jOut + 16 <= p.np) {
                  stCs8(aPtr + 8, make_uint2(va4.z, va4.w));
                  stCs8(bPtr + 8, make_uint2(vb4.z, vb4.w));
                }
              }
            }
          } else {
            uint16_t* sAout = reinterpret_cast<uint16_t*>(sBuf);
            uint16_t* sBout = reinterpret_cast<uint16_t*>(sBuf + 4096u);
#pragma unroll
            for (int e = 0; e < 16; ++e) {
              uint16_t a16 = 0u, b16 = 0u;
              if (validReal) {
                const float va = __uint_as_float(vp[2 * e])     * sigmFast(__uint_as_float(vg[2 * e]))     * m;
                const float vb = __uint_as_float(vp[2 * e + 1]) * sigmFast(__uint_as_float(vg[2 * e + 1])) * m;
                a16 = f2bf1(va); b16 = f2bf1(vb);
              }
              sAout[e * 128 + rl] = a16;
              sBout[e * 128 + rl] = b16;
            }
            epiSync();
            const int chBaseL = tid >> 4;
            const int rOff = (tid & 15) * 8;
            const int sub = (RUN_R == 64) ? (rOff >> 6) : 0;
            const bool vt = (RUN_R == 64) ? (sub ? vt1 : vt0) : vt0;
            const int iOut = (RUN_R == 64) ? (sub ? i1 : i0) : i0;
            const int jOut = ((RUN_R == 64) ? (sub ? j1 : j0) : j0) + ((RUN_R == 64) ? (rOff & 63) : rOff);
            if (vt && jOut < p.np) {
              const size_t rowOff = (size_t)iOut * (size_t)p.np + (size_t)jOut;
              B16* aBase = reinterpret_cast<B16*>(p.aOut);
              B16* bBase = reinterpret_cast<B16*>(p.bOut);
#pragma unroll
              for (int h = 0; h < 2; ++h) {
                const int chL = chBaseL + 8 * h;
                const uint4 va4 = *reinterpret_cast<const uint4*>(sAout + chL * 128 + rOff);
                const uint4 vb4 = *reinterpret_cast<const uint4*>(sBout + chL * 128 + rOff);
                const size_t dstOff = (size_t)(chBase + chL) * p.cs + rowOff;
                stCs16(aBase + dstOff, va4);
                stCs16(bBase + dstOff, vb4);
              }
            }
          }
        }
      }
      epiSync();

      const bool anyStore = vt0 || vt1;
      for (int t2g = 0; t2g < T2_GROUPS; ++t2g, ++dseq) {
        const int db = dseq & 1;
        const int colBase = (t2g == 0) ? 0 : 256;
        const int nChunks = (t2g == 0) ? 8 : (N1 / 32);
        barWait(dFull + db, (dseq >> 1) & 1);
        fenceAfter();
        for (int c = 0; c < nChunks; ++c, ++t2Chunk) {
          uint32_t x[32];
          ld32(tm + 256u * (uint32_t)db + (uint32_t)(32 * c) + lane0, x);
          ldWait();
          if (c + 1 == nChunks) {
            fenceBefore(); __syncwarp();
            if (lane == 0) { if (rank == 0) barArriveRelaxed(dFree + db); else arriveEvenRelaxed(dFree + db); }
          }
          if (T0) bulkWaitRead<1>();
          epiSync();
          unsigned char* sT = sm + L::EPI + (uint32_t)(t2Chunk & 1) * 8192u;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            uint32_t o[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const int ii = 8 * j + 2 * e;
              o[e] = f16x2(__uint_as_float(x[ii]), __uint_as_float(x[ii + 1]));
            }
            const uint32_t off = (uint32_t)rl * 64u + ((uint32_t)(j ^ swRow) << 4);
            *reinterpret_cast<uint4*>(sT + off) = make_uint4(o[0], o[1], o[2], o[3]);
          }
          fenceProxy(); epiSync();
          if (T0) {
            const int col0 = colBase + 32 * c;
            if constexpr (RUN_R == 128) {
              if (vt0) { tmaStore3(&p.mapT2, sT, col0, j0, i0); bulkCommit(); }
            } else {
              if (vt0) tmaStore3(&p.mapT2, sT,         col0, j0, i0);
              if (vt1) tmaStore3(&p.mapT2, sT + 4096u, col0, j1, i1);
              if (anyStore) bulkCommit();
            }
          }
        }
      }
      if (T0) bulkWaitRead<0>();
      epiSync();
    }
    if (T0) bulkWait<0>();
  }

  fenceBefore(); __syncthreads(); clusterSync();
  if (warp == 9) {
    fenceAfter();
    asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, 512;" :: "r"(tm));
  }
#else
  (void)p;
#endif
}

inline void ck(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    fprintf(stderr, "tc5wide: %s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
  }
}

template <class Fn>
inline bool setSmem(Fn kern, uint32_t bytes) {
  return cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes) == cudaSuccess;
}

constexpr uint32_t maxU32(uint32_t a, uint32_t b) { return a > b ? a : b; }

struct RelaxedCaptureGuard {
  cudaStreamCaptureMode prev = cudaStreamCaptureModeRelaxed;
  bool active = false;
  RelaxedCaptureGuard() {
    active = (cudaThreadExchangeStreamCaptureMode(&prev) == cudaSuccess);
  }
  ~RelaxedCaptureGuard() {
    if (active) (void)cudaThreadExchangeStreamCaptureMode(&prev);
  }
};

template <int C, int RUN_R>
inline void launchTriOutT(const TriOutParams& p, int sms, cudaStream_t stream) {
  constexpr int RUNS_PER_CTA = 128 / RUN_R;
  const int nbt = (p.L + RUN_R - 1) / RUN_R;
  const size_t totalRuns = (size_t)p.L * (size_t)nbt;
  const size_t ctaTiles = (totalRuns + RUNS_PER_CTA - 1) / RUNS_PER_CTA;
  const size_t pairsTot = (ctaTiles + 1) / 2;
  const unsigned clusters = (unsigned)std::min<size_t>(pairsTot, (size_t)(sms / 2));
  if (!clusters) return;

  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(clusters * 2u, 1u, 1u);
  cfg.blockDim = dim3(TOUT_NTHR, 1u, 1u);
  cfg.stream = stream;
  cudaLaunchAttribute la[1];
  la[0].id = cudaLaunchAttributeClusterDimension;
  la[0].val.clusterDim = {2, 1, 1};
  cfg.attrs = la;
  cfg.numAttrs = 1;

  if constexpr (C == 256) {
    cfg.dynamicSmemBytes = TriOutRes256Lay::BYTES;
    ck(cudaLaunchKernelEx(&cfg, triOutWideRes256K<RUN_R>, p), "triOutWideRes256K");
  } else if constexpr (C == 320) {
    cfg.dynamicSmemBytes = TriOutRes320V2Lay::BYTES;
    ck(cudaLaunchKernelEx(&cfg, triOutWideRes320V2K<RUN_R>, p), "triOutWideRes320V2K");
  } else {
    cfg.dynamicSmemBytes = TriOutStrV2Lay<C>::BYTES;
    ck(cudaLaunchKernelEx(&cfg, triOutWideStrV2K<C, RUN_R>, p), "triOutWideStrV2K");
  }
}

template <int C, bool OUT_F8, int RUN_R>
inline void launchTriInT(const TriInParams& p, int sms, cudaStream_t stream) {
  constexpr int RUNS_PER_CTA = 128 / RUN_R;
  const int nbt = (p.np + RUN_R - 1) / RUN_R;
  const size_t totalRuns = (size_t)p.np * (size_t)nbt;
  const size_t ctaTiles = (totalRuns + RUNS_PER_CTA - 1) / RUNS_PER_CTA;
  const size_t pairsTot = (ctaTiles + 1) / 2;
  const unsigned clusters = (unsigned)std::min<size_t>(pairsTot, (size_t)(sms / 2));
  if (!clusters) return;

  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(clusters * 2u, 1u, 1u);
  cfg.blockDim = dim3(TIN_NTHR, 1u, 1u);
  cfg.dynamicSmemBytes = TriInV2Lay<C>::BYTES;
  cfg.stream = stream;
  cudaLaunchAttribute la[1];
  la[0].id = cudaLaunchAttributeClusterDimension;
  la[0].val.clusterDim = {2, 1, 1};
  cfg.attrs = la;
  cfg.numAttrs = 1;
  ck(cudaLaunchKernelEx(&cfg, triInWideTcV2K<C, OUT_F8, RUN_R>, p), "triInWideTcV2K");
}

}  // namespace

bool ready() {
  static thread_local int cachedDev = -1;
  static thread_local int cachedOn  = 0;
  RelaxedCaptureGuard capGuard;
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
    (void)cudaGetLastError();
    return false;
  }
  if (dev == cachedDev) return cachedOn == 1;

  int on = 0;
  int maj = 0, min = 0, sms = 0, optin = 0;
  constexpr uint32_t MAX_SMEM =
      maxU32(maxU32(maxU32(TriOutRes256Lay::BYTES, TriOutRes320V2Lay::BYTES),
                    maxU32(TriOutStrV2Lay<384>::BYTES,
                           maxU32(TriOutStrV2Lay<448>::BYTES, TriOutStrV2Lay<512>::BYTES))),
             maxU32(maxU32(TriInV2Lay<256>::BYTES, TriInV2Lay<320>::BYTES),
                    maxU32(TriInV2Lay<384>::BYTES,
                           maxU32(TriInV2Lay<448>::BYTES, TriInV2Lay<512>::BYTES))));
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
      cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
      cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess &&
      maj == 10 && min == 0 && sms >= 2 && optin >= (int)MAX_SMEM) {
    cudaFuncAttributes a{};
    if (cudaFuncGetAttributes(&a, tc5wideProbeK) == cudaSuccess && a.maxThreadsPerBlock == 32) {
      bool ok = true;
      ok = ok && setSmem(triOutWideRes256K<64>,       TriOutRes256Lay::BYTES);
      ok = ok && setSmem(triOutWideRes256K<128>,      TriOutRes256Lay::BYTES);
      ok = ok && setSmem(triOutWideRes320V2K<64>,     TriOutRes320V2Lay::BYTES);
      ok = ok && setSmem(triOutWideRes320V2K<128>,    TriOutRes320V2Lay::BYTES);
      ok = ok && setSmem(triOutWideStrV2K<384, 64>,   TriOutStrV2Lay<384>::BYTES);
      ok = ok && setSmem(triOutWideStrV2K<384, 128>,  TriOutStrV2Lay<384>::BYTES);
      ok = ok && setSmem(triOutWideStrV2K<448, 64>,   TriOutStrV2Lay<448>::BYTES);
      ok = ok && setSmem(triOutWideStrV2K<448, 128>,  TriOutStrV2Lay<448>::BYTES);
      ok = ok && setSmem(triOutWideStrV2K<512, 64>,   TriOutStrV2Lay<512>::BYTES);
      ok = ok && setSmem(triOutWideStrV2K<512, 128>,  TriOutStrV2Lay<512>::BYTES);
      ok = ok && setSmem(triInWideTcV2K<256, true,  64>,  TriInV2Lay<256>::BYTES);
      ok = ok && setSmem(triInWideTcV2K<256, true,  128>, TriInV2Lay<256>::BYTES);
      ok = ok && setSmem(triInWideTcV2K<256, false, 64>,  TriInV2Lay<256>::BYTES);
      ok = ok && setSmem(triInWideTcV2K<256, false, 128>, TriInV2Lay<256>::BYTES);
      ok = ok && setSmem(triInWideTcV2K<320, true,  64>,  TriInV2Lay<320>::BYTES);
      ok = ok && setSmem(triInWideTcV2K<320, true,  128>, TriInV2Lay<320>::BYTES);
      ok = ok && setSmem(triInWideTcV2K<320, false, 64>,  TriInV2Lay<320>::BYTES);
      ok = ok && setSmem(triInWideTcV2K<320, false, 128>, TriInV2Lay<320>::BYTES);
      ok = ok && setSmem(triInWideTcV2K<384, true,  64>,  TriInV2Lay<384>::BYTES);
      ok = ok && setSmem(triInWideTcV2K<384, true,  128>, TriInV2Lay<384>::BYTES);
      ok = ok && setSmem(triInWideTcV2K<384, false, 64>,  TriInV2Lay<384>::BYTES);
      ok = ok && setSmem(triInWideTcV2K<384, false, 128>, TriInV2Lay<384>::BYTES);
      ok = ok && setSmem(triInWideTcV2K<448, true,  64>,  TriInV2Lay<448>::BYTES);
      ok = ok && setSmem(triInWideTcV2K<448, true,  128>, TriInV2Lay<448>::BYTES);
      ok = ok && setSmem(triInWideTcV2K<448, false, 64>,  TriInV2Lay<448>::BYTES);
      ok = ok && setSmem(triInWideTcV2K<448, false, 128>, TriInV2Lay<448>::BYTES);
      ok = ok && setSmem(triInWideTcV2K<512, true,  64>,  TriInV2Lay<512>::BYTES);
      ok = ok && setSmem(triInWideTcV2K<512, true,  128>, TriInV2Lay<512>::BYTES);
      ok = ok && setSmem(triInWideTcV2K<512, false, 64>,  TriInV2Lay<512>::BYTES);
      ok = ok && setSmem(triInWideTcV2K<512, false, 128>, TriInV2Lay<512>::BYTES);
      if (ok) on = 1;
    }
  }
  if (on != 1) (void)cudaGetLastError();
  cachedDev = dev;
  cachedOn = on;
  return on == 1;
}

void kMajorExactLaunch(const half* w, half* t, int K, int N, cudaStream_t stream) {
  const unsigned blocks = (unsigned)(((size_t)K * (size_t)N + 255) / 256);
  kMajorExactK<<<blocks, 256, 0, stream>>>(w, t, K, N);
  ck(cudaGetLastError(), "kMajorExactK");
}

void triOutWideLaunch(int C, bool useR64,
                      const CUtensorMap& mapProd, const CUtensorMap& mapW0, const CUtensorMap& mapW1,
                      const CUtensorMap& mapP, const CUtensorMap& mapT2,
                      const float* cnScale, const float* cnOffset, const float* ob,
                      int L, int K, int sms, cudaStream_t stream) {
  TriOutParams p{mapProd, mapW0, mapW1, mapP, mapT2, cnScale, cnOffset, ob, L, K};
  switch (C) {
    case 256: if (useR64) launchTriOutT<256, 64>(p, sms, stream); else launchTriOutT<256, 128>(p, sms, stream); break;
    case 320: if (useR64) launchTriOutT<320, 64>(p, sms, stream); else launchTriOutT<320, 128>(p, sms, stream); break;
    case 384: if (useR64) launchTriOutT<384, 64>(p, sms, stream); else launchTriOutT<384, 128>(p, sms, stream); break;
    case 448: if (useR64) launchTriOutT<448, 64>(p, sms, stream); else launchTriOutT<448, 128>(p, sms, stream); break;
    case 512: if (useR64) launchTriOutT<512, 64>(p, sms, stream); else launchTriOutT<512, 128>(p, sms, stream); break;
    default: fprintf(stderr, "tc5wide: unsupported triOut C=%d\n", C); std::exit(1);
  }
}

void triInWideLaunch(int C, bool outF8, bool useR64,
                     const CUtensorMap& mapP, const CUtensorMap& mapWp, const CUtensorMap& mapWg,
                     const CUtensorMap& mapWl0, const CUtensorMap& mapWl1, const CUtensorMap& mapT2,
                     const float* mask, const float* lnScale, const float* lnOffset,
                     void* aOut, void* bOut, size_t cs, int n, int np, int K, bool T,
                     int sms, cudaStream_t stream) {
  TriInParams p{mapP, mapWp, mapWg, mapWl0, mapWl1, mapT2, mask, lnScale, lnOffset, aOut, bOut, cs, n, np, K, T ? 1 : 0};
  auto disp = [&](auto cTag) {
    constexpr int CC = decltype(cTag)::value;
    if (outF8) {
      if (useR64) launchTriInT<CC, true,  64>(p, sms, stream);
      else        launchTriInT<CC, true,  128>(p, sms, stream);
    } else {
      if (useR64) launchTriInT<CC, false, 64>(p, sms, stream);
      else        launchTriInT<CC, false, 128>(p, sms, stream);
    }
  };
  switch (C) {
    case 256: disp(std::integral_constant<int, 256>{}); break;
    case 320: disp(std::integral_constant<int, 320>{}); break;
    case 384: disp(std::integral_constant<int, 384>{}); break;
    case 448: disp(std::integral_constant<int, 448>{}); break;
    case 512: disp(std::integral_constant<int, 512>{}); break;
    default: fprintf(stderr, "tc5wide: unsupported triIn C=%d\n", C); std::exit(1);
  }
}

}  // namespace tc5wide
#endif  // LF_TC5_WIDE
