// tc5ef2tri_tu.cu - Separate translation unit for B200 (sm_100a, tcgen05) cf-ef2 exact-16-bit
// C=256 triangleIn & triangleOut kernels (UTMALDG.3D.2CTA, F8 & BF16/Half paths).
// Auto-globbed by build.sh for cf-ef2. Guarded by LF_TC5_EF2_TRI (default 1; 0 compiles to an
// empty TU) and __CUDA_ARCH_FEAT_SM100_ALL (empty stubs on non-sm_100a archs; ready() probes
// maxThreadsPerBlock==32 and optin smem >= 231936 B on sm_100a). Zero -lcuda, zero aliasing quals.
#include "tc5ef2tri.h"

#if LF_TC5_EF2_TRI
#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace tc5ef2tri {

#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
#define LF_TC5EF2TRI_DEV 1
#else
#define LF_TC5EF2TRI_DEV 0
#endif

namespace {

using B16  = __nv_bfloat16;
using B162 = __nv_bfloat162;

#if LF_TC5EF2TRI_DEV
__global__ void __launch_bounds__(32) tc5ef2triProbeK() {}
#else
__global__ void tc5ef2triProbeK() {}
#endif

// Unified exact-FP16 packer for ef2TriIn_2CtaK:
// Wp [256][512], Wgate [256][512], Wl [256][256] -> out [5 groups][256 cols][256 K] FP16.
// g=0..3: cols 0..127 = Wp[:, 128*g + j], cols 128..255 = Wgate[:, 128*g + (j-128)].
// g=4:    cols 0..255 = Wl[:, j].
__global__ void packTriInW256K(const half* Wp, const half* Wgate, const half* Wl, half* out) {
  constexpr size_t TOTAL = 5u * 256u * 256u;
  for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < TOTAL; idx += (size_t)gridDim.x * blockDim.x) {
    const int k = (int)(idx & 255u);
    const size_t r = idx >> 8;
    const int g = (int)(r >> 8);
    const int j = (int)(r & 255u);
    if (g < 4) {
      if (j < 128) out[idx] = Wp[(size_t)k * 512u + (size_t)(g * 128 + j)];
      else         out[idx] = Wgate[(size_t)k * 512u + (size_t)(g * 128 + (j - 128))];
    } else {
      out[idx] = Wl[(size_t)k * 256u + (size_t)j];
    }
  }
}

// Lossless K-major transpose for Wout [256 K][256 N] -> out [256 N][256 K] FP16.
__global__ void packWout256K(const half* Wout, half* out) {
  constexpr size_t TOTAL = 256u * 256u;
  for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < TOTAL; idx += (size_t)gridDim.x * blockDim.x) {
    const int k = (int)(idx & 255u);
    const int n = (int)(idx >> 8);
    out[idx] = Wout[(size_t)k * 256u + (size_t)n];
  }
}

#if LF_TC5EF2TRI_DEV
constexpr uint32_t SW128 = 2u;

__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ constexpr uint32_t idesc(int M, int N) {
  return (1u << 4) | ((uint32_t)(N >> 3) << 17) | ((uint32_t)(M >> 4) << 24);
}
__device__ __forceinline__ uint64_t sdesc(uint32_t addr, uint32_t lbo, uint32_t sbo, uint32_t layout = 0) {
  return ((uint64_t)(addr >> 4) & 0x3fff) | ((uint64_t)((lbo >> 4) & 0x3fff) << 16) |
         ((uint64_t)((sbo >> 4) & 0x3fff) << 32) | (1ull << 46) | ((uint64_t)layout << 61);
}
__device__ __forceinline__ float sigmTanh(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return fmaf(0.5f, t, 0.5f);
}
__device__ __forceinline__ float2 bf2f(uint32_t w) {
  return __bfloat1622float2(*reinterpret_cast<const B162*>(&w));
}
__device__ __forceinline__ uint32_t f2bf2(float lo, float hi) {
  const B162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&v);
}
__device__ __forceinline__ uint16_t f2bf1(float x) {
  const B16 b = __float2bfloat16_rn(x);
  return *reinterpret_cast<const uint16_t*>(&b);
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
__device__ __forceinline__ float2 e4m3x2ToF32(uint16_t packed) {
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(packed));
  return __half22float2(*reinterpret_cast<const half2*>(&h2));
}
__device__ __forceinline__ void stCs16(void* p, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
               :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ void barInit(uint64_t* m, int n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(su(m)), "r"(n) : "memory");
}
__device__ __forceinline__ void barArrive(uint64_t* m) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(su(m)) : "memory");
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
__device__ __forceinline__ void tma3_2cta(void* dst, const CUtensorMap* map, int c0, int c1, int c2, uint64_t* m) {
  uint32_t b0;
  asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(b0) : "r"(su(m)));
  asm volatile("cp.async.bulk.tensor.3d.cta_group::2.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
               :: "r"(su(dst)), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(c2), "r"(b0) : "memory");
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
__device__ __forceinline__ void mma2(uint32_t d, uint64_t a, uint64_t b, uint32_t id, bool acc) {
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p;\n\t}\n"
               :: "r"(d), "l"(a), "l"(b), "r"(id), "r"((uint32_t)acc));
}
__device__ __forceinline__ void commit2(uint64_t* m) {
  asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;"
               :: "r"(su(m)), "h"((uint16_t)3) : "memory");
}
#define R32_OUT(r) "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]), \
  "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]), \
  "=r"(r[16]), "=r"(r[17]), "=r"(r[18]), "=r"(r[19]), "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]), \
  "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]), "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31])
__device__ __forceinline__ void ld32(uint32_t addr, uint32_t* r) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
               "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
               : R32_OUT(r) : "r"(addr));
}
__device__ __forceinline__ void ldWait() { asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory"); }
#undef R32_OUT

// CZ #8089048835 overflow-safe exact 2-pass FP32 LayerNorm in-place (BF16 -> FP16 SW128, C=256).
// Exact power-of-2 pre-scaling (INV_C = 2^-8, VSCALE = 2^-4, VSCALE^2 == INV_C): prevents FP32
// overflow on finite BF16 const 3.38e38 (mean <= 3.38e38) AND all-256-ch +/-1.5e19 (var <= 2.25e38).
__device__ __forceinline__ void lnInPlaceF16_256(unsigned char* sA, const float* lnS, int r) {
  constexpr float INV_C  = 1.f / 256.f;
  constexpr float VSCALE = 0.0625f;
  const int rSw = r & 7;
  float sum0 = 0.f, sum1 = 0.f;
  for (int k = 0; k < 4; ++k) {
    const unsigned char* slab = sA + (uint32_t)k * 16384u + (uint32_t)r * 128u;
#pragma unroll 2
    for (int c8 = 0; c8 < 8; ++c8) {
      const uint4 w = *reinterpret_cast<const uint4*>(slab + ((c8 ^ rSw) << 4));
      const float2 f0 = bf2f(w.x), f1 = bf2f(w.y), f2 = bf2f(w.z), f3 = bf2f(w.w);
      sum0 = fmaf(f0.x, INV_C, fmaf(f1.x, INV_C, fmaf(f2.x, INV_C, fmaf(f3.x, INV_C, sum0))));
      sum1 = fmaf(f0.y, INV_C, fmaf(f1.y, INV_C, fmaf(f2.y, INV_C, fmaf(f3.y, INV_C, sum1))));
    }
  }
  const float mean = sum0 + sum1;

  float q0 = 0.f, q1 = 0.f;
  for (int k = 0; k < 4; ++k) {
    const unsigned char* slab = sA + (uint32_t)k * 16384u + (uint32_t)r * 128u;
#pragma unroll 2
    for (int c8 = 0; c8 < 8; ++c8) {
      const uint4 w = *reinterpret_cast<const uint4*>(slab + ((c8 ^ rSw) << 4));
      const float2 f0 = bf2f(w.x), f1 = bf2f(w.y), f2 = bf2f(w.z), f3 = bf2f(w.w);
      const float d0 = (f0.x - mean) * VSCALE, d1 = (f0.y - mean) * VSCALE;
      const float d2 = (f1.x - mean) * VSCALE, d3 = (f1.y - mean) * VSCALE;
      const float d4 = (f2.x - mean) * VSCALE, d5 = (f2.y - mean) * VSCALE;
      const float d6 = (f3.x - mean) * VSCALE, d7 = (f3.y - mean) * VSCALE;
      q0 = fmaf(d0, d0, fmaf(d2, d2, fmaf(d4, d4, fmaf(d6, d6, q0))));
      q1 = fmaf(d1, d1, fmaf(d3, d3, fmaf(d5, d5, fmaf(d7, d7, q1))));
    }
  }
  const float inv = rsqrtf((q0 + q1) + 1e-5f);

  for (int k = 0; k < 4; ++k) {
    unsigned char* slab = sA + (uint32_t)k * 16384u + (uint32_t)r * 128u;
#pragma unroll 2
    for (int c8 = 0; c8 < 8; ++c8) {
      uint4* ptr = reinterpret_cast<uint4*>(slab + ((c8 ^ rSw) << 4));
      const uint4 w = *ptr;
      const int ch0 = k * 64 + c8 * 8;
      const float4 sc0 = *reinterpret_cast<const float4*>(lnS + ch0);
      const float4 sc1 = *reinterpret_cast<const float4*>(lnS + ch0 + 4);
      const float4 of0 = *reinterpret_cast<const float4*>(lnS + 256 + ch0);
      const float4 of1 = *reinterpret_cast<const float4*>(lnS + 256 + ch0 + 4);
      const float2 f0 = bf2f(w.x), f1 = bf2f(w.y), f2 = bf2f(w.z), f3 = bf2f(w.w);
      const uint32_t o0 = f16x2((f0.x - mean) * inv * sc0.x + of0.x, (f0.y - mean) * inv * sc0.y + of0.y);
      const uint32_t o1 = f16x2((f1.x - mean) * inv * sc0.z + of0.z, (f1.y - mean) * inv * sc0.w + of0.w);
      const uint32_t o2 = f16x2((f2.x - mean) * inv * sc1.x + of1.x, (f2.y - mean) * inv * sc1.y + of1.y);
      const uint32_t o3 = f16x2((f3.x - mean) * inv * sc1.z + of1.z, (f3.y - mean) * inv * sc1.w + of1.w);
      *ptr = make_uint4(o0, o1, o2, o3);
    }
  }
}

// CZ #8089048835 overflow-safe 3-pass in-place CenterNorm + transpose ([64 ch][128 rows] BF16 ->
// [128 rows][64 ch] FP16 SW128, C=256) with exact power-of-2 pre-scaling (INV_C=2^-8, VSCALE=2^-4).
template <int RUN_R>
__device__ __forceinline__ void centerNormInPlace256(unsigned char* sA, const float* lnS, int r) {
  constexpr float INV_C  = 1.f / 256.f;
  constexpr float VSCALE = 0.0625f;
  const int rSw = r & 7;
  const int prodOff = (RUN_R == 128) ? (r * 2) : ((r >> 6) * 8192 + (r & 63) * 2);
  constexpr int chStride = (RUN_R == 128) ? 256 : 128;

  float sum0 = 0.f, sum1 = 0.f;
  for (int k = 0; k < 4; ++k) {
    const unsigned char* sb = sA + (uint32_t)k * 16384u + prodOff;
#pragma unroll 4
    for (int ch = 0; ch < 64; ch += 2) {
      const uint16_t lo = *reinterpret_cast<const uint16_t*>(sb + ch * chStride);
      const uint16_t hi = *reinterpret_cast<const uint16_t*>(sb + (ch + 1) * chStride);
      const float2 f = bf2f((uint32_t)lo | ((uint32_t)hi << 16));
      sum0 = fmaf(f.x, INV_C, sum0);
      sum1 = fmaf(f.y, INV_C, sum1);
    }
  }
  const float mean = sum0 + sum1;

  float q0 = 0.f, q1 = 0.f;
  for (int k = 0; k < 4; ++k) {
    const unsigned char* sb = sA + (uint32_t)k * 16384u + prodOff;
#pragma unroll 4
    for (int ch = 0; ch < 64; ch += 2) {
      const uint16_t lo = *reinterpret_cast<const uint16_t*>(sb + ch * chStride);
      const uint16_t hi = *reinterpret_cast<const uint16_t*>(sb + (ch + 1) * chStride);
      const float2 f = bf2f((uint32_t)lo | ((uint32_t)hi << 16));
      const float d0 = (f.x - mean) * VSCALE, d1 = (f.y - mean) * VSCALE;
      q0 = fmaf(d0, d0, q0);
      q1 = fmaf(d1, d1, q1);
    }
  }
  const float inv = rsqrtf((q0 + q1) + 1e-5f);

  for (int k = 0; k < 4; ++k) {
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
      const float4 of0 = *reinterpret_cast<const float4*>(lnS + 256 + ch0);
      const float4 of1 = *reinterpret_cast<const float4*>(lnS + 256 + ch0 + 4);
      const float2 f0 = bf2f(v[4 * c8 + 0]), f1 = bf2f(v[4 * c8 + 1]);
      const float2 f2 = bf2f(v[4 * c8 + 2]), f3 = bf2f(v[4 * c8 + 3]);
      const uint32_t o0 = f16x2((f0.x - mean) * inv * sc0.x + of0.x, (f0.y - mean) * inv * sc0.y + of0.y);
      const uint32_t o1 = f16x2((f1.x - mean) * inv * sc0.z + of0.z, (f1.y - mean) * inv * sc0.w + of0.w);
      const uint32_t o2 = f16x2((f2.x - mean) * inv * sc1.x + of1.x, (f2.y - mean) * inv * sc1.y + of1.y);
      const uint32_t o3 = f16x2((f3.x - mean) * inv * sc1.z + of1.z, (f3.y - mean) * inv * sc1.w + of1.w);
      *reinterpret_cast<uint4*>(dstRow + ((c8 ^ rSw) << 4)) = make_uint4(o0, o1, o2, o3);
    }
  }
}

__device__ __forceinline__ uint4 packF8x16(const uint32_t* x, int base) {
  uint32_t o[4];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int ii = base + 4 * q;
    const uint32_t lo = e4m3x2(__uint_as_float(x[ii]),     __uint_as_float(x[ii + 1]));
    const uint32_t hi = e4m3x2(__uint_as_float(x[ii + 2]), __uint_as_float(x[ii + 3]));
    o[q] = lo | (hi << 16);
  }
  return make_uint4(o[0], o[1], o[2], o[3]);
}
__device__ __forceinline__ uint4 packF16x8(const uint32_t* x, int base) {
  return make_uint4(f16x2(__uint_as_float(x[base]),     __uint_as_float(x[base + 1])),
                    f16x2(__uint_as_float(x[base + 2]), __uint_as_float(x[base + 3])),
                    f16x2(__uint_as_float(x[base + 4]), __uint_as_float(x[base + 5])),
                    f16x2(__uint_as_float(x[base + 6]), __uint_as_float(x[base + 7])));
}
#endif  // LF_TC5EF2TRI_DEV

// =================================================================================================
// 1. ef2TriIn_2CtaK<OUT_F8, RUN_R> (C=256, double-buffered A[2], UTMALDG.3D.2CTA W[4])
// =================================================================================================
constexpr int TRI_IN_NTHR = 320;
constexpr int TRI_IN_SA   = 2;
constexpr int TRI_IN_NW   = 4;

struct TriIn256Lay {
  static constexpr uint32_t A_BYTES = 65536u;
  static constexpr uint32_t A   = 0u;
  static constexpr uint32_t W   = A + TRI_IN_SA * A_BYTES;
  static constexpr uint32_t EPI = W + TRI_IN_NW * 16384u;
  static constexpr uint32_t LN  = EPI + 2u * 16384u;
  static constexpr uint32_t BAR = LN + 2048u;
  static constexpr uint32_t BYTES = BAR + 512u;
  static_assert((A & 1023u) == 0u && (W & 1023u) == 0u && (EPI & 1023u) == 0u, "1024B align");
  static_assert((LN & 15u) == 0u && (BAR & 7u) == 0u, "LN/BAR align");
  static_assert(BYTES == 231936u && BYTES <= 232448u, "TriIn256Lay size");
};

struct TriIn256Params {
  CUtensorMap mapP;
  CUtensorMap mapW;
  CUtensorMap mapT2;
  const float* mask;
  const float* lnScale;
  const float* lnOffset;
  void* aOut;
  void* bOut;
  size_t cs;
  int n, np, T;
};

template <bool OUT_F8, int RUN_R>
__global__ void __launch_bounds__(320, 1)
ef2TriIn_2CtaK(const __grid_constant__ TriIn256Params p) {
#if LF_TC5EF2TRI_DEV
  static_assert(RUN_R == 64 || RUN_R == 128, "supported RUN_R");
  using L = TriIn256Lay;
  constexpr int RUNS_PER_CTA = 128 / RUN_R;
  constexpr int AB_GROUPS = 4;
  constexpr int GROUPS = 5;

  extern __shared__ __align__(1024) unsigned char sm[];
  uint64_t* bar   = reinterpret_cast<uint64_t*>(sm + L::BAR);
  uint64_t* aRaw  = bar;
  uint64_t* aFull = aRaw + TRI_IN_SA;
  uint64_t* aFree = aFull + TRI_IN_SA;
  uint64_t* wFull = aFree + TRI_IN_SA;
  uint64_t* wFree = wFull + TRI_IN_NW;
  uint64_t* dFull = wFree + TRI_IN_NW;
  uint64_t* dFree = dFull + 2;
  uint32_t& tmBase = *reinterpret_cast<uint32_t*>(dFree + 2);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rank = blockIdx.x & 1, cid = blockIdx.x >> 1, ncl = gridDim.x >> 1;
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
    for (int i = 0; i < TRI_IN_SA; ++i) { barInit(aRaw + i, 1); barInit(aFull + i, 2); barInit(aFree + i, 1); }
    for (int i = 0; i < TRI_IN_NW; ++i) { barInit(wFull + i, 1); barInit(wFree + i, 1); }
    for (int i = 0; i < 2; ++i) { barInit(dFull + i, 1); barInit(dFree + i, 8); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  float* lnS = reinterpret_cast<float*>(sm + L::LN);
  for (int i = tid; i < 256; i += TRI_IN_NTHR) {
    lnS[i]       = p.lnScale[i];
    lnS[256 + i] = p.lnOffset[i];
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
      auto loadA = [&](int t) {
        int i0, j0, i1, j1; bool vt0, vt1;
        decodeRuns(t, i0, j0, vt0, i1, j1, vt1);
        const int ab = t & 1;
        if (t >= TRI_IN_SA) barWait(aFree + ab, ((t - TRI_IN_SA) >> 1) & 1);
        barExpect(aRaw + ab, L::A_BYTES);
        for (int k = 0; k < 4; ++k) {
          unsigned char* dst = sm + L::A + (uint32_t)ab * L::A_BYTES + (uint32_t)k * 16384u;
          if constexpr (RUN_R == 128) {
            tma3(dst, &p.mapP, 64 * k, j0, vt0 ? i0 : p.n, aRaw + ab);
          } else {
            tma3(dst,         &p.mapP, 64 * k, j0, vt0 ? i0 : p.n, aRaw + ab);
            tma3(dst + 8192u, &p.mapP, 64 * k, j1, vt1 ? i1 : p.n, aRaw + ab);
          }
        }
      };
      if (mine > 0) loadA(0);
      for (int t = 0; t < mine; ++t) {
        if (t + 1 < mine) loadA(t + 1);
        for (int g = 0; g < GROUPS; ++g) {
          for (int k = 0; k < 4; ++k, ++wseq) {
            const int ws = wseq & (TRI_IN_NW - 1);
            if (wseq >= TRI_IN_NW) barWait(wFree + ws, ((wseq >> 2) - 1) & 1);
            if (rank == 0) barExpect(wFull + ws, 32768u);
            tma3_2cta(sm + L::W + (uint32_t)ws * 16384u, &p.mapW, 64 * k, 128 * rank, g, wFull + ws);
          }
        }
      }
    }
  } else if (warp == 9) {
    if (lane == 0 && rank == 0) {
      constexpr uint32_t ID256 = idesc(256, 256);
      int wseq = 0, dseq = 0;
      for (int t = 0; t < mine; ++t) {
        const int ab = t & 1;
        barWait(aFull + ab, (t >> 1) & 1);
        fenceAfter();
        for (int g = 0; g < GROUPS; ++g, ++dseq) {
          const int db = dseq & 1;
          if (dseq >= 2) { barWait(dFree + db, ((dseq - 2) >> 1) & 1); fenceAfter(); }
          const uint32_t dCol = tm + 256u * (uint32_t)db;
          for (int k = 0; k < 4; ++k, ++wseq) {
            const int ws = wseq & (TRI_IN_NW - 1);
            barWait(wFull + ws, (wseq >> 2) & 1);
            fenceAfter();
            const uint32_t xa = base + L::A + (uint32_t)ab * L::A_BYTES + (uint32_t)k * 16384u;
            const uint32_t wa = base + L::W + (uint32_t)ws * 16384u;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              mma2(dCol, sdesc(xa + 32u * j, 16, 1024, SW128), sdesc(wa + 32u * j, 16, 1024, SW128), ID256, k + j > 0);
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
      const int ab = t & 1;
      const int ir = (RUN_R == 128) ? i0 : ((r < 64) ? i0 : i1);
      const int jr = (RUN_R == 128) ? (j0 + r) : (((r < 64) ? j0 : j1) + (r & 63));
      const bool vr = (RUN_R == 128) ? vt0 : ((r < 64) ? vt0 : vt1);
      const bool validReal = vr && (ir < p.n && jr < p.n);
      barWait(aRaw + ab, (t >> 1) & 1);
      if (validReal) lnInPlaceF16_256(sm + L::A + (uint32_t)ab * L::A_BYTES, lnS, r);
      fenceProxy();
      lnSync();
      if (warp == 4 && lane == 0) {
        if (rank == 0) barArrive(aFull + ab);
        else           arriveEvenRel(aFull + ab);
      }
    }
  } else {
    const int rl = tid;
    const uint32_t lane0 = (uint32_t)(warp * 32) << 16;
    const bool T0 = (tid == 0);
    int dseq = 0;

    for (int t = 0; t < mine; ++t) {
      int i0, j0, i1, j1; bool vt0, vt1;
      decodeRuns(t, i0, j0, vt0, i1, j1, vt1);
      const int ir = (RUN_R == 128) ? i0 : ((rl < 64) ? i0 : i1);
      const int jr = (RUN_R == 128) ? (j0 + rl) : (((rl < 64) ? j0 : j1) + (rl & 63));
      const bool vr = (RUN_R == 128) ? vt0 : ((rl < 64) ? vt0 : vt1);
      const bool validReal = vr && (ir < p.n && jr < p.n);
      float m = 0.f;
      if (validReal) {
        m = p.mask ? p.mask[p.T ? ((size_t)jr * (size_t)p.n + (size_t)ir) : ((size_t)ir * (size_t)p.n + (size_t)jr)] : 1.f;
      }

      int abStep = 0;
      for (int g = 0; g < AB_GROUPS; ++g, ++dseq) {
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
            if (lane == 0) {
              if (rank == 0) barArrive(dFree + db);
              else           arriveEvenRelaxed(dFree + db);
            }
          }
          unsigned char* sBuf = sm + L::EPI + (uint32_t)(abStep & 1) * 16384u;
          const int chBase = 64 * g + 16 * c4;

          if constexpr (OUT_F8) {
            uint8_t* sAout = sBuf;
            uint8_t* sBout = sBuf + 2048u;
#pragma unroll
            for (int e = 0; e < 16; ++e) {
              uint16_t abv = 0u;
              if (validReal) {
                const float va = __uint_as_float(vp[2 * e])     * sigmTanh(__uint_as_float(vg[2 * e]))     * m;
                const float vb = __uint_as_float(vp[2 * e + 1]) * sigmTanh(__uint_as_float(vg[2 * e + 1])) * m;
                abv = e4m3x2(va, vb);
              }
              sAout[e * 128 + rl] = (uint8_t)(abv & 0xFFu);
              sBout[e * 128 + rl] = (uint8_t)(abv >> 8);
            }
            epiSync();
            const int chL = tid >> 3;
            const int rOff = (tid & 7) * 16;
            const int sub = (RUN_R == 64) ? (rOff >> 6) : 0;
            const bool vt = sub ? vt1 : vt0;
            const int iOut = sub ? i1 : i0;
            const int jOut = (sub ? j1 : j0) + ((RUN_R == 64) ? (rOff & 63) : rOff);
            if (vt && jOut < p.np) {
              const uint4 va4 = *reinterpret_cast<const uint4*>(sAout + chL * 128 + rOff);
              const uint4 vb4 = *reinterpret_cast<const uint4*>(sBout + chL * 128 + rOff);
              const size_t dstOff = (size_t)(chBase + chL) * p.cs + (size_t)iOut * (size_t)p.np + (size_t)jOut;
              stCs16(reinterpret_cast<uint8_t*>(p.aOut) + dstOff, va4);
              stCs16(reinterpret_cast<uint8_t*>(p.bOut) + dstOff, vb4);
            }
          } else {
            uint16_t* sAout = reinterpret_cast<uint16_t*>(sBuf);
            uint16_t* sBout = reinterpret_cast<uint16_t*>(sBuf + 4096u);
#pragma unroll
            for (int e = 0; e < 16; ++e) {
              uint16_t a16 = 0u, b16 = 0u;
              if (validReal) {
                const float va = __uint_as_float(vp[2 * e])     * sigmTanh(__uint_as_float(vg[2 * e]))     * m;
                const float vb = __uint_as_float(vp[2 * e + 1]) * sigmTanh(__uint_as_float(vg[2 * e + 1])) * m;
                a16 = f2bf1(va); b16 = f2bf1(vb);
              }
              sAout[e * 128 + rl] = a16;
              sBout[e * 128 + rl] = b16;
            }
            epiSync();
            const int chBaseL = tid >> 4;
            const int rOff = (tid & 15) * 8;
            const int sub = (RUN_R == 64) ? (rOff >> 6) : 0;
            const bool vt = sub ? vt1 : vt0;
            const int iOut = sub ? i1 : i0;
            const int jOut = (sub ? j1 : j0) + ((RUN_R == 64) ? (rOff & 63) : rOff);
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

      {
        const int db = dseq & 1;
        const bool anyStore = vt0 || vt1;
        constexpr uint32_t SUB_BYTES = OUT_F8 ? 4096u : 8192u;
        barWait(dFull + db, (dseq >> 1) & 1);
        fenceAfter();
        for (int c = 0; c < 4; ++c) {
          uint32_t x0[32], x1[32];
          ld32(tm + 256u * (uint32_t)db + (uint32_t)(64 * c) + lane0, x0);
          ld32(tm + 256u * (uint32_t)db + (uint32_t)(64 * c + 32) + lane0, x1);
          ldWait();
          if (c == 3) {
            fenceBefore(); __syncwarp();
            if (lane == 0) {
              if (rank == 0) barArrive(dFree + db);
              else           arriveEvenRelaxed(dFree + db);
            }
          }
          if (T0) bulkWaitRead<1>();
          epiSync();
          unsigned char* sT = sm + L::EPI + (uint32_t)(c & 1) * 16384u;
          if constexpr (OUT_F8) {
            const int swRow = (rl >> 1) & 3;
            unsigned char* row = sT + (uint32_t)rl * 64u;
            *reinterpret_cast<uint4*>(row + ((0 ^ swRow) << 4)) = packF8x16(x0, 0);
            *reinterpret_cast<uint4*>(row + ((1 ^ swRow) << 4)) = packF8x16(x0, 16);
            *reinterpret_cast<uint4*>(row + ((2 ^ swRow) << 4)) = packF8x16(x1, 0);
            *reinterpret_cast<uint4*>(row + ((3 ^ swRow) << 4)) = packF8x16(x1, 16);
          } else {
            const int swRow = rl & 7;
            unsigned char* row = sT + (uint32_t)rl * 128u;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              *reinterpret_cast<uint4*>(row + ((j ^ swRow) << 4))       = packF16x8(x0, 8 * j);
              *reinterpret_cast<uint4*>(row + (((j + 4) ^ swRow) << 4)) = packF16x8(x1, 8 * j);
            }
          }
          fenceProxy(); epiSync();
          if (T0) {
            const int col0 = 64 * c;
            if constexpr (RUN_R == 128) {
              if (vt0) { tmaStore3(&p.mapT2, sT, col0, j0, i0); bulkCommit(); }
            } else {
              if (vt0) tmaStore3(&p.mapT2, sT,             col0, j0, i0);
              if (vt1) tmaStore3(&p.mapT2, sT + SUB_BYTES, col0, j1, i1);
              if (anyStore) bulkCommit();
            }
          }
        }
        ++dseq;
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

// =================================================================================================
// 2. ef2TriOut_2CtaK<T2_F8, RUN_R> (C=256, 100%-resident Wout, CenterNorm + TMA epilogue)
// =================================================================================================
struct TriOut256Lay {
  static constexpr uint32_t A_ONE = 65536u;
  static constexpr uint32_t A     = 0u;
  static constexpr uint32_t W0    = A + 2u * A_ONE;
  static constexpr uint32_t PR    = W0 + 65536u;
  static constexpr uint32_t T2    = PR + 16384u;
  static constexpr uint32_t LN    = T2 + 16384u;
  static constexpr uint32_t BAR   = LN + 2048u;
  static constexpr uint32_t BYTES = BAR + 512u;
  static_assert((A & 1023u) == 0u && (W0 & 1023u) == 0u, "1024B align (SW128)");
  static_assert((PR & 511u) == 0u && (T2 & 511u) == 0u, "512B align (SW64)");
  static_assert((LN & 15u) == 0u && (BAR & 7u) == 0u, "LN/BAR align");
  static_assert(BYTES == 231936u && BYTES <= 232448u, "TriOut256Lay size");
};

struct TriOut256Params {
  CUtensorMap mapProd;
  CUtensorMap mapW;
  CUtensorMap mapP;
  CUtensorMap mapT2;
  const float* cnScale;
  const float* cnOffset;
  int L;
};

constexpr int TOUT256_NTHR = 352;

template <bool T2_F8, int RUN_R>
__global__ void __launch_bounds__(352, 1)
ef2TriOut_2CtaK(const __grid_constant__ TriOut256Params p) {
#if LF_TC5EF2TRI_DEV
  static_assert(RUN_R == 64 || RUN_R == 128, "RUN_R");
  using L = TriOut256Lay;
  constexpr int RUNS_PER_CTA = 128 / RUN_R;
  constexpr uint32_t T2_SUB = T2_F8 ? 2048u : 4096u;
  constexpr uint32_t EP_BYTES = T2_F8 ? 12288u : 16384u;

  extern __shared__ __align__(1024) unsigned char sm[];
  uint64_t* bar    = reinterpret_cast<uint64_t*>(sm + L::BAR);
  uint64_t* aRaw   = bar;
  uint64_t* aFull  = aRaw + 2;
  uint64_t* aFree  = aFull + 2;
  uint64_t* dFull  = aFree + 2;
  uint64_t* dFree  = dFull + 2;
  uint64_t* epFull = dFree + 2;
  uint64_t* epFree = epFull + 2;
  uint64_t* wInit  = epFree + 2;
  uint32_t& tmBase = *reinterpret_cast<uint32_t*>(wInit + 1);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rank = blockIdx.x & 1, cid = blockIdx.x >> 1, ncl = gridDim.x >> 1;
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
      barInit(aRaw + i, 1); barInit(aFull + i, 2); barInit(aFree + i, 1);
      barInit(dFull + i, 1); barInit(dFree + i, 8);
      barInit(epFull + i, 1); barInit(epFree + i, 1);
    }
    barInit(wInit, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  float* lnS = reinterpret_cast<float*>(sm + L::LN);
  for (int i = tid; i < 256; i += TOUT256_NTHR) {
    lnS[i]       = p.cnScale[i];
    lnS[256 + i] = p.cnOffset[i];
  }
  fenceBefore(); __syncthreads(); clusterSync(); fenceAfter();

  if (tid == 0) {
    if (rank == 0) barExpect(wInit, 131072u);
    for (int k = 0; k < 4; ++k) tma3_2cta(sm + L::W0 + (uint32_t)k * 16384u, &p.mapW, 64 * k, 128 * rank, 0, wInit);
    if (rank == 0) barWait(wInit, 0);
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
        if (t >= 2) barWait(aFree + ab, ((t - 2) >> 1) & 1);
        barExpect(aRaw + ab, 65536u);
        unsigned char* sA = sm + L::A + (uint32_t)ab * L::A_ONE;
        for (int k = 0; k < 4; ++k) {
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
    if (lane == 0 && rank == 0) {
      constexpr uint32_t ID256 = idesc(256, 256);
      const uint32_t wBase = base + L::W0;
      for (int t = 0; t < mine; ++t) {
        const int ab = t & 1, db = t & 1;
        barWait(aFull + ab, (t >> 1) & 1);
        fenceAfter();
        if (t >= 2) { barWait(dFree + db, ((t - 2) >> 1) & 1); fenceAfter(); }
        const uint32_t dCol = tm + 256u * (uint32_t)db;
        const uint32_t aBase = base + L::A + (uint32_t)ab * L::A_ONE;
        for (int k = 0; k < 4; ++k) {
          const uint32_t xa = aBase + (uint32_t)k * 16384u;
          const uint32_t wa = wBase + (uint32_t)k * 16384u;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            mma2(dCol, sdesc(xa + 32u * j, 16, 1024, SW128), sdesc(wa + 32u * j, 16, 1024, SW128), ID256, k + j > 0);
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
      barWait(aRaw + ab, (t >> 1) & 1);
      centerNormInPlace256<RUN_R>(sm + L::A + (uint32_t)ab * L::A_ONE, lnS, r);
      fenceProxy(); lnSync();
      if (warp == 4 && lane == 0) {
        if (rank == 0) barArrive(aFull + ab);
        else           arriveEvenRel(aFull + ab);
      }
    }
  } else if (warp == 10) {
    if (lane == 0) {
      int epIdx = 0;
      for (int t = 0; t < mine; ++t) {
        int i0, j0, i1, j1; bool vt0, vt1;
        decodeRuns(t, i0, j0, vt0, i1, j1, vt1);
        for (int c32 = 0; c32 < 8; ++c32, ++epIdx) {
          const int es = epIdx & 1;
          if (epIdx >= 2) barWait(epFree + es, ((epIdx - 2) >> 1) & 1);
          barExpect(epFull + es, EP_BYTES);
          unsigned char* sP = sm + L::PR + (uint32_t)es * 8192u;
          unsigned char* sT = sm + L::T2 + (uint32_t)es * 8192u;
          const int col0 = c32 * 32;
          if constexpr (RUN_R == 128) {
            tma3(sP, &p.mapP,  col0, j0, vt0 ? i0 : p.L, epFull + es);
            tma3(sT, &p.mapT2, col0, j0, vt0 ? i0 : p.L, epFull + es);
          } else {
            tma3(sP,          &p.mapP,  col0, j0, vt0 ? i0 : p.L, epFull + es);
            tma3(sP + 4096u,  &p.mapP,  col0, j1, vt1 ? i1 : p.L, epFull + es);
            tma3(sT,          &p.mapT2, col0, j0, vt0 ? i0 : p.L, epFull + es);
            tma3(sT + T2_SUB, &p.mapT2, col0, j1, vt1 ? i1 : p.L, epFull + es);
          }
        }
      }
    }
  } else {
    const int rl = tid;
    const uint32_t lane0 = (uint32_t)(warp * 32) << 16;
    const int swRow = (rl >> 1) & 3;
    const bool T0 = (tid == 0);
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
          if (lane == 0) {
            if (rank == 0) barArrive(dFree + db);
            else           arriveEvenRelaxed(dFree + db);
          }
        }
        const int es = epIdx & 1;
        const int col0 = 32 * c;
        barWait(epFull + es, (epIdx >> 1) & 1);
        unsigned char* sP = sm + L::PR + (uint32_t)es * 8192u;
        const unsigned char* sT = sm + L::T2 + (uint32_t)es * 8192u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t off = (uint32_t)rl * 64u + ((uint32_t)(j ^ swRow) << 4);
          uint4* pp = reinterpret_cast<uint4*>(sP + off);
          const uint4 pw = *pp;
          const uint32_t ps[4] = {pw.x, pw.y, pw.z, pw.w};
          float2 gf[4];
          if constexpr (T2_F8) {
            const uint2 gw = *reinterpret_cast<const uint2*>(sT + (uint32_t)rl * 32u + (uint32_t)j * 8u);
            gf[0] = e4m3x2ToF32((uint16_t)(gw.x & 0xffffu));
            gf[1] = e4m3x2ToF32((uint16_t)(gw.x >> 16));
            gf[2] = e4m3x2ToF32((uint16_t)(gw.y & 0xffffu));
            gf[3] = e4m3x2ToF32((uint16_t)(gw.y >> 16));
          } else {
            const uint4 gw = *reinterpret_cast<const uint4*>(sT + off);
            const uint32_t gs[4] = {gw.x, gw.y, gw.z, gw.w};
#pragma unroll
            for (int e = 0; e < 4; ++e) gf[e] = __half22float2(*reinterpret_cast<const half2*>(&gs[e]));
          }
          uint32_t o[4];
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int ii = 8 * j + 2 * e;
            const float2 pf = bf2f(ps[e]);
            o[e] = f2bf2(pf.x + __uint_as_float(x[ii]) * sigmTanh(gf[e].x),
                         pf.y + __uint_as_float(x[ii + 1]) * sigmTanh(gf[e].y));
          }
          *pp = make_uint4(o[0], o[1], o[2], o[3]);
        }
        fenceProxy(); epiSync();
        if (T0) {
          if constexpr (RUN_R == 128) {
            if (vt0) tmaStore3(&p.mapP, sP, col0, j0, i0);
          } else {
            if (vt0) tmaStore3(&p.mapP, sP,         col0, j0, i0);
            if (vt1) tmaStore3(&p.mapP, sP + 4096u, col0, j1, i1);
          }
          if (anyStore) bulkCommit();
          if (epIdx >= 1) {
            if (anyStore) bulkWaitRead<1>();
            else          bulkWaitRead<0>();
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

inline void ck(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    fprintf(stderr, "tc5ef2tri: %s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
  }
}

template <class Fn>
inline bool setSmem(Fn kern, uint32_t bytes) {
  return cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes) == cudaSuccess;
}

struct RelaxedCaptureGuard {
  cudaStreamCaptureMode prev = cudaStreamCaptureModeRelaxed;
  bool active = false;
  RelaxedCaptureGuard() { active = (cudaThreadExchangeStreamCaptureMode(&prev) == cudaSuccess); }
  ~RelaxedCaptureGuard() { if (active) (void)cudaThreadExchangeStreamCaptureMode(&prev); }
};

template <bool OUT_F8, int RUN_R>
inline void launchTriInT(const TriIn256Params& p, int sms, cudaStream_t stream) {
  constexpr int RUNS_PER_CTA = 128 / RUN_R;
  const int nbt = (p.np + RUN_R - 1) / RUN_R;
  const size_t totalRuns = (size_t)p.np * (size_t)nbt;
  const size_t ctaTiles = (totalRuns + RUNS_PER_CTA - 1) / RUNS_PER_CTA;
  const size_t pairsTot = (ctaTiles + 1) / 2;
  const unsigned clusters = (unsigned)std::min<size_t>(pairsTot, (size_t)(sms / 2));
  if (!clusters) return;

  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(clusters * 2u, 1u, 1u);
  cfg.blockDim = dim3(TRI_IN_NTHR, 1u, 1u);
  cfg.dynamicSmemBytes = TriIn256Lay::BYTES;
  cfg.stream = stream;
  cudaLaunchAttribute la[1];
  la[0].id = cudaLaunchAttributeClusterDimension;
  la[0].val.clusterDim = {2, 1, 1};
  cfg.attrs = la;
  cfg.numAttrs = 1;
  ck(cudaLaunchKernelEx(&cfg, ef2TriIn_2CtaK<OUT_F8, RUN_R>, p), "ef2TriIn_2CtaK");
}

template <bool T2_F8, int RUN_R>
inline void launchTriOutT(const TriOut256Params& p, int sms, cudaStream_t stream) {
  constexpr int RUNS_PER_CTA = 128 / RUN_R;
  const int nbt = (p.L + RUN_R - 1) / RUN_R;
  const size_t totalRuns = (size_t)p.L * (size_t)nbt;
  const size_t ctaTiles = (totalRuns + RUNS_PER_CTA - 1) / RUNS_PER_CTA;
  const size_t pairsTot = (ctaTiles + 1) / 2;
  const unsigned clusters = (unsigned)std::min<size_t>(pairsTot, (size_t)(sms / 2));
  if (!clusters) return;

  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(clusters * 2u, 1u, 1u);
  cfg.blockDim = dim3(TOUT256_NTHR, 1u, 1u);
  cfg.dynamicSmemBytes = TriOut256Lay::BYTES;
  cfg.stream = stream;
  cudaLaunchAttribute la[1];
  la[0].id = cudaLaunchAttributeClusterDimension;
  la[0].val.clusterDim = {2, 1, 1};
  cfg.attrs = la;
  cfg.numAttrs = 1;
  ck(cudaLaunchKernelEx(&cfg, ef2TriOut_2CtaK<T2_F8, RUN_R>, p), "ef2TriOut_2CtaK");
}

}  // namespace

bool ready() {
  static thread_local int cachedDev = -1, cached = -1;
  RelaxedCaptureGuard capGuard;
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) { (void)cudaGetLastError(); return false; }
  if (dev == cachedDev && cached >= 0) return cached == 1;
  constexpr uint32_t REQ_SMEM = TriIn256Lay::BYTES > TriOut256Lay::BYTES ? TriIn256Lay::BYTES : TriOut256Lay::BYTES;
  int on = 0, maj = 0, min = 0, sms = 0, optin = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
      cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
      cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess &&
      maj == 10 && min == 0 && sms >= 2 && optin >= (int)REQ_SMEM) {
    cudaFuncAttributes a{};
    if (cudaFuncGetAttributes(&a, tc5ef2triProbeK) == cudaSuccess && a.maxThreadsPerBlock == 32) {
      bool ok = true;
      ok = ok && setSmem(ef2TriIn_2CtaK<true, 64>,   TriIn256Lay::BYTES);
      ok = ok && setSmem(ef2TriIn_2CtaK<true, 128>,  TriIn256Lay::BYTES);
      ok = ok && setSmem(ef2TriIn_2CtaK<false, 64>,  TriIn256Lay::BYTES);
      ok = ok && setSmem(ef2TriIn_2CtaK<false, 128>, TriIn256Lay::BYTES);
      ok = ok && setSmem(ef2TriOut_2CtaK<true, 64>,   TriOut256Lay::BYTES);
      ok = ok && setSmem(ef2TriOut_2CtaK<true, 128>,  TriOut256Lay::BYTES);
      ok = ok && setSmem(ef2TriOut_2CtaK<false, 64>,  TriOut256Lay::BYTES);
      ok = ok && setSmem(ef2TriOut_2CtaK<false, 128>, TriOut256Lay::BYTES);
      if (ok) on = 1;
    }
  }
  if (on != 1) (void)cudaGetLastError();
  cachedDev = dev;
  cached = on;
  return on == 1;
}

void packTriInWLaunch(const half* wp, const half* wgate, const half* wl, half* out, cudaStream_t stream) {
  if (!wp || !wgate || !wl || !out) return;
  constexpr unsigned GRID = (5u * 256u * 256u) / 256u;
  packTriInW256K<<<GRID, 256, 0, stream>>>(wp, wgate, wl, out);
  ck(cudaGetLastError(), "packTriInW256K");
}

void packWoutLaunch(const half* wout, half* out, cudaStream_t stream) {
  if (!wout || !out) return;
  constexpr unsigned GRID = (256u * 256u) / 256u;
  packWout256K<<<GRID, 256, 0, stream>>>(wout, out);
  ck(cudaGetLastError(), "packWout256K");
}

bool triInLaunch(bool outF8, bool useR64,
                 const CUtensorMap& mapP, const CUtensorMap& mapW, const CUtensorMap& mapT2,
                 const float* mask, const float* lnScale, const float* lnOffset,
                 void* aOut, void* bOut, size_t cs, int n, int np, int T, int sms, cudaStream_t stream) {
  if (!lnScale || !lnOffset || !aOut || !bOut || n <= 0 || np < n || np > (INT_MAX / 2) || sms < 2) return false;
  if (outF8 ? ((np & 15) != 0 || (cs & 15u) != 0) : ((np & 7) != 0 || (cs & 7u) != 0)) return false;
  if (cs < (size_t)np * (size_t)np || (((uintptr_t)aOut | (uintptr_t)bOut) & 15u) != 0) return false;
  TriIn256Params p{mapP, mapW, mapT2, mask, lnScale, lnOffset, aOut, bOut, cs, n, np, T ? 1 : 0};
  if (outF8) {
    if (useR64) launchTriInT<true, 64>(p, sms, stream);
    else        launchTriInT<true, 128>(p, sms, stream);
  } else {
    if (useR64) launchTriInT<false, 64>(p, sms, stream);
    else        launchTriInT<false, 128>(p, sms, stream);
  }
  return true;
}

bool triOutLaunch(bool t2F8, bool useR64,
                  const CUtensorMap& mapProd, const CUtensorMap& mapW,
                  const CUtensorMap& mapP, const CUtensorMap& mapT2,
                  const float* cnScale, const float* cnOffset,
                  int L, int sms, cudaStream_t stream) {
  if (!cnScale || !cnOffset || L <= 0 || L > (INT_MAX / 2) || sms < 2) return false;
  TriOut256Params p{mapProd, mapW, mapP, mapT2, cnScale, cnOffset, L};
  if (t2F8) {
    if (useR64) launchTriOutT<true, 64>(p, sms, stream);
    else        launchTriOutT<true, 128>(p, sms, stream);
  } else {
    if (useR64) launchTriOutT<false, 64>(p, sms, stream);
    else        launchTriOutT<false, 128>(p, sms, stream);
  }
  return true;
}

}  // namespace tc5ef2tri
#endif  // LF_TC5_EF2_TRI
