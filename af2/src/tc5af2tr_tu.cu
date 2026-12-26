// tc5af2tr_tu.cu - Standalone B200 (sm_100a) exact-16-bit tcgen05 cta_group::2 AlphaFold 2 transitions.
//   1. af2MsaUp256Tc2K:   C=256 -> I=1024 fused CZ-safe FP32 LayerNorm (or emitted BF16) + FP16 tcgen05
//                         cta_group::2 + UTMALDG.3D.2CTA W1 + NaN-safe ReLU + b1 -> BF16 H (SW64 TMA store).
//   2. af2Pair1PBothResK: C=128 -> I=512 -> C=128 1-pass 0-scratch cta_group::2 with BOTH W1 (64 KB) and
//                         W2 (64 KB) 100%-resident in SMEM, CZ-safe QuadLn128, NaN-safe ReLU, +b2+X in-place.
#include "tc5af2tr.h"
#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>

#if LF_TC5_AF2_TRANS

#if defined(__CUDA_ARCH__) && defined(__CUDA_ARCH_FEAT_SM100_ALL)
#define LF_TC5_AF2TR_DEV 1
#else
#define LF_TC5_AF2TR_DEV 0
#endif

namespace tc5af2tr {
namespace {

using B16  = __nv_bfloat16;
using B162 = __nv_bfloat162;

inline void ck(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    std::fprintf(stderr, "tc5af2tr %s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
  }
}

// Capture-safe capability probe: maxThreadsPerBlock==32 only when sm_100a cubin is present.
__global__
#if LF_TC5_AF2TR_DEV
__launch_bounds__(32)
#endif
void tc5af2trProbeK() {}

// Exact lossless FP16 weight packers (zero pointer-aliasing qualifiers, 0 B spills).
// W1 MSA: [256, 1024] -> [1024, 256] (K-major).
__global__ void packW1Msa256K(const half* w1, half* out) {
  const size_t e = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
  if (e >= 262144u) return;
  const size_t n = e >> 8;
  const size_t k = e & 255u;
  out[e] = w1[k * 1024u + n];
}

// W1 Pair: [128, 512] -> [512, 128] (viewed by TMA as [2 chunks][256 cols][128 K]).
__global__ void packW1Pair128K(const half* w1, half* out) {
  const size_t e = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
  if (e >= 65536u) return;
  const size_t n = e >> 7;
  const size_t k = e & 127u;
  out[e] = w1[k * 512u + n];
}

// W2 Pair: [512, 128] -> [4 chunks][128 out][128 K].
__global__ void packW2Pair128K(const half* w2, half* out) {
  const size_t e = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
  if (e >= 65536u) return;
  const size_t g   = e >> 14;
  const size_t rem = e & 16383u;
  const size_t o   = rem >> 7;
  const size_t k   = rem & 127u;
  out[e] = w2[(128u * g + k) * 128u + o];
}

#if LF_TC5_AF2TR_DEV
constexpr int C256 = 256;
constexpr int C128 = 128;
constexpr int TM   = 128;
constexpr uint32_t SW128 = 2u;

__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ float2 bf2f(uint32_t w) {
  return __bfloat1622float2(*reinterpret_cast<const B162*>(&w));
}
__device__ __forceinline__ uint32_t f2bf2(float lo, float hi) {
  const B162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&v);
}
__device__ __forceinline__ uint32_t f16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
// KITE NaN-safe ReLU: strictly propagates NaN (lowers to F2FP.RELU with FMNMX=0).
__device__ __forceinline__ float reluSafe(float v) { return (v <= 0.f) ? 0.f : v; }

__device__ __forceinline__ constexpr uint32_t idesc(int M, int N) {
  return (1u << 4) | ((uint32_t)(N >> 3) << 17) | ((uint32_t)(M >> 4) << 24);
}
__device__ __forceinline__ uint64_t sdesc(uint32_t addr, uint32_t lbo, uint32_t sbo, uint32_t layout = 0) {
  return ((uint64_t)(addr >> 4) & 0x3fff) | ((uint64_t)((lbo >> 4) & 0x3fff) << 16) |
         ((uint64_t)((sbo >> 4) & 0x3fff) << 32) | (1ull << 46) | ((uint64_t)layout << 61);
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
__device__ __forceinline__ void barWaitLocal(uint64_t* m, uint32_t parity) {
  asm volatile("{\n\t.reg .pred p;\n\tW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2;\n\t@!p bra W;\n\t}\n"
               :: "r"(su(m)), "r"(parity), "r"(0x989680u) : "memory");
}
__device__ __forceinline__ void barWaitCluster(uint64_t* m, uint32_t parity) {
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
__device__ __forceinline__ void mma2F16(uint32_t d, uint64_t a, uint64_t b, uint32_t id, bool acc) {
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

// CZ #8089048835 overflow-proof exact power-of-two FP32 LN in-place (C=256, BF16 -> FP16, 0 __shfl).
// Pre-scales mean by INV_C = 2^-8 and variance deltas by VSCALE = 2^-4 (VSCALE^2 = 2^-8 = 1/256):
// zero mantissa rounding on normal FP32, finite & accurate through uniform 3.38e38, ±1.8e19 all-channel,
// and ±1e20 single-channel spikes. When !doLn, converts pre-emitted BF16 LN to FP16 in 1 pass.
__device__ __forceinline__ void lnInPlace256(unsigned char* sA, const float* lnS, int r, bool doLn) {
  const int rSw = r & 7;
  if (!doLn) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      unsigned char* slab = sA + (uint32_t)k * 16384u + (uint32_t)r * 128u;
#pragma unroll 2
      for (int c8 = 0; c8 < 8; ++c8) {
        uint4* ptr = reinterpret_cast<uint4*>(slab + ((c8 ^ rSw) << 4));
        const uint4 w = *ptr;
        const float2 f0 = bf2f(w.x), f1 = bf2f(w.y), f2 = bf2f(w.z), f3 = bf2f(w.w);
        *ptr = make_uint4(f16x2(f0.x, f0.y), f16x2(f1.x, f1.y), f16x2(f2.x, f2.y), f16x2(f3.x, f3.y));
      }
    }
    return;
  }
  constexpr float INV_C  = 1.f / 256.f;  // 2^-8 exact
  constexpr float VSCALE = 0.0625f;      // 2^-4 exact (VSCALE^2 = 1/256)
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
      const float4 of0 = *reinterpret_cast<const float4*>(lnS + C256 + ch0);
      const float4 of1 = *reinterpret_cast<const float4*>(lnS + C256 + ch0 + 4);
      const float2 f0 = bf2f(w.x), f1 = bf2f(w.y), f2 = bf2f(w.z), f3 = bf2f(w.w);
      const uint32_t o0 = f16x2((f0.x - mean) * inv * sc0.x + of0.x, (f0.y - mean) * inv * sc0.y + of0.y);
      const uint32_t o1 = f16x2((f1.x - mean) * inv * sc0.z + of0.z, (f1.y - mean) * inv * sc0.w + of0.w);
      const uint32_t o2 = f16x2((f2.x - mean) * inv * sc1.x + of1.x, (f2.y - mean) * inv * sc1.y + of1.y);
      const uint32_t o3 = f16x2((f3.x - mean) * inv * sc1.z + of1.z, (f3.y - mean) * inv * sc1.w + of1.w);
      *ptr = make_uint4(o0, o1, o2, o3);
    }
  }
}

// CZ #8089048835 overflow-proof exact power-of-two 1-pass QuadLn for C=128.
// Pre-scales mean by INV_C = 2^-7 and variance deltas by VSCALE = 2^-4 (fmaf(qd, 2.f, 1e-5f)).
struct QuadLn128 {
  float sc[32], of[32];
  __device__ __forceinline__ void init(const float* lnS, int lane) {
    const int q = lane & 3;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float4 s0 = *reinterpret_cast<const float4*>(lnS + q * 32 + 8 * j);
      const float4 s1 = *reinterpret_cast<const float4*>(lnS + q * 32 + 8 * j + 4);
      const float4 o0 = *reinterpret_cast<const float4*>(lnS + C128 + q * 32 + 8 * j);
      const float4 o1 = *reinterpret_cast<const float4*>(lnS + C128 + q * 32 + 8 * j + 4);
      sc[8 * j + 0] = s0.x; sc[8 * j + 1] = s0.y; sc[8 * j + 2] = s0.z; sc[8 * j + 3] = s0.w;
      sc[8 * j + 4] = s1.x; sc[8 * j + 5] = s1.y; sc[8 * j + 6] = s1.z; sc[8 * j + 7] = s1.w;
      of[8 * j + 0] = o0.x; of[8 * j + 1] = o0.y; of[8 * j + 2] = o0.z; of[8 * j + 3] = o0.w;
      of[8 * j + 4] = o1.x; of[8 * j + 5] = o1.y; of[8 * j + 6] = o1.z; of[8 * j + 7] = o1.w;
    }
  }
  __device__ __forceinline__ void run(unsigned char* R, int w, int lane) const {
    constexpr float INV_C  = 1.f / 128.f;  // 2^-7 exact
    constexpr float VSCALE = 0.0625f;      // 2^-4 exact (2 * VSCALE^2 = 1/128)
    const int q = lane & 3, lrow = lane >> 2;
    for (int r = w * 8 + lrow; r < TM; r += 32) {
      const int rSw = r & 7;
      float v[32], s = 0.f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int col8 = 4 * q + j;
        const uint4 u = *reinterpret_cast<const uint4*>(
            R + (uint32_t)(col8 >> 3) * 16384u + (uint32_t)r * 128u + (((uint32_t)(col8 & 7) ^ (uint32_t)rSw) << 4));
        const uint32_t us[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 f = bf2f(us[e]);
          v[8 * j + 2 * e]     = f.x;
          v[8 * j + 2 * e + 1] = f.y;
          s = fmaf(f.x, INV_C, fmaf(f.y, INV_C, s));
        }
      }
      s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
      s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
      const float mean = s;
      float qd = 0.f;
#pragma unroll
      for (int i = 0; i < 32; ++i) {
        const float ds = (v[i] - mean) * VSCALE;
        qd = fmaf(ds, ds, qd);
      }
      qd += __shfl_xor_sync(0xFFFFFFFFu, qd, 1);
      qd += __shfl_xor_sync(0xFFFFFFFFu, qd, 2);
      const float inv = rsqrtf(fmaf(qd, 2.f, 1e-5f));
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        uint32_t ws[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int i = 8 * j + 2 * e;
          ws[e] = f16x2((v[i] - mean) * inv * sc[i] + of[i], (v[i + 1] - mean) * inv * sc[i + 1] + of[i + 1]);
        }
        const int col8 = 4 * q + j;
        *reinterpret_cast<uint4*>(
            R + (uint32_t)(col8 >> 3) * 16384u + (uint32_t)r * 128u + (((uint32_t)(col8 & 7) ^ (uint32_t)rSw) << 4)) =
            make_uint4(ws[0], ws[1], ws[2], ws[3]);
      }
    }
  }
};
#endif

// =================================================================================================
// KERNEL 1: cf-af2 MSA TRANSITION UP-PASS (C=256 -> I=1024, ReLU+b1 -> BF16 H in L2)
// =================================================================================================
struct Af2MsaUpLay {
  static constexpr int SA = 2, NW = 4;
  static constexpr uint32_t A_ONE = 65536u;           // 128 rows x 256 BF16/FP16
  static constexpr uint32_t A     = 0u;               // 128 KB (SA=2)
  static constexpr uint32_t W1    = A + SA * A_ONE;   // 64 KB (NW=4 stages x 16 KB UTMALDG.3D.2CTA)
  static constexpr uint32_t OUT   = W1 + NW * 16384u; // 16 KB (2 x 8 KB SW64: 32 cols x 128 rows)
  static constexpr uint32_t LN    = OUT + 16384u;     // 2 KB
  static constexpr uint32_t BAR   = LN + 2048u;       // 1 KB
  static constexpr uint32_t BYTES = BAR + 1024u;      // 216,064 B <= 232,448 B
  static_assert((A & 1023u) == 0u && (W1 & 1023u) == 0u && (OUT & 1023u) == 0u, "align");
  static_assert(BYTES <= 232448u, "Af2MsaUpLay");
};

struct Af2MsaUpParams {
  CUtensorMap mapX;   // X or emitted BF16 [rows, 256] (SW128)
  CUtensorMap mapW1;  // W1 packed [1024, 256] FP16 (SW128)
  CUtensorMap mapH;   // H [rows, 1024] BF16 (SW64)
  const float* lnScale;
  const float* lnOffset;
  const float* b1;
  int rows, doLn;
};

__global__ void __launch_bounds__(320, 1)
af2MsaUp256Tc2K(const __grid_constant__ Af2MsaUpParams p) {
#if LF_TC5_AF2TR_DEV
  using L = Af2MsaUpLay;
  constexpr int SA = L::SA, NW = L::NW;
  extern __shared__ __align__(1024) unsigned char sm[];
  uint64_t* bar    = reinterpret_cast<uint64_t*>(sm + L::BAR);
  uint64_t* aRaw   = bar;             // [2] CTA-local
  uint64_t* aFull  = aRaw + SA;       // [2] count 2
  uint64_t* aFree  = aFull + SA;      // [2] cluster
  uint64_t* wFull  = aFree + SA;      // [4] 2CTA TMA on rank0
  uint64_t* wFree  = wFull + NW;      // [4] cluster
  uint64_t* dFull  = wFree + NW;      // [2] cluster
  uint64_t* dFree  = dFull + 2;       // [2] count 8 (relaxed)
  uint32_t& tmBase = *reinterpret_cast<uint32_t*>(dFree + 2);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rank = blockIdx.x & 1, cid = blockIdx.x >> 1, ncl = gridDim.x >> 1;
  const int tilesTot = (p.rows + 255) >> 8;
  const int mine = (tilesTot > cid) ? ((tilesTot - cid + ncl - 1) / ncl) : 0;

  if (warp == 9) {
    asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(su(&tmBase)));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;");
  }
  if (tid == 0) {
    for (int i = 0; i < SA; ++i) { barInit(aRaw + i, 1); barInit(aFull + i, 2); barInit(aFree + i, 1); }
    for (int i = 0; i < NW; ++i) { barInit(wFull + i, 1); barInit(wFree + i, 1); }
    for (int i = 0; i < 2; ++i)  { barInit(dFull + i, 1); barInit(dFree + i, 8); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  float* lnS = reinterpret_cast<float*>(sm + L::LN);
  if (p.doLn) {
    for (int i = tid; i < C256; i += 320) { lnS[i] = p.lnScale[i]; lnS[C256 + i] = p.lnOffset[i]; }
  }
  fenceProxy(); fenceBefore(); __syncthreads(); clusterSync(); fenceAfter();

  const uint32_t tm = tmBase, base = su(sm);

  if (warp == 8) {
    if (lane == 0) {
      int wseq = 0;
      auto loadA = [&](int t) {
        const int ab = t & 1;
        if (t >= 2) barWaitCluster(aFree + ab, ((t - 2) >> 1) & 1);
        const int row0 = (cid + t * ncl) * 256 + 128 * rank;
        barExpect(aRaw + ab, L::A_ONE);
        unsigned char* sA = sm + L::A + (uint32_t)ab * L::A_ONE;
        for (int k = 0; k < 4; ++k) tma3(sA + (uint32_t)k * 16384u, &p.mapX, 64 * k, row0, 0, aRaw + ab);
      };
      if (mine > 0) loadA(0);
      for (int t = 0; t < mine; ++t) {
        if (t + 1 < mine) loadA(t + 1);
        for (int g = 0; g < 4; ++g) {
          for (int k = 0; k < 4; ++k, ++wseq) {
            const int ws = wseq & 3;
            if (wseq >= NW) barWaitCluster(wFree + ws, ((wseq - NW) >> 2) & 1);
            if (rank == 0) barExpect(wFull + ws, 32768u);
            tma3_2cta(sm + L::W1 + (uint32_t)ws * 16384u, &p.mapW1, 64 * k, 256 * g + 128 * rank, 0, wFull + ws);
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
        barWaitCluster(aFull + ab, (t >> 1) & 1);
        const uint32_t aBase = base + L::A + (uint32_t)ab * L::A_ONE;
        for (int g = 0; g < 4; ++g, ++dseq) {
          const int db = dseq & 1;
          if (dseq >= 2) { barWaitCluster(dFree + db, ((dseq - 2) >> 1) & 1); fenceAfter(); }
          const uint32_t dCol = tm + 256u * (uint32_t)db;
          for (int k = 0; k < 4; ++k, ++wseq) {
            const int ws = wseq & 3;
            barWaitCluster(wFull + ws, (wseq >> 2) & 1);
            fenceAfter();
            const uint32_t xa = aBase + (uint32_t)k * 16384u;
            const uint32_t wa = base + L::W1 + (uint32_t)ws * 16384u;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              mma2F16(dCol, sdesc(xa + 32u * q, 16, 1024, SW128), sdesc(wa + 32u * q, 16, 1024, SW128), ID256, (k + q) > 0);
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
      const int ab = t & 1;
      barWaitLocal(aRaw + ab, (t >> 1) & 1);
      lnInPlace256(sm + L::A + (uint32_t)ab * L::A_ONE, lnS, r, p.doLn != 0);
      fenceProxy(); lnSync();
      if (warp == 4 && lane == 0) {
        if (rank == 0) barArrive(aFull + ab);
        else arriveEvenRel(aFull + ab);
      }
    }
  } else {
    const int rl = tid;
    const int swRow = (rl >> 1) & 3;
    const uint32_t lane0 = (uint32_t)(warp * 32) << 16;
    const bool T0 = (tid == 0);
    int dseq = 0, outStep = 0;
    for (int t = 0; t < mine; ++t) {
      const int row0 = (cid + t * ncl) * 256 + 128 * rank;
      for (int g = 0; g < 4; ++g, ++dseq) {
        const int db = dseq & 1;
        barWaitCluster(dFull + db, (dseq >> 1) & 1);
        fenceAfter();
        for (int c8 = 0; c8 < 8; ++c8, ++outStep) {
          uint32_t v[32];
          ld32(tm + 256u * (uint32_t)db + (uint32_t)(32 * c8) + lane0, v);
          ldWait();
          if (c8 == 7) {
            fenceBefore(); __syncwarp();
            if (lane == 0) {
              if (rank == 0) barArrive(dFree + db);
              else arriveEvenRelaxed(dFree + db);
            }
          }
          if (row0 >= p.rows) continue;      // a padding tile stores nothing: its buffer may still be on its way out
          const int col0 = 256 * g + 32 * c8;
          uint32_t o[16];
#pragma unroll
          for (int e = 0; e < 16; ++e) {
            const float2 bb = __ldg(reinterpret_cast<const float2*>(p.b1 + col0 + 2 * e));
            const float y0 = reluSafe(__uint_as_float(v[2 * e])     + bb.x);
            const float y1 = reluSafe(__uint_as_float(v[2 * e + 1]) + bb.y);
            o[e] = f2bf2(y0, y1);
          }
          const int slot = outStep & 1;
          if (T0) bulkWaitRead<1>();
          epiSync();
          unsigned char* sO = sm + L::OUT + (uint32_t)slot * 8192u + (uint32_t)rl * 64u;
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            *reinterpret_cast<uint4*>(sO + ((u ^ swRow) << 4)) =
                make_uint4(o[4 * u], o[4 * u + 1], o[4 * u + 2], o[4 * u + 3]);
          }
          fenceProxy(); epiSync();
          if (T0) {
            if (row0 < p.rows) {
              tmaStore3(&p.mapH, sm + L::OUT + (uint32_t)slot * 8192u, col0, row0, 0);
              bulkCommit();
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
// KERNEL 2: cf-af2 PAIR TRANSITION 1-PASS 0-SCRATCH (C=128, I=512, W1 & W2 100%-RESIDENT IN SMEM)
// =================================================================================================
struct Af2PairBothResLay {
  static constexpr uint32_t W1    = 0u;              // 64 KB (2 chunks x 32 KB: ALL 512 cols)
  static constexpr uint32_t W2    = W1 + 65536u;     // 64 KB (4 chunks x 16 KB: ALL 512 K)
  static constexpr uint32_t A     = W2 + 65536u;     // 64 KB (2 x 32 KB)
  static constexpr uint32_t H     = A + 65536u;      // 32 KB (128 hidden cols / 1-pass 128-col OUT)
  static constexpr uint32_t LN    = H + 32768u;      // 1 KB
  static constexpr uint32_t B2    = LN + 1024u;      // 512 B
  static constexpr uint32_t BAR   = B2 + 512u;       // 512 B
  static constexpr uint32_t BYTES = BAR + 512u;      // 231,424 B <= 232,448 B
  static_assert((W1 & 1023u) == 0u && (W2 & 1023u) == 0u && (A & 1023u) == 0u && (H & 1023u) == 0u, "align");
  static_assert(BYTES <= 232448u, "Af2PairBothResLay");
};

struct Af2Pair1PParams {
  CUtensorMap mapX;
  CUtensorMap mapW1;  // [2 chunks][256 cols][128 K] FP16
  CUtensorMap mapW2;  // [4 chunks][128 out][128 K] FP16
  B16* x;
  const float* lnScale;
  const float* lnOffset;
  const float* b1;
  const float* b2;
  int rows;
};

__global__ void __launch_bounds__(320, 1)
af2Pair1PBothResK(const __grid_constant__ Af2Pair1PParams p) {
#if LF_TC5_AF2TR_DEV
  using L = Af2PairBothResLay;
  extern __shared__ __align__(1024) unsigned char sm[];
  uint64_t* bar    = reinterpret_cast<uint64_t*>(sm + L::BAR);
  uint64_t* aRaw   = bar;            // [2] CTA-local
  uint64_t* aFull  = aRaw + 2;       // [2] count 2
  uint64_t* aFree  = aFull + 2;      // [2] cluster
  uint64_t* d1Full = aFree + 2;      // [1] cluster
  uint64_t* d1Free = d1Full + 1;     // [1] count 8 (relaxed)
  uint64_t* hFull  = d1Free + 1;     // [1] count 2
  uint64_t* hFree  = hFull + 1;      // [1] cluster
  uint64_t* d2Full = hFree + 1;      // [2] cluster
  uint64_t* d2Free = d2Full + 2;     // [2] count 8 (relaxed)
  uint64_t* wInit  = d2Free + 2;     // [1] CTA-local
  uint32_t& tmBase = *reinterpret_cast<uint32_t*>(wInit + 1);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rank = blockIdx.x & 1, cid = blockIdx.x >> 1, ncl = gridDim.x >> 1;
  const int tilesTot = (p.rows + 255) >> 8;
  const int mine = (tilesTot > cid) ? ((tilesTot - cid + ncl - 1) / ncl) : 0;

  if (warp == 9) {
    asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(su(&tmBase)));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;");
  }
  if (tid == 0) {
    for (int i = 0; i < 2; ++i) {
      barInit(aRaw + i, 1); barInit(aFull + i, 2); barInit(aFree + i, 1);
      barInit(d2Full + i, 1); barInit(d2Free + i, 8);
    }
    barInit(d1Full, 1); barInit(d1Free, 8);
    barInit(hFull, 2);  barInit(hFree, 1);
    barInit(wInit, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  float* lnS = reinterpret_cast<float*>(sm + L::LN);
  float* b2s = reinterpret_cast<float*>(sm + L::B2);
  for (int i = tid; i < C128; i += 320) { lnS[i] = p.lnScale[i]; lnS[C128 + i] = p.lnOffset[i]; b2s[i] = p.b2[i]; }
  __syncthreads();
  if (tid == 0) {
    barExpect(wInit, 131072u);
    for (int g = 0; g < 2; ++g) {
      unsigned char* d1 = sm + L::W1 + (uint32_t)g * 32768u;
      tma3(d1,          &p.mapW1, 0,  128 * rank, g, wInit);
      tma3(d1 + 16384u, &p.mapW1, 64, 128 * rank, g, wInit);
    }
    for (int g = 0; g < 4; ++g) {
      unsigned char* d2 = sm + L::W2 + (uint32_t)g * 16384u;
      tma3(d2,         &p.mapW2, 0,  64 * rank, g, wInit);
      tma3(d2 + 8192u, &p.mapW2, 64, 64 * rank, g, wInit);
    }
    barWaitLocal(wInit, 0);
  }
  fenceProxy(); fenceBefore(); __syncthreads(); clusterSync(); fenceAfter();

  const uint32_t tm = tmBase, base = su(sm);

  if (warp == 8) {
    if (lane == 0) {
      for (int t = 0; t < mine; ++t) {
        const int ab = t & 1;
        if (t >= 2) barWaitCluster(aFree + ab, ((t - 2) >> 1) & 1);
        const int row0 = (cid + t * ncl) * 256 + 128 * rank;
        barExpect(aRaw + ab, 32768u);
        unsigned char* sA = sm + L::A + (uint32_t)ab * 32768u;
        tma3(sA,          &p.mapX, 0,  row0, 0, aRaw + ab);
        tma3(sA + 16384u, &p.mapX, 64, row0, 0, aRaw + ab);
      }
    }
  } else if (warp == 9) {
    if (lane == 0 && rank == 0) {
      constexpr uint32_t ID256 = idesc(256, 256), ID128 = idesc(256, 128);
      int g1seq = 0, hseq = 0;
      for (int t = 0; t < mine; ++t) {
        const int ab = t & 1, db = t & 1;
        barWaitCluster(aFull + ab, (t >> 1) & 1);
        fenceAfter();
        const uint32_t aBase = base + L::A + (uint32_t)ab * 32768u;
        const uint32_t d2Col = tm + 256u + 128u * (uint32_t)db;
        auto issueG1 = [&](int g) {
          if (g1seq > 0) { barWaitCluster(d1Free, (g1seq - 1) & 1); fenceAfter(); }
          const uint32_t w1Base = base + L::W1 + (uint32_t)g * 32768u;
#pragma unroll
          for (int q = 0; q < 8; ++q) {
            mma2F16(tm, sdesc(aBase + (q >> 2) * 16384u + (q & 3) * 32u, 16, 1024, SW128),
                    sdesc(w1Base + (q >> 2) * 16384u + (q & 3) * 32u, 16, 1024, SW128), ID256, q > 0);
          }
          commit2(d1Full);
          ++g1seq;
        };
        auto issueG2 = [&](int c128) {
          barWaitCluster(hFull, hseq & 1);
          if (c128 == 0 && t >= 2) barWaitCluster(d2Free + db, ((t - 2) >> 1) & 1);
          fenceAfter();
          const uint32_t w2Base = base + L::W2 + (uint32_t)c128 * 16384u;
#pragma unroll
          for (int q = 0; q < 8; ++q) {
            mma2F16(d2Col, sdesc(base + L::H + (q >> 2) * 16384u + (q & 3) * 32u, 16, 1024, SW128),
                    sdesc(w2Base + (q >> 2) * 8192u + (q & 3) * 32u, 16, 1024, SW128), ID128, (c128 > 0) || (q > 0));
          }
          commit2(hFree);
          ++hseq;
        };
        issueG1(0);
        issueG2(0);
        issueG1(1);
        commit2(aFree + ab);
        issueG2(1);
        issueG2(2);
        issueG2(3);
        commit2(d2Full + db);
      }
    }
  } else if (warp >= 4 && warp <= 7) {
    QuadLn128 ln;
    ln.init(lnS, lane);
    const int lnw = warp - 4;
    for (int t = 0; t < mine; ++t) {
      const int ab = t & 1;
      barWaitLocal(aRaw + ab, (t >> 1) & 1);
      ln.run(sm + L::A + (uint32_t)ab * 32768u, lnw, lane);
      fenceProxy(); lnSync();
      if (warp == 4 && lane == 0) {
        if (rank == 0) barArrive(aFull + ab);
        else arriveEvenRel(aFull + ab);
      }
    }
  } else {
    const int rl = tid;
    const uint32_t lane0 = (uint32_t)(warp * 32) << 16;
    const int rSw = rl & 7;
    const bool T0 = (tid == 0);
    int g1seq = 0, hseq = 0;
    unsigned char* Hs = sm + L::H;
    for (int t = 0; t < mine; ++t) {
      const int db = t & 1;
      const int row0 = (cid + t * ncl) * 256 + 128 * rank;
      const int row  = row0 + rl;
      for (int g = 0; g < 2; ++g, ++g1seq) {
        barWaitCluster(d1Full, g1seq & 1);
        fenceAfter();
        for (int half = 0; half < 2; ++half, ++hseq) {
          if (hseq > 0) barWaitCluster(hFree, (hseq - 1) & 1);
          for (int c4 = 0; c4 < 4; ++c4) {
            uint32_t v[32];
            ld32(tm + lane0 + (uint32_t)(half * 128 + 32 * c4), v);
            ldWait();
            if (half == 1 && c4 == 3) {
              fenceBefore(); __syncwarp();
              if (lane == 0) {
                if (rank == 0) barArrive(d1Free);
                else arriveEvenRelaxed(d1Free);
              }
            }
            const int col0 = 256 * g + 128 * half + 32 * c4;
            uint32_t w[16];
#pragma unroll
            for (int e = 0; e < 16; ++e) {
              const float2 bb = __ldg(reinterpret_cast<const float2*>(p.b1 + col0 + 2 * e));
              w[e] = f16x2(reluSafe(__uint_as_float(v[2 * e]) + bb.x), reluSafe(__uint_as_float(v[2 * e + 1]) + bb.y));
            }
            unsigned char* dstSlab = Hs + (uint32_t)(c4 >> 1) * 16384u + (uint32_t)rl * 128u;
            const int jBase = (c4 & 1) * 4;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              *reinterpret_cast<uint4*>(dstSlab + ((uint32_t)((jBase + j) ^ rSw) << 4)) =
                  make_uint4(w[4 * j], w[4 * j + 1], w[4 * j + 2], w[4 * j + 3]);
            }
          }
          fenceProxy(); epiSync();
          if (T0) {
            if (rank == 0) barArrive(hFull);
            else arriveEvenRel(hFull);
          }
        }
      }
      barWaitCluster(d2Full + db, (t >> 1) & 1);
      fenceAfter();
      for (int c4 = 0; c4 < 4; ++c4) {
        uint32_t ov[32];
        ld32(tm + 256u + 128u * (uint32_t)db + lane0 + (uint32_t)(32 * c4), ov);
        ldWait();
        if (c4 == 3) {
          fenceBefore(); __syncwarp();
          if (lane == 0) {
            if (rank == 0) barArrive(d2Free + db);
            else arriveEvenRelaxed(d2Free + db);
          }
        }
        const int col0 = 32 * c4;
        uint4 xr[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          xr[j] = (row < p.rows) ? *reinterpret_cast<const uint4*>(p.x + (size_t)row * C128 + col0 + 8 * j)
                                 : make_uint4(0, 0, 0, 0);
        }
        uint32_t w[16];
#pragma unroll
        for (int e = 0; e < 16; ++e) {
          const uint32_t u = (e & 3) == 0 ? xr[e >> 2].x : ((e & 3) == 1 ? xr[e >> 2].y : ((e & 3) == 2 ? xr[e >> 2].z : xr[e >> 2].w));
          const float2 xv = bf2f(u);
          const float2 bb = *reinterpret_cast<const float2*>(b2s + col0 + 2 * e);
          w[e] = f2bf2(xv.x + (__uint_as_float(ov[2 * e]) + bb.x), xv.y + (__uint_as_float(ov[2 * e + 1]) + bb.y));   // (the order of the kernels it replaces)
        }
        unsigned char* dstSlab = Hs + (uint32_t)(c4 >> 1) * 16384u + (uint32_t)rl * 128u;
        const int jBase = (c4 & 1) * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          *reinterpret_cast<uint4*>(dstSlab + ((uint32_t)((jBase + j) ^ rSw) << 4)) =
              make_uint4(w[4 * j], w[4 * j + 1], w[4 * j + 2], w[4 * j + 3]);
        }
      }
      fenceProxy(); epiSync();
      if (T0) {
        if (row0 < p.rows) {
          tmaStore3(&p.mapX, Hs,          0,  row0, 0);
          tmaStore3(&p.mapX, Hs + 16384u, 64, row0, 0);
          bulkCommit();
        }
        bulkWaitRead<0>();
      }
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

struct RelaxedCaptureGuard {
  cudaStreamCaptureMode prev = cudaStreamCaptureModeRelaxed;
  bool swapped = false;
  RelaxedCaptureGuard() {
    if (cudaThreadExchangeStreamCaptureMode(&prev) == cudaSuccess) swapped = true;
    else (void)cudaGetLastError();
  }
  ~RelaxedCaptureGuard() {
    if (swapped) (void)cudaThreadExchangeStreamCaptureMode(&prev);
  }
};

}  // namespace

bool ready() {
  static thread_local int cachedDev = -1;
  static thread_local int cachedOn  = -1;
  RelaxedCaptureGuard guard;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  if (dev == cachedDev && cachedOn >= 0) return cachedOn != 0;
  cachedDev = dev;
  cachedOn  = 0;
  int maj = 0, min = 0, sms = 0, smemOptin = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  if (cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  if (maj != 10 || min != 0) return false;
  if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  if (sms < 2) return false;
  if (cudaDeviceGetAttribute(&smemOptin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  if (smemOptin < (int)Af2PairBothResLay::BYTES) return false;
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, tc5af2trProbeK) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  if (a.maxThreadsPerBlock != 32) return false;
  if (cudaFuncSetAttribute(af2MsaUp256Tc2K, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Af2MsaUpLay::BYTES) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (cudaFuncSetAttribute(af2Pair1PBothResK, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Af2PairBothResLay::BYTES) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  cachedOn = 1;
  return true;
}

void packW1Msa256Launch(const half* w1, half* out, cudaStream_t stream) {
  if (!w1 || !out) return;
  packW1Msa256K<<<1024u, 256u, 0, stream>>>(w1, out);
  ck(cudaGetLastError(), "packW1Msa256K");
}

void packW1Pair128Launch(const half* w1, half* out, cudaStream_t stream) {
  if (!w1 || !out) return;
  packW1Pair128K<<<256u, 256u, 0, stream>>>(w1, out);
  ck(cudaGetLastError(), "packW1Pair128K");
}

void packW2Pair128Launch(const half* w2, half* out, cudaStream_t stream) {
  if (!w2 || !out) return;
  packW2Pair128K<<<256u, 256u, 0, stream>>>(w2, out);
  ck(cudaGetLastError(), "packW2Pair128K");
}

bool launchMsaUp(const CUtensorMap& mapX, const CUtensorMap& mapW1, const CUtensorMap& mapH,
                 const float* lnScale, const float* lnOffset, const float* b1,
                 int rows, bool doLn, int sms, cudaStream_t stream) {
  if (!ready() || rows <= 0 || rows > INT_MAX - 256 || sms < 2 || !b1 || (doLn && (!lnScale || !lnOffset)))
    return false;
  const unsigned clusters = (unsigned)std::min<size_t>(((size_t)rows + 255u) / 256u, (size_t)(sms / 2));
  if (clusters == 0u) return false;
  Af2MsaUpParams p{mapX, mapW1, mapH, lnScale, lnOffset, b1, rows, doLn ? 1 : 0};
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(clusters * 2u, 1u, 1u);
  cfg.blockDim = dim3(320u, 1u, 1u);
  cfg.dynamicSmemBytes = Af2MsaUpLay::BYTES;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = 2;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  ck(cudaLaunchKernelEx(&cfg, af2MsaUp256Tc2K, p), "af2MsaUp256Tc2K");
  return true;
}

bool launchPair1P(const CUtensorMap& mapX, const CUtensorMap& mapW1, const CUtensorMap& mapW2,
                  __nv_bfloat16* x, const float* lnScale, const float* lnOffset,
                  const float* b1, const float* b2, int rows, int sms, cudaStream_t stream) {
  if (!ready() || rows <= 0 || rows > INT_MAX - 256 || sms < 2 || !x || (((uintptr_t)x & 15u) != 0u) ||
      !lnScale || !lnOffset || !b1 || !b2)
    return false;
  const unsigned clusters = (unsigned)std::min<size_t>(((size_t)rows + 255u) / 256u, (size_t)(sms / 2));
  if (clusters == 0u) return false;
  Af2Pair1PParams p{mapX, mapW1, mapW2, x, lnScale, lnOffset, b1, b2, rows};
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(clusters * 2u, 1u, 1u);
  cfg.blockDim = dim3(320u, 1u, 1u);
  cfg.dynamicSmemBytes = Af2PairBothResLay::BYTES;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = 2;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  ck(cudaLaunchKernelEx(&cfg, af2Pair1PBothResK, p), "af2Pair1PBothResK");
  return true;
}

}  // namespace tc5af2tr

#else

namespace tc5af2tr {

bool ready() { return false; }
void packW1Msa256Launch(const half*, half*, cudaStream_t) {}
void packW1Pair128Launch(const half*, half*, cudaStream_t) {}
void packW2Pair128Launch(const half*, half*, cudaStream_t) {}
bool launchMsaUp(const CUtensorMap&, const CUtensorMap&, const CUtensorMap&,
                 const float*, const float*, const float*, int, bool, int, cudaStream_t) { return false; }
bool launchPair1P(const CUtensorMap&, const CUtensorMap&, const CUtensorMap&,
                  __nv_bfloat16*, const float*, const float*, const float*, const float*,
                  int, int, cudaStream_t) { return false; }

}  // namespace tc5af2tr

#endif
