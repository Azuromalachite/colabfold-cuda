// tc5af2attn_tu.cu - Standalone B200 (sm_100a) exact-16-bit tcgen05 cta_group::1 AlphaFold 2 D=32
// attention kernels (zero FP8 quantization, FP32 TMEM accumulation, NaN-proof register tail mask,
// in-place softmax packing, 0 B spills on O2fm & O1):
//   1. rowTc32IdBiasK<OT>:  R=3, TS=4, 16w, 222 KB SMEM (MSA Row & --no-fp8 / L<256 Pair with bias)
//   2. colTc32StreamK<OT>:  R=3, TS=6, 16w, 197 KB SMEM (strided MSA Col, NO bias, any n >= 1)
//   3. colTc32ResKvK<OT>:   R=3, 16w, 222 KB SMEM (strided MSA Col, NO bias, n <= 512 100%-resident KV)
#include "tc5af2attn.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

#if LF_TC5_AF2_ATTN

#if defined(__CUDA_ARCH__) && defined(__CUDA_ARCH_FEAT_SM100_ALL)
#define LF_TC5_AF2A_DEV 1
#else
#define LF_TC5_AF2A_DEV 0
#endif

namespace tc5af2attn {
namespace {

using B16  = __nv_bfloat16;
using B162 = __nv_bfloat162;

constexpr int TQ = 128;

inline void ck(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    std::fprintf(stderr, "tc5af2attn %s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
  }
}

// Capture-safe capability probe: maxThreadsPerBlock==32 only when sm_100a cubin is present.
__global__
#if LF_TC5_AF2A_DEV
__launch_bounds__(32)
#endif
void tc5af2attnProbeK() {}

struct RowIdLay {
  static constexpr int R = 3, TS = 4, WARPS = 5 * R + 1;
  static constexpr uint32_t Q     = 0u;
  static constexpr uint32_t STAGE = 16384u + R * 8192u;     // 40,960 B (16 KB bias + 3 x 8 KB KV)
  static constexpr uint32_t ST    = Q + 2u * R * 8192u;     // 49,152 B
  static constexpr uint32_t ID    = ST + TS * STAGE;        // 212,992 B
  static constexpr uint32_t BAR   = ID + 8192u;             // 221,184 B
  static constexpr uint32_t BYTES = BAR + 1024u;            // 222,208 B <= 232,448 B
  static_assert((ST & 1023u) == 0u && (STAGE & 1023u) == 0u && BYTES <= 232448u, "RowIdLay");
};

struct ColStreamLay {
  static constexpr int R = 3, TS = 6, WARPS = 5 * R + 1;
  static constexpr uint32_t Q     = 0u;
  static constexpr uint32_t STAGE = R * 8192u;              // 24,576 B (3 x 8 KB KV, ZERO bias)
  static constexpr uint32_t ST    = Q + 2u * R * 8192u;     // 49,152 B
  static constexpr uint32_t BAR   = ST + TS * STAGE;        // 196,608 B
  static constexpr uint32_t BYTES = BAR + 1024u;            // 197,632 B <= 232,448 B
  static_assert((ST & 1023u) == 0u && (STAGE & 1023u) == 0u && BYTES <= 232448u, "ColStreamLay");
};

struct ColResLay {
  static constexpr int R = 3, MAX_NK = 8, WARPS = 5 * R + 1;
  static constexpr uint32_t TILE  = R * 8192u;                    // 24,576 B per KV tile
  static constexpr uint32_t KV    = 0u;                           // 196,608 B (8 x 24 KB)
  static constexpr uint32_t Q     = KV + (uint32_t)MAX_NK * TILE; // 24,576 B (single-buffered R x 8 KB)
  static constexpr uint32_t BAR   = Q + R * 8192u;                // 221,184 B
  static constexpr uint32_t BYTES = BAR + 1024u;                  // 222,208 B <= 232,448 B
  static_assert((Q & 1023u) == 0u && (TILE & 1023u) == 0u && BYTES <= 232448u, "ColResLay");
};

constexpr uint32_t MAX_SMEM_BYTES = RowIdLay::BYTES > ColResLay::BYTES ? RowIdLay::BYTES : ColResLay::BYTES;

#if LF_TC5_AF2A_DEV
constexpr int D32        = 32;
constexpr int TK         = 64;
constexpr uint32_t SW128 = 2u;
constexpr uint32_t SW64  = 4u;
constexpr float LOG2E_F  = 1.4426950408889634f;
constexpr float LAZYH    = 8.f;
constexpr int TC_GROUP   = 8;

__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + __expf(-x)); }
__device__ __forceinline__ uint32_t f16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ uint32_t bf16x2(float lo, float hi) {
  const B162 b = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&b);
}
template <class OT>
__device__ __forceinline__ uint32_t out2(float lo, float hi) {
  if constexpr (std::is_same_v<OT, half>) {
    // FP16 P in P*V and FP32 P in lsum can overshoot the finite V range.
    uint32_t r;
    asm("cvt.rn.satfinite.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
  } else return bf16x2(lo, hi);
}
__device__ __forceinline__ float ex2f(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float2 sub2(float2 a, float b) {
  uint64_t r;
  const uint64_t x = ((uint64_t)__float_as_uint(a.y) << 32) | __float_as_uint(a.x);
  const uint64_t y = ((uint64_t)__float_as_uint(-b) << 32) | __float_as_uint(-b);
  asm("add.rn.f32x2 %0, %1, %2;" : "=l"(r) : "l"(x), "l"(y));
  return make_float2(__uint_as_float((uint32_t)r), __uint_as_float((uint32_t)(r >> 32)));
}
__device__ __forceinline__ float2 add2(float2 a, float2 b) {
  uint64_t r;
  const uint64_t x = ((uint64_t)__float_as_uint(a.y) << 32) | __float_as_uint(a.x);
  const uint64_t y = ((uint64_t)__float_as_uint(b.y) << 32) | __float_as_uint(b.x);
  asm("add.rn.f32x2 %0, %1, %2;" : "=l"(r) : "l"(x), "l"(y));
  return make_float2(__uint_as_float((uint32_t)r), __uint_as_float((uint32_t)(r >> 32)));
}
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
__device__ __forceinline__ void barWait(uint64_t* m, uint32_t parity) {
  asm volatile("{\n\t.reg .pred p;\n\tW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2;\n\t@!p bra W;\n\t}\n"
               :: "r"(su(m)), "r"(parity), "r"(0x989680u) : "memory");
}
__device__ __forceinline__ void fenceBefore() { asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void fenceAfter()  { asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void fenceProxy()  { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void tma3(void* dst, const CUtensorMap* map, int c0, int c1, int c2, uint64_t* m) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
               :: "r"(su(dst)), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(c2), "r"(su(m)) : "memory");
}
__device__ __forceinline__ void mmaF16(uint32_t d, uint64_t a, uint64_t b, uint32_t id, bool acc) {
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n\t}\n"
               :: "r"(d), "l"(a), "l"(b), "r"(id), "r"((uint32_t)acc));
}
__device__ __forceinline__ void mmaF16ts(uint32_t d, uint32_t a, uint64_t b, uint32_t id, bool acc) {
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, p;\n\t}\n"
               :: "r"(d), "r"(a), "l"(b), "r"(id), "r"((uint32_t)acc));
}
__device__ __forceinline__ void commit(uint64_t* m) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" :: "r"(su(m)) : "memory");
}
#define R32_OUT(r) "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]), \
  "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]), \
  "=r"(r[16]), "=r"(r[17]), "=r"(r[18]), "=r"(r[19]), "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]), \
  "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]), "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31])
#define R32_IN(r) "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]), "r"(r[4]), "r"(r[5]), "r"(r[6]), "r"(r[7]), \
  "r"(r[8]), "r"(r[9]), "r"(r[10]), "r"(r[11]), "r"(r[12]), "r"(r[13]), "r"(r[14]), "r"(r[15]), \
  "r"(r[16]), "r"(r[17]), "r"(r[18]), "r"(r[19]), "r"(r[20]), "r"(r[21]), "r"(r[22]), "r"(r[23]), \
  "r"(r[24]), "r"(r[25]), "r"(r[26]), "r"(r[27]), "r"(r[28]), "r"(r[29]), "r"(r[30]), "r"(r[31])
__device__ __forceinline__ void ld32(uint32_t addr, uint32_t* r) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
               "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
               : R32_OUT(r) : "r"(addr));
}
__device__ __forceinline__ void st32(uint32_t addr, const uint32_t* r) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,"
               "%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32};"
               :: "r"(addr), R32_IN(r) : "memory");
}
__device__ __forceinline__ void ldWait() { asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void stWait() { asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory"); }
#undef R32_OUT
#undef R32_IN

__device__ __forceinline__ void rescaleO32(uint32_t tmO, float alpha) {
  uint32_t ov[32];
  ld32(tmO, ov); ldWait();
#pragma unroll
  for (int u = 0; u < 32; ++u) ov[u] = __float_as_uint(__uint_as_float(ov[u]) * alpha);
  st32(tmO, ov); stWait();
}

__device__ __forceinline__ void initId(unsigned char* sm, uint32_t offId) {
  const int tid = (int)threadIdx.x;
  for (int i = tid; i < 8192 / 16; i += (int)blockDim.x) {
    const int kc = i / 64, g = (i / 8) % 8, rr = i & 7, nn = (g * 8 + rr) & 63;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (nn / 8 == kc) {
      const int k = nn & 7, slot = k >> 1;
      const uint32_t wv = (k & 1) ? 0x3C000000u : 0x3C00u;
      v = make_uint4(slot == 0 ? wv : 0u, slot == 1 ? wv : 0u, slot == 2 ? wv : 0u, slot == 3 ? wv : 0u);
    }
    *reinterpret_cast<uint4*>(sm + offId + i * 16) = v;
  }
}
#endif  // LF_TC5_AF2A_DEV

// =================================================================================================
// 1. Row / Pair Attention WITH Pair Bias (OT = B16 or half, R=3, TS=4, 16w, 222 KB SMEM)
// =================================================================================================
template <class OT>
__global__
#if LF_TC5_AF2A_DEV
__launch_bounds__(32 * RowIdLay::WARPS, 1)
#endif
void rowTc32IdBiasK(const __grid_constant__ CUtensorMap mapB, const __grid_constant__ CUtensorMap mapKV,
                    const half* qkvg, OT* out, int n, int heads, int rows, float scale,
                    size_t outRowStride, size_t outPosStride) {
#if LF_TC5_AF2A_DEV
  using L = RowIdLay;
  constexpr int R = L::R, TS = L::TS, MW = 4 * R, LW = 5 * R;
  constexpr uint32_t OCOL = 64u * R, PCOL = OCOL + 32u * R;
  extern __shared__ __align__(1024) unsigned char sm[];
  uint64_t* kvFull = reinterpret_cast<uint64_t*>(sm + L::BAR);
  uint64_t *kvFree = kvFull + TS, *sFull = kvFree + TS, *sRead = sFull + R,
           *pFull = sRead + R, *pFree = pFull + 2 * R, *qFull = pFree + 2 * R;
  uint32_t& tmBase = *reinterpret_cast<uint32_t*>(qFull + 2 * R);
  const int W = heads * D32, nqt = (n + TQ - 1) / TQ, nrg = (rows + R - 1) / R, nk = (n + TK - 1) / TK;
  const unsigned per = (unsigned)nqt * (unsigned)nrg, items = per * (unsigned)heads;
  const int mine = (items > blockIdx.x) ? (int)((items - blockIdx.x + gridDim.x - 1) / gridDim.x) : 0;
  auto decode = [&](int k, int& h, int& q0, int& rg) {
    const unsigned w = blockIdx.x + (unsigned)k * gridDim.x, r0 = w % per;
    h = (int)(w / per);
    const unsigned group = r0 / ((unsigned)TC_GROUP * (unsigned)nqt), within = r0 % ((unsigned)TC_GROUP * (unsigned)nqt);
    const unsigned left = (unsigned)nrg - group * (unsigned)TC_GROUP, gsz = left < (unsigned)TC_GROUP ? left : (unsigned)TC_GROUP;
    rg = (int)(group * (unsigned)TC_GROUP + within % gsz);
    q0 = (int)(within / gsz) * TQ;
  };
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint32_t base = su(sm);
  if (warp == MW) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(su(&tmBase)));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  if (tid == 0) {
    for (int s = 0; s < TS; ++s) { barInit(kvFull + s, 1); barInit(kvFree + s, R); }
    for (int i = 0; i < R; ++i) { barInit(sFull + i, 1); barInit(sRead + i, 4); }
    for (int i = 0; i < 2 * R; ++i) { barInit(pFull + i, 4); barInit(pFree + i, 1); barInit(qFull + i, 4); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  initId(sm, L::ID);
  fenceProxy(); fenceBefore(); __syncthreads(); fenceAfter();
  const uint32_t tm = tmBase;
  const int T = mine * nk;

  if (warp == LW) {
    if (lane == 0) {
      int s = 0, u = 0;
      for (int k = 0; k < mine; ++k) {
        int h, q0, rg; decode(k, h, q0, rg);
        int row[R];
#pragma unroll
        for (int r = 0; r < R; ++r) row[r] = min(rg * R + r, rows - 1);
        for (int j = 0; j < nk; ++j) {
          if (u > 0) barWait(kvFree + s, (u - 1) & 1);
          barExpect(kvFull + s, L::STAGE);
          unsigned char* st = sm + L::ST + (uint32_t)s * L::STAGE;
          tma3(st, &mapB, j * TK, q0, h, kvFull + s);
#pragma unroll
          for (int r = 0; r < R; ++r) {
            tma3(st + 16384u + (uint32_t)r * 8192u,          &mapKV, W + h * D32,     j * TK, row[r], kvFull + s);
            tma3(st + 16384u + (uint32_t)r * 8192u + 4096u,  &mapKV, 2 * W + h * D32, j * TK, row[r], kvFull + s);
          }
          if (++s == TS) { s = 0; ++u; }
        }
      }
    }
  } else if (warp >= MW) {
    if (lane == 0) {
      const int r = warp - MW;
      constexpr uint32_t IDB = idesc(TQ, TK), IDQK = idesc(TQ, TK);
      constexpr uint32_t IDPV_MN = idesc(TQ, D32) | (1u << 16);
      const uint64_t dBias = sdesc(base + L::ST, 16, 1024, SW128), dId = sdesc(base + L::ID, 1024, 128),
                     dQ = sdesc(base + L::Q, 2048, 128),
                     dK = sdesc(base + L::ST + 16384u, 16, 512, SW64),
                     dV = sdesc(base + L::ST + 16384u + 4096u, 16, 512, SW64);
      int ts = 0, ks = 0, js = 0, ss = 0;
      auto S = [&]() {
        barWait(kvFull + ss, (ts / TS) & 1);
        if (js == 0) barWait(qFull + 2 * r + (ks & 1), (ks >> 1) & 1);
        if (ts >= 1) barWait(sRead + r, (ts - 1) & 1);
        fenceAfter();
        const uint32_t so = ((uint32_t)ss * L::STAGE) >> 4, d = tm + (uint32_t)r * TK;
#pragma unroll
        for (int c = 0; c < 4; ++c) mmaF16(d, dBias + so + (uint32_t)(c * 2), dId + (uint32_t)(c * 128), IDB, c > 0);
#pragma unroll
        for (int c = 0; c < 2; ++c)
          mmaF16(d, dQ + ((((ks & 1) * R + r) * 8192u + (uint32_t)c * 4096u) >> 4),
                 dK + so + (((uint32_t)r * 8192u + (uint32_t)c * 32u) >> 4), IDQK, true);
        commit(sFull + r);
        ++ts; if (++ss == TS) ss = 0; if (++js == nk) { js = 0; ++ks; }
      };
      if (T > 0) S();
      int j = 0, s = 0;
      for (int t = 0; t < T; ++t) {
        if (t + 1 < T) S();
        const uint32_t so = ((uint32_t)s * L::STAGE) >> 4;
        const int i = r * 2 + (t & 1);
        barWait(pFull + i, (t >> 1) & 1); fenceAfter();
#pragma unroll
        for (int c = 0; c < 4; ++c)
          mmaF16ts(tm + OCOL + 32u * (uint32_t)r, tm + PCOL + 32u * (uint32_t)i + 8u * (uint32_t)c,
                   dV + so + (((uint32_t)r * 8192u + (uint32_t)c * 1024u) >> 4), IDPV_MN, j > 0 || c > 0);
        commit(pFree + i);
        commit(kvFree + s);
        if (++s == TS) s = 0; if (++j == nk) j = 0;
      }
    }
  } else {
    const int r = warp >> 2, sub = warp & 3, ql = tid & 127;
    const uint32_t lane0 = (uint32_t)(sub * 32) << 16, tmO = tm + OCOL + 32u * (uint32_t)r + lane0;
    const float qs = scale * LOG2E_F;
    auto convQ = [&](int k) {
      int h, q0, rg; decode(k, h, q0, rg);
      const int q = q0 + ql, row = min(rg * R + r, rows - 1);
      const half* p = qkvg + ((size_t)row * n + q) * (size_t)(4 * W) + h * D32;
      unsigned char* Qs = sm + L::Q + (uint32_t)((k & 1) * R + r) * 8192u + (uint32_t)(ql >> 3) * 128u + (uint32_t)(ql & 7) * 16u;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const uint4 raw = (q < n) ? *reinterpret_cast<const uint4*>(p + 8 * c) : make_uint4(0, 0, 0, 0);
        const uint32_t us[4] = {raw.x, raw.y, raw.z, raw.w};
        uint32_t w[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 f = __half22float2(*reinterpret_cast<const half2*>(&us[e]));
          w[e] = f16x2(f.x * qs, f.y * qs);
        }
        *reinterpret_cast<uint4*>(Qs + (uint32_t)c * 2048u) = make_uint4(w[0], w[1], w[2], w[3]);
      }
      fenceProxy(); __syncwarp(); if (lane == 0) barArrive(qFull + 2 * r + (k & 1));
    };
    if (mine > 0) convQ(0);
    for (int k = 0; k < mine; ++k) {
      int h, q0, rg; decode(k, h, q0, rg);
      const int q = q0 + ql, row = rg * R + r;
      if (k + 1 < mine) convQ(k + 1);
      float mx = -INFINITY, lsum = 0.f;
      for (int j = 0; j < nk; ++j) {
        const int t = k * nk + j, i = r * 2 + (t & 1);
        barWait(sFull + r, t & 1); fenceAfter();
        uint32_t xr[TK]; ld32(tm + (uint32_t)r * TK + lane0, xr); ld32(tm + (uint32_t)r * TK + lane0 + 32u, xr + 32); ldWait();
        fenceBefore(); __syncwarp(); if (lane == 0) barArrive(sRead + r);
        if (j == nk - 1 && (n & 63)) {
          const int rem = n - j * TK;
#pragma unroll
          for (int c = 0; c < TK; ++c) if (c >= rem) xr[c] = 0xFF800000u;
        }
        auto xf = [&](int idx) __attribute__((always_inline)) -> float { return __uint_as_float(xr[idx]); };
        float m8[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) m8[c] = fmaxf(xf(c), xf(8 + c));
#pragma unroll
        for (int u = 16; u < TK; u += 16)
#pragma unroll
          for (int c = 0; c < 8; ++c) m8[c] = fmaxf(m8[c], fmaxf(xf(u + c), xf(u + 8 + c)));
        const float rmax = fmaxf(fmaxf(fmaxf(m8[0], m8[1]), fmaxf(m8[2], m8[3])), fmaxf(fmaxf(m8[4], m8[5]), fmaxf(m8[6], m8[7])));
        float alpha = 1.f;
        if (j == 0 || rmax - mx > LAZYH) {
          const float nm = rmax;
          alpha = (j == 0) ? 1.f : ex2f(mx - nm);
          mx = nm; lsum *= alpha;
        }
        if (j > 0 && __any_sync(0xFFFFFFFFu, alpha != 1.f)) {
          barWait(pFree + r * 2 + ((t - 1) & 1), ((t - 1) >> 1) & 1); fenceAfter();
          rescaleO32(tmO, alpha);
        }
        float2 ps = make_float2(0.f, 0.f);
#pragma unroll
        for (int c = 0; c < 32; ++c) {
          const float2 d = sub2(make_float2(xf(2 * c), xf(2 * c + 1)), mx);
          const float2 e = make_float2(ex2f(d.x), ex2f(d.y));
          xr[c] = f16x2(e.x, e.y);
          ps = add2(ps, e);
        }
        lsum += ps.x + ps.y;
        if (t >= 2) { barWait(pFree + i, ((t - 2) >> 1) & 1); fenceAfter(); }
        st32(tm + PCOL + 32u * (uint32_t)i + lane0, xr); stWait();
        fenceBefore(); __syncwarp(); if (lane == 0) barArrive(pFull + i);
      }
      const int tl = k * nk + nk - 1;
      barWait(pFree + r * 2 + (tl & 1), (tl >> 1) & 1); fenceAfter();
      uint4 gv[4];
      const half* gp = qkvg + ((size_t)min(row, rows - 1) * n + min(q, n - 1)) * (size_t)(4 * W) + 3 * W + h * D32;
#pragma unroll
      for (int c = 0; c < 4; ++c) gv[c] = *reinterpret_cast<const uint4*>(gp + 8 * c);
      uint32_t ov[32]; ld32(tmO, ov); ldWait();
      if (q < n && row < rows) {
        const float inv = 1.f / lsum;
        OT* o = out + (size_t)row * outRowStride + (size_t)q * outPosStride + h * D32;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const uint32_t gs[4] = {gv[c].x, gv[c].y, gv[c].z, gv[c].w};
          uint32_t res[4];
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float2 a = __half22float2(*reinterpret_cast<const half2*>(&gs[e]));
            res[e] = out2<OT>(__uint_as_float(ov[8 * c + 2 * e]) * inv * sigm(a.x),
                              __uint_as_float(ov[8 * c + 2 * e + 1]) * inv * sigm(a.y));
          }
          *reinterpret_cast<uint4*>(o + 8 * c) = make_uint4(res[0], res[1], res[2], res[3]);
        }
      }
    }
  }
  fenceBefore(); __syncthreads();
  if (warp == MW) {
    fenceAfter();
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" :: "r"(tm));
  }
#else
  (void)mapB; (void)mapKV; (void)qkvg; (void)out; (void)n; (void)heads; (void)rows; (void)scale; (void)outRowStride; (void)outPosStride;
#endif
}

// =================================================================================================
// 2. MSA Column Attention — Streaming (NO bias, ANY n >= 1, strided [pos][row][4W], TS=6, 197 KB)
// =================================================================================================
template <class OT>
__global__
#if LF_TC5_AF2A_DEV
__launch_bounds__(32 * ColStreamLay::WARPS, 1)
#endif
void colTc32StreamK(const __grid_constant__ CUtensorMap mapKV, const half* qkvg, OT* out,
                    int n, int heads, int rows, float scale,
                    size_t inRowStride, size_t inPosStride, size_t outRowStride, size_t outPosStride) {
#if LF_TC5_AF2A_DEV
  using L = ColStreamLay;
  constexpr int R = L::R, TS = L::TS, MW = 4 * R, LW = 5 * R;
  constexpr uint32_t OCOL = 64u * R, PCOL = OCOL + 32u * R;
  extern __shared__ __align__(1024) unsigned char sm[];
  uint64_t* kvFull = reinterpret_cast<uint64_t*>(sm + L::BAR);
  uint64_t *kvFree = kvFull + TS, *sFull = kvFree + TS, *sRead = sFull + R,
           *pFull = sRead + R, *pFree = pFull + 2 * R, *qFull = pFree + 2 * R;
  uint32_t& tmBase = *reinterpret_cast<uint32_t*>(qFull + 2 * R);
  const int W = heads * D32, nqt = (n + TQ - 1) / TQ, nrg = (rows + R - 1) / R, nk = (n + TK - 1) / TK;
  const unsigned perRg = (unsigned)heads * (unsigned)nqt, items = (unsigned)nrg * perRg;
  const int mine = (items > blockIdx.x) ? (int)((items - blockIdx.x + gridDim.x - 1) / gridDim.x) : 0;
  auto decode = [&](int k, int& h, int& q0, int& rg) {
    const unsigned w = blockIdx.x + (unsigned)k * gridDim.x;
    rg = (int)(w / perRg);
    const unsigned rem = w - (unsigned)rg * perRg;
    h  = (int)(rem / (unsigned)nqt);
    q0 = (int)(rem - (unsigned)h * (unsigned)nqt) * TQ;
  };
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint32_t base = su(sm);
  if (warp == MW) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(su(&tmBase)));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  if (tid == 0) {
    for (int s = 0; s < TS; ++s) { barInit(kvFull + s, 1); barInit(kvFree + s, R); }
    for (int i = 0; i < R; ++i) { barInit(sFull + i, 1); barInit(sRead + i, 4); }
    for (int i = 0; i < 2 * R; ++i) { barInit(pFull + i, 4); barInit(pFree + i, 1); barInit(qFull + i, 4); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  fenceProxy(); fenceBefore(); __syncthreads(); fenceAfter();
  const uint32_t tm = tmBase;
  const int T = mine * nk;

  if (warp == LW) {
    if (lane == 0) {
      int s = 0, u = 0;
      for (int k = 0; k < mine; ++k) {
        int h, q0, rg; decode(k, h, q0, rg);
        int row[R];
#pragma unroll
        for (int r = 0; r < R; ++r) row[r] = min(rg * R + r, rows - 1);
        for (int j = 0; j < nk; ++j) {
          if (u > 0) barWait(kvFree + s, (u - 1) & 1);
          barExpect(kvFull + s, L::STAGE);
          unsigned char* st = sm + L::ST + (uint32_t)s * L::STAGE;
#pragma unroll
          for (int r = 0; r < R; ++r) {
            tma3(st + (uint32_t)r * 8192u,          &mapKV, W + h * D32,     j * TK, row[r], kvFull + s);
            tma3(st + (uint32_t)r * 8192u + 4096u,  &mapKV, 2 * W + h * D32, j * TK, row[r], kvFull + s);
          }
          if (++s == TS) { s = 0; ++u; }
        }
      }
    }
  } else if (warp >= MW) {
    if (lane == 0) {
      const int r = warp - MW;
      constexpr uint32_t IDQK = idesc(TQ, TK);
      constexpr uint32_t IDPV_MN = idesc(TQ, D32) | (1u << 16);
      const uint64_t dQ = sdesc(base + L::Q, 2048, 128),
                     dK = sdesc(base + L::ST, 16, 512, SW64),
                     dV = sdesc(base + L::ST + 4096u, 16, 512, SW64);
      int ts = 0, ks = 0, js = 0, ss = 0;
      auto S = [&]() {
        barWait(kvFull + ss, (ts / TS) & 1);
        if (js == 0) barWait(qFull + 2 * r + (ks & 1), (ks >> 1) & 1);
        if (ts >= 1) barWait(sRead + r, (ts - 1) & 1);
        fenceAfter();
        const uint32_t so = ((uint32_t)ss * L::STAGE) >> 4, d = tm + (uint32_t)r * TK;
        mmaF16(d, dQ + ((((ks & 1) * R + r) * 8192u) >> 4),          dK + so + (((uint32_t)r * 8192u) >> 4),       IDQK, false);
        mmaF16(d, dQ + ((((ks & 1) * R + r) * 8192u + 4096u) >> 4),  dK + so + (((uint32_t)r * 8192u + 32u) >> 4), IDQK, true);
        commit(sFull + r);
        ++ts; if (++ss == TS) ss = 0; if (++js == nk) { js = 0; ++ks; }
      };
      if (T > 0) S();
      int j = 0, s = 0;
      for (int t = 0; t < T; ++t) {
        if (t + 1 < T) S();
        const uint32_t so = ((uint32_t)s * L::STAGE) >> 4;
        const int i = r * 2 + (t & 1);
        barWait(pFull + i, (t >> 1) & 1); fenceAfter();
#pragma unroll
        for (int c = 0; c < 4; ++c)
          mmaF16ts(tm + OCOL + 32u * (uint32_t)r, tm + PCOL + 32u * (uint32_t)i + 8u * (uint32_t)c,
                   dV + so + (((uint32_t)r * 8192u + (uint32_t)c * 1024u) >> 4), IDPV_MN, j > 0 || c > 0);
        commit(pFree + i);
        commit(kvFree + s);
        if (++s == TS) s = 0; if (++j == nk) j = 0;
      }
    }
  } else {
    const int r = warp >> 2, sub = warp & 3, ql = tid & 127;
    const uint32_t lane0 = (uint32_t)(sub * 32) << 16, tmO = tm + OCOL + 32u * (uint32_t)r + lane0;
    const float qs = scale * LOG2E_F;
    auto convQ = [&](int k) {
      int h, q0, rg; decode(k, h, q0, rg);
      const int q = q0 + ql, row = min(rg * R + r, rows - 1);
      const half* p = qkvg + (size_t)row * inRowStride + (size_t)min(q, n - 1) * inPosStride + h * D32;
      unsigned char* Qs = sm + L::Q + (uint32_t)((k & 1) * R + r) * 8192u + (uint32_t)(ql >> 3) * 128u + (uint32_t)(ql & 7) * 16u;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const uint4 raw = (q < n) ? *reinterpret_cast<const uint4*>(p + 8 * c) : make_uint4(0, 0, 0, 0);
        const uint32_t us[4] = {raw.x, raw.y, raw.z, raw.w};
        uint32_t w[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 f = __half22float2(*reinterpret_cast<const half2*>(&us[e]));
          w[e] = f16x2(f.x * qs, f.y * qs);
        }
        *reinterpret_cast<uint4*>(Qs + (uint32_t)c * 2048u) = make_uint4(w[0], w[1], w[2], w[3]);
      }
      fenceProxy(); __syncwarp(); if (lane == 0) barArrive(qFull + 2 * r + (k & 1));
    };
    if (mine > 0) convQ(0);
    for (int k = 0; k < mine; ++k) {
      int h, q0, rg; decode(k, h, q0, rg);
      const int q = q0 + ql, row = rg * R + r;
      if (k + 1 < mine) convQ(k + 1);
      float mx = -INFINITY, lsum = 0.f;
      for (int j = 0; j < nk; ++j) {
        const int t = k * nk + j, i = r * 2 + (t & 1);
        barWait(sFull + r, t & 1); fenceAfter();
        uint32_t xr[TK]; ld32(tm + (uint32_t)r * TK + lane0, xr); ld32(tm + (uint32_t)r * TK + lane0 + 32u, xr + 32); ldWait();
        fenceBefore(); __syncwarp(); if (lane == 0) barArrive(sRead + r);
        if (j == nk - 1 && (n & 63)) {
          const int rem = n - j * TK;
#pragma unroll
          for (int c = 0; c < TK; ++c) if (c >= rem) xr[c] = 0xFF800000u;
        }
        auto xf = [&](int idx) __attribute__((always_inline)) -> float { return __uint_as_float(xr[idx]); };
        float m8[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) m8[c] = fmaxf(xf(c), xf(8 + c));
#pragma unroll
        for (int u = 16; u < TK; u += 16)
#pragma unroll
          for (int c = 0; c < 8; ++c) m8[c] = fmaxf(m8[c], fmaxf(xf(u + c), xf(u + 8 + c)));
        const float rmax = fmaxf(fmaxf(fmaxf(m8[0], m8[1]), fmaxf(m8[2], m8[3])), fmaxf(fmaxf(m8[4], m8[5]), fmaxf(m8[6], m8[7])));
        float alpha = 1.f;
        if (j == 0 || rmax - mx > LAZYH) {
          const float nm = rmax;
          alpha = (j == 0) ? 1.f : ex2f(mx - nm);
          mx = nm; lsum *= alpha;
        }
        if (j > 0 && __any_sync(0xFFFFFFFFu, alpha != 1.f)) {
          barWait(pFree + r * 2 + ((t - 1) & 1), ((t - 1) >> 1) & 1); fenceAfter();
          rescaleO32(tmO, alpha);
        }
        float2 ps = make_float2(0.f, 0.f);
#pragma unroll
        for (int c = 0; c < 32; ++c) {
          const float2 d = sub2(make_float2(xf(2 * c), xf(2 * c + 1)), mx);
          const float2 e = make_float2(ex2f(d.x), ex2f(d.y));
          xr[c] = f16x2(e.x, e.y);
          ps = add2(ps, e);
        }
        lsum += ps.x + ps.y;
        if (t >= 2) { barWait(pFree + i, ((t - 2) >> 1) & 1); fenceAfter(); }
        st32(tm + PCOL + 32u * (uint32_t)i + lane0, xr); stWait();
        fenceBefore(); __syncwarp(); if (lane == 0) barArrive(pFull + i);
      }
      const int tl = k * nk + nk - 1;
      barWait(pFree + r * 2 + (tl & 1), (tl >> 1) & 1); fenceAfter();
      uint4 gv[4];
      const half* gp = qkvg + (size_t)min(row, rows - 1) * inRowStride + (size_t)min(q, n - 1) * inPosStride + 3 * W + h * D32;
#pragma unroll
      for (int c = 0; c < 4; ++c) gv[c] = *reinterpret_cast<const uint4*>(gp + 8 * c);
      uint32_t ov[32]; ld32(tmO, ov); ldWait();
      if (q < n && row < rows) {
        const float inv = 1.f / lsum;
        OT* o = out + (size_t)row * outRowStride + (size_t)q * outPosStride + h * D32;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const uint32_t gs[4] = {gv[c].x, gv[c].y, gv[c].z, gv[c].w};
          uint32_t res[4];
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float2 a = __half22float2(*reinterpret_cast<const half2*>(&gs[e]));
            res[e] = out2<OT>(__uint_as_float(ov[8 * c + 2 * e]) * inv * sigm(a.x),
                              __uint_as_float(ov[8 * c + 2 * e + 1]) * inv * sigm(a.y));
          }
          *reinterpret_cast<uint4*>(o + 8 * c) = make_uint4(res[0], res[1], res[2], res[3]);
        }
      }
    }
  }
  fenceBefore(); __syncthreads();
  if (warp == MW) {
    fenceAfter();
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" :: "r"(tm));
  }
#else
  (void)mapKV; (void)qkvg; (void)out; (void)n; (void)heads; (void)rows; (void)scale;
  (void)inRowStride; (void)inPosStride; (void)outRowStride; (void)outPosStride;
#endif
}

// =================================================================================================
// 3. MSA Column Attention — 100%-Resident KV (NO bias, n <= 512, 192 KB KV + 24 KB Q = 222 KB)
// =================================================================================================
template <class OT>
__global__
#if LF_TC5_AF2A_DEV
__launch_bounds__(32 * ColResLay::WARPS, 1)
#endif
void colTc32ResKvK(const __grid_constant__ CUtensorMap mapKV, const half* qkvg, OT* out,
                   int n, int heads, int rows, float scale,
                   size_t inRowStride, size_t inPosStride, size_t outRowStride, size_t outPosStride) {
#if LF_TC5_AF2A_DEV
  using L = ColResLay;
  constexpr int R = L::R, MAX_NK = L::MAX_NK, MW = 4 * R, LW = 5 * R;
  constexpr uint32_t OCOL = 64u * R, PCOL = OCOL + 32u * R;
  extern __shared__ __align__(1024) unsigned char sm[];
  uint64_t* kvFull = reinterpret_cast<uint64_t*>(sm + L::BAR);
  uint64_t *kvFree = kvFull + MAX_NK, *qFull = kvFree + 1, *qFree = qFull + R,
           *sFull = qFree + R, *sRead = sFull + R, *pFull = sRead + R, *pFree = pFull + 2 * R;
  uint32_t& tmBase = *reinterpret_cast<uint32_t*>(pFree + 2 * R);
  const int W = heads * D32, nq = (n + TQ - 1) / TQ, nrg = (rows + R - 1) / R, nk = (n + TK - 1) / TK;
  const unsigned items = (unsigned)nrg * (unsigned)heads;
  const int mine = (items > blockIdx.x) ? (int)((items - blockIdx.x + gridDim.x - 1) / gridDim.x) : 0;
  auto decode = [&](int k, int& h, int& rg) {
    const unsigned w = blockIdx.x + (unsigned)k * gridDim.x;
    rg = (int)(w / (unsigned)heads);
    h  = (int)(w - (unsigned)rg * (unsigned)heads);
  };
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint32_t base = su(sm);
  if (warp == MW) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(su(&tmBase)));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  if (tid == 0) {
    for (int j = 0; j < MAX_NK; ++j) barInit(kvFull + j, 1);
    barInit(kvFree, R);
    for (int i = 0; i < R; ++i) { barInit(qFull + i, 4); barInit(qFree + i, 1); barInit(sFull + i, 1); barInit(sRead + i, 4); }
    for (int i = 0; i < 2 * R; ++i) { barInit(pFull + i, 4); barInit(pFree + i, 1); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  fenceProxy(); fenceBefore(); __syncthreads(); fenceAfter();
  const uint32_t tm = tmBase;

  if (warp == LW) {
    if (lane == 0) {
      for (int k = 0; k < mine; ++k) {
        if (k > 0) barWait(kvFree, (k - 1) & 1);
        int h, rg; decode(k, h, rg);
        int row[R];
#pragma unroll
        for (int r = 0; r < R; ++r) row[r] = min(rg * R + r, rows - 1);
        for (int j = 0; j < nk; ++j) {
          barExpect(kvFull + j, L::TILE);
          unsigned char* st = sm + L::KV + (uint32_t)j * L::TILE;
#pragma unroll
          for (int r = 0; r < R; ++r) {
            tma3(st + (uint32_t)r * 8192u,          &mapKV, W + h * D32,     j * TK, row[r], kvFull + j);
            tma3(st + (uint32_t)r * 8192u + 4096u,  &mapKV, 2 * W + h * D32, j * TK, row[r], kvFull + j);
          }
        }
      }
    }
  } else if (warp >= MW) {
    if (lane == 0) {
      const int r = warp - MW;
      constexpr uint32_t IDQK = idesc(TQ, TK);
      constexpr uint32_t IDPV_MN = idesc(TQ, D32) | (1u << 16);
      const uint64_t dQr = sdesc(base + L::Q + (uint32_t)r * 8192u, 2048, 128),
                     dKr = sdesc(base + L::KV + (uint32_t)r * 8192u, 16, 512, SW64),
                     dVr = sdesc(base + L::KV + (uint32_t)r * 8192u + 4096u, 16, 512, SW64);
      const uint32_t dS = tm + (uint32_t)r * TK;
      int ts = 0, t = 0;
      for (int k = 0; k < mine; ++k) {
        for (int qi = 0; qi < nq; ++qi) {
          const int qSeqS = k * nq + qi;
          int js = 0;
          auto S = [&]() {
            if (js == 0) barWait(qFull + r, qSeqS & 1);
            if (qi == 0) barWait(kvFull + js, k & 1);
            if (ts >= 1) barWait(sRead + r, (ts - 1) & 1);
            fenceAfter();
            const uint32_t so = ((uint32_t)js * L::TILE) >> 4;
            mmaF16(dS, dQr,                dKr + so,      IDQK, false);
            mmaF16(dS, dQr + (4096u >> 4), dKr + so + 2u, IDQK, true);
            if (js == nk - 1) commit(qFree + r);
            commit(sFull + r);
            ++ts; ++js;
          };
          S();
          for (int jp = 0; jp < nk; ++jp, ++t) {
            if (jp + 1 < nk) S();
            const uint32_t so = ((uint32_t)jp * L::TILE) >> 4;
            const int i = r * 2 + (t & 1);
            barWait(pFull + i, (t >> 1) & 1); fenceAfter();
#pragma unroll
            for (int c = 0; c < 4; ++c)
              mmaF16ts(tm + OCOL + 32u * (uint32_t)r, tm + PCOL + 32u * (uint32_t)i + 8u * (uint32_t)c,
                       dVr + so + ((uint32_t)c * 1024u >> 4), IDPV_MN, jp > 0 || c > 0);
            commit(pFree + i);
          }
        }
        commit(kvFree);
      }
    }
  } else {
    const int r = warp >> 2, sub = warp & 3, ql = tid & 127;
    const uint32_t lane0 = (uint32_t)(sub * 32) << 16, tmO = tm + OCOL + 32u * (uint32_t)r + lane0;
    const float qs = scale * LOG2E_F;
    int t = 0;
    const int totalQ = mine * nq;
    for (int qSeq = 0; qSeq < totalQ; ++qSeq) {
      if (qSeq > 0) barWait(qFree + r, (qSeq - 1) & 1);
      {
        const int k = qSeq / nq, qi = qSeq - k * nq;
        int h, rg; decode(k, h, rg);
        const int q = qi * TQ + ql, rowCl = min(rg * R + r, rows - 1);
        const half* p = qkvg + (size_t)rowCl * inRowStride + (size_t)min(q, n - 1) * inPosStride + h * D32;
        unsigned char* Qr = sm + L::Q + (uint32_t)r * 8192u + (uint32_t)(ql >> 3) * 128u + (uint32_t)(ql & 7) * 16u;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const uint4 raw = (q < n) ? *reinterpret_cast<const uint4*>(p + 8 * c) : make_uint4(0, 0, 0, 0);
          const uint32_t us[4] = {raw.x, raw.y, raw.z, raw.w};
          uint32_t w[4];
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float2 f = __half22float2(*reinterpret_cast<const half2*>(&us[e]));
            w[e] = f16x2(f.x * qs, f.y * qs);
          }
          *reinterpret_cast<uint4*>(Qr + (uint32_t)c * 2048u) = make_uint4(w[0], w[1], w[2], w[3]);
        }
        fenceProxy(); __syncwarp(); if (lane == 0) barArrive(qFull + r);
      }

      float mx = -INFINITY, lsum = 0.f;
      for (int j = 0; j < nk; ++j, ++t) {
        const int i = r * 2 + (t & 1);
        barWait(sFull + r, t & 1); fenceAfter();
        uint32_t xr[TK]; ld32(tm + (uint32_t)r * TK + lane0, xr); ld32(tm + (uint32_t)r * TK + lane0 + 32u, xr + 32); ldWait();
        fenceBefore(); __syncwarp(); if (lane == 0) barArrive(sRead + r);
        if (j == nk - 1 && (n & 63)) {
          const int rem = n - j * TK;
#pragma unroll
          for (int c = 0; c < TK; ++c) if (c >= rem) xr[c] = 0xFF800000u;
        }
        auto xf = [&](int idx) __attribute__((always_inline)) -> float { return __uint_as_float(xr[idx]); };
        float m8[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) m8[c] = fmaxf(xf(c), xf(8 + c));
#pragma unroll
        for (int u = 16; u < TK; u += 16)
#pragma unroll
          for (int c = 0; c < 8; ++c) m8[c] = fmaxf(m8[c], fmaxf(xf(u + c), xf(u + 8 + c)));
        const float rmax = fmaxf(fmaxf(fmaxf(m8[0], m8[1]), fmaxf(m8[2], m8[3])), fmaxf(fmaxf(m8[4], m8[5]), fmaxf(m8[6], m8[7])));
        float alpha = 1.f;
        if (j == 0 || rmax - mx > LAZYH) {
          const float nm = rmax;
          alpha = (j == 0) ? 1.f : ex2f(mx - nm);
          mx = nm; lsum *= alpha;
        }
        if (j > 0 && __any_sync(0xFFFFFFFFu, alpha != 1.f)) {
          barWait(pFree + r * 2 + ((t - 1) & 1), ((t - 1) >> 1) & 1); fenceAfter();
          rescaleO32(tmO, alpha);
        }
        float2 ps = make_float2(0.f, 0.f);
#pragma unroll
        for (int c = 0; c < 32; ++c) {
          const float2 d = sub2(make_float2(xf(2 * c), xf(2 * c + 1)), mx);
          const float2 e = make_float2(ex2f(d.x), ex2f(d.y));
          xr[c] = f16x2(e.x, e.y);
          ps = add2(ps, e);
        }
        lsum += ps.x + ps.y;
        if (t >= 2) { barWait(pFree + i, ((t - 2) >> 1) & 1); fenceAfter(); }
        st32(tm + PCOL + 32u * (uint32_t)i + lane0, xr); stWait();
        fenceBefore(); __syncwarp(); if (lane == 0) barArrive(pFull + i);
      }
      const int tl = t - 1;
      barWait(pFree + r * 2 + (tl & 1), (tl >> 1) & 1); fenceAfter();
      const int k = qSeq / nq, qi = qSeq - k * nq;
      int h, rg; decode(k, h, rg);
      const int q = qi * TQ + ql, row = rg * R + r, rowCl = min(row, rows - 1);
      uint4 gv[4];
      const half* gp = qkvg + (size_t)rowCl * inRowStride + (size_t)min(q, n - 1) * inPosStride + 3 * W + h * D32;
#pragma unroll
      for (int c = 0; c < 4; ++c) gv[c] = *reinterpret_cast<const uint4*>(gp + 8 * c);
      uint32_t ov[32]; ld32(tmO, ov); ldWait();
      if (q < n && row < rows) {
        const float inv = 1.f / lsum;
        OT* o = out + (size_t)row * outRowStride + (size_t)q * outPosStride + h * D32;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const uint32_t gs[4] = {gv[c].x, gv[c].y, gv[c].z, gv[c].w};
          uint32_t res[4];
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float2 a = __half22float2(*reinterpret_cast<const half2*>(&gs[e]));
            res[e] = out2<OT>(__uint_as_float(ov[8 * c + 2 * e]) * inv * sigm(a.x),
                              __uint_as_float(ov[8 * c + 2 * e + 1]) * inv * sigm(a.y));
          }
          *reinterpret_cast<uint4*>(o + 8 * c) = make_uint4(res[0], res[1], res[2], res[3]);
        }
      }
    }
  }
  fenceBefore(); __syncthreads();
  if (warp == MW) {
    fenceAfter();
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" :: "r"(tm));
  }
#else
  (void)mapKV; (void)qkvg; (void)out; (void)n; (void)heads; (void)rows; (void)scale;
  (void)inRowStride; (void)inPosStride; (void)outRowStride; (void)outPosStride;
#endif
}

struct RelaxedCaptureGuard {
  cudaStreamCaptureMode prev = cudaStreamCaptureModeRelaxed;
  bool swapped = false;
  RelaxedCaptureGuard() {
    cudaStreamCaptureMode m = cudaStreamCaptureModeRelaxed;
    if (cudaThreadExchangeStreamCaptureMode(&m) == cudaSuccess) {
      prev = m;
      swapped = true;
    } else {
      (void)cudaGetLastError();
    }
  }
  ~RelaxedCaptureGuard() {
    if (swapped) (void)cudaThreadExchangeStreamCaptureMode(&prev);
  }
};

template <class OT>
bool launchRowImpl(const CUtensorMap& mapB, const CUtensorMap& mapKV,
                   const half* qkvg, OT* out, int n, int heads, int rows, float scale,
                   size_t outRowStride, size_t outPosStride, int sms, cudaStream_t stream) {
  if (!ready() || !qkvg || !out || n <= 0 || heads <= 0 || heads > 16 || rows <= 0 || sms <= 0 ||
      !std::isfinite(scale) ||
      (((uintptr_t)qkvg & 15u) != 0u) || (((uintptr_t)out & 15u) != 0u) ||
      ((outRowStride & 7u) != 0u) || ((outPosStride & 7u) != 0u) ||
      (rows > 1 && outRowStride == 0u) || (n > 1 && outPosStride == 0u))
    return false;
  const uint64_t nqt = ((uint64_t)n + (uint64_t)(TQ - 1)) / (uint64_t)TQ;
  const uint64_t nrg = ((uint64_t)rows + (uint64_t)(RowIdLay::R - 1)) / (uint64_t)RowIdLay::R;
  const uint64_t items = nqt * nrg * (uint64_t)heads;
  if (items == 0u || items > (uint64_t)UINT32_MAX) return false;
  const unsigned grid = (unsigned)std::min<uint64_t>(items, (uint64_t)sms);
  rowTc32IdBiasK<OT><<<grid, 32u * (unsigned)RowIdLay::WARPS, RowIdLay::BYTES, stream>>>(
      mapB, mapKV, qkvg, out, n, heads, rows, scale, outRowStride, outPosStride);
  ck(cudaGetLastError(), "rowTc32IdBiasK");
  return true;
}

template <class OT>
bool launchColStreamImpl(const CUtensorMap& mapKV, const half* qkvg, OT* out,
                         int n, int heads, int rows, float scale,
                         size_t inRowStride, size_t inPosStride,
                         size_t outRowStride, size_t outPosStride, int sms, cudaStream_t stream) {
  if (!ready() || !qkvg || !out || n <= 0 || heads <= 0 || heads > 16 || rows <= 0 || sms <= 0 ||
      !std::isfinite(scale) ||
      (((uintptr_t)qkvg & 15u) != 0u) || (((uintptr_t)out & 15u) != 0u) ||
      ((inRowStride & 7u) != 0u) || ((inPosStride & 7u) != 0u) ||
      ((outRowStride & 7u) != 0u) || ((outPosStride & 7u) != 0u) ||
      (rows > 1 && (inRowStride == 0u || outRowStride == 0u)) ||
      (n > 1 && (inPosStride == 0u || outPosStride == 0u)))
    return false;
  const uint64_t nqt = ((uint64_t)n + (uint64_t)(TQ - 1)) / (uint64_t)TQ;
  const uint64_t nrg = ((uint64_t)rows + (uint64_t)(ColStreamLay::R - 1)) / (uint64_t)ColStreamLay::R;
  const uint64_t items = nqt * nrg * (uint64_t)heads;
  if (items == 0u || items > (uint64_t)UINT32_MAX) return false;
  const unsigned grid = (unsigned)std::min<uint64_t>(items, (uint64_t)sms);
  colTc32StreamK<OT><<<grid, 32u * (unsigned)ColStreamLay::WARPS, ColStreamLay::BYTES, stream>>>(
      mapKV, qkvg, out, n, heads, rows, scale, inRowStride, inPosStride, outRowStride, outPosStride);
  ck(cudaGetLastError(), "colTc32StreamK");
  return true;
}

template <class OT>
bool launchColResKvImpl(const CUtensorMap& mapKV, const half* qkvg, OT* out,
                        int n, int heads, int rows, float scale,
                        size_t inRowStride, size_t inPosStride,
                        size_t outRowStride, size_t outPosStride, int sms, cudaStream_t stream) {
  if (!ready() || !qkvg || !out || n <= 0 || n > 512 || heads <= 0 || heads > 16 || rows <= 0 || sms <= 0 ||
      !std::isfinite(scale) ||
      (((uintptr_t)qkvg & 15u) != 0u) || (((uintptr_t)out & 15u) != 0u) ||
      ((inRowStride & 7u) != 0u) || ((inPosStride & 7u) != 0u) ||
      ((outRowStride & 7u) != 0u) || ((outPosStride & 7u) != 0u) ||
      (rows > 1 && (inRowStride == 0u || outRowStride == 0u)) ||
      (n > 1 && (inPosStride == 0u || outPosStride == 0u)))
    return false;
  const uint64_t nrg = ((uint64_t)rows + (uint64_t)(ColResLay::R - 1)) / (uint64_t)ColResLay::R;
  const uint64_t items = nrg * (uint64_t)heads;
  if (items == 0u || items > (uint64_t)UINT32_MAX) return false;
  const unsigned grid = (unsigned)std::min<uint64_t>(items, (uint64_t)sms);
  colTc32ResKvK<OT><<<grid, 32u * (unsigned)ColResLay::WARPS, ColResLay::BYTES, stream>>>(
      mapKV, qkvg, out, n, heads, rows, scale, inRowStride, inPosStride, outRowStride, outPosStride);
  ck(cudaGetLastError(), "colTc32ResKvK");
  return true;
}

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
  if (sms < 1) return false;
  if (cudaDeviceGetAttribute(&smemOptin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  if (smemOptin < (int)MAX_SMEM_BYTES) return false;
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, tc5af2attnProbeK) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  if (a.maxThreadsPerBlock != 32) return false;
  auto setSmem = [](auto fn, uint32_t bytes) -> bool {
    if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    return true;
  };
  if (!setSmem(rowTc32IdBiasK<B16>,  RowIdLay::BYTES) ||
      !setSmem(rowTc32IdBiasK<half>, RowIdLay::BYTES) ||
      !setSmem(colTc32StreamK<B16>,  ColStreamLay::BYTES) ||
      !setSmem(colTc32StreamK<half>, ColStreamLay::BYTES) ||
      !setSmem(colTc32ResKvK<B16>,   ColResLay::BYTES) ||
      !setSmem(colTc32ResKvK<half>,  ColResLay::BYTES))
    return false;
  cachedOn = 1;
  return true;
}

bool launchRowBf16(const CUtensorMap& mapB, const CUtensorMap& mapKV,
                   const half* qkvg, __nv_bfloat16* out, int n, int heads, int rows, float scale,
                   size_t outRowStride, size_t outPosStride, int sms, cudaStream_t stream) {
  return launchRowImpl<B16>(mapB, mapKV, qkvg, out, n, heads, rows, scale, outRowStride, outPosStride, sms, stream);
}

bool launchRowF16(const CUtensorMap& mapB, const CUtensorMap& mapKV,
                  const half* qkvg, half* out, int n, int heads, int rows, float scale,
                  size_t outRowStride, size_t outPosStride, int sms, cudaStream_t stream) {
  return launchRowImpl<half>(mapB, mapKV, qkvg, out, n, heads, rows, scale, outRowStride, outPosStride, sms, stream);
}

bool launchColStreamBf16(const CUtensorMap& mapKV, const half* qkvg, __nv_bfloat16* out,
                         int n, int heads, int rows, float scale,
                         size_t inRowStride, size_t inPosStride,
                         size_t outRowStride, size_t outPosStride, int sms, cudaStream_t stream) {
  return launchColStreamImpl<B16>(mapKV, qkvg, out, n, heads, rows, scale,
                                  inRowStride, inPosStride, outRowStride, outPosStride, sms, stream);
}

bool launchColStreamF16(const CUtensorMap& mapKV, const half* qkvg, half* out,
                        int n, int heads, int rows, float scale,
                        size_t inRowStride, size_t inPosStride,
                        size_t outRowStride, size_t outPosStride, int sms, cudaStream_t stream) {
  return launchColStreamImpl<half>(mapKV, qkvg, out, n, heads, rows, scale,
                                   inRowStride, inPosStride, outRowStride, outPosStride, sms, stream);
}

bool launchColResKvBf16(const CUtensorMap& mapKV, const half* qkvg, __nv_bfloat16* out,
                        int n, int heads, int rows, float scale,
                        size_t inRowStride, size_t inPosStride,
                        size_t outRowStride, size_t outPosStride, int sms, cudaStream_t stream) {
  return launchColResKvImpl<B16>(mapKV, qkvg, out, n, heads, rows, scale,
                                 inRowStride, inPosStride, outRowStride, outPosStride, sms, stream);
}

bool launchColResKvF16(const CUtensorMap& mapKV, const half* qkvg, half* out,
                       int n, int heads, int rows, float scale,
                       size_t inRowStride, size_t inPosStride,
                       size_t outRowStride, size_t outPosStride, int sms, cudaStream_t stream) {
  return launchColResKvImpl<half>(mapKV, qkvg, out, n, heads, rows, scale,
                                  inRowStride, inPosStride, outRowStride, outPosStride, sms, stream);
}

}  // namespace tc5af2attn

#else

namespace tc5af2attn {

bool ready() { return false; }
bool launchRowBf16(const CUtensorMap&, const CUtensorMap&, const half*, __nv_bfloat16*,
                   int, int, int, float, size_t, size_t, int, cudaStream_t) { return false; }
bool launchRowF16(const CUtensorMap&, const CUtensorMap&, const half*, half*,
                  int, int, int, float, size_t, size_t, int, cudaStream_t) { return false; }
bool launchColStreamBf16(const CUtensorMap&, const half*, __nv_bfloat16*,
                         int, int, int, float, size_t, size_t, size_t, size_t, int, cudaStream_t) { return false; }
bool launchColStreamF16(const CUtensorMap&, const half*, half*,
                        int, int, int, float, size_t, size_t, size_t, size_t, int, cudaStream_t) { return false; }
bool launchColResKvBf16(const CUtensorMap&, const half*, __nv_bfloat16*,
                        int, int, int, float, size_t, size_t, size_t, size_t, int, cudaStream_t) { return false; }
bool launchColResKvF16(const CUtensorMap&, const half*, half*,
                       int, int, int, float, size_t, size_t, size_t, size_t, int, cudaStream_t) { return false; }

}  // namespace tc5af2attn

#endif
