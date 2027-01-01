// af2gouttr12_tu.cu - Separate TU for Blackwell (sm_120a / sm_121a) 2-CTA/SM 49.2 KB 0-ULP fused
// Ending GridOutG (tr=true) + Pair Transition (C=128, I%32==0, ReLU+bias, TMA W1/W2) for cf-af2.
//   - Guarded by LF_AF2_GOUT_PAIRTR_SM12 (default 0 -> empty TU, 0-line SASS diff).
//   - Native on sm_120/sm_120a/sm_121/sm_121a; empty stub on sm_75..sm_100a.
//   - Zero pointer aliasing hints (__restrict__), zero libcuda linkage, 128 regs, 0 B stack/spills.
//   - 8j x 16i DRAM-coalesced tile: both pair[i, j0..j0+7] and gathered[j, i0..i0+15] are coalesced.
//   - 0-BYTE BIT-EXACT to af2Grid12OutGK(tr=true) + af2PairTr12K (including cold 0x1p-72f LN guard & NaN-preserving ReLU).
#include "af2gouttr12.h"
#if LF_AF2_GOUT_PAIRTR_SM12
#include <cmath>
#include <cstdint>

namespace af2gouttr12 {

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)
#define AF2GOUTTR12_DEV 1
static __global__ void __launch_bounds__(32) af2GoutPairTr12ProbeK() {}
#else
#define AF2GOUTTR12_DEV 0
static __global__ void af2GoutPairTr12ProbeK() {}
#endif

using B16  = __nv_bfloat16;
using B162 = __nv_bfloat162;
using F8   = __nv_fp8_e4m3;

struct RelaxedCaptureGuard {
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  bool active = false;
  RelaxedCaptureGuard() {
    if (cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess) active = true;
    else (void)cudaGetLastError();
  }
  ~RelaxedCaptureGuard() {
    if (active) {
      if (cudaThreadExchangeStreamCaptureMode(&mode) != cudaSuccess) (void)cudaGetLastError();
    }
  }
  RelaxedCaptureGuard(const RelaxedCaptureGuard&) = delete;
  RelaxedCaptureGuard& operator=(const RelaxedCaptureGuard&) = delete;
};

using TmaEncodeFn = CUresult (*)(
    CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
    const cuuint64_t*, const cuuint64_t*, const cuuint32_t*, const cuuint32_t*,
    CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

static TmaEncodeFn resolveTmaEncoder() {
  static const TmaEncodeFn fn = []() -> TmaEncodeFn {
    void* sym = nullptr;
#if CUDART_VERSION >= 12050
    cudaDriverEntryPointQueryResult st{};
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &sym, 12000, cudaEnableDefault, &st) == cudaSuccess &&
        st == cudaDriverEntryPointSuccess && sym) {
      return reinterpret_cast<TmaEncodeFn>(sym);
    }
    (void)cudaGetLastError();
#elif CUDART_VERSION >= 12000
    cudaDriverEntryPointQueryResult st{};
    if (cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &sym, cudaEnableDefault, &st) == cudaSuccess &&
        st == cudaDriverEntryPointSuccess && sym) {
      return reinterpret_cast<TmaEncodeFn>(sym);
    }
    (void)cudaGetLastError();
#endif
    return nullptr;
  }();
  return fn;
}

static bool encodeTma2d(CUtensorMap* out, const uint8_t* ptr, uint64_t dim0, uint64_t dim1,
                        uint32_t box0, uint32_t box1, CUtensorMapSwizzle sw) {
  TmaEncodeFn fn = resolveTmaEncoder();
  if (!fn || !out || !ptr || ((uintptr_t)ptr & 15) != 0) return false;
  const cuuint64_t gDim[2] = { dim0, dim1 };
  const cuuint64_t gStr[1] = { dim0 };
  const cuuint32_t bDim[2] = { box0, box1 };
  const cuuint32_t eStr[2] = { 1u, 1u };
  return fn(out, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2u, const_cast<uint8_t*>(ptr),
            gDim, gStr, bDim, eStr,
            CU_TENSOR_MAP_INTERLEAVE_NONE, sw,
            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

#if AF2GOUTTR12_DEV
constexpr float XN_SCALE  = 16.f;
constexpr float MID_SCALE = 8.f;

__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ half2 asH2(uint32_t u) {
  half2 h;
  asm("mov.b32 %0, %1;" : "=r"(*reinterpret_cast<uint32_t*>(&h)) : "r"(u));
  return h;
}
__device__ __forceinline__ uint32_t packH2(float a, float b) {
  const half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t packB2(float a, float b) {
  const B162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ void cp16(void* dst, const void* src, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(su(dst)), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cpCommit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpWait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void mb_init(uint32_t b, int c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(b), "r"(c) : "memory");
}
__device__ __forceinline__ void mb_expect(uint32_t b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(b), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mb_arrive(uint32_t b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory");
}
__device__ __forceinline__ void mb_wait(uint32_t b, uint32_t par) {
  asm volatile("{\n .reg .pred P1;\n L_gt_%=:\n mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n @P1 bra D_gt_%=;\n bra L_gt_%=;\n D_gt_%=:\n }\n"
               :: "r"(b), "r"(par) : "memory");
}
__device__ __forceinline__ void tma2(uint32_t dst, const CUtensorMap* m, uint32_t bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void ldsm4(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(su(p)) : "memory");
}
__device__ __forceinline__ void ldsm4u(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void ldsm4t(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(su(p)) : "memory");
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#ifndef LF_AF2_SM12_MX8_UNIT_MMA
#define LF_AF2_SM12_MX8_UNIT_MMA 1
#endif
__device__ __forceinline__ void qmma8f(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if LF_AF2_SM12_MX8_UNIT_MMA && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
  const uint32_t unit = 0x7F7Fu;
  asm("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %10, {0,0};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(unit));
#else
  asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ int swx8(int r, int c) { return r * 128 + ((((c >> 4) ^ r) & 7) << 4) + (c & 15); }
__device__ __forceinline__ int swO16(int r, int c) { return r * 128 + (((c >> 3) ^ (r & 7)) << 3) + (c & 7); }
__device__ __forceinline__ int stageSw32(int k, int c) { return k * 32 + (c ^ (((k >> 1) & 3) << 3)); }
__device__ __forceinline__ void ldA8(uint32_t* r, const unsigned char* X8, int ks, int lane) {
  ldsm4(r, X8 + swx8(lane & 15, ks * 32 + (lane >> 4) * 16));
}
__device__ __forceinline__ void ldB8(uint32_t* r, const unsigned char* W8, int n0, int ks, int lane) {
  ldsm4(r, W8 + swx8(n0 + (lane & 7) + ((lane >> 4) << 3), ks * 32 + ((lane >> 3) & 1) * 16));
}
__device__ __forceinline__ uint32_t packPA(uint32_t q0, uint32_t q1, int g, int tig) {
  const uint32_t mine = (tig & 1) ? q1 : q0;
  const uint32_t send = (tig & 1) ? q0 : q1;
  const uint32_t got  = __shfl_xor_sync(~0u, send, 1);
  const uint32_t p    = (tig & 1) ? (got | (mine << 16)) : (mine | (got << 16));
  const int src = (g << 2) | ((tig & 1) << 1) | (tig >> 1);
  return __shfl_sync(~0u, p, src);
}

// Exact 4-lane-per-row C=128 BF16 -> E4M3 LayerNorm (0-ULP identical to af2grid12 & af2pairtr12)
// with warp-uniform cold 0x1p-72f overflow guard (FTZ-free, NaN-preserving).
template <class RowFn>
__device__ __forceinline__ void ln8Safe16(RowFn rowFn, const float* lnScale, const float* lnOffset,
                                          unsigned char* X8, int lane) {
  const int b = lane >> 2, t = (lane & 3) * 4;
  auto tree = [](float4* s) {
    float u[4] = { s[0].x + s[1].x, s[0].y + s[1].y, s[0].z + s[1].z, s[0].w + s[1].w };
#pragma unroll
    for (int o = 2; o; o >>= 1)
#pragma unroll
      for (int j = 0; j < 4; ++j) u[j] += __shfl_xor_sync(~0u, u[j], o);
    return (u[0] + u[2]) + (u[1] + u[3]);
  };
  for (int base = 0; base < 16; base += 8) {
    const int r = base + b;
    const B16* xp = rowFn(r);
    float4 v[8];
    bool nfIn = false;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int c = t + (i & 1) * 16 + (i >> 1) * 32;
      const uint2 w = xp ? *reinterpret_cast<const uint2*>(xp + c) : make_uint2(0u, 0u);
      const float2 lo = __bfloat1622float2(*reinterpret_cast<const B162*>(&w.x));
      const float2 hi = __bfloat1622float2(*reinterpret_cast<const B162*>(&w.y));
      v[i] = make_float4(lo.x, lo.y, hi.x, hi.y);
      nfIn |= !(isfinite(lo.x) && isfinite(lo.y) && isfinite(hi.x) && isfinite(hi.y));
    }
    float4 s[2] = { v[0], v[1] };
#pragma unroll
    for (int i = 2; i < 8; ++i) {
      float4& a = s[i & 1];
      a.x += v[i].x; a.y += v[i].y; a.z += v[i].z; a.w += v[i].w;
    }
    const float mean = tree(s) * (1.f / 128.f);
    float4 q[2] = {};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float4& a = q[i & 1];
      const float d0 = v[i].x - mean, d1 = v[i].y - mean, d2 = v[i].z - mean, d3 = v[i].w - mean;
      a.x += d0 * d0; a.y += d1 * d1; a.z += d2 * d2; a.w += d3 * d3;
    }
    const float var = tree(q) * (1.f / 128.f);
    const float inv = rsqrtf(var + 1e-5f);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int c = t + (i & 1) * 16 + (i >> 1) * 32;
      const float4 sc = __ldg(reinterpret_cast<const float4*>(lnScale + c));
      const float4 of = __ldg(reinterpret_cast<const float4*>(lnOffset + c));
      const float y0 = ((v[i].x - mean) * inv * sc.x + of.x) * XN_SCALE;
      const float y1 = ((v[i].y - mean) * inv * sc.y + of.y) * XN_SCALE;
      const float y2 = ((v[i].z - mean) * inv * sc.z + of.z) * XN_SCALE;
      const float y3 = ((v[i].w - mean) * inv * sc.w + of.w) * XN_SCALE;
      const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(y0, y1), __NV_SATFINITE, __NV_E4M3);
      const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(y2, y3), __NV_SATFINITE, __NV_E4M3);
      *reinterpret_cast<uint32_t*>(X8 + swx8(r, c)) = (lo & 0xFFFFu) | (hi << 16);
    }
    bool rowNf = nfIn;
    rowNf |= (__shfl_xor_sync(~0u, (int)rowNf, 2) != 0);
    rowNf |= (__shfl_xor_sync(~0u, (int)rowNf, 1) != 0);
    const bool needCold = (!rowNf) && (!isfinite(mean) || !isfinite(var));
    if (__builtin_expect(__any_sync(~0u, needCold) != 0, 0)) {
      constexpr float S = 0x1p-72f;
      float4 ss[2] = {};
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float4& a = ss[i & 1];
        a.x += v[i].x * S; a.y += v[i].y * S; a.z += v[i].z * S; a.w += v[i].w * S;
      }
      const float mS = tree(ss) * (1.f / 128.f);
      float4 qs[2] = {};
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float4& a = qs[i & 1];
        const float d0 = v[i].x * S - mS, d1 = v[i].y * S - mS, d2 = v[i].z * S - mS, d3 = v[i].w * S - mS;
        a.x += d0 * d0; a.y += d1 * d1; a.z += d2 * d2; a.w += d3 * d3;
      }
      const float vS = tree(qs) * (1.f / 128.f);
      const float invS = (vS == 0.f) ? 0.f : rsqrtf(vS);
      if (needCold) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int c = t + (i & 1) * 16 + (i >> 1) * 32;
          const float4 sc = __ldg(reinterpret_cast<const float4*>(lnScale + c));
          const float4 of = __ldg(reinterpret_cast<const float4*>(lnOffset + c));
          const float y0 = ((v[i].x * S - mS) * invS * sc.x + of.x) * XN_SCALE;
          const float y1 = ((v[i].y * S - mS) * invS * sc.y + of.y) * XN_SCALE;
          const float y2 = ((v[i].z * S - mS) * invS * sc.z + of.z) * XN_SCALE;
          const float y3 = ((v[i].w * S - mS) * invS * sc.w + of.w) * XN_SCALE;
          const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(y0, y1), __NV_SATFINITE, __NV_E4M3);
          const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(y2, y3), __NV_SATFINITE, __NV_E4M3);
          *reinterpret_cast<uint32_t*>(X8 + swx8(r, c)) = (lo & 0xFFFFu) | (hi << 16);
        }
      }
    }
  }
}
#endif

static __global__ void __launch_bounds__(256, 2)
af2GoutPairTr12K(const __grid_constant__ CUtensorMap tmW1, const __grid_constant__ CUtensorMap tmW2,
                 const half* gathered, const half* Wout, const F8* Wg8, float alphaG,
                 const float* lnScale, const float* lnOffset, const float* qb, const float* ob,
                 B16* pair, const float* trLnScale, const float* trLnOffset,
                 const float* b1, const float* b2, float s1, float s2,
                 int n, int j0, int jCount, int I) {
#if AF2GOUTTR12_DEV
  constexpr int C = C_WIDTH, NTH = 256, NC_OUT = 32;
  constexpr size_t WBUF = 16384u;
  static_assert(WBUF + 32768u + 64u == SMEM, "49,216 B SMEM for 2 CTAs/SM");
  extern __shared__ __align__(1024) unsigned char smem[];
  const uint32_t sbase = su(smem);
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int jRel = (int)blockIdx.x * 8 + warp;
  const int jCol = j0 + jRel;
  const int iBase = (int)blockIdx.y * 16;
  const bool jLive = (jRel < jCount) && (jCol < n);
  const size_t nSz = (size_t)n;
  const int chunks = I / NC;

  auto issueWout = [&](int chunk, int st) {
    half* w = reinterpret_cast<half*>(smem + (size_t)st * 8192u);
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int u = it * NTH + tid, k = u >> 2, c = (u & 3) << 3;
      cp16(w + stageSw32(k, c), Wout + (size_t)k * C + chunk * NC_OUT + c, true);
    }
    cpCommit();
  };

  // Phase 1a + 1b: Overlap gathered -> Os [WBUF..49152) with LN(pair), then E4M3 Wg8 -> gate(Os)
  {
    half* Os = reinterpret_cast<half*>(smem + WBUF) + warp * 16 * C;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int u = it * 32 + lane, r = u >> 4, c8 = (u & 15) * 8;
      const int ii = iBase + r;
      const bool ok = jLive && (ii < n);
      cp16(Os + swO16(r, c8), gathered + (ok ? ((size_t)jRel * nSz + (size_t)ii) * C + c8 : 0), ok);
    }
    cpCommit();

    unsigned char* X8w = smem + (size_t)warp * 2048;
    ln8Safe16([&](int r) -> const B16* {
      const int ii = iBase + r;
      return (jLive && ii < n) ? (pair + ((size_t)ii * nSz + (size_t)jCol) * C) : nullptr;
    }, lnScale, lnOffset, X8w, lane);
    __syncwarp();
    uint32_t la[4][4];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) ldA8(la[ks], X8w, ks, lane);
    __syncthreads();

    auto issueWg = [&](int gh, int st) {
      unsigned char* dst = smem + (size_t)st * 8192u;
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int u = it * NTH + tid, nn = u >> 3, c = (u & 7) << 4;
        cp16(dst + swx8(nn, c), Wg8 + ((size_t)gh * 64 + nn) * C + c, true);
      }
      cpCommit();
    };
    issueWg(0, 0);
    issueWg(1, 1);

#pragma unroll
    for (int gh = 0; gh < 2; ++gh) {
      if (gh == 0) { cpWait<1>(); __syncthreads(); }
      else         { cpWait<0>(); __syncthreads(); issueWout(0, 0); }
      const unsigned char* w = smem + (size_t)gh * 8192u;
      auto gateH2 = [](uint32_t v, float g0, float g1) -> uint32_t {
        const float2 a = __half22float2(asH2(v)), f = __half22float2(__floats2half2_rn(g0, g1));
        return packH2(a.x / (1.f + __expf(-f.x)), a.y / (1.f + __expf(-f.y)));
      };
#pragma unroll
      for (int h4 = 0; h4 < 2; ++h4) {
        float gacc[4][4] = {};
#pragma unroll
        for (int ks = 0; ks < 4; ++ks)
#pragma unroll
          for (int n2 = 0; n2 < 2; ++n2) {
            uint32_t fb[4]; ldB8(fb, w, (h4 * 2 + n2) * 16, ks, lane);
            qmma8f(gacc[2 * n2],     la[ks], fb[0], fb[1]);
            qmma8f(gacc[2 * n2 + 1], la[ks], fb[2], fb[3]);
          }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int c = gh * 64 + (h4 * 4 + nt) * 8 + tig * 2;
          const float2 b2v = qb ? __ldg(reinterpret_cast<const float2*>(qb + c)) : make_float2(0.f, 0.f);
          uint32_t* p0 = reinterpret_cast<uint32_t*>(Os + swO16(g, c));
          uint32_t* p1 = reinterpret_cast<uint32_t*>(Os + swO16(g + 8, c));
          *p0 = gateH2(*p0, gacc[nt][0] * alphaG + b2v.x, gacc[nt][1] * alphaG + b2v.y);
          *p1 = gateH2(*p1, gacc[nt][2] * alphaG + b2v.x, gacc[nt][3] * alphaG + b2v.y);
        }
      }
      __syncwarp();
    }
  }

  // Phase 1c: Stream exact FP16 Wout [128, 128] in 4 chunks of 32 cols -> acc[16][4] (chunk 0 already prefetched)
  float acc[16][4] = {};
  {
    const half* Os = reinterpret_cast<const half*>(smem + WBUF) + warp * 16 * C;
    const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
    for (int chunk = 0; chunk < 4; ++chunk) {
      cpWait<0>(); __syncthreads();
      if (chunk + 1 < 4) issueWout(chunk + 1, (chunk & 1) ^ 1);
      const half* w = reinterpret_cast<const half*>(smem + (size_t)(chunk & 1) * 8192u);
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        uint32_t oa[4], f[4];
        ldsm4(oa, Os + swO16(lane & 15, ks * 16 + (lane >> 4) * 8));
        ldsm4t(f, w + stageSw32(ks * 16 + kl, cl));
        mma16816(acc[4 * chunk + 0], oa, f[0], f[1]);
        mma16816(acc[4 * chunk + 1], oa, f[2], f[3]);
        ldsm4t(f, w + stageSw32(ks * 16 + kl, 16 + cl));
        mma16816(acc[4 * chunk + 2], oa, f[0], f[1]);
        mma16816(acc[4 * chunk + 3], oa, f[2], f[3]);
      }
    }
  }
  __syncthreads();

  // Phase 1d: Pmid = pair_old + (acc + ob) into SMEM [WBUF..49152) (eliminates HBM write+read!)
  {
    float* Ys = reinterpret_cast<float*>(smem) + warp * 16 * 32;
    B16* Pmid = reinterpret_cast<B16*>(smem + WBUF) + warp * 16 * C;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int colBase = q * 32;
      const float4 ob4 = ob ? __ldg(reinterpret_cast<const float4*>(ob + colBase + (lane & 7) * 4))
                            : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int e8 = 0; e8 < 4; ++e8) {
        const int c = (e8 * 8 + tig * 2) ^ ((g & 3) << 3);
        *reinterpret_cast<float2*>(Ys + g * 32 + c)       = make_float2(acc[q * 4 + e8][0], acc[q * 4 + e8][1]);
        *reinterpret_cast<float2*>(Ys + (g + 8) * 32 + c) = make_float2(acc[q * 4 + e8][2], acc[q * 4 + e8][3]);
      }
      __syncwarp();
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int rl = i * 4 + (lane >> 3), cl4 = (lane & 7) * 4;
        const int clSw = ((lane & 7) ^ ((rl & 3) << 1)) * 4;
        const int ii = iBase + rl;
        if (jLive && ii < n) {
          float4 a4 = *reinterpret_cast<const float4*>(Ys + rl * 32 + clSw);
          const uint2 cur = *reinterpret_cast<const uint2*>(pair + ((size_t)ii * nSz + (size_t)jCol) * C + colBase + cl4);
          const float2 lo = __bfloat1622float2(*reinterpret_cast<const B162*>(&cur.x));
          const float2 hi = __bfloat1622float2(*reinterpret_cast<const B162*>(&cur.y));
          if (ob) { a4.x += ob4.x; a4.y += ob4.y; a4.z += ob4.z; a4.w += ob4.w; }
          *reinterpret_cast<uint2*>(Pmid + rl * C + colBase + cl4) =
              make_uint2(packB2(lo.x + a4.x, lo.y + a4.y), packB2(hi.x + a4.z, hi.y + a4.w));
        } else {
          *reinterpret_cast<uint2*>(Pmid + rl * C + colBase + cl4) = make_uint2(0u, 0u);
        }
      }
      __syncwarp();
    }
  }
  __syncthreads();

  // Phase 2a: LN_trans(Pmid in SMEM, 0 HBM reads!) -> X8 -> xa[4][4]
  uint32_t xa[4][4];
  {
    int lane2 = (int)threadIdx.x & 31;
    asm volatile("" : "+r"(lane2));
    unsigned char* X8w = smem + (size_t)(threadIdx.x >> 5) * 2048;
    const B16* Pmid = reinterpret_cast<const B16*>(smem + WBUF) + (threadIdx.x >> 5) * 16 * C;
    ln8Safe16([&](int r) -> const B16* {
      return (jLive && iBase + r < n) ? (Pmid + r * C) : nullptr;
    }, trLnScale, trLnOffset, X8w, lane2);
    __syncwarp();
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) ldA8(xa[ks], X8w, ks, lane2);
  }
  fence_async_smem();
  __syncthreads();

  // Phase 2b: Pair Transition via 2-stage TMA W1/W2 (register-direct E4M3 intermediate, 0 B spills)
#pragma unroll
  for (int e = 0; e < 16; ++e) acc[e][0] = acc[e][1] = acc[e][2] = acc[e][3] = 0.f;

  const uint32_t bars = sbase + 49152u;
  if (tid == 0) {
    mb_init(bars + 0, 1); mb_init(bars + 8, 1);
    mb_init(bars + 16, 8); mb_init(bars + 24, 8);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  auto issueT = [&](int j, int st) {
    const uint32_t d = sbase + (uint32_t)(st * 8192), fb = bars + (uint32_t)(st * 8);
    mb_expect(fb, 8192u);
    tma2(d,        &tmW1, fb, 0,      j * NC);
    tma2(d + 4096, &tmW2, fb, j * NC, 0);
  };
  if (tid == 0) {
    if (chunks > 0) issueT(0, 0);
    if (chunks > 1) issueT(1, 1);
  }

  for (int j = 0; j < chunks; ++j) {
    const int st = j & 1;
    const uint32_t ph = (uint32_t)((j >> 1) & 1);
    if (tid == 0 && j >= 1 && j + 1 < chunks) {
      const int ps = (j - 1) & 1;
      mb_wait(bars + 16 + ps * 8, (uint32_t)(((j - 1) >> 1) & 1));
      issueT(j + 1, ps);
    }
    mb_wait(bars + st * 8, ph);

    uint32_t pa[4];
    const uint32_t w1Base = sbase + (uint32_t)(st * 8192);
#pragma unroll
    for (int pr = 0; pr < 2; ++pr) {
      float ha[2][4] = {};
      const int n0 = pr * 16 + (lane & 7) + ((lane >> 4) << 3);
      const int cBit = ((lane >> 3) & 1) * 16;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        uint32_t fb[4]; ldsm4u(fb, w1Base + (uint32_t)swx8(n0, ks * 32 + cBit));
        qmma8f(ha[0], xa[ks], fb[0], fb[1]);
        qmma8f(ha[1], xa[ks], fb[2], fb[3]);
      }
      uint32_t ql[2], qh[2];
#pragma unroll
      for (int s = 0; s < 2; ++s) {
        const int nt = pr * 2 + s;
        const float2 bf = __ldg(reinterpret_cast<const float2*>(b1 + j * NC + nt * 8 + tig * 2));
        const float u0 = ha[s][0] * s1 + bf.x, u1 = ha[s][1] * s1 + bf.y;
        const float u2 = ha[s][2] * s1 + bf.x, u3 = ha[s][3] * s1 + bf.y;
        const float r0 = isnan(u0) ? u0 : fmaxf(u0, 0.f) * MID_SCALE;
        const float r1 = isnan(u1) ? u1 : fmaxf(u1, 0.f) * MID_SCALE;
        const float r2 = isnan(u2) ? u2 : fmaxf(u2, 0.f) * MID_SCALE;
        const float r3 = isnan(u3) ? u3 : fmaxf(u3, 0.f) * MID_SCALE;
        ql[s] = __nv_cvt_float2_to_fp8x2(make_float2(r0, r1), __NV_SATFINITE, __NV_E4M3) & 0xFFFFu;
        qh[s] = __nv_cvt_float2_to_fp8x2(make_float2(r2, r3), __NV_SATFINITE, __NV_E4M3) & 0xFFFFu;
      }
      pa[pr * 2 + 0] = packPA(ql[0], ql[1], g, tig);
      pa[pr * 2 + 1] = packPA(qh[0], qh[1], g, tig);
      asm volatile("" : "+r"(pa[pr * 2 + 0]), "+r"(pa[pr * 2 + 1]));
    }
    const int w1RowOff = (lane & 7) + ((lane >> 4) << 3), w1ChBit = (lane >> 3) & 1;
    const uint32_t w2Base = sbase + (uint32_t)(st * 8192 + 4096) +
                            (uint32_t)(w1RowOff * 32 + ((w1ChBit ^ ((w1RowOff >> 2) & 1)) << 4));
#pragma unroll
    for (int et = 0; et < 16; et += 2) {
      uint32_t vb[4]; ldsm4u(vb, w2Base + (uint32_t)(et * 256));
      qmma8f(acc[et],     pa, vb[0], vb[1]);
      qmma8f(acc[et + 1], pa, vb[2], vb[3]);
    }
    fence_async_smem(); __syncwarp();
    if (lane == 0) mb_arrive(bars + 16 + st * 8);
  }
  __syncthreads();

  // Phase 2c: Pmid + (acc * s2 + b2) -> store final pair ONCE to HBM!
  {
    float* Ys = reinterpret_cast<float*>(smem) + warp * 16 * 32;
    const B16* Pmid = reinterpret_cast<const B16*>(smem + WBUF) + warp * 16 * C;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int colBase = q * 32;
      const float4 b2v = __ldg(reinterpret_cast<const float4*>(b2 + colBase + (lane & 7) * 4));
#pragma unroll
      for (int e8 = 0; e8 < 4; ++e8) {
        const int c = (e8 * 8 + tig * 2) ^ ((g & 3) << 3);
        *reinterpret_cast<float2*>(Ys + g * 32 + c)       = make_float2(acc[q * 4 + e8][0], acc[q * 4 + e8][1]);
        *reinterpret_cast<float2*>(Ys + (g + 8) * 32 + c) = make_float2(acc[q * 4 + e8][2], acc[q * 4 + e8][3]);
      }
      __syncwarp();
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int rl = i * 4 + (lane >> 3), cl4 = (lane & 7) * 4;
        const int clSw = ((lane & 7) ^ ((rl & 3) << 1)) * 4;
        const int ii = iBase + rl;
        if (jLive && ii < n) {
          const float4 a4 = *reinterpret_cast<const float4*>(Ys + rl * 32 + clSw);
          const uint2 cur = *reinterpret_cast<const uint2*>(Pmid + rl * C + colBase + cl4);
          const float2 f0 = __bfloat1622float2(*reinterpret_cast<const B162*>(&cur.x));
          const float2 f1 = __bfloat1622float2(*reinterpret_cast<const B162*>(&cur.y));
          *reinterpret_cast<uint2*>(pair + ((size_t)ii * nSz + (size_t)jCol) * C + colBase + cl4) =
              make_uint2(packB2(f0.x + (a4.x * s2 + b2v.x), f0.y + (a4.y * s2 + b2v.y)),
                         packB2(f1.x + (a4.z * s2 + b2v.z), f1.y + (a4.w * s2 + b2v.w)));
        }
      }
      __syncwarp();
    }
  }
#else
  (void)tmW1; (void)tmW2; (void)gathered; (void)Wout; (void)Wg8; (void)alphaG;
  (void)lnScale; (void)lnOffset; (void)qb; (void)ob; (void)pair;
  (void)trLnScale; (void)trLnOffset; (void)b1; (void)b2; (void)s1; (void)s2;
  (void)n; (void)j0; (void)jCount; (void)I;
#endif
}

bool ready() {
  RelaxedCaptureGuard guard;
  if (!guard.active || !resolveTmaEncoder()) return false;
  int dev = 0, major = 0, minor = 0, maxSmem = 0;
  if (cudaGetDevice(&dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&maxSmem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (major != 12 || (minor != 0 && minor != 1) || (size_t)maxSmem < SMEM) return false;
  const int targetBin = major * 10 + minor;
  cudaFuncAttributes pattr{}, kattr{};
  if (cudaFuncGetAttributes(&pattr, af2GoutPairTr12ProbeK) != cudaSuccess ||
      pattr.maxThreadsPerBlock != 32 || pattr.binaryVersion != targetBin ||
      (pattr.ptxVersion != 120 && pattr.ptxVersion != 121) ||
      cudaFuncGetAttributes(&kattr, af2GoutPairTr12K) != cudaSuccess ||
      kattr.binaryVersion != targetBin || (kattr.ptxVersion != 120 && kattr.ptxVersion != 121) ||
      kattr.numRegs <= 4) {
    (void)cudaGetLastError();
    return false;
  }
  if (cudaFuncSetAttribute(af2GoutPairTr12K, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  int activeBlocks = 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&activeBlocks, af2GoutPairTr12K, 256, SMEM) != cudaSuccess ||
      activeBlocks < 2) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

bool encodeMaps(const uint8_t* w1t, const uint8_t* w2t, int I, Maps& out) {
  if (!w1t || !w2t || I < NC || (I & (NC - 1)) != 0) return false;
  return encodeTma2d(&out.w1, w1t, (uint64_t)C_WIDTH, (uint64_t)I, (uint32_t)C_WIDTH, (uint32_t)NC, CU_TENSOR_MAP_SWIZZLE_128B) &&
         encodeTma2d(&out.w2, w2t, (uint64_t)I, (uint64_t)C_WIDTH, (uint32_t)NC, (uint32_t)C_WIDTH, CU_TENSOR_MAP_SWIZZLE_32B);
}

void launch(const Maps& m, const half* gathered, const half* Wout,
            const __nv_fp8_e4m3* Wg8, float alphaG,
            const float* lnScale, const float* lnOffset,
            const float* qb, const float* ob,
            __nv_bfloat16* pair,
            const float* trLnScale, const float* trLnOffset,
            const float* b1, const float* b2, float s1, float s2,
            int n, int j0, int jCount, int I, cudaStream_t stream) {
  if (n <= 0 || j0 < 0 || jCount <= 0 || j0 + jCount > n || I < NC || (I & (NC - 1)) != 0) return;
  const dim3 grid((unsigned)((jCount + 7) >> 3), (unsigned)((n + 15) >> 4));
  af2GoutPairTr12K<<<grid, 256, SMEM, stream>>>(
      m.w1, m.w2, gathered, Wout, Wg8, alphaG, lnScale, lnOffset, qb, ob,
      pair, trLnScale, trLnOffset, b1, b2, s1, s2, n, j0, jCount, I);
}

}  // namespace af2gouttr12
#endif
