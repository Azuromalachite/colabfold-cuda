// triout8_12_tu.cu - Opt-in default-OFF Blackwell (sm_120a / sm_121a) single-pass MXFP8
// fused Triangle Output for RFD4-Proteina (cH=256 -> cZ=384, half xT/z, F8 nextNorm or float2 stats).
#include "triout8_12.h"
#if LF_RFD4P_TRIOUT8_SM12
#include <cmath>
#include <cstring>

namespace rfd4p {
namespace triout8_12 {

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080 && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1208)
#define TO8_12_TOOLKIT 1
#else
#define TO8_12_TOOLKIT 0
#endif
#if TO8_12_TOOLKIT && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210) && \
    (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
#define TO8_12_DEV 1
static __global__ void __launch_bounds__(32) to8ProbeK(int* out) {
  __shared__ int s[512];
  s[threadIdx.x & 511] = (int)threadIdx.x;
  __syncthreads();
  if (out) *out = s[threadIdx.x & 511];
}
#else
#define TO8_12_DEV 0
static __global__ void to8ProbeK(int* out) { (void)out; }
#endif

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
#endif
    return nullptr;
  }();
  return fn;
}

__device__ __forceinline__ uint32_t ue8m0Of(float amax) {
  if (!isfinite(amax)) return 0xFFu;
  uint32_t u;
  memcpy(&u, &amax, 4);
  const int code = (int)((u >> 23) & 0xFFu) - 8 + ((u & 0x7FFFFFu) > 0x600000u);
  return (uint32_t)(code < 1 ? 1 : code > 253 ? 253 : code);
}

__device__ __forceinline__ float ue8m0Inv(uint32_t code) {
  if (code == 0xFFu) return __uint_as_float(0x7fc00000u);
  const uint32_t b = (254u - code) << 23;
  float f;
  memcpy(&f, &b, 4);
  return f;
}

__device__ __forceinline__ int kperm(int k) {
  const int b = k & ~15, p = k & 15, t = p >> 2, e = p & 3;
  return b + ((e >> 1) << 3) + (t << 1) + (e & 1);
}

__device__ __forceinline__ int nperm32(int c) {
  const int b = c & ~31, p = c & 31, nt = p >> 3, t = (p >> 1) & 3, e = p & 1;
  return b + (t << 3) + (nt << 1) + e;
}

#if TO8_12_DEV
__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ float sigmT(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return fmaf(0.5f, t, 0.5f);
}
__device__ __forceinline__ float2 h2f(uint32_t w) {
  return __half22float2(*reinterpret_cast<const half2*>(&w));
}
__device__ __forceinline__ uint32_t e4x4(float a, float b, float c, float d) {
  const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return lo | (hi << 16);
}
__device__ __forceinline__ int sw64_h(int c, int p8) {
  return c * 64 + ((p8 ^ (c & 7)) << 3);
}
__device__ __forceinline__ void cp16(void* dst, const void* src, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(su(dst)), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cpCommit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpWait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void ldsm4t(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void ldsm4(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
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
  asm volatile("{\n .reg .pred P1;\n L_mb_%=:\n mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n @P1 bra D_mb_%=;\n bra L_mb_%=;\n D_mb_%=:\n }\n"
               :: "r"(b), "r"(par) : "memory");
}
__device__ __forceinline__ void tma2(uint32_t dst, const CUtensorMap* m, uint32_t bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
template <int BID>
__device__ __forceinline__ void mx8(float* c, const uint32_t* a, uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  asm("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%11,0}, %12, {%11,0};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "n"(BID), "r"(sfb));
}
#endif

// Pack linear_z.weight [C_OUT=384, C_IN=256] FP32 row-major -> W8 [384, 256] E4M3 + sfW [6*4*8] uint4.
static __global__ void __launch_bounds__(256)
packWoutRfd4pK(const float* __restrict__ Wout, uint8_t* __restrict__ W8, uint4* __restrict__ sfW) {
#if TO8_12_DEV
  constexpr int N64 = C_OUT / 64;  // 6
  constexpr int K64 = C_IN / 64;   // 4
  constexpr int TOTAL = N64 * K64 * 8;  // 192
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= TOTAL) return;
  const int g = idx & 7;
  const int rem = idx >> 3;
  const int kb = rem % K64;
  const int nb = rem / K64;
  uint32_t words[4] = {0u, 0u, 0u, 0u};
  for (int pair = 0; pair < 4; ++pair) {
    uint32_t out32 = 0u;
    for (int sub = 0; sub < 2; ++sub) {
      const int nt = 2 * pair + sub;
      const int n_mma = nb * 64 + nt * 8 + g;
      const int n_canon = nperm32(n_mma);
      uint32_t s16 = 0u;
      for (int kk = 0; kk < 2; ++kk) {
        const int k0 = kb * 64 + kk * 32;
        bool nf = false;
        float am = 0.f;
#pragma unroll 1
        for (int i = 0; i < 32; ++i) {
          const float v = Wout[(size_t)n_canon * C_IN + kperm(k0 + i)];
          if (!isfinite(v)) nf = true;
          else am = fmaxf(am, fabsf(v));
        }
        const uint32_t code = nf ? 0xFFu : ue8m0Of(am);
        const float inv = ue8m0Inv(code);
#pragma unroll 1
        for (int i = 0; i < 32; ++i) {
          const float v = Wout[(size_t)n_canon * C_IN + kperm(k0 + i)];
          W8[(size_t)n_mma * C_IN + k0 + i] = (nf || !isfinite(v))
              ? (uint8_t)0x7Fu
              : (uint8_t)__nv_cvt_float_to_fp8(v * inv, __NV_SATFINITE, __NV_E4M3);
        }
        s16 |= code << (8 * kk);
      }
      if (sub) out32 |= (s16 << 16);
      else     out32 |= s16;
    }
    words[pair] = out32;
  }
  sfW[idx] = make_uint4(words[0], words[1], words[2], words[3]);
#else
  (void)Wout; (void)W8; (void)sfW;
#endif
}

template <class TN, bool OUT_NORM, bool GATE_U8 = false>
static __global__ void __launch_bounds__(128, 3)
triOut8_12K(const __grid_constant__ CUtensorMap tmW, const uint4* __restrict__ sfW,
            const half* __restrict__ prod, const float* __restrict__ cnScale,
            const float* __restrict__ cnOffset, const float* __restrict__ zBias,
            const half* __restrict__ gate, const float* __restrict__ pairMask,
            half* __restrict__ z, TN* __restrict__ nextNorm,
            const float* __restrict__ nextW, const float* __restrict__ nextB,
            float2* __restrict__ statsOut, size_t rows, size_t ps,
            unsigned gn, unsigned gnp, const uint8_t* __restrict__ gateU8 = nullptr) {
#if TO8_12_DEV
  constexpr int NTH = 128, R = 64, NST = 3, W_STG = 64 * 64;
  constexpr int K32_TOT = C_IN / 32;    // 8
  constexpr int KB_TOT = C_IN / 64;     // 4
  constexpr int NC_TILES = C_OUT / 64;  // 6
  constexpr size_t OFF_BAR = (size_t)C_IN * 64u * 2u;

  extern __shared__ __align__(1024) uint8_t smraw[];
  const uint32_t s0 = su(smraw), pad = (512u - (s0 & 511u)) & 511u, sbase = s0 + pad;
  half* Ps = reinterpret_cast<half*>(smraw + pad);
  const uint32_t bars = sbase + (uint32_t)OFF_BAR;

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const size_t row0 = (size_t)blockIdx.x * (size_t)R;

  auto pairAt = [&](size_t q) -> size_t {
    if (q >= rows) return SIZE_MAX;
    if (!gnp) return q;
    const unsigned iq = (unsigned)q / gnp, jq = (unsigned)q - iq * gnp;
    return (iq < gn && jq < gn) ? ((size_t)iq * (size_t)gn + (size_t)jq) : SIZE_MAX;
  };

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < NST; ++s) {
      mb_init(bars + 8u * (uint32_t)s, 1);
      mb_init(bars + 8u * (uint32_t)(NST + s), NW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }

  const size_t rowA = row0 + (size_t)warp * 16u + (size_t)g;
  const size_t rowB = rowA + 8u;
  const size_t peA = pairAt(rowA), peB = pairAt(rowB);
  const bool validA = (peA != SIZE_MAX), validB = (peB != SIZE_MAX);
  const bool liveA = validA && (!pairMask || __ldg(pairMask + peA) != 0.f);
  const bool liveB = validB && (!pairMask || __ldg(pairMask + peB) != 0.f);

  // Phase 1: load xT [256][ps] -> Ps, 2-pass centerNorm -> register MXFP8 A.
  uint32_t xa[K32_TOT][4];
  uint32_t sfa[KB_TOT / 2];
  sfa[0] = 0u; sfa[1] = 0u;
  const int pLoad = tid & 7;
  const int cLoad0 = tid >> 3;
  constexpr int cStep = NTH >> 3;
  const int cLdSub = (lane >> 3) * 8 + (lane & 7);
  const size_t rowL = row0 + (size_t)pLoad * 8u;
  const bool validL = (rowL < rows);
  const size_t srcOff = validL ? rowL : 0u;
#pragma unroll
  for (int c = cLoad0; c < C_IN; c += cStep)
    cp16(Ps + sw64_h(c, pLoad), prod + (size_t)c * ps + srcOff, validL);
  cpCommit();
  cpWait<0>();
  __syncthreads();

  {
    const int pA = warp * 2, pB = pA + 1;
    float sumA = 0.f, sumB = 0.f;
    bool badA = false, badB = false;
#pragma unroll
    for (int k32 = 0; k32 < K32_TOT; ++k32) {
      uint32_t ra4[4], rb4[4];
      ldsm4t(ra4, su(Ps + sw64_h(k32 * 32 + cLdSub, pA)));
      ldsm4t(rb4, su(Ps + sw64_h(k32 * 32 + cLdSub, pB)));
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 fa = h2f(ra4[j]), fb = h2f(rb4[j]);
        sumA += fa.x + fa.y;
        sumB += fb.x + fb.y;
        if (!isfinite(fa.x) || !isfinite(fa.y)) badA = true;
        if (!isfinite(fb.x) || !isfinite(fb.y)) badB = true;
      }
    }
    sumA += __shfl_xor_sync(~0u, sumA, 1); sumA += __shfl_xor_sync(~0u, sumA, 2);
    sumB += __shfl_xor_sync(~0u, sumB, 1); sumB += __shfl_xor_sync(~0u, sumB, 2);
    const float meanA = sumA * (1.f / (float)C_IN), meanB = sumB * (1.f / (float)C_IN);
    float varA = 0.f, varB = 0.f;
#pragma unroll
    for (int k32 = 0; k32 < K32_TOT; ++k32) {
      uint32_t ra4[4], rb4[4];
      ldsm4t(ra4, su(Ps + sw64_h(k32 * 32 + cLdSub, pA)));
      ldsm4t(rb4, su(Ps + sw64_h(k32 * 32 + cLdSub, pB)));
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 fa = h2f(ra4[j]), fb = h2f(rb4[j]);
        const float da0 = fa.x - meanA, da1 = fa.y - meanA;
        const float db0 = fb.x - meanB, db1 = fb.y - meanB;
        varA = fmaf(da0, da0, fmaf(da1, da1, varA));
        varB = fmaf(db0, db0, fmaf(db1, db1, varB));
      }
    }
    varA += __shfl_xor_sync(~0u, varA, 1); varA += __shfl_xor_sync(~0u, varA, 2);
    varB += __shfl_xor_sync(~0u, varB, 1); varB += __shfl_xor_sync(~0u, varB, 2);
    if (!isfinite(varA)) badA = true;
    if (!isfinite(varB)) badB = true;
    const float invA = rsqrtf(varA * (1.f / (float)C_IN) + 1e-5f);
    const float invB = rsqrtf(varB * (1.f / (float)C_IN) + 1e-5f);
#pragma unroll
    for (int kb = 0; kb < KB_TOT; ++kb) {
      uint32_t sfWord = 0u;
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const int k32 = kb * 2 + kk;
        uint32_t ra4[4], rb4[4];
        ldsm4t(ra4, su(Ps + sw64_h(k32 * 32 + cLdSub, pA)));
        ldsm4t(rb4, su(Ps + sw64_h(k32 * 32 + cLdSub, pB)));
        float yA[8], yB[8];
        bool nfA = badA, nfB = badB;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int ch = k32 * 32 + j * 8 + 2 * t;
          const float2 sc2 = cnScale ? __ldg(reinterpret_cast<const float2*>(cnScale + ch)) : make_float2(1.f, 1.f);
          const float2 of2 = cnOffset ? __ldg(reinterpret_cast<const float2*>(cnOffset + ch)) : make_float2(0.f, 0.f);
          const float2 fa = h2f(ra4[j]), fb = h2f(rb4[j]);
          yA[2 * j] = fmaf((fa.x - meanA) * invA, sc2.x, of2.x);
          yA[2 * j + 1] = fmaf((fa.y - meanA) * invA, sc2.y, of2.y);
          yB[2 * j] = fmaf((fb.x - meanB) * invB, sc2.x, of2.x);
          yB[2 * j + 1] = fmaf((fb.y - meanB) * invB, sc2.y, of2.y);
          if (!isfinite(yA[2*j]) || !isfinite(yA[2*j+1])) nfA = true;
          if (!isfinite(yB[2*j]) || !isfinite(yB[2*j+1])) nfB = true;
        }
        float mA = 0.f, mB = 0.f;
        if (liveA) {
#pragma unroll
          for (int i = 0; i < 8; ++i) mA = fmaxf(mA, fabsf(yA[i]));
        }
        if (liveB) {
#pragma unroll
          for (int i = 0; i < 8; ++i) mB = fmaxf(mB, fabsf(yB[i]));
        }
        mA = fmaxf(mA, __shfl_xor_sync(~0u, mA, 1)); mA = fmaxf(mA, __shfl_xor_sync(~0u, mA, 2));
        mB = fmaxf(mB, __shfl_xor_sync(~0u, mB, 1)); mB = fmaxf(mB, __shfl_xor_sync(~0u, mB, 2));
        const unsigned rgMask = 0x0fu << (g * 4);
        const bool qBadA = __any_sync(rgMask, liveA && nfA) != 0;
        const bool qBadB = __any_sync(rgMask, liveB && nfB) != 0;
        const uint32_t cA = liveA ? (qBadA ? 0xFFu : ue8m0Of(mA)) : 127u;
        const uint32_t cB = liveB ? (qBadB ? 0xFFu : ue8m0Of(mB)) : 127u;
        const float iA = (liveA && !qBadA) ? ue8m0Inv(cA) : 0.f;
        const float iB = (liveB && !qBadB) ? ue8m0Inv(cB) : 0.f;
        xa[k32][0] = liveA ? (qBadA ? 0x7F7F7F7Fu : e4x4(yA[0]*iA, yA[1]*iA, yA[2]*iA, yA[3]*iA)) : 0u;
        xa[k32][1] = liveB ? (qBadB ? 0x7F7F7F7Fu : e4x4(yB[0]*iB, yB[1]*iB, yB[2]*iB, yB[3]*iB)) : 0u;
        xa[k32][2] = liveA ? (qBadA ? 0x7F7F7F7Fu : e4x4(yA[4]*iA, yA[5]*iA, yA[6]*iA, yA[7]*iA)) : 0u;
        xa[k32][3] = liveB ? (qBadB ? 0x7F7F7F7Fu : e4x4(yB[4]*iB, yB[5]*iB, yB[6]*iB, yB[7]*iB)) : 0u;
        sfWord |= (((lane & 1) ? cB : cA) << (8 * kk));
      }
      if ((kb & 1) == 0) sfa[kb >> 1] = sfWord;
      else               sfa[kb >> 1] |= (sfWord << 16);
    }
  }
  fence_async_smem();
  __syncthreads();

  // Phase 2: TMA Wout [384, 256] + MXFP8 GEMM + gated add into half z.
  constexpr int totalTiles = NC_TILES * KB_TOT;  // 24
  auto issueTile = [&](int tIdx, int s) {
    const int nb = tIdx / KB_TOT, kb = tIdx - nb * KB_TOT;
    const uint32_t d = sbase + (uint32_t)(s * W_STG);
    const uint32_t fb = bars + (uint32_t)(8 * s);
    mb_expect(fb, (uint32_t)W_STG);
    tma2(d, &tmW, fb, kb * 64, nb * 64);
  };
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < NST; ++s) issueTile(s, s);
  }
  auto offB = [&](int rowBase, int kk) -> uint32_t {
    const int row = rowBase + (lane >> 4) * 8 + (lane & 7);
    const int ch = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
  };

  half* prA = z + (validA ? peA * (size_t)C_OUT : 0) + t * 8;
  half* prB = z + (validB ? peB * (size_t)C_OUT : 0) + t * 8;
  const half* grA = gate + (liveA ? rowA * (size_t)C_OUT : 0) + t * 8;
  const half* grB = gate + (liveB ? rowB * (size_t)C_OUT : 0) + t * 8;
  const uint8_t* guA = gateU8 + (liveA ? rowA * (size_t)C_OUT : 0) + t * 8;
  const uint8_t* guB = gateU8 + (liveB ? rowB * (size_t)C_OUT : 0) + t * 8;

  float rowSumA = 0.f, rowSqA = 0.f, rowSumB = 0.f, rowSqB = 0.f;
  int tileIdx = 0;
  for (int nb = 0; nb < NC_TILES; ++nb) {
    float acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;
#pragma unroll
    for (int kb = 0; kb < KB_TOT; ++kb) {
      if (tid == 0 && tileIdx >= 1 && tileIdx - 1 + NST < totalTiles) {
        const int ps_ = (tileIdx - 1) % NST;
        mb_wait(bars + 8u * (uint32_t)(NST + ps_), (uint32_t)(((tileIdx - 1) / NST) & 1));
        issueTile(tileIdx - 1 + NST, ps_);
      }
      __syncwarp();
      const int s = tileIdx % NST;
      mb_wait(bars + 8u * (uint32_t)s, (uint32_t)((tileIdx / NST) & 1));
      const uint32_t wT = sbase + (uint32_t)(s * W_STG);
      const uint4 sw = __ldg(sfW + (nb * KB_TOT + kb) * 8 + g);
      const uint32_t sb[8] = {sw.x, sw.x >> 16, sw.y, sw.y >> 16, sw.z, sw.z >> 16, sw.w, sw.w >> 16};
      const uint32_t sA = (kb & 1) ? (sfa[kb >> 1] >> 16) : sfa[kb >> 1];
      const uint32_t* a0 = xa[kb * 2 + 0];
      const uint32_t* a1 = xa[kb * 2 + 1];
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        uint32_t b0[4], b1[4];
        ldsm4(b0, wT + offB(p * 16, 0));
        ldsm4(b1, wT + offB(p * 16, 1));
        mx8<0>(acc[2 * p],     a0, b0[0], b0[1], sA, sb[2 * p]);
        mx8<0>(acc[2 * p + 1], a0, b0[2], b0[3], sA, sb[2 * p + 1]);
        mx8<1>(acc[2 * p],     a1, b1[0], b1[1], sA, sb[2 * p]);
        mx8<1>(acc[2 * p + 1], a1, b1[2], b1[3], sA, sb[2 * p + 1]);
      }
      fence_async_smem();
      __syncwarp();
      if (lane == 0) mb_arrive(bars + 8u * (uint32_t)(NST + s));
      ++tileIdx;
    }
    const float4 zb0 = zBias ? __ldg(reinterpret_cast<const float4*>(zBias + nb * 64 + t * 8)) : make_float4(0,0,0,0);
    const float4 zb1 = zBias ? __ldg(reinterpret_cast<const float4*>(zBias + nb * 64 + t * 8 + 4)) : make_float4(0,0,0,0);
    const float4 zb2 = zBias ? __ldg(reinterpret_cast<const float4*>(zBias + nb * 64 + 32 + t * 8)) : make_float4(0,0,0,0);
    const float4 zb3 = zBias ? __ldg(reinterpret_cast<const float4*>(zBias + nb * 64 + 32 + t * 8 + 4)) : make_float4(0,0,0,0);

    auto epil8 = [&](half* dst8, uint4 pw, uint4 gw, int qBase, int sub, float4 zbl, float4 zbh, float& rs, float& rq) {
      const uint32_t pss[4] = {pw.x, pw.y, pw.z, pw.w};
      const uint32_t gss[4] = {gw.x, gw.y, gw.z, gw.w};
      const float bz[8] = {zbl.x, zbl.y, zbl.z, zbl.w, zbh.x, zbh.y, zbh.z, zbh.w};
      uint32_t o[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 g2 = h2f(gss[k]);
        const float2 v  = h2f(pss[k]);
        const half2 h = __floats2half2_rn(v.x + (acc[qBase + k][sub] + bz[2*k]) * sigmT(g2.x),
                                          v.y + (acc[qBase + k][sub + 1] + bz[2*k+1]) * sigmT(g2.y));
        memcpy(&o[k], &h, 4);
        if constexpr (!OUT_NORM) {
          const float2 rf = __half22float2(h);
          rs += rf.x + rf.y;
          rq = fmaf(rf.x, rf.x, fmaf(rf.y, rf.y, rq));
        }
      }
      *reinterpret_cast<uint4*>(dst8) = make_uint4(o[0], o[1], o[2], o[3]);
    };
    auto accum8 = [&](uint4 pw, float& rs, float& rq) {
      const uint32_t pss[4] = {pw.x, pw.y, pw.z, pw.w};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 v = h2f(pss[k]);
        rs += v.x + v.y;
        rq = fmaf(v.x, v.x, fmaf(v.y, v.y, rq));
      }
    };
    auto epil8u = [&](half* dst8, uint4 pw, uint2 gu, int qBase, int sub, float4 zbl, float4 zbh, float& rs, float& rq) {
      const uint32_t pss[4] = {pw.x, pw.y, pw.z, pw.w};
      const uint32_t us[2] = {gu.x, gu.y};
      const float bz[8] = {zbl.x, zbl.y, zbl.z, zbl.w, zbh.x, zbh.y, zbh.z, zbh.w};
      uint32_t o[4];
      constexpr float INV254 = 1.f / 254.f;
      const float qn = __uint_as_float(0x7fc00000u);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const uint32_t b0 = (us[k >> 1] >> ((k & 1) * 16)) & 0xFFu;
        const uint32_t b1 = (us[k >> 1] >> ((k & 1) * 16 + 8)) & 0xFFu;
        const float g0 = (b0 == 0xFFu) ? qn : ((float)b0 * INV254);
        const float g1 = (b1 == 0xFFu) ? qn : ((float)b1 * INV254);
        const float2 v = h2f(pss[k]);
        const half2 h = __floats2half2_rn(v.x + (acc[qBase + k][sub] + bz[2*k]) * g0,
                                          v.y + (acc[qBase + k][sub + 1] + bz[2*k+1]) * g1);
        memcpy(&o[k], &h, 4);
        if constexpr (!OUT_NORM) {
          const float2 rf = __half22float2(h);
          rs += rf.x + rf.y;
          rq = fmaf(rf.x, rf.x, fmaf(rf.y, rf.y, rq));
        }
      }
      *reinterpret_cast<uint4*>(dst8) = make_uint4(o[0], o[1], o[2], o[3]);
    };
    if (liveA) {
      const uint4 pw0 = *reinterpret_cast<const uint4*>(prA + nb * 64 + 0);
      const uint4 pw1 = *reinterpret_cast<const uint4*>(prA + nb * 64 + 32);
      if constexpr (GATE_U8) {
        epil8u(prA + nb * 64 + 0,  pw0, *reinterpret_cast<const uint2*>(guA + nb * 64 + 0),  0, 0, zb0, zb1, rowSumA, rowSqA);
        epil8u(prA + nb * 64 + 32, pw1, *reinterpret_cast<const uint2*>(guA + nb * 64 + 32), 4, 0, zb2, zb3, rowSumA, rowSqA);
      } else {
        const uint4 gw0 = *reinterpret_cast<const uint4*>(grA + nb * 64 + 0);
        const uint4 gw1 = *reinterpret_cast<const uint4*>(grA + nb * 64 + 32);
        epil8(prA + nb * 64 + 0,  pw0, gw0, 0, 0, zb0, zb1, rowSumA, rowSqA);
        epil8(prA + nb * 64 + 32, pw1, gw1, 4, 0, zb2, zb3, rowSumA, rowSqA);
      }
    } else if constexpr (!OUT_NORM) {
      if (validA) {
        accum8(*reinterpret_cast<const uint4*>(prA + nb * 64 + 0), rowSumA, rowSqA);
        accum8(*reinterpret_cast<const uint4*>(prA + nb * 64 + 32), rowSumA, rowSqA);
      }
    }
    if (liveB) {
      const uint4 pw0 = *reinterpret_cast<const uint4*>(prB + nb * 64 + 0);
      const uint4 pw1 = *reinterpret_cast<const uint4*>(prB + nb * 64 + 32);
      if constexpr (GATE_U8) {
        epil8u(prB + nb * 64 + 0,  pw0, *reinterpret_cast<const uint2*>(guB + nb * 64 + 0),  0, 2, zb0, zb1, rowSumB, rowSqB);
        epil8u(prB + nb * 64 + 32, pw1, *reinterpret_cast<const uint2*>(guB + nb * 64 + 32), 4, 2, zb2, zb3, rowSumB, rowSqB);
      } else {
        const uint4 gw0 = *reinterpret_cast<const uint4*>(grB + nb * 64 + 0);
        const uint4 gw1 = *reinterpret_cast<const uint4*>(grB + nb * 64 + 32);
        epil8(prB + nb * 64 + 0,  pw0, gw0, 0, 2, zb0, zb1, rowSumB, rowSqB);
        epil8(prB + nb * 64 + 32, pw1, gw1, 4, 2, zb2, zb3, rowSumB, rowSqB);
      }
    } else if constexpr (!OUT_NORM) {
      if (validB) {
        accum8(*reinterpret_cast<const uint4*>(prB + nb * 64 + 0), rowSumB, rowSqB);
        accum8(*reinterpret_cast<const uint4*>(prB + nb * 64 + 32), rowSumB, rowSqB);
      }
    }
  }

  // Phase 3: emit statsOut (1-pass register reduction) or nextNorm (2-pass LN from L1-warm z).
  if constexpr (!OUT_NORM) {
    if (statsOut) {
      rowSumA += __shfl_xor_sync(~0u, rowSumA, 1); rowSumA += __shfl_xor_sync(~0u, rowSumA, 2);
      rowSqA  += __shfl_xor_sync(~0u, rowSqA, 1);  rowSqA  += __shfl_xor_sync(~0u, rowSqA, 2);
      rowSumB += __shfl_xor_sync(~0u, rowSumB, 1); rowSumB += __shfl_xor_sync(~0u, rowSumB, 2);
      rowSqB  += __shfl_xor_sync(~0u, rowSqB, 1);  rowSqB  += __shfl_xor_sync(~0u, rowSqB, 2);
      if (t == 0 && validA) {
        const float m = rowSumA * (1.f / (float)C_OUT);
        const float qNan = __int_as_float(0x7fc00000);
        statsOut[peA] = (!isfinite(m) || !isfinite(rowSqA))
            ? make_float2(qNan, qNan)
            : make_float2(m, rsqrtf(fmaxf(rowSqA * (1.f / (float)C_OUT) - m * m, 0.f) + 1e-5f));
      }
      if (t == 0 && validB) {
        const float m = rowSumB * (1.f / (float)C_OUT);
        const float qNan = __int_as_float(0x7fc00000);
        statsOut[peB] = (!isfinite(m) || !isfinite(rowSqB))
            ? make_float2(qNan, qNan)
            : make_float2(m, rsqrtf(fmaxf(rowSqB * (1.f / (float)C_OUT) - m * m, 0.f) + 1e-5f));
      }
    }
  } else {
    constexpr int Q = C_OUT / 128;  // 3
    float4 nw[Q], nb_[Q];
#pragma unroll
    for (int q = 0; q < Q; ++q) {
      const int c0 = q * 128 + lane * 4;
      nw[q] = nextW ? __ldg(reinterpret_cast<const float4*>(nextW + c0)) : make_float4(1,1,1,1);
      nb_[q] = nextB ? __ldg(reinterpret_cast<const float4*>(nextB + c0)) : make_float4(0,0,0,0);
    }
    for (int m = 0; m < 16; ++m) {
      const size_t pe = pairAt(row0 + (size_t)warp * 16u + (size_t)m);
      if (pe == SIZE_MAX) continue;
      float4 v[Q];
      float sum = 0.f;
#pragma unroll
      for (int q = 0; q < Q; ++q) {
        const int c0 = q * 128 + lane * 4;
        const uint2 u = *reinterpret_cast<const uint2*>(z + pe * (size_t)C_OUT + c0);
        const float2 a01 = h2f(u.x), a23 = h2f(u.y);
        v[q] = make_float4(a01.x, a01.y, a23.x, a23.y);
        sum += v[q].x + v[q].y + v[q].z + v[q].w;
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
      const float mean = sum * (1.f / (float)C_OUT);
      float var = 0.f;
#pragma unroll
      for (int q = 0; q < Q; ++q) {
        const float d0 = v[q].x - mean, d1 = v[q].y - mean, d2 = v[q].z - mean, d3 = v[q].w - mean;
        var = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, fmaf(d3, d3, var))));
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) var += __shfl_xor_sync(~0u, var, o);
      const float inv = rsqrtf(var * (1.f / (float)C_OUT) + 1e-5f);
      if (statsOut && lane == 0) statsOut[pe] = make_float2(mean, inv);
#pragma unroll
      for (int q = 0; q < Q; ++q) {
        const int c0 = q * 128 + lane * 4;
        const float r0 = (v[q].x - mean) * inv * nw[q].x + nb_[q].x;
        const float r1 = (v[q].y - mean) * inv * nw[q].y + nb_[q].y;
        const float r2 = (v[q].z - mean) * inv * nw[q].z + nb_[q].z;
        const float r3 = (v[q].w - mean) * inv * nw[q].w + nb_[q].w;
        if constexpr (std::is_same_v<TN, __nv_fp8_e4m3>) {
          *reinterpret_cast<uint32_t*>(nextNorm + pe * (size_t)C_OUT + c0) = e4x4(r0, r1, r2, r3);
        } else {
          const half2 h0 = __floats2half2_rn(r0, r1), h1 = __floats2half2_rn(r2, r3);
          uint2 out2; memcpy(&out2.x, &h0, 4); memcpy(&out2.y, &h1, 4);
          *reinterpret_cast<uint2*>(nextNorm + pe * (size_t)C_OUT + c0) = out2;
        }
      }
    }
  }
#else
  (void)tmW; (void)sfW; (void)prod; (void)cnScale; (void)cnOffset; (void)zBias;
  (void)gate; (void)pairMask; (void)z; (void)nextNorm; (void)nextW; (void)nextB;
  (void)statsOut; (void)rows; (void)ps; (void)gn; (void)gnp; (void)gateU8;
#endif
}

bool ready(bool capturing) {
#if !TO8_12_TOOLKIT
  (void)capturing;
  return false;
#else
  static thread_local int st[64];
  static thread_local bool initd = false;
  if (!initd) { for (int i = 0; i < 64; ++i) st[i] = -1; initd = true; }
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void)cudaGetLastError(); return false; }
  if (st[dev] >= 0) return st[dev] == 1;
  if (capturing) return false;
  int maj = 0, minr = 0, maxSmem = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&maxSmem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
    (void)cudaGetLastError(); st[dev] = 0; return false;
  }
  const int cc = maj * 10 + minr;
  if ((cc != 120 && cc != 121) || (size_t)maxSmem < SMEM_BYTES) { st[dev] = 0; return false; }
  cudaFuncAttributes pa{};
  if (cudaFuncGetAttributes(&pa, to8ProbeK) != cudaSuccess || pa.maxThreadsPerBlock != 32 ||
      pa.sharedSizeBytes < 2048 || pa.numRegs <= 4 || pa.ptxVersion != cc || pa.binaryVersion != cc) {
    (void)cudaGetLastError(); st[dev] = 0; return false;
  }
  if (!resolveTmaEncoder()) { st[dev] = 0; return false; }
  auto prep = [&](auto k) {
    cudaFuncAttributes ka{};
    int per = 0;
    if (cudaFuncGetAttributes(&ka, k) != cudaSuccess || ka.numRegs <= 4 || ka.binaryVersion != cc) {
      (void)cudaGetLastError(); return false;
    }
    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_BYTES) != cudaSuccess ||
        cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared) != cudaSuccess ||
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, k, 128, SMEM_BYTES) != cudaSuccess) {
      (void)cudaGetLastError(); return false;
    }
    return per >= 2;
  };
  if (!prep(triOut8_12K<half, false>) || !prep(triOut8_12K<half, true>) || !prep(triOut8_12K<__nv_fp8_e4m3, true>)
#if LF_RFD4P_T2_U8_SM12
      || !prep(triOut8_12K<half, false, true>) || !prep(triOut8_12K<half, true, true>) || !prep(triOut8_12K<__nv_fp8_e4m3, true, true>)
#endif
  ) {
    st[dev] = 0; return false;
  }
  st[dev] = 1;
  return true;
#endif
}

bool packWeights(const float* wz, uint8_t* w8, uint4* sfW, PackedW& out, cudaStream_t stream) {
  if (!wz || !w8 || !sfW || !ready(false)) return false;
  if (cudaPeekAtLastError() != cudaSuccess) return false;
  packWoutRfd4pK<<<1, 256, 0, stream>>>(wz, w8, sfW);
  if (cudaPeekAtLastError() != cudaSuccess) { (void)cudaGetLastError(); return false; }
  auto fn = resolveTmaEncoder();
  const cuuint64_t dims[2] = {(cuuint64_t)C_IN, (cuuint64_t)C_OUT};
  const cuuint64_t strides[1] = {(cuuint64_t)C_IN};
  const cuuint32_t box[2] = {64u, 64u};
  const cuuint32_t elem[2] = {1u, 1u};
  if (fn(&out.tmW, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, w8, dims, strides, box, elem,
         CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
         CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) {
    if (cudaStreamSynchronize(stream) != cudaSuccess) (void)cudaGetLastError();
    return false;
  }
  out.w8 = w8; out.sfW = sfW;
  return true;
}

bool launch(const PackedW& pw,
            const half* prod, const float* cnScale, const float* cnOffset,
            const float* zBias, const half* gate, const float* pairMask, half* z,
            void* nextNorm, bool nextIsF8, const float* nextW, const float* nextB,
            float2* statsOut, size_t rows, size_t ps, unsigned gn, unsigned gnp,
            cudaStream_t stream, const uint8_t* gateU8) {
  if (!prod || (!gate && !gateU8) || !z || rows == 0 || !ready(true)) return false;
  if (cudaPeekAtLastError() != cudaSuccess) return false;
  const unsigned grid = (unsigned)((rows + (size_t)R_ROWS - 1u) / (size_t)R_ROWS);
#if LF_RFD4P_T2_U8_SM12
  if (gateU8) {
    if (!nextNorm) {
      triOut8_12K<half, false, true><<<grid, 128, SMEM_BYTES, stream>>>(
          pw.tmW, pw.sfW, prod, cnScale, cnOffset, zBias, nullptr, pairMask, z,
          (half*)nullptr, nullptr, nullptr, statsOut, rows, ps, gn, gnp, gateU8);
    } else if (nextIsF8) {
      triOut8_12K<__nv_fp8_e4m3, true, true><<<grid, 128, SMEM_BYTES, stream>>>(
          pw.tmW, pw.sfW, prod, cnScale, cnOffset, zBias, nullptr, pairMask, z,
          (__nv_fp8_e4m3*)nextNorm, nextW, nextB, statsOut, rows, ps, gn, gnp, gateU8);
    } else {
      triOut8_12K<half, true, true><<<grid, 128, SMEM_BYTES, stream>>>(
          pw.tmW, pw.sfW, prod, cnScale, cnOffset, zBias, nullptr, pairMask, z,
          (half*)nextNorm, nextW, nextB, statsOut, rows, ps, gn, gnp, gateU8);
    }
  } else
#endif
  if (!nextNorm) {
    triOut8_12K<half, false><<<grid, 128, SMEM_BYTES, stream>>>(
        pw.tmW, pw.sfW, prod, cnScale, cnOffset, zBias, gate, pairMask, z,
        (half*)nullptr, nullptr, nullptr, statsOut, rows, ps, gn, gnp);
  } else if (nextIsF8) {
    triOut8_12K<__nv_fp8_e4m3, true><<<grid, 128, SMEM_BYTES, stream>>>(
        pw.tmW, pw.sfW, prod, cnScale, cnOffset, zBias, gate, pairMask, z,
        (__nv_fp8_e4m3*)nextNorm, nextW, nextB, statsOut, rows, ps, gn, gnp);
  } else {
    triOut8_12K<half, true><<<grid, 128, SMEM_BYTES, stream>>>(
        pw.tmW, pw.sfW, prod, cnScale, cnOffset, zBias, gate, pairMask, z,
        (half*)nextNorm, nextW, nextB, statsOut, rows, ps, gn, gnp);
  }
  if (cudaPeekAtLastError() != cudaSuccess) { (void)cudaGetLastError(); return false; }
  return true;
}

}  // namespace triout8_12
}  // namespace rfd4p
#endif
