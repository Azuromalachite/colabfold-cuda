// triin8_12_tu.cu - Blackwell (sm_120a / sm_121a) row-stationary single-pass MXFP8 Triangle Input
// for RFD4-Proteina (C=384, H=256, BM=192, BN=128, 3x4w, ST=3, FP16 a/b/t2 outputs).
// Zero edits to af3/ or triout.cuh; strictly guarded by __CUDA_ARCH_FEAT_SM120_ALL / SM121_ALL.
#include "triin8_12.h"
#if LF_RFD4P_TRIIN8
#include <cuda_fp8.h>
#include <cmath>
#include <cstring>
#include <atomic>
#include <cuda_bf16.h>
#include <map>
#include <mutex>

namespace rfd4p {
namespace triin8_12 {

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080 && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1208)
#define TI8_12_TOOLKIT 1
#else
#define TI8_12_TOOLKIT 0
#endif
#if TI8_12_TOOLKIT && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210) && \
    (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
#define TI8_12_DEV 1
static __global__ void __launch_bounds__(32) triin8ProbeK(int* out) {
  __shared__ int s[512];
  s[threadIdx.x & 511] = (int)threadIdx.x;
  __syncthreads();
  if (out) *out = s[threadIdx.x & 511];
}
#else
#define TI8_12_DEV 0
static __global__ void triin8ProbeK(int* out) { (void)out; }
#endif

static_assert((B_BYTES & 511u) == 0 && (X_BYTES & 511u) == 0, "SWIZZLE_64B 512B alignment");
static_assert(SMEM_BYTES <= 101376u, "sm_120a 1-CTA/SM SMEM cap");
static_assert(B_BYTES >= (size_t)NK64 * BM * 2u, "sSfX fits in stage ST-1");
static_assert(ST < NK64, "initial prefetch fits inside tile 0");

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

static bool encode2D64B(CUtensorMap* out, const uint8_t* ptr, int cols, int rows, uint32_t boxRows) {
  TmaEncodeFn fn = resolveTmaEncoder();
  if (!fn || !out || !ptr || (((uintptr_t)ptr) & 15u) != 0u || cols <= 0 || (cols & 15) != 0 || rows <= 0)
    return false;
  const cuuint64_t dims[2] = { (cuuint64_t)cols, (cuuint64_t)rows };
  const cuuint64_t strides[1] = { (cuuint64_t)cols };
  const cuuint32_t box[2] = { 64u, boxRows };
  const cuuint32_t elem[2] = { 1u, 1u };
  const CUresult r = fn(out, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<uint8_t*>(ptr),
                        dims, strides, box, elem,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
                        CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return r == CUDA_SUCCESS;
}

__device__ __forceinline__ float qnanF() { return __uint_as_float(0x7fc00000u); }

__device__ __forceinline__ uint32_t ue8m0Of(float amax) {
  if (!isfinite(amax)) return 0xFFu;
  uint32_t u;
  memcpy(&u, &amax, 4);
  const int code = (int)((u >> 23) & 0xFFu) - 8 + ((u & 0x7FFFFFu) > 0x600000u);
  return (uint32_t)(code < 1 ? 1 : code > 253 ? 253 : code);
}

__device__ __forceinline__ float ue8m0Inv(uint32_t code) {
  if (code == 0xFFu) return qnanF();
  const uint32_t b = (254u - code) << 23;
  float f;
  memcpy(&f, &b, 4);
  return f;
}

#if TI8_12_DEV
constexpr uint64_t RHAD64_SIGNS = 0x9669A55AC33C5AA5ULL;
__device__ __forceinline__ void wht64_reg2(float& v0, float& v1, int lane) {
  const int c0 = (lane & 31) * 2;
  if (((RHAD64_SIGNS >> c0) & 1ULL) == 0ULL) v0 = -v0;
  if (((RHAD64_SIGNS >> (c0 + 1)) & 1ULL) == 0ULL) v1 = -v1;
  const float a = v0 + v1, b = v0 - v1;
  v0 = a; v1 = b;
#pragma unroll
  for (int m = 1; m <= 16; m <<= 1) {
    const bool hi = (lane & m) != 0;
    const float o0 = __shfl_xor_sync(0xffffffffu, v0, m);
    const float o1 = __shfl_xor_sync(0xffffffffu, v1, m);
    v0 = hi ? (o0 - v0) : (v0 + o0);
    v1 = hi ? (o1 - v1) : (v1 + o1);
  }
  v0 *= 0.125f;
  v1 *= 0.125f;
}
__device__ __forceinline__ float sigmH(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return fmaf(0.5f, t, 0.5f);
}
__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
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
  asm volatile("{\n .reg .pred P1;\n L:\n mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n @P1 bra D;\n bra L;\n D:\n }\n"
               :: "r"(b), "r"(par) : "memory");
}
__device__ __forceinline__ void tma2(uint32_t dst, const CUtensorMap* m, uint32_t bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void ldsm4(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
template <int BID>
__device__ __forceinline__ void mx8(float* c, const uint32_t* a, uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  asm("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%11,0}, %12, {%11,0};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "n"(BID), "r"(sfb));
}
__device__ __forceinline__ uint32_t e4x2(float a, float b) {
  return (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ uint32_t ldCsU32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void stCsU4(uint4* p, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ void stCsU2(uint2* p, uint2 v) {
  asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" :: "l"(p), "r"(v.x), "r"(v.y) : "memory");
}
__device__ __forceinline__ void swapBit8(uint16_t (&x)[8], int bitMask, int xorLane, int lane) {
  const bool hi = (lane & xorLane) != 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    if ((i & bitMask) == 0) {
      const int j = i | bitMask;
      const uint32_t send = (uint32_t)(hi ? x[i] : x[j]);
      const uint32_t recv = __shfl_xor_sync(0xffffffffu, send, xorLane);
      if (hi) x[i] = (uint16_t)recv;
      else    x[j] = (uint16_t)recv;
    }
  }
}
__device__ __forceinline__ void transpose8x8_u16(uint16_t (&x)[8], int lane) {
  swapBit8(x, 1, 4, lane);
  swapBit8(x, 2, 8, lane);
  swapBit8(x, 4, 16, lane);
}
#endif

static __global__ void __launch_bounds__(256)
packTriIn8K(const float* __restrict__ ap, const float* __restrict__ ag,
            const float* __restrict__ bp, const float* __restrict__ bg,
            const float* __restrict__ gl, const float* __restrict__ lnW,
            int raw, uint8_t* __restrict__ w8, uint16_t* __restrict__ sfW) {
#if TI8_12_DEV
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= W_ROWS * NK64) return;
  const int rowTot = idx % W_ROWS, kb = idx / W_ROWS;
  const int t = rowTot >> 7, cl = rowTot & 127;
  const float* srcRow = nullptr;
  if (t < NAB_T) {
    // 4 warps x 32 cols = [16 cols Wp (8 interleaved a/b ch), 16 cols Wg (8 interleaved a/b ch)]
    const int seg = cl >> 4, i = cl & 15;
    const int grp = seg >> 1, isGate = seg & 1;
    const int ch = t * 32 + grp * 8 + (i >> 1);
    const bool isB = (i & 1) != 0;
    const float* mat = isB ? (isGate ? bg : bp) : (isGate ? ag : ap);
    srcRow = mat + (size_t)ch * C_DIM;
  } else {
    srcRow = gl + (size_t)((t - NAB_T) * 128 + cl) * C_DIM;
  }
  float v[64];
  bool nfAny = false;
#pragma unroll
  for (int k = 0; k < 64; ++k) {
    float val = srcRow[kb * 64 + k];
    if (raw) val *= lnW[kb * 64 + k];
    if (!isfinite(val)) nfAny = true;
    if (((RHAD64_SIGNS >> k) & 1ULL) == 0ULL) val = -val;
    v[k] = val;
  }
#pragma unroll
  for (int step = 1; step < 64; step <<= 1) {
#pragma unroll
    for (int k = 0; k < 64; ++k) {
      if ((k & step) == 0) {
        const float a = v[k], b = v[k | step];
        v[k] = a + b;
        v[k | step] = a - b;
      }
    }
  }
  float m0 = 0.f, m1 = 0.f;
  bool nf0 = nfAny, nf1 = nfAny;
#pragma unroll
  for (int k = 0; k < 64; ++k) {
    const float val = v[k] * 0.125f;
    v[k] = val;
    if (k < 32) {
      if (!isfinite(val)) nf0 = true;
      else m0 = fmaxf(m0, fabsf(val));
    } else {
      if (!isfinite(val)) nf1 = true;
      else m1 = fmaxf(m1, fabsf(val));
    }
  }
  const uint32_t c0 = nf0 ? 0xFFu : ue8m0Of(m0);
  const uint32_t c1 = nf1 ? 0xFFu : ue8m0Of(m1);
  const float inv0 = ue8m0Inv(c0), inv1 = ue8m0Inv(c1);
  uint8_t* dst = w8 + (size_t)rowTot * C_DIM + kb * 64;
#pragma unroll
  for (int k = 0; k < 32; ++k) {
    const float s = v[k] * inv0;
    dst[k] = nf0 ? (uint8_t)0x7Fu : (uint8_t)__nv_cvt_float_to_fp8(s, __NV_SATFINITE, __NV_E4M3);
  }
#pragma unroll
  for (int k = 32; k < 64; ++k) {
    const float s = v[k] * inv1;
    dst[k] = nf1 ? (uint8_t)0x7Fu : (uint8_t)__nv_cvt_float_to_fp8(s, __NV_SATFINITE, __NV_E4M3);
  }
  sfW[((size_t)t * NK64 + kb) * BN + cl] = (uint16_t)(c0 | (c1 << 8));
#else
  (void)ap; (void)ag; (void)bp; (void)bg; (void)gl; (void)lnW; (void)raw; (void)w8; (void)sfW;
#endif
}

template <bool RAW, bool OUT_F8 = false, bool TRANS_AB = false, bool T2_U8 = false>
static __global__ void __launch_bounds__(384, 1)
triIn8_12K(const __grid_constant__ CUtensorMap tmW,
           const half* __restrict__ X, const float* __restrict__ mask,
           const uint16_t* __restrict__ sfW,
           half* __restrict__ a, half* __restrict__ b, half* __restrict__ t2,
           size_t pp, size_t cs, const float2* __restrict__ stats,
           const float* __restrict__ lnW, const float* __restrict__ lnB,
           unsigned gn, unsigned gnp, uint8_t* __restrict__ a8 = nullptr, uint8_t* __restrict__ b8 = nullptr,
           float abScale = 1.f, uint8_t* __restrict__ t2u8 = nullptr) {
#if TI8_12_DEV
  constexpr int NW = 12, WM_W = 3, WN_W = 4;
  constexpr int WM = BM / WM_W;  // 64
  constexpr int WN = BN / WN_W;  // 32
  constexpr int MT = WM / 16;    // 4
  constexpr int NT = WN / 8;     // 4
  constexpr uint32_t B_B = (uint32_t)B_BYTES;
  constexpr uint32_t X_B = (uint32_t)X_BYTES;

  extern __shared__ __align__(512) uint8_t smraw[];
  const uint32_t s0 = su(smraw), pad = (512u - (s0 & 511u)) & 511u, sbase = s0 + pad;
  uint8_t* sWraw = smraw + pad;
  const uint32_t sWbase = sbase;
  const uint32_t sXbase = sWbase + (uint32_t)(ST * B_B);
  uint8_t* sX = sWraw + (size_t)ST * B_B;
  uint16_t* sSfX = reinterpret_cast<uint16_t*>(sWraw + (size_t)(ST - 1) * B_B);
  const uint32_t bars = sXbase + X_B;

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp >> 2, wn = warp & 3;
  const size_t row0 = (size_t)blockIdx.x * BM;
  const int gSteps = NTOT_T * NK64;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      mb_init(bars + 8 * s, 1);
      mb_init(bars + 8 * (ST + s), NW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  auto issueTK = [&](int s, int ti, int kb) {
    const uint32_t st = sWbase + (uint32_t)(s * B_B), fb = bars + (uint32_t)(8 * s);
    mb_expect(fb, B_B);
    tma2(st, &tmW, fb, kb * 64, ti * BN);
  };
  if (tid == 0) {
#pragma unroll
    for (int gs = 0; gs < ST - 1; ++gs) if (gs < gSteps) issueTK(gs, 0, gs);
  }

  auto pairOf = [&](size_t q, size_t& pr) -> bool {
    if (q >= pp) return false;
    if (!gnp) { pr = q; return true; }
    const unsigned iq = (unsigned)q / gnp, jq = (unsigned)q - iq * gnp;
    if (iq >= gn || jq >= gn) return false;
    if constexpr (TRANS_AB) pr = (size_t)jq * gn + iq;
    else                    pr = (size_t)iq * gn + jq;
    return true;
  };

  float sc0[NK64], sc1[NK64], of0[NK64], of1[NK64];
  if constexpr (RAW) {
#pragma unroll
    for (int kb = 0; kb < NK64; ++kb) {
      const int c = kb * 64 + lane * 2;
      const float2 o2 = lnB ? __ldg(reinterpret_cast<const float2*>(lnB + c)) : make_float2(0.f, 0.f);
      // RAW applies centering, lnW, and lnB in the activation prologue; packed weights remain unscaled.
      const float2 s2 = lnW ? __ldg(reinterpret_cast<const float2*>(lnW + c)) : make_float2(1.f, 1.f);
      sc0[kb] = s2.x; sc1[kb] = s2.y; of0[kb] = o2.x; of1[kb] = o2.y;
    }
  }

  constexpr int RPW = BM / NW;  // 16
  for (int rp = 0; rp < RPW; ++rp) {
    const int r = warp + rp * NW;
    const size_t q = row0 + (size_t)r;
    size_t pr = 0;
    const bool real = pairOf(q, pr);
    float v0[NK64], v1[NK64];
    float mean = 0.f, inv = 1.f;
    bool badRow = false;
    if (real) {
      const uint32_t* xp = reinterpret_cast<const uint32_t*>(X + pr * (size_t)C_DIM);
#pragma unroll
      for (int kb = 0; kb < NK64; ++kb) {
        const uint32_t u = ldCsU32(xp + kb * 32 + lane);
        const float2 f = __half22float2(*reinterpret_cast<const half2*>(&u));
        v0[kb] = f.x; v1[kb] = f.y;
        if (!isfinite(f.x) || !isfinite(f.y)) badRow = true;
      }
      if constexpr (RAW) {
        const float2 st = __ldg(stats + pr);
        mean = st.x; inv = st.y;
        if (!isfinite(mean) || !isfinite(inv)) badRow = true;
      }
    } else {
#pragma unroll
      for (int kb = 0; kb < NK64; ++kb) { v0[kb] = 0.f; v1[kb] = 0.f; }
    }
    const int swRow = (r >> 1) & 3;
    const int ch16 = lane >> 3, in16 = (lane & 7) * 2;
    const int swCol = ((ch16 ^ swRow) << 4) + in16;
#pragma unroll
    for (int kb = 0; kb < NK64; ++kb) {
      float y0 = v0[kb], y1 = v1[kb];
      if constexpr (RAW) {
        if (real) {
          y0 = fmaf((y0 - mean) * inv, sc0[kb], of0[kb]);
          y1 = fmaf((y1 - mean) * inv, sc1[kb], of1[kb]);
          if (!isfinite(y0) || !isfinite(y1)) badRow = true;
        }
      }
      wht64_reg2(y0, y1, lane);
      if (real && (!isfinite(y0) || !isfinite(y1))) badRow = true;
      float m = fmaxf(fabsf(y0), fabsf(y1));
      if (real && badRow) m = qnanF();
      m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
      m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
      m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 4));
      m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 8));
      const bool myBad = __any_sync(0xffffffffu, real && badRow) != 0;
      const uint32_t code = myBad ? 0xFFu : ue8m0Of(m);
      const float invS = myBad ? 0.f : ue8m0Inv(code);
      const uint32_t q16 = myBad ? 0x7F7Fu : e4x2(y0 * invS, y1 * invS);
      const uint32_t peer = __shfl_xor_sync(0xffffffffu, q16, 1);
      if ((lane & 1) == 0)
        *reinterpret_cast<uint32_t*>(sX + kb * (BM * 64) + r * 64 + swCol) = q16 | (peer << 16);
      const uint32_t c0 = __shfl_sync(0xffffffffu, code, 0), c1 = __shfl_sync(0xffffffffu, code, 16);
      if (lane == 0) sSfX[kb * BM + r] = (uint16_t)(c0 | (c1 << 8));
    }
  }
  __syncthreads();

  uint32_t sA[NK64][MT];
  const int rA0 = wm * WM + g + ((lane & 1) << 3);
#pragma unroll
  for (int kb = 0; kb < NK64; ++kb)
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) sA[kb][mt] = (uint32_t)sSfX[kb * BM + rA0 + mt * 16];
  fence_async_smem();
  __syncthreads();

  if (tid == 0 && (ST - 1) < gSteps) issueTK(ST - 1, 0, ST - 1);

  float msk[MT][2];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      size_t pr = 0;
      msk[mt][h] = pairOf(row0 + (size_t)(wm * WM + mt * 16 + g + h * 8), pr)
                       ? (mask ? __ldg(mask + pr) : 1.f)
                       : 0.f;
    }

  auto offA = [&](int kb, int mt, int kk) -> uint32_t {
    const int row = wm * WM + mt * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ch16 = kk * 2 + (lane >> 4);
    return (uint32_t)(kb * (BM * 64) + row * 64 + ((ch16 ^ ((row >> 1) & 3)) << 4));
  };
  auto offB = [&](int np_, int kk) -> uint32_t {
    const int row = wn * WN + np_ * 8 + (lane >> 4) * 8 + (lane & 7);
    const int ch16 = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 64 + ((ch16 ^ ((row >> 1) & 3)) << 4));
  };
  auto turn = [&](uint32_t (&w)[4]) {
    const bool o1 = lane & 1, o2 = lane & 2;
    const uint32_t r0 = __shfl_xor_sync(0xffffffffu, o1 ? w[0] : w[1], 1), r1 = __shfl_xor_sync(0xffffffffu, o1 ? w[2] : w[3], 1);
    if (o1) { w[0] = r0; w[2] = r1; } else { w[1] = r0; w[3] = r1; }
    const uint32_t s0 = __shfl_xor_sync(0xffffffffu, o2 ? w[0] : w[2], 2), s1 = __shfl_xor_sync(0xffffffffu, o2 ? w[1] : w[3], 2);
    if (o2) { w[0] = s0; w[1] = s1; } else { w[2] = s0; w[3] = s1; }
  };

  const int rB0 = wn * WN + g;
  uint32_t sB[NT];
  int curS = 0, prvS = 0, nxtTi = 0, nxtKb = ST, gs = 0;
  uint32_t curPar = 0, prvPar = 0;

  for (int ti = 0; ti < NTOT_T; ++ti) {
    float af[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
      for (int j = 0; j < NT; ++j) af[i][j][0] = af[i][j][1] = af[i][j][2] = af[i][j][3] = 0.f;

#pragma unroll
    for (int kb = 0; kb < NK64; ++kb) {
      if (tid == 0 && gs >= 1 && nxtTi < NTOT_T) {
        mb_wait(bars + 8 * (ST + prvS), prvPar);
        issueTK(prvS, nxtTi, nxtKb);
        if (++nxtKb == NK64) { nxtKb = 0; ++nxtTi; }
      }
      const uint16_t* pB = sfW + ((size_t)ti * NK64 + kb) * BN + rB0;
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) sB[nt] = (uint32_t)__ldg(pB + nt * 8);
      __syncwarp();
      mb_wait(bars + 8 * curS, curPar);
      const uint32_t bT = sWbase + (uint32_t)(curS * B_B);
      uint32_t bReg[NT][2], aReg[2][4];
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
        for (int np_ = 0; np_ < NT; np_ += 2) {
          uint32_t r[4];
          ldsm4(r, bT + offB(np_, kk));
          bReg[np_][0] = r[0]; bReg[np_][1] = r[1];
          bReg[np_ + 1][0] = r[2]; bReg[np_ + 1][1] = r[3];
        }
        ldsm4(aReg[0], sXbase + offA(kb, 0, kk));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const int cur = mt & 1, nxt = cur ^ 1;
          if (mt + 1 < MT) ldsm4(aReg[nxt], sXbase + offA(kb, mt + 1, kk));
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            if (kk == 0) mx8<0>(af[mt][nt], aReg[cur], bReg[nt][0], bReg[nt][1], sA[kb][mt], sB[nt]);
            else         mx8<1>(af[mt][nt], aReg[cur], bReg[nt][0], bReg[nt][1], sA[kb][mt], sB[nt]);
          }
        }
      }
      fence_async_smem();
      __syncwarp();
      if (lane == 0) mb_arrive(bars + 8 * (ST + curS));
      prvS = curS; prvPar = curPar;
      if (++curS == ST) { curS = 0; curPar ^= 1u; }
      ++gs;
    }

    if (ti < NAB_T) {
      const int chBase = ti * 32 + wn * 8;
      const size_t qStore = row0 + (size_t)(wm * WM + g * 8);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        if constexpr (OUT_F8) {
          uint16_t xab[8];
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            const float* p = af[mt][j];
            const float* q = af[mt][j + 2];
            const float m0 = msk[mt][0] * abScale, m1 = msk[mt][1] * abScale;
            const uint8_t a0 = (uint8_t)__nv_cvt_float_to_fp8(p[0] * sigmH(q[0]) * m0, __NV_SATFINITE, __NV_E4M3);
            const uint8_t b0 = (uint8_t)__nv_cvt_float_to_fp8(p[1] * sigmH(q[1]) * m0, __NV_SATFINITE, __NV_E4M3);
            const uint8_t a1 = (uint8_t)__nv_cvt_float_to_fp8(p[2] * sigmH(q[2]) * m1, __NV_SATFINITE, __NV_E4M3);
            const uint8_t b1 = (uint8_t)__nv_cvt_float_to_fp8(p[3] * sigmH(q[3]) * m1, __NV_SATFINITE, __NV_E4M3);
            xab[mt * 2 + 0] = (uint16_t)a0 | ((uint16_t)b0 << 8);
            xab[mt * 2 + 1] = (uint16_t)a1 | ((uint16_t)b1 << 8);
          }
          transpose8x8_u16(xab, lane);
          if (qStore < cs) {
            const size_t ch = (size_t)(chBase + j * 4 + tig);
            const uint32_t aLo = (uint32_t)(xab[0] & 0xFFu) | ((uint32_t)(xab[1] & 0xFFu) << 8)
                               | ((uint32_t)(xab[2] & 0xFFu) << 16) | ((uint32_t)(xab[3] & 0xFFu) << 24);
            const uint32_t aHi = (uint32_t)(xab[4] & 0xFFu) | ((uint32_t)(xab[5] & 0xFFu) << 8)
                               | ((uint32_t)(xab[6] & 0xFFu) << 16) | ((uint32_t)(xab[7] & 0xFFu) << 24);
            const uint32_t bLo = (uint32_t)(xab[0] >> 8) | ((uint32_t)(xab[1] >> 8) << 8)
                               | ((uint32_t)(xab[2] >> 8) << 16) | ((uint32_t)(xab[3] >> 8) << 24);
            const uint32_t bHi = (uint32_t)(xab[4] >> 8) | ((uint32_t)(xab[5] >> 8) << 8)
                               | ((uint32_t)(xab[6] >> 8) << 16) | ((uint32_t)(xab[7] >> 8) << 24);
            stCsU2(reinterpret_cast<uint2*>(a8 + ch * cs + qStore), make_uint2(aLo, aHi));
            stCsU2(reinterpret_cast<uint2*>(b8 + ch * cs + qStore), make_uint2(bLo, bHi));
          }
        } else {
          uint16_t xa[8], xb[8];
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            const float* p = af[mt][j];
            const float* q = af[mt][j + 2];
            const float m0 = msk[mt][0], m1 = msk[mt][1];
            xa[mt * 2 + 0] = __half_as_ushort(__float2half_rn(p[0] * sigmH(q[0]) * m0));
            xb[mt * 2 + 0] = __half_as_ushort(__float2half_rn(p[1] * sigmH(q[1]) * m0));
            xa[mt * 2 + 1] = __half_as_ushort(__float2half_rn(p[2] * sigmH(q[2]) * m1));
            xb[mt * 2 + 1] = __half_as_ushort(__float2half_rn(p[3] * sigmH(q[3]) * m1));
          }
          transpose8x8_u16(xa, lane);
          transpose8x8_u16(xb, lane);
          if (qStore < cs) {
            const size_t ch = (size_t)(chBase + j * 4 + tig);
            const uint4 va = make_uint4((uint32_t)xa[0] | ((uint32_t)xa[1] << 16),
                                        (uint32_t)xa[2] | ((uint32_t)xa[3] << 16),
                                        (uint32_t)xa[4] | ((uint32_t)xa[5] << 16),
                                        (uint32_t)xa[6] | ((uint32_t)xa[7] << 16));
            const uint4 vb = make_uint4((uint32_t)xb[0] | ((uint32_t)xb[1] << 16),
                                        (uint32_t)xb[2] | ((uint32_t)xb[3] << 16),
                                        (uint32_t)xb[4] | ((uint32_t)xb[5] << 16),
                                        (uint32_t)xb[6] | ((uint32_t)xb[7] << 16));
            stCsU4(reinterpret_cast<uint4*>(a + ch * cs + qStore), va);
            stCsU4(reinterpret_cast<uint4*>(b + ch * cs + qStore), vb);
          }
        }
      }
    } else {
      const int cDst = (ti - NAB_T) * 128 + wn * 32 + tig * 8;
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const size_t qBaseMt = row0 + (size_t)(wm * WM + mt * 16);
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
          const size_t qRow = qBaseMt + (size_t)(hr * 8 + g);
          uint32_t hw[4];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float* fv = af[mt][j];
            const __half2 h = (hr == 0) ? __floats2half2_rn(fv[0], fv[1]) : __floats2half2_rn(fv[2], fv[3]);
            memcpy(&hw[j], &h, 4);
          }
          turn(hw);
          if constexpr (T2_U8) {
            auto packU8 = [](uint32_t h2w) -> uint32_t {
              const float2 f = __half22float2(*reinterpret_cast<const half2*>(&h2w));
              uint32_t b0 = !(f.x == f.x) ? 0xFFu : (uint32_t)min(254, max(0, __float2int_rn(sigmH(f.x) * 254.f)));
              uint32_t b1 = !(f.y == f.y) ? 0xFFu : (uint32_t)min(254, max(0, __float2int_rn(sigmH(f.y) * 254.f)));
              return b0 | (b1 << 8);
            };
            const uint32_t uLo = packU8(hw[0]) | (packU8(hw[1]) << 16);
            const uint32_t uHi = packU8(hw[2]) | (packU8(hw[3]) << 16);
            if (qRow < pp) {
              if constexpr (TRANS_AB) {
                const unsigned iq = (unsigned)qRow / gnp, jq = (unsigned)qRow - iq * gnp;
                if (iq < gn && jq < gn) {
                  const size_t qOrig = (size_t)jq * gnp + iq;
                  stCsU2(reinterpret_cast<uint2*>(t2u8 + qOrig * (size_t)C_DIM + cDst), make_uint2(uLo, uHi));
                }
              } else {
                stCsU2(reinterpret_cast<uint2*>(t2u8 + qRow * (size_t)C_DIM + cDst), make_uint2(uLo, uHi));
              }
            }
          } else {
          if constexpr (TRANS_AB) {
            if (qRow < pp) {
              const unsigned iq = (unsigned)qRow / gnp, jq = (unsigned)qRow - iq * gnp;
              if (iq < gn && jq < gn) {
                const size_t qOrig = (size_t)jq * gnp + iq;
                stCsU4(reinterpret_cast<uint4*>(t2 + qOrig * (size_t)C_DIM + cDst),
                       make_uint4(hw[0], hw[1], hw[2], hw[3]));
              }
            }
          } else {
            if (qRow < pp) {
              stCsU4(reinterpret_cast<uint4*>(t2 + qRow * (size_t)C_DIM + cDst),
                     make_uint4(hw[0], hw[1], hw[2], hw[3]));
            }
          }
          }
        }
      }
    }
  }
#else
  (void)tmW; (void)X; (void)mask; (void)sfW; (void)a; (void)b; (void)t2;
  (void)pp; (void)cs; (void)stats; (void)lnW; (void)lnB; (void)gn; (void)gnp; (void)t2u8; (void)a8; (void)b8; (void)abScale;
#endif
}


// ==================== BM=96 3x4o2 MXFP8 R8 + nperm32 + LDG_B ====================
#if LF_RFD4P_TRIIN8_MX8_96
inline constexpr int M_BM = 96;
inline constexpr size_t M_SMEM = (size_t)M_BM * C_DIM + (size_t)NK64 * M_BM * sizeof(uint16_t); // 38,016 B (2 CTAs/SM = 76,032 B <= 101,376 B)
static_assert(M_SMEM * 2u <= 101376u, "2 CTAs/SM fits sm_120a opt-in");

__host__ __device__ __forceinline__ int m_nperm32(int c) {
  const int b = c & ~31, p = c & 31, nt = p >> 3, tig = (p >> 1) & 3, e = p & 1;
  return b + (tig << 3) + (nt << 1) + e;
}

#if TI8_12_DEV
__device__ __forceinline__ uint4 m_ldCsU4(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ uint4 m_ldNcU4(const uint4* p) {
  uint4 v;
  asm("ld.global.nc.L1::evict_last.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ void m_stCsU1(uint32_t* p, uint32_t v) {
  asm volatile("st.global.cs.u32 [%0], %1;\n" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void m_swapBit4(uint16_t (&x)[4], int bitMask, int xorLane, int lane) {
  const bool hi = (lane & xorLane) != 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    if ((i & bitMask) == 0) {
      const int j = i | bitMask;
      const uint32_t send = (uint32_t)(hi ? x[i] : x[j]);
      const uint32_t recv = __shfl_xor_sync(0xffffffffu, send, xorLane);
      if (hi) x[i] = (uint16_t)recv; else x[j] = (uint16_t)recv;
    }
  }
}
#endif

// Pack exact MXFP8 (WHT64 + per-32 UE8M0) directly into Wfrag [t, kb, kk, wn, np, lane] uint4 + nperm32 on gl!
static __global__ void __launch_bounds__(256)
packTriIn8Mx8FragK(const float* __restrict__ ap, const float* __restrict__ ag,
                    const float* __restrict__ bp, const float* __restrict__ bg,
                    const float* __restrict__ gl,
                    uint8_t* __restrict__ wFrag, uint16_t* __restrict__ sfW) {
#if TI8_12_DEV
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= W_ROWS * NK64) return;
  const int rowTot = idx % W_ROWS, kb = idx / W_ROWS;
  const int t = rowTot >> 7, cl = rowTot & 127;
  const float* srcRow = nullptr;
  if (t < NAB_T) {
    const int seg = cl >> 4, i = cl & 15;
    const int grp = seg >> 1, isGate = seg & 1;
    const int ch = t * 32 + grp * 8 + (i >> 1);
    const bool isB = (i & 1) != 0;
    const float* mat = isB ? (isGate ? bg : bp) : (isGate ? ag : ap);
    srcRow = mat + (size_t)ch * C_DIM;
  } else {
    srcRow = gl + (size_t)((t - NAB_T) * 128 + m_nperm32(cl)) * C_DIM;
  }
  float v[64];
  bool nfAny = false;
#pragma unroll
  for (int k = 0; k < 64; ++k) {
    float val = srcRow[kb * 64 + k];
    if (!isfinite(val)) nfAny = true;
    if (((RHAD64_SIGNS >> k) & 1ULL) == 0ULL) val = -val;
    v[k] = val;
  }
#pragma unroll
  for (int step = 1; step < 64; step <<= 1) {
#pragma unroll
    for (int k = 0; k < 64; ++k) {
      if ((k & step) == 0) {
        const float a = v[k], b = v[k | step];
        v[k] = a + b;
        v[k | step] = a - b;
      }
    }
  }
  float m0 = 0.f, m1 = 0.f;
  bool nf0 = nfAny, nf1 = nfAny;
#pragma unroll
  for (int k = 0; k < 64; ++k) {
    const float val = v[k] * 0.125f;
    v[k] = val;
    if (k < 32) { if (!isfinite(val)) nf0 = true; else m0 = fmaxf(m0, fabsf(val)); }
    else        { if (!isfinite(val)) nf1 = true; else m1 = fmaxf(m1, fabsf(val)); }
  }
  const uint32_t c0 = nf0 ? 0xFFu : ue8m0Of(m0);
  const uint32_t c1 = nf1 ? 0xFFu : ue8m0Of(m1);
  const float inv0 = ue8m0Inv(c0), inv1 = ue8m0Inv(c1);
  const int wn = cl >> 5, inWn = cl & 31, np = inWn >> 4, inNp = inWn & 15;
  const int ntOdd = (inNp >> 3) & 1, g = inNp & 7;
  const size_t blk = (size_t)(t * NK64 + kb) * B_BYTES;
#pragma unroll
  for (int k = 0; k < 64; ++k) {
    const bool hi = (k >= 32);
    const uint8_t q8 = (hi ? nf1 : nf0) ? (uint8_t)0x7Fu
        : (uint8_t)__nv_cvt_float_to_fp8(v[k] * (hi ? inv1 : inv0), __NV_SATFINITE, __NV_E4M3);
    const int kk = k >> 5, inKk = k & 31;
    const int tig = (inKk >> 2) & 3, kHi = (inKk >> 4) & 1, bU32 = inKk & 3;
    const int fLane = (g << 2) | tig;
    const int bOff = (ntOdd << 3) | (kHi << 2) | bU32;
    wFrag[blk + (size_t)(((kk * 4 + wn) * 2 + np) * 32 + fLane) * 16u + (size_t)bOff] = q8;
  }
  sfW[((size_t)t * NK64 + kb) * BN + cl] = (uint16_t)(c0 | (c1 << 8));
#else
  (void)ap; (void)ag; (void)bp; (void)bg; (void)gl; (void)wFrag; (void)sfW;
#endif
}

template <bool RAW, bool OUT_F8, bool TRANS_AB, bool T2_U8>
static __global__ void __launch_bounds__(384, 2)
triIn8_12Mx8_96K(const uint4* __restrict__ wFrag, const uint16_t* __restrict__ sfW,
                 const half* __restrict__ X, const float* __restrict__ mask,
                 half* __restrict__ a, half* __restrict__ b, half* __restrict__ t2,
                 size_t pp, size_t cs, const float2* __restrict__ stats,
                 const float* __restrict__ lnW, const float* __restrict__ lnB,
                 unsigned gn, unsigned gnp, uint8_t* __restrict__ a8, uint8_t* __restrict__ b8,
                 float abScale, uint8_t* __restrict__ t2u8) {
#if TI8_12_DEV
  constexpr int NW = 12, WM_W = 3, WN_W = 4;
  constexpr int WM = M_BM / WM_W; // 32
  constexpr int WN = BN / WN_W;   // 32
  constexpr int MT = WM / 16;     // 2
  constexpr int NT = WN / 8;      // 4
  constexpr size_t X_B = (size_t)M_BM * C_DIM;
  extern __shared__ __align__(512) uint8_t smraw[];
  uint8_t* sX = smraw;
  uint16_t* sSfX = reinterpret_cast<uint16_t*>(sX + X_B);
  const uint32_t sXbase = su(sX);
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp % WM_W, wn = warp / WM_W;
  const size_t row0 = (size_t)blockIdx.x * M_BM;

  auto pairOf = [&](size_t q, size_t& pr) -> bool {
    if (q >= pp) return false;
    if (!gnp) { pr = q; return true; }
    const unsigned iq = (unsigned)q / gnp, jq = (unsigned)q - iq * gnp;
    if (iq >= gn || jq >= gn) return false;
    if constexpr (TRANS_AB) pr = (size_t)jq * gn + iq;
    else                    pr = (size_t)iq * gn + jq;
    return true;
  };

  // Bank-conflict-free R8 WHT64 prologue: 2 iters x 48 rows/iter = 96 rows!
  const int grp = lane >> 3, l8 = lane & 7;
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int r = 4 * (warp + NW * p) + grp;
    const size_t q = row0 + (size_t)r;
    size_t pr = 0;
    const bool real = pairOf(q, pr);
    float mean = 0.f, inv = 1.f;
    bool badRow = false;
    if constexpr (RAW) {
      if (real) {
        const float2 st = __ldg(stats + pr);
        mean = st.x; inv = st.y;
        if (!isfinite(mean) || !isfinite(inv)) badRow = true;
      }
    }
    const int swRow = (r >> 1) & 3;
    const uint4* xp4 = reinterpret_cast<const uint4*>(X + (real ? pr : 0) * (size_t)C_DIM);
#pragma unroll
    for (int kb = 0; kb < NK64; ++kb) {
      const uint4 u = real ? m_ldCsU4(xp4 + kb * 8 + l8) : make_uint4(0u, 0u, 0u, 0u);
      const half2* h2 = reinterpret_cast<const half2*>(&u);
      float y[8];
      if constexpr (RAW) {
        const int c0 = kb * 64 + l8 * 8;
        const float4 w0 = __ldg(reinterpret_cast<const float4*>(lnW + c0));
        const float4 w1 = __ldg(reinterpret_cast<const float4*>(lnW + c0 + 4));
        const float4 b0 = lnB ? __ldg(reinterpret_cast<const float4*>(lnB + c0)) : make_float4(0.f, 0.f, 0.f, 0.f);
        const float4 b1 = lnB ? __ldg(reinterpret_cast<const float4*>(lnB + c0 + 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
        const float ws[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
        const float bs[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 f = __half22float2(h2[j]);
          if (real && (!isfinite(f.x) || !isfinite(f.y))) badRow = true;
          y[2 * j]     = real ? fmaf((f.x - mean) * inv, ws[2 * j],     bs[2 * j])     : 0.f;
          y[2 * j + 1] = real ? fmaf((f.y - mean) * inv, ws[2 * j + 1], bs[2 * j + 1]) : 0.f;
        }
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 f = __half22float2(h2[j]);
          if (real && (!isfinite(f.x) || !isfinite(f.y))) badRow = true;
          y[2 * j]     = real ? f.x : 0.f;
          y[2 * j + 1] = real ? f.y : 0.f;
        }
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) if (((RHAD64_SIGNS >> (l8 * 8 + e)) & 1ULL) == 0ULL) y[e] = -y[e];
#pragma unroll
      for (int e = 0; e < 8; e += 2) { const float aa = y[e] + y[e + 1], bb = y[e] - y[e + 1]; y[e] = aa; y[e + 1] = bb; }
#pragma unroll
      for (int e = 0; e < 8; e += 4) {
        const float a0 = y[e] + y[e + 2], b0 = y[e] - y[e + 2], a1 = y[e + 1] + y[e + 3], b1 = y[e + 1] - y[e + 3];
        y[e] = a0; y[e + 2] = b0; y[e + 1] = a1; y[e + 3] = b1;
      }
#pragma unroll
      for (int e = 0; e < 4; ++e) { const float aa = y[e] + y[e + 4], bb = y[e] - y[e + 4]; y[e] = aa; y[e + 4] = bb; }
#pragma unroll
      for (int m = 1; m <= 4; m <<= 1) {
        const bool hi = (l8 & m) != 0;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const float o = __shfl_xor_sync(0xffffffffu, y[e], m);
          y[e] = hi ? (o - y[e]) : (y[e] + o);
        }
      }
      float am = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        y[e] *= 0.125f;
        if (real && !isfinite(y[e])) badRow = true;
        am = fmaxf(am, fabsf(y[e]));
      }
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
      const bool myBad = (__ballot_sync(0xffffffffu, real && badRow) & (0xFFu << (grp * 8))) != 0u;
      const uint32_t code = myBad ? 0xFFu : ue8m0Of(am);
      const float invS = myBad ? 0.f : ue8m0Inv(code);
      const uint32_t p0 = myBad ? 0x7F7Fu : e4x2(y[0] * invS, y[1] * invS);
      const uint32_t p1 = myBad ? 0x7F7Fu : e4x2(y[2] * invS, y[3] * invS);
      const uint32_t p2 = myBad ? 0x7F7Fu : e4x2(y[4] * invS, y[5] * invS);
      const uint32_t p3 = myBad ? 0x7F7Fu : e4x2(y[6] * invS, y[7] * invS);
      const int swCol = (((l8 >> 1) ^ swRow) << 4) + ((l8 & 1) * 8);
      *reinterpret_cast<uint2*>(sX + kb * (M_BM * 64) + r * 64 + swCol) = make_uint2(p0 | (p1 << 16), p2 | (p3 << 16));
      const uint32_t sf0 = __shfl_sync(0xffffffffu, code, grp * 8);
      const uint32_t sf1 = __shfl_sync(0xffffffffu, code, grp * 8 + 4);
      if (l8 == 0) sSfX[kb * M_BM + r] = (uint16_t)(sf0 | (sf1 << 8));
    }
  }
  __syncthreads();

  float msk[MT][2];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      size_t pr = 0;
      msk[mt][h] = pairOf(row0 + (size_t)(wm * WM + mt * 16 + g + h * 8), pr)
                       ? (mask ? __ldg(mask + pr) : 1.f)
                       : 0.f;
    }

  auto offA = [&](int kb, int mt, int kk) -> uint32_t {
    const int row = wm * WM + mt * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ch16 = kk * 2 + (lane >> 4);
    return (uint32_t)(kb * (M_BM * 64) + row * 64 + ((ch16 ^ ((row >> 1) & 3)) << 4));
  };
  const int rA0 = wm * WM + g + ((lane & 1) << 3);
  const int rB0 = wn * WN + g;
  const uint4* wWn = wFrag + (size_t)wn * 64u + (size_t)lane;

  for (int ti = 0; ti < NTOT_T; ++ti) {
    float af[MT][NT][4] = {};
    const uint4* wTi = wWn + (size_t)ti * (NK64 * 2 * 4 * 64);
#pragma unroll
    for (int kb = 0; kb < NK64; ++kb) {
      const uint16_t* pB = sfW + ((size_t)ti * NK64 + kb) * BN + rB0;
      uint32_t sB[NT];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) sB[nt] = (uint32_t)__ldg(pB + nt * 8);
      uint32_t sAk[MT];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) sAk[mt] = (uint32_t)sSfX[kb * M_BM + rA0 + mt * 16];
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const uint4* wp = wTi + (size_t)(kb * 2 + kk) * (4 * 64);
        const uint4 b0 = m_ldNcU4(wp), b1 = m_ldNcU4(wp + 32);
        uint32_t aReg[2][4];
        ldsm4(aReg[0], sXbase + offA(kb, 0, kk));
        ldsm4(aReg[1], sXbase + offA(kb, 1, kk));
        if (kk == 0) {
          mx8<0>(af[0][0], aReg[0], b0.x, b0.y, sAk[0], sB[0]); mx8<0>(af[0][1], aReg[0], b0.z, b0.w, sAk[0], sB[1]);
          mx8<0>(af[0][2], aReg[0], b1.x, b1.y, sAk[0], sB[2]); mx8<0>(af[0][3], aReg[0], b1.z, b1.w, sAk[0], sB[3]);
          mx8<0>(af[1][0], aReg[1], b0.x, b0.y, sAk[1], sB[0]); mx8<0>(af[1][1], aReg[1], b0.z, b0.w, sAk[1], sB[1]);
          mx8<0>(af[1][2], aReg[1], b1.x, b1.y, sAk[1], sB[2]); mx8<0>(af[1][3], aReg[1], b1.z, b1.w, sAk[1], sB[3]);
        } else {
          mx8<1>(af[0][0], aReg[0], b0.x, b0.y, sAk[0], sB[0]); mx8<1>(af[0][1], aReg[0], b0.z, b0.w, sAk[0], sB[1]);
          mx8<1>(af[0][2], aReg[0], b1.x, b1.y, sAk[0], sB[2]); mx8<1>(af[0][3], aReg[0], b1.z, b1.w, sAk[0], sB[3]);
          mx8<1>(af[1][0], aReg[1], b0.x, b0.y, sAk[1], sB[0]); mx8<1>(af[1][1], aReg[1], b0.z, b0.w, sAk[1], sB[1]);
          mx8<1>(af[1][2], aReg[1], b1.x, b1.y, sAk[1], sB[2]); mx8<1>(af[1][3], aReg[1], b1.z, b1.w, sAk[1], sB[3]);
        }
      }
    }
    if (ti < NAB_T) {
      const int chBase = ti * 32 + wn * 8;
      const size_t qStore = row0 + (size_t)(wm * WM + ((g & 3) << 3) + ((g >> 2) << 2));
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        if constexpr (OUT_F8) {
          uint16_t xab[4];
#pragma unroll
          for (int mt = 0; mt < 2; ++mt) {
            const float* p = af[mt][j]; const float* q = af[mt][j + 2];
            const float m0 = msk[mt][0] * abScale, m1 = msk[mt][1] * abScale;
            const uint8_t a0 = (uint8_t)__nv_cvt_float_to_fp8(p[0] * sigmH(q[0]) * m0, __NV_SATFINITE, __NV_E4M3);
            const uint8_t b0 = (uint8_t)__nv_cvt_float_to_fp8(p[1] * sigmH(q[1]) * m0, __NV_SATFINITE, __NV_E4M3);
            const uint8_t a1 = (uint8_t)__nv_cvt_float_to_fp8(p[2] * sigmH(q[2]) * m1, __NV_SATFINITE, __NV_E4M3);
            const uint8_t b1 = (uint8_t)__nv_cvt_float_to_fp8(p[3] * sigmH(q[3]) * m1, __NV_SATFINITE, __NV_E4M3);
            xab[mt * 2 + 0] = (uint16_t)a0 | ((uint16_t)b0 << 8);
            xab[mt * 2 + 1] = (uint16_t)a1 | ((uint16_t)b1 << 8);
          }
          m_swapBit4(xab, 1, 4, lane);
          m_swapBit4(xab, 2, 8, lane);
          if (qStore < cs) {
            const size_t ch = (size_t)(chBase + j * 4 + tig);
            const uint32_t a4 = (uint32_t)(xab[0] & 0xFFu) | ((uint32_t)(xab[1] & 0xFFu) << 8)
                              | ((uint32_t)(xab[2] & 0xFFu) << 16) | ((uint32_t)(xab[3] & 0xFFu) << 24);
            const uint32_t b4 = (uint32_t)(xab[0] >> 8) | ((uint32_t)(xab[1] >> 8) << 8)
                              | ((uint32_t)(xab[2] >> 8) << 16) | ((uint32_t)(xab[3] >> 8) << 24);
            m_stCsU1(reinterpret_cast<uint32_t*>(a8 + ch * cs + qStore), a4);
            m_stCsU1(reinterpret_cast<uint32_t*>(b8 + ch * cs + qStore), b4);
          }
        } else {
          uint16_t xa[4], xb[4];
#pragma unroll
          for (int mt = 0; mt < 2; ++mt) {
            const float* p = af[mt][j]; const float* q = af[mt][j + 2];
            const float m0 = msk[mt][0], m1 = msk[mt][1];
            xa[mt * 2 + 0] = __half_as_ushort(__float2half_rn(p[0] * sigmH(q[0]) * m0));
            xb[mt * 2 + 0] = __half_as_ushort(__float2half_rn(p[1] * sigmH(q[1]) * m0));
            xa[mt * 2 + 1] = __half_as_ushort(__float2half_rn(p[2] * sigmH(q[2]) * m1));
            xb[mt * 2 + 1] = __half_as_ushort(__float2half_rn(p[3] * sigmH(q[3]) * m1));
          }
          m_swapBit4(xa, 1, 4, lane); m_swapBit4(xa, 2, 8, lane);
          m_swapBit4(xb, 1, 4, lane); m_swapBit4(xb, 2, 8, lane);
          if (qStore < cs) {
            const size_t ch = (size_t)(chBase + j * 4 + tig);
            stCsU2(reinterpret_cast<uint2*>(a + ch * cs + qStore), make_uint2((uint32_t)xa[0] | ((uint32_t)xa[1] << 16), (uint32_t)xa[2] | ((uint32_t)xa[3] << 16)));
            stCsU2(reinterpret_cast<uint2*>(b + ch * cs + qStore), make_uint2((uint32_t)xb[0] | ((uint32_t)xb[1] << 16), (uint32_t)xb[2] | ((uint32_t)xb[3] << 16)));
          }
        }
      }
    } else {
      const int cDst = (ti - NAB_T) * 128 + wn * 32 + tig * 8;
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const size_t qBaseMt = row0 + (size_t)(wm * WM + mt * 16);
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
          const size_t qRow = qBaseMt + (size_t)(hr * 8 + g);
          uint32_t hw[4];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float* fv = af[mt][j];
            const __half2 h = (hr == 0) ? __floats2half2_rn(fv[0], fv[1]) : __floats2half2_rn(fv[2], fv[3]);
            memcpy(&hw[j], &h, 4);
          }
          if constexpr (T2_U8) {
            auto packU8 = [](uint32_t h2w) -> uint32_t {
              const float2 f = __half22float2(*reinterpret_cast<const half2*>(&h2w));
              uint32_t b0 = !(f.x == f.x) ? 0xFFu : (uint32_t)min(254, max(0, __float2int_rn(sigmH(f.x) * 254.f)));
              uint32_t b1 = !(f.y == f.y) ? 0xFFu : (uint32_t)min(254, max(0, __float2int_rn(sigmH(f.y) * 254.f)));
              return b0 | (b1 << 8);
            };
            const uint32_t uLo = packU8(hw[0]) | (packU8(hw[1]) << 16);
            const uint32_t uHi = packU8(hw[2]) | (packU8(hw[3]) << 16);
            if constexpr (TRANS_AB) {
              if (qRow < pp) {
                const unsigned iq = (unsigned)qRow / gnp, jq = (unsigned)qRow - iq * gnp;
                if (iq < gn && jq < gn) {
                  const size_t qOrig = (size_t)jq * gnp + iq;
                  stCsU2(reinterpret_cast<uint2*>(t2u8 + qOrig * (size_t)C_DIM + cDst), make_uint2(uLo, uHi));
                }
              }
            } else {
              if (qRow < pp) stCsU2(reinterpret_cast<uint2*>(t2u8 + qRow * (size_t)C_DIM + cDst), make_uint2(uLo, uHi));
            }
          } else {
            if constexpr (TRANS_AB) {
              if (qRow < pp) {
                const unsigned iq = (unsigned)qRow / gnp, jq = (unsigned)qRow - iq * gnp;
                if (iq < gn && jq < gn) {
                  const size_t qOrig = (size_t)jq * gnp + iq;
                  stCsU4(reinterpret_cast<uint4*>(t2 + qOrig * (size_t)C_DIM + cDst), make_uint4(hw[0], hw[1], hw[2], hw[3]));
                }
              }
            } else {
              if (qRow < pp) stCsU4(reinterpret_cast<uint4*>(t2 + qRow * (size_t)C_DIM + cDst), make_uint4(hw[0], hw[1], hw[2], hw[3]));
            }
          }
        }
      }
    }
  }
#else
  (void)wFrag; (void)sfW; (void)X; (void)mask; (void)a; (void)b; (void)t2;
  (void)pp; (void)cs; (void)stats; (void)lnW; (void)lnB; (void)gn; (void)gnp; (void)a8; (void)b8; (void)abScale; (void)t2u8;
#endif
}
#endif

bool ready(bool capturing) {
#if !TI8_12_TOOLKIT
  (void)capturing;
  return false;
#else
  static thread_local int st[64];
  static thread_local bool initd = false;
  if (!initd) { for (int i = 0; i < 64; ++i) st[i] = -1; initd = true; }
  int dev = -1;
  const cudaError_t devErr = cudaGetDevice(&dev);
  if (devErr != cudaSuccess) { (void)cudaGetLastError(); return false; }
  if (dev < 0 || dev >= 64) return false;
  if (st[dev] >= 0) return st[dev] == 1;
  if (capturing) return false;
  int maj = 0, minr = 0, maxSmem = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&maxSmem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    st[dev] = 0;
    return false;
  }
  const int cc = maj * 10 + minr;
  if ((cc != 120 && cc != 121) || (size_t)maxSmem < SMEM_BYTES) { st[dev] = 0; return false; }
  cudaFuncAttributes pa{};
  const cudaError_t paErr = cudaFuncGetAttributes(&pa, triin8ProbeK);
  if (paErr != cudaSuccess) {
    (void)cudaGetLastError();
    st[dev] = 0;
    return false;
  }
  if (pa.maxThreadsPerBlock != 32 || pa.sharedSizeBytes < 2048 || pa.numRegs <= 4 ||
      pa.ptxVersion != cc || pa.binaryVersion != cc) {
    st[dev] = 0;
    return false;
  }
#if LF_RFD4P_TRIIN8_MX8_96
  if ((size_t)maxSmem < M_SMEM) { st[dev] = 0; return false; }
  auto prepM = [&](auto k) {
    cudaFuncAttributes ka{}; int per = 0;
    if (cudaFuncGetAttributes(&ka, k) != cudaSuccess) { (void)cudaGetLastError(); return false; }
    if (ka.numRegs <= 4 || ka.binaryVersion != cc) return false;
    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)M_SMEM) != cudaSuccess) { (void)cudaGetLastError(); return false; }
    if (cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared) != cudaSuccess) { (void)cudaGetLastError(); return false; }
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, k, 384, M_SMEM) != cudaSuccess) { (void)cudaGetLastError(); return false; }
    return per >= 1;
  };
  if (!prepM(triIn8_12Mx8_96K<false, false, false, false>) || !prepM(triIn8_12Mx8_96K<true, false, false, false>)
#if LF_RFD4P_CONTR_FP8_SM12
      || !prepM(triIn8_12Mx8_96K<false, true, false, false>) || !prepM(triIn8_12Mx8_96K<true, true, false, false>)
      || !prepM(triIn8_12Mx8_96K<false, true, true, false>)  || !prepM(triIn8_12Mx8_96K<true, true, true, false>)
#if LF_RFD4P_T2_U8_SM12
      || !prepM(triIn8_12Mx8_96K<false, true, false, true>) || !prepM(triIn8_12Mx8_96K<true, true, false, true>)
      || !prepM(triIn8_12Mx8_96K<false, true, true, true>)  || !prepM(triIn8_12Mx8_96K<true, true, true, true>)
      || !prepM(triIn8_12Mx8_96K<false, false, false, true>) || !prepM(triIn8_12Mx8_96K<true, false, false, true>)
#endif
#endif
  ) { st[dev] = 0; return false; }
  st[dev] = 1;
  return true;
#else
  if (!resolveTmaEncoder()) { st[dev] = 0; return false; }
  auto prep = [&](auto k) {
    cudaFuncAttributes ka{};
    int per = 0;
    cudaError_t err = cudaFuncGetAttributes(&ka, k);
    if (err != cudaSuccess) { (void)cudaGetLastError(); return false; }
    if (ka.numRegs <= 4 || ka.binaryVersion != cc) return false;
    err = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_BYTES);
    if (err != cudaSuccess) { (void)cudaGetLastError(); return false; }
    err = cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    if (err != cudaSuccess) { (void)cudaGetLastError(); return false; }
    err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, k, 384, SMEM_BYTES);
    if (err != cudaSuccess) { (void)cudaGetLastError(); return false; }
    return per >= 1;
  };
  if (!prep(triIn8_12K<false>) || !prep(triIn8_12K<true>)
#if LF_RFD4P_CONTR_FP8_SM12
      || !prep(triIn8_12K<false, true, false>) || !prep(triIn8_12K<true, true, false>)
      || !prep(triIn8_12K<false, true, true>)  || !prep(triIn8_12K<true, true, true>)
#if LF_RFD4P_T2_U8_SM12
      || !prep(triIn8_12K<false, true, false, true>) || !prep(triIn8_12K<true, true, false, true>)
      || !prep(triIn8_12K<false, true, true, true>)  || !prep(triIn8_12K<true, true, true, true>)
      || !prep(triIn8_12K<false, false, false, true>) || !prep(triIn8_12K<true, false, false, true>)
#endif
#endif
  ) {
    st[dev] = 0;
    return false;
  }
  st[dev] = 1;
  return true;
#endif
#endif
}

bool packWeights(const float* ap, const float* ag, const float* bp, const float* bg, const float* gl,
                 const float* lnW, const float* lnB, bool raw,
                 uint8_t* w8, uint16_t* sfW, PackedW& out, cudaStream_t stream) {
#if LF_RFD4P_TRIIN8_MX8_96
  (void)lnW; (void)lnB; (void)raw;
  if (!ap || !ag || !bp || !bg || !gl || !w8 || !sfW || !ready(false)) return false;
  if ((((uintptr_t)w8) & 15u) != 0u) return false;
  if (cudaPeekAtLastError() != cudaSuccess) return false;
  const int mtotal = W_ROWS * NK64;
  packTriIn8Mx8FragK<<<(mtotal + 255) / 256, 256, 0, stream>>>(ap, ag, bp, bg, gl, w8, sfW);
  if (cudaPeekAtLastError() != cudaSuccess) { (void)cudaGetLastError(); return false; }
  out.w8 = w8; out.sfW = sfW;
  return true;
#else
  (void)lnB; (void)raw;
  if (!ap || !ag || !bp || !bg || !gl || !w8 || !sfW || !ready(false)) return false;
  if (cudaPeekAtLastError() != cudaSuccess) return false;
  const int total = W_ROWS * NK64;
  // Pass raw=0 because lnW is applied with centering in the prologue of triIn8_12K<true>
  packTriIn8K<<<(total + 255) / 256, 256, 0, stream>>>(ap, ag, bp, bg, gl, lnW, 0, w8, sfW);
  if (cudaPeekAtLastError() != cudaSuccess) { (void)cudaGetLastError(); return false; }
  if (!encode2D64B(&out.tmW, w8, C_DIM, W_ROWS, (uint32_t)BN)) {
    if (cudaStreamSynchronize(stream) != cudaSuccess) (void)cudaGetLastError();
    return false;
  }
  out.w8 = w8;
  out.sfW = sfW;
  return true;
#endif
}

bool launch(const half* X, const float* mask, const PackedW& pw,
            half* a, half* b, half* t2,
            size_t pp, size_t cs, const float2* stats, const float* lnW, const float* lnB,
            unsigned gn, unsigned gnp, cudaStream_t stream) {
#if LF_RFD4P_TRIIN8_MX8_96
  if (!X || !pw.w8 || !pw.sfW || !a || !b || !t2 || pp < MIN_PAIRS || cs < pp || (cs & 7u) != 0u || (stats && !lnW) || !ready(true)) return false;
  if ((((uintptr_t)pw.w8 | (uintptr_t)X | (uintptr_t)a | (uintptr_t)b | (uintptr_t)t2) & 15u) != 0u) return false;
  if (cudaPeekAtLastError() != cudaSuccess) return false;
  const unsigned mgrid = (unsigned)((pp + (size_t)M_BM - 1u) / (size_t)M_BM);
  const uint4* wf = reinterpret_cast<const uint4*>(pw.w8);
  if (stats) triIn8_12Mx8_96K<true, false, false, false><<<mgrid, 384, M_SMEM, stream>>>(wf, pw.sfW, X, mask, a, b, t2, pp, cs, stats, lnW, lnB, gn, gnp, nullptr, nullptr, 1.f, nullptr);
  else       triIn8_12Mx8_96K<false, false, false, false><<<mgrid, 384, M_SMEM, stream>>>(wf, pw.sfW, X, mask, a, b, t2, pp, cs, nullptr, nullptr, nullptr, gn, gnp, nullptr, nullptr, 1.f, nullptr);
  if (cudaPeekAtLastError() != cudaSuccess) { (void)cudaGetLastError(); return false; }
  return true;
#else
  if (!X || !a || !b || !t2 || pp < MIN_PAIRS || (stats && !lnW) || !ready(true)) return false;
  if (cudaPeekAtLastError() != cudaSuccess) return false;
  const unsigned grid = (unsigned)((pp + (size_t)BM - 1u) / (size_t)BM);
  if (stats) {
    triIn8_12K<true><<<grid, 384, SMEM_BYTES, stream>>>(
        pw.tmW, X, mask, pw.sfW, a, b, t2, pp, cs, stats, lnW, lnB, gn, gnp);
  } else {
    triIn8_12K<false><<<grid, 384, SMEM_BYTES, stream>>>(
        pw.tmW, X, mask, pw.sfW, a, b, t2, pp, cs, nullptr, nullptr, nullptr, gn, gnp);
  }
  if (cudaPeekAtLastError() != cudaSuccess) { (void)cudaGetLastError(); return false; }
  return true;
#endif
}

#if LF_RFD4P_CONTR_FP8_SM12
bool launchF8(const half* X, const float* mask, const PackedW& pw,
              uint8_t* a8, uint8_t* b8, half* t2,
              size_t pp, size_t cs, const float2* stats, const float* lnW, const float* lnB,
              unsigned gn, unsigned gnp, float abScale, bool transposeAB, cudaStream_t stream) {
#if LF_RFD4P_TRIIN8_MX8_96
  if (!X || !pw.w8 || !pw.sfW || !a8 || !b8 || !t2 || pp < MIN_PAIRS || cs < pp || (cs & 15u) != 0u || (stats && !lnW) || !ready(true)) return false;
  if ((((uintptr_t)pw.w8 | (uintptr_t)X | (uintptr_t)a8 | (uintptr_t)b8 | (uintptr_t)t2) & 15u) != 0u) return false;
  if (transposeAB && (gn == 0u || gnp < gn)) return false;
  if (cudaPeekAtLastError() != cudaSuccess) return false;
  const unsigned mgrid = (unsigned)((pp + (size_t)M_BM - 1u) / (size_t)M_BM);
  const uint4* wf = reinterpret_cast<const uint4*>(pw.w8);
  if (stats) {
    if (transposeAB) triIn8_12Mx8_96K<true, true, true, false><<<mgrid, 384, M_SMEM, stream>>>(wf, pw.sfW, X, mask, nullptr, nullptr, t2, pp, cs, stats, lnW, lnB, gn, gnp, a8, b8, abScale, nullptr);
    else             triIn8_12Mx8_96K<true, true, false, false><<<mgrid, 384, M_SMEM, stream>>>(wf, pw.sfW, X, mask, nullptr, nullptr, t2, pp, cs, stats, lnW, lnB, gn, gnp, a8, b8, abScale, nullptr);
  } else {
    if (transposeAB) triIn8_12Mx8_96K<false, true, true, false><<<mgrid, 384, M_SMEM, stream>>>(wf, pw.sfW, X, mask, nullptr, nullptr, t2, pp, cs, nullptr, nullptr, nullptr, gn, gnp, a8, b8, abScale, nullptr);
    else             triIn8_12Mx8_96K<false, true, false, false><<<mgrid, 384, M_SMEM, stream>>>(wf, pw.sfW, X, mask, nullptr, nullptr, t2, pp, cs, nullptr, nullptr, nullptr, gn, gnp, a8, b8, abScale, nullptr);
  }
  if (cudaPeekAtLastError() != cudaSuccess) { (void)cudaGetLastError(); return false; }
  return true;
#else
  if (!X || !a8 || !b8 || !t2 || pp < MIN_PAIRS || (stats && !lnW) || !ready(true)) return false;
  if (transposeAB && (gn == 0u || gnp < gn)) return false;
  if (cudaPeekAtLastError() != cudaSuccess) return false;
  const unsigned grid = (unsigned)((pp + (size_t)BM - 1u) / (size_t)BM);
  if (stats) {
    if (transposeAB)
      triIn8_12K<true, true, true><<<grid, 384, SMEM_BYTES, stream>>>(
          pw.tmW, X, mask, pw.sfW, nullptr, nullptr, t2, pp, cs, stats, lnW, lnB, gn, gnp, a8, b8, abScale);
    else
      triIn8_12K<true, true, false><<<grid, 384, SMEM_BYTES, stream>>>(
          pw.tmW, X, mask, pw.sfW, nullptr, nullptr, t2, pp, cs, stats, lnW, lnB, gn, gnp, a8, b8, abScale);
  } else {
    if (transposeAB)
      triIn8_12K<false, true, true><<<grid, 384, SMEM_BYTES, stream>>>(
          pw.tmW, X, mask, pw.sfW, nullptr, nullptr, t2, pp, cs, nullptr, nullptr, nullptr, gn, gnp, a8, b8, abScale);
    else
      triIn8_12K<false, true, false><<<grid, 384, SMEM_BYTES, stream>>>(
          pw.tmW, X, mask, pw.sfW, nullptr, nullptr, t2, pp, cs, nullptr, nullptr, nullptr, gn, gnp, a8, b8, abScale);
  }
  if (cudaPeekAtLastError() != cudaSuccess) { (void)cudaGetLastError(); return false; }
  return true;
#endif
}
#endif

#if LF_RFD4P_T2_U8_SM12
bool launchF8U8(const half* X, const float* mask, const PackedW& pw,
                uint8_t* a8, uint8_t* b8, uint8_t* t2u8,
                size_t pp, size_t cs, const float2* stats, const float* lnW, const float* lnB,
                unsigned gn, unsigned gnp, float abScale, bool transposeAB, cudaStream_t stream) {
#if LF_RFD4P_TRIIN8_MX8_96
  if (!X || !pw.w8 || !pw.sfW || !a8 || !b8 || !t2u8 || pp < MIN_PAIRS || cs < pp || (cs & 15u) != 0u || (stats && !lnW) || !ready(true)) return false;
  if ((((uintptr_t)pw.w8 | (uintptr_t)X | (uintptr_t)a8 | (uintptr_t)b8 | (uintptr_t)t2u8) & 15u) != 0u) return false;
  if (transposeAB && (gn == 0u || gnp < gn)) return false;
  if (cudaPeekAtLastError() != cudaSuccess) return false;
  const unsigned mgrid = (unsigned)((pp + (size_t)M_BM - 1u) / (size_t)M_BM);
  const uint4* wf = reinterpret_cast<const uint4*>(pw.w8);
  if (stats) {
    if (transposeAB) triIn8_12Mx8_96K<true, true, true, true><<<mgrid, 384, M_SMEM, stream>>>(wf, pw.sfW, X, mask, nullptr, nullptr, nullptr, pp, cs, stats, lnW, lnB, gn, gnp, a8, b8, abScale, t2u8);
    else             triIn8_12Mx8_96K<true, true, false, true><<<mgrid, 384, M_SMEM, stream>>>(wf, pw.sfW, X, mask, nullptr, nullptr, nullptr, pp, cs, stats, lnW, lnB, gn, gnp, a8, b8, abScale, t2u8);
  } else {
    if (transposeAB) triIn8_12Mx8_96K<false, true, true, true><<<mgrid, 384, M_SMEM, stream>>>(wf, pw.sfW, X, mask, nullptr, nullptr, nullptr, pp, cs, nullptr, nullptr, nullptr, gn, gnp, a8, b8, abScale, t2u8);
    else             triIn8_12Mx8_96K<false, true, false, true><<<mgrid, 384, M_SMEM, stream>>>(wf, pw.sfW, X, mask, nullptr, nullptr, nullptr, pp, cs, nullptr, nullptr, nullptr, gn, gnp, a8, b8, abScale, t2u8);
  }
  if (cudaPeekAtLastError() != cudaSuccess) { (void)cudaGetLastError(); return false; }
  return true;
#else
  if (!X || !a8 || !b8 || !t2u8 || pp < MIN_PAIRS || (stats && !lnW) || !ready(true)) return false;
  if (transposeAB && (gn == 0u || gnp < gn)) return false;
  if (cudaPeekAtLastError() != cudaSuccess) return false;
  const unsigned grid = (unsigned)((pp + (size_t)BM - 1u) / (size_t)BM);
  if (stats) {
    if (transposeAB)
      triIn8_12K<true, true, true, true><<<grid, 384, SMEM_BYTES, stream>>>(
          pw.tmW, X, mask, pw.sfW, nullptr, nullptr, nullptr, pp, cs, stats, lnW, lnB, gn, gnp, a8, b8, abScale, t2u8);
    else
      triIn8_12K<true, true, false, true><<<grid, 384, SMEM_BYTES, stream>>>(
          pw.tmW, X, mask, pw.sfW, nullptr, nullptr, nullptr, pp, cs, stats, lnW, lnB, gn, gnp, a8, b8, abScale, t2u8);
  } else {
    if (transposeAB)
      triIn8_12K<false, true, true, true><<<grid, 384, SMEM_BYTES, stream>>>(
          pw.tmW, X, mask, pw.sfW, nullptr, nullptr, nullptr, pp, cs, nullptr, nullptr, nullptr, gn, gnp, a8, b8, abScale, t2u8);
    else
      triIn8_12K<false, true, false, true><<<grid, 384, SMEM_BYTES, stream>>>(
          pw.tmW, X, mask, pw.sfW, nullptr, nullptr, nullptr, pp, cs, nullptr, nullptr, nullptr, gn, gnp, a8, b8, abScale, t2u8);
  }
  if (cudaPeekAtLastError() != cudaSuccess) { (void)cudaGetLastError(); return false; }
  return true;
#endif
}
bool launchH16U8(const half* X, const float* mask, const PackedW& pw,
                 half* a, half* b, uint8_t* t2u8,
                 size_t pp, size_t cs, const float2* stats, const float* lnW, const float* lnB,
                 unsigned gn, unsigned gnp, cudaStream_t stream) {
#if LF_RFD4P_TRIIN8_MX8_96
  if (!X || !pw.w8 || !pw.sfW || !a || !b || !t2u8 || pp < MIN_PAIRS || cs < pp || (cs & 7u) != 0u || (stats && !lnW) || !ready(true)) return false;
  if ((((uintptr_t)pw.w8 | (uintptr_t)X | (uintptr_t)a | (uintptr_t)b | (uintptr_t)t2u8) & 15u) != 0u) return false;
  if (cudaPeekAtLastError() != cudaSuccess) return false;
  const unsigned mgrid = (unsigned)((pp + (size_t)M_BM - 1u) / (size_t)M_BM);
  const uint4* wf = reinterpret_cast<const uint4*>(pw.w8);
  if (stats) triIn8_12Mx8_96K<true, false, false, true><<<mgrid, 384, M_SMEM, stream>>>(wf, pw.sfW, X, mask, a, b, nullptr, pp, cs, stats, lnW, lnB, gn, gnp, nullptr, nullptr, 1.f, t2u8);
  else       triIn8_12Mx8_96K<false, false, false, true><<<mgrid, 384, M_SMEM, stream>>>(wf, pw.sfW, X, mask, a, b, nullptr, pp, cs, nullptr, nullptr, nullptr, gn, gnp, nullptr, nullptr, 1.f, t2u8);
  if (cudaPeekAtLastError() != cudaSuccess) { (void)cudaGetLastError(); return false; }
  return true;
#else
  if (!X || !a || !b || !t2u8 || pp < MIN_PAIRS || (stats && !lnW) || !ready(true)) return false;
  if (cudaPeekAtLastError() != cudaSuccess) return false;
  const unsigned grid = (unsigned)((pp + (size_t)BM - 1u) / (size_t)BM);
  if (stats) {
    triIn8_12K<true, false, false, true><<<grid, 384, SMEM_BYTES, stream>>>(
        pw.tmW, X, mask, pw.sfW, a, b, nullptr, pp, cs, stats, lnW, lnB, gn, gnp, nullptr, nullptr, 1.f, t2u8);
  } else {
    triIn8_12K<false, false, false, true><<<grid, 384, SMEM_BYTES, stream>>>(
        pw.tmW, X, mask, pw.sfW, a, b, nullptr, pp, cs, nullptr, nullptr, nullptr, gn, gnp, nullptr, nullptr, 1.f, t2u8);
  }
  if (cudaPeekAtLastError() != cudaSuccess) { (void)cudaGetLastError(); return false; }
  return true;
#endif
}
#endif

#if LF_RFD4P_PAIRTR_3C_SM12
namespace pt3c_sm12 {

static constexpr int BM_ = 96, P_ = 384, H_ = 768, N1C_ = 64, NK1_ = P_ / 64, NC_ = H_ / N1C_;
static constexpr size_t W_SLICE_ = 64u * 64u;
static constexpr size_t SMEM_ = 512u + 2u * 6u * W_SLICE_ + (size_t)BM_ * P_ + 2u * (size_t)BM_ * N1C_ + 256u;
static_assert(SMEM_ <= 101376u, "pt3c_sm12 fits sm_120a");

#if TI8_12_DEV
__device__ __forceinline__ uint16_t pt_e4x2(float lo, float hi) {
  uint16_t d; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(d) : "f"(lo), "f"(hi)); return d;
}
__device__ __forceinline__ void pt_mma8f(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float pt_reluNan(float x) { return (x > 0.f) ? x : (isnan(x) ? x : 0.f); }
__device__ __forceinline__ uint4 pt_ldCsU4(const uint4* p) {
  uint4 v; asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}
__device__ __forceinline__ void pt_stCsU4(uint4* p, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ void pt_mb_wait(uint32_t b, uint32_t par) {
  asm volatile("{\n.reg .pred p;\nL_PT3C_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra L_PT3C_%=;\n}\n" :: "r"(b), "r"(par) : "memory");
}
#endif

template <bool INLINE_LN>
static __global__ void __launch_bounds__(384, 1)
pairTrans3CK(const __grid_constant__ CUtensorMap tmW1,
             const __grid_constant__ CUtensorMap tmW2,
             const uint8_t* __restrict__ norm8,
             half* __restrict__ z,
             const float2* __restrict__ st3,
             const float* __restrict__ lnW,
             const float* __restrict__ lnB,
             const __nv_bfloat16* __restrict__ b1,
             const half* __restrict__ b2,
             const float* __restrict__ pairMask,
             float s1, float s2, float hScale, size_t rows) {
#if TI8_12_DEV
  extern __shared__ __align__(512) uint8_t smraw[];
  const uint32_t s0 = su(smraw), pad = (512u - (s0 & 511u)) & 511u;
  uint8_t* sW0 = smraw + pad;
  uint8_t* sX  = sW0 + 2u * 6u * W_SLICE_;
  uint8_t* sH0 = sX + (size_t)BM_ * P_;
  const uint32_t sWbase = s0 + pad;
  const uint32_t sXbase = sWbase + (uint32_t)(2u * 6u * W_SLICE_);
  const uint32_t sHbase = sXbase + (uint32_t)((size_t)BM_ * P_);
  const uint32_t barBase = sHbase + (uint32_t)(2u * (size_t)BM_ * N1C_);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp >> 2, wn = warp & 3;
  const size_t row0 = (size_t)blockIdx.x * BM_;
  if (tid == 0) {
    mb_init(barBase + 0, 1);
    mb_init(barBase + 8, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  auto issueW1 = [&](int slot, int c) {
    uint32_t bar = barBase + 8 * slot; mb_expect(bar, 6u * (uint32_t)W_SLICE_);
    uint32_t dst = sWbase + (uint32_t)(slot * 6u * W_SLICE_);
#pragma unroll
    for (int k = 0; k < 6; ++k) tma2(dst + (uint32_t)(k * W_SLICE_), &tmW1, bar, k * 64, c * 64);
  };
  auto issueW2 = [&](int slot, int c) {
    uint32_t bar = barBase + 8 * slot; mb_expect(bar, 6u * (uint32_t)W_SLICE_);
    uint32_t dst = sWbase + (uint32_t)(slot * 6u * W_SLICE_);
#pragma unroll
    for (int n = 0; n < 6; ++n) tma2(dst + (uint32_t)(n * W_SLICE_), &tmW2, bar, c * 64, n * 64);
  };
  if (tid == 0) issueW1(0, 0);

  if constexpr (INLINE_LN) {
#pragma unroll
    for (int i = 0; i < 12; ++i) {
      int q = tid + i * 384;
      int r = q / 48, v8 = q % 48;
      int c = v8 * 8;
      int k = c >> 6, inK = c & 63, ch16 = inK >> 4, in16 = inK & 15;
      size_t gr = row0 + (size_t)r;
      uint4 zv = (gr < rows) ? *reinterpret_cast<const uint4*>(z + gr * P_ + c) : make_uint4(0,0,0,0);
      float2 st = (gr < rows) ? __ldg(st3 + gr) : make_float2(0.f, 1.f);
      float4 w0 = __ldg(reinterpret_cast<const float4*>(lnW + c));
      float4 w1 = __ldg(reinterpret_cast<const float4*>(lnW + c + 4));
      float4 b0 = lnB ? __ldg(reinterpret_cast<const float4*>(lnB + c)) : make_float4(0,0,0,0);
      float4 b1 = lnB ? __ldg(reinterpret_cast<const float4*>(lnB + c + 4)) : make_float4(0,0,0,0);
      const half2* h2 = reinterpret_cast<const half2*>(&zv);
      float2 f0 = __half22float2(h2[0]), f1 = __half22float2(h2[1]), f2 = __half22float2(h2[2]), f3 = __half22float2(h2[3]);
      uint16_t p0 = pt_e4x2(fmaf((f0.x-st.x)*st.y, w0.x, b0.x), fmaf((f0.y-st.x)*st.y, w0.y, b0.y));
      uint16_t p1 = pt_e4x2(fmaf((f1.x-st.x)*st.y, w0.z, b0.z), fmaf((f1.y-st.x)*st.y, w0.w, b0.w));
      uint16_t p2 = pt_e4x2(fmaf((f2.x-st.x)*st.y, w1.x, b1.x), fmaf((f2.y-st.x)*st.y, w1.y, b1.y));
      uint16_t p3 = pt_e4x2(fmaf((f3.x-st.x)*st.y, w1.z, b1.z), fmaf((f3.y-st.x)*st.y, w1.w, b1.w));
      int swCol = ((ch16 ^ ((r >> 1) & 3)) << 4) + in16;
      *reinterpret_cast<uint2*>(sX + k * (BM_ * 64) + r * 64 + swCol) =
          make_uint2((uint32_t)p0 | ((uint32_t)p1 << 16), (uint32_t)p2 | ((uint32_t)p3 << 16));
    }
  } else {
#pragma unroll
    for (int i = 0; i < 6; ++i) {
      int q = tid + i * 384, r = q / 24, v = q % 24, k = v >> 2, ch16 = v & 3;
      size_t gr = row0 + (size_t)r;
      uint4 val = (gr < rows) ? pt_ldCsU4(reinterpret_cast<const uint4*>(norm8 + gr * P_ + v * 16)) : make_uint4(0,0,0,0);
      *reinterpret_cast<uint4*>(sX + k * (BM_ * 64) + r * 64 + ((ch16 ^ ((r >> 1) & 3)) << 4)) = val;
    }
  }
  __syncthreads();

  auto offA = [&](int baseOff, int mt, int kk) -> uint32_t {
    int row = wm * 32 + mt * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
    int ch16 = kk * 2 + (lane >> 4);
    return (uint32_t)(baseOff + row * 64 + ((ch16 ^ ((row >> 1) & 3)) << 4));
  };
  auto offB = [&](int rowBase, int np_, int kk) -> uint32_t {
    int row = rowBase + np_ * 8 + (lane >> 4) * 8 + (lane & 7);
    int ch16 = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 64 + ((ch16 ^ ((row >> 1) & 3)) << 4));
  };

  float accZ[2][12][4] = {};
  uint32_t par[2] = {0u, 0u};
  for (int c = 0; c < NC_; ++c) {
    pt_mb_wait(barBase + 0, par[0]); par[0] ^= 1u;
    if (tid == 0) issueW2(1, c);

    float accH[2][2][4] = {};
    uint32_t w1Base = sWbase;
#pragma unroll
    for (int k = 0; k < NK1_; ++k) {
      uint32_t bT = w1Base + (uint32_t)(k * W_SLICE_), xB = sXbase + (uint32_t)(k * BM_ * 64);
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        uint32_t bR[4], a0[4], a1[4];
        ldsm4(bR, bT + offB(wn * 16, 0, kk));
        ldsm4(a0, xB + offA(0, 0, kk));
        ldsm4(a1, xB + offA(0, 1, kk));
        pt_mma8f(accH[0][0], a0, bR[0], bR[1]); pt_mma8f(accH[0][1], a0, bR[2], bR[3]);
        pt_mma8f(accH[1][0], a1, bR[0], bR[1]); pt_mma8f(accH[1][1], a1, bR[2], bR[3]);
      }
    }
    uint8_t* sH = sH0 + (size_t)(c & 1) * BM_ * N1C_;
    float bb[2][2];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      int col = c * 64 + wn * 16 + nt * 8 + tig * 2;
      float2 bf = b1 ? __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(b1 + col))) : make_float2(0.f, 0.f);
      bb[nt][0] = bf.x; bb[nt][1] = bf.y;
    }
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) for (int hr = 0; hr < 2; ++hr) {
      int row = wm * 32 + mt * 16 + hr * 8 + g, swRow = (row >> 1) & 3;
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        int colIn = wn * 16 + nt * 8 + tig * 2, swCol = (((colIn >> 4) ^ swRow) << 4) + (colIn & 15);
        *reinterpret_cast<uint16_t*>(sH + row * 64 + swCol) = pt_e4x2(
            pt_reluNan(accH[mt][nt][hr * 2]     * s1 + bb[nt][0]) * hScale,
            pt_reluNan(accH[mt][nt][hr * 2 + 1] * s1 + bb[nt][1]) * hScale);
      }
    }
    fence_async_smem();
    __syncthreads();
    if (tid == 0 && c + 1 < NC_) issueW1(0, c + 1);
    pt_mb_wait(barBase + 8, par[1]); par[1] ^= 1u;

    uint32_t w2Base = sWbase + (uint32_t)(6u * W_SLICE_), hB = sHbase + (uint32_t)((c & 1) * BM_ * N1C_);
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      uint32_t a0[4], a1[4];
      ldsm4(a0, hB + offA(0, 0, kk));
      ldsm4(a1, hB + offA(0, 1, kk));
#pragma unroll
      for (int n = 0; n < 6; ++n) {
        uint32_t bR[4];
        ldsm4(bR, w2Base + (uint32_t)(n * W_SLICE_) + offB(wn * 16, 0, kk));
        pt_mma8f(accZ[0][n * 2 + 0], a0, bR[0], bR[1]); pt_mma8f(accZ[0][n * 2 + 1], a0, bR[2], bR[3]);
        pt_mma8f(accZ[1][n * 2 + 0], a1, bR[0], bR[1]); pt_mma8f(accZ[1][n * 2 + 1], a1, bR[2], bR[3]);
      }
    }
    fence_async_smem();
    __syncthreads();
  }

#pragma unroll
  for (int n = 0; n < 6; ++n) {
    half* sT = reinterpret_cast<half*>(sH0);
    float b2n[2][2];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      int col = n * 64 + wn * 16 + nt * 8 + tig * 2;
      float2 bf = b2 ? __half22float2(__ldg(reinterpret_cast<const half2*>(b2 + col))) : make_float2(0.f, 0.f);
      b2n[nt][0] = bf.x; b2n[nt][1] = bf.y;
    }
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) for (int hr = 0; hr < 2; ++hr) {
      int row = wm * 32 + mt * 16 + hr * 8 + g;
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        int col = wn * 16 + nt * 8 + tig * 2;
        *reinterpret_cast<half2*>(sT + row * 64 + col) = __floats2half2_rn(
            accZ[mt][n * 2 + nt][hr * 2]     * s2 + b2n[nt][0],
            accZ[mt][n * 2 + nt][hr * 2 + 1] * s2 + b2n[nt][1]);
      }
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      int q = tid + i * 384, r = q >> 3, c8 = q & 7;
      size_t gr = row0 + (size_t)r;
      if (gr < rows && (!pairMask || __ldg(pairMask + gr) != 0.f)) {
        uint4* zp = reinterpret_cast<uint4*>(z + gr * P_ + n * 64 + c8 * 8);
        uint4 zv = INLINE_LN ? pt_ldCsU4(zp) : *zp;
        uint4 ov = *reinterpret_cast<const uint4*>(sT + r * 64 + c8 * 8);
        half2* z2 = reinterpret_cast<half2*>(&zv);
        const half2* o2 = reinterpret_cast<const half2*>(&ov);
        z2[0] = __hadd2(z2[0], o2[0]); z2[1] = __hadd2(z2[1], o2[1]);
        z2[2] = __hadd2(z2[2], o2[2]); z2[3] = __hadd2(z2[3], o2[3]);
        if constexpr (INLINE_LN) pt_stCsU4(zp, zv); else *zp = zv;
      }
    }
    __syncthreads();
  }
#else
  (void)tmW1; (void)tmW2; (void)norm8; (void)z; (void)st3; (void)lnW; (void)lnB;
  (void)b1; (void)b2; (void)pairMask; (void)s1; (void)s2; (void)hScale; (void)rows;
#endif
}

static bool pt3cReady(bool capturing) {
#if !TI8_12_TOOLKIT
  (void)capturing; return false;
#else
  static std::atomic<int> st[64];
  static std::once_flag init_flag;
  std::call_once(init_flag, [] { for (int i = 0; i < 64; ++i) st[i].store(-1, std::memory_order_relaxed); });
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void)cudaGetLastError(); return false; }
  const int cur = st[dev].load(std::memory_order_acquire);
  if (cur >= 0) return cur == 1;
  if (capturing) return false;
  int maj = 0, minr = 0, maxSmem = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&maxSmem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
    (void)cudaGetLastError(); st[dev].store(0, std::memory_order_release); return false;
  }
  const int cc = maj * 10 + minr;
  if ((cc != 120 && cc != 121) || (size_t)maxSmem < SMEM_ || !resolveTmaEncoder()) { st[dev].store(0, std::memory_order_release); return false; }
  auto prep = [&](auto k) {
    cudaFuncAttributes ka{}; int per = 0;
    if (cudaFuncGetAttributes(&ka, k) != cudaSuccess || ka.numRegs <= 4 || ka.binaryVersion != cc) { (void)cudaGetLastError(); return false; }
    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_) != cudaSuccess) { (void)cudaGetLastError(); return false; }
    if (cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared) != cudaSuccess) { (void)cudaGetLastError(); return false; }
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, k, 384, SMEM_) != cudaSuccess || per < 1) { (void)cudaGetLastError(); return false; }
    return true;
  };
  const int ok = (prep(pairTrans3CK<false>) && prep(pairTrans3CK<true>)) ? 1 : 0;
  st[dev].store(ok, std::memory_order_release);
  return ok == 1;
#endif
}

#if TI8_12_TOOLKIT
struct MapPair { CUtensorMap m1{}, m2{}; };
struct Key {
  int dev; const uint8_t* w1; const uint8_t* w2;
  bool operator<(const Key& o) const { return dev != o.dev ? dev < o.dev : (w1 != o.w1 ? w1 < o.w1 : w2 < o.w2); }
};
static std::mutex& mapsMu() { static std::mutex mu; return mu; }
static std::map<Key, MapPair>& mapsTbl() { static std::map<Key, MapPair> m; return m; }
#endif

}  // namespace pt3c_sm12

bool pt3c_launch(const uint8_t* norm8, half* z, const float2* st3, const float* lnW, const float* lnB,
                 const uint8_t* w1, const uint8_t* w2, const void* b1, const void* b2,
                 const float* pairMask, float s1, float s2, float hScale, size_t rows, int P, int H,
                 bool inlineLn, bool capturing, cudaStream_t stream) {
#if !TI8_12_TOOLKIT
  (void)norm8; (void)z; (void)st3; (void)lnW; (void)lnB; (void)w1; (void)w2; (void)b1; (void)b2;
  (void)pairMask; (void)s1; (void)s2; (void)hScale; (void)rows; (void)P; (void)H; (void)inlineLn; (void)capturing; (void)stream;
  return false;
#else
  if (P != pt3c_sm12::P_ || H != pt3c_sm12::H_ || rows < (size_t)pt3c_sm12::BM_ || !z || !w1 || !w2) return false;
  if (inlineLn && (!st3 || !lnW)) return false;
  if (!inlineLn && !norm8) return false;
  if ((((uintptr_t)z | (uintptr_t)w1 | (uintptr_t)w2) & 15u) != 0u) return false;
  if (!inlineLn && (((uintptr_t)norm8) & 15u) != 0u) return false;
  if (inlineLn && ((((uintptr_t)st3) & 7u) != 0u || (((uintptr_t)lnW) & 15u) != 0u || (lnB && (((uintptr_t)lnB) & 15u) != 0u))) return false;
  if ((b1 && (((uintptr_t)b1) & 3u) != 0u) || (b2 && (((uintptr_t)b2) & 3u) != 0u)) return false;
  if (!pt3c_sm12::pt3cReady(capturing)) return false;
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void)cudaGetLastError(); return false; }
  CUtensorMap m1{}, m2{};
  {
    std::lock_guard<std::mutex> lk(pt3c_sm12::mapsMu());
    auto& s_maps = pt3c_sm12::mapsTbl();
    pt3c_sm12::Key key{dev, w1, w2};
    auto it = s_maps.find(key);
    if (it == s_maps.end()) {
      if (capturing) return false;
      pt3c_sm12::MapPair mp{};
      if (!encode2D64B(&mp.m1, w1, pt3c_sm12::P_, pt3c_sm12::H_, 64u) ||
          !encode2D64B(&mp.m2, w2, pt3c_sm12::H_, pt3c_sm12::P_, 64u)) return false;
      it = s_maps.emplace(key, mp).first;
    }
    m1 = it->second.m1;
    m2 = it->second.m2;
  }
  const unsigned grid = (unsigned)((rows + (size_t)pt3c_sm12::BM_ - 1u) / (size_t)pt3c_sm12::BM_);
  if (cudaPeekAtLastError() != cudaSuccess) return false;
  if (inlineLn)
    pt3c_sm12::pairTrans3CK<true><<<grid, 384, pt3c_sm12::SMEM_, stream>>>(
        m1, m2, nullptr, z, st3, lnW, lnB,
        reinterpret_cast<const __nv_bfloat16*>(b1), reinterpret_cast<const half*>(b2),
        pairMask, s1, s2, hScale, rows);
  else
    pt3c_sm12::pairTrans3CK<false><<<grid, 384, pt3c_sm12::SMEM_, stream>>>(
        m1, m2, norm8, z, nullptr, nullptr, nullptr,
        reinterpret_cast<const __nv_bfloat16*>(b1), reinterpret_cast<const half*>(b2),
        pairMask, s1, s2, hScale, rows);
  if (cudaPeekAtLastError() != cudaSuccess) { (void)cudaGetLastError(); return false; }
  return true;
#endif
}

void pt3c_clear_maps(int dev) {
#if TI8_12_TOOLKIT
  std::lock_guard<std::mutex> lk(pt3c_sm12::mapsMu());
  auto& m = pt3c_sm12::mapsTbl();
  if (dev < 0) {
    m.clear();
    return;
  }
  for (auto it = m.begin(); it != m.end(); ) {
    if (it->first.dev == dev) it = m.erase(it);
    else ++it;
  }
#else
  (void)dev;
#endif
}
#endif

}  // namespace triin8_12
}  // namespace rfd4p
#endif
