// gridin16_sm12_tu.cu - Blackwell (sm_120a / sm_121a) 0-ULP bit-exact single-pass fused
// LayerNorm + PairBias + A-resident 64x256 2D TMA wide-pair grid input projection (V3).
//
// Targets OpenDDE (C=384), OpenDDE-v2 (C=512), Protenix-2 / Chai-1 (C=256), and Mol-1 (C=320/448)
// whenever the 16-bit grid input path runs (--no-fp8 on all wide models, and default --fp8 on
// OpenDDE / OpenDDE-v2):
//   - Eliminates grid.norm HBM allocation (up to 1 GB VRAM saved at L=1000), lnNormHeadsK launch,
//     pairBiasSuperK / bias projection pass, and 6x-8x cuBLASLt cutlass_80 HBM re-reads of norm.
//   - Keeps 64 x C normalized activations resident in SWIZZLE_64B SMEM (32..64 KB) while streaming
//     256 x 32 tiles of packed W_qkvg^T via 2D TMA into a 32 KB double-buffered ring (non-blocking:
//     BOTH slot 0 and slot 1 prefetch during LN + PairBias!).
//   - 8-warp parallel PairBias (warps 0..3 -> heads 0..7, warps 4..7 -> heads 8..15) streaming
//     double-buffered 1 KB Wb_t slabs in tail SMEM (2,048 B), then coalesced half Os[16][68]
//     (2,176 B) bias epilogue in the same tail slot (total SMEM 68..100.7 KB <= 101,376 B).
//   - Reproduces lnNormHeadsK's exact LayerNorm + m16n8k16 PairBias reduction order and
//     cuBLASLt's sequential m16n8k16.f32.f16.f16.f32 GEMM (+ addGateBiasK rounding) -> 0-ULP.
//   - Hardened host probe / dynamic cuTensorMapEncodeTiled lookup adapted from triprod8w12_tu.cu
//     (PR #1327 / 5456372ba by rdk and Allen Goodman).
#include "gridin16_sm12.h"

#if LF_GRIDIN16_TMA_SM12 && !defined(LF_BUILD_NO_SM120)

#include <cuda.h>
#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
#define GI16_SM12_DEV 1
#else
#define GI16_SM12_DEV 0
#endif

namespace gridin16sm12 {
namespace {

constexpr int MAX_DEVS = 64;
constexpr int BM = 64;
constexpr int BN = 256;
constexpr int BK = 32;
constexpr int SA_SLAB = BM * BK * 2;  // 4,096 B per 32-channel slab
constexpr int SB = BN * BK * 2;       // 16,384 B per 256x32 weight tile
constexpr size_t TAIL_BYTES = 2432u;  // 2,176 B (Wb_t 2x1KB / Os[16][68]) + align + 128 B mbB[2]

template <int C>
constexpr size_t smemBytesFor() {
  return (size_t)(C / BK) * (size_t)SA_SLAB + 2u * (size_t)SB + TAIL_BYTES;
}

static_assert(smemBytesFor<256>() == 67968u  && smemBytesFor<256>() <= 101376u);
static_assert(smemBytesFor<320>() == 76160u  && smemBytesFor<320>() <= 101376u);
static_assert(smemBytesFor<384>() == 84352u  && smemBytesFor<384>() <= 101376u);
static_assert(smemBytesFor<448>() == 92544u  && smemBytesFor<448>() <= 101376u);
static_assert(smemBytesFor<512>() == 100736u && smemBytesFor<512>() <= 101376u);

constexpr int READY_256 = 1 << 0;
constexpr int READY_320 = 1 << 1;
constexpr int READY_384 = 1 << 2;
constexpr int READY_448 = 1 << 3;
constexpr int READY_512 = 1 << 4;

static bool envEnabled() {
#if LF_GRIDIN16_TMA_SM12_ENV
  static const bool enabled = [] {
    const char* v = std::getenv("LF_GRIDIN16_TMA_SM12");
    return !v || std::strcmp(v, "1") == 0;
  }();
  return enabled;
#else
  return true;
#endif
}

static bool rangeOverlaps(const void* p0, size_t n0, const void* p1, size_t n1) {
  if (!p0 || !p1 || n0 == 0 || n1 == 0) return false;
  const uintptr_t a0 = reinterpret_cast<uintptr_t>(p0);
  const uintptr_t b0 = reinterpret_cast<uintptr_t>(p1);
  const uintptr_t a1 = (a0 <= UINTPTR_MAX - n0) ? (a0 + n0) : UINTPTR_MAX;
  const uintptr_t b1 = (b0 <= UINTPTR_MAX - n1) ? (b0 + n1) : UINTPTR_MAX;
  return a0 < b1 && b0 < a1;
}

using EncodeTiledFn = CUresult(CUDAAPI*)(
    CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
    const cuuint64_t*, const cuuint32_t*, const cuuint32_t*,
    CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion,
    CUtensorMapFloatOOBfill);

static EncodeTiledFn lookupTmaEncoderNonFatal() {
  static std::atomic<int> sState{0};  // 0=unprobed, 1=ok, -1=unavailable
  static EncodeTiledFn sFn = nullptr;
  const int st = sState.load(std::memory_order_acquire);
  if (st != 0) return st > 0 ? sFn : nullptr;
  static std::mutex sMu;
  std::lock_guard<std::mutex> lock(sMu);
  const int st2 = sState.load(std::memory_order_acquire);
  if (st2 != 0) return st2 > 0 ? sFn : nullptr;
  void* ptr = nullptr;
  cudaDriverEntryPointQueryResult qres = cudaDriverEntryPointSymbolNotFound;
  const cudaError_t e = cudaGetDriverEntryPointByVersion(
      "cuTensorMapEncodeTiled", &ptr, 12000, cudaEnableDefault, &qres);
  if (e != cudaSuccess || qres != cudaDriverEntryPointSuccess || !ptr) {
    if (e != cudaSuccess && cudaPeekAtLastError() == e) (void)cudaGetLastError();
    sState.store(-1, std::memory_order_release);
    return nullptr;
  }
  sFn = reinterpret_cast<EncodeTiledFn>(ptr);
  sState.store(1, std::memory_order_release);
  return sFn;
}

static bool encodeTmaW(CUtensorMap* desc, const half* wt, int N, int C) {
  EncodeTiledFn fn = lookupTmaEncoderNonFatal();
  if (!fn || !wt || (((uintptr_t)wt & 15u) != 0u)) return false;
  cuuint64_t gdim[2] = {(cuuint64_t)C, (cuuint64_t)N};
  cuuint64_t gstr[1] = {(cuuint64_t)C * 2u};
  cuuint32_t bdim[2] = {(cuuint32_t)BK, (cuuint32_t)BN};
  cuuint32_t estr[2] = {1u, 1u};
  const CUresult r = fn(
      desc, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2u,
      const_cast<void*>(static_cast<const void*>(wt)),
      gdim, gstr, bdim, estr,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return r == CUDA_SUCCESS;
}

#if GI16_SM12_DEV
__device__ __forceinline__ void mb_init(uint64_t* m, int cnt) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(m);
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(cnt));
}

__device__ __forceinline__ void mb_expect(uint64_t* m, int bytes) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(m);
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(bytes) : "memory");
}

__device__ __forceinline__ void mb_wait(uint64_t* m, int phase) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(m);
  asm volatile(
    "{\n.reg .pred p;\nL_GI16_WAIT_%=:\n"
    "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
    "@!p bra L_GI16_WAIT_%=;\n}\n" :: "r"(a), "r"(phase) : "memory");
}

__device__ __forceinline__ void tma_2d(void* dst, const CUtensorMap* desc, uint64_t* m, int c0, int c1) {
  uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
  uint32_t ma = (uint32_t)__cvta_generic_to_shared(m);
  asm volatile(
    "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
    " [%0], [%1, {%2, %3}], [%4];"
    :: "r"(d), "l"(desc), "r"(c0), "r"(c1), "r"(ma) : "memory");
}

__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}

__device__ __forceinline__ void ldsm2(uint32_t (&r)[2], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
               : "=r"(r[0]), "=r"(r[1]) : "r"(a));
}

__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t sw64b(uint32_t base, int row, int k16) {
  const int ch = ((k16 >> 3) ^ ((row >> 1) & 3)) << 4;
  return base + (uint32_t)(row * 64 + ch);
}

__device__ __forceinline__ void turn4(uint32_t (&v)[4], int lane) {
  const int p1 = lane & 1;
  uint32_t t0 = __shfl_xor_sync(~0u, p1 ? v[0] : v[1], 1);
  uint32_t t1 = __shfl_xor_sync(~0u, p1 ? v[2] : v[3], 1);
  if (p1) { v[0] = t0; v[2] = t1; } else { v[1] = t0; v[3] = t1; }
  const int p2 = (lane >> 1) & 1;
  uint32_t u0 = __shfl_xor_sync(~0u, p2 ? v[0] : v[2], 2);
  uint32_t u1 = __shfl_xor_sync(~0u, p2 ? v[1] : v[3], 2);
  if (p2) { v[0] = u0; v[1] = u1; } else { v[2] = u0; v[3] = u1; }
}

__device__ __forceinline__ void storeRow8(half* qkvgOut, size_t rowLocal, int colBase,
                                          size_t count, int N, int Wd,
                                          const float* __restrict__ gateBias,
                                          float f0, float f1, float f2, float f3,
                                          float f4, float f5, float f6, float f7, int lane) {
  uint32_t lo[4] = { __float_as_uint(f0), __float_as_uint(f2), __float_as_uint(f4), __float_as_uint(f6) };
  uint32_t hi[4] = { __float_as_uint(f1), __float_as_uint(f3), __float_as_uint(f5), __float_as_uint(f7) };
  turn4(lo, lane);
  turn4(hi, lane);
  if (rowLocal >= count) return;
  const int tig = lane & 3;
  const int c = colBase + tig * 8;
  uint4 out;
  uint32_t* o = reinterpret_cast<uint32_t*>(&out);
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    half2 r = __floats2half2_rn(__uint_as_float(lo[s]), __uint_as_float(hi[s]));
    o[s] = *reinterpret_cast<const uint32_t*>(&r);
  }
  if (gateBias && c >= 3 * Wd) {
    const int gc = c - 3 * Wd;
    const float4 b0 = __ldg(reinterpret_cast<const float4*>(gateBias + gc));
    const float4 b1 = __ldg(reinterpret_cast<const float4*>(gateBias + gc + 4));
    half2* h = reinterpret_cast<half2*>(&out);
    float2 a0 = __half22float2(h[0]), a1 = __half22float2(h[1]);
    float2 a2 = __half22float2(h[2]), a3 = __half22float2(h[3]);
    h[0] = __floats2half2_rn(a0.x + b0.x, a0.y + b0.y);
    h[1] = __floats2half2_rn(a1.x + b0.z, a1.y + b0.w);
    h[2] = __floats2half2_rn(a2.x + b1.x, a2.y + b1.y);
    h[3] = __floats2half2_rn(a3.x + b1.z, a3.y + b1.w);
  }
  *reinterpret_cast<uint4*>(qkvgOut + rowLocal * (size_t)N + c) = out;
}
#endif

// Portable architecture probe kernel (compiles real body ONLY on sm_120a / sm_121a).
__global__ void __launch_bounds__(32) gi16Sm12ProbeK(int* out) {
#if GI16_SM12_DEV
  __shared__ unsigned char pad[2048];
  const int tid = (int)threadIdx.x;
  pad[tid] = (unsigned char)(tid + 1);
  __syncthreads();
  int v = (int)pad[tid ^ 1] + (int)pad[(tid + 7) & 31] + (int)pad[(tid + 13) & 31];
  if (out) out[tid] = v;
#else
  (void)out;
  __trap();
#endif
}

__global__ void packQkvgTransposeK(const half* __restrict__ wIn, half* __restrict__ wtOut, int C, int N) {
#if GI16_SM12_DEV
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t tot = (size_t)C * (size_t)N;
  if (idx < tot) {
    const int k = (int)(idx / (size_t)N);
    const int n = (int)(idx - (size_t)k * (size_t)N);
    wtOut[(size_t)n * (size_t)C + (size_t)k] = wIn[idx];
  }
#else
  (void)wIn; (void)wtOut; (void)C; (void)N;
  __trap();
#endif
}

__global__ void packWbTransposeK(const half* __restrict__ wbIn, half* __restrict__ wbOut, int C, int heads) {
#if GI16_SM12_DEV
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t tot = (size_t)16 * (size_t)C;
  if (idx < tot) {
    const int h = (int)(idx / (size_t)C);
    const int k = (int)(idx - (size_t)h * (size_t)C);
    wbOut[idx] = (h < heads) ? wbIn[(size_t)k * (size_t)heads + (size_t)h] : __float2half(0.f);
  }
#else
  (void)wbIn; (void)wbOut; (void)C; (void)heads;
  __trap();
#endif
}

template <int C, bool TR>
__global__ void __launch_bounds__(256, 1)
gridIn16FusedSm12K(const __nv_bfloat16* __restrict__ pair,
                   const float* __restrict__ sc, const float* __restrict__ of,
                   const __grid_constant__ CUtensorMap tB,
                   const half* __restrict__ wbTrans,
                   const float* __restrict__ gateBias,
                   half* __restrict__ qkvgOut,
                   half* __restrict__ biasOut,
                   int n, int Wd, int heads, int biasStride, bool biasSwap, float biasScale,
                   size_t q0, size_t count) {
#if GI16_SM12_DEV
  constexpr int NK = C / BK;
  constexpr size_t SA_TOT = (size_t)NK * (size_t)SA_SLAB;
  constexpr size_t TAIL_OFF = SA_TOT + 2u * (size_t)SB;
  // Tail layout: [0..2176) holds double-buffered 1 KB Wb_t slabs during PairBias MMA,
  // then coalesced half Os[16][68] (2,176 B) during bias store; mbB[2] sits at +2304 B.
  extern __shared__ __align__(128) unsigned char smem[];
  uint64_t* mbB = reinterpret_cast<uint64_t*>(smem + TAIL_OFF + 2304u);

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const size_t blkOff = (size_t)blockIdx.x * (size_t)BM;
  if (blkOff >= count) return;

  const int N = 4 * Wd;
  const int nTiles = N / BN;
  const unsigned nu = (unsigned)n;
  const bool doBias = (biasOut != nullptr);

  if (tid == 0) {
    mb_init(&mbB[0], 1);
    mb_init(&mbB[1], 1);
  }
  __syncthreads();

  // ALWAYS prefetch BOTH initial B tiles (slot 0 and slot 1) before LN + PairBias — never blocked by PairBias!
  if (tid == 0) {
    mb_expect(&mbB[0], SB);
    tma_2d(smem + SA_TOT, &tB, &mbB[0], 0, 0);
    mb_expect(&mbB[1], SB);
    tma_2d(smem + SA_TOT + SB, &tB, &mbB[1], BK, 0);
  }

  // Phase 1: Exact lnNormHeadsK LayerNorm (8 warps x 8 rows = 64 rows -> SWIZZLE_64B slabs in smem[0..SA_TOT)).
  constexpr int K = C / 32;
  const int rStart = warp * 8;
  if constexpr (K % 4 == 0) {
    constexpr int VEC = (K % 8 == 0) ? 8 : 4;
    constexpr int KK = K / VEC;
    float lsc[K], lof[K];
#pragma unroll
    for (int kk = 0; kk < KK; ++kk) {
      const int ch = (lane + 32 * kk) * VEC;
#pragma unroll
      for (int e = 0; e < VEC / 4; ++e) {
        *reinterpret_cast<float4*>(lsc + kk * VEC + 4 * e) = __ldg(reinterpret_cast<const float4*>(sc + ch + 4 * e));
        *reinterpret_cast<float4*>(lof + kk * VEC + 4 * e) = __ldg(reinterpret_cast<const float4*>(of + ch + 4 * e));
      }
    }
#pragma unroll
    for (int bi = 0; bi < 8; ++bi) {
      const int rl = rStart + bi;
      const size_t localRow = blkOff + (size_t)rl;
      const bool live = localRow < count;
      size_t srcRow = 0;
      if (live) {
        const unsigned q = (unsigned)(q0 + localRow);
        if constexpr (TR) {
          const unsigned colJ = q / nu;
          const unsigned rowI = q - colJ * nu;
          srcRow = (size_t)rowI * (size_t)nu + (size_t)colJ;
        } else {
          srcRow = (size_t)q;
        }
      }
      const __nv_bfloat16* xp = pair + srcRow * (size_t)C;
      float v[K], s = 0.f, ss = 0.f;
#pragma unroll
      for (int kk = 0; kk < KK; ++kk) {
        const int ch = (lane + 32 * kk) * VEC;
        if constexpr (VEC == 8) {
          const uint4 w = live ? *reinterpret_cast<const uint4*>(xp + ch) : make_uint4(0u, 0u, 0u, 0u);
          const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&w);
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float2 f = __bfloat1622float2(h2[e]);
            v[kk * 8 + 2 * e]     = f.x;
            v[kk * 8 + 2 * e + 1] = f.y;
            s += f.x + f.y;
            ss += f.x * f.x + f.y * f.y;
          }
        } else {
          const uint2 w = live ? *reinterpret_cast<const uint2*>(xp + ch) : make_uint2(0u, 0u);
          const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&w);
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const float2 f = __bfloat1622float2(h2[e]);
            v[kk * 4 + 2 * e]     = f.x;
            v[kk * 4 + 2 * e + 1] = f.y;
            s += f.x + f.y;
            ss += f.x * f.x + f.y * f.y;
          }
        }
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) {
        s  += __shfl_xor_sync(~0u, s, o);
        ss += __shfl_xor_sync(~0u, ss, o);
      }
      const float mean = s / (float)C;
      const float inv  = rsqrtf(fmaxf(ss / (float)C - mean * mean, 0.f) + 1e-5f);
#pragma unroll
      for (int kk = 0; kk < KK; ++kk) {
        const int ch = (lane + 32 * kk) * VEC;
        const int kt = ch >> 5;
        const int kl = ch & 31;
        half* dst = reinterpret_cast<half*>(smem + (size_t)kt * (size_t)SA_SLAB + (size_t)rl * 64u +
                                            (size_t)(((kl >> 3) ^ ((rl >> 1) & 3)) << 4) + (size_t)((kl & 7) * 2));
        if constexpr (VEC == 8) {
          uint4 out = make_uint4(0u, 0u, 0u, 0u);
          if (live) {
            half2* o2 = reinterpret_cast<half2*>(&out);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const int idx = kk * 8 + 2 * e;
              o2[e] = __floats2half2_rn((v[idx] - mean) * inv * lsc[idx] + lof[idx],
                                        (v[idx + 1] - mean) * inv * lsc[idx + 1] + lof[idx + 1]);
            }
          }
          *reinterpret_cast<uint4*>(dst) = out;
        } else {
          uint2 out = make_uint2(0u, 0u);
          if (live) {
            half2* o2 = reinterpret_cast<half2*>(&out);
            const int idx = kk * 4;
            o2[0] = __floats2half2_rn((v[idx + 0] - mean) * inv * lsc[idx + 0] + lof[idx + 0],
                                      (v[idx + 1] - mean) * inv * lsc[idx + 1] + lof[idx + 1]);
            o2[1] = __floats2half2_rn((v[idx + 2] - mean) * inv * lsc[idx + 2] + lof[idx + 2],
                                      (v[idx + 3] - mean) * inv * lsc[idx + 3] + lof[idx + 3]);
          }
          *reinterpret_cast<uint2*>(dst) = out;
        }
      }
    }
  } else {
    // C = 320 (K=10) and C = 448 (K=14): exact lnNormHeadsK scalar branch order!
    float lsc[K], lof[K];
#pragma unroll
    for (int k = 0; k < K; ++k) {
      lsc[k] = __ldg(sc + lane + 32 * k);
      lof[k] = __ldg(of + lane + 32 * k);
    }
#pragma unroll
    for (int bi = 0; bi < 8; ++bi) {
      const int rl = rStart + bi;
      const size_t localRow = blkOff + (size_t)rl;
      const bool live = localRow < count;
      size_t srcRow = 0;
      if (live) {
        const unsigned q = (unsigned)(q0 + localRow);
        if constexpr (TR) {
          const unsigned colJ = q / nu;
          const unsigned rowI = q - colJ * nu;
          srcRow = (size_t)rowI * (size_t)nu + (size_t)colJ;
        } else {
          srcRow = (size_t)q;
        }
      }
      const __nv_bfloat16* xp = pair + srcRow * (size_t)C;
      float v[K], s = 0.f, ss = 0.f;
#pragma unroll
      for (int k = 0; k < K; ++k) {
        const float x = live ? __bfloat162float(xp[lane + 32 * k]) : 0.f;
        v[k] = x;
        s += x;
        ss += x * x;
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) {
        s  += __shfl_xor_sync(~0u, s, o);
        ss += __shfl_xor_sync(~0u, ss, o);
      }
      const float mean = s / (float)C;
      const float inv  = rsqrtf(fmaxf(ss / (float)C - mean * mean, 0.f) + 1e-5f);
      const int swCol = ((((lane >> 3) ^ ((rl >> 1) & 3)) << 4)) + ((lane & 7) * 2);
#pragma unroll
      for (int k = 0; k < K; ++k) {
        const half hv = live ? __float2half((v[k] - mean) * inv * lsc[k] + lof[k]) : __float2half(0.f);
        *reinterpret_cast<half*>(smem + (size_t)k * (size_t)SA_SLAB + (size_t)rl * 64u + (size_t)swCol) = hv;
      }
    }
  }
  __syncthreads();

  const uint32_t smBase = (uint32_t)__cvta_generic_to_shared(smem);
  const int g = lane >> 2, tig = lane & 3;
  const int aK8 = (lane >> 4) * 8;
  const int bK8L = ((lane >> 3) & 1) * 8;

  // Phase 2 (V3): ALL 8 WARPS PairBias (warps 0..3 -> heads 0..7, warps 4..7 -> heads 8..15),
  // double-buffering 1 KB Wb_t slabs in tail SMEM + coalesced half Os[16][68] global store.
  if (doBias) {
    const uint32_t smTail = smBase + (uint32_t)TAIL_OFF;
    const int bWarpM = warp & 3;
    const int bWarpH = (warp >> 2) * 8;
    const int aRowB  = bWarpM * 16 + (lane & 15);
    const int bRowB  = bWarpH + (lane & 7);
    float accB[4] = {};
    auto loadWbSlab = [&](int kt, int buf) {
      if (tid < 64) {
        const int h = tid >> 2;
        const int k8 = (tid & 3) << 3;
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(wbTrans + (size_t)h * (size_t)C + kt * 32 + k8));
        half* dst = reinterpret_cast<half*>(smem + TAIL_OFF + (size_t)buf * 1024u +
                                            (size_t)h * 64u + (size_t)(((k8 >> 3) ^ ((h >> 1) & 3)) << 4));
        *reinterpret_cast<uint4*>(dst) = v;
      }
    };
    loadWbSlab(0, 0);
    __syncthreads();
#pragma unroll
    for (int kt = 0; kt < NK; ++kt) {
      const int cur = kt & 1;
      if (kt + 1 < NK) loadWbSlab(kt + 1, cur ^ 1);
      const uint32_t baseA  = smBase + (uint32_t)(kt * SA_SLAB);
      const uint32_t baseWb = smTail + (uint32_t)(cur * 1024);
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int kOff = ks * 16;
        uint32_t fa[4], fb[2];
        ldsm4(fa, sw64b(baseA,  aRowB, kOff + aK8));
        ldsm2(fb, sw64b(baseWb, bRowB, kOff + bK8L));
        mma16816(accB, fa, fb[0], fb[1]);
      }
      __syncthreads();
    }
    constexpr int LDO = 68;
    half* Os = reinterpret_cast<half*>(smem + TAIL_OFF);
    const int r0 = bWarpM * 16 + g, r1 = r0 + 8;
    const int h0 = bWarpH + tig * 2;
    Os[h0 * LDO + r0]       = __float2half(biasScale * accB[0]);
    Os[h0 * LDO + r1]       = __float2half(biasScale * accB[2]);
    Os[(h0 + 1) * LDO + r0] = __float2half(biasScale * accB[1]);
    Os[(h0 + 1) * LDO + r1] = __float2half(biasScale * accB[3]);
    __syncthreads();
    for (int h = warp; h < heads; h += 8) {
#pragma unroll
      for (int r = lane; r < BM; r += 32) {
        const size_t lr = blkOff + (size_t)r;
        if (lr < count) {
          const unsigned q = (unsigned)(q0 + lr);
          const unsigned rowI = TR ? (q - (q / nu) * nu) : (q / nu);
          const unsigned colJ = TR ? (q / nu) : (q - rowI * nu);
          const unsigned bi = biasSwap ? colJ : rowI;
          const unsigned bj = biasSwap ? rowI : colJ;
          half* dstRow = biasOut + ((size_t)h * (size_t)nu + (size_t)bi) * (size_t)biasStride;
          dstRow[bj] = Os[h * LDO + r];
          if (biasStride > n && bj + 1u == nu) {
            for (int pj = n; pj < biasStride; ++pj) dstRow[pj] = __float2half(0.f);
          }
        }
      }
    }
  }

  // Phase 3: A-Resident Single-Pass N-Loop 64x256 2D TMA Q/K/V/Gate GEMM (0 B stack, 0 B spills!).
  const int wm = warp >> 2, wn = warp & 3;
  const int aRow  = wm * 32 + (lane & 15);
  const int bRowL = wn * 64 + (lane & 7) + ((lane >> 4) * 8);
  const uint32_t smBBase = smBase + (uint32_t)SA_TOT;
  int ph0 = 0, ph1 = 0;
  int step = 0;
  const int totSteps = nTiles * NK;

  for (int nt = 0; nt < nTiles; ++nt) {
    float acc[2][8][4] = {};
    for (int kt = 0; kt < NK; ++kt, ++step) {
      const int st = step & 1;
      if (st == 0) { mb_wait(&mbB[0], ph0); ph0 ^= 1; }
      else         { mb_wait(&mbB[1], ph1); ph1 ^= 1; }

      const uint32_t baseA = smBase + (uint32_t)(kt * SA_SLAB);
      const uint32_t baseB = smBBase + (uint32_t)(st * SB);
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int kOff = ks * 16;
        uint32_t fa[2][4];
        ldsm4(fa[0], sw64b(baseA, aRow,      kOff + aK8));
        ldsm4(fa[1], sw64b(baseA, aRow + 16, kOff + aK8));
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          uint32_t fb[4];
          ldsm4(fb, sw64b(baseB, bRowL + ni * 16, kOff + bK8L));
          mma16816(acc[0][2 * ni],     fa[0], fb[0], fb[1]);
          mma16816(acc[0][2 * ni + 1], fa[0], fb[2], fb[3]);
          mma16816(acc[1][2 * ni],     fa[1], fb[0], fb[1]);
          mma16816(acc[1][2 * ni + 1], fa[1], fb[2], fb[3]);
        }
      }
      __syncthreads();
      const int nxt = step + 2;
      if (nxt < totSteps && tid == 0) {
        const int nnt = nxt / NK;
        const int nkt = nxt - nnt * NK;
        mb_expect(&mbB[st], SB);
        tma_2d(smem + SA_TOT + (size_t)st * SB, &tB, &mbB[st], nkt * BK, nnt * BN);
      }
    }
    const int n0 = nt * BN;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      const size_t r0 = blkOff + (size_t)(wm * 32 + mi * 16 + g);
      const size_t r1 = r0 + 8u;
#pragma unroll
      for (int nb = 0; nb < 2; ++nb) {
        const int colBase = n0 + wn * 64 + nb * 32;
        storeRow8(qkvgOut, r0, colBase, count, N, Wd, gateBias,
            acc[mi][nb*4+0][0], acc[mi][nb*4+0][1], acc[mi][nb*4+1][0], acc[mi][nb*4+1][1],
            acc[mi][nb*4+2][0], acc[mi][nb*4+2][1], acc[mi][nb*4+3][0], acc[mi][nb*4+3][1], lane);
        storeRow8(qkvgOut, r1, colBase, count, N, Wd, gateBias,
            acc[mi][nb*4+0][2], acc[mi][nb*4+0][3], acc[mi][nb*4+1][2], acc[mi][nb*4+1][3],
            acc[mi][nb*4+2][2], acc[mi][nb*4+2][3], acc[mi][nb*4+3][2], acc[mi][nb*4+3][3], lane);
      }
    }
  }
#else
  (void)pair; (void)sc; (void)of; (void)tB; (void)wbTrans; (void)gateBias;
  (void)qkvgOut; (void)biasOut; (void)n; (void)Wd; (void)heads; (void)biasStride;
  (void)biasSwap; (void)biasScale; (void)q0; (void)count;
  __trap();
#endif
}

static std::array<std::atomic<int>, MAX_DEVS> sMaskCache{};

static bool streamCapturing(cudaStream_t stream) {
  cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
  const cudaError_t e = cudaStreamIsCapturing(stream, &st);
  if (e != cudaSuccess) {
    if (cudaPeekAtLastError() == e) (void)cudaGetLastError();
    return true;
  }
  return st != cudaStreamCaptureStatusNone;
}

static int currentDeviceSafe() {
  int dev = -1;
  const cudaError_t e = cudaGetDevice(&dev);
  if (e != cudaSuccess || dev < 0 || dev >= MAX_DEVS) {
    if (e != cudaSuccess && cudaPeekAtLastError() == e) (void)cudaGetLastError();
    return -1;
  }
  return dev;
}

static int initMaskDev(int dev, cudaStream_t stream) {
  if (dev < 0 || dev >= MAX_DEVS) return 0;
  if (cudaPeekAtLastError() != cudaSuccess) return 0;
  static std::mutex sInitMu;
  std::lock_guard<std::mutex> lock(sInitMu);
  const int cached = sMaskCache[dev].load(std::memory_order_acquire);
  if (cached != 0) return cached > 0 ? cached : 0;
  if (streamCapturing(stream)) return 0;

  auto getAttr = [dev](cudaDeviceAttr attr, int& out) -> bool {
    const cudaError_t e = cudaDeviceGetAttribute(&out, attr, dev);
    if (e == cudaSuccess) return true;
    if (cudaPeekAtLastError() == e) (void)cudaGetLastError();
    return false;
  };
  int maj = 0, min = 0, optin = 0, sms = 0;
  if (!getAttr(cudaDevAttrComputeCapabilityMajor, maj) ||
      !getAttr(cudaDevAttrComputeCapabilityMinor, min) ||
      !getAttr(cudaDevAttrMaxSharedMemoryPerBlockOptin, optin) ||
      !getAttr(cudaDevAttrMultiProcessorCount, sms)) {
    sMaskCache[dev].store(-1, std::memory_order_release);
    return 0;
  }
  if (maj != 12 || (min != 0 && min != 1) || sms < LF_GRIDIN16_TMA_SM12_MIN_SMS) {
    sMaskCache[dev].store(-1, std::memory_order_release);
    return 0;
  }
  cudaFuncAttributes attr{};
  const cudaError_t pe = cudaFuncGetAttributes(&attr, gi16Sm12ProbeK);
  if (pe != cudaSuccess ||
      attr.maxThreadsPerBlock != 32 || attr.sharedSizeBytes < 2048 || attr.numRegs <= 4 ||
      (attr.ptxVersion != 120 && attr.ptxVersion != 121)) {
    if (pe != cudaSuccess && cudaPeekAtLastError() == pe) (void)cudaGetLastError();
    sMaskCache[dev].store(-1, std::memory_order_release);
    return 0;
  }
  if (!lookupTmaEncoderNonFatal()) {
    sMaskCache[dev].store(-1, std::memory_order_release);
    return 0;
  }
  const int targetBin = maj * 10 + min;
  auto prep = [targetBin, optin](auto fn, size_t sm) {
    if ((size_t)optin < sm) return false;
    cudaFuncAttributes a{};
    int blocks = 0;
    cudaError_t e = cudaFuncGetAttributes(&a, fn);
    if (e != cudaSuccess) {
      if (cudaPeekAtLastError() == e) (void)cudaGetLastError();
      return false;
    }
    if (a.numRegs <= 4 || a.binaryVersion != targetBin || (size_t)a.sharedSizeBytes + sm > (size_t)optin)
      return false;
    e = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    if (e != cudaSuccess) {
      if (cudaPeekAtLastError() == e) (void)cudaGetLastError();
      return false;
    }
    e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, fn, 256, sm);
    if (e != cudaSuccess) {
      if (cudaPeekAtLastError() == e) (void)cudaGetLastError();
      return false;
    }
    return blocks >= 1;
  };
  auto prepWidth = [&](auto cTag) {
    constexpr int C = decltype(cTag)::value;
    constexpr size_t sm = smemBytesFor<C>();
    return prep(gridIn16FusedSm12K<C, false>, sm) && prep(gridIn16FusedSm12K<C, true>, sm);
  };

  int mask = 0;
  if (prepWidth(std::integral_constant<int, 256>{})) mask |= READY_256;
  if (prepWidth(std::integral_constant<int, 320>{})) mask |= READY_320;
  if (prepWidth(std::integral_constant<int, 384>{})) mask |= READY_384;
  if (prepWidth(std::integral_constant<int, 448>{})) mask |= READY_448;
  if (prepWidth(std::integral_constant<int, 512>{})) mask |= READY_512;

  sMaskCache[dev].store(mask ? mask : -1, std::memory_order_release);
  return mask;
}

static int bitForC(int C) {
  switch (C) {
    case 256: return READY_256;
    case 320: return READY_320;
    case 384: return READY_384;
    case 448: return READY_448;
    case 512: return READY_512;
    default:  return 0;
  }
}

}  // namespace

void warm() {
  if (!envEnabled()) return;
  const int dev = currentDeviceSafe();
  if (dev < 0) return;
  if (sMaskCache[dev].load(std::memory_order_acquire) == 0) (void)initMaskDev(dev, 0);
}

bool readyFor(int C) {
  if (!envEnabled()) return false;
  const int bit = bitForC(C);
  if (!bit) return false;
  const int dev = currentDeviceSafe();
  if (dev < 0) return false;
  int mask = sMaskCache[dev].load(std::memory_order_acquire);
  if (mask == 0) mask = initMaskDev(dev, 0);
  return mask > 0 && ((mask & bit) != 0);
}

bool packWeights(const half* wQkvg, int C, int N, half* wtOut,
                 const half* wBias, int heads, half* wbOut, cudaStream_t stream) {
  if (!wQkvg || !wtOut || C <= 0 || N <= 0 || !readyFor(C)) return false;
  if (cudaPeekAtLastError() != cudaSuccess) return false;
  const size_t nel = (size_t)C * (size_t)N;
  const size_t wBytes = nel * sizeof(half);
  if (rangeOverlaps(wQkvg, wBytes, wtOut, wBytes)) return false;
  packQkvgTransposeK<<<(unsigned)((nel + 255u) / 256u), 256u, 0, stream>>>(wQkvg, wtOut, C, N);
  if (cudaPeekAtLastError() != cudaSuccess) return false;
  if (wBias && wbOut && heads > 0 && heads <= 16) {
    const size_t nb = (size_t)16 * (size_t)C;
    if (rangeOverlaps(wBias, (size_t)C * (size_t)heads * sizeof(half), wbOut, nb * sizeof(half))) return false;
    packWbTransposeK<<<(unsigned)((nb + 255u) / 256u), 256u, 0, stream>>>(wBias, wbOut, C, heads);
    if (cudaPeekAtLastError() != cudaSuccess) return false;
  }
  return true;
}

bool launch(int C, bool tr,
            const __nv_bfloat16* pair, const float* lnScale, const float* lnOffset,
            const half* wtQkvg, const half* wbTrans, const float* gateBias,
            half* qkvgOut, half* biasOut,
            int n, int Wd, int heads, int biasStride, bool biasSwap, float biasScale,
            size_t q0, size_t count, cudaStream_t stream) {
  if (!envEnabled()) return false;
  if (cudaPeekAtLastError() != cudaSuccess) return false;
  const int bit = bitForC(C);
  if (!bit || !pair || !lnScale || !lnOffset || !wtQkvg || !qkvgOut) return false;
  if (biasOut && !wbTrans) return false;
  if (n <= 0 || n > 65535 || Wd <= 0 || Wd > 16384 || (Wd & 63) != 0 || heads <= 0 || heads > 16) return false;
  const size_t totalPairs = (size_t)n * (size_t)n;
  if (count == 0 || q0 > totalPairs || count > totalPairs - q0) return false;
  if (biasOut && (biasStride < n || (biasStride & 7) != 0)) return false;
  if ((((uintptr_t)pair | (uintptr_t)lnScale | (uintptr_t)lnOffset | (uintptr_t)wtQkvg | (uintptr_t)qkvgOut) & 15u) != 0u) return false;
  if (gateBias && (((uintptr_t)gateBias & 15u) != 0u)) return false;
  if (wbTrans && (((uintptr_t)wbTrans & 15u) != 0u)) return false;
  if (biasOut && (((uintptr_t)biasOut & 15u) != 0u)) return false;

  const int N = 4 * Wd;
  const size_t pairBytes = totalPairs * (size_t)C * sizeof(__nv_bfloat16);
  const size_t normBytes = (size_t)C * sizeof(float);
  const size_t wtBytes   = (size_t)N * (size_t)C * sizeof(half);
  const size_t wbBytes   = (size_t)16 * (size_t)C * sizeof(half);
  const size_t gbBytes   = (size_t)Wd * sizeof(float);
  const size_t outBytes  = count * (size_t)N * sizeof(half);
  const size_t biasBytes = biasOut ? ((size_t)heads * (size_t)n * (size_t)biasStride * sizeof(half)) : 0u;
  if (rangeOverlaps(qkvgOut, outBytes, pair, pairBytes) ||
      rangeOverlaps(qkvgOut, outBytes, lnScale, normBytes) ||
      rangeOverlaps(qkvgOut, outBytes, lnOffset, normBytes) ||
      rangeOverlaps(qkvgOut, outBytes, wtQkvg, wtBytes) ||
      (wbTrans && rangeOverlaps(qkvgOut, outBytes, wbTrans, wbBytes)) ||
      (gateBias && rangeOverlaps(qkvgOut, outBytes, gateBias, gbBytes))) return false;
  if (biasOut &&
      (rangeOverlaps(biasOut, biasBytes, pair, pairBytes) ||
       rangeOverlaps(biasOut, biasBytes, lnScale, normBytes) ||
       rangeOverlaps(biasOut, biasBytes, lnOffset, normBytes) ||
       rangeOverlaps(biasOut, biasBytes, wtQkvg, wtBytes) ||
       rangeOverlaps(biasOut, biasBytes, wbTrans, wbBytes) ||
       rangeOverlaps(biasOut, biasBytes, qkvgOut, outBytes) ||
       (gateBias && rangeOverlaps(biasOut, biasBytes, gateBias, gbBytes)))) return false;

  const int dev = currentDeviceSafe();
  if (dev < 0) return false;
  int mask = sMaskCache[dev].load(std::memory_order_acquire);
  if (mask == 0) mask = initMaskDev(dev, stream);
  if (mask <= 0 || ((mask & bit) == 0)) return false;

  CUtensorMap tmB{};
  if (!encodeTmaW(&tmB, wtQkvg, N, C)) return false;

  const size_t gx = (count + (size_t)(BM - 1)) / (size_t)BM;
  if (gx == 0 || gx > (size_t)0x7fffffffu) return false;

  auto dispatch = [&](auto cTag) {
    constexpr int CW = decltype(cTag)::value;
    constexpr size_t sm = smemBytesFor<CW>();
    if (tr) {
      gridIn16FusedSm12K<CW, true><<<(unsigned)gx, 256u, sm, stream>>>(
          pair, lnScale, lnOffset, tmB, wbTrans, gateBias, qkvgOut, biasOut,
          n, Wd, heads, biasStride, biasSwap, biasScale, q0, count);
    } else {
      gridIn16FusedSm12K<CW, false><<<(unsigned)gx, 256u, sm, stream>>>(
          pair, lnScale, lnOffset, tmB, wbTrans, gateBias, qkvgOut, biasOut,
          n, Wd, heads, biasStride, biasSwap, biasScale, q0, count);
    }
    return true;
  };

  switch (C) {
    case 256: return dispatch(std::integral_constant<int, 256>{});
    case 320: return dispatch(std::integral_constant<int, 320>{});
    case 384: return dispatch(std::integral_constant<int, 384>{});
    case 448: return dispatch(std::integral_constant<int, 448>{});
    case 512: return dispatch(std::integral_constant<int, 512>{});
    default:  return false;
  }
}

}  // namespace gridin16sm12

#endif
