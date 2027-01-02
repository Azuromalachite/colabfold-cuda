// triprod8w12_tu.cu — Cycle 020 (TRIPROD8W-CED-COMPOSITE) sm_120a / sm_121a batched E4M3 TN engine.
// 3D TMA shared::cta SWIZZLE_64B (512 B aligned), unit=0x7F7F7F7Fu arg, Zero-SMEM 4-lane butterfly epilogue.
// Strictly arch-guarded by __CUDA_ARCH_FEAT_SM120_ALL || __CUDA_ARCH_FEAT_SM121_ALL so non-Blackwell builds
// compile cleanly to empty stubs with 0 warnings, 0 B stack, and 0 spills.
#include "triprod8w.h"
#if LF_TRIPROD8_WIDE
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <mutex>
#include "tu_common.cuh"

namespace triprod8w {

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
#define TP8W12_DEV 1
static __global__ void __launch_bounds__(32) tp8w12ProbeK(int* out) {
  __shared__ volatile int s[512];
  s[threadIdx.x] = (int)threadIdx.x;
  __syncthreads();
  if (out) out[threadIdx.x] = s[(threadIdx.x + 1) & 31];
}
#else
#define TP8W12_DEV 0
static __global__ void tp8w12ProbeK(int* out) { (void)out; }
#endif

using B16  = __nv_bfloat16;
using B162 = __nv_bfloat162;

#if TP8W12_DEV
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
  asm volatile("{\n .reg .pred P1;\n L_tp_%=:\n mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n @P1 bra D_tp_%=;\n bra L_tp_%=;\n D_tp_%=:\n }\n"
               :: "r"(b), "r"(par) : "memory");
}
__device__ __forceinline__ void tma3(uint32_t dst, const CUtensorMap* m, uint32_t bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(bar), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void ldsm4(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
template <int BID>
__device__ __forceinline__ void mx8(float* c, const uint32_t* a, uint32_t b0, uint32_t b1, uint32_t unit) {
  asm("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%11,0}, %10, {%11,0};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(unit), "n"(BID));
}
__device__ __forceinline__ void stCsU4(uint4* p, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n"
               :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ void stCsU2(uint2* p, uint2 v) {
  asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};\n"
               :: "l"(p), "r"(v.x), "r"(v.y) : "memory");
}
__device__ __forceinline__ void turn4(uint32_t (&w)[4], int lane) {
  const bool o1 = lane & 1, o2 = lane & 2;
  const uint32_t r0 = __shfl_xor_sync(~0u, o1 ? w[0] : w[1], 1);
  const uint32_t r1 = __shfl_xor_sync(~0u, o1 ? w[2] : w[3], 1);
  if (o1) { w[0] = r0; w[2] = r1; } else { w[1] = r0; w[3] = r1; }
  const uint32_t s0 = __shfl_xor_sync(~0u, o2 ? w[0] : w[2], 2);
  const uint32_t s1 = __shfl_xor_sync(~0u, o2 ? w[1] : w[3], 2);
  if (o2) { w[0] = s0; w[1] = s1; } else { w[2] = s0; w[3] = s1; }
}
#endif

template <int BM, int BN, int WM_W, int WN_W, int ST, int MINB, bool OUT_E4>
__global__ void __launch_bounds__(WM_W * WN_W * 32, MINB)
triProd8W12K(const __grid_constant__ CUtensorMap tmA, const __grid_constant__ CUtensorMap tmB,
             void* __restrict__ P, int L, int nCols, int D, int ldC, size_t csC, float alpha, uint32_t unit) {
#if TP8W12_DEV
  constexpr int BK = 64, NW = WM_W * WN_W;
  constexpr int WM = BM / WM_W, WN = BN / WN_W, MT = WM / 16, NT = WN / 8;
  constexpr uint32_t A_BYTES = (uint32_t)(BM * BK);
  constexpr uint32_t B_BYTES = (uint32_t)(BN * BK);
  constexpr uint32_t STG_BYTES = A_BYTES + B_BYTES;
  static_assert((A_BYTES & 511u) == 0 && (B_BYTES & 511u) == 0, "SWIZZLE_64B 512 B align");
  static_assert((WM % 16) == 0 && (WN % 32) == 0 && (BN % 32) == 0, "MMA/ldsm4/butterfly4 tile");
  static_assert((size_t)ST * STG_BYTES + (size_t)ST * 16u + 512u <= (MINB >= 2 ? 50176u : 101376u), "sm_120 SMEM budget");

  extern __shared__ __align__(512) uint8_t smraw[];
  const uint32_t s0 = su(smraw), pad = (512u - (s0 & 511u)) & 511u, sbase = s0 + pad;
  const uint32_t bars = sbase + (uint32_t)(ST * STG_BYTES);

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp / WN_W, wn = warp % WN_W;
  const int tm = (int)blockIdx.x, tn = (int)blockIdx.y, b = (int)blockIdx.z;
  const int m0 = tm * BM, n0 = tn * BN;
  const int nK = (D + BK - 1) / BK;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) { mb_init(bars + 8 * s, 1); mb_init(bars + 8 * (ST + s), NW); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  auto issue = [&](int kt) {
    const int s = kt % ST;
    const uint32_t st = sbase + (uint32_t)(s * STG_BYTES), fb = bars + (uint32_t)(8 * s);
    mb_expect(fb, STG_BYTES);
    tma3(st, &tmA, fb, kt * BK, m0, b);
    tma3(st + A_BYTES, &tmB, fb, kt * BK, n0, b);
  };
  if (tid == 0) {
#pragma unroll
    for (int kt = 0; kt < ST; ++kt) if (kt < nK) issue(kt);
  }

  float af[MT][NT][4];
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < NT; ++j) af[i][j][0] = af[i][j][1] = af[i][j][2] = af[i][j][3] = 0.f;

  auto offA = [&](int mt, int kk) -> uint32_t {
    const int row = wm * WM + mt * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ch16 = kk * 2 + (lane >> 4);
    return (uint32_t)(row * 64 + ((ch16 ^ ((row >> 1) & 3)) << 4));
  };
  auto offB = [&](int np_, int kk) -> uint32_t {
    const int row = wn * WN + np_ * 8 + (lane >> 4) * 8 + (lane & 7);
    const int ch16 = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 64 + ((ch16 ^ ((row >> 1) & 3)) << 4));
  };

  for (int kt = 0; kt < nK; ++kt) {
    const int s = kt % ST;
    if (tid == 0 && kt >= 1 && kt - 1 + ST < nK) {
      mb_wait(bars + 8 * (ST + (kt - 1) % ST), (uint32_t)(((kt - 1) / ST) & 1));
      issue(kt - 1 + ST);
    }
    __syncwarp();
    mb_wait(bars + 8 * s, (uint32_t)((kt / ST) & 1));
    const uint32_t aT = sbase + (uint32_t)(s * STG_BYTES), bT = aT + A_BYTES;
    uint32_t bReg[NT][2], aReg[2][4];
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
      for (int np_ = 0; np_ < NT; np_ += 2) {
        uint32_t r[4]; ldsm4(r, bT + offB(np_, kk));
        bReg[np_][0] = r[0]; bReg[np_][1] = r[1];
        bReg[np_ + 1][0] = r[2]; bReg[np_ + 1][1] = r[3];
      }
      ldsm4(aReg[0], aT + offA(0, kk));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int cur = mt & 1, nxt = cur ^ 1;
        if (mt + 1 < MT) ldsm4(aReg[nxt], aT + offA(mt + 1, kk));
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          if (kk == 0) mx8<0>(af[mt][nt], aReg[cur], bReg[nt][0], bReg[nt][1], unit);
          else         mx8<1>(af[mt][nt], aReg[cur], bReg[nt][0], bReg[nt][1], unit);
        }
      }
    }
    fence_async_smem(); __syncwarp();
    if (lane == 0) mb_arrive(bars + 8 * (ST + s));
  }

  // Zero-SMEM 4-lane butterfly epilogue (BF16 uint4 or E4M3 uint2!).
  // Exact bounds: row < L, col < nCols (ldC may be >= nCols).
  if constexpr (!OUT_E4) {
    B16* pBase = reinterpret_cast<B16*>(P) + (size_t)b * csC;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
      for (int hr = 0; hr < 2; ++hr) {
        const int row = m0 + wm * WM + mt * 16 + hr * 8 + g;
        const bool rowLive = (row < L);
#pragma unroll
        for (int ng = 0; ng + 3 < NT; ng += 4) {
          const int col = n0 + wn * WN + ng * 8 + tig * 8;
          uint32_t w[4];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float f0 = (hr ? af[mt][ng + j][2] : af[mt][ng + j][0]) * alpha;
            const float f1 = (hr ? af[mt][ng + j][3] : af[mt][ng + j][1]) * alpha;
            const B162 bv = __floats2bfloat162_rn(f0, f1);
            memcpy(&w[j], &bv, 4);
          }
          // Keep full-warp shuffle uniform even when a final 8-row group straddles L.
          turn4(w, lane);
          if (!rowLive) continue;
          if (col + 7 < nCols) stCsU4(reinterpret_cast<uint4*>(pBase + (size_t)row * (size_t)ldC + col), make_uint4(w[0], w[1], w[2], w[3]));
          else if (col < nCols) {
            const uint32_t ws[4] = {w[0], w[1], w[2], w[3]};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              if (col + 2 * k + 1 < nCols)
                *reinterpret_cast<uint32_t*>(pBase + (size_t)row * (size_t)ldC + col + 2 * k) = ws[k];
              else if (col + 2 * k < nCols)
                pBase[(size_t)row * (size_t)ldC + col + 2 * k] = *reinterpret_cast<const B16*>(&ws[k]);
            }
          }
        }
      }
    }
  } else {
    uint8_t* pBase = reinterpret_cast<uint8_t*>(P) + (size_t)b * csC;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
      for (int hr = 0; hr < 2; ++hr) {
        const int row = m0 + wm * WM + mt * 16 + hr * 8 + g;
        if (row >= L) continue;
#pragma unroll
        for (int ng = 0; ng + 3 < NT; ng += 4) {
          const int cBase = n0 + wn * WN + ng * 8;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int col = cBase + j * 8 + tig * 2;
            if (col >= nCols) continue;
            const float f0 = (hr ? af[mt][ng + j][2] : af[mt][ng + j][0]) * alpha;
            const float f1 = (hr ? af[mt][ng + j][3] : af[mt][ng + j][1]) * alpha;
            const uint32_t q16 = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(f0, f1), __NV_SATFINITE, __NV_E4M3);
            if (col + 1 < nCols) *reinterpret_cast<uint16_t*>(pBase + (size_t)row * (size_t)ldC + col) = (uint16_t)q16;
            else pBase[(size_t)row * (size_t)ldC + col] = (uint8_t)(q16 & 0xFFu);
          }
        }
      }
    }
  }
#else
  (void)tmA; (void)tmB; (void)P; (void)L; (void)nCols; (void)D; (void)ldC; (void)csC; (void)alpha; (void)unit;
#endif
}

template <int BM, int BN, int ST>
static constexpr size_t smemBytesOf() {
  return (size_t)ST * (size_t)(BM + BN) * 64u + (size_t)ST * 16u + 512u;
}

static lf_tu::TmaEncodeFn lookupTmaEncoderNonFatal() {
  // Cache successes and failures once. No global lock per operand on warm calls.
  static const lf_tu::TmaEncodeFn fn = []() -> lf_tu::TmaEncodeFn {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q{};
#if CUDART_VERSION >= 12050
    const cudaError_t e = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
#else
    const cudaError_t e = cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q);
#endif
    if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || !p) {
      (void)cudaGetLastError();
      return nullptr;
    }
    return reinterpret_cast<lf_tu::TmaEncodeFn>(p);
  }();
  return fn;
}

static bool encodeTma3D(CUtensorMap* out, const uint8_t* ptr,
                        uint64_t D, uint64_t npRows, uint64_t ld, uint64_t B, uint64_t cs,
                        uint32_t boxK, uint32_t boxRows) {
  auto fn = lookupTmaEncoderNonFatal();
  if (!fn || !out || !ptr || (((uintptr_t)ptr) & 15u) != 0) return false;
  if (D == 0 || npRows == 0 || ld == 0 || B == 0 || npRows > ld ||
      (D & 15u) != 0 || (ld & 15u) != 0 || (cs & 15u) != 0) return false;
  const cuuint64_t gDim[3] = { D, npRows, B };
  const cuuint64_t gStr[2] = { ld, cs };
  const cuuint32_t bDim[3] = { boxK, boxRows, 1u };
  const cuuint32_t eStr[3] = { 1u, 1u, 1u };
  return fn(out, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3u, const_cast<uint8_t*>(ptr),
            gDim, gStr, bDim, eStr,
            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

static constexpr int READY_50K = 1 << 0;  // Tiny32x64, Micro64, Bal128 (2-3 CTAs/SM)
static constexpr int READY_74K = 1 << 1;  // Macro256 ST=3 (1 CTA/SM, 74,288 B)
static constexpr int MAX_DEVS = 64;
static std::atomic<int> sMaskCache[MAX_DEVS]{};   // 0=uninit, -1=unavailable, >0=mask
static std::atomic<int> sSmsCache[MAX_DEVS]{};
static std::atomic<size_t> sL2Cache[MAX_DEVS]{};

static bool streamCapturing(cudaStream_t stream) {
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess) {
    (void)cudaGetLastError();
    return true;
  }
  return cap != cudaStreamCaptureStatusNone;
}

static int initMaskDev(int dev, cudaStream_t stream) {
  if (dev < 0 || dev >= MAX_DEVS) return 0;
  static std::mutex sInitMu;
  std::lock_guard<std::mutex> lock(sInitMu);
  const int cached = sMaskCache[dev].load(std::memory_order_acquire);
  if (cached != 0) return cached > 0 ? cached : 0;
  if (streamCapturing(stream)) return 0;
  int maj = 0, min = 0, sms = 0, l2 = 0, optin = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    sMaskCache[dev].store(-1, std::memory_order_release);
    return 0;
  }
  if (maj != 12 || (min != 0 && min != 1)) {
    sMaskCache[dev].store(-1, std::memory_order_release);
    return 0;
  }
  cudaFuncAttributes attr{};
  if (cudaFuncGetAttributes(&attr, tp8w12ProbeK) != cudaSuccess ||
      attr.maxThreadsPerBlock != 32 || attr.sharedSizeBytes < 2048 || attr.numRegs <= 4 ||
      (attr.ptxVersion != 120 && attr.ptxVersion != 121)) {
    (void)cudaGetLastError();
    sMaskCache[dev].store(-1, std::memory_order_release);
    return 0;
  }
  if (!lookupTmaEncoderNonFatal()) {
    sMaskCache[dev].store(-1, std::memory_order_release);
    return 0;
  }
  const int targetBin = maj * 10 + min;
  auto prep = [targetBin](auto fn, int nth, size_t sm, int minb) {
    cudaFuncAttributes a{};
    int blocks = 0;
    if (cudaFuncGetAttributes(&a, fn) == cudaSuccess &&
        a.numRegs > 4 && a.binaryVersion == targetBin &&
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm) == cudaSuccess &&
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, fn, nth, sm) == cudaSuccess &&
        blocks >= minb)
      return true;
    (void)cudaGetLastError();
    return false;
  };
  int mask = 0;
  if (optin >= (int)smemBytesOf<128, 128, 3>() &&
      prep(triProd8W12K<32, 64, 2, 1, 3, 2, false>,   64,  smemBytesOf<32, 64, 3>(),   2) &&
      prep(triProd8W12K<64, 64, 2, 2, 3, 3, false>,   128, smemBytesOf<64, 64, 3>(),   3) &&
      prep(triProd8W12K<128, 128, 2, 2, 3, 2, false>, 128, smemBytesOf<128, 128, 3>(), 2)) {
    mask |= READY_50K;
  }
  if (optin >= (int)smemBytesOf<128, 256, 3>() &&
      prep(triProd8W12K<128, 256, 2, 4, 3, 1, false>, 256, smemBytesOf<128, 256, 3>(), 1)) {
    mask |= READY_74K;
  }
  sSmsCache[dev].store(sms > 0 ? sms : 170, std::memory_order_relaxed);
  sL2Cache[dev].store(l2 > 0 ? (size_t)l2 : (size_t)(96u * 1024u * 1024u), std::memory_order_relaxed);
  sMaskCache[dev].store(mask ? mask : -1, std::memory_order_release);
  return mask;
}

static int currentDeviceSafe() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= MAX_DEVS) {
    (void)cudaGetLastError();
    return -1;
  }
  return dev;
}

bool ready12() {
  const int dev = currentDeviceSafe();
  if (dev < 0) return false;
  const int cached = sMaskCache[dev].load(std::memory_order_acquire);
  if (cached != 0) return cached > 0;
  return initMaskDev(dev, 0) != 0;
}

void warm12() {
  const int dev = currentDeviceSafe();
  if (dev < 0) return;
  if (sMaskCache[dev].load(std::memory_order_acquire) == 0) (void)initMaskDev(dev, 0);
}

Plan choose12(const Shape& s, int sms, size_t) {
  Plan p{};
  if (s.outE4) return p;  // Track B BF16 only (E4M3 output awaits scale-aware 0-ULP verification)
  if (s.B_live <= 0 || s.B_live > 65535 || s.D <= 0 || s.ldA <= 0 || s.ldC <= 0 || s.np <= 0) return p;
  if (s.ldA < s.np || s.ldC < s.np || s.D > s.ldA) return p;
  if ((s.D & 15) != 0 || (s.ldA & 15) != 0 || (s.ldC & 7) != 0 || (s.csA & 15u) != 0 || (s.csC & 7u) != 0) return p;
  if (s.csA < (size_t)s.ldA * (size_t)s.np || s.csC < (size_t)s.ldC * (size_t)s.np) return p;
  if (sms <= 0) return p;
  const int effL = (s.L > 0) ? s.L : s.np;
  if (s.B_live == 1) {
    if (effL <= 256)      { p.tile = TILE_TINY_32x64;  p.minBlocks = 2; return p; }
    if (effL <= 960)      { p.tile = TILE_MICRO_64x64; p.minBlocks = 3; return p; }
    p.tile = TILE_BAL_128x128;
    p.minBlocks = 2;
    return p;
  }
  if (s.B_live <= 7 && effL <= 448) {
    p.tile = (effL <= 256 && s.B_live <= 4) ? TILE_TINY_32x64 : TILE_MICRO_64x64;
    p.minBlocks = (p.tile == TILE_TINY_32x64) ? 2 : 3;
    return p;
  }
  // Cycle 020 F0/F0d/F0e-calibrated sm_120a law (vs Batch 40 mx8tri12 + cuBLASLt FAST_ACCUM=1):
  // - Wide ldA % 64 != 0 (e.g. np=1008): decline so mx8tri12 (cp.async) runs (+6% faster than TMA Macro256);
  //   note LF_TRI_ROW32 on sm_120 already promotes np >= 496 to % 32 == 0 (1008 -> 1024).
  // - Mid-size ldA % 32 != 0 (e.g. np=400) with wide B: Macro256 ST=3 beats Bal128 by -18.7% (0.1509 vs 0.1856 ms)!
  // - Everywhere else (608, 640, 1024, 1408, etc.): Bal128 ST=3 GROUP_M=1 wins by -5.2% to -15.3% vs mx8tri12
  //   (684-714 TF/s on random data, 774-839 TF/s peak on uniform data) and -20% to -50% vs cuBLASLt!
  if (s.ldA >= 960 && s.B_live >= 8 && (s.ldA & 63) != 0) {
    return p;
  }
  if (s.ldA >= 320 && s.ldA < 960 && s.B_live >= 64 && (s.ldA & 31) != 0) {
    p.tile = TILE_MACRO_128x256; p.minBlocks = 1;
    return p;
  }
  p.tile = TILE_BAL_128x128; p.minBlocks = 2;
  return p;
}

bool launch12(const Shape& s, float alpha, const void* a, const void* b, void* p, cudaStream_t stream) {
  const int dev = currentDeviceSafe();
  if (dev < 0) return false;
  int mask = sMaskCache[dev].load(std::memory_order_acquire);
  if (mask == 0) mask = initMaskDev(dev, stream);
  if (mask <= 0 || !a || !b || !p) return false;
  if ((((uintptr_t)a | (uintptr_t)b | (uintptr_t)p) & 15u) != 0) return false;
  const int sms = sSmsCache[dev].load(std::memory_order_relaxed);
  const size_t l2 = sL2Cache[dev].load(std::memory_order_relaxed);
  Plan pl = choose12(s, sms, l2);
  if (pl.tile == TILE_NONE) return false;
  if (pl.tile == TILE_MACRO_128x256 && !(mask & READY_74K)) {
    if (!(mask & READY_50K)) return false;
    pl.tile = TILE_BAL_128x128; pl.minBlocks = 2;
  } else if (pl.tile != TILE_MACRO_128x256 && !(mask & READY_50K)) {
    return false;
  }

  const int effL = (LF_TRIPROD8_WIDE >= 2 && s.L > 0 && s.L <= s.np) ? s.L : s.np;
  const int nCols = s.np;
  const uint32_t unit = 0x7F7F7F7Fu;

  uint32_t bm = 128, bn = 128;
  if (pl.tile == TILE_TINY_32x64)       { bm = 32;  bn = 64;  }
  else if (pl.tile == TILE_MICRO_64x64) { bm = 64;  bn = 64;  }
  else if (pl.tile == TILE_BAL_128x128) { bm = 128; bn = 128; }
  else if (pl.tile == TILE_MACRO_128x256) { bm = 128; bn = 256; }
  else return false;

  CUtensorMap tmA{}, tmB{};
  if (!encodeTma3D(&tmA, reinterpret_cast<const uint8_t*>(a), (uint64_t)s.D, (uint64_t)s.np, (uint64_t)s.ldA, (uint64_t)s.B_live, (uint64_t)s.csA, 64u, bm))
    return false;
  if (!encodeTma3D(&tmB, reinterpret_cast<const uint8_t*>(b), (uint64_t)s.D, (uint64_t)s.np, (uint64_t)s.ldA, (uint64_t)s.B_live, (uint64_t)s.csA, 64u, bn))
    return false;

  const dim3 grid((unsigned)((effL + (int)bm - 1) / (int)bm),
                  (unsigned)((nCols + (int)bn - 1) / (int)bn),
                  (unsigned)s.B_live);
  switch (pl.tile) {
    case TILE_TINY_32x64:
      triProd8W12K<32, 64, 2, 1, 3, 2, false><<<grid, 64, smemBytesOf<32, 64, 3>(), stream>>>(
          tmA, tmB, p, effL, nCols, s.D, s.ldC, s.csC, alpha, unit);
      return true;
    case TILE_MICRO_64x64:
      triProd8W12K<64, 64, 2, 2, 3, 3, false><<<grid, 128, smemBytesOf<64, 64, 3>(), stream>>>(
          tmA, tmB, p, effL, nCols, s.D, s.ldC, s.csC, alpha, unit);
      return true;
    case TILE_BAL_128x128:
      triProd8W12K<128, 128, 2, 2, 3, 2, false><<<grid, 128, smemBytesOf<128, 128, 3>(), stream>>>(
          tmA, tmB, p, effL, nCols, s.D, s.ldC, s.csC, alpha, unit);
      return true;
    case TILE_MACRO_128x256:
      triProd8W12K<128, 256, 2, 4, 3, 1, false><<<grid, 256, smemBytesOf<128, 256, 3>(), stream>>>(
          tmA, tmB, p, effL, nCols, s.D, s.ldC, s.csC, alpha, unit);
      return true;
    default:
      return false;
  }
}

}  // namespace triprod8w
#endif
