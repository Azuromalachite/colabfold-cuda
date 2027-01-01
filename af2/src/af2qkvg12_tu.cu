// af2qkvg12_tu.cu - Standalone Blackwell (sm_120a/sm_121a) translation unit for cf-af2 MSA QKV+G projections.
//   - FP8  (af2Qkvg8_12K):  persistent weight-resident 128x128 (W [128,256] resident in SMEM + 2x X [128,64],
//     48 KiB, 2 CTAs/SM, 128 regs, 0 spills), unity-scale kind::mxf8f6f4 (0x7F7Fu), zero-SMEM 4-lane shuffle epilogue.
//   - FP16 (af2Qkvg16_12K): 3-stage streaming 128x128x32 (48 KiB, 2 CTAs/SM, 128 regs, 0 spills), m16n8k16 FP16->FP32,
//     bank-conflict-free SMEM epilogue with 256-byte coalesced stores.
// Non-sm_120a/sm_121a builds (including plain sm_120) compile empty stubs and fall back cleanly via portable probe.
#include "af2qkvg12.h"
#if !(defined(LF_BUILD_NO_SM120) && LF_BUILD_NO_SM120) && LF_AF2_QKVG12
#include <atomic>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace af2qkvg12 {
namespace {

constexpr int K_DIM = 256;
constexpr int N_DIM = 1024;
constexpr int BM = 128;
constexpr int BN = 128;
constexpr int NTH = 256;
constexpr int SMEM_BYTES = 49152;  // 48 KiB -> 2 CTAs/SM for both FP8 and FP16
static_assert(BN * K_DIM + 2 * BM * 64 == SMEM_BYTES, "FP8 48 KiB budget");
static_assert(3 * (BM + BN) * 64 == SMEM_BYTES, "FP16 48 KiB budget");
static_assert(BM * BN * 2 <= SMEM_BYTES, "FP16 epilogue fits in SMEM");

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
#define LF_AF2_QKVG12_DEV 1
#else
#define LF_AF2_QKVG12_DEV 0
#endif

// Portable-binary probe: __launch_bounds__(32) + >= 2048 B static SMEM iff compiled for sm_120a/sm_121a.
__global__ void __launch_bounds__(32) af2Qkvg12ProbeK(int* out) {
#if LF_AF2_QKVG12_DEV
  __shared__ int s[512];
  const int t = (int)threadIdx.x;
  s[t] = t;
  s[t + 32] = t + 32;
  __syncthreads();
  if (out) *out = s[t] + s[t + 32];
#else
  (void)out;
#endif
}

// One-time bit-preserving transpose: [256 K][1024 N] -> [1024 N][256 K] FP16.
__global__ void __launch_bounds__(256)
transposeQkvgW16K(const half* __restrict__ src, half* __restrict__ dst) {
  __shared__ half tile[32][33];
  const int k0 = (int)blockIdx.y * 32;
  const int n0 = (int)blockIdx.x * 32;
#pragma unroll
  for (int dy = 0; dy < 32; dy += 8) {
    const int k = k0 + (int)threadIdx.y + dy;
    const int n = n0 + (int)threadIdx.x;
    tile[threadIdx.y + dy][threadIdx.x] = src[(size_t)k * N_DIM + n];
  }
  __syncthreads();
#pragma unroll
  for (int dy = 0; dy < 32; dy += 8) {
    const int n = n0 + (int)threadIdx.y + dy;
    const int k = k0 + (int)threadIdx.x;
    dst[(size_t)n * K_DIM + k] = tile[threadIdx.x][threadIdx.y + dy];
  }
}

#if LF_AF2_QKVG12_DEV
__device__ __forceinline__ uint32_t su(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void cpAsync16Cg(uint32_t dst, const void* src, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cpAsync16Ca(uint32_t dst, const void* src, bool ok) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cpCommit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void cpWait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void ldsm4(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void mx8Unit(float* c, const uint32_t* a, uint32_t b0, uint32_t b1, uint32_t unit) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %10, {0,0};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(unit));
}
__device__ __forceinline__ void mmaF16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t sw64(int r, int c16) {
  return (uint32_t)(r * 64 + ((c16 ^ ((r >> 1) & 3)) << 4));
}
__device__ __forceinline__ int epIdx(int r, int col) {
  return r * BN + (((col >> 3) ^ (r & 7)) << 3) + (col & 7);
}
__device__ __forceinline__ uint32_t packF16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %2, %1;\n" : "=r"(r) : "f"(lo), "f"(hi));
  return r;
}
__device__ __forceinline__ float2 loadBias2(const half* bias, int col) {
  float2 bf = make_float2(0.f, 0.f);
  if (bias) {
    // Non-speculative predicated load: avoid __ldg inside ternary, which ptxas can hoist past bias!=null.
    uint32_t raw = 0u;
    asm volatile("{\n .reg .pred p;\n setp.ne.u64 p, %1, 0;\n @p ld.global.nc.b32 %0, [%2];\n}\n"
                 : "=r"(raw) : "l"(bias), "l"(bias + col));
    half2 h2;
    std::memcpy(&h2, &raw, 4);
    bf = __half22float2(h2);
  }
  return bf;
}
#endif

// ---- FP8: Persistent weight-resident 128x128 (48 KiB, 2 CTAs/SM, 128 regs, 0 spills) ----
__global__ void __launch_bounds__(NTH, 2)
af2Qkvg8_12K(const uint8_t* __restrict__ X, const uint8_t* __restrict__ W,
             const half* __restrict__ bias, half* __restrict__ Y,
             size_t rows, size_t numMTiles, int ctasPerGrp, float alpha) {
#if LF_AF2_QKVG12_DEV
  constexpr int BK = 64;
  constexpr int NUM_GRPS = N_DIM / BN;  // 8
  constexpr int WM = 4, WN = 2, RM = BM / WM, RN = BN / WN, MT = RM / 16, NT = RN / 8;
  constexpr uint32_t W_BYTES = (uint32_t)(BN * K_DIM);  // 32,768 B
  constexpr uint32_t X_SLAB = (uint32_t)(BM * BK);      // 8,192 B

  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t sb = su(smem);
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, q = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;

  const int grp = (int)blockIdx.x % NUM_GRPS;
  const int ctaInGrp = (int)blockIdx.x / NUM_GRPS;
  const int n0 = grp * BN;

  // Load W_slice [128, 256] once into SMEM as 4 swizzled BK=64 slabs.
#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int u = it * NTH + tid;
    const int kb = u >> 9;
    const int rem = u & 511;
    const int r = rem >> 2;
    const int c16 = rem & 3;
    cpAsync16Cg(sb + (uint32_t)kb * 8192u + sw64(r, c16),
                W + (size_t)(n0 + r) * K_DIM + kb * BK + (c16 << 4), true);
  }
  cpCommit();

  const int xR0 = tid >> 2;
  const int xC16 = tid & 3;
  const uint32_t xOff0 = sw64(xR0, xC16);
  auto issueX = [&](size_t m0, int kb, int st) {
    const uint32_t base = sb + W_BYTES + (uint32_t)st * X_SLAB + xOff0;
    const size_t colOff = (size_t)(kb * BK + (xC16 << 4));
    const size_t mr0 = m0 + (size_t)xR0;
    const bool ok0 = (mr0 < rows);
    cpAsync16Cg(base, ok0 ? (X + mr0 * (size_t)K_DIM + colOff) : X, ok0);
    const size_t mr1 = mr0 + 64;
    const bool ok1 = (mr1 < rows);
    cpAsync16Cg(base + 4096u, ok1 ? (X + mr1 * (size_t)K_DIM + colOff) : X, ok1);
    cpCommit();
  };

  cpWait<0>();
  __syncthreads();

  const size_t stride = (size_t)ctasPerGrp;
  const size_t t0 = (size_t)ctaInGrp;
  if (t0 >= numMTiles) return;

  issueX(t0 * (size_t)BM, 0, 0);

  const int aRow = wm * RM + (lane & 15);
  const int aC16 = lane >> 4;
  const int bRow = wn * RN + (lane & 7) + ((lane >> 4) << 3);
  const int bC16 = (lane >> 3) & 1;
  const uint32_t unit = 0x7F7Fu;

  for (size_t t = t0; t < numMTiles; t += stride) {
    const size_t m0 = t * (size_t)BM;
    float acc[MT][NT][4] = {};

#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      cpWait<0>();
      __syncthreads();
      if (kb < 3) issueX(m0, kb + 1, (kb + 1) & 1);
      else if (t + stride < numMTiles) issueX((t + stride) * (size_t)BM, 0, 0);
      const uint32_t xSt = sb + W_BYTES + (uint32_t)(kb & 1) * X_SLAB;
      const uint32_t wSt = sb + (uint32_t)kb * 8192u;
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t af[MT][4];
#pragma unroll
        for (int mi = 0; mi < MT; ++mi)
          ldsm4(af[mi], xSt + sw64(aRow + mi * 16, ks * 2 + aC16));
        uint32_t bf[2][4];
        ldsm4(bf[0], wSt + sw64(bRow, ks * 2 + bC16));
#pragma unroll
        for (int nj = 0; nj < NT; nj += 2) {
          const int cur = (nj >> 1) & 1;
          if (nj + 2 < NT)
            ldsm4(bf[cur ^ 1], wSt + sw64(bRow + (nj + 2) * 8, ks * 2 + bC16));
#pragma unroll
          for (int mi = 0; mi < MT; ++mi) {
            mx8Unit(acc[mi][nj],     af[mi], bf[cur][0], bf[cur][1], unit);
            mx8Unit(acc[mi][nj + 1], af[mi], bf[cur][2], bf[cur][3], unit);
          }
        }
      }
    }

    // Zero-SMEM epilogue: back-to-back b=0,b=1 per row -> full 128B cache-line writes.
#pragma unroll
    for (int mi = 0; mi < MT; ++mi) {
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const size_t row = m0 + (size_t)(wm * RM + mi * 16 + g + side * 8);
#pragma unroll
        for (int b = 0; b < 2; ++b) {
          uint32_t r[4];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int nj = b * 4 + j;
            const float2 bf = loadBias2(bias, n0 + wn * RN + nj * 8 + q * 2);
            r[j] = packF16x2(__fmaf_rn(alpha, acc[mi][nj][2 * side],     bf.x),
                             __fmaf_rn(alpha, acc[mi][nj][2 * side + 1], bf.y));
          }
          uint32_t a = __shfl_xor_sync(0xffffffffu, (q & 1) ? r[0] : r[1], 1);
          uint32_t b1 = __shfl_xor_sync(0xffffffffu, (q & 1) ? r[2] : r[3], 1);
          if (q & 1) { r[0] = a; r[2] = b1; } else { r[1] = a; r[3] = b1; }
          a = __shfl_xor_sync(0xffffffffu, (q & 2) ? r[0] : r[2], 2);
          b1 = __shfl_xor_sync(0xffffffffu, (q & 2) ? r[1] : r[3], 2);
          if (q & 2) { r[0] = a; r[1] = b1; } else { r[2] = a; r[3] = b1; }
          if (row < rows) {
            *reinterpret_cast<uint4*>(Y + row * (size_t)N_DIM + n0 + wn * RN + b * 32 + q * 8) =
                make_uint4(r[0], r[1], r[2], r[3]);
          }
        }
      }
    }
  }
#else
  (void)X; (void)W; (void)bias; (void)Y; (void)rows; (void)numMTiles; (void)ctasPerGrp; (void)alpha;
#endif
}

// ---- FP16: 3-stage streaming 128x128x32 (48 KiB, 2 CTAs/SM, 128 regs, 0 spills) ----
__global__ void __launch_bounds__(NTH, 2)
af2Qkvg16_12K(const half* __restrict__ Xh, const half* __restrict__ Wh,
              const half* __restrict__ bias, half* __restrict__ Y, size_t rows) {
#if LF_AF2_QKVG12_DEV
  constexpr int K_SLABS = 8;
  constexpr int STAGES = 3;
  constexpr int WM = 4, WN = 2, RM = BM / WM, RN = BN / WN, MT = RM / 16, NT = RN / 8;
  constexpr int GROUP_M = 8;
  constexpr int NUM_N = N_DIM / BN;  // 8
  constexpr uint32_t A_BYTES = (uint32_t)(BM * 64);  // 8,192 B
  constexpr uint32_t B_BYTES = (uint32_t)(BN * 64);  // 8,192 B
  constexpr uint32_t STAGE = A_BYTES + B_BYTES;      // 16,384 B
  constexpr size_t ROW_BYTES = (size_t)(K_DIM * 2);

  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t sb = su(smem);
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, q = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;

  const int numM = (int)((rows + (size_t)BM - 1) / (size_t)BM);
  const int lin = (int)blockIdx.x;
  const int grpTiles = GROUP_M * NUM_N;
  const int grpId = lin / grpTiles;
  const int firstM = grpId * GROUP_M;
  const int grpM = (numM - firstM < GROUP_M) ? (numM - firstM) : GROUP_M;
  const int inGrp = lin - grpId * grpTiles;
  const size_t m0 = (size_t)(firstM + (inGrp % grpM)) * (size_t)BM;
  const int n0 = (inGrp / grpM) * BN;

  const uint8_t* X = reinterpret_cast<const uint8_t*>(Xh);
  const uint8_t* W = reinterpret_cast<const uint8_t*>(Wh);
  const int r0 = tid >> 2;
  const int c16 = tid & 3;
  const uint32_t off0 = sw64(r0, c16);
  const size_t mr0 = m0 + (size_t)r0;
  const size_t mr1 = mr0 + 64;
  const bool ok0 = (mr0 < rows);
  const bool ok1 = (mr1 < rows);
  const uint8_t* aP0 = ok0 ? (X + mr0 * ROW_BYTES + (c16 << 4)) : X;
  const uint8_t* aP1 = ok1 ? (X + mr1 * ROW_BYTES + (c16 << 4)) : X;
  const uint8_t* bP0 = W + (size_t)(n0 + r0) * ROW_BYTES + (c16 << 4);
  const uint8_t* bP1 = W + (size_t)(n0 + r0 + 64) * ROW_BYTES + (c16 << 4);

  auto issue = [&](int kb, int st) {
    const uint32_t s = sb + (uint32_t)st * STAGE + off0;
    const size_t ko = (size_t)(kb * 64);
    cpAsync16Cg(s,                   aP0 + ko, ok0);
    cpAsync16Cg(s + 4096u,           aP1 + ko, ok1);
    cpAsync16Ca(s + A_BYTES,         bP0 + ko, true);
    cpAsync16Ca(s + A_BYTES + 4096u, bP1 + ko, true);
    cpCommit();
  };

  issue(0, 0);
  issue(1, 1);

  float acc[MT][NT][4] = {};
  const int aRow = wm * RM + (lane & 15);
  const int aC16 = lane >> 4;
  const int bRow = wn * RN + (lane & 7) + ((lane >> 4) << 3);
  const int bC16 = (lane >> 3) & 1;

#pragma unroll
  for (int kb = 0; kb < K_SLABS; ++kb) {
    cpWait<1>();
    __syncthreads();
    if (kb + 2 < K_SLABS) issue(kb + 2, (kb + 2) % STAGES);
    else cpCommit();
    const uint32_t aSt = sb + (uint32_t)(kb % STAGES) * STAGE;
    const uint32_t bSt = aSt + A_BYTES;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t af[MT][4];
#pragma unroll
      for (int mi = 0; mi < MT; ++mi)
        ldsm4(af[mi], aSt + sw64(aRow + mi * 16, ks * 2 + aC16));
      uint32_t bf[2][4];
      ldsm4(bf[0], bSt + sw64(bRow, ks * 2 + bC16));
#pragma unroll
      for (int nj = 0; nj < NT; nj += 2) {
        const int cur = (nj >> 1) & 1;
        if (nj + 2 < NT)
          ldsm4(bf[cur ^ 1], bSt + sw64(bRow + (nj + 2) * 8, ks * 2 + bC16));
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
          mmaF16(acc[mi][nj],     af[mi], bf[cur][0], bf[cur][1]);
          mmaF16(acc[mi][nj + 1], af[mi], bf[cur][2], bf[cur][3]);
        }
      }
    }
  }

  __syncthreads();
  half* ep = reinterpret_cast<half*>(smem);
#pragma unroll
  for (int mi = 0; mi < MT; ++mi) {
    const int rr0 = wm * RM + mi * 16 + g;
    const int rr1 = rr0 + 8;
#pragma unroll
    for (int nj = 0; nj < NT; ++nj) {
      const int c0 = wn * RN + nj * 8 + q * 2;
      const float2 bf = loadBias2(bias, n0 + c0);
      *reinterpret_cast<uint32_t*>(ep + epIdx(rr0, c0)) =
          packF16x2(__fadd_rn(acc[mi][nj][0], bf.x), __fadd_rn(acc[mi][nj][1], bf.y));
      *reinterpret_cast<uint32_t*>(ep + epIdx(rr1, c0)) =
          packF16x2(__fadd_rn(acc[mi][nj][2], bf.x), __fadd_rn(acc[mi][nj][3], bf.y));
    }
  }
  __syncthreads();
#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int v = it * NTH + tid;
    const int r = v >> 4;
    const int c8 = v & 15;
    const size_t gr = m0 + (size_t)r;
    if (gr < rows) {
      const uint4 val = *reinterpret_cast<const uint4*>(ep + epIdx(r, c8 << 3));
      *reinterpret_cast<uint4*>(Y + gr * (size_t)N_DIM + n0 + (c8 << 3)) = val;
    }
  }
#else
  (void)Xh; (void)Wh; (void)bias; (void)Y; (void)rows;
#endif
}

struct DevState {
  int sms = 0;
  int mask = 0;
};

constexpr int READY_8 = 1 << 0;
constexpr int READY_16 = 1 << 1;

static DevState sDev[64]{};
static std::atomic<int> sInit[64]{};  // 0 = uninit, 1 = ready, -1 = ineligible
static std::mutex sMu;

bool envDisabled() {
#if LF_AF2_QKVG12_TEST_ENV
  static const bool off = [] {
    const char* v = std::getenv("LF_AF2_QKVG12");
    return v && *v && std::atoi(v) == 0;
  }();
  return off;
#else
  return false;
#endif
}

bool probeOk(cudaError_t status) {
  if (status == cudaSuccess) return true;
  if ((status == cudaErrorInvalidDeviceFunction || status == cudaErrorNoKernelImageForDevice ||
       status == cudaErrorInvalidValue || status == cudaErrorNotSupported) &&
      cudaPeekAtLastError() == status)
    (void)cudaGetLastError();
  return false;
}

const DevState* getState(cudaStream_t stream) {
  if (envDisabled()) return nullptr;
  if (cudaPeekAtLastError() != cudaSuccess) return nullptr;
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return nullptr; }
  if (dev < 0 || dev >= 64) return nullptr;
  int st = sInit[dev].load(std::memory_order_acquire);
  if (st == 0) {
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cs) != cudaSuccess) { (void)cudaGetLastError(); return nullptr; }
    if (cs != cudaStreamCaptureStatusNone) return nullptr;
    std::lock_guard<std::mutex> lk(sMu);
    st = sInit[dev].load(std::memory_order_acquire);
    if (st == 0) {
      int major = 0, minor = 0, sms = 0, optin = 0;
      if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
          cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
          cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
          cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
      }
      int m = 0;
      const int cc = major * 10 + minor;
      if ((cc == 120 || cc == 121) && sms > 0 && sms >= LF_AF2_QKVG12_MIN_SMS && optin >= SMEM_BYTES) {
        cudaFuncAttributes pa{};
        if (probeOk(cudaFuncGetAttributes(&pa, af2Qkvg12ProbeK)) &&
            pa.maxThreadsPerBlock == 32 && pa.ptxVersion == cc && pa.binaryVersion == cc &&
            pa.sharedSizeBytes >= 2048 && pa.numRegs > 4) {
          if (probeOk(cudaFuncSetAttribute(af2Qkvg8_12K,
                                           cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES)))
            m |= READY_8;
          if (probeOk(cudaFuncSetAttribute(af2Qkvg16_12K,
                                           cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES)))
            m |= READY_16;
        }
      }
      if (cudaPeekAtLastError() != cudaSuccess) return nullptr;
      sDev[dev] = DevState{sms, m};
      st = m ? 1 : -1;
      sInit[dev].store(st, std::memory_order_release);
    }
  }
  return st > 0 ? &sDev[dev] : nullptr;
}

bool overlaps(const void* a, size_t aBytes, const void* b, size_t bBytes) {
  if (!a || !b || aBytes == 0 || bBytes == 0) return false;
  const uintptr_t a0 = reinterpret_cast<uintptr_t>(a);
  const uintptr_t b0 = reinterpret_cast<uintptr_t>(b);
  if (aBytes > UINTPTR_MAX - a0 || bBytes > UINTPTR_MAX - b0) return true;
  return a0 < b0 + bBytes && b0 < a0 + aBytes;
}

}  // namespace

bool available(size_t rows, int in, int out, bool fp8, cudaStream_t stream) {
  if (in != K_DIM || out != N_DIM) return false;
  const size_t minRows = fp8 ? 64u : (size_t)LF_AF2_QKVG12_F16_MIN_ROWS;
  if (rows < minRows || rows > SIZE_MAX / ((size_t)N_DIM * sizeof(half))) return false;
  const size_t numMTiles = (rows + (size_t)BM - 1) / (size_t)BM;
  constexpr size_t numN = (size_t)(N_DIM / BN);
  if (numMTiles == 0 || numMTiles > (size_t)(INT_MAX / numN)) return false;
  const DevState* st = getState(stream);
  if (!st || st->sms <= 0) return false;
  return (st->mask & (fp8 ? READY_8 : READY_16)) != 0;
}

void prepareWeight(const half* w, half* wk, cudaStream_t stream) {
  dim3 grid(N_DIM / 32, K_DIM / 32);
  dim3 block(32, 8);
  transposeQkvgW16K<<<grid, block, 0, stream>>>(w, wk);
}

bool run(const void* x, const void* wk, const half* bias, half* y,
         size_t rows, int in, int out, bool fp8, float alpha, cudaStream_t stream) {
  if (in != K_DIM || out != N_DIM || !x || !wk || !y) return false;
  const size_t minRows = fp8 ? 64u : (size_t)LF_AF2_QKVG12_F16_MIN_ROWS;
  if (rows < minRows || rows > SIZE_MAX / ((size_t)N_DIM * sizeof(half))) return false;
  if ((((uintptr_t)x | (uintptr_t)wk | (uintptr_t)y) & 15u) != 0) return false;
  if (bias && (((uintptr_t)bias & 3u) != 0)) return false;
  const size_t elemBytes = fp8 ? 1u : 2u;
  const size_t xBytes = rows * (size_t)K_DIM * elemBytes;
  const size_t wBytes = (size_t)N_DIM * (size_t)K_DIM * elemBytes;
  const size_t yBytes = rows * (size_t)N_DIM * sizeof(half);
  const size_t bBytes = (size_t)N_DIM * sizeof(half);
  if (overlaps(y, yBytes, x, xBytes) || overlaps(y, yBytes, wk, wBytes) ||
      (bias && overlaps(y, yBytes, bias, bBytes)))
    return false;
  const size_t numMTiles = (rows + (size_t)BM - 1) / (size_t)BM;
  constexpr size_t numN = (size_t)(N_DIM / BN);
  if (numMTiles == 0 || numMTiles > (size_t)(INT_MAX / numN)) return false;
  const DevState* st = getState(stream);
  if (!st || st->sms <= 0) return false;
  if (fp8) {
    if ((st->mask & READY_8) == 0) return false;
    int ctasPerGrp = (2 * st->sms) / (int)numN;
    if (ctasPerGrp < 1) ctasPerGrp = 1;
    if ((size_t)ctasPerGrp > numMTiles) ctasPerGrp = (int)numMTiles;
    const unsigned grid = (unsigned)((int)numN * ctasPerGrp);
    af2Qkvg8_12K<<<grid, NTH, SMEM_BYTES, stream>>>(
        static_cast<const uint8_t*>(x), static_cast<const uint8_t*>(wk),
        bias, y, rows, numMTiles, ctasPerGrp, alpha);
    return true;
  }
  if ((st->mask & READY_16) == 0) return false;
  if (alpha != 1.f) return false;
  const unsigned grid = (unsigned)(numMTiles * numN);
  af2Qkvg16_12K<<<grid, NTH, SMEM_BYTES, stream>>>(
      static_cast<const half*>(x), static_cast<const half*>(wk),
      bias, y, rows);
  return true;
}

}  // namespace af2qkvg12
#endif
