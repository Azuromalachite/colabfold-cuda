// Standalone TU for BioEmu-2's Hopper (sm_90a) WGMMA s2qAtomSwiglu accelerator:
//   - s2q90PipeK: 2 Hopper warpgroups (256 threads), BM=64, BN=128, 2-stage BK=64 SW128B
//     cp.async + pipelined SS-mode wgmma.mma_async.m64n64k16.f32.f16.f16 (0 spills, ~72 regs).
//   - Bit-near-exact (0.0000 A whole-fold CA-RMSD) to stock be2::s2qAtomSwigluK and preserves
//     NaN/+-Inf propagation and S-invariance.
//
// Default-OFF (LF_BE2_S2Q_SM90=0); compiles as an empty stub when disabled and on non-sm_90a archs.
#include "s2q90.h"

#if LF_BE2_S2Q_SM90
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>

namespace be2_s2q90 {

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define LF_BE2_S2Q90_DEV 1
#else
#define LF_BE2_S2Q90_DEV 0
#endif

namespace {

#if LF_BE2_S2Q90_DEV
static __global__ void __launch_bounds__(32) s2q90ProbeK() {}
#else
static __global__ void s2q90ProbeK() {}
#endif

#if LF_BE2_S2Q90_DEV

#define BE2_S2Q90_DEVI static __device__ __forceinline__

BE2_S2Q90_DEVI uint32_t su(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}

BE2_S2Q90_DEVI float fastSigm(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;\n" : "=f"(t) : "f"(0.5f * x));
  return fmaf(0.5f, t, 0.5f);
}

BE2_S2Q90_DEVI float fastSiluF(float x) {
  return x * fastSigm(x);
}

BE2_S2Q90_DEVI void divModRow(size_t r, int d, size_t& q, size_t& rem) {
  if (r <= UINT32_MAX) {
    const unsigned ur = (unsigned)r;
    const unsigned ud = (unsigned)d;
    const unsigned uq = ur / ud;
    q = uq;
    rem = ur - uq * ud;
  } else {
    q = r / (size_t)d;
    rem = r - q * (size_t)d;
  }
}

BE2_S2Q90_DEVI void cpAsync16(void* dst, const void* src, bool live) {
  const uint32_t d = su(dst);
  const int sz = live ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(d), "l"(src), "r"(sz) : "memory");
}

BE2_S2Q90_DEVI void cpCommit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N_WAIT>
BE2_S2Q90_DEVI void cpWait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
}

BE2_S2Q90_DEVI void fenceProxyAsync() {
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}

BE2_S2Q90_DEVI void wgFence()  { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
BE2_S2Q90_DEVI void wgCommit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
BE2_S2Q90_DEVI void wgWait0()  { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }

BE2_S2Q90_DEVI void fenceAcc32(float (&d)[32]) {
  asm volatile(""
               : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),
                 "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
                 "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
                 "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                 "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
                 "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
                 "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
                 "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]));
}

// 128B-swizzled K-major SMEM descriptor for [ROWS, 64] f16 tiles (1024B-aligned base).
BE2_S2Q90_DEVI uint64_t descSw128(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) |
         ((uint64_t)1ull << 16) |
         ((uint64_t)(1024u >> 4) << 32) |
         ((uint64_t)1ull << 62);
}

// SS-mode Hopper WGMMA: D[64 x 64, f32] = A[64 x 16, f16 K-major SMEM] * B[64 x 16, f16 K-major SMEM]^T
template <int SD>
BE2_S2Q90_DEVI void wgmma64n64k16(float (&d)[32], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
        "%32, %33, 0, 1, 1, 0, 0;\n"
        : "=f"(d[0]),  "=f"(d[1]),  "=f"(d[2]),  "=f"(d[3]),
          "=f"(d[4]),  "=f"(d[5]),  "=f"(d[6]),  "=f"(d[7]),
          "=f"(d[8]),  "=f"(d[9]),  "=f"(d[10]), "=f"(d[11]),
          "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]),
          "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]),
          "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]),
          "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]),
          "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
        : "l"(da), "l"(db));
  } else {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
        "%32, %33, 1, 1, 1, 0, 0;\n"
        : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),
          "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
          "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
          "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "l"(da), "l"(db));
  }
}

// Exact match to stock be2::s2qAtomSwigluK SwiGLU epilogue for one 8-half [a0..a3, b0..b3] group.
BE2_S2Q90_DEVI uint2 epilogueGroup(
    float a0x, float a0y, float a1x, float a1y,
    float b0x, float b0y, float b1x, float b1y,
    const uint4& u, const uint4& v, const uint4& b, float2 sc) {
  constexpr float invS = 1.f / 64.f;
  auto mix2 = [&](float ax, float ay, unsigned ub, unsigned vb, unsigned bb) -> float2 {
    const float2 uf = __half22float2(*reinterpret_cast<const __half2*>(&ub));
    const float2 vf = __half22float2(*reinterpret_cast<const __half2*>(&vb));
    const float2 bf = __half22float2(*reinterpret_cast<const __half2*>(&bb));
    return make_float2(ax + sc.x * uf.x + sc.y * vf.x + bf.x,
                       ay + sc.x * uf.y + sc.y * vf.y + bf.y);
  };
  auto gate2 = [&](float2 g0, float2 v0) -> unsigned {
    const __half2 y = __floats2half2_rn(fastSiluF(g0.x) * (v0.x * invS),
                                        fastSiluF(g0.y) * (v0.y * invS));
    return *reinterpret_cast<const unsigned*>(&y);
  };
  const unsigned lo = gate2(mix2(a0x, a0y, u.x, v.x, b.x), mix2(b0x, b0y, u.z, v.z, b.z));
  const unsigned hi = gate2(mix2(a1x, a1y, u.y, v.y, b.y), mix2(b1x, b1y, u.w, v.w, b.w));
  return make_uint2(lo, hi);
}

#endif  // LF_BE2_S2Q90_DEV

// Pack atom-side cols [768..895] of FP32 fc1[I, 896] and fc2[I, 896] into permuted FP16
// w12Atom[2*I, 128] once per fold in staticContext().
__global__ void __launch_bounds__(256)
packW12Atom90FromF32K(const float* __restrict__ w1, const float* __restrict__ w2,
                      half* __restrict__ w12Atom, int I) {
#if LF_BE2_S2Q90_DEV
  const size_t total = (size_t)(2 * I) * 32u;
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int row = (int)(idx >> 5);
  const int c = (int)(idx & 31u) * 4;
  const int wr = s2q90WrPerm(row);
  const float* src = ((wr >> 2) & 1) ? w2 : w1;
  const int srcRow = ((wr >> 3) << 2) | (wr & 3);
  const float* sp = src + (size_t)srcRow * 896u + 768u + (size_t)c;
  float4 v;
  if ((((uintptr_t)sp) & 15u) == 0u) {
    v = __ldg(reinterpret_cast<const float4*>(sp));
  } else {
    v = make_float4(__ldg(sp), __ldg(sp + 1), __ldg(sp + 2), __ldg(sp + 3));
  }
  const __half2 h0 = __floats2half2_rn(v.x, v.y);
  const __half2 h1 = __floats2half2_rn(v.z, v.w);
  uint2 u;
  u.x = *reinterpret_cast<const unsigned*>(&h0);
  u.y = *reinterpret_cast<const unsigned*>(&h1);
  *reinterpret_cast<uint2*>(w12Atom + (size_t)row * 128u + (size_t)c) = u;
#else
  (void)w1; (void)w2; (void)w12Atom; (void)I;
  __trap();
#endif
}

// 2-warpgroup (256-thread) pipelined Hopper WGMMA kernel: BM=64 (shared A across both WGs),
// BN=128 (64 cols/WG), BK=64 (2-stage SW128B cp.async), continuous back-to-back stage-0/stage-1
// wgmma.mma_async.m64n64k16.f32.f16.f16 with zero inter-stage drain and zero register spills.
__global__ void __launch_bounds__(S2Q90_THREADS, S2Q90_MIN_BLKS)
s2q90PipeK(const half* __restrict__ xa, const half* __restrict__ w12Atom,
           const half* __restrict__ h12U, const half* __restrict__ h12Vb,
           const float2* __restrict__ atomScale, const int* __restrict__ atomTok,
           const int* __restrict__ atomPad, half* __restrict__ g,
           size_t rBase, int rCount, int sBase, int N, int T, int I) {
#if LF_BE2_S2Q90_DEV
  constexpr int BM = S2Q90_BM;
  constexpr int BN = S2Q90_BN;
  constexpr int BK = S2Q90_BK;
  constexpr int CH_K = 8;

  struct alignas(16) Row { float2 scale; int u, cr; };

  extern __shared__ __align__(1024) unsigned char smemRaw[];
  half* AsAll = reinterpret_cast<half*>(smemRaw);
  half* WsAll = AsAll + 2 * BM * BK;
  Row* meta = reinterpret_cast<Row*>(WsAll + 2 * BN * BK);

  const int tid = (int)threadIdx.x;
  const int wg = tid >> 7;
  const int wiw = (tid >> 5) & 3;
  const int lane = tid & 31;
  const int gq = lane >> 2;
  const int tig = lane & 3;
  const int r0 = (int)blockIdx.y * BM;
  const int n0 = (int)blockIdx.x * BN;

  auto issueStage = [&](int st, int k0) {
    half* As = AsAll + st * BM * BK;
    half* Ws = WsAll + st * BN * BK;
#pragma unroll
    for (int p = tid; p < BM * CH_K; p += S2Q90_THREADS) {
      const int row = p >> 3;
      const int c8 = p & 7;
      const bool live = (r0 + row < rCount);
      cpAsync16(As + s2q90Swz128Half(row, c8),
                xa + (size_t)(live ? (r0 + row) : 0) * 128u + (size_t)(k0 + (c8 << 3)),
                live);
    }
#pragma unroll
    for (int p = tid; p < BN * CH_K; p += S2Q90_THREADS) {
      const int row = p >> 3;
      const int c8 = p & 7;
      cpAsync16(Ws + s2q90Swz128Half(row, c8),
                w12Atom + (size_t)(n0 + row) * 128u + (size_t)(k0 + (c8 << 3)),
                true);
    }
    cpCommit();
  };

  // Stage 0 (k0 = 0), overlapped with row metadata gather.
  issueStage(0, 0);

  if (tid < BM && r0 + tid < rCount) {
    const size_t r = rBase + (size_t)(r0 + tid);
    size_t s = 0, al = 0;
    divModRow(r, N, s, al);
    const bool live = (__ldg(atomPad + al) != 0);
    const int cr = live ? __ldg(atomTok + al) : T;
    const int uIdx = live ? (int)((s - (size_t)sBase) * (size_t)T + (size_t)cr) : -1;
    meta[tid] = Row{__ldg(atomScale + r), uIdx, cr};
  }
  cpWait<0>();
  fenceProxyAsync();
  __syncthreads();

  // Stage 1 (k0 = 64) writes to disjoint SMEM while stage 0 WGMMA executes.
  issueStage(1, BK);

  float d[32];
  {
    const uint64_t da0 = descSw128(su(AsAll));
    const uint64_t db0 = descSw128(su(WsAll + (wg * 64) * BK));
    wgFence();
    wgmma64n64k16<0>(d, da0 + 0ull, db0 + 0ull);
    wgmma64n64k16<1>(d, da0 + 2ull, db0 + 2ull);
    wgmma64n64k16<1>(d, da0 + 4ull, db0 + 4ull);
    wgmma64n64k16<1>(d, da0 + 6ull, db0 + 6ull);
    wgCommit();
  }
  cpWait<0>();
  fenceProxyAsync();
  __syncthreads();
  {
    const uint64_t da1 = descSw128(su(AsAll + BM * BK));
    const uint64_t db1 = descSw128(su(WsAll + (BN + wg * 64) * BK));
    wgFence();
    wgmma64n64k16<1>(d, da1 + 0ull, db1 + 0ull);
    wgmma64n64k16<1>(d, da1 + 2ull, db1 + 2ull);
    wgmma64n64k16<1>(d, da1 + 4ull, db1 + 4ull);
    wgmma64n64k16<1>(d, da1 + 6ull, db1 + 6ull);
    wgCommit();
    wgWait0();
    fenceAcc32(d);
  }

  const size_t W2 = (size_t)2 * (size_t)I;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int i = wiw * 16 + gq + 8 * h;
    const int rl = r0 + i;
    if (rl >= rCount) continue;
    const Row m = meta[i];
#pragma unroll
    for (int blk = 0; blk < 2; ++blk) {
      const int col = n0 + wg * 64 + blk * 32 + tig * 8;
      const int b = blk * 16;
      const uint4 u = (m.u >= 0) ? __ldg(reinterpret_cast<const uint4*>(h12U + (size_t)m.u * W2 + col))
                                 : make_uint4(0, 0, 0, 0);
      const uint4 v = __ldg(reinterpret_cast<const uint4*>(h12Vb + (size_t)m.cr * W2 + col));
      const uint4 bv = __ldg(reinterpret_cast<const uint4*>(h12Vb + (((size_t)T + 1) + (size_t)m.cr) * W2 + col));
      *reinterpret_cast<uint2*>(g + (size_t)rl * (size_t)I + col / 2) =
          epilogueGroup(d[b + 0 + 2 * h],  d[b + 1 + 2 * h],
                        d[b + 4 + 2 * h],  d[b + 5 + 2 * h],
                        d[b + 8 + 2 * h],  d[b + 9 + 2 * h],
                        d[b + 12 + 2 * h], d[b + 13 + 2 * h],
                        u, v, bv, m.scale);
    }
  }
#else
  (void)xa; (void)w12Atom; (void)h12U; (void)h12Vb; (void)atomScale;
  (void)atomTok; (void)atomPad; (void)g; (void)rBase; (void)rCount;
  (void)sBase; (void)N; (void)T; (void)I;
  __trap();
#endif
}

// ============================================================================
// Host readiness probe and CUDA graph capture
// ============================================================================
constexpr int MAX_DEVS = 32;
std::mutex gInitMu;
std::atomic<uint8_t> gDevState[MAX_DEVS];  // 0=uninit, 1=unavailable, 2=ready

bool streamIsCapturing(cudaStream_t stream) {
  cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &st) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return st != cudaStreamCaptureStatusNone;
}

bool probeKernelPtx(const void* fn, bool marker = false) {
  cudaFuncAttributes attr{};
  const cudaError_t err = cudaFuncGetAttributes(&attr, fn);
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  // The bound is present only in this unit’s sm_90a image. A generic
  // sm_90 image reports the same version but its kernel bodies trap.
  return attr.binaryVersion == 90 && (!marker || attr.maxThreadsPerBlock == 32);
}

bool configureKernelSmem(const void* fn, size_t smemBytes) {
  if (!probeKernelPtx(fn)) return false;
  if (smemBytes > 48u * 1024u) {
    const cudaError_t err = cudaFuncSetAttribute(
        fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smemBytes);
    if (err != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
  }
  return true;
}

bool initDeviceReady(bool capturing) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= MAX_DEVS) {
    (void)cudaGetLastError();
    return false;
  }
  const uint8_t cached = gDevState[dev].load(std::memory_order_acquire);
  if (cached != 0u) return cached == 2u;
  if (capturing) return false;

  std::lock_guard<std::mutex> lock(gInitMu);
  const uint8_t again = gDevState[dev].load(std::memory_order_relaxed);
  if (again != 0u) return again == 2u;

  int major = 0, minor = 0, maxSmem = 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&maxSmem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    gDevState[dev].store(1u, std::memory_order_release);
    return false;
  }

  // Strictly Hopper (sm_90 / sm_90a): WGMMA instructions are Hopper-specific.
  bool ok = (major == 9 && minor == 0) &&
            ((size_t)maxSmem >= S2Q90_SMEM_BYTES) &&
            probeKernelPtx(reinterpret_cast<const void*>(s2q90ProbeK), true) &&
            probeKernelPtx(reinterpret_cast<const void*>(packW12Atom90FromF32K)) &&
            configureKernelSmem(reinterpret_cast<const void*>(s2q90PipeK), S2Q90_SMEM_BYTES);

  gDevState[dev].store(ok ? 2u : 1u, std::memory_order_release);
  return ok;
}

}  // namespace

bool ready(bool capturing) {
  return initDeviceReady(capturing);
}

size_t packedBytes(int I) {
  return s2q90PackedBytes(I);
}

void packFromF32(const float* w1, const float* w2, half* out, int I, cudaStream_t stream) {
  const size_t total = (size_t)(2 * I) * 32u;
  const unsigned grid = (unsigned)((total + 255u) / 256u);
  packW12Atom90FromF32K<<<grid, 256, 0, stream>>>(w1, w2, out, I);
}

bool launch(const half* xa, const half* w12Atom, const half* h12U, const half* h12Vb,
            const float2* atomScale, const int* atomTok, const int* atomPad, half* g,
            size_t rBase, int rCount, int sBase, int N, int T, int I,
            bool capturing, cudaStream_t stream) {
  if (!xa || !w12Atom || !h12U || !h12Vb || !atomScale || !atomTok || !atomPad || !g) return false;
  if (rCount <= 0 || !s2q90CanLaunch((size_t)rCount, N, T, I)) return false;
  if ((((uintptr_t)xa | (uintptr_t)w12Atom | (uintptr_t)h12U | (uintptr_t)h12Vb) & 15u) != 0u) return false;
  if ((((uintptr_t)g) & 7u) != 0u) return false;

  const bool isCap = capturing || streamIsCapturing(stream);
  if (!initDeviceReady(isCap)) return false;

  const unsigned gx = (unsigned)s2q90GridX(I);
  const unsigned gy = (unsigned)s2q90GridY((size_t)rCount);
  s2q90PipeK<<<dim3(gx, gy), S2Q90_THREADS, S2Q90_SMEM_BYTES, stream>>>(
      xa, w12Atom, h12U, h12Vb, atomScale, atomTok, atomPad, g, rBase, rCount, sBase, N, T, I);
  return true;
}

}  // namespace be2_s2q90
#endif
