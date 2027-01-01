// chai_triout12_tu.cu - Blackwell (sm_120a/sm_121a) 0-ULP dual C=256 triangleOut VST kernel for Chai-1.
// Reads pb1, pb2, shared t2, shared Woutt, and immutable block input src ONCE, performs exact
// intermediate BF16 rounding (src -> mid -> dst), and writes dst ONCE (eliminates 1x D2D copy,
// 1x dst RMW, 1x TriIn t2 write/read, and halves Woutt traffic).
// Zero __restrict__, zero libcuda linkage, 39,424 B SMEM (2 CTAs/SM), 0 B stack/spills.
#include "chai_triout12.h"
#if LF_CHAI_DUAL_TRI_SM12
#include <cstddef>
#include <cstdint>

namespace chai_dt12 {

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)
#define CHAI_DT12_DEV 1
#else
#define CHAI_DT12_DEV 0
#endif

using B16  = __nv_bfloat16;
using B162 = __nv_bfloat162;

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
};

static __global__ void __launch_bounds__(256)
verifySharedDeviceWeightsK(
    const uint32_t* lnInScale1, const uint32_t* lnInScale2,
    const uint32_t* lnInOffset1, const uint32_t* lnInOffset2,
    const uint32_t* cnScale1, const uint32_t* cnScale2,
    const uint32_t* cnOffset1, const uint32_t* cnOffset2,
    const uint32_t* Wgl1, const uint32_t* Wgl2,
    const uint32_t* Wout1, const uint32_t* Wout2,
    uint32_t* diffOut) {
  const int tid = (int)threadIdx.x;
  uint32_t d = 0u;
  if (tid < 256) {
    d |= (lnInScale1[tid]  ^ lnInScale2[tid]);
    d |= (lnInOffset1[tid] ^ lnInOffset2[tid]);
    d |= (cnScale1[tid]    ^ cnScale2[tid]);
    d |= (cnOffset1[tid]   ^ cnOffset2[tid]);
  }
  // 256*256 half = 32768 uint32 words
  for (int i = tid; i < 32768; i += 256) {
    d |= (Wgl1[i]  ^ Wgl2[i]);
    d |= (Wout1[i] ^ Wout2[i]);
  }
  if (__any_sync(~0u, d != 0u) && (tid & 31) == 0) atomicOr(diffOut, 1u);
}

#if CHAI_DT12_DEV
__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16(void* dst, const void* src, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(su(dst)), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cpCommit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpWait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void ldsm4t(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(su(p)) : "memory");
}
__device__ __forceinline__ void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t packH2(float a, float b) {
  const half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ float sigmH(float g) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * g));
  return fmaf(0.5f, t, 0.5f);
}
__device__ __forceinline__ void transpose4(uint32_t (&w)[4], int lane) {
  const bool o1 = (lane & 1) != 0, o2 = (lane & 2) != 0;
  uint32_t r0 = __shfl_xor_sync(~0u, o1 ? w[0] : w[1], 1);
  uint32_t r1 = __shfl_xor_sync(~0u, o1 ? w[2] : w[3], 1);
  if (o1) { w[0] = r0; w[2] = r1; } else { w[1] = r0; w[3] = r1; }
  uint32_t s0 = __shfl_xor_sync(~0u, o2 ? w[0] : w[2], 2);
  uint32_t s1 = __shfl_xor_sync(~0u, o2 ? w[1] : w[3], 2);
  if (o2) { w[0] = s0; w[1] = s1; } else { w[2] = s0; w[3] = s1; }
}
__device__ __forceinline__ int stageSw32(int k, int c) {
  return k * 32 + (c ^ (((k >> 1) & 3) << 3));
}
#endif

static constexpr size_t DUAL256_SMEM = (size_t)256 * 72 * 2 + 2 * 64 * 4 + 2 * 256 * 4;  // 39,424 B

static __global__ void __launch_bounds__(128, 2)
chaiTriOutDual256K(const B16* pb1, const B16* pb2,
                   const float* cnScale, const float* cnOffset,
                   const half* Woutt, const half* t2,
                   const B16* src, B16* dst,
                   int L, int Lp) {
#if CHAI_DT12_DEV
  constexpr int C = 256, WARPS = 4, R = 64, NTH = 128, LDP = R + 8, NC = 32, KS = 16;
  constexpr size_t STAGE = (size_t)C * NC * 2;   // 16,384 B
  constexpr size_t PS    = (size_t)C * LDP * 2;  // 36,864 B
  static_assert(2 * STAGE <= PS, "two 32-col weight stages fit inside Ps");

  extern __shared__ __align__(16) unsigned char smem[];
  B16* Ps = reinterpret_cast<B16*>(smem);
  float* stat = reinterpret_cast<float*>(smem + PS);
  float* nsc  = stat + 2 * R;

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  nsc[tid]       = cnScale[tid];
  nsc[tid + 128] = cnScale[tid + 128];
  nsc[C + tid]       = cnOffset[tid];
  nsc[C + tid + 128] = cnOffset[tid + 128];

  const size_t plane = (size_t)Lp * (size_t)Lp;
  const size_t row0  = (size_t)blockIdx.x * R;
  const int ra = warp * 16 + g, rb = ra + 8;

  auto loadAndPack = [&](const B16* pb, uint32_t (&xa)[KS][4]) {
#pragma unroll
    for (int t0 = 0; t0 < C * (R / 8); t0 += NTH) {
      const int t = t0 + tid, c = t >> 3, r = (t & 7) << 3;
      const size_t row = row0 + (size_t)r;
      cp16(Ps + c * LDP + r, pb + (size_t)c * plane + (row < plane ? row : 0), row < plane);
    }
    cpCommit();
    cpWait<0>();
    __syncthreads();

    // Exact STATS8 reduction tree (fused256.cuh:700-735)
    constexpr int W = 8, G = 4;
    auto reduce = [&](float (&s)[G]) {
      s[0] += s[2]; s[1] += s[3];
      float v = s[0] + s[1];
#pragma unroll
      for (int d = W / 2; d; d >>= 1) v += __shfl_xor_sync(~0u, v, d, W);
      return v;
    };
    for (int base = 0; base < R; base += 2 * WARPS * G) {
      const int r = base + 2 * (warp * G + (lane >> 3));
      uint32_t words[G][C / 32];
#pragma unroll
      for (int j = 0; j < G; ++j)
#pragma unroll
        for (int k = 0; k < C / 32; ++k)
          words[j][k] = *reinterpret_cast<const uint32_t*>(Ps + ((lane & 7) + W * j + 32 * k) * LDP + r);
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        float sum[G] = {}, sq[G] = {};
#pragma unroll
        for (int j = 0; j < G; ++j)
#pragma unroll
          for (int k = 0; k < C / 32; ++k) sum[j] += (float)reinterpret_cast<const B16*>(&words[j][k])[e];
        const float mean = reduce(sum) * (1.f / 256.f);
#pragma unroll
        for (int j = 0; j < G; ++j)
#pragma unroll
          for (int k = 0; k < C / 32; ++k) {
            const float x = (float)reinterpret_cast<const B16*>(&words[j][k])[e] - mean;
            sq[j] += x * x;
          }
        const float var = reduce(sq) * (1.f / 256.f);
        if ((lane & 7) == 0) {
          stat[r + e]     = mean;
          stat[R + r + e] = rsqrtf(var + 1e-5f);
        }
      }
    }
    __syncthreads();

    const float ma = stat[ra], ia = stat[R + ra], mb = stat[rb], ib = stat[R + rb];
    auto nrm = [&](int r, float m, float inv, int k) {
      return ((float)Ps[k * LDP + r] - m) * inv * nsc[k] + nsc[C + k];
    };
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int k = ks * 16 + 2 * tig;
      xa[ks][0] = packH2(nrm(ra, ma, ia, k),     nrm(ra, ma, ia, k + 1));
      xa[ks][1] = packH2(nrm(rb, mb, ib, k),     nrm(rb, mb, ib, k + 1));
      xa[ks][2] = packH2(nrm(ra, ma, ia, k + 8), nrm(ra, ma, ia, k + 9));
      xa[ks][3] = packH2(nrm(rb, mb, ib, k + 8), nrm(rb, mb, ib, k + 9));
    }
    __syncthreads();
  };

  uint32_t xa1[KS][4], xa2[KS][4];
  loadAndPack(pb1, xa1);
  loadAndPack(pb2, xa2);

  // Phase 1: Woutt loaded ONCE per 32-col chunk, dual MMA for pb1 + pb2, exact BF16 intermediate round
  auto Ws = [&](int s) { return reinterpret_cast<half*>(smem + (size_t)s * STAGE); };
  const int k0 = tid >> 2, c0 = (tid & 3) << 3;
  const int sw0 = stageSw32(k0, c0);
  auto issue = [&](int n, int st) {
    half* w = Ws(st) + sw0;
    const half* s = Woutt + ((size_t)n * C + k0) * NC + c0;
#pragma unroll
    for (int it = 0; it < 8; ++it) cp16(w + it * 32 * NC, s + (size_t)it * 32 * NC, true);
    cpCommit();
  };
  issue(0, 0);

  auto pairAt = [&](size_t row) -> size_t {
    if (row >= plane) return SIZE_MAX;
    const unsigned u = (unsigned)row, i = u / (unsigned)Lp, j = u - i * (unsigned)Lp;
    return (i < (unsigned)L && j < (unsigned)L) ? ((size_t)i * (size_t)L + (size_t)j) : SIZE_MAX;
  };

  const B16* src2[2];
  B16* dst2[2];
  const half* gr2[2];
  bool live[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const size_t row = row0 + (size_t)(warp * 16 + g + 8 * h);
    const size_t pr  = pairAt(row);
    live[h] = pr != SIZE_MAX;
    src2[h] = src + (live[h] ? pr : 0) * C + tig * 8;
    dst2[h] = dst + (live[h] ? pr : 0) * C + tig * 8;
    gr2[h]  = t2  + (live[h] ? row : 0) * C + tig * 8;
  }

  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;

  for (int n = 0; n < C / NC; ++n) {
    uint4 pw[2], gw[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      if (live[h]) {
        gw[h] = *reinterpret_cast<const uint4*>(gr2[h] + n * NC);
        pw[h] = *reinterpret_cast<const uint4*>(src2[h] + n * NC);
      }
    }
    cpWait<0>();
    __syncthreads();
    if (n + 1 < C / NC) issue(n + 1, (n & 1) ^ 1);
    const half* w = Ws(n & 1);

    float acc1[4][4] = {}, acc2[4][4] = {};
    uint32_t fb[2][4];
    ldsm4t(fb[0], w + stageSw32(kl, cl));
#pragma unroll
    for (int s = 0; s < 2 * KS; ++s) {
      const int cur = s & 1, m = 2 * (s & 1);
      if (s + 1 < 2 * KS) {
        ldsm4t(fb[cur ^ 1], w + stageSw32(((s + 1) >> 1) * 16 + kl, ((s + 1) & 1) * 16 + cl));
      }
      mma16816(acc1[m],     xa1[s >> 1], fb[cur][0], fb[cur][1]);
      mma16816(acc1[m + 1], xa1[s >> 1], fb[cur][2], fb[cur][3]);
      mma16816(acc2[m],     xa2[s >> 1], fb[cur][0], fb[cur][1]);
      mma16816(acc2[m + 1], xa2[s >> 1], fb[cur][2], fb[cur][3]);
    }

#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint32_t ov1[2][4], ov2[2][4];
#pragma unroll
      for (int e = 0; e < 2; ++e) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          ov1[e][s] = __float_as_uint(acc1[s][2 * h + e]);
          ov2[e][s] = __float_as_uint(acc2[s][2 * h + e]);
        }
        transpose4(ov1[e], lane);
        transpose4(ov2[e], lane);
      }
      if (!live[h]) continue;
      const uint32_t ps[4] = { pw[h].x, pw[h].y, pw[h].z, pw[h].w };
      const uint32_t gs[4] = { gw[h].x, gw[h].y, gw[h].z, gw[h].w };
      uint32_t o[4];
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const float2 g2 = __half22float2(*reinterpret_cast<const half2*>(&gs[s]));
        const float sg0 = sigmH(g2.x), sg1 = sigmH(g2.y);
        float2 v1 = __bfloat1622float2(*reinterpret_cast<const B162*>(&ps[s]));
        v1.x += __uint_as_float(ov1[0][s]) * sg0;
        v1.y += __uint_as_float(ov1[1][s]) * sg1;
        const B162 mid = __floats2bfloat162_rn(v1.x, v1.y);
        float2 v2 = __bfloat1622float2(mid);
        v2.x += __uint_as_float(ov2[0][s]) * sg0;
        v2.y += __uint_as_float(ov2[1][s]) * sg1;
        const B162 out = __floats2bfloat162_rn(v2.x, v2.y);
        o[s] = *reinterpret_cast<const uint32_t*>(&out);
      }
      *reinterpret_cast<uint4*>(dst2[h] + n * NC) = make_uint4(o[0], o[1], o[2], o[3]);
    }
  }
#else
  (void)pb1; (void)pb2; (void)cnScale; (void)cnOffset; (void)Woutt; (void)t2; (void)src; (void)dst; (void)L; (void)Lp;
#endif
}

bool ready() {
  RelaxedCaptureGuard guard;
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, chaiTriOutDual256K) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if ((a.ptxVersion != 120 && a.ptxVersion != 121) || a.maxThreadsPerBlock < 128) return false;
  if (cudaFuncSetAttribute(chaiTriOutDual256K, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)DUAL256_SMEM) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

void verifySharedDeviceWeights(
    const float* lnInScale1, const float* lnInScale2,
    const float* lnInOffset1, const float* lnInOffset2,
    const float* cnScale1, const float* cnScale2,
    const float* cnOffset1, const float* cnOffset2,
    const half* Wgl1, const half* Wgl2,
    const half* Wout1, const half* Wout2,
    uint32_t* diffOut, cudaStream_t stream) {
  cudaMemsetAsync(diffOut, 0, sizeof(uint32_t), stream);
  verifySharedDeviceWeightsK<<<1, 256, 0, stream>>>(
      reinterpret_cast<const uint32_t*>(lnInScale1),  reinterpret_cast<const uint32_t*>(lnInScale2),
      reinterpret_cast<const uint32_t*>(lnInOffset1), reinterpret_cast<const uint32_t*>(lnInOffset2),
      reinterpret_cast<const uint32_t*>(cnScale1),    reinterpret_cast<const uint32_t*>(cnScale2),
      reinterpret_cast<const uint32_t*>(cnOffset1),   reinterpret_cast<const uint32_t*>(cnOffset2),
      reinterpret_cast<const uint32_t*>(Wgl1),        reinterpret_cast<const uint32_t*>(Wgl2),
      reinterpret_cast<const uint32_t*>(Wout1),       reinterpret_cast<const uint32_t*>(Wout2),
      diffOut);
}

bool launchDual256(
    const __nv_bfloat16* pb1, const __nv_bfloat16* pb2,
    const float* cnScale, const float* cnOffset,
    const half* Woutt, const half* t2,
    const __nv_bfloat16* src, __nv_bfloat16* dst,
    int L, int Lp, cudaStream_t stream) {
  if (!pb1 || !pb2 || !cnScale || !cnOffset || !Woutt || !t2 || !src || !dst || L <= 0 || Lp < L) return false;
  const size_t plane = (size_t)Lp * (size_t)Lp;
  const unsigned grid = (unsigned)((plane + 63u) / 64u);
  chaiTriOutDual256K<<<grid, 128, DUAL256_SMEM, stream>>>(
      pb1, pb2, cnScale, cnOffset, Woutt, t2, src, dst, L, Lp);
  return true;
}

}  // namespace chai_dt12
#endif
