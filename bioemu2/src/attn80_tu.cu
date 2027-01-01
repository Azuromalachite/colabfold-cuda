// Standalone TU for BioEmu-2 exact 16-bit sm_80 (Ampere) denoiser attention kernels.
// LF_BE2_ATTN_SM80=0 leaves this translation unit empty.
#include "attn80.cuh"

#if LF_BE2_ATTN_SM80
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>

namespace be2_attn80 {

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 860 || (LF_BE2_ATTN_SM80 == 1 && __CUDA_ARCH__ > 800 && __CUDA_ARCH__ < 890))
#define LF_BE2_ATTN_SM80_DEV 1
#else
#define LF_BE2_ATTN_SM80_DEV 0
#endif

[[maybe_unused]] constexpr int WQ = 32;
[[maybe_unused]] constexpr int WK = 128;

#if LF_BE2_ATTN_SM80_DEV
constexpr int CTX = (WK - WQ) / 2;
constexpr float LOG2E = 1.44269504088896340736f;
__device__ __forceinline__ uint32_t pack2(float lo, float hi) {
  __half2 v = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ float fastSigm(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return 0.5f * t + 0.5f;
}

// Non-finite-preserving FP16 range clamp (PLUMB Rule #1): identical to
// fminf(fmaxf(v, -65504.f), 65504.f) on finite inputs while preserving NaN / +-Inf.
__device__ __forceinline__ float clProp(float v) {
  return isfinite(v) ? fminf(fmaxf(v, -65504.f), 65504.f) : v;
}

__device__ __forceinline__ void cpAsync16(void* dst, const void* src, bool live) {
  uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(d), "l"(src), "r"(live ? 16 : 0) : "memory");
}

__device__ __forceinline__ void cpCommit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cpWait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void ldsm4(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}

__device__ __forceinline__ void ldsm4t(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}

__device__ __forceinline__ void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif

// ============================================================================
// 1. Pipelined 2-stage cp.async tokenAttention48 (BQ=64, BK=32, XOR-swizzled Bs, RR in {1, 2})
// ============================================================================
template <int RR>
__host__ __device__ constexpr size_t tokSmemBytes() {
  constexpr int BQ = 64, BK = 32, LD = 56;
  const size_t kv = (size_t)2 * 2 * RR * BK * LD * sizeof(half);
  const size_t bs = (size_t)2 * BQ * BK * sizeof(float);
  const size_t sm = (size_t)2 * BK;
  return ((kv + bs + sm + 127) / 128) * 128;
}

template <int RR, int MIN_BLKS>
__global__ void __launch_bounds__(128 * RR, MIN_BLKS)
tokenAttention48Sm80K(const half* __restrict__ qkvg, const float* __restrict__ qBias,
                      const float* __restrict__ bias, const int* __restrict__ keyMask,
                      half* __restrict__ out, int T, int heads, int S) {
#if LF_BE2_ATTN_SM80_DEV
  static_assert(RR == 1 || RR == 2, "tokenAttention48Sm80K supports RR=1 or RR=2");
  constexpr int BQ = 64, BK = 32, HD = 48, LD = 56;
  constexpr int QW = BQ / 16;          // 4 warps per sample
  constexpr int THREADS = 128 * RR;    // 128 (RR=1) or 256 (RR=2)
  constexpr int NT = BK / 8;           // 4
  constexpr int T16 = BK / 16;         // 2

  extern __shared__ __align__(16) unsigned char smemRaw[];
  half* KsAll = reinterpret_cast<half*>(smemRaw);
  half* VsAll = KsAll + 2 * RR * BK * LD;
  float* BsAll = reinterpret_cast<float*>(VsAll + 2 * RR * BK * LD);
  uint8_t* smAll = reinterpret_cast<uint8_t*>(BsAll + 2 * BQ * BK);

  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int rIdx = warp / QW, qWarp = warp - rIdx * QW;
  const int ltid = qWarp * 32 + lane;  // 0 .. 127
  const int h = blockIdx.y;
  const int smp = blockIdx.z * RR + rIdx;
  const bool smpLive = (smp < S);
  const int qBase = blockIdx.x * BQ;
  const int q0 = qBase + qWarp * 16, r0 = q0 + g, r1 = r0 + 8;
  const int D = heads * HD;
  const float qs = (1.f / sqrtf(48.f)) * LOG2E;
  auto packCl2 = [&](float a, float b) -> uint32_t { return pack2(clProp(a), clProp(b)); };

  const bool biasAligned4 = ((T & 3) == 0) && ((((uintptr_t)bias) & 15) == 0);

  auto issueStage = [&](int st, int k0) {
    half* Ks = KsAll + ((st * RR + rIdx) * BK) * LD;
    half* Vs = VsAll + ((st * RR + rIdx) * BK) * LD;
    uint8_t* sm = smAll + st * BK;

    // BQ == 64 (128 threads/sample): 4 lanes/key cover ch 0..31, then split K/V ch 32..47.
    #pragma unroll
    for (int m = 0; m < (BK * 4) / 128; ++m) {
      const int u = m * 128 + ltid;
      const int kj = u >> 2, c = (u & 3) * 8;
      const int ka = k0 + kj;
      const bool keyOk = (ka < T && __ldg(keyMask + ka) != 0);
      if (rIdx == 0 && c == 0) sm[kj] = keyOk ? 1 : 0;
      const bool live = smpLive && keyOk;
      const half* kv = qkvg + ((live ? ((size_t)smp * T + ka) : (size_t)0) * 4 * D + h * HD + c);
      cpAsync16(Ks + kj * LD + c, kv + D, live);
      cpAsync16(Vs + kj * LD + c, kv + 2 * D, live);
      const bool isK = (tig < 2);
      const int off = isK ? 32 : 16;
      cpAsync16((isK ? Ks : Vs) + kj * LD + c + off, kv + (isK ? D : 2 * D) + off, live);
    }

    // All THREADS cooperate to load shared bias tile Bs[BQ, BK] (XOR swizzled by (row&3)*8).
    float* Bs = BsAll + st * BQ * BK;
    if (biasAligned4) {
      constexpr int VEC4 = BQ * (BK / 4);
      #pragma unroll
      for (int p = tid; p < VEC4; p += THREADS) {
        const int row = p / (BK / 4);
        const int col = (p - row * (BK / 4)) * 4;
        const int colSwz = col ^ ((row & 3) * 8);
        const int gr = qBase + row;
        const bool live4 = (gr < T) && (k0 + col < T);
        const float* src = bias + ((size_t)h * T + (live4 ? gr : 0)) * T + (live4 ? (k0 + col) : 0);
        cpAsync16(Bs + row * BK + colSwz, src, live4);
      }
    } else {
      for (int p = tid; p < BQ * BK; p += THREADS) {
        const int row = p / BK, col = p - row * BK;
        const int colSwz = col ^ ((row & 3) * 8);
        const int gr = qBase + row;
        const bool live1 = (gr < T) && (k0 + col < T);
        Bs[row * BK + colSwz] = live1 ? __ldg(bias + ((size_t)h * T + gr) * T + (k0 + col)) : 0.f;
      }
    }
    cpCommit();
  };

  // Issue stage 0 immediately so Q loads overlap with stage 0 HBM fetch.
  const int numTiles = (T + BK - 1) / BK;
  if (numTiles > 0) issueStage(0, 0);

  uint32_t qa[3][4];
  #pragma unroll
  for (int ks = 0; ks < 3; ++ks) {
    int e = ks * 16 + tig * 2;
    float2 qb0 = __ldg(reinterpret_cast<const float2*>(qBias + h * HD + e));
    float2 qb1 = __ldg(reinterpret_cast<const float2*>(qBias + h * HD + e + 8));
    if (smpLive && r0 < T) {
      const half* qp0 = qkvg + (((size_t)smp * T + r0) * 4 * D + h * HD + e);
      float2 q00 = __half22float2(__ldg(reinterpret_cast<const half2*>(qp0)));
      float2 q01 = __half22float2(__ldg(reinterpret_cast<const half2*>(qp0 + 8)));
      qa[ks][0] = packCl2((q00.x + qb0.x) * qs, (q00.y + qb0.y) * qs);
      qa[ks][2] = packCl2((q01.x + qb1.x) * qs, (q01.y + qb1.y) * qs);
    } else {
      qa[ks][0] = 0; qa[ks][2] = 0;
    }
    if (smpLive && r1 < T) {
      const half* qp1 = qkvg + (((size_t)smp * T + r1) * 4 * D + h * HD + e);
      float2 q10 = __half22float2(__ldg(reinterpret_cast<const half2*>(qp1)));
      float2 q11 = __half22float2(__ldg(reinterpret_cast<const half2*>(qp1 + 8)));
      qa[ks][1] = packCl2((q10.x + qb0.x) * qs, (q10.y + qb0.y) * qs);
      qa[ks][3] = packCl2((q11.x + qb1.x) * qs, (q11.y + qb1.y) * qs);
    } else {
      qa[ks][1] = 0; qa[ks][3] = 0;
    }
  }

  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
  float o[6][4] = {};
  const int bXor = (g & 3) * 8;
  const int br0 = qWarp * 16 + g, br1 = br0 + 8;

  if (numTiles > 0) {
    cpWait<0>();
    __syncthreads();
  }

  for (int tile = 0; tile < numTiles; ++tile) {
    const int cur = tile & 1;
    const int nxt = cur ^ 1;
    const int k0 = tile * BK;
    if (tile + 1 < numTiles) issueStage(nxt, k0 + BK);

    if (smpLive && q0 < T) {
      const half* Ks = KsAll + ((cur * RR + rIdx) * BK) * LD;
      const half* Vs = VsAll + ((cur * RR + rIdx) * BK) * LD;
      const uint8_t* sm = smAll + cur * BK;
      const float* Bs = BsAll + cur * BQ * BK;

      float sv[NT][4];
      #pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        const int nkey = nt * 8 + tig * 2;
        const uint8_t m_lo = sm[nkey], m_hi = sm[nkey + 1];
        const int cSwz = nkey ^ bXor;
        const float2 b0 = *reinterpret_cast<const float2*>(Bs + br0 * BK + cSwz);
        const float2 b1 = *reinterpret_cast<const float2*>(Bs + br1 * BK + cSwz);
        sv[nt][0] = m_lo ? b0.x * LOG2E : -INFINITY;
        sv[nt][1] = m_hi ? b0.y * LOG2E : -INFINITY;
        sv[nt][2] = m_lo ? b1.x * LOG2E : -INFINITY;
        sv[nt][3] = m_hi ? b1.y * LOG2E : -INFINITY;
      }

      #pragma unroll
      for (int t = 0; t < T16; ++t) {
        #pragma unroll
        for (int ks = 0; ks < 3; ++ks) {
          uint32_t kb[4];
          ldsm4(kb, Ks + (t * 16 + (lane >> 4) * 8 + (lane & 7)) * LD + ks * 16 + ((lane >> 3) & 1) * 8);
          mma16816(sv[2 * t],     qa[ks], kb[0], kb[1]);
          mma16816(sv[2 * t + 1], qa[ks], kb[2], kb[3]);
        }
      }

      float nm0 = m0, nm1 = m1;
      #pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        nm0 = fmaxf(nm0, fmaxf(sv[nt][0], sv[nt][1]));
        nm1 = fmaxf(nm1, fmaxf(sv[nt][2], sv[nt][3]));
      }
      nm0 = fmaxf(nm0, __shfl_xor_sync(~0u, nm0, 1)); nm0 = fmaxf(nm0, __shfl_xor_sync(~0u, nm0, 2));
      nm1 = fmaxf(nm1, __shfl_xor_sync(~0u, nm1, 1)); nm1 = fmaxf(nm1, __shfl_xor_sync(~0u, nm1, 2));
      if (tile > 0) {
        float f0 = (nm0 == -INFINITY || m0 == -INFINITY) ? 0.f : exp2f(m0 - nm0);
        float f1 = (nm1 == -INFINITY || m1 == -INFINITY) ? 0.f : exp2f(m1 - nm1);
        l0 *= f0; l1 *= f1;
        #pragma unroll
        for (int et = 0; et < 6; ++et) {
          o[et][0] *= f0; o[et][1] *= f0;
          o[et][2] *= f1; o[et][3] *= f1;
        }
      }
      m0 = nm0; m1 = nm1;
      float s0 = 0.f, s1 = 0.f;
      #pragma unroll
      for (int t = 0; t < T16; ++t) {
        #pragma unroll
        for (int s2 = 0; s2 < 2; ++s2) {
          int nt = 2 * t + s2;
          sv[nt][0] = sv[nt][0] == -INFINITY ? 0.f : exp2f(sv[nt][0] - m0);
          sv[nt][1] = sv[nt][1] == -INFINITY ? 0.f : exp2f(sv[nt][1] - m0);
          sv[nt][2] = sv[nt][2] == -INFINITY ? 0.f : exp2f(sv[nt][2] - m1);
          sv[nt][3] = sv[nt][3] == -INFINITY ? 0.f : exp2f(sv[nt][3] - m1);
          s0 += sv[nt][0] + sv[nt][1]; s1 += sv[nt][2] + sv[nt][3];
        }
        uint32_t p0 = pack2(sv[2 * t][0], sv[2 * t][1]), p1 = pack2(sv[2 * t][2], sv[2 * t][3]);
        uint32_t p2 = pack2(sv[2 * t + 1][0], sv[2 * t + 1][1]), p3 = pack2(sv[2 * t + 1][2], sv[2 * t + 1][3]);
        uint32_t* pa = reinterpret_cast<uint32_t*>(sv[t]);
        pa[0] = p0; pa[1] = p1; pa[2] = p2; pa[3] = p3;
      }
      s0 += __shfl_xor_sync(~0u, s0, 1); s0 += __shfl_xor_sync(~0u, s0, 2);
      s1 += __shfl_xor_sync(~0u, s1, 1); s1 += __shfl_xor_sync(~0u, s1, 2);
      l0 += s0; l1 += s1;
      #pragma unroll
      for (int t = 0; t < T16; ++t) {
        const uint32_t* pa = reinterpret_cast<const uint32_t*>(sv[t]);
        #pragma unroll
        for (int eg = 0; eg < 3; ++eg) {
          uint32_t vb[4];
          ldsm4t(vb, Vs + (t * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * LD + eg * 16 + (lane >> 4) * 8);
          mma16816(o[2 * eg + 0], pa, vb[0], vb[1]);
          mma16816(o[2 * eg + 1], pa, vb[2], vb[3]);
        }
      }
    }

    if (tile + 1 < numTiles) {
      cpWait<0>();
      __syncthreads();
    }
  }

  // NaN-safe reciprocal: l0 == 0.f (all keys masked) -> 0.f; l0 == NaN -> 1.f / NaN = NaN.
  const float inv0 = (l0 == 0.f) ? 0.f : (1.f / l0);
  const float inv1 = (l1 == 0.f) ? 0.f : (1.f / l1);
  if (smpLive && r0 < T) {
    const half* gp0 = qkvg + (((size_t)smp * T + r0) * 4 * D + 3 * D + h * HD);
    half* out0 = out + (((size_t)smp * T + r0) * D + h * HD);
    #pragma unroll
    for (int et = 0; et < 6; ++et) {
      int e = et * 8 + tig * 2;
      float2 g0 = __half22float2(__ldg(reinterpret_cast<const half2*>(gp0 + e)));
      *reinterpret_cast<half2*>(out0 + e) =
          __floats2half2_rn(clProp((o[et][0] * inv0) * fastSigm(g0.x)),
                            clProp((o[et][1] * inv0) * fastSigm(g0.y)));
    }
  }
  if (smpLive && r1 < T) {
    const half* gp1 = qkvg + (((size_t)smp * T + r1) * 4 * D + 3 * D + h * HD);
    half* out1 = out + (((size_t)smp * T + r1) * D + h * HD);
    #pragma unroll
    for (int et = 0; et < 6; ++et) {
      int e = et * 8 + tig * 2;
      float2 g1 = __half22float2(__ldg(reinterpret_cast<const half2*>(gp1 + e)));
      *reinterpret_cast<half2*>(out1 + e) =
          __floats2half2_rn(clProp((o[et][2] * inv1) * fastSigm(g1.x)),
                            clProp((o[et][3] * inv1) * fastSigm(g1.y)));
    }
  }
#else
  (void)qkvg; (void)qBias; (void)bias; (void)keyMask; (void)out; (void)T; (void)heads; (void)S;
  __trap();
#endif
}

// ============================================================================
// 2. windowAttentionMMAK sm_80 with FP32 Bs SMEM + RR-sample sharing (RR in {1, 2, 4})
// ============================================================================
template <int RR>
__host__ __device__ constexpr size_t winSmemBytes() {
  const size_t kv = (size_t)2 * RR * WK * 32 * sizeof(half);
  const size_t bs = (size_t)WQ * WK * sizeof(float);
  const size_t kl = (size_t)WK * sizeof(int);
  return ((kv + bs + kl + 127) / 128) * 128;
}

template <int RR, int MIN_BLKS>
__global__ void __launch_bounds__(64 * RR, MIN_BLKS)
windowAttentionSm80K(const half* __restrict__ qkvg, const float* __restrict__ qBias,
                     const float* __restrict__ bias, const int* __restrict__ pad,
                     half* __restrict__ out, int N, int H, int S) {
#if LF_BE2_ATTN_SM80_DEV
  static_assert(RR == 1 || RR == 2 || RR == 4, "windowAttentionSm80K supports RR=1, 2, or 4");
  constexpr int LD = 32;
  constexpr int THREADS = 64 * RR;

  extern __shared__ __align__(16) unsigned char smemRaw[];
  half* KsAll = reinterpret_cast<half*>(smemRaw);
  half* VsAll = KsAll + RR * WK * LD;
  float* Bs = reinterpret_cast<float*>(VsAll + RR * WK * LD);
  int* keyLive = reinterpret_cast<int*>(Bs + WQ * WK);

  const int w = blockIdx.x, h = blockIdx.y, D = H * 32;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int rIdx = warp >> 1, qWarp = warp & 1, ltid = qWarp * 32 + lane;
  const int smp = blockIdx.z * RR + rIdx;
  const bool smpLive = (smp < S);
  const size_t base = (size_t)(smpLive ? smp : 0) * (size_t)N;
  half* Ks = KsAll + rIdx * WK * LD;
  half* Vs = VsAll + rIdx * WK * LD;

  auto packCl2 = [&](float a, float b) -> uint32_t { return pack2(clProp(a), clProp(b)); };
  const int kaBase = w * WQ - CTX;

  // Each sample's 2 warps load its own Ks & Vs; rIdx == 0 populates shared keyLive.
  #pragma unroll
  for (int i = 0; i < WK / 16; ++i) {
    const int key = i * 16 + (ltid >> 2), c = (ltid & 3) * 8, cs = c ^ ((key & 3) * 8);
    const int ka = kaBase + key;
    const bool keyOk = ((unsigned)ka < (unsigned)N && __ldg(pad + ka) != 0);
    if (rIdx == 0 && c == 0) keyLive[key] = keyOk ? 1 : 0;
    const bool live = smpLive && keyOk;
    const half* kv = qkvg + (base + (live ? ka : 0)) * 4 * D + h * 32 + c;
    cpAsync16(Ks + key * LD + cs, kv + D, live);
    cpAsync16(Vs + key * LD + cs, kv + 2 * D, live);
  }
  // All THREADS cooperate to load shared Bs[WQ, WK] via 16-byte cp.async (XOR swizzled).
  const float* biasTile = bias + ((size_t)w * H + h) * WQ * WK;
  #pragma unroll
  for (int p = tid; p < WQ * (WK / 4); p += THREADS) {
    const int row = p / (WK / 4), col = (p % (WK / 4)) * 4;
    cpAsync16(Bs + row * WK + (col ^ ((row & 3) * 8)), biasTile + row * WK + col, true);
  }
  cpCommit();

  const int q0 = qWarp * 16, r0 = q0 + g, r1 = r0 + 8;
  const size_t i0 = base + (size_t)w * WQ + r0, i1 = base + (size_t)w * WQ + r1;
  const float qs = (1.f / sqrtf(32.f)) * LOG2E;
  uint32_t qa[2][4];
  if (smpLive) {
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      int e = ks * 16 + tig * 2;
      float2 qb0 = __ldg(reinterpret_cast<const float2*>(qBias + h * 32 + e));
      float2 qb1 = __ldg(reinterpret_cast<const float2*>(qBias + h * 32 + e + 8));
      float2 q00 = __half22float2(__ldg(reinterpret_cast<const half2*>(qkvg + i0 * 4 * D + h * 32 + e)));
      float2 q10 = __half22float2(__ldg(reinterpret_cast<const half2*>(qkvg + i1 * 4 * D + h * 32 + e)));
      float2 q01 = __half22float2(__ldg(reinterpret_cast<const half2*>(qkvg + i0 * 4 * D + h * 32 + e + 8)));
      float2 q11 = __half22float2(__ldg(reinterpret_cast<const half2*>(qkvg + i1 * 4 * D + h * 32 + e + 8)));
      qa[ks][0] = packCl2((q00.x + qb0.x) * qs, (q00.y + qb0.y) * qs);
      qa[ks][1] = packCl2((q10.x + qb0.x) * qs, (q10.y + qb0.y) * qs);
      qa[ks][2] = packCl2((q01.x + qb1.x) * qs, (q01.y + qb1.y) * qs);
      qa[ks][3] = packCl2((q11.x + qb1.x) * qs, (q11.y + qb1.y) * qs);
    }
  }
  cpWait<0>();
  __syncthreads();
  if (!smpLive) return;

  const float* pl0 = Bs + r0 * WK;
  const float* pl1 = Bs + r1 * WK;
  const int biasXor = (g & 3) * 8;
  float2 b0 = *reinterpret_cast<const float2*>(pl0 + ((tig * 2) ^ biasXor));
  float2 b1 = *reinterpret_cast<const float2*>(pl1 + ((tig * 2) ^ biasXor));
  int2 pm = *reinterpret_cast<const int2*>(keyLive + tig * 2);

  float sv[WK / 8][4];
  float m0 = -INFINITY, m1 = -INFINITY;
  uint32_t kb[2][4];
  ldsm4(kb[0], Ks + (lane & 7) * LD + ((lane >> 3) ^ (lane & 3)) * 8);
  #pragma unroll
  for (int nt = 0; nt < WK / 8; ++nt) {
    const int cur = nt & 1;
    sv[nt][0] = pm.x ? b0.x * LOG2E : -INFINITY;
    sv[nt][1] = pm.y ? b0.y * LOG2E : -INFINITY;
    sv[nt][2] = pm.x ? b1.x * LOG2E : -INFINITY;
    sv[nt][3] = pm.y ? b1.y * LOG2E : -INFINITY;
    if (nt + 1 < WK / 8) {
      ldsm4(kb[cur ^ 1], Ks + ((nt + 1) * 8 + (lane & 7)) * LD + ((lane >> 3) ^ (lane & 3)) * 8);
      int nkNext = (nt + 1) * 8 + tig * 2;
      b0 = *reinterpret_cast<const float2*>(pl0 + (nkNext ^ biasXor));
      b1 = *reinterpret_cast<const float2*>(pl1 + (nkNext ^ biasXor));
      pm = *reinterpret_cast<const int2*>(keyLive + nkNext);
    }
    mma16816(sv[nt], qa[0], kb[cur][0], kb[cur][1]);
    mma16816(sv[nt], qa[1], kb[cur][2], kb[cur][3]);
    m0 = fmaxf(m0, fmaxf(sv[nt][0], sv[nt][1]));
    m1 = fmaxf(m1, fmaxf(sv[nt][2], sv[nt][3]));
  }
  half2 ga[4], gb[4];
  #pragma unroll
  for (int et = 0; et < 4; ++et) {
    int e = et * 8 + tig * 2;
    ga[et] = __ldg(reinterpret_cast<const half2*>(qkvg + i0 * 4 * D + 3 * D + h * 32 + e));
    gb[et] = __ldg(reinterpret_cast<const half2*>(qkvg + i1 * 4 * D + 3 * D + h * 32 + e));
  }
  m0 = fmaxf(m0, __shfl_xor_sync(~0u, m0, 1)); m0 = fmaxf(m0, __shfl_xor_sync(~0u, m0, 2));
  m1 = fmaxf(m1, __shfl_xor_sync(~0u, m1, 1)); m1 = fmaxf(m1, __shfl_xor_sync(~0u, m1, 2));
  float l0 = 0.f, l1 = 0.f;
  #pragma unroll
  for (int t = 0; t < WK / 16; ++t) {
    #pragma unroll
    for (int s2 = 0; s2 < 2; ++s2) {
      int nt = 2 * t + s2;
      sv[nt][0] = sv[nt][0] == -INFINITY ? 0.f : exp2f(sv[nt][0] - m0);
      sv[nt][1] = sv[nt][1] == -INFINITY ? 0.f : exp2f(sv[nt][1] - m0);
      sv[nt][2] = sv[nt][2] == -INFINITY ? 0.f : exp2f(sv[nt][2] - m1);
      sv[nt][3] = sv[nt][3] == -INFINITY ? 0.f : exp2f(sv[nt][3] - m1);
      l0 += sv[nt][0] + sv[nt][1]; l1 += sv[nt][2] + sv[nt][3];
    }
    uint32_t p0 = pack2(sv[2 * t][0], sv[2 * t][1]), p1 = pack2(sv[2 * t][2], sv[2 * t][3]);
    uint32_t p2 = pack2(sv[2 * t + 1][0], sv[2 * t + 1][1]), p3 = pack2(sv[2 * t + 1][2], sv[2 * t + 1][3]);
    uint32_t* pa = reinterpret_cast<uint32_t*>(sv[t]);
    pa[0] = p0; pa[1] = p1; pa[2] = p2; pa[3] = p3;
  }
  l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
  l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
  float o[4][4] = {};
  uint32_t vb0[2][4], vb1[2][4];
  ldsm4t(vb0[0], Vs + (((lane >> 3) & 1) * 8 + (lane & 7)) * LD + ((lane >> 4) ^ (lane & 3)) * 8);
  ldsm4t(vb1[0], Vs + (((lane >> 3) & 1) * 8 + (lane & 7)) * LD + ((2 + (lane >> 4)) ^ (lane & 3)) * 8);
  #pragma unroll
  for (int t = 0; t < WK / 16; ++t) {
    const int cur = t & 1;
    if (t + 1 < WK / 16) {
      ldsm4t(vb0[cur ^ 1], Vs + ((t + 1) * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * LD + ((lane >> 4) ^ (lane & 3)) * 8);
      ldsm4t(vb1[cur ^ 1], Vs + ((t + 1) * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * LD + ((2 + (lane >> 4)) ^ (lane & 3)) * 8);
    }
    const uint32_t* pa = reinterpret_cast<const uint32_t*>(sv[t]);
    mma16816(o[0], pa, vb0[cur][0], vb0[cur][1]);
    mma16816(o[1], pa, vb0[cur][2], vb0[cur][3]);
    mma16816(o[2], pa, vb1[cur][0], vb1[cur][1]);
    mma16816(o[3], pa, vb1[cur][2], vb1[cur][3]);
  }
  const float inv0 = (l0 == 0.f) ? 0.f : (1.f / l0);
  const float inv1 = (l1 == 0.f) ? 0.f : (1.f / l1);
  #pragma unroll
  for (int et = 0; et < 4; ++et) {
    int e = et * 8 + tig * 2;
    float2 g0 = __half22float2(ga[et]), g1 = __half22float2(gb[et]);
    *reinterpret_cast<half2*>(out + i0 * D + h * 32 + e) =
        __floats2half2_rn(clProp((o[et][0] * inv0) * fastSigm(g0.x)),
                          clProp((o[et][1] * inv0) * fastSigm(g0.y)));
    *reinterpret_cast<half2*>(out + i1 * D + h * 32 + e) =
        __floats2half2_rn(clProp((o[et][2] * inv1) * fastSigm(g1.x)),
                          clProp((o[et][3] * inv1) * fastSigm(g1.y)));
  }
#else
  (void)qkvg; (void)qBias; (void)bias; (void)pad; (void)out; (void)N; (void)H; (void)S;
  __trap();
#endif
}

// ============================================================================
// PLUMB Rules #3, #4, #5: Capture-safe, device-indexed atomic kernel attribute
// and ptxVersion/binaryVersion/numRegs readiness probe (non-fatal fallback).
// ============================================================================
namespace {

constexpr uint8_t BIT_INIT    = 0x80u;
constexpr uint8_t BIT_TOK_RR1 = 0x01u;
constexpr uint8_t BIT_TOK_RR2 = 0x02u;
constexpr uint8_t BIT_WIN_RR1 = 0x04u;
constexpr uint8_t BIT_WIN_RR2 = 0x08u;
constexpr uint8_t BIT_WIN_RR4 = 0x10u;

struct StreamCaptureRelaxed {
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  bool on = false;
  StreamCaptureRelaxed() {
    if (cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess) on = true;
    else (void)cudaGetLastError();
  }
  ~StreamCaptureRelaxed() {
    if (on && cudaThreadExchangeStreamCaptureMode(&mode) != cudaSuccess) (void)cudaGetLastError();
  }
  StreamCaptureRelaxed(const StreamCaptureRelaxed&) = delete;
  StreamCaptureRelaxed& operator=(const StreamCaptureRelaxed&) = delete;
};

template <class K>
bool probeKernel(K fn, size_t smem, int cc, int optinSmem) {
  if (optinSmem < 0 || (size_t)optinSmem < smem) return false;
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, fn) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  // Reject non-Ampere stubs (ptxVersion outside [80, 89) or stub numRegs <= 4) and incompatible binaries.
  if (a.numRegs <= 4 || a.ptxVersion < 80 || a.ptxVersion >= 89 ||
      a.binaryVersion < 80 || a.binaryVersion > cc) {
    return false;
  }
  if ((size_t)optinSmem < smem + a.sharedSizeBytes) return false;
  // Raise dynamic SMEM limit if needed (never lower).
  if ((size_t)a.maxDynamicSharedSizeBytes < smem) {
    if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
  }
  return true;
}

uint8_t readyMaskForDevice(int cc) {
  if (!acceptsDevice(cc)) return 0u;
  static std::atomic<uint8_t> cache[64]{};
  static std::mutex mu;

  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return 0u;
  }
  if (dev < 0 || dev >= 64) return 0u;

  uint8_t m = cache[dev].load(std::memory_order_acquire);
  if (m & BIT_INIT) return m;

  std::lock_guard<std::mutex> lock(mu);
  m = cache[dev].load(std::memory_order_relaxed);
  if (m & BIT_INIT) return m;

  uint8_t bits = BIT_INIT;
  StreamCaptureRelaxed relaxed;
  int optinSmem = 0;
  if (cudaDeviceGetAttribute(&optinSmem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    optinSmem = 0;
  }
  if (probeKernel(tokenAttention48Sm80K<1, 4>, tokSmemBytes<1>(), cc, optinSmem)) bits |= BIT_TOK_RR1;
  if (probeKernel(tokenAttention48Sm80K<2, 2>, tokSmemBytes<2>(), cc, optinSmem)) bits |= BIT_TOK_RR2;
  if (probeKernel(windowAttentionSm80K<1, 5>,  winSmemBytes<1>(), cc, optinSmem)) bits |= BIT_WIN_RR1;
  if (probeKernel(windowAttentionSm80K<2, 3>,  winSmemBytes<2>(), cc, optinSmem)) bits |= BIT_WIN_RR2;
  if (probeKernel(windowAttentionSm80K<4, 2>,  winSmemBytes<4>(), cc, optinSmem)) bits |= BIT_WIN_RR4;

  cache[dev].store(bits, std::memory_order_release);
  return bits;
}

}  // namespace

bool launchWindow(const half* qkvg, const float* qBias, const float* bias, const int* pad,
                  half* out, int N, int H, int S, int cc, cudaStream_t stream) {
  if (!acceptsDevice(cc)) return false;
  if (!qkvg || !qBias || !bias || !pad || !out) return false;
  if (N <= 0 || (N % WQ) != 0 || H <= 0 || H > 65535 || S <= 0) return false;
  if ((((uintptr_t)qkvg | (uintptr_t)bias) & 15u) != 0u) return false;
  if ((((uintptr_t)qBias) & 7u) != 0u || (((uintptr_t)out) & 3u) != 0u) return false;

  const uint8_t mask = readyMaskForDevice(cc);
  const unsigned nw = (unsigned)(N / WQ);
  const unsigned gz4 = (unsigned)(S - 1) / 4u + 1u;
  const unsigned gz2 = (unsigned)(S - 1) / 2u + 1u;
  const unsigned gz1 = (unsigned)S;

  // Prefer RR=4 when S >= 4 and (S % 4 == 0 || S >= 8), RR=2 when S >= 2, RR=1 otherwise.
  if (S >= 4 && (S % 4 == 0 || S >= 8) && (mask & BIT_WIN_RR4) && gz4 <= 65535u) {
    windowAttentionSm80K<4, 2><<<dim3(nw, (unsigned)H, gz4),
                                 256, winSmemBytes<4>(), stream>>>(qkvg, qBias, bias, pad, out, N, H, S);
    return true;
  }
  if (S >= 2 && (mask & BIT_WIN_RR2) && gz2 <= 65535u) {
    windowAttentionSm80K<2, 3><<<dim3(nw, (unsigned)H, gz2),
                                 128, winSmemBytes<2>(), stream>>>(qkvg, qBias, bias, pad, out, N, H, S);
    return true;
  }
  if ((mask & BIT_WIN_RR1) && gz1 <= 65535u) {
    windowAttentionSm80K<1, 5><<<dim3(nw, (unsigned)H, gz1),
                                 64, winSmemBytes<1>(), stream>>>(qkvg, qBias, bias, pad, out, N, H, S);
    return true;
  }
  return false;
}

bool launchToken48(const half* qkvg, const float* qBias, const float* bias, const int* keyMask,
                   half* out, int T, int H, int S, int cc, cudaStream_t stream) {
  if (!acceptsDevice(cc)) return false;
  if (!qkvg || !qBias || !bias || !keyMask || !out) return false;
  if (T <= 0 || H <= 0 || H > 65535 || S <= 0) return false;
  if ((((uintptr_t)qkvg) & 15u) != 0u || (((uintptr_t)qBias) & 7u) != 0u || (((uintptr_t)out) & 3u) != 0u) {
    return false;
  }

  const uint8_t mask = readyMaskForDevice(cc);
  const unsigned gx = (unsigned)(T - 1) / 64u + 1u;
  const unsigned gz2 = (unsigned)(S - 1) / 2u + 1u;
  const unsigned gz1 = (unsigned)S;

  // Prefer RR=2 when S >= 2 && T > 96, RR=1 when S == 1 || T <= 96.
  if (S >= 2 && T > 96 && (mask & BIT_TOK_RR2) && gz2 <= 65535u) {
    tokenAttention48Sm80K<2, 2><<<dim3(gx, (unsigned)H, gz2),
                                  256, tokSmemBytes<2>(), stream>>>(qkvg, qBias, bias, keyMask, out, T, H, S);
    return true;
  }
  if ((mask & BIT_TOK_RR1) && gz1 <= 65535u) {
    tokenAttention48Sm80K<1, 4><<<dim3(gx, (unsigned)H, gz1),
                                  128, tokSmemBytes<1>(), stream>>>(qkvg, qBias, bias, keyMask, out, T, H, S);
    return true;
  }
  return false;
}

}  // namespace be2_attn80
#endif
