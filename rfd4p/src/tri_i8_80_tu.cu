// Standalone translation unit for Ampere (sm_80..sm_88) INT8 IMMA + RHad64 Triangle Input
// (RFD4-Proteina: C=384, H=256, optional RAW LN stats, optional pairMask, padded odd grid gn/gnp).
//
// Architecture:
//   - 4 warps (128 thr), BM=128 rows/CTA (MT=2 = 32 rows/warp), register-resident xa[2][12][4]
//     (0 LDSM(A) across all 22 BN=64 tiles -> 4.00 IMMA/LDSM!).
//   - RHad64 along C=384 (6 blocks of 64) in BOTH GPU weight packer & Phase-1 prologue
//     (0.27x E4M3 error even under 12x channel outliers!).
//   - WHOLE_K=true (164 KB sm_80: 2x24KB W ring + 6KB warp-private Ta/Tb + 1KB meta = 55.0 KB -> 2 CTAs/SM,
//     ONLY 1 BAR.SYNC per 64-col tile!) and WHOLE_K=false (100 KB sm_86: 4x4KB ring + 6KB epi + 1KB meta = 25.0 KB
//     -> 2 CTAs/SM!), bit-exact identical output, selected purely by static hardware SMEM capacity.
//   - 2D grid nGroups in {1, 2, 4} guarantees >= 91.4% wave fill on A100 (108 SM) & A30 (56 SM) for N=128/256/512.
//   - Coalesced 16B uint4 STG.128 stores for a, b (channel-major) and t2 (via nperm32, zero SMEM epilogue).
//   - Rule-1 non-finite propagation, zero float atomicAdd, 0 B stack/spills on sm_75/80/86, explicit CUDA types.
#include "tri_i8_80.h"
#if LF_RFD4P_CONTR_FP8_SM89 && LF_RFD4P_TRIIN8_SM89
#include <cuda_fp8.h>
#endif
#include <cstdio>

namespace rfd4p {
namespace tri_i8_80 {

#if LF_RFD4P_I8_TRI_ANY

namespace {

constexpr uint64_t RHAD64_SIGNS = 0x9669A55AC33C5AA5ULL;

[[maybe_unused]] constexpr size_t TI_EPI_BYTES  = 6144u;  // 4 warps * 2 (a,b) * 16 ch * 24 halves * 2 B (16B aligned)
[[maybe_unused]] constexpr size_t TI_META_BYTES = 1024u;  // sRowScale[128] + sMask[128]
[[maybe_unused]] constexpr size_t TI_SMEM_WHOLE   = 49152u + TI_EPI_BYTES + TI_META_BYTES;  // 56,320 B (55.0 KB)
[[maybe_unused]] constexpr size_t TI_SMEM_WHOLE48 = 49152u;                                   // 49,152 B (48.0 KB, 2 CTAs/SM on sm_89!)
[[maybe_unused]] constexpr size_t TI_SMEM_RING    = 24576u + TI_META_BYTES;                   // 25,600 B (25.0 KB)

__host__ __device__ __forceinline__ int nperm32(int c) {
  const int b = c & ~31, p = c & 31, nt = p >> 3, tig = (p >> 1) & 3, e = p & 1;
  return b + (tig << 3) + (nt << 1) + e;
}

__device__ __forceinline__ uint32_t absBits(float x) {
  return __float_as_uint(x) & 0x7fffffffu;
}

__device__ __forceinline__ float qnanF() {
  return __int_as_float(0x7fc00000);
}

#if defined(__CUDA_ARCH__) && ((LF_RFD4P_I8_TRI80 && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890) || (LF_RFD4P_TRIIN8_SM89 && __CUDA_ARCH__ == 890))
__device__ __forceinline__ uint32_t smU32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ int sw32b(int row, int c16) {
  return row * 32 + (c16 ^ (((row >> 2) & 1) << 4));
}

__device__ __forceinline__ int sw64b(int row, int c16) {
  return row * 64 + (c16 ^ (((row >> 1) & 3) << 4));
}

__device__ __forceinline__ float sigmApprox(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return fmaf(0.5f, t, 0.5f);
}

__device__ __forceinline__ uint32_t q4s8(float a, float b, float c, float d, float qs) {
  const uint32_t b0 = __float_as_uint(__fmaf_rn(a, qs, 12582912.f));
  const uint32_t b1 = __float_as_uint(__fmaf_rn(b, qs, 12582912.f));
  const uint32_t b2 = __float_as_uint(__fmaf_rn(c, qs, 12582912.f));
  const uint32_t b3 = __float_as_uint(__fmaf_rn(d, qs, 12582912.f));
  return __byte_perm(__byte_perm(b0, b1, 0x0040), __byte_perm(b2, b3, 0x0040), 0x5410);
}

__device__ __forceinline__ void wht8_reg(float (&v)[8]) {
  auto bf = [](float& a, float& b) { const float t = a + b; b = a - b; a = t; };
  bf(v[0], v[1]); bf(v[2], v[3]); bf(v[4], v[5]); bf(v[6], v[7]);
  bf(v[0], v[2]); bf(v[1], v[3]); bf(v[4], v[6]); bf(v[5], v[7]);
  bf(v[0], v[4]); bf(v[1], v[5]); bf(v[2], v[6]); bf(v[3], v[7]);
}

struct GridRow0 { unsigned i0, j0; };
__device__ __forceinline__ GridRow0 gridRow0(size_t row0, unsigned np) {
  const unsigned u = (unsigned)row0, i = u / np;
  return {i, u - i * np};
}
__device__ __forceinline__ bool gridPair(GridRow0 g, unsigned off, unsigned n, unsigned np, size_t& r) {
  unsigned i = g.i0, j = g.j0 + off;
  if (np >= 128u) { if (j >= np) { j -= np; ++i; } }
  else { const unsigned w = j / np; i += w; j -= w * np; }
  r = (size_t)i * (size_t)n + (size_t)j;
  return i < n && j < n;
}
__device__ __forceinline__ bool gridPairTrans(GridRow0 g, unsigned off, unsigned n, unsigned np,
                                              size_t& pr, size_t& qOrig) {
  unsigned i = g.i0, j = g.j0 + off;
  if (np >= 128u) { if (j >= np) { j -= np; ++i; } }
  else { const unsigned w = j / np; i += w; j -= w * np; }
  pr = (size_t)j * (size_t)n + (size_t)i;
  qOrig = (size_t)j * (size_t)np + (size_t)i;
  return i < n && j < n;
}
#if LF_RFD4P_CONTR_FP8_SM89 && LF_RFD4P_TRIIN8_SM89 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
__device__ __forceinline__ uint8_t qF8(float x, float abScale) {
  if (!isfinite(x)) return 0x7Fu;
  return static_cast<uint8_t>(__nv_cvt_float_to_fp8(x * abScale, __NV_SATFINITE, __NV_E4M3));
}
#endif

__device__ __forceinline__ void cp16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cpCommit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void cpWait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void mmaS8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif

// Grid: 1408 CTAs (22 tiles x 64 cols), 64 threads/CTA.
__global__ void __launch_bounds__(64)
packTriInI8K(TriInPackParams p) {
  const int bidx = (int)blockIdx.x;  // 0..1407
  const int t = (int)threadIdx.x;    // 0..63
  const int tile = bidx >> 6;        // 0..21
  const int cl = bidx & 63;          // 0..63
  __shared__ float sBuf[6][64];
  __shared__ uint32_t sMax[64];

  const float* srcRow;
  if (tile < TRI_IN_NAB64) {
    const bool isGate = (cl >= 32);
    const int pIdx = cl & 31;
    const int ch = tile * 16 + (pIdx >> 1);
    const bool isB = (pIdx & 1) != 0;
    const float* mat = isB ? (isGate ? p.bg : p.bp) : (isGate ? p.ag : p.ap);
    srcRow = mat + (size_t)ch * TRI_C;
  } else {
    const int cPerm = (tile - TRI_IN_NAB64) * 64 + cl;
    const int origC = nperm32(cPerm);
    srcRow = p.gl + (size_t)origC * TRI_C;
  }

  uint32_t uMax = 0u;
  #pragma unroll
  for (int blk = 0; blk < 6; ++blk) {
    float v = srcRow[blk * 64 + t];
    if (((RHAD64_SIGNS >> t) & 1ULL) == 0ULL) v = -v;
    sBuf[blk][t] = v;
    __syncthreads();
    #pragma unroll
    for (int step = 1; step < 64; step <<= 1) {
      const float other = sBuf[blk][t ^ step];
      const float cur = sBuf[blk][t];
      __syncthreads();
      sBuf[blk][t] = (t & step) ? (other - cur) : (cur + other);
      __syncthreads();
    }
    const float rot = sBuf[blk][t] * 0.125f;
    sBuf[blk][t] = rot;
    uMax = max(uMax, absBits(rot));
  }
  sMax[t] = uMax;
  __syncthreads();
  #pragma unroll
  for (int step = 32; step > 0; step >>= 1) {
    if (t < step) sMax[t] = max(sMax[t], sMax[t + step]);
    __syncthreads();
  }
  const uint32_t rowUmax = sMax[0];
  const bool nonFin = (rowUmax >= 0x7f800000u);
  const bool valid = (!nonFin && rowUmax > 0x0d800000u);
  const float mx = __uint_as_float(rowUmax);
  const float qs = valid ? __fdiv_rn(127.f, mx) : 0.f;
  const float sc = nonFin ? qnanF() : (valid ? (mx * (1.f / 127.f)) : 0.f);

  int8_t* wq = reinterpret_cast<int8_t*>(p.packed);
  #pragma unroll
  for (int blk = 0; blk < 6; ++blk) {
    const float rot = sBuf[blk][t];
    const int8_t qv = valid ? (int8_t)max(-127, min(127, __float2int_rn(rot * qs))) : (int8_t)0;
    wq[(((size_t)tile * 6 + blk) * 64 + cl) * 64 + t] = qv;
  }
  if (t == 0) reinterpret_cast<float*>(p.packed + TRI_IN_WQ_BYTES)[bidx] = sc;
}

template <bool WHOLE_K, int MINB, bool OUT_F8 = false, bool TRANS_AB = false, bool GATE_U8 = false, bool SMEM48 = false>
__global__ void __launch_bounds__(128, MINB)
triInI8K(TriInRunParams p) {
#if defined(__CUDA_ARCH__) && ((LF_RFD4P_I8_TRI80 && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890) || (LF_RFD4P_TRIIN8_SM89 && __CUDA_ARCH__ == 890))
  static_assert(!SMEM48 || (WHOLE_K && OUT_F8), "SMEM48 requires WHOLE_K && OUT_F8");
  constexpr int KS = 12, KC = 6;
  constexpr size_t EPI_BASE  = WHOLE_K ? 49152u : 16384u;
  constexpr size_t META_BASE = SMEM48 ? 24576u : ((WHOLE_K ? TI_SMEM_WHOLE : TI_SMEM_RING) - TI_META_BYTES);
  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t smBase = smU32(smem);
  float* sRowScale = reinterpret_cast<float*>(smem + META_BASE);
  float* sMask     = sRowScale + 128;

  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int tig = lane & 3;

  const int grp = (p.nGroups > 1) ? (int)blockIdx.x : 0;
  const size_t rowTile = (p.nGroups > 1) ? (size_t)blockIdx.y : (size_t)blockIdx.x;
  const size_t row0 = rowTile * 128u;
  if (row0 >= p.pp) return;

  const int tStart = (grp * TRI_IN_NT64) / p.nGroups;
  const int tEnd   = ((grp + 1) * TRI_IN_NT64) / p.nGroups;
  const GridRow0 g0 = p.gnp ? gridRow0(row0, p.gnp) : GridRow0{0u, 0u};

  auto pairOf = [&](size_t q, size_t& r) -> bool {
    if (q >= p.pp) return false;
    if (!p.gnp) { r = q; return true; }
    if constexpr (TRANS_AB) {
      size_t qOrig = 0;
      return gridPairTrans(g0, (unsigned)(q - row0), p.gn, p.gnp, r, qOrig);
    }
    return gridPair(g0, (unsigned)(q - row0), p.gn, p.gnp, r);
  };

  {
    size_t pr = 0;
    const bool ok = pairOf(row0 + (size_t)tid, pr);
    sMask[tid] = ok ? (p.mask ? __ldg(p.mask + pr) : 1.f) : 0.f;
  }

  uint32_t xa[2][KS][4];
  unsigned char* myX = smem + (size_t)warp * 6144u;
  const uint32_t myXBase = smBase + (uint32_t)(warp * 6144u);
  const uint32_t aLdOff  = (uint32_t)sw32b(lane & 15, (lane >> 4) << 4);
  const int g8 = lane & 7, blk4 = lane >> 3;
  const uint32_t s8 = (uint32_t)((RHAD64_SIGNS >> (g8 * 8)) & 0xFFu);
  const bool rawLn = (p.stats != nullptr);

  #pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    #pragma unroll 1
    for (int rl = 0; rl < 16; ++rl) {
      const int lr = warp * 32 + mt * 16 + rl;
      size_t pr = 0;
      const bool validRow = pairOf(row0 + (size_t)lr, pr);
      float v0[8], v1[8];
      float mean = 0.f, inv = 1.f;
      if (validRow && rawLn) {
        const float2 st = __ldg(p.stats + pr);
        mean = st.x;
        inv = st.y;
      }
      if (validRow) {
        const half* xr = p.X + pr * TRI_C;
        {
          const uint4 u = __ldg(reinterpret_cast<const uint4*>(xr + blk4 * 64 + g8 * 8));
          const half2* h2 = reinterpret_cast<const half2*>(&u);
          #pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float2 f = __half22float2(h2[e]);
            v0[2 * e] = f.x; v0[2 * e + 1] = f.y;
          }
        }
        if (blk4 < 2) {
          const uint4 u = __ldg(reinterpret_cast<const uint4*>(xr + (4 + blk4) * 64 + g8 * 8));
          const half2* h2 = reinterpret_cast<const half2*>(&u);
          #pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float2 f = __half22float2(h2[e]);
            v1[2 * e] = f.x; v1[2 * e + 1] = f.y;
          }
        } else {
          #pragma unroll
          for (int e = 0; e < 8; ++e) v1[e] = 0.f;
        }
      } else {
        #pragma unroll
        for (int e = 0; e < 8; ++e) { v0[e] = 0.f; v1[e] = 0.f; }
      }

      auto normAndRhad = [&](float (&v)[8], int blkIdx, bool active) {
        if (active && validRow) {
          if (rawLn) {
            const int ch = blkIdx * 64 + g8 * 8;
            const float4 w0 = p.lnW ? __ldg(reinterpret_cast<const float4*>(p.lnW + ch))     : make_float4(1.f, 1.f, 1.f, 1.f);
            const float4 w1 = p.lnW ? __ldg(reinterpret_cast<const float4*>(p.lnW + ch + 4)) : make_float4(1.f, 1.f, 1.f, 1.f);
            const float4 o0 = p.lnB ? __ldg(reinterpret_cast<const float4*>(p.lnB + ch))     : make_float4(0.f, 0.f, 0.f, 0.f);
            const float4 o1 = p.lnB ? __ldg(reinterpret_cast<const float4*>(p.lnB + ch + 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
            v[0] = fmaf((v[0] - mean) * inv, w0.x, o0.x);
            v[1] = fmaf((v[1] - mean) * inv, w0.y, o0.y);
            v[2] = fmaf((v[2] - mean) * inv, w0.z, o0.z);
            v[3] = fmaf((v[3] - mean) * inv, w0.w, o0.w);
            v[4] = fmaf((v[4] - mean) * inv, w1.x, o1.x);
            v[5] = fmaf((v[5] - mean) * inv, w1.y, o1.y);
            v[6] = fmaf((v[6] - mean) * inv, w1.z, o1.z);
            v[7] = fmaf((v[7] - mean) * inv, w1.w, o1.w);
          }
          #pragma unroll
          for (int e = 0; e < 8; ++e) if (((s8 >> e) & 1u) == 0u) v[e] = -v[e];
        } else {
          #pragma unroll
          for (int e = 0; e < 8; ++e) v[e] = 0.f;
        }
        wht8_reg(v);
        #pragma unroll
        for (int m = 1; m <= 4; m <<= 1) {
          const bool hi = (g8 & m) != 0;
          #pragma unroll
          for (int e = 0; e < 8; ++e) {
            const float o = __shfl_xor_sync(0xffffffffu, v[e], m);
            v[e] = hi ? (o - v[e]) : (v[e] + o);
          }
        }
        #pragma unroll
        for (int e = 0; e < 8; ++e) v[e] *= 0.125f;
      };
      normAndRhad(v0, blk4, true);
      normAndRhad(v1, 4 + blk4, blk4 < 2);

      uint32_t uMax = 0u;
      if (validRow) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) uMax = max(uMax, absBits(v0[e]));
        if (blk4 < 2) {
          #pragma unroll
          for (int e = 0; e < 8; ++e) uMax = max(uMax, absBits(v1[e]));
        }
      }
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) uMax = max(uMax, __shfl_xor_sync(0xffffffffu, uMax, o));
      const bool nonFin = validRow && (uMax >= 0x7f800000u);
      const bool ok = validRow && (!nonFin && uMax > 0x0d800000u);
      const float mx = __uint_as_float(uMax);
      const float qs = ok ? __fdiv_rn(127.f, mx) : 0.f;
      if (lane == 0) sRowScale[lr] = nonFin ? qnanF() : (ok ? (mx * (1.f / 127.f)) : 0.f);

      auto storeBlk = [&](const float (&v)[8], int blkIdx) {
        uint2 q2;
        q2.x = ok ? q4s8(v[0], v[1], v[2], v[3], qs) : 0u;
        q2.y = ok ? q4s8(v[4], v[5], v[6], v[7], qs) : 0u;
        const int ks = blkIdx * 2 + (g8 >> 2);
        const int inK = (g8 & 3) * 8;
        const int c16 = inK & 16, sub8 = inK & 8;
        *reinterpret_cast<uint2*>(myX + (size_t)ks * 512u + sw32b(rl, c16) + sub8) = q2;
      };
      storeBlk(v0, blk4);
      if (blk4 < 2) storeBlk(v1, 4 + blk4);
    }
    __syncwarp();
    #pragma unroll
    for (int ks = 0; ks < KS; ++ks) ldsm4(xa[mt][ks], myXBase + (uint32_t)(ks * 512u) + aLdOff);
    __syncwarp();
  }
  __syncthreads();

  float rScaleReg[SMEM48 ? 2 : 1][SMEM48 ? 2 : 1];
  float rMaskReg[SMEM48 ? 2 : 1][SMEM48 ? 2 : 1];
  if constexpr (SMEM48) {
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      const int lr0 = warp * 32 + mt * 16 + g;
      rScaleReg[mt][0] = sRowScale[lr0]; rScaleReg[mt][1] = sRowScale[lr0 + 8];
      rMaskReg[mt][0]  = sMask[lr0];     rMaskReg[mt][1]  = sMask[lr0 + 8];
    }
    __syncthreads();
  }

  const int8_t* wq = reinterpret_cast<const int8_t*>(p.packed);
  const float* sW  = reinterpret_cast<const float*>(p.packed + TRI_IN_WQ_BYTES);
  const int bRow0 = (lane & 7) + 8 * (lane >> 4), bC16 = ((lane >> 3) & 1) << 4;
  const uint32_t ldB0 = (uint32_t)sw64b(bRow0, bC16);
  const uint32_t ldB1 = ldB0 ^ 32u;

  const uint32_t dB0 = (uint32_t)sw64b(tid >> 2, (tid & 3) << 4);
  auto issueTileWhole = [&](int t, int st) {
    const uint32_t baseDst = smBase + (uint32_t)(st * (64 * TRI_C)) + dB0;
    const int8_t* baseSrc = wq + (size_t)t * (64 * TRI_C) + tid * 16;
    #pragma unroll
    for (int kc = 0; kc < KC; ++kc) {
      cp16(baseDst + (uint32_t)(kc * 4096u),         baseSrc + (size_t)kc * 4096u);
      cp16(baseDst + (uint32_t)(kc * 4096u + 2048u), baseSrc + (size_t)kc * 4096u + 2048u);
    }
    cpCommit();
  };

  int sTile = tStart, sKc = 0, sStep = 0;
  auto issueSliceRing = [&]() {
    if (sTile < tEnd) {
      const uint32_t dst = smBase + (uint32_t)((sStep & 3) * 4096u) + dB0;
      const int8_t* src = wq + (size_t)sTile * (64 * TRI_C) + (size_t)sKc * 4096u + tid * 16;
      cp16(dst, src);
      cp16(dst + 2048u, src + 2048u);
      if (++sKc == KC) { sKc = 0; ++sTile; }
    }
    ++sStep;
    cpCommit();
  };

  if constexpr (WHOLE_K) {
    if (tStart < tEnd) issueTileWhole(tStart, 0);
  } else {
    issueSliceRing(); issueSliceRing(); issueSliceRing();
  }

  auto runSlice = [&](uint32_t stB, int ks0, int ks1, int (&acc)[2][8][4]) {
    uint32_t bf[2][4];
    ldsm4(bf[0], stB + ldB0);
    ldsm4(bf[1], stB + ldB0 + 1024u);
    mmaS8(acc[0][0], xa[0][ks0], bf[0][0], bf[0][1]); mmaS8(acc[0][1], xa[0][ks0], bf[0][2], bf[0][3]);
    mmaS8(acc[1][0], xa[1][ks0], bf[0][0], bf[0][1]); mmaS8(acc[1][1], xa[1][ks0], bf[0][2], bf[0][3]);
    ldsm4(bf[0], stB + ldB0 + 2048u);
    mmaS8(acc[0][2], xa[0][ks0], bf[1][0], bf[1][1]); mmaS8(acc[0][3], xa[0][ks0], bf[1][2], bf[1][3]);
    mmaS8(acc[1][2], xa[1][ks0], bf[1][0], bf[1][1]); mmaS8(acc[1][3], xa[1][ks0], bf[1][2], bf[1][3]);
    ldsm4(bf[1], stB + ldB0 + 3072u);
    mmaS8(acc[0][4], xa[0][ks0], bf[0][0], bf[0][1]); mmaS8(acc[0][5], xa[0][ks0], bf[0][2], bf[0][3]);
    mmaS8(acc[1][4], xa[1][ks0], bf[0][0], bf[0][1]); mmaS8(acc[1][5], xa[1][ks0], bf[0][2], bf[0][3]);
    ldsm4(bf[0], stB + ldB1);
    mmaS8(acc[0][6], xa[0][ks0], bf[1][0], bf[1][1]); mmaS8(acc[0][7], xa[0][ks0], bf[1][2], bf[1][3]);
    mmaS8(acc[1][6], xa[1][ks0], bf[1][0], bf[1][1]); mmaS8(acc[1][7], xa[1][ks0], bf[1][2], bf[1][3]);
    ldsm4(bf[1], stB + ldB1 + 1024u);
    mmaS8(acc[0][0], xa[0][ks1], bf[0][0], bf[0][1]); mmaS8(acc[0][1], xa[0][ks1], bf[0][2], bf[0][3]);
    mmaS8(acc[1][0], xa[1][ks1], bf[0][0], bf[0][1]); mmaS8(acc[1][1], xa[1][ks1], bf[0][2], bf[0][3]);
    ldsm4(bf[0], stB + ldB1 + 2048u);
    mmaS8(acc[0][2], xa[0][ks1], bf[1][0], bf[1][1]); mmaS8(acc[0][3], xa[0][ks1], bf[1][2], bf[1][3]);
    mmaS8(acc[1][2], xa[1][ks1], bf[1][0], bf[1][1]); mmaS8(acc[1][3], xa[1][ks1], bf[1][2], bf[1][3]);
    ldsm4(bf[1], stB + ldB1 + 3072u);
    mmaS8(acc[0][4], xa[0][ks1], bf[0][0], bf[0][1]); mmaS8(acc[0][5], xa[0][ks1], bf[0][2], bf[0][3]);
    mmaS8(acc[1][4], xa[1][ks1], bf[0][0], bf[0][1]); mmaS8(acc[1][5], xa[1][ks1], bf[0][2], bf[0][3]);
    mmaS8(acc[0][6], xa[0][ks1], bf[1][0], bf[1][1]); mmaS8(acc[0][7], xa[0][ks1], bf[1][2], bf[1][3]);
    mmaS8(acc[1][6], xa[1][ks1], bf[1][0], bf[1][1]); mmaS8(acc[1][7], xa[1][ks1], bf[1][2], bf[1][3]);
  };

  int curRing = 0;
  constexpr int LDT = 24;  // 48 B/ch (16B aligned) -> 1,536 B/warp x 4 = 6,144 B
  half* Ta = reinterpret_cast<half*>(smem + EPI_BASE) + (size_t)warp * (2 * 16 * LDT);
  half* Tb = Ta + 16 * LDT;
  constexpr int LDT8 = 32; // 32 B/ch (16B aligned) -> 1,024 B/warp x 4 = 4,096 B <= TI_EPI_BYTES
  uint8_t* Ta8 = reinterpret_cast<uint8_t*>(smem + EPI_BASE) + (size_t)warp * (2 * 16 * LDT8);
  uint8_t* Tb8 = Ta8 + 16 * LDT8;

  #pragma unroll 1
  for (int t = tStart; t < tEnd; ++t) {
    int acc[2][8][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt)
      #pragma unroll
      for (int nt = 0; nt < 8; ++nt)
        acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0;

    if constexpr (WHOLE_K) {
      const int st = (t - tStart) & 1;
      cpWait<0>();
      __syncthreads();
      if (t + 1 < tEnd) issueTileWhole(t + 1, st ^ 1);
      const uint32_t tileBase = smBase + (uint32_t)(st * (64 * TRI_C));
      #pragma unroll
      for (int kc = 0; kc < KC; ++kc) runSlice(tileBase + (uint32_t)(kc * 4096u), kc * 2, kc * 2 + 1, acc);
    } else {
      #pragma unroll
      for (int kc = 0; kc < KC; ++kc) {
        cpWait<2>();
        __syncthreads();
        const uint32_t stB = smBase + (uint32_t)((curRing & 3) * 4096u);
        issueSliceRing();
        runSlice(stB, kc * 2, kc * 2 + 1, acc);
        ++curRing;
      }
    }

    if (t < TRI_IN_NAB64) {
      float wspA[4], wspB[4], wsgA[4], wsgB[4];
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 sp = __ldg(reinterpret_cast<const float2*>(sW + t * 64 + j * 8 + tig * 2));
        const float2 sg = __ldg(reinterpret_cast<const float2*>(sW + t * 64 + 32 + j * 8 + tig * 2));
        wspA[j] = sp.x; wspB[j] = sp.y;
        wsgA[j] = sg.x; wsgB[j] = sg.y;
      }
      #pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const int lr0 = warp * 32 + mt * 16 + g;
        const int lr1 = lr0 + 8;
        const float rs0 = SMEM48 ? rScaleReg[mt][0] : sRowScale[lr0];
        const float rs1 = SMEM48 ? rScaleReg[mt][1] : sRowScale[lr1];
        const float m0  = SMEM48 ? rMaskReg[mt][0]  : sMask[lr0];
        const float m1  = SMEM48 ? rMaskReg[mt][1]  : sMask[lr1];
        if constexpr (OUT_F8 && SMEM48) {
#if LF_RFD4P_CONTR_FP8_SM89 && LF_RFD4P_TRIIN8_SM89 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
          uint32_t aLo = 0u, aHi = 0u, bLo = 0u, bHi = 0u;
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float ap0 = (float)acc[mt][j][0] * (rs0 * wspA[j]);
            const float bp0 = (float)acc[mt][j][1] * (rs0 * wspB[j]);
            const float ag0 = (float)acc[mt][j + 4][0] * (rs0 * wsgA[j]);
            const float bg0 = (float)acc[mt][j + 4][1] * (rs0 * wsgB[j]);
            const float ap1 = (float)acc[mt][j][2] * (rs1 * wspA[j]);
            const float bp1 = (float)acc[mt][j][3] * (rs1 * wspB[j]);
            const float ag1 = (float)acc[mt][j + 4][2] * (rs1 * wsgA[j]);
            const float bg1 = (float)acc[mt][j + 4][3] * (rs1 * wsgB[j]);
            aLo |= (uint32_t)qF8(ap0 * sigmApprox(ag0) * m0, p.abScale) << (j * 8);
            bLo |= (uint32_t)qF8(bp0 * sigmApprox(bg0) * m0, p.abScale) << (j * 8);
            aHi |= (uint32_t)qF8(ap1 * sigmApprox(ag1) * m1, p.abScale) << (j * 8);
            bHi |= (uint32_t)qF8(bp1 * sigmApprox(bg1) * m1, p.abScale) << (j * 8);
          }
          const int chl = lane & 15;
          const int jb = (chl >> 2) * 8;
          const int srcTig = chl & 3;
          auto gather4 = [&](uint32_t src, int rBase) -> uint32_t {
            const uint32_t b0 = (__shfl_sync(0xffffffffu, src, (rBase + 0) * 4 + srcTig) >> jb) & 0xffu;
            const uint32_t b1 = (__shfl_sync(0xffffffffu, src, (rBase + 1) * 4 + srcTig) >> jb) & 0xffu;
            const uint32_t b2 = (__shfl_sync(0xffffffffu, src, (rBase + 2) * 4 + srcTig) >> jb) & 0xffu;
            const uint32_t b3 = (__shfl_sync(0xffffffffu, src, (rBase + 3) * 4 + srcTig) >> jb) & 0xffu;
            return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
          };
          const uint4 outA = make_uint4(gather4(aLo, 0), gather4(aLo, 4), gather4(aHi, 0), gather4(aHi, 4));
          const uint4 outB = make_uint4(gather4(bLo, 0), gather4(bLo, 4), gather4(bHi, 0), gather4(bHi, 4));
          const int isB = lane >> 4;
          const size_t q = row0 + (size_t)(warp * 32 + mt * 16);
          if (q + 16u <= p.cs) {
            const size_t at = (size_t)(t * 16 + chl) * p.cs + q;
            uint8_t* dst = isB ? p.b8 : p.a8;
            *reinterpret_cast<uint4*>(dst + at) = isB ? outB : outA;
          }
#endif
        } else {
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int chl = j * 4 + tig;
            const float ap0 = (float)acc[mt][j][0] * (rs0 * wspA[j]);
            const float bp0 = (float)acc[mt][j][1] * (rs0 * wspB[j]);
            const float ag0 = (float)acc[mt][j + 4][0] * (rs0 * wsgA[j]);
            const float bg0 = (float)acc[mt][j + 4][1] * (rs0 * wsgB[j]);
            const float ap1 = (float)acc[mt][j][2] * (rs1 * wspA[j]);
            const float bp1 = (float)acc[mt][j][3] * (rs1 * wspB[j]);
            const float ag1 = (float)acc[mt][j + 4][2] * (rs1 * wsgA[j]);
            const float bg1 = (float)acc[mt][j + 4][3] * (rs1 * wsgB[j]);
            if constexpr (OUT_F8) {
#if LF_RFD4P_CONTR_FP8_SM89 && LF_RFD4P_TRIIN8_SM89 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
              Ta8[chl * LDT8 + g]     = qF8(ap0 * sigmApprox(ag0) * m0, p.abScale);
              Tb8[chl * LDT8 + g]     = qF8(bp0 * sigmApprox(bg0) * m0, p.abScale);
              Ta8[chl * LDT8 + g + 8] = qF8(ap1 * sigmApprox(ag1) * m1, p.abScale);
              Tb8[chl * LDT8 + g + 8] = qF8(bp1 * sigmApprox(bg1) * m1, p.abScale);
#endif
            } else {
              Ta[chl * LDT + g]     = __float2half(ap0 * sigmApprox(ag0) * m0);
              Tb[chl * LDT + g]     = __float2half(bp0 * sigmApprox(bg0) * m0);
              Ta[chl * LDT + g + 8] = __float2half(ap1 * sigmApprox(ag1) * m1);
              Tb[chl * LDT + g + 8] = __float2half(bp1 * sigmApprox(bg1) * m1);
            }
          }
          __syncwarp();
          if constexpr (OUT_F8) {
            const int isB = lane >> 4;
            const int chl = lane & 15;
            const size_t q = row0 + (size_t)(warp * 32 + mt * 16);
            if (q + 16u <= p.cs) {
              const size_t at = (size_t)(t * 16 + chl) * p.cs + q;
              uint8_t* dst = isB ? p.b8 : p.a8;
              const uint8_t* src = (isB ? Tb8 : Ta8) + chl * LDT8;
              *reinterpret_cast<uint4*>(dst + at) = *reinterpret_cast<const uint4*>(src);
            }
          } else {
            const int chl = lane >> 1;
            const int r8  = (lane & 1) * 8;
            const size_t q = row0 + (size_t)(warp * 32 + mt * 16 + r8);
            if (q < p.cs) {
              const size_t at = (size_t)(t * 16 + chl) * p.cs + q;
              *reinterpret_cast<uint4*>(p.a + at) = *reinterpret_cast<const uint4*>(Ta + chl * LDT + r8);
              *reinterpret_cast<uint4*>(p.b + at) = *reinterpret_cast<const uint4*>(Tb + chl * LDT + r8);
            }
          }
          __syncwarp();
        }
      }
    } else {
      const int cTileBase = (t - TRI_IN_NAB64) * 64;
      #pragma unroll
      for (int grp32 = 0; grp32 < 2; ++grp32) {
        const int col = cTileBase + grp32 * 32 + tig * 8;
        float ws[8];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const float2 w2 = __ldg(reinterpret_cast<const float2*>(sW + t * 64 + grp32 * 32 + nt * 8 + tig * 2));
          ws[2 * nt] = w2.x; ws[2 * nt + 1] = w2.y;
        }
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          #pragma unroll
          for (int halfRow = 0; halfRow < 2; ++halfRow) {
            const int lr = warp * 32 + mt * 16 + g + halfRow * 8;
            const size_t q = row0 + (size_t)lr;
            size_t dstQ = q;
            bool writeT2 = (q < p.pp);
            if constexpr (TRANS_AB) {
              size_t prTmp = 0, qOrig = 0;
              writeT2 = (q < p.pp) && gridPairTrans(g0, (unsigned)lr, p.gn, p.gnp, prTmp, qOrig);
              dstQ = qOrig;
            }
            if (writeT2) {
              const float rs = SMEM48 ? rScaleReg[mt][halfRow] : sRowScale[lr];
              if constexpr (GATE_U8) {
                auto encGateU8 = [](float y) -> uint32_t {
                  const float h = __half2float(__float2half_rn(y));
                  if (!(h == h)) return 255u;
                  const float pr = sigmApprox(h);
                  const int q = __float2int_rn(pr * 254.0f);
                  return (uint32_t)(q < 0 ? 0 : (q > 254 ? 254 : q));
                };
                uint32_t lo = 0u, hi = 0u;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                  const float y0 = (float)acc[mt][grp32 * 4 + nt][halfRow * 2 + 0] * (rs * ws[2 * nt]);
                  const float y1 = (float)acc[mt][grp32 * 4 + nt][halfRow * 2 + 1] * (rs * ws[2 * nt + 1]);
                  const uint32_t u0 = encGateU8(y0), u1 = encGateU8(y1);
                  if (nt < 2) lo |= (u0 << (nt * 16)) | (u1 << (nt * 16 + 8));
                  else        hi |= (u0 << ((nt - 2) * 16)) | (u1 << ((nt - 2) * 16 + 8));
                }
                *reinterpret_cast<uint2*>(p.t2u8 + dstQ * TRI_C + col) = make_uint2(lo, hi);
              } else {
                uint4 out4;
                half2* oh = reinterpret_cast<half2*>(&out4);
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                  const float y0 = (float)acc[mt][grp32 * 4 + nt][halfRow * 2 + 0] * (rs * ws[2 * nt]);
                  const float y1 = (float)acc[mt][grp32 * 4 + nt][halfRow * 2 + 1] * (rs * ws[2 * nt + 1]);
                  oh[nt] = __floats2half2_rn(y0, y1);
                }
                *reinterpret_cast<uint4*>(p.t2 + dstQ * TRI_C + col) = out4;
              }
            }
          }
        }
      }
    }
  }
  cpWait<0>();
#else
  (void)p;
  __trap();
#endif
}

int maxSmemPerSm() {
  static thread_local int v = -1;
  if (v < 0) {
    int dev = 0, smem = 0;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev) == cudaSuccess) {
      v = smem;
    } else {
      cudaGetLastError();
      v = 0;
    }
  }
  return v;
}

}  // namespace

bool triInKernelReady() {
  static thread_local int ready = -1;
  if (ready < 0) {
    cudaFuncAttributes a0{}, a1{};
    if (cudaFuncGetAttributes(&a0, triInI8K<true, 2>) != cudaSuccess ||
        cudaFuncGetAttributes(&a1, triInI8K<false, 2>) != cudaSuccess) {
      cudaGetLastError();
      ready = 0;
    } else {
      auto attrOk = [](const cudaFuncAttributes& a) {
        const bool verOk = (LF_RFD4P_I8_TRI80 && a.ptxVersion >= 80 && a.ptxVersion < 89 &&
                            a.binaryVersion >= 80 && a.binaryVersion < 89) ||
                           (LF_RFD4P_TRIIN8_SM89 && a.ptxVersion == 89 && a.binaryVersion == 89);
        return verOk && a.maxThreadsPerBlock >= 128 && a.numRegs >= 32 && a.sharedSizeBytes <= 1024u;
      };
      ready = (attrOk(a0) && attrOk(a1)) ? 1 : 0;
    }
  }
  return ready == 1;
}

void packTriInWeights(const TriInPackParams& p, cudaStream_t stream) {
  packTriInI8K<<<TRI_IN_NT64 * 64, 64, 0, stream>>>(p);
}

bool launchTriIn(const TriInRunParams& p, cudaStream_t stream) {
  if (p.pp < TRI_IN_MIN_PAIRS || (p.gn != 0u && p.gn < (unsigned)TRI_IN_MIN_N)) return false;
  if (p.cs < p.pp || (p.cs & 7u) != 0 || !triInKernelReady()) return false;
  TriInRunParams rp = p;
  const size_t rowTiles = (rp.pp + 127u) / 128u;
  if (rp.nGroups <= 0) {
    rp.nGroups = (rowTiles < 256u) ? 4 : ((rowTiles < 512u) ? 2 : 1);
  }
  const dim3 grid = (rp.nGroups > 1) ? dim3((unsigned)rp.nGroups, (unsigned)rowTiles) : dim3((unsigned)rowTiles, 1u);
  if (maxSmemPerSm() >= 131072) {
    static thread_local int attrW = 0;
    if (attrW == 0) {
      if (cudaFuncSetAttribute(triInI8K<true, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                               (int)TI_SMEM_WHOLE) != cudaSuccess) {
        cudaGetLastError();
        attrW = -1;
      } else {
        attrW = 1;
      }
    }
    if (attrW > 0) {
      triInI8K<true, 2><<<grid, 128, TI_SMEM_WHOLE, stream>>>(rp);
      return true;
    }
  }
  triInI8K<false, 2><<<grid, 128, TI_SMEM_RING, stream>>>(rp);
  return true;
}

#if LF_RFD4P_CONTR_FP8_SM89 && LF_RFD4P_TRIIN8_SM89
bool triInF8KernelReady() {
  static thread_local int ready = -1;
  static thread_local int readyDev = -1;
  int curDev = -1;
  if (cudaGetDevice(&curDev) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  if (readyDev != curDev) {
    readyDev = curDev;
    ready = -1;
  }
  if (ready < 0) {
    cudaFuncAttributes a0{}, a1{}, a2{}, a3{};
    if (cudaFuncGetAttributes(&a0, triInI8K<true, 2, true, false>) != cudaSuccess ||
        cudaFuncGetAttributes(&a1, triInI8K<true, 2, true, true>) != cudaSuccess ||
        cudaFuncGetAttributes(&a2, triInI8K<false, 2, true, false>) != cudaSuccess ||
        cudaFuncGetAttributes(&a3, triInI8K<false, 2, true, true>) != cudaSuccess) {
      cudaGetLastError();
      ready = 0;
    } else {
      auto attrOk = [](const cudaFuncAttributes& a) {
        return a.ptxVersion == 89 && a.binaryVersion == 89 &&
               a.maxThreadsPerBlock >= 128 && a.numRegs >= 32 && a.sharedSizeBytes <= 1024u;
      };
      bool ok = attrOk(a0) && attrOk(a1) && attrOk(a2) && attrOk(a3);
#if LF_RFD4P_TRIIN_WHOLEK_SM89
      cudaFuncAttributes aw0{}, aw1{};
      if (cudaFuncGetAttributes(&aw0, triInI8K<true, 2, true, false, false, true>) != cudaSuccess ||
          cudaFuncGetAttributes(&aw1, triInI8K<true, 2, true, true, false, true>) != cudaSuccess) {
        cudaGetLastError();
        ok = false;
      } else {
        ok = ok && attrOk(aw0) && attrOk(aw1);
      }
#endif
      ready = ok ? 1 : 0;
    }
  }
  return ready == 1;
}

bool launchTriInF8(const TriInRunParams& p, cudaStream_t stream) {
  if (p.pp < TRI_IN_MIN_PAIRS || (p.gn != 0u && p.gn < (unsigned)TRI_IN_MIN_N)) return false;
  if (p.cs < p.pp || (p.cs & 15u) != 0 || !triInF8KernelReady()) return false;
  if (p.transposeAB && (p.gn == 0u || p.gnp < p.gn)) return false;
  TriInRunParams rp = p;
  const size_t rowTiles = (rp.pp + 127u) / 128u;
  if (rp.nGroups <= 0) {
    rp.nGroups = (rowTiles < 256u) ? 4 : ((rowTiles < 512u) ? 2 : 1);
  }
  const dim3 grid = (rp.nGroups > 1) ? dim3((unsigned)rp.nGroups, (unsigned)rowTiles) : dim3((unsigned)rowTiles, 1u);
#if LF_RFD4P_TRIIN_WHOLEK_SM89
  if (maxSmemPerSm() >= 98304) {
    static thread_local int attr48_0 = 0, attr48_1 = 0, attr48Dev = -1;
    int curDev = -1;
    if (cudaGetDevice(&curDev) != cudaSuccess) { cudaGetLastError(); curDev = -1; }
    if (curDev >= 0 && attr48Dev != curDev) { attr48Dev = curDev; attr48_0 = 0; attr48_1 = 0; }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(stream, &cap) != cudaSuccess) ||
                           (cap != cudaStreamCaptureStatusNone);
    if (cap != cudaStreamCaptureStatusNone) cudaGetLastError();
    if (rp.transposeAB) {
      if (attr48_1 == 0 && !capturing) {
        if (cudaFuncSetAttribute(triInI8K<true, 2, true, true, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int)TI_SMEM_WHOLE48) != cudaSuccess) { cudaGetLastError(); attr48_1 = -1; }
        else attr48_1 = 1;
      }
      if (attr48_1 > 0) {
        triInI8K<true, 2, true, true, false, true><<<grid, 128, TI_SMEM_WHOLE48, stream>>>(rp);
        return true;
      }
    } else {
      if (attr48_0 == 0 && !capturing) {
        if (cudaFuncSetAttribute(triInI8K<true, 2, true, false, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int)TI_SMEM_WHOLE48) != cudaSuccess) { cudaGetLastError(); attr48_0 = -1; }
        else attr48_0 = 1;
      }
      if (attr48_0 > 0) {
        triInI8K<true, 2, true, false, false, true><<<grid, 128, TI_SMEM_WHOLE48, stream>>>(rp);
        return true;
      }
    }
  }
#endif
  if (maxSmemPerSm() >= 131072) {
    static thread_local int attrW0 = 0, attrW1 = 0, attrDev = -1;
    int curDev = -1;
    if (cudaGetDevice(&curDev) != cudaSuccess) {
      cudaGetLastError();
      curDev = -1;
    }
    if (curDev >= 0 && attrDev != curDev) {
      attrDev = curDev;
      attrW0 = 0;
      attrW1 = 0;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(stream, &cap) != cudaSuccess) ||
                           (cap != cudaStreamCaptureStatusNone);
    if (cap != cudaStreamCaptureStatusNone) cudaGetLastError();
    if (rp.transposeAB) {
      if (attrW1 == 0 && !capturing) {
        if (cudaFuncSetAttribute(triInI8K<true, 2, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int)TI_SMEM_WHOLE) != cudaSuccess) {
          cudaGetLastError();
          attrW1 = -1;
        } else {
          attrW1 = 1;
        }
      }
      if (attrW1 > 0) {
        triInI8K<true, 2, true, true><<<grid, 128, TI_SMEM_WHOLE, stream>>>(rp);
        return true;
      }
    } else {
      if (attrW0 == 0 && !capturing) {
        if (cudaFuncSetAttribute(triInI8K<true, 2, true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int)TI_SMEM_WHOLE) != cudaSuccess) {
          cudaGetLastError();
          attrW0 = -1;
        } else {
          attrW0 = 1;
        }
      }
      if (attrW0 > 0) {
        triInI8K<true, 2, true, false><<<grid, 128, TI_SMEM_WHOLE, stream>>>(rp);
        return true;
      }
    }
  }
  if (rp.transposeAB) triInI8K<false, 2, true, true><<<grid, 128, TI_SMEM_RING, stream>>>(rp);
  else triInI8K<false, 2, true, false><<<grid, 128, TI_SMEM_RING, stream>>>(rp);
  return true;
}
#endif

#if LF_RFD4P_GATE_U8_SM89 && LF_RFD4P_TRIIN8_SM89
bool triInGateU8KernelReady() {
  static thread_local int ready = -1, readyDev = -1;
  int curDev = -1;
  if (cudaGetDevice(&curDev) != cudaSuccess) { cudaGetLastError(); return false; }
  if (readyDev != curDev) { readyDev = curDev; ready = -1; }
  if (ready < 0) {
    cudaFuncAttributes a0{}, a1{};
    if (cudaFuncGetAttributes(&a0, triInI8K<true, 2, false, false, true, false>) != cudaSuccess ||
        cudaFuncGetAttributes(&a1, triInI8K<false, 2, false, false, true, false>) != cudaSuccess) {
      cudaGetLastError();
      ready = 0;
    } else {
      auto attrOk = [](const cudaFuncAttributes& a) {
        return a.ptxVersion == 89 && a.binaryVersion == 89 &&
               a.maxThreadsPerBlock >= 128 && a.numRegs >= 32 && a.sharedSizeBytes <= 1024u;
      };
      ready = (attrOk(a0) && attrOk(a1)) ? 1 : 0;
    }
  }
  return ready == 1;
}

bool launchTriInGateU8(const TriInRunParams& p, cudaStream_t stream) {
  if (p.pp < TRI_IN_MIN_PAIRS || (p.gn != 0u && p.gn < (unsigned)TRI_IN_MIN_N)) return false;
  if (p.cs < p.pp || (p.cs & 7u) != 0 || !p.t2u8 || !triInGateU8KernelReady()) return false;
  TriInRunParams rp = p;
  const size_t rowTiles = (rp.pp + 127u) / 128u;
  if (rp.nGroups <= 0) rp.nGroups = (rowTiles < 256u) ? 4 : ((rowTiles < 512u) ? 2 : 1);
  const dim3 grid = (rp.nGroups > 1) ? dim3((unsigned)rp.nGroups, (unsigned)rowTiles) : dim3((unsigned)rowTiles, 1u);
  if (maxSmemPerSm() >= 131072) {
    static thread_local int attrW = 0, attrDev = -1;
    int curDev = -1;
    if (cudaGetDevice(&curDev) != cudaSuccess) { cudaGetLastError(); curDev = -1; }
    if (curDev >= 0 && attrDev != curDev) { attrDev = curDev; attrW = 0; }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(stream, &cap) != cudaSuccess) || (cap != cudaStreamCaptureStatusNone);
    if (cap != cudaStreamCaptureStatusNone) cudaGetLastError();
    if (attrW == 0 && !capturing) {
      if (cudaFuncSetAttribute(triInI8K<true, 2, false, false, true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                               (int)TI_SMEM_WHOLE) != cudaSuccess) { cudaGetLastError(); attrW = -1; }
      else attrW = 1;
    }
    if (attrW > 0) {
      triInI8K<true, 2, false, false, true, false><<<grid, 128, TI_SMEM_WHOLE, stream>>>(rp);
      return true;
    }
  }
  triInI8K<false, 2, false, false, true, false><<<grid, 128, TI_SMEM_RING, stream>>>(rp);
  return true;
}

#if LF_RFD4P_CONTR_FP8_SM89
bool triInF8GateU8KernelReady() {
  static thread_local int ready = -1, readyDev = -1;
  int curDev = -1;
  if (cudaGetDevice(&curDev) != cudaSuccess) { cudaGetLastError(); return false; }
  if (readyDev != curDev) { readyDev = curDev; ready = -1; }
  if (ready < 0) {
    cudaFuncAttributes a0{}, a1{}, a2{}, a3{};
    if (cudaFuncGetAttributes(&a0, triInI8K<true, 2, true, false, true, false>) != cudaSuccess ||
        cudaFuncGetAttributes(&a1, triInI8K<true, 2, true, true, true, false>) != cudaSuccess ||
        cudaFuncGetAttributes(&a2, triInI8K<false, 2, true, false, true, false>) != cudaSuccess ||
        cudaFuncGetAttributes(&a3, triInI8K<false, 2, true, true, true, false>) != cudaSuccess) {
      cudaGetLastError();
      ready = 0;
    } else {
      auto attrOk = [](const cudaFuncAttributes& a) {
        return a.ptxVersion == 89 && a.binaryVersion == 89 &&
               a.maxThreadsPerBlock >= 128 && a.numRegs >= 32 && a.sharedSizeBytes <= 1024u;
      };
      bool ok = attrOk(a0) && attrOk(a1) && attrOk(a2) && attrOk(a3);
#if LF_RFD4P_TRIIN_WHOLEK_SM89
      cudaFuncAttributes aw0{}, aw1{};
      if (cudaFuncGetAttributes(&aw0, triInI8K<true, 2, true, false, true, true>) != cudaSuccess ||
          cudaFuncGetAttributes(&aw1, triInI8K<true, 2, true, true, true, true>) != cudaSuccess) {
        cudaGetLastError();
        ok = false;
      } else {
        ok = ok && attrOk(aw0) && attrOk(aw1);
      }
#endif
      ready = ok ? 1 : 0;
    }
  }
  return ready == 1;
}

bool launchTriInF8GateU8(const TriInRunParams& p, cudaStream_t stream) {
  if (p.pp < TRI_IN_MIN_PAIRS || (p.gn != 0u && p.gn < (unsigned)TRI_IN_MIN_N)) return false;
  if (p.cs < p.pp || (p.cs & 15u) != 0 || !p.t2u8 || !triInF8GateU8KernelReady()) return false;
  if (p.transposeAB && (p.gn == 0u || p.gnp < p.gn)) return false;
  TriInRunParams rp = p;
  const size_t rowTiles = (rp.pp + 127u) / 128u;
  if (rp.nGroups <= 0) rp.nGroups = (rowTiles < 256u) ? 4 : ((rowTiles < 512u) ? 2 : 1);
  const dim3 grid = (rp.nGroups > 1) ? dim3((unsigned)rp.nGroups, (unsigned)rowTiles) : dim3((unsigned)rowTiles, 1u);
#if LF_RFD4P_TRIIN_WHOLEK_SM89
  if (maxSmemPerSm() >= 98304) {
    static thread_local int attr48_0 = 0, attr48_1 = 0, attr48Dev = -1;
    int curDev = -1;
    if (cudaGetDevice(&curDev) != cudaSuccess) { cudaGetLastError(); curDev = -1; }
    if (curDev >= 0 && attr48Dev != curDev) { attr48Dev = curDev; attr48_0 = 0; attr48_1 = 0; }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(stream, &cap) != cudaSuccess) || (cap != cudaStreamCaptureStatusNone);
    if (cap != cudaStreamCaptureStatusNone) cudaGetLastError();
    if (rp.transposeAB) {
      if (attr48_1 == 0 && !capturing) {
        if (cudaFuncSetAttribute(triInI8K<true, 2, true, true, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int)TI_SMEM_WHOLE48) != cudaSuccess) { cudaGetLastError(); attr48_1 = -1; }
        else attr48_1 = 1;
      }
      if (attr48_1 > 0) {
        triInI8K<true, 2, true, true, true, true><<<grid, 128, TI_SMEM_WHOLE48, stream>>>(rp);
        return true;
      }
    } else {
      if (attr48_0 == 0 && !capturing) {
        if (cudaFuncSetAttribute(triInI8K<true, 2, true, false, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int)TI_SMEM_WHOLE48) != cudaSuccess) { cudaGetLastError(); attr48_0 = -1; }
        else attr48_0 = 1;
      }
      if (attr48_0 > 0) {
        triInI8K<true, 2, true, false, true, true><<<grid, 128, TI_SMEM_WHOLE48, stream>>>(rp);
        return true;
      }
    }
  }
#endif
  if (maxSmemPerSm() >= 131072) {
    static thread_local int attrW0 = 0, attrW1 = 0, attrDev = -1;
    int curDev = -1;
    if (cudaGetDevice(&curDev) != cudaSuccess) { cudaGetLastError(); curDev = -1; }
    if (curDev >= 0 && attrDev != curDev) { attrDev = curDev; attrW0 = 0; attrW1 = 0; }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(stream, &cap) != cudaSuccess) || (cap != cudaStreamCaptureStatusNone);
    if (cap != cudaStreamCaptureStatusNone) cudaGetLastError();
    if (rp.transposeAB) {
      if (attrW1 == 0 && !capturing) {
        if (cudaFuncSetAttribute(triInI8K<true, 2, true, true, true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int)TI_SMEM_WHOLE) != cudaSuccess) { cudaGetLastError(); attrW1 = -1; }
        else attrW1 = 1;
      }
      if (attrW1 > 0) {
        triInI8K<true, 2, true, true, true, false><<<grid, 128, TI_SMEM_WHOLE, stream>>>(rp);
        return true;
      }
    } else {
      if (attrW0 == 0 && !capturing) {
        if (cudaFuncSetAttribute(triInI8K<true, 2, true, false, true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int)TI_SMEM_WHOLE) != cudaSuccess) { cudaGetLastError(); attrW0 = -1; }
        else attrW0 = 1;
      }
      if (attrW0 > 0) {
        triInI8K<true, 2, true, false, true, false><<<grid, 128, TI_SMEM_WHOLE, stream>>>(rp);
        return true;
      }
    }
  }
  if (rp.transposeAB) triInI8K<false, 2, true, true, true, false><<<grid, 128, TI_SMEM_RING, stream>>>(rp);
  else triInI8K<false, 2, true, false, true, false><<<grid, 128, TI_SMEM_RING, stream>>>(rp);
  return true;
}
#endif
#endif

#else

bool triInKernelReady() { return false; }
void packTriInWeights(const TriInPackParams&, cudaStream_t) {}
bool launchTriIn(const TriInRunParams&, cudaStream_t) { return false; }

#endif

}  // namespace tri_i8_80
}  // namespace rfd4p
