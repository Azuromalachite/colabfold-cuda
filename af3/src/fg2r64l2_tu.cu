// fg2r64l2_tu.cu - GeForce/Workstation Blackwell (sm_120 / sm_121, Ada sm_89-ready) 2-CTA/SM <= 48 KB
// 64-wide pair grid attention (Chai-1 & IntelliFold-2).
// Guarded strictly by #if LF_FG2R64_L2_SM12 (empty TU when 0) and device body guarded by sm_89/sm_120/sm_121
// so 7-arch builds (sm_75,80,89,90a,100a,120,121) stay 100% clean with zero TMA and zero spills.
#include "fg2r64l2.h"
#if LF_FG2R64_L2_SM12
#include <algorithm>
#include <cmath>
#include <type_traits>

namespace fg2r64l2 {
static_assert(A16_SMEM <= 49152 && (size_t)MINB * (A16_SMEM + 1024) <= 101376, "A16 fits 2 CTAs/SM in 100 KB/SM");
static_assert(E8_SMEM <= 49152 && (size_t)MINB * (E8_SMEM + 1024) <= 101376, "E8h fits 2 CTAs/SM in 100 KB/SM");
static_assert((size_t)A16_WARPS * RR * 16 * 128 <= A16_SMEM, "A16 swizzled epilogue fits stages");
static_assert((size_t)E8_WARPS * RR * 16 * 128 <= E8_SMEM, "E8h swizzled epilogue fits stages");

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)
#define FG2R64L2_DEV 1
#else
#define FG2R64L2_DEV 0
#endif
#if FG2R64L2_DEV && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1208)
#define FG2R64L2_E8_DEV 1
#else
#define FG2R64L2_E8_DEV 0
#endif

#if FG2R64L2_DEV
constexpr float LOG2E = 1.4426950408889634f;
constexpr uint32_t ONES_H2 = 0x3C003C00u;

__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ __half2 asH2(uint32_t u) { __half2 h; asm("mov.b32 %0, %1;" : "=r"(*(uint32_t*)&h) : "r"(u)); return h; }
__device__ __forceinline__ uint32_t asU32(__half2 h) { uint32_t u; asm("mov.b32 %0, %1;" : "=r"(u) : "r"(*(const uint32_t*)&h)); return u; }
__device__ __forceinline__ uint32_t pack2(float a, float b) { return asU32(__floats2half2_rn(a, b)); }
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + __expf(-x)); }

__device__ __forceinline__ void cpAsync16(uint32_t dst, const void* src, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cpCommit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpWait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void ldsm4(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void ldsm4t(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void mma16816h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma16816_lsum(float& d0, float& d2, const uint32_t* a, uint32_t b0, uint32_t b1) {
  float d[2];
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,0f00000000,%2,0f00000000};\n"
               : "+f"(d0), "=f"(d[0]), "+f"(d2), "=f"(d[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  asm volatile("" :: "f"(d[0]), "f"(d[1]));
}
#if FG2R64L2_E8_DEV
// Exact bitwise half2 pre-saturation flag for E4M3 (448.0h = 0x5F00): sets bit 15/31 iff |x| > 448.0 or Inf/NaN.
// Max half 0x7FFF + 0x20FF = 0xA0FE < 0x10000 so low half never carries into high half.
__device__ __forceinline__ uint32_t h2Over448(uint32_t u) {
  return (u & 0x7FFF7FFFu) + 0x20FF20FFu;
}
__device__ __forceinline__ uint32_t e4m3x2(uint32_t h2) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(r) : "r"(h2));
  return (uint32_t)r;
}
__device__ __forceinline__ void mma8h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#ifndef LF_SM12_MX8_UNIT_MMA
#define LF_SM12_MX8_UNIT_MMA 0
#endif
__device__ __forceinline__ void mma8f_lsum(float& d0, float& d2, const uint32_t* a, uint32_t b0, uint32_t b1) {
  float d[2];
#if LF_SM12_MX8_UNIT_MMA && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
  asm volatile("{\n .reg .b32 s;\n mov.b32 s, 0x7F7F;\n "
               "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,0f00000000,%2,0f00000000}, s, {0,0}, s, {0,0};\n}\n"
               : "+f"(d0), "=f"(d[0]), "+f"(d2), "=f"(d[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,0f00000000,%2,0f00000000};\n"
               : "+f"(d0), "=f"(d[0]), "+f"(d2), "=f"(d[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
  asm volatile("" :: "f"(d[0]), "f"(d[1]));
}
#endif
__device__ __forceinline__ uint32_t ex2h2(uint32_t u) {
  uint32_t r;
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(u));
  return r;
}
// Bank-conflict-free 8-chunk XOR swizzle for D=64 K/V tiles (LDK=64, 128 B/row, 0 padding)
__device__ __forceinline__ uint32_t kv64ByteOff(int row, int c8) {
  return (uint32_t)((row << 7) | ((c8 ^ (row & 7)) << 4));
}
// Bank-conflict-free 4-chunk XOR swizzle for BK=32 Bias tiles (LDB=32, 64 B/row, 0 padding)
__device__ __forceinline__ uint32_t b32ByteOff(int row, int c8) {
  return (uint32_t)((row << 6) | ((c8 ^ ((row >> 1) & 3)) << 4));
}
#endif

// =================================================================================================
// 1) Pure 16-bit FP16 A16 2-CTA/SM kernel (44 KB, 192 thr/CTA, 12w/SM, 168-reg budget, 0 spills)
//    Used in default & --no-fp8 --approx; double-buffered kb/vb + FP32 lsum + pvOvf sticky guard.
// =================================================================================================
template <class OT>
__global__ void __launch_bounds__(A16_WARPS * RR * 32, MINB)
fg2r64A16K(const half* __restrict__ qkvg, const half* __restrict__ bias, int biasStride,
           OT* __restrict__ out, int n, int heads, float scale, const float* __restrict__ qBias,
           size_t rowsTotal, size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
           int sw, unsigned* __restrict__ pvOvf) {
#if FG2R64L2_DEV
  constexpr int WARPS = A16_WARPS, BQ = A16_BQ;
  constexpr size_t STAGE = A16_STAGE;
  constexpr int NT = WARPS * RR * 32, NTR = WARPS * 32;
  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t sb = su(smem);
  const int tid = (int)threadIdx.x;
  const int warpAll = tid >> 5;
  const int rg = warpAll / WARPS;
  const int warp = warpAll % WARPS;
  const int lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int tr = (warp << 5) | lane;

  const unsigned perHead = (unsigned)((rowsTotal + RR - 1) / RR);
  unsigned b = blockIdx.y, qt = blockIdx.x;
  if (sw > 0) {
    const unsigned nq = gridDim.x, L = blockIdx.y * nq + blockIdx.x, phb = perHead * nq;
    const unsigned r = L % phb, group = r / ((unsigned)sw * nq), within = r % ((unsigned)sw * nq);
    const unsigned left = perHead - group * (unsigned)sw, gsz = left < (unsigned)sw ? left : (unsigned)sw;
    b = (L / phb) * perHead + group * (unsigned)sw + within % gsz; qt = within / gsz;
  }
  const int h = (int)(b / perHead);
  unsigned rlU = (b % perHead) * (unsigned)RR + (unsigned)rg;
  const bool live = (size_t)rlU < rowsTotal;
  if (!live) rlU = (unsigned)(rowsTotal - 1);
  const size_t rl = (size_t)rlU;
  const int Wd = heads * D;
  const half* base = qkvg + rl * rowStride + h * D;
  const int q0 = (int)qt * BQ;
  const half* biasHead = bias + (size_t)h * n * biasStride;

  constexpr int KV_CHUNKS = BK * (D / 8);                             // 256
  constexpr int KV_PER = (KV_CHUNKS + NTR - 1) / NTR;                 // 3
  constexpr int B_PER = (BQ * (BK / 8)) / NT;                         // 2
  const uint32_t kRgOff = (uint32_t)(rg * 2 * KV_BYTES);
  const uint32_t bStOff = (uint32_t)(RR * 2 * KV_BYTES);

  auto issue = [&](int j0, int st) {
    const uint32_t stBase = sb + (uint32_t)(st * STAGE);
    const uint32_t K = stBase + kRgOff, V = K + (uint32_t)KV_BYTES, B = stBase + bStOff;
    const bool last = j0 + BK > n;
#pragma unroll 1
    for (int k = 0; k < KV_PER; ++k) {
      const int u = k * NTR + tr;
      if (u < KV_CHUNKS) {
        const int jj = u >> 3, c8 = u & 7;
        const bool ok = !last || (j0 + jj < n);
        const half* src = ok ? (base + (size_t)(j0 + jj) * posStride + Wd + c8 * 8) : base;
        const uint32_t off = kv64ByteOff(jj, c8);
        cpAsync16(K + off, src, ok);
        cpAsync16(V + off, src + Wd, ok);
      }
    }
#pragma unroll 1
    for (int k = 0; k < B_PER; ++k) {
      const int u = k * NT + tid;
      const int qi = u >> 2, c8 = u & 3, i = q0 + qi;
      const bool ok = (i < n) && (!last || (j0 + c8 * 8 < n));
      cpAsync16(B + b32ByteOff(qi, c8),
                ok ? biasHead + (size_t)i * biasStride + j0 + c8 * 8 : biasHead, ok);
    }
    cpCommit();
  };
  issue(0, 0);

  const bool warpLive = q0 + warp * 16 * MT < n;
  uint32_t qa[MT][4][4];
  {
    const float qs = scale * LOG2E;
    auto q2 = [&](int i, int e) -> uint32_t {
      if (i >= n) return 0u;
      const half2 v = *reinterpret_cast<const half2*>(base + (size_t)i * posStride + e);
      float2 f = __half22float2(v);
      if (qBias) { f.x += qBias[h * D + e]; f.y += qBias[h * D + e + 1]; }
      return pack2(f.x * qs, f.y * qs);
    };
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int i0 = q0 + warp * 16 * MT + mt * 16 + g;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int e = ks * 16 + tig * 2;
        qa[mt][ks][0] = q2(i0, e);     qa[mt][ks][1] = q2(i0 + 8, e);
        qa[mt][ks][2] = q2(i0, e + 8); qa[mt][ks][3] = q2(i0 + 8, e + 8);
      }
    }
  }

  uint32_t o[MT][8][2] = {};
  __half2 mxh[MT];
  float lsum0[MT] = {}, lsum2[MT] = {};
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) mxh[mt] = asH2(0xF800F800u);         // -32768.0h floor

  const int tiles = (n + BK - 1) / BK;
  const int bRowL = ((lane >> 3) & 1) * 8 + (lane & 7);
  const int bCAdd = lane >> 4;
  const int kLane7 = lane & 7, kLaneC = lane >> 3;
  const int vRowL = ((lane >> 3) & 1) * 8 + (lane & 7), vCAdd = lane >> 4;

  for (int tile = 0; tile < tiles; ++tile) {
    const int st = tile & 1;
    cpWait<0>(); __syncthreads();
    if (tile + 1 < tiles) issue((tile + 1) * BK, st ^ 1);
    if (warpLive) {
      const uint32_t stBase = sb + (uint32_t)(st * STAGE);
      const uint32_t K = stBase + kRgOff, V = K + (uint32_t)KV_BYTES, B = stBase + bStOff;

      uint32_t sh[MT][4][2];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int qr = warp * 16 * MT + mt * 16 + bRowL;
#pragma unroll
        for (int nt = 0; nt < 4; nt += 2) {
          uint32_t r4[4];
          ldsm4(r4, B + b32ByteOff(qr, nt + bCAdd));
          sh[mt][nt][0] = r4[0]; sh[mt][nt][1] = r4[1]; sh[mt][nt + 1][0] = r4[2]; sh[mt][nt + 1][1] = r4[3];
        }
      }
      uint32_t kb[2][4];
      ldsm4(kb[0], K + kv64ByteOff(kLane7, kLaneC));
      if (tile == tiles - 1) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            const int jg = tile * BK + nt * 8 + tig * 2;
            if (jg >= n) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFF0000u) | 0xFC00u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFF0000u) | 0xFC00u; }
            if (jg + 1 >= n) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u; }
          }
        }
      }
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const int cur = s & 1, nt = s >> 1, k2 = s & 1;
        if (s + 1 < 8) {
          const int nnt = (s + 1) >> 1, nk2 = (s + 1) & 1;
          ldsm4(kb[cur ^ 1], K + kv64ByteOff(nnt * 8 + kLane7, nk2 * 4 + kLaneC));
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          mma16816h(sh[mt][nt], qa[mt][2 * k2], kb[cur][0], kb[cur][1]);
          mma16816h(sh[mt][nt], qa[mt][2 * k2 + 1], kb[cur][2], kb[cur][3]);
        }
      }

      constexpr uint32_t SPEC_RISE_H2 = 0x44004400u;                  // 4.0h
      constexpr uint32_t P_ADD_H2 = 0x48004800u;                      // 8.0h (P scaled by 2^-8)
      uint32_t vb[2][4];
      ldsm4t(vb[0], V + kv64ByteOff(vRowL, vCAdd));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        __half2 x0 = __hmax2(__hmax2(asH2(sh[mt][0][0]), asH2(sh[mt][1][0])),
                             __hmax2(asH2(sh[mt][2][0]), asH2(sh[mt][3][0])));
        __half2 x1 = __hmax2(__hmax2(asH2(sh[mt][0][1]), asH2(sh[mt][1][1])),
                             __hmax2(asH2(sh[mt][2][1]), asH2(sh[mt][3][1])));
        uint32_t a = asU32(x0), b2 = asU32(x1);
        uint32_t bm = asU32(__hmax2(asH2(__byte_perm(a, b2, 0x5410u)), asH2(__byte_perm(a, b2, 0x7632u))));
        const bool need = (tile == 0) || (asU32(__hgt2(__hsub2(asH2(bm), mxh[mt]), asH2(SPEC_RISE_H2))) != 0u);
        if (__any_sync(0xFFFFFFFFu, need)) {
          bm = asU32(__hmax2(asH2(bm), asH2(__shfl_xor_sync(0xFFFFFFFFu, bm, 1))));
          bm = asU32(__hmax2(asH2(bm), asH2(__shfl_xor_sync(0xFFFFFFFFu, bm, 2))));
          const __half2 nm = __hmax2(mxh[mt], asH2(bm));
          if (tile > 0) {
            const float2 om = __half22float2(mxh[mt]), fnm = __half22float2(nm);
            const float c0 = exp2f(om.x - fnm.x), c1 = exp2f(om.y - fnm.y);
            const __half2 h0 = __float2half2_rn(c0), h1 = __float2half2_rn(c1);
            lsum0[mt] *= c0; lsum2[mt] *= c1;
#pragma unroll
            for (int et = 0; et < 8; ++et) {
              o[mt][et][0] = asU32(__hmul2(asH2(o[mt][et][0]), h0));
              o[mt][et][1] = asU32(__hmul2(asH2(o[mt][et][1]), h1));
            }
          }
          mxh[mt] = nm;
        }
      }

#pragma unroll
      for (int t = 0; t < 2; ++t) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const uint32_t mh = asU32(mxh[mt]);
          const __half2 hn0 = asH2(__byte_perm(mh, mh, 0x1010u));
          const __half2 hn1 = asH2(__byte_perm(mh, mh, 0x3232u));
          sh[mt][2 * t][0]     = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2 * t][0]), hn0), asH2(P_ADD_H2))));
          sh[mt][2 * t][1]     = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2 * t][1]), hn1), asH2(P_ADD_H2))));
          sh[mt][2 * t + 1][0] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2 * t + 1][0]), hn0), asH2(P_ADD_H2))));
          sh[mt][2 * t + 1][1] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2 * t + 1][1]), hn1), asH2(P_ADD_H2))));
          const uint32_t pa[4] = {sh[mt][2 * t][0], sh[mt][2 * t][1], sh[mt][2 * t + 1][0], sh[mt][2 * t + 1][1]};
          mma16816_lsum(lsum0[mt], lsum2[mt], pa, ONES_H2, ONES_H2);
        }
#pragma unroll
        for (int et = 0; et < 8; et += 2) {
          const int cur = (t * 4 + (et >> 1)) & 1;
          if (et + 2 < 8) {
            ldsm4t(vb[cur ^ 1], V + kv64ByteOff(t * 16 + vRowL, et + 2 + vCAdd));
          } else if (t + 1 < 2) {
            ldsm4t(vb[cur ^ 1], V + kv64ByteOff((t + 1) * 16 + vRowL, vCAdd));
          }
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            const uint32_t pa[4] = {sh[mt][2 * t][0], sh[mt][2 * t][1], sh[mt][2 * t + 1][0], sh[mt][2 * t + 1][1]};
            mma16816h(o[mt][et], pa, vb[cur][0], vb[cur][1]);
            mma16816h(o[mt][et + 1], pa, vb[cur][2], vb[cur][3]);
          }
        }
      }
    }
  }

  __syncthreads();
  if (!warpLive || !live) return;
  uint8_t* Os = smem + (size_t)warpAll * (16 * 128);
  auto cv = [](float x, float y) {
    if constexpr (std::is_same_v<OT, half>) return __floats2half2_rn(x, y);
    else return __floats2bfloat162_rn(x, y);
  };
  using OT2 = decltype(cv(0.f, 0.f));
  uint32_t bad = 0u;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int i0 = q0 + warp * 16 * MT + mt * 16 + g, i1 = i0 + 8;
    const uint32_t lu0 = __float_as_uint(lsum0[mt]), lu1 = __float_as_uint(lsum2[mt]);
    if (i0 < n) bad |= ((lu0 & 0x7F800000u) == 0x7F800000u) | ((lu0 & 0x7FFFFFFFu) == 0u);
    if (i1 < n) bad |= ((lu1 & 0x7F800000u) == 0x7F800000u) | ((lu1 & 0x7FFFFFFFu) == 0u);
    const float inv0 = 1.f / lsum0[mt], inv1 = 1.f / lsum2[mt];
#pragma unroll
    for (int et = 0; et < 8; ++et) {
      const int e = et * 8 + tig * 2;
      const uint32_t u0 = o[mt][et][0], u1 = o[mt][et][1];
      if (i0 < n) bad |= ((u0 & 0x7C00u) == 0x7C00u) | ((u0 & 0x7C000000u) == 0x7C000000u);
      if (i1 < n) bad |= ((u1 & 0x7C00u) == 0x7C00u) | ((u1 & 0x7C000000u) == 0x7C000000u);
      const float2 f0 = __half22float2(asH2(u0)), f1 = __half22float2(asH2(u1));
      const half2 ga = i0 < n ? *reinterpret_cast<const half2*>(base + (size_t)i0 * posStride + 3 * Wd + e) : half2{};
      const half2 gb = i1 < n ? *reinterpret_cast<const half2*>(base + (size_t)i1 * posStride + 3 * Wd + e) : half2{};
      const float2 a = __half22float2(ga), b2 = __half22float2(gb);
      *reinterpret_cast<OT2*>(Os + g * 128 + ((et ^ g) << 4) + tig * 4) =
          cv(f0.x * inv0 * sigm(a.x), f0.y * inv0 * sigm(a.y));
      *reinterpret_cast<OT2*>(Os + (g + 8) * 128 + ((et ^ g) << 4) + tig * 4) =
          cv(f1.x * inv1 * sigm(b2.x), f1.y * inv1 * sigm(b2.y));
    }
    __syncwarp();
#pragma unroll
    for (int u = lane; u < 16 * 8; u += 32) {
      const int r = u >> 3, c8 = u & 7, i = q0 + warp * 16 * MT + mt * 16 + r;
      if (i >= n) continue;
      *reinterpret_cast<uint4*>(out + rl * outRowStride + (size_t)i * outPosStride + h * D + c8 * 8) =
          *reinterpret_cast<const uint4*>(Os + r * 128 + ((c8 ^ (r & 7)) << 4));
    }
    __syncwarp();
  }
  if (__any_sync(0xFFFFFFFFu, bad != 0u) && lane == 0 && pvOvf) atomicExch(pvOvf, 1u);
#else
  (void)qkvg; (void)bias; (void)biasStride; (void)out; (void)n; (void)heads; (void)scale; (void)qBias;
  (void)rowsTotal; (void)rowStride; (void)posStride; (void)outRowStride; (void)outPosStride; (void)sw; (void)pvOvf;
#endif
}

// =================================================================================================
// 2) On-the-fly E4M3 + FP16 PV 2-CTA/SM kernel (48 KB, 256 thr/CTA, 16w/SM, 128-reg budget, 0 spills)
//    Used in --fp8 --approx; ZERO packKv8K, ZERO fp8VtK; active |o|>8192 guard + pvOvf sticky guard.
// =================================================================================================
template <class OT>
__global__ void __launch_bounds__(E8_WARPS * RR * 32, MINB)
fg2r64E8hK(const half* __restrict__ qkvg, const half* __restrict__ bias, int biasStride,
           OT* __restrict__ out, int n, int heads, float scale, const float* __restrict__ qBias,
           size_t rowsTotal, size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
           int sw, unsigned* __restrict__ pvOvf) {
#if FG2R64L2_E8_DEV
  constexpr int WARPS = E8_WARPS, BQ = E8_BQ;
  constexpr size_t STAGE = E8_STAGE;
  constexpr int NT = WARPS * RR * 32, NTR = WARPS * 32;
  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t sb = su(smem);
  const int tid = (int)threadIdx.x;
  const int warpAll = tid >> 5;
  const int rg = warpAll >> 2;
  const int warp = warpAll & 3;
  const int lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int tr = tid & (NTR - 1);

  const unsigned perHead = (unsigned)((rowsTotal + RR - 1) / RR);
  unsigned b = blockIdx.y, qt = blockIdx.x;
  if (sw > 0) {
    const unsigned nq = gridDim.x, L = blockIdx.y * nq + blockIdx.x, phb = perHead * nq;
    const unsigned r = L % phb, group = r / ((unsigned)sw * nq), within = r % ((unsigned)sw * nq);
    const unsigned left = perHead - group * (unsigned)sw, gsz = left < (unsigned)sw ? left : (unsigned)sw;
    b = (L / phb) * perHead + group * (unsigned)sw + within % gsz; qt = within / gsz;
  }
  const int h = (int)(b / perHead);
  unsigned rlU = (b % perHead) * (unsigned)RR + (unsigned)rg;
  const bool live = (size_t)rlU < rowsTotal;
  if (!live) rlU = (unsigned)(rowsTotal - 1);
  const size_t rl = (size_t)rlU;
  const int Wd = heads * D;
  const half* base = qkvg + rl * rowStride + h * D;
  const int q0 = (int)qt * BQ;
  const half* biasHead = bias + (size_t)h * n * biasStride;

  constexpr int KV_CHUNKS = BK * (D / 8);                             // 256
  constexpr int KV_PER = KV_CHUNKS / NTR;                             // 2
  constexpr int B_PER = (BQ * (BK / 8)) / NT;                         // 2

  auto issue = [&](int j0, int st) {
    const uint32_t stBase = sb + (uint32_t)(st * STAGE);
    const uint32_t K = stBase + (uint32_t)(rg * 2 * KV_BYTES);
    const uint32_t V = K + (uint32_t)KV_BYTES;
    const uint32_t B = stBase + (uint32_t)(RR * 2 * KV_BYTES);
    const bool last = j0 + BK > n;
#pragma unroll
    for (int k = 0; k < KV_PER; ++k) {
      const int u = k * NTR + tr;
      const int jj = u >> 3, c8 = u & 7;
      const bool ok = !last || (j0 + jj < n);
      const half* src = ok ? (base + (size_t)(j0 + jj) * posStride + Wd + c8 * 8) : base;
      const uint32_t off = kv64ByteOff(jj, c8);
      cpAsync16(K + off, src, ok);
      cpAsync16(V + off, src + Wd, ok);
    }
#pragma unroll 1
    for (int k = 0; k < B_PER; ++k) {
      const int u = k * NT + tid;
      const int qi = u >> 2, c8 = u & 3, i = q0 + qi;
      const bool ok = (i < n) && (!last || (j0 + c8 * 8 < n));
      cpAsync16(B + b32ByteOff(qi, c8),
                ok ? biasHead + (size_t)i * biasStride + j0 + c8 * 8 : biasHead, ok);
    }
    cpCommit();
  };
  issue(0, 0);

  // Pre-pack Q into E4M3 matching ldsm4's natural dim layout: {2*tig, 2*tig+1, 8+2*tig, 8+2*tig+1}
  const bool warpLive = q0 + warp * 16 * MT < n;
  uint32_t qa[MT][2][4];
  {
    const float qScale = scale * LOG2E;
    uint32_t qBad = 0u;
    auto q4p = [&](int i, int e0) -> uint32_t {
      if (i >= n) return 0u;
      const half2 v0 = *reinterpret_cast<const half2*>(base + (size_t)i * posStride + e0);
      const half2 v1 = *reinterpret_cast<const half2*>(base + (size_t)i * posStride + e0 + 8);
      float2 f0 = __half22float2(v0), f1 = __half22float2(v1);
      if (qBias) {
        f0.x += qBias[h * D + e0];     f0.y += qBias[h * D + e0 + 1];
        f1.x += qBias[h * D + e0 + 8]; f1.y += qBias[h * D + e0 + 9];
      }
      const uint32_t qh0 = pack2(f0.x * qScale, f0.y * qScale);
      const uint32_t qh1 = pack2(f1.x * qScale, f1.y * qScale);
      qBad |= h2Over448(qh0) | h2Over448(qh1);
      return e4m3x2(qh0) | (e4m3x2(qh1) << 16);
    };
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int i0 = q0 + warp * 16 * MT + mt * 16 + g, i1 = i0 + 8;
#pragma unroll
      for (int k2 = 0; k2 < 2; ++k2) {
        const int e = k2 * 32 + tig * 2;
        qa[mt][k2][0] = q4p(i0, e);      qa[mt][k2][1] = q4p(i1, e);
        qa[mt][k2][2] = q4p(i0, e + 16); qa[mt][k2][3] = q4p(i1, e + 16);
      }
    }
    if (__builtin_expect(__any_sync(0xFFFFFFFFu, (live && warpLive && (qBad & 0x80008000u) != 0u)) != 0, 0) && lane == 0 && pvOvf)
      atomicExch(pvOvf, 1u);
  }

  uint32_t o[MT][8][2] = {};
  float mx[MT][2], lsum0[MT] = {}, lsum2[MT] = {};
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) mx[mt][0] = mx[mt][1] = -INFINITY;

  const int tiles = (n + BK - 1) / BK;

  for (int tile = 0; tile < tiles; ++tile) {
    const int st = tile & 1;
    cpWait<0>(); __syncthreads();
    if (tile + 1 < tiles) issue((tile + 1) * BK, st ^ 1);
    if (q0 == 0) {
      const uint8_t* sCur = smem + (size_t)st * STAGE + (size_t)rg * 2 * KV_BYTES;
      uint32_t kvBad = 0u;
#pragma unroll
      for (int k = 0; k < KV_PER; ++k) {
        const int u = k * NTR + tr;
        const uint32_t off = (uint32_t)u << 4;
        const uint4 kw = *reinterpret_cast<const uint4*>(sCur + off);
        const uint4 vw = *reinterpret_cast<const uint4*>(sCur + KV_BYTES + off);
        kvBad |= h2Over448(kw.x) | h2Over448(kw.y) | h2Over448(kw.z) | h2Over448(kw.w) |
                 h2Over448(vw.x) | h2Over448(vw.y) | h2Over448(vw.z) | h2Over448(vw.w);
      }
      if (__builtin_expect(__any_sync(0xFFFFFFFFu, (live && (kvBad & 0x80008000u) != 0u)) != 0, 0) && lane == 0 && pvOvf)
        atomicExch(pvOvf, 1u);
    }
    if (warpLive) {
      const uint32_t stBase = sb + (uint32_t)(st * STAGE);
      const uint32_t K = stBase + (uint32_t)(rg * 2 * KV_BYTES);
      const uint32_t V = K + (uint32_t)KV_BYTES;
      const uint32_t B = stBase + (uint32_t)(RR * 2 * KV_BYTES);

      uint32_t sh[MT][4][2];
      {
        const int bRowL = ((lane >> 3) & 1) * 8 + (lane & 7);
        const uint32_t bOff0 = b32ByteOff(warp * 16 * MT + bRowL, lane >> 4);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
          for (int nt = 0; nt < 4; nt += 2) {
            uint32_t r4[4];
            ldsm4(r4, B + ((bOff0 ^ (uint32_t)(nt << 4)) + (uint32_t)(mt * 1024)));
            sh[mt][nt][0] = r4[0]; sh[mt][nt][1] = r4[1]; sh[mt][nt + 1][0] = r4[2]; sh[mt][nt + 1][1] = r4[3];
          }
        }
      }
      const uint32_t kOff0 = kv64ByteOff(lane & 7, lane >> 3);
      uint32_t kb[2][4];
      ldsm4(kb[0], K + kOff0);
      if (tile == tiles - 1) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            const int jg = tile * BK + nt * 8 + tig * 2;
            if (jg >= n) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFF0000u) | 0xFC00u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFF0000u) | 0xFC00u; }
            if (jg + 1 >= n) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u; }
          }
        }
      }
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const int cur = s & 1, nt = s >> 1, k2 = s & 1;
        if (s + 1 < 8) {
          const int nnt = (s + 1) >> 1, nk2 = (s + 1) & 1;
          ldsm4(kb[cur ^ 1], K + ((kOff0 ^ (uint32_t)(nk2 << 6)) + (uint32_t)(nnt * 1024)));
        }
        const uint32_t k80 = e4m3x2(kb[cur][0]) | (e4m3x2(kb[cur][1]) << 16);
        const uint32_t k81 = e4m3x2(kb[cur][2]) | (e4m3x2(kb[cur][3]) << 16);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) mma8h(sh[mt][nt], qa[mt][k2], k80, k81);
      }

      constexpr float P_SUB = 2.f;                                    // P in [0, 4], under SPEC_RISE=0.5 <= 5.66
      float t0_[MT], t1_[MT];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        __half2 x0 = __hmax2(__hmax2(asH2(sh[mt][0][0]), asH2(sh[mt][1][0])),
                             __hmax2(asH2(sh[mt][2][0]), asH2(sh[mt][3][0])));
        __half2 x1 = __hmax2(__hmax2(asH2(sh[mt][0][1]), asH2(sh[mt][1][1])),
                             __hmax2(asH2(sh[mt][2][1]), asH2(sh[mt][3][1])));
        t0_[mt] = fmaxf(__low2float(x0), __high2float(x0));
        t1_[mt] = fmaxf(__low2float(x1), __high2float(x1));
      }
      bool full = true;
      if (tile > 0) {
        bool over = false;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) over |= t0_[mt] > mx[mt][0] + 0.5f || t1_[mt] > mx[mt][1] + 0.5f;
        full = __any_sync(~0u, over);
      }
      const uint32_t vOff0 = kv64ByteOff(((lane >> 3) & 1) * 8 + (lane & 7), lane >> 4);
      uint32_t v0[4], v1[4];
      ldsm4t(v0, V + vOff0);
      ldsm4t(v1, V + (vOff0 + 2048u));
      if (full) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          float t0 = t0_[mt], t1 = t1_[mt];
          t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 1)); t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 2));
          t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 1)); t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 2));
          if (tile == 0) {
            mx[mt][0] = fmaxf(t0, -32768.f);
            mx[mt][1] = fmaxf(t1, -32768.f);
          } else {
            const float n0 = fmaxf(mx[mt][0], t0), n1 = fmaxf(mx[mt][1], t1);
            const float c0 = exp2f(mx[mt][0] - n0), c1 = exp2f(mx[mt][1] - n1);
            mx[mt][0] = n0; mx[mt][1] = n1;
            const __half2 h0 = __float2half2_rn(c0), h1 = __float2half2_rn(c1);
#pragma unroll
            for (int et = 0; et < 8; ++et) {
              o[mt][et][0] = asU32(__hmul2(asH2(o[mt][et][0]), h0));
              o[mt][et][1] = asU32(__hmul2(asH2(o[mt][et][1]), h1));
            }
            lsum0[mt] *= c0; lsum2[mt] *= c1;
          }
        }
      }

      // Split FP32 (mx - P_SUB) = hi + lo so (s - hi) - lo stays exact even when |mx| >= 2048 (FP16 ULP >= 2).
      uint32_t pa[MT][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const float m0 = mx[mt][0] - P_SUB, m1 = mx[mt][1] - P_SUB;
        const __half h0 = __float2half_rn(fminf(fmaxf(m0, -65504.f), 65504.f));
        const __half h1 = __float2half_rn(fminf(fmaxf(m1, -65504.f), 65504.f));
        const __half2 hi0 = __half2half2(h0), hi1 = __half2half2(h1);
        const __half2 lo0 = __float2half2_rn(m0 - __half2float(h0));
        const __half2 lo1 = __float2half2_rn(m1 - __half2float(h1));
        auto e = [&](int nt, int hr) {
          const __half2 d = __hsub2(asH2(sh[mt][nt][hr]), hr ? hi1 : hi0);
          return e4m3x2(ex2h2(asU32(__hsub2(d, hr ? lo1 : lo0))));
        };
        pa[mt][0] = e(0, 0) | (e(1, 0) << 16);
        pa[mt][1] = e(0, 1) | (e(1, 1) << 16);
        pa[mt][2] = e(2, 0) | (e(3, 0) << 16);
        pa[mt][3] = e(2, 1) | (e(3, 1) << 16);
        mma8f_lsum(lsum0[mt], lsum2[mt], pa[mt], 0x38383838u, 0x38383838u);
      }

#pragma unroll
      for (int et = 0; et < 8; et += 2) {
        const uint32_t b00 = e4m3x2(v0[0]) | (e4m3x2(v0[1]) << 16);
        const uint32_t b01 = e4m3x2(v1[0]) | (e4m3x2(v1[1]) << 16);
        const uint32_t b10 = e4m3x2(v0[2]) | (e4m3x2(v0[3]) << 16);
        const uint32_t b11 = e4m3x2(v1[2]) | (e4m3x2(v1[3]) << 16);
        if (et + 2 < 8) {
          const uint32_t vOffN = vOff0 ^ (uint32_t)((et + 2) << 4);
          ldsm4t(v0, V + vOffN);
          ldsm4t(v1, V + (vOffN + 2048u));
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          mma8h(o[mt][et], pa[mt], b00, b01);
          mma8h(o[mt][et + 1], pa[mt], b10, b11);
        }
      }

      // Active post-tile FP16 overflow guard (matches flash8hSm12K): if max|o| > 8192 (0x7000h) on any lane
      // of a row, uniformly shift mx += 2 and scale o & lsum by 0.25x across all 4 lanes of that row.
      if (tile + 1 < tiles) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          uint32_t om0 = o[mt][0][0] & 0x7FFF7FFFu, om1 = o[mt][0][1] & 0x7FFF7FFFu;
#pragma unroll
          for (int et = 1; et < 8; ++et) {
            om0 = asU32(__hmax2(asH2(om0), asH2(o[mt][et][0] & 0x7FFF7FFFu)));
            om1 = asU32(__hmax2(asH2(om1), asH2(o[mt][et][1] & 0x7FFF7FFFu)));
          }
          const bool hi0 = ((om0 & 0x7FFFu) > 0x7000u) | ((om0 >> 16) > 0x7000u);
          const bool hi1 = ((om1 & 0x7FFFu) > 0x7000u) | ((om1 >> 16) > 0x7000u);
          if (__any_sync(0xFFFFFFFFu, hi0 || hi1)) {
            uint32_t f0 = hi0 ? 1u : 0u, f1 = hi1 ? 1u : 0u;
            f0 |= __shfl_xor_sync(0xFFFFFFFFu, f0, 1); f0 |= __shfl_xor_sync(0xFFFFFFFFu, f0, 2);
            f1 |= __shfl_xor_sync(0xFFFFFFFFu, f1, 1); f1 |= __shfl_xor_sync(0xFFFFFFFFu, f1, 2);
            if (f0) {
              mx[mt][0] += 2.f; lsum0[mt] *= 0.25f;
              const __half2 q = __float2half2_rn(0.25f);
#pragma unroll
              for (int et = 0; et < 8; ++et) o[mt][et][0] = asU32(__hmul2(asH2(o[mt][et][0]), q));
            }
            if (f1) {
              mx[mt][1] += 2.f; lsum2[mt] *= 0.25f;
              const __half2 q = __float2half2_rn(0.25f);
#pragma unroll
              for (int et = 0; et < 8; ++et) o[mt][et][1] = asU32(__hmul2(asH2(o[mt][et][1]), q));
            }
          }
        }
      }
    }
  }

  __syncthreads();
  if (!warpLive || !live) return;
  uint8_t* Os = smem + (size_t)warpAll * (16 * 128);
  auto cv = [](float x, float y) {
    if constexpr (std::is_same_v<OT, half>) return __floats2half2_rn(x, y);
    else return __floats2bfloat162_rn(x, y);
  };
  using OT2 = decltype(cv(0.f, 0.f));
  uint32_t bad = 0u;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int i0 = q0 + warp * 16 * MT + mt * 16 + g, i1 = i0 + 8;
    const uint32_t lu0 = __float_as_uint(lsum0[mt]), lu1 = __float_as_uint(lsum2[mt]);
    if (i0 < n) bad |= ((lu0 & 0x7F800000u) == 0x7F800000u) | ((lu0 & 0x7FFFFFFFu) == 0u);
    if (i1 < n) bad |= ((lu1 & 0x7F800000u) == 0x7F800000u) | ((lu1 & 0x7FFFFFFFu) == 0u);
    const float inv0 = 1.f / lsum0[mt], inv1 = 1.f / lsum2[mt];
#pragma unroll
    for (int et = 0; et < 8; ++et) {
      const int e = et * 8 + tig * 2;
      const uint32_t u0 = o[mt][et][0], u1 = o[mt][et][1];
      if (i0 < n) bad |= ((u0 & 0x7C00u) == 0x7C00u) | ((u0 & 0x7C000000u) == 0x7C000000u);
      if (i1 < n) bad |= ((u1 & 0x7C00u) == 0x7C00u) | ((u1 & 0x7C000000u) == 0x7C000000u);
      const float2 f0 = __half22float2(asH2(u0)), f1 = __half22float2(asH2(u1));
      const half2 ga = i0 < n ? *reinterpret_cast<const half2*>(base + (size_t)i0 * posStride + 3 * Wd + e) : half2{};
      const half2 gb = i1 < n ? *reinterpret_cast<const half2*>(base + (size_t)i1 * posStride + 3 * Wd + e) : half2{};
      const float2 a = __half22float2(ga), b2 = __half22float2(gb);
      *reinterpret_cast<OT2*>(Os + g * 128 + ((et ^ g) << 4) + tig * 4) =
          cv(f0.x * inv0 * sigm(a.x), f0.y * inv0 * sigm(a.y));
      *reinterpret_cast<OT2*>(Os + (g + 8) * 128 + ((et ^ g) << 4) + tig * 4) =
          cv(f1.x * inv1 * sigm(b2.x), f1.y * inv1 * sigm(b2.y));
    }
    __syncwarp();
#pragma unroll
    for (int u = lane; u < 16 * 8; u += 32) {
      const int r = u >> 3, c8 = u & 7, i = q0 + warp * 16 * MT + mt * 16 + r;
      if (i >= n) continue;
      *reinterpret_cast<uint4*>(out + rl * outRowStride + (size_t)i * outPosStride + h * D + c8 * 8) =
          *reinterpret_cast<const uint4*>(Os + r * 128 + ((c8 ^ (r & 7)) << 4));
    }
    __syncwarp();
  }
  if (__any_sync(0xFFFFFFFFu, bad != 0u) && lane == 0 && pvOvf) atomicExch(pvOvf, 1u);
#else
  (void)qkvg; (void)bias; (void)biasStride; (void)out; (void)n; (void)heads; (void)scale; (void)qBias;
  (void)rowsTotal; (void)rowStride; (void)posStride; (void)outRowStride; (void)outPosStride; (void)sw; (void)pvOvf;
#endif
}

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
bool ready() {
  RelaxedCaptureGuard guard;
  auto ptxOk = [](int v) { return v == 120 || v == 121; };
  cudaFuncAttributes a{}, b{}, c{}, d{};
  if (cudaFuncGetAttributes(&a, fg2r64A16K<half>) != cudaSuccess || !ptxOk(a.ptxVersion) ||
      cudaFuncGetAttributes(&b, fg2r64A16K<__nv_bfloat16>) != cudaSuccess || !ptxOk(b.ptxVersion) ||
      cudaFuncGetAttributes(&c, fg2r64E8hK<half>) != cudaSuccess || !ptxOk(c.ptxVersion) ||
      cudaFuncGetAttributes(&d, fg2r64E8hK<__nv_bfloat16>) != cudaSuccess || !ptxOk(d.ptxVersion)) {
    (void)cudaGetLastError();
    return false;
  }
  if (cudaFuncSetAttribute(fg2r64A16K<half>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)A16_SMEM) != cudaSuccess ||
      cudaFuncSetAttribute(fg2r64A16K<__nv_bfloat16>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)A16_SMEM) != cudaSuccess ||
      cudaFuncSetAttribute(fg2r64E8hK<half>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)E8_SMEM) != cudaSuccess ||
      cudaFuncSetAttribute(fg2r64E8hK<__nv_bfloat16>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)E8_SMEM) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

template <class OT>
static void launchImpl(bool useE8, const half* qkvg, const half* bias, int biasStride, OT* out,
                       int n, int heads, float scale, const float* qBias, size_t rows,
                       size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                       int sw, unsigned* pvOvf, cudaStream_t stream) {
  const size_t per = (size_t)(65535 / heads) * RR;
  for (size_t at = 0; at < rows; at += per) {
    const size_t r = std::min(per, rows - at);
    if (useE8) {
      dim3 grid((unsigned)((n + E8_BQ - 1) / E8_BQ), (unsigned)((r + RR - 1) / RR * heads));
      fg2r64E8hK<OT><<<grid, 32 * E8_WARPS * RR, E8_SMEM, stream>>>(
          qkvg + at * rowStride, bias, biasStride, out + at * outRowStride, n, heads, scale, qBias, r,
          rowStride, posStride, outRowStride, outPosStride, sw, pvOvf);
    } else {
      dim3 grid((unsigned)((n + A16_BQ - 1) / A16_BQ), (unsigned)((r + RR - 1) / RR * heads));
      fg2r64A16K<OT><<<grid, 32 * A16_WARPS * RR, A16_SMEM, stream>>>(
          qkvg + at * rowStride, bias, biasStride, out + at * outRowStride, n, heads, scale, qBias, r,
          rowStride, posStride, outRowStride, outPosStride, sw, pvOvf);
    }
  }
}

void launchHalf(bool useE8, const half* qkvg, const half* bias, int biasStride, half* out,
                int n, int heads, float scale, const float* qBias, size_t rows,
                size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                int sw, unsigned* pvOvf, cudaStream_t stream) {
  launchImpl<half>(useE8, qkvg, bias, biasStride, out, n, heads, scale, qBias, rows,
                   rowStride, posStride, outRowStride, outPosStride, sw, pvOvf, stream);
}

void launchBf16(bool useE8, const half* qkvg, const half* bias, int biasStride, __nv_bfloat16* out,
                int n, int heads, float scale, const float* qBias, size_t rows,
                size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                int sw, unsigned* pvOvf, cudaStream_t stream) {
  launchImpl<__nv_bfloat16>(useE8, qkvg, bias, biasStride, out, n, heads, scale, qBias, rows,
                            rowStride, posStride, outRowStride, outPosStride, sw, pvOvf, stream);
}
}  // namespace fg2r64l2
#endif
