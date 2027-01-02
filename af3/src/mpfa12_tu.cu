// mpfa12_tu.cu - GeForce sm_120 (sm_120a, 170 SMs) producer-fused PQ4 (3-stage, MQ=2, BQ2=128)
// zero-shuffle 2t+8u+x Vt8 attention kernel with optional direct E4M3 + UE8M0 OUT8 epilogue.
#include "mpfa12.h"
#if LF_MPFA12_SM12
#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <type_traits>

namespace mpfa12 {
static_assert(PQ4_M2_SMEM <= 101376, "PQ4 MQ=2 fits 1 CTA/SM");
static_assert((size_t)WARPS * RR * 16 * 128 <= PQ4_M2_SMEM, "epilogue fits SMEM");

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
#define MPFA12_DEV 1
static __global__ void __launch_bounds__(32) mpfa12ProbeK() {}
#else
#define MPFA12_DEV 0
static __global__ void mpfa12ProbeK() {}
#endif

#if MPFA12_DEV
constexpr uint32_t E4M3_ONES = 0x38383838u;
constexpr uint32_t UE8M0_ONE = 0x7Fu;

__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint32_t asU32(__half2 h) { uint32_t u; asm("mov.b32 %0, %1;" : "=r"(u) : "r"(*(const uint32_t*)&h)); return u; }
__device__ __forceinline__ uint32_t asU32(__nv_bfloat162 b) { uint32_t u; asm("mov.b32 %0, %1;" : "=r"(u) : "r"(*(const uint32_t*)&b)); return u; }
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + __expf(-x)); }
__device__ __forceinline__ float fastEx2(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ uint32_t mpfaUe8m0Of(float amax) {
  uint32_t u; memcpy(&u, &amax, 4);
  const int code = (int)((u >> 23) & 0xFFu) - 8 + ((u & 0x7FFFFFu) > 0x600000u);
  return (uint32_t)(code < 1 ? 1 : code > 253 ? 253 : code);
}
__device__ __forceinline__ float mpfaUe8m0Inv(uint32_t code) {
  const uint32_t b = (254u - code) << 23;
  float f; memcpy(&f, &b, 4); return f;
}
__device__ __forceinline__ void cpAsync16(uint32_t dst, const void* src, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cpCommit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpWait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ uint32_t e4m3x2_f32(float lo, float hi) {
  uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(r) : "f"(lo), "f"(hi)); return (uint32_t)r;
}
__device__ __forceinline__ uint32_t e4m3x2(uint32_t h2) {
  uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(r) : "r"(h2)); return (uint32_t)r;
}
__device__ __forceinline__ void mx8mma(float* c, const uint32_t* a, uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  asm("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}
__device__ __forceinline__ void nvfp4mma(float* c, const uint32_t* a, uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  asm("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}
__device__ __forceinline__ void mx8lsum(float& d0, float& d2, const uint32_t* a, uint32_t sfa) {
  float d1, d3;
  asm("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,0f00000000,%2,0f00000000}, %10, {0,0}, %11, {0,0};\n"
      : "+f"(d0), "=f"(d1), "+f"(d2), "=f"(d3)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(E4M3_ONES), "r"(E4M3_ONES), "r"(sfa), "r"(UE8M0_ONE));
  asm volatile("" :: "f"(d1), "f"(d3));
}
__device__ __forceinline__ void decodeBlock(
    size_t rowsTotal, int heads, int sw, int rg, int& hOut, size_t& rlOut, bool& liveOut, int& qtOut) {
  const unsigned perHead = (unsigned)((rowsTotal + RR - 1) / RR);
  unsigned b = blockIdx.y, qt = blockIdx.x;
  if (sw > 0) {
    const unsigned nq = gridDim.x, L = blockIdx.y * nq + blockIdx.x, phb = perHead * nq;
    const unsigned r = L % phb, group = r / ((unsigned)sw * nq), within = r % ((unsigned)sw * nq);
    const unsigned left = perHead - group * (unsigned)sw, gsz = left < (unsigned)sw ? left : (unsigned)sw;
    b = (L / phb) * perHead + group * (unsigned)sw + within % gsz; qt = within / gsz;
  } else if (sw < 0) {
    b = (blockIdx.y % (unsigned)heads) * perHead + blockIdx.y / (unsigned)heads; qt = blockIdx.x;
  }
  hOut = (int)(b / perHead);
  rlOut = (size_t)(b % perHead) * RR + (size_t)rg;
  liveOut = rlOut < rowsTotal;
  if (!liveOut) rlOut = rowsTotal - 1;
  qtOut = (int)qt;
}
#endif

template <class OT, bool OUT8 = false>
__global__ void __launch_bounds__(WARPS * RR * 32, 1)
mpfa64Mq2K(const uint8_t* __restrict__ qPack, const uint8_t* __restrict__ qSf,
           const uint8_t* __restrict__ kPack, const uint8_t* __restrict__ kSf,
           const uint8_t* __restrict__ vt8, const uint8_t* __restrict__ sfV,
           const half* __restrict__ gOut, const half* __restrict__ bias, int biasStride,
           OT* __restrict__ out, int n, int nPad, int heads, size_t rows,
           size_t outRowStride, size_t outPosStride, int sw, unsigned* __restrict__ pvOvf,
           uint8_t* __restrict__ sfG8 = nullptr) {
#if MPFA12_DEV
  constexpr int K_BYTES = 32, SF_BYTES = 4, STAGES = 3, MQ = 2;
  constexpr size_t K_ST_G = (size_t)BK * K_BYTES;
  constexpr size_t V_ST_G = (size_t)D * BK;
  constexpr size_t SFK_ST = (size_t)BK * SF_BYTES;
  constexpr size_t SFV_ST = (size_t)D;

  extern __shared__ __align__(16) uint8_t smem[];
  const uint32_t sb = su(smem);
  const int tid = (int)threadIdx.x;
  const int wa = tid >> 5;
  const int rg = wa / WARPS, warp = wa % WARPS, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3, tr = (warp << 5) | lane;
  const int Wd = heads * D;
  const int tiles = nPad / BK;

  int h, qt0; size_t rl; bool live;
  decodeBlock(rows, heads, sw, rg, h, rl, live, qt0);
  const int q0 = qt0 * BQ2;
  const size_t rh = rl * (size_t)heads + (size_t)h;

  const uint32_t kOffR = (uint32_t)(rg * PQ4_P_RST);
  const uint32_t bOffS = (uint32_t)(RR * PQ4_P_RST);
  const half* bH = bias + (size_t)h * (size_t)n * (size_t)biasStride;

  auto issue = [&](int tile, int st) {
    const uint32_t base = sb + (uint32_t)(st * PQ4_M2_STG);
    const uint32_t sK = base + kOffR, sV = sK + (uint32_t)PQ4_P_KST;
    const uint32_t sSfK = sV + (uint32_t)PQ4_P_VST, sSfV = sSfK + (uint32_t)SFK_ST;
    const uint32_t sB = base + bOffS;
    const int j0 = tile * BK;
    const uint8_t* kpBase = kPack + (rh * (size_t)nPad + (size_t)j0) * K_BYTES;
    const uint8_t* vpBase = vt8 + (rh * (size_t)tiles + (size_t)tile) * V_ST_G;
    if (tr < (int)(K_ST_G / 16)) {
      const int row = tr >> 1, c16 = tr & 1;
      cpAsync16(sK + row * 48 + c16 * 16, kpBase + tr * 16, live);
    }
    if (tr < (int)(V_ST_G / 16)) {
      const int row = tr >> 1, c16 = tr & 1;
      cpAsync16(sV + row * 48 + c16 * 16, vpBase + tr * 16, live);
    }
    if (tr < (int)(SFK_ST / 16)) cpAsync16(sSfK + tr * 16, kSf + (rh * (size_t)nPad + (size_t)j0) * SF_BYTES + tr * 16, live);
    if (tr < (int)(SFV_ST / 16)) cpAsync16(sSfV + tr * 16, sfV + (rh * (size_t)tiles + (size_t)tile) * D + tr * 16, live);
    const int qi0 = tid >> 2, c8 = tid & 3;
#pragma unroll
    for (int mq = 0; mq < MQ; ++mq) {
      const int qi = qi0 + mq * 64;
      const bool bOk = (q0 + qi < n) && (j0 + c8 * 8 < n);
      cpAsync16(sB + qi * 80 + c8 * 16, bOk ? (bH + (size_t)(q0 + qi) * biasStride + j0 + c8 * 8) : bH, bOk);
    }
    cpCommit();
  };

  issue(0, 0);
  if (tiles > 1) issue(1, 1);

  uint32_t qa[MQ][4], sfaQ[MQ];
  bool ok0[MQ], ok1[MQ];
#pragma unroll
  for (int mq = 0; mq < MQ; ++mq) {
    const int i0 = q0 + mq * 64 + warp * 16 + g, i1 = i0 + 8;
    ok0[mq] = live && (i0 < n); ok1[mq] = live && (i1 < n);
    const uint8_t* qp0 = qPack + (rh * (size_t)nPad + (size_t)(ok0[mq] ? i0 : 0)) * K_BYTES;
    const uint8_t* qp1 = qPack + (rh * (size_t)nPad + (size_t)(ok1[mq] ? i1 : 0)) * K_BYTES;
    const uint8_t* sp0 = qSf + (rh * (size_t)nPad + (size_t)(ok0[mq] ? i0 : 0)) * SF_BYTES;
    const uint8_t* sp1 = qSf + (rh * (size_t)nPad + (size_t)(ok1[mq] ? i1 : 0)) * SF_BYTES;
    qa[mq][0] = ok0[mq] ? *reinterpret_cast<const uint32_t*>(qp0 + t * 4) : 0u;
    qa[mq][1] = ok1[mq] ? *reinterpret_cast<const uint32_t*>(qp1 + t * 4) : 0u;
    qa[mq][2] = ok0[mq] ? *reinterpret_cast<const uint32_t*>(qp0 + 16 + t * 4) : 0u;
    qa[mq][3] = ok1[mq] ? *reinterpret_cast<const uint32_t*>(qp1 + 16 + t * 4) : 0u;
    sfaQ[mq] = (t == 0 && ok0[mq]) ? *reinterpret_cast<const uint32_t*>(sp0) : ((t == 1 && ok1[mq]) ? *reinterpret_cast<const uint32_t*>(sp1) : 0u);
  }

  float o[MQ][8][4] = {};
  float mx0[MQ] = {-1e30f, -1e30f}, mx1[MQ] = {-1e30f, -1e30f};
  float ls0[MQ] = {0.f, 0.f}, ls1[MQ] = {0.f, 0.f};
  uint32_t bad = 0u;
  int st = 0, nst = 2;

  for (int tile = 0; tile < tiles; ++tile) {
    if (tile + 1 < tiles) cpWait<1>(); else cpWait<0>();
    __syncthreads();
    const uint32_t base = sb + (uint32_t)(st * PQ4_M2_STG);
    const uint32_t sK = base + kOffR, sV = sK + (uint32_t)PQ4_P_KST;
    const uint32_t sSfK = sV + (uint32_t)PQ4_P_VST, sSfV = sSfK + (uint32_t)SFK_ST;
    const uint32_t sB = base + bOffS;
    const uint8_t* kpS = smem + (sK - sb);
    const uint8_t* sfkS = smem + (sSfK - sb);
    const uint8_t* vS = smem + (sV - sb);
    const uint8_t* sfvS = smem + (sSfV - sb);
    const half* bS = reinterpret_cast<const half*>(smem + (sB - sb));
    const bool tail = ((tile + 1) * BK > n);

    uint32_t kB0[4], kB1[4], kSf[4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const uint8_t* kp = kpS + (nt * 8 + g) * 48;
      kB0[nt] = *reinterpret_cast<const uint32_t*>(kp + t * 4);
      kB1[nt] = *reinterpret_cast<const uint32_t*>(kp + 16 + t * 4);
      kSf[nt] = (t == 0) ? *reinterpret_cast<const uint32_t*>(sfkS + (nt * 8 + g) * 4) : 0u;
    }

    uint32_t pa[MQ][4];
    uint32_t sfaP[MQ];
#pragma unroll
    for (int mq = 0; mq < MQ; ++mq) {
      float s[4][4];
      const int qr0 = mq * 64 + warp * 16 + g, qr1 = qr0 + 8;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int c0 = nt * 8 + t * 2;
        const float2 b0 = __half22float2(*reinterpret_cast<const half2*>(bS + qr0 * 40 + c0));
        const float2 b1 = __half22float2(*reinterpret_cast<const half2*>(bS + qr1 * 40 + c0));
        s[nt][0] = b0.x; s[nt][1] = b0.y; s[nt][2] = b1.x; s[nt][3] = b1.y;
        if (__builtin_expect(tail, 0)) {
          const int j0g = tile * BK + c0;
          if (j0g >= n) { s[nt][0] = -1e30f; s[nt][2] = -1e30f; }
          if (j0g + 1 >= n) { s[nt][1] = -1e30f; s[nt][3] = -1e30f; }
        }
        nvfp4mma(s[nt], qa[mq], kB0[nt], kB1[nt], sfaQ[mq], kSf[nt]);
      }
      if (__builtin_expect(tail, 0)) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int j0g = tile * BK + nt * 8 + t * 2;
          if (j0g >= n) { s[nt][0] = -1e30f; s[nt][2] = -1e30f; }
          if (j0g + 1 >= n) { s[nt][1] = -1e30f; s[nt][3] = -1e30f; }
        }
      }
      float z0 = -1e30f, z1 = -1e30f;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) { z0 = fmaxf(z0, fmaxf(s[nt][0], s[nt][1])); z1 = fmaxf(z1, fmaxf(s[nt][2], s[nt][3])); }
      z0 = fmaxf(z0, __shfl_xor_sync(0xFFFFFFFFu, z0, 1)); z0 = fmaxf(z0, __shfl_xor_sync(0xFFFFFFFFu, z0, 2));
      z1 = fmaxf(z1, __shfl_xor_sync(0xFFFFFFFFu, z1, 1)); z1 = fmaxf(z1, __shfl_xor_sync(0xFFFFFFFFu, z1, 2));
      const float t0 = ceilf(z0), t1 = ceilf(z1);
      if (__builtin_expect((t0 > mx0[mq] + 8.f) | (t1 > mx1[mq] + 8.f), 0)) {
        bad |= (uint32_t)(!(t0 < 65504.f)) | (uint32_t)(!(t1 < 65504.f));
        if (t0 > mx0[mq] + 8.f) {
          const float c = (mx0[mq] < -1e20f) ? 0.f : fastEx2(mx0[mq] - t0); mx0[mq] = t0;
#pragma unroll
          for (int e = 0; e < 8; ++e) { o[mq][e][0] *= c; o[mq][e][1] *= c; }
          ls0[mq] *= c;
        }
        if (t1 > mx1[mq] + 8.f) {
          const float c = (mx1[mq] < -1e20f) ? 0.f : fastEx2(mx1[mq] - t1); mx1[mq] = t1;
#pragma unroll
          for (int e = 0; e < 8; ++e) { o[mq][e][2] *= c; o[mq][e][3] *= c; }
          ls1[mq] *= c;
        }
      }
      const int c0s = max(0, min(127, 119 + (int)(fmaxf(t0, mx0[mq] - 127.f) - mx0[mq])));
      const int c1s = max(0, min(127, 119 + (int)(fmaxf(t1, mx1[mq] - 127.f) - mx1[mq])));
      sfaP[mq] = (t & 1) ? (uint32_t)c1s : (uint32_t)c0s;
      const float sh0 = fmaxf(t0 - 8.f, -65504.f), sh1 = fmaxf(t1 - 8.f, -65504.f);
      auto e2  = [&](float a, float b) { return e4m3x2(asU32(__floats2half2_rn(fastEx2(a - sh0), fastEx2(b - sh0)))); };
      auto e2b = [&](float a, float b) { return e4m3x2(asU32(__floats2half2_rn(fastEx2(a - sh1), fastEx2(b - sh1)))); };
      pa[mq][0] = e2(s[0][0], s[0][1]) | (e2(s[1][0], s[1][1]) << 16);
      pa[mq][1] = e2b(s[0][2], s[0][3]) | (e2b(s[1][2], s[1][3]) << 16);
      pa[mq][2] = e2(s[2][0], s[2][1]) | (e2(s[3][0], s[3][1]) << 16);
      pa[mq][3] = e2b(s[2][2], s[2][3]) | (e2b(s[3][2], s[3][3]) << 16);
      mx8lsum(ls0[mq], ls1[mq], pa[mq], sfaP[mq]);
    }
    // Load Vt8 once and reuse across both Q-tiles.
#pragma unroll
    for (int et = 0; et < 8; ++et) {
      const int d = et * 8 + g;
      const uint8_t* vp = vS + d * 48;
      const uint32_t vb0 = *reinterpret_cast<const uint32_t*>(vp + t * 4);
      const uint32_t vb1 = *reinterpret_cast<const uint32_t*>(vp + 16 + t * 4);
      const uint32_t sfb = (uint32_t)sfvS[d];
#pragma unroll
      for (int mq = 0; mq < MQ; ++mq) mx8mma(o[mq][et], pa[mq], vb0, vb1, sfaP[mq], sfb);
    }
    if (tile + 2 < tiles) issue(tile + 2, nst);
    if (++st == STAGES) st = 0;
    if (++nst == STAGES) nst = 0;
  }

  __syncthreads();
  if (!live) return;
  uint8_t* Os = smem + (size_t)wa * (16 * 128);
  if constexpr (OUT8) {
    uint8_t* g8Out = reinterpret_cast<uint8_t*>(out);
    const size_t rStep = outRowStride / 512u;
    const size_t iStep = outPosStride / 512u;
#pragma unroll
    for (int mq = 0; mq < MQ; ++mq) {
      const int i0 = q0 + mq * 64 + warp * 16 + g, i1 = i0 + 8;
      const uint32_t lu0 = __float_as_uint(ls0[mq]), lu1 = __float_as_uint(ls1[mq]);
      if (ok0[mq]) bad |= ((lu0 - 0x00800000u) >= 0x7F000000u);
      if (ok1[mq]) bad |= ((lu1 - 0x00800000u) >= 0x7F000000u);
      const float inv0 = 1.f / ls0[mq], inv1 = 1.f / ls1[mq];
      const half* gp0 = ok0[mq] ? (gOut + (rl * (size_t)n + (size_t)i0) * (size_t)Wd + h * D + t * 2) : nullptr;
      const half* gp1 = ok1[mq] ? (gOut + (rl * (size_t)n + (size_t)i1) * (size_t)Wd + h * D + t * 2) : nullptr;
      float x0[8], y0[8], x1[8], y1[8];
#pragma unroll
      for (int et = 0; et < 8; ++et) {
        const float2 a = gp0 ? __half22float2(*reinterpret_cast<const half2*>(gp0 + et * 8)) : float2{0.f, 0.f};
        const float2 b = gp1 ? __half22float2(*reinterpret_cast<const half2*>(gp1 + et * 8)) : float2{0.f, 0.f};
        x0[et] = o[mq][et][0] * inv0 * sigm(a.x); y0[et] = o[mq][et][1] * inv0 * sigm(a.y);
        x1[et] = o[mq][et][2] * inv1 * sigm(b.x); y1[et] = o[mq][et][3] * inv1 * sigm(b.y);
      }
      if (ok0[mq]) {
#pragma unroll
        for (int et = 0; et < 8; ++et) bad |= (uint32_t)(!(isfinite(x0[et]) && isfinite(y0[et])));
      }
      if (ok1[mq]) {
#pragma unroll
        for (int et = 0; et < 8; ++et) bad |= (uint32_t)(!(isfinite(x1[et]) && isfinite(y1[et])));
      }
      float m0a = 0.f, m0b = 0.f, m1a = 0.f, m1b = 0.f;
#pragma unroll
      for (int et = 0; et < 4; ++et) {
        m0a = fmaxf(m0a, fmaxf(fabsf(x0[et]), fabsf(y0[et])));
        m1a = fmaxf(m1a, fmaxf(fabsf(x1[et]), fabsf(y1[et])));
        m0b = fmaxf(m0b, fmaxf(fabsf(x0[et + 4]), fabsf(y0[et + 4])));
        m1b = fmaxf(m1b, fmaxf(fabsf(x1[et + 4]), fabsf(y1[et + 4])));
      }
      m0a = fmaxf(m0a, __shfl_xor_sync(0xFFFFFFFFu, m0a, 1)); m0a = fmaxf(m0a, __shfl_xor_sync(0xFFFFFFFFu, m0a, 2));
      m0b = fmaxf(m0b, __shfl_xor_sync(0xFFFFFFFFu, m0b, 1)); m0b = fmaxf(m0b, __shfl_xor_sync(0xFFFFFFFFu, m0b, 2));
      m1a = fmaxf(m1a, __shfl_xor_sync(0xFFFFFFFFu, m1a, 1)); m1a = fmaxf(m1a, __shfl_xor_sync(0xFFFFFFFFu, m1a, 2));
      m1b = fmaxf(m1b, __shfl_xor_sync(0xFFFFFFFFu, m1b, 1)); m1b = fmaxf(m1b, __shfl_xor_sync(0xFFFFFFFFu, m1b, 2));
      const uint32_t c0a = ok0[mq] ? mpfaUe8m0Of(m0a) : 127u, c0b = ok0[mq] ? mpfaUe8m0Of(m0b) : 127u;
      const uint32_t c1a = ok1[mq] ? mpfaUe8m0Of(m1a) : 127u, c1b = ok1[mq] ? mpfaUe8m0Of(m1b) : 127u;
      const float i0a = mpfaUe8m0Inv(c0a), i0b = mpfaUe8m0Inv(c0b);
      const float i1a = mpfaUe8m0Inv(c1a), i1b = mpfaUe8m0Inv(c1b);
#pragma unroll
      for (int et = 0; et < 8; ++et) {
        const float s0 = (et < 4) ? i0a : i0b;
        const float s1 = (et < 4) ? i1a : i1b;
        const int off = (((et >> 1) ^ (g & 3)) << 4) + (et & 1) * 8 + t * 2;
        *reinterpret_cast<uint16_t*>(Os + g * 64 + off) = (uint16_t)e4m3x2_f32(x0[et] * s0, y0[et] * s0);
        *reinterpret_cast<uint16_t*>(Os + (g + 8) * 64 + off) = (uint16_t)e4m3x2_f32(x1[et] * s1, y1[et] * s1);
      }
      if (t == 0 && sfG8) {
        if (ok0[mq]) {
          const size_t ri0 = rl * rStep + (size_t)i0 * iStep;
          *reinterpret_cast<uint16_t*>(sfG8 + ri0 * 16u + (size_t)h * 2u) = (uint16_t)(c0a | (c0b << 8));
        }
        if (ok1[mq]) {
          const size_t ri1 = rl * rStep + (size_t)i1 * iStep;
          *reinterpret_cast<uint16_t*>(sfG8 + ri1 * 16u + (size_t)h * 2u) = (uint16_t)(c1a | (c1b << 8));
        }
      }
      __syncwarp();
#pragma unroll
      for (int u = lane; u < 16 * 4; u += 32) {
        const int r = u >> 2, c16 = u & 3, i = q0 + mq * 64 + warp * 16 + r;
        if (i >= n) continue;
        const size_t ri = rl * rStep + (size_t)i * iStep;
        *reinterpret_cast<uint4*>(g8Out + ri * 512u + (size_t)h * D + (size_t)c16 * 16u) =
            *reinterpret_cast<const uint4*>(Os + r * 64 + ((c16 ^ (r & 3)) << 4));
      }
      if (mq + 1 < MQ) __syncwarp();
    }
    if (__any_sync(0xFFFFFFFFu, bad != 0u) && lane == 0 && pvOvf) atomicExch(pvOvf, 1u);
    return;
  }
  auto cv = [](float x, float y) {
    if constexpr (std::is_same_v<OT, half>) return __floats2half2_rn(x, y);
    else return __floats2bfloat162_rn(x, y);
  };
  using OT2 = decltype(cv(0.f, 0.f));
  constexpr uint32_t EXP_LO = std::is_same_v<OT, half> ? 0x7C00u : 0x7F80u;
  constexpr uint32_t EXP_HI = EXP_LO << 16;
#pragma unroll
  for (int mq = 0; mq < MQ; ++mq) {
    const int i0 = q0 + mq * 64 + warp * 16 + g, i1 = i0 + 8;
    const uint32_t lu0 = __float_as_uint(ls0[mq]), lu1 = __float_as_uint(ls1[mq]);
    if (ok0[mq]) bad |= ((lu0 - 0x00800000u) >= 0x7F000000u);
    if (ok1[mq]) bad |= ((lu1 - 0x00800000u) >= 0x7F000000u);
    const float inv0 = 1.f / ls0[mq], inv1 = 1.f / ls1[mq];
    const half* gp0 = ok0[mq] ? (gOut + (rl * (size_t)n + (size_t)i0) * (size_t)Wd + h * D + t * 2) : nullptr;
    const half* gp1 = ok1[mq] ? (gOut + (rl * (size_t)n + (size_t)i1) * (size_t)Wd + h * D + t * 2) : nullptr;
#pragma unroll
    for (int et = 0; et < 8; ++et) {
      const float2 a = gp0 ? __half22float2(*reinterpret_cast<const half2*>(gp0 + et * 8)) : float2{0.f, 0.f};
      const float2 b = gp1 ? __half22float2(*reinterpret_cast<const half2*>(gp1 + et * 8)) : float2{0.f, 0.f};
      const OT2 z0 = cv(o[mq][et][0] * inv0 * sigm(a.x), o[mq][et][1] * inv0 * sigm(a.y));
      const OT2 z1 = cv(o[mq][et][2] * inv1 * sigm(b.x), o[mq][et][3] * inv1 * sigm(b.y));
      const uint32_t zu0 = asU32(z0), zu1 = asU32(z1);
      if (ok0[mq]) bad |= ((zu0 & EXP_LO) == EXP_LO) | ((zu0 & EXP_HI) == EXP_HI);
      if (ok1[mq]) bad |= ((zu1 & EXP_LO) == EXP_LO) | ((zu1 & EXP_HI) == EXP_HI);
      *reinterpret_cast<OT2*>(Os + g * 128 + ((et ^ g) << 4) + t * 4) = z0;
      *reinterpret_cast<OT2*>(Os + (g + 8) * 128 + ((et ^ g) << 4) + t * 4) = z1;
    }
    __syncwarp();
#pragma unroll
    for (int u = lane; u < 16 * 8; u += 32) {
      const int r = u >> 3, c8 = u & 7, i = q0 + mq * 64 + warp * 16 + r;
      if (i >= n) continue;
      *reinterpret_cast<uint4*>(out + rl * outRowStride + (size_t)i * outPosStride + h * D + c8 * 8) =
          *reinterpret_cast<const uint4*>(Os + r * 128 + ((c8 ^ (r & 7)) << 4));
    }
    if (mq + 1 < MQ) __syncwarp();
  }
  if (__any_sync(0xFFFFFFFFu, bad != 0u) && lane == 0 && pvOvf) atomicExch(pvOvf, 1u);
#else
  (void)qPack; (void)qSf; (void)kPack; (void)kSf; (void)vt8; (void)sfV; (void)gOut;
  (void)bias; (void)biasStride; (void)out; (void)n; (void)nPad; (void)heads; (void)rows;
  (void)outRowStride; (void)outPosStride; (void)sw; (void)pvOvf; (void)sfG8;
#endif
}

#if LF_MPFA12_RR3_SM12
// Opt-in 0-BYTE Gen 7D5 schedule for mpfa64Mq2K:
//   WT=4, MQ=2, RR=3 (12 warps/SM, 384 threads, 1.5x bias reuse vs RR=2, 2x vt8 reuse),
//   zero-pad K_STR=32 / V_STR=32, XOR-swizzled B_STR=64 (0 pad, 0 bank conflicts),
//   peeled full/tail loops, cp.async.ca on bias, cp.async.cg.L2::256B on K/V/sf,
//   head-major block order (sw=-1) -> 53,952 B SMEM (< 59,520 B stock), REG<=168, STACK:0.
constexpr int RR3 = 3;
constexpr size_t PQ4_R3_RST = (size_t)BK * 32u + (size_t)D * 32u + (size_t)BK * 4u + (size_t)D;  // 3,264 B
constexpr size_t PQ4_R3_BST = (size_t)BQ2 * 64u;                                               // 8,192 B
constexpr size_t PQ4_R3_STG = (size_t)RR3 * PQ4_R3_RST + PQ4_R3_BST;                           // 17,984 B
constexpr size_t PQ4_R3_SMEM = 3u * PQ4_R3_STG;                                                // 53,952 B (< 59,520 B stock)
static_assert(PQ4_R3_SMEM <= PQ4_M2_SMEM, "RR3 zero-pad SMEM must not exceed stock");
static_assert((size_t)WARPS * RR3 * 16 * 128 <= PQ4_R3_SMEM, "RR3 epilogue fits SMEM");

#if MPFA12_DEV
__device__ __forceinline__ void cpAsync16Ca(uint32_t dst, const void* src, bool ok) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cpAsync16CgL2(uint32_t dst, const void* src, bool ok) {
  asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void decodeBlockRr3(
    size_t rowsTotal, int heads, int sw, int rg, int& hOut, size_t& rlOut, bool& liveOut, int& qtOut) {
  const unsigned perHead = (unsigned)((rowsTotal + RR3 - 1) / RR3);
  unsigned b = blockIdx.y, qt = blockIdx.x;
  if (sw > 0) {
    const unsigned nq = gridDim.x, L = blockIdx.y * nq + blockIdx.x, phb = perHead * nq;
    const unsigned r = L % phb, group = r / ((unsigned)sw * nq), within = r % ((unsigned)sw * nq);
    const unsigned left = perHead - group * (unsigned)sw, gsz = left < (unsigned)sw ? left : (unsigned)sw;
    b = (L / phb) * perHead + group * (unsigned)sw + within % gsz; qt = within / gsz;
  } else if (sw < 0) {
    b = (blockIdx.y % (unsigned)heads) * perHead + blockIdx.y / (unsigned)heads; qt = blockIdx.x;
  }
  hOut = (int)(b / perHead);
  rlOut = (size_t)(b % perHead) * RR3 + (size_t)rg;
  liveOut = rlOut < rowsTotal;
  if (!liveOut) rlOut = rowsTotal - 1;
  qtOut = (int)qt;
}
#endif

template <class OT, bool OUT8 = false>
__global__ void __launch_bounds__(WARPS * RR3 * 32, 1)
mpfa64Mq2Rr3K(const uint8_t* __restrict__ qPack, const uint8_t* __restrict__ qSf,
              const uint8_t* __restrict__ kPack, const uint8_t* __restrict__ kSf,
              const uint8_t* __restrict__ vt8, const uint8_t* __restrict__ sfV,
              const half* __restrict__ gOut, const half* __restrict__ bias, int biasStride,
              OT* __restrict__ out, int n, int nPad, int heads, size_t rows,
              size_t outRowStride, size_t outPosStride, int sw, unsigned* __restrict__ pvOvf,
              uint8_t* __restrict__ sfG8 = nullptr) {
#if MPFA12_DEV
  constexpr int K_BYTES = 32, SF_BYTES = 4, STAGES = 3, MQ = 2, NTH = WARPS * RR3 * 32;
  constexpr size_t K_ST_G = (size_t)BK * K_BYTES;
  constexpr size_t V_ST_G = (size_t)D * BK;
  constexpr size_t SFK_ST = (size_t)BK * SF_BYTES;
  constexpr size_t SFV_ST = (size_t)D;

  extern __shared__ __align__(16) uint8_t smem[];
  const uint32_t sb = su(smem);
  const int tid = (int)threadIdx.x, wa = tid >> 5;
  const int rg = wa / WARPS, warp = wa % WARPS, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3, tr = (warp << 5) | lane;
  const int Wd = heads * D, tiles = nPad / BK;

  int h, qt0; size_t rl; bool live;
  decodeBlockRr3(rows, heads, sw, rg, h, rl, live, qt0);
  const int q0 = qt0 * BQ2;
  const size_t rh = rl * (size_t)heads + (size_t)h;
  const uint32_t kOffR = (uint32_t)(rg * PQ4_R3_RST), bOffS = (uint32_t)(RR3 * PQ4_R3_RST);
  const half* bH = bias + (size_t)h * (size_t)n * (size_t)biasStride;

  auto issue = [&](int tile, int st) {
    const uint32_t base = sb + (uint32_t)(st * PQ4_R3_STG);
    const uint32_t sK = base + kOffR, sV = sK + (uint32_t)K_ST_G;
    const uint32_t sSfK = sV + (uint32_t)V_ST_G, sSfV = sSfK + (uint32_t)SFK_ST;
    const uint32_t sB = base + bOffS;
    const int j0 = tile * BK;
    const uint8_t* kpBase = kPack + (rh * (size_t)nPad + (size_t)j0) * K_BYTES;
    const uint8_t* vpBase = vt8 + (rh * (size_t)tiles + (size_t)tile) * V_ST_G;
    if (tr < (int)(K_ST_G / 16)) cpAsync16CgL2(sK + tr * 16, kpBase + tr * 16, live);
    if (tr < (int)(V_ST_G / 16)) cpAsync16CgL2(sV + tr * 16, vpBase + tr * 16, live);
    if (tr < (int)(SFK_ST / 16)) cpAsync16CgL2(sSfK + tr * 16, kSf + (rh * (size_t)nPad + (size_t)j0) * SF_BYTES + tr * 16, live);
    if (tr < (int)(SFV_ST / 16)) cpAsync16CgL2(sSfV + tr * 16, sfV + (rh * (size_t)tiles + (size_t)tile) * D + tr * 16, live);
    const int qi0 = tid >> 2, c8 = tid & 3;
    constexpr int Q_STEP = NTH / 4;
#pragma unroll
    for (int qi = qi0; qi < BQ2; qi += Q_STEP) {
      const bool bOk = (q0 + qi < n) && (j0 + c8 * 8 < n);
      cpAsync16Ca(sB + qi * 64 + (c8 ^ ((qi >> 1) & 3)) * 16,
                  bOk ? (bH + (size_t)(q0 + qi) * biasStride + j0 + c8 * 8) : bH, bOk);
    }
    cpCommit();
  };

  if (tiles > 0) issue(0, 0);
  if (tiles > 1) issue(1, 1);

  uint32_t qa[MQ][4], sfaQ[MQ];
  auto isOk = [&](int mq, int off) { return live && (q0 + mq * 64 + warp * 16 + g + off < n); };
#pragma unroll
  for (int mq = 0; mq < MQ; ++mq) {
    const int i0 = q0 + mq * 64 + warp * 16 + g, i1 = i0 + 8;
    const uint8_t* qp0 = qPack + (rh * (size_t)nPad + (size_t)(isOk(mq, 0) ? i0 : 0)) * K_BYTES;
    const uint8_t* qp1 = qPack + (rh * (size_t)nPad + (size_t)(isOk(mq, 8) ? i1 : 0)) * K_BYTES;
    const uint8_t* sp0 = qSf + (rh * (size_t)nPad + (size_t)(isOk(mq, 0) ? i0 : 0)) * SF_BYTES;
    const uint8_t* sp1 = qSf + (rh * (size_t)nPad + (size_t)(isOk(mq, 8) ? i1 : 0)) * SF_BYTES;
    qa[mq][0] = isOk(mq, 0) ? *reinterpret_cast<const uint32_t*>(qp0 + t * 4) : 0u;
    qa[mq][1] = isOk(mq, 8) ? *reinterpret_cast<const uint32_t*>(qp1 + t * 4) : 0u;
    qa[mq][2] = isOk(mq, 0) ? *reinterpret_cast<const uint32_t*>(qp0 + 16 + t * 4) : 0u;
    qa[mq][3] = isOk(mq, 8) ? *reinterpret_cast<const uint32_t*>(qp1 + 16 + t * 4) : 0u;
    sfaQ[mq] = (t == 0 && isOk(mq, 0)) ? *reinterpret_cast<const uint32_t*>(sp0) : ((t == 1 && isOk(mq, 8)) ? *reinterpret_cast<const uint32_t*>(sp1) : 0u);
  }

  float o[MQ][8][4] = {};
  float mx0[MQ] = {-1e30f, -1e30f}, mx1[MQ] = {-1e30f, -1e30f}, ls0[MQ] = {0.f, 0.f}, ls1[MQ] = {0.f, 0.f};
  uint32_t bad = 0u;
  int st = 0, nst = 2;

  auto stepTile = [&](int tile, bool isTail) {
    if (tile + 1 < tiles) cpWait<1>(); else cpWait<0>();
    __syncthreads();
    const uint32_t base = sb + (uint32_t)(st * PQ4_R3_STG);
    const uint32_t sK = base + kOffR, sV = sK + (uint32_t)K_ST_G;
    const uint32_t sSfK = sV + (uint32_t)V_ST_G, sSfV = sSfK + (uint32_t)SFK_ST;
    const uint32_t sB = base + bOffS;
    const uint8_t* kpS = smem + (sK - sb);
    const uint8_t* sfkS = smem + (sSfK - sb);
    const uint8_t* vS = smem + (sV - sb);
    const uint8_t* sfvS = smem + (sSfV - sb);
    const half* bS = reinterpret_cast<const half*>(smem + (sB - sb));

    uint32_t kB0[4], kB1[4], kSf[4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const uint8_t* kp = kpS + ((nt * 8 + g) << 5);
      kB0[nt] = *reinterpret_cast<const uint32_t*>(kp + t * 4);
      kB1[nt] = *reinterpret_cast<const uint32_t*>(kp + 16 + t * 4);
      kSf[nt] = (t == 0) ? *reinterpret_cast<const uint32_t*>(sfkS + (nt * 8 + g) * 4) : 0u;
    }

    uint32_t pa[MQ][4], sfaP[MQ];
#pragma unroll
    for (int mq = 0; mq < MQ; ++mq) {
      float s[4][4];
      const int qr0 = mq * 64 + warp * 16 + g, qr1 = qr0 + 8;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int c0 = (nt ^ (g >> 1)) * 8 + t * 2;
        const float2 b0 = __half22float2(*reinterpret_cast<const half2*>(bS + qr0 * 32 + c0));
        const float2 b1 = __half22float2(*reinterpret_cast<const half2*>(bS + qr1 * 32 + c0));
        s[nt][0] = b0.x; s[nt][1] = b0.y; s[nt][2] = b1.x; s[nt][3] = b1.y;
        nvfp4mma(s[nt], qa[mq], kB0[nt], kB1[nt], sfaQ[mq], kSf[nt]);
      }
      if (isTail) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int j0g = tile * BK + nt * 8 + t * 2;
          if (j0g >= n) { s[nt][0] = -1e30f; s[nt][2] = -1e30f; }
          if (j0g + 1 >= n) { s[nt][1] = -1e30f; s[nt][3] = -1e30f; }
        }
      }
      float z0 = -1e30f, z1 = -1e30f;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) { z0 = fmaxf(z0, fmaxf(s[nt][0], s[nt][1])); z1 = fmaxf(z1, fmaxf(s[nt][2], s[nt][3])); }
      z0 = fmaxf(z0, __shfl_xor_sync(0xFFFFFFFFu, z0, 1)); z0 = fmaxf(z0, __shfl_xor_sync(0xFFFFFFFFu, z0, 2));
      z1 = fmaxf(z1, __shfl_xor_sync(0xFFFFFFFFu, z1, 1)); z1 = fmaxf(z1, __shfl_xor_sync(0xFFFFFFFFu, z1, 2));
      const float t0 = ceilf(z0), t1 = ceilf(z1);
      if (__builtin_expect((t0 > mx0[mq] + 8.f) | (t1 > mx1[mq] + 8.f), 0)) {
        bad |= (uint32_t)(!(t0 < 65504.f)) | (uint32_t)(!(t1 < 65504.f));
        if (t0 > mx0[mq] + 8.f) {
          const float c = (mx0[mq] < -1e20f) ? 0.f : fastEx2(mx0[mq] - t0); mx0[mq] = t0;
#pragma unroll
          for (int e = 0; e < 8; ++e) { o[mq][e][0] *= c; o[mq][e][1] *= c; }
          ls0[mq] *= c;
        }
        if (t1 > mx1[mq] + 8.f) {
          const float c = (mx1[mq] < -1e20f) ? 0.f : fastEx2(mx1[mq] - t1); mx1[mq] = t1;
#pragma unroll
          for (int e = 0; e < 8; ++e) { o[mq][e][2] *= c; o[mq][e][3] *= c; }
          ls1[mq] *= c;
        }
      }
      const int c0s = max(0, min(127, 119 + (int)(fmaxf(t0, mx0[mq] - 127.f) - mx0[mq])));
      const int c1s = max(0, min(127, 119 + (int)(fmaxf(t1, mx1[mq] - 127.f) - mx1[mq])));
      sfaP[mq] = (t & 1) ? (uint32_t)c1s : (uint32_t)c0s;
      const float sh0 = fmaxf(t0 - 8.f, -65504.f), sh1 = fmaxf(t1 - 8.f, -65504.f);
      auto e2  = [&](float a, float b) { return e4m3x2(asU32(__floats2half2_rn(fastEx2(a - sh0), fastEx2(b - sh0)))); };
      auto e2b = [&](float a, float b) { return e4m3x2(asU32(__floats2half2_rn(fastEx2(a - sh1), fastEx2(b - sh1)))); };
      pa[mq][0] = e2(s[0][0], s[0][1]) | (e2(s[1][0], s[1][1]) << 16);
      pa[mq][1] = e2b(s[0][2], s[0][3]) | (e2b(s[1][2], s[1][3]) << 16);
      pa[mq][2] = e2(s[2][0], s[2][1]) | (e2(s[3][0], s[3][1]) << 16);
      pa[mq][3] = e2b(s[2][2], s[2][3]) | (e2b(s[3][2], s[3][3]) << 16);
      mx8lsum(ls0[mq], ls1[mq], pa[mq], sfaP[mq]);
    }
#pragma unroll
    for (int et = 0; et < 8; ++et) {
      const int d = et * 8 + g;
      const uint8_t* vp = vS + (d << 5);
      const uint32_t vb0 = *reinterpret_cast<const uint32_t*>(vp + t * 4);
      const uint32_t vb1 = *reinterpret_cast<const uint32_t*>(vp + 16 + t * 4);
      const uint32_t sfb = (uint32_t)sfvS[d];
#pragma unroll
      for (int mq = 0; mq < MQ; ++mq) mx8mma(o[mq][et], pa[mq], vb0, vb1, sfaP[mq], sfb);
    }
    if (tile + 2 < tiles) issue(tile + 2, nst);
    if (++st == STAGES) st = 0;
    if (++nst == STAGES) nst = 0;
  };

  const int fullTiles = n / BK;
  for (int tile = 0; tile < fullTiles; ++tile) stepTile(tile, false);
  for (int tile = fullTiles; tile < tiles; ++tile) stepTile(tile, true);

  __syncthreads();
  if (!live) return;
  uint8_t* Os = smem + (size_t)wa * (16 * 128);
  if constexpr (OUT8) {
    uint8_t* g8Out = reinterpret_cast<uint8_t*>(out);
    const size_t rStep = outRowStride / 512u, iStep = outPosStride / 512u;
#pragma unroll
    for (int mq = 0; mq < MQ; ++mq) {
      const int i0 = q0 + mq * 64 + warp * 16 + g, i1 = i0 + 8;
      const uint32_t lu0 = __float_as_uint(ls0[mq]), lu1 = __float_as_uint(ls1[mq]);
      if (isOk(mq, 0)) bad |= ((lu0 - 0x00800000u) >= 0x7F000000u);
      if (isOk(mq, 8)) bad |= ((lu1 - 0x00800000u) >= 0x7F000000u);
      const float inv0 = 1.f / ls0[mq], inv1 = 1.f / ls1[mq];
      const half* gp0 = isOk(mq, 0) ? (gOut + (rl * (size_t)n + (size_t)i0) * (size_t)Wd + h * D + t * 2) : nullptr;
      const half* gp1 = isOk(mq, 8) ? (gOut + (rl * (size_t)n + (size_t)i1) * (size_t)Wd + h * D + t * 2) : nullptr;
      float x0[8], y0[8], x1[8], y1[8];
#pragma unroll
      for (int et = 0; et < 8; ++et) {
        const float2 a = gp0 ? __half22float2(*reinterpret_cast<const half2*>(gp0 + et * 8)) : float2{0.f, 0.f};
        const float2 b = gp1 ? __half22float2(*reinterpret_cast<const half2*>(gp1 + et * 8)) : float2{0.f, 0.f};
        x0[et] = o[mq][et][0] * inv0 * sigm(a.x); y0[et] = o[mq][et][1] * inv0 * sigm(a.y);
        x1[et] = o[mq][et][2] * inv1 * sigm(b.x); y1[et] = o[mq][et][3] * inv1 * sigm(b.y);
      }
      if (isOk(mq, 0)) {
#pragma unroll
        for (int et = 0; et < 8; ++et) bad |= (uint32_t)(!(isfinite(x0[et]) && isfinite(y0[et])));
      }
      if (isOk(mq, 8)) {
#pragma unroll
        for (int et = 0; et < 8; ++et) bad |= (uint32_t)(!(isfinite(x1[et]) && isfinite(y1[et])));
      }
      float m0a = 0.f, m0b = 0.f, m1a = 0.f, m1b = 0.f;
#pragma unroll
      for (int et = 0; et < 4; ++et) {
        m0a = fmaxf(m0a, fmaxf(fabsf(x0[et]), fabsf(y0[et])));
        m1a = fmaxf(m1a, fmaxf(fabsf(x1[et]), fabsf(y1[et])));
        m0b = fmaxf(m0b, fmaxf(fabsf(x0[et + 4]), fabsf(y0[et + 4])));
        m1b = fmaxf(m1b, fmaxf(fabsf(x1[et + 4]), fabsf(y1[et + 4])));
      }
      m0a = fmaxf(m0a, __shfl_xor_sync(0xFFFFFFFFu, m0a, 1)); m0a = fmaxf(m0a, __shfl_xor_sync(0xFFFFFFFFu, m0a, 2));
      m0b = fmaxf(m0b, __shfl_xor_sync(0xFFFFFFFFu, m0b, 1)); m0b = fmaxf(m0b, __shfl_xor_sync(0xFFFFFFFFu, m0b, 2));
      m1a = fmaxf(m1a, __shfl_xor_sync(0xFFFFFFFFu, m1a, 1)); m1a = fmaxf(m1a, __shfl_xor_sync(0xFFFFFFFFu, m1a, 2));
      m1b = fmaxf(m1b, __shfl_xor_sync(0xFFFFFFFFu, m1b, 1)); m1b = fmaxf(m1b, __shfl_xor_sync(0xFFFFFFFFu, m1b, 2));
      const uint32_t c0a = isOk(mq, 0) ? mpfaUe8m0Of(m0a) : 127u, c0b = isOk(mq, 0) ? mpfaUe8m0Of(m0b) : 127u;
      const uint32_t c1a = isOk(mq, 8) ? mpfaUe8m0Of(m1a) : 127u, c1b = isOk(mq, 8) ? mpfaUe8m0Of(m1b) : 127u;
      const float i0a = mpfaUe8m0Inv(c0a), i0b = mpfaUe8m0Inv(c0b);
      const float i1a = mpfaUe8m0Inv(c1a), i1b = mpfaUe8m0Inv(c1b);
#pragma unroll
      for (int et = 0; et < 8; ++et) {
        const float s0 = (et < 4) ? i0a : i0b;
        const float s1 = (et < 4) ? i1a : i1b;
        const int off = (((et >> 1) ^ (g & 3)) << 4) + (et & 1) * 8 + t * 2;
        *reinterpret_cast<uint16_t*>(Os + g * 64 + off) = (uint16_t)e4m3x2_f32(x0[et] * s0, y0[et] * s0);
        *reinterpret_cast<uint16_t*>(Os + (g + 8) * 64 + off) = (uint16_t)e4m3x2_f32(x1[et] * s1, y1[et] * s1);
      }
      if (t == 0 && sfG8) {
        if (isOk(mq, 0)) {
          const size_t ri0 = rl * rStep + (size_t)i0 * iStep;
          *reinterpret_cast<uint16_t*>(sfG8 + ri0 * 16u + (size_t)h * 2u) = (uint16_t)(c0a | (c0b << 8));
        }
        if (isOk(mq, 8)) {
          const size_t ri1 = rl * rStep + (size_t)i1 * iStep;
          *reinterpret_cast<uint16_t*>(sfG8 + ri1 * 16u + (size_t)h * 2u) = (uint16_t)(c1a | (c1b << 8));
        }
      }
      __syncwarp();
#pragma unroll
      for (int u = lane; u < 16 * 4; u += 32) {
        const int r = u >> 2, c16 = u & 3, i = q0 + mq * 64 + warp * 16 + r;
        if (i >= n) continue;
        const size_t ri = rl * rStep + (size_t)i * iStep;
        *reinterpret_cast<uint4*>(g8Out + ri * 512u + (size_t)h * D + (size_t)c16 * 16u) =
            *reinterpret_cast<const uint4*>(Os + r * 64 + ((c16 ^ (r & 3)) << 4));
      }
      if (mq + 1 < MQ) __syncwarp();
    }
    if (__any_sync(0xFFFFFFFFu, bad != 0u) && lane == 0 && pvOvf) atomicExch(pvOvf, 1u);
    return;
  }
  auto cv = [](float x, float y) {
    if constexpr (std::is_same_v<OT, half>) return __floats2half2_rn(x, y);
    else return __floats2bfloat162_rn(x, y);
  };
  using OT2 = decltype(cv(0.f, 0.f));
  constexpr uint32_t EXP_LO = std::is_same_v<OT, half> ? 0x7C00u : 0x7F80u;
  constexpr uint32_t EXP_HI = EXP_LO << 16;
#pragma unroll
  for (int mq = 0; mq < MQ; ++mq) {
    const int i0 = q0 + mq * 64 + warp * 16 + g, i1 = i0 + 8;
    const uint32_t lu0 = __float_as_uint(ls0[mq]), lu1 = __float_as_uint(ls1[mq]);
    if (isOk(mq, 0)) bad |= ((lu0 - 0x00800000u) >= 0x7F000000u);
    if (isOk(mq, 8)) bad |= ((lu1 - 0x00800000u) >= 0x7F000000u);
    const float inv0 = 1.f / ls0[mq], inv1 = 1.f / ls1[mq];
    const half* gp0 = isOk(mq, 0) ? (gOut + (rl * (size_t)n + (size_t)i0) * (size_t)Wd + h * D + t * 2) : nullptr;
    const half* gp1 = isOk(mq, 8) ? (gOut + (rl * (size_t)n + (size_t)i1) * (size_t)Wd + h * D + t * 2) : nullptr;
#pragma unroll
    for (int et = 0; et < 8; ++et) {
      const float2 a = gp0 ? __half22float2(*reinterpret_cast<const half2*>(gp0 + et * 8)) : float2{0.f, 0.f};
      const float2 b = gp1 ? __half22float2(*reinterpret_cast<const half2*>(gp1 + et * 8)) : float2{0.f, 0.f};
      const OT2 z0 = cv(o[mq][et][0] * inv0 * sigm(a.x), o[mq][et][1] * inv0 * sigm(a.y));
      const OT2 z1 = cv(o[mq][et][2] * inv1 * sigm(b.x), o[mq][et][3] * inv1 * sigm(b.y));
      const uint32_t zu0 = asU32(z0), zu1 = asU32(z1);
      if (isOk(mq, 0)) bad |= ((zu0 & EXP_LO) == EXP_LO) | ((zu0 & EXP_HI) == EXP_HI);
      if (isOk(mq, 8)) bad |= ((zu1 & EXP_LO) == EXP_LO) | ((zu1 & EXP_HI) == EXP_HI);
      *reinterpret_cast<OT2*>(Os + g * 128 + ((et ^ g) << 4) + t * 4) = z0;
      *reinterpret_cast<OT2*>(Os + (g + 8) * 128 + ((et ^ g) << 4) + t * 4) = z1;
    }
    __syncwarp();
#pragma unroll
    for (int u = lane; u < 16 * 8; u += 32) {
      const int r = u >> 3, c8 = u & 7, i = q0 + mq * 64 + warp * 16 + r;
      if (i >= n) continue;
      *reinterpret_cast<uint4*>(out + rl * outRowStride + (size_t)i * outPosStride + h * D + c8 * 8) =
          *reinterpret_cast<const uint4*>(Os + r * 128 + ((c8 ^ (r & 7)) << 4));
    }
    if (mq + 1 < MQ) __syncwarp();
  }
  if (__any_sync(0xFFFFFFFFu, bad != 0u) && lane == 0 && pvOvf) atomicExch(pvOvf, 1u);
#else
  (void)qPack; (void)qSf; (void)kPack; (void)kSf; (void)vt8; (void)sfV; (void)gOut;
  (void)bias; (void)biasStride; (void)out; (void)n; (void)nPad; (void)heads; (void)rows;
  (void)outRowStride; (void)outPosStride; (void)sw; (void)pvOvf; (void)sfG8;
#endif
}
#endif  // LF_MPFA12_RR3_SM12

bool geforce12(cudaStream_t stream, bool proOnly) {
  static std::array<std::atomic<int>, 64> cache{};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (dev < 0 || dev >= 64) return false;
  // 0 means unknown. Cache the actual card class, never the caller's
  // filter. An early PRO probe must not rule out a later GeForce job.
  const int cached = cache[dev].load(std::memory_order_acquire);
  if (cached) return cached == 188 || (!proOnly && cached == 170);
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (cap != cudaStreamCaptureStatusNone) return false;
  cudaDeviceProp p{};
  if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  int card = -1;
  if (p.major == 12 && p.minor == 0) {
    if (p.multiProcessorCount == 170 && std::strstr(p.name, "GeForce")) card = 170;
#if LF_IF2_PRO188_SM12
    if (p.multiProcessorCount == 188 && std::strstr(p.name, "PRO 6000") &&
        (std::strstr(p.name, "Workstation") || std::strstr(p.name, "Server Edition"))) card = 188;
#endif
  }
  cache[dev].store(card, std::memory_order_release);
  return card == 188 || (!proOnly && card == 170);
}

bool ready(cudaStream_t stream) {
  static std::array<std::atomic<int>, 64> cache{};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (dev < 0 || dev >= 64) return false;
  const int v = cache[dev].load(std::memory_order_acquire) - 1;
  if (v >= 0) return v != 0;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (cap != cudaStreamCaptureStatusNone) return false;
  if (!geforce12(stream)) {
    cache[dev].store(1, std::memory_order_release);
    return false;
  }
  cudaFuncAttributes p{};
  if (cudaFuncGetAttributes(&p, mpfa12ProbeK) != cudaSuccess) {
    (void)cudaGetLastError();
    cache[dev].store(1, std::memory_order_release);
    return false;
  }
  if (p.maxThreadsPerBlock != 32 || p.binaryVersion < 120) {
    cache[dev].store(1, std::memory_order_release);
    return false;
  }
#if LF_MPFA12_RR3_SM12
  auto checkRr3 = [](auto k) {
    cudaFuncAttributes a{};
    if (cudaFuncGetAttributes(&a, k) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    if (a.ptxVersion < 120 || a.binaryVersion < 120 || a.numRegs <= 0 ||
        a.maxThreadsPerBlock < WARPS * RR3 * 32 || a.sharedSizeBytes > PQ4_R3_SMEM) {
      return false;
    }
    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)PQ4_R3_SMEM) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    return true;
  };
  const bool ok = checkRr3(mpfa64Mq2Rr3K<__nv_bfloat16, false>) &&
                  checkRr3(mpfa64Mq2Rr3K<__nv_bfloat16, true>) &&
                  checkRr3(mpfa64Mq2Rr3K<half, false>) &&
                  checkRr3(mpfa64Mq2Rr3K<half, true>);
#else
  auto checkK = [](auto k) {
    cudaFuncAttributes a{};
    if (cudaFuncGetAttributes(&a, k) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    if (a.ptxVersion < 120 || a.binaryVersion < 120 || a.numRegs <= 0 ||
        a.maxThreadsPerBlock < WARPS * RR * 32 || a.sharedSizeBytes > PQ4_M2_SMEM) {
      return false;
    }
    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)PQ4_M2_SMEM) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    return true;
  };
  const bool ok = checkK(mpfa64Mq2K<__nv_bfloat16, false>) &&
                  checkK(mpfa64Mq2K<__nv_bfloat16, true>) &&
                  checkK(mpfa64Mq2K<half, false>) &&
                  checkK(mpfa64Mq2K<half, true>);
#endif
  cache[dev].store(ok ? 2 : 1, std::memory_order_release);
  return ok;
}

template <class OT>
static void launchImpl(const Buffers& b, const half* bias, int biasStride, OT* out,
                       size_t outRowStride, size_t outPosStride, int sw, unsigned* pvOvf,
                       cudaStream_t stream, uint8_t* sfG8) {
#if LF_MPFA12_RR3_SM12
  (void)sw;
  const size_t per = (size_t)(65535 / b.heads) * RR3;
  const int tiles = b.nPad / BK;
  for (size_t at = 0; at < b.rows; at += per) {
    const size_t r = std::min(per, b.rows - at);
    const size_t rhOff = at * (size_t)b.heads;
    dim3 grid2((unsigned)((b.n + BQ2 - 1) / BQ2), (unsigned)((r + RR3 - 1) / RR3 * b.heads));
    if (sfG8) {
      mpfa64Mq2Rr3K<OT, true><<<grid2, WARPS * RR3 * 32, PQ4_R3_SMEM, stream>>>(
          b.qPack + rhOff * b.nPad * 32, b.qSf + rhOff * b.nPad * 4,
          b.kPack + rhOff * b.nPad * 32, b.kSf + rhOff * b.nPad * 4,
          b.vt8 + rhOff * tiles * D * BK, b.sfV + rhOff * tiles * D,
          b.gOut + at * b.n * b.heads * D, bias, biasStride,
          out + at * outRowStride, b.n, b.nPad, b.heads, r, outRowStride, outPosStride, -1, pvOvf,
          sfG8 + at * (outRowStride / 512u) * 16u);
    } else {
      mpfa64Mq2Rr3K<OT, false><<<grid2, WARPS * RR3 * 32, PQ4_R3_SMEM, stream>>>(
          b.qPack + rhOff * b.nPad * 32, b.qSf + rhOff * b.nPad * 4,
          b.kPack + rhOff * b.nPad * 32, b.kSf + rhOff * b.nPad * 4,
          b.vt8 + rhOff * tiles * D * BK, b.sfV + rhOff * tiles * D,
          b.gOut + at * b.n * b.heads * D, bias, biasStride,
          out + at * outRowStride, b.n, b.nPad, b.heads, r, outRowStride, outPosStride, -1, pvOvf, nullptr);
    }
  }
#else
  const size_t per = (size_t)(65535 / b.heads) * RR;
  const int tiles = b.nPad / BK;
  for (size_t at = 0; at < b.rows; at += per) {
    const size_t r = std::min(per, b.rows - at);
    const size_t rhOff = at * (size_t)b.heads;
    dim3 grid2((unsigned)((b.n + BQ2 - 1) / BQ2), (unsigned)((r + RR - 1) / RR * b.heads));
    if (sfG8) {
      mpfa64Mq2K<OT, true><<<grid2, WARPS * RR * 32, PQ4_M2_SMEM, stream>>>(
          b.qPack + rhOff * b.nPad * 32, b.qSf + rhOff * b.nPad * 4,
          b.kPack + rhOff * b.nPad * 32, b.kSf + rhOff * b.nPad * 4,
          b.vt8 + rhOff * tiles * D * BK, b.sfV + rhOff * tiles * D,
          b.gOut + at * b.n * b.heads * D, bias, biasStride,
          out + at * outRowStride, b.n, b.nPad, b.heads, r, outRowStride, outPosStride, sw, pvOvf,
          sfG8 + at * (outRowStride / 512u) * 16u);
    } else {
      mpfa64Mq2K<OT, false><<<grid2, WARPS * RR * 32, PQ4_M2_SMEM, stream>>>(
          b.qPack + rhOff * b.nPad * 32, b.qSf + rhOff * b.nPad * 4,
          b.kPack + rhOff * b.nPad * 32, b.kSf + rhOff * b.nPad * 4,
          b.vt8 + rhOff * tiles * D * BK, b.sfV + rhOff * tiles * D,
          b.gOut + at * b.n * b.heads * D, bias, biasStride,
          out + at * outRowStride, b.n, b.nPad, b.heads, r, outRowStride, outPosStride, sw, pvOvf, nullptr);
    }
  }
#endif
}

void launchAttnBf16(const Buffers& b, const half* bias, int biasStride, __nv_bfloat16* out,
                    size_t outRowStride, size_t outPosStride, int sw, unsigned* pvOvf,
                    cudaStream_t stream, uint8_t* sfG8) {
  launchImpl<__nv_bfloat16>(b, bias, biasStride, out, outRowStride, outPosStride, sw, pvOvf, stream, sfG8);
}
void launchAttnHalf(const Buffers& b, const half* bias, int biasStride, half* out,
                    size_t outRowStride, size_t outPosStride, int sw, unsigned* pvOvf,
                    cudaStream_t stream, uint8_t* sfG8) {
  launchImpl<half>(b, bias, biasStride, out, outRowStride, outPosStride, sw, pvOvf, stream, sfG8);
}
}  // namespace mpfa12
#endif
