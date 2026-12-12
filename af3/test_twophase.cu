// tokUp90K standalone: gated add + adaptive LayerNorm (e4m3 x16) + the 768 -> 3,072 widening (e4m3 wgmma) + SwiGLU (e4m3 x4),
// one kernel, a CTA a (64-row tile, 64-pair column chunk) - against the three launches it would replace
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cublasLt.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <chrono>
#include <array>
#define DEVI __device__ __forceinline__
constexpr int C = 768, I = 1536, NCH = I / 64, NTHR = 384;
constexpr int A_B = 6 * 8192, W_B = 6 * 16384, SMEM = A_B + W_B + 64 + 1024;
constexpr float EPS = 1e-5f;
struct Params { CUtensorMap mw, ma; const uint8_t* tn8pad; const float* act; const half* att; const half* gate; const half* scale; const half* shift; uint8_t* out;
                int rows, period, ldg, lds; float e8a, inv, e8o; int mode; };
DEVI uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVI void barInit(uint64_t* b, uint32_t c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(b)), "r"(c) : "memory"); }
DEVI void barExpect(uint64_t* b, uint32_t bytes) { asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" :: "r"(su(b)), "r"(bytes) : "memory"); }
DEVI void barWait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok) asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"(su(b)), "r"(phase) : "memory");
}
DEVI void tma3(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n" :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
DEVI void wgFence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEVI void wgCommit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
DEVI void wgWait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
DEVI uint64_t desc(uint32_t a) { return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62); }
DEVI uint32_t swz(uint32_t row, uint32_t colByte) { return row * 128u + ((((colByte >> 4) ^ (row & 7u)) << 4) | (colByte & 15u)); }
DEVI uint32_t e8x2(float lo, float hi) { unsigned short r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo)); return r; }
DEVI float sigm(float x) { return 1.f / (1.f + __expf(-x)); }
DEVI float sigmH(float x) { float t; asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x)); return fmaf(0.5f, t, 0.5f); }
template <int OFF>
DEVI void mmaSS8(float (&d)[64], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  asm volatile(
    "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %64, %68;\nadd.u32 lb, %66, %68;\n"
    "mov.b64 da, {la, %65};\nmov.b64 db, {lb, %67};\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, da, db, 1, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFF >> 4));
}

template <int S, int... Ks> DEVI void slab_(float (&acc)[64], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  (mmaSS8<Ks * 32>(acc, alo, ahi, blo, bhi), ...);
}
__global__ void __launch_bounds__(NTHR, 1) tokUp90K(const __grid_constant__ Params p) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  uint8_t* sA = smem; uint8_t* sW = smem + A_B;
  uint64_t* bar = reinterpret_cast<uint64_t*>(sW + W_B);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int tile = blockIdx.x / NCH, ch = blockIdx.x % NCH;
  if (tid == 0) { barInit(bar, 1); asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
  __syncthreads();
  if (tid == 0) {
    barExpect(bar, (p.mode & 8) ? W_B + A_B : W_B);
    if (p.mode & 8) for (int s = 0; s < 6; ++s) tma3(su(sA) + s * 8192, &p.ma, bar, 128 * s, tile * 64, 0);
#pragma unroll
    for (int s = 0; s < 6; ++s) tma3(su(sW) + s * 16384, &p.mw, bar, 128 * s, 0, ch);
  }
  // ---- the rows: a warp a row, 24 channels a lane
  if (!(p.mode & 8)) for (int r = warp; r < 64; r += NTHR / 32) {
    const int row = tile * 64 + r;
    uint2 o[3] = {make_uint2(0, 0), make_uint2(0, 0), make_uint2(0, 0)};
    if (row < p.rows && !(p.mode & 1)) {
      const int pr = row < p.period ? row : row % p.period;
      float v[24]; float s = 0.f, ss = 0.f;
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        const int c = j * 256 + lane * 8;
        const float4 x0 = *(const float4*)(p.act + (size_t)row * C + c), x1 = *(const float4*)(p.act + (size_t)row * C + c + 4);
        const uint4 y8 = __ldg(reinterpret_cast<const uint4*>(p.att + (size_t)row * C + c));
        const uint4 g8 = __ldg(reinterpret_cast<const uint4*>(p.gate + (size_t)pr * p.ldg + c));
        const half2* yh = (const half2*)&y8; const half2* gh = (const half2*)&g8;
        const float xs[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 y = __half22float2(yh[e]), g = __half22float2(gh[e]);
          const float u0 = xs[2 * e] + y.x * sigm(g.x), u1 = xs[2 * e + 1] + y.y * sigm(g.y);
          v[j * 8 + 2 * e] = u0; v[j * 8 + 2 * e + 1] = u1; s += u0 + u1; ss += u0 * u0 + u1 * u1;
        }
      }
#pragma unroll
      for (int k = 16; k; k >>= 1) { s += __shfl_xor_sync(~0u, s, k); ss += __shfl_xor_sync(~0u, ss, k); }
      const float mean = s * (1.f / C), inv = rsqrtf(fmaxf(ss * (1.f / C) - mean * mean, 0.f) + EPS);
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        const int c = j * 256 + lane * 8;
        const uint4 sc8 = __ldg(reinterpret_cast<const uint4*>(p.scale + (size_t)pr * p.lds + c));
        const uint4 sh8 = __ldg(reinterpret_cast<const uint4*>(p.shift + (size_t)pr * p.lds + c));
        const half2* sc = (const half2*)&sc8; const half2* sh = (const half2*)&sh8;
        uint32_t w[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 a = __half22float2(sc[e]), b = __half22float2(sh[e]);
          w[e] = e8x2((sigmH(a.x) * ((v[j * 8 + 2 * e] - mean) * inv) + b.x) * p.e8a, (sigmH(a.y) * ((v[j * 8 + 2 * e + 1] - mean) * inv) + b.y) * p.e8a);
        }
        o[j] = make_uint2(w[0] | (w[1] << 16), w[2] | (w[3] << 16));
      }
    }
#pragma unroll
    for (int j = 0; j < 3; ++j)
      *reinterpret_cast<uint2*>(sA + (j * 2 + (lane >> 4)) * 8192 + swz((uint32_t)r, (uint32_t)(lane & 15) * 8)) = o[j];
  }
  __syncthreads();
  if (tid >= 128) return;
  barWait(bar, 0);
  if (p.mode & 2) return;
  float acc[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) acc[i] = 0.f;
  wgFence();
  {
    const uint32_t aU = su(sA), wU = su(sW);
#define SLAB(S) { const uint64_t da = desc(aU + S * 8192), db = desc(wU + S * 16384); \
      slab_<S, 0, 1, 2, 3>(acc, (uint32_t)da, (uint32_t)(da >> 32), (uint32_t)db, (uint32_t)(db >> 32)); }
    SLAB(0) SLAB(1) SLAB(2) SLAB(3) SLAB(4) SLAB(5)
  }
  wgCommit();
  wgWait0();
  if (p.mode & 4) return;
  const int r0 = tile * 64 + 16 * warp + (lane >> 2), cb = ch * 64 + 2 * (lane & 3);
#pragma unroll
  for (int hrow = 0; hrow < 2; ++hrow) {
    const int row = r0 + 8 * hrow;
    if (row < p.rows) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float a0 = acc[4 * j + 2 * hrow] * p.inv, a1 = acc[4 * j + 2 * hrow + 1] * p.inv;
        const float b0 = acc[4 * (j + 8) + 2 * hrow] * p.inv, b1 = acc[4 * (j + 8) + 2 * hrow + 1] * p.inv;
        *reinterpret_cast<uint16_t*>(p.out + (size_t)row * I + cb + 8 * j) = (uint16_t)e8x2(a0 * sigmH(a0) * b0 * p.e8o, a1 * sigmH(a1) * b1 * p.e8o);
      }
    }
  }
}

// ---- TWO PHASES IN ONE LAUNCH: the LayerNorm's rows (a block takes rows b, b + grid, ...), a barrier through a counter in global
// memory, then the fused widening + SwiGLU as tokUp90K's mode 8 does it
struct P2 { Params p; uint8_t* tn8; unsigned* counter; unsigned grid; };
DEVI unsigned ldVol(const unsigned* a) { unsigned v; asm volatile("ld.volatile.global.u32 %0, [%1];\n" : "=r"(v) : "l"(a) : "memory"); return v; }
__global__ void __launch_bounds__(384, 1) twoPhaseK(const __grid_constant__ P2 q) {
  const Params& p = q.p;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  uint8_t* sA = smem; uint8_t* sW = smem + A_B;
  uint64_t* bar = reinterpret_cast<uint64_t*>(sW + W_B);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int tile = blockIdx.x / NCH, ch = blockIdx.x % NCH;
  const unsigned span = 1u * q.grid;                       // (one barrier a launch here)
  const unsigned base = (ldVol(q.counter) / span) * span;
  if (tid == 0) { barInit(bar, 1); asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
  __syncthreads();
  if (tid == 0) {                                          // the weights can come now: they do not wait for phase A
    barExpect(bar, W_B + A_B);
#pragma unroll
    for (int s = 0; s < 6; ++s) tma3(su(sW) + s * 16384, &p.mw, bar, 128 * s, 0, ch);
  }
  // ---- phase A: rows blockIdx + k grid, THREE warps a row (8 channels a lane), 12 warps
  {
    __shared__ float2 red[12];
    const int rg = warp / 3, w3 = warp % 3;
    const int row = (int)blockIdx.x + rg * (int)q.grid;
    const bool live = row < p.rows && !(p.mode & 16);
    float v[8]; float s = 0.f, ss = 0.f; int pr = 0; const int c = w3 * 256 + lane * 8;
    if (live) {
      pr = row < p.period ? row : row % p.period;
      const float4 x0 = *(const float4*)(p.act + (size_t)row * C + c), x1 = *(const float4*)(p.act + (size_t)row * C + c + 4);
      const uint4 y8 = __ldg(reinterpret_cast<const uint4*>(p.att + (size_t)row * C + c));
      const uint4 g8 = __ldg(reinterpret_cast<const uint4*>(p.gate + (size_t)pr * p.ldg + c));
      const half2* yh = (const half2*)&y8; const half2* gh = (const half2*)&g8;
      const float xs[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 y = __half22float2(yh[e]), g = __half22float2(gh[e]);
        v[2 * e] = xs[2 * e] + y.x * sigm(g.x); v[2 * e + 1] = xs[2 * e + 1] + y.y * sigm(g.y);
        s += v[2 * e] + v[2 * e + 1]; ss += v[2 * e] * v[2 * e] + v[2 * e + 1] * v[2 * e + 1];
      }
#pragma unroll
      for (int k = 16; k; k >>= 1) { s += __shfl_xor_sync(~0u, s, k); ss += __shfl_xor_sync(~0u, ss, k); }
    }
    if (lane == 0) red[warp] = make_float2(s, ss);
    __syncthreads();
    if (live) {
      const float2 r0 = red[rg * 3], r1 = red[rg * 3 + 1], r2 = red[rg * 3 + 2];
      const float mean = (r0.x + r1.x + r2.x) * (1.f / C), inv = rsqrtf(fmaxf((r0.y + r1.y + r2.y) * (1.f / C) - mean * mean, 0.f) + EPS);
      const uint4 sc8 = __ldg(reinterpret_cast<const uint4*>(p.scale + (size_t)pr * p.lds + c));
      const uint4 sh8 = __ldg(reinterpret_cast<const uint4*>(p.shift + (size_t)pr * p.lds + c));
      const half2* sc = (const half2*)&sc8; const half2* sh = (const half2*)&sh8;
      uint32_t w[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 a = __half22float2(sc[e]), b = __half22float2(sh[e]);
        w[e] = e8x2((sigmH(a.x) * ((v[2 * e] - mean) * inv) + b.x) * p.e8a, (sigmH(a.y) * ((v[2 * e + 1] - mean) * inv) + b.y) * p.e8a);
      }
      *reinterpret_cast<uint2*>(q.tn8 + (size_t)row * C + c) = make_uint2(w[0] | (w[1] << 16), w[2] | (w[3] << 16));
    }
  }
  __syncthreads();
  // ---- the barrier: every block's rows written before any block reads its tile
  if (tid == 0) {
    if (!(p.mode & 32)) { __threadfence();
    atomicAdd(q.counter, 1u);
    while (ldVol(q.counter) - base < q.grid) { } }
#pragma unroll
    for (int s = 0; s < 6; ++s) tma3(su(sA) + s * 8192, &p.ma, bar, 128 * s, tile * 64, 0);
  }
  if (tid >= 128) return;
  barWait(bar, 0);
  float acc[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) acc[i] = 0.f;
  wgFence();
  {
    const uint32_t aU = su(sA), wU = su(sW);
    SLAB(0) SLAB(1) SLAB(2) SLAB(3) SLAB(4) SLAB(5)
  }
  wgCommit();
  wgWait0();
  const int r0 = tile * 64 + 16 * warp + (lane >> 2), cb = ch * 64 + 2 * (lane & 3);
#pragma unroll
  for (int hrow = 0; hrow < 2; ++hrow) {
    const int row = r0 + 8 * hrow;
    if (row < p.rows) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float a0 = acc[4 * j + 2 * hrow] * p.inv, a1 = acc[4 * j + 2 * hrow + 1] * p.inv;
        const float b0 = acc[4 * (j + 8) + 2 * hrow] * p.inv, b1 = acc[4 * (j + 8) + 2 * hrow + 1] * p.inv;
        *reinterpret_cast<uint16_t*>(p.out + (size_t)row * I + cb + 8 * j) = (uint16_t)e8x2(a0 * sigmH(a0) * b0 * p.e8o, a1 * sigmH(a1) * b1 * p.e8o);
      }
    }
  }
}
// ---- the three launches it replaces
__global__ void __launch_bounds__(96, 8) refLnK(const float* act, const half* y, const half* gate, int ldg, const half* scale, const half* shift, int lds, uint8_t* out, int period, float e8) {
  __shared__ float2 red3[3];
  const unsigned r = blockIdx.x, pr = r < (unsigned)period ? r : r % (unsigned)period; const int c = threadIdx.x * 8;
  const float4 x0 = *(const float4*)(act + (size_t)r * C + c), x1 = *(const float4*)(act + (size_t)r * C + c + 4);
  const uint4 y8 = __ldg(reinterpret_cast<const uint4*>(y + (size_t)r * C + c)), g8 = __ldg(reinterpret_cast<const uint4*>(gate + (size_t)pr * ldg + c));
  const uint4 sc8 = __ldg(reinterpret_cast<const uint4*>(scale + (size_t)pr * lds + c)), sh8 = __ldg(reinterpret_cast<const uint4*>(shift + (size_t)pr * lds + c));
  const half2* yh = (const half2*)&y8; const half2* gh = (const half2*)&g8; const half2* sc = (const half2*)&sc8; const half2* sh = (const half2*)&sh8;
  const float xs[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
  float v[8], s = 0.f, ss = 0.f;
#pragma unroll
  for (int e = 0; e < 4; ++e) { const float2 yy = __half22float2(yh[e]), g = __half22float2(gh[e]);
    v[2 * e] = xs[2 * e] + yy.x * sigm(g.x); v[2 * e + 1] = xs[2 * e + 1] + yy.y * sigm(g.y); s += v[2 * e] + v[2 * e + 1]; ss += v[2 * e] * v[2 * e] + v[2 * e + 1] * v[2 * e + 1]; }
  for (int k = 16; k; k >>= 1) { s += __shfl_xor_sync(~0u, s, k); ss += __shfl_xor_sync(~0u, ss, k); }
  if ((threadIdx.x & 31) == 0) red3[threadIdx.x >> 5] = make_float2(s, ss);
  __syncthreads();
  const float mean = (red3[0].x + red3[1].x + red3[2].x) * (1.f / C), inv = rsqrtf(fmaxf((red3[0].y + red3[1].y + red3[2].y) * (1.f / C) - mean * mean, 0.f) + EPS);
  uint32_t w[4];
#pragma unroll
  for (int e = 0; e < 4; ++e) { const float2 a = __half22float2(sc[e]), b = __half22float2(sh[e]);
    w[e] = e8x2((sigmH(a.x) * ((v[2 * e] - mean) * inv) + b.x) * e8, (sigmH(a.y) * ((v[2 * e + 1] - mean) * inv) + b.y) * e8); }
  *reinterpret_cast<uint2*>(out + (size_t)r * C + c) = make_uint2(w[0] | (w[1] << 16), w[2] | (w[3] << 16));
}
__global__ void __launch_bounds__(192, 10) refSwigluK(const half* wide, uint8_t* gated, float e8) {
  const size_t r = blockIdx.x; const int i = threadIdx.x << 3;
  const uint4 a = __ldg((const uint4*)(wide + r * 2 * I + i)), b = __ldg((const uint4*)(wide + r * 2 * I + I + i));
  const half2* a2 = (const half2*)&a; const half2* b2 = (const half2*)&b; uint32_t w[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) { const float2 g = __half22float2(a2[k]), v = __half22float2(b2[k]); w[k] = e8x2(g.x * sigmH(g.x) * v.x * e8, g.y * sigmH(g.y) * v.y * e8); }
  *(uint2*)(gated + r * I + i) = make_uint2(w[0] | (w[1] << 16), w[2] | (w[3] << 16));
}
__global__ void toE8K(const float* in, uint8_t* out, float scale, size_t n) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  const __nv_fp8_e4m3 v(in[i] * scale); out[i] = *reinterpret_cast<const uint8_t*>(&v);
}
__global__ void fromE8K(const uint8_t* in, float* out, size_t n) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  out[i] = (float)(*reinterpret_cast<const __nv_fp8_e4m3*>(in + i));
}
#define CK(x) do { auto e_ = (x); if (e_ != 0) { fprintf(stderr, "error %d at line %d\n", (int)e_, __LINE__); exit(1); } } while (0)
int main(int argc, char** argv) {
  const int rows = argc > 1 ? atoi(argv[1]) : 261, prows = (rows + 63) / 64 * 64, N = 2 * I;
  srand(1);
  auto rnd = [] { return (float)rand() / RAND_MAX * 2.f - 1.f; };
  std::vector<float> hact((size_t)prows * C), hw((size_t)N * C); std::vector<half> hatt((size_t)prows * C), hg((size_t)rows * C), hsc((size_t)rows * C), hsh((size_t)rows * C);
  for (auto& x : hact) x = rnd() * 3.f; for (auto& x : hw) x = rnd() * 0.08f;
  for (auto& x : hatt) x = __float2half(rnd()); for (auto& x : hg) x = __float2half(rnd() * 2.f); for (auto& x : hsc) x = __float2half(rnd() * 2.f); for (auto& x : hsh) x = __float2half(rnd() * 0.5f);
  float* act; half *att, *g, *sc, *sh, *wide; float* wf; uint8_t *w8, *w8p, *tn8, *outRef, *outNew; float *fRef, *fNew;
  CK(cudaMalloc(&act, hact.size() * 4)); CK(cudaMalloc(&att, hatt.size() * 2)); CK(cudaMalloc(&g, hg.size() * 2)); CK(cudaMalloc(&sc, hsc.size() * 2)); CK(cudaMalloc(&sh, hsh.size() * 2));
  CK(cudaMalloc(&wf, hw.size() * 4)); CK(cudaMalloc(&w8, hw.size())); CK(cudaMalloc(&w8p, hw.size())); CK(cudaMalloc(&tn8, (size_t)prows * C)); CK(cudaMalloc(&wide, (size_t)prows * N * 2));
  CK(cudaMalloc(&outRef, (size_t)prows * I)); CK(cudaMalloc(&outNew, (size_t)prows * I)); CK(cudaMalloc(&fRef, (size_t)prows * I * 4)); CK(cudaMalloc(&fNew, (size_t)prows * I * 4));
  CK(cudaMemcpy(act, hact.data(), hact.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(att, hatt.data(), hatt.size() * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(g, hg.data(), hg.size() * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(sc, hsc.data(), hsc.size() * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(sh, hsh.data(), hsh.size() * 2, cudaMemcpyHostToDevice));
  CK(cudaMemset(tn8, 0, (size_t)prows * C)); CK(cudaMemset(outRef, 0, (size_t)prows * I)); CK(cudaMemset(outNew, 0, (size_t)prows * I));
  const float ws = 4096.f;       // |w| <= 0.08: x4096 -> 328 < 448
  CK(cudaMemcpy(wf, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice));
  toE8K<<<(unsigned)((hw.size() + 255) / 256), 256>>>(wf, w8, ws, hw.size());          // [N][C] k-major
  { // the packed copy: [NCH][64 a rows | 64 b rows][C]
    std::vector<uint8_t> h8(hw.size()), hp(hw.size()); CK(cudaMemcpy(h8.data(), w8, hw.size(), cudaMemcpyDeviceToHost));
    for (int ch = 0; ch < NCH; ++ch) for (int n = 0; n < 128; ++n) { const int src = n < 64 ? ch * 64 + n : I + ch * 64 + (n - 64);
      memcpy(&hp[((size_t)ch * 128 + n) * C], &h8[(size_t)src * C], C); }
    CK(cudaMemcpy(w8p, hp.data(), hp.size(), cudaMemcpyHostToDevice)); }
  Params p{};
  { const cuuint64_t dims[3] = {(cuuint64_t)C, 128, (cuuint64_t)NCH}, strides[2] = {(cuuint64_t)C, (cuuint64_t)C * 128}; const cuuint32_t box[3] = {128, 128, 1}, es[3] = {1, 1, 1};
    CK(cuTensorMapEncodeTiled(&p.mw, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, w8p, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)); }
  { const cuuint64_t dims[3] = {(cuuint64_t)C, (cuuint64_t)prows, 1}, strides[2] = {(cuuint64_t)C, (cuuint64_t)C * prows}; const cuuint32_t box[3] = {128, 64, 1}, es[3] = {1, 1, 1};
    CK(cuTensorMapEncodeTiled(&p.ma, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, tn8, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)); }
  p.act = act; p.att = att; p.gate = g; p.scale = sc; p.shift = sh; p.out = outNew; p.rows = rows; p.period = rows; p.ldg = C; p.lds = C; p.e8a = 16.f; p.inv = 1.f / (16.f * ws); p.e8o = 4.f;
  CK(cudaFuncSetAttribute(tokUp90K, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
  // the reference's FP8 GEMM, as fp8GemmTN plans it
  cublasLtHandle_t lt; CK(cublasLtCreate(&lt)); cublasLtMatmulDesc_t op; CK(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  cublasOperation_t ta = CUBLAS_OP_T; CK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
  cublasLtMatrixLayout_t la, lb, lc; CK(cublasLtMatrixLayoutCreate(&la, CUDA_R_8F_E4M3, C, N, C)); CK(cublasLtMatrixLayoutCreate(&lb, CUDA_R_8F_E4M3, C, rows, C)); CK(cublasLtMatrixLayoutCreate(&lc, CUDA_R_16F, N, rows, N));
  cublasLtMatmulPreference_t pref; CK(cublasLtMatmulPreferenceCreate(&pref)); size_t wsz = 0; CK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsz, sizeof(wsz)));
  cublasLtMatmulHeuristicResult_t res; int got = 0; CK(cublasLtMatmulAlgoGetHeuristic(lt, op, la, lb, lc, lc, pref, 1, &res, &got));
  const float alpha = p.inv, zero = 0.f;
  auto ref = [&] {
    refLnK<<<rows, 96>>>(act, att, g, C, sc, sh, C, tn8, rows, 16.f);
    cublasLtMatmul(lt, op, &alpha, w8, la, tn8, lb, &zero, wide, lc, wide, lc, &res.algo, nullptr, 0, 0);
    refSwigluK<<<rows, 192>>>(wide, outRef, 4.f);
  };
  const unsigned grid = (unsigned)(prows / 64 * NCH);
  auto fused = [&] { tokUp90K<<<grid, NTHR, SMEM>>>(p); };
  ref(); fused(); CK(cudaDeviceSynchronize());
  fromE8K<<<(unsigned)(((size_t)rows * I + 255) / 256), 256>>>(outRef, fRef, (size_t)rows * I); fromE8K<<<(unsigned)(((size_t)rows * I + 255) / 256), 256>>>(outNew, fNew, (size_t)rows * I);
  std::vector<float> a((size_t)rows * I), b((size_t)rows * I); CK(cudaMemcpy(a.data(), fRef, a.size() * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(b.data(), fNew, b.size() * 4, cudaMemcpyDeviceToHost));
  double num = 0, den = 0; size_t diff = 0, big = 0; for (size_t i = 0; i < a.size(); ++i) { num += (double)(a[i] - b[i]) * (a[i] - b[i]); den += (double)a[i] * a[i]; diff += a[i] != b[i]; big += fabsf(a[i] - b[i]) > 0.26f * fmaxf(fabsf(a[i]), 1.f); }
  printf("rows %d: ref rms %.3f, relRMS(new - ref) %.2e, bytes differing %.2f%%, far apart %zu\n", rows, sqrt(den / a.size()), sqrt(num / den), 100.0 * diff / a.size(), big);
  auto timeIt = [&](auto&& f) { for (int i = 0; i < 200; ++i) f(); cudaDeviceSynchronize(); auto t0 = std::chrono::steady_clock::now(); for (int i = 0; i < 5000; ++i) f(); cudaDeviceSynchronize();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 5000; };
  for (int m : {0, 1, 2, 3, 4, 5}) { p.mode = m; printf("   mode %d (1 no prologue, 2 stop before the products, 4 stop before the epilogue): %.2f us\n", m, timeIt(fused)); }
  p.mode = 8;
  auto split = [&] { refLnK<<<rows, 96>>>(act, att, g, C, sc, sh, C, tn8, rows, 16.f); tokUp90K<<<grid, NTHR, SMEM>>>(p); };
  auto lnOnly = [&] { refLnK<<<rows, 96>>>(act, att, g, C, sc, sh, C, tn8, rows, 16.f); };
  auto gemmOnly = [&] { cublasLtMatmul(lt, op, &alpha, w8, la, tn8, lb, &zero, wide, lc, wide, lc, &res.algo, nullptr, 0, 0); };
  auto swOnly = [&] { refSwigluK<<<rows, 192>>>(wide, outRef, 4.f); };
  CK(cudaMemset(outNew, 0, (size_t)prows * I)); split(); CK(cudaDeviceSynchronize());
  fromE8K<<<(unsigned)(((size_t)rows * I + 255) / 256), 256>>>(outNew, fNew, (size_t)rows * I); CK(cudaMemcpy(b.data(), fNew, b.size() * 4, cudaMemcpyDeviceToHost));
  { double num = 0, den = 0; for (size_t i = 0; i < a.size(); ++i) { num += (double)(a[i] - b[i]) * (a[i] - b[i]); den += (double)a[i] * a[i]; } printf("   split form relRMS %.2e\n", sqrt(num / den)); }
  printf("   LN alone %.2f  GEMM alone %.2f  SwiGLU alone %.2f  |  LN + fused(up, SwiGLU) %.2f us, fused alone %.2f\n", timeIt(lnOnly), timeIt(gemmOnly), timeIt(swOnly), timeIt(split), timeIt(fused));
  {
    unsigned* counter; CK(cudaMalloc(&counter, 64)); CK(cudaMemset(counter, 0, 64));
    P2 q{}; q.p = p; q.p.mode = 8; q.tn8 = tn8; q.counter = counter; q.grid = grid;
    CK(cudaFuncSetAttribute(twoPhaseK, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    auto two = [&] { twoPhaseK<<<grid, 384, SMEM>>>(q); };
    CK(cudaMemset(tn8, 0, (size_t)prows * C)); CK(cudaMemset(outNew, 0, (size_t)prows * I));
    if (grid * 4 < (unsigned)rows) { printf("   (two-phase: too few blocks for the rows)\n"); }
    two(); CK(cudaDeviceSynchronize());
    fromE8K<<<(unsigned)(((size_t)rows * I + 255) / 256), 256>>>(outNew, fNew, (size_t)rows * I); CK(cudaMemcpy(b.data(), fNew, b.size() * 4, cudaMemcpyDeviceToHost));
    double num = 0, den = 0; for (size_t i = 0; i < a.size(); ++i) { num += (double)(a[i] - b[i]) * (a[i] - b[i]); den += (double)a[i] * a[i]; }
    printf("   TWO PHASES, ONE LAUNCH: relRMS %.2e;  %.2f us  (two launches: %.2f us)\n", sqrt(num / den), timeIt(two), timeIt(split));
    printf("   again: %.2f us  (two launches: %.2f us)\n", timeIt(two), timeIt(split));
    q.p.mode = 8 | 16; printf("   no phase-A work, barrier kept: %.2f us\n", timeIt(two));
    q.p.mode = 8 | 32; printf("   phase-A work, no barrier (wrong answer): %.2f us\n", timeIt(two));
    q.p.mode = 8 | 48; printf("   neither (the widening alone in this kernel): %.2f us\n", timeIt(two));
    q.p.mode = 8;
  }
  p.mode = 0;
  for (int k = 0; k < 1; ++k) printf("   three launches %.2f us   fused (%u CTAs) %.2f us\n", timeIt(ref), grid, timeIt(fused));
}
