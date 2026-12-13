// Harness: the whole 256-channel transition on the f16 tensor cores in one kernel, rows resident in shared memory.
//   out[r] = x[r] + (silu(LN(x[r]) W1a) * (LN(x[r]) W1b)) W2      C = 256, I = 1024, chunks of 16 hidden columns
// nvcc -O1 -std=c++17 -arch=sm_80 [-DWARPS=12] [-DNO_STORE|-DNO_MMA|-DSTAGE_ONLY] tf16.cu -o tf16 ; ./tf16 <tokens>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <cmath>
#include <algorithm>
#ifndef WARPS
#define WARPS 6
#endif
#ifndef TL
#define TL 2
#endif
constexpr int C = 256, I = 1024, NC = 16, NCH = I / NC, R = 16 * TL * WARPS, TH = 32 * WARPS;
constexpr int LDX = (C + 8) * 2, LDW = (C + 8) * 2;                 // bytes a row
constexpr size_t W1G = (size_t)2 * NC * C * 2, W2G = (size_t)C * NC * 2, CHUNK = W1G + W2G;      // global, unpadded
constexpr size_t W1S = (size_t)2 * NC * LDW, W2S = (size_t)C * NC * 2, STAGE = W1S + W2S;
constexpr size_t XS = (size_t)R * LDX, SMEM = XS + 2 * STAGE;
__device__ __forceinline__ void cp16(void* s, const void* g) {
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(s);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(a), "l"(g));
}
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* p) {
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void mmaF32(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mmaF16(uint32_t (&c)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
    : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack(float a, float b) { __half2 h = __floats2half2_rn(a, b); return *reinterpret_cast<uint32_t*>(&h); }
#if defined(SILU_TANH)
__device__ __forceinline__ float silu(float v) { float t; const float hv = 0.5f * v; asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(hv)); return hv + hv * t; }
#elif defined(NO_GATE)
__device__ __forceinline__ float silu(float v) { return v; }
#else
__device__ __forceinline__ float silu(float v) { return v / (1.f + __expf(-v)); }
#endif

__global__ void __launch_bounds__(TH, 1)
transitionF16K(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ dst, const float* __restrict__ lnS, const float* __restrict__ lnO,
               const unsigned char* __restrict__ Wq, size_t rows) {
  extern __shared__ __align__(16) unsigned char sm[];
  unsigned char* X = sm; unsigned char* ST = sm + XS;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const size_t r0 = (size_t)blockIdx.x * R;
  auto issue = [&](int ch, int st) {
    const unsigned char* g = Wq + (size_t)ch * CHUNK; unsigned char* s = ST + (size_t)st * STAGE;
#pragma unroll 1
    for (int p = threadIdx.x; p < 2 * NC * (C / 8); p += TH) { const int n = p / (C / 8), k = p % (C / 8); cp16(s + (size_t)n * LDW + k * 16, g + ((size_t)n * C + k * 8) * 2); }
#pragma unroll 1
    for (int p = threadIdx.x; p < (int)(W2S / 16); p += TH) cp16(s + W1S + (size_t)p * 16, g + W1G + (size_t)p * 16);
    asm volatile("cp.async.commit_group;");
  };
  issue(0, 0);
  // LayerNorm: a warp a row, 8 channels a lane
#pragma unroll 1
  for (int i = 0; i < 16 * TL; ++i) {
    const size_t r = r0 + warp * 16 * TL + i;
    float v[8]; float s = 0.f, q = 0.f;
    if (r < rows) {
      const uint4 u = *reinterpret_cast<const uint4*>(x + r * C + lane * 8);
      const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
      for (int e = 0; e < 4; ++e) { const float2 f = __bfloat1622float2(h[e]); v[2 * e] = f.x; v[2 * e + 1] = f.y; }
    } else { for (int e = 0; e < 8; ++e) v[e] = 0.f; }
#pragma unroll
    for (int e = 0; e < 8; ++e) s += v[e];
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    const float mean = s * (1.f / C);
#pragma unroll
    for (int e = 0; e < 8; ++e) { v[e] -= mean; q += v[e] * v[e]; }
    for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
    const float inv = rsqrtf(q * (1.f / C) + 1e-5f);
    uint4 o4; uint32_t* ow = reinterpret_cast<uint32_t*>(&o4);
#pragma unroll
    for (int e = 0; e < 4; ++e) ow[e] = pack(v[2 * e] * inv * lnS[lane * 8 + 2 * e] + lnO[lane * 8 + 2 * e], v[2 * e + 1] * inv * lnS[lane * 8 + 2 * e + 1] + lnO[lane * 8 + 2 * e + 1]);
    *reinterpret_cast<uint4*>(X + (size_t)(warp * 16 * TL + i) * LDX + lane * 16) = o4;
  }
  uint32_t acc[TL][C / 8][2];
#pragma unroll
  for (int q = 0; q < TL; ++q)
#pragma unroll
  for (int t = 0; t < C / 8; ++t) { acc[q][t][0] = 0; acc[q][t][1] = 0; }
  const unsigned char* Xw = X + (size_t)(warp * 16 * TL) * LDX;
#pragma unroll 1
  for (int ch = 0; ch < NCH; ++ch) {
    const int st = ch & 1;
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();
    if (ch + 1 < NCH) issue(ch + 1, st ^ 1);
#ifdef STAGE_ONLY
    if (rows != 12345) continue;
#endif
    const unsigned char* W1 = ST + (size_t)st * STAGE; const unsigned char* W2 = W1 + W1S;
    float up[TL][4][4];
#pragma unroll
    for (int q = 0; q < TL; ++q)
#pragma unroll
    for (int t = 0; t < 4; ++t) { up[q][t][0] = 0.f; up[q][t][1] = 0.f; up[q][t][2] = 0.f; up[q][t][3] = 0.f; }
#pragma unroll
    for (int ks = 0; ks < C / 16; ++ks) {
      uint32_t a[TL][4];
#pragma unroll
      for (int q = 0; q < TL; ++q) ldsm4(a[q], Xw + (size_t)(q * 16 + (lane & 15)) * LDX + (ks * 16 + (lane >> 4) * 8) * 2);
#pragma unroll
      for (int nt = 0; nt < 4; nt += 2) {
        uint32_t b[4];
        ldsm4(b, W1 + (size_t)((nt + (lane >> 4)) * 8 + (lane & 7)) * LDW + (ks * 16 + ((lane >> 3) & 1) * 8) * 2);
#pragma unroll
        for (int q = 0; q < TL; ++q) { mmaF32(up[q][nt], a[q], b[0], b[1]); mmaF32(up[q][nt + 1], a[q], b[2], b[3]); }
      }
    }
    uint32_t h[TL][4];
#pragma unroll
    for (int q = 0; q < TL; ++q) {
      h[q][0] = pack(silu(up[q][0][0]) * up[q][2][0], silu(up[q][0][1]) * up[q][2][1]); h[q][1] = pack(silu(up[q][0][2]) * up[q][2][2], silu(up[q][0][3]) * up[q][2][3]);
      h[q][2] = pack(silu(up[q][1][0]) * up[q][3][0], silu(up[q][1][1]) * up[q][3][1]); h[q][3] = pack(silu(up[q][1][2]) * up[q][3][2], silu(up[q][1][3]) * up[q][3][3]);
    }
#pragma unroll
    for (int nt = 0; nt < C / 8; nt += 2) {
      uint32_t b[4];
      ldsm4(b, W2 + (size_t)((nt + (lane >> 4)) * 8 + (lane & 7)) * (NC * 2) + ((lane >> 3) & 1) * 16);
#pragma unroll
      for (int q = 0; q < TL; ++q) { mmaF16(acc[q][nt], h[q], b[0], b[1]); mmaF16(acc[q][nt + 1], h[q], b[2], b[3]); }
    }
  }
  const int g = lane >> 2, tig = lane & 3;
#pragma unroll
  for (int q = 0; q < TL; ++q) {
  const size_t ra = r0 + warp * 16 * TL + q * 16 + g, rb = ra + 8;
#pragma unroll
  for (int nt = 0; nt < C / 8; ++nt) {
#ifdef NO_STORE
    if (acc[q][nt][0] != 0x12345678u) continue;
#endif
    const int col = nt * 8 + tig * 2;
    const float2 d0 = __half22float2(*reinterpret_cast<__half2*>(&acc[q][nt][0])), d1 = __half22float2(*reinterpret_cast<__half2*>(&acc[q][nt][1]));
    if (ra < rows) { const float2 o = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(x + ra * C + col)); *reinterpret_cast<__nv_bfloat162*>(dst + ra * C + col) = __floats2bfloat162_rn(o.x + d0.x, o.y + d0.y); }
    if (rb < rows) { const float2 o = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(x + rb * C + col)); *reinterpret_cast<__nv_bfloat162*>(dst + rb * C + col) = __floats2bfloat162_rn(o.x + d1.x, o.y + d1.y); }
  }
  }
}

int main(int argc, char** argv) {
  const int n = argc > 1 ? atoi(argv[1]) : 261; const size_t rows = (size_t)n * n;
  std::vector<__nv_bfloat16> hx(rows * C); std::vector<float> ls(C, 1.f), lo(C, 0.f);
  std::vector<half> w1((size_t)C * 2 * I), w2((size_t)I * C);
  srand(1); auto rnd = [] { return (rand() / (float)RAND_MAX - 0.5f) * 2.f; };
  for (auto& v : hx) v = __float2bfloat16(rnd());
  for (auto& v : w1) v = __float2half(rnd() * 0.06f);
  for (auto& v : w2) v = __float2half(rnd() * 0.03f);
  // packed chunks: [gate NC | value NC][C] f16, then W2 [C][NC] f16
  std::vector<unsigned char> wq(NCH * CHUNK);
  for (int ch = 0; ch < NCH; ++ch) {
    half* a = reinterpret_cast<half*>(wq.data() + ch * CHUNK);
    for (int hlf = 0; hlf < 2; ++hlf) for (int j = 0; j < NC; ++j) for (int k = 0; k < C; ++k) a[(hlf * NC + j) * C + k] = w1[(size_t)k * 2 * I + hlf * I + ch * NC + j];
    half* b = reinterpret_cast<half*>(wq.data() + ch * CHUNK + W1G);
    for (int c = 0; c < C; ++c) for (int j = 0; j < NC; ++j) b[c * NC + j] = w2[(size_t)(ch * NC + j) * C + c];
  }
  __nv_bfloat16 *dx, *dd; float *dls, *dlo; unsigned char* dw;
  cudaMalloc(&dx, rows * C * 2); cudaMalloc(&dd, rows * C * 2); cudaMalloc(&dls, C * 4); cudaMalloc(&dlo, C * 4); cudaMalloc(&dw, wq.size());
  cudaMemcpy(dx, hx.data(), rows * C * 2, cudaMemcpyHostToDevice); cudaMemcpy(dls, ls.data(), C * 4, cudaMemcpyHostToDevice);
  cudaMemcpy(dlo, lo.data(), C * 4, cudaMemcpyHostToDevice); cudaMemcpy(dw, wq.data(), wq.size(), cudaMemcpyHostToDevice);
  cudaFuncSetAttribute(transitionF16K, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM);
  const unsigned blocks = (unsigned)((rows + R - 1) / R);
  auto run = [&] { transitionF16K<<<blocks, TH, SMEM>>>(dx, dd, dls, dlo, dw, rows); };
  run(); if (cudaDeviceSynchronize() != cudaSuccess) { printf("launch failed: %s\n", cudaGetErrorString(cudaGetLastError())); return 1; }
  // check 64 rows against the host
  std::vector<__nv_bfloat16> out(rows * C); cudaMemcpy(out.data(), dd, rows * C * 2, cudaMemcpyDeviceToHost);
  double num = 0, den = 0;
  for (int t = 0; t < 24; ++t) {
    const size_t r = (size_t)(rand() % rows); float xn[C]; double m = 0, q = 0;
    for (int k = 0; k < C; ++k) m += __bfloat162float(hx[r * C + k]); m /= C;
    for (int k = 0; k < C; ++k) { const double d = __bfloat162float(hx[r * C + k]) - m; q += d * d; }
    const double inv = 1.0 / sqrt(q / C + 1e-5);
    for (int k = 0; k < C; ++k) xn[k] = (float)((__bfloat162float(hx[r * C + k]) - m) * inv);
    std::vector<double> hid(I);
    for (int j = 0; j < I; ++j) { double a = 0, b = 0; for (int k = 0; k < C; ++k) { a += xn[k] * __half2float(w1[(size_t)k * 2 * I + j]); b += xn[k] * __half2float(w1[(size_t)k * 2 * I + I + j]); } hid[j] = a / (1 + exp(-a)) * b; }
    for (int c = 0; c < C; ++c) { double o = __bfloat162float(hx[r * C + c]); for (int j = 0; j < I; ++j) o += hid[j] * __half2float(w2[(size_t)j * C + c]); const double d = __bfloat162float(out[r * C + c]) - o; num += d * d; den += o * o; }
  }
  cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
  float best = 1e9;
  for (int rep = 0; rep < 5; ++rep) { cudaEventRecord(e0); for (int i = 0; i < 50; ++i) run(); cudaEventRecord(e1); cudaEventSynchronize(e1); float ms; cudaEventElapsedTime(&ms, e0, e1); best = std::min(best, ms / 50); }
  const double mac = (double)rows * (C * 2.0 * I + (double)I * C);
  printf("%d tokens, %d warps (%d rows a block, %u blocks = %.2f waves), smem %zu: %.1f us (arithmetic at 292 TFLOP/s %.1f us), relRMS %.2e\n", n, WARPS, R, blocks, blocks / 108.0, SMEM, best * 1000, 2 * mac / 292e12 * 1e6, sqrt(num / den));
  return 0;
}
