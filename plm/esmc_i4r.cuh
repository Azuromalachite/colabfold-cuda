// plm/esmc_i4r.cuh - Opt-in approximate IMMA.16864 INT4 (layers < split) + IMMA.16832 INT8 hybrid
// for ESM-C (sm_80/sm_86, and optional on other Ampere+ cards where TOWER_FP8 is off).
// Kept intentionally separate from plm/esmc_i8r.cuh (PR #2247).
//
// Build-time opt-in (default OFF -> zero new device code, zero env dependence):
//   -DLF_ESMC_I4R_BUILD=1
//
// Runtime env flags when built with LF_ESMC_I4R_BUILD=1 (all default OFF):
//   LF_ESMC_I4R=1                   Enable RHad64 + per-row IMMA.16864 INT4 (L < split) / IMMA.16832 INT8 (L >= split)
//   LF_ESMC_I4R_SPLIT=<L>           First layer kept at INT8 (default 44 for 6B; use e.g. 18 for 600M)
//   LF_ESMC_I4R_CLIP=<f>            Symmetric INT4 clipping factor in (0, 1] (default 0.80)
//   LF_ESMC_I4R_COMPACT=<mask.bin>  Optional frozen uint8[layers, ffn] static dead-channel mask (1=dead)
//   LF_ESMC_I4R_DECLINE_FC2=<L|-1>  Test-only control: force upfront FFN refusal on layer L (or -1 for all)
//
// Formal CuBeans .bean spec: CuBeans/pfkernels/esmc_imma_i4_row.bean.
#pragma once
#ifndef LF_ESMC_I4R_BUILD
#define LF_ESMC_I4R_BUILD 0
#endif

#if LF_ESMC_I4R_BUILD
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <limits.h>
#include <algorithm>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <vector>

namespace esmc_i4r {

__device__ __forceinline__ float rhadSign(int i) {
  unsigned long long z = 0x9e3779b97f4a7c15ULL + (unsigned long long)(i + 1) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  z = z ^ (z >> 31);
  return (z & 1ULL) ? 1.f : -1.f;
}

__device__ __forceinline__ void fwht64Warp(float& v0, float& v1, int lane) {
  #pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    float o0 = __shfl_xor_sync(0xffffffffu, v0, off);
    float o1 = __shfl_xor_sync(0xffffffffu, v1, off);
    v0 = (lane & off) ? (o0 - v0) : (v0 + o0);
    v1 = (lane & off) ? (o1 - v1) : (v1 + o1);
  }
  float t0 = v0 + v1, t1 = v0 - v1;
  v0 = t0 * 0.125f;
  v1 = t1 * 0.125f;
}

__device__ __forceinline__ void mma_m16n8k64_s4(
    int& d0, int& d1, int& d2, int& d3,
    unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1, int c0, int c1, int c2, int c3) {
  asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
               : "=r"(d0),"=r"(d1),"=r"(d2),"=r"(d3)
               : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"r"(c0),"r"(c1),"r"(c2),"r"(c3));
}
__device__ __forceinline__ void ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0),"=r"(r1),"=r"(r2),"=r"(r3) : "r"(a));
}
__device__ __forceinline__ void ldmatrix_x2(unsigned& r0, unsigned& r1, unsigned a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0),"=r"(r1) : "r"(a));
}
__device__ __forceinline__ int swz64(int row, int c16) { return c16 ^ (row & 3); }

// 98 regs, 0 B spill, 48 KB dynamic smem (BM=128, BN=128, STAGES=3, BK_B=64 -> 128 int4 elems).
// Fused FP32 residual epilogue: C = alpha * (A @ B^T * sa * sw) + beta * C.
template <int BM, int BN, int STAGES, int WM, int WN>
__global__ void __launch_bounds__((BM / (16 * WM)) * (BN / (8 * WN)) * 32)
immaI4RowK(const uint8_t* __restrict__ A, const float* __restrict__ SA,
           const uint8_t* __restrict__ B_nk, const float* __restrict__ SW,
           float* __restrict__ C, int M, int N, int K_bytes, float alpha, float beta)
#if LF_OWN(0)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int BK_B = 64, T_M = BM / (16 * WM), T_N = BN / (8 * WN), NTHREADS = T_M * T_N * 32;
  constexpr int A_ST = BM * BK_B, B_ST = BN * BK_B;
  extern __shared__ uint8_t smem_i4r[];
  uint8_t* sA = smem_i4r;
  uint8_t* sB = smem_i4r + STAGES * A_ST;
  auto sa_row = [&](int st, int r, int c16) { return sA + st * A_ST + r * BK_B + (swz64(r, c16) << 4); };
  auto sb_row = [&](int st, int r, int c16) { return sB + st * B_ST + r * BK_B + (swz64(r, c16) << 4); };
  int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  int wm_id = wid / T_N, wn_id = wid % T_N;
  int bm0 = blockIdx.y * BM, bn0 = blockIdx.x * BN;
  if (bm0 >= M || bn0 >= N) return;
  int nsteps = K_bytes / BK_B;
  int acc[WM][WN][4];
  #pragma unroll
  for (int i = 0; i < WM; i++) for (int j = 0; j < WN; j++) acc[i][j][0]=acc[i][j][1]=acc[i][j][2]=acc[i][j][3]=0;
  constexpr int A_CH = (BM * BK_B) / 16, B_CH = (BN * BK_B) / 16;
  auto issue = [&](int st, int step) {
    int kb = step * BK_B;
    #pragma unroll
    for (int idx = tid; idx < A_CH; idx += NTHREADS) {
      int r = idx >> 2, c16 = idx & 3, gr = bm0 + r;
      unsigned sp = (unsigned)__cvta_generic_to_shared(sa_row(st, r, c16));
      if (gr < M) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sp), "l"(A + (size_t)gr * K_bytes + kb + (c16 << 4)));
      else asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" :: "r"(sp), "l"(A + kb));
    }
    #pragma unroll
    for (int idx = tid; idx < B_CH; idx += NTHREADS) {
      int r = idx >> 2, c16 = idx & 3, gn = bn0 + r;
      unsigned sp = (unsigned)__cvta_generic_to_shared(sb_row(st, r, c16));
      if (gn < N) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sp), "l"(B_nk + (size_t)gn * K_bytes + kb + (c16 << 4)));
      else asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" :: "r"(sp), "l"(B_nk + kb));
    }
    asm volatile("cp.async.commit_group;\n");
  };
  #pragma unroll
  for (int s = 0; s < STAGES - 1; s++) { if (s < nsteps) issue(s, s); else asm volatile("cp.async.commit_group;\n"); }
  int a_sub_row = (lane & 7) + ((lane & 8) ? 8 : 0), a_sub_c16 = (lane & 16) ? 1 : 0;
  int b_sub_row = (lane & 7), b_sub_c16 = (lane & 8) ? 1 : 0;
  for (int step = 0; step < nsteps; step++) {
    int nxt = step + STAGES - 1;
    if (nxt < nsteps) issue(nxt % STAGES, nxt); else asm volatile("cp.async.commit_group;\n");
    asm volatile("cp.async.wait_group %0;\n" :: "n"(STAGES - 2));
    __syncthreads();
    int st = step % STAGES;
    #pragma unroll
    for (int kk = 0; kk < 2; kk++) {
      int ac16 = kk * 2 + a_sub_c16, bc16 = kk * 2 + b_sub_c16;
      unsigned af[WM][4];
      #pragma unroll
      for (int i = 0; i < WM; i++) ldmatrix_x4(af[i][0],af[i][1],af[i][2],af[i][3],(unsigned)__cvta_generic_to_shared(sa_row(st,(wm_id*WM+i)*16+a_sub_row,ac16)));
      #pragma unroll
      for (int j = 0; j < WN; j++) {
        unsigned b0, b1;
        ldmatrix_x2(b0, b1, (unsigned)__cvta_generic_to_shared(sb_row(st,(wn_id*WN+j)*8+b_sub_row,bc16)));
        #pragma unroll
        for (int i = 0; i < WM; i++) mma_m16n8k64_s4(acc[i][j][0],acc[i][j][1],acc[i][j][2],acc[i][j][3],af[i][0],af[i][1],af[i][2],af[i][3],b0,b1,acc[i][j][0],acc[i][j][1],acc[i][j][2],acc[i][j][3]);
      }
    }
    __syncthreads();
  }
  asm volatile("cp.async.wait_all;\n");
  int re = lane >> 2, ce = (lane & 3) * 2;
  #pragma unroll
  for (int i = 0; i < WM; i++) {
    int gr0 = bm0 + (wm_id * WM + i) * 16 + re, gr1 = gr0 + 8;
    float s0 = (gr0 < M) ? (SA[gr0] * alpha) : 0.f;
    float s1 = (gr1 < M) ? (SA[gr1] * alpha) : 0.f;
    #pragma unroll
    for (int j = 0; j < WN; j++) {
      int gc0 = bn0 + (wn_id * WN + j) * 8 + ce;
      if (gc0 + 1 < N) {
        float2 sw2 = *reinterpret_cast<const float2*>(SW + gc0);
        if (gr0 < M) {
          float2* cp = reinterpret_cast<float2*>(C + (size_t)gr0 * N + gc0);
          float2 v = make_float2((float)acc[i][j][0]*s0*sw2.x, (float)acc[i][j][1]*s0*sw2.y);
          if (beta != 0.f) { float2 p = *cp; v.x = fmaf(beta, p.x, v.x); v.y = fmaf(beta, p.y, v.y); }
          *cp = v;
        }
        if (gr1 < M) {
          float2* cp = reinterpret_cast<float2*>(C + (size_t)gr1 * N + gc0);
          float2 v = make_float2((float)acc[i][j][2]*s1*sw2.x, (float)acc[i][j][3]*s1*sw2.y);
          if (beta != 0.f) { float2 p = *cp; v.x = fmaf(beta, p.x, v.x); v.y = fmaf(beta, p.y, v.y); }
          *cp = v;
        }
      } else {
        for (int e = 0; e < 2; e++) {
          int gc = gc0 + e; if (gc >= N) continue;
          float swv = SW[gc];
          if (gr0 < M) { float v = (float)acc[i][j][e]*s0*swv; C[(size_t)gr0*N+gc] = beta!=0.f ? fmaf(beta,C[(size_t)gr0*N+gc],v) : v; }
          if (gr1 < M) { float v = (float)acc[i][j][2+e]*s1*swv; C[(size_t)gr1*N+gc] = beta!=0.f ? fmaf(beta,C[(size_t)gr1*N+gc],v) : v; }
        }
      }
    }
  }
#endif  // __CUDA_ARCH__ >= 800
}
#else
;
#endif

template <int BITS>
__global__ void rotQuantActRowK(const __half* __restrict__ X, uint8_t* __restrict__ Q,
                                float* __restrict__ SX, int R, int Rp, int K, float clip)
#if LF_OWN(0)
{
  const int row = blockIdx.x;
  if (row >= Rp) return;
  const int rb = (BITS == 4) ? (K >> 1) : K;
  if (row >= R) {
    int4* q4 = reinterpret_cast<int4*>(Q + (size_t)row * rb);
    for (int i = threadIdx.x; i < (rb >> 4); i += blockDim.x) q4[i] = make_int4(0, 0, 0, 0);
    if (threadIdx.x == 0) SX[row] = 0.f;
    return;
  }
  extern __shared__ __half sm_i4h[];
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
  const int nb = K >> 6;
  const float s0 = rhadSign(lane), s1 = rhadSign(lane + 32);
  const __half* xr = X + (size_t)row * K;
  float mx = 0.f;
  for (int b = wid; b < nb; b += nw) {
    const int k0 = b * 64 + lane;
    float v0 = __half2float(xr[k0]) * s0, v1 = __half2float(xr[k0 + 32]) * s1;
    fwht64Warp(v0, v1, lane);
    sm_i4h[k0] = __float2half(v0);
    sm_i4h[k0 + 32] = __float2half(v1);
    mx = fmaxf(mx, fmaxf(fabsf(v0), fabsf(v1)));
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  __shared__ float wmx[8];
  if (lane == 0) wmx[wid] = mx;
  __syncthreads();
  float gmx = (lane < nw) ? wmx[lane] : 0.f;
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) gmx = fmaxf(gmx, __shfl_xor_sync(0xffffffffu, gmx, o));
  gmx = __shfl_sync(0xffffffffu, gmx, 0);
  const float qm = (BITS == 4) ? 7.f : 127.f;
  const float cmx = gmx * clip;
  const float sc = (cmx > 0.f && isfinite(cmx)) ? (cmx / qm) : 1.f;
  const float isc = (cmx > 0.f && isfinite(cmx)) ? (qm / cmx) : 0.f;
  if (threadIdx.x == 0) SX[row] = sc;
  if constexpr (BITS == 4) {
    uint8_t* qr = Q + (size_t)row * (K >> 1);
    const int k2 = K >> 1;
    for (int i = threadIdx.x; i < k2; i += blockDim.x) {
      int q0 = max(-7, min(7, (int)rintf(__half2float(sm_i4h[2 * i]) * isc)));
      int q1 = max(-7, min(7, (int)rintf(__half2float(sm_i4h[2 * i + 1]) * isc)));
      qr[i] = (uint8_t)((q0 & 0xF) | ((q1 & 0xF) << 4));
    }
  } else {
    signed char* qr = (signed char*)Q + (size_t)row * K;
    const int k4 = K >> 2;
    char4* q4 = reinterpret_cast<char4*>(qr);
    for (int i = threadIdx.x; i < k4; i += blockDim.x) {
      int k0 = i * 4;
      q4[i] = make_char4(
        (signed char)max(-127, min(127, (int)rintf(__half2float(sm_i4h[k0 + 0]) * isc))),
        (signed char)max(-127, min(127, (int)rintf(__half2float(sm_i4h[k0 + 1]) * isc))),
        (signed char)max(-127, min(127, (int)rintf(__half2float(sm_i4h[k0 + 2]) * isc))),
        (signed char)max(-127, min(127, (int)rintf(__half2float(sm_i4h[k0 + 3]) * isc))));
    }
  }
}
#else
;
#endif

// Fused SwiGLU + RHad64 + INT4 quantizer from float fc1 output.
__global__ void swigluRotI4RowK(const float* __restrict__ H, uint8_t* __restrict__ Q,
                                float* __restrict__ SX, int R, int F, float clip)
#if LF_OWN(0)
{
  const int row = blockIdx.x;
  if (row >= R) return;
  extern __shared__ __half sm_i4h[];
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
  const int nb = F >> 6;
  const float s0 = rhadSign(lane), s1 = rhadSign(lane + 32);
  const float* hr = H + (size_t)row * (2 * F);
  float mx = 0.f;
  for (int b = wid; b < nb; b += nw) {
    const int f0 = b * 64 + lane, f1 = f0 + 32;
    const float a0 = hr[f0], b0 = hr[F + f0], a1 = hr[f1], b1 = hr[F + f1];
    const float g0 = (a0 / (1.f + __expf(-fmaxf(-80.f, fminf(80.f, a0))))) * b0;
    const float g1 = (a1 / (1.f + __expf(-fmaxf(-80.f, fminf(80.f, a1))))) * b1;
    float v0 = g0 * s0, v1 = g1 * s1;
    fwht64Warp(v0, v1, lane);
    sm_i4h[f0] = __float2half(v0);
    sm_i4h[f1] = __float2half(v1);
    mx = fmaxf(mx, fmaxf(fabsf(v0), fabsf(v1)));
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  __shared__ float wmx[8];
  if (lane == 0) wmx[wid] = mx;
  __syncthreads();
  float gmx = (lane < nw) ? wmx[lane] : 0.f;
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) gmx = fmaxf(gmx, __shfl_xor_sync(0xffffffffu, gmx, o));
  gmx = __shfl_sync(0xffffffffu, gmx, 0);
  const float cmx = gmx * clip;
  const float sc = (cmx > 0.f && isfinite(cmx)) ? (cmx / 7.f) : 1.f;
  const float isc = (cmx > 0.f && isfinite(cmx)) ? (7.f / cmx) : 0.f;
  if (threadIdx.x == 0) SX[row] = sc;
  uint8_t* qr = Q + (size_t)row * (F >> 1);
  const int f2 = F >> 1;
  for (int i = threadIdx.x; i < f2; i += blockDim.x) {
    int q0 = max(-7, min(7, (int)rintf(__half2float(sm_i4h[2 * i]) * isc)));
    int q1 = max(-7, min(7, (int)rintf(__half2float(sm_i4h[2 * i + 1]) * isc)));
    qr[i] = (uint8_t)((q0 & 0xF) | ((q1 & 0xF) << 4));
  }
}
#else
;
#endif

// Fused fc1 epilogue + SwiGLU + RHad64 + INT8 quantizer (single in-place SX pointer).
__global__ void fusedFc1I8RowK(const int* __restrict__ C1, const float* __restrict__ SW1,
                               signed char* __restrict__ Q2, float* __restrict__ SX,
                               int R, int Rp, int F)
#if LF_OWN(0)
{
  const int row = blockIdx.x;
  if (row >= Rp) return;
  if (row >= R) {
    int4* q4 = reinterpret_cast<int4*>(Q2 + (size_t)row * F);
    for (int i = threadIdx.x; i < (F >> 4); i += blockDim.x) q4[i] = make_int4(0, 0, 0, 0);
    if (threadIdx.x == 0) SX[row] = 0.f;
    return;
  }
  extern __shared__ __half sm_i4h[];
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
  const int nb = F >> 6;
  const float sx1 = SX[row];
  const float s0 = rhadSign(lane), s1 = rhadSign(lane + 32);
  const int* cr = C1 + (size_t)row * (2 * F);
  float mx = 0.f;
  for (int b = wid; b < nb; b += nw) {
    const int f0 = b * 64 + lane, f1 = f0 + 32;
    const float a0 = (float)cr[f0] * sx1 * SW1[f0], b0 = (float)cr[F + f0] * sx1 * SW1[F + f0];
    const float a1 = (float)cr[f1] * sx1 * SW1[f1], b1 = (float)cr[F + f1] * sx1 * SW1[F + f1];
    const float g0 = (a0 / (1.f + __expf(-fmaxf(-80.f, fminf(80.f, a0))))) * b0;
    const float g1 = (a1 / (1.f + __expf(-fmaxf(-80.f, fminf(80.f, a1))))) * b1;
    float v0 = g0 * s0, v1 = g1 * s1;
    fwht64Warp(v0, v1, lane);
    sm_i4h[f0] = __float2half(v0);
    sm_i4h[f1] = __float2half(v1);
    mx = fmaxf(mx, fmaxf(fabsf(v0), fabsf(v1)));
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  __shared__ float wmx[8];
  if (lane == 0) wmx[wid] = mx;
  __syncthreads();
  float gmx = (lane < nw) ? wmx[lane] : 0.f;
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) gmx = fmaxf(gmx, __shfl_xor_sync(0xffffffffu, gmx, o));
  gmx = __shfl_sync(0xffffffffu, gmx, 0);
  const float sc = (gmx > 0.f && isfinite(gmx)) ? (gmx * (1.f / 127.f)) : 1.f;
  const float isc = (gmx > 0.f && isfinite(gmx)) ? (127.f / gmx) : 0.f;
  if (threadIdx.x == 0) SX[row] = sc;
  char4* qr = reinterpret_cast<char4*>(Q2 + (size_t)row * F);
  const int f4 = F >> 2;
  for (int i = threadIdx.x; i < f4; i += blockDim.x) {
    int k0 = i * 4;
    qr[i] = make_char4(
      (signed char)max(-127, min(127, (int)rintf(__half2float(sm_i4h[k0 + 0]) * isc))),
      (signed char)max(-127, min(127, (int)rintf(__half2float(sm_i4h[k0 + 1]) * isc))),
      (signed char)max(-127, min(127, (int)rintf(__half2float(sm_i4h[k0 + 2]) * isc))),
      (signed char)max(-127, min(127, (int)rintf(__half2float(sm_i4h[k0 + 3]) * isc))));
  }
}
#else
;
#endif

template <int BITS>
__global__ void rotQuantWRowGatherK(const signed char* __restrict__ q, const float* __restrict__ sc, int grp,
                                    uint8_t* __restrict__ w_nk, float* __restrict__ sw,
                                    int K_orig, int N_orig, int K_eff, int N_eff,
                                    const int* __restrict__ k_idx, const int* __restrict__ n_idx, int n_half_fc1,
                                    float clip)
#if LF_OWN(0)
{
  const int n_e = blockIdx.x;
  if (n_e >= N_eff) return;
  int n_o = n_e;
  if (n_idx) {
    n_o = (n_half_fc1 > 0)
        ? ((n_e < n_half_fc1) ? n_idx[n_e] : ((N_orig >> 1) + n_idx[n_e - n_half_fc1]))
        : n_idx[n_e];
  }
  extern __shared__ float sm_i4f[];
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
  const int nb = K_eff >> 6;
  const float s0 = rhadSign(lane), s1 = rhadSign(lane + 32);
  for (int b = wid; b < nb; b += nw) {
    const int ke0 = b * 64 + lane, ke1 = ke0 + 32;
    const int ko0 = k_idx ? k_idx[ke0] : ke0;
    const int ko1 = k_idx ? k_idx[ke1] : ke1;
    float v0 = (float)q[(size_t)ko0 * N_orig + n_o] * sc[(size_t)(ko0 / grp) * N_orig + n_o] * s0;
    float v1 = (float)q[(size_t)ko1 * N_orig + n_o] * sc[(size_t)(ko1 / grp) * N_orig + n_o] * s1;
    fwht64Warp(v0, v1, lane);
    sm_i4f[ke0] = v0;
    sm_i4f[ke1] = v1;
  }
  __syncthreads();
  float mx = 0.f;
  for (int i = threadIdx.x; i < K_eff; i += blockDim.x) mx = fmaxf(mx, fabsf(sm_i4f[i]));
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  __shared__ float wmx[8];
  if (lane == 0) wmx[wid] = mx;
  __syncthreads();
  float gmx = (lane < nw) ? wmx[lane] : 0.f;
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) gmx = fmaxf(gmx, __shfl_xor_sync(0xffffffffu, gmx, o));
  gmx = __shfl_sync(0xffffffffu, gmx, 0);
  const float qm = (BITS == 4) ? 7.f : 127.f;
  const float cmx = gmx * clip;
  const float wsc = (cmx > 0.f && isfinite(cmx)) ? (cmx / qm) : 1.f;
  const float isc = (cmx > 0.f && isfinite(cmx)) ? (qm / cmx) : 0.f;
  if (threadIdx.x == 0) sw[n_e] = wsc;
  if constexpr (BITS == 4) {
    uint8_t* dst = w_nk + (size_t)n_e * (K_eff >> 1);
    const int k2 = K_eff >> 1;
    for (int i = threadIdx.x; i < k2; i += blockDim.x) {
      int q0 = max(-7, min(7, (int)rintf(sm_i4f[2 * i] * isc)));
      int q1 = max(-7, min(7, (int)rintf(sm_i4f[2 * i + 1] * isc)));
      dst[i] = (uint8_t)((q0 & 0xF) | ((q1 & 0xF) << 4));
    }
  } else {
    signed char* dst = (signed char*)w_nk + (size_t)n_e * K_eff;
    const int k4 = K_eff >> 2;
    char4* d4 = reinterpret_cast<char4*>(dst);
    for (int i = threadIdx.x; i < k4; i += blockDim.x) {
      int k0 = i * 4;
      d4[i] = make_char4(
        (signed char)max(-127, min(127, (int)rintf(sm_i4f[k0 + 0] * isc))),
        (signed char)max(-127, min(127, (int)rintf(sm_i4f[k0 + 1] * isc))),
        (signed char)max(-127, min(127, (int)rintf(sm_i4f[k0 + 2] * isc))),
        (signed char)max(-127, min(127, (int)rintf(sm_i4f[k0 + 3] * isc))));
    }
  }
}
#else
;
#endif

__global__ void i8EpiV4K(const int* __restrict__ C, const float* __restrict__ SX,
                         const float* __restrict__ SW, float* __restrict__ Y,
                         int R, int N, float alpha, float beta)
#if LF_OWN(0)
{
  const int n4 = N >> 2;
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (size_t)R * n4) return;
  const int r = (int)(idx / n4), c4 = (int)(idx - (size_t)r * n4);
  const float sa = SX[r] * alpha;
  const int4 cv = reinterpret_cast<const int4*>(C)[idx];
  const float4 swv = reinterpret_cast<const float4*>(SW)[c4];
  float4 out = make_float4((float)cv.x * sa * swv.x, (float)cv.y * sa * swv.y,
                           (float)cv.z * sa * swv.z, (float)cv.w * sa * swv.w);
  if (beta != 0.f) {
    const float4 p = reinterpret_cast<const float4*>(Y)[idx];
    out.x = fmaf(beta, p.x, out.x); out.y = fmaf(beta, p.y, out.y);
    out.z = fmaf(beta, p.z, out.z); out.w = fmaf(beta, p.w, out.w);
  }
  reinterpret_cast<float4*>(Y)[idx] = out;
}
#else
;
#endif

struct WKey {
  int dev = -1;
  const signed char* codes = nullptr;
  const float* scales = nullptr;
  int K = 0, N = 0, grp = 0, layer = -1, kind = 0;  // 0=linear, 1=fc1, 2=fc2
  bool isI4 = false;
  bool operator==(const WKey& o) const {
    return dev == o.dev && codes == o.codes && scales == o.scales &&
           K == o.K && N == o.N && grp == o.grp && layer == o.layer && kind == o.kind && isI4 == o.isI4;
  }
};
struct WKeyHash {
  size_t operator()(const WKey& k) const {
    size_t h = (size_t)k.dev * 1315423911u;
    h ^= (size_t)(uintptr_t)k.codes + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= (size_t)(uintptr_t)k.scales + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= (size_t)k.K * 2654435761u ^ ((size_t)k.N * 2246822519u) ^ ((size_t)k.grp * 3266489917u);
    h ^= (size_t)(k.layer + 17) * 668265263u ^ ((size_t)k.kind * 374761393u) ^ ((size_t)k.isI4 * 2654435769u);
    return h;
  }
};
struct WEntry {
  int dev = -1;
  uint8_t* w = nullptr;
  float* sw = nullptr;
  int K_eff = 0, N_eff = 0;
  bool isI4 = false;
};
struct LayerComp { int dev = -1; int F_kept = 0; int* idx_dev = nullptr; };

struct State {
  bool inited = false, enabled = false, compact = false, declineFc2Set = false, logged = false;
  bool shapeWarned = false, statsPrinted = false;
  int splitLayer = -1, declineFc2Layer = -2, boundDev = -1, boundLayers = 0, compactLayers = 0, compactFfn = 0;
  float clip = 0.80f;
  uint64_t callsI4 = 0, callsI8 = 0, callsDecline = 0;
  std::vector<LayerComp> lcomp;
  std::unordered_map<WKey, WEntry, WKeyHash> wcache;
  int curLayer = -1, maxK = 0, maxN = 0;
};

inline State& state() { static LF_TLS State s; return s; }
inline int curDevice() { int d = 0; return (cudaGetDevice(&d) == cudaSuccess) ? d : -1; }

inline void printStats(const char* why = "exit") {
  State& st = state();
  if (st.statsPrinted) return;
  if (!(st.callsI4 || st.callsI8 || st.callsDecline)) return;
  if (const char* sv = getenv("LF_ESMC_I4R_STATS"); sv && sv[0] && sv[0] != '0') {
    st.statsPrinted = true;
    fprintf(stderr, "LF_ESMC_I4R_STATS (%s; host decisions, captured graph replays not counted): i4=%llu i8=%llu decline=%llu\n",
            why, (unsigned long long)st.callsI4, (unsigned long long)st.callsI8, (unsigned long long)st.callsDecline);
  }
}

// #2247: the INT8-only path uses RHad64 + cuBLAS. The packed INT4
// product consumes K in groups of 128, so retain that alignment for
// every layer in mixed mode, including compacted FFNs.
inline int widthStep(const State& st) { return st.splitLayer <= 0 ? 64 : 128; }

inline void noteShape(int C, int F) {
  State& st = state();
  if (!st.enabled || st.shapeWarned) return;
  const int step = widthStep(st);
  if (C % step || F % step) {
    st.shapeWarned = true;
    fprintf(stderr, "LF_ESMC_I4R: unsupported width C=%d F=%d (need multiples of %d), declining unsupported products\n", C, F, step);
  }
}

inline bool parseStrictInt(const char* s, int& out) {
  if (!s || !s[0]) return false;
  errno = 0;
  char* end = nullptr;
  long v = strtol(s, &end, 10);
  if (errno == ERANGE || end == s || *end != '\0' || v < INT_MIN || v > INT_MAX) return false;
  out = (int)v;
  return true;
}

inline void reset() {
  State& st = state();
  const int prevDev = curDevice();
  printStats("reset");
  for (auto& kv : st.wcache) {
    if (kv.second.dev >= 0 && kv.second.dev != prevDev) cudaSetDevice(kv.second.dev);
    if (kv.second.w) CK(lfFree(kv.second.w));
    if (kv.second.sw) CK(lfFree(kv.second.sw));
  }
  st.wcache.clear();
  for (auto& lc : st.lcomp) {
    if (lc.idx_dev) {
      if (lc.dev >= 0 && lc.dev != prevDev) cudaSetDevice(lc.dev);
      CK(lfFree(lc.idx_dev));
      lc.idx_dev = nullptr;
    }
    lc.F_kept = 0; lc.dev = -1;
  }
  st.lcomp.clear();
  if (prevDev >= 0) cudaSetDevice(prevDev);
  st.inited = false; st.enabled = false; st.compact = false; st.declineFc2Set = false;
  st.declineFc2Layer = -2; st.boundDev = -1; st.boundLayers = 0; st.compactLayers = 0; st.compactFfn = 0;
  st.curLayer = -1; st.maxK = 0; st.maxN = 0; st.logged = false; st.shapeWarned = false; st.statsPrinted = false;
  st.splitLayer = -1; st.clip = 0.80f;
  st.callsI4 = 0; st.callsI8 = 0; st.callsDecline = 0;
}

inline void ensureInit(int layers, int ffn) {
  State& st = state();
  const int dev = curDevice();
  if (st.inited && (st.boundDev != dev || st.boundLayers != layers ||
                    (st.compact && (st.compactLayers != layers || st.compactFfn != ffn)))) reset();
  if (st.inited) return;
  st.inited = true;
  st.boundDev = dev;
  st.boundLayers = layers;
  static LF_TLS bool hookInstalled = false;
  if (!hookInstalled) {
    hookInstalled = true;
    FORGET_HOOKS.push_back([] { esmc_i4r::reset(); });
    std::atexit([] { esmc_i4r::printStats("exit"); });
  }
  const char* ev = getenv("LF_ESMC_I4R");
  if (!ev || !ev[0] || ev[0] == '0') return;
  if (ccOf() < 80) {
    fprintf(stderr, "LF_ESMC_I4R: requires sm_80+ (found sm_%d), staying on stock path\n", ccOf());
    return;
  }
  if (const char* sv = getenv("LF_ESMC_I4R_SPLIT"); sv && sv[0]) {
    int parsed = 0;
    if (!parseStrictInt(sv, parsed)) {
      fprintf(stderr, "LF_ESMC_I4R: invalid LF_ESMC_I4R_SPLIT='%s' (expected integer), staying on stock path\n", sv);
      return;
    }
    st.splitLayer = parsed;
    if (st.splitLayer < 0) {
      fprintf(stderr, "LF_ESMC_I4R: LF_ESMC_I4R_SPLIT=%d (< 0) keeps all %d layers on the INT8 path\n", st.splitLayer, layers);
    }
  } else if (layers == 80) {
    st.splitLayer = 44;  // default tested on ESM-C 6B (80 layers)
  } else {
    fprintf(stderr, "LF_ESMC_I4R: no default split for %d-layer model (default 44 is 80-layer ESM-C 6B only); set LF_ESMC_I4R_SPLIT=<L> explicitly, staying on stock path\n", layers);
    return;
  }
  st.enabled = true;
  if (const char* cv = getenv("LF_ESMC_I4R_CLIP"); cv && cv[0]) {
    float c = (float)atof(cv);
    if (c > 0.f && c <= 1.f) st.clip = c;
  }
  if (const char* dv = getenv("LF_ESMC_I4R_DECLINE_FC2"); dv && dv[0]) {
    int dl = -2;
    if (parseStrictInt(dv, dl)) {
      st.declineFc2Set = true;
      st.declineFc2Layer = dl;
      fprintf(stderr, "LF_ESMC_I4R_DECLINE_FC2: forcing FC2 decline on layer %d\n", st.declineFc2Layer);
    } else {
      fprintf(stderr, "LF_ESMC_I4R_DECLINE_FC2: ignoring malformed value '%s'\n", dv);
    }
  }
  if (const char* mp = getenv("LF_ESMC_I4R_COMPACT"); mp && mp[0]) {
    FILE* f = fopen(mp, "rb");
    if (!f) { fprintf(stderr, "LF_ESMC_I4R_COMPACT: cannot open %s\n", mp); lfExit(1); }
    fseek(f, 0, SEEK_END); const long sz = ftell(f); fseek(f, 0, SEEK_SET);
    const long expected = (long)layers * ffn;
    if (sz != expected) { fclose(f); fprintf(stderr, "LF_ESMC_I4R_COMPACT: %s is %ld B, expected %ld B\n", mp, sz, expected); lfExit(1); }
    std::vector<uint8_t> mask((size_t)sz);
    if (fread(mask.data(), 1, (size_t)sz, f) != (size_t)sz) { fclose(f); fprintf(stderr, "LF_ESMC_I4R_COMPACT: short read\n"); lfExit(1); }
    fclose(f);
    st.lcomp.resize(layers);
    st.compactLayers = layers; st.compactFfn = ffn;
    long keptTot = 0, fullTot = 0; int prunedLayers = 0, skippedLayers = 0;
    for (int l = 0; l < layers; ++l) {
      std::vector<int> alive; alive.reserve(ffn);
      for (int c = 0; c < ffn; ++c) if (mask[(size_t)l * ffn + c] == 0) alive.push_back(c);
      const int step = widthStep(st);
      const int keptWidth = ((int)alive.size() + step - 1) / step * step;
      if (keptWidth > 0 && keptWidth < ffn) {
        for (int c = 0; c < ffn && (int)alive.size() < keptWidth; ++c) if (mask[(size_t)l * ffn + c] != 0) alive.push_back(c);
        st.lcomp[l].dev = dev; st.lcomp[l].F_kept = keptWidth;
        CK(keptMalloc(&st.lcomp[l].idx_dev, (size_t)keptWidth * sizeof(int)));
        CK(cudaMemcpy(st.lcomp[l].idx_dev, alive.data(), (size_t)keptWidth * sizeof(int), cudaMemcpyHostToDevice));
        keptTot += keptWidth; fullTot += ffn; ++prunedLayers;
      } else if ((int)alive.size() < ffn) {
        ++skippedLayers;
      }
    }
    st.compact = prunedLayers > 0;
    fprintf(stderr, "LF_ESMC_I4R_COMPACT: loaded %s (%d layers admitted, %d rounded to full width, %ld/%ld = %.1f%% kept)\n",
            mp, prunedLayers, skippedLayers, keptTot, fullTot,
            fullTot ? 100.0 * (double)keptTot / (double)fullTot : 100.0);
  }
}

inline bool active(int layers, int ffn) { ensureInit(layers, ffn); return state().enabled; }

inline WKey makeKey(const signed char* q, const float* sc, int g, int K, int N, int layer, int kind, bool isI4) {
  WKey k; k.dev = curDevice(); k.codes = q; k.scales = sc; k.K = K; k.N = N; k.grp = g; k.layer = layer; k.kind = kind; k.isI4 = isI4; return k;
}

inline void effectiveDims(int K, int N, int layer, int kind, int& K_eff, int& N_eff,
                          const int*& kIdx, const int*& nIdx, int& nHalf) {
  State& st = state();
  K_eff = K; N_eff = N; kIdx = nullptr; nIdx = nullptr; nHalf = 0;
  if (st.compact && layer >= 0 && layer < (int)st.lcomp.size() && st.lcomp[layer].F_kept > 0) {
    const int fk = st.lcomp[layer].F_kept;
    if (kind == 1 && N == 2 * st.compactFfn) { N_eff = 2 * fk; nIdx = st.lcomp[layer].idx_dev; nHalf = fk; }
    else if (kind == 2 && K == st.compactFfn) { K_eff = fk; kIdx = st.lcomp[layer].idx_dev; }
  }
}

inline size_t scratchNeedBytes(const char* name, size_t n, size_t elemSize) {
  const std::string raw = SCRATCH_NS ? (std::string(SCRATCH_NS) + name) : std::string(name);
  const std::string key = SCRATCH_NS ? raw : heldAs(raw);
  auto it = SCRATCH.find(key);
  if (it != SCRATCH.end() && it->second.second >= n * elemSize) return 0;
  return std::max<size_t>(n, 1) * elemSize;
}

inline bool checkRoom(size_t needBytes) {
  if (needBytes == 0) return true;
  // Reuse eager packs and scratch in a repeated-length graph. If the first
  // record declined for lack of space, never introduce a cold pack into
  // capture merely because room has opened up since then.
  if (!lfOutsideCapture(STREAM)) return false;
  size_t freeB = 0, totalB = 0;
  if (cudaMemGetInfo(&freeB, &totalB) != cudaSuccess) return false;
  const size_t totalNeed = needBytes + (1ULL << 30);
  if (freeB < totalNeed) {
    if (!state().logged) {
      state().logged = true;
      fprintf(stderr, "LF_ESMC_I4R: insufficient free VRAM (%zu MB < %zu MB), falling back\n", freeB >> 20, totalNeed >> 20);
    }
    return false;
  }
  return true;
}

inline const WEntry& ensureWeight(const WKey& key, const int* kIdx, const int* nIdx, int nHalf,
                                  int K_eff, int N_eff, cudaStream_t stream) {
  State& st = state();
  auto it = st.wcache.find(key);
  if (it != st.wcache.end()) return it->second;
  WEntry e; e.dev = key.dev; e.K_eff = K_eff; e.N_eff = N_eff; e.isI4 = key.isI4;
  const size_t wsz = (size_t)N_eff * (key.isI4 ? (size_t)(K_eff >> 1) : (size_t)K_eff);
  CK(keptMalloc(&e.w, wsz));
  CK(keptMalloc(&e.sw, (size_t)N_eff * sizeof(float)));
  const size_t sm = (size_t)K_eff * sizeof(float);
  if (key.isI4) {
    if (sm > 49152) CK(cudaFuncSetAttribute(rotQuantWRowGatherK<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm));
    rotQuantWRowGatherK<4><<<N_eff, 256, sm, stream>>>(key.codes, key.scales, key.grp, e.w, e.sw, key.K, key.N, K_eff, N_eff, kIdx, nIdx, nHalf, st.clip);
  } else {
    if (sm > 49152) CK(cudaFuncSetAttribute(rotQuantWRowGatherK<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm));
    rotQuantWRowGatherK<8><<<N_eff, 256, sm, stream>>>(key.codes, key.scales, key.grp, e.w, e.sw, key.K, key.N, K_eff, N_eff, kIdx, nIdx, nHalf, 1.f);
  }
  if (!st.logged) {
    st.logged = true;
    fprintf(stderr, "LF_ESMC_I4R: active (IMMA.16864 INT4 L<%d + IMMA.16832 INT8 L>=%d, clip=%.2f, compact=%d)\n",
            st.splitLayer, st.splitLayer, st.clip, (int)st.compact);
  }
  return st.wcache.emplace(key, e).first->second;
}

inline bool canRunLinear(const signed char* q, const float* sc, int g, int R, int K, int N, int layer,
                         bool& isI4Out, size_t& wNeedOut) {
  State& st = state();
  if (!st.enabled || R <= 0 || R > 65535 || layer < 0 || K % widthStep(st) || (N & 3) != 0) return false;
  isI4Out = (layer < st.splitLayer);
  const WKey key = makeKey(q, sc, g, K, N, layer, 0, isI4Out);
  wNeedOut = 0;
  if (st.wcache.find(key) == st.wcache.end()) {
    wNeedOut = (size_t)N * (isI4Out ? (size_t)(K >> 1) : (size_t)K) + (size_t)N * sizeof(float);
  }
  return true;
}

inline bool runLinear(cublasHandle_t H, cudaStream_t stream, const __half* xh,
                      const signed char* q, const float* sc, int g,
                      float* Y, int R, int K, int N, float beta, float alpha, int layer,
                      uint8_t* qScratch, float* sxScratch, int* ci32Scratch, size_t scratchBytes = 0) {
  State& st = state();
  bool isI4 = false;
  size_t wNeed = 0;
  if (!canRunLinear(q, sc, g, R, K, N, layer, isI4, wNeed)) return false;
  if (!qScratch || !sxScratch || (!isI4 && !ci32Scratch)) return false;
  if (!checkRoom(wNeed + scratchBytes)) return false;
  const WKey key = makeKey(q, sc, g, K, N, layer, 0, isI4);
  const WEntry& we = ensureWeight(key, nullptr, nullptr, 0, K, N, stream);
  if (we.isI4) {
    rotQuantActRowK<4><<<R, 256, (size_t)we.K_eff * sizeof(__half), stream>>>(xh, qScratch, sxScratch, R, R, we.K_eff, st.clip);
    dim3 gr((we.N_eff + 127) / 128, (R + 127) / 128);
    immaI4RowK<128, 128, 3, 4, 4><<<gr, 256, 49152, stream>>>(qScratch, sxScratch, we.w, we.sw, Y, R, we.N_eff, we.K_eff >> 1, alpha, beta);
    st.callsI4++;
  } else {
    const int Rp = ((R + 7) / 8) * 8;
    const int one = 1, zero = 0;
    rotQuantActRowK<8><<<Rp, 256, (size_t)we.K_eff * sizeof(__half), stream>>>(xh, qScratch, sxScratch, R, Rp, we.K_eff, 1.f);
    CB(cublasGemmEx(H, CUBLAS_OP_T, CUBLAS_OP_N, we.N_eff, Rp, we.K_eff, &one,
                    we.w, CUDA_R_8I, we.K_eff, qScratch, CUDA_R_8I, we.K_eff, &zero,
                    ci32Scratch, CUDA_R_32I, we.N_eff, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    const size_t tot4 = (size_t)R * (size_t)(we.N_eff >> 2);
    i8EpiV4K<<<(unsigned)((tot4 + 255) / 256), 256, 0, stream>>>(ci32Scratch, sxScratch, we.sw, Y, R, we.N_eff, alpha, beta);
    st.callsI8++;
  }
  return true;
}

inline bool canRunFfn(const signed char* q1, const float* sc1, int g1,
                      const signed char* q2, const float* sc2, int g2,
                      int R, int C, int F, int layer, size_t scratchBytes,
                      bool* isI4Out = nullptr, int* fEffOut = nullptr,
                      WKey* k1Out = nullptr, WKey* k2Out = nullptr,
                      int* K1eOut = nullptr, int* N1eOut = nullptr, const int** kIdx1Out = nullptr, const int** nIdx1Out = nullptr, int* nh1Out = nullptr,
                      int* K2eOut = nullptr, int* N2eOut = nullptr, const int** kIdx2Out = nullptr, const int** nIdx2Out = nullptr, int* nh2Out = nullptr) {
  State& st = state();
  if (!st.enabled || R <= 0 || R > 65535 || C <= 0 || F <= 0) return false;
  const int step = widthStep(st);
  if (layer < 0 || C % step || (F & 63) != 0) return false;
  if (st.declineFc2Set && (st.declineFc2Layer == -1 || st.declineFc2Layer == layer)) return false;
  const bool isI4 = (layer < st.splitLayer);
  const WKey k1 = makeKey(q1, sc1, g1, C, 2 * F, layer, 1, isI4);
  const WKey k2 = makeKey(q2, sc2, g2, F, C, layer, 2, isI4);
  int K1e, N1e, nh1, K2e, N2e, nh2;
  const int *kIdx1, *nIdx1, *kIdx2, *nIdx2;
  effectiveDims(C, 2 * F, layer, 1, K1e, N1e, kIdx1, nIdx1, nh1);
  effectiveDims(F, C, layer, 2, K2e, N2e, kIdx2, nIdx2, nh2);
  if ((N1e & 1) != 0 || (N1e >> 1) != K2e || K2e % step || K1e % step || (N2e & 3) != 0) return false;
  size_t need = scratchBytes;
  if (st.wcache.find(k1) == st.wcache.end()) need += (size_t)N1e * (isI4 ? (size_t)(K1e >> 1) : (size_t)K1e) + (size_t)N1e * sizeof(float);
  if (st.wcache.find(k2) == st.wcache.end()) need += (size_t)N2e * (isI4 ? (size_t)(K2e >> 1) : (size_t)K2e) + (size_t)N2e * sizeof(float);
  if (!checkRoom(need)) return false;
  if (isI4Out) *isI4Out = isI4;
  if (fEffOut) *fEffOut = N1e >> 1;
  if (k1Out) *k1Out = k1;
  if (k2Out) *k2Out = k2;
  if (K1eOut) *K1eOut = K1e;
  if (N1eOut) *N1eOut = N1e;
  if (kIdx1Out) *kIdx1Out = kIdx1;
  if (nIdx1Out) *nIdx1Out = nIdx1;
  if (nh1Out) *nh1Out = nh1;
  if (K2eOut) *K2eOut = K2e;
  if (N2eOut) *N2eOut = N2e;
  if (kIdx2Out) *kIdx2Out = kIdx2;
  if (nIdx2Out) *nIdx2Out = nIdx2;
  if (nh2Out) *nh2Out = nh2;
  return true;
}

inline bool tryRunFfn(cublasHandle_t H, cudaStream_t stream, const __half* xnh,
                      const signed char* q1, const float* sc1, int g1,
                      const signed char* q2, const float* sc2, int g2,
                      float* xOut, int R, int C, int F, float alpha2, float beta2, int layer,
                      uint8_t* qScratch, float* sxScratch, int* ci32Scratch, float* fc1fScratch,
                      size_t scratchBytes = 0) {
  State& st = state();
  bool isI4 = false;
  WKey k1, k2;
  int K1e, N1e, nh1, K2e, N2e, nh2;
  const int *kIdx1, *nIdx1, *kIdx2, *nIdx2;
  if (!canRunFfn(q1, sc1, g1, q2, sc2, g2, R, C, F, layer, scratchBytes,
                 &isI4, nullptr, &k1, &k2, &K1e, &N1e, &kIdx1, &nIdx1, &nh1, &K2e, &N2e, &kIdx2, &nIdx2, &nh2)) {
    return false;
  }
  if (!qScratch || !sxScratch || (isI4 ? !fc1fScratch : !ci32Scratch)) return false;

  const WEntry& w1 = ensureWeight(k1, kIdx1, nIdx1, nh1, K1e, N1e, stream);
  const WEntry& w2 = ensureWeight(k2, kIdx2, nIdx2, nh2, K2e, N2e, stream);
  const int fEff = w1.N_eff >> 1;
  if (isI4) {
    rotQuantActRowK<4><<<R, 256, (size_t)w1.K_eff * sizeof(__half), stream>>>(xnh, qScratch, sxScratch, R, R, w1.K_eff, st.clip);
    dim3 g1d((w1.N_eff + 127) / 128, (R + 127) / 128);
    immaI4RowK<128, 128, 3, 4, 4><<<g1d, 256, 49152, stream>>>(qScratch, sxScratch, w1.w, w1.sw, fc1fScratch, R, w1.N_eff, w1.K_eff >> 1, 1.f, 0.f);
    swigluRotI4RowK<<<R, 256, (size_t)fEff * sizeof(__half), stream>>>(fc1fScratch, qScratch, sxScratch, R, fEff, st.clip);
    dim3 g2d((w2.N_eff + 127) / 128, (R + 127) / 128);
    immaI4RowK<128, 128, 3, 4, 4><<<g2d, 256, 49152, stream>>>(qScratch, sxScratch, w2.w, w2.sw, xOut, R, w2.N_eff, fEff >> 1, alpha2, beta2);
    st.callsI4++;
  } else {
    const int Rp = ((R + 7) / 8) * 8;
    const int one = 1, zero = 0;
    rotQuantActRowK<8><<<Rp, 256, (size_t)w1.K_eff * sizeof(__half), stream>>>(xnh, qScratch, sxScratch, R, Rp, w1.K_eff, 1.f);
    CB(cublasGemmEx(H, CUBLAS_OP_T, CUBLAS_OP_N, w1.N_eff, Rp, w1.K_eff, &one,
                    w1.w, CUDA_R_8I, w1.K_eff, qScratch, CUDA_R_8I, w1.K_eff, &zero,
                    ci32Scratch, CUDA_R_32I, w1.N_eff, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    fusedFc1I8RowK<<<Rp, 256, (size_t)fEff * sizeof(__half), stream>>>(ci32Scratch, w1.sw, (signed char*)qScratch, sxScratch, R, Rp, fEff);
    CB(cublasGemmEx(H, CUBLAS_OP_T, CUBLAS_OP_N, w2.N_eff, Rp, fEff, &one,
                    w2.w, CUDA_R_8I, fEff, qScratch, CUDA_R_8I, fEff, &zero,
                    ci32Scratch, CUDA_R_32I, w2.N_eff, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    const size_t tot4 = (size_t)R * (size_t)(w2.N_eff >> 2);
    i8EpiV4K<<<(unsigned)((tot4 + 255) / 256), 256, 0, stream>>>(ci32Scratch, sxScratch, w2.sw, xOut, R, w2.N_eff, alpha2, beta2);
    st.callsI8++;
  }
  return true;
}

}  // namespace esmc_i4r
#endif  // LF_ESMC_I4R_BUILD
