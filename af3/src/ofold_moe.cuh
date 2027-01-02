// OFold's mixture of experts (ofold/modules/moe, colabfold-jax network/ofold.py _moe_page): 64 routed experts and one
// shared expert. The router is sigmoid(W x); the experts are chosen on the score plus the routing biases of the
// position's modality group (4 token modalities, 10 modality pairs) and a global bias, top 7 (the lower index first on
// a tie, as a stable argsort); the selected raw scores, renormalised, weight the experts' outputs. A masked position
// gives zero and is routed to nothing.
//
// The routed experts run as a grouped GEMM over only the selected (position, expert) pairs: the positions sorted into
// per-expert segments padded to the tile height, one tile of one expert a block, no host round trip.
#pragma once

#ifndef LF_OFOLD_MOE80_FS_H16
#define LF_OFOLD_MOE80_FS_H16 0
#endif
#if LF_OFOLD_MOE80_FS_H16 < 0 || LF_OFOLD_MOE80_FS_H16 > 1
#error "LF_OFOLD_MOE80_FS_H16 must be 0 or 1"
#endif
#ifndef LF_OFOLD_MOE80_FS_H16_ADD
#define LF_OFOLD_MOE80_FS_H16_ADD 0
#endif
#if LF_OFOLD_MOE80_FS_H16_ADD < 0 || LF_OFOLD_MOE80_FS_H16_ADD > 1
#error "LF_OFOLD_MOE80_FS_H16_ADD must be 0 or 1"
#endif
#if LF_OFOLD_MOE80_FS_H16_ADD && !LF_OFOLD_MOE80_FS_H16
#warning "LF_OFOLD_MOE80_FS_H16_ADD=1 has no effect without LF_OFOLD_MOE80_FS_H16=1"
#endif
#include "ofold_ops.cuh"
#include "ofold_moe90.h"
#include <atomic>
#include <mma.h>
#if defined(LF_OFOLD_MOE120_MX8) && LF_OFOLD_MOE120_MX8 && defined(CUDART_VERSION) && CUDART_VERSION >= 12080
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cstdio>
#include <map>
#include <tuple>
#include <type_traits>
#endif

#ifndef LF_OFOLD_MOE80
#define LF_OFOLD_MOE80 1
#endif
#ifndef LF_OFOLD_MOE80_V2
#define LF_OFOLD_MOE80_V2 0
#endif
#ifndef LF_OFOLD_MOE80_V3
#define LF_OFOLD_MOE80_V3 1
#endif
#ifndef LF_OFOLD_MOE80_I8
#define LF_OFOLD_MOE80_I8 0
#endif
#ifndef LF_OFOLD_MOE80_I8_V2
#define LF_OFOLD_MOE80_I8_V2 0
#endif
// 0 off, 1 all eligible devices, 2 Ampere only. Independent of LF_OFOLD_FLASH80_W6.
#ifndef LF_OFOLD_MOE80_W6
#define LF_OFOLD_MOE80_W6 2
#endif
// Both Hopper compact paths reuse the W6 combine kernel. W6=2 keeps that
// kernel available on Hopper without enabling the Ampere dispatch there.
#if LF_OFOLD_MOE90 && LF_OFOLD_MOE90_S16 && !LF_OFOLD_MOE80_W6
#error "LF_OFOLD_MOE90_S16 requires LF_OFOLD_MOE80_W6=1 or 2 for the compact combine"
#endif
// Wave-8 Move-37: Direct half* MoE bridge (zero float* intermediate + Diffusion PreQuantI8/Half MoE; 0 off, 1 all sm_80+, 2 Ampere only).
#ifndef LF_OFOLD_HALF_MOE_BRIDGE
#define LF_OFOLD_HALF_MOE_BRIDGE 2
#endif
#define LF_OFOLD_MOE80_ANY (LF_OFOLD_MOE80 || LF_OFOLD_MOE80_V2 || LF_OFOLD_MOE80_V3 || LF_OFOLD_MOE80_I8 || LF_OFOLD_MOE80_I8_V2 || LF_OFOLD_MOE80_W6)
#define LF_OFOLD_MOE80_V2_ANY (LF_OFOLD_MOE80_V2 || LF_OFOLD_MOE80_I8 || LF_OFOLD_MOE80_V3 || LF_OFOLD_MOE80_I8_V2 || LF_OFOLD_MOE80_W6)
#define LF_OFOLD_MOE80_I8_ANY (LF_OFOLD_MOE80_I8 || LF_OFOLD_MOE80_I8_V2 || LF_OFOLD_MOE80_W6)
#define LF_OFOLD_MOE80_V3_ANY (LF_OFOLD_MOE80_V3 || LF_OFOLD_MOE80_I8_V2 || LF_OFOLD_MOE80_W6)

namespace ofo {

inline bool ofoldUseMoeI8W6() {
#if LF_OFOLD_RUNTIME_FP8
  return useOfoldRuntimeI8();
#elif LF_OFOLD_MOE80_I8 || LF_OFOLD_MOE80_I8_V2
  return !EXACT;
#else
  return false;
#endif
}

inline bool ofoldUseHalfMoeBridge() {
#if LF_OFOLD_HALF_MOE_BRIDGE
  return !EXACT && useW6OnDevice(LF_OFOLD_HALF_MOE_BRIDGE);
#elif LF_OFOLD_RUNTIME_FP8
  return useOfoldRuntimeI8();
#else
  return false;
#endif
}

constexpr int NE = 64, TOPK = 7, TM = 64;   // experts, chosen, tile height (a segment is padded to it)

// one position a thread: sel ascending by expert (the combine's summation order), w the renormalised scores
__global__ void routeK(const float* __restrict__ logits, const int* __restrict__ groups, const float* __restrict__ valid,
                       const float* __restrict__ rbias, const float* __restrict__ gbias, int* __restrict__ sel,
                       float* __restrict__ wsel, int* __restrict__ counts, size_t P) 
#if LF_OFOLD_OWN(9)
{
  size_t p = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= P) return;
  if (valid && valid[p] == 0.f) {
    for (int k = 0; k < TOPK; ++k) { sel[p * TOPK + k] = -1; wsel[p * TOPK + k] = 0.f; }
    return;
  }
  const float* lg = logits + p * NE;
  const float* rb = rbias + (size_t)groups[p] * NE;
  float key[NE];
  for (int e = 0; e < NE; ++e) key[e] = (1.f / (1.f + expf(-lg[e])) + rb[e]) + gbias[e];
  int chosen[TOPK];
  unsigned long long taken = 0;
  for (int k = 0; k < TOPK; ++k) {
    int best = -1; float bv = 0.f;
    for (int e = 0; e < NE; ++e)
      if (!((taken >> e) & 1ull) && (best < 0 || key[e] > bv)) { best = e; bv = key[e]; }
    taken |= 1ull << best; chosen[k] = best;
  }
  // ascending by expert
  for (int a = 1; a < TOPK; ++a) for (int b = a; b > 0 && chosen[b - 1] > chosen[b]; --b) { int t = chosen[b]; chosen[b] = chosen[b - 1]; chosen[b - 1] = t; }
  float sc[TOPK], s = 0.f;
  for (int k = 0; k < TOPK; ++k) { sc[k] = 1.f / (1.f + expf(-lg[chosen[k]])); }
  // (the sum in selection order is what JAX's w.sum takes; the set is the same, the order of seven positive
  // terms moves the last bit at most)
  for (int k = 0; k < TOPK; ++k) s += sc[k];
  s = fmaxf(s, 1.17549435e-38f);
  for (int k = 0; k < TOPK; ++k) {
    sel[p * TOPK + k] = chosen[k]; wsel[p * TOPK + k] = sc[k] / s;
    atomicAdd(&counts[chosen[k]], 1);
  }
}
#else
;
#endif
// per expert: its segment's offset (padded to TM) and the expert of every tile; cursor zeroed
__global__ void scanK(const int* counts, int* offset, int* cursor, int* tileExpert, int* nTiles, int tm) 
#if LF_OFOLD_OWN(9)
{
  __shared__ int off[NE + 1];
  if (threadIdx.x == 0) {
    int o = 0;
    for (int e = 0; e < NE; ++e) { off[e] = o; o += (counts[e] + tm - 1) / tm * tm; }
    off[NE] = o; *nTiles = o / tm;
  }
  __syncthreads();
  int e = threadIdx.x;
  if (e < NE) {
    offset[e] = off[e]; cursor[e] = 0;
    for (int t = off[e] / tm; t < off[e + 1] / tm; ++t) tileExpert[t] = e;
  }
}
#else
;
#endif
__global__ void assignK(const int* sel, const int* offset, int* cursor, int* slotPos, int* posSlot, size_t P) 
#if LF_OFOLD_OWN(9)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= P * TOPK) return;
  int e = sel[t];
  if (e < 0) { posSlot[t] = -1; return; }
  int s = offset[e] + atomicAdd(&cursor[e], 1);
  slotPos[s] = (int)(t / TOPK);
  posSlot[t] = s;
}
#else
;
#endif
// Y[slot, n] = sum_c A[row(slot), c] W_e[n, c]   (DUAL: silu(A W1_e^T) * (A W2_e^T))
// row(slot) = gather[slot] (or slot); a padding slot (gather -1) reads zeros. One TM x 64 tile a block.
__device__ __forceinline__ float wf(float v) { return v; }
__device__ __forceinline__ float wf(half v) { return __half2float(v); }
template <bool DUAL, class TW>
__global__ void __launch_bounds__(256) groupedK(const float* __restrict__ A, int lda, const int* __restrict__ gather,
                                                const TW* __restrict__ W1, const TW* __restrict__ W2, long long wStride,
                                                int N, int C, const int* __restrict__ tileExpert,
                                                const int* __restrict__ nTiles, float* __restrict__ Y) 
#if LF_OFOLD_OWN(9)
{
  const int tile = blockIdx.x;
  if (tile >= *nTiles) return;
  const int e = tileExpert[tile];
  const int n0 = blockIdx.y * 64;
  const TW* w1 = W1 + (long long)e * wStride;
  const TW* w2 = DUAL ? W2 + (long long)e * wStride : nullptr;
  __shared__ float As[16][TM + 1];
  __shared__ float B1[16][64 + 1];
  __shared__ float B2[DUAL ? 16 : 1][64 + 1];
  __shared__ int rows[TM];
  const int tid = threadIdx.x;
  if (tid < TM) { int s = tile * TM + tid; rows[tid] = gather ? gather[s] : s; }
  __syncthreads();
  const int tr = tid / 16, tc = tid % 16;   // 16 x 16 threads, 4 x 4 outputs each
  float acc1[4][4] = {}, acc2[4][4] = {};
  for (int k0 = 0; k0 < C; k0 += 16) {
    for (int q = tid; q < TM * 16; q += 256) {
      int r = q / 16, kk = q % 16; int row = rows[r];
      As[kk][r] = row < 0 ? 0.f : A[(size_t)row * lda + k0 + kk];
    }
    for (int q = tid; q < 64 * 16; q += 256) {
      int n = q / 16, kk = q % 16;
      bool in = n0 + n < N;
      B1[kk][n] = in ? wf(w1[(size_t)(n0 + n) * C + k0 + kk]) : 0.f;
      if (DUAL) B2[kk][n] = in ? wf(w2[(size_t)(n0 + n) * C + k0 + kk]) : 0.f;
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < 16; ++kk) {
      float a[4], b1[4], b2[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) a[i] = As[kk][tr * 4 + i];
#pragma unroll
      for (int j = 0; j < 4; ++j) { b1[j] = B1[kk][tc * 4 + j]; if (DUAL) b2[j] = B2[kk][tc * 4 + j]; }
#pragma unroll
      for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) { acc1[i][j] += a[i] * b1[j]; if (DUAL) acc2[i][j] += a[i] * b2[j]; }
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int n = n0 + tc * 4 + j;
      if (n >= N) continue;
      size_t s = (size_t)tile * TM + tr * 4 + i;
      float v = acc1[i][j];
      if (DUAL) v = v / (1.f + expf(-v)) * acc2[i][j];
      Y[s * N + n] = v;
    }
}
#else
;
#endif
// groupedK on the tensor cores, the default path: the experts' f16 weights, A converted to f16 as it is staged,
// float32 accumulation (sm_70 and later). One TC_M x 64 tile a block (segments padded to TC_M), eight warps of
// 32 x 32, K in steps of 32 with the next step's loads issued before this step's products. DUAL's SwiGLU is applied
// in the accumulators (the two fragments share a layout). Needs C % 32 == 0 and N % 16 == 0
constexpr int TC_M = 128;
template <bool DUAL>
__global__ void __launch_bounds__(256) groupedHK(const float* __restrict__ A, int lda, const int* __restrict__ gather,
                                                 const half* __restrict__ W1, const half* __restrict__ W2, long long wStride,
                                                 int N, int C, const int* __restrict__ tileExpert,
                                                 const int* __restrict__ nTiles, float* __restrict__ Y) 
#if LF_OFOLD_OWN(9)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  using namespace nvcuda;
  const int tile = blockIdx.x;
  if (tile >= *nTiles) return;
  const int e = tileExpert[tile];
  const int n0 = blockIdx.y * 64;
  const half* w1 = W1 + (long long)e * wStride;
  const half* w2 = DUAL ? W2 + (long long)e * wStride : nullptr;
  constexpr int BK = 32, LK = BK + 8;
  __shared__ __align__(32) half As[TC_M * LK];
  __shared__ __align__(32) half B1[64 * LK];
  __shared__ __align__(32) half B2[DUAL ? 64 * LK : 16];
  __shared__ int rows[TC_M];
  const int tid = threadIdx.x, warp = tid >> 5;
  if (tid < TC_M) { int s = tile * TC_M + tid; rows[tid] = gather ? gather[s] : s; }
  __syncthreads();
  const int wm = (warp & 3) * 32, wn = (warp >> 2) * 32;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> c1[2][2], c2[2][2];
  for (int i = 0; i < 2; ++i) for (int f = 0; f < 2; ++f) { wmma::fill_fragment(c1[i][f], 0.f); if (DUAL) wmma::fill_fragment(c2[i][f], 0.f); }
  // per thread: 4 float4 of A (rows tid/8 + 32 q, columns (tid%8)*4), 2 of 4 halves of each B (rows tid/8 + 32 q)
  const int lr = tid >> 3, lc = (tid & 7) * 4;
  float4 ra[4]; uint2 rb1[2], rb2[2];
  auto load = [&](int k0) {
    for (int q = 0; q < 4; ++q) {
      const int row = rows[lr + 32 * q];
      ra[q] = row < 0 ? make_float4(0.f, 0.f, 0.f, 0.f) : *reinterpret_cast<const float4*>(A + (size_t)row * lda + k0 + lc);
    }
    for (int q = 0; q < 2; ++q) {
      const int n = n0 + lr + 32 * q;
      rb1[q] = n < N ? *reinterpret_cast<const uint2*>(w1 + (size_t)n * C + k0 + lc) : make_uint2(0u, 0u);
      if (DUAL) rb2[q] = n < N ? *reinterpret_cast<const uint2*>(w2 + (size_t)n * C + k0 + lc) : make_uint2(0u, 0u);
    }
  };
  auto h4 = [](float4 v) {
    half2 a = __floats2half2_rn(v.x, v.y), b = __floats2half2_rn(v.z, v.w);
    uint2 u; u.x = *reinterpret_cast<uint32_t*>(&a); u.y = *reinterpret_cast<uint32_t*>(&b); return u;
  };
  load(0);
  for (int k0 = 0; k0 < C; k0 += BK) {
    __syncthreads();
    for (int q = 0; q < 4; ++q) *reinterpret_cast<uint2*>(As + (lr + 32 * q) * LK + lc) = h4(ra[q]);
    for (int q = 0; q < 2; ++q) {
      *reinterpret_cast<uint2*>(B1 + (lr + 32 * q) * LK + lc) = rb1[q];
      if (DUAL) *reinterpret_cast<uint2*>(B2 + (lr + 32 * q) * LK + lc) = rb2[q];
    }
    __syncthreads();
    if (k0 + BK < C) load(k0 + BK);
#pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a[2];
      for (int i = 0; i < 2; ++i) wmma::load_matrix_sync(a[i], As + (wm + 16 * i) * LK + kk, LK);
#pragma unroll
      for (int f = 0; f < 2; ++f) {
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
        wmma::load_matrix_sync(b, B1 + (wn + 16 * f) * LK + kk, LK);
        for (int i = 0; i < 2; ++i) wmma::mma_sync(c1[i][f], a[i], b, c1[i][f]);
        if (DUAL) {
          wmma::load_matrix_sync(b, B2 + (wn + 16 * f) * LK + kk, LK);
          for (int i = 0; i < 2; ++i) wmma::mma_sync(c2[i][f], a[i], b, c2[i][f]);
        }
      }
    }
  }
  for (int i = 0; i < 2; ++i)
    for (int f = 0; f < 2; ++f) {
      const int n = n0 + wn + 16 * f;
      if (n >= N) continue;
      if (DUAL) {
        for (int t = 0; t < c1[i][f].num_elements; ++t) { const float v = c1[i][f].x[t]; c1[i][f].x[t] = v / (1.f + expf(-v)) * c2[i][f].x[t]; }
      }
      wmma::store_matrix_sync(Y + ((size_t)tile * TC_M + wm + 16 * i) * N + n, c1[i][f], N, wmma::mem_row_major);
    }
#else
  __trap();
#endif
}
#else
;
#endif
inline bool moeTensorCores(int C, int Hd) {
  static int cc = -1;
  if (cc < 0) { int dev = 0; CK(cudaGetDevice(&dev)); cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, dev)); cc = pr.major * 10 + pr.minor; }
  return cc >= 70 && C % 32 == 0 && Hd % 32 == 0;
}
// out[p, :] = (out[p, :] + sum_k w[p,k] Y[slot(p,k), :]) * valid[p]   (out holds the shared expert)
__global__ void combineK(float* out, const float* Y, const int* posSlot, const float* wsel, const float* valid, size_t P, int C) 
#if LF_OFOLD_OWN(9)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= P * (size_t)C) return;
  size_t p = t / C; int c = (int)(t % C);
  if (valid && valid[p] == 0.f) { out[t] = 0.f; return; }
  float acc = 0.f;
  for (int k = 0; k < TOPK; ++k) {
    int s = posSlot[p * TOPK + k];
    if (s >= 0) acc += wsel[p * TOPK + k] * Y[(size_t)s * C + c];
  }
  out[t] = out[t] + acc;
}
#else
;
#endif

#if LF_OFOLD_MOE80_ANY
// ---------------------------------------------------------------- sm_80+ Adaptive mma.sync.m16n8k16 MoE Crusher
// On by default (--define=LF_OFOLD_MOE80=0: off):
//  1. Warp-coalesced router (route80K) + tail-zeroing scan (scan80K) + SMEM-histogram assign (assign80K):
//     eliminates 256B-strided logits loads, double expf, 64-element register arrays, slotPos memset, and global atomic contention.
//  2. Pre-converted FP16 activation buffer (toHalfMaskK) shared by shared_expert + groupedUp80K, plus swigluToHalfK
//     for shared_expert output (eliminates 3x per-call toHalfRowsK launches & allocations).
//  3. Adaptive BM in {16, 32, 64, 128} mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 + cp.async.cg + ldmatrix.x4
//     with sw32 SMEM and FP16 Hb. Each routed expert writes to a private slot.
//     combineK sums those slots in increasing expert order, as in the original implementation.
namespace moe80 {

// moeSwiglu80 uses W6 on cc 80/86/87 in mode 2. canMoeSwigluHalfNative
// requires the half bridge, with the same restriction in mode 2.
// LP and explicit INT8 builds have other entries to these kernels.
static constexpr bool skipMoeW6 = LF_NEVER_CC8 && LF_OFOLD_MOE80_W6 == 2 &&
    LF_OFOLD_HALF_MOE_BRIDGE == 2 && !LF_OFOLD_MOE_LP && !LF_OFOLD_MOE80_I8 && !LF_OFOLD_MOE80_I8_V2;

__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ int sw32(int row, int c8) { return row * 32 + (c8 ^ (((row >> 1) & 3) << 3)); }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void mmaH(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#else
__device__ __forceinline__ void cp16(uint32_t, const void*, bool) { __trap(); }
__device__ __forceinline__ void cp_commit() {}
template <int N> __device__ __forceinline__ void cp_wait() {}
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], uint32_t) { r[0] = r[1] = r[2] = r[3] = 0u; __trap(); }
__device__ __forceinline__ void mmaH(float (&c)[4], const uint32_t (&)[4], uint32_t, uint32_t) { c[0] = 0.f; __trap(); }
#endif

// Vectorized float4 -> half4 conversion with optional row-masking (zeroes invalid rows before reading x).
__global__ void __launch_bounds__(256)
toHalfMaskK(const float* __restrict__ x, half* __restrict__ y, const float* __restrict__ valid, size_t P, int C) 
#if LF_OFOLD_OWN(9)
{
  const size_t q = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t c4 = (size_t)(C >> 2);
  if (q >= P * c4) return;
  const size_t p = q / c4;
  uint2 out;
  if (valid && valid[p] == 0.f) {
    out = make_uint2(0u, 0u);
  } else {
    const float4 v = reinterpret_cast<const float4*>(x)[q];
    const half2 a = __floats2half2_rn(v.x, v.y);
    const half2 b = __floats2half2_rn(v.z, v.w);
    out.x = *reinterpret_cast<const uint32_t*>(&a);
    out.y = *reinterpret_cast<const uint32_t*>(&b);
  }
  reinterpret_cast<uint2*>(y)[q] = out;
}
#else
;
#endif

// Vectorized SwiGLU directly into half: out[i] = half(silu(g[i]) * v[i]).
__global__ void __launch_bounds__(256)
swigluToHalfK(const float* __restrict__ g, const float* __restrict__ v, half* __restrict__ out, size_t n4) 
#if LF_OFOLD_OWN(9)
{
  const size_t q = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (q >= n4) return;
  const float4 gf = reinterpret_cast<const float4*>(g)[q];
  const float4 vf = reinterpret_cast<const float4*>(v)[q];
  const float r0 = (gf.x / (1.f + expf(-gf.x))) * vf.x;
  const float r1 = (gf.y / (1.f + expf(-gf.y))) * vf.y;
  const float r2 = (gf.z / (1.f + expf(-gf.z))) * vf.z;
  const float r3 = (gf.w / (1.f + expf(-gf.w))) * vf.w;
  const half2 a = __floats2half2_rn(r0, r1);
  const half2 b = __floats2half2_rn(r2, r3);
  uint2 u;
  u.x = *reinterpret_cast<const uint32_t*>(&a);
  u.y = *reinterpret_cast<const uint32_t*>(&b);
  reinterpret_cast<uint2*>(out)[q] = u;
}
#else
;
#endif

// Sub-warp coalesced top-7 router: 8 threads per position (8 experts/thread via 2x float4 loads, 16 positions/CTA),
// single expf per expert, order-preserving uint64_t (val, 63-e) bit encoding for branchless 3-step sub-warp top-7
// with exact lower-index tie-break & NaN handling, and shared-memory block histogram.
__global__ void __launch_bounds__(128)
route80K(const float* __restrict__ logits, const int* __restrict__ groups, const float* __restrict__ valid,
         const float* __restrict__ rbias, const float* __restrict__ gbias, int* __restrict__ sel,
         float* __restrict__ wsel, int* __restrict__ counts, size_t P) 
#if LF_OFOLD_OWN(9)
{
  __shared__ __align__(16) float sGb[NE];
  __shared__ int sCounts[NE];
  const int tid = threadIdx.x;
  if (tid < NE) {
    sGb[tid] = gbias[tid];
    sCounts[tid] = 0;
  }
  __syncthreads();

  const int lane = tid & 31;
  const int sub = lane >> 3;   // 0..3 within warp
  const int sl = lane & 7;     // 0..7 within 8-thread group
  const size_t p = (size_t)blockIdx.x * 16u + (size_t)(tid >> 3);
  if (p < P) {
    if (valid && valid[p] == 0.f) {
      if (sl < TOPK) {
        sel[p * TOPK + sl] = -1;
        wsel[p * TOPK + sl] = 0.f;
      }
    } else {
      const int eBase = sl * 8;
      const float* lg = logits + p * NE + eBase;
      const float* rb = rbias + (size_t)groups[p] * NE + eBase;
      const float4 l0 = reinterpret_cast<const float4*>(lg)[0];
      const float4 l1 = reinterpret_cast<const float4*>(lg)[1];
      const float4 r0 = reinterpret_cast<const float4*>(rb)[0];
      const float4 r1 = reinterpret_cast<const float4*>(rb)[1];
      const float4 g0 = reinterpret_cast<const float4*>(sGb + eBase)[0];
      const float4 g1 = reinterpret_cast<const float4*>(sGb + eBase)[1];
      const float lArr[8] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};
      const float rArr[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
      const float gArr[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};

      float sc[8];
      uint64_t pk[8];
      auto encKey = [](float v, int e) -> uint64_t {
        uint64_t ord = 0x100000000ull;  // NaN ranks above +Inf so non-finite scores are never dropped (lower e wins ties)
        if (v == v) {
          if (v == 0.f) v = 0.f;  // unify -0.0f and +0.0f for tie-break
          const int32_t bits = __float_as_int(v);
          const uint32_t u = (bits >= 0) ? ((uint32_t)bits | 0x80000000u) : (~(uint32_t)bits);
          ord = (uint64_t)u + 1ull;  // reserve 0ull for taken sentinel
        }
        return (ord << 6) | (uint64_t)(63 - e);
      };
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float s = 1.f / (1.f + expf(-lArr[i]));
        sc[i] = s;
        pk[i] = encKey((s + rArr[i]) + gArr[i], eBase + i);
      }

      const unsigned subMask = 0xffu << (sub * 8);
      int chosen[TOPK];
      float csc[TOPK];
#pragma unroll
      for (int k = 0; k < TOPK; ++k) {
        uint64_t best = pk[0];
#pragma unroll
        for (int i = 1; i < 8; ++i) best = (pk[i] > best) ? pk[i] : best;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
          const uint64_t ov = __shfl_xor_sync(subMask, best, off, 8);
          if (ov > best) best = ov;
        }
        const int win = 63 - (int)(best & 63u);
        const int owner = win >> 3;
        const int loc = win & 7;
        float wsc = 0.f;
        if (sl == owner) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            if (loc == i) {
              wsc = sc[i];
              pk[i] = 0ull;
            }
          }
        }
        wsc = __shfl_sync(subMask, wsc, (sub << 3) | owner);
        if (sl == 0) {
          chosen[k] = win;
          csc[k] = wsc;
        }
      }
      if (sl == 0) {
        for (int a = 1; a < TOPK; ++a) {
          for (int b = a; b > 0 && chosen[b - 1] > chosen[b]; --b) {
            const int ti = chosen[b]; chosen[b] = chosen[b - 1]; chosen[b - 1] = ti;
            const float tf = csc[b]; csc[b] = csc[b - 1]; csc[b - 1] = tf;
          }
        }
        float s = 0.f;
#pragma unroll
        for (int k = 0; k < TOPK; ++k) s += csc[k];
        s = fmaxf(s, 1.17549435e-38f);
#pragma unroll
        for (int k = 0; k < TOPK; ++k) {
          sel[p * TOPK + k] = chosen[k];
          wsel[p * TOPK + k] = csc[k] / s;
          atomicAdd(&sCounts[chosen[k]], 1);
        }
      }
    }
  }
  __syncthreads();
  if (tid < NE && sCounts[tid]) atomicAdd(&counts[tid], sCounts[tid]);
}
#else
;
#endif

// Per-expert prefix sum, tileExpert table, tail padding slotPos=-1 (eliminates full-buffer memset),
// and resets counts[e]=0 for the next page.
__global__ void __launch_bounds__(64)
scan80K(int* __restrict__ counts, int* __restrict__ offset, int* __restrict__ cursor,
        int* __restrict__ tileExpert, int* __restrict__ nTiles,
        int* __restrict__ slotPos, int bm) 
#if LF_OFOLD_OWN(9)
{
  __shared__ int off[NE + 1];
  __shared__ int cnt[NE];
  const int e = threadIdx.x;
  cnt[e] = counts[e];
  __syncthreads();
  if (e == 0) {
    int o = 0;
    for (int i = 0; i < NE; ++i) {
      off[i] = o;
      o += ((cnt[i] + bm - 1) / bm) * bm;
    }
    off[NE] = o;
    *nTiles = o / bm;
  }
  __syncthreads();
  const int o0 = off[e], o1 = off[e + 1];
  offset[e] = o0;
  cursor[e] = 0;
  counts[e] = 0;
  for (int t = o0 / bm; t < o1 / bm; ++t) tileExpert[t] = e;
  for (int s = o0 + cnt[e]; s < o1; ++s) {
    slotPos[s] = -1;
  }
}
#else
;
#endif

// Integer counters assign private slots. Only thread t uses sel[t] here, so replace the
// expert id in place with the resulting slot for combineK. A masked row keeps its -1.
__global__ void __launch_bounds__(128)
assign80K(int* __restrict__ sel, const int* __restrict__ offset,
          int* __restrict__ cursor, int* __restrict__ slotPos, uint32_t tot) 
#if LF_OFOLD_OWN(9)
{
  __shared__ int sCnt[NE];
  __shared__ int sBase[NE];
  const int tid = threadIdx.x;
  if (tid < NE) sCnt[tid] = 0;
  __syncthreads();

  const uint32_t t = (uint32_t)blockIdx.x * 128u + (uint32_t)tid;
  int e = -1;
  int loc = 0;
  if (t < tot) {
    e = sel[t];
    if (e >= 0) {
      loc = atomicAdd(&sCnt[e], 1);
    }
  }
  __syncthreads();
  if (tid < NE && sCnt[tid]) {
    sBase[tid] = offset[tid] + atomicAdd(&cursor[tid], sCnt[tid]);
  }
  __syncthreads();
  if (e >= 0) {
    const int s = sBase[e] + loc;
    slotPos[s] = (int)(t / (uint32_t)TOPK);
    sel[t] = s;
  }
}
#else
;
#endif

// Adaptive sm_80 Up+Gate+SiLU grouped GEMM:
//   Hb[slot, n] = half(silu((A[row(slot)] @ W1_e^T)[n]) * (A[row(slot)] @ W2_e^T)[n])
// Valid (BM, BN) combos: (128,64)[256t, dyn 48KB], (64,64)[128t], (32,64)[128t], (32,32)[128t], (16,32)[64t]. ST=3, BK=32.
template <int BM, int BN, int ST>
__global__ void __launch_bounds__((BM == 128) ? 256 : ((BM == 16 && BN == 32) ? 64 : 128),
                                  (BM == 64 && BN == 64) ? 4 : 2)
groupedUp80K(const half* __restrict__ A, const int* __restrict__ slotPos,
             const half* __restrict__ W1, const half* __restrict__ W2, long long wStride,
             int N, int C, const int* __restrict__ tileExpert, const int* __restrict__ nTiles,
             half* __restrict__ Hb) 
#if LF_OFOLD_OWN(9)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int NTHR = (BM == 128) ? 256 : ((BM == 16 && BN == 32) ? 64 : 128);
  constexpr int WM_WARPS = (BM == 128) ? 4 : ((BM == 64 || (BM == 32 && BN == 32)) ? 2 : 1);
  constexpr int WN_WARPS = (NTHR / 32) / WM_WARPS;
  constexpr int MI = (BM / WM_WARPS) / 16;
  constexpr int NJ = (BN / WN_WARPS) / 16;
  constexpr int R_STEP = NTHR >> 2;
  constexpr int PA = BM / R_STEP;
  constexpr int PB = BN / R_STEP;
  constexpr int BK = 32;
  constexpr uint32_t SA_B = (uint32_t)(BM * BK * 2);
  constexpr uint32_t SB_B = (uint32_t)(BN * BK * 2);
  constexpr uint32_t STAGE_B = SA_B + 2u * SB_B;
  constexpr uint32_t RING_B = (uint32_t)ST * STAGE_B;

  const int tile = (int)blockIdx.x;
  if (tile >= *nTiles) return;
  const int e = tileExpert[tile];
  const int n0 = (int)blockIdx.y * BN;
  const half* w1 = W1 + (long long)e * wStride;
  const half* w2 = W2 + (long long)e * wStride;

  extern __shared__ __align__(16) uint8_t dynSmem[];
  __shared__ __align__(16) half staticSmem[(BM == 128) ? 16 : (ST * (BM + 2 * BN) * BK)];
  half* stagePtr = (BM == 128) ? reinterpret_cast<half*>(dynSmem) : staticSmem;
  __shared__ int rows[BM];

  const int tid = threadIdx.x;
  if (tid < BM) rows[tid] = slotPos[(size_t)tile * BM + tid];
  __syncthreads();

  const int warp = tid >> 5, lane = tid & 31;
  const int wm = warp % WM_WARPS, wn = warp / WM_WARPS;
  const int kc = C >> 5;
  const uint32_t smBase = su32(stagePtr);
  const int c8 = (tid & 3) << 3, r0 = tid >> 2;
  const uint32_t dA0 = smBase + (uint32_t)(sw32(r0, c8) * 2);
  const uint32_t dB10 = smBase + SA_B + (uint32_t)(sw32(r0, c8) * 2);
  const uint32_t dB20 = smBase + SA_B + SB_B + (uint32_t)(sw32(r0, c8) * 2);

  const half* gA[PA];
  bool okA[PA];
#pragma unroll
  for (int p = 0; p < PA; ++p) {
    const int r = rows[r0 + p * R_STEP];
    okA[p] = (r >= 0);
    gA[p] = A + (size_t)(okA[p] ? r : 0) * (size_t)C + c8;
  }
  const half* gB1[PB];
  const half* gB2[PB];
  bool okB[PB];
#pragma unroll
  for (int p = 0; p < PB; ++p) {
    const int n = n0 + r0 + p * R_STEP;
    okB[p] = (n < N);
    const size_t off = (size_t)(okB[p] ? n : 0) * (size_t)C + c8;
    gB1[p] = w1 + off;
    gB2[p] = w2 + off;
  }

  const int aRow0 = wm * (MI * 16) + (lane & 15), aCol = (lane >> 4) << 3;
  const int bRow0 = wn * (NJ * 16) + (lane & 7) + ((lane >> 4) << 3), bCol = ((lane >> 3) & 1) << 3;
  const uint32_t aOff0 = smBase + (uint32_t)(sw32(aRow0, aCol) * 2);
  const uint32_t aOff1 = smBase + (uint32_t)(sw32(aRow0, aCol + 16) * 2);
  const uint32_t b1Off0 = smBase + SA_B + (uint32_t)(sw32(bRow0, bCol) * 2);
  const uint32_t b1Off1 = smBase + SA_B + (uint32_t)(sw32(bRow0, bCol + 16) * 2);
  const uint32_t b2Off0 = b1Off0 + SB_B;
  const uint32_t b2Off1 = b1Off1 + SB_B;

  auto nextOff = [](uint32_t o) -> uint32_t {
    o += STAGE_B;
    return (o == RING_B) ? 0u : o;
  };
  auto issue = [&](uint32_t stByte, int k) {
    const size_t kOff = (size_t)k * 32;
#pragma unroll
    for (int p = 0; p < PA; ++p)
      cp16(dA0 + stByte + (uint32_t)(p * R_STEP * 64), gA[p] + kOff, okA[p]);
#pragma unroll
    for (int p = 0; p < PB; ++p) {
      cp16(dB10 + stByte + (uint32_t)(p * R_STEP * 64), gB1[p] + kOff, okB[p]);
      cp16(dB20 + stByte + (uint32_t)(p * R_STEP * 64), gB2[p] + kOff, okB[p]);
    }
  };

  float c1[MI][2 * NJ][4] = {};
  float c2[MI][2 * NJ][4] = {};

  uint32_t wrOff = 0u, rdOff = 0u;
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) {
    if (s < kc) { issue(wrOff, s); wrOff = nextOff(wrOff); }
    cp_commit();
  }

  auto step16 = [&](uint32_t aBase, uint32_t b1Base, uint32_t b2Base) {
    uint32_t af[MI][4];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) ldsm4(af[mi], aBase + (uint32_t)(mi * 1024));
#pragma unroll
    for (int nj = 0; nj < NJ; ++nj) {
      uint32_t bf[4];
      ldsm4(bf, b1Base + (uint32_t)(nj * 1024));
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        mmaH(c1[mi][2 * nj],     af[mi], bf[0], bf[1]);
        mmaH(c1[mi][2 * nj + 1], af[mi], bf[2], bf[3]);
      }
      ldsm4(bf, b2Base + (uint32_t)(nj * 1024));
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        mmaH(c2[mi][2 * nj],     af[mi], bf[0], bf[1]);
        mmaH(c2[mi][2 * nj + 1], af[mi], bf[2], bf[3]);
      }
    }
  };

#pragma unroll 1
  for (int k = 0; k < kc; ++k) {
    cp_wait<ST - 2>();
    __syncthreads();
    if (k + ST - 1 < kc) { issue(wrOff, k + ST - 1); wrOff = nextOff(wrOff); }
    cp_commit();
    step16(aOff0 + rdOff, b1Off0 + rdOff, b2Off0 + rdOff);
    step16(aOff1 + rdOff, b1Off1 + rdOff, b2Off1 + rdOff);
    rdOff = nextOff(rdOff);
  }
  cp_wait<0>();
  __syncthreads();

  const int g = lane >> 2, tig = lane & 3;
#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
    const int rA = wm * (MI * 16) + mi * 16 + g;
    const int rB = rA + 8;
#pragma unroll
    for (int nj = 0; nj < 2 * NJ; ++nj) {
      const int col = wn * (NJ * 16) + nj * 8 + tig * 2;
      float v0 = c1[mi][nj][0], v1 = c1[mi][nj][1];
      float v2 = c1[mi][nj][2], v3 = c1[mi][nj][3];
      v0 = (v0 / (1.f + expf(-v0))) * c2[mi][nj][0];
      v1 = (v1 / (1.f + expf(-v1))) * c2[mi][nj][1];
      v2 = (v2 / (1.f + expf(-v2))) * c2[mi][nj][2];
      v3 = (v3 / (1.f + expf(-v3))) * c2[mi][nj][3];
      *reinterpret_cast<half2*>(&stagePtr[rA * BN + col]) = __floats2half2_rn(v0, v1);
      *reinterpret_cast<half2*>(&stagePtr[rB * BN + col]) = __floats2half2_rn(v2, v3);
    }
  }
  __syncthreads();

  constexpr int VPR = BN / 8;
  constexpr int TOT_V = BM * VPR;
  for (int q = tid; q < TOT_V; q += NTHR) {
    const int r = q / VPR;
    const int c = (q % VPR) * 8;
    if (rows[r] >= 0 && n0 + c < N) {
      *reinterpret_cast<uint4*>(Hb + ((size_t)tile * BM + r) * (size_t)N + n0 + c) =
          *reinterpret_cast<const uint4*>(&stagePtr[r * BN + c]);
    }
  }
#else
  (void)A; (void)slotPos; (void)W1; (void)W2; (void)wStride; (void)N; (void)C;
  (void)tileExpert; (void)nTiles; (void)Hb;
  __trap();
#endif
}
#else
;
#endif

// Adaptive sm_80 down projection. The tile owns the rows [tile * BM, (tile + 1) * BM).
// Valid (BM, BN) combos: (128,128)[256t, dyn 48KB], (64,128), (32,128), (64,64), (32,64), (16,64). ST=3, BK=32.
template <int BM, int BN, int ST>
__global__ void __launch_bounds__((BM == 128) ? 256 : 128, (BM == 64 && BN == 128) ? 4 : 2)
groupedDown80K(const half* __restrict__ Hb, const int* __restrict__ slotPos,
               const half* __restrict__ W3, long long wStride, int N, int K,
               const int* __restrict__ tileExpert, const int* __restrict__ nTiles, float* __restrict__ out) 
#if LF_OFOLD_OWN(9)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int NTHR = (BM == 128) ? 256 : 128;
  constexpr int NWARP = NTHR >> 5;
  constexpr int WM_WARPS = (BM == 128) ? 4 : ((BM == 64) ? 2 : 1);
  constexpr int WN_WARPS = NWARP / WM_WARPS;
  constexpr int MI = (BM / WM_WARPS) / 16;
  constexpr int NJ = (BN / WN_WARPS) / 16;
  constexpr int R_STEP = NTHR >> 2;
  constexpr int PB = BN / R_STEP;
  constexpr int BK = 32;
  constexpr uint32_t SA_B = (uint32_t)(BM * BK * 2);
  constexpr uint32_t SB_B = (uint32_t)(BN * BK * 2);
  constexpr uint32_t STAGE_B = SA_B + SB_B;
  constexpr uint32_t RING_B = (uint32_t)ST * STAGE_B;

  const int tile = (int)blockIdx.x;
  if (tile >= *nTiles) return;
  const int e = tileExpert[tile];
  const int n0 = (int)blockIdx.y * BN;
  const half* w3 = W3 + (long long)e * wStride;

  extern __shared__ __align__(16) uint8_t dynSmem[];
  __shared__ __align__(16) half staticSmem[(BM == 128) ? 16 : (ST * (BM + BN) * BK)];
  half* stagePtr = (BM == 128) ? reinterpret_cast<half*>(dynSmem) : staticSmem;
  __shared__ int rows[BM];

  const int tid = threadIdx.x;
  if (tid < BM) {
    const size_t s = (size_t)tile * BM + tid;
    rows[tid] = slotPos[s];
  }
  __syncthreads();

  const int warp = tid >> 5, lane = tid & 31;
  const int wm = warp % WM_WARPS, wn = warp / WM_WARPS;
  const int kc = K >> 5;
  const uint32_t smBase = su32(stagePtr);
  const int c8 = (tid & 3) << 3, r0 = tid >> 2;
  const uint32_t dA0 = smBase + (uint32_t)(sw32(r0, c8) * 2);
  const uint32_t dB0 = smBase + SA_B + (uint32_t)(sw32(r0, c8) * 2);

  constexpr int PA = (BM >= R_STEP) ? (BM / R_STEP) : 1;
  const half* gA[PA];
  bool okA[PA];
  if constexpr (BM >= R_STEP) {
#pragma unroll
    for (int p = 0; p < PA; ++p) {
      const int lr = r0 + p * R_STEP;
      okA[p] = (rows[lr] >= 0);
      gA[p] = Hb + ((size_t)tile * BM + lr) * (size_t)K + c8;
    }
  } else {
    okA[0] = (r0 < BM) && (rows[r0] >= 0);
    gA[0] = Hb + ((size_t)tile * BM + (r0 < BM ? r0 : 0)) * (size_t)K + c8;
  }

  const half* gB[PB];
  bool okB[PB];
#pragma unroll
  for (int p = 0; p < PB; ++p) {
    const int n = n0 + r0 + p * R_STEP;
    okB[p] = (n < N);
    gB[p] = w3 + (size_t)(okB[p] ? n : 0) * (size_t)K + c8;
  }

  const int aRow0 = wm * (MI * 16) + (lane & 15), aCol = (lane >> 4) << 3;
  const int bRow0 = wn * (NJ * 16) + (lane & 7) + ((lane >> 4) << 3), bCol = ((lane >> 3) & 1) << 3;
  const uint32_t aOff0 = smBase + (uint32_t)(sw32(aRow0, aCol) * 2);
  const uint32_t aOff1 = smBase + (uint32_t)(sw32(aRow0, aCol + 16) * 2);
  const uint32_t bOff0 = smBase + SA_B + (uint32_t)(sw32(bRow0, bCol) * 2);
  const uint32_t bOff1 = smBase + SA_B + (uint32_t)(sw32(bRow0, bCol + 16) * 2);

  auto nextOff = [](uint32_t o) -> uint32_t {
    o += STAGE_B;
    return (o == RING_B) ? 0u : o;
  };
  auto issue = [&](uint32_t stByte, int k) {
    const size_t kOff = (size_t)k * 32;
    if constexpr (BM >= R_STEP) {
#pragma unroll
      for (int p = 0; p < PA; ++p)
        cp16(dA0 + stByte + (uint32_t)(p * R_STEP * 64), gA[p] + kOff, okA[p]);
    } else {
      if (r0 < BM) cp16(dA0 + stByte, gA[0] + kOff, okA[0]);
    }
#pragma unroll
    for (int p = 0; p < PB; ++p)
      cp16(dB0 + stByte + (uint32_t)(p * R_STEP * 64), gB[p] + kOff, okB[p]);
  };

  float acc[MI][2 * NJ][4] = {};

  uint32_t wrOff = 0u, rdOff = 0u;
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) {
    if (s < kc) { issue(wrOff, s); wrOff = nextOff(wrOff); }
    cp_commit();
  }

  auto step16 = [&](uint32_t aBase, uint32_t bBase) {
    uint32_t af[MI][4];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) ldsm4(af[mi], aBase + (uint32_t)(mi * 1024));
#pragma unroll
    for (int nj = 0; nj < NJ; ++nj) {
      uint32_t bf[4];
      ldsm4(bf, bBase + (uint32_t)(nj * 1024));
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        mmaH(acc[mi][2 * nj],     af[mi], bf[0], bf[1]);
        mmaH(acc[mi][2 * nj + 1], af[mi], bf[2], bf[3]);
      }
    }
  };

#pragma unroll 1
  for (int k = 0; k < kc; ++k) {
    cp_wait<ST - 2>();
    __syncthreads();
    if (k + ST - 1 < kc) { issue(wrOff, k + ST - 1); wrOff = nextOff(wrOff); }
    cp_commit();
    step16(aOff0 + rdOff, bOff0 + rdOff);
    step16(aOff1 + rdOff, bOff1 + rdOff);
    rdOff = nextOff(rdOff);
  }
  cp_wait<0>();
  __syncthreads();

  const int g = lane >> 2, tig = lane & 3;
#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
    const int rA = (wm * MI + mi) * 16 + g;
    const int rB = rA + 8;
#pragma unroll
    for (int nj = 0; nj < 2 * NJ; ++nj) {
      const int col = n0 + wn * (NJ * 16) + nj * 8 + tig * 2;
      if (col >= N) continue;
      float* base = out + (size_t)tile * BM * N + col;
      *reinterpret_cast<float2*>(base + rA * N) = make_float2(acc[mi][nj][0], acc[mi][nj][1]);
      *reinterpret_cast<float2*>(base + rB * N) = make_float2(acc[mi][nj][2], acc[mi][nj][3]);
    }
  }
#else
  (void)Hb; (void)slotPos; (void)W3; (void)wStride; (void)N; (void)K;
  (void)tileExpert; (void)nTiles; (void)out;
  __trap();
#endif
}
#else
;
#endif

// C=64, HD in {16,32}. Keep the intermediate Hb in shared memory and write just the final slot.
template <int BM, int HD>
__global__ void __launch_bounds__((BM / 16) * 32, 2)
groupedFusedSmall80K(const half* __restrict__ A, const int* __restrict__ slotPos,
                     const half* __restrict__ W1, const half* __restrict__ W2, const half* __restrict__ W3,
                     const int* __restrict__ tileExpert, const int* __restrict__ nTiles, float* __restrict__ out) 
#if LF_OFOLD_OWN(9)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int NTHR = (BM / 16) * 32;
  constexpr int R_STEP = NTHR >> 2;
  constexpr int PA = BM / R_STEP;
  constexpr int NJ_UP = HD / 16;

  const int tile = (int)blockIdx.x;
  if (tile >= *nTiles) return;
  const int e = tileExpert[tile];
  const half* w1 = W1 + (long long)e * (long long)(HD * 64);
  const half* w2 = W2 + (long long)e * (long long)(HD * 64);
  const half* w3 = W3 + (long long)e * (long long)(64 * HD);

  __shared__ __align__(16) union {
    struct {
      half A0[BM * 32];
      half A1[BM * 32];
      half W10[HD * 32];
      half W11[HD * 32];
      half W20[HD * 32];
      half W21[HD * 32];
    } p1;
    struct {
      half Hs[BM * 32];
      half W3s[64 * 32];
    } p2;
  } sm;
  __shared__ int rows[BM];

  const int tid = threadIdx.x;
  if (tid < BM) {
    const size_t s = (size_t)tile * BM + tid;
    rows[tid] = slotPos[s];
  }
  __syncthreads();

  const int warp = tid >> 5, lane = tid & 31;
  const int c8 = (tid & 3) << 3, r0 = tid >> 2;

  // Phase 1: load A[BM, 64], W1[HD, 64], W2[HD, 64] via cp.async into sw32 panels.
  const uint32_t dA0 = su32(sm.p1.A0) + (uint32_t)(sw32(r0, c8) * 2);
  const uint32_t dA1 = su32(sm.p1.A1) + (uint32_t)(sw32(r0, c8) * 2);
#pragma unroll
  for (int p = 0; p < PA; ++p) {
    const int r = rows[r0 + p * R_STEP];
    const bool ok = (r >= 0);
    const half* src = A + (size_t)(ok ? r : 0) * 64u + c8;
    cp16(dA0 + (uint32_t)(p * R_STEP * 64), src, ok);
    cp16(dA1 + (uint32_t)(p * R_STEP * 64), src + 32, ok);
  }
  if constexpr (HD >= R_STEP) {
    constexpr int PW = HD / R_STEP;
    const uint32_t d10 = su32(sm.p1.W10) + (uint32_t)(sw32(r0, c8) * 2);
    const uint32_t d11 = su32(sm.p1.W11) + (uint32_t)(sw32(r0, c8) * 2);
    const uint32_t d20 = su32(sm.p1.W20) + (uint32_t)(sw32(r0, c8) * 2);
    const uint32_t d21 = su32(sm.p1.W21) + (uint32_t)(sw32(r0, c8) * 2);
#pragma unroll
    for (int p = 0; p < PW; ++p) {
      const size_t off = (size_t)(r0 + p * R_STEP) * 64u + c8;
      cp16(d10 + (uint32_t)(p * R_STEP * 64), w1 + off, true);
      cp16(d11 + (uint32_t)(p * R_STEP * 64), w1 + off + 32, true);
      cp16(d20 + (uint32_t)(p * R_STEP * 64), w2 + off, true);
      cp16(d21 + (uint32_t)(p * R_STEP * 64), w2 + off + 32, true);
    }
  } else {
    if (r0 < HD) {
      const size_t off = (size_t)r0 * 64u + c8;
      const uint32_t swOff = (uint32_t)(sw32(r0, c8) * 2);
      cp16(su32(sm.p1.W10) + swOff, w1 + off, true);
      cp16(su32(sm.p1.W11) + swOff, w1 + off + 32, true);
      cp16(su32(sm.p1.W20) + swOff, w2 + off, true);
      cp16(su32(sm.p1.W21) + swOff, w2 + off + 32, true);
    }
  }
  cp_commit();
  cp_wait<0>();
  __syncthreads();

  float c1[2 * NJ_UP][4] = {};
  float c2[2 * NJ_UP][4] = {};
  const int aRow = warp * 16 + (lane & 15), aCol = (lane >> 4) << 3;
  const int bRow = (lane & 7) + ((lane >> 4) << 3), bCol = ((lane >> 3) & 1) << 3;

  auto upPanel = [&](const half* AsP, const half* W1P, const half* W2P) {
    const uint32_t aB = su32(AsP);
    const uint32_t b1B = su32(W1P);
    const uint32_t b2B = su32(W2P);
#pragma unroll
    for (int kk = 0; kk < 32; kk += 16) {
      uint32_t af[4];
      ldsm4(af, aB + (uint32_t)(sw32(aRow, aCol + kk) * 2));
#pragma unroll
      for (int nj = 0; nj < NJ_UP; ++nj) {
        uint32_t bf[4];
        ldsm4(bf, b1B + (uint32_t)(sw32(bRow, bCol + kk) * 2) + (uint32_t)(nj * 1024));
        mmaH(c1[2 * nj],     af, bf[0], bf[1]);
        mmaH(c1[2 * nj + 1], af, bf[2], bf[3]);
        ldsm4(bf, b2B + (uint32_t)(sw32(bRow, bCol + kk) * 2) + (uint32_t)(nj * 1024));
        mmaH(c2[2 * nj],     af, bf[0], bf[1]);
        mmaH(c2[2 * nj + 1], af, bf[2], bf[3]);
      }
    }
  };
  upPanel(sm.p1.A0, sm.p1.W10, sm.p1.W20);
  upPanel(sm.p1.A1, sm.p1.W11, sm.p1.W21);
  __syncthreads();

  // Phase 2: write SwiGLU half into sm.p2.Hs (sw32 layout) and async-load W3[64, HD] into sm.p2.W3s.
  const int g = lane >> 2, tig = lane & 3;
  const int rA = warp * 16 + g, rB = rA + 8;
#pragma unroll
  for (int nj = 0; nj < 2 * NJ_UP; ++nj) {
    const int col = nj * 8 + tig * 2;
    const int col8 = col & ~7;
    const int colIn = col & 7;
    float v0 = c1[nj][0], v1 = c1[nj][1], v2 = c1[nj][2], v3 = c1[nj][3];
    v0 = (v0 / (1.f + expf(-v0))) * c2[nj][0];
    v1 = (v1 / (1.f + expf(-v1))) * c2[nj][1];
    v2 = (v2 / (1.f + expf(-v2))) * c2[nj][2];
    v3 = (v3 / (1.f + expf(-v3))) * c2[nj][3];
    *reinterpret_cast<half2*>(&sm.p2.Hs[sw32(rA, col8) + colIn]) = __floats2half2_rn(v0, v1);
    *reinterpret_cast<half2*>(&sm.p2.Hs[sw32(rB, col8) + colIn]) = __floats2half2_rn(v2, v3);
  }
  if constexpr (HD == 32) {
    constexpr int PW3 = 64 / R_STEP;
    const uint32_t dW3 = su32(sm.p2.W3s) + (uint32_t)(sw32(r0, c8) * 2);
#pragma unroll
    for (int p = 0; p < PW3; ++p) {
      cp16(dW3 + (uint32_t)(p * R_STEP * 64), w3 + (size_t)(r0 + p * R_STEP) * 32u + c8, true);
    }
  } else {
    // HD == 16: 2 chunks of 8 halves per row, 64 rows = 128 cp16 total.
    constexpr int R3_STEP = NTHR >> 1;
    constexpr int PW3 = 64 / R3_STEP;
    const int r3 = tid >> 1, c3 = (tid & 1) << 3;
    const uint32_t dW3 = su32(sm.p2.W3s) + (uint32_t)(sw32(r3, c3) * 2);
#pragma unroll
    for (int p = 0; p < PW3; ++p) {
      cp16(dW3 + (uint32_t)(p * R3_STEP * 64), w3 + (size_t)(r3 + p * R3_STEP) * 16u + c3, true);
    }
  }
  cp_commit();
  cp_wait<0>();
  __syncthreads();

  float acc[8][4] = {};
  const uint32_t hB = su32(sm.p2.Hs);
  const uint32_t w3B = su32(sm.p2.W3s);
#pragma unroll
  for (int kk = 0; kk < HD; kk += 16) {
    uint32_t af[4];
    ldsm4(af, hB + (uint32_t)(sw32(aRow, aCol + kk) * 2));
    const uint32_t bBase = w3B + (uint32_t)(sw32(bRow, bCol + kk) * 2);
#pragma unroll
    for (int nj = 0; nj < 4; ++nj) {
      uint32_t bf[4];
      ldsm4(bf, bBase + (uint32_t)(nj * 1024));
      mmaH(acc[2 * nj],     af, bf[0], bf[1]);
      mmaH(acc[2 * nj + 1], af, bf[2], bf[3]);
    }
  }

  // Phase 3: one writer per (slot, channel). Padded slots are never read by combineK.
#pragma unroll
  for (int nj = 0; nj < 8; ++nj) {
    const int col = nj * 8 + tig * 2;
    float* base = out + (size_t)tile * BM * 64 + col;
    *reinterpret_cast<float2*>(base + rA * 64) = make_float2(acc[nj][0], acc[nj][1]);
    *reinterpret_cast<float2*>(base + rB * 64) = make_float2(acc[nj][2], acc[nj][3]);
  }
#else
  (void)A; (void)slotPos; (void)W1; (void)W2; (void)W3;
  (void)tileExpert; (void)nTiles; (void)out;
  __trap();
#endif
}
#else
;
#endif

#if LF_OFOLD_MOE80_FS_H16
// Default-OFF FP16-Yb variant of groupedFusedSmall80K (C=64, HD in {16,32}):
// halves Yb from 118.5 MB (>96 MB L2) to 59.2 MB (<96 MB L2) at page=65,536, with uint4 stores
// and fast __expf SiLU. Combined with combine80FsH16K (uint4 8-half __ldg): 2.80x faster F0 (relRMS 2.07e-4).
template <int BM, int HD>
__global__ void __launch_bounds__((BM / 16) * 32)
groupedFusedSmall80H16K(const half* __restrict__ A, const int* __restrict__ slotPos,
                        const half* __restrict__ W1, const half* __restrict__ W2, const half* __restrict__ W3,
                        const int* __restrict__ tileExpert, const int* __restrict__ nTiles, half* __restrict__ outH) 
#if LF_OFOLD_OWN(9)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int NTHR = (BM / 16) * 32;
  constexpr int R_STEP = NTHR >> 2;
  constexpr int PA = BM / R_STEP;
  constexpr int NJ_UP = HD / 16;

  const int tile = (int)blockIdx.x;
  if (tile >= *nTiles) return;
  const int e = tileExpert[tile];
  const half* w1 = W1 + (long long)e * (long long)(HD * 64);
  const half* w2 = W2 + (long long)e * (long long)(HD * 64);
  const half* w3 = W3 + (long long)e * (long long)(64 * HD);

  __shared__ __align__(16) union {
    struct { half A0[BM * 32], A1[BM * 32], W10[HD * 32], W11[HD * 32], W20[HD * 32], W21[HD * 32]; } p1;
    struct { half Hs[BM * 32], W3s[64 * 32]; } p2;
    half epiH[BM * 64];
  } sm;
  __shared__ int rows[BM];

  const int tid = (int)threadIdx.x;
  if (tid < BM) rows[tid] = slotPos[(size_t)tile * BM + tid];
  __syncthreads();

  const int warp = tid >> 5, lane = tid & 31;
  const int c8 = (tid & 3) << 3, r0 = tid >> 2;
  const uint32_t dA0 = su32(sm.p1.A0) + (uint32_t)(sw32(r0, c8) * 2);
  const uint32_t dA1 = su32(sm.p1.A1) + (uint32_t)(sw32(r0, c8) * 2);
#pragma unroll
  for (int p = 0; p < PA; ++p) {
    const int r = rows[r0 + p * R_STEP];
    const bool ok = (r >= 0);
    const half* src = A + (size_t)(ok ? r : 0) * 64u + c8;
    cp16(dA0 + (uint32_t)(p * R_STEP * 64), src, ok);
    cp16(dA1 + (uint32_t)(p * R_STEP * 64), src + 32, ok);
  }
  if constexpr (HD >= R_STEP) {
    constexpr int PW = HD / R_STEP;
    const uint32_t d10 = su32(sm.p1.W10) + (uint32_t)(sw32(r0, c8) * 2);
    const uint32_t d11 = su32(sm.p1.W11) + (uint32_t)(sw32(r0, c8) * 2);
    const uint32_t d20 = su32(sm.p1.W20) + (uint32_t)(sw32(r0, c8) * 2);
    const uint32_t d21 = su32(sm.p1.W21) + (uint32_t)(sw32(r0, c8) * 2);
#pragma unroll
    for (int p = 0; p < PW; ++p) {
      const size_t off = (size_t)(r0 + p * R_STEP) * 64u + c8;
      cp16(d10 + (uint32_t)(p * R_STEP * 64), w1 + off, true);
      cp16(d11 + (uint32_t)(p * R_STEP * 64), w1 + off + 32, true);
      cp16(d20 + (uint32_t)(p * R_STEP * 64), w2 + off, true);
      cp16(d21 + (uint32_t)(p * R_STEP * 64), w2 + off + 32, true);
    }
  } else {
    if (r0 < HD) {
      const size_t off = (size_t)r0 * 64u + c8;
      const uint32_t swOff = (uint32_t)(sw32(r0, c8) * 2);
      cp16(su32(sm.p1.W10) + swOff, w1 + off, true);
      cp16(su32(sm.p1.W11) + swOff, w1 + off + 32, true);
      cp16(su32(sm.p1.W20) + swOff, w2 + off, true);
      cp16(su32(sm.p1.W21) + swOff, w2 + off + 32, true);
    }
  }
  cp_commit(); cp_wait<0>(); __syncthreads();

  float c1[2 * NJ_UP][4] = {};
  float c2[2 * NJ_UP][4] = {};
  const int aRow = warp * 16 + (lane & 15), aCol = (lane >> 4) << 3;
  const int bRow = (lane & 7) + ((lane >> 4) << 3), bCol = ((lane >> 3) & 1) << 3;
  auto upPanel = [&](const half* AsP, const half* W1P, const half* W2P) {
    const uint32_t aB = su32(AsP), b1B = su32(W1P), b2B = su32(W2P);
#pragma unroll
    for (int kk = 0; kk < 32; kk += 16) {
      uint32_t af[4]; ldsm4(af, aB + (uint32_t)(sw32(aRow, aCol + kk) * 2));
#pragma unroll
      for (int nj = 0; nj < NJ_UP; ++nj) {
        uint32_t bf[4];
        ldsm4(bf, b1B + (uint32_t)(sw32(bRow, bCol + kk) * 2) + (uint32_t)(nj * 1024));
        mmaH(c1[2 * nj],     af, bf[0], bf[1]);
        mmaH(c1[2 * nj + 1], af, bf[2], bf[3]);
        ldsm4(bf, b2B + (uint32_t)(sw32(bRow, bCol + kk) * 2) + (uint32_t)(nj * 1024));
        mmaH(c2[2 * nj],     af, bf[0], bf[1]);
        mmaH(c2[2 * nj + 1], af, bf[2], bf[3]);
      }
    }
  };
  upPanel(sm.p1.A0, sm.p1.W10, sm.p1.W20);
  upPanel(sm.p1.A1, sm.p1.W11, sm.p1.W21);
  __syncthreads();

  const int g = lane >> 2, tig = lane & 3;
  const int rA = warp * 16 + g, rB = rA + 8;
#pragma unroll
  for (int nj = 0; nj < 2 * NJ_UP; ++nj) {
    const int col = nj * 8 + tig * 2, col8 = col & ~7, colIn = col & 7;
    float v0 = c1[nj][0], v1 = c1[nj][1], v2 = c1[nj][2], v3 = c1[nj][3];
    v0 = (v0 * __fdividef(1.f, 1.f + __expf(-v0))) * c2[nj][0];
    v1 = (v1 * __fdividef(1.f, 1.f + __expf(-v1))) * c2[nj][1];
    v2 = (v2 * __fdividef(1.f, 1.f + __expf(-v2))) * c2[nj][2];
    v3 = (v3 * __fdividef(1.f, 1.f + __expf(-v3))) * c2[nj][3];
    *reinterpret_cast<half2*>(&sm.p2.Hs[sw32(rA, col8) + colIn]) = __floats2half2_rn(v0, v1);
    *reinterpret_cast<half2*>(&sm.p2.Hs[sw32(rB, col8) + colIn]) = __floats2half2_rn(v2, v3);
  }
  if constexpr (HD == 32) {
    constexpr int PW3 = 64 / R_STEP;
    const uint32_t dW3 = su32(sm.p2.W3s) + (uint32_t)(sw32(r0, c8) * 2);
#pragma unroll
    for (int p = 0; p < PW3; ++p) cp16(dW3 + (uint32_t)(p * R_STEP * 64), w3 + (size_t)(r0 + p * R_STEP) * 32u + c8, true);
  } else {
    constexpr int R3_STEP = NTHR >> 1;
    constexpr int PW3 = 64 / R3_STEP;
    const int r3 = tid >> 1, c3 = (tid & 1) << 3;
    const uint32_t dW3 = su32(sm.p2.W3s) + (uint32_t)(sw32(r3, c3) * 2);
#pragma unroll
    for (int p = 0; p < PW3; ++p) cp16(dW3 + (uint32_t)(p * R3_STEP * 64), w3 + (size_t)(r3 + p * R3_STEP) * 16u + c3, true);
  }
  cp_commit(); cp_wait<0>(); __syncthreads();

  float acc[8][4] = {};
  const uint32_t hB = su32(sm.p2.Hs), w3B = su32(sm.p2.W3s);
#pragma unroll
  for (int kk = 0; kk < HD; kk += 16) {
    uint32_t af[4]; ldsm4(af, hB + (uint32_t)(sw32(aRow, aCol + kk) * 2));
    const uint32_t bBase = w3B + (uint32_t)(sw32(bRow, bCol + kk) * 2);
#pragma unroll
    for (int nj = 0; nj < 4; ++nj) {
      uint32_t bf[4]; ldsm4(bf, bBase + (uint32_t)(nj * 1024));
      mmaH(acc[2 * nj],     af, bf[0], bf[1]);
      mmaH(acc[2 * nj + 1], af, bf[2], bf[3]);
    }
  }
  __syncthreads();
#pragma unroll
  for (int nj = 0; nj < 8; ++nj) {
    const int col = nj * 8 + tig * 2;
    *reinterpret_cast<half2*>(&sm.epiH[rA * 64 + col]) = __floats2half2_rn(acc[nj][0], acc[nj][1]);
    *reinterpret_cast<half2*>(&sm.epiH[rB * 64 + col]) = __floats2half2_rn(acc[nj][2], acc[nj][3]);
  }
  __syncthreads();
  for (int q = tid; q < BM * 8; q += NTHR) {
    const int r = q >> 3, c8o = (q & 7) << 3;
    *reinterpret_cast<uint4*>(outH + ((size_t)tile * BM + (size_t)r) * 64u + (size_t)c8o) =
        *reinterpret_cast<const uint4*>(&sm.epiH[r * 64 + c8o]);
  }
#else
  (void)A; (void)slotPos; (void)W1; (void)W2; (void)W3;
  (void)tileExpert; (void)nTiles; (void)outH; __trap();
#endif
}
#else
;
#endif

#if LF_OFOLD_MOE80_FS_H16_ADD
struct CombineAddDstHook {
  float* dst = nullptr;
  size_t rowsDone = 0;
};
inline CombineAddDstHook& cadHook() { static LF_TLS CombineAddDstHook h; return h; }
struct ScopedCombineAddDst {
  CombineAddDstHook prev;
  explicit ScopedCombineAddDst(float* dst) : prev(cadHook()) {
    cadHook() = CombineAddDstHook{dst, 0};
  }
  size_t rowsDone() const { return cadHook().rowsDone; }
  ~ScopedCombineAddDst() { cadHook() = prev; }
};
#endif

// Fast C=64 FP16->FP32 residual combine (uint4 = 8 halves/lane via __ldg, 8 positions/CTA).
__global__ void __launch_bounds__(128)
combine80FsH16K(float* __restrict__ out, const half* __restrict__ Yh,
                const int* __restrict__ posSlot, const float* __restrict__ wsel,
                const float* __restrict__ valid, size_t P
#if LF_OFOLD_MOE80_FS_H16_ADD
                , float* __restrict__ addDst = nullptr
#endif
                ) 
#if LF_OFOLD_OWN(9)
{
  const int tid = (int)threadIdx.x, sl = tid & 15, lp = tid >> 4;
  const size_t p = (size_t)blockIdx.x * 8u + (size_t)lp;
  if (p >= P) return;
  float4* dst = reinterpret_cast<float4*>(out + p * 64u);
  if (valid && valid[p] == 0.f) {
#if LF_OFOLD_MOE80_FS_H16_ADD
    if (addDst) return;
#endif
    if (sl < 8) {
      dst[sl * 2] = make_float4(0.f, 0.f, 0.f, 0.f);
      dst[sl * 2 + 1] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    return;
  }
  const unsigned mask = 0xffffu << (((tid & 31) >> 4) * 16);
  const int sL = (sl < TOPK) ? posSlot[p * (size_t)TOPK + (size_t)sl] : -1;
  const float wL = (sl < TOPK) ? wsel[p * (size_t)TOPK + (size_t)sl] : 0.f;
  float4 a0 = make_float4(0.f, 0.f, 0.f, 0.f), a1 = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int k = 0; k < TOPK; ++k) {
    const int s = __shfl_sync(mask, sL, k, 16);
    const float w = __shfl_sync(mask, wL, k, 16);
    if (s >= 0 && sl < 8) {
      const uint4 u = __ldg(reinterpret_cast<const uint4*>(Yh + (size_t)s * 64u) + sl);
      const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&u.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&u.y));
      const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&u.z));
      const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&u.w));
      a0.x = fmaf(w, f0.x, a0.x); a0.y = fmaf(w, f0.y, a0.y); a0.z = fmaf(w, f1.x, a0.z); a0.w = fmaf(w, f1.y, a0.w);
      a1.x = fmaf(w, f2.x, a1.x); a1.y = fmaf(w, f2.y, a1.y); a1.z = fmaf(w, f3.x, a1.z); a1.w = fmaf(w, f3.y, a1.w);
    }
  }
  if (sl < 8) {
    const float4 o0 = dst[sl * 2], o1 = dst[sl * 2 + 1];
    const float4 s0 = make_float4(o0.x + a0.x, o0.y + a0.y, o0.z + a0.z, o0.w + a0.w);
    const float4 s1 = make_float4(o1.x + a1.x, o1.y + a1.y, o1.z + a1.z, o1.w + a1.w);
#if LF_OFOLD_MOE80_FS_H16_ADD
    if (addDst) {
      float4* ad = reinterpret_cast<float4*>(addDst + p * 64u);
      const float4 d0 = ad[sl * 2], d1 = ad[sl * 2 + 1];
      ad[sl * 2]     = make_float4(d0.x + s0.x, d0.y + s0.y, d0.z + s0.z, d0.w + s0.w);
      ad[sl * 2 + 1] = make_float4(d1.x + s1.x, d1.y + s1.y, d1.z + s1.z, d1.w + s1.w);
      return;
    }
#endif
    dst[sl * 2]     = s0;
    dst[sl * 2 + 1] = s1;
  }
}
#else
;
#endif
#endif  // LF_OFOLD_MOE80_FS_H16

#if LF_OFOLD_MOE80_V2_ANY
// ---------------------------------------------------------------- Wave-2B: Fused Router+Prep, Fused Shared Expert,
// Tile-Major L2-Resident V2 (exact 16-bit) & Native sm_80 INT8 IMMA m16n8k32 MoE Crusher

__device__ __forceinline__ int sw64B(int row, int c16) {
  return row * 64 + (c16 ^ (((row >> 1) & 3) << 4));
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mmaS8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#else
__device__ __forceinline__ void mmaS8(int (&c)[4], const uint32_t (&)[4], uint32_t, uint32_t) { c[0] = 0; __trap(); }
#endif

__device__ __forceinline__ uint32_t absBitsF32(float v) {
  return __float_as_uint(v) & 0x7fffffffu;
}

// Bit-exact int32 -> float for |n| < 2^22 (max sum of 64 int8xint8 products is 1,032,256 < 4,194,304):
// zero I2F / XU-pipe stalls on sm_80/sm_86!
__device__ __forceinline__ float fi64(int n) {
  return __uint_as_float((uint32_t)(n + 0x400000) | 0x4B000000u) - 12582912.f;
}

__device__ __forceinline__ uint32_t packS8x4(float a, float b, float c, float d) {
  const uint32_t b0 = __float_as_uint(fminf(127.f, fmaxf(-127.f, a)) + 12582912.f);
  const uint32_t b1 = __float_as_uint(fminf(127.f, fmaxf(-127.f, b)) + 12582912.f);
  const uint32_t b2 = __float_as_uint(fminf(127.f, fmaxf(-127.f, c)) + 12582912.f);
  const uint32_t b3 = __float_as_uint(fminf(127.f, fmaxf(-127.f, d)) + 12582912.f);
  return __byte_perm(__byte_perm(b0, b1, 0x0040), __byte_perm(b2, b3, 0x0040), 0x5410);
}

// Fused exact-FP32 router GEMM + top-7 selection + activation prep (half for V2, dynamic per-row int8 for I8).
// Eliminates cublasGemmEx(router) + logits HBM buffer + toHalfMaskK + route80K (3 kernels -> 1 kernel, 1 HBM read of x).
// BM_R in {16, 32}, NTHR = 128. Needs C % 16 == 0 (all ofold MoE shapes have C in {64, 384, 512, 768}).
template <int BM_R, bool OUT_I8, bool NAN_GUARD = false>
__global__ void __launch_bounds__(128, 4)
routeAndPrep80K(const float* __restrict__ xp, const float* __restrict__ wRouter,
                const int* __restrict__ groups, const float* __restrict__ valid,
                const float* __restrict__ rbias, const float* __restrict__ gbias,
                int* __restrict__ sel, float* __restrict__ wsel, int* __restrict__ counts,
                half* __restrict__ xph, int8_t* __restrict__ xi8, float* __restrict__ xScale,
                size_t P, int C) 
#if LF_OFOLD_OWN(9)
{
  constexpr int R_PER_T = BM_R / 8;  // 2 for BM_R=16, 4 for BM_R=32
  __shared__ union {
    struct {
      float sA[16][BM_R + 1];
      float sB[16][NE + 1];
    } gemm;
    float sLogits[BM_R][NE];
  } sm;
  __shared__ float sGb[NE];
  __shared__ int sCounts[NE];
  __shared__ uint8_t sValid[BM_R];
  __shared__ float sInvS[BM_R];

  const int tid = threadIdx.x;
  const size_t pBase = (size_t)blockIdx.x * (size_t)BM_R;
  if (tid < NE) {
    sGb[tid] = gbias[tid];
    sCounts[tid] = 0;
  }
  if (tid < BM_R) {
    const size_t p = pBase + (size_t)tid;
    sValid[tid] = (p < P && (!valid || valid[p] != 0.f)) ? 1u : 0u;
  }
  __syncthreads();

  const int tr = tid >> 4;    // 0..7
  const int tc = tid & 15;    // 0..15 (4 experts each)
  float acc[R_PER_T][4];
#pragma unroll
  for (int i = 0; i < R_PER_T; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;

  // Cooperative load coordinates: 128 threads = 32 rows x 4 float4s (for BM_R=16: 16 rows x 4 float4s).
  const int lr = tid >> 2;
  const int lc = (tid & 3) << 2;
  uint32_t localMaxU = 0u;

#pragma unroll 1
  for (int k0 = 0; k0 < C; k0 += 16) {
    if constexpr (BM_R == 32) {
      const size_t p = pBase + (size_t)lr;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      if (sValid[lr]) {
        v = *reinterpret_cast<const float4*>(xp + p * (size_t)C + (size_t)k0 + lc);
      }
      sm.gemm.sA[lc + 0][lr] = v.x;
      sm.gemm.sA[lc + 1][lr] = v.y;
      sm.gemm.sA[lc + 2][lr] = v.z;
      sm.gemm.sA[lc + 3][lr] = v.w;
      if constexpr (!OUT_I8) {
        if (p < P) {
          const half2 h0 = __floats2half2_rn(v.x, v.y);
          const half2 h1 = __floats2half2_rn(v.z, v.w);
          uint2 u;
          u.x = *reinterpret_cast<const uint32_t*>(&h0);
          u.y = *reinterpret_cast<const uint32_t*>(&h1);
          *reinterpret_cast<uint2*>(xph + p * (size_t)C + (size_t)k0 + lc) = u;
        }
      } else {
        const uint32_t m0 = max(absBitsF32(v.x), absBitsF32(v.y));
        const uint32_t m1 = max(absBitsF32(v.z), absBitsF32(v.w));
        localMaxU = max(localMaxU, max(m0, m1));
      }
    } else {
      if (lr < 16) {
        const size_t p = pBase + (size_t)lr;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (sValid[lr]) {
          v = *reinterpret_cast<const float4*>(xp + p * (size_t)C + (size_t)k0 + lc);
        }
        sm.gemm.sA[lc + 0][lr] = v.x;
        sm.gemm.sA[lc + 1][lr] = v.y;
        sm.gemm.sA[lc + 2][lr] = v.z;
        sm.gemm.sA[lc + 3][lr] = v.w;
        if constexpr (!OUT_I8) {
          if (p < P) {
            const half2 h0 = __floats2half2_rn(v.x, v.y);
            const half2 h1 = __floats2half2_rn(v.z, v.w);
            uint2 u;
            u.x = *reinterpret_cast<const uint32_t*>(&h0);
            u.y = *reinterpret_cast<const uint32_t*>(&h1);
            *reinterpret_cast<uint2*>(xph + p * (size_t)C + (size_t)k0 + lc) = u;
          }
        } else {
          const uint32_t m0 = max(absBitsF32(v.x), absBitsF32(v.y));
          const uint32_t m1 = max(absBitsF32(v.z), absBitsF32(v.w));
          localMaxU = max(localMaxU, max(m0, m1));
        }
      }
    }
    const float4 b0 = __ldg(reinterpret_cast<const float4*>(wRouter + (size_t)lr * (size_t)C + (size_t)k0 + lc));
    const float4 b1 = __ldg(reinterpret_cast<const float4*>(wRouter + (size_t)(lr + 32) * (size_t)C + (size_t)k0 + lc));
    sm.gemm.sB[lc + 0][lr] = b0.x;
    sm.gemm.sB[lc + 1][lr] = b0.y;
    sm.gemm.sB[lc + 2][lr] = b0.z;
    sm.gemm.sB[lc + 3][lr] = b0.w;
    sm.gemm.sB[lc + 0][lr + 32] = b1.x;
    sm.gemm.sB[lc + 1][lr + 32] = b1.y;
    sm.gemm.sB[lc + 2][lr + 32] = b1.z;
    sm.gemm.sB[lc + 3][lr + 32] = b1.w;
    __syncthreads();

#pragma unroll
    for (int kk = 0; kk < 16; ++kk) {
      float a[R_PER_T];
      float b[4];
#pragma unroll
      for (int i = 0; i < R_PER_T; ++i) a[i] = sm.gemm.sA[kk][tr * R_PER_T + i];
#pragma unroll
      for (int j = 0; j < 4; ++j) b[j] = sm.gemm.sB[kk][tc * 4 + j];
#pragma unroll
      for (int i = 0; i < R_PER_T; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
    }
    __syncthreads();
  }

  // If OUT_I8: finalize per-row scale (Rule-1 NaN/Inf propagation) and write coalesced int8 x from L1/L2-hot xp.
  if constexpr (OUT_I8) {
    if (lr < BM_R) {
      uint32_t mu = localMaxU;
      mu = max(mu, __shfl_xor_sync(0xffffffffu, mu, 2, 4));
      mu = max(mu, __shfl_xor_sync(0xffffffffu, mu, 1, 4));
      if (lc == 0) {
        const size_t p = pBase + (size_t)lr;
        const bool okRow = (sValid[lr] != 0u);
        const bool bad = okRow && (mu >= 0x7f800000u);
        const float mx = __uint_as_float(mu);
        const bool finitePos = okRow && (!bad) && (mu > 0x0d800000u);
        const float invS = finitePos ? __fdiv_rn(127.f, mx) : 0.f;
        const float sc = bad ? __int_as_float(0x7fc00000) : (finitePos ? (mx * (1.f / 127.f)) : 0.f);
        sInvS[lr] = invS;
        if (p < P) xScale[p] = sc;
      }
    }
    __syncthreads();
    const int qRow0 = tid >> 4;
    const int qCol4 = (tid & 15) << 2;
    for (int r = qRow0; r < BM_R; r += 8) {
      const size_t p = pBase + (size_t)r;
      if (p >= P) continue;
      const float invS = sInvS[r];
      const bool nonZero = (invS != 0.f);
      const float* srcRow = xp + p * (size_t)C;
      int8_t* dstRow = xi8 + p * (size_t)C;
      for (int c = qCol4; c < C; c += 64) {
        uint32_t q4 = 0u;
        if (nonZero) {
          const float4 v = *reinterpret_cast<const float4*>(srcRow + c);
          q4 = packS8x4(v.x * invS, v.y * invS, v.z * invS, v.w * invS);
        }
        *reinterpret_cast<uint32_t*>(dstRow + c) = q4;
      }
    }
  }

  // Stage logits into SMEM and run sub-warp 8-thread top-7 routing directly from SMEM (0 logits HBM traffic).
#pragma unroll
  for (int i = 0; i < R_PER_T; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      sm.sLogits[tr * R_PER_T + i][tc * 4 + j] = acc[i][j];
    }
  }
  __syncthreads();

  const int lane = tid & 31;
  const int sub = lane >> 3;
  const int sl = lane & 7;
  const int eBase = sl * 8;
  const unsigned subMask = 0xffu << (sub * 8);
  const float4 g0 = reinterpret_cast<const float4*>(sGb + eBase)[0];
  const float4 g1 = reinterpret_cast<const float4*>(sGb + eBase)[1];
  const float gArr[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};

  auto encKey = [](float v, int e) -> uint64_t {
    uint64_t ord = 0x100000000ull;  // NaN ranks above +Inf so non-finite scores are never dropped (lower e wins ties)
    if (v == v) {
      if (v == 0.f) v = 0.f;  // unify -0.0f and +0.0f for tie-break
      const int32_t bits = __float_as_int(v);
      const uint32_t u = (bits >= 0) ? ((uint32_t)bits | 0x80000000u) : (~(uint32_t)bits);
      ord = (uint64_t)u + 1ull;  // reserve 0ull for taken sentinel
    }
    return (ord << 6) | (uint64_t)(63 - e);
  };

#pragma unroll
  for (int pass = 0; pass < BM_R / 16; ++pass) {
    const int rLoc = pass * 16 + (tid >> 3);
    const size_t p = pBase + (size_t)rLoc;
    if (p < P) {
      if (!sValid[rLoc]) {
        if (sl < TOPK) {
          sel[p * TOPK + sl] = -1;
          wsel[p * TOPK + sl] = 0.f;
        }
      } else {
        const float* lg = &sm.sLogits[rLoc][eBase];
        const float* rb = rbias + (size_t)groups[p] * NE + eBase;
        const float4 l0 = reinterpret_cast<const float4*>(lg)[0];
        const float4 l1 = reinterpret_cast<const float4*>(lg)[1];
        const float4 r0 = reinterpret_cast<const float4*>(rb)[0];
        const float4 r1 = reinterpret_cast<const float4*>(rb)[1];
        const float lArr[8] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};
        const float rArr[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};

        float sc[8];
        uint64_t pk[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float s = 1.f / (1.f + expf(-lArr[i]));
          sc[i] = s;
          pk[i] = encKey((s + rArr[i]) + gArr[i], eBase + i);
        }

        int chosen[TOPK];
        float csc[TOPK];
#pragma unroll
        for (int k = 0; k < TOPK; ++k) {
          uint64_t best = pk[0];
#pragma unroll
          for (int i = 1; i < 8; ++i) best = (pk[i] > best) ? pk[i] : best;
#pragma unroll
          for (int off = 4; off > 0; off >>= 1) {
            const uint64_t ov = __shfl_xor_sync(subMask, best, off, 8);
            if (ov > best) best = ov;
          }
          const int win = 63 - (int)(best & 63u);
          const int owner = win >> 3;
          const int loc = win & 7;
          float wsc = 0.f;
          if (sl == owner) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              if (loc == i) {
                wsc = sc[i];
                pk[i] = 0ull;
              }
            }
          }
          wsc = __shfl_sync(subMask, wsc, (sub << 3) | owner);
          if (sl == 0) {
            chosen[k] = win;
            csc[k] = wsc;
          }
        }
        if (sl == 0) {
          for (int a = 1; a < TOPK; ++a) {
            for (int b = a; b > 0 && chosen[b - 1] > chosen[b]; --b) {
              const int ti = chosen[b]; chosen[b] = chosen[b - 1]; chosen[b - 1] = ti;
              const float tf = csc[b]; csc[b] = csc[b - 1]; csc[b - 1] = tf;
            }
          }
          float s = 0.f;
#pragma unroll
          for (int k = 0; k < TOPK; ++k) s += csc[k];
          if constexpr (NAN_GUARD) {
            s = (s == s) ? fmaxf(s, 1.17549435e-38f) : s;
          } else {
            s = fmaxf(s, 1.17549435e-38f);
          }
#pragma unroll
          for (int k = 0; k < TOPK; ++k) {
            sel[p * TOPK + k] = chosen[k];
            wsel[p * TOPK + k] = csc[k] / s;
            atomicAdd(&sCounts[chosen[k]], 1);
          }
        }
      }
    }
  }
  __syncthreads();
  if (tid < NE && sCounts[tid]) atomicAdd(&counts[tid], sCounts[tid]);
}
#else
;
#endif

// Vectorized fixed-order combine (bit-exact with stock combineK):
// out[p, :] = (out[p, :] + sum_{k=0..TOPK-1} wsel[p, k] * Y[posSlot[p, k], :]) * valid[p]
// Requires C % 4 == 0 (always true when canDispatch80(C, Hd) since C % 64 == 0).
// Uses 1 warp (32 lanes, float4 = 128 floats/iter) per position for C >= 128,
// or 1 half-warp (16 lanes, float4 = 64 floats) per position for C == 64.
template <int SUB_W>
__global__ void __launch_bounds__(128, 4)
combine80K(float* __restrict__ out, const float* __restrict__ Y,
           const int* __restrict__ posSlot, const float* __restrict__ wsel,
           const float* __restrict__ valid, size_t P, int C) 
#if LF_OFOLD_OWN(9)
{
  static_assert(SUB_W == 16 || SUB_W == 32, "SUB_W must be 16 or 32");
  constexpr int POS_PER_CTA = 128 / SUB_W;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int sl = tid & (SUB_W - 1);
  const int localPos = tid / SUB_W;
  const size_t p = (size_t)blockIdx.x * (size_t)POS_PER_CTA + (size_t)localPos;
  if (p >= P) return;

  const int c4Max = C >> 2;
  float4* outRow = reinterpret_cast<float4*>(out + p * (size_t)C);
  if (valid && valid[p] == 0.f) {
    const float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int c4 = sl; c4 < c4Max; c4 += SUB_W) outRow[c4] = z;
    return;
  }

  const unsigned mask = (SUB_W == 32) ? 0xffffffffu : (0xffffu << ((lane >> 4) * 16));
  int sLane = -1;
  float wLane = 0.f;
  if (sl < TOPK) {
    sLane = posSlot[p * (size_t)TOPK + (size_t)sl];
    wLane = wsel[p * (size_t)TOPK + (size_t)sl];
  }
  int sArr[TOPK];
  float wArr[TOPK];
#pragma unroll
  for (int k = 0; k < TOPK; ++k) {
    sArr[k] = __shfl_sync(mask, sLane, k, SUB_W);
    wArr[k] = __shfl_sync(mask, wLane, k, SUB_W);
  }

  const size_t stride4 = (size_t)c4Max;
  const float4* y4 = reinterpret_cast<const float4*>(Y);
  for (int c4 = sl; c4 < c4Max; c4 += SUB_W) {
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
      const int s = sArr[k];
      if (s >= 0) {
        const float w = wArr[k];
        const float4 yv = __ldg(y4 + (size_t)s * stride4 + (size_t)c4);
        acc.x += w * yv.x;
        acc.y += w * yv.y;
        acc.z += w * yv.z;
        acc.w += w * yv.w;
      }
    }
    const float4 o = outRow[c4];
    outRow[c4] = make_float4(o.x + acc.x, o.y + acc.y, o.z + acc.z, o.w + acc.w);
  }
}
#else
;
#endif

inline void launchCombine80(float* op, const float* Yb, const int* posSlot, const float* wsel,
                            const float* vp, size_t np, int C) {
  if (C == 64) {
    combine80K<16><<<blocks(np, 8), 128, 0, STREAM>>>(op, Yb, posSlot, wsel, vp, np, C);
  } else {
    combine80K<32><<<blocks(np, 4), 128, 0, STREAM>>>(op, Yb, posSlot, wsel, vp, np, C);
  }
}

// Fast 256-thread scan80V2K: warp-shuffle parallel prefix sum (no 64-step serial div loop) + coalesced tail-fill.
__global__ void __launch_bounds__(256)
scan80V2K(int* __restrict__ counts, int* __restrict__ offset, int* __restrict__ cursor,
          int* __restrict__ tileExpert, int* __restrict__ nTiles,
          int* __restrict__ slotPos, int bmShift) 
#if LF_OFOLD_OWN(9)
{
  __shared__ int off[NE + 1];
  __shared__ int cnt[NE];
  __shared__ int wSum[2];
  const int tid = threadIdx.x;
  const int bm = 1 << bmShift;
  const int bmMask = bm - 1;
  if (tid < NE) {
    const int c = counts[tid];
    cnt[tid] = c;
    const int pad = (c + bmMask) & ~bmMask;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    int val = pad;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int up = __shfl_up_sync(0xffffffffu, val, d);
      if (lane >= d) val += up;
    }
    if (lane == 31) wSum[warp] = val;
    off[tid + 1] = val;
  }
  __syncthreads();
  if (tid == 0) off[0] = 0;
  if (tid >= 32 && tid < NE) {
    off[tid + 1] += wSum[0];
  }
  __syncthreads();
  if (tid == 0) *nTiles = off[NE] >> bmShift;
  if (tid < NE) {
    offset[tid] = off[tid];
    cursor[tid] = 0;
    counts[tid] = 0;
  }
  const int e = tid >> 2;
  const int sub = tid & 3;
  const int o0 = off[e], o1 = off[e + 1];
  const int t0 = o0 >> bmShift, t1 = o1 >> bmShift;
  for (int t = t0 + sub; t < t1; t += 4) tileExpert[t] = e;
  for (int s = o0 + cnt[e] + sub; s < o1; s += 4) {
    slotPos[s] = -1;
  }
}
#else
;
#endif


// V2 FP16 Up+Gate+SiLU grouped/shared GEMM:
//   - Tile-major grid dim3(nTiles, tiles) for 4x L2 reuse of gathered A across N-tiles + L2-pinned expert weights.
//   - SHARED=true computes contiguous shared_expert Up+Gate+SiLU directly into half Hb (eliminating sg, sv, swigluToHalfK).
template <int BM, int BN, int ST, bool SHARED>
__global__ void __launch_bounds__((BM == 128) ? 256 : ((BM == 16 && BN == 32) ? 64 : 128),
                                  (BM == 64 && BN == 64) ? 4 : 2)
groupedUp80V2K(const half* __restrict__ A, const int* __restrict__ slotPos,
               const half* __restrict__ W1, const half* __restrict__ W2, long long wStride,
               int N, int C, const int* __restrict__ tileExpert, const int* __restrict__ nTiles,
               size_t sharedP, half* __restrict__ Hb) 
#if LF_OFOLD_OWN(9)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int NTHR = (BM == 128) ? 256 : ((BM == 16 && BN == 32) ? 64 : 128);
  constexpr int WM_WARPS = (BM == 128) ? 4 : ((BM == 64 || (BM == 32 && BN == 32)) ? 2 : 1);
  constexpr int WN_WARPS = (NTHR / 32) / WM_WARPS;
  constexpr int MI = (BM / WM_WARPS) / 16;
  constexpr int NJ = (BN / WN_WARPS) / 16;
  constexpr int R_STEP = NTHR >> 2;
  constexpr int PA = BM / R_STEP;
  constexpr int PB = BN / R_STEP;
  constexpr int BK = 32;
  constexpr uint32_t SA_B = (uint32_t)(BM * BK * 2);
  constexpr uint32_t SB_B = (uint32_t)(BN * BK * 2);
  constexpr uint32_t STAGE_B = SA_B + 2u * SB_B;
  constexpr uint32_t RING_B = (uint32_t)ST * STAGE_B;

  const int tile = (int)blockIdx.x;
  const int n0 = (int)blockIdx.y * BN;
  if constexpr (!SHARED) {
    if (tile >= *nTiles) return;
  } else {
    if ((size_t)tile * (size_t)BM >= sharedP) return;
  }
  const int e = SHARED ? 0 : tileExpert[tile];
  const half* w1 = W1 + (long long)e * wStride;
  const half* w2 = W2 + (long long)e * wStride;

  extern __shared__ __align__(16) uint8_t dynSmem[];
  __shared__ __align__(16) half staticSmem[(BM == 128) ? 16 : (ST * (BM + 2 * BN) * BK)];
  half* stagePtr = (BM == 128) ? reinterpret_cast<half*>(dynSmem) : staticSmem;
  __shared__ int rows[BM];

  const int tid = threadIdx.x;
  if (tid < BM) {
    const size_t s = (size_t)tile * (size_t)BM + (size_t)tid;
    if constexpr (SHARED) rows[tid] = (s < sharedP) ? (int)s : -1;
    else rows[tid] = slotPos[s];
  }
  __syncthreads();

  const int warp = tid >> 5, lane = tid & 31;
  const int wm = warp % WM_WARPS, wn = warp / WM_WARPS;
  const int kc = C >> 5;
  const uint32_t smBase = su32(stagePtr);
  const int c8 = (tid & 3) << 3, r0 = tid >> 2;
  const uint32_t dA0 = smBase + (uint32_t)(sw32(r0, c8) * 2);
  const uint32_t dB10 = smBase + SA_B + (uint32_t)(sw32(r0, c8) * 2);
  const uint32_t dB20 = smBase + SA_B + SB_B + (uint32_t)(sw32(r0, c8) * 2);

  const half* gA[PA];
  bool okA[PA];
#pragma unroll
  for (int p = 0; p < PA; ++p) {
    const int r = rows[r0 + p * R_STEP];
    okA[p] = (r >= 0);
    gA[p] = A + (size_t)(okA[p] ? r : 0) * (size_t)C + c8;
  }
  const half* gB1[PB];
  const half* gB2[PB];
  bool okB[PB];
#pragma unroll
  for (int p = 0; p < PB; ++p) {
    const int n = n0 + r0 + p * R_STEP;
    okB[p] = (n < N);
    const size_t off = (size_t)(okB[p] ? n : 0) * (size_t)C + c8;
    gB1[p] = w1 + off;
    gB2[p] = w2 + off;
  }

  const int aRow0 = wm * (MI * 16) + (lane & 15), aCol = (lane >> 4) << 3;
  const int bRow0 = wn * (NJ * 16) + (lane & 7) + ((lane >> 4) << 3), bCol = ((lane >> 3) & 1) << 3;
  const uint32_t aOff0 = smBase + (uint32_t)(sw32(aRow0, aCol) * 2);
  const uint32_t aOff1 = smBase + (uint32_t)(sw32(aRow0, aCol + 16) * 2);
  const uint32_t b1Off0 = smBase + SA_B + (uint32_t)(sw32(bRow0, bCol) * 2);
  const uint32_t b1Off1 = smBase + SA_B + (uint32_t)(sw32(bRow0, bCol + 16) * 2);
  const uint32_t b2Off0 = b1Off0 + SB_B;
  const uint32_t b2Off1 = b1Off1 + SB_B;

  auto nextOff = [](uint32_t o) -> uint32_t {
    o += STAGE_B;
    return (o == RING_B) ? 0u : o;
  };
  auto issue = [&](uint32_t stByte, int k) {
    const size_t kOff = (size_t)k * 32;
#pragma unroll
    for (int p = 0; p < PA; ++p)
      cp16(dA0 + stByte + (uint32_t)(p * R_STEP * 64), gA[p] + kOff, okA[p]);
#pragma unroll
    for (int p = 0; p < PB; ++p) {
      cp16(dB10 + stByte + (uint32_t)(p * R_STEP * 64), gB1[p] + kOff, okB[p]);
      cp16(dB20 + stByte + (uint32_t)(p * R_STEP * 64), gB2[p] + kOff, okB[p]);
    }
  };

  float c1[MI][2 * NJ][4] = {};
  float c2[MI][2 * NJ][4] = {};

  uint32_t wrOff = 0u, rdOff = 0u;
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) {
    if (s < kc) { issue(wrOff, s); wrOff = nextOff(wrOff); }
    cp_commit();
  }

  auto step16 = [&](uint32_t aBase, uint32_t b1Base, uint32_t b2Base) {
    uint32_t af[MI][4];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) ldsm4(af[mi], aBase + (uint32_t)(mi * 1024));
#pragma unroll
    for (int nj = 0; nj < NJ; ++nj) {
      uint32_t bf[4];
      ldsm4(bf, b1Base + (uint32_t)(nj * 1024));
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        mmaH(c1[mi][2 * nj],     af[mi], bf[0], bf[1]);
        mmaH(c1[mi][2 * nj + 1], af[mi], bf[2], bf[3]);
      }
      ldsm4(bf, b2Base + (uint32_t)(nj * 1024));
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        mmaH(c2[mi][2 * nj],     af[mi], bf[0], bf[1]);
        mmaH(c2[mi][2 * nj + 1], af[mi], bf[2], bf[3]);
      }
    }
  };

#pragma unroll 1
  for (int k = 0; k < kc; ++k) {
    cp_wait<ST - 2>();
    __syncthreads();
    if (k + ST - 1 < kc) { issue(wrOff, k + ST - 1); wrOff = nextOff(wrOff); }
    cp_commit();
    step16(aOff0 + rdOff, b1Off0 + rdOff, b2Off0 + rdOff);
    step16(aOff1 + rdOff, b1Off1 + rdOff, b2Off1 + rdOff);
    rdOff = nextOff(rdOff);
  }
  cp_wait<0>();
  __syncthreads();

  const int g = lane >> 2, tig = lane & 3;
#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
    const int rA = wm * (MI * 16) + mi * 16 + g;
    const int rB = rA + 8;
#pragma unroll
    for (int nj = 0; nj < 2 * NJ; ++nj) {
      const int col = wn * (NJ * 16) + nj * 8 + tig * 2;
      float v0 = c1[mi][nj][0], v1 = c1[mi][nj][1];
      float v2 = c1[mi][nj][2], v3 = c1[mi][nj][3];
      v0 = (v0 / (1.f + expf(-v0))) * c2[mi][nj][0];
      v1 = (v1 / (1.f + expf(-v1))) * c2[mi][nj][1];
      v2 = (v2 / (1.f + expf(-v2))) * c2[mi][nj][2];
      v3 = (v3 / (1.f + expf(-v3))) * c2[mi][nj][3];
      *reinterpret_cast<half2*>(&stagePtr[rA * BN + col]) = __floats2half2_rn(v0, v1);
      *reinterpret_cast<half2*>(&stagePtr[rB * BN + col]) = __floats2half2_rn(v2, v3);
    }
  }
  __syncthreads();

  constexpr int VPR = BN / 8;
  constexpr int TOT_V = BM * VPR;
  for (int q = tid; q < TOT_V; q += NTHR) {
    const int r = q / VPR;
    const int c = (q % VPR) * 8;
    if (rows[r] >= 0 && n0 + c < N) {
      *reinterpret_cast<uint4*>(Hb + ((size_t)tile * (size_t)BM + (size_t)r) * (size_t)N + n0 + c) =
          *reinterpret_cast<const uint4*>(&stagePtr[r * BN + c]);
    }
  }
#else
  (void)A; (void)slotPos; (void)W1; (void)W2; (void)wStride; (void)N; (void)C;
  (void)tileExpert; (void)nTiles; (void)sharedP; (void)Hb;
  __trap();
#endif
}
#else
;
#endif

// V2 FP16 Down-projection writing unweighted private slots Yb[slot, 0..N-1] (deterministic combine80K):
//   - Tile-major grid dim3(tiles, nDn) for L2-pinned W3.
//   - Bank-conflict-free epilogue (EPI_LD = BN + 4) + coalesced float4 (BN=128) / float2 (BN=64) direct stores skipping padded slots.
template <int BM, int BN, int ST>
__global__ void __launch_bounds__((BM == 128) ? 256 : 128, (BM == 64 && BN == 128) ? 4 : 2)
groupedDown80V2K(const half* __restrict__ Hb, const int* __restrict__ slotPos,
                 const half* __restrict__ W3, long long wStride, int N, int K,
                 const int* __restrict__ tileExpert, const int* __restrict__ nTiles, float* __restrict__ out) 
#if LF_OFOLD_OWN(9)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int NTHR = (BM == 128) ? 256 : 128;
  constexpr int NWARP = NTHR >> 5;
  constexpr int WM_WARPS = (BM == 128) ? 4 : ((BM == 64) ? 2 : 1);
  constexpr int WN_WARPS = NWARP / WM_WARPS;
  constexpr int MI = (BM / WM_WARPS) / 16;
  constexpr int NJ = (BN / WN_WARPS) / 16;
  constexpr int R_STEP = NTHR >> 2;
  constexpr int PB = BN / R_STEP;
  constexpr int BK = 32;
  constexpr uint32_t SA_B = (uint32_t)(BM * BK * 2);
  constexpr uint32_t SB_B = (uint32_t)(BN * BK * 2);
  constexpr uint32_t STAGE_B = SA_B + SB_B;
  constexpr uint32_t RING_B = (uint32_t)ST * STAGE_B;
  constexpr int EPI_ROWS = WM_WARPS * 16;
  constexpr int EPI_LD = BN + 4;

  const int tile = (int)blockIdx.x;
  if (tile >= *nTiles) return;
  const int n0 = (int)blockIdx.y * BN;
  const int e = tileExpert[tile];
  const half* w3 = W3 + (long long)e * wStride;

  extern __shared__ __align__(16) uint8_t dynSmem[];
  __shared__ __align__(16) half staticSmem[(BM == 128) ? 16 : (ST * (BM + BN) * BK)];
  half* stagePtr = (BM == 128) ? reinterpret_cast<half*>(dynSmem) : staticSmem;
  float* epiPtr = reinterpret_cast<float*>(stagePtr);
  __shared__ int rows[BM];

  const int tid = threadIdx.x;
  if (tid < BM) {
    const size_t s = (size_t)tile * (size_t)BM + (size_t)tid;
    rows[tid] = slotPos[s];
  }
  __syncthreads();

  const int warp = tid >> 5, lane = tid & 31;
  const int wm = warp % WM_WARPS, wn = warp / WM_WARPS;
  const int kc = K >> 5;
  const uint32_t smBase = su32(stagePtr);
  const int c8 = (tid & 3) << 3, r0 = tid >> 2;
  const uint32_t dA0 = smBase + (uint32_t)(sw32(r0, c8) * 2);
  const uint32_t dB0 = smBase + SA_B + (uint32_t)(sw32(r0, c8) * 2);

  constexpr int PA = (BM >= R_STEP) ? (BM / R_STEP) : 1;
  const half* gA[PA];
  bool okA[PA];
  if constexpr (BM >= R_STEP) {
#pragma unroll
    for (int p = 0; p < PA; ++p) {
      const int lr = r0 + p * R_STEP;
      okA[p] = (rows[lr] >= 0);
      gA[p] = Hb + ((size_t)tile * (size_t)BM + (size_t)lr) * (size_t)K + c8;
    }
  } else {
    okA[0] = (r0 < BM) && (rows[r0] >= 0);
    gA[0] = Hb + ((size_t)tile * (size_t)BM + (size_t)(r0 < BM ? r0 : 0)) * (size_t)K + c8;
  }

  const half* gB[PB];
  bool okB[PB];
#pragma unroll
  for (int p = 0; p < PB; ++p) {
    const int n = n0 + r0 + p * R_STEP;
    okB[p] = (n < N);
    gB[p] = w3 + (size_t)(okB[p] ? n : 0) * (size_t)K + c8;
  }

  const int aRow0 = wm * (MI * 16) + (lane & 15), aCol = (lane >> 4) << 3;
  const int bRow0 = wn * (NJ * 16) + (lane & 7) + ((lane >> 4) << 3), bCol = ((lane >> 3) & 1) << 3;
  const uint32_t aOff0 = smBase + (uint32_t)(sw32(aRow0, aCol) * 2);
  const uint32_t aOff1 = smBase + (uint32_t)(sw32(aRow0, aCol + 16) * 2);
  const uint32_t bOff0 = smBase + SA_B + (uint32_t)(sw32(bRow0, bCol) * 2);
  const uint32_t bOff1 = smBase + SA_B + (uint32_t)(sw32(bRow0, bCol + 16) * 2);

  auto nextOff = [](uint32_t o) -> uint32_t {
    o += STAGE_B;
    return (o == RING_B) ? 0u : o;
  };
  auto issue = [&](uint32_t stByte, int k) {
    const size_t kOff = (size_t)k * 32;
    if constexpr (BM >= R_STEP) {
#pragma unroll
      for (int p = 0; p < PA; ++p)
        cp16(dA0 + stByte + (uint32_t)(p * R_STEP * 64), gA[p] + kOff, okA[p]);
    } else {
      if (r0 < BM) cp16(dA0 + stByte, gA[0] + kOff, okA[0]);
    }
#pragma unroll
    for (int p = 0; p < PB; ++p)
      cp16(dB0 + stByte + (uint32_t)(p * R_STEP * 64), gB[p] + kOff, okB[p]);
  };

  float acc[MI][2 * NJ][4] = {};

  uint32_t wrOff = 0u, rdOff = 0u;
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) {
    if (s < kc) { issue(wrOff, s); wrOff = nextOff(wrOff); }
    cp_commit();
  }

  auto step16 = [&](uint32_t aBase, uint32_t bBase) {
    uint32_t af[MI][4];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) ldsm4(af[mi], aBase + (uint32_t)(mi * 1024));
#pragma unroll
    for (int nj = 0; nj < NJ; ++nj) {
      uint32_t bf[4];
      ldsm4(bf, bBase + (uint32_t)(nj * 1024));
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        mmaH(acc[mi][2 * nj],     af[mi], bf[0], bf[1]);
        mmaH(acc[mi][2 * nj + 1], af[mi], bf[2], bf[3]);
      }
    }
  };

#pragma unroll 1
  for (int k = 0; k < kc; ++k) {
    cp_wait<ST - 2>();
    __syncthreads();
    if (k + ST - 1 < kc) { issue(wrOff, k + ST - 1); wrOff = nextOff(wrOff); }
    cp_commit();
    step16(aOff0 + rdOff, bOff0 + rdOff);
    step16(aOff1 + rdOff, bOff1 + rdOff);
    rdOff = nextOff(rdOff);
  }
  cp_wait<0>();
  __syncthreads();

  const int g = lane >> 2, tig = lane & 3;
  const bool fullN = (n0 + BN <= N);
#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
    const int rA = wm * 16 + g;
    const int rB = rA + 8;
#pragma unroll
    for (int nj = 0; nj < 2 * NJ; ++nj) {
      const int col = wn * (NJ * 16) + nj * 8 + tig * 2;
      epiPtr[rA * EPI_LD + col]     = acc[mi][nj][0];
      epiPtr[rA * EPI_LD + col + 1] = acc[mi][nj][1];
      epiPtr[rB * EPI_LD + col]     = acc[mi][nj][2];
      epiPtr[rB * EPI_LD + col + 1] = acc[mi][nj][3];
    }
    __syncthreads();
    for (int rl = warp; rl < EPI_ROWS; rl += NWARP) {
      const int gr = (rl >> 4) * (MI * 16) + mi * 16 + (rl & 15);
      if (rows[gr] < 0) continue;
      const size_t s = (size_t)tile * (size_t)BM + (size_t)gr;
      float* dstRow = out + s * (size_t)N + n0;
      if constexpr (BN == 128) {
        if (fullN || n0 + lane * 4 < N) {
          *reinterpret_cast<float4*>(dstRow + lane * 4) =
              *reinterpret_cast<const float4*>(&epiPtr[rl * EPI_LD + lane * 4]);
        }
      } else {
        if (fullN || n0 + lane * 2 < N) {
          *reinterpret_cast<float2*>(dstRow + lane * 2) =
              *reinterpret_cast<const float2*>(&epiPtr[rl * EPI_LD + lane * 2]);
        }
      }
    }
    if (mi + 1 < MI) __syncthreads();
  }
#else
  (void)Hb; (void)slotPos; (void)W3; (void)wStride; (void)N; (void)K;
  (void)tileExpert; (void)nTiles; (void)out;
  __trap();
#endif
}
#else
;
#endif

#if LF_OFOLD_MOE80_I8_ANY
// Per-channel symmetric INT8 weight packer: W[E*N, K] half -> W_i8[E*N, K] int8 + wScale[E*N] float.
// 1 warp per output channel (4 warps/CTA). Enforces Rule-1 non-finite propagation via quiet NaN scale.
__global__ void __launch_bounds__(128)
packMoeWeightI8K(const half* __restrict__ W, int8_t* __restrict__ Wi8, float* __restrict__ wScale,
                 size_t totalRows, int K) 
#if LF_OFOLD_OWN(9)
{
  if constexpr (skipMoeW6) LF_TRAP
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const size_t row = (size_t)blockIdx.x * 4u + (size_t)warp;
  if (row >= totalRows) return;
  const half* src = W + row * (size_t)K;
  int8_t* dst = Wi8 + row * (size_t)K;

  uint32_t mu = 0u;
  for (int c = lane * 8; c < K; c += 256) {
    const uint4 u = *reinterpret_cast<const uint4*>(src + c);
    const half2* h2 = reinterpret_cast<const half2*>(&u);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __half22float2(h2[i]);
      mu = max(mu, max(absBitsF32(f.x), absBitsF32(f.y)));
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) mu = max(mu, __shfl_xor_sync(0xffffffffu, mu, o));

  const bool bad = (mu >= 0x7f800000u);
  const float mx = __uint_as_float(mu);
  const bool finitePos = (!bad) && (mu > 0x0d800000u);
  const float invS = finitePos ? __fdiv_rn(127.f, mx) : 0.f;
  const float sc = bad ? __int_as_float(0x7fc00000) : (finitePos ? (mx * (1.f / 127.f)) : 0.f);
  if (lane == 0) wScale[row] = sc;

  for (int c = lane * 8; c < K; c += 256) {
    uint2 out8 = make_uint2(0u, 0u);
    if (finitePos) {
      const uint4 u = *reinterpret_cast<const uint4*>(src + c);
      const half2* h2 = reinterpret_cast<const half2*>(&u);
      const float2 f0 = __half22float2(h2[0]);
      const float2 f1 = __half22float2(h2[1]);
      const float2 f2 = __half22float2(h2[2]);
      const float2 f3 = __half22float2(h2[3]);
      out8.x = packS8x4(f0.x * invS, f0.y * invS, f1.x * invS, f1.y * invS);
      out8.y = packS8x4(f2.x * invS, f2.y * invS, f3.x * invS, f3.y * invS);
    }
    *reinterpret_cast<uint2*>(dst + c) = out8;
  }
}
#else
;
#endif

#if LF_OFOLD_MOE_LP
__global__ void __launch_bounds__(128)
packMoeWeightI8FromF32K(const float* __restrict__ W, int8_t* __restrict__ Wi8, float* __restrict__ wScale,
                        size_t totalRows, int K) 
#if LF_OFOLD_OWN(9)
{
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const size_t row = (size_t)blockIdx.x * 4u + (size_t)warp;
  if (row >= totalRows) return;
  const float* src = W + row * (size_t)K;
  int8_t* dst = Wi8 + row * (size_t)K;
  const bool vecOk = (((uintptr_t)src & 15u) == 0) && (((uintptr_t)dst & 7u) == 0) && ((K & 7) == 0);

  uint32_t mu = 0u;
  if (vecOk) {
    for (int c = lane * 8; c < K; c += 256) {
      const float4 a = *reinterpret_cast<const float4*>(src + c);
      const float4 b = *reinterpret_cast<const float4*>(src + c + 4);
      mu = max(mu, max(max(absBitsF32(a.x), absBitsF32(a.y)), max(absBitsF32(a.z), absBitsF32(a.w))));
      mu = max(mu, max(max(absBitsF32(b.x), absBitsF32(b.y)), max(absBitsF32(b.z), absBitsF32(b.w))));
    }
  } else {
    for (int c = lane; c < K; c += 32) mu = max(mu, absBitsF32(src[c]));
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) mu = max(mu, __shfl_xor_sync(0xffffffffu, mu, o));

  const bool bad = (mu >= 0x7f800000u);
  const float mx = __uint_as_float(mu);
  const bool finitePos = (!bad) && (mu > 0x0d800000u);
  const float invS = finitePos ? __fdiv_rn(127.f, mx) : 0.f;
  const float sc = bad ? __int_as_float(0x7fc00000) : (finitePos ? (mx * (1.f / 127.f)) : 0.f);
  if (lane == 0) wScale[row] = sc;

  if (vecOk) {
    for (int c = lane * 8; c < K; c += 256) {
      uint2 out8 = make_uint2(0u, 0u);
      if (finitePos) {
        const float4 a = *reinterpret_cast<const float4*>(src + c);
        const float4 b = *reinterpret_cast<const float4*>(src + c + 4);
        out8.x = packS8x4(a.x * invS, a.y * invS, a.z * invS, a.w * invS);
        out8.y = packS8x4(b.x * invS, b.y * invS, b.z * invS, b.w * invS);
      }
      *reinterpret_cast<uint2*>(dst + c) = out8;
    }
  } else {
    for (int c = lane; c < K; c += 32) {
      dst[c] = finitePos ? (int8_t)max(-127, min(127, __float2int_rn(src[c] * invS))) : (int8_t)0;
    }
  }
}
#else
;
#endif
#endif

// Native sm_80 INT8 IMMA (m16n8k32) Up+Gate+SiLU + fused per-BN-group INT8 quantization epilogue!
//   Hb_i8[slot, n0..n0+BN-1] = quant_s8(silu((A_i8 @ W1_i8^T) * xS * w1S) * ((A_i8 @ W2_i8^T) * xS * w2S))
//   hbScale[slot * numGroups + nTile] = per-group float scale (Rule-1 NaN-propagating).
// Valid (BM, BN): (128,64)[256t, 48KB dyn], (64,64)[128t], (32,64)[128t], (16,64)[64t], (32,32)[128t], (16,32)[64t].
// BK = 64 int8 (64 B/row, sw64B bank-conflict-free), ST = 3, tile-major grid dim3(nTiles, tiles).
template <int BM, int BN, int ST, bool SHARED>
__global__ void __launch_bounds__((BM == 128) ? 256 : ((BM == 16) ? 64 : 128),
                                  (BM == 64 && BN == 64) ? 4 : 2)
groupedUp80I8K(const int8_t* __restrict__ A, const float* __restrict__ xScale, const int* __restrict__ slotPos,
               const int8_t* __restrict__ W1, const float* __restrict__ W1s,
               const int8_t* __restrict__ W2, const float* __restrict__ W2s,
               long long wStride, int N, int C,
               const int* __restrict__ tileExpert, const int* __restrict__ nTiles, size_t sharedP,
               int8_t* __restrict__ Hb, float* __restrict__ hbScale) 
#if LF_OFOLD_OWN(9)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int NTHR = (BM == 128) ? 256 : ((BM == 16) ? 64 : 128);
  constexpr int NWARP = NTHR >> 5;
  constexpr int WM_WARPS = (BM == 128) ? 4 : ((BM == 16) ? 1 : 2);
  constexpr int WN_WARPS = NWARP / WM_WARPS;
  constexpr int MI = (BM / WM_WARPS) / 16;
  constexpr int NJ = (BN / WN_WARPS) / 16;
  constexpr int R_STEP = NTHR >> 2;
  constexpr int PA = BM / R_STEP;
  constexpr int PB = BN / R_STEP;
  constexpr int BK = 64;
  constexpr uint32_t SA_B = (uint32_t)(BM * BK);
  constexpr uint32_t SB_B = (uint32_t)(BN * BK);
  constexpr uint32_t STAGE_B = SA_B + 2u * SB_B;
  constexpr uint32_t RING_B = (uint32_t)ST * STAGE_B;
  constexpr int EPI_LD = BN + 4;

  const int tile = (int)blockIdx.x;
  const int nTile = (int)blockIdx.y;
  const int n0 = nTile * BN;
  if constexpr (!SHARED) {
    if (tile >= *nTiles) return;
  } else {
    if ((size_t)tile * (size_t)BM >= sharedP) return;
  }
  const int e = SHARED ? 0 : tileExpert[tile];
  const int8_t* w1 = W1 + (long long)e * wStride;
  const int8_t* w2 = W2 + (long long)e * wStride;
  const float* w1s = W1s + (long long)e * (long long)N;
  const float* w2s = W2s + (long long)e * (long long)N;

  extern __shared__ __align__(16) uint8_t dynSmem[];
  __shared__ __align__(16) int8_t staticSmem[(BM == 128) ? 16 : (ST * (BM + 2 * BN) * BK)];
  int8_t* stagePtr = (BM == 128) ? reinterpret_cast<int8_t*>(dynSmem) : staticSmem;
  float* epiPtr = reinterpret_cast<float*>(stagePtr);
  __shared__ int rows[BM];
  __shared__ float sRowScale[BM];

  const int tid = threadIdx.x;
  if (tid < BM) {
    const size_t s = (size_t)tile * (size_t)BM + (size_t)tid;
    const int r = SHARED ? ((s < sharedP) ? (int)s : -1) : slotPos[s];
    rows[tid] = r;
    sRowScale[tid] = (r >= 0) ? xScale[r] : 0.f;
  }
  __syncthreads();

  const int warp = tid >> 5, lane = tid & 31;
  const int wm = warp % WM_WARPS, wn = warp / WM_WARPS;
  const int kc = C >> 6;
  const uint32_t smBase = su32(stagePtr);
  const int c16 = (tid & 3) << 4, r0 = tid >> 2;
  const uint32_t dA0 = smBase + (uint32_t)sw64B(r0, c16);
  const uint32_t dB10 = smBase + SA_B + (uint32_t)sw64B(r0, c16);
  const uint32_t dB20 = smBase + SA_B + SB_B + (uint32_t)sw64B(r0, c16);

  const int8_t* gA[PA];
  bool okA[PA];
#pragma unroll
  for (int p = 0; p < PA; ++p) {
    const int r = rows[r0 + p * R_STEP];
    okA[p] = (r >= 0);
    gA[p] = A + (size_t)(okA[p] ? r : 0) * (size_t)C + c16;
  }
  const int8_t* gB1[PB];
  const int8_t* gB2[PB];
  bool okB[PB];
#pragma unroll
  for (int p = 0; p < PB; ++p) {
    const int n = n0 + r0 + p * R_STEP;
    okB[p] = (n < N);
    const size_t off = (size_t)(okB[p] ? n : 0) * (size_t)C + c16;
    gB1[p] = w1 + off;
    gB2[p] = w2 + off;
  }

  const int aRow0 = wm * (MI * 16) + (lane & 15), aCol = (lane >> 4) << 4;
  const int bRow0 = wn * (NJ * 16) + (lane & 7) + ((lane >> 4) << 3), bCol = ((lane >> 3) & 1) << 4;
  const uint32_t aOff0 = smBase + (uint32_t)sw64B(aRow0, aCol);
  const uint32_t aOff1 = smBase + (uint32_t)sw64B(aRow0, aCol + 32);
  const uint32_t b1Off0 = smBase + SA_B + (uint32_t)sw64B(bRow0, bCol);
  const uint32_t b1Off1 = smBase + SA_B + (uint32_t)sw64B(bRow0, bCol + 32);
  const uint32_t b2Off0 = b1Off0 + SB_B;
  const uint32_t b2Off1 = b1Off1 + SB_B;

  auto nextOff = [](uint32_t o) -> uint32_t {
    o += STAGE_B;
    return (o == RING_B) ? 0u : o;
  };
  auto issue = [&](uint32_t stByte, int k) {
    const size_t kOff = (size_t)k * 64u;
#pragma unroll
    for (int p = 0; p < PA; ++p)
      cp16(dA0 + stByte + (uint32_t)(p * R_STEP * 64), gA[p] + kOff, okA[p]);
#pragma unroll
    for (int p = 0; p < PB; ++p) {
      cp16(dB10 + stByte + (uint32_t)(p * R_STEP * 64), gB1[p] + kOff, okB[p]);
      cp16(dB20 + stByte + (uint32_t)(p * R_STEP * 64), gB2[p] + kOff, okB[p]);
    }
  };

  int c1[MI][2 * NJ][4] = {};
  int c2[MI][2 * NJ][4] = {};

  uint32_t wrOff = 0u, rdOff = 0u;
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) {
    if (s < kc) { issue(wrOff, s); wrOff = nextOff(wrOff); }
    cp_commit();
  }

  auto step32 = [&](uint32_t aBase, uint32_t b1Base, uint32_t b2Base) {
    uint32_t af[MI][4];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) ldsm4(af[mi], aBase + (uint32_t)(mi * 1024));
#pragma unroll
    for (int nj = 0; nj < NJ; ++nj) {
      uint32_t bf[4];
      ldsm4(bf, b1Base + (uint32_t)(nj * 1024));
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        mmaS8(c1[mi][2 * nj],     af[mi], bf[0], bf[1]);
        mmaS8(c1[mi][2 * nj + 1], af[mi], bf[2], bf[3]);
      }
      ldsm4(bf, b2Base + (uint32_t)(nj * 1024));
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        mmaS8(c2[mi][2 * nj],     af[mi], bf[0], bf[1]);
        mmaS8(c2[mi][2 * nj + 1], af[mi], bf[2], bf[3]);
      }
    }
  };

#pragma unroll 1
  for (int k = 0; k < kc; ++k) {
    cp_wait<ST - 2>();
    __syncthreads();
    if (k + ST - 1 < kc) { issue(wrOff, k + ST - 1); wrOff = nextOff(wrOff); }
    cp_commit();
    step32(aOff0 + rdOff, b1Off0 + rdOff, b2Off0 + rdOff);
    step32(aOff1 + rdOff, b1Off1 + rdOff, b2Off1 + rdOff);
    rdOff = nextOff(rdOff);
  }
  cp_wait<0>();
  __syncthreads();

  // Epilogue Phase 1: dequantize s32 -> FP32 SwiGLU and stage into bank-conflict-free SMEM epiPtr[BM][BN + 4].
  const int g = lane >> 2, tig = lane & 3;
#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
    const int rA = wm * (MI * 16) + mi * 16 + g;
    const int rB = rA + 8;
    const float xsA = sRowScale[rA];
    const float xsB = sRowScale[rB];
#pragma unroll
    for (int nj = 0; nj < 2 * NJ; ++nj) {
      const int col = wn * (NJ * 16) + nj * 8 + tig * 2;
      const int gn = n0 + col;
      const float s10 = (gn < N) ? __ldg(w1s + gn) : 0.f;
      const float s11 = (gn + 1 < N) ? __ldg(w1s + gn + 1) : 0.f;
      const float s20 = (gn < N) ? __ldg(w2s + gn) : 0.f;
      const float s21 = (gn + 1 < N) ? __ldg(w2s + gn + 1) : 0.f;

      const float g0 = (float)c1[mi][nj][0] * (xsA * s10);
      const float g1 = (float)c1[mi][nj][1] * (xsA * s11);
      const float g2 = (float)c1[mi][nj][2] * (xsB * s10);
      const float g3 = (float)c1[mi][nj][3] * (xsB * s11);
      const float u0 = (float)c2[mi][nj][0] * (xsA * s20);
      const float u1 = (float)c2[mi][nj][1] * (xsA * s21);
      const float u2 = (float)c2[mi][nj][2] * (xsB * s20);
      const float u3 = (float)c2[mi][nj][3] * (xsB * s21);

      epiPtr[rA * EPI_LD + col]     = (g0 / (1.f + expf(-g0))) * u0;
      epiPtr[rA * EPI_LD + col + 1] = (g1 / (1.f + expf(-g1))) * u1;
      epiPtr[rB * EPI_LD + col]     = (g2 / (1.f + expf(-g2))) * u2;
      epiPtr[rB * EPI_LD + col + 1] = (g3 / (1.f + expf(-g3))) * u3;
    }
  }
  __syncthreads();

  // Epilogue Phase 2: dynamic per-BN-group INT8 quantization (16 thr/row for BN=64, 8 thr/row for BN=32).
  constexpr int GRP_THR = BN / 4;
  constexpr int ROWS_PER_STEP = NTHR / GRP_THR;
  const int sl = lane & (GRP_THR - 1);
  const int subInWarp = lane / GRP_THR;
  const unsigned subMask = (GRP_THR == 16) ? (0xffffu << (subInWarp * 16)) : (0xffu << (subInWarp * 8));
  const int numGroups = (N + BN - 1) / BN;

  for (int r = tid / GRP_THR; r < BM; r += ROWS_PER_STEP) {
    if (rows[r] < 0) continue;
    const float4 v = *reinterpret_cast<const float4*>(&epiPtr[r * EPI_LD + sl * 4]);
    uint32_t mu = max(max(absBitsF32(v.x), absBitsF32(v.y)), max(absBitsF32(v.z), absBitsF32(v.w)));
#pragma unroll
    for (int o = GRP_THR >> 1; o > 0; o >>= 1) {
      mu = max(mu, __shfl_xor_sync(subMask, mu, o, GRP_THR));
    }
    const bool bad = (mu >= 0x7f800000u);
    const float mx = __uint_as_float(mu);
    const bool finitePos = (!bad) && (mu > 0x0d800000u);
    const float invS = finitePos ? __fdiv_rn(127.f, mx) : 0.f;
    const float sc = bad ? __int_as_float(0x7fc00000) : (finitePos ? (mx * (1.f / 127.f)) : 0.f);
    const size_t slot = (size_t)tile * (size_t)BM + (size_t)r;
    if (n0 + sl * 4 < N) {
      const uint32_t q4 = finitePos ? packS8x4(v.x * invS, v.y * invS, v.z * invS, v.w * invS) : 0u;
      *reinterpret_cast<uint32_t*>(Hb + slot * (size_t)N + (size_t)(n0 + sl * 4)) = q4;
    }
    if (sl == 0) hbScale[slot * (size_t)numGroups + (size_t)nTile] = sc;
  }
#else
  (void)A; (void)xScale; (void)slotPos; (void)W1; (void)W1s; (void)W2; (void)W2s;
  (void)wStride; (void)N; (void)C; (void)tileExpert; (void)nTiles; (void)sharedP; (void)Hb; (void)hbScale;
  __trap();
#endif
}
#else
;
#endif

// Native sm_80 INT8 IMMA (m16n8k32) Down-projection + fused per-group dequant + direct slot store (Yb for routed, op for SHARED).
// Supports ANY K % 32 == 0 (incl. K=96 via predicated cp.async.cg zero-fill on the tail k-slice!) and GRP in {32, 64}.
template <int BM, int BN, int ST, int GRP, bool SHARED>
__global__ void __launch_bounds__((BM == 128 || (BM == 64 && BN == 128)) ? 256 : 128, 2)
groupedDown80I8K(const int8_t* __restrict__ Hb, const float* __restrict__ hbScale,
                 const int* __restrict__ slotPos,
                 const int8_t* __restrict__ W3, const float* __restrict__ W3s,
                 long long wStride, int N, int K,
                 const int* __restrict__ tileExpert, const int* __restrict__ nTiles,
                 size_t sharedP, const float* __restrict__ valid, float* __restrict__ out) 
#if LF_OFOLD_OWN(9)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int NTHR = (BM == 128 || (BM == 64 && BN == 128)) ? 256 : 128;
  constexpr int NWARP = NTHR >> 5;
  constexpr int WM_WARPS = (BM == 128) ? 4 : ((BM == 64) ? 2 : 1);
  constexpr int WN_WARPS = NWARP / WM_WARPS;
  constexpr int MI = (BM / WM_WARPS) / 16;
  constexpr int NJ = (BN / WN_WARPS) / 16;
  constexpr int R_STEP = NTHR >> 2;
  constexpr int PB = BN / R_STEP;
  constexpr int BK = 64;
  constexpr uint32_t SA_B = (uint32_t)(BM * BK);
  constexpr uint32_t SB_B = (uint32_t)(BN * BK);
  constexpr uint32_t STAGE_B = SA_B + SB_B;
  constexpr uint32_t RING_B = (uint32_t)ST * STAGE_B;
  constexpr int EPI_ROWS = WM_WARPS * 16;
  constexpr int EPI_LD = BN + 4;

  const int tile = (int)blockIdx.x;
  const int n0 = (int)blockIdx.y * BN;
  if constexpr (!SHARED) {
    if (tile >= *nTiles) return;
  } else {
    if ((size_t)tile * (size_t)BM >= sharedP) return;
  }
  const int e = SHARED ? 0 : tileExpert[tile];
  const int8_t* w3 = W3 + (long long)e * wStride;
  const float* w3s = W3s + (long long)e * (long long)N;

  __shared__ __align__(16) int8_t staticSmem[ST * (BM + BN) * BK];
  int8_t* stagePtr = staticSmem;
  float* epiPtr = reinterpret_cast<float*>(stagePtr);
  __shared__ int rows[BM];
  __shared__ float wts[SHARED ? BM : 1];

  const int tid = threadIdx.x;
  if (tid < BM) {
    const size_t s = (size_t)tile * (size_t)BM + (size_t)tid;
    if constexpr (SHARED) {
      const bool okS = (s < sharedP);
      rows[tid] = okS ? (int)s : -1;
      wts[tid] = (okS && (!valid || valid[s] != 0.f)) ? 1.f : 0.f;
    } else {
      rows[tid] = slotPos[s];
    }
  }
  __syncthreads();

  const int warp = tid >> 5, lane = tid & 31;
  const int wm = warp % WM_WARPS, wn = warp / WM_WARPS;
  const int kc = (K + 63) >> 6;
  const int numGroups = (K + GRP - 1) / GRP;
  const uint32_t smBase = su32(stagePtr);
  const int c16 = (tid & 3) << 4, r0 = tid >> 2;
  const uint32_t dA0 = smBase + (uint32_t)sw64B(r0, c16);

  constexpr int PA = (BM >= R_STEP) ? (BM / R_STEP) : 1;
  bool okA[PA];
  if constexpr (BM >= R_STEP) {
#pragma unroll
    for (int p = 0; p < PA; ++p) okA[p] = (rows[r0 + p * R_STEP] >= 0);
  } else {
    okA[0] = (r0 < BM) && (rows[r0] >= 0);
  }
  bool okB[PB];
#pragma unroll
  for (int p = 0; p < PB; ++p) okB[p] = (n0 + r0 + p * R_STEP < N);

  const int aRow0 = wm * (MI * 16) + (lane & 15), aCol = (lane >> 4) << 4;
  const int bRow0 = wn * (NJ * 16) + (lane & 7) + ((lane >> 4) << 3), bCol = ((lane >> 3) & 1) << 4;
  const uint32_t aOff0 = smBase + (uint32_t)sw64B(aRow0, aCol);
  const uint32_t bOff0 = smBase + SA_B + (uint32_t)sw64B(bRow0, bCol);

  const int8_t* hbTileBase = Hb + ((size_t)tile * (size_t)BM + (size_t)(r0 < BM ? r0 : 0)) * (size_t)K + c16;
  const size_t strideR = (size_t)R_STEP * (size_t)K;

  auto nextOff = [](uint32_t o) -> uint32_t {
    o += STAGE_B;
    return (o == RING_B) ? 0u : o;
  };
  auto issue = [&](uint32_t stByte, int k) {
    const int kOff = k * 64;
    const bool kIn = (kOff + c16 < K);
    if constexpr (BM >= R_STEP) {
#pragma unroll
      for (int p = 0; p < PA; ++p)
        cp16(dA0 + stByte + (uint32_t)(p * R_STEP * 64), hbTileBase + (size_t)p * strideR + kOff, okA[p] && kIn);
    } else {
      if (r0 < BM) cp16(dA0 + stByte, hbTileBase + kOff, okA[0] && kIn);
    }
#pragma unroll
    for (int p = 0; p < PB; ++p) {
      const int n = n0 + r0 + p * R_STEP;
      const int8_t* srcB = w3 + (size_t)(okB[p] ? n : 0) * (size_t)K + c16 + kOff;
      cp16(dA0 + SA_B + stByte + (uint32_t)(p * R_STEP * 64), srcB, okB[p] && kIn);
    }
  };

  float facc[MI][2 * NJ][4] = {};

  uint32_t wrOff = 0u, rdOff = 0u;
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) {
    if (s < kc) { issue(wrOff, s); wrOff = nextOff(wrOff); }
    cp_commit();
  }

  const int g = lane >> 2, tig = lane & 3;
  const size_t baseSlot = (size_t)tile * (size_t)BM + (size_t)(wm * (MI * 16) + g);

  auto step32Scaled = [&](uint32_t aBase, uint32_t bBase, const float (&sA)[MI][2]) {
    uint32_t af[MI][4];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) ldsm4(af[mi], aBase + (uint32_t)(mi * 1024));
#pragma unroll
    for (int nj = 0; nj < NJ; ++nj) {
      uint32_t bf[4];
      ldsm4(bf, bBase + (uint32_t)(nj * 1024));
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        const float sa0 = sA[mi][0], sa1 = sA[mi][1];
        int ic0[4] = {0, 0, 0, 0};
        int ic1[4] = {0, 0, 0, 0};
        mmaS8(ic0, af[mi], bf[0], bf[1]);
        mmaS8(ic1, af[mi], bf[2], bf[3]);
        facc[mi][2 * nj][0]     = fmaf(fi64(ic0[0]), sa0, facc[mi][2 * nj][0]);
        facc[mi][2 * nj][1]     = fmaf(fi64(ic0[1]), sa0, facc[mi][2 * nj][1]);
        facc[mi][2 * nj][2]     = fmaf(fi64(ic0[2]), sa1, facc[mi][2 * nj][2]);
        facc[mi][2 * nj][3]     = fmaf(fi64(ic0[3]), sa1, facc[mi][2 * nj][3]);
        facc[mi][2 * nj + 1][0] = fmaf(fi64(ic1[0]), sa0, facc[mi][2 * nj + 1][0]);
        facc[mi][2 * nj + 1][1] = fmaf(fi64(ic1[1]), sa0, facc[mi][2 * nj + 1][1]);
        facc[mi][2 * nj + 1][2] = fmaf(fi64(ic1[2]), sa1, facc[mi][2 * nj + 1][2]);
        facc[mi][2 * nj + 1][3] = fmaf(fi64(ic1[3]), sa1, facc[mi][2 * nj + 1][3]);
      }
    }
  };

#pragma unroll 1
  for (int k = 0; k < kc; ++k) {
    cp_wait<ST - 2>();
    __syncthreads();
    if (k + ST - 1 < kc) { issue(wrOff, k + ST - 1); wrOff = nextOff(wrOff); }
    cp_commit();

    const uint32_t a0 = aOff0 + rdOff;
    const uint32_t b0 = bOff0 + rdOff;
    if constexpr (GRP == 64) {
      float sA[MI][2];
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        const int rA = wm * (MI * 16) + mi * 16 + g;
        const size_t slA = baseSlot + (size_t)(mi * 16);
        sA[mi][0] = (rows[rA] >= 0) ? __ldg(hbScale + slA * (size_t)numGroups + (size_t)k) : 0.f;
        sA[mi][1] = (rows[rA + 8] >= 0) ? __ldg(hbScale + (slA + 8u) * (size_t)numGroups + (size_t)k) : 0.f;
      }
#pragma unroll 1
      for (int sub = 0; sub < 2; ++sub) {
        const uint32_t x32 = (uint32_t)(sub * 32);
        step32Scaled(a0 ^ x32, b0 ^ x32, sA);
      }
    } else {
      const int g0Idx = k * 2;
#pragma unroll 1
      for (int sub = 0; sub < 2; ++sub) {
        const int gIdx = g0Idx + sub;
        if (gIdx < numGroups) {
          float sA[MI][2];
#pragma unroll
          for (int mi = 0; mi < MI; ++mi) {
            const int rA = wm * (MI * 16) + mi * 16 + g;
            const size_t slA = baseSlot + (size_t)(mi * 16);
            sA[mi][0] = (rows[rA] >= 0) ? __ldg(hbScale + slA * (size_t)numGroups + (size_t)gIdx) : 0.f;
            sA[mi][1] = (rows[rA + 8] >= 0) ? __ldg(hbScale + (slA + 8u) * (size_t)numGroups + (size_t)gIdx) : 0.f;
          }
          const uint32_t x32 = (uint32_t)(sub * 32);
          step32Scaled(a0 ^ x32, b0 ^ x32, sA);
        }
      }
    }
    rdOff = nextOff(rdOff);
  }
  cp_wait<0>();
  __syncthreads();

  // Epilogue: multiply by w3s[n0 + c] and vectorized direct store to private slot Yb[s, :] (or op[s, :] for SHARED).
  const bool fullN = (n0 + BN <= N);

#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
    const int rA = wm * 16 + g;
    const int rB = rA + 8;
#pragma unroll
    for (int nj = 0; nj < 2 * NJ; ++nj) {
      const int col = wn * (NJ * 16) + nj * 8 + tig * 2;
      epiPtr[rA * EPI_LD + col]     = facc[mi][nj][0];
      epiPtr[rA * EPI_LD + col + 1] = facc[mi][nj][1];
      epiPtr[rB * EPI_LD + col]     = facc[mi][nj][2];
      epiPtr[rB * EPI_LD + col + 1] = facc[mi][nj][3];
    }
    __syncthreads();
    if constexpr (BN == 128) {
      const float4 wv = fullN ? __ldg(reinterpret_cast<const float4*>(w3s + n0 + lane * 4))
                              : make_float4((n0 + lane * 4 + 0 < N) ? __ldg(w3s + n0 + lane * 4 + 0) : 0.f,
                                            (n0 + lane * 4 + 1 < N) ? __ldg(w3s + n0 + lane * 4 + 1) : 0.f,
                                            (n0 + lane * 4 + 2 < N) ? __ldg(w3s + n0 + lane * 4 + 2) : 0.f,
                                            (n0 + lane * 4 + 3 < N) ? __ldg(w3s + n0 + lane * 4 + 3) : 0.f);
      for (int rl = warp; rl < EPI_ROWS; rl += NWARP) {
        const int gr = (rl >> 4) * (MI * 16) + mi * 16 + (rl & 15);
        if (rows[gr] < 0) continue;
        const size_t s = (size_t)tile * (size_t)BM + (size_t)gr;
        float* dstRow = out + s * (size_t)N + n0;
        float4 ov = make_float4(0.f, 0.f, 0.f, 0.f);
        bool keep = true;
        if constexpr (SHARED) {
          keep = (wts[gr] != 0.f);
        }
        if (keep) {
          const float4 ev = *reinterpret_cast<const float4*>(&epiPtr[rl * EPI_LD + lane * 4]);
          ov = make_float4(ev.x * wv.x, ev.y * wv.y, ev.z * wv.z, ev.w * wv.w);
        }
        if (fullN || n0 + lane * 4 < N) *reinterpret_cast<float4*>(dstRow + lane * 4) = ov;
      }
    } else {
      const float2 wv = fullN ? __ldg(reinterpret_cast<const float2*>(w3s + n0 + lane * 2))
                              : make_float2((n0 + lane * 2 + 0 < N) ? __ldg(w3s + n0 + lane * 2 + 0) : 0.f,
                                            (n0 + lane * 2 + 1 < N) ? __ldg(w3s + n0 + lane * 2 + 1) : 0.f);
      for (int rl = warp; rl < EPI_ROWS; rl += NWARP) {
        const int gr = (rl >> 4) * (MI * 16) + mi * 16 + (rl & 15);
        if (rows[gr] < 0) continue;
        const size_t s = (size_t)tile * (size_t)BM + (size_t)gr;
        float* dstRow = out + s * (size_t)N + n0;
        float2 ov = make_float2(0.f, 0.f);
        bool keep = true;
        if constexpr (SHARED) {
          keep = (wts[gr] != 0.f);
        }
        if (keep) {
          const float2 ev = *reinterpret_cast<const float2*>(&epiPtr[rl * EPI_LD + lane * 2]);
          ov = make_float2(ev.x * wv.x, ev.y * wv.y);
        }
        if (fullN || n0 + lane * 2 < N) *reinterpret_cast<float2*>(dstRow + lane * 2) = ov;
      }
    }
    if (mi + 1 < MI) __syncthreads();
  }
#else
  (void)Hb; (void)hbScale; (void)slotPos; (void)W3; (void)W3s;
  (void)wStride; (void)N; (void)K; (void)tileExpert; (void)nTiles; (void)sharedP; (void)valid; (void)out;
  __trap();
#endif
}
#else
;
#endif

// Per-weight-pointer INT8 packed weight cache (single contiguous slab [W_i8 | wScale] per weight tensor).
// Populated on eager warmup before CUDA Graph capture; cleaned up via FORGET_HOOKS on weight unload.
// Enforces Rule-3 job-level OOM (never calls lfExit).
struct PackedWeightI8 {
  void* slab = nullptr;
  int8_t* w = nullptr;
  float* scale = nullptr;
  size_t totalRows = 0;
  int K = 0;
};
struct PackI8Cache {
  std::map<const half*, PackedWeightI8> entries;
  bool hooked = false;
  void clear() {
    if (entries.empty()) return;
    if (!capturingNow()) CK(cudaDeviceSynchronize());
    for (auto& kv : entries) {
      if (kv.second.slab) CK(lfFree(kv.second.slab));
    }
    entries.clear();
  }
  void ensureHook() {
    if (hooked) return;
    hooked = true;
    FORGET_HOOKS.push_back([] { packI8Cache().clear(); });
#if LF_OFOLD_RUNTIME_FP8
    registerOfoldI8ClearHook([] { packI8Cache().clear(); });
#endif
  }
  static PackI8Cache& packI8Cache();
};
inline PackI8Cache& PackI8Cache::packI8Cache() {
  static LF_TLS PackI8Cache c;
  return c;
}
inline const PackedWeightI8* getPackedWeightI8(const half* src, size_t totalRows, int K) {
  auto& cache = PackI8Cache::packI8Cache();
  auto it = cache.entries.find(src);
  if (it != cache.entries.end()) return &it->second;
  if (capturingNow()) {
#if LF_OFOLD_RUNTIME_FP8 && LF_OFOLD_GRAPH
    if (useOfoldRuntimeI8()) throw ArenaCaptureMiss{};
#endif
    return nullptr;
  }
  cache.ensureHook();
  const size_t wBytes = (totalRows * (size_t)K + 255u) & ~size_t(255u);
  const size_t sBytes = (totalRows * sizeof(float) + 255u) & ~size_t(255u);
  const size_t totalBytes = wBytes + sBytes;
  void* slab = nullptr;
  cudaError_t err = devMalloc(&slab, totalBytes);
  if (err != cudaSuccess) {
    cudaGetLastError();
#if LF_OFOLD_GRAPH
    tempArena().releaseIdle();
#endif
    trimPool();
    err = devMalloc(&slab, totalBytes);
  }
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
#if LF_OFOLD_RUNTIME_FP8
    if (useOfoldRuntimeI8()) failOfoldI8PackUnavailable("moe80 INT8 weight cache", totalBytes);
#endif
    scratchReportOOM("ofold moe80 i8 weight cache", totalBytes);
    lfFailJob("ofold: out of device memory for INT8 MoE weights");
  }
  PackedWeightI8 pw{};
  pw.slab = slab;
  pw.w = static_cast<int8_t*>(slab);
  pw.scale = reinterpret_cast<float*>(static_cast<uint8_t*>(slab) + wBytes);
  pw.totalRows = totalRows;
  pw.K = K;
  packMoeWeightI8K<<<blocks(totalRows, 4), 128, 0, STREAM>>>(src, pw.w, pw.scale, totalRows, K);
  auto ins = cache.entries.emplace(src, pw);
  return &ins.first->second;
}
#endif  // LF_OFOLD_MOE80_I8_ANY

#if LF_OFOLD_MOE80_V3_ANY
// ---------------------------------------------------------------- Wave-3A: Tensor-Core Router, True Tile-Major V3,
// Fused Shared Expert (FP16 & INT8), and High-Throughput BN=128 INT8 IMMA MoE Crusher

// Bit-exact int32 -> float for |n| < 2^22 (max sum of 64 int8xint8 products = 1,032,256 < 4,194,304):
// single IADD3 + FADD (zero I2F/XU stalls and zero LOP3!).
__device__ __forceinline__ float fi64Fast(int n) {
  return __uint_as_float(0x4B400000u + (uint32_t)n) - 12582912.f;
}

// Tensor-Core fused router GEMM + top-7 selection + activation prep (half for V3, per-row dynamic int8 for I8_V2).
// Uses mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 (16x peak FLOP/s over scalar FP32 FMA!) with exact FP32
// accumulators, exact FP32 sigmoid/bias/top-7 selection, masked-row zeroing, and Rule-1 NaN/Inf propagation.
// BM_R in {16, 32}, NTHR = 128, BK = 32. Needs C % 32 == 0 and wRouterH != nullptr.
template <int BM_R, bool OUT_I8>
__global__ void __launch_bounds__(128, 4)
routeAndPrep80TcK(const float* __restrict__ xp, const half* __restrict__ wRouterH,
                  const int* __restrict__ groups, const float* __restrict__ valid,
                  const float* __restrict__ rbias, const float* __restrict__ gbias,
                  int* __restrict__ sel, float* __restrict__ wsel, int* __restrict__ counts,
                  half* __restrict__ xph, int8_t* __restrict__ xi8, float* __restrict__ xScale,
                  size_t P, int C) 
#if LF_OFOLD_OWN(9)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int WM_WARPS = (BM_R == 32) ? 2 : 1;
  constexpr int WN_WARPS = 4 / WM_WARPS;
  constexpr int NJ = (NE / WN_WARPS) / 16;  // 2 for BM_R=32, 1 for BM_R=16
  constexpr uint32_t SB_STAGE_B = (uint32_t)(NE * 32 * 2);

  __shared__ __align__(16) union {
    struct {
      half sA[BM_R * 32];
      half sB[2][NE * 32];
    } tc;
    float sLogits[BM_R][NE];
  } sm;
  __shared__ float sGb[NE];
  __shared__ int sCounts[NE];
  __shared__ uint8_t sValid[BM_R];
  __shared__ float sInvS[BM_R];

  const int tid = threadIdx.x;
  const size_t pBase = (size_t)blockIdx.x * (size_t)BM_R;
  if (tid < NE) {
    sGb[tid] = gbias[tid];
    sCounts[tid] = 0;
  }
  if (tid < BM_R) {
    const size_t p = pBase + (size_t)tid;
    sValid[tid] = (p < P && (!valid || valid[p] != 0.f)) ? 1u : 0u;
  }
  __syncthreads();

  const int warp = tid >> 5, lane = tid & 31;
  const int wm = warp % WM_WARPS, wn = warp / WM_WARPS;
  const int kc = C >> 5;

  // Cooperative load coordinates for wRouterH[64, 32] via cp.async.cg (2x cp16 per thread).
  const int rB = tid >> 2;
  const int cB8 = (tid & 3) << 3;
  const half* gB0 = wRouterH + (size_t)rB * (size_t)C + cB8;
  const half* gB1 = wRouterH + (size_t)(rB + 32) * (size_t)C + cB8;
  const uint32_t smB0 = su32(sm.tc.sB[0]) + (uint32_t)(sw32(rB, cB8) * 2);
  const uint32_t smB1 = su32(sm.tc.sB[0]) + (uint32_t)(sw32(rB + 32, cB8) * 2);

  const int aRow = wm * 16 + (lane & 15), aCol = (lane >> 4) << 3;
  const int bRow = wn * (NJ * 16) + (lane & 7) + ((lane >> 4) << 3), bCol = ((lane >> 3) & 1) << 3;
  const uint32_t aOff0 = su32(sm.tc.sA) + (uint32_t)(sw32(aRow, aCol) * 2);
  const uint32_t aOff1 = su32(sm.tc.sA) + (uint32_t)(sw32(aRow, aCol + 16) * 2);
  const uint32_t bOff0 = su32(sm.tc.sB[0]) + (uint32_t)(sw32(bRow, bCol) * 2);
  const uint32_t bOff1 = su32(sm.tc.sB[0]) + (uint32_t)(sw32(bRow, bCol + 16) * 2);

  // Prefetch k = 0 of wRouterH into sB[0].
  if (kc > 0) {
    cp16(smB0, gB0, true);
    cp16(smB1, gB1, true);
  }
  cp_commit();

  float acc[2 * NJ][4] = {};
  uint32_t localMaxU = 0u;

  const int lr16 = tid >> 3;
  const int lc4 = (tid & 7) << 2;
  const int sw16Off = sw32(lr16, lc4 & ~7) + (lc4 & 4);
  const int sw32Off = sw32(rB, cB8);

#pragma unroll 1
  for (int k = 0; k < kc; ++k) {
    const uint32_t rdStageB = (k & 1) ? SB_STAGE_B : 0u;
    const uint32_t wrStageB = (k & 1) ? 0u : SB_STAGE_B;
    if (k + 1 < kc) {
      const size_t kNext = (size_t)(k + 1) * 32u;
      cp16(smB0 + wrStageB, gB0 + kNext, true);
      cp16(smB1 + wrStageB, gB1 + kNext, true);
    }
    cp_commit();

    const size_t kOff = (size_t)k * 32u;
    if constexpr (BM_R == 32) {
      const size_t p = pBase + (size_t)rB;
      float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f);
      float4 v1 = make_float4(0.f, 0.f, 0.f, 0.f);
      if (sValid[rB]) {
        const float* src = xp + p * (size_t)C + kOff + cB8;
        v0 = *reinterpret_cast<const float4*>(src);
        v1 = *reinterpret_cast<const float4*>(src + 4);
      }
      const half2 h0 = __floats2half2_rn(v0.x, v0.y);
      const half2 h1 = __floats2half2_rn(v0.z, v0.w);
      const half2 h2 = __floats2half2_rn(v1.x, v1.y);
      const half2 h3 = __floats2half2_rn(v1.z, v1.w);
      uint4 u;
      u.x = *reinterpret_cast<const uint32_t*>(&h0);
      u.y = *reinterpret_cast<const uint32_t*>(&h1);
      u.z = *reinterpret_cast<const uint32_t*>(&h2);
      u.w = *reinterpret_cast<const uint32_t*>(&h3);
      *reinterpret_cast<uint4*>(sm.tc.sA + sw32Off) = u;
      if constexpr (!OUT_I8) {
        if (p < P) {
          *reinterpret_cast<uint4*>(xph + p * (size_t)C + kOff + cB8) = u;
        }
      } else {
        const uint32_t m0 = max(max(absBitsF32(v0.x), absBitsF32(v0.y)), max(absBitsF32(v0.z), absBitsF32(v0.w)));
        const uint32_t m1 = max(max(absBitsF32(v1.x), absBitsF32(v1.y)), max(absBitsF32(v1.z), absBitsF32(v1.w)));
        localMaxU = max(localMaxU, max(m0, m1));
      }
    } else {
      const size_t p = pBase + (size_t)lr16;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      if (sValid[lr16]) {
        v = *reinterpret_cast<const float4*>(xp + p * (size_t)C + kOff + lc4);
      }
      const half2 h0 = __floats2half2_rn(v.x, v.y);
      const half2 h1 = __floats2half2_rn(v.z, v.w);
      uint2 u;
      u.x = *reinterpret_cast<const uint32_t*>(&h0);
      u.y = *reinterpret_cast<const uint32_t*>(&h1);
      *reinterpret_cast<uint2*>(sm.tc.sA + sw16Off) = u;
      if constexpr (!OUT_I8) {
        if (p < P) {
          *reinterpret_cast<uint2*>(xph + p * (size_t)C + kOff + lc4) = u;
        }
      } else {
        const uint32_t m0 = max(absBitsF32(v.x), absBitsF32(v.y));
        const uint32_t m1 = max(absBitsF32(v.z), absBitsF32(v.w));
        localMaxU = max(localMaxU, max(m0, m1));
      }
    }

    cp_wait<1>();
    __syncthreads();

    uint32_t af0[4], af1[4];
    ldsm4(af0, aOff0);
    ldsm4(af1, aOff1);
#pragma unroll
    for (int nj = 0; nj < NJ; ++nj) {
      uint32_t bf0[4], bf1[4];
      ldsm4(bf0, bOff0 + rdStageB + (uint32_t)(nj * 1024));
      ldsm4(bf1, bOff1 + rdStageB + (uint32_t)(nj * 1024));
      mmaH(acc[2 * nj],     af0, bf0[0], bf0[1]);
      mmaH(acc[2 * nj + 1], af0, bf0[2], bf0[3]);
      mmaH(acc[2 * nj],     af1, bf1[0], bf1[1]);
      mmaH(acc[2 * nj + 1], af1, bf1[2], bf1[3]);
    }
    __syncthreads();
  }
  cp_wait<0>();

  // If OUT_I8: finalize per-row scale (Rule-1 NaN/Inf propagation) and write coalesced int8 x from L1/L2-hot xp.
  if constexpr (OUT_I8) {
    if constexpr (BM_R == 32) {
      uint32_t mu = localMaxU;
      mu = max(mu, __shfl_xor_sync(0xffffffffu, mu, 2, 4));
      mu = max(mu, __shfl_xor_sync(0xffffffffu, mu, 1, 4));
      if (cB8 == 0) {
        const size_t p = pBase + (size_t)rB;
        const bool okRow = (sValid[rB] != 0u);
        const bool bad = okRow && (mu >= 0x7f800000u);
        const float mx = __uint_as_float(mu);
        const bool finitePos = okRow && (!bad) && (mu > 0x0d800000u);
        const float invS = finitePos ? __fdiv_rn(127.f, mx) : 0.f;
        const float sc = bad ? __int_as_float(0x7fc00000) : (finitePos ? (mx * (1.f / 127.f)) : 0.f);
        sInvS[rB] = invS;
        if (p < P) xScale[p] = sc;
      }
    } else {
      uint32_t mu = localMaxU;
      mu = max(mu, __shfl_xor_sync(0xffffffffu, mu, 4, 8));
      mu = max(mu, __shfl_xor_sync(0xffffffffu, mu, 2, 8));
      mu = max(mu, __shfl_xor_sync(0xffffffffu, mu, 1, 8));
      if (lc4 == 0) {
        const size_t p = pBase + (size_t)lr16;
        const bool okRow = (sValid[lr16] != 0u);
        const bool bad = okRow && (mu >= 0x7f800000u);
        const float mx = __uint_as_float(mu);
        const bool finitePos = okRow && (!bad) && (mu > 0x0d800000u);
        const float invS = finitePos ? __fdiv_rn(127.f, mx) : 0.f;
        const float sc = bad ? __int_as_float(0x7fc00000) : (finitePos ? (mx * (1.f / 127.f)) : 0.f);
        sInvS[lr16] = invS;
        if (p < P) xScale[p] = sc;
      }
    }
    __syncthreads();
    const int qRow0 = tid >> 4;
    const int qCol4 = (tid & 15) << 2;
    for (int r = qRow0; r < BM_R; r += 8) {
      const size_t p = pBase + (size_t)r;
      if (p >= P) continue;
      const float invS = sInvS[r];
      const bool nonZero = (invS != 0.f);
      const float* srcRow = xp + p * (size_t)C;
      int8_t* dstRow = xi8 + p * (size_t)C;
      for (int c = qCol4; c < C; c += 64) {
        uint32_t q4 = 0u;
        if (nonZero) {
          const float4 v = *reinterpret_cast<const float4*>(srcRow + c);
          q4 = packS8x4(v.x * invS, v.y * invS, v.z * invS, v.w * invS);
        }
        *reinterpret_cast<uint32_t*>(dstRow + c) = q4;
      }
    }
  }

  // Stage FP32 logits into sm.sLogits[BM_R][64] and run exact FP32 sigmoid + bias + top-7 selection.
  const int g = lane >> 2, tig = lane & 3;
  const int rA = wm * 16 + g, rB_out = rA + 8;
#pragma unroll
  for (int nj = 0; nj < 2 * NJ; ++nj) {
    const int col = wn * (NJ * 16) + nj * 8 + tig * 2;
    sm.sLogits[rA][col]         = acc[nj][0];
    sm.sLogits[rA][col + 1]     = acc[nj][1];
    sm.sLogits[rB_out][col]     = acc[nj][2];
    sm.sLogits[rB_out][col + 1] = acc[nj][3];
  }
  __syncthreads();

  const int sub = lane >> 3;
  const int sl = lane & 7;
  const int eBase = sl * 8;
  const unsigned subMask = 0xffu << (sub * 8);
  const float4 g0 = reinterpret_cast<const float4*>(sGb + eBase)[0];
  const float4 g1 = reinterpret_cast<const float4*>(sGb + eBase)[1];
  const float gArr[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};

  auto encKey = [](float v, int e) -> uint64_t {
    uint64_t ord = 0x100000000ull;  // NaN ranks above +Inf so non-finite scores are never dropped (lower e wins ties)
    if (v == v) {
      if (v == 0.f) v = 0.f;  // unify -0.0f and +0.0f for tie-break
      const int32_t bits = __float_as_int(v);
      const uint32_t u = (bits >= 0) ? ((uint32_t)bits | 0x80000000u) : (~(uint32_t)bits);
      ord = (uint64_t)u + 1ull;  // reserve 0ull for taken sentinel
    }
    return (ord << 6) | (uint64_t)(63 - e);
  };

#pragma unroll
  for (int pass = 0; pass < BM_R / 16; ++pass) {
    const int rLoc = pass * 16 + (tid >> 3);
    const size_t p = pBase + (size_t)rLoc;
    if (p < P) {
      if (!sValid[rLoc]) {
        if (sl < TOPK) {
          sel[p * TOPK + sl] = -1;
          wsel[p * TOPK + sl] = 0.f;
        }
      } else {
        const float* lg = &sm.sLogits[rLoc][eBase];
        const float* rb = rbias + (size_t)groups[p] * NE + eBase;
        const float4 l0 = reinterpret_cast<const float4*>(lg)[0];
        const float4 l1 = reinterpret_cast<const float4*>(lg)[1];
        const float4 r0 = reinterpret_cast<const float4*>(rb)[0];
        const float4 r1 = reinterpret_cast<const float4*>(rb)[1];
        const float lArr[8] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};
        const float rArr[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};

        float sc[8];
        uint64_t pk[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float s = 1.f / (1.f + expf(-lArr[i]));
          sc[i] = s;
          pk[i] = encKey((s + rArr[i]) + gArr[i], eBase + i);
        }

        int chosen[TOPK];
        float csc[TOPK];
#pragma unroll
        for (int k = 0; k < TOPK; ++k) {
          uint64_t best = pk[0];
#pragma unroll
          for (int i = 1; i < 8; ++i) best = (pk[i] > best) ? pk[i] : best;
#pragma unroll
          for (int off = 4; off > 0; off >>= 1) {
            const uint64_t ov = __shfl_xor_sync(subMask, best, off, 8);
            if (ov > best) best = ov;
          }
          const int win = 63 - (int)(best & 63u);
          const int owner = win >> 3;
          const int loc = win & 7;
          float wsc = 0.f;
          if (sl == owner) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              if (loc == i) {
                wsc = sc[i];
                pk[i] = 0ull;
              }
            }
          }
          wsc = __shfl_sync(subMask, wsc, (sub << 3) | owner);
          if (sl == 0) {
            chosen[k] = win;
            csc[k] = wsc;
          }
        }
        if (sl == 0) {
          for (int a = 1; a < TOPK; ++a) {
            for (int b = a; b > 0 && chosen[b - 1] > chosen[b]; --b) {
              const int ti = chosen[b]; chosen[b] = chosen[b - 1]; chosen[b - 1] = ti;
              const float tf = csc[b]; csc[b] = csc[b - 1]; csc[b - 1] = tf;
            }
          }
          float s = 0.f;
#pragma unroll
          for (int k = 0; k < TOPK; ++k) s += csc[k];
          s = fmaxf(s, 1.17549435e-38f);
#pragma unroll
          for (int k = 0; k < TOPK; ++k) {
            sel[p * TOPK + k] = chosen[k];
            wsel[p * TOPK + k] = csc[k] / s;
            atomicAdd(&sCounts[chosen[k]], 1);
          }
        }
      }
    }
  }
  __syncthreads();
  if (tid < NE && sCounts[tid]) atomicAdd(&counts[tid], sCounts[tid]);
#else
  (void)xp; (void)wRouterH; (void)groups; (void)valid; (void)rbias; (void)gbias;
  (void)sel; (void)wsel; (void)counts; (void)xph; (void)xi8; (void)xScale; (void)P; (void)C;
  __trap();
#endif
}
#else
;
#endif

// V3 FP16 Up+Gate+SiLU grouped/shared GEMM with true tile-major grid dim3(nTiles, tiles):
// blockIdx.x = nTile varies fastest so sibling N-tiles share the same gathered A rows in L2 simultaneously,
// while blockIdx.y = tile keeps expert weights W1[e]/W2[e] L2-resident across consecutive tiles of expert e.
template <int BM, int BN, int ST, bool SHARED>
__global__ void __launch_bounds__((BM == 128) ? 256 : ((BM == 16 && BN == 32) ? 64 : 128),
                                  (BM == 64 && BN == 64) ? 4 : 2)
groupedUp80V3K(const half* __restrict__ A, const int* __restrict__ slotPos,
               const half* __restrict__ W1, const half* __restrict__ W2, long long wStride,
               int N, int C, const int* __restrict__ tileExpert, const int* __restrict__ nTiles,
               size_t sharedP, half* __restrict__ Hb) 
#if LF_OFOLD_OWN(9)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int NTHR = (BM == 128) ? 256 : ((BM == 16 && BN == 32) ? 64 : 128);
  constexpr int WM_WARPS = (BM == 128) ? 4 : ((BM == 64 || (BM == 32 && BN == 32)) ? 2 : 1);
  constexpr int WN_WARPS = (NTHR / 32) / WM_WARPS;
  constexpr int MI = (BM / WM_WARPS) / 16;
  constexpr int NJ = (BN / WN_WARPS) / 16;
  constexpr int R_STEP = NTHR >> 2;
  constexpr int PA = BM / R_STEP;
  constexpr int PB = BN / R_STEP;
  constexpr int BK = 32;
  constexpr uint32_t SA_B = (uint32_t)(BM * BK * 2);
  constexpr uint32_t SB_B = (uint32_t)(BN * BK * 2);
  constexpr uint32_t STAGE_B = SA_B + 2u * SB_B;
  constexpr uint32_t RING_B = (uint32_t)ST * STAGE_B;

  const int n0 = (int)blockIdx.x * BN;
  const int tile = (int)blockIdx.y;
  if constexpr (!SHARED) {
    if (tile >= *nTiles) return;
  } else {
    if ((size_t)tile * (size_t)BM >= sharedP) return;
  }
  const int e = SHARED ? 0 : tileExpert[tile];
  const half* w1 = W1 + (long long)e * wStride;
  const half* w2 = W2 + (long long)e * wStride;

  extern __shared__ __align__(16) uint8_t dynSmem[];
  __shared__ __align__(16) half staticSmem[(BM == 128) ? 16 : (ST * (BM + 2 * BN) * BK)];
  half* stagePtr = (BM == 128) ? reinterpret_cast<half*>(dynSmem) : staticSmem;
  __shared__ int rows[BM];

  const int tid = threadIdx.x;
  if (tid < BM) {
    const size_t s = (size_t)tile * (size_t)BM + (size_t)tid;
    if constexpr (SHARED) rows[tid] = (s < sharedP) ? (int)s : -1;
    else rows[tid] = slotPos[s];
  }
  __syncthreads();

  const int warp = tid >> 5, lane = tid & 31;
  const int wm = warp % WM_WARPS, wn = warp / WM_WARPS;
  const int kc = C >> 5;
  const uint32_t smBase = su32(stagePtr);
  const int c8 = (tid & 3) << 3, r0 = tid >> 2;
  const uint32_t dA0 = smBase + (uint32_t)(sw32(r0, c8) * 2);
  const uint32_t dB10 = smBase + SA_B + (uint32_t)(sw32(r0, c8) * 2);
  const uint32_t dB20 = smBase + SA_B + SB_B + (uint32_t)(sw32(r0, c8) * 2);

  const half* gA[PA];
  bool okA[PA];
#pragma unroll
  for (int p = 0; p < PA; ++p) {
    const int r = rows[r0 + p * R_STEP];
    okA[p] = (r >= 0);
    gA[p] = A + (size_t)(okA[p] ? r : 0) * (size_t)C + c8;
  }
  const half* gB1[PB];
  const half* gB2[PB];
  bool okB[PB];
#pragma unroll
  for (int p = 0; p < PB; ++p) {
    const int n = n0 + r0 + p * R_STEP;
    okB[p] = (n < N);
    const size_t off = (size_t)(okB[p] ? n : 0) * (size_t)C + c8;
    gB1[p] = w1 + off;
    gB2[p] = w2 + off;
  }

  const int aRow0 = wm * (MI * 16) + (lane & 15), aCol = (lane >> 4) << 3;
  const int bRow0 = wn * (NJ * 16) + (lane & 7) + ((lane >> 4) << 3), bCol = ((lane >> 3) & 1) << 3;
  const uint32_t aOff0 = smBase + (uint32_t)(sw32(aRow0, aCol) * 2);
  const uint32_t aOff1 = smBase + (uint32_t)(sw32(aRow0, aCol + 16) * 2);
  const uint32_t b1Off0 = smBase + SA_B + (uint32_t)(sw32(bRow0, bCol) * 2);
  const uint32_t b1Off1 = smBase + SA_B + (uint32_t)(sw32(bRow0, bCol + 16) * 2);
  const uint32_t b2Off0 = b1Off0 + SB_B;
  const uint32_t b2Off1 = b1Off1 + SB_B;

  auto nextOff = [](uint32_t o) -> uint32_t {
    o += STAGE_B;
    return (o == RING_B) ? 0u : o;
  };
  auto issue = [&](uint32_t stByte, int k) {
    const size_t kOff = (size_t)k * 32u;
#pragma unroll
    for (int p = 0; p < PA; ++p)
      cp16(dA0 + stByte + (uint32_t)(p * R_STEP * 64), gA[p] + kOff, okA[p]);
#pragma unroll
    for (int p = 0; p < PB; ++p) {
      cp16(dB10 + stByte + (uint32_t)(p * R_STEP * 64), gB1[p] + kOff, okB[p]);
      cp16(dB20 + stByte + (uint32_t)(p * R_STEP * 64), gB2[p] + kOff, okB[p]);
    }
  };

  float c1[MI][2 * NJ][4] = {};
  float c2[MI][2 * NJ][4] = {};

  uint32_t wrOff = 0u, rdOff = 0u;
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) {
    if (s < kc) { issue(wrOff, s); wrOff = nextOff(wrOff); }
    cp_commit();
  }

  auto step16 = [&](uint32_t aBase, uint32_t b1Base, uint32_t b2Base) {
    uint32_t af[MI][4];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) ldsm4(af[mi], aBase + (uint32_t)(mi * 1024));
#pragma unroll
    for (int nj = 0; nj < NJ; ++nj) {
      uint32_t bf[4];
      ldsm4(bf, b1Base + (uint32_t)(nj * 1024));
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        mmaH(c1[mi][2 * nj],     af[mi], bf[0], bf[1]);
        mmaH(c1[mi][2 * nj + 1], af[mi], bf[2], bf[3]);
      }
      ldsm4(bf, b2Base + (uint32_t)(nj * 1024));
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        mmaH(c2[mi][2 * nj],     af[mi], bf[0], bf[1]);
        mmaH(c2[mi][2 * nj + 1], af[mi], bf[2], bf[3]);
      }
    }
  };

#pragma unroll 1
  for (int k = 0; k < kc; ++k) {
    cp_wait<ST - 2>();
    __syncthreads();
    if (k + ST - 1 < kc) { issue(wrOff, k + ST - 1); wrOff = nextOff(wrOff); }
    cp_commit();
    step16(aOff0 + rdOff, b1Off0 + rdOff, b2Off0 + rdOff);
    step16(aOff1 + rdOff, b1Off1 + rdOff, b2Off1 + rdOff);
    rdOff = nextOff(rdOff);
  }
  cp_wait<0>();
  __syncthreads();

  const int g = lane >> 2, tig = lane & 3;
#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
    const int rA = wm * (MI * 16) + mi * 16 + g;
    const int rB = rA + 8;
#pragma unroll
    for (int nj = 0; nj < 2 * NJ; ++nj) {
      const int col = wn * (NJ * 16) + nj * 8 + tig * 2;
      float v0 = c1[mi][nj][0], v1 = c1[mi][nj][1];
      float v2 = c1[mi][nj][2], v3 = c1[mi][nj][3];
      v0 = (v0 / (1.f + expf(-v0))) * c2[mi][nj][0];
      v1 = (v1 / (1.f + expf(-v1))) * c2[mi][nj][1];
      v2 = (v2 / (1.f + expf(-v2))) * c2[mi][nj][2];
      v3 = (v3 / (1.f + expf(-v3))) * c2[mi][nj][3];
      *reinterpret_cast<half2*>(&stagePtr[rA * BN + col]) = __floats2half2_rn(v0, v1);
      *reinterpret_cast<half2*>(&stagePtr[rB * BN + col]) = __floats2half2_rn(v2, v3);
    }
  }
  __syncthreads();

  constexpr int VPR = BN / 8;
  constexpr int TOT_V = BM * VPR;
  for (int q = tid; q < TOT_V; q += NTHR) {
    const int r = q / VPR;
    const int c = (q % VPR) * 8;
    if (rows[r] >= 0 && n0 + c < N) {
      *reinterpret_cast<uint4*>(Hb + ((size_t)tile * (size_t)BM + (size_t)r) * (size_t)N + n0 + c) =
          *reinterpret_cast<const uint4*>(&stagePtr[r * BN + c]);
    }
  }
#else
  (void)A; (void)slotPos; (void)W1; (void)W2; (void)wStride; (void)N; (void)C;
  (void)tileExpert; (void)nTiles; (void)sharedP; (void)Hb;
  __trap();
#endif
}
#else
;
#endif

// V3 FP16 Down-projection writing unweighted private slots Yb[slot, 0..N-1] (deterministic combine80K):
//   - TILE_X=false: dim3(nDn, tiles) for BM=128 & Hd>=256 (large Hb > L2 -> sibling N-tiles share Hb in L2).
//   - TILE_X=true:  dim3(tiles, nDn) for Atom/TokRef/BM<=64 (small Hb fits L2 -> tile-major maximizes W3[e] L2 reuse).
template <int BM, int BN, int ST, bool TILE_X>
__global__ void __launch_bounds__((BM == 128) ? 256 : 128, (BM == 64 && BN == 128) ? 4 : 2)
groupedDown80V3K(const half* __restrict__ Hb, const int* __restrict__ slotPos,
                 const half* __restrict__ W3, long long wStride, int N, int K,
                 const int* __restrict__ tileExpert, const int* __restrict__ nTiles, float* __restrict__ out) 
#if LF_OFOLD_OWN(9)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int NTHR = (BM == 128) ? 256 : 128;
  constexpr int NWARP = NTHR >> 5;
  constexpr int WM_WARPS = (BM == 128) ? 4 : ((BM == 64) ? 2 : 1);
  constexpr int WN_WARPS = NWARP / WM_WARPS;
  constexpr int MI = (BM / WM_WARPS) / 16;
  constexpr int NJ = (BN / WN_WARPS) / 16;
  constexpr int R_STEP = NTHR >> 2;
  constexpr int PB = BN / R_STEP;
  constexpr int BK = 32;
  constexpr uint32_t SA_B = (uint32_t)(BM * BK * 2);
  constexpr uint32_t SB_B = (uint32_t)(BN * BK * 2);
  constexpr uint32_t STAGE_B = SA_B + SB_B;
  constexpr uint32_t RING_B = (uint32_t)ST * STAGE_B;
  constexpr int EPI_ROWS = WM_WARPS * 16;
  constexpr int EPI_LD = BN + 4;

  const int tile = TILE_X ? (int)blockIdx.x : (int)blockIdx.y;
  const int n0 = (TILE_X ? (int)blockIdx.y : (int)blockIdx.x) * BN;
  if (tile >= *nTiles) return;
  const int e = tileExpert[tile];
  const half* w3 = W3 + (long long)e * wStride;

  extern __shared__ __align__(16) uint8_t dynSmem[];
  __shared__ __align__(16) half staticSmem[(BM == 128) ? 16 : (ST * (BM + BN) * BK)];
  half* stagePtr = (BM == 128) ? reinterpret_cast<half*>(dynSmem) : staticSmem;
  float* epiPtr = reinterpret_cast<float*>(stagePtr);
  __shared__ int rows[BM];

  const int tid = threadIdx.x;
  if (tid < BM) {
    const size_t s = (size_t)tile * (size_t)BM + (size_t)tid;
    rows[tid] = slotPos[s];
  }
  __syncthreads();

  const int warp = tid >> 5, lane = tid & 31;
  const int wm = warp % WM_WARPS, wn = warp / WM_WARPS;
  const int kc = K >> 5;
  const uint32_t smBase = su32(stagePtr);
  const int c8 = (tid & 3) << 3, r0 = tid >> 2;
  const uint32_t dA0 = smBase + (uint32_t)(sw32(r0, c8) * 2);
  const uint32_t dB0 = smBase + SA_B + (uint32_t)(sw32(r0, c8) * 2);

  constexpr int PA = (BM >= R_STEP) ? (BM / R_STEP) : 1;
  const half* gA[PA];
  bool okA[PA];
  if constexpr (BM >= R_STEP) {
#pragma unroll
    for (int p = 0; p < PA; ++p) {
      const int lr = r0 + p * R_STEP;
      okA[p] = (rows[lr] >= 0);
      gA[p] = Hb + ((size_t)tile * (size_t)BM + (size_t)lr) * (size_t)K + c8;
    }
  } else {
    okA[0] = (r0 < BM) && (rows[r0] >= 0);
    gA[0] = Hb + ((size_t)tile * (size_t)BM + (size_t)(r0 < BM ? r0 : 0)) * (size_t)K + c8;
  }

  const half* gB[PB];
  bool okB[PB];
#pragma unroll
  for (int p = 0; p < PB; ++p) {
    const int n = n0 + r0 + p * R_STEP;
    okB[p] = (n < N);
    gB[p] = w3 + (size_t)(okB[p] ? n : 0) * (size_t)K + c8;
  }

  const int aRow0 = wm * (MI * 16) + (lane & 15), aCol = (lane >> 4) << 3;
  const int bRow0 = wn * (NJ * 16) + (lane & 7) + ((lane >> 4) << 3), bCol = ((lane >> 3) & 1) << 3;
  const uint32_t aOff0 = smBase + (uint32_t)(sw32(aRow0, aCol) * 2);
  const uint32_t aOff1 = smBase + (uint32_t)(sw32(aRow0, aCol + 16) * 2);
  const uint32_t bOff0 = smBase + SA_B + (uint32_t)(sw32(bRow0, bCol) * 2);
  const uint32_t bOff1 = smBase + SA_B + (uint32_t)(sw32(bRow0, bCol + 16) * 2);

  auto nextOff = [](uint32_t o) -> uint32_t {
    o += STAGE_B;
    return (o == RING_B) ? 0u : o;
  };
  auto issue = [&](uint32_t stByte, int k) {
    const size_t kOff = (size_t)k * 32u;
    if constexpr (BM >= R_STEP) {
#pragma unroll
      for (int p = 0; p < PA; ++p)
        cp16(dA0 + stByte + (uint32_t)(p * R_STEP * 64), gA[p] + kOff, okA[p]);
    } else {
      if (r0 < BM) cp16(dA0 + stByte, gA[0] + kOff, okA[0]);
    }
#pragma unroll
    for (int p = 0; p < PB; ++p)
      cp16(dB0 + stByte + (uint32_t)(p * R_STEP * 64), gB[p] + kOff, okB[p]);
  };

  float acc[MI][2 * NJ][4] = {};

  uint32_t wrOff = 0u, rdOff = 0u;
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) {
    if (s < kc) { issue(wrOff, s); wrOff = nextOff(wrOff); }
    cp_commit();
  }

  auto step16 = [&](uint32_t aBase, uint32_t bBase) {
    uint32_t af[MI][4];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) ldsm4(af[mi], aBase + (uint32_t)(mi * 1024));
#pragma unroll
    for (int nj = 0; nj < NJ; ++nj) {
      uint32_t bf[4];
      ldsm4(bf, bBase + (uint32_t)(nj * 1024));
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        mmaH(acc[mi][2 * nj],     af[mi], bf[0], bf[1]);
        mmaH(acc[mi][2 * nj + 1], af[mi], bf[2], bf[3]);
      }
    }
  };

#pragma unroll 1
  for (int k = 0; k < kc; ++k) {
    cp_wait<ST - 2>();
    __syncthreads();
    if (k + ST - 1 < kc) { issue(wrOff, k + ST - 1); wrOff = nextOff(wrOff); }
    cp_commit();
    step16(aOff0 + rdOff, bOff0 + rdOff);
    step16(aOff1 + rdOff, bOff1 + rdOff);
    rdOff = nextOff(rdOff);
  }
  cp_wait<0>();
  __syncthreads();

  const int g = lane >> 2, tig = lane & 3;
  const bool fullN = (n0 + BN <= N);
#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
    const int rA = wm * 16 + g;
    const int rB = rA + 8;
#pragma unroll
    for (int nj = 0; nj < 2 * NJ; ++nj) {
      const int col = wn * (NJ * 16) + nj * 8 + tig * 2;
      epiPtr[rA * EPI_LD + col]     = acc[mi][nj][0];
      epiPtr[rA * EPI_LD + col + 1] = acc[mi][nj][1];
      epiPtr[rB * EPI_LD + col]     = acc[mi][nj][2];
      epiPtr[rB * EPI_LD + col + 1] = acc[mi][nj][3];
    }
    __syncthreads();
    for (int rl = warp; rl < EPI_ROWS; rl += NWARP) {
      const int gr = (rl >> 4) * (MI * 16) + mi * 16 + (rl & 15);
      if (rows[gr] < 0) continue;
      const size_t s = (size_t)tile * (size_t)BM + (size_t)gr;
      float* dstRow = out + s * (size_t)N + n0;
      if constexpr (BN == 128) {
        if (fullN || n0 + lane * 4 < N) {
          *reinterpret_cast<float4*>(dstRow + lane * 4) =
              *reinterpret_cast<const float4*>(&epiPtr[rl * EPI_LD + lane * 4]);
        }
      } else {
        if (fullN || n0 + lane * 2 < N) {
          *reinterpret_cast<float2*>(dstRow + lane * 2) =
              *reinterpret_cast<const float2*>(&epiPtr[rl * EPI_LD + lane * 2]);
        }
      }
    }
    if (mi + 1 < MI) __syncthreads();
  }
#else
  (void)Hb; (void)slotPos; (void)W3; (void)wStride; (void)N; (void)K;
  (void)tileExpert; (void)nTiles; (void)out;
  __trap();
#endif
}
#else
;
#endif

#if LF_OFOLD_MOE80_I8_V2
// Native sm_80 INT8 IMMA (m16n8k32) V2 Up+Gate+SiLU + fused per-BN-group INT8 quantization:
//   - True tile-major grid dim3(nUp, tiles): blockIdx.x = nTile varies fastest -> 4x L2 reuse of gathered A!
//   - Group-major hbScale[nTile * hbStride + slot]: coalesced writes + writes 0.f on padded rows so Down is branchless!
//   - Hoisted w1s/w2s loads outside mi loop + ^ 32 offset folding (saves live regs).
template <int BM, int BN, int ST, bool SHARED>
__global__ void __launch_bounds__((BM == 128) ? 256 : ((BM == 16) ? 64 : 128),
                                  (BM == 64 && BN == 64) ? 4 : 2)
groupedUp80I8V2K(const int8_t* __restrict__ A, const float* __restrict__ xScale, const int* __restrict__ slotPos,
                 const int8_t* __restrict__ W1, const float* __restrict__ W1s,
                 const int8_t* __restrict__ W2, const float* __restrict__ W2s,
                 long long wStride, int N, int C,
                 const int* __restrict__ tileExpert, const int* __restrict__ nTiles, size_t sharedP,
                 int8_t* __restrict__ Hb, float* __restrict__ hbScale, size_t hbStride) 
#if LF_OFOLD_OWN(9)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int NTHR = (BM == 128) ? 256 : ((BM == 16) ? 64 : 128);
  constexpr int NWARP = NTHR >> 5;
  constexpr int WM_WARPS = (BM == 128) ? 4 : ((BM == 16) ? 1 : 2);
  constexpr int WN_WARPS = NWARP / WM_WARPS;
  constexpr int MI = (BM / WM_WARPS) / 16;
  constexpr int NJ = (BN / WN_WARPS) / 16;
  constexpr int R_STEP = NTHR >> 2;
  constexpr int PA = BM / R_STEP;
  constexpr int PB = BN / R_STEP;
  constexpr int BK = 64;
  constexpr uint32_t SA_B = (uint32_t)(BM * BK);
  constexpr uint32_t SB_B = (uint32_t)(BN * BK);
  constexpr uint32_t STAGE_B = SA_B + 2u * SB_B;
  constexpr uint32_t RING_B = (uint32_t)ST * STAGE_B;
  constexpr int EPI_LD = BN + 4;

  const int nTile = (int)blockIdx.x;
  const int tile = (int)blockIdx.y;
  const int n0 = nTile * BN;
  if constexpr (!SHARED) {
    if (tile >= *nTiles) return;
  } else {
    if ((size_t)tile * (size_t)BM >= sharedP) return;
  }
  const int e = SHARED ? 0 : tileExpert[tile];
  const int8_t* w1 = W1 + (long long)e * wStride;
  const int8_t* w2 = W2 + (long long)e * wStride;
  const float* w1s = W1s + (long long)e * (long long)N;
  const float* w2s = W2s + (long long)e * (long long)N;

  extern __shared__ __align__(16) uint8_t dynSmem[];
  __shared__ __align__(16) int8_t staticSmem[(BM == 128) ? 16 : (ST * (BM + 2 * BN) * BK)];
  int8_t* stagePtr = (BM == 128) ? reinterpret_cast<int8_t*>(dynSmem) : staticSmem;
  float* epiPtr = reinterpret_cast<float*>(stagePtr);
  __shared__ int rows[BM];
  __shared__ float sRowScale[BM];

  const int tid = threadIdx.x;
  if (tid < BM) {
    const size_t s = (size_t)tile * (size_t)BM + (size_t)tid;
    const int r = SHARED ? ((s < sharedP) ? (int)s : -1) : slotPos[s];
    rows[tid] = r;
    sRowScale[tid] = (r >= 0) ? xScale[r] : 0.f;
  }
  __syncthreads();

  const int warp = tid >> 5, lane = tid & 31;
  const int wm = warp % WM_WARPS, wn = warp / WM_WARPS;
  const int kc = C >> 6;
  const uint32_t smBase = su32(stagePtr);
  const int c16 = (tid & 3) << 4, r0 = tid >> 2;
  const uint32_t dA0 = smBase + (uint32_t)sw64B(r0, c16);
  const uint32_t dB10 = smBase + SA_B + (uint32_t)sw64B(r0, c16);
  const uint32_t dB20 = smBase + SA_B + SB_B + (uint32_t)sw64B(r0, c16);

  const int8_t* gA[PA];
  bool okA[PA];
#pragma unroll
  for (int p = 0; p < PA; ++p) {
    const int r = rows[r0 + p * R_STEP];
    okA[p] = (r >= 0);
    gA[p] = A + (size_t)(okA[p] ? r : 0) * (size_t)C + c16;
  }
  const int8_t* gB1[PB];
  const int8_t* gB2[PB];
  bool okB[PB];
#pragma unroll
  for (int p = 0; p < PB; ++p) {
    const int n = n0 + r0 + p * R_STEP;
    okB[p] = (n < N);
    const size_t off = (size_t)(okB[p] ? n : 0) * (size_t)C + c16;
    gB1[p] = w1 + off;
    gB2[p] = w2 + off;
  }

  const int aRow0 = wm * (MI * 16) + (lane & 15), aCol = (lane >> 4) << 4;
  const int bRow0 = wn * (NJ * 16) + (lane & 7) + ((lane >> 4) << 3), bCol = ((lane >> 3) & 1) << 4;
  const uint32_t aOff0 = smBase + (uint32_t)sw64B(aRow0, aCol);
  const uint32_t b1Off0 = smBase + SA_B + (uint32_t)sw64B(bRow0, bCol);
  const uint32_t b2Off0 = b1Off0 + SB_B;

  auto nextOff = [](uint32_t o) -> uint32_t {
    o += STAGE_B;
    return (o == RING_B) ? 0u : o;
  };
  auto issue = [&](uint32_t stByte, int k) {
    const size_t kOff = (size_t)k * 64u;
#pragma unroll
    for (int p = 0; p < PA; ++p)
      cp16(dA0 + stByte + (uint32_t)(p * R_STEP * 64), gA[p] + kOff, okA[p]);
#pragma unroll
    for (int p = 0; p < PB; ++p) {
      cp16(dB10 + stByte + (uint32_t)(p * R_STEP * 64), gB1[p] + kOff, okB[p]);
      cp16(dB20 + stByte + (uint32_t)(p * R_STEP * 64), gB2[p] + kOff, okB[p]);
    }
  };

  int c1[MI][2 * NJ][4] = {};
  int c2[MI][2 * NJ][4] = {};

  uint32_t wrOff = 0u, rdOff = 0u;
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) {
    if (s < kc) { issue(wrOff, s); wrOff = nextOff(wrOff); }
    cp_commit();
  }

  auto step32 = [&](uint32_t aBase, uint32_t b1Base, uint32_t b2Base) {
    uint32_t af[MI][4];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) ldsm4(af[mi], aBase + (uint32_t)(mi * 1024));
#pragma unroll
    for (int nj = 0; nj < NJ; ++nj) {
      uint32_t bf[4];
      ldsm4(bf, b1Base + (uint32_t)(nj * 1024));
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        mmaS8(c1[mi][2 * nj],     af[mi], bf[0], bf[1]);
        mmaS8(c1[mi][2 * nj + 1], af[mi], bf[2], bf[3]);
      }
      ldsm4(bf, b2Base + (uint32_t)(nj * 1024));
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        mmaS8(c2[mi][2 * nj],     af[mi], bf[0], bf[1]);
        mmaS8(c2[mi][2 * nj + 1], af[mi], bf[2], bf[3]);
      }
    }
  };

#pragma unroll 1
  for (int k = 0; k < kc; ++k) {
    cp_wait<ST - 2>();
    __syncthreads();
    if (k + ST - 1 < kc) { issue(wrOff, k + ST - 1); wrOff = nextOff(wrOff); }
    cp_commit();
    const uint32_t a0 = aOff0 + rdOff, b10 = b1Off0 + rdOff, b20 = b2Off0 + rdOff;
    step32(a0, b10, b20);
    step32(a0 ^ 32u, b10 ^ 32u, b20 ^ 32u);
    rdOff = nextOff(rdOff);
  }
  cp_wait<0>();
  __syncthreads();

  // Epilogue Phase 1: hoisted w1s/w2s loads + dequant + SwiGLU into bank-conflict-free SMEM epiPtr[BM][BN + 4].
  const int g = lane >> 2, tig = lane & 3;
  float s10Arr[2 * NJ], s11Arr[2 * NJ], s20Arr[2 * NJ], s21Arr[2 * NJ];
#pragma unroll
  for (int nj = 0; nj < 2 * NJ; ++nj) {
    const int gn = n0 + wn * (NJ * 16) + nj * 8 + tig * 2;
    s10Arr[nj] = (gn < N) ? __ldg(w1s + gn) : 0.f;
    s11Arr[nj] = (gn + 1 < N) ? __ldg(w1s + gn + 1) : 0.f;
    s20Arr[nj] = (gn < N) ? __ldg(w2s + gn) : 0.f;
    s21Arr[nj] = (gn + 1 < N) ? __ldg(w2s + gn + 1) : 0.f;
  }
#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
    const int rA = wm * (MI * 16) + mi * 16 + g;
    const int rB = rA + 8;
    const float xsA = sRowScale[rA];
    const float xsB = sRowScale[rB];
#pragma unroll
    for (int nj = 0; nj < 2 * NJ; ++nj) {
      const int col = wn * (NJ * 16) + nj * 8 + tig * 2;
      const float g0 = (float)c1[mi][nj][0] * (xsA * s10Arr[nj]);
      const float g1 = (float)c1[mi][nj][1] * (xsA * s11Arr[nj]);
      const float g2 = (float)c1[mi][nj][2] * (xsB * s10Arr[nj]);
      const float g3 = (float)c1[mi][nj][3] * (xsB * s11Arr[nj]);
      const float u0 = (float)c2[mi][nj][0] * (xsA * s20Arr[nj]);
      const float u1 = (float)c2[mi][nj][1] * (xsA * s21Arr[nj]);
      const float u2 = (float)c2[mi][nj][2] * (xsB * s20Arr[nj]);
      const float u3 = (float)c2[mi][nj][3] * (xsB * s21Arr[nj]);

      epiPtr[rA * EPI_LD + col]     = (g0 / (1.f + expf(-g0))) * u0;
      epiPtr[rA * EPI_LD + col + 1] = (g1 / (1.f + expf(-g1))) * u1;
      epiPtr[rB * EPI_LD + col]     = (g2 / (1.f + expf(-g2))) * u2;
      epiPtr[rB * EPI_LD + col + 1] = (g3 / (1.f + expf(-g3))) * u3;
    }
  }
  __syncthreads();

  // Epilogue Phase 2: dynamic per-BN-group INT8 quantization + coalesced group-major hbScale write.
  constexpr int GRP_THR = BN / 4;
  constexpr int ROWS_PER_STEP = NTHR / GRP_THR;
  const int sl = lane & (GRP_THR - 1);
  const int subInWarp = lane / GRP_THR;
  const unsigned subMask = (GRP_THR == 16) ? (0xffffu << (subInWarp * 16)) : (0xffu << (subInWarp * 8));
  float* hbScaleGrp = hbScale + (size_t)nTile * hbStride;

  for (int r = tid / GRP_THR; r < BM; r += ROWS_PER_STEP) {
    const size_t slot = (size_t)tile * (size_t)BM + (size_t)r;
    if (rows[r] < 0) {
      if (sl == 0 && slot < hbStride) hbScaleGrp[slot] = 0.f;
      continue;
    }
    const float4 v = *reinterpret_cast<const float4*>(&epiPtr[r * EPI_LD + sl * 4]);
    uint32_t mu = max(max(absBitsF32(v.x), absBitsF32(v.y)), max(absBitsF32(v.z), absBitsF32(v.w)));
#pragma unroll
    for (int o = GRP_THR >> 1; o > 0; o >>= 1) {
      mu = max(mu, __shfl_xor_sync(subMask, mu, o, GRP_THR));
    }
    const bool bad = (mu >= 0x7f800000u);
    const float mx = __uint_as_float(mu);
    const bool finitePos = (!bad) && (mu > 0x0d800000u);
    const float invS = finitePos ? __fdiv_rn(127.f, mx) : 0.f;
    const float sc = bad ? __int_as_float(0x7fc00000) : (finitePos ? (mx * (1.f / 127.f)) : 0.f);
    if (n0 + sl * 4 < N) {
      const uint32_t q4 = finitePos ? packS8x4(v.x * invS, v.y * invS, v.z * invS, v.w * invS) : 0u;
      *reinterpret_cast<uint32_t*>(Hb + slot * (size_t)N + (size_t)(n0 + sl * 4)) = q4;
    }
    if (sl == 0) hbScaleGrp[slot] = sc;
  }
#else
  (void)A; (void)xScale; (void)slotPos; (void)W1; (void)W1s; (void)W2; (void)W2s;
  (void)wStride; (void)N; (void)C; (void)tileExpert; (void)nTiles; (void)sharedP;
  (void)Hb; (void)hbScale; (void)hbStride;
  __trap();
#endif
}
#else
;
#endif

// High-Throughput BN=128 Native sm_80 INT8 IMMA (m16n8k32) Down-projection V2:
//   - Upgrades BM=128 to BN=128 (256 threads = 4x2 warps, BK=64, ST=3, 48 KB dyn SMEM + 1 KB static -> 2 CTAs/SM on sm_80/sm_86!):
//     cuts Hb_i8 reads 2x, halves CTA launches!
//   - Adaptive grid order (TILE_X):
//       * TILE_X=false: dim3(nDn, tiles) for BM=128 & Hd>=256 or SHARED (large Hb -> sibling N-tiles share Hb_i8 in L2).
//       * TILE_X=true:  dim3(tiles, nDn) for Atom/TokRef/BM<=64 (small Hb fits L2 -> tile-major maximizes W3[e] L2 reuse).
//   - Zero-I2F fi64Fast (0x4B400000u + n) dequant + hoisted w3s loads + branchless group-major hbScale + float4 STG.128 / float2 STG.64 direct slot stores!
template <int BM, int BN, int ST, int GRP, bool SHARED, bool TILE_X>
__global__ void __launch_bounds__((BM == 128 || (BM == 64 && BN == 128)) ? 256 : 128, 2)
groupedDown80I8V2K(const int8_t* __restrict__ Hb, const float* __restrict__ hbScale, size_t hbStride,
                   const int* __restrict__ slotPos,
                   const int8_t* __restrict__ W3, const float* __restrict__ W3s,
                   long long wStride, int N, int K,
                   const int* __restrict__ tileExpert, const int* __restrict__ nTiles,
                   size_t sharedP, const float* __restrict__ valid, float* __restrict__ out) 
#if LF_OFOLD_OWN(9)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int NTHR = (BM == 128 || (BM == 64 && BN == 128)) ? 256 : 128;
  constexpr int NWARP = NTHR >> 5;
  constexpr int WM_WARPS = (BM == 128) ? 4 : ((BM == 64) ? 2 : 1);
  constexpr int WN_WARPS = NWARP / WM_WARPS;
  constexpr int MI = (BM / WM_WARPS) / 16;
  constexpr int NJ = (BN / WN_WARPS) / 16;
  constexpr int R_STEP = NTHR >> 2;
  constexpr int PB = BN / R_STEP;
  constexpr int BK = 64;
  constexpr uint32_t SA_B = (uint32_t)(BM * BK);
  constexpr uint32_t SB_B = (uint32_t)(BN * BK);
  constexpr uint32_t STAGE_B = SA_B + SB_B;
  constexpr uint32_t RING_B = (uint32_t)ST * STAGE_B;
  constexpr int EPI_ROWS = WM_WARPS * 16;
  constexpr int EPI_LD = BN + 4;
  constexpr bool USE_DYN = (BM == 128 && BN == 128);

  const int tile = TILE_X ? (int)blockIdx.x : (int)blockIdx.y;
  const int n0 = (TILE_X ? (int)blockIdx.y : (int)blockIdx.x) * BN;
  if constexpr (!SHARED) {
    if (tile >= *nTiles) return;
  } else {
    if ((size_t)tile * (size_t)BM >= sharedP) return;
  }
  const int e = SHARED ? 0 : tileExpert[tile];
  const int8_t* w3 = W3 + (long long)e * wStride;
  const float* w3s = W3s + (long long)e * (long long)N;

  extern __shared__ __align__(16) uint8_t dynSmem[];
  __shared__ __align__(16) int8_t staticSmem[USE_DYN ? 16 : (ST * (BM + BN) * BK)];
  int8_t* stagePtr = USE_DYN ? reinterpret_cast<int8_t*>(dynSmem) : staticSmem;
  float* epiPtr = reinterpret_cast<float*>(stagePtr);
  __shared__ int rows[BM];
  __shared__ float wts[SHARED ? BM : 1];

  const int tid = threadIdx.x;
  if (tid < BM) {
    const size_t s = (size_t)tile * (size_t)BM + (size_t)tid;
    if constexpr (SHARED) {
      const bool okS = (s < sharedP);
      rows[tid] = okS ? (int)s : -1;
      wts[tid] = (okS && (!valid || valid[s] != 0.f)) ? 1.f : 0.f;
    } else {
      rows[tid] = slotPos[s];
    }
  }
  __syncthreads();

  const int kc = (K + 63) >> 6;
  const int numGroups = (K + GRP - 1) / GRP;
  const uint32_t smBase = su32(stagePtr);
  const int r0 = tid >> 2, c16 = (tid & 3) << 4;
  const uint32_t dA0 = smBase + (uint32_t)sw64B(r0, c16);

  constexpr int PA = (BM >= R_STEP) ? (BM / R_STEP) : 1;
  uint32_t okMask = 0u;
  if constexpr (BM >= R_STEP) {
#pragma unroll
    for (int p = 0; p < PA; ++p) {
      if (rows[r0 + p * R_STEP] >= 0) okMask |= (1u << p);
    }
  } else {
    if (r0 < BM && rows[r0] >= 0) okMask = 1u;
  }
#pragma unroll
  for (int p = 0; p < PB; ++p) {
    if (n0 + r0 + p * R_STEP < N) okMask |= (1u << (8 + p));
  }
  const int8_t* hbTilePtr = Hb + (size_t)tile * (size_t)BM * (size_t)K;
  const int aThrOff = (r0 < BM ? r0 : 0) * K + c16;
  const int bThrOff = ((n0 + r0 < N) ? (n0 + r0) : 0) * K + c16;
  const int stepOff = R_STEP * K;

  auto nextOff = [](uint32_t o) -> uint32_t {
    o += STAGE_B;
    return (o == RING_B) ? 0u : o;
  };
  auto issue = [&](uint32_t stByte, int k) {
    const int kOff = k * 64;
    const bool kIn = (GRP == 64) ? true : (kOff + c16 < K);
    if constexpr (BM >= R_STEP) {
#pragma unroll
      for (int p = 0; p < PA; ++p) {
        const bool ok = (((okMask >> p) & 1u) != 0u) && kIn;
        cp16(dA0 + stByte + (uint32_t)(p * R_STEP * 64), hbTilePtr + (size_t)(aThrOff + p * stepOff + kOff), ok);
      }
    } else {
      if (r0 < BM) cp16(dA0 + stByte, hbTilePtr + (size_t)(aThrOff + kOff), ((okMask & 1u) != 0u) && kIn);
    }
#pragma unroll
    for (int p = 0; p < PB; ++p) {
      const bool ok = (((okMask >> (8 + p)) & 1u) != 0u) && kIn;
      const int offB = ok ? (bThrOff + p * stepOff + kOff) : 0;
      cp16(dA0 + SA_B + stByte + (uint32_t)(p * R_STEP * 64), w3 + (size_t)offB, ok);
    }
  };

  float facc[MI][2 * NJ][4] = {};

  uint32_t wrOff = 0u, rdOff = 0u;
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) {
    if (s < kc) { issue(wrOff, s); wrOff = nextOff(wrOff); }
    cp_commit();
  }

  const int warp = tid >> 5, lane = tid & 31;
  const int wm = warp % WM_WARPS, wn = warp / WM_WARPS;
  const int aRow0 = wm * (MI * 16) + (lane & 15), aCol = (lane >> 4) << 4;
  const int bRow0 = wn * (NJ * 16) + (lane & 7) + ((lane >> 4) << 3), bCol = ((lane >> 3) & 1) << 4;
  const uint32_t aOff0 = smBase + (uint32_t)sw64B(aRow0, aCol);
  const uint32_t bOff0 = smBase + SA_B + (uint32_t)sw64B(bRow0, bCol);
  const float* scTilePtr = hbScale + (size_t)tile * (size_t)BM + (wm * (MI * 16) + (lane >> 2));

#pragma unroll 1
  for (int k = 0; k < kc; ++k) {
    cp_wait<ST - 2>();
    __syncthreads();
    if (k + ST - 1 < kc) { issue(wrOff, k + ST - 1); wrOff = nextOff(wrOff); }
    cp_commit();

    const uint32_t a0 = aOff0 + rdOff;
    const uint32_t b0 = bOff0 + rdOff;
    if constexpr (GRP == 64 && BM == 128 && BN == 128) {
      // Zero-spill BN=128 path (<= 128 regs, 2 CTAs/SM, 0 B spills): unroll-1 over sub=0..1 with ldsm4 + fi64Fast!
      const float* scBase = scTilePtr + (size_t)k * hbStride;
      float sA[MI][2];
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        sA[mi][0] = __ldg(scBase + (size_t)(mi * 16));
        sA[mi][1] = __ldg(scBase + (size_t)(mi * 16 + 8));
      }
#pragma unroll 1
      for (int sub = 0; sub < 2; ++sub) {
        const uint32_t x32 = (uint32_t)(sub * 32);
        uint32_t af[MI][4];
#pragma unroll
        for (int mi = 0; mi < MI; ++mi) ldsm4(af[mi], (a0 ^ x32) + (uint32_t)(mi * 1024));
#pragma unroll
        for (int nj = 0; nj < NJ; ++nj) {
          uint32_t bf[4];
          ldsm4(bf, (b0 ^ x32) + (uint32_t)(nj * 1024));
#pragma unroll
          for (int mi = 0; mi < MI; ++mi) {
            int ic0[4] = {0, 0, 0, 0};
            int ic1[4] = {0, 0, 0, 0};
            mmaS8(ic0, af[mi], bf[0], bf[1]);
            mmaS8(ic1, af[mi], bf[2], bf[3]);
            facc[mi][2 * nj][0]     = fmaf(fi64Fast(ic0[0]), sA[mi][0], facc[mi][2 * nj][0]);
            facc[mi][2 * nj][1]     = fmaf(fi64Fast(ic0[1]), sA[mi][0], facc[mi][2 * nj][1]);
            facc[mi][2 * nj][2]     = fmaf(fi64Fast(ic0[2]), sA[mi][1], facc[mi][2 * nj][2]);
            facc[mi][2 * nj][3]     = fmaf(fi64Fast(ic0[3]), sA[mi][1], facc[mi][2 * nj][3]);
            facc[mi][2 * nj + 1][0] = fmaf(fi64Fast(ic1[0]), sA[mi][0], facc[mi][2 * nj + 1][0]);
            facc[mi][2 * nj + 1][1] = fmaf(fi64Fast(ic1[1]), sA[mi][0], facc[mi][2 * nj + 1][1]);
            facc[mi][2 * nj + 1][2] = fmaf(fi64Fast(ic1[2]), sA[mi][1], facc[mi][2 * nj + 1][2]);
            facc[mi][2 * nj + 1][3] = fmaf(fi64Fast(ic1[3]), sA[mi][1], facc[mi][2 * nj + 1][3]);
          }
        }
      }
    } else if constexpr (GRP == 64) {
      // Fused K=64 accumulation for BM <= 64 (only 32 facc regs -> ~115 regs, 0 B spills, 1 dequant per K=64!).
      const float* scBase = scTilePtr + (size_t)k * hbStride;
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        const float sa0 = __ldg(scBase + (size_t)(mi * 16));
        const float sa1 = __ldg(scBase + (size_t)(mi * 16 + 8));
        uint32_t af0[4], af1[4];
        ldsm4(af0, a0 + (uint32_t)(mi * 1024));
        ldsm4(af1, (a0 ^ 32u) + (uint32_t)(mi * 1024));
#pragma unroll
        for (int nj = 0; nj < NJ; ++nj) {
          uint32_t bf[4];
          int ic0[4] = {0, 0, 0, 0};
          int ic1[4] = {0, 0, 0, 0};
          ldsm4(bf, b0 + (uint32_t)(nj * 1024));
          mmaS8(ic0, af0, bf[0], bf[1]);
          mmaS8(ic1, af0, bf[2], bf[3]);
          ldsm4(bf, (b0 ^ 32u) + (uint32_t)(nj * 1024));
          mmaS8(ic0, af1, bf[0], bf[1]);
          mmaS8(ic1, af1, bf[2], bf[3]);
          facc[mi][2 * nj][0]     = fmaf(fi64Fast(ic0[0]), sa0, facc[mi][2 * nj][0]);
          facc[mi][2 * nj][1]     = fmaf(fi64Fast(ic0[1]), sa0, facc[mi][2 * nj][1]);
          facc[mi][2 * nj][2]     = fmaf(fi64Fast(ic0[2]), sa1, facc[mi][2 * nj][2]);
          facc[mi][2 * nj][3]     = fmaf(fi64Fast(ic0[3]), sa1, facc[mi][2 * nj][3]);
          facc[mi][2 * nj + 1][0] = fmaf(fi64Fast(ic1[0]), sa0, facc[mi][2 * nj + 1][0]);
          facc[mi][2 * nj + 1][1] = fmaf(fi64Fast(ic1[1]), sa0, facc[mi][2 * nj + 1][1]);
          facc[mi][2 * nj + 1][2] = fmaf(fi64Fast(ic1[2]), sa1, facc[mi][2 * nj + 1][2]);
          facc[mi][2 * nj + 1][3] = fmaf(fi64Fast(ic1[3]), sa1, facc[mi][2 * nj + 1][3]);
        }
      }
    } else {
      const int g0Idx = k * 2;
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int gIdx = g0Idx + sub;
        if (gIdx < numGroups) {
          float sA[MI][2];
          const float* scBase = scTilePtr + (size_t)gIdx * hbStride;
#pragma unroll
          for (int mi = 0; mi < MI; ++mi) {
            sA[mi][0] = __ldg(scBase + (size_t)(mi * 16));
            sA[mi][1] = __ldg(scBase + (size_t)(mi * 16 + 8));
          }
          const uint32_t x32 = (uint32_t)(sub * 32);
          uint32_t af[MI][4];
#pragma unroll
          for (int mi = 0; mi < MI; ++mi) ldsm4(af[mi], (a0 ^ x32) + (uint32_t)(mi * 1024));
#pragma unroll
          for (int nj = 0; nj < NJ; ++nj) {
            uint32_t bf[4];
            ldsm4(bf, (b0 ^ x32) + (uint32_t)(nj * 1024));
#pragma unroll
            for (int mi = 0; mi < MI; ++mi) {
              const float sa0 = sA[mi][0], sa1 = sA[mi][1];
              int ic0[4] = {0, 0, 0, 0};
              int ic1[4] = {0, 0, 0, 0};
              mmaS8(ic0, af[mi], bf[0], bf[1]);
              mmaS8(ic1, af[mi], bf[2], bf[3]);
              facc[mi][2 * nj][0]     = fmaf(fi64Fast(ic0[0]), sa0, facc[mi][2 * nj][0]);
              facc[mi][2 * nj][1]     = fmaf(fi64Fast(ic0[1]), sa0, facc[mi][2 * nj][1]);
              facc[mi][2 * nj][2]     = fmaf(fi64Fast(ic0[2]), sa1, facc[mi][2 * nj][2]);
              facc[mi][2 * nj][3]     = fmaf(fi64Fast(ic0[3]), sa1, facc[mi][2 * nj][3]);
              facc[mi][2 * nj + 1][0] = fmaf(fi64Fast(ic1[0]), sa0, facc[mi][2 * nj + 1][0]);
              facc[mi][2 * nj + 1][1] = fmaf(fi64Fast(ic1[1]), sa0, facc[mi][2 * nj + 1][1]);
              facc[mi][2 * nj + 1][2] = fmaf(fi64Fast(ic1[2]), sa1, facc[mi][2 * nj + 1][2]);
              facc[mi][2 * nj + 1][3] = fmaf(fi64Fast(ic1[3]), sa1, facc[mi][2 * nj + 1][3]);
            }
          }
        }
      }
    }
    rdOff = nextOff(rdOff);
  }
  cp_wait<0>();
  __syncthreads();

  // Epilogue: multiply by w3s and vectorized direct store to private slot Yb[s, :] (or op[s, :] for SHARED).
  const int g = lane >> 2, tig = lane & 3;
  const bool fullN = (n0 + BN <= N);
#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
    const int rA = wm * 16 + g;
    const int rB = rA + 8;
#pragma unroll
    for (int nj = 0; nj < 2 * NJ; ++nj) {
      const int col = wn * (NJ * 16) + nj * 8 + tig * 2;
      epiPtr[rA * EPI_LD + col]     = facc[mi][nj][0];
      epiPtr[rA * EPI_LD + col + 1] = facc[mi][nj][1];
      epiPtr[rB * EPI_LD + col]     = facc[mi][nj][2];
      epiPtr[rB * EPI_LD + col + 1] = facc[mi][nj][3];
    }
    __syncthreads();
    if constexpr (BN == 128) {
      const float4 wv = fullN ? __ldg(reinterpret_cast<const float4*>(w3s + n0 + lane * 4))
                              : make_float4((n0 + lane * 4 + 0 < N) ? __ldg(w3s + n0 + lane * 4 + 0) : 0.f,
                                            (n0 + lane * 4 + 1 < N) ? __ldg(w3s + n0 + lane * 4 + 1) : 0.f,
                                            (n0 + lane * 4 + 2 < N) ? __ldg(w3s + n0 + lane * 4 + 2) : 0.f,
                                            (n0 + lane * 4 + 3 < N) ? __ldg(w3s + n0 + lane * 4 + 3) : 0.f);
      for (int rl = warp; rl < EPI_ROWS; rl += NWARP) {
        const int gr = (rl >> 4) * (MI * 16) + mi * 16 + (rl & 15);
        if (rows[gr] < 0) continue;
        const size_t s = (size_t)tile * (size_t)BM + (size_t)gr;
        float* dstRow = out + s * (size_t)N + n0;
        float4 ov = make_float4(0.f, 0.f, 0.f, 0.f);
        bool keep = true;
        if constexpr (SHARED) {
          keep = (wts[gr] != 0.f);
        }
        if (keep) {
          const float4 ev = *reinterpret_cast<const float4*>(&epiPtr[rl * EPI_LD + lane * 4]);
          ov = make_float4(ev.x * wv.x, ev.y * wv.y, ev.z * wv.z, ev.w * wv.w);
        }
        if (fullN || n0 + lane * 4 < N) *reinterpret_cast<float4*>(dstRow + lane * 4) = ov;
      }
    } else {
      const float2 wv = fullN ? __ldg(reinterpret_cast<const float2*>(w3s + n0 + lane * 2))
                              : make_float2((n0 + lane * 2 + 0 < N) ? __ldg(w3s + n0 + lane * 2 + 0) : 0.f,
                                            (n0 + lane * 2 + 1 < N) ? __ldg(w3s + n0 + lane * 2 + 1) : 0.f);
      for (int rl = warp; rl < EPI_ROWS; rl += NWARP) {
        const int gr = (rl >> 4) * (MI * 16) + mi * 16 + (rl & 15);
        if (rows[gr] < 0) continue;
        const size_t s = (size_t)tile * (size_t)BM + (size_t)gr;
        float* dstRow = out + s * (size_t)N + n0;
        float2 ov = make_float2(0.f, 0.f);
        bool keep = true;
        if constexpr (SHARED) {
          keep = (wts[gr] != 0.f);
        }
        if (keep) {
          const float2 ev = *reinterpret_cast<const float2*>(&epiPtr[rl * EPI_LD + lane * 2]);
          ov = make_float2(ev.x * wv.x, ev.y * wv.y);
        }
        if (fullN || n0 + lane * 2 < N) *reinterpret_cast<float2*>(dstRow + lane * 2) = ov;
      }
    }
    if (mi + 1 < MI) __syncthreads();
  }
#else
  (void)Hb; (void)hbScale; (void)hbStride; (void)slotPos; (void)W3; (void)W3s;
  (void)wStride; (void)N; (void)K; (void)tileExpert; (void)nTiles; (void)sharedP; (void)valid; (void)out;
  __trap();
#endif
}
#else
;
#endif
#endif  // LF_OFOLD_MOE80_I8_V2

#if LF_OFOLD_MOE80_W6
// ---------------------------------------------------------------- Wave-6A: Move-37 Deterministic sm_80 MoE Crusher
//  1. Single-barrier sA[2]+sB[3] Tensor-Core router (routeAndPrep80W6K) with exact FP32 activation quant + coalesced
//     uint2 STG.64 int8 writes and compact #pragma unroll 1 pass loop (100% bit-identical routing, Rule-1 NaN/Inf).
//  2. Fast tanh.approx.f32 siluHalf(0.5*g) + factored row-scale xsA in groupedUp80I8W6K / groupedUp80F16W6K:
//     cuts epilogue FFMA 6x-10x and halves MUFU (66-69 -> 32-37) while keeping 0 B spills & 2 CTAs/SM on sm_80/sm_86.
//  3. Compact 2-byte Yb staging within the exact same 192 MiB scratch cap (ZERO extra VRAM, 100% deterministic
//     ascending-expert combine, ZERO floating-point atomics):
//       - INT8 (--fp8): half* Yb + combine80H16W6K -> halves Yb HBM traffic (28.7->14.3 GB/blk), nearly doubles page
//         (10.8K->19.5K, cutting weight re-reads & tile padding ~1.8x), rl2 ~ 2e-4 vs I8_V2.
//       - Exact 16-bit (--no-fp8): fixed 64-channel-group int16_t* Yb + contiguous row-major yScale[slot * numG64 + g64] +
//         combine80S16W6K -> halves Yb HBM traffic (28.7->14.3 GB/blk), raises page (9.5K->15.6K, saving 2.3 GB/blk
//         FP16 weight reads), rl2 ~ 4e-5 (<= 1e-4) with zero FP16 overflow at any FP32 magnitude!

__device__ __forceinline__ float siluHalfW6(float h) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(h));
  return fmaf(h, t, h);
#else
  const float x = 2.f * h;
  return x / (1.f + expf(-x));
#endif
}

__device__ __forceinline__ uint2 packS16x4W6(float a, float b, float c, float d) {
  const uint32_t b0 = __float_as_uint(fminf(32767.f, fmaxf(-32767.f, a)) + 12582912.f);
  const uint32_t b1 = __float_as_uint(fminf(32767.f, fmaxf(-32767.f, b)) + 12582912.f);
  const uint32_t b2 = __float_as_uint(fminf(32767.f, fmaxf(-32767.f, c)) + 12582912.f);
  const uint32_t b3 = __float_as_uint(fminf(32767.f, fmaxf(-32767.f, d)) + 12582912.f);
  return make_uint2(__byte_perm(b0, b1, 0x5410), __byte_perm(b2, b3, 0x5410));
}

__device__ __forceinline__ uint32_t packS16x2W6(float a, float b) {
  const uint32_t b0 = __float_as_uint(fminf(32767.f, fmaxf(-32767.f, a)) + 12582912.f);
  const uint32_t b1 = __float_as_uint(fminf(32767.f, fmaxf(-32767.f, b)) + 12582912.f);
  return __byte_perm(b0, b1, 0x5410);
}

template <int BM_R, bool OUT_I8, bool NAN_GUARD = false>
__global__ void __launch_bounds__(128, 4)
routeAndPrep80W6K(const float* __restrict__ xp, const half* __restrict__ wRouterH,
                  const int* __restrict__ groups, const float* __restrict__ valid,
                  const float* __restrict__ rbias, const float* __restrict__ gbias,
                  int* __restrict__ sel, float* __restrict__ wsel, int* __restrict__ counts,
                  half* __restrict__ xph, int8_t* __restrict__ xi8, float* __restrict__ xScale,
                  size_t P, int C) 
#if LF_OFOLD_OWN(9)
{
  if constexpr (skipMoeW6) LF_TRAP
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int WM_WARPS = (BM_R == 32) ? 2 : 1;
  constexpr int WN_WARPS = 4 / WM_WARPS;
  constexpr int NJ = (NE / WN_WARPS) / 16;
  constexpr uint32_t SA_STAGE_B = (uint32_t)(BM_R * 32 * 2);
  constexpr uint32_t SB_STAGE_B = (uint32_t)(NE * 32 * 2);

  __shared__ __align__(16) union {
    struct {
      half sA[2][BM_R * 32];
      half sB[3][NE * 32];
    } tc;
    float sLogits[BM_R][NE];
  } sm;
  __shared__ float sGb[NE];
  __shared__ int sCounts[NE];
  __shared__ uint8_t sValid[BM_R];
  __shared__ float sInvS[BM_R];

  const int tid = threadIdx.x;
  const size_t pBase = (size_t)blockIdx.x * (size_t)BM_R;
  if (tid < NE) { sGb[tid] = gbias[tid]; sCounts[tid] = 0; }
  if (tid < BM_R) {
    const size_t p = pBase + (size_t)tid;
    sValid[tid] = (p < P && (!valid || valid[p] != 0.f)) ? 1u : 0u;
  }
  __syncthreads();

  const int warp = tid >> 5, lane = tid & 31;
  const int wm = warp % WM_WARPS, wn = warp / WM_WARPS;
  const int kc = C >> 5;
  const int rB = tid >> 2, cB8 = (tid & 3) << 3;
  const half* gB0 = wRouterH + (size_t)rB * (size_t)C + cB8;
  const half* gB1 = wRouterH + (size_t)(rB + 32) * (size_t)C + cB8;
  const uint32_t smB0 = su32(sm.tc.sB[0]) + (uint32_t)(sw32(rB, cB8) * 2);
  const uint32_t smB1 = su32(sm.tc.sB[0]) + (uint32_t)(sw32(rB + 32, cB8) * 2);

  const int aRow = wm * 16 + (lane & 15), aCol = (lane >> 4) << 3;
  const int bRow = wn * (NJ * 16) + (lane & 7) + ((lane >> 4) << 3), bCol = ((lane >> 3) & 1) << 3;
  const uint32_t aOff0 = su32(sm.tc.sA[0]) + (uint32_t)(sw32(aRow, aCol) * 2);
  const uint32_t aOff1 = su32(sm.tc.sA[0]) + (uint32_t)(sw32(aRow, aCol + 16) * 2);
  const uint32_t bOff0 = su32(sm.tc.sB[0]) + (uint32_t)(sw32(bRow, bCol) * 2);
  const uint32_t bOff1 = su32(sm.tc.sB[0]) + (uint32_t)(sw32(bRow, bCol + 16) * 2);

  int wrB = 0, rdB = 0;
  if (kc > 0) { cp16(smB0, gB0, true); cp16(smB1, gB1, true); wrB = 1; }
  cp_commit();

  float acc[2 * NJ][4] = {};
  uint32_t localMaxU = 0u;
  const int lr16 = tid >> 3, lc4 = (tid & 7) << 2;
  const int sw16Off = sw32(lr16, lc4 & ~7) + (lc4 & 4);
  const int sw32Off = sw32(rB, cB8);

#pragma unroll 1
  for (int k = 0; k < kc; ++k) {
    const uint32_t rdStageB = (uint32_t)rdB * SB_STAGE_B;
    const uint32_t wrStageB = (uint32_t)wrB * SB_STAGE_B;
    const uint32_t aStage = (k & 1) ? SA_STAGE_B : 0u;
    if (k + 1 < kc) {
      const size_t kNext = (size_t)(k + 1) * 32u;
      cp16(smB0 + wrStageB, gB0 + kNext, true);
      cp16(smB1 + wrStageB, gB1 + kNext, true);
      wrB = (wrB == 2) ? 0 : (wrB + 1);
    }
    cp_commit();

    const size_t kOff = (size_t)k * 32u;
    if constexpr (BM_R == 32) {
      const size_t p = pBase + (size_t)rB;
      float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f), v1 = make_float4(0.f, 0.f, 0.f, 0.f);
      if (sValid[rB]) {
        const float* src = xp + p * (size_t)C + kOff + cB8;
        v0 = *reinterpret_cast<const float4*>(src);
        v1 = *reinterpret_cast<const float4*>(src + 4);
      }
      const half2 h0 = __floats2half2_rn(v0.x, v0.y), h1 = __floats2half2_rn(v0.z, v0.w);
      const half2 h2 = __floats2half2_rn(v1.x, v1.y), h3 = __floats2half2_rn(v1.z, v1.w);
      uint4 u;
      u.x = *reinterpret_cast<const uint32_t*>(&h0); u.y = *reinterpret_cast<const uint32_t*>(&h1);
      u.z = *reinterpret_cast<const uint32_t*>(&h2); u.w = *reinterpret_cast<const uint32_t*>(&h3);
      *reinterpret_cast<uint4*>(sm.tc.sA[k & 1] + sw32Off) = u;
      if constexpr (!OUT_I8) {
        if (p < P) *reinterpret_cast<uint4*>(xph + p * (size_t)C + kOff + cB8) = u;
      } else {
        const uint32_t m0 = max(max(absBitsF32(v0.x), absBitsF32(v0.y)), max(absBitsF32(v0.z), absBitsF32(v0.w)));
        const uint32_t m1 = max(max(absBitsF32(v1.x), absBitsF32(v1.y)), max(absBitsF32(v1.z), absBitsF32(v1.w)));
        localMaxU = max(localMaxU, max(m0, m1));
      }
    } else {
      const size_t p = pBase + (size_t)lr16;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      if (sValid[lr16]) v = *reinterpret_cast<const float4*>(xp + p * (size_t)C + kOff + lc4);
      const half2 h0 = __floats2half2_rn(v.x, v.y), h1 = __floats2half2_rn(v.z, v.w);
      uint2 u; u.x = *reinterpret_cast<const uint32_t*>(&h0); u.y = *reinterpret_cast<const uint32_t*>(&h1);
      *reinterpret_cast<uint2*>(sm.tc.sA[k & 1] + sw16Off) = u;
      if constexpr (!OUT_I8) {
        if (p < P) *reinterpret_cast<uint2*>(xph + p * (size_t)C + kOff + lc4) = u;
      } else {
        localMaxU = max(localMaxU, max(max(absBitsF32(v.x), absBitsF32(v.y)), max(absBitsF32(v.z), absBitsF32(v.w))));
      }
    }
    cp_wait<1>();
    __syncthreads();

    uint32_t af0[4], af1[4];
    ldsm4(af0, aOff0 + aStage);
    ldsm4(af1, aOff1 + aStage);
#pragma unroll
    for (int nj = 0; nj < NJ; ++nj) {
      uint32_t bf0[4], bf1[4];
      ldsm4(bf0, bOff0 + rdStageB + (uint32_t)(nj * 1024));
      ldsm4(bf1, bOff1 + rdStageB + (uint32_t)(nj * 1024));
      mmaH(acc[2 * nj],     af0, bf0[0], bf0[1]);
      mmaH(acc[2 * nj + 1], af0, bf0[2], bf0[3]);
      mmaH(acc[2 * nj],     af1, bf1[0], bf1[1]);
      mmaH(acc[2 * nj + 1], af1, bf1[2], bf1[3]);
    }
    rdB = (rdB == 2) ? 0 : (rdB + 1);
  }
  cp_wait<0>();

  if constexpr (OUT_I8) {
    if constexpr (BM_R == 32) {
      uint32_t mu = localMaxU;
      mu = max(mu, __shfl_xor_sync(0xffffffffu, mu, 2, 4));
      mu = max(mu, __shfl_xor_sync(0xffffffffu, mu, 1, 4));
      if (cB8 == 0) {
        const size_t p = pBase + (size_t)rB;
        const bool okRow = (sValid[rB] != 0u);
        const bool bad = okRow && (mu >= 0x7f800000u);
        const float mx = __uint_as_float(mu);
        const bool finitePos = okRow && (!bad) && (mu > 0x0d800000u);
        sInvS[rB] = finitePos ? __fdiv_rn(127.f, mx) : 0.f;
        if (p < P) xScale[p] = bad ? __int_as_float(0x7fc00000) : (finitePos ? (mx * (1.f / 127.f)) : 0.f);
      }
    } else {
      uint32_t mu = localMaxU;
      mu = max(mu, __shfl_xor_sync(0xffffffffu, mu, 4, 8));
      mu = max(mu, __shfl_xor_sync(0xffffffffu, mu, 2, 8));
      mu = max(mu, __shfl_xor_sync(0xffffffffu, mu, 1, 8));
      if (lc4 == 0) {
        const size_t p = pBase + (size_t)lr16;
        const bool okRow = (sValid[lr16] != 0u);
        const bool bad = okRow && (mu >= 0x7f800000u);
        const float mx = __uint_as_float(mu);
        const bool finitePos = okRow && (!bad) && (mu > 0x0d800000u);
        sInvS[lr16] = finitePos ? __fdiv_rn(127.f, mx) : 0.f;
        if (p < P) xScale[p] = bad ? __int_as_float(0x7fc00000) : (finitePos ? (mx * (1.f / 127.f)) : 0.f);
      }
    }
    __syncthreads();
    const int qRow0 = tid >> 4;
    const int qCol8 = (tid & 15) << 3;
    for (int r = qRow0; r < BM_R; r += 8) {
      const size_t p = pBase + (size_t)r;
      if (p >= P) continue;
      const float invS = sInvS[r];
      const bool nonZero = (invS != 0.f);
      const float* srcRow = xp + p * (size_t)C;
      int8_t* dstRow = xi8 + p * (size_t)C;
      for (int c = qCol8; c < C; c += 128) {
        uint2 q8 = make_uint2(0u, 0u);
        if (nonZero) {
          const float4 v0 = *reinterpret_cast<const float4*>(srcRow + c);
          const float4 v1 = *reinterpret_cast<const float4*>(srcRow + c + 4);
          q8.x = packS8x4(v0.x * invS, v0.y * invS, v0.z * invS, v0.w * invS);
          q8.y = packS8x4(v1.x * invS, v1.y * invS, v1.z * invS, v1.w * invS);
        }
        *reinterpret_cast<uint2*>(dstRow + c) = q8;
      }
    }
  }
  __syncthreads();

  const int g = lane >> 2, tig = lane & 3;
  const int rA = wm * 16 + g, rB_out = rA + 8;
#pragma unroll
  for (int nj = 0; nj < 2 * NJ; ++nj) {
    const int col = wn * (NJ * 16) + nj * 8 + tig * 2;
    sm.sLogits[rA][col]         = acc[nj][0];
    sm.sLogits[rA][col + 1]     = acc[nj][1];
    sm.sLogits[rB_out][col]     = acc[nj][2];
    sm.sLogits[rB_out][col + 1] = acc[nj][3];
  }
  __syncthreads();

  const int sub = lane >> 3, sl = lane & 7, eBase = sl * 8;
  const unsigned subMask = 0xffu << (sub * 8);
  const float4 g0 = reinterpret_cast<const float4*>(sGb + eBase)[0];
  const float4 g1 = reinterpret_cast<const float4*>(sGb + eBase)[1];
  const float gArr[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};

  auto encKey = [](float v, int e) -> uint64_t {
    uint64_t ord = 0x100000000ull;
    if (v == v) {
      if (v == 0.f) v = 0.f;
      const int32_t bits = __float_as_int(v);
      const uint32_t u = (bits >= 0) ? ((uint32_t)bits | 0x80000000u) : (~(uint32_t)bits);
      ord = (uint64_t)u + 1ull;
    }
    return (ord << 6) | (uint64_t)(63 - e);
  };

#pragma unroll 1
  for (int pass = 0; pass < BM_R / 16; ++pass) {
    const int rLoc = pass * 16 + (tid >> 3);
    const size_t p = pBase + (size_t)rLoc;
    if (p < P) {
      if (!sValid[rLoc]) {
        if (sl < TOPK) { sel[p * TOPK + sl] = -1; wsel[p * TOPK + sl] = 0.f; }
      } else {
        const float* lg = &sm.sLogits[rLoc][eBase];
        const float* rb = rbias + (size_t)groups[p] * NE + eBase;
        const float4 l0 = reinterpret_cast<const float4*>(lg)[0], l1 = reinterpret_cast<const float4*>(lg)[1];
        const float4 r0 = reinterpret_cast<const float4*>(rb)[0], r1 = reinterpret_cast<const float4*>(rb)[1];
        const float lArr[8] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};
        const float rArr[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
        float sc[8]; uint64_t pk[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float s = 1.f / (1.f + expf(-lArr[i]));
          sc[i] = s;
          pk[i] = encKey((s + rArr[i]) + gArr[i], eBase + i);
        }
        int chosen[TOPK]; float csc[TOPK];
#pragma unroll
        for (int k = 0; k < TOPK; ++k) {
          uint64_t best = pk[0];
#pragma unroll
          for (int i = 1; i < 8; ++i) best = (pk[i] > best) ? pk[i] : best;
#pragma unroll
          for (int off = 4; off > 0; off >>= 1) {
            const uint64_t ov = __shfl_xor_sync(subMask, best, off, 8);
            if (ov > best) best = ov;
          }
          const int win = 63 - (int)(best & 63u);
          const int owner = win >> 3, loc = win & 7;
          float wsc = 0.f;
          if (sl == owner) {
#pragma unroll
            for (int i = 0; i < 8; ++i) if (loc == i) { wsc = sc[i]; pk[i] = 0ull; }
          }
          wsc = __shfl_sync(subMask, wsc, (sub << 3) | owner);
          if (sl == 0) { chosen[k] = win; csc[k] = wsc; }
        }
        if (sl == 0) {
          for (int a = 1; a < TOPK; ++a) {
            for (int b = a; b > 0 && chosen[b - 1] > chosen[b]; --b) {
              const int ti = chosen[b]; chosen[b] = chosen[b - 1]; chosen[b - 1] = ti;
              const float tf = csc[b]; csc[b] = csc[b - 1]; csc[b - 1] = tf;
            }
          }
          float s = 0.f;
#pragma unroll
          for (int k = 0; k < TOPK; ++k) s += csc[k];
          if constexpr (NAN_GUARD) {
            s = (s == s) ? fmaxf(s, 1.17549435e-38f) : s;
          } else {
            s = fmaxf(s, 1.17549435e-38f);
          }
#pragma unroll
          for (int k = 0; k < TOPK; ++k) {
            sel[p * TOPK + k] = chosen[k];
            wsel[p * TOPK + k] = csc[k] / s;
            atomicAdd(&sCounts[chosen[k]], 1);
          }
        }
      }
    }
  }
  __syncthreads();
  if (tid < NE && sCounts[tid]) atomicAdd(&counts[tid], sCounts[tid]);
#else
  (void)xp; (void)wRouterH; (void)groups; (void)valid; (void)rbias; (void)gbias;
  (void)sel; (void)wsel; (void)counts; (void)xph; (void)xi8; (void)xScale; (void)P; (void)C;
  __trap();
#endif
}
#else
;
#endif

// W6 INT8 Up+Gate+SiLU: tanh.approx.f32 siluHalfW6 + factored xsA + pipelined ldsm4 (0 B spills, 2 CTAs/SM!)
template <int BM, int BN, int ST, bool SHARED>
__global__ void __launch_bounds__((BM == 128) ? 256 : ((BM == 16) ? 64 : 128),
                                  (BM == 64 && BN == 64) ? 4 : 2)
groupedUp80I8W6K(const int8_t* __restrict__ A, const float* __restrict__ xScale, const int* __restrict__ slotPos,
                 const int8_t* __restrict__ W1, const float* __restrict__ W1s,
                 const int8_t* __restrict__ W2, const float* __restrict__ W2s,
                 long long wStride, int N, int C,
                 const int* __restrict__ tileExpert, const int* __restrict__ nTiles, size_t sharedP,
                 int8_t* __restrict__ Hb, float* __restrict__ hbScale, size_t hbStride) 
#if LF_OFOLD_OWN(9)
{
  if constexpr (skipMoeW6) LF_TRAP
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int NTHR = (BM == 128) ? 256 : ((BM == 16) ? 64 : 128);
  constexpr int NWARP = NTHR >> 5;
  constexpr int WM_WARPS = (BM == 128) ? 4 : ((BM == 16) ? 1 : 2);
  constexpr int WN_WARPS = NWARP / WM_WARPS;
  constexpr int MI = (BM / WM_WARPS) / 16;
  constexpr int NJ = (BN / WN_WARPS) / 16;
  constexpr int R_STEP = NTHR >> 2;
  constexpr int PA = BM / R_STEP;
  constexpr int PB = BN / R_STEP;
  constexpr int BK = 64;
  constexpr uint32_t SA_B = (uint32_t)(BM * BK);
  constexpr uint32_t SB_B = (uint32_t)(BN * BK);
  constexpr uint32_t STAGE_B = SA_B + 2u * SB_B;
  constexpr uint32_t RING_B = (uint32_t)ST * STAGE_B;
  constexpr int EPI_LD = BN + 4;

  const int nTile = (int)blockIdx.x;
  const int tile = (int)blockIdx.y;
  const int n0 = nTile * BN;
  if constexpr (!SHARED) { if (tile >= *nTiles) return; }
  else { if ((size_t)tile * (size_t)BM >= sharedP) return; }
  const int e = SHARED ? 0 : tileExpert[tile];
  const int8_t* w1 = W1 + (long long)e * wStride;
  const int8_t* w2 = W2 + (long long)e * wStride;
  const float* w1s = W1s + (long long)e * (long long)N;
  const float* w2s = W2s + (long long)e * (long long)N;

  extern __shared__ __align__(16) uint8_t dynSmem[];
  __shared__ __align__(16) int8_t staticSmem[(BM == 128) ? 16 : (ST * (BM + 2 * BN) * BK)];
  int8_t* stagePtr = (BM == 128) ? reinterpret_cast<int8_t*>(dynSmem) : staticSmem;
  float* epiPtr = reinterpret_cast<float*>(stagePtr);
  __shared__ int rows[BM];
  __shared__ float sRowScale[BM];

  const int tid = threadIdx.x;
  if (tid < BM) {
    const size_t s = (size_t)tile * (size_t)BM + (size_t)tid;
    const int r = SHARED ? ((s < sharedP) ? (int)s : -1) : slotPos[s];
    rows[tid] = r;
    sRowScale[tid] = (r >= 0) ? xScale[r] : 0.f;
  }
  __syncthreads();

  const int warp = tid >> 5, lane = tid & 31;
  const int wm = warp % WM_WARPS, wn = warp / WM_WARPS;
  const int kc = C >> 6;
  const uint32_t smBase = su32(stagePtr);
  const int c16 = (tid & 3) << 4, r0 = tid >> 2;
  const uint32_t dA0 = smBase + (uint32_t)sw64B(r0, c16);
  const uint32_t dB10 = smBase + SA_B + (uint32_t)sw64B(r0, c16);
  const uint32_t dB20 = smBase + SA_B + SB_B + (uint32_t)sw64B(r0, c16);

  const int8_t* gA[PA]; bool okA[PA];
#pragma unroll
  for (int p = 0; p < PA; ++p) {
    const int r = rows[r0 + p * R_STEP];
    okA[p] = (r >= 0);
    gA[p] = A + (size_t)(okA[p] ? r : 0) * (size_t)C + c16;
  }
  const int8_t* gB1[PB]; const int8_t* gB2[PB]; bool okB[PB];
#pragma unroll
  for (int p = 0; p < PB; ++p) {
    const int n = n0 + r0 + p * R_STEP;
    okB[p] = (n < N);
    const size_t off = (size_t)(okB[p] ? n : 0) * (size_t)C + c16;
    gB1[p] = w1 + off; gB2[p] = w2 + off;
  }

  const int aRow0 = wm * (MI * 16) + (lane & 15), aCol = (lane >> 4) << 4;
  const int bRow0 = wn * (NJ * 16) + (lane & 7) + ((lane >> 4) << 3), bCol = ((lane >> 3) & 1) << 4;
  const uint32_t aRel0 = (uint32_t)sw64B(aRow0, aCol);
  const uint32_t bRel0 = (uint32_t)sw64B(bRow0, bCol);

  auto nextOff = [](uint32_t o) -> uint32_t { o += STAGE_B; return (o == RING_B) ? 0u : o; };
  auto issue = [&](uint32_t stByte, int k) {
    const size_t kOff = (size_t)k * 64u;
#pragma unroll
    for (int p = 0; p < PA; ++p) cp16(dA0 + stByte + (uint32_t)(p * R_STEP * 64), gA[p] + kOff, okA[p]);
#pragma unroll
    for (int p = 0; p < PB; ++p) {
      cp16(dB10 + stByte + (uint32_t)(p * R_STEP * 64), gB1[p] + kOff, okB[p]);
      cp16(dB20 + stByte + (uint32_t)(p * R_STEP * 64), gB2[p] + kOff, okB[p]);
    }
  };

  int c1[MI][2 * NJ][4] = {};
  int c2[MI][2 * NJ][4] = {};
  uint32_t wrOff = 0u, rdOff = 0u;
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) {
    if (s < kc) { issue(wrOff, s); wrOff = nextOff(wrOff); }
    cp_commit();
  }

  auto step32 = [&](uint32_t stBase, uint32_t xor32) {
    uint32_t af[MI][4];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) ldsm4(af[mi], stBase + ((aRel0 + (uint32_t)(mi * 1024)) ^ xor32));
#pragma unroll
    for (int nj = 0; nj < NJ; ++nj) {
      uint32_t bf1[4], bf2[4];
      const uint32_t bOff = (bRel0 + (uint32_t)(nj * 1024)) ^ xor32;
      ldsm4(bf1, stBase + SA_B + bOff);
      ldsm4(bf2, stBase + SA_B + SB_B + bOff);
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        mmaS8(c1[mi][2 * nj],     af[mi], bf1[0], bf1[1]);
        mmaS8(c1[mi][2 * nj + 1], af[mi], bf1[2], bf1[3]);
      }
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        mmaS8(c2[mi][2 * nj],     af[mi], bf2[0], bf2[1]);
        mmaS8(c2[mi][2 * nj + 1], af[mi], bf2[2], bf2[3]);
      }
    }
  };

#pragma unroll 1
  for (int k = 0; k < kc; ++k) {
    cp_wait<ST - 2>();
    __syncthreads();
    if (k + ST - 1 < kc) { issue(wrOff, k + ST - 1); wrOff = nextOff(wrOff); }
    cp_commit();
    const uint32_t stBase = smBase + rdOff;
    step32(stBase, 0u);
    step32(stBase, 32u);
    rdOff = nextOff(rdOff);
  }
  cp_wait<0>();
  __syncthreads();

  const int g = lane >> 2, tig = lane & 3;
  float s10Arr[2 * NJ], s11Arr[2 * NJ], s20Arr[2 * NJ], s21Arr[2 * NJ];
#pragma unroll
  for (int nj = 0; nj < 2 * NJ; ++nj) {
    const int gn = n0 + wn * (NJ * 16) + nj * 8 + tig * 2;
    s10Arr[nj] = (gn < N) ? __ldg(w1s + gn) : 0.f;
    s11Arr[nj] = (gn + 1 < N) ? __ldg(w1s + gn + 1) : 0.f;
    s20Arr[nj] = (gn < N) ? __ldg(w2s + gn) : 0.f;
    s21Arr[nj] = (gn + 1 < N) ? __ldg(w2s + gn + 1) : 0.f;
  }
#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
    const int rA = wm * (MI * 16) + mi * 16 + g;
    const int rB = rA + 8;
    const float hxsA = 0.5f * sRowScale[rA];
    const float hxsB = 0.5f * sRowScale[rB];
#pragma unroll
    for (int nj = 0; nj < 2 * NJ; ++nj) {
      const int col = wn * (NJ * 16) + nj * 8 + tig * 2;
      const float h0 = (float)c1[mi][nj][0] * (hxsA * s10Arr[nj]);
      const float h1 = (float)c1[mi][nj][1] * (hxsA * s11Arr[nj]);
      const float h2 = (float)c1[mi][nj][2] * (hxsB * s10Arr[nj]);
      const float h3 = (float)c1[mi][nj][3] * (hxsB * s11Arr[nj]);
      epiPtr[rA * EPI_LD + col]     = siluHalfW6(h0) * ((float)c2[mi][nj][0] * s20Arr[nj]);
      epiPtr[rA * EPI_LD + col + 1] = siluHalfW6(h1) * ((float)c2[mi][nj][1] * s21Arr[nj]);
      epiPtr[rB * EPI_LD + col]     = siluHalfW6(h2) * ((float)c2[mi][nj][2] * s20Arr[nj]);
      epiPtr[rB * EPI_LD + col + 1] = siluHalfW6(h3) * ((float)c2[mi][nj][3] * s21Arr[nj]);
    }
  }
  __syncthreads();

  constexpr int GRP_THR = BN / 4;
  constexpr int ROWS_PER_STEP = NTHR / GRP_THR;
  const int sl = lane & (GRP_THR - 1);
  const int subInWarp = lane / GRP_THR;
  const unsigned subMask = (GRP_THR == 16) ? (0xffffu << (subInWarp * 16)) : (0xffu << (subInWarp * 8));
  float* hbScaleGrp = hbScale + (size_t)nTile * hbStride;

  for (int r = tid / GRP_THR; r < BM; r += ROWS_PER_STEP) {
    const size_t slot = (size_t)tile * (size_t)BM + (size_t)r;
    if (rows[r] < 0) {
      if (sl == 0 && slot < hbStride) hbScaleGrp[slot] = 0.f;
      continue;
    }
    const float xs = sRowScale[r];
    const float4 v = *reinterpret_cast<const float4*>(&epiPtr[r * EPI_LD + sl * 4]);
    uint32_t mu = max(max(absBitsF32(v.x), absBitsF32(v.y)), max(absBitsF32(v.z), absBitsF32(v.w)));
#pragma unroll
    for (int o = GRP_THR >> 1; o > 0; o >>= 1) mu = max(mu, __shfl_xor_sync(subMask, mu, o, GRP_THR));
    const uint32_t xsu = absBitsF32(xs);
    const bool bad = (mu >= 0x7f800000u) || (xsu >= 0x7f800000u);
    const float mx = __uint_as_float(mu);
    const bool finitePos = (!bad) && (mu > 0x0d800000u) && (xsu > 0x0d800000u);
    const float invS = finitePos ? __fdiv_rn(127.f, mx) : 0.f;
    const float sc = bad ? __int_as_float(0x7fc00000) : (finitePos ? ((mx * xs) * (1.f / 127.f)) : 0.f);
    if (n0 + sl * 4 < N) {
      const uint32_t q4 = finitePos ? packS8x4(v.x * invS, v.y * invS, v.z * invS, v.w * invS) : 0u;
      *reinterpret_cast<uint32_t*>(Hb + slot * (size_t)N + (size_t)(n0 + sl * 4)) = q4;
    }
    if (sl == 0) hbScaleGrp[slot] = sc;
  }
#else
  (void)A; (void)xScale; (void)slotPos; (void)W1; (void)W1s; (void)W2; (void)W2s;
  (void)wStride; (void)N; (void)C; (void)tileExpert; (void)nTiles; (void)sharedP;
  (void)Hb; (void)hbScale; (void)hbStride;
  __trap();
#endif
}
#else
;
#endif

// W6 INT8 Down writing half* Yb (OUT_HALF=true, halves Yb HBM writes + doubles page!) or float* op (SHARED=true).
// Exact 0 B spills, <= 128 regs, 2 CTAs/SM on sm_80 & sm_86.
template <int BM, int BN, int ST, int GRP, bool SHARED, bool TILE_X, bool OUT_HALF>
__global__ void __launch_bounds__((BM == 128 || (BM == 64 && BN == 128)) ? 256 : 128, 2)
groupedDown80I8W6K(const int8_t* __restrict__ Hb, const float* __restrict__ hbScale, size_t hbStride,
                   const int* __restrict__ slotPos,
                   const int8_t* __restrict__ W3, const float* __restrict__ W3s,
                   long long wStride, int N, int K,
                   const int* __restrict__ tileExpert, const int* __restrict__ nTiles,
                   size_t sharedP, const float* __restrict__ valid, void* __restrict__ outPtr) 
#if LF_OFOLD_OWN(9)
{
  if constexpr (skipMoeW6) LF_TRAP
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int NTHR = (BM == 128 || (BM == 64 && BN == 128)) ? 256 : 128;
  constexpr int NWARP = NTHR >> 5;
  constexpr int WM_WARPS = (BM == 128) ? 4 : ((BM == 64) ? 2 : 1);
  constexpr int WN_WARPS = NWARP / WM_WARPS;
  constexpr int MI = (BM / WM_WARPS) / 16;
  constexpr int NJ = (BN / WN_WARPS) / 16;
  constexpr int R_STEP = NTHR >> 2;
  constexpr int PB = BN / R_STEP;
  constexpr int BK = 64;
  constexpr uint32_t SA_B = (uint32_t)(BM * BK);
  constexpr uint32_t SB_B = (uint32_t)(BN * BK);
  constexpr uint32_t STAGE_B = SA_B + SB_B;
  constexpr uint32_t RING_B = (uint32_t)ST * STAGE_B;
  constexpr int EPI_ROWS = WM_WARPS * 16;
  constexpr int EPI_LD = BN + 4;
  constexpr bool USE_DYN = (BM == 128 && BN == 128);

  const int tile = TILE_X ? (int)blockIdx.x : (int)blockIdx.y;
  const int n0 = (TILE_X ? (int)blockIdx.y : (int)blockIdx.x) * BN;
  if constexpr (!SHARED) { if (tile >= *nTiles) return; }
  else { if ((size_t)tile * (size_t)BM >= sharedP) return; }
  const int e = SHARED ? 0 : tileExpert[tile];
  const int8_t* w3 = W3 + (long long)e * wStride;
  const float* w3s = W3s + (long long)e * (long long)N;

  extern __shared__ __align__(16) uint8_t dynSmem[];
  __shared__ __align__(16) int8_t staticSmem[USE_DYN ? 16 : (ST * (BM + BN) * BK)];
  int8_t* stagePtr = USE_DYN ? reinterpret_cast<int8_t*>(dynSmem) : staticSmem;
  float* epiPtr = reinterpret_cast<float*>(stagePtr);
  __shared__ int rows[BM];
  __shared__ float wts[SHARED ? BM : 1];

  const int tid = threadIdx.x;
  if (tid < BM) {
    const size_t s = (size_t)tile * (size_t)BM + (size_t)tid;
    if constexpr (SHARED) {
      const bool okS = (s < sharedP);
      rows[tid] = okS ? (int)s : -1;
      wts[tid] = (okS && (!valid || valid[s] != 0.f)) ? 1.f : 0.f;
    } else {
      rows[tid] = slotPos[s];
    }
  }
  __syncthreads();

  const int kc = (K + 63) >> 6;
  const int numGroups = (K + GRP - 1) / GRP;
  const uint32_t smBase = su32(stagePtr);
  const int r0 = tid >> 2, c16 = (tid & 3) << 4;
  const uint32_t dA0 = smBase + (uint32_t)sw64B(r0, c16);

  constexpr int PA = (BM >= R_STEP) ? (BM / R_STEP) : 1;
  uint32_t okMask = 0u;
  if constexpr (BM >= R_STEP) {
#pragma unroll
    for (int p = 0; p < PA; ++p) if (rows[r0 + p * R_STEP] >= 0) okMask |= (1u << p);
  } else {
    if (r0 < BM && rows[r0] >= 0) okMask = 1u;
  }
#pragma unroll
  for (int p = 0; p < PB; ++p) if (n0 + r0 + p * R_STEP < N) okMask |= (1u << (8 + p));

  const int8_t* hbTilePtr = Hb + (size_t)tile * (size_t)BM * (size_t)K;
  const int aThrOff = (r0 < BM ? r0 : 0) * K + c16;
  const int bThrOff = ((n0 + r0 < N) ? (n0 + r0) : 0) * K + c16;
  const int stepOff = R_STEP * K;

  auto nextOff = [](uint32_t o) -> uint32_t { o += STAGE_B; return (o == RING_B) ? 0u : o; };
  auto issue = [&](uint32_t stByte, int k) {
    const int kOff = k * 64;
    const bool kIn = (GRP == 64) ? true : (kOff + c16 < K);
    if constexpr (BM >= R_STEP) {
#pragma unroll
      for (int p = 0; p < PA; ++p)
        cp16(dA0 + stByte + (uint32_t)(p * R_STEP * 64), hbTilePtr + (size_t)(aThrOff + p * stepOff + kOff), (((okMask >> p) & 1u) != 0u) && kIn);
    } else {
      if (r0 < BM) cp16(dA0 + stByte, hbTilePtr + (size_t)(aThrOff + kOff), ((okMask & 1u) != 0u) && kIn);
    }
#pragma unroll
    for (int p = 0; p < PB; ++p) {
      const bool ok = (((okMask >> (8 + p)) & 1u) != 0u) && kIn;
      const int offB = ok ? (bThrOff + p * stepOff + kOff) : 0;
      cp16(dA0 + SA_B + stByte + (uint32_t)(p * R_STEP * 64), w3 + (size_t)offB, ok);
    }
  };

  float facc[MI][2 * NJ][4] = {};
  uint32_t wrOff = 0u, rdOff = 0u;
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) {
    if (s < kc) { issue(wrOff, s); wrOff = nextOff(wrOff); }
    cp_commit();
  }

  const int warp = tid >> 5, lane = tid & 31;
  const int wm = warp % WM_WARPS, wn = warp / WM_WARPS;
  const int aRow0 = wm * (MI * 16) + (lane & 15), aCol = (lane >> 4) << 4;
  const int bRow0 = wn * (NJ * 16) + (lane & 7) + ((lane >> 4) << 3), bCol = ((lane >> 3) & 1) << 4;
  const uint32_t aOff0 = smBase + (uint32_t)sw64B(aRow0, aCol);
  const uint32_t bOff0 = smBase + SA_B + (uint32_t)sw64B(bRow0, bCol);
  const float* scTilePtr = hbScale + (size_t)tile * (size_t)BM + (wm * (MI * 16) + (lane >> 2));

#pragma unroll 1
  for (int k = 0; k < kc; ++k) {
    cp_wait<ST - 2>();
    __syncthreads();
    if (k + ST - 1 < kc) { issue(wrOff, k + ST - 1); wrOff = nextOff(wrOff); }
    cp_commit();

    const uint32_t a0 = aOff0 + rdOff;
    const uint32_t b0 = bOff0 + rdOff;
    if constexpr (GRP == 64 && BM == 128 && BN == 128) {
      const float* scBase = scTilePtr + (size_t)k * hbStride;
      float sA[MI][2];
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        sA[mi][0] = __ldg(scBase + (size_t)(mi * 16));
        sA[mi][1] = __ldg(scBase + (size_t)(mi * 16 + 8));
      }
#pragma unroll 1
      for (int sub = 0; sub < 2; ++sub) {
        const uint32_t x32 = (uint32_t)(sub * 32);
        uint32_t af[MI][4];
#pragma unroll
        for (int mi = 0; mi < MI; ++mi) ldsm4(af[mi], (a0 ^ x32) + (uint32_t)(mi * 1024));
#pragma unroll
        for (int nj = 0; nj < NJ; ++nj) {
          uint32_t bf[4];
          ldsm4(bf, (b0 ^ x32) + (uint32_t)(nj * 1024));
#pragma unroll
          for (int mi = 0; mi < MI; ++mi) {
            int ic0[4] = {0, 0, 0, 0};
            int ic1[4] = {0, 0, 0, 0};
            mmaS8(ic0, af[mi], bf[0], bf[1]);
            mmaS8(ic1, af[mi], bf[2], bf[3]);
            facc[mi][2 * nj][0]     = fmaf(fi64Fast(ic0[0]), sA[mi][0], facc[mi][2 * nj][0]);
            facc[mi][2 * nj][1]     = fmaf(fi64Fast(ic0[1]), sA[mi][0], facc[mi][2 * nj][1]);
            facc[mi][2 * nj][2]     = fmaf(fi64Fast(ic0[2]), sA[mi][1], facc[mi][2 * nj][2]);
            facc[mi][2 * nj][3]     = fmaf(fi64Fast(ic0[3]), sA[mi][1], facc[mi][2 * nj][3]);
            facc[mi][2 * nj + 1][0] = fmaf(fi64Fast(ic1[0]), sA[mi][0], facc[mi][2 * nj + 1][0]);
            facc[mi][2 * nj + 1][1] = fmaf(fi64Fast(ic1[1]), sA[mi][0], facc[mi][2 * nj + 1][1]);
            facc[mi][2 * nj + 1][2] = fmaf(fi64Fast(ic1[2]), sA[mi][1], facc[mi][2 * nj + 1][2]);
            facc[mi][2 * nj + 1][3] = fmaf(fi64Fast(ic1[3]), sA[mi][1], facc[mi][2 * nj + 1][3]);
          }
        }
      }
    } else if constexpr (GRP == 64) {
      const float* scBase = scTilePtr + (size_t)k * hbStride;
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        const float sa0 = __ldg(scBase + (size_t)(mi * 16));
        const float sa1 = __ldg(scBase + (size_t)(mi * 16 + 8));
        uint32_t af0[4], af1[4];
        ldsm4(af0, a0 + (uint32_t)(mi * 1024));
        ldsm4(af1, (a0 ^ 32u) + (uint32_t)(mi * 1024));
#pragma unroll
        for (int nj = 0; nj < NJ; ++nj) {
          uint32_t bf[4];
          int ic0[4] = {0, 0, 0, 0};
          int ic1[4] = {0, 0, 0, 0};
          ldsm4(bf, b0 + (uint32_t)(nj * 1024));
          mmaS8(ic0, af0, bf[0], bf[1]);
          mmaS8(ic1, af0, bf[2], bf[3]);
          ldsm4(bf, (b0 ^ 32u) + (uint32_t)(nj * 1024));
          mmaS8(ic0, af1, bf[0], bf[1]);
          mmaS8(ic1, af1, bf[2], bf[3]);
#if LF_OFOLD_MOE_LP
          facc[mi][2 * nj][0]     = fmaf(fi64Fast(ic0[0]), sa0, facc[mi][2 * nj][0]);
          facc[mi][2 * nj][1]     = fmaf(fi64Fast(ic0[1]), sa0, facc[mi][2 * nj][1]);
          facc[mi][2 * nj][2]     = fmaf(fi64Fast(ic0[2]), sa1, facc[mi][2 * nj][2]);
          facc[mi][2 * nj][3]     = fmaf(fi64Fast(ic0[3]), sa1, facc[mi][2 * nj][3]);
          facc[mi][2 * nj + 1][0] = fmaf(fi64Fast(ic1[0]), sa0, facc[mi][2 * nj + 1][0]);
          facc[mi][2 * nj + 1][1] = fmaf(fi64Fast(ic1[1]), sa0, facc[mi][2 * nj + 1][1]);
          facc[mi][2 * nj + 1][2] = fmaf(fi64Fast(ic1[2]), sa1, facc[mi][2 * nj + 1][2]);
          facc[mi][2 * nj + 1][3] = fmaf(fi64Fast(ic1[3]), sa1, facc[mi][2 * nj + 1][3]);
#else
          facc[mi][2 * nj][0]     = fmaf((float)ic0[0], sa0, facc[mi][2 * nj][0]);
          facc[mi][2 * nj][1]     = fmaf((float)ic0[1], sa0, facc[mi][2 * nj][1]);
          facc[mi][2 * nj][2]     = fmaf((float)ic0[2], sa1, facc[mi][2 * nj][2]);
          facc[mi][2 * nj][3]     = fmaf((float)ic0[3], sa1, facc[mi][2 * nj][3]);
          facc[mi][2 * nj + 1][0] = fmaf((float)ic1[0], sa0, facc[mi][2 * nj + 1][0]);
          facc[mi][2 * nj + 1][1] = fmaf((float)ic1[1], sa0, facc[mi][2 * nj + 1][1]);
          facc[mi][2 * nj + 1][2] = fmaf((float)ic1[2], sa1, facc[mi][2 * nj + 1][2]);
          facc[mi][2 * nj + 1][3] = fmaf((float)ic1[3], sa1, facc[mi][2 * nj + 1][3]);
#endif
        }
      }
    } else {
      const int g0Idx = k * 2;
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int gIdx = g0Idx + sub;
        if (gIdx < numGroups) {
          float sA[MI][2];
          const float* scBase = scTilePtr + (size_t)gIdx * hbStride;
#pragma unroll
          for (int mi = 0; mi < MI; ++mi) {
            sA[mi][0] = __ldg(scBase + (size_t)(mi * 16));
            sA[mi][1] = __ldg(scBase + (size_t)(mi * 16 + 8));
          }
          const uint32_t x32 = (uint32_t)(sub * 32);
          uint32_t af[MI][4];
#pragma unroll
          for (int mi = 0; mi < MI; ++mi) ldsm4(af[mi], (a0 ^ x32) + (uint32_t)(mi * 1024));
#pragma unroll
          for (int nj = 0; nj < NJ; ++nj) {
            uint32_t bf[4];
            ldsm4(bf, (b0 ^ x32) + (uint32_t)(nj * 1024));
#pragma unroll
            for (int mi = 0; mi < MI; ++mi) {
              const float sa0 = sA[mi][0], sa1 = sA[mi][1];
              int ic0[4] = {0, 0, 0, 0};
              int ic1[4] = {0, 0, 0, 0};
              mmaS8(ic0, af[mi], bf[0], bf[1]);
              mmaS8(ic1, af[mi], bf[2], bf[3]);
              facc[mi][2 * nj][0]     = fmaf(fi64Fast(ic0[0]), sa0, facc[mi][2 * nj][0]);
              facc[mi][2 * nj][1]     = fmaf(fi64Fast(ic0[1]), sa0, facc[mi][2 * nj][1]);
              facc[mi][2 * nj][2]     = fmaf(fi64Fast(ic0[2]), sa1, facc[mi][2 * nj][2]);
              facc[mi][2 * nj][3]     = fmaf(fi64Fast(ic0[3]), sa1, facc[mi][2 * nj][3]);
              facc[mi][2 * nj + 1][0] = fmaf(fi64Fast(ic1[0]), sa0, facc[mi][2 * nj + 1][0]);
              facc[mi][2 * nj + 1][1] = fmaf(fi64Fast(ic1[1]), sa0, facc[mi][2 * nj + 1][1]);
              facc[mi][2 * nj + 1][2] = fmaf(fi64Fast(ic1[2]), sa1, facc[mi][2 * nj + 1][2]);
              facc[mi][2 * nj + 1][3] = fmaf(fi64Fast(ic1[3]), sa1, facc[mi][2 * nj + 1][3]);
            }
          }
        }
      }
    }
    rdOff = nextOff(rdOff);
  }
  cp_wait<0>();
  __syncthreads();

  const int g = lane >> 2, tig = lane & 3;
  const bool fullN = (n0 + BN <= N);
#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
    const int rA = wm * 16 + g, rB = rA + 8;
#pragma unroll
    for (int nj = 0; nj < 2 * NJ; ++nj) {
      const int col = wn * (NJ * 16) + nj * 8 + tig * 2;
      epiPtr[rA * EPI_LD + col]     = facc[mi][nj][0];
      epiPtr[rA * EPI_LD + col + 1] = facc[mi][nj][1];
      epiPtr[rB * EPI_LD + col]     = facc[mi][nj][2];
      epiPtr[rB * EPI_LD + col + 1] = facc[mi][nj][3];
    }
    __syncthreads();
    if constexpr (BN == 128) {
      const float4 wv = fullN ? __ldg(reinterpret_cast<const float4*>(w3s + n0 + lane * 4))
                              : make_float4((n0 + lane * 4 + 0 < N) ? __ldg(w3s + n0 + lane * 4 + 0) : 0.f,
                                            (n0 + lane * 4 + 1 < N) ? __ldg(w3s + n0 + lane * 4 + 1) : 0.f,
                                            (n0 + lane * 4 + 2 < N) ? __ldg(w3s + n0 + lane * 4 + 2) : 0.f,
                                            (n0 + lane * 4 + 3 < N) ? __ldg(w3s + n0 + lane * 4 + 3) : 0.f);
      for (int rl = warp; rl < EPI_ROWS; rl += NWARP) {
        const int gr = (rl >> 4) * (MI * 16) + mi * 16 + (rl & 15);
        if (rows[gr] < 0) continue;
        const size_t s = (size_t)tile * (size_t)BM + (size_t)gr;
        float4 ov = make_float4(0.f, 0.f, 0.f, 0.f);
        bool keep = true;
        if constexpr (SHARED) keep = (wts[gr] != 0.f);
        if (keep) {
          const float4 ev = *reinterpret_cast<const float4*>(&epiPtr[rl * EPI_LD + lane * 4]);
          ov = make_float4(ev.x * wv.x, ev.y * wv.y, ev.z * wv.z, ev.w * wv.w);
        }
        if (fullN || n0 + lane * 4 < N) {
          if constexpr (OUT_HALF) {
            const half2 h0 = __floats2half2_rn(ov.x, ov.y), h1 = __floats2half2_rn(ov.z, ov.w);
            uint2 u; u.x = *reinterpret_cast<const uint32_t*>(&h0); u.y = *reinterpret_cast<const uint32_t*>(&h1);
            *reinterpret_cast<uint2*>(static_cast<half*>(outPtr) + s * (size_t)N + n0 + lane * 4) = u;
          } else {
            *reinterpret_cast<float4*>(static_cast<float*>(outPtr) + s * (size_t)N + n0 + lane * 4) = ov;
          }
        }
      }
    } else {
      const float2 wv = fullN ? __ldg(reinterpret_cast<const float2*>(w3s + n0 + lane * 2))
                              : make_float2((n0 + lane * 2 + 0 < N) ? __ldg(w3s + n0 + lane * 2 + 0) : 0.f,
                                            (n0 + lane * 2 + 1 < N) ? __ldg(w3s + n0 + lane * 2 + 1) : 0.f);
      for (int rl = warp; rl < EPI_ROWS; rl += NWARP) {
        const int gr = (rl >> 4) * (MI * 16) + mi * 16 + (rl & 15);
        if (rows[gr] < 0) continue;
        const size_t s = (size_t)tile * (size_t)BM + (size_t)gr;
        float2 ov = make_float2(0.f, 0.f);
        bool keep = true;
        if constexpr (SHARED) keep = (wts[gr] != 0.f);
        if (keep) {
          const float2 ev = *reinterpret_cast<const float2*>(&epiPtr[rl * EPI_LD + lane * 2]);
          ov = make_float2(ev.x * wv.x, ev.y * wv.y);
        }
        if (fullN || n0 + lane * 2 < N) {
          if constexpr (OUT_HALF) {
            const half2 h0 = __floats2half2_rn(ov.x, ov.y);
            *reinterpret_cast<uint32_t*>(static_cast<half*>(outPtr) + s * (size_t)N + n0 + lane * 2) =
                *reinterpret_cast<const uint32_t*>(&h0);
          } else {
            *reinterpret_cast<float2*>(static_cast<float*>(outPtr) + s * (size_t)N + n0 + lane * 2) = ov;
          }
        }
      }
    }
    if (mi + 1 < MI) __syncthreads();
  }
#else
  (void)Hb; (void)hbScale; (void)hbStride; (void)slotPos; (void)W3; (void)W3s;
  (void)wStride; (void)N; (void)K; (void)tileExpert; (void)nTiles; (void)sharedP; (void)valid; (void)outPtr;
  __trap();
#endif
}
#else
;
#endif

#if LF_OFOLD_MOE80_W6 && LF_OFOLD_MOE_ZEROYBH
inline constexpr float ZEROYBH_SCALE = 32768.0f;            // Q15 (2^15, res 3.05e-5, 32x finer than FP16 YbH)
inline constexpr float ZEROYBH_INV_SCALE = 1.0f / 32768.0f;
inline constexpr float ZEROYBH_MAX_VAL = 8192.0f;           // 7 * 8192 * 32768 = 1.879e9 < INT32_MAX
inline constexpr int32_t ZEROYBH_MAX_Q = (int32_t)(ZEROYBH_MAX_VAL * ZEROYBH_SCALE);
static_assert((int64_t)TOPK * (int64_t)ZEROYBH_MAX_Q <= INT32_MAX, "Q15 int32 atomic headroom");
#if LF_OFOLD_MOE_ZEROYBH_Q15_65504
inline constexpr float ZEROYBH_HALF_MAX = 65504.0f;       // max finite IEEE-754 FP16
inline constexpr float ZEROYBH_Q15_MAX_F = 2147483520.0f; // largest float <= INT32_MAX
inline constexpr int32_t ZEROYBH_Q15_MAX_I32 = 2147483520;
// With nonnegative routing weights summing to <= 1 + 1/4096, bound the
// absolute sum, so every atomic order fits. Allow 64 Q15 units per product
// (half a float ULP just below 2^31) and one for rounding to an integer.
static_assert((double)ZEROYBH_HALF_MAX * ZEROYBH_SCALE * (1.0 + 1.0 / 4096) + 65.0 * TOPK <= INT32_MAX,
              "Q15 headroom including normalization and rounding");
static_assert((int64_t)ZEROYBH_Q15_MAX_I32 <= (int64_t)INT32_MAX,
              "Q15 65504 clamp fits signed int32");
#endif

// Keeps assign80K untouched for moe120_mx8; additionally records routing weight wsel[t] into slotW[s].
__global__ void __launch_bounds__(128)
assign80W6ZeroYbhK(int* __restrict__ sel, const float* __restrict__ wsel,
                   const int* __restrict__ offset, int* __restrict__ cursor,
                   int* __restrict__ slotPos, float* __restrict__ slotW, uint32_t tot)
#if LF_OFOLD_OWN(9)
{
  __shared__ int sCnt[NE];
  __shared__ int sBase[NE];
  const int tid = threadIdx.x;
  if (tid < NE) sCnt[tid] = 0;
  __syncthreads();

  const uint32_t t = (uint32_t)blockIdx.x * 128u + (uint32_t)tid;
  int e = -1;
  int loc = 0;
  if (t < tot) {
    e = sel[t];
    if (e >= 0) loc = atomicAdd(&sCnt[e], 1);
  }
  __syncthreads();
  if (tid < NE && sCnt[tid]) {
    sBase[tid] = offset[tid] + atomicAdd(&cursor[tid], sCnt[tid]);
  }
  __syncthreads();
  if (e >= 0) {
    const int s = sBase[e] + loc;
    slotPos[s] = (int)(t / (uint32_t)TOPK);
    slotW[s] = wsel[t];
    sel[t] = s;
  }
}
#else
;
#endif

// Zero-YbH W6 INT8 Down:
//   SHARED=false: routed experts accumulate Q15 int32 into op via coalesced red.global.add.s32 (128B/warp).
//   SHARED=true:  runs AFTER routed, reads op as int32, adds shared output in f32, writes final float* op.
// Preserves 2 CTAs/SM under sm_89's 50,176 B/CTA SMEM cliff by staging sWts[BM] in dead stage SMEM after cp_wait<0>.
template <int BM, int BN, int ST, int GRP, bool SHARED, bool TILE_X>
__global__ void __launch_bounds__((BM == 128 || (BM == 64 && BN == 128)) ? 256 : 128, 2)
groupedDown80I8W6ZeroYbhK(const int8_t* __restrict__ Hb, const float* __restrict__ hbScale, size_t hbStride,
                          const int* __restrict__ slotPos, const float* __restrict__ slotW,
                          const int8_t* __restrict__ W3, const float* __restrict__ W3s,
                          long long wStride, int N, int K,
                          const int* __restrict__ tileExpert, const int* __restrict__ nTiles,
                          size_t sharedP, const float* __restrict__ valid,
                          int* __restrict__ dOvf, uint32_t* __restrict__ nfClass, void* __restrict__ outPtr)
#if LF_OFOLD_OWN(9)
{
  if constexpr (skipMoeW6) LF_TRAP
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int NTHR = (BM == 128 || (BM == 64 && BN == 128)) ? 256 : 128;
  constexpr int NWARP = NTHR >> 5;
  constexpr int WM_WARPS = (BM == 128) ? 4 : ((BM == 64) ? 2 : 1);
  constexpr int WN_WARPS = NWARP / WM_WARPS;
  constexpr int MI = (BM / WM_WARPS) / 16;
  constexpr int NJ = (BN / WN_WARPS) / 16;
  constexpr int R_STEP = NTHR >> 2;
  constexpr int PB = BN / R_STEP;
  constexpr int BK = 64;
  constexpr uint32_t SA_B = (uint32_t)(BM * BK);
  constexpr uint32_t SB_B = (uint32_t)(BN * BK);
  constexpr uint32_t STAGE_B = SA_B + SB_B;
  constexpr uint32_t RING_B = (uint32_t)ST * STAGE_B;
  constexpr int EPI_ROWS = WM_WARPS * 16;
  constexpr int EPI_LD = BN + 4;
  constexpr bool USE_DYN = (BM == 128 && BN == 128);
  constexpr size_t STAGE_BYTES = USE_DYN ? 49152u : (size_t)(ST * (BM + BN) * BK);
  static_assert((size_t)EPI_ROWS * (size_t)EPI_LD * sizeof(float) + (size_t)BM * sizeof(float) <= STAGE_BYTES,
                "sWts must fit inside dead stage SMEM");

  const int tile = TILE_X ? (int)blockIdx.x : (int)blockIdx.y;
  const int n0 = (TILE_X ? (int)blockIdx.y : (int)blockIdx.x) * BN;
  if constexpr (!SHARED) { if (tile >= *nTiles) return; }
  else { if ((size_t)tile * (size_t)BM >= sharedP) return; }
  const int e = SHARED ? 0 : tileExpert[tile];
  const int8_t* w3 = W3 + (long long)e * wStride;
  const float* w3s = W3s + (long long)e * (long long)N;

  extern __shared__ __align__(16) uint8_t dynSmem[];
  __shared__ __align__(16) int8_t staticSmem[USE_DYN ? 16 : (ST * (BM + BN) * BK)];
  int8_t* stagePtr = USE_DYN ? reinterpret_cast<int8_t*>(dynSmem) : staticSmem;
  float* epiPtr = reinterpret_cast<float*>(stagePtr);
  __shared__ int rows[BM];
  __shared__ float wts[SHARED ? BM : 1];

  const int tid = threadIdx.x;
  if (tid < BM) {
    const size_t s = (size_t)tile * (size_t)BM + (size_t)tid;
    if constexpr (SHARED) {
      const bool okS = (s < sharedP);
      rows[tid] = okS ? (int)s : -1;
      wts[tid] = (okS && (!valid || valid[s] != 0.f)) ? 1.f : 0.f;
    } else {
      rows[tid] = slotPos[s];
    }
  }
  __syncthreads();

  const int kc = (K + 63) >> 6;
  const int numGroups = (K + GRP - 1) / GRP;
  const uint32_t smBase = su32(stagePtr);
  const int r0 = tid >> 2, c16 = (tid & 3) << 4;
  const uint32_t dA0 = smBase + (uint32_t)sw64B(r0, c16);

  constexpr int PA = (BM >= R_STEP) ? (BM / R_STEP) : 1;
  uint32_t okMask = 0u;
  if constexpr (BM >= R_STEP) {
#pragma unroll
    for (int p = 0; p < PA; ++p) if (rows[r0 + p * R_STEP] >= 0) okMask |= (1u << p);
  } else {
    if (r0 < BM && rows[r0] >= 0) okMask = 1u;
  }
#pragma unroll
  for (int p = 0; p < PB; ++p) if (n0 + r0 + p * R_STEP < N) okMask |= (1u << (8 + p));

  const int8_t* hbTilePtr = Hb + (size_t)tile * (size_t)BM * (size_t)K;
  const int aThrOff = (r0 < BM ? r0 : 0) * K + c16;
  const int bThrOff = ((n0 + r0 < N) ? (n0 + r0) : 0) * K + c16;
  const int stepOff = R_STEP * K;

  auto nextOff = [](uint32_t o) -> uint32_t { o += STAGE_B; return (o == RING_B) ? 0u : o; };
  auto issue = [&](uint32_t stByte, int k) {
    const int kOff = k * 64;
    const bool kIn = (GRP == 64) ? true : (kOff + c16 < K);
    if constexpr (BM >= R_STEP) {
#pragma unroll
      for (int p = 0; p < PA; ++p)
        cp16(dA0 + stByte + (uint32_t)(p * R_STEP * 64), hbTilePtr + (size_t)(aThrOff + p * stepOff + kOff), (((okMask >> p) & 1u) != 0u) && kIn);
    } else {
      if (r0 < BM) cp16(dA0 + stByte, hbTilePtr + (size_t)(aThrOff + kOff), ((okMask & 1u) != 0u) && kIn);
    }
#pragma unroll
    for (int p = 0; p < PB; ++p) {
      const bool ok = (((okMask >> (8 + p)) & 1u) != 0u) && kIn;
      const int offB = ok ? (bThrOff + p * stepOff + kOff) : 0;
      cp16(dA0 + SA_B + stByte + (uint32_t)(p * R_STEP * 64), w3 + (size_t)offB, ok);
    }
  };

  float facc[MI][2 * NJ][4] = {};
  uint32_t wrOff = 0u, rdOff = 0u;
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) {
    if (s < kc) { issue(wrOff, s); wrOff = nextOff(wrOff); }
    cp_commit();
  }

  const int warp = tid >> 5, lane = tid & 31;
  const int wm = warp % WM_WARPS, wn = warp / WM_WARPS;
  const int aRow0 = wm * (MI * 16) + (lane & 15), aCol = (lane >> 4) << 4;
  const int bRow0 = wn * (NJ * 16) + (lane & 7) + ((lane >> 4) << 3), bCol = ((lane >> 3) & 1) << 4;
  const uint32_t aOff0 = smBase + (uint32_t)sw64B(aRow0, aCol);
  const uint32_t bOff0 = smBase + SA_B + (uint32_t)sw64B(bRow0, bCol);
  const float* scTilePtr = hbScale + (size_t)tile * (size_t)BM + (wm * (MI * 16) + (lane >> 2));

#pragma unroll 1
  for (int k = 0; k < kc; ++k) {
    cp_wait<ST - 2>();
    __syncthreads();
    if (k + ST - 1 < kc) { issue(wrOff, k + ST - 1); wrOff = nextOff(wrOff); }
    cp_commit();

    const uint32_t a0 = aOff0 + rdOff;
    const uint32_t b0 = bOff0 + rdOff;
    if constexpr (GRP == 64 && BM == 128 && BN == 128) {
      const float* scBase = scTilePtr + (size_t)k * hbStride;
      float sA[MI][2];
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        sA[mi][0] = __ldg(scBase + (size_t)(mi * 16));
        sA[mi][1] = __ldg(scBase + (size_t)(mi * 16 + 8));
      }
#pragma unroll 1
      for (int sub = 0; sub < 2; ++sub) {
        const uint32_t x32 = (uint32_t)(sub * 32);
        uint32_t af[MI][4];
#pragma unroll
        for (int mi = 0; mi < MI; ++mi) ldsm4(af[mi], (a0 ^ x32) + (uint32_t)(mi * 1024));
#pragma unroll
        for (int nj = 0; nj < NJ; ++nj) {
          uint32_t bf[4];
          ldsm4(bf, (b0 ^ x32) + (uint32_t)(nj * 1024));
#pragma unroll
          for (int mi = 0; mi < MI; ++mi) {
            int ic0[4] = {0, 0, 0, 0};
            int ic1[4] = {0, 0, 0, 0};
            mmaS8(ic0, af[mi], bf[0], bf[1]);
            mmaS8(ic1, af[mi], bf[2], bf[3]);
            facc[mi][2 * nj][0]     = fmaf(fi64Fast(ic0[0]), sA[mi][0], facc[mi][2 * nj][0]);
            facc[mi][2 * nj][1]     = fmaf(fi64Fast(ic0[1]), sA[mi][0], facc[mi][2 * nj][1]);
            facc[mi][2 * nj][2]     = fmaf(fi64Fast(ic0[2]), sA[mi][1], facc[mi][2 * nj][2]);
            facc[mi][2 * nj][3]     = fmaf(fi64Fast(ic0[3]), sA[mi][1], facc[mi][2 * nj][3]);
            facc[mi][2 * nj + 1][0] = fmaf(fi64Fast(ic1[0]), sA[mi][0], facc[mi][2 * nj + 1][0]);
            facc[mi][2 * nj + 1][1] = fmaf(fi64Fast(ic1[1]), sA[mi][0], facc[mi][2 * nj + 1][1]);
            facc[mi][2 * nj + 1][2] = fmaf(fi64Fast(ic1[2]), sA[mi][1], facc[mi][2 * nj + 1][2]);
            facc[mi][2 * nj + 1][3] = fmaf(fi64Fast(ic1[3]), sA[mi][1], facc[mi][2 * nj + 1][3]);
          }
        }
      }
    } else if constexpr (GRP == 64) {
      const float* scBase = scTilePtr + (size_t)k * hbStride;
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        const float sa0 = __ldg(scBase + (size_t)(mi * 16));
        const float sa1 = __ldg(scBase + (size_t)(mi * 16 + 8));
        uint32_t af0[4], af1[4];
        ldsm4(af0, a0 + (uint32_t)(mi * 1024));
        ldsm4(af1, (a0 ^ 32u) + (uint32_t)(mi * 1024));
#pragma unroll
        for (int nj = 0; nj < NJ; ++nj) {
          uint32_t bf[4];
          int ic0[4] = {0, 0, 0, 0};
          int ic1[4] = {0, 0, 0, 0};
          ldsm4(bf, b0 + (uint32_t)(nj * 1024));
          mmaS8(ic0, af0, bf[0], bf[1]);
          mmaS8(ic1, af0, bf[2], bf[3]);
          ldsm4(bf, (b0 ^ 32u) + (uint32_t)(nj * 1024));
          mmaS8(ic0, af1, bf[0], bf[1]);
          mmaS8(ic1, af1, bf[2], bf[3]);
#if LF_OFOLD_MOE_LP
          facc[mi][2 * nj][0]     = fmaf(fi64Fast(ic0[0]), sa0, facc[mi][2 * nj][0]);
          facc[mi][2 * nj][1]     = fmaf(fi64Fast(ic0[1]), sa0, facc[mi][2 * nj][1]);
          facc[mi][2 * nj][2]     = fmaf(fi64Fast(ic0[2]), sa1, facc[mi][2 * nj][2]);
          facc[mi][2 * nj][3]     = fmaf(fi64Fast(ic0[3]), sa1, facc[mi][2 * nj][3]);
          facc[mi][2 * nj + 1][0] = fmaf(fi64Fast(ic1[0]), sa0, facc[mi][2 * nj + 1][0]);
          facc[mi][2 * nj + 1][1] = fmaf(fi64Fast(ic1[1]), sa0, facc[mi][2 * nj + 1][1]);
          facc[mi][2 * nj + 1][2] = fmaf(fi64Fast(ic1[2]), sa1, facc[mi][2 * nj + 1][2]);
          facc[mi][2 * nj + 1][3] = fmaf(fi64Fast(ic1[3]), sa1, facc[mi][2 * nj + 1][3]);
#else
          facc[mi][2 * nj][0]     = fmaf((float)ic0[0], sa0, facc[mi][2 * nj][0]);
          facc[mi][2 * nj][1]     = fmaf((float)ic0[1], sa0, facc[mi][2 * nj][1]);
          facc[mi][2 * nj][2]     = fmaf((float)ic0[2], sa1, facc[mi][2 * nj][2]);
          facc[mi][2 * nj][3]     = fmaf((float)ic0[3], sa1, facc[mi][2 * nj][3]);
          facc[mi][2 * nj + 1][0] = fmaf((float)ic1[0], sa0, facc[mi][2 * nj + 1][0]);
          facc[mi][2 * nj + 1][1] = fmaf((float)ic1[1], sa0, facc[mi][2 * nj + 1][1]);
          facc[mi][2 * nj + 1][2] = fmaf((float)ic1[2], sa1, facc[mi][2 * nj + 1][2]);
          facc[mi][2 * nj + 1][3] = fmaf((float)ic1[3], sa1, facc[mi][2 * nj + 1][3]);
#endif
        }
      }
    } else {
      const int g0Idx = k * 2;
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int gIdx = g0Idx + sub;
        if (gIdx < numGroups) {
          float sA[MI][2];
          const float* scBase = scTilePtr + (size_t)gIdx * hbStride;
#pragma unroll
          for (int mi = 0; mi < MI; ++mi) {
            sA[mi][0] = __ldg(scBase + (size_t)(mi * 16));
            sA[mi][1] = __ldg(scBase + (size_t)(mi * 16 + 8));
          }
          const uint32_t x32 = (uint32_t)(sub * 32);
          uint32_t af[MI][4];
#pragma unroll
          for (int mi = 0; mi < MI; ++mi) ldsm4(af[mi], (a0 ^ x32) + (uint32_t)(mi * 1024));
#pragma unroll
          for (int nj = 0; nj < NJ; ++nj) {
            uint32_t bf[4];
            ldsm4(bf, (b0 ^ x32) + (uint32_t)(nj * 1024));
#pragma unroll
            for (int mi = 0; mi < MI; ++mi) {
              const float sa0 = sA[mi][0], sa1 = sA[mi][1];
              int ic0[4] = {0, 0, 0, 0};
              int ic1[4] = {0, 0, 0, 0};
              mmaS8(ic0, af[mi], bf[0], bf[1]);
              mmaS8(ic1, af[mi], bf[2], bf[3]);
              facc[mi][2 * nj][0]     = fmaf(fi64Fast(ic0[0]), sa0, facc[mi][2 * nj][0]);
              facc[mi][2 * nj][1]     = fmaf(fi64Fast(ic0[1]), sa0, facc[mi][2 * nj][1]);
              facc[mi][2 * nj][2]     = fmaf(fi64Fast(ic0[2]), sa1, facc[mi][2 * nj][2]);
              facc[mi][2 * nj][3]     = fmaf(fi64Fast(ic0[3]), sa1, facc[mi][2 * nj][3]);
              facc[mi][2 * nj + 1][0] = fmaf(fi64Fast(ic1[0]), sa0, facc[mi][2 * nj + 1][0]);
              facc[mi][2 * nj + 1][1] = fmaf(fi64Fast(ic1[1]), sa0, facc[mi][2 * nj + 1][1]);
              facc[mi][2 * nj + 1][2] = fmaf(fi64Fast(ic1[2]), sa1, facc[mi][2 * nj + 1][2]);
              facc[mi][2 * nj + 1][3] = fmaf(fi64Fast(ic1[3]), sa1, facc[mi][2 * nj + 1][3]);
            }
          }
        }
      }
    }
    rdOff = nextOff(rdOff);
  }
  cp_wait<0>();
  __syncthreads();

  float* sWts = epiPtr + (size_t)EPI_ROWS * (size_t)EPI_LD;
  if constexpr (!SHARED) {
    if (tid < BM) {
      const size_t s = (size_t)tile * (size_t)BM + (size_t)tid;
      sWts[tid] = (rows[tid] >= 0) ? slotW[s] : 0.f;
    }
  }

  const int g = lane >> 2, tig = lane & 3;
  const bool fullN = (n0 + BN <= N);
  constexpr int N_IT = BN / 32;
  float w3sReg[SHARED ? 1 : N_IT];
  if constexpr (!SHARED) {
#pragma unroll
    for (int it = 0; it < N_IT; ++it) {
      const int c = n0 + it * 32 + lane;
      w3sReg[it] = (fullN || c < N) ? __ldg(w3s + c) : 0.f;
    }
  }

  const bool hasNf = SHARED && (dOvf != nullptr) && (nfClass != nullptr) && ((*dOvf & 1) != 0);
  auto applyNf = [](float v, uint32_t cls) -> float {
    if (cls == 1u) return v + __int_as_float(0x7f800000);
    if (cls == 2u) return v + __int_as_float(0xff800000);
    if (cls == 3u) return v + __int_as_float(0x7fc00000);
    return v;
  };

#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
    const int rA = wm * 16 + g, rB = rA + 8;
#pragma unroll
    for (int nj = 0; nj < 2 * NJ; ++nj) {
      const int col = wn * (NJ * 16) + nj * 8 + tig * 2;
      epiPtr[rA * EPI_LD + col]     = facc[mi][nj][0];
      epiPtr[rA * EPI_LD + col + 1] = facc[mi][nj][1];
      epiPtr[rB * EPI_LD + col]     = facc[mi][nj][2];
      epiPtr[rB * EPI_LD + col + 1] = facc[mi][nj][3];
    }
    __syncthreads();
    if constexpr (!SHARED) {
      for (int rl = warp; rl < EPI_ROWS; rl += NWARP) {
        const int gr = (rl >> 4) * (MI * 16) + mi * 16 + (rl & 15);
        const int rPos = rows[gr];
        if (rPos < 0) continue;
        const float wg = sWts[gr];
        int32_t* dstRow = reinterpret_cast<int32_t*>(outPtr) + (size_t)rPos * (size_t)N + n0;
        uint32_t* nfRow = nfClass ? (nfClass + (size_t)rPos * (size_t)(N >> 4)) : nullptr;
#pragma unroll
        for (int it = 0; it < N_IT; ++it) {
          const int cl = it * 32 + lane;
          const int gc = n0 + cl;
          if (fullN || gc < N) {
#if LF_OFOLD_MOE_ZEROYBH_Q15_65504
            const float u = epiPtr[rl * EPI_LD + cl] * w3sReg[it];
            float val;
            if (__builtin_expect(fabsf(u) <= ZEROYBH_HALF_MAX, 1)) {
              val = u * wg;
            } else {
              // Rare path: |u| > 65504, Inf, or NaN. Match YbH FP16 RN rounding BEFORE multiplying by wg
              // (65505..65519.99609375 -> 65504; >=65520 -> Inf; Inf * 0 -> NaN).
              val = __half2float(__float2half_rn(u)) * wg;
            }
            const float qf = val * ZEROYBH_SCALE;
            if (__builtin_expect(fabsf(qf) <= ZEROYBH_Q15_MAX_F, 1)) {
              const int32_t q = __float2int_rn(qf);
              if (q != 0) {
                asm volatile("red.global.add.s32 [%0], %1;" :: "l"(dstRow + cl), "r"(q) : "memory");
              }
            } else {
              const bool isNan = !(val == val);
              const bool isInf = !isNan && isinf(val);
              if (isNan || isInf) {
                const uint32_t cls = isNan ? 3u : (val > 0.f ? 1u : 2u);
                if (nfRow) atomicOr(nfRow + (gc >> 4), cls << ((gc & 15) * 2));
                if (dOvf) atomicOr(dOvf, 1);
              } else {
                const int32_t qClamp = (val > 0.f) ? ZEROYBH_Q15_MAX_I32 : -ZEROYBH_Q15_MAX_I32;
                asm volatile("red.global.add.s32 [%0], %1;" :: "l"(dstRow + cl), "r"(qClamp) : "memory");
                if (dOvf) atomicOr(dOvf, 2);
              }
            }
#else
            const float val = epiPtr[rl * EPI_LD + cl] * w3sReg[it] * wg;
            if (__builtin_expect(!(fabsf(val) <= ZEROYBH_MAX_VAL), 0)) {
              const bool isNan = !(val == val);
              const bool isInf = !isNan && isinf(val);
              if (isNan || isInf) {
                const uint32_t cls = isNan ? 3u : (val > 0.f ? 1u : 2u);
                if (nfRow) atomicOr(nfRow + (gc >> 4), cls << ((gc & 15) * 2));
                if (dOvf) atomicOr(dOvf, 1);
              } else {
                const int32_t qClamp = (val > 0.f) ? ZEROYBH_MAX_Q : -ZEROYBH_MAX_Q;
                asm volatile("red.global.add.s32 [%0], %1;" :: "l"(dstRow + cl), "r"(qClamp) : "memory");
                if (dOvf) atomicOr(dOvf, 2);
              }
            } else {
              const int32_t q = __float2int_rn(val * ZEROYBH_SCALE);
              if (q != 0) {
                asm volatile("red.global.add.s32 [%0], %1;" :: "l"(dstRow + cl), "r"(q) : "memory");
              }
            }
#endif
          }
        }
      }
    } else if constexpr (BN == 128) {
      const float4 wv = fullN ? __ldg(reinterpret_cast<const float4*>(w3s + n0 + lane * 4))
                              : make_float4((n0 + lane * 4 + 0 < N) ? __ldg(w3s + n0 + lane * 4 + 0) : 0.f,
                                            (n0 + lane * 4 + 1 < N) ? __ldg(w3s + n0 + lane * 4 + 1) : 0.f,
                                            (n0 + lane * 4 + 2 < N) ? __ldg(w3s + n0 + lane * 4 + 2) : 0.f,
                                            (n0 + lane * 4 + 3 < N) ? __ldg(w3s + n0 + lane * 4 + 3) : 0.f);
      const int gc = n0 + lane * 4;
      for (int rl = warp; rl < EPI_ROWS; rl += NWARP) {
        const int gr = (rl >> 4) * (MI * 16) + mi * 16 + (rl & 15);
        if (rows[gr] < 0) continue;
        const size_t s = (size_t)tile * (size_t)BM + (size_t)gr;
        float4 ov = make_float4(0.f, 0.f, 0.f, 0.f);
        const bool keep = (wts[gr] != 0.f);
        if (keep) {
          const float4 ev = *reinterpret_cast<const float4*>(&epiPtr[rl * EPI_LD + lane * 4]);
          ov = make_float4(ev.x * wv.x, ev.y * wv.y, ev.z * wv.z, ev.w * wv.w);
        }
        const bool inN = (fullN || gc < N);
        float4* dst4 = reinterpret_cast<float4*>(static_cast<float*>(outPtr) + s * (size_t)N + gc);
        if (inN && keep) {
          const int4 rI = *reinterpret_cast<const int4*>(dst4);
          ov.x += (float)rI.x * ZEROYBH_INV_SCALE;
          ov.y += (float)rI.y * ZEROYBH_INV_SCALE;
          ov.z += (float)rI.z * ZEROYBH_INV_SCALE;
          ov.w += (float)rI.w * ZEROYBH_INV_SCALE;
        }
        if (__builtin_expect(hasNf, 0)) {
          const size_t nfIdx = s * (size_t)(N >> 4) + (size_t)(gc >> 4);
          if (inN && keep) {
            const uint32_t w = nfClass[nfIdx] >> ((gc & 15) * 2);
            if (w & 0xffu) {
              ov.x = applyNf(ov.x, w & 3u);
              ov.y = applyNf(ov.y, (w >> 2) & 3u);
              ov.z = applyNf(ov.z, (w >> 4) & 3u);
              ov.w = applyNf(ov.w, (w >> 6) & 3u);
            }
          }
          __syncwarp();
          if (inN && ((lane & 3) == 0)) nfClass[nfIdx] = 0u;
        }
        if (inN) *dst4 = ov;
      }
    } else {
      const float2 wv = fullN ? __ldg(reinterpret_cast<const float2*>(w3s + n0 + lane * 2))
                              : make_float2((n0 + lane * 2 + 0 < N) ? __ldg(w3s + n0 + lane * 2 + 0) : 0.f,
                                            (n0 + lane * 2 + 1 < N) ? __ldg(w3s + n0 + lane * 2 + 1) : 0.f);
      const int gc = n0 + lane * 2;
      for (int rl = warp; rl < EPI_ROWS; rl += NWARP) {
        const int gr = (rl >> 4) * (MI * 16) + mi * 16 + (rl & 15);
        if (rows[gr] < 0) continue;
        const size_t s = (size_t)tile * (size_t)BM + (size_t)gr;
        float2 ov = make_float2(0.f, 0.f);
        const bool keep = (wts[gr] != 0.f);
        if (keep) {
          const float2 ev = *reinterpret_cast<const float2*>(&epiPtr[rl * EPI_LD + lane * 2]);
          ov = make_float2(ev.x * wv.x, ev.y * wv.y);
        }
        const bool inN = (fullN || gc < N);
        float2* dst2 = reinterpret_cast<float2*>(static_cast<float*>(outPtr) + s * (size_t)N + gc);
        if (inN && keep) {
          const int2 rI = *reinterpret_cast<const int2*>(dst2);
          ov.x += (float)rI.x * ZEROYBH_INV_SCALE;
          ov.y += (float)rI.y * ZEROYBH_INV_SCALE;
        }
        if (__builtin_expect(hasNf, 0)) {
          const size_t nfIdx = s * (size_t)(N >> 4) + (size_t)(gc >> 4);
          if (inN && keep) {
            const uint32_t w = nfClass[nfIdx] >> ((gc & 15) * 2);
            if (w & 0xfu) {
              ov.x = applyNf(ov.x, w & 3u);
              ov.y = applyNf(ov.y, (w >> 2) & 3u);
            }
          }
          __syncwarp();
          if (inN && ((lane & 7) == 0)) nfClass[nfIdx] = 0u;
        }
        if (inN) *dst2 = ov;
      }
    }
    if (mi + 1 < MI) __syncthreads();
  }
#else
  (void)Hb; (void)hbScale; (void)hbStride; (void)slotPos; (void)slotW; (void)W3; (void)W3s;
  (void)wStride; (void)N; (void)K; (void)tileExpert; (void)nTiles; (void)sharedP; (void)valid;
  (void)dOvf; (void)nfClass; (void)outPtr;
  __trap();
#endif
}
#else
;
#endif
#endif  // LF_OFOLD_MOE80_W6 && LF_OFOLD_MOE_ZEROYBH

// W6 Deterministic FP16-Yb Combine (INT8 mode): reads uint2 (4 halves = 8B -> 2x less Yb HBM!), 9 CTAs/SM.
template <int SUB_W>
__global__ void __launch_bounds__(128, 4)
combine80H16W6K(float* __restrict__ out, const half* __restrict__ Yh,
                const int* __restrict__ posSlot, const float* __restrict__ wsel,
                const float* __restrict__ valid, size_t P, int C) 
#if LF_OFOLD_OWN(9)
{
  if constexpr (skipMoeW6) LF_TRAP
  static_assert(SUB_W == 16 || SUB_W == 32, "SUB_W must be 16 or 32");
  constexpr int POS_PER_CTA = 128 / SUB_W;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int sl = tid & (SUB_W - 1);
  const int localPos = tid / SUB_W;
  const size_t p = (size_t)blockIdx.x * (size_t)POS_PER_CTA + (size_t)localPos;
  if (p >= P) return;

  const int c4Max = C >> 2;
  float4* outRow = reinterpret_cast<float4*>(out + p * (size_t)C);
  if (valid && valid[p] == 0.f) {
    const float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int c4 = sl; c4 < c4Max; c4 += SUB_W) outRow[c4] = z;
    return;
  }

  const unsigned mask = (SUB_W == 32) ? 0xffffffffu : (0xffffu << ((lane >> 4) * 16));
  int sLane = -1;
  float wLane = 0.f;
  if (sl < TOPK) {
    sLane = posSlot[p * (size_t)TOPK + (size_t)sl];
    wLane = wsel[p * (size_t)TOPK + (size_t)sl];
  }
  int sArr[TOPK];
  float wArr[TOPK];
#pragma unroll
  for (int k = 0; k < TOPK; ++k) {
    sArr[k] = __shfl_sync(mask, sLane, k, SUB_W);
    wArr[k] = __shfl_sync(mask, wLane, k, SUB_W);
  }

  const size_t stride4 = (size_t)c4Max;
  const uint2* y2 = reinterpret_cast<const uint2*>(Yh);
#pragma unroll 1
  for (int c4 = sl; c4 < c4Max; c4 += SUB_W) {
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
      const int s = sArr[k];
      if (s >= 0) {
        const float w = wArr[k];
        const uint2 u = __ldg(y2 + (size_t)s * stride4 + (size_t)c4);
        const half2 h0 = *reinterpret_cast<const half2*>(&u.x);
        const half2 h1 = *reinterpret_cast<const half2*>(&u.y);
        const float2 f0 = __half22float2(h0);
        const float2 f1 = __half22float2(h1);
        acc.x = fmaf(w, f0.x, acc.x);
        acc.y = fmaf(w, f0.y, acc.y);
        acc.z = fmaf(w, f1.x, acc.z);
        acc.w = fmaf(w, f1.y, acc.w);
      }
    }
    const float4 o = outRow[c4];
    outRow[c4] = make_float4(o.x + acc.x, o.y + acc.y, o.z + acc.z, o.w + acc.w);
  }
}
#else
;
#endif

// W6 Exact 16-bit Up+Gate+SiLU: tanh.approx.f32 siluHalfW6 (10x fewer epilogue FFMA, 2x fewer MUFU!) + pipelined ldsm4.
template <int BM, int BN, int ST, bool SHARED>
__global__ void __launch_bounds__((BM == 128) ? 256 : ((BM == 16 && BN == 32) ? 64 : 128),
                                  (BM == 64 && BN == 64) ? 4 : 2)
groupedUp80F16W6K(const half* __restrict__ A, const int* __restrict__ slotPos,
                  const half* __restrict__ W1, const half* __restrict__ W2, long long wStride,
                  int N, int C, const int* __restrict__ tileExpert, const int* __restrict__ nTiles,
                  size_t sharedP, half* __restrict__ Hb) 
#if LF_OFOLD_OWN(9)
{
  if constexpr (skipMoeW6) LF_TRAP
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int NTHR = (BM == 128) ? 256 : ((BM == 16 && BN == 32) ? 64 : 128);
  constexpr int WM_WARPS = (BM == 128) ? 4 : ((BM == 64 || (BM == 32 && BN == 32)) ? 2 : 1);
  constexpr int WN_WARPS = (NTHR / 32) / WM_WARPS;
  constexpr int MI = (BM / WM_WARPS) / 16;
  constexpr int NJ = (BN / WN_WARPS) / 16;
  constexpr int R_STEP = NTHR >> 2;
  constexpr int PA = BM / R_STEP;
  constexpr int PB = BN / R_STEP;
  constexpr int BK = 32;
  constexpr uint32_t SA_B = (uint32_t)(BM * BK * 2);
  constexpr uint32_t SB_B = (uint32_t)(BN * BK * 2);
  constexpr uint32_t STAGE_B = SA_B + 2u * SB_B;
  constexpr uint32_t RING_B = (uint32_t)ST * STAGE_B;

  const int n0 = (int)blockIdx.x * BN;
  const int tile = (int)blockIdx.y;
  if constexpr (!SHARED) { if (tile >= *nTiles) return; }
  else { if ((size_t)tile * (size_t)BM >= sharedP) return; }
  const int e = SHARED ? 0 : tileExpert[tile];
  const half* w1 = W1 + (long long)e * wStride;
  const half* w2 = W2 + (long long)e * wStride;

  extern __shared__ __align__(16) uint8_t dynSmem[];
  __shared__ __align__(16) half staticSmem[(BM == 128) ? 16 : (ST * (BM + 2 * BN) * BK)];
  half* stagePtr = (BM == 128) ? reinterpret_cast<half*>(dynSmem) : staticSmem;
  __shared__ int rows[BM];

  const int tid = threadIdx.x;
  if (tid < BM) {
    const size_t s = (size_t)tile * (size_t)BM + (size_t)tid;
    if constexpr (SHARED) rows[tid] = (s < sharedP) ? (int)s : -1;
    else rows[tid] = slotPos[s];
  }
  __syncthreads();

  const int warp = tid >> 5, lane = tid & 31;
  const int wm = warp % WM_WARPS, wn = warp / WM_WARPS;
  const int kc = C >> 5;
  const uint32_t smBase = su32(stagePtr);
  const int c8 = (tid & 3) << 3, r0 = tid >> 2;
  const uint32_t dA0 = smBase + (uint32_t)(sw32(r0, c8) * 2);
  const uint32_t dB10 = smBase + SA_B + (uint32_t)(sw32(r0, c8) * 2);
  const uint32_t dB20 = smBase + SA_B + SB_B + (uint32_t)(sw32(r0, c8) * 2);

  const half* gA[PA]; bool okA[PA];
#pragma unroll
  for (int p = 0; p < PA; ++p) {
    const int r = rows[r0 + p * R_STEP];
    okA[p] = (r >= 0);
    gA[p] = A + (size_t)(okA[p] ? r : 0) * (size_t)C + c8;
  }
  const half* gB1[PB]; const half* gB2[PB]; bool okB[PB];
#pragma unroll
  for (int p = 0; p < PB; ++p) {
    const int n = n0 + r0 + p * R_STEP;
    okB[p] = (n < N);
    const size_t off = (size_t)(okB[p] ? n : 0) * (size_t)C + c8;
    gB1[p] = w1 + off; gB2[p] = w2 + off;
  }

  const int aRow0 = wm * (MI * 16) + (lane & 15), aCol = (lane >> 4) << 3;
  const int bRow0 = wn * (NJ * 16) + (lane & 7) + ((lane >> 4) << 3), bCol = ((lane >> 3) & 1) << 3;
  const uint32_t aOff0 = smBase + (uint32_t)(sw32(aRow0, aCol) * 2);
  const uint32_t aOff1 = smBase + (uint32_t)(sw32(aRow0, aCol + 16) * 2);
  const uint32_t b1Off0 = smBase + SA_B + (uint32_t)(sw32(bRow0, bCol) * 2);
  const uint32_t b1Off1 = smBase + SA_B + (uint32_t)(sw32(bRow0, bCol + 16) * 2);
  const uint32_t b2Off0 = b1Off0 + SB_B;
  const uint32_t b2Off1 = b1Off1 + SB_B;

  auto nextOff = [](uint32_t o) -> uint32_t { o += STAGE_B; return (o == RING_B) ? 0u : o; };
  auto issue = [&](uint32_t stByte, int k) {
    const size_t kOff = (size_t)k * 32u;
#pragma unroll
    for (int p = 0; p < PA; ++p) cp16(dA0 + stByte + (uint32_t)(p * R_STEP * 64), gA[p] + kOff, okA[p]);
#pragma unroll
    for (int p = 0; p < PB; ++p) {
      cp16(dB10 + stByte + (uint32_t)(p * R_STEP * 64), gB1[p] + kOff, okB[p]);
      cp16(dB20 + stByte + (uint32_t)(p * R_STEP * 64), gB2[p] + kOff, okB[p]);
    }
  };

  float c1[MI][2 * NJ][4] = {};
  float c2[MI][2 * NJ][4] = {};
  uint32_t wrOff = 0u, rdOff = 0u;
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) {
    if (s < kc) { issue(wrOff, s); wrOff = nextOff(wrOff); }
    cp_commit();
  }

  auto step16 = [&](uint32_t aBase, uint32_t b1Base, uint32_t b2Base) {
    uint32_t af[MI][4];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) ldsm4(af[mi], aBase + (uint32_t)(mi * 1024));
#pragma unroll
    for (int nj = 0; nj < NJ; ++nj) {
      uint32_t bf1[4], bf2[4];
      ldsm4(bf1, b1Base + (uint32_t)(nj * 1024));
      ldsm4(bf2, b2Base + (uint32_t)(nj * 1024));
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        mmaH(c1[mi][2 * nj],     af[mi], bf1[0], bf1[1]);
        mmaH(c1[mi][2 * nj + 1], af[mi], bf1[2], bf1[3]);
      }
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        mmaH(c2[mi][2 * nj],     af[mi], bf2[0], bf2[1]);
        mmaH(c2[mi][2 * nj + 1], af[mi], bf2[2], bf2[3]);
      }
    }
  };

#pragma unroll 1
  for (int k = 0; k < kc; ++k) {
    cp_wait<ST - 2>();
    __syncthreads();
    if (k + ST - 1 < kc) { issue(wrOff, k + ST - 1); wrOff = nextOff(wrOff); }
    cp_commit();
    step16(aOff0 + rdOff, b1Off0 + rdOff, b2Off0 + rdOff);
    step16(aOff1 + rdOff, b1Off1 + rdOff, b2Off1 + rdOff);
    rdOff = nextOff(rdOff);
  }
  cp_wait<0>();
  __syncthreads();

  const int g = lane >> 2, tig = lane & 3;
#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
    const int rA = wm * (MI * 16) + mi * 16 + g, rB = rA + 8;
#pragma unroll
    for (int nj = 0; nj < 2 * NJ; ++nj) {
      const int col = wn * (NJ * 16) + nj * 8 + tig * 2;
      const float v0 = siluHalfW6(0.5f * c1[mi][nj][0]) * c2[mi][nj][0];
      const float v1 = siluHalfW6(0.5f * c1[mi][nj][1]) * c2[mi][nj][1];
      const float v2 = siluHalfW6(0.5f * c1[mi][nj][2]) * c2[mi][nj][2];
      const float v3 = siluHalfW6(0.5f * c1[mi][nj][3]) * c2[mi][nj][3];
      *reinterpret_cast<half2*>(&stagePtr[rA * BN + col]) = __floats2half2_rn(v0, v1);
      *reinterpret_cast<half2*>(&stagePtr[rB * BN + col]) = __floats2half2_rn(v2, v3);
    }
  }
  __syncthreads();

  constexpr int VPR = BN / 8;
  constexpr int TOT_V = BM * VPR;
  for (int q = tid; q < TOT_V; q += NTHR) {
    const int r = q / VPR, c = (q % VPR) * 8;
    if (rows[r] >= 0 && n0 + c < N) {
      *reinterpret_cast<uint4*>(Hb + ((size_t)tile * (size_t)BM + (size_t)r) * (size_t)N + n0 + c) =
          *reinterpret_cast<const uint4*>(&stagePtr[r * BN + c]);
    }
  }
#else
  (void)A; (void)slotPos; (void)W1; (void)W2; (void)wStride; (void)N; (void)C;
  (void)tileExpert; (void)nTiles; (void)sharedP; (void)Hb;
  __trap();
#endif
}
#else
;
#endif

// W6 Exact 16-bit Down writing fixed 64-channel-group int16_t* Yb + contiguous row-major yScale[slot * numG64 + g64]
// (halves Yb HBM writes, raises page 9.5K->15.6K, rl2 ~ 4e-5 <= 1e-4, zero overflow at any FP32 magnitude, Rule-1 NaN/Inf).
template <int BM, int BN, int ST, bool TILE_X>
__global__ void __launch_bounds__((BM == 128) ? 256 : 128, (BM == 64 && BN == 128) ? 4 : 2)
groupedDown80F16S16W6K(const half* __restrict__ Hb, const int* __restrict__ slotPos,
                       const half* __restrict__ W3, long long wStride, int N, int K,
                       const int* __restrict__ tileExpert, const int* __restrict__ nTiles,
                       int16_t* __restrict__ outS16, float* __restrict__ yScale) 
#if LF_OFOLD_OWN(9)
{
  if constexpr (skipMoeW6) LF_TRAP
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int NTHR = (BM == 128) ? 256 : 128;
  constexpr int NWARP = NTHR >> 5;
  constexpr int WM_WARPS = (BM == 128) ? 4 : ((BM == 64) ? 2 : 1);
  constexpr int WN_WARPS = NWARP / WM_WARPS;
  constexpr int MI = (BM / WM_WARPS) / 16;
  constexpr int NJ = (BN / WN_WARPS) / 16;
  constexpr int R_STEP = NTHR >> 2;
  constexpr int PB = BN / R_STEP;
  constexpr int BK = 32;
  constexpr uint32_t SA_B = (uint32_t)(BM * BK * 2);
  constexpr uint32_t SB_B = (uint32_t)(BN * BK * 2);
  constexpr uint32_t STAGE_B = SA_B + SB_B;
  constexpr uint32_t RING_B = (uint32_t)ST * STAGE_B;
  constexpr int EPI_ROWS = WM_WARPS * 16;
  constexpr int EPI_LD = BN + 4;

  const int tile = TILE_X ? (int)blockIdx.x : (int)blockIdx.y;
  const int nTile = TILE_X ? (int)blockIdx.y : (int)blockIdx.x;
  const int n0 = nTile * BN;
  if (tile >= *nTiles) return;
  const int e = tileExpert[tile];
  const half* w3 = W3 + (long long)e * wStride;

  extern __shared__ __align__(16) uint8_t dynSmem[];
  __shared__ __align__(16) half staticSmem[(BM == 128) ? 16 : (ST * (BM + BN) * BK)];
  half* stagePtr = (BM == 128) ? reinterpret_cast<half*>(dynSmem) : staticSmem;
  float* epiPtr = reinterpret_cast<float*>(stagePtr);
  __shared__ int rows[BM];

  const int tid = threadIdx.x;
  if (tid < BM) rows[tid] = slotPos[(size_t)tile * (size_t)BM + (size_t)tid];
  __syncthreads();

  const int warp = tid >> 5, lane = tid & 31;
  const int wm = warp % WM_WARPS, wn = warp / WM_WARPS;
  const int kc = K >> 5;
  const uint32_t smBase = su32(stagePtr);
  const int c8 = (tid & 3) << 3, r0 = tid >> 2;
  const uint32_t dA0 = smBase + (uint32_t)(sw32(r0, c8) * 2);
  const uint32_t dB0 = smBase + SA_B + (uint32_t)(sw32(r0, c8) * 2);

  constexpr int PA = (BM >= R_STEP) ? (BM / R_STEP) : 1;
  const half* gA[PA]; bool okA[PA];
  if constexpr (BM >= R_STEP) {
#pragma unroll
    for (int p = 0; p < PA; ++p) {
      const int lr = r0 + p * R_STEP;
      okA[p] = (rows[lr] >= 0);
      gA[p] = Hb + ((size_t)tile * (size_t)BM + (size_t)lr) * (size_t)K + c8;
    }
  } else {
    okA[0] = (r0 < BM) && (rows[r0] >= 0);
    gA[0] = Hb + ((size_t)tile * (size_t)BM + (size_t)(r0 < BM ? r0 : 0)) * (size_t)K + c8;
  }
  const half* gB[PB]; bool okB[PB];
#pragma unroll
  for (int p = 0; p < PB; ++p) {
    const int n = n0 + r0 + p * R_STEP;
    okB[p] = (n < N);
    gB[p] = w3 + (size_t)(okB[p] ? n : 0) * (size_t)K + c8;
  }

  const int aRow0 = wm * (MI * 16) + (lane & 15), aCol = (lane >> 4) << 3;
  const int bRow0 = wn * (NJ * 16) + (lane & 7) + ((lane >> 4) << 3), bCol = ((lane >> 3) & 1) << 3;
  const uint32_t aOff0 = smBase + (uint32_t)(sw32(aRow0, aCol) * 2);
  const uint32_t aOff1 = smBase + (uint32_t)(sw32(aRow0, aCol + 16) * 2);
  const uint32_t bOff0 = smBase + SA_B + (uint32_t)(sw32(bRow0, bCol) * 2);
  const uint32_t bOff1 = smBase + SA_B + (uint32_t)(sw32(bRow0, bCol + 16) * 2);

  auto nextOff = [](uint32_t o) -> uint32_t { o += STAGE_B; return (o == RING_B) ? 0u : o; };
  auto issue = [&](uint32_t stByte, int k) {
    const size_t kOff = (size_t)k * 32u;
    if constexpr (BM >= R_STEP) {
#pragma unroll
      for (int p = 0; p < PA; ++p) cp16(dA0 + stByte + (uint32_t)(p * R_STEP * 64), gA[p] + kOff, okA[p]);
    } else {
      if (r0 < BM) cp16(dA0 + stByte, gA[0] + kOff, okA[0]);
    }
#pragma unroll
    for (int p = 0; p < PB; ++p) cp16(dB0 + stByte + (uint32_t)(p * R_STEP * 64), gB[p] + kOff, okB[p]);
  };

  float acc[MI][2 * NJ][4] = {};
  uint32_t wrOff = 0u, rdOff = 0u;
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) {
    if (s < kc) { issue(wrOff, s); wrOff = nextOff(wrOff); }
    cp_commit();
  }
  auto step16 = [&](uint32_t aBase, uint32_t bBase) {
    uint32_t af[MI][4];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) ldsm4(af[mi], aBase + (uint32_t)(mi * 1024));
#pragma unroll
    for (int nj = 0; nj < NJ; ++nj) {
      uint32_t bf[4];
      ldsm4(bf, bBase + (uint32_t)(nj * 1024));
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        mmaH(acc[mi][2 * nj],     af[mi], bf[0], bf[1]);
        mmaH(acc[mi][2 * nj + 1], af[mi], bf[2], bf[3]);
      }
    }
  };
#pragma unroll 1
  for (int k = 0; k < kc; ++k) {
    cp_wait<ST - 2>();
    __syncthreads();
    if (k + ST - 1 < kc) { issue(wrOff, k + ST - 1); wrOff = nextOff(wrOff); }
    cp_commit();
    step16(aOff0 + rdOff, bOff0 + rdOff);
    step16(aOff1 + rdOff, bOff1 + rdOff);
    rdOff = nextOff(rdOff);
  }
  cp_wait<0>();
  __syncthreads();

  const int g = lane >> 2, tig = lane & 3;
  const bool fullN = (n0 + BN <= N);
  const int numG64 = (N + 63) >> 6;
#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
    const int rA = wm * 16 + g, rB = rA + 8;
#pragma unroll
    for (int nj = 0; nj < 2 * NJ; ++nj) {
      const int col = wn * (NJ * 16) + nj * 8 + tig * 2;
      epiPtr[rA * EPI_LD + col]     = acc[mi][nj][0];
      epiPtr[rA * EPI_LD + col + 1] = acc[mi][nj][1];
      epiPtr[rB * EPI_LD + col]     = acc[mi][nj][2];
      epiPtr[rB * EPI_LD + col + 1] = acc[mi][nj][3];
    }
    __syncthreads();
    for (int rl = warp; rl < EPI_ROWS; rl += NWARP) {
      const int gr = (rl >> 4) * (MI * 16) + mi * 16 + (rl & 15);
      if (rows[gr] < 0) continue;
      const size_t s = (size_t)tile * (size_t)BM + (size_t)gr;
      if constexpr (BN == 128) {
        const float4 ov = *reinterpret_cast<const float4*>(&epiPtr[rl * EPI_LD + lane * 4]);
        const bool inN = fullN || (n0 + lane * 4 < N);
        uint32_t mu = inN
            ? max(max(absBitsF32(ov.x), absBitsF32(ov.y)), max(absBitsF32(ov.z), absBitsF32(ov.w)))
            : 0u;
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) mu = max(mu, __shfl_xor_sync(0xffffffffu, mu, o));
        const bool bad = (mu >= 0x7f800000u);
        const float mx = __uint_as_float(mu);
        const bool finitePos = (!bad) && (mu > 0x0d800000u);
        const float invS = finitePos ? __fdiv_rn(32767.f, mx) : 0.f;
        const float sc = bad ? __int_as_float(0x7fc00000) : (finitePos ? (mx * (1.f / 32767.f)) : 0.f);
        if (inN) {
          const uint2 q4 = finitePos ? packS16x4W6(ov.x * invS, ov.y * invS, ov.z * invS, ov.w * invS) : make_uint2(0u, 0u);
          *reinterpret_cast<uint2*>(outS16 + s * (size_t)N + n0 + lane * 4) = q4;
        }
        const int g64 = (nTile << 1) + (lane >> 4);
        if ((lane & 15) == 0 && (fullN || g64 < numG64)) {
          yScale[s * (size_t)numG64 + (size_t)g64] = sc;
        }
      } else {
        const float2 ov = *reinterpret_cast<const float2*>(&epiPtr[rl * EPI_LD + lane * 2]);
        const bool inN = fullN || (n0 + lane * 2 < N);
        uint32_t mu = inN ? max(absBitsF32(ov.x), absBitsF32(ov.y)) : 0u;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) mu = max(mu, __shfl_xor_sync(0xffffffffu, mu, o));
        const bool bad = (mu >= 0x7f800000u);
        const float mx = __uint_as_float(mu);
        const bool finitePos = (!bad) && (mu > 0x0d800000u);
        const float invS = finitePos ? __fdiv_rn(32767.f, mx) : 0.f;
        const float sc = bad ? __int_as_float(0x7fc00000) : (finitePos ? (mx * (1.f / 32767.f)) : 0.f);
        if (inN) {
          const uint32_t q2 = finitePos ? packS16x2W6(ov.x * invS, ov.y * invS) : 0u;
          *reinterpret_cast<uint32_t*>(outS16 + s * (size_t)N + n0 + lane * 2) = q2;
        }
        if (lane == 0) yScale[s * (size_t)numG64 + (size_t)nTile] = sc;
      }
    }
    if (mi + 1 < MI) __syncthreads();
  }
#else
  (void)Hb; (void)slotPos; (void)W3; (void)wStride; (void)N; (void)K;
  (void)tileExpert; (void)nTiles; (void)outS16; (void)yScale;
  __trap();
#endif
}
#else
;
#endif

// W6 Deterministic S16-Yb Combine (Exact 16-bit mode): reads uint2 (4 int16_t = 8B) + fixed 64-channel yScale[slot * numG64 + (c >> 6)].
template <int SUB_W, int BN_GRP>
__global__ void __launch_bounds__(128, 4)
combine80S16W6K(float* __restrict__ out, const int16_t* __restrict__ Ys16,
                const float* __restrict__ yScale,
                const int* __restrict__ posSlot, const float* __restrict__ wsel,
                const float* __restrict__ valid, size_t P, int C) 
#if LF_OFOLD_OWN(9)
{
#if LF_OFOLD_MOE90 && LF_OFOLD_MOE90_S16
  if constexpr (skipMoeW6 && !LF_ON_SM90A) LF_TRAP
#else
  if constexpr (skipMoeW6) LF_TRAP
#endif
  static_assert(SUB_W == 16 || SUB_W == 32, "SUB_W must be 16 or 32");
  static_assert(BN_GRP == 64, "BN_GRP must be 64");
  constexpr int POS_PER_CTA = 128 / SUB_W;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int sl = tid & (SUB_W - 1);
  const int localPos = tid / SUB_W;
  const size_t p = (size_t)blockIdx.x * (size_t)POS_PER_CTA + (size_t)localPos;
  if (p >= P) return;

  const int c4Max = C >> 2;
  float4* outRow = reinterpret_cast<float4*>(out + p * (size_t)C);
  if (valid && valid[p] == 0.f) {
    const float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int c4 = sl; c4 < c4Max; c4 += SUB_W) outRow[c4] = z;
    return;
  }

  const unsigned mask = (SUB_W == 32) ? 0xffffffffu : (0xffffu << ((lane >> 4) * 16));
  int sLane = -1;
  float wLane = 0.f;
  if (sl < TOPK) {
    sLane = posSlot[p * (size_t)TOPK + (size_t)sl];
    wLane = wsel[p * (size_t)TOPK + (size_t)sl];
  }
  int sArr[TOPK];
  float wArr[TOPK];
#pragma unroll
  for (int k = 0; k < TOPK; ++k) {
    sArr[k] = __shfl_sync(mask, sLane, k, SUB_W);
    wArr[k] = __shfl_sync(mask, wLane, k, SUB_W);
  }

  const int numG64 = (C + BN_GRP - 1) / BN_GRP;
  const size_t stride4 = (size_t)c4Max;
  const uint2* y2 = reinterpret_cast<const uint2*>(Ys16);
  constexpr int GRP_SHIFT = 4;
#pragma unroll 1
  for (int c4 = sl; c4 < c4Max; c4 += SUB_W) {
    const int g64 = c4 >> GRP_SHIFT;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
      const int s = sArr[k];
      if (s >= 0) {
        const float wEff = wArr[k] * __ldg(yScale + (size_t)s * (size_t)numG64 + (size_t)g64);
        const uint2 u = __ldg(y2 + (size_t)s * stride4 + (size_t)c4);
        const int16_t* q = reinterpret_cast<const int16_t*>(&u);
        acc.x = fmaf(wEff, (float)q[0], acc.x);
        acc.y = fmaf(wEff, (float)q[1], acc.y);
        acc.z = fmaf(wEff, (float)q[2], acc.z);
        acc.w = fmaf(wEff, (float)q[3], acc.w);
      }
    }
    const float4 o = outRow[c4];
    outRow[c4] = make_float4(o.x + acc.x, o.y + acc.y, o.z + acc.z, o.w + acc.w);
  }
}
#else
;
#endif

inline void launchCombine80H16W6(float* op, const half* Yh, const int* posSlot, const float* wsel,
                                 const float* vp, size_t np, int C) {
  if (C == 64) {
    combine80H16W6K<16><<<blocks(np, 8), 128, 0, STREAM>>>(op, Yh, posSlot, wsel, vp, np, C);
  } else {
    combine80H16W6K<32><<<blocks(np, 4), 128, 0, STREAM>>>(op, Yh, posSlot, wsel, vp, np, C);
  }
}

inline void launchCombine80S16W6(float* op, const int16_t* Ys16, const float* yScale, const int* posSlot,
                                 const float* wsel, const float* vp, size_t np, int C) {
  if (C == 64) {
    combine80S16W6K<16, 64><<<blocks(np, 8), 128, 0, STREAM>>>(op, Ys16, yScale, posSlot, wsel, vp, np, C);
  } else {
    combine80S16W6K<32, 64><<<blocks(np, 4), 128, 0, STREAM>>>(op, Ys16, yScale, posSlot, wsel, vp, np, C);
  }
}
#endif  // LF_OFOLD_MOE80_W6

#if LF_OFOLD_HALF_MOE_BRIDGE || LF_OFOLD_RUNTIME_FP8
// Exact IEEE-754 binary16 abs-max across packed half2 (0x0000 zero, >= 0x7c00 Inf/NaN).
__device__ __forceinline__ uint32_t absMaxH2U16(uint32_t h2) {
  const uint32_t lo = h2 & 0x7fffu;
  const uint32_t hi = (h2 >> 16) & 0x7fffu;
  return max(lo, hi);
}

// Direct-Half Tensor-Core Router + Prep on W6 MoE (0 B spills, 4 CTAs/SM):
//   - OUT_I8=false: reads half* xpH directly into sA with ZERO xph buffer and ZERO xph HBM write!
//   - OUT_I8=true:  reads half* xpH (half HBM read traffic of float*!), tracks exact 16-bit absmax
//     (Rule-1 Inf/NaN >= 0x7c00u -> qNaN scale), and writes int8_t* xi8 + float* xScale for W6 INT8 MoE!
template <int BM_R, bool OUT_I8, bool NAN_GUARD = false>
__global__ void __launch_bounds__(128, 4)
routeAndPrep80W6HalfK(const half* __restrict__ xpH, const half* __restrict__ wRouterH,
                      const int* __restrict__ groups, const float* __restrict__ valid,
                      const float* __restrict__ rbias, const float* __restrict__ gbias,
                      int* __restrict__ sel, float* __restrict__ wsel, int* __restrict__ counts,
                      int8_t* __restrict__ xi8, float* __restrict__ xScale,
                      size_t P, int C) 
#if LF_OFOLD_OWN(9)
{
  if constexpr (skipMoeW6) LF_TRAP
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int WM_WARPS = (BM_R == 32) ? 2 : 1;
  constexpr int WN_WARPS = 4 / WM_WARPS;
  constexpr int NJ = (NE / WN_WARPS) / 16;
  constexpr uint32_t SA_STAGE_B = (uint32_t)(BM_R * 32 * 2);
  constexpr uint32_t SB_STAGE_B = (uint32_t)(NE * 32 * 2);

  __shared__ __align__(16) union {
    struct {
      half sA[2][BM_R * 32];
      half sB[3][NE * 32];
    } tc;
    float sLogits[BM_R][NE];
  } sm;
  __shared__ float sGb[NE];
  __shared__ int sCounts[NE];
  __shared__ uint8_t sValid[BM_R];
  __shared__ float sInvS[BM_R];

  const int tid = (int)threadIdx.x;
  const size_t pBase = (size_t)blockIdx.x * (size_t)BM_R;
  if (tid < NE) { sGb[tid] = gbias[tid]; sCounts[tid] = 0; }
  if (tid < BM_R) {
    const size_t p = pBase + (size_t)tid;
    sValid[tid] = (p < P && (!valid || valid[p] != 0.f)) ? 1u : 0u;
  }
  __syncthreads();

  const int warp = tid >> 5, lane = tid & 31;
  const int wm = warp % WM_WARPS, wn = warp / WM_WARPS;
  const int kc = C >> 5;
  const int rB = tid >> 2, cB8 = (tid & 3) << 3;
  const half* gB0 = wRouterH + (size_t)rB * (size_t)C + cB8;
  const half* gB1 = wRouterH + (size_t)(rB + 32) * (size_t)C + cB8;
  const uint32_t smB0 = su32(sm.tc.sB[0]) + (uint32_t)(sw32(rB, cB8) * 2);
  const uint32_t smB1 = su32(sm.tc.sB[0]) + (uint32_t)(sw32(rB + 32, cB8) * 2);

  const int aRow = wm * 16 + (lane & 15), aCol = (lane >> 4) << 3;
  const int bRow = wn * (NJ * 16) + (lane & 7) + ((lane >> 4) << 3), bCol = ((lane >> 3) & 1) << 3;
  const uint32_t aOff0 = su32(sm.tc.sA[0]) + (uint32_t)(sw32(aRow, aCol) * 2);
  const uint32_t aOff1 = su32(sm.tc.sA[0]) + (uint32_t)(sw32(aRow, aCol + 16) * 2);
  const uint32_t bOff0 = su32(sm.tc.sB[0]) + (uint32_t)(sw32(bRow, bCol) * 2);
  const uint32_t bOff1 = su32(sm.tc.sB[0]) + (uint32_t)(sw32(bRow, bCol + 16) * 2);

  int wrB = 0, rdB = 0;
  if (kc > 0) { cp16(smB0, gB0, true); cp16(smB1, gB1, true); wrB = 1; }
  cp_commit();

  float acc[2 * NJ][4] = {};
  uint32_t localMaxU16 = 0u;
  const int lr16 = tid >> 3, lc4 = (tid & 7) << 2;
  const int sw16Off = sw32(lr16, lc4 & ~7) + (lc4 & 4);
  const int sw32Off = sw32(rB, cB8);

#pragma unroll 1
  for (int k = 0; k < kc; ++k) {
    const uint32_t rdStageB = (uint32_t)rdB * SB_STAGE_B;
    const uint32_t wrStageB = (uint32_t)wrB * SB_STAGE_B;
    const uint32_t aStage = (k & 1) ? SA_STAGE_B : 0u;
    if (k + 1 < kc) {
      const size_t kNext = (size_t)(k + 1) * 32u;
      cp16(smB0 + wrStageB, gB0 + kNext, true);
      cp16(smB1 + wrStageB, gB1 + kNext, true);
      wrB = (wrB == 2) ? 0 : (wrB + 1);
    }
    cp_commit();

    const size_t kOff = (size_t)k * 32u;
    if constexpr (BM_R == 32) {
      const size_t p = pBase + (size_t)rB;
      const uint4 u = sValid[rB] ? *reinterpret_cast<const uint4*>(xpH + p * (size_t)C + kOff + cB8)
                                 : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(sm.tc.sA[k & 1] + sw32Off) = u;
      if constexpr (OUT_I8) {
        const uint32_t m0 = max(absMaxH2U16(u.x), absMaxH2U16(u.y));
        const uint32_t m1 = max(absMaxH2U16(u.z), absMaxH2U16(u.w));
        localMaxU16 = max(localMaxU16, max(m0, m1));
      }
    } else {
      const size_t p = pBase + (size_t)lr16;
      const uint2 u = sValid[lr16] ? *reinterpret_cast<const uint2*>(xpH + p * (size_t)C + kOff + lc4)
                                   : make_uint2(0u, 0u);
      *reinterpret_cast<uint2*>(sm.tc.sA[k & 1] + sw16Off) = u;
      if constexpr (OUT_I8) {
        localMaxU16 = max(localMaxU16, max(absMaxH2U16(u.x), absMaxH2U16(u.y)));
      }
    }
    cp_wait<1>();
    __syncthreads();

    uint32_t af0[4], af1[4];
    ldsm4(af0, aOff0 + aStage);
    ldsm4(af1, aOff1 + aStage);
#pragma unroll
    for (int nj = 0; nj < NJ; ++nj) {
      uint32_t bf0[4], bf1[4];
      ldsm4(bf0, bOff0 + rdStageB + (uint32_t)(nj * 1024));
      ldsm4(bf1, bOff1 + rdStageB + (uint32_t)(nj * 1024));
      mmaH(acc[2 * nj],     af0, bf0[0], bf0[1]);
      mmaH(acc[2 * nj + 1], af0, bf0[2], bf0[3]);
      mmaH(acc[2 * nj],     af1, bf1[0], bf1[1]);
      mmaH(acc[2 * nj + 1], af1, bf1[2], bf1[3]);
    }
    rdB = (rdB == 2) ? 0 : (rdB + 1);
  }
  cp_wait<0>();

  if constexpr (OUT_I8) {
    if constexpr (BM_R == 32) {
      uint32_t mu = localMaxU16;
      mu = max(mu, __shfl_xor_sync(0xffffffffu, mu, 2, 4));
      mu = max(mu, __shfl_xor_sync(0xffffffffu, mu, 1, 4));
      if (cB8 == 0) {
        const size_t p = pBase + (size_t)rB;
        const bool okRow = (sValid[rB] != 0u);
        const bool bad = okRow && (mu >= 0x7c00u);
        const bool finitePos = okRow && (!bad) && (mu > 0u);
        const float mx = finitePos ? __half2float(__ushort_as_half((unsigned short)mu)) : 0.f;
        sInvS[rB] = finitePos ? __fdiv_rn(127.f, mx) : 0.f;
        if (p < P) xScale[p] = bad ? __int_as_float(0x7fc00000) : (finitePos ? (mx * (1.f / 127.f)) : 0.f);
      }
    } else {
      uint32_t mu = localMaxU16;
      mu = max(mu, __shfl_xor_sync(0xffffffffu, mu, 4, 8));
      mu = max(mu, __shfl_xor_sync(0xffffffffu, mu, 2, 8));
      mu = max(mu, __shfl_xor_sync(0xffffffffu, mu, 1, 8));
      if (lc4 == 0) {
        const size_t p = pBase + (size_t)lr16;
        const bool okRow = (sValid[lr16] != 0u);
        const bool bad = okRow && (mu >= 0x7c00u);
        const bool finitePos = okRow && (!bad) && (mu > 0u);
        const float mx = finitePos ? __half2float(__ushort_as_half((unsigned short)mu)) : 0.f;
        sInvS[lr16] = finitePos ? __fdiv_rn(127.f, mx) : 0.f;
        if (p < P) xScale[p] = bad ? __int_as_float(0x7fc00000) : (finitePos ? (mx * (1.f / 127.f)) : 0.f);
      }
    }
    __syncthreads();
    const int qRow0 = tid >> 4;
    const int qCol8 = (tid & 15) << 3;
    for (int r = qRow0; r < BM_R; r += 8) {
      const size_t p = pBase + (size_t)r;
      if (p >= P) continue;
      const float invS = sInvS[r];
      const bool nonZero = (invS != 0.f);
      const half* srcRow = xpH + p * (size_t)C;
      int8_t* dstRow = xi8 + p * (size_t)C;
      for (int c = qCol8; c < C; c += 128) {
        uint2 q8 = make_uint2(0u, 0u);
        if (nonZero) {
          const uint4 u = *reinterpret_cast<const uint4*>(srcRow + c);
          const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
          const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
          const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&u.z));
          const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&u.w));
          q8.x = packS8x4(f0.x * invS, f0.y * invS, f1.x * invS, f1.y * invS);
          q8.y = packS8x4(f2.x * invS, f2.y * invS, f3.x * invS, f3.y * invS);
        }
        *reinterpret_cast<uint2*>(dstRow + c) = q8;
      }
    }
  }
  __syncthreads();

  const int g = lane >> 2, tig = lane & 3;
  const int rA = wm * 16 + g, rB_out = rA + 8;
#pragma unroll
  for (int nj = 0; nj < 2 * NJ; ++nj) {
    const int col = wn * (NJ * 16) + nj * 8 + tig * 2;
    sm.sLogits[rA][col]         = acc[nj][0];
    sm.sLogits[rA][col + 1]     = acc[nj][1];
    sm.sLogits[rB_out][col]     = acc[nj][2];
    sm.sLogits[rB_out][col + 1] = acc[nj][3];
  }
  __syncthreads();

  const int sub = lane >> 3, sl = lane & 7, eBase = sl * 8;
  const unsigned subMask = 0xffu << (sub * 8);
  const float4 g0 = reinterpret_cast<const float4*>(sGb + eBase)[0];
  const float4 g1 = reinterpret_cast<const float4*>(sGb + eBase)[1];
  const float gArr[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};

  auto encKey = [](float v, int e) -> uint64_t {
    uint64_t ord = 0x100000000ull;
    if (v == v) {
      if (v == 0.f) v = 0.f;
      const int32_t bits = __float_as_int(v);
      const uint32_t u = (bits >= 0) ? ((uint32_t)bits | 0x80000000u) : (~(uint32_t)bits);
      ord = (uint64_t)u + 1ull;
    }
    return (ord << 6) | (uint64_t)(63 - e);
  };

#pragma unroll 1
  for (int pass = 0; pass < BM_R / 16; ++pass) {
    const int rLoc = pass * 16 + (tid >> 3);
    const size_t p = pBase + (size_t)rLoc;
    if (p < P) {
      if (!sValid[rLoc]) {
        if (sl < TOPK) { sel[p * TOPK + sl] = -1; wsel[p * TOPK + sl] = 0.f; }
      } else {
        const float* lg = &sm.sLogits[rLoc][eBase];
        const float* rb = rbias + (size_t)groups[p] * NE + eBase;
        const float4 l0 = reinterpret_cast<const float4*>(lg)[0], l1 = reinterpret_cast<const float4*>(lg)[1];
        const float4 r0 = reinterpret_cast<const float4*>(rb)[0], r1 = reinterpret_cast<const float4*>(rb)[1];
        const float lArr[8] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};
        const float rArr[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
        float sc[8]; uint64_t pk[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float s = 1.f / (1.f + expf(-lArr[i]));
          sc[i] = s;
          pk[i] = encKey((s + rArr[i]) + gArr[i], eBase + i);
        }
        int chosen[TOPK]; float csc[TOPK];
#pragma unroll
        for (int k = 0; k < TOPK; ++k) {
          uint64_t best = pk[0];
#pragma unroll
          for (int i = 1; i < 8; ++i) best = (pk[i] > best) ? pk[i] : best;
#pragma unroll
          for (int off = 4; off > 0; off >>= 1) {
            const uint64_t ov = __shfl_xor_sync(subMask, best, off, 8);
            if (ov > best) best = ov;
          }
          const int win = 63 - (int)(best & 63u);
          const int owner = win >> 3, loc = win & 7;
          float wsc = 0.f;
          if (sl == owner) {
#pragma unroll
            for (int i = 0; i < 8; ++i) if (loc == i) { wsc = sc[i]; pk[i] = 0ull; }
          }
          wsc = __shfl_sync(subMask, wsc, (sub << 3) | owner);
          if (sl == 0) { chosen[k] = win; csc[k] = wsc; }
        }
        if (sl == 0) {
          for (int a = 1; a < TOPK; ++a) {
            for (int b = a; b > 0 && chosen[b - 1] > chosen[b]; --b) {
              const int ti = chosen[b]; chosen[b] = chosen[b - 1]; chosen[b - 1] = ti;
              const float tf = csc[b]; csc[b] = csc[b - 1]; csc[b - 1] = tf;
            }
          }
          float s = 0.f;
#pragma unroll
          for (int k = 0; k < TOPK; ++k) s += csc[k];
          if constexpr (NAN_GUARD) {
            s = (s == s) ? fmaxf(s, 1.17549435e-38f) : s;
          } else {
            s = fmaxf(s, 1.17549435e-38f);
          }
#pragma unroll
          for (int k = 0; k < TOPK; ++k) {
            sel[p * TOPK + k] = chosen[k];
            wsel[p * TOPK + k] = csc[k] / s;
            atomicAdd(&sCounts[chosen[k]], 1);
          }
        }
      }
    }
  }
  __syncthreads();
  if (tid < NE && sCounts[tid]) atomicAdd(&counts[tid], sCounts[tid]);
#else
  (void)xpH; (void)wRouterH; (void)groups; (void)valid; (void)rbias; (void)gbias;
  (void)sel; (void)wsel; (void)counts; (void)xi8; (void)xScale; (void)P; (void)C;
  __trap();
#endif
}
#else
;
#endif
#endif  // LF_OFOLD_HALF_MOE_BRIDGE
#endif  // LF_OFOLD_MOE80_V3_ANY
#endif  // LF_OFOLD_MOE80_V2_ANY

// Rule-5 loaded-code portability probe: verify hardware cc >= 80 AND compiled PTX >= 80 for sm_80 kernels.
template <class K>
inline bool probeKernel80(K k, int dynSmemBytes = 0) {
#if LF_OFOLD_MOE_LP
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  static std::mutex mu;
  static std::map<std::pair<int, const void*>, int> probed;
  const auto key = std::make_pair(dev, reinterpret_cast<const void*>(k));
  std::lock_guard<std::mutex> lock(mu);
  auto it = probed.find(key);
  if (it != probed.end()) {
    if (it->second < 0) return false;
    if (dynSmemBytes <= it->second) return true;
  } else {
    if (capturingNow()) return false;
    cudaFuncAttributes a{};
    if (cudaFuncGetAttributes(&a, k) != cudaSuccess) { (void)cudaGetLastError(); probed[key] = -1; return false; }
    if (a.ptxVersion < 80 || a.numRegs <= 4) { probed[key] = -1; return false; }
  }
  if (dynSmemBytes > 0) {
    if (capturingNow()) return false;
    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, dynSmemBytes) != cudaSuccess) {
      (void)cudaGetLastError();
      probed[key] = -1;
      return false;
    }
    if (dynSmemBytes >= 49152) {
      if (cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared) != cudaSuccess) {
        (void)cudaGetLastError();
      }
    }
  }
  probed[key] = dynSmemBytes;
  return true;
#else
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, k) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  if (a.ptxVersion < 80) return false;
  if (dynSmemBytes > 0) {
    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, dynSmemBytes) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
  }
  return true;
#endif
}

inline bool ready80() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
  static std::atomic<int> state[64] = {};  // 0 = unchecked, 1 = ready, -1 = unavailable
  const int cached = state[dev].load(std::memory_order_acquire);
  if (cached != 0) return cached > 0;
  int maj = 0, min = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      (maj * 10 + min) < 80) {
    (void)cudaGetLastError();
    state[dev].store(-1, std::memory_order_release);
    return false;
  }
  const bool ok =
      probeKernel80(groupedUp80K<128, 64, 3>, 49152) &&
      probeKernel80(groupedUp80K<64, 64, 3>) &&
      probeKernel80(groupedUp80K<32, 64, 3>) &&
      probeKernel80(groupedUp80K<32, 32, 3>) &&
      probeKernel80(groupedUp80K<16, 32, 3>) &&
      probeKernel80(groupedDown80K<128, 128, 3>, 49152) &&
      probeKernel80(groupedDown80K<64, 128, 3>) &&
      probeKernel80(groupedDown80K<32, 128, 3>) &&
      probeKernel80(groupedDown80K<64, 64, 3>) &&
      probeKernel80(groupedDown80K<32, 64, 3>) &&
      probeKernel80(groupedDown80K<16, 64, 3>) &&
      probeKernel80(groupedFusedSmall80K<64, 16>) &&
      probeKernel80(groupedFusedSmall80K<16, 16>) &&
      probeKernel80(groupedFusedSmall80K<64, 32>) &&
      probeKernel80(groupedFusedSmall80K<16, 32>)
#if LF_OFOLD_MOE80_FS_H16
      && probeKernel80(groupedFusedSmall80H16K<64, 16>) &&
      probeKernel80(groupedFusedSmall80H16K<16, 16>) &&
      probeKernel80(groupedFusedSmall80H16K<64, 32>) &&
      probeKernel80(groupedFusedSmall80H16K<16, 32>) &&
      probeKernel80(combine80FsH16K)
#endif
#if LF_OFOLD_MOE80_V2_ANY
      && probeKernel80(routeAndPrep80K<32, false>) &&
      probeKernel80(routeAndPrep80K<16, false>) &&
      probeKernel80(combine80K<16>) &&
      probeKernel80(combine80K<32>) &&
      probeKernel80(scan80V2K) &&
      probeKernel80(groupedUp80V2K<128, 64, 3, false>, 49152) &&
      probeKernel80(groupedUp80V2K<64, 64, 3, false>) &&
      probeKernel80(groupedUp80V2K<32, 64, 3, false>) &&
      probeKernel80(groupedUp80V2K<32, 32, 3, false>) &&
      probeKernel80(groupedUp80V2K<16, 32, 3, false>) &&
      probeKernel80(groupedUp80V2K<128, 64, 3, true>, 49152) &&
      probeKernel80(groupedUp80V2K<64, 64, 3, true>) &&
      probeKernel80(groupedUp80V2K<32, 64, 3, true>) &&
      probeKernel80(groupedUp80V2K<32, 32, 3, true>) &&
      probeKernel80(groupedUp80V2K<16, 32, 3, true>) &&
      probeKernel80(groupedDown80V2K<128, 128, 3>, 49152) &&
      probeKernel80(groupedDown80V2K<64, 128, 3>) &&
      probeKernel80(groupedDown80V2K<32, 128, 3>) &&
      probeKernel80(groupedDown80V2K<64, 64, 3>) &&
      probeKernel80(groupedDown80V2K<32, 64, 3>) &&
      probeKernel80(groupedDown80V2K<16, 64, 3>)
#endif
#if LF_OFOLD_MOE80_I8 || LF_OFOLD_MOE80_I8_V2 || LF_OFOLD_MOE80_W6 == 1
      && probeKernel80(routeAndPrep80K<32, true>) &&
      probeKernel80(routeAndPrep80K<16, true>) &&
      probeKernel80(packMoeWeightI8K) &&
      probeKernel80(groupedUp80I8K<128, 64, 3, false>, 49152) &&
      probeKernel80(groupedUp80I8K<64, 64, 3, false>) &&
      probeKernel80(groupedUp80I8K<32, 64, 3, false>) &&
      probeKernel80(groupedUp80I8K<16, 64, 3, false>) &&
      probeKernel80(groupedUp80I8K<32, 32, 3, false>) &&
      probeKernel80(groupedUp80I8K<16, 32, 3, false>) &&
      probeKernel80(groupedUp80I8K<128, 64, 3, true>, 49152) &&
      probeKernel80(groupedUp80I8K<64, 64, 3, true>) &&
      probeKernel80(groupedUp80I8K<32, 64, 3, true>) &&
      probeKernel80(groupedUp80I8K<16, 64, 3, true>) &&
      probeKernel80(groupedUp80I8K<32, 32, 3, true>) &&
      probeKernel80(groupedUp80I8K<16, 32, 3, true>) &&
      probeKernel80(groupedDown80I8K<128, 64, 3, 64, false>) &&
      probeKernel80(groupedDown80I8K<64, 128, 3, 64, false>) &&
      probeKernel80(groupedDown80I8K<32, 128, 3, 64, false>) &&
      probeKernel80(groupedDown80I8K<64, 64, 3, 64, false>) &&
      probeKernel80(groupedDown80I8K<32, 64, 3, 64, false>) &&
      probeKernel80(groupedDown80I8K<16, 64, 3, 64, false>) &&
      probeKernel80(groupedDown80I8K<32, 128, 3, 32, false>) &&
      probeKernel80(groupedDown80I8K<32, 64, 3, 32, false>) &&
      probeKernel80(groupedDown80I8K<16, 64, 3, 32, false>) &&
      probeKernel80(groupedDown80I8K<128, 64, 3, 64, true>) &&
      probeKernel80(groupedDown80I8K<64, 128, 3, 64, true>) &&
      probeKernel80(groupedDown80I8K<32, 128, 3, 64, true>) &&
      probeKernel80(groupedDown80I8K<64, 64, 3, 64, true>) &&
      probeKernel80(groupedDown80I8K<32, 64, 3, 64, true>) &&
      probeKernel80(groupedDown80I8K<16, 64, 3, 64, true>) &&
      probeKernel80(groupedDown80I8K<32, 128, 3, 32, true>) &&
      probeKernel80(groupedDown80I8K<32, 64, 3, 32, true>) &&
      probeKernel80(groupedDown80I8K<16, 64, 3, 32, true>)
#endif
#if LF_OFOLD_MOE80_V3_ANY
      && probeKernel80(routeAndPrep80TcK<32, false>) &&
      probeKernel80(routeAndPrep80TcK<16, false>) &&
      probeKernel80(groupedUp80V3K<128, 64, 3, false>, 49152) &&
      probeKernel80(groupedUp80V3K<64, 64, 3, false>) &&
      probeKernel80(groupedUp80V3K<32, 64, 3, false>) &&
      probeKernel80(groupedUp80V3K<32, 32, 3, false>) &&
      probeKernel80(groupedUp80V3K<16, 32, 3, false>) &&
      probeKernel80(groupedUp80V3K<128, 64, 3, true>, 49152) &&
      probeKernel80(groupedUp80V3K<64, 64, 3, true>) &&
      probeKernel80(groupedUp80V3K<32, 64, 3, true>) &&
      probeKernel80(groupedUp80V3K<32, 32, 3, true>) &&
      probeKernel80(groupedUp80V3K<16, 32, 3, true>) &&
      probeKernel80(groupedDown80V3K<128, 128, 3, false>, 49152) &&
      probeKernel80(groupedDown80V3K<128, 128, 3, true>, 49152) &&
      probeKernel80(groupedDown80V3K<64, 128, 3, true>) &&
      probeKernel80(groupedDown80V3K<32, 128, 3, true>) &&
      probeKernel80(groupedDown80V3K<64, 64, 3, true>) &&
      probeKernel80(groupedDown80V3K<32, 64, 3, true>) &&
      probeKernel80(groupedDown80V3K<16, 64, 3, true>)
#endif
#if LF_OFOLD_MOE80_I8_V2
      && probeKernel80(routeAndPrep80TcK<32, true>) &&
      probeKernel80(routeAndPrep80TcK<16, true>) &&
      probeKernel80(groupedUp80I8V2K<128, 64, 3, false>, 49152) &&
      probeKernel80(groupedUp80I8V2K<64, 64, 3, false>) &&
      probeKernel80(groupedUp80I8V2K<32, 64, 3, false>) &&
      probeKernel80(groupedUp80I8V2K<16, 64, 3, false>) &&
      probeKernel80(groupedUp80I8V2K<32, 32, 3, false>) &&
      probeKernel80(groupedUp80I8V2K<16, 32, 3, false>) &&
      probeKernel80(groupedUp80I8V2K<128, 64, 3, true>, 49152) &&
      probeKernel80(groupedUp80I8V2K<64, 64, 3, true>) &&
      probeKernel80(groupedUp80I8V2K<32, 64, 3, true>) &&
      probeKernel80(groupedUp80I8V2K<16, 64, 3, true>) &&
      probeKernel80(groupedUp80I8V2K<32, 32, 3, true>) &&
      probeKernel80(groupedUp80I8V2K<16, 32, 3, true>) &&
      probeKernel80(groupedDown80I8V2K<128, 128, 3, 64, false, false>, 49152) &&
      probeKernel80(groupedDown80I8V2K<128, 128, 3, 64, false, true>, 49152) &&
      probeKernel80(groupedDown80I8V2K<64, 128, 3, 64, false, true>) &&
      probeKernel80(groupedDown80I8V2K<32, 128, 3, 64, false, true>) &&
      probeKernel80(groupedDown80I8V2K<64, 64, 3, 64, false, true>) &&
      probeKernel80(groupedDown80I8V2K<32, 64, 3, 64, false, true>) &&
      probeKernel80(groupedDown80I8V2K<16, 64, 3, 64, false, true>) &&
      probeKernel80(groupedDown80I8V2K<32, 128, 3, 32, false, true>) &&
      probeKernel80(groupedDown80I8V2K<32, 64, 3, 32, false, true>) &&
      probeKernel80(groupedDown80I8V2K<16, 64, 3, 32, false, true>) &&
      probeKernel80(groupedDown80I8V2K<128, 128, 3, 64, true, false>, 49152) &&
      probeKernel80(groupedDown80I8V2K<64, 128, 3, 64, true, false>) &&
      probeKernel80(groupedDown80I8V2K<32, 128, 3, 64, true, false>) &&
      probeKernel80(groupedDown80I8V2K<64, 64, 3, 64, true, false>) &&
      probeKernel80(groupedDown80I8V2K<32, 64, 3, 64, true, false>) &&
      probeKernel80(groupedDown80I8V2K<16, 64, 3, 64, true, false>) &&
      probeKernel80(groupedDown80I8V2K<32, 128, 3, 32, true, false>) &&
      probeKernel80(groupedDown80I8V2K<32, 64, 3, 32, true, false>) &&
      probeKernel80(groupedDown80I8V2K<16, 64, 3, 32, true, false>)
#endif
#if LF_OFOLD_MOE80_W6
#if LF_OFOLD_MOE_LP
      && (!(useW6OnDevice(LF_OFOLD_MOE80_W6) || currentDeviceCc() >= 80) || (
      probeKernel80(packMoeWeightI8K) &&
      probeKernel80(packMoeWeightI8FromF32K) &&
#else
      && (!useW6OnDevice(LF_OFOLD_MOE80_W6) || (
#endif
#if LF_OFOLD_MOE80_I8 || LF_OFOLD_MOE80_I8_V2 || LF_OFOLD_MOE80_W6 == 1 || LF_OFOLD_MOE_LP || LF_OFOLD_RUNTIME_FP8
      probeKernel80(packMoeWeightI8K) &&
      probeKernel80(routeAndPrep80W6K<32, true>) &&
      probeKernel80(routeAndPrep80W6K<16, true>) &&
      probeKernel80(combine80H16W6K<16>) &&
      probeKernel80(combine80H16W6K<32>) &&
      probeKernel80(groupedUp80I8W6K<128, 64, 3, false>, 49152) &&
      probeKernel80(groupedUp80I8W6K<64, 64, 3, false>) &&
      probeKernel80(groupedUp80I8W6K<32, 64, 3, false>) &&
      probeKernel80(groupedUp80I8W6K<16, 64, 3, false>) &&
      probeKernel80(groupedUp80I8W6K<32, 32, 3, false>) &&
      probeKernel80(groupedUp80I8W6K<16, 32, 3, false>) &&
      probeKernel80(groupedUp80I8W6K<128, 64, 3, true>, 49152) &&
      probeKernel80(groupedUp80I8W6K<64, 64, 3, true>) &&
      probeKernel80(groupedUp80I8W6K<32, 64, 3, true>) &&
      probeKernel80(groupedUp80I8W6K<16, 64, 3, true>) &&
      probeKernel80(groupedUp80I8W6K<32, 32, 3, true>) &&
      probeKernel80(groupedUp80I8W6K<16, 32, 3, true>) &&
      probeKernel80(groupedDown80I8W6K<128, 128, 3, 64, false, false, true>, 49152) &&
      probeKernel80(groupedDown80I8W6K<128, 128, 3, 64, false, true, true>, 49152) &&
      probeKernel80(groupedDown80I8W6K<64, 128, 3, 64, false, true, true>) &&
      probeKernel80(groupedDown80I8W6K<32, 128, 3, 64, false, true, true>) &&
      probeKernel80(groupedDown80I8W6K<64, 64, 3, 64, false, true, true>) &&
      probeKernel80(groupedDown80I8W6K<32, 64, 3, 64, false, true, true>) &&
      probeKernel80(groupedDown80I8W6K<16, 64, 3, 64, false, true, true>) &&
      probeKernel80(groupedDown80I8W6K<32, 128, 3, 32, false, true, true>) &&
      probeKernel80(groupedDown80I8W6K<32, 64, 3, 32, false, true, true>) &&
      probeKernel80(groupedDown80I8W6K<16, 64, 3, 32, false, true, true>) &&
      probeKernel80(groupedDown80I8W6K<128, 128, 3, 64, true, false, false>, 49152) &&
      probeKernel80(groupedDown80I8W6K<64, 128, 3, 64, true, false, false>) &&
      probeKernel80(groupedDown80I8W6K<32, 128, 3, 64, true, false, false>) &&
      probeKernel80(groupedDown80I8W6K<64, 64, 3, 64, true, false, false>) &&
      probeKernel80(groupedDown80I8W6K<32, 64, 3, 64, true, false, false>) &&
      probeKernel80(groupedDown80I8W6K<16, 64, 3, 64, true, false, false>) &&
      probeKernel80(groupedDown80I8W6K<32, 128, 3, 32, true, false, false>) &&
      probeKernel80(groupedDown80I8W6K<32, 64, 3, 32, true, false, false>) &&
      probeKernel80(groupedDown80I8W6K<16, 64, 3, 32, true, false, false>) &&
#if LF_OFOLD_MOE_ZEROYBH
      (currentDeviceCc() != 89 || (
      probeKernel80(assign80W6ZeroYbhK) &&
      probeKernel80(routeAndPrep80W6K<32, true, true>) &&
      probeKernel80(routeAndPrep80W6K<16, true, true>) &&
      probeKernel80(routeAndPrep80K<32, true, true>) &&
      probeKernel80(routeAndPrep80K<16, true, true>) &&
      probeKernel80(groupedDown80I8W6ZeroYbhK<128, 128, 3, 64, false, false>, 49152) &&
      probeKernel80(groupedDown80I8W6ZeroYbhK<128, 128, 3, 64, false, true>, 49152) &&
      probeKernel80(groupedDown80I8W6ZeroYbhK<64, 128, 3, 64, false, true>) &&
      probeKernel80(groupedDown80I8W6ZeroYbhK<32, 128, 3, 64, false, true>) &&
      probeKernel80(groupedDown80I8W6ZeroYbhK<64, 64, 3, 64, false, true>) &&
      probeKernel80(groupedDown80I8W6ZeroYbhK<32, 64, 3, 64, false, true>) &&
      probeKernel80(groupedDown80I8W6ZeroYbhK<16, 64, 3, 64, false, true>) &&
      probeKernel80(groupedDown80I8W6ZeroYbhK<32, 128, 3, 32, false, true>) &&
      probeKernel80(groupedDown80I8W6ZeroYbhK<32, 64, 3, 32, false, true>) &&
      probeKernel80(groupedDown80I8W6ZeroYbhK<16, 64, 3, 32, false, true>) &&
      probeKernel80(groupedDown80I8W6ZeroYbhK<128, 128, 3, 64, true, false>, 49152) &&
      probeKernel80(groupedDown80I8W6ZeroYbhK<64, 128, 3, 64, true, false>) &&
      probeKernel80(groupedDown80I8W6ZeroYbhK<32, 128, 3, 64, true, false>) &&
      probeKernel80(groupedDown80I8W6ZeroYbhK<64, 64, 3, 64, true, false>) &&
      probeKernel80(groupedDown80I8W6ZeroYbhK<32, 64, 3, 64, true, false>) &&
      probeKernel80(groupedDown80I8W6ZeroYbhK<16, 64, 3, 64, true, false>) &&
      probeKernel80(groupedDown80I8W6ZeroYbhK<32, 128, 3, 32, true, false>) &&
      probeKernel80(groupedDown80I8W6ZeroYbhK<32, 64, 3, 32, true, false>) &&
      probeKernel80(groupedDown80I8W6ZeroYbhK<16, 64, 3, 32, true, false>))) &&
#endif
#endif
      probeKernel80(routeAndPrep80W6K<32, false>) &&
      probeKernel80(routeAndPrep80W6K<16, false>) &&
      probeKernel80(combine80S16W6K<16, 64>) &&
      probeKernel80(combine80S16W6K<32, 64>) &&
      probeKernel80(groupedUp80F16W6K<128, 64, 3, false>, 49152) &&
      probeKernel80(groupedUp80F16W6K<64, 64, 3, false>) &&
      probeKernel80(groupedUp80F16W6K<32, 64, 3, false>) &&
      probeKernel80(groupedUp80F16W6K<32, 32, 3, false>) &&
      probeKernel80(groupedUp80F16W6K<16, 32, 3, false>) &&
      probeKernel80(groupedUp80F16W6K<128, 64, 3, true>, 49152) &&
      probeKernel80(groupedUp80F16W6K<64, 64, 3, true>) &&
      probeKernel80(groupedUp80F16W6K<32, 64, 3, true>) &&
      probeKernel80(groupedUp80F16W6K<32, 32, 3, true>) &&
      probeKernel80(groupedUp80F16W6K<16, 32, 3, true>) &&
      probeKernel80(groupedDown80F16S16W6K<128, 128, 3, false>, 49152) &&
      probeKernel80(groupedDown80F16S16W6K<128, 128, 3, true>, 49152) &&
      probeKernel80(groupedDown80F16S16W6K<64, 128, 3, true>) &&
      probeKernel80(groupedDown80F16S16W6K<32, 128, 3, true>) &&
      probeKernel80(groupedDown80F16S16W6K<64, 64, 3, true>) &&
      probeKernel80(groupedDown80F16S16W6K<32, 64, 3, true>) &&
      probeKernel80(groupedDown80F16S16W6K<16, 64, 3, true>)))
#endif
#if LF_OFOLD_MOE90 && LF_OFOLD_MOE90_S16 && LF_OFOLD_MOE80_W6
      && (currentDeviceCc() != 90 || (
      probeKernel80(combine80S16W6K<16, 64>) &&
      probeKernel80(combine80S16W6K<32, 64>)))
#endif
#if LF_OFOLD_MOE80_V3_ANY && (LF_OFOLD_HALF_MOE_BRIDGE || LF_OFOLD_RUNTIME_FP8)
      && (!useW6OnDevice(LF_OFOLD_HALF_MOE_BRIDGE ? LF_OFOLD_HALF_MOE_BRIDGE : 2) || (
      probeKernel80(routeAndPrep80W6HalfK<32, false>) &&
      probeKernel80(routeAndPrep80W6HalfK<16, false>)
#if LF_OFOLD_MOE80_W6 && (LF_OFOLD_MOE80_I8 || LF_OFOLD_MOE80_I8_V2 || LF_OFOLD_MOE_LP || LF_OFOLD_RUNTIME_FP8)
      && (!(useW6OnDevice(LF_OFOLD_MOE80_W6) || (LF_OFOLD_MOE_LP && currentDeviceCc() >= 80)) || (
      probeKernel80(routeAndPrep80W6HalfK<32, true>) &&
      probeKernel80(routeAndPrep80W6HalfK<16, true>)
#if LF_OFOLD_MOE_ZEROYBH
      && (currentDeviceCc() != 89 || (
      probeKernel80(routeAndPrep80W6HalfK<32, true, true>) &&
      probeKernel80(routeAndPrep80W6HalfK<16, true, true>)))
#endif
      ))
#endif
      ))
#endif
      ;
  if (!ok) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(STREAM, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) return false;
  }
#if LF_OFOLD_MOE90
  if (ok) (void)moe90::ready();
#endif
  state[dev].store(ok ? 1 : -1, std::memory_order_release);
  return ok;
}

inline bool canDispatch80(int C, int Hd) {
  if (!ready80()) return false;
  if (C == 64 && (Hd == 16 || Hd == 32)) return true;
  return (C > 0) && (Hd > 0) && (C % 64 == 0) && (Hd % 32 == 0);
}

inline int chooseBM80(size_t np, int C, int Hd) {
  if (C == 64 && (Hd == 16 || Hd == 32)) return (np <= 1024u) ? 16 : 64;
  if (np <= 512u) return 16;
  if (np <= 1500u || (Hd % 64 != 0)) return 32;
  if (np > 3500u && (C % 128 == 0)) return 128;
  return 64;
}

#if LF_OFOLD_MOE80_V2_ANY
inline int bmShiftOf(int bm) {
  return (bm == 128) ? 7 : ((bm == 64) ? 6 : ((bm == 32) ? 5 : 4));
}

inline int chooseSharedBM80(size_t np, int C, int Hd) {
  if (Hd % 64 != 0) return (np <= 512u) ? 16 : 32;
  if (np >= 8192u && (C % 128 == 0)) return 128;
  if (np >= 4096u) return 64;
  if (np >= 1500u) return 32;
  return 16;
}
#endif  // LF_OFOLD_MOE80_V2_ANY

#if LF_OFOLD_MOE80_I8_V2
inline bool moeSwiglu80I8V2(const L& ff, const float* x, float* out, size_t P, int C, int Hd,
                            const Wp& w1, const Wp& w2, const Wp& w3, const int* groups, const float* valid) {
  const L se = ff.sub("shared_expert");
  const Wp sw1 = se("gate_projection/weight");
  const Wp sw2 = se("value_projection/weight");
  const Wp sw3 = se("output_projection/weight");
  const PackedWeightI8* pw1 = getPackedWeightI8(w1.h, (size_t)NE * (size_t)Hd, C);
  const PackedWeightI8* pw2 = getPackedWeightI8(w2.h, (size_t)NE * (size_t)Hd, C);
  const PackedWeightI8* pw3 = getPackedWeightI8(w3.h, (size_t)NE * (size_t)C, Hd);
  const PackedWeightI8* psw1 = getPackedWeightI8(sw1.h, (size_t)Hd, C);
  const PackedWeightI8* psw2 = getPackedWeightI8(sw2.h, (size_t)Hd, C);
  const PackedWeightI8* psw3 = getPackedWeightI8(sw3.h, (size_t)C, Hd);
  if (!pw1 || !pw2 || !pw3 || !psw1 || !psw2 || !psw3) return false;

  // Deterministic page sizing within 192 MiB scratch cap (depends only on P, C, Hd — never free VRAM).
  const int grp = (Hd % 64 == 0) ? 64 : 32;
  const int numGroups = (Hd + grp - 1) / grp;
  const size_t cap = (size_t)192 << 20;
  const size_t fixed = 8192 + (size_t)(NE + 1) * 128 * (4 + 4 * ((size_t)C + (size_t)numGroups) + (size_t)Hd);
  const size_t perRow = 4 * (2 * (size_t)TOPK + 1)
                      + 4 * ((size_t)TOPK + 1 + (size_t)TOPK * ((size_t)numGroups + (size_t)C))
                      + ((size_t)C + (size_t)TOPK * (size_t)Hd);
  if (fixed >= cap || perRow > cap - fixed) return false;
  const size_t maxByL2 = ((size_t)12 << 20) / std::max<size_t>(1, (size_t)C);
  const size_t page = std::max<size_t>(1, std::min<size_t>(P, std::min<size_t>((cap - fixed) / perRow, std::min<size_t>(maxByL2, (size_t)24576))));
  const int maxBm = chooseBM80(page, C, Hd);
  const int minBm = 16;
  const size_t maxSlots = ((page * TOPK + (size_t)NE * maxBm + maxBm - 1u) / maxBm) * maxBm;
  const size_t maxTileCap = (page * TOPK + (size_t)NE * minBm + minBm - 1u) / minBm;

  auto align64 = [](size_t n) -> size_t { return (n + 63u) & ~size_t(63u); };
  const size_t nMeta = align64((size_t)(3 * NE + 1) + maxTileCap);
  const size_t nSel = align64(page * TOPK);
  const size_t nSlots = align64(maxSlots);
  const size_t nInt = nMeta + nSel + nSlots;
  int* iBuf = tmp<int>(nInt);
  int* meta = iBuf;
  int* sel = meta + nMeta;
  int* slotPos = sel + nSel;
  int *counts = meta, *offset = meta + NE, *cursor = meta + 2 * NE, *nTiles = meta + 3 * NE, *tileExpert = meta + 3 * NE + 1;

  const size_t hbRows = std::max(maxSlots, (page + 127u) & ~size_t(127u));
  const size_t nWsel = align64(page * TOPK);
  const size_t nXScale = align64(page);
  const size_t nHbScale = align64(hbRows * (size_t)numGroups);
  const size_t nFlt = nWsel + nXScale + nHbScale + maxSlots * (size_t)C;
  float* fBuf = tmpf(nFlt);
  float* wsel = fBuf;
  float* xScale = wsel + nWsel;
  float* hbScale = xScale + nXScale;
  float* Yb = hbScale + nHbScale;

  const size_t xBytes = (page * (size_t)C + 255u) & ~size_t(255u);
  const size_t hbBytes = hbRows * (size_t)Hd;
  int8_t* i8Buf = tmp<int8_t>(xBytes + hbBytes);
  int8_t* xi8 = i8Buf;
  int8_t* Hb = i8Buf + xBytes;

  const Wp wRouter = ff("router/weight");
  const bool useTcRouter = (wRouter.h != nullptr) && (C % 32 == 0);
  zero(counts, NE * 4);
  for (size_t p0 = 0; p0 < P; p0 += page) {
    const size_t np = std::min(page, P - p0);
    const float* xp = x + p0 * C;
    float* op = out + p0 * C;
    const float* vp = valid ? valid + p0 : nullptr;
    const int bm = chooseBM80(np, C, Hd);
    const unsigned tiles = (unsigned)((np * TOPK + (size_t)NE * bm) / bm);

    if (useTcRouter) {
      if (np <= 8192u) {
        routeAndPrep80TcK<16, true><<<blocks(np, 16), 128, 0, STREAM>>>(
            xp, wRouter.h, groups + p0, vp, ff("routing_bias"), ff("global_routing_bias"),
            sel, wsel, counts, nullptr, xi8, xScale, np, C);
      } else {
        routeAndPrep80TcK<32, true><<<blocks(np, 32), 128, 0, STREAM>>>(
            xp, wRouter.h, groups + p0, vp, ff("routing_bias"), ff("global_routing_bias"),
            sel, wsel, counts, nullptr, xi8, xScale, np, C);
      }
    } else {
      if (np <= 1024u) {
        routeAndPrep80K<16, true><<<blocks(np, 16), 128, 0, STREAM>>>(
            xp, wRouter, groups + p0, vp, ff("routing_bias"), ff("global_routing_bias"),
            sel, wsel, counts, nullptr, xi8, xScale, np, C);
      } else {
        routeAndPrep80K<32, true><<<blocks(np, 32), 128, 0, STREAM>>>(
            xp, wRouter, groups + p0, vp, ff("routing_bias"), ff("global_routing_bias"),
            sel, wsel, counts, nullptr, xi8, xScale, np, C);
      }
    }
    scan80V2K<<<1, 256, 0, STREAM>>>(counts, offset, cursor, tileExpert, nTiles, slotPos, bmShiftOf(bm));
    assign80K<<<blocks(np * TOPK, 128), 128, 0, STREAM>>>(sel, offset, cursor, slotPos, (uint32_t)(np * TOPK));

    // Shared expert: BN=128 split Up+Down with float4 STG.128 directly into op (zero atomics).
    {
      const int sbm = chooseSharedBM80(np, C, Hd);
      const unsigned sTiles = (unsigned)((np + (size_t)sbm - 1u) / (size_t)sbm);
      if (grp == 64) {
        const unsigned nUp = (unsigned)((Hd + 63) / 64);
        if (sbm == 128) {
          groupedUp80I8V2K<128, 64, 3, true><<<dim3(nUp, sTiles), 256, 49152, STREAM>>>(
              xi8, xScale, nullptr, psw1->w, psw1->scale, psw2->w, psw2->scale, 0, Hd, C, nullptr, nullptr, np, Hb, hbScale, hbRows);
          groupedDown80I8V2K<128, 128, 3, 64, true, false><<<dim3((unsigned)((C + 127) / 128), sTiles), 256, 49152, STREAM>>>(
              Hb, hbScale, hbRows, nullptr, psw3->w, psw3->scale, 0, C, Hd, nullptr, nullptr, np, vp, op);
        } else if (sbm == 64) {
          groupedUp80I8V2K<64, 64, 3, true><<<dim3(nUp, sTiles), 128, 0, STREAM>>>(
              xi8, xScale, nullptr, psw1->w, psw1->scale, psw2->w, psw2->scale, 0, Hd, C, nullptr, nullptr, np, Hb, hbScale, hbRows);
          if (C % 128 == 0) {
            groupedDown80I8V2K<64, 128, 3, 64, true, false><<<dim3((unsigned)((C + 127) / 128), sTiles), 256, 0, STREAM>>>(
                Hb, hbScale, hbRows, nullptr, psw3->w, psw3->scale, 0, C, Hd, nullptr, nullptr, np, vp, op);
          } else {
            groupedDown80I8V2K<64, 64, 3, 64, true, false><<<dim3((unsigned)((C + 63) / 64), sTiles), 128, 0, STREAM>>>(
                Hb, hbScale, hbRows, nullptr, psw3->w, psw3->scale, 0, C, Hd, nullptr, nullptr, np, vp, op);
          }
        } else if (sbm == 32) {
          groupedUp80I8V2K<32, 64, 3, true><<<dim3(nUp, sTiles), 128, 0, STREAM>>>(
              xi8, xScale, nullptr, psw1->w, psw1->scale, psw2->w, psw2->scale, 0, Hd, C, nullptr, nullptr, np, Hb, hbScale, hbRows);
          if (C % 128 == 0) {
            groupedDown80I8V2K<32, 128, 3, 64, true, false><<<dim3((unsigned)((C + 127) / 128), sTiles), 128, 0, STREAM>>>(
                Hb, hbScale, hbRows, nullptr, psw3->w, psw3->scale, 0, C, Hd, nullptr, nullptr, np, vp, op);
          } else {
            groupedDown80I8V2K<32, 64, 3, 64, true, false><<<dim3((unsigned)((C + 63) / 64), sTiles), 128, 0, STREAM>>>(
                Hb, hbScale, hbRows, nullptr, psw3->w, psw3->scale, 0, C, Hd, nullptr, nullptr, np, vp, op);
          }
        } else {
          groupedUp80I8V2K<16, 64, 3, true><<<dim3(nUp, sTiles), 64, 0, STREAM>>>(
              xi8, xScale, nullptr, psw1->w, psw1->scale, psw2->w, psw2->scale, 0, Hd, C, nullptr, nullptr, np, Hb, hbScale, hbRows);
          groupedDown80I8V2K<16, 64, 3, 64, true, false><<<dim3((unsigned)((C + 63) / 64), sTiles), 128, 0, STREAM>>>(
              Hb, hbScale, hbRows, nullptr, psw3->w, psw3->scale, 0, C, Hd, nullptr, nullptr, np, vp, op);
        }
      } else {
        const unsigned nUp = (unsigned)((Hd + 31) / 32);
        if (sbm == 16) {
          groupedUp80I8V2K<16, 32, 3, true><<<dim3(nUp, sTiles), 64, 0, STREAM>>>(
              xi8, xScale, nullptr, psw1->w, psw1->scale, psw2->w, psw2->scale, 0, Hd, C, nullptr, nullptr, np, Hb, hbScale, hbRows);
          groupedDown80I8V2K<16, 64, 3, 32, true, false><<<dim3((unsigned)((C + 63) / 64), sTiles), 128, 0, STREAM>>>(
              Hb, hbScale, hbRows, nullptr, psw3->w, psw3->scale, 0, C, Hd, nullptr, nullptr, np, vp, op);
        } else {
          groupedUp80I8V2K<32, 32, 3, true><<<dim3(nUp, sTiles), 128, 0, STREAM>>>(
              xi8, xScale, nullptr, psw1->w, psw1->scale, psw2->w, psw2->scale, 0, Hd, C, nullptr, nullptr, np, Hb, hbScale, hbRows);
          if (C % 128 == 0) {
            groupedDown80I8V2K<32, 128, 3, 32, true, false><<<dim3((unsigned)((C + 127) / 128), sTiles), 128, 0, STREAM>>>(
                Hb, hbScale, hbRows, nullptr, psw3->w, psw3->scale, 0, C, Hd, nullptr, nullptr, np, vp, op);
          } else {
            groupedDown80I8V2K<32, 64, 3, 32, true, false><<<dim3((unsigned)((C + 63) / 64), sTiles), 128, 0, STREAM>>>(
                Hb, hbScale, hbRows, nullptr, psw3->w, psw3->scale, 0, C, Hd, nullptr, nullptr, np, vp, op);
          }
        }
      }
    }

    // Routed experts: write unweighted private slots to Yb, then fixed-order combine80K into op.
    if (grp == 64) {
      const unsigned nUp = (unsigned)((Hd + 63) / 64);
      if (bm == 128) {
        groupedUp80I8V2K<128, 64, 3, false><<<dim3(nUp, tiles), 256, 49152, STREAM>>>(
            xi8, xScale, slotPos, pw1->w, pw1->scale, pw2->w, pw2->scale, (long long)Hd * C, Hd, C,
            tileExpert, nTiles, 0, Hb, hbScale, hbRows);
        const unsigned nDn = (unsigned)((C + 127) / 128);
        if (Hd >= 256) {
          groupedDown80I8V2K<128, 128, 3, 64, false, false><<<dim3(nDn, tiles), 256, 49152, STREAM>>>(
              Hb, hbScale, hbRows, slotPos, pw3->w, pw3->scale, (long long)C * Hd, C, Hd,
              tileExpert, nTiles, 0, nullptr, Yb);
        } else {
          groupedDown80I8V2K<128, 128, 3, 64, false, true><<<dim3(tiles, nDn), 256, 49152, STREAM>>>(
              Hb, hbScale, hbRows, slotPos, pw3->w, pw3->scale, (long long)C * Hd, C, Hd,
              tileExpert, nTiles, 0, nullptr, Yb);
        }
      } else if (bm == 64) {
        groupedUp80I8V2K<64, 64, 3, false><<<dim3(nUp, tiles), 128, 0, STREAM>>>(
            xi8, xScale, slotPos, pw1->w, pw1->scale, pw2->w, pw2->scale, (long long)Hd * C, Hd, C,
            tileExpert, nTiles, 0, Hb, hbScale, hbRows);
        if (C % 128 == 0) {
          groupedDown80I8V2K<64, 128, 3, 64, false, true><<<dim3(tiles, (unsigned)((C + 127) / 128)), 256, 0, STREAM>>>(
              Hb, hbScale, hbRows, slotPos, pw3->w, pw3->scale, (long long)C * Hd, C, Hd,
              tileExpert, nTiles, 0, nullptr, Yb);
        } else {
          groupedDown80I8V2K<64, 64, 3, 64, false, true><<<dim3(tiles, (unsigned)((C + 63) / 64)), 128, 0, STREAM>>>(
              Hb, hbScale, hbRows, slotPos, pw3->w, pw3->scale, (long long)C * Hd, C, Hd,
              tileExpert, nTiles, 0, nullptr, Yb);
        }
      } else if (bm == 32) {
        groupedUp80I8V2K<32, 64, 3, false><<<dim3(nUp, tiles), 128, 0, STREAM>>>(
            xi8, xScale, slotPos, pw1->w, pw1->scale, pw2->w, pw2->scale, (long long)Hd * C, Hd, C,
            tileExpert, nTiles, 0, Hb, hbScale, hbRows);
        if (C % 128 == 0) {
          groupedDown80I8V2K<32, 128, 3, 64, false, true><<<dim3(tiles, (unsigned)((C + 127) / 128)), 128, 0, STREAM>>>(
              Hb, hbScale, hbRows, slotPos, pw3->w, pw3->scale, (long long)C * Hd, C, Hd,
              tileExpert, nTiles, 0, nullptr, Yb);
        } else {
          groupedDown80I8V2K<32, 64, 3, 64, false, true><<<dim3(tiles, (unsigned)((C + 63) / 64)), 128, 0, STREAM>>>(
              Hb, hbScale, hbRows, slotPos, pw3->w, pw3->scale, (long long)C * Hd, C, Hd,
              tileExpert, nTiles, 0, nullptr, Yb);
        }
      } else {
        groupedUp80I8V2K<16, 64, 3, false><<<dim3(nUp, tiles), 64, 0, STREAM>>>(
            xi8, xScale, slotPos, pw1->w, pw1->scale, pw2->w, pw2->scale, (long long)Hd * C, Hd, C,
            tileExpert, nTiles, 0, Hb, hbScale, hbRows);
        groupedDown80I8V2K<16, 64, 3, 64, false, true><<<dim3(tiles, (unsigned)((C + 63) / 64)), 128, 0, STREAM>>>(
            Hb, hbScale, hbRows, slotPos, pw3->w, pw3->scale, (long long)C * Hd, C, Hd,
            tileExpert, nTiles, 0, nullptr, Yb);
      }
    } else {
      const unsigned nUp = (unsigned)((Hd + 31) / 32);
      if (bm == 16) {
        groupedUp80I8V2K<16, 32, 3, false><<<dim3(nUp, tiles), 64, 0, STREAM>>>(
            xi8, xScale, slotPos, pw1->w, pw1->scale, pw2->w, pw2->scale, (long long)Hd * C, Hd, C,
            tileExpert, nTiles, 0, Hb, hbScale, hbRows);
        groupedDown80I8V2K<16, 64, 3, 32, false, true><<<dim3(tiles, (unsigned)((C + 63) / 64)), 128, 0, STREAM>>>(
            Hb, hbScale, hbRows, slotPos, pw3->w, pw3->scale, (long long)C * Hd, C, Hd,
            tileExpert, nTiles, 0, nullptr, Yb);
      } else {
        groupedUp80I8V2K<32, 32, 3, false><<<dim3(nUp, tiles), 128, 0, STREAM>>>(
            xi8, xScale, slotPos, pw1->w, pw1->scale, pw2->w, pw2->scale, (long long)Hd * C, Hd, C,
            tileExpert, nTiles, 0, Hb, hbScale, hbRows);
        if (C % 128 == 0) {
          groupedDown80I8V2K<32, 128, 3, 32, false, true><<<dim3(tiles, (unsigned)((C + 127) / 128)), 128, 0, STREAM>>>(
              Hb, hbScale, hbRows, slotPos, pw3->w, pw3->scale, (long long)C * Hd, C, Hd,
              tileExpert, nTiles, 0, nullptr, Yb);
        } else {
          groupedDown80I8V2K<32, 64, 3, 32, false, true><<<dim3(tiles, (unsigned)((C + 63) / 64)), 128, 0, STREAM>>>(
              Hb, hbScale, hbRows, slotPos, pw3->w, pw3->scale, (long long)C * Hd, C, Hd,
              tileExpert, nTiles, 0, nullptr, Yb);
        }
      }
    }
    launchCombine80(op, Yb, sel, wsel, vp, np, C);
  }
  fr(iBuf); fr(fBuf); fr(i8Buf);
  return true;
}
#endif

#if LF_OFOLD_MOE80_V3_ANY
inline bool moeSwiglu80V3(const L& ff, const float* x, float* out, size_t P, int C, int Hd,
                          const Wp& w1, const Wp& w2, const Wp& w3, const int* groups, const float* valid) {
  const bool fusedSmall = (C == 64 && (Hd == 16 || Hd == 32));
#if LF_OFOLD_MOE90 && LF_OFOLD_MOE90_S16 && LF_OFOLD_MOE80_W6
  const bool useMoe90 = !fusedSmall && moe90::active();
  const bool useMoe90S16 = useMoe90 && moe90::canUseDownS16(P, C, Hd, w3.h);
  const int maxNumN = (C + 63) / 64;
  const size_t cap = (size_t)192 << 20;
  const size_t fixed = useMoe90S16
      ? (8192 + (size_t)(NE + 1) * 128 * (4 + 2 * (size_t)C + 4 * (size_t)maxNumN + 2 * (size_t)Hd))
      : (8192 + (size_t)(NE + 1) * 128 * (4 + 4 * (size_t)C + 2 * (size_t)Hd));
  const size_t work = fusedSmall ? std::max<size_t>(2 * (size_t)Hd, (size_t)TOPK * (size_t)C)
                                 : ((size_t)TOPK * (size_t)C);
  const size_t perRow = useMoe90S16
      ? (4 * (2 * (size_t)TOPK + 1) + 4 * ((size_t)TOPK + (size_t)TOPK * (size_t)maxNumN)
         + 2 * ((size_t)C + (size_t)TOPK * ((size_t)Hd + (size_t)C)))
      : (4 * (2 * (size_t)TOPK + 1) + 4 * ((size_t)TOPK + work)
         + 2 * ((size_t)C + (fusedSmall ? (size_t)Hd : (size_t)TOPK * (size_t)Hd)));
  if (fixed >= cap || perRow > cap - fixed) return false;
  const size_t maxByL2 = fusedSmall ? (size_t)65536 : (useMoe90S16 ? (size_t)32768 : (size_t)16384);
  const size_t page = std::max<size_t>(1, std::min<size_t>(P, std::min(maxByL2, (cap - fixed) / perRow)));
  const int maxBm = useMoe90S16 ? moe90::chooseDownS16BM(page, C, Hd)
                                : (useMoe90 ? moe90::chooseBM(page, C, Hd) : chooseBM80(page, C, Hd));
#else
  const size_t cap = (size_t)192 << 20;
  const size_t fixed = 8192 + (size_t)(NE + 1) * 128 * (4 + 4 * (size_t)C + 2 * (size_t)Hd);
  const size_t work = fusedSmall ? std::max<size_t>(2 * (size_t)Hd, (size_t)TOPK * (size_t)C)
                                 : ((size_t)TOPK * (size_t)C);
  const size_t perRow = 4 * (2 * (size_t)TOPK + 1) + 4 * ((size_t)TOPK + work)
                      + 2 * ((size_t)C + (fusedSmall ? (size_t)Hd : (size_t)TOPK * (size_t)Hd));
  if (fixed >= cap || perRow > cap - fixed) return false;
  const size_t maxByL2 = fusedSmall ? (size_t)65536 : (size_t)16384;
  const size_t page = std::max<size_t>(1, std::min<size_t>(P, std::min(maxByL2, (cap - fixed) / perRow)));
#if LF_OFOLD_MOE90
  const bool useMoe90 = !fusedSmall && moe90::active();
  const int maxBm = useMoe90 ? moe90::chooseBM(page, C, Hd) : chooseBM80(page, C, Hd);
#else
  const int maxBm = chooseBM80(page, C, Hd);
#endif
#endif
  const int minBm = 16;
  const size_t maxSlots = ((page * TOPK + (size_t)NE * maxBm + maxBm - 1u) / maxBm) * maxBm;
  const size_t maxTileCap = (page * TOPK + (size_t)NE * minBm + minBm - 1u) / minBm;

  auto align64 = [](size_t n) -> size_t { return (n + 63u) & ~size_t(63u); };
  const size_t nMeta = align64((size_t)(3 * NE + 1) + maxTileCap);
  const size_t nSel = align64(page * TOPK);
  const size_t nSlots = align64(maxSlots);
  const size_t nInt = nMeta + nSel + nSlots;
  int* iBuf = tmp<int>(nInt);
  TmpFree<int> iBufG(iBuf);
  int* meta = iBuf;
  int* sel = meta + nMeta;
  int* slotPos = sel + nSel;
  int *counts = meta, *offset = meta + NE, *cursor = meta + 2 * NE, *nTiles = meta + 3 * NE, *tileExpert = meta + 3 * NE + 1;

  const size_t nWsel = align64(page * TOPK);
  const size_t nSgv = align64(page * (size_t)Hd);
#if LF_OFOLD_MOE90 && LF_OFOLD_MOE90_S16 && LF_OFOLD_MOE80_W6
  const size_t nWork = useMoe90S16 ? align64(maxSlots * (size_t)maxNumN)
                                   : (fusedSmall ? std::max(2 * nSgv, maxSlots * (size_t)C) : (maxSlots * (size_t)C));
#else
  const size_t nWork = fusedSmall ? std::max(2 * nSgv, maxSlots * (size_t)C) : (maxSlots * (size_t)C);
#endif
  const size_t nFlt = nWsel + nWork;
  float* fBuf = tmpf(nFlt);
  TmpFree<float> fBufG(fBuf);
  float* wsel = fBuf;
  float* Yb = wsel + nWsel;
#if LF_OFOLD_MOE90 && LF_OFOLD_MOE90_S16 && LF_OFOLD_MOE80_W6
  int16_t* YbS16 = useMoe90S16 ? tmp<int16_t>(align64(maxSlots * (size_t)C)) : nullptr;
  TmpFree<int16_t> YbS16G(YbS16);
#endif

  const size_t nXph = align64(page * (size_t)C);
  const size_t hbElems = align64(fusedSmall ? (page * (size_t)Hd) : std::max(page * (size_t)Hd, maxSlots * (size_t)Hd));
  half* hBuf = tmp<half>(nXph + hbElems);
  TmpFree<half> hBufG(hBuf);
  half* xph = hBuf;
  half* Hb = xph + nXph;

  const L se = ff.sub("shared_expert");
  const Wp sw1 = se("gate_projection/weight");
  const Wp sw2 = se("value_projection/weight");
  const Wp sw3 = se("output_projection/weight");
  const Wp wRouter = ff("router/weight");
  const bool useTcRouter = (wRouter.h != nullptr) && (C % 32 == 0);
  zero(counts, NE * 4);
  for (size_t p0 = 0; p0 < P; p0 += page) {
    const size_t np = std::min(page, P - p0);
    const float* xp = x + p0 * C;
    float* op = out + p0 * C;
    const float* vp = valid ? valid + p0 : nullptr;
#if LF_OFOLD_MOE90 && LF_OFOLD_MOE90_S16 && LF_OFOLD_MOE80_W6
    const int bm = useMoe90S16 ? moe90::chooseDownS16BM(np, C, Hd)
                               : (useMoe90 ? moe90::chooseBM(np, C, Hd) : chooseBM80(np, C, Hd));
#elif LF_OFOLD_MOE90
    const int bm = useMoe90 ? moe90::chooseBM(np, C, Hd) : chooseBM80(np, C, Hd);
#else
    const int bm = chooseBM80(np, C, Hd);
#endif
    const unsigned tiles = (unsigned)((np * TOPK + (size_t)NE * bm) / bm);

    if (useTcRouter) {
      if (np <= 8192u) {
        routeAndPrep80TcK<16, false><<<blocks(np, 16), 128, 0, STREAM>>>(
            xp, wRouter.h, groups + p0, vp, ff("routing_bias"), ff("global_routing_bias"),
            sel, wsel, counts, xph, nullptr, nullptr, np, C);
      } else {
        routeAndPrep80TcK<32, false><<<blocks(np, 32), 128, 0, STREAM>>>(
            xp, wRouter.h, groups + p0, vp, ff("routing_bias"), ff("global_routing_bias"),
            sel, wsel, counts, xph, nullptr, nullptr, np, C);
      }
    } else {
      if (np <= 1024u) {
        routeAndPrep80K<16, false><<<blocks(np, 16), 128, 0, STREAM>>>(
            xp, wRouter, groups + p0, vp, ff("routing_bias"), ff("global_routing_bias"),
            sel, wsel, counts, xph, nullptr, nullptr, np, C);
      } else {
        routeAndPrep80K<32, false><<<blocks(np, 32), 128, 0, STREAM>>>(
            xp, wRouter, groups + p0, vp, ff("routing_bias"), ff("global_routing_bias"),
            sel, wsel, counts, xph, nullptr, nullptr, np, C);
      }
    }
    scan80V2K<<<1, 256, 0, STREAM>>>(counts, offset, cursor, tileExpert, nTiles, slotPos, bmShiftOf(bm));
    assign80K<<<blocks(np * TOPK, 128), 128, 0, STREAM>>>(sel, offset, cursor, slotPos, (uint32_t)(np * TOPK));

    if (fusedSmall) {
      // Only this layout reserves two float projections. Compact Down
      // uses Yb for scales and can have less than nSgv floats in all.
      float* sg = Yb;
      float* sv = sg + nSgv;
      gemm(xph, sw1, sg, np, C, Hd);
      gemm(xph, sw2, sv, np, C, Hd);
      swigluToHalfK<<<blocks((np * (size_t)Hd) >> 2, 256), 256, 0, STREAM>>>(sg, sv, Hb, (np * (size_t)Hd) >> 2);
      gemm(Hb, sw3, op, np, Hd, C);
    } else {
#if LF_OFOLD_MOE90
      const int sbm = useMoe90 ? moe90::chooseSharedBM(np, C, Hd) : chooseSharedBM80(np, C, Hd);
      const unsigned sTiles = (unsigned)((np + (size_t)sbm - 1u) / (size_t)sbm);
      if (!useMoe90 || !moe90::tryGroupedUp(sbm, true, xph, nullptr, sw1.h, sw2.h, 0,
                                            Hd, C, nullptr, nullptr, np, sTiles, Hb, STREAM)) {
        if (sbm == 128) {
          groupedUp80V3K<128, 64, 3, true><<<dim3((unsigned)((Hd + 63) / 64), sTiles), 256, 49152, STREAM>>>(
              xph, nullptr, sw1.h, sw2.h, 0, Hd, C, nullptr, nullptr, np, Hb);
        } else if (sbm == 64) {
          groupedUp80V3K<64, 64, 3, true><<<dim3((unsigned)((Hd + 63) / 64), sTiles), 128, 0, STREAM>>>(
              xph, nullptr, sw1.h, sw2.h, 0, Hd, C, nullptr, nullptr, np, Hb);
        } else if (sbm == 32) {
          if (Hd % 64 == 0) {
            groupedUp80V3K<32, 64, 3, true><<<dim3((unsigned)((Hd + 63) / 64), sTiles), 128, 0, STREAM>>>(
                xph, nullptr, sw1.h, sw2.h, 0, Hd, C, nullptr, nullptr, np, Hb);
          } else {
            groupedUp80V3K<32, 32, 3, true><<<dim3((unsigned)((Hd + 31) / 32), sTiles), 128, 0, STREAM>>>(
                xph, nullptr, sw1.h, sw2.h, 0, Hd, C, nullptr, nullptr, np, Hb);
          }
        } else {
          groupedUp80V3K<16, 32, 3, true><<<dim3((unsigned)((Hd + 31) / 32), sTiles), 64, 0, STREAM>>>(
              xph, nullptr, sw1.h, sw2.h, 0, Hd, C, nullptr, nullptr, np, Hb);
        }
      }
      gemm(Hb, sw3, op, np, Hd, C);
#else
      const int sbm = chooseSharedBM80(np, C, Hd);
      const unsigned sTiles = (unsigned)((np + (size_t)sbm - 1u) / (size_t)sbm);
      if (sbm == 128) {
        groupedUp80V3K<128, 64, 3, true><<<dim3((unsigned)((Hd + 63) / 64), sTiles), 256, 49152, STREAM>>>(
            xph, nullptr, sw1.h, sw2.h, 0, Hd, C, nullptr, nullptr, np, Hb);
      } else if (sbm == 64) {
        groupedUp80V3K<64, 64, 3, true><<<dim3((unsigned)((Hd + 63) / 64), sTiles), 128, 0, STREAM>>>(
            xph, nullptr, sw1.h, sw2.h, 0, Hd, C, nullptr, nullptr, np, Hb);
      } else if (sbm == 32) {
        if (Hd % 64 == 0) {
          groupedUp80V3K<32, 64, 3, true><<<dim3((unsigned)((Hd + 63) / 64), sTiles), 128, 0, STREAM>>>(
              xph, nullptr, sw1.h, sw2.h, 0, Hd, C, nullptr, nullptr, np, Hb);
        } else {
          groupedUp80V3K<32, 32, 3, true><<<dim3((unsigned)((Hd + 31) / 32), sTiles), 128, 0, STREAM>>>(
              xph, nullptr, sw1.h, sw2.h, 0, Hd, C, nullptr, nullptr, np, Hb);
        }
      } else {
        groupedUp80V3K<16, 32, 3, true><<<dim3((unsigned)((Hd + 31) / 32), sTiles), 64, 0, STREAM>>>(
            xph, nullptr, sw1.h, sw2.h, 0, Hd, C, nullptr, nullptr, np, Hb);
      }
      gemm(Hb, sw3, op, np, Hd, C);
#endif
    }

#if LF_OFOLD_MOE80_FS_H16
    if (fusedSmall && !EXACT && ((((uintptr_t)op | (uintptr_t)Yb) & 15u) == 0)) {
      half* YbH = reinterpret_cast<half*>(Yb);
      if (Hd == 16) {
        if (bm == 16) groupedFusedSmall80H16K<16, 16><<<tiles, 32, 0, STREAM>>>(xph, slotPos, w1.h, w2.h, w3.h, tileExpert, nTiles, YbH);
        else          groupedFusedSmall80H16K<64, 16><<<tiles, 128, 0, STREAM>>>(xph, slotPos, w1.h, w2.h, w3.h, tileExpert, nTiles, YbH);
      } else {
        if (bm == 16) groupedFusedSmall80H16K<16, 32><<<tiles, 32, 0, STREAM>>>(xph, slotPos, w1.h, w2.h, w3.h, tileExpert, nTiles, YbH);
        else          groupedFusedSmall80H16K<64, 32><<<tiles, 128, 0, STREAM>>>(xph, slotPos, w1.h, w2.h, w3.h, tileExpert, nTiles, YbH);
      }
#if LF_OFOLD_MOE80_FS_H16_ADD
      float* addDstP = nullptr;
      if (cadHook().dst && cadHook().rowsDone == p0 && (((uintptr_t)cadHook().dst) & 15u) == 0) {
        addDstP = cadHook().dst + p0 * (size_t)C;
        cadHook().rowsDone += np;
      }
      combine80FsH16K<<<blocks(np, 8), 128, 0, STREAM>>>(op, YbH, sel, wsel, vp, np, addDstP);
#else
      combine80FsH16K<<<blocks(np, 8), 128, 0, STREAM>>>(op, YbH, sel, wsel, vp, np);
#endif
      continue;
    }
#endif
    if (fusedSmall) {
      if (Hd == 16) {
        if (bm == 16)
          groupedFusedSmall80K<16, 16><<<tiles, 32, 0, STREAM>>>(xph, slotPos, w1.h, w2.h, w3.h, tileExpert, nTiles, Yb);
        else
          groupedFusedSmall80K<64, 16><<<tiles, 128, 0, STREAM>>>(xph, slotPos, w1.h, w2.h, w3.h, tileExpert, nTiles, Yb);
      } else {
        if (bm == 16)
          groupedFusedSmall80K<16, 32><<<tiles, 32, 0, STREAM>>>(xph, slotPos, w1.h, w2.h, w3.h, tileExpert, nTiles, Yb);
        else
          groupedFusedSmall80K<64, 32><<<tiles, 128, 0, STREAM>>>(xph, slotPos, w1.h, w2.h, w3.h, tileExpert, nTiles, Yb);
      }
    } else {
#if LF_OFOLD_MOE90
      if (!useMoe90 || !moe90::tryGroupedUp(bm, false, xph, slotPos, w1.h, w2.h, (long long)Hd * C,
                                            Hd, C, tileExpert, nTiles, 0, tiles, Hb, STREAM)) {
        if (bm == 16) {
          groupedUp80V3K<16, 32, 3, false><<<dim3((unsigned)((Hd + 31) / 32), tiles), 64, 0, STREAM>>>(
              xph, slotPos, w1.h, w2.h, (long long)Hd * C, Hd, C, tileExpert, nTiles, 0, Hb);
        } else if (bm == 32) {
          if (Hd % 64 == 0) {
            groupedUp80V3K<32, 64, 3, false><<<dim3((unsigned)((Hd + 63) / 64), tiles), 128, 0, STREAM>>>(
                xph, slotPos, w1.h, w2.h, (long long)Hd * C, Hd, C, tileExpert, nTiles, 0, Hb);
          } else {
            groupedUp80V3K<32, 32, 3, false><<<dim3((unsigned)((Hd + 31) / 32), tiles), 128, 0, STREAM>>>(
                xph, slotPos, w1.h, w2.h, (long long)Hd * C, Hd, C, tileExpert, nTiles, 0, Hb);
          }
        } else if (bm == 128) {
          groupedUp80V3K<128, 64, 3, false><<<dim3((unsigned)((Hd + 63) / 64), tiles), 256, 49152, STREAM>>>(
              xph, slotPos, w1.h, w2.h, (long long)Hd * C, Hd, C, tileExpert, nTiles, 0, Hb);
        } else {
          groupedUp80V3K<64, 64, 3, false><<<dim3((unsigned)((Hd + 63) / 64), tiles), 128, 0, STREAM>>>(
              xph, slotPos, w1.h, w2.h, (long long)Hd * C, Hd, C, tileExpert, nTiles, 0, Hb);
        }
      }
      const bool dnTileX = (bm != 128) || (Hd < 256);
#if LF_OFOLD_MOE90_S16 && LF_OFOLD_MOE80_W6
      if (useMoe90S16) {
        if (!moe90::tryGroupedDownS16(bm, dnTileX, Hb, slotPos, w3.h, (long long)C * Hd,
                                      C, Hd, tileExpert, nTiles, tiles, YbS16, Yb, STREAM)) {
          lfFailJob("ofold: groupedDown90S16 declined unexpectedly");
        }
        launchCombine80S16W6(op, YbS16, Yb, sel, wsel, vp, np, C);
        continue;
      }
#endif
      if (!useMoe90 || !moe90::tryGroupedDown(bm, dnTileX, Hb, slotPos, w3.h, (long long)C * Hd,
                                              C, Hd, tileExpert, nTiles, tiles, Yb, STREAM)) {
        if (bm == 16) {
          groupedDown80V3K<16, 64, 3, true><<<dim3(tiles, (unsigned)((C + 63) / 64)), 128, 0, STREAM>>>(
              Hb, slotPos, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, Yb);
        } else if (bm == 32) {
          if (C % 128 == 0) {
            groupedDown80V3K<32, 128, 3, true><<<dim3(tiles, (unsigned)((C + 127) / 128)), 128, 0, STREAM>>>(
                Hb, slotPos, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, Yb);
          } else {
            groupedDown80V3K<32, 64, 3, true><<<dim3(tiles, (unsigned)((C + 63) / 64)), 128, 0, STREAM>>>(
                Hb, slotPos, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, Yb);
          }
        } else if (bm == 128) {
          const unsigned nDn = (unsigned)((C + 127) / 128);
          if (Hd >= 256) {
            groupedDown80V3K<128, 128, 3, false><<<dim3(nDn, tiles), 256, 49152, STREAM>>>(
                Hb, slotPos, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, Yb);
          } else {
            groupedDown80V3K<128, 128, 3, true><<<dim3(tiles, nDn), 256, 49152, STREAM>>>(
                Hb, slotPos, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, Yb);
          }
        } else {
          if (C % 128 == 0) {
            groupedDown80V3K<64, 128, 3, true><<<dim3(tiles, (unsigned)((C + 127) / 128)), 128, 0, STREAM>>>(
                Hb, slotPos, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, Yb);
          } else {
            groupedDown80V3K<64, 64, 3, true><<<dim3(tiles, (unsigned)((C + 63) / 64)), 128, 0, STREAM>>>(
                Hb, slotPos, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, Yb);
          }
        }
      }
#else
      if (bm == 16) {
        groupedUp80V3K<16, 32, 3, false><<<dim3((unsigned)((Hd + 31) / 32), tiles), 64, 0, STREAM>>>(
            xph, slotPos, w1.h, w2.h, (long long)Hd * C, Hd, C, tileExpert, nTiles, 0, Hb);
        groupedDown80V3K<16, 64, 3, true><<<dim3(tiles, (unsigned)((C + 63) / 64)), 128, 0, STREAM>>>(
            Hb, slotPos, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, Yb);
      } else if (bm == 32) {
        if (Hd % 64 == 0) {
          groupedUp80V3K<32, 64, 3, false><<<dim3((unsigned)((Hd + 63) / 64), tiles), 128, 0, STREAM>>>(
              xph, slotPos, w1.h, w2.h, (long long)Hd * C, Hd, C, tileExpert, nTiles, 0, Hb);
        } else {
          groupedUp80V3K<32, 32, 3, false><<<dim3((unsigned)((Hd + 31) / 32), tiles), 128, 0, STREAM>>>(
              xph, slotPos, w1.h, w2.h, (long long)Hd * C, Hd, C, tileExpert, nTiles, 0, Hb);
        }
        if (C % 128 == 0) {
          groupedDown80V3K<32, 128, 3, true><<<dim3(tiles, (unsigned)((C + 127) / 128)), 128, 0, STREAM>>>(
              Hb, slotPos, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, Yb);
        } else {
          groupedDown80V3K<32, 64, 3, true><<<dim3(tiles, (unsigned)((C + 63) / 64)), 128, 0, STREAM>>>(
              Hb, slotPos, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, Yb);
        }
      } else if (bm == 128) {
        groupedUp80V3K<128, 64, 3, false><<<dim3((unsigned)((Hd + 63) / 64), tiles), 256, 49152, STREAM>>>(
            xph, slotPos, w1.h, w2.h, (long long)Hd * C, Hd, C, tileExpert, nTiles, 0, Hb);
        const unsigned nDn = (unsigned)((C + 127) / 128);
        if (Hd >= 256) {
          groupedDown80V3K<128, 128, 3, false><<<dim3(nDn, tiles), 256, 49152, STREAM>>>(
              Hb, slotPos, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, Yb);
        } else {
          groupedDown80V3K<128, 128, 3, true><<<dim3(tiles, nDn), 256, 49152, STREAM>>>(
              Hb, slotPos, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, Yb);
        }
      } else {
        groupedUp80V3K<64, 64, 3, false><<<dim3((unsigned)((Hd + 63) / 64), tiles), 128, 0, STREAM>>>(
            xph, slotPos, w1.h, w2.h, (long long)Hd * C, Hd, C, tileExpert, nTiles, 0, Hb);
        if (C % 128 == 0) {
          groupedDown80V3K<64, 128, 3, true><<<dim3(tiles, (unsigned)((C + 127) / 128)), 128, 0, STREAM>>>(
              Hb, slotPos, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, Yb);
        } else {
          groupedDown80V3K<64, 64, 3, true><<<dim3(tiles, (unsigned)((C + 63) / 64)), 128, 0, STREAM>>>(
              Hb, slotPos, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, Yb);
        }
      }
#endif
    }
    launchCombine80(op, Yb, sel, wsel, vp, np, C);
  }
#if LF_OFOLD_MOE90 && LF_OFOLD_MOE90_S16 && LF_OFOLD_MOE80_W6
  fr(iBuf); fr(fBuf); if (YbS16) fr(YbS16); fr(hBuf);
#else
  fr(iBuf); fr(fBuf); fr(hBuf);
#endif
  return true;
}
#endif

#if LF_OFOLD_MOE80_I8
inline bool moeSwiglu80I8(const L& ff, const float* x, float* out, size_t P, int C, int Hd,
                          const Wp& w1, const Wp& w2, const Wp& w3, const int* groups, const float* valid) {
  const L se = ff.sub("shared_expert");
  const Wp sw1 = se("gate_projection/weight");
  const Wp sw2 = se("value_projection/weight");
  const Wp sw3 = se("output_projection/weight");
  const PackedWeightI8* pw1 = getPackedWeightI8(w1.h, (size_t)NE * (size_t)Hd, C);
  const PackedWeightI8* pw2 = getPackedWeightI8(w2.h, (size_t)NE * (size_t)Hd, C);
  const PackedWeightI8* pw3 = getPackedWeightI8(w3.h, (size_t)NE * (size_t)C, Hd);
  const PackedWeightI8* psw1 = getPackedWeightI8(sw1.h, (size_t)Hd, C);
  const PackedWeightI8* psw2 = getPackedWeightI8(sw2.h, (size_t)Hd, C);
  const PackedWeightI8* psw3 = getPackedWeightI8(sw3.h, (size_t)C, Hd);
  if (!pw1 || !pw2 || !pw3 || !psw1 || !psw2 || !psw3) return false;

  const int grp = (Hd % 64 == 0) ? 64 : 32;
  const int numGroups = (Hd + grp - 1) / grp;
  const size_t cap = (size_t)192 << 20;
  const size_t fixed = 8192 + (size_t)(NE + 1) * 128 * (4 + 4 * ((size_t)C + (size_t)numGroups) + (size_t)Hd);
  const size_t perRow = 4 * (2 * (size_t)TOPK + 1)
                      + 4 * ((size_t)TOPK + 1 + (size_t)TOPK * ((size_t)numGroups + (size_t)C))
                      + ((size_t)C + (size_t)TOPK * (size_t)Hd);
  if (fixed >= cap || perRow > cap - fixed) return false;
  const size_t page = std::max<size_t>(1, std::min<size_t>(P, std::min<size_t>((cap - fixed) / perRow, (size_t)12288)));
  const int maxBm = chooseBM80(page, C, Hd);
  const int minBm = 16;
  const size_t maxSlots = ((page * TOPK + (size_t)NE * maxBm + maxBm - 1u) / maxBm) * maxBm;
  const size_t maxTileCap = (page * TOPK + (size_t)NE * minBm + minBm - 1u) / minBm;

  auto align64 = [](size_t n) -> size_t { return (n + 63u) & ~size_t(63u); };
  const size_t nMeta = align64((size_t)(3 * NE + 1) + maxTileCap);
  const size_t nSel = align64(page * TOPK);
  const size_t nSlots = align64(maxSlots);
  const size_t nInt = nMeta + nSel + nSlots;
  int* iBuf = tmp<int>(nInt);
  int* meta = iBuf;
  int* sel = meta + nMeta;
  int* slotPos = sel + nSel;
  int *counts = meta, *offset = meta + NE, *cursor = meta + 2 * NE, *nTiles = meta + 3 * NE, *tileExpert = meta + 3 * NE + 1;

  const size_t hbRows = std::max(page, maxSlots);
  const size_t nWsel = align64(page * TOPK);
  const size_t nXScale = align64(page);
  const size_t nHbScale = align64(hbRows * (size_t)numGroups);
  const size_t nFlt = nWsel + nXScale + nHbScale + maxSlots * (size_t)C;
  float* fBuf = tmpf(nFlt);
  float* wsel = fBuf;
  float* xScale = wsel + nWsel;
  float* hbScale = xScale + nXScale;
  float* Yb = hbScale + nHbScale;

  const size_t xBytes = (page * (size_t)C + 255u) & ~size_t(255u);
  const size_t hbBytes = hbRows * (size_t)Hd;
  int8_t* i8Buf = tmp<int8_t>(xBytes + hbBytes);
  int8_t* xi8 = i8Buf;
  int8_t* Hb = i8Buf + xBytes;

  zero(counts, NE * 4);
  for (size_t p0 = 0; p0 < P; p0 += page) {
    const size_t np = std::min(page, P - p0);
    const float* xp = x + p0 * C;
    float* op = out + p0 * C;
    const float* vp = valid ? valid + p0 : nullptr;
    const int bm = chooseBM80(np, C, Hd);
    const unsigned tiles = (unsigned)((np * TOPK + (size_t)NE * bm) / bm);

    if (np <= 1024u) {
      routeAndPrep80K<16, true><<<blocks(np, 16), 128, 0, STREAM>>>(
          xp, ff("router/weight"), groups + p0, vp, ff("routing_bias"), ff("global_routing_bias"),
          sel, wsel, counts, nullptr, xi8, xScale, np, C);
    } else {
      routeAndPrep80K<32, true><<<blocks(np, 32), 128, 0, STREAM>>>(
          xp, ff("router/weight"), groups + p0, vp, ff("routing_bias"), ff("global_routing_bias"),
          sel, wsel, counts, nullptr, xi8, xScale, np, C);
    }
    scan80V2K<<<1, 256, 0, STREAM>>>(counts, offset, cursor, tileExpert, nTiles, slotPos, bmShiftOf(bm));
    assign80K<<<blocks(np * TOPK, 128), 128, 0, STREAM>>>(sel, offset, cursor, slotPos, (uint32_t)(np * TOPK));

    const int sbm = chooseSharedBM80(np, C, Hd);
    const unsigned sTiles = (unsigned)((np + (size_t)sbm - 1u) / (size_t)sbm);
    if (grp == 64) {
      const unsigned nUp = (unsigned)((Hd + 63) / 64);
      if (sbm == 128) {
        groupedUp80I8K<128, 64, 3, true><<<dim3(sTiles, nUp), 256, 49152, STREAM>>>(
            xi8, xScale, nullptr, psw1->w, psw1->scale, psw2->w, psw2->scale, 0, Hd, C, nullptr, nullptr, np, Hb, hbScale);
        groupedDown80I8K<128, 64, 3, 64, true><<<dim3(sTiles, (C + 63) / 64), 256, 0, STREAM>>>(
            Hb, hbScale, nullptr, psw3->w, psw3->scale, 0, C, Hd, nullptr, nullptr, np, vp, op);
      } else if (sbm == 64) {
        groupedUp80I8K<64, 64, 3, true><<<dim3(sTiles, nUp), 128, 0, STREAM>>>(
            xi8, xScale, nullptr, psw1->w, psw1->scale, psw2->w, psw2->scale, 0, Hd, C, nullptr, nullptr, np, Hb, hbScale);
        if (C % 128 == 0) {
          groupedDown80I8K<64, 128, 3, 64, true><<<dim3(sTiles, (C + 127) / 128), 256, 0, STREAM>>>(
              Hb, hbScale, nullptr, psw3->w, psw3->scale, 0, C, Hd, nullptr, nullptr, np, vp, op);
        } else {
          groupedDown80I8K<64, 64, 3, 64, true><<<dim3(sTiles, (C + 63) / 64), 128, 0, STREAM>>>(
              Hb, hbScale, nullptr, psw3->w, psw3->scale, 0, C, Hd, nullptr, nullptr, np, vp, op);
        }
      } else if (sbm == 32) {
        groupedUp80I8K<32, 64, 3, true><<<dim3(sTiles, nUp), 128, 0, STREAM>>>(
            xi8, xScale, nullptr, psw1->w, psw1->scale, psw2->w, psw2->scale, 0, Hd, C, nullptr, nullptr, np, Hb, hbScale);
        if (C % 128 == 0) {
          groupedDown80I8K<32, 128, 3, 64, true><<<dim3(sTiles, (C + 127) / 128), 128, 0, STREAM>>>(
              Hb, hbScale, nullptr, psw3->w, psw3->scale, 0, C, Hd, nullptr, nullptr, np, vp, op);
        } else {
          groupedDown80I8K<32, 64, 3, 64, true><<<dim3(sTiles, (C + 63) / 64), 128, 0, STREAM>>>(
              Hb, hbScale, nullptr, psw3->w, psw3->scale, 0, C, Hd, nullptr, nullptr, np, vp, op);
        }
      } else {
        groupedUp80I8K<16, 64, 3, true><<<dim3(sTiles, nUp), 64, 0, STREAM>>>(
            xi8, xScale, nullptr, psw1->w, psw1->scale, psw2->w, psw2->scale, 0, Hd, C, nullptr, nullptr, np, Hb, hbScale);
        groupedDown80I8K<16, 64, 3, 64, true><<<dim3(sTiles, (C + 63) / 64), 128, 0, STREAM>>>(
            Hb, hbScale, nullptr, psw3->w, psw3->scale, 0, C, Hd, nullptr, nullptr, np, vp, op);
      }
    } else {
      const unsigned nUp = (unsigned)((Hd + 31) / 32);
      if (sbm == 16) {
        groupedUp80I8K<16, 32, 3, true><<<dim3(sTiles, nUp), 64, 0, STREAM>>>(
            xi8, xScale, nullptr, psw1->w, psw1->scale, psw2->w, psw2->scale, 0, Hd, C, nullptr, nullptr, np, Hb, hbScale);
        groupedDown80I8K<16, 64, 3, 32, true><<<dim3(sTiles, (C + 63) / 64), 128, 0, STREAM>>>(
            Hb, hbScale, nullptr, psw3->w, psw3->scale, 0, C, Hd, nullptr, nullptr, np, vp, op);
      } else {
        groupedUp80I8K<32, 32, 3, true><<<dim3(sTiles, nUp), 128, 0, STREAM>>>(
            xi8, xScale, nullptr, psw1->w, psw1->scale, psw2->w, psw2->scale, 0, Hd, C, nullptr, nullptr, np, Hb, hbScale);
        if (C % 128 == 0) {
          groupedDown80I8K<32, 128, 3, 32, true><<<dim3(sTiles, (C + 127) / 128), 128, 0, STREAM>>>(
              Hb, hbScale, nullptr, psw3->w, psw3->scale, 0, C, Hd, nullptr, nullptr, np, vp, op);
        } else {
          groupedDown80I8K<32, 64, 3, 32, true><<<dim3(sTiles, (C + 63) / 64), 128, 0, STREAM>>>(
              Hb, hbScale, nullptr, psw3->w, psw3->scale, 0, C, Hd, nullptr, nullptr, np, vp, op);
        }
      }
    }

    if (grp == 64) {
      const unsigned nUp = (unsigned)((Hd + 63) / 64);
      if (bm == 128) {
        groupedUp80I8K<128, 64, 3, false><<<dim3(tiles, nUp), 256, 49152, STREAM>>>(
            xi8, xScale, slotPos, pw1->w, pw1->scale, pw2->w, pw2->scale, (long long)Hd * C, Hd, C,
            tileExpert, nTiles, 0, Hb, hbScale);
        groupedDown80I8K<128, 64, 3, 64, false><<<dim3(tiles, (C + 63) / 64), 256, 0, STREAM>>>(
            Hb, hbScale, slotPos, pw3->w, pw3->scale, (long long)C * Hd, C, Hd,
            tileExpert, nTiles, 0, nullptr, Yb);
      } else if (bm == 64) {
        groupedUp80I8K<64, 64, 3, false><<<dim3(tiles, nUp), 128, 0, STREAM>>>(
            xi8, xScale, slotPos, pw1->w, pw1->scale, pw2->w, pw2->scale, (long long)Hd * C, Hd, C,
            tileExpert, nTiles, 0, Hb, hbScale);
        if (C % 128 == 0) {
          groupedDown80I8K<64, 128, 3, 64, false><<<dim3(tiles, (C + 127) / 128), 256, 0, STREAM>>>(
              Hb, hbScale, slotPos, pw3->w, pw3->scale, (long long)C * Hd, C, Hd,
              tileExpert, nTiles, 0, nullptr, Yb);
        } else {
          groupedDown80I8K<64, 64, 3, 64, false><<<dim3(tiles, (C + 63) / 64), 128, 0, STREAM>>>(
              Hb, hbScale, slotPos, pw3->w, pw3->scale, (long long)C * Hd, C, Hd,
              tileExpert, nTiles, 0, nullptr, Yb);
        }
      } else if (bm == 32) {
        groupedUp80I8K<32, 64, 3, false><<<dim3(tiles, nUp), 128, 0, STREAM>>>(
            xi8, xScale, slotPos, pw1->w, pw1->scale, pw2->w, pw2->scale, (long long)Hd * C, Hd, C,
            tileExpert, nTiles, 0, Hb, hbScale);
        if (C % 128 == 0) {
          groupedDown80I8K<32, 128, 3, 64, false><<<dim3(tiles, (C + 127) / 128), 128, 0, STREAM>>>(
              Hb, hbScale, slotPos, pw3->w, pw3->scale, (long long)C * Hd, C, Hd,
              tileExpert, nTiles, 0, nullptr, Yb);
        } else {
          groupedDown80I8K<32, 64, 3, 64, false><<<dim3(tiles, (C + 63) / 64), 128, 0, STREAM>>>(
              Hb, hbScale, slotPos, pw3->w, pw3->scale, (long long)C * Hd, C, Hd,
              tileExpert, nTiles, 0, nullptr, Yb);
        }
      } else {
        groupedUp80I8K<16, 64, 3, false><<<dim3(tiles, nUp), 64, 0, STREAM>>>(
            xi8, xScale, slotPos, pw1->w, pw1->scale, pw2->w, pw2->scale, (long long)Hd * C, Hd, C,
            tileExpert, nTiles, 0, Hb, hbScale);
        groupedDown80I8K<16, 64, 3, 64, false><<<dim3(tiles, (C + 63) / 64), 128, 0, STREAM>>>(
            Hb, hbScale, slotPos, pw3->w, pw3->scale, (long long)C * Hd, C, Hd,
            tileExpert, nTiles, 0, nullptr, Yb);
      }
    } else {
      const unsigned nUp = (unsigned)((Hd + 31) / 32);
      if (bm == 16) {
        groupedUp80I8K<16, 32, 3, false><<<dim3(tiles, nUp), 64, 0, STREAM>>>(
            xi8, xScale, slotPos, pw1->w, pw1->scale, pw2->w, pw2->scale, (long long)Hd * C, Hd, C,
            tileExpert, nTiles, 0, Hb, hbScale);
        groupedDown80I8K<16, 64, 3, 32, false><<<dim3(tiles, (C + 63) / 64), 128, 0, STREAM>>>(
            Hb, hbScale, slotPos, pw3->w, pw3->scale, (long long)C * Hd, C, Hd,
            tileExpert, nTiles, 0, nullptr, Yb);
      } else {
        groupedUp80I8K<32, 32, 3, false><<<dim3(tiles, nUp), 128, 0, STREAM>>>(
            xi8, xScale, slotPos, pw1->w, pw1->scale, pw2->w, pw2->scale, (long long)Hd * C, Hd, C,
            tileExpert, nTiles, 0, Hb, hbScale);
        if (C % 128 == 0) {
          groupedDown80I8K<32, 128, 3, 32, false><<<dim3(tiles, (C + 127) / 128), 128, 0, STREAM>>>(
              Hb, hbScale, slotPos, pw3->w, pw3->scale, (long long)C * Hd, C, Hd,
              tileExpert, nTiles, 0, nullptr, Yb);
        } else {
          groupedDown80I8K<32, 64, 3, 32, false><<<dim3(tiles, (C + 63) / 64), 128, 0, STREAM>>>(
              Hb, hbScale, slotPos, pw3->w, pw3->scale, (long long)C * Hd, C, Hd,
              tileExpert, nTiles, 0, nullptr, Yb);
        }
      }
    }
    launchCombine80(op, Yb, sel, wsel, vp, np, C);
  }
  fr(iBuf); fr(fBuf); fr(i8Buf);
  return true;
}
#endif

#if LF_OFOLD_MOE80_V2 || LF_OFOLD_MOE80_I8
inline bool moeSwiglu80V2(const L& ff, const float* x, float* out, size_t P, int C, int Hd,
                          const Wp& w1, const Wp& w2, const Wp& w3, const int* groups, const float* valid) {
  const bool fusedSmall = (C == 64 && (Hd == 16 || Hd == 32));
  const size_t cap = (size_t)192 << 20;
  const size_t fixed = 8192 + (size_t)(NE + 1) * 128 * (4 + 4 * (size_t)C + 2 * (size_t)Hd);
  const size_t work = fusedSmall ? std::max<size_t>(2 * (size_t)Hd, (size_t)TOPK * (size_t)C)
                                 : ((size_t)TOPK * (size_t)C);
  const size_t perRow = 4 * (2 * (size_t)TOPK + 1) + 4 * ((size_t)TOPK + work)
                      + 2 * ((size_t)C + (fusedSmall ? (size_t)Hd : (size_t)TOPK * (size_t)Hd));
  if (fixed >= cap || perRow > cap - fixed) return false;
  const size_t maxByL2 = fusedSmall ? (size_t)65536 : (size_t)16384;
  const size_t page = std::max<size_t>(1, std::min<size_t>(P, std::min(maxByL2, (cap - fixed) / perRow)));
#if LF_OFOLD_MOE90
  const bool useMoe90 = !fusedSmall && moe90::active();
  const int maxBm = useMoe90 ? moe90::chooseBM(page, C, Hd) : chooseBM80(page, C, Hd);
#else
  const int maxBm = chooseBM80(page, C, Hd);
#endif
  const int minBm = 16;
  const size_t maxSlots = ((page * TOPK + (size_t)NE * maxBm + maxBm - 1u) / maxBm) * maxBm;
  const size_t maxTileCap = (page * TOPK + (size_t)NE * minBm + minBm - 1u) / minBm;

  auto align64 = [](size_t n) -> size_t { return (n + 63u) & ~size_t(63u); };
  const size_t nMeta = align64((size_t)(3 * NE + 1) + maxTileCap);
  const size_t nSel = align64(page * TOPK);
  const size_t nSlots = align64(maxSlots);
  const size_t nInt = nMeta + nSel + nSlots;
  int* iBuf = tmp<int>(nInt);
  int* meta = iBuf;
  int* sel = meta + nMeta;
  int* slotPos = sel + nSel;
  int *counts = meta, *offset = meta + NE, *cursor = meta + 2 * NE, *nTiles = meta + 3 * NE, *tileExpert = meta + 3 * NE + 1;

  const size_t nWsel = align64(page * TOPK);
  const size_t nSgv = align64(page * (size_t)Hd);
  const size_t nWork = fusedSmall ? std::max(2 * nSgv, maxSlots * (size_t)C) : (maxSlots * (size_t)C);
  const size_t nFlt = nWsel + nWork;
  float* fBuf = tmpf(nFlt);
  float* wsel = fBuf;
  float* Yb = wsel + nWsel;
  float* sg = Yb;
  float* sv = sg + nSgv;

  const size_t nXph = align64(page * (size_t)C);
  const size_t hbElems = align64(fusedSmall ? (page * (size_t)Hd) : std::max(page * (size_t)Hd, maxSlots * (size_t)Hd));
  half* hBuf = tmp<half>(nXph + hbElems);
  half* xph = hBuf;
  half* Hb = xph + nXph;

  const L se = ff.sub("shared_expert");
  const Wp sw1 = se("gate_projection/weight");
  const Wp sw2 = se("value_projection/weight");
  const Wp sw3 = se("output_projection/weight");
  zero(counts, NE * 4);
  for (size_t p0 = 0; p0 < P; p0 += page) {
    const size_t np = std::min(page, P - p0);
    const float* xp = x + p0 * C;
    float* op = out + p0 * C;
    const float* vp = valid ? valid + p0 : nullptr;
    const int bm = chooseBM80(np, C, Hd);
    const unsigned tiles = (unsigned)((np * TOPK + (size_t)NE * bm) / bm);

    if (np <= 1024u) {
      routeAndPrep80K<16, false><<<blocks(np, 16), 128, 0, STREAM>>>(
          xp, ff("router/weight"), groups + p0, vp, ff("routing_bias"), ff("global_routing_bias"),
          sel, wsel, counts, xph, nullptr, nullptr, np, C);
    } else {
      routeAndPrep80K<32, false><<<blocks(np, 32), 128, 0, STREAM>>>(
          xp, ff("router/weight"), groups + p0, vp, ff("routing_bias"), ff("global_routing_bias"),
          sel, wsel, counts, xph, nullptr, nullptr, np, C);
    }
    scan80V2K<<<1, 256, 0, STREAM>>>(counts, offset, cursor, tileExpert, nTiles, slotPos, bmShiftOf(bm));
    assign80K<<<blocks(np * TOPK, 128), 128, 0, STREAM>>>(sel, offset, cursor, slotPos, (uint32_t)(np * TOPK));

    if (fusedSmall) {
      gemm(xph, sw1, sg, np, C, Hd);
      gemm(xph, sw2, sv, np, C, Hd);
      swigluToHalfK<<<blocks((np * (size_t)Hd) >> 2, 256), 256, 0, STREAM>>>(sg, sv, Hb, (np * (size_t)Hd) >> 2);
      gemm(Hb, sw3, op, np, Hd, C);
    } else {
      const int sbm = chooseSharedBM80(np, C, Hd);
      const unsigned sTiles = (unsigned)((np + (size_t)sbm - 1u) / (size_t)sbm);
      if (sbm == 128) {
        groupedUp80V2K<128, 64, 3, true><<<dim3(sTiles, (Hd + 63) / 64), 256, 49152, STREAM>>>(
            xph, nullptr, sw1.h, sw2.h, 0, Hd, C, nullptr, nullptr, np, Hb);
      } else if (sbm == 64) {
        groupedUp80V2K<64, 64, 3, true><<<dim3(sTiles, (Hd + 63) / 64), 128, 0, STREAM>>>(
            xph, nullptr, sw1.h, sw2.h, 0, Hd, C, nullptr, nullptr, np, Hb);
      } else if (sbm == 32) {
        if (Hd % 64 == 0) {
          groupedUp80V2K<32, 64, 3, true><<<dim3(sTiles, (Hd + 63) / 64), 128, 0, STREAM>>>(
              xph, nullptr, sw1.h, sw2.h, 0, Hd, C, nullptr, nullptr, np, Hb);
        } else {
          groupedUp80V2K<32, 32, 3, true><<<dim3(sTiles, (Hd + 31) / 32), 128, 0, STREAM>>>(
              xph, nullptr, sw1.h, sw2.h, 0, Hd, C, nullptr, nullptr, np, Hb);
        }
      } else {
        groupedUp80V2K<16, 32, 3, true><<<dim3(sTiles, (Hd + 31) / 32), 64, 0, STREAM>>>(
            xph, nullptr, sw1.h, sw2.h, 0, Hd, C, nullptr, nullptr, np, Hb);
      }
      gemm(Hb, sw3, op, np, Hd, C);
    }

    if (fusedSmall) {
      if (Hd == 16) {
        if (bm == 16)
          groupedFusedSmall80K<16, 16><<<tiles, 32, 0, STREAM>>>(xph, slotPos, w1.h, w2.h, w3.h, tileExpert, nTiles, Yb);
        else
          groupedFusedSmall80K<64, 16><<<tiles, 128, 0, STREAM>>>(xph, slotPos, w1.h, w2.h, w3.h, tileExpert, nTiles, Yb);
      } else {
        if (bm == 16)
          groupedFusedSmall80K<16, 32><<<tiles, 32, 0, STREAM>>>(xph, slotPos, w1.h, w2.h, w3.h, tileExpert, nTiles, Yb);
        else
          groupedFusedSmall80K<64, 32><<<tiles, 128, 0, STREAM>>>(xph, slotPos, w1.h, w2.h, w3.h, tileExpert, nTiles, Yb);
      }
    } else {
      if (bm == 16) {
        groupedUp80V2K<16, 32, 3, false><<<dim3(tiles, (Hd + 31) / 32), 64, 0, STREAM>>>(
            xph, slotPos, w1.h, w2.h, (long long)Hd * C, Hd, C, tileExpert, nTiles, 0, Hb);
        groupedDown80V2K<16, 64, 3><<<dim3(tiles, (C + 63) / 64), 128, 0, STREAM>>>(
            Hb, slotPos, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, Yb);
      } else if (bm == 32) {
        if (Hd % 64 == 0) {
          groupedUp80V2K<32, 64, 3, false><<<dim3(tiles, (Hd + 63) / 64), 128, 0, STREAM>>>(
              xph, slotPos, w1.h, w2.h, (long long)Hd * C, Hd, C, tileExpert, nTiles, 0, Hb);
        } else {
          groupedUp80V2K<32, 32, 3, false><<<dim3(tiles, (Hd + 31) / 32), 128, 0, STREAM>>>(
              xph, slotPos, w1.h, w2.h, (long long)Hd * C, Hd, C, tileExpert, nTiles, 0, Hb);
        }
        if (C % 128 == 0) {
          groupedDown80V2K<32, 128, 3><<<dim3(tiles, (C + 127) / 128), 128, 0, STREAM>>>(
              Hb, slotPos, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, Yb);
        } else {
          groupedDown80V2K<32, 64, 3><<<dim3(tiles, (C + 63) / 64), 128, 0, STREAM>>>(
              Hb, slotPos, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, Yb);
        }
      } else if (bm == 128) {
        groupedUp80V2K<128, 64, 3, false><<<dim3(tiles, (Hd + 63) / 64), 256, 49152, STREAM>>>(
            xph, slotPos, w1.h, w2.h, (long long)Hd * C, Hd, C, tileExpert, nTiles, 0, Hb);
        groupedDown80V2K<128, 128, 3><<<dim3(tiles, (C + 127) / 128), 256, 49152, STREAM>>>(
            Hb, slotPos, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, Yb);
      } else {
        groupedUp80V2K<64, 64, 3, false><<<dim3(tiles, (Hd + 63) / 64), 128, 0, STREAM>>>(
            xph, slotPos, w1.h, w2.h, (long long)Hd * C, Hd, C, tileExpert, nTiles, 0, Hb);
        if (C % 128 == 0) {
          groupedDown80V2K<64, 128, 3><<<dim3(tiles, (C + 127) / 128), 128, 0, STREAM>>>(
              Hb, slotPos, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, Yb);
        } else {
          groupedDown80V2K<64, 64, 3><<<dim3(tiles, (C + 63) / 64), 128, 0, STREAM>>>(
              Hb, slotPos, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, Yb);
        }
      }
    }
    launchCombine80(op, Yb, sel, wsel, vp, np, C);
  }
  fr(iBuf); fr(fBuf); fr(hBuf);
  return true;
}
#endif


#if LF_OFOLD_MOE80_W6
template <bool IN_HALF>
inline bool moeSwiglu80I8W6Core(const L& ff, const float* xF, const half* xH, float* out, size_t P, int C, int Hd,
                                const PackedWeightI8* pw1, const PackedWeightI8* pw2, const PackedWeightI8* pw3,
                                const PackedWeightI8* psw1, const PackedWeightI8* psw2, const PackedWeightI8* psw3,
                                const int* groups, const float* valid) {
  const Wp wRouter = ff("router/weight");
  const bool useTcRouter = (wRouter.h != nullptr) && (C % 32 == 0) && ((((uintptr_t)wRouter.h) & 15u) == 0);
  if constexpr (IN_HALF) {
    if (!useTcRouter || ((((uintptr_t)xH) & 15u) != 0)) return false;
  }
  if (!pw1 || !pw2 || !pw3 || !psw1 || !psw2 || !psw3) return false;

  // Deterministic page sizing strictly within 192 MiB scratch cap (depends only on P, C, Hd — never free VRAM).
  // Compact half* Yb halves Yb scratch & HBM traffic (28.7->14.3 GB/blk) and nearly doubles page (10.8K->19.5K)!
  const int grp = (Hd % 64 == 0) ? 64 : 32;
  const int numGroups = (Hd + grp - 1) / grp;
  const size_t cap = (size_t)192 << 20;
#if LF_OFOLD_MOE_ZEROYBH
  // Benchmarked on A100 sm_80 (40 MiB L2): MAXPAGE=12288 regressed trunk +6.0..+6.2% vs W6 YbH.
  // Restrict runtime dispatch to sm_89 (72 MiB L2); other arches execute the stock W6 YbH path.
  const bool useZeroYbh = (currentDeviceCc() == 89) && ((C & 15) == 0);
  size_t fixed = 0, perRow = 0, maxPage = 0;
  if (useZeroYbh) {
    fixed = 8192 + (size_t)(NE + 1) * 128 * (8 + 4 * (size_t)numGroups + (size_t)Hd);
    perRow = 4 * (2 * (size_t)TOPK + 1)
           + 4 * ((size_t)TOPK + 1 + (size_t)TOPK * (size_t)numGroups + (size_t)TOPK)
           + (size_t)(C >> 2)
           + ((size_t)C + (size_t)TOPK * (size_t)Hd);
    maxPage = (size_t)LF_OFOLD_MOE_ZEROYBH_MAXPAGE;
  } else {
    fixed = 8192 + (size_t)(NE + 1) * 128 * (4 + 2 * (size_t)C + 4 * (size_t)numGroups + (size_t)Hd);
    perRow = 4 * (2 * (size_t)TOPK + 1)
           + 4 * ((size_t)TOPK + 1 + (size_t)TOPK * (size_t)numGroups)
           + 2 * (size_t)TOPK * (size_t)C
           + ((size_t)C + (size_t)TOPK * (size_t)Hd);
    maxPage = (size_t)32768;
  }
  if (fixed >= cap || perRow > cap - fixed) return false;
  const size_t page = std::max<size_t>(1, std::min<size_t>(P, std::min<size_t>((cap - fixed) / perRow, maxPage)));
#else
  const size_t fixed = 8192 + (size_t)(NE + 1) * 128 * (4 + 2 * (size_t)C + 4 * (size_t)numGroups + (size_t)Hd);
  const size_t perRow = 4 * (2 * (size_t)TOPK + 1)
                      + 4 * ((size_t)TOPK + 1 + (size_t)TOPK * (size_t)numGroups)
                      + 2 * (size_t)TOPK * (size_t)C
                      + ((size_t)C + (size_t)TOPK * (size_t)Hd);
  if (fixed >= cap || perRow > cap - fixed) return false;
  const size_t page = std::max<size_t>(1, std::min<size_t>(P, std::min<size_t>((cap - fixed) / perRow, (size_t)32768)));
#endif
  const int maxBm = chooseBM80(page, C, Hd);
  const int minBm = 16;
  const size_t maxSlots = ((page * TOPK + (size_t)NE * maxBm + maxBm - 1u) / maxBm) * maxBm;
  const size_t maxTileCap = (page * TOPK + (size_t)NE * minBm + minBm - 1u) / minBm;

  auto align64 = [](size_t n) -> size_t { return (n + 63u) & ~size_t(63u); };
  const size_t nMeta = align64((size_t)(3 * NE + 1) + maxTileCap);
  const size_t nSel = align64(page * TOPK);
  const size_t nSlots = align64(maxSlots);
#if LF_OFOLD_MOE_ZEROYBH
  const size_t nNf = useZeroYbh ? align64(page * (size_t)(C >> 4)) : 0u;
  const size_t nInt = nMeta + nSel + nSlots + (useZeroYbh ? (64u + nNf) : 0u);
#else
  const size_t nInt = nMeta + nSel + nSlots;
#endif
  int* iBuf = tmp<int>(nInt);
  TmpFree<int> iBufG(iBuf);
  int* meta = iBuf;
  int* sel = meta + nMeta;
  int* slotPos = sel + nSel;
#if LF_OFOLD_MOE_ZEROYBH
  int* dOvf = useZeroYbh ? (slotPos + nSlots) : nullptr;
  uint32_t* nfClass = useZeroYbh ? reinterpret_cast<uint32_t*>(dOvf + 64) : nullptr;
#endif
  int *counts = meta, *offset = meta + NE, *cursor = meta + 2 * NE, *nTiles = meta + 3 * NE, *tileExpert = meta + 3 * NE + 1;

  const size_t hbRows = std::max(maxSlots, (page + 127u) & ~size_t(127u));
  const size_t nWsel = align64(page * TOPK);
  const size_t nXScale = align64(page);
  const size_t nHbScale = align64(hbRows * (size_t)numGroups);
#if LF_OFOLD_MOE_ZEROYBH
  const size_t nSlotW = useZeroYbh ? align64(maxSlots) : 0u;
  const size_t nFlt = nWsel + nXScale + nHbScale + nSlotW;
#else
  const size_t nFlt = nWsel + nXScale + nHbScale;
#endif
  float* fBuf = tmpf(nFlt);
  TmpFree<float> fBufG(fBuf);
  float* wsel = fBuf;
  float* xScale = wsel + nWsel;
  float* hbScale = xScale + nXScale;
#if LF_OFOLD_MOE_ZEROYBH
  float* slotW = useZeroYbh ? (hbScale + nHbScale) : nullptr;
#endif

#if LF_OFOLD_MOE_ZEROYBH
  half* YbH = useZeroYbh ? nullptr : tmp<half>(maxSlots * (size_t)C);
  TmpFree<half> YbHG(YbH);
#else
  half* YbH = tmp<half>(maxSlots * (size_t)C);
  TmpFree<half> YbHG(YbH);
#endif

  const size_t xBytes = (page * (size_t)C + 255u) & ~size_t(255u);
  const size_t hbBytes = hbRows * (size_t)Hd;
  int8_t* i8Buf = tmp<int8_t>(xBytes + hbBytes);
  TmpFree<int8_t> i8BufG(i8Buf);
  int8_t* xi8 = i8Buf;
  int8_t* Hb = i8Buf + xBytes;

  zero(counts, NE * 4);
#if LF_OFOLD_MOE_ZEROYBH
  if (useZeroYbh) {
    CK(cudaMemsetAsync(dOvf, 0, sizeof(int), STREAM));
    CK(cudaMemsetAsync(nfClass, 0, page * (size_t)(C >> 4) * sizeof(uint32_t), STREAM));
  }
#endif
  for (size_t p0 = 0; p0 < P; p0 += page) {
    const size_t np = std::min(page, P - p0);
    float* op = out + p0 * C;
    const float* vp = valid ? valid + p0 : nullptr;
    const int bm = chooseBM80(np, C, Hd);
    const unsigned tiles = (unsigned)((np * TOPK + (size_t)NE * bm) / bm);

    if constexpr (IN_HALF) {
#if LF_OFOLD_HALF_MOE_BRIDGE || LF_OFOLD_RUNTIME_FP8
      const half* xpH = xH + p0 * (size_t)C;
#if LF_OFOLD_MOE_ZEROYBH
      if (useZeroYbh) {
        if (np <= 8192u) {
          routeAndPrep80W6HalfK<16, true, true><<<blocks(np, 16), 128, 0, STREAM>>>(
              xpH, wRouter.h, groups + p0, vp, ff("routing_bias"), ff("global_routing_bias"),
              sel, wsel, counts, xi8, xScale, np, C);
        } else {
          routeAndPrep80W6HalfK<32, true, true><<<blocks(np, 32), 128, 0, STREAM>>>(
              xpH, wRouter.h, groups + p0, vp, ff("routing_bias"), ff("global_routing_bias"),
              sel, wsel, counts, xi8, xScale, np, C);
        }
      } else
#endif
      {
        if (np <= 8192u) {
          routeAndPrep80W6HalfK<16, true><<<blocks(np, 16), 128, 0, STREAM>>>(
              xpH, wRouter.h, groups + p0, vp, ff("routing_bias"), ff("global_routing_bias"),
              sel, wsel, counts, xi8, xScale, np, C);
        } else {
          routeAndPrep80W6HalfK<32, true><<<blocks(np, 32), 128, 0, STREAM>>>(
              xpH, wRouter.h, groups + p0, vp, ff("routing_bias"), ff("global_routing_bias"),
              sel, wsel, counts, xi8, xScale, np, C);
        }
      }
#else
      (void)xH;
      fr(iBuf); fr(fBuf); if (YbH) fr(YbH); fr(i8Buf);
      return false;
#endif
    } else {
      const float* xp = xF + p0 * (size_t)C;
      if (useTcRouter) {
#if LF_OFOLD_MOE_ZEROYBH
        if (useZeroYbh) {
          if (np <= 8192u) {
            routeAndPrep80W6K<16, true, true><<<blocks(np, 16), 128, 0, STREAM>>>(
                xp, wRouter.h, groups + p0, vp, ff("routing_bias"), ff("global_routing_bias"),
                sel, wsel, counts, nullptr, xi8, xScale, np, C);
          } else {
            routeAndPrep80W6K<32, true, true><<<blocks(np, 32), 128, 0, STREAM>>>(
                xp, wRouter.h, groups + p0, vp, ff("routing_bias"), ff("global_routing_bias"),
                sel, wsel, counts, nullptr, xi8, xScale, np, C);
          }
        } else
#endif
        {
          if (np <= 8192u) {
            routeAndPrep80W6K<16, true><<<blocks(np, 16), 128, 0, STREAM>>>(
                xp, wRouter.h, groups + p0, vp, ff("routing_bias"), ff("global_routing_bias"),
                sel, wsel, counts, nullptr, xi8, xScale, np, C);
          } else {
            routeAndPrep80W6K<32, true><<<blocks(np, 32), 128, 0, STREAM>>>(
                xp, wRouter.h, groups + p0, vp, ff("routing_bias"), ff("global_routing_bias"),
                sel, wsel, counts, nullptr, xi8, xScale, np, C);
          }
        }
      } else {
#if LF_OFOLD_MOE_ZEROYBH
        if (useZeroYbh) {
          if (np <= 1024u) {
            routeAndPrep80K<16, true, true><<<blocks(np, 16), 128, 0, STREAM>>>(
                xp, wRouter, groups + p0, vp, ff("routing_bias"), ff("global_routing_bias"),
                sel, wsel, counts, nullptr, xi8, xScale, np, C);
          } else {
            routeAndPrep80K<32, true, true><<<blocks(np, 32), 128, 0, STREAM>>>(
                xp, wRouter, groups + p0, vp, ff("routing_bias"), ff("global_routing_bias"),
                sel, wsel, counts, nullptr, xi8, xScale, np, C);
          }
        } else
#endif
        {
          if (np <= 1024u) {
            routeAndPrep80K<16, true><<<blocks(np, 16), 128, 0, STREAM>>>(
                xp, wRouter, groups + p0, vp, ff("routing_bias"), ff("global_routing_bias"),
                sel, wsel, counts, nullptr, xi8, xScale, np, C);
          } else {
            routeAndPrep80K<32, true><<<blocks(np, 32), 128, 0, STREAM>>>(
                xp, wRouter, groups + p0, vp, ff("routing_bias"), ff("global_routing_bias"),
                sel, wsel, counts, nullptr, xi8, xScale, np, C);
          }
        }
      }
    }
    scan80V2K<<<1, 256, 0, STREAM>>>(counts, offset, cursor, tileExpert, nTiles, slotPos, bmShiftOf(bm));
#if LF_OFOLD_MOE_ZEROYBH
    if (useZeroYbh) {
    assign80W6ZeroYbhK<<<blocks(np * TOPK, 128), 128, 0, STREAM>>>(sel, wsel, offset, cursor, slotPos, slotW, (uint32_t)(np * TOPK));

    // Routed experts FIRST: split Up -> memset(op,0) -> Down so xi8 stays L2-warm for Up and op stays L2-warm for Down.
    if (grp == 64) {
      const unsigned nUp = (unsigned)((Hd + 63) / 64);
      if (bm == 128) {
        groupedUp80I8W6K<128, 64, 3, false><<<dim3(nUp, tiles), 256, 49152, STREAM>>>(
            xi8, xScale, slotPos, pw1->w, pw1->scale, pw2->w, pw2->scale, (long long)Hd * C, Hd, C,
            tileExpert, nTiles, 0, Hb, hbScale, hbRows);
      } else if (bm == 64) {
        groupedUp80I8W6K<64, 64, 3, false><<<dim3(nUp, tiles), 128, 0, STREAM>>>(
            xi8, xScale, slotPos, pw1->w, pw1->scale, pw2->w, pw2->scale, (long long)Hd * C, Hd, C,
            tileExpert, nTiles, 0, Hb, hbScale, hbRows);
      } else if (bm == 32) {
        groupedUp80I8W6K<32, 64, 3, false><<<dim3(nUp, tiles), 128, 0, STREAM>>>(
            xi8, xScale, slotPos, pw1->w, pw1->scale, pw2->w, pw2->scale, (long long)Hd * C, Hd, C,
            tileExpert, nTiles, 0, Hb, hbScale, hbRows);
      } else {
        groupedUp80I8W6K<16, 64, 3, false><<<dim3(nUp, tiles), 64, 0, STREAM>>>(
            xi8, xScale, slotPos, pw1->w, pw1->scale, pw2->w, pw2->scale, (long long)Hd * C, Hd, C,
            tileExpert, nTiles, 0, Hb, hbScale, hbRows);
      }
    } else {
      const unsigned nUp = (unsigned)((Hd + 31) / 32);
      if (bm == 16) {
        groupedUp80I8W6K<16, 32, 3, false><<<dim3(nUp, tiles), 64, 0, STREAM>>>(
            xi8, xScale, slotPos, pw1->w, pw1->scale, pw2->w, pw2->scale, (long long)Hd * C, Hd, C,
            tileExpert, nTiles, 0, Hb, hbScale, hbRows);
      } else {
        groupedUp80I8W6K<32, 32, 3, false><<<dim3(nUp, tiles), 128, 0, STREAM>>>(
            xi8, xScale, slotPos, pw1->w, pw1->scale, pw2->w, pw2->scale, (long long)Hd * C, Hd, C,
            tileExpert, nTiles, 0, Hb, hbScale, hbRows);
      }
    }
    CK(cudaMemsetAsync(op, 0, np * (size_t)C * sizeof(float), STREAM));
    if (grp == 64) {
      if (bm == 128) {
        const unsigned nDn = (unsigned)((C + 127) / 128);
        if (Hd >= 256) {
          groupedDown80I8W6ZeroYbhK<128, 128, 3, 64, false, false><<<dim3(nDn, tiles), 256, 49152, STREAM>>>(
              Hb, hbScale, hbRows, slotPos, slotW, pw3->w, pw3->scale, (long long)C * Hd, C, Hd,
              tileExpert, nTiles, 0, nullptr, dOvf, nfClass, op);
        } else {
          groupedDown80I8W6ZeroYbhK<128, 128, 3, 64, false, true><<<dim3(tiles, nDn), 256, 49152, STREAM>>>(
              Hb, hbScale, hbRows, slotPos, slotW, pw3->w, pw3->scale, (long long)C * Hd, C, Hd,
              tileExpert, nTiles, 0, nullptr, dOvf, nfClass, op);
        }
      } else if (bm == 64) {
        if (C % 128 == 0) {
          groupedDown80I8W6ZeroYbhK<64, 128, 3, 64, false, true><<<dim3(tiles, (unsigned)((C + 127) / 128)), 256, 0, STREAM>>>(
              Hb, hbScale, hbRows, slotPos, slotW, pw3->w, pw3->scale, (long long)C * Hd, C, Hd,
              tileExpert, nTiles, 0, nullptr, dOvf, nfClass, op);
        } else {
          groupedDown80I8W6ZeroYbhK<64, 64, 3, 64, false, true><<<dim3(tiles, (unsigned)((C + 63) / 64)), 128, 0, STREAM>>>(
              Hb, hbScale, hbRows, slotPos, slotW, pw3->w, pw3->scale, (long long)C * Hd, C, Hd,
              tileExpert, nTiles, 0, nullptr, dOvf, nfClass, op);
        }
      } else if (bm == 32) {
        if (C % 128 == 0) {
          groupedDown80I8W6ZeroYbhK<32, 128, 3, 64, false, true><<<dim3(tiles, (unsigned)((C + 127) / 128)), 128, 0, STREAM>>>(
              Hb, hbScale, hbRows, slotPos, slotW, pw3->w, pw3->scale, (long long)C * Hd, C, Hd,
              tileExpert, nTiles, 0, nullptr, dOvf, nfClass, op);
        } else {
          groupedDown80I8W6ZeroYbhK<32, 64, 3, 64, false, true><<<dim3(tiles, (unsigned)((C + 63) / 64)), 128, 0, STREAM>>>(
              Hb, hbScale, hbRows, slotPos, slotW, pw3->w, pw3->scale, (long long)C * Hd, C, Hd,
              tileExpert, nTiles, 0, nullptr, dOvf, nfClass, op);
        }
      } else {
        groupedDown80I8W6ZeroYbhK<16, 64, 3, 64, false, true><<<dim3(tiles, (unsigned)((C + 63) / 64)), 128, 0, STREAM>>>(
            Hb, hbScale, hbRows, slotPos, slotW, pw3->w, pw3->scale, (long long)C * Hd, C, Hd,
            tileExpert, nTiles, 0, nullptr, dOvf, nfClass, op);
      }
    } else {
      if (bm == 16) {
        groupedDown80I8W6ZeroYbhK<16, 64, 3, 32, false, true><<<dim3(tiles, (unsigned)((C + 63) / 64)), 128, 0, STREAM>>>(
            Hb, hbScale, hbRows, slotPos, slotW, pw3->w, pw3->scale, (long long)C * Hd, C, Hd,
            tileExpert, nTiles, 0, nullptr, dOvf, nfClass, op);
      } else {
        if (C % 128 == 0) {
          groupedDown80I8W6ZeroYbhK<32, 128, 3, 32, false, true><<<dim3(tiles, (unsigned)((C + 127) / 128)), 128, 0, STREAM>>>(
              Hb, hbScale, hbRows, slotPos, slotW, pw3->w, pw3->scale, (long long)C * Hd, C, Hd,
              tileExpert, nTiles, 0, nullptr, dOvf, nfClass, op);
        } else {
          groupedDown80I8W6ZeroYbhK<32, 64, 3, 32, false, true><<<dim3(tiles, (unsigned)((C + 63) / 64)), 128, 0, STREAM>>>(
              Hb, hbScale, hbRows, slotPos, slotW, pw3->w, pw3->scale, (long long)C * Hd, C, Hd,
              tileExpert, nTiles, 0, nullptr, dOvf, nfClass, op);
        }
      }
    }

    // Shared expert LAST: fuses Q15 int32 -> float finalize into shared Down epilogue (0 extra launch!).
    {
      const int sbm = chooseSharedBM80(np, C, Hd);
      const unsigned sTiles = (unsigned)((np + (size_t)sbm - 1u) / (size_t)sbm);
      if (grp == 64) {
        const unsigned nUp = (unsigned)((Hd + 63) / 64);
        if (sbm == 128) {
          groupedUp80I8W6K<128, 64, 3, true><<<dim3(nUp, sTiles), 256, 49152, STREAM>>>(
              xi8, xScale, nullptr, psw1->w, psw1->scale, psw2->w, psw2->scale, 0, Hd, C, nullptr, nullptr, np, Hb, hbScale, hbRows);
          groupedDown80I8W6ZeroYbhK<128, 128, 3, 64, true, false><<<dim3((unsigned)((C + 127) / 128), sTiles), 256, 49152, STREAM>>>(
              Hb, hbScale, hbRows, nullptr, nullptr, psw3->w, psw3->scale, 0, C, Hd, nullptr, nullptr, np, vp, dOvf, nfClass, op);
        } else if (sbm == 64) {
          groupedUp80I8W6K<64, 64, 3, true><<<dim3(nUp, sTiles), 128, 0, STREAM>>>(
              xi8, xScale, nullptr, psw1->w, psw1->scale, psw2->w, psw2->scale, 0, Hd, C, nullptr, nullptr, np, Hb, hbScale, hbRows);
          if (C % 128 == 0) {
            groupedDown80I8W6ZeroYbhK<64, 128, 3, 64, true, false><<<dim3((unsigned)((C + 127) / 128), sTiles), 256, 0, STREAM>>>(
                Hb, hbScale, hbRows, nullptr, nullptr, psw3->w, psw3->scale, 0, C, Hd, nullptr, nullptr, np, vp, dOvf, nfClass, op);
          } else {
            groupedDown80I8W6ZeroYbhK<64, 64, 3, 64, true, false><<<dim3((unsigned)((C + 63) / 64), sTiles), 128, 0, STREAM>>>(
                Hb, hbScale, hbRows, nullptr, nullptr, psw3->w, psw3->scale, 0, C, Hd, nullptr, nullptr, np, vp, dOvf, nfClass, op);
          }
        } else if (sbm == 32) {
          groupedUp80I8W6K<32, 64, 3, true><<<dim3(nUp, sTiles), 128, 0, STREAM>>>(
              xi8, xScale, nullptr, psw1->w, psw1->scale, psw2->w, psw2->scale, 0, Hd, C, nullptr, nullptr, np, Hb, hbScale, hbRows);
          if (C % 128 == 0) {
            groupedDown80I8W6ZeroYbhK<32, 128, 3, 64, true, false><<<dim3((unsigned)((C + 127) / 128), sTiles), 128, 0, STREAM>>>(
                Hb, hbScale, hbRows, nullptr, nullptr, psw3->w, psw3->scale, 0, C, Hd, nullptr, nullptr, np, vp, dOvf, nfClass, op);
          } else {
            groupedDown80I8W6ZeroYbhK<32, 64, 3, 64, true, false><<<dim3((unsigned)((C + 63) / 64), sTiles), 128, 0, STREAM>>>(
                Hb, hbScale, hbRows, nullptr, nullptr, psw3->w, psw3->scale, 0, C, Hd, nullptr, nullptr, np, vp, dOvf, nfClass, op);
          }
        } else {
          groupedUp80I8W6K<16, 64, 3, true><<<dim3(nUp, sTiles), 64, 0, STREAM>>>(
              xi8, xScale, nullptr, psw1->w, psw1->scale, psw2->w, psw2->scale, 0, Hd, C, nullptr, nullptr, np, Hb, hbScale, hbRows);
          groupedDown80I8W6ZeroYbhK<16, 64, 3, 64, true, false><<<dim3((unsigned)((C + 63) / 64), sTiles), 128, 0, STREAM>>>(
              Hb, hbScale, hbRows, nullptr, nullptr, psw3->w, psw3->scale, 0, C, Hd, nullptr, nullptr, np, vp, dOvf, nfClass, op);
        }
      } else {
        const unsigned nUp = (unsigned)((Hd + 31) / 32);
        if (sbm == 16) {
          groupedUp80I8W6K<16, 32, 3, true><<<dim3(nUp, sTiles), 64, 0, STREAM>>>(
              xi8, xScale, nullptr, psw1->w, psw1->scale, psw2->w, psw2->scale, 0, Hd, C, nullptr, nullptr, np, Hb, hbScale, hbRows);
          groupedDown80I8W6ZeroYbhK<16, 64, 3, 32, true, false><<<dim3((unsigned)((C + 63) / 64), sTiles), 128, 0, STREAM>>>(
              Hb, hbScale, hbRows, nullptr, nullptr, psw3->w, psw3->scale, 0, C, Hd, nullptr, nullptr, np, vp, dOvf, nfClass, op);
        } else {
          groupedUp80I8W6K<32, 32, 3, true><<<dim3(nUp, sTiles), 128, 0, STREAM>>>(
              xi8, xScale, nullptr, psw1->w, psw1->scale, psw2->w, psw2->scale, 0, Hd, C, nullptr, nullptr, np, Hb, hbScale, hbRows);
          if (C % 128 == 0) {
            groupedDown80I8W6ZeroYbhK<32, 128, 3, 32, true, false><<<dim3((unsigned)((C + 127) / 128), sTiles), 128, 0, STREAM>>>(
                Hb, hbScale, hbRows, nullptr, nullptr, psw3->w, psw3->scale, 0, C, Hd, nullptr, nullptr, np, vp, dOvf, nfClass, op);
          } else {
            groupedDown80I8W6ZeroYbhK<32, 64, 3, 32, true, false><<<dim3((unsigned)((C + 63) / 64), sTiles), 128, 0, STREAM>>>(
                Hb, hbScale, hbRows, nullptr, nullptr, psw3->w, psw3->scale, 0, C, Hd, nullptr, nullptr, np, vp, dOvf, nfClass, op);
          }
        }
      }
    }
    } else
#endif
    {
    assign80K<<<blocks(np * TOPK, 128), 128, 0, STREAM>>>(sel, offset, cursor, slotPos, (uint32_t)(np * TOPK));

    // Shared expert: FP32 directly into op (zero atomics).
    {
      const int sbm = chooseSharedBM80(np, C, Hd);
      const unsigned sTiles = (unsigned)((np + (size_t)sbm - 1u) / (size_t)sbm);
      if (grp == 64) {
        const unsigned nUp = (unsigned)((Hd + 63) / 64);
        if (sbm == 128) {
          groupedUp80I8W6K<128, 64, 3, true><<<dim3(nUp, sTiles), 256, 49152, STREAM>>>(
              xi8, xScale, nullptr, psw1->w, psw1->scale, psw2->w, psw2->scale, 0, Hd, C, nullptr, nullptr, np, Hb, hbScale, hbRows);
          groupedDown80I8W6K<128, 128, 3, 64, true, false, false><<<dim3((unsigned)((C + 127) / 128), sTiles), 256, 49152, STREAM>>>(
              Hb, hbScale, hbRows, nullptr, psw3->w, psw3->scale, 0, C, Hd, nullptr, nullptr, np, vp, op);
        } else if (sbm == 64) {
          groupedUp80I8W6K<64, 64, 3, true><<<dim3(nUp, sTiles), 128, 0, STREAM>>>(
              xi8, xScale, nullptr, psw1->w, psw1->scale, psw2->w, psw2->scale, 0, Hd, C, nullptr, nullptr, np, Hb, hbScale, hbRows);
          if (C % 128 == 0) {
            groupedDown80I8W6K<64, 128, 3, 64, true, false, false><<<dim3((unsigned)((C + 127) / 128), sTiles), 256, 0, STREAM>>>(
                Hb, hbScale, hbRows, nullptr, psw3->w, psw3->scale, 0, C, Hd, nullptr, nullptr, np, vp, op);
          } else {
            groupedDown80I8W6K<64, 64, 3, 64, true, false, false><<<dim3((unsigned)((C + 63) / 64), sTiles), 128, 0, STREAM>>>(
                Hb, hbScale, hbRows, nullptr, psw3->w, psw3->scale, 0, C, Hd, nullptr, nullptr, np, vp, op);
          }
        } else if (sbm == 32) {
          groupedUp80I8W6K<32, 64, 3, true><<<dim3(nUp, sTiles), 128, 0, STREAM>>>(
              xi8, xScale, nullptr, psw1->w, psw1->scale, psw2->w, psw2->scale, 0, Hd, C, nullptr, nullptr, np, Hb, hbScale, hbRows);
          if (C % 128 == 0) {
            groupedDown80I8W6K<32, 128, 3, 64, true, false, false><<<dim3((unsigned)((C + 127) / 128), sTiles), 128, 0, STREAM>>>(
                Hb, hbScale, hbRows, nullptr, psw3->w, psw3->scale, 0, C, Hd, nullptr, nullptr, np, vp, op);
          } else {
            groupedDown80I8W6K<32, 64, 3, 64, true, false, false><<<dim3((unsigned)((C + 63) / 64), sTiles), 128, 0, STREAM>>>(
                Hb, hbScale, hbRows, nullptr, psw3->w, psw3->scale, 0, C, Hd, nullptr, nullptr, np, vp, op);
          }
        } else {
          groupedUp80I8W6K<16, 64, 3, true><<<dim3(nUp, sTiles), 64, 0, STREAM>>>(
              xi8, xScale, nullptr, psw1->w, psw1->scale, psw2->w, psw2->scale, 0, Hd, C, nullptr, nullptr, np, Hb, hbScale, hbRows);
          groupedDown80I8W6K<16, 64, 3, 64, true, false, false><<<dim3((unsigned)((C + 63) / 64), sTiles), 128, 0, STREAM>>>(
              Hb, hbScale, hbRows, nullptr, psw3->w, psw3->scale, 0, C, Hd, nullptr, nullptr, np, vp, op);
        }
      } else {
        const unsigned nUp = (unsigned)((Hd + 31) / 32);
        if (sbm == 16) {
          groupedUp80I8W6K<16, 32, 3, true><<<dim3(nUp, sTiles), 64, 0, STREAM>>>(
              xi8, xScale, nullptr, psw1->w, psw1->scale, psw2->w, psw2->scale, 0, Hd, C, nullptr, nullptr, np, Hb, hbScale, hbRows);
          groupedDown80I8W6K<16, 64, 3, 32, true, false, false><<<dim3((unsigned)((C + 63) / 64), sTiles), 128, 0, STREAM>>>(
              Hb, hbScale, hbRows, nullptr, psw3->w, psw3->scale, 0, C, Hd, nullptr, nullptr, np, vp, op);
        } else {
          groupedUp80I8W6K<32, 32, 3, true><<<dim3(nUp, sTiles), 128, 0, STREAM>>>(
              xi8, xScale, nullptr, psw1->w, psw1->scale, psw2->w, psw2->scale, 0, Hd, C, nullptr, nullptr, np, Hb, hbScale, hbRows);
          if (C % 128 == 0) {
            groupedDown80I8W6K<32, 128, 3, 32, true, false, false><<<dim3((unsigned)((C + 127) / 128), sTiles), 128, 0, STREAM>>>(
                Hb, hbScale, hbRows, nullptr, psw3->w, psw3->scale, 0, C, Hd, nullptr, nullptr, np, vp, op);
          } else {
            groupedDown80I8W6K<32, 64, 3, 32, true, false, false><<<dim3((unsigned)((C + 63) / 64), sTiles), 128, 0, STREAM>>>(
                Hb, hbScale, hbRows, nullptr, psw3->w, psw3->scale, 0, C, Hd, nullptr, nullptr, np, vp, op);
          }
        }
      }
    }

    // Routed experts: write unweighted private slots to compact half* YbH, then fixed-order combine80H16W6K into op.
    if (grp == 64) {
      const unsigned nUp = (unsigned)((Hd + 63) / 64);
      if (bm == 128) {
        groupedUp80I8W6K<128, 64, 3, false><<<dim3(nUp, tiles), 256, 49152, STREAM>>>(
            xi8, xScale, slotPos, pw1->w, pw1->scale, pw2->w, pw2->scale, (long long)Hd * C, Hd, C,
            tileExpert, nTiles, 0, Hb, hbScale, hbRows);
        const unsigned nDn = (unsigned)((C + 127) / 128);
        if (Hd >= 256) {
          groupedDown80I8W6K<128, 128, 3, 64, false, false, true><<<dim3(nDn, tiles), 256, 49152, STREAM>>>(
              Hb, hbScale, hbRows, slotPos, pw3->w, pw3->scale, (long long)C * Hd, C, Hd,
              tileExpert, nTiles, 0, nullptr, YbH);
        } else {
          groupedDown80I8W6K<128, 128, 3, 64, false, true, true><<<dim3(tiles, nDn), 256, 49152, STREAM>>>(
              Hb, hbScale, hbRows, slotPos, pw3->w, pw3->scale, (long long)C * Hd, C, Hd,
              tileExpert, nTiles, 0, nullptr, YbH);
        }
      } else if (bm == 64) {
        groupedUp80I8W6K<64, 64, 3, false><<<dim3(nUp, tiles), 128, 0, STREAM>>>(
            xi8, xScale, slotPos, pw1->w, pw1->scale, pw2->w, pw2->scale, (long long)Hd * C, Hd, C,
            tileExpert, nTiles, 0, Hb, hbScale, hbRows);
        if (C % 128 == 0) {
          groupedDown80I8W6K<64, 128, 3, 64, false, true, true><<<dim3(tiles, (unsigned)((C + 127) / 128)), 256, 0, STREAM>>>(
              Hb, hbScale, hbRows, slotPos, pw3->w, pw3->scale, (long long)C * Hd, C, Hd,
              tileExpert, nTiles, 0, nullptr, YbH);
        } else {
          groupedDown80I8W6K<64, 64, 3, 64, false, true, true><<<dim3(tiles, (unsigned)((C + 63) / 64)), 128, 0, STREAM>>>(
              Hb, hbScale, hbRows, slotPos, pw3->w, pw3->scale, (long long)C * Hd, C, Hd,
              tileExpert, nTiles, 0, nullptr, YbH);
        }
      } else if (bm == 32) {
        groupedUp80I8W6K<32, 64, 3, false><<<dim3(nUp, tiles), 128, 0, STREAM>>>(
            xi8, xScale, slotPos, pw1->w, pw1->scale, pw2->w, pw2->scale, (long long)Hd * C, Hd, C,
            tileExpert, nTiles, 0, Hb, hbScale, hbRows);
        if (C % 128 == 0) {
          groupedDown80I8W6K<32, 128, 3, 64, false, true, true><<<dim3(tiles, (unsigned)((C + 127) / 128)), 128, 0, STREAM>>>(
              Hb, hbScale, hbRows, slotPos, pw3->w, pw3->scale, (long long)C * Hd, C, Hd,
              tileExpert, nTiles, 0, nullptr, YbH);
        } else {
          groupedDown80I8W6K<32, 64, 3, 64, false, true, true><<<dim3(tiles, (unsigned)((C + 63) / 64)), 128, 0, STREAM>>>(
              Hb, hbScale, hbRows, slotPos, pw3->w, pw3->scale, (long long)C * Hd, C, Hd,
              tileExpert, nTiles, 0, nullptr, YbH);
        }
      } else {
        groupedUp80I8W6K<16, 64, 3, false><<<dim3(nUp, tiles), 64, 0, STREAM>>>(
            xi8, xScale, slotPos, pw1->w, pw1->scale, pw2->w, pw2->scale, (long long)Hd * C, Hd, C,
            tileExpert, nTiles, 0, Hb, hbScale, hbRows);
        groupedDown80I8W6K<16, 64, 3, 64, false, true, true><<<dim3(tiles, (unsigned)((C + 63) / 64)), 128, 0, STREAM>>>(
            Hb, hbScale, hbRows, slotPos, pw3->w, pw3->scale, (long long)C * Hd, C, Hd,
            tileExpert, nTiles, 0, nullptr, YbH);
      }
    } else {
      const unsigned nUp = (unsigned)((Hd + 31) / 32);
      if (bm == 16) {
        groupedUp80I8W6K<16, 32, 3, false><<<dim3(nUp, tiles), 64, 0, STREAM>>>(
            xi8, xScale, slotPos, pw1->w, pw1->scale, pw2->w, pw2->scale, (long long)Hd * C, Hd, C,
            tileExpert, nTiles, 0, Hb, hbScale, hbRows);
        groupedDown80I8W6K<16, 64, 3, 32, false, true, true><<<dim3(tiles, (unsigned)((C + 63) / 64)), 128, 0, STREAM>>>(
            Hb, hbScale, hbRows, slotPos, pw3->w, pw3->scale, (long long)C * Hd, C, Hd,
            tileExpert, nTiles, 0, nullptr, YbH);
      } else {
        groupedUp80I8W6K<32, 32, 3, false><<<dim3(nUp, tiles), 128, 0, STREAM>>>(
            xi8, xScale, slotPos, pw1->w, pw1->scale, pw2->w, pw2->scale, (long long)Hd * C, Hd, C,
            tileExpert, nTiles, 0, Hb, hbScale, hbRows);
        if (C % 128 == 0) {
          groupedDown80I8W6K<32, 128, 3, 32, false, true, true><<<dim3(tiles, (unsigned)((C + 127) / 128)), 128, 0, STREAM>>>(
              Hb, hbScale, hbRows, slotPos, pw3->w, pw3->scale, (long long)C * Hd, C, Hd,
              tileExpert, nTiles, 0, nullptr, YbH);
        } else {
          groupedDown80I8W6K<32, 64, 3, 32, false, true, true><<<dim3(tiles, (unsigned)((C + 63) / 64)), 128, 0, STREAM>>>(
              Hb, hbScale, hbRows, slotPos, pw3->w, pw3->scale, (long long)C * Hd, C, Hd,
              tileExpert, nTiles, 0, nullptr, YbH);
        }
      }
    }
    launchCombine80H16W6(op, YbH, sel, wsel, vp, np, C);
    }
  }
#if LF_OFOLD_MOE_ZEROYBH
  static const bool checkOvf = [] { const char* e = getenv("OFOLD_ZEROYBH_CHECK_OVF"); return e && e[0] && e[0] != '0'; }();
  if (useZeroYbh && checkOvf && !capturingNow()) {
    int hOvf = 0;
    CK(cudaMemcpyAsync(&hOvf, dOvf, sizeof(int), cudaMemcpyDeviceToHost, STREAM));
    CK(cudaStreamSynchronize(STREAM));
    if (hOvf) fprintf(stderr, "ofold-zeroybh: OVERFLOW/NONFINITE detected mask=%d (C=%d Hd=%d P=%zu)\n", hOvf, C, Hd, P);
  }
#endif
  fr(iBuf); fr(fBuf); if (YbH) fr(YbH); fr(i8Buf);
  return true;
}

template <bool IN_HALF>
inline bool moeSwiglu80I8W6Impl(const L& ff, const float* xF, const half* xH, float* out, size_t P, int C, int Hd,
                                const Wp& w1, const Wp& w2, const Wp& w3, const int* groups, const float* valid) {
  const L se = ff.sub("shared_expert");
  const Wp sw1 = se("gate_projection/weight");
  const Wp sw2 = se("value_projection/weight");
  const Wp sw3 = se("output_projection/weight");
  const PackedWeightI8* pw1 = getPackedWeightI8(w1.h, (size_t)NE * (size_t)Hd, C);
  const PackedWeightI8* pw2 = getPackedWeightI8(w2.h, (size_t)NE * (size_t)Hd, C);
  const PackedWeightI8* pw3 = getPackedWeightI8(w3.h, (size_t)NE * (size_t)C, Hd);
  const PackedWeightI8* psw1 = getPackedWeightI8(sw1.h, (size_t)Hd, C);
  const PackedWeightI8* psw2 = getPackedWeightI8(sw2.h, (size_t)Hd, C);
  const PackedWeightI8* psw3 = getPackedWeightI8(sw3.h, (size_t)C, Hd);
  return moeSwiglu80I8W6Core<IN_HALF>(ff, xF, xH, out, P, C, Hd, pw1, pw2, pw3, psw1, psw2, psw3, groups, valid);
}

inline bool moeSwiglu80I8W6(const L& ff, const float* x, float* out, size_t P, int C, int Hd,
                            const Wp& w1, const Wp& w2, const Wp& w3, const int* groups, const float* valid) {
  return moeSwiglu80I8W6Impl<false>(ff, x, nullptr, out, P, C, Hd, w1, w2, w3, groups, valid);
}

inline bool moeSwiglu80F16W6(const L& ff, const float* x, float* out, size_t P, int C, int Hd,
                             const Wp& w1, const Wp& w2, const Wp& w3, const int* groups, const float* valid) {
  const bool fusedSmall = (C == 64 && (Hd == 16 || Hd == 32));
  const int maxNumN = (C + 63) / 64;
  const size_t cap = (size_t)192 << 20;
  const size_t fixed = fusedSmall
      ? (8192 + (size_t)(NE + 1) * 128 * (4 + 4 * (size_t)C + 2 * (size_t)Hd))
      : (8192 + (size_t)(NE + 1) * 128 * (4 + 2 * (size_t)C + 4 * (size_t)maxNumN + 2 * (size_t)Hd));
  const size_t perRow = fusedSmall
      ? (4 * (2 * (size_t)TOPK + 1) + 4 * ((size_t)TOPK + std::max<size_t>(2 * (size_t)Hd, (size_t)TOPK * (size_t)C))
         + 2 * ((size_t)C + (size_t)Hd))
      : (4 * (2 * (size_t)TOPK + 1) + 4 * ((size_t)TOPK + (size_t)TOPK * (size_t)maxNumN)
         + 2 * ((size_t)C + (size_t)TOPK * ((size_t)Hd + (size_t)C)));
  if (fixed >= cap || perRow > cap - fixed) return false;
  const size_t maxByL2 = fusedSmall ? (size_t)65536 : (size_t)32768;
  const size_t page = std::max<size_t>(1, std::min<size_t>(P, std::min(maxByL2, (cap - fixed) / perRow)));
  const int maxBm = chooseBM80(page, C, Hd);
  const int minBm = 16;
  const size_t maxSlots = ((page * TOPK + (size_t)NE * maxBm + maxBm - 1u) / maxBm) * maxBm;
  const size_t maxTileCap = (page * TOPK + (size_t)NE * minBm + minBm - 1u) / minBm;

  auto align64 = [](size_t n) -> size_t { return (n + 63u) & ~size_t(63u); };
  const size_t nMeta = align64((size_t)(3 * NE + 1) + maxTileCap);
  const size_t nSel = align64(page * TOPK);
  const size_t nSlots = align64(maxSlots);
  const size_t nInt = nMeta + nSel + nSlots;
  int* iBuf = tmp<int>(nInt);
  int* meta = iBuf;
  int* sel = meta + nMeta;
  int* slotPos = sel + nSel;
  int *counts = meta, *offset = meta + NE, *cursor = meta + 2 * NE, *nTiles = meta + 3 * NE, *tileExpert = meta + 3 * NE + 1;

  const size_t nWsel = align64(page * TOPK);
  const size_t nSgv = align64(page * (size_t)Hd);
  const size_t nWork = fusedSmall ? std::max(2 * nSgv, maxSlots * (size_t)C)
                                  : align64(maxSlots * (size_t)maxNumN);
  const size_t nFlt = nWsel + nWork;
  float* fBuf = tmpf(nFlt);
  float* wsel = fBuf;
  float* yScale = wsel + nWsel;
  float* YbF = yScale;
  float* sg = YbF;
  float* sv = fusedSmall ? sg + nSgv : nullptr;

  int16_t* YbS16 = fusedSmall ? nullptr : tmp<int16_t>(maxSlots * (size_t)C);

  const size_t nXph = align64(page * (size_t)C);
  const size_t hbElems = align64(fusedSmall ? (page * (size_t)Hd) : std::max(page * (size_t)Hd, maxSlots * (size_t)Hd));
  half* hBuf = tmp<half>(nXph + hbElems);
  half* xph = hBuf;
  half* Hb = xph + nXph;

  const L se = ff.sub("shared_expert");
  const Wp sw1 = se("gate_projection/weight");
  const Wp sw2 = se("value_projection/weight");
  const Wp sw3 = se("output_projection/weight");
  const Wp wRouter = ff("router/weight");
  const bool useTcRouter = (wRouter.h != nullptr) && (C % 32 == 0);
  zero(counts, NE * 4);
  for (size_t p0 = 0; p0 < P; p0 += page) {
    const size_t np = std::min(page, P - p0);
    const float* xp = x + p0 * C;
    float* op = out + p0 * C;
    const float* vp = valid ? valid + p0 : nullptr;
    const int bm = chooseBM80(np, C, Hd);
    const unsigned tiles = (unsigned)((np * TOPK + (size_t)NE * bm) / bm);

    if (useTcRouter) {
      if (np <= 8192u) {
        routeAndPrep80W6K<16, false><<<blocks(np, 16), 128, 0, STREAM>>>(
            xp, wRouter.h, groups + p0, vp, ff("routing_bias"), ff("global_routing_bias"),
            sel, wsel, counts, xph, nullptr, nullptr, np, C);
      } else {
        routeAndPrep80W6K<32, false><<<blocks(np, 32), 128, 0, STREAM>>>(
            xp, wRouter.h, groups + p0, vp, ff("routing_bias"), ff("global_routing_bias"),
            sel, wsel, counts, xph, nullptr, nullptr, np, C);
      }
    } else {
      if (np <= 1024u) {
        routeAndPrep80K<16, false><<<blocks(np, 16), 128, 0, STREAM>>>(
            xp, wRouter, groups + p0, vp, ff("routing_bias"), ff("global_routing_bias"),
            sel, wsel, counts, xph, nullptr, nullptr, np, C);
      } else {
        routeAndPrep80K<32, false><<<blocks(np, 32), 128, 0, STREAM>>>(
            xp, wRouter, groups + p0, vp, ff("routing_bias"), ff("global_routing_bias"),
            sel, wsel, counts, xph, nullptr, nullptr, np, C);
      }
    }
    scan80V2K<<<1, 256, 0, STREAM>>>(counts, offset, cursor, tileExpert, nTiles, slotPos, bmShiftOf(bm));
    assign80K<<<blocks(np * TOPK, 128), 128, 0, STREAM>>>(sel, offset, cursor, slotPos, (uint32_t)(np * TOPK));

    if (fusedSmall) {
      gemm(xph, sw1, sg, np, C, Hd);
      gemm(xph, sw2, sv, np, C, Hd);
      swigluToHalfK<<<blocks((np * (size_t)Hd) >> 2, 256), 256, 0, STREAM>>>(sg, sv, Hb, (np * (size_t)Hd) >> 2);
      gemm(Hb, sw3, op, np, Hd, C);
    } else {
      const int sbm = chooseSharedBM80(np, C, Hd);
      const unsigned sTiles = (unsigned)((np + (size_t)sbm - 1u) / (size_t)sbm);
      if (sbm == 128) {
        groupedUp80F16W6K<128, 64, 3, true><<<dim3((unsigned)((Hd + 63) / 64), sTiles), 256, 49152, STREAM>>>(
            xph, nullptr, sw1.h, sw2.h, 0, Hd, C, nullptr, nullptr, np, Hb);
      } else if (sbm == 64) {
        groupedUp80F16W6K<64, 64, 3, true><<<dim3((unsigned)((Hd + 63) / 64), sTiles), 128, 0, STREAM>>>(
            xph, nullptr, sw1.h, sw2.h, 0, Hd, C, nullptr, nullptr, np, Hb);
      } else if (sbm == 32) {
        if (Hd % 64 == 0) {
          groupedUp80F16W6K<32, 64, 3, true><<<dim3((unsigned)((Hd + 63) / 64), sTiles), 128, 0, STREAM>>>(
              xph, nullptr, sw1.h, sw2.h, 0, Hd, C, nullptr, nullptr, np, Hb);
        } else {
          groupedUp80F16W6K<32, 32, 3, true><<<dim3((unsigned)((Hd + 31) / 32), sTiles), 128, 0, STREAM>>>(
              xph, nullptr, sw1.h, sw2.h, 0, Hd, C, nullptr, nullptr, np, Hb);
        }
      } else {
        groupedUp80F16W6K<16, 32, 3, true><<<dim3((unsigned)((Hd + 31) / 32), sTiles), 64, 0, STREAM>>>(
            xph, nullptr, sw1.h, sw2.h, 0, Hd, C, nullptr, nullptr, np, Hb);
      }
      gemm(Hb, sw3, op, np, Hd, C);
    }

    if (fusedSmall) {
      if (Hd == 16) {
        if (bm == 16)
          groupedFusedSmall80K<16, 16><<<tiles, 32, 0, STREAM>>>(xph, slotPos, w1.h, w2.h, w3.h, tileExpert, nTiles, YbF);
        else
          groupedFusedSmall80K<64, 16><<<tiles, 128, 0, STREAM>>>(xph, slotPos, w1.h, w2.h, w3.h, tileExpert, nTiles, YbF);
      } else {
        if (bm == 16)
          groupedFusedSmall80K<16, 32><<<tiles, 32, 0, STREAM>>>(xph, slotPos, w1.h, w2.h, w3.h, tileExpert, nTiles, YbF);
        else
          groupedFusedSmall80K<64, 32><<<tiles, 128, 0, STREAM>>>(xph, slotPos, w1.h, w2.h, w3.h, tileExpert, nTiles, YbF);
      }
      launchCombine80(op, YbF, sel, wsel, vp, np, C);
    } else {
      if (bm == 16) {
        groupedUp80F16W6K<16, 32, 3, false><<<dim3((unsigned)((Hd + 31) / 32), tiles), 64, 0, STREAM>>>(
            xph, slotPos, w1.h, w2.h, (long long)Hd * C, Hd, C, tileExpert, nTiles, 0, Hb);
        groupedDown80F16S16W6K<16, 64, 3, true><<<dim3(tiles, (unsigned)((C + 63) / 64)), 128, 0, STREAM>>>(
            Hb, slotPos, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, YbS16, yScale);
      } else if (bm == 32) {
        if (Hd % 64 == 0) {
          groupedUp80F16W6K<32, 64, 3, false><<<dim3((unsigned)((Hd + 63) / 64), tiles), 128, 0, STREAM>>>(
              xph, slotPos, w1.h, w2.h, (long long)Hd * C, Hd, C, tileExpert, nTiles, 0, Hb);
        } else {
          groupedUp80F16W6K<32, 32, 3, false><<<dim3((unsigned)((Hd + 31) / 32), tiles), 128, 0, STREAM>>>(
              xph, slotPos, w1.h, w2.h, (long long)Hd * C, Hd, C, tileExpert, nTiles, 0, Hb);
        }
        if (C % 128 == 0) {
          groupedDown80F16S16W6K<32, 128, 3, true><<<dim3(tiles, (unsigned)((C + 127) / 128)), 128, 0, STREAM>>>(
              Hb, slotPos, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, YbS16, yScale);
        } else {
          groupedDown80F16S16W6K<32, 64, 3, true><<<dim3(tiles, (unsigned)((C + 63) / 64)), 128, 0, STREAM>>>(
              Hb, slotPos, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, YbS16, yScale);
        }
      } else if (bm == 128) {
        groupedUp80F16W6K<128, 64, 3, false><<<dim3((unsigned)((Hd + 63) / 64), tiles), 256, 49152, STREAM>>>(
            xph, slotPos, w1.h, w2.h, (long long)Hd * C, Hd, C, tileExpert, nTiles, 0, Hb);
        const unsigned nDn = (unsigned)((C + 127) / 128);
        if (Hd >= 256) {
          groupedDown80F16S16W6K<128, 128, 3, false><<<dim3(nDn, tiles), 256, 49152, STREAM>>>(
              Hb, slotPos, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, YbS16, yScale);
        } else {
          groupedDown80F16S16W6K<128, 128, 3, true><<<dim3(tiles, nDn), 256, 49152, STREAM>>>(
              Hb, slotPos, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, YbS16, yScale);
        }
      } else {
        groupedUp80F16W6K<64, 64, 3, false><<<dim3((unsigned)((Hd + 63) / 64), tiles), 128, 0, STREAM>>>(
            xph, slotPos, w1.h, w2.h, (long long)Hd * C, Hd, C, tileExpert, nTiles, 0, Hb);
        if (C % 128 == 0) {
          groupedDown80F16S16W6K<64, 128, 3, true><<<dim3(tiles, (unsigned)((C + 127) / 128)), 128, 0, STREAM>>>(
              Hb, slotPos, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, YbS16, yScale);
        } else {
          groupedDown80F16S16W6K<64, 64, 3, true><<<dim3(tiles, (unsigned)((C + 63) / 64)), 128, 0, STREAM>>>(
              Hb, slotPos, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, YbS16, yScale);
        }
      }
      launchCombine80S16W6(op, YbS16, yScale, sel, wsel, vp, np, C);
    }
  }
  fr(iBuf); fr(fBuf); if (YbS16) fr(YbS16); fr(hBuf);
  return true;
}
#endif  // LF_OFOLD_MOE80_W6

#if LF_OFOLD_MOE_LP && LF_OFOLD_MOE80_W6
struct PackedMoERegistry {
  void* slab = nullptr;
  size_t slabBytes = 0;
  uint64_t generation = 0;
  std::map<std::pair<std::string, int>, PackedWeightI8> slices;
  bool hooked = false;
  void clear() {
    if (!slab && slices.empty()) return;
    if (!capturingNow()) CK(cudaDeviceSynchronize());
    if (slab) { CK(lfFree(slab)); slab = nullptr; }
    slabBytes = 0;
    slices.clear();
    ++generation;
  }
  void ensureHook();
  const PackedWeightI8* find(const std::string& fullKey, int layerIdx) const {
    auto it = slices.find(std::make_pair(fullKey, layerIdx));
    return (it == slices.end()) ? nullptr : &it->second;
  }
};
inline PackedMoERegistry& packedMoeRegistry() {
  static LF_TLS PackedMoERegistry r;
  return r;
}
inline void PackedMoERegistry::ensureHook() {
  if (hooked) return;
  hooked = true;
  FORGET_HOOKS.push_back([] { if (!OFOLD_COMPACT) packedMoeRegistry().clear(); });
}

inline void collectAndPackMoeI8FromF32(std::set<std::string>& packedKeys) {
  packedKeys.clear();
  if (capturingNow() || !ready80() || currentDeviceCc() < 80) return;
  const std::string pre = "w/";
  const std::string suffix = "feed_forward/gate_weight";
  struct SliceSpec {
    std::string key;
    int layerIdx;
    size_t rows;
    int K;
    size_t srcOffset;
    size_t wOff;
    size_t sOff;
  };
  auto align256 = [](size_t x) -> size_t { return (x + 255u) & ~size_t(255u); };
  std::vector<SliceSpec> specs;
  size_t groups = 0, totalBytes = 0;

  auto validTensor = [&](const std::string& key, size_t nLayers, size_t rows, int K) -> bool {
    auto it = M.index.find(key);
    if (it == M.index.end() || it->second.kind != 't' || it->second.devOffset == Model::DROPPED) return false;
    return M.len(key) == nLayers * rows * (size_t)K;
  };

  for (const auto& kv : M.index) {
    const std::string& k = kv.first;
    if (kv.second.kind != 't' || kv.second.devOffset == Model::DROPPED) continue;
    if (k.compare(0, pre.size(), pre) != 0) continue;
    if (k.size() < suffix.size() || k.compare(k.size() - suffix.size(), suffix.size(), suffix) != 0) continue;
    size_t nLayers = 1;
    int nExp = 0, Hd = 0, C = 0;
    if (M.has(k + "#3")) {
      nLayers = (size_t)M.meta(k + "#0");
      nExp = (int)M.meta(k + "#1");
      Hd = (int)M.meta(k + "#2");
      C = (int)M.meta(k + "#3");
    } else if (M.has(k + "#2")) {
      nExp = (int)M.meta(k + "#0");
      Hd = (int)M.meta(k + "#1");
      C = (int)M.meta(k + "#2");
    } else {
      continue;
    }
    if (nLayers == 0 || nExp != NE || (C == 64 && (Hd == 16 || Hd == 32)) || !canDispatch80(C, Hd)) continue;
    const std::string pfx = k.substr(0, k.size() - std::string("gate_weight").size());
    const std::string k1 = pfx + "gate_weight";
    const std::string k2 = pfx + "value_weight";
    const std::string k3 = pfx + "output_weight";
    const std::string ks1 = pfx + "shared_expert/gate_projection/weight";
    const std::string ks2 = pfx + "shared_expert/value_projection/weight";
    const std::string ks3 = pfx + "shared_expert/output_projection/weight";
    if (!validTensor(k1, nLayers, (size_t)NE * (size_t)Hd, C) ||
        !validTensor(k2, nLayers, (size_t)NE * (size_t)Hd, C) ||
        !validTensor(k3, nLayers, (size_t)NE * (size_t)C, Hd) ||
        !validTensor(ks1, nLayers, (size_t)Hd, C) ||
        !validTensor(ks2, nLayers, (size_t)Hd, C) ||
        !validTensor(ks3, nLayers, (size_t)C, Hd)) {
      continue;
    }
    auto pushTensor = [&](const std::string& key, size_t rows, int K) {
      const size_t stride = rows * (size_t)K;
      const size_t wBytes = align256(stride);
      const size_t sBytes = align256(rows * sizeof(float));
      for (size_t l = 0; l < nLayers; ++l) {
        SliceSpec sp{};
        sp.key = key;
        sp.layerIdx = (int)l;
        sp.rows = rows;
        sp.K = K;
        sp.srcOffset = l * stride;
        sp.wOff = totalBytes;
        sp.sOff = totalBytes + wBytes;
        specs.push_back(sp);
        totalBytes += wBytes + sBytes;
      }
      packedKeys.insert(key);
    };
    pushTensor(k1, (size_t)NE * (size_t)Hd, C);
    pushTensor(k2, (size_t)NE * (size_t)Hd, C);
    pushTensor(k3, (size_t)NE * (size_t)C, Hd);
    pushTensor(ks1, (size_t)Hd, C);
    pushTensor(ks2, (size_t)Hd, C);
    pushTensor(ks3, (size_t)C, Hd);
    ++groups;
  }
  if (specs.empty()) return;

  auto& reg = packedMoeRegistry();
  reg.clear();
  reg.ensureHook();
  void* slab = nullptr;
  cudaError_t err = devMalloc(&slab, totalBytes);
  if (err != cudaSuccess) {
    cudaGetLastError();
#if LF_OFOLD_GRAPH
    tempArena().releaseIdle();
#endif
    trimPool();
    err = devMalloc(&slab, totalBytes);
  }
  if (err != cudaSuccess) {
    packedKeys.clear();
    scratchReportOOM("ofold moe80 packed single slab", totalBytes);
    lfFailJob("ofold: out of device memory for packed INT8 MoE slab");
  }
  reg.slab = slab;
  reg.slabBytes = totalBytes;
  ++reg.generation;
  uint8_t* base = static_cast<uint8_t*>(slab);
  for (const auto& sp : specs) {
    PackedWeightI8 pw{};
    pw.slab = slab;
    pw.w = reinterpret_cast<int8_t*>(base + sp.wOff);
    pw.scale = reinterpret_cast<float*>(base + sp.sOff);
    pw.totalRows = sp.rows;
    pw.K = sp.K;
    const float* src = W(sp.key) + sp.srcOffset;
    packMoeWeightI8FromF32K<<<blocks(sp.rows, 4), 128, 0, STREAM>>>(src, pw.w, pw.scale, sp.rows, sp.K);
    reg.slices.emplace(std::make_pair(sp.key, sp.layerIdx), pw);
  }
  CK(cudaGetLastError());
  CK(cudaStreamSynchronize(STREAM));
  printf("ofold-lp: packed %zu MoE slices (%zu groups) from F32 into single slab (%.2f MiB I8+scale)\n",
         specs.size(), groups, (double)totalBytes / (1024.0 * 1024.0));
}

template <bool IN_HALF>
inline bool moeSwiglu80I8W6PackedImpl(const L& ff, const float* xF, const half* xH, float* out, size_t P, int C, int Hd,
                                      const int* groups, const float* valid) {
  const auto& reg = packedMoeRegistry();
  const int l = (ff.l < 0) ? 0 : ff.l;
  const std::string pfx = SCOPE + ff.p;
  const PackedWeightI8* pw1 = reg.find(pfx + "gate_weight", l);
  const PackedWeightI8* pw2 = reg.find(pfx + "value_weight", l);
  const PackedWeightI8* pw3 = reg.find(pfx + "output_weight", l);
  const PackedWeightI8* psw1 = reg.find(pfx + "shared_expert/gate_projection/weight", l);
  const PackedWeightI8* psw2 = reg.find(pfx + "shared_expert/value_projection/weight", l);
  const PackedWeightI8* psw3 = reg.find(pfx + "shared_expert/output_projection/weight", l);
  if (!pw1 || !pw2 || !pw3 || !psw1 || !psw2 || !psw3) {
    if (OFOLD_COMPACT) {
      char buf[256];
      snprintf(buf, sizeof buf, "ofold-lp: missing packed MoE slice for %s layer %d in compact mode", pfx.c_str(), l);
      lfFailJob(buf);
    }
    static bool warned = false;
    if (!warned) { warned = true; fprintf(stderr, "ofold-lp: WARNING missing packed MoE slice for %s layer %d\n", pfx.c_str(), l); }
    return false;
  }
  return moeSwiglu80I8W6Core<IN_HALF>(ff, xF, xH, out, P, C, Hd, pw1, pw2, pw3, psw1, psw2, psw3, groups, valid);
}

inline bool moeSwiglu80I8W6Packed(const L& ff, const float* x, float* out, size_t P, int C, int Hd,
                                  const int* groups, const float* valid) {
  return moeSwiglu80I8W6PackedImpl<false>(ff, x, nullptr, out, P, C, Hd, groups, valid);
}
#endif

#if LF_OFOLD_MOE80_V3_ANY && (LF_OFOLD_HALF_MOE_BRIDGE || LF_OFOLD_RUNTIME_FP8)
// Direct-Half Exact 16-bit MoE: consumes pre-masked half* xH with ZERO xph buffer and ZERO xph HBM write!
inline bool moeSwiglu80F16Half(const L& ff, const half* xH, float* out, size_t P, int C, int Hd,
                               const Wp& w1, const Wp& w2, const Wp& w3, const int* groups, const float* valid) {
  const Wp wRouter = ff("router/weight");
  if (!wRouter.h || (C % 32 != 0) || ((((uintptr_t)wRouter.h | (uintptr_t)xH) & 15u) != 0)) return false;
  const bool fusedSmall = (C == 64 && (Hd == 16 || Hd == 32));
  if (fusedSmall) return false;
#if LF_OFOLD_MOE90 && LF_OFOLD_MOE90_S16 && LF_OFOLD_MOE80_W6
  const bool useW6S16 = useW6OnDevice(LF_OFOLD_MOE80_W6);
  const bool useMoe90 = !useW6S16 && moe90::active();
  const bool useMoe90S16 = useMoe90 && moe90::canUseDownS16(P, C, Hd, w3.h);
  const bool useS16 = useW6S16 || useMoe90S16;
#elif LF_OFOLD_MOE80_W6
  const bool useS16 = useW6OnDevice(LF_OFOLD_MOE80_W6);
#else
  constexpr bool useS16 = false;
#endif
  const int maxNumN = (C + 63) / 64;
  const size_t cap = (size_t)192 << 20;
  const size_t fixed = useS16
      ? (8192 + (size_t)(NE + 1) * 128 * (4 + 2 * (size_t)C + 4 * (size_t)maxNumN + 2 * (size_t)Hd))
      : (8192 + (size_t)(NE + 1) * 128 * (4 + 4 * (size_t)C + 2 * (size_t)Hd));
  const size_t perRow = useS16
      ? (4 * (2 * (size_t)TOPK + 1) + 4 * ((size_t)TOPK + (size_t)TOPK * (size_t)maxNumN)
         + 2 * ((size_t)TOPK * ((size_t)Hd + (size_t)C)))
      : (4 * (2 * (size_t)TOPK + 1) + 4 * ((size_t)TOPK + (size_t)TOPK * (size_t)C)
         + 2 * ((size_t)TOPK * (size_t)Hd));
  if (fixed >= cap || perRow > cap - fixed) return false;
  const size_t maxByL2 = useS16 ? (size_t)32768 : (size_t)16384;
  const size_t page = std::max<size_t>(1, std::min<size_t>(P, std::min(maxByL2, (cap - fixed) / perRow)));
#if LF_OFOLD_MOE90 && LF_OFOLD_MOE90_S16 && LF_OFOLD_MOE80_W6
  const int maxBm = useMoe90S16 ? moe90::chooseDownS16BM(page, C, Hd)
                                : (useMoe90 ? moe90::chooseBM(page, C, Hd) : chooseBM80(page, C, Hd));
#elif LF_OFOLD_MOE90
  const bool useMoe90 = !useS16 && moe90::active();
  const int maxBm = useMoe90 ? moe90::chooseBM(page, C, Hd) : chooseBM80(page, C, Hd);
#else
  const int maxBm = chooseBM80(page, C, Hd);
#endif
  const int minBm = 16;
  const size_t maxSlots = ((page * TOPK + (size_t)NE * maxBm + maxBm - 1u) / maxBm) * maxBm;
  const size_t maxTileCap = (page * TOPK + (size_t)NE * minBm + minBm - 1u) / minBm;

  auto align64 = [](size_t n) -> size_t { return (n + 63u) & ~size_t(63u); };
  const size_t nMeta = align64((size_t)(3 * NE + 1) + maxTileCap);
  const size_t nSel = align64(page * TOPK);
  const size_t nSlots = align64(maxSlots);
  int* iBuf = tmp<int>(nMeta + nSel + nSlots);
  TmpFree<int> iBufG(iBuf);
  int* meta = iBuf;
  int* sel = meta + nMeta;
  int* slotPos = sel + nSel;
  int *counts = meta, *offset = meta + NE, *cursor = meta + 2 * NE, *nTiles = meta + 3 * NE, *tileExpert = meta + 3 * NE + 1;

  const size_t nWsel = align64(page * TOPK);
  const size_t nWork = useS16 ? align64(maxSlots * (size_t)maxNumN) : align64(maxSlots * (size_t)C);
  float* fBuf = tmpf(nWsel + nWork);
  TmpFree<float> fBufG(fBuf);
  float* wsel = fBuf;
  float* yWork = wsel + nWsel;

  int16_t* YbS16 = useS16 ? tmp<int16_t>(maxSlots * (size_t)C) : nullptr;
  TmpFree<int16_t> YbS16G(YbS16);
  half* Hb = tmp<half>(align64(std::max(page * (size_t)Hd, maxSlots * (size_t)Hd)));
  TmpFree<half> HbG(Hb);

  const L se = ff.sub("shared_expert");
  const Wp sw1 = se("gate_projection/weight");
  const Wp sw2 = se("value_projection/weight");
  const Wp sw3 = se("output_projection/weight");
  zero(counts, NE * 4);
  for (size_t p0 = 0; p0 < P; p0 += page) {
    const size_t np = std::min(page, P - p0);
    const half* xpH = xH + p0 * (size_t)C;
    float* op = out + p0 * (size_t)C;
    const float* vp = valid ? valid + p0 : nullptr;
#if LF_OFOLD_MOE90 && LF_OFOLD_MOE90_S16 && LF_OFOLD_MOE80_W6
    const int bm = useMoe90S16 ? moe90::chooseDownS16BM(np, C, Hd)
                               : (useMoe90 ? moe90::chooseBM(np, C, Hd) : chooseBM80(np, C, Hd));
#elif LF_OFOLD_MOE90
    const int bm = useMoe90 ? moe90::chooseBM(np, C, Hd) : chooseBM80(np, C, Hd);
#else
    const int bm = chooseBM80(np, C, Hd);
#endif
    const unsigned tiles = (unsigned)((np * TOPK + (size_t)NE * bm) / bm);

    if (np <= 8192u) {
      routeAndPrep80W6HalfK<16, false><<<blocks(np, 16), 128, 0, STREAM>>>(
          xpH, wRouter.h, groups + p0, vp, ff("routing_bias"), ff("global_routing_bias"),
          sel, wsel, counts, nullptr, nullptr, np, C);
    } else {
      routeAndPrep80W6HalfK<32, false><<<blocks(np, 32), 128, 0, STREAM>>>(
          xpH, wRouter.h, groups + p0, vp, ff("routing_bias"), ff("global_routing_bias"),
          sel, wsel, counts, nullptr, nullptr, np, C);
    }
    scan80V2K<<<1, 256, 0, STREAM>>>(counts, offset, cursor, tileExpert, nTiles, slotPos, bmShiftOf(bm));
    assign80K<<<blocks(np * TOPK, 128), 128, 0, STREAM>>>(sel, offset, cursor, slotPos, (uint32_t)(np * TOPK));

#if LF_OFOLD_MOE90
    const int sbm = useMoe90 ? moe90::chooseSharedBM(np, C, Hd) : chooseSharedBM80(np, C, Hd);
#else
    const int sbm = chooseSharedBM80(np, C, Hd);
#endif
    const unsigned sTiles = (unsigned)((np + (size_t)sbm - 1u) / (size_t)sbm);
#if LF_OFOLD_MOE80_W6
#if LF_OFOLD_MOE90 && LF_OFOLD_MOE90_S16
    if (useW6S16) {
#else
    if (useS16) {
#endif
      if (sbm == 128) groupedUp80F16W6K<128, 64, 3, true><<<dim3((unsigned)((Hd + 63) / 64), sTiles), 256, 49152, STREAM>>>(xpH, nullptr, sw1.h, sw2.h, 0, Hd, C, nullptr, nullptr, np, Hb);
      else if (sbm == 64) groupedUp80F16W6K<64, 64, 3, true><<<dim3((unsigned)((Hd + 63) / 64), sTiles), 128, 0, STREAM>>>(xpH, nullptr, sw1.h, sw2.h, 0, Hd, C, nullptr, nullptr, np, Hb);
      else if (sbm == 32 && Hd % 64 == 0) groupedUp80F16W6K<32, 64, 3, true><<<dim3((unsigned)((Hd + 63) / 64), sTiles), 128, 0, STREAM>>>(xpH, nullptr, sw1.h, sw2.h, 0, Hd, C, nullptr, nullptr, np, Hb);
      else if (sbm == 32) groupedUp80F16W6K<32, 32, 3, true><<<dim3((unsigned)((Hd + 31) / 32), sTiles), 128, 0, STREAM>>>(xpH, nullptr, sw1.h, sw2.h, 0, Hd, C, nullptr, nullptr, np, Hb);
      else groupedUp80F16W6K<16, 32, 3, true><<<dim3((unsigned)((Hd + 31) / 32), sTiles), 64, 0, STREAM>>>(xpH, nullptr, sw1.h, sw2.h, 0, Hd, C, nullptr, nullptr, np, Hb);
      gemm(Hb, sw3, op, np, Hd, C);

      if (bm == 16) {
        groupedUp80F16W6K<16, 32, 3, false><<<dim3((unsigned)((Hd + 31) / 32), tiles), 64, 0, STREAM>>>(xpH, slotPos, w1.h, w2.h, (long long)Hd * C, Hd, C, tileExpert, nTiles, 0, Hb);
        groupedDown80F16S16W6K<16, 64, 3, true><<<dim3(tiles, (unsigned)((C + 63) / 64)), 128, 0, STREAM>>>(Hb, slotPos, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, YbS16, yWork);
      } else if (bm == 32) {
        if (Hd % 64 == 0) groupedUp80F16W6K<32, 64, 3, false><<<dim3((unsigned)((Hd + 63) / 64), tiles), 128, 0, STREAM>>>(xpH, slotPos, w1.h, w2.h, (long long)Hd * C, Hd, C, tileExpert, nTiles, 0, Hb);
        else groupedUp80F16W6K<32, 32, 3, false><<<dim3((unsigned)((Hd + 31) / 32), tiles), 128, 0, STREAM>>>(xpH, slotPos, w1.h, w2.h, (long long)Hd * C, Hd, C, tileExpert, nTiles, 0, Hb);
        if (C % 128 == 0) groupedDown80F16S16W6K<32, 128, 3, true><<<dim3(tiles, (unsigned)((C + 127) / 128)), 128, 0, STREAM>>>(Hb, slotPos, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, YbS16, yWork);
        else groupedDown80F16S16W6K<32, 64, 3, true><<<dim3(tiles, (unsigned)((C + 63) / 64)), 128, 0, STREAM>>>(Hb, slotPos, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, YbS16, yWork);
      } else if (bm == 128) {
        groupedUp80F16W6K<128, 64, 3, false><<<dim3((unsigned)((Hd + 63) / 64), tiles), 256, 49152, STREAM>>>(xpH, slotPos, w1.h, w2.h, (long long)Hd * C, Hd, C, tileExpert, nTiles, 0, Hb);
        const unsigned nDn = (unsigned)((C + 127) / 128);
        if (Hd >= 256) groupedDown80F16S16W6K<128, 128, 3, false><<<dim3(nDn, tiles), 256, 49152, STREAM>>>(Hb, slotPos, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, YbS16, yWork);
        else groupedDown80F16S16W6K<128, 128, 3, true><<<dim3(tiles, nDn), 256, 49152, STREAM>>>(Hb, slotPos, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, YbS16, yWork);
      } else {
        groupedUp80F16W6K<64, 64, 3, false><<<dim3((unsigned)((Hd + 63) / 64), tiles), 128, 0, STREAM>>>(xpH, slotPos, w1.h, w2.h, (long long)Hd * C, Hd, C, tileExpert, nTiles, 0, Hb);
        if (C % 128 == 0) groupedDown80F16S16W6K<64, 128, 3, true><<<dim3(tiles, (unsigned)((C + 127) / 128)), 128, 0, STREAM>>>(Hb, slotPos, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, YbS16, yWork);
        else groupedDown80F16S16W6K<64, 64, 3, true><<<dim3(tiles, (unsigned)((C + 63) / 64)), 128, 0, STREAM>>>(Hb, slotPos, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, YbS16, yWork);
      }
      launchCombine80S16W6(op, YbS16, yWork, sel, wsel, vp, np, C);
      continue;
    }
#endif
#if LF_OFOLD_MOE90
    if (!useMoe90 || !moe90::tryGroupedUp(sbm, true, xpH, nullptr, sw1.h, sw2.h, 0,
                                          Hd, C, nullptr, nullptr, np, sTiles, Hb, STREAM)) {
      if (sbm == 128) groupedUp80V3K<128, 64, 3, true><<<dim3((unsigned)((Hd + 63) / 64), sTiles), 256, 49152, STREAM>>>(xpH, nullptr, sw1.h, sw2.h, 0, Hd, C, nullptr, nullptr, np, Hb);
      else if (sbm == 64) groupedUp80V3K<64, 64, 3, true><<<dim3((unsigned)((Hd + 63) / 64), sTiles), 128, 0, STREAM>>>(xpH, nullptr, sw1.h, sw2.h, 0, Hd, C, nullptr, nullptr, np, Hb);
      else if (sbm == 32 && Hd % 64 == 0) groupedUp80V3K<32, 64, 3, true><<<dim3((unsigned)((Hd + 63) / 64), sTiles), 128, 0, STREAM>>>(xpH, nullptr, sw1.h, sw2.h, 0, Hd, C, nullptr, nullptr, np, Hb);
      else if (sbm == 32) groupedUp80V3K<32, 32, 3, true><<<dim3((unsigned)((Hd + 31) / 32), sTiles), 128, 0, STREAM>>>(xpH, nullptr, sw1.h, sw2.h, 0, Hd, C, nullptr, nullptr, np, Hb);
      else groupedUp80V3K<16, 32, 3, true><<<dim3((unsigned)((Hd + 31) / 32), sTiles), 64, 0, STREAM>>>(xpH, nullptr, sw1.h, sw2.h, 0, Hd, C, nullptr, nullptr, np, Hb);
    }
    gemm(Hb, sw3, op, np, Hd, C);

    if (!useMoe90 || !moe90::tryGroupedUp(bm, false, xpH, slotPos, w1.h, w2.h, (long long)Hd * C,
                                          Hd, C, tileExpert, nTiles, 0, tiles, Hb, STREAM)) {
      if (bm == 16) groupedUp80V3K<16, 32, 3, false><<<dim3((unsigned)((Hd + 31) / 32), tiles), 64, 0, STREAM>>>(xpH, slotPos, w1.h, w2.h, (long long)Hd * C, Hd, C, tileExpert, nTiles, 0, Hb);
      else if (bm == 32 && Hd % 64 == 0) groupedUp80V3K<32, 64, 3, false><<<dim3((unsigned)((Hd + 63) / 64), tiles), 128, 0, STREAM>>>(xpH, slotPos, w1.h, w2.h, (long long)Hd * C, Hd, C, tileExpert, nTiles, 0, Hb);
      else if (bm == 32) groupedUp80V3K<32, 32, 3, false><<<dim3((unsigned)((Hd + 31) / 32), tiles), 128, 0, STREAM>>>(xpH, slotPos, w1.h, w2.h, (long long)Hd * C, Hd, C, tileExpert, nTiles, 0, Hb);
      else if (bm == 128) groupedUp80V3K<128, 64, 3, false><<<dim3((unsigned)((Hd + 63) / 64), tiles), 256, 49152, STREAM>>>(xpH, slotPos, w1.h, w2.h, (long long)Hd * C, Hd, C, tileExpert, nTiles, 0, Hb);
      else groupedUp80V3K<64, 64, 3, false><<<dim3((unsigned)((Hd + 63) / 64), tiles), 128, 0, STREAM>>>(xpH, slotPos, w1.h, w2.h, (long long)Hd * C, Hd, C, tileExpert, nTiles, 0, Hb);
    }
    const bool dnTileXH = (bm != 128) || (Hd < 256);
#if LF_OFOLD_MOE90_S16 && LF_OFOLD_MOE80_W6
    if (useMoe90S16) {
      if (!moe90::tryGroupedDownS16(bm, dnTileXH, Hb, slotPos, w3.h, (long long)C * Hd,
                                    C, Hd, tileExpert, nTiles, tiles, YbS16, yWork, STREAM)) {
        lfFailJob("ofold: groupedDown90S16 declined unexpectedly");
      }
      launchCombine80S16W6(op, YbS16, yWork, sel, wsel, vp, np, C);
      continue;
    }
#endif
    if (!useMoe90 || !moe90::tryGroupedDown(bm, dnTileXH, Hb, slotPos, w3.h, (long long)C * Hd,
                                            C, Hd, tileExpert, nTiles, tiles, yWork, STREAM)) {
      if (bm == 16) groupedDown80V3K<16, 64, 3, true><<<dim3(tiles, (unsigned)((C + 63) / 64)), 128, 0, STREAM>>>(Hb, slotPos, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, yWork);
      else if (bm == 32 && C % 128 == 0) groupedDown80V3K<32, 128, 3, true><<<dim3(tiles, (unsigned)((C + 127) / 128)), 128, 0, STREAM>>>(Hb, slotPos, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, yWork);
      else if (bm == 32) groupedDown80V3K<32, 64, 3, true><<<dim3(tiles, (unsigned)((C + 63) / 64)), 128, 0, STREAM>>>(Hb, slotPos, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, yWork);
      else if (bm == 128) {
        const unsigned nDn = (unsigned)((C + 127) / 128);
        if (Hd >= 256) groupedDown80V3K<128, 128, 3, false><<<dim3(nDn, tiles), 256, 49152, STREAM>>>(Hb, slotPos, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, yWork);
        else groupedDown80V3K<128, 128, 3, true><<<dim3(tiles, nDn), 256, 49152, STREAM>>>(Hb, slotPos, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, yWork);
      } else if (C % 128 == 0) groupedDown80V3K<64, 128, 3, true><<<dim3(tiles, (unsigned)((C + 127) / 128)), 128, 0, STREAM>>>(Hb, slotPos, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, yWork);
      else groupedDown80V3K<64, 64, 3, true><<<dim3(tiles, (unsigned)((C + 63) / 64)), 128, 0, STREAM>>>(Hb, slotPos, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, yWork);
    }
#else
    if (sbm == 128) groupedUp80V3K<128, 64, 3, true><<<dim3((unsigned)((Hd + 63) / 64), sTiles), 256, 49152, STREAM>>>(xpH, nullptr, sw1.h, sw2.h, 0, Hd, C, nullptr, nullptr, np, Hb);
    else if (sbm == 64) groupedUp80V3K<64, 64, 3, true><<<dim3((unsigned)((Hd + 63) / 64), sTiles), 128, 0, STREAM>>>(xpH, nullptr, sw1.h, sw2.h, 0, Hd, C, nullptr, nullptr, np, Hb);
    else if (sbm == 32 && Hd % 64 == 0) groupedUp80V3K<32, 64, 3, true><<<dim3((unsigned)((Hd + 63) / 64), sTiles), 128, 0, STREAM>>>(xpH, nullptr, sw1.h, sw2.h, 0, Hd, C, nullptr, nullptr, np, Hb);
    else if (sbm == 32) groupedUp80V3K<32, 32, 3, true><<<dim3((unsigned)((Hd + 31) / 32), sTiles), 128, 0, STREAM>>>(xpH, nullptr, sw1.h, sw2.h, 0, Hd, C, nullptr, nullptr, np, Hb);
    else groupedUp80V3K<16, 32, 3, true><<<dim3((unsigned)((Hd + 31) / 32), sTiles), 64, 0, STREAM>>>(xpH, nullptr, sw1.h, sw2.h, 0, Hd, C, nullptr, nullptr, np, Hb);
    gemm(Hb, sw3, op, np, Hd, C);

    if (bm == 16) {
      groupedUp80V3K<16, 32, 3, false><<<dim3((unsigned)((Hd + 31) / 32), tiles), 64, 0, STREAM>>>(xpH, slotPos, w1.h, w2.h, (long long)Hd * C, Hd, C, tileExpert, nTiles, 0, Hb);
      groupedDown80V3K<16, 64, 3, true><<<dim3(tiles, (unsigned)((C + 63) / 64)), 128, 0, STREAM>>>(Hb, slotPos, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, yWork);
    } else if (bm == 32) {
      if (Hd % 64 == 0) groupedUp80V3K<32, 64, 3, false><<<dim3((unsigned)((Hd + 63) / 64), tiles), 128, 0, STREAM>>>(xpH, slotPos, w1.h, w2.h, (long long)Hd * C, Hd, C, tileExpert, nTiles, 0, Hb);
      else groupedUp80V3K<32, 32, 3, false><<<dim3((unsigned)((Hd + 31) / 32), tiles), 128, 0, STREAM>>>(xpH, slotPos, w1.h, w2.h, (long long)Hd * C, Hd, C, tileExpert, nTiles, 0, Hb);
      if (C % 128 == 0) groupedDown80V3K<32, 128, 3, true><<<dim3(tiles, (unsigned)((C + 127) / 128)), 128, 0, STREAM>>>(Hb, slotPos, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, yWork);
      else groupedDown80V3K<32, 64, 3, true><<<dim3(tiles, (unsigned)((C + 63) / 64)), 128, 0, STREAM>>>(Hb, slotPos, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, yWork);
    } else if (bm == 128) {
      groupedUp80V3K<128, 64, 3, false><<<dim3((unsigned)((Hd + 63) / 64), tiles), 256, 49152, STREAM>>>(xpH, slotPos, w1.h, w2.h, (long long)Hd * C, Hd, C, tileExpert, nTiles, 0, Hb);
      const unsigned nDn = (unsigned)((C + 127) / 128);
      if (Hd >= 256) groupedDown80V3K<128, 128, 3, false><<<dim3(nDn, tiles), 256, 49152, STREAM>>>(Hb, slotPos, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, yWork);
      else groupedDown80V3K<128, 128, 3, true><<<dim3(tiles, nDn), 256, 49152, STREAM>>>(Hb, slotPos, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, yWork);
    } else {
      groupedUp80V3K<64, 64, 3, false><<<dim3((unsigned)((Hd + 63) / 64), tiles), 128, 0, STREAM>>>(xpH, slotPos, w1.h, w2.h, (long long)Hd * C, Hd, C, tileExpert, nTiles, 0, Hb);
      if (C % 128 == 0) groupedDown80V3K<64, 128, 3, true><<<dim3(tiles, (unsigned)((C + 127) / 128)), 128, 0, STREAM>>>(Hb, slotPos, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, yWork);
      else groupedDown80V3K<64, 64, 3, true><<<dim3(tiles, (unsigned)((C + 63) / 64)), 128, 0, STREAM>>>(Hb, slotPos, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, yWork);
    }
#endif
    launchCombine80(op, yWork, sel, wsel, vp, np, C);
  }
  fr(iBuf); fr(fBuf); if (YbS16) fr(YbS16); fr(Hb);
  return true;
}

inline bool moeSwiglu80Half(const L& ff, const half* xH, float* out, size_t P, int C, int Hd,
                            const Wp& w1, const Wp& w2, const Wp& w3, const int* groups, const float* valid) {
#if LF_OFOLD_MOE_LP && LF_OFOLD_MOE80_W6
  if (!EXACT && OFOLD_LP_MODE == 1 && currentDeviceCc() >= 80) {
    const bool fusedSmallLP = (C == 64 && (Hd == 16 || Hd == 32));
    if (!fusedSmallLP) {
      if (moeSwiglu80I8W6PackedImpl<true>(ff, nullptr, xH, out, P, C, Hd, groups, valid)) return true;
      if (w1.h && w2.h && w3.h) return moeSwiglu80I8W6Impl<true>(ff, nullptr, xH, out, P, C, Hd, w1, w2, w3, groups, valid);
      return false;
    }
  }
#endif
#if LF_OFOLD_MOE80_I8 || LF_OFOLD_MOE80_I8_V2 || LF_OFOLD_RUNTIME_FP8
#if LF_OFOLD_MOE80_W6
  if (ofoldUseMoeI8W6()) {
    const bool fusedSmallW6 = (C == 64 && (Hd == 16 || Hd == 32));
    if (!EXACT && !fusedSmallW6 && useW6OnDevice(LF_OFOLD_MOE80_W6)) {
      return moeSwiglu80I8W6Impl<true>(ff, nullptr, xH, out, P, C, Hd, w1, w2, w3, groups, valid);
    }
    return false;
  }
#endif
#endif
#if (LF_OFOLD_MOE80_I8 || LF_OFOLD_MOE80_I8_V2) && !LF_OFOLD_RUNTIME_FP8
  (void)ff; (void)xH; (void)out; (void)P; (void)C; (void)Hd;
  (void)w1; (void)w2; (void)w3; (void)groups; (void)valid;
  return false;
#else
  return moeSwiglu80F16Half(ff, xH, out, P, C, Hd, w1, w2, w3, groups, valid);
#endif
}
#endif  // LF_OFOLD_MOE80_V3_ANY && (LF_OFOLD_HALF_MOE_BRIDGE || LF_OFOLD_RUNTIME_FP8)

inline bool moeSwiglu80(const L& ff, const float* x, float* out, size_t P, int C, int Hd,
                        const Wp& w1, const Wp& w2, const Wp& w3, const int* groups, const float* valid) {
#if LF_OFOLD_MOE_LP && LF_OFOLD_MOE80_W6
  if (!EXACT && OFOLD_LP_MODE != 0 && currentDeviceCc() >= 80) {
    const bool fusedSmallLP = (C == 64 && (Hd == 16 || Hd == 32));
    if (OFOLD_LP_MODE == 1 && !fusedSmallLP) {
      if (moeSwiglu80I8W6Packed(ff, x, out, P, C, Hd, groups, valid)) return true;
      static bool warned = false;
      if (!warned) { warned = true; fprintf(stderr, "ofold-lp: WARNING moeSwiglu80I8W6 returned false (C=%d, Hd=%d)\n", C, Hd); }
    } else if (OFOLD_LP_MODE == 2 && !fusedSmallLP && w1.h && w2.h && w3.h) {
      if (moeSwiglu80F16W6(ff, x, out, P, C, Hd, w1, w2, w3, groups, valid)) return true;
    }
  }
#endif
#if LF_OFOLD_MOE80_W6
  if (useW6OnDevice(LF_OFOLD_MOE80_W6)) {
#if LF_OFOLD_MOE80_I8 || LF_OFOLD_MOE80_I8_V2 || LF_OFOLD_RUNTIME_FP8
    const bool fusedSmallW6 = (C == 64 && (Hd == 16 || Hd == 32));
    if (!EXACT && !fusedSmallW6 && ofoldUseMoeI8W6() && moeSwiglu80I8W6(ff, x, out, P, C, Hd, w1, w2, w3, groups, valid)) return true;
#endif
    return moeSwiglu80F16W6(ff, x, out, P, C, Hd, w1, w2, w3, groups, valid);
  }
#endif
#if LF_OFOLD_MOE80_I8_V2
  const bool fusedSmallI8V2 = (C == 64 && (Hd == 16 || Hd == 32));
  if (!EXACT && !fusedSmallI8V2 && ofoldUseMoeI8W6() && moeSwiglu80I8V2(ff, x, out, P, C, Hd, w1, w2, w3, groups, valid)) return true;
#elif LF_OFOLD_MOE80_I8
  const bool fusedSmallI8 = (C == 64 && (Hd == 16 || Hd == 32));
  if (!EXACT && !fusedSmallI8 && ofoldUseMoeI8W6() && moeSwiglu80I8(ff, x, out, P, C, Hd, w1, w2, w3, groups, valid)) return true;
#endif
#if LF_OFOLD_MOE80_V3 || LF_OFOLD_MOE80_I8_V2
  return moeSwiglu80V3(ff, x, out, P, C, Hd, w1, w2, w3, groups, valid);
#elif LF_OFOLD_MOE80_V2 || LF_OFOLD_MOE80_I8
  return moeSwiglu80V2(ff, x, out, P, C, Hd, w1, w2, w3, groups, valid);
#else
  const bool fusedSmall = (C == 64 && (Hd == 16 || Hd == 32));
  // Bound all three requests together. Reserve 128 rows per expert for tile padding
  // and 8 KiB for scan metadata and 64-element alignment. No 4096-row floor on short calls.
  const size_t cap = (size_t)192 << 20;
  const size_t fixed = 8192 + (size_t)NE * 128 * (4 + 4 * (size_t)C + 2 * (size_t)Hd);
  const size_t work = std::max<size_t>(NE, std::max<size_t>(2 * (size_t)Hd, TOPK * (size_t)C));
  const size_t perRow = 4 * (2 * TOPK + 1) + 4 * (TOPK + work) + 2 * ((size_t)C + TOPK * (size_t)Hd);
  if (fixed >= cap || perRow > cap - fixed) return false;
  const size_t maxByL2 = fusedSmall ? (size_t)65536 : (size_t)49152;
  const size_t page = std::min(P, std::min(maxByL2, (cap - fixed) / perRow));
  const int maxBm = chooseBM80(page, C, Hd);
  const int minBm = 16;
  const size_t maxSlots = ((page * TOPK + (size_t)NE * maxBm) / maxBm) * maxBm;
  const size_t maxTileCap = (page * TOPK + (size_t)NE * minBm) / minBm;

  // Pack scratch into 3 stream-ordered allocations (replaces 13 per-call allocs in stock moeSwiglu);
  // align every sub-slice to 64 elements (128-256 B) so float4/uint4 loads stay 16 B aligned even for odd P.
  auto align64 = [](size_t n) -> size_t { return (n + 63u) & ~size_t(63u); };
  const size_t nMeta = align64((size_t)(3 * NE + 1) + maxTileCap);
  const size_t nSel = align64(page * TOPK);
  const size_t nSlots = align64(maxSlots);
  const size_t nInt = nMeta + nSel + nSlots;
  int* iBuf = tmp<int>(nInt);
  int* meta = iBuf;
  int* sel = meta + nMeta;
  int* slotPos = sel + nSel;
  int *counts = meta, *offset = meta + NE, *cursor = meta + 2 * NE, *nTiles = meta + 3 * NE, *tileExpert = meta + 3 * NE + 1;

  const size_t nLog = align64(page * NE);
  const size_t nSgv = align64(page * Hd);
  // The router, shared expert and routed outputs are disjoint in time on STREAM.
  // Only wsel has to survive until the combine.
  const size_t nFlt = nSel + std::max(nLog, std::max(2 * nSgv, maxSlots * (size_t)C));
  float* fBuf = tmpf(nFlt);
  float* wsel = fBuf;
  float* logits = fBuf + nSel;
  float* sg = logits;
  float* sv = sg + nSgv;
  float* Yb = logits;

  // Hb (half) also serves as sgh (shared_expert SwiGLU half input) before groupedUp80K starts.
  const size_t nXph = align64(page * C);
  const size_t hbElems = align64(fusedSmall ? (page * Hd) : std::max(page * Hd, maxSlots * Hd));
  half* hBuf = tmp<half>(nXph + hbElems);
  half* xph = hBuf;
  half* Hb = xph + nXph;

  const L se = ff.sub("shared_expert");
  zero(counts, NE * 4);
  for (size_t p0 = 0; p0 < P; p0 += page) {
    const size_t np = std::min(page, P - p0);
    const float* xp = x + p0 * C;
    float* op = out + p0 * C;
    const float* vp = valid ? valid + p0 : nullptr;
    const int bm = chooseBM80(np, C, Hd);
    const unsigned tiles = (unsigned)((np * TOPK + (size_t)NE * bm) / bm);

    // 1. Pedantic FP32 router logits + sub-warp coalesced top-7 routing + scan + block-aggregated assign.
    gemmF32(xp, ff("router/weight"), logits, np, C, NE);
    route80K<<<blocks(np, 16), 128, 0, STREAM>>>(logits, groups + p0, vp, ff("routing_bias"),
                                                 ff("global_routing_bias"), sel, wsel, counts, np);
    scan80K<<<1, NE, 0, STREAM>>>(counts, offset, cursor, tileExpert, nTiles, slotPos, bm);
    assign80K<<<blocks(np * TOPK, 128), 128, 0, STREAM>>>(sel, offset, cursor, slotPos, (uint32_t)(np * TOPK));

    // 2. Single FP32->FP16 activation conversion (masked on invalid rows) + shared expert directly into op.
    toHalfMaskK<<<blocks(np * (size_t)(C >> 2), 256), 256, 0, STREAM>>>(xp, xph, vp, np, C);
    gemm(xph, se("gate_projection/weight"), sg, np, C, Hd);
    gemm(xph, se("value_projection/weight"), sv, np, C, Hd);
    swigluToHalfK<<<blocks((np * (size_t)Hd) >> 2, 256), 256, 0, STREAM>>>(sg, sv, Hb, (np * (size_t)Hd) >> 2);
    gemm(Hb, se("output_projection/weight"), op, np, Hd, C);

    // 3. The routed experts write their unweighted FP32 results to Yb.
    if (fusedSmall) {
      if (Hd == 16) {
        if (bm == 16)
          groupedFusedSmall80K<16, 16><<<tiles, 32, 0, STREAM>>>(xph, slotPos, w1.h, w2.h, w3.h, tileExpert, nTiles, Yb);
        else
          groupedFusedSmall80K<64, 16><<<tiles, 128, 0, STREAM>>>(xph, slotPos, w1.h, w2.h, w3.h, tileExpert, nTiles, Yb);
      } else {
        if (bm == 16)
          groupedFusedSmall80K<16, 32><<<tiles, 32, 0, STREAM>>>(xph, slotPos, w1.h, w2.h, w3.h, tileExpert, nTiles, Yb);
        else
          groupedFusedSmall80K<64, 32><<<tiles, 128, 0, STREAM>>>(xph, slotPos, w1.h, w2.h, w3.h, tileExpert, nTiles, Yb);
      }
    } else {
      if (bm == 16) {
        groupedUp80K<16, 32, 3><<<dim3(tiles, (Hd + 31) / 32), 64, 0, STREAM>>>(
            xph, slotPos, w1.h, w2.h, (long long)Hd * C, Hd, C, tileExpert, nTiles, Hb);
        groupedDown80K<16, 64, 3><<<dim3(tiles, (C + 63) / 64), 128, 0, STREAM>>>(
            Hb, slotPos, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, Yb);
      } else if (bm == 32) {
        if (Hd % 64 == 0) {
          groupedUp80K<32, 64, 3><<<dim3(tiles, (Hd + 63) / 64), 128, 0, STREAM>>>(
              xph, slotPos, w1.h, w2.h, (long long)Hd * C, Hd, C, tileExpert, nTiles, Hb);
        } else {
          groupedUp80K<32, 32, 3><<<dim3(tiles, (Hd + 31) / 32), 128, 0, STREAM>>>(
              xph, slotPos, w1.h, w2.h, (long long)Hd * C, Hd, C, tileExpert, nTiles, Hb);
        }
        if (C % 128 == 0) {
          groupedDown80K<32, 128, 3><<<dim3(tiles, (C + 127) / 128), 128, 0, STREAM>>>(
              Hb, slotPos, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, Yb);
        } else {
          groupedDown80K<32, 64, 3><<<dim3(tiles, (C + 63) / 64), 128, 0, STREAM>>>(
              Hb, slotPos, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, Yb);
        }
      } else if (bm == 128) {
        groupedUp80K<128, 64, 3><<<dim3(tiles, (Hd + 63) / 64), 256, 49152, STREAM>>>(
            xph, slotPos, w1.h, w2.h, (long long)Hd * C, Hd, C, tileExpert, nTiles, Hb);
        groupedDown80K<128, 128, 3><<<dim3(tiles, (C + 127) / 128), 256, 49152, STREAM>>>(
            Hb, slotPos, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, Yb);
      } else {
        groupedUp80K<64, 64, 3><<<dim3(tiles, (Hd + 63) / 64), 128, 0, STREAM>>>(
            xph, slotPos, w1.h, w2.h, (long long)Hd * C, Hd, C, tileExpert, nTiles, Hb);
        if (C % 128 == 0) {
          groupedDown80K<64, 128, 3><<<dim3(tiles, (C + 127) / 128), 128, 0, STREAM>>>(
              Hb, slotPos, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, Yb);
        } else {
          groupedDown80K<64, 64, 3><<<dim3(tiles, (C + 63) / 64), 128, 0, STREAM>>>(
              Hb, slotPos, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, Yb);
        }
      }
    }
    combineK<<<blocks(np * C), 256, 0, STREAM>>>(op, Yb, sel, wsel, vp, np, C);
  }
  fr(iBuf); fr(fBuf); fr(hBuf);
  return true;
#endif
}

}  // namespace moe80
#endif

#include "ofold_moe120_mx8.cuh"

// a SwiGLU MoE (MoEExperts, act swiglu) on P positions of width C: out[P, C] = MoE(x); `ff` is the feed_forward
// layer (router/weight, routing_bias, global_routing_bias, gate_weight, value_weight, output_weight, shared_expert/*);
// groups[P] the routing group, valid[P] (nullable: all) the mask. x must be zero where invalid (the caller masks).
inline void moeSwiglu(const L& ff, const float* x, float* out, size_t P, int C, const int* groups, const float* valid) {
  if (!P) return;
  const int Hd = ff.dim("gate_weight", 1);
#if LF_OFOLD_MOE_LP && LF_OFOLD_MOE80_W6
  if (!EXACT && OFOLD_LP_MODE == 1 && currentDeviceCc() >= 80 &&
      !(C == 64 && (Hd == 16 || Hd == 32)) && moe80::canDispatch80(C, Hd)) {
    if (moe80::moeSwiglu80I8W6Packed(ff, x, out, P, C, Hd, groups, valid)) return;
    if (OFOLD_COMPACT) lfFailJob("ofold-lp: moeSwiglu80I8W6Packed failed in compact mode");
  }
#endif
  const Wp w1 = ff("gate_weight"), w2 = ff("value_weight"), w3 = ff("output_weight");
  const bool half16 = !EXACT && w1.h;         // the default path: the experts' f16 weights
#if LF_OFOLD_MOE120_MX8 && defined(CUDART_VERSION) && CUDART_VERSION >= 12080
  if (half16 && w2.h && w3.h && moe120::moeSwiglu120(ff, x, out, P, C, Hd, w1, w2, w3, groups, valid)) return;
#endif
#if LF_OFOLD_MOE80_ANY
  if (half16 && w2.h && w3.h && moe80::canDispatch80(C, Hd)) {
    const L se = ff.sub("shared_expert");
    if (se("gate_projection/weight").h && se("value_projection/weight").h && se("output_projection/weight").h) {
      if (moe80::moeSwiglu80(ff, x, out, P, C, Hd, w1, w2, w3, groups, valid)) return;
    }
  }
#endif
  const bool tc = half16 && moeTensorCores(C, Hd);
  const int tm = tc ? TC_M : TM;
  // pages: the routed slots' hidden and output rows bounded to ~0.75 GB
  const size_t perPos = (size_t)TOPK * (Hd + C) + NE + 4 * TOPK;
  const size_t page = std::max<size_t>(4096, std::min<size_t>(P, ((size_t)192 << 20) / perPos));
  const size_t maxSlots = page * TOPK + (size_t)NE * TC_M;
  float* logits = tmpf(page * NE);
  int* sel = tmp<int>(page * TOPK); float* wsel = tmpf(page * TOPK);
  int* posSlot = tmp<int>(page * TOPK); int* slotPos = tmp<int>(maxSlots);
  int* meta = tmp<int>(3 * NE + 1 + maxSlots / TM);   // (TM: the smaller tile, the more tiles)
  int *counts = meta, *offset = meta + NE, *cursor = meta + 2 * NE, *nTiles = meta + 3 * NE, *tileExpert = meta + 3 * NE + 1;
  float* Hb = tmpf(maxSlots * Hd); float* Yb = tmpf(maxSlots * C);
  float* sg = tmpf(page * Hd); float* sv = tmpf(page * Hd);
  const L se = ff.sub("shared_expert");
  for (size_t p0 = 0; p0 < P; p0 += page) {
    const size_t np = std::min(page, P - p0);
    const float* xp = x + p0 * C; float* op = out + p0 * C;
    gemmF32(xp, ff("router/weight"), logits, np, C, NE);
    zero(counts, NE * 4);
    routeK<<<blocks(np, 128), 128, 0, STREAM>>>(logits, groups + p0, valid ? valid + p0 : nullptr, ff("routing_bias"),
                                           ff("global_routing_bias"), sel, wsel, counts, np);
    scanK<<<1, NE, 0, STREAM>>>(counts, offset, cursor, tileExpert, nTiles, tm);
    CK(cudaMemsetAsync(slotPos, 0xff, maxSlots * 4, STREAM));
    assignK<<<blocks(np * TOPK), 256, 0, STREAM>>>(sel, offset, cursor, slotPos, posSlot, np);
    const unsigned tiles = (unsigned)((np * TOPK + (size_t)NE * tm) / tm);
    if (tc) {
      groupedHK<true><<<dim3(tiles, (Hd + 63) / 64), 256, 0, STREAM>>>(xp, C, slotPos, w1.h, w2.h, (long long)Hd * C, Hd, C,
                                                                       tileExpert, nTiles, Hb);
      groupedHK<false><<<dim3(tiles, (C + 63) / 64), 256, 0, STREAM>>>(Hb, Hd, nullptr, w3.h, nullptr, (long long)C * Hd, C, Hd,
                                                                       tileExpert, nTiles, Yb);
    } else if (half16) {
      groupedK<true, half><<<dim3(tiles, (Hd + 63) / 64), 256, 0, STREAM>>>(xp, C, slotPos, w1.h, w2.h, (long long)Hd * C, Hd,
                                                                            C, tileExpert, nTiles, Hb);
      groupedK<false, half><<<dim3(tiles, (C + 63) / 64), 256, 0, STREAM>>>(Hb, Hd, nullptr, w3.h, nullptr, (long long)C * Hd,
                                                                            C, Hd, tileExpert, nTiles, Yb);
    } else {
      groupedK<true, float><<<dim3(tiles, (Hd + 63) / 64), 256, 0, STREAM>>>(xp, C, slotPos, w1, w2, (long long)Hd * C, Hd, C,
                                                                             tileExpert, nTiles, Hb);
      groupedK<false, float><<<dim3(tiles, (C + 63) / 64), 256, 0, STREAM>>>(Hb, Hd, nullptr, w3, nullptr, (long long)C * Hd, C,
                                                                             Hd, tileExpert, nTiles, Yb);
    }
    // the shared expert into out
    gemm(xp, se("gate_projection/weight"), sg, np, C, Hd);
    gemm(xp, se("value_projection/weight"), sv, np, C, Hd);
    gate(sg, sg, sv, np * Hd, 1);
    gemm(sg, se("output_projection/weight"), op, np, Hd, C);
    combineK<<<blocks(np * C), 256, 0, STREAM>>>(op, Yb, posSlot, wsel, valid ? valid + p0 : nullptr, np, C);
  }
  fr(logits); fr(sel); fr(wsel); fr(posSlot); fr(slotPos); fr(meta); fr(Hb); fr(Yb); fr(sg); fr(sv);
}

// Explicit self-contained half -> float helper (avoids dependency on ofold_net.cuh::cvt defined later).
__global__ void moeHalfToFloatK(float* __restrict__ d, const half* __restrict__ s, size_t n) 
#if LF_OFOLD_OWN(9)
{
  const size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
  if (i < n) d[i] = __half2float(s[i]);
}
#else
;
#endif
inline void moeHalfToFloat(float* d, const half* s, size_t n) {
  if (n) moeHalfToFloatK<<<blocks(n), 256, 0, STREAM>>>(d, s, n);
}

// Preflight predicate: returns true iff moeSwigluHalf will execute a native half* sm_80+ kernel
// without falling back to moeHalfToFloat + moeSwiglu (which would add FP16 rounding + peak scratch).
// Outside capture this also primes any packed I8 MoE weights; inside capture it probes without allocating.
inline bool canMoeSwigluHalfNative(const L& ff, int C) {
#if LF_OFOLD_MOE80_V3_ANY && (LF_OFOLD_HALF_MOE_BRIDGE || LF_OFOLD_RUNTIME_FP8)
  if (EXACT || C <= 0 || (C % 32 != 0) || !ofoldUseHalfMoeBridge()) return false;
  const Wp wRouter = ff("router/weight");
  if (!wRouter.h || ((((uintptr_t)wRouter.h) & 15u) != 0)) return false;
  const int Hd = ff.dim("gate_weight", 1);
  if (C == 64 && (Hd == 16 || Hd == 32)) return false;
#if LF_OFOLD_MOE_LP && LF_OFOLD_MOE80_W6
  if (OFOLD_LP_MODE == 1 && currentDeviceCc() >= 80 && moe80::canDispatch80(C, Hd)) {
    const auto& reg = moe80::packedMoeRegistry();
    const int l = (ff.l < 0) ? 0 : ff.l;
    const std::string pfx = SCOPE + ff.p;
    return reg.find(pfx + "gate_weight", l) && reg.find(pfx + "value_weight", l) &&
           reg.find(pfx + "output_weight", l) &&
           reg.find(pfx + "shared_expert/gate_projection/weight", l) &&
           reg.find(pfx + "shared_expert/value_projection/weight", l) &&
           reg.find(pfx + "shared_expert/output_projection/weight", l);
  }
#endif
  const Wp w1 = ff("gate_weight"), w2 = ff("value_weight"), w3 = ff("output_weight");
  if (!w1.h || !w2.h || !w3.h) return false;
  const L se = ff.sub("shared_expert");
  const Wp sw1 = se("gate_projection/weight"), sw2 = se("value_projection/weight"), sw3 = se("output_projection/weight");
  if (!sw1.h || !sw2.h || !sw3.h) return false;
  if (!moe80::canDispatch80(C, Hd)) return false;
#if LF_OFOLD_MOE80_I8 || LF_OFOLD_MOE80_I8_V2 || LF_OFOLD_RUNTIME_FP8
  if (ofoldUseMoeI8W6()) {
#if LF_OFOLD_MOE80_W6
    if (!useW6OnDevice(LF_OFOLD_MOE80_W6)) return false;
    const int grp = (Hd % 64 == 0) ? 64 : 32;
    const int numGroups = (Hd + grp - 1) / grp;
    const size_t cap = (size_t)192 << 20;
    const size_t fixed = 8192 + (size_t)(NE + 1) * 128 * (4 + 2 * (size_t)C + 4 * (size_t)numGroups + (size_t)Hd);
    const size_t perRow = 4 * (2 * (size_t)TOPK + 1)
                        + 4 * ((size_t)TOPK + 1 + (size_t)TOPK * (size_t)numGroups)
                        + 2 * (size_t)TOPK * (size_t)C
                        + ((size_t)C + (size_t)TOPK * (size_t)Hd);
    if (fixed >= cap || perRow > cap - fixed) return false;
    if (!moe80::getPackedWeightI8(w1.h, (size_t)NE * (size_t)Hd, C) ||
        !moe80::getPackedWeightI8(w2.h, (size_t)NE * (size_t)Hd, C) ||
        !moe80::getPackedWeightI8(w3.h, (size_t)NE * (size_t)C, Hd) ||
        !moe80::getPackedWeightI8(sw1.h, (size_t)Hd, C) ||
        !moe80::getPackedWeightI8(sw2.h, (size_t)Hd, C) ||
        !moe80::getPackedWeightI8(sw3.h, (size_t)C, Hd)) {
      return false;
    }
    return true;
#else
    return false;
#endif
  }
#endif
#if (LF_OFOLD_MOE80_I8 || LF_OFOLD_MOE80_I8_V2) && !LF_OFOLD_RUNTIME_FP8
  return false;
#else
#if LF_OFOLD_MOE80_W6
  const bool useS16 = useW6OnDevice(LF_OFOLD_MOE80_W6);
#else
  constexpr bool useS16 = false;
#endif
  const int maxNumN = (C + 63) / 64;
  const size_t cap = (size_t)192 << 20;
  const size_t fixed = useS16
      ? (8192 + (size_t)(NE + 1) * 128 * (4 + 2 * (size_t)C + 4 * (size_t)maxNumN + 2 * (size_t)Hd))
      : (8192 + (size_t)(NE + 1) * 128 * (4 + 4 * (size_t)C + 2 * (size_t)Hd));
  const size_t perRow = useS16
      ? (4 * (2 * (size_t)TOPK + 1) + 4 * ((size_t)TOPK + (size_t)TOPK * (size_t)maxNumN)
         + 2 * ((size_t)TOPK * ((size_t)Hd + (size_t)C)))
      : (4 * (2 * (size_t)TOPK + 1) + 4 * ((size_t)TOPK + (size_t)TOPK * (size_t)C)
         + 2 * ((size_t)TOPK * (size_t)Hd));
  return fixed < cap && perRow <= cap - fixed;
#endif
#else
  (void)ff; (void)C;
  return false;
#endif
}

// Direct half* MoE entrypoint (zero float* intermediate when LF_OFOLD_HALF_MOE_BRIDGE=1; clean float fallback otherwise).
inline void moeSwigluHalf(const L& ff, const half* xH, float* out, size_t P, int C, const int* groups, const float* valid) {
  if (!P) return;
#if LF_OFOLD_MOE80_V3_ANY && (LF_OFOLD_HALF_MOE_BRIDGE || LF_OFOLD_RUNTIME_FP8)
  if ((((uintptr_t)xH) & 15u) == 0 && canMoeSwigluHalfNative(ff, C)) {
    const int Hd = ff.dim("gate_weight", 1);
    const Wp w1 = ff("gate_weight"), w2 = ff("value_weight"), w3 = ff("output_weight");
    if (moe80::moeSwiglu80Half(ff, xH, out, P, C, Hd, w1, w2, w3, groups, valid)) return;
  }
#endif
  float* xF = tmpf(P * (size_t)C);
  moeHalfToFloat(xF, xH, P * (size_t)C);
  moeSwiglu(ff, xF, out, P, C, groups, valid);
  fr(xF);
}

// the atom-pair encoder's ReLU MoE (16->2->2->16 at the input embedding, 64->8->8->64 in the denoiser), one position a
// thread: out[p] = (shared(x) + sum w_k expert_k(x)) * valid; expert(x) = W3 relu(W2 relu(W1 x))
template <int C, int HD>
__global__ void moeReluK(const float* __restrict__ x, float* __restrict__ out, const int* __restrict__ groups,
                         const float* __restrict__ valid, size_t P, const float* __restrict__ Wr,
                         const float* __restrict__ rb, const float* __restrict__ gb, const float* __restrict__ W1,
                         const float* __restrict__ W2, const float* __restrict__ W3, const float* __restrict__ S1,
                         const float* __restrict__ S2, const float* __restrict__ S3) 
#if LF_OFOLD_OWN(9)
{
  size_t p = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= P) return;
  float* o = out + p * C;
  if (valid[p] == 0.f) { for (int c = 0; c < C; ++c) o[c] = 0.f; return; }
  float xv[C];
  for (int c = 0; c < C; ++c) xv[c] = x[p * C + c];
  float sc[NE], key[NE];
  const float* rbg = rb + (size_t)groups[p] * NE;
  for (int e = 0; e < NE; ++e) {
    float a = 0.f;
    for (int c = 0; c < C; ++c) a += Wr[e * C + c] * xv[c];
    sc[e] = 1.f / (1.f + expf(-a));
    key[e] = (sc[e] + rbg[e]) + gb[e];
  }
  int chosen[TOPK]; unsigned long long taken = 0;
  for (int k = 0; k < TOPK; ++k) {
    int best = -1; float bv = 0.f;
    for (int e = 0; e < NE; ++e) if (!((taken >> e) & 1ull) && (best < 0 || key[e] > bv)) { best = e; bv = key[e]; }
    taken |= 1ull << best; chosen[k] = best;
  }
  // Precompute normalized chosen-expert weights so sc[NE] dies before expert().
  // Works around CUDA 13.0.48 cicc compute_100/120 stack-slot overlap (h1[8] aliasing sc[0..7]).
  float wc[TOPK], s = 0.f;
  for (int k = 0; k < TOPK; ++k) { wc[k] = sc[chosen[k]]; s += wc[k]; }
  s = fmaxf(s, 1.17549435e-38f);
  for (int k = 0; k < TOPK; ++k) wc[k] /= s;
  auto expert = [&](const float* w1, const float* w2, const float* w3, float* y) {
    float h1[HD], h2[HD];
    for (int i = 0; i < HD; ++i) { float a = 0.f; for (int c = 0; c < C; ++c) a += w1[i * C + c] * xv[c]; h1[i] = fmaxf(a, 0.f); }
    for (int i = 0; i < HD; ++i) { float a = 0.f; for (int j = 0; j < HD; ++j) a += w2[i * HD + j] * h1[j]; h2[i] = fmaxf(a, 0.f); }
    for (int c = 0; c < C; ++c) { float a = 0.f; for (int j = 0; j < HD; ++j) a += w3[c * HD + j] * h2[j]; y[c] = a; }
  };
  float acc[C], y[C];
  for (int c = 0; c < C; ++c) acc[c] = 0.f;
  for (int e = 0; e < NE; ++e) {          // (in expert order: the einsum's)
    if (!((taken >> e) & 1ull)) continue;
    float w = 0.f;
    for (int k = 0; k < TOPK; ++k) if (chosen[k] == e) w = wc[k];
    expert(W1 + (size_t)e * HD * C, W2 + (size_t)e * HD * HD, W3 + (size_t)e * C * HD, y);
    for (int c = 0; c < C; ++c) acc[c] += w * y[c];
  }
  expert(S1, S2, S3, y);
  for (int c = 0; c < C; ++c) o[c] = y[c] + acc[c];
}
#else
;
#endif
inline void moeRelu(const L& ff, const float* x, float* out, size_t P, int C, const int* groups, const float* valid) {
  if (!P) return;
  const L se = ff.sub("shared_expert");
  auto run = [&](auto k) {
    k<<<blocks(P, 128), 128, 0, STREAM>>>(x, out, groups, valid, P, ff("router/weight"), ff("routing_bias"),
                                         ff("global_routing_bias"), ff("input_weight"), ff("intermediate_weight"),
                                         ff("output_weight"), se("input_projection/weight"),
                                         se("intermediate_projection/weight"), se("output_projection/weight"));
  };
  const int hd = ff.dim("input_weight", 1);
  if (C == 16 && hd == 2) run(moeReluK<16, 2>);
  else if (C == 64 && hd == 8) run(moeReluK<64, 8>);
  else { fprintf(stderr, "ofold: no atom-pair MoE kernel for %d -> %d\n", C, hd); lfExit(1); }
}

}  // namespace ofo
