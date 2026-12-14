// triattn128_bf16.cuh - fused 2-pass C=128 (H=4, D=32) triangle attention for sm_80+ (non-Hopper):
//   Pass 1 (kvBias128K):      LN(pair) -> K [n, 4, n_pad, 32], V [n, 4, n_pad, 32], bias [4, n, stride] (FP16)
//   Pass 2 (fusedTriAttn128K): 32 KB SMEM (3 CTAs/SM = 12 warps/SM on sm_120, 4-5 CTAs/SM on sm_80), BQ=64, BK=64:
//                              LN -> Q -> FlashAttn(mma.f16 + ex2.f16x2 + SPEC + mma_lsum) -> LN -> G -> OutProj -> pair += out
// Active for n <= 1024 (where eliminating Q/G/gathered HBM roundtrips and gridOutK beats split gridInK+flashGrid2R+gridOutK);
// opt-out via AF3_TRIATTN128_BF16=0.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>
#include <map>

namespace triattn128bf16 {

using bf16 = __nv_bfloat16;

#define TA128_DEVI __device__ __forceinline__

TA128_DEVI float sigm_fast(float x) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.0f + __expf(-x)));
  return r;
}

TA128_DEVI uint32_t ex2_h2(uint32_t x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint32_t y;
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(y) : "r"(x));
  return y;
#else
  return x;
#endif
}

TA128_DEVI __half2 u2h2(uint32_t x) { return *reinterpret_cast<__half2*>(&x); }
TA128_DEVI uint32_t h2u(__half2 x)  { return *reinterpret_cast<uint32_t*>(&x); }

TA128_DEVI int swz128(int row, int col8) { return row * 128 + ((col8 ^ (row & 7)) * 8); }
TA128_DEVI int swz64(int row, int col8)  { return row * 64  + ((col8 ^ (row & 7)) * 8); }
TA128_DEVI int swz32(int row, int col8)  { return row * 32  + ((col8 ^ (row & 3)) * 8); }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
TA128_DEVI void cp_async_ca_16(void* smem_ptr, const void* gmem_ptr) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(smem_ptr);
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(a), "l"(gmem_ptr) : "memory");
}
TA128_DEVI void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(smem_ptr);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(a), "l"(gmem_ptr) : "memory");
}
TA128_DEVI void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
TA128_DEVI void ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
               : "=r"(r0), "=r"(r1) : "r"(a));
}
TA128_DEVI void ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
TA128_DEVI void mma_f16_k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
TA128_DEVI void mma_f16h_k16(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
      "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};"
      : "+r"(d0), "+r"(d1)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
TA128_DEVI void mma_lsum_k16(float& l0, float& l2, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) {
  constexpr uint32_t ONES_H2 = 0x3c003c00u;
  float d1, d3;
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, 0f00000000, %2, 0f00000000};"
      : "+f"(l0), "=f"(d1), "+f"(l2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(ONES_H2), "r"(ONES_H2));
  (void)d1; (void)d3;
}
#endif

__global__ void transpose128K(const half* __restrict__ src, half* __restrict__ dst) {
  int r = blockIdx.x, c = threadIdx.x;
  dst[c * 128 + r] = src[r * 128 + c];
}

__global__ void packBiasWK(const half* __restrict__ src, half* __restrict__ dst) {
  int r = blockIdx.x, c = threadIdx.x;
  dst[r * 128 + c] = (r < 4) ? src[c * 4 + r] : __float2half(0.0f);
}

// Pass 1: LN(pair[a, b]) -> K[attn_b, h, attn_s, 32], V[attn_b, h, attn_s, 32], bias[h, bi, bj]
__global__ void __launch_bounds__(256, 2) kvBias128K(
    const bf16* __restrict__ pair, const float* __restrict__ ln_s, const float* __restrict__ ln_o,
    const half* __restrict__ wk, const half* __restrict__ wv_t, const half* __restrict__ wb_t,
    half* __restrict__ K_out, half* __restrict__ V_out, half* __restrict__ bias_out,
    int n, int n_pad, int stride, bool tr, bool swapBias) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int BM = 128;
  extern __shared__ char smem_raw[];
  half* Y  = reinterpret_cast<half*>(smem_raw);          // 32768 B (128 x 128)
  half* W0 = reinterpret_cast<half*>(smem_raw + 32768);  //  8192 B (32 x 128)
  half* W1 = reinterpret_cast<half*>(smem_raw + 40960);  //  8192 B (32 x 128)

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const size_t pairs = (size_t)n * n;
  const size_t p0 = (size_t)blockIdx.x * BM;
  if (p0 >= pairs) return;

  {
    const float s0 = ln_s[lane*4+0], s1 = ln_s[lane*4+1], s2 = ln_s[lane*4+2], s3 = ln_s[lane*4+3];
    const float o0 = ln_o[lane*4+0], o1 = ln_o[lane*4+1], o2 = ln_o[lane*4+2], o3 = ln_o[lane*4+3];
    const int col8 = lane >> 1, half4 = (lane & 1) * 4;
    #pragma unroll 4
    for (int i = 0; i < 16; ++i) {
      int r = warp * 16 + i;
      float f0 = 0, f1 = 0, f2 = 0, f3 = 0;
      if (p0 + r < pairs) {
        uint2 v = *reinterpret_cast<const uint2*>(pair + (p0 + r) * 128 + lane * 4);
        float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        f0 = a.x; f1 = a.y; f2 = b.x; f3 = b.y;
      }
      float sum = (f0 + f1) + (f2 + f3);
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, off);
      float mean = sum * (1.0f / 128.0f);
      f0 -= mean; f1 -= mean; f2 -= mean; f3 -= mean;
      float var = (f0*f0 + f1*f1) + (f2*f2 + f3*f3);
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) var += __shfl_xor_sync(0xffffffff, var, off);
      float inv = rsqrtf(var * (1.0f / 128.0f) + 1e-5f);
      half2 h0 = __floats2half2_rn(f0 * inv * s0 + o0, f1 * inv * s1 + o1);
      half2 h1 = __floats2half2_rn(f2 * inv * s2 + o2, f3 * inv * s3 + o3);
      *reinterpret_cast<uint2*>(Y + swz128(r, col8) + half4) = {
          *reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1)};
    }
  }

  const int wr0 = tid >> 4, wc8 = tid & 15;
  auto load_w32 = [&](half* dst, const half* src) {
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
      int r = it * 16 + wr0;
      cp_async_ca_16(dst + swz128(r, wc8), src + r * 128 + wc8 * 8);
    }
    asm volatile("cp.async.commit_group;");
  };
  auto load_wb = [&](half* dst, const half* src) {
    if (wr0 < 8) cp_async_ca_16(dst + swz128(wr0, wc8), src + wr0 * 128 + wc8 * 8);
    asm volatile("cp.async.commit_group;");
  };

  const int my_row0 = warp * 16;
  const int ld_r = lane & 15, ld_k = lane >> 4;
  const int wb_r = lane & 7,  wb_k = (lane >> 3) & 1;
  const int g = lane >> 2, t = lane & 3;

  size_t p_lo = p0 + my_row0 + g;
  size_t p_hi = p0 + my_row0 + g + 8;
  int a_lo = (int)(p_lo / n), b_lo = (int)(p_lo % n);
  int a_hi = (int)(p_hi / n), b_hi = (int)(p_hi % n);
  size_t kv_lo = ((size_t)(tr ? b_lo : a_lo) * 4) * n_pad + (tr ? a_lo : b_lo);
  size_t kv_hi = ((size_t)(tr ? b_hi : a_hi) * 4) * n_pad + (tr ? a_hi : b_hi);
  size_t bi_lo = (size_t)(swapBias ? b_lo : a_lo) * stride + (swapBias ? a_lo : b_lo);
  size_t bi_hi = (size_t)(swapBias ? b_hi : a_hi) * stride + (swapBias ? a_hi : b_hi);
  size_t head_kv_stride = (size_t)n_pad * 32;
  size_t head_b_stride  = (size_t)n * stride;

  __syncthreads();
  load_w32(W0, wk);

  #pragma unroll
  for (int slab = 0; slab < 8; ++slab) {
    if (slab < 3)       load_w32(W1, wk   + (slab + 1) * 32 * 128);
    else if (slab == 3) load_w32(W1, wv_t);
    else if (slab < 7)  load_w32(W1, wv_t + (slab - 3) * 32 * 128);
    else                load_wb(W1, wb_t);
    asm volatile("cp.async.wait_group 1;\n");
    __syncthreads();

    float acc[4][4] = {{0}};
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      int k8 = k * 2;
      uint32_t a0, a1, a2, a3;
      ldmatrix_x4(a0, a1, a2, a3, Y + swz128(my_row0 + ld_r, k8 + ld_k));
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        uint32_t b0, b1;
        ldmatrix_x2(b0, b1, W0 + swz128(j * 8 + wb_r, k8 + wb_k));
        mma_f16_k16(acc[j][0], acc[j][1], acc[j][2], acc[j][3], a0, a1, a2, a3, b0, b1);
      }
    }

    int h = slab & 3;
    half* dst = (slab < 4) ? K_out : V_out;
    if (p_lo < pairs) {
      half* row_ptr = dst + kv_lo * 32 + h * head_kv_stride;
      #pragma unroll
      for (int j = 0; j < 4; ++j)
        *reinterpret_cast<half2*>(row_ptr + j * 8 + t * 2) = __floats2half2_rn(acc[j][0], acc[j][1]);
    }
    if (p_hi < pairs) {
      half* row_ptr = dst + kv_hi * 32 + h * head_kv_stride;
      #pragma unroll
      for (int j = 0; j < 4; ++j)
        *reinterpret_cast<half2*>(row_ptr + j * 8 + t * 2) = __floats2half2_rn(acc[j][2], acc[j][3]);
    }
    __syncthreads();
    half* tmp = W0; W0 = W1; W1 = tmp;
  }

  asm volatile("cp.async.wait_group 0;\n");
  __syncthreads();
  float fb[4] = {0, 0, 0, 0};
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    int k8 = k * 2;
    uint32_t a0, a1, a2, a3;
    ldmatrix_x4(a0, a1, a2, a3, Y + swz128(my_row0 + ld_r, k8 + ld_k));
    uint32_t b0, b1;
    ldmatrix_x2(b0, b1, W0 + swz128(wb_r, k8 + wb_k));
    mma_f16_k16(fb[0], fb[1], fb[2], fb[3], a0, a1, a2, a3, b0, b1);
  }
  constexpr float L2E = 1.4426950408889634f;
  if (t < 2) {
    int h0 = t * 2, h1 = t * 2 + 1;
    if (p_lo < pairs) {
      bias_out[h0 * head_b_stride + bi_lo] = __float2half(fb[0] * L2E);
      bias_out[h1 * head_b_stride + bi_lo] = __float2half(fb[1] * L2E);
    }
    if (p_hi < pairs) {
      bias_out[h0 * head_b_stride + bi_hi] = __float2half(fb[2] * L2E);
      bias_out[h1 * head_b_stride + bi_hi] = __float2half(fb[3] * L2E);
    }
  }
#else
  (void)pair; (void)ln_s; (void)ln_o; (void)wk; (void)wv_t; (void)wb_t;
  (void)K_out; (void)V_out; (void)bias_out; (void)n; (void)n_pad; (void)stride; (void)tr; (void)swapBias;
  __trap();
#endif
}

// Pass 2: 32 KB SMEM -> 3 CTAs/SM (12 warps/SM) on sm_120, 4-5 CTAs/SM on sm_80!
// Uses mma.f16 (bias preloaded), ex2.approx.f16x2, SPEC softmax, mma_lsum, 2-barrier loop, ldmatrix.x4/.trans, uint4 epilogue.
__global__ void __launch_bounds__(128, 3) fusedTriAttn128K(
    const bf16* __restrict__ pair_in, bf16* __restrict__ pair_out,
    const float* __restrict__ ln_s, const float* __restrict__ ln_o,
    const half* __restrict__ wq, const half* __restrict__ wg, const float* __restrict__ gb,
    const half* __restrict__ wo_t, const float* __restrict__ ob,
    const half* __restrict__ K_in, const half* __restrict__ V_in, const half* __restrict__ bias_in,
    int n, int n_pad, int stride, bool tr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int BQ = 64, BK = 64;
  extern __shared__ char smem_raw[];
  half* QO_smem = reinterpret_cast<half*>(smem_raw);           // 16384 B (64 x 128): Q then O
  half* U0      = reinterpret_cast<half*>(smem_raw + 16384);   //  8192 B (Y_half[32,128] or K_s+V_s or W0)
  half* U1      = reinterpret_cast<half*>(smem_raw + 24576);   //  8192 B (W[32,128] or B_s[64,64] or stg32)

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  constexpr int GRP = 8;
  const int g_id = blockIdx.y;
  const int b0 = g_id * GRP;
  const int grp_sz = min(GRP, n - b0);
  const int q_blk = blockIdx.x / grp_sz;
  const int b = b0 + (blockIdx.x % grp_sz);
  const int q0 = q_blk * BQ;
  if (q0 >= n || b >= n) return;

  const int my_row0 = warp * 16;
  const int ld_r = lane & 15, ld_k = lane >> 4;
  const int wb_r = lane & 7,  wb_k = (lane >> 3) & 1;
  const int g = lane >> 2, t = lane & 3;

  const int wr0 = tid >> 4, wc8 = tid & 15;
  auto load_w32 = [&](half* dst, const half* src) {
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
      int r = it * 8 + wr0;
      cp_async_ca_16(dst + swz128(r, wc8), src + r * 128 + wc8 * 8);
    }
    asm volatile("cp.async.commit_group;");
  };

  const float s0 = ln_s[lane*4+0], s1 = ln_s[lane*4+1], s2 = ln_s[lane*4+2], s3 = ln_s[lane*4+3];
  const float o0 = ln_o[lane*4+0], o1 = ln_o[lane*4+1], o2 = ln_o[lane*4+2], o3 = ln_o[lane*4+3];
  const int col8_ln = lane >> 1, half4_ln = (lane & 1) * 4;
  auto load_ln_half = [&](int half_q) {
    #pragma unroll 4
    for (int i = 0; i < 8; ++i) {
      int r = warp * 8 + i;
      int qr = q0 + half_q * 32 + r;
      float f0 = 0, f1 = 0, f2 = 0, f3 = 0;
      if (qr < n) {
        size_t idx = tr ? ((size_t)qr * n + b) : ((size_t)b * n + qr);
        uint2 v = *reinterpret_cast<const uint2*>(pair_in + idx * 128 + lane * 4);
        float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        float2 c = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        f0 = a.x; f1 = a.y; f2 = c.x; f3 = c.y;
      }
      float sum = (f0 + f1) + (f2 + f3);
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, off);
      float mean = sum * (1.0f / 128.0f);
      f0 -= mean; f1 -= mean; f2 -= mean; f3 -= mean;
      float var = (f0*f0 + f1*f1) + (f2*f2 + f3*f3);
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) var += __shfl_xor_sync(0xffffffff, var, off);
      float inv = rsqrtf(var * (1.0f / 128.0f) + 1e-5f);
      half2 h0 = __floats2half2_rn(f0 * inv * s0 + o0, f1 * inv * s1 + o1);
      half2 h1 = __floats2half2_rn(f2 * inv * s2 + o2, f3 * inv * s3 + o3);
      *reinterpret_cast<uint2*>(U0 + swz128(r, col8_ln) + half4_ln) = {
          *reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1)};
    }
  };

  constexpr float Q_SCALE_L2E = 0.25503486600153495f;

  // 1. Compute Q [4, 64, 32] * (scale * LOG2E) -> QO_smem [64, 128]
  #pragma unroll
  for (int half_q = 0; half_q < 2; ++half_q) {
    load_ln_half(half_q);
    __syncthreads();
    const int w_r = (warp & 1) * 16;
    const int w_c = (warp >> 1) * 2;
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
      load_w32(U1, wq + h * 32 * 128);
      asm volatile("cp.async.wait_group 0;\n");
      __syncthreads();
      float fq[2][4] = {{0}};
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        int k8 = k * 2;
        uint32_t a0, a1, a2, a3;
        ldmatrix_x4(a0, a1, a2, a3, U0 + swz128(w_r + ld_r, k8 + ld_k));
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
          uint32_t b0r, b1r;
          ldmatrix_x2(b0r, b1r, U1 + swz128((w_c + j) * 8 + wb_r, k8 + wb_k));
          mma_f16_k16(fq[j][0], fq[j][1], fq[j][2], fq[j][3], a0, a1, a2, a3, b0r, b1r);
        }
      }
      #pragma unroll
      for (int j = 0; j < 2; ++j) {
        int col8 = h * 4 + w_c + j;
        int qr_lo = half_q * 32 + w_r + g;
        *reinterpret_cast<half2*>(QO_smem + swz128(qr_lo,     col8) + t * 2) =
            __floats2half2_rn(fq[j][0] * Q_SCALE_L2E, fq[j][1] * Q_SCALE_L2E);
        *reinterpret_cast<half2*>(QO_smem + swz128(qr_lo + 8, col8) + t * 2) =
            __floats2half2_rn(fq[j][2] * Q_SCALE_L2E, fq[j][3] * Q_SCALE_L2E);
      }
      __syncthreads();
    }
  }

  // 2. FlashAttention loop over 4 heads (mma.f16 + ex2.f16x2 + SPEC + mma_lsum, 2-barrier loop)
  half* K_s = U0;
  half* V_s = U0 + 2048;
  half* B_s = U1;
  const int kr0 = tid >> 2, kc8 = tid & 3;
  const int br0 = tid >> 3, bc8 = tid & 7;
  auto load_kb = [&](const half* K_base, const half* B_base, int k0) {
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
      int r = it * 32 + kr0;
      if (k0 + r < n) cp_async_cg_16(K_s + swz32(r, kc8), K_base + (size_t)(k0 + r) * 32 + kc8 * 8);
      else *reinterpret_cast<uint4*>(K_s + swz32(r, kc8)) = {0, 0, 0, 0};
    }
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
      int qr = it * 16 + br0;
      if (q0 + qr < n && k0 + bc8 * 8 < stride)
        cp_async_ca_16(B_s + swz64(qr, bc8), B_base + (size_t)(q0 + qr) * stride + k0 + bc8 * 8);
      else *reinterpret_cast<uint4*>(B_s + swz64(qr, bc8)) = {0, 0, 0, 0};
    }
    asm volatile("cp.async.commit_group;");
  };
  auto load_v = [&](const half* V_base, int k0) {
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
      int r = it * 32 + kr0;
      if (k0 + r < n) cp_async_cg_16(V_s + swz32(r, kc8), V_base + (size_t)(k0 + r) * 32 + kc8 * 8);
      else *reinterpret_cast<uint4*>(V_s + swz32(r, kc8)) = {0, 0, 0, 0};
    }
    asm volatile("cp.async.commit_group;");
  };

  const int nk = (n + BK - 1) / BK;

  #pragma unroll 1
  for (int h = 0; h < 4; ++h) {
    uint32_t q_reg[2][4];
    ldmatrix_x4(q_reg[0][0], q_reg[0][1], q_reg[0][2], q_reg[0][3], QO_smem + swz128(my_row0 + ld_r, h * 4 + ld_k));
    ldmatrix_x4(q_reg[1][0], q_reg[1][1], q_reg[1][2], q_reg[1][3], QO_smem + swz128(my_row0 + ld_r, h * 4 + 2 + ld_k));

    const half* K_base = K_in + ((size_t)b * 4 + h) * n_pad * 32;
    const half* V_base = V_in + ((size_t)b * 4 + h) * n_pad * 32;
    const half* B_base = bias_in + (size_t)h * n * stride;

    load_kb(K_base, B_base, 0);
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();

    uint32_t o_acc[4][2] = {{0}};
    float m_lo = -1e30f, m_hi = -1e30f;
    float l_lo = 0.0f,   l_hi = 0.0f;

    for (int kb = 0; kb < nk; ++kb) {
      const int k0 = kb * BK;
      load_v(V_base, k0);  // overlaps Q@K^T + softmax

      uint32_t sh[8][2];
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        sh[j][0] = *reinterpret_cast<const uint32_t*>(B_s + swz64(my_row0 + g,     j) + t * 2);
        sh[j][1] = *reinterpret_cast<const uint32_t*>(B_s + swz64(my_row0 + g + 8, j) + t * 2);
      }

      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        uint32_t b0r, b1r, b2r, b3r;
        ldmatrix_x4(b0r, b1r, b2r, b3r, K_s + swz32(j * 8 + wb_r, lane >> 3));
        mma_f16h_k16(sh[j][0], sh[j][1], q_reg[0][0], q_reg[0][1], q_reg[0][2], q_reg[0][3], b0r, b1r);
        mma_f16h_k16(sh[j][0], sh[j][1], q_reg[1][0], q_reg[1][1], q_reg[1][2], q_reg[1][3], b2r, b3r);
      }

      if (k0 + BK > n) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          int col = j * 8 + t * 2;
          if (k0 + col >= n) {
            sh[j][0] = 0xfbfffbffu;
            sh[j][1] = 0xfbfffbffu;
          } else if (k0 + col + 1 >= n) {
            __half2 h0 = u2h2(sh[j][0]), h1 = u2h2(sh[j][1]);
            sh[j][0] = h2u(__halves2half2(__low2half(h0), __float2half(-65504.f)));
            sh[j][1] = h2u(__halves2half2(__low2half(h1), __float2half(-65504.f)));
          }
        }
      }

      __half2 mx0 = u2h2(sh[0][0]), mx1 = u2h2(sh[0][1]);
      #pragma unroll
      for (int j = 1; j < 8; ++j) {
        mx0 = __hmax2(mx0, u2h2(sh[j][0]));
        mx1 = __hmax2(mx1, u2h2(sh[j][1]));
      }
      float t0 = fmaxf(__low2float(mx0), __high2float(mx0));
      float t1 = fmaxf(__low2float(mx1), __high2float(mx1));

      __half2 hn0, hn1;
      bool full = (kb == 0) || __any_sync(0xffffffff, (t0 > m_lo + 8.0f) || (t1 > m_hi + 8.0f));
      if (!full) {
        hn0 = __float2half2_rn(m_lo + 8.0f);
        hn1 = __float2half2_rn(m_hi + 8.0f);
      } else {
        t0 = fmaxf(t0, __shfl_xor_sync(0xffffffff, t0, 2));
        t0 = fmaxf(t0, __shfl_xor_sync(0xffffffff, t0, 1));
        t1 = fmaxf(t1, __shfl_xor_sync(0xffffffff, t1, 2));
        t1 = fmaxf(t1, __shfl_xor_sync(0xffffffff, t1, 1));
        if (kb == 0) {
          m_lo = __half2float(__float2half(t0));
          m_hi = __half2float(__float2half(t1));
        } else {
          float n0 = __half2float(__float2half(fmaxf(m_lo, t0)));
          float n1 = __half2float(__float2half(fmaxf(m_hi, t1)));
          float c0 = exp2f(m_lo - n0);
          float c1 = exp2f(m_hi - n1);
          m_lo = n0; m_hi = n1;
          __half2 hc0 = __float2half2_rn(c0), hc1 = __float2half2_rn(c1);
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            o_acc[j][0] = h2u(__hmul2(u2h2(o_acc[j][0]), hc0));
            o_acc[j][1] = h2u(__hmul2(u2h2(o_acc[j][1]), hc1));
          }
          l_lo *= c0;
          l_hi *= c1;
        }
        hn0 = __float2half2_rn(m_lo + 8.0f);
        hn1 = __float2half2_rn(m_hi + 8.0f);
      }

      uint32_t p_reg[4][4];
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        p_reg[p][0] = ex2_h2(h2u(__hsub2(u2h2(sh[p*2+0][0]), hn0)));
        p_reg[p][1] = ex2_h2(h2u(__hsub2(u2h2(sh[p*2+0][1]), hn1)));
        p_reg[p][2] = ex2_h2(h2u(__hsub2(u2h2(sh[p*2+1][0]), hn0)));
        p_reg[p][3] = ex2_h2(h2u(__hsub2(u2h2(sh[p*2+1][1]), hn1)));
        mma_lsum_k16(l_lo, l_hi, p_reg[p][0], p_reg[p][1], p_reg[p][2], p_reg[p][3]);
      }

      asm volatile("cp.async.wait_group 0;\n");
      __syncthreads();
      if (kb + 1 < nk) load_kb(K_base, B_base, (kb + 1) * BK);  // overlaps P @ V_s

      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        uint32_t b0r, b1r, b2r, b3r;
        ldmatrix_x4_trans(b0r, b1r, b2r, b3r, V_s + swz32(p * 16 + wb_k * 8 + wb_r, (lane >> 4)));
        mma_f16h_k16(o_acc[0][0], o_acc[0][1], p_reg[p][0], p_reg[p][1], p_reg[p][2], p_reg[p][3], b0r, b1r);
        mma_f16h_k16(o_acc[1][0], o_acc[1][1], p_reg[p][0], p_reg[p][1], p_reg[p][2], p_reg[p][3], b2r, b3r);
        ldmatrix_x4_trans(b0r, b1r, b2r, b3r, V_s + swz32(p * 16 + wb_k * 8 + wb_r, 2 + (lane >> 4)));
        mma_f16h_k16(o_acc[2][0], o_acc[2][1], p_reg[p][0], p_reg[p][1], p_reg[p][2], p_reg[p][3], b0r, b1r);
        mma_f16h_k16(o_acc[3][0], o_acc[3][1], p_reg[p][0], p_reg[p][1], p_reg[p][2], p_reg[p][3], b2r, b3r);
      }
      if (kb + 1 < nk) asm volatile("cp.async.wait_group 0;\n");
      __syncthreads();
    }

    __half2 inv_l_lo = __float2half2_rn((l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f);
    __half2 inv_l_hi = __float2half2_rn((l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      int col8 = h * 4 + j;
      *reinterpret_cast<__half2*>(QO_smem + swz128(my_row0 + g,     col8) + t * 2) = __hmul2(u2h2(o_acc[j][0]), inv_l_lo);
      *reinterpret_cast<__half2*>(QO_smem + swz128(my_row0 + g + 8, col8) + t * 2) = __hmul2(u2h2(o_acc[j][1]), inv_l_hi);
    }
    __syncthreads();
  }

  // 3. Apply Gate G = sigmoid(LN(pair) @ W_g + gb) in-place on QO_smem
  #pragma unroll
  for (int half_q = 0; half_q < 2; ++half_q) {
    load_ln_half(half_q);
    __syncthreads();
    const int w_r = (warp & 1) * 16;
    const int w_c = (warp >> 1) * 2;
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
      load_w32(U1, wg + h * 32 * 128);
      asm volatile("cp.async.wait_group 0;\n");
      __syncthreads();
      float fg[2][4] = {{0}};
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        int k8 = k * 2;
        uint32_t a0, a1, a2, a3;
        ldmatrix_x4(a0, a1, a2, a3, U0 + swz128(w_r + ld_r, k8 + ld_k));
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
          uint32_t b0r, b1r;
          ldmatrix_x2(b0r, b1r, U1 + swz128((w_c + j) * 8 + wb_r, k8 + wb_k));
          mma_f16_k16(fg[j][0], fg[j][1], fg[j][2], fg[j][3], a0, a1, a2, a3, b0r, b1r);
        }
      }
      #pragma unroll
      for (int j = 0; j < 2; ++j) {
        int col8 = h * 4 + w_c + j;
        int col = col8 * 8 + t * 2;
        float gb0 = gb ? gb[col]     : 0.0f;
        float gb1 = gb ? gb[col + 1] : 0.0f;
        int qr_lo = half_q * 32 + w_r + g;
        half2* p_lo = reinterpret_cast<half2*>(QO_smem + swz128(qr_lo,     col8) + t * 2);
        half2* p_hi = reinterpret_cast<half2*>(QO_smem + swz128(qr_lo + 8, col8) + t * 2);
        float2 o_lo = __half22float2(*p_lo);
        float2 o_hi = __half22float2(*p_hi);
        *p_lo = __floats2half2_rn(o_lo.x * sigm_fast(fg[j][0] + gb0), o_lo.y * sigm_fast(fg[j][1] + gb1));
        *p_hi = __floats2half2_rn(o_hi.x * sigm_fast(fg[j][2] + gb0), o_hi.y * sigm_fast(fg[j][3] + gb1));
      }
      __syncthreads();
    }
  }

  // 4. Output projection QO_smem [64, 128] @ W_o^T [128, 128] + ob -> stage 64x32 in U1 + coalesced uint4 residual add
  bf16* stg32 = reinterpret_cast<bf16*>(U1);  // 4096 B (64 x 32 bf16)
  const int or0 = tid >> 2, oc8 = tid & 3;
  #pragma unroll
  for (int oc = 0; oc < 4; ++oc) {
    load_w32(U0, wo_t + oc * 32 * 128);
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();

    float fo[4][4] = {{0}};
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      int k8 = k * 2;
      uint32_t a0, a1, a2, a3;
      ldmatrix_x4(a0, a1, a2, a3, QO_smem + swz128(my_row0 + ld_r, k8 + ld_k));
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        uint32_t b0r, b1r;
        ldmatrix_x2(b0r, b1r, U0 + swz128(j * 8 + wb_r, k8 + wb_k));
        mma_f16_k16(fo[j][0], fo[j][1], fo[j][2], fo[j][3], a0, a1, a2, a3, b0r, b1r);
      }
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      int col = oc * 32 + j * 8 + t * 2;
      float ob0 = ob ? ob[col]     : 0.0f;
      float ob1 = ob ? ob[col + 1] : 0.0f;
      *reinterpret_cast<__nv_bfloat162*>(stg32 + (my_row0 + g)     * 32 + j * 8 + t * 2) = __floats2bfloat162_rn(fo[j][0] + ob0, fo[j][1] + ob1);
      *reinterpret_cast<__nv_bfloat162*>(stg32 + (my_row0 + g + 8) * 32 + j * 8 + t * 2) = __floats2bfloat162_rn(fo[j][2] + ob0, fo[j][3] + ob1);
    }
    __syncthreads();
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
      int r = it * 32 + or0;
      int qr = q0 + r;
      if (qr < n) {
        size_t idx = tr ? ((size_t)qr * n + b) : ((size_t)b * n + qr);
        bf16* dst = pair_out + idx * 128 + oc * 32 + oc8 * 8;
        uint4 ov = *reinterpret_cast<const uint4*>(stg32 + r * 32 + oc8 * 8);
        uint4 dv = *reinterpret_cast<const uint4*>(dst);
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
        const __nv_bfloat162* dp = reinterpret_cast<const __nv_bfloat162*>(&dv);
        #pragma unroll
        for (int u = 0; u < 4; ++u) op[u] = __hadd2(op[u], dp[u]);
        *reinterpret_cast<uint4*>(dst) = ov;
      }
    }
    __syncthreads();
  }
#else
  (void)pair_in; (void)pair_out; (void)ln_s; (void)ln_o; (void)wq; (void)wg; (void)gb; (void)wo_t; (void)ob;
  (void)K_in; (void)V_in; (void)bias_in; (void)n; (void)n_pad; (void)stride; (void)tr;
  __trap();
#endif
}

inline bool use(int n) {
  if (n <= 0 || n > 1024) return false;
  static const bool ok = [] {
    if (const char* e = getenv("AF3_TRIATTN128_BF16")) if (!atoi(e)) return false;
    int dev = 0, ccMaj = 0, maxSmem = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&ccMaj, cudaDevAttrComputeCapabilityMajor, dev));
    CK(cudaDeviceGetAttribute(&maxSmem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
    return ccMaj >= 8 && ccMaj != 9 && maxSmem >= 32768;
  }();
  return ok;
}

struct Packed { half* wv_t = nullptr; half* wb_t = nullptr; half* wo_t = nullptr; };

inline void run(const bf16* pair_in, bf16* pair_out, const float* ln_s, const float* ln_o,
                const half* wq, const half* wk, const half* wv, const half* wg, const float* gb,
                const half* wb, const half* wo, const float* ob,
                int n, bool tr, bool swapBias) {
  static std::map<const half*, Packed> cache;
  static const bool hook = (FORGET_HOOKS.push_back([] { cache.clear(); }), true);
  (void)hook;
  auto& pk = cache[wq];
  if (!pk.wv_t) {
    pk.wv_t = wpool<half>(128 * 128);
    pk.wb_t = wpool<half>(8 * 128);
    pk.wo_t = wpool<half>(128 * 128);
    transpose128K<<<128, 128, 0, STREAM>>>(wv, pk.wv_t);
    packBiasWK<<<8, 128, 0, STREAM>>>(wb, pk.wb_t);
    transpose128K<<<128, 128, 0, STREAM>>>(wo, pk.wo_t);
  }

  const int n_pad = (n + 31) / 32 * 32;
  const int stride = (n + 7) / 8 * 8;
  half* K_buf = scratch<half>("ta128.k", (size_t)n * 4 * n_pad * 32);
  half* V_buf = scratch<half>("ta128.v", (size_t)n * 4 * n_pad * 32);
  half* B_buf = scratch<half>("ta128.b", (size_t)4 * n * stride);

  static LF_TLS bool attr = false;
  if (!attr) {
    smemAttr(kvBias128K, 49152);
    smemAttr(fusedTriAttn128K, 32768);
    attr = true;
  }

  const size_t pairs = (size_t)n * n;
  kvBias128K<<<(unsigned)((pairs + 127) / 128), 256, 49152, STREAM>>>(
      pair_in, ln_s, ln_o, wk, pk.wv_t, pk.wb_t, K_buf, V_buf, B_buf, n, n_pad, stride, tr, tr && swapBias);

  const int nq = (n + 63) / 64;
  constexpr int GRP = 8;
  const int n_grp = (n + GRP - 1) / GRP;
  dim3 grid((unsigned)(nq * GRP), (unsigned)n_grp);
  fusedTriAttn128K<<<grid, 128, 32768, STREAM>>>(
      pair_in, pair_out, ln_s, ln_o, wq, wg, gb, pk.wo_t, ob, K_buf, V_buf, B_buf, n, n_pad, stride, tr);
}

#undef TA128_DEVI
}  // namespace triattn128bf16
