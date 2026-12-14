// triattn128_tma.cuh - sm_90+ (Hopper/Blackwell) TMA warp-specialized fused 2-pass C=128 (H=4, D=32) triangle attention:
//   Pass 1 (kvBias128K):       LN(pair) -> K [n, 4, n_pad, 32], V [n, 4, n_pad, 32], bias [4, n, stride] (FP16)
//   Pass 2 (fusedTriAttnTmaK): 2 consumer warpgroups (C_batch=2, 256 threads) + 1 TMA producer warp (32 threads) = 288 threads.
//                              82 KB SMEM = QO_smem [2,64,128] (32 KB) + union (48 KB):
//                                - Q/G/OutProj: Y_smem [2,64,128] (32 KB) + W_smem [64,128] (16 KB)
//                                - FlashAttn:   2-stage TMA ring buffer of (B_s[64,64] + K_s[2,64,32] + V_s[2,64,32]) = 48 KB
//                              Zero __syncthreads() in K-loop; ping-pong mbarrier overlaps MUFU ex2.f16x2 with Tensor Core mma.f16.
//                              No sequence-length cutoff; opt-out via AF3_TRIATTN128_TMA=0.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda.h>
#include <array>
#include <cstdint>
#include <cmath>
#include <map>

namespace triattn128tma {

using bf16 = __nv_bfloat16;

#define TAT_DEVI __device__ __forceinline__

TAT_DEVI float sigm_fast(float x) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.0f + __expf(-x)));
  return r;
}

TAT_DEVI uint32_t ex2_h2(uint32_t x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint32_t y;
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(y) : "r"(x));
  return y;
#else
  return x;
#endif
}

TAT_DEVI __half2 u2h2(uint32_t x) { return *reinterpret_cast<__half2*>(&x); }
TAT_DEVI uint32_t h2u(__half2 x)  { return *reinterpret_cast<uint32_t*>(&x); }

// 128-col FP16 row swizzle (16 chunks of 8 halves, XOR by row & 7)
TAT_DEVI int swz128(int row, int col8) { return row * 128 + ((col8 ^ (row & 7)) * 8); }
// TMA 128B swizzle for [64, 64] FP16 (128B/row = 8 chunks of 8 halves, XOR by row & 7)
TAT_DEVI int swz128B(int row, int col8) { return row * 64 + ((col8 ^ (row & 7)) * 8); }
// TMA 64B swizzle for [64, 32] FP16 (64B/row = 4 chunks of 8 halves, XOR by (row >> 1) & 3)
TAT_DEVI int swz64B(int row, int col8)  { return row * 32 + ((col8 ^ ((row >> 1) & 3)) * 8); }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
TAT_DEVI uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
TAT_DEVI void barInit(uint64_t* b, uint32_t c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(b)), "r"(c) : "memory");
}
TAT_DEVI void barArrive(uint64_t* b) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(su(b)) : "memory");
}
TAT_DEVI void barExpect(uint64_t* b, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" :: "r"(su(b)), "r"(bytes) : "memory");
}
TAT_DEVI void barWait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok)
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(su(b)), "r"(phase) : "memory");
}
TAT_DEVI void tma3(void* dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(su(dst)), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
TAT_DEVI void cp_async_ca_16(void* smem_ptr, const void* gmem_ptr) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(su(smem_ptr)), "l"(gmem_ptr) : "memory");
}
TAT_DEVI void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(su(p)));
}
TAT_DEVI void ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
               : "=r"(r0), "=r"(r1) : "r"(su(p)));
}
TAT_DEVI void ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(su(p)));
}
TAT_DEVI void mma_f16_k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
TAT_DEVI void mma_f16h_k16(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
      "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};"
      : "+r"(d0), "+r"(d1)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
TAT_DEVI void mma_lsum_k16(float& l0, float& l2, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) {
  constexpr uint32_t ONES_H2 = 0x3c003c00u;
  float d1, d3;
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, 0f00000000, %2, 0f00000000};"
      : "+f"(l0), "=f"(d1), "+f"(l2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(ONES_H2), "r"(ONES_H2));
  (void)d1; (void)d3;
}
// Named barrier sync for the 256 consumer threads only (barrier id 1)
TAT_DEVI void consumerSync() {
  asm volatile("bar.sync 1, 256;\n" ::: "memory");
}
#endif

struct TmaParams {
  CUtensorMap mk;   // K_in:    [n*4, n_pad, 32]  f16, box {32, 64, 1}, 64B swizzle
  CUtensorMap mv;   // V_in:    [n*4, n_pad, 32]  f16, box {32, 64, 1}, 64B swizzle
  CUtensorMap mb;   // bias_in: [4, n, stride]    f16, box {64, 64, 1}, 128B swizzle
};

// Pass 2: 288 threads (256 consumers = 2 warpgroups for C_batch=2 + 32 producer warp for TMA)
// SMEM layout (83968 B = 82 KB, 1024B-aligned):
//   [0 .. 32768)    QO_smem [2, 64, 128] (32 KB)
//   [32768 .. 81920) Union (48 KB):
//     - Q/G/OutProj: Y_smem [2, 64, 128] (32 KB) | W_smem [64, 128] (16 KB)
//     - FlashAttn:   Stage 0 (24 KB: B[64,64] 8KB | K[2,64,32] 8KB | V[2,64,32] 8KB)
//                    Stage 1 (24 KB: B[64,64] 8KB | K[2,64,32] 8KB | V[2,64,32] 8KB)
//   [81920 .. 82048) mbarriers (8 x uint64_t: produced[2], consumed[2], pp_bar[2], q_done, attn_done)
__global__ void __launch_bounds__(288, 1) fusedTriAttn128TmaK(
    const bf16* __restrict__ pair_in, bf16* __restrict__ pair_out,
    const float* __restrict__ ln_s, const float* __restrict__ ln_o,
    const half* __restrict__ wq, const half* __restrict__ wg, const float* __restrict__ gb,
    const half* __restrict__ wo_t, const float* __restrict__ ob,
    const __grid_constant__ TmaParams tma,
    int n, bool tr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  constexpr int BQ = 64, BK = 64;
  constexpr int STAGE_BYTES = 24576;  // 8192 (B) + 8192 (K0,K1) + 8192 (V0,V1)
  extern __shared__ __align__(1024) char smem_raw[];

  half* QO_smem = reinterpret_cast<half*>(smem_raw);           // 32768 B
  half* U_base  = reinterpret_cast<half*>(smem_raw + 32768);   // 49152 B (48 KB)
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem_raw + 81920);
  uint64_t* produced  = bars + 0;  // [2]
  uint64_t* consumed  = bars + 2;  // [2]
  uint64_t* q_done    = bars + 6;  // [1]

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

  // L2-friendly CTA mapping: group 4 consecutive 2-batch pairs (= 8 batch slices) per q_block
  constexpr int GRP = 4;
  const int nbg = (n + 1) >> 1;
  const int g_id = blockIdx.y;
  const int bg0 = g_id * GRP;
  const int grp_sz = min(GRP, nbg - bg0);
  const int q_blk = blockIdx.x / grp_sz;
  const int bg = bg0 + (blockIdx.x % grp_sz);
  const int q0 = q_blk * BQ;
  const int b0 = bg * 2;
  if (q0 >= n || b0 >= n) return;
  const int b1 = (b0 + 1 < n) ? (b0 + 1) : b0;
  const int nk = (n + BK - 1) / BK;

  if (tid == 0) {
    barInit(&produced[0], 1);
    barInit(&produced[1], 1);
    barInit(&consumed[0], 256);
    barInit(&consumed[1], 256);
    barInit(q_done, 256);
  }
  __syncthreads();

  // ==================== PRODUCER WARP (warp == 8) ====================
  if (warp == 8) {
    if (lane == 0) {
      // Wait for consumers to finish Phase 1 (Q projection) before using the 48 KB union buffer
      barWait(q_done, 0);
      uint32_t cons_phase[2] = {0, 0};
      int step = 0;
      for (int h = 0; h < 4; ++h) {
        int bh0 = b0 * 4 + h;
        int bh1 = b1 * 4 + h;
        for (int kb = 0; kb < nk; ++kb) {
          int st = step & 1;
          if (step >= 2) {
            barWait(&consumed[st], cons_phase[st]);
            cons_phase[st] ^= 1;
          }
          char* st_ptr = smem_raw + 32768 + st * STAGE_BYTES;
          int k0 = kb * BK;
          barExpect(&produced[st], STAGE_BYTES);
          tma3(st_ptr +     0, &tma.mb, &produced[st], k0, q0, h);
          tma3(st_ptr +  8192, &tma.mk, &produced[st], 0,  k0, bh0);
          tma3(st_ptr + 12288, &tma.mk, &produced[st], 0,  k0, bh1);
          tma3(st_ptr + 16384, &tma.mv, &produced[st], 0,  k0, bh0);
          tma3(st_ptr + 20480, &tma.mv, &produced[st], 0,  k0, bh1);
          ++step;
        }
      }
    }
    return;
  }

  // ==================== CONSUMER WARPGROUPS (warps 0..7, 256 threads) ====================
  const int slot = warp >> 2;          // 0 or 1
  const int w_in = warp & 3;           // 0..3 within slot
  const int my_row0 = w_in * 16;       // 0, 16, 32, 48
  const int b_my = b0 + slot;
  half* QO_my = QO_smem + slot * 8192; // 64 x 128

  const int ld_r = lane & 15, ld_k = lane >> 4;
  const int wb_r = lane & 7,  wb_k = (lane >> 3) & 1;
  const int g = lane >> 2, t = lane & 3;

  // Helpers for Q/G/OutProj using 48 KB union: Y_smem [2, 64, 128] (32 KB) + W_smem [64, 128] (16 KB)
  half* Y_smem = U_base;                    // 32768 B (2 x 64 x 128)
  half* Y_my   = Y_smem + slot * 8192;      // 64 x 128
  half* W_smem = U_base + 16384;            // 16384 B (64 x 128)

  const int wr0 = tid >> 4, wc8 = tid & 15;  // 16 rows x 16 chunks of 8 halves
  auto load_w64_async = [&](const half* src) {
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
      int r = it * 16 + wr0;
      cp_async_ca_16(W_smem + swz128(r, wc8), src + r * 128 + wc8 * 8);
    }
    asm volatile("cp.async.commit_group;");
  };

  const float s0 = ln_s[lane*4+0], s1 = ln_s[lane*4+1], s2 = ln_s[lane*4+2], s3 = ln_s[lane*4+3];
  const float o0 = ln_o[lane*4+0], o1 = ln_o[lane*4+1], o2 = ln_o[lane*4+2], o3 = ln_o[lane*4+3];
  const int col8_ln = lane >> 1, half4_ln = (lane & 1) * 4;
  auto load_ln_full = [&]() {
    #pragma unroll 4
    for (int i = 0; i < 16; ++i) {
      int r = my_row0 + i;
      int qr = q0 + r;
      float f0 = 0, f1 = 0, f2 = 0, f3 = 0;
      if (qr < n && b_my < n) {
        size_t idx = tr ? ((size_t)qr * n + b_my) : ((size_t)b_my * n + qr);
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
      *reinterpret_cast<uint2*>(Y_my + swz128(r, col8_ln) + half4_ln) = {
          *reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1)};
    }
  };

  constexpr float Q_SCALE_L2E = 0.25503486600153495f;

  // ---- PHASE 1: LN(pair) -> Y_smem overlapped with W_q[0..63] load, compute Q -> QO_smem ----
  load_w64_async(wq);
  load_ln_full();
  #pragma unroll
  for (int half_c = 0; half_c < 2; ++half_c) {
    if (half_c == 1) load_w64_async(wq + 64 * 128);
    asm volatile("cp.async.wait_group 0;\n");
    consumerSync();
    float fq[8][4] = {{0}};
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      int k8 = k * 2;
      uint32_t a0, a1, a2, a3;
      ldmatrix_x4(a0, a1, a2, a3, Y_my + swz128(my_row0 + ld_r, k8 + ld_k));
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        uint32_t b0r, b1r;
        ldmatrix_x2(b0r, b1r, W_smem + swz128(j * 8 + wb_r, k8 + wb_k));
        mma_f16_k16(fq[j][0], fq[j][1], fq[j][2], fq[j][3], a0, a1, a2, a3, b0r, b1r);
      }
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      int col8 = half_c * 8 + j;
      *reinterpret_cast<half2*>(QO_my + swz128(my_row0 + g,     col8) + t * 2) =
          __floats2half2_rn(fq[j][0] * Q_SCALE_L2E, fq[j][1] * Q_SCALE_L2E);
      *reinterpret_cast<half2*>(QO_my + swz128(my_row0 + g + 8, col8) + t * 2) =
          __floats2half2_rn(fq[j][2] * Q_SCALE_L2E, fq[j][3] * Q_SCALE_L2E);
    }
    consumerSync();
  }
  // Release 48 KB union buffer to TMA producer warp!
  barArrive(q_done);

  // ---- PHASE 2: FlashAttention (4 heads, 2-stage TMA, ping-pong pp_bar, ZERO __syncthreads()!) ----
  uint32_t prod_phase[2] = {0, 0};
  int step = 0;

  #pragma unroll 1
  for (int h = 0; h < 4; ++h) {
    uint32_t q_reg[2][4];
    ldmatrix_x4(q_reg[0][0], q_reg[0][1], q_reg[0][2], q_reg[0][3], QO_my + swz128(my_row0 + ld_r, h * 4 + ld_k));
    ldmatrix_x4(q_reg[1][0], q_reg[1][1], q_reg[1][2], q_reg[1][3], QO_my + swz128(my_row0 + ld_r, h * 4 + 2 + ld_k));

    uint32_t o_acc[4][2] = {{0}};
    float m_lo = -1e30f, m_hi = -1e30f;
    float l_lo = 0.0f,   l_hi = 0.0f;

    for (int kb = 0; kb < nk; ++kb) {
      const int st = step & 1;
      barWait(&produced[st], prod_phase[st]);
      prod_phase[st] ^= 1;
      ++step;

      const char* st_ptr = smem_raw + 32768 + st * STAGE_BYTES;
      const half* B_s  = reinterpret_cast<const half*>(st_ptr + 0);
      const half* K_my = reinterpret_cast<const half*>(st_ptr + 8192  + slot * 4096);
      const half* V_my = reinterpret_cast<const half*>(st_ptr + 16384 + slot * 4096);

      // Preload bias directly into f16 accumulator sh[j][0..1]
      uint32_t sh[8][2];
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        sh[j][0] = *reinterpret_cast<const uint32_t*>(B_s + swz128B(my_row0 + g,     j) + t * 2);
        sh[j][1] = *reinterpret_cast<const uint32_t*>(B_s + swz128B(my_row0 + g + 8, j) + t * 2);
      }

      // S = Q_h @ K_my^T + B_s (TMA 64B swizzle: swz64B!)
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        uint32_t b0r, b1r, b2r, b3r;
        ldmatrix_x4(b0r, b1r, b2r, b3r, K_my + swz64B(j * 8 + wb_r, lane >> 3));
        mma_f16h_k16(sh[j][0], sh[j][1], q_reg[0][0], q_reg[0][1], q_reg[0][2], q_reg[0][3], b0r, b1r);
        mma_f16h_k16(sh[j][0], sh[j][1], q_reg[1][0], q_reg[1][1], q_reg[1][2], q_reg[1][3], b2r, b3r);
      }

      const int k0 = kb * BK;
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

      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        uint32_t b0r, b1r, b2r, b3r;
        ldmatrix_x4_trans(b0r, b1r, b2r, b3r, V_my + swz64B(p * 16 + wb_k * 8 + wb_r, (lane >> 4)));
        mma_f16h_k16(o_acc[0][0], o_acc[0][1], p_reg[p][0], p_reg[p][1], p_reg[p][2], p_reg[p][3], b0r, b1r);
        mma_f16h_k16(o_acc[1][0], o_acc[1][1], p_reg[p][0], p_reg[p][1], p_reg[p][2], p_reg[p][3], b2r, b3r);
        ldmatrix_x4_trans(b0r, b1r, b2r, b3r, V_my + swz64B(p * 16 + wb_k * 8 + wb_r, 2 + (lane >> 4)));
        mma_f16h_k16(o_acc[2][0], o_acc[2][1], p_reg[p][0], p_reg[p][1], p_reg[p][2], p_reg[p][3], b0r, b1r);
        mma_f16h_k16(o_acc[3][0], o_acc[3][1], p_reg[p][0], p_reg[p][1], p_reg[p][2], p_reg[p][3], b2r, b3r);
      }

      barArrive(&consumed[st]);
    }

    __half2 inv_l_lo = __float2half2_rn((l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f);
    __half2 inv_l_hi = __float2half2_rn((l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      int col8 = h * 4 + j;
      *reinterpret_cast<__half2*>(QO_my + swz128(my_row0 + g,     col8) + t * 2) = __hmul2(u2h2(o_acc[j][0]), inv_l_lo);
      *reinterpret_cast<__half2*>(QO_my + swz128(my_row0 + g + 8, col8) + t * 2) = __hmul2(u2h2(o_acc[j][1]), inv_l_hi);
    }
  }
  consumerSync();

  // ---- PHASE 3: LN(pair) -> Y_smem overlapped with W_g[0..63] load, apply Gate G in-place ----
  load_w64_async(wg);
  load_ln_full();
  #pragma unroll
  for (int half_c = 0; half_c < 2; ++half_c) {
    if (half_c == 1) load_w64_async(wg + 64 * 128);
    asm volatile("cp.async.wait_group 0;\n");
    consumerSync();
    float fg[8][4] = {{0}};
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      int k8 = k * 2;
      uint32_t a0, a1, a2, a3;
      ldmatrix_x4(a0, a1, a2, a3, Y_my + swz128(my_row0 + ld_r, k8 + ld_k));
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        uint32_t b0r, b1r;
        ldmatrix_x2(b0r, b1r, W_smem + swz128(j * 8 + wb_r, k8 + wb_k));
        mma_f16_k16(fg[j][0], fg[j][1], fg[j][2], fg[j][3], a0, a1, a2, a3, b0r, b1r);
      }
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      int col8 = half_c * 8 + j;
      int col = col8 * 8 + t * 2;
      float gb0 = gb ? gb[col]     : 0.0f;
      float gb1 = gb ? gb[col + 1] : 0.0f;
      half2* p_lo = reinterpret_cast<half2*>(QO_my + swz128(my_row0 + g,     col8) + t * 2);
      half2* p_hi = reinterpret_cast<half2*>(QO_my + swz128(my_row0 + g + 8, col8) + t * 2);
      float2 o_lo = __half22float2(*p_lo);
      float2 o_hi = __half22float2(*p_hi);
      *p_lo = __floats2half2_rn(o_lo.x * sigm_fast(fg[j][0] + gb0), o_lo.y * sigm_fast(fg[j][1] + gb1));
      *p_hi = __floats2half2_rn(o_hi.x * sigm_fast(fg[j][2] + gb0), o_hi.y * sigm_fast(fg[j][3] + gb1));
    }
    consumerSync();
  }

  // ---- PHASE 4: OutProj QO_my @ W_o^T + ob -> stage in Y_my (32 KB) + coalesced uint4 residual add ----
  bf16* out_stg = reinterpret_cast<bf16*>(Y_my);  // 16384 B (64 x 128 bf16)
  #pragma unroll
  for (int half_c = 0; half_c < 2; ++half_c) {
    load_w64_async(wo_t + half_c * 64 * 128);
    asm volatile("cp.async.wait_group 0;\n");
    consumerSync();
    float fo[8][4] = {{0}};
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      int k8 = k * 2;
      uint32_t a0, a1, a2, a3;
      ldmatrix_x4(a0, a1, a2, a3, QO_my + swz128(my_row0 + ld_r, k8 + ld_k));
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        uint32_t b0r, b1r;
        ldmatrix_x2(b0r, b1r, W_smem + swz128(j * 8 + wb_r, k8 + wb_k));
        mma_f16_k16(fo[j][0], fo[j][1], fo[j][2], fo[j][3], a0, a1, a2, a3, b0r, b1r);
      }
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      int col = half_c * 64 + j * 8 + t * 2;
      float ob0 = ob ? ob[col]     : 0.0f;
      float ob1 = ob ? ob[col + 1] : 0.0f;
      *reinterpret_cast<__nv_bfloat162*>(out_stg + (my_row0 + g)     * 128 + col) = __floats2bfloat162_rn(fo[j][0] + ob0, fo[j][1] + ob1);
      *reinterpret_cast<__nv_bfloat162*>(out_stg + (my_row0 + g + 8) * 128 + col) = __floats2bfloat162_rn(fo[j][2] + ob0, fo[j][3] + ob1);
    }
    consumerSync();
  }

  // Coalesced uint4 (16-byte = 8 bf16) residual add into pair_out
  const int loc = tid & 127;
  const int r0 = loc >> 4, c8 = loc & 15;
  if (b_my < n) {
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
      int r = it * 8 + r0;
      int qr = q0 + r;
      if (qr < n) {
        size_t idx = tr ? ((size_t)qr * n + b_my) : ((size_t)b_my * n + qr);
        bf16* dst = pair_out + idx * 128 + c8 * 8;
        uint4 ov = *reinterpret_cast<const uint4*>(out_stg + r * 128 + c8 * 8);
        uint4 dv = *reinterpret_cast<const uint4*>(dst);
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
        const __nv_bfloat162* dp = reinterpret_cast<const __nv_bfloat162*>(&dv);
        #pragma unroll
        for (int u = 0; u < 4; ++u) op[u] = __hadd2(op[u], dp[u]);
        *reinterpret_cast<uint4*>(dst) = ov;
      }
    }
  }
#else
  (void)pair_in; (void)pair_out; (void)ln_s; (void)ln_o; (void)wq; (void)wg; (void)gb; (void)wo_t; (void)ob;
  (void)tma; (void)n; (void)tr;
  __trap();
#endif
}

inline bool use(int n) {
  if (n <= 0) return false;
  static const bool ok = [] {
    if (const char* e = getenv("AF3_TRIATTN128_TMA")) if (!atoi(e)) return false;
    int dev = 0, ccMaj = 0, maxSmem = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&ccMaj, cudaDevAttrComputeCapabilityMajor, dev));
    CK(cudaDeviceGetAttribute(&maxSmem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
    return ccMaj >= 9 && maxSmem >= 83968;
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
    triattn128bf16::transpose128K<<<128, 128, 0, STREAM>>>(wv, pk.wv_t);
    triattn128bf16::packBiasWK<<<8, 128, 0, STREAM>>>(wb, pk.wb_t);
    triattn128bf16::transpose128K<<<128, 128, 0, STREAM>>>(wo, pk.wo_t);
  }

  const int n_pad = (n + 63) / 64 * 64;
  const int stride = (n + 63) / 64 * 64;
  half* K_buf = scratch<half>("ta128.k", (size_t)n * 4 * n_pad * 32);
  half* V_buf = scratch<half>("ta128.v", (size_t)n * 4 * n_pad * 32);
  half* B_buf = scratch<half>("ta128.b", (size_t)4 * n * stride);

  static LF_TLS bool attr = false;
  if (!attr) {
    smemAttr(triattn128bf16::kvBias128K, 49152);
    smemAttr(fusedTriAttn128TmaK, 83968);
    attr = true;
  }

  const size_t pairs = (size_t)n * n;
  triattn128bf16::kvBias128K<<<(unsigned)((pairs + 127) / 128), 256, 49152, STREAM>>>(
      pair_in, ln_s, ln_o, wk, pk.wv_t, pk.wb_t, K_buf, V_buf, B_buf, n, n_pad, stride, tr, tr && swapBias);

  TmaParams tp;
  const std::array<uint64_t, 3> kv_dims = { 32, (uint64_t)n_pad, (uint64_t)(n * 4) };
  const std::array<uint64_t, 2> kv_str  = { 32 * 2, (uint64_t)n_pad * 32 * 2 };
  tp.mk = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, K_buf, kv_dims, kv_str, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_64B);
  tp.mv = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, V_buf, kv_dims, kv_str, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_64B);
  tp.mb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, B_buf, { (uint64_t)stride, (uint64_t)n, 4 },
                     { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);

  const int nq = (n + 63) / 64;
  const int nbg = (n + 1) >> 1;
  constexpr int GRP = 4;
  const int n_grp = (nbg + GRP - 1) / GRP;
  dim3 grid((unsigned)(nq * GRP), (unsigned)n_grp);
  fusedTriAttn128TmaK<<<grid, 288, 83968, STREAM>>>(
      pair_in, pair_out, ln_s, ln_o, wq, wg, gb, pk.wo_t, ob, tp, n, tr);
}

#undef TAT_DEVI
}  // namespace triattn128tma
