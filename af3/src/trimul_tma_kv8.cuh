// trimul_tma_kv8.cuh - sm_90+ TMA 8-bit e4m3fn -> 16-bit MMA batched GEMM for TriMul contraction (--no-fp8 path).
// Computes P[c, i, j] = alpha * sum_k A[c, i, k] * B[c, j, k] for c in [0, C), i, j, k in [0, np),
// where A and B are row-major [C, np, np] e4m3fn (np % 64 == 0) and P is row-major [C, np, np] bf16.
// 128x128x64 tile, 8 consumer warps (4x2, 32x64/warp) + 1 TMA producer warp = 288 threads,
// 3-stage TMA ring buffer = 48 KB SMEM -> 2 CTAs/SM on sm_120 (100 KB/SM), 100% 16-bit mma.sync.
// Opt-out via AF3_TRIMUL_KV8=0.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda.h>
#include <array>
#include <cstdint>

namespace trimul_kv8 {

#define TM8_DEVI __device__ __forceinline__

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
TM8_DEVI uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
TM8_DEVI void barInit(uint64_t* b, uint32_t c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(b)), "r"(c) : "memory");
}
TM8_DEVI void barArrive(uint64_t* b) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(su(b)) : "memory");
}
TM8_DEVI void barExpect(uint64_t* b, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" :: "r"(su(b)), "r"(bytes) : "memory");
}
TM8_DEVI void barWait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok)
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(su(b)), "r"(phase) : "memory");
}
TM8_DEVI void tma3(void* dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(su(dst)), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
TM8_DEVI uint32_t unpack_e4m3x2(uint16_t x) {
  uint32_t r;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(x));
  return r;
}
TM8_DEVI void mma_f16_k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
TM8_DEVI void ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];" : "=r"(r0), "=r"(r1) : "r"(su(p)));
}
TM8_DEVI int swz64B_u8(int row, int col16) { return row * 64 + ((col16 ^ ((row >> 1) & 3)) * 16); }
#endif

struct TmaMaps {
  CUtensorMap ma;
  CUtensorMap mb;
};

__global__ void __launch_bounds__(288, 2) tmaE4m3BatchedGemmK(
    const __grid_constant__ TmaMaps tma,
    __nv_bfloat16* __restrict__ C_out,
    int np, int batch, float alpha) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  constexpr int BM = 128, BN = 128, BK = 64, NST = 3;
  constexpr int STAGE_B = 16384;  // 8192 (A[128,64] u8) + 8192 (B[128,64] u8)
  extern __shared__ __align__(1024) char smem[];
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + NST * STAGE_B);
  uint64_t* prod = bars;
  uint64_t* cons = bars + NST;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int bm = blockIdx.x * BM;
  const int bn = blockIdx.y * BN;
  const int b  = blockIdx.z;
  if (bm >= np || bn >= np || b >= batch) return;
  const int nk = np >> 6;  // np is a multiple of 64

  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < NST; ++s) {
      barInit(&prod[s], 1);
      barInit(&cons[s], 256);
    }
  }
  __syncthreads();

  if (warp == 8) {
    if (lane == 0) {
      uint32_t cph[NST] = {0, 0, 0};
      int st = 0;
      for (int kb = 0; kb < nk; ++kb) {
        if (kb >= NST) {
          barWait(&cons[st], cph[st]);
          cph[st] ^= 1;
        }
        char* p = smem + st * STAGE_B;
        barExpect(&prod[st], STAGE_B);
        tma3(p +    0, &tma.ma, &prod[st], kb * BK, bm, b);
        tma3(p + 8192, &tma.mb, &prod[st], kb * BK, bn, b);
        if (++st == NST) st = 0;
      }
    }
    return;
  }

  // Consumer warps 0..7: 4x2 grid (wy = 0..3 -> 32 rows, wx = 0..1 -> 64 cols)
  const int wy = warp >> 1, wx = warp & 1;
  const int r0 = wy * 32, c0 = wx * 64;
  const int g = lane >> 2, t = lane & 3;
  const int ld_r = lane & 15;

  float acc[2][8][4] = {{{0}}};
  uint32_t pph[NST] = {0, 0, 0};
  int st = 0;

  for (int kb = 0; kb < nk; ++kb) {
    int cur = st;
    barWait(&prod[cur], pph[cur]);
    pph[cur] ^= 1;
    if (++st == NST) st = 0;

    const uint8_t* As = reinterpret_cast<const uint8_t*>(smem + cur * STAGE_B);
    const uint8_t* Bs = As + 8192;

    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      // Because both A and B contract over the same 16-element k-block, loading both via ldmatrix_x2
      // maps (k=4t,4t+1) -> low16 and (k=4t+2,4t+3) -> high16 identically for A and B (exact dot product!).
      uint32_t ar[2][4];
      #pragma unroll
      for (int m = 0; m < 2; ++m) {
        uint32_t a_raw0, a_raw1;
        ldmatrix_x2(a_raw0, a_raw1, As + swz64B_u8(r0 + m * 16 + ld_r, ks));
        ar[m][0] = unpack_e4m3x2((uint16_t)(a_raw0 & 0xFFFFu));
        ar[m][1] = unpack_e4m3x2((uint16_t)(a_raw1 & 0xFFFFu));
        ar[m][2] = unpack_e4m3x2((uint16_t)(a_raw0 >> 16));
        ar[m][3] = unpack_e4m3x2((uint16_t)(a_raw1 >> 16));
      }
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        uint32_t b_raw0, b_raw1;
        ldmatrix_x2(b_raw0, b_raw1, Bs + swz64B_u8(c0 + j * 16 + ld_r, ks));
        uint32_t b00 = unpack_e4m3x2((uint16_t)(b_raw0 & 0xFFFFu));
        uint32_t b01 = unpack_e4m3x2((uint16_t)(b_raw0 >> 16));
        uint32_t b10 = unpack_e4m3x2((uint16_t)(b_raw1 & 0xFFFFu));
        uint32_t b11 = unpack_e4m3x2((uint16_t)(b_raw1 >> 16));
        mma_f16_k16(acc[0][j*2+0][0], acc[0][j*2+0][1], acc[0][j*2+0][2], acc[0][j*2+0][3], ar[0][0], ar[0][1], ar[0][2], ar[0][3], b00, b01);
        mma_f16_k16(acc[1][j*2+0][0], acc[1][j*2+0][1], acc[1][j*2+0][2], acc[1][j*2+0][3], ar[1][0], ar[1][1], ar[1][2], ar[1][3], b00, b01);
        mma_f16_k16(acc[0][j*2+1][0], acc[0][j*2+1][1], acc[0][j*2+1][2], acc[0][j*2+1][3], ar[0][0], ar[0][1], ar[0][2], ar[0][3], b10, b11);
        mma_f16_k16(acc[1][j*2+1][0], acc[1][j*2+1][1], acc[1][j*2+1][2], acc[1][j*2+1][3], ar[1][0], ar[1][1], ar[1][2], ar[1][3], b10, b11);
      }
    }
    barArrive(&cons[cur]);
  }

  __nv_bfloat16* C_b = C_out + (size_t)b * np * np;
  #pragma unroll
  for (int m = 0; m < 2; ++m) {
    int rr0 = bm + r0 + m * 16 + g;
    int rr1 = rr0 + 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      int cc = bn + c0 + j * 8 + t * 2;
      if (rr0 < np && cc + 1 < np)
        *reinterpret_cast<__nv_bfloat162*>(C_b + (size_t)rr0 * np + cc) =
            __floats2bfloat162_rn(acc[m][j][0] * alpha, acc[m][j][1] * alpha);
      if (rr1 < np && cc + 1 < np)
        *reinterpret_cast<__nv_bfloat162*>(C_b + (size_t)rr1 * np + cc) =
            __floats2bfloat162_rn(acc[m][j][2] * alpha, acc[m][j][3] * alpha);
    }
  }
#else
  (void)tma; (void)C_out; (void)np; (void)batch; (void)alpha;
  __trap();
#endif
}

inline bool use(int n) {
  if (n < 128) return false;
  static const bool ok = [] {
    if (const char* e = getenv("AF3_TRIMUL_KV8")) if (!atoi(e)) return false;
    int dev = 0, ccMaj = 0, maxSmem = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&ccMaj, cudaDevAttrComputeCapabilityMajor, dev));
    CK(cudaDeviceGetAttribute(&maxSmem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
    return ccMaj >= 9 && maxSmem >= 50176;
  }();
  return ok;
}

inline void contract(int np, int C, float alpha, const __nv_fp8_e4m3* A8, const __nv_fp8_e4m3* B8, __nv_bfloat16* P_bf16) {
  constexpr int SMEM = 3 * 16384 + 1024;
  static LF_TLS bool attr = false;
  if (!attr) {
    smemAttr(tmaE4m3BatchedGemmK, SMEM);
    attr = true;
  }
  TmaMaps tp;
  const std::array<uint64_t, 3> dims = { (uint64_t)np, (uint64_t)np, (uint64_t)C };
  const std::array<uint64_t, 2> str  = { (uint64_t)np, (uint64_t)np * (uint64_t)np };
  tp.ma = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, const_cast<__nv_fp8_e4m3*>(A8), dims, str, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_64B);
  tp.mb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, const_cast<__nv_fp8_e4m3*>(B8), dims, str, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_64B);
  dim3 grid((unsigned)((np + 127) / 128), (unsigned)((np + 127) / 128), (unsigned)C);
  tmaE4m3BatchedGemmK<<<grid, 288, SMEM, STREAM>>>(tp, P_bf16, np, C, alpha);
}

#undef TM8_DEVI
}  // namespace trimul_kv8
