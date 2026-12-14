// glu256_bf16.cuh - single-kernel exact C=256 SwiGLU pair transition (sm_80+, non-Hopper):
//   out += (silu(LN(x) @ W1a) * (LN(x) @ W1b)) @ W2
// Reads/writes BF16 pair, executes LN(x), W1, SwiGLU, W2 in FP16 MMA with FP32 accumulation
// (preserves full 10-bit mantissa of FP16 weights W1/W2 and hidden states h, 0 h_smem, 96 KB SMEM).
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <map>

namespace glu256bf16 {

using bf16 = __nv_bfloat16;

#define G256_DEVI __device__ __forceinline__

G256_DEVI float silu_fast(float x) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.0f + __expf(-x)));
  return x * r;
}

G256_DEVI int swz128_2b(int row, int col8) { return row * 128 + ((col8 ^ (row & 7)) * 8); }
G256_DEVI int swz32_2b(int row, int col8)  { return row * 32  + ((col8 ^ (row & 3)) * 8); }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
G256_DEVI void cp_async_ca_16(void* smem_ptr, const void* gmem_ptr) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(smem_ptr);
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(a), "l"(gmem_ptr) : "memory");
}
G256_DEVI void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
G256_DEVI void ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
               : "=r"(r0), "=r"(r1) : "r"(a));
}
G256_DEVI void mma_f16_k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

// Pack W1 [256, 2*H] (half, row-major) -> wab [H/32, 64, 256] (half, lossless)
__global__ void prepWabK(const half* __restrict__ w1, half* __restrict__ wab, int H) {
  int ch = blockIdx.x, k = threadIdx.x;
  size_t row_off = (size_t)k * (size_t)(2 * H);
  for (int r = 0; r < 32; ++r) {
    int h = ch * 32 + r;
    wab[((size_t)ch * 64 + r) * 256 + k]      = w1[row_off + h];
    wab[((size_t)ch * 64 + 32 + r) * 256 + k] = w1[row_off + H + h];
  }
}

// Pack W2 [H, 256] (half, row-major) -> wo_t [H/32, 256, 32] (half, lossless)
__global__ void prepWoK(const half* __restrict__ w2, half* __restrict__ wo_t, int H) {
  int ch = blockIdx.x, n = threadIdx.x;
  for (int r = 0; r < 32; ++r) {
    wo_t[((size_t)ch * 256 + n) * 32 + r] = w2[(size_t)(ch * 32 + r) * 256 + n];
  }
}

__global__ void __launch_bounds__(256, 1) gluTrans256Bf16K(
    const bf16* __restrict__ x, const float* __restrict__ ln_s, const float* __restrict__ ln_o,
    const half* __restrict__ wab, const half* __restrict__ wo_t,
    bf16* __restrict__ out, size_t M, int H) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int BM = 128, CH = 32;
  extern __shared__ char smem_raw[];
  half* y_lo = reinterpret_cast<half*>(smem_raw);          // 32768 B (128 x 128)
  half* y_hi = reinterpret_cast<half*>(smem_raw + 32768);  // 32768 B (128 x 128)
  half* w0   = reinterpret_cast<half*>(smem_raw + 65536);  // 16384 B (32 x 256)
  half* w1   = reinterpret_cast<half*>(smem_raw + 81920);  // 16384 B (32 x 256)

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const size_t m0 = (size_t)blockIdx.x * BM;
  if (m0 >= M) return;

  // 1. LN(x) -> y_lo, y_hi (FP16, 10-bit mantissa)
  {
    const float s0 = ln_s[lane*4+0], s1 = ln_s[lane*4+1], s2 = ln_s[lane*4+2], s3 = ln_s[lane*4+3];
    const float s4 = ln_s[128+lane*4+0], s5 = ln_s[128+lane*4+1], s6 = ln_s[128+lane*4+2], s7 = ln_s[128+lane*4+3];
    const float o0 = ln_o[lane*4+0], o1 = ln_o[lane*4+1], o2 = ln_o[lane*4+2], o3 = ln_o[lane*4+3];
    const float o4 = ln_o[128+lane*4+0], o5 = ln_o[128+lane*4+1], o6 = ln_o[128+lane*4+2], o7 = ln_o[128+lane*4+3];
    const int col8 = lane >> 1, half4 = (lane & 1) * 4;
    #pragma unroll 4
    for (int i = 0; i < 16; ++i) {
      int r = warp * 16 + i;
      float f0=0, f1=0, f2=0, f3=0, f4=0, f5=0, f6=0, f7=0;
      if (m0 + r < M) {
        uint2 v0 = *reinterpret_cast<const uint2*>(x + (m0 + r) * 256 + lane * 4);
        uint2 v1 = *reinterpret_cast<const uint2*>(x + (m0 + r) * 256 + 128 + lane * 4);
        float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v0.x));
        float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v0.y));
        float2 c = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v1.x));
        float2 d = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v1.y));
        f0=a.x; f1=a.y; f2=b.x; f3=b.y; f4=c.x; f5=c.y; f6=d.x; f7=d.y;
      }
      float sum = (f0+f1+f2+f3) + (f4+f5+f6+f7);
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, off);
      float mean = sum * (1.0f / 256.0f);
      f0-=mean; f1-=mean; f2-=mean; f3-=mean; f4-=mean; f5-=mean; f6-=mean; f7-=mean;
      float var = (f0*f0+f1*f1+f2*f2+f3*f3) + (f4*f4+f5*f5+f6*f6+f7*f7);
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) var += __shfl_xor_sync(0xffffffff, var, off);
      float inv = rsqrtf(var * (1.0f / 256.0f) + 1e-5f);
      half2 b0 = __floats2half2_rn(f0*inv*s0+o0, f1*inv*s1+o1);
      half2 b1 = __floats2half2_rn(f2*inv*s2+o2, f3*inv*s3+o3);
      half2 b2 = __floats2half2_rn(f4*inv*s4+o4, f5*inv*s5+o5);
      half2 b3 = __floats2half2_rn(f6*inv*s6+o6, f7*inv*s7+o7);
      *reinterpret_cast<uint2*>(y_lo + swz128_2b(r, col8) + half4) = {*reinterpret_cast<uint32_t*>(&b0), *reinterpret_cast<uint32_t*>(&b1)};
      *reinterpret_cast<uint2*>(y_hi + swz128_2b(r, col8) + half4) = {*reinterpret_cast<uint32_t*>(&b2), *reinterpret_cast<uint32_t*>(&b3)};
    }
  }

  const int wr0 = tid >> 4, wc8 = tid & 15;
  auto load_w32 = [&](half* dst, const half* src) {
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
      int r = it * 16 + wr0;
      cp_async_ca_16(dst + swz128_2b(r, wc8),        src + (size_t)r * 256 + wc8 * 8);
      cp_async_ca_16(dst + 4096 + swz128_2b(r, wc8), src + (size_t)r * 256 + 128 + wc8 * 8);
    }
    asm volatile("cp.async.commit_group;");
  };
  const int dr0 = tid >> 2, dc8 = tid & 3;
  auto load_wo = [&](half* dst, const half* src) {
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
      int r = it * 64 + dr0;
      cp_async_ca_16(dst + swz32_2b(r, dc8), src + (size_t)r * 32 + dc8 * 8);
    }
    asm volatile("cp.async.commit_group;");
  };

  float acc[32][4];
  #pragma unroll
  for (int j = 0; j < 32; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;

  const int my_row0 = warp * 16;
  const int ld_r = lane & 15, ld_k = lane >> 4;
  const int wb_r = lane & 7,  wb_k = (lane >> 3) & 1;
  const int g = lane >> 2, t = lane & 3;
  __syncthreads();

  const int n_chunks = H / CH;
  load_w32(w0, wab);
  for (int ch = 0; ch < n_chunks; ++ch) {
    load_w32(w1, wab + ((size_t)ch * 64 + 32) * 256);
    asm volatile("cp.async.wait_group 1;\n");
    __syncthreads();

    float fa[4][4] = {{0}};
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
      const half* ys = (k < 8) ? y_lo : y_hi;
      const half* ws = (k < 8) ? w0 : (w0 + 4096);
      int k8 = (k & 7) * 2;
      uint32_t a0, a1, a2, a3;
      ldmatrix_x4(a0, a1, a2, a3, ys + swz128_2b(my_row0 + ld_r, k8 + ld_k));
      #pragma unroll
      for (int n = 0; n < 4; ++n) {
        uint32_t b0, b1;
        ldmatrix_x2(b0, b1, ws + swz128_2b(n * 8 + wb_r, k8 + wb_k));
        mma_f16_k16(fa[n][0], fa[n][1], fa[n][2], fa[n][3], a0, a1, a2, a3, b0, b1);
      }
    }
    __syncthreads();
    load_wo(w0, wo_t + (size_t)ch * 256 * 32);
    asm volatile("cp.async.wait_group 1;\n");
    __syncthreads();

    float fb[4][4] = {{0}};
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
      const half* ys = (k < 8) ? y_lo : y_hi;
      const half* ws = (k < 8) ? w1 : (w1 + 4096);
      int k8 = (k & 7) * 2;
      uint32_t a0, a1, a2, a3;
      ldmatrix_x4(a0, a1, a2, a3, ys + swz128_2b(my_row0 + ld_r, k8 + ld_k));
      #pragma unroll
      for (int n = 0; n < 4; ++n) {
        uint32_t b0, b1;
        ldmatrix_x2(b0, b1, ws + swz128_2b(n * 8 + wb_r, k8 + wb_k));
        mma_f16_k16(fb[n][0], fb[n][1], fb[n][2], fb[n][3], a0, a1, a2, a3, b0, b1);
      }
    }
    half2 h00 = __floats2half2_rn(silu_fast(fa[0][0])*fb[0][0], silu_fast(fa[0][1])*fb[0][1]);
    half2 h01 = __floats2half2_rn(silu_fast(fa[0][2])*fb[0][2], silu_fast(fa[0][3])*fb[0][3]);
    half2 h10 = __floats2half2_rn(silu_fast(fa[1][0])*fb[1][0], silu_fast(fa[1][1])*fb[1][1]);
    half2 h11 = __floats2half2_rn(silu_fast(fa[1][2])*fb[1][2], silu_fast(fa[1][3])*fb[1][3]);
    half2 h20 = __floats2half2_rn(silu_fast(fa[2][0])*fb[2][0], silu_fast(fa[2][1])*fb[2][1]);
    half2 h21 = __floats2half2_rn(silu_fast(fa[2][2])*fb[2][2], silu_fast(fa[2][3])*fb[2][3]);
    half2 h30 = __floats2half2_rn(silu_fast(fa[3][0])*fb[3][0], silu_fast(fa[3][1])*fb[3][1]);
    half2 h31 = __floats2half2_rn(silu_fast(fa[3][2])*fb[3][2], silu_fast(fa[3][3])*fb[3][3]);
    uint32_t ha0 = *reinterpret_cast<uint32_t*>(&h00), ha1 = *reinterpret_cast<uint32_t*>(&h01);
    uint32_t ha2 = *reinterpret_cast<uint32_t*>(&h10), ha3 = *reinterpret_cast<uint32_t*>(&h11);
    uint32_t hb0 = *reinterpret_cast<uint32_t*>(&h20), hb1 = *reinterpret_cast<uint32_t*>(&h21);
    uint32_t hb2 = *reinterpret_cast<uint32_t*>(&h30), hb3 = *reinterpret_cast<uint32_t*>(&h31);

    __syncthreads();
    if (ch + 1 < n_chunks) load_w32(w1, wab + (size_t)(ch + 1) * 64 * 256);
    if (ch + 1 < n_chunks) { asm volatile("cp.async.wait_group 1;\n"); }
    else { asm volatile("cp.async.wait_group 0;\n"); }
    __syncthreads();

    #pragma unroll
    for (int j = 0; j < 32; ++j) {
      uint32_t b0, b1, b2, b3;
      ldmatrix_x2(b0, b1, w0 + swz32_2b(j * 8 + wb_r, wb_k));
      ldmatrix_x2(b2, b3, w0 + swz32_2b(j * 8 + wb_r, 2 + wb_k));
      mma_f16_k16(acc[j][0], acc[j][1], acc[j][2], acc[j][3], ha0, ha1, ha2, ha3, b0, b1);
      mma_f16_k16(acc[j][0], acc[j][1], acc[j][2], acc[j][3], hb0, hb1, hb2, hb3, b2, b3);
    }
    half* tmp = w0; w0 = w1; w1 = tmp;
  }

  __syncthreads();
  bf16* stg = reinterpret_cast<bf16*>(smem_raw);
  #pragma unroll
  for (int j = 0; j < 32; ++j) {
    int c = j * 8 + t * 2;
    *reinterpret_cast<__nv_bfloat162*>(stg + (my_row0 + g) * 256 + c)     = __floats2bfloat162_rn(acc[j][0], acc[j][1]);
    *reinterpret_cast<__nv_bfloat162*>(stg + (my_row0 + g + 8) * 256 + c) = __floats2bfloat162_rn(acc[j][2], acc[j][3]);
  }
  __syncthreads();
  {
    const int r0 = tid >> 5, c8 = tid & 31;
    #pragma unroll
    for (int it = 0; it < 16; ++it) {
      int r = it * 8 + r0;
      if (m0 + r < M) {
        uint4 ov = *reinterpret_cast<const uint4*>(stg + r * 256 + c8 * 8);
        uint4 dv = *reinterpret_cast<const uint4*>(out + (m0 + r) * 256 + c8 * 8);
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
        const __nv_bfloat162* dp = reinterpret_cast<const __nv_bfloat162*>(&dv);
        #pragma unroll
        for (int u = 0; u < 4; ++u) op[u] = __hadd2(op[u], dp[u]);
        *reinterpret_cast<uint4*>(out + (m0 + r) * 256 + c8 * 8) = ov;
      }
    }
  }
#else
  (void)x; (void)ln_s; (void)ln_o; (void)wab; (void)wo_t; (void)out; (void)M; (void)H;
  __trap();
#endif
}

inline bool use(int C, int I) {
  if (C != 256 || I <= 0 || (I & 31) != 0) return false;
  static const bool ok = [] {
    if (const char* e = getenv("AF3_GLU256_BF16")) if (!atoi(e)) return false;
    int dev = 0, ccMaj = 0, maxSmem = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&ccMaj, cudaDevAttrComputeCapabilityMajor, dev));
    CK(cudaDeviceGetAttribute(&maxSmem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
    return ccMaj >= 8 && ccMaj != 9 && maxSmem >= 98304;
  }();
  return ok;
}

struct Packed { half* wab = nullptr; half* wo = nullptr; };

inline void run(const bf16* x, const float* ln_s, const float* ln_o,
                const half* w1, const half* w2, bf16* out, size_t rows, int I) {
  static std::map<const half*, Packed> cache;
  static const bool hook = (FORGET_HOOKS.push_back([] { cache.clear(); }), true);
  (void)hook;
  auto& pk = cache[w1];
  if (!pk.wab) {
    pk.wab = wpool<half>((size_t)2 * I * 256);
    pk.wo  = wpool<half>((size_t)I * 256);
    prepWabK<<<I / 32, 256, 0, STREAM>>>(w1, pk.wab, I);
    prepWoK<<<I / 32, 256, 0, STREAM>>>(w2, pk.wo, I);
  }
  static LF_TLS bool attr = false;
  if (!attr) { smemAttr(gluTrans256Bf16K, 98304); attr = true; }
  gluTrans256Bf16K<<<(unsigned)((rows + 127) / 128), 256, 98304, STREAM>>>(
      x, ln_s, ln_o, pk.wab, pk.wo, out, rows, I);
}

#undef G256_DEVI
}  // namespace glu256bf16
