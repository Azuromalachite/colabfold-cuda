// glu256_fp8.cuh - sm_120+ (Blackwell) single-kernel FP8 (m16n8k32 e4m3) C=256 SwiGLU pair transition:
//   out += (silu(LN(x) @ W1a) * (LN(x) @ W1b)) @ W2
// Reads/writes BF16 pair, executes LN(x) -> e4m3, W1 (e4m3 MMA), SwiGLU -> e4m3, W2 (e4m3 MMA) in 48 KB SMEM.
// Opt-out via AF3_GLU256_FP8=0.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cmath>
#include <map>

namespace glu256fp8 {

using bf16 = __nv_bfloat16;

#define G256F8_DEVI __device__ __forceinline__

G256F8_DEVI float silu_fast(float x) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.0f + __expf(-x)));
  return x * r;
}

// 128B-swizzled byte offset for [row, 128] e4m3 (8 chunks of 16B)
G256F8_DEVI int swz128_1b(int row, int c16) { return row * 128 + ((c16 ^ (row & 7)) << 4); }
// 32B-swizzled byte offset for [row, 32] e4m3 (2 chunks of 16B)
G256F8_DEVI int swz32_1b(int row, int c16)  { return row * 32  + ((c16 ^ ((row >> 2) & 1)) << 4); }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
G256F8_DEVI void cp_async_ca_16(void* smem_ptr, const void* gmem_ptr) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(smem_ptr);
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(a), "l"(gmem_ptr) : "memory");
}
G256F8_DEVI void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
G256F8_DEVI void ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
               : "=r"(r0), "=r"(r1) : "r"(a));
}
G256F8_DEVI uint32_t pack_e4m3x2_f32(float a, float b) {
  unsigned short d;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(d) : "f"(b), "f"(a));
  return (uint32_t)d;
}
G256F8_DEVI void mma_e4m3_k32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

// Pack W1 [256, 2*H] (half, row-major) -> wab [H/32, 64, 256] (e4m3, scaled by w1Scale)
__global__ void prepWab8K(const half* __restrict__ w1, uint8_t* __restrict__ wab, int H, float w1Scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  int ch = blockIdx.x, k = threadIdx.x;
  size_t row_off = (size_t)k * (size_t)(2 * H);
  for (int r = 0; r < 32; ++r) {
    int h = ch * 32 + r;
    float a = __half2float(w1[row_off + h]) * w1Scale;
    float b = __half2float(w1[row_off + H + h]) * w1Scale;
    wab[((size_t)ch * 64 + r) * 256 + k]      = (uint8_t)pack_e4m3x2_f32(a, 0.f);
    wab[((size_t)ch * 64 + 32 + r) * 256 + k] = (uint8_t)pack_e4m3x2_f32(b, 0.f);
  }
#else
  (void)w1; (void)wab; (void)H; (void)w1Scale;
#endif
}

// Pack W2 [H, 256] (half, row-major) -> wo_t [H/32, 256, 32] (e4m3, scaled by w2Scale)
// Pre-permuted along the 32-element k axis to match m16n8k32 A-operand packing directly from m16n8k32 D-regs!
__global__ void prepWo8K(const half* __restrict__ w2, uint8_t* __restrict__ wo_t, int H, float w2Scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  int ch = blockIdx.x, n = threadIdx.x;
  for (int b = 0; b < 32; ++b) {
    int orig_r = (b & 16) + ((b & 2) ? 8 : 0) + (((b >> 2) & 3) * 2) + (b & 1);
    float v = __half2float(w2[(size_t)(ch * 32 + orig_r) * 256 + n]) * w2Scale;
    wo_t[((size_t)ch * 256 + n) * 32 + b] = (uint8_t)pack_e4m3x2_f32(v, 0.f);
  }
#else
  (void)w2; (void)wo_t; (void)H; (void)w2Scale;
#endif
}

__global__ void __launch_bounds__(256, 1) gluTrans256Fp8K(
    const bf16* __restrict__ x, const float* __restrict__ ln_s, const float* __restrict__ ln_o,
    const uint8_t* __restrict__ wab, const uint8_t* __restrict__ wo_t,
    bf16* __restrict__ out, size_t M, int H,
    float yScale, float inv1, float hScale, float inv2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  constexpr int BM = 128, CH = 32;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  uint8_t* y_lo = smem_raw;          // 16384 B (128 x 128 e4m3)
  uint8_t* y_hi = smem_raw + 16384;  // 16384 B (128 x 128 e4m3)
  uint8_t* w0   = smem_raw + 32768;  //  8192 B (32 x 256 e4m3, or 256 x 32 e4m3)
  uint8_t* w1   = smem_raw + 40960;  //  8192 B (32 x 256 e4m3)

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const size_t m0 = (size_t)blockIdx.x * BM;
  if (m0 >= M) return;

  // 1. LN(x) -> y_lo, y_hi (e4m3 at yScale)
  {
    const float s0 = ln_s[lane*4+0], s1 = ln_s[lane*4+1], s2 = ln_s[lane*4+2], s3 = ln_s[lane*4+3];
    const float s4 = ln_s[128+lane*4+0], s5 = ln_s[128+lane*4+1], s6 = ln_s[128+lane*4+2], s7 = ln_s[128+lane*4+3];
    const float o0 = ln_o[lane*4+0], o1 = ln_o[lane*4+1], o2 = ln_o[lane*4+2], o3 = ln_o[lane*4+3];
    const float o4 = ln_o[128+lane*4+0], o5 = ln_o[128+lane*4+1], o6 = ln_o[128+lane*4+2], o7 = ln_o[128+lane*4+3];
    const int c16 = lane >> 2, sub4 = (lane & 3) * 4;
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
      uint32_t qlo = pack_e4m3x2_f32((f0*inv*s0+o0)*yScale, (f1*inv*s1+o1)*yScale)
                   | (pack_e4m3x2_f32((f2*inv*s2+o2)*yScale, (f3*inv*s3+o3)*yScale) << 16);
      uint32_t qhi = pack_e4m3x2_f32((f4*inv*s4+o4)*yScale, (f5*inv*s5+o5)*yScale)
                   | (pack_e4m3x2_f32((f6*inv*s6+o6)*yScale, (f7*inv*s7+o7)*yScale) << 16);
      *reinterpret_cast<uint32_t*>(y_lo + swz128_1b(r, c16) + sub4) = qlo;
      *reinterpret_cast<uint32_t*>(y_hi + swz128_1b(r, c16) + sub4) = qhi;
    }
  }

  // Load [32, 256] e4m3 (8192 B = 512 x 16B -> 2 loads/thread for 256 threads)
  const int wr0 = tid >> 3, wc16 = tid & 7;  // wr0 in 0..31, wc16 in 0..7
  auto load_w32 = [&](uint8_t* dst, const uint8_t* src) {
    cp_async_ca_16(dst + swz128_1b(wr0, wc16),        src + (size_t)wr0 * 256 + wc16 * 16);
    cp_async_ca_16(dst + 4096 + swz128_1b(wr0, wc16), src + (size_t)wr0 * 256 + 128 + wc16 * 16);
    asm volatile("cp.async.commit_group;");
  };
  // Load [256, 32] e4m3 (8192 B = 512 x 16B -> 2 loads/thread for 256 threads)
  const int dr0 = tid >> 1, dc16 = tid & 1;  // dr0 in 0..127, dc16 in 0..1
  auto load_wo = [&](uint8_t* dst, const uint8_t* src) {
    cp_async_ca_16(dst + swz32_1b(dr0,       dc16), src + (size_t)dr0 * 32 + dc16 * 16);
    cp_async_ca_16(dst + swz32_1b(dr0 + 128, dc16), src + (size_t)(dr0 + 128) * 32 + dc16 * 16);
    asm volatile("cp.async.commit_group;");
  };

  float acc[32][4];
  #pragma unroll
  for (int j = 0; j < 32; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;

  const int my_row0 = warp * 16;
  const int ld_r = lane & 15, ld_k = lane >> 4;
  const int wb_r = lane & 7,  wb_k = (lane >> 3) & 1;
  const int qm = lane >> 3;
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
    for (int k = 0; k < 8; ++k) {
      const uint8_t* ys = (k < 4) ? y_lo : y_hi;
      const uint8_t* ws = (k < 4) ? w0 : (w0 + 4096);
      int k16 = (k & 3) * 2;
      uint32_t a0, a1, a2, a3;
      ldmatrix_x4(a0, a1, a2, a3, ys + swz128_1b(my_row0 + ld_r, k16 + ld_k));
      #pragma unroll
      for (int n = 0; n < 4; n += 2) {
        uint32_t b0, b1, b2, b3;
        int r = n * 8 + (qm >> 1) * 8 + wb_r;
        ldmatrix_x4(b0, b1, b2, b3, ws + swz128_1b(r, k16 + (qm & 1)));
        mma_e4m3_k32(fa[n][0],     fa[n][1],     fa[n][2],     fa[n][3],     a0, a1, a2, a3, b0, b1);
        mma_e4m3_k32(fa[n + 1][0], fa[n + 1][1], fa[n + 1][2], fa[n + 1][3], a0, a1, a2, a3, b2, b3);
      }
    }
    __syncthreads();
    load_wo(w0, wo_t + (size_t)ch * 256 * 32);
    asm volatile("cp.async.wait_group 1;\n");
    __syncthreads();

    float fb[4][4] = {{0}};
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      const uint8_t* ys = (k < 4) ? y_lo : y_hi;
      const uint8_t* ws = (k < 4) ? w1 : (w1 + 4096);
      int k16 = (k & 3) * 2;
      uint32_t a0, a1, a2, a3;
      ldmatrix_x4(a0, a1, a2, a3, ys + swz128_1b(my_row0 + ld_r, k16 + ld_k));
      #pragma unroll
      for (int n = 0; n < 4; n += 2) {
        uint32_t b0, b1, b2, b3;
        int r = n * 8 + (qm >> 1) * 8 + wb_r;
        ldmatrix_x4(b0, b1, b2, b3, ws + swz128_1b(r, k16 + (qm & 1)));
        mma_e4m3_k32(fb[n][0],     fb[n][1],     fb[n][2],     fb[n][3],     a0, a1, a2, a3, b0, b1);
        mma_e4m3_k32(fb[n + 1][0], fb[n + 1][1], fb[n + 1][2], fb[n + 1][3], a0, a1, a2, a3, b2, b3);
      }
    }
    auto swg = [&](int n, int lo) -> uint32_t {
      float x0 = fa[n][lo ? 2 : 0] * inv1, y0 = fb[n][lo ? 2 : 0] * inv1;
      float x1 = fa[n][lo ? 3 : 1] * inv1, y1 = fb[n][lo ? 3 : 1] * inv1;
      return pack_e4m3x2_f32(silu_fast(x0) * y0 * hScale, silu_fast(x1) * y1 * hScale);
    };
    uint32_t ha0 = swg(0, 0) | (swg(1, 0) << 16);
    uint32_t ha1 = swg(0, 1) | (swg(1, 1) << 16);
    uint32_t ha2 = swg(2, 0) | (swg(3, 0) << 16);
    uint32_t ha3 = swg(2, 1) | (swg(3, 1) << 16);

    __syncthreads();
    if (ch + 1 < n_chunks) load_w32(w1, wab + (size_t)(ch + 1) * 64 * 256);
    if (ch + 1 < n_chunks) { asm volatile("cp.async.wait_group 1;\n"); }
    else { asm volatile("cp.async.wait_group 0;\n"); }
    __syncthreads();

    #pragma unroll
    for (int j = 0; j < 32; j += 2) {
      uint32_t b0, b1, b2, b3;
      int r = j * 8 + (qm >> 1) * 8 + wb_r;
      ldmatrix_x4(b0, b1, b2, b3, w0 + swz32_1b(r, qm & 1));
      mma_e4m3_k32(acc[j][0],     acc[j][1],     acc[j][2],     acc[j][3],     ha0, ha1, ha2, ha3, b0, b1);
      mma_e4m3_k32(acc[j + 1][0], acc[j + 1][1], acc[j + 1][2], acc[j + 1][3], ha0, ha1, ha2, ha3, b2, b3);
    }
    uint8_t* tmp = w0; w0 = w1; w1 = tmp;
  }

  __syncthreads();
  // Stage BF16 output in smem_raw [128, 256] (64 KB doesn't fit in 48 KB! Stage 64 rows at a time or write directly!)
  // Direct coalesced BF16 residual add: each lane writes 2 bf16s (4B) at (my_row0 + g, j*8 + t*2) — 256 threads x 32 iters!
  // Actually 48 KB holds 96 rows of 256 bf16, or 128 rows of 128 bf16 (half-width pass x 2 = 100% coalesced uint4!).
  bf16* stg = reinterpret_cast<bf16*>(smem_raw);  // 32768 B = [128, 128] bf16
  #pragma unroll
  for (int half_w = 0; half_w < 2; ++half_w) {
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
      int jj = half_w * 16 + j;
      int c = j * 8 + t * 2;
      *reinterpret_cast<__nv_bfloat162*>(stg + (my_row0 + g) * 128 + c)     = __floats2bfloat162_rn(acc[jj][0] * inv2, acc[jj][1] * inv2);
      *reinterpret_cast<__nv_bfloat162*>(stg + (my_row0 + g + 8) * 128 + c) = __floats2bfloat162_rn(acc[jj][2] * inv2, acc[jj][3] * inv2);
    }
    __syncthreads();
    const int r0 = tid >> 4, c8 = tid & 15;  // 16 rows x 16 chunks of 8 bf16 = 128 cols
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
      int r = it * 16 + r0;
      if (m0 + r < M) {
        size_t goff = (m0 + r) * 256 + half_w * 128 + c8 * 8;
        uint4 ov = *reinterpret_cast<const uint4*>(stg + r * 128 + c8 * 8);
        uint4 dv = *reinterpret_cast<const uint4*>(out + goff);
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
        const __nv_bfloat162* dp = reinterpret_cast<const __nv_bfloat162*>(&dv);
        #pragma unroll
        for (int u = 0; u < 4; ++u) op[u] = __hadd2(op[u], dp[u]);
        *reinterpret_cast<uint4*>(out + goff) = ov;
      }
    }
    if (half_w == 0) __syncthreads();
  }
#else
  (void)x; (void)ln_s; (void)ln_o; (void)wab; (void)wo_t; (void)out; (void)M; (void)H;
  (void)yScale; (void)inv1; (void)hScale; (void)inv2;
  __trap();
#endif
}

inline bool use(int C, int I) {
  if (C != 256 || I <= 0 || (I & 31) != 0) return false;
  static const bool ok = [] {
    if (const char* e = getenv("AF3_GLU256_FP8")) if (!atoi(e)) return false;
    int dev = 0, ccMaj = 0, maxSmem = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&ccMaj, cudaDevAttrComputeCapabilityMajor, dev));
    CK(cudaDeviceGetAttribute(&maxSmem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
    return ccMaj >= 12 && maxSmem >= 49152;
  }();
  return ok;
}

struct Packed { uint8_t* wab = nullptr; uint8_t* wo = nullptr; float w1s = 1.f; float w2s = 1.f; };

inline void run(const bf16* x, const float* ln_s, const float* ln_o,
                const half* w1, const half* w2, bf16* out, size_t rows, int I) {
  static std::map<const half*, Packed> cache;
  static const bool hook = (FORGET_HOOKS.push_back([] { cache.clear(); }), true);
  (void)hook;
  auto& pk = cache[w1];
  if (!pk.wab) {
    const float mx1 = tri90::absMaxH(w1, (size_t)2 * I * 256);
    const float mx2 = tri90::absMaxH(w2, (size_t)I * 256);
    pk.w1s = mx1 > 0.f ? exp2f(floorf(log2f(448.f / mx1))) : 1.f;
    pk.w2s = mx2 > 0.f ? exp2f(floorf(log2f(448.f / mx2))) : 1.f;
    pk.wab = tri90_wpool8((size_t)2 * I * 256);
    pk.wo  = tri90_wpool8((size_t)I * 256);
    prepWab8K<<<I / 32, 256, 0, STREAM>>>(w1, pk.wab, I, pk.w1s);
    prepWo8K<<<I / 32, 256, 0, STREAM>>>(w2, pk.wo, I, pk.w2s);
  }
  static LF_TLS bool attr = false;
  if (!attr) { smemAttr(gluTrans256Fp8K, 49152); attr = true; }
  constexpr float yScale = 8.0f;
  constexpr float hScale = 2.0f;
  const float inv1 = 1.0f / (yScale * pk.w1s);
  const float inv2 = 1.0f / (hScale * pk.w2s);
  gluTrans256Fp8K<<<(unsigned)((rows + 127) / 128), 256, 49152, STREAM>>>(
      x, ln_s, ln_o, pk.wab, pk.wo, out, rows, I, yScale, inv1, hScale, inv2);
}

#undef G256F8_DEVI
}  // namespace glu256fp8
