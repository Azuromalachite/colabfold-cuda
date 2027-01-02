// tmpl90.cuh - Hopper (sm_90a) fused 64-channel template entry & exit projections with resident 16 KB weights.
// - entryProj64<Pad>: pair BF16 [pairs, 128] -> LN -> FP16 * W_zProj [128, 64] (wgmma m64n64k16.f32.f16.f16)
//   + row[j] + col[i] -> out (Pad=true: duplicated BF16 [pairs, 128]; Pad=false: FP32 [pairs, 64]).
// - exitProj64<InT, Stride>: act [pairs, Stride] -> LN(64) -> repeat -> ReLU(divisor) -> FP16 * W_outLinear [64, 128]
//   (wgmma m64n128k16.f32.f16.f16) -> residual add into pair BF16 [pairs, 128]. (--approx gated for FP16 matmul input)
#pragma once
#include "kshard.h"
#include "tr90_ptx.cuh"

namespace tmpl90 {

#if LF_TR90
template <int OFFA, int OFFB>
TR90_DEVI void mmaSS128_0(float (&d)[64], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  asm volatile(
    "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %64, %68;\nadd.u32 lb, %66, %69;\n"
    "mov.b64 da, {la, %65};\nmov.b64 db, {lb, %67};\n"
    "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, da, db, 0, 1, 1, 0, 0;\n}\n"
    : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]), "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]), "=f"(d[40]), "=f"(d[41]), "=f"(d[42]), "=f"(d[43]), "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47]), "=f"(d[48]), "=f"(d[49]), "=f"(d[50]), "=f"(d[51]), "=f"(d[52]), "=f"(d[53]), "=f"(d[54]), "=f"(d[55]), "=f"(d[56]), "=f"(d[57]), "=f"(d[58]), "=f"(d[59]), "=f"(d[60]), "=f"(d[61]), "=f"(d[62]), "=f"(d[63])
    : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
}
template <int OFFA, int OFFB>
TR90_DEVI void mmaSS128(float (&d)[64], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  asm volatile(
    "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %64, %68;\nadd.u32 lb, %66, %69;\n"
    "mov.b64 da, {la, %65};\nmov.b64 db, {lb, %67};\n"
    "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, da, db, 1, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
}
TR90_DEVI uint32_t packH2(float a, float b) {
  uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(b), "f"(a)); return r;
}
#endif

// Fused template entry: pair BF16 [pairs, 128] -> LN(128) -> FP16 * W_zProj [128, 64] + optional (row[j] + col[i])
// -> OutMode=0: FP32 [pairs, 64]; OutMode=1: duplicated BF16 [pairs, 128]; OutMode=2: native BF16 [pairs, 64].
// 256 threads (2 WGs), ~49 KB SMEM.
template <int OutMode>
__global__ void __launch_bounds__(256, 2)
entryProj64K(const __nv_bfloat16* __restrict__ pair, const float* __restrict__ gamma, const float* __restrict__ beta,
             const half* __restrict__ wKM, const float* __restrict__ row, const float* __restrict__ col,
             void* __restrict__ out, int n, int tiles)
#if LF_OWN(1)
{
#if LF_TR90
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sW = smem;                               // 16,384 B: [2 k-slabs][64 n-rows][128 B] 128B swizzled
  uint8_t* sX = smem + 16384;                       // 32,768 B: [2 WGs][2 k-slabs][64 m-rows][128 B] 128B swizzled
  float* sG = reinterpret_cast<float*>(smem + 49152);
  float* sB = sG + 128;
  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int l16 = lane & 15, half_ = lane >> 4, g = lane >> 2, q = lane & 3;
  // Load resident 16 KB K-major W [64 n][128 k] into 128B-swizzled sW (4 uint4 loads per thread)
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int idx = tid + it * 256;                // 0..1023 (16B chunks)
    const int nr = idx >> 4;                       // 0..63
    const int kc = idx & 15;                       // 0..15 (8 FP16 each)
    const int ks = kc >> 3, cc = kc & 7;
    const uint4 wv = reinterpret_cast<const uint4*>(wKM)[idx];
    *reinterpret_cast<uint4*>(sW + ks * 8192 + nr * 128 + ((cc ^ (nr & 7)) << 4)) = wv;
  }
  if (tid < 128) { sG[tid] = gamma[tid]; sB[tid] = beta[tid]; }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  float gm[8], bt[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) { gm[e] = sG[8 * l16 + e]; bt[e] = sB[8 * l16 + e]; }

  uint8_t* sXwg = sX + wg * 16384;
  const uint64_t da = tr90::desc(tr90::su(sXwg));
  const uint64_t db = tr90::desc(tr90::su(sW));
  const uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32);
  const uint32_t blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
  const size_t total = (size_t)n * n;
  const int kSlab = l16 >> 3, colChunk = l16 & 7;

  for (int tile = (int)blockIdx.x; tile < tiles; tile += (int)gridDim.x) {
    const size_t rowBase = (size_t)tile * 128 + (size_t)wg * 64;
    if (rowBase >= total) continue;
    // Step 1: Coalesced BF16 load -> FP32 LayerNorm(128) -> FP16 swizzled SMEM store (16 rows per warp, 2 rows/iter)
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int rLoc = wiw * 16 + it * 2 + half_;
      const size_t rGlob = rowBase + (size_t)rLoc;
      uint4 outH = make_uint4(0u, 0u, 0u, 0u);
      float v[8], s = 0.f, ss = 0.f;
      if (rGlob < total) {
        const uint4 raw = reinterpret_cast<const uint4*>(pair + rGlob * 128)[l16];
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 f = __bfloat1622float2(b2[e]);
          v[2 * e] = f.x; v[2 * e + 1] = f.y;
          s += f.x + f.y; ss += f.x * f.x + f.y * f.y;
        }
      }
#pragma unroll
      for (int o = 8; o; o >>= 1) {
        s += __shfl_xor_sync(~0u, s, o, 16);
        ss += __shfl_xor_sync(~0u, ss, o, 16);
      }
      if (rGlob < total) {
        const float mean = s / 128.f, var = ss / 128.f - mean * mean + 1e-5f, inv = rsqrtf(var <= 0.f ? 1e-5f : var);
        uint32_t* h2 = reinterpret_cast<uint32_t*>(&outH);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float y0 = (v[2 * e] - mean) * inv * gm[2 * e] + bt[2 * e];
          const float y1 = (v[2 * e + 1] - mean) * inv * gm[2 * e + 1] + bt[2 * e + 1];
          h2[e] = packH2(y0, y1);
        }
      }
      *reinterpret_cast<uint4*>(sXwg + kSlab * 8192 + rLoc * 128 + ((colChunk ^ (rLoc & 7)) << 4)) = outH;
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    tr90::barSync(1 + wg);

    // Step 2: wgmma m64n64k16.f32.f16.f16 over K=128 (8 steps)
    float acc[32];
    tr90::wgFence();
    tr90::mmaSS0<0, 0>(acc, alo, ahi, blo, bhi);
    tr90::mmaSS<32, 32>(acc, alo, ahi, blo, bhi);
    tr90::mmaSS<64, 64>(acc, alo, ahi, blo, bhi);
    tr90::mmaSS<96, 96>(acc, alo, ahi, blo, bhi);
    tr90::mmaSS<8192 + 0, 8192 + 0>(acc, alo, ahi, blo, bhi);
    tr90::mmaSS<8192 + 32, 8192 + 32>(acc, alo, ahi, blo, bhi);
    tr90::mmaSS<8192 + 64, 8192 + 64>(acc, alo, ahi, blo, bhi);
    tr90::mmaSS<8192 + 96, 8192 + 96>(acc, alo, ahi, blo, bhi);
    tr90::wgCommit();
    tr90::wgWait0();
    tr90::fenceF(acc);

    // Step 3: Add optional (row[j] + col[i]) in FP32, stage into free sXwg (0 bank conflicts), and stream coalesced uint4 stores
    const int tidWg = tid & 127;
    const int r0Loc = wiw * 16 + g, r1Loc = r0Loc + 8;
    const size_t r0 = rowBase + (size_t)r0Loc, r1 = rowBase + (size_t)r1Loc;
    const int i0 = (r0 < total) ? (int)(r0 / (size_t)n) : 0;
    const int j0 = (r0 < total) ? (int)(r0 - (size_t)i0 * (size_t)n) : 0;
    const int i1 = (r1 < total) ? (int)(r1 / (size_t)n) : 0;
    const int j1 = (r1 < total) ? (int)(r1 - (size_t)i1 * (size_t)n) : 0;
    tr90::barSync(1 + wg);
    if constexpr (OutMode == 1 || OutMode == 2) {
      __nv_bfloat16* sOutB = reinterpret_cast<__nv_bfloat16*>(sXwg);
#pragma unroll
      for (int nb = 0; nb < 8; ++nb) {
        const int c0 = 8 * nb + 2 * q;
        const int snb = nb ^ g;
        if (r0 < total) {
          float v0 = acc[4 * nb], v1 = acc[4 * nb + 1];
          if (row) {
            const float2 rv = *reinterpret_cast<const float2*>(row + (size_t)j0 * 64 + c0);
            const float2 cv = *reinterpret_cast<const float2*>(col + (size_t)i0 * 64 + c0);
            v0 += (rv.x + cv.x); v1 += (rv.y + cv.y);
          }
          *reinterpret_cast<__nv_bfloat162*>(sOutB + r0Loc * 64 + snb * 8 + 2 * q) = __floats2bfloat162_rn(v0, v1);
        }
        if (r1 < total) {
          float v0 = acc[4 * nb + 2], v1 = acc[4 * nb + 3];
          if (row) {
            const float2 rv = *reinterpret_cast<const float2*>(row + (size_t)j1 * 64 + c0);
            const float2 cv = *reinterpret_cast<const float2*>(col + (size_t)i1 * 64 + c0);
            v0 += (rv.x + cv.x); v1 += (rv.y + cv.y);
          }
          *reinterpret_cast<__nv_bfloat162*>(sOutB + r1Loc * 64 + snb * 8 + 2 * q) = __floats2bfloat162_rn(v0, v1);
        }
      }
      tr90::barSync(1 + wg);
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int idx = tidWg + it * 128;
        const int r = idx >> 3;
        const size_t rGlob = rowBase + (size_t)r;
        if (rGlob < total) {
          const int nb = idx & 7;
          const int snb = nb ^ (r & 7);
          const uint4 bv = *reinterpret_cast<const uint4*>(sOutB + r * 64 + snb * 8);
          if constexpr (OutMode == 1) {
            uint4* dst = reinterpret_cast<uint4*>(out) + rGlob * 16;
            dst[nb] = bv;
            dst[8 + nb] = bv;
          } else {
            reinterpret_cast<uint4*>(out)[rGlob * 8 + nb] = bv;
          }
        }
      }
    } else {
      float* sOutF = reinterpret_cast<float*>(sXwg);
#pragma unroll
      for (int nb = 0; nb < 8; ++nb) {
        const int c0 = 8 * nb + 2 * q;
        const int snb = nb ^ g;
        if (r0 < total) {
          float v0 = acc[4 * nb], v1 = acc[4 * nb + 1];
          if (row) {
            const float2 rv = *reinterpret_cast<const float2*>(row + (size_t)j0 * 64 + c0);
            const float2 cv = *reinterpret_cast<const float2*>(col + (size_t)i0 * 64 + c0);
            v0 += (rv.x + cv.x); v1 += (rv.y + cv.y);
          }
          *reinterpret_cast<float2*>(sOutF + r0Loc * 64 + snb * 8 + 2 * q) = make_float2(v0, v1);
        }
        if (r1 < total) {
          float v0 = acc[4 * nb + 2], v1 = acc[4 * nb + 3];
          if (row) {
            const float2 rv = *reinterpret_cast<const float2*>(row + (size_t)j1 * 64 + c0);
            const float2 cv = *reinterpret_cast<const float2*>(col + (size_t)i1 * 64 + c0);
            v0 += (rv.x + cv.x); v1 += (rv.y + cv.y);
          }
          *reinterpret_cast<float2*>(sOutF + r1Loc * 64 + snb * 8 + 2 * q) = make_float2(v0, v1);
        }
      }
      tr90::barSync(1 + wg);
#pragma unroll
      for (int it = 0; it < 8; ++it) {
        const int idx = tidWg + it * 128;
        const int r = idx >> 4;
        const size_t rGlob = rowBase + (size_t)r;
        if (rGlob < total) {
          const int k4 = idx & 15;
          const int nb = k4 >> 1, sub = k4 & 1;
          const int snb = nb ^ (r & 7);
          const float4 fv = *reinterpret_cast<const float4*>(sOutF + r * 64 + snb * 8 + sub * 4);
          reinterpret_cast<float4*>(out)[rGlob * 16 + k4] = fv;
        }
      }
    }
    tr90::barSync(1 + wg);
  }
#endif
}
#else
;
#endif

// Fused template exit: act [pairs, Stride] -> LN(64) -> repeat -> ReLU(divisor) -> FP16 * W_outLinear [64, 128]
// -> residual add into pair BF16 [pairs, 128].
// 256 threads (2 WGs), ~33 KB SMEM.
template <class InT, int Stride>
__global__ void __launch_bounds__(256, 2)
exitProj64K(const InT* __restrict__ in, const float* __restrict__ scale, const float* __restrict__ offset,
            const half* __restrict__ wKM, __nv_bfloat16* __restrict__ pair, size_t pairs,
            float repeat, float divisor, int tiles)
#if LF_OWN(1)
{
#if LF_TR90
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sW = smem;                               // 16,384 B: [128 n-rows][128 B (64 FP16)] 128B swizzled
  uint8_t* sX = smem + 16384;                       // 32,768 B: [2 WGs][16,384 B] (8 KB FP16 input / 16 KB FP32 staging)
  float* sG = reinterpret_cast<float*>(smem + 49152);
  float* sB = sG + 64;
  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int l8 = lane & 7, q4 = lane >> 3, g = lane >> 2, q = lane & 3;
  // Load resident 16 KB K-major W [128 n][64 k] into 128B-swizzled sW (4 uint4 loads per thread)
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int idx = tid + it * 256;                // 0..1023
    const int nr = idx >> 3;                       // 0..127
    const int cc = idx & 7;                        // 0..7 (8 FP16 each)
    const uint4 wv = reinterpret_cast<const uint4*>(wKM)[idx];
    *reinterpret_cast<uint4*>(sW + nr * 128 + ((cc ^ (nr & 7)) << 4)) = wv;
  }
  if (tid < 64) { sG[tid] = scale[tid]; sB[tid] = offset[tid]; }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();

  uint8_t* sXwg = sX + wg * 16384;
  const uint64_t da = tr90::desc(tr90::su(sXwg));
  const uint64_t db = tr90::desc(tr90::su(sW));
  const uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32);
  const uint32_t blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);

  for (int tile = (int)blockIdx.x; tile < tiles; tile += (int)gridDim.x) {
    const size_t rowBase = (size_t)tile * 128 + (size_t)wg * 64;
    if (rowBase >= pairs) continue;
    // Step 1: Load 64 channels -> LN(64) -> repeat -> ReLU(divisor) -> FP16 swizzled SMEM (4 rows/iter x 4 iters = 16 rows/warp)
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int rLoc = wiw * 16 + it * 4 + q4;
      const size_t rGlob = rowBase + (size_t)rLoc;
      uint4 outH = make_uint4(0u, 0u, 0u, 0u);
      float v[8], s = 0.f, ss = 0.f;
      if (rGlob < pairs) {
        if constexpr (std::is_same_v<InT, __nv_bfloat16>) {
          const uint4 raw = reinterpret_cast<const uint4*>(in + rGlob * Stride)[l8];
          const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float2 f = __bfloat1622float2(b2[e]);
            v[2 * e] = f.x; v[2 * e + 1] = f.y;
            s += f.x + f.y; ss += f.x * f.x + f.y * f.y;
          }
        } else {
          const float4 f0 = reinterpret_cast<const float4*>(in + rGlob * Stride)[2 * l8];
          const float4 f1 = reinterpret_cast<const float4*>(in + rGlob * Stride)[2 * l8 + 1];
          v[0] = f0.x; v[1] = f0.y; v[2] = f0.z; v[3] = f0.w;
          v[4] = f1.x; v[5] = f1.y; v[6] = f1.z; v[7] = f1.w;
#pragma unroll
          for (int e = 0; e < 8; ++e) { s += v[e]; ss += v[e] * v[e]; }
        }
      }
#pragma unroll
      for (int o = 4; o; o >>= 1) {
        s += __shfl_xor_sync(~0u, s, o, 8);
        ss += __shfl_xor_sync(~0u, ss, o, 8);
      }
      if (rGlob < pairs) {
        const float mean = s / 64.f, var = ss / 64.f - mean * mean + 1e-5f, inv = rsqrtf(var <= 0.f ? 1e-5f : var);
        uint32_t* h2 = reinterpret_cast<uint32_t*>(&outH);
        const float* gPtr = sG + 8 * l8;
        const float* bPtr = sB + 8 * l8;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float y0 = fmaxf(0.f, (repeat * ((v[2 * e] - mean) * inv * gPtr[2 * e] + bPtr[2 * e])) * divisor);
          const float y1 = fmaxf(0.f, (repeat * ((v[2 * e + 1] - mean) * inv * gPtr[2 * e + 1] + bPtr[2 * e + 1])) * divisor);
          h2[e] = packH2(y0, y1);
        }
      }
      *reinterpret_cast<uint4*>(sXwg + rLoc * 128 + ((l8 ^ (rLoc & 7)) << 4)) = outH;
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    tr90::barSync(1 + wg);

    // Step 2: wgmma m64n128k16.f32.f16.f16 over K=64 (4 steps)
    float acc[64];
    tr90::wgFence();
    mmaSS128_0<0, 0>(acc, alo, ahi, blo, bhi);
    mmaSS128<32, 32>(acc, alo, ahi, blo, bhi);
    mmaSS128<64, 64>(acc, alo, ahi, blo, bhi);
    mmaSS128<96, 96>(acc, alo, ahi, blo, bhi);
    tr90::wgCommit();
    tr90::wgWait0();
    tr90::fenceF(acc);

    // Step 3: Stage FP32 accumulators into free 16 KB sXwg (2 half-passes of 32 rows x 128 FP32) for coalesced uint4 BF16 RMW
    const int tidWg = tid & 127;
    float* sOutF = reinterpret_cast<float*>(sXwg);
    tr90::barSync(1 + wg);
#pragma unroll
    for (int halfRow = 0; halfRow < 2; ++halfRow) {
      const int r32 = wiw * 8 + g;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const int snb = nb ^ g;
        *reinterpret_cast<float2*>(sOutF + r32 * 128 + snb * 8 + 2 * q) =
            make_float2(acc[4 * nb + 2 * halfRow], acc[4 * nb + 2 * halfRow + 1]);
      }
      tr90::barSync(1 + wg);
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int idx = tidWg + it * 128;
        const int rr = idx >> 4;
        const int rLoc = (rr >> 3) * 16 + (rr & 7) + halfRow * 8;
        const size_t rGlob = rowBase + (size_t)rLoc;
        if (rGlob < pairs) {
          const int k8 = idx & 15;
          const int snb = k8 ^ (rr & 7);
          const float4 d0 = *reinterpret_cast<const float4*>(sOutF + rr * 128 + snb * 8);
          const float4 d1 = *reinterpret_cast<const float4*>(sOutF + rr * 128 + snb * 8 + 4);
          uint4* pAddr = reinterpret_cast<uint4*>(pair) + rGlob * 16 + k8;
          uint4 cur = *pAddr;
          __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&cur);
          const float2 c0 = __bfloat1622float2(b2[0]), c1 = __bfloat1622float2(b2[1]);
          const float2 c2 = __bfloat1622float2(b2[2]), c3 = __bfloat1622float2(b2[3]);
          b2[0] = __floats2bfloat162_rn(c0.x + d0.x, c0.y + d0.y);
          b2[1] = __floats2bfloat162_rn(c1.x + d0.z, c1.y + d0.w);
          b2[2] = __floats2bfloat162_rn(c2.x + d1.x, c2.y + d1.y);
          b2[3] = __floats2bfloat162_rn(c3.x + d1.z, c3.y + d1.w);
          *pAddr = cur;
        }
      }
      tr90::barSync(1 + wg);
    }
  }
#endif
}
#else
;
#endif

inline int smCount() {
  static const int sms = [] { int d = 0, s = 0; CK(cudaGetDevice(&d)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, d)); return s; }();
  return sms;
}

template <int OutMode>
inline void launchEntryProj64(const __nv_bfloat16* pair, const float* gamma, const float* beta,
                              const half* W, const float* row, const float* col, void* out, int n) {
  constexpr size_t SMEM = 49152 + 1024;
  static LF_TLS bool ready = false;
  if (!ready) { CK(cudaFuncSetAttribute(entryProj64K<OutMode>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM)); ready = true; }
  const half* wKM = ptc::kMajor(W, 128, 64);
  const int tiles = (int)(((size_t)n * n + 127) / 128);
  const int grid = std::min(tiles, smCount() * 2);
  entryProj64K<OutMode><<<(unsigned)grid, 256, SMEM, STREAM>>>(pair, gamma, beta, wKM, row, col, out, n, tiles);
}

template <class InT, int Stride>
inline void launchExitProj64(const InT* in, const float* scale, const float* offset,
                             const half* W, __nv_bfloat16* pair, size_t pairs, float repeat, float divisor) {
  constexpr size_t SMEM = 49152 + 512;
  static LF_TLS bool ready = false;
  if (!ready) { CK(cudaFuncSetAttribute(exitProj64K<InT, Stride>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM)); ready = true; }
  const half* wKM = ptc::kMajor(W, 64, 128);
  const int tiles = (int)((pairs + 127) / 128);
  const int grid = std::min(tiles, smCount() * 2);
  exitProj64K<InT, Stride><<<(unsigned)grid, 256, SMEM, STREAM>>>(in, scale, offset, wKM, pair, pairs, repeat, divisor, tiles);
}

}  // namespace tmpl90
