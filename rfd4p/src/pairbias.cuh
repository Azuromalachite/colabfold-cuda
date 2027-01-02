// The attention's pair bias on the tensor cores (--fast: z and the bias f16).
//
// `pairBiasK` (ops.cuh) norms a pair's row and takes `heads` dot products off registers - 12 heads x 384 channels of
// scalar multiply-adds a pair, with every weight loaded by every lane. It sat ~4x off its own bandwidth: the cost
// is the arithmetic, not the read of z. An RMSNorm is a scale a row, so
//
//   bias[h] = rsqrt(mean(z^2) + eps) * sum_c z_c (g_c B[h][c])
//
// which is a [pairs, C] x [C, heads] product of the RAW z against the norm's weight folded into the projection, and
// one scalar a pair. A warp takes 16 pairs: z is read straight from global memory in the m16n8k16 A-fragment layout
// (a lane's two rows, four f16 a step), the sum of squares comes off the same registers, and the heads (padded to a
// multiple of 8) are the n-tiles, their weights in shared memory in the B-fragment layout - which is the natural
// [head][channel] row-major one. Warp outputs stage through shared memory so stores to `bias`/`bias2` coalesce into
// 32-byte sector writes along the pair axis.
#pragma once
#include "../../af3/src/kshard.h"
#include <initializer_list>
#include <map>
#include <utility>
#ifndef LF_RFD4P_PAIRBIAS12
#define LF_RFD4P_PAIRBIAS12 0
#endif
#include "pairbias80.cuh"

#ifndef RFD4P_HOPPER_PAIRBIAS_MMA
#define RFD4P_HOPPER_PAIRBIAS_MMA 1
#endif

namespace rfd4p {
// Stack 1 or 2 layers of g_c B[h][c] as f16 [(layers * heads) padded to 8][C], zero rows past total heads.
inline const half* pairBiasFoldedN(std::initializer_list<std::pair<std::string, std::string>> layers, int heads, int C) {
  static LF_TLS std::map<std::string, half*> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      if (!cache.empty()) {
        for (auto& [k, p] : cache) if (p) CK(lfFree(p));
        cache.clear();
        ++MEM_GEN;
      }
    });
    hooked = true;
  }
  std::string key = std::to_string(heads) + "x" + std::to_string(C);
  for (const auto& [nw, bw] : layers) {
    key += "|"; key += nw; key += ":"; key += bw;
  }
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  const int totalHeads = (int)layers.size() * heads;
  const int rows = (totalHeads + 7) / 8 * 8;
  std::vector<half> q((size_t)rows * C, __float2half(0.f));
  std::vector<float> g(C), b((size_t)heads * C);
  int l = 0;
  for (const auto& [nw, bw] : layers) {
    CK(cudaMemcpy(g.data(), W(nw), C * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(b.data(), W(bw), b.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (int h = 0; h < heads; ++h)
      for (int c = 0; c < C; ++c) q[(size_t)(l * heads + h) * C + c] = __float2half(g[c] * b[(size_t)h * C + c]);
    ++l;
  }
  half* d = nullptr;
  CK(devMalloc(&d, q.size() * sizeof(half)));
  CK(cudaMemcpy(d, q.data(), q.size() * sizeof(half), cudaMemcpyHostToDevice));
  return cache.emplace(std::move(key), d).first->second;
}

// SPLIT < HEADS: two layers' biases off one read of z - heads [0, SPLIT) into `bias`, the rest into `bias2`. The pair
// tensor changes every other layer only, so the layer after a pair update and the one after it read the same z.
template <int C, int HEADS, int SPLIT = HEADS>
__global__ void __launch_bounds__(256)
pairBiasMmaK(const __half* __restrict__ z, const __half* __restrict__ wb, const float* __restrict__ pairMask,
             __half* __restrict__ bias, int n, int stride, float scale, __half* __restrict__ bias2 = nullptr)
#if LF_OWN(0)
{
  constexpr int NT = (HEADS + 7) / 8;
  __shared__ __half w[NT * 8][C];
#if RFD4P_HOPPER_PAIRBIAS_MMA
  __shared__ __half outS[8][HEADS][16];
#endif
  for (int i = threadIdx.x; i < NT * 8 * C / 2; i += blockDim.x)
    reinterpret_cast<uint32_t*>(&w[0][0])[i] = reinterpret_cast<const uint32_t*>(wb)[i];
  __syncthreads();
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31, r = lane >> 2, kq = (lane & 3) * 2;
  const size_t pairs = (size_t)n * n;
  const size_t p0 = ((size_t)blockIdx.x * (blockDim.x / 32) + warp) * 16;
  if (p0 >= pairs) return;
  // (a row past the end reads the last pair's and writes nothing)
  const size_t pa = min(p0 + r, pairs - 1), pb = min(p0 + r + 8, pairs - 1);
  const uint32_t* za = reinterpret_cast<const uint32_t*>(z + pa * C + kq);
  const uint32_t* zb = reinterpret_cast<const uint32_t*>(z + pb * C + kq);
  float acc[NT][4];
  #pragma unroll
  for (int t = 0; t < NT; ++t) { acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.f; }
  float sa = 0.f, sb = 0.f;
  #pragma unroll
  for (int k = 0; k < C / 16; ++k) {
    uint32_t a[4] = {__ldg(za + k * 8), __ldg(zb + k * 8), __ldg(za + k * 8 + 4), __ldg(zb + k * 8 + 4)};
    {
      const float2 x0 = __half22float2(*reinterpret_cast<__half2*>(&a[0])), x1 = __half22float2(*reinterpret_cast<__half2*>(&a[2]));
      const float2 y0 = __half22float2(*reinterpret_cast<__half2*>(&a[1])), y1 = __half22float2(*reinterpret_cast<__half2*>(&a[3]));
      sa += x0.x * x0.x + x0.y * x0.y + x1.x * x1.x + x1.y * x1.y;
      sb += y0.x * y0.x + y0.y * y0.y + y1.x * y1.x + y1.y * y1.y;
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      const uint32_t* wr = reinterpret_cast<const uint32_t*>(&w[t * 8 + r][k * 16 + kq]);
      mma16816(acc[t], a, wr[0], wr[4]);
    }
  }
  sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
  sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
  const float ia = rsqrtf(sa / (float)C + 1e-5f) * scale, ib = rsqrtf(sb / (float)C + 1e-5f) * scale;
#if RFD4P_HOPPER_PAIRBIAS_MMA
  #pragma unroll
  for (int half_ = 0; half_ < 2; ++half_) {
    const size_t pair = p0 + r + half_ * 8;
    const bool dead = pairMask && pair < pairs && pairMask[pair] == 0.f;
    const float inv = half_ ? ib : ia;
    const int col = r + half_ * 8;
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      #pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int h = t * 8 + kq + e;
        if (h >= HEADS) continue;
        const float out = dead ? -1e4f : acc[t][half_ * 2 + e] * inv;
        outS[warp][h][col] = __float2half(fmaxf(out, -6e4f));
      }
    }
  }
  __syncwarp();
  const int hh = lane >> 4, j = lane & 15;
  const size_t pair = p0 + j;
  if (pair < pairs) {
    const size_t off = (stride == n) ? pair : (pair / n) * (size_t)stride + (pair % n);
    const size_t headStride = (size_t)n * stride;
    #pragma unroll
    for (int h0 = 0; h0 < HEADS; h0 += 2) {
      const int h = h0 + hh;
      if (h < HEADS) {
        __half* dst = h < SPLIT ? bias : bias2;
        const int hd = h < SPLIT ? h : h - SPLIT;
        dst[(size_t)hd * headStride + off] = outS[warp][h][j];
      }
    }
  }
#else
  #pragma unroll
  for (int half_ = 0; half_ < 2; ++half_) {
    const size_t pair = p0 + r + half_ * 8;
    if (pair >= pairs) continue;
    const bool dead = pairMask && pairMask[pair] == 0.f;
    const int i = (int)(pair / n), j = (int)(pair % n);
    const float inv = half_ ? ib : ia;
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      #pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int h = t * 8 + kq + e;
        if (h >= HEADS) continue;
        const float out = dead ? -1e4f : acc[t][half_ * 2 + e] * inv;
        __half* dst = h < SPLIT ? bias : bias2;
        dst[(size_t)(h < SPLIT ? h : h - SPLIT) * n * stride + (size_t)i * stride + j] = __float2half(fmaxf(out, -6e4f));
      }
    }
  }
#endif
}
#else
;
#endif

// Ada/Blackwell invert past 90k pairs (keep the 90k cap there); Hopper (sm_90) wins at all lengths.
inline bool pairBiasMmaOk(int n, int heads, int C) {
  if (ccOf() < 80 || heads != 12 || (C != 384 && C != 256)) return false;
#if RFD4P_HOPPER_PAIRBIAS_MMA
  if (ccOf() == 90) return true;
#endif
#if LF_RFD4P_PAIRBIAS80_SM89
  if (ccOf() == 89) return true;
#endif
#if LF_RFD4P_PAIRBIAS12
  if (ccOf() == 120) return true;
#endif
  return !(ccOf() >= 89 && (size_t)n * n >= 90000);
}

// This layer's bias and the next one's, off one read of z. True if it ran.
inline bool pairBiasMma2(const half* z, const std::string& normW, const std::string& biasW, const std::string& normW2,
                         const std::string& biasW2, const float* pairMask, half* bias, half* bias2, int n, int stride,
                         int heads, int C, float scale) {
  if (!pairBiasMmaOk(n, heads, C) || C != 384) return false;
  const half* wb = pairBiasFoldedN({{normW, biasW}, {normW2, biasW2}}, heads, C);
  if (!pairBias80Launch<384, 24, 12>(z, wb, pairMask, bias, n, stride, scale, bias2)) {
#if LF_RFD4P_PAIRBIAS80_SM89
    if (ccOf() == 89 && (size_t)n * n >= 90000) return false;
#endif
    const unsigned grid = (unsigned)(((size_t)n * n + 127) / 128);
    pairBiasMmaK<384, 24, 12><<<grid, 256, 0, STREAM>>>(z, wb, pairMask, bias, n, stride, scale, bias2);
  }
  if (stride > n) {
    biasPadK<half><<<blocks((size_t)heads * n * (stride - n)), 256, 0, STREAM>>>(bias, n, stride, heads);
    biasPadK<half><<<blocks((size_t)heads * n * (stride - n)), 256, 0, STREAM>>>(bias2, n, stride, heads);
  }
  return true;
}

// True if it ran (f16 tensor cores, a shape it is instantiated for); else the caller keeps `pairBias`.
inline bool pairBiasMma(const half* z, const std::string& normW, const std::string& biasW, const float* pairMask,
                        half* bias, int n, int stride, int heads, int C, float scale) {
  if (!pairBiasMmaOk(n, heads, C)) return false;
  const half* wb = pairBiasFoldedN({{normW, biasW}}, heads, C);
  bool launched = false;
  if (C == 384) launched = pairBias80Launch<384, 12, 12>(z, wb, pairMask, bias, n, stride, scale, nullptr);
  else launched = pairBias80Launch<256, 12, 12>(z, wb, pairMask, bias, n, stride, scale, nullptr);
  if (!launched) {
#if LF_RFD4P_PAIRBIAS80_SM89
    if (ccOf() == 89 && (size_t)n * n >= 90000) return false;
#endif
    const unsigned grid = (unsigned)(((size_t)n * n + 127) / 128);      // 8 warps x 16 pairs a block
    if (C == 384) pairBiasMmaK<384, 12><<<grid, 256, 0, STREAM>>>(z, wb, pairMask, bias, n, stride, scale);
    else pairBiasMmaK<256, 12><<<grid, 256, 0, STREAM>>>(z, wb, pairMask, bias, n, stride, scale);
  }
  if (stride > n) biasPadK<half><<<blocks((size_t)heads * n * (stride - n)), 256, 0, STREAM>>>(bias, n, stride, heads);
  return true;
}
}  // namespace rfd4p
