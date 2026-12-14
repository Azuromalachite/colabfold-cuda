#pragma once

// Between ordinary Euler steps, keep the decoder update in query order.
// Reproduce centroidStepK's 1024 independent sums and both levels of its
// reduction tree. No cross-block counter or unordered floating-point sum.
namespace samplerBridge {
__device__ __forceinline__ float4 warpSum(float4 a) {
#pragma unroll
  for (int d = 16; d; d >>= 1) {
    a.x += __shfl_xor_sync(~0u, a.x, d);
    a.y += __shfl_xor_sync(~0u, a.y, d);
    a.z += __shfl_xor_sync(~0u, a.z, d);
    a.w += __shfl_xor_sync(~0u, a.w, d);
  }
  return a;
}

// A block owns one of the original 32 warps. Its other warps process
// later iterations of the same lanes concurrently. Only warp zero sums
// their values, in increasing slot order. The last step needs no sums.
template<bool Last>
__global__ void finishK(Gather map, const float* upd, const float* noisy, const float* mask,
                        float* x, float4* parts, const float* level, float coef, int atoms, int queries) {
  constexpr int rows = 16;
  const int k = blockIdx.y, tid = threadIdx.x, lane = tid & 31;
  const int first = Last ? blockIdx.x * blockDim.x + tid : 32 * blockIdx.x + lane + 1024 * (tid >> 5);
  float skip, out, in;
  scalings(level, skip, out, in);
  __shared__ float4 buf[Last ? 1 : rows * 32];
  float4 acc = {};
  for (int base = 0; base < atoms; base += rows * 1024) {
    const int i = base + first;
    float4 v = {};
    if (i < atoms) {
      const int p = 3 * (k * atoms + i);
      const float m = mask[i];
      float xyz[3];
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        const float a = noisy[p + j];
        const float b = map.mask[i] != 0 ? upd[3 * (k * queries + map.idx[i]) + j] : 0.f;
        const float denoised = (skip * a + out * b) * m;
        x[p + j] = xyz[j] = a + coef * (a - denoised);
      }
      if (m) v = {xyz[0], xyz[1], xyz[2], 1.f};
    }
    if constexpr (Last) return;
    buf[tid] = v;
    __syncthreads();
    if (tid < 32) {
#pragma unroll
      for (int r = 0; r < rows; ++r) {
        const float4 q = buf[lane + 32 * r];
        acc.x += q.x; acc.y += q.y; acc.z += q.z; acc.w += q.w;
      }
    }
    __syncthreads();
  }
  if (tid < 32) {
    acc = warpSum(acc);
    if (!lane) parts[k * 32 + blockIdx.x] = acc;
  }
}

// Warp zero repeats the small final reduction in each block. This lets
// the whole grid start augmenting without launching a separate kernel.
__global__ void startK(const float* x, float* noisy, float* scaled, const float* mask, const float4* parts,
                       const float* rot, const uint64_t* seeds, uint32_t step, float injected, int atoms,
                       const float* level) {
  const int k = blockIdx.y, t = threadIdx.x, i = blockIdx.x * blockDim.x + t;
  __shared__ float center[3];
  if (t < 32) {
    const float4 v = warpSum(parts[k * 32 + t]);
    if (t < 3) center[t] = (t == 0 ? v.x : t == 1 ? v.y : v.z) / (v.w + 1e-6f);
  }
  __syncthreads();
  if (i >= atoms) return;
  const int p = 3 * (k * atoms + i);
  const float* r = rot + k * 12;
  const float m = mask[i];
  float a = 0, b = 0, c = 0;
  if (m) {
    const float u = x[p] - center[0], v = x[p + 1] - center[1], w = x[p + 2] - center[2];
    a = u * r[0] + v * r[3] + w * r[6] + r[9];
    b = u * r[1] + v * r[4] + w * r[7] + r[10];
    c = u * r[2] + v * r[5] + w * r[8] + r[11];
  }
  float skip, out, in;
  scalings(level, skip, out, in);
  const uint64_t seed = seeds[k];
  a += injected * gaussian(seed, step, i * 3);
  b += injected * gaussian(seed, step, i * 3 + 1);
  c += injected * gaussian(seed, step, i * 3 + 2);
  noisy[p] = a; noisy[p + 1] = b; noisy[p + 2] = c;
  scaled[p] = a * m * in; scaled[p + 1] = b * m * in; scaled[p + 2] = c * m * in;
}
} // namespace samplerBridge
