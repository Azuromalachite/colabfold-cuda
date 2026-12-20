#pragma once

// Signed bytes cannot represent a nonfinite value. Use the inverse
// scale to carry a NaN through dequantization instead. Absolute IEEE
// float bits sort as unsigned integers with Inf and NaNs above finite.
namespace signedscale {
__device__ __forceinline__ unsigned magnitude(float v) {
  return __float_as_uint(v) & 0x7fffffffu;
}
__device__ __forceinline__ unsigned warpMax(unsigned x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  return __reduce_max_sync(~0u, x);
#else
#pragma unroll
  for (int o = 16; o; o >>= 1) x = max(x, __shfl_xor_sync(~0u, x, o));
  return x;
#endif
}
__device__ __forceinline__ float factor(unsigned bits) {
  if (bits >= 0x7f800000u) return __uint_as_float(0x7fc00000u);
  const float peak = __uint_as_float(bits);
  return peak > 1.e-6f ? 127.f / peak : 1.f;
}
// One 768-channel activation row per 96-thread block.
__device__ __forceinline__ float rowFactor(const float (&v)[8]) {
  unsigned peak = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) peak = max(peak, magnitude(v[j]));
  peak = warpMax(peak);
  __shared__ unsigned maxima[3];
  if (!(threadIdx.x & 31)) maxima[threadIdx.x / 32] = peak;
  __syncthreads();
  return factor(max(maxima[0], max(maxima[1], maxima[2])));
}
}  // namespace signedscale
