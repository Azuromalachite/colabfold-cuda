// Both buffers come from cuMemAlloc. Compare every bit, including any
// trailing bytes. Return the earliest differing offset or the input size.
extern "C" __global__ void firstDifference(const unsigned char* ref, const unsigned char* out,
                                           unsigned long long bytes, unsigned long long* first) {
  const unsigned long long i = (blockIdx.x * blockDim.x + threadIdx.x) * 16ull;
  if (i >= bytes) return;
  if (i + 16 <= bytes) {
    const uint4 a = *reinterpret_cast<const uint4*>(ref + i);
    const uint4 b = *reinterpret_cast<const uint4*>(out + i);
    if (((a.x ^ b.x) | (a.y ^ b.y) | (a.z ^ b.z) | (a.w ^ b.w)) == 0) return;
  }
  for (int j = 0; j < 16 && i + j < bytes; ++j) {
    if (ref[i + j] != out[i + j]) {
      atomicMin(first, i + j);
      break;
    }
  }
}
