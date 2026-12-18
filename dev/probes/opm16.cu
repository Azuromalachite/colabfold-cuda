// Build with opmout90.sh --fused16. Compare from normalized input through pair update.
#include "setup.cuh"
#include <cublas_v2.h>
#include <cuda_fp8.h>
#include <opm16fused90.cuh>
#include "mma.cuh"
int ccMajor() { return 9; }
#include <gopmin.cuh>

static void check(cublasStatus_t status) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    fprintf(stderr, "cuBLAS error %d\n", int(status));
    exit(2);
  }
}

__global__ void binaryMask(float* mask, int rows) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < rows) mask[i] = (i % 7 != 2);
}

// Check the transposed producer, including both padded axes. Mask the
// reference in place for the strided contraction that follows.
__global__ void verifyPlanes(half* l, half* r, const float* mask, const half* left, const half* right,
                             int n, int np, int s, int sp, unsigned* errors) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= np * 32 * sp) return;
  int seq = i % sp, tok = i / sp / 32, c = i / sp % 32;
  int row = (c / 8) * np * 8 + (tok / 8) * 64 + (c % 8) * 8 + tok % 8;
  float a = 0, b = 0;
  if (tok < n && seq < s) {
    int m = seq * n + tok, k = m * 32 + c;
    a = float(l[k]) * mask[m];
    b = float(r[k]) * mask[m];
    l[k] = half(a);
    r[k] = half(b);
  }
  if (a != float(left[row * sp + seq]) || (tok < n && b != float(right[i]))) atomicAdd(errors, 1);
}

int main(int argc, char** argv) {
  int n;
  char extra;
  if (argc != 2 || sscanf(argv[1], "%4d%c", &n, &extra) != 1 || n < 128 || n > 4096) return 2;
  cublasHandle_t h;
  check(cublasCreate(&h));
  CK(cudaStreamCreate(&STREAM));
  check(cublasSetStream(h, STREAM));
  constexpr int guard = 4096;
  const int np = (n + 7) / 8 * 8, chunk = 65536 / n;
  const size_t count = size_t(n) * n * 128;
  auto init = alloc<__nv_bfloat16>(count + guard, .2f);
  auto ref = alloc<__nv_bfloat16>(count + guard), out = alloc<__nv_bfloat16>(count + guard);
  auto w = alloc<half>(64 * 64, .1f), proj = alloc<half>(128 * 1024, .05f);
  auto bias = alloc<float>(128, .1f), norm = alloc<float>(n * n, 32, 32);
  auto p = alloc<half>(size_t(chunk) * n * 1024);
  auto errors = alloc<unsigned>(1);
  auto sentinel = alloc<half>(guard);
  CK(cudaMemset(sentinel, 0xff, guard * sizeof(half)));
  for (int s : {256, 257, 319, 1024}) {
    int sp = (s + 63) / 64 * 64, rows = s * n;
    int nl = np * 32 * sp, nr = n * 32 * sp;
    auto ln = alloc<half>(rows * 64, .7f), lr = alloc<half>(rows * 64);
    auto mask = alloc<float>(rows);
    auto left = alloc<half>(nl + guard), right = alloc<half>(nr + guard);
    CK(cudaMemset(left, 0xff, (nl + guard) * sizeof(half)));
    CK(cudaMemset(right, 0xff, (nr + guard) * sizeof(half)));
    binaryMask<<<(rows + 255) / 256, 256, 0, STREAM>>>(mask, rows);
    const float one = 1, zero = 0;
    check(cublasGemmStridedBatchedEx(h, CUBLAS_OP_N, CUBLAS_OP_N, 32, rows, 64, &one, w, CUDA_R_16F,
          32, 64 * 32, ln, CUDA_R_16F, 64, 0, &zero, lr, CUDA_R_16F, 32, rows * 32, 2,
          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    gopm::runPlain16Trans(ln, w, w + 2048, mask, left, right, s, sp, n, np);
    half* r = lr + rows * 32;
    verifyPlanes<<<(nl + 255) / 256, 256, 0, STREAM>>>(lr, r, mask, left, right, n, np, s, sp, errors);
    CK(cudaGetLastError());
    CK(cudaStreamSynchronize(STREAM));
    unsigned bad;
    CK(cudaMemcpy(&bad, errors, sizeof(bad), cudaMemcpyDeviceToHost));
    if (bad || diff(left + nl, sentinel, guard * 2) || diff(right + nr, sentinel, guard * 2)) {
      fprintf(stderr, "n=%d s=%d producer errors=%u or damaged guard\n", n, s, bad);
      return 1;
    }
    const float up = std::exp2(std::ceil(std::log2(float(s) / 32))), down = 1 / up;
    for (bool after : {false, true}) {
      for (auto dst : {out, ref})
        CK(cudaMemcpyAsync(dst, init, (count + guard) * 2, cudaMemcpyDeviceToDevice, STREAM));
      for (int i = 0; i < n; i += chunk) {
        int bi = std::min(n - i, chunk);
        check(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_T, n * 32, bi * 32, s, &down, r, CUDA_R_16F, n * 32,
              lr + i * 32, CUDA_R_16F, n * 32, &zero, p, CUDA_R_16F, n * 32, CUBLAS_COMPUTE_32F,
              CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        opmOut90::run(p, proj, bias, norm, (float*)ref, i, bi, n, up, after);
      }
      opm16Fused90::run(left, right, proj, bias, norm, (float*)out, n, np, sp, down, up, after);
      CK(cudaStreamSynchronize(STREAM));
      if (diff(ref, out, count * 2) || diff(out + count, init + count, guard * 2)) {
        fprintf(stderr, "n=%d s=%d after=%d pair mismatch or damaged guard\n", n, s, int(after));
        return 1;
      }
    }
    for (auto ptr : {ln, lr, left, right}) CK(cudaFree(ptr));
    CK(cudaFree(mask));
    printf("n=%d s=%d planes and both bias orders matched, guards intact\n", n, s);
  }
  check(cublasDestroy(h));
  CK(cudaStreamDestroy(STREAM));
  return 0;
}
