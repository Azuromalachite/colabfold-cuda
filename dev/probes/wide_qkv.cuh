// Included by diff_chain.sh wide-qkv and wide-qkv-128. Compare all 24 projections
// before timing a graph that reuses the same activation and output buffer.
__global__ void packWide(const half* raw, half* packed) {
  constexpr int K = 768, N = 3072;
  int i = blockIdx.x * 256 + threadIdx.x;
  int n = i / K % N, k = i % K, base = i / (N * K) * (N * K);
  int src = (n & ~31) | ((n & 6) << 2) | ((n >> 2) & 6) | (n & 1);
  packed[i] = raw[base + k * N + src];
}

// Compare each projection before reusing its buffers. Also check the
// guard directly so even identical out-of-range stores cannot pass.
__global__ void compareWide(const uint4* ref, const uint4* got, unsigned live, unsigned total, unsigned* first) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  uint4 a = ref[i], b = got[i];
  if (a.x != b.x || a.y != b.y || a.z != b.z || a.w != b.w ||
      (i >= live && (b.x & b.y & b.z & b.w) != ~0u))
    atomicMin(first, i);
}

static int checkWide(int rows) {
  constexpr int K = 768, N = 3072, blocks = 24, weights = K * N;
  if (rows < 192 || rows > 20480 || rows % 16) return 2;
  half* x = init<half>(rows * K, 0.1f);
  half* raw = init<half>(blocks * weights, 0.1f);
  half* packed = init<half>(blocks * weights, 0.f);
  packWide<<<blocks * weights / 256, 256, 0, STREAM>>>(raw, packed);
  CK(cudaGetLastError());
  size_t elements = size_t(rows + 192) * N;
  size_t bytes = elements * sizeof(half);
  half* out = init<half>(elements, 0.f);
  cublasHandle_t h;
  checkBlas(cublasCreate(&h));
  checkBlas(cublasSetStream(h, STREAM));
  void* workspace;
  CK(cudaMalloc(&workspace, 64 << 20));
  checkBlas(cublasSetWorkspace(h, workspace, 64 << 20));
  auto run = [&](int arm, int i, half* dst) {
    if (arm) {
#ifdef CHECK_WIDE_TWO
      dgemm90::launchWideQkv<2>(x, packed + i * weights, dst, rows);
#else
      dgemm90::launchWideQkv(x, packed + i * weights, dst, rows);
#endif
    } else {
      float alpha = 1, beta = 0;
      checkBlas(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, N, rows, K, &alpha,
          raw + i * weights, CUDA_R_16F, N, x, CUDA_R_16F, K, &beta,
          dst, CUDA_R_16F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
  };
  half* ref;
  unsigned *first, failures[blocks];
  CK(cudaMalloc(&ref, bytes));
  CK(cudaMalloc(&first, sizeof failures));
  CK(cudaMemsetAsync(first, 0xff, sizeof failures, STREAM));
  for (int i = 0; i < blocks; ++i) {
    CK(cudaMemsetAsync(ref, 0xff, bytes, STREAM));
    run(0, i, ref);
    CK(cudaMemsetAsync(out, 0xff, bytes, STREAM));
    run(1, i, out);
    compareWide<<<(bytes / sizeof(uint4) + 255) / 256, 256, 0, STREAM>>>(
        reinterpret_cast<const uint4*>(ref), reinterpret_cast<const uint4*>(out),
        rows * N / 8, elements / 8, first + i);
    CK(cudaGetLastError());
  }
  CK(cudaMemcpyAsync(failures, first, sizeof failures, cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM));
  CK(cudaFree(first));
  CK(cudaFree(ref));
  for (int i = 0; i < blocks; ++i) {
    if (failures[i] != ~0u) {
      fprintf(stderr, "mismatch at %d rows, projection %d, byte %zu\n", rows, i, failures[i] * sizeof(uint4));
      return 1;
    }
  }
  if (getenv("QKV_CHECK_ONLY")) {
    printf("rows %d exact, guard intact\n", rows);
    checkBlas(cublasDestroy(h));
    CK(cudaFree(workspace));
    for (auto p : {x, raw, packed, out}) CK(cudaFree(p));
    return 0;
  }
  cudaGraphExec_t exec[2];
  for (int arm : {0, 1}) {
    cudaGraph_t graph;
    CK(cudaStreamBeginCapture(STREAM, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < blocks; ++i) run(arm, i, out);
    CK(cudaStreamEndCapture(STREAM, &graph));
    CK(cudaGraphInstantiate(&exec[arm], graph, 0));
    CK(cudaGraphDestroy(graph));
  }
  cudaEvent_t start, stop;
  CK(cudaEventCreate(&start));
  CK(cudaEventCreate(&stop));
  for (int i = 0; i < 100; ++i) CK(cudaGraphLaunch(exec[i % 2], STREAM));
  printf("rows %d us", rows);
  for (int arm : {0, 1, 1, 0, 1, 0, 0, 1}) {
    CK(cudaEventRecord(start, STREAM));
    for (int j = 0; j < 20; ++j) CK(cudaGraphLaunch(exec[arm], STREAM));
    CK(cudaEventRecord(stop, STREAM));
    CK(cudaEventSynchronize(stop));
    float ms;
    CK(cudaEventElapsedTime(&ms, start, stop));
    printf(" %.3f", ms * 1000 / (20 * blocks));
  }
  puts("");
  for (auto g : exec) CK(cudaGraphExecDestroy(g));
  CK(cudaEventDestroy(start));
  CK(cudaEventDestroy(stop));
  checkBlas(cublasDestroy(h));
  CK(cudaFree(workspace));
  for (auto p : {x, raw, packed, out}) CK(cudaFree(p));
  return 0;
}
