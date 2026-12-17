// Included only by diff_chain.sh wide-qkv. Compare all 24 projections
// before timing a graph that reuses the same activation and output buffer.
__global__ void packWide(const half* raw, half* packed) {
  constexpr int K = 768, N = 3072;
  int i = blockIdx.x * 256 + threadIdx.x;
  int n = i / K % N, k = i % K, base = i / (N * K) * (N * K);
  int src = (n & ~31) | ((n & 6) << 2) | ((n >> 2) & 6) | (n & 1);
  packed[i] = raw[base + k * N + src];
}

static int checkWide(int rows) {
  constexpr int K = 768, N = 3072, blocks = 24, weights = K * N;
  if (rows < 192 || rows > 20480 || rows % 16) return 2;
  half* x = init<half>(rows * K, 0.1f);
  half* raw = init<half>(blocks * weights, 0.1f);
  half* packed = init<half>(blocks * weights, 0.f);
  packWide<<<blocks * weights / 256, 256, 0, STREAM>>>(raw, packed);
  CK(cudaGetLastError());
  half* out = init<half>(rows * N, 0.f);
  size_t bytes = size_t(rows) * N * sizeof(half);
  cublasHandle_t h;
  checkBlas(cublasCreate(&h));
  checkBlas(cublasSetStream(h, STREAM));
  void* workspace;
  CK(cudaMalloc(&workspace, 64 << 20));
  checkBlas(cublasSetWorkspace(h, workspace, 64 << 20));
  auto run = [&](int arm, int i) {
    if (arm) {
      dgemm90::launchWideQkv(x, packed + i * weights, out, rows);
    } else {
      float alpha = 1, beta = 0;
      checkBlas(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, N, rows, K, &alpha,
          raw + i * weights, CUDA_R_16F, N, x, CUDA_R_16F, K, &beta,
          out, CUDA_R_16F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
  };
  std::vector<half> ref(rows * N), got(rows * N);
  for (int i = 0; i < blocks; ++i) {
    run(0, i);
    CK(cudaMemcpyAsync(ref.data(), out, bytes, cudaMemcpyDeviceToHost, STREAM));
    CK(cudaMemsetAsync(out, 0xff, bytes, STREAM));
    run(1, i);
    CK(cudaMemcpyAsync(got.data(), out, bytes, cudaMemcpyDeviceToHost, STREAM));
    CK(cudaStreamSynchronize(STREAM));
    if (memcmp(ref.data(), got.data(), bytes)) {
      fprintf(stderr, "mismatch at %d rows, projection %d\n", rows, i);
      return 1;
    }
  }
  cudaGraphExec_t exec[2];
  for (int arm : {0, 1}) {
    cudaGraph_t graph;
    CK(cudaStreamBeginCapture(STREAM, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < blocks; ++i) run(arm, i);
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
