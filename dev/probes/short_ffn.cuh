// Rotate 24 weight sets. Compare every output matrix before timing the graphs.
static int checkShortFfn() {
  constexpr int M = 1008, D = 768, I = 1536, W = D * I, B = 24, reps = 40;
  cublasHandle_t h;
  checkBlas(cublasCreate(&h));
  checkBlas(cublasSetStream(h, STREAM));
  half *raw = init<half>(2 * B * W, 1.f / 32), *direct, *transposed, *packed;
  CK(cudaMalloc(&direct, 2 * B * W * sizeof(half)));
  CK(cudaMalloc(&transposed, 2 * B * W * sizeof(half)));
  CK(cudaMalloc(&packed, B * W * sizeof(half)));
  for (int j = 0; j < 2 * B * W; j += 2 * W) {
    upsw90::packUpW16K<<<2 * W / 256, 256, 0, STREAM>>>(raw + j, direct + j, D, I, 2, true, true);
    upsw90::packUpW16K<<<2 * W / 256, 256, 0, STREAM>>>(raw + j, transposed + j, D, I, 2, true, false);
  }
  auto w = init<half>(B * W, 1.f / 32);
  packWave<<<B * W / 256, 256, 0, STREAM>>>(w, packed, I);
  auto x = init<half>(M * D, 1.f), z = init<half>(M * I, 0.f), y = init<half>(B * M * D, 0.f);
  std::vector<half> ref(B * M * D), tmp(ref.size());
  cudaGraphExec_t handles[4];
  for (int mode = 0; mode < 4; ++mode) {
    auto chain = [&]() {
      diffpdl::Scope overlap(true);
      for (int i = 0; i < B; ++i) {
        if (mode & 2) upsw90::runCt<144>(x, transposed + 2 * i * W, z, M);
        else upsw90::runStream(x, direct + 2 * i * W, z, M);
        half* out = y + i * M * D;
        if (mode & 1) dgemm90::launchShortF16<768, 1536>(z, packed + i * W, out, M);
        else {
          const float one = 1.f, zero = 0.f;
          checkBlas(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, D, M, I,
              &one, w + i * W, CUDA_R_16F, D, z, CUDA_R_16F, I, &zero, out, CUDA_R_16F, D,
              CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
      }
    };
    chain();
    CK(cudaStreamSynchronize(STREAM));
    cudaGraph_t graph;
    CK(cudaStreamBeginCapture(STREAM, cudaStreamCaptureModeGlobal));
    chain();
    CK(cudaStreamEndCapture(STREAM, &graph));
    CK(cudaGraphInstantiate(&handles[mode], graph, nullptr, nullptr, 0));
    CK(cudaGraphDestroy(graph));
    CK(cudaMemsetAsync(y, 0xa0 + mode, ref.size() * sizeof(half), STREAM));
    CK(cudaGraphLaunch(handles[mode], STREAM));
    CK(cudaStreamSynchronize(STREAM));
    CK(cudaMemcpy(tmp.data(), y, ref.size() * sizeof(half), cudaMemcpyDeviceToHost));
    if (!mode) ref = tmp;
    if (memcmp(tmp.data(), ref.data(), ref.size() * sizeof(half))) {
      fprintf(stderr, "short FFN output mismatch in mode %d\n", mode);
      return 3;
    }
  }

  cudaEvent_t a, b;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreate(&b));
  puts("block,original_us,down_only_us,up_only_us,both_us");
  for (int k = -2; k < 16; ++k) {
    float times[4]{};
    for (int j = 0; j < 8; ++j) {
      int mode = ((j < 4 ? j : 7 - j) + k + 4) % 4;
      CK(cudaEventRecord(a, STREAM));
      for (int r = 0; r < reps; ++r) CK(cudaGraphLaunch(handles[mode], STREAM));
      CK(cudaEventRecord(b, STREAM));
      CK(cudaEventSynchronize(b));
      float ms;
      CK(cudaEventElapsedTime(&ms, a, b));
      times[mode] += ms * 500.f / (reps * B);
    }
    if (k >= 0) printf("%d,%.5f,%.5f,%.5f,%.5f\n", k + 1, times[0], times[1], times[2], times[3]);
  }
  for (auto exec : handles) CK(cudaGraphExecDestroy(exec));
  CK(cudaEventDestroy(a));
  CK(cudaEventDestroy(b));
  checkBlas(cublasDestroy(h));
  for (auto p : {raw, direct, transposed, w, packed, x, z, y}) CK(cudaFree(p));
  return 0;
}
