// Compare the original 128-wide persistent path and both ordered schedules.
// Every projection uses a distinct pair of gate and value weights.
template <bool E8>
static int checkStream(int rows) {
  using T = std::conditional_t<E8, uint8_t, half>;
  constexpr int K = 768, H = 1536, N = 24, W = 2 * K * H;
  if (rows < 192 || rows > 20480 || rows % 16) return 2;
  auto raw = init<half>(N * W, 1.f / 32);
  T* weights[3];
  for (int j : {0, 1, 2}) {
    CK(cudaMalloc(&weights[j], N * W * sizeof(T)));
    for (int i = 0; i < N * W; i += W) {
      if constexpr (E8)
        upsw90::packUpW8K<<<W / 256, 256, 0, STREAM>>>(raw + i, weights[j] + i, 256.f, K, H, 2, j != 0, false, j == 2);
      else
        upsw90::packUpW16K<<<W / 256, 256, 0, STREAM>>>(raw + i, weights[j] + i, K, H, 2, j != 0, j != 0);
    }
    CK(cudaGetLastError());
  }
  CK(cudaFree(raw));
  auto x = init<T>(rows * K, E8 ? 24.f : 1.5f);
  size_t len = rows * H, bytes = (len + 16 * H) * sizeof(T);
  T* out;
  CK(cudaMalloc(&out, bytes));
  auto run = [&](int a, int i) {
    auto w = weights[a] + i * W;
    if (a == 2)
      upsw90::runStream<128>(x, w, out, rows, 1.f / 4096, 4.f);
    else if (a == 1)
      upsw90::runStream(x, w, out, rows, 1.f / 4096, 4.f);
    else if constexpr (E8)
      upsw90::launchPers<128, 4>(x, w, out, rows, K, H, 1.f / 4096, 4.f);
    else
      upsw90::launchPersF16<128, 4>(x, w, out, rows, K, H);
  };
  std::vector<unsigned char> expected(bytes), actual(bytes);
  for (int i = 0; i < N; ++i)
    for (int a : {0, 1, 2}) {
      CK(cudaMemsetAsync(out, 0, bytes, STREAM));
      CK(cudaMemsetAsync(out, a ? 0xff : 0, len * sizeof(T), STREAM));
      run(a, i);
      auto& host = a ? actual : expected;
      CK(cudaMemcpyAsync(host.data(), out, bytes, cudaMemcpyDeviceToHost, STREAM));
      CK(cudaStreamSynchronize(STREAM));
      if ((a && actual != expected) ||
          std::any_of(host.begin() + len * sizeof(T), host.end(), [](unsigned char v) { return v != 0; })) {
        fprintf(stderr, "mismatch at %d rows, arm %d, layer %d\n", rows, a, i);
        return 1;
      }
    }
  cudaGraphExec_t exec[3];
  for (int a : {0, 1, 2}) {
    cudaGraph_t graph;
    CK(cudaStreamBeginCapture(STREAM, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < N; ++i) run(a, i);
    CK(cudaStreamEndCapture(STREAM, &graph));
    CK(cudaGraphInstantiate(&exec[a], graph, 0));
    CK(cudaGraphDestroy(graph));
  }
  cudaEvent_t start, stop;
  CK(cudaEventCreate(&start));
  CK(cudaEventCreate(&stop));
  for (int i = 0; i < 60; ++i) CK(cudaGraphLaunch(exec[i % 3], STREAM));
  std::vector<float> times[3];
  for (int round = 0; round < 12; ++round)
    for (int j = 0; j < 3; ++j) {
      int a = (round / 2 + (round % 2 ? 2 - j : j)) % 3;
      CK(cudaEventRecord(start, STREAM));
      for (int k = 0; k < 16; ++k) CK(cudaGraphLaunch(exec[a], STREAM));
      CK(cudaEventRecord(stop, STREAM));
      CK(cudaEventSynchronize(stop));
      float ms;
      CK(cudaEventElapsedTime(&ms, start, stop));
      times[a].push_back(ms * 1000 / (16 * N));
    }
  printf("%d rows %d-bit us original / 192x192 / 128x256", rows, E8 ? 8 : 16);
  for (auto& t : times) {
    std::sort(t.begin(), t.end());
    printf(" %.3f", (t[5] + t[6]) / 2);
  }
  puts("");
  for (auto g : exec) CK(cudaGraphExecDestroy(g));
  CK(cudaEventDestroy(start));
  CK(cudaEventDestroy(stop));
  for (auto p : {weights[0], weights[1], weights[2], x, out}) CK(cudaFree(p));
  return 0;
}
