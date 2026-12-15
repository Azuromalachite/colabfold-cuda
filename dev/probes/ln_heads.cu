// Compiled by ln_heads.sh after the two lnHeadsK definitions.
template<class T> T* fixture(size_t count, float shift = 0.f) {
  std::vector<T> host(count);
  for (auto& x : host) x = T(shift + 3.f * (float(rand()) / RAND_MAX - .5f));
  T* device;
  CK(cudaMalloc(&device, count * sizeof(T)));
  CK(cudaMemcpy(device, host.data(), count * sizeof(T), cudaMemcpyHostToDevice));
  return device;
}

int main(int argc, char** argv) {
  int n = argc == 2 ? atoi(argv[1]) : 0;
  if (n < 1 || n > 4096) return 2;
  srand(23);
  size_t rows = size_t(n) * n;
  int stride = (n + 31) & ~31;
  auto x = fixture<__nv_bfloat16>(rows * 128, .3f);
  auto scale = fixture<float>(128, 1.f), offset = fixture<float>(128), bias = fixture<float>(rows);
  auto w = fixture<half>(128 * 16);
  size_t bytes = std::max(rows * 16 * sizeof(float), size_t(n) * stride * 16 * sizeof(half));
  float* out[2];
  for (int i = 0; i < 2; ++i) CK(cudaMalloc(&out[i], bytes));
  auto run = [&](int arm, int mode) {
    // Modes 0/1 are the single track without/with bias. Modes 2/3 are
    // the AF2 pair bias, including the transposed and padded layout.
    constexpr int smem = 128 * (136 + 24) * 2;
    auto kernel = arm ? candidate::lnHeadsK<128,16,8,__nv_bfloat16>
                      : control::lnHeadsK<128,16,8,__nv_bfloat16>;
    kernel<<<(rows + 127) / 128, 256, smem>>>(
        reinterpret_cast<const float*>(x), scale, offset, w, mode < 2 ? out[arm] : nullptr,
        rows, mode >= 2 ? reinterpret_cast<half*>(out[arm]) : nullptr, n, 16, stride,
        mode == 3, 0, nullptr, mode == 1 ? bias : nullptr);
  };
  for (int mode = 0; mode < 4; ++mode) {
    size_t size = mode < 2 ? rows * 16 * sizeof(float) : size_t(n) * stride * 16 * sizeof(half);
    std::vector<unsigned char> host[2];
    for (int arm = 0; arm < 2; ++arm) {
      host[arm].resize(size);
      CK(cudaMemset(out[arm], arm + 1, bytes));
      run(arm, mode);
      CK(cudaGetLastError());
      CK(cudaMemcpy(host[arm].data(), out[arm], size, cudaMemcpyDeviceToHost));
    }
    if (host[0] != host[1]) {
      fprintf(stderr, "mismatch n=%d mode=%d\n", n, mode);
      return 1;
    }
  }
  cudaEvent_t start, end;
  CK(cudaEventCreate(&start));
  CK(cudaEventCreate(&end));
  std::vector<float> us[2];
  for (int i = 0; i < 104; ++i) {
    int arm = (i ^ (i >> 1)) & 1;
    CK(cudaEventRecord(start));
    for (int j = 0; j < 10; ++j) run(arm, 0);
    CK(cudaEventRecord(end));
    CK(cudaEventSynchronize(end));
    float ms;
    CK(cudaEventElapsedTime(&ms, start, end));
    if (i >= 4) us[arm].push_back(100.f * ms);
  }
  for (auto& v : us) std::sort(v.begin(), v.end());
  printf("n=%d exact in 4 modes, %.2f -> %.2f us (%.3fx)\n", n, us[0][25], us[1][25], us[0][25]/us[1][25]);
}
