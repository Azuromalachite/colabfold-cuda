// Exercise the AF3 short token launcher at every supported tail width.
// Write every output element for comparison across independent processes.
#include "../../af3/src/common.cuh"
#include "../../af3/src/diffpdl.cuh"
#define LF_AF3_RING
#include "../../af3/src/flash.cuh"

// Read the byte-packed E4M3 and ordinary half outputs in the same units.
static float tokenValue(const std::vector<uint8_t>& data, size_t i, bool e8) {
  if (!e8) {
    half x;
    memcpy(&x, data.data() + 2 * i, sizeof(x));
    return __half2float(x);
  }
  unsigned v = data[i];
  int e = (v >> 3) & 15, m = v & 7;
  if ((v & 127) == 127) return NAN;
  return (v & 128 ? -1 : 1) * ldexpf(e ? 8 + m : m, (e ? e : 1) - 10);
}

int main(int argc, char** argv) {
  if (argc != 2 || !hopperKernels()) return 1;
  FILE* file = std::fopen(argv[1], "wb");
  if (!file) return 1;
  CK(cudaStreamCreate(&STREAM));
  constexpr int heads = 16, samples = 5, width = heads * 48;
  uint64_t seed = 7;
  auto rnd = [&] {
    seed = seed * 6364136223846793005ull + 1442695040888963407ull;
    return (seed >> 40) / 16777216.f - 0.5f;
  };
  std::vector<float> q(width);
  for (auto& x : q) x = 2 * rnd();
  float* qBias;
  CK(cudaMalloc(&qBias, width * sizeof(float)));
  CK(cudaMemcpy(qBias, q.data(), width * sizeof(float), cudaMemcpyHostToDevice));
  const bool dual = getenv("PROBE_TOK_DUAL") != nullptr;
  const bool five = getenv("PROBE_TOK5") != nullptr;
  const bool six = getenv("PROBE_TOK6") != nullptr;
  const bool paired = getenv("PROBE_TOK_PAIR") != nullptr;
  std::vector<int> lengths;
  if (dual) {
    int sms;
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    if (sms != 114) { fprintf(stderr, "Dual probe requires 114 SMs\n"); return 1; }
    for (int n = 576; n <= 897; ++n) lengths.push_back(n);
  } else if (paired) {
    lengths = {261, 449, 464, 465, 480, 481, 496, 497, 512, 600, 800, 1000, 1200, 1400};
  } else if (five) {
    for (int n = 385; n <= 448; ++n) lengths.push_back(n);
    for (int n = 769; n <= 832; ++n) lengths.push_back(n);
  } else if (six) {
    for (int n = 385; n <= 448; ++n) lengths.push_back(n);
    for (int n = 961; n <= 1024; ++n) lengths.push_back(n);
    for (int n = 1345; n <= 1400; ++n) lengths.push_back(n);
  } else {
    for (int n = 193; n <= 208; ++n) lengths.push_back(n);
  }
  for (int n : lengths) {
    // Check the production short-row padding against the original
    // ungrouped layout with the same logical bias and random sequence.
    const int original = (n + 7) & ~7;
    const bool align = !dual && !five && !six && !paired && n <= 200 && !getenv("AF3_DISABLE_TOK112");
    const int stride = align ? (n + 31) & ~31 : original;
    const size_t count = samples * n * width;
    std::vector<half> packed(4 * count), bias(heads * n * stride);
    for (auto& x : packed) x = __float2half(2 * rnd());
    for (int i = 0; i < heads * n; ++i)
      for (int j = 0; j < original; ++j)
        bias[(size_t)i * stride + j] = __float2half(4 * rnd());
    half *x, *b, *y;
    CK(cudaMalloc(&x, packed.size() * sizeof(half)));
    CK(cudaMalloc(&b, bias.size() * sizeof(half)));
    CK(cudaMalloc(&y, count * sizeof(half)));
    CK(cudaMemcpy(x, packed.data(), packed.size() * sizeof(half), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(b, bias.data(), bias.size() * sizeof(half), cudaMemcpyHostToDevice));
    for (int mode = 0; mode < 4; ++mode) {
      tk90::linearPV = (mode & 2) != 0;
      tk90::TOK90_E8 = (mode & 1) ? 2.f : 0.f;
      std::vector<uint8_t> result(count * ((mode & 1) ? 1 : 2));
      if (dual) {
        fl90::obScale32 = false;  // Also exercise AF3 eligibility.
        auto run = [&](bool control, int sentinel) {
          if (control) setenv("AF3_DISABLE_TOK_DUAL", "1", 1);
          else unsetenv("AF3_DISABLE_TOK_DUAL");
          CK(cudaMemsetAsync(y, sentinel, result.size(), STREAM));
          tk90::run(x, b, stride, y, n, heads, samples, 1.f / sqrtf(48.f), qBias);
          CK(cudaMemcpyAsync(result.data(), y, result.size(), cudaMemcpyDeviceToHost, STREAM));
          CK(cudaStreamSynchronize(STREAM));
        };
        run(true, 0x55);
        auto reference = result;
        run(false, 0xaa);
        const bool changed = mode >= 2 && n >= 577 && n <= 896;
        if ((reference != result) != changed) {
          fprintf(stderr, "Unexpected dispatch at %d mode %d\n", n, mode);
          return 2;
        }
        if (!changed) continue;
        auto first = result;
        run(false, 0x55);
        if (result != first) { fprintf(stderr, "Unstable output at %d mode %d\n", n, mode); return 3; }
        double norm = 0, err = 0;
        for (size_t i = 0; i < count; ++i) {
          double a = tokenValue(reference, i, mode & 1), b = tokenValue(result, i, mode & 1);
          norm += a * a;
          err += (a - b) * (a - b);
        }
        double relative = sqrt(err / norm);
        printf("%d mode %d relative RMS %.6f\n", n, mode, relative);
        if (!(relative < (mode & 1 ? 0.02 : 0.01))) return 4;
        continue;
      }
      // Distinct sentinels expose unwritten positions even if both layouts miss one.
      const char* control = five ? "AF3_DISABLE_TOK5" : paired ? "PROBE_SPLIT" : six ? "AF3_DISABLE_TOK6" : "AF3_DISABLE_TOK112";
      CK(cudaMemsetAsync(y, getenv(control) ? 0x55 : 0xaa, result.size(), STREAM));
      if (five || six || paired) tk90::run(x, b, stride, y, n, heads, samples, 1.f / sqrtf(48.f), qBias);
      else tk90::runR4OneWave(x, b, stride, y, n, heads, samples, 1.f / sqrtf(48.f), qBias);
      CK(cudaStreamSynchronize(STREAM));
      CK(cudaMemcpy(result.data(), y, result.size(), cudaMemcpyDeviceToHost));
      if (std::fwrite(result.data(), 1, result.size(), file) != result.size()) return 1;
    }
    CK(cudaFree(y)); CK(cudaFree(b)); CK(cudaFree(x));
  }
  CK(cudaFree(qBias));
  CK(cudaStreamDestroy(STREAM));
  return std::fclose(file) != 0;
}
