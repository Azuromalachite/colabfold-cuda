// One-kernel harnesses (dev/kbench.sh <harness.cu>): a kernel on the operands LF_DUMP_DIR wrote from a real fold
// (common.cuh's lfDump), timed alone and compared with the output the production form wrote. Seconds to build.
#pragma once
#include <cuda_runtime.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
namespace kb {
// (a harness must never WRITE dumps: the launchers it calls carry the dump sites, and LF_DUMP_DIR is set to read them -
// an 8-bit trial once overwrote its own reference this way. No call index matches -1.)
static const int noDumps = (setenv("LF_DUMP_CALL", "-1", 1), 0);
inline std::string DIR = getenv("LF_DUMP_DIR") ? getenv("LF_DUMP_DIR") : ".";
// a dumped operand on the device (bytes: its size, when wanted)
template <class T = void> T* load(const std::string& site, size_t* bytes = nullptr) {
  FILE* f = fopen((DIR + "/" + site + ".bin").c_str(), "rb");
  if (!f) { fprintf(stderr, "no %s/%s.bin (fold with LF_DUMP_DIR set)\n", DIR.c_str(), site.c_str()); exit(2); }
  fseek(f, 0, SEEK_END); const size_t n = (size_t)ftell(f); fseek(f, 0, SEEK_SET);
  std::vector<char> h(n); if (fread(h.data(), 1, n, f) != n) exit(2); fclose(f);
  void* d = nullptr; if (cudaMalloc(&d, n ? n : 1) != cudaSuccess || cudaMemcpy(d, h.data(), n, cudaMemcpyHostToDevice) != cudaSuccess) exit(2);
  if (bytes) *bytes = n;
  return (T*)d;
}
// a scalar from the site's note ("L=522 C=128"): its value, else `otherwise`
inline double note(const std::string& site, const std::string& key, double otherwise = 0) {
  FILE* f = fopen((DIR + "/" + site + ".txt").c_str(), "r"); if (!f) return otherwise;
  char buf[4096]; const size_t n = fread(buf, 1, sizeof buf - 1, f); buf[n] = 0; fclose(f);
  const std::string s(buf); const size_t at = s.find(key + "=");
  return at == std::string::npos ? otherwise : atof(s.c_str() + at + key.size() + 1);
}
// microseconds a call: `warm` unmeasured calls, then the best of `rounds` means over `reps`
template <class F> double timeUs(F&& call, int reps = 50, int rounds = 5, int warm = 5) {
  for (int i = 0; i < warm; ++i) call();
  cudaDeviceSynchronize();
  double best = 1e30;
  for (int r = 0; r < rounds; ++r) {
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) call();
    cudaDeviceSynchronize();
    best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps);
  }
  return best;
}
// two device buffers of n T (float, bf16 or f16 as raw 16-bit: give a decoder) - relative rms error and the largest difference
template <class T, class Dec> void compare(const char* what, const T* a, const T* b, size_t n, Dec dec) {
  std::vector<T> ha(n), hb(n);
  cudaMemcpy(ha.data(), a, n * sizeof(T), cudaMemcpyDeviceToHost); cudaMemcpy(hb.data(), b, n * sizeof(T), cudaMemcpyDeviceToHost);
  double se = 0, sr = 0, mx = 0; size_t same = 0;
  for (size_t i = 0; i < n; ++i) {
    const double x = dec(ha[i]), y = dec(hb[i]); se += (x - y) * (x - y); sr += y * y; mx = std::max(mx, std::fabs(x - y));
    same += !memcmp(&ha[i], &hb[i], sizeof(T));
  }
  printf("%s: %s  relative rms %.3e  max |d| %.3e  (%zu of %zu identical)\n", what, same == n ? "BYTE-IDENTICAL" : "differs", sr > 0 ? std::sqrt(se / sr) : 0.0, mx, same, n);
}
// KB_SECONDS=<s>: after its timings a harness runs the call for that long (dev/kbench-power.sh samples the card's power and
// clock meanwhile and prints joules a call) - the card is power-capped through a fold, so a form that draws less at the
// same time is the faster one in the fold
template <class F> void soak(const char* what, F&& call) {
  const double secs = getenv("KB_SECONDS") ? atof(getenv("KB_SECONDS")) : 0;
  if (secs <= 0) return;
  cudaDeviceSynchronize();
  const auto t0 = std::chrono::steady_clock::now(); long long n = 0; double el = 0;
  do {
    for (int i = 0; i < 200; ++i) call();
    cudaDeviceSynchronize(); n += 200;
    el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  } while (el < secs);
  printf("SOAK %s: %lld calls in %.3f s (%.1f us a call)\n", what, n, el, 1e6 * el / n);
}
inline float bf16(uint16_t v) { uint32_t u = (uint32_t)v << 16; float f; memcpy(&f, &u, 4); return f; }
}  // namespace kb
