#pragma once
#include <charconv>
#include <cmath>
#include <future>
#include <cstring>
#include <algorithm>
#include <string>
#include <thread>
#include <vector>

// The confidence files use fixed two-place decimals. Store the separator
// with each field so every common value needs one seven-byte copy.
namespace matrixjson {
struct Fields {
  char text[10000][8]{};
  Fields() {
    for (int i = 0; i < 10000; ++i) {
      auto p = text[i];
      p[0] = '0' + i / 1000; p[1] = '0' + i / 100 % 10; p[2] = '.';
      p[3] = '0' + i / 10 % 10; p[4] = '0' + i % 10; p[5] = ','; p[6] = ' ';
    }
  }
};

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("O3")))
#endif
inline void appendRows(std::string& json, const float* values, int n, int i0, int i1) {
  static const Fields fields;
  char buf[8192];
  for (int i = i0; i < i1; ++i) {
    json += i ? ",\n  [" : "[";
    char* out = buf;
    for (int k = 0; k < n; ++k) {
      if (out - buf > (int)sizeof(buf) - 66) { json.append(buf, out); out = buf; }
      float v = values[(size_t)i * n + k];
      if (v >= 0 && v < 99.99f && !std::signbit(v)) {
        // Scaling binary32 by 100 is exact in binary64. Round half to
        // even as in to_chars, including exactly representable ties.
        double x = (double)v * 100;
        unsigned q = (unsigned)(x + 0.5);
        q -= (q - x == 0.5) & (q & 1);
        unsigned skip = q < 1000;
        std::memcpy(out, fields.text[q] + skip, 7);
        out += 7 - skip;
      } else {
        out = std::to_chars(out, out + 64, v, std::chars_format::fixed, 2).ptr;
        *out++ = ','; *out++ = ' ';
      }
    }
    json.append(buf, out - 2);
    json += ']';
  }
}
inline void append(std::string& json, const std::vector<float>& values, int n) {
  json += '[';
  appendRows(json, values.data(), n, 0, n);
  json += ']';
}
// Adapted from NEON e95bd0eb. Split only large matrices. Each worker
// owns whole rows, so every comma stays with the same row as in append.
inline std::vector<std::string> pieces(const std::vector<float>& values, int n) {
  static const int cap = std::max(1, std::min(8, int(std::thread::hardware_concurrency() / 2)));
  int parts = std::min(cap, n < 320 ? 1 : n < 800 ? 4 : 8);
  std::vector<std::string> out(parts);
  auto render = [&](int k) {
    int lo = n * k / parts, hi = n * (k + 1) / parts;
    auto& s = out[k];
    s.reserve(size_t(hi - lo) * n * 7 + 16);
    if (!k) s += '[';
    appendRows(s, values.data(), n, lo, hi);
    if (k == parts - 1) s += ']';
  };
  std::vector<std::future<void>> workers;
  for (int k = 1; k < parts; ++k)
    workers.push_back(std::async(std::launch::async | std::launch::deferred, render, k));
  render(0);
  for (auto& worker : workers) worker.get();
  return out;
}
}  // namespace matrixjson
