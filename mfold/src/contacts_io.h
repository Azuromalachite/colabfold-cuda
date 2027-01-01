#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace mfold {

// Bitwise IEEE-754 finiteness test so host -ffast-math / -ffinite-math-only
// cannot fold away NaN/Inf detection.
inline bool isFiniteFloat(float v) {
  static_assert(sizeof(float) == sizeof(std::uint32_t) && std::numeric_limits<float>::is_iec559,
                "IEEE-754 32-bit float required");
  std::uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return (bits & 0x7f800000u) != 0x7f800000u;
}

inline std::string jsonEscape(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  for (unsigned char ch : s) {
    switch (ch) {
      case '"':  out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (ch < 0x20) {
          char buf[7];
          std::snprintf(buf, sizeof(buf), "\\u%04X", (unsigned)ch);
          out += buf;
        } else {
          out += (char)ch;
        }
    }
  }
  return out;
}

// Strict weak ordering for MarinFold contact scores: finite scores descending,
// followed by non-finite (NaN/Inf) scores in stable original pair order.
inline bool contactScoreBefore(float a, float b) {
  const bool fa = isFiniteFloat(a), fb = isFiniteFloat(b);
  if (fa != fb) return fa;
  if (!fa) return false;
  return a > b;
}

inline std::vector<std::pair<int, int>> rankContactPairs(const std::vector<float>& score, int L, int minSep, int top) {
  std::vector<std::pair<int, int>> pairs;
  if (L <= 0 || minSep < 1 || minSep >= L) return pairs;
  const std::size_t nRes = (std::size_t)L;
  if (nRes > std::numeric_limits<std::size_t>::max() / nRes || score.size() < nRes * nRes) return pairs;
  const std::size_t span = (std::size_t)(L - minSep);
  pairs.reserve(span * (span + 1) / 2);
  for (int i = 0; i < L - minSep; ++i)
    for (int j = i + minSep; j < L; ++j) pairs.push_back({i, j});
  std::stable_sort(pairs.begin(), pairs.end(), [&](const std::pair<int, int>& a, const std::pair<int, int>& b) {
    return contactScoreBefore(score[(std::size_t)a.first * nRes + (std::size_t)a.second],
                              score[(std::size_t)b.first * nRes + (std::size_t)b.second]);
  });
  if (top > 0 && (std::size_t)top < pairs.size()) pairs.resize((std::size_t)top);
  return pairs;
}

// Returns false immediately on any stream write failure (leaving ferror(f) set).
inline bool writeContactsJson(FILE* f, const std::string& entryId, int L, int minSep, int ensemble,
                              const std::vector<std::pair<int, int>>& pairs, const std::vector<float>& score) {
  if (!f) throw std::invalid_argument("writeContactsJson: null FILE*");
  if (L < 0) throw std::invalid_argument("writeContactsJson: negative L");
  const std::size_t nRes = (std::size_t)L;
  if (!pairs.empty() && nRes > 0 && nRes > std::numeric_limits<std::size_t>::max() / nRes)
    throw std::out_of_range("writeContactsJson: L*L overflows size_t");
  for (const auto& p : pairs) {
    if (p.first < 0 || p.second < 0 || p.first >= L || p.second >= L ||
        (std::size_t)p.first * nRes + (std::size_t)p.second >= score.size())
      throw std::out_of_range("writeContactsJson: pair index out of bounds for L/score");
  }
  const std::string escaped = jsonEscape(entryId);
  if (std::fprintf(f, "{\"entry_id\": \"%s\", \"n_residues\": %d, \"min_seq_separation\": %d, \"method\": \"pairwise\",\n",
                   escaped.c_str(), L, minSep) < 0)
    return false;
  if (std::fprintf(f, " \"n_ensemble\": %d, \"pairs\": [", ensemble) < 0) return false;
  for (std::size_t k = 0; k < pairs.size(); ++k) {
    if (std::fprintf(f, "%s[%lld, %lld]", k ? ", " : "", (long long)pairs[k].first + 1,
                     (long long)pairs[k].second + 1) < 0)
      return false;
  }
  if (std::fprintf(f, "],\n \"score\": [") < 0) return false;
  for (std::size_t k = 0; k < pairs.size(); ++k) {
    const float v = score[(std::size_t)pairs[k].first * nRes + (std::size_t)pairs[k].second];
    if (isFiniteFloat(v)) {
      if (std::fprintf(f, "%s%.6g", k ? ", " : "", (double)v) < 0) return false;
    } else {
      if (std::fprintf(f, "%snull", k ? ", " : "") < 0) return false;
    }
  }
  if (std::fprintf(f, "]}\n") < 0) return false;
  return std::ferror(f) == 0;
}

}  // namespace mfold
