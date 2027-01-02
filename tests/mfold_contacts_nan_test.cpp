// Standalone CPU regression for mfold contact ranking and contacts.json serialization with NaN/Inf scores.
// g++ -std=c++17 -O2 -Wall -Wextra -Werror -D_GLIBCXX_DEBUG -fsanitize=address,undefined -Imfold/src tests/mfold_contacts_nan_test.cpp -o /tmp/mfold_contacts_nan_test && /tmp/mfold_contacts_nan_test
#include "contacts_io.h"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

static std::string readAll(FILE* f) {
  std::rewind(f);
  std::string out;
  char buf[512];
  for (std::size_t n; (n = std::fread(buf, 1, sizeof(buf), f)) > 0;) out.append(buf, n);
  return out;
}

// Independent reference comparator (verbatim original logic, not calling contactScoreSortKey).
static bool refContactScoreBefore(float a, float b) {
  std::uint32_t ba = 0, bb = 0;
  std::memcpy(&ba, &a, sizeof(ba));
  std::memcpy(&bb, &b, sizeof(bb));
  const bool fa = (ba & 0x7f800000u) != 0x7f800000u;
  const bool fb = (bb & 0x7f800000u) != 0x7f800000u;
  if (fa != fb) return fa;
  if (!fa) return false;
  return a > b;
}

static std::vector<std::pair<int, int>> refRankContactPairs(const std::vector<float>& score, int L, int minSep, int top) {
  std::vector<std::pair<int, int>> pairs;
  if (L <= 0 || minSep < 1 || minSep >= L) return pairs;
  const std::size_t nRes = (std::size_t)L;
  if (nRes > std::numeric_limits<std::size_t>::max() / nRes || score.size() < nRes * nRes) return pairs;
  const std::size_t span = (std::size_t)(L - minSep);
  pairs.reserve(span * (span + 1) / 2);
  for (int i = 0; i < L - minSep; ++i)
    for (int j = i + minSep; j < L; ++j) pairs.push_back({i, j});
  std::stable_sort(pairs.begin(), pairs.end(), [&](const std::pair<int, int>& a, const std::pair<int, int>& b) {
    return refContactScoreBefore(score[(std::size_t)a.first * nRes + (std::size_t)a.second],
                                 score[(std::size_t)b.first * nRes + (std::size_t)b.second]);
  });
  if (top > 0 && (std::size_t)top < pairs.size()) pairs.resize((std::size_t)top);
  return pairs;
}

static bool refWriteContactsJson(FILE* f, const std::string& entryId, int L, int minSep, int ensemble,
                                 const std::vector<std::pair<int, int>>& pairs, const std::vector<float>& score) {
  const std::size_t nRes = (std::size_t)L;
  const std::string escaped = mfold::jsonEscape(entryId);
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
    if (mfold::isFiniteFloat(v)) {
      if (std::fprintf(f, "%s%.6g", k ? ", " : "", (double)v) < 0) return false;
    } else {
      if (std::fprintf(f, "%snull", k ? ", " : "") < 0) return false;
    }
  }
  if (std::fprintf(f, "]}\n") < 0) return false;
  return std::ferror(f) == 0;
}

int main(int argc, char** argv) {
  int failures = 0;
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  const float snan = std::numeric_limits<float>::signaling_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  const float fmax = std::numeric_limits<float>::max();
  const float subnorm = std::numeric_limits<float>::denorm_min();

  // 1. Strict weak ordering axioms over finite (including -0.0, subnormals, ±FLT_MAX) and non-finite values.
  {
    const std::vector<float> vals = {qnan, -qnan, snan, -snan, inf, -inf, fmax, 0.9f, 0.5f, 0.5f, subnorm, -subnorm, 0.0f, -0.0f, -0.1f, -fmax};
    for (float a : vals) {
      if (mfold::contactScoreBefore(a, a)) {
        std::fprintf(stderr, "FAIL irreflexivity\n");
        ++failures;
      }
      for (float b : vals) {
        if (mfold::contactScoreBefore(a, b) && mfold::contactScoreBefore(b, a)) {
          std::fprintf(stderr, "FAIL asymmetry\n");
          ++failures;
        }
        for (float c : vals) {
          if (mfold::contactScoreBefore(a, b) && mfold::contactScoreBefore(b, c) &&
              !mfold::contactScoreBefore(a, c)) {
            std::fprintf(stderr, "FAIL strict order transitivity\n");
            ++failures;
          }
          const bool eqAB = !mfold::contactScoreBefore(a, b) && !mfold::contactScoreBefore(b, a);
          const bool eqBC = !mfold::contactScoreBefore(b, c) && !mfold::contactScoreBefore(c, b);
          const bool eqAC = !mfold::contactScoreBefore(a, c) && !mfold::contactScoreBefore(c, a);
          if (eqAB && eqBC && !eqAC) {
            std::fprintf(stderr, "FAIL equivalence transitivity\n");
            ++failures;
          }
        }
      }
    }
  }

  // 2. rankContactPairs places finite pairs descending before NaN/Inf pairs without UB.
  {
    const int L = 9;
    const int minSep = 6;
    // Valid pairs (i, j) with j >= i + 6:
    // (0,6), (0,7), (0,8), (1,7), (1,8), (2,8) -> 6 pairs.
    std::vector<float> score((std::size_t)L * L, 0.0f);
    score[0 * L + 6] = qnan;
    score[0 * L + 7] = 0.25f;
    score[0 * L + 8] = inf;
    score[1 * L + 7] = 0.90f;
    score[1 * L + 8] = -inf;
    score[2 * L + 8] = 0.50f;

    const auto ranked = mfold::rankContactPairs(score, L, minSep, 0);
    const std::vector<std::pair<int, int>> want = {
        {1, 7}, {2, 8}, {0, 7},   // finite descending: 0.90, 0.50, 0.25
        {0, 6}, {0, 8}, {1, 8},   // non-finite in original pair order
    };
    if (ranked != want) {
      std::fprintf(stderr, "FAIL ranked pair order mismatch\n");
      ++failures;
    }

    // --top=2 selects the top 2 finite contacts, not +Inf or NaN; top >= size / INT_MAX keeps all.
    const auto top2 = mfold::rankContactPairs(score, L, minSep, 2);
    if (top2.size() != 2 || top2[0] != std::pair<int, int>{1, 7} || top2[1] != std::pair<int, int>{2, 8}) {
      std::fprintf(stderr, "FAIL top2 selected non-finite contact\n");
      ++failures;
    }
    if (mfold::rankContactPairs(score, L, minSep, 6) != want ||
        mfold::rankContactPairs(score, L, minSep, 100) != want ||
        mfold::rankContactPairs(score, L, minSep, std::numeric_limits<int>::max()) != want) {
      std::fprintf(stderr, "FAIL top >= pairs.size() mismatch\n");
      ++failures;
    }

    // 3. writeContactsJson emits valid JSON `null` for NaN/+Inf/-Inf instead of nan/inf.
    FILE* tmp = std::tmpfile();
    if (!tmp) {
      std::fprintf(stderr, "FAIL tmpfile\n");
      return 1;
    }
    const bool ok = mfold::writeContactsJson(tmp, "seq1", L, minSep, 1, ranked, score);
    const std::string json = readAll(tmp);
    std::fclose(tmp);

    const std::string wantJson =
        "{\"entry_id\": \"seq1\", \"n_residues\": 9, \"min_seq_separation\": 6, \"method\": \"pairwise\",\n"
        " \"n_ensemble\": 1, \"pairs\": [[2, 8], [3, 9], [1, 8], [1, 7], [1, 9], [2, 9]],\n"
        " \"score\": [0.9, 0.5, 0.25, null, null, null]}\n";
    if (!ok || json != wantJson) {
      std::fprintf(stderr, "FAIL json mismatch (ok=%d):\ngot:\n%s\nwant:\n%s\n", (int)ok, json.c_str(), wantJson.c_str());
      ++failures;
    }
  }

  // 4. Boundary inputs for rankContactPairs (including INT_MAX overflow guards).
  {
    const std::vector<float> s4(4, 1.0f);
    if (!mfold::rankContactPairs(s4, 0, 1, 0).empty() ||
        !mfold::rankContactPairs(s4, -3, 1, 0).empty() ||
        !mfold::rankContactPairs(s4, 2, 0, 0).empty() ||
        !mfold::rankContactPairs(s4, 2, -1, 0).empty() ||
        !mfold::rankContactPairs(s4, 2, 2, 0).empty() ||
        !mfold::rankContactPairs(s4, 2, 5, 0).empty() ||
        !mfold::rankContactPairs(s4, 2, std::numeric_limits<int>::max(), 0).empty() ||
        !mfold::rankContactPairs(s4, std::numeric_limits<int>::max(), 6, 0).empty() ||
        !mfold::rankContactPairs(std::vector<float>(3, 1.0f), 2, 1, 0).empty()) {
      std::fprintf(stderr, "FAIL rankContactPairs boundary inputs\n");
      ++failures;
    }
    const auto negTop = mfold::rankContactPairs(s4, 2, 1, -5);
    if (negTop.size() != 1 || negTop[0] != std::pair<int, int>{0, 1}) {
      std::fprintf(stderr, "FAIL rankContactPairs negative top\n");
      ++failures;
    }
  }

  // 5. writeContactsJson: exact finite formatting (including -0.0f, ±FLT_MAX, ±subnormal, sNaN, -qNaN),
  //    internal JSON escaping (quotes, backslashes, control chars, embedded NUL, UTF-8), empty pairs,
  //    bounds validation, and stream write failure handling.
  {
    // Exact -0.0f preservation via %.6g (valid JSON `-0`) plus extreme floats and non-finite variants.
    const int L = 3;
    std::vector<float> s9 = {-0.0f, fmax, -fmax, subnorm, -subnorm, snan, -qnan, inf, -inf};
    const std::vector<std::pair<int, int>> ps = {
        {0, 0}, {0, 1}, {0, 2}, {1, 0}, {1, 1}, {1, 2}, {2, 0}, {2, 1}, {2, 2},
    };
    FILE* tmp = std::tmpfile();
    if (!tmp) return 1;
    std::string rawId = "a\"b\\c\n\t\x01";
    rawId.push_back('\0');
    rawId += "\xc3\xa9";  // UTF-8 'é'
    const bool ok = mfold::writeContactsJson(tmp, rawId, L, 1, 2, ps, s9);
    const std::string json = readAll(tmp);
    std::fclose(tmp);
    char expectedNums[256];
    std::snprintf(expectedNums, sizeof(expectedNums), "%.6g, %.6g, %.6g, %.6g, %.6g",
                  (double)s9[0], (double)s9[1], (double)s9[2], (double)s9[3], (double)s9[4]);
    const std::string wantJson =
        std::string("{\"entry_id\": \"a\\\"b\\\\c\\n\\t\\u0001\\u0000\xc3\xa9\", \"n_residues\": 3, \"min_seq_separation\": 1, \"method\": \"pairwise\",\n") +
        " \"n_ensemble\": 2, \"pairs\": [[1, 1], [1, 2], [1, 3], [2, 1], [2, 2], [2, 3], [3, 1], [3, 2], [3, 3]],\n" +
        " \"score\": [" + expectedNums + ", null, null, null, null]}\n";
    if (!ok || json != wantJson) {
      std::fprintf(stderr, "FAIL escaping/extreme json (ok=%d):\ngot:\n%s\nwant:\n%s\n", (int)ok, json.c_str(), wantJson.c_str());
      ++failures;
    }
#ifndef __FAST_MATH__
    if (json.find("1.4013e-45, -1.4013e-45") == std::string::npos) {
      std::fprintf(stderr, "FAIL expected exact subnormal formatting under IEEE-754: %s\n", json.c_str());
      ++failures;
    }
#endif

    FILE* tmpEmpty = std::tmpfile();
    if (!tmpEmpty) return 1;
    const bool okEmpty = mfold::writeContactsJson(tmpEmpty, "empty", 0, 6, 1, {}, {});
    const std::string ej = readAll(tmpEmpty);
    std::fclose(tmpEmpty);
    const std::string wantEmpty =
        "{\"entry_id\": \"empty\", \"n_residues\": 0, \"min_seq_separation\": 6, \"method\": \"pairwise\",\n"
        " \"n_ensemble\": 1, \"pairs\": [],\n"
        " \"score\": []}\n";
    if (!okEmpty || ej != wantEmpty) {
      std::fprintf(stderr, "FAIL empty pairs json (ok=%d): %s\n", (int)okEmpty, ej.c_str());
      ++failures;
    }

    // Stream write error returns false immediately without throwing.
    FILE* ro = std::fopen("/dev/null", "r");
    if (!ro) {
      std::fprintf(stderr, "FAIL fopen /dev/null r\n");
      return 1;
    }
    const std::vector<float> s4 = {0.0f, 0.5f, 0.0f, 0.0f};
    if (mfold::writeContactsJson(ro, "ro", 2, 1, 1, {{0, 1}}, s4)) {
      std::fprintf(stderr, "FAIL expected writeContactsJson false on read-only FILE*\n");
      ++failures;
    }
    std::fclose(ro);

    auto expectThrow = [&](auto fn, const char* label) {
      try {
        fn();
        std::fprintf(stderr, "FAIL expected throw: %s\n", label);
        ++failures;
      } catch (const std::exception&) {
      }
    };
    FILE* tmpErr = std::tmpfile();
    if (!tmpErr) return 1;
    expectThrow([&] { (void)mfold::writeContactsJson(nullptr, "x", 2, 1, 1, {}, s4); }, "null FILE*");
    expectThrow([&] { (void)mfold::writeContactsJson(tmpErr, "x", -1, 1, 1, {}, s4); }, "negative L");
    expectThrow([&] { (void)mfold::writeContactsJson(tmpErr, "x", 0, 1, 1, {{0, 0}}, s4); }, "L==0 non-empty pairs");
    expectThrow([&] { (void)mfold::writeContactsJson(tmpErr, "x", 10, 6, 1, {{1, 0}}, s4); }, "truncated score");
    expectThrow([&] { (void)mfold::writeContactsJson(tmpErr, "x", 2, 1, 1, {{-1, 0}}, s4); }, "negative pair.first");
    expectThrow([&] { (void)mfold::writeContactsJson(tmpErr, "x", 2, 1, 1, {{0, -1}}, s4); }, "negative pair.second");
    expectThrow([&] { (void)mfold::writeContactsJson(tmpErr, "x", 2, 1, 1, {{2, 0}}, s4); }, "pair.first >= L");
    expectThrow([&] { (void)mfold::writeContactsJson(tmpErr, "x", 2, 1, 1, {{0, 2}}, s4); }, "pair.second >= L");
    expectThrow([&] { (void)mfold::writeContactsJson(tmpErr, "x", 2, 1, 1, {{0, 1}, {0, 2}}, s4); }, "valid first + invalid second pair");
    if (std::ftell(tmpErr) != 0) {
      std::fprintf(stderr, "FAIL rejected writeContactsJson wrote partial output\n");
      ++failures;
    }
    std::fclose(tmpErr);

    // 6. Larger L (> 100 pairs) exercises std::stable_sort merge path:
    //    verify exact permutation, finite-before-non-finite, direct descending finite order,
    //    and stability of both finite ties and non-finite ties.
    const int bigL = 24;
    const std::size_t bigLU = (std::size_t)bigL;
    const std::size_t wantCount = (std::size_t)((bigL - 6) * (bigL - 5) / 2);
    std::vector<float> bigScore(bigLU * bigLU, 0.25f);
    for (int i = 0; i < bigL; ++i) {
      for (int j = i + 6; j < bigL; ++j) {
        const std::size_t idx = (std::size_t)i * bigLU + (std::size_t)j;
        if ((i + j) % 5 == 0) bigScore[idx] = qnan;
        else if ((i + j) % 7 == 0) bigScore[idx] = inf;
        else if ((i + j) % 11 == 0) bigScore[idx] = -inf;
        else bigScore[idx] = (float)((i * 3 + j) % 4) * 0.25f;
      }
    }
    const auto bigRanked = mfold::rankContactPairs(bigScore, bigL, 6, 0);
    if (bigRanked.size() != wantCount) {
      std::fprintf(stderr, "FAIL bigRanked size\n");
      ++failures;
    }
    std::vector<unsigned char> seen(bigLU * bigLU, 0);
    bool seenNonFinite = false;
    for (std::size_t k = 0; k < bigRanked.size(); ++k) {
      const int pi = bigRanked[k].first, pj = bigRanked[k].second;
      if (pi < 0 || pj < pi + 6 || pj >= bigL) {
        std::fprintf(stderr, "FAIL bigRanked invalid pair (%d,%d)\n", pi, pj);
        ++failures;
        break;
      }
      const std::size_t idx = (std::size_t)pi * bigLU + (std::size_t)pj;
      if (seen[idx]) {
        std::fprintf(stderr, "FAIL bigRanked duplicate pair (%d,%d)\n", pi, pj);
        ++failures;
        break;
      }
      seen[idx] = 1;
      const float v = bigScore[idx];
      const bool fv = mfold::isFiniteFloat(v);
      if (!fv) {
        seenNonFinite = true;
      } else if (seenNonFinite) {
        std::fprintf(stderr, "FAIL finite pair after non-finite pair in bigRanked\n");
        ++failures;
        break;
      }
      if (k > 0) {
        const float prev = bigScore[(std::size_t)bigRanked[k - 1].first * bigLU + (std::size_t)bigRanked[k - 1].second];
        const bool fp = mfold::isFiniteFloat(prev);
        if (fp && fv) {
          if (prev < v) {
            std::fprintf(stderr, "FAIL bigRanked finite out of descending order at %zu\n", k);
            ++failures;
            break;
          }
          if (prev == v && !(bigRanked[k - 1] < bigRanked[k])) {
            std::fprintf(stderr, "FAIL bigRanked finite tie stability broken at %zu\n", k);
            ++failures;
            break;
          }
        } else if (!fp && !fv && !(bigRanked[k - 1] < bigRanked[k])) {
          std::fprintf(stderr, "FAIL bigRanked non-finite stability broken at %zu\n", k);
          ++failures;
          break;
        }
      }
    }
    std::size_t seenCount = 0;
    for (unsigned char b : seen) seenCount += b;
    if (seenCount != wantCount) {
      std::fprintf(stderr, "FAIL bigRanked not a full permutation (%zu != %zu)\n", seenCount, wantCount);
      ++failures;
    }

    // 7. Sort-key exactness against independent refContactScoreBefore on special values +
    //    50,000 random bit patterns, plus differential parity for top-K and multi-chunk JSON.
    {
#ifdef __FAST_MATH__
      auto isSubnormalBits = [](std::uint32_t b) {
        return (b & 0x7f800000u) == 0u && (b & 0x007fffffu) != 0u;
      };
#endif
      const std::vector<float> specials = {qnan, -qnan, snan, -snan, inf, -inf, fmax, -fmax,
                                           subnorm, -subnorm, 0.0f, -0.0f, 1.0f, -1.0f, 0.5f, -0.5f};
      for (float a : specials) {
        for (float b : specials) {
#ifdef __FAST_MATH__
          std::uint32_t ba = 0, bb = 0;
          std::memcpy(&ba, &a, sizeof(ba));
          std::memcpy(&bb, &b, sizeof(bb));
          if (isSubnormalBits(ba) || isSubnormalBits(bb)) continue;  // crtfastmath FTZ flushes FP `a > b`
#endif
          const bool ref = refContactScoreBefore(a, b);
          const bool got = mfold::contacts_detail::contactScoreSortKey(a) <
                           mfold::contacts_detail::contactScoreSortKey(b);
          if (ref != got) {
            std::fprintf(stderr, "FAIL contactScoreSortKey mismatch on special values\n");
            ++failures;
          }
        }
      }
      std::mt19937 rng(1337);
      for (int iter = 0; iter < 50000; ++iter) {
        std::uint32_t ba = rng(), bb = rng();
#ifdef __FAST_MATH__
        if (isSubnormalBits(ba) || isSubnormalBits(bb)) continue;
#endif
        float a = 0.0f, b = 0.0f;
        std::memcpy(&a, &ba, sizeof(a));
        std::memcpy(&b, &bb, sizeof(b));
        const bool ref = refContactScoreBefore(a, b);
        const bool got = mfold::contacts_detail::contactScoreSortKey(a) <
                         mfold::contacts_detail::contactScoreSortKey(b);
        if (ref != got) {
          std::fprintf(stderr, "FAIL contactScoreSortKey mismatch for bits 0x%08x vs 0x%08x\n", ba, bb);
          ++failures;
          break;
        }
      }

      // Differential test on L=100 (4,465 pairs -> >100 KiB JSON across multiple 64 KiB flushes)
      // with ties, -0.0f, +0.0f, subnormals, NaN, +/-Inf.
      const int dL = 100;
      std::vector<float> dScore((std::size_t)dL * dL, 0.0f);
      for (std::size_t idx = 0; idx < dScore.size(); ++idx) {
        const std::uint32_t r = rng() % 20;
        if (r == 0) dScore[idx] = qnan;
        else if (r == 1) dScore[idx] = inf;
        else if (r == 2) dScore[idx] = -inf;
        else if (r == 3) dScore[idx] = -0.0f;
        else if (r == 4) dScore[idx] = 0.0f;
#ifndef __FAST_MATH__
        else if (r == 5) dScore[idx] = subnorm;
        else if (r == 6) dScore[idx] = -subnorm;
#endif
        else dScore[idx] = (float)((int)(rng() % 17) - 8) * 0.125f;  // heavy ties
      }
      for (int topVal : {0, 1, 7, 50, 500, 4464, 4465, 5000}) {
        const auto refP = refRankContactPairs(dScore, dL, 6, topVal);
        const auto gotP = mfold::rankContactPairs(dScore, dL, 6, topVal);
        if (gotP != refP) {
          std::fprintf(stderr, "FAIL rankContactPairs parity mismatch for top=%d\n", topVal);
          ++failures;
          break;
        }
      }
      const auto allP = mfold::rankContactPairs(dScore, dL, 6, 0);
      FILE* fRef = std::tmpfile();
      FILE* fGot = std::tmpfile();
      if (!fRef || !fGot) return 1;
      const bool okRef = refWriteContactsJson(fRef, "chunk_test", dL, 6, 4, allP, dScore);
      const bool okGot = mfold::writeContactsJson(fGot, "chunk_test", dL, 6, 4, allP, dScore);
      const std::string sRef = readAll(fRef);
      const std::string sGot = readAll(fGot);
      std::fclose(fRef);
      std::fclose(fGot);
      if (!okRef || !okGot || sGot != sRef || sGot.size() <= 65536) {
        std::fprintf(stderr, "FAIL multi-chunk writeContactsJson mismatch (okRef=%d okGot=%d sz=%zu)\n",
                     (int)okRef, (int)okGot, sGot.size());
        ++failures;
      }
    }
  }

  if (failures) return 1;

  if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
    const int bL = 1000;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> bScore((std::size_t)bL * bL);
    for (auto& v : bScore) v = dist(rng);

    auto benchRank = [&](int topVal, int reps) {
      auto t0 = std::chrono::steady_clock::now();
      std::size_t cRef = 0;
      for (int r = 0; r < reps; ++r) cRef += refRankContactPairs(bScore, bL, 6, topVal).size();
      auto t1 = std::chrono::steady_clock::now();
      std::size_t cGot = 0;
      for (int r = 0; r < reps; ++r) cGot += mfold::rankContactPairs(bScore, bL, 6, topVal).size();
      auto t2 = std::chrono::steady_clock::now();
      if (cRef != cGot) std::abort();
      const double refMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
      const double gotMs = std::chrono::duration<double, std::milli>(t2 - t1).count();
      std::printf("BENCH rankContactPairs(L=%d, top=%d) x%d: baseline=%.2f ms, opt=%.2f ms, speedup=%.2fx\n",
                  bL, topVal, reps, refMs, gotMs, refMs / gotMs);
    };
    benchRank(1000, 10);
    benchRank(0, 5);

    const auto topPairs = mfold::rankContactPairs(bScore, bL, 6, 0);  // ~494k pairs
    auto t0 = std::chrono::steady_clock::now();
    FILE* f1 = std::fopen("/dev/null", "w");
    if (!refWriteContactsJson(f1, "bench", bL, 6, 4, topPairs, bScore)) std::abort();
    std::fclose(f1);
    auto t1 = std::chrono::steady_clock::now();
    FILE* f2 = std::fopen("/dev/null", "w");
    if (!mfold::writeContactsJson(f2, "bench", bL, 6, 4, topPairs, bScore)) std::abort();
    std::fclose(f2);
    auto t2 = std::chrono::steady_clock::now();
    const double refMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double gotMs = std::chrono::duration<double, std::milli>(t2 - t1).count();
    std::printf("BENCH writeContactsJson(L=%d, %zu pairs): baseline=%.2f ms, opt=%.2f ms, speedup=%.2fx\n",
                bL, topPairs.size(), refMs, gotMs, refMs / gotMs);
  }

  std::puts("PASS mfold_contacts_nan_test");
  return 0;
}
