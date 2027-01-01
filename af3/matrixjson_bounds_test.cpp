// Standalone CPU regression for matrixjson.cuh. Run with both -DLF_HOST_TAIL=0 and =1.
#include "src/matrixjson.cuh"
#include <atomic>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

static int expectEq(const char* label, const std::string& got, const std::string& want) {
  if (got == want) return 0;
  std::fprintf(stderr, "FAIL %s: got %s, want %s\n", label, got.c_str(), want.c_str());
  return 1;
}

int main() {
  int failures = 0;

  // 1. appendRow with n=0 and n=-1 must not compute out - 2 before buf.
  {
    std::string s = "[";
    matrixjson::appendRow(s, nullptr, 0);
    s += "]";
    failures += expectEq("appendRow n=0", s, "[]");

    std::string sNeg = "[";
    matrixjson::appendRow(sNeg, nullptr, -1);
    sNeg += "]";
    failures += expectEq("appendRow n=-1", sNeg, "[]");
  }

  // 2. appendRows with n=0 (and n=-1) and non-empty row range must emit clean empty rows.
  {
    std::string s;
    matrixjson::appendRows(s, nullptr, 0, 0, 2);
    failures += expectEq("appendRows n=0 [0,2)", s, "[],\n  []");

    std::string sSingle;
    matrixjson::appendRows(sSingle, nullptr, 0, 0, 1);
    failures += expectEq("appendRows n=0 [0,1)", sSingle, "[]");

    std::string sNeg;
    matrixjson::appendRows(sNeg, nullptr, -1, 0, 2);
    failures += expectEq("appendRows n=-1 [0,2)", sNeg, "[],\n  []");
  }

  // 3. hostThreads with grain=0 must return 1 instead of dividing by zero.
  {
    const int t0 = matrixjson::hostThreads(100, 0);
    if (t0 != 1) {
      std::fprintf(stderr, "FAIL hostThreads(100, 0): got %d, want 1\n", t0);
      ++failures;
    }
    const int tPos = matrixjson::hostThreads(100, 10);
    if (tPos < 1 || tPos > 8) {
      std::fprintf(stderr, "FAIL hostThreads(100, 10): out of [1,8], got %d\n", tPos);
      ++failures;
    }
  }

  // 4. renderParts with n=0 and n=-1 must return {"[]"} without overflow or empty-row UB.
  {
    const auto p0 = matrixjson::renderParts(nullptr, 0, 4);
    if (p0.size() != 1 || p0[0] != "[]") {
      std::fprintf(stderr, "FAIL renderParts(nullptr, 0, 4): unexpected output\n");
      ++failures;
    }
    const auto pNeg = matrixjson::renderParts(nullptr, -1, 4);
    if (pNeg.size() != 1 || pNeg[0] != "[]") {
      std::fprintf(stderr, "FAIL renderParts(nullptr, -1, 4): unexpected output\n");
      ++failures;
    }
  }

  // 5. Positive controls: exact formatting parity between appendRow, append, and renderParts.
  {
    const std::vector<float> mat = {
        0.0f, -0.0f, 1.25f,
        99.99f, -1.5f, 12.345f,
        0.125f, 0.375f, 42.0f,
    };
    std::string row0;
    matrixjson::appendRow(row0, mat.data(), 3);
    failures += expectEq("appendRow positive", row0, "0.00, -0.00, 1.25");

    std::string full;
    matrixjson::append(full, mat, 3);
    const std::string wantFull =
        "[[0.00, -0.00, 1.25],\n  [99.99, -1.50, 12.35],\n  [0.12, 0.38, 42.00]]";
    failures += expectEq("append positive", full, wantFull);

    const auto parts = matrixjson::renderParts(mat.data(), 3, 2);
    std::string joined;
    for (const auto& p : parts) joined += p;
    failures += expectEq("renderParts positive parity", joined, full);
  }

  // Without the pool, range 0 runs on the caller and range 1 on a worker.
  for (int fail : {0, 1}) {
    std::atomic<int> done{0};
    int caught = -1;
    try {
      matrixjson::forRanges(7, 3, [&](int k, int, int) {
        if (k == fail) throw k;
        ++done;
      });
    } catch (int k) { caught = k; }
    if (caught != fail || done != 2) {
      std::fprintf(stderr, "FAIL forRanges exception in range %d\n", fail);
      ++failures;
    }
  }

  // 6. Non-finite values (NaN, -NaN, +Inf, -Inf) must emit JSON null instead of invalid tokens.
  {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const std::vector<float> nf = {
        qnan, 1.5f, pinf,
        -pinf, -qnan, 0.25f,
        100.0f, qnan, -2.5f,
    };
    std::string row0;
    matrixjson::appendRow(row0, nf.data(), 3);
    failures += expectEq("appendRow non-finite", row0, "null, 1.50, null");

    std::string singleNan;
    matrixjson::appendRow(singleNan, &qnan, 1);
    failures += expectEq("appendRow single NaN", singleNan, "null");

    std::string full;
    matrixjson::append(full, nf, 3);
    const std::string wantFull =
        "[[null, 1.50, null],\n  [null, null, 0.25],\n  [100.00, null, -2.50]]";
    failures += expectEq("append non-finite", full, wantFull);

    const auto parts = matrixjson::renderParts(nf.data(), 3, 2);
    std::string joined;
    for (const auto& p : parts) joined += p;
    failures += expectEq("renderParts non-finite parity", joined, full);

    // 7. Signaling NaN, +/-FLT_MAX, and multi-flush rows (> 8192 bytes) across the buffer boundary.
    const float snan = std::numeric_limits<float>::signaling_NaN();
    const float fmax = std::numeric_limits<float>::max();
    std::vector<float> longRow(1500, 12.34f);
    longRow[0] = snan;
    longRow[1] = fmax;
    longRow[2] = -fmax;
    longRow[1350] = pinf;
    longRow[1351] = -pinf;
    longRow[1352] = fmax;
    longRow[1353] = -fmax;
    longRow[1498] = qnan;
    longRow[1499] = -qnan;
    std::string gotLong;
    matrixjson::appendRow(gotLong, longRow.data(), (int)longRow.size());
    std::string wantLong;
    for (size_t k = 0; k < longRow.size(); ++k) {
      if (k) wantLong += ", ";
      float v = longRow[k];
      if (!std::isfinite(v)) {
        wantLong += "null";
      } else {
        char b[64];
        auto r = std::to_chars(b, b + sizeof b, v, std::chars_format::fixed, 2);
        wantLong.append(b, r.ptr);
      }
    }
    failures += expectEq("appendRow long flush boundary", gotLong, wantLong);

    // 8. Exact out - buf == 8126 (sizeof(buf) - 66) boundary for both appendRow and appendRows:
    //    1354 * 6 bytes ("0.00, ") = 8124 bytes, wait: 1160 * 7 ("12.34, ") + 6 ("0.00, ") = 8126 bytes.
    auto makeRef = [](const std::vector<float>& row) {
      std::string want;
      for (size_t k = 0; k < row.size(); ++k) {
        if (k) want += ", ";
        float v = row[k];
        if (!std::isfinite(v)) {
          want += "null";
        } else {
          char b[64];
          auto r = std::to_chars(b, b + sizeof b, v, std::chars_format::fixed, 2);
          want.append(b, r.ptr);
        }
      }
      return want;
    };
    for (float probe : {-fmax, fmax, qnan, pinf, 0.0f}) {
      for (bool isLast : {true, false}) {
        std::vector<float> exactRow(1160, 12.34f);  // 8120 bytes
        exactRow.push_back(0.0f);                   // +6 = 8126 bytes (exact threshold)
        exactRow.push_back(probe);
        if (!isLast) exactRow.push_back(1.25f);
        const std::string wantExact = makeRef(exactRow);
        std::string gotRow;
        matrixjson::appendRow(gotRow, exactRow.data(), (int)exactRow.size());
        failures += expectEq("appendRow exact 8126 boundary", gotRow, wantExact);
        std::string gotRows;
        matrixjson::appendRows(gotRows, exactRow.data(), (int)exactRow.size(), 0, 1);
        failures += expectEq("appendRows exact 8126 boundary", gotRows, "[" + wantExact + "]");
      }
    }
  }

  if (failures) return 1;
  std::puts("PASS matrixjson_bounds_test");
  return 0;
}
