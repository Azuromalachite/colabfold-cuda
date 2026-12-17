#!/usr/bin/env bash
# Exhaust the unsliced query ranges using the actual AF3 mapping.
set -euo pipefail
cd "$(dirname "$0")/../.."
d=$(mktemp -d)
trap 'rm -rf "$d"' EXIT
{
  cat <<'CPP'
#include <algorithm>
#include <cstdio>
#include <vector>
using std::min;
using std::max;
#define __host__
#define __device__
#define __forceinline__ inline
CPP
  sed -n '/^template<bool ROW_HEADS, int BQ>/,/^}/p' af3/src/flashpv90.cuh
  sed -n '/^template<int Q, int H, int P>/,/^}/p' af3/src/flashpv90.cuh
  cat <<'CPP'
int main() {
  constexpr int grid = 114;
  int tested = 0;
  for (int n = 769; n <= 1216; ++n) {
    const int tiles = (n + 63) / 64;
    if (tiles != 13 && tiles != 19) continue;
    const int groups = (tiles + 3) / 4, quads = tiles - 3 * groups;
    const int rowHeads = ((n + 3) / 4) * 4;
    const int items = rowHeads * groups, queries = rowHeads * tiles;
    std::vector<int> seen(items);
    for (int c = 0; c < grid; ++c) {
      int load = 0;
      for (int k = 0; k * grid + c < items; ++k) {
        const int i = groups == 4 ? balance114<4, 1, 16>(items, k, c) : balance114<5, 4, 35>(items, k, c);
        if (i < 0 || i >= items || seen[i]++) {
          fprintf(stderr, "duplicate or invalid item %d at n=%d CTA=%d k=%d\n", i, n, c, k);
          return 1;
        }
        load += 3 + (i % groups < quads);
      }
      if (load < queries / grid || load > (queries + grid - 1) / grid) {
        fprintf(stderr, "unbalanced load %d at n=%d CTA=%d\n", load, n, c);
        return 2;
      }
    }
    if (std::count(seen.begin(), seen.end(), 1) != items) return 3;
    ++tested;
  }
  printf("Balanced all %d grid lengths, every item exactly once\n", tested);
  if (tested != 128) return 4;
  tested = 0;
  for (int n = 705; n <= 1280; ++n) {
    const int tiles = (n + 63) / 64;
    if (tiles % 4) continue;
    const int groups = (n + 3) / 4, items = groups * tiles;
    const int r = items % grid;
    if (!r || r > grid / 2) continue;
    const bool three = r <= grid / 8;
    const int active = (three ? 4 : 2) * r;
    std::vector<int> seen(items * 4);
    int streams = 0;
    for (int c = 0; c < grid; ++c) {
      int load = 0, q, row, h;
      bool trip;
      for (int k = 0; split114<true, 64>(items, groups, tiles / 4, k, c, q, row, h, trip); ++k) {
        if (row < 0 || row >= n || row % 4 || h < 0 || h >= 4 ||
            q < 0 || q % 64 || q / 64 + 4 - trip > tiles) return 5;
        ++streams;
        for (int t = 0; t < 4 - trip; ++t) {
          if (seen[(row + h) * tiles + q / 64 + t]++) return 6;
          ++load;
        }
      }
      if (load != 4 * (items / grid) + (c < active ? (three ? 1 : 2) : 0)) return 7;
    }
    if (streams != items + (three ? 3 : 1) * r ||
        std::count(seen.begin(), seen.end(), 1) != items * 4) return 8;
    ++tested;
  }
  printf("Checked %d split schedules, every query tile exactly once\n", tested);
  return tested != 80;
}
CPP
} >"$d/check.cpp"
"${CXX:-c++}" -std=c++17 -O2 "$d/check.cpp" -o "$d/check"
"$d/check"
