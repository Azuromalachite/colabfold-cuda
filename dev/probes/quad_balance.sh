#!/usr/bin/env bash
# Exhaust the two unsliced query ranges using the actual AF3 mapping.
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
  return tested != 128;
}
CPP
} >"$d/check.cpp"
"${CXX:-c++}" -std=c++17 -O2 "$d/check.cpp" -o "$d/check"
"$d/check"
