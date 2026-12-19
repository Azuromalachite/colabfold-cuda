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
#include <cstdlib>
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
// The column producer writes a complete 64-key tile even if only
// one key is live. Check each scratch tile has exactly one owner.
bool checkColumns(int n) {
  constexpr bool EDGE = false, VT = true;
  constexpr int stride = 2 * 114;
  struct { int n, tilesRow, bodyTiles; } p{n, (n + 63) / 64, 0};
  const int count = n * p.tilesRow;
  std::vector<unsigned char> seen(count);
  for (int first = 0; first < stride; ++first) {
CPP
  sed -n '/^  auto tileCoords = /,/^  };/p' af3/src/goutggin90.cuh
  cat <<'CPP'
    for (int k = 0; first + k * stride < count; ++k) {
      int a = -1, b = -1;
      bool edge = true;
      tileCoords(k, a, b, edge);
      if (edge || a < 0 || a >= n || a % 64 || b < 0 || b >= n) return false;
      if (seen[b * p.tilesRow + a / 64]++) return false;
    }
  }
  return std::all_of(seen.begin(), seen.end(), [](unsigned char x) { return x == 1; });
}

// Simulate the byte shuffle and the 64-byte TMA swizzle of one
// 128-channel V tile. Use two passes to identify all 8192 source bytes.
unsigned __byte_perm(unsigned a, unsigned b, unsigned mask) {
  unsigned result = 0;
  for (int j = 0; j < 4; ++j) {
    unsigned src = (mask >> (4 * j)) & 15;
    if (src >= 8) std::abort();
    result |= (((src < 4 ? a : b) >> (8 * (src % 4))) & 255) << (8 * j);
  }
  return result;
}
bool checkValues() {
  for (int shift : {0, 8}) {
    unsigned words[2048]{};
    auto Ys = reinterpret_cast<unsigned char*>(words);
    for (int wiw = 0; wiw < 4; ++wiw)
      for (int nb = 0; nb < 16; ++nb)
        for (int lane = 0; lane < 32; ++lane) {
          const int g = lane >> 2, q = lane & 3;
          auto source = [&](int l) {
            unsigned bytes = 0;
            for (int j = 0; j < 4; ++j) {
              int channel = nb * 8 + (l % 4) * 2 + j % 2;
              int key = wiw * 16 + l / 4 + (j / 2) * 8;
              bytes |= unsigned(((key * 128 + channel) >> shift) & 255) << (8 * j);
            }
            return bytes;
          };
          const unsigned z = source(lane);
          auto __shfl_xor_sync = [&](unsigned, unsigned, int distance) { return source(lane ^ distance); };
CPP
  sed -n '/const unsigned other = __shfl_xor_sync(~0u, z, 4)/,/reinterpret_cast<unsigned\*>(Ys + c \* 64/p' af3/src/gin90.cuh
  cat <<'CPP'
        }
    for (int channel = 0; channel < 128; ++channel)
      for (int index = 0; index < 64; ++index) {
        const int address = 64 * channel + index;
        const int key = (index & 49) + (index & 2) * 4 + (index & 12) / 2;
        if (Ys[address ^ ((address >> 3) & 48)] != (((key * 128 + channel) >> shift) & 255)) return false;
      }
  }
  return true;
}
CPP
  cat <<'CPP'
// Use the same itemAt lambda for both orders of the long 16-bit grid.
template<bool ROW_HEADS, bool LINEAR>
bool checkLong(int n, int rows) {
  constexpr int BQ = 64, heads = 4;
  constexpr bool SPLIT = false;
  const int qt1 = (n + BQ - 1) / BQ, rg4 = (rows + 3) / 4;
  const int qtp = (qt1 + 3) / 4, nQuad = qt1 - 3 * qtp, nTrip = qtp - nQuad;
  struct { int items, rows; } p{heads * rg4 * qtp, rows};
  struct { int x; } gridDim{114}, blockIdx{};
CPP
  sed -n '/^__global__ .* streamRows16_4x4K(/,/^  if (wg == 4) {/p' af3/src/flashpv90.cuh |
    sed -n '/^  auto gcdInt =/,/^  };/p'
  cat <<'CPP'
  std::vector<int> seen(heads * rg4 * qt1);
  for (blockIdx.x = 0; blockIdx.x < gridDim.x; ++blockIdx.x) {
    int q, row, h;
    bool trip;
    for (int k = 0; itemAt(k, q, row, h, trip); ++k) {
      if (row < 0 || row >= rows || row % 4 || h < 0 || h >= heads ||
          q < 0 || q % BQ || q / BQ + 4 - trip > qt1) return false;
      for (int t = 0; t < 4 - trip; ++t)
        if (seen[(row + h) * qt1 + q / BQ + t]++) return false;
    }
  }
  return std::count(seen.begin(), seen.end(), 1) == (int)seen.size();
}

int main() {
  for (int n = 577; n <= 1400; ++n) if (!checkColumns(n)) {
    fprintf(stderr, "invalid column tile at n=%d\n", n);
    return 21;
  }
  puts("Checked column tile coverage at all 824 lengths");
  if (!checkValues()) return 20;
  puts("Checked all 8192 transposed value bytes");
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
  if (tested != 80) return 9;
  for (int n = 1281; n <= 1400; ++n) {
    if (n >= 1345) {
      for (int first = 0; first < n; first += 360) {
        const int rows = min(360, n - first);
        if (!checkLong<true, true>(n, rows) || !checkLong<false, true>(n, rows)) return 11;
      }
    }
    if (!checkLong<true, true>(n, n) || !checkLong<true, false>(n, n) ||
        !checkLong<false, true>(n, n) || !checkLong<false, false>(n, n)) {
      fprintf(stderr, "invalid long tile assignment at n=%d\n", n);
      return 10;
    }
  }
  puts("Checked both 16-bit head orders and math modes at all 120 long lengths");
  return 0;
}
CPP
} >"$d/check.cpp"
"${CXX:-c++}" -std=c++17 -O2 "$d/check.cpp" -o "$d/check"
"$d/check"
