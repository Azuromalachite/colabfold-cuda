#pragma once
#include <cstring>

// Keep the complete MSA pool on the host. A slot source selects all
// cells of a chain in one pool row, including disjoint runs of a chain.
namespace msaPacked {
struct Span { int first, end, chain; };

struct Plan {
  std::vector<Span> spans;
  bool fixedMask = false;

  // Match msaChainOccupancy, while proving whether the binary coverage
  // of each column is independent of every possible draw and filler.
  std::vector<uint8_t> inspect(const int32_t* pool, int rows, int n,
                               const std::vector<int>& chainOf, int chains) {
    spans.clear();
    for (int i = 0, j; i < n; i = j) {
      for (j = i + 1; j < n && chainOf[j] == chainOf[i]; ++j) {}
      spans.push_back({i, j, chainOf[i]});
    }
    std::vector<uint8_t> occ((size_t)rows * chains);
    fixedMask = true;
    for (int r = 0; r < rows; ++r) {
      const int32_t* row = pool + (size_t)r * n;
      // Compare only bit 16. Once any row differs, varying coverage
      // is established for the whole pool, independent of occupancy.
      if (fixedMask && r != 0) {
        uint64_t diff = 0;
        int i = 0;
        for (; i < n - 1; i += 2) {
          uint64_t a, b;
          std::memcpy(&a, row + i, sizeof(a));
          std::memcpy(&b, pool + i, sizeof(b));
          diff |= a ^ b;
        }
        if (i < n) diff |= unsigned(row[i] ^ pool[i]);
        fixedMask = !(diff & 0x0001000000010000ULL);
      }
      for (auto span : spans) {
        // A chain is occupied as soon as one unmasked non-gap cell
        // is found. The same chain may appear in several spans.
        auto& hit = occ[(size_t)r * chains + span.chain];
        if (hit) continue;
        for (int i = span.first; i < span.end; ++i) {
          const unsigned cell = row[i], code = cell & 255;
          if ((cell & (1u << 16)) && code != 21 && code != 31) {
            hit = 1;
            break;
          }
        }
      }
    }
    return occ;
  }

  void gather(const int32_t* pool, const std::vector<int>& chosen, const int* sources,
              int n, int chains, int* dest) const {
    for (size_t k = 0; k < chosen.size(); ++k) {
      int* row = dest + k * n;
      if (!sources) {
        std::memcpy(row, pool + (size_t)chosen[k] * n, n * sizeof(int));
        continue;
      }
      for (auto span : spans) {
        const int src = sources[k * chains + span.chain];
        const int32_t* from = pool + (size_t)src * n;
        if (src == chosen[k]) {
          std::memcpy(row + span.first, from + span.first, (span.end - span.first) * sizeof(int));
        } else {
          // A slot donor is never a pairing, even when its own bit is set.
          for (int i = span.first; i < span.end; ++i) row[i] = from[i] & ~(1 << 17);
        }
      }
    }
  }
};

// One owner per cell, so the packed transfer can share the codes buffer.
__global__ void expandK(int* codes, float* deletion, float* mask, int* paired, size_t count) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const unsigned cell = codes[i];
  codes[i] = int((cell & 255) ^ 128) - 128;
  deletion[i] = float((cell >> 8) & 255);
  mask[i] = float((cell >> 16) & 1);
  if (paired) paired[i] = (cell >> 17) & 1;
}

// For identical mask rows the Gram matrix reduces to a scaled outer
// product of one row. The key-wise maximum is that same row.
__global__ void coverageK(const float* mask, float* norm, int n, int depth) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  const int i = blockIdx.y * blockDim.y + threadIdx.y;
  if (i < n && j < n) norm[(size_t)i * n + j] = mask[i] * mask[j] * float(depth);
}
} // namespace msaPacked
