// triprod8w.h — Cycle 020 (TRIPROD8W-CED-COMPOSITE) 0-ULP Track B batched E4M3 TN tri-product engine.
// Default OFF (LF_TRIPROD8_WIDE=0).
//   LF_TRIPROD8_WIDE=1: full-np rows (safe for every consumer including fused256 / mx8triout12).
//   LF_TRIPROD8_WIDE=2: standalone opt-in to L-clipped P. AF3 always requests the full np.
// Strict 0-ULP contract: zero Split-K, always contracts k=0..D-1 (never substitutes L for D),
// stateless heuristic choose12(), per-device synchronized sm_120a / sm_121a runtime probe.
#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

#ifndef LF_TRIPROD8_WIDE
#define LF_TRIPROD8_WIDE 0
#endif

#if LF_TRIPROD8_WIDE
namespace triprod8w {

struct Shape {
  int np = 0;        // logical output rows/cols when full
  int ldA = 0;       // row count of A and B slices (stride between planes is csA)
  int ldC = 0;       // row stride of P output (may differ from np / ldA)
  int D = 0;         // exact contraction depth k = 0..D-1 (never clipped to L!)
  int L = 0;         // logical output rows to write (<= ldA; level 1 uses np)
  int B_live = 0;    // live batch count (1..448)
  int B_round = 0;   // rounded batch bucket (for telemetry / key separation)
  size_t csA = 0;    // slice stride of A and B in bytes
  size_t csC = 0;    // slice stride of P in elements (BF16 or E4M3)
  bool outE4 = false;
};

enum TileId : uint8_t {
  TILE_NONE = 0,
  TILE_TINY_32x64 = 1,
  TILE_MICRO_64x64 = 2,
  TILE_EXACT_80x80 = 3,
  TILE_BAL_128x128 = 4,
  TILE_MACRO_128x256 = 5,
};

struct Plan {
  TileId tile = TILE_NONE;
  uint8_t minBlocks = 0;
  bool evictFirst = false;
};

#if !defined(LF_BUILD_NO_SM120)
bool ready12();
void warm12();
Plan choose12(const Shape& s, int sms, size_t l2Bytes);
bool launch12(const Shape& s, float alpha, const void* a, const void* b, void* p, cudaStream_t stream);
#else
inline bool ready12() { return false; }
inline void warm12() {}
inline Plan choose12(const Shape&, int, size_t) { return Plan{}; }
inline bool launch12(const Shape&, float, const void*, const void*, void*, cudaStream_t) { return false; }
#endif

}  // namespace triprod8w
#endif
