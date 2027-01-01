// af2_msa8_sp.h - Opt-in Hopper (sm_90a) 8-bit (--fp8 --approx=2 --spatt) AlphaFold2
// Packed-KV Main MSA Row Attention block-sparse SeerAttention helper.
//
// Default-OFF: LF_AF2_MSA8_SP=0 compiles out completely (0-byte preprocessed diff in all
// existing callers/TUs, 0 SASS diff).
//
// Reuses the Hopper wide 8-bit SeerAttention selector (biasMaxTile16K + seerWideJointMaskK /
// seerWideMaskK in flash90_4x4_8_hot_tu.cu) and packed-KV gated consumer
// (streamRows8_4x4K<LAST, E5=false, AP=true, V8T=2, ONE_FENCE=true, QWG=true, BT=false,
// PAIR8, GATED=true, SPARSE=true> in flash90_4x4_8_{e0,l32,l48,l64}_tu.cu) with:
//   * rectangular row-safe sizing (rows = S_msa in [128, 4096], L in [900, 2047], rg4 = ceil(rows/4)),
//   * spDiag = 0u so MSA sequence indices are never pinned as residue diagonal tiles,
//   * per-chain floor mask protecting short/mixed chains in multimers,
//   * zero qMean/kMean HBM and pre-allocated atomic ticket outside CUDA graph capture,
//   * skipB = 2 leading dense blocks and final recycle pass dense.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
// Unconditionally default-OFF (matches af2_sp_sel.h / af2_msa16_sp.h / af2_sp80.h):
// normal -DLF_AF2_MSA8_SP=1 builds make 0 std::getenv() calls; opt in explicitly via
// -DLF_AF2_MSA8_SP_ENV=1 for same-binary A/B or trace diagnostics.
#ifndef LF_AF2_MSA8_SP_ENV
#define LF_AF2_MSA8_SP_ENV 0
#endif
#if LF_AF2_MSA8_SP_ENV
#include <cstdio>
#include <cstdlib>
#endif

#ifndef LF_TLS
#define LF_TLS thread_local
#endif

#ifndef LF_AF2_MSA8_SP
#define LF_AF2_MSA8_SP 0
#endif
#if LF_AF2_MSA8_SP != 0 && LF_AF2_MSA8_SP != 1
#error "LF_AF2_MSA8_SP must be 0 or 1"
#endif

#if LF_AF2_MSA8_SP_ENV != 0 && LF_AF2_MSA8_SP_ENV != 1
#error "LF_AF2_MSA8_SP_ENV must be 0 or 1"
#endif

#ifndef LF_AF2_MSA8_SP_TRACE
#define LF_AF2_MSA8_SP_TRACE 0
#endif

#ifndef LF_AF2_MSA8_SP_MIN_N
#define LF_AF2_MSA8_SP_MIN_N 900
#endif

#ifndef LF_AF2_MSA8_SP_MAX_N
#define LF_AF2_MSA8_SP_MAX_N 2047
#endif

#ifndef LF_AF2_MSA8_SP_MIN_ROWS
#define LF_AF2_MSA8_SP_MIN_ROWS 128
#endif

#ifndef LF_AF2_MSA8_SP_SKIP_BLOCKS
#define LF_AF2_MSA8_SP_SKIP_BLOCKS 2
#endif

namespace af2msa8sp {

constexpr int HEADS = 8;
constexpr int D_HEAD = 32;
constexpr int C_MSA = 256;
constexpr int BQ = 64;
constexpr int BK = 64;
constexpr int MAX_TILES = 64;           // matches seer::MAX_TILES16 stride in bMax and spBuf64
constexpr int MAX_ROWPACK_N = 2047;     // matches LF_AF2_ROWPACK ceiling in evoformer.cuh
constexpr int MAX_ROWPACK_TILES = 32;   // ceil(2047 / 64) == 32
constexpr int MAX_RG4 = 1024;           // matches seer::MAX_RG4_16
constexpr int MAX_ROWS = MAX_RG4 * 4;   // 4096 MSA sequences
constexpr int MAX_HEADS = 16;           // matches seer::MAX_H
constexpr size_t SP_HEADER_U32 = 16u;
constexpr size_t SP_HEADER_BYTES = SP_HEADER_U32 * sizeof(uint32_t);
constexpr size_t SP_BUF_ALIGN = 64u;
constexpr size_t TICKET_BYTES = 64u;
constexpr unsigned JOINT_TAG = 5u;
constexpr unsigned MEAN_TAG = 3u;
constexpr int JOINT_TRIP = 16;
constexpr int JOINT_PAIR = JOINT_TRIP + 10;

// Packed-KV scale contract matching msa_attn90.h::runRowQkvgE8Pack and biasMaxTile16K (log2(e) units).
constexpr float LOG2E_VAL = 1.44269504088896340736f;
constexpr float Q_SCALE_FACTOR = 0.25f;
constexpr float K_SCALE_FACTOR = 4.0f;
constexpr float V_PACK_SCALE = 0.0625f;

static_assert(LF_AF2_MSA8_SP_MIN_N >= 385 && LF_AF2_MSA8_SP_MIN_N <= MAX_ROWPACK_N,
              "LF_AF2_MSA8_SP_MIN_N must be in [385, 2047]");
static_assert(LF_AF2_MSA8_SP_MAX_N >= LF_AF2_MSA8_SP_MIN_N && LF_AF2_MSA8_SP_MAX_N <= MAX_ROWPACK_N,
              "LF_AF2_MSA8_SP_MAX_N must be in [MIN_N, 2047]");
static_assert(LF_AF2_MSA8_SP_MIN_ROWS >= 64 && LF_AF2_MSA8_SP_MIN_ROWS <= MAX_ROWS,
              "LF_AF2_MSA8_SP_MIN_ROWS must be in [64, 4096]");
static_assert(LF_AF2_MSA8_SP_SKIP_BLOCKS >= 0,
              "LF_AF2_MSA8_SP_SKIP_BLOCKS must be >= 0");

inline constexpr int minN() { return LF_AF2_MSA8_SP_MIN_N; }
inline constexpr int maxN() { return LF_AF2_MSA8_SP_MAX_N; }
inline constexpr int minRows() { return LF_AF2_MSA8_SP_MIN_ROWS; }
inline constexpr int skipBlocks() { return LF_AF2_MSA8_SP_SKIP_BLOCKS; }

// Overflow-safe ceiling division for positive 32-bit counts.
inline constexpr int tileCount(int n) {
  if (n <= 0) return 0;
  return static_cast<int>((static_cast<uint64_t>(n) - 1u) / static_cast<uint64_t>(BK) + 1u);
}

inline constexpr int rowGroupCount(int rows) {
  if (rows <= 0) return 0;
  return static_cast<int>((static_cast<uint64_t>(rows) - 1u) / 4u + 1u);
}

// Checked 64-bit unsigned arithmetic and power-of-two alignment helpers.
inline constexpr bool checkedMulSize(size_t a, size_t b, size_t& out) {
  if (a != 0u && b > std::numeric_limits<size_t>::max() / a) return false;
  out = a * b;
  return true;
}

inline constexpr bool checkedAddSize(size_t a, size_t b, size_t& out) {
  if (b > std::numeric_limits<size_t>::max() - a) return false;
  out = a + b;
  return true;
}

inline constexpr bool checkedAlignUp(size_t val, size_t align, size_t& out) {
  if (align == 0u || (align & (align - 1u)) != 0u) return false;
  const size_t mask = align - 1u;
  if (val > std::numeric_limits<size_t>::max() - mask) return false;
  out = (val + mask) & ~mask;
  return true;
}

// Rectangular wide-8 SeerAttention buffer layout:
//   [bMax: heads * 64 * 64 * f32] + [spBuf64: 16*u32 + rg4 * heads * 64 * u64] + [ticket: 64B]
// Zero qMean/kMean HBM; pre-allocated ticket eliminates lazy cudaMalloc inside Evoformer/capture.
struct WideBufLayout {
  bool ok = false;
  int rg4 = 0;
  int heads = 0;
  size_t bMaxElems = 0;
  size_t bMaxBytes = 0;
  size_t spBufOffset = 0;
  size_t spBufBytes = 0;
  size_t ticketOffset = 0;
  size_t ticketBytes = 0;
  size_t totalBytes = 0;
};

inline constexpr WideBufLayout wideBufLayoutFromDims(size_t rg4, size_t heads,
                                                     size_t maxTiles = static_cast<size_t>(MAX_TILES)) {
  if (rg4 == 0u || heads == 0u || maxTiles == 0u) return {};
  if (rg4 > static_cast<size_t>(std::numeric_limits<int>::max()) ||
      heads > static_cast<size_t>(std::numeric_limits<int>::max())) {
    return {};
  }
  size_t tileArea = 0;
  size_t bMaxElems = 0;
  size_t bMaxBytes = 0;
  size_t spBufOffset = 0;
  size_t rgHeads = 0;
  size_t spMasks = 0;
  size_t spMaskBytes = 0;
  size_t spBufBytes = 0;
  size_t spEnd = 0;
  size_t ticketOffset = 0;
  size_t totalBytes = 0;
  if (!checkedMulSize(maxTiles, maxTiles, tileArea) ||
      !checkedMulSize(heads, tileArea, bMaxElems) ||
      !checkedMulSize(bMaxElems, sizeof(float), bMaxBytes) ||
      !checkedAlignUp(bMaxBytes, SP_BUF_ALIGN, spBufOffset) ||
      !checkedMulSize(rg4, heads, rgHeads) ||
      !checkedMulSize(rgHeads, maxTiles, spMasks) ||
      !checkedMulSize(spMasks, sizeof(uint64_t), spMaskBytes) ||
      !checkedAddSize(SP_HEADER_BYTES, spMaskBytes, spBufBytes) ||
      !checkedAddSize(spBufOffset, spBufBytes, spEnd) ||
      !checkedAlignUp(spEnd, SP_BUF_ALIGN, ticketOffset) ||
      !checkedAddSize(ticketOffset, TICKET_BYTES, totalBytes)) {
    return {};
  }
  return WideBufLayout{true, static_cast<int>(rg4), static_cast<int>(heads),
                       bMaxElems, bMaxBytes, spBufOffset, spBufBytes,
                       ticketOffset, TICKET_BYTES, totalBytes};
}

inline constexpr WideBufLayout wideBufLayout(int rows, int heads) {
  if (rows < 1 || rows > MAX_ROWS || heads <= 4 || heads > MAX_HEADS) return {};
  const int rg4 = rowGroupCount(rows);
  if (rg4 < 1 || rg4 > MAX_RG4) return {};
  return wideBufLayoutFromDims(static_cast<size_t>(rg4), static_cast<size_t>(heads),
                               static_cast<size_t>(MAX_TILES));
}

// Byte-exact layout contracts matching rowqkvg90PackK / msaQkvgE8PackK and seerWideJointMaskK.
// qg8: [rows, L, 2*W] u8 with W = HEADS * D_HEAD = 256 (Q in [0..255], G in [256..511]).
inline constexpr size_t qg8ByteOffset(int r, int pos, int L, int h, int d, bool isGate = false) {
  constexpr size_t W = static_cast<size_t>(HEADS * D_HEAD);
  return (static_cast<size_t>(r) * static_cast<size_t>(L) + static_cast<size_t>(pos)) * (2u * W) +
         (isGate ? W : 0u) + static_cast<size_t>(h) * static_cast<size_t>(D_HEAD) + static_cast<size_t>(d);
}

// kvPack K8 plane: [rg4, KT, HEADS, 16384] u8, K8 in [0..8191] with 4 rows x 2048 B,
// swP = (tok >> 2) & 1u XOR-swizzling bit 4 of channel d (16 B half swap every 4 tokens).
inline constexpr size_t kvPackKByteOffset(int rg, int rr, int tile, int tiles, int h, int tok, int d) {
  const int swizzledD = d ^ ((tok & 4) << 2);
  return ((static_cast<size_t>(rg) * static_cast<size_t>(tiles) + static_cast<size_t>(tile)) *
              static_cast<size_t>(HEADS) +
          static_cast<size_t>(h)) *
             16384u +
         static_cast<size_t>(rr) * 2048u + static_cast<size_t>(tok) * 32u +
         static_cast<size_t>(swizzledD);
}

// Scale math contract:
//   p.sQ = (wInv / xnScale) * 0.25 * attnScale * log2(e)
//   p.sK = (wInv / xnScale) * 4.0
// Since WGMMA accumulates A = (X * xnScale) @ (W / wInv), the stored E4M3 vectors satisfy:
//   Q8 * K8 = (Q_true * K_true) * attnScale * log2(e)
// matching bMax (stored by lnHeadsK / lnh90H8K in log2(e) units) with unit correction factor.
inline constexpr double packQScale(double wInv, double xnScale, double attnScale) {
  return (wInv / xnScale) * static_cast<double>(Q_SCALE_FACTOR) * attnScale * static_cast<double>(LOG2E_VAL);
}

inline constexpr double packKScale(double wInv, double xnScale) {
  return (wInv / xnScale) * static_cast<double>(K_SCALE_FACTOR);
}

inline constexpr double effectiveQKLogitScale(double wInv, double xnScale, double attnScale) {
  const double mmaGain = xnScale / wInv;
  return (mmaGain * packQScale(wInv, xnScale, attnScale)) * (mmaGain * packKScale(wInv, xnScale));
}

// Matches seerWideJointMaskK / streamRows8_4x4K::getItemMask indexing for rectangular rows != n.
inline constexpr bool maskSlotOffsetChecked(int rg, int rg4, int h, int heads, int slotIdx, size_t& out) {
  if (rg < 0 || rg4 < 1 || rg4 > MAX_RG4 || rg >= rg4 ||
      h < 0 || heads < 1 || heads > MAX_HEADS || h >= heads ||
      slotIdx < 0 || slotIdx >= MAX_TILES) {
    return false;
  }
  size_t rgH = 0;
  size_t base = 0;
  size_t shifted = 0;
  if (!checkedMulSize(static_cast<size_t>(rg), static_cast<size_t>(heads), rgH) ||
      !checkedAddSize(rgH, static_cast<size_t>(h), base) ||
      !checkedMulSize(base, static_cast<size_t>(MAX_TILES), shifted) ||
      !checkedAddSize(shifted, static_cast<size_t>(slotIdx), out)) {
    return false;
  }
  return true;
}

inline constexpr size_t maskSlotOffset(int rg, int h, int heads, int slotIdx) {
  size_t off = 0u;
  return maskSlotOffsetChecked(rg, MAX_RG4, h, heads, slotIdx, off) ? off : 0u;
}

// Matches fl90::JointGroups::index(tiles, qt0, isTrip, isPair).
inline constexpr int jointSlotIndex(int tiles, int qt0, bool isTrip, bool isPair) {
  if (tiles < 4 || tiles > MAX_TILES || qt0 < 0 || qt0 >= tiles) return -1;
  if (isPair) return JOINT_PAIR;
  if (isTrip) {
    const int idx = JOINT_TRIP + (tiles - 3) - qt0;
    return (idx >= JOINT_TRIP && idx < MAX_TILES) ? idx : -1;
  }
  const int idx = qt0 >> 2;
  return (idx >= 0 && idx < JOINT_TRIP) ? idx : -1;
}

// Matches jointNeedPair(tiles, rg4, noPair) in flash90_4x4_8_tu.cu.
inline constexpr bool jointNeedsPair(int tiles, int rg4, bool noPair) {
  if (tiles < 4 || tiles > MAX_TILES || rg4 < 1 || rg4 > MAX_RG4) return false;
  const int rem4 = tiles & 3;
  return !noPair && ((rem4 == 2 && tiles >= 10) || (rem4 == 1 && tiles >= 9)) &&
         (rg4 >= 2) && ((rg4 & 1) == 0);
}

// Rectangular MSA row axis is sequence index (not residue index): NEVER pin row0 >> 6 (bit 1 = 2u).
inline constexpr uint32_t rectSpDiag() { return 0u; }

// Pin every 64-residue tile touched by a chain that lacks a whole unmixed 64-residue tile.
inline uint64_t computeChainFloorMask(const int* asymId, int L) {
  if (!asymId || L <= 0 || L > MAX_ROWPACK_N) return 0ull;
  struct ChainTiles { uint64_t mask = 0; bool full = false; };
  std::map<int, ChainTiles> chains;
  for (int j0 = 0; j0 < L; j0 += BK) {
    const int j1 = std::min(L, j0 + BK);
    const int tile = j0 / BK;
    bool same = (j1 == j0 + BK);
    for (int j = j0; j < j1; ++j) {
      chains[asymId[j]].mask |= (1ull << tile);
      if (asymId[j] != asymId[j0]) same = false;
    }
    if (same) chains[asymId[j0]].full = true;
  }
  uint64_t floorMask = 0ull;
  for (const auto& c : chains) {
    if (!c.second.full) floorMask |= c.second.mask;
  }
  return floorMask;
}

struct FoldPolicy {
  int cc = 0;
  bool hopperReady = false;
  int L = 0;
  int rows = 0;
  bool fast = false;
  bool pair16 = false;
  bool msa16Bf16 = false;
  bool fp8Msa = false;
  bool rowPackReady = false;
  bool tight = false;
  bool warm = false;
  bool hasOracle = false;
  bool writeFrames = false;
  bool saveEmbeddings = false;
  bool dropout = false;
  double tolerance = 0.0;
  int passes = 0;
  bool pvHaccOff = false;
  bool pvHaccHold = false;
  bool sparseApprox2 = false;
  bool hasAsymId = false;
};

inline constexpr bool foldPolicyAllowed(const FoldPolicy& p,
                                        int loN = LF_AF2_MSA8_SP_MIN_N,
                                        int hiN = LF_AF2_MSA8_SP_MAX_N,
                                        int loRows = LF_AF2_MSA8_SP_MIN_ROWS) {
  if (loN < 385 || hiN < loN || hiN > MAX_ROWPACK_N || loRows < 1 || loRows > MAX_ROWS) return false;
  if (p.L < loN || p.L > hiN || p.rows < loRows || p.rows > MAX_ROWS) return false;
  const int tiles = tileCount(p.L);
  const int rg4 = rowGroupCount(p.rows);
  return p.cc == 90 && p.hopperReady && p.fast && p.pair16 && p.msa16Bf16 &&
         p.fp8Msa && p.rowPackReady &&
         !p.tight && !p.warm && !p.hasOracle && !p.writeFrames && !p.saveEmbeddings &&
         !p.dropout && p.tolerance <= 0.0 && p.passes >= 2 &&
         !p.pvHaccOff && !p.pvHaccHold && p.sparseApprox2 && p.hasAsymId &&
         tiles >= 4 && tiles <= MAX_ROWPACK_TILES && rg4 >= 1 && rg4 <= MAX_RG4;
}

inline constexpr int sparsePassLimit(int passes, int spPassesMacro) {
  if (passes < 2 || spPassesMacro == 0) return 0;
  const int lastPass = passes - 1;
  if (spPassesMacro < 0) return lastPass;
  return (spPassesMacro < lastPass) ? spPassesMacro : lastPass;
}

inline constexpr bool passEligible(int pass, int passes, int spPassesMacro,
                                   bool pvHaccOff, bool pvHaccHold) {
  return !pvHaccOff && !pvHaccHold && pass >= 0 && pass < sparsePassLimit(passes, spPassesMacro);
}

inline bool isMainMsaRowPrefix(const char* prefix) {
  if (!prefix) return false;
  static constexpr char kPref[] = "evoformer/evoformer_iteration/msa_row_attention_with_pair_bias";
  return std::strncmp(prefix, kPref, sizeof(kPref) - 1) == 0;
}

inline bool callShapeEligible(const char* prefix, int blk, int n, int stride, int heads, int d,
                              int c, int rows, bool masked, bool hasDropout,
                              int skipB = LF_AF2_MSA8_SP_SKIP_BLOCKS,
                              int loN = LF_AF2_MSA8_SP_MIN_N,
                              int hiN = LF_AF2_MSA8_SP_MAX_N,
                              int loRows = LF_AF2_MSA8_SP_MIN_ROWS) {
  if (skipB < 0 || loN < 385 || hiN < loN || hiN > MAX_ROWPACK_N || loRows < 1 || loRows > MAX_ROWS) return false;
  if (blk < skipB || n < loN || n > hiN || rows < loRows || rows > MAX_ROWS) return false;
  if (stride < n || (stride % 8) != 0) return false;
  const int tiles = tileCount(n);
  const int rg4 = rowGroupCount(rows);
  return isMainMsaRowPrefix(prefix) &&
         heads == HEADS && d == D_HEAD && c == C_MSA &&
         !masked && !hasDropout &&
         tiles >= 4 && tiles <= MAX_ROWPACK_TILES &&
         rg4 >= 1 && rg4 <= MAX_RG4;
}

// Host-side precondition check for pre-allocation (strictly refuses capture).
inline constexpr bool allocPreconditionOk(bool capturing, int curDev, bool alreadyAllocated,
                                          int rows, int heads, bool hasRoom) {
  const auto lay = wideBufLayout(rows, heads);
  return !capturing && curDev >= 0 && !alreadyAllocated && hasRoom &&
         lay.ok && lay.totalBytes > 0u;
}

// Overflow-safe validation mirror for rectangular wide-8 selector dispatch.
inline constexpr bool wideSelectorArgsValid(bool hasPtrs, int n, int rows, int stride, int heads,
                                            int wideN, int maxRg4, int maxH) {
  if (!hasPtrs || n < 385 || n > MAX_ROWPACK_N || n != wideN || stride < n ||
      rows < 1 || rows > MAX_ROWS || heads != HEADS) {
    return false;
  }
  const int tiles = tileCount(n);
  const int rg4 = rowGroupCount(rows);
  if (tiles < 4 || tiles > MAX_ROWPACK_TILES || rg4 < 1 || rg4 > MAX_RG4) return false;
  if (maxRg4 < 1 || maxRg4 > MAX_RG4 || rg4 > maxRg4) return false;
  if (maxH < HEADS || maxH > MAX_HEADS || heads > maxH) return false;
  return true;
}

// Portable popcount for host-side spBuf summary (used only when AF2_MSA8_SP_TRACE=1).
inline constexpr int popcount64(uint64_t x) {
  int c = 0;
  while (x) {
    x &= (x - 1ull);
    ++c;
  }
  return c;
}

struct SpBufSummary {
  bool valid = false;
  uint32_t tag = 0;
  uint32_t spDiag = 0;
  int tiles = 0;
  int heads = 0;
  uint64_t items = 0;
  uint64_t keptTotal = 0;
  double meanKept = 0.0;
  double keptPct = 0.0;
};

// Summarizes the host copy of spBuf64 using the exact consumer work-item slot mapping.
inline SpBufSummary summarizeSpBuf(const uint32_t* spBuf, size_t spBufBytes, int L, int rows, int heads) {
  SpBufSummary s{};
  if (!spBuf || L < 1 || L > MAX_ROWPACK_N || rows < 1 || rows > MAX_ROWS || heads < 1 || heads > MAX_HEADS) {
    return s;
  }
  const int tiles = tileCount(L);
  const int rg4 = rowGroupCount(rows);
  const auto lay = wideBufLayout(rows, heads);
  if (!lay.ok || spBufBytes < lay.spBufBytes || tiles < 4 || tiles > MAX_TILES) return s;

  s.tag = spBuf[0];
  s.spDiag = spBuf[1];
  s.tiles = static_cast<int>(spBuf[2]);
  s.heads = static_cast<int>(spBuf[3]);
  if (s.tiles != tiles || s.heads != heads) return s;

  const uint64_t fullM = (tiles >= 64) ? ~0ull : ((1ull << tiles) - 1ull);
  const uint64_t* masks = reinterpret_cast<const uint64_t*>(spBuf + SP_HEADER_U32);
  const int last = ((L - 1) & 63) + 1;
  const bool pinTail = (last <= 48);
  const uint64_t tailBit = pinTail ? (1ull << (tiles - 1)) : 0ull;

  auto countMask = [&](uint64_t m) -> uint64_t {
    m = (m | tailBit) & fullM;
    if (popcount64(m) < 3) m = (m | 7ull) & fullM;
    return static_cast<uint64_t>(popcount64(m));
  };

  if (s.tag == JOINT_TAG) {
    const int rem4 = tiles & 3;
    const bool p8Rem2 = (rem4 == 2) && (tiles >= 10);
    const bool p8Rem1 = (rem4 == 1) && (tiles >= 9) && (last <= 32);
    const bool usePair8 = (p8Rem2 || p8Rem1) && (rg4 >= 2) && ((rg4 & 1) == 0);
    if (usePair8) {
      const int qFull = p8Rem1 ? ((tiles - 5) >> 2) : ((tiles - 2) >> 2);
      const int tripSlot = p8Rem1 ? jointSlotIndex(tiles, qFull * 4, true, false) : -1;
      for (int rg = 0; rg < rg4; ++rg) {
        for (int h = 0; h < heads; ++h) {
          const size_t base = (static_cast<size_t>(rg) * static_cast<size_t>(heads) + static_cast<size_t>(h)) << 6;
          for (int qi = 0; qi < qFull; ++qi) {
            s.keptTotal += countMask(masks[base + static_cast<size_t>(qi)]);
            ++s.items;
          }
          if (tripSlot >= 0) {
            s.keptTotal += countMask(masks[base + static_cast<size_t>(tripSlot)]);
            ++s.items;
          }
        }
      }
      for (int sg = 0; sg < (rg4 >> 1); ++sg) {
        const int rg = sg * 2;
        for (int h = 0; h < heads; ++h) {
          const size_t base = (static_cast<size_t>(rg) * static_cast<size_t>(heads) + static_cast<size_t>(h)) << 6;
          s.keptTotal += countMask(masks[base + static_cast<size_t>(JOINT_PAIR)]);
          ++s.items;
        }
      }
    } else {
      const int qtp = (tiles + 3) / 4;
      const int nQuad = tiles - 3 * qtp;
      const int nTrip = qtp - nQuad;
      for (int rg = 0; rg < rg4; ++rg) {
        for (int h = 0; h < heads; ++h) {
          const size_t base = (static_cast<size_t>(rg) * static_cast<size_t>(heads) + static_cast<size_t>(h)) << 6;
          for (int qi = 0; qi < nQuad; ++qi) {
            s.keptTotal += countMask(masks[base + static_cast<size_t>(qi)]);
            ++s.items;
          }
          for (int ti = 0; ti < nTrip; ++ti) {
            const int qt0 = nQuad * 4 + ti * 3;
            const int slot = jointSlotIndex(tiles, qt0, true, false);
            if (slot >= 0) {
              s.keptTotal += countMask(masks[base + static_cast<size_t>(slot)]);
              ++s.items;
            }
          }
        }
      }
    }
  } else if (s.tag == MEAN_TAG) {
    for (int rg = 0; rg < rg4; ++rg) {
      for (int h = 0; h < heads; ++h) {
        const size_t base = (static_cast<size_t>(rg) * static_cast<size_t>(heads) + static_cast<size_t>(h)) << 6;
        for (int qt = 0; qt < tiles; ++qt) {
          s.keptTotal += countMask(masks[base + static_cast<size_t>(qt)]);
          ++s.items;
        }
      }
    }
  } else {
    return s;
  }

  if (s.items == 0u) return s;
  s.valid = true;
  s.meanKept = static_cast<double>(s.keptTotal) / static_cast<double>(s.items);
  s.keptPct = 100.0 * s.meanKept / static_cast<double>(tiles);
  return s;
}

#if LF_AF2_MSA8_SP
#if LF_AF2_MSA8_SP_ENV
inline bool asciiEqIgnoreCase(const char* s, size_t n, const char* lit) noexcept {
  for (size_t i = 0; i < n; ++i) {
    if (lit[i] == '\0') return false;
    unsigned char c = static_cast<unsigned char>(s[i]);
    if (c >= 'A' && c <= 'Z') c = static_cast<unsigned char>(c - 'A' + 'a');
    if (c != static_cast<unsigned char>(lit[i])) return false;
  }
  return lit[n] == '\0';
}

// Parse an optional boolean env switch with fail-closed semantics:
//   - raw == nullptr (unset): returns defVal (*invalidOut = false).
//   - Trims leading & trailing ASCII whitespace.
//   - Recognizes 0/1, true/false, on/off, yes/no, enable/disable (case-insensitive)
//     and strict base-10 integers (0 -> false, non-zero -> true).
//   - Present-but-empty or unrecognized values set *invalidOut = true and FAIL CLOSED
//     (return false) so a malformed kill switch never silently leaves the kernel active.
inline bool parseEnvBool(const char* raw, bool defVal, bool* invalidOut = nullptr) noexcept {
  if (invalidOut) *invalidOut = false;
  if (!raw) return defVal;
  auto isSpace = [](unsigned char c) noexcept {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f';
  };
  const char* b = raw;
  while (*b && isSpace(static_cast<unsigned char>(*b))) ++b;
  const char* e = b + std::strlen(b);
  while (e > b && isSpace(static_cast<unsigned char>(*(e - 1)))) --e;
  const size_t len = static_cast<size_t>(e - b);
  if (len == 0u) {
    if (invalidOut) *invalidOut = true;
    return false;
  }
  if (asciiEqIgnoreCase(b, len, "false") || asciiEqIgnoreCase(b, len, "off") ||
      asciiEqIgnoreCase(b, len, "no") || asciiEqIgnoreCase(b, len, "disable") ||
      asciiEqIgnoreCase(b, len, "disabled")) {
    return false;
  }
  if (asciiEqIgnoreCase(b, len, "true") || asciiEqIgnoreCase(b, len, "on") ||
      asciiEqIgnoreCase(b, len, "yes") || asciiEqIgnoreCase(b, len, "enable") ||
      asciiEqIgnoreCase(b, len, "enabled")) {
    return true;
  }
  size_t i = 0;
  if (b[i] == '+' || b[i] == '-') ++i;
  if (i == len) {
    if (invalidOut) *invalidOut = true;
    return false;
  }
  bool anyNonZero = false;
  for (; i < len; ++i) {
    if (b[i] < '0' || b[i] > '9') {
      if (invalidOut) *invalidOut = true;
      return false;
    }
    if (b[i] != '0') anyNonZero = true;
  }
  return anyNonZero;
}

inline bool readEnvBool(const char* name, bool defVal, FILE* warnOut = stderr) noexcept {
  const char* raw = std::getenv(name);
  bool invalid = false;
  const bool val = parseEnvBool(raw, defVal, &invalid);
  if (invalid && warnOut) {
    std::fprintf(warnOut, "[AF2_MSA8_SP] warning: unrecognized %s=\"%s\"; failing closed (disabled)\n",
                 name, raw);
  }
  return val;
}

// Latched once per process (C++11 thread-safe static init) so all resident-server
// (--serve / --multi) worker threads observe one consistent value and never race getenv.
inline bool envEnabled() noexcept {
  static const bool v = readEnvBool("AF2_MSA8_SP", true);
  return v;
}
inline bool envTraceEnabled() noexcept {
  static const bool v = readEnvBool("AF2_MSA8_SP_TRACE", LF_AF2_MSA8_SP_TRACE != 0);
  return v;
}
#else
inline constexpr bool envEnabled() noexcept { return true; }
inline constexpr bool envTraceEnabled() noexcept { return LF_AF2_MSA8_SP_TRACE != 0; }
#endif

struct State {
  bool foldActive = false;
  bool passActive = false;
  int allocDev = -1;
  int maxRg4 = 0;
  int maxH = 0;
  bool ownsWideBuf = false;
  bool ownsChainFloor = false;
  uint64_t sparseCalls = 0;
  uint64_t denseCalls = 0;
  uint64_t capturingSparse = 0;
  uint64_t capturingDense = 0;
  uint64_t capturedSparsePerReplay = 0;
  uint64_t capturedDensePerReplay = 0;
};

inline State& state() {
  static LF_TLS State s{};
  return s;
}

inline void foldReset() {
  state() = State{};
}

inline bool foldBegin(const FoldPolicy& policy, bool hasPreallocBuf, int dev,
                      int maxRg4, int maxH, bool ownsBuf, bool ownsFloor,
                      bool runtimeEnabled = envEnabled()) {
  foldReset();
  if (!runtimeEnabled || !foldPolicyAllowed(policy) || !hasPreallocBuf || dev < 0) return false;
  const int needRg4 = rowGroupCount(policy.rows);
  if (needRg4 < 1 || maxRg4 < needRg4 || maxRg4 > MAX_RG4 || maxH < HEADS || maxH > MAX_HEADS) return false;
  auto& st = state();
  st.foldActive = true;
  st.passActive = false;
  st.allocDev = dev;
  st.maxRg4 = maxRg4;
  st.maxH = maxH;
  st.ownsWideBuf = ownsBuf;
  st.ownsChainFloor = ownsFloor;
  return true;
}

inline void setPassActive(bool active) {
  auto& st = state();
  st.passActive = st.foldActive && active;
}

inline bool isFoldActive() { return state().foldActive; }
inline bool isPassActive() { return state().foldActive && state().passActive; }

inline bool canArmCall(int curDev, int n, int rows, int heads, bool hasBuf) {
  const auto& st = state();
  if (!st.foldActive || !st.passActive || !hasBuf) return false;
  if (curDev < 0 || curDev != st.allocDev) return false;
  if (heads != HEADS || heads > st.maxH || st.maxH > MAX_HEADS) return false;
  if (n < minN() || n > maxN() || n > MAX_ROWPACK_N || rows < minRows() || rows > MAX_ROWS) return false;
  const int tiles = tileCount(n);
  const int rg4 = rowGroupCount(rows);
  return tiles >= 4 && tiles <= MAX_ROWPACK_TILES && rg4 >= 1 && rg4 <= st.maxRg4 && rg4 <= MAX_RG4;
}

inline void beginCapture() {
  auto& st = state();
  st.capturingSparse = 0;
  st.capturingDense = 0;
}

inline void recordLaunch(bool usedSparse, bool capturing) {
  auto& st = state();
  if (capturing) {
    if (usedSparse) ++st.capturingSparse;
    else ++st.capturingDense;
  } else {
    if (usedSparse) ++st.sparseCalls;
    else ++st.denseCalls;
  }
}

inline void endCapture(bool succeeded) {
  auto& st = state();
  st.capturedSparsePerReplay = succeeded ? st.capturingSparse : 0;
  st.capturedDensePerReplay = succeeded ? st.capturingDense : 0;
  st.capturingSparse = 0;
  st.capturingDense = 0;
}

inline void recordReplay() {
  auto& st = state();
  if (st.foldActive && st.passActive) {
    st.sparseCalls += st.capturedSparsePerReplay;
  }
  st.denseCalls += st.capturedDensePerReplay;
}

inline void clearCaptured() {
  auto& st = state();
  st.capturedSparsePerReplay = 0;
  st.capturedDensePerReplay = 0;
  st.capturingSparse = 0;
  st.capturingDense = 0;
}

inline void resetCallsOnRetry() {
  auto& st = state();
  st.passActive = false;
  st.sparseCalls = 0;
  st.denseCalls = 0;
  st.capturingSparse = 0;
  st.capturingDense = 0;
  st.capturedSparsePerReplay = 0;
  st.capturedDensePerReplay = 0;
}

inline uint64_t sparseCalls() { return state().sparseCalls; }
inline uint64_t denseCalls() { return state().denseCalls; }
#else
inline constexpr bool envEnabled() { return false; }
inline constexpr bool envTraceEnabled() { return false; }
inline void foldReset() {}
inline bool foldBegin(const FoldPolicy&, bool, int, int, int, bool, bool) { return false; }
inline void setPassActive(bool) {}
inline bool isFoldActive() { return false; }
inline bool isPassActive() { return false; }
inline bool canArmCall(int, int, int, int, bool) { return false; }
inline void beginCapture() {}
inline void recordLaunch(bool, bool) {}
inline void endCapture(bool) {}
inline void recordReplay() {}
inline void clearCaptured() {}
inline void resetCallsOnRetry() {}
inline uint64_t sparseCalls() { return 0; }
inline uint64_t denseCalls() { return 0; }
#endif

}  // namespace af2msa8sp
