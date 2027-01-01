// OpenFold3's ground-truth permutation (openfold3/core/utils/permutation_alignment.py, AF3 SI 4.2): which copy of a
// repeated molecule in the truth each predicted molecule is scored against, and which naming of each symmetric
// component (a Val's CG1/CG2, a Phe's ring, a symmetric ligand) - chosen on the mini-rollout's prediction and then
// used by every loss of the step. On the host, in float64.
//
//   anchor        the truth's least ambiguous molecule: of the entities with the fewest copies, the copy with the
//                 most resolved token centres (more than 3), a polymer before a ligand (get_gt_anchor_mask)
//   alignments    the anchor's resolved centres onto each predicted copy of its entity, one candidate each
//                 (get_anchor_transformations)
//   matching      for each candidate, every predicted molecule greedily to the nearest unused truth copy of its entity
//                 by centroid (the predicted molecules with the most resolved truth first); the candidate whose
//                 matched centroids are nearest wins (find_greedy_optimal_mol_permutation)
//   atoms         the prediction aligned onto the permuted truth's centres, then within each component the RDKit
//                 automorphism (grad/make_of3_example.py's perms.txt) nearest over the resolved atoms
//                 (get_final_atom_permutation_index)
//
// The prediction is the crop, and the truth what of the entry is symmetry-related to it (separate_cropped_and_gt): a
// cropped copy of chain A may be matched to chain B's same residues - after a spatial crop, only if B is in the crop
// (mol_labels.py:794-814). The anchor is chosen as there (permutation_alignment.py:195-346), by the resolved centres of
// that truth: a spatial crop's anchor copy counts its centres outside the crop too.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>
#include "of3loss.h"

#if !defined(__CUDACC__)
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#elif defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#endif
#endif

#if !defined(__CUDACC__) && defined(__x86_64__) && \
    ((defined(__GNUC__) && !defined(__clang__)) || (defined(__clang__) && __clang_major__ >= 10))
#define OF3PERM_X86_RUNTIME_AVX2 1
#else
#define OF3PERM_X86_RUNTIME_AVX2 0
#endif
#if OF3PERM_X86_RUNTIME_AVX2 && \
    ((defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 9) || (defined(__clang__) && __clang_major__ >= 10))
#define OF3PERM_X86_RUNTIME_AVX512 1
#else
#define OF3PERM_X86_RUNTIME_AVX512 0
#endif
#define OF3PERM_HAS_RUNTIME_SIMD 1

namespace of3 {

struct PermInput {
  // the whole entry: per token its entity, copy (sym), chain (asym), position in its molecule, residue index, whether
  // a ligand's, its centre slot (-1 none); per slot its name; the truth and its resolved mask
  int n = 0, dense = 0;
  std::vector<int> ent, sym, asym, molTok, ri, centre;
  std::vector<int> keyAsym;                // (the files' chain for a token - Example::keyAsym; empty: asym)
  std::vector<char> ligand;
  std::vector<std::string> name;           // [n * dense], "" where no atom
  std::vector<double> xt, gm;
  // a component's symmetric namings (perms.txt): (asym, residue) -> namings, the first the identity's order
  std::map<std::pair<int, int>, std::vector<std::vector<std::string>>> perms;
  std::vector<std::array<int, 2>> bonds{};  // Protenix / Mol-1: external covalent edges, whole-entry atom slots
};

// R, t minimising sum w |R a_i + t - b_i|^2 (weightedAlign's quaternion method), applied to points
struct Rigid { double R[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, t[3] = {0, 0, 0}; };
inline Rigid fit(const std::vector<std::array<double, 3>>& a, const std::vector<std::array<double, 3>>& b, const std::vector<double>& w) {
  if (b.size() != a.size() || w.size() != a.size()) {
    throw std::invalid_argument("of3::fit: a, b, and w sizes must match");
  }
  std::vector<double> A(a.size() * 3), B(b.size() * 3);
  for (size_t i = 0; i < a.size(); ++i) for (int q = 0; q < 3; ++q) { A[i * 3 + q] = a[i][q]; B[i * 3 + q] = b[i][q]; }
  Rigid r; weightedAlign(A, B, w, r.R, r.t); return r;
}
inline std::array<double, 3> applyRigid(const Rigid& r, const std::array<double, 3>& p) {
  std::array<double, 3> o;
  for (int q = 0; q < 3; ++q) { o[q] = r.t[q]; for (int c = 0; c < 3; ++c) o[q] += r.R[q][c] * p[c]; }
  return o;
}

// With a host object, only that translation unit sees the ISA-specific
// implementation. Keep the header-only path for standalone callers.
#if defined(LF_GRAD_OF3_PERM_HOST) && LF_GRAD_OF3_PERM_HOST && !defined(LF_GRAD_OF3_PERM_HOST_IMPL)
namespace detail {
int& simdModeOverride() noexcept;
int activeSimdLevel() noexcept;
const char* activeSimdTierName() noexcept;
}  // namespace detail
std::vector<int> swappableEntities(const PermInput& P);
void permuteTruth(const PermInput& P, const std::vector<int>& keep, const std::vector<double>& xp,
                  std::vector<double>& xtOut, std::vector<double>& gmOut, std::string* report = nullptr,
                  bool spatial = false);
#else
#ifdef LF_GRAD_OF3_PERM_HOST_IMPL
#define OF3PERM_API
#else
#define OF3PERM_API inline
#endif

namespace detail {

inline uint64_t mix64(uint64_t v) {
  v ^= v >> 30;
  v *= 0xbf58476d1ce4e5b9ULL;
  v ^= v >> 27;
  v *= 0x94d049bb133111ebULL;
  v ^= v >> 31;
  return v;
}

inline uint64_t packPair(int a, int b) {
  return ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
}

inline size_t tableCap(size_t count) {
  size_t cap = 8;
  while (cap < count * 2 + 2) cap <<= 1;
  return cap;
}

inline bool rigidFinite(const Rigid& r) {
  for (int q = 0; q < 3; ++q) {
    if (!std::isfinite(r.t[q])) return false;
    for (int c = 0; c < 3; ++c) if (!std::isfinite(r.R[q][c])) return false;
  }
  return true;
}

// Runtime SIMD dispatch override for testing: 0 = auto, 1 = force scalar, 2 = force AVX2, 3 = force AVX-512F.
OF3PERM_API int& simdModeOverride() noexcept {
  static int mode = 0;
  return mode;
}

inline int hwSimdLevel() noexcept {
#if !defined(__CUDACC__) && defined(__x86_64__)
#if defined(__AVX512F__)
  return 2;
#elif OF3PERM_X86_RUNTIME_AVX512
  static const int lvl = []() noexcept {
#if defined(__GNUC__) && !defined(__clang__)
    __builtin_cpu_init();
#endif
    return __builtin_cpu_supports("avx512f") ? 2 : (__builtin_cpu_supports("avx2") ? 1 : 0);
  }();
  return lvl;
#elif defined(__AVX2__)
  return 1;
#elif OF3PERM_X86_RUNTIME_AVX2
  static const int lvl = []() noexcept {
#if defined(__GNUC__) && !defined(__clang__)
    __builtin_cpu_init();
#endif
    return __builtin_cpu_supports("avx2") ? 1 : 0;
  }();
  return lvl;
#else
  return 0;
#endif
#else
  return 0;
#endif
}

OF3PERM_API int activeSimdLevel() noexcept {
  const int ov = simdModeOverride();
  if (ov == 1) return 0;
  const int hw = hwSimdLevel();
  if (ov == 2) return hw >= 1 ? 1 : 0;
  if (ov == 3) return hw >= 2 ? 2 : hw;
  return hw;
}

OF3PERM_API const char* activeSimdTierName() noexcept {
  const int lvl = activeSimdLevel();
  return lvl >= 2 ? "AVX-512F" : (lvl == 1 ? "AVX2" : "scalar");
}

inline bool strEqFast(const std::string& a, const std::string& b) noexcept {
  const size_t n = a.size();
  if (n != b.size()) return false;
  if (n == 0) return true;
  const char* pa = a.data();
  const char* pb = b.data();
  if (pa[0] != pb[0]) return false;
  if (n <= 4) {
    for (size_t i = 1; i < n; ++i) if (pa[i] != pb[i]) return false;
    return true;
  }
  return std::memcmp(pa + 1, pb + 1, n - 1) == 0;
}

// Pack non-empty 1..8 byte ASCII/non-NUL atom names into big-endian uint64_t (preserves unsigned lexicographic order).
inline bool packAtomName(const std::string& s, uint64_t& key) noexcept {
  const size_t n = s.size();
  if (n == 0 || n > 8) return false;
  const unsigned char* p = reinterpret_cast<const unsigned char*>(s.data());
  uint64_t k = 0;
  switch (n) {
    case 1:
      if (!p[0]) return false;
      k = (uint64_t)p[0] << 56;
      break;
    case 2:
      if (!p[0] || !p[1]) return false;
      k = ((uint64_t)p[0] << 56) | ((uint64_t)p[1] << 48);
      break;
    case 3:
      if (!p[0] || !p[1] || !p[2]) return false;
      k = ((uint64_t)p[0] << 56) | ((uint64_t)p[1] << 48) | ((uint64_t)p[2] << 40);
      break;
    case 4: {
      uint32_t w = 0;
      std::memcpy(&w, p, 4);
      if ((w - 0x01010101u) & ~w & 0x80808080u) return false;
      k = ((uint64_t)p[0] << 56) | ((uint64_t)p[1] << 48) | ((uint64_t)p[2] << 40) | ((uint64_t)p[3] << 32);
      break;
    }
    default:
      for (size_t i = 0; i < n; ++i) {
        if (!p[i]) return false;
        k |= (uint64_t)p[i] << (56 - 8 * i);
      }
      break;
  }
  key = k;
  return true;
}

// Generation-stamped open-addressed table for packed uint64_t atom names (O(1) clear between components).
struct NameHash {
  std::vector<uint64_t> keys;
  std::vector<int> vals;
  std::vector<uint32_t> gens;
  size_t mask = 0;
  uint32_t gen = 0;

  static inline size_t slotFor(uint64_t k, size_t m) noexcept {
    // Fold MSB-packed 1..4 byte names into low bits before multiplicative mixing.
    const uint64_t h = ((k >> 32) ^ (uint32_t)k) * 0x9e3779b97f4a7c15ULL;
    return (size_t)(h >> 32) & m;
  }

  void reset(size_t expected) {
    const size_t need = tableCap(expected);
    if (need > keys.size()) {
      keys.assign(need, 0);
      vals.assign(need, -1);
      gens.assign(need, 0);
      mask = need - 1;
      gen = 1;
    } else if (++gen == 0) {
      std::fill(gens.begin(), gens.end(), 0);
      gen = 1;
    }
  }
  // Returns false if key already present in current generation.
  bool insertUnique(uint64_t k, int v) {
    size_t idx = slotFor(k, mask);
    while (gens[idx] == gen) {
      if (keys[idx] == k) return false;
      idx = (idx + 1) & mask;
    }
    gens[idx] = gen;
    keys[idx] = k;
    vals[idx] = v;
    return true;
  }
  int find(uint64_t k) const {
    size_t idx = slotFor(k, mask);
    while (gens[idx] == gen) {
      if (keys[idx] == k) return vals[idx];
      idx = (idx + 1) & mask;
    }
    return -1;
  }
};

struct PairSet {
  std::vector<uint64_t> keys;
  std::vector<uint8_t> used;
  size_t mask = 0;

  void init(size_t expected) {
    const size_t cap = tableCap(expected);
    keys.assign(cap, 0);
    used.assign(cap, 0);
    mask = cap - 1;
  }
  void insert(int a, int b) {
    const uint64_t k = packPair(a, b);
    size_t idx = (size_t)mix64(k) & mask;
    while (used[idx]) {
      if (keys[idx] == k) return;
      idx = (idx + 1) & mask;
    }
    used[idx] = 1;
    keys[idx] = k;
  }
  bool contains(int a, int b) const {
    if (used.empty()) return false;
    const uint64_t k = packPair(a, b);
    size_t idx = (size_t)mix64(k) & mask;
    while (used[idx]) {
      if (keys[idx] == k) return true;
      idx = (idx + 1) & mask;
    }
    return false;
  }
};

template <typename V>
struct IntMap {
  std::vector<int> keys;
  std::vector<V> vals;
  std::vector<uint8_t> used;
  size_t mask = 0;

  void init(size_t expected) {
    const size_t cap = tableCap(expected);
    keys.assign(cap, 0);
    vals.resize(cap);
    used.assign(cap, 0);
    mask = cap - 1;
  }
  void set(int k, const V& v) {
    size_t idx = (size_t)mix64((uint32_t)k) & mask;
    while (used[idx]) {
      if (keys[idx] == k) { vals[idx] = v; return; }
      idx = (idx + 1) & mask;
    }
    used[idx] = 1;
    keys[idx] = k;
    vals[idx] = v;
  }
  const V* find(int k) const {
    if (used.empty()) return nullptr;
    size_t idx = (size_t)mix64((uint32_t)k) & mask;
    while (used[idx]) {
      if (keys[idx] == k) return &vals[idx];
      idx = (idx + 1) & mask;
    }
    return nullptr;
  }
};

template <typename V>
struct PairMap {
  std::vector<uint64_t> keys;
  std::vector<V> vals;
  std::vector<uint8_t> used;
  size_t mask = 0;

  void init(size_t expected) {
    const size_t cap = tableCap(expected);
    keys.assign(cap, 0);
    vals.resize(cap);
    used.assign(cap, 0);
    mask = cap - 1;
  }
  void set(int a, int b, const V& v) {
    const uint64_t k = packPair(a, b);
    size_t idx = (size_t)mix64(k) & mask;
    while (used[idx]) {
      if (keys[idx] == k) { vals[idx] = v; return; }
      idx = (idx + 1) & mask;
    }
    used[idx] = 1;
    keys[idx] = k;
    vals[idx] = v;
  }
  const V* find(int a, int b) const {
    if (used.empty()) return nullptr;
    const uint64_t k = packPair(a, b);
    size_t idx = (size_t)mix64(k) & mask;
    while (used[idx]) {
      if (keys[idx] == k) return &vals[idx];
      idx = (idx + 1) & mask;
    }
    return nullptr;
  }
};

struct Tuple3Map {
  struct Key { int a, b, c; };
  std::vector<Key> keys;
  std::vector<int> vals;
  std::vector<uint8_t> used;
  size_t mask = 0;

  static uint64_t hash(int a, int b, int c) {
    return mix64(packPair(a, b) ^ (mix64((uint32_t)c + 0x9e3779b97f4a7c15ULL)));
  }
  void init(size_t expected) {
    const size_t cap = tableCap(expected);
    keys.resize(cap);
    vals.assign(cap, -1);
    used.assign(cap, 0);
    mask = cap - 1;
  }
  void set(int a, int b, int c, int v) {
    size_t idx = (size_t)hash(a, b, c) & mask;
    while (used[idx]) {
      if (keys[idx].a == a && keys[idx].b == b && keys[idx].c == c) { vals[idx] = v; return; }
      idx = (idx + 1) & mask;
    }
    used[idx] = 1;
    keys[idx] = {a, b, c};
    vals[idx] = v;
  }
  int at(int a, int b, int c) const {
    if (!used.empty()) {
      size_t idx = (size_t)hash(a, b, c) & mask;
      while (used[idx]) {
        if (keys[idx].a == a && keys[idx].b == b && keys[idx].c == c) return vals[idx];
        idx = (idx + 1) & mask;
      }
    }
    throw std::out_of_range("of3::permuteTruth: missing matched truth token");
  }
};

struct CopySlice {
  int origEnt;
  int kind;
  int sym;
  int lo, hi;
  uint64_t hash;
};

inline std::vector<int> swappableEntitiesImpl(const PermInput& P, int& numKindsOut,
                                              std::vector<CopySlice>* slicesOut = nullptr,
                                              std::vector<int>* orderOut = nullptr,
                                              bool* identityOrderOut = nullptr) {
  numKindsOut = 0;
  if (slicesOut) slicesOut->clear();
  if (orderOut) orderOut->clear();
  if (identityOrderOut) *identityOrderOut = true;
  if (P.n <= 0) return {};
  if (P.ent.size() < (size_t)P.n || P.sym.size() < (size_t)P.n ||
      P.molTok.size() < (size_t)P.n || P.ri.size() < (size_t)P.n) {
    throw std::invalid_argument("of3::swappableEntities: PermInput token vector shorter than P.n");
  }

  bool alreadySorted = true;
  for (int t = 1; t < P.n; ++t) {
    if (P.ent[t] < P.ent[t - 1] || (P.ent[t] == P.ent[t - 1] && P.sym[t] < P.sym[t - 1])) {
      alreadySorted = false;
      break;
    }
  }
  std::vector<int> localOrder;
  std::vector<int>& order = orderOut ? *orderOut : localOrder;
  if (!alreadySorted) {
    order.resize((size_t)P.n);
    for (int t = 0; t < P.n; ++t) order[(size_t)t] = t;
    std::sort(order.begin(), order.end(), [&](int a, int b) {
      if (P.ent[a] != P.ent[b]) return P.ent[a] < P.ent[b];
      if (P.sym[a] != P.sym[b]) return P.sym[a] < P.sym[b];
      return a < b;
    });
  }
  if (identityOrderOut) *identityOrderOut = alreadySorted;

  auto tokAt = [&](int i) { return alreadySorted ? i : order[(size_t)i]; };

  std::vector<CopySlice> localSlices;
  std::vector<CopySlice>& slices = slicesOut ? *slicesOut : localSlices;
  slices.clear();
  for (int lo = 0; lo < P.n;) {
    const int t0 = tokAt(lo);
    const int e0 = P.ent[t0], s0 = P.sym[t0];
    int hi = lo + 1;
    while (hi < P.n) {
      const int ti = tokAt(hi);
      if (P.ent[ti] != e0 || P.sym[ti] != s0) break;
      ++hi;
    }
    uint64_t h = mix64(packPair(e0, hi - lo));
    for (int i = lo; i < hi; ++i) {
      const int t = tokAt(i);
      h = (h * 0x9e3779b97f4a7c15ULL) ^ (packPair(P.molTok[t], P.ri[t]) + 0x9e3779b97f4a7c15ULL);
    }
    h = mix64(h);
    slices.push_back({e0, 0, s0, lo, hi, h});
    lo = hi;
  }

  const size_t cap = tableCap(slices.size());
  const size_t mask = cap - 1;
  std::vector<int> table(cap, -1);
  std::vector<int> ent((size_t)P.n);

  auto sameSlice = [&](const CopySlice& x, const CopySlice& y) {
    if (x.origEnt != y.origEnt || (x.hi - x.lo) != (y.hi - y.lo)) return false;
    const int len = x.hi - x.lo;
    for (int k = 0; k < len; ++k) {
      const int tx = tokAt(x.lo + k), ty = tokAt(y.lo + k);
      if (P.molTok[tx] != P.molTok[ty] || P.ri[tx] != P.ri[ty]) return false;
    }
    return true;
  };

  for (size_t c = 0; c < slices.size(); ++c) {
    CopySlice& cur = slices[c];
    size_t idx = (size_t)cur.hash & mask;
    int kind = 0;
    while (table[idx] >= 0) {
      const int prev = table[idx];
      if (slices[(size_t)prev].hash == cur.hash && sameSlice(slices[(size_t)prev], cur)) {
        kind = slices[(size_t)prev].kind;
        break;
      }
      idx = (idx + 1) & mask;
    }
    if (kind == 0) {
      kind = ++numKindsOut;
      table[idx] = (int)c;
    }
    cur.kind = kind;
    if (alreadySorted) {
      for (int i = cur.lo; i < cur.hi; ++i) ent[(size_t)i] = kind;
    } else {
      for (int i = cur.lo; i < cur.hi; ++i) ent[(size_t)order[(size_t)i]] = kind;
    }
  }
  return ent;
}

// Fast bit-exact unit-weight (w == 1.0) rigid alignment matching of3::weightedAlign to 0-ULP across all
// 4 IEEE-754 rounding modes and compiler contraction settings; falls back to of3::weightedAlign on extreme/non-finite inputs.
// Runtime probe for whether the current translation unit contracts scalar `a * b + c` into FMA.
// Exact across all 4 IEEE-754 rounding modes: exact value is 2^-104 (power of 2), whereas unfused mul+add
// rounds (1 + 2^-52)^2 to 1 + 2^-51 (or 1 + 2^-51 + 2^-52 in FE_UPWARD), yielding 0.0 or 2^-52 != 2^-104.
#if !defined(__CUDACC__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((noinline))
#endif
inline bool tuUsesFmaContract() noexcept {
  static const bool usesFma = []() noexcept {
    volatile double va = 1.0 + 0x1p-52;
    volatile double vb = 1.0 + 0x1p-52;
    volatile double vc = -1.0 - 0x1p-51;
    const double a = va, b = vb, c = vc;
    const double r = a * b + c;
    return r == 0x1p-104;
  }();
  return usesFma;
}

inline int normalFrexpExp(double v) noexcept {
  uint64_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return (int)((bits >> 52) & 0x7FFu) - 1022;
}

inline void weightedAlignUnit(const double* __restrict__ ax, const double* __restrict__ ay, const double* __restrict__ az,
                              const double* __restrict__ bx, const double* __restrict__ by, const double* __restrict__ bz,
                              size_t n, double R[3][3], double t[3]) {
  auto setIdentity = [&](const double ca[3], const double cb[3]) {
    for (int p = 0; p < 3; ++p) for (int q = 0; q < 3; ++q) R[p][q] = p == q ? 1.0 : 0.0;
    for (int p = 0; p < 3; ++p) {
      const double diff = (std::isfinite(ca[p]) && std::isfinite(cb[p])) ? (cb[p] - ca[p]) : 0.0;
      t[p] = std::isfinite(diff) ? diff : 0.0;
    }
  };
  auto fallback = [&]() {
    std::vector<double> a(n * 3), b(n * 3), w(n, 1.0);
    for (size_t i = 0; i < n; ++i) {
      a[i * 3 + 0] = ax[i]; a[i * 3 + 1] = ay[i]; a[i * 3 + 2] = az[i];
      b[i * 3 + 0] = bx[i]; b[i * 3 + 1] = by[i]; b[i * 3 + 2] = bz[i];
    }
    weightedAlign(a, b, w, R, t);
  };
  // Match the scalar subtraction of the two centres even for signed zeros.
  if (n == 0) { fallback(); return; }

  constexpr double kMinNorm = 1e-100;
  constexpr double kMaxNorm = 1e100;
  double maxCoordA = 0.0, maxCoordB = 0.0;
  bool hasA[3] = {false, false, false}, hasB[3] = {false, false, false};
  int maxExpA[3] = {0, 0, 0}, maxExpB[3] = {0, 0, 0};
  double sumA[3] = {0.0, 0.0, 0.0}, sumB[3] = {0.0, 0.0, 0.0};
  for (size_t i = 0; i < n; ++i) {
    const double ac[3] = {ax[i], ay[i], az[i]};
    const double bc[3] = {bx[i], by[i], bz[i]};
    for (int c = 0; c < 3; ++c) {
      const double aa = std::fabs(ac[c]), bb = std::fabs(bc[c]);
      if (!std::isfinite(aa) || !std::isfinite(bb) || aa > kMaxNorm || bb > kMaxNorm ||
          (aa > 0.0 && aa < kMinNorm) || (bb > 0.0 && bb < kMinNorm)) {
        fallback();
        return;
      }
      if (aa > maxCoordA) maxCoordA = aa;
      if (bb > maxCoordB) maxCoordB = bb;
      if (aa > 0.0) {
        const int ea = normalFrexpExp(aa);
        if (!hasA[c] || ea > maxExpA[c]) { maxExpA[c] = ea; hasA[c] = true; }
        sumA[c] += ac[c];
      }
      if (bb > 0.0) {
        const int eb = normalFrexpExp(bb);
        if (!hasB[c] || eb > maxExpB[c]) { maxExpB[c] = eb; hasB[c] = true; }
        sumB[c] += bc[c];
      }
    }
  }
  const double denomScaled = 0.5 * (double)n + std::ldexp(EPS, -1);
  double ca[3] = {0.0, 0.0, 0.0}, cb[3] = {0.0, 0.0, 0.0};
  for (int c = 0; c < 3; ++c) {
    if (hasA[c]) {
      const double caScaled = std::ldexp(sumA[c], -(1 + maxExpA[c]));
      ca[c] = std::ldexp(caScaled / denomScaled, maxExpA[c]);
    }
    if (hasB[c]) {
      const double cbScaled = std::ldexp(sumB[c], -(1 + maxExpB[c]));
      cb[c] = std::ldexp(cbScaled / denomScaled, maxExpB[c]);
    }
  }
  if (!std::isfinite(ca[0]) || !std::isfinite(ca[1]) || !std::isfinite(ca[2]) ||
      !std::isfinite(cb[0]) || !std::isfinite(cb[1]) || !std::isfinite(cb[2])) {
    setIdentity(ca, cb);
    return;
  }

  bool anyTerm = false;
  int maxExpS = std::numeric_limits<int>::min();
  double Sraw[3][3] = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
  const bool useFma = tuUsesFmaContract();
  for (size_t i = 0; i < n; ++i) {
    const double da0 = ax[i] - ca[0], da1 = ay[i] - ca[1], da2 = az[i] - ca[2];
    const double db0 = bx[i] - cb[0], db1 = by[i] - cb[1], db2 = bz[i] - cb[2];
    const double aMag = std::max(std::fabs(da0), std::max(std::fabs(da1), std::fabs(da2)));
    const double bMag = std::max(std::fabs(db0), std::max(std::fabs(db1), std::fabs(db2)));
    if (!(aMag > 0.0) || !(bMag > 0.0)) continue;
    if (aMag < kMinNorm || bMag < kMinNorm || aMag > kMaxNorm || bMag > kMaxNorm) {
      fallback();
      return;
    }
    const int termExp = 1 + normalFrexpExp(aMag) + normalFrexpExp(bMag);
    if (!anyTerm || termExp > maxExpS) { maxExpS = termExp; anyTerm = true; }
    if (useFma) {
      Sraw[0][0] = std::fma(da0, db0, Sraw[0][0]); Sraw[0][1] = std::fma(da0, db1, Sraw[0][1]); Sraw[0][2] = std::fma(da0, db2, Sraw[0][2]);
      Sraw[1][0] = std::fma(da1, db0, Sraw[1][0]); Sraw[1][1] = std::fma(da1, db1, Sraw[1][1]); Sraw[1][2] = std::fma(da1, db2, Sraw[1][2]);
      Sraw[2][0] = std::fma(da2, db0, Sraw[2][0]); Sraw[2][1] = std::fma(da2, db1, Sraw[2][1]); Sraw[2][2] = std::fma(da2, db2, Sraw[2][2]);
    } else {
      Sraw[0][0] += da0 * db0; Sraw[0][1] += da0 * db1; Sraw[0][2] += da0 * db2;
      Sraw[1][0] += da1 * db0; Sraw[1][1] += da1 * db1; Sraw[1][2] += da1 * db2;
      Sraw[2][0] += da2 * db0; Sraw[2][1] += da2 * db1; Sraw[2][2] += da2 * db2;
    }
  }
  if (!anyTerm) {
    setIdentity(ca, cb);
    return;
  }
  double S[3][3];
  for (int p = 0; p < 3; ++p) {
    for (int q = 0; q < 3; ++q) {
      const double v = Sraw[p][q];
      if (!std::isfinite(v) || (v != 0.0 && std::fabs(v) < kMinNorm)) {
        fallback();
        return;
      }
      S[p][q] = std::ldexp(v, -maxExpS);
    }
  }
  const double N[4][4] = {{S[0][0] + S[1][1] + S[2][2], S[1][2] - S[2][1], S[2][0] - S[0][2], S[0][1] - S[1][0]},
                          {S[1][2] - S[2][1], S[0][0] - S[1][1] - S[2][2], S[0][1] + S[1][0], S[2][0] + S[0][2]},
                          {S[2][0] - S[0][2], S[0][1] + S[1][0], -S[0][0] + S[1][1] - S[2][2], S[1][2] + S[2][1]},
                          {S[0][1] - S[1][0], S[2][0] + S[0][2], S[1][2] + S[2][1], -S[0][0] - S[1][1] + S[2][2]}};
  double maxAbsN = 0.0;
  for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) maxAbsN = std::max(maxAbsN, std::fabs(N[i][j]));
  if (!(maxAbsN > 0.0) || !std::isfinite(maxAbsN)) {
    setIdentity(ca, cb);
    return;
  }
  double A[4][4], V[4][4];
  for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) { A[i][j] = N[i][j] / maxAbsN; V[i][j] = i == j; }
  for (int sweep = 0; sweep < 60; ++sweep) {
    double off = 0.0; for (int i = 0; i < 4; ++i) for (int j = i + 1; j < 4; ++j) off += A[i][j] * A[i][j];
    if (off < 1e-30) break;
    for (int p = 0; p < 4; ++p) for (int q = p + 1; q < 4; ++q) {
      if (std::fabs(A[p][q]) < 1e-300) continue;
      const double th = (A[q][q] - A[p][p]) / (2 * A[p][q]);
      const double tt = (th >= 0 ? 1 : -1) / (std::fabs(th) + std::hypot(th, 1.0)), c = 1 / std::hypot(tt, 1.0), s = tt * c;
      for (int k = 0; k < 4; ++k) { const double x = A[k][p], y = A[k][q]; A[k][p] = c * x - s * y; A[k][q] = s * x + c * y; }
      for (int k = 0; k < 4; ++k) { const double x = A[p][k], y = A[q][k]; A[p][k] = c * x - s * y; A[q][k] = s * x + c * y; }
      for (int k = 0; k < 4; ++k) { const double x = V[k][p], y = V[k][q]; V[k][p] = c * x - s * y; V[k][q] = s * x + c * y; }
    }
  }
  int best = 0; for (int i = 1; i < 4; ++i) if (A[i][i] > A[best][best]) best = i;
  const double q0 = V[0][best], q1 = V[1][best], q2 = V[2][best], q3 = V[3][best];
  const double Rm[3][3] = {{q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3, 2 * (q1 * q2 - q0 * q3), 2 * (q1 * q3 + q0 * q2)},
                           {2 * (q1 * q2 + q0 * q3), q0 * q0 - q1 * q1 + q2 * q2 - q3 * q3, 2 * (q2 * q3 - q0 * q1)},
                           {2 * (q1 * q3 - q0 * q2), 2 * (q2 * q3 + q0 * q1), q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3}};
  for (int p = 0; p < 3; ++p) for (int q = 0; q < 3; ++q) R[p][q] = Rm[p][q];
  const double scaleT = (maxCoordA > 1e300 || maxCoordB > 1e300) ? 0.25 : 1.0;
  for (int p = 0; p < 3; ++p) {
    double v = cb[p] * scaleT;
    for (int q = 0; q < 3; ++q) v -= R[p][q] * (ca[q] * scaleT);
    t[p] = std::fabs(v) <= std::numeric_limits<double>::max() * scaleT ? v / scaleT : 0.0;
  }
}

// Compute squared distance matrix d2[p * gCnt + g] = |pd[p] - gt[g]|^2 with exact mul+add order (0-ULP across scalar/AVX2/AVX-512F and all 4 rounding modes).
#if !defined(__CUDACC__) && defined(__GNUC__) && !defined(__clang__)
__attribute__((noinline, optimize("fp-contract=off")))
#endif
static inline void computeDist2MatrixScalar(const double* __restrict__ px, const double* __restrict__ py,
                                            const double* __restrict__ pz, size_t pCnt,
                                            const double* __restrict__ gx, const double* __restrict__ gy,
                                            const double* __restrict__ gz, size_t gCnt,
                                            double* __restrict__ d2Out) noexcept {
#if !defined(__CUDACC__) && defined(__clang__)
#pragma clang fp contract(off)
#endif
  for (size_t p = 0; p < pCnt; ++p) {
    const double x = px[p], y = py[p], z = pz[p];
    double* row = d2Out + p * gCnt;
    size_t g = 0;
#if !defined(__CUDACC__) && defined(__ARM_NEON) && defined(__aarch64__)
    const float64x2_t vx = vdupq_n_f64(x), vy = vdupq_n_f64(y), vz = vdupq_n_f64(z);
    for (; g + 2 <= gCnt; g += 2) {
      const float64x2_t dx = vsubq_f64(vx, vld1q_f64(gx + g));
      const float64x2_t dy = vsubq_f64(vy, vld1q_f64(gy + g));
      const float64x2_t dz = vsubq_f64(vz, vld1q_f64(gz + g));
      const float64x2_t s = vaddq_f64(vaddq_f64(vmulq_f64(dx, dx), vmulq_f64(dy, dy)), vmulq_f64(dz, dz));
      vst1q_f64(row + g, s);
    }
#endif
    for (; g < gCnt; ++g) {
      const double dx = x - gx[g], dy = y - gy[g], dz = z - gz[g];
      row[g] = (dx * dx + dy * dy) + dz * dz;
    }
  }
}

#if !defined(__CUDACC__) && (OF3PERM_X86_RUNTIME_AVX2 || defined(__AVX2__))
#if OF3PERM_X86_RUNTIME_AVX2
#if defined(__clang__)
__attribute__((target("avx2")))
#else
__attribute__((noinline, target("avx2"), optimize("fp-contract=off")))
#endif
#elif defined(__GNUC__) && !defined(__clang__)
__attribute__((noinline, optimize("fp-contract=off")))
#endif
static inline void computeDist2MatrixAvx2(const double* __restrict__ px, const double* __restrict__ py,
                                          const double* __restrict__ pz, size_t pCnt,
                                          const double* __restrict__ gx, const double* __restrict__ gy,
                                          const double* __restrict__ gz, size_t gCnt,
                                          double* __restrict__ d2Out) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  size_t p = 0;
  for (; p + 4 <= pCnt; p += 4) {
    const __m256d vx0 = _mm256_set1_pd(px[p + 0]), vy0 = _mm256_set1_pd(py[p + 0]), vz0 = _mm256_set1_pd(pz[p + 0]);
    const __m256d vx1 = _mm256_set1_pd(px[p + 1]), vy1 = _mm256_set1_pd(py[p + 1]), vz1 = _mm256_set1_pd(pz[p + 1]);
    const __m256d vx2 = _mm256_set1_pd(px[p + 2]), vy2 = _mm256_set1_pd(py[p + 2]), vz2 = _mm256_set1_pd(pz[p + 2]);
    const __m256d vx3 = _mm256_set1_pd(px[p + 3]), vy3 = _mm256_set1_pd(py[p + 3]), vz3 = _mm256_set1_pd(pz[p + 3]);
    double* r0 = d2Out + (p + 0) * gCnt;
    double* r1 = d2Out + (p + 1) * gCnt;
    double* r2 = d2Out + (p + 2) * gCnt;
    double* r3 = d2Out + (p + 3) * gCnt;
    size_t g = 0;
    for (; g + 4 <= gCnt; g += 4) {
      const __m256d vgx = _mm256_loadu_pd(gx + g);
      const __m256d vgy = _mm256_loadu_pd(gy + g);
      const __m256d vgz = _mm256_loadu_pd(gz + g);
      const __m256d dx0 = _mm256_sub_pd(vx0, vgx), dy0 = _mm256_sub_pd(vy0, vgy), dz0 = _mm256_sub_pd(vz0, vgz);
      const __m256d dx1 = _mm256_sub_pd(vx1, vgx), dy1 = _mm256_sub_pd(vy1, vgy), dz1 = _mm256_sub_pd(vz1, vgz);
      const __m256d dx2 = _mm256_sub_pd(vx2, vgx), dy2 = _mm256_sub_pd(vy2, vgy), dz2 = _mm256_sub_pd(vz2, vgz);
      const __m256d dx3 = _mm256_sub_pd(vx3, vgx), dy3 = _mm256_sub_pd(vy3, vgy), dz3 = _mm256_sub_pd(vz3, vgz);
      _mm256_storeu_pd(r0 + g, _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(dx0, dx0), _mm256_mul_pd(dy0, dy0)), _mm256_mul_pd(dz0, dz0)));
      _mm256_storeu_pd(r1 + g, _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(dx1, dx1), _mm256_mul_pd(dy1, dy1)), _mm256_mul_pd(dz1, dz1)));
      _mm256_storeu_pd(r2 + g, _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(dx2, dx2), _mm256_mul_pd(dy2, dy2)), _mm256_mul_pd(dz2, dz2)));
      _mm256_storeu_pd(r3 + g, _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(dx3, dx3), _mm256_mul_pd(dy3, dy3)), _mm256_mul_pd(dz3, dz3)));
    }
    for (; g < gCnt; ++g) {
      const double gxv = gx[g], gyv = gy[g], gzv = gz[g];
      for (size_t k = 0; k < 4; ++k) {
        const double dx = px[p + k] - gxv, dy = py[p + k] - gyv, dz = pz[p + k] - gzv;
        d2Out[(p + k) * gCnt + g] = (dx * dx + dy * dy) + dz * dz;
      }
    }
  }
  for (; p < pCnt; ++p) {
    const double x = px[p], y = py[p], z = pz[p];
    double* row = d2Out + p * gCnt;
    const __m256d vx = _mm256_set1_pd(x), vy = _mm256_set1_pd(y), vz = _mm256_set1_pd(z);
    size_t g = 0;
    for (; g + 4 <= gCnt; g += 4) {
      const __m256d dx = _mm256_sub_pd(vx, _mm256_loadu_pd(gx + g));
      const __m256d dy = _mm256_sub_pd(vy, _mm256_loadu_pd(gy + g));
      const __m256d dz = _mm256_sub_pd(vz, _mm256_loadu_pd(gz + g));
      _mm256_storeu_pd(row + g, _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy)), _mm256_mul_pd(dz, dz)));
    }
    for (; g < gCnt; ++g) {
      const double dx = x - gx[g], dy = y - gy[g], dz = z - gz[g];
      row[g] = (dx * dx + dy * dy) + dz * dz;
    }
  }
}
#endif

#if !defined(__CUDACC__) && (OF3PERM_X86_RUNTIME_AVX512 || defined(__AVX512F__))
#if OF3PERM_X86_RUNTIME_AVX512
#if defined(__clang__)
__attribute__((target("avx512f")))
#else
__attribute__((noinline, target("avx512f"), optimize("fp-contract=off")))
#endif
#elif defined(__GNUC__) && !defined(__clang__)
__attribute__((noinline, optimize("fp-contract=off")))
#endif
static inline void computeDist2MatrixAvx512(const double* __restrict__ px, const double* __restrict__ py,
                                            const double* __restrict__ pz, size_t pCnt,
                                            const double* __restrict__ gx, const double* __restrict__ gy,
                                            const double* __restrict__ gz, size_t gCnt,
                                            double* __restrict__ d2Out) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  size_t p = 0;
  for (; p + 4 <= pCnt; p += 4) {
    const __m512d vx0 = _mm512_set1_pd(px[p + 0]), vy0 = _mm512_set1_pd(py[p + 0]), vz0 = _mm512_set1_pd(pz[p + 0]);
    const __m512d vx1 = _mm512_set1_pd(px[p + 1]), vy1 = _mm512_set1_pd(py[p + 1]), vz1 = _mm512_set1_pd(pz[p + 1]);
    const __m512d vx2 = _mm512_set1_pd(px[p + 2]), vy2 = _mm512_set1_pd(py[p + 2]), vz2 = _mm512_set1_pd(pz[p + 2]);
    const __m512d vx3 = _mm512_set1_pd(px[p + 3]), vy3 = _mm512_set1_pd(py[p + 3]), vz3 = _mm512_set1_pd(pz[p + 3]);
    double* r0 = d2Out + (p + 0) * gCnt;
    double* r1 = d2Out + (p + 1) * gCnt;
    double* r2 = d2Out + (p + 2) * gCnt;
    double* r3 = d2Out + (p + 3) * gCnt;
    size_t g = 0;
    for (; g + 8 <= gCnt; g += 8) {
      const __m512d vgx = _mm512_loadu_pd(gx + g);
      const __m512d vgy = _mm512_loadu_pd(gy + g);
      const __m512d vgz = _mm512_loadu_pd(gz + g);
      const __m512d dx0 = _mm512_sub_pd(vx0, vgx), dy0 = _mm512_sub_pd(vy0, vgy), dz0 = _mm512_sub_pd(vz0, vgz);
      const __m512d dx1 = _mm512_sub_pd(vx1, vgx), dy1 = _mm512_sub_pd(vy1, vgy), dz1 = _mm512_sub_pd(vz1, vgz);
      const __m512d dx2 = _mm512_sub_pd(vx2, vgx), dy2 = _mm512_sub_pd(vy2, vgy), dz2 = _mm512_sub_pd(vz2, vgz);
      const __m512d dx3 = _mm512_sub_pd(vx3, vgx), dy3 = _mm512_sub_pd(vy3, vgy), dz3 = _mm512_sub_pd(vz3, vgz);
      _mm512_storeu_pd(r0 + g, _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(dx0, dx0), _mm512_mul_pd(dy0, dy0)), _mm512_mul_pd(dz0, dz0)));
      _mm512_storeu_pd(r1 + g, _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(dx1, dx1), _mm512_mul_pd(dy1, dy1)), _mm512_mul_pd(dz1, dz1)));
      _mm512_storeu_pd(r2 + g, _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(dx2, dx2), _mm512_mul_pd(dy2, dy2)), _mm512_mul_pd(dz2, dz2)));
      _mm512_storeu_pd(r3 + g, _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(dx3, dx3), _mm512_mul_pd(dy3, dy3)), _mm512_mul_pd(dz3, dz3)));
    }
    for (; g < gCnt; ++g) {
      const double gxv = gx[g], gyv = gy[g], gzv = gz[g];
      for (size_t k = 0; k < 4; ++k) {
        const double dx = px[p + k] - gxv, dy = py[p + k] - gyv, dz = pz[p + k] - gzv;
        d2Out[(p + k) * gCnt + g] = (dx * dx + dy * dy) + dz * dz;
      }
    }
  }
  for (; p < pCnt; ++p) {
    const double x = px[p], y = py[p], z = pz[p];
    double* row = d2Out + p * gCnt;
    const __m512d vx = _mm512_set1_pd(x), vy = _mm512_set1_pd(y), vz = _mm512_set1_pd(z);
    size_t g = 0;
    for (; g + 8 <= gCnt; g += 8) {
      const __m512d dx = _mm512_sub_pd(vx, _mm512_loadu_pd(gx + g));
      const __m512d dy = _mm512_sub_pd(vy, _mm512_loadu_pd(gy + g));
      const __m512d dz = _mm512_sub_pd(vz, _mm512_loadu_pd(gz + g));
      _mm512_storeu_pd(row + g, _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(dx, dx), _mm512_mul_pd(dy, dy)), _mm512_mul_pd(dz, dz)));
    }
    for (; g < gCnt; ++g) {
      const double dx = x - gx[g], dy = y - gy[g], dz = z - gz[g];
      row[g] = (dx * dx + dy * dy) + dz * dz;
    }
  }
}
#endif

inline void computeDist2Matrix(const double* px, const double* py, const double* pz, size_t pCnt,
                               const double* gx, const double* gy, const double* gz, size_t gCnt,
                               double* d2Out) noexcept {
  if (pCnt == 0 || gCnt == 0) return;
#if !defined(__CUDACC__)
  const int lvl = activeSimdLevel();
#if OF3PERM_X86_RUNTIME_AVX512 || defined(__AVX512F__)
  if (lvl >= 2 && gCnt >= 8) {
    computeDist2MatrixAvx512(px, py, pz, pCnt, gx, gy, gz, gCnt, d2Out);
    return;
  }
#endif
#if OF3PERM_X86_RUNTIME_AVX2 || defined(__AVX2__)
  if (lvl >= 1 && gCnt >= 4) {
    computeDist2MatrixAvx2(px, py, pz, pCnt, gx, gy, gz, gCnt, d2Out);
    return;
  }
#endif
#endif
  computeDist2MatrixScalar(px, py, pz, pCnt, gx, gy, gz, gCnt, d2Out);
}

// SoA PairStats storage with +16 zeroed tail padding per row for ASan-safe SIMD candidate matching.
struct PairStatsSoA {
  size_t nP = 0, nG = 0, stride = 0, plane = 0;
  std::vector<double> buf;     // 14 contiguous SoA planes of size `plane`
  std::vector<uint8_t> flags;  // 0x00: !hasPts, 0x80: hasPts && finite, 0x81: hasPts && !finite

  inline double* pDiv0() noexcept { return buf.data() + 0 * plane; }
  inline double* pDiv1() noexcept { return buf.data() + 1 * plane; }
  inline double* pDiv2() noexcept { return buf.data() + 2 * plane; }
  inline double* gtDiv0() noexcept { return buf.data() + 3 * plane; }
  inline double* gtDiv1() noexcept { return buf.data() + 4 * plane; }
  inline double* gtDiv2() noexcept { return buf.data() + 5 * plane; }
  inline double* gtAbsDiv0() noexcept { return buf.data() + 6 * plane; }
  inline double* gtAbsDiv1() noexcept { return buf.data() + 7 * plane; }
  inline double* gtAbsDiv2() noexcept { return buf.data() + 8 * plane; }
  inline double* pcErr0() noexcept { return buf.data() + 9 * plane; }
  inline double* pcErr1() noexcept { return buf.data() + 10 * plane; }
  inline double* pcErr2() noexcept { return buf.data() + 11 * plane; }
  inline double* cScaled() noexcept { return buf.data() + 12 * plane; }
  inline double* epsMul() noexcept { return buf.data() + 13 * plane; }

  inline const double* pDiv0() const noexcept { return buf.data() + 0 * plane; }
  inline const double* pDiv1() const noexcept { return buf.data() + 1 * plane; }
  inline const double* pDiv2() const noexcept { return buf.data() + 2 * plane; }
  inline const double* gtDiv0() const noexcept { return buf.data() + 3 * plane; }
  inline const double* gtDiv1() const noexcept { return buf.data() + 4 * plane; }
  inline const double* gtDiv2() const noexcept { return buf.data() + 5 * plane; }
  inline const double* gtAbsDiv0() const noexcept { return buf.data() + 6 * plane; }
  inline const double* gtAbsDiv1() const noexcept { return buf.data() + 7 * plane; }
  inline const double* gtAbsDiv2() const noexcept { return buf.data() + 8 * plane; }
  inline const double* pcErr0() const noexcept { return buf.data() + 9 * plane; }
  inline const double* pcErr1() const noexcept { return buf.data() + 10 * plane; }
  inline const double* pcErr2() const noexcept { return buf.data() + 11 * plane; }
  inline const double* cScaled() const noexcept { return buf.data() + 12 * plane; }
  inline const double* epsMul() const noexcept { return buf.data() + 13 * plane; }

  void init(size_t np, size_t ng) {
    nP = np;
    nG = ng;
    stride = (ng + 16 + 7) & ~size_t(7);
    plane = np * stride + 16;
    buf.assign(14 * plane, 0.0);
    flags.assign(plane, 0);
  }

  inline void setFinalized(size_t pIdx, size_t gIdx, const double pc[3], const double pcAbs[3],
                           const double gtSum[3], const double gtAbs[3], double cnt) noexcept {
    const size_t idx = pIdx * stride + gIdx;
    if (!(cnt > 0.0)) {
      flags[idx] = 0;
      return;
    }
    const double denom = cnt + 1e-4;
    const double invDenom = 1.0 / denom;
    const double em = 8.0 * (cnt + 8.0) * 1.12e-16;
    const double cs = cnt * invDenom;
    cScaled()[idx] = cs;
    epsMul()[idx] = em;
    const double pd0 = pc[0] / denom, pd1 = pc[1] / denom, pd2 = pc[2] / denom;
    const double gd0 = gtSum[0] * invDenom, gd1 = gtSum[1] * invDenom, gd2 = gtSum[2] * invDenom;
    const double ga0 = gtAbs[0] * invDenom, ga1 = gtAbs[1] * invDenom, ga2 = gtAbs[2] * invDenom;
    const double pe0 = em * (pcAbs[0] * invDenom) + 1e-300;
    const double pe1 = em * (pcAbs[1] * invDenom) + 1e-300;
    const double pe2 = em * (pcAbs[2] * invDenom) + 1e-300;
    pDiv0()[idx] = pd0; pDiv1()[idx] = pd1; pDiv2()[idx] = pd2;
    gtDiv0()[idx] = gd0; gtDiv1()[idx] = gd1; gtDiv2()[idx] = gd2;
    gtAbsDiv0()[idx] = ga0; gtAbsDiv1()[idx] = ga1; gtAbsDiv2()[idx] = ga2;
    pcErr0()[idx] = pe0; pcErr1()[idx] = pe1; pcErr2()[idx] = pe2;
    const bool ok = std::isfinite(cs) && std::isfinite(em) &&
                    std::isfinite(pd0) && std::isfinite(pd1) && std::isfinite(pd2) &&
                    std::isfinite(gd0) && std::isfinite(gd1) && std::isfinite(gd2) &&
                    std::isfinite(ga0) && std::isfinite(ga1) && std::isfinite(ga2) &&
                    std::isfinite(pe0) && std::isfinite(pe1) && std::isfinite(pe2) &&
                    std::isfinite(pcAbs[0]) && std::isfinite(pcAbs[1]) && std::isfinite(pcAbs[2]) &&
                    std::isfinite(gtAbs[0]) && std::isfinite(gtAbs[1]) && std::isfinite(gtAbs[2]);
    flags[idx] = ok ? 0x80u : 0x81u;
  }
};

struct PairAccum {
  double pc[3], pcAbs[3], gtSum[3], gtAbs[3], cnt;
};

static inline PairAccum accumPairDenseScalar(const int* __restrict__ lmt,
                                             const double* __restrict__ px, const double* __restrict__ py, const double* __restrict__ pz,
                                             const double* __restrict__ pax, const double* __restrict__ pay, const double* __restrict__ paz,
                                             size_t nPts, const uint8_t* __restrict__ hasRes,
                                             const double* __restrict__ gx, const double* __restrict__ gy, const double* __restrict__ gz,
                                             const double* __restrict__ gax, const double* __restrict__ gay, const double* __restrict__ gaz) noexcept {
  PairAccum out = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, 0.0};
  for (size_t i = 0; i < nPts; ++i) {
    const size_t idx = (size_t)lmt[i];
    if (!hasRes[idx]) continue;
    out.pc[0] += px[i]; out.pc[1] += py[i]; out.pc[2] += pz[i];
    out.pcAbs[0] += pax[i]; out.pcAbs[1] += pay[i]; out.pcAbs[2] += paz[i];
    out.gtSum[0] += gx[idx]; out.gtSum[1] += gy[idx]; out.gtSum[2] += gz[idx];
    out.gtAbs[0] += gax[idx]; out.gtAbs[1] += gay[idx]; out.gtAbs[2] += gaz[idx];
    out.cnt += 1.0;
  }
  return out;
}

#if !defined(__CUDACC__) && (OF3PERM_X86_RUNTIME_AVX2 || defined(__AVX2__))
#if OF3PERM_X86_RUNTIME_AVX2
#if defined(__clang__)
__attribute__((target("avx2")))
#else
__attribute__((target("avx2"), optimize("fp-contract=off")))
#endif
#elif defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
static inline double hsum256d(__m256d v) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  alignas(32) double tmp[4];
  _mm256_store_pd(tmp, v);
  return (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
}

#if OF3PERM_X86_RUNTIME_AVX2
#if defined(__clang__)
__attribute__((target("avx2")))
#else
__attribute__((target("avx2"), optimize("fp-contract=off")))
#endif
#elif defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
static inline PairAccum accumPairDenseAvx2(const int* __restrict__ lmt, bool isContig,
                                           const double* __restrict__ px, const double* __restrict__ py, const double* __restrict__ pz,
                                           const double* __restrict__ pax, const double* __restrict__ pay, const double* __restrict__ paz,
                                           size_t nPts, const uint8_t* __restrict__ hasRes,
                                           const double* __restrict__ gx, const double* __restrict__ gy, const double* __restrict__ gz,
                                           const double* __restrict__ gax, const double* __restrict__ gay, const double* __restrict__ gaz) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  __m256d vpx = _mm256_setzero_pd(), vpy = _mm256_setzero_pd(), vpz = _mm256_setzero_pd();
  __m256d vpax = _mm256_setzero_pd(), vpay = _mm256_setzero_pd(), vpaz = _mm256_setzero_pd();
  __m256d vgx = _mm256_setzero_pd(), vgy = _mm256_setzero_pd(), vgz = _mm256_setzero_pd();
  __m256d vgax = _mm256_setzero_pd(), vgay = _mm256_setzero_pd(), vgaz = _mm256_setzero_pd();
  const __m256d vzero = _mm256_setzero_pd();
  int cntI = 0;
  if (isContig) {
    const size_t base = (size_t)lmt[0];
    for (size_t i = 0; i < nPts; i += 4) {
      const size_t rem = nPts - i;
      uint32_t m = 0;
      const size_t lim = rem < 4 ? rem : 4;
      for (size_t k = 0; k < lim; ++k) m |= (uint32_t)(hasRes[base + i + k] != 0) << k;
      if (!m) continue;
      if (m == 0xFu) {
        vpx = _mm256_add_pd(vpx, _mm256_loadu_pd(px + i));
        vpy = _mm256_add_pd(vpy, _mm256_loadu_pd(py + i));
        vpz = _mm256_add_pd(vpz, _mm256_loadu_pd(pz + i));
        vpax = _mm256_add_pd(vpax, _mm256_loadu_pd(pax + i));
        vpay = _mm256_add_pd(vpay, _mm256_loadu_pd(pay + i));
        vpaz = _mm256_add_pd(vpaz, _mm256_loadu_pd(paz + i));
        vgx = _mm256_add_pd(vgx, _mm256_loadu_pd(gx + base + i));
        vgy = _mm256_add_pd(vgy, _mm256_loadu_pd(gy + base + i));
        vgz = _mm256_add_pd(vgz, _mm256_loadu_pd(gz + base + i));
        vgax = _mm256_add_pd(vgax, _mm256_loadu_pd(gax + base + i));
        vgay = _mm256_add_pd(vgay, _mm256_loadu_pd(gay + base + i));
        vgaz = _mm256_add_pd(vgaz, _mm256_loadu_pd(gaz + base + i));
        cntI += 4;
      } else {
        const __m256d vm = _mm256_castsi256_pd(_mm256_setr_epi64x(
            (m & 1u) ? -1LL : 0LL, (m & 2u) ? -1LL : 0LL, (m & 4u) ? -1LL : 0LL, (m & 8u) ? -1LL : 0LL));
        vpx = _mm256_add_pd(vpx, _mm256_and_pd(vm, _mm256_loadu_pd(px + i)));
        vpy = _mm256_add_pd(vpy, _mm256_and_pd(vm, _mm256_loadu_pd(py + i)));
        vpz = _mm256_add_pd(vpz, _mm256_and_pd(vm, _mm256_loadu_pd(pz + i)));
        vpax = _mm256_add_pd(vpax, _mm256_and_pd(vm, _mm256_loadu_pd(pax + i)));
        vpay = _mm256_add_pd(vpay, _mm256_and_pd(vm, _mm256_loadu_pd(pay + i)));
        vpaz = _mm256_add_pd(vpaz, _mm256_and_pd(vm, _mm256_loadu_pd(paz + i)));
        vgx = _mm256_add_pd(vgx, _mm256_and_pd(vm, _mm256_loadu_pd(gx + base + i)));
        vgy = _mm256_add_pd(vgy, _mm256_and_pd(vm, _mm256_loadu_pd(gy + base + i)));
        vgz = _mm256_add_pd(vgz, _mm256_and_pd(vm, _mm256_loadu_pd(gz + base + i)));
        vgax = _mm256_add_pd(vgax, _mm256_and_pd(vm, _mm256_loadu_pd(gax + base + i)));
        vgay = _mm256_add_pd(vgay, _mm256_and_pd(vm, _mm256_loadu_pd(gay + base + i)));
        vgaz = _mm256_add_pd(vgaz, _mm256_and_pd(vm, _mm256_loadu_pd(gaz + base + i)));
        cntI += __builtin_popcount(m);
      }
    }
  } else {
    for (size_t i = 0; i < nPts; i += 4) {
      const size_t rem = nPts - i;
      const size_t lim = rem < 4 ? rem : 4;
      uint32_t m = 0;
      for (size_t k = 0; k < lim; ++k) m |= (uint32_t)(hasRes[(size_t)lmt[i + k]] != 0) << k;
      if (!m) continue;
      const __m128i vidx = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lmt + i));
      const __m256d vm = _mm256_castsi256_pd(_mm256_setr_epi64x(
          (m & 1u) ? -1LL : 0LL, (m & 2u) ? -1LL : 0LL, (m & 4u) ? -1LL : 0LL, (m & 8u) ? -1LL : 0LL));
      vpx = _mm256_add_pd(vpx, _mm256_and_pd(vm, _mm256_loadu_pd(px + i)));
      vpy = _mm256_add_pd(vpy, _mm256_and_pd(vm, _mm256_loadu_pd(py + i)));
      vpz = _mm256_add_pd(vpz, _mm256_and_pd(vm, _mm256_loadu_pd(pz + i)));
      vpax = _mm256_add_pd(vpax, _mm256_and_pd(vm, _mm256_loadu_pd(pax + i)));
      vpay = _mm256_add_pd(vpay, _mm256_and_pd(vm, _mm256_loadu_pd(pay + i)));
      vpaz = _mm256_add_pd(vpaz, _mm256_and_pd(vm, _mm256_loadu_pd(paz + i)));
      vgx = _mm256_add_pd(vgx, _mm256_mask_i32gather_pd(vzero, gx, vidx, vm, 8));
      vgy = _mm256_add_pd(vgy, _mm256_mask_i32gather_pd(vzero, gy, vidx, vm, 8));
      vgz = _mm256_add_pd(vgz, _mm256_mask_i32gather_pd(vzero, gz, vidx, vm, 8));
      vgax = _mm256_add_pd(vgax, _mm256_mask_i32gather_pd(vzero, gax, vidx, vm, 8));
      vgay = _mm256_add_pd(vgay, _mm256_mask_i32gather_pd(vzero, gay, vidx, vm, 8));
      vgaz = _mm256_add_pd(vgaz, _mm256_mask_i32gather_pd(vzero, gaz, vidx, vm, 8));
      cntI += __builtin_popcount(m);
    }
  }
  PairAccum out;
  out.pc[0] = hsum256d(vpx); out.pc[1] = hsum256d(vpy); out.pc[2] = hsum256d(vpz);
  out.pcAbs[0] = hsum256d(vpax); out.pcAbs[1] = hsum256d(vpay); out.pcAbs[2] = hsum256d(vpaz);
  out.gtSum[0] = hsum256d(vgx); out.gtSum[1] = hsum256d(vgy); out.gtSum[2] = hsum256d(vgz);
  out.gtAbs[0] = hsum256d(vgax); out.gtAbs[1] = hsum256d(vgay); out.gtAbs[2] = hsum256d(vgaz);
  out.cnt = (double)cntI;
  return out;
}
#endif

#if !defined(__CUDACC__) && (OF3PERM_X86_RUNTIME_AVX512 || defined(__AVX512F__))
#if OF3PERM_X86_RUNTIME_AVX512
#if defined(__clang__)
__attribute__((target("avx512f")))
#else
__attribute__((target("avx512f"), optimize("fp-contract=off")))
#endif
#elif defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
static inline double hsum512d(__m512d v) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  alignas(64) double tmp[8];
  _mm512_store_pd(tmp, v);
  return ((tmp[0] + tmp[1]) + (tmp[2] + tmp[3])) + ((tmp[4] + tmp[5]) + (tmp[6] + tmp[7]));
}

#if OF3PERM_X86_RUNTIME_AVX512
#if defined(__clang__)
__attribute__((target("avx512f")))
#else
__attribute__((target("avx512f"), optimize("fp-contract=off")))
#endif
#elif defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
static inline PairAccum accumPairDenseAvx512(const int* __restrict__ lmt, bool isContig,
                                             const double* __restrict__ px, const double* __restrict__ py, const double* __restrict__ pz,
                                             const double* __restrict__ pax, const double* __restrict__ pay, const double* __restrict__ paz,
                                             size_t nPts, const uint8_t* __restrict__ hasRes,
                                             const double* __restrict__ gx, const double* __restrict__ gy, const double* __restrict__ gz,
                                             const double* __restrict__ gax, const double* __restrict__ gay, const double* __restrict__ gaz) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  __m512d vpx = _mm512_setzero_pd(), vpy = _mm512_setzero_pd(), vpz = _mm512_setzero_pd();
  __m512d vpax = _mm512_setzero_pd(), vpay = _mm512_setzero_pd(), vpaz = _mm512_setzero_pd();
  __m512d vgx = _mm512_setzero_pd(), vgy = _mm512_setzero_pd(), vgz = _mm512_setzero_pd();
  __m512d vgax = _mm512_setzero_pd(), vgay = _mm512_setzero_pd(), vgaz = _mm512_setzero_pd();
  const __m512d vzero = _mm512_setzero_pd();
  int cntI = 0;
  if (isContig) {
    const size_t base = (size_t)lmt[0];
    for (size_t i = 0; i < nPts; i += 8) {
      const size_t rem = nPts - i;
      const uint8_t tailMask = rem >= 8 ? 0xFFu : (uint8_t)((1u << rem) - 1u);
      const __m128i vh = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(hasRes + base + i));
      const uint8_t m = (uint8_t)(_mm_movemask_epi8(vh) & tailMask);
      if (!m) continue;
      if (m == 0xFFu) {
        vpx = _mm512_add_pd(vpx, _mm512_loadu_pd(px + i));
        vpy = _mm512_add_pd(vpy, _mm512_loadu_pd(py + i));
        vpz = _mm512_add_pd(vpz, _mm512_loadu_pd(pz + i));
        vpax = _mm512_add_pd(vpax, _mm512_loadu_pd(pax + i));
        vpay = _mm512_add_pd(vpay, _mm512_loadu_pd(pay + i));
        vpaz = _mm512_add_pd(vpaz, _mm512_loadu_pd(paz + i));
        vgx = _mm512_add_pd(vgx, _mm512_loadu_pd(gx + base + i));
        vgy = _mm512_add_pd(vgy, _mm512_loadu_pd(gy + base + i));
        vgz = _mm512_add_pd(vgz, _mm512_loadu_pd(gz + base + i));
        vgax = _mm512_add_pd(vgax, _mm512_loadu_pd(gax + base + i));
        vgay = _mm512_add_pd(vgay, _mm512_loadu_pd(gay + base + i));
        vgaz = _mm512_add_pd(vgaz, _mm512_loadu_pd(gaz + base + i));
        cntI += 8;
      } else {
        const __mmask8 km = (__mmask8)m;
        vpx = _mm512_mask_add_pd(vpx, km, vpx, _mm512_loadu_pd(px + i));
        vpy = _mm512_mask_add_pd(vpy, km, vpy, _mm512_loadu_pd(py + i));
        vpz = _mm512_mask_add_pd(vpz, km, vpz, _mm512_loadu_pd(pz + i));
        vpax = _mm512_mask_add_pd(vpax, km, vpax, _mm512_loadu_pd(pax + i));
        vpay = _mm512_mask_add_pd(vpay, km, vpay, _mm512_loadu_pd(pay + i));
        vpaz = _mm512_mask_add_pd(vpaz, km, vpaz, _mm512_loadu_pd(paz + i));
        vgx = _mm512_mask_add_pd(vgx, km, vgx, _mm512_loadu_pd(gx + base + i));
        vgy = _mm512_mask_add_pd(vgy, km, vgy, _mm512_loadu_pd(gy + base + i));
        vgz = _mm512_mask_add_pd(vgz, km, vgz, _mm512_loadu_pd(gz + base + i));
        vgax = _mm512_mask_add_pd(vgax, km, vgax, _mm512_loadu_pd(gax + base + i));
        vgay = _mm512_mask_add_pd(vgay, km, vgay, _mm512_loadu_pd(gay + base + i));
        vgaz = _mm512_mask_add_pd(vgaz, km, vgaz, _mm512_loadu_pd(gaz + base + i));
        cntI += __builtin_popcount(m);
      }
    }
  } else {
    for (size_t i = 0; i < nPts; i += 8) {
      const size_t rem = nPts - i;
      const size_t lim = rem < 8 ? rem : 8;
      uint8_t m = 0;
      for (size_t k = 0; k < lim; ++k) m |= (uint8_t)((hasRes[(size_t)lmt[i + k]] != 0) << k);
      if (!m) continue;
      const __mmask8 km = (__mmask8)m;
      const __m256i vidx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lmt + i));
      vpx = _mm512_mask_add_pd(vpx, km, vpx, _mm512_loadu_pd(px + i));
      vpy = _mm512_mask_add_pd(vpy, km, vpy, _mm512_loadu_pd(py + i));
      vpz = _mm512_mask_add_pd(vpz, km, vpz, _mm512_loadu_pd(pz + i));
      vpax = _mm512_mask_add_pd(vpax, km, vpax, _mm512_loadu_pd(pax + i));
      vpay = _mm512_mask_add_pd(vpay, km, vpay, _mm512_loadu_pd(pay + i));
      vpaz = _mm512_mask_add_pd(vpaz, km, vpaz, _mm512_loadu_pd(paz + i));
      vgx = _mm512_add_pd(vgx, _mm512_mask_i32gather_pd(vzero, km, vidx, gx, 8));
      vgy = _mm512_add_pd(vgy, _mm512_mask_i32gather_pd(vzero, km, vidx, gy, 8));
      vgz = _mm512_add_pd(vgz, _mm512_mask_i32gather_pd(vzero, km, vidx, gz, 8));
      vgax = _mm512_add_pd(vgax, _mm512_mask_i32gather_pd(vzero, km, vidx, gax, 8));
      vgay = _mm512_add_pd(vgay, _mm512_mask_i32gather_pd(vzero, km, vidx, gay, 8));
      vgaz = _mm512_add_pd(vgaz, _mm512_mask_i32gather_pd(vzero, km, vidx, gaz, 8));
      cntI += __builtin_popcount(m);
    }
  }
  PairAccum out;
  out.pc[0] = hsum512d(vpx); out.pc[1] = hsum512d(vpy); out.pc[2] = hsum512d(vpz);
  out.pcAbs[0] = hsum512d(vpax); out.pcAbs[1] = hsum512d(vpay); out.pcAbs[2] = hsum512d(vpaz);
  out.gtSum[0] = hsum512d(vgx); out.gtSum[1] = hsum512d(vgy); out.gtSum[2] = hsum512d(vgz);
  out.gtAbs[0] = hsum512d(vgax); out.gtAbs[1] = hsum512d(vgay); out.gtAbs[2] = hsum512d(vgaz);
  out.cnt = (double)cntI;
  return out;
}
#endif

inline PairAccum accumPairDense(const int* lmt, bool isContig,
                                const double* px, const double* py, const double* pz,
                                const double* pax, const double* pay, const double* paz,
                                size_t nPts, const uint8_t* hasRes,
                                const double* gx, const double* gy, const double* gz,
                                const double* gax, const double* gay, const double* gaz) noexcept {
  if (nPts == 0) return PairAccum{{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, 0.0};
#if !defined(__CUDACC__)
  const int lvl = activeSimdLevel();
#if OF3PERM_X86_RUNTIME_AVX512 || defined(__AVX512F__)
  if (lvl >= 2 && nPts >= 8) {
    return accumPairDenseAvx512(lmt, isContig, px, py, pz, pax, pay, paz, nPts, hasRes, gx, gy, gz, gax, gay, gaz);
  }
#endif
#if OF3PERM_X86_RUNTIME_AVX2 || defined(__AVX2__)
  if (lvl >= 1 && nPts >= 4) {
    return accumPairDenseAvx2(lmt, isContig, px, py, pz, pax, pay, paz, nPts, hasRes, gx, gy, gz, gax, gay, gaz);
  }
#endif
#endif
  return accumPairDenseScalar(lmt, px, py, pz, pax, pay, paz, nPts, hasRes, gx, gy, gz, gax, gay, gaz);
}

struct RigidCandParams {
  double r00, r01, r02, t0;
  double r10, r11, r12, t1;
  double r20, r21, r22, t2;
  double ar00, ar01, ar02, at0;
  double ar10, ar11, ar12, at1;
  double ar20, ar21, ar22, at2;
};

struct PairScanResult {
  int bestGIdx = -1;
  double bestMid = std::numeric_limits<double>::max();
  double bestLo = std::numeric_limits<double>::max();
  double bestHi = std::numeric_limits<double>::max();
  double secondLo = std::numeric_limits<double>::max();
  bool needExact = false;
};

static inline PairScanResult scanPairStatsRowScalar(const PairStatsSoA& soa, size_t rowOff, size_t nG,
                                                    const uint8_t* __restrict__ usedGt,
                                                    const RigidCandParams& C) noexcept {
  constexpr double BIG = std::numeric_limits<double>::max();
  PairScanResult res;
  for (size_t gIdx = 0; gIdx < nG; ++gIdx) {
    if (usedGt[gIdx]) continue;
    const size_t idx = rowOff + gIdx;
    const uint8_t fl = soa.flags[idx];
    double dLo = BIG, dHi = BIG, dMid = BIG;
    if (fl & 0x80u) {
      if (fl & 0x01u) { res.needExact = true; return res; }
      const double cs = soa.cScaled()[idx], em = soa.epsMul()[idx];
      const double gd0 = soa.gtDiv0()[idx], gd1 = soa.gtDiv1()[idx], gd2 = soa.gtDiv2()[idx];
      const double ga0 = soa.gtAbsDiv0()[idx], ga1 = soa.gtAbsDiv1()[idx], ga2 = soa.gtAbsDiv2()[idx];
      const double pd0 = soa.pDiv0()[idx], pd1 = soa.pDiv1()[idx], pd2 = soa.pDiv2()[idx];
      const double g0 = ((cs * C.t0 + C.r00 * gd0) + C.r01 * gd1) + C.r02 * gd2;
      const double g1 = ((cs * C.t1 + C.r10 * gd0) + C.r11 * gd1) + C.r12 * gd2;
      const double g2 = ((cs * C.t2 + C.r20 * gd0) + C.r21 * gd1) + C.r22 * gd2;
      const double m0 = cs * C.at0 + C.ar00 * ga0 + C.ar01 * ga1 + C.ar02 * ga2;
      const double m1 = cs * C.at1 + C.ar10 * ga0 + C.ar11 * ga1 + C.ar12 * ga2;
      const double m2 = cs * C.at2 + C.ar20 * ga0 + C.ar21 * ga1 + C.ar22 * ga2;
      const double v0 = pd0 - g0, v1 = pd1 - g1, v2 = pd2 - g2;
      const double e0 = em * m0 + soa.pcErr0()[idx] + 1.6e-15 * (std::fabs(pd0) + std::fabs(g0));
      const double e1 = em * m1 + soa.pcErr1()[idx] + 1.6e-15 * (std::fabs(pd1) + std::fabs(g1));
      const double e2 = em * m2 + soa.pcErr2()[idx] + 1.6e-15 * (std::fabs(pd2) + std::fabs(g2));
      const double av0 = std::fabs(v0), av1 = std::fabs(v1), av2 = std::fabs(v2);
      const double lo0 = av0 > e0 ? (av0 - e0) : 0.0, hi0 = av0 + e0;
      const double lo1 = av1 > e1 ? (av1 - e1) : 0.0, hi1 = av1 + e1;
      const double lo2 = av2 > e2 ? (av2 - e2) : 0.0, hi2 = av2 + e2;
      const double loSum = lo0 * lo0 + lo1 * lo1 + lo2 * lo2;
      const double hiSum = hi0 * hi0 + hi1 * hi1 + hi2 * hi2;
      const double midSum = v0 * v0 + v1 * v1 + v2 * v2;
      if (!std::isfinite(hiSum) || !std::isfinite(m0) || !std::isfinite(m1) || !std::isfinite(m2)) {
        res.needExact = true;
        return res;
      }
      const double sumErr = 1.0e-15 * hiSum + 1e-300;
      dLo = loSum > sumErr ? (loSum - sumErr) : 0.0;
      dHi = hiSum + sumErr;
      dMid = midSum;
      if (!std::isfinite(dHi)) { res.needExact = true; return res; }
    }
    if (res.bestGIdx < 0 || dMid < res.bestMid) {
      if (res.bestGIdx >= 0 && res.bestLo < res.secondLo) res.secondLo = res.bestLo;
      res.bestGIdx = (int)gIdx;
      res.bestMid = dMid;
      res.bestLo = dLo;
      res.bestHi = dHi;
    } else if (dLo < res.secondLo) {
      res.secondLo = dLo;
    }
  }
  return res;
}

#if !defined(__CUDACC__) && (OF3PERM_X86_RUNTIME_AVX2 || defined(__AVX2__))
#if OF3PERM_X86_RUNTIME_AVX2
#if defined(__clang__)
__attribute__((target("avx2")))
#else
__attribute__((target("avx2"), optimize("fp-contract=off")))
#endif
#elif defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
static inline PairScanResult scanPairStatsRowAvx2(const PairStatsSoA& soa, size_t rowOff, size_t nG,
                                                  const uint8_t* __restrict__ usedGt,
                                                  const RigidCandParams& C) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  constexpr double BIG = std::numeric_limits<double>::max();
  PairScanResult res;
  const __m256d vr00 = _mm256_set1_pd(C.r00), vr01 = _mm256_set1_pd(C.r01), vr02 = _mm256_set1_pd(C.r02), vt0 = _mm256_set1_pd(C.t0);
  const __m256d vr10 = _mm256_set1_pd(C.r10), vr11 = _mm256_set1_pd(C.r11), vr12 = _mm256_set1_pd(C.r12), vt1 = _mm256_set1_pd(C.t1);
  const __m256d vr20 = _mm256_set1_pd(C.r20), vr21 = _mm256_set1_pd(C.r21), vr22 = _mm256_set1_pd(C.r22), vt2 = _mm256_set1_pd(C.t2);
  const __m256d var00 = _mm256_set1_pd(C.ar00), var01 = _mm256_set1_pd(C.ar01), var02 = _mm256_set1_pd(C.ar02), vat0 = _mm256_set1_pd(C.at0);
  const __m256d var10 = _mm256_set1_pd(C.ar10), var11 = _mm256_set1_pd(C.ar11), var12 = _mm256_set1_pd(C.ar12), vat1 = _mm256_set1_pd(C.at1);
  const __m256d var20 = _mm256_set1_pd(C.ar20), var21 = _mm256_set1_pd(C.ar21), var22 = _mm256_set1_pd(C.ar22), vat2 = _mm256_set1_pd(C.at2);
  const __m256d vAbsMask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7fffffffffffffffLL));
  const __m256d vZero = _mm256_setzero_pd();
  const __m256d vE16 = _mm256_set1_pd(1.6e-15);
  const __m256d vE10 = _mm256_set1_pd(1.0e-15);
  const __m256d vE300 = _mm256_set1_pd(1e-300);
  const __m256d vBig = _mm256_set1_pd(BIG);

  const double* pDiv0 = soa.pDiv0() + rowOff;
  const double* pDiv1 = soa.pDiv1() + rowOff;
  const double* pDiv2 = soa.pDiv2() + rowOff;
  const double* gtDiv0 = soa.gtDiv0() + rowOff;
  const double* gtDiv1 = soa.gtDiv1() + rowOff;
  const double* gtDiv2 = soa.gtDiv2() + rowOff;
  const double* gtAbs0 = soa.gtAbsDiv0() + rowOff;
  const double* gtAbs1 = soa.gtAbsDiv1() + rowOff;
  const double* gtAbs2 = soa.gtAbsDiv2() + rowOff;
  const double* pcErr0 = soa.pcErr0() + rowOff;
  const double* pcErr1 = soa.pcErr1() + rowOff;
  const double* pcErr2 = soa.pcErr2() + rowOff;
  const double* cSc = soa.cScaled() + rowOff;
  const double* epsM = soa.epsMul() + rowOff;
  const uint8_t* fl = soa.flags.data() + rowOff;

  for (size_t g = 0; g < nG; g += 4) {
    uint32_t u4 = 0, f4 = 0;
    std::memcpy(&u4, usedGt + g, 4);
    const int activeMask = (~_mm_movemask_epi8(_mm_cvtsi32_si128((int)u4))) & 0xF;
    if (!activeMask) continue;
    std::memcpy(&f4, fl + g, 4);
    const __m128i vf = _mm_cvtsi32_si128((int)f4);
    const int hasPtsMask = _mm_movemask_epi8(vf) & activeMask;
    const int badFinMask = _mm_movemask_epi8(_mm_slli_epi16(vf, 7)) & activeMask;
    if (badFinMask) { res.needExact = true; return res; }
    if (!hasPtsMask) {
      if (res.bestGIdx < 0) {
        const int firstLane = __builtin_ctz((unsigned)activeMask);
        res.bestGIdx = (int)(g + (size_t)firstLane);
      }
      continue;
    }

    const __m256d vcs = _mm256_loadu_pd(cSc + g);
    const __m256d vem = _mm256_loadu_pd(epsM + g);
    const __m256d vgd0 = _mm256_loadu_pd(gtDiv0 + g), vgd1 = _mm256_loadu_pd(gtDiv1 + g), vgd2 = _mm256_loadu_pd(gtDiv2 + g);
    const __m256d vga0 = _mm256_loadu_pd(gtAbs0 + g), vga1 = _mm256_loadu_pd(gtAbs1 + g), vga2 = _mm256_loadu_pd(gtAbs2 + g);
    const __m256d vpd0 = _mm256_loadu_pd(pDiv0 + g), vpd1 = _mm256_loadu_pd(pDiv1 + g), vpd2 = _mm256_loadu_pd(pDiv2 + g);

    const __m256d vg0 = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(vcs, vt0), _mm256_mul_pd(vr00, vgd0)), _mm256_mul_pd(vr01, vgd1)), _mm256_mul_pd(vr02, vgd2));
    const __m256d vg1 = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(vcs, vt1), _mm256_mul_pd(vr10, vgd0)), _mm256_mul_pd(vr11, vgd1)), _mm256_mul_pd(vr12, vgd2));
    const __m256d vg2 = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(vcs, vt2), _mm256_mul_pd(vr20, vgd0)), _mm256_mul_pd(vr21, vgd1)), _mm256_mul_pd(vr22, vgd2));

    const __m256d vm0 = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(vcs, vat0), _mm256_mul_pd(var00, vga0)), _mm256_mul_pd(var01, vga1)), _mm256_mul_pd(var02, vga2));
    const __m256d vm1 = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(vcs, vat1), _mm256_mul_pd(var10, vga0)), _mm256_mul_pd(var11, vga1)), _mm256_mul_pd(var12, vga2));
    const __m256d vm2 = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(vcs, vat2), _mm256_mul_pd(var20, vga0)), _mm256_mul_pd(var21, vga1)), _mm256_mul_pd(var22, vga2));

    const __m256d vv0 = _mm256_sub_pd(vpd0, vg0), vv1 = _mm256_sub_pd(vpd1, vg1), vv2 = _mm256_sub_pd(vpd2, vg2);
    const __m256d ve0 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(vem, vm0), _mm256_loadu_pd(pcErr0 + g)),
                                      _mm256_mul_pd(vE16, _mm256_add_pd(_mm256_and_pd(vpd0, vAbsMask), _mm256_and_pd(vg0, vAbsMask))));
    const __m256d ve1 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(vem, vm1), _mm256_loadu_pd(pcErr1 + g)),
                                      _mm256_mul_pd(vE16, _mm256_add_pd(_mm256_and_pd(vpd1, vAbsMask), _mm256_and_pd(vg1, vAbsMask))));
    const __m256d ve2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(vem, vm2), _mm256_loadu_pd(pcErr2 + g)),
                                      _mm256_mul_pd(vE16, _mm256_add_pd(_mm256_and_pd(vpd2, vAbsMask), _mm256_and_pd(vg2, vAbsMask))));

    const __m256d vav0 = _mm256_and_pd(vv0, vAbsMask), vav1 = _mm256_and_pd(vv1, vAbsMask), vav2 = _mm256_and_pd(vv2, vAbsMask);
    const __m256d vlo0 = _mm256_max_pd(vZero, _mm256_sub_pd(vav0, ve0)), vhi0 = _mm256_add_pd(vav0, ve0);
    const __m256d vlo1 = _mm256_max_pd(vZero, _mm256_sub_pd(vav1, ve1)), vhi1 = _mm256_add_pd(vav1, ve1);
    const __m256d vlo2 = _mm256_max_pd(vZero, _mm256_sub_pd(vav2, ve2)), vhi2 = _mm256_add_pd(vav2, ve2);

    const __m256d vloSum = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(vlo0, vlo0), _mm256_mul_pd(vlo1, vlo1)), _mm256_mul_pd(vlo2, vlo2));
    const __m256d vhiSum = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(vhi0, vhi0), _mm256_mul_pd(vhi1, vhi1)), _mm256_mul_pd(vhi2, vhi2));
    const __m256d vmidSum = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(vv0, vv0), _mm256_mul_pd(vv1, vv1)), _mm256_mul_pd(vv2, vv2));

    const __m256d vsumErr = _mm256_add_pd(_mm256_mul_pd(vE10, vhiSum), vE300);
    const __m256d vdLo = _mm256_max_pd(vZero, _mm256_sub_pd(vloSum, vsumErr));
    const __m256d vdHi = _mm256_add_pd(vhiSum, vsumErr);

    const __m256d vFin = _mm256_and_pd(_mm256_and_pd(_mm256_cmp_pd(vdHi, vBig, _CMP_LE_OQ), _mm256_cmp_pd(vm0, vBig, _CMP_LE_OQ)),
                                       _mm256_and_pd(_mm256_cmp_pd(vm1, vBig, _CMP_LE_OQ), _mm256_cmp_pd(vm2, vBig, _CMP_LE_OQ)));
    const int finMask = _mm256_movemask_pd(vFin);
    if ((hasPtsMask & ~finMask) != 0) { res.needExact = true; return res; }

    if (res.bestGIdx >= 0) {
      const int interesting = (_mm256_movemask_pd(_mm256_cmp_pd(vmidSum, _mm256_set1_pd(res.bestMid), _CMP_LT_OQ)) |
                               _mm256_movemask_pd(_mm256_cmp_pd(vdLo, _mm256_set1_pd(res.secondLo), _CMP_LT_OQ))) & hasPtsMask;
      if (!interesting) continue;
    }

    alignas(32) double aMid[4], aLo[4], aHi[4];
    _mm256_store_pd(aMid, vmidSum);
    _mm256_store_pd(aLo, vdLo);
    _mm256_store_pd(aHi, vdHi);
    int m = activeMask;
    while (m) {
      const int lane = __builtin_ctz((unsigned)m);
      m &= (m - 1);
      const bool hp = (hasPtsMask & (1 << lane)) != 0;
      const double dMid = hp ? aMid[lane] : BIG;
      const double dLo = hp ? aLo[lane] : BIG;
      const double dHi = hp ? aHi[lane] : BIG;
      if (res.bestGIdx < 0 || dMid < res.bestMid) {
        if (res.bestGIdx >= 0 && res.bestLo < res.secondLo) res.secondLo = res.bestLo;
        res.bestGIdx = (int)(g + (size_t)lane);
        res.bestMid = dMid;
        res.bestLo = dLo;
        res.bestHi = dHi;
      } else if (dLo < res.secondLo) {
        res.secondLo = dLo;
      }
    }
  }
  return res;
}
#endif

#if !defined(__CUDACC__) && (OF3PERM_X86_RUNTIME_AVX512 || defined(__AVX512F__))
#if OF3PERM_X86_RUNTIME_AVX512
#if defined(__clang__)
__attribute__((target("avx512f")))
#else
__attribute__((target("avx512f"), optimize("fp-contract=off")))
#endif
#elif defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
static inline PairScanResult scanPairStatsRowAvx512(const PairStatsSoA& soa, size_t rowOff, size_t nG,
                                                    const uint8_t* __restrict__ usedGt,
                                                    const RigidCandParams& C) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  constexpr double BIG = std::numeric_limits<double>::max();
  PairScanResult res;
  const __m512d vr00 = _mm512_set1_pd(C.r00), vr01 = _mm512_set1_pd(C.r01), vr02 = _mm512_set1_pd(C.r02), vt0 = _mm512_set1_pd(C.t0);
  const __m512d vr10 = _mm512_set1_pd(C.r10), vr11 = _mm512_set1_pd(C.r11), vr12 = _mm512_set1_pd(C.r12), vt1 = _mm512_set1_pd(C.t1);
  const __m512d vr20 = _mm512_set1_pd(C.r20), vr21 = _mm512_set1_pd(C.r21), vr22 = _mm512_set1_pd(C.r22), vt2 = _mm512_set1_pd(C.t2);
  const __m512d var00 = _mm512_set1_pd(C.ar00), var01 = _mm512_set1_pd(C.ar01), var02 = _mm512_set1_pd(C.ar02), vat0 = _mm512_set1_pd(C.at0);
  const __m512d var10 = _mm512_set1_pd(C.ar10), var11 = _mm512_set1_pd(C.ar11), var12 = _mm512_set1_pd(C.ar12), vat1 = _mm512_set1_pd(C.at1);
  const __m512d var20 = _mm512_set1_pd(C.ar20), var21 = _mm512_set1_pd(C.ar21), var22 = _mm512_set1_pd(C.ar22), vat2 = _mm512_set1_pd(C.at2);
  const __m512i vAbsMaskI = _mm512_set1_epi64(0x7fffffffffffffffLL);
  const __m512d vZero = _mm512_setzero_pd();
  const __m512d vE16 = _mm512_set1_pd(1.6e-15);
  const __m512d vE10 = _mm512_set1_pd(1.0e-15);
  const __m512d vE300 = _mm512_set1_pd(1e-300);
  const __m512d vBig = _mm512_set1_pd(BIG);

  const double* pDiv0 = soa.pDiv0() + rowOff;
  const double* pDiv1 = soa.pDiv1() + rowOff;
  const double* pDiv2 = soa.pDiv2() + rowOff;
  const double* gtDiv0 = soa.gtDiv0() + rowOff;
  const double* gtDiv1 = soa.gtDiv1() + rowOff;
  const double* gtDiv2 = soa.gtDiv2() + rowOff;
  const double* gtAbs0 = soa.gtAbsDiv0() + rowOff;
  const double* gtAbs1 = soa.gtAbsDiv1() + rowOff;
  const double* gtAbs2 = soa.gtAbsDiv2() + rowOff;
  const double* pcErr0 = soa.pcErr0() + rowOff;
  const double* pcErr1 = soa.pcErr1() + rowOff;
  const double* pcErr2 = soa.pcErr2() + rowOff;
  const double* cSc = soa.cScaled() + rowOff;
  const double* epsM = soa.epsMul() + rowOff;
  const uint8_t* fl = soa.flags.data() + rowOff;

  for (size_t g = 0; g < nG; g += 8) {
    const __m128i vu = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(usedGt + g));
    const uint8_t activeMask = (uint8_t)((~_mm_movemask_epi8(vu)) & 0xFF);
    if (!activeMask) continue;
    const __m128i vf = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(fl + g));
    const uint8_t hasPtsMask = (uint8_t)(_mm_movemask_epi8(vf) & activeMask);
    const uint8_t badFinMask = (uint8_t)(_mm_movemask_epi8(_mm_slli_epi16(vf, 7)) & activeMask);
    if (badFinMask) { res.needExact = true; return res; }
    if (!hasPtsMask) {
      if (res.bestGIdx < 0) {
        const int firstLane = __builtin_ctz((unsigned)activeMask);
        res.bestGIdx = (int)(g + (size_t)firstLane);
      }
      continue;
    }

    const __m512d vcs = _mm512_loadu_pd(cSc + g);
    const __m512d vem = _mm512_loadu_pd(epsM + g);
    const __m512d vgd0 = _mm512_loadu_pd(gtDiv0 + g), vgd1 = _mm512_loadu_pd(gtDiv1 + g), vgd2 = _mm512_loadu_pd(gtDiv2 + g);
    const __m512d vga0 = _mm512_loadu_pd(gtAbs0 + g), vga1 = _mm512_loadu_pd(gtAbs1 + g), vga2 = _mm512_loadu_pd(gtAbs2 + g);
    const __m512d vpd0 = _mm512_loadu_pd(pDiv0 + g), vpd1 = _mm512_loadu_pd(pDiv1 + g), vpd2 = _mm512_loadu_pd(pDiv2 + g);

    const __m512d vg0 = _mm512_add_pd(_mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(vcs, vt0), _mm512_mul_pd(vr00, vgd0)), _mm512_mul_pd(vr01, vgd1)), _mm512_mul_pd(vr02, vgd2));
    const __m512d vg1 = _mm512_add_pd(_mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(vcs, vt1), _mm512_mul_pd(vr10, vgd0)), _mm512_mul_pd(vr11, vgd1)), _mm512_mul_pd(vr12, vgd2));
    const __m512d vg2 = _mm512_add_pd(_mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(vcs, vt2), _mm512_mul_pd(vr20, vgd0)), _mm512_mul_pd(vr21, vgd1)), _mm512_mul_pd(vr22, vgd2));

    const __m512d vm0 = _mm512_add_pd(_mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(vcs, vat0), _mm512_mul_pd(var00, vga0)), _mm512_mul_pd(var01, vga1)), _mm512_mul_pd(var02, vga2));
    const __m512d vm1 = _mm512_add_pd(_mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(vcs, vat1), _mm512_mul_pd(var10, vga0)), _mm512_mul_pd(var11, vga1)), _mm512_mul_pd(var12, vga2));
    const __m512d vm2 = _mm512_add_pd(_mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(vcs, vat2), _mm512_mul_pd(var20, vga0)), _mm512_mul_pd(var21, vga1)), _mm512_mul_pd(var22, vga2));

    const __m512d vv0 = _mm512_sub_pd(vpd0, vg0), vv1 = _mm512_sub_pd(vpd1, vg1), vv2 = _mm512_sub_pd(vpd2, vg2);
    const __m512d vapd0 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(vpd0), vAbsMaskI));
    const __m512d vapd1 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(vpd1), vAbsMaskI));
    const __m512d vapd2 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(vpd2), vAbsMaskI));
    const __m512d vag0 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(vg0), vAbsMaskI));
    const __m512d vag1 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(vg1), vAbsMaskI));
    const __m512d vag2 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(vg2), vAbsMaskI));

    const __m512d ve0 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(vem, vm0), _mm512_loadu_pd(pcErr0 + g)), _mm512_mul_pd(vE16, _mm512_add_pd(vapd0, vag0)));
    const __m512d ve1 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(vem, vm1), _mm512_loadu_pd(pcErr1 + g)), _mm512_mul_pd(vE16, _mm512_add_pd(vapd1, vag1)));
    const __m512d ve2 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(vem, vm2), _mm512_loadu_pd(pcErr2 + g)), _mm512_mul_pd(vE16, _mm512_add_pd(vapd2, vag2)));

    const __m512d vav0 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(vv0), vAbsMaskI));
    const __m512d vav1 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(vv1), vAbsMaskI));
    const __m512d vav2 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(vv2), vAbsMaskI));
    const __m512d vlo0 = _mm512_max_pd(vZero, _mm512_sub_pd(vav0, ve0)), vhi0 = _mm512_add_pd(vav0, ve0);
    const __m512d vlo1 = _mm512_max_pd(vZero, _mm512_sub_pd(vav1, ve1)), vhi1 = _mm512_add_pd(vav1, ve1);
    const __m512d vlo2 = _mm512_max_pd(vZero, _mm512_sub_pd(vav2, ve2)), vhi2 = _mm512_add_pd(vav2, ve2);

    const __m512d vloSum = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(vlo0, vlo0), _mm512_mul_pd(vlo1, vlo1)), _mm512_mul_pd(vlo2, vlo2));
    const __m512d vhiSum = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(vhi0, vhi0), _mm512_mul_pd(vhi1, vhi1)), _mm512_mul_pd(vhi2, vhi2));
    const __m512d vmidSum = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(vv0, vv0), _mm512_mul_pd(vv1, vv1)), _mm512_mul_pd(vv2, vv2));

    const __m512d vsumErr = _mm512_add_pd(_mm512_mul_pd(vE10, vhiSum), vE300);
    const __m512d vdLo = _mm512_max_pd(vZero, _mm512_sub_pd(vloSum, vsumErr));
    const __m512d vdHi = _mm512_add_pd(vhiSum, vsumErr);

    const __mmask8 finMask = _mm512_cmp_pd_mask(vdHi, vBig, _CMP_LE_OQ) &
                             _mm512_cmp_pd_mask(vm0, vBig, _CMP_LE_OQ) &
                             _mm512_cmp_pd_mask(vm1, vBig, _CMP_LE_OQ) &
                             _mm512_cmp_pd_mask(vm2, vBig, _CMP_LE_OQ);
    if ((hasPtsMask & (uint8_t)(~finMask)) != 0) { res.needExact = true; return res; }

    if (res.bestGIdx >= 0) {
      const uint8_t interesting = (uint8_t)((_mm512_cmp_pd_mask(vmidSum, _mm512_set1_pd(res.bestMid), _CMP_LT_OQ) |
                                             _mm512_cmp_pd_mask(vdLo, _mm512_set1_pd(res.secondLo), _CMP_LT_OQ)) & hasPtsMask);
      if (!interesting) continue;
    }

    alignas(64) double aMid[8], aLo[8], aHi[8];
    _mm512_store_pd(aMid, vmidSum);
    _mm512_store_pd(aLo, vdLo);
    _mm512_store_pd(aHi, vdHi);
    uint8_t m = activeMask;
    while (m) {
      const int lane = __builtin_ctz((unsigned)m);
      m &= (uint8_t)(m - 1);
      const bool hp = (hasPtsMask & (1u << lane)) != 0;
      const double dMid = hp ? aMid[lane] : BIG;
      const double dLo = hp ? aLo[lane] : BIG;
      const double dHi = hp ? aHi[lane] : BIG;
      if (res.bestGIdx < 0 || dMid < res.bestMid) {
        if (res.bestGIdx >= 0 && res.bestLo < res.secondLo) res.secondLo = res.bestLo;
        res.bestGIdx = (int)(g + (size_t)lane);
        res.bestMid = dMid;
        res.bestLo = dLo;
        res.bestHi = dHi;
      } else if (dLo < res.secondLo) {
        res.secondLo = dLo;
      }
    }
  }
  return res;
}
#endif

inline PairScanResult scanPairStatsRow(const PairStatsSoA& soa, size_t pIdx, size_t nG,
                                       const uint8_t* usedGt, const RigidCandParams& C) noexcept {
  const size_t rowOff = pIdx * soa.stride;
#if !defined(__CUDACC__)
  const int lvl = activeSimdLevel();
#if OF3PERM_X86_RUNTIME_AVX512 || defined(__AVX512F__)
  if (lvl >= 2 && nG >= 4) {
    return scanPairStatsRowAvx512(soa, rowOff, nG, usedGt, C);
  }
#endif
#if OF3PERM_X86_RUNTIME_AVX2 || defined(__AVX2__)
  if (lvl >= 1 && nG >= 4) {
    return scanPairStatsRowAvx2(soa, rowOff, nG, usedGt, C);
  }
#endif
#endif
  return scanPairStatsRowScalar(soa, rowOff, nG, usedGt, C);
}

struct NamedSlot {
  std::string_view name;
  int order;
  int slot;
};

inline void sortUniqueKeepLast(std::vector<NamedSlot>& v) {
  if (v.size() <= 1) return;
  std::sort(v.begin(), v.end(), [](const NamedSlot& a, const NamedSlot& b) {
    return a.name != b.name ? a.name < b.name : a.order < b.order;
  });
  size_t out = 0;
  for (size_t i = 0; i < v.size(); ++i) {
    if (i + 1 < v.size() && v[i + 1].name == v[i].name) continue;
    v[out++] = v[i];
  }
  v.resize(out);
}

struct BaseEntry {
  std::string_view name;
  size_t origPos;
  int pdIdx;
  int gtSlot;
};

}  // namespace detail

// each token's entity, an entity split where its copies are tokenised differently (a residue atomised for its bond to a
// ligand in some copies alone): only copies that match token for token can be swapped
OF3PERM_API std::vector<int> swappableEntities(const PermInput& P) {
  int numKinds = 0;
  return detail::swappableEntitiesImpl(P, numKinds);
}

// The permuted truth for a prediction over tokens `keep` (indices into the whole entry, ascending) with positions
// `xp` in the crop's dense layout: xtOut/gmOut in that layout. `report` (optional) gets the chain matching;
// `spatial`: the crop was a spatial one.
OF3PERM_API void permuteTruth(const PermInput& P, const std::vector<int>& keep, const std::vector<double>& xp,
                              std::vector<double>& xtOut, std::vector<double>& gmOut, std::string* report = nullptr,
                              bool spatial = false) {
  const int m = (int)keep.size(), D = P.dense;
  if (m == 0 || P.n <= 0) {
    const size_t outSlots = (m > 0 && D > 0) ? (size_t)m * (size_t)D : 0;
    xtOut.assign(outSlots * 3, 0);
    gmOut.assign(outSlots, 0);
    if (report) *report = "";
    return;
  }
  if (D < 0) throw std::invalid_argument("of3::permuteTruth: negative dense slot count");
  if (P.asym.size() < (size_t)P.n || P.ligand.size() < (size_t)P.n || P.centre.size() < (size_t)P.n) {
    throw std::invalid_argument("of3::permuteTruth: PermInput per-token vector shorter than P.n");
  }
  for (int t : keep) {
    if (t < 0 || t >= P.n) throw std::out_of_range("of3::permuteTruth: keep token index out of range");
  }
  if (D > 0) {
    if ((size_t)P.n > SIZE_MAX / (size_t)D || (size_t)m > SIZE_MAX / (size_t)D) {
      throw std::invalid_argument("of3::permuteTruth: slot count overflows size_t");
    }
    const size_t totalSlots = (size_t)P.n * (size_t)D;
    const size_t cropSlots = (size_t)m * (size_t)D;
    if (P.name.size() < totalSlots || P.gm.size() < totalSlots ||
        P.xt.size() / 3 < totalSlots || xp.size() / 3 < cropSlots) {
      throw std::invalid_argument("of3::permuteTruth: atom buffer shorter than required slot count");
    }
  }

  int numKinds = 0;
  std::vector<detail::CopySlice> slices;
  std::vector<int> sliceOrder;
  bool identityOrder = true;
  const std::vector<int> ent = detail::swappableEntitiesImpl(P, numKinds, &slices, &sliceOrder, &identityOrder);
  auto sliceTok = [&](int i) { return identityOrder ? i : sliceOrder[(size_t)i]; };

  // Active entities in crop + dense molTok spans for O(1) cropPos checks.
  std::vector<char> inPdEnt((size_t)numKinds + 1, 0);
  std::vector<int> entMinMt((size_t)numKinds + 1, std::numeric_limits<int>::max());
  std::vector<int> entMaxMt((size_t)numKinds + 1, std::numeric_limits<int>::min());
  for (int t : keep) {
    const int e = ent[(size_t)t];
    inPdEnt[(size_t)e] = 1;
    const int mt = P.molTok[(size_t)t];
    if (mt < entMinMt[(size_t)e]) entMinMt[(size_t)e] = mt;
    if (mt > entMaxMt[(size_t)e]) entMaxMt[(size_t)e] = mt;
  }

  std::vector<size_t> entSpan((size_t)numKinds + 1, 0);
  std::vector<size_t> cropPosOff((size_t)numKinds + 1, 0);
  bool useDenseCropPos = true;
  size_t totalCropPosSpan = 0;
  for (int e = 1; e <= numKinds; ++e) {
    if (!inPdEnt[(size_t)e]) continue;
    const int64_t sp = (int64_t)entMaxMt[(size_t)e] - (int64_t)entMinMt[(size_t)e] + 1;
    if (sp <= 0 || sp > 65536 || totalCropPosSpan + (size_t)sp > 131072) {
      useDenseCropPos = false;
      break;
    }
    entSpan[(size_t)e] = (size_t)sp;
    cropPosOff[(size_t)e] = totalCropPosSpan;
    totalCropPosSpan += (size_t)sp;
  }

  std::vector<uint8_t> cropPosDense;
  detail::PairSet cropPosSet, cropMol;
  if (useDenseCropPos) {
    cropPosDense.assign(totalCropPosSpan, 0);
    for (int t : keep) {
      const int e = ent[(size_t)t];
      cropPosDense[cropPosOff[(size_t)e] + (size_t)(P.molTok[(size_t)t] - entMinMt[(size_t)e])] = 1;
    }
  } else {
    cropPosSet.init((size_t)m);
    for (int t : keep) cropPosSet.insert(ent[(size_t)t], P.molTok[(size_t)t]);
  }
  if (spatial) {
    cropMol.init((size_t)m);
    for (int t : keep) cropMol.insert(ent[(size_t)t], P.sym[(size_t)t]);
  }
  auto inCropPos = [&](int e, int mt) {
    if (useDenseCropPos) {
      if (mt < entMinMt[(size_t)e] || mt > entMaxMt[(size_t)e]) return false;
      return cropPosDense[cropPosOff[(size_t)e] + (size_t)(mt - entMinMt[(size_t)e])] != 0;
    }
    return cropPosSet.contains(e, mt);
  };

  auto hasCentre = [&](int t) {
    return (size_t)t < P.centre.size() && P.centre[(size_t)t] >= 0 && D > 0 && P.centre[(size_t)t] / D == t;
  };
  using Point = std::array<double, 3>;
  std::vector<char> hasPdCentre((size_t)m, 0);
  std::vector<Point> pdCentre((size_t)m);
  const size_t xpPoints = xp.size() / 3;
  for (int k = 0; k < m; ++k) {
    const int tk = keep[(size_t)k];
    if (hasCentre(tk)) {
      const size_t a = (size_t)k * (size_t)D + (size_t)(P.centre[(size_t)tk] % D);
      if (a < xpPoints) {
        hasPdCentre[(size_t)k] = 1;
        pdCentre[(size_t)k] = Point{xp[3 * a], xp[3 * a + 1], xp[3 * a + 2]};
      }
    }
  }

  // ---- single slice-wise pass: inTruth, centres, resolved counts, anchor selection (slices of each kind are sorted by sym)
  const size_t xtPoints = P.xt.size() / 3;
  std::vector<uint8_t> tokFlags((size_t)P.n, 0);  // bit 0: inTruth, bit 1: hasGtCentre, bit 2: resolved
  std::vector<char> isLigandEnt((size_t)numKinds + 1, 1);
  std::vector<int> entCopies((size_t)numKinds + 1, 0);
  std::vector<int> entBestSym((size_t)numKinds + 1, -1);
  std::vector<int> entBestRes((size_t)numKinds + 1, -1);
  std::vector<int> entBestSlice((size_t)numKinds + 1, -1);
  std::vector<int> entSliceCount((size_t)numKinds + 1, 0);
  std::vector<int> sliceInTruth((size_t)slices.size(), 0);
  std::vector<int> sliceResCount((size_t)slices.size(), 0);

  for (size_t c = 0; c < slices.size(); ++c) {
    const auto& sl = slices[c];
    const int e = sl.kind;
    if (!inPdEnt[(size_t)e]) continue;
    // Check ligand flag across all tokens of active entity e (even outside inTruth, matching ref_of3).
    if (isLigandEnt[(size_t)e]) {
      for (int i = sl.lo; i < sl.hi; ++i) {
        if (!P.ligand[(size_t)sliceTok(i)]) { isLigandEnt[(size_t)e] = 0; break; }
      }
    }
    if (spatial && !cropMol.contains(e, sl.sym)) continue;
    int cntInT = 0, cntRes = 0;
    for (int i = sl.lo; i < sl.hi; ++i) {
      const int t = sliceTok(i);
      if (!inCropPos(e, P.molTok[(size_t)t])) continue;
      ++cntInT;
      uint8_t fl = 1;
      if (hasCentre(t)) {
        const size_t a = (size_t)P.centre[(size_t)t];
        if (a < P.gm.size() && a < xtPoints) {
          fl |= 2;
          if (P.gm[a] > 0) { fl |= 4; ++cntRes; }
        }
      }
      tokFlags[(size_t)t] = fl;
    }
    if (cntInT > 0) {
      sliceInTruth[c] = cntInT;
      sliceResCount[c] = cntRes;
      ++entSliceCount[(size_t)e];
      if (cntRes > 0) {
        ++entCopies[(size_t)e];
        if (cntRes > entBestRes[(size_t)e]) {
          entBestRes[(size_t)e] = cntRes;
          entBestSym[(size_t)e] = sl.sym;
          entBestSlice[(size_t)e] = (int)c;
        }
      }
    }
  }

  bool polymers = false, ligands = false;
  for (int e = 1; e <= numKinds; ++e) {
    if (entCopies[(size_t)e] > 0) (isLigandEnt[(size_t)e] ? ligands : polymers) = true;
  }

  struct Cand { int ent = -1, sym = -1, resolved = -1, slice = -1; };
  auto leastAmbiguous = [&](bool wantLig) {
    std::vector<std::pair<int, int>> countEnt;
    for (int e = 1; e <= numKinds; ++e) {
      if (entCopies[(size_t)e] > 0 && (isLigandEnt[(size_t)e] != 0) == wantLig) countEnt.push_back({entCopies[(size_t)e], e});
    }
    std::sort(countEnt.begin(), countEnt.end());
    Cand best;
    bool have = false;
    for (size_t i = 0; i < countEnt.size();) {
      const int cnt = countEnt[i].first;
      size_t j = i;
      Cand c;
      while (j < countEnt.size() && countEnt[j].first == cnt) {
        const int e = countEnt[j].second;
        if (entBestRes[(size_t)e] > c.resolved) c = {e, entBestSym[(size_t)e], entBestRes[(size_t)e], entBestSlice[(size_t)e]};
        ++j;
      }
      if (c.resolved > 3) return c;
      if (!have) { best = c; have = true; }
      i = j;
    }
    return best;
  };
  Cand anchor;
  if (polymers) anchor = leastAmbiguous(false);
  if (!polymers || anchor.resolved < 3) {
    if (ligands) { Cand l = leastAmbiguous(true); if (l.resolved > 3 || !polymers) anchor = l; }
  }

  // ---- candidate alignments: anchor slice's resolved centres onto each predicted copy of anchor.ent
  std::vector<double> fitAx, fitAy, fitAz, fitBx, fitBy, fitBz;
  std::vector<Rigid> cands;
  if (anchor.ent > 0 && anchor.slice >= 0) {
    std::vector<std::pair<int, int>> anchorPd;
    for (int k = 0; k < m; ++k) if (ent[(size_t)keep[(size_t)k]] == anchor.ent) anchorPd.push_back({P.sym[(size_t)keep[(size_t)k]], k});
    if (!anchorPd.empty()) {
      if (!std::is_sorted(anchorPd.begin(), anchorPd.end())) std::sort(anchorPd.begin(), anchorPd.end());
      const auto& asl = slices[(size_t)anchor.slice];
      const int ae = anchor.ent;
      const bool denseAnc = useDenseCropPos && entSpan[(size_t)ae] > 0;
      std::vector<int> ancGtDense;
      detail::IntMap<int> ancGtMap;
      if (denseAnc) {
        ancGtDense.assign(entSpan[(size_t)ae], -1);
        for (int i = asl.lo; i < asl.hi; ++i) {
          const int t = sliceTok(i);
          const int mt = P.molTok[(size_t)t];
          if (mt >= entMinMt[(size_t)ae] && mt <= entMaxMt[(size_t)ae]) {
            ancGtDense[(size_t)(mt - entMinMt[(size_t)ae])] = t;
          }
        }
      } else {
        ancGtMap.init((size_t)(asl.hi - asl.lo));
        for (int i = asl.lo; i < asl.hi; ++i) {
          const int t = sliceTok(i);
          ancGtMap.set(P.molTok[(size_t)t], t);
        }
      }
      fitAx.reserve((size_t)m); fitAy.reserve((size_t)m); fitAz.reserve((size_t)m);
      fitBx.reserve((size_t)m); fitBy.reserve((size_t)m); fitBz.reserve((size_t)m);
      for (size_t i = 0; i < anchorPd.size();) {
        const int s = anchorPd[i].first;
        size_t j = i;
        fitAx.clear(); fitAy.clear(); fitAz.clear();
        fitBx.clear(); fitBy.clear(); fitBz.clear();
        bool anyPair = false;
        while (j < anchorPd.size() && anchorPd[j].first == s) {
          const int k = anchorPd[j].second;
          const int mt = P.molTok[(size_t)keep[(size_t)k]];
          int gtT = -1;
          if (denseAnc) {
            if (mt >= entMinMt[(size_t)ae] && mt <= entMaxMt[(size_t)ae]) gtT = ancGtDense[(size_t)(mt - entMinMt[(size_t)ae])];
          } else {
            if (const int* p = ancGtMap.find(mt)) gtT = *p;
          }
          if (gtT >= 0 && (tokFlags[(size_t)gtT] & 2) && hasPdCentre[(size_t)k]) {
            anyPair = true;
            if (tokFlags[(size_t)gtT] & 4) {
              const size_t a = (size_t)P.centre[(size_t)gtT];
              fitAx.push_back(P.xt[3 * a]); fitAy.push_back(P.xt[3 * a + 1]); fitAz.push_back(P.xt[3 * a + 2]);
              fitBx.push_back(pdCentre[(size_t)k][0]); fitBy.push_back(pdCentre[(size_t)k][1]); fitBz.push_back(pdCentre[(size_t)k][2]);
            }
          }
          ++j;
        }
        if (anyPair) {
          Rigid r;
          detail::weightedAlignUnit(fitAx.data(), fitAy.data(), fitAz.data(),
                                    fitBx.data(), fitBy.data(), fitBz.data(), fitAx.size(), r.R, r.t);
          cands.push_back(r);
        }
        i = j;
      }
    }
  }
  if (cands.empty()) cands.push_back(Rigid{});

  // ---- group active slices and crop tokens by entity
  std::vector<int> entToDataIdx((size_t)numKinds + 1, -1);
  struct EntSymIdx { int e, s, idx; };
  auto entSymLess = [](const EntSymIdx& x, const EntSymIdx& y) {
    if (x.e != y.e) return x.e < y.e;
    if (x.s != y.s) return x.s < y.s;
    return x.idx < y.idx;
  };
  std::vector<EntSymIdx> pdEntToks((size_t)m);
  for (int k = 0; k < m; ++k) pdEntToks[(size_t)k] = {ent[(size_t)keep[(size_t)k]], P.sym[(size_t)keep[(size_t)k]], k};
  if (!std::is_sorted(pdEntToks.begin(), pdEntToks.end(), entSymLess)) {
    std::sort(pdEntToks.begin(), pdEntToks.end(), entSymLess);
  }

  std::vector<std::vector<int>> entSlices((size_t)numKinds + 1);
  for (int e = 1; e <= numKinds; ++e) if (entSliceCount[(size_t)e] > 0) entSlices[(size_t)e].reserve((size_t)entSliceCount[(size_t)e]);
  for (size_t c = 0; c < slices.size(); ++c) {
    if (sliceInTruth[c] > 0) entSlices[(size_t)slices[c].kind].push_back((int)c);
  }

  struct GtCopy {
    int sym;
    int sliceIdx;
  };
  struct PdCopy {
    int sym = 0;
    size_t nDense = 0;
    bool isContig = false;
    std::vector<int> localMt;             // [+16 zeroed tail] populated when ed.useDense
    std::vector<double> px, py, pz;       // [+16 zeroed tail] populated when ed.useDense
    std::vector<double> pax, pay, paz;    // [+16 zeroed tail] fabs(px/py/pz)
    std::vector<int> uniqueMolToks;       // populated when !ed.useDense
    detail::IntMap<Point> pdAt;           // populated when !ed.useDense
  };
  struct EntityMatchData {
    int entId = 0;
    bool useDense = false;
    bool dupGtMolTok = false;
    int minMt = 0;
    size_t span = 0;
    std::vector<GtCopy> gtCopies;
    std::vector<int> gtTokAt;             // [nG * span], token index for inTruth tokens (-1 none)
    std::vector<PdCopy> pdCopies;
    std::vector<int> order;
    bool hasPairStats = false;
    detail::PairStatsSoA pairStatsSoA;    // SoA [nP * (nG + 16)]
  };

  std::vector<EntityMatchData> entData;
  size_t pi = 0, totalPairs = 0, maxGtCopies = 0;
  std::vector<int> resCountDense;
  std::vector<uint32_t> pdSeenGen;
  std::vector<int> pdSeenPos;
  uint32_t curPdGen = 0;

  for (int e = 1; e <= numKinds; ++e) {
    if (!inPdEnt[(size_t)e]) continue;
    EntityMatchData ed;
    ed.entId = e;
    const auto& slList = entSlices[(size_t)e];
    const size_t nG = slList.size();
    ed.gtCopies.reserve(nG);

    const bool canDense = useDenseCropPos && entSpan[(size_t)e] > 0 && entSpan[(size_t)e] <= 8192 &&
                          (nG == 0 || nG * entSpan[(size_t)e] <= 262144);
    ed.useDense = canDense;
    ed.minMt = entMinMt[(size_t)e];
    ed.span = entSpan[(size_t)e];

    if (canDense) {
      ed.gtTokAt.assign(nG * ed.span, -1);
      resCountDense.assign(ed.span, 0);
      for (size_t gIdx = 0; gIdx < nG; ++gIdx) {
        const int c = slList[gIdx];
        const auto& sl = slices[(size_t)c];
        int* gtRow = ed.gtTokAt.data() + gIdx * ed.span;
        for (int i = sl.lo; i < sl.hi; ++i) {
          const int t = sliceTok(i);
          const uint8_t fl = tokFlags[(size_t)t];
          if (!(fl & 1)) continue;
          const int lmt = P.molTok[(size_t)t] - ed.minMt;
          if (gtRow[(size_t)lmt] >= 0) ed.dupGtMolTok = true;
          gtRow[(size_t)lmt] = t;
          if (fl & 4) ++resCountDense[(size_t)lmt];
        }
        ed.gtCopies.push_back({sl.sym, c});
      }
      if (pdSeenGen.size() < ed.span) {
        pdSeenGen.assign(ed.span, 0);
        pdSeenPos.assign(ed.span, -1);
        curPdGen = 0;
      }
      while (pi < pdEntToks.size() && pdEntToks[pi].e == e) {
        const int ps = pdEntToks[pi].s;
        const size_t pStart = pi;
        while (pi < pdEntToks.size() && pdEntToks[pi].e == e && pdEntToks[pi].s == ps) ++pi;
        PdCopy pc;
        pc.sym = ps;
        const size_t cap = (pi - pStart) + 16;
        pc.localMt.reserve(cap);
        pc.px.reserve(cap); pc.py.reserve(cap); pc.pz.reserve(cap);
        pc.pax.reserve(cap); pc.pay.reserve(cap); pc.paz.reserve(cap);
        if (++curPdGen == 0) { std::fill(pdSeenGen.begin(), pdSeenGen.end(), 0); curPdGen = 1; }
        for (size_t u = pStart; u < pi; ++u) {
          const int k = pdEntToks[u].idx;
          if (!hasPdCentre[(size_t)k]) continue;
          const int lmt = P.molTok[(size_t)keep[(size_t)k]] - ed.minMt;
          const Point& pt = pdCentre[(size_t)k];
          if (pdSeenGen[(size_t)lmt] == curPdGen) {
            const size_t pos = (size_t)pdSeenPos[(size_t)lmt];
            pc.px[pos] = pt[0]; pc.py[pos] = pt[1]; pc.pz[pos] = pt[2];
            pc.pax[pos] = std::fabs(pt[0]); pc.pay[pos] = std::fabs(pt[1]); pc.paz[pos] = std::fabs(pt[2]);
          } else {
            pdSeenGen[(size_t)lmt] = curPdGen;
            pdSeenPos[(size_t)lmt] = (int)pc.localMt.size();
            pc.localMt.push_back(lmt);
            pc.px.push_back(pt[0]); pc.py.push_back(pt[1]); pc.pz.push_back(pt[2]);
            pc.pax.push_back(std::fabs(pt[0])); pc.pay.push_back(std::fabs(pt[1])); pc.paz.push_back(std::fabs(pt[2]));
          }
        }
        pc.nDense = pc.localMt.size();
        bool contig = (pc.nDense > 0);
        for (size_t i = 1; i < pc.nDense; ++i) {
          if (pc.localMt[i] != pc.localMt[i - 1] + 1) { contig = false; break; }
        }
        pc.isContig = contig;
        // +16 zeroed tail padding for ASan-safe SIMD loads.
        pc.localMt.resize(pc.nDense + 16, 0);
        pc.px.resize(pc.nDense + 16, 0.0); pc.py.resize(pc.nDense + 16, 0.0); pc.pz.resize(pc.nDense + 16, 0.0);
        pc.pax.resize(pc.nDense + 16, 0.0); pc.pay.resize(pc.nDense + 16, 0.0); pc.paz.resize(pc.nDense + 16, 0.0);
        ed.pdCopies.push_back(std::move(pc));
      }
      std::vector<std::pair<int, int>> ord(ed.pdCopies.size());
      for (size_t pIdx = 0; pIdx < ed.pdCopies.size(); ++pIdx) {
        int r = 0;
        const auto& pc = ed.pdCopies[pIdx];
        for (size_t i = 0; i < pc.nDense; ++i) r += resCountDense[(size_t)pc.localMt[i]];
        ord[pIdx] = {r, (int)pIdx};
      }
      std::stable_sort(ord.begin(), ord.end(), [](const auto& x, const auto& y) { return x.first > y.first; });
      ed.order.resize(ord.size());
      for (size_t i = 0; i < ord.size(); ++i) ed.order[i] = ord[i].second;
    } else {
      size_t totalRes = 0;
      for (size_t gIdx = 0; gIdx < nG; ++gIdx) {
        const int c = slList[gIdx];
        totalRes += (size_t)sliceResCount[(size_t)c];
        ed.gtCopies.push_back({slices[(size_t)c].sym, c});
      }
      detail::IntMap<int> resCountByMolTok;
      resCountByMolTok.init(totalRes);
      for (size_t gIdx = 0; gIdx < nG; ++gIdx) {
        const auto& sl = slices[(size_t)slList[gIdx]];
        for (int i = sl.lo; i < sl.hi; ++i) {
          const int t = sliceTok(i);
          if (tokFlags[(size_t)t] & 4) {
            const int mt = P.molTok[(size_t)t];
            if (const int* prev = resCountByMolTok.find(mt)) resCountByMolTok.set(mt, *prev + 1);
            else resCountByMolTok.set(mt, 1);
          }
        }
      }
      while (pi < pdEntToks.size() && pdEntToks[pi].e == e) {
        const int ps = pdEntToks[pi].s;
        const size_t pStart = pi;
        while (pi < pdEntToks.size() && pdEntToks[pi].e == e && pdEntToks[pi].s == ps) ++pi;
        PdCopy pc;
        pc.sym = ps;
        pc.pdAt.init(pi - pStart);
        for (size_t u = pStart; u < pi; ++u) {
          const int k = pdEntToks[u].idx;
          if (hasPdCentre[(size_t)k]) {
            const int mt = P.molTok[(size_t)keep[(size_t)k]];
            if (!pc.pdAt.find(mt)) pc.uniqueMolToks.push_back(mt);
            pc.pdAt.set(mt, pdCentre[(size_t)k]);
          }
        }
        ed.pdCopies.push_back(std::move(pc));
      }
      std::vector<std::pair<int, int>> ord(ed.pdCopies.size());
      for (size_t pIdx = 0; pIdx < ed.pdCopies.size(); ++pIdx) {
        int r = 0;
        for (int mt : ed.pdCopies[pIdx].uniqueMolToks) {
          if (const int* c = resCountByMolTok.find(mt)) r += *c;
        }
        ord[pIdx] = {r, (int)pIdx};
      }
      std::stable_sort(ord.begin(), ord.end(), [](const auto& x, const auto& y) { return x.first > y.first; });
      ed.order.resize(ord.size());
      for (size_t i = 0; i < ord.size(); ++i) ed.order[i] = ord[i].second;
    }

    const size_t nP = ed.pdCopies.size();
    // Precompute affine pair sums (pc, pcAbs, gtSum, gtAbs, cnt) into SoA PairStats for SIMD certified matching.
    if (nP * nG > 0 && nP * nG <= 4096) {
      ed.hasPairStats = true;
      ed.pairStatsSoA.init(nP, nG);
      if (ed.useDense && !ed.dupGtMolTok) {
        // Gather each GT copy's resolved centres once into L1-resident padded SoA arrays, then score all PD copies against it.
        const size_t padSpan = ed.span + 16;
        std::vector<uint8_t> gtHasRes(padSpan, 0);
        std::vector<double> gtRx(padSpan, 0.0), gtRy(padSpan, 0.0), gtRz(padSpan, 0.0);
        std::vector<double> gtAx(padSpan, 0.0), gtAy(padSpan, 0.0), gtAz(padSpan, 0.0);
        for (size_t gIdx = 0; gIdx < nG; ++gIdx) {
          const auto& sl = slices[(size_t)ed.gtCopies[gIdx].sliceIdx];
          for (int i = sl.lo; i < sl.hi; ++i) {
            const int t = sliceTok(i);
            if (!(tokFlags[(size_t)t] & 4)) continue;
            const size_t lmt = (size_t)(P.molTok[(size_t)t] - ed.minMt);
            const size_t a = (size_t)P.centre[(size_t)t];
            const double gx = P.xt[3 * a + 0], gy = P.xt[3 * a + 1], gz = P.xt[3 * a + 2];
            gtHasRes[lmt] = 0xFFu;
            gtRx[lmt] = gx; gtRy[lmt] = gy; gtRz[lmt] = gz;
            gtAx[lmt] = std::fabs(gx); gtAy[lmt] = std::fabs(gy); gtAz[lmt] = std::fabs(gz);
          }
          const uint8_t* hasPtr = gtHasRes.data();
          const double *gxPtr = gtRx.data(), *gyPtr = gtRy.data(), *gzPtr = gtRz.data();
          const double *gaxPtr = gtAx.data(), *gayPtr = gtAy.data(), *gazPtr = gtAz.data();
          for (size_t pIdx = 0; pIdx < nP; ++pIdx) {
            const auto& pc = ed.pdCopies[pIdx];
            const detail::PairAccum acc = detail::accumPairDense(
                pc.localMt.data(), pc.isContig,
                pc.px.data(), pc.py.data(), pc.pz.data(),
                pc.pax.data(), pc.pay.data(), pc.paz.data(),
                pc.nDense, hasPtr, gxPtr, gyPtr, gzPtr, gaxPtr, gayPtr, gazPtr);
            ed.pairStatsSoA.setFinalized(pIdx, gIdx, acc.pc, acc.pcAbs, acc.gtSum, acc.gtAbs, acc.cnt);
          }
          for (int i = sl.lo; i < sl.hi; ++i) {
            const int t = sliceTok(i);
            if (tokFlags[(size_t)t] & 4) gtHasRes[(size_t)(P.molTok[(size_t)t] - ed.minMt)] = 0;
          }
        }
      } else if (ed.useDense) {
        std::vector<int> pdIdxByMt(ed.span, -1);
        for (size_t pIdx = 0; pIdx < nP; ++pIdx) {
          const auto& pc = ed.pdCopies[pIdx];
          for (size_t i = 0; i < pc.nDense; ++i) pdIdxByMt[(size_t)pc.localMt[i]] = (int)i;
          for (size_t gIdx = 0; gIdx < nG; ++gIdx) {
            const auto& sl = slices[(size_t)ed.gtCopies[gIdx].sliceIdx];
            double pv[3] = {0, 0, 0}, pvAbs[3] = {0, 0, 0}, gtSum[3] = {0, 0, 0}, gtAbs[3] = {0, 0, 0}, cnt = 0;
            for (int i = sl.lo; i < sl.hi; ++i) {
              const int t = sliceTok(i);
              if (!(tokFlags[(size_t)t] & 4)) continue;
              const int idx = pdIdxByMt[(size_t)(P.molTok[(size_t)t] - ed.minMt)];
              if (idx < 0) continue;
              const size_t ui = (size_t)idx;
              const size_t a = (size_t)P.centre[(size_t)t];
              const double gx = P.xt[3 * a], gy = P.xt[3 * a + 1], gz = P.xt[3 * a + 2];
              pv[0] += pc.px[ui]; pv[1] += pc.py[ui]; pv[2] += pc.pz[ui];
              pvAbs[0] += pc.pax[ui]; pvAbs[1] += pc.pay[ui]; pvAbs[2] += pc.paz[ui];
              gtSum[0] += gx; gtSum[1] += gy; gtSum[2] += gz;
              gtAbs[0] += std::fabs(gx); gtAbs[1] += std::fabs(gy); gtAbs[2] += std::fabs(gz);
              cnt += 1.0;
            }
            ed.pairStatsSoA.setFinalized(pIdx, gIdx, pv, pvAbs, gtSum, gtAbs, cnt);
          }
          for (size_t i = 0; i < pc.nDense; ++i) pdIdxByMt[(size_t)pc.localMt[i]] = -1;
        }
      } else {
        for (size_t pIdx = 0; pIdx < nP; ++pIdx) {
          const auto& pdAt = ed.pdCopies[pIdx].pdAt;
          for (size_t gIdx = 0; gIdx < nG; ++gIdx) {
            const auto& sl = slices[(size_t)ed.gtCopies[gIdx].sliceIdx];
            double pv[3] = {0, 0, 0}, pvAbs[3] = {0, 0, 0}, gtSum[3] = {0, 0, 0}, gtAbs[3] = {0, 0, 0}, cnt = 0;
            for (int i = sl.lo; i < sl.hi; ++i) {
              const int t = sliceTok(i);
              if (!(tokFlags[(size_t)t] & 4)) continue;
              const Point* p = pdAt.find(P.molTok[(size_t)t]);
              if (!p) continue;
              const size_t a = (size_t)P.centre[(size_t)t];
              const double gx = P.xt[3 * a], gy = P.xt[3 * a + 1], gz = P.xt[3 * a + 2];
              pv[0] += (*p)[0]; pv[1] += (*p)[1]; pv[2] += (*p)[2];
              pvAbs[0] += std::fabs((*p)[0]); pvAbs[1] += std::fabs((*p)[1]); pvAbs[2] += std::fabs((*p)[2]);
              gtSum[0] += gx; gtSum[1] += gy; gtSum[2] += gz;
              gtAbs[0] += std::fabs(gx); gtAbs[1] += std::fabs(gy); gtAbs[2] += std::fabs(gz);
              cnt += 1.0;
            }
            ed.pairStatsSoA.setFinalized(pIdx, gIdx, pv, pvAbs, gtSum, gtAbs, cnt);
          }
        }
      }
    }

    totalPairs += nP;
    maxGtCopies = std::max(maxGtCopies, nG);
    entToDataIdx[(size_t)e] = (int)entData.size();
    entData.push_back(std::move(ed));
  }

  // ---- greedy matching under each candidate with certified affine-linearity bounds and exact fallback
  constexpr double BIG = std::numeric_limits<double>::max();
  struct MatchEntry { int e, s, gs, gIdx; };
  std::vector<uint8_t> usedGt(maxGtCopies + 16, 0xFFu);
  std::vector<int> pdMapScratch;

  auto exactPairD2 = [&](const Rigid& T, const EntityMatchData& ed, int pIdx, size_t gIdx) -> double {
    const auto& sl = slices[(size_t)ed.gtCopies[gIdx].sliceIdx];
    double gc[3] = {0, 0, 0}, pc[3] = {0, 0, 0}, cnt = 0;
    if (ed.useDense) {
      const auto& pdc = ed.pdCopies[(size_t)pIdx];
      if (pdMapScratch.size() < ed.span) pdMapScratch.assign(ed.span, -1);
      for (size_t i = 0; i < pdc.nDense; ++i) pdMapScratch[(size_t)pdc.localMt[i]] = (int)i;
      for (int i = sl.lo; i < sl.hi; ++i) {
        const int t = sliceTok(i);
        if (!(tokFlags[(size_t)t] & 4)) continue;
        const int idx = pdMapScratch[(size_t)(P.molTok[(size_t)t] - ed.minMt)];
        if (idx < 0) continue;
        const size_t ui = (size_t)idx;
        const size_t a = (size_t)P.centre[(size_t)t];
        const Point g = applyRigid(T, Point{P.xt[3 * a], P.xt[3 * a + 1], P.xt[3 * a + 2]});
        gc[0] += g[0]; gc[1] += g[1]; gc[2] += g[2];
        pc[0] += pdc.px[ui]; pc[1] += pdc.py[ui]; pc[2] += pdc.pz[ui];
        cnt += 1.0;
      }
      for (size_t i = 0; i < pdc.nDense; ++i) pdMapScratch[(size_t)pdc.localMt[i]] = -1;
    } else {
      const auto& pdAt = ed.pdCopies[(size_t)pIdx].pdAt;
      for (int i = sl.lo; i < sl.hi; ++i) {
        const int t = sliceTok(i);
        if (!(tokFlags[(size_t)t] & 4)) continue;
        const Point* p = pdAt.find(P.molTok[(size_t)t]);
        if (!p) continue;
        const size_t a = (size_t)P.centre[(size_t)t];
        const Point g = applyRigid(T, Point{P.xt[3 * a], P.xt[3 * a + 1], P.xt[3 * a + 2]});
        for (int q = 0; q < 3; ++q) { gc[q] += g[q]; pc[q] += (*p)[q]; }
        cnt += 1.0;
      }
    }
    if (cnt > 0) {
      double d2 = 0;
      for (int q = 0; q < 3; ++q) {
        const double v = pc[q] / (cnt + 1e-4) - gc[q] / (cnt + 1e-4);
        d2 += v * v;
      }
      return d2;
    }
    return BIG;
  };

  auto evalCandidateExact = [&](const Rigid& T, MatchEntry* outPerm) -> double {
    std::vector<double> dists;
    dists.reserve(totalPairs);
    size_t permBase = 0;
    for (const auto& ed : entData) {
      const size_t nG = ed.gtCopies.size();
      std::fill(usedGt.begin(), usedGt.begin() + (ptrdiff_t)nG, 0);
      for (int pIdx : ed.order) {
        double bd = BIG;
        int bs = -1, bestGIdx = -1;
        bool first = true;
        for (size_t gIdx = 0; gIdx < nG; ++gIdx) {
          if (usedGt[gIdx]) continue;
          const double d2 = exactPairD2(T, ed, pIdx, gIdx);
          if (first || (std::isfinite(d2) && (!std::isfinite(bd) || d2 < bd))) {
            bd = d2;
            bs = ed.gtCopies[gIdx].sym;
            bestGIdx = (int)gIdx;
            first = false;
          }
        }
        if (bestGIdx >= 0) usedGt[(size_t)bestGIdx] = 0xFFu;
        outPerm[permBase + (size_t)pIdx] = {ed.entId, ed.pdCopies[(size_t)pIdx].sym, bs, bestGIdx};
        dists.push_back(bd);
      }
      permBase += ed.pdCopies.size();
    }
    double maxRes = 0;
    bool anyRes = false;
    for (double v : dists) if (v != BIG && std::isfinite(v)) { maxRes = std::max(maxRes, v); anyRes = true; }
    double sum = 0;
    for (double v : dists) sum += (v == BIG || !std::isfinite(v)) ? (anyRes ? maxRes + 1 : 1) : v;
    return std::sqrt(sum / std::max<size_t>(1, dists.size()));
  };

  struct CandEval {
    double rmsdLo = BIG, rmsdHi = BIG, rmsdMid = BIG;
    bool exact = false;
  };
  std::vector<CandEval> candEvals(cands.size());
  std::vector<MatchEntry> candPerms(cands.size() * totalPairs);
  std::vector<double> dLoBuf, dHiBuf;
  dLoBuf.reserve(totalPairs);
  dHiBuf.reserve(totalPairs);

  for (size_t ci = 0; ci < cands.size(); ++ci) {
    const Rigid& T = cands[ci];
    CandEval& ce = candEvals[ci];
    MatchEntry* curPerm = candPerms.data() + ci * totalPairs;
    if (!detail::rigidFinite(T)) {
      const double r = evalCandidateExact(T, curPerm);
      ce.rmsdLo = ce.rmsdHi = ce.rmsdMid = r;
      ce.exact = true;
      continue;
    }
    const detail::RigidCandParams C = {
        T.R[0][0], T.R[0][1], T.R[0][2], T.t[0],
        T.R[1][0], T.R[1][1], T.R[1][2], T.t[1],
        T.R[2][0], T.R[2][1], T.R[2][2], T.t[2],
        std::fabs(T.R[0][0]), std::fabs(T.R[0][1]), std::fabs(T.R[0][2]), std::fabs(T.t[0]),
        std::fabs(T.R[1][0]), std::fabs(T.R[1][1]), std::fabs(T.R[1][2]), std::fabs(T.t[1]),
        std::fabs(T.R[2][0]), std::fabs(T.R[2][1]), std::fabs(T.R[2][2]), std::fabs(T.t[2]),
    };
    dLoBuf.clear();
    dHiBuf.clear();
    bool candValid = true;
    size_t permBase = 0;

    for (const auto& ed : entData) {
      const size_t nG = ed.gtCopies.size();
      std::fill(usedGt.begin(), usedGt.begin() + (ptrdiff_t)nG, 0);
      std::fill(usedGt.begin() + (ptrdiff_t)nG, usedGt.begin() + (ptrdiff_t)(nG + 16), 0xFFu);
      size_t nUnused = nG;
      if (!ed.hasPairStats) { candValid = false; break; }

      for (int pIdx : ed.order) {
        const detail::PairScanResult sr = (nUnused > 0)
            ? detail::scanPairStatsRow(ed.pairStatsSoA, (size_t)pIdx, nG, usedGt.data(), C)
            : detail::PairScanResult{};

        if (!sr.needExact && nUnused > 0 && sr.bestGIdx >= 0 && sr.bestHi < sr.secondLo) {
          usedGt[(size_t)sr.bestGIdx] = 0xFFu;
          --nUnused;
          curPerm[permBase + (size_t)pIdx] = {ed.entId, ed.pdCopies[(size_t)pIdx].sym, ed.gtCopies[(size_t)sr.bestGIdx].sym,
                                              sr.bestGIdx};
          dLoBuf.push_back(sr.bestLo);
          dHiBuf.push_back(sr.bestHi);
        } else {
          double bd = BIG;
          int bs = -1, bg = -1;
          bool first = true;
          for (size_t gIdx = 0; gIdx < nG; ++gIdx) {
            if (usedGt[gIdx]) continue;
            const double d2 = exactPairD2(T, ed, pIdx, gIdx);
            if (first || (std::isfinite(d2) && (!std::isfinite(bd) || d2 < bd))) {
              bd = d2;
              bs = ed.gtCopies[gIdx].sym;
              bg = (int)gIdx;
              first = false;
            }
          }
          if (bg >= 0) {
            usedGt[(size_t)bg] = 0xFFu;
            --nUnused;
          }
          curPerm[permBase + (size_t)pIdx] = {ed.entId, ed.pdCopies[(size_t)pIdx].sym, bs, bg};
          if (bd != BIG && !std::isfinite(bd)) { candValid = false; break; }
          dLoBuf.push_back(bd);
          dHiBuf.push_back(bd);
        }
      }
      if (!candValid) break;
      permBase += ed.pdCopies.size();
    }

    if (!candValid) {
      const double r = evalCandidateExact(T, curPerm);
      ce.rmsdLo = ce.rmsdHi = ce.rmsdMid = r;
      ce.exact = true;
      continue;
    }

    double maxLo = 0, maxHi = 0;
    bool anyRes = false;
    for (size_t i = 0; i < dLoBuf.size(); ++i) {
      if (dLoBuf[i] != BIG) {
        if (dLoBuf[i] > maxLo) maxLo = dLoBuf[i];
        if (dHiBuf[i] > maxHi) maxHi = dHiBuf[i];
        anyRes = true;
      }
    }
    double sumLo = 0, sumHi = 0;
    for (size_t i = 0; i < dLoBuf.size(); ++i) {
      sumLo += (dLoBuf[i] == BIG) ? (anyRes ? maxLo + 1.0 : 1.0) : dLoBuf[i];
      sumHi += (dHiBuf[i] == BIG) ? (anyRes ? maxHi + 1.0 : 1.0) : dHiBuf[i];
    }
    const double sumEps = (2.0 * (double)dLoBuf.size() + 8.0) * 1.12e-16 * sumHi + 1e-300;
    sumLo = sumLo > sumEps ? (sumLo - sumEps) : 0.0;
    sumHi = sumHi + sumEps;
    const double denom = (double)std::max<size_t>(1, dLoBuf.size());
    const double rLo = std::sqrt(sumLo / denom);
    const double rHi = std::sqrt(sumHi / denom);
    if (!std::isfinite(rHi)) {
      const double r = evalCandidateExact(T, curPerm);
      ce.rmsdLo = ce.rmsdHi = ce.rmsdMid = r;
      ce.exact = true;
    } else {
      const double rEps = 4.0e-16 * rHi;
      ce.rmsdLo = rLo > rEps ? (rLo - rEps) : 0.0;
      ce.rmsdHi = rHi + rEps;
      ce.rmsdMid = 0.5 * (rLo + rHi);
    }
  }

  size_t bestCand = 0;
  for (size_t ci = 1; ci < candEvals.size(); ++ci) {
    if (candEvals[ci].rmsdMid < candEvals[bestCand].rmsdMid) bestCand = ci;
  }
  bool certWinner = std::isfinite(candEvals[bestCand].rmsdHi);
  if (certWinner) {
    for (size_t ci = 0; ci < candEvals.size(); ++ci) {
      if (ci == bestCand) continue;
      if (!std::isfinite(candEvals[ci].rmsdLo) || candEvals[ci].rmsdLo <= candEvals[bestCand].rmsdHi) {
        certWinner = false;
        break;
      }
    }
  }
  if (!certWinner && candEvals.size() > 1) {
    const double cutoffHi = candEvals[bestCand].rmsdHi;
    double exactBestRmsd = BIG;
    bool haveExact = false;
    size_t exactBestIdx = 0;
    for (size_t ci = 0; ci < candEvals.size(); ++ci) {
      if (std::isfinite(cutoffHi) && std::isfinite(candEvals[ci].rmsdLo) && candEvals[ci].rmsdLo > cutoffHi) continue;
      if (!candEvals[ci].exact) {
        const double r = evalCandidateExact(cands[ci], candPerms.data() + ci * totalPairs);
        candEvals[ci].rmsdLo = candEvals[ci].rmsdHi = candEvals[ci].rmsdMid = r;
        candEvals[ci].exact = true;
      }
      if (!haveExact || candEvals[ci].rmsdMid < exactBestRmsd) {
        exactBestRmsd = candEvals[ci].rmsdMid;
        exactBestIdx = ci;
        haveExact = true;
      }
    }
    bestCand = exactBestIdx;
  }
  const MatchEntry* bestPtr = candPerms.data() + bestCand * totalPairs;

  // ---- map crop tokens to matched truth tokens (direct array lookup when dense, Tuple3Map fallback otherwise)
  bool allDenseToGt = true;
  for (size_t i = 0; i < totalPairs; ++i) {
    const auto& me = bestPtr[i];
    const int dIdx = entToDataIdx[(size_t)me.e];
    if (dIdx < 0 || !entData[(size_t)dIdx].useDense || me.gIdx < 0) { allDenseToGt = false; break; }
  }

  std::vector<int> toGt((size_t)m);
  if (allDenseToGt) {
    detail::PairMap<int> bestGIdxMap;
    bestGIdxMap.init(totalPairs);
    for (size_t i = 0; i < totalPairs; ++i) bestGIdxMap.set(bestPtr[i].e, bestPtr[i].s, bestPtr[i].gIdx);
    int lastE = -1, lastS = 0, lastGIdx = -1;
    const EntityMatchData* lastEd = nullptr;
    for (int k = 0; k < m; ++k) {
      const int tk = keep[(size_t)k];
      const int e = ent[(size_t)tk], s = P.sym[(size_t)tk];
      if (e != lastE || s != lastS) {
        const int* gIdxPtr = bestGIdxMap.find(e, s);
        if (!gIdxPtr || *gIdxPtr < 0) throw std::out_of_range("of3::permuteTruth: missing copy permutation");
        lastE = e;
        lastS = s;
        lastGIdx = *gIdxPtr;
        lastEd = &entData[(size_t)entToDataIdx[(size_t)e]];
      }
      const int lmt = P.molTok[(size_t)tk] - lastEd->minMt;
      if (lmt < 0 || (size_t)lmt >= lastEd->span) throw std::out_of_range("of3::permuteTruth: missing matched truth token");
      const int gtT = lastEd->gtTokAt[(size_t)lastGIdx * lastEd->span + (size_t)lmt];
      if (gtT < 0) throw std::out_of_range("of3::permuteTruth: missing matched truth token");
      toGt[(size_t)k] = gtT;
    }
  } else {
    detail::PairMap<int> bestGsMap;
    detail::PairSet wantedEntSym;
    bestGsMap.init(totalPairs);
    wantedEntSym.init(totalPairs);
    for (size_t i = 0; i < totalPairs; ++i) {
      bestGsMap.set(bestPtr[i].e, bestPtr[i].s, bestPtr[i].gs);
      wantedEntSym.insert(bestPtr[i].e, bestPtr[i].gs);
    }
    std::vector<int> matchedTruthToks;
    matchedTruthToks.reserve((size_t)m);
    for (size_t c = 0; c < slices.size(); ++c) {
      if (sliceInTruth[c] == 0) continue;
      if (!wantedEntSym.contains(slices[c].kind, slices[c].sym)) continue;
      for (int i = slices[c].lo; i < slices[c].hi; ++i) {
        const int t = sliceTok(i);
        if (tokFlags[(size_t)t] & 1) matchedTruthToks.push_back(t);
      }
    }
    detail::Tuple3Map gtTok;
    gtTok.init(matchedTruthToks.size());
    for (int t : matchedTruthToks) gtTok.set(ent[(size_t)t], P.sym[(size_t)t], P.molTok[(size_t)t], t);
    for (int k = 0; k < m; ++k) {
      const int tk = keep[(size_t)k];
      const int* gs = bestGsMap.find(ent[(size_t)tk], P.sym[(size_t)tk]);
      if (!gs) throw std::out_of_range("of3::permuteTruth: missing copy permutation");
      toGt[(size_t)k] = gtTok.at(ent[(size_t)tk], *gs, P.molTok[(size_t)tk]);
    }
  }

  Rigid A;
  {
    fitAx.clear(); fitAy.clear(); fitAz.clear();
    fitBx.clear(); fitBy.clear(); fitBz.clear();
    fitAx.reserve((size_t)m); fitAy.reserve((size_t)m); fitAz.reserve((size_t)m);
    fitBx.reserve((size_t)m); fitBy.reserve((size_t)m); fitBz.reserve((size_t)m);
    for (int k = 0; k < m; ++k) {
      const int gtT = toGt[(size_t)k];
      if (hasPdCentre[(size_t)k] && (tokFlags[(size_t)gtT] & 4)) {
        const size_t a = (size_t)P.centre[(size_t)gtT];
        fitAx.push_back(pdCentre[(size_t)k][0]); fitAy.push_back(pdCentre[(size_t)k][1]); fitAz.push_back(pdCentre[(size_t)k][2]);
        fitBx.push_back(P.xt[3 * a]); fitBy.push_back(P.xt[3 * a + 1]); fitBz.push_back(P.xt[3 * a + 2]);
      }
    }
    detail::weightedAlignUnit(fitAx.data(), fitAy.data(), fitAz.data(),
                              fitBx.data(), fitBy.data(), fitBz.data(), fitAx.size(), A.R, A.t);
  }

  // ---- each component's naming: the automorphism nearest the aligned prediction over the resolved atoms
  const size_t outSlots = D > 0 ? (size_t)m * (size_t)D : 0;
  xtOut.assign(outSlots * 3, 0);
  gmOut.assign(outSlots, 0);

  if (D > 0) {
    const auto& chain = P.keyAsym.size() == (size_t)P.n ? P.keyAsym : P.asym;

    // Group crop indices k in 0..m-1 by component (chain[keep[k]], P.ri[keep[k]]).
    bool pdCompSorted = true;
    for (int k = 1; k < m; ++k) {
      const int ta = keep[(size_t)(k - 1)], tb = keep[(size_t)k];
      if (chain[(size_t)tb] < chain[(size_t)ta] ||
          (chain[(size_t)tb] == chain[(size_t)ta] && P.ri[(size_t)tb] < P.ri[(size_t)ta])) {
        pdCompSorted = false;
        break;
      }
    }
    std::vector<int> pdCompOrder;
    if (!pdCompSorted) {
      pdCompOrder.resize((size_t)m);
      for (int k = 0; k < m; ++k) pdCompOrder[(size_t)k] = k;
      std::sort(pdCompOrder.begin(), pdCompOrder.end(), [&](int x, int y) {
        const int tx = keep[(size_t)x], ty = keep[(size_t)y];
        if (chain[(size_t)tx] != chain[(size_t)ty]) return chain[(size_t)tx] < chain[(size_t)ty];
        if (P.ri[(size_t)tx] != P.ri[(size_t)ty]) return P.ri[(size_t)tx] < P.ri[(size_t)ty];
        return x < y;
      });
    }
    auto pdAtOrd = [&](int u) { return pdCompSorted ? u : pdCompOrder[(size_t)u]; };

    // Collect component slices in crop and build flat (chain, ri) -> GT token list index when ranges are compact.
    struct PdComp { int ci, cj, gtChain, gtRi; };
    std::vector<PdComp> comps;
    comps.reserve((size_t)m);
    int minC = std::numeric_limits<int>::max(), maxC = std::numeric_limits<int>::min();
    for (int ci = 0; ci < m;) {
      const int k0 = pdAtOrd(ci);
      const int c0 = chain[(size_t)keep[(size_t)k0]], r0 = P.ri[(size_t)keep[(size_t)k0]];
      int cj = ci + 1;
      while (cj < m && chain[(size_t)keep[(size_t)pdAtOrd(cj)]] == c0 &&
             P.ri[(size_t)keep[(size_t)pdAtOrd(cj)]] == r0) ++cj;
      const int gtTok0 = toGt[(size_t)k0];
      const int gc = chain[(size_t)gtTok0], gr = P.ri[(size_t)gtTok0];
      comps.push_back({ci, cj, gc, gr});
      if (gc < minC) minC = gc;
      if (gc > maxC) maxC = gc;
      ci = cj;
    }

    const size_t nComps = comps.size();
    bool useDenseGtComp = ((int64_t)maxC - (int64_t)minC + 1 > 0) && ((int64_t)maxC - (int64_t)minC + 1 <= 4096);
    std::vector<int> chainToDense, denseMinRi, denseMaxRi, denseRiOff, compIdGrid;
    std::vector<int> gtCompFirst, gtCompLast, gtCompCount, gtCompNext;
    std::vector<int> gtCompOrder;
    detail::PairMap<std::pair<int, int>> gtCompSlices;

    if (useDenseGtComp) {
      const size_t cSpan = (size_t)((int64_t)maxC - (int64_t)minC + 1);
      chainToDense.assign(cSpan, -1);
      int nUsedChains = 0;
      for (const auto& cp : comps) {
        int& u = chainToDense[(size_t)(cp.gtChain - minC)];
        if (u < 0) {
          u = nUsedChains++;
          denseMinRi.push_back(cp.gtRi);
          denseMaxRi.push_back(cp.gtRi);
        } else {
          if (cp.gtRi < denseMinRi[(size_t)u]) denseMinRi[(size_t)u] = cp.gtRi;
          if (cp.gtRi > denseMaxRi[(size_t)u]) denseMaxRi[(size_t)u] = cp.gtRi;
        }
      }
      denseRiOff.resize((size_t)nUsedChains);
      size_t totalGrid = 0;
      for (int u = 0; u < nUsedChains; ++u) {
        const int64_t sp = (int64_t)denseMaxRi[(size_t)u] - (int64_t)denseMinRi[(size_t)u] + 1;
        if (sp <= 0 || sp > 65536 || totalGrid + (size_t)sp > 131072) {
          useDenseGtComp = false;
          break;
        }
        denseRiOff[(size_t)u] = (int)totalGrid;
        totalGrid += (size_t)sp;
      }
      if (useDenseGtComp) {
        compIdGrid.assign(totalGrid, -1);
        int nUniqueGt = 0;
        for (const auto& cp : comps) {
          const int u = chainToDense[(size_t)(cp.gtChain - minC)];
          int& cid = compIdGrid[(size_t)(denseRiOff[(size_t)u] + (cp.gtRi - denseMinRi[(size_t)u]))];
          if (cid < 0) cid = nUniqueGt++;
        }
        gtCompFirst.assign((size_t)nUniqueGt, -1);
        gtCompLast.assign((size_t)nUniqueGt, -1);
        gtCompCount.assign((size_t)nUniqueGt, 0);
        gtCompNext.resize((size_t)P.n);
        const int* chainData = chain.data();
        const int* riData = P.ri.data();
        for (int t = 0; t < P.n; ++t) {
          const int c = chainData[t];
          if (c < minC || c > maxC) continue;
          const int u = chainToDense[(size_t)(c - minC)];
          if (u < 0) continue;
          const int r = riData[t];
          if (r < denseMinRi[(size_t)u] || r > denseMaxRi[(size_t)u]) continue;
          const int cid = compIdGrid[(size_t)(denseRiOff[(size_t)u] + (r - denseMinRi[(size_t)u]))];
          if (cid < 0) continue;
          gtCompNext[(size_t)t] = -1;
          if (gtCompFirst[(size_t)cid] < 0) {
            gtCompFirst[(size_t)cid] = gtCompLast[(size_t)cid] = t;
          } else {
            gtCompNext[(size_t)gtCompLast[(size_t)cid]] = t;
            gtCompLast[(size_t)cid] = t;
          }
          ++gtCompCount[(size_t)cid];
        }
      }
    }

    if (!useDenseGtComp) {
      detail::PairSet wantedGtComps;
      wantedGtComps.init(nComps);
      for (const auto& cp : comps) wantedGtComps.insert(cp.gtChain, cp.gtRi);
      gtCompOrder.reserve((size_t)m * 2);
      bool gtCompSorted = true;
      for (int t = 0; t < P.n; ++t) {
        if (!wantedGtComps.contains(chain[(size_t)t], P.ri[(size_t)t])) continue;
        if (!gtCompOrder.empty()) {
          const int prev = gtCompOrder.back();
          if (chain[(size_t)t] < chain[(size_t)prev] ||
              (chain[(size_t)t] == chain[(size_t)prev] && P.ri[(size_t)t] < P.ri[(size_t)prev])) gtCompSorted = false;
        }
        gtCompOrder.push_back(t);
      }
      if (!gtCompSorted) {
        std::sort(gtCompOrder.begin(), gtCompOrder.end(), [&](int x, int y) {
          if (chain[(size_t)x] != chain[(size_t)y]) return chain[(size_t)x] < chain[(size_t)y];
          if (P.ri[(size_t)x] != P.ri[(size_t)y]) return P.ri[(size_t)x] < P.ri[(size_t)y];
          return x < y;
        });
      }
      size_t uniqueGtComps = 0;
      const int nGtTok = (int)gtCompOrder.size();
      for (int i = 0; i < nGtTok;) {
        const int c0 = chain[(size_t)gtCompOrder[(size_t)i]], r0 = P.ri[(size_t)gtCompOrder[(size_t)i]];
        int j = i + 1;
        while (j < nGtTok && chain[(size_t)gtCompOrder[(size_t)j]] == c0 &&
               P.ri[(size_t)gtCompOrder[(size_t)j]] == r0) ++j;
        ++uniqueGtComps;
        i = j;
      }
      gtCompSlices.init(uniqueGtComps);
      for (int i = 0; i < nGtTok;) {
        const int c0 = chain[(size_t)gtCompOrder[(size_t)i]], r0 = P.ri[(size_t)gtCompOrder[(size_t)i]];
        int j = i + 1;
        while (j < nGtTok && chain[(size_t)gtCompOrder[(size_t)j]] == c0 &&
               P.ri[(size_t)gtCompOrder[(size_t)j]] == r0) ++j;
        gtCompSlices.set(c0, r0, {i, j});
        i = j;
      }
    }

    // Monotonic cursor into P.perms (sorted std::map<(chain, ri), ...>) with bounded 2-step lookahead.
    auto permIt = P.perms.end();
    std::pair<int, int> prevPermKey{0, 0};
    bool permCursorValid = false;
    auto findPerms = [&](const std::pair<int, int>& key) -> const std::vector<std::vector<std::string>>* {
      if (P.perms.empty()) return nullptr;
      if (permCursorValid && !(key < prevPermKey)) {
        if (permIt != P.perms.end() && permIt->first < key) {
          ++permIt;
          if (permIt != P.perms.end() && permIt->first < key) {
            ++permIt;
            if (permIt != P.perms.end() && permIt->first < key) permIt = P.perms.lower_bound(key);
          }
        }
      } else {
        permIt = P.perms.lower_bound(key);
      }
      prevPermKey = key;
      permCursorValid = true;
      if (permIt != P.perms.end() && permIt->first == key && permIt->second.size() > 1) return &permIt->second;
      return nullptr;
    };

    // Reusable buffers across components.
    detail::NameHash nameHash;
    std::vector<uint64_t> baseKeys, activeKeys;
    std::vector<int> basePdSlot, baseGtSlot, baseToActive, activePdSlot, namingGt, altGtForPd;
    std::vector<int> namingBasePos, altBasePos;
    std::vector<int> activeOrder;
    std::vector<size_t> seenRow;
    std::vector<double> alignX, alignY, alignZ, gtX, gtY, gtZ, d2Mat;
    std::vector<int> gtSlotToResIdx;
    std::vector<detail::NamedSlot> pdSlots, gtSlots;
    std::vector<detail::BaseEntry> baseSorted;
    std::vector<int> basePdByOrig;
    std::vector<Point> alignedPd;
    const bool aFinite = detail::rigidFinite(A);

    for (const auto& cp : comps) {
      const std::pair<int, int> gtKey = {cp.gtChain, cp.gtRi};
      const auto* permRows = findPerms(gtKey);

      int gtSingleTok = -1, gtCount = 0;
      const std::pair<int, int>* gtSlicePtr = nullptr;
      int gtCid = -1;
      if (useDenseGtComp) {
        const int u = chainToDense[(size_t)(cp.gtChain - minC)];
        gtCid = compIdGrid[(size_t)(denseRiOff[(size_t)u] + (cp.gtRi - denseMinRi[(size_t)u]))];
        gtCount = gtCompCount[(size_t)gtCid];
        gtSingleTok = gtCompFirst[(size_t)gtCid];
      } else {
        gtSlicePtr = gtCompSlices.find(gtKey.first, gtKey.second);
        if (gtSlicePtr) {
          gtCount = gtSlicePtr->second - gtSlicePtr->first;
          if (gtCount > 0) gtSingleTok = gtCompOrder[(size_t)gtSlicePtr->first];
        }
      }
      if (gtCount == 0) continue;

      // Fast Path A: 1-token component, no symmetry permutations, identical slot-for-slot unique atom names.
      if (!permRows && cp.cj - cp.ci == 1 && gtCount == 1) {
        const int k0 = pdAtOrd(cp.ci);
        const int pdTok = keep[(size_t)k0];
        const int gtTok = gtSingleTok;
        const size_t pdBase = (size_t)pdTok * (size_t)D;
        const size_t gtBase = (size_t)gtTok * (size_t)D;
        uint64_t sKeys[32];
        int sSlots[32];
        int nNonEmpty = 0;
        bool sameLayout = true;
        const bool useStack = (D <= 32);
        if (!useStack) nameHash.reset((size_t)D);
        for (int s = 0; s < D; ++s) {
          const auto& pn = P.name[pdBase + (size_t)s];
          const auto& gn = P.name[gtBase + (size_t)s];
          const bool pe = pn.empty(), ge = gn.empty();
          if (pe != ge) { sameLayout = false; break; }
          if (pe) continue;
          if (pdTok != gtTok && !detail::strEqFast(pn, gn)) { sameLayout = false; break; }
          uint64_t pk = 0;
          if (!detail::packAtomName(pn, pk)) { sameLayout = false; break; }
          if (useStack) {
            for (int j = 0; j < nNonEmpty; ++j) {
              if (sKeys[j] == pk) { sameLayout = false; break; }
            }
            if (!sameLayout) break;
            sKeys[nNonEmpty] = pk;
            sSlots[nNonEmpty] = s;
            ++nNonEmpty;
          } else {
            if (!nameHash.insertUnique(pk, s)) { sameLayout = false; break; }
          }
        }
        if (sameLayout) {
          const size_t outBase = (size_t)k0 * (size_t)D;
          if (useStack) {
            for (int j = 0; j < nNonEmpty; ++j) {
              const size_t ps = outBase + (size_t)sSlots[j];
              const size_t gs = gtBase + (size_t)sSlots[j];
              xtOut[ps * 3 + 0] = P.xt[gs * 3 + 0];
              xtOut[ps * 3 + 1] = P.xt[gs * 3 + 1];
              xtOut[ps * 3 + 2] = P.xt[gs * 3 + 2];
              gmOut[ps] = P.gm[gs];
            }
          } else {
            for (int s = 0; s < D; ++s) {
              if (P.name[pdBase + (size_t)s].empty()) continue;
              const size_t ps = outBase + (size_t)s;
              const size_t gs = gtBase + (size_t)s;
              xtOut[ps * 3 + 0] = P.xt[gs * 3 + 0];
              xtOut[ps * 3 + 1] = P.xt[gs * 3 + 1];
              xtOut[ps * 3 + 2] = P.xt[gs * 3 + 2];
              gmOut[ps] = P.gm[gs];
            }
          }
          continue;
        }
      }

      // Fast Path B0: 1-token 2-automorphism residue (Phe/Tyr/Val/Leu/Asp/Glu/Arg) whose slots 0..B-1 match base[0..B-1].
      if (permRows && permRows->size() == 2 && cp.cj - cp.ci == 1 && gtCount == 1 && aFinite) {
        const auto& base = (*permRows)[0];
        const auto& alt = (*permRows)[1];
        const size_t B = base.size();
        if (B > 0 && B <= 32 && B <= (size_t)D && alt.size() == B) {
          const int k0 = pdAtOrd(cp.ci);
          const int pdTok = keep[(size_t)k0];
          const int gtTok = gtSingleTok;
          const size_t pdBase = (size_t)pdTok * (size_t)D;
          const size_t gtBase = (size_t)gtTok * (size_t)D;
          uint64_t bKeys[32];
          bool directOk = true;
          for (size_t i = 0; i < B; ++i) {
            const auto& bn = base[i];
            if (!detail::strEqFast(P.name[pdBase + i], bn)) { directOk = false; break; }
            if (pdTok != gtTok && !detail::strEqFast(P.name[gtBase + i], bn)) { directOk = false; break; }
            uint64_t bk = 0;
            if (!detail::packAtomName(bn, bk)) { directOk = false; break; }
            for (size_t j = 0; j < i; ++j) {
              if (bKeys[j] == bk) { directOk = false; break; }
            }
            if (!directOk) break;
            bKeys[i] = bk;
          }
          if (directOk) {
            for (int s = (int)B; s < D; ++s) {
              if (!P.name[pdBase + (size_t)s].empty() || !P.name[gtBase + (size_t)s].empty()) {
                directOk = false;
                break;
              }
            }
          }
          if (directOk) {
            int map1[32];
            uint32_t seenBits = 0;
            bool altValid = true;
            for (size_t i = 0; i < B; ++i) {
              int pos = -1;
              if (detail::strEqFast(alt[i], base[i])) {
                pos = (int)i;
              } else {
                uint64_t ak = 0;
                if (!detail::packAtomName(alt[i], ak)) { altValid = false; break; }
                for (size_t j = 0; j < B; ++j) {
                  if (bKeys[j] == ak) { pos = (int)j; break; }
                }
              }
              if (pos < 0 || (seenBits & (1u << pos))) { altValid = false; break; }
              seenBits |= (1u << pos);
              map1[i] = pos;
            }
            size_t pick = 0;
            bool resolvedPick = true;
            if (altValid) {
              const size_t outBase = (size_t)k0 * (size_t)D;
              double s0 = 0, s1 = 0, c0 = 0, c1 = 0;
              const double r00 = A.R[0][0], r01 = A.R[0][1], r02 = A.R[0][2], t0 = A.t[0];
              const double r10 = A.R[1][0], r11 = A.R[1][1], r12 = A.R[1][2], t1 = A.t[1];
              const double r20 = A.R[2][0], r21 = A.R[2][1], r22 = A.R[2][2], t2 = A.t[2];
              for (size_t i = 0; i < B; ++i) {
                const size_t gs0 = gtBase + i, gs1 = gtBase + (size_t)map1[i];
                const bool r0 = (P.gm[gs0] > 0), r1 = (P.gm[gs1] > 0);
                if (!r0 && !r1) continue;
                const size_t ps = outBase + i;
                const double x = xp[ps * 3 + 0], y = xp[ps * 3 + 1], z = xp[ps * 3 + 2];
                const double ax = ((t0 + r00 * x) + r01 * y) + r02 * z;
                const double ay = ((t1 + r10 * x) + r11 * y) + r12 * z;
                const double az = ((t2 + r20 * x) + r21 * y) + r22 * z;
                if (gs0 == gs1) {
                  const double dx = ax - P.xt[gs0 * 3 + 0];
                  const double dy = ay - P.xt[gs0 * 3 + 1];
                  const double dz = az - P.xt[gs0 * 3 + 2];
                  const double d2 = (dx * dx + dy * dy) + dz * dz;
                  s0 += d2; s1 += d2; c0 += 1.0; c1 += 1.0;
                } else {
                  if (r0) {
                    const double dx = ax - P.xt[gs0 * 3 + 0];
                    const double dy = ay - P.xt[gs0 * 3 + 1];
                    const double dz = az - P.xt[gs0 * 3 + 2];
                    s0 += (dx * dx + dy * dy) + dz * dz;
                    c0 += 1.0;
                  }
                  if (r1) {
                    const double dx = ax - P.xt[gs1 * 3 + 0];
                    const double dy = ay - P.xt[gs1 * 3 + 1];
                    const double dz = az - P.xt[gs1 * 3 + 2];
                    s1 += (dx * dx + dy * dy) + dz * dz;
                    c1 += 1.0;
                  }
                }
              }
              if (c0 > 0 && c1 > 0 && std::isfinite(s0) && std::isfinite(s1)) {
                const double m0 = s0 / c0, m1 = s1 / c1;
                const double tol = 32.0 * (std::max(c0, c1) + 4.0) * 1.12e-16 * std::max(m0, m1) + 1e-300;
                if (std::fabs(m0 - m1) > 2.0 * tol) {
                  pick = (m1 < m0) ? 1 : 0;
                } else {
                  resolvedPick = false;
                }
              } else {
                resolvedPick = false;
              }
            }
            if (resolvedPick) {
              const size_t outBase = (size_t)k0 * (size_t)D;
              if (pick == 0) {
                for (size_t i = 0; i < B; ++i) {
                  const size_t ps = outBase + i, gs = gtBase + i;
                  xtOut[ps * 3 + 0] = P.xt[gs * 3 + 0];
                  xtOut[ps * 3 + 1] = P.xt[gs * 3 + 1];
                  xtOut[ps * 3 + 2] = P.xt[gs * 3 + 2];
                  gmOut[ps] = P.gm[gs];
                }
              } else {
                for (size_t i = 0; i < B; ++i) {
                  const size_t ps = outBase + i, gs = gtBase + (size_t)map1[i];
                  xtOut[ps * 3 + 0] = P.xt[gs * 3 + 0];
                  xtOut[ps * 3 + 1] = P.xt[gs * 3 + 1];
                  xtOut[ps * 3 + 2] = P.xt[gs * 3 + 2];
                  gmOut[ps] = P.gm[gs];
                }
              }
              continue;
            }
          }
        }
      }

      // Fast Path B: component has symmetry permutations and all base/pd/gt atom names pack into uint64_t.
      if (permRows) {
        const auto& base = (*permRows)[0];
        const size_t B = base.size();
        bool fastOk = (B > 0);
        if (fastOk) {
          baseKeys.resize(B);
          nameHash.reset(B);
          for (size_t i = 0; i < B; ++i) {
            uint64_t k = 0;
            if (!detail::packAtomName(base[i], k) || !nameHash.insertUnique(k, (int)i)) {
              fastOk = false;
              break;
            }
            baseKeys[i] = k;
          }
        }
        if (fastOk) {
          basePdSlot.assign(B, -1);
          baseGtSlot.assign(B, -1);
          size_t pdUnique = 0;
          bool anyPd = false;
          for (int u = cp.ci; u < cp.cj; ++u) {
            const int k = pdAtOrd(u);
            const size_t baseOff = (size_t)keep[(size_t)k] * (size_t)D;
            for (int s = 0; s < D; ++s) {
              const auto& nm = P.name[baseOff + (size_t)s];
              if (nm.empty()) continue;
              anyPd = true;
              uint64_t key = 0;
              if (!detail::packAtomName(nm, key)) { fastOk = false; break; }
              const int bi = nameHash.find(key);
              if (bi < 0) { fastOk = false; break; }  // PD atom outside base -> numNamings==1, use general path
              if (basePdSlot[(size_t)bi] < 0) ++pdUnique;
              basePdSlot[(size_t)bi] = k * D + s;
            }
            if (!fastOk) break;
          }
          if (fastOk && anyPd) {
            auto scanGtTok = [&](int t) {
              const size_t baseOff = (size_t)t * (size_t)D;
              for (int s = 0; s < D; ++s) {
                const auto& nm = P.name[baseOff + (size_t)s];
                if (nm.empty()) continue;
                uint64_t key = 0;
                if (!detail::packAtomName(nm, key)) return false;
                const int bi = nameHash.find(key);
                if (bi >= 0) baseGtSlot[(size_t)bi] = t * D + s;
              }
              return true;
            };
            if (useDenseGtComp) {
              for (int t = gtCompFirst[(size_t)gtCid]; t >= 0; t = gtCompNext[(size_t)t]) {
                if (!scanGtTok(t)) { fastOk = false; break; }
              }
            } else {
              for (int u = gtSlicePtr->first; u < gtSlicePtr->second; ++u) {
                if (!scanGtTok(gtCompOrder[(size_t)u])) { fastOk = false; break; }
              }
            }
          } else if (fastOk && !anyPd) {
            continue;
          }

          if (fastOk) {
            const size_t pCnt = pdUnique;
            baseToActive.assign(B, -1);
            activePdSlot.resize(pCnt);
            activeKeys.resize(pCnt);
            namingGt.resize(pCnt);
            namingBasePos.resize(pCnt);
            size_t pCur = 0;
            for (size_t i = 0; i < B; ++i) {
              if (basePdSlot[i] >= 0) {
                baseToActive[i] = (int)pCur;
                activePdSlot[pCur] = basePdSlot[i];
                activeKeys[pCur] = baseKeys[i];
                namingGt[pCur] = baseGtSlot[i];
                namingBasePos[pCur] = (int)i;
                ++pCur;
              }
            }

            // Build all valid bijective alternative namings.
            seenRow.assign(B, 0);
            altGtForPd.resize(pCnt);
            altBasePos.resize(pCnt);
            namingGt.reserve(permRows->size() * pCnt);
            namingBasePos.reserve(permRows->size() * pCnt);
            size_t numNamings = 1;
            bool altPackOk = true;
            for (size_t q = 1; q < permRows->size(); ++q) {
              const auto& alt = (*permRows)[q];
              if (alt.size() != B) continue;
              bool ok = true;
              size_t mapped = 0;
              for (size_t i = 0; i < B; ++i) {
                int pos = -1;
                if (detail::strEqFast(alt[i], base[i])) {
                  pos = (int)i;
                } else {
                  uint64_t ak = 0;
                  if (!detail::packAtomName(alt[i], ak)) {
                    if (alt[i].size() > 8 || alt[i].empty()) { altPackOk = false; break; }
                    ok = false;
                    break;
                  }
                  pos = nameHash.find(ak);
                }
                if (pos < 0 || seenRow[(size_t)pos] == q) { ok = false; break; }
                seenRow[(size_t)pos] = q;
                const int aIdx = baseToActive[i];
                if (aIdx < 0) continue;
                const int gs = baseGtSlot[(size_t)pos];
                if (gs < 0) { ok = false; break; }
                altGtForPd[(size_t)aIdx] = gs;
                altBasePos[(size_t)aIdx] = pos;
                ++mapped;
              }
              if (!altPackOk) break;
              if (ok && mapped == pCnt) {
                namingGt.insert(namingGt.end(), altGtForPd.begin(), altGtForPd.end());
                namingBasePos.insert(namingBasePos.end(), altBasePos.begin(), altBasePos.end());
                ++numNamings;
              }
            }

            if (altPackOk) {
              size_t pick = 0;
              if (numNamings > 1) {
                auto exactFallbackPick = [&]() -> size_t {
                  activeOrder.resize(pCnt);
                  for (size_t p = 0; p < pCnt; ++p) activeOrder[p] = (int)p;
                  std::sort(activeOrder.begin(), activeOrder.end(),
                            [&](int a, int b) { return activeKeys[(size_t)a] < activeKeys[(size_t)b]; });
                  alignedPd.resize(pCnt);
                  for (size_t p = 0; p < pCnt; ++p) {
                    const int ps = activePdSlot[(size_t)activeOrder[p]];
                    alignedPd[p] = applyRigid(A, Point{xp[(size_t)ps * 3], xp[(size_t)ps * 3 + 1], xp[(size_t)ps * 3 + 2]});
                  }
                  size_t exPick = 0;
                  double bestD = std::numeric_limits<double>::infinity();
                  for (size_t q = 0; q < numNamings; ++q) {
                    const int* gtMap = &namingGt[q * pCnt];
                    double s2 = 0, cnt = 0;
                    for (size_t p = 0; p < pCnt; ++p) {
                      const int gs = gtMap[(size_t)activeOrder[p]];
                      if (gs < 0 || !(P.gm[(size_t)gs] > 0)) continue;
                      const Point& pt = alignedPd[p];
                      for (int c = 0; c < 3; ++c) {
                        const double v = pt[c] - P.xt[(size_t)gs * 3 + (size_t)c];
                        s2 += v * v;
                      }
                      cnt += 1;
                    }
                    const double rmsd = cnt > 0 ? std::sqrt(s2 / cnt) : std::numeric_limits<double>::quiet_NaN();
                    if (rmsd < bestD) { bestD = rmsd; exPick = q; }
                  }
                  return exPick;
                };

                if (!aFinite) {
                  pick = exactFallbackPick();
                } else if (numNamings == 2) {
                  // Common 2-automorphism path (Phe/Tyr/Val/Leu/Asp/Glu/Arg): unchanged atoms scored once.
                  const int* g0 = namingGt.data();
                  const int* g1 = namingGt.data() + pCnt;
                  double s0 = 0, s1 = 0, c0 = 0, c1 = 0;
                  for (size_t p = 0; p < pCnt; ++p) {
                    const int gs0 = g0[p], gs1 = g1[p];
                    const bool r0 = (gs0 >= 0 && P.gm[(size_t)gs0] > 0);
                    const bool r1 = (gs1 >= 0 && P.gm[(size_t)gs1] > 0);
                    if (!r0 && !r1) continue;
                    const int ps = activePdSlot[p];
                    const Point pt = applyRigid(A, Point{xp[(size_t)ps * 3], xp[(size_t)ps * 3 + 1], xp[(size_t)ps * 3 + 2]});
                    if (gs0 == gs1) {
                      const double dx = pt[0] - P.xt[(size_t)gs0 * 3 + 0];
                      const double dy = pt[1] - P.xt[(size_t)gs0 * 3 + 1];
                      const double dz = pt[2] - P.xt[(size_t)gs0 * 3 + 2];
                      const double d2 = (dx * dx + dy * dy) + dz * dz;
                      s0 += d2; s1 += d2; c0 += 1.0; c1 += 1.0;
                    } else {
                      if (r0) {
                        const double dx = pt[0] - P.xt[(size_t)gs0 * 3 + 0];
                        const double dy = pt[1] - P.xt[(size_t)gs0 * 3 + 1];
                        const double dz = pt[2] - P.xt[(size_t)gs0 * 3 + 2];
                        s0 += (dx * dx + dy * dy) + dz * dz;
                        c0 += 1.0;
                      }
                      if (r1) {
                        const double dx = pt[0] - P.xt[(size_t)gs1 * 3 + 0];
                        const double dy = pt[1] - P.xt[(size_t)gs1 * 3 + 1];
                        const double dz = pt[2] - P.xt[(size_t)gs1 * 3 + 2];
                        s1 += (dx * dx + dy * dy) + dz * dz;
                        c1 += 1.0;
                      }
                    }
                  }
                  if (c0 > 0 && c1 > 0 && std::isfinite(s0) && std::isfinite(s1)) {
                    const double m0 = s0 / c0, m1 = s1 / c1;
                    const double tol = 32.0 * (std::max(c0, c1) + 4.0) * 1.12e-16 * std::max(m0, m1) + 1e-300;
                    if (std::fabs(m0 - m1) > 2.0 * tol) {
                      pick = (m1 < m0) ? 1 : 0;
                    } else {
                      pick = exactFallbackPick();
                    }
                  } else {
                    pick = exactFallbackPick();
                  }
                } else {
                  // Multi-automorphism path (symmetric ligands): precompute alignedPd + SIMD d2Mat when numNamings >= 4.
                  alignX.resize(pCnt); alignY.resize(pCnt); alignZ.resize(pCnt);
                  for (size_t p = 0; p < pCnt; ++p) {
                    const int ps = activePdSlot[p];
                    const Point pt = applyRigid(A, Point{xp[(size_t)ps * 3], xp[(size_t)ps * 3 + 1], xp[(size_t)ps * 3 + 2]});
                    alignX[p] = pt[0]; alignY[p] = pt[1]; alignZ[p] = pt[2];
                  }
                  bool useMat = (numNamings >= 4 && B <= 256);
                  if (useMat) {
                    gtX.clear(); gtY.clear(); gtZ.clear();
                    gtSlotToResIdx.assign(B, -1);
                    for (size_t i = 0; i < B; ++i) {
                      const int gs = baseGtSlot[i];
                      if (gs >= 0 && P.gm[(size_t)gs] > 0) {
                        gtSlotToResIdx[i] = (int)gtX.size();
                        gtX.push_back(P.xt[(size_t)gs * 3 + 0]);
                        gtY.push_back(P.xt[(size_t)gs * 3 + 1]);
                        gtZ.push_back(P.xt[(size_t)gs * 3 + 2]);
                      }
                    }
                    const size_t gResCnt = gtX.size();
                    if (gResCnt == 0) {
                      pick = 0;
                    } else {
                      d2Mat.resize(pCnt * gResCnt);
                      detail::computeDist2Matrix(alignX.data(), alignY.data(), alignZ.data(), pCnt,
                                                 gtX.data(), gtY.data(), gtZ.data(), gResCnt, d2Mat.data());
                      size_t bestQ = 0;
                      double bestMid = std::numeric_limits<double>::infinity();
                      double bestLo = std::numeric_limits<double>::infinity();
                      double bestHi = std::numeric_limits<double>::infinity();
                      double secondLo = std::numeric_limits<double>::infinity();
                      bool needEx = false;
                      const int* resIdxByBase = gtSlotToResIdx.data();
                      const double* matData = d2Mat.data();
                      const bool allBaseRes = (gResCnt == B);
                      for (size_t q = 0; q < numNamings; ++q) {
                        const int* bPos = &namingBasePos[q * pCnt];
                        double s2 = 0, cnt = 0;
                        if (allBaseRes) {
                          size_t p = 0;
                          double s0 = 0, s1 = 0, s2v = 0, s3 = 0;
                          for (; p + 4 <= pCnt; p += 4) {
                            s0 += matData[(p + 0) * gResCnt + (size_t)bPos[p + 0]];
                            s1 += matData[(p + 1) * gResCnt + (size_t)bPos[p + 1]];
                            s2v += matData[(p + 2) * gResCnt + (size_t)bPos[p + 2]];
                            s3 += matData[(p + 3) * gResCnt + (size_t)bPos[p + 3]];
                          }
                          s2 = (s0 + s1) + (s2v + s3);
                          for (; p < pCnt; ++p) s2 += matData[p * gResCnt + (size_t)bPos[p]];
                          cnt = (double)pCnt;
                        } else {
                          for (size_t p = 0; p < pCnt; ++p) {
                            const int rIdx = resIdxByBase[(size_t)bPos[p]];
                            if (rIdx < 0) continue;
                            s2 += matData[p * gResCnt + (size_t)rIdx];
                            cnt += 1.0;
                          }
                        }
                        if (!(cnt > 0) || !std::isfinite(s2)) { needEx = true; break; }
                        const double mean = s2 / cnt;
                        const double tol = 32.0 * (cnt + 4.0) * 1.12e-16 * mean + 1e-300;
                        const double lo = mean > tol ? (mean - tol) : 0.0;
                        const double hi = mean + tol;
                        if (mean < bestMid) {
                          if (q > 0 && bestLo < secondLo) secondLo = bestLo;
                          bestQ = q;
                          bestMid = mean;
                          bestLo = lo;
                          bestHi = hi;
                        } else if (lo < secondLo) {
                          secondLo = lo;
                        }
                      }
                      pick = (!needEx && bestHi < secondLo) ? bestQ : exactFallbackPick();
                    }
                  } else {
                    size_t bestQ = 0;
                    double bestMid = std::numeric_limits<double>::infinity();
                    double bestLo = std::numeric_limits<double>::infinity();
                    double bestHi = std::numeric_limits<double>::infinity();
                    double secondLo = std::numeric_limits<double>::infinity();
                    bool needEx = false;
                    for (size_t q = 0; q < numNamings; ++q) {
                      const int* gtMap = &namingGt[q * pCnt];
                      double s2 = 0, cnt = 0;
                      for (size_t p = 0; p < pCnt; ++p) {
                        const int gs = gtMap[p];
                        if (gs < 0 || !(P.gm[(size_t)gs] > 0)) continue;
                        const double dx = alignX[p] - P.xt[(size_t)gs * 3 + 0];
                        const double dy = alignY[p] - P.xt[(size_t)gs * 3 + 1];
                        const double dz = alignZ[p] - P.xt[(size_t)gs * 3 + 2];
                        s2 += (dx * dx + dy * dy) + dz * dz;
                        cnt += 1.0;
                      }
                      if (!(cnt > 0) || !std::isfinite(s2)) { needEx = true; break; }
                      const double mean = s2 / cnt;
                      const double tol = 32.0 * (cnt + 4.0) * 1.12e-16 * mean + 1e-300;
                      const double lo = mean > tol ? (mean - tol) : 0.0;
                      const double hi = mean + tol;
                      if (mean < bestMid) {
                        if (q > 0 && bestLo < secondLo) secondLo = bestLo;
                        bestQ = q;
                        bestMid = mean;
                        bestLo = lo;
                        bestHi = hi;
                      } else if (lo < secondLo) {
                        secondLo = lo;
                      }
                    }
                    pick = (!needEx && bestHi < secondLo) ? bestQ : exactFallbackPick();
                  }
                }
              }

              const int* pickedGt = &namingGt[pick * pCnt];
              for (size_t p = 0; p < pCnt; ++p) {
                const int gs = pickedGt[p];
                if (gs < 0) continue;
                const size_t ps = (size_t)activePdSlot[p];
                xtOut[ps * 3 + 0] = P.xt[(size_t)gs * 3 + 0];
                xtOut[ps * 3 + 1] = P.xt[(size_t)gs * 3 + 1];
                xtOut[ps * 3 + 2] = P.xt[(size_t)gs * 3 + 2];
                gmOut[ps] = P.gm[(size_t)gs];
              }
              continue;
            }
          }
        }
      }

      // General Fallback Path C: handles >8-char names, duplicate base names, partial-base PD atoms, multi-token non-perms.
      pdSlots.clear();
      int ord = 0;
      for (int u = cp.ci; u < cp.cj; ++u) {
        const int k = pdAtOrd(u);
        const size_t baseOff = (size_t)keep[(size_t)k] * (size_t)D;
        for (int s = 0; s < D; ++s) {
          const auto& nm = P.name[baseOff + (size_t)s];
          if (!nm.empty()) pdSlots.push_back({nm, ord++, k * D + s});
        }
      }
      if (pdSlots.empty()) continue;
      detail::sortUniqueKeepLast(pdSlots);

      gtSlots.clear();
      int gord = 0;
      if (useDenseGtComp) {
        for (int t = gtCompFirst[(size_t)gtCid]; t >= 0; t = gtCompNext[(size_t)t]) {
          const size_t baseOff = (size_t)t * (size_t)D;
          for (int s = 0; s < D; ++s) {
            const auto& nm = P.name[baseOff + (size_t)s];
            if (!nm.empty()) gtSlots.push_back({nm, gord++, t * D + s});
          }
        }
      } else if (gtSlicePtr) {
        for (int u = gtSlicePtr->first; u < gtSlicePtr->second; ++u) {
          const int t = gtCompOrder[(size_t)u];
          const size_t baseOff = (size_t)t * (size_t)D;
          for (int s = 0; s < D; ++s) {
            const auto& nm = P.name[baseOff + (size_t)s];
            if (!nm.empty()) gtSlots.push_back({nm, gord++, t * D + s});
          }
        }
      }
      if (gtSlots.empty()) continue;
      detail::sortUniqueKeepLast(gtSlots);

      const size_t pCnt = pdSlots.size();
      namingGt.assign(pCnt, -1);
      {
        size_t gi2 = 0;
        for (size_t p = 0; p < pCnt; ++p) {
          while (gi2 < gtSlots.size() && gtSlots[gi2].name < pdSlots[p].name) ++gi2;
          if (gi2 < gtSlots.size() && gtSlots[gi2].name == pdSlots[p].name) namingGt[p] = gtSlots[gi2].slot;
        }
      }

      size_t numNamings = 1;
      if (permRows) {
        const auto& base = (*permRows)[0];
        const size_t B = base.size();
        baseSorted.resize(B);
        for (size_t i = 0; i < B; ++i) baseSorted[i] = {base[i], i, -1, -1};
        std::sort(baseSorted.begin(), baseSorted.end(),
                  [](const detail::BaseEntry& x, const detail::BaseEntry& y) { return x.name < y.name; });
        bool dupBase = false;
        for (size_t i = 0; i + 1 < B; ++i) {
          if (baseSorted[i].name == baseSorted[i + 1].name) { dupBase = true; break; }
        }
        if (!dupBase && B > 0) {
          basePdByOrig.assign(B, -1);
          size_t pi2 = 0, gi2 = 0;
          for (size_t i = 0; i < B; ++i) {
            const auto nm = baseSorted[i].name;
            while (pi2 < pCnt && pdSlots[pi2].name < nm) ++pi2;
            if (pi2 < pCnt && pdSlots[pi2].name == nm) {
              baseSorted[i].pdIdx = (int)pi2;
              basePdByOrig[baseSorted[i].origPos] = (int)pi2;
            }
            while (gi2 < gtSlots.size() && gtSlots[gi2].name < nm) ++gi2;
            if (gi2 < gtSlots.size() && gtSlots[gi2].name == nm) baseSorted[i].gtSlot = gtSlots[gi2].slot;
          }

          seenRow.assign(B, 0);
          altGtForPd.resize(pCnt);
          for (size_t q = 1; q < permRows->size(); ++q) {
            const auto& alt = (*permRows)[q];
            if (alt.size() != B) continue;
            bool ok = true;
            size_t mapped = 0;
            for (size_t i = 0; i < B; ++i) {
              const std::string_view targetNm(alt[i]);
              auto it = std::lower_bound(baseSorted.begin(), baseSorted.end(), targetNm,
                                         [](const detail::BaseEntry& e, std::string_view s) { return e.name < s; });
              if (it == baseSorted.end() || it->name != targetNm) { ok = false; break; }
              const size_t pos = (size_t)(it - baseSorted.begin());
              if (seenRow[pos] == q) { ok = false; break; }
              seenRow[pos] = q;
              const int pIdx = basePdByOrig[i];
              if (pIdx < 0) continue;
              if (it->gtSlot < 0) { ok = false; break; }
              altGtForPd[(size_t)pIdx] = it->gtSlot;
              ++mapped;
            }
            if (ok && mapped == pCnt) {
              namingGt.insert(namingGt.end(), altGtForPd.begin(), altGtForPd.end());
              ++numNamings;
            }
          }
        }
      }

      size_t pick = 0;
      if (numNamings > 1) {
        alignedPd.resize(pCnt);
        for (size_t p = 0; p < pCnt; ++p) {
          const int ps = pdSlots[p].slot;
          alignedPd[p] = applyRigid(A, Point{xp[(size_t)ps * 3], xp[(size_t)ps * 3 + 1], xp[(size_t)ps * 3 + 2]});
        }
        double bestD = std::numeric_limits<double>::infinity();
        for (size_t q = 0; q < numNamings; ++q) {
          const int* gtMap = &namingGt[q * pCnt];
          double s2 = 0, cnt = 0;
          for (size_t p = 0; p < pCnt; ++p) {
            const int gs = gtMap[p];
            if (gs < 0 || !(P.gm[(size_t)gs] > 0)) continue;
            const Point& pt = alignedPd[p];
            for (int c = 0; c < 3; ++c) {
              const double v = pt[c] - P.xt[(size_t)gs * 3 + (size_t)c];
              s2 += v * v;
            }
            cnt += 1;
          }
          const double rmsd = cnt > 0 ? std::sqrt(s2 / cnt) : std::numeric_limits<double>::quiet_NaN();
          if (rmsd < bestD) { bestD = rmsd; pick = q; }
        }
      }

      const int* pickedGt = &namingGt[pick * pCnt];
      for (size_t p = 0; p < pCnt; ++p) {
        const int gs = pickedGt[p];
        if (gs < 0) continue;
        const size_t ps = (size_t)pdSlots[p].slot;
        for (int c = 0; c < 3; ++c) xtOut[ps * 3 + (size_t)c] = P.xt[(size_t)gs * 3 + (size_t)c];
        gmOut[ps] = P.gm[(size_t)gs];
      }
    }
  }

  if (report) {
    *report = "";
    for (size_t i = 0; i < totalPairs; ++i) {
      const auto& me = bestPtr[i];
      if (me.s != me.gs) {
        *report += " entity " + std::to_string(me.e) + " copy " + std::to_string(me.s) + "->" + std::to_string(me.gs);
      }
    }
  }
}

#undef OF3PERM_API
#endif

}  // namespace of3
