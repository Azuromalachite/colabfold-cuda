#pragma once
// Adapted from NEON 4bb035a7 scoresfast.cuh. Process 16 surface dots
// together and test the 401st separately. The weight table preserves
// the scalar order of addition. Use the original scorer on other CPUs.
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
#include <immintrin.h>
#include <thread>
namespace scorebatch {
inline bool available() { return __builtin_cpu_supports("avx512f"); }

inline float pdbRoundFast(float v) {
  // The product is exact in double for binary32 coordinates. Round to
  // the same thousandth as the PDB writer before testing distances.
  return (float)(std::nearbyint((double)v * 1000.0) / 1000.0);
}

inline uint64_t cellKey64(long a, long b, long c) {
  return ((uint64_t)(a & 0x1FFFFF) << 42) | ((uint64_t)(b & 0x1FFFFF) << 21) | (uint64_t)(c & 0x1FFFFF);
}

inline uint32_t hashKey64(uint64_t k) {
  k ^= k >> 33;
  k *= 0xff51afd7ed558ccdULL;
  k ^= k >> 33;
  return (uint32_t)k;
}

__attribute__((optimize("O3", "fp-contract=off"))) inline bool hasClashFast(const std::vector<ScoreAtom>& atoms, const std::vector<ScoreChain>& chains,
                                     const float* x) {
  struct P { float x, y, z; int chain, seq; };
  std::vector<P> pts;
  pts.reserve(atoms.size());
  for (size_t c = 0; c < chains.size(); ++c) {
    if (!chains[c].polymer) continue;
    for (auto& r : chains[c].residues) for (size_t i : r.atoms) {
      const ScoreAtom& a = atoms[i];
      pts.push_back({ pdbRoundFast(x[a.slot * 3]), pdbRoundFast(x[a.slot * 3 + 1]), pdbRoundFast(x[a.slot * 3 + 2]),
                      (int)c, a.seq });
    }
  }
  const int n = (int)pts.size();
  if (!n) return false;
  const float R = 1.1f;
  const double R2 = (double)R * R;
  auto cell = [&](float v) { return (long)std::floor(v / R); };
  int hSize = 1;
  while (hSize < n * 2) hSize <<= 1;
  const uint32_t hMask = (uint32_t)(hSize - 1);
  std::vector<uint64_t> cellKey(hSize, ~0ULL);
  std::vector<int> head(hSize, -1), next(n, -1);
  for (int i = 0; i < n; ++i) {
    const uint64_t k = cellKey64(cell(pts[i].x), cell(pts[i].y), cell(pts[i].z));
    uint32_t h = hashKey64(k) & hMask;
    while (cellKey[h] != ~0ULL && cellKey[h] != k) h = (h + 1) & hMask;
    if (cellKey[h] == ~0ULL) cellKey[h] = k;
    next[i] = head[h];
    head[h] = i;
  }
  std::vector<char> clash(n, 0);
  for (int i = 0; i < n; ++i) {
    const P& pi = pts[i];
    const long cx = cell(pi.x), cy = cell(pi.y), cz = cell(pi.z);
    for (long dx = -1; dx <= 1 && !clash[i]; ++dx)
      for (long dy = -1; dy <= 1 && !clash[i]; ++dy)
        for (long dz = -1; dz <= 1 && !clash[i]; ++dz) {
          const uint64_t k = cellKey64(cx + dx, cy + dy, cz + dz);
          uint32_t h = hashKey64(k) & hMask;
          while (cellKey[h] != ~0ULL && cellKey[h] != k) h = (h + 1) & hMask;
          if (cellKey[h] == ~0ULL) continue;
          for (int j = head[h]; j != -1; j = next[j]) {
            const P& pj = pts[j];
            const double ex = (double)pi.x - pj.x, ey = (double)pi.y - pj.y, ez = (double)pi.z - pj.z;
            if (ex * ex + ey * ey + ez * ez > R2) continue;
            if (std::abs(pi.seq - pj.seq) > 1 || pi.chain != pj.chain) { clash[i] = 1; break; }
          }
        }
  }
  std::map<int, std::pair<size_t, size_t>> perChain;
  for (int i = 0; i < n; ++i) { auto& v = perChain[pts[i].chain]; v.first++; v.second += clash[i]; }
  for (auto& [c, v] : perChain)
    if (v.second > 100 || (double)v.second / v.first > 0.5) return true;
  return false;
}

struct DotsTable {
  alignas(32) float x[401], y[401], z[401];
  float wSum[402];
  DotsTable() {
    const int N = 200, P = 2 * N + 1;
    const float golden = (1 + std::sqrt(5.0f)) / 2;
    const float kPI = 3.141592653589793238462643383279502884f;
    for (int i = -N; i <= N; ++i) {
      int idx = i + N;
      float lat = std::asin((2.0f * i) / P);
      float lon = static_cast<float>(std::fmod(i, golden) * 2 * kPI / golden);
      x[idx] = std::sin(lon) * std::cos(lat);
      y[idx] = std::cos(lon) * std::cos(lat);
      z[idx] = std::sin(lat);
    }
    const float weight = (4 * kPI) / 401;
    wSum[0] = 0.f;
    for (int k = 1; k <= 401; ++k) wSum[k] = wSum[k - 1] + weight;
  }
};

struct DsspAtom { float x, y, z, r; int res; };
struct DsspCand { float x, y, z, r2, d; };

#pragma GCC push_options
#pragma GCC target("avx512f")
#pragma GCC optimize("O3", "fp-contract=off")
inline void dsspRange(const DsspAtom* pts, const uint64_t* cellKey, const int* head, const int* next,
                                  uint32_t hMask, float cellW, int lo, int hi, float* surface) {
  static const DotsTable D;
  const float kWater = 1.4f;
  auto cell = [&](float v) { return (long)std::floor(v / cellW); };
  std::vector<DsspCand> cands;
  cands.reserve(64);
  for (int i = lo; i < hi; ++i) {
    const DsspAtom& a = pts[i];
    cands.clear();
    const long cx = cell(a.x), cy = cell(a.y), cz = cell(a.z);
    for (long dx = -1; dx <= 1; ++dx)
      for (long dy = -1; dy <= 1; ++dy)
        for (long dz = -1; dz <= 1; ++dz) {
          const uint64_t k = cellKey64(cx + dx, cy + dy, cz + dz);
          uint32_t h = hashKey64(k) & hMask;
          while (cellKey[h] != ~0ULL && cellKey[h] != k) h = (h + 1) & hMask;
          if (cellKey[h] == ~0ULL) continue;
          for (int j = head[h]; j != -1; j = next[j]) {
            const DsspAtom& b = pts[j];
            const float ex = b.x - a.x, ey = b.y - a.y, ez = b.z - a.z;
            const float d2 = ex * ex + ey * ey + ez * ez;
            float test = (a.r + kWater) + (b.r + kWater);
            test *= test;
            if (d2 < test && d2 > 0.0001f)
              cands.push_back({ ex, ey, ez, (b.r + kWater) * (b.r + kWater), d2 });
          }
        }
    std::sort(cands.begin(), cands.end(), [](const DsspCand& p, const DsspCand& q) { return p.d < q.d; });
    const float radius = a.r + kWater;
    const int nc = (int)cands.size();
    int freeCnt = 0;
    if (nc == 0) {
      freeCnt = 401;
    } else {
      const __m512 vrad = _mm512_set1_ps(radius);
      for (int k = 0; k < 400; k += 16) {
        const __m512 px = _mm512_mul_ps(_mm512_loadu_ps(D.x + k), vrad);
        const __m512 py = _mm512_mul_ps(_mm512_loadu_ps(D.y + k), vrad);
        const __m512 pz = _mm512_mul_ps(_mm512_loadu_ps(D.z + k), vrad);
        int alive = 0xffff;
        for (int c = 0; c < nc; ++c) {
          const __m512 ex = _mm512_sub_ps(px, _mm512_set1_ps(cands[c].x));
          const __m512 ey = _mm512_sub_ps(py, _mm512_set1_ps(cands[c].y));
          const __m512 ez = _mm512_sub_ps(pz, _mm512_set1_ps(cands[c].z));
          const __m512 d2 = _mm512_add_ps(_mm512_add_ps(_mm512_mul_ps(ex, ex), _mm512_mul_ps(ey, ey)), _mm512_mul_ps(ez, ez));
          alive &= _mm512_cmp_ps_mask(_mm512_set1_ps(cands[c].r2), d2, _CMP_LT_OQ);
          if (!alive) break;
        }
        freeCnt += __builtin_popcount(alive);
      }
      {
        const float px = D.x[400] * radius, py = D.y[400] * radius, pz = D.z[400] * radius;
        int ok = 1;
        for (int c = 0; c < nc; ++c) {
          const float ex = px - cands[c].x, ey = py - cands[c].y, ez = pz - cands[c].z;
          if (!(cands[c].r2 < ex * ex + ey * ey + ez * ez)) { ok = 0; break; }
        }
        freeCnt += ok;
      }
    }
    surface[i] = D.wSum[freeCnt] * radius * radius;
  }
}

#pragma GCC pop_options
__attribute__((optimize("O3", "fp-contract=off"))) inline std::vector<int> dsspAccessibilityFast(const std::vector<ScoreAtom>& atoms, const ScoreChain& chain,
                                                          const float* x, int maxThreads) {
  const float kWater = 1.4f;
  std::vector<DsspAtom> pts;
  pts.reserve(chain.residues.size() * 9);
  for (size_t ri = 0; ri < chain.residues.size(); ++ri)
    for (size_t i : chain.residues[ri].atoms) {
      const ScoreAtom& a = atoms[i];
      if (a.element == "H" || a.element == "D") continue;
      float r = a.name == "N" ? 1.65f : a.name == "CA" ? 1.87f : a.name == "C" ? 1.76f : a.name == "O" ? 1.4f : 1.8f;
      pts.push_back({ pdbRoundFast(x[a.slot * 3]), pdbRoundFast(x[a.slot * 3 + 1]), pdbRoundFast(x[a.slot * 3 + 2]),
                      r, (int)ri });
    }
  const int n = (int)pts.size();
  const float cellW = 2 * (1.87f + kWater);
  auto cell = [&](float v) { return (long)std::floor(v / cellW); };
  int hSize = 1;
  while (hSize < n * 2) hSize <<= 1;
  const uint32_t hMask = (uint32_t)(hSize - 1);
  std::vector<uint64_t> cellKey(hSize, ~0ULL);
  std::vector<int> head(hSize, -1), next(n, -1);
  for (int i = 0; i < n; ++i) {
    const uint64_t k = cellKey64(cell(pts[i].x), cell(pts[i].y), cell(pts[i].z));
    uint32_t h = hashKey64(k) & hMask;
    while (cellKey[h] != ~0ULL && cellKey[h] != k) h = (h + 1) & hMask;
    if (cellKey[h] == ~0ULL) cellKey[h] = k;
    next[i] = head[h];
    head[h] = i;
  }
  std::vector<float> surface(n, 0.f);
  int nt = std::max(1, std::min(maxThreads, n / 256 + 1));
  if (nt <= 1 || n < 512) {
    dsspRange(pts.data(), cellKey.data(), head.data(), next.data(), hMask, cellW, 0, n, surface.data());
  } else {
    std::vector<std::thread> th;
    th.reserve(nt - 1);
    for (int t = 1; t < nt; ++t)
      th.emplace_back(dsspRange, pts.data(), cellKey.data(), head.data(), next.data(), hMask, cellW,
                      n * t / nt, n * (t + 1) / nt, surface.data());
    dsspRange(pts.data(), cellKey.data(), head.data(), next.data(), hMask, cellW, 0, n / nt, surface.data());
    for (auto& t : th) t.join();
  }
  std::vector<float> acc(chain.residues.size(), 0.f);
  for (int i = 0; i < n; ++i) acc[pts[i].res] += surface[i];
  std::vector<int> out(acc.size());
  for (size_t r = 0; r < acc.size(); ++r) out[r] = (int)std::floor(acc[r] + 0.5f);
  return out;
}

inline double fractionDisorderedFast(const std::vector<ScoreAtom>& atoms, const std::vector<ScoreChain>& chains,
                                     const float* x, int maxThreads) {
  std::vector<double> all;
  std::map<std::string, std::vector<double>> bySequence;
  for (auto& c : chains) {
    if (!c.protein) continue;
    std::string seq;
    seq.reserve(c.residues.size());
    for (auto& r : c.residues) seq += r.aa;
    auto it = bySequence.find(seq);
    if (it == bySequence.end())
      it = bySequence.emplace(seq, windowedRasa(dsspAccessibilityFast(atoms, c, x, maxThreads), c)).first;
    all.insert(all.end(), it->second.begin(), it->second.end());
  }
  if (all.empty()) return 0.0;
  size_t over = 0;
  for (double v : all) over += v > 0.581;
  return (double)over / all.size();
}


inline StructureScores run(const std::vector<float>& x, const FoldAtoms& fa, int threads) {
  return {hasClashFast(fa.atoms, fa.chains, x.data()),
          fractionDisorderedFast(fa.atoms, fa.chains, x.data(), threads)};
}
}  // namespace scorebatch
#else
namespace scorebatch {
inline bool available() { return false; }
inline StructureScores run(const std::vector<float>& x, const FoldAtoms&, int) { return structureScores(x); }
}
#endif
