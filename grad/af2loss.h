// AlphaFold 2's training losses, on the host in float64, with their gradients into what the model outputs - a line by
// line transcription of DeepMind's own (alphafold/model/folding.py: backbone_loss, sidechain_loss,
// supervised_chi_loss, structural_violation_loss and find_structural_violations; all_atom.py: frame_aligned_point_error,
// find_optimal_renaming, the violation terms, atom37_to_frames, atom37_to_torsion_angles, get_alt_atom14; modules.py:
// the masked-MSA, pLDDT, PAE, experimentally-resolved and distogram heads' losses; lddt.py), held to it by
// grad/af2_loss_oracle.py, which runs that code itself under jax.grad.
//
// The truth (makeTruth) is derived from a structure's atom37 coordinates as AlphaFold 2's input pipeline derives it
// (tf/data_transforms.py: make_atom14_masks, make_atom14_positions, atom37_to_frames, atom37_to_torsion_angles,
// make_pseudo_beta); the backbone frame is rigid group 0 (the pipeline round-trips it through a quaternion, which
// changes nothing past rounding).
//
// Layouts: a rigid is 12 numbers, the rotation row-major then the translation, in angstroms; residue types in AF2's
// order (20 = unknown); angles are (sin, cos) pairs, AF2's seven torsions per residue (pre-omega, phi, psi, chi1-4).
#pragma once
#include <algorithm>
#include <atomic>
#include <cfenv>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>
#ifdef __linux__
#include <sched.h>
#endif
#if defined(__SSE2__) && !defined(__CUDACC__)
#include <immintrin.h>
#endif
#if defined(__ARM_NEON) && defined(__aarch64__) && !defined(__CUDACC__)
#include <arm_neon.h>
#endif

namespace grad {
namespace af2loss {

namespace detail {

constexpr double CLASH_COORD_LIMIT = 1e9;
constexpr double CLASH_RAD_LIMIT = 1e9;
constexpr int64_t CLASH_MAX_DENSE_CELLS = 262144;

inline int availPhysicalCpus() {
  static const int cached = []() {
#ifdef __linux__
    cpu_set_t cs;
    CPU_ZERO(&cs);
    if (sched_getaffinity(0, sizeof(cs), &cs) == 0) {
      const int c = CPU_COUNT(&cs);
      if (c > 0) return std::min(c, 32);
    }
#endif
    return std::max(1, std::min<int>((int)std::thread::hardware_concurrency(), 32));
  }();
  return cached;
}

inline int physicalThreads(int maxNeeded) {
  return std::max(1, std::min(availPhysicalCpus(), std::max(1, maxNeeded)));
}

// Persistent nested-safe worker pool: avoids spawning/joining ~100+ OS threads per af2Loss() call.
struct TeamPool {
  std::mutex mu, dispatchMu;
  std::condition_variable cvStart, cvDone;
  std::vector<std::thread> workers;
  bool stop = false;
  uint64_t generation = 0;
  int activeWorkers = 0;
  std::atomic<int> remainingWorkers{0};
  void (*thunk)(void*, int) = nullptr;
  void* ctx = nullptr;
  std::vector<std::exception_ptr> errors;

  // Delegate so ~TeamPool joins any started workers if construction unwinds.
  TeamPool() = default;
  explicit TeamPool(int nWorkers) : TeamPool() {
    workers.reserve((size_t)nWorkers);
    for (int k = 0; k < nWorkers; ++k) {
      try {
        workers.emplace_back([this, k] { workerLoop(k + 1); });
      } catch (const std::system_error&) {
        // run() distributes all logical IDs over the workers we actually got.
        break;
      }
    }
  }
  ~TeamPool() {
    {
      std::lock_guard<std::mutex> lk(mu);
      stop = true;
      ++generation;
    }
    cvStart.notify_all();
    for (auto& th : workers) {
      if (th.joinable()) th.join();
    }
  }
  static bool& threadInPool() {
    static thread_local bool flag = false;
    return flag;
  }
  struct InPoolGuard {
    bool& f;
    bool prev;
    explicit InPoolGuard(bool& ref) : f(ref), prev(ref) { f = true; }
    ~InPoolGuard() { f = prev; }
  };
  void workerLoop(int wid) {
    uint64_t myGen = 0;
    for (;;) {
      int runWorkers = 0;
      void (*myThunk)(void*, int) = nullptr;
      void* myCtx = nullptr;
      {
        std::unique_lock<std::mutex> lk(mu);
        cvStart.wait(lk, [&] { return generation != myGen; });
        if (stop) return;
        myGen = generation;
        runWorkers = activeWorkers;
        myThunk = thunk;
        myCtx = ctx;
      }
      if (wid < runWorkers) {
        try {
          InPoolGuard guard(threadInPool());
          myThunk(myCtx, wid);
        } catch (...) {
          errors[(size_t)wid] = std::current_exception();
        }
        std::lock_guard<std::mutex> lk(mu);
        if (remainingWorkers.fetch_sub(1, std::memory_order_acq_rel) == 1) cvDone.notify_one();
      }
    }
  }
  template <class Fn>
  void run(int P, Fn&& fn) {
    bool& inPool = threadInPool();
    std::fenv_t env;
    if (P <= 1 || workers.empty() || inPool || std::fegetenv(&env) != 0) {
      for (int t = 0; t < P; ++t) fn(t);
      return;
    }
    std::lock_guard<std::mutex> dlk(dispatchMu);
    InPoolGuard guard(inPool);
    const int launch = std::min(P, (int)workers.size() + 1);
    struct State {
      Fn& fn;
      const std::fenv_t& env;
      int P;
      int launch;
    } st{fn, env, P, launch};
    auto call = [](void* p, int tid) {
      auto* s = static_cast<State*>(p);
      // Match a fresh worker's floating-point environment on every dispatch.
      if (tid && std::fesetenv(&s->env) != 0)
        throw std::runtime_error("AF2 worker could not set the floating-point environment");
      for (int t = tid; t < s->P; t += s->launch) s->fn(t);
    };
    {
      std::lock_guard<std::mutex> lk(mu);
      errors.assign((size_t)launch, nullptr);
      thunk = call;
      ctx = &st;
      remainingWorkers.store(launch - 1, std::memory_order_relaxed);
      activeWorkers = launch;
      ++generation;
    }
    cvStart.notify_all();
    try {
      call(&st, 0);
    } catch (...) {
      errors[0] = std::current_exception();
    }
    {
      std::unique_lock<std::mutex> lk(mu);
      cvDone.wait(lk, [&] { return remainingWorkers.load(std::memory_order_acquire) == 0; });
      activeWorkers = 0;
      ctx = nullptr;
      thunk = nullptr;
    }
    std::exception_ptr first;
    for (const auto& e : errors) if (e) { first = e; break; }
    errors.clear();
    if (first) std::rethrow_exception(first);
  }
};

inline TeamPool& globalTeamPool() {
  static TeamPool pool(std::max(0, availPhysicalCpus() - 1));
  return pool;
}

template <class Fn>
inline void runTeam(int P, Fn&& fn) {
  if (P <= 1) {
    if (P == 1) fn(0);
    return;
  }
  globalTeamPool().run(P, std::forward<Fn>(fn));
}

// IEEE-754 hardware sqrt for s >= 0 (or +Inf / NaN), bypassing -fmath-errno's branch in g++ -O3.
inline double sqrtNonNeg(double s) {
#if defined(__SSE2__) && !defined(__CUDACC__)
  return _mm_cvtsd_f64(_mm_sqrt_sd(_mm_setzero_pd(), _mm_set_sd(s)));
#else
  return std::sqrt(s);
#endif
}

inline bool bitEqD(double a, double b) {
  uint64_t ua = 0, ub = 0;
  std::memcpy(&ua, &a, sizeof(double));
  std::memcpy(&ub, &b, sizeof(double));
  return ua == ub;
}

struct DistogramBreaks63 {
  double br2[63];
  DistogramBreaks63() {
    for (int b = 0; b < 63; ++b) {
      const double br = 2.3125 + (21.6875 - 2.3125) * b / 62;
      br2[b] = br * br;
    }
  }
  inline int bin(double d2) const {
    if (!(d2 > br2[0])) return 0;
    if (d2 > br2[62]) return 63;
    int lo = 1, hi = 62;
    while (lo < hi) {
      const int mid = (lo + hi) >> 1;
      if (d2 > br2[mid]) lo = mid + 1;
      else hi = mid;
    }
    return lo;
  }
};

struct PaeBreaks63 {
  double br2[63];
  PaeBreaks63() {
    for (int k = 0; k < 63; ++k) {
      const double br = 31.0 * k / 62;
      br2[k] = br * br;
    }
  }
  inline int bin(double e2) const {
    if (!(e2 > br2[0])) return 0;
    if (e2 > br2[62]) return 63;
    int lo = 1, hi = 62;
    while (lo < hi) {
      const int mid = (lo + hi) >> 1;
      if (e2 > br2[mid]) lo = mid + 1;
      else hi = mid;
    }
    return lo;
  }
};

enum class ClashGridMode : uint8_t { Empty = 0, Dense3D = 1, HashCSR = 2 };

struct ClashCellKey {
  int64_t x = 0, y = 0, z = 0;
};

struct ActiveAtom {
  double x = 0, y = 0, z = 0, rad = 0, resIdx = 0;
  int res = 0;
  uint8_t atom = 0;
};

struct ClashHit {
  uint64_t sortKey = 0;
  int j = 0;
  uint8_t a = 0;
  uint8_t b = 0;
  double d = 0;
  double e = 0;
};

struct ClashGradHit {
  int i = 0, j = 0;
  uint8_t a = 0, b = 0;
  double d = 0;
};

struct WithinGradHit {
  int i = 0;
  uint8_t a = 0, b = 0;
  double g = 0;
};

inline uint64_t clashMix64(uint64_t v) {
  v ^= v >> 30;
  v *= 0xbf58476d1ce4e5b9ULL;
  v ^= v >> 27;
  v *= 0x94d049bb133111ebULL;
  v ^= v >> 31;
  return v;
}

inline uint64_t clashHashKey(int64_t x, int64_t y, int64_t z) {
  uint64_t h = clashMix64((uint64_t)x + 0x9e3779b97f4a7c15ULL);
  h ^= clashMix64((uint64_t)y + 0x517cc1b727220a95ULL + (h << 6) + (h >> 2));
  h ^= clashMix64((uint64_t)z + 0x2545f4914f6cdd1dULL + (h << 6) + (h >> 2));
  return h;
}

inline size_t clashNextPow2(size_t n) {
  size_t p = 1;
  while (p < n) p <<= 1;
  return p;
}

struct GridVoxel {
  int64_t cx = 0, cy = 0, cz = 0;
  uint32_t start = 0, end = 0;
  double minX = 0, maxX = 0, minY = 0, maxY = 0, minZ = 0, maxZ = 0;
};

struct VoxelPairTask {
  uint32_t bA = 0, bB = 0;
  uint64_t cost = 0;
};

struct ClashSpatialGrid {
  static constexpr size_t SOA_PAD = 16;
  ClashGridMode mode = ClashGridMode::Empty;
  double cellSize = 2.11;
  double invCellSize = 1.0 / 2.11;
  double minX = 0, minY = 0, minZ = 0;
  int64_t nx = 0, ny = 0, nz = 0;
  std::vector<uint32_t> cellOffset;
  std::vector<ActiveAtom> cellAtoms;
  std::vector<ClashCellKey> hashKeys;
  std::vector<uint32_t> hashCellId;
  size_t hashMask = 0;

  // SoA buffers (+SOA_PAD zeroed tail for ASan-safe SIMD loads) used by violationLoss / lddtCa hot scans.
  size_t soaCount = 0;
  std::vector<double> px, py, pz, rad, resIdx;
  std::vector<double> qx, qy, qz;
  std::vector<int32_t> res;
  std::vector<uint8_t> atom;
  std::vector<GridVoxel> voxels;
  std::vector<int32_t> denseCellToVox;

  void build(const std::vector<ActiveAtom>& atoms, double h) {
    mode = ClashGridMode::Empty;
    cellSize = h;
    invCellSize = 1.0 / h;
    const size_t n = atoms.size();
    if (n == 0) return;

    double loX = atoms[0].x, hiX = atoms[0].x;
    double loY = atoms[0].y, hiY = atoms[0].y;
    double loZ = atoms[0].z, hiZ = atoms[0].z;
    for (size_t i = 1; i < n; ++i) {
      if (atoms[i].x < loX) loX = atoms[i].x;
      if (atoms[i].x > hiX) hiX = atoms[i].x;
      if (atoms[i].y < loY) loY = atoms[i].y;
      if (atoms[i].y > hiY) hiY = atoms[i].y;
      if (atoms[i].z < loZ) loZ = atoms[i].z;
      if (atoms[i].z > hiZ) hiZ = atoms[i].z;
    }

    const double spanX = (hiX - loX) * invCellSize;
    const double spanY = (hiY - loY) * invCellSize;
    const double spanZ = (hiZ - loZ) * invCellSize;
    bool useDense = false;
    int64_t dnx = 0, dny = 0, dnz = 0;
    if (spanX < (double)CLASH_MAX_DENSE_CELLS && spanY < (double)CLASH_MAX_DENSE_CELLS &&
        spanZ < (double)CLASH_MAX_DENSE_CELLS) {
      dnx = (int64_t)std::floor(spanX) + 1;
      dny = (int64_t)std::floor(spanY) + 1;
      dnz = (int64_t)std::floor(spanZ) + 1;
      if (dnx > 0 && dny > 0 && dnz > 0 && dnx <= CLASH_MAX_DENSE_CELLS && dny <= CLASH_MAX_DENSE_CELLS &&
          dnz <= CLASH_MAX_DENSE_CELLS && dnx * dny <= CLASH_MAX_DENSE_CELLS &&
          dnx * dny * dnz <= CLASH_MAX_DENSE_CELLS) {
        useDense = true;
      }
    }

    std::vector<uint32_t> atomCid(n);
    if (useDense) {
      mode = ClashGridMode::Dense3D;
      minX = loX; minY = loY; minZ = loZ;
      nx = dnx; ny = dny; nz = dnz;
      const size_t nCells = (size_t)(nx * ny * nz);
      cellOffset.assign(nCells + 1, 0);
      for (size_t i = 0; i < n; ++i) {
        int64_t ix = (int64_t)std::floor((atoms[i].x - minX) * invCellSize);
        int64_t iy = (int64_t)std::floor((atoms[i].y - minY) * invCellSize);
        int64_t iz = (int64_t)std::floor((atoms[i].z - minZ) * invCellSize);
        if (ix < 0) ix = 0; else if (ix >= nx) ix = nx - 1;
        if (iy < 0) iy = 0; else if (iy >= ny) iy = ny - 1;
        if (iz < 0) iz = 0; else if (iz >= nz) iz = nz - 1;
        const uint32_t cid = (uint32_t)(((ix * ny) + iy) * nz + iz);
        atomCid[i] = cid;
        ++cellOffset[cid + 1];
      }
      for (size_t c = 0; c < nCells; ++c) cellOffset[c + 1] += cellOffset[c];
      cellAtoms.resize(n);
      for (size_t i = 0; i < n; ++i) cellAtoms[cellOffset[atomCid[i]]++] = atoms[i];
      std::memmove(cellOffset.data() + 1, cellOffset.data(), nCells * sizeof(uint32_t));
      cellOffset[0] = 0;
      return;
    }

    mode = ClashGridMode::HashCSR;
    const size_t cap = clashNextPow2(std::max<size_t>(16, n * 2));
    hashMask = cap - 1;
    hashKeys.resize(cap);
    hashCellId.assign(cap, UINT32_MAX);
    std::vector<uint32_t> counts;
    counts.reserve(n);
    for (size_t i = 0; i < n; ++i) {
      const int64_t ix = (int64_t)std::floor(atoms[i].x * invCellSize);
      const int64_t iy = (int64_t)std::floor(atoms[i].y * invCellSize);
      const int64_t iz = (int64_t)std::floor(atoms[i].z * invCellSize);
      size_t slot = (size_t)clashHashKey(ix, iy, iz) & hashMask;
      uint32_t cid = UINT32_MAX;
      for (;;) {
        const uint32_t cur = hashCellId[slot];
        if (cur == UINT32_MAX) {
          cid = (uint32_t)counts.size();
          hashKeys[slot] = {ix, iy, iz};
          hashCellId[slot] = cid;
          counts.push_back(1);
          break;
        }
        if (hashKeys[slot].x == ix && hashKeys[slot].y == iy && hashKeys[slot].z == iz) {
          cid = cur;
          ++counts[cid];
          break;
        }
        slot = (slot + 1) & hashMask;
      }
      atomCid[i] = cid;
    }
    const size_t nCells = counts.size();
    cellOffset.assign(nCells + 1, 0);
    for (size_t c = 0; c < nCells; ++c) cellOffset[c + 1] = cellOffset[c] + counts[c];
    cellAtoms.resize(n);
    for (size_t i = 0; i < n; ++i) cellAtoms[cellOffset[atomCid[i]]++] = atoms[i];
    std::memmove(cellOffset.data() + 1, cellOffset.data(), nCells * sizeof(uint32_t));
    cellOffset[0] = 0;
  }

  void buildCellsCommon(const double* inX, const double* inY, const double* inZ, size_t n, double h,
                        double loX, double hiX, double loY, double hiY, double loZ, double hiZ,
                        std::vector<uint32_t>& atomCid, std::vector<ClashCellKey>* hashOrderOut) {
    mode = ClashGridMode::Empty;
    cellSize = h;
    invCellSize = 1.0 / h;
    soaCount = n;
    if (n == 0) return;

    const double spanX = (hiX - loX) * invCellSize;
    const double spanY = (hiY - loY) * invCellSize;
    const double spanZ = (hiZ - loZ) * invCellSize;
    bool useDense = false;
    int64_t dnx = 0, dny = 0, dnz = 0;
    if (spanX < (double)CLASH_MAX_DENSE_CELLS && spanY < (double)CLASH_MAX_DENSE_CELLS &&
        spanZ < (double)CLASH_MAX_DENSE_CELLS) {
      dnx = (int64_t)std::floor(spanX) + 1;
      dny = (int64_t)std::floor(spanY) + 1;
      dnz = (int64_t)std::floor(spanZ) + 1;
      if (dnx > 0 && dny > 0 && dnz > 0 && dnx <= CLASH_MAX_DENSE_CELLS && dny <= CLASH_MAX_DENSE_CELLS &&
          dnz <= CLASH_MAX_DENSE_CELLS && dnx * dny <= CLASH_MAX_DENSE_CELLS &&
          dnx * dny * dnz <= CLASH_MAX_DENSE_CELLS) {
        useDense = true;
      }
    }

    atomCid.resize(n);
    if (useDense) {
      mode = ClashGridMode::Dense3D;
      minX = loX; minY = loY; minZ = loZ;
      nx = dnx; ny = dny; nz = dnz;
      const size_t nCells = (size_t)(nx * ny * nz);
      cellOffset.assign(nCells + 1, 0);
      for (size_t i = 0; i < n; ++i) {
        int64_t ix = (int64_t)std::floor((inX[i] - minX) * invCellSize);
        int64_t iy = (int64_t)std::floor((inY[i] - minY) * invCellSize);
        int64_t iz = (int64_t)std::floor((inZ[i] - minZ) * invCellSize);
        if (ix < 0) ix = 0; else if (ix >= nx) ix = nx - 1;
        if (iy < 0) iy = 0; else if (iy >= ny) iy = ny - 1;
        if (iz < 0) iz = 0; else if (iz >= nz) iz = nz - 1;
        const uint32_t cid = (uint32_t)(((ix * ny) + iy) * nz + iz);
        atomCid[i] = cid;
        ++cellOffset[cid + 1];
      }
      for (size_t c = 0; c < nCells; ++c) cellOffset[c + 1] += cellOffset[c];
      return;
    }

    mode = ClashGridMode::HashCSR;
    const size_t cap = clashNextPow2(std::max<size_t>(16, n * 2));
    hashMask = cap - 1;
    hashKeys.resize(cap);
    hashCellId.assign(cap, UINT32_MAX);
    std::vector<uint32_t> counts;
    counts.reserve(n);
    if (hashOrderOut) { hashOrderOut->clear(); hashOrderOut->reserve(n); }
    for (size_t i = 0; i < n; ++i) {
      const int64_t ix = (int64_t)std::floor(inX[i] * invCellSize);
      const int64_t iy = (int64_t)std::floor(inY[i] * invCellSize);
      const int64_t iz = (int64_t)std::floor(inZ[i] * invCellSize);
      size_t slot = (size_t)clashHashKey(ix, iy, iz) & hashMask;
      uint32_t cid = UINT32_MAX;
      for (;;) {
        const uint32_t cur = hashCellId[slot];
        if (cur == UINT32_MAX) {
          cid = (uint32_t)counts.size();
          hashKeys[slot] = {ix, iy, iz};
          hashCellId[slot] = cid;
          counts.push_back(1);
          if (hashOrderOut) hashOrderOut->push_back({ix, iy, iz});
          break;
        }
        if (hashKeys[slot].x == ix && hashKeys[slot].y == iy && hashKeys[slot].z == iz) {
          cid = cur;
          ++counts[cid];
          break;
        }
        slot = (slot + 1) & hashMask;
      }
      atomCid[i] = cid;
    }
    const size_t nCells = counts.size();
    cellOffset.assign(nCells + 1, 0);
    for (size_t c = 0; c < nCells; ++c) cellOffset[c + 1] = cellOffset[c] + counts[c];
  }

  void buildClashSoa(const double* inX, const double* inY, const double* inZ,
                     const double* inRad, const double* resIndex, const uint32_t* resStart, int L,
                     const uint8_t* inAtom, size_t n, double h,
                     double loX, double hiX, double loY, double hiY, double loZ, double hiZ) {
    std::vector<uint32_t> atomCid;
    buildCellsCommon(inX, inY, inZ, n, h, loX, hiX, loY, hiY, loZ, hiZ, atomCid, nullptr);
    if (n == 0) return;
    const size_t nPad = n + SOA_PAD;
    px.resize(nPad); py.resize(nPad); pz.resize(nPad);
    rad.resize(nPad); resIdx.resize(nPad); res.resize(nPad); atom.resize(nPad);
    double* __restrict__ pPx = px.data();
    double* __restrict__ pPy = py.data();
    double* __restrict__ pPz = pz.data();
    double* __restrict__ pRad = rad.data();
    double* __restrict__ pRidx = resIdx.data();
    int32_t* __restrict__ pRes = res.data();
    uint8_t* __restrict__ pAtom = atom.data();
    uint32_t* __restrict__ cOff = cellOffset.data();
    const uint32_t* __restrict__ aCid = atomCid.data();
    for (int i = 0; i < L; ++i) {
      const uint32_t aBeg = resStart[i], aEnd = resStart[i + 1];
      const double ri = resIndex[i];
      for (uint32_t ai = aBeg; ai < aEnd; ++ai) {
        const uint32_t dst = cOff[aCid[ai]]++;
        pPx[dst] = inX[ai]; pPy[dst] = inY[ai]; pPz[dst] = inZ[ai];
        pRad[dst] = inRad[ai]; pRidx[dst] = ri;
        pRes[dst] = i; pAtom[dst] = inAtom[ai];
      }
    }
    const size_t nCells = cellOffset.size() - 1;
    std::memmove(cOff + 1, cOff, nCells * sizeof(uint32_t));
    cOff[0] = 0;
    std::fill_n(pPx + n, SOA_PAD, 0.0);
    std::fill_n(pPy + n, SOA_PAD, 0.0);
    std::fill_n(pPz + n, SOA_PAD, 0.0);
    std::fill_n(pRad + n, SOA_PAD, 0.0);
    std::fill_n(pRidx + n, SOA_PAD, 0.0);
    std::fill_n(pRes + n, SOA_PAD, 0);
    std::fill_n(pAtom + n, SOA_PAD, (uint8_t)0);
  }

  void buildLddtSoa(const double* inTx, const double* inTy, const double* inTz,
                    const double* inPx, const double* inPy, const double* inPz, const int32_t* inRes,
                    size_t n, double h,
                    double loX, double hiX, double loY, double hiY, double loZ, double hiZ,
                    bool buildVoxels) {
    std::vector<uint32_t> atomCid;
    std::vector<ClashCellKey> hashOrder;
    buildCellsCommon(inTx, inTy, inTz, n, h, loX, hiX, loY, hiY, loZ, hiZ, atomCid,
                     buildVoxels ? &hashOrder : nullptr);
    if (n == 0) return;
    const size_t nPad = n + SOA_PAD;
    px.resize(nPad); py.resize(nPad); pz.resize(nPad);
    qx.resize(nPad); qy.resize(nPad); qz.resize(nPad);
    res.resize(nPad);
    for (size_t i = 0; i < n; ++i) {
      const uint32_t dst = cellOffset[atomCid[i]]++;
      px[dst] = inTx[i]; py[dst] = inTy[i]; pz[dst] = inTz[i];
      qx[dst] = inPx[i]; qy[dst] = inPy[i]; qz[dst] = inPz[i];
      res[dst] = inRes[i];
    }
    const size_t nCells = cellOffset.size() - 1;
    std::memmove(cellOffset.data() + 1, cellOffset.data(), nCells * sizeof(uint32_t));
    cellOffset[0] = 0;
    std::fill_n(px.data() + n, SOA_PAD, 0.0);
    std::fill_n(py.data() + n, SOA_PAD, 0.0);
    std::fill_n(pz.data() + n, SOA_PAD, 0.0);
    std::fill_n(qx.data() + n, SOA_PAD, 0.0);
    std::fill_n(qy.data() + n, SOA_PAD, 0.0);
    std::fill_n(qz.data() + n, SOA_PAD, 0.0);
    std::fill_n(res.data() + n, SOA_PAD, -1);

    if (!buildVoxels) return;
    voxels.clear();
    if (mode == ClashGridMode::Dense3D) {
      denseCellToVox.assign(nCells, -1);
      voxels.reserve(std::min(nCells, n));
      for (int64_t ix = 0; ix < nx; ++ix) {
        for (int64_t iy = 0; iy < ny; ++iy) {
          const int64_t xyBase = (ix * ny + iy) * nz;
          for (int64_t iz = 0; iz < nz; ++iz) {
            const size_t cid = (size_t)(xyBase + iz);
            const uint32_t b = cellOffset[cid], e = cellOffset[cid + 1];
            if (b == e) continue;
            denseCellToVox[cid] = (int32_t)voxels.size();
            double bx0 = px[b], bx1 = px[b], by0 = py[b], by1 = py[b], bz0 = pz[b], bz1 = pz[b];
            for (uint32_t k = b + 1; k < e; ++k) {
              if (px[k] < bx0) bx0 = px[k];
              if (px[k] > bx1) bx1 = px[k];
              if (py[k] < by0) by0 = py[k];
              if (py[k] > by1) by1 = py[k];
              if (pz[k] < bz0) bz0 = pz[k];
              if (pz[k] > bz1) bz1 = pz[k];
            }
            voxels.push_back({ix, iy, iz, b, e, bx0, bx1, by0, by1, bz0, bz1});
          }
        }
      }
    } else {
      voxels.reserve(nCells);
      for (size_t cid = 0; cid < nCells; ++cid) {
        const uint32_t b = cellOffset[cid], e = cellOffset[cid + 1];
        double bx0 = px[b], bx1 = px[b], by0 = py[b], by1 = py[b], bz0 = pz[b], bz1 = pz[b];
        for (uint32_t k = b + 1; k < e; ++k) {
          if (px[k] < bx0) bx0 = px[k];
          if (px[k] > bx1) bx1 = px[k];
          if (py[k] < by0) by0 = py[k];
          if (py[k] > by1) by1 = py[k];
          if (pz[k] < bz0) bz0 = pz[k];
          if (pz[k] > bz1) bz1 = pz[k];
        }
        voxels.push_back({hashOrder[cid].x, hashOrder[cid].y, hashOrder[cid].z, b, e, bx0, bx1, by0, by1, bz0, bz1});
      }
    }
  }

  inline int32_t lookupHashCell(int64_t ix, int64_t iy, int64_t iz) const {
    size_t slot = (size_t)clashHashKey(ix, iy, iz) & hashMask;
    for (;;) {
      const uint32_t cur = hashCellId[slot];
      if (cur == UINT32_MAX) return -1;
      if (hashKeys[slot].x == ix && hashKeys[slot].y == iy && hashKeys[slot].z == iz) return (int32_t)cur;
      slot = (slot + 1) & hashMask;
    }
  }

  template <class Fn>
  inline void forEachNeighborCell(double x, double y, double z, Fn&& fn) const {
    if (mode == ClashGridMode::Empty) return;
    if (mode == ClashGridMode::Dense3D) {
      const int64_t cx = (int64_t)std::floor((x - minX) * invCellSize);
      const int64_t cy = (int64_t)std::floor((y - minY) * invCellSize);
      const int64_t cz = (int64_t)std::floor((z - minZ) * invCellSize);
      const int64_t x0 = std::max<int64_t>(0, cx - 1), x1 = std::min<int64_t>(nx - 1, cx + 1);
      const int64_t y0 = std::max<int64_t>(0, cy - 1), y1 = std::min<int64_t>(ny - 1, cy + 1);
      const int64_t z0 = std::max<int64_t>(0, cz - 1), z1 = std::min<int64_t>(nz - 1, cz + 1);
      if (x0 > x1 || y0 > y1 || z0 > z1) return;
      for (int64_t ix = x0; ix <= x1; ++ix) {
        const int64_t xBase = ix * ny;
        for (int64_t iy = y0; iy <= y1; ++iy) {
          const int64_t xyBase = (xBase + iy) * nz;
          // Cells (ix, iy, z0..z1) are contiguous in cellOffset/cellAtoms: 9 merged slices instead of 27 lookups.
          const uint32_t b = cellOffset[(size_t)(xyBase + z0)];
          const uint32_t e = cellOffset[(size_t)(xyBase + z1 + 1)];
          if (b < e) fn(b, e);
        }
      }
      return;
    }
    const int64_t cx = (int64_t)std::floor(x * invCellSize);
    const int64_t cy = (int64_t)std::floor(y * invCellSize);
    const int64_t cz = (int64_t)std::floor(z * invCellSize);
    for (int64_t dx = -1; dx <= 1; ++dx)
      for (int64_t dy = -1; dy <= 1; ++dy)
        for (int64_t dz = -1; dz <= 1; ++dz) {
          const int32_t cid = lookupHashCell(cx + dx, cy + dy, cz + dz);
          if (cid >= 0) {
            const uint32_t b = cellOffset[(size_t)cid], e = cellOffset[(size_t)cid + 1];
            if (b < e) fn(b, e);
          }
        }
  }
};

// ---------------------------------------------------------------------------------------------------
// Runtime x86-64 AVX-512F / AVX2 SIMD kernels (0-ULP bit-exact, FMA-contraction matched) for
// ClashSpatialGrid / violationLoss / lddtCa.
// With a host object (LF_GRAD_AF2_LOSS_HOST=1), only grad/af2loss_host.cpp compiles the ISA-specific
// definitions while CUDA/C++ callers see declarations only. Standalone callers keep header-only mode.
// ---------------------------------------------------------------------------------------------------
#define AF2LOSS_CLASH_SIMD_DISPATCH_API 1

#if defined(LF_GRAD_AF2_LOSS_HOST) && LF_GRAD_AF2_LOSS_HOST && !defined(LF_GRAD_AF2_LOSS_HOST_IMPL)
#define AF2LOSS_HOST_DECL_ONLY 1
#else
#define AF2LOSS_HOST_DECL_ONLY 0
#endif

#if defined(LF_GRAD_AF2_LOSS_HOST_IMPL)
#define AF2LOSS_HOST_API
#else
#define AF2LOSS_HOST_API inline
#endif

#if AF2LOSS_HOST_DECL_ONLY
int& clashGridSimdOverride() noexcept;
const char* clashGridDispatchTier() noexcept;
const char* fapeDispatchTier() noexcept;
double softmaxXentCoreOverwrite(const double* logits, int K, int label, double scale, double* g);
double softmaxXentCoreAccum(const double* logits, int K, int label, double scale, double* g);
#else
#if !defined(__CUDACC__) && (defined(__x86_64__) || defined(_M_X64)) && \
    ((defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 7) || (defined(__clang__) && __clang_major__ >= 10))
#define AF2LOSS_CLASH_SIMD_RUNTIME 1
#else
#define AF2LOSS_CLASH_SIMD_RUNTIME 0
#endif

// Test override knob: -1 = auto, 0 = forced scalar, 1 = forced AVX2, 2 = forced AVX-512F.
AF2LOSS_HOST_API int& clashGridSimdOverride() noexcept {
  static int ov = -1;
  return ov;
}

static inline double distSq3EpsScalarProbe(double eps, double d0, double d1, double d2) noexcept {
  double s = eps;
  s += d0 * d0;
  s += d1 * d1;
  s += d2 * d2;
  return s;
}

// Detect once whether scalar `s = eps; s += d0*d0; s += d1*d1; s += d2*d2;` contracts into FMA in this TU.
// Uses two eps values that separate FMA from separate mul+add across all four IEEE-754 rounding modes.
static inline bool probeDistSq3EpsFma() noexcept {
  const double d0 = 1.0 + 3.0 * 0x1p-27;
  const double epsA = 2.0 * 0x1p-54;
  const double epsB = 3.0 * 0x1p-54;
  volatile double vd0 = d0, vzero = 0.0, veA = epsA, veB = epsB;
  const double rA = distSq3EpsScalarProbe(veA, vd0, vzero, vzero);
  const double rB = distSq3EpsScalarProbe(veB, vd0, vzero, vzero);
  const double fmaA = std::fma(vd0, vd0, veA);
  const double fmaB = std::fma(vd0, vd0, veB);
  volatile double p0 = vd0 * vd0;
  const double sepA = veA + p0;
  const double sepB = veB + p0;
  return (rA == fmaA && rB == fmaB) && (rA != sepA || rB != sepB);
}

static inline bool distSq3EpsUsesFma() noexcept {
  static const bool uses = probeDistSq3EpsFma();
  return uses;
}

static inline double fapeDot3ScalarProbe(double a, double b, double c, double d, double e, double f) noexcept {
  return a * b + c * d + e * f;
}

static inline double fapeSq3EpsScalarProbe(double d0, double d1, double d2, double eps) noexcept {
  return d0 * d0 + d1 * d1 + d2 * d2 + eps;
}

static inline double fapeAccScalarProbe(double acc, double v, double g) noexcept {
  acc += v * g;
  return acc;
}

// Detect once whether scalar FAPE/PAE multiply-add expressions undergo FMA contraction.
// Under -ffp-contract=fast (default with -mfma), a*b + c*d + e*f can contract as either
// fma(e, f, fma(c, d, a*b)) or fma(e, f, fma(a, b, c*d)) differently at different call sites
// inside the same TU, so FAPE/PAE SIMD only dispatches when scalar evaluation uses strict
// IEEE-754 separate multiply+add (portable -O2, -ffp-contract=off, -mno-fma, host TU).
static inline bool probeFapeUsesFma() noexcept {
  const double a1 = 1.0 + 3.0 * 0x1p-27, b1 = 1.0 + 5.0 * 0x1p-27;
  const double c1 = 1.0 + 1.0 * 0x1p-27, d1 = 1.0 + 5.0 * 0x1p-27;
  const double e1 = 1.0 + 7.0 * 0x1p-27, f1 = 1.0 + 3.0 * 0x1p-27;
  volatile double va1 = a1, vb1 = b1, vc1 = c1, vd1 = d1, ve1 = e1, vf1 = f1, vz = 0.0;
  const double g1 = fapeDot3ScalarProbe(va1, vb1, vc1, vd1, vz, vz);
  const double g2 = fapeDot3ScalarProbe(vc1, vd1, va1, vb1, vz, vz);
  const double g3 = fapeDot3ScalarProbe(va1, vb1, vc1, vd1, ve1, vf1);
  volatile double p1 = va1 * vb1, p2 = vc1 * vd1, p3 = ve1 * vf1;
  volatile double p12 = p1 + p2;
  const double sep12 = p12;
  const double sep123 = p12 + p3;

  const double d0 = 1.0 + 3.0 * 0x1p-27;
  const double epsA = 2.0 * 0x1p-54, epsB = 3.0 * 0x1p-54;
  volatile double vd0 = d0, veA = epsA, veB = epsB;
  const double accA = fapeAccScalarProbe(veA, vd0, vd0);
  const double accB = fapeAccScalarProbe(veB, vd0, vd0);
  volatile double q0 = vd0 * vd0;
  const double accSepA = veA + q0, accSepB = veB + q0;

  const double sqG = fapeSq3EpsScalarProbe(va1, vc1, ve1, veA);
  volatile double sqP1 = va1 * va1, sqP2 = vc1 * vc1, sqP3 = ve1 * ve1;
  volatile double sq12 = sqP1 + sqP2;
  volatile double sq123 = sq12 + sqP3;
  const double sqSep = sq123 + veA;

  const bool isStrictSep = (g1 == sep12 && g2 == sep12 && g3 == sep123 &&
                            accA == accSepA && accB == accSepB && sqG == sqSep);
  return !isStrictSep;
}

static inline bool fapeUsesFma() noexcept {
  static const bool uses = probeFapeUsesFma();
  return uses;
}

static inline int hwClashGridSimdMode() noexcept {
#if !defined(__CUDACC__) && (defined(__x86_64__) || defined(_M_X64))
#if defined(__AVX512F__) && defined(__AVX2__) && defined(__FMA__) && defined(__POPCNT__)
  return 2;
#elif AF2LOSS_CLASH_SIMD_RUNTIME
  static const int mode = []() noexcept {
#if defined(__GNUC__) && !defined(__clang__)
    __builtin_cpu_init();
#endif
    return (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx2") &&
            __builtin_cpu_supports("fma") && __builtin_cpu_supports("popcnt"))
               ? 2
               : (__builtin_cpu_supports("avx2") ? 1 : 0);
  }();
  return mode;
#elif defined(__AVX2__)
  return 1;
#else
  return 0;
#endif
#else
  return 0;
#endif
}

static inline bool hwClashGridHasFma() noexcept {
#if !defined(__CUDACC__) && (defined(__x86_64__) || defined(_M_X64))
#if defined(__FMA__) || defined(__AVX512F__)
  return true;
#elif AF2LOSS_CLASH_SIMD_RUNTIME
  static const bool has = []() noexcept {
#if defined(__GNUC__) && !defined(__clang__)
    __builtin_cpu_init();
#endif
    return __builtin_cpu_supports("fma") != 0;
  }();
  return has;
#else
  return false;
#endif
#else
  return false;
#endif
}

static inline int activeClashGridSimdMode() noexcept {
  const int hw = hwClashGridSimdMode();
  const int ov = clashGridSimdOverride();
  if (ov == 0) return 0;
  if (ov == 1) return hw >= 1 ? 1 : 0;
  if (ov == 2) return hw >= 2 ? 2 : (hw >= 1 ? 1 : 0);
  return hw;
}

AF2LOSS_HOST_API const char* clashGridDispatchTier() noexcept {
  const int simdMode = activeClashGridSimdMode();
#if !defined(__CUDACC__) && (defined(__x86_64__) || defined(_M_X64)) && \
    (AF2LOSS_CLASH_SIMD_RUNTIME || (defined(__AVX512F__) && defined(__AVX2__) && defined(__FMA__) && defined(__POPCNT__)))
  if (simdMode == 2) return "AVX-512F";
#endif
#if !defined(__CUDACC__) && (defined(__x86_64__) || defined(_M_X64)) && \
    (AF2LOSS_CLASH_SIMD_RUNTIME || defined(__AVX2__))
  if (simdMode == 1) {
#if AF2LOSS_CLASH_SIMD_RUNTIME || (defined(__AVX2__) && defined(__FMA__))
    if (distSq3EpsUsesFma() && hwClashGridHasFma()) return "AVX2+FMA";
#endif
    return "AVX2";
  }
#endif
  (void)simdMode;
  return "scalar";
}

AF2LOSS_HOST_API const char* fapeDispatchTier() noexcept {
  const int simdMode = activeClashGridSimdMode();
  if (fapeUsesFma()) return "scalar";
#if !defined(__CUDACC__) && (defined(__x86_64__) || defined(_M_X64)) && \
    (AF2LOSS_CLASH_SIMD_RUNTIME || (defined(__AVX512F__) && defined(__AVX2__) && defined(__FMA__) && defined(__POPCNT__)))
  if (simdMode == 2) return "AVX-512F";
#endif
#if !defined(__CUDACC__) && (defined(__x86_64__) || defined(_M_X64)) && \
    (AF2LOSS_CLASH_SIMD_RUNTIME || defined(__AVX2__))
  if (simdMode == 1) return "AVX2";
#endif
  (void)simdMode;
  return "scalar";
}

// Scalar reference clash slice scanner over SoA arrays.
static inline void clashScanSliceScalar(
    double pax, double pay, double paz, double par, double ri, double riNext,
    uint8_t paAtom, bool paIsSg, bool paIsC, uint8_t cysSgAtom,
    uint32_t cBeg, uint32_t cEnd,
    const double* __restrict__ gPx, const double* __restrict__ gPy, const double* __restrict__ gPz,
    const double* __restrict__ gRad, const double* __restrict__ gResIdx,
    const int32_t* __restrict__ gRes, const uint8_t* __restrict__ gAtom,
    std::vector<ClashHit>& resHits) {
  for (uint32_t ci = cBeg; ci < cEnd; ++ci) {
    const double qResIdx = gResIdx[ci];
    if (!(ri < qResIdx)) continue;
    const uint8_t qAtom = gAtom[ci];
    if (paIsSg && qAtom == cysSgAtom) continue;
    if (paIsC && riNext == qResIdx && qAtom == 0) continue;
    const double rCut = par + gRad[ci] - 1.5;
    if (!(rCut > 0.0)) continue;
    const double d0 = pax - gPx[ci];
    const double d1 = pay - gPy[ci];
    const double d2 = paz - gPz[ci];
    double sDist = 1e-10; sDist += d0 * d0; sDist += d1 * d1; sDist += d2 * d2;
    const double rSup = rCut + 1e-6;
    if (sDist >= rSup * rSup) continue;
    const double d = sqrtNonNeg(sDist);
    const double e = rCut - d;
    if (e <= 0.0) continue;
    const int qRes = gRes[ci];
    const uint64_t key = ((uint64_t)(uint32_t)qRes << 8) | ((uint64_t)paAtom << 4) | (uint64_t)qAtom;
    resHits.push_back({key, qRes, paAtom, qAtom, d, e});
  }
}

#if !defined(__CUDACC__) && (defined(__x86_64__) || defined(_M_X64)) && \
    (AF2LOSS_CLASH_SIMD_RUNTIME || (defined(__AVX512F__) && defined(__AVX2__) && defined(__FMA__) && defined(__POPCNT__)))
template <int FmaMode>
#if AF2LOSS_CLASH_SIMD_RUNTIME
#if defined(__clang__)
__attribute__((target("avx512f,avx2,fma,popcnt")))
#else
__attribute__((target("avx512f,avx2,fma,popcnt"), optimize("fp-contract=off")))
#endif
#endif
static inline void clashScanRangeAvx512(
    const ClashSpatialGrid& grid,
    int i0, int i1,
    const uint32_t* __restrict__ resStart,
    const double* __restrict__ resIndex,
    const double* __restrict__ qPx, const double* __restrict__ qPy, const double* __restrict__ qPz,
    const double* __restrict__ qRad, const uint8_t* __restrict__ qAtom,
    uint8_t cysSgAtom,
    double& sOut,
    std::vector<ClashGradHit>* gOut,
    std::vector<ClashHit>& resHits) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  if (grid.mode == ClashGridMode::Empty) return;
  const double* __restrict__ gPx = grid.px.data();
  const double* __restrict__ gPy = grid.py.data();
  const double* __restrict__ gPz = grid.pz.data();
  const double* __restrict__ gRad = grid.rad.data();
  const double* __restrict__ gResIdx = grid.resIdx.data();
  const int32_t* __restrict__ gRes = grid.res.data();
  const uint8_t* __restrict__ gAtom = grid.atom.data();
  const uint32_t* __restrict__ cellOffset = grid.cellOffset.data();

  const __m512d v1p5 = _mm512_set1_pd(1.5), vZero = _mm512_setzero_pd();
  const __m512d vEps = _mm512_set1_pd(1e-10), v1e6 = _mm512_set1_pd(1e-6);
  const __m256d h1p5 = _mm256_set1_pd(1.5), hZero = _mm256_setzero_pd();
  const __m256d hEps = _mm256_set1_pd(1e-10), h1e6 = _mm256_set1_pd(1e-6);
  const bool isDense = (grid.mode == ClashGridMode::Dense3D);
  const double minX = grid.minX, minY = grid.minY, minZ = grid.minZ, invH = grid.invCellSize;
  const int64_t nx = grid.nx, ny = grid.ny, nz = grid.nz;

#define AF2_CLASH_SLICE_512(CBEG, CEND)                                                                             \
  do {                                                                                                              \
    const uint32_t len_ = (CEND) - (CBEG);                                                                          \
    if (len_ <= 4u) {                                                                                               \
      const int laneM_ = (1 << len_) - 1;                                                                           \
      const __m256d vQri_ = _mm256_loadu_pd(gResIdx + (CBEG));                                                      \
      int m_ = _mm256_movemask_pd(_mm256_cmp_pd(hRi, vQri_, _CMP_LT_OQ)) & laneM_;                                  \
      if (m_ != 0) {                                                                                                \
        const __m256d vRCut_ = _mm256_sub_pd(_mm256_add_pd(hPar, _mm256_loadu_pd(gRad + (CBEG))), h1p5);            \
        m_ &= _mm256_movemask_pd(_mm256_cmp_pd(vRCut_, hZero, _CMP_GT_OQ));                                         \
        if (m_ != 0) {                                                                                              \
          const __m256d d0_ = _mm256_sub_pd(hPax, _mm256_loadu_pd(gPx + (CBEG)));                                   \
          const __m256d d1_ = _mm256_sub_pd(hPay, _mm256_loadu_pd(gPy + (CBEG)));                                   \
          const __m256d d2_ = _mm256_sub_pd(hPaz, _mm256_loadu_pd(gPz + (CBEG)));                                   \
          __m256d sDist_;                                                                                           \
          if constexpr (FmaMode == 1) {                                                                             \
            sDist_ = _mm256_fmadd_pd(d2_, d2_, _mm256_fmadd_pd(d1_, d1_, _mm256_fmadd_pd(d0_, d0_, hEps)));         \
          } else {                                                                                                  \
            sDist_ = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(hEps, _mm256_mul_pd(d0_, d0_)),                      \
                                                 _mm256_mul_pd(d1_, d1_)),                                          \
                                   _mm256_mul_pd(d2_, d2_));                                                        \
          }                                                                                                         \
          const __m256d rSup_ = _mm256_add_pd(vRCut_, h1e6);                                                        \
          m_ &= _mm256_movemask_pd(_mm256_cmp_pd(sDist_, _mm256_mul_pd(rSup_, rSup_), _CMP_LT_OQ));                 \
          if (m_ != 0) {                                                                                            \
            const __m256d vd_ = _mm256_sqrt_pd(sDist_);                                                             \
            const __m256d ve_ = _mm256_sub_pd(vRCut_, vd_);                                                         \
            m_ &= _mm256_movemask_pd(_mm256_cmp_pd(ve_, hZero, _CMP_GT_OQ));                                        \
            if (m_ != 0) {                                                                                          \
              alignas(32) double dArr_[4], eArr_[4];                                                                \
              _mm256_store_pd(dArr_, vd_);                                                                          \
              _mm256_store_pd(eArr_, ve_);                                                                          \
              uint32_t bits_ = (uint32_t)m_;                                                                        \
              while (bits_) {                                                                                       \
                const int ln_ = __builtin_ctz(bits_);                                                               \
                bits_ &= bits_ - 1u;                                                                                \
                const uint32_t idx_ = (CBEG) + (uint32_t)ln_;                                                       \
                const uint8_t qAtom_ = gAtom[idx_];                                                                 \
                if (paIsSg && qAtom_ == cysSgAtom) continue;                                                        \
                if (paIsC && riNext == gResIdx[idx_] && qAtom_ == 0) continue;                                      \
                const int qRes_ = gRes[idx_];                                                                       \
                const uint64_t key_ = ((uint64_t)(uint32_t)qRes_ << 8) | ((uint64_t)paAtom << 4) | (uint64_t)qAtom_; \
                resHits.push_back({key_, qRes_, paAtom, qAtom_, dArr_[ln_], eArr_[ln_]});                           \
              }                                                                                                     \
            }                                                                                                       \
          }                                                                                                         \
        }                                                                                                           \
      }                                                                                                             \
    } else {                                                                                                        \
      for (uint32_t ci_ = (CBEG); ci_ < (CEND); ci_ += 8u) {                                                        \
        const uint32_t rem_ = (CEND) - ci_;                                                                         \
        const __mmask8 laneM_ = (rem_ >= 8u) ? (__mmask8)0xFFu : (__mmask8)((1u << rem_) - 1u);                     \
        const __m512d vQri_ = _mm512_loadu_pd(gResIdx + ci_);                                                       \
        __mmask8 m_ = _mm512_mask_cmp_pd_mask(laneM_, vRi, vQri_, _CMP_LT_OQ);                                      \
        if (m_ == 0u) continue;                                                                                     \
        const __m512d vRCut_ = _mm512_sub_pd(_mm512_add_pd(vPar, _mm512_loadu_pd(gRad + ci_)), v1p5);               \
        m_ = _mm512_mask_cmp_pd_mask(m_, vRCut_, vZero, _CMP_GT_OQ);                                                \
        if (m_ == 0u) continue;                                                                                     \
        const __m512d d0_ = _mm512_sub_pd(vPax, _mm512_loadu_pd(gPx + ci_));                                        \
        const __m512d d1_ = _mm512_sub_pd(vPay, _mm512_loadu_pd(gPy + ci_));                                        \
        const __m512d d2_ = _mm512_sub_pd(vPaz, _mm512_loadu_pd(gPz + ci_));                                        \
        __m512d sDist_;                                                                                             \
        if constexpr (FmaMode == 1) {                                                                               \
          sDist_ = _mm512_fmadd_pd(d2_, d2_, _mm512_fmadd_pd(d1_, d1_, _mm512_fmadd_pd(d0_, d0_, vEps)));           \
        } else {                                                                                                    \
          sDist_ = _mm512_add_pd(_mm512_add_pd(_mm512_add_pd(vEps, _mm512_mul_pd(d0_, d0_)),                        \
                                               _mm512_mul_pd(d1_, d1_)),                                            \
                                 _mm512_mul_pd(d2_, d2_));                                                          \
        }                                                                                                           \
        const __m512d rSup_ = _mm512_add_pd(vRCut_, v1e6);                                                          \
        m_ = _mm512_mask_cmp_pd_mask(m_, sDist_, _mm512_mul_pd(rSup_, rSup_), _CMP_LT_OQ);                          \
        if (m_ == 0u) continue;                                                                                     \
        const __m512d vd_ = _mm512_maskz_sqrt_pd(m_, sDist_);                                                       \
        const __m512d ve_ = _mm512_sub_pd(vRCut_, vd_);                                                             \
        m_ = _mm512_mask_cmp_pd_mask(m_, ve_, vZero, _CMP_GT_OQ);                                                   \
        if (m_ == 0u) continue;                                                                                     \
        alignas(64) double dArr_[8], eArr_[8];                                                                      \
        _mm512_store_pd(dArr_, vd_);                                                                                \
        _mm512_store_pd(eArr_, ve_);                                                                                \
        uint32_t bits_ = (uint32_t)m_;                                                                              \
        while (bits_) {                                                                                             \
          const int ln_ = __builtin_ctz(bits_);                                                                     \
          bits_ &= bits_ - 1u;                                                                                      \
          const uint32_t idx_ = ci_ + (uint32_t)ln_;                                                                \
          const uint8_t qAtom_ = gAtom[idx_];                                                                       \
          if (paIsSg && qAtom_ == cysSgAtom) continue;                                                              \
          if (paIsC && riNext == gResIdx[idx_] && qAtom_ == 0) continue;                                            \
          const int qRes_ = gRes[idx_];                                                                             \
          const uint64_t key_ = ((uint64_t)(uint32_t)qRes_ << 8) | ((uint64_t)paAtom << 4) | (uint64_t)qAtom_;      \
          resHits.push_back({key_, qRes_, paAtom, qAtom_, dArr_[ln_], eArr_[ln_]});                                 \
        }                                                                                                           \
      }                                                                                                             \
    }                                                                                                               \
  } while (0)

  double s = 0.0;
  for (int i = i0; i < i1; ++i) {
    resHits.clear();
    const uint32_t aBeg = resStart[i], aEnd = resStart[i + 1];
    if (aBeg == aEnd) continue;
    const double ri = resIndex[i];
    const double riNext = ri + 1.0;
    const __m512d vRi = _mm512_set1_pd(ri);
    const __m256d hRi = _mm256_set1_pd(ri);
    for (uint32_t ai = aBeg; ai < aEnd; ++ai) {
      const uint8_t paAtom = qAtom[ai];
      const bool paIsSg = (paAtom == cysSgAtom);
      const bool paIsC = (paAtom == 2);
      const double pax = qPx[ai], pay = qPy[ai], paz = qPz[ai], par = qRad[ai];
      const __m512d vPax = _mm512_set1_pd(pax), vPay = _mm512_set1_pd(pay), vPaz = _mm512_set1_pd(paz);
      const __m512d vPar = _mm512_set1_pd(par);
      const __m256d hPax = _mm256_set1_pd(pax), hPay = _mm256_set1_pd(pay), hPaz = _mm256_set1_pd(paz);
      const __m256d hPar = _mm256_set1_pd(par);
      if (isDense) {
        const int64_t cx = (int64_t)std::floor((pax - minX) * invH);
        const int64_t cy = (int64_t)std::floor((pay - minY) * invH);
        const int64_t cz = (int64_t)std::floor((paz - minZ) * invH);
        const int64_t x0 = std::max<int64_t>(0, cx - 1), x1 = std::min<int64_t>(nx - 1, cx + 1);
        const int64_t y0 = std::max<int64_t>(0, cy - 1), y1 = std::min<int64_t>(ny - 1, cy + 1);
        const int64_t z0 = std::max<int64_t>(0, cz - 1), z1 = std::min<int64_t>(nz - 1, cz + 1);
        if (x0 <= x1 && y0 <= y1 && z0 <= z1) {
          for (int64_t ix = x0; ix <= x1; ++ix) {
            const int64_t xBase = ix * ny;
            for (int64_t iy = y0; iy <= y1; ++iy) {
              const int64_t xyBase = (xBase + iy) * nz;
              const uint32_t b = cellOffset[(size_t)(xyBase + z0)];
              const uint32_t e = cellOffset[(size_t)(xyBase + z1 + 1)];
              if (b < e) { AF2_CLASH_SLICE_512(b, e); }
            }
          }
        }
      } else {
        const int64_t cx = (int64_t)std::floor(pax * invH);
        const int64_t cy = (int64_t)std::floor(pay * invH);
        const int64_t cz = (int64_t)std::floor(paz * invH);
        for (int64_t dx = -1; dx <= 1; ++dx)
          for (int64_t dy = -1; dy <= 1; ++dy)
            for (int64_t dz = -1; dz <= 1; ++dz) {
              const int32_t cid = grid.lookupHashCell(cx + dx, cy + dy, cz + dz);
              if (cid >= 0) {
                const uint32_t b = cellOffset[(size_t)cid], e = cellOffset[(size_t)cid + 1];
                if (b < e) { AF2_CLASH_SLICE_512(b, e); }
              }
            }
      }
    }
    if (!resHits.empty()) {
      if (resHits.size() > 1) {
        std::sort(resHits.begin(), resHits.end(),
                  [](const ClashHit& u, const ClashHit& v) { return u.sortKey < v.sortKey; });
      }
      for (const ClashHit& hHit : resHits) {
        s += hHit.e;
        if (gOut) gOut->push_back({i, hHit.j, hHit.a, hHit.b, hHit.d});
      }
    }
  }
#undef AF2_CLASH_SLICE_512
  sOut = s;
}
#endif

#if !defined(__CUDACC__) && (defined(__x86_64__) || defined(_M_X64)) && \
    (AF2LOSS_CLASH_SIMD_RUNTIME || defined(__AVX2__))
#if AF2LOSS_CLASH_SIMD_RUNTIME
#if defined(__clang__)
__attribute__((target("avx2")))
#else
__attribute__((target("avx2"), optimize("fp-contract=off")))
#endif
#endif
static inline void clashScanRangeAvx2NoFma(
    const ClashSpatialGrid& grid,
    int i0, int i1,
    const uint32_t* __restrict__ resStart,
    const double* __restrict__ resIndex,
    const double* __restrict__ qPx, const double* __restrict__ qPy, const double* __restrict__ qPz,
    const double* __restrict__ qRad, const uint8_t* __restrict__ qAtom,
    uint8_t cysSgAtom,
    double& sOut,
    std::vector<ClashGradHit>* gOut,
    std::vector<ClashHit>& resHits) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  if (grid.mode == ClashGridMode::Empty) return;
  const double* __restrict__ gPx = grid.px.data();
  const double* __restrict__ gPy = grid.py.data();
  const double* __restrict__ gPz = grid.pz.data();
  const double* __restrict__ gRad = grid.rad.data();
  const double* __restrict__ gResIdx = grid.resIdx.data();
  const int32_t* __restrict__ gRes = grid.res.data();
  const uint8_t* __restrict__ gAtom = grid.atom.data();
  const uint32_t* __restrict__ cellOffset = grid.cellOffset.data();

  const __m256d v1p5 = _mm256_set1_pd(1.5), vZero = _mm256_setzero_pd();
  const __m256d vEps = _mm256_set1_pd(1e-10), v1e6 = _mm256_set1_pd(1e-6);
  const bool isDense = (grid.mode == ClashGridMode::Dense3D);
  const double minX = grid.minX, minY = grid.minY, minZ = grid.minZ, invH = grid.invCellSize;
  const int64_t nx = grid.nx, ny = grid.ny, nz = grid.nz;

#define AF2_CLASH_SLICE_AVX2_NOFMA(CBEG, CEND)                                                                      \
  do {                                                                                                              \
    for (uint32_t ci_ = (CBEG); ci_ < (CEND); ci_ += 4u) {                                                          \
      const uint32_t rem_ = (CEND) - ci_;                                                                           \
      const int laneM_ = (rem_ >= 4u) ? 0xF : ((1 << rem_) - 1);                                                    \
      const __m256d vQri_ = _mm256_loadu_pd(gResIdx + ci_);                                                         \
      int m_ = _mm256_movemask_pd(_mm256_cmp_pd(vRi, vQri_, _CMP_LT_OQ)) & laneM_;                                  \
      if (m_ == 0) continue;                                                                                        \
      const __m256d vRCut_ = _mm256_sub_pd(_mm256_add_pd(vPar, _mm256_loadu_pd(gRad + ci_)), v1p5);                 \
      m_ &= _mm256_movemask_pd(_mm256_cmp_pd(vRCut_, vZero, _CMP_GT_OQ));                                           \
      if (m_ == 0) continue;                                                                                        \
      const __m256d d0_ = _mm256_sub_pd(vPax, _mm256_loadu_pd(gPx + ci_));                                          \
      const __m256d d1_ = _mm256_sub_pd(vPay, _mm256_loadu_pd(gPy + ci_));                                          \
      const __m256d d2_ = _mm256_sub_pd(vPaz, _mm256_loadu_pd(gPz + ci_));                                          \
      const __m256d sDist_ = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(vEps, _mm256_mul_pd(d0_, d0_)),              \
                                                         _mm256_mul_pd(d1_, d1_)),                                  \
                                           _mm256_mul_pd(d2_, d2_));                                                \
      const __m256d rSup_ = _mm256_add_pd(vRCut_, v1e6);                                                            \
      m_ &= _mm256_movemask_pd(_mm256_cmp_pd(sDist_, _mm256_mul_pd(rSup_, rSup_), _CMP_LT_OQ));                     \
      if (m_ == 0) continue;                                                                                        \
      const __m256d vd_ = _mm256_sqrt_pd(sDist_);                                                                   \
      const __m256d ve_ = _mm256_sub_pd(vRCut_, vd_);                                                               \
      m_ &= _mm256_movemask_pd(_mm256_cmp_pd(ve_, vZero, _CMP_GT_OQ));                                              \
      if (m_ == 0) continue;                                                                                        \
      alignas(32) double dArr_[4], eArr_[4];                                                                        \
      _mm256_store_pd(dArr_, vd_);                                                                                  \
      _mm256_store_pd(eArr_, ve_);                                                                                  \
      uint32_t bits_ = (uint32_t)m_;                                                                                \
      while (bits_) {                                                                                               \
        const int ln_ = __builtin_ctz(bits_);                                                                       \
        bits_ &= bits_ - 1u;                                                                                        \
        const uint32_t idx_ = ci_ + (uint32_t)ln_;                                                                  \
        const uint8_t qAtom_ = gAtom[idx_];                                                                         \
        if (paIsSg && qAtom_ == cysSgAtom) continue;                                                                \
        if (paIsC && riNext == gResIdx[idx_] && qAtom_ == 0) continue;                                              \
        const int qRes_ = gRes[idx_];                                                                               \
        const uint64_t key_ = ((uint64_t)(uint32_t)qRes_ << 8) | ((uint64_t)paAtom << 4) | (uint64_t)qAtom_;        \
        resHits.push_back({key_, qRes_, paAtom, qAtom_, dArr_[ln_], eArr_[ln_]});                                   \
      }                                                                                                             \
    }                                                                                                               \
  } while (0)

  double s = 0.0;
  for (int i = i0; i < i1; ++i) {
    resHits.clear();
    const uint32_t aBeg = resStart[i], aEnd = resStart[i + 1];
    if (aBeg == aEnd) continue;
    const double ri = resIndex[i];
    const double riNext = ri + 1.0;
    const __m256d vRi = _mm256_set1_pd(ri);
    for (uint32_t ai = aBeg; ai < aEnd; ++ai) {
      const uint8_t paAtom = qAtom[ai];
      const bool paIsSg = (paAtom == cysSgAtom);
      const bool paIsC = (paAtom == 2);
      const double pax = qPx[ai], pay = qPy[ai], paz = qPz[ai], par = qRad[ai];
      const __m256d vPax = _mm256_set1_pd(pax), vPay = _mm256_set1_pd(pay), vPaz = _mm256_set1_pd(paz);
      const __m256d vPar = _mm256_set1_pd(par);
      if (isDense) {
        const int64_t cx = (int64_t)std::floor((pax - minX) * invH);
        const int64_t cy = (int64_t)std::floor((pay - minY) * invH);
        const int64_t cz = (int64_t)std::floor((paz - minZ) * invH);
        const int64_t x0 = std::max<int64_t>(0, cx - 1), x1 = std::min<int64_t>(nx - 1, cx + 1);
        const int64_t y0 = std::max<int64_t>(0, cy - 1), y1 = std::min<int64_t>(ny - 1, cy + 1);
        const int64_t z0 = std::max<int64_t>(0, cz - 1), z1 = std::min<int64_t>(nz - 1, cz + 1);
        if (x0 <= x1 && y0 <= y1 && z0 <= z1) {
          for (int64_t ix = x0; ix <= x1; ++ix) {
            const int64_t xBase = ix * ny;
            for (int64_t iy = y0; iy <= y1; ++iy) {
              const int64_t xyBase = (xBase + iy) * nz;
              const uint32_t b = cellOffset[(size_t)(xyBase + z0)];
              const uint32_t e = cellOffset[(size_t)(xyBase + z1 + 1)];
              if (b < e) { AF2_CLASH_SLICE_AVX2_NOFMA(b, e); }
            }
          }
        }
      } else {
        const int64_t cx = (int64_t)std::floor(pax * invH);
        const int64_t cy = (int64_t)std::floor(pay * invH);
        const int64_t cz = (int64_t)std::floor(paz * invH);
        for (int64_t dx = -1; dx <= 1; ++dx)
          for (int64_t dy = -1; dy <= 1; ++dy)
            for (int64_t dz = -1; dz <= 1; ++dz) {
              const int32_t cid = grid.lookupHashCell(cx + dx, cy + dy, cz + dz);
              if (cid >= 0) {
                const uint32_t b = cellOffset[(size_t)cid], e = cellOffset[(size_t)cid + 1];
                if (b < e) { AF2_CLASH_SLICE_AVX2_NOFMA(b, e); }
              }
            }
      }
    }
    if (!resHits.empty()) {
      if (resHits.size() > 1) {
        std::sort(resHits.begin(), resHits.end(),
                  [](const ClashHit& u, const ClashHit& v) { return u.sortKey < v.sortKey; });
      }
      for (const ClashHit& hHit : resHits) {
        s += hHit.e;
        if (gOut) gOut->push_back({i, hHit.j, hHit.a, hHit.b, hHit.d});
      }
    }
  }
#undef AF2_CLASH_SLICE_AVX2_NOFMA
  sOut = s;
}

#if AF2LOSS_CLASH_SIMD_RUNTIME || (defined(__AVX2__) && defined(__FMA__))
#if AF2LOSS_CLASH_SIMD_RUNTIME
#if defined(__clang__)
__attribute__((target("avx2,fma")))
#else
__attribute__((target("avx2,fma"), optimize("fp-contract=off")))
#endif
#endif
static inline void clashScanRangeAvx2Fma(
    const ClashSpatialGrid& grid,
    int i0, int i1,
    const uint32_t* __restrict__ resStart,
    const double* __restrict__ resIndex,
    const double* __restrict__ qPx, const double* __restrict__ qPy, const double* __restrict__ qPz,
    const double* __restrict__ qRad, const uint8_t* __restrict__ qAtom,
    uint8_t cysSgAtom,
    double& sOut,
    std::vector<ClashGradHit>* gOut,
    std::vector<ClashHit>& resHits) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  if (grid.mode == ClashGridMode::Empty) return;
  const double* __restrict__ gPx = grid.px.data();
  const double* __restrict__ gPy = grid.py.data();
  const double* __restrict__ gPz = grid.pz.data();
  const double* __restrict__ gRad = grid.rad.data();
  const double* __restrict__ gResIdx = grid.resIdx.data();
  const int32_t* __restrict__ gRes = grid.res.data();
  const uint8_t* __restrict__ gAtom = grid.atom.data();
  const uint32_t* __restrict__ cellOffset = grid.cellOffset.data();

  const __m256d v1p5 = _mm256_set1_pd(1.5), vZero = _mm256_setzero_pd();
  const __m256d vEps = _mm256_set1_pd(1e-10), v1e6 = _mm256_set1_pd(1e-6);
  const bool isDense = (grid.mode == ClashGridMode::Dense3D);
  const double minX = grid.minX, minY = grid.minY, minZ = grid.minZ, invH = grid.invCellSize;
  const int64_t nx = grid.nx, ny = grid.ny, nz = grid.nz;

#define AF2_CLASH_SLICE_AVX2_FMA(CBEG, CEND)                                                                        \
  do {                                                                                                              \
    for (uint32_t ci_ = (CBEG); ci_ < (CEND); ci_ += 4u) {                                                          \
      const uint32_t rem_ = (CEND) - ci_;                                                                           \
      const int laneM_ = (rem_ >= 4u) ? 0xF : ((1 << rem_) - 1);                                                    \
      const __m256d vQri_ = _mm256_loadu_pd(gResIdx + ci_);                                                         \
      int m_ = _mm256_movemask_pd(_mm256_cmp_pd(vRi, vQri_, _CMP_LT_OQ)) & laneM_;                                  \
      if (m_ == 0) continue;                                                                                        \
      const __m256d vRCut_ = _mm256_sub_pd(_mm256_add_pd(vPar, _mm256_loadu_pd(gRad + ci_)), v1p5);                 \
      m_ &= _mm256_movemask_pd(_mm256_cmp_pd(vRCut_, vZero, _CMP_GT_OQ));                                           \
      if (m_ == 0) continue;                                                                                        \
      const __m256d d0_ = _mm256_sub_pd(vPax, _mm256_loadu_pd(gPx + ci_));                                          \
      const __m256d d1_ = _mm256_sub_pd(vPay, _mm256_loadu_pd(gPy + ci_));                                          \
      const __m256d d2_ = _mm256_sub_pd(vPaz, _mm256_loadu_pd(gPz + ci_));                                          \
      const __m256d sDist_ = _mm256_fmadd_pd(d2_, d2_, _mm256_fmadd_pd(d1_, d1_, _mm256_fmadd_pd(d0_, d0_, vEps))); \
      const __m256d rSup_ = _mm256_add_pd(vRCut_, v1e6);                                                            \
      m_ &= _mm256_movemask_pd(_mm256_cmp_pd(sDist_, _mm256_mul_pd(rSup_, rSup_), _CMP_LT_OQ));                     \
      if (m_ == 0) continue;                                                                                        \
      const __m256d vd_ = _mm256_sqrt_pd(sDist_);                                                                   \
      const __m256d ve_ = _mm256_sub_pd(vRCut_, vd_);                                                               \
      m_ &= _mm256_movemask_pd(_mm256_cmp_pd(ve_, vZero, _CMP_GT_OQ));                                              \
      if (m_ == 0) continue;                                                                                        \
      alignas(32) double dArr_[4], eArr_[4];                                                                        \
      _mm256_store_pd(dArr_, vd_);                                                                                  \
      _mm256_store_pd(eArr_, ve_);                                                                                  \
      uint32_t bits_ = (uint32_t)m_;                                                                                \
      while (bits_) {                                                                                               \
        const int ln_ = __builtin_ctz(bits_);                                                                       \
        bits_ &= bits_ - 1u;                                                                                        \
        const uint32_t idx_ = ci_ + (uint32_t)ln_;                                                                  \
        const uint8_t qAtom_ = gAtom[idx_];                                                                         \
        if (paIsSg && qAtom_ == cysSgAtom) continue;                                                                \
        if (paIsC && riNext == gResIdx[idx_] && qAtom_ == 0) continue;                                              \
        const int qRes_ = gRes[idx_];                                                                               \
        const uint64_t key_ = ((uint64_t)(uint32_t)qRes_ << 8) | ((uint64_t)paAtom << 4) | (uint64_t)qAtom_;        \
        resHits.push_back({key_, qRes_, paAtom, qAtom_, dArr_[ln_], eArr_[ln_]});                                   \
      }                                                                                                             \
    }                                                                                                               \
  } while (0)

  double s = 0.0;
  for (int i = i0; i < i1; ++i) {
    resHits.clear();
    const uint32_t aBeg = resStart[i], aEnd = resStart[i + 1];
    if (aBeg == aEnd) continue;
    const double ri = resIndex[i];
    const double riNext = ri + 1.0;
    const __m256d vRi = _mm256_set1_pd(ri);
    for (uint32_t ai = aBeg; ai < aEnd; ++ai) {
      const uint8_t paAtom = qAtom[ai];
      const bool paIsSg = (paAtom == cysSgAtom);
      const bool paIsC = (paAtom == 2);
      const double pax = qPx[ai], pay = qPy[ai], paz = qPz[ai], par = qRad[ai];
      const __m256d vPax = _mm256_set1_pd(pax), vPay = _mm256_set1_pd(pay), vPaz = _mm256_set1_pd(paz);
      const __m256d vPar = _mm256_set1_pd(par);
      if (isDense) {
        const int64_t cx = (int64_t)std::floor((pax - minX) * invH);
        const int64_t cy = (int64_t)std::floor((pay - minY) * invH);
        const int64_t cz = (int64_t)std::floor((paz - minZ) * invH);
        const int64_t x0 = std::max<int64_t>(0, cx - 1), x1 = std::min<int64_t>(nx - 1, cx + 1);
        const int64_t y0 = std::max<int64_t>(0, cy - 1), y1 = std::min<int64_t>(ny - 1, cy + 1);
        const int64_t z0 = std::max<int64_t>(0, cz - 1), z1 = std::min<int64_t>(nz - 1, cz + 1);
        if (x0 <= x1 && y0 <= y1 && z0 <= z1) {
          for (int64_t ix = x0; ix <= x1; ++ix) {
            const int64_t xBase = ix * ny;
            for (int64_t iy = y0; iy <= y1; ++iy) {
              const int64_t xyBase = (xBase + iy) * nz;
              const uint32_t b = cellOffset[(size_t)(xyBase + z0)];
              const uint32_t e = cellOffset[(size_t)(xyBase + z1 + 1)];
              if (b < e) { AF2_CLASH_SLICE_AVX2_FMA(b, e); }
            }
          }
        }
      } else {
        const int64_t cx = (int64_t)std::floor(pax * invH);
        const int64_t cy = (int64_t)std::floor(pay * invH);
        const int64_t cz = (int64_t)std::floor(paz * invH);
        for (int64_t dx = -1; dx <= 1; ++dx)
          for (int64_t dy = -1; dy <= 1; ++dy)
            for (int64_t dz = -1; dz <= 1; ++dz) {
              const int32_t cid = grid.lookupHashCell(cx + dx, cy + dy, cz + dz);
              if (cid >= 0) {
                const uint32_t b = cellOffset[(size_t)cid], e = cellOffset[(size_t)cid + 1];
                if (b < e) { AF2_CLASH_SLICE_AVX2_FMA(b, e); }
              }
            }
      }
    }
    if (!resHits.empty()) {
      if (resHits.size() > 1) {
        std::sort(resHits.begin(), resHits.end(),
                  [](const ClashHit& u, const ClashHit& v) { return u.sortKey < v.sortKey; });
      }
      for (const ClashHit& hHit : resHits) {
        s += hHit.e;
        if (gOut) gOut->push_back({i, hHit.j, hHit.a, hHit.b, hHit.d});
      }
    }
  }
#undef AF2_CLASH_SLICE_AVX2_FMA
  sOut = s;
}
#endif
#endif

// Within-residue pairwise distance matrix batch helpers (computes dMat for a batch of <= 32 residues,
// keeping dx updates in caller's native TU FMA-contraction mode for exact 0-ULP parity).
static inline void withinDistMatBatchScalar(
    int count, const int* __restrict__ naArr,
    const double* __restrict__ axBatch, const double* __restrict__ ayBatch, const double* __restrict__ azBatch,
    double (*__restrict__ dMatBatch)[14][14]) noexcept {
  for (int idx = 0; idx < count; ++idx) {
    const int na = naArr[idx];
    const double* ax = axBatch + (size_t)idx * 24;
    const double* ay = ayBatch + (size_t)idx * 24;
    const double* az = azBatch + (size_t)idx * 24;
    double (*dMat)[14] = dMatBatch[idx];
    for (int u = 0; u < na; ++u) {
      const double ux = ax[u], uy = ay[u], uz = az[u];
      for (int v = u + 1; v < na; ++v) {
        const double d0 = ux - ax[v], d1 = uy - ay[v], d2 = uz - az[v];
        double s = 1e-10; s += d0 * d0; s += d1 * d1; s += d2 * d2;
        const double d = sqrtNonNeg(s);
        dMat[u][v] = dMat[v][u] = d;
      }
    }
  }
}

#if !defined(__CUDACC__) && (defined(__x86_64__) || defined(_M_X64)) && \
    (AF2LOSS_CLASH_SIMD_RUNTIME || (defined(__AVX512F__) && defined(__AVX2__) && defined(__FMA__) && defined(__POPCNT__)))
template <int FmaMode>
#if AF2LOSS_CLASH_SIMD_RUNTIME
#if defined(__clang__)
__attribute__((target("avx512f,avx2,fma,popcnt")))
#else
__attribute__((target("avx512f,avx2,fma,popcnt"), optimize("fp-contract=off")))
#endif
#endif
static inline void withinDistMatBatchAvx512(
    int count, const int* __restrict__ naArr,
    const double* __restrict__ axBatch, const double* __restrict__ ayBatch, const double* __restrict__ azBatch,
    double (*__restrict__ dMatBatch)[14][14]) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const __m512d vEps = _mm512_set1_pd(1e-10);
  const __m256d hEps = _mm256_set1_pd(1e-10);
  for (int idx = 0; idx < count; ++idx) {
    const int na = naArr[idx];
    const double* ax = axBatch + (size_t)idx * 24;
    const double* ay = ayBatch + (size_t)idx * 24;
    const double* az = azBatch + (size_t)idx * 24;
    double (*dMat)[14] = dMatBatch[idx];
    for (int u = 0; u + 1 < na; ++u) {
      const int rem0 = na - (u + 1);
      if (rem0 <= 4) {
        const __m256d hux = _mm256_set1_pd(ax[u]), huy = _mm256_set1_pd(ay[u]), huz = _mm256_set1_pd(az[u]);
        const int v = u + 1;
        const __m256d d0 = _mm256_sub_pd(hux, _mm256_loadu_pd(ax + v));
        const __m256d d1 = _mm256_sub_pd(huy, _mm256_loadu_pd(ay + v));
        const __m256d d2 = _mm256_sub_pd(huz, _mm256_loadu_pd(az + v));
        __m256d s;
        if constexpr (FmaMode == 1) {
          s = _mm256_fmadd_pd(d2, d2, _mm256_fmadd_pd(d1, d1, _mm256_fmadd_pd(d0, d0, hEps)));
        } else {
          s = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(hEps, _mm256_mul_pd(d0, d0)),
                                          _mm256_mul_pd(d1, d1)),
                            _mm256_mul_pd(d2, d2));
        }
        alignas(32) double out4[4];
        _mm256_store_pd(out4, _mm256_sqrt_pd(s));
        for (int k = 0; k < rem0; ++k) dMat[u][v + k] = dMat[v + k][u] = out4[k];
      } else {
        const __m512d vux = _mm512_set1_pd(ax[u]), vuy = _mm512_set1_pd(ay[u]), vuz = _mm512_set1_pd(az[u]);
        for (int v = u + 1; v < na; v += 8) {
          const int rem = na - v;
          const int cnt = rem < 8 ? rem : 8;
          const __m512d d0 = _mm512_sub_pd(vux, _mm512_loadu_pd(ax + v));
          const __m512d d1 = _mm512_sub_pd(vuy, _mm512_loadu_pd(ay + v));
          const __m512d d2 = _mm512_sub_pd(vuz, _mm512_loadu_pd(az + v));
          __m512d s;
          if constexpr (FmaMode == 1) {
            s = _mm512_fmadd_pd(d2, d2, _mm512_fmadd_pd(d1, d1, _mm512_fmadd_pd(d0, d0, vEps)));
          } else {
            s = _mm512_add_pd(_mm512_add_pd(_mm512_add_pd(vEps, _mm512_mul_pd(d0, d0)),
                                            _mm512_mul_pd(d1, d1)),
                              _mm512_mul_pd(d2, d2));
          }
          alignas(64) double out8[8];
          _mm512_store_pd(out8, _mm512_sqrt_pd(s));
          for (int k = 0; k < cnt; ++k) dMat[u][v + k] = dMat[v + k][u] = out8[k];
        }
      }
    }
  }
}
#endif

#if !defined(__CUDACC__) && (defined(__x86_64__) || defined(_M_X64)) && \
    (AF2LOSS_CLASH_SIMD_RUNTIME || defined(__AVX2__))
#if AF2LOSS_CLASH_SIMD_RUNTIME
#if defined(__clang__)
__attribute__((target("avx2")))
#else
__attribute__((target("avx2"), optimize("fp-contract=off")))
#endif
#endif
static inline void withinDistMatBatchAvx2NoFma(
    int count, const int* __restrict__ naArr,
    const double* __restrict__ axBatch, const double* __restrict__ ayBatch, const double* __restrict__ azBatch,
    double (*__restrict__ dMatBatch)[14][14]) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const __m256d vEps = _mm256_set1_pd(1e-10);
  for (int idx = 0; idx < count; ++idx) {
    const int na = naArr[idx];
    const double* ax = axBatch + (size_t)idx * 24;
    const double* ay = ayBatch + (size_t)idx * 24;
    const double* az = azBatch + (size_t)idx * 24;
    double (*dMat)[14] = dMatBatch[idx];
    for (int u = 0; u + 1 < na; ++u) {
      const __m256d vux = _mm256_set1_pd(ax[u]), vuy = _mm256_set1_pd(ay[u]), vuz = _mm256_set1_pd(az[u]);
      for (int v = u + 1; v < na; v += 4) {
        const int rem = na - v;
        const int cnt = rem < 4 ? rem : 4;
        const __m256d d0 = _mm256_sub_pd(vux, _mm256_loadu_pd(ax + v));
        const __m256d d1 = _mm256_sub_pd(vuy, _mm256_loadu_pd(ay + v));
        const __m256d d2 = _mm256_sub_pd(vuz, _mm256_loadu_pd(az + v));
        const __m256d s = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(vEps, _mm256_mul_pd(d0, d0)),
                                                      _mm256_mul_pd(d1, d1)),
                                        _mm256_mul_pd(d2, d2));
        alignas(32) double out4[4];
        _mm256_store_pd(out4, _mm256_sqrt_pd(s));
        for (int k = 0; k < cnt; ++k) dMat[u][v + k] = dMat[v + k][u] = out4[k];
      }
    }
  }
}

#if AF2LOSS_CLASH_SIMD_RUNTIME || (defined(__AVX2__) && defined(__FMA__))
#if AF2LOSS_CLASH_SIMD_RUNTIME
#if defined(__clang__)
__attribute__((target("avx2,fma")))
#else
__attribute__((target("avx2,fma"), optimize("fp-contract=off")))
#endif
#endif
static inline void withinDistMatBatchAvx2Fma(
    int count, const int* __restrict__ naArr,
    const double* __restrict__ axBatch, const double* __restrict__ ayBatch, const double* __restrict__ azBatch,
    double (*__restrict__ dMatBatch)[14][14]) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const __m256d vEps = _mm256_set1_pd(1e-10);
  for (int idx = 0; idx < count; ++idx) {
    const int na = naArr[idx];
    const double* ax = axBatch + (size_t)idx * 24;
    const double* ay = ayBatch + (size_t)idx * 24;
    const double* az = azBatch + (size_t)idx * 24;
    double (*dMat)[14] = dMatBatch[idx];
    for (int u = 0; u + 1 < na; ++u) {
      const __m256d vux = _mm256_set1_pd(ax[u]), vuy = _mm256_set1_pd(ay[u]), vuz = _mm256_set1_pd(az[u]);
      for (int v = u + 1; v < na; v += 4) {
        const int rem = na - v;
        const int cnt = rem < 4 ? rem : 4;
        const __m256d d0 = _mm256_sub_pd(vux, _mm256_loadu_pd(ax + v));
        const __m256d d1 = _mm256_sub_pd(vuy, _mm256_loadu_pd(ay + v));
        const __m256d d2 = _mm256_sub_pd(vuz, _mm256_loadu_pd(az + v));
        const __m256d s = _mm256_fmadd_pd(d2, d2, _mm256_fmadd_pd(d1, d1, _mm256_fmadd_pd(d0, d0, vEps)));
        alignas(32) double out4[4];
        _mm256_store_pd(out4, _mm256_sqrt_pd(s));
        for (int k = 0; k < cnt; ++k) dMat[u][v + k] = dMat[v + k][u] = out4[k];
      }
    }
  }
}
#endif
#endif

// lddtCa symmetric voxel-pair workers (used when binaryMask && isRoundNearest() -> exact 0-ULP).
static inline void lddtSymWorkerScalar(
    const GridVoxel* __restrict__ voxels, const VoxelPairTask* __restrict__ tasks, size_t tid, size_t stride, size_t nTasks,
    const double* __restrict__ gTx, const double* __restrict__ gTy, const double* __restrict__ gTz,
    const double* __restrict__ gPx, const double* __restrict__ gPy, const double* __restrict__ gPz,
    uint32_t* __restrict__ q4W, uint32_t* __restrict__ cntW) noexcept {
  for (size_t ti = tid; ti < nTasks; ti += stride) {
    const GridVoxel& bkA = voxels[tasks[ti].bA];
    const GridVoxel& bkB = voxels[tasks[ti].bB];
    const bool self = (tasks[ti].bA == tasks[ti].bB);
    const uint32_t sA = bkA.start, eA = bkA.end;
    const uint32_t sB = bkB.start, eB = bkB.end;
    for (uint32_t pA = sA; pA < eA; ++pA) {
      const double ti0 = gTx[pA], ti1 = gTy[pA], ti2 = gTz[pA];
      if (!self) {
        const double dxB = ti0 < bkB.minX ? bkB.minX - ti0 : (ti0 > bkB.maxX ? ti0 - bkB.maxX : 0.0);
        const double dyB = ti1 < bkB.minY ? bkB.minY - ti1 : (ti1 > bkB.maxY ? ti1 - bkB.maxY : 0.0);
        const double dzB = ti2 < bkB.minZ ? bkB.minZ - ti2 : (ti2 > bkB.maxZ ? ti2 - bkB.maxZ : 0.0);
        if (dxB * dxB + dyB * dyB + dzB * dzB > 225.5) continue;
      }
      const double pi0 = gPx[pA], pi1 = gPy[pA], pi2 = gPz[pA];
      uint32_t q4A = 0, cntA = 0;
      const uint32_t bStart = self ? (pA + 1u) : sB;
      for (uint32_t pB = bStart; pB < eB; ++pB) {
        const double d0 = ti0 - gTx[pB], d1 = ti1 - gTy[pB], d2 = ti2 - gTz[pB];
        double st = 1e-10; st += d0 * d0; st += d1 * d1; st += d2 * d2;
        if (st >= 225.01) continue;
        const double dt = sqrtNonNeg(st);
        if (!(dt < 15.0)) continue;
        const double e0 = pi0 - gPx[pB], e1 = pi1 - gPy[pB], e2 = pi2 - gPz[pB];
        double sp = 1e-10; sp += e0 * e0; sp += e1 * e1; sp += e2 * e2;
        const double dp = sqrtNonNeg(sp);
        const double l1 = std::fabs(dt - dp);
        const uint32_t h = (uint32_t)((l1 < 0.5) + (l1 < 1.0) + (l1 < 2.0) + (l1 < 4.0));
        q4A += h; ++cntA;
        q4W[pB] += h; ++cntW[pB];
      }
      q4W[pA] += q4A;
      cntW[pA] += cntA;
    }
  }
}

#if !defined(__CUDACC__) && (defined(__x86_64__) || defined(_M_X64)) && \
    (AF2LOSS_CLASH_SIMD_RUNTIME || (defined(__AVX512F__) && defined(__AVX2__) && defined(__FMA__) && defined(__POPCNT__)))
template <int FmaMode>
#if AF2LOSS_CLASH_SIMD_RUNTIME
#if defined(__clang__)
__attribute__((target("avx512f,avx2,fma,popcnt")))
#else
__attribute__((target("avx512f,avx2,fma,popcnt"), optimize("fp-contract=off")))
#endif
#endif
static inline void lddtSymWorkerAvx512(
    const GridVoxel* __restrict__ voxels, const VoxelPairTask* __restrict__ tasks, size_t tid, size_t stride, size_t nTasks,
    const double* __restrict__ gTx, const double* __restrict__ gTy, const double* __restrict__ gTz,
    const double* __restrict__ gPx, const double* __restrict__ gPy, const double* __restrict__ gPz,
    uint32_t* __restrict__ q4W, uint32_t* __restrict__ cntW) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const __m512d vEps = _mm512_set1_pd(1e-10);
  const __m512d v225_01 = _mm512_set1_pd(225.01);
  const __m512d v15 = _mm512_set1_pd(15.0);
  const __m512d v40 = _mm512_set1_pd(4.0);
  const __m512d v20 = _mm512_set1_pd(2.0);
  const __m512d v10 = _mm512_set1_pd(1.0);
  const __m512d v05 = _mm512_set1_pd(0.5);
  const __m512i vAbsMask = _mm512_set1_epi64(0x7fffffffffffffffLL);
  const __m256i vBit = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);

  for (size_t ti = tid; ti < nTasks; ti += stride) {
    const GridVoxel& bkA = voxels[tasks[ti].bA];
    const GridVoxel& bkB = voxels[tasks[ti].bB];
    const bool self = (tasks[ti].bA == tasks[ti].bB);
    const uint32_t sA = bkA.start, eA = bkA.end;
    const uint32_t sB = bkB.start, eB = bkB.end;
    for (uint32_t pA = sA; pA < eA; ++pA) {
      const double ti0 = gTx[pA], ti1 = gTy[pA], ti2 = gTz[pA];
      if (!self) {
        const double dxB = ti0 < bkB.minX ? bkB.minX - ti0 : (ti0 > bkB.maxX ? ti0 - bkB.maxX : 0.0);
        const double dyB = ti1 < bkB.minY ? bkB.minY - ti1 : (ti1 > bkB.maxY ? ti1 - bkB.maxY : 0.0);
        const double dzB = ti2 < bkB.minZ ? bkB.minZ - ti2 : (ti2 > bkB.maxZ ? ti2 - bkB.maxZ : 0.0);
        if (dxB * dxB + dyB * dyB + dzB * dzB > 225.5) continue;
      }
      const double pi0 = gPx[pA], pi1 = gPy[pA], pi2 = gPz[pA];
      const __m512d vti0 = _mm512_set1_pd(ti0), vti1 = _mm512_set1_pd(ti1), vti2 = _mm512_set1_pd(ti2);
      const __m512d vpi0 = _mm512_set1_pd(pi0), vpi1 = _mm512_set1_pd(pi1), vpi2 = _mm512_set1_pd(pi2);
      uint32_t q4A = 0, cntA = 0;

      const uint32_t bStart = self ? (pA + 1u) : sB;
      for (uint32_t pB = bStart; pB < eB; pB += 8u) {
        const uint32_t rem = eB - pB;
        const __mmask8 laneM = (rem >= 8u) ? (__mmask8)0xFFu : (__mmask8)((1u << rem) - 1u);
        const __m512d d0 = _mm512_sub_pd(vti0, _mm512_loadu_pd(gTx + pB));
        const __m512d d1 = _mm512_sub_pd(vti1, _mm512_loadu_pd(gTy + pB));
        const __m512d d2 = _mm512_sub_pd(vti2, _mm512_loadu_pd(gTz + pB));
        __m512d st;
        if constexpr (FmaMode == 1) {
          st = _mm512_fmadd_pd(d2, d2, _mm512_fmadd_pd(d1, d1, _mm512_fmadd_pd(d0, d0, vEps)));
        } else {
          st = _mm512_add_pd(_mm512_add_pd(_mm512_add_pd(vEps, _mm512_mul_pd(d0, d0)),
                                           _mm512_mul_pd(d1, d1)),
                             _mm512_mul_pd(d2, d2));
        }
        const __mmask8 kCand = _mm512_mask_cmp_pd_mask(laneM, st, v225_01, _CMP_LT_OQ);
        if (kCand == 0u) continue;
        const __m512d dt = _mm512_maskz_sqrt_pd(kCand, st);
        const __mmask8 kAct = _mm512_mask_cmp_pd_mask(kCand, dt, v15, _CMP_LT_OQ);
        if (kAct == 0u) continue;
        const __m512d e0 = _mm512_sub_pd(vpi0, _mm512_loadu_pd(gPx + pB));
        const __m512d e1 = _mm512_sub_pd(vpi1, _mm512_loadu_pd(gPy + pB));
        const __m512d e2 = _mm512_sub_pd(vpi2, _mm512_loadu_pd(gPz + pB));
        __m512d sp;
        if constexpr (FmaMode == 1) {
          sp = _mm512_fmadd_pd(e2, e2, _mm512_fmadd_pd(e1, e1, _mm512_fmadd_pd(e0, e0, vEps)));
        } else {
          sp = _mm512_add_pd(_mm512_add_pd(_mm512_add_pd(vEps, _mm512_mul_pd(e0, e0)),
                                           _mm512_mul_pd(e1, e1)),
                             _mm512_mul_pd(e2, e2));
        }
        const __m512d dp = _mm512_maskz_sqrt_pd(kAct, sp);
        const __m512d diff = _mm512_sub_pd(dt, dp);
        const __m512d l1 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(diff), vAbsMask));
        const __mmask8 m40 = _mm512_mask_cmp_pd_mask(kAct, l1, v40, _CMP_LT_OQ);
        const __mmask8 m20 = _mm512_mask_cmp_pd_mask(kAct, l1, v20, _CMP_LT_OQ);
        const __mmask8 m10 = _mm512_mask_cmp_pd_mask(kAct, l1, v10, _CMP_LT_OQ);
        const __mmask8 m05 = _mm512_mask_cmp_pd_mask(kAct, l1, v05, _CMP_LT_OQ);
        const uint32_t packed = (uint32_t)m40 | ((uint32_t)m20 << 8) | ((uint32_t)m10 << 16) | ((uint32_t)m05 << 24);
        q4A += (uint32_t)__builtin_popcount(packed);
        cntA += (uint32_t)__builtin_popcount((uint32_t)kAct);

        const __m256i nCnt = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32((int)kAct), vBit), vBit);
        const __m256i n40 = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32((int)m40), vBit), vBit);
        const __m256i n20 = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32((int)m20), vBit), vBit);
        const __m256i n10 = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32((int)m10), vBit), vBit);
        const __m256i n05 = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32((int)m05), vBit), vBit);
        const __m256i nQ4 = _mm256_add_epi32(_mm256_add_epi32(n40, n20), _mm256_add_epi32(n10, n05));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(cntW + pB),
                            _mm256_sub_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(cntW + pB)), nCnt));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q4W + pB),
                            _mm256_sub_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(q4W + pB)), nQ4));
      }
      q4W[pA] += q4A;
      cntW[pA] += cntA;
    }
  }
}

template <int FmaMode>
#if AF2LOSS_CLASH_SIMD_RUNTIME
#if defined(__clang__)
__attribute__((target("avx512f,avx2,fma,popcnt")))
#else
__attribute__((target("avx512f,avx2,fma,popcnt"), optimize("fp-contract=off")))
#endif
#endif
static inline void lddtDirResidueAvx512(
    const ClashSpatialGrid& grid, int resI,
    double ti0, double ti1, double ti2, double pi0, double pi1, double pi2,
    uint64_t& q4Out, uint64_t& cntOut) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  if (grid.mode == ClashGridMode::Empty) return;
  const double* __restrict__ gTx = grid.px.data();
  const double* __restrict__ gTy = grid.py.data();
  const double* __restrict__ gTz = grid.pz.data();
  const double* __restrict__ gPx = grid.qx.data();
  const double* __restrict__ gPy = grid.qy.data();
  const double* __restrict__ gPz = grid.qz.data();
  const int32_t* __restrict__ gRes = grid.res.data();
  const uint32_t* __restrict__ cellOffset = grid.cellOffset.data();

  const __m512d vti0 = _mm512_set1_pd(ti0), vti1 = _mm512_set1_pd(ti1), vti2 = _mm512_set1_pd(ti2);
  const __m512d vpi0 = _mm512_set1_pd(pi0), vpi1 = _mm512_set1_pd(pi1), vpi2 = _mm512_set1_pd(pi2);
  const __m512d vEps = _mm512_set1_pd(1e-10);
  const __m512d v225_01 = _mm512_set1_pd(225.01);
  const __m512d v15 = _mm512_set1_pd(15.0);
  const __m512d v40 = _mm512_set1_pd(4.0), v20 = _mm512_set1_pd(2.0);
  const __m512d v10 = _mm512_set1_pd(1.0), v05 = _mm512_set1_pd(0.5);
  const __m512i vAbsMask = _mm512_set1_epi64(0x7fffffffffffffffLL);
  const __m256i vResI = _mm256_set1_epi32(resI);

  uint64_t q4 = 0, cnt = 0;

#define AF2_LDDT_DIR_SLICE_AVX512(CBEG, CEND)                                                                       \
  do {                                                                                                              \
    for (uint32_t ci_ = (CBEG); ci_ < (CEND); ci_ += 8u) {                                                          \
      const uint32_t rem_ = (CEND) - ci_;                                                                           \
      const __mmask8 laneM_ = (rem_ >= 8u) ? (__mmask8)0xFFu : (__mmask8)((1u << rem_) - 1u);                       \
      const __m256i vr_ = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(gRes + ci_));                         \
      const uint32_t eqM_ = (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(vr_, vResI)));      \
      __mmask8 m_ = (__mmask8)((uint32_t)laneM_ & (~eqM_));                                                         \
      if (m_ == 0u) continue;                                                                                       \
      const __m512d d0_ = _mm512_sub_pd(vti0, _mm512_loadu_pd(gTx + ci_));                                          \
      const __m512d d1_ = _mm512_sub_pd(vti1, _mm512_loadu_pd(gTy + ci_));                                          \
      const __m512d d2_ = _mm512_sub_pd(vti2, _mm512_loadu_pd(gTz + ci_));                                          \
      __m512d st_;                                                                                                  \
      if constexpr (FmaMode == 1) {                                                                                 \
        st_ = _mm512_fmadd_pd(d2_, d2_, _mm512_fmadd_pd(d1_, d1_, _mm512_fmadd_pd(d0_, d0_, vEps)));                \
      } else {                                                                                                      \
        st_ = _mm512_add_pd(_mm512_add_pd(_mm512_add_pd(vEps, _mm512_mul_pd(d0_, d0_)),                             \
                                          _mm512_mul_pd(d1_, d1_)),                                                 \
                            _mm512_mul_pd(d2_, d2_));                                                               \
      }                                                                                                             \
      const __mmask8 kCand_ = _mm512_mask_cmp_pd_mask(m_, st_, v225_01, _CMP_LT_OQ);                                \
      if (kCand_ == 0u) continue;                                                                                   \
      const __m512d dt_ = _mm512_maskz_sqrt_pd(kCand_, st_);                                                        \
      const __mmask8 kAct_ = _mm512_mask_cmp_pd_mask(kCand_, dt_, v15, _CMP_LT_OQ);                                 \
      if (kAct_ == 0u) continue;                                                                                    \
      const __m512d e0_ = _mm512_sub_pd(vpi0, _mm512_loadu_pd(gPx + ci_));                                          \
      const __m512d e1_ = _mm512_sub_pd(vpi1, _mm512_loadu_pd(gPy + ci_));                                          \
      const __m512d e2_ = _mm512_sub_pd(vpi2, _mm512_loadu_pd(gPz + ci_));                                          \
      __m512d sp_;                                                                                                  \
      if constexpr (FmaMode == 1) {                                                                                 \
        sp_ = _mm512_fmadd_pd(e2_, e2_, _mm512_fmadd_pd(e1_, e1_, _mm512_fmadd_pd(e0_, e0_, vEps)));                \
      } else {                                                                                                      \
        sp_ = _mm512_add_pd(_mm512_add_pd(_mm512_add_pd(vEps, _mm512_mul_pd(e0_, e0_)),                             \
                                          _mm512_mul_pd(e1_, e1_)),                                                 \
                            _mm512_mul_pd(e2_, e2_));                                                               \
      }                                                                                                             \
      const __m512d dp_ = _mm512_maskz_sqrt_pd(kAct_, sp_);                                                         \
      const __m512d diff_ = _mm512_sub_pd(dt_, dp_);                                                                \
      const __m512d l1_ = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(diff_), vAbsMask));              \
      const __mmask8 m40_ = _mm512_mask_cmp_pd_mask(kAct_, l1_, v40, _CMP_LT_OQ);                                   \
      const __mmask8 m20_ = _mm512_mask_cmp_pd_mask(kAct_, l1_, v20, _CMP_LT_OQ);                                   \
      const __mmask8 m10_ = _mm512_mask_cmp_pd_mask(kAct_, l1_, v10, _CMP_LT_OQ);                                   \
      const __mmask8 m05_ = _mm512_mask_cmp_pd_mask(kAct_, l1_, v05, _CMP_LT_OQ);                                   \
      const uint32_t packed_ = (uint32_t)m40_ | ((uint32_t)m20_ << 8) | ((uint32_t)m10_ << 16) | ((uint32_t)m05_ << 24); \
      q4 += (uint64_t)__builtin_popcount(packed_);                                                                  \
      cnt += (uint64_t)__builtin_popcount((uint32_t)kAct_);                                                         \
    }                                                                                                               \
  } while (0)

  if (grid.mode == ClashGridMode::Dense3D) {
    const int64_t cx = (int64_t)std::floor((ti0 - grid.minX) * grid.invCellSize);
    const int64_t cy = (int64_t)std::floor((ti1 - grid.minY) * grid.invCellSize);
    const int64_t cz = (int64_t)std::floor((ti2 - grid.minZ) * grid.invCellSize);
    const int64_t x0 = std::max<int64_t>(0, cx - 1), x1 = std::min<int64_t>(grid.nx - 1, cx + 1);
    const int64_t y0 = std::max<int64_t>(0, cy - 1), y1 = std::min<int64_t>(grid.ny - 1, cy + 1);
    const int64_t z0 = std::max<int64_t>(0, cz - 1), z1 = std::min<int64_t>(grid.nz - 1, cz + 1);
    if (x0 <= x1 && y0 <= y1 && z0 <= z1) {
      for (int64_t ix = x0; ix <= x1; ++ix) {
        const int64_t xBase = ix * grid.ny;
        for (int64_t iy = y0; iy <= y1; ++iy) {
          const int64_t xyBase = (xBase + iy) * grid.nz;
          const uint32_t b = cellOffset[(size_t)(xyBase + z0)];
          const uint32_t e = cellOffset[(size_t)(xyBase + z1 + 1)];
          if (b < e) { AF2_LDDT_DIR_SLICE_AVX512(b, e); }
        }
      }
    }
  } else {
    const int64_t cx = (int64_t)std::floor(ti0 * grid.invCellSize);
    const int64_t cy = (int64_t)std::floor(ti1 * grid.invCellSize);
    const int64_t cz = (int64_t)std::floor(ti2 * grid.invCellSize);
    for (int64_t dx = -1; dx <= 1; ++dx)
      for (int64_t dy = -1; dy <= 1; ++dy)
        for (int64_t dz = -1; dz <= 1; ++dz) {
          const int32_t cid = grid.lookupHashCell(cx + dx, cy + dy, cz + dz);
          if (cid >= 0) {
            const uint32_t b = cellOffset[(size_t)cid], e = cellOffset[(size_t)cid + 1];
            if (b < e) { AF2_LDDT_DIR_SLICE_AVX512(b, e); }
          }
        }
  }
#undef AF2_LDDT_DIR_SLICE_AVX512
  q4Out = q4;
  cntOut = cnt;
}
#endif

#if !defined(__CUDACC__) && (defined(__x86_64__) || defined(_M_X64)) && \
    (AF2LOSS_CLASH_SIMD_RUNTIME || defined(__AVX2__))
#if AF2LOSS_CLASH_SIMD_RUNTIME
#if defined(__clang__)
__attribute__((target("avx2")))
#else
__attribute__((target("avx2"), optimize("fp-contract=off")))
#endif
#endif
static inline void lddtSymWorkerAvx2NoFma(
    const GridVoxel* __restrict__ voxels, const VoxelPairTask* __restrict__ tasks, size_t tid, size_t stride, size_t nTasks,
    const double* __restrict__ gTx, const double* __restrict__ gTy, const double* __restrict__ gTz,
    const double* __restrict__ gPx, const double* __restrict__ gPy, const double* __restrict__ gPz,
    uint32_t* __restrict__ q4W, uint32_t* __restrict__ cntW) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const __m256d vEps = _mm256_set1_pd(1e-10);
  const __m256d v225_01 = _mm256_set1_pd(225.01);
  const __m256d v15 = _mm256_set1_pd(15.0);
  const __m256d v40 = _mm256_set1_pd(4.0), v20 = _mm256_set1_pd(2.0);
  const __m256d v10 = _mm256_set1_pd(1.0), v05 = _mm256_set1_pd(0.5);
  const __m256d vSignMask = _mm256_set1_pd(-0.0);
  const __m128i vBit = _mm_setr_epi32(1, 2, 4, 8);
  static constexpr uint8_t kPop4[16] = {0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4};

  for (size_t ti = tid; ti < nTasks; ti += stride) {
    const GridVoxel& bkA = voxels[tasks[ti].bA];
    const GridVoxel& bkB = voxels[tasks[ti].bB];
    const bool self = (tasks[ti].bA == tasks[ti].bB);
    const uint32_t sA = bkA.start, eA = bkA.end;
    const uint32_t sB = bkB.start, eB = bkB.end;
    for (uint32_t pA = sA; pA < eA; ++pA) {
      const double ti0 = gTx[pA], ti1 = gTy[pA], ti2 = gTz[pA];
      if (!self) {
        const double dxB = ti0 < bkB.minX ? bkB.minX - ti0 : (ti0 > bkB.maxX ? ti0 - bkB.maxX : 0.0);
        const double dyB = ti1 < bkB.minY ? bkB.minY - ti1 : (ti1 > bkB.maxY ? ti1 - bkB.maxY : 0.0);
        const double dzB = ti2 < bkB.minZ ? bkB.minZ - ti2 : (ti2 > bkB.maxZ ? ti2 - bkB.maxZ : 0.0);
        if (dxB * dxB + dyB * dyB + dzB * dzB > 225.5) continue;
      }
      const double pi0 = gPx[pA], pi1 = gPy[pA], pi2 = gPz[pA];
      const __m256d vti0 = _mm256_set1_pd(ti0), vti1 = _mm256_set1_pd(ti1), vti2 = _mm256_set1_pd(ti2);
      const __m256d vpi0 = _mm256_set1_pd(pi0), vpi1 = _mm256_set1_pd(pi1), vpi2 = _mm256_set1_pd(pi2);
      uint32_t q4A = 0, cntA = 0;

      const uint32_t bStart = self ? (pA + 1u) : sB;
      for (uint32_t pB = bStart; pB < eB; pB += 4u) {
        const uint32_t rem = eB - pB;
        const int laneM = (rem >= 4u) ? 0xF : ((1 << rem) - 1);
        const __m256d d0 = _mm256_sub_pd(vti0, _mm256_loadu_pd(gTx + pB));
        const __m256d d1 = _mm256_sub_pd(vti1, _mm256_loadu_pd(gTy + pB));
        const __m256d d2 = _mm256_sub_pd(vti2, _mm256_loadu_pd(gTz + pB));
        const __m256d st = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(vEps, _mm256_mul_pd(d0, d0)),
                                                       _mm256_mul_pd(d1, d1)),
                                         _mm256_mul_pd(d2, d2));
        const int kCand = _mm256_movemask_pd(_mm256_cmp_pd(st, v225_01, _CMP_LT_OQ)) & laneM;
        if (kCand == 0) continue;
        const __m256d dt = _mm256_sqrt_pd(st);
        const int kAct = _mm256_movemask_pd(_mm256_cmp_pd(dt, v15, _CMP_LT_OQ)) & kCand;
        if (kAct == 0) continue;
        const __m256d e0 = _mm256_sub_pd(vpi0, _mm256_loadu_pd(gPx + pB));
        const __m256d e1 = _mm256_sub_pd(vpi1, _mm256_loadu_pd(gPy + pB));
        const __m256d e2 = _mm256_sub_pd(vpi2, _mm256_loadu_pd(gPz + pB));
        const __m256d sp = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(vEps, _mm256_mul_pd(e0, e0)),
                                                       _mm256_mul_pd(e1, e1)),
                                         _mm256_mul_pd(e2, e2));
        const __m256d dp = _mm256_sqrt_pd(sp);
        const __m256d l1 = _mm256_andnot_pd(vSignMask, _mm256_sub_pd(dt, dp));
        const int m40 = _mm256_movemask_pd(_mm256_cmp_pd(l1, v40, _CMP_LT_OQ)) & kAct;
        const int m20 = _mm256_movemask_pd(_mm256_cmp_pd(l1, v20, _CMP_LT_OQ)) & kAct;
        const int m10 = _mm256_movemask_pd(_mm256_cmp_pd(l1, v10, _CMP_LT_OQ)) & kAct;
        const int m05 = _mm256_movemask_pd(_mm256_cmp_pd(l1, v05, _CMP_LT_OQ)) & kAct;
        q4A += (uint32_t)(kPop4[m40] + kPop4[m20] + kPop4[m10] + kPop4[m05]);
        cntA += (uint32_t)kPop4[kAct];

        const __m128i nCnt = _mm_cmpeq_epi32(_mm_and_si128(_mm_set1_epi32(kAct), vBit), vBit);
        const __m128i n40 = _mm_cmpeq_epi32(_mm_and_si128(_mm_set1_epi32(m40), vBit), vBit);
        const __m128i n20 = _mm_cmpeq_epi32(_mm_and_si128(_mm_set1_epi32(m20), vBit), vBit);
        const __m128i n10 = _mm_cmpeq_epi32(_mm_and_si128(_mm_set1_epi32(m10), vBit), vBit);
        const __m128i n05 = _mm_cmpeq_epi32(_mm_and_si128(_mm_set1_epi32(m05), vBit), vBit);
        const __m128i nQ4 = _mm_add_epi32(_mm_add_epi32(n40, n20), _mm_add_epi32(n10, n05));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(cntW + pB),
                         _mm_sub_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(cntW + pB)), nCnt));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q4W + pB),
                         _mm_sub_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q4W + pB)), nQ4));
      }
      q4W[pA] += q4A;
      cntW[pA] += cntA;
    }
  }
}

#if AF2LOSS_CLASH_SIMD_RUNTIME
#if defined(__clang__)
__attribute__((target("avx2")))
#else
__attribute__((target("avx2"), optimize("fp-contract=off")))
#endif
#endif
static inline void lddtDirResidueAvx2NoFma(
    const ClashSpatialGrid& grid, int resI,
    double ti0, double ti1, double ti2, double pi0, double pi1, double pi2,
    uint64_t& q4Out, uint64_t& cntOut) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  if (grid.mode == ClashGridMode::Empty) return;
  const double* __restrict__ gTx = grid.px.data();
  const double* __restrict__ gTy = grid.py.data();
  const double* __restrict__ gTz = grid.pz.data();
  const double* __restrict__ gPx = grid.qx.data();
  const double* __restrict__ gPy = grid.qy.data();
  const double* __restrict__ gPz = grid.qz.data();
  const int32_t* __restrict__ gRes = grid.res.data();
  const uint32_t* __restrict__ cellOffset = grid.cellOffset.data();

  const __m256d vti0 = _mm256_set1_pd(ti0), vti1 = _mm256_set1_pd(ti1), vti2 = _mm256_set1_pd(ti2);
  const __m256d vpi0 = _mm256_set1_pd(pi0), vpi1 = _mm256_set1_pd(pi1), vpi2 = _mm256_set1_pd(pi2);
  const __m256d vEps = _mm256_set1_pd(1e-10);
  const __m256d v225_01 = _mm256_set1_pd(225.01);
  const __m256d v15 = _mm256_set1_pd(15.0);
  const __m256d v40 = _mm256_set1_pd(4.0), v20 = _mm256_set1_pd(2.0);
  const __m256d v10 = _mm256_set1_pd(1.0), v05 = _mm256_set1_pd(0.5);
  const __m256d vSignMask = _mm256_set1_pd(-0.0);
  const __m128i vResI = _mm_set1_epi32(resI);
  static constexpr uint8_t kPop4[16] = {0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4};

  uint64_t q4 = 0, cnt = 0;

#define AF2_LDDT_DIR_SLICE_AVX2_NOFMA(CBEG, CEND)                                                                   \
  do {                                                                                                              \
    for (uint32_t ci_ = (CBEG); ci_ < (CEND); ci_ += 4u) {                                                          \
      const uint32_t rem_ = (CEND) - ci_;                                                                           \
      const int laneM_ = (rem_ >= 4u) ? 0xF : ((1 << rem_) - 1);                                                    \
      const __m128i vr_ = _mm_loadu_si128(reinterpret_cast<const __m128i*>(gRes + ci_));                            \
      const int eqM_ = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(vr_, vResI)));                              \
      const int m_ = laneM_ & (~eqM_);                                                                              \
      if (m_ == 0) continue;                                                                                        \
      const __m256d d0_ = _mm256_sub_pd(vti0, _mm256_loadu_pd(gTx + ci_));                                          \
      const __m256d d1_ = _mm256_sub_pd(vti1, _mm256_loadu_pd(gTy + ci_));                                          \
      const __m256d d2_ = _mm256_sub_pd(vti2, _mm256_loadu_pd(gTz + ci_));                                          \
      const __m256d st_ = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(vEps, _mm256_mul_pd(d0_, d0_)),                 \
                                                      _mm256_mul_pd(d1_, d1_)),                                     \
                                        _mm256_mul_pd(d2_, d2_));                                                   \
      const int kCand_ = _mm256_movemask_pd(_mm256_cmp_pd(st_, v225_01, _CMP_LT_OQ)) & m_;                          \
      if (kCand_ == 0) continue;                                                                                    \
      const __m256d dt_ = _mm256_sqrt_pd(st_);                                                                      \
      const int kAct_ = _mm256_movemask_pd(_mm256_cmp_pd(dt_, v15, _CMP_LT_OQ)) & kCand_;                           \
      if (kAct_ == 0) continue;                                                                                     \
      const __m256d e0_ = _mm256_sub_pd(vpi0, _mm256_loadu_pd(gPx + ci_));                                          \
      const __m256d e1_ = _mm256_sub_pd(vpi1, _mm256_loadu_pd(gPy + ci_));                                          \
      const __m256d e2_ = _mm256_sub_pd(vpi2, _mm256_loadu_pd(gPz + ci_));                                          \
      const __m256d sp_ = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(vEps, _mm256_mul_pd(e0_, e0_)),                 \
                                                      _mm256_mul_pd(e1_, e1_)),                                     \
                                        _mm256_mul_pd(e2_, e2_));                                                   \
      const __m256d dp_ = _mm256_sqrt_pd(sp_);                                                                      \
      const __m256d l1_ = _mm256_andnot_pd(vSignMask, _mm256_sub_pd(dt_, dp_));                                     \
      const int m40_ = _mm256_movemask_pd(_mm256_cmp_pd(l1_, v40, _CMP_LT_OQ)) & kAct_;                             \
      const int m20_ = _mm256_movemask_pd(_mm256_cmp_pd(l1_, v20, _CMP_LT_OQ)) & kAct_;                             \
      const int m10_ = _mm256_movemask_pd(_mm256_cmp_pd(l1_, v10, _CMP_LT_OQ)) & kAct_;                             \
      const int m05_ = _mm256_movemask_pd(_mm256_cmp_pd(l1_, v05, _CMP_LT_OQ)) & kAct_;                             \
      q4 += (uint64_t)(kPop4[m40_] + kPop4[m20_] + kPop4[m10_] + kPop4[m05_]);                                      \
      cnt += (uint64_t)kPop4[kAct_];                                                                                \
    }                                                                                                               \
  } while (0)

  if (grid.mode == ClashGridMode::Dense3D) {
    const int64_t cx = (int64_t)std::floor((ti0 - grid.minX) * grid.invCellSize);
    const int64_t cy = (int64_t)std::floor((ti1 - grid.minY) * grid.invCellSize);
    const int64_t cz = (int64_t)std::floor((ti2 - grid.minZ) * grid.invCellSize);
    const int64_t x0 = std::max<int64_t>(0, cx - 1), x1 = std::min<int64_t>(grid.nx - 1, cx + 1);
    const int64_t y0 = std::max<int64_t>(0, cy - 1), y1 = std::min<int64_t>(grid.ny - 1, cy + 1);
    const int64_t z0 = std::max<int64_t>(0, cz - 1), z1 = std::min<int64_t>(grid.nz - 1, cz + 1);
    if (x0 <= x1 && y0 <= y1 && z0 <= z1) {
      for (int64_t ix = x0; ix <= x1; ++ix) {
        const int64_t xBase = ix * grid.ny;
        for (int64_t iy = y0; iy <= y1; ++iy) {
          const int64_t xyBase = (xBase + iy) * grid.nz;
          const uint32_t b = cellOffset[(size_t)(xyBase + z0)];
          const uint32_t e = cellOffset[(size_t)(xyBase + z1 + 1)];
          if (b < e) { AF2_LDDT_DIR_SLICE_AVX2_NOFMA(b, e); }
        }
      }
    }
  } else {
    const int64_t cx = (int64_t)std::floor(ti0 * grid.invCellSize);
    const int64_t cy = (int64_t)std::floor(ti1 * grid.invCellSize);
    const int64_t cz = (int64_t)std::floor(ti2 * grid.invCellSize);
    for (int64_t dx = -1; dx <= 1; ++dx)
      for (int64_t dy = -1; dy <= 1; ++dy)
        for (int64_t dz = -1; dz <= 1; ++dz) {
          const int32_t cid = grid.lookupHashCell(cx + dx, cy + dy, cz + dz);
          if (cid >= 0) {
            const uint32_t b = cellOffset[(size_t)cid], e = cellOffset[(size_t)cid + 1];
            if (b < e) { AF2_LDDT_DIR_SLICE_AVX2_NOFMA(b, e); }
          }
        }
  }
#undef AF2_LDDT_DIR_SLICE_AVX2_NOFMA
  q4Out = q4;
  cntOut = cnt;
}

#if AF2LOSS_CLASH_SIMD_RUNTIME || (defined(__AVX2__) && defined(__FMA__))
#if AF2LOSS_CLASH_SIMD_RUNTIME
#if defined(__clang__)
__attribute__((target("avx2,fma")))
#else
__attribute__((target("avx2,fma"), optimize("fp-contract=off")))
#endif
#endif
static inline void lddtSymWorkerAvx2Fma(
    const GridVoxel* __restrict__ voxels, const VoxelPairTask* __restrict__ tasks, size_t tid, size_t stride, size_t nTasks,
    const double* __restrict__ gTx, const double* __restrict__ gTy, const double* __restrict__ gTz,
    const double* __restrict__ gPx, const double* __restrict__ gPy, const double* __restrict__ gPz,
    uint32_t* __restrict__ q4W, uint32_t* __restrict__ cntW) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const __m256d vEps = _mm256_set1_pd(1e-10);
  const __m256d v225_01 = _mm256_set1_pd(225.01);
  const __m256d v15 = _mm256_set1_pd(15.0);
  const __m256d v40 = _mm256_set1_pd(4.0), v20 = _mm256_set1_pd(2.0);
  const __m256d v10 = _mm256_set1_pd(1.0), v05 = _mm256_set1_pd(0.5);
  const __m256d vSignMask = _mm256_set1_pd(-0.0);
  const __m128i vBit = _mm_setr_epi32(1, 2, 4, 8);
  static constexpr uint8_t kPop4[16] = {0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4};

  for (size_t ti = tid; ti < nTasks; ti += stride) {
    const GridVoxel& bkA = voxels[tasks[ti].bA];
    const GridVoxel& bkB = voxels[tasks[ti].bB];
    const bool self = (tasks[ti].bA == tasks[ti].bB);
    const uint32_t sA = bkA.start, eA = bkA.end;
    const uint32_t sB = bkB.start, eB = bkB.end;
    for (uint32_t pA = sA; pA < eA; ++pA) {
      const double ti0 = gTx[pA], ti1 = gTy[pA], ti2 = gTz[pA];
      if (!self) {
        const double dxB = ti0 < bkB.minX ? bkB.minX - ti0 : (ti0 > bkB.maxX ? ti0 - bkB.maxX : 0.0);
        const double dyB = ti1 < bkB.minY ? bkB.minY - ti1 : (ti1 > bkB.maxY ? ti1 - bkB.maxY : 0.0);
        const double dzB = ti2 < bkB.minZ ? bkB.minZ - ti2 : (ti2 > bkB.maxZ ? ti2 - bkB.maxZ : 0.0);
        if (dxB * dxB + dyB * dyB + dzB * dzB > 225.5) continue;
      }
      const double pi0 = gPx[pA], pi1 = gPy[pA], pi2 = gPz[pA];
      const __m256d vti0 = _mm256_set1_pd(ti0), vti1 = _mm256_set1_pd(ti1), vti2 = _mm256_set1_pd(ti2);
      const __m256d vpi0 = _mm256_set1_pd(pi0), vpi1 = _mm256_set1_pd(pi1), vpi2 = _mm256_set1_pd(pi2);
      uint32_t q4A = 0, cntA = 0;

      const uint32_t bStart = self ? (pA + 1u) : sB;
      for (uint32_t pB = bStart; pB < eB; pB += 4u) {
        const uint32_t rem = eB - pB;
        const int laneM = (rem >= 4u) ? 0xF : ((1 << rem) - 1);
        const __m256d d0 = _mm256_sub_pd(vti0, _mm256_loadu_pd(gTx + pB));
        const __m256d d1 = _mm256_sub_pd(vti1, _mm256_loadu_pd(gTy + pB));
        const __m256d d2 = _mm256_sub_pd(vti2, _mm256_loadu_pd(gTz + pB));
        const __m256d st = _mm256_fmadd_pd(d2, d2, _mm256_fmadd_pd(d1, d1, _mm256_fmadd_pd(d0, d0, vEps)));
        const int kCand = _mm256_movemask_pd(_mm256_cmp_pd(st, v225_01, _CMP_LT_OQ)) & laneM;
        if (kCand == 0) continue;
        const __m256d dt = _mm256_sqrt_pd(st);
        const int kAct = _mm256_movemask_pd(_mm256_cmp_pd(dt, v15, _CMP_LT_OQ)) & kCand;
        if (kAct == 0) continue;
        const __m256d e0 = _mm256_sub_pd(vpi0, _mm256_loadu_pd(gPx + pB));
        const __m256d e1 = _mm256_sub_pd(vpi1, _mm256_loadu_pd(gPy + pB));
        const __m256d e2 = _mm256_sub_pd(vpi2, _mm256_loadu_pd(gPz + pB));
        const __m256d sp = _mm256_fmadd_pd(e2, e2, _mm256_fmadd_pd(e1, e1, _mm256_fmadd_pd(e0, e0, vEps)));
        const __m256d dp = _mm256_sqrt_pd(sp);
        const __m256d l1 = _mm256_andnot_pd(vSignMask, _mm256_sub_pd(dt, dp));
        const int m40 = _mm256_movemask_pd(_mm256_cmp_pd(l1, v40, _CMP_LT_OQ)) & kAct;
        const int m20 = _mm256_movemask_pd(_mm256_cmp_pd(l1, v20, _CMP_LT_OQ)) & kAct;
        const int m10 = _mm256_movemask_pd(_mm256_cmp_pd(l1, v10, _CMP_LT_OQ)) & kAct;
        const int m05 = _mm256_movemask_pd(_mm256_cmp_pd(l1, v05, _CMP_LT_OQ)) & kAct;
        q4A += (uint32_t)(kPop4[m40] + kPop4[m20] + kPop4[m10] + kPop4[m05]);
        cntA += (uint32_t)kPop4[kAct];

        const __m128i nCnt = _mm_cmpeq_epi32(_mm_and_si128(_mm_set1_epi32(kAct), vBit), vBit);
        const __m128i n40 = _mm_cmpeq_epi32(_mm_and_si128(_mm_set1_epi32(m40), vBit), vBit);
        const __m128i n20 = _mm_cmpeq_epi32(_mm_and_si128(_mm_set1_epi32(m20), vBit), vBit);
        const __m128i n10 = _mm_cmpeq_epi32(_mm_and_si128(_mm_set1_epi32(m10), vBit), vBit);
        const __m128i n05 = _mm_cmpeq_epi32(_mm_and_si128(_mm_set1_epi32(m05), vBit), vBit);
        const __m128i nQ4 = _mm_add_epi32(_mm_add_epi32(n40, n20), _mm_add_epi32(n10, n05));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(cntW + pB),
                         _mm_sub_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(cntW + pB)), nCnt));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q4W + pB),
                         _mm_sub_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q4W + pB)), nQ4));
      }
      q4W[pA] += q4A;
      cntW[pA] += cntA;
    }
  }
}

#if AF2LOSS_CLASH_SIMD_RUNTIME
#if defined(__clang__)
__attribute__((target("avx2,fma")))
#else
__attribute__((target("avx2,fma"), optimize("fp-contract=off")))
#endif
#endif
static inline void lddtDirResidueAvx2Fma(
    const ClashSpatialGrid& grid, int resI,
    double ti0, double ti1, double ti2, double pi0, double pi1, double pi2,
    uint64_t& q4Out, uint64_t& cntOut) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  if (grid.mode == ClashGridMode::Empty) return;
  const double* __restrict__ gTx = grid.px.data();
  const double* __restrict__ gTy = grid.py.data();
  const double* __restrict__ gTz = grid.pz.data();
  const double* __restrict__ gPx = grid.qx.data();
  const double* __restrict__ gPy = grid.qy.data();
  const double* __restrict__ gPz = grid.qz.data();
  const int32_t* __restrict__ gRes = grid.res.data();
  const uint32_t* __restrict__ cellOffset = grid.cellOffset.data();

  const __m256d vti0 = _mm256_set1_pd(ti0), vti1 = _mm256_set1_pd(ti1), vti2 = _mm256_set1_pd(ti2);
  const __m256d vpi0 = _mm256_set1_pd(pi0), vpi1 = _mm256_set1_pd(pi1), vpi2 = _mm256_set1_pd(pi2);
  const __m256d vEps = _mm256_set1_pd(1e-10);
  const __m256d v225_01 = _mm256_set1_pd(225.01);
  const __m256d v15 = _mm256_set1_pd(15.0);
  const __m256d v40 = _mm256_set1_pd(4.0), v20 = _mm256_set1_pd(2.0);
  const __m256d v10 = _mm256_set1_pd(1.0), v05 = _mm256_set1_pd(0.5);
  const __m256d vSignMask = _mm256_set1_pd(-0.0);
  const __m128i vResI = _mm_set1_epi32(resI);
  static constexpr uint8_t kPop4[16] = {0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4};

  uint64_t q4 = 0, cnt = 0;

#define AF2_LDDT_DIR_SLICE_AVX2_FMA(CBEG, CEND)                                                                     \
  do {                                                                                                              \
    for (uint32_t ci_ = (CBEG); ci_ < (CEND); ci_ += 4u) {                                                          \
      const uint32_t rem_ = (CEND) - ci_;                                                                           \
      const int laneM_ = (rem_ >= 4u) ? 0xF : ((1 << rem_) - 1);                                                    \
      const __m128i vr_ = _mm_loadu_si128(reinterpret_cast<const __m128i*>(gRes + ci_));                            \
      const int eqM_ = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(vr_, vResI)));                              \
      const int m_ = laneM_ & (~eqM_);                                                                              \
      if (m_ == 0) continue;                                                                                        \
      const __m256d d0_ = _mm256_sub_pd(vti0, _mm256_loadu_pd(gTx + ci_));                                          \
      const __m256d d1_ = _mm256_sub_pd(vti1, _mm256_loadu_pd(gTy + ci_));                                          \
      const __m256d d2_ = _mm256_sub_pd(vti2, _mm256_loadu_pd(gTz + ci_));                                          \
      const __m256d st_ = _mm256_fmadd_pd(d2_, d2_, _mm256_fmadd_pd(d1_, d1_, _mm256_fmadd_pd(d0_, d0_, vEps)));    \
      const int kCand_ = _mm256_movemask_pd(_mm256_cmp_pd(st_, v225_01, _CMP_LT_OQ)) & m_;                          \
      if (kCand_ == 0) continue;                                                                                    \
      const __m256d dt_ = _mm256_sqrt_pd(st_);                                                                      \
      const int kAct_ = _mm256_movemask_pd(_mm256_cmp_pd(dt_, v15, _CMP_LT_OQ)) & kCand_;                           \
      if (kAct_ == 0) continue;                                                                                     \
      const __m256d e0_ = _mm256_sub_pd(vpi0, _mm256_loadu_pd(gPx + ci_));                                          \
      const __m256d e1_ = _mm256_sub_pd(vpi1, _mm256_loadu_pd(gPy + ci_));                                          \
      const __m256d e2_ = _mm256_sub_pd(vpi2, _mm256_loadu_pd(gPz + ci_));                                          \
      const __m256d sp_ = _mm256_fmadd_pd(e2_, e2_, _mm256_fmadd_pd(e1_, e1_, _mm256_fmadd_pd(e0_, e0_, vEps)));    \
      const __m256d dp_ = _mm256_sqrt_pd(sp_);                                                                      \
      const __m256d l1_ = _mm256_andnot_pd(vSignMask, _mm256_sub_pd(dt_, dp_));                                     \
      const int m40_ = _mm256_movemask_pd(_mm256_cmp_pd(l1_, v40, _CMP_LT_OQ)) & kAct_;                             \
      const int m20_ = _mm256_movemask_pd(_mm256_cmp_pd(l1_, v20, _CMP_LT_OQ)) & kAct_;                             \
      const int m10_ = _mm256_movemask_pd(_mm256_cmp_pd(l1_, v10, _CMP_LT_OQ)) & kAct_;                             \
      const int m05_ = _mm256_movemask_pd(_mm256_cmp_pd(l1_, v05, _CMP_LT_OQ)) & kAct_;                             \
      q4 += (uint64_t)(kPop4[m40_] + kPop4[m20_] + kPop4[m10_] + kPop4[m05_]);                                      \
      cnt += (uint64_t)kPop4[kAct_];                                                                                \
    }                                                                                                               \
  } while (0)

  if (grid.mode == ClashGridMode::Dense3D) {
    const int64_t cx = (int64_t)std::floor((ti0 - grid.minX) * grid.invCellSize);
    const int64_t cy = (int64_t)std::floor((ti1 - grid.minY) * grid.invCellSize);
    const int64_t cz = (int64_t)std::floor((ti2 - grid.minZ) * grid.invCellSize);
    const int64_t x0 = std::max<int64_t>(0, cx - 1), x1 = std::min<int64_t>(grid.nx - 1, cx + 1);
    const int64_t y0 = std::max<int64_t>(0, cy - 1), y1 = std::min<int64_t>(grid.ny - 1, cy + 1);
    const int64_t z0 = std::max<int64_t>(0, cz - 1), z1 = std::min<int64_t>(grid.nz - 1, cz + 1);
    if (x0 <= x1 && y0 <= y1 && z0 <= z1) {
      for (int64_t ix = x0; ix <= x1; ++ix) {
        const int64_t xBase = ix * grid.ny;
        for (int64_t iy = y0; iy <= y1; ++iy) {
          const int64_t xyBase = (xBase + iy) * grid.nz;
          const uint32_t b = cellOffset[(size_t)(xyBase + z0)];
          const uint32_t e = cellOffset[(size_t)(xyBase + z1 + 1)];
          if (b < e) { AF2_LDDT_DIR_SLICE_AVX2_FMA(b, e); }
        }
      }
    }
  } else {
    const int64_t cx = (int64_t)std::floor(ti0 * grid.invCellSize);
    const int64_t cy = (int64_t)std::floor(ti1 * grid.invCellSize);
    const int64_t cz = (int64_t)std::floor(ti2 * grid.invCellSize);
    for (int64_t dx = -1; dx <= 1; ++dx)
      for (int64_t dy = -1; dy <= 1; ++dy)
        for (int64_t dz = -1; dz <= 1; ++dz) {
          const int32_t cid = grid.lookupHashCell(cx + dx, cy + dy, cz + dz);
          if (cid >= 0) {
            const uint32_t b = cellOffset[(size_t)cid], e = cellOffset[(size_t)cid + 1];
            if (b < e) { AF2_LDDT_DIR_SLICE_AVX2_FMA(b, e); }
          }
        }
  }
#undef AF2_LDDT_DIR_SLICE_AVX2_FMA
  q4Out = q4;
  cntOut = cnt;
}
#endif
#endif

inline void fapeRowScalar(const double* __restrict__ r, const double* __restrict__ rt, double fmf,
                          size_t M, const double* __restrict__ px, const double* __restrict__ py,
                          const double* __restrict__ pz, const double* __restrict__ tx,
                          const double* __restrict__ ty, const double* __restrict__ tz,
                          const double* __restrict__ pmp, double lengthScale, double clamp,
                          double scale, double Z, double eps, bool needGrad, double& sInOut, double* __restrict__ dR,
                          double* __restrict__ wx, double* __restrict__ wy, double* __restrict__ wz) {
  const double r0 = r[0], r1 = r[1], r2 = r[2], r3 = r[3], r4 = r[4], r5 = r[5];
  const double r6 = r[6], r7 = r[7], r8 = r[8], r9 = r[9], r10 = r[10], r11 = r[11];
  const double rt0 = rt[0], rt1 = rt[1], rt2 = rt[2], rt3 = rt[3], rt4 = rt[4], rt5 = rt[5];
  const double rt6 = rt[6], rt7 = rt[7], rt8 = rt[8], rt9 = rt[9], rt10 = rt[10], rt11 = rt[11];
  const bool hasClamp = clamp > 0.0;
  double s = sInOut;
  if (!needGrad) {
    for (size_t k = 0; k < M; ++k) {
      const double v0 = px[k] - r9, v1 = py[k] - r10, v2 = pz[k] - r11;
      const double lp0 = r0 * v0 + r3 * v1 + r6 * v2;
      const double lp1 = r1 * v0 + r4 * v1 + r7 * v2;
      const double lp2 = r2 * v0 + r5 * v1 + r8 * v2;
      const double u0 = tx[k] - rt9, u1 = ty[k] - rt10, u2 = tz[k] - rt11;
      const double lt0 = rt0 * u0 + rt3 * u1 + rt6 * u2;
      const double lt1 = rt1 * u0 + rt4 * u1 + rt7 * u2;
      const double lt2 = rt2 * u0 + rt5 * u1 + rt8 * u2;
      const double d0 = lp0 - lt0, d1 = lp1 - lt1, d2 = lp2 - lt2;
      const double e = sqrtNonNeg(d0 * d0 + d1 * d1 + d2 * d2 + eps);
      const double wgt = fmf * pmp[k] / lengthScale;
      const bool cl = hasClamp && e > clamp;
      s += wgt * (cl ? clamp : e);
    }
    sInOut = s;
    return;
  }
  const bool doWx = (wx != nullptr);
  double dr0 = dR[0], dr1 = dR[1], dr2 = dR[2], dr3 = dR[3], dr4 = dR[4], dr5 = dR[5];
  double dr6 = dR[6], dr7 = dR[7], dr8 = dR[8], dr9 = dR[9], dr10 = dR[10], dr11 = dR[11];
  for (size_t k = 0; k < M; ++k) {
    const double v0 = px[k] - r9, v1 = py[k] - r10, v2 = pz[k] - r11;
    const double lp0 = r0 * v0 + r3 * v1 + r6 * v2;
    const double lp1 = r1 * v0 + r4 * v1 + r7 * v2;
    const double lp2 = r2 * v0 + r5 * v1 + r8 * v2;
    const double u0 = tx[k] - rt9, u1 = ty[k] - rt10, u2 = tz[k] - rt11;
    const double lt0 = rt0 * u0 + rt3 * u1 + rt6 * u2;
    const double lt1 = rt1 * u0 + rt4 * u1 + rt7 * u2;
    const double lt2 = rt2 * u0 + rt5 * u1 + rt8 * u2;
    const double d0 = lp0 - lt0, d1 = lp1 - lt1, d2 = lp2 - lt2;
    const double e = sqrtNonNeg(d0 * d0 + d1 * d1 + d2 * d2 + eps);
    const double wgt = fmf * pmp[k] / lengthScale;
    const bool cl = hasClamp && e > clamp;
    s += wgt * (cl ? clamp : e);
    if (cl) continue;
    const double g0 = scale * wgt / (Z * e);
    const double gx = g0 * d0, gy = g0 * d1, gz = g0 * d2;
    const double dv0 = r0 * gx + r1 * gy + r2 * gz;
    const double dv1 = r3 * gx + r4 * gy + r5 * gz;
    const double dv2 = r6 * gx + r7 * gy + r8 * gz;
    dr0 += v0 * gx; dr1 += v0 * gy; dr2 += v0 * gz;
    dr3 += v1 * gx; dr4 += v1 * gy; dr5 += v1 * gz;
    dr6 += v2 * gx; dr7 += v2 * gy; dr8 += v2 * gz;
    if (doWx) { wx[k] += dv0; wy[k] += dv1; wz[k] += dv2; }
    dr9 -= dv0; dr10 -= dv1; dr11 -= dv2;
  }
  dR[0] = dr0; dR[1] = dr1; dR[2] = dr2; dR[3] = dr3; dR[4] = dr4; dR[5] = dr5;
  dR[6] = dr6; dR[7] = dr7; dR[8] = dr8; dR[9] = dr9; dR[10] = dr10; dR[11] = dr11;
  sInOut = s;
}

// Single-pass scalar fused clamped+unclamped FAPE row (exact 0-ULP match to two fapeRowScalar calls).
inline void fapeDualRowScalar(const double* __restrict__ r, const double* __restrict__ rt, double fmf,
                              size_t M, const double* __restrict__ px, const double* __restrict__ py,
                              const double* __restrict__ pz, const double* __restrict__ tx,
                              const double* __restrict__ ty, const double* __restrict__ tz,
                              const double* __restrict__ pmp, double lengthScale, double clamp1,
                              double scale1, double scale2, double Z, double eps,
                              double& s1Out, double& s2Out, double* __restrict__ dR1, double* __restrict__ dR2,
                              double* __restrict__ wx1, double* __restrict__ wy1, double* __restrict__ wz1,
                              double* __restrict__ wx2, double* __restrict__ wy2, double* __restrict__ wz2) {
  const double r0 = r[0], r1 = r[1], r2 = r[2], r3 = r[3], r4 = r[4], r5 = r[5];
  const double r6 = r[6], r7 = r[7], r8 = r[8], r9 = r[9], r10 = r[10], r11 = r[11];
  const double rt0 = rt[0], rt1 = rt[1], rt2 = rt[2], rt3 = rt[3], rt4 = rt[4], rt5 = rt[5];
  const double rt6 = rt[6], rt7 = rt[7], rt8 = rt[8], rt9 = rt[9], rt10 = rt[10], rt11 = rt[11];
  const bool hasClamp = clamp1 > 0.0;
  double s1 = s1Out, s2 = s2Out;
  double a0 = dR1[0], a1 = dR1[1], a2 = dR1[2], a3 = dR1[3], a4 = dR1[4], a5 = dR1[5];
  double a6 = dR1[6], a7 = dR1[7], a8 = dR1[8], a9 = dR1[9], a10 = dR1[10], a11 = dR1[11];
  double b0 = dR2[0], b1 = dR2[1], b2 = dR2[2], b3 = dR2[3], b4 = dR2[4], b5 = dR2[5];
  double b6 = dR2[6], b7 = dR2[7], b8 = dR2[8], b9 = dR2[9], b10 = dR2[10], b11 = dR2[11];
  for (size_t k = 0; k < M; ++k) {
    const double v0 = px[k] - r9, v1 = py[k] - r10, v2 = pz[k] - r11;
    const double lp0 = r0 * v0 + r3 * v1 + r6 * v2;
    const double lp1 = r1 * v0 + r4 * v1 + r7 * v2;
    const double lp2 = r2 * v0 + r5 * v1 + r8 * v2;
    const double u0 = tx[k] - rt9, u1 = ty[k] - rt10, u2 = tz[k] - rt11;
    const double lt0 = rt0 * u0 + rt3 * u1 + rt6 * u2;
    const double lt1 = rt1 * u0 + rt4 * u1 + rt7 * u2;
    const double lt2 = rt2 * u0 + rt5 * u1 + rt8 * u2;
    const double d0 = lp0 - lt0, d1 = lp1 - lt1, d2 = lp2 - lt2;
    const double e = sqrtNonNeg(d0 * d0 + d1 * d1 + d2 * d2 + eps);
    const double wgt = fmf * pmp[k] / lengthScale;
    const double ze = Z * e;
    const bool cl = hasClamp && e > clamp1;
    s1 += wgt * (cl ? clamp1 : e);
    if (!cl) {
      const double g0 = scale1 * wgt / ze;
      const double gx = g0 * d0, gy = g0 * d1, gz = g0 * d2;
      const double dv0 = r0 * gx + r1 * gy + r2 * gz;
      const double dv1 = r3 * gx + r4 * gy + r5 * gz;
      const double dv2 = r6 * gx + r7 * gy + r8 * gz;
      a0 += v0 * gx; a1 += v0 * gy; a2 += v0 * gz;
      a3 += v1 * gx; a4 += v1 * gy; a5 += v1 * gz;
      a6 += v2 * gx; a7 += v2 * gy; a8 += v2 * gz;
      wx1[k] += dv0; wy1[k] += dv1; wz1[k] += dv2;
      a9 -= dv0; a10 -= dv1; a11 -= dv2;
    }
    s2 += wgt * e;
    {
      const double g0 = scale2 * wgt / ze;
      const double gx = g0 * d0, gy = g0 * d1, gz = g0 * d2;
      const double dv0 = r0 * gx + r1 * gy + r2 * gz;
      const double dv1 = r3 * gx + r4 * gy + r5 * gz;
      const double dv2 = r6 * gx + r7 * gy + r8 * gz;
      b0 += v0 * gx; b1 += v0 * gy; b2 += v0 * gz;
      b3 += v1 * gx; b4 += v1 * gy; b5 += v1 * gz;
      b6 += v2 * gx; b7 += v2 * gy; b8 += v2 * gz;
      wx2[k] += dv0; wy2[k] += dv1; wz2[k] += dv2;
      b9 -= dv0; b10 -= dv1; b11 -= dv2;
    }
  }
  dR1[0] = a0; dR1[1] = a1; dR1[2] = a2; dR1[3] = a3; dR1[4] = a4; dR1[5] = a5;
  dR1[6] = a6; dR1[7] = a7; dR1[8] = a8; dR1[9] = a9; dR1[10] = a10; dR1[11] = a11;
  dR2[0] = b0; dR2[1] = b1; dR2[2] = b2; dR2[3] = b3; dR2[4] = b4; dR2[5] = b5;
  dR2[6] = b6; dR2[7] = b7; dR2[8] = b8; dR2[9] = b9; dR2[10] = b10; dR2[11] = b11;
  s1Out = s1;
  s2Out = s2;
}

inline void renameAtomScalar(double px, double py, double pz, double gx0, double gy0, double gz0,
                             double ax0, double ay0, double az0, size_t M,
                             const double* __restrict__ ux, const double* __restrict__ uy, const double* __restrict__ uz,
                             const double* __restrict__ gx, const double* __restrict__ gy, const double* __restrict__ gz,
                             const double* __restrict__ ax, const double* __restrict__ ay, const double* __restrict__ az,
                             bool useCache, bool saveCache, double* __restrict__ dgCache, double* __restrict__ daCache,
                             double& s, double& sa) {
  if (useCache) {
    for (size_t k = 0; k < M; ++k) {
      const double dxp = px - ux[k], dyp = py - uy[k], dzp = pz - uz[k];
      double sp = 1e-10; sp += dxp * dxp; sp += dyp * dyp; sp += dzp * dzp;
      const double dp = sqrtNonNeg(sp);
      const double dg = daCache[k], da = dgCache[k];
      s += sqrtNonNeg(1e-10 + (dp - dg) * (dp - dg));
      sa += sqrtNonNeg(1e-10 + (dp - da) * (dp - da));
    }
  } else {
    const double* taxPtr = ax ? ax : gx;
    const double* tayPtr = ay ? ay : gy;
    const double* tazPtr = az ? az : gz;
    if (saveCache) {
      for (size_t k = 0; k < M; ++k) {
        const double dxp = px - ux[k], dyp = py - uy[k], dzp = pz - uz[k];
        double sp = 1e-10; sp += dxp * dxp; sp += dyp * dyp; sp += dzp * dzp;
        const double dp = sqrtNonNeg(sp);
        const double dxg = gx0 - gx[k], dyg = gy0 - gy[k], dzg = gz0 - gz[k];
        double sg = 1e-10; sg += dxg * dxg; sg += dyg * dyg; sg += dzg * dzg;
        const double dg = sqrtNonNeg(sg);
        const double dxa = ax0 - taxPtr[k], dya = ay0 - tayPtr[k], dza = az0 - tazPtr[k];
        double sAlt = 1e-10; sAlt += dxa * dxa; sAlt += dya * dya; sAlt += dza * dza;
        const double da = sqrtNonNeg(sAlt);
        dgCache[k] = dg; daCache[k] = da;
        s += sqrtNonNeg(1e-10 + (dp - dg) * (dp - dg));
        sa += sqrtNonNeg(1e-10 + (dp - da) * (dp - da));
      }
    } else {
      for (size_t k = 0; k < M; ++k) {
        const double dxp = px - ux[k], dyp = py - uy[k], dzp = pz - uz[k];
        double sp = 1e-10; sp += dxp * dxp; sp += dyp * dyp; sp += dzp * dzp;
        const double dp = sqrtNonNeg(sp);
        const double dxg = gx0 - gx[k], dyg = gy0 - gy[k], dzg = gz0 - gz[k];
        double sg = 1e-10; sg += dxg * dxg; sg += dyg * dyg; sg += dzg * dzg;
        const double dg = sqrtNonNeg(sg);
        const double dxa = ax0 - taxPtr[k], dya = ay0 - tayPtr[k], dza = az0 - tazPtr[k];
        double sAlt = 1e-10; sAlt += dxa * dxa; sAlt += dya * dya; sAlt += dza * dza;
        const double da = sqrtNonNeg(sAlt);
        s += sqrtNonNeg(1e-10 + (dp - dg) * (dp - dg));
        sa += sqrtNonNeg(1e-10 + (dp - da) * (dp - da));
      }
    }
  }
}

inline void paeE2RowScalar(const double* __restrict__ ri, const double* __restrict__ ti, size_t L,
                           const double* __restrict__ px, const double* __restrict__ py, const double* __restrict__ pz,
                           const double* __restrict__ gx, const double* __restrict__ gy, const double* __restrict__ gz,
                           double* __restrict__ e2Out) {
  const double r0 = ri[0], r1 = ri[1], r2 = ri[2], r3 = ri[3], r4 = ri[4], r5 = ri[5];
  const double r6 = ri[6], r7 = ri[7], r8 = ri[8], r9 = ri[9], r10 = ri[10], r11 = ri[11];
  const double t0 = ti[0], t1 = ti[1], t2 = ti[2], t3 = ti[3], t4 = ti[4], t5 = ti[5];
  const double t6 = ti[6], t7 = ti[7], t8 = ti[8], t9 = ti[9], t10 = ti[10], t11 = ti[11];
  for (size_t j = 0; j < L; ++j) {
    const double vp0 = px[j] - r9, vp1 = py[j] - r10, vp2 = pz[j] - r11;
    const double a0 = r0 * vp0 + r3 * vp1 + r6 * vp2;
    const double a1 = r1 * vp0 + r4 * vp1 + r7 * vp2;
    const double a2 = r2 * vp0 + r5 * vp1 + r8 * vp2;
    const double vt0 = gx[j] - t9, vt1 = gy[j] - t10, vt2 = gz[j] - t11;
    const double b0 = t0 * vt0 + t3 * vt1 + t6 * vt2;
    const double b1 = t1 * vt0 + t4 * vt1 + t7 * vt2;
    const double b2 = t2 * vt0 + t5 * vt1 + t8 * vt2;
    e2Out[j] = (a0 - b0) * (a0 - b0) + (a1 - b1) * (a1 - b1) + (a2 - b2) * (a2 - b2);
  }
}

#if !defined(__CUDACC__) && (defined(__x86_64__) || defined(_M_X64)) && \
    (AF2LOSS_CLASH_SIMD_RUNTIME || (defined(__AVX512F__) && defined(__AVX2__) && defined(__FMA__) && defined(__POPCNT__)))
#define AF2LOSS_FAPE_AVX512_AVAIL 1
#else
#define AF2LOSS_FAPE_AVX512_AVAIL 0
#endif

#if !defined(__CUDACC__) && (defined(__x86_64__) || defined(_M_X64)) && \
    (AF2LOSS_CLASH_SIMD_RUNTIME || defined(__AVX2__))
#define AF2LOSS_FAPE_AVX2_AVAIL 1
#else
#define AF2LOSS_FAPE_AVX2_AVAIL 0
#endif

#if AF2LOSS_FAPE_AVX2_AVAIL
#if AF2LOSS_CLASH_SIMD_RUNTIME || (defined(__AVX2__) && defined(__FMA__))
#if AF2LOSS_CLASH_SIMD_RUNTIME
#if defined(__clang__)
__attribute__((target("avx2,fma")))
#else
__attribute__((target("avx2,fma"), optimize("fp-contract=off")))
#endif
#endif
inline void renameAtomAvx2Fma(double px, double py, double pz, double gx0, double gy0, double gz0,
                              double ax0, double ay0, double az0, size_t M,
                              const double* __restrict__ ux, const double* __restrict__ uy, const double* __restrict__ uz,
                              const double* __restrict__ gx, const double* __restrict__ gy, const double* __restrict__ gz,
                              const double* __restrict__ ax, const double* __restrict__ ay, const double* __restrict__ az,
                              bool useCache, bool saveCache, double* __restrict__ dgCache, double* __restrict__ daCache,
                              double& s, double& sa) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const __m256d pxV = _mm256_set1_pd(px), pyV = _mm256_set1_pd(py), pzV = _mm256_set1_pd(pz);
  const __m256d gx0V = _mm256_set1_pd(gx0), gy0V = _mm256_set1_pd(gy0), gz0V = _mm256_set1_pd(gz0);
  const __m256d ax0V = _mm256_set1_pd(ax0), ay0V = _mm256_set1_pd(ay0), az0V = _mm256_set1_pd(az0);
  const __m256d epsV = _mm256_set1_pd(1e-10);
  size_t k = 0;
  for (; k + 4 <= M; k += 4) {
    const __m256d dxp = _mm256_sub_pd(pxV, _mm256_loadu_pd(ux + k));
    const __m256d dyp = _mm256_sub_pd(pyV, _mm256_loadu_pd(uy + k));
    const __m256d dzp = _mm256_sub_pd(pzV, _mm256_loadu_pd(uz + k));
    const __m256d dpV = _mm256_sqrt_pd(_mm256_fmadd_pd(dzp, dzp, _mm256_fmadd_pd(dyp, dyp, _mm256_fmadd_pd(dxp, dxp, epsV))));
    __m256d dgV, daV;
    if (useCache) {
      dgV = _mm256_loadu_pd(daCache + k);
      daV = _mm256_loadu_pd(dgCache + k);
    } else {
      const __m256d tgx = _mm256_loadu_pd(gx + k), tgy = _mm256_loadu_pd(gy + k), tgz = _mm256_loadu_pd(gz + k);
      const __m256d dxg = _mm256_sub_pd(gx0V, tgx), dyg = _mm256_sub_pd(gy0V, tgy), dzg = _mm256_sub_pd(gz0V, tgz);
      dgV = _mm256_sqrt_pd(_mm256_fmadd_pd(dzg, dzg, _mm256_fmadd_pd(dyg, dyg, _mm256_fmadd_pd(dxg, dxg, epsV))));
      const __m256d tax = ax ? _mm256_loadu_pd(ax + k) : tgx;
      const __m256d tay = ay ? _mm256_loadu_pd(ay + k) : tgy;
      const __m256d taz = az ? _mm256_loadu_pd(az + k) : tgz;
      const __m256d dxa = _mm256_sub_pd(ax0V, tax), dya = _mm256_sub_pd(ay0V, tay), dza = _mm256_sub_pd(az0V, taz);
      daV = _mm256_sqrt_pd(_mm256_fmadd_pd(dza, dza, _mm256_fmadd_pd(dya, dya, _mm256_fmadd_pd(dxa, dxa, epsV))));
      if (saveCache) {
        _mm256_storeu_pd(dgCache + k, dgV);
        _mm256_storeu_pd(daCache + k, daV);
      }
    }
    const __m256d eg = _mm256_sub_pd(dpV, dgV), ea = _mm256_sub_pd(dpV, daV);
    const __m256d esV = _mm256_sqrt_pd(_mm256_fmadd_pd(eg, eg, epsV));
    const __m256d esaV = _mm256_sqrt_pd(_mm256_fmadd_pd(ea, ea, epsV));
    alignas(32) double esA[4], esaA[4];
    _mm256_store_pd(esA, esV);
    _mm256_store_pd(esaA, esaV);
    s += esA[0]; s += esA[1]; s += esA[2]; s += esA[3];
    sa += esaA[0]; sa += esaA[1]; sa += esaA[2]; sa += esaA[3];
  }
  if (k < M) {
    renameAtomScalar(px, py, pz, gx0, gy0, gz0, ax0, ay0, az0, M - k,
                     ux + k, uy + k, uz + k, gx + k, gy + k, gz + k,
                     ax ? ax + k : nullptr, ay ? ay + k : nullptr, az ? az + k : nullptr,
                     useCache, saveCache, dgCache ? dgCache + k : nullptr, daCache ? daCache + k : nullptr, s, sa);
  }
}
#endif  // AF2LOSS_CLASH_SIMD_RUNTIME || (__AVX2__ && __FMA__)

// Non-FMA AVX2 target variants so hosts with AVX2 but without FMA never execute FMA instructions.
#if AF2LOSS_CLASH_SIMD_RUNTIME
#if defined(__clang__)
__attribute__((target("avx2")))
#else
__attribute__((target("avx2"), optimize("fp-contract=off")))
#endif
#endif
inline void fapeRowAvx2NoFma(const double* __restrict__ r, const double* __restrict__ rt, double fmf,
                             size_t M, const double* __restrict__ px, const double* __restrict__ py,
                             const double* __restrict__ pz, const double* __restrict__ tx,
                             const double* __restrict__ ty, const double* __restrict__ tz,
                             const double* __restrict__ pmp, double lengthScale, double clamp,
                             double scale, double Z, double eps, bool needGrad, double& sInOut, double* __restrict__ dR,
                             double* __restrict__ wx, double* __restrict__ wy, double* __restrict__ wz) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const __m256d r0 = _mm256_set1_pd(r[0]), r1 = _mm256_set1_pd(r[1]), r2 = _mm256_set1_pd(r[2]);
  const __m256d r3 = _mm256_set1_pd(r[3]), r4 = _mm256_set1_pd(r[4]), r5 = _mm256_set1_pd(r[5]);
  const __m256d r6 = _mm256_set1_pd(r[6]), r7 = _mm256_set1_pd(r[7]), r8 = _mm256_set1_pd(r[8]);
  const __m256d r9 = _mm256_set1_pd(r[9]), r10 = _mm256_set1_pd(r[10]), r11 = _mm256_set1_pd(r[11]);
  const __m256d rt0 = _mm256_set1_pd(rt[0]), rt1 = _mm256_set1_pd(rt[1]), rt2 = _mm256_set1_pd(rt[2]);
  const __m256d rt3 = _mm256_set1_pd(rt[3]), rt4 = _mm256_set1_pd(rt[4]), rt5 = _mm256_set1_pd(rt[5]);
  const __m256d rt6 = _mm256_set1_pd(rt[6]), rt7 = _mm256_set1_pd(rt[7]), rt8 = _mm256_set1_pd(rt[8]);
  const __m256d rt9 = _mm256_set1_pd(rt[9]), rt10 = _mm256_set1_pd(rt[10]), rt11 = _mm256_set1_pd(rt[11]);
  const __m256d fmfV = _mm256_set1_pd(fmf), lenV = _mm256_set1_pd(lengthScale), epsV = _mm256_set1_pd(eps);
  const __m256d clampV = _mm256_set1_pd(clamp), scaleV = _mm256_set1_pd(scale), zV = _mm256_set1_pd(Z);
  const __m256d infV = _mm256_set1_pd(std::numeric_limits<double>::infinity());
  const bool hasClamp = clamp > 0.0;
  const bool finiteClamp = hasClamp && std::isfinite(clamp);

  double s = sInOut;
  size_t k = 0;
  for (; k + 4 <= M; k += 4) {
    const __m256d v0 = _mm256_sub_pd(_mm256_loadu_pd(px + k), r9);
    const __m256d v1 = _mm256_sub_pd(_mm256_loadu_pd(py + k), r10);
    const __m256d v2 = _mm256_sub_pd(_mm256_loadu_pd(pz + k), r11);
    const __m256d lp0 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(r0, v0), _mm256_mul_pd(r3, v1)), _mm256_mul_pd(r6, v2));
    const __m256d lp1 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(r1, v0), _mm256_mul_pd(r4, v1)), _mm256_mul_pd(r7, v2));
    const __m256d lp2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(r2, v0), _mm256_mul_pd(r5, v1)), _mm256_mul_pd(r8, v2));

    const __m256d u0 = _mm256_sub_pd(_mm256_loadu_pd(tx + k), rt9);
    const __m256d u1 = _mm256_sub_pd(_mm256_loadu_pd(ty + k), rt10);
    const __m256d u2 = _mm256_sub_pd(_mm256_loadu_pd(tz + k), rt11);
    const __m256d lt0 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(rt0, u0), _mm256_mul_pd(rt3, u1)), _mm256_mul_pd(rt6, u2));
    const __m256d lt1 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(rt1, u0), _mm256_mul_pd(rt4, u1)), _mm256_mul_pd(rt7, u2));
    const __m256d lt2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(rt2, u0), _mm256_mul_pd(rt5, u1)), _mm256_mul_pd(rt8, u2));

    const __m256d d0 = _mm256_sub_pd(lp0, lt0), d1 = _mm256_sub_pd(lp1, lt1), d2 = _mm256_sub_pd(lp2, lt2);
    const __m256d sq = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(d0, d0), _mm256_mul_pd(d1, d1)), _mm256_mul_pd(d2, d2)), epsV);
    const __m256d eV = _mm256_sqrt_pd(sq);
    const __m256d wgtV = _mm256_div_pd(_mm256_mul_pd(fmfV, _mm256_loadu_pd(pmp + k)), lenV);

    if (!needGrad) {
      const __m256d chosen = hasClamp ? _mm256_blendv_pd(eV, clampV, _mm256_cmp_pd(eV, clampV, _CMP_GT_OQ)) : eV;
      alignas(32) double termA[4];
      _mm256_store_pd(termA, _mm256_mul_pd(wgtV, chosen));
      s += termA[0]; s += termA[1]; s += termA[2]; s += termA[3];
      continue;
    }

    const int okMask = finiteClamp ? _mm256_movemask_pd(_mm256_cmp_pd(eV, clampV, _CMP_LE_OQ))
                                   : (!hasClamp ? _mm256_movemask_pd(_mm256_cmp_pd(eV, infV, _CMP_LT_OQ)) : 0);
    if (okMask == 0xF) {
      const __m256d termV = _mm256_mul_pd(wgtV, eV);
      const __m256d g0V = _mm256_div_pd(_mm256_mul_pd(scaleV, wgtV), _mm256_mul_pd(zV, eV));
      const __m256d gx = _mm256_mul_pd(g0V, d0), gy = _mm256_mul_pd(g0V, d1), gz = _mm256_mul_pd(g0V, d2);
      const __m256d dv0 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(r0, gx), _mm256_mul_pd(r1, gy)), _mm256_mul_pd(r2, gz));
      const __m256d dv1 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(r3, gx), _mm256_mul_pd(r4, gy)), _mm256_mul_pd(r5, gz));
      const __m256d dv2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(r6, gx), _mm256_mul_pd(r7, gy)), _mm256_mul_pd(r8, gz));
      if (wx) {
        _mm256_storeu_pd(wx + k, _mm256_add_pd(_mm256_loadu_pd(wx + k), dv0));
        _mm256_storeu_pd(wy + k, _mm256_add_pd(_mm256_loadu_pd(wy + k), dv1));
        _mm256_storeu_pd(wz + k, _mm256_add_pd(_mm256_loadu_pd(wz + k), dv2));
      }
      alignas(32) double termA[4], v0A[4], v1A[4], v2A[4], gxA[4], gyA[4], gzA[4], dv0A[4], dv1A[4], dv2A[4];
      _mm256_store_pd(termA, termV);
      _mm256_store_pd(v0A, v0); _mm256_store_pd(v1A, v1); _mm256_store_pd(v2A, v2);
      _mm256_store_pd(gxA, gx); _mm256_store_pd(gyA, gy); _mm256_store_pd(gzA, gz);
      _mm256_store_pd(dv0A, dv0); _mm256_store_pd(dv1A, dv1); _mm256_store_pd(dv2A, dv2);
      for (int ln = 0; ln < 4; ++ln) {
        s += termA[ln];
        dR[0] += v0A[ln] * gxA[ln]; dR[1] += v0A[ln] * gyA[ln]; dR[2] += v0A[ln] * gzA[ln];
        dR[3] += v1A[ln] * gxA[ln]; dR[4] += v1A[ln] * gyA[ln]; dR[5] += v1A[ln] * gzA[ln];
        dR[6] += v2A[ln] * gxA[ln]; dR[7] += v2A[ln] * gyA[ln]; dR[8] += v2A[ln] * gzA[ln];
        dR[9] -= dv0A[ln]; dR[10] -= dv1A[ln]; dR[11] -= dv2A[ln];
      }
    } else {
      fapeRowScalar(r, rt, fmf, 4, px + k, py + k, pz + k, tx + k, ty + k, tz + k, pmp + k,
                    lengthScale, clamp, scale, Z, eps, true, s, dR,
                    wx ? wx + k : nullptr, wy ? wy + k : nullptr, wz ? wz + k : nullptr);
    }
  }
  if (k < M) {
    fapeRowScalar(r, rt, fmf, M - k, px + k, py + k, pz + k, tx + k, ty + k, tz + k, pmp + k,
                  lengthScale, clamp, scale, Z, eps, needGrad, s, dR,
                  wx ? wx + k : nullptr, wy ? wy + k : nullptr, wz ? wz + k : nullptr);
  }
  sInOut = s;
}

#if AF2LOSS_CLASH_SIMD_RUNTIME
#if defined(__clang__)
__attribute__((target("avx2")))
#else
__attribute__((target("avx2"), optimize("fp-contract=off")))
#endif
#endif
inline void fapeDualRowAvx2NoFma(const double* __restrict__ r, const double* __restrict__ rt, double fmf,
                                 size_t M, const double* __restrict__ px, const double* __restrict__ py,
                                 const double* __restrict__ pz, const double* __restrict__ tx,
                                 const double* __restrict__ ty, const double* __restrict__ tz,
                                 const double* __restrict__ pmp, double lengthScale, double clamp1,
                                 double scale1, double scale2, double Z, double eps,
                                 double& s1Out, double& s2Out, double* __restrict__ dR1, double* __restrict__ dR2,
                                 double* __restrict__ wx1, double* __restrict__ wy1, double* __restrict__ wz1,
                                 double* __restrict__ wx2, double* __restrict__ wy2, double* __restrict__ wz2) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const __m256d r0 = _mm256_set1_pd(r[0]), r1 = _mm256_set1_pd(r[1]), r2 = _mm256_set1_pd(r[2]);
  const __m256d r3 = _mm256_set1_pd(r[3]), r4 = _mm256_set1_pd(r[4]), r5 = _mm256_set1_pd(r[5]);
  const __m256d r6 = _mm256_set1_pd(r[6]), r7 = _mm256_set1_pd(r[7]), r8 = _mm256_set1_pd(r[8]);
  const __m256d r9 = _mm256_set1_pd(r[9]), r10 = _mm256_set1_pd(r[10]), r11 = _mm256_set1_pd(r[11]);
  const __m256d rt0 = _mm256_set1_pd(rt[0]), rt1 = _mm256_set1_pd(rt[1]), rt2 = _mm256_set1_pd(rt[2]);
  const __m256d rt3 = _mm256_set1_pd(rt[3]), rt4 = _mm256_set1_pd(rt[4]), rt5 = _mm256_set1_pd(rt[5]);
  const __m256d rt6 = _mm256_set1_pd(rt[6]), rt7 = _mm256_set1_pd(rt[7]), rt8 = _mm256_set1_pd(rt[8]);
  const __m256d rt9 = _mm256_set1_pd(rt[9]), rt10 = _mm256_set1_pd(rt[10]), rt11 = _mm256_set1_pd(rt[11]);
  const __m256d fmfV = _mm256_set1_pd(fmf), lenV = _mm256_set1_pd(lengthScale), epsV = _mm256_set1_pd(eps);
  const __m256d clampV = _mm256_set1_pd(clamp1), sc1V = _mm256_set1_pd(scale1), sc2V = _mm256_set1_pd(scale2), zV = _mm256_set1_pd(Z);
  const bool hasClamp = clamp1 > 0.0;
  const bool finiteClamp = hasClamp && std::isfinite(clamp1);

  double s1 = s1Out, s2 = s2Out;
  size_t k = 0;
  for (; k + 4 <= M; k += 4) {
    const __m256d v0 = _mm256_sub_pd(_mm256_loadu_pd(px + k), r9);
    const __m256d v1 = _mm256_sub_pd(_mm256_loadu_pd(py + k), r10);
    const __m256d v2 = _mm256_sub_pd(_mm256_loadu_pd(pz + k), r11);
    const __m256d lp0 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(r0, v0), _mm256_mul_pd(r3, v1)), _mm256_mul_pd(r6, v2));
    const __m256d lp1 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(r1, v0), _mm256_mul_pd(r4, v1)), _mm256_mul_pd(r7, v2));
    const __m256d lp2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(r2, v0), _mm256_mul_pd(r5, v1)), _mm256_mul_pd(r8, v2));

    const __m256d u0 = _mm256_sub_pd(_mm256_loadu_pd(tx + k), rt9);
    const __m256d u1 = _mm256_sub_pd(_mm256_loadu_pd(ty + k), rt10);
    const __m256d u2 = _mm256_sub_pd(_mm256_loadu_pd(tz + k), rt11);
    const __m256d lt0 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(rt0, u0), _mm256_mul_pd(rt3, u1)), _mm256_mul_pd(rt6, u2));
    const __m256d lt1 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(rt1, u0), _mm256_mul_pd(rt4, u1)), _mm256_mul_pd(rt7, u2));
    const __m256d lt2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(rt2, u0), _mm256_mul_pd(rt5, u1)), _mm256_mul_pd(rt8, u2));

    const __m256d d0 = _mm256_sub_pd(lp0, lt0), d1 = _mm256_sub_pd(lp1, lt1), d2 = _mm256_sub_pd(lp2, lt2);
    const __m256d sq = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(d0, d0), _mm256_mul_pd(d1, d1)), _mm256_mul_pd(d2, d2)), epsV);
    const __m256d eV = _mm256_sqrt_pd(sq);
    const __m256d wgtV = _mm256_div_pd(_mm256_mul_pd(fmfV, _mm256_loadu_pd(pmp + k)), lenV);

    if (finiteClamp && _mm256_movemask_pd(_mm256_cmp_pd(eV, clampV, _CMP_LE_OQ)) == 0xF) {
      const __m256d termV = _mm256_mul_pd(wgtV, eV);
      const __m256d zeV = _mm256_mul_pd(zV, eV);
      alignas(32) double termA[4], v0A[4], v1A[4], v2A[4];
      _mm256_store_pd(termA, termV);
      _mm256_store_pd(v0A, v0); _mm256_store_pd(v1A, v1); _mm256_store_pd(v2A, v2);
      {
        const __m256d g0V = _mm256_div_pd(_mm256_mul_pd(sc1V, wgtV), zeV);
        const __m256d gx = _mm256_mul_pd(g0V, d0), gy = _mm256_mul_pd(g0V, d1), gz = _mm256_mul_pd(g0V, d2);
        const __m256d dv0 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(r0, gx), _mm256_mul_pd(r1, gy)), _mm256_mul_pd(r2, gz));
        const __m256d dv1 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(r3, gx), _mm256_mul_pd(r4, gy)), _mm256_mul_pd(r5, gz));
        const __m256d dv2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(r6, gx), _mm256_mul_pd(r7, gy)), _mm256_mul_pd(r8, gz));
        _mm256_storeu_pd(wx1 + k, _mm256_add_pd(_mm256_loadu_pd(wx1 + k), dv0));
        _mm256_storeu_pd(wy1 + k, _mm256_add_pd(_mm256_loadu_pd(wy1 + k), dv1));
        _mm256_storeu_pd(wz1 + k, _mm256_add_pd(_mm256_loadu_pd(wz1 + k), dv2));
        alignas(32) double gxA[4], gyA[4], gzA[4], dv0A[4], dv1A[4], dv2A[4];
        _mm256_store_pd(gxA, gx); _mm256_store_pd(gyA, gy); _mm256_store_pd(gzA, gz);
        _mm256_store_pd(dv0A, dv0); _mm256_store_pd(dv1A, dv1); _mm256_store_pd(dv2A, dv2);
        for (int ln = 0; ln < 4; ++ln) {
          s1 += termA[ln];
          dR1[0] += v0A[ln] * gxA[ln]; dR1[1] += v0A[ln] * gyA[ln]; dR1[2] += v0A[ln] * gzA[ln];
          dR1[3] += v1A[ln] * gxA[ln]; dR1[4] += v1A[ln] * gyA[ln]; dR1[5] += v1A[ln] * gzA[ln];
          dR1[6] += v2A[ln] * gxA[ln]; dR1[7] += v2A[ln] * gyA[ln]; dR1[8] += v2A[ln] * gzA[ln];
          dR1[9] -= dv0A[ln]; dR1[10] -= dv1A[ln]; dR1[11] -= dv2A[ln];
        }
      }
      {
        const __m256d g0V = _mm256_div_pd(_mm256_mul_pd(sc2V, wgtV), zeV);
        const __m256d gx = _mm256_mul_pd(g0V, d0), gy = _mm256_mul_pd(g0V, d1), gz = _mm256_mul_pd(g0V, d2);
        const __m256d dv0 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(r0, gx), _mm256_mul_pd(r1, gy)), _mm256_mul_pd(r2, gz));
        const __m256d dv1 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(r3, gx), _mm256_mul_pd(r4, gy)), _mm256_mul_pd(r5, gz));
        const __m256d dv2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(r6, gx), _mm256_mul_pd(r7, gy)), _mm256_mul_pd(r8, gz));
        _mm256_storeu_pd(wx2 + k, _mm256_add_pd(_mm256_loadu_pd(wx2 + k), dv0));
        _mm256_storeu_pd(wy2 + k, _mm256_add_pd(_mm256_loadu_pd(wy2 + k), dv1));
        _mm256_storeu_pd(wz2 + k, _mm256_add_pd(_mm256_loadu_pd(wz2 + k), dv2));
        alignas(32) double gxA[4], gyA[4], gzA[4], dv0A[4], dv1A[4], dv2A[4];
        _mm256_store_pd(gxA, gx); _mm256_store_pd(gyA, gy); _mm256_store_pd(gzA, gz);
        _mm256_store_pd(dv0A, dv0); _mm256_store_pd(dv1A, dv1); _mm256_store_pd(dv2A, dv2);
        for (int ln = 0; ln < 4; ++ln) {
          s2 += termA[ln];
          dR2[0] += v0A[ln] * gxA[ln]; dR2[1] += v0A[ln] * gyA[ln]; dR2[2] += v0A[ln] * gzA[ln];
          dR2[3] += v1A[ln] * gxA[ln]; dR2[4] += v1A[ln] * gyA[ln]; dR2[5] += v1A[ln] * gzA[ln];
          dR2[6] += v2A[ln] * gxA[ln]; dR2[7] += v2A[ln] * gyA[ln]; dR2[8] += v2A[ln] * gzA[ln];
          dR2[9] -= dv0A[ln]; dR2[10] -= dv1A[ln]; dR2[11] -= dv2A[ln];
        }
      }
    } else {
      fapeDualRowScalar(r, rt, fmf, 4, px + k, py + k, pz + k, tx + k, ty + k, tz + k, pmp + k,
                        lengthScale, clamp1, scale1, scale2, Z, eps, s1, s2, dR1, dR2,
                        wx1 + k, wy1 + k, wz1 + k, wx2 + k, wy2 + k, wz2 + k);
    }
  }
  if (k < M) {
    fapeDualRowScalar(r, rt, fmf, M - k, px + k, py + k, pz + k, tx + k, ty + k, tz + k, pmp + k,
                      lengthScale, clamp1, scale1, scale2, Z, eps, s1, s2, dR1, dR2,
                      wx1 + k, wy1 + k, wz1 + k, wx2 + k, wy2 + k, wz2 + k);
  }
  s1Out = s1;
  s2Out = s2;
}

#if AF2LOSS_CLASH_SIMD_RUNTIME
#if defined(__clang__)
__attribute__((target("avx2")))
#else
__attribute__((target("avx2"), optimize("fp-contract=off")))
#endif
#endif
inline void renameAtomAvx2NoFma(double px, double py, double pz, double gx0, double gy0, double gz0,
                                double ax0, double ay0, double az0, size_t M,
                                const double* __restrict__ ux, const double* __restrict__ uy, const double* __restrict__ uz,
                                const double* __restrict__ gx, const double* __restrict__ gy, const double* __restrict__ gz,
                                const double* __restrict__ ax, const double* __restrict__ ay, const double* __restrict__ az,
                                bool useCache, bool saveCache, double* __restrict__ dgCache, double* __restrict__ daCache,
                                double& s, double& sa) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const __m256d pxV = _mm256_set1_pd(px), pyV = _mm256_set1_pd(py), pzV = _mm256_set1_pd(pz);
  const __m256d gx0V = _mm256_set1_pd(gx0), gy0V = _mm256_set1_pd(gy0), gz0V = _mm256_set1_pd(gz0);
  const __m256d ax0V = _mm256_set1_pd(ax0), ay0V = _mm256_set1_pd(ay0), az0V = _mm256_set1_pd(az0);
  const __m256d epsV = _mm256_set1_pd(1e-10);
  size_t k = 0;
  for (; k + 4 <= M; k += 4) {
    const __m256d dxp = _mm256_sub_pd(pxV, _mm256_loadu_pd(ux + k));
    const __m256d dyp = _mm256_sub_pd(pyV, _mm256_loadu_pd(uy + k));
    const __m256d dzp = _mm256_sub_pd(pzV, _mm256_loadu_pd(uz + k));
    const __m256d dpV = _mm256_sqrt_pd(_mm256_add_pd(
        _mm256_add_pd(_mm256_add_pd(epsV, _mm256_mul_pd(dxp, dxp)), _mm256_mul_pd(dyp, dyp)), _mm256_mul_pd(dzp, dzp)));
    __m256d dgV, daV;
    if (useCache) {
      dgV = _mm256_loadu_pd(daCache + k);
      daV = _mm256_loadu_pd(dgCache + k);
    } else {
      const __m256d tgx = _mm256_loadu_pd(gx + k), tgy = _mm256_loadu_pd(gy + k), tgz = _mm256_loadu_pd(gz + k);
      const __m256d dxg = _mm256_sub_pd(gx0V, tgx), dyg = _mm256_sub_pd(gy0V, tgy), dzg = _mm256_sub_pd(gz0V, tgz);
      dgV = _mm256_sqrt_pd(_mm256_add_pd(
          _mm256_add_pd(_mm256_add_pd(epsV, _mm256_mul_pd(dxg, dxg)), _mm256_mul_pd(dyg, dyg)), _mm256_mul_pd(dzg, dzg)));
      const __m256d tax = ax ? _mm256_loadu_pd(ax + k) : tgx;
      const __m256d tay = ay ? _mm256_loadu_pd(ay + k) : tgy;
      const __m256d taz = az ? _mm256_loadu_pd(az + k) : tgz;
      const __m256d dxa = _mm256_sub_pd(ax0V, tax), dya = _mm256_sub_pd(ay0V, tay), dza = _mm256_sub_pd(az0V, taz);
      daV = _mm256_sqrt_pd(_mm256_add_pd(
          _mm256_add_pd(_mm256_add_pd(epsV, _mm256_mul_pd(dxa, dxa)), _mm256_mul_pd(dya, dya)), _mm256_mul_pd(dza, dza)));
      if (saveCache) {
        _mm256_storeu_pd(dgCache + k, dgV);
        _mm256_storeu_pd(daCache + k, daV);
      }
    }
    const __m256d eg = _mm256_sub_pd(dpV, dgV), ea = _mm256_sub_pd(dpV, daV);
    const __m256d esV = _mm256_sqrt_pd(_mm256_add_pd(epsV, _mm256_mul_pd(eg, eg)));
    const __m256d esaV = _mm256_sqrt_pd(_mm256_add_pd(epsV, _mm256_mul_pd(ea, ea)));
    alignas(32) double esA[4], esaA[4];
    _mm256_store_pd(esA, esV);
    _mm256_store_pd(esaA, esaV);
    s += esA[0]; s += esA[1]; s += esA[2]; s += esA[3];
    sa += esaA[0]; sa += esaA[1]; sa += esaA[2]; sa += esaA[3];
  }
  if (k < M) {
    renameAtomScalar(px, py, pz, gx0, gy0, gz0, ax0, ay0, az0, M - k,
                     ux + k, uy + k, uz + k, gx + k, gy + k, gz + k,
                     ax ? ax + k : nullptr, ay ? ay + k : nullptr, az ? az + k : nullptr,
                     useCache, saveCache, dgCache ? dgCache + k : nullptr, daCache ? daCache + k : nullptr, s, sa);
  }
}

#if AF2LOSS_CLASH_SIMD_RUNTIME
#if defined(__clang__)
__attribute__((target("avx2")))
#else
__attribute__((target("avx2"), optimize("fp-contract=off")))
#endif
#endif
inline void paeE2RowAvx2NoFma(const double* __restrict__ ri, const double* __restrict__ ti, size_t L,
                              const double* __restrict__ px, const double* __restrict__ py, const double* __restrict__ pz,
                              const double* __restrict__ gx, const double* __restrict__ gy, const double* __restrict__ gz,
                              double* __restrict__ e2Out) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const __m256d r0 = _mm256_set1_pd(ri[0]), r1 = _mm256_set1_pd(ri[1]), r2 = _mm256_set1_pd(ri[2]);
  const __m256d r3 = _mm256_set1_pd(ri[3]), r4 = _mm256_set1_pd(ri[4]), r5 = _mm256_set1_pd(ri[5]);
  const __m256d r6 = _mm256_set1_pd(ri[6]), r7 = _mm256_set1_pd(ri[7]), r8 = _mm256_set1_pd(ri[8]);
  const __m256d r9 = _mm256_set1_pd(ri[9]), r10 = _mm256_set1_pd(ri[10]), r11 = _mm256_set1_pd(ri[11]);
  const __m256d t0 = _mm256_set1_pd(ti[0]), t1 = _mm256_set1_pd(ti[1]), t2 = _mm256_set1_pd(ti[2]);
  const __m256d t3 = _mm256_set1_pd(ti[3]), t4 = _mm256_set1_pd(ti[4]), t5 = _mm256_set1_pd(ti[5]);
  const __m256d t6 = _mm256_set1_pd(ti[6]), t7 = _mm256_set1_pd(ti[7]), t8 = _mm256_set1_pd(ti[8]);
  const __m256d t9 = _mm256_set1_pd(ti[9]), t10 = _mm256_set1_pd(ti[10]), t11 = _mm256_set1_pd(ti[11]);
  size_t j = 0;
  for (; j + 4 <= L; j += 4) {
    const __m256d vp0 = _mm256_sub_pd(_mm256_loadu_pd(px + j), r9);
    const __m256d vp1 = _mm256_sub_pd(_mm256_loadu_pd(py + j), r10);
    const __m256d vp2 = _mm256_sub_pd(_mm256_loadu_pd(pz + j), r11);
    const __m256d a0 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(r0, vp0), _mm256_mul_pd(r3, vp1)), _mm256_mul_pd(r6, vp2));
    const __m256d a1 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(r1, vp0), _mm256_mul_pd(r4, vp1)), _mm256_mul_pd(r7, vp2));
    const __m256d a2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(r2, vp0), _mm256_mul_pd(r5, vp1)), _mm256_mul_pd(r8, vp2));

    const __m256d vt0 = _mm256_sub_pd(_mm256_loadu_pd(gx + j), t9);
    const __m256d vt1 = _mm256_sub_pd(_mm256_loadu_pd(gy + j), t10);
    const __m256d vt2 = _mm256_sub_pd(_mm256_loadu_pd(gz + j), t11);
    const __m256d b0 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(t0, vt0), _mm256_mul_pd(t3, vt1)), _mm256_mul_pd(t6, vt2));
    const __m256d b1 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(t1, vt0), _mm256_mul_pd(t4, vt1)), _mm256_mul_pd(t7, vt2));
    const __m256d b2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(t2, vt0), _mm256_mul_pd(t5, vt1)), _mm256_mul_pd(t8, vt2));

    const __m256d d0 = _mm256_sub_pd(a0, b0), d1 = _mm256_sub_pd(a1, b1), d2 = _mm256_sub_pd(a2, b2);
    const __m256d e2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(d0, d0), _mm256_mul_pd(d1, d1)), _mm256_mul_pd(d2, d2));
    _mm256_storeu_pd(e2Out + j, e2);
  }
  if (j < L) {
    paeE2RowScalar(ri, ti, L - j, px + j, py + j, pz + j, gx + j, gy + j, gz + j, e2Out + j);
  }
}
#endif  // AF2LOSS_FAPE_AVX2_AVAIL

#if AF2LOSS_FAPE_AVX512_AVAIL
#if AF2LOSS_CLASH_SIMD_RUNTIME
#if defined(__clang__)
__attribute__((target("avx512f")))
#else
__attribute__((target("avx512f"), optimize("fp-contract=off")))
#endif
#endif
inline void fapeRowAvx512NoFma(const double* __restrict__ r, const double* __restrict__ rt, double fmf,
                               size_t M, const double* __restrict__ px, const double* __restrict__ py,
                               const double* __restrict__ pz, const double* __restrict__ tx,
                               const double* __restrict__ ty, const double* __restrict__ tz,
                               const double* __restrict__ pmp, double lengthScale, double clamp,
                               double scale, double Z, double eps, bool needGrad, double& sInOut, double* __restrict__ dR,
                               double* __restrict__ wx, double* __restrict__ wy, double* __restrict__ wz) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const __m512d r0 = _mm512_set1_pd(r[0]), r1 = _mm512_set1_pd(r[1]), r2 = _mm512_set1_pd(r[2]);
  const __m512d r3 = _mm512_set1_pd(r[3]), r4 = _mm512_set1_pd(r[4]), r5 = _mm512_set1_pd(r[5]);
  const __m512d r6 = _mm512_set1_pd(r[6]), r7 = _mm512_set1_pd(r[7]), r8 = _mm512_set1_pd(r[8]);
  const __m512d r9 = _mm512_set1_pd(r[9]), r10 = _mm512_set1_pd(r[10]), r11 = _mm512_set1_pd(r[11]);
  const __m512d rt0 = _mm512_set1_pd(rt[0]), rt1 = _mm512_set1_pd(rt[1]), rt2 = _mm512_set1_pd(rt[2]);
  const __m512d rt3 = _mm512_set1_pd(rt[3]), rt4 = _mm512_set1_pd(rt[4]), rt5 = _mm512_set1_pd(rt[5]);
  const __m512d rt6 = _mm512_set1_pd(rt[6]), rt7 = _mm512_set1_pd(rt[7]), rt8 = _mm512_set1_pd(rt[8]);
  const __m512d rt9 = _mm512_set1_pd(rt[9]), rt10 = _mm512_set1_pd(rt[10]), rt11 = _mm512_set1_pd(rt[11]);
  const __m512d fmfV = _mm512_set1_pd(fmf), lenV = _mm512_set1_pd(lengthScale), epsV = _mm512_set1_pd(eps);
  const __m512d clampV = _mm512_set1_pd(clamp), scaleV = _mm512_set1_pd(scale), zV = _mm512_set1_pd(Z);
  const __m512d infV = _mm512_set1_pd(std::numeric_limits<double>::infinity());
  const bool hasClamp = clamp > 0.0;
  const bool finiteClamp = hasClamp && std::isfinite(clamp);

  double s = sInOut;
  size_t k = 0;
  for (; k + 8 <= M; k += 8) {
    const __m512d v0 = _mm512_sub_pd(_mm512_loadu_pd(px + k), r9);
    const __m512d v1 = _mm512_sub_pd(_mm512_loadu_pd(py + k), r10);
    const __m512d v2 = _mm512_sub_pd(_mm512_loadu_pd(pz + k), r11);
    const __m512d lp0 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(r0, v0), _mm512_mul_pd(r3, v1)), _mm512_mul_pd(r6, v2));
    const __m512d lp1 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(r1, v0), _mm512_mul_pd(r4, v1)), _mm512_mul_pd(r7, v2));
    const __m512d lp2 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(r2, v0), _mm512_mul_pd(r5, v1)), _mm512_mul_pd(r8, v2));

    const __m512d u0 = _mm512_sub_pd(_mm512_loadu_pd(tx + k), rt9);
    const __m512d u1 = _mm512_sub_pd(_mm512_loadu_pd(ty + k), rt10);
    const __m512d u2 = _mm512_sub_pd(_mm512_loadu_pd(tz + k), rt11);
    const __m512d lt0 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(rt0, u0), _mm512_mul_pd(rt3, u1)), _mm512_mul_pd(rt6, u2));
    const __m512d lt1 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(rt1, u0), _mm512_mul_pd(rt4, u1)), _mm512_mul_pd(rt7, u2));
    const __m512d lt2 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(rt2, u0), _mm512_mul_pd(rt5, u1)), _mm512_mul_pd(rt8, u2));

    const __m512d d0 = _mm512_sub_pd(lp0, lt0), d1 = _mm512_sub_pd(lp1, lt1), d2 = _mm512_sub_pd(lp2, lt2);
    const __m512d sq = _mm512_add_pd(_mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(d0, d0), _mm512_mul_pd(d1, d1)), _mm512_mul_pd(d2, d2)), epsV);
    const __m512d eV = _mm512_sqrt_pd(sq);
    const __m512d wgtV = _mm512_div_pd(_mm512_mul_pd(fmfV, _mm512_loadu_pd(pmp + k)), lenV);

    if (!needGrad) {
      const __m512d chosen = hasClamp ? _mm512_mask_blend_pd(_mm512_cmp_pd_mask(eV, clampV, _CMP_GT_OQ), eV, clampV) : eV;
      alignas(64) double termA[8];
      _mm512_store_pd(termA, _mm512_mul_pd(wgtV, chosen));
      for (int ln = 0; ln < 8; ++ln) s += termA[ln];
      continue;
    }

    const __mmask8 okMask = finiteClamp ? _mm512_cmp_pd_mask(eV, clampV, _CMP_LE_OQ)
                                        : (!hasClamp ? _mm512_cmp_pd_mask(eV, infV, _CMP_LT_OQ) : (__mmask8)0);
    if (okMask == 0xFF) {
      const __m512d termV = _mm512_mul_pd(wgtV, eV);
      const __m512d g0V = _mm512_div_pd(_mm512_mul_pd(scaleV, wgtV), _mm512_mul_pd(zV, eV));
      const __m512d gx = _mm512_mul_pd(g0V, d0), gy = _mm512_mul_pd(g0V, d1), gz = _mm512_mul_pd(g0V, d2);
      const __m512d dv0 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(r0, gx), _mm512_mul_pd(r1, gy)), _mm512_mul_pd(r2, gz));
      const __m512d dv1 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(r3, gx), _mm512_mul_pd(r4, gy)), _mm512_mul_pd(r5, gz));
      const __m512d dv2 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(r6, gx), _mm512_mul_pd(r7, gy)), _mm512_mul_pd(r8, gz));
      if (wx) {
        _mm512_storeu_pd(wx + k, _mm512_add_pd(_mm512_loadu_pd(wx + k), dv0));
        _mm512_storeu_pd(wy + k, _mm512_add_pd(_mm512_loadu_pd(wy + k), dv1));
        _mm512_storeu_pd(wz + k, _mm512_add_pd(_mm512_loadu_pd(wz + k), dv2));
      }
      alignas(64) double termA[8], v0A[8], v1A[8], v2A[8], gxA[8], gyA[8], gzA[8], dv0A[8], dv1A[8], dv2A[8];
      _mm512_store_pd(termA, termV);
      _mm512_store_pd(v0A, v0); _mm512_store_pd(v1A, v1); _mm512_store_pd(v2A, v2);
      _mm512_store_pd(gxA, gx); _mm512_store_pd(gyA, gy); _mm512_store_pd(gzA, gz);
      _mm512_store_pd(dv0A, dv0); _mm512_store_pd(dv1A, dv1); _mm512_store_pd(dv2A, dv2);
      for (int ln = 0; ln < 8; ++ln) {
        s += termA[ln];
        dR[0] += v0A[ln] * gxA[ln]; dR[1] += v0A[ln] * gyA[ln]; dR[2] += v0A[ln] * gzA[ln];
        dR[3] += v1A[ln] * gxA[ln]; dR[4] += v1A[ln] * gyA[ln]; dR[5] += v1A[ln] * gzA[ln];
        dR[6] += v2A[ln] * gxA[ln]; dR[7] += v2A[ln] * gyA[ln]; dR[8] += v2A[ln] * gzA[ln];
        dR[9] -= dv0A[ln]; dR[10] -= dv1A[ln]; dR[11] -= dv2A[ln];
      }
    } else {
      fapeRowScalar(r, rt, fmf, 8, px + k, py + k, pz + k, tx + k, ty + k, tz + k, pmp + k,
                    lengthScale, clamp, scale, Z, eps, true, s, dR,
                    wx ? wx + k : nullptr, wy ? wy + k : nullptr, wz ? wz + k : nullptr);
    }
  }
  if (k < M) {
    fapeRowScalar(r, rt, fmf, M - k, px + k, py + k, pz + k, tx + k, ty + k, tz + k, pmp + k,
                  lengthScale, clamp, scale, Z, eps, needGrad, s, dR,
                  wx ? wx + k : nullptr, wy ? wy + k : nullptr, wz ? wz + k : nullptr);
  }
  sInOut = s;
}

#if AF2LOSS_CLASH_SIMD_RUNTIME
#if defined(__clang__)
__attribute__((target("avx512f")))
#else
__attribute__((target("avx512f"), optimize("fp-contract=off")))
#endif
#endif
inline void fapeDualRowAvx512NoFma(const double* __restrict__ r, const double* __restrict__ rt, double fmf,
                                   size_t M, const double* __restrict__ px, const double* __restrict__ py,
                                   const double* __restrict__ pz, const double* __restrict__ tx,
                                   const double* __restrict__ ty, const double* __restrict__ tz,
                                   const double* __restrict__ pmp, double lengthScale, double clamp1,
                                   double scale1, double scale2, double Z, double eps,
                                   double& s1Out, double& s2Out, double* __restrict__ dR1, double* __restrict__ dR2,
                                   double* __restrict__ wx1, double* __restrict__ wy1, double* __restrict__ wz1,
                                   double* __restrict__ wx2, double* __restrict__ wy2, double* __restrict__ wz2) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const __m512d r0 = _mm512_set1_pd(r[0]), r1 = _mm512_set1_pd(r[1]), r2 = _mm512_set1_pd(r[2]);
  const __m512d r3 = _mm512_set1_pd(r[3]), r4 = _mm512_set1_pd(r[4]), r5 = _mm512_set1_pd(r[5]);
  const __m512d r6 = _mm512_set1_pd(r[6]), r7 = _mm512_set1_pd(r[7]), r8 = _mm512_set1_pd(r[8]);
  const __m512d r9 = _mm512_set1_pd(r[9]), r10 = _mm512_set1_pd(r[10]), r11 = _mm512_set1_pd(r[11]);
  const __m512d rt0 = _mm512_set1_pd(rt[0]), rt1 = _mm512_set1_pd(rt[1]), rt2 = _mm512_set1_pd(rt[2]);
  const __m512d rt3 = _mm512_set1_pd(rt[3]), rt4 = _mm512_set1_pd(rt[4]), rt5 = _mm512_set1_pd(rt[5]);
  const __m512d rt6 = _mm512_set1_pd(rt[6]), rt7 = _mm512_set1_pd(rt[7]), rt8 = _mm512_set1_pd(rt[8]);
  const __m512d rt9 = _mm512_set1_pd(rt[9]), rt10 = _mm512_set1_pd(rt[10]), rt11 = _mm512_set1_pd(rt[11]);
  const __m512d fmfV = _mm512_set1_pd(fmf), lenV = _mm512_set1_pd(lengthScale), epsV = _mm512_set1_pd(eps);
  const __m512d clampV = _mm512_set1_pd(clamp1), sc1V = _mm512_set1_pd(scale1), sc2V = _mm512_set1_pd(scale2), zV = _mm512_set1_pd(Z);
  const bool hasClamp = clamp1 > 0.0;
  const bool finiteClamp = hasClamp && std::isfinite(clamp1);

  double s1 = s1Out, s2 = s2Out;
  size_t k = 0;
  for (; k + 8 <= M; k += 8) {
    const __m512d v0 = _mm512_sub_pd(_mm512_loadu_pd(px + k), r9);
    const __m512d v1 = _mm512_sub_pd(_mm512_loadu_pd(py + k), r10);
    const __m512d v2 = _mm512_sub_pd(_mm512_loadu_pd(pz + k), r11);
    const __m512d lp0 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(r0, v0), _mm512_mul_pd(r3, v1)), _mm512_mul_pd(r6, v2));
    const __m512d lp1 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(r1, v0), _mm512_mul_pd(r4, v1)), _mm512_mul_pd(r7, v2));
    const __m512d lp2 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(r2, v0), _mm512_mul_pd(r5, v1)), _mm512_mul_pd(r8, v2));

    const __m512d u0 = _mm512_sub_pd(_mm512_loadu_pd(tx + k), rt9);
    const __m512d u1 = _mm512_sub_pd(_mm512_loadu_pd(ty + k), rt10);
    const __m512d u2 = _mm512_sub_pd(_mm512_loadu_pd(tz + k), rt11);
    const __m512d lt0 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(rt0, u0), _mm512_mul_pd(rt3, u1)), _mm512_mul_pd(rt6, u2));
    const __m512d lt1 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(rt1, u0), _mm512_mul_pd(rt4, u1)), _mm512_mul_pd(rt7, u2));
    const __m512d lt2 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(rt2, u0), _mm512_mul_pd(rt5, u1)), _mm512_mul_pd(rt8, u2));

    const __m512d d0 = _mm512_sub_pd(lp0, lt0), d1 = _mm512_sub_pd(lp1, lt1), d2 = _mm512_sub_pd(lp2, lt2);
    const __m512d sq = _mm512_add_pd(_mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(d0, d0), _mm512_mul_pd(d1, d1)), _mm512_mul_pd(d2, d2)), epsV);
    const __m512d eV = _mm512_sqrt_pd(sq);
    const __m512d wgtV = _mm512_div_pd(_mm512_mul_pd(fmfV, _mm512_loadu_pd(pmp + k)), lenV);

    if (finiteClamp && _mm512_cmp_pd_mask(eV, clampV, _CMP_LE_OQ) == 0xFF) {
      const __m512d termV = _mm512_mul_pd(wgtV, eV);
      const __m512d zeV = _mm512_mul_pd(zV, eV);
      alignas(64) double termA[8], v0A[8], v1A[8], v2A[8];
      _mm512_store_pd(termA, termV);
      _mm512_store_pd(v0A, v0); _mm512_store_pd(v1A, v1); _mm512_store_pd(v2A, v2);
      {
        const __m512d g0V = _mm512_div_pd(_mm512_mul_pd(sc1V, wgtV), zeV);
        const __m512d gx = _mm512_mul_pd(g0V, d0), gy = _mm512_mul_pd(g0V, d1), gz = _mm512_mul_pd(g0V, d2);
        const __m512d dv0 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(r0, gx), _mm512_mul_pd(r1, gy)), _mm512_mul_pd(r2, gz));
        const __m512d dv1 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(r3, gx), _mm512_mul_pd(r4, gy)), _mm512_mul_pd(r5, gz));
        const __m512d dv2 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(r6, gx), _mm512_mul_pd(r7, gy)), _mm512_mul_pd(r8, gz));
        _mm512_storeu_pd(wx1 + k, _mm512_add_pd(_mm512_loadu_pd(wx1 + k), dv0));
        _mm512_storeu_pd(wy1 + k, _mm512_add_pd(_mm512_loadu_pd(wy1 + k), dv1));
        _mm512_storeu_pd(wz1 + k, _mm512_add_pd(_mm512_loadu_pd(wz1 + k), dv2));
        alignas(64) double gxA[8], gyA[8], gzA[8], dv0A[8], dv1A[8], dv2A[8];
        _mm512_store_pd(gxA, gx); _mm512_store_pd(gyA, gy); _mm512_store_pd(gzA, gz);
        _mm512_store_pd(dv0A, dv0); _mm512_store_pd(dv1A, dv1); _mm512_store_pd(dv2A, dv2);
        for (int ln = 0; ln < 8; ++ln) {
          s1 += termA[ln];
          dR1[0] += v0A[ln] * gxA[ln]; dR1[1] += v0A[ln] * gyA[ln]; dR1[2] += v0A[ln] * gzA[ln];
          dR1[3] += v1A[ln] * gxA[ln]; dR1[4] += v1A[ln] * gyA[ln]; dR1[5] += v1A[ln] * gzA[ln];
          dR1[6] += v2A[ln] * gxA[ln]; dR1[7] += v2A[ln] * gyA[ln]; dR1[8] += v2A[ln] * gzA[ln];
          dR1[9] -= dv0A[ln]; dR1[10] -= dv1A[ln]; dR1[11] -= dv2A[ln];
        }
      }
      {
        const __m512d g0V = _mm512_div_pd(_mm512_mul_pd(sc2V, wgtV), zeV);
        const __m512d gx = _mm512_mul_pd(g0V, d0), gy = _mm512_mul_pd(g0V, d1), gz = _mm512_mul_pd(g0V, d2);
        const __m512d dv0 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(r0, gx), _mm512_mul_pd(r1, gy)), _mm512_mul_pd(r2, gz));
        const __m512d dv1 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(r3, gx), _mm512_mul_pd(r4, gy)), _mm512_mul_pd(r5, gz));
        const __m512d dv2 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(r6, gx), _mm512_mul_pd(r7, gy)), _mm512_mul_pd(r8, gz));
        _mm512_storeu_pd(wx2 + k, _mm512_add_pd(_mm512_loadu_pd(wx2 + k), dv0));
        _mm512_storeu_pd(wy2 + k, _mm512_add_pd(_mm512_loadu_pd(wy2 + k), dv1));
        _mm512_storeu_pd(wz2 + k, _mm512_add_pd(_mm512_loadu_pd(wz2 + k), dv2));
        alignas(64) double gxA[8], gyA[8], gzA[8], dv0A[8], dv1A[8], dv2A[8];
        _mm512_store_pd(gxA, gx); _mm512_store_pd(gyA, gy); _mm512_store_pd(gzA, gz);
        _mm512_store_pd(dv0A, dv0); _mm512_store_pd(dv1A, dv1); _mm512_store_pd(dv2A, dv2);
        for (int ln = 0; ln < 8; ++ln) {
          s2 += termA[ln];
          dR2[0] += v0A[ln] * gxA[ln]; dR2[1] += v0A[ln] * gyA[ln]; dR2[2] += v0A[ln] * gzA[ln];
          dR2[3] += v1A[ln] * gxA[ln]; dR2[4] += v1A[ln] * gyA[ln]; dR2[5] += v1A[ln] * gzA[ln];
          dR2[6] += v2A[ln] * gxA[ln]; dR2[7] += v2A[ln] * gyA[ln]; dR2[8] += v2A[ln] * gzA[ln];
          dR2[9] -= dv0A[ln]; dR2[10] -= dv1A[ln]; dR2[11] -= dv2A[ln];
        }
      }
    } else {
      fapeDualRowScalar(r, rt, fmf, 8, px + k, py + k, pz + k, tx + k, ty + k, tz + k, pmp + k,
                        lengthScale, clamp1, scale1, scale2, Z, eps, s1, s2, dR1, dR2,
                        wx1 + k, wy1 + k, wz1 + k, wx2 + k, wy2 + k, wz2 + k);
    }
  }
  if (k < M) {
    fapeDualRowScalar(r, rt, fmf, M - k, px + k, py + k, pz + k, tx + k, ty + k, tz + k, pmp + k,
                      lengthScale, clamp1, scale1, scale2, Z, eps, s1, s2, dR1, dR2,
                      wx1 + k, wy1 + k, wz1 + k, wx2 + k, wy2 + k, wz2 + k);
  }
  s1Out = s1;
  s2Out = s2;
}

template <bool UseFma>
#if AF2LOSS_CLASH_SIMD_RUNTIME
#if defined(__clang__)
__attribute__((target("avx512f,avx2,fma,popcnt")))
#else
__attribute__((target("avx512f,avx2,fma,popcnt"), optimize("fp-contract=off")))
#endif
#endif
static inline __m512d af2Madd512(__m512d a, __m512d b, __m512d c) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  if constexpr (UseFma) return _mm512_fmadd_pd(a, b, c);
  else return _mm512_add_pd(c, _mm512_mul_pd(a, b));
}

template <bool UseFma>
#if AF2LOSS_CLASH_SIMD_RUNTIME
#if defined(__clang__)
__attribute__((target("avx512f,avx2,fma,popcnt")))
#else
__attribute__((target("avx512f,avx2,fma,popcnt"), optimize("fp-contract=off")))
#endif
#endif
inline void renameAtomAvx512T(double px, double py, double pz, double gx0, double gy0, double gz0,
                              double ax0, double ay0, double az0, size_t M,
                              const double* __restrict__ ux, const double* __restrict__ uy, const double* __restrict__ uz,
                              const double* __restrict__ gx, const double* __restrict__ gy, const double* __restrict__ gz,
                              const double* __restrict__ ax, const double* __restrict__ ay, const double* __restrict__ az,
                              bool useCache, bool saveCache, double* __restrict__ dgCache, double* __restrict__ daCache,
                              double& s, double& sa) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const __m512d pxV = _mm512_set1_pd(px), pyV = _mm512_set1_pd(py), pzV = _mm512_set1_pd(pz);
  const __m512d gx0V = _mm512_set1_pd(gx0), gy0V = _mm512_set1_pd(gy0), gz0V = _mm512_set1_pd(gz0);
  const __m512d ax0V = _mm512_set1_pd(ax0), ay0V = _mm512_set1_pd(ay0), az0V = _mm512_set1_pd(az0);
  const __m512d epsV = _mm512_set1_pd(1e-10);
  size_t k = 0;
  for (; k + 8 <= M; k += 8) {
    const __m512d dxp = _mm512_sub_pd(pxV, _mm512_loadu_pd(ux + k));
    const __m512d dyp = _mm512_sub_pd(pyV, _mm512_loadu_pd(uy + k));
    const __m512d dzp = _mm512_sub_pd(pzV, _mm512_loadu_pd(uz + k));
    const __m512d dpV = _mm512_sqrt_pd(af2Madd512<UseFma>(dzp, dzp, af2Madd512<UseFma>(dyp, dyp, af2Madd512<UseFma>(dxp, dxp, epsV))));
    __m512d dgV, daV;
    if (useCache) {
      dgV = _mm512_loadu_pd(daCache + k);
      daV = _mm512_loadu_pd(dgCache + k);
    } else {
      const __m512d tgx = _mm512_loadu_pd(gx + k), tgy = _mm512_loadu_pd(gy + k), tgz = _mm512_loadu_pd(gz + k);
      const __m512d dxg = _mm512_sub_pd(gx0V, tgx), dyg = _mm512_sub_pd(gy0V, tgy), dzg = _mm512_sub_pd(gz0V, tgz);
      dgV = _mm512_sqrt_pd(af2Madd512<UseFma>(dzg, dzg, af2Madd512<UseFma>(dyg, dyg, af2Madd512<UseFma>(dxg, dxg, epsV))));
      const __m512d tax = ax ? _mm512_loadu_pd(ax + k) : tgx;
      const __m512d tay = ay ? _mm512_loadu_pd(ay + k) : tgy;
      const __m512d taz = az ? _mm512_loadu_pd(az + k) : tgz;
      const __m512d dxa = _mm512_sub_pd(ax0V, tax), dya = _mm512_sub_pd(ay0V, tay), dza = _mm512_sub_pd(az0V, taz);
      daV = _mm512_sqrt_pd(af2Madd512<UseFma>(dza, dza, af2Madd512<UseFma>(dya, dya, af2Madd512<UseFma>(dxa, dxa, epsV))));
      if (saveCache) {
        _mm512_storeu_pd(dgCache + k, dgV);
        _mm512_storeu_pd(daCache + k, daV);
      }
    }
    const __m512d eg = _mm512_sub_pd(dpV, dgV), ea = _mm512_sub_pd(dpV, daV);
    const __m512d esV = _mm512_sqrt_pd(af2Madd512<UseFma>(eg, eg, epsV));
    const __m512d esaV = _mm512_sqrt_pd(af2Madd512<UseFma>(ea, ea, epsV));
    alignas(64) double esA[8], esaA[8];
    _mm512_store_pd(esA, esV);
    _mm512_store_pd(esaA, esaV);
    for (int ln = 0; ln < 8; ++ln) { s += esA[ln]; sa += esaA[ln]; }
  }
  if (k < M) {
    renameAtomScalar(px, py, pz, gx0, gy0, gz0, ax0, ay0, az0, M - k,
                     ux + k, uy + k, uz + k, gx + k, gy + k, gz + k,
                     ax ? ax + k : nullptr, ay ? ay + k : nullptr, az ? az + k : nullptr,
                     useCache, saveCache, dgCache ? dgCache + k : nullptr, daCache ? daCache + k : nullptr, s, sa);
  }
}

#if AF2LOSS_CLASH_SIMD_RUNTIME
#if defined(__clang__)
__attribute__((target("avx512f")))
#else
__attribute__((target("avx512f"), optimize("fp-contract=off")))
#endif
#endif
inline void paeE2RowAvx512NoFma(const double* __restrict__ ri, const double* __restrict__ ti, size_t L,
                                const double* __restrict__ px, const double* __restrict__ py, const double* __restrict__ pz,
                                const double* __restrict__ gx, const double* __restrict__ gy, const double* __restrict__ gz,
                                double* __restrict__ e2Out) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const __m512d r0 = _mm512_set1_pd(ri[0]), r1 = _mm512_set1_pd(ri[1]), r2 = _mm512_set1_pd(ri[2]);
  const __m512d r3 = _mm512_set1_pd(ri[3]), r4 = _mm512_set1_pd(ri[4]), r5 = _mm512_set1_pd(ri[5]);
  const __m512d r6 = _mm512_set1_pd(ri[6]), r7 = _mm512_set1_pd(ri[7]), r8 = _mm512_set1_pd(ri[8]);
  const __m512d r9 = _mm512_set1_pd(ri[9]), r10 = _mm512_set1_pd(ri[10]), r11 = _mm512_set1_pd(ri[11]);
  const __m512d t0 = _mm512_set1_pd(ti[0]), t1 = _mm512_set1_pd(ti[1]), t2 = _mm512_set1_pd(ti[2]);
  const __m512d t3 = _mm512_set1_pd(ti[3]), t4 = _mm512_set1_pd(ti[4]), t5 = _mm512_set1_pd(ti[5]);
  const __m512d t6 = _mm512_set1_pd(ti[6]), t7 = _mm512_set1_pd(ti[7]), t8 = _mm512_set1_pd(ti[8]);
  const __m512d t9 = _mm512_set1_pd(ti[9]), t10 = _mm512_set1_pd(ti[10]), t11 = _mm512_set1_pd(ti[11]);
  size_t j = 0;
  for (; j + 8 <= L; j += 8) {
    const __m512d vp0 = _mm512_sub_pd(_mm512_loadu_pd(px + j), r9);
    const __m512d vp1 = _mm512_sub_pd(_mm512_loadu_pd(py + j), r10);
    const __m512d vp2 = _mm512_sub_pd(_mm512_loadu_pd(pz + j), r11);
    const __m512d a0 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(r0, vp0), _mm512_mul_pd(r3, vp1)), _mm512_mul_pd(r6, vp2));
    const __m512d a1 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(r1, vp0), _mm512_mul_pd(r4, vp1)), _mm512_mul_pd(r7, vp2));
    const __m512d a2 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(r2, vp0), _mm512_mul_pd(r5, vp1)), _mm512_mul_pd(r8, vp2));

    const __m512d vt0 = _mm512_sub_pd(_mm512_loadu_pd(gx + j), t9);
    const __m512d vt1 = _mm512_sub_pd(_mm512_loadu_pd(gy + j), t10);
    const __m512d vt2 = _mm512_sub_pd(_mm512_loadu_pd(gz + j), t11);
    const __m512d b0 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(t0, vt0), _mm512_mul_pd(t3, vt1)), _mm512_mul_pd(t6, vt2));
    const __m512d b1 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(t1, vt0), _mm512_mul_pd(t4, vt1)), _mm512_mul_pd(t7, vt2));
    const __m512d b2 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(t2, vt0), _mm512_mul_pd(t5, vt1)), _mm512_mul_pd(t8, vt2));

    const __m512d d0 = _mm512_sub_pd(a0, b0), d1 = _mm512_sub_pd(a1, b1), d2 = _mm512_sub_pd(a2, b2);
    const __m512d e2 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(d0, d0), _mm512_mul_pd(d1, d1)), _mm512_mul_pd(d2, d2));
    _mm512_storeu_pd(e2Out + j, e2);
  }
  if (j < L) {
    paeE2RowScalar(ri, ti, L - j, px + j, py + j, pz + j, gx + j, gy + j, gz + j, e2Out + j);
  }
}
#endif  // AF2LOSS_FAPE_AVX512_AVAIL

inline void fapeRowDispatch(int simdMode, bool usesFma,
                            const double* __restrict__ r, const double* __restrict__ rt, double fmf,
                            size_t M, const double* __restrict__ px, const double* __restrict__ py,
                            const double* __restrict__ pz, const double* __restrict__ tx,
                            const double* __restrict__ ty, const double* __restrict__ tz,
                            const double* __restrict__ pmp, double lengthScale, double clamp,
                            double scale, double Z, double eps, bool needGrad, double& sInOut, double* __restrict__ dR,
                            double* __restrict__ wx, double* __restrict__ wy, double* __restrict__ wz) {
#if AF2LOSS_FAPE_AVX512_AVAIL
  if (simdMode == 2 && !usesFma) {
    fapeRowAvx512NoFma(r, rt, fmf, M, px, py, pz, tx, ty, tz, pmp, lengthScale, clamp, scale, Z, eps, needGrad, sInOut, dR, wx, wy, wz);
    return;
  }
#endif
#if AF2LOSS_FAPE_AVX2_AVAIL
  if (simdMode >= 1 && !usesFma) {
    fapeRowAvx2NoFma(r, rt, fmf, M, px, py, pz, tx, ty, tz, pmp, lengthScale, clamp, scale, Z, eps, needGrad, sInOut, dR, wx, wy, wz);
    return;
  }
#endif
  (void)simdMode; (void)usesFma;
  fapeRowScalar(r, rt, fmf, M, px, py, pz, tx, ty, tz, pmp, lengthScale, clamp, scale, Z, eps, needGrad, sInOut, dR, wx, wy, wz);
}

inline void fapeDualRowDispatch(int simdMode, bool usesFma,
                                const double* __restrict__ r, const double* __restrict__ rt, double fmf,
                                size_t M, const double* __restrict__ px, const double* __restrict__ py,
                                const double* __restrict__ pz, const double* __restrict__ tx,
                                const double* __restrict__ ty, const double* __restrict__ tz,
                                const double* __restrict__ pmp, double lengthScale, double clamp1,
                                double scale1, double scale2, double Z, double eps,
                                double& s1Out, double& s2Out, double* __restrict__ dR1, double* __restrict__ dR2,
                                double* __restrict__ wx1, double* __restrict__ wy1, double* __restrict__ wz1,
                                double* __restrict__ wx2, double* __restrict__ wy2, double* __restrict__ wz2) {
#if AF2LOSS_FAPE_AVX512_AVAIL
  if (simdMode == 2 && !usesFma) {
    fapeDualRowAvx512NoFma(r, rt, fmf, M, px, py, pz, tx, ty, tz, pmp, lengthScale, clamp1, scale1, scale2, Z, eps, s1Out, s2Out, dR1, dR2, wx1, wy1, wz1, wx2, wy2, wz2);
    return;
  }
#endif
#if AF2LOSS_FAPE_AVX2_AVAIL
  if (simdMode >= 1 && !usesFma) {
    fapeDualRowAvx2NoFma(r, rt, fmf, M, px, py, pz, tx, ty, tz, pmp, lengthScale, clamp1, scale1, scale2, Z, eps, s1Out, s2Out, dR1, dR2, wx1, wy1, wz1, wx2, wy2, wz2);
    return;
  }
#endif
  (void)simdMode; (void)usesFma;
  fapeDualRowScalar(r, rt, fmf, M, px, py, pz, tx, ty, tz, pmp, lengthScale, clamp1, scale1, scale2, Z, eps, s1Out, s2Out, dR1, dR2, wx1, wy1, wz1, wx2, wy2, wz2);
}

inline void renameAtomDispatch(int simdMode, bool useFma, bool hasFma,
                               double px, double py, double pz, double gx0, double gy0, double gz0,
                               double ax0, double ay0, double az0, size_t M,
                               const double* __restrict__ ux, const double* __restrict__ uy, const double* __restrict__ uz,
                               const double* __restrict__ gx, const double* __restrict__ gy, const double* __restrict__ gz,
                               const double* __restrict__ ax, const double* __restrict__ ay, const double* __restrict__ az,
                               bool useCache, bool saveCache, double* __restrict__ dgCache, double* __restrict__ daCache,
                               double& s, double& sa) {
#if AF2LOSS_FAPE_AVX512_AVAIL
  if (simdMode == 2) {
    if (useFma) renameAtomAvx512T<true>(px, py, pz, gx0, gy0, gz0, ax0, ay0, az0, M, ux, uy, uz, gx, gy, gz, ax, ay, az, useCache, saveCache, dgCache, daCache, s, sa);
    else renameAtomAvx512T<false>(px, py, pz, gx0, gy0, gz0, ax0, ay0, az0, M, ux, uy, uz, gx, gy, gz, ax, ay, az, useCache, saveCache, dgCache, daCache, s, sa);
    return;
  }
#endif
#if AF2LOSS_FAPE_AVX2_AVAIL
  if (simdMode >= 1) {
    if (useFma) {
#if AF2LOSS_CLASH_SIMD_RUNTIME || (defined(__AVX2__) && defined(__FMA__))
      if (hasFma) {
        renameAtomAvx2Fma(px, py, pz, gx0, gy0, gz0, ax0, ay0, az0, M, ux, uy, uz, gx, gy, gz, ax, ay, az, useCache, saveCache, dgCache, daCache, s, sa);
        return;
      }
#endif
    } else {
      renameAtomAvx2NoFma(px, py, pz, gx0, gy0, gz0, ax0, ay0, az0, M, ux, uy, uz, gx, gy, gz, ax, ay, az, useCache, saveCache, dgCache, daCache, s, sa);
      return;
    }
  }
#endif
  (void)simdMode; (void)useFma; (void)hasFma;
  renameAtomScalar(px, py, pz, gx0, gy0, gz0, ax0, ay0, az0, M, ux, uy, uz, gx, gy, gz, ax, ay, az, useCache, saveCache, dgCache, daCache, s, sa);
}

inline void paeE2RowDispatch(int simdMode, bool usesFma,
                             const double* __restrict__ ri, const double* __restrict__ ti, size_t L,
                             const double* __restrict__ px, const double* __restrict__ py, const double* __restrict__ pz,
                             const double* __restrict__ gx, const double* __restrict__ gy, const double* __restrict__ gz,
                             double* __restrict__ e2Out) {
#if AF2LOSS_FAPE_AVX512_AVAIL
  if (simdMode == 2 && !usesFma) {
    paeE2RowAvx512NoFma(ri, ti, L, px, py, pz, gx, gy, gz, e2Out);
    return;
  }
#endif
#if AF2LOSS_FAPE_AVX2_AVAIL
  if (simdMode >= 1 && !usesFma) {
    paeE2RowAvx2NoFma(ri, ti, L, px, py, pz, gx, gy, gz, e2Out);
    return;
  }
#endif
  (void)simdMode; (void)usesFma;
  paeE2RowScalar(ri, ti, L, px, py, pz, gx, gy, gz, e2Out);
}

// SIMD exp(src[k] - shift) with a Ziv rounding test (see grad/pxloss.h).
// Use std::exp for uncertain lanes and tiny nonzero shifts. Polynomial
// intermediates like r^4 can underflow even when exp(r) rounds to 1.
#if (defined(__GLIBC__) || defined(__APPLE__)) && !defined(__CUDACC__) && \
    (defined(__AVX512F__) || (defined(__GNUC__) && defined(__x86_64__)) || \
     (defined(__ARM_NEON) && defined(__aarch64__)))
template <int N>
struct alignas(64) ZivExpTable {
  double hi[N];
  double lo[N];
  double hl[N][2];
  ZivExpTable() {
    auto twoSum = [](double a, double b, double& s, double& e) {
      volatile const double sv = a + b;
      s = sv;
      volatile const double v = s - a;
      volatile const double sv2 = s - v;
      e = (a - sv2) + (b - v);
    };
    auto twoProd = [](double a, double b, double& p, double& e) {
      volatile const double pv = a * b;
      p = pv;
      e = std::fma(a, b, -p);
    };
    auto ddAdd = [&](double a0, double a1, double b0, double b1, double& r0, double& r1) {
      double s, e;
      twoSum(a0, b0, s, e);
      volatile const double sum1 = a1 + b1;
      e += sum1;
      twoSum(s, e, r0, r1);
    };
    auto ddMul = [&](double a0, double a1, double b0, double b1, double& r0, double& r1) {
      double p, e;
      twoProd(a0, b0, p, e);
      volatile const double p1 = a0 * b1;
      volatile const double p2 = a1 * b0;
      e += p1 + p2;
      twoSum(p, e, r0, r1);
    };
    const double x0 = 0x1.62e42fefa39efp-1 / (double)N;
    const double x1 = 0x1.abc9e3b39803fp-56 / (double)N;
    double s0 = 1.0, s1 = 0.0, t0 = 1.0, t1 = 0.0;
    for (int k = 1; k <= 18; ++k) {
      ddMul(t0, t1, x0, x1, t0, t1);
      const double q0 = t0 / (double)k;
      double p0, p1, rem0, rem1;
      twoProd(q0, (double)k, p0, p1);
      ddAdd(t0, t1, -p0, -p1, rem0, rem1);
      twoSum(q0, (rem0 + rem1) / (double)k, t0, t1);
      ddAdd(s0, s1, t0, t1, s0, s1);
    }
    hi[0] = 1.0; lo[0] = 0.0; hl[0][0] = 1.0; hl[0][1] = 0.0;
    for (int j = 1; j < N; ++j) {
      ddMul(hi[j - 1], lo[j - 1], s0, s1, hi[j], lo[j]);
      hl[j][0] = hi[j]; hl[j][1] = lo[j];
    }
  }
};

#if defined(__AVX512F__) || (!defined(__AVX2__) && defined(__GNUC__) && defined(__x86_64__))
inline const ZivExpTable<16>& zivExpTable16() {
  static const ZivExpTable<16> tbl;
  return tbl;
}

template <bool SaveShifted>
#if !defined(__AVX512F__)
__attribute__((target("avx512f")))
#endif
static inline void expShiftRowAvx512(const double* __restrict__ src, int K, double shift,
                                     double* __restrict__ outShifted, double* __restrict__ outExp) noexcept {
  const auto& tbl = zivExpTable16();
  const __m512d vsh = _mm512_set1_pd(shift);
  const __m512d kLoRange = _mm512_set1_pd(-708.0), kHiRange = _mm512_set1_pd(709.0);
  const __m512d kZero = _mm512_setzero_pd();
  const __m512d kInv = _mm512_set1_pd(0x1.71547652b82fep+4);
  const __m512d kHi = _mm512_set1_pd(0x1.62e42fef00000p-5), kLo = _mm512_set1_pd(0x1.473de6af278edp-38);
  const __m512d c2 = _mm512_set1_pd(0.5);
  const __m512d c3 = _mm512_set1_pd(0.16666666666666666);
  const __m512d c4 = _mm512_set1_pd(0.041666666666666664);
  const __m512d c5 = _mm512_set1_pd(0.0083333333333333332);
  const __m512d c6 = _mm512_set1_pd(0.0013888888888888889);
  const __m512d c7 = _mm512_set1_pd(0.00019841269841269841);
  const __m512d c8 = _mm512_set1_pd(2.4801587301587302e-05);
  const __m512d kOne = _mm512_set1_pd(1.0);
#ifdef __GLIBC__
  const __m512d kTgt = _mm512_set1_pd(0.97 * 0x1p-53), kTle = _mm512_set1_pd(0.97 * 0x1p-54);
#else
  const __m512d kTgt = _mm512_set1_pd(0.92 * 0x1p-53), kTle = _mm512_set1_pd(0.92 * 0x1p-54);
#endif
  const __m512i kZeroI = _mm512_setzero_si512();
  const __m512i kMask15 = _mm512_set1_epi64(15);
  const __m512i kAbsMask = _mm512_set1_epi64(0x7fffffffffffffffLL);
  const __m512d th0 = _mm512_load_pd(tbl.hi), th1 = _mm512_load_pd(tbl.hi + 8);
  const __m512d tl0 = _mm512_load_pd(tbl.lo), tl1 = _mm512_load_pd(tbl.lo + 8);
#define AF2_ZIV_EVAL8(VRAW, OUT_VX, OUT_SC, OUT_BAD)                                                               \
  do {                                                                                                             \
    const __m512d vx_ = _mm512_sub_pd((VRAW), vsh);                                                                \
    (OUT_VX) = vx_;                                                                                                \
    const __m512i mag_ = _mm512_and_si512(_mm512_castpd_si512(vx_), kAbsMask);                                  \
    const __mmask8 normal_ = _mm512_cmp_epu64_mask(mag_, _mm512_castpd_si512(_mm512_set1_pd(0x1p-128)),          \
                                                    _MM_CMPINT_GE) | _mm512_cmpeq_epi64_mask(mag_, kZeroI);       \
    const __mmask8 okR_ = normal_ & _mm512_cmp_pd_mask(vx_, kLoRange, _CMP_GE_OQ) &                                          \
                          _mm512_cmp_pd_mask(vx_, kHiRange, _CMP_LE_OQ);                                           \
    const __m512d vxs_ = _mm512_mask_mov_pd(kZero, okR_, vx_);                                                     \
    const __m512d kd_ = _mm512_roundscale_pd(_mm512_mul_pd(vxs_, kInv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC); \
    const __m512i ki_ = _mm512_cvtepi32_epi64(_mm512_cvtpd_epi32(kd_));                                            \
    const __m512i j_ = _mm512_and_si512(ki_, kMask15);                                                             \
    const __m512i m_ = _mm512_srai_epi64(ki_, 4);                                                                  \
    const __m512d rhi_ = _mm512_fnmadd_pd(kd_, kHi, vxs_);                                                         \
    const __m512d r_ = _mm512_fnmadd_pd(kd_, kLo, rhi_);                                                           \
    const __m512d rlo_ = _mm512_fnmadd_pd(kd_, kLo, _mm512_sub_pd(rhi_, r_));                                      \
    const __m512d r2_ = _mm512_mul_pd(r_, r_);                                                                     \
    const __m512d r4_ = _mm512_mul_pd(r2_, r2_);                                                                   \
    const __m512d p01_ = _mm512_fmadd_pd(r_, c3, c2);                                                              \
    const __m512d p23_ = _mm512_fmadd_pd(r_, c5, c4);                                                              \
    const __m512d p45_ = _mm512_fmadd_pd(r_, _mm512_fmadd_pd(r_, c8, c7), c6);                                     \
    const __m512d q_ = _mm512_fmadd_pd(r2_, _mm512_fmadd_pd(r4_, p45_, _mm512_fmadd_pd(r2_, p23_, p01_)), rlo_);   \
    const __m512d th_ = _mm512_permutex2var_pd(th0, j_, th1);                                                      \
    const __m512d tl_ = _mm512_permutex2var_pd(tl0, j_, tl1);                                                      \
    const __m512d hr_ = _mm512_mul_pd(th_, r_);                                                                    \
    const __m512d hre_ = _mm512_fmsub_pd(th_, r_, hr_);                                                            \
    const __m512d dlo_ = _mm512_fmadd_pd(th_, q_, _mm512_add_pd(_mm512_fmadd_pd(tl_, r_, tl_), hre_));             \
    const __m512d s1_ = _mm512_add_pd(th_, hr_);                                                                   \
    const __m512d e1_ = _mm512_add_pd(_mm512_sub_pd(th_, s1_), hr_);                                               \
    const __m512d tot_ = _mm512_add_pd(e1_, dlo_);                                                                 \
    const __m512d res_ = _mm512_add_pd(s1_, tot_);                                                                 \
    const __m512d err_ = _mm512_add_pd(_mm512_sub_pd(s1_, res_), tot_);                                            \
    const __m512d absErr_ = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(err_), kAbsMask));            \
    const __mmask8 gt1_ = _mm512_cmp_pd_mask(res_, kOne, _CMP_GT_OQ);                                              \
    const __m512d thr_ = _mm512_mask_blend_pd(gt1_, kTle, kTgt);                                                   \
    const __mmask8 okE_ = _mm512_cmp_pd_mask(absErr_, thr_, _CMP_LT_OQ);                                           \
    (OUT_SC) = _mm512_castsi512_pd(_mm512_add_epi64(_mm512_castpd_si512(res_), _mm512_slli_epi64(m_, 52)));        \
    (OUT_BAD) = (uint8_t)(~(okR_ & okE_));                                                                         \
  } while (0)
  int k = 0;
  for (int blk = 0; blk < K; blk += 64) {
    const int lim = std::min(K, blk + 64);
    uint64_t badMask = 0;
    for (k = blk; k + 8 <= lim; k += 8) {
      __m512d vx, sc;
      __mmask8 bad = 0;
      AF2_ZIV_EVAL8(_mm512_loadu_pd(src + k), vx, sc, bad);
      if constexpr (SaveShifted) _mm512_storeu_pd(outShifted + k, vx);
      _mm512_storeu_pd(outExp + k, sc);
      badMask |= (uint64_t)bad << (k - blk);
    }
    while (badMask) {
      const int idx = blk + __builtin_ctzll(badMask);
      badMask &= badMask - 1;
      const double d = src[idx] - shift;
      if constexpr (SaveShifted) outShifted[idx] = d;
      outExp[idx] = std::exp(d);
    }
  }
  const int rem = K - k;
  if (rem >= 2) {
    alignas(64) double tailIn[8] = {shift, shift, shift, shift, shift, shift, shift, shift};
    alignas(64) double tailSh[8], tailEx[8];
    for (int t = 0; t < rem; ++t) tailIn[t] = src[k + t];
    __m512d vx, sc;
    __mmask8 badRaw = 0;
    AF2_ZIV_EVAL8(_mm512_loadu_pd(tailIn), vx, sc, badRaw);
    uint32_t bad = (uint32_t)badRaw & ((1u << rem) - 1u);
    if constexpr (SaveShifted) {
      _mm512_storeu_pd(tailSh, vx);
      for (int t = 0; t < rem; ++t) outShifted[k + t] = tailSh[t];
    }
    _mm512_storeu_pd(tailEx, sc);
    for (int t = 0; t < rem; ++t) outExp[k + t] = tailEx[t];
    while (bad) {
      const int t = __builtin_ctz(bad);
      bad &= bad - 1;
      const double d = src[k + t] - shift;
      if constexpr (SaveShifted) outShifted[k + t] = d;
      outExp[k + t] = std::exp(d);
    }
  } else if (rem == 1) {
    const double d = src[k] - shift;
    if constexpr (SaveShifted) outShifted[k] = d;
    outExp[k] = std::exp(d);
  }
#undef AF2_ZIV_EVAL8
}
#endif

#if defined(__ARM_NEON) && defined(__aarch64__)
inline const ZivExpTable<128>& zivExpTable128() {
  static const ZivExpTable<128> tbl;
  return tbl;
}

template <bool SaveShifted>
static inline void expShiftRowNeon(const double* __restrict__ src, int K, double shift,
                                   double* __restrict__ outShifted, double* __restrict__ outExp) noexcept {
  const auto& tbl = zivExpTable128();
  const float64x2_t vsh = vdupq_n_f64(shift);
  const float64x2_t kLoRange = vdupq_n_f64(-708.0), kHiRange = vdupq_n_f64(709.0);
  const float64x2_t kZero = vdupq_n_f64(0.0);
  const float64x2_t kInv = vdupq_n_f64(0x1.71547652b82fep+7);
  const float64x2_t kHi = vdupq_n_f64(0x1.62e42fef00000p-8), kLo = vdupq_n_f64(0x1.473de6af278edp-41);
  const float64x2_t c2 = vdupq_n_f64(0.5);
  const float64x2_t c3 = vdupq_n_f64(0.16666666666666666);
  const float64x2_t c4 = vdupq_n_f64(0.041666666666666664);
  const float64x2_t c5 = vdupq_n_f64(0.0083333333333333332);
  const float64x2_t c6 = vdupq_n_f64(0.0013888888888888889);
  const float64x2_t kOne = vdupq_n_f64(1.0);
#ifdef __GLIBC__
  const float64x2_t kTgt = vdupq_n_f64(0.97 * 0x1p-53), kTle = vdupq_n_f64(0.97 * 0x1p-54);
#else
  const float64x2_t kTgt = vdupq_n_f64(0.92 * 0x1p-53), kTle = vdupq_n_f64(0.92 * 0x1p-54);
#endif
  int k = 0;
  for (int blk = 0; blk < K; blk += 64) {
    const int lim = std::min(K, blk + 64);
    uint64_t badMask = 0;
    for (k = blk; k + 4 <= lim; k += 4) {
      const float64x2_t vx0 = vsubq_f64(vld1q_f64(src + k), vsh);
      const float64x2_t vx1 = vsubq_f64(vld1q_f64(src + k + 2), vsh);
      if constexpr (SaveShifted) {
        vst1q_f64(outShifted + k, vx0);
        vst1q_f64(outShifted + k + 2, vx1);
      }
      const uint64x2_t fin0 = vceqq_f64(vx0, vx0), fin1 = vceqq_f64(vx1, vx1);
      const float64x2_t vxn0 = vbslq_f64(fin0, vx0, kZero), vxn1 = vbslq_f64(fin1, vx1, kZero);
      const uint64x2_t normal0 = vorrq_u64(vceqq_f64(vxn0, kZero), vcgeq_f64(vabsq_f64(vxn0), vdupq_n_f64(0x1p-128)));
      const uint64x2_t okR0 = vandq_u64(vandq_u64(fin0, normal0),
                                         vandq_u64(vcgeq_f64(vxn0, kLoRange), vcleq_f64(vxn0, kHiRange)));
      const uint64x2_t normal1 = vorrq_u64(vceqq_f64(vxn1, kZero), vcgeq_f64(vabsq_f64(vxn1), vdupq_n_f64(0x1p-128)));
      const uint64x2_t okR1 = vandq_u64(vandq_u64(fin1, normal1),
                                         vandq_u64(vcgeq_f64(vxn1, kLoRange), vcleq_f64(vxn1, kHiRange)));
      const float64x2_t vxs0 = vbslq_f64(okR0, vx0, kZero), vxs1 = vbslq_f64(okR1, vx1, kZero);
      const float64x2_t kd0 = vrndnq_f64(vmulq_f64(vxs0, kInv)), kd1 = vrndnq_f64(vmulq_f64(vxs1, kInv));
      const int64x2_t ki0 = vcvtq_s64_f64(kd0), ki1 = vcvtq_s64_f64(kd1);
      const float64x2_t rhi0 = vfmsq_f64(vxs0, kd0, kHi), rhi1 = vfmsq_f64(vxs1, kd1, kHi);
      const float64x2_t r0 = vfmsq_f64(rhi0, kd0, kLo), r1 = vfmsq_f64(rhi1, kd1, kLo);
      const float64x2_t rlo0 = vfmsq_f64(vsubq_f64(rhi0, r0), kd0, kLo);
      const float64x2_t rlo1 = vfmsq_f64(vsubq_f64(rhi1, r1), kd1, kLo);
      const float64x2_t r20 = vmulq_f64(r0, r0), r21 = vmulq_f64(r1, r1);
      const float64x2_t p456_0 = vfmaq_f64(c4, r0, vfmaq_f64(c5, r0, c6));
      const float64x2_t p456_1 = vfmaq_f64(c4, r1, vfmaq_f64(c5, r1, c6));
      const float64x2_t q0 = vfmaq_f64(rlo0, r20, vfmaq_f64(vfmaq_f64(c2, r0, c3), r20, p456_0));
      const float64x2_t q1 = vfmaq_f64(rlo1, r21, vfmaq_f64(vfmaq_f64(c2, r1, c3), r21, p456_1));
      const float64x2_t e0 = vld1q_f64(tbl.hl[(int)(vgetq_lane_s64(ki0, 0) & 127)]);
      const float64x2_t e1 = vld1q_f64(tbl.hl[(int)(vgetq_lane_s64(ki0, 1) & 127)]);
      const float64x2_t e2 = vld1q_f64(tbl.hl[(int)(vgetq_lane_s64(ki1, 0) & 127)]);
      const float64x2_t e3 = vld1q_f64(tbl.hl[(int)(vgetq_lane_s64(ki1, 1) & 127)]);
      const float64x2_t th0 = vuzp1q_f64(e0, e1), tl0 = vuzp2q_f64(e0, e1);
      const float64x2_t th1 = vuzp1q_f64(e2, e3), tl1 = vuzp2q_f64(e2, e3);
      const float64x2_t hr0 = vmulq_f64(th0, r0), hr1 = vmulq_f64(th1, r1);
      const float64x2_t hre0 = vnegq_f64(vfmsq_f64(hr0, th0, r0)), hre1 = vnegq_f64(vfmsq_f64(hr1, th1, r1));
      const float64x2_t dlo0 = vfmaq_f64(vaddq_f64(vfmaq_f64(tl0, tl0, r0), hre0), th0, q0);
      const float64x2_t dlo1 = vfmaq_f64(vaddq_f64(vfmaq_f64(tl1, tl1, r1), hre1), th1, q1);
      const float64x2_t s10 = vaddq_f64(th0, hr0), s11 = vaddq_f64(th1, hr1);
      const float64x2_t e10 = vaddq_f64(vsubq_f64(th0, s10), hr0), e11 = vaddq_f64(vsubq_f64(th1, s11), hr1);
      const float64x2_t tot0 = vaddq_f64(e10, dlo0), tot1 = vaddq_f64(e11, dlo1);
      const float64x2_t res0 = vaddq_f64(s10, tot0), res1 = vaddq_f64(s11, tot1);
      const float64x2_t err0 = vaddq_f64(vsubq_f64(s10, res0), tot0), err1 = vaddq_f64(vsubq_f64(s11, res1), tot1);
      const float64x2_t thr0 = vbslq_f64(vcgtq_f64(res0, kOne), kTgt, kTle);
      const float64x2_t thr1 = vbslq_f64(vcgtq_f64(res1, kOne), kTgt, kTle);
      const uint64x2_t ok0 = vandq_u64(okR0, vcltq_f64(vabsq_f64(err0), thr0));
      const uint64x2_t ok1 = vandq_u64(okR1, vcltq_f64(vabsq_f64(err1), thr1));
      const float64x2_t sc0 = vreinterpretq_f64_u64(vaddq_u64(vreinterpretq_u64_f64(res0),
          vreinterpretq_u64_s64(vshlq_n_s64(vshrq_n_s64(ki0, 7), 52))));
      const float64x2_t sc1 = vreinterpretq_f64_u64(vaddq_u64(vreinterpretq_u64_f64(res1),
          vreinterpretq_u64_s64(vshlq_n_s64(vshrq_n_s64(ki1, 7), 52))));
      vst1q_f64(outExp + k, sc0);
      vst1q_f64(outExp + k + 2, sc1);
      const uint64_t b0 = (~vgetq_lane_u64(ok0, 0)) & 1ull;
      const uint64_t b1 = (~vgetq_lane_u64(ok0, 1)) & 2ull;
      const uint64_t b2 = (~vgetq_lane_u64(ok1, 0)) & 4ull;
      const uint64_t b3 = (~vgetq_lane_u64(ok1, 1)) & 8ull;
      badMask |= (b0 | b1 | b2 | b3) << (k - blk);
    }
    while (badMask) {
      const int idx = blk + __builtin_ctzll(badMask);
      badMask &= badMask - 1;
      const double d = src[idx] - shift;
      if constexpr (SaveShifted) outShifted[idx] = d;
      outExp[idx] = std::exp(d);
    }
  }
  for (; k < K; ++k) {
    const double d = src[k] - shift;
    if constexpr (SaveShifted) outShifted[k] = d;
    outExp[k] = std::exp(d);
  }
}
#endif

#if !defined(__AVX512F__) && !defined(__AVX2__) && defined(__GNUC__) && defined(__x86_64__)
inline bool cpuHasZivAvx512() noexcept {
  static const bool ok = __builtin_cpu_supports("avx512f");
  return ok;
}
#endif
#endif

// Four-lane fallback for hosts without a compiled and usable AVX-512 path.
// Never dispatch an FMA function from the AVX2 feature bit alone.
#if !defined(__CUDACC__) && defined(__x86_64__) && defined(__SSE2__) && \
    ((defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 7) || (defined(__clang__) && __clang_major__ >= 10)) && \
    defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 27)) && \
    !defined(__FAST_MATH__) && !(defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
#define AF2LOSS_ZIV_AVX2 1
inline bool cpuHasZivAvx2() noexcept {
  static const bool ok = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
  return ok;
}

namespace ziv4 {
static constexpr double EXP16_INV_LN2 = 2.30831206542234142e+01;
static constexpr double EXP16_LN2_HI  = 4.33216987848936697e-02;
static constexpr double EXP16_LN2_LO  = 1.02912184893106764e-13;
static constexpr double EXP_ZIV_DELTA = 0.006 * 2.22044604925031308e-16;
alignas(64) static constexpr double EXP16_T_HI[16] = {
  1.00000000000000000e+00, 1.04427378242741375e+00, 1.09050773266525769e+00, 1.13878863475669156e+00,
  1.18920711500272103e+00, 1.24185781207348400e+00, 1.29683955465100964e+00, 1.35425554693689265e+00,
  1.41421356237309515e+00, 1.47682614593949935e+00, 1.54221082540794074e+00, 1.61049033194925428e+00,
  1.68179283050742900e+00, 1.75625216037329945e+00, 1.83400808640934243e+00, 1.91520656139714740e+00,
};
alignas(64) static constexpr double EXP16_T_LO[16] = {
  0.00000000000000000e+00, 8.55188970553796489e-17, -3.04678207981247115e-17, 8.91281267602540778e-17,
  3.98201523146564611e-17, 4.65802759183693679e-17, 2.53825027948883150e-17, 7.70094837980298946e-17,
  -9.66729331345291345e-17, -3.48399455689279580e-17, 7.94983480969762086e-17, 2.47071925697978879e-17,
  8.19901002058149652e-17, 2.96014069544887331e-17, 3.28310722424562720e-17, -1.06199460561959626e-16,
};

// At most 64 lanes per call, one bit for each uncertain lane.
template <bool SaveDiff>
__attribute__((target("avx2,fma")))
static inline void fillSubExp64Avx2Fma(const double* __restrict__ src, int n, double sub,
                                       double* __restrict__ diffOut, double* __restrict__ ex) noexcept {
  const __m256d vsub = _mm256_set1_pd(sub);
  const __m256d inv_ln2 = _mm256_set1_pd(EXP16_INV_LN2);
  const __m256d c1 = _mm256_set1_pd(EXP16_LN2_HI);
  const __m256d c2 = _mm256_set1_pd(EXP16_LN2_LO);
  const __m256d lo_lim = _mm256_set1_pd(-708.0);
  const __m256d hi_lim = _mm256_set1_pd(709.0);
  const __m256d k8 = _mm256_set1_pd(1.0 / 40320.0);
  const __m256d k7 = _mm256_set1_pd(1.0 / 5040.0);
  const __m256d k6 = _mm256_set1_pd(1.0 / 720.0);
  const __m256d k5 = _mm256_set1_pd(1.0 / 120.0);
  const __m256d k4 = _mm256_set1_pd(1.0 / 24.0);
  const __m256d k3 = _mm256_set1_pd(1.0 / 6.0);
  const __m256d k2 = _mm256_set1_pd(0.5);
  const __m256d cdelta = _mm256_set1_pd(EXP_ZIV_DELTA);
  const __m256d vtiny = _mm256_set1_pd(0x1p-64);
  const __m256d vsign = _mm256_set1_pd(-0.0);
  const __m128i mask15 = _mm_set1_epi32(15);

  uint64_t bad = 0;
  int k = 0;
  for (; k + 3 < n; k += 4) {
    __m256d x = _mm256_sub_pd(_mm256_loadu_pd(src + k), vsub);
    if constexpr (SaveDiff) _mm256_storeu_pd(diffOut + k, x);
    __m256d rng = _mm256_and_pd(_mm256_cmp_pd(x, lo_lim, _CMP_GT_OQ), _mm256_cmp_pd(x, hi_lim, _CMP_LE_OQ));
    __m256d bigX = _mm256_cmp_pd(_mm256_andnot_pd(vsign, x), vtiny, _CMP_GE_OQ);
    // A tiny nonzero shift must go to libm without a polynomial underflow.
    rng = _mm256_and_pd(rng, _mm256_or_pd(bigX, _mm256_cmp_pd(x, _mm256_setzero_pd(), _CMP_EQ_OQ)));
    __m256d xs = _mm256_and_pd(x, rng);
    __m256d kf = _mm256_round_pd(_mm256_mul_pd(xs, inv_ln2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m128i ki = _mm256_cvtpd_epi32(kf);
    __m128i ji = _mm_and_si128(ki, mask15);
    __m128i mi = _mm_srai_epi32(ki, 4);

    __m256d rhi = _mm256_fnmadd_pd(kf, c1, xs);
    __m256d rlo = _mm256_mul_pd(_mm256_sub_pd(_mm256_setzero_pd(), kf), c2);
    __m256d r = _mm256_add_pd(rhi, rlo);
    __m256d bigR = _mm256_cmp_pd(_mm256_andnot_pd(vsign, r), vtiny, _CMP_GE_OQ);
    r = _mm256_and_pd(r, bigR);
    rhi = _mm256_and_pd(rhi, bigR);
    rlo = _mm256_and_pd(rlo, bigR);
    __m256d r2 = _mm256_mul_pd(r, r);
    __m256d r4 = _mm256_mul_pd(r2, r2);
    __m256d p0 = _mm256_fmadd_pd(r, k3, k2);
    __m256d p1 = _mm256_fmadd_pd(r, k5, k4);
    __m256d p2 = _mm256_fmadd_pd(r, k7, k6);
    __m256d p3 = _mm256_fmadd_pd(r2, k8, p2);
    __m256d polyHi = _mm256_fmadd_pd(r2, _mm256_fmadd_pd(r4, p3, _mm256_fmadd_pd(r2, p1, p0)), rlo);

    __m256d thi = _mm256_mask_i32gather_pd(_mm256_setzero_pd(), EXP16_T_HI, ji, _mm256_castsi256_pd(_mm256_set1_epi64x(-1)), 8);
    __m256d tlo = _mm256_mask_i32gather_pd(_mm256_setzero_pd(), EXP16_T_LO, ji, _mm256_castsi256_pd(_mm256_set1_epi64x(-1)), 8);
    __m256d p_hi = _mm256_mul_pd(thi, rhi);
    __m256d p_lo = _mm256_fmadd_pd(tlo, rhi, _mm256_fmsub_pd(thi, rhi, p_hi));
    __m256d rem = _mm256_fmadd_pd(thi, polyHi, _mm256_add_pd(tlo, p_lo));
    __m256d s_hi = _mm256_add_pd(thi, p_hi);
    __m256d s_lo = _mm256_sub_pd(p_hi, _mm256_sub_pd(s_hi, thi));
    __m256d tail = _mm256_add_pd(s_lo, rem);
    __m256d delta = _mm256_mul_pd(thi, cdelta);
    __m256d up = _mm256_add_pd(s_hi, _mm256_add_pd(tail, delta));
    __m256d dn = _mm256_add_pd(s_hi, _mm256_sub_pd(tail, delta));

    __m256d ok = _mm256_and_pd(rng, _mm256_cmp_pd(up, dn, _CMP_EQ_OQ));
    __m256i exp_add = _mm256_slli_epi64(_mm256_cvtepi32_epi64(mi), 52);
    __m256d res = _mm256_castsi256_pd(_mm256_add_epi64(_mm256_castpd_si256(up), exp_add));
    _mm256_storeu_pd(ex + k, res);
    bad |= ((uint64_t)((~_mm256_movemask_pd(ok)) & 15) << k);
  }
  for (; k < n; ++k) {
    const double d = src[k] - sub;
    if constexpr (SaveDiff) diffOut[k] = d;
    ex[k] = std::exp(d);
  }
  while (bad) {
    const int idx = __builtin_ctzll(bad);
    bad &= bad - 1;
    ex[idx] = std::exp(SaveDiff ? diffOut[idx] : (src[idx] - sub));
  }
}
}  // namespace ziv4

template <bool SaveShifted>
static inline void expShiftRowAvx2(const double* src, int K, double shift,
                                   double* outShifted, double* outExp) noexcept {
  for (int base = 0; base < K; base += 64) {
    const int chunk = std::min(64, K - base);
    ziv4::fillSubExp64Avx2Fma<SaveShifted>(src + base, chunk, shift,
                                           SaveShifted ? outShifted + base : nullptr, outExp + base);
  }
}
#else
#define AF2LOSS_ZIV_AVX2 0
#endif

static inline bool isRoundNearest() noexcept {
#if defined(__SSE2__) && !defined(__CUDACC__)
  return (_mm_getcsr() & _MM_ROUND_MASK) == _MM_ROUND_NEAREST;
#else
  return std::fegetround() == FE_TONEAREST;
#endif
}

static inline bool useZivExpFastPath(int K) noexcept {
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
  (void)K;
  return false;
#else
  if (K < 16 || K > 128) return false;
  if (!isRoundNearest()) return false;
#if (defined(__GLIBC__) || defined(__APPLE__)) && !defined(__CUDACC__)
#if defined(__AVX512F__)
  return true;
#elif defined(__GNUC__) && defined(__x86_64__) && !defined(__AVX2__)
  if (cpuHasZivAvx512()) return true;
#elif defined(__ARM_NEON) && defined(__aarch64__)
  return true;
#endif
#endif
#if AF2LOSS_ZIV_AVX2
  return cpuHasZivAvx2();
#else
  return false;
#endif
#endif
}

template <bool SaveShifted>
static inline void expShiftRowFast(const double* __restrict__ src, int K, double shift,
                                   double* __restrict__ outShifted, double* __restrict__ outExp) noexcept {
#if (defined(__GLIBC__) || defined(__APPLE__)) && !defined(__CUDACC__)
#if defined(__AVX512F__)
  expShiftRowAvx512<SaveShifted>(src, K, shift, outShifted, outExp);
  return;
#elif defined(__GNUC__) && defined(__x86_64__) && !defined(__AVX2__)
  if (cpuHasZivAvx512()) {
    expShiftRowAvx512<SaveShifted>(src, K, shift, outShifted, outExp);
    return;
  }
#elif defined(__ARM_NEON) && defined(__aarch64__)
  expShiftRowNeon<SaveShifted>(src, K, shift, outShifted, outExp);
  return;
#endif
#endif
#if AF2LOSS_ZIV_AVX2
  if (cpuHasZivAvx2()) {
    expShiftRowAvx2<SaveShifted>(src, K, shift, outShifted, outExp);
    return;
  }
#endif
  for (int k = 0; k < K; ++k) {
    const double d = src[k] - shift;
    if constexpr (SaveShifted) outShifted[k] = d;
    outExp[k] = std::exp(d);
  }
}

// Round the gradient product before adding it, including the +0.0 in the
// overwrite case. A fused operation can give a different sign on underflow.
template <bool Overwrite>
#if !defined(__CUDACC__) && defined(__GNUC__) && !defined(__clang__)
__attribute__((noinline, optimize("fp-contract=off")))
#endif
inline double softmaxXentCoreImpl(const double* logits, int K, int label, double scale, double* g) {
#if !defined(__CUDACC__) && defined(__clang__)
#pragma clang fp contract(off)
#endif
  if (K <= 0) return 0.0;
  if (!logits || label < 0 || label >= K) {
    if constexpr (Overwrite) {
      if (g) std::fill_n(g, K, 0.0);
    }
    return 0.0;
  }
  int peak = 0;
  double mx = logits[0];
  for (int k = 1; k < K; ++k) {
    if (logits[k] > mx) { mx = logits[k]; peak = k; }
  }
  if (std::isfinite(mx) && useZivExpFastPath(K)) {
    alignas(64) double shifted[128];
    alignas(64) double ex[128];
    if (g) expShiftRowFast<true>(logits, K, mx, shifted, ex);
    else expShiftRowFast<false>(logits, K, mx, nullptr, ex);
    double tail = 0;
    for (int k = 0; k < peak; ++k) tail += ex[k];
    for (int k = peak + 1; k < K; ++k) tail += ex[k];
    const double logZ = std::log1p(tail);
    if (g) {
      if constexpr (Overwrite) {
        if (scale == 0.0 && !std::signbit(scale) && std::isfinite(logZ)) {
          std::fill_n(g, K, 0.0);
          return (mx - logits[label]) + logZ;
        }
      }
      const double labelShifted = shifted[label];
      if (std::isfinite(logZ)) {
        shifted[label] = logZ;
        expShiftRowFast<false>(shifted, K, logZ, nullptr, ex);
        ex[label] = std::expm1(labelShifted - logZ);
      } else {
        for (int k = 0; k < K; ++k) {
          ex[k] = (k == label) ? std::expm1(labelShifted - logZ) : std::exp(shifted[k] - logZ);
        }
      }
      if constexpr (Overwrite) {
        for (int k = 0; k < K; ++k) g[k] = 0.0 + scale * ex[k];
      } else {
        // Match the scalar multiply/add order for existing gradients.
        // GCC before 14 does not accept the novector pragma.
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ < 14
        volatile double* dst = g;
#else
        double* dst = g;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#elif defined(__GNUC__) && __GNUC__ >= 14
#pragma GCC novector
#endif
#endif
        for (int k = 0; k < K; ++k) {
          const double v = scale * ex[k];
          dst[k] = dst[k] + v;
        }
      }
    }
    return (mx - logits[label]) + logZ;
  }
  if (K <= 64 && g) {
    double shifted[64];
    double tail = 0;
    for (int k = 0; k < peak; ++k) {
      const double d = logits[k] - mx;
      shifted[k] = d;
      tail += std::exp(d);
    }
    shifted[peak] = logits[peak] - mx;
    for (int k = peak + 1; k < K; ++k) {
      const double d = logits[k] - mx;
      shifted[k] = d;
      tail += std::exp(d);
    }
    const double logZ = std::log1p(tail);
    if constexpr (Overwrite) {
      if (scale == 0.0 && !std::signbit(scale) && std::isfinite(mx) && std::isfinite(logZ)) {
        std::fill_n(g, K, 0.0);
        return (mx - logits[label]) + logZ;
      }
    }
    const int split = (label >= 0 && label < K) ? label : K;
    for (int k = 0; k < split; ++k) {
      const double v = scale * std::exp(shifted[k] - logZ);
      if constexpr (Overwrite) { g[k] = 0.0 + v; } else { g[k] += v; }
    }
    if (split < K) {
      const double v = scale * std::expm1(shifted[split] - logZ);
      if constexpr (Overwrite) { g[split] = 0.0 + v; } else { g[split] += v; }
      for (int k = split + 1; k < K; ++k) {
        const double v2 = scale * std::exp(shifted[k] - logZ);
        if constexpr (Overwrite) { g[k] = 0.0 + v2; } else { g[k] += v2; }
      }
    }
    return (mx - logits[label]) + logZ;
  }
  double tail = 0;
  for (int k = 0; k < peak; ++k) tail += std::exp(logits[k] - mx);
  for (int k = peak + 1; k < K; ++k) tail += std::exp(logits[k] - mx);
  const double logZ = std::log1p(tail);
  if (g) {
    for (int k = 0; k < K; ++k) {
      const double logp = (logits[k] - mx) - logZ;
      const double v = scale * (k == label ? std::expm1(logp) : std::exp(logp));
      if constexpr (Overwrite) { g[k] = 0.0 + v; } else { g[k] += v; }
    }
  }
  return (mx - logits[label]) + logZ;
}

AF2LOSS_HOST_API double softmaxXentCoreOverwrite(const double* logits, int K, int label, double scale, double* g) {
  return softmaxXentCoreImpl<true>(logits, K, label, scale, g);
}

AF2LOSS_HOST_API double softmaxXentCoreAccum(const double* logits, int K, int label, double scale, double* g) {
  return softmaxXentCoreImpl<false>(logits, K, label, scale, g);
}
#endif  // !AF2LOSS_HOST_DECL_ONLY

template <bool Overwrite>
inline double softmaxXentCore(const double* logits, int K, int label, double scale, double* g) {
  if constexpr (Overwrite) return softmaxXentCoreOverwrite(logits, K, label, scale, g);
  else return softmaxXentCoreAccum(logits, K, label, scale, g);
}

}  // namespace detail

#include "af2train_tables.inc"

constexpr int GLY = 7;

// --------------------------------------------------------------------------------------------------- small helpers
inline int workers(int n) { return std::min(std::max(1, std::min<int>((int)std::thread::hardware_concurrency(), 32)), std::max(1, n)); }

template <class Fn>
inline void parallelLogical(int n, Fn&& f) {     // f(begin, end, worker): exact workers(n) chunks on physicalThreads
  const int T = workers(n);
  const int P = detail::physicalThreads(T);
  detail::runTeam(P, [&](int tid) {
    const int w0 = (int)((long)T * tid / P), w1 = (int)((long)T * (tid + 1) / P);
    for (int w = w0; w < w1; ++w) {
      f((int)((long)n * w / T), (int)((long)n * (w + 1) / T), w);
    }
  });
}

inline void parallelFor(int n, const std::function<void(int, int, int)>& f) {
  parallelLogical(n, f);
}

// r3.rigids_from_3_points: Gram-Schmidt, x along origin - negX, the rotation's columns e0, e1, e2
inline void frameFrom3(const double* negX, const double* origin, const double* xy, double* r) {
  double e0[3], e1[3], e2[3];
  for (int k = 0; k < 3; ++k) e0[k] = origin[k] - negX[k];
  double n0 = detail::sqrtNonNeg(e0[0] * e0[0] + e0[1] * e0[1] + e0[2] * e0[2] + 1e-8);
  for (int k = 0; k < 3; ++k) e0[k] /= n0;
  for (int k = 0; k < 3; ++k) e1[k] = xy[k] - origin[k];
  double c = e1[0] * e0[0] + e1[1] * e0[1] + e1[2] * e0[2];
  for (int k = 0; k < 3; ++k) e1[k] -= c * e0[k];
  double n1 = detail::sqrtNonNeg(e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2] + 1e-8);
  for (int k = 0; k < 3; ++k) e1[k] /= n1;
  e2[0] = e0[1] * e1[2] - e0[2] * e1[1]; e2[1] = e0[2] * e1[0] - e0[0] * e1[2]; e2[2] = e0[0] * e1[1] - e0[1] * e1[0];
  for (int i = 0; i < 3; ++i) { r[i * 3] = e0[i]; r[i * 3 + 1] = e1[i]; r[i * 3 + 2] = e2[i]; }
  for (int k = 0; k < 3; ++k) r[9 + k] = origin[k];
}
// R <- R @ diag(d)
inline void rotDiag(double* r, double d0, double d1, double d2) {
  for (int i = 0; i < 3; ++i) { r[i * 3] *= d0; r[i * 3 + 1] *= d1; r[i * 3 + 2] *= d2; }
}
// local = R^T (x - t)
inline void toLocal(const double* r, const double* x, double* o) {
  double v[3] = {x[0] - r[9], x[1] - r[10], x[2] - r[11]};
  for (int j = 0; j < 3; ++j) o[j] = r[j] * v[0] + r[3 + j] * v[1] + r[6 + j] * v[2];
}
inline double dist(const double* a, const double* b, double eps) {
  double s = eps;
  for (int k = 0; k < 3; ++k) s += (a[k] - b[k]) * (a[k] - b[k]);
  return eps >= 0.0 ? detail::sqrtNonNeg(s) : std::sqrt(s);
}

// --------------------------------------------------------------------------------------------------- the truth
struct Truth {
  int L = 0;
  std::vector<int> aatype;
  std::vector<double> residueIndex, seqMask, pos37, mask37;      // [L], [L], [L,37,3], [L,37]
  double resolution = 0;                                         // 0: NMR or distillation (the heads that filter skip it)
  double useClampedFape = 1;                                     // 1 clamped, 0 unclamped (AF2 draws 0.9 / 0.1)
  // derived
  std::vector<double> gtFrames, altFrames, frameExists;          // [L,8,12] x2, [L,8]
  std::vector<double> pos14, altPos14, exists14, altExists14;    // the truth in atom14, and renamed
  std::vector<double> atomExists14, ambiguous14, atomExists37;   // what the residue type has
  std::vector<double> chi, chiMask;                              // [L,4,2] (sin, cos), [L,4]
  std::vector<double> pseudoBeta, pseudoBetaMask;                // [L,3], [L]
};

inline int clampAa(int a) { return a < 0 || a > 20 ? 20 : a; }

inline Truth makeTruth(int L, const std::vector<int>& aatype, const std::vector<double>& residueIndex,
                       const std::vector<double>& pos37, const std::vector<double>& mask37, double resolution) {
  if (L < 0) throw std::invalid_argument("makeTruth: negative L");
  const size_t nL = (size_t)L;
  if (nL > std::numeric_limits<size_t>::max() / 111) {
    throw std::invalid_argument("makeTruth: L too large");
  }
  if (aatype.size() < nL || residueIndex.size() < nL || pos37.size() < nL * 111 || mask37.size() < nL * 37) {
    throw std::invalid_argument("makeTruth: input vectors shorter than required for L");
  }
  Truth T;
  T.L = L; T.resolution = resolution;
  if (L == 0) return T;
  T.aatype = aatype; T.residueIndex = residueIndex; T.pos37 = pos37; T.mask37 = mask37;
  T.seqMask.assign(nL, 1);
  T.gtFrames.assign(nL * 96, 0); T.altFrames.assign(nL * 96, 0); T.frameExists.assign(nL * 8, 0);
  T.pos14.assign(nL * 42, 0); T.altPos14.assign(nL * 42, 0); T.exists14.assign(nL * 14, 0);
  T.altExists14.assign(nL * 14, 0); T.atomExists14.assign(nL * 14, 0); T.ambiguous14.assign(nL * 14, 0);
  T.atomExists37.assign(nL * 37, 0);
  T.chi.assign(nL * 8, 0); T.chiMask.assign(nL * 4, 0);
  T.pseudoBeta.assign(nL * 3, 0); T.pseudoBetaMask.assign(nL, 0);
  for (int i = 0; i < L; ++i) {
    const int a = clampAa(aatype[i]);
    const double* p = &pos37[(size_t)i * 111];
    const double* m = &mask37[(size_t)i * 37];
    // atom14 (make_atom14_masks / make_atom14_positions / get_alt_atom14)
    for (int k = 0; k < 14; ++k) {
      const double ex = AF2T_ATOM14_MASK[a * 14 + k];
      const int at = AF2T_ATOM14_TO_37[a * 14 + k];
      T.atomExists14[i * 14 + k] = ex;
      T.ambiguous14[i * 14 + k] = AF2T_AMBIGUOUS14[a * 14 + k];
      T.exists14[i * 14 + k] = ex * m[at];
      for (int c = 0; c < 3; ++c) T.pos14[(size_t)i * 42 + k * 3 + c] = T.exists14[i * 14 + k] != 0 ? p[at * 3 + c] * T.exists14[i * 14 + k] : 0.0;
    }
    for (int k = 0; k < 14; ++k) {                    // the renaming is a permutation: alt[k] = gt[swap[k]]
      const int s = AF2T_SWAP14[a * 14 + k];
      T.altExists14[i * 14 + k] = T.exists14[i * 14 + s];
      for (int c = 0; c < 3; ++c) T.altPos14[(size_t)i * 42 + k * 3 + c] = T.pos14[(size_t)i * 42 + s * 3 + c];
    }
    for (int k = 0; k < 37; ++k) T.atomExists37[i * 37 + k] = AF2T_ATOM37_MASK[a * 37 + k];
    // the rigid groups (atom37_to_frames)
    for (int g = 0; g < 8; ++g) {
      const int* b = &AF2T_GROUP_BASE37[(a * 8 + g) * 3];
      T.frameExists[i * 8 + g] = std::min(m[b[0]], std::min(m[b[1]], m[b[2]])) * AF2T_GROUP_MASK[a * 8 + g];
      // (a masked group keeps the frame DeepMind's atom37_to_frames gives it; only non-finite positions leave it zero)
      bool finite = true;
      for (int k = 0; k < 3; ++k) for (int c = 0; c < 3; ++c) finite &= std::isfinite(p[b[k] * 3 + c]);
      if (T.frameExists[i * 8 + g] == 0 && !finite) continue;
      double* r = &T.gtFrames[(size_t)i * 96 + g * 12];
      frameFrom3(p + b[0] * 3, p + b[1] * 3, p + b[2] * 3, r);
      if (g == 0) rotDiag(r, -1, 1, -1);
      double* q = &T.altFrames[(size_t)i * 96 + g * 12];
      std::copy(r, r + 12, q);
      if (AF2T_GROUP_AMBIGUOUS[a * 8 + g] > 0) rotDiag(q, 1, -1, -1);
    }
    // the chi angles (atom37_to_torsion_angles' last four; the pipeline keeps them as angles, so a unit (sin, cos))
    for (int c = 0; c < 4; ++c) {
      const int* at = &AF2T_CHI_ATOMS37[(a * 4 + c) * 4];
      T.chiMask[i * 4 + c] = AF2T_CHI_MASK[a * 4 + c] * m[at[0]] * m[at[1]] * m[at[2]] * m[at[3]];
      if (T.chiMask[i * 4 + c] == 0) { T.chi[(size_t)i * 8 + c * 2] = 0; T.chi[(size_t)i * 8 + c * 2 + 1] = 1; continue; }
      double r[12], f[3];
      frameFrom3(p + at[1] * 3, p + at[2] * 3, p + at[0] * 3, r);
      toLocal(r, p + at[3] * 3, f);
      const double n = detail::sqrtNonNeg(f[2] * f[2] + f[1] * f[1]);
      T.chi[(size_t)i * 8 + c * 2] = n > 0 ? f[2] / n : 0;
      T.chi[(size_t)i * 8 + c * 2 + 1] = n > 0 ? f[1] / n : 1;
    }
    // the pseudo-beta (make_pseudo_beta): CA for glycine, CB otherwise
    const int pb = aatype[i] == GLY ? 1 : 3;
    for (int c = 0; c < 3; ++c) T.pseudoBeta[i * 3 + c] = p[pb * 3 + c];
    T.pseudoBetaMask[i] = m[pb];
  }
  return T;
}

// --------------------------------------------------------------------------------------------------- what the model outputs
struct Pred {
  int L = 0, layers = 8, msaRows = 0;
  const double* traj = nullptr;        // [layers, L, 12]  the backbone rigid of every structure-module iteration
  const double* scFrames = nullptr;    // [L, 8, 12]       the last iteration's eight global group frames
  const double* pos14 = nullptr;       // [L, 14, 3]       the last iteration's atoms
  const double* angles = nullptr;      // [layers, L, 7, 2]
  const double* unnormAngles = nullptr;// [layers, L, 7, 2]
  const double* distogram = nullptr;   // [L, L, 64]
  const double* maskedMsa = nullptr;   // [msaRows, L, 23]
  const int* trueMsa = nullptr;        // [msaRows, L]
  const double* bertMask = nullptr;    // [msaRows, L]
  const double* plddt = nullptr;       // [L, 50]
  const double* resolved = nullptr;    // [L, 37]
  const double* pae = nullptr;         // [L, L, 64]
};
struct Grads {   // d total / d each output (sized by af2Loss)
  std::vector<double> traj, scFrames, pos14, angles, unnormAngles, distogram, maskedMsa, plddt, resolved, pae;
};
// AlphaFold 2's config (model/config.py), heads and structure module; violation 1 and experimentally resolved 0.01 are
// its fine-tuning values (OpenFold's initial training has both 0), PAE 0 the monomer's (0.1 to fine-tune a pTM model)
struct Weights {
  double structure = 1, sidechainFrac = 0.5, chi = 0.5, angleNorm = 0.01, violation = 1;
  double distogram = 0.3, maskedMsa = 2, plddt = 0.01, resolved = 0.01, pae = 0;
  double fapeClamp = 10, fapeScale = 10, scClamp = 10, scScale = 10;
  double minResolution = 0.1, maxResolution = 3;
};
struct Terms {
  double bbFape = 0, bbFapeLast = 0, scFape = 0, chi = 0, angleNorm = 0, violation = 0;
  double bondCN = 0, angleCACN = 0, angleCNCA = 0, clash = 0, within = 0;   // the violation's parts (sums per atom)
  double distogram = 0, maskedMsa = 0, plddt = 0, resolved = 0, pae = 0;
  double structure = 0, total = 0;
  std::vector<double> altNamingIsBetter, lddtCa;
};

// all_atom.frame_aligned_point_error, with its gradient (times `scale`) into the predicted frames and points
#if AF2LOSS_HOST_DECL_ONLY
double fape(int nF, const double* F, const double* Ft, const double* fm, int nP, const double* X, const double* Xt,
            const double* pm, double lengthScale, double clamp, double scale, double* dF, double* dX,
            double eps = 1e-4);
#else
AF2LOSS_HOST_API double fape(int nF, const double* F, const double* Ft, const double* fm, int nP, const double* X, const double* Xt,
                             const double* pm, double lengthScale, double clamp, double scale, double* dF, double* dX,
                             double eps = 1e-4) {
  double sf = 0, sp = 0;
  for (int f = 0; f < nF; ++f) sf += fm[f];
  for (int p = 0; p < nP; ++p) sp += pm[p];
  const double Z = eps + sf * sp;
  std::vector<int> live;
  live.reserve((size_t)std::max(0, nP));
  for (int p = 0; p < nP; ++p) if (pm[p] != 0) live.push_back(p);
  const size_t M = live.size();
  std::vector<double> packed(M * 7);
  double* px = packed.data();
  double* py = px + M;
  double* pz = py + M;
  double* tx = pz + M;
  double* ty = tx + M;
  double* tz = ty + M;
  double* pmp = tz + M;
  for (size_t k = 0; k < M; ++k) {
    const size_t p3 = (size_t)live[k] * 3;
    px[k] = X[p3]; py[k] = X[p3 + 1]; pz[k] = X[p3 + 2];
    tx[k] = Xt[p3]; ty[k] = Xt[p3 + 1]; tz[k] = Xt[p3 + 2];
    pmp[k] = pm[live[k]];
  }
  const int W = workers(nF);
  const bool needGrad = (dF != nullptr || dX != nullptr);
  std::vector<double> part((size_t)W, 0.0);
  std::vector<double> dXp(dX ? (size_t)W * M * 3 : 0, 0.0);
  const int simdMode = eps >= 0.0 ? detail::activeClashGridSimdMode() : 0;
  const bool usesFma = detail::fapeUsesFma();
  parallelLogical(nF, [&](int f0, int f1, int w) {
    double s = 0.0;
    double* wx = dX ? dXp.data() + (size_t)w * M * 3 : nullptr;
    double* wy = dX ? wx + M : nullptr;
    double* wz = dX ? wy + M : nullptr;
    for (int f = f0; f < f1; ++f) {
      if (fm[f] == 0) continue;
      const double* r = F + (size_t)f * 12;
      const double* rt = Ft + (size_t)f * 12;
      double dR[12] = {0};
      detail::fapeRowDispatch(simdMode, usesFma, r, rt, fm[f], M, px, py, pz, tx, ty, tz, pmp,
                              lengthScale, clamp, scale, Z, eps, needGrad, s, dR, wx, wy, wz);
      if (dF) for (int k = 0; k < 12; ++k) dF[(size_t)f * 12 + k] += dR[k];
    }
    part[(size_t)w] = s;
  });
  if (dX && W > 0 && nP > 0) {
    for (size_t q = 0; q < (size_t)nP * 3; ++q) dX[q] += 0.0;
    for (int w = 0; w < W; ++w) {
      const double* wx = dXp.data() + (size_t)w * M * 3;
      const double* wy = wx + M;
      const double* wz = wy + M;
      for (size_t k = 0; k < M; ++k) {
        const size_t p3 = (size_t)live[k] * 3;
        dX[p3] += wx[k]; dX[p3 + 1] += wy[k]; dX[p3 + 2] += wz[k];
      }
    }
  }
  double s = 0;
  for (double v : part) s += v;
  return s / Z;
}
#endif  // !AF2LOSS_HOST_DECL_ONLY

// the softmax cross-entropy of one row, its gradient (softmax - one hot, times `scale`) into g
#if AF2LOSS_HOST_DECL_ONLY
double softmaxXent(const double* logits, int K, int label, double scale, double* g);
#else
AF2LOSS_HOST_API double softmaxXent(const double* logits, int K, int label, double scale, double* g) {
  return detail::softmaxXentCore<false>(logits, K, label, scale, g);
}
#endif  // !AF2LOSS_HOST_DECL_ONLY
inline bool resolutionOk(const Truth& T, const Weights& W) { return T.resolution >= W.minResolution && T.resolution <= W.maxResolution; }

// d(v / sqrt(eps + |v|^2)) applied to g: g / n - v (v . g) / n^3
inline void unitBack(const double* v, double n, const double* g, double* out) {
  const double vg = v[0] * g[0] + v[1] * g[1] + v[2] * g[2];
  for (int k = 0; k < 3; ++k) out[k] = g[k] / n - v[k] * vg / (n * n * n);
}

// --------------------------------------------------------------------------------------------------- violations
// find_structural_violations + structural_violation_loss on the predicted atom14 positions: the loss, and its
// gradient (times scale) into dpos
#if AF2LOSS_HOST_DECL_ONLY
double violationLoss(const Truth& T, const double* x, double scale, double* dx, Terms& out);
#else
AF2LOSS_HOST_API double violationLoss(const Truth& T, const double* x, double scale, double* dx, Terms& out) {
  const int L = T.L;
  if (L <= 0 || !x) return 0.0;
  const size_t nL = (size_t)L;
  if (nL > std::numeric_limits<size_t>::max() / 14 ||
      T.atomExists14.size() < nL * 14 || T.residueIndex.size() < nL || T.aatype.size() < nL) {
    throw std::invalid_argument("violationLoss: Truth buffers shorter than required for T.L");
  }
  const double* ex = T.atomExists14.data();
  auto P = [&](int i, int k) { return x + (size_t)i * 42 + k * 3; };
  auto D = [&](int i, int k) { return dx + (size_t)i * 42 + k * 3; };
  double numAtoms = 0;
  for (size_t k = 0; k < nL * 14; ++k) numAtoms += ex[k];
  // between_residue_bond_loss: the three means
  double sCN = 0, mCN = 0, sCACN = 0, mCACN = 0, sCNCA = 0, mCNCA = 0;
  struct Pep {
    double mkCN = 0, mkCACN = 0, mkCNCA = 0;
    double lenCN = 0, lenCAC = 0, lenNCA = 0;
    double errCN = 0, errCACN = 0, errCNCA = 0;
    double cos1 = 0, cos2 = 0, gtL = 0, sdL = 0;
  };
  std::vector<Pep> pep((size_t)std::max(0, L));
  const double tol = 12;
  for (int i = 0; i + 1 < L; ++i) {
    Pep& cur = pep[(size_t)i];
    const double gap = (T.residueIndex[i + 1] - T.residueIndex[i]) == 1.0 ? 1 : 0;
    cur.mkCN = ex[i * 14 + 2] * ex[(i + 1) * 14 + 0] * gap;
    cur.mkCACN = ex[i * 14 + 1] * ex[i * 14 + 2] * ex[(i + 1) * 14 + 0] * gap;
    cur.mkCNCA = ex[i * 14 + 2] * ex[(i + 1) * 14 + 0] * ex[(i + 1) * 14 + 1] * gap;
    if (cur.mkCN == 0 && cur.mkCACN == 0 && cur.mkCNCA == 0) continue;
    const bool pro = T.aatype[i + 1] == AF2T_PRO;
    const double* ca = P(i, 1); const double* c = P(i, 2); const double* n = P(i + 1, 0); const double* ca2 = P(i + 1, 1);
    cur.lenCN = dist(c, n, 1e-6);
    double u2[3];
    for (int k = 0; k < 3; ++k) u2[k] = (n[k] - c[k]) / cur.lenCN;
    if (cur.mkCN > 0) {
      cur.gtL = pro ? AF2T_CN_LENGTH[1] : AF2T_CN_LENGTH[0]; cur.sdL = pro ? AF2T_CN_STDDEV[1] : AF2T_CN_STDDEV[0];
      cur.errCN = detail::sqrtNonNeg(1e-6 + (cur.lenCN - cur.gtL) * (cur.lenCN - cur.gtL));
      sCN += cur.mkCN * std::max(0.0, cur.errCN - tol * cur.sdL); mCN += cur.mkCN;
    }
    if (cur.mkCACN > 0) {
      cur.lenCAC = dist(ca, c, 1e-6);
      double u1[3];
      for (int k = 0; k < 3; ++k) u1[k] = (ca[k] - c[k]) / cur.lenCAC;
      cur.cos1 = u1[0] * u2[0] + u1[1] * u2[1] + u1[2] * u2[2];
      cur.errCACN = detail::sqrtNonNeg(1e-6 + (cur.cos1 - AF2T_COS_CA_C_N[0]) * (cur.cos1 - AF2T_COS_CA_C_N[0]));
      sCACN += cur.mkCACN * std::max(0.0, cur.errCACN - tol * AF2T_CN_STDDEV[0]); mCACN += cur.mkCACN;   // (AF2's stddev, as written)
    }
    if (cur.mkCNCA > 0) {
      cur.lenNCA = dist(n, ca2, 1e-6);
      double u3[3];
      for (int k = 0; k < 3; ++k) u3[k] = (ca2[k] - n[k]) / cur.lenNCA;
      cur.cos2 = -(u2[0] * u3[0] + u2[1] * u3[1] + u2[2] * u3[2]);
      cur.errCNCA = detail::sqrtNonNeg(1e-6 + (cur.cos2 - AF2T_COS_C_N_CA[0]) * (cur.cos2 - AF2T_COS_C_N_CA[0]));
      sCNCA += cur.mkCNCA * std::max(0.0, cur.errCNCA - tol * AF2T_COS_C_N_CA[1]); mCNCA += cur.mkCNCA;
    }
  }
  out.bondCN = sCN / (mCN + 1e-6); out.angleCACN = sCACN / (mCACN + 1e-6); out.angleCNCA = sCNCA / (mCNCA + 1e-6);
  if (dx) {
    for (int i = 0; i + 1 < L; ++i) {
      const Pep& cur = pep[(size_t)i];
      if (cur.mkCN == 0 && cur.mkCACN == 0 && cur.mkCNCA == 0) continue;
      const double* ca = P(i, 1); const double* c = P(i, 2); const double* n = P(i + 1, 0); const double* ca2 = P(i + 1, 1);
      double vCN[3], vCAC[3] = {0, 0, 0}, vNCA[3] = {0, 0, 0};
      for (int k = 0; k < 3; ++k) vCN[k] = n[k] - c[k];
      double gLenCN = 0;                                    // d / d lenCN, then the unit vectors' cotangents
      double gU1[3] = {0, 0, 0}, gU2[3] = {0, 0, 0}, gU3[3] = {0, 0, 0};
      bool hasU1 = false, hasU2 = false, hasU3 = false;
      if (cur.mkCN > 0 && cur.errCN - tol * cur.sdL > 0) gLenCN += scale * cur.mkCN / (mCN + 1e-6) * (cur.lenCN - cur.gtL) / cur.errCN;
      if (cur.mkCACN > 0 && cur.errCACN - tol * AF2T_CN_STDDEV[0] > 0) {
        const double g = scale * cur.mkCACN / (mCACN + 1e-6) * (cur.cos1 - AF2T_COS_CA_C_N[0]) / cur.errCACN;
        for (int k = 0; k < 3; ++k) { vCAC[k] = ca[k] - c[k]; gU1[k] += g * vCN[k] / cur.lenCN; gU2[k] += g * vCAC[k] / cur.lenCAC; }
        hasU1 = hasU2 = true;
      }
      if (cur.mkCNCA > 0 && cur.errCNCA - tol * AF2T_COS_C_N_CA[1] > 0) {
        const double g = scale * cur.mkCNCA / (mCNCA + 1e-6) * (cur.cos2 - AF2T_COS_C_N_CA[0]) / cur.errCNCA;
        for (int k = 0; k < 3; ++k) { vNCA[k] = ca2[k] - n[k]; gU2[k] -= g * vNCA[k] / cur.lenNCA; gU3[k] -= g * vCN[k] / cur.lenCN; }
        hasU2 = hasU3 = true;
      }
      if (gLenCN != 0 || hasU2) {
        double b[3] = {0, 0, 0};
        if (hasU2) unitBack(vCN, cur.lenCN, gU2, b);
        for (int k = 0; k < 3; ++k) {
          const double gCN = (gLenCN != 0 ? gLenCN * vCN[k] / cur.lenCN : 0.0) + b[k];        // d / d vCN
          D(i + 1, 0)[k] += gCN; D(i, 2)[k] -= gCN;
        }
      }
      if (hasU1) {
        double a[3]; unitBack(vCAC, cur.lenCAC, gU1, a);
        for (int k = 0; k < 3; ++k) { D(i, 1)[k] += a[k]; D(i, 2)[k] -= a[k]; }
      }
      if (hasU3) {
        double cc[3]; unitBack(vNCA, cur.lenNCA, gU3, cc);
        for (int k = 0; k < 3; ++k) { D(i + 1, 1)[k] += cc[k]; D(i + 1, 0)[k] -= cc[k]; }
      }
    }
  }
  // between_residue_clash_loss (per-atom sums count each clashing pair twice) and within_residue_violations
  const double clashScale = 2 / (1e-6 + numAtoms);
  const int W = workers(L);
  std::vector<double> part((size_t)W, 0.0);

  // Collect active atoms directly into SoA arrays (never touching masked-out ex == 0 entries).
  bool useExactFallback = (L <= 16);
  double maxRadius = 0.0;
  double loX = 0.0, hiX = 0.0, loY = 0.0, hiY = 0.0, loZ = 0.0, hiZ = 0.0;
  std::vector<double> qPx, qPy, qPz, qRad;
  std::vector<uint8_t> qAtom;
  std::vector<uint32_t> resStart((size_t)L + 1, 0);
  if (!useExactFallback) {
    const size_t est = (size_t)L * 10;
    qPx.reserve(est); qPy.reserve(est); qPz.reserve(est);
    qRad.reserve(est); qAtom.reserve(est);
    for (int i = 0; i < L && !useExactFallback; ++i) {
      resStart[i] = (uint32_t)qPx.size();
      const int aaBase = clampAa(T.aatype[i]) * 14;
      for (int a = 0; a < 14; ++a) {
        const double exa = ex[i * 14 + a];
        if (exa == 0) continue;
        const double* p = P(i, a);
        const double rad = exa * AF2T_VDW37[AF2T_ATOM14_TO_37[aaBase + a]];
        if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2]) ||
            std::fabs(p[0]) >= detail::CLASH_COORD_LIMIT || std::fabs(p[1]) >= detail::CLASH_COORD_LIMIT ||
            std::fabs(p[2]) >= detail::CLASH_COORD_LIMIT || !std::isfinite(rad) ||
            std::fabs(rad) >= detail::CLASH_RAD_LIMIT) {
          useExactFallback = true;
          break;
        }
        if (qPx.empty()) {
          loX = hiX = p[0]; loY = hiY = p[1]; loZ = hiZ = p[2];
        } else {
          if (p[0] < loX) loX = p[0];
          if (p[0] > hiX) hiX = p[0];
          if (p[1] < loY) loY = p[1];
          if (p[1] > hiY) hiY = p[1];
          if (p[2] < loZ) loZ = p[2];
          if (p[2] > hiZ) hiZ = p[2];
        }
        if (rad > maxRadius) maxRadius = rad;
        qPx.push_back(p[0]); qPy.push_back(p[1]); qPz.push_back(p[2]);
        qRad.push_back(rad); qAtom.push_back((uint8_t)a);
      }
    }
    resStart[L] = (uint32_t)qPx.size();
  }
  const double maxCutoff = 2.0 * maxRadius - 1.5;
  if (!std::isfinite(maxCutoff) || !std::isfinite(maxCutoff + 0.01)) useExactFallback = true;
  if (!useExactFallback && qPx.size() <= 64) useExactFallback = true;

  const int simdMode = detail::activeClashGridSimdMode();
  const bool useFma = detail::distSq3EpsUsesFma() && detail::hwClashGridHasFma();
  const double scaleClash = scale * clashScale;
  bool needZeroDxTouch = false;
  bool withinDone = false;
  double within = 0.0;

  auto runWithinRange = [&](int i0, int i1, bool zeroTouch, double* wScal,
                            std::vector<double>* wVec, std::vector<detail::WithinGradHit>* wGradOut) {
    constexpr int BATCH = 4;
    int bRes[BATCH];
    int bNa[BATCH];
    int bAct[BATCH][14];
    alignas(64) double bAx[BATCH * 24], bAy[BATCH * 24], bAz[BATCH * 24];
    double bDMat[BATCH][14][14];
    double locWithin = wScal ? *wScal : 0.0;
    for (int iBase = i0; iBase < i1; iBase += BATCH) {
      const int iLim = std::min(i1, iBase + BATCH);
      int bCnt = 0;
      for (int i = iBase; i < iLim; ++i) {
        if (zeroTouch) {
          double* di = dx + (size_t)i * 42;
          for (int k = 0; k < 42; ++k) di[k] += 0.0;
        }
        const double* xi = x + (size_t)i * 42;
        const double* exi = ex + (size_t)i * 14;
        int na = 0;
        double* ax = bAx + (size_t)bCnt * 24;
        double* ay = bAy + (size_t)bCnt * 24;
        double* az = bAz + (size_t)bCnt * 24;
        for (int a = 0; a < 14; ++a) {
          if (exi[a] != 0.0) {
            const double* p = xi + a * 3;
            bAct[bCnt][na] = a;
            ax[na] = p[0]; ay[na] = p[1]; az[na] = p[2];
            ++na;
          }
        }
        if (na < 2) continue;
        for (int k = na; k < 24; ++k) { ax[k] = 0.0; ay[k] = 0.0; az[k] = 0.0; }
        bRes[bCnt] = i;
        bNa[bCnt] = na;
        ++bCnt;
      }
      if (bCnt == 0) continue;
      bool didSimd = false;
#if !defined(__CUDACC__) && (defined(__x86_64__) || defined(_M_X64)) && \
    (AF2LOSS_CLASH_SIMD_RUNTIME || (defined(__AVX512F__) && defined(__AVX2__) && defined(__FMA__) && defined(__POPCNT__)))
      if (simdMode == 2) {
        if (useFma) {
          detail::withinDistMatBatchAvx512<1>(bCnt, bNa, bAx, bAy, bAz, bDMat);
        } else {
          detail::withinDistMatBatchAvx512<0>(bCnt, bNa, bAx, bAy, bAz, bDMat);
        }
        didSimd = true;
      }
#endif
#if !defined(__CUDACC__) && (defined(__x86_64__) || defined(_M_X64)) && \
    (AF2LOSS_CLASH_SIMD_RUNTIME || defined(__AVX2__))
      if (!didSimd && simdMode == 1) {
#if AF2LOSS_CLASH_SIMD_RUNTIME || (defined(__AVX2__) && defined(__FMA__))
        if (useFma) {
          detail::withinDistMatBatchAvx2Fma(bCnt, bNa, bAx, bAy, bAz, bDMat);
        } else
#endif
        {
          detail::withinDistMatBatchAvx2NoFma(bCnt, bNa, bAx, bAy, bAz, bDMat);
        }
        didSimd = true;
      }
#endif
      if (!didSimd) {
        detail::withinDistMatBatchScalar(bCnt, bNa, bAx, bAy, bAz, bDMat);
      }
      for (int bi = 0; bi < bCnt; ++bi) {
        const int i = bRes[bi];
        const int na = bNa[bi];
        const int t = clampAa(T.aatype[i]);
        const double* xi = x + (size_t)i * 42;
        double* di = (dx && !wGradOut) ? (dx + (size_t)i * 42) : nullptr;
        for (int u = 0; u < na; ++u) {
          const int a = bAct[bi][u];
          const double* p = xi + a * 3;
          const int rowBase = (t * 14 + a) * 14;
          for (int v = 0; v < na; ++v) {
            if (u == v) continue;
            const int b = bAct[bi][v];
            const double d = bDMat[bi][u][v];
            const double lo = AF2T_BOUND_LO[rowBase + b], hi = AF2T_BOUND_HI[rowBase + b];
            double l = 0.0, gd = 0.0;
            if (lo - d > 0.0) { l += lo - d; gd -= 1.0; }
            if (d - hi > 0.0) { l += d - hi; gd += 1.0; }
            if (wVec) {
              if (l != 0.0) wVec->push_back(l);
            } else {
              locWithin += l;
            }
            if (gd != 0.0) {
              if (wGradOut) {
                wGradOut->push_back({i, (uint8_t)a, (uint8_t)b, scaleClash * gd / d});
              } else if (di) {
                const double* q = xi + b * 3;
                const double g = scaleClash * gd / d;
                for (int k = 0; k < 3; ++k) {
                  di[a * 3 + k] += g * (p[k] - q[k]);
                  di[b * 3 + k] -= g * (p[k] - q[k]);
                }
              }
            }
          }
        }
      }
    }
    if (wScal) *wScal = locWithin;
  };

  if (useExactFallback) {
    std::vector<double> radius((size_t)L * 14);
    for (int i = 0; i < L; ++i)
      for (int k = 0; k < 14; ++k) radius[i * 14 + k] = ex[i * 14 + k] * AF2T_VDW37[AF2T_ATOM14_TO_37[clampAa(T.aatype[i]) * 14 + k]];
    std::vector<std::vector<double>> dxw(dx ? W : 0, std::vector<double>(dx ? (size_t)L * 42 : 0, 0.0));
    parallelLogical(L, [&](int i0, int i1, int w) {
      double s = 0.0;
      for (int i = i0; i < i1; ++i)
        for (int j = 0; j < L; ++j) {
          if (!(T.residueIndex[i] < T.residueIndex[j])) continue;
          const bool next = T.residueIndex[i] + 1 == T.residueIndex[j];
          for (int a = 0; a < 14; ++a) {
            if (ex[i * 14 + a] == 0) continue;
            for (int b = 0; b < 14; ++b) {
              if (ex[j * 14 + b] == 0) continue;
              if (next && a == 2 && b == 0) continue;
              if (a == AF2T_CYS_SG14 && b == AF2T_CYS_SG14) continue;
              const double* p = P(i, a); const double* q = P(j, b);
              const double d = dist(p, q, 1e-10);
              const double e = radius[i * 14 + a] + radius[j * 14 + b] - 1.5 - d;
              if (e <= 0) continue;
              s += e;
              if (dx) {
                const double g = -scale * clashScale / d;
                for (int k = 0; k < 3; ++k) {
                  dxw[w][(size_t)i * 42 + a * 3 + k] += g * (p[k] - q[k]);
                  dxw[w][(size_t)j * 42 + b * 3 + k] -= g * (p[k] - q[k]);
                }
              }
            }
          }
        }
      part[w] = s;
    });
    if (dx) for (auto& b : dxw) for (size_t k = 0; k < b.size(); ++k) dx[k] += b[k];
  } else if (maxCutoff > 0.0) {
    const double hMin = maxCutoff + 0.01;
    double h = hMin;
    const double dxSpan = hiX - loX, dySpan = hiY - loY, dzSpan = hiZ - loZ;
    if (dxSpan >= 0.0 && dySpan >= 0.0 && dzSpan >= 0.0 && dxSpan < 1e5 && dySpan < 1e5 && dzSpan < 1e5) {
      const double estCells = (dxSpan / h + 1.0) * (dySpan / h + 1.0) * (dzSpan / h + 1.0);
      if (estCells > (double)detail::CLASH_MAX_DENSE_CELLS) {
        const double vol = std::max(1.0, (dxSpan + h) * (dySpan + h) * (dzSpan + h));
        const double hDense = std::cbrt(vol / (double)(detail::CLASH_MAX_DENSE_CELLS / 2));
        if (std::isfinite(hDense) && hDense > h && hDense <= hMin * 2.5) h = hDense;
      }
    }
    detail::ClashSpatialGrid grid;
    grid.buildClashSoa(qPx.data(), qPy.data(), qPz.data(), qRad.data(), T.residueIndex.data(), resStart.data(), L,
                       qAtom.data(), qPx.size(), h, loX, hiX, loY, hiY, loZ, hiZ);
    std::vector<std::vector<detail::ClashGradHit>> chunkHits(dx ? (size_t)W : 0);
    // Fuse within-residue distance/bound evaluation into the same team pass (zero second wakeup).
    std::vector<std::vector<double>> fusedWithinTerms((size_t)W);
    std::vector<std::vector<detail::WithinGradHit>> fusedWithinGrads(dx ? (size_t)W : 0);
    parallelLogical(L, [&](int i0, int i1, int w) {
      std::vector<detail::ClashHit> resHits;
      resHits.reserve(32);
      double s = 0.0;
      auto* gOut = dx ? &chunkHits[(size_t)w] : nullptr;
      bool didSimd = false;
#if !defined(__CUDACC__) && (defined(__x86_64__) || defined(_M_X64)) && \
    (AF2LOSS_CLASH_SIMD_RUNTIME || (defined(__AVX512F__) && defined(__AVX2__) && defined(__FMA__) && defined(__POPCNT__)))
      if (simdMode == 2) {
        if (useFma) {
          detail::clashScanRangeAvx512<1>(grid, i0, i1, resStart.data(), T.residueIndex.data(),
                                          qPx.data(), qPy.data(), qPz.data(), qRad.data(), qAtom.data(),
                                          (uint8_t)AF2T_CYS_SG14, s, gOut, resHits);
        } else {
          detail::clashScanRangeAvx512<0>(grid, i0, i1, resStart.data(), T.residueIndex.data(),
                                          qPx.data(), qPy.data(), qPz.data(), qRad.data(), qAtom.data(),
                                          (uint8_t)AF2T_CYS_SG14, s, gOut, resHits);
        }
        didSimd = true;
      }
#endif
#if !defined(__CUDACC__) && (defined(__x86_64__) || defined(_M_X64)) && \
    (AF2LOSS_CLASH_SIMD_RUNTIME || defined(__AVX2__))
      if (!didSimd && simdMode == 1) {
#if AF2LOSS_CLASH_SIMD_RUNTIME || (defined(__AVX2__) && defined(__FMA__))
        if (useFma) {
          detail::clashScanRangeAvx2Fma(grid, i0, i1, resStart.data(), T.residueIndex.data(),
                                        qPx.data(), qPy.data(), qPz.data(), qRad.data(), qAtom.data(),
                                        (uint8_t)AF2T_CYS_SG14, s, gOut, resHits);
        } else
#endif
        {
          detail::clashScanRangeAvx2NoFma(grid, i0, i1, resStart.data(), T.residueIndex.data(),
                                          qPx.data(), qPy.data(), qPz.data(), qRad.data(), qAtom.data(),
                                          (uint8_t)AF2T_CYS_SG14, s, gOut, resHits);
        }
        didSimd = true;
      }
#endif
      if (!didSimd) {
        const double* gPx = grid.px.data();
        const double* gPy = grid.py.data();
        const double* gPz = grid.pz.data();
        const double* gRad = grid.rad.data();
        const double* gResIdx = grid.resIdx.data();
        const int32_t* gRes = grid.res.data();
        const uint8_t* gAtom = grid.atom.data();
        for (int i = i0; i < i1; ++i) {
          resHits.clear();
          const uint32_t aBeg = resStart[i], aEnd = resStart[i + 1];
          if (aBeg == aEnd) continue;
          const double ri = T.residueIndex[i];
          const double riNext = ri + 1.0;
          for (uint32_t ai = aBeg; ai < aEnd; ++ai) {
            const uint8_t paAtom = qAtom[ai];
            const bool paIsSg = (paAtom == AF2T_CYS_SG14);
            const bool paIsC = (paAtom == 2);
            const double pax = qPx[ai], pay = qPy[ai], paz = qPz[ai], par = qRad[ai];
            grid.forEachNeighborCell(pax, pay, paz, [&](uint32_t cBeg, uint32_t cEnd) {
              detail::clashScanSliceScalar(pax, pay, paz, par, ri, riNext, paAtom, paIsSg, paIsC,
                                           (uint8_t)AF2T_CYS_SG14, cBeg, cEnd, gPx, gPy, gPz, gRad, gResIdx, gRes,
                                           gAtom, resHits);
            });
          }
          if (!resHits.empty()) {
            if (resHits.size() > 1) {
              std::sort(resHits.begin(), resHits.end(),
                        [](const detail::ClashHit& u, const detail::ClashHit& v) { return u.sortKey < v.sortKey; });
            }
            for (const detail::ClashHit& hHit : resHits) {
              s += hHit.e;
              if (gOut) gOut->push_back({i, hHit.j, hHit.a, hHit.b, hHit.d});
            }
          }
        }
      }
      part[(size_t)w] = s;
      auto& wt = fusedWithinTerms[(size_t)w];
      wt.reserve((size_t)(i1 - i0) * 8);
      auto* wg = dx ? &fusedWithinGrads[(size_t)w] : nullptr;
      if (wg) wg->reserve((size_t)(i1 - i0) * 8);
      runWithinRange(i0, i1, false, nullptr, &wt, wg);
    });
    for (int w = 0; w < W; ++w) {
      for (double l : fusedWithinTerms[(size_t)w]) within += l;
    }
    withinDone = true;

    if (dx) {
      bool anyHits = false;
      for (int w = 0; w < W; ++w) {
        if (!chunkHits[(size_t)w].empty()) { anyHits = true; break; }
      }
      if (anyHits) {
        std::vector<double> chunkDx((size_t)L * 42, 0.0);
        std::vector<uint32_t> touchedStamp((size_t)L * 14, 0);
        std::vector<uint32_t> touchedAtoms;
        uint32_t touchGen = 0;
        auto touch = [&](uint32_t aid) -> double* {
          if (touchedStamp[aid] != touchGen) {
            touchedStamp[aid] = touchGen;
            touchedAtoms.push_back(aid);
          }
          return &chunkDx[(size_t)aid * 3];
        };
        for (int w = 0; w < W; ++w) {
          if (chunkHits[(size_t)w].empty()) continue;
          if (++touchGen == 0) { std::fill(touchedStamp.begin(), touchedStamp.end(), 0); touchGen = 1; }
          for (const detail::ClashGradHit& hHit : chunkHits[(size_t)w]) {
            const double g = -scale * clashScale / hHit.d;
            const double* p = P(hHit.i, hHit.a); const double* q = P(hHit.j, hHit.b);
            double* da = touch((uint32_t)hHit.i * 14u + (uint32_t)hHit.a);
            for (int k = 0; k < 3; ++k) da[k] += g * (p[k] - q[k]);
            double* db = touch((uint32_t)hHit.j * 14u + (uint32_t)hHit.b);
            for (int k = 0; k < 3; ++k) db[k] -= g * (p[k] - q[k]);
          }
          for (uint32_t aid : touchedAtoms) {
            double* src = &chunkDx[(size_t)aid * 3];
            double* dst = &dx[(size_t)aid * 3];
            dst[0] += src[0]; dst[1] += src[1]; dst[2] += src[2];
            src[0] = 0.0; src[1] = 0.0; src[2] = 0.0;
          }
          touchedAtoms.clear();
        }
      }
      if (W > 0) for (size_t k = 0; k < (size_t)L * 42; ++k) dx[k] += 0.0;
      for (int w = 0; w < W; ++w) {
        for (const detail::WithinGradHit& wg : fusedWithinGrads[(size_t)w]) {
          const double* xi = x + (size_t)wg.i * 42;
          const double* p = xi + (size_t)wg.a * 3;
          const double* q = xi + (size_t)wg.b * 3;
          double* da = dx + (size_t)wg.i * 42 + (size_t)wg.a * 3;
          double* db = dx + (size_t)wg.i * 42 + (size_t)wg.b * 3;
          const double g = wg.g;
          for (int k = 0; k < 3; ++k) {
            da[k] += g * (p[k] - q[k]);
            db[k] -= g * (p[k] - q[k]);
          }
        }
      }
    }
  } else {
    needZeroDxTouch = (dx != nullptr && W > 0);
  }
  double clash = 0;
  for (double v : part) clash += v;

  if (!withinDone) {
    runWithinRange(0, L, needZeroDxTouch, &within, nullptr, nullptr);
  }
  out.clash = 2 * clash; out.within = 2 * within;
  out.violation = out.bondCN + out.angleCACN + out.angleCNCA + (out.clash + out.within) / (1e-6 + numAtoms);
  return out.violation;
}
#endif  // !AF2LOSS_HOST_DECL_ONLY

// all_atom.find_optimal_renaming: 1 where the alternative naming is closer to the prediction (no gradient)
#if AF2LOSS_HOST_DECL_ONLY
std::vector<double> optimalRenaming(const Truth& T, const double* x);
#else
AF2LOSS_HOST_API std::vector<double> optimalRenaming(const Truth& T, const double* x) {
  const int L = T.L;
  if (L <= 0 || !x) return {};
  const size_t nL = (size_t)L;
  if (nL > std::numeric_limits<size_t>::max() / 42 ||
      T.ambiguous14.size() < nL * 14 || T.exists14.size() < nL * 14 ||
      T.pos14.size() < nL * 42 || T.altPos14.size() < nL * 42) {
    throw std::invalid_argument("optimalRenaming: Truth buffers shorter than required for T.L");
  }
  std::vector<double> alt(nL, 0);
  std::vector<int> amb;
  for (int i = 0; i < L; ++i)
    for (int a = 0; a < 14; ++a)
      if (T.ambiguous14[i * 14 + a] > 0 && T.exists14[i * 14 + a] > 0) { amb.push_back(i); break; }
  if (amb.empty()) return alt;

  size_t M = 0;
  bool sameAltGt = true;
  for (int j = 0; j < L; ++j)
    for (int b = 0; b < 14; ++b) {
      if (!(T.exists14[j * 14 + b] > 0 && T.ambiguous14[j * 14 + b] == 0)) continue;
      ++M;
      const size_t o = (size_t)j * 42 + (size_t)b * 3;
      if (sameAltGt && (!detail::bitEqD(T.pos14[o], T.altPos14[o]) ||
                        !detail::bitEqD(T.pos14[o + 1], T.altPos14[o + 1]) ||
                        !detail::bitEqD(T.pos14[o + 2], T.altPos14[o + 2]))) {
        sameAltGt = false;
      }
    }
  if (M == 0) return alt;

  std::vector<double> packed(M * (sameAltGt ? 6 : 9));
  double* ux = packed.data();
  double* uy = ux + M;
  double* uz = uy + M;
  double* gx = uz + M;
  double* gy = gx + M;
  double* gz = gy + M;
  double* ax = sameAltGt ? nullptr : (gz + M);
  double* ay = sameAltGt ? nullptr : (ax + M);
  double* az = sameAltGt ? nullptr : (ay + M);
  size_t idx = 0;
  for (int j = 0; j < L; ++j)
    for (int b = 0; b < 14; ++b) {
      if (!(T.exists14[j * 14 + b] > 0 && T.ambiguous14[j * 14 + b] == 0)) continue;
      const size_t o = (size_t)j * 42 + (size_t)b * 3;
      ux[idx] = x[o]; uy[idx] = x[o + 1]; uz[idx] = x[o + 2];
      gx[idx] = T.pos14[o]; gy[idx] = T.pos14[o + 1]; gz[idx] = T.pos14[o + 2];
      if (!sameAltGt) { ax[idx] = T.altPos14[o]; ay[idx] = T.altPos14[o + 1]; az[idx] = T.altPos14[o + 2]; }
      ++idx;
    }

  const int nAmb = (int)amb.size();
  const int P = detail::physicalThreads(nAmb);
  const int simdMode = detail::activeClashGridSimdMode();
  const bool useFma = detail::distSq3EpsUsesFma();
  const bool hasFma = detail::hwClashGridHasFma();
  detail::runTeam(P, [&](int tid) {
    const int u0 = (int)((long)nAmb * tid / P), u1 = (int)((long)nAmb * (tid + 1) / P);
    std::vector<double> cache(sameAltGt ? 2 * M : 0);
    double* dgCache = sameAltGt ? cache.data() : nullptr;
    double* daCache = sameAltGt ? (dgCache + M) : nullptr;
    for (int u = u0; u < u1; ++u) {
      const int i = amb[(size_t)u];
      int actA[14];
      int nA = 0;
      for (int a = 0; a < 14; ++a)
        if (T.ambiguous14[i * 14 + a] > 0 && T.exists14[i * 14 + a] > 0) actA[nA++] = a;
      double s = 0.0, sa = 0.0;
      bool prevCached = false;
      int prevA = -1;
      for (int q = 0; q < nA; ++q) {
        const int a = actA[q];
        const size_t oa = (size_t)i * 42 + (size_t)a * 3;
        auto isSwapOf = [&](int a1, int a2) {
          if (!sameAltGt) return false;
          const size_t o1 = (size_t)i * 42 + (size_t)a1 * 3;
          const size_t o2 = (size_t)i * 42 + (size_t)a2 * 3;
          return detail::bitEqD(T.pos14[o1], T.altPos14[o2]) &&
                 detail::bitEqD(T.pos14[o1 + 1], T.altPos14[o2 + 1]) &&
                 detail::bitEqD(T.pos14[o1 + 2], T.altPos14[o2 + 2]) &&
                 detail::bitEqD(T.altPos14[o1], T.pos14[o2]) &&
                 detail::bitEqD(T.altPos14[o1 + 1], T.pos14[o2 + 1]) &&
                 detail::bitEqD(T.altPos14[o1 + 2], T.pos14[o2 + 2]);
        };
        const bool useCache = prevCached && isSwapOf(a, prevA);
        const bool saveCache = !useCache && (q + 1 < nA) && isSwapOf(actA[q + 1], a);
        detail::renameAtomDispatch(simdMode, useFma, hasFma,
                                   x[oa], x[oa + 1], x[oa + 2],
                                   T.pos14[oa], T.pos14[oa + 1], T.pos14[oa + 2],
                                   T.altPos14[oa], T.altPos14[oa + 1], T.altPos14[oa + 2],
                                   M, ux, uy, uz, gx, gy, gz, ax, ay, az,
                                   useCache, saveCache, dgCache, daCache, s, sa);
        prevCached = saveCache;
        prevA = a;
      }
      alt[(size_t)i] = sa < s ? 1 : 0;
    }
  });
  return alt;
}
#endif  // !AF2LOSS_HOST_DECL_ONLY

// lddt.lddt, per residue, on CA
#if AF2LOSS_HOST_DECL_ONLY
std::vector<double> lddtCa(const Truth& T, const double* x14);
#else
AF2LOSS_HOST_API std::vector<double> lddtCa(const Truth& T, const double* x14) {
  const int L = T.L;
  if (L <= 0) return {};
  std::vector<double> out((size_t)L, 1.0);
  bool gridOk = (L >= 48);
  bool binaryMask = true;
  std::vector<double> aTx, aTy, aTz, aPx, aPy, aPz;
  std::vector<int32_t> aRes;
  double loX = 0.0, hiX = 0.0, loY = 0.0, hiY = 0.0, loZ = 0.0, hiZ = 0.0;
  if (gridOk) {
    aTx.reserve((size_t)L); aTy.reserve((size_t)L); aTz.reserve((size_t)L);
    aPx.reserve((size_t)L); aPy.reserve((size_t)L); aPz.reserve((size_t)L);
    aRes.reserve((size_t)L);
    for (int i = 0; i < L; ++i) {
      const double aMask = AF2T_ATOM37_MASK[clampAa(T.aatype[i]) * 37 + 1];
      const double mi = T.mask37[(size_t)i * 37 + 1];
      const double px0 = x14[(size_t)i * 42 + 3] * aMask;
      const double px1 = x14[(size_t)i * 42 + 4] * aMask;
      const double px2 = x14[(size_t)i * 42 + 5] * aMask;
      const double tx0 = T.pos37[(size_t)i * 111 + 3];
      const double tx1 = T.pos37[(size_t)i * 111 + 4];
      const double tx2 = T.pos37[(size_t)i * 111 + 5];
      if (!std::isfinite(mi) || mi < 0.0 ||
          !std::isfinite(px0) || !std::isfinite(px1) || !std::isfinite(px2) ||
          !std::isfinite(tx0) || !std::isfinite(tx1) || !std::isfinite(tx2) ||
          std::fabs(tx0) >= detail::CLASH_COORD_LIMIT ||
          std::fabs(tx1) >= detail::CLASH_COORD_LIMIT ||
          std::fabs(tx2) >= detail::CLASH_COORD_LIMIT) {
        gridOk = false;
        break;
      }
      if (!(mi == 0.0 || mi == 1.0)) binaryMask = false;
      if (mi > 0.0) {
        if (aTx.empty()) {
          loX = hiX = tx0; loY = hiY = tx1; loZ = hiZ = tx2;
        } else {
          if (tx0 < loX) loX = tx0;
          if (tx0 > hiX) hiX = tx0;
          if (tx1 < loY) loY = tx1;
          if (tx1 > hiY) hiY = tx1;
          if (tx2 < loZ) loZ = tx2;
          if (tx2 > hiZ) hiZ = tx2;
        }
        aTx.push_back(tx0); aTy.push_back(tx1); aTz.push_back(tx2);
        aPx.push_back(px0); aPy.push_back(px1); aPz.push_back(px2);
        aRes.push_back(i);
      }
    }
  }
  if (!gridOk) {
    std::vector<double> pCa((size_t)L * 3), tCa((size_t)L * 3), mCa((size_t)L);
    for (int i = 0; i < L; ++i) {
      const double aMask = AF2T_ATOM37_MASK[clampAa(T.aatype[i]) * 37 + 1];
      mCa[(size_t)i] = T.mask37[(size_t)i * 37 + 1];
      for (int k = 0; k < 3; ++k) {
        pCa[(size_t)i * 3 + k] = x14[(size_t)i * 42 + 3 + k] * aMask;
        tCa[(size_t)i * 3 + k] = T.pos37[(size_t)i * 111 + 3 + k];
      }
    }
    for (int i = 0; i < L; ++i) {
      double num = 0, den = 0;
      const double mi = mCa[(size_t)i];
      const double* pi = &pCa[(size_t)i * 3];
      const double* ti = &tCa[(size_t)i * 3];
      for (int j = 0; j < L; ++j) {
        if (j == i) continue;
        const double dt = dist(ti, &tCa[(size_t)j * 3], 1e-10);
        const double dp = dist(pi, &pCa[(size_t)j * 3], 1e-10);
        const double w = (dt < 15 ? 1 : 0) * mi * mCa[(size_t)j];
        const double l1 = std::fabs(dt - dp);
        num += w * 0.25 * ((l1 < 0.5) + (l1 < 1.0) + (l1 < 2.0) + (l1 < 4.0));
        den += w;
      }
      out[i] = (1e-10 + num) / (1e-10 + den);
    }
    return out;
  }

  const size_t nAct = aTx.size();
  if (nAct == 0) return out;

  // Symmetric voxel-pair path requires FE_TONEAREST (so (a - b)^2 == (b - a)^2 is bit-exact).
  const bool useSymPath = binaryMask && detail::isRoundNearest();
  detail::ClashSpatialGrid grid;
  grid.buildLddtSoa(aTx.data(), aTy.data(), aTz.data(), aPx.data(), aPy.data(), aPz.data(), aRes.data(),
                    nAct, 241.0 / 16.0, loX, hiX, loY, hiY, loZ, hiZ, useSymPath);

  const int simdMode = detail::activeClashGridSimdMode();
  const bool useFma = detail::distSq3EpsUsesFma() && detail::hwClashGridHasFma();

  if (useSymPath) {
    const size_t nVox = grid.voxels.size();
    std::vector<detail::VoxelPairTask> tasks;
    tasks.reserve(nVox * 14);
    uint64_t totalCost = 0;
    for (uint32_t bA = 0; bA < (uint32_t)nVox; ++bA) {
      const detail::GridVoxel& va = grid.voxels[bA];
      const uint64_t cA = (uint64_t)(va.end - va.start);
      if (cA > 1) {
        const uint64_t selfCost = cA * (cA - 1) / 2;
        tasks.push_back({bA, bA, selfCost});
        totalCost += selfCost;
      }
      if (grid.mode == detail::ClashGridMode::Dense3D) {
        const int64_t x0 = std::max<int64_t>(0, va.cx - 1), x1 = std::min<int64_t>(grid.nx - 1, va.cx + 1);
        const int64_t y0 = std::max<int64_t>(0, va.cy - 1), y1 = std::min<int64_t>(grid.ny - 1, va.cy + 1);
        const int64_t z0 = std::max<int64_t>(0, va.cz - 1), z1 = std::min<int64_t>(grid.nz - 1, va.cz + 1);
        for (int64_t ix = x0; ix <= x1; ++ix) {
          const int64_t xBase = ix * grid.ny;
          for (int64_t iy = y0; iy <= y1; ++iy) {
            const int64_t xyBase = (xBase + iy) * grid.nz;
            for (int64_t iz = z0; iz <= z1; ++iz) {
              const int32_t bB = grid.denseCellToVox[(size_t)(xyBase + iz)];
              if (bB <= (int32_t)bA) continue;
              const detail::GridVoxel& vb = grid.voxels[(size_t)bB];
              const double dx = va.maxX < vb.minX ? vb.minX - va.maxX : (vb.maxX < va.minX ? va.minX - vb.maxX : 0.0);
              const double dy = va.maxY < vb.minY ? vb.minY - va.maxY : (vb.maxY < va.minY ? va.minY - vb.maxY : 0.0);
              const double dz = va.maxZ < vb.minZ ? vb.minZ - va.maxZ : (vb.maxZ < va.minZ ? va.minZ - vb.maxZ : 0.0);
              if (dx * dx + dy * dy + dz * dz > 225.5) continue;
              const uint64_t cost = cA * (uint64_t)(vb.end - vb.start);
              tasks.push_back({bA, (uint32_t)bB, cost});
              totalCost += cost;
            }
          }
        }
      } else {
        for (int64_t dx = -1; dx <= 1; ++dx)
          for (int64_t dy = -1; dy <= 1; ++dy)
            for (int64_t dz = -1; dz <= 1; ++dz) {
              if (dx == 0 && dy == 0 && dz == 0) continue;
              const int32_t bB = grid.lookupHashCell(va.cx + dx, va.cy + dy, va.cz + dz);
              if (bB <= (int32_t)bA) continue;
              const detail::GridVoxel& vb = grid.voxels[(size_t)bB];
              const double ex = va.maxX < vb.minX ? vb.minX - va.maxX : (vb.maxX < va.minX ? va.minX - vb.maxX : 0.0);
              const double ey = va.maxY < vb.minY ? vb.minY - va.maxY : (vb.maxY < va.minY ? va.minY - vb.maxY : 0.0);
              const double ez = va.maxZ < vb.minZ ? vb.minZ - va.maxZ : (vb.maxZ < va.minZ ? va.minZ - vb.maxZ : 0.0);
              if (ex * ex + ey * ey + ez * ez > 225.5) continue;
              const uint64_t cost = cA * (uint64_t)(vb.end - vb.start);
              tasks.push_back({bA, (uint32_t)bB, cost});
              totalCost += cost;
            }
      }
    }

    const size_t nPad = nAct + detail::ClashSpatialGrid::SOA_PAD;
    const size_t nTasks = tasks.size();
    const int P = detail::physicalThreads(
        totalCost < 320000 ? 1 : (int)std::min<uint64_t>(nTasks, (uint64_t)L));
    auto runSymSlice = [&](size_t tid, size_t stride, uint32_t* q4W, uint32_t* cntW) {
#if !defined(__CUDACC__) && (defined(__x86_64__) || defined(_M_X64)) && \
    (AF2LOSS_CLASH_SIMD_RUNTIME || (defined(__AVX512F__) && defined(__AVX2__) && defined(__FMA__) && defined(__POPCNT__)))
      if (simdMode == 2) {
        if (useFma) {
          detail::lddtSymWorkerAvx512<1>(grid.voxels.data(), tasks.data(), tid, stride, nTasks,
                                         grid.px.data(), grid.py.data(), grid.pz.data(),
                                         grid.qx.data(), grid.qy.data(), grid.qz.data(), q4W, cntW);
        } else {
          detail::lddtSymWorkerAvx512<0>(grid.voxels.data(), tasks.data(), tid, stride, nTasks,
                                         grid.px.data(), grid.py.data(), grid.pz.data(),
                                         grid.qx.data(), grid.qy.data(), grid.qz.data(), q4W, cntW);
        }
        return;
      }
#endif
#if !defined(__CUDACC__) && (defined(__x86_64__) || defined(_M_X64)) && \
    (AF2LOSS_CLASH_SIMD_RUNTIME || defined(__AVX2__))
      if (simdMode == 1) {
#if AF2LOSS_CLASH_SIMD_RUNTIME || (defined(__AVX2__) && defined(__FMA__))
        if (useFma) {
          detail::lddtSymWorkerAvx2Fma(grid.voxels.data(), tasks.data(), tid, stride, nTasks,
                                       grid.px.data(), grid.py.data(), grid.pz.data(),
                                       grid.qx.data(), grid.qy.data(), grid.qz.data(), q4W, cntW);
        } else
#endif
        {
          detail::lddtSymWorkerAvx2NoFma(grid.voxels.data(), tasks.data(), tid, stride, nTasks,
                                         grid.px.data(), grid.py.data(), grid.pz.data(),
                                         grid.qx.data(), grid.qy.data(), grid.qz.data(), q4W, cntW);
        }
        return;
      }
#endif
      detail::lddtSymWorkerScalar(grid.voxels.data(), tasks.data(), tid, stride, nTasks,
                                  grid.px.data(), grid.py.data(), grid.pz.data(),
                                  grid.qx.data(), grid.qy.data(), grid.qz.data(), q4W, cntW);
    };

    if (P <= 1) {
      std::vector<uint32_t> q4(nPad, 0), cnt(nPad, 0);
      runSymSlice(0, 1, q4.data(), cnt.data());
      for (size_t p = 0; p < nAct; ++p) {
        out[(size_t)grid.res[p]] = (1e-10 + 0.25 * (double)q4[p]) / (1e-10 + (double)cnt[p]);
      }
    } else {
      std::sort(tasks.begin(), tasks.end(),
                [](const detail::VoxelPairTask& u, const detail::VoxelPairTask& v) { return u.cost > v.cost; });
      std::vector<uint32_t> q4All((size_t)P * nPad, 0), cntAll((size_t)P * nPad, 0);
      detail::runTeam(P, [&](int tid) {
        runSymSlice((size_t)tid, (size_t)P,
                    q4All.data() + (size_t)tid * nPad, cntAll.data() + (size_t)tid * nPad);
      });
      for (size_t p = 0; p < nAct; ++p) {
        uint64_t q4 = 0, cnt = 0;
        for (int t = 0; t < P; ++t) {
          q4 += q4All[(size_t)t * nPad + p];
          cnt += cntAll[(size_t)t * nPad + p];
        }
        out[(size_t)grid.res[p]] = (1e-10 + 0.25 * (double)q4) / (1e-10 + (double)cnt);
      }
    }
    return out;
  }

  std::vector<double> pCa((size_t)L * 3), tCa((size_t)L * 3), mCa((size_t)L);
  for (int i = 0; i < L; ++i) {
    const double aMask = AF2T_ATOM37_MASK[clampAa(T.aatype[i]) * 37 + 1];
    mCa[(size_t)i] = T.mask37[(size_t)i * 37 + 1];
    for (int k = 0; k < 3; ++k) {
      pCa[(size_t)i * 3 + k] = x14[(size_t)i * 42 + 3 + k] * aMask;
      tCa[(size_t)i * 3 + k] = T.pos37[(size_t)i * 111 + 3 + k];
    }
  }

  const int P = detail::physicalThreads(L >= 256 ? std::max<int>(1, L / 128) : 1);
  detail::runTeam(P, [&](int tid) {
    const int i0 = (int)((long)L * tid / P), i1 = (int)((long)L * (tid + 1) / P);
    std::vector<std::pair<int, double>> hits;
    const double* gTx = grid.px.data();
    const double* gTy = grid.py.data();
    const double* gTz = grid.pz.data();
    const double* gPx = grid.qx.data();
    const double* gPy = grid.qy.data();
    const double* gPz = grid.qz.data();
    const int32_t* gRes = grid.res.data();
    for (int i = i0; i < i1; ++i) {
      const double mi = mCa[(size_t)i];
      if (mi == 0.0) {
        out[(size_t)i] = 1.0;
        continue;
      }
      const double* pi = &pCa[(size_t)i * 3];
      const double* ti = &tCa[(size_t)i * 3];
      if (binaryMask) {
        uint64_t q4 = 0, cnt = 0;
        bool didSimd = false;
#if !defined(__CUDACC__) && (defined(__x86_64__) || defined(_M_X64)) && \
    (AF2LOSS_CLASH_SIMD_RUNTIME || (defined(__AVX512F__) && defined(__AVX2__) && defined(__FMA__) && defined(__POPCNT__)))
        if (simdMode == 2) {
          if (useFma) {
            detail::lddtDirResidueAvx512<1>(grid, i, ti[0], ti[1], ti[2], pi[0], pi[1], pi[2], q4, cnt);
          } else {
            detail::lddtDirResidueAvx512<0>(grid, i, ti[0], ti[1], ti[2], pi[0], pi[1], pi[2], q4, cnt);
          }
          didSimd = true;
        }
#endif
#if !defined(__CUDACC__) && (defined(__x86_64__) || defined(_M_X64)) && \
    (AF2LOSS_CLASH_SIMD_RUNTIME || defined(__AVX2__))
        if (!didSimd && simdMode == 1) {
#if AF2LOSS_CLASH_SIMD_RUNTIME || (defined(__AVX2__) && defined(__FMA__))
          if (useFma) {
            detail::lddtDirResidueAvx2Fma(grid, i, ti[0], ti[1], ti[2], pi[0], pi[1], pi[2], q4, cnt);
          } else
#endif
          {
            detail::lddtDirResidueAvx2NoFma(grid, i, ti[0], ti[1], ti[2], pi[0], pi[1], pi[2], q4, cnt);
          }
          didSimd = true;
        }
#endif
        if (!didSimd) {
          const double ti0 = ti[0], ti1 = ti[1], ti2 = ti[2];
          const double pi0 = pi[0], pi1 = pi[1], pi2 = pi[2];
          grid.forEachNeighborCell(ti0, ti1, ti2, [&](uint32_t cBeg, uint32_t cEnd) {
            for (uint32_t ci = cBeg; ci < cEnd; ++ci) {
              if (gRes[ci] == i) continue;
              const double d0 = ti0 - gTx[ci], d1 = ti1 - gTy[ci], d2 = ti2 - gTz[ci];
              double st = 1e-10; st += d0 * d0; st += d1 * d1; st += d2 * d2;
              if (st >= 225.01) continue;
              const double dt = detail::sqrtNonNeg(st);
              if (!(dt < 15.0)) continue;
              const double e0 = pi0 - gPx[ci], e1 = pi1 - gPy[ci], e2 = pi2 - gPz[ci];
              double sp = 1e-10; sp += e0 * e0; sp += e1 * e1; sp += e2 * e2;
              const double dp = detail::sqrtNonNeg(sp);
              const double l1 = std::fabs(dt - dp);
              q4 += (uint64_t)((l1 < 0.5) + (l1 < 1.0) + (l1 < 2.0) + (l1 < 4.0));
              ++cnt;
            }
          });
        }
        out[(size_t)i] = (1e-10 + 0.25 * (double)q4) / (1e-10 + (double)cnt);
      } else {
        hits.clear();
        grid.forEachNeighborCell(ti[0], ti[1], ti[2], [&](uint32_t cBeg, uint32_t cEnd) {
          for (uint32_t ci = cBeg; ci < cEnd; ++ci) {
            if (gRes[ci] == i) continue;
            const double d0 = ti[0] - gTx[ci], d1 = ti[1] - gTy[ci], d2 = ti[2] - gTz[ci];
            double st = 1e-10; st += d0 * d0; st += d1 * d1; st += d2 * d2;
            if (st >= 225.01) continue;
            const double dt = detail::sqrtNonNeg(st);
            if (dt < 15.0) hits.push_back({gRes[ci], dt});
          }
        });
        std::sort(hits.begin(), hits.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        double num = 0.0, den = 0.0;
        for (const auto& [j, dt] : hits) {
          const double dp = dist(pi, &pCa[(size_t)j * 3], 1e-10);
          const double w = mi * mCa[(size_t)j];
          const double l1 = std::fabs(dt - dp);
          num += w * 0.25 * ((l1 < 0.5) + (l1 < 1.0) + (l1 < 2.0) + (l1 < 4.0));
          den += w;
        }
        out[(size_t)i] = (1e-10 + num) / (1e-10 + den);
      }
    }
  });
  return out;
}
#endif  // !AF2LOSS_HOST_DECL_ONLY

// --------------------------------------------------------------------------------------------------- the whole loss
#if AF2LOSS_HOST_DECL_ONLY
Terms af2Loss(const Truth& T, const Pred& P, const Weights& W, Grads& G);
#else
AF2LOSS_HOST_API Terms af2Loss(const Truth& T, const Pred& P, const Weights& W, Grads& G) {
  const int L = T.L, NL = P.layers;
  const size_t nLayers = NL > 0 ? (size_t)NL : 0;
  Terms out;
  if (L <= 0) {
    G = Grads{};
    return out;
  }
  auto zeros = [](std::vector<double>& v, size_t n) { v.assign(n, 0); };
  zeros(G.traj, nLayers * L * 12); zeros(G.scFrames, (size_t)L * 96); zeros(G.pos14, (size_t)L * 42);
  zeros(G.angles, nLayers * L * 14); zeros(G.unnormAngles, nLayers * L * 14);
  // the structure module: backbone FAPE over every iteration (clamped or not, by the example), averaged
  std::vector<double> bbMask(L), gtBb((size_t)L * 12);
  for (int i = 0; i < L; ++i) { bbMask[i] = T.frameExists[i * 8]; std::copy(&T.gtFrames[(size_t)i * 96], &T.gtFrames[(size_t)i * 96] + 12, &gtBb[(size_t)i * 12]); }
  std::vector<double> gtT((size_t)L * 3);
  for (int i = 0; i < L; ++i) for (int c = 0; c < 3; ++c) gtT[i * 3 + c] = gtBb[(size_t)i * 12 + 9 + c];
  if (NL > 0 && L > 0) {
    const double wBb = W.structure * (1 - W.sidechainFrac) / NL;
    const double u = T.useClampedFape;
    const bool doClamped = (u != 0), doUnclamped = (u != 1), doBoth = (doClamped && doUnclamped);
    double sf = 0;
    std::vector<int> live;
    live.reserve((size_t)L);
    for (int i = 0; i < L; ++i) {
      sf += bbMask[i];
      if (bbMask[i] != 0) live.push_back(i);
    }
    const double Z = 1e-4 + sf * sf;
    const size_t M = live.size();
    std::vector<double> packedGt(M * 4), packedPred((size_t)NL * M * 3);
    double* tx = packedGt.data();
    double* ty = tx + M;
    double* tz = ty + M;
    double* pmp = tz + M;
    for (size_t k = 0; k < M; ++k) {
      const int p = live[k];
      tx[k] = gtT[(size_t)p * 3]; ty[k] = gtT[(size_t)p * 3 + 1]; tz[k] = gtT[(size_t)p * 3 + 2];
      pmp[k] = bbMask[p];
    }
    for (int l = 0; l < NL; ++l) {
      const double* F = P.traj + (size_t)l * L * 12;
      double* px = packedPred.data() + (size_t)l * M * 3;
      double* py = px + M;
      double* pz = py + M;
      for (size_t k = 0; k < M; ++k) {
        const double* tr = F + (size_t)live[k] * 12 + 9;
        px[k] = tr[0]; py[k] = tr[1]; pz[k] = tr[2];
      }
    }
    const int NW = workers(L);
    std::vector<double> part1(doClamped ? (size_t)NL * NW : 0, 0.0);
    std::vector<double> part2(doUnclamped ? (size_t)NL * NW : 0, 0.0);
    std::vector<double> dXp1(doClamped ? (size_t)NL * NW * M * 3 : 0, 0.0);
    std::vector<double> dXp2(doUnclamped ? (size_t)NL * NW * M * 3 : 0, 0.0);
    const int simdMode = detail::activeClashGridSimdMode();
    const bool usesFma = detail::fapeUsesFma();
    parallelLogical(L, [&](int f0, int f1, int w) {
      for (int l = 0; l < NL; ++l) {
        const double* F = P.traj + (size_t)l * L * 12;
        double* dF = &G.traj[(size_t)l * L * 12];
        const double* px = packedPred.data() + (size_t)l * M * 3;
        const double* py = px + M;
        const double* pz = py + M;
        if (doBoth) {
          double s1 = 0.0, s2 = 0.0;
          double* wx1 = dXp1.data() + ((size_t)l * NW + w) * M * 3;
          double* wy1 = wx1 + M;
          double* wz1 = wy1 + M;
          double* wx2 = dXp2.data() + ((size_t)l * NW + w) * M * 3;
          double* wy2 = wx2 + M;
          double* wz2 = wy2 + M;
          for (int f = f0; f < f1; ++f) {
            if (bbMask[f] == 0) continue;
            double dR1[12] = {0}, dR2[12] = {0};
            detail::fapeDualRowDispatch(simdMode, usesFma,
                                        F + (size_t)f * 12, &gtBb[(size_t)f * 12], bbMask[f], M, px, py, pz, tx, ty, tz,
                                        pmp, W.fapeScale, W.fapeClamp, wBb * u, wBb * (1 - u), Z, 1e-4,
                                        s1, s2, dR1, dR2, wx1, wy1, wz1, wx2, wy2, wz2);
            for (int k = 0; k < 12; ++k) dF[(size_t)f * 12 + k] += dR1[k];
            for (int k = 0; k < 12; ++k) dF[(size_t)f * 12 + k] += dR2[k];
          }
          part1[(size_t)l * NW + w] = s1;
          part2[(size_t)l * NW + w] = s2;
        } else {
          const double clVal = doClamped ? W.fapeClamp : 0.0;
          const double scVal = doClamped ? (wBb * u) : (wBb * (1 - u));
          double* wx = (doClamped ? dXp1 : dXp2).data() + ((size_t)l * NW + w) * M * 3;
          double* wy = wx + M;
          double* wz = wy + M;
          double s = 0.0;
          for (int f = f0; f < f1; ++f) {
            if (bbMask[f] == 0) continue;
            double dR[12] = {0};
            detail::fapeRowDispatch(simdMode, usesFma,
                                    F + (size_t)f * 12, &gtBb[(size_t)f * 12], bbMask[f], M, px, py, pz, tx, ty, tz,
                                    pmp, W.fapeScale, clVal, scVal, Z, 1e-4, true, s, dR, wx, wy, wz);
            for (int k = 0; k < 12; ++k) dF[(size_t)f * 12 + k] += dR[k];
          }
          (doClamped ? part1 : part2)[(size_t)l * NW + w] = s;
        }
      }
    });
    std::vector<double> dX((size_t)L * 3, 0.0);
    for (int l = 0; l < NL; ++l) {
      std::fill(dX.begin(), dX.end(), 0.0);
      double v = 0.0;
      if (doClamped) {
        double s = 0.0;
        for (int w = 0; w < NW; ++w) s += part1[(size_t)l * NW + w];
        v += u * (s / Z);
        for (int w = 0; w < NW; ++w) {
          const double* wx = dXp1.data() + ((size_t)l * NW + w) * M * 3;
          const double* wy = wx + M;
          const double* wz = wy + M;
          for (size_t k = 0; k < M; ++k) {
            const size_t p3 = (size_t)live[k] * 3;
            dX[p3] += wx[k]; dX[p3 + 1] += wy[k]; dX[p3 + 2] += wz[k];
          }
        }
      }
      if (doUnclamped) {
        double s = 0.0;
        for (int w = 0; w < NW; ++w) s += part2[(size_t)l * NW + w];
        v += (1 - u) * (s / Z);
        for (int w = 0; w < NW; ++w) {
          const double* wx = dXp2.data() + ((size_t)l * NW + w) * M * 3;
          const double* wy = wx + M;
          const double* wz = wy + M;
          for (size_t k = 0; k < M; ++k) {
            const size_t p3 = (size_t)live[k] * 3;
            dX[p3] += wx[k]; dX[p3 + 1] += wy[k]; dX[p3 + 2] += wz[k];
          }
        }
      }
      double* dF = &G.traj[(size_t)l * L * 12];
      for (int i = 0; i < L; ++i) for (int c = 0; c < 3; ++c) dF[(size_t)i * 12 + 9 + c] += dX[i * 3 + c];
      out.bbFape += v / NL;
      if (l == NL - 1) out.bbFapeLast = v;
    }
  }
  // the side chains: all-atom FAPE on the last iteration against the renamed truth
  out.altNamingIsBetter = optimalRenaming(T, P.pos14);
  {
    std::vector<double> gtF((size_t)L * 96), gtX((size_t)L * 42), gtM((size_t)L * 14);
    for (int i = 0; i < L; ++i) {
      const bool alt = out.altNamingIsBetter[i] > 0.5;
      const double* srcF = alt ? &T.altFrames[(size_t)i * 96] : &T.gtFrames[(size_t)i * 96];
      const double* srcX = alt ? &T.altPos14[(size_t)i * 42] : &T.pos14[(size_t)i * 42];
      const double* srcM = alt ? &T.altExists14[i * 14] : &T.exists14[i * 14];
      std::copy(srcF, srcF + 96, &gtF[(size_t)i * 96]);
      std::copy(srcX, srcX + 42, &gtX[(size_t)i * 42]);
      std::copy(srcM, srcM + 14, &gtM[(size_t)i * 14]);
    }
    out.scFape = fape(L * 8, P.scFrames, gtF.data(), T.frameExists.data(), L * 14, P.pos14, gtX.data(), gtM.data(),
                      W.scScale, W.scClamp, W.structure * W.sidechainFrac, G.scFrames.data(), G.pos14.data());
  }
  // supervised chi and the angle norm, every iteration
  if (NL > 0) {
    double chiDen = 0, seqDen = 0;
    for (int i = 0; i < L; ++i) { for (int c = 0; c < 4; ++c) chiDen += T.chiMask[i * 4 + c]; seqDen += T.seqMask[i]; }
    chiDen = chiDen * NL + 1e-10; seqDen = seqDen * NL * 7 + 1e-10;
    double chi = 0, nrm = 0;
    for (int l = 0; l < NL; ++l)
      for (int i = 0; i < L; ++i) {
        const int a = clampAa(T.aatype[i]);
        for (int c = 0; c < 4; ++c) {
          const double m = T.chiMask[i * 4 + c];
          if (m == 0) continue;
          const size_t o = ((size_t)l * L + i) * 14 + (3 + c) * 2;
          const double* p = P.angles + o;
          const double ts = T.chi[(size_t)i * 8 + c * 2], tc = T.chi[(size_t)i * 8 + c * 2 + 1];
          const double sh = 1 - 2 * AF2T_CHI_PI_PERIODIC[a * 4 + c];
          const double e1 = (ts - p[0]) * (ts - p[0]) + (tc - p[1]) * (tc - p[1]);
          const double e2 = (sh * ts - p[0]) * (sh * ts - p[0]) + (sh * tc - p[1]) * (sh * tc - p[1]);
          const double f = e1 <= e2 ? 1 : sh;
          chi += m * std::min(e1, e2);
          const double g = W.structure * W.chi * m / chiDen * 2;
          G.angles[o] += g * (p[0] - f * ts); G.angles[o + 1] += g * (p[1] - f * tc);
        }
        for (int k = 0; k < 7; ++k) {
          const size_t o = ((size_t)l * L + i) * 14 + k * 2;
          const double* u = P.unnormAngles + o;
          const double n = detail::sqrtNonNeg(u[0] * u[0] + u[1] * u[1] + 1e-6);
          nrm += T.seqMask[i] * std::fabs(n - 1);
          const double g = W.structure * W.angleNorm * T.seqMask[i] / seqDen * (n > 1 ? 1 : n < 1 ? -1 : 0) / n;
          G.unnormAngles[o] += g * u[0]; G.unnormAngles[o + 1] += g * u[1];
        }
      }
    out.chi = chi / chiDen; out.angleNorm = nrm / seqDen;
  }
  if (W.violation != 0) violationLoss(T, P.pos14, W.structure * W.violation, G.pos14.data(), out);
  else violationLoss(T, P.pos14, 0, nullptr, out);
  out.structure = (1 - W.sidechainFrac) * out.bbFape + W.sidechainFrac * out.scFape + W.chi * out.chi +
                  W.angleNorm * out.angleNorm + W.violation * out.violation;
  out.total = W.structure * out.structure;
  // Clear missing heads on reuse. Resolution-filtered heads keep their full gradient shape.
  // the distogram: the pseudo-beta's distance in 64 bins (63 breaks from 2.3125 to 21.6875 A)
  if (!P.distogram || L <= 0) {
    G.distogram.clear();
  } else {
    static const detail::DistogramBreaks63 dgBreaks;
    G.distogram.resize((size_t)L * L * 64);
    double den = 1e-6;
    bool finiteMask = true;
    for (int i = 0; i < L; ++i) finiteMask &= std::isfinite(T.pseudoBetaMask[i]);
    for (int i = 0; i < L; ++i) {
      const double mi = T.pseudoBetaMask[i];
      if (finiteMask && mi == 0.0) continue;
      for (int j = 0; j < L; ++j) den += mi * T.pseudoBetaMask[j];
    }
    std::vector<double> cellLoss((size_t)L * L);
    const int Pth = detail::physicalThreads(L >= 16 ? L : 1);
    detail::runTeam(Pth, [&](int tid) {
      const int i0 = (int)((long)L * tid / Pth), i1 = (int)((long)L * (tid + 1) / Pth);
      for (int i = i0; i < i1; ++i) {
        const double mi = T.pseudoBetaMask[i];
        if (finiteMask && mi == 0) {
          std::fill_n(&G.distogram[(size_t)i * L * 64], (size_t)L * 64, 0.0);
          continue;
        }
        const double p0 = T.pseudoBeta[i * 3], p1 = T.pseudoBeta[i * 3 + 1], p2 = T.pseudoBeta[i * 3 + 2];
        for (int j = 0; j < L; ++j) {
          const double m = mi * T.pseudoBetaMask[j];
          const size_t ij = (size_t)i * L + j;
          const size_t o = ij * 64;
          if (m == 0) {
            std::fill_n(&G.distogram[o], 64, 0.0);
            continue;
          }
          const double d0 = p0 - T.pseudoBeta[j * 3];
          const double d1 = p1 - T.pseudoBeta[j * 3 + 1];
          const double d2 = p2 - T.pseudoBeta[j * 3 + 2];
          double dist2 = 0; dist2 += d0 * d0; dist2 += d1 * d1; dist2 += d2 * d2;
          cellLoss[ij] = m * detail::softmaxXentCore<true>(P.distogram + o, 64, dgBreaks.bin(dist2),
                                                           W.distogram * m / den, &G.distogram[o]);
        }
      }
    });
    double s = 0;
    for (int i = 0; i < L; ++i) {
      const double mi = T.pseudoBetaMask[i];
      if (finiteMask && mi == 0) continue;
      for (int j = 0; j < L; ++j) {
        if (mi * T.pseudoBetaMask[j] == 0) continue;
        s += cellLoss[(size_t)i * L + j];
      }
    }
    out.distogram = s / den; out.total += W.distogram * out.distogram;
  }
  // the masked MSA: 23 classes, on the BERT-masked positions
  const size_t R = (P.maskedMsa && L > 0 && P.msaRows > 0) ? (size_t)P.msaRows * L : 0;
  if (R == 0) {
    G.maskedMsa.clear();
  } else {
    G.maskedMsa.resize(R * 23);
    double den = 1e-8;
    for (size_t r = 0; r < R; ++r) den += P.bertMask[r];
    if (R < 256) {
      double s = 0;
      for (size_t r = 0; r < R; ++r) {
        const double m = P.bertMask[r];
        if (m == 0) { std::fill_n(&G.maskedMsa[r * 23], 23, 0.0); continue; }
        s += m * detail::softmaxXentCore<true>(P.maskedMsa + r * 23, 23, P.trueMsa[r], W.maskedMsa * m / den,
                                               &G.maskedMsa[r * 23]);
      }
      out.maskedMsa = s / den; out.total += W.maskedMsa * out.maskedMsa;
    } else {
      std::vector<double> rowLoss(R);
      const int Pth = detail::physicalThreads((int)std::min<size_t>(R, 32));
      detail::runTeam(Pth, [&](int tid) {
        const size_t r0 = R * (size_t)tid / (size_t)Pth, r1 = R * (size_t)(tid + 1) / (size_t)Pth;
        for (size_t r = r0; r < r1; ++r) {
          const double m = P.bertMask[r];
          if (m == 0) { std::fill_n(&G.maskedMsa[r * 23], 23, 0.0); continue; }
          rowLoss[r] = m * detail::softmaxXentCore<true>(P.maskedMsa + r * 23, 23, P.trueMsa[r], W.maskedMsa * m / den,
                                                         &G.maskedMsa[r * 23]);
        }
      });
      double s = 0;
      for (size_t r = 0; r < R; ++r) if (P.bertMask[r] != 0) s += rowLoss[r];
      out.maskedMsa = s / den; out.total += W.maskedMsa * out.maskedMsa;
    }
  }
  const bool resOk = resolutionOk(T, W);
  // pLDDT: the per-residue CA lDDT of the final structure (no gradient), in 50 bins
  out.lddtCa = lddtCa(T, P.pos14);
  if (!P.plddt || L <= 0) {
    G.plddt.clear();
  } else if (!resOk) {
    zeros(G.plddt, (size_t)L * 50);
  } else {
    G.plddt.resize((size_t)L * 50);
    double den = 1e-8, s = 0;
    for (int i = 0; i < L; ++i) den += T.mask37[(size_t)i * 37 + 1];
    for (int i = 0; i < L; ++i) {
      const double m = T.mask37[(size_t)i * 37 + 1];
      if (m == 0) { std::fill_n(&G.plddt[(size_t)i * 50], 50, 0.0); continue; }
      const double scaled = out.lddtCa[i] * 50.0;
      const int bin = !(scaled >= 0.0) ? 0 : (scaled >= 49.0 ? 49 : (int)std::floor(scaled));
      s += m * detail::softmaxXentCore<true>(P.plddt + (size_t)i * 50, 50, bin, W.plddt * m / den,
                                             &G.plddt[(size_t)i * 50]);
    }
    out.plddt = s / den; out.total += W.plddt * out.plddt;
  }
  // experimentally resolved: per atom37 slot the residue type has, a sigmoid cross-entropy against the truth's mask
  if (!P.resolved || L <= 0) {
    G.resolved.clear();
  } else if (!resOk) {
    zeros(G.resolved, (size_t)L * 37);
  } else {
    G.resolved.resize((size_t)L * 37);
    double den = 1e-8, s = 0;
    for (int k = 0; k < L * 37; ++k) den += T.atomExists37[k];
    for (int k = 0; k < L * 37; ++k) {
      const double e = T.atomExists37[k];
      if (e == 0) { G.resolved[k] = 0.0; continue; }
      const double z = P.resolved[k], y = T.mask37[k];
      // Evaluate the smaller sigmoid directly to retain the gradient at large margins.
      const double t = std::exp(-std::fabs(z)), tail = t / (1 + t);
      s += e * (std::log1p(t) + (z >= 0 ? (1 - y) * z : -y * z));
      G.resolved[k] = 0.0 + W.resolved * e / den * (z >= 0 ? (1 - y) - tail : tail - y);
    }
    out.resolved = s / den; out.total += W.resolved * out.resolved;
  }
  // PAE: the final backbone's aligned error (no gradient), in 64 bins (63 breaks from 0 to 31 A)
  if (!P.pae || NL <= 0 || L <= 0) {
    G.pae.clear();
  } else if (!resOk) {
    zeros(G.pae, (size_t)L * L * 64);
  } else {
    static const detail::PaeBreaks63 paeBreaks;
    G.pae.resize((size_t)L * L * 64);
    const double* F = P.traj + (size_t)(NL - 1) * L * 12;
    std::vector<double> paeSoa((size_t)L * 6);
    double* paePx = paeSoa.data();
    double* paePy = paePx + L;
    double* paePz = paePy + L;
    double* paeGx = paePz + L;
    double* paeGy = paeGx + L;
    double* paeGz = paeGy + L;
    for (int j = 0; j < L; ++j) {
      paePx[j] = F[(size_t)j * 12 + 9];
      paePy[j] = F[(size_t)j * 12 + 10];
      paePz[j] = F[(size_t)j * 12 + 11];
      paeGx[j] = gtT[(size_t)j * 3];
      paeGy[j] = gtT[(size_t)j * 3 + 1];
      paeGz[j] = gtT[(size_t)j * 3 + 2];
    }
    double den = 1e-8;
    bool finiteMask = true;
    for (int i = 0; i < L; ++i) finiteMask &= std::isfinite(bbMask[i]);
    for (int i = 0; i < L; ++i) {
      const double mi = bbMask[i];
      if (finiteMask && mi == 0.0) continue;
      for (int j = 0; j < L; ++j) den += mi * bbMask[j];
    }
    std::vector<double> cellLoss((size_t)L * L);
    const int Pth = detail::physicalThreads(L >= 16 ? L : 1);
    const int paeSimd = detail::activeClashGridSimdMode();
    const bool paeUsesFma = detail::fapeUsesFma();
    detail::runTeam(Pth, [&](int tid) {
      const int i0 = (int)((long)L * tid / Pth), i1 = (int)((long)L * (tid + 1) / Pth);
      std::vector<double> e2Row((size_t)L);
      for (int i = i0; i < i1; ++i) {
        const double mi = bbMask[i];
        if (finiteMask && mi == 0) {
          std::fill_n(&G.pae[(size_t)i * L * 64], (size_t)L * 64, 0.0);
          continue;
        }
        const double* ri = F + (size_t)i * 12;
        const double* ti = &gtBb[(size_t)i * 12];
        detail::paeE2RowDispatch(paeSimd, paeUsesFma, ri, ti, (size_t)L,
                                 paePx, paePy, paePz, paeGx, paeGy, paeGz, e2Row.data());
        for (int j = 0; j < L; ++j) {
          const double m = mi * bbMask[j];
          const size_t ij = (size_t)i * L + j;
          const size_t o = ij * 64;
          if (m == 0) {
            std::fill_n(&G.pae[o], 64, 0.0);
            continue;
          }
          cellLoss[ij] = m * detail::softmaxXentCore<true>(P.pae + o, 64, paeBreaks.bin(e2Row[(size_t)j]),
                                                           W.pae * m / den, &G.pae[o]);
        }
      }
    });
    double s = 0;
    for (int i = 0; i < L; ++i) {
      const double mi = bbMask[i];
      if (finiteMask && mi == 0) continue;
      for (int j = 0; j < L; ++j) {
        if (mi * bbMask[j] == 0) continue;
        s += cellLoss[(size_t)i * L + j];
      }
    }
    out.pae = s / den; out.total += W.pae * out.pae;
  }
  return out;
}
#endif  // !AF2LOSS_HOST_DECL_ONLY

#undef AF2LOSS_FAPE_AVX512_AVAIL
#undef AF2LOSS_FAPE_AVX2_AVAIL
#undef AF2LOSS_HOST_DECL_ONLY
#undef AF2LOSS_HOST_API

}  // namespace af2loss
}  // namespace grad
