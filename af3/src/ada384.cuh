// OpenDDE C=384 on Ada or opt-in SM12 (--approx), using Bryan Briney's kernels (#676). Four launches make five BF16 pair updates.
// colOutTrans updates the pair for both the column projection and the transition. That gives five logical reads and five writes
// per element across the block. Without a triangle handoff, triIn adds one read. The triangle product accumulates in FP32.
// triIn > product > triOutIn > product > triOutRowIn > attn > rowOutColIn > attn > colOutTrans
// fl90::pvOverflowed triggers a retry on FP16 overflow. Allocation failure remains fatal after admission.
#pragma once
#include "ada384.h"
#if LF_ADA384 && defined(LF_AF3_MAIN_TU) && !LF_PAIR_FP16      // (its kernels read a BF16 pair - CODEX)
#define LF_ADA384_ON 1
namespace ada384 {
constexpr int MIN_N = 257, MAX_N = 2048;
inline bool MODEL_ON = false;      // (af3.cu, at a model's load: the models scored with it)

struct W8 { const F8* w = nullptr; float inv = 1.f; const float* invs = nullptr; };
inline std::map<std::string, W8>& packs() {
  static LF_TLS std::map<std::string, W8> c;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {      // (packed() and biasW each own their pool allocations)
#if LF_ADA384_SM12
      PackRelease owner;
#endif
      for (auto& [key, r] : c) {
        CK(cudaFreeAsync(const_cast<F8*>(r.w), STREAM));
        if (r.invs) CK(cudaFreeAsync(const_cast<float*>(r.invs), STREAM));
      }
      c.clear();
    });
    hooked = true;
  }
  return c;
}
// the power of two that brings the largest weight to at most `most`; NaN where one is infinite (E4M3 would clamp it)
inline float scaleFor(float top, float most, float& inv) {
  inv = 1.f;
  unsigned topBits = 0u; memcpy(&topBits, &top, 4);
  if ((topBits & 0x7F800000u) == 0x7F800000u) { inv = std::nanf(""); return std::nanf(""); }
  if (!(top > 0.f)) return 1.f;
  if (LF_ADA384_SM12 && top <= std::ldexp(most, -127)) { inv = 0x1p-127f; return 0x1p127f; }  // finite power of two for tiny maxima
  int k = (int)std::floor(std::log2(most / top));
  while (std::ldexp(top, k + 1) <= most) ++k;
  while (std::ldexp(top, k) > most) --k;
  inv = std::ldexp(1.f, -k);
  return std::ldexp(1.f, k);
}
template <class F>
inline const W8& packed(const std::string& key, size_t bytes, F&& make) {
  auto& c = packs();
  auto it = c.find(key);
  if (it != c.end()) return it->second;
  F8* o = poolAllocT<F8>(bytes);
  W8 r; r.w = o;
  make(o, r);
  return c[key] = r;
}
// Each cold pack needs one maximum on the host. Fetch the block's maxima
// together. References to cached and pending results stay valid across
// insertions into their respective maps until the end of block().
struct BlockPacks {
  enum Kind { Linear, Triangle, Up, Down };
  struct Request {
    std::string name;
    Kind kind;
    int width;
    const half *a = nullptr, *gate = nullptr, *last = nullptr;
    W8 result{};
    size_t elements() const {
      if (kind == Triangle) return (size_t)5 * C * C;
      return (size_t)C * width * (kind == Up ? 2 : 1);
    }
  };
  std::map<std::string, W8>& cache = packs();
  std::map<std::string, Request> todo;

  const W8& get(const std::string& name, Kind kind = Linear, int width = C) {
    const std::string key = name + "~ada384";
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;
    return todo.emplace(key, Request{name, kind, width}).first->second.result;
  }

  void finish() {
    if (todo.empty()) return;
    std::vector<float> maxima(todo.size());
    unsigned* deviceMax = scratch<unsigned>("ada384.top", todo.size());
    CK(cudaMemsetAsync(deviceMax, 0, todo.size() * sizeof(unsigned), STREAM));
    unsigned* d = deviceMax;
    for (auto& entry : todo) {
      auto& r = entry.second;
      if (r.kind == Triangle) {
        r.a = Wh(r.name + ".projection");
        r.gate = Wh(r.name + ".gate");
        r.last = Wh(r.name + ".gatingLinear");
        absMax(r.a, (size_t)2 * C * C, d, STREAM);
        absMax(r.gate, (size_t)2 * C * C, d, STREAM);
        absMax(r.last, (size_t)C * C, d, STREAM);
      } else {
        r.a = Wh(r.name);
        absMax(r.a, r.elements(), d, STREAM);
      }
      ++d;
    }
    CK(cudaMemcpyAsync(maxima.data(), deviceMax, maxima.size() * sizeof(float), cudaMemcpyDeviceToHost, STREAM));
    CK(cudaStreamSynchronize(STREAM));
    size_t i = 0;
    for (auto& entry : todo) {
      auto& r = entry.second;
      const float top = maxima[i++];
      r.result = packed(entry.first, r.elements(), [&](F8* o, W8& w) {
        const float s = scaleFor(top, r.kind == Down ? 16.f : 32.f, w.inv);
        switch (r.kind) {
          case Linear: packTN(r.a, o, C, r.width, s, STREAM); break;
          case Triangle: packTriIn(r.a, r.gate, r.last, o, s, STREAM); break;
          case Up: packW1(r.a, o, r.width, s, STREAM); break;
          case Down: packW2(r.a, o, r.width, s, STREAM); break;
        }
      });
    }
  }
};

inline const W8& biasW(const std::string& w) {      // (16 columns)
  return packed(w + "~ada384b", (size_t)C * 16, [&](F8* o, W8& r) {
    float* inv = poolAllocT<float>(16);
    packBias(Wh(w), o, inv, STREAM);
    r.invs = inv;
  });
}
// the block's own answer: the model, the shape and the card - and, after a job whose FP16 sums overflowed, no
// (as lastTrunkTransition: what the denoiser reads next is written in 16-bit)
inline bool refinerIn16(const std::string& pre) {
  static const std::string head = "refiner.blocks.";
  if (LF_ADA384_REFINER >= 2 || pre.compare(0, head.size(), head) != 0) return false;
  return LF_ADA384_REFINER == 0 || !M.has(head + std::to_string(std::atoi(pre.c_str() + head.size()) + 1) + ".singleChannels");
}
inline bool blockOn(const std::string& pre) {
  if (refinerIn16(pre)) return false;
  const std::string tr = pre + ".pairTransition";
  for (const char* t : { ".triangleMultiplicationOutgoing", ".triangleMultiplicationIncoming" }) {
    const std::string p = pre + t;
    if (isDeadTriangle(p) || triangleBiased(p) || !hasW(p + ".projection") || lenW(p + ".projection") != (size_t)2 * C * C ||
        lenW(p + ".gate") != (size_t)2 * C * C || lenW(p + ".gatingLinear") != (size_t)C * C || lenW(p + ".outputProjection") != (size_t)C * C) return false;
  }
  for (const char* t : { ".pairAttention1", ".pairAttention2" }) {
    const std::string p = pre + t;
    if (!M.has(p + ".heads") || (int)M.meta(p + ".heads") != HEADS || (int)M.meta(p + ".dimension") != 32 || isDeadGridAttention(p) ||
        hasW(p + ".gatingQueryBias") || hasW(p + ".outputProjectionBias")) return false;
  }
  if (isDeadTransition(tr) || !hasW(tr + ".transition1") || lastTrunkTransition(tr)) return false;      // (the last one stays in 16-bit)
  const size_t I = lenW(tr + ".transition1") / ((size_t)2 * C);
  return I >= 64 && I % 64 == 0 && lenW(tr + ".transition1") == (size_t)2 * C * I && lenW(tr + ".transition2") == (size_t)C * I;
}
// The buffer: six planes and the bias [head, NQ, NK]
struct Room { int np, NK, NQ; size_t plane, bias, bytes; };
inline Room roomOf(int n) {
  Room r{ (n + 15) / 16 * 16, (n + 63) / 64 * 64, (n + 127) / 128 * 128, 0, 0, 0 };
  r.plane = std::max((size_t)r.np * r.np, (size_t)n * r.NK) * C;
  r.bias = (size_t)HEADS * r.NQ * r.NK;
  const size_t tiles = (size_t)((r.np + 63) / 64);
  r.bytes = 6 * r.plane + r.bias + tiles * tiles * C * sizeof(float);      // (the last: the products' scales)
  return r;
}
inline bool on(const float* pair, const float* mask, int n, int c, bool swap) {
  if (!MODEL_ON || c != C || n < MIN_N || n > MAX_N || !swap || !PAIR16 || STAGES || TIGHT_STACK || RESIDUAL_INTO || RESIDUAL_UNTRANSPOSED) return false;
#if LF_ADA384_SM12
  const bool card = ready();
#else
  static const bool card = ccOf() == 89 && fp8Attn() && lfmath::allowApprox() && __CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1208;
#endif
  if (!card || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD || (mask && !MASK_ALL_ONES)) return false;
  if (mg::splitting(pair)) return false;
  // (a quarter of the card at most - of its size, or of the --memory budget, not of what happens to be free: the answer is the same in
  // every fold. 12 GiB: 1,152 rows; 16: 1,344; 24: 1,664)
  size_t f, t; deviceMemInfo(&f, &t);
  return 4 * roomOf(n).bytes <= t;
}

// The last block's hand-over: the outgoing triangle's input for the block NEXT_B, if the loop has named one
inline LF_TLS std::string NEXT_B, READY_B;
inline void loopStart() { NEXT_B.clear(); READY_B.clear(); }
LF_ONCE_P bool block(float* pair, const float* mask, int n, int c, const std::string& pre, bool swap, bool divide, bool lean)
#if LF_BODY_P
{
  const std::string nextB = NEXT_B, readyB = READY_B;
  loopStart();
  if (!on(pair, mask, n, c, swap) || !blockOn(pre)) return false;
  const std::string out = pre + ".triangleMultiplicationOutgoing", in = pre + ".triangleMultiplicationIncoming", row = pre + ".pairAttention1",
                    col = pre + ".pairAttention2", tr = pre + ".pairTransition";
  const int I = (int)(lenW(tr + ".transition1") / ((size_t)2 * C));
  BlockPacks batch;
  const W8& oW = batch.get(out + ".outputProjection"), &iW = batch.get(in + ".outputProjection");
  const W8& inW = batch.get(in, BlockPacks::Triangle);
  const W8& q1 = batch.get(qkvgWeight(row, C, C, true), BlockPacks::Linear, 4 * C);
  const W8& q2 = batch.get(qkvgWeight(col, C, C, true), BlockPacks::Linear, 4 * C);
  const W8& o1 = batch.get(row + ".outputProjection"), &o2 = batch.get(col + ".outputProjection");
  const W8& w1 = batch.get(tr + ".transition1", BlockPacks::Up, I), &w2 = batch.get(tr + ".transition2", BlockPacks::Down, I);
  const W8* ow = readyB == pre ? nullptr : &batch.get(out, BlockPacks::Triangle);
  const std::string no = !nextB.empty() && blockOn(nextB) ? nextB + ".triangleMultiplicationOutgoing" : "";
  const W8* nw = no.empty() ? nullptr : &batch.get(no, BlockPacks::Triangle);
#if LF_ADA384_SM12
  if (!captureReady(pre, n, !batch.todo.empty())) return false;
#else
  if (!batch.todo.empty() && capturingNow()) return false;
#endif
  if (lean) releaseScratch({ "tri.", "trib.", "grid.", "mpfa.", "ri.", "tr." });
  unsigned* ovf = fl90::pvOvfDev();      // (before anything is captured: its first ask allocates)
  fl90::PV_HACC_USED = true;
  const Room rm = roomOf(n);
  const int np = rm.np, NK = rm.NK, NQ = rm.NQ;
  const size_t plane = rm.plane;
  F8* s = scratch<F8>("ada384.planes", rm.bytes);
  F8 *A = s, *B = s + plane, *P = s + 2 * plane, *T1 = s + 3 * plane, *T2 = s + 4 * plane, *X = s + 5 * plane;
  const Attn at{ A, B, T1, X, s + 6 * plane, NK, NQ };
  float* scale = reinterpret_cast<float*>(s + 6 * plane + rm.bias);
  if (NQ > n) CK(cudaMemset2DAsync(at.bias + (size_t)n * NK, (size_t)NQ * NK, 0, (size_t)(NQ - n) * NK, HEADS, STREAM));      // (queries past the end)
  batch.finish();
  const float ratio = divide ? (float)n : 1.f, eps = 1e-5f * ratio * ratio, qScale = (1.f / sqrtf(32.f)) * 1.4426950408889634f;
  const float* m = MASK_ALL_ONES ? nullptr : mask;
  auto g = [](const std::string& w) { return W(w); };
  const std::string wb1 = paddedColumns(row + ".pairBiasProjection", C, HEADS, 16), wb2 = paddedColumns(col + ".pairBiasProjection", C, HEADS, 16);
  const W8 b1 = biasW(wb1), b2 = biasW(wb2);

  if (ow) {
    triIn(pair, m, g(out + ".leftNormInputScale"), g(out + ".leftNormInputOffset"), ow->w, A, B, T1, n, np, ow->inv / XN, ovf, STREAM);
  }
  product(A, B, P, scale, np, ovf, STREAM);
  triOutIn(P, scale, g(out + ".centerNormScale"), g(out + ".centerNormOffset"), oW.w, T1, pair, m, g(in + ".leftNormInputScale"), g(in + ".leftNormInputOffset"), inW.w,
           A, B, T2, n, np, oW.inv / XN, eps, inW.inv / XN, ovf, STREAM);
  product(A, B, P, scale, np, ovf, STREAM);
  triOutRowIn(P, scale, g(in + ".centerNormScale"), g(in + ".centerNormOffset"), iW.w, T2, pair, g(row + ".actNormScale"), g(row + ".actNormOffset"), q1.w, b1.w, b1.invs, at,
              n, np, iW.inv / XN, eps, q1.inv / XN, qScale, ovf, STREAM);
#if LF_DEAD_QK_HEADS && defined(LF_AF3_MAIN_TU)
  {
    const int liveH1 = deadqk::liveHeadsOf(row, HEADS);
    const int nDead1 = HEADS - liveH1;
    const int allocDead1 = std::max(nDead1, deadqk::MAX_DEAD_HEADS);
    const size_t pBytes1 = (size_t)allocDead1 * (size_t)NQ * (size_t)NK;
    F8* p8 = liveH1 < HEADS && deadqk::ready8(ccOf())
                 ? deadqk::probabilityBuffer<F8>("deadqk.P8", pBytes1, capturingNow()) : nullptr;
    if (p8) {
      if (liveH1 > 0) attnLive(at, P, n, liveH1, ovf, STREAM);
      deadqk::launchPv8Ada384(at.V, at.G, at.bias, p8, P, liveH1, nDead1, n, NQ, NK, HEADS, ovf, STREAM);
    } else {
      attn(at, P, n, ovf, STREAM);
    }
  }
#else
  attn(at, P, n, ovf, STREAM);
#endif
  rowOutColIn(P, o1.w, pair, g(col + ".actNormScale"), g(col + ".actNormOffset"), q2.w, b2.w, b2.invs, at, n, o1.inv, q2.inv / XN, qScale, ovf, STREAM);
#if LF_DEAD_QK_HEADS && defined(LF_AF3_MAIN_TU)
  {
    const int liveH2 = deadqk::liveHeadsOf(col, HEADS);
    const int nDead2 = HEADS - liveH2;
    const int allocDead2 = std::max(nDead2, deadqk::MAX_DEAD_HEADS);
    const size_t pBytes2 = (size_t)allocDead2 * (size_t)NQ * (size_t)NK;
    F8* p8 = liveH2 < HEADS && deadqk::ready8(ccOf())
                 ? deadqk::probabilityBuffer<F8>("deadqk.P8", pBytes2, capturingNow()) : nullptr;
    if (p8) {
      if (liveH2 > 0) attnLive(at, P, n, liveH2, ovf, STREAM);
      deadqk::launchPv8Ada384(at.V, at.G, at.bias, p8, P, liveH2, nDead2, n, NQ, NK, HEADS, ovf, STREAM);
    } else {
      attn(at, P, n, ovf, STREAM);
    }
  }
#else
  attn(at, P, n, ovf, STREAM);
#endif

  Heads h{};
  const bool heads = TRANS_HEADS.arm && TRANS_HEADS.rows == (size_t)n * n && !TRANS_HEADS.made;
  if (heads) {
    TRANS_HEADS.arm();
    const W8& hw = biasW(pre + ".singlePairLogitsProjection");
    h = Heads{ TRANS_HEADS.scale, TRANS_HEADS.offset, hw.w, hw.invs, TRANS_HEADS.out };
  }
  Next x{};
  if (nw) {
    x = Next{ m, g(no + ".leftNormInputScale"), g(no + ".leftNormInputOffset"), nw->w, nw->inv / XN, A, B, T1 };
    READY_B = nextB;
  }
  colOutTrans(P, o2.w, o2.inv, pair, g(tr + ".inputLayerNormScale"), g(tr + ".inputLayerNormOffset"), w1.w, w2.w, n, np, I, w1.inv / XN, w2.inv, h, x, ovf, STREAM);
  if (heads) TRANS_HEADS.made = true;
  return true;
}
#else
;
#endif

#if LF_ADA384_SM12
struct RelaxedCaptureGuard {
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  const bool active = checked(cudaThreadExchangeStreamCaptureMode(&mode));
  ~RelaxedCaptureGuard() {
    if (active) checked(cudaThreadExchangeStreamCaptureMode(&mode));
  }
};

// AF3 shares its model, scratch and overflow slot within a rank. Keep the entire
// pack (including bias scales and the next triangle) on the same device.
inline LF_TLS int packDevice = -1;
inline PackRelease::PackRelease() {
  if (packDevice < 0) return;
  int dev;
  CK(cudaGetDevice(&dev));
  if (dev != packDevice) {
    CK(cudaSetDevice(packDevice));
    previous = dev;
  }
}
inline PackRelease::~PackRelease() {
  if (previous >= 0) CK(cudaSetDevice(previous));
  packDevice = -1;
}

inline bool ready(int cc) {
  if (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ < 1208 || !lfmath::allowApprox()) return false;
  RelaxedCaptureGuard guard;
  if (!guard.active) return false;
  int dev;
  cudaStreamCaptureStatus capture;
  if (!checked(cudaGetDevice(&dev)) || !checked(cudaStreamIsCapturing(STREAM, &capture)) ||
      capture == cudaStreamCaptureStatusInvalidated) return false;

  static std::mutex mu;
  static LF_TLS std::map<int, bool> cache;
  std::lock_guard<std::mutex> lock(mu);
  auto it = cache.find(dev);
  if (it == cache.end() && capture != cudaStreamCaptureStatusNone) return false;
  if (!cc) cc = ccOf();
  if ((cc != 89 && cc != 120 && cc != 121) || !fp8Attn()) return false;
  if (it == cache.end()) {
    int major, minor, maxSmem;
    if (!checked(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev)) ||
        !checked(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev)) ||
        !checked(cudaDeviceGetAttribute(&maxSmem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev)) ||
        major * 10 + minor != cc) return false;  // ccOf() is process-wide
    static LF_TLS const bool hooked = (FORGET_HOOKS.push_back([] {
      std::lock_guard<std::mutex> guard(mu);
      cache.clear();
      loopStart();
    }), true);
    (void)hooked;
    const KernelChecks check{cc, maxSmem};
    it = cache.emplace(dev, attnReady(check) && pairReady(check) && transReady(check)).first;
  }
  return it->second && (packDevice < 0 || packDevice == dev);
}

// The ordinary batch covers neither the two padded biases nor optional single-track logits.
// Reject a cold capture before allocating planes, arming the single track or writing the pair.
inline bool captureReady(const std::string& pre, int n, bool pending) {
  RelaxedCaptureGuard guard;
  if (!guard.active) return false;
  cudaStreamCaptureStatus capture;
  if (!checked(cudaStreamIsCapturing(STREAM, &capture))) return false;
  if (capture == cudaStreamCaptureStatusNone) {
    int dev;
    if (!checked(cudaGetDevice(&dev)) || (packDevice >= 0 && packDevice != dev)) return false;
    packDevice = dev;
    return true;
  }
  if (pending || capture != cudaStreamCaptureStatusActive || packDevice < 0 || !fl90::pvOvfSlot()) return false;
  const std::string name = "ada384.planes";
  const auto slot = SCRATCH.find(SCRATCH_NS ? SCRATCH_NS + name : heldAs(name));
  if (slot == SCRATCH.end() || !slot->second.first || slot->second.second < roomOf(n).bytes) return false;
#if LF_DEAD_QK_HEADS && defined(LF_AF3_MAIN_TU)
  {
    const int d1 = HEADS - deadqk::liveHeadsOf(pre + ".pairAttention1", HEADS);
    const int d2 = HEADS - deadqk::liveHeadsOf(pre + ".pairAttention2", HEADS);
    const int dMax = std::max(std::max(d1, d2), deadqk::MAX_DEAD_HEADS);
    if ((d1 > 0 || d2 > 0) && deadqk::ready8(ccOf())) {
      const Room rm = roomOf(n);
      if (!deadqk::hasProbabilityRoom("deadqk.P8", (size_t)dMax * rm.NQ * rm.NK))
        return false;
    }
  }
#endif
  const auto& weights = packs();
  for (const char* suffix : { ".pairAttention1", ".pairAttention2" }) {
    const auto w = paddedColumns(pre + suffix + ".pairBiasProjection", C, HEADS, 16);
    if (!weights.count(w + "~ada384b")) return false;
  }
  const bool heads = TRANS_HEADS.arm && TRANS_HEADS.rows == (size_t)n * n && !TRANS_HEADS.made;
  return !heads || weights.count(pre + ".singlePairLogitsProjection~ada384b");
}
#endif
}  // namespace ada384
#endif
