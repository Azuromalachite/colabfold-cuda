// Hopper (sm_90a) WGMMA+TMA attention dispatch for OFold (--family=ofold):
// routes TriAttn (H=4, D=32 -> fl90::tu_run32) and Diffusion Token Refiner
// (H=16, D=48 -> tk90::tu_run) onto cf-af3's already-linked exact 16-bit
// (FP32 PV accumulation, zero HACC, zero --approx) Hopper attention kernels.
//
// Compile-time default-OFF: -DLF_OFOLD_FLASH90=0 (or undefined) compiles out
// completely with zero preprocessed diff across all modified OFold headers.
// With LF_OFOLD_FLASH90=1, choose Tri32 (bit 0) and Tok48 (bit 1) at build time.
#pragma once

#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>

#ifndef LF_OFOLD_FLASH90
#define LF_OFOLD_FLASH90 0
#endif
#if LF_OFOLD_FLASH90 < 0 || LF_OFOLD_FLASH90 > 1
#error "LF_OFOLD_FLASH90 must be 0 or 1"
#endif

#ifndef LF_OFOLD_FLASH90_MODE
#define LF_OFOLD_FLASH90_MODE 3
#endif
#if LF_OFOLD_FLASH90_MODE < 0 || LF_OFOLD_FLASH90_MODE > 3
#error "LF_OFOLD_FLASH90_MODE takes bit 0 for Tri32 and bit 1 for Tok48"
#endif
#ifndef LF_OFOLD_FLASH90_TRACE
#define LF_OFOLD_FLASH90_TRACE 0
#endif
#if LF_OFOLD_FLASH90_TRACE != 0 && LF_OFOLD_FLASH90_TRACE != 1
#error "LF_OFOLD_FLASH90_TRACE must be 0 or 1"
#endif

namespace ofo {
namespace flash90_policy {

constexpr int kMinSeqLen = 64;
constexpr int kMaxSeqLen = 65535;
constexpr int kMinTriRows = 64;
constexpr int kMaxTriRows = (1 << 20);
constexpr int kMaxHeads = 32;
constexpr int kTriHeadDim = 32;
constexpr int kTokHeadDim = 48;
constexpr size_t kTokMaxRowSeq = ((size_t)1 << 24);
constexpr float kLog2e = 1.4426950408889634f;

enum ModeMask : int {
  MODE_OFF = 0,
  MODE_TRI = 1,
  MODE_TOK = 2,
  MODE_BOTH = 3,
};

inline bool computeAllTokLive(const int* tokMask, int T) {
  if (T <= 0 || !tokMask) return false;
  for (int t = 0; t < T; ++t) {
    if (tokMask[t] == 0) return false;
  }
  return true;
}

inline int expectedBiasStride(int T) {
  return (T > 0) ? ((T + 7) & ~7) : 0;
}

inline float attnScale(int D) {
  return (D > 0) ? (1.0f / std::sqrt(static_cast<float>(D))) : 0.0f;
}

struct AttnQuery {
  int B = 0;
  int Lq = 0;
  int Lk = 0;
  int H = 0;
  int D = 0;
  int bP = 0;
  long long bB = 0;
  long long bH = 0;
  long long bQ = 0;
  bool hasBias = false;
  bool hasMask = false;
  bool allTokLive = false;
  bool hasGate = true;
  bool hasQBias = false;
  uintptr_t qkvgAddr = 0;
  uintptr_t biasAddr = 0;
  uintptr_t outAddr = 0;
  uintptr_t qBiasAddr = 0;
};

inline bool checkCommonBiasLayout(const AttnQuery& q) {
  if (!q.hasBias || q.biasAddr == 0) return false;
  if ((q.biasAddr & 15u) != 0) return false;
  if (q.bP != 1 || q.bB != 0) return false;
  if (q.bQ < static_cast<long long>(q.Lk) || (q.bQ & 7LL) != 0 || q.bQ > static_cast<long long>(INT_MAX)) return false;
  if (q.bH != static_cast<long long>(q.Lq) * q.bQ) return false;
  return true;
}

inline bool checkQBiasAlign(const AttnQuery& q) {
  if (!q.hasQBias) return true;
  return q.qBiasAddr != 0 && ((q.qBiasAddr & 7u) == 0);
}

inline bool canDispatchTri32Shape(const AttnQuery& q) {
  if (!q.hasGate) return false;
  if (q.D != kTriHeadDim) return false;
  if (q.Lq != q.Lk) return false;
  if (q.Lq < kMinSeqLen || q.Lq > kMaxSeqLen) return false;
  if (q.B < kMinTriRows || q.B > kMaxTriRows) return false;
  if (q.H <= 0 || q.H > kMaxHeads) return false;
  if (!q.allTokLive) return false;
  const size_t qt = (static_cast<size_t>(q.Lq) + 63u) / 64u;
  const size_t rg4 = (static_cast<size_t>(q.B) + 3u) / 4u;
  if (qt > static_cast<size_t>(INT_MAX) / rg4) return false;
  const size_t qtrg = qt * rg4;
  if (qtrg > static_cast<size_t>(INT_MAX) / static_cast<size_t>(q.H)) return false;
  if (!checkCommonBiasLayout(q)) return false;
  if (!checkQBiasAlign(q)) return false;
  return true;
}

inline bool canDispatchTri32(const AttnQuery& q) {
  if (!canDispatchTri32Shape(q)) return false;
  if (q.qkvgAddr == 0 || q.outAddr == 0) return false;
  if (((q.qkvgAddr | q.outAddr) & 15u) != 0) return false;
  return true;
}

inline bool canDispatchTok48Shape(const AttnQuery& q) {
  if (!q.hasGate) return false;
  if (q.D != kTokHeadDim) return false;
  if (q.Lq != q.Lk) return false;
  if (q.Lq < kMinSeqLen || q.Lq > kMaxSeqLen) return false;
  if (q.B <= 0) return false;
  if (static_cast<size_t>(q.B) > (kTokMaxRowSeq - 1u) / static_cast<size_t>(q.Lq)) return false;
  if (q.H <= 0 || q.H > kMaxHeads) return false;
  if (q.hasMask || !q.allTokLive) return false;
  if (!checkCommonBiasLayout(q)) return false;
  if (!checkQBiasAlign(q)) return false;
  return true;
}

inline bool canDispatchTok48(const AttnQuery& q) {
  if (!canDispatchTok48Shape(q)) return false;
  if (q.qkvgAddr == 0 || q.outAddr == 0) return false;
  if (((q.qkvgAddr | q.outAddr) & 15u) != 0) return false;
  return true;
}

}  // namespace flash90_policy
}  // namespace ofo

#if LF_OFOLD_FLASH90 && !defined(LF_OFOLD_FLASH90_HOST_TEST)

#if !defined(LF_BUILD_NO_H90_ATTN) && defined(LF_FLASH90_LINKED)
namespace fl90 {
void tu_run32(bool bf16Out, const half* qkvg, const half* bias, int stride, void* out, int n, int heads, size_t rows,
              float scale, const float* qBias, size_t ors, size_t ops, cudaStream_t stream, bool usePdl3, bool approx,
              size_t irs = 0, size_t ips = 0, unsigned* pvOvf = nullptr);
}  // namespace fl90

namespace tk90 {
void tu_run(bool qkv, const half* qkvg, const half* bias, int stride, half* out, int n, int heads, size_t rows,
            float scale, const float* qBias, float e8, bool biasPre, bool allowHacc, unsigned* pvOvf,
            bool* ranOut, cudaStream_t stream, bool usePdl, bool approx, bool v512,
            const uint8_t* vt8, float vt8Scale, bool* vt8RanOut, const uint8_t* qk8 = nullptr, bool biasE8 = false
#if (defined(LF_DDE_R2_EDGE) && LF_DDE_R2_EDGE) || (defined(LF_DDE_R3_EDGE) && LF_DDE_R3_EDGE)
            , bool ddeEdge = false
#endif
            );
}  // namespace tk90
#endif

namespace ofo {
namespace flash90 {

struct TraceStats {
  uint64_t tri32 = 0;
  uint64_t tri32Cap = 0;
  uint64_t tri32Fb = 0;
  uint64_t tok48 = 0;
  uint64_t tok48Cap = 0;
  uint64_t tok48Fb = 0;
};

inline TraceStats& traceStats() {
  static LF_TLS TraceStats st{};
  return st;
}

inline constexpr int modeMask() { return LF_OFOLD_FLASH90_MODE; }
inline constexpr bool traceEnabled() { return LF_OFOLD_FLASH90_TRACE != 0; }

inline bool hardwareReady() {
#if !defined(LF_BUILD_NO_H90_ATTN) && defined(LF_FLASH90_LINKED)
  static const bool hw = hopperKernels();
  return hw;
#else
  return false;
#endif
}

inline bool triEnabled() {
  return hardwareReady() && ((modeMask() & flash90_policy::MODE_TRI) != 0);
}

inline bool tokEnabled() {
  return hardwareReady() && ((modeMask() & flash90_policy::MODE_TOK) != 0);
}

inline void prime() {
  if (capturingNow()) return;
  (void)hardwareReady();
#if !defined(LF_BUILD_NO_H90_ATTN) && defined(LF_FLASH90_LINKED)
  (void)pdlUse();
  (void)trunkPdlMask();
#endif
}

inline void resetTrace() {
  traceStats() = TraceStats{};
}

inline void emitTrace(int T, bool allTokLive) {
  if (!traceEnabled()) return;
  const auto& s = traceStats();
  std::fprintf(stderr,
               "[OFOLD_FLASH90] T=%d allTokLive=%d hw=%d mode=%d tri32=%llu(cap=%llu,fb=%llu) tok48=%llu(cap=%llu,fb=%llu)\n",
               T, allTokLive ? 1 : 0, hardwareReady() ? 1 : 0, modeMask(),
               static_cast<unsigned long long>(s.tri32), static_cast<unsigned long long>(s.tri32Cap),
               static_cast<unsigned long long>(s.tri32Fb), static_cast<unsigned long long>(s.tok48),
               static_cast<unsigned long long>(s.tok48Cap), static_cast<unsigned long long>(s.tok48Fb));
}

struct TraceScope {
  int T = 0;
  bool allTokLive = false;
  bool active = false;
  TraceScope() { if (traceEnabled()) resetTrace(); }
  void arm(int t, bool live) { T = t; allTokLive = live; active = true; }
  ~TraceScope() { if (active) emitTrace(T, allTokLive); }
};

inline flash90_policy::AttnQuery makeQuery(const half* qkvg, const half* biasH, int bP, long long bB, long long bH,
                                           long long bQ, const half* out, int B, int Lq, int Lk, int H, int D,
                                           const float* qBias, bool hasMask, bool allTokLive) {
  flash90_policy::AttnQuery q{};
  q.B = B;
  q.Lq = Lq;
  q.Lk = Lk;
  q.H = H;
  q.D = D;
  q.bP = bP;
  q.bB = bB;
  q.bH = bH;
  q.bQ = bQ;
  q.hasBias = (biasH != nullptr);
  q.hasMask = hasMask;
  q.allTokLive = allTokLive;
  q.hasGate = true;
  q.hasQBias = (qBias != nullptr);
  q.qkvgAddr = reinterpret_cast<uintptr_t>(qkvg);
  q.biasAddr = reinterpret_cast<uintptr_t>(biasH);
  q.outAddr = reinterpret_cast<uintptr_t>(out);
  q.qBiasAddr = reinterpret_cast<uintptr_t>(qBias);
  return q;
}

inline bool wantTriAttn32Shape(const half* biasH, int bP, long long bB, long long bH, long long bQ,
                               int B, int Lq, int Lk, int H, int D, const float* qBias,
                               bool hasMask, bool allTokLive) {
  if (!triEnabled()) return false;
  const auto q = makeQuery(nullptr, biasH, bP, bB, bH, bQ, nullptr, B, Lq, Lk, H, D, qBias, hasMask, allTokLive);
  if (flash90_policy::canDispatchTri32Shape(q)) return true;
  if (traceEnabled() && D == flash90_policy::kTriHeadDim && Lq == Lk) ++traceStats().tri32Fb;
  return false;
}

inline bool wantTokAttn48Shape(const half* biasH, int bP, long long bB, long long bH, long long bQ,
                               int B, int Lq, int Lk, int H, int D, const float* qBias,
                               bool hasMask, bool allTokLive) {
  if (!tokEnabled()) return false;
  const auto q = makeQuery(nullptr, biasH, bP, bB, bH, bQ, nullptr, B, Lq, Lk, H, D, qBias, hasMask, allTokLive);
  if (flash90_policy::canDispatchTok48Shape(q)) return true;
  if (traceEnabled() && D == flash90_policy::kTokHeadDim && Lq == Lk) ++traceStats().tok48Fb;
  return false;
}

inline bool tryTriAttn32(const half* qkvg, const half* biasH, int bP, long long bB, long long bH, long long bQ,
                         half* out, int B, int Lq, int Lk, int H, int D, const float* qBias,
                         bool hasMask, bool allTokLive) {
  if (!triEnabled()) return false;
  const auto q = makeQuery(qkvg, biasH, bP, bB, bH, bQ, out, B, Lq, Lk, H, D, qBias, hasMask, allTokLive);
  if (!flash90_policy::canDispatchTri32(q)) {
    if (traceEnabled() && D == flash90_policy::kTriHeadDim && Lq == Lk) ++traceStats().tri32Fb;
    return false;
  }
#if !defined(LF_BUILD_NO_H90_ATTN) && defined(LF_FLASH90_LINKED)
  const size_t W = static_cast<size_t>(H) * static_cast<size_t>(D);
  const bool usePdl3 = ((trunkPdlMask() & (1 << 3)) != 0) && pdlUse();
  fl90::tu_run32(/*bf16Out=*/false, qkvg, biasH, static_cast<int>(bQ), out, Lq, H, static_cast<size_t>(B),
                 flash90_policy::attnScale(D), qBias, static_cast<size_t>(Lq) * W, W,
                 STREAM, usePdl3, /*approx=*/false, /*irs=*/0, /*ips=*/0, /*pvOvf=*/nullptr);
  if constexpr (traceEnabled()) {
    auto& st = traceStats();
    ++st.tri32;
    if (capturingNow()) ++st.tri32Cap;
  }
  return true;
#else
  return false;
#endif
}

inline bool tryTokAttn48(const half* qkvg, const half* biasH, int bP, long long bB, long long bH, long long bQ,
                         half* out, int B, int Lq, int Lk, int H, int D, const float* qBias,
                         bool hasMask, bool allTokLive, bool biasPre) {
  if (!tokEnabled()) return false;
  const auto q = makeQuery(qkvg, biasH, bP, bB, bH, bQ, out, B, Lq, Lk, H, D, qBias, hasMask, allTokLive);
  if (!flash90_policy::canDispatchTok48(q)) {
    if (traceEnabled() && D == flash90_policy::kTokHeadDim && Lq == Lk) ++traceStats().tok48Fb;
    return false;
  }
#if !defined(LF_BUILD_NO_H90_ATTN) && defined(LF_FLASH90_LINKED)
  bool ran = false;
  tk90::tu_run(/*qkv=*/false, qkvg, biasH, static_cast<int>(bQ), out, Lq, H, static_cast<size_t>(B),
               flash90_policy::attnScale(D), qBias, /*e8=*/0.f, biasPre,
               /*allowHacc=*/false, /*pvOvf=*/nullptr, &ran, STREAM, pdlUse(),
               /*approx=*/false, /*v512=*/false, /*vt8=*/nullptr, /*vt8Scale=*/0.f,
               /*vt8RanOut=*/nullptr, /*qk8=*/nullptr, /*biasE8=*/false);
  (void)ran;
  if constexpr (traceEnabled()) {
    auto& st = traceStats();
    ++st.tok48;
    if (capturingNow()) ++st.tok48Cap;
  }
  return true;
#else
  (void)biasPre;
  return false;
#endif
}

}  // namespace flash90
}  // namespace ofo

#endif  // LF_OFOLD_FLASH90 && !defined(LF_OFOLD_FLASH90_HOST_TEST)
