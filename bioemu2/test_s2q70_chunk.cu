// V100 (sm_70) opt-in regression for the Volta fused s2q atom mixer (`LF_BE2_S2Q_SM70=1`).
// Test-only companion to `test_s2q_chunk.cu`; it adds no production code. On an sm_70 device in an
// `LF_BE2_S2Q_SM70=1` build it checks:
//   1. `be2_s2q70::ready().fused` and `prepareS2Q70Slab()` primes the slab (`lookupS2Q70` hit, no `declined`).
//   2. WHOLE case (S=5, T=68, N=576, I=1792): `s2qMixerHalf` with the slab active takes the fused dispatch
//      (`be2.tr.h12` scratch is NOT allocated, which happens only when the fused launch succeeds) and its output
//      is bitwise identical to the stock two-step path recorded before the slab was primed.
//   3. Split-token CHUNK_SPLIT case with a 32-row atom tail (S=8, T=3200, N=16032 = 125*128 + 32, I=1792, low VRAM
//      via MemHog): expects CHUNK_SPLIT, tok buf rows 3*T+2 = 9602 and atom buf rows 128; the atom chunks are 128 rows
//      with a final 32-row remainder; fused output is bitwise identical to the stock path.
//   4. Repeat of case 2's shape (case 1) after another shape, with the same primed slab (no re-prime): still bitwise
//      identical to the original stock reference, `be2.tr.h12` still absent.
//   5. Forced prior CUDA error (invalid-config poison launch) right before `s2qMixerHalf`: the fused launch must
//      return false (its `cudaGetLastError()` consumes the stale error), `be2.tr.h12` is allocated on demand, and
//      the output is still bitwise identical to stock.
// A default (LF_BE2_S2Q_SM70=0) build or a non-sm_70 device prints SKIP and exits 0.
//
// Build (opt-in, sm_70):  nvcc -O2 -std=c++17 -arch=sm_70 --default-stream per-thread -I. -DLF_BE2_S2Q_SM70=1 \
//                             bioemu2/test_s2q70_chunk.cu bioemu2/src/s2q70_tu.cu -lcublas -lcublasLt -o /tmp/test_s2q70_opt
// Build (default OFF):    nvcc -O2 -std=c++17 -arch=sm_70 --default-stream per-thread -I. \
//                             bioemu2/test_s2q70_chunk.cu -lcublas -lcublasLt -o /tmp/test_s2q70_off
// Run on a V100 (cc 7.0): /tmp/test_s2q70_opt; echo rc=$?
#include <cstdio>
#include <cmath>
#include <cstring>
#include <vector>
#include <random>
#include "bioemu2/src/denoise_call.cuh"
using namespace be2;

#if LF_BE2_S2Q_SM70
__global__ void s2q70TestPoisonKernel() {}

struct BufInfo70 { void* ptr = nullptr; size_t bytes = 0; };
static BufInfo70 scratchInfo70(const char* name) {
  auto it = SCRATCH.find(heldAs(name));
  if (it == SCRATCH.end() || !it->second.first) return {};
  return { it->second.first, it->second.second };
}
struct Snap70 {
  BufInfo70 h12t, g, h12, sqh;
  static Snap70 take() {
    return { scratchInfo70("be2.s2q.h12t"), scratchInfo70("be2.tr.g"), scratchInfo70("be2.tr.h12"),
             scratchInfo70("be2.dn.sqh") };
  }
};
static const char* mode70(const Snap70& s, size_t RN, int I, size_t Rtok) {
  if (s.sqh.bytes > 0 && s.h12t.bytes == 0) return "FALLBACK";
  if (s.g.bytes >= RN * (size_t)I * 2 && s.h12t.bytes == Rtok * 2 * (size_t)I * 2) return "WHOLE";
  if (s.g.bytes < RN * (size_t)I * 2 && s.h12t.bytes == Rtok * 2 * (size_t)I * 2) return "CHUNK_UNSPLIT";
  if (s.g.bytes < RN * (size_t)I * 2 && s.h12t.bytes < Rtok * 2 * (size_t)I * 2 && s.h12t.bytes > 0) return "CHUNK_SPLIT";
  return "UNKNOWN";
}
struct MemHog70 {
  void* ptr = nullptr;
  void release() {
    if (ptr) { CK(cudaFree(ptr)); ptr = nullptr; ++MEM_GEN; }
  }
  bool holdBytes(size_t leaveBytes, bool releaseFirst = true) {
    release();
    if (releaseFirst) releaseScratch();
    CK(cudaStreamSynchronize(STREAM));
    trimPool();
    ++MEM_GEN;
    size_t fr = 0, tot = 0;
    deviceMemInfo(&fr, &tot);
    constexpr size_t GRAN = 2ull << 20;
    if (fr > leaveBytes + GRAN) {
      size_t take = ((fr - leaveBytes) / GRAN) * GRAN;
      CK(cudaMalloc(&ptr, take));
      ++MEM_GEN;
    }
    deviceMemInfo(&fr, &tot);
    return true;
  }
  ~MemHog70() { release(); }
};

struct Case70 {
  const char* name;
  int S, T, N;
  const char* expectMode;
  bool lowMem = false;
  size_t expectTokRows = 0;
  size_t expectAtomRows = 0;
};

// Run one s2qMixerHalf call on the test inputs. wantFused=false evicts the slab (stock path); wantFused=true primes it
// first. poison=true sets a pending CUDA launch error right before the call (item 5 above).
static bool run70(const Case70& c, int I, int Co, bool wantFused, bool poison, size_t baseSpare,
                  std::vector<float>& out, Snap70& snap, const char*& modeOut, const char*& noteOut) {
  const int ldgA = 768, ldc = 1920;
  const int S = c.S, T = c.T, N = c.N;
  const size_t RN = (size_t)S * N, RT = (size_t)S * T, Rtok = RT + 2 * ((size_t)T + 1);
  std::mt19937 rng(42 + S * 7 + T * 13 + N + 2 * 31);
  std::uniform_real_distribution<float> dist(-1.f, 1.f);
  std::vector<float> hA(RT * 768), hQ(RN * 128), hTAtom(RN * 128), hGateA((size_t)(T + 1) * ldgA);
  std::vector<float> hAlpha((size_t)(T + 1) * ldc), hBeta((size_t)(T + 1) * ldc);
  for (auto& v : hA) v = dist(rng);
  for (auto& v : hQ) v = dist(rng);
  for (auto& v : hTAtom) v = dist(rng);
  for (auto& v : hGateA) v = dist(rng);
  for (auto& v : hAlpha) v = dist(rng) * 0.25f;
  for (auto& v : hBeta) v = dist(rng) * 0.25f;
  std::vector<int> hAtomTok(N), hAtomPad(N), hMap(RN);
  const int nLive = std::max(T, N - std::max(1, N / 10));
  for (int i = 0; i < N; ++i) {
    if (i < nLive) { hAtomPad[i] = 1; hAtomTok[i] = (int)(((size_t)i * (size_t)T) / (size_t)nLive); }
    else { hAtomPad[i] = 0; hAtomTok[i] = -1; }
  }
  for (int t = 0; t < T; ++t) {
    int cc = (int)(((size_t)t * (size_t)nLive) / (size_t)T);
    hAtomPad[cc] = 1; hAtomTok[cc] = t;
  }
  for (int s = 0; s < S; ++s)
    for (int i = 0; i < N; ++i)
      hMap[(size_t)s * N + i] = hAtomPad[i] ? hAtomTok[i] : T;

  float *dA, *dQ, *dTAtom, *dGateA, *dAlpha, *dBeta, *dOut;
  int *dAtomTok, *dAtomPad, *dMap;
  CK(cudaMalloc(&dA, hA.size() * 4)); CK(cudaMalloc(&dQ, hQ.size() * 4));
  CK(cudaMalloc(&dTAtom, hTAtom.size() * 4)); CK(cudaMalloc(&dGateA, hGateA.size() * 4));
  CK(cudaMalloc(&dAlpha, hAlpha.size() * 4)); CK(cudaMalloc(&dBeta, hBeta.size() * 4));
  CK(cudaMalloc(&dOut, RN * Co * 4));
  CK(cudaMalloc(&dAtomTok, N * 4)); CK(cudaMalloc(&dAtomPad, N * 4)); CK(cudaMalloc(&dMap, RN * 4));
  CK(cudaMemcpy(dA, hA.data(), hA.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dQ, hQ.data(), hQ.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dTAtom, hTAtom.data(), hTAtom.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dGateA, hGateA.data(), hGateA.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dAlpha, hAlpha.data(), hAlpha.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dBeta, hBeta.data(), hBeta.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dAtomTok, hAtomTok.data(), N * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dAtomPad, hAtomPad.data(), N * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dMap, hMap.data(), RN * 4, cudaMemcpyHostToDevice));

  bool slabOk = true;
  noteOut = "";
  if (wantFused) {
    slabOk = prepareS2Q70Slab("s70/", 1, I);
    if (!slabOk) noteOut = "prepareS2Q70Slab returned false";
  } else {
    S2Q70_SLAB.evict();
  }
  releaseScratch();
  CK(cudaStreamSynchronize(STREAM));
  // Production-style precomputed token terms (preUvb/preTokStats non-null -> needTokPrep=false in s2qMixerHalf).
  half* preUvb = scratch<half>("test.uvb", Rtok * 768);
  float4* preTs = scratch<float4>("test.tstat", RT);
  prepS2QTokK<<<(unsigned)((Rtok + 3) / 4), 128, 0, STREAM>>>(dA, preUvb, preTs, RT, T, dAlpha, dBeta, ldc);
  CK(cudaStreamSynchronize(STREAM));
  MemHog70 hog;
  if (c.lowMem) { CK(cudaDeviceSynchronize()); hog.holdBytes(baseSpare / 2, false); }
  CK(cudaMemset(dOut, 0xFF, RN * Co * 4));
  cudaError_t poisonErr = cudaSuccess;
  if (poison) {
    // Invalid dynamic shared-memory size: launch fails synchronously and leaves the error pending for cudaGetLastError().
    s2q70TestPoisonKernel<<<1, 1, (1u << 20), STREAM>>>();
    poisonErr = cudaPeekAtLastError();
    if (poisonErr == cudaSuccess) noteOut = "poison launch did not set an error";
  }
  s2qMixerHalf(dA, dQ, dTAtom, dGateA, ldgA, dAtomTok, dAtomPad, dOut, RN, N, T, RT, dAlpha, dBeta, ldc, dMap,
               "s70/", 0, preUvb, preTs, true);
  const cudaError_t syncErr = cudaDeviceSynchronize();
  snap = Snap70::take();
  modeOut = mode70(snap, RN, I, Rtok);
  out.resize(RN * Co);
  CK(cudaMemcpy(out.data(), dOut, out.size() * 4, cudaMemcpyDeviceToHost));
  hog.release();
  cudaFree(dA); cudaFree(dQ); cudaFree(dTAtom); cudaFree(dGateA); cudaFree(dAlpha); cudaFree(dBeta); cudaFree(dOut);
  cudaFree(dAtomTok); cudaFree(dAtomPad); cudaFree(dMap);
  releaseScratch();
  if (syncErr != cudaSuccess) { noteOut = cudaGetErrorString(syncErr); return false; }
  if (poison && poisonErr == cudaSuccess) return false;
  return slabOk;
}

int main() {
  CB(cublasCreate(&H));
  CB(cublasSetStream(H, STREAM));
  CK(cudaFree(0));
  const int C = 896, I = 1792, Co = 128;
  if (ccOf() != 70) {
    printf("SKIP: device cc=%d not sm_70; this regression only applies to V100 (LF_BE2_S2Q_SM70=1)\n", ccOf());
    return 0;
  }
  {
    const be2_s2q70::Ready r = be2_s2q70::ready();
    printf("s2q70 ready.fused=%d\n", r.fused ? 1 : 0);
    if (!r.fused) { printf("FAIL: ready() declined on sm_70\n"); return 1; }
  }
  // One-layer stacked ("s70/") fake weights: fc1/fc2 [1, I, C], fc3 [1, Co, I].
  const size_t w12El = (size_t)I * C, w3El = (size_t)Co * I, oneSetEl = 2 * w12El + w3El;
  Segment seg{};
  seg.bytes = oneSetEl * sizeof(float);
  seg.deviceBytes = seg.bytes;
  CK(cudaMalloc(&seg.device, seg.bytes));
  {
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-0.08f, 0.08f);
    std::vector<float> wbuf(oneSetEl);
    for (auto& v : wbuf) v = dist(rng);
    CK(cudaMemcpy(seg.device, wbuf.data(), seg.bytes, cudaMemcpyHostToDevice));
  }
  M.segs.push_back(std::move(seg));
  auto addW3 = [&](const std::string& name, size_t off, int nL, int d0, int d1) {
    M.index[SCOPE + name] = Entry{'t', off, (size_t)nL * (size_t)d0 * d1, 0.0, 0, off, -1};
    M.index[SCOPE + name + "#r"] = Entry{'m', 0, 0, 3.0, 0, 0, -1};
    M.index[SCOPE + name + "#0"] = Entry{'m', 0, 0, (double)nL, 0, 0, -1};
    M.index[SCOPE + name + "#1"] = Entry{'m', 0, 0, (double)d0, 0, 0, -1};
    M.index[SCOPE + name + "#2"] = Entry{'m', 0, 0, (double)d1, 0, 0, -1};
  };
  addW3("s70/fc1/weight", 0, 1, I, C);
  addW3("s70/fc2/weight", w12El, 1, I, C);
  addW3("s70/fc3/weight", 2 * w12El, 1, Co, I);
  const float* w1 = P("s70/fc1/weight");
  const float* w2 = P("s70/fc2/weight");
  size_t fr0 = 0, tot0 = 0;
  deviceMemInfo(&fr0, &tot0);
  const size_t baseSpare = spareKept(tot0, 8) + LEVER_FLOOR;
  printf("GPU cc=%d.%d I=%d tot=%zuMB free=%zuMB baseSpare=%zuMB\n", ccMajor(), ccOf() % 10, I, tot0 >> 20, fr0 >> 20, baseSpare >> 20);

  bool ok = true;
  const Case70 cWhole{"whole 5x68 (T68-like)", 5, 68, 576, "WHOLE", false, 0, 0};
  const Case70 cSplit{"splitTok+atomTail32 8x16032", 8, 3200, 16032, "CHUNK_SPLIT", true, 3 * 3200 + 2, 128};

  std::vector<float> outStockWhole, outFusedWhole;
  Snap70 snapS{}, snapF{}, snapP{}, snapR{};
  const char* mS = ""; const char* mF = ""; const char* mP = ""; const char* mR = ""; const char* note = "";
  // Case 1: stock reference (slab evicted) then fused (slab primed).
  bool r1 = run70(cWhole, I, Co, false, false, baseSpare, outStockWhole, snapS, mS, note);
  bool r2 = run70(cWhole, I, Co, true, false, baseSpare, outFusedWhole, snapF, mF, note);
  bool stockH12Ok = snapS.h12.bytes > 0;
  bool wholeOk = r1 && r2 && stockH12Ok && snapF.h12.bytes == 0 && strcmp(mS, "WHOLE") == 0 && strcmp(mF, "WHOLE") == 0 &&
                 outStockWhole.size() == outFusedWhole.size() &&
                 memcmp(outStockWhole.data(), outFusedWhole.data(), outStockWhole.size() * sizeof(float)) == 0;
  printf("CASE %-28s stock:mode=%s h12=%zu | fused:mode=%s h12=%zu | reached=%d bits_equal=%d PASS=%d %s\n",
         cWhole.name, mS, snapS.h12.bytes, mF, snapF.h12.bytes, snapF.h12.bytes == 0,
         outStockWhole.size() == outFusedWhole.size() && memcmp(outStockWhole.data(), outFusedWhole.data(), outStockWhole.size() * sizeof(float)) == 0,
         wholeOk ? 1 : 0, note);
  ok &= wholeOk;
  // Also check slab state directly.
  {
    const bool slabOk = S2Q70_SLAB.readyState.fused && S2Q70_SLAB.entries.size() == 1 && lookupS2Q70(w1, w2, I) != nullptr;
    printf("SLAB primed=%d entries=%zu lookup=%d PASS=%d\n", S2Q70_SLAB.readyState.fused ? 1 : 0, S2Q70_SLAB.entries.size(),
           lookupS2Q70(w1, w2, I) != nullptr ? 1 : 0, slabOk ? 1 : 0);
    ok &= slabOk;
  }
  // Case 2: split-token CHUNK_SPLIT with 32-row atom tail (low VRAM via MemHog), stock then fused.
  std::vector<float> outStockSplit, outFusedSplit;
  bool r3 = run70(cSplit, I, Co, false, false, baseSpare, outStockSplit, snapS, mS, note);
  bool r4 = run70(cSplit, I, Co, true, false, baseSpare, outFusedSplit, snapF, mF, note);
  const size_t RN2 = (size_t)cSplit.S * cSplit.N, Rtok2 = (size_t)cSplit.S * cSplit.T + 2 * ((size_t)cSplit.T + 1);
  const size_t stockTokRows = snapS.h12t.bytes / (2 * (size_t)I * sizeof(half));
  const size_t stockAtomRows = snapS.g.bytes / ((size_t)I * sizeof(half));
  bool splitModeOk = strcmp(mS, "CHUNK_SPLIT") == 0 && strcmp(mF, "CHUNK_SPLIT") == 0;
  bool splitDimsOk = (stockTokRows == cSplit.expectTokRows) && (stockAtomRows == cSplit.expectAtomRows);
  bool splitBitsOk = outStockSplit.size() == outFusedSplit.size() && outStockSplit.size() == RN2 * Co &&
                     memcmp(outStockSplit.data(), outFusedSplit.data(), outStockSplit.size() * sizeof(float)) == 0;
  bool splitOk = r3 && r4 && splitModeOk && splitDimsOk && snapS.h12.bytes > 0 && snapF.h12.bytes == 0 && splitBitsOk;
  printf("CASE %-28s stock:mode=%s tokRows=%zu atomRows=%zu h12=%zu | fused:mode=%s h12=%zu | bits_equal=%d PASS=%d %s\n",
         cSplit.name, mS, stockTokRows, stockAtomRows, snapS.h12.bytes, mF, snapF.h12.bytes, splitBitsOk ? 1 : 0,
         splitOk ? 1 : 0, note);
  (void)RN2; (void)Rtok2;
  ok &= splitOk;
  // Case 3: repeat case 1 after case 2 with the same primed slab (no re-prime): compare against original stock bits.
  std::vector<float> outRepeat;
  bool r5 = run70(cWhole, I, Co, true, false, baseSpare, outRepeat, snapR, mR, note);
  bool repeatBits = outRepeat.size() == outStockWhole.size() &&
                    memcmp(outRepeat.data(), outStockWhole.data(), outRepeat.size() * sizeof(float)) == 0;
  bool repeatOk = r5 && repeatBits && snapR.h12.bytes == 0 && strcmp(mR, "WHOLE") == 0;
  printf("CASE %-28s fused-after-other:mode=%s h12=%zu bits_equal_to_stock=%d PASS=%d %s\n",
         "repeat whole after split", mR, snapR.h12.bytes, repeatBits ? 1 : 0, repeatOk ? 1 : 0, note);
  ok &= repeatOk;
  // Case 4: poison the pending CUDA error right before s2qMixerHalf -> fused launch false -> on-demand h12 + stock bits.
  std::vector<float> outPoison;
  bool r6 = run70(cWhole, I, Co, true, true, baseSpare, outPoison, snapP, mP, note);
  bool poisonBits = outPoison.size() == outStockWhole.size() &&
                    memcmp(outPoison.data(), outStockWhole.data(), outPoison.size() * sizeof(float)) == 0;
  bool onDemandOk = r6 && poisonBits && snapP.h12.bytes > 0 && strcmp(mP, "WHOLE") == 0;
  printf("CASE %-28s poison:mode=%s h12=%zu (on-demand expected >0) bits_equal_to_stock=%d PASS=%d %s\n",
         "forced launch failure", mP, snapP.h12.bytes, poisonBits ? 1 : 0, onDemandOk ? 1 : 0, note);
  ok &= onDemandOk;
  printf("S2Q70_TESTS_OK=%d\n", ok ? 1 : 0);
  return ok ? 0 : 1;
}
#else
int main() {
  printf("SKIP: built with LF_BE2_S2Q_SM70=0; build with -DLF_BE2_S2Q_SM70=1 on sm_70 to run the V100 regression\n");
  return 0;
}
#endif
