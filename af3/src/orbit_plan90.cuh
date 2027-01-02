// Adapted from ORBIT C403 (warp-hopper 7a42ba92e). Host code only.
#pragma once

namespace orbit90 {
struct Plan {
  const int4* tiles = nullptr;
  const int4* spans = nullptr;
  int ntiles = 0;
};

// First ns*tokens records are (absolute row, number of active rows, token within sample,
// original refMask count). Remaining records are (tile row, begin, end, 0).
// The gather divides by sum(refMask), independently of its active-row mask.
inline bool buildRecords(int tokens, int dense, int q1, int ns,
                              const int* idx, const float* gm, const float* rm,
                              std::vector<int4>& rec) {
  rec.clear();
  if (tokens <= 0 || tokens > 65535 || dense <= 0 || dense > 32 ||
      ns != 5 || q1 <= 0 || q1 > (1 << 28) / ns || !idx || !gm || !rm) return false;
  constexpr int T = 192;
  const int count = ns * tokens;
  rec.reserve(count + (ns * q1 + T - 1) / T + 8);
  int prev = 0;
  for (int t = 0; t < tokens; ++t) {
    int first = -1, n = 0, denom = 0;
    for (int j = t * dense; j < (t + 1) * dense; ++j) {
      if ((rm[j] != 0.f && rm[j] != 1.f) || (gm[j] != 0.f && gm[j] != 1.f)) return false;
      denom += rm[j] == 1.f;
      if (rm[j] == 0.f || gm[j] == 0.f) continue;
      if (n == 0) first = idx[j];
      if (idx[j] < 0 || idx[j] >= q1 || idx[j] != first + n) return false;
      ++n;
    }
    if (!n) {
      first = prev;
    } else {
      if (first < prev) return false;
      prev = first + n;
    }
    rec.push_back(make_int4(first, n, t, denom));
  }
  for (int k = 1; k < ns; ++k) {
    for (int t = 0; t < tokens; ++t) {
      int4 s = rec[t];
      s.x += k * q1;
      rec.push_back(s);
    }
  }
  // Only tokens fully owned by this tile may be emitted. The final rows of
  // its TMA box can overlap the next tile or the next sample's padding.
  for (int i = 0; i < count;) {
    const int begin = i, m0 = rec[begin].x;
    do { ++i; } while (i < count && rec[i].x + rec[i].y <= m0 + T);
    rec.push_back(make_int4(m0, begin, i, 0));
  }
  return true;
}

inline Plan prepare(int tokens, int dense, int q1, int ns, bool capture) {
  if (tokens <= 0 || tokens > 65535 || dense <= 0 || dense > 32) return {};
  const size_t slots = (size_t)tokens * dense;
  const char *ik = "batch.queriesToTokenAtoms.indices", *mk = "batch.queriesToTokenAtoms.mask", *rk = "batch.refMask";
  if (!M.has(ik) || !M.has(mk) || !M.has(rk) || M.len(ik) < slots || M.len(mk) < slots || M.len(rk) < slots) return {};
  std::vector<int4> rec;
  if (!buildRecords(tokens, dense, q1, ns, M.i(ik), M.f(mk), M.f(rk), rec)) return {};
  const int count = ns * tokens;
  const size_t bytes = rec.size() * sizeof(int4);
  // Own a dedicated stream-ordered device table instead of SCRATCH so
  // unrelated releaseScratchStream() calls between step 1 and loop capture
  // (e.g., precomputeNow freeing pre.* temporaries) never invalidate the plan.
  // Same-sized jobs can have different masks: reuse only after comparing the
  // entire validated plan, device, capacity and launch stream.
  struct Cache {
    std::vector<int4> host;
    int4* dev = nullptr;
    size_t cap = 0;
    int devId = -1;
    cudaStream_t stream = nullptr;
    cudaEvent_t uploaded = nullptr;
    bool hooked = false;
  };
  static LF_TLS Cache c;
  if (!c.hooked) {
    FORGET_HOOKS.push_back([] {
      if (c.dev || c.uploaded) {
        int cur = -1;
        const bool haveCur = (cudaGetDevice(&cur) == cudaSuccess);
        const bool switched = (c.devId >= 0 && (!haveCur || cur != c.devId));
        const bool onOwner = (!switched || cudaSetDevice(c.devId) == cudaSuccess);
        if (onOwner) {
          if (c.uploaded) {
            (void)cudaEventSynchronize(c.uploaded);
            (void)cudaEventDestroy(c.uploaded);
          }
          if (c.dev) {
            if (switched) {
              if (c.stream) (void)cudaStreamSynchronize(c.stream);
              (void)cudaFreeAsync(c.dev, cudaStreamPerThread);
              (void)cudaStreamSynchronize(cudaStreamPerThread);
            } else {
              if (c.stream && c.stream != STREAM) (void)cudaStreamSynchronize(c.stream);
              (void)cudaFreeAsync(c.dev, STREAM);
            }
          }
          if (switched && haveCur) (void)cudaSetDevice(cur);
        }
        c.uploaded = nullptr;
        c.dev = nullptr;
      }
      c.cap = 0;
      c.devId = -1;
      c.stream = nullptr;
      c.host.clear();
    });
    c.hooked = true;
  }
  int curDev = 0;
  CK(cudaGetDevice(&curDev));
  if ((c.dev || c.uploaded) && c.devId != curDev) return {};
  const bool hit = c.dev && c.devId == curDev && c.stream == STREAM && c.cap >= bytes &&
                   c.host.size() == rec.size() && !std::memcmp(c.host.data(), rec.data(), bytes);
  if (!hit) {
    if (capture) return {};  // Eager step must prepare the table.
    // Allocate before touching prior cache state so failed growth leaves the
    // existing buffer, event, and host table intact on c.devId.
    int4* newDev = nullptr;
    if (!c.dev || c.cap < bytes) {
      const cudaError_t e = cudaMallocAsync(&newDev, bytes, STREAM);
      if (e != cudaSuccess) {
        if (e != cudaErrorMemoryAllocation) CK(e);
        (void)cudaGetLastError();
        return {};
      }
    }
    // The caller's first eager step orders this upload before the producer.
    // Protect the lifetime of the pageable upload source across job changes.
    if (c.uploaded) {
      CK(cudaEventSynchronize(c.uploaded));
    } else {
      const cudaError_t ee = cudaEventCreateWithFlags(&c.uploaded, cudaEventDisableTiming);
      if (ee != cudaSuccess) {
        if (newDev) (void)cudaFreeAsync(newDev, STREAM);
        CK(ee);
      }
    }
    if (c.stream && c.stream != STREAM) CK(cudaStreamSynchronize(c.stream));
    if (newDev) {
      if (c.dev) CK(cudaFreeAsync(c.dev, STREAM));
      c.dev = newDev;
      c.cap = bytes;
      c.devId = curDev;
    }
    c.host.swap(rec);
    CK(cudaMemcpyAsync(c.dev, c.host.data(), bytes, cudaMemcpyHostToDevice, STREAM));
    CK(cudaEventRecord(c.uploaded, STREAM));
    c.stream = STREAM;
  }
  return {c.dev + count, c.dev, (int)c.host.size() - count};
}

inline bool tryProject(const std::string& E, const AtomShape& sh, int ns, size_t q1,
                       int C, int width, const half* x, const float* snProj, float*& out) {
  if (!model || ns != 5 || C != 128 || width != 768 || !q1 || q1 > (1u << 28) / ns ||
      !hopperKernels() || !pdlOn() || SCRATCH_NS || SCRATCH_DIRECT ||
      !lfmath::allowApprox() || E != "diffusion.encoder") return false;
  const std::string w = E + ".projectAtomFeaturesForAggr";
  if (lenW(w) != (size_t)C * width) return false;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  const bool capture = cap != cudaStreamCaptureStatusNone;
  const Plan plan = prepare(sh.tokens, sh.dense, (int)q1, ns, capture);
  if (!plan.ntiles) return false;
  // Keep the exact untrimmed weights (matching linear<half, half> in both 16-bit and 8-bit)
  // and the same output slot as the stock gather.
  const half* wkm = ptc::kMajor<true>(Wh(w), C, width, true);
  out = scratch<float>(E + ".tokenAct", (size_t)ns * sh.tokens * width);
  launch(x, wkm, (int)(q1 * ns), plan.tiles, plan.spans, plan.ntiles, snProj, out, STREAM, pdlUse() && capture);
  return true;
}

}  // namespace orbit90
