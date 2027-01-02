// Opt-in Activation-Aware Mean-Centered Low-Rank Factorization (ASVD-centered) for ESM-C 6B linears.
// Default OFF (#ifndef LF_ESMC_ASVD / #define LF_ESMC_ASVD 0) -> 0-byte diff when disabled.
//
// Exact algebraic bias fold eliminates runtime centering of X AND the second f32 bias pass:
//   (X - mu) @ A_r @ B_r + mu @ W  ==  (X @ A_r) @ B_r + (mu @ W - mu @ A_r @ B_r)
//                                  ==  [X @ A_r | 1, 0..0] @ [B_r ; b_fold ; 0..0]
//                                  ==  Z_aug @ B_aug
// Runs purely on standard cuBLAS FP16 Tensor Cores (f32 accumulate), bypassing int8->fp16 expansion
// on every factored matrix while shrinking resident factor weights below resident int8.
#pragma once

#ifndef LF_ESMC_ASVD
#define LF_ESMC_ASVD 0
#endif

#if LF_ESMC_ASVD
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace esmc_asvd {

struct Entry {
  int layer = 0;
  int op = 0;       // 0=qkv, 1=ao, 2=fc1, 3=fc2, 4=l0_qkv_lut
  int inp = 0;
  int outp = 0;
  int rank = 0;     // for op==4: vocab size (64)
  int rankPad = 0;  // ((rank + 1 + 7) & ~7): augmented k-dim with bias row [B ; bfold ; zeros]
  const __half* A = nullptr;
  const __half* Baug = nullptr;   // [rankPad, outp] for op!=4
  const __half* bfold = nullptr;  // for op==4: lut [64, outp]
};

struct State {
  void* slab = nullptr;
  size_t slabBytes = 0;
  std::map<std::pair<int, int>, Entry> table;
  bool loaded = false;
  bool hooked = false;
  int dev = -1;
  size_t hits = 0;
  size_t lutHits = 0;
};

inline State& state() {
  static LF_TLS State s;
  if (!s.hooked) {
    FORGET_HOOKS.push_back([] {
      if (s.slab) { CK(lfFree(s.slab)); s.slab = nullptr; s.slabBytes = 0; }
      s.table.clear();
      s.loaded = false;
      s.dev = -1;
      s.hits = 0;
      s.lutHits = 0;
    });
    s.hooked = true;
  }
  return s;
}

inline void unload() {
  auto& s = state();
  if (s.slab) { CK(lfFree(s.slab)); s.slab = nullptr; s.slabBytes = 0; }
  s.table.clear();
  s.loaded = false;
  s.dev = -1;
  s.hits = 0;
  s.lutHits = 0;
}

inline size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

inline bool load(const std::string& path) {
  unload();
  if (path.empty()) {
    std::fprintf(stderr, "esmc_asvd: empty path\n");
    return false;
  }
  FILE* fp = std::fopen(path.c_str(), "rb");
  if (!fp) {
    std::fprintf(stderr, "esmc_asvd: cannot open %s\n", path.c_str());
    return false;
  }
  uint32_t hdr[4] = {0, 0, 0, 0};
  if (std::fread(hdr, sizeof(uint32_t), 4, fp) != 4 || hdr[0] != 0x44565341u || hdr[1] != 1u || hdr[2] == 0 || hdr[2] > 1024u) {
    std::fprintf(stderr, "esmc_asvd: invalid header in %s\n", path.c_str());
    std::fclose(fp);
    return false;
  }
  const uint32_t nEnt = hdr[2];
  struct RawEnt { int32_t l, op, inp, outp, rank, rankPad; std::vector<__half> buf; size_t nA, nB, nBf; };
  std::vector<RawEnt> raw;
  raw.reserve(nEnt);
  size_t totalBytes = 0;
  for (uint32_t i = 0; i < nEnt; ++i) {
    int32_t meta[5];
    if (std::fread(meta, sizeof(int32_t), 5, fp) != 5) {
      std::fprintf(stderr, "esmc_asvd: truncated metadata at entry %u\n", i);
      std::fclose(fp);
      return false;
    }
    RawEnt e{};
    e.l = meta[0]; e.op = meta[1]; e.inp = meta[2]; e.outp = meta[3]; e.rank = meta[4];
    if (e.l < 0 || e.l > 256 || e.op < 0 || e.op > 4 || e.inp <= 0 || e.inp > 65536 || e.outp <= 0 || e.outp > 65536 || e.rank <= 0 || e.rank > 4096) {
      std::fprintf(stderr, "esmc_asvd: bad entry %u dims\n", i);
      std::fclose(fp);
      return false;
    }
    if (e.op == 4) {
      e.nA = 0; e.nB = 0; e.nBf = (size_t)e.rank * (size_t)e.outp; e.rankPad = e.rank;
    } else {
      e.nA = (size_t)e.inp * (size_t)e.rank;
      e.nB = (size_t)e.rank * (size_t)e.outp;
      e.nBf = (size_t)e.outp;
      // Pad rank+1 to multiple of 8 halfs (16B aligned for Volta/Ampere/Hopper Tensor Cores!)
      e.rankPad = ((e.rank + 1 + 7) / 8) * 8;
    }
    const size_t nAll = e.nA + e.nB + e.nBf;
    e.buf.resize(nAll);
    if (std::fread(e.buf.data(), sizeof(__half), nAll, fp) != nAll) {
      std::fprintf(stderr, "esmc_asvd: truncated payload at entry %u\n", i);
      std::fclose(fp);
      return false;
    }
    if (e.op == 4) {
      totalBytes += align256(e.nBf * sizeof(__half));
    } else {
      totalBytes += align256(e.nA * sizeof(__half));
      totalBytes += align256((size_t)e.rankPad * (size_t)e.outp * sizeof(__half));
    }
    raw.push_back(std::move(e));
  }
  std::fclose(fp);

  void* slab = nullptr;
  if (devMalloc(&slab, totalBytes) != cudaSuccess) {
    cudaGetLastError();
    std::fprintf(stderr, "esmc_asvd: OOM allocating %.1f MB slab, falling back to stock\n",
                 (double)totalBytes / (1024.0 * 1024.0));
    return false;
  }
  auto& s = state();
  s.slab = slab;
  s.slabBytes = totalBytes;
  int dev = 0;
  cudaGetDevice(&dev);
  s.dev = dev;
  size_t off = 0;
  unsigned char* base = reinterpret_cast<unsigned char*>(slab);
  for (const auto& r : raw) {
    Entry e{};
    e.layer = r.l; e.op = r.op; e.inp = r.inp; e.outp = r.outp; e.rank = r.rank; e.rankPad = r.rankPad;
    const __half* src = r.buf.data();
    if (r.op == 4) {
      const size_t bytes = r.nBf * sizeof(__half);
      CK(cudaMemcpy(base + off, src, bytes, cudaMemcpyHostToDevice));
      e.bfold = reinterpret_cast<const __half*>(base + off);
      off += align256(bytes);
    } else {
      const size_t bytesA = r.nA * sizeof(__half);
      CK(cudaMemcpy(base + off, src, bytesA, cudaMemcpyHostToDevice));
      e.A = reinterpret_cast<const __half*>(base + off);
      off += align256(bytesA);
      src += r.nA;
      // Build Baug[rankPad, outp] = [B[0..r-1] ; bfold ; zeros] -> eliminates addHalfBiasScaled2DK!
      const size_t baugElems = (size_t)r.rankPad * (size_t)r.outp;
      std::vector<__half> baugHost(baugElems, __float2half(0.f));
      std::memcpy(baugHost.data(), src, r.nB * sizeof(__half));
      std::memcpy(baugHost.data() + r.nB, src + r.nB, r.nBf * sizeof(__half));
      const size_t bytesB = baugElems * sizeof(__half);
      CK(cudaMemcpy(base + off, baugHost.data(), bytesB, cudaMemcpyHostToDevice));
      e.Baug = reinterpret_cast<const __half*>(base + off);
      off += align256(bytesB);
    }
    s.table[{e.layer, e.op}] = e;
  }
  s.loaded = true;
  std::fprintf(stderr, "esmc_asvd: loaded %u entries (%.1f MB FP16 slab)\n", nEnt, (double)totalBytes / (1024.0 * 1024.0));
  return true;
}

// Tiny tail-column setter: writes [1.0h, 0, ..., 0] into z[row, rank..rankPad-1].
// Replaces a 272 MB f32 Y read-modify-write (addHalfBiasScaled2DK) with ~16 KB!
__global__ void setBiasTailColsK(__half* __restrict__ z, size_t rows, int rank, int rankPad)
#if LF_OWN(0)
{
  const size_t row = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows) return;
  __half* p = z + row * (size_t)rankPad + rank;
  const int n = rankPad - rank;
  if (n > 0) p[0] = __float2half(1.f);
  for (int j = 1; j < n; ++j) p[j] = __float2half(0.f);
}
#else
;
#endif

__global__ void l0QkvLutK(const int* __restrict__ ids, const __half* __restrict__ lut,
                          float* __restrict__ out, int rows, int outp, int vocab)
#if LF_OWN(0)
{
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t total = (size_t)rows * (size_t)outp;
  if (idx >= total) return;
  const int r = (int)(idx / (size_t)outp);
  const int c = (int)(idx - (size_t)r * (size_t)outp);
  const int tok = __ldg(ids + r);
  if (tok >= 0 && tok < vocab) out[idx] = __half2float(__ldg(lut + (size_t)tok * (size_t)outp + c));
  else out[idx] = 0.f;
}
#else
;
#endif

// Parse "blocks/<L>/<op>/weights" -> (L, op_id); returns false if unrecognized.
inline bool parseKey(const std::string& w, int& layer, int& op) {
  if (w.rfind("blocks/", 0) != 0) return false;
  const size_t s1 = w.find('/', 7);
  if (s1 == std::string::npos || s1 == 7) return false;
  int l = 0;
  for (size_t i = 7; i < s1; ++i) {
    char c = w[i];
    if (c < '0' || c > '9') return false;
    l = l * 10 + (c - '0');
  }
  const std::string rest = w.substr(s1 + 1);
  if (rest == "qkv/weights") op = 0;
  else if (rest == "attn_out/weights") op = 1;
  else if (rest == "fc1/weights") op = 2;
  else if (rest == "fc2/weights") op = 3;
  else return false;
  layer = l;
  return true;
}

inline bool tryL0QkvLut(const int* ids, float* Y, size_t rows, int outp) {
  auto& s = state();
  if (!s.loaded || !ids || rows == 0) return false;
  int curDev = 0;
  if (cudaGetDevice(&curDev) != cudaSuccess || curDev != s.dev) return false;
  auto it = s.table.find({0, 4});
  if (it == s.table.end() || it->second.outp != outp) return false;
  const Entry& e = it->second;
  l0QkvLutK<<<blocks(rows * (size_t)outp), 256, 0, STREAM>>>(ids, e.bfold, Y, (int)rows, outp, e.rank);
  ++s.lutHits;
  return true;
}

// Computes Y[rows, out] = beta * Y + alpha * ((X[rows, in] @ A) @ B + bfold).
// Returns true on hit, false to fall back to stock towerGemmPre.
inline bool tryGemmPre(const __half* xh, const std::string& w, float* Y,
                       size_t rows, int in, int out, float beta, float alpha) {
  auto& s = state();
  if (!s.loaded || rows == 0) return false;
  int curDev = 0;
  if (cudaGetDevice(&curDev) != cudaSuccess || curDev != s.dev) return false;
  int layer = -1, op = -1;
  if (!parseKey(w, layer, op)) return false;
  auto it = s.table.find({layer, op});
  if (it == s.table.end()) return false;
  const Entry& e = it->second;
  if (e.inp != in || e.outp != out || !e.A || !e.Baug) return false;

  // Non-fatal scratch allocation -> clean fallback on OOM
  __half* z = scratch<__half>("esmc.asvd.z", rows * (size_t)e.rankPad, false);
  if (!z) return false;

  const float one = 1.f, zero = 0.f;
  // Stage 1: Z[rows, rank] = X[rows, in] @ A[in, rank] with ldz = rankPad
  CB(cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_N, e.rank, (int)rows, in, &one,
                  e.A, CUDA_R_16F, e.rank,
                  xh, CUDA_R_16F, in,
                  &zero, z, CUDA_R_16F, e.rankPad,
                  CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  // Set z[:, rank] = 1.0h (zeros in rank+1..rankPad-1) -> folds bias into Stage-2 TC epilogue!
  setBiasTailColsK<<<blocks(rows), 256, 0, STREAM>>>(z, rows, e.rank, e.rankPad);
  // Stage 2: Y[rows, out] = beta * Y + alpha * (Zaug[rows, rankPad] @ Baug[rankPad, out])
  CB(cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_N, out, (int)rows, e.rankPad, &alpha,
                  e.Baug, CUDA_R_16F, out,
                  z, CUDA_R_16F, e.rankPad,
                  &beta, Y, CUDA_R_32F, out,
                  CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  ++s.hits;
  return true;
}

inline void resetStats() { auto& s = state(); s.hits = 0; s.lutHits = 0; }
inline size_t hits() { return state().hits; }
inline size_t lutHits() { return state().lutHits; }

// Count host submissions, including early exits at lastState. Graph replay
// does not execute this host code. A loaded table alone is not evidence of a hit.
struct TowerDispatchReport {
  const size_t before = hits(), lutBefore = lutHits();
  ~TowerDispatchReport() {
    if (state().loaded)
      std::fprintf(stderr, "esmc_asvd: tower dispatches, projections %zu, layer-0 LUT %zu\n",
                   hits() - before, lutHits() - lutBefore);
  }
};

}  // namespace esmc_asvd
#endif
