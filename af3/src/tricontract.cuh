// The triangle multiplication's bf16 contraction (af3's pair track and ESMFold2's 256-channel one)
#pragma once
#include <chrono>
#include "common.cuh"

// The bf16 contraction, one np x np GEMM per channel. cuBLAS's default picks a 64x256 tile from
// np 152 to 392 (cuBLAS 12, A100), where a 128x128 tile is up to a quarter faster - 66.5 against
// 84.7 us at np 264 (261 tokens), 83 against 111 at 336, 31 against 39 at 200 - and level at 360
// and up, where the default takes it itself; below ~192 the default wins. So there, cuBLASLt with
// the heuristic list's first 128x128 candidate: a fixed rule, never a timing, so the choice (and
// the output) is the same every run.
// planAll (ESMFold2, whose single trunk pass has no CUDA graph to hide host time): a cached cuBLASLt plan
// at every np - cuBLASLt's own first candidate outside the 128x128 window - because cuBLAS's per-call
// choice for a bf16 batched GEMM cost ~60 us of host a call (ESMFold2 at 261 tokens: 11.5 ms of idle GPU)
// A bf16 batched GEMM (bf16 out, f32 accumulation), as cublasGemmStridedBatchedEx - but past 1e10 multiply-adds a
// channel with the algorithm cuBLASLt's heuristic picks for ONE channel's GEMM, run over the batch: there cuBLAS 12's
// batched heuristic (A100) turns to 64x64 tiles at 80-150 TFLOP/s, where the single-matrix pick (a 256x128 or 128x256
// tile, 15 stages) runs the whole batch at 260-277 - a 6,916-token fold's blocks (6928 x 872 x 6928, 128 channels) 135
// -> 39 ms, np 5000 whole 88 -> 29 ms per 32 channels, level at np 2976. A plan a shape, cached; the choice is
// cuBLASLt's own list, never a timing
inline void bf16Gemms(cublasOperation_t ta, cublasOperation_t tb, int m, int nn, int k, float alpha,
                      const __nv_bfloat16* A, int lda, long long sA, const __nv_bfloat16* B, int ldb, long long sB,
                      __nv_bfloat16* Cm, int ldc, long long sC, int batch) {
  const float zero = 0.f;
  if ((double)m * nn * k >= 1e10) {
    struct Plan { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t la, lb, lc; cublasLtMatmulAlgo_t algo; bool ok; };
    static LF_TLS cublasLtHandle_t lt = nullptr;
    static LF_TLS std::map<std::tuple<int, int, int, int, int, int, int, int, long long, long long, long long, int>, Plan> plans;
    if (!lt) CB(cublasLtCreate(&lt));
    auto key = std::make_tuple((int)ta, (int)tb, m, nn, k, lda, ldb, ldc, sA, sB, sC, batch);
    auto it = plans.find(key);
    if (it == plans.end()) {
      Plan pl{};
      CB(cublasLtMatmulDescCreate(&pl.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
      CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
      CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
      auto layout = [&](int rows, int cols, int ld, long long stride, int count) {
        cublasLtMatrixLayout_t l; CB(cublasLtMatrixLayoutCreate(&l, CUDA_R_16BF, rows, cols, ld));
        if (count > 1) {
          CB(cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &count, sizeof(count)));
          CB(cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride)));
        }
        return l;
      };
      const int ar = ta == CUBLAS_OP_N ? m : k, ac = ta == CUBLAS_OP_N ? k : m;
      const int br = tb == CUBLAS_OP_N ? k : nn, bc = tb == CUBLAS_OP_N ? nn : k;
      cublasLtMatrixLayout_t a1 = layout(ar, ac, lda, 0, 1), b1 = layout(br, bc, ldb, 0, 1), c1 = layout(m, nn, ldc, 0, 1);
      pl.la = layout(ar, ac, lda, sA, batch); pl.lb = layout(br, bc, ldb, sB, batch); pl.lc = layout(m, nn, ldc, sC, batch);
      cublasLtMatmulPreference_t pref; CB(cublasLtMatmulPreferenceCreate(&pref));
      size_t ws = 0;     // no workspace: captured in a CUDA graph as it is
      CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
      cublasLtMatmulHeuristicResult_t res[8]; int got = 0;
      CB(cublasLtMatmulAlgoGetHeuristic(lt, pl.op, a1, b1, c1, c1, pref, 8, res, &got));
      for (int i = 0; i < got && !pl.ok; ++i) {
        cublasLtMatmulHeuristicResult_t chk;
        if (res[i].state == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulAlgoCheck(lt, pl.op, pl.la, pl.lb, pl.lc, pl.lc, &res[i].algo, &chk) == CUBLAS_STATUS_SUCCESS &&
            chk.workspaceSize == 0) { pl.algo = res[i].algo; pl.ok = true; }
      }
      CB(cublasLtMatmulPreferenceDestroy(pref));
      cublasLtMatrixLayoutDestroy(a1); cublasLtMatrixLayoutDestroy(b1); cublasLtMatrixLayoutDestroy(c1);
      it = plans.emplace(key, pl).first;
    }
    if (it->second.ok) {          // (no candidate valid over the batch: cuBLAS's own pick, below)
      const Plan& pl = it->second;
      CB(cublasLtMatmul(lt, pl.op, &alpha, A, pl.la, B, pl.lb, &zero, Cm, pl.lc, Cm, pl.lc, &pl.algo, nullptr, 0, STREAM));
      return;
    }
  }
  CB(cublasGemmStridedBatchedEx(H, ta, tb, m, nn, k, &alpha, A, CUDA_R_16BF, lda, sA, B, CUDA_R_16BF, ldb, sB, &zero,
    Cm, CUDA_R_16BF, ldc, sC, batch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}
// The contraction in the OUTGOING layout for either direction (the incoming one's operands written transposed, RectMap's
// T): p[c][i][j] = sum_k a[c][i][k] b[c][j][k], the contracted index contiguous in both - the only layout an FP8 GEMM
// takes. fp8: a and b e4m3 (unscaled: the operands sit well inside its range - folds within 0.03 A of bf16's, emulated),
// through cuBLASLt into a bf16 product; else bf16 (bf16Gemms)
// THE SHORT CONTRACTION BY HAND (tc8): the batched FP8 product at k <= 320 - the triangle's at up to ~320 tokens, where a batch
// element is a 264 x 264 x 264 product and cuBLASLt's best candidate runs at a quarter of the e4m3 pipe on an RTX PRO 6000
// (AF3 at 261 tokens: 128 of them in 29.7 us = 4.7 GFLOP at 158 TFLOP/s; ESMFold2's 256 in 45 us). A block is one batch
// element's strip of 64 of B's columns (four warps, the MMA's rows) against every column of A in chunks of 32: the strip's
// k-runs go to registers as A fragments once (ten k32 steps at most), then A's chunks stream through two stages in the same
// shared memory, 21.5 KB a block. Operands are read in 8-byte pieces (their leading dimension is a multiple of 8, not 16),
// a piece past k zero-filled. C[b][j ldc + i] = alpha sum_k A[b][i lda + k] B[b][j ldb + k], bf16.
#ifndef TC8_WARPS
#define TC8_WARPS 4
#endif
#ifndef TC8_MINB
#define TC8_MINB 4
#endif
namespace tc8 {
constexpr int WARPS = TC8_WARPS, RS = 16 * WARPS, NCG = 32, KS = 10, LDK = KS * 32 + 16, NTH = 32 * WARPS;
constexpr size_t smem() { return (size_t)RS * LDK > (size_t)2 * NCG * LDK ? (size_t)RS * LDK : (size_t)2 * NCG * LDK; }
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 4))
constexpr bool BUILT = true;
#else
constexpr bool BUILT = false;
#endif
__global__ void __launch_bounds__(NTH, TC8_MINB)
contractK(const unsigned char* __restrict__ A, const unsigned char* __restrict__ B, __nv_bfloat16* __restrict__ Cm,
          int m, int n, int k, int lda, int ldb, int ldc, long long sA, long long sB, long long sC, float alpha) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890 && defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 4))
  extern __shared__ __align__(16) unsigned char sm[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3, mm = lane >> 3;
  const int j0 = blockIdx.x * RS, bi = blockIdx.y;
  const int ksteps = (k + 31) / 32, kp = ksteps * 4;                 // (8-byte pieces a k-run)
  const unsigned char* Ab = A + (size_t)bi * sA;
  const unsigned char* Bb = B + (size_t)bi * sB;
  auto piece = [&](unsigned char* dst, const unsigned char* base, int ld, int row, int rowEnd, int pc) {
    const bool valid = row < rowEnd && pc * 8 < k;
    const uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
    const unsigned char* src = valid ? base + (size_t)row * ld + pc * 8 : base;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;" :: "r"(d), "l"(src), "r"(valid ? 8 : 0) : "memory");
  };
  // the strip's k-runs -> A fragments
  for (int u = threadIdx.x; u < RS * kp; u += NTH) {
    const int r = u / kp, pc = u - r * kp;
    piece(sm + r * LDK + pc * 8, Bb, ldb, j0 + r, n, pc);
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  __syncthreads();
  uint32_t xa[KS][4];
  {
    const unsigned char* ra = sm + (warp * 16 + g) * LDK + tig * 4;
    const unsigned char* rb = ra + 8 * LDK;
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      if (ks < ksteps) {
        xa[ks][0] = *reinterpret_cast<const uint32_t*>(ra + ks * 32); xa[ks][1] = *reinterpret_cast<const uint32_t*>(rb + ks * 32);
        xa[ks][2] = *reinterpret_cast<const uint32_t*>(ra + ks * 32 + 16); xa[ks][3] = *reinterpret_cast<const uint32_t*>(rb + ks * 32 + 16);
      } else { xa[ks][0] = xa[ks][1] = xa[ks][2] = xa[ks][3] = 0; }
    }
  }
  __syncthreads();
  const bool live = j0 + warp * 16 < n;                              // (a warp past B's columns only keeps the barriers)
  const int chunks = (m + NCG - 1) / NCG;
  auto issue = [&](int ch, int st) {
    unsigned char* ws = sm + (size_t)st * NCG * LDK;
    for (int u = threadIdx.x; u < NCG * kp; u += NTH) {
      const int c = u / kp, pc = u - c * kp;
      piece(ws + c * LDK + pc * 8, Ab, lda, ch * NCG + c, m, pc);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  issue(0, 0);
  __nv_bfloat16* Cb = Cm + (size_t)bi * sC;
  const int ja = j0 + warp * 16 + g, jb = ja + 8;
  for (int ch = 0; ch < chunks; ++ch) {
    const int st = ch & 1;
    if (ch + 1 < chunks) { issue(ch + 1, st ^ 1); asm volatile("cp.async.wait_group 1;" ::: "memory"); }
    else { asm volatile("cp.async.wait_group 0;" ::: "memory"); }
    __syncthreads();
    if (live) {
      const unsigned char* ws = sm + (size_t)st * NCG * LDK;
      float acc[NCG / 8][4] = {};
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        if (ks < ksteps) {
#pragma unroll
          for (int nt = 0; nt < NCG / 8; nt += 2) {
            uint32_t f[4];
            const uint32_t a = (uint32_t)__cvta_generic_to_shared(ws + ((nt + (mm >> 1)) * 8 + (lane & 7)) * LDK + ks * 32 + (mm & 1) * 16);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(f[0]), "=r"(f[1]), "=r"(f[2]), "=r"(f[3]) : "r"(a) : "memory");
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+f"(acc[nt][0]), "+f"(acc[nt][1]), "+f"(acc[nt][2]), "+f"(acc[nt][3])
                         : "r"(xa[ks][0]), "r"(xa[ks][1]), "r"(xa[ks][2]), "r"(xa[ks][3]), "r"(f[0]), "r"(f[1]));
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+f"(acc[nt + 1][0]), "+f"(acc[nt + 1][1]), "+f"(acc[nt + 1][2]), "+f"(acc[nt + 1][3])
                         : "r"(xa[ks][0]), "r"(xa[ks][1]), "r"(xa[ks][2]), "r"(xa[ks][3]), "r"(f[2]), "r"(f[3]));
          }
        }
      }
#pragma unroll
      for (int nt = 0; nt < NCG / 8; ++nt) {
        const int i = ch * NCG + nt * 8 + tig * 2;
        if (i < m) {
          if (ja < n) { *reinterpret_cast<__nv_bfloat162*>(Cb + (size_t)ja * ldc + i) = __floats2bfloat162_rn(acc[nt][0] * alpha, acc[nt][1] * alpha); }
          if (jb < n) { *reinterpret_cast<__nv_bfloat162*>(Cb + (size_t)jb * ldc + i) = __floats2bfloat162_rn(acc[nt][2] * alpha, acc[nt][3] * alpha); }
        }
      }
    }
    __syncthreads();
  }
#else
  (void)A; (void)B; (void)Cm; (void)m; (void)n; (void)k; (void)lda; (void)ldb; (void)ldc; (void)sA; (void)sB; (void)sC; (void)alpha;
  __trap();
#endif
}
// true where it ran (an RTX PRO 6000; TC8=0 is cuBLASLt's)
inline bool run(int m, int n, int k, float alpha, const void* A, int lda, long long sA, const void* B, int ldb, long long sB,
                void* Cm, int ldc, long long sC, int batch, cudaDataType ct, float beta) {
  static const bool on = BUILT && ccMajor() == 12 && fp8Tensor() && !(getenv("TC8") && !atoi(getenv("TC8"))) && fitsSmem(smem());
  // (only between cuBLASLt's 128-wide tiles' steps: at n <= 256 its 2 x 2 tiles are ahead - 23 us against 27-30 a call for
  // ESMFold2 at 200 and 232 tokens, 15.5 against 18.5 for AlphaFold 3 at 256 - and at 320 AlphaFold 3's is, 26.4 against 29.8)
  if (!on || ct != CUDA_R_16BF || beta != 0.f || batch < 16 || k > KS * 32 || n <= 256 || n > 312 || m <= 256 || m > 312 || k % 8 || m % 2 || lda % 8 || ldb % 8 || ldc % 2 ||
      ((uintptr_t)A & 7) || ((uintptr_t)B & 7) || (sA & 7) || (sB & 7)) return false;
  static LF_TLS bool attr = false;
  if (!attr) { smemAttr(contractK, (int)smem()); attr = true; }
  contractK<<<dim3((unsigned)((n + RS - 1) / RS), (unsigned)batch), NTH, smem(), STREAM>>>(
    (const unsigned char*)A, (const unsigned char*)B, (__nv_bfloat16*)Cm, m, n, k, lda, ldb, ldc, sA, sB, sC, alpha);
  return true;
}
}  // namespace tc8
// C (m x n, bf16 or `ct`, column-major, ld ldc) = A^T B, A k x m (ld lda) and B k x n (ld ldb) e4m3 - the one layout
// (TN) an FP8 GEMM takes, batched over `batch` at the given strides; f32 accumulation. A plan a shape, cached
inline void fp8GemmTN(int m, int n, int k, float alpha, const void* A, int lda, long long sA, const void* B, int ldb,
                      long long sB, void* Cm, int ldc, long long sC, int batch, cudaDataType ct = CUDA_R_16BF, float beta = 0.f) {
  if (e8SatOn()) {            // (LF_E8_SAT: both operands of every library 8-bit product, a site a shape; the ld's padding not counted)
    char nm[96]; snprintf(nm, sizeof nm, "fp8 gemm m %d n %d k %d batch %d", m, n, k, batch);
    const bool packed = batch > 1 && sA == (long long)lda * m && sB == (long long)ldb * n;     // (the triangle's planes: one count)
    for (int bi = 0; bi < (packed ? 1 : batch) && bi < 512; ++bi) {
      e8Sat(std::string(nm) + ": A [k][m]", (const uint8_t*)A + (size_t)bi * sA, (size_t)lda * m * (packed ? batch : 1), lda, 1, k);
      e8Sat(std::string(nm) + ": B [k][n]", (const uint8_t*)B + (size_t)bi * sB, (size_t)ldb * n * (packed ? batch : 1), ldb, 1, k);
    }
  }
  if (tc8::run(m, n, k, alpha, A, lda, sA, B, ldb, sB, Cm, ldc, sC, batch, ct, beta)) return;
  struct Plan { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t la, lb, lc; cublasLtMatmulAlgo_t algo; size_t ws; };
  static LF_TLS cublasLtHandle_t lt = nullptr;
  static LF_TLS std::map<std::tuple<int, int, int, int, long long, int, long long, int, long long, int, int>, Plan> plans;
  if (!lt) CB(cublasLtCreate(&lt));
  auto key = std::make_tuple(m, n, k, lda, sA, ldb, sB, ldc, sC, batch, (int)ct);
  auto it = plans.find(key);
  if (it == plans.end()) {
    Plan pl{};
    CB(cublasLtMatmulDescCreate(&pl.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
    auto layout = [&](cudaDataType t, int rows, int cols, int ld, long long stride) {
      cublasLtMatrixLayout_t l; CB(cublasLtMatrixLayoutCreate(&l, t, rows, cols, ld));
      CB(cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
      CB(cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride)));
      return l;
    };
    pl.la = layout(CUDA_R_8F_E4M3, k, m, lda, sA); pl.lb = layout(CUDA_R_8F_E4M3, k, n, ldb, sB);
    pl.lc = layout(ct, m, n, ldc, sC);
    cublasLtMatmulPreference_t pref; CB(cublasLtMatmulPreferenceCreate(&pref));
    cublasLtMatmulHeuristicResult_t res[8]; int got = 0;
    for (size_t ws : { (size_t)0, (size_t)32 << 20 }) {      // (no workspace where one suffices: a CUDA graph captures it as it is)
      CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
      if (cublasLtMatmulAlgoGetHeuristic(lt, pl.op, pl.la, pl.lb, pl.lc, pl.lc, pref, 8, res, &got) == CUBLAS_STATUS_SUCCESS && got) {
        pl.algo = res[0].algo; pl.ws = res[0].workspaceSize; break;
      }
    }
    CB(cublasLtMatmulPreferenceDestroy(pref));
    if (!got) { fprintf(stderr, "no cuBLASLt FP8 algorithm for %d x %d x %d\n", m, n, k); lfExit(1); }
    // THE SMALL PRODUCTS (the denoiser's: a sample's rows by a 768-3,072-wide weight) ARE PICKED BY THE CLOCK: the heuristic's
    // first is not the fastest of its own list at these shapes on an RTX PRO 6000 - 3,072 x 1,305 x 768 (five samples'
    // transition) 23.6 us against tile 20's 20.1; 768 x 261 x 1,536 10.3 against 9.5 (dev/probes/fp8_gemm_candidates.cu).
    // Timed on this call's own operands, so only a product that overwrites its output (beta 0), outside a capture, of at
    // most 2^35 multiply-adds (the trunk's contractions keep the heuristic's). FP8_GEMM_TIMED=0 off.
    static const bool timed = !(getenv("FP8_GEMM_TIMED") && !atoi(getenv("FP8_GEMM_TIMED")));
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone; CK(cudaStreamIsCapturing(STREAM, &cap));
    if (timed && got > 1 && pl.ws == 0 && beta == 0.f && batch == 1 && cap == cudaStreamCaptureStatusNone && (double)m * n * k <= 34359738368.0) {
      double best = 1e30; int bestI = 0;
      for (int i = 0; i < got; ++i) {
        if (res[i].state != CUBLAS_STATUS_SUCCESS || res[i].workspaceSize) continue;
        auto go = [&] { return cublasLtMatmul(lt, pl.op, &alpha, A, pl.la, B, pl.lb, &beta, Cm, pl.lc, Cm, pl.lc, &res[i].algo, nullptr, 0, STREAM) == CUBLAS_STATUS_SUCCESS; };
        if (!go()) continue;                           // (loads the kernel)
        CK(cudaStreamSynchronize(STREAM));
        for (int rep = 0; rep < 3; ++rep) {
          const auto t0 = std::chrono::steady_clock::now();
          for (int c = 0; c < 4; ++c) go();
          CK(cudaStreamSynchronize(STREAM));
          const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
          if (t < best * (i ? 0.97 : 1.0)) { best = t; bestI = i; }      // (another than the heuristic's by 3% or more)
        }
      }
      pl.algo = res[bestI].algo;
    }
    it = plans.emplace(key, pl).first;
  }
  const Plan& pl = it->second;
  void* ws = pl.ws ? scratch<unsigned char>("tri.fp8ws", pl.ws) : nullptr;
  CB(cublasLtMatmul(lt, pl.op, &alpha, A, pl.la, B, pl.lb, &beta, Cm, pl.lc, Cm, pl.lc, &pl.algo, ws, pl.ws, STREAM));
}
inline void triContractTN(int np, size_t cs, int C, float alpha, const void* a, const void* b, __nv_bfloat16* p, bool fp8) {
  if (!fp8) {
    bf16Gemms(CUBLAS_OP_T, CUBLAS_OP_N, np, np, np, alpha, (const __nv_bfloat16*)b, np, cs, (const __nv_bfloat16*)a, np, cs, p, np, cs, C);
    return;
  }
  fp8GemmTN(np, np, np, alpha, b, np, (long long)cs, a, np, (long long)cs, p, np, (long long)cs, C);
}
inline void triContractBf16(bool outgoing, int np, size_t cs, int C, float alpha, const __nv_bfloat16* a,
                            const __nv_bfloat16* b, __nv_bfloat16* p, bool planAll = false) {
  const float zero = 0.f;
  const bool window = np >= 200 && np <= 352;
  if (window || (planAll && (double)np * np * np < 1e10)) {
    struct Plan { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t l; cublasLtMatmulAlgo_t algo; bool ok; };
    static LF_TLS cublasLtHandle_t lt = nullptr;
    static LF_TLS std::map<std::tuple<int, bool, int, size_t>, Plan> plans;     // the plan holds the batch and its stride
    if (!lt) CB(cublasLtCreate(&lt));
    auto it = plans.find({np, outgoing, C, cs});
    if (it == plans.end()) {
      // (the key needs no planAll: inside the window both take the 128x128 candidate, outside only planAll plans)
      Plan pl{}; 
      CB(cublasLtMatmulDescCreate(&pl.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
      cublasOperation_t ta = outgoing ? CUBLAS_OP_T : CUBLAS_OP_N, tb = outgoing ? CUBLAS_OP_N : CUBLAS_OP_T;
      CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
      CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
      CB(cublasLtMatrixLayoutCreate(&pl.l, CUDA_R_16BF, np, np, np));
      int batch = C; long long stride = (long long)cs;
      CB(cublasLtMatrixLayoutSetAttribute(pl.l, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
      CB(cublasLtMatrixLayoutSetAttribute(pl.l, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride)));
      cublasLtMatmulPreference_t pref; CB(cublasLtMatmulPreferenceCreate(&pref));
      size_t ws = 0;     // no workspace: the plan is captured in the trunk's CUDA graph as it is
      CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
      cublasLtMatmulHeuristicResult_t res[32]; int got = 0;
      CB(cublasLtMatmulAlgoGetHeuristic(lt, pl.op, pl.l, pl.l, pl.l, pl.l, pref, 32, res, &got));
      CB(cublasLtMatmulPreferenceDestroy(pref));
      for (int i = 0; i < got && !pl.ok; ++i) {
        int tile = 0, splitk = 1; size_t sz;
        cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile), &sz);
        cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk), &sz);
        if (res[i].state == CUBLAS_STATUS_SUCCESS && splitk <= 1 && (!window || tile == CUBLASLT_MATMUL_TILE_128x128)) {
          pl.algo = res[i].algo; pl.ok = true;
        }
      }
      it = plans.emplace(std::make_tuple(np, outgoing, C, cs), pl).first;
    }
    if (it->second.ok) {          // (a cuBLAS without that candidate keeps its own pick, below)
      const Plan& pl = it->second;
      CB(cublasLtMatmul(lt, pl.op, &alpha, outgoing ? b : a, pl.l, outgoing ? a : b, pl.l, &zero, p, pl.l, p, pl.l,
                        &pl.algo, nullptr, 0, STREAM));
      return;
    }
  }
  if (outgoing) bf16Gemms(CUBLAS_OP_T, CUBLAS_OP_N, np, np, np, alpha, b, np, cs, a, np, cs, p, np, cs, C);
  else bf16Gemms(CUBLAS_OP_N, CUBLAS_OP_T, np, np, np, alpha, a, np, cs, b, np, cs, p, np, cs, C);
}


