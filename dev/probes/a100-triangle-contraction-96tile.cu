// The triangle contraction as a hand batched GEMM with tiles that pad np less than cuBLAS's 128x128:
//   outgoing  O[c][r][s] = sum_k a[c][r][k] b[c][s][k]        (cuBLAS T,N with A=b, B=a; both operands K-contiguous)
//   incoming  O[c][r][s] = sum_k b[c][k][r] a[c][k][s]        (cuBLAS N,T with A=a, B=b; both operands row-contiguous)
// mma M = r (O's slow index), N = s (contiguous), bf16 in, f32 accumulation, bf16 out scaled by alpha.
//   nvcc -O3 -std=c++17 -arch=sm_80 dev/probes/a100-triangle-contraction-96tile.cu -o /tmp/tc96 -lcublasLt && /tmp/tc96 [np=264] [C=256]
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>
#include <algorithm>
#include <cuda_bf16.h>
#include <cublasLt.h>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s line %d: %s\n", #x, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)
using BF = __nv_bfloat16;
__device__ __forceinline__ void cpA16(void* d, const void* s, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"((uint32_t)__cvta_generic_to_shared(d)), "l"(s), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cpCommit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpWait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void ldsm4(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"((uint32_t)__cvta_generic_to_shared(p)) : "memory");
}
__device__ __forceinline__ void ldsm4t(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"((uint32_t)__cvta_generic_to_shared(p)) : "memory");
}
__device__ __forceinline__ void mma(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
template <bool TR, int BM, int BN, int WM, int WN, int ST> __host__ __device__ constexpr int smemBytes() {
  return TR ? ST * 32 * ((BM + 8) + (BN + 8)) * 2 : ST * (BM + BN) * 40 * 2;
}
template <bool TR, int BM, int BN, int WM, int WN, int ST>
__global__ void __launch_bounds__((BM / WM) * (BN / WN) * 32) tc96(const BF* __restrict__ X, const BF* __restrict__ Y, BF* __restrict__ O, int np, size_t cs, float alpha) {
  constexpr int NW = (BM / WM) * (BN / WN), NT = NW * 32, MT = WM / 16, NN = WN / 8, BK = 32;
  constexpr int LDX = TR ? BM + 8 : 40, LDY = TR ? BN + 8 : 40;
  constexpr int XS = TR ? 32 * LDX : BM * LDX, YS = TR ? 32 * LDY : BN * LDY;
  static_assert(NN % 2 == 0, "B fragments two n8 tiles an ldmatrix");
  extern __shared__ __align__(16) unsigned char smem[];
  BF* sm = (BF*)smem;
  auto Xs = [&](int s) { return sm + s * (XS + YS); };
  auto Ys = [&](int s) { return sm + s * (XS + YS) + XS; };
  const int r0 = blockIdx.y * BM, s0 = blockIdx.x * BN; const size_t c = blockIdx.z;
  const BF* Xc = X + c * cs; const BF* Yc = Y + c * cs; BF* Oc = O + c * cs;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wr = (warp / (BN / WN)) * WM, wc = (warp % (BN / WN)) * WN;
  const int ktiles = (np + BK - 1) / BK;
  auto issue = [&](int kt, int st) {
    const int k0 = kt * BK; BF* xs = Xs(st); BF* ys = Ys(st);
    if constexpr (!TR) {
      for (int u = tid; u < BM * 4; u += NT) { int r = u >> 2, kc = (u & 3) * 8; bool ok = r0 + r < np && k0 + kc < np;
        cpA16(xs + r * LDX + kc, ok ? Xc + (size_t)(r0 + r) * np + k0 + kc : Xc, ok); }
      for (int u = tid; u < BN * 4; u += NT) { int s = u >> 2, kc = (u & 3) * 8; bool ok = s0 + s < np && k0 + kc < np;
        cpA16(ys + s * LDY + kc, ok ? Yc + (size_t)(s0 + s) * np + k0 + kc : Yc, ok); }
    } else {
      for (int u = tid; u < 32 * (BM / 8); u += NT) { int k = u / (BM / 8), rc = (u % (BM / 8)) * 8; bool ok = k0 + k < np && r0 + rc < np;
        cpA16(xs + k * LDX + rc, ok ? Xc + (size_t)(k0 + k) * np + r0 + rc : Xc, ok); }
      for (int u = tid; u < 32 * (BN / 8); u += NT) { int k = u / (BN / 8), sc = (u % (BN / 8)) * 8; bool ok = k0 + k < np && s0 + sc < np;
        cpA16(ys + k * LDY + sc, ok ? Yc + (size_t)(k0 + k) * np + s0 + sc : Yc, ok); }
    }
    cpCommit();
  };
  float acc[MT][NN][4] = {};
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) { if (s < ktiles) issue(s, s); else cpCommit(); }
  for (int kt = 0; kt < ktiles; ++kt) {
    cpWait<ST - 2>(); __syncthreads();
    { int nk = kt + ST - 1; if (nk < ktiles) issue(nk, nk % ST); else cpCommit(); }
    const BF* xs = Xs(kt % ST); const BF* ys = Ys(kt % ST);
    const int kleft = np - kt * BK, ksteps = kleft >= BK ? 2 : (kleft + 15) / 16;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      if (ks >= ksteps) break;
      const int kk = ks * 16;
      uint32_t af[MT][4], bfr[NN][2];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int rm = wr + mt * 16;
        if constexpr (!TR) ldsm4(af[mt], xs + (rm + (lane & 15)) * LDX + kk + (lane >> 4) * 8);
        else { const int m = lane >> 3; ldsm4t(af[mt], xs + (kk + (m >> 1) * 8 + (lane & 7)) * LDX + rm + (m & 1) * 8); }
      }
#pragma unroll
      for (int nt = 0; nt < NN; nt += 2) {
        const int sn = wc + nt * 8, m = lane >> 3; uint32_t t4[4];
        if constexpr (!TR) ldsm4(t4, ys + (sn + (m >> 1) * 8 + (lane & 7)) * LDY + kk + (m & 1) * 8);
        else ldsm4t(t4, ys + (kk + (m & 1) * 8 + (lane & 7)) * LDY + sn + (m >> 1) * 8);
        bfr[nt][0] = t4[0]; bfr[nt][1] = t4[1]; bfr[nt + 1][0] = t4[2]; bfr[nt + 1][1] = t4[3];
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NN; ++nt) mma(acc[mt][nt], af[mt], bfr[nt][0], bfr[nt][1]);
    }
  }
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int nt = 0; nt < NN; ++nt) {
      const int r = r0 + wr + mt * 16 + g, s = s0 + wc + nt * 8 + tig * 2;
      if (s < np) {
        if (r < np) *reinterpret_cast<__nv_bfloat162*>(Oc + (size_t)r * np + s) = __floats2bfloat162_rn(acc[mt][nt][0] * alpha, acc[mt][nt][1] * alpha);
        if (r + 8 < np) *reinterpret_cast<__nv_bfloat162*>(Oc + (size_t)(r + 8) * np + s) = __floats2bfloat162_rn(acc[mt][nt][2] * alpha, acc[mt][nt][3] * alpha);
      }
    }
}
template <bool TR, int BM, int BN, int WM, int WN, int ST>
void launch(const BF* X, const BF* Y, BF* O, int np, int C, float alpha) {
  constexpr int bytes = smemBytes<TR, BM, BN, WM, WN, ST>();
  static bool attr = false;
  if (!attr) { CK(cudaFuncSetAttribute(tc96<TR, BM, BN, WM, WN, ST>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes)); attr = true; }
  dim3 grid((np + BN - 1) / BN, (np + BM - 1) / BM, C);
  tc96<TR, BM, BN, WM, WN, ST><<<grid, (BM / WM) * (BN / WN) * 32, bytes>>>(X, Y, O, np, (size_t)np * np, alpha);
}
int main(int argc, char** argv) {
  const int np = argc > 1 ? atoi(argv[1]) : 264, C = argc > 2 ? atoi(argv[2]) : 256, reps = 20;
  const size_t N = (size_t)np * np * C;
  std::vector<BF> ha(N), hb(N); uint64_t sd = 3;
  auto rnd = [&] { sd = sd * 6364136223846793005ull + 1442695040888963407ull; return (sd >> 40) / 16777216.f - 0.5f; };
  for (auto& v : ha) v = __float2bfloat16(rnd()); for (auto& v : hb) v = __float2bfloat16(rnd());
  BF *a, *b, *p1, *p2; CK(cudaMalloc(&a, N * 2)); CK(cudaMalloc(&b, N * 2)); CK(cudaMalloc(&p1, N * 2)); CK(cudaMalloc(&p2, N * 2));
  CK(cudaMemcpy(a, ha.data(), N * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(b, hb.data(), N * 2, cudaMemcpyHostToDevice));
  const float alpha = 0.37f;
  cublasLtHandle_t lt; cublasLtCreate(&lt);
  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  auto tm = [&](auto f) { float best = 1e9; for (int r = 0; r < 5; ++r) { cudaEventRecord(e0); for (int i = 0; i < reps; ++i) f(); cudaEventRecord(e1); cudaEventSynchronize(e1); float ms; cudaEventElapsedTime(&ms, e0, e1); best = std::min(best, ms * 1000 / reps); } return best; };
  for (int og = 1; og >= 0; --og) {
    cublasLtMatmulDesc_t op; cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t ta = og ? CUBLAS_OP_T : CUBLAS_OP_N, tb = og ? CUBLAS_OP_N : CUBLAS_OP_T;
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, 4); cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, 4);
    cublasLtMatrixLayout_t l; cublasLtMatrixLayoutCreate(&l, CUDA_R_16BF, np, np, np); long long st = (long long)np * np; int Cb = C;
    cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &Cb, 4); cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &st, 8);
    cublasLtMatmulPreference_t pf; cublasLtMatmulPreferenceCreate(&pf); size_t ws = 0; cublasLtMatmulPreferenceSetAttribute(pf, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, 8);
    cublasLtMatmulHeuristicResult_t res[32]; int got = 0; cublasLtMatmulAlgoGetHeuristic(lt, op, l, l, l, l, pf, 32, res, &got);
    float ze = 0; int pick = 0;
    for (int i = 0; i < got; ++i) { int tile; size_t sz; cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, 4, &sz); if (tile == CUBLASLT_MATMUL_TILE_128x128) { pick = i; break; } }
    // cuBLAS: outgoing A=b, B=a; incoming A=a, B=b
    auto lib = [&] { cublasLtMatmul(lt, op, &alpha, og ? b : a, l, og ? a : b, l, &ze, p1, l, p1, l, &res[pick].algo, nullptr, 0, 0); };
    // mine: outgoing X=a (r rows), Y=b (s rows); incoming X=b, Y=a
    auto mine96 = [&] { if (og) launch<false, 96, 96, 48, 48, 3>(a, b, p2, np, C, alpha); else launch<true, 96, 96, 48, 48, 3>(b, a, p2, np, C, alpha); };
#define ARM(name, BM, BN, WM, WN, ST) auto name = [&] { if (og) launch<false, BM, BN, WM, WN, ST>(a, b, p2, np, C, alpha); else launch<true, BM, BN, WM, WN, ST>(b, a, p2, np, C, alpha); };
    ARM(w2a3, 96, 96, 48, 96, 3) ARM(w2a4, 96, 96, 48, 96, 4) ARM(w2a5, 96, 96, 48, 96, 5) ARM(w2b4, 96, 96, 96, 48, 4) ARM(w2b5, 96, 96, 96, 48, 5)
    lib(); mine96(); CK(cudaDeviceSynchronize());
    std::vector<BF> x(N), y(N); CK(cudaMemcpy(x.data(), p1, N * 2, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(y.data(), p2, N * 2, cudaMemcpyDeviceToHost));
    double d = 0, nn = 0; for (size_t i = 0; i < N; ++i) { double u = __bfloat162float(x[i]), v = __bfloat162float(y[i]); d += (u - v) * (u - v); nn += u * u; }
    float tl = tm(lib), t0 = tm(mine96), t1 = tm(w2a3), t2 = tm(w2a4), t3 = tm(w2a5), t4 = tm(w2b4), t5 = tm(w2b5);
    printf("np %d C %d %s: relRMS %.2e | cuBLASLt %.1f | 4w 48x48 s3 %.1f | 2w 48x96 s3 %.1f s4 %.1f s5 %.1f | 2w 96x48 s4 %.1f s5 %.1f\n", np, C, og ? "outgoing" : "incoming", sqrt(d / nn), tl, t0, t1, t2, t3, t4, t5);
  }
  }
