// prototype: the transition's second GEMM on the INT8 cores: out[r][c] += sum_k g8[r][k] w8[c][k] * sr[r] * sw[c]
// g8 [rows][I] s8 (a row's own scale), w8 packed [I / KC chunks][C][KC]; a block 64 rows on 8 warps (4 strips x 2 column halves)
#include "../../af3/src/common.cuh"
#include "../../af3/src/flash.cuh"
#include "../../ef2/src/i8mma.cuh"
namespace d8 {
constexpr int KC = 64, LDK = KC + 16, RB = 64;
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* p) {
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
template <int C, int MINB>
__global__ void __launch_bounds__(256, MINB)
down8K(const unsigned char* __restrict__ g8, const float* __restrict__ sr, const unsigned char* __restrict__ w8, const float* __restrict__ sw,
       __nv_bfloat16* __restrict__ out, size_t rows, int I) {
  constexpr int NT = C / 16, STAGE = (RB + C) * LDK;              // a warp: 16 rows x C / 2 columns
  static_assert(C % 16 == 0 && ((RB + C) * (KC / 16)) % 1 == 0, "");
  extern __shared__ __align__(16) unsigned char sm[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, strip = warp & 3, half_ = warp >> 2;
  const size_t row0 = (size_t)blockIdx.x * RB;
  const int chunks = I / KC, pieces = (RB + C) * (KC / 16);
  auto issue = [&](int j, int st) {
    unsigned char* d = sm + st * STAGE;
#pragma unroll 1
    for (int p = threadIdx.x; p < pieces; p += 256) {
      const int r = p / (KC / 16), col = (p % (KC / 16)) * 16;
      if (r < RB) { const size_t g = row0 + r; cpAsync16(d + r * LDK + col, g8 + (g < rows ? g : 0) * I + j * KC + col, g < rows); }
      else cpAsync16(d + r * LDK + col, w8 + ((size_t)j * C + (r - RB)) * KC + col, true);
    }
    cpCommit();
  };
  int acc[NT][4];
#pragma unroll
  for (int t = 0; t < NT; ++t) { acc[t][0] = 0; acc[t][1] = 0; acc[t][2] = 0; acc[t][3] = 0; }
  issue(0, 0);
#pragma unroll 1
  for (int j = 0; j < chunks; ++j) {
    const int st = j & 1;
    cpWait<0>();
    __syncthreads();
    if (j + 1 < chunks) issue(j + 1, st ^ 1);
    const unsigned char* As = sm + st * STAGE; const unsigned char* Bs = As + RB * LDK + (size_t)half_ * (C / 2) * LDK;
#pragma unroll
    for (int ks = 0; ks < KC / 32; ++ks) {
      uint32_t fa[4];
      ldsm4(fa, As + (strip * 16 + (lane & 15)) * LDK + ks * 32 + (lane >> 4) * 16);
#pragma unroll
      for (int nt = 0; nt < NT; nt += 2) {
        uint32_t vb[4];
        ldsm4(vb, Bs + ((nt + (lane >> 4)) * 8 + (lane & 7)) * LDK + ks * 32 + ((lane >> 3) & 1) * 16);
        ti8::mmaS8(acc[nt], fa, vb[0], vb[1]); ti8::mmaS8(acc[nt + 1], fa, vb[2], vb[3]);
      }
    }
    __syncthreads();
  }
  const int g = lane >> 2, tig = lane & 3; const size_t r0 = row0 + strip * 16 + g, r1 = r0 + 8;
  const float s0 = r0 < rows ? __ldg(sr + r0) : 0.f, s1 = r1 < rows ? __ldg(sr + r1) : 0.f;
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    const int c = half_ * (C / 2) + nt * 8 + tig * 2;
    const float2 w = __ldg(reinterpret_cast<const float2*>(sw + c));
    if (r0 < rows) { __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(out + r0 * C + c); const float2 o = __bfloat1622float2(*p);
      *p = __floats2bfloat162_rn(o.x + ti8::fi(acc[nt][0]) * (s0 * w.x), o.y + ti8::fi(acc[nt][1]) * (s0 * w.y)); }
    if (r1 < rows) { __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(out + r1 * C + c); const float2 o = __bfloat1622float2(*p);
      *p = __floats2bfloat162_rn(o.x + ti8::fi(acc[nt][2]) * (s1 * w.x), o.y + ti8::fi(acc[nt][3]) * (s1 * w.y)); }
  }
}
}  // namespace d8
#ifndef CW
#define CW 320
#endif
#ifndef PMB
#define PMB 2
#endif
int main(int argc, char** argv) {
  const int n = argc > 1 ? atoi(argv[1]) : 261, C = CW, I = 4 * C, reps = 20; const size_t rows = (size_t)n * n;
  CK(cudaStreamCreate(&STREAM));
  std::vector<signed char> hg(rows * I), hw((size_t)C * I); std::vector<float> hs(rows), hsw(C);
  uint64_t s = 1; auto rnd = [&] { s = s * 6364136223846793005ull + 1442695040888963407ull; return (int)((s >> 40) & 255) - 128; };
  for (auto& v : hg) v = (signed char)std::max(-127, rnd()); for (auto& v : hw) v = (signed char)std::max(-127, rnd());
  for (size_t r = 0; r < rows; ++r) hs[r] = 0.01f + (r % 7) * 0.003f; for (int c = 0; c < C; ++c) hsw[c] = 0.002f + (c % 5) * 0.001f;
  std::vector<unsigned char> pw((size_t)C * I);
  for (int j = 0; j < I / d8::KC; ++j) for (int c = 0; c < C; ++c) for (int k = 0; k < d8::KC; ++k) pw[((size_t)j * C + c) * d8::KC + k] = (unsigned char)hw[(size_t)c * I + j * d8::KC + k];
  unsigned char *g8, *w8; float *sr, *sw; __nv_bfloat16* o;
  CK(cudaMalloc(&g8, hg.size())); CK(cudaMalloc(&w8, pw.size())); CK(cudaMalloc(&sr, rows * 4)); CK(cudaMalloc(&sw, C * 4)); CK(cudaMalloc(&o, rows * C * 2));
  CK(cudaMemcpy(g8, hg.data(), hg.size(), cudaMemcpyHostToDevice)); CK(cudaMemcpy(w8, pw.data(), pw.size(), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(sr, hs.data(), rows * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(sw, hsw.data(), C * 4, cudaMemcpyHostToDevice));
  CK(cudaMemset(o, 0, rows * C * 2));
  const size_t smem = 2 * (size_t)(d8::RB + C) * d8::LDK;
  CK(cudaFuncSetAttribute(d8::down8K<CW, PMB>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
  auto run = [&] { d8::down8K<CW, PMB><<<(unsigned)((rows + d8::RB - 1) / d8::RB), 256, smem, STREAM>>>(g8, sr, w8, sw, o, rows, I); };
  run(); CK(cudaStreamSynchronize(STREAM)); CK(cudaGetLastError());
  std::vector<__nv_bfloat16> ho(rows * C); CK(cudaMemcpy(ho.data(), o, ho.size() * 2, cudaMemcpyDeviceToHost));
  double num = 0, den = 0;
  for (int t = 0; t < 2048; ++t) {
    const size_t r = t < 64 ? rows - 1 - t : ((size_t)t * 2654435761u) % rows; const int c = (t * 40503u) % C;
    long acc = 0; for (int k = 0; k < I; ++k) acc += (long)hg[r * I + k] * hw[(size_t)c * I + k];
    const double p = (double)acc * hs[r] * hsw[c], y = __bfloat162float(ho[r * C + c]);
    num += (y - p) * (y - p); den += p * p;
  }
  printf("C %d I %d rows %zu: %zu B shared; relRMS from the integer product %.3e\n", C, I, rows, smem, sqrt(num / den));
  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1)); std::vector<float> t1;
  for (int k = 0; k < reps; ++k) {
    CK(cudaEventRecord(e0, STREAM)); for (int q = 0; q < 16; ++q) run(); CK(cudaEventRecord(e1, STREAM)); CK(cudaEventSynchronize(e1));
    float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); t1.push_back(ms / 16 * 1000);
  }
  std::sort(t1.begin(), t1.end());
  printf("  median %.1f us a call (%.0f TOP/s)\n", t1[reps / 2], 2.0 * rows * I * C / (t1[reps / 2] * 1e-6) / 1e12);
  return 0;
}
