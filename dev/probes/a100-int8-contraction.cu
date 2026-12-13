// prototype: the triangle contraction P[c][i][j] = sum_k a[c][i][k] b[c][j][k] on the INT8 tensor cores, the bf16 operands
// quantised as they are staged (a row's own maximum: constant along k), a block a (channel, 128 x 96 tile)
#include "../../af3/src/common.cuh"
#include "../../af3/src/flash.cuh"
#include "../../ef2/src/i8mma.cuh"
namespace c8 {
constexpr int WARPS = 8, TI = 16 * WARPS, NT = 12, TJ = 8 * NT, NKT = 3;
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* p) {
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ float bf(uint32_t bits16) { return __uint_as_float(bits16 << 16); }
__global__ void __launch_bounds__(WARPS * 32, 2)
contract8K(const unsigned char* __restrict__ a8, const unsigned char* __restrict__ b8, const float* __restrict__ sa, const float* __restrict__ sb, __nv_bfloat16* __restrict__ out, int n, int np, int LD, int ni, int nj, int KT) {
  extern __shared__ __align__(16) unsigned char sm[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int c = blockIdx.x / (ni * nj), ti = (blockIdx.x / nj) % ni, tj = blockIdx.x % nj, i0 = ti * TI, j0 = tj * TJ;
  unsigned char* A8 = sm; unsigned char* B8 = sm + (size_t)TI * LD;
  float* sc = reinterpret_cast<float*>(sm + (size_t)(TI + TJ) * LD);
  const int pieces = (LD - 16) / 8;
  // stage: the s8 rows by cp.async, 16 bytes a piece (the k-tiles padded to KT: LD - 16 bytes a row); the scales by plain loads
  const int KB = LD - 16, ppr = KB / 16;
#pragma unroll 1
  for (int p = threadIdx.x; p < (TI + TJ) * ppr; p += WARPS * 32) {
    const int r = p / ppr, col = (p % ppr) * 16; const bool isA = r < TI; const int g = isA ? i0 + r : j0 + (r - TI);
    const unsigned char* src = (isA ? a8 : b8) + ((size_t)c * np + (g < n ? g : 0)) * KB + col;
    cpAsync16(sm + (size_t)r * LD + col, src, g < n);
  }
  cpCommit();
#pragma unroll 1
  for (int p = threadIdx.x; p < (TI + TJ) * NKT; p += WARPS * 32) {
    const int r = p / NKT, t = p % NKT; const bool isA = r < TI; const int g = isA ? i0 + r : j0 + (r - TI);
    sc[p] = g < n ? __ldg((isA ? sa : sb) + ((size_t)c * np + g) * NKT + t) : 0.f;
  }
  cpWait<0>();
  __syncthreads();
  float fo[NT][4];
#pragma unroll
  for (int t = 0; t < NT; ++t) { fo[t][0] = 0.f; fo[t][1] = 0.f; fo[t][2] = 0.f; fo[t][3] = 0.f; }
  if (i0 + warp * 16 < n) {
    const int g = lane >> 2, tig = lane & 3, r0 = warp * 16 + g, r1 = r0 + 8;
#pragma unroll 1
    for (int kt = 0; kt < NKT; ++kt) {
      int acc[NT][4];
#pragma unroll
      for (int t = 0; t < NT; ++t) { acc[t][0] = 0; acc[t][1] = 0; acc[t][2] = 0; acc[t][3] = 0; }
#pragma unroll 1
      for (int ks = kt * (KT / 32); ks < (kt + 1) * (KT / 32); ++ks) {
        uint32_t fa[4];
        ldsm4(fa, A8 + (size_t)(warp * 16 + (lane & 15)) * LD + ks * 32 + (lane >> 4) * 16);
#pragma unroll
        for (int nt = 0; nt < NT; nt += 2) {
          uint32_t vb[4];
          ldsm4(vb, B8 + (size_t)((nt + (lane >> 4)) * 8 + (lane & 7)) * LD + ks * 32 + ((lane >> 3) & 1) * 16);
          ti8::mmaS8(acc[nt], fa, vb[0], vb[1]); ti8::mmaS8(acc[nt + 1], fa, vb[2], vb[3]);
        }
      }
      const float sa0 = sc[r0 * NKT + kt], sa1 = sc[r1 * NKT + kt];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        const int jl = nt * 8 + tig * 2;
        const float sb0 = sc[(TI + jl) * NKT + kt], sb1 = sc[(TI + jl + 1) * NKT + kt];
        fo[nt][0] += ti8::fi(acc[nt][0]) * (sa0 * sb0); fo[nt][1] += ti8::fi(acc[nt][1]) * (sa0 * sb1);
        fo[nt][2] += ti8::fi(acc[nt][2]) * (sa1 * sb0); fo[nt][3] += ti8::fi(acc[nt][3]) * (sa1 * sb1);
      }
    }
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int j = j0 + nt * 8 + tig * 2;
      if (j >= np) continue;
      if (i0 + r0 < n) *reinterpret_cast<__nv_bfloat162*>(out + ((size_t)c * np + i0 + r0) * np + j) = __floats2bfloat162_rn(fo[nt][0], fo[nt][1]);
      if (i0 + r1 < n) *reinterpret_cast<__nv_bfloat162*>(out + ((size_t)c * np + i0 + r1) * np + j) = __floats2bfloat162_rn(fo[nt][2], fo[nt][3]);
    }
  }
}
}  // namespace c8

int main(int argc, char** argv) {
  const int n = argc > 1 ? atoi(argv[1]) : 261, C = argc > 2 ? atoi(argv[2]) : 256, reps = 20;
  const int np = (n + 7) / 8 * 8, tiles = c8::NKT, KT = ((n + tiles - 1) / tiles + 31) / 32 * 32, hT = (n + tiles - 1) / tiles, LD = KT * tiles + 16, KB = KT * tiles;
  if (np > 512) { fprintf(stderr, "prototype: n <= 512\n"); return 1; }
  CK(cudaStreamCreate(&STREAM));
  const size_t el = (size_t)C * np * np;
  std::vector<__nv_bfloat16> ha(el), hb(el);
  std::vector<float> fa(el), fb(el);
  uint64_t s = 1;
  auto rnd = [&] { s = s * 6364136223846793005ull + 1442695040888963407ull; return (s >> 40) / 16777216.f - 0.5f; };
  for (size_t k = 0; k < el; ++k) {
    const size_t row = k / np; const float rs = 0.2f + 3.f * ((row * 2654435761u) % 97) / 97.f;      // rows of different sizes
    float x = rnd() + rnd() + rnd(), y = rnd() + rnd() + rnd();
    x = x * fabsf(x) * rs; y = y * fabsf(y) * rs;                                                       // heavier tails than uniform
    ha[k] = __float2bfloat16(x); hb[k] = __float2bfloat16(y); fa[k] = __bfloat162float(ha[k]); fb[k] = __bfloat162float(hb[k]);
  }
  std::vector<unsigned char> qa((size_t)C * np * KB, 0), qb((size_t)C * np * KB, 0); std::vector<float> za((size_t)C * np * tiles, 0.f), zb(za);
  for (int w = 0; w < 2; ++w) { auto& f = w ? fb : fa; auto& q = w ? qb : qa; auto& z = w ? zb : za;
    for (size_t row = 0; row < (size_t)C * np; ++row) for (int t = 0; t < tiles; ++t) {
      float mx = 0; for (int k = t * hT; k < std::min(n, (t + 1) * hT); ++k) mx = std::max(mx, fabsf(f[row * np + k]));
      z[row * tiles + t] = mx / 127.f;
      for (int k = t * hT; k < std::min(n, (t + 1) * hT); ++k) q[row * KB + t * KT + (k - t * hT)] = (unsigned char)(signed char)lrintf(mx > 0 ? f[row * np + k] * 127.f / mx : 0.f);
    } }
  unsigned char *a, *b; float *sa, *sb; __nv_bfloat16* o;
  CK(cudaMalloc(&a, qa.size())); CK(cudaMalloc(&b, qb.size())); CK(cudaMalloc(&sa, za.size() * 4)); CK(cudaMalloc(&sb, zb.size() * 4)); CK(cudaMalloc(&o, el * 2));
  CK(cudaMemcpy(a, qa.data(), qa.size(), cudaMemcpyHostToDevice)); CK(cudaMemcpy(b, qb.data(), qb.size(), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(sa, za.data(), za.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(sb, zb.data(), zb.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemset(o, 0, el * 2));
  const int ni = (n + c8::TI - 1) / c8::TI, nj = (np + c8::TJ - 1) / c8::TJ;
  const size_t smem = (size_t)(c8::TI + c8::TJ) * LD + (c8::TI + c8::TJ) * 4 * tiles;
  CK(cudaFuncSetAttribute(c8::contract8K, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
  auto run = [&] { c8::contract8K<<<(unsigned)(C * ni * nj), c8::WARPS * 32, smem, STREAM>>>(a, b, sa, sb, o, n, np, LD, ni, nj, KT); };
  run(); CK(cudaStreamSynchronize(STREAM)); CK(cudaGetLastError());
  std::vector<__nv_bfloat16> ho(el);
  CK(cudaMemcpy(ho.data(), o, el * 2, cudaMemcpyDeviceToHost));
  double num = 0, den = 0;
  for (int t = 0; t < 4096; ++t) {
    const int c = (t * 40503u) % C, i = (t * 2654435761u) % n, j = t < 64 ? n - 1 - t % 8 : (t * 97003u) % n;
    double p = 0; for (int k = 0; k < n; ++k) p += (double)fa[((size_t)c * np + i) * np + k] * fb[((size_t)c * np + j) * np + k];
    const double y = __bfloat162float(ho[((size_t)c * np + i) * np + j]);
    num += (y - p) * (y - p); den += p * p;
  }
  printf("n %d (np %d) C %d: %d blocks, %zu B shared; relRMS from the f32 product %.3e\n", n, np, C, C * ni * nj, smem, sqrt(num / den));
  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  std::vector<float> t1;
  for (int k = 0; k < reps; ++k) {
    CK(cudaEventRecord(e0, STREAM)); for (int q = 0; q < 24; ++q) run(); CK(cudaEventRecord(e1, STREAM)); CK(cudaEventSynchronize(e1));
    float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); t1.push_back(ms / 24 * 1000);
  }
  std::sort(t1.begin(), t1.end());
  printf("  median %.1f us a call\n", t1[reps / 2]);
  return 0;
}
