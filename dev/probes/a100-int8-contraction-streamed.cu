// prototype: the triangle contraction P[c][i][j] = sum_k a[c][i][k] b[c][j][k] on the INT8 tensor cores, the bf16 operands
// quantised as they are staged (a row's own maximum: constant along k), a block a (channel, 128 x 96 tile)
#include "../../af3/src/common.cuh"
#include "../../af3/src/flash.cuh"
#include "../../ef2/src/i8mma.cuh"


namespace c8 {
constexpr int NT = 12, WJ = 8 * NT, KC = 64, LDS = KC + 16, MAXT = 4;
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* p) {
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
// k streamed KC bytes a stage (two stages); a block a (channel, 16 GI rows x 96 GJ columns), a warp 16 x 96 of it
template <int GI, int GJ>
__global__ void __launch_bounds__(GI * GJ * 32, 1)
contract8K(const unsigned char* __restrict__ a8, const unsigned char* __restrict__ b8, const float* __restrict__ sa, const float* __restrict__ sb, __nv_bfloat16* __restrict__ out, int n, int np, int KB, int ni, int nj, int KT, int NKT) {
  constexpr int TI = 16 * GI, TJ = WJ * GJ, TH = GI * GJ * 32, ROWS = TI + TJ, ppr = KC / 16;
  extern __shared__ __align__(16) unsigned char sm[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, wi = warp % GI, wj = warp / GI;
  const int c = blockIdx.x / (ni * nj), i0 = ((blockIdx.x / nj) % ni) * TI, j0 = (blockIdx.x % nj) * TJ;
  float* sc = reinterpret_cast<float*>(sm + (size_t)2 * ROWS * LDS);
#pragma unroll 1
  for (int p = threadIdx.x; p < ROWS * NKT; p += TH) {
    const int r = p / NKT, t = p % NKT; const bool isA = r < TI; const int g = isA ? i0 + r : j0 + (r - TI);
    sc[r * MAXT + t] = g < n ? __ldg((isA ? sa : sb) + ((size_t)c * np + g) * NKT + t) : 0.f;
  }
  auto issue = [&](int ch, int st) {
#pragma unroll 1
    for (int p = threadIdx.x; p < ROWS * ppr; p += TH) {
      const int r = p / ppr, col = (p % ppr) * 16; const bool isA = r < TI; const int g = isA ? i0 + r : j0 + (r - TI);
      cpAsync16(sm + (size_t)(st * ROWS + r) * LDS + col, (isA ? a8 : b8) + ((size_t)c * np + (g < n ? g : 0)) * KB + ch * KC + col, g < n);
    }
    cpCommit();
  };
  issue(0, 0);
  const int g = lane >> 2, tig = lane & 3, r0 = wi * 16 + g, r1 = r0 + 8;
  const bool live = i0 + wi * 16 < n && j0 + wj * WJ < n;
  const int nch = KB / KC, cpt = KT / KC;
  float fo[NT][4]; int acc[NT][4];
#pragma unroll
  for (int t = 0; t < NT; ++t) { fo[t][0] = 0.f; fo[t][1] = 0.f; fo[t][2] = 0.f; fo[t][3] = 0.f; acc[t][0] = 0; acc[t][1] = 0; acc[t][2] = 0; acc[t][3] = 0; }
#pragma unroll 1
  for (int ch = 0; ch < nch; ++ch) {
    const int st = ch & 1;
    cpWait<0>();
    __syncthreads();
    if (ch + 1 < nch) issue(ch + 1, st ^ 1);
#ifdef STAGE_ONLY
    if (live && sm[threadIdx.x] == 77 && sc[0] == 3.f) {
#else
    if (live) {
#endif
      const unsigned char* As = sm + (size_t)st * ROWS * LDS; const unsigned char* Bs = As + (size_t)(TI + wj * WJ) * LDS;
#pragma unroll
      for (int ks = 0; ks < KC / 32; ++ks) {
        uint32_t fa[4];
        ldsm4(fa, As + (size_t)(wi * 16 + (lane & 15)) * LDS + ks * 32 + (lane >> 4) * 16);
#pragma unroll
        for (int nt = 0; nt < NT; nt += 2) {
          uint32_t vb[4];
          ldsm4(vb, Bs + (size_t)((nt + (lane >> 4)) * 8 + (lane & 7)) * LDS + ks * 32 + ((lane >> 3) & 1) * 16);
#ifndef NO_MMA
          ti8::mmaS8(acc[nt], fa, vb[0], vb[1]); ti8::mmaS8(acc[nt + 1], fa, vb[2], vb[3]);
#else
          acc[nt][0] += vb[0] ^ fa[0]; acc[nt + 1][0] += vb[2];
#endif
        }
      }
      if ((ch + 1) % cpt == 0) {
        const int kt = ch / cpt;
        const float sa0 = sc[r0 * MAXT + kt], sa1 = sc[r1 * MAXT + kt];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          const int jl = TI + wj * WJ + nt * 8 + tig * 2;
          const float sb0 = sc[jl * MAXT + kt], sb1 = sc[(jl + 1) * MAXT + kt];
          fo[nt][0] += ti8::fi(acc[nt][0]) * (sa0 * sb0); fo[nt][1] += ti8::fi(acc[nt][1]) * (sa0 * sb1);
          fo[nt][2] += ti8::fi(acc[nt][2]) * (sa1 * sb0); fo[nt][3] += ti8::fi(acc[nt][3]) * (sa1 * sb1);
          acc[nt][0] = 0; acc[nt][1] = 0; acc[nt][2] = 0; acc[nt][3] = 0;
        }
      }
    }
  }
  if (live) {
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int j = j0 + wj * WJ + nt * 8 + tig * 2;
      if (j >= np) continue;
#ifdef NO_STORE
      if (fo[nt][0] != 123.f) continue;
#endif
      if (i0 + r0 < n) *reinterpret_cast<__nv_bfloat162*>(out + ((size_t)c * np + i0 + r0) * np + j) = __floats2bfloat162_rn(fo[nt][0], fo[nt][1]);
      if (i0 + r1 < n) *reinterpret_cast<__nv_bfloat162*>(out + ((size_t)c * np + i0 + r1) * np + j) = __floats2bfloat162_rn(fo[nt][2], fo[nt][3]);
    }
  }
}
}  // namespace c8

int main(int argc, char** argv) {
  const int n = argc > 1 ? atoi(argv[1]) : 261, C = argc > 2 ? atoi(argv[2]) : 256, reps = 20;
  const int np = (n + 7) / 8 * 8, tiles = (n + 287) / 288, KT = ((n + tiles - 1) / tiles + 63) / 64 * 64, hT = (n + tiles - 1) / tiles, LD = KT * tiles + 16, KB = KT * tiles;
  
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
  const int GI = argc > 3 ? atoi(argv[3]) : 16, GJ = argc > 4 ? atoi(argv[4]) : 2, TI = 16 * GI, TJ = 96 * GJ;
  const int ni = (n + TI - 1) / TI, nj = (n + TJ - 1) / TJ;
  const size_t smem = (size_t)2 * (TI + TJ) * c8::LDS + (size_t)(TI + TJ) * 4 * c8::MAXT;
  printf("GI %d GJ %d: tile %d x %d, %d blocks, smem %zu, k-tiles %d of %d\n", GI, GJ, TI, TJ, C * ni * nj, smem, tiles, KT);
  auto run = [&] {
#define GO(gi, gj) if (GI == gi && GJ == gj) { cudaFuncSetAttribute(c8::contract8K<gi, gj>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem); c8::contract8K<gi, gj><<<(unsigned)(C * ni * nj), gi * gj * 32, smem, STREAM>>>(a, b, sa, sb, o, n, np, KB, ni, nj, KT, tiles); }
    GO(16, 2) GO(8, 4) GO(8, 2) GO(16, 1) GO(8, 1) GO(4, 2) GO(12, 2) GO(8, 3) GO(4, 4) GO(4, 1) GO(32, 1)
  };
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
