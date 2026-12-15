// A row-resident pair attention: a block per (grid row, head) keeps the row's K and V in shared memory for all its
// queries; each warp walks its own 32-query groups with the bias read from L2 straight into its score registers
// (keys permuted within a 32-key tile so a thread's 8 bias halves are one 16-byte load). No barrier in the loop.
//   nvcc -std=c++17 -arch=sm_80 -O3 --default-stream per-thread -Iaf3/src dev/probes/a100-pair-attention-row-resident.cu -o /tmp/fres -lcublas -lcublasLt -ldl && /tmp/fres [n=261] [heads=4]
#include "common.cuh"
#include "flash.cuh"
#ifndef ABL
#define ABL 0
#endif

__device__ __forceinline__ int rphys(int nt, int nn) { return (nn >> 1) * 8 + nt * 2 + (nn & 1); }

template <int W, bool SPEC = true, bool ACC16 = true>
__global__ void __launch_bounds__(W * 32, 12 / W) flashRes(const half* __restrict__ qkvg, const half* __restrict__ bias,
    int biasStride, half* __restrict__ out, int n, int heads, float scale) {
  constexpr int D = 32, MT = 2;
  extern __shared__ __align__(16) unsigned char smem[];
  const int h = blockIdx.x; const size_t row = blockIdx.y;
  const int Wd = heads * D, W4 = 4 * Wd, npad = (n + 31) & ~31, tiles = npad / 32;
  half* K = (half*)smem; half* V = K + (size_t)npad * D;
  const half* base = qkvg + row * (size_t)n * W4 + h * D;
  for (int u = threadIdx.x; u < npad * 4; u += W * 32) {
    const int j = u >> 2, c = (u & 3) * 8; const bool ok = j < n;
    const half* s = ok ? base + (size_t)j * W4 + Wd + c : base;
    cpAsync16(K + fa2Kv<D>(j, c), s, ok);
    cpAsync16(V + fa2Kv<D>(j, c), s + Wd, ok);
  }
  cpCommit(); cpWait<0>(); __syncthreads();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const half* biasHead = bias + (size_t)h * n * biasStride;
  const int groups = (n + 31) / 32;
  for (int grp = warp; grp < groups; grp += W) {
    const int q0 = grp * 32;
    auto q2 = [&](int i, int e) -> uint32_t {
      if (i >= n) return 0u;
      float2 f = __half22float2(*reinterpret_cast<const half2*>(base + (size_t)i * W4 + e));
      return pack2(f.x * scale * LOG2E, f.y * scale * LOG2E);
    };
    auto ib = [&](int mt) { return q0 + mt * 16 + g; };
    uint32_t qa[MT][2][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int e = ks * 16 + tig * 2;
        qa[mt][ks][0] = q2(ib(mt), e); qa[mt][ks][1] = q2(ib(mt) + 8, e);
        qa[mt][ks][2] = q2(ib(mt), e + 8); qa[mt][ks][3] = q2(ib(mt) + 8, e + 8);
      }
    // the bias of tile t for rows g and g + 8 of each m-tile: keys t 32 + tig 8 .. + 8, one uint4 a row
    auto ldBias = [&](int t, uint4 (&bb)[MT][2]) {
      const int j0 = t * 32 + tig * 8;
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          const int i = ib(mt) + r * 8;
          if (ABL == 1) { bb[mt][r] = make_uint4(0x3C003C00u, 0x3C003C00u, 0x3C003C00u, 0x3C003C00u); continue; }
          if (i < n && j0 + 8 <= biasStride) bb[mt][r] = __ldg(reinterpret_cast<const uint4*>(biasHead + (size_t)i * biasStride + j0));
          else {
            alignas(16) half tmp[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) tmp[k] = (i < n && j0 + k < n) ? biasHead[(size_t)i * biasStride + j0 + k] : __float2half(0.f);
            bb[mt][r] = *reinterpret_cast<uint4*>(tmp);
          }
        }
    };
    using OA = std::conditional_t<ACC16, uint32_t, float>;
    OA o[MT][D / 8][ACC16 ? 2 : 4] = {};
    float mx[MT][2], lsum0[MT] = {}, lsum2[MT] = {};
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) mx[mt][0] = mx[mt][1] = -INFINITY;
    uint4 bc[MT][2], bn[MT][2];
    ldBias(0, bc);
    for (int tile = 0; tile < tiles; ++tile) {
      if (tile + 1 < tiles) ldBias(tile + 1, bn);
      uint32_t sh[MT][4][2];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        sh[mt][0][0] = bc[mt][0].x; sh[mt][1][0] = bc[mt][0].y; sh[mt][2][0] = bc[mt][0].z; sh[mt][3][0] = bc[mt][0].w;
        sh[mt][0][1] = bc[mt][1].x; sh[mt][1][1] = bc[mt][1].y; sh[mt][2][1] = bc[mt][1].z; sh[mt][3][1] = bc[mt][1].w;
      }
      if (tile == tiles - 1 && npad != n) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            const int jg = tile * 32 + tig * 8 + nt * 2;
            if (jg >= n) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFF0000u) | 0xFC00u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFF0000u) | 0xFC00u; }
            if (jg + 1 >= n) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u; }
          }
      }
      const half* Kt = K + (size_t)tile * 32 * D; const half* Vt = V + (size_t)tile * 32 * D;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        uint32_t kb[4];
        ldsm4(kb, Kt + fa2Kv<D>(rphys(nt, lane & 7), (lane >> 3) * 8));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) { mma16816h(sh[mt][nt], qa[mt][0], kb[0], kb[1]); mma16816h(sh[mt][nt], qa[mt][1], kb[2], kb[3]); }
      }
      __half2 hn[MT][2]; float t0_[MT], t1_[MT];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        __half2 x0 = asH2(sh[mt][0][0]), x1 = asH2(sh[mt][0][1]);
#pragma unroll
        for (int nt = 1; nt < 4; ++nt) { x0 = __hmax2(x0, asH2(sh[mt][nt][0])); x1 = __hmax2(x1, asH2(sh[mt][nt][1])); }
        t0_[mt] = fmaxf(__low2float(x0), __high2float(x0)); t1_[mt] = fmaxf(__low2float(x1), __high2float(x1));
      }
      bool full = true;
      if constexpr (SPEC) {
        if (tile > 0) {
          bool over = false;
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) over |= t0_[mt] > mx[mt][0] + 8.f || t1_[mt] > mx[mt][1] + 8.f;
          full = __any_sync(~0u, over);
          if (!full) {
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) { hn[mt][0] = __float2half2_rn(mx[mt][0] + (ACC16 ? 8.f : 0.f)); hn[mt][1] = __float2half2_rn(mx[mt][1] + (ACC16 ? 8.f : 0.f)); }
          }
        }
      }
      if (full) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          float t0 = t0_[mt], t1 = t1_[mt];
          t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 1)); t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 2));
          t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 1)); t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 2));
          if (tile == 0) {
            float n0 = __half2float(__float2half(t0)), n1 = __half2float(__float2half(t1));
            mx[mt][0] = n0; mx[mt][1] = n1;
            hn[mt][0] = __float2half2_rn(n0 + (ACC16 ? 8.f : 0.f)); hn[mt][1] = __float2half2_rn(n1 + (ACC16 ? 8.f : 0.f));
          } else {
            float n0 = __half2float(__float2half(fmaxf(mx[mt][0], t0))), n1 = __half2float(__float2half(fmaxf(mx[mt][1], t1)));
            float c0 = exp2f(mx[mt][0] - n0), c1 = exp2f(mx[mt][1] - n1);
            mx[mt][0] = n0; mx[mt][1] = n1;
            if constexpr (ACC16) {
              const __half2 h0 = __float2half2_rn(c0), h1 = __float2half2_rn(c1);
#pragma unroll
              for (int et = 0; et < D / 8; ++et) { o[mt][et][0] = asU32(__hmul2(asH2(o[mt][et][0]), h0)); o[mt][et][1] = asU32(__hmul2(asH2(o[mt][et][1]), h1)); }
            } else {
#pragma unroll
              for (int et = 0; et < D / 8; ++et) { o[mt][et][0] *= c0; o[mt][et][1] *= c0; o[mt][et][2] *= c1; o[mt][et][3] *= c1; }
            }
            lsum0[mt] *= c0; lsum2[mt] *= c1;
            hn[mt][0] = __float2half2_rn(n0 + (ACC16 ? 8.f : 0.f)); hn[mt][1] = __float2half2_rn(n1 + (ACC16 ? 8.f : 0.f));
          }
        }
      }
#pragma unroll
      for (int t = 0; t < 2; ++t) {
        uint32_t pa[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          pa[mt][0] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t][0]), hn[mt][0])));
          pa[mt][1] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t][1]), hn[mt][1])));
          pa[mt][2] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t + 1][0]), hn[mt][0])));
          pa[mt][3] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t + 1][1]), hn[mt][1])));
          mma16816_lsum(lsum0[mt], lsum2[mt], pa[mt], ONES_H2, ONES_H2);
        }
#pragma unroll
        for (int et = 0; et < D / 8; et += 2) {
          uint32_t vb[4];
          ldsm4t(vb, Vt + fa2Kv<D>(rphys(2 * t + ((lane >> 3) & 1), lane & 7), (et + (lane >> 4)) * 8));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            if constexpr (ACC16) { mma16816h(o[mt][et], pa[mt], vb[0], vb[1]); mma16816h(o[mt][et + 1], pa[mt], vb[2], vb[3]); }
            else { mma16816(o[mt][et], pa[mt], vb[0], vb[1]); mma16816(o[mt][et + 1], pa[mt], vb[2], vb[3]); }
          }
        }
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) { bc[mt][0] = bn[mt][0]; bc[mt][1] = bn[mt][1]; }
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const float inv0 = 1.f / lsum0[mt], inv1 = 1.f / lsum2[mt];
      const int i0 = ib(mt), i1 = i0 + 8;
#pragma unroll
      for (int et = 0; et < D / 8; ++et) {
        const int e = et * 8 + tig * 2;
        float o0, o1, o2, o3;
        if constexpr (ACC16) {
          const float2 f0 = __half22float2(asH2(o[mt][et][0])), f1 = __half22float2(asH2(o[mt][et][1]));
          o0 = f0.x; o1 = f0.y; o2 = f1.x; o3 = f1.y;
        } else { o0 = o[mt][et][0]; o1 = o[mt][et][1]; o2 = o[mt][et][2]; o3 = o[mt][et][3]; }
        if (i0 < n) {
          const float2 a = __half22float2(*reinterpret_cast<const half2*>(base + (size_t)i0 * W4 + 3 * Wd + e));
          *reinterpret_cast<half2*>(out + (row * n + i0) * Wd + h * D + e) = __floats2half2_rn(o0 * inv0 * sigm(a.x), o1 * inv0 * sigm(a.y));
        }
        if (i1 < n) {
          const float2 b = __half22float2(*reinterpret_cast<const half2*>(base + (size_t)i1 * W4 + 3 * Wd + e));
          *reinterpret_cast<half2*>(out + (row * n + i1) * Wd + h * D + e) = __floats2half2_rn(o2 * inv1 * sigm(b.x), o3 * inv1 * sigm(b.y));
        }
      }
    }
  }
}
template <int W> void flashResRun(const half* qkvg, const half* bias, int stride, half* out, int n, int heads, size_t rows, float scale) {
  const int bytes = ((n + 31) & ~31) * 32 * 2 * 2;
  static bool attr = false;
  if (!attr) { smemAttr((flashRes<W>), 100 * 1024); attr = true; }
  flashRes<W><<<dim3(heads, (unsigned)rows), W * 32, bytes, STREAM>>>(qkvg, bias, stride, out, n, heads, scale);
}

int main(int argc, char** argv) {
  const int n = argc > 1 ? atoi(argv[1]) : 261, heads = argc > 2 ? atoi(argv[2]) : 4, reps = argc > 3 ? atoi(argv[3]) : 20;
  const int stride = (n + 7) / 8 * 8, Wd = heads * 32; const size_t rows = n;
  CK(cudaStreamCreate(&STREAM));
  const size_t QN = rows * n * 4 * Wd, BN = (size_t)heads * n * stride, ON = rows * n * Wd;
  std::vector<half> hq(QN), hb(BN);
  uint64_t s = 7; auto rnd = [&] { s = s * 6364136223846793005ull + 1442695040888963407ull; return (s >> 40) / 16777216.f - 0.5f; };
  for (auto& v : hq) v = __float2half(2.f * rnd());
  for (auto& v : hb) v = __float2half(4.f * rnd());
  half *q, *b, *o1, *o2;
  CK(cudaMalloc(&q, QN * 2)); CK(cudaMalloc(&b, BN * 2)); CK(cudaMalloc(&o1, ON * 2)); CK(cudaMalloc(&o2, ON * 2));
  CK(cudaMemcpy(q, hq.data(), QN * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(b, hb.data(), BN * 2, cudaMemcpyHostToDevice));
  CK(cudaMemset(o1, 0, ON * 2)); CK(cudaMemset(o2, 0, ON * 2));
  const float scale = 1.f / sqrtf(32.f);
  auto ref = [&] { flashGrid2RRun<32, 2, 48, 2, 2, false, false, half, true, true>(q, b, stride, o1, n, heads, rows, scale, nullptr); };
  auto r3 = [&] { flashResRun<3>(q, b, stride, o2, n, heads, rows, scale); };
  auto r4 = [&] { flashResRun<4>(q, b, stride, o2, n, heads, rows, scale); };
  ref(); r3(); CK(cudaStreamSynchronize(STREAM)); CK(cudaGetLastError());
  std::vector<half> a(ON), c(ON); CK(cudaMemcpy(a.data(), o1, ON * 2, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(c.data(), o2, ON * 2, cudaMemcpyDeviceToHost));
  // host f32 reference on a few rows
  double e1 = 0, e2 = 0, nr = 0, d12 = 0, n12 = 0;
  for (size_t k = 0; k < ON; ++k) { double x = __half2float(a[k]), y = __half2float(c[k]); d12 += (x - y) * (x - y); n12 += x * x; }
  for (size_t r : {(size_t)0, rows / 2, rows - 1}) for (int h = 0; h < heads; ++h) for (int i = 0; i < n; i += 7) {
    std::vector<double> p(n); double m = -1e30;
    const half* qb = hq.data() + (r * n + i) * 4 * Wd + h * 32;
    for (int j = 0; j < n; ++j) {
      const half* kb = hq.data() + (r * n + j) * 4 * Wd + Wd + h * 32; double d = 0;
      for (int e = 0; e < 32; ++e) d += (double)__half2float(qb[e]) * __half2float(kb[e]);
      p[j] = d * scale * LOG2E + __half2float(hb[(size_t)h * n * stride + (size_t)i * stride + j]); m = std::max(m, p[j]);
    }
    double l = 0; for (int j = 0; j < n; ++j) { p[j] = exp2(p[j] - m); l += p[j]; }
    for (int e = 0; e < 32; ++e) {
      double acc = 0; for (int j = 0; j < n; ++j) acc += p[j] * __half2float(hq[(r * n + j) * 4 * Wd + 2 * Wd + h * 32 + e]);
      double gg = __half2float(qb[3 * Wd + e]); double y = acc / l / (1 + exp(-gg));
      size_t k = (r * n + i) * Wd + h * 32 + e;
      e1 += pow(__half2float(a[k]) - y, 2); e2 += pow(__half2float(c[k]) - y, 2); nr += y * y;
    }
  }
  printf("n %d heads %d: relRMS vs f64 - flashGrid2R %.3e, flashRes %.3e; between them %.3e\n", n, heads, sqrt(e1 / nr), sqrt(e2 / nr), sqrt(d12 / n12));
  cudaEvent_t t0, t1; CK(cudaEventCreate(&t0)); CK(cudaEventCreate(&t1));
  auto tm = [&](auto f) { CK(cudaEventRecord(t0, STREAM)); for (int i = 0; i < reps; ++i) f(); CK(cudaEventRecord(t1, STREAM)); CK(cudaEventSynchronize(t1)); float ms; CK(cudaEventElapsedTime(&ms, t0, t1)); return ms * 1000 / reps; };
  float best[3] = {1e9, 1e9, 1e9};
  for (int round = 0; round < 5; ++round) { best[0] = std::min(best[0], tm(ref)); best[1] = std::min(best[1], tm(r3)); best[2] = std::min(best[2], tm(r4)); }
  printf("  us a call: flashGrid2R %.1f, flashRes<3> %.1f, flashRes<4> %.1f\n", best[0], best[1], best[2]);
}
