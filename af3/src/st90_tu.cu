// Separate translation unit for Hopper D=24 H=16 single-track attention (st90.cuh).
#define LF_ST90_TU 1
#include "tu_common.cuh"
#include "st90.cuh"

namespace st90 {

constexpr int D = 24, DP = 32, BQ = 64, BK = 64, NST = 3;
constexpr int BIAS_B = BQ * BK * 2;          // 8,192 B (SW128)
constexpr int KV_B   = BK * DP * 2;          // 4,096 B (SW64)
constexpr int STG    = BIAS_B + 2 * KV_B;    // 16,384 B
constexpr int BARS   = NST * STG;            // 49,152 B
constexpr int BYTES  = BARS + NST * 8 + 1024; // 50,200 B -> up to 4 CTAs/SM

struct Params {
  CUtensorMap mb;            // half pair logits [n][n][16], pre-scaled by log2e, SW128 {64,64,1}
  const half* qkvg;          // [n][4 * Wd], Wd = 16 * 24 = 384
  const float* qBias;        // [Wd]
  half* out;                 // [n][Wd]
  int n, heads;
  float scale, gateBias;
};

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
static __device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
static __device__ __forceinline__ __half2 asH2(uint32_t u) { return *reinterpret_cast<const __half2*>(&u); }
static __device__ __forceinline__ uint32_t asU32(__half2 h) { return *reinterpret_cast<const uint32_t*>(&h); }
static __device__ __forceinline__ uint32_t pack2(float a, float b) {
  uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(b), "f"(a)); return r;
}
static __device__ __forceinline__ uint32_t ex2h2(uint32_t x) {
  uint32_t r; asm("ex2.approx.f16x2 %0, %1;\n" : "=r"(r) : "r"(x)); return r;
}
static __device__ __forceinline__ void barInit(uint64_t* b, int n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(b)), "r"(n) : "memory");
}
static __device__ __forceinline__ void barExpect(uint64_t* b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(su(b)), "r"(bytes) : "memory");
}
static __device__ __forceinline__ void barWait(uint64_t* b, uint32_t ph) {
  asm volatile("{\n.reg .pred p;\nL_ST90_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra L_ST90_%=;\n}\n"
               :: "r"(su(b)), "r"(ph) : "memory");
}
static __device__ __forceinline__ void tma3(uint32_t dst, const CUtensorMap* m, uint64_t* b, int x, int y, int z) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes "
               "[%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(su(b)), "r"(x), "r"(y), "r"(z) : "memory");
}
static __device__ __forceinline__ void ldsm4x(uint32_t (&r)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
static __device__ __forceinline__ uint64_t desc64(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)1 << 16) | ((uint64_t)32 << 32) | ((uint64_t)2 << 62);
}
static __device__ __forceinline__ void wgFence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
static __device__ __forceinline__ void wgCommit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
static __device__ __forceinline__ void wgWait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
template <int N> static __device__ __forceinline__ void fenceR(uint32_t (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+r"(a[i]) :: "memory");
}
static __device__ __forceinline__ void fenceR4(uint32_t* a) {
  asm volatile("" : "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3]) :: "memory");
}
template <int N> static __device__ __forceinline__ void fenceF(float (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}
static __device__ __forceinline__ void mmaS64(uint32_t* d, const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1, 1, 1, 0;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
                 "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
static __device__ __forceinline__ void mmaS48(uint32_t* d, const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f16.f16.f16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, 1, 1, 1, 0;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]),
                 "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
static __device__ __forceinline__ void mmaS32(uint32_t* d, const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f16.f16.f16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 1, 1, 1, 0;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
static __device__ __forceinline__ void mmaS16(uint32_t* d, const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f16.f16.f16 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, 1, 1, 1, 0;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
static __device__ __forceinline__ void mmaO32(float (&d)[16], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.f16.f16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1, 1, 1, 1;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
static __device__ __forceinline__ float sigmF(float x) {
  float t; asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x)); return fmaf(0.5f, t, 0.5f);
}
#endif

template <int LAST_W>
__global__ void __launch_bounds__(128, 4) st90K(const __grid_constant__ Params p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  static_assert(LAST_W == 16 || LAST_W == 32 || LAST_W == 48 || LAST_W == 64, "st90K LAST_W");
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (su(smem_raw) & 1023u)) & 1023u);
  const uint32_t smBase = su(smem);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + BARS);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3;
  const int n = p.n, Wd = p.heads * D, ld = 4 * Wd;
  const int tiles = (n + BK - 1) / BK;
  const int qt = (n + BQ - 1) / BQ;
  const int h = (int)blockIdx.x / qt;
  const int qTile = (int)blockIdx.x - h * qt;
  const int q0 = qTile * BQ;

  // One-time init of padded K[:,24..31]=0 and V[:,24..31]=1.0h across all 3 stages (SW64 chunk 3).
  if (tid < 64) {
    const int swCh = 3 ^ ((tid >> 1) & 3);
    const uint32_t rowOff = (uint32_t)(tid * 64 + (swCh << 4));
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    const uint4 o4 = make_uint4(0x3C003C00u, 0x3C003C00u, 0x3C003C00u, 0x3C003C00u);
#pragma unroll
    for (int s = 0; s < NST; ++s) {
      *reinterpret_cast<uint4*>(smem + s * STG + BIAS_B + rowOff) = z4;
      *reinterpret_cast<uint4*>(smem + s * STG + BIAS_B + KV_B + rowOff) = o4;
    }
  }
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) barInit(full + s, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();

  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");

  // Load Q[64][24] into registers qa[2][4], adding qBias and pre-scaling by scale * log2e.
  const float qs = p.scale * 1.4426950408889634f;
  const int r0 = q0 + warp * 16 + g, r1 = r0 + 8;
  auto loadQ2 = [&](int r, int c) __attribute__((always_inline)) -> uint32_t {
    if (r >= n || c >= D) return 0u;
    const float2 f = __half22float2(__ldg(reinterpret_cast<const __half2*>(p.qkvg + (size_t)r * ld + h * D + c)));
    float2 qb = p.qBias ? __ldg(reinterpret_cast<const float2*>(p.qBias + h * D + c)) : make_float2(0.f, 0.f);
    return pack2((f.x + qb.x) * qs, (f.y + qb.y) * qs);
  };
  uint32_t qa[2][4];
  qa[0][0] = loadQ2(r0, 2 * tig);      qa[0][1] = loadQ2(r1, 2 * tig);
  qa[0][2] = loadQ2(r0, 2 * tig + 8);  qa[0][3] = loadQ2(r1, 2 * tig + 8);
  qa[1][0] = loadQ2(r0, 16 + 2 * tig); qa[1][1] = loadQ2(r1, 16 + 2 * tig);
  qa[1][2] = 0u;                       qa[1][3] = 0u;

  const int idx0_r = tid / 3, idx0_c = tid - idx0_r * 3;
  const uint32_t sw0 = (uint32_t)(idx0_r * 64 + ((idx0_c ^ ((idx0_r >> 1) & 3)) << 4));
  const int idx1_r = (tid + 128) / 3, idx1_c = (tid + 128) - idx1_r * 3;
  const uint32_t sw1 = (uint32_t)(idx1_r * 64 + ((idx1_c ^ ((idx1_r >> 1) & 3)) << 4));

  auto issueStage = [&](int t) __attribute__((always_inline)) {
    const int s = t % NST;
    const uint32_t st = smBase + (uint32_t)(s * STG);
    const uint32_t stK = st + BIAS_B, stV = stK + KV_B;
    if (tid == 0) {
      barExpect(full + s, BIAS_B);
      tma3(st, &p.mb, full + s, t * BK, q0, h);
    }
    {
      const int j = t * BK + idx0_r;
      const int bytes = (j < n) ? 16 : 0;
      const half* kg = p.qkvg + (size_t)(j < n ? j : 0) * ld + Wd + h * D + idx0_c * 8;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(stK + sw0), "l"(kg), "r"(bytes) : "memory");
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(stV + sw0), "l"(kg + Wd), "r"(bytes) : "memory");
    }
    if (tid < 64) {
      const int j = t * BK + idx1_r;
      const int bytes = (j < n) ? 16 : 0;
      const half* kg = p.qkvg + (size_t)(j < n ? j : 0) * ld + Wd + h * D + idx1_c * 8;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(stK + sw1), "l"(kg), "r"(bytes) : "memory");
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(stV + sw1), "l"(kg + Wd), "r"(bytes) : "memory");
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };

  issueStage(0);
  if (tiles > 1) issueStage(1);

  float o[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) o[i] = 0.f;
  __half2 peaks = __float2half2_rn(-INFINITY), threshold{};
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;

  auto step = [&](int t, auto widthTag, auto lastTag) __attribute__((always_inline)) {
    constexpr int N = decltype(widthTag)::value;
    constexpr bool IS_LAST = decltype(lastTag)::value;
    const int s = t % NST;
    if (t + 2 < tiles) {
      if (t > 0) {
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncthreads();
      }
      issueStage(t + 2);
      asm volatile("cp.async.wait_group 2;\n" ::: "memory");
    } else if (t + 1 < tiles) {
      asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    barWait(full + s, (uint32_t)(t / NST) & 1u);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();

    const uint32_t st = smBase + (uint32_t)(s * STG);
    const uint32_t stK = st + BIAS_B, stV = stK + KV_B;

    uint32_t S[N / 4];
#pragma unroll
    for (int nb = 0; nb < N / 8; nb += 2) {
      uint32_t r4[4];
      ldsm4x(r4, st + brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4));
      S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
    }
    if constexpr (IS_LAST) {
#pragma unroll
      for (int nb = N / 8 - 2; nb < N / 8; ++nb) {
        const int jg = t * BK + nb * 8 + tig * 2;
        if (jg >= n)     { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u;     S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
        if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu)     | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu)     | 0xFC000000u; }
      }
    }

    fenceR(S);
    wgFence();
    const uint64_t dk0 = desc64(stK);
    if constexpr (N == 16)      { mmaS16(S, qa[0], dk0); mmaS16(S, qa[1], dk0 + 2ull); }
    else if constexpr (N == 32) { mmaS32(S, qa[0], dk0); mmaS32(S, qa[1], dk0 + 2ull); }
    else if constexpr (N == 48) { mmaS48(S, qa[0], dk0); mmaS48(S, qa[1], dk0 + 2ull); }
    else                        { mmaS64(S, qa[0], dk0); mmaS64(S, qa[1], dk0 + 2ull); }
    wgCommit();
    wgWait0();
    fenceR(S);

    __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
    for (int nb = 1; nb < N / 8; ++nb) { x0 = __hmax2(x0, asH2(S[2 * nb])); x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
    if (t == 0 || __any_sync(~0u, __hgt2_mask(x0, __low2half2(threshold)) | __hgt2_mask(x1, __high2half2(threshold)))) {
      __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
      both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
      both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
      both = __hmax2(both, peaks);
      const float2 nf = __half22float2(both);
      if (t > 0) {
        const float2 of = __half22float2(peaks);
        const float c0 = exp2f(of.x - nf.x), c1 = exp2f(of.y - nf.y);
#pragma unroll
        for (int j = 0; j < 16; j += 4) { o[j] *= c0; o[j + 1] *= c0; o[j + 2] *= c1; o[j + 3] *= c1; }
      }
      threshold = __halves2half2(__float2half_rd(nf.x + 8.f), __float2half_rd(nf.y + 8.f));
      peaks = both;
    }

    const __half2 p0 = __low2half2(peaks), p1 = __high2half2(peaks);
    fenceF(o);
#pragma unroll
    for (int kk = 0; kk < N / 16; ++kk) {
      S[4 * kk + 0] = ex2h2(asU32(__hsub2(asH2(S[4 * kk + 0]), p0)));
      S[4 * kk + 2] = ex2h2(asU32(__hsub2(asH2(S[4 * kk + 2]), p0)));
      S[4 * kk + 1] = ex2h2(asU32(__hsub2(asH2(S[4 * kk + 1]), p1)));
      S[4 * kk + 3] = ex2h2(asU32(__hsub2(asH2(S[4 * kk + 3]), p1)));
      fenceR4(S + 4 * kk);
      wgFence();
      mmaO32(o, S + 4 * kk, desc64(stV + (uint32_t)(kk * 1024)));
    }
    wgCommit();
    wgWait0();
    fenceF(o);
  };

#pragma unroll 1
  for (int t = 0; t < tiles - 1; ++t) step(t, std::integral_constant<int, BK>{}, std::false_type{});
  step(tiles - 1, std::integral_constant<int, LAST_W>{}, std::true_type{});

  const float inv0 = 1.f / o[12], inv1 = 1.f / o[14];
#pragma unroll
  for (int nb = 0; nb < 3; ++nb) {
    const int c = nb * 8 + 2 * tig;
    if (r0 < n) {
      const float2 ov = __half22float2(__floats2half2_rn(o[4 * nb] * inv0, o[4 * nb + 1] * inv0));
      const float2 gv = __half22float2(__ldg(reinterpret_cast<const __half2*>(p.qkvg + (size_t)r0 * ld + 3 * Wd + h * D + c)));
      *reinterpret_cast<__half2*>(p.out + (size_t)r0 * Wd + h * D + c) =
          __floats2half2_rn(ov.x * sigmF(gv.x + p.gateBias), ov.y * sigmF(gv.y + p.gateBias));
    }
    if (r1 < n) {
      const float2 ov = __half22float2(__floats2half2_rn(o[4 * nb + 2] * inv1, o[4 * nb + 3] * inv1));
      const float2 gv = __half22float2(__ldg(reinterpret_cast<const __half2*>(p.qkvg + (size_t)r1 * ld + 3 * Wd + h * D + c)));
      *reinterpret_cast<__half2*>(p.out + (size_t)r1 * Wd + h * D + c) =
          __floats2half2_rn(ov.x * sigmF(gv.x + p.gateBias), ov.y * sigmF(gv.y + p.gateBias));
    }
  }
#endif
}

void tu_run(const half* qkvg, const float* qBias, const half* pl, size_t plHead, half* out,
            int n, int heads, float scale, float gateBias, cudaStream_t stream, bool usePdl) {
  Params p{};
  const auto bL2 = n <= 1024 ? CU_TENSOR_MAP_L2_PROMOTION_L2_256B : CU_TENSOR_MAP_L2_PROMOTION_NONE;
  {
    const cuuint64_t dims[3] = { (cuuint64_t)n, (cuuint64_t)n, (cuuint64_t)heads };
    const cuuint64_t strides[2] = { (cuuint64_t)n * 2, (cuuint64_t)plHead * 2 };
    const cuuint32_t box[3] = { 64u, 64u, 1u }, es[3] = { 1u, 1u, 1u };
    CUresult r = lf_tu::tmaEncoder()(&p.mb, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 3, const_cast<half*>(pl),
                                     dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                     CU_TENSOR_MAP_SWIZZLE_128B, bL2, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r != CUDA_SUCCESS) { fprintf(stderr, "st90: cuTensorMapEncodeTiled err %d\n", (int)r); exit(1); }
  }
  p.qkvg = qkvg; p.qBias = qBias; p.out = out;
  p.n = n; p.heads = heads; p.scale = scale; p.gateBias = gateBias;
  const int qt = (n + BQ - 1) / BQ;
  const int last = (n - 1) % BK + 1;
  auto go = [&](auto lwTag) {
    auto kernel = st90K<decltype(lwTag)::value>;
    static LF_TLS bool ready = false;
    lf_tu::setSmemOnce(kernel, ready, (size_t)BYTES, "st90::st90K");
    lf_tu::launchPdl(kernel, dim3((unsigned)(heads * qt)), dim3(128), (size_t)BYTES, stream, usePdl, p);
  };
  if (last <= 16)      go(std::integral_constant<int, 16>{});
  else if (last <= 32) go(std::integral_constant<int, 32>{});
  else if (last <= 48) go(std::integral_constant<int, 48>{});
  else                 go(std::integral_constant<int, 64>{});
}

}  // namespace st90
