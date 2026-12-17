#pragma once
// AF3 token transformer, adapted from NEON 0c253fd9.
// The producer streams X and W into four slots. Each of three consumer
// warpgroups owns 64 rows. A 256-wide projection produces 128 channels
// after SwiGLU. Keep the two halves of each gate/value pair in one lane.
namespace upsw90 {
struct UpParams {
  CUtensorMap tmX, tmW;
  int T, Hd, mTiles, numTiles;
  half* out;
};
__device__ __forceinline__ void pp_bar_sync(int id, int n) { __syncwarp(); asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void pp_bar_arrive(int id, int n) { __syncwarp(); asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ uint32_t sv_h2(uint32_t x2, uint32_t v2) {
  uint32_t h2, th, sl, r2;
  asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h2) : "r"(x2), "r"(0x38003800u));
  asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th) : "r"(h2));
  asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(sl) : "r"(h2), "r"(th));
  asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r2) : "r"(sl), "r"(v2));
#ifdef LF_CHECK_SWIGLU
  // Probe-only. A saturated gate can hide an overflow in its sigmoid.
  auto invalid = [](uint32_t x) {
    return (x & 0x7c00u) == 0x7c00u || (x & 0x7c000000u) == 0x7c000000u;
  };
  if (invalid(x2) || invalid(v2) || invalid(r2)) asm volatile("trap;");
#endif
  return r2;
}
template<int SD>
__device__ __forceinline__ void wgmma_ss_n256k16_f16h(uint32_t (&d)[64], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n256k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 0, 1, 1, 0, 0;\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),
        "=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15]),
        "=r"(d[16]),"=r"(d[17]),"=r"(d[18]),"=r"(d[19]),"=r"(d[20]),"=r"(d[21]),"=r"(d[22]),"=r"(d[23]),
        "=r"(d[24]),"=r"(d[25]),"=r"(d[26]),"=r"(d[27]),"=r"(d[28]),"=r"(d[29]),"=r"(d[30]),"=r"(d[31]),
        "=r"(d[32]),"=r"(d[33]),"=r"(d[34]),"=r"(d[35]),"=r"(d[36]),"=r"(d[37]),"=r"(d[38]),"=r"(d[39]),
        "=r"(d[40]),"=r"(d[41]),"=r"(d[42]),"=r"(d[43]),"=r"(d[44]),"=r"(d[45]),"=r"(d[46]),"=r"(d[47]),
        "=r"(d[48]),"=r"(d[49]),"=r"(d[50]),"=r"(d[51]),"=r"(d[52]),"=r"(d[53]),"=r"(d[54]),"=r"(d[55]),
        "=r"(d[56]),"=r"(d[57]),"=r"(d[58]),"=r"(d[59]),"=r"(d[60]),"=r"(d[61]),"=r"(d[62]),"=r"(d[63])
      : "l"(da), "l"(db));
  } else {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n256k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
        "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
        "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),
        "+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31]),
        "+r"(d[32]),"+r"(d[33]),"+r"(d[34]),"+r"(d[35]),"+r"(d[36]),"+r"(d[37]),"+r"(d[38]),"+r"(d[39]),
        "+r"(d[40]),"+r"(d[41]),"+r"(d[42]),"+r"(d[43]),"+r"(d[44]),"+r"(d[45]),"+r"(d[46]),"+r"(d[47]),
        "+r"(d[48]),"+r"(d[49]),"+r"(d[50]),"+r"(d[51]),"+r"(d[52]),"+r"(d[53]),"+r"(d[54]),"+r"(d[55]),
        "+r"(d[56]),"+r"(d[57]),"+r"(d[58]),"+r"(d[59]),"+r"(d[60]),"+r"(d[61]),"+r"(d[62]),"+r"(d[63])
      : "l"(da), "l"(db));
  }
}
template<int ST>
__global__ void __launch_bounds__(512, 1)
upSwigluF16_192x256WsPersistK(const __grid_constant__ UpParams p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BM = 192, BN = 256, BK = 64, HALF = 128;
  constexpr int AB = BM * BK * 2, BB = BN * BK * 2, SB = AB + BB;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* full = reinterpret_cast<uint64_t*>(sm + ST * SB);
  uint64_t* empty = full + ST;

  const int tid = threadIdx.x, wg_all = tid >> 7, lane = tid & 31;
  constexpr int nch = 768 / BK;
  const int totalTiles = p.numTiles;

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tmX), "l"(&p.tmW));
#pragma unroll
    for (int s = 0; s < ST; ++s) { mbar_init(full + s, 1); mbar_init(empty + s, 12); }
    fence_barrier_init();
  }
  __syncthreads();

  if (wg_all == 0) {
    if (tid >= 32) return;
    unsigned el;
    asm volatile("{ .reg .pred p; elect.sync _|p, 0xffffffff; selp.u32 %0, 1, 0, p; }\n" : "=r"(el));
    if (el) {
      int u = 0;
      for (int tile = (int)blockIdx.x; tile < totalTiles; tile += (int)gridDim.x) {
        const int nt = tile / p.mTiles, mt = tile - nt * p.mTiles;
        const int m0 = mt * BM, n0 = nt * BN;
        if (u == 0) {
          if (nch > 0) {
            mbar_expect(full + 0, SB);
            tma_load_2d(sB,                &p.tmW, full + 0, 0, n0);
            tma_load_2d(sB + 128 * BK * 2, &p.tmW, full + 0, 0, n0 + 128);
          }
          // The weight is immutable. Wait before the first activation load.
          diffpdl::depend();

          if (nch > 0) {
            tma_load_2d(sA,               &p.tmX, full + 0, 0, m0);
            tma_load_2d(sA + 96 * BK * 2, &p.tmX, full + 0, 0, m0 + 96);
            ++u;
          }
#pragma unroll
          for (int s = 1; s < ST; ++s) {
            if (s < nch) {
              mbar_expect(full + s, SB);
              tma_load_2d(sB + s * BB,                &p.tmW, full + s, s * BK, n0);
              tma_load_2d(sB + s * BB + 128 * BK * 2, &p.tmW, full + s, s * BK, n0 + 128);
              tma_load_2d(sA + s * AB,                &p.tmX, full + s, s * BK, m0);
              tma_load_2d(sA + s * AB + 96 * BK * 2,  &p.tmX, full + s, s * BK, m0 + 96);
              ++u;
            }
          }
#pragma unroll 1
          for (int ch = ST; ch < nch; ++ch, ++u) {
            const int s = u % ST;
            mbar_wait(empty + s, ((u / ST) - 1) & 1);
            mbar_expect(full + s, SB);
            tma_load_2d(sA + s * AB,                &p.tmX, full + s, ch * BK, m0);
            tma_load_2d(sA + s * AB + 96 * BK * 2,  &p.tmX, full + s, ch * BK, m0 + 96);
            tma_load_2d(sB + s * BB,                &p.tmW, full + s, ch * BK, n0);
            tma_load_2d(sB + s * BB + 128 * BK * 2, &p.tmW, full + s, ch * BK, n0 + 128);
          }
        } else {
#pragma unroll 1
          for (int ch = 0; ch < nch; ++ch, ++u) {
            const int s = u % ST;
            if (u >= ST) { mbar_wait(empty + s, ((u / ST) - 1) & 1); }
            mbar_expect(full + s, SB);
            tma_load_2d(sA + s * AB,                &p.tmX, full + s, ch * BK, m0);
            tma_load_2d(sA + s * AB + 96 * BK * 2,  &p.tmX, full + s, ch * BK, m0 + 96);
            tma_load_2d(sB + s * BB,                &p.tmW, full + s, ch * BK, n0);
            tma_load_2d(sB + s * BB + 128 * BK * 2, &p.tmW, full + s, ch * BK, n0 + 128);
          }
        }
      }
    }
    return;
  }

  if ((int)blockIdx.x >= totalTiles) return;
  const int cw = __shfl_sync(~0u, wg_all - 1, 0), wiw = (tid >> 5) & 3;
  const int g = lane >> 2, tig = lane & 3;
  const uint32_t sA_u = smem_u32(sA) + (uint32_t)cw * (uint32_t)(64 * BK * 2);
  const uint32_t sB_u = smem_u32(sB);
  const int myBar = 1 + cw, nxtBar = 1 + (cw == 2 ? 0 : cw + 1);
  if (cw != 0) pp_bar_sync(myBar, 256);
  int u = 0;
  const int nPairs = nch >> 1;
  for (int tile = (int)blockIdx.x; tile < totalTiles; tile += (int)gridDim.x) {
    const bool hasNext = (tile + (int)gridDim.x) < totalTiles;
    const int nt = tile / p.mTiles, mt = tile - nt * p.mTiles;
    const int m0 = mt * BM, c0 = nt * HALF;
    uint32_t accH[64];
    auto issueH = [&](int s, auto sdTag) {
      constexpr int SD = decltype(sdTag)::value;
      const uint32_t a0 = sA_u + (uint32_t)(s * AB), b0 = sB_u + (uint32_t)(s * BB);
      const uint64_t da = desc_sw128(a0), db = desc_sw128(b0);
      wgmma_fence();
      wgmma_ss_n256k16_f16h<SD>(accH, da,        db);
      wgmma_ss_n256k16_f16h<1> (accH, da + 2ull, db + 2ull);
      wgmma_ss_n256k16_f16h<1> (accH, da + 4ull, db + 4ull);
      wgmma_ss_n256k16_f16h<1> (accH, da + 6ull, db + 6ull);
      wgmma_commit();
    };
    auto storeTileH = [&]() {
      const int r0 = m0 + cw * 64 + wiw * 16 + g, r1 = r0 + 8;
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const int row = side ? r1 : r0, o = side ? 1 : 0;
        if (row < p.T) {
          half* dst = p.out + (size_t)row * p.Hd + c0 + tig * 8;
#pragma unroll
          for (int gg = 0; gg < 4; ++gg) {
            const int b = gg * 16, v = b + 8;
            *reinterpret_cast<uint4*>(dst + gg * 32) = make_uint4(
                sv_h2(accH[b+o+0], accH[v+o+0]),
                sv_h2(accH[b+o+2], accH[v+o+2]),
                sv_h2(accH[b+o+4], accH[v+o+4]),
                sv_h2(accH[b+o+6], accH[v+o+6]));
          }
        }
      }
    };
    auto pairBody = [&](auto sdTag, const int pr) {
      const int s0 = u % ST, p0 = (u / ST) & 1; ++u;
      mbar_wait(full + s0, p0);
      issueH(s0, sdTag);
      const int s1 = u % ST, p1 = (u / ST) & 1; ++u;
      mbar_wait(full + s1, p1);
      issueH(s1, std::integral_constant<int, 1>{});
      wgmma_wait1();
      if (lane == 0) { mbar_arrive(empty + s0); }
      if (pr + 1 < nPairs) {
        pp_bar_arrive(nxtBar, 256);
        wgmma_wait0();
        if (lane == 0) { mbar_arrive(empty + s1); }
        pp_bar_sync(myBar, 256);
      } else {
        if (cw < 2 || hasNext) { pp_bar_arrive(nxtBar, 256); }
        wgmma_wait0();
        if (lane == 0) { mbar_arrive(empty + s1); }
        storeTileH();
        if (hasNext) { pp_bar_sync(myBar, 256); }
      }
    };
    if (nPairs > 0) pairBody(std::integral_constant<int, 0>{}, 0);
    for (int pr = 1; pr < nPairs; ++pr) pairBody(std::integral_constant<int, 1>{}, pr);
  }
#endif
}
inline void runF16_192x256(const half* x, const half* wPerm32, half* out, int T) {
  constexpr int K = 768, Hd = 1536;
  constexpr int BM = 192, BN = 256, BK = 64, ST = 4, HALF = 128;
  constexpr int smem = ST * (BM * BK * 2 + BN * BK * 2) + 128;
  static_assert(smem <= 232448, "upSwigluF16_192x256WsPersistK smem");
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  UpParams p{};
  makeMap2D128F16(&p.tmX, x, T, K, 96, BK);
  makeMap2D128F16(&p.tmW, wPerm32, 2 * Hd, K, 128, BK);
  p.out = out; p.T = T; p.Hd = Hd;
  p.mTiles = (T + BM - 1) / BM; p.numTiles = p.mTiles * (Hd / HALF);
  static LF_TLS bool attr = false;
  if (!attr) { CK(cudaFuncSetAttribute(upSwigluF16_192x256WsPersistK<ST>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attr = true; }
  diffpdl::launch(diffpdl::Up, upSwigluF16_192x256WsPersistK<ST>, dim3((unsigned)std::min(p.numTiles, sms)), 512, smem, p);
}
// Each lane writes four adjacent half2 values from a 32-channel group.
__global__ void permuteUpK(const half* __restrict__ w, half* __restrict__ dst) {
  constexpr int K = 768, Hd = 1536, parts = 2;
  const size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t tot = (size_t)parts * Hd * K;
  if (e >= tot) return;
  const int row = (int)(e / (size_t)K);
  const int k   = (int)(e - (size_t)row * K);
  const int t = row / (32 * parts), sub = row - t * (32 * parts);
  const int r32 = sub & 31;
  const int p32 = (((r32 & 6) << 2) | ((r32 >> 3) << 1) | (r32 & 1));
  const int col = (sub >> 5) * Hd + t * 32 + p32;
  dst[e] = w[(size_t)k * (parts * Hd) + col];
}

inline LF_TLS bool wsEnabled = false;
inline const half* packWs(const half* w) {
  static LF_TLS std::map<const half*, half*> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { cache.clear(); }); hooked = true; }
  auto& dst = cache[w];
  if (!dst) {
    constexpr int size = 768 * 3072;
    dst = wpool<half>(size);
    permuteUpK<<<size / 256, 256, 0, STREAM>>>(w, dst);
  }
  return dst;
}
} // namespace upsw90
