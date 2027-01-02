// Adapted from ORBIT C403 (warp-hopper 7a42ba92e). Only denoisegemm90_tu.cu
// includes this kernel, alongside its WGMMA helpers. The split driver's next
// operation takes floats, so each warp finishes the mean and broadcast here.
#pragma once

namespace dgemm90 {
struct OrbitMaps { CUtensorMap tmX, tmW; };
// tiles = {absolute first row, token begin, token end, unused} per blockIdx.x.
// spans = {absolute first row, active row count, token within sample, denominator}.
// Launch a (numTiles,3) grid with 384 threads and the existing 114816-byte allocation.
__global__ void __launch_bounds__(384,1)
orbitProjK(const __grid_constant__ OrbitMaps p, const int4* __restrict__ tiles,
           const int4* __restrict__ spans, const float* __restrict__ snProj, float* __restrict__ out) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BM = 192, BN = 256, BK = 64, AB = BM * BK * 2, BB = BN * BK * 2, SB = AB + BB;
  constexpr int ST = 2;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + ST * SB);
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  // Reserve the unused tail of the barrier area. A shared broadcast keeps the
  // descriptor out of the register file for the 128-float accumulator lifetime.
  volatile int* shape = reinterpret_cast<volatile int*>(sm + ST * SB + 64);
  if (tid == 0) *reinterpret_cast<int4*>(sm + ST * SB + 64) = __ldg(tiles + blockIdx.x);
  const int n0 = (int)blockIdx.y * BN;

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tmX), "l"(&p.tmW));
    mbar_init(bars + 0, 1);
    mbar_init(bars + 1, 1);
    fence_barrier_init();
    mbar_expect(bars + 0, SB);
    tma_load_2d(sB,                &p.tmW, bars + 0, 0, n0);
    tma_load_2d(sB + 128 * BK * 2, &p.tmW, bars + 0, 0, n0 + 128);
  }
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  if (tid == 0) {
    const int m0 = shape[0];
    tma_load_2d(sA,               &p.tmX, bars + 0, 0, m0);
    tma_load_2d(sA + 96 * BK * 2, &p.tmX, bars + 0, 0, m0 + 96);
  }
  if (tid == 32) {
    const int m0 = shape[0];
    mbar_expect(bars + 1, SB);
    tma_load_2d(sB + BB,                &p.tmW, bars + 1, BK, n0);
    tma_load_2d(sB + BB + 128 * BK * 2, &p.tmW, bars + 1, BK, n0 + 128);
    tma_load_2d(sA + AB,                &p.tmX, bars + 1, BK, m0);
    tma_load_2d(sA + AB + 96 * BK * 2,  &p.tmX, bars + 1, BK, m0 + 96);
  }

  const uint64_t dA0 = desc_sw128(smem_u32(sA) + (uint32_t)wg * (uint32_t)(64 * BK * 2));
  const uint64_t dB0 = desc_sw128(smem_u32(sB));
  float acc[128];
  auto mma4 = [&](auto sdTag, uint64_t dA, uint64_t dB) {
    constexpr int SD = decltype(sdTag)::value;
    wgmma_fence();
    wgmma_f16_n256<SD>(acc, dA,        dB);
    wgmma_f16_n256<1> (acc, dA + 2ull, dB + 2ull);
    wgmma_f16_n256<1> (acc, dA + 4ull, dB + 4ull);
    wgmma_f16_n256<1> (acc, dA + 6ull, dB + 6ull);
    wgmma_commit();
  };
  mbar_wait(bars + 0, 0);
  mma4(std::integral_constant<int,0>{}, dA0, dB0);
  mbar_wait(bars + 1, 0);
  mma4(std::integral_constant<int,1>{}, dA0 + (AB >> 4), dB0 + (BB >> 4));
  wgmma_wait<0>();
  // All three warpgroups must release A and B before any warp writes the tile.
  __syncthreads();

  // The 36-vector stride offsets the second four-lane store by four banks of
  // uint4s. It also gives each full-warp reduction a contiguous aligned row.
  constexpr int LD = BN / 8 + 4;
  static_assert(BM * LD * sizeof(uint4) <= ST * SB, "staging overlaps the mbarriers");
  uint4* buf = reinterpret_cast<uint4*>(sm);
  const int g = lane >> 2, tig = lane & 3;
#pragma unroll
  for (int side = 0; side < 2; ++side) {
    const int r = wg * 64 + wiw * 16 + g + side * 8;
#pragma unroll
    for (int gg = 0; gg < 8; ++gg) {
      const int b = gg * 16 + side * 2;
      buf[r * LD + gg * 4 + tig] = make_uint4(
          pack_h2(acc[b],    acc[b+1]), pack_h2(acc[b+4],  acc[b+5]),
          pack_h2(acc[b+8],  acc[b+9]), pack_h2(acc[b+12], acc[b+13]));
    }
  }
  __syncthreads();

  // One warp per token and channel stripe. Process rows in original slot order.
  const int4 tile = make_int4(shape[0], shape[1], shape[2], 0);
  const int m0 = tile.x;
  for (int t = tile.y + (tid >> 5); t < tile.z; t += 12) {
    const int4 span = __ldg(spans + t);
    const int first = span.x - m0;
    float4 lo = make_float4(0.f,0.f,0.f,0.f), hi = lo;
#pragma unroll 4
    for (int a = 0; a < span.y; ++a) {
      const uint4 u = buf[(first + a) * LD + lane];
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
      const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&u.z));
      const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&u.w));
      lo.x = __fadd_rn(lo.x, fmaxf(f0.x,0.f));  lo.y = __fadd_rn(lo.y, fmaxf(f0.y,0.f));
      lo.z = __fadd_rn(lo.z, fmaxf(f1.x,0.f));  lo.w = __fadd_rn(lo.w, fmaxf(f1.y,0.f));
      hi.x = __fadd_rn(hi.x, fmaxf(f2.x,0.f));  hi.y = __fadd_rn(hi.y, fmaxf(f2.y,0.f));
      hi.z = __fadd_rn(hi.z, fmaxf(f3.x,0.f));  hi.w = __fadd_rn(hi.w, fmaxf(f3.y,0.f));
    }
    // As in aggregateGatherHK8, refMask counts even masked-out gather entries
    // and zero-count tokens (e.g., empty sidechain tokens) contribute zero.
    const float count = (float)span.w;
    float4 r0 = count > 0.f ? make_float4(lo.x / count, lo.y / count, lo.z / count, lo.w / count)
                            : make_float4(0.f, 0.f, 0.f, 0.f);
    float4 r1 = count > 0.f ? make_float4(hi.x / count, hi.y / count, hi.z / count, hi.w / count)
                            : make_float4(0.f, 0.f, 0.f, 0.f);
    const int col = n0 + lane * 8;
    if (snProj) {
      const float4* sp = reinterpret_cast<const float4*>(snProj + (size_t)span.z * 768 + col);
      const float4 a0 = __ldg(sp), a1 = __ldg(sp + 1);
      r0.x += a0.x; r0.y += a0.y; r0.z += a0.z; r0.w += a0.w;
      r1.x += a1.x; r1.y += a1.y; r1.z += a1.z; r1.w += a1.w;
    }
    float4* dst = reinterpret_cast<float4*>(out + (size_t)t * 768 + col);
    dst[0] = r0; dst[1] = r1;
  }
#endif
}

}  // namespace dgemm90

void orbit90::launch(const half* x, const half* wkm, int rows, const int4* tiles, const int4* spans,
                     int ntiles, const float* snProj, float* out, cudaStream_t stream, bool usePdl) {
  constexpr int K = 128, N = 768, BK = 64;
  constexpr int smem = 2 * (192 + 256) * BK * 2 + 128;
  static thread_local bool attr = false;
  auto k = dgemm90::orbitProjK;
  if (!attr) {
    CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    attr = true;
  }
  dgemm90::OrbitMaps p{};
  dgemm90::makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, x, K, rows, K * 2, BK, 96);
  dgemm90::makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wkm, K, N, K * 2, BK, 128);
  // The kernel reads tiles and weights before PDL_WAIT. Either can be a
  // fresh upload on the current stream outside capture, so launch in order.
  lf_tu::launchPdl(k, dim3((unsigned)ntiles, 3), dim3(384), smem, stream, usePdl,
                   p, tiles, spans, snProj, out);
}
