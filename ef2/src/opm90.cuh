// Hopper OPM projection. The outer product is [i, c, j, e] with c, e=32.
// Gather e along K and j along M, advance c in the pipeline and multiply by
// W[c, e, channel]. Round to half before the bias and count correction just
// like the separate projection. Never materialize [i, j, c, e] or the update.
#pragma once
namespace opm90 {
struct Params {
  CUtensorMap x, w, r, z;
  const float *bias, *count;
  int t, bi;
  float scale;
};
#if LF_TRI90
template <int SD>
__device__ __forceinline__ void mma(float (&d)[128], uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, %130, 1, 1, 0, 1;\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
      "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
      "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
      "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
      "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
      "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
      "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
      "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]),
      "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]),
      "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]),
      "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]),
      "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]),
      "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]),
      "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]),
      "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]),
      "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
    : "l"(a), "l"(b), "n"(SD));
}
#endif

// Two i rows x 64 j positions x 256 output channels. At each step TMA
// gathers 32 adjacent halves per j directly from P[i, c, j, e] for one c.
constexpr int SLOT = 24576, ST = 6, SMEM = ST * SLOT + 65536 + 256;
__global__ void __launch_bounds__(384, 1) project(const __grid_constant__ Params p) {
#if LF_TRI90
  using namespace tri90;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* z = sm + ST * SLOT;
  uint64_t* full = reinterpret_cast<uint64_t*>(z + 65536);
  uint64_t *empty = full + ST, *ready = empty + ST;
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31, warp = (tid >> 5) & 3;
  const int i = blockIdx.y * 2, j = blockIdx.x * 64;
  if (tid == 0) {
    for (int s = 0; s < ST; ++s) { mbar_init(full + s, 1); mbar_init(empty + s, 8); }
    mbar_init(ready, 1);
    fence_barrier_init();
  }
  __syncthreads();
  // One producer warp issues product and weight loads. A second loads
  // both residuals once while the consumer warpgroups start the GEMM.
  if (wg == 0) {
    setmaxnreg_dec<32>();
    if (tid == 0) {
      for (int k = 0; k < 32; ++k) {
        const int s = k % ST;
        if (k >= ST) mbar_wait(empty + s, ((k / ST) - 1) & 1);
        mbar_expect(full + s, SLOT);
        uint8_t* a = sm + s * SLOT;
        tma_load_3d(a, &p.x, full + s, 0, j, i * 32 + k);
        tma_load_3d(a + 4096, &p.x, full + s, 0, j, (i + 1) * 32 + k);
        tma_load_3d(a + 8192, &p.w, full + s, 0, k * 32, 0);
      }
    } else if (tid == 32) {
      mbar_expect(ready, 65536);
#pragma unroll
      for (int h = 0; h < 8; ++h)
        tma_load_3d(z + h * 8192, &p.r, ready, (h & 3) * 64, j, i + (h >> 2));
    }
    return;
  }
  setmaxnreg_inc<232>();
  const int cw = wg - 1;
  float d[128];
  const uint32_t base = smem_u32(sm);
  auto issue = [&](int s, auto sd) {
    const uint32_t x = base + s * SLOT;
    const uint64_t a = smem_desc64(x + cw * 4096);
    // W is N - major, four [32, 64] slabs with a 4096 - byte leading offset.
    const uint64_t b = smem_desc(x + 8192) + (uint64_t(4096 / 16 - 1) << 16);
    wgmma_fence();
    mma<decltype(sd)::value>(d, a, b);
    mma<1>(d, a + 2, b + 128);
    wgmma_commit();
  };
  mbar_wait(full, 0);
  issue(0, std::integral_constant<int, 0>{});
#pragma unroll 1
  for (int k = 1; k < 32; ++k) {
    mbar_wait(full + k % ST, (k / ST) & 1);
    issue(k % ST, std::integral_constant<int, 1>{});
    wgmma_wait1();
    __syncwarp();
    if (!lane) mbar_arrive(empty + (k - 1) % ST);
  }
  wgmma_wait0();
  fence_regs(d);
  const int r = warp * 16 + (lane >> 2), q = lane & 3;
  const int row = warp * 16 + (lane & 15);
  const uint32_t z0 = smem_u32(z) + cw * 32768;
  float inv[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int jj = j + r + 8 * h;
    inv[h] = jj < p.t && i + cw < p.bi ? 1.f / fmaxf(p.count[(i + cw) * p.t + jj], 1.f) : 0.f;
  }
  // Each warp updates its own 16 rows of the staged residual in place.
  mbar_wait(ready, 0);
#pragma unroll
  for (int h = 0; h < 16; ++h) {
    const uint32_t off = z0 + (h >> 2) * 8192 + swz128(row, (h & 3) * 32 + (lane >> 4) * 16);
    uint32_t v[4];
    ldsm_x4(v, off);
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const float2 bias = *reinterpret_cast<const float2*>(p.bias + 16 * h + 8 * u + 2 * q);
#pragma unroll
      for (int l = 0; l < 2; ++l) {
        const int m = 2 * u + l;
        const float ax = __half2float(__float2half_rn(d[8 * h + 2 * m]));
        const float ay = __half2float(__float2half_rn(d[8 * h + 2 * m + 1]));
        v[m] = pack_bf16(bflo(v[m]) + (ax * p.scale + bias.x) * inv[l], bfhi(v[m]) + (ay * p.scale + bias.y) * inv[l]);
      }
    }
    __syncwarp();
    stsm_x4(off, v[0], v[1], v[2], v[3]);
  }
  fence_proxy_async();
  named_bar_sync(wg, 128);
  if (!warp && !lane) {
#pragma unroll
    for (int h = 0; h < 4; ++h)
      tma_store_3d(&p.z, z + cw * 32768 + h * 8192, 64 * h, j, i + cw);
    tma_commit();
    tma_wait_all();
  }
#endif
}
inline void run(const half* x, const half* w, void* pair, const float* bias, const float* count, int bi, int t, float scale,
                const void* residual = nullptr) {
  using tc5a::map3;
  Params p{};
  p.x = map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, x, {32, (uint64_t)t, (uint64_t)bi * 32}, {64, 64ull * t}, {32, 64, 1}, CU_TENSOR_MAP_SWIZZLE_64B);
  p.w = map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, w, {64, 1024, 4}, {512, 128}, {64, 32, 4}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.z = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {256, (uint64_t)t, (uint64_t)bi}, {512, 512ull * t}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.r = residual ? map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, residual, {256, (uint64_t)t, (uint64_t)bi}, {512, 512ull * t}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B) : p.z;
  p.t = t; p.bi = bi; p.bias = bias; p.count = count; p.scale = scale;
  static LF_TLS bool ready = false;
  if (!ready) {
    CK(cudaFuncSetAttribute(project, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    ready = true;
  }
  project<<<dim3((t + 63) / 64, (bi + 1) / 2), 384, SMEM, STREAM>>>(p);
}
} // namespace opm90
