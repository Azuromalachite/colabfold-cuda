// mega.cu - a denoiser token block's stages as ONE cooperative launch (cg grid sync between phases, one block an SM) against
// the same stages as separate launches. Timing only: operands e4m3, stand-in weights; the attention is left out of both arms.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cooperative_groups.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <chrono>
namespace cg = cooperative_groups;
#define DEVI __device__ __forceinline__
#define CK(x) do { auto e_ = (x); if (e_ != 0) { fprintf(stderr, "error %d at line %d\n", (int)e_, __LINE__); exit(1); } } while (0)
constexpr int C = 768, I = 1536, NTHR = 384;
constexpr int SMEM = 196608 + 64 + 1024;          // the largest phase: a 64 x 1,536 tile and a 64 x 1,536 weight chunk
DEVI uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVI void barInit(uint64_t* b, uint32_t c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(b)), "r"(c) : "memory"); }
DEVI void barExpect(uint64_t* b, uint32_t bytes) { asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" :: "r"(su(b)), "r"(bytes) : "memory"); }
DEVI void barWait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok) asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"(su(b)), "r"(phase) : "memory");
}
DEVI void tma3(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n" :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
DEVI void wgFence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEVI void wgCommit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
DEVI void wgWait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
DEVI uint64_t desc(uint32_t a) { return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62); }
DEVI uint32_t e8x2(float lo, float hi) { unsigned short r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo)); return r; }
DEVI float sigmH(float x) { float t; asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x)); return fmaf(0.5f, t, 0.5f); }
template <int OFF>
DEVI void mma128(float (&d)[64], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  asm volatile(
    "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %64, %68;\nadd.u32 lb, %66, %68;\n"
    "mov.b64 da, {la, %65};\nmov.b64 db, {lb, %67};\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, da, db, 1, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFF >> 4));
}

template <int OFF>
DEVI void mma64(float (&d)[32], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  asm volatile(
    "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %32, %36;\nadd.u32 lb, %34, %36;\n"
    "mov.b64 da, {la, %33};\nmov.b64 db, {lb, %35};\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, da, db, 1, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFF >> 4));
}

// one product stage: rows [T][K] e4m3 x weight chunks [chunks][N (n)][K (k)] e4m3 -> out [T][cols] e4m3 (GLU: pairs) at item
// `item` = tile * chunks + chunk. N = 128 for K = 768, 64 for K = 1,536: both operands whole in shared memory.
struct Stage { CUtensorMap ma, mw; uint8_t* out; int T, K, N, chunks, ldo, glu; float inv; };
struct Ln { const float* act; const half* y; const half* gate; const half* scale; const half* shift; uint8_t* out; int T; float e8; };
struct Block { Ln ln1, ln2; Stage qkv, wo, w1, w2; };
struct Mega { Block b[4]; int nblocks, reps, only; };      // (four distinct weight sets, cycled: the 24 blocks' weights do not all sit in L2)
__constant__ Mega c_m;

DEVI void lnPhase(const Ln& p, int first, int grid) {        // rows dealt over the blocks, three warps a row, 8 channels a lane
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, rg = warp / 3, w3 = warp % 3;
  float2* red = reinterpret_cast<float2*>(0);
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  red = reinterpret_cast<float2*>(smem_raw + SMEM - 256);
  const int passes = (p.T + grid * 4 - 1) / (grid * 4);
  for (int ps = 0; ps < passes; ++ps) {
    const int row = first + (ps * 4 + rg) * grid;
    const bool live = row < p.T;
    const int c = w3 * 256 + lane * 8;
    float v[8]; float s = 0.f, ss = 0.f;
    if (live) {
      const float4 x0 = *(const float4*)(p.act + (size_t)row * C + c), x1 = *(const float4*)(p.act + (size_t)row * C + c + 4);
      const uint4 y8 = *reinterpret_cast<const uint4*>(p.y + (size_t)row * C + c);
      const uint4 g8 = __ldg(reinterpret_cast<const uint4*>(p.gate + (size_t)row * C + c));
      const half2* yh = (const half2*)&y8; const half2* gh = (const half2*)&g8;
      const float xs[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 yy = __half22float2(yh[e]), gg = __half22float2(gh[e]);
        v[2 * e] = xs[2 * e] + yy.x * sigmH(gg.x); v[2 * e + 1] = xs[2 * e + 1] + yy.y * sigmH(gg.y);
        s += v[2 * e] + v[2 * e + 1]; ss += v[2 * e] * v[2 * e] + v[2 * e + 1] * v[2 * e + 1];
      }
#pragma unroll
      for (int k = 16; k; k >>= 1) { s += __shfl_xor_sync(~0u, s, k); ss += __shfl_xor_sync(~0u, ss, k); }
    }
    if (lane == 0) red[warp] = make_float2(s, ss);
    __syncthreads();
    if (live) {
      const float2 r0 = red[rg * 3], r1 = red[rg * 3 + 1], r2 = red[rg * 3 + 2];
      const float mean = (r0.x + r1.x + r2.x) * (1.f / C), inv = rsqrtf(fmaxf((r0.y + r1.y + r2.y) * (1.f / C) - mean * mean, 0.f) + 1e-5f);
      const uint4 sc8 = __ldg(reinterpret_cast<const uint4*>(p.scale + (size_t)row * C + c)), sh8 = __ldg(reinterpret_cast<const uint4*>(p.shift + (size_t)row * C + c));
      const half2* sc = (const half2*)&sc8; const half2* sh = (const half2*)&sh8;
      uint32_t w[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 a = __half22float2(sc[e]), b = __half22float2(sh[e]);
        w[e] = e8x2((sigmH(a.x) * ((v[2 * e] - mean) * inv) + b.x) * p.e8, (sigmH(a.y) * ((v[2 * e + 1] - mean) * inv) + b.y) * p.e8);
      }
      *reinterpret_cast<uint2*>(p.out + (size_t)row * C + c) = make_uint2(w[0] | (w[1] << 16), w[2] | (w[3] << 16));
    }
    __syncthreads();
  }
}
template <int... Ks> DEVI void slab128(float (&acc)[64], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) { (mma128<Ks * 32>(acc, alo, ahi, blo, bhi), ...); }
template <int... Ks> DEVI void slab64(float (&acc)[32], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) { (mma64<Ks * 32>(acc, alo, ahi, blo, bhi), ...); }
// K = 768, N = 128 (a tile 48 KB, a chunk 96 KB)
DEVI void stage768(const Stage& p, int item, uint64_t* bar, uint32_t parity) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* sA = smem_raw; uint8_t* sW = smem_raw + 6 * 8192;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int tiles = (p.T + 63) / 64;
  if (item >= tiles * p.chunks) return;
  const int tile = item / p.chunks, ch = item % p.chunks;
  if (tid == 0) {
    barExpect(bar, 6 * 8192 + 6 * 16384);
#pragma unroll
    for (int s = 0; s < 6; ++s) { tma3(su(sA) + s * 8192, &p.ma, bar, 128 * s, tile * 64, 0); tma3(su(sW) + s * 16384, &p.mw, bar, 128 * s, 0, ch); }
  }
  if (tid >= 128) return;
  barWait(bar, parity);
  float acc[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) acc[i] = 0.f;
  wgFence();
  {
    const uint32_t aU = su(sA), wU = su(sW);
#define SL(S) { const uint64_t da = desc(aU + S * 8192), db = desc(wU + S * 16384); slab128<0, 1, 2, 3>(acc, (uint32_t)da, (uint32_t)(da >> 32), (uint32_t)db, (uint32_t)(db >> 32)); }
    SL(0) SL(1) SL(2) SL(3) SL(4) SL(5)
#undef SL
  }
  wgCommit(); wgWait0();
  const int r0 = tile * 64 + 16 * warp + (lane >> 2);
#pragma unroll
  for (int hrow = 0; hrow < 2; ++hrow) {
    const int row = r0 + 8 * hrow;
    if (row < p.T) {
      if (p.glu) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float a0 = acc[4 * j + 2 * hrow] * p.inv, a1 = acc[4 * j + 2 * hrow + 1] * p.inv, b0 = acc[4 * (j + 8) + 2 * hrow] * p.inv, b1 = acc[4 * (j + 8) + 2 * hrow + 1] * p.inv;
          *reinterpret_cast<uint16_t*>(p.out + (size_t)row * p.ldo + ch * 64 + 8 * j + 2 * (lane & 3)) = (uint16_t)e8x2(a0 * sigmH(a0) * b0, a1 * sigmH(a1) * b1);
        }
      } else {
#pragma unroll
        for (int j = 0; j < 16; ++j)
          *reinterpret_cast<uint16_t*>(p.out + (size_t)row * p.ldo + ch * 128 + 8 * j + 2 * (lane & 3)) = (uint16_t)e8x2(acc[4 * j + 2 * hrow] * p.inv, acc[4 * j + 2 * hrow + 1] * p.inv);
      }
    }
  }
}
// K = 1,536, N = 64 (a tile 96 KB, a chunk 96 KB)
DEVI void stage1536(const Stage& p, int item, uint64_t* bar, uint32_t parity) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* sA = smem_raw; uint8_t* sW = smem_raw + 12 * 8192;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int tiles = (p.T + 63) / 64;
  if (item >= tiles * p.chunks) return;
  const int tile = item / p.chunks, ch = item % p.chunks;
  if (tid == 0) {
    barExpect(bar, 12 * 8192 + 12 * 8192);
#pragma unroll
    for (int s = 0; s < 12; ++s) { tma3(su(sA) + s * 8192, &p.ma, bar, 128 * s, tile * 64, 0); tma3(su(sW) + s * 8192, &p.mw, bar, 128 * s, 0, ch); }
  }
  if (tid >= 128) return;
  barWait(bar, parity);
  float acc[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) acc[i] = 0.f;
  wgFence();
  {
    const uint32_t aU = su(sA), wU = su(sW);
#define SL(S) { const uint64_t da = desc(aU + S * 8192), db = desc(wU + S * 8192); slab64<0, 1, 2, 3>(acc, (uint32_t)da, (uint32_t)(da >> 32), (uint32_t)db, (uint32_t)(db >> 32)); }
    SL(0) SL(1) SL(2) SL(3) SL(4) SL(5) SL(6) SL(7) SL(8) SL(9) SL(10) SL(11)
#undef SL
  }
  wgCommit(); wgWait0();
  const int r0 = tile * 64 + 16 * warp + (lane >> 2);
#pragma unroll
  for (int hrow = 0; hrow < 2; ++hrow) {
    const int row = r0 + 8 * hrow;
    if (row < p.T) {
#pragma unroll
      for (int j = 0; j < 8; ++j)
        *reinterpret_cast<uint16_t*>(p.out + (size_t)row * p.ldo + ch * 64 + 8 * j + 2 * (lane & 3)) = (uint16_t)e8x2(acc[4 * j + 2 * hrow] * p.inv, acc[4 * j + 2 * hrow + 1] * p.inv);
    }
  }
}
// ---- the megakernel: reps x nblocks blocks, six phases a block, a grid sync between phases
__global__ void __launch_bounds__(NTHR, 1) megaK() {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint64_t* bar = reinterpret_cast<uint64_t*>(smem_raw + SMEM - 64);
  cg::grid_group grid = cg::this_grid();
  const int G = gridDim.x, me = blockIdx.x;
  if (threadIdx.x == 0) { barInit(bar, 1); asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
  __syncthreads();
  uint32_t par = 0;
  for (int r = 0; r < c_m.reps; ++r) {
    const Block& b = c_m.b[r % c_m.nblocks];
    lnPhase(b.ln1, me, G);                    __syncthreads(); grid.sync();
    stage768(b.qkv, me, bar, par);  if (me < ((b.qkv.T + 63) / 64) * b.qkv.chunks) par ^= 1;  __syncthreads(); grid.sync();
    stage768(b.wo, me, bar, par);   if (me < ((b.wo.T + 63) / 64) * b.wo.chunks) par ^= 1;    __syncthreads(); grid.sync();
    lnPhase(b.ln2, me, G);                    __syncthreads(); grid.sync();
    stage768(b.w1, me, bar, par);   if (me < ((b.w1.T + 63) / 64) * b.w1.chunks) par ^= 1;    __syncthreads(); grid.sync();
    stage1536(b.w2, me, bar, par);  if (me < ((b.w2.T + 63) / 64) * b.w2.chunks) par ^= 1;    __syncthreads(); grid.sync();
  }
}
// ---- the same stages as launches of their own (`which` picks the phase, `bi` the block)
__global__ void __launch_bounds__(NTHR, 1) oneK(int bi, int which) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint64_t* bar = reinterpret_cast<uint64_t*>(smem_raw + SMEM - 64);
  const Block& b = c_m.b[bi];
  const int G = gridDim.x, me = blockIdx.x;
  if (which == 0) { lnPhase(b.ln1, me, G); return; }
  if (which == 3) { lnPhase(b.ln2, me, G); return; }
  if (threadIdx.x == 0) { barInit(bar, 1); asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
  __syncthreads();
  if (which == 1) stage768(b.qkv, me, bar, 0);
  else if (which == 2) stage768(b.wo, me, bar, 0);
  else if (which == 4) stage768(b.w1, me, bar, 0);
  else stage1536(b.w2, me, bar, 0);
}
static CUtensorMap map3(const void* p, uint64_t d0, uint64_t d1, uint64_t d2, uint32_t b0, uint32_t b1) {
  CUtensorMap m; const cuuint64_t dims[3] = {d0, d1, d2}, strides[2] = {d0, d0 * d1}; const cuuint32_t box[3] = {b0, b1, 1}, es[3] = {1, 1, 1};
  CK(cuTensorMapEncodeTiled(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, const_cast<void*>(p), dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  return m;
}
int main(int argc, char** argv) {
  const int T = argc > 1 ? atoi(argv[1]) : 261, prows = (T + 63) / 64 * 64, NB = 4;
  int dev, sms; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  auto dmal = [](size_t n, int fill) { void* p; CK(cudaMalloc(&p, n)); CK(cudaMemset(p, fill, n)); return p; };
  Mega m{}; m.nblocks = NB;
  float* act = (float*)dmal((size_t)prows * C * 4, 0);
  uint8_t* x8 = (uint8_t*)dmal((size_t)prows * C, 0x30), *tn8 = (uint8_t*)dmal((size_t)prows * C, 0x30), *o8 = (uint8_t*)dmal((size_t)prows * C, 0x30);
  uint8_t* qkvg = (uint8_t*)dmal((size_t)prows * 3072, 0), *att = (uint8_t*)dmal((size_t)prows * C * 2, 0), *gated = (uint8_t*)dmal((size_t)prows * I, 0x30), *proj = (uint8_t*)dmal((size_t)prows * C * 2, 0);
  for (int b = 0; b < NB; ++b) {
    half* cond = (half*)dmal((size_t)prows * C * 2 * 6, 0x3c);     // gate, scale, shift for both norms
    uint8_t* wq = (uint8_t*)dmal((size_t)3072 * C, 0x30), *wo = (uint8_t*)dmal((size_t)C * C, 0x30), *w1 = (uint8_t*)dmal((size_t)3072 * C, 0x30), *w2 = (uint8_t*)dmal((size_t)C * I, 0x30);
    Block& B = m.b[b];
    B.ln1 = Ln{act, (const half*)proj, cond, cond + (size_t)prows * C, cond + (size_t)prows * C * 2, x8, T, 16.f};
    B.ln2 = Ln{act, (const half*)att, cond + (size_t)prows * C * 3, cond + (size_t)prows * C * 4, cond + (size_t)prows * C * 5, tn8, T, 16.f};
    B.qkv = Stage{map3(x8, C, prows, 1, 128, 64), map3(wq, C, 128, 24, 128, 128), qkvg, T, C, 128, 24, 3072, 0, 1e-3f};
    B.wo  = Stage{map3(o8, C, prows, 1, 128, 64), map3(wo, C, 128, 6, 128, 128), att, T, C, 128, 6, C * 2, 0, 1e-3f};
    B.w1  = Stage{map3(tn8, C, prows, 1, 128, 64), map3(w1, C, 128, 24, 128, 128), gated, T, C, 128, 24, I, 1, 1e-3f};
    B.w2  = Stage{map3(gated, I, prows, 1, 128, 64), map3(w2, I, 64, 12, 128, 64), proj, T, I, 64, 12, C * 2, 0, 1e-3f};
  }
  CK(cudaFuncSetAttribute(megaK, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM)); CK(cudaFuncSetAttribute(oneK, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
  int occ = 0; CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, megaK, NTHR, SMEM));
  const int grid = occ * sms;
  const int items[6] = {T, ((T + 63) / 64) * 24, ((T + 63) / 64) * 6, T, ((T + 63) / 64) * 24, ((T + 63) / 64) * 12};
  printf("T %d: %d SMs x %d block(s) = grid %d; stage items: qkv %d, out %d, widening %d, down %d\n", T, sms, occ, grid, items[1], items[2], items[4], items[5]);
  if (items[1] > grid) printf("   (the widest stage has more items than blocks: this benchmark deals one item a block - results are for the dealt part only)\n");
  const int BLOCKS = 24;
  auto mega = [&](int reps) { m.reps = reps; CK(cudaMemcpyToSymbol(c_m, &m, sizeof(m))); void* args[1] = {nullptr}; CK(cudaLaunchCooperativeKernel((void*)megaK, grid, NTHR, args, SMEM, 0)); };
  auto chain = [&](int reps) { for (int r = 0; r < reps; ++r) for (int w = 0; w < 6; ++w) { const int g = (w == 0 || w == 3) ? std::min(grid, (T + 3) / 4 > grid ? grid : std::max(1, (T + 3) / 4)) : std::min(items[w], grid); oneK<<<g, NTHR, SMEM>>>(r % NB, w); } };
  m.reps = BLOCKS; CK(cudaMemcpyToSymbol(c_m, &m, sizeof(m)));
  auto timeIt = [&](auto&& f, int n) { f(); f(); cudaDeviceSynchronize(); auto t0 = std::chrono::steady_clock::now(); for (int i = 0; i < n; ++i) f(); cudaDeviceSynchronize();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / n; };
  for (int k = 0; k < 2; ++k) {
    const double tm = timeIt([&] { mega(BLOCKS); }, 200) / BLOCKS, tc = timeIt([&] { chain(BLOCKS); }, 200) / BLOCKS;
    printf("   a block (six stages, no attention): one cooperative launch %.2f us   |   six launches %.2f us\n", tm, tc);
  }
  for (int w = 0; w < 6; ++w) { const char* nm[6] = {"LayerNorm 1", "q/k/v (768 -> 3,072)", "attention out (768 -> 768)", "LayerNorm 2", "widening + SwiGLU", "down (1,536 -> 768)"};
    const int g = (w == 0 || w == 3) ? std::max(1, std::min(grid, (T + 3) / 4)) : std::min(items[w], grid);
    printf("      %-28s as its own launch: %.2f us\n", nm[w], timeIt([&] { oneK<<<g, NTHR, SMEM>>>(0, w); }, 3000)); }
}
