// glu90.cuh - the pair transition's widening on Hopper (sm_90a) as a wgmma GEMM, in place of transitionUpK (fused256.cuh) for a bf16
// pair (PAIR16) at 256 channels and up: gated = silu(LN(x) W1a) * (LN(x) W1b), [rows, I] bf16, which linear() then takes through W2.
//
// The LayerNorm is FOLDED rather than computed in the kernel: LN(x) W = rstd (x (gamma W) - mean colsum(gamma W)) + beta W, so the
// widening is a plain GEMM of the raw pair against gamma W (bf16, made once a weight), its rows' mean and rstd from a statistics pass,
// the correction, silu and the product in the epilogue. A row-owning kernel holds a normalised [rows, C] tile in registers or shared
// memory and runs out of either at 512 channels; folded, the K loop streams. Measured against JAX's Mosaic GPU form of the same
// (colabfold-kernels' hopper_glu.py): IntelliFold-2's transition (512 channels) took 823 ms of a GH200 fold in transitionUpK
// against JAX's ~700 for the whole transition.
//
// Persistent CTAs of three warpgroups: a producer issuing TMA (a 64-row pair chunk and a 256-column weight chunk of 64 channels a
// stage, a ring of NST), two consumers ping-ponging 64-row tiles (wgmma m64n256k16 bf16 from shared memory, one group in flight; their
// main loops take turns, so one's epilogue runs under the other's MMAs). A 256-column tile is 128 columns of W1a and the matching 128
// of W1b, so every thread holds a and b for the same hidden element and the product is formed in registers; the result is staged in
// shared memory and stored by TMA. (Direct 4-byte stores of the [rows, I] result cost 5% of an IntelliFold-2 trunk; ping-pong with a
// ring a consumer and 128-column tiles was slower than one ring and 256.)
#pragma once
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include "flash_tc5.cuh"   // tc5a::map3

namespace glu90 {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define LF_GLU90 1
#else
#define LF_GLU90 0
#endif
constexpr int BM = 64, BN = 256, HN = BN / 2, KC = 64, NST = 4, NTHR = 384;
constexpr int STAGE = (BM + BN) * KC * 2;                 // a pair chunk and a weight chunk, bf16: 40 KB
constexpr int OUTB = 64 * HN * 2;                         // a consumer's staged output: [2 halves][64 rows][64 hidden] bf16, 16 KB
constexpr int SMEM = NST * STAGE + 2 * OUTB + 1024 + 256; // (1024: the 128-byte swizzle's alignment; barriers after)
static_assert((2 * NST + 2) * 8 <= 256, "glu90 barriers");
static_assert(SMEM <= 232448, "glu90 shared memory");

struct Params {
  CUtensorMap tm_x;          // the pair bf16 [rows][C]: dims {C, rows, 1}, box {64, 64, 1}, SW128
  CUtensorMap tm_o;          // the gated rows bf16 [rows][I]: dims {I, rows, 1}, box {64, 64, 1}, no swizzle
  CUtensorMap tm_w;          // gamma W1 bf16 [2I][C] (tiles of 128 a columns then their 128 b): dims {C, 2I, 1}, box {64, 256, 1}, SW128
  const float2* stats;       // [rows] (mean, rstd)
  const float* colsum;       // [2I] sum_k (gamma W1)[k][n], of the bf16 values the GEMM reads
  const float* bias;         // [2I] beta W1
  __nv_bfloat16* out;        // [rows][I]
  long long rows; int I, kc, tiles_n, num_tiles;
  float e8;                  // E8: the gated rows e4m3 at this scale, a byte an element (the FP8 down projection's operand)
};

#define G90_DEVI __device__ __forceinline__
#if LF_GLU90
G90_DEVI uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
G90_DEVI void mbar_init(uint64_t* b, uint32_t c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su32(b)), "r"(c) : "memory"); }
G90_DEVI void mbar_arrive(uint64_t* b) { asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(su32(b)) : "memory"); }
G90_DEVI void mbar_expect(uint64_t* b, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" :: "r"(su32(b)), "r"(bytes) : "memory");
}
G90_DEVI void mbar_wait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok)
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(su32(b)), "r"(phase) : "memory");
}
G90_DEVI void tma3(void* dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(su32(dst)), "l"(m), "r"(su32(bar)), "r"(c0), "r"(c1), "r"(0) : "memory");
}
G90_DEVI uint64_t desc(uint32_t a) {   // K-major, 128-byte swizzle: rows of 128 B, 8-row groups 1024 B apart
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
G90_DEVI void fence_regs(float (&a)[128]) {
#pragma unroll
  for (int i = 0; i < 128; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}
G90_DEVI float sigm(float g) { float t; asm("tanh.approx.f32 %0, %1;\n" : "=f"(t) : "f"(0.5f * g)); return fmaf(0.5f, t, 0.5f); }
G90_DEVI uint32_t pack_bf16(float lo, float hi) { uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
// D[64x256 f32] += A[64x16 bf16] B[16x256 bf16], both from shared memory descriptors
G90_DEVI void mma256(float (&d)[128], uint64_t da, uint64_t db) {
  asm volatile(
    "{\nwgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, %128, %129, 1, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
    : "l"(da), "l"(db));
}
G90_DEVI void tma_store3(const CUtensorMap* m, const void* src, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
               :: "l"(m), "r"(su32(src)), "r"(c0), "r"(c1), "r"(0) : "memory");
}
#endif

template <bool E8 = false>
__global__ void __launch_bounds__(NTHR, 1) glu90K(const __grid_constant__ Params p) {
#if LF_GLU90
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + NST * STAGE + 2 * OUTB);
  uint64_t* empty = full + NST;
  uint64_t* order = empty + NST;      // [consumer]: its turn at the main loop
  const int wg = threadIdx.x / 128, t = threadIdx.x % 128;
  if (threadIdx.x == 0) {
    for (int i = 0; i < NST; ++i) { mbar_init(&full[i], 1); mbar_init(&empty[i], 1); }
    mbar_init(&order[0], 1); mbar_init(&order[1], 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if (wg == 0) {
    // the producer: every tile's K chunks through the ring
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (t == 0) {
      int s = 0; uint32_t ph = 0;
      for (int tile = blockIdx.x; tile < p.num_tiles; tile += gridDim.x) {
        const int m0 = (tile / p.tiles_n) * BM, n0 = (tile % p.tiles_n) * BN;
        for (int k = 0; k < p.kc; ++k) {
          mbar_wait(&empty[s], ph ^ 1);
          uint8_t* st = smem + s * STAGE;
          mbar_expect(&full[s], STAGE);
          tma3(st, &p.tm_x, &full[s], k * KC, m0);
          tma3(st + BM * KC * 2, &p.tm_w, &full[s], k * KC, n0);
          if (++s == NST) { s = 0; ph ^= 1; }
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
  const int cw = wg - 1, w = t / 32, l = t % 32;
  __nv_bfloat16* outs = reinterpret_cast<__nv_bfloat16*>(smem + NST * STAGE + cw * OUTB);   // [2][64 rows][64 hidden]
  // ping-pong: consumer c takes the CTA's tiles c, c + 2, ..., and their main loops take turns (order[]), so the ring is read in its
  // own order - a wait is never more than a phase ahead - while one consumer's epilogue runs under the other's main loop
  uint32_t tl = 0, mine = 0;
  for (int tile = blockIdx.x; tile < p.num_tiles; tile += gridDim.x, ++tl) {
    if ((int)(tl & 1) != cw) continue;
    const int m0 = (tile / p.tiles_n) * BM, n0 = (tile % p.tiles_n) * BN;
    float acc[128];
#pragma unroll
    for (int i = 0; i < 128; ++i) acc[i] = 0.f;
    fence_regs(acc);    // zeroed before the first wgmma reads them (an accumulator defined by other instructions serialises wgmma: C7515)
    mbar_wait(&order[cw], (mine & 1) ^ (cw == 0 ? 1u : 0u));
    int prev = -1;
    for (int k = 0; k < p.kc; ++k) {
      const uint32_t seq = tl * p.kc + k, s = seq % NST;
      mbar_wait(&full[s], (seq / NST) & 1);
      const uint32_t a = su32(smem + s * STAGE), b = su32(smem + s * STAGE + BM * KC * 2);
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
      for (int kk = 0; kk < KC / 16; ++kk) mma256(acc, desc(a + kk * 32), desc(b + kk * 32));
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      // one group in flight: the previous chunk's MMAs are done, so its stage goes back to the producer
      asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
      if (prev >= 0 && t == 0) mbar_arrive(&empty[prev]);
      prev = (int)s;
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    if (t == 0) { mbar_arrive(&empty[prev]); mbar_arrive(&order[1 - cw]); }
    ++mine;
    fence_regs(acc);
    // the epilogue: rows rl and rl + 8 of this warpgroup's 64, columns (8 j + 2 (l % 4)) and + 1 of the tile; j < 16 the a half, j + 16
    // its b. Staged in shared memory and stored by TMA (the previous tile's store must have read it first)
    const int rl = w * 16 + l / 4;
    const long long r = m0 + rl;
    const float2 s0 = r < p.rows ? p.stats[r] : make_float2(0.f, 0.f);
    const float2 s1 = r + 8 < p.rows ? p.stats[r + 8] : make_float2(0.f, 0.f);
    if (t == 0) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
    asm volatile("bar.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
#pragma unroll
    for (int j = 0; j < HN / 8; ++j) {
      const int c = 8 * j + 2 * (l % 4);
      const float2 ca = *reinterpret_cast<const float2*>(p.colsum + n0 + c), cb = *reinterpret_cast<const float2*>(p.colsum + n0 + HN + c);
      const float2 ba = *reinterpret_cast<const float2*>(p.bias + n0 + c), bb = *reinterpret_cast<const float2*>(p.bias + n0 + HN + c);
      float h[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 st = e < 2 ? s0 : s1;
        const float csa = (e & 1) ? ca.y : ca.x, csb = (e & 1) ? cb.y : cb.x, bia = (e & 1) ? ba.y : ba.x, bib = (e & 1) ? bb.y : bb.x;
        const float ya = fmaf(st.y, acc[4 * j + e] - st.x * csa, bia), yb = fmaf(st.y, acc[4 * (j + HN / 8) + e] - st.x * csb, bib);
        h[e] = ya * sigm(ya) * yb;
      }
      if constexpr (E8) {       // [2 halves][64 rows][64 hidden] bytes
        uint8_t* half8 = reinterpret_cast<uint8_t*>(outs) + (c / 64) * 64 * 64;
        const __nv_fp8x2_e4m3 q0(make_float2(h[0] * p.e8, h[1] * p.e8)), q1(make_float2(h[2] * p.e8, h[3] * p.e8));
        *reinterpret_cast<uint16_t*>(half8 + rl * 64 + c % 64) = *reinterpret_cast<const uint16_t*>(&q0);
        *reinterpret_cast<uint16_t*>(half8 + (rl + 8) * 64 + c % 64) = *reinterpret_cast<const uint16_t*>(&q1);
      } else {
      __nv_bfloat16* half_ = outs + (c / 64) * 64 * 64;
      *reinterpret_cast<uint32_t*>(half_ + rl * 64 + c % 64) = pack_bf16(h[0], h[1]);
      *reinterpret_cast<uint32_t*>(half_ + (rl + 8) * 64 + c % 64) = pack_bf16(h[2], h[3]);
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("bar.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
    if (t == 0) {
      const int hcol = (n0 / BN) * HN, row = m0;
      tma_store3(&p.tm_o, outs, hcol, row);              // (rows past the end are clipped by the map)
      if constexpr (E8) tma_store3(&p.tm_o, reinterpret_cast<uint8_t*>(outs) + 64 * 64, hcol + 64, row);
      else tma_store3(&p.tm_o, outs + 64 * 64, hcol + 64, row);
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
  }
  if (t == 0) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
#endif
}

// the rows' LayerNorm statistics: a warp a row, (mean, rstd)
__global__ void rowStatsK(const __nv_bfloat16* __restrict__ x, float2* __restrict__ st, long long rows, int C, float eps) {
  const long long row = (long long)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const int l = threadIdx.x % 32;
  if (row >= rows) return;
  const uint4* xr = reinterpret_cast<const uint4*>(x + row * C);
  float s = 0.f, q = 0.f;
  float v[16];      // C / 8 / 32 <= 2 chunks of 8 a lane at 512 channels
  int nv = 0;
  for (int c = l; c < C / 8; c += 32) {
    uint4 u = xr[c];
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float lo = __uint_as_float(w[i] << 16), hi = __uint_as_float(w[i] & 0xffff0000u);
      if (nv < 16) { v[nv++] = lo; v[nv++] = hi; }
      s += lo + hi;
    }
  }
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  const float mean = s / C;
  for (int i = 0; i < nv; ++i) { const float d = v[i] - mean; q += d * d; }
  for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
  if (l == 0) st[row] = make_float2(mean, rsqrtf(q / C + eps));
}

// gamma W1 in the kernel's tile order, bf16, and its column sums (of those bf16 values) and beta W1: a thread an output column
__global__ void foldK(const half* __restrict__ W1, const float* __restrict__ gamma, const float* __restrict__ beta, int C, int I,
                      __nv_bfloat16* __restrict__ wt, float* __restrict__ colsum, float* __restrict__ bias) {
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= 2 * I) return;
  const int tile = n / BN, q = n % BN;
  const int col = q < HN ? tile * HN + q : I + tile * HN + (q - HN);   // W1 [C][2I]: the a (silu) half, then b
  float cs = 0.f, bs = 0.f;
  for (int k = 0; k < C; ++k) {
    const float wv = __half2float(W1[(size_t)k * 2 * I + col]);
    const __nv_bfloat16 g = __float2bfloat16(gamma[k] * wv);
    wt[(size_t)n * C + k] = g;
    cs += __bfloat162float(g);
    bs += beta[k] * wv;
  }
  colsum[n] = cs; bias[n] = bs;
}

// Where it runs: a compute capability 9.0 card built for sm_90a, the 64-channel K chunks and 64-column hidden halves whole, and a pair
// big enough to fill the persistent grid
inline bool use(int C, int I, size_t rows) {
  static const bool hopper = hopperKernels();
  return hopper && C % 64 == 0 && C <= 512 && I % HN == 0 && rows >= 16384;
}

struct Folded { __nv_bfloat16* w; float* colsum; float* bias; };
inline Folded folded(const std::string& pre, int C, int I) {
  static LF_TLS std::map<std::string, Folded> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& kv : cache) { CK(cudaFreeAsync(kv.second.w, STREAM)); CK(cudaFreeAsync(kv.second.colsum, STREAM)); CK(cudaFreeAsync(kv.second.bias, STREAM)); }
      cache.clear();
    });
    hooked = true;
  }
  auto it = cache.find(pre);
  if (it != cache.end()) return it->second;
  Folded f{poolAllocT<__nv_bfloat16>((size_t)2 * I * C), poolAllocT<float>((size_t)2 * I), poolAllocT<float>((size_t)2 * I)};
  foldK<<<(unsigned)((2 * I + 127) / 128), 128, 0, STREAM>>>(Wh(pre + ".transition1"), W(pre + ".inputLayerNormScale"),
                                                               W(pre + ".inputLayerNormOffset"), C, I, f.w, f.colsum, f.bias);
  return cache[pre] = f;
}

// gated [rows][I] bf16 = silu(LN(x) W1a) * (LN(x) W1b), x the bf16 pair rows [rows][C]
// e8 > 0: gated e4m3 at that scale instead, [rows][I] bytes in the same buffer
inline void up(const __nv_bfloat16* x, size_t rows, int C, int I, const std::string& pre, __nv_bfloat16* gated, float e8 = 0.f) {
  const Folded f = folded(pre, C, I);
  float2* st = scratch<float2>("glu90.stats", rows);
  rowStatsK<<<(unsigned)((rows + 7) / 8), 256, 0, STREAM>>>(x, st, (long long)rows, C, 1e-5f);
  Params p;
  p.tm_x = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, x, {(uint64_t)C, rows, 1}, {(uint64_t)C * 2, rows * C * 2}, {KC, BM, 1},
                      CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_w = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, f.w, {(uint64_t)C, (uint64_t)2 * I, 1}, {(uint64_t)C * 2, (uint64_t)2 * I * C * 2},
                      {KC, BN, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_o = e8 > 0.f ? tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gated, {(uint64_t)I, rows, 1}, {(uint64_t)I, rows * I}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_NONE)
                    : tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, gated, {(uint64_t)I, rows, 1}, {(uint64_t)I * 2, rows * I * 2}, {64, 64, 1},
                      CU_TENSOR_MAP_SWIZZLE_NONE);
  p.e8 = e8;
  p.stats = st; p.colsum = f.colsum; p.bias = f.bias; p.out = gated;
  p.rows = (long long)rows; p.I = I; p.kc = C / KC; p.tiles_n = 2 * I / BN;
  p.num_tiles = (int)((rows + BM - 1) / BM) * p.tiles_n;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  static LF_TLS bool attr = false, attr8 = false;
  if (e8 > 0.f) {
    if (!attr8) { smemAttrNamed((glu90K<true>), (size_t)SMEM, "glu90::glu90K<e4m3>"); attr8 = true; }
    glu90K<true><<<(unsigned)std::min(p.num_tiles, sms), NTHR, SMEM, STREAM>>>(p);
    return;
  }
  if (!attr) { smemAttrNamed((glu90K<false>), (size_t)SMEM, "glu90::glu90K"); attr = true; }
  glu90K<false><<<(unsigned)std::min(p.num_tiles, sms), NTHR, SMEM, STREAM>>>(p);
}

// ============================================================================================================================
// FP8 wide-pair transition (Hopper sm_90a, C in {256, 384, 512}, I % 128 == 0):
//   1. lnPairE4K<C>: bf16 pair -> LN(x)*gamma+beta quantized to e4m3 at F8_XSC = 16 (range +-28, matching pair90.cuh's tr90).
//   2. glu90Fp8K<OUT8>: persistent 3-WG ping-pong wgmma m64n256k32.f32.e4m3.e4m3 (M-group=8 L2 tile swizzle, SWIZZLE_128B TMA
//      output staging -> 0 bank conflicts, 0 spills, 0 C751x).
//      - OUT8 = false (bf16 gated -> exact bf16 linear<B16, B16> down-projection): 4-stage 40 KB ring + 2x16 KB output (193 KB).
//      - OUT8 = true  (e4m3 gated at hsc -> cuBLASLt fp8GemmTN down-projection): 5-stage 40 KB ring + 2x8 KB output (217 KB).
// Controlled by AF3_GLU90_FP8=0 (off -> bf16 glu90::up + linear), AF3_GLU90_DOWN8=0/1 (default 0/1), AF3_GLU90_HSC (default 2).
// ============================================================================================================================
constexpr int F8_KC = 128;
constexpr int F8_STAGE = (BM + BN) * F8_KC;                   // (64 + 256) * 128 = 40 KB (40 * 1024)
constexpr int F8_NST8 = 5, F8_OUTB8 = 64 * HN;                // 5x40 KB + 2x8 KB = 216 KB
constexpr int F8_SMEM8 = F8_NST8 * F8_STAGE + 2 * F8_OUTB8 + 1024 + 256;
constexpr int F8_NST16 = 4, F8_OUTB16 = 64 * HN * 2;          // 4x40 KB + 2x16 KB = 192 KB
constexpr int F8_SMEM16 = F8_NST16 * F8_STAGE + 2 * F8_OUTB16 + 1024 + 256;
static_assert((2 * F8_NST8 + 2) * 8 <= 256, "glu90 fp8 barriers");
static_assert(F8_SMEM8 <= 232448 && F8_SMEM16 <= 232448, "glu90 fp8 shared memory");
constexpr float F8_XSC = 16.f;

struct Params8 {
  CUtensorMap tm_x;          // LN(pair) e4m3 [rows][C]: box {128, 64, 1}, SW128
  CUtensorMap tm_w;          // W1 e4m3 [2I][C] (128a|128b tiles): box {128, 256, 1}, SW128
  CUtensorMap tm_o;          // gated [rows][I]: e4m3 box {128, 64, 1} or bf16 box {64, 64, 1}, SW128
  float inv1;                // 1 / (F8_XSC * s1)
  float hsc;                 // e4m3 output scale (OUT8=true only)
  long long rows;
  int I, kc, tiles_n, tiles_m, num_tiles;
};

#if LF_GLU90
G90_DEVI float bflo(uint32_t u) { return __uint_as_float(u << 16); }
G90_DEVI float bfhi(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }
G90_DEVI uint32_t pack_e4x2(float lo, float hi) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo));
  return (uint32_t)r;
}
G90_DEVI uint64_t desc128(uint32_t a) { return ((uint64_t)(a >> 4) & 0x3fffULL) | (64ULL << 32) | (1ULL << 62); }
template <int OA, int OB, int SD>
G90_DEVI void mma256s8(float (&d)[128], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  asm volatile(
    "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %128, %132;\nadd.u32 lb, %130, %133;\n"
    "mov.b64 da, {la, %129};\nmov.b64 db, {lb, %131};\n"
    "wgmma.mma_async.sync.aligned.m64n256k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
    "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
    "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
    "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,"
    "%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, da, db, %134, 1, 1;\n}\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
      "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),
      "+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),
      "+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),
      "+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),
      "+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95]),
      "+f"(d[96]),"+f"(d[97]),"+f"(d[98]),"+f"(d[99]),"+f"(d[100]),"+f"(d[101]),"+f"(d[102]),"+f"(d[103]),
      "+f"(d[104]),"+f"(d[105]),"+f"(d[106]),"+f"(d[107]),"+f"(d[108]),"+f"(d[109]),"+f"(d[110]),"+f"(d[111]),
      "+f"(d[112]),"+f"(d[113]),"+f"(d[114]),"+f"(d[115]),"+f"(d[116]),"+f"(d[117]),"+f"(d[118]),"+f"(d[119]),
      "+f"(d[120]),"+f"(d[121]),"+f"(d[122]),"+f"(d[123]),"+f"(d[124]),"+f"(d[125]),"+f"(d[126]),"+f"(d[127])
    : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OA >> 4), "n"(OB >> 4), "n"(SD));
}
template <int FIRST>
G90_DEVI void chunk256s8(float (&acc)[128], uint64_t da, uint64_t db) {
  const uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32);
  const uint32_t blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
  mma256s8<0,  0,  FIRST ? 0 : 1>(acc, alo, ahi, blo, bhi);
  mma256s8<32, 32, 1>(acc, alo, ahi, blo, bhi);
  mma256s8<64, 64, 1>(acc, alo, ahi, blo, bhi);
  mma256s8<96, 96, 1>(acc, alo, ahi, blo, bhi);
}
G90_DEVI void decodeTile8(int tile, int tiles_m, int tiles_n, int& m0, int& n0) {
  constexpr int MG = 8;
  const int grpTiles = MG * tiles_n;
  const int g = tile / grpTiles;
  const int rem = tile % grpTiles;
  const int mBase = g * MG;
  const int mRem = min(MG, tiles_m - mBase);
  m0 = (mBase + (rem % mRem)) * BM;
  n0 = (rem / mRem) * BN;
}
#endif

template <int C>
__global__ void lnPairE4K(const __nv_bfloat16* __restrict__ x, const float* __restrict__ gamma, const float* __restrict__ beta,
                          uint8_t* __restrict__ out, long long rows) {
#if LF_GLU90
  constexpr int EPL = C / 32;
  const long long row = (long long)blockIdx.x * 8 + (threadIdx.x >> 5);
  const int l = threadIdx.x & 31;
  if (row >= rows) return;
  float v[EPL];
  float s = 0.f, ss = 0.f;
  const __nv_bfloat16* rp = x + row * C;
  if constexpr (C == 512) {
    const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(rp + (l << 3)));
    const uint4 x1 = __ldg(reinterpret_cast<const uint4*>(rp + 256 + (l << 3)));
    v[0] = bflo(x0.x); v[1] = bfhi(x0.x); v[2] = bflo(x0.y); v[3] = bfhi(x0.y);
    v[4] = bflo(x0.z); v[5] = bfhi(x0.z); v[6] = bflo(x0.w); v[7] = bfhi(x0.w);
    v[8] = bflo(x1.x); v[9] = bfhi(x1.x); v[10] = bflo(x1.y); v[11] = bfhi(x1.y);
    v[12] = bflo(x1.z); v[13] = bfhi(x1.z); v[14] = bflo(x1.w); v[15] = bfhi(x1.w);
  } else if constexpr (C == 384) {
    const uint2 x0 = __ldg(reinterpret_cast<const uint2*>(rp + (l << 2)));
    const uint2 x1 = __ldg(reinterpret_cast<const uint2*>(rp + 128 + (l << 2)));
    const uint2 x2 = __ldg(reinterpret_cast<const uint2*>(rp + 256 + (l << 2)));
    v[0] = bflo(x0.x); v[1] = bfhi(x0.x); v[2] = bflo(x0.y); v[3] = bfhi(x0.y);
    v[4] = bflo(x1.x); v[5] = bfhi(x1.x); v[6] = bflo(x1.y); v[7] = bfhi(x1.y);
    v[8] = bflo(x2.x); v[9] = bfhi(x2.x); v[10] = bflo(x2.y); v[11] = bfhi(x2.y);
  } else {
    const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(rp + (l << 3)));
    v[0] = bflo(x0.x); v[1] = bfhi(x0.x); v[2] = bflo(x0.y); v[3] = bfhi(x0.y);
    v[4] = bflo(x0.z); v[5] = bfhi(x0.z); v[6] = bflo(x0.w); v[7] = bfhi(x0.w);
  }
#pragma unroll
  for (int e = 0; e < EPL; ++e) { s += v[e]; }
#pragma unroll
  for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(0xffffffffu, s, o); }
  const float mean = s * (1.f / C);
#pragma unroll
  for (int e = 0; e < EPL; ++e) { const float d = v[e] - mean; ss = fmaf(d, d, ss); }
#pragma unroll
  for (int o = 16; o; o >>= 1) { ss += __shfl_xor_sync(0xffffffffu, ss, o); }
  const float r = rsqrtf(ss * (1.f / C) + 1e-5f);
  const float nmr = -mean * r;
  uint8_t* op = out + row * C;
  if constexpr (C == 512) {
    const int c0 = l << 3, c1 = 256 + c0;
    uint32_t w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int ch = (i < 2) ? (c0 + i * 4) : (c1 + (i - 2) * 4);
      const float4 g4 = __ldg(reinterpret_cast<const float4*>(gamma + ch));
      const float4 b4 = __ldg(reinterpret_cast<const float4*>(beta + ch));
      const float* vp = v + i * 4;
      w[i] = pack_e4x2(fmaf(fmaf(vp[0], r, nmr), g4.x, b4.x) * F8_XSC, fmaf(fmaf(vp[1], r, nmr), g4.y, b4.y) * F8_XSC) |
             (pack_e4x2(fmaf(fmaf(vp[2], r, nmr), g4.z, b4.z) * F8_XSC, fmaf(fmaf(vp[3], r, nmr), g4.w, b4.w) * F8_XSC) << 16);
    }
    *reinterpret_cast<uint2*>(op + c0) = make_uint2(w[0], w[1]);
    *reinterpret_cast<uint2*>(op + c1) = make_uint2(w[2], w[3]);
  } else if constexpr (C == 384) {
#pragma unroll
    for (int sl = 0; sl < 3; ++sl) {
      const int ch = sl * 128 + (l << 2);
      const float4 g4 = __ldg(reinterpret_cast<const float4*>(gamma + ch));
      const float4 b4 = __ldg(reinterpret_cast<const float4*>(beta + ch));
      const float* vp = v + sl * 4;
      const uint32_t wv =
          pack_e4x2(fmaf(fmaf(vp[0], r, nmr), g4.x, b4.x) * F8_XSC, fmaf(fmaf(vp[1], r, nmr), g4.y, b4.y) * F8_XSC) |
          (pack_e4x2(fmaf(fmaf(vp[2], r, nmr), g4.z, b4.z) * F8_XSC, fmaf(fmaf(vp[3], r, nmr), g4.w, b4.w) * F8_XSC) << 16);
      *reinterpret_cast<uint32_t*>(op + ch) = wv;
    }
  } else {
    const int c0 = l << 3;
    uint32_t w[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int ch = c0 + i * 4;
      const float4 g4 = __ldg(reinterpret_cast<const float4*>(gamma + ch));
      const float4 b4 = __ldg(reinterpret_cast<const float4*>(beta + ch));
      const float* vp = v + i * 4;
      w[i] = pack_e4x2(fmaf(fmaf(vp[0], r, nmr), g4.x, b4.x) * F8_XSC, fmaf(fmaf(vp[1], r, nmr), g4.y, b4.y) * F8_XSC) |
             (pack_e4x2(fmaf(fmaf(vp[2], r, nmr), g4.z, b4.z) * F8_XSC, fmaf(fmaf(vp[3], r, nmr), g4.w, b4.w) * F8_XSC) << 16);
    }
    *reinterpret_cast<uint2*>(op + c0) = make_uint2(w[0], w[1]);
  }
#endif
}

template <bool OUT8>
__global__ void __launch_bounds__(NTHR, 1) glu90Fp8K(const __grid_constant__ Params8 p) {
#if LF_GLU90
  constexpr int NST8 = OUT8 ? F8_NST8 : F8_NST16;
  constexpr int OUTB8 = OUT8 ? F8_OUTB8 : F8_OUTB16;
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + NST8 * F8_STAGE + 2 * OUTB8);
  uint64_t* empty = full + NST8;
  uint64_t* order = empty + NST8;
  const int wg = threadIdx.x / 128, t = threadIdx.x % 128;
  if (threadIdx.x == 0) {
    for (int i = 0; i < NST8; ++i) { mbar_init(&full[i], 1); mbar_init(&empty[i], 1); }
    mbar_init(&order[0], 1); mbar_init(&order[1], 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (t == 0) {
      int s = 0; uint32_t ph = 0;
      for (int tile = blockIdx.x; tile < p.num_tiles; tile += gridDim.x) {
        int m0, n0;
        decodeTile8(tile, p.tiles_m, p.tiles_n, m0, n0);
        for (int k = 0; k < p.kc; ++k) {
          mbar_wait(&empty[s], ph ^ 1);
          uint8_t* st = smem + s * F8_STAGE;
          mbar_expect(&full[s], F8_STAGE);
          tma3(st, &p.tm_x, &full[s], k * F8_KC, m0);
          tma3(st + BM * F8_KC, &p.tm_w, &full[s], k * F8_KC, n0);
          if (++s == NST8) { s = 0; ph ^= 1; }
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
  const int cw = wg - 1, w = t / 32, l = t % 32;
  uint8_t* outs = smem + NST8 * F8_STAGE + cw * OUTB8;
  const float inv1 = p.inv1;
  const float hsc = p.hsc;
  uint32_t tl = 0, mine = 0;
  for (int tile = blockIdx.x; tile < p.num_tiles; tile += gridDim.x, ++tl) {
    if ((int)(tl & 1) != cw) continue;
    int m0, n0;
    decodeTile8(tile, p.tiles_m, p.tiles_n, m0, n0);
    float acc[128];
    mbar_wait(&order[cw], (mine & 1) ^ (cw == 0 ? 1u : 0u));
    const uint32_t seq0 = tl * p.kc, s0 = seq0 % NST8;
    mbar_wait(&full[s0], (seq0 / NST8) & 1);
    const uint32_t a0 = su32(smem + s0 * F8_STAGE), b0 = a0 + BM * F8_KC;
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    chunk256s8<1>(acc, desc128(a0), desc128(b0));
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    int prev = (int)s0;
    for (int k = 1; k < p.kc; ++k) {
      const uint32_t seq = seq0 + k, s = seq % NST8;
      mbar_wait(&full[s], (seq / NST8) & 1);
      const uint32_t a = su32(smem + s * F8_STAGE), b = a + BM * F8_KC;
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      chunk256s8<0>(acc, desc128(a), desc128(b));
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
      if (t == 0) mbar_arrive(&empty[prev]);
      prev = (int)s;
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    if (t == 0) { mbar_arrive(&empty[prev]); mbar_arrive(&order[1 - cw]); }
    ++mine;
    fence_regs(acc);
    const int rl = w * 16 + l / 4, q = l & 3;
    if (t == 0) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
    asm volatile("bar.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
    if constexpr (OUT8) {
      const uint32_t sw0 = (uint32_t)(rl & 7) << 4;
      const uint32_t sw1 = (uint32_t)((rl + 8) & 7) << 4;
#pragma unroll
      for (int j = 0; j < HN / 8; ++j) {
        const int c = 8 * j + 2 * q;
        const float ya0 = acc[4 * j + 0] * inv1, yb0 = acc[4 * (j + HN / 8) + 0] * inv1;
        const float ya1 = acc[4 * j + 1] * inv1, yb1 = acc[4 * (j + HN / 8) + 1] * inv1;
        const float ya2 = acc[4 * j + 2] * inv1, yb2 = acc[4 * (j + HN / 8) + 2] * inv1;
        const float ya3 = acc[4 * j + 3] * inv1, yb3 = acc[4 * (j + HN / 8) + 3] * inv1;
        *reinterpret_cast<uint16_t*>(outs + rl * HN + ((uint32_t)c ^ sw0)) =
            (uint16_t)pack_e4x2(ya0 * sigm(ya0) * yb0 * hsc, ya1 * sigm(ya1) * yb1 * hsc);
        *reinterpret_cast<uint16_t*>(outs + (rl + 8) * HN + ((uint32_t)c ^ sw1)) =
            (uint16_t)pack_e4x2(ya2 * sigm(ya2) * yb2 * hsc, ya3 * sigm(ya3) * yb3 * hsc);
      }
    } else {
      __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(outs);
      const uint32_t sw0 = (uint32_t)(rl & 7) << 3;
      const uint32_t sw1 = (uint32_t)((rl + 8) & 7) << 3;
#pragma unroll
      for (int j = 0; j < HN / 8; ++j) {
        const int c = 8 * j + 2 * q;
        const float ya0 = acc[4 * j + 0] * inv1, yb0 = acc[4 * (j + HN / 8) + 0] * inv1;
        const float ya1 = acc[4 * j + 1] * inv1, yb1 = acc[4 * (j + HN / 8) + 1] * inv1;
        const float ya2 = acc[4 * j + 2] * inv1, yb2 = acc[4 * (j + HN / 8) + 2] * inv1;
        const float ya3 = acc[4 * j + 3] * inv1, yb3 = acc[4 * (j + HN / 8) + 3] * inv1;
        __nv_bfloat16* half_ = ob + (c / 64) * 64 * 64;
        *reinterpret_cast<uint32_t*>(half_ + rl * 64 + ((uint32_t)(c & 63) ^ sw0)) =
            pack_bf16(ya0 * sigm(ya0) * yb0, ya1 * sigm(ya1) * yb1);
        *reinterpret_cast<uint32_t*>(half_ + (rl + 8) * 64 + ((uint32_t)(c & 63) ^ sw1)) =
            pack_bf16(ya2 * sigm(ya2) * yb2, ya3 * sigm(ya3) * yb3);
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("bar.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
    if (t == 0) {
      const int hcol = (n0 / BN) * HN;
      if constexpr (OUT8) {
        tma_store3(&p.tm_o, outs, hcol, m0);
      } else {
        tma_store3(&p.tm_o, outs, hcol, m0);
        tma_store3(&p.tm_o, outs + 64 * 64 * 2, hcol + 64, m0);
      }
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
  }
  if (t == 0) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
#endif
}

// W1 [C][2I] half -> [2I][C] e4m3 in glu90 tile order (128a | 128b), scaled by s1
__global__ void packW1e4K(const half* __restrict__ W1, uint8_t* __restrict__ out, float s1, int C, int I) {
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t tot = (size_t)2 * I * C;
  if (idx >= tot) return;
  const int n = (int)(idx / C), k = (int)(idx % C);
  const int tile = n / BN, q = n % BN;
  const int col = q < HN ? tile * HN + q : I + tile * HN + (q - HN);
  const __nv_fp8_e4m3 v(__half2float(W1[(size_t)k * 2 * I + col]) * s1);
  out[idx] = *reinterpret_cast<const uint8_t*>(&v);
}

// W2 [I][C] half -> [C][I] e4m3 (K-major for fp8GemmTN), scaled by s2
__global__ void packW2e4K(const half* __restrict__ W2, uint8_t* __restrict__ out, float s2, int I, int C) {
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t tot = (size_t)I * C;
  if (idx >= tot) return;
  const int c = (int)(idx / I), k = (int)(idx % I);
  const __nv_fp8_e4m3 v(__half2float(W2[(size_t)k * C + c]) * s2);
  out[idx] = *reinterpret_cast<const uint8_t*>(&v);
}

inline bool use8(int C, int I, size_t rows) {
  static const bool on = fp8TriHopper() && !(getenv("AF3_GLU90_FP8") && !atoi(getenv("AF3_GLU90_FP8")));
  return on && (C == 256 || C == 384 || C == 512) && I % HN == 0 && rows >= 16384;
}
inline bool down8On() {
  static const bool on = !(getenv("AF3_GLU90_DOWN8") && !atoi(getenv("AF3_GLU90_DOWN8")));
  return on;
}

struct Packed8 { uint8_t* w1; uint8_t* w2; float s1; float s2; };
inline Packed8 packed8(const std::string& pre, int C, int I, bool needW2) {
  static LF_TLS std::map<std::string, Packed8> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& kv : cache) {
        if (kv.second.w1) CK(cudaFreeAsync(kv.second.w1, STREAM));
        if (kv.second.w2) CK(cudaFreeAsync(kv.second.w2, STREAM));
      }
      cache.clear();
    });
    hooked = true;
  }
  auto& p = cache[pre];
  if (!p.w1) {
    const half* W1 = Wh(pre + ".transition1");
    const size_t e1 = (size_t)2 * I * C;
    const float mx1 = tri90::absMaxH(W1, e1);
    p.s1 = mx1 > 0.f ? exp2f(floorf(log2f(448.f / mx1))) : 1.f;
    p.w1 = poolAllocT<uint8_t>(e1);
    packW1e4K<<<(unsigned)((e1 + 255) / 256), 256, 0, STREAM>>>(W1, p.w1, p.s1, C, I);
  }
  if (needW2 && !p.w2) {
    const half* W2 = Wh(pre + ".transition2");
    const size_t e2 = (size_t)I * C;
    const float mx2 = tri90::absMaxH(W2, e2);
    p.s2 = mx2 > 0.f ? exp2f(floorf(log2f(448.f / mx2))) : 1.f;
    p.w2 = poolAllocT<uint8_t>(e2);
    packW2e4K<<<(unsigned)((e2 + 255) / 256), 256, 0, STREAM>>>(W2, p.w2, p.s2, I, C);
  }
  return p;
}

// e4m3 widening writing bf16 gated [rows][I] (OUT8=false) or e4m3 gated + fp8GemmTN down-proj (OUT8=true)
inline void up8Bf16(const __nv_bfloat16* x, size_t rows, int C, int I, const std::string& pre,
                    uint8_t* x8, __nv_bfloat16* gated) {
  const Packed8 w = packed8(pre, C, I, false);
  const float* gamma = W(pre + ".inputLayerNormScale");
  const float* beta = W(pre + ".inputLayerNormOffset");
  const unsigned nb = (unsigned)((rows + 7) / 8);
  if (C == 512) lnPairE4K<512><<<nb, 256, 0, STREAM>>>(x, gamma, beta, x8, (long long)rows);
  else if (C == 384) lnPairE4K<384><<<nb, 256, 0, STREAM>>>(x, gamma, beta, x8, (long long)rows);
  else lnPairE4K<256><<<nb, 256, 0, STREAM>>>(x, gamma, beta, x8, (long long)rows);
  Params8 p{};
  p.tm_x = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, x8, {(uint64_t)C, rows, 1}, {(uint64_t)C, rows * C},
                      {F8_KC, BM, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_w = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w.w1, {(uint64_t)C, (uint64_t)2 * I, 1},
                      {(uint64_t)C, (uint64_t)2 * I * C}, {F8_KC, BN, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_o = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, gated, {(uint64_t)I, rows, 1}, {(uint64_t)I * 2, rows * I * 2},
                      {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.inv1 = 1.f / (F8_XSC * w.s1); p.hsc = 0.f;
  p.rows = (long long)rows; p.I = I; p.kc = C / F8_KC;
  p.tiles_n = 2 * I / BN; p.tiles_m = (int)((rows + BM - 1) / BM);
  p.num_tiles = p.tiles_m * p.tiles_n;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  static LF_TLS bool attr16 = false;
  if (!attr16) { smemAttrNamed((glu90Fp8K<false>), (size_t)F8_SMEM16, "glu90::glu90Fp8K<bf16>"); attr16 = true; }
  glu90Fp8K<false><<<(unsigned)std::min(p.num_tiles, sms), NTHR, F8_SMEM16, STREAM>>>(p);
}

inline void upDown8(const __nv_bfloat16* x, __nv_bfloat16* dst, size_t rows, int C, int I, const std::string& pre,
                    uint8_t* x8, uint8_t* gated8) {
  // (x0.25, saturation at 1,792: at x2 the 384- and 512-channel models clipped 1,300-7,500 values a 261-token fold and at
  // x0.5 OpenDDE still 70 - the gated activation has a long tail. LF_E8_SAT=1 counts them)
  static const float hsc = getenv("AF3_GLU90_HSC") ? (float)atof(getenv("AF3_GLU90_HSC")) : 0.25f;
  const Packed8 w = packed8(pre, C, I, true);
  const float* gamma = W(pre + ".inputLayerNormScale");
  const float* beta = W(pre + ".inputLayerNormOffset");
  const unsigned nb = (unsigned)((rows + 7) / 8);
  if (C == 512) lnPairE4K<512><<<nb, 256, 0, STREAM>>>(x, gamma, beta, x8, (long long)rows);
  else if (C == 384) lnPairE4K<384><<<nb, 256, 0, STREAM>>>(x, gamma, beta, x8, (long long)rows);
  else lnPairE4K<256><<<nb, 256, 0, STREAM>>>(x, gamma, beta, x8, (long long)rows);
  Params8 p{};
  p.tm_x = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, x8, {(uint64_t)C, rows, 1}, {(uint64_t)C, rows * C},
                      {F8_KC, BM, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_w = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w.w1, {(uint64_t)C, (uint64_t)2 * I, 1},
                      {(uint64_t)C, (uint64_t)2 * I * C}, {F8_KC, BN, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_o = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gated8, {(uint64_t)I, rows, 1}, {(uint64_t)I, rows * I},
                      {HN, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.inv1 = 1.f / (F8_XSC * w.s1); p.hsc = hsc;
  p.rows = (long long)rows; p.I = I; p.kc = C / F8_KC;
  p.tiles_n = 2 * I / BN; p.tiles_m = (int)((rows + BM - 1) / BM);
  p.num_tiles = p.tiles_m * p.tiles_n;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  static LF_TLS bool attr8 = false;
  if (!attr8) { smemAttrNamed((glu90Fp8K<true>), (size_t)F8_SMEM8, "glu90::glu90Fp8K<e4m3>"); attr8 = true; }
  glu90Fp8K<true><<<(unsigned)std::min(p.num_tiles, sms), NTHR, F8_SMEM8, STREAM>>>(p);
  fp8GemmTN(C, (int)rows, I, 1.f / (hsc * w.s2), w.w2, I, 0, gated8, I, 0, dst, C, 0, 1, CUDA_R_16BF, 1.f);
}
}  // namespace glu90
