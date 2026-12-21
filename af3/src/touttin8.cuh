// AF3 8-bit --approx, adapted from WARP 3437e9f9 and NEON 4bbe272d.
// Three consumer warpgroups keep 96 KiB of weights resident. Each
// uses 40 KiB for the pair, transposed product and outgoing stores.
// The outgoing update remains BF16. Its incoming projection uses
// shifted LayerNorm and half accumulation on E4M3 operands.
#pragma once
namespace tin90 {
__global__ void foldZeroSum4i64K(const half* __restrict__ Wp, const half* __restrict__ Wgate,
                                 const float* __restrict__ g, const float* __restrict__ b, half* __restrict__ dst) {
  const int n = (int)blockIdx.x, k = (int)threadIdx.x;
  const int P = n >> 6, isGate = (n >> 5) & 1, r32 = n & 31;
  const float w = __half2float((isGate ? Wgate : Wp)[(size_t)k * 256 + (size_t)(32 * P + r32)]);
  const float a = g[k] * w;
  float sA = a, sB = b[k] * w;
#pragma unroll
  for (int o = 16; o; o >>= 1) { sA += __shfl_xor_sync(~0u, sA, o); sB += __shfl_xor_sync(~0u, sB, o); }
  __shared__ float pA[4], pB[4];
  if ((k & 31) == 0) { pA[k >> 5] = sA; pB[k >> 5] = sB; }
  __syncthreads();
  const float delta = (4.f * (pB[0] + pB[1] + pB[2] + pB[3]) - (pA[0] + pA[1] + pA[2] + pA[3])) * (1.f / C);
  dst[(size_t)n * C + k] = __float2half_rn((isGate ? 0.5f : 1.f) * (a + delta));
}
inline const half* packed4iFolded64(const half* Wp, const half* Wgate, const float* g, const float* b) {
  struct Key {
    const half *wp, *wg; const float *g, *b;
    bool operator<(const Key& o) const { return std::tie(wp, wg, g, b) < std::tie(o.wp, o.wg, o.g, o.b); }
  };
  static LF_TLS std::map<Key, half*> made;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { for (auto& e : made) CK(cudaFreeAsync(e.second, STREAM)); made.clear(); }); hooked = true; }
  const Key key{ Wp, Wgate, g, b };
  auto it = made.find(key);
  if (it != made.end()) return it->second;
  if (capturingNow()) return nullptr;
  half* d;
  CK(cudaMalloc(&d, (size_t)512 * C * 2));
  foldZeroSum4i64K<<<512, C, 0, STREAM>>>(Wp, Wgate, g, b, d);
  return made[key] = d;
}

}  // namespace tin90

namespace tout90 {
__global__ void foldLnK(const half* __restrict__ w, const float* __restrict__ g, const float* __restrict__ b, const float* __restrict__ bias0,
                        half* __restrict__ t, float* __restrict__ bias) {
  const int n = blockIdx.x, k = threadIdx.x;                         // a block an output column, a thread an input channel
  const float wk = __half2float(w[(size_t)k * C + n]);
  t[(size_t)n * C + k] = __float2half_rn(g[k] * wk);                  // K-major: [n][k]
  float v = b[k] * wk;
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  __shared__ float part[C / 32];
  if ((k & 31) == 0) part[k >> 5] = v;
  __syncthreads();
  if (k == 0) bias[n] = part[0] + part[1] + part[2] + part[3] + (bias0 ? bias0[n] : 0.f);
}
struct Folded { const half* w; const float* bias; };
// made once a (weight, scale) pair and forgotten with the other derived weights (the weights are the model's, never a job's)
inline Folded foldLn(const half* w, const float* g, const float* b, const float* bias0) {
  struct Key { const half* w; const float* g; const float* b; const float* z; bool operator<(const Key& o) const {
    return std::tie(w, g, b, z) < std::tie(o.w, o.g, o.b, o.z); } };
  static LF_TLS std::map<Key, std::pair<half*, float*>> made;       // (one allocation a pair: the weight, then its bias)
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] { for (auto& e : made) CK(cudaFreeAsync(e.second.first, STREAM)); made.clear(); });
    hooked = true;
  }
  const Key key{ w, g, b, bias0 };
  auto it = made.find(key);
  if (it != made.end()) return { it->second.first, it->second.second };
  if (capturingNow()) return {};
  half* t;
  CK(cudaMalloc(&t, (size_t)C * C * 2 + (size_t)C * 4));
  float* bias = reinterpret_cast<float*>(t + C * C);
  foldLnK<<<C, C, 0, STREAM>>>(w, g, b, bias0, t, bias);
  made[key] = { t, bias };
  return { t, bias };
}
__device__ __forceinline__ uint32_t e8x2t(float lo, float hi) {
  uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(r) : "f"(lo), "f"(hi)); return (uint32_t)r;
}
__device__ __forceinline__ void e8Frag(uint32_t (&a8)[4][4], const uint32_t (&a)[8][4]) {
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    a8[j][0] = a[2 * j][0] | (a[2 * j][2] << 16); a8[j][1] = a[2 * j][1] | (a[2 * j][3] << 16);
    a8[j][2] = a[2 * j + 1][0] | (a[2 * j + 1][2] << 16); a8[j][3] = a[2 * j + 1][1] | (a[2 * j + 1][3] << 16);
  }
}
__global__ void toutPackE8K(const half* w, uint8_t* out, float scale) {
  const int n = blockIdx.x, k = threadIdx.x;      // (<<<128, 128>>>)
  const int ch = (k & ~15) + 8 * ((k & 3) >> 1) + 2 * ((k >> 2) & 3) + (k & 1);
  const __nv_fp8_e4m3 e(__half2float(w[(size_t)n * 128 + ch]) * scale);
  out[(size_t)n * 128 + k] = *reinterpret_cast<const uint8_t*>(&e);
}
__global__ void toutAbsMaxK(const half* w, int n, unsigned* out) {
  float m = 0.f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) { const float v = fabsf(__half2float(w[i])); m = v <= 65504.f ? fmaxf(m, v) : __int_as_float(0x7f800000); }
  for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
  if ((threadIdx.x & 31) == 0) atomicMax(out, __float_as_uint(m));
}
struct E8W { const uint8_t* w = nullptr; float inv = 0.f; };
// a folded [128][128] K-major f16 weight -> e4m3, K permuted (toutPackE8K) at 2^e = the largest power of two keeping max|w| 2^e <= 448;
// made once a weight, outside a capture (none made inside one: the f16 form then)
inline E8W e8Weight(const half* w) {
  static LF_TLS std::map<const half*, E8W> made;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] { for (auto& e : made) if (e.second.w) CK(cudaFreeAsync(const_cast<uint8_t*>(e.second.w), STREAM)); made.clear(); });
    hooked = true;
  }
  auto it = made.find(w);
  if (it != made.end()) return it->second;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  if (cap != cudaStreamCaptureStatusNone) return E8W{};
  unsigned* dmax; uint8_t* buf;
  CK(cudaMalloc(&dmax, 4)); CK(cudaMemsetAsync(dmax, 0, 4, STREAM));
  toutAbsMaxK<<<1, 1024, 0, STREAM>>>(w, C * C, dmax);
  unsigned bits = 0; CK(cudaMemcpyAsync(&bits, dmax, 4, cudaMemcpyDeviceToHost, STREAM)); CK(cudaStreamSynchronize(STREAM));
  CK(cudaFree(dmax));
  float mx; memcpy(&mx, &bits, 4);
  if (!std::isfinite(mx)) return made[w] = E8W{};   // (a non-finite folded weight: this weight stays on the f16 path)
  const int e = mx > 0.f ? (int)std::floor(std::log2(448.f / mx)) : 0;
  CK(cudaMalloc(&buf, (size_t)C * C));
  toutPackE8K<<<C, C, 0, STREAM>>>(w, buf, std::ldexp(1.f, e));
  return made[w] = E8W{ buf, std::ldexp(1.f, -e) };
}
inline uint32_t bf16x2Pow2(float v) { uint32_t b; memcpy(&b, &v, 4); b >>= 16; return b | (b << 16); }   // (a power of two: exact)
inline CUtensorMap e8Map(const uint8_t* w) {
  return tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w, { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C, (uint64_t)C * C }, { 128, 128, 1 },
                    CU_TENSOR_MAP_SWIZZLE_128B);
}
struct FuseTin {
  const half* packedWin = nullptr;
  __nv_bfloat16 *a16 = nullptr, *b16 = nullptr;
  bool done = false;
  const uint8_t* win8 = nullptr;
  uint8_t *a8 = nullptr, *b8 = nullptr;
  int pitch = 0;
  Folded fo{}, fg{};
  E8W eo{}, eg{};
};

struct LayTT8 {
  static constexpr int R = 3, WG_SZ = 40960;     // 16K sP + 16K sProd + 8K sOut
  static constexpr int WO_O  = R * WG_SZ;        // 122,880
  static constexpr int WG_O  = WO_O + 16384;     // 139,264
  static constexpr int WIN_O = WG_O + 16384;     // 155,648
  static constexpr int F_O   = WIN_O + 65536;    // 221,184 (128 f32 ob + 64 u32 gb_bf16)
  static constexpr int BAR_O = F_O + 1024;       // 222,208
  static constexpr int SMEM  = BAR_O + (2 * R + 2) * 8 + 16;  // 222,288 <= 232,448
  static constexpr int NTHR  = R * 128;
};
static_assert(LayTT8::SMEM <= 232448, "toutgTin90K8 shared memory");

// One stable device pointer per outgoing projection. A scale is valid
// for this fold only after that projection ran in its first trunk pass.
inline LF_TLS int productPass = -1;
constexpr int productLimit = 256;
inline LF_TLS float* productPool = nullptr;
inline LF_TLS std::map<std::string, int> productSlots;
inline float* scaleFor(const std::string& site) {
  auto it = productSlots.find(site);
  if (it != productSlots.end())
    return it->second < 0 ? nullptr : productPool + it->second;
  if (productPass != 0 || productSlots.size() >= productLimit) return nullptr;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      if (productPool) CK(cudaFreeAsync(productPool, STREAM));
      productPool = nullptr;
      productSlots.clear();
    });
    hooked = true;
  }
  constexpr size_t bytes = sizeof(float) * productLimit;
  if (!productPool) CK(cudaMallocAsync(&productPool, bytes, STREAM));
  if (productSlots.empty()) CK(cudaMemsetAsync(productPool, 0x7f, bytes, STREAM));
  const int slot = (int)productSlots.size();
  productSlots.emplace(site, slot);
  return productPool + slot;
}

// Zero marks a nonfinite input. Untouched slots contain the memset sentinel.
inline void finishProductCalibration() {
  if (productSlots.empty()) return;
  unsigned bits[productLimit];
  CK(cudaMemcpyAsync(bits, productPool, sizeof(float) * productSlots.size(),
                     cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM));
  for (auto& it : productSlots) {
    const int slot = it.second;
    if (slot < 0 || bits[slot] < (80u << 23) || bits[slot] > (144u << 23) ||
        (bits[slot] & 0x7fffffu)) it.second = -1;
  }
}

struct ParamsTT8 {
  CUtensorMap mprod, mp, mwo, mwg, mwin, ma, mb;
  const float *ob, *gb;
  int L, Lp, tilesRow, tiles;
  uint32_t e8kg; float e8io;
  float* productScale;
};

#if LF_GIN90
__device__ __forceinline__ void tt8FenceF32(float (&a)[32]) {
#pragma unroll
  for (int i = 0; i < 32; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}
__device__ __forceinline__ void tt8FenceR16(uint32_t (&a)[16]) {
  asm volatile("" : "+r"(a[0]),"+r"(a[1]),"+r"(a[2]),"+r"(a[3]),"+r"(a[4]),"+r"(a[5]),"+r"(a[6]),"+r"(a[7]),
                    "+r"(a[8]),"+r"(a[9]),"+r"(a[10]),"+r"(a[11]),"+r"(a[12]),"+r"(a[13]),"+r"(a[14]),"+r"(a[15]) :: "memory");
}
template <int OFF, int SD = 1>
__device__ __forceinline__ void tt8Mma64(float (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, ds, 0, 1, 1;\n}\n"
      : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),
        "=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),
        "=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),
        "=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(lo),"r"(hi),"n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, ds, 1, 1, 1;\n}\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
        "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
        "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
        "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(lo),"r"(hi),"n"(OFF >> 4));
  }
}
template <int OFF, int SD = 1>
__device__ __forceinline__ void tt8MmaE8H(uint32_t (&d)[16], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %20, %22;\nmov.b64 ds, {l, %21};\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, ds, 0, 1, 1;\n}\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),
        "=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(lo),"r"(hi),"n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %20, %22;\nmov.b64 ds, {l, %21};\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, ds, 1, 1, 1;\n}\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
        "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(lo),"r"(hi),"n"(OFF >> 4));
  }
}
template <int P>
__device__ __forceinline__ void tt8Prod64E8(uint32_t (&acc)[16], const uint32_t (&a8)[4][4], uint32_t lo, uint32_t hi) {
  tt8MmaE8H<P * 8192, 0>(acc, a8[0], lo, hi); tt8MmaE8H<P * 8192 + 32, 1>(acc, a8[1], lo, hi);
  tt8MmaE8H<P * 8192 + 64, 1>(acc, a8[2], lo, hi); tt8MmaE8H<P * 8192 + 96, 1>(acc, a8[3], lo, hi);
}
#endif

template <bool Product8, bool Calibrate>
__global__ void __launch_bounds__(LayTT8::NTHR, 1) toutgTin90K8(const __grid_constant__ ParamsTT8 p) {
#if LF_GIN90 && defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using namespace tr90;
  constexpr int R = LayTT8::R;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sWo  = smem + LayTT8::WO_O;
  uint8_t* sWg  = smem + LayTT8::WG_O;
  uint8_t* sWin = smem + LayTT8::WIN_O;
  float* sOb    = reinterpret_cast<float*>(smem + LayTT8::F_O);
  uint32_t* sGb = reinterpret_cast<uint32_t*>(sOb + tout90::C);
  uint64_t* fullP    = reinterpret_cast<uint64_t*>(smem + LayTT8::BAR_O);
  uint64_t* fullProd = fullP + R;
  uint64_t* wBarOG   = fullProd + R;
  uint64_t* wBarIn   = wBarOG + 1;

  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  if (tid < tout90::C) sOb[tid] = p.ob[tid];
  if (tid < tout90::C / 2) sGb[tid] = packB(0.5f * p.gb[2 * tid], 0.5f * p.gb[2 * tid + 1]);
  if (tid == 0) {
    for (int s = 0; s < R; ++s) { barInit(fullP + s, 1); barInit(fullProd + s, 1); }
    barInit(wBarOG, 1); barInit(wBarIn, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wBarOG, 32768);
    tma3(su(sWo), &p.mwo, wBarOG, 0, 0);
    tma3(su(sWg), &p.mwg, wBarOG, 0, 0);
    barExpect(wBarIn, 65536);
    tma3(su(sWin), &p.mwin, wBarIn, 0, 0);
    tma3(su(sWin) + 32768, &p.mwin, wBarIn, 0, 256);
  }
  __syncthreads();

  const int stride = (int)gridDim.x * R, first = (int)blockIdx.x + wg * (int)gridDim.x;
  const int nIter = first < p.tiles ? (p.tiles - first + stride - 1) / stride : 0;
  const bool issuer = wiw == 0 && lane == 0;
  uint8_t* wgBase = smem + wg * LayTT8::WG_SZ;
  uint8_t* sP    = wgBase;
  uint8_t* sProd = wgBase + 16384;
  uint8_t* sOut  = wgBase + 32768;
  const uint32_t uP = su(sP), uProd = su(sProd), uOut = su(sOut);

  auto load3 = [&](uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                 :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
  };
  auto store3 = [&](const CUtensorMap* m, uint32_t src, int c0, int c1, int c2) {
    asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                 :: "l"(m), "r"(src), "r"(c0), "r"(c1), "r"(c2) : "memory");
  };
  auto issueP = [&](int k) {
    const int t = first + k * stride;
    const int i = t / p.tilesRow, j0 = (t % p.tilesRow) * 64;
    barExpect(fullP + wg, 16384);
    load3(uP,        &p.mp, fullP + wg, 0,  i, j0);
    load3(uP + 8192, &p.mp, fullP + wg, 64, i, j0);
  };
  auto issueProd = [&](int k) {
    const int t = first + k * stride;
    const int i = t / p.tilesRow, j0 = (t % p.tilesRow) * 64;
    barExpect(fullProd + wg, Product8 ? 8192 : 16384);
    load3(uProd, &p.mprod, fullProd + wg, j0, i, 0);
  };

  if (issuer && nIter > 0) { issueP(0); issueProd(0); }

  const uint64_t dwo = desc(su(sWo)), dwg = desc(su(sWg)), dwin = desc(su(sWin));
  const uint32_t wolo = (uint32_t)dwo, wohi = (uint32_t)(dwo >> 32);
  const uint32_t wglo = (uint32_t)dwg, wghi = (uint32_t)(dwg >> 32);
  const uint32_t winlo = (uint32_t)dwin, winhi = (uint32_t)(dwin >> 32);

  unsigned peak = 0;
  float epsilon = 1e-5f;
  if constexpr (Product8) {
    const float scale = *p.productScale;
    // Keep the original normalization in the scaled product domain.
    epsilon *= scale * scale;
  }
  for (int k = 0; k < nIter; ++k) {
    const int t = first + k * stride;
    const int i = t / p.tilesRow, j0 = (t % p.tilesRow) * 64;
    float saY = 0.f, sbY = 0.f, vaY = 0.f, vbY = 0.f;
    {
      // 1) LN_in(pair) from sP -> af8, then Wg half 0 (m64n64k32)
      barWait(fullP + wg, k & 1);
      uint32_t af8[4][4];
      {
        uint32_t af[KS][4];
        const int m = lane >> 3, r8 = lane & 7;
        const uint32_t row = 16 * wiw + 8 * (m & 1) + r8;
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          const uint32_t chunk = 2 * (ks & 3) + (m >> 1);
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(af[ks][0]),"=r"(af[ks][1]),"=r"(af[ks][2]),"=r"(af[ks][3])
                       : "r"(uP + (ks >> 2) * 8192 + row * 128 + ((chunk ^ (row & 7)) << 4)) : "memory");
        }
        float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          const float a0 = bflo(af[ks][0]), a1 = bfhi(af[ks][0]), a2 = bflo(af[ks][2]), a3 = bfhi(af[ks][2]);
          const float b0 = bflo(af[ks][1]), b1 = bfhi(af[ks][1]), b2 = bflo(af[ks][3]), b3 = bfhi(af[ks][3]);
          sa += (a0 + a1) + (a2 + a3); va = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, va))));
          sb += (b0 + b1) + (b2 + b3); vb = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, fmaf(b3, b3, vb))));
        }
        sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
        sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
        va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
        vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
        const float mA = sa * (1.f / tout90::C), mB = sb * (1.f / tout90::C);
        const float rA = rsqrtf(fmaxf(fmaf(-mA, mA, va * (1.f / tout90::C)), 0.f) + 1e-5f);
        const float rB = rsqrtf(fmaxf(fmaf(-mB, mB, vb * (1.f / tout90::C)), 0.f) + 1e-5f);
        const float mArA = -mA * rA, mBrB = -mB * rB;
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          af[ks][0] = e8x2t(fmaf(bflo(af[ks][0]), rA, mArA), fmaf(bfhi(af[ks][0]), rA, mArA));
          af[ks][1] = e8x2t(fmaf(bflo(af[ks][1]), rB, mBrB), fmaf(bfhi(af[ks][1]), rB, mBrB));
          af[ks][2] = e8x2t(fmaf(bflo(af[ks][2]), rA, mArA), fmaf(bfhi(af[ks][2]), rA, mArA));
          af[ks][3] = e8x2t(fmaf(bflo(af[ks][3]), rB, mBrB), fmaf(bfhi(af[ks][3]), rB, mBrB));
        }
        e8Frag(af8, af);
      }
      if (k == 0) barWait(wBarOG, 0);
      float acc[32];
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) fenceR4(af8[jj]);
      wgFence();
      tt8Mma64<0, 0>(acc, af8[0], wglo, wghi); tt8Mma64<32>(acc, af8[1], wglo, wghi);
      tt8Mma64<64>(acc, af8[2], wglo, wghi);   tt8Mma64<96>(acc, af8[3], wglo, wghi);
      wgCommit();

      // 2) While Wg half 0 runs, wait sProd, load & LN_c(prod_T) -> fa8, and prefetch sProd(k+1)
      barWait(fullProd + wg, k & 1);
      uint32_t fa8[4][4];
      {
        uint32_t fa[KS][4];
        if constexpr (Product8) {
          // LDSM transposes adjacent pairs of E4M3 positions. Gather the
          // two halves of each warp tile before restoring channel order.
          const int row = lane >> 2, sub = lane & 3;
#pragma unroll
          for (int ks = 0; ks < KS; ++ks) {
            const uint32_t ch = 16 * ks + (lane & 15);
            uint32_t data[2];
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                : "=r"(data[0]),"=r"(data[1]) : "r"(uProd + ch * 64 + ((wiw ^ ((ch >> 1) & 3u)) << 4)) : "memory");
#pragma unroll
            for (int c = 0; c < 2; ++c) {
              const uint32_t lo = __shfl_sync(~0u, data[c], (row >> 1) * 4 + sub);
              const uint32_t hi = __shfl_sync(~0u, data[c], (row >> 1) * 4 + sub + 16);
              const uint32_t z = __byte_perm(lo, hi, (row & 1) ? 0x7531 : 0x6420);
              asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(fa[ks][2*c]) : "h"(uint16_t(z)));
              asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(fa[ks][2*c+1]) : "h"(uint16_t(z>>16)));
            }
          }
        } else {
          const int m = lane >> 3, r8 = lane & 7;
#pragma unroll
          for (int ks = 0; ks < KS; ++ks) {
            const uint32_t ch = 16 * ks + 8 * (m >> 1) + r8, chunk = 2 * wiw + (m & 1);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(fa[ks][0]),"=r"(fa[ks][1]),"=r"(fa[ks][2]),"=r"(fa[ks][3])
                         : "r"(uProd + ch * 128 + ((chunk ^ (ch & 7u)) << 4)) : "memory");
          }
        }
        auto prodLo = [](uint32_t x) { if constexpr (Product8) return __half2float(__ushort_as_half(uint16_t(x))); else return bflo(x); };
        auto prodHi = [](uint32_t x) { if constexpr (Product8) return __half2float(__ushort_as_half(uint16_t(x >> 16))); else return bfhi(x); };
        if constexpr (Calibrate) {
#pragma unroll
          for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
            for (int j = 0; j < 4; ++j)
              peak = __vmaxu2(peak, fa[ks][j] & 0x7fff7fffu);
          }
        }
        if (k + 1 < nIter) {
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          barSync(1 + wg);
          if (issuer) issueProd(k + 1);
        }
        float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          const float a0 = prodLo(fa[ks][0]), a1 = prodHi(fa[ks][0]), a2 = prodLo(fa[ks][2]), a3 = prodHi(fa[ks][2]);
          const float b0 = prodLo(fa[ks][1]), b1 = prodHi(fa[ks][1]), b2 = prodLo(fa[ks][3]), b3 = prodHi(fa[ks][3]);
          sa += (a0 + a1) + (a2 + a3); va = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, va))));
          sb += (b0 + b1) + (b2 + b3); vb = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, fmaf(b3, b3, vb))));
        }
        sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
        sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
        va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
        vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
        const float mA = sa * (1.f / tout90::C), mB = sb * (1.f / tout90::C);
        const float rA = rsqrtf(fmaxf(fmaf(-mA, mA, va * (1.f / tout90::C)), 0.f) + epsilon);
        const float rB = rsqrtf(fmaxf(fmaf(-mB, mB, vb * (1.f / tout90::C)), 0.f) + epsilon);
        const float mArA = -mA * rA, mBrB = -mB * rB;
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          fa[ks][0] = e8x2t(fmaf(prodLo(fa[ks][0]), rA, mArA), fmaf(prodHi(fa[ks][0]), rA, mArA));
          fa[ks][1] = e8x2t(fmaf(prodLo(fa[ks][1]), rB, mBrB), fmaf(prodHi(fa[ks][1]), rB, mBrB));
          fa[ks][2] = e8x2t(fmaf(prodLo(fa[ks][2]), rA, mArA), fmaf(prodHi(fa[ks][2]), rA, mArA));
          fa[ks][3] = e8x2t(fmaf(prodLo(fa[ks][3]), rB, mBrB), fmaf(prodHi(fa[ks][3]), rB, mBrB));
        }
        e8Frag(fa8, fa);
      }

      // Half 0: wait Wg0 -> pack g16[0..15] -> Wo0 (overlapped with sigmoid) -> residual half 0
      wgWait0(); tt8FenceF32(acc);
      uint32_t g16[16];
#pragma unroll
      for (int nb = 0; nb < 8; ++nb) {
        g16[2 * nb]     = packB(acc[4 * nb],     acc[4 * nb + 1]);
        g16[2 * nb + 1] = packB(acc[4 * nb + 2], acc[4 * nb + 3]);
      }
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) fenceR4(fa8[jj]);
      wgFence();
      tt8Mma64<0, 0>(acc, fa8[0], wolo, wohi); tt8Mma64<32>(acc, fa8[1], wolo, wohi);
      tt8Mma64<64>(acc, fa8[2], wolo, wohi);   tt8Mma64<96>(acc, fa8[3], wolo, wohi);
      wgCommit();
#pragma unroll
      for (int gi = 0; gi < 16; ++gi) {
        uint32_t h, tv;
        asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(h) : "r"(g16[gi]), "r"(p.e8kg), "r"(sGb[4 * (gi >> 1) + q]));
        asm("tanh.approx.bf16x2 %0, %1;\n" : "=r"(tv) : "r"(h));
        asm("fma.rn.bf16x2 %0, %1, %2, %2;\n" : "=r"(g16[gi]) : "r"(tv), "r"(0x3F003F00u));
      }
      auto resHalf = [&](int halfIdx, const float (&a32)[32]) {
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          const int npG = 4 * halfIdx + np;
          const uint32_t mm = (uint32_t)lane >> 3, nbm = 2u * npG + (mm >> 1), row = 16u * wiw + 8u * (mm & 1u) + (lane & 7u);
          const uint32_t addr = uP + (nbm >> 3) * 8192u + row * 128u + (((nbm & 7u) ^ (row & 7u)) << 4);
          uint32_t x[4], y[4];
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(x[0]),"=r"(x[1]),"=r"(x[2]),"=r"(x[3]) : "r"(addr) : "memory");
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int nbL = 2 * np + h, nb = 8 * halfIdx + nbL;
            const float2 bo = *reinterpret_cast<const float2*>(sOb + 8 * nb + 2 * q);
            uint32_t u0 = packB(fmaf(a32[4 * nbL], p.e8io, bo.x), fmaf(a32[4 * nbL + 1], p.e8io, bo.y));
            uint32_t u1 = packB(fmaf(a32[4 * nbL + 2], p.e8io, bo.x), fmaf(a32[4 * nbL + 3], p.e8io, bo.y));
            asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(y[2 * h]) : "r"(u0), "r"(g16[2 * nbL]), "r"(x[2 * h]));
            asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(y[2 * h + 1]) : "r"(u1), "r"(g16[2 * nbL + 1]), "r"(x[2 * h + 1]));
          }
          asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
                       :: "r"(addr), "r"(y[0]), "r"(y[1]), "r"(y[2]), "r"(y[3]) : "memory");
          const float a0 = bflo(y[0]), a1 = bfhi(y[0]), a2 = bflo(y[2]), a3 = bfhi(y[2]);
          const float b0 = bflo(y[1]), b1 = bfhi(y[1]), b2 = bflo(y[3]), b3 = bfhi(y[3]);
          saY += (a0 + a1) + (a2 + a3); vaY = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, vaY))));
          sbY += (b0 + b1) + (b2 + b3); vbY = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, fmaf(b3, b3, vbY))));
        }
      };
      wgWait0(); tt8FenceF32(acc);
      resHalf(0, acc);

      // Half 1: Wg1 -> pack g16[0..15] -> Wo1 (overlapped with sigmoid) -> residual half 1
      wgFence();
      tt8Mma64<8192, 0>(acc, af8[0], wglo, wghi); tt8Mma64<8192 + 32>(acc, af8[1], wglo, wghi);
      tt8Mma64<8192 + 64>(acc, af8[2], wglo, wghi); tt8Mma64<8192 + 96>(acc, af8[3], wglo, wghi);
      wgCommit();
      wgWait0(); tt8FenceF32(acc);
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) fenceR4(af8[jj]);
#pragma unroll
      for (int nb = 0; nb < 8; ++nb) {
        g16[2 * nb]     = packB(acc[4 * nb],     acc[4 * nb + 1]);
        g16[2 * nb + 1] = packB(acc[4 * nb + 2], acc[4 * nb + 3]);
      }
      wgFence();
      tt8Mma64<8192, 0>(acc, fa8[0], wolo, wohi); tt8Mma64<8192 + 32>(acc, fa8[1], wolo, wohi);
      tt8Mma64<8192 + 64>(acc, fa8[2], wolo, wohi); tt8Mma64<8192 + 96>(acc, fa8[3], wolo, wohi);
      wgCommit();
#pragma unroll
      for (int gi = 0; gi < 16; ++gi) {
        uint32_t h, tv;
        asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(h) : "r"(g16[gi]), "r"(p.e8kg), "r"(sGb[4 * (8 + (gi >> 1)) + q]));
        asm("tanh.approx.bf16x2 %0, %1;\n" : "=r"(tv) : "r"(h));
        asm("fma.rn.bf16x2 %0, %1, %2, %2;\n" : "=r"(g16[gi]) : "r"(tv), "r"(0x3F003F00u));
      }
      wgWait0(); tt8FenceF32(acc);
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) fenceR4(fa8[jj]);
      resHalf(1, acc);

      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      barSync(1 + wg);
      if (issuer) {
        store3(&p.mp, uP,        0,  i, j0);
        store3(&p.mp, uP + 8192, 64, i, j0);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }
    }

    // 5) Finish incoming LN_in(pair_new) from hot sP -> fa8
    uint32_t fa8[4][4];
    {
      saY += __shfl_xor_sync(~0u, saY, 1); saY += __shfl_xor_sync(~0u, saY, 2);
      sbY += __shfl_xor_sync(~0u, sbY, 1); sbY += __shfl_xor_sync(~0u, sbY, 2);
      vaY += __shfl_xor_sync(~0u, vaY, 1); vaY += __shfl_xor_sync(~0u, vaY, 2);
      vbY += __shfl_xor_sync(~0u, vbY, 1); vbY += __shfl_xor_sync(~0u, vbY, 2);
      const float meanA = saY * (1.f / tout90::C), meanB = sbY * (1.f / tout90::C);
      const float rA = rsqrtf(fmaxf(fmaf(-meanA, meanA, vaY * (1.f / tout90::C)), 0.f) + 1e-5f);
      const float rB = rsqrtf(fmaxf(fmaf(-meanB, meanB, vbY * (1.f / tout90::C)), 0.f) + 1e-5f);
      const float mArA = fmaf(-meanA, rA, 0.25f), mBrB = fmaf(-meanB, rB, 0.25f);
      uint32_t fy[KS][4];
      const int m = lane >> 3, r8 = lane & 7;
      const uint32_t row = 16 * wiw + 8 * (m & 1) + r8;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const uint32_t chunk = 2 * (ks & 3) + (m >> 1);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(fy[ks][0]),"=r"(fy[ks][1]),"=r"(fy[ks][2]),"=r"(fy[ks][3])
                     : "r"(uP + (ks >> 2) * 8192 + row * 128 + ((chunk ^ (row & 7)) << 4)) : "memory");
        fy[ks][0] = e8x2t(fmaf(bflo(fy[ks][0]), rA, mArA), fmaf(bfhi(fy[ks][0]), rA, mArA));
        fy[ks][1] = e8x2t(fmaf(bflo(fy[ks][1]), rB, mBrB), fmaf(bfhi(fy[ks][1]), rB, mBrB));
        fy[ks][2] = e8x2t(fmaf(bflo(fy[ks][2]), rA, mArA), fmaf(bfhi(fy[ks][2]), rA, mArA));
        fy[ks][3] = e8x2t(fmaf(bflo(fy[ks][3]), rB, mBrB), fmaf(bfhi(fy[ks][3]), rB, mBrB));
      }
      e8Frag(fa8, fy);
    }

    const int jA = j0 + 16 * wiw + g, jB = jA + 8;
    float mA = 0.f, mB = 0.f;
    mA = (i < p.L && jA < p.L) ? 1.f : 0.f;
    mB = (i < p.L && jB < p.L) ? 1.f : 0.f;

    if (k == 0) barWait(wBarIn, 0);

    // 6) Incoming Win 8x m64n64k32.f16.e4m3.e4m3 ping-pong -> sOut (8 KB)
    auto planes64H = [&](auto pcTag, uint32_t (&hacc)[16]) {
      constexpr int pc = decltype(pcTag)::value, Gp = pc >> 1, n4 = (pc & 1) * 4, blk = pc >> 2;
      tt8FenceR16(hacc);
      if constexpr (pc == 0) {
        if (k > 0) {
          if (issuer) asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
          barSync(1 + wg);
        }
      } else if constexpr (pc == 4) {
        if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        barSync(1 + wg);
      }
      const uint32_t mrow = lane & 7, mch = mrow >> 1;
      const uint32_t hmA = packH(0.5f * mA, 0.5f * mA), hmB = packH(0.5f * mB, 0.5f * mB);
      uint32_t wAB[4];
      auto gateE8H = [](uint32_t p2, uint32_t g2, uint32_t hm) -> uint16_t {
        uint32_t tv, r;
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(tv) : "r"(g2));
        asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(tv) : "r"(tv), "r"(hm));
        asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(p2), "r"(tv));
        uint16_t e;
        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e) : "r"(r));
        return e;
      };
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        const uint16_t eA = gateE8H(hacc[2 * m], hacc[2 * (m + 4)], hmA);
        const uint16_t eB = gateE8H(hacc[2 * m + 1], hacc[2 * (m + 4) + 1], hmB);
        wAB[m] = (uint32_t)eA | ((uint32_t)eB << 16);
      }
      uint32_t pk[4];
#pragma unroll
      for (int m = 0; m < 4; ++m) pk[m] = __byte_perm(wAB[m], wAB[m ^ 1], 0x7520u);
      const uint32_t ch = (4u * (uint32_t)(lane >> 3) + mch) ^ (4u * (mrow & 1));
      const uint32_t at = ((mrow & 1) ? 4096u : 0u) + 64u * ch + 16u * (wiw ^ ((ch >> 1) & 3u)) + 2048u * (uint32_t)(Gp & 1) + 256u * (uint32_t)n4;
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n"
                   :: "r"(uOut + at), "r"(pk[0]), "r"(pk[1]), "r"(pk[2]), "r"(pk[3]) : "memory");
      if constexpr (pc == 3 || pc == 7) {
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        barSync(1 + wg);
        if (issuer) {
          store3(&p.ma, uOut,         j0, i, 64 * blk);
          store3(&p.mb, uOut + 4096u, j0, i, 64 * blk);
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
          if constexpr (pc == 3) {
            if (k + 1 < nIter) {
              asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
              issueP(k + 1);
            }
          }
        }
      }
    };

    uint32_t accAH[16], accBH[16];
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) fenceR4(fa8[jj]);
    wgFence(); tt8Prod64E8<0>(accAH, fa8, winlo, winhi); wgCommit();
    wgFence(); tt8Prod64E8<1>(accBH, fa8, winlo, winhi); wgCommit(); wgWait1(); planes64H(std::integral_constant<int, 0>{}, accAH);
    wgFence(); tt8Prod64E8<2>(accAH, fa8, winlo, winhi); wgCommit(); wgWait1(); planes64H(std::integral_constant<int, 1>{}, accBH);
    wgFence(); tt8Prod64E8<3>(accBH, fa8, winlo, winhi); wgCommit(); wgWait1(); planes64H(std::integral_constant<int, 2>{}, accAH);
    wgFence(); tt8Prod64E8<4>(accAH, fa8, winlo, winhi); wgCommit(); wgWait1(); planes64H(std::integral_constant<int, 3>{}, accBH);
    wgFence(); tt8Prod64E8<5>(accBH, fa8, winlo, winhi); wgCommit(); wgWait1(); planes64H(std::integral_constant<int, 4>{}, accAH);
    wgFence(); tt8Prod64E8<6>(accAH, fa8, winlo, winhi); wgCommit(); wgWait1(); planes64H(std::integral_constant<int, 5>{}, accBH);
    wgFence(); tt8Prod64E8<7>(accBH, fa8, winlo, winhi); wgCommit(); wgWait1(); planes64H(std::integral_constant<int, 6>{}, accAH);
    wgWait0();
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) fenceR4(fa8[jj]);
    planes64H(std::integral_constant<int, 7>{}, accBH);
  }
  if constexpr (Calibrate) {
    unsigned mag = __reduce_max_sync(0xffffffffu, max(peak >> 16, peak & 65535u));
    if (lane == 0) {
      // The positive BF16 magnitude rounded up to a power of two.
      // Keep at least 7x headroom for growth on later passes.
      const unsigned exponent = (mag + 127u) >> 7;
      const unsigned bits = (unsigned)max(80, min(144, 260 - int(exponent))) << 23;
      atomicMin(reinterpret_cast<unsigned*>(p.productScale), mag >= 0x7f80u ? 0u : bits);
    }
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
#endif
}

inline bool prepareTin8(FuseTin& f, const float* gc, const float* bc, const float* gi, const float* bi,
                        const half* Wout, const half* Wg) {
  f.fo = foldLn(Wout, gc, bc, nullptr);
  f.fg = foldLn(Wg, gi, bi, nullptr);
  if (!f.fo.w || !f.fg.w) return false;
  f.eo = e8Weight(f.fo.w);
  f.eg = e8Weight(f.fg.w);
  return f.eo.w && f.eg.w;
}

// Transposed product uses the logical square. Only the two input
// planes of the next contraction use the independently padded pitch.
template <bool Product8 = false, bool Calibrate = false>
inline void runGatedTin8(FuseTin& f, const __nv_bfloat16* prodT, float* pair, int L, int Lp, float* scale = nullptr) {
  const auto& eo = f.eo;
  const auto& eg = f.eg;
  const uint64_t plane = (uint64_t)Lp * Lp;
  ParamsTT8 p{};
  p.productScale = scale;
  if constexpr (Product8)
    p.mprod = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, prodT, { (uint64_t)L, (uint64_t)L, (uint64_t)C }, { (uint64_t)Lp, plane },
                        { 64, 1, 128 }, CU_TENSOR_MAP_SWIZZLE_64B);
  else p.mprod = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prodT, { (uint64_t)L, (uint64_t)L, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 },
                       { 64, 1, 128 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mp    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)L, (uint64_t)L }, { (uint64_t)C * 2, (uint64_t)L * C * 2 },
                       { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwo   = e8Map(eo.w);
  p.mwg   = e8Map(eg.w);
  p.mwin  = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, f.win8, { (uint64_t)C, 512, 1 },
                       { (uint64_t)C, (uint64_t)512 * C }, { 128, 256, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.ma    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, f.a8, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { (uint64_t)f.pitch, (uint64_t)f.pitch * Lp },
                       { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_64B);
  p.mb    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, f.b8, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { (uint64_t)f.pitch, (uint64_t)f.pitch * Lp },
                       { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_64B);
  p.ob = f.fo.bias; p.gb = f.fg.bias;
  p.L = L; p.Lp = Lp; p.tilesRow = (L + 63) / 64; p.tiles = L * p.tilesRow;
  p.e8io = eo.inv; p.e8kg = bf16x2Pow2(0.5f * eg.inv);
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  static LF_TLS bool attr = false;
  if (!attr) { smemAttrNamed(toutgTin90K8<Product8, Calibrate>, (size_t)LayTT8::SMEM, "tout90::toutgTin90K8"); attr = true; }
  toutgTin90K8<Product8, Calibrate><<<std::min((p.tiles + LayTT8::R - 1) / LayTT8::R, sms),LayTT8::NTHR,LayTT8::SMEM,STREAM>>>(p);
  f.done = true;
}
}  // namespace tout90
