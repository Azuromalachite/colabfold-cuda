// flash90.cuh - the dense 32-wide grid (triangle) attention on Hopper (sm_90a): flashGrid2R's contract and arithmetic - q and the
// gate f16 out of qkvg ([row][pos][4W]: q, k, v, gate), the pair bias f16 (already times log2 e) seeding f16 scores, the speculative
// softmax in f16 pairs, P's row sums by the tensor cores, O in f32 - with the tiles by TMA and the products by wgmma.
//
// A block: one head, 64 queries, R grid rows sharing the bias tile. Warpgroup r (threads 128 r ..) is row r's softmax: Q in registers
// (the A operand of Q K^T), per 64-key tile the scores seeded from the bias tile by ldmatrix (an 8x8 matrix's thread layout is the
// accumulator's), S += Q K^T (wgmma m64n64k16, f16 accumulators, K as TMA laid it: 64-byte rows, 64B swizzle), P = 2^(S - ref) in
// f16 pairs - which ARE the A fragments of O += P V (m64n32k16, V N-major as TMA laid it, the instruction's transposed B) and of the
// row sum (m64n8k16 against ones). One more warp issues the loads through a ring of NST stages (the bias tile, R K tiles, R V tiles).
#pragma once
#include <cuda.h>

namespace fl90 {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define LF_FL90 1
#else
#define LF_FL90 0
#endif
constexpr int BQ = 64, BK = 64;
constexpr int BIAS_B = BQ * BK * 2;                           // a bias tile 8 KB
// D: the head's width - 32 (the trunk's), or 16 (the template stack's): a K or V tile is 64 keys of D halves, 4 KB or 2
template <int R, int NST, int D = 32> struct Lay {
  static constexpr int KV_B = BK * D * 2;
  static constexpr int STAGE = BIAS_B + R * 2 * KV_B;          // bias | K r, V r ...
  static constexpr int QG = R * 2 * KV_B;                      // a work item's queries and gates: Q r, G r ... (two slots)
  static constexpr int ONES = NST * STAGE, QGS = ONES + 2048, YS = QGS + 2 * QG, BARS = YS + R * BQ * D * 2;
  static constexpr int BYTES = BARS + (2 * NST + 4) * 8 + 1024;
  static constexpr int THREADS = R * 128 + 32;
};
static_assert(Lay<4, 3>::BYTES <= 232448, "flash90 shared memory");
static_assert(Lay<2, 3, 64>::BYTES <= 232448, "flash90 shared memory, 64-wide heads");

// The gate taken OUT of the attention, for a chunk whose three kernels are all Hopper's: the caller arms `want`; gin90 then writes no
// gate quarter (a quarter of qkvg's bytes, and of its own products) and says so (`in`, leaving what the gate is made of); flash90
// then reads no gate tiles and leaves O ungated (`att`); and gout90 makes the gate itself - LN(pair) Wg from the pair tile it
// already loads for the residual - and applies it to its gathered tile before the output product (`out`). A kernel that did not
// run its Hopper form leaves its flag down: the caller checks the chain is whole.
inline bool packedKV(int n) {
  static const bool enabled = !getenv("AF3_DISABLE_PACKED_KV");
  return enabled && n >= 577 && n <= 1400 && n % 4 == 0;
}

struct GateOut {
  // A full row grid can feed the packed column projection directly.
  bool wantGather8 = false, gathered8 = false;
  bool biasT = false;
  bool scaledV = false;
  uint8_t* transposedV = nullptr;
  uint8_t* packed16 = nullptr;
  uint8_t* mixedKV = nullptr;
  bool want = false, in = false, att = false, out = false;
  float qs = 0.f; bool q8 = false;   // (the caller's score scale times log2 e, armed with `want`; q8: gin90 wrote the queries e4m3 at qs / 4)
  bool k8 = false;           // (gin90 wrote the keys e4m3 at x4, bytes at the head of their quarter; flash90 must take them so)
  const half* Wq = nullptr; const float* gamma = nullptr; const float* beta = nullptr; const float* qb = nullptr;
};
inline LF_TLS GateOut GATE_OUT;
inline LF_TLS bool obScale32 = false;

struct Params {
  CUtensorMap mq;            // qkvg f16 [rows][n][4W]: dims {4W, n, rows}, box {32, 64, 1}, 64B swizzle
  CUtensorMap mb;            // bias f16 [heads][n][stride]: dims {stride, n, heads}, box {64, 64, 1}, 128B swizzle
  CUtensorMap mk8;           // K8: qkvg as bytes, box {32, 64, 1}, 32B swizzle: a head's e4m3 keys
  CUtensorMap mq8;           // Q8: the same box unswizzled: an item's e4m3 queries
  CUtensorMap mg;            // qkvg again, box {32, 64, 1} unswizzled: a work item's q and gate tiles, read by plain loads
  void* out; const float* qBias;
  size_t outRowStride, outPosStride;
  int n, heads, rows, items; float scale, outSc;
  unsigned* pvBad = nullptr;
  uint32_t denom16 = 0x2c002c00u;  // half2(1/16), matching the V projection
  uint32_t denom8 = 0x18181818u;    // E4M3(1/16) in all four bytes
  bool hardwareExp = false;
  bool noGate;               // (GATE_OUT: no gate tiles, O left ungated)
};


#define FL90_DEVI __device__ __forceinline__
#if LF_FL90
// Opus 8ddb0da9. The packed maximum bounds each argument by 8.
// The rounded sum with 1566 encodes round(x) + 30 in its low bits.
// Split the scale into two normal factors, leaving subnormal rounding to
// the last multiply. See dev/probes/exp2_pair.cu for exhaustive checks.
FL90_DEVI uint32_t ex2h2Fma(uint32_t x) {
  const __half2 hx = __hmax2(asH2(x), __float2half2_rn(-26.0f));
  const __half2 magic = __float2half2_rn(1566.0f);
  const __half2 z = __hadd2(hx, magic);
  const __half2 n = __hsub2(z, magic);
  const __half2 f = __hsub2(hx, n);
  const uint32_t zu = asU32(z);
  const uint32_t e1 = (zu << 9) & 0x7C007C00u;
  const uint32_t e2 = ((zu + 0x00010001u) << 9) & 0x7C007C00u;
  __half2 p = __hfma2(f, __float2half2_rn(0.05550411f), __float2half2_rn(0.24022651f));
  p = __hfma2(f, p, __float2half2_rn(0.69314718f));
  p = __hfma2(f, p, __float2half2_rn(1.0f));
  const uint32_t r1 = asU32(p) + e1 - 0x3C003C00u;
  return asU32(__hmul2(asH2(r1), asH2(e2)));
}
// OPUS 43060153. For a speculative softmax argument at most eight,
// add the biased exponent directly. Inputs at or below -15, including
// masked keys, produce zero after the packed integer subtraction.
FL90_DEVI uint32_t ex2h2Quad8(uint32_t x) {
  const __half2 hx = __hmax2(asH2(x), __float2half2_rn(-15.0f));
  const __half2 magic = __float2half2_rn(1039.0f);
  const __half2 z = __hadd2(hx, magic);
  const __half2 n = __hsub2(z, magic);
  const __half2 f = __hsub2(hx, n);
  __half2 p = __hfma2(f, __float2half2_rn(0.2410888671875f), __float2half2_rn(0.70361328125f));
  p = __hfma2(f, p, __float2half2_rn(1.0f));
  return asU32(p) + (asU32(z) << 10) - 0x3D903C00u;
}
// Quadratic coefficients from Opus ca76ec26. Scale by 128 before
// rounding small probabilities to half in the last multiply.
// With x <= 8 the intermediate is at most 2^15. At -22 (also masked
// keys) the reconstructed bits are zero. Worst error is four half ULPs.
FL90_DEVI uint32_t ex2h2Quadratic(uint32_t x) {
  const __half2 hx = __hmax2(asH2(x), __float2half2_rn(-22.0f));
  const __half2 magic = __float2half2_rn(1046.0f);
  const __half2 z = __hadd2(hx, magic);
  const __half2 n = __hsub2(z, magic);
  const __half2 f = __hsub2(hx, n);
  __half2 p = __hfma2(f, __float2half2_rn(0.2410888671875f), __float2half2_rn(0.70361328125f));
  p = __hfma2(f, p, __float2half2_rn(1.0f));
  return asU32(__hmul2(asH2(asU32(p) + (asU32(z) << 10) - 0x3D903C00u), __float2half2_rn(0x1p-7f)));
}
// Square exp2(x/2) so the intermediate scale is always normal.
// For -26 <= x <= 8 the rounded half argument is in [-13,4].
// Adding 1039 encodes the biased exponent directly, without a second scale.
FL90_DEVI uint32_t ex2h2Root(uint32_t x) {
  const __half2 hx = __hmax2(asH2(x), __float2half2_rn(-26.0f));
  const __half2 halfScale = __float2half2_rn(0.5f);
  const __half2 magic = __float2half2_rn(1039.f);
  const __half2 z = __hfma2(hx, halfScale, magic);
  const __half2 f = __hfma2(hx, halfScale, __hsub2(magic, z));
  const uint32_t e = (asU32(z) << 10) & 0x7C007C00u;
  __half2 p = __hfma2(f, __float2half2_rn(0.0546875f), __float2half2_rn(0.241943359375f));
  p = __hfma2(f, p, __float2half2_rn(0.693359375f));
  p = __hfma2(f, p, __float2half2_rn(1.0f));
  const __half2 root = asH2(asU32(p) + e - 0x3C003C00u);
  return asU32(__hmul2(root, root));
}
FL90_DEVI uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
FL90_DEVI void barInit(uint64_t* b, uint32_t c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(b)), "r"(c) : "memory"); }
FL90_DEVI void barArrive(uint64_t* b) { asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(su(b)) : "memory"); }
FL90_DEVI void barExpect(uint64_t* b, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" :: "r"(su(b)), "r"(bytes) : "memory");
}
FL90_DEVI void barWait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok)
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(su(b)), "r"(phase) : "memory");
}
FL90_DEVI void tma3(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
FL90_DEVI void wgFence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
FL90_DEVI void wgCommit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
FL90_DEVI void wgWait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
template <int N> FL90_DEVI void fenceR(uint32_t (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+r"(a[i]) :: "memory");
}
template <int N> FL90_DEVI void fenceF(float (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}
// shared-memory operand descriptors: K-major rows of 64 bytes as TMA's 64B swizzle lays them (8-row groups 512 B apart); the same
// tile read N-major (the transposed B: its 8-key groups 512 B apart along K); and 128-byte rows under the 128B swizzle
FL90_DEVI uint64_t desc64(uint32_t a) { return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62); }
// ...and of 32 bytes (a 16-wide head's), the 32B swizzle
FL90_DEVI uint64_t desc32(uint32_t a) { return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62); }
FL90_DEVI uint64_t desc128(uint32_t a) { return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62); }
// S[64 x 64, f16] += A[64 x 32 e4m3, registers] B[32 x 64 e4m3, K-major rows of 32 bytes] (K8)
FL90_DEVI void mmaS8(uint32_t (&d)[16], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]),
                 "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
// A short final tile still consumes one whole TMA stage, but only the first 16 keys enter the softmax.
FL90_DEVI void mmaS8Tail(uint32_t (&d)[4], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n16k32.f16.e4m3.e4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI void mmaS8Half(uint32_t (&d)[8], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI void mmaSHalf(uint32_t (&d)[8], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 1, 1, 1, 0;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI void mmaS8_48(uint32_t (&d)[12], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n48k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI void mmaS48(uint32_t (&d)[12], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, 1, 1, 1, 0;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI void mmaSTail(uint32_t (&d)[4], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f16.f16.f16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, 1, 1, 1, 0;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
// S[64 x 64, f16] += A[64 x 16 f16, registers] B[16 x 64 f16, K-major]
FL90_DEVI void mmaS(uint32_t (&d)[16], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1, 1, 1, 0;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]),
                 "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
// O[64 x 32, f32] += P[64 x 16 f16, registers] V[16 x 32 f16, N-major: the transposed B]
FL90_DEVI void mmaO(float (&d)[16], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1, 1, 1, 1;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]),
                 "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
// P [V | 1] accumulates 32 value columns and eight copies of the row sum.
FL90_DEVI void mmaOL(float (&l)[4], float (&d)[16], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, {%20,%21,%22,%23}, %24, 1, 1, 1, 1;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]),
                 "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(l[0]), "+f"(l[1]), "+f"(l[2]), "+f"(l[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
// O[64 x 64, f32] += P[64 x 16 f16, registers] V[16 x 64 f16, N-major] (a 64-wide head: chai-1's)
FL90_DEVI void mmaO64(float* d, const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
               "{%32,%33,%34,%35}, %36, 1, 1, 1, 1;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]),
                 "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]),
                 "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
// Chai-1: P times the 64 value columns and eight copies of the row sum.
FL90_DEVI void mmaOL64(float (&l)[4], float* d, const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n72k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, "
               "{%36,%37,%38,%39}, %40, 1, 1, 1, 1;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]),
                 "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]),
                 "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(l[0]), "+f"(l[1]), "+f"(l[2]), "+f"(l[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
// O[64 x 16, f32] += P[64 x 16 f16, registers] V[16 x 16 f16, N-major] (a 16-wide head)
FL90_DEVI void mmaO16(float* d, const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 1, 1, 1, 1;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
// l[64 x 8, f32] += P[64 x 16] 1[16 x 8]
FL90_DEVI void mmaL(float (&d)[4], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, 1, 1, 1, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI void ldsm4x(uint32_t (&r)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}

// One warp computes 16 rows of P [V | 1]. Keep the same FP32
// accumulation order as mmaOL, including the row sums in l.
template <int N>
FL90_DEVI void warpPV16(float* o, float* l, const uint32_t* p, uint32_t vS, int lane) {
  auto mma = [](float* c, const uint32_t* q, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(q[0]), "r"(q[1]), "r"(q[2]), "r"(q[3]), "r"(b0), "r"(b1));
  };
#pragma unroll
  for (int kk = 0; kk < N / 16; ++kk) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      // Two adjacent eight-column fragments of V in the 64-byte swizzle.
      uint32_t v[4];
      const int row = lane % 16, col = 2 * j + lane / 16;
      const uint32_t addr = vS + kk * 1024 + row * 64 + 16 * (col ^ ((row >> 1) & 3));
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                   : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]) : "r"(addr) : "memory");
      mma(o + 8 * j, p + 4 * kk, v[0], v[1]);
      mma(o + 8 * j + 4, p + 4 * kk, v[2], v[3]);
    }
    mma(l, p + 4 * kk, 0x3c003c00, 0x3c003c00);
  }
}
#endif

// K8 (D 32, no gate): the keys e4m3 from gin90's K8 - a 2 KB tile, one k32 product for the scores, Q e4m3 x1/4 in registers
// QQ (with four warpgroups): two rows x two query tiles a block where it was four rows x one
// Q8 (with K8): the queries arrive e4m3 at the fragment's scale (gin90's Q8) and are loaded as they lie, a 2 KB tile a row
// RB (to 512 tokens): the BIAS RESIDENT. The bias of a (head, query-tile / pair) is the same for every row group, and a block
// loads its bias tiles once (<= 128 KB) instead of streaming them every stage. Tightening K8's slot to 2 KB (KV_ROW = 6,144 B,
// all tiles >= 2 KB aligned) lets RB run NST = 4 stages for both AF3 (Q8) and AF2 (f16 Q, noGate), and 1-slot QG lets gated
// D = 32 models (Protenix-2 / IntelliFold-2 / OpenDDE / Mol-1) run RB too. SPLIT_TAIL handles odd query-tile counts (QQ = false,
// e.g. 5CAJ n = 261, qt = 5) with 4-head lockstep + tail-steal so zero padded query tiles are computed.
// (BT: the resident bias's key tiles a query tile - 8 to 512 tokens; 18 with two stages holds 1,152 tokens' bias, 147 KB)
template <int R, int NST, int D, bool K8, bool QQ, bool Q8, bool RB, bool GATED = false, int BT = 8, bool NO_GATE = false, bool KEEP_KV = false, bool LONG_BIAS = false, bool MIXED = false, int LAST = BK>
struct RBLay {
  static constexpr int KV_B = BK * D * 2;
  static constexpr int K_B = K8 ? (BK * D) : KV_B;
  static constexpr int KV_ROW = K_B + KV_B;
  // In the resident K/V schedule each consumer takes a different query
  // tile of one row. BT bounds the number of K/V tiles, not bias slots.
  static_assert(!KEEP_KV || (R == 4 && D == 32 && !RB && !QQ && !GATED &&
                             K8 == Q8 && NO_GATE == !K8 && BT == (K8 ? 16 : 12)));
  static_assert(!LONG_BIAS || (R == 4 && D == 32 && RB && !QQ && !GATED &&
                               K8 == Q8 && NO_GATE == !K8 && !KEEP_KV));
  static constexpr int TQ = KEEP_KV ? R : QQ ? (R == 3 ? 3 : 2) : 1;
  static constexpr int RR = R / TQ;
  // At 19 or 21 tiles six blocks take the last query across four
  // rows. Reserve the larger stage for all blocks in the launch.
  static constexpr bool ODD19 = QQ && BT == 19 && !RB && !KEEP_KV && D == 32;
  static constexpr bool ODD21 = QQ && BT == 21 && NO_GATE && !RB && !KEEP_KV && D == 32;
  static constexpr int STG = (ODD19 || ODD21) ? BIAS_B + 4 * KV_ROW : (RB ? 0 : TQ * BIAS_B) + (KEEP_KV ? 0 : RR * KV_ROW);
  static constexpr int Q_B = Q8 ? (BQ * D) : KV_B;
  static constexpr int G_B = (GATED && K8 && Q8) ? (BQ * D) : KV_B;
  static constexpr int QSTR = (GATED || (!K8 && !NO_GATE)) ? (Q_B + G_B) : Q_B;
  static constexpr int QGB = R * QSTR;
  // Five tiles share a single Q plane. Fence all reads before releasing it.
  static constexpr int QSLOTS = ((MIXED && (BT == 10 || BT == 22)) || LONG_BIAS || KEEP_KV || ((RB || TQ == 3) && !K8)) ? 1 : 2;
  // Paired queries use two K/V rows and two bias planes. A singleton
  // uses four rows but only one plane. Put the bias immediately after
  // the live rows and keep the ones above V for the joined P[V|1] MMA.
  static constexpr int PAIRED_BYTES = NST * 2 * KV_ROW + BT * BIAS_B;
  static constexpr int SINGLE_BYTES = NST * 4 * KV_ROW + BT / 2 * BIAS_B;
  static constexpr int MIXED_RING = PAIRED_BYTES > SINGLE_BYTES ? PAIRED_BYTES : SINGLE_BYTES;
  static_assert(!MIXED || NST * 4 * KV_ROW + BT / 2 * BIAS_B <= MIXED_RING);
  // Five and nine tiles make one or two laps of four full slots.
  // A fifth slot holds the tail. Only nine-tile E4M3 uses a full
  // slot for it. Half precision also compacts the bias tail.
  static constexpr bool FIVE = MIXED && BT == 10 && LAST == 16;
  static constexpr bool FIXED = FIVE || (MIXED && BT == 18 && LAST == 16);
  static constexpr bool COMPACT = FIVE || (FIXED && !K8);
  static constexpr int BANK = NST + (FIXED && !COMPACT);
  static constexpr int TAIL_ROW = KV_ROW / 4;
  static constexpr int TAIL_BIAS = BIAS_B / 4;
  static constexpr int PLANE = BT / 2 * BIAS_B - (K8 ? 0 : BIAS_B - TAIL_BIAS);
  static constexpr int COMPACT_BYTES = 4 * (NST * KV_ROW + TAIL_ROW) + PLANE;
  static_assert(!COMPACT || (NO_GATE != K8 && NST == 4 && 2 * (NST * KV_ROW + TAIL_ROW + PLANE) <= COMPACT_BYTES));
  // Thirteen tiles use four laps of a three-stage ring. The final
  // tile fits a separate slot for E4M3 or 16 half rows. Wider
  // half tails reuse slot zero instead.
  static constexpr bool THIRTEEN = LONG_BIAS && BT == 13;
  static constexpr bool WRAP13 = THIRTEEN && !K8 && LAST > 16;
  static_assert(!THIRTEEN || NST == 3);
  static constexpr int EXTRA = THIRTEEN && !WRAP13 ? (K8 ? STG : STG / 4) : 0;
  static constexpr int SLOTS = NST + FIXED + (THIRTEEN && !WRAP13);
  static_assert(!FIXED || COMPACT || (NST == 4 && SINGLE_BYTES + 4 * KV_ROW <= PAIRED_BYTES + 2 * KV_ROW));
  static constexpr int O_ONES = COMPACT ? COMPACT_BYTES : FIXED ? PAIRED_BYTES + 2 * KV_ROW : MIXED ? MIXED_RING : NST * STG + EXTRA + (KEEP_KV ? BT * KV_ROW : 0);
  static constexpr int O_QGS = O_ONES + 2048;
  static constexpr int O_YS = O_QGS + QSLOTS * QGB;
  static constexpr bool REG_OUT = THIRTEEN || (MIXED && D == 32 && !GATED && (K8 || NO_GATE) && BT <= 18 &&
                                  !(K8 && BT == 18 && NST == 3));
  static constexpr int Y_BYTES = REG_OUT ? 0 : R * BQ * D * (LONG_BIAS && !K8 ? 1 : 2);
  static constexpr int O_BIASR = O_YS + Y_BYTES;
  static constexpr int BIASR_T = TQ * BT;
  static constexpr int O_BARS = RB && !MIXED ? O_BIASR + BIASR_T * BIAS_B : O_BIASR;
  static constexpr int BYTES = O_BARS + (2 * SLOTS + 2 * QSLOTS + 2) * 8;
  // Streamed E4M3 grids use one producer warpgroup and four consumers.
  // Issue each 16-key PV product while the next probabilities are pending.
  static constexpr bool STREAM_E8 = K8 && Q8 && !GATED && !RB && !KEEP_KV && D == 32 && NST >= 5;
  // Half streams all four rows with one Q box and one K/V box.
  static constexpr bool STREAM_HALF = NO_GATE && !RB && !KEEP_KV;
  static_assert(!STREAM_HALF || (R == 4 && (TQ == 1 || TQ == 2) && NST == 4));
  static constexpr bool PIPE = STREAM_E8 || STREAM_HALF || THIRTEEN || (MIXED && NST == 4 && LAST < BK && (K8 || LAST == 16));
  static constexpr int THREADS = R * 128 + (PIPE ? 128 : 32);
};
static_assert(RBLay<4, 4, 32, true, true, true, true>::BYTES <= 232448, "flash90 RB 4s (Q8) smem");
static_assert(RBLay<4, 3, 32, true, false, true, true>::BYTES <= 232448, "flash90 RB 1Q (Q8) smem");
static_assert(RBLay<4, 4, 32, true, true, true, false>::BYTES <= 232448, "flash90 QQ 4s (Q8) smem");
static_assert(RBLay<4, 4, 32, true, true, false, true>::BYTES <= 232448, "flash90 RB 4s (AF2) smem");
static_assert(RBLay<4, 4, 32, true, true, false, false>::BYTES <= 232448, "flash90 QQ 4s (AF2) smem");
static_assert(RBLay<4, 3, 32, false, true, false, true>::BYTES <= 232448, "flash90 RB (D=32 gated) smem");
static_assert(RBLay<4, 4, 32, true, true, true, true, true>::BYTES <= 232448, "flash90 RB 4s 2Q (D=32 Q8/G8 gated) smem");
static_assert(RBLay<4, 4, 32, true, false, true, true, true>::BYTES <= 232448, "flash90 RB 1Q 4s 2Q (D=32 Q8/G8 gated) smem");
static_assert(RBLay<4, 4, 32, true, true, true, false, true>::BYTES <= 232448, "flash90 QQ 4s (D=32 Q8/G8 gated) smem");
static_assert(RBLay<2, 4, 64, true, false, true, true, true>::BYTES <= 232448, "flash90 RB 4s 2Q (D=64 Q8/G8 gated) smem");
static_assert(RBLay<2, 4, 64, true, false, true, false, true>::BYTES <= 232448, "flash90 4s (D=64 Q8/G8 gated) smem");

template <int R, int NST, class OT, int MB = 1, int D = 32, bool K8 = false, bool QQ = false, bool Q8 = false, bool RB = false, bool SPLIT_TAIL = false, bool GATED = false, bool SHORT_K = false, int BT = 8, bool ROW_HEADS = false, bool JOIN_LONG = false, int TAIL_K = 16, bool NO_GATE = false, bool KEEP_KV = false, bool LONG_BIAS = false, bool MIXED = false>
__global__ void __launch_bounds__(R * 128 + ((K8 && Q8 && !GATED && !RB && !KEEP_KV && D == 32 && NST >= 5) || (NO_GATE && !RB && !KEEP_KV) || (LONG_BIAS && BT == 13) || (MIXED && NST == 4) ? 128 : 32), MB) flash90K(const __grid_constant__ Params p) {
#if LF_FL90
  static_assert(!NO_GATE || (!GATED && !K8 && D == 32));
  using L = RBLay<R, NST, D, K8, QQ, Q8, RB, GATED, BT, NO_GATE, KEEP_KV, LONG_BIAS, MIXED, TAIL_K>;
  // longBias also uses split blocks and a dedicated last tile, but
  // must consume a different number of K/V stages. Only tenTiles
  // sets these flags on the ordinary split grid.
  constexpr bool ten = RB && SPLIT_TAIL && !LONG_BIAS && SHORT_K && (JOIN_LONG || NO_GATE);
  static_assert(!ten || (R == 4 && D == 32 && !GATED && !QQ && NST == 3 && BT == (K8 ? 13 : 10)));
  // Reuse the swizzled K map for Q. Ten tiles keep separate 3D
  // loads for K and V because this path has no joint 4D tensor map.
  constexpr bool matrixQ = ten || L::THIRTEEN || (MIXED && SHORT_K && TAIL_K == 16 && BT <= 18);
  // The five-tile half path returns K/V slots with named barriers.
  // Reserve 0 for CTA setup and 1 for bias masking. Tile t uses 2 + t.
  constexpr bool named = !ten && matrixQ && !K8 && BT == 10;
  static_assert(!named || (R == 4 && NST == 4 && L::PIPE));
  auto releaseTile = [](int t) {
    // All 512 consumers arrive. One producer warp waits before reuse.
    asm volatile("barrier.arrive %0, 544;" :: "r"(2 + t) : "memory");
  };
  constexpr int KV_B = L::KV_B, K_B = L::K_B, KV_ROW = L::KV_ROW;
  constexpr int RR = L::RR, TQ = L::TQ, STG = L::STG, QSTR = L::QSTR, QGB = L::QGB, QSLOTS = L::QSLOTS;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::O_BARS);
  constexpr bool long13 = L::THIRTEEN;
  // Paired streams with BT equal to the full tile count reset the
  // ring at each item so every K/V and bias address is constant.
  constexpr bool stream32 = D == 32 && !RB && !KEEP_KV && (NO_GATE || JOIN_LONG);
  constexpr bool fixedE8 = QQ && L::STREAM_E8 && NST == 5 && BT >= 16;
  constexpr bool FIXQ = (QQ && L::STREAM_HALF) || fixedE8;
  static_assert(!FIXQ || L::ODD19 || L::ODD21 || (BT >= 12 && BT <= 22 && BT % 2 == 0));
  constexpr bool fixed = L::FIXED, compact = L::COMPACT;
  constexpr bool five = L::FIVE, compactBias = compact && !K8;
  // With six streamed slots BT counts the full tiles before the
  // final one or two. Four slots cycle and the last two never wrap
  // within a query. This makes every full tile address constant.
  constexpr int panel = NST == 6 && JOIN_LONG && !RB && !KEEP_KV ? BT : 0;
  static_assert(!panel || (K8 && (panel == 16 || panel == 20)));
  constexpr int lastTile = long13 ? 12 : BT / 2 - 1;
  constexpr bool shortKV = compact || (long13 && !K8 && !L::WRAP13);
  // Fixed grids give the last tile its own slot. Full slots
  // wrap an even number of times at nine and thirteen tiles.
  auto slot = [](int t, uint32_t u) {
    if constexpr (panel) return t < panel ? (t & 3) : t - panel + 4;
    if constexpr (five) return t;
    if constexpr (FIXQ) return t % NST;
    if constexpr (L::WRAP13) return t % NST;
    if constexpr (long13 || fixed) return t == lastTile ? NST : t % NST;
    return int(u % NST);
  };
  auto phase = [](int t, uint32_t u, uint32_t k) {
    // After an odd number of laps the next query starts on the
    // opposite phase. Each tail slot advances once per query.
    if constexpr (panel) return t < panel ? uint32_t(t / 4) + k * ((panel / 4) & 1) : k;
    if constexpr (five) return k;
    // With a wide half tail slot zero turns five times per item.
    // The other two slots turn four times and keep their phase.
    // A slot turns once per full lap, plus once if it holds a
    // remainder tile. Only the low bit of the phase is consumed.
    if constexpr (FIXQ) return uint32_t(t / NST) + k * ((BT + NST - 1 - t % NST) / NST);
    if constexpr (L::WRAP13) return uint32_t(t / NST) + (t % NST == 0 ? k : 0);
    if constexpr (long13 || fixed) return t == lastTile ? k : uint32_t(t / NST);
    return u / NST;
  };
  static_assert(!compact || (matrixQ && NO_GATE != K8 && !GATED && Q8 == K8));
  uint64_t* empty = full + L::SLOTS;
  uint64_t* qFull = empty + L::SLOTS;
  uint64_t* qEmpty = qFull + QSLOTS;
  uint64_t* bBar = qEmpty + QSLOTS;
  uint64_t* bEmpty = bBar + 1;
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31, n = p.n;
  const int QT = ((n + BQ - 1) / BQ + TQ - 1) / TQ, RG = (p.rows + RR - 1) / RR;
  const int tiles = FIXQ ? BT : long13 ? 13 : named ? 5 : (n + BK - 1) / BK, Wd = p.heads * D;
  if (tid == 0) {
    for (int s = 0; s < L::SLOTS; ++s) { barInit(full + s, 1); barInit(empty + s, 4 * R); }
    for (int s = 0; s < QSLOTS; ++s) { barInit(qFull + s, 1); barInit(qEmpty + s, 4 * R); }
    if constexpr (RB) { barInit(bBar, 1); if constexpr (SPLIT_TAIL) barInit(bEmpty, 4 * R); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  {   // the ones operand (any layout: every element is 1)
    uint32_t* o = reinterpret_cast<uint32_t*>(smem + L::O_ONES);
    for (int i = tid; i < 512; i += L::THREADS) o[i] = 0x3C003C00u;
    // Publish the ordinary stores to the async proxy used by WGMMA.
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  __syncthreads();
  // the block's k-th work item: (query tile or pair, first row, head)
  const int NC = RB ? p.heads * QT : 1, cmb0 = RB ? (int)(blockIdx.x % NC) : 0, jj0 = RB ? (int)(blockIdx.x / NC) : 0;
  const int JJ0 = RB ? ((int)gridDim.x - cmb0 + NC - 1) / NC : 1;
  const int G = SPLIT_TAIL ? ((int)gridDim.x / QT) : 1;
  const int qtFix = SPLIT_TAIL ? ((int)blockIdx.x % QT) : 0;
  const int grp = SPLIT_TAIL ? ((int)blockIdx.x / QT) : 0;
  const int Q = SPLIT_TAIL ? (G / p.heads) : 1;
  const int rem = SPLIT_TAIL ? (G - Q * p.heads) : 0;
  const int mainPerF = (SPLIT_TAIL && rem > 0) ? (int)(((long long)p.heads * RG) / G) : 0;
  const int mainPerC = (SPLIT_TAIL && rem > 0) ? ((mainPerF + 1 <= RG / Q) ? (mainPerF + 1) : mainPerF) : 0;
  const int tailMaxF = (SPLIT_TAIL && rem > 0) ? (p.heads * (RG - Q * mainPerF) + rem - 1) / rem : 0;
  const int tailMaxC = (SPLIT_TAIL && rem > 0) ? (p.heads * (RG - Q * mainPerC) + rem - 1) / rem : 0;
  const int mainPer = (SPLIT_TAIL && rem > 0) ? ((mainPerC > tailMaxC ? mainPerC : tailMaxC) < (mainPerF > tailMaxF ? mainPerF : tailMaxF) ? mainPerC : mainPerF) : 0;
  const int mainEnd = (SPLIT_TAIL && rem > 0) ? (Q * mainPer) : RG;
  const int tailPerH = (SPLIT_TAIL && rem > 0) ? (RG - mainEnd) : 0;
  const int tailTot = (SPLIT_TAIL && rem > 0) ? (p.heads * tailPerH) : 0;
  const int tIdx = SPLIT_TAIL ? (grp - Q * p.heads) : 0;
  const int tIt0 = (SPLIT_TAIL && rem > 0) ? (tailTot * tIdx) / rem : 0;
  const int tIt1 = (SPLIT_TAIL && rem > 0) ? (tailTot * (tIdx + 1)) / rem : 0;
  // Spread complete (query tile, head) sets across the card. The
  // remaining blocks divide the final rows across all query tiles.
  // 114 SMs and 52 or 56 pairs give two complete sets. Leave
  // the spare blocks a little less work because they reload bias.
  const int pairs = p.heads * QT, sets = LONG_BIAS ? gridDim.x / pairs : 0;
  const int mainBlocks = sets * pairs, spare = gridDim.x - mainBlocks;
  const int chunk = LONG_BIAS ? min(RG / sets, (RG * pairs + 2 * spare + int(gridDim.x) - 1) / int(gridDim.x)) : 0;
  const int left = RG - chunk * sets;
  const int j = int(blockIdx.x) - mainBlocks;
  const int lo = LONG_BIAS && spare ? j * left * pairs / spare : 0;
  const int hi = LONG_BIAS && spare ? (j + 1) * left * pairs / spare : 0;
  // Pair adjacent query tiles over two rows, then use four rows
  // for the odd tile. Per head, 5 tiles get 11+11+6 blocks, 7 get
  // 8+8+8+4, and 9 get 6+6+6+6+4. TQ stays one here because
  // itemAt returns the first tile index.
  static_assert(!MIXED || (R == 4 && D == 32 && !QQ && RB && !SPLIT_TAIL &&
                           !GATED && Q8 == K8 && (BT == 10 || BT == 14 || BT == 18 || (BT == 22 && K8 && NST == 2)) &&
                           SHORT_K == (TAIL_K < BK) && !LONG_BIAS && !KEEP_KV));
  // Only 16-key specializations always have one grid size. Other
  // widths can share the same bias capacity across several grids.
  const int queries = TAIL_K == 16 ? BT / 2 : QT;
  const int boundary = BT == 22 ? 100 : queries == 5 ? 88 : 96;
  constexpr bool oddTail = L::ODD19 || L::ODD21;
  static_assert(!oddTail || (FIXQ && R == 4 && TQ == 2));
  const int task = blockIdx.x % 19;
  const bool paired = L::ODD19 ? task != 18 : L::ODD21 ? blockIdx.x < 108 : MIXED && blockIdx.x < boundary;
  const int queryTiles = paired ? 2 : oddTail ? 1 : TQ;
  constexpr int maxRows = oddTail ? 4 : RR;
  const int rowCount = paired ? 2 : maxRows;
  const int stageBytes = oddTail ? queryTiles * BIAS_B + rowCount * KV_ROW : MIXED ? rowCount * KV_ROW : STG;
  const int tailOffset = NST * stageBytes;
  const int plane = compact ? L::PLANE : tiles * BIAS_B;
  const int biasOffset = compact ? tailOffset + rowCount * L::TAIL_ROW : MIXED ? L::SLOTS * stageBytes : L::O_BIASR;
  auto itemAt = [&](uint32_t kk, int& qt, int& row0, int& h, int& cmb) -> bool {
    if constexpr (L::ODD21) {
      // Ten query pairs use 108 blocks. Six more take the final
      // query. Each queue walks all four heads before changing rows.
      const int item = paired ? blockIdx.x + kk * 108 : blockIdx.x - 108 + kk * 6;
      h = item % 4;
      row0 = paired ? (item / 40) * 2 : (item / 4) * 4;
      qt = paired ? (item / 4) % 10 : 10;
      cmb = h;
      return row0 < p.rows;
    } else if constexpr (L::ODD19) {
      // Six groups of 19 blocks on 114 SMs. Each group covers one
      // head and four rows. Two blocks split the rows of each pair.
      // Block 18 covers all four rows of query 18 using the same loop.
      const int item = blockIdx.x / 19 + kk * 6;
      h = item % 4;
      row0 = item / 4 * 4 + (paired ? (task % 2) * 2 : 0);
      qt = task / 2;
      cmb = h;
      return row0 < p.rows;
    } else if constexpr (MIXED) {
      const int id = blockIdx.x;
      int part, blocks;
      if constexpr (BT == 22) {
        // Five pairs get five blocks per head. The last query gets
        // three blocks per head, each handling four rows at a time.
        const int offset = paired ? id : id - boundary;
        blocks = paired ? 5 : 3;
        qt = paired ? 2 * (id / 20) : 10;
        h = (offset / blocks) % 4;
        part = offset % blocks;
      } else if (paired) {
        qt = 2 * (queries == 5 ? id / 44 : queries == 7 ? id / 32 : id / 24);
        blocks = queries == 5 ? 11 : queries == 7 ? 8 : 6;
        h = (queries == 5 ? id / 11 : queries == 7 ? id / 8 : id / 6) % 4;
        part = id - (qt * 2 + h) * blocks;
      } else {
        qt = queries - 1;
        blocks = queries == 5 ? 6 : 4;
        h = queries == 5 ? (id - 88) / 6 : (id - 96) / 4;
        part = id - boundary - h * blocks;
      }
      cmb = h;
      row0 = rowCount * (kk * blocks + part);
      return row0 < p.rows;
    } else if constexpr (LONG_BIAS) {
      if (j < 0) {
        if (kk >= chunk) return false;
        cmb = blockIdx.x % pairs;
        row0 = (blockIdx.x / pairs * chunk + kk) * RR;
      } else {
        const int it = lo + kk;
        if (it >= hi) return false;
        cmb = it / left;
        row0 = (sets * chunk + it - cmb * left) * RR;
      }
      qt = cmb / p.heads; h = cmb % p.heads;
      return true;
    } else if constexpr (KEEP_KV) {
      qt = kk;
      row0 = blockIdx.x / 4;
      h = blockIdx.x % 4;
      return kk < QT;
    } else if constexpr (RB && SPLIT_TAIL) {
      if (grp >= G) return false;
      if (rem == 0) {
        const int set = grp / p.heads;
        h = grp - set * p.heads;
        const int r0 = (RG * set) / Q, r1 = (RG * (set + 1)) / Q;
        const int rg = r0 + (int)kk;
        if (rg >= r1) return false;
        qt = qtFix; row0 = rg * RR; cmb = h;
        return true;
      }
      if (grp < Q * p.heads) {
        if ((int)kk >= mainPer) return false;
        const int set = grp / p.heads;
        h = grp - set * p.heads;
        const int rg = set * mainPer + (int)kk;
        qt = qtFix; row0 = rg * RR; cmb = h;
        return true;
      } else {
        const int it = tIt0 + (int)kk;
        if (it >= tIt1) return false;
        h = it / tailPerH;
        const int rg = mainEnd + (it - h * tailPerH);
        qt = qtFix; row0 = rg * RR; cmb = h;
        return true;
      }
    } else if constexpr (RB) {
      const int rg = jj0 + (int)kk * JJ0;
      qt = cmb0 % QT; h = cmb0 / QT; row0 = rg * RR; cmb = cmb0;
      return rg < RG;
    } else {
      const long long it = (long long)blockIdx.x + (long long)kk * (long long)gridDim.x;
      if (it >= p.items) return false;
      qt = (int)(it % QT); const int rest = (int)(it / QT);
      if constexpr (stream32) {
        // The 114-SM streamed grid dispatch requires four heads.
        // Walk all query tiles of a head, then the adjacent heads
        // sharing its interleaved K/V rows before moving to new rows.
        row0 = (rest / 4) * RR; h = rest % 4;
      } else if constexpr (ROW_HEADS) {
        // Keep all heads of the same QKVG rows close in the work queue.
        row0 = (rest / p.heads) * RR; h = rest % p.heads;
      } else {
        row0 = (rest % RG) * RR; h = rest / RG;
      }
      cmb = h * QT + qt;
      return true;
    }
  };
  // a persistent block: work items blockIdx.x, + gridDim.x, ... - (head, row group, query tile), the query tile fastest, so the
  // blocks in flight share their rows' K and V - and the ring runs on across them: an item's queries, gates and first tiles
  // are in shared memory before the one ahead of it is done
  if (wg == R) {                          // ---- the loads
    // A full producer warpgroup gives its consumers eight more
    // registers each (64 + 4 * 104 = 5 * 96). Only one lane issues TMA.
    if constexpr (L::PIPE) asm volatile("setmaxnreg.dec.sync.aligned.u32 64;" ::: "memory");
    if (named ? tid < R * 128 + 32 : (L::PIPE ? tid == R * 128 : lane == 0)) {
      uint32_t u = 0, k = 0, bPhase = 0;
      int curCmb = -1;
      auto issueQG = [&](uint32_t kk) {
        int qt, row0, h, cmb;
        if (!itemAt(kk, qt, row0, h, cmb)) return;
        const int q0 = qt * TQ * BQ;
        const int qs = (QSLOTS == 1) ? 0 : (int)(kk & 1);
        if (named && lane) return;
        if (kk >= (uint32_t)QSLOTS) barWait(qEmpty + qs, ((kk / (uint32_t)QSLOTS) - 1u) & 1u);
        const uint32_t qg = su(smem) + L::O_QGS + qs * QGB;
        barExpect(qFull + qs, (GATED || (!K8 && !NO_GATE && !p.noGate)) ? R * (L::Q_B + L::G_B) : R * L::Q_B);
#pragma unroll
        for (int r = 0; r < R; ++r) {
          const int dq = paired ? r / 2 : r / maxRows, dr = paired ? r % 2 : r % maxRows;
          if constexpr (L::STREAM_HALF) {
            if (dr % RR == 0) tma3(qg + r * QSTR, &p.mq8, qFull + qs, h * D, q0 + dq * BQ, row0 + dr);
          } else if constexpr (Q8) tma3(qg + r * QSTR, matrixQ ? &p.mk8 : &p.mq8, qFull + qs, h * D, q0 + dq * BQ, row0 + dr);
          else tma3(qg + r * QSTR, matrixQ ? &p.mq : &p.mg, qFull + qs, h * D, q0 + dq * BQ, row0 + dr);
          if constexpr (GATED && K8 && Q8) {
            tma3(qg + r * QSTR + L::Q_B, &p.mq8, qFull + qs, 6 * Wd + h * D, q0 + dq * BQ, row0 + dr);
          } else if constexpr (GATED) {
            tma3(qg + r * QSTR + L::Q_B, &p.mg, qFull + qs, 3 * Wd + h * D, q0 + dq * BQ, row0 + dr);
          } else if constexpr (!K8 && !NO_GATE) {
            if (!p.noGate) tma3(qg + r * QSTR + KV_B, &p.mg, qFull + qs, 3 * Wd + h * D, q0 + dq * BQ, row0 + dr);
          }
        }
      };
      int qt, row0, h, cmb;
      if constexpr (RB && !SPLIT_TAIL) {   // the pair's bias, once
        if ((!named || !lane) && itemAt(0, qt, row0, h, cmb)) {
          barExpect(bBar, queryTiles * plane);
          for (int tq = 0; tq < queryTiles; ++tq)
            for (int t = 0; t < tiles; ++t) tma3(su(smem) + biasOffset + tq * plane + t * BIAS_B, compactBias && t == lastTile ? &p.mq8 : &p.mb, bBar, t * BK, (qt * TQ + tq) * BQ, h);
        }
      }
      issueQG(0);
      const int tIssueQ = L::WRAP13 ? 1 : (tiles > 2) ? 2 : (tiles - 1);
      for (; itemAt(k, qt, row0, h, cmb); ++k) {
        const int q0 = qt * TQ * BQ;
        if constexpr (RB && SPLIT_TAIL) {
          if (cmb != curCmb) {
            if (curCmb != -1) barWait(bEmpty, (bPhase - 1u) & 1u);
            barExpect(bBar, TQ * tiles * BIAS_B);
            for (int tq = 0; tq < TQ; ++tq)
              for (int t = 0; t < tiles; ++t) tma3(su(smem) + biasOffset + (tq * tiles + t) * BIAS_B, &p.mb, bBar, t * BK, (qt * TQ + tq) * BQ, h);
            curCmb = cmb; ++bPhase;
          }
        }
        if constexpr (QSLOTS == 2) issueQG(k + 1);
#pragma unroll (FIXQ ? BT : long13 ? 13 : named ? 5 : 1)
        for (int t = 0; t < tiles; ++t, ++u) {
          const int s = slot(t, u);
          const bool reuse = panel ? k || (t >= 4 && t < panel)
                                  : fixed || long13 ? k || (t >= NST && (L::WRAP13 || t < lastTile)) : u >= NST;
          if (reuse) {
            if constexpr (named) {
              asm volatile("barrier.sync %0, 544;" :: "r"(2 + t) : "memory");
            } else barWait(empty + s, (phase(t, u, k) - 1) & 1);
          }
          if (named && lane) continue;
          const uint32_t st = su(smem) + s * (fixed ? 2 * KV_ROW : stageBytes);
          barExpect(full + s, shortKV && t == lastTile ? rowCount * L::TAIL_ROW : stageBytes + (KEEP_KV && !k ? KV_ROW : 0));
          if constexpr (KEEP_KV) {
            if (!k) {
              const uint32_t kv = su(smem) + NST * STG + t * KV_ROW;
              if constexpr (K8) tma3(kv, &p.mk8, full + s, 2 * Wd + h * D, t * BK, row0);
              else tma3(kv, &p.mq, full + s, Wd + h * D, t * BK, row0);
              tma3(kv + K_B, &p.mq, full + s, 2 * Wd + h * D, t * BK, row0);
            }
          }
          const int KVO = RB ? 0 : queryTiles * BIAS_B;
          if constexpr (!RB) {
#pragma unroll
            for (int tq = 0; tq < TQ; ++tq) if (tq < queryTiles) tma3(st + tq * BIAS_B, &p.mb, full + s, t * BK, q0 + tq * BQ, h);
          }
#pragma unroll
          for (int r = 0; r < (KEEP_KV ? 0 : maxRows); ++r) {
            if (r >= rowCount || ((L::STREAM_HALF || L::WRAP13) && r % RR != 0)) continue;
            if constexpr ((matrixQ && !K8 && !ten) || L::STREAM_HALF) {
              // One head's K and V are adjacent panels in shared
              // memory. The third map axis steps by Wd halves in QKVG.
              const int row = compact && r >= 2 ? r - 2 + 2 * NST : r;
              const bool tail = shortKV && t == lastTile;
              const uint32_t dst = tail ? su(smem) + tailOffset + r * L::TAIL_ROW : st + KVO + row * KV_ROW;
              asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes "
                           "[%0], [%1, {%3, %4, %5, %6}], [%2];"
                           :: "r"(dst), "l"(tail ? &p.mg : &p.mk8), "r"(su(full + s)),
                              "r"(h * D), "r"(t * BK), "r"(1), "r"(row0 + r) : "memory");
            } else {
              if constexpr (five && K8) {
                if (t == lastTile) {
                  const uint32_t dst = su(smem) + tailOffset + r * L::TAIL_ROW;
                  tma3(dst, &p.mg, full + s, 2 * Wd + h * D, t * BK, row0 + r);
                  tma3(dst + K_B / 4, &p.mq8, full + s, 2 * Wd + h * D, t * BK, row0 + r);
                  continue;
                }
              }
              const int row = fixed && r >= 2 ? r - 2 + 2 * L::BANK : r;
              if constexpr (K8) tma3(st + KVO + row * KV_ROW, &p.mk8, full + s, 2 * Wd + h * D, t * BK, row0 + r);
              else tma3(st + KVO + row * KV_ROW, &p.mq, full + s, Wd + h * D, t * BK, row0 + r);
              tma3(st + KVO + row * KV_ROW + K_B, &p.mq, full + s, 2 * Wd + h * D, t * BK, row0 + r);
            }
          }
          if constexpr (QSLOTS == 1) { if (t == tIssueQ) issueQG(k + 1); }
        }
      }
    }
    return;
  }
  if constexpr (L::PIPE) asm volatile("setmaxnreg.inc.sync.aligned.u32 104;" ::: "memory");
  // ---- row wg's softmax: this thread rows g and g + 8 of the warp's 16 queries, columns 2 tig (+1) of each 8-key block
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const float qs = p.scale * LOG2E;
  const uint64_t dOnes = desc128(su(smem + L::O_ONES));
  // the bias tile's rows for ldmatrix: matrix m = lane >> 3 is (rows 8 (m & 1) .., key block m >> 1 of a pair)
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  // Broadcast the row offset once, then the stage address per tile.
  // This lets ptxas build WGMMA descriptors in uniform registers.
  // The smaller mixed FP8 grids with 32/48-key tails prefer the
  // original address calculation and wait order.
  constexpr bool smallTail = MIXED && K8 && BT == 14 && (TAIL_K == 32 || TAIL_K == 48);
  // Keep generic schedules on their original path. Broadening this
  // to the small RF3 kernels made repeated 6MRR folds unstable.
  constexpr bool uniformKV = !smallTail && (ten || MIXED || LONG_BIAS || stream32 || (D == 64 && ROW_HEADS));
  constexpr bool lateWait = uniformKV && (ten || MIXED || L::WRAP13 || (LONG_BIAS && K8));
  static_assert(!lateWait || RB, "only resident bias can load before the K/V wait");
  const int bankRow = wg % 2 + (!paired && wg >= 2 ? 2 * L::BANK : 0);
  const uint32_t kvOff = fixed ? __shfl_sync(~0u, uint32_t(bankRow * KV_ROW), 0) :
                         uniformKV ? __shfl_sync(~0u, (uint32_t)((paired ? wg % 2 : wg % maxRows) * KV_ROW), 0) : 0u;
  // Specialize the entire row loop. A branch inside the tile loop
  // would also tax the eight full query tiles.
  auto consume = [&](auto shortTag) {
    constexpr bool shortQuery = decltype(shortTag)::value;
    OT* Ys = L::REG_OUT ? nullptr : reinterpret_cast<OT*>(smem + L::O_YS) + (size_t)(wg * 4 + warp) * (LONG_BIAS && !K8 ? 8 : 16) * D;
    uint32_t u = 0, k = 0, bPhase = 0;
    int curCmb = -1;
    bool biasIn = false;

    // Mask each resident bias plane once after TMA completes. The
    // four consumer groups cover 32 rows x 16 keys twice per plane.
    // The producer group never joins this barrier.
    auto maskBias = [&] {
      const int valid = n - (tiles - 1) * BK;
      const int r = tid / 16;
      // At 833-896 tokens the full-width variant also covers 33-48
      // live keys. Other dispatches round up to a multiple of 16.
      constexpr int span = !long13 && LONG_BIAS && K8 && TAIL_K == BK ? 32 : 16;
#pragma unroll
      for (int j = 0; j < span; j += 16) {
        const int c = TAIL_K - span + j + (tid & 15);
        constexpr int halfTile = (compactBias ? L::TAIL_BIAS : BIAS_B) / 2;
        const int off = biasOffset + (tiles - 1) * BIAS_B + (compactBias ?
            r * 32 + ((c * 2) ^ (((r >> 2) & 1) << 4)) : r * 128 + ((c * 2) ^ ((r & 7) << 4)));
        if (c >= valid) {
          // Rows r and r+32 have identical 128-byte swizzle phases.
          *reinterpret_cast<uint16_t*>(smem + off) = 0xfc00;
          *reinterpret_cast<uint16_t*>(smem + off + halfTile) = 0xfc00;
          if (paired) {
            *reinterpret_cast<uint16_t*>(smem + off + plane) = 0xfc00;
            *reinterpret_cast<uint16_t*>(smem + off + plane + halfTile) = 0xfc00;
          }
        }
      }
      asm volatile("bar.sync 1, 512;" ::: "memory");
    };
    // Hoist the initial wait out of the item loop on short-key
    // E4M3 grids and nine-tile half grids. All 112 mixed blocks
    // have work. Smaller half grids ran better with the first-item wait.
    constexpr bool earlyMask = MIXED && SHORT_K && (K8 || BT == 18);
    if constexpr (earlyMask) {
      barWait(bBar, 0);
      maskBias();
    }
    for (;; ++k) {
      const int wr = paired ? wg % 2 : wg % maxRows, wq = paired ? wg / 2 : wg / maxRows;
      int qt, row0, h, cmb;
      if (!itemAt(k, qt, row0, h, cmb)) break;
      if constexpr (RB && SPLIT_TAIL) {
        if (cmb != curCmb) {
          barWait(bBar, bPhase & 1u);
          if constexpr (LONG_BIAS || ten) maskBias();
          curCmb = cmb; ++bPhase;
        }
      } else if constexpr (RB && !earlyMask) {
        if (!biasIn) {
          barWait(bBar, 0);
          if constexpr (MIXED) maskBias();
          biasIn = true;
        }
      }
      const int q0 = (qt * TQ + wq) * BQ;
      const bool live = row0 + wr < p.rows;
      // the queries (scaled: the A operand of Q K^T) and the gates, out of the item's slot
      const int qsl = (QSLOTS == 1) ? 0 : (int)(k & 1);
      barWait(qFull + qsl, (k / (uint32_t)QSLOTS) & 1u);
      const half* Qs = reinterpret_cast<const half*>(smem + L::O_QGS + qsl * QGB + wg * QSTR);
      const int ql = warp * 16 + g;
      auto scaleQ = [&](half2 q, int e) -> uint32_t {
        float2 f = __half22float2(q);
        if (p.qBias) { f.x += p.qBias[h * D + e]; f.y += p.qBias[h * D + e + 1]; }
        return pack2(f.x * qs, f.y * qs);
      };
      auto q2 = [&](int r, int e) {
        return scaleQ(*reinterpret_cast<const half2*>(Qs + r * D + e), e);
      };
      uint32_t qa[K8 ? (D / 32) : (D / 16)][4];
      if constexpr (matrixQ) {
        // Each group of eight lanes addresses one 8x8 matrix. Match
        // the 32-byte (FP8) or 64-byte (half) TMA row swizzle.
        const int row = warp * 16 + (lane & 15);
        if constexpr (K8) {
          const int col = (lane >> 4) ^ ((row >> 2) & 1);
          ldsm4x(qa[0], su(Qs) + row * 32 + col * 16);
        } else {
#pragma unroll
          for (int ks = 0; ks < D / 16; ++ks) {
            uint32_t v[4];
            const int col = (2 * ks + (lane >> 4)) ^ ((row >> 1) & 3);
            ldsm4x(v, su(Qs) + row * 64 + col * 16);
#pragma unroll
            for (int j = 0; j < 4; ++j)
              qa[ks][j] = scaleQ(asH2(v[j]), ks * 16 + tig * 2 + (j >= 2 ? 8 : 0));
          }
        }
      } else if constexpr (K8) {            // (a register four k of one row: position 16 hh + 4 tig + j of each 32-byte chunk)
        if constexpr (Q8) {          // (the bytes as gin90 / gin256 wrote them: a register four k of one row)
          const uint8_t* Q8s = reinterpret_cast<const uint8_t*>(Qs);
#pragma unroll
          for (int ks = 0; ks < D / 32; ++ks) {
            const int e0 = ks * 32 + 4 * tig;
            qa[ks][0] = *reinterpret_cast<const uint32_t*>(Q8s + ql * D + e0);
            qa[ks][1] = *reinterpret_cast<const uint32_t*>(Q8s + (ql + 8) * D + e0);
            qa[ks][2] = *reinterpret_cast<const uint32_t*>(Q8s + ql * D + e0 + 16);
            qa[ks][3] = *reinterpret_cast<const uint32_t*>(Q8s + (ql + 8) * D + e0 + 16);
          }
        } else {
          auto q8 = [&](int r, int e0) -> uint32_t {
            const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(Qs + r * D + e0)), f1 = __half22float2(*reinterpret_cast<const half2*>(Qs + r * D + e0 + 2));
            float v[4] = {f0.x, f0.y, f1.x, f1.y};
            if (p.qBias) { for (int j = 0; j < 4; ++j) v[j] += p.qBias[h * D + e0 + j]; }
            const float s4 = qs * 0.25f;
            const __nv_fp8x2_e4m3 a(make_float2(v[0] * s4, v[1] * s4)), b(make_float2(v[2] * s4, v[3] * s4));
            return (uint32_t)(*reinterpret_cast<const uint16_t*>(&a)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(&b)) << 16);
          };
#pragma unroll
          for (int ks = 0; ks < D / 32; ++ks) {
            const int e0 = ks * 32 + 4 * tig;
            qa[ks][0] = q8(ql, e0); qa[ks][1] = q8(ql + 8, e0); qa[ks][2] = q8(ql, e0 + 16); qa[ks][3] = q8(ql + 8, e0 + 16);
          }
        }
      } else {
#pragma unroll
        for (int ks = 0; ks < D / 16; ++ks) {
          const int e = ks * 16 + tig * 2;
          qa[ks][0] = q2(ql, e); qa[ks][1] = q2(ql + 8, e); qa[ks][2] = q2(ql, e + 8); qa[ks][3] = q2(ql + 8, e + 8);
        }
      }
      uint32_t ga[D / 8], gb[D / 8];
      if constexpr (GATED && K8 && Q8) {
        const uint8_t* G8s = reinterpret_cast<const uint8_t*>(Qs) + L::Q_B;
#pragma unroll
        for (int et = 0; et < D / 8; ++et) {
          const int e = et * 8 + tig * 2;
          ga[et] = (uint32_t)(*reinterpret_cast<const uint16_t*>(G8s + ql * D + e));
          gb[et] = (uint32_t)(*reinterpret_cast<const uint16_t*>(G8s + (ql + 8) * D + e));
        }
      } else if constexpr (GATED || (!K8 && !NO_GATE)) {
        if (GATED || !p.noGate) {
          const half* Gs = reinterpret_cast<const half*>(reinterpret_cast<const uint8_t*>(Qs) + L::Q_B);
#pragma unroll
          for (int et = 0; et < D / 8; ++et) {
            const int e = et * 8 + tig * 2;
            ga[et] = *reinterpret_cast<const uint32_t*>(Gs + ql * D + e);
            gb[et] = *reinterpret_cast<const uint32_t*>(Gs + (ql + 8) * D + e);
          }
        }
      }
      if constexpr (QSLOTS == 1) {
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncwarp();
      }
      if (lane == 0) barArrive(qEmpty + qsl);
      float o[D / 2 < 16 ? 16 : D / 2], l[4];
#pragma unroll
      for (int i = 0; i < (D / 2 < 16 ? 16 : D / 2); ++i) o[i] = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) l[i] = 0.f;
      constexpr bool join64 = D == 64 && ROW_HEADS;
      constexpr bool join32 = D == 32 && K8 && Q8 && RB && !QQ && (SHORT_K || LONG_BIAS || MIXED);
      // A single P [V | 1] product also works with half Q and K.
      constexpr bool join16 = D == 32 && !K8 && !GATED;
      constexpr bool packedMax = join16 || join64 || join32 || (JOIN_LONG && !RB);
      float mx0 = -INFINITY, mx1 = -INFINITY;
      __half2 hn0 = __float2half2_rn(-INFINITY), hn1 = hn0, th0{}, th1{};
      // Peel a short key tile off the end so the main loop also loses its mask. Keep the same
      // running max, accumulation order, and producer/consumer phase for every live key.
      static_assert(!SHORT_K || D == 32 || D == 64, "short keys need 32- or 64-wide heads");
      static_assert(TAIL_K == 16 || D == 32);
      constexpr bool overlap = L::PIPE && !shortQuery && (SHORT_K || L::WRAP13 || (QQ && stream32));
      // Two half maxima per register, as in tok90. On fixed-slot
      // grids, vote on the score pairs before merging the two rows.
      // Retain the single-query maximum and exp2 arithmetic at 21 tiles.
      constexpr bool pairMax = (FIXQ && !L::ODD21) || ten || fixed || long13 || (stream32 && JOIN_LONG && SHORT_K && TAIL_K >= 32);
      static_assert(!pairMax || packedMax);
      __half2 peaks = __float2half2_rn(-INFINITY), limit{};
      auto attend = [&](int t, auto width, bool lastStreamTile = false) {
        constexpr int N = decltype(width)::value;
        const int s = slot(t, u);
        if constexpr (!lateWait) barWait(full + s, phase(t, u, k) & 1);
        const uint32_t st = su(smem) + s * (fixed ? 2 * KV_ROW : stageBytes);
        const uint32_t bt = RB ? su(smem) + (uint32_t)(biasOffset + wq * plane + t * BIAS_B) : st + (uint32_t)(wq * BIAS_B);
        uint32_t S[N / 4];
        if (!shortQuery || warp < TAIL_K / 16) {
#pragma unroll
          for (int nb = 0; nb < N / 8; nb += 2) {
            uint32_t r4[4];
            if constexpr (compactBias && N == 16) ldsm4x(r4, bt + brow * 32 + ((bkb ^ ((brow >> 2) & 1)) << 4));
            else ldsm4x(r4, bt + brow * 128 + (((nb + bkb) ^ (brow & 7)) << 4));
            S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
          }
          // These launchers round the final key count up to a multiple
          // of 16. Only the last two groups of eight can need padding.
          constexpr int firstMask = (L::STREAM_E8 || L::STREAM_HALF) ? N / 8 - 2 : 0;
          if (!MIXED && !LONG_BIAS && !ten && (N < BK || (!SHORT_K && (stream32 ? lastStreamTile : t == tiles - 1)))) {
#pragma unroll
            for (int nb = firstMask; nb < N / 8; ++nb) {
              const int jg = t * BK + nb * 8 + tig * 2;
              if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
              if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
            }
          }
        } else {
#pragma unroll
          for (int j = 0; j < N / 4; ++j) S[j] = 0;
        }
        constexpr bool tail = shortKV && N == 16;
        const uint32_t addr = tail ? su(smem) + tailOffset + wr * L::TAIL_ROW : fixed ? su(smem) + kvOff + s * (2 * KV_ROW) : st + (RB ? 0 : queryTiles * BIAS_B) + (uniformKV ? kvOff : wr * KV_ROW);
        const uint32_t kS = KEEP_KV ? su(smem) + NST * STG + t * KV_ROW
                                    : uniformKV && !long13 ? __shfl_sync(~0u, addr, 0) : addr;
        const uint32_t vS = kS + (tail ? K_B / 4 : K_B);
        // A resident plane has already passed bBar. Its matrix loads
        // and padding mask are independent of this stage's K and V.
        if constexpr (lateWait) barWait(full + s, phase(t, u, k) & 1);
        // Load the next bias while PV still owns the preceding
        // stage. Drain it before issuing QK and before rescaling O.
        if constexpr (overlap) {
          wgWait0();
          fenceF(o); fenceF(l);
          if constexpr (named) { if (t) releaseTile(t - 1); }
          else if (t && lane == 0) {
            // The six-stage schedule wraps its first four slots, then
            // advances through one or two dedicated tail slots.
            barArrive(empty + (panel ? slot(t - 1, u - 1) : s ? s - 1 : NST - 1));
          }
        }
        fenceR(S);
        wgFence();
        if constexpr (N == 16 && !K8) {
#pragma unroll
          for (int ks = 0; ks < D / 16; ++ks)
            mmaSTail(S, qa[ks], D == 64 ? desc128(kS + ks * 32) : desc64(kS + ks * 32));
        } else if constexpr (N == 16) {
#pragma unroll
          for (int ks = 0; ks < D / 32; ++ks)
            mmaS8Tail(S, qa[ks], D == 64 ? desc64(kS + ks * 32) : desc32(kS));
        } else if constexpr (N == 32 && !K8) {
#pragma unroll
          for (int ks = 0; ks < 2; ++ks) mmaSHalf(S, qa[ks], desc64(kS + ks * 32));
        } else if constexpr (N == 48 && K8) {
          mmaS8_48(S, qa[0], desc32(kS));
        } else if constexpr (N == 48) {
#pragma unroll
          for (int ks = 0; ks < 2; ++ks) mmaS48(S, qa[ks], desc64(kS + ks * 32));
        } else if constexpr (N == 32) {
          mmaS8Half(S, qa[0], desc32(kS));
        } else if constexpr (K8) {
#pragma unroll
          for (int ks = 0; ks < D / 32; ++ks) mmaS8(S, qa[ks], D == 64 ? desc64(kS + ks * 32) : desc32(kS));
        } else {
#pragma unroll
          for (int ks = 0; ks < D / 16; ++ks) mmaS(S, qa[ks], D == 64 ? desc128(kS + ks * 32) : D == 32 ? desc64(kS + ks * 32) : desc32(kS + ks * 32));
        }
        wgCommit();
        wgWait0();
        fenceR(S);
        // QK always runs on the warpgroup to preserve FP8 score rounding.
        // Padded warps release their share of the stage after QK.
        if constexpr (shortQuery) {
          if (warp >= TAIL_K / 16) {
            if constexpr (named) releaseTile(t);
            else if (lane == 0) barArrive(empty + s);
            return;
          }
        }
        // the speculative softmax (flashGrid2R's SPEC): a tile whose rows stay within 2^8 of the warp's running maximum keeps it
        __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
        for (int nb = 1; nb < N / 8; ++nb) { x0 = __hmax2(x0, asH2(S[2 * nb])); x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
        auto rescale = [&](float c0, float c1) {
#pragma unroll
          for (int et = 0; et < D / 8; ++et) {
            o[4 * et] *= c0; o[4 * et + 1] *= c0;
            o[4 * et + 2] *= c1; o[4 * et + 3] *= c1;
          }
          l[0] *= c0; l[1] *= c0; l[2] *= c1; l[3] *= c1;
        };
        if constexpr (pairMax) {
          if (!t || __any_sync(~0u, __hgt2_mask(x0, __low2half2(limit)) | __hgt2_mask(x1, __high2half2(limit)))) {
            __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
            both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
            both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
            both = __hmax2(both, peaks);
            const float2 next = __half22float2(both);
            if (t) {
              const float2 old = __half22float2(peaks);
              const float c0 = exp2f(old.x - next.x), c1 = exp2f(old.y - next.y);
              rescale(c0, c1);
            }
            limit = __halves2half2(__float2half_rd(next.x + 8.f), __float2half_rd(next.y + 8.f));
            peaks = both;
          }
          hn0 = __lows2half2(peaks, peaks);
          hn1 = __highs2half2(peaks, peaks);
        } else {
          float t0, t1;
          bool fullStep = true;
          if constexpr (packedMax) {
            // Scores are halves. A strict comparison to a float threshold is
            // exact when the threshold is rounded toward minus infinity.
            if (t > 0) fullStep = __any_sync(~0u, __hgt2_mask(x0, th0) | __hgt2_mask(x1, th1));
          } else {
            t0 = fmaxf(__low2float(x0), __high2float(x0));
            t1 = fmaxf(__low2float(x1), __high2float(x1));
            if (t > 0) {
              fullStep = __any_sync(~0u, t0 > mx0 + 8.f || t1 > mx1 + 8.f);
              if (!fullStep) { hn0 = __float2half2_rn(mx0); hn1 = __float2half2_rn(mx1); }
            }
          }
          if (fullStep) {
            if constexpr (packedMax) {
              // One lane of the half2 per query row. Only widen when rescaling.
              __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
              both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
              both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
              t0 = __low2float(both); t1 = __high2float(both);
              mx0 = __low2float(hn0); mx1 = __low2float(hn1);
            } else {
              t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 1)); t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 2));
              t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 1)); t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 2));
            }
            if (t == 0) {
              mx0 = __half2float(__float2half(t0)); mx1 = __half2float(__float2half(t1));
            } else {
              const float n0 = __half2float(__float2half(fmaxf(mx0, t0))), n1 = __half2float(__float2half(fmaxf(mx1, t1)));
              const float c0 = exp2f(mx0 - n0), c1 = exp2f(mx1 - n1);
              mx0 = n0; mx1 = n1;
              rescale(c0, c1);
            }
            if constexpr (packedMax) {
              th0 = __half2half2(__float2half_rd(mx0 + 8.f));
              th1 = __half2half2(__float2half_rd(mx1 + 8.f));
            }
            hn0 = __float2half2_rn(mx0); hn1 = __float2half2_rn(mx1);
          }
        }
        if constexpr (join64) {
          // With the 128-byte swizzle the second N block holds the ones.
          // Advance V by 2 KiB per K step and decrease its distance to
          // the ones by the same amount, in 16-byte descriptor units.
          const uint32_t start = (vS >> 4) + ((su(smem + L::O_ONES) - vS) << 12);
          fenceF(o); fenceF(l);
#pragma unroll
          for (int kk = 0; kk < N / 16; ++kk) {
            // Issue each product while the next probabilities are computed.
            uint32_t prob[4];
#pragma unroll
            for (int j = 0; j < 4; ++j)
              prob[j] = ex2h2(asU32(__hsub2(asH2(S[4 * kk + j]), (j & 1) ? hn1 : hn0)));
            fenceR(prob);
            wgFence();
            const uint64_t vd = (1ull << 62) | (64ull << 32) | (start + kk * (128u - (128u << 16)));
            mmaOL64(l, o, prob, vd);
          }
        } else if constexpr ((ten || (MIXED && BT == 18 && TAIL_K == 16) || long13 || L::STREAM_HALF || L::STREAM_E8) && !shortQuery && (join32 || join16 || L::STREAM_E8) && !GATED) {
          // Issue P[V|1] every 16 keys. On paired half streams alternate
          // the two rows to move six of sixteen packed exponentials per
          // full tile off MUFU. Both rows use the same mix over 64 keys.
          fenceF(o); fenceF(l);
#pragma unroll
          for (int kk = 0; kk < N / 16; ++kk) {
            uint32_t prob[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const uint32_t arg = asU32(__hsub2(asH2(S[4 * kk + j]), (j & 1) ? hn1 : hn0));
              if constexpr (FIXQ && !K8 && !L::ODD21) {
                const bool quadratic = (kk & 1) ? (j == 1 || j == 2) : (j == ((kk & 2) ? 2 : 1));
                prob[j] = quadratic && !p.hardwareExp ? ex2h2Quadratic(arg) : ex2h2(arg);
              } else if constexpr (ten || (long13 && TAIL_K > 16) || L::STREAM_HALF || L::STREAM_E8) prob[j] = ex2h2(arg);
              else if constexpr (long13) prob[j] = j == 3 && !p.hardwareExp ? ex2h2Root(arg) : ex2h2(arg);
              else prob[j] = j == 3 && !p.hardwareExp ? ex2h2Fma(arg) : ex2h2(arg);
            }
            fenceR(prob);
            wgFence();
            const uint32_t v0 = su(smem) + kvOff + K_B;
            // A constant two-row stride lets all four stages share a base.
            const uint32_t start = fixed && !tail
                ? (v0 >> 4) + ((su(smem + L::O_ONES) - v0) << 12) + s * ((2 * KV_ROW >> 4) - (2 * KV_ROW << 12))
                : (vS >> 4) + ((su(smem + L::O_ONES) - vS) << 12);
            const uint64_t vd = (2ull << 62) | (32ull << 32) | (start + kk * (64u - (64u << 16)));
            if constexpr (D == 32) mmaOL(l, o, prob, vd);
          }
        } else {
#pragma unroll
          for (int nb = 0; nb < N / 8; ++nb) {
            S[2 * nb] = ex2h2(asU32(__hsub2(asH2(S[2 * nb]), hn0)));
            S[2 * nb + 1] = ex2h2(asU32(__hsub2(asH2(S[2 * nb + 1]), hn1)));
          }
          if constexpr (shortQuery) {
            warpPV16<N>(o, l, S, vS, lane);
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            __syncwarp();
            if constexpr (named) releaseTile(t);
            else if (lane == 0) barArrive(empty + s);
            return;
          }
          fenceR(S); fenceF(o); fenceF(l);
          wgFence();
#pragma unroll
          for (int kk = 0; kk < N / 16; ++kk) {
            if constexpr ((join32 && !GATED) || JOIN_LONG || join16) {
              static_assert(D == 32 && !GATED && (join16 || L::STREAM_E8 || (!QQ && K8 && Q8)));
              // V is N-major with 64-byte swizzling. Its next 32-column
              // block starts at the leading dimension offset. Point it at
              // the shared ones. Both descriptor fields count 16-byte units.
              // Each K step advances V by 1024 bytes and backs the offset
              // up by the same amount, keeping the ones fixed.
              const uint32_t v0 = su(smem) + kvOff + K_B;
              // A constant two-row stride lets all four stages share a base.
              const uint32_t start = fixed && !tail
                  ? (v0 >> 4) + ((su(smem + L::O_ONES) - v0) << 12) + s * ((2 * KV_ROW >> 4) - (2 * KV_ROW << 12))
                  : (vS >> 4) + ((su(smem + L::O_ONES) - vS) << 12);
              const uint64_t vd = (2ull << 62) | (32ull << 32) | (start + kk * (64u - (64u << 16)));
              mmaOL(l, o, S + 4 * kk, vd);
            } else {
              if constexpr (D == 64) mmaO64(o, S + 4 * kk, desc128(vS + kk * 2048));
              else if constexpr (D == 32) mmaO(o, S + 4 * kk, desc64(vS + kk * 1024)); else mmaO16(o, S + 4 * kk, desc32(vS + kk * 512));
              mmaL(l, S + 4 * kk, dOnes);
            }
          }
        }
        wgCommit();
        // The final tile has no successor to retire it, even at full width.
        if (!overlap || N < BK || ((L::WRAP13 || (QQ && stream32)) && !SHORT_K && lastStreamTile)) {
          wgWait0();
          fenceF(o); fenceF(l);
          if constexpr (named) releaseTile(t);
          else if (lane == 0) barArrive(empty + s);
        }
      };
      if constexpr (SHORT_K || stream32 || long13) {
        // A 16-key tail uses an exact tile count. Specializing the loop
        // folds the first softmax initialization and the ring offsets.
        // Keep the partial-query loop compact on the nine-tile FP8 path.
        if constexpr (panel) {
#pragma unroll
          for (int t = 0; t < panel; ++t, ++u) attend(t, std::integral_constant<int, BK>{});
          if (tiles > panel + 1) {
            attend(panel, std::integral_constant<int, BK>{});
            ++u;
          }
        } else if constexpr (FIXQ) {
#pragma unroll
          for (int t = 0; t < BT - 1; ++t, ++u) attend(t, std::integral_constant<int, BK>{});
        } else if constexpr (ten && (K8 || TAIL_K <= 32)) {
          // Unroll nine complete tiles. Wider half tails spill with this loop.
#pragma unroll
          for (int t = 0; t < 9; ++t, ++u) attend(t, std::integral_constant<int, BK>{});
        } else if constexpr (long13 || (MIXED && TAIL_K == 16 && BT <= 18 && !shortQuery)) {
#pragma unroll
          for (int t = 0; t < lastTile; ++t, ++u) attend(t, std::integral_constant<int, BK>{});
        } else if constexpr (stream32 || ten) {
          // These grids always have more than one tile. Initialize the
          // online maximum once so the steady loop only votes on updates.
          attend(0, std::integral_constant<int, BK>{});
          ++u;
#pragma unroll 1
          for (int t = 1; t < tiles - 1; ++t, ++u) attend(t, std::integral_constant<int, BK>{});
        } else {
          for (int t = 0; t < tiles - 1; ++t, ++u) attend(t, std::integral_constant<int, BK>{});
        }
        attend(tiles - 1, std::integral_constant<int, TAIL_K>{}, true);
        ++u;
      } else {
        for (int t = 0; t < tiles; ++t, ++u) attend(t, std::integral_constant<int, BK>{});
      }
      if constexpr (RB && SPLIT_TAIL) {
        int nqt, nrow0, nh, ncmb;
        if (!itemAt(k + 1, nqt, nrow0, nh, ncmb) || ncmb != curCmb) {
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          __syncwarp();
          if (lane == 0) barArrive(bEmpty);
        }
      }
      if constexpr (shortQuery) { if (warp >= TAIL_K / 16) continue; }
      // o / l under the gate, staged in the warp's slice and stored as whole 16-byte pieces
      const float inv0 = (std::is_same_v<OT, uint8_t> ? p.outSc : 1.f) / l[0];
      const float inv1 = (std::is_same_v<OT, uint8_t> ? p.outSc : 1.f) / l[2];
      if constexpr (L::REG_OUT) {
        // One exchange per 16 channels. Adjacent lanes split two
        // eight-channel fragments and each writes four contiguous
        // halves. This frees 16 KiB for the K/V ring without a full
        // four-lane transpose. Padded lanes still join the shuffle.
        static_assert(std::is_same_v<OT, half>);
#pragma unroll
        for (int side = 0; side < 2; ++side) {
          const float inv = side ? inv1 : inv0;
          const int i = q0 + warp * 16 + side * 8 + g;
          uint32_t r[4];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int pos = 4 * j + 2 * side;
            r[j] = pack2(o[pos] * inv, o[pos + 1] * inv);
          }
          const size_t dst = (size_t)(row0 + wr) * p.outRowStride + (size_t)i * p.outPosStride + h * D;
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const bool odd = tig & 1;
            const uint32_t other = __shfl_xor_sync(~0u, odd ? r[2 * j] : r[2 * j + 1], 1);
            const uint2 pair = odd ? make_uint2(other, r[2 * j + 1]) : make_uint2(r[2 * j], other);
            if (live && i < n) *reinterpret_cast<uint2*>(reinterpret_cast<half*>(p.out) + dst + j * 16 + (tig & 1) * 8 + (tig & 2) * 2) = pair;
          }
        }
      } else if constexpr (LONG_BIAS && !K8) {
        // Stage eight rows per warp at a time. The saved 8 KiB holds
        // the thirteenth bias tile while all three K/V stages stay live.
#pragma unroll
        for (int side = 0; side < 2; ++side) {
          const float inv = side ? inv1 : inv0;
#pragma unroll
          for (int et = 0; et < 4; ++et) {
            const int pos = 4 * et + 2 * side;
            *reinterpret_cast<half2*>(Ys + g * D + et * 8 + tig * 2) = __floats2half2_rn(o[pos] * inv, o[pos + 1] * inv);
          }
          __syncwarp();
          const int i = q0 + warp * 16 + side * 8 + g;
          if (live && i < n)
            *reinterpret_cast<uint4*>(reinterpret_cast<OT*>(p.out) + (size_t)(row0 + wr) * p.outRowStride + (size_t)i * p.outPosStride + h * D + tig * 8) =
                *reinterpret_cast<const uint4*>(Ys + g * D + tig * 8);
          __syncwarp();
        }
      } else {
#pragma unroll
        for (int et = 0; et < D / 8; ++et) {
          const int e = et * 8 + tig * 2;
          auto cv = [](float x, float y) {
            if constexpr (std::is_same_v<OT, uint8_t>) {
              uint16_t r;
              asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(y), "f"(x));
              return r;
            } else if constexpr (std::is_same_v<OT, half>) return __floats2half2_rn(x, y);
            else return __floats2bfloat162_rn(x, y);
          };
          using OT2 = decltype(cv(0.f, 0.f));
          if constexpr ((K8 && !GATED) || NO_GATE) {
            *reinterpret_cast<OT2*>(Ys + g * D + e) = cv(o[4 * et] * inv0, o[4 * et + 1] * inv0);
            *reinterpret_cast<OT2*>(Ys + (g + 8) * D + e) = cv(o[4 * et + 2] * inv1, o[4 * et + 3] * inv1);
          } else if constexpr (GATED && K8 && Q8) {
            auto e4toF2 = [](uint32_t u16) -> float2 {
              uint32_t h2;
              asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"((uint16_t)u16));
              return __half22float2(asH2(h2));
            };
            auto sg16 = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.03125f * v)); return fmaf(0.5f, th, 0.5f); };
            const float2 a = e4toF2(ga[et]), b = e4toF2(gb[et]);
            *reinterpret_cast<OT2*>(Ys + g * D + e) = cv(o[4 * et] * inv0 * sg16(a.x), o[4 * et + 1] * inv0 * sg16(a.y));
            *reinterpret_cast<OT2*>(Ys + (g + 8) * D + e) = cv(o[4 * et + 2] * inv1 * sg16(b.x), o[4 * et + 3] * inv1 * sg16(b.y));
          } else {
            // (the gate's sigmoid one special-function operation, (1 + tanh(g / 2)) / 2, where 1 / (1 + e^-g) is two: the softmax's
            // exponentials have that unit to themselves otherwise, and a 64-key tile's worth of them is what a block's gates cost)
            auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
            if (!GATED && p.noGate) {
              *reinterpret_cast<OT2*>(Ys + g * D + e) = cv(o[4 * et] * inv0, o[4 * et + 1] * inv0);
              *reinterpret_cast<OT2*>(Ys + (g + 8) * D + e) = cv(o[4 * et + 2] * inv1, o[4 * et + 3] * inv1);
            } else {
              const float2 a = __half22float2(asH2(ga[et])), b = __half22float2(asH2(gb[et]));
              *reinterpret_cast<OT2*>(Ys + g * D + e) = cv(o[4 * et] * inv0 * sg(a.x), o[4 * et + 1] * inv0 * sg(a.y));
              *reinterpret_cast<OT2*>(Ys + (g + 8) * D + e) = cv(o[4 * et + 2] * inv1 * sg(b.x), o[4 * et + 3] * inv1 * sg(b.y));
            }
          }
        }
        __syncwarp();
        constexpr int ELEMS16 = 16 / (int)sizeof(OT);
        constexpr int PIECES = D / ELEMS16;
        constexpr int ITERS = (16 * PIECES) / 32;
#pragma unroll
        for (int kk = 0; kk < ITERS; ++kk) {        // (a row is PIECES pieces of 16 bytes)
          const int uu = kk * 32 + lane, r = uu / PIECES, c = (uu % PIECES) * ELEMS16, i = q0 + warp * 16 + r;
          if (live && i < n)
            *reinterpret_cast<uint4*>(reinterpret_cast<OT*>(p.out) + (size_t)(row0 + wr) * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
                *reinterpret_cast<const uint4*>(Ys + r * D + c);
        }
        __syncwarp();
      }
    }
  };
  if constexpr (MIXED && SHORT_K && BT == 18) {
    // At 513-560 tokens, only the live warps of the ninth tile need P[V|1].
    if (!paired) return consume(std::true_type{});
  }
  consume(std::false_type{});
#endif
}

// Reserve seven bias tiles for the smaller grids with 17-48 live
// queries at the end. Only a nine-tile grid uses warp PV in that range.
// Full tails can share one kernel for all three grid sizes.
constexpr int mixedCapacity(int tiles, int last) {
  if (tiles == 11 || last == 16) return tiles;
  return tiles < 9 && last < BK ? 7 : 9;
}

constexpr int mixedStages(bool e8, int capacity, int last) {
  // The register output path frees the fourth stage at nine
  // tiles in half precision. Eleven tiles retain shared output.
  if (capacity == 11) return 2;
  // The nine-tile E4M3 48-key tail retains its shared output
  // and three-stage layout. The register path lost at 558.
  if (e8 && ((capacity == 7 && last == 16) || (capacity == 9 && last == 48))) return 3;
  return 4;
}

#ifdef LF_AF3_RING
#include "flashpair90.cuh"
#include "flashquad90.cuh"
#include "flashpv90.cuh"
#include "flashtemplate90.cuh"
// Adapted from NEON 89061c9f. Choose the bias map promotion independently.
inline CUtensorMap map3L2p(CUtensorMapDataType t, const void* ptr, std::array<uint64_t, 3> dims,
                           std::array<uint64_t, 2> strides, std::array<uint32_t, 3> box,
                           CUtensorMapSwizzle sw, CUtensorMapL2promotion l2p) {
  CUtensorMap m;
  const cuuint32_t es[3] = { 1, 1, 1 };
  CUresult r = tc5a::encoder()(&m, t, 3, const_cast<void*>(ptr), dims.data(), strides.data(), box.data(), es,
                               CU_TENSOR_MAP_INTERLEAVE_NONE, sw, l2p, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) { fprintf(stderr, "flash90 map3L2p failed (%d)\n", (int)r); lfExit(1); }
  return m;
}

#endif

// where it runs: a compute capability 9.0 card in a build that holds the kernels, and a grid big enough to fill the persistent
// blocks (at 70 tokens flashGrid2R's many small blocks are ahead: 13 against 15 us)
inline bool use(int n, size_t rows) { static const bool on = hopperKernels(); return on && n >= h90Min() && rows >= 64; }

// The single- and paired-query schedules share TMA boxes with their
// short-key variants. Each specialization needs its own smem attribute.
template <int R, int NST, class OT, int D, bool QQ, bool GATED>
inline void resident8(const Params& p, int n, int sms, unsigned blocks) {
  using Layout = RBLay<R, NST, D, true, QQ, true, true, GATED>;
  auto launch = [&](auto shortKeys) {
    constexpr bool tail = decltype(shortKeys)::value;
    auto kernel = flash90K<R, NST, OT, 1, D, true, QQ, true, true, !QQ, GATED, tail>;
    static LF_TLS bool ready = false;
    if (!ready) {
      CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
      ready = true;
    }
    kernel<<<blocks, Layout::THREADS, Layout::BYTES, STREAM>>>(p);
  };
  if (sms == 114 && n >= 128 && (n - 1) % BK < 16) launch(std::true_type{});
  else launch(std::false_type{});
}

// Two adjacent query tiles share K/V over two rows. BT gives the
// exact count for half and for the fixed five-stage E4M3 streams.
template <bool E8, int TILES, int LAST>
inline void streamPair(const Params& p, int sms) {
  // The 18-tile E4M3 schedule reserves two slots after a 16-tile prefix.
  // Zero selects the rolling five-stage ring with a runtime tile count.
  static_assert(TILES || (E8 && LAST == BK));
  constexpr bool panel = E8 && TILES == 18;
  constexpr int stages = E8 ? (panel ? 6 : 5) : 4;
  constexpr bool exactCount = !E8 || TILES == 16 || TILES == 19 || TILES == 22;
  constexpr int cap = exactCount ? TILES : (panel ? TILES - 2 : 8);
  using Layout = RBLay<4, stages, 32, E8, true, E8, false, false, cap, !E8>;
  static_assert(Layout::BYTES <= 232448);
  auto kernel = flash90K<4, stages, half, 1, 32, E8, true, E8, false, false, false, LAST < BK, cap, false, E8, LAST, !E8>;
  static LF_TLS bool ready = false;
  if (!ready) {
    CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
    ready = true;
  }
  const unsigned blocks = (Layout::ODD19 || Layout::ODD21) ? 114 : std::min(p.items, sms);
  kernel<<<blocks, Layout::THREADS, Layout::BYTES, STREAM>>>(p);
}

template <bool E8, int TILES>
inline void streamPairGrid(const Params& p, int sms) {
  static_assert((TILES == 19 || (!E8 && TILES == 21) || TILES % 2 == 0) && TILES >= 12 && TILES <= 22);
  const int last = p.n - (TILES - 1) * BK;
  if (last <= 16) streamPair<E8, TILES, 16>(p, sms);
  else if constexpr (TILES == 21) streamPair<E8, TILES, 32>(p, sms);
  else if (last <= 32) streamPair<E8, TILES, 32>(p, sms);
  else if (last <= 48) streamPair<E8, TILES, 48>(p, sms);
  else streamPair<E8, TILES, BK>(p, sms);
}

// Above the resident bias limit, share one streamed bias tile over
// four rows. A single query tile avoids an extra 64 queries when
// the number of tiles is odd. The TMA ring still transfers full tiles.
template <bool GATED, int LAST, int PREFIX = 0>
inline void streamRows8(const Params& p, int sms) {
  constexpr int stages = PREFIX ? 6 : GATED ? 4 : 5;
  constexpr int cap = PREFIX ? PREFIX : 8;
  static_assert(!PREFIX || !GATED);
  using OT = std::conditional_t<GATED, uint8_t, half>;
  using Layout = RBLay<4, stages, 32, true, false, true, false, GATED, cap>;
  static_assert(Layout::BYTES <= 232448);
  auto kernel = flash90K<4, stages, OT, 1, 32, true, false, true, false, false, GATED, LAST < BK, cap, false, !GATED, LAST>;
  static LF_TLS bool ready = false;
  if (!ready) {
    CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
    ready = true;
  }
  kernel<<<(unsigned)std::min(p.items, sms), Layout::THREADS, Layout::BYTES, STREAM>>>(p);
}

template <bool E8, int TILES, int LAST = 16>
inline void mixedQueries(const Params& p) {
  constexpr int stages = mixedStages(E8, TILES, LAST);
  using Layout = RBLay<4, stages, 32, E8, false, E8, true, false, 2 * TILES, !E8, false, false, true, LAST>;
  static_assert(Layout::BYTES <= 232448);
  auto kernel = flash90K<4, stages, half, 1, 32, E8, false, E8, true, false, false, LAST < BK, 2 * TILES, false, false, LAST, !E8, false, false, true>;
  static LF_TLS bool ready = false;
  if (!ready) {
    CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
    ready = true;
  }
  kernel<<<112, Layout::THREADS, Layout::BYTES, STREAM>>>(p);
}

template <bool E8>
inline void oddQueries(const Params& p, int tiles) {
  const int last = (p.n - 1) % BK + 1;
  auto launch = [&](auto width) {
    constexpr int k = decltype(width)::value;
    if (tiles == 5) mixedQueries<E8, mixedCapacity(5, k), k>(p);
    else if (tiles == 7) mixedQueries<E8, mixedCapacity(7, k), k>(p);
    else mixedQueries<E8, mixedCapacity(9, k), k>(p);
  };
  if (last > 48) launch(std::integral_constant<int, BK>{});
  else if (last > 32) launch(std::integral_constant<int, 48>{});
  else if (last > 16) launch(std::integral_constant<int, 32>{});
  else launch(std::integral_constant<int, 16>{});
}

template <bool E8, int LAST, int tiles>
inline void longBias(const Params& p, int sms) {
  using Layout = RBLay<4, 3, 32, E8, false, E8, true, false, tiles, !E8, false, true, false, LAST>;
  static_assert(Layout::BYTES <= 232448);
  auto kernel = flash90K<4, 3, half, 1, 32, E8, false, E8, true, true, false, LAST < BK, tiles, false, E8, LAST, !E8, false, true>;
  static LF_TLS bool ready = false;
  if (!ready) {
    CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
    ready = true;
  }
  kernel<<<sms, Layout::THREADS, Layout::BYTES, STREAM>>>(p);
}

// At ten query tiles, keep the 110-block grid and its original
// K/V staging. Round the final product up to 16 live columns at a time.
template <bool E8, int LAST>
inline void tenTiles(const Params& p, int sms) {
  constexpr int cap = E8 ? 13 : 10;
  using Layout = RBLay<4, 3, 32, E8, false, E8, true, false, cap, !E8>;
  static_assert(Layout::BYTES <= 232448);
  auto kernel = flash90K<4, 3, half, 1, 32, E8, false, E8, true, true, false, true, cap, false, E8, LAST, !E8>;
  static LF_TLS bool ready = false;
  if (!ready) {
    CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
    ready = true;
  }
  kernel<<<sms / 10 * 10, Layout::THREADS, Layout::BYTES, STREAM>>>(p);
}

template <bool E8>
inline void tenTileGrid(const Params& p, int sms) {
  const int last = p.n - 9 * BK;
  if (last <= 16) tenTiles<E8, 16>(p, sms);
  else if (last <= 32) tenTiles<E8, 32>(p, sms);
  else if (last <= 48) tenTiles<E8, 48>(p, sms);
  else tenTiles<E8, BK>(p, sms);
}

// Balance complete (query, head) sets and split the remaining rows.
// Preserve the full TMA boxes and trim only the final key product.
inline void balancedQueries(const Params& p, int sms) {
  const int last = p.n - 12 * BK;
  if (last <= 16) longBias<true, 16, 13>(p, sms);
  else if (last <= 32) longBias<true, 32, 13>(p, sms);
  else if (last <= 48) longBias<true, 48, 13>(p, sms);
  else longBias<true, BK, 13>(p, sms);
}

// The output projection owns the gate. Removing its shared memory
// reservation from both query buffers makes room for a fourth stage.
template <int LAST>
inline void streamRows16(const Params& p, int sms) {
  using Layout = RBLay<4, 4, 32, false, false, false, false, false, 8, true>;
  static_assert(Layout::BYTES <= 232448);
  auto kernel = flash90K<4, 4, half, 1, 32, false, false, false, false, false, false, LAST < BK, 8, false, false, LAST, true>;
  static LF_TLS bool ready = false;
  if (!ready) {
    CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
    ready = true;
  }
  kernel<<<(unsigned)std::min(p.items, sms), Layout::THREADS, Layout::BYTES, STREAM>>>(p);
}

template <int R, int NST, class OT, int MB = 1, int D = 32>
void runR(const half* qkvg, const half* bias, int stride, OT* out, int n, int heads, size_t rows, float scale, const float* qBias,
          size_t ors, size_t ops) {
  using L = RBLay<R, NST, D, false, false, false, false>;
  const size_t W = (size_t)heads * D;
  if (stride % 8) { fprintf(stderr, "flash90: bias stride %d not a multiple of 8\n", stride); lfExit(1); }
  static LF_TLS bool attr = false;
  if (!attr) { CK(cudaFuncSetAttribute((flash90K<R, NST, OT, MB, D>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L::BYTES)); attr = true; }
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  static const bool rb = !(getenv("AF3_FL_RB") && !atoi(getenv("AF3_FL_RB")));
  size_t per = (size_t)1 << 20;
#ifdef LF_AF3_RING
  // Bound the QKVG working set for the 22-query-tile scaled path.
  // Each slice reuses the same bias and advances the Q/K/V and output maps.
  if constexpr (D == 32 && R == 4 && NST == 3 && MB == 1 && std::is_same_v<OT, half>) {
    if (scaledQuad && rb && sms == 114 && heads == 4 && rows == (size_t)n &&
        n >= 1345 && n <= 1400 && GATE_OUT.in && GATE_OUT.scaledV && !GATE_OUT.k8)
      per = 360;
  }
#endif
  for (size_t at = 0; at < rows; at += per) {
    const size_t r = std::min(per, rows - at);
    Params p;
    p.hardwareExp = tc5a::hardwareExp;
    const std::array<uint64_t, 3> dims = { (uint64_t)4 * W, (uint64_t)n, r };
    const std::array<uint64_t, 2> strides = { (uint64_t)4 * W * 2, (uint64_t)n * 4 * W * 2 };
    p.mq = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * n * 4 * W, dims, strides, { (uint32_t)D, 64, 1 }, D == 64 ? CU_TENSOR_MAP_SWIZZLE_128B : D == 32 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_32B);
    p.mg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * n * 4 * W, dims, strides, { (uint32_t)D, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
    p.mb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                      { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.out = out + at * ors; p.qBias = qBias; p.outRowStride = ors; p.outPosStride = ops;
    p.n = n; p.heads = heads; p.rows = (int)r; p.scale = scale; p.outSc = 1.f;
    p.noGate = false;
    if constexpr (D == 32 && std::is_same_v<OT, half>) { if (GATE_OUT.in) { p.noGate = true; GATE_OUT.att = true; } }
    p.items = (int)(((size_t)n + BQ - 1) / BQ * ((r + R - 1) / R) * heads);
#ifdef LF_AF3_RING
    if constexpr (D == 16 && R == 4 && NST == 3 && MB == 1 && std::is_same_v<OT, half>) {
      if (templatePair && sms == 114 && n >= 577 && n <= 1400) {
        const size_t posS = 4 * W, rowS = n * posS;
        const int qt = (n + BK - 1) / BK, last = (n - 1) % BK + 1;
        const int rg4 = (r + 3) / 4;
        const int qtp16 = (qt + 1) / 2;
        p.items = heads * rg4 * qtp16;
        p.mq8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * rowS, dims, strides, { 16u, 64u, 4u },
                        CU_TENSOR_MAP_SWIZZLE_NONE);
        const cuuint64_t shape4[] = { W, (cuuint64_t)n, 4u, r };
        const cuuint64_t pitch4[] = { (cuuint64_t)posS * 2, 2 * W, (cuuint64_t)rowS * 2 };
        const cuuint32_t box4[] = { 16u, (cuuint32_t)BK, 2u, 4u }, step4[] = { 1u, 1u, 1u, 1u };
        const CUresult rc = tc5a::encoder()(&p.mk8, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 4,
            const_cast<half*>(qkvg + at * rowS), shape4, pitch4, box4, step4,
            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_32B,
            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        if (rc != CUDA_SUCCESS) { fprintf(stderr, "flash90 launchTemplatePair 4D K/V map failed (%d)\n", (int)rc); lfExit(1); }
        if (last <= 16)      launchTemplatePair<16>(p, sms);
        else if (last <= 32) launchTemplatePair<32>(p, sms);
        else if (last <= 48) launchTemplatePair<48>(p, sms);
        else                 launchTemplatePair<BK>(p, sms);
        continue;
      }
    }
#endif
    if constexpr (D == 32 && R == 4 && NST == 3 && MB == 1) {
      const int qt1 = (n + BQ - 1) / BQ, qtp = (qt1 + 1) / 2, nc = heads * qtp;
      const int rg2 = (int)((r + 1) / 2), rg4 = (int)((r + 3) / 4);
      if constexpr (std::is_same_v<OT, half>) {
        const bool mixed = rb && sms == 114 && heads == 4 && r == (size_t)n &&
                           (qt1 == 5 || qt1 == 7 || qt1 == 9);
        const bool long13 = sms == 114 && heads == 4 && n >= 769 && n <= 784;
        const cuuint64_t shape[] = {W, (cuuint64_t)n, 4, r};
        const cuuint64_t pitch[] = {8 * W, 2 * W, 8 * W * n};
        auto kvMap = [&](CUtensorMap& map, cuuint32_t height, cuuint32_t depth = 1) {
          const cuuint32_t box[] = {32, height, 2, depth}, step[] = {1, 1, 1, 1};
          const CUresult rc = tc5a::encoder()(&map, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 4,
              const_cast<half*>(qkvg + at * n * 4 * W), shape, pitch, box, step,
              CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
              CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
          if (rc != CUDA_SUCCESS) { fprintf(stderr, "flash90 K/V tensor map failed (%d)\n", (int)rc); lfExit(1); }
        };
#ifdef LF_AF3_RING
        if (scaledQuad && rb && sms == 114 && heads == 4 && rows == (size_t)n && p.noGate &&
            !GATE_OUT.k8 && n >= 577 && n <= 1400) {
          const bool linear = GATE_OUT.scaledV;
          if (at + r == rows) GATE_OUT.scaledV = false;
          p.pvBad = scaledQuad;
          // NEON X115. Scaling V and the denominator together leaves
          // the quotient unchanged and doubles FP16 accumulator headroom.
          if (obScale32) p.denom16 = 0x28002800u;  // half2(1/32)
          p.items = ((qt1 + 3) / 4) * rg4 * heads;
          if (GATE_OUT.packed16) {
            // The 360-row slices start on four-row group boundaries.
            const uint64_t nt = (n + 63) / 64;
            p.mk8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, GATE_OUT.packed16 + at * nt * 32768,
                                {128, 256, r * nt}, {128, 32768}, {128, 256, 1}, CU_TENSOR_MAP_SWIZZLE_NONE);
            p.mq8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * n * W,
                                {W, (uint64_t)n, r}, {2 * W, 2 * W * n}, {32, 64, 4}, CU_TENSOR_MAP_SWIZZLE_64B);
            scaledGrid<false, true, false, true>(p, sms, linear);
            continue;
          }
          kvMap(p.mk8, BK, 4);
          p.mq8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * n * 4 * W,
                              dims, strides, {32, 64, 4}, CU_TENSOR_MAP_SWIZZLE_64B);
          // Keep the four heads of a row group close together, including
          // the 21- and 22-tile grids. Preserve the old order for A/B tests.
          static const bool longRowHeads = !getenv("AF3_DISABLE_LONG_ROW_HEADS");
          if (n <= 1280 || longRowHeads) scaledGrid<false, true>(p, sms, linear);
          else scaledGrid<false, false>(p, sms, linear);
          continue;
        }
        if (pairStream && rb && sms == 114 && heads == 4 && r == (size_t)n && p.noGate && !GATE_OUT.k8 &&
            (qt1 == 10 || qt1 == 13) && (n - 1) % BK >= 16 && (n - 1) % BK < 32) {
          kvMap(p.mk8, BK, 4);
          p.mq8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * n * 4 * W,
                              dims, strides, {32, 64, 4}, CU_TENSOR_MAP_SWIZZLE_64B);
          p.items = qtp * rg4 * heads;
          if (qt1 == 10) launchPairStream<32, false>(p, sms);
          else launchPairStream<32, true>(p, sms);
          continue;
        }
#endif
        if ((mixed || long13) && p.noGate && !GATE_OUT.k8) {
          if ((n - 1) % BK < 16) {
            // Reuse the otherwise idle K8 map slot on this half-only path.
            // Splitting the channel dimension exposes the projection index
            // without changing the interleaved layout or the 64-byte swizzle.
            kvMap(p.mk8, BK);
            if (qt1 != 7) {
              // Matrix Q reads mq and the gate is external. Reuse mg for the final 16 K/V rows.
              kvMap(p.mg, 16);
              if (!long13) p.mq8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias,
                  { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                  { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 16, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
            }
          }
          if (long13) longBias<false, 16, 13>(p, sms);
          else oddQueries<false>(p, qt1);
          continue;
        }
        if (rb && sms == 114 && p.noGate && heads == 4 && r == (size_t)n &&
            qt1 == 10 && !GATE_OUT.k8) {
          tenTileGrid<false>(p, sms);
          continue;
        }
        // Long grids keep the existing row chunks. Stream four
        // half rows per bias with dynamic trip count and FP32 P[V|1].
        const bool longStream = sms == 114 && heads == 4 && n > 1400 && n <= 4224;
        if (sms == 114 && p.noGate && !GATE_OUT.k8 && heads == 4 && n > 640 && (n <= 1400 || longStream)) {
          const int last = (n - 1) % BK + 1;
          // Reuse K/V across adjacent queries. The unpaired query at
          // 19 or 21 tiles uses the same two-row maps twice for four rows.
          // The compact 769–784 case already ran above.
          // The 21-tile schedule wins only for the two shorter key products.
          if (!longStream && (qt1 == 19 || (qt1 == 21 && last <= 32) || (qt1 >= 12 && qt1 % 2 == 0))) {
            // One Q box per query tile and one K/V box per stage.
            p.items = qtp * rg2 * heads;
            kvMap(p.mk8, BK, 2);
            p.mq8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * n * 4 * W,
                               dims, strides, {32, 64, 2}, CU_TENSOR_MAP_SWIZZLE_NONE);
            if (qt1 == 12) streamPairGrid<false, 12>(p, sms);
            else if (qt1 == 14) streamPairGrid<false, 14>(p, sms);
            else if (qt1 == 16) streamPairGrid<false, 16>(p, sms);
            else if (qt1 == 18) streamPairGrid<false, 18>(p, sms);
            else if (qt1 == 19) streamPairGrid<false, 19>(p, sms);
            else if (qt1 == 20) streamPairGrid<false, 20>(p, sms);
            else if (qt1 == 21) streamPairGrid<false, 21>(p, sms);
            else streamPairGrid<false, 22>(p, sms);
            continue;
          }
          // The half stream has no packed operands, so both byte-map
          // slots are available. Q is unswizzled. K/V use the same
          // swizzle as the single-row map and fill four adjacent pairs.
          kvMap(p.mk8, BK, 4);
          p.mq8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * n * 4 * W,
                             dims, strides, {32, 64, 4}, CU_TENSOR_MAP_SWIZZLE_NONE);
          if (last <= 16) streamRows16<16>(p, sms);
          else if (last <= 32) streamRows16<32>(p, sms);
          else if (last <= 48) streamRows16<48>(p, sms);
          else streamRows16<BK>(p, sms);
          continue;
        }
        if (p.noGate && GATE_OUT.k8) {       // (the keys e4m3: their bytes at the head of the k quarter)
          const std::array<uint64_t, 3> dims8 = { (uint64_t)8 * W, (uint64_t)n, r };
          const std::array<uint64_t, 2> strides8 = { (uint64_t)8 * W, (uint64_t)n * 8 * W };
          p.mk8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W, dims8, strides8, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
          if (GATE_OUT.q8) {             // (the queries e4m3 at this scale over four: no bias, and the scale gin90 was told)
            if (qBias || fabsf(scale * LOG2E - GATE_OUT.qs) > 1e-6f * GATE_OUT.qs) { fprintf(stderr, "flash90: e4m3 queries written for another scale or under a query bias\n"); lfExit(1); }
            p.mq8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W, dims8, strides8, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
#ifdef LF_AF3_RING
            // At six query groups keep Q/K/V promotion and avoid overfetching bias.
            if (scaledQuad && rb && sms == 114 && heads == 4 && r == (size_t)n && n >= 577 && n <= 1400) {
              const bool linear = GATE_OUT.scaledV;
              GATE_OUT.scaledV = false;
              p.pvBad = scaledQuad;
              if (obScale32) {
                p.denom16 = 0x28002800u;  // FP16 fallback
                p.denom8 = 0x10101010u;   // E4M3(1/32)
              }
              p.mk8 = p.mq8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W,
                                         dims8, strides8, {32, 64, 4}, CU_TENSOR_MAP_SWIZZLE_32B);
              p.mq = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * n * 4 * W,
                                 dims, strides, {32, 64, 4}, CU_TENSOR_MAP_SWIZZLE_64B);
              p.items = ((qt1 + 3) / 4) * rg4 * heads;
              if (n > 1280)
                p.mb = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                              { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 64, 1 },
                              CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE);
              if (GATE_OUT.mixedKV) {
                const uint64_t N = n, tiles = (N + BK - 1) / BK;
                p.mq8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg, {128, N, N},
                                   {128, 128 * N}, {32, 64, 4}, CU_TENSOR_MAP_SWIZZLE_32B);
                p.mq = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, GATE_OUT.mixedKV,
                                  {128, 192, N * tiles}, {128, 24576}, {128, 192, 1}, CU_TENSOR_MAP_SWIZZLE_NONE);
                scaledGrid<true, true, false, true>(p, sms, false);
                continue;
              }
              if (GATE_OUT.transposedV) {
                const uint64_t tiles = (n + 63) / 64;
                if (packedKV(n)) {
                  const uint64_t N = n;
                  p.mq8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8,
                                     reinterpret_cast<const uint8_t*>(qkvg) + at * N * 128,
                                     {128, N, r}, {128, 128 * N}, {32, 64, 4}, CU_TENSOR_MAP_SWIZZLE_32B);
                  p.mq = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, GATE_OUT.transposedV,
                                     {128, 128, n * tiles}, {128, 16384},
                                     {128, 128, 1}, CU_TENSOR_MAP_SWIZZLE_NONE);
                  GATE_OUT.gathered8 = GATE_OUT.wantGather8 && !GATE_OUT.biasT;
                  scaledGrid<true, true, true, true>(p, sms, true);
                  continue;
                }
                p.mq = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, GATE_OUT.transposedV,
                                   {64, 128 * tiles, (uint64_t)n}, {64, 8192 * tiles},
                                   {64, 32, 1}, CU_TENSOR_MAP_SWIZZLE_64B);
                scaledGrid<true, true, true>(p, sms, true);
              } else scaledGrid<true, true>(p, sms, linear);
              continue;
            }
            if (queryQuad && rb && sms == 114 && heads == 4 && r == (size_t)n && n >= 577 && n <= 1400) {
              p.mk8 = p.mq8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W,
                                         dims8, strides8, {32, 64, 3}, CU_TENSOR_MAP_SWIZZLE_32B);
              p.mq = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * n * 4 * W,
                                 dims, strides, {32, 64, 3}, CU_TENSOR_MAP_SWIZZLE_64B);
              p.items = ((qt1 + 3) / 4) * ((r + 2) / 3) * heads;
              const int last = (n - 1) % BK + 1;
              // Four full query groups profit more from another K/V stage.
              if (qt1 == 16) {
                if (last <= 16) launchQueryQuad<16, true>(p, sms);
                else if (last <= 32) launchQueryQuad<32, true>(p, sms);
                else if (last <= 48) launchQueryQuad<48, true>(p, sms);
                else launchQueryQuad<64, true>(p, sms);
              } else if (last <= 16) launchQueryQuad<16>(p, sms);
              else if (last <= 32) launchQueryQuad<32>(p, sms);
              else if (last <= 48) launchQueryQuad<48>(p, sms);
              else launchQueryQuad<64>(p, sms);
              continue;
            }
#endif
            if (rb && sms == 114 && heads == 4 && r == (size_t)n && qt1 == 11 && n <= 688) {
              if (n <= 656) mixedQueries<true, 11>(p);
              else if (n <= 672) mixedQueries<true, 11, 32>(p);
              else mixedQueries<true, 11, 48>(p);
              continue;
            }
            if (mixed) {
              if (qt1 == 5 && (n - 1) % BK < 16) {
                // Matrix Q reads mk8. The unused gate and Q maps cover the final K and V.
                p.mg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W, dims8, strides8, { 32, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
                p.mq8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * n * 4 * W, dims, strides, { 32, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_64B);
              }
              oddQueries<true>(p, qt1);
              continue;
            }
            if (rb && n <= 512) {
              // odd query-tile counts (e.g. 261 -> qt=5): 1Q RB eliminates the 20% padded tile (SPLIT_TAIL balances SMs)
              const int g1 = std::min(heads * rg4, sms / qt1);
              if ((qt1 & 1) && qt1 >= 3 && g1 >= heads && heads * rg4 >= g1) {
                resident8<4, 3, OT, 32, false, false>(p, n, sms, (unsigned)(g1 * qt1));
                continue;
              }
              if (nc <= sms && rg2 >= 1) {
                resident8<4, 4, OT, 32, true, false>(p, n, sms, (unsigned)std::min((long long)nc * rg2, (long long)sms));
                continue;
              }
            }
            // (THE BIAS RESIDENT PAST 512 TOKENS. The streamed form delivers two 8 KB bias tiles with every 12 KB of keys and
            // values - at 1,044 tokens 9 GB of bias a call against 7 GB of keys and values, and the call (1.26 ms) is what
            // 16 GB cost through 132 TMA ports. A (head, query tile)'s bias is the same for every row: four rows x one
            // query tile a block with two stages leaves 147 KB, 18 key tiles = 1,152 tokens. AF3_FL_RBL=0 for the streamed)
            static const bool rbLong = !(getenv("AF3_FL_RBL") && !atoi(getenv("AF3_FL_RBL")));
            // Pair the twelve query tiles once there are enough rows to fill the grid.
            const bool stream12 = sms == 114 && heads == 4 && qt1 == 12 && n > 720 && r >= 96;
            if (rb && rbLong && n > 512 && n <= 13 * BK && !stream12) {
              if (sms == 114 && heads == 4 && r == (size_t)n && qt1 == 10) {
                tenTileGrid<true>(p, sms);
                continue;
              }
              // Split by (query, head) across all 114 SMs. With 13
              // query tiles the old grid leaves ten SMs idle. Keep
              // the small row chunks on the original schedule.
              if (sms == 114 && heads == 4 && qt1 == 13 && r >= 96) {
                balancedQueries(p, sms);
                continue;
              }
              const int g1 = std::min(heads * rg4, sms / qt1);
              if (g1 >= heads && heads * rg4 >= g1) {
                using LL = RBLay<4, 3, 32, true, false, true, true, false, 13>;
                static_assert(LL::BYTES <= 232448, "flash90 RB long smem");
                auto launch = [&](auto shortKeys, auto joinLong) {
                  constexpr bool tail = decltype(shortKeys)::value;
                  auto kernel = flash90K<4, 3, OT, 1, 32, true, false, true, true, true, false, tail, 13, false, decltype(joinLong)::value>;
                  static LF_TLS bool ready = false;
                  if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LL::BYTES)); ready = true; }
                  kernel<<<(unsigned)(g1 * qt1), LL::THREADS, LL::BYTES, STREAM>>>(p);
                };
                if (sms == 114 && (n - 1) % BK < 16) launch(std::true_type{}, std::false_type{});
                else if (sms == 114) launch(std::false_type{}, std::true_type{});
                else launch(std::false_type{}, std::false_type{});
                continue;
              }
            }
            if (longStream && n % (2 * BK) == 0) {
              // Two query tiles per K/V row, no padding or unrolling.
              p.items = qtp * rg2 * heads;
              streamPair<true, 0, BK>(p, sms);
              continue;
            }
            if (longStream || stream12 || (sms == 114 && heads == 4 && n > 13 * BK && n <= 1400)) {
              const int last = (n - 1) % BK + 1;
              // The 19-tile case shares the four-row tail with the half stream.
              if (!longStream && (stream12 || qt1 % 2 == 0 || qt1 == 19)) {
                p.items = qtp * rg2 * heads;
                if (stream12) streamPairGrid<true, 12>(p, sms);
                else if (qt1 == 14) streamPairGrid<true, 14>(p, sms);
                else if (qt1 == 16) streamPairGrid<true, 16>(p, sms);
                else if (qt1 == 18) streamPairGrid<true, 18>(p, sms);
                else if (qt1 == 19) streamPairGrid<true, 19>(p, sms);
                else if (qt1 == 20) streamPairGrid<true, 20>(p, sms);
                else streamPairGrid<true, 22>(p, sms);
                continue;
              }
              auto stream = [&](auto prefix) {
                constexpr int full = decltype(prefix)::value;
                if (last <= 16) streamRows8<false, 16, full>(p, sms);
                else if (last <= 32) streamRows8<false, 32, full>(p, sms);
                else if (last <= 48) streamRows8<false, 48, full>(p, sms);
                else streamRows8<false, BK, full>(p, sms);
              };
              if (qt1 == 17) stream(std::integral_constant<int, 16>{});
              else if (qt1 == 21) stream(std::integral_constant<int, 20>{});
              else stream(std::integral_constant<int, 0>{});
              continue;
            }
            // n > 512 (or AF3_FL_RB=0): 2 rows x 2 qt, 4 stages (tightened K8 slot + 0 dead gate regs)
            p.items = qtp * rg2 * heads;
            using LS = RBLay<4, 4, 32, true, true, true, false>;
            static LF_TLS bool attrQ8S = false;
            if (!attrQ8S) { CK(cudaFuncSetAttribute((flash90K<4, 4, OT, 1, 32, true, true, true, false, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LS::BYTES)); attrQ8S = true; }
            flash90K<4, 4, OT, 1, 32, true, true, true, false, false><<<(unsigned)std::min(p.items, sms), LS::THREADS, LS::BYTES, STREAM>>>(p);
            continue;
          }
          // K8 with f16 queries (AF2, or AF3_Q8=0): RB 4-stage to 512 tokens at even query-tile counts, else 2 rows x 2 qt 4-stage
          if (rb && n <= 512 && nc <= sms && rg2 >= 1 && (qt1 & 1) == 0) {
            using LA = RBLay<4, 4, 32, true, true, false, true>;
            static LF_TLS bool attrRBA = false;
            if (!attrRBA) { CK(cudaFuncSetAttribute((flash90K<4, 4, OT, 1, 32, true, true, false, true, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LA::BYTES)); attrRBA = true; }
            flash90K<4, 4, OT, 1, 32, true, true, false, true, false><<<(unsigned)std::min((long long)nc * rg2, (long long)sms), LA::THREADS, LA::BYTES, STREAM>>>(p);
            continue;
          }
          p.items = qtp * rg2 * heads;
          using LA4 = RBLay<4, 4, 32, true, true, false, false>;
          static LF_TLS bool attr8S = false;
          if (!attr8S) { CK(cudaFuncSetAttribute((flash90K<4, 4, OT, 1, 32, true, true, false, false, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LA4::BYTES)); attr8S = true; }
          flash90K<4, 4, OT, 1, 32, true, true, false, false, false><<<(unsigned)std::min(p.items, sms), LA4::THREADS, LA4::BYTES, STREAM>>>(p);
          continue;
        }
      }
      // Gated Q8/K8/G8 D=32 models (Protenix-2 / IntelliFold-2 / OpenDDE / Mol-1 from gin256K<8, true>, both half and bf16 out)
      if (!p.noGate && GATE_OUT.k8 && GATE_OUT.q8) {
        if (qBias || fabsf(scale * LOG2E - GATE_OUT.qs) > 1e-6f * GATE_OUT.qs) { fprintf(stderr, "flash90: gated e4m3 queries written for another scale or under a query bias\n"); lfExit(1); }
        GATE_OUT.att = true;
        const std::array<uint64_t, 3> dims8 = { (uint64_t)8 * W, (uint64_t)n, r };
        const std::array<uint64_t, 2> strides8 = { (uint64_t)8 * W, (uint64_t)n * 8 * W };
        p.mk8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W, dims8, strides8, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
        p.mq8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W, dims8, strides8, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
        if (rb && n <= 512) {
          const int g1 = std::min(heads * rg4, sms / qt1);
          if ((qt1 & 1) && qt1 >= 3 && g1 >= heads && heads * rg4 >= g1) {
            resident8<4, 4, OT, 32, false, true>(p, n, sms, (unsigned)(g1 * qt1));
            continue;
          }
          if (nc <= sms && rg2 >= 1) {
            resident8<4, 4, OT, 32, true, true>(p, n, sms, (unsigned)std::min((long long)nc * rg2, (long long)sms));
            continue;
          }
        }
        p.items = qtp * rg2 * heads;
        using LGS = RBLay<4, 4, 32, true, true, true, false, true>;
        static LF_TLS bool attrGS = false;
        if (!attrGS) { CK(cudaFuncSetAttribute((flash90K<4, 4, OT, 1, 32, true, true, true, false, false, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LGS::BYTES)); attrGS = true; }
        flash90K<4, 4, OT, 1, 32, true, true, true, false, false, true><<<(unsigned)std::min(p.items, sms), LGS::THREADS, LGS::BYTES, STREAM>>>(p);
        continue;
      }
      // Gated f16 D=32 models (OpenDDE / Mol-1 / etc., both half and bf16 out): resident bias to 512 tokens at EVEN query-tile counts (GH200 f2d33b1)
      if (rb && n <= 512 && nc <= sms && rg2 >= 1 && (qt1 & 1) == 0) {
        using LP = RBLay<4, 3, 32, false, true, false, true>;
        static LF_TLS bool attrRBP = false;
        if (!attrRBP) { CK(cudaFuncSetAttribute((flash90K<4, 3, OT, 1, 32, false, true, false, true, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LP::BYTES)); attrRBP = true; }
        flash90K<4, 3, OT, 1, 32, false, true, false, true, false><<<(unsigned)std::min((long long)nc * rg2, (long long)sms), LP::THREADS, LP::BYTES, STREAM>>>(p);
        continue;
      }
    }
    if constexpr (D == 64 && R == 2 && NST == 3 && MB == 1) {
      static const bool rb = !(getenv("AF3_FL_RB") && !atoi(getenv("AF3_FL_RB")));
      const int qt1 = (n + BQ - 1) / BQ, rg2 = (int)((r + 1) / 2);
      if (!p.noGate && GATE_OUT.k8 && GATE_OUT.q8) {
        if (qBias || fabsf(scale * LOG2E - GATE_OUT.qs) > 1e-6f * GATE_OUT.qs) { fprintf(stderr, "flash90: gated D=64 e4m3 queries written for another scale or under a query bias\n"); lfExit(1); }
        GATE_OUT.att = true;
        const std::array<uint64_t, 3> dims8 = { (uint64_t)8 * W, (uint64_t)n, r };
        const std::array<uint64_t, 2> strides8 = { (uint64_t)8 * W, (uint64_t)n * 8 * W };
        p.mk8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W, dims8, strides8, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_64B);
        p.mq8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W, dims8, strides8, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
        if (rb && n <= 512) {
          const int g1 = std::min(heads * rg2, sms / qt1);
          if (g1 >= heads && heads * rg2 >= g1) {
            resident8<2, 4, OT, 64, false, true>(p, n, sms, (unsigned)(g1 * qt1));
            continue;
          }
        }
        using L64S = RBLay<2, 4, 64, true, false, true, false, true>;
        static LF_TLS bool attr64S = false;
        if (!attr64S) { CK(cudaFuncSetAttribute((flash90K<2, 4, OT, 1, 64, true, false, true, false, false, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L64S::BYTES)); attr64S = true; }
        flash90K<2, 4, OT, 1, 64, true, false, true, false, false, true><<<(unsigned)std::min(p.items, sms), L64S::THREADS, L64S::BYTES, STREAM>>>(p);
        continue;
      }
    }
    if constexpr (D == 64 && R == 2 && NST == 3 && MB == 1 && std::is_same_v<OT, __nv_bfloat16>) {
      static const bool grouped = !(getenv("AF3_FL_GROUP64") && !atoi(getenv("AF3_FL_GROUP64")));
      if (grouped && sms == 114 && r >= 96 && n >= 193 && heads == 4) {
        const int qt = (n + BQ - 1) / BQ;
        // A triple shares K/V but rounds up to three query tiles. Keep the
        // two-row schedule when the unused queries cost more than the loads.
        const bool triple = qt >= 6 && (qt % 3 != 1 || qt >= 12);
        auto launch = [&](auto groupedQueries, auto tail) {
          constexpr bool share = decltype(groupedQueries)::value;
          constexpr int groups = share ? 3 : 2;
          using Layout = RBLay<groups, 3, 64, false, share, false, false>;
          static_assert(Layout::BYTES <= 232448, "flash90 grouped FP16 shared memory");
          auto kernel = flash90K<groups, 3, OT, 1, 64, false, share, false, false, false, false, decltype(tail)::value, 8, true>;
          static LF_TLS bool ready = false;
          if (!ready) {
            CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
            ready = true;
          }
          if constexpr (share) p.items = ((qt + 2) / 3) * p.rows * heads;
          kernel<<<(unsigned)std::min(p.items, sms), Layout::THREADS, Layout::BYTES, STREAM>>>(p);
        };
        auto run = [&](auto mode) {
          if ((n - 1) % BK < 16) launch(mode, std::true_type{});
          else launch(mode, std::false_type{});
        };
        if (triple) run(std::true_type{});
        else run(std::false_type{});
        continue;
      }
    }
    if constexpr ((D == 32 || D == 64) && R * D == 128 && NST == 3 && MB == 1) {
      // The even D32 query counts through 512 already use the two-query
      // schedule above. For odd counts, pin one query tile's bias across
      // rows. A single query buffer leaves room for ten 8 KiB bias tiles.
      // Partial row chunks can leave too few reuses to cover the preload.
      // D64 shares less bias per load, so only shorten its final product.
      constexpr bool resident = D == 32;
      constexpr int capacity = 10;
      static const bool rb = !(getenv("AF3_FL_RB") && !atoi(getenv("AF3_FL_RB")));
      const int qt = (n + BK - 1) / BK;
      const int groups = std::min(heads * (int)((r + R - 1) / R), sms / qt);
      const bool shortKeys = (n - 1) % BK < 16;
      if (sms == 114 && r == (size_t)n && n >= 193 && qt <= capacity &&
          (resident ? (rb && groups >= heads) : shortKeys)) {
        auto launch = [&](auto tail) {
          using Layout = RBLay<R, NST, D, false, false, false, resident, false, capacity>;
          static_assert(Layout::BYTES <= 232448, "flash90 FP16 shared memory");
          auto kernel = flash90K<R, NST, OT, MB, D, false, false, false, resident, resident, false, decltype(tail)::value, capacity>;
          static LF_TLS bool ready = false;
          if (!ready) {
            CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
            ready = true;
          }
          const int blocks = resident ? groups * qt : std::min(p.items, sms);
          kernel<<<(unsigned)blocks, Layout::THREADS, Layout::BYTES, STREAM>>>(p);
        };
        if (shortKeys) launch(std::true_type{});
        else if constexpr (resident) launch(std::false_type{});
        continue;
      }
    }
    flash90K<R, NST, OT, MB, D><<<(unsigned)std::min(p.items, sms * MB), L::THREADS, L::BYTES, STREAM>>>(p);
  }
}
// the shipped form: four rows a block, a ring of three, one block an SM - on a GH200, against flashGrid2R's 64-key form (ms a call,
// rows = tokens; 2,048 at 512 rows; test_flash90): 256 0.070 / 0.083, 384 0.179 / 0.205, 512 0.351 / 0.419, 768 0.983 / 1.202,
// 1,024 2.139 / 2.622, 2,048 3.840 / 5.247 - the outputs identical to the bit. (One to three rows a block and two to four blocks
// an SM were level or behind at every length: 512 0.367-0.391, 1,024 2.33-2.49; a ring of two at four rows 0.391 / 2.40.)
template <class OT, int D = 32>
void run(const half* qkvg, const half* bias, int stride, OT* out, int n, int heads, size_t rows, float scale, const float* qBias,
         size_t ors, size_t ops) {
  // (64-wide heads - chai-1's: an 8 KB K or V tile, two rows a block)
  if constexpr (D == 64) runR<2, 3, OT, 1, D>(qkvg, bias, stride, out, n, heads, rows, scale, qBias, ors, ops);
  else runR<4, 3, OT, 1, D>(qkvg, bias, stride, out, n, heads, rows, scale, qBias, ors, ops);
}

// Gated Q8/K8/G8 direct e4m3 output (for fp8GemmTN output projection on PAIR16 wide/256-channel models).
template <int D>
void runGated8(const half* qkvg, const half* bias, int stride, uint8_t* out, int n, int heads, size_t rows, float scale,
               size_t ors, size_t ops, float outSc) {
  static_assert(D == 32 || D == 64, "runGated8 expects D=32 or D=64");
  if (stride % 8) { fprintf(stderr, "flash90: bias stride %d not a multiple of 8\n", stride); lfExit(1); }
  if (!GATE_OUT.k8 || !GATE_OUT.q8 || fabsf(scale * LOG2E - GATE_OUT.qs) > 1e-6f * GATE_OUT.qs) {
    fprintf(stderr, "flash90: runGated8 requires gated Q8/K8/G8 from gin256/ginw90\n"); lfExit(1);
  }
  GATE_OUT.att = true;
  const size_t W = (size_t)heads * D;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  static const bool rb = !(getenv("AF3_FL_RB") && !atoi(getenv("AF3_FL_RB")));
  constexpr int R = D == 64 ? 2 : 4;
  const size_t per = (size_t)1 << 20;
  for (size_t at = 0; at < rows; at += per) {
    const size_t r = std::min(per, rows - at);
    Params p{};
    p.hardwareExp = tc5a::hardwareExp;
    const std::array<uint64_t, 3> dims = { (uint64_t)4 * W, (uint64_t)n, r };
    const std::array<uint64_t, 2> strides = { (uint64_t)4 * W * 2, (uint64_t)n * 4 * W * 2 };
    p.mq = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * n * 4 * W, dims, strides, { (uint32_t)D, 64, 1 }, D == 64 ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B);
    p.mb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                      { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    const std::array<uint64_t, 3> dims8 = { (uint64_t)8 * W, (uint64_t)n, r };
    const std::array<uint64_t, 2> strides8 = { (uint64_t)8 * W, (uint64_t)n * 8 * W };
    p.mk8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W, dims8, strides8, { (uint32_t)D, 64, 1 }, D == 64 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_32B);
    p.mq8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W, dims8, strides8, { (uint32_t)D, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
    p.out = out + at * ors; p.qBias = nullptr; p.outRowStride = ors; p.outPosStride = ops;
    p.n = n; p.heads = heads; p.rows = (int)r; p.scale = scale; p.outSc = outSc; p.noGate = false;
    p.items = (int)(((size_t)n + BQ - 1) / BQ * ((r + R - 1) / R) * heads);
    const int qt1 = (n + BQ - 1) / BQ, qtp = (qt1 + 1) / 2, nc = heads * qtp;
    const int rg2 = (int)((r + 1) / 2), rg4 = (int)((r + 3) / 4);
    const bool useShort = sms == 114 && n >= 128 && (n - 1) % BK < 16;
    if constexpr (D == 32) {
      if (rb && n <= 512) {
        auto residentG8 = [&](auto paired, unsigned blocks) {
          constexpr bool two = decltype(paired)::value;
          using Layout = RBLay<4, 4, 32, true, two, true, true, true>;
          auto launch = [&](auto shortKeys) {
            constexpr bool tail = decltype(shortKeys)::value;
            auto kernel = flash90K<4, 4, uint8_t, 1, 32, true, two, true, true, !two, true, tail>;
            static LF_TLS bool ready = false;
            if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES)); ready = true; }
            kernel<<<blocks, Layout::THREADS, Layout::BYTES, STREAM>>>(p);
          };
          if (useShort) launch(std::true_type{}); else launch(std::false_type{});
        };
        const int g1 = std::min(heads * rg4, sms / qt1);
        if ((qt1 & 1) && qt1 >= 3 && g1 >= heads && heads * rg4 >= g1) {
          residentG8(std::false_type{}, (unsigned)(g1 * qt1));
          continue;
        }
        if (nc <= sms && rg2 >= 1) {
          residentG8(std::true_type{}, (unsigned)std::min((long long)nc * rg2, (long long)sms));
          continue;
        }
      }
      // (the bias resident past 512 tokens, as the ungated form's: four rows x one query tile, three stages, 13 key tiles)
      static const bool rbLongG = !(getenv("AF3_FL_RBL") && !atoi(getenv("AF3_FL_RBL")));
      if (rb && rbLongG && n > 512 && n <= 13 * BK) {
        const int g1 = std::min(heads * rg4, sms / qt1);
        if (g1 >= heads && heads * rg4 >= g1) {
          using LL = RBLay<4, 3, 32, true, false, true, true, true, 13>;
          static_assert(LL::BYTES <= 232448, "flash90 RB long gated smem");
          auto launch = [&](auto shortKeys) {
            constexpr bool tail = decltype(shortKeys)::value;
            auto kernel = flash90K<4, 3, uint8_t, 1, 32, true, false, true, true, true, true, tail, 13>;
            static LF_TLS bool ready = false;
            if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LL::BYTES)); ready = true; }
            kernel<<<(unsigned)(g1 * qt1), LL::THREADS, LL::BYTES, STREAM>>>(p);
          };
          if (useShort) launch(std::true_type{}); else launch(std::false_type{});
          continue;
        }
      }
      if (sms == 114 && heads == 12 && n > 13 * BK && n <= 1400 && (n - 1) % BK / 16 == 1) {
        streamRows8<true, 32>(p, sms);
        continue;
      }
      p.items = qtp * rg2 * heads;
      using LGS = RBLay<4, 4, 32, true, true, true, false, true>;
      auto launchS = [&](auto shortKeys) {
        constexpr bool tail = decltype(shortKeys)::value;
        auto kernel = flash90K<4, 4, uint8_t, 1, 32, true, true, true, false, false, true, tail>;
        static LF_TLS bool ready = false;
        if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LGS::BYTES)); ready = true; }
        kernel<<<(unsigned)std::min(p.items, sms), LGS::THREADS, LGS::BYTES, STREAM>>>(p);
      };
      if (useShort) launchS(std::true_type{}); else launchS(std::false_type{});
    } else {
      // Three adjacent query tiles share one row's K/V. Issue the heads
      // together so neighboring bytes of the QKVG buffer stay hot in L2.
      // Seven tiles would leave two of nine consumers idle.
      static const bool grouped = !(getenv("AF3_FL_GROUP64") && !atoi(getenv("AF3_FL_GROUP64")));
      if (grouped && sms == 114 && heads == 4 && r >= 96 && qt1 >= 5 && qt1 != 7) {
        using Layout = RBLay<3, 4, 64, true, true, true, false, true>;
        static_assert(Layout::BYTES <= 232448, "flash90 grouped gated shared memory");
        p.items = ((qt1 + 2) / 3) * p.rows * heads;
        auto launch = [&](auto shortKeys) {
          auto kernel = flash90K<3, 4, uint8_t, 1, 64, true, true, true, false, false, true, decltype(shortKeys)::value, 8, true>;
          static LF_TLS bool ready = false;
          if (!ready) {
            CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
            ready = true;
          }
          kernel<<<(unsigned)std::min(p.items, sms), Layout::THREADS, Layout::BYTES, STREAM>>>(p);
        };
        if (useShort) launch(std::true_type{}); else launch(std::false_type{});
        continue;
      }
      if (rb && n <= 512) {
        const int g1 = std::min(heads * rg2, sms / qt1);
        if (g1 >= heads && heads * rg2 >= g1) {
          using L64R = RBLay<2, 4, 64, true, false, true, true, true>;
          auto launch = [&](auto shortKeys) {
            constexpr bool tail = decltype(shortKeys)::value;
            auto kernel = flash90K<2, 4, uint8_t, 1, 64, true, false, true, true, true, true, tail>;
            static LF_TLS bool ready = false;
            if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L64R::BYTES)); ready = true; }
            kernel<<<(unsigned)(g1 * qt1), L64R::THREADS, L64R::BYTES, STREAM>>>(p);
          };
          if (useShort) launch(std::true_type{}); else launch(std::false_type{});
          continue;
        }
      }
      // (the same past 512 tokens for the 64-wide heads, two rows x one query tile, was SLOWER: Chai-1's trunk +1.9% at 522
      // tokens, IntelliFold-2's +1.3% - half the warps a block for the same bias)
      using L64S = RBLay<2, 4, 64, true, false, true, false, true>;
      auto launchS = [&](auto shortKeys) {
        constexpr bool tail = decltype(shortKeys)::value;
        auto kernel = flash90K<2, 4, uint8_t, 1, 64, true, false, true, false, false, true, tail>;
        static LF_TLS bool ready = false;
        if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L64S::BYTES)); ready = true; }
        kernel<<<(unsigned)std::min(p.items, sms), L64S::THREADS, L64S::BYTES, STREAM>>>(p);
      };
      if (useShort) launchS(std::true_type{}); else launchS(std::false_type{});
    }
  }
}
}  // namespace fl90
