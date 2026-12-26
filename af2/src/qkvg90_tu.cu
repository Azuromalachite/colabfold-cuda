// qkvg90WResK: four fixed N groups, one resident [256,256] W slice per
// persistent CTA, one TMA producer WG and two 64-row consumer WGs.
// No LayerNorm, allocation, quantization, or weight transpose in the hot kernel.
#include "qkvg90.h"
#include <cuda.h>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <utility>

namespace qkvg90 {
#if LF_AF2_QKVG90
namespace {
constexpr int K = 256, N = 1024, BN = 256, BM = 128, NTHR = 384;
constexpr int X_SLOT = 32768, B_BYTES = BN * sizeof(float), BAR_BYTES = 128;
template <bool FP8> struct Layout {
  static constexpr int E = FP8 ? 1 : 2;
  static constexpr int SLAB_K = 128 / E;   // one 128B swizzled row
  static constexpr int W_BYTES = K * BN * E;
  static constexpr int O_X = W_BYTES;
  static constexpr int O_B = O_X + 2 * X_SLOT;
  static constexpr int O_BAR = O_B + B_BYTES;
  static constexpr int SMEM = O_BAR + BAR_BYTES;
  // FP16: two K=128 stages per BM=128 tile, each 32 KiB. FP8: one
  // full K=256 tile per 32 KiB stage. Both use two independently owned slots.
  static constexpr int STAGES = FP8 ? 1 : 2;
};
static_assert(Layout<false>::SMEM == 197760 && Layout<true>::SMEM == 132224, "SMEM accounting");
static_assert(Layout<false>::SMEM <= 232448, "Hopper opt-in shared memory");
static_assert(Layout<false>::O_X % 1024 == 0 && Layout<true>::O_X % 1024 == 0, "swizzle alignment");
static_assert(Layout<false>::O_BAR % 8 == 0 && Layout<true>::O_BAR % 8 == 0, "mbarrier alignment");
static_assert(5 * sizeof(uint64_t) <= BAR_BYTES, "one W + two full + two empty barriers");
static_assert(128 * 40 + 256 * 232 <= 65536, "warpgroup register budget");

struct Params {
  CUtensorMap mx, mw;
  const half* bias;
  half* y;
  int rows, tiles, ctasPerGrp;
  float alpha;
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900 && defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define Q90_DEVI __device__ __forceinline__
Q90_DEVI uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
Q90_DEVI void barInit(uint64_t* b, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(b)), "r"(count) : "memory");
}
Q90_DEVI void barExpect(uint64_t* b, uint32_t bytes) {
  asm volatile("{ .reg .b64 st; mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1; }\n"
               :: "r"(su(b)), "r"(bytes) : "memory");
}
Q90_DEVI void barArrive(uint64_t* b) {
  asm volatile("{ .reg .b64 st; mbarrier.arrive.shared::cta.b64 st, [%0]; }\n" :: "r"(su(b)) : "memory");
}
Q90_DEVI void barWait(uint64_t* b, uint32_t phase) {
  uint32_t done;
  do {
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n"
                 : "=r"(done) : "r"(su(b)), "r"(phase) : "memory");
  } while (!done);
}
Q90_DEVI void tma3(uint32_t dst, const CUtensorMap* map, uint64_t* bar, int k, int row) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes "
               "[%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(dst), "l"(map), "r"(su(bar)), "r"(k), "r"(row), "r"(0) : "memory");
}
Q90_DEVI uint64_t desc(uint32_t addr) {
  // K-major SWIZZLE_128B: LBO=16B, SBO=8*128B, base offset=0.
  return ((uint64_t)(addr >> 4) & 0x3fffu) | ((uint64_t)1 << 16) |
         ((uint64_t)64 << 32) | ((uint64_t)1 << 62);
}
template <int R> Q90_DEVI void regsInc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(R)); }
template <int R> Q90_DEVI void regsDec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(R)); }
Q90_DEVI void fenceAcc(float (&acc)[128]) {
#pragma unroll
  for (int i = 0; i < 128; ++i) asm volatile("" : "+f"(acc[i]) :: "memory");
}
Q90_DEVI uint32_t pack(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %2, %1;\n" : "=r"(r) : "f"(lo), "f"(hi));
  return r;
}

// Keep the descriptors' constant offsets in the asm chain (as in outln90),
// with no C++ accumulator initialization or accesses between WGMMA issues.
#define Q90_REGS \
  "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15," \
  "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31," \
  "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47," \
  "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63," \
  "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79," \
  "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95," \
  "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111," \
  "%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}"
#define Q90_OUTPUTS(R) \
  R(d[0]), R(d[1]), R(d[2]), R(d[3]), R(d[4]), R(d[5]), R(d[6]), R(d[7]), \
  R(d[8]), R(d[9]), R(d[10]), R(d[11]), R(d[12]), R(d[13]), R(d[14]), R(d[15]), \
  R(d[16]), R(d[17]), R(d[18]), R(d[19]), R(d[20]), R(d[21]), R(d[22]), R(d[23]), \
  R(d[24]), R(d[25]), R(d[26]), R(d[27]), R(d[28]), R(d[29]), R(d[30]), R(d[31]), \
  R(d[32]), R(d[33]), R(d[34]), R(d[35]), R(d[36]), R(d[37]), R(d[38]), R(d[39]), \
  R(d[40]), R(d[41]), R(d[42]), R(d[43]), R(d[44]), R(d[45]), R(d[46]), R(d[47]), \
  R(d[48]), R(d[49]), R(d[50]), R(d[51]), R(d[52]), R(d[53]), R(d[54]), R(d[55]), \
  R(d[56]), R(d[57]), R(d[58]), R(d[59]), R(d[60]), R(d[61]), R(d[62]), R(d[63]), \
  R(d[64]), R(d[65]), R(d[66]), R(d[67]), R(d[68]), R(d[69]), R(d[70]), R(d[71]), \
  R(d[72]), R(d[73]), R(d[74]), R(d[75]), R(d[76]), R(d[77]), R(d[78]), R(d[79]), \
  R(d[80]), R(d[81]), R(d[82]), R(d[83]), R(d[84]), R(d[85]), R(d[86]), R(d[87]), \
  R(d[88]), R(d[89]), R(d[90]), R(d[91]), R(d[92]), R(d[93]), R(d[94]), R(d[95]), \
  R(d[96]), R(d[97]), R(d[98]), R(d[99]), R(d[100]), R(d[101]), R(d[102]), R(d[103]), \
  R(d[104]), R(d[105]), R(d[106]), R(d[107]), R(d[108]), R(d[109]), R(d[110]), R(d[111]), \
  R(d[112]), R(d[113]), R(d[114]), R(d[115]), R(d[116]), R(d[117]), R(d[118]), R(d[119]), \
  R(d[120]), R(d[121]), R(d[122]), R(d[123]), R(d[124]), R(d[125]), R(d[126]), R(d[127])

#define Q90_MMA(OP, SCALES, R) \
  asm volatile("{\n.reg .b32 la, lb;\n.reg .b64 da, db;\n" \
               "add.u32 la, %128, %132;\nadd.u32 lb, %130, %133;\n" \
               "mov.b64 da, {la, %129};\nmov.b64 db, {lb, %131};\n" \
               OP " " Q90_REGS ", da, db, " SCALES ";\n}\n" \
               : Q90_OUTPUTS(R) \
               : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4))

template <bool FP8, int OFFA, int OFFB, int SD>
Q90_DEVI void mma256(float (&d)[128], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (FP8) {
    if constexpr (SD == 0)
      Q90_MMA("wgmma.mma_async.sync.aligned.m64n256k32.f32.e4m3.e4m3", "0, 1, 1", "=f");
    else
      Q90_MMA("wgmma.mma_async.sync.aligned.m64n256k32.f32.e4m3.e4m3", "1, 1, 1", "+f");
  } else {
    if constexpr (SD == 0)
      Q90_MMA("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16", "0, 1, 1, 0, 0", "=f");
    else
      Q90_MMA("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16", "1, 1, 1, 0, 0", "+f");
  }
}
#undef Q90_MMA
#undef Q90_OUTPUTS
#undef Q90_REGS

template <bool FP8, int STAGE, int... I>
Q90_DEVI void chain(float (&acc)[128], uint64_t a, uint64_t b, std::integer_sequence<int, I...>) {
  // Every stage: two X slabs of 16 KiB, two resident W slabs of 32 KiB.
  // FP16 STAGE=1 advances W by 64 KiB but uses the other 32 KiB X slot.
  (mma256<FP8, (I / 4) * 16384 + (I % 4) * 32,
          STAGE * 65536 + (I / 4) * 32768 + (I % 4) * 32,
          STAGE == 0 && I == 0 ? 0 : 1>(acc, (uint32_t)a, (uint32_t)(a >> 32),
                                      (uint32_t)b, (uint32_t)(b >> 32)), ...);
}

template <bool FP8, int STAGE>
Q90_DEVI void consume(float (&acc)[128], uint32_t sx, uint64_t dw, uint64_t* full,
                     uint64_t* empty, int slot, int phase, int cw, int tid) {
  barWait(full + slot, phase);
  const uint64_t dx = desc(sx + slot * X_SLOT + cw * 8192);
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
  chain<FP8, STAGE>(acc, dx, dw, std::make_integer_sequence<int, 8>{});
  asm volatile("wgmma.commit_group.sync.aligned;\nwgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  fenceAcc(acc);
  // A slot cannot be reused until both consumer WGs have retired its reads.
  asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(cw + 1) : "memory");
  if ((tid & 127) == 0) barArrive(empty + slot);
}
#undef Q90_DEVI
#endif

__global__ void transposeWeightK(const half* __restrict__ w, half* __restrict__ wk) {
  __shared__ half tile[32][33];
  const int k0 = blockIdx.y * 32, n0 = blockIdx.x * 32;
#pragma unroll
  for (int y = threadIdx.y; y < 32; y += 8)
    tile[y][threadIdx.x] = w[(k0 + y) * N + n0 + threadIdx.x];
  __syncthreads();
#pragma unroll
  for (int y = threadIdx.y; y < 32; y += 8)
    wk[(n0 + y) * K + k0 + threadIdx.x] = tile[threadIdx.x][y];
}

template <bool FP8>
__global__ void __launch_bounds__(384, 1) qkvg90WResK(const __grid_constant__ Params p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900 && defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using L = Layout<FP8>;
  extern __shared__ __align__(1024) uint8_t smem[];
  float* sb = reinterpret_cast<float*>(smem + L::O_B);
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + L::O_BAR);
  uint64_t *wReady = bars, *full = bars + 1, *empty = bars + 3;
  const int tid = threadIdx.x;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int colGrp = blockIdx.x % 4, cta = blockIdx.x / 4, n0 = colGrp * BN;
  const int iters = (p.tiles - cta + p.ctasPerGrp - 1) / p.ctasPerGrp;

  if (tid < BN) sb[tid] = p.bias ? __half2float(p.bias[n0 + tid]) : 0.f;
  if (tid == 0) {
    barInit(wReady, 1);
#pragma unroll
    for (int s = 0; s < 2; ++s) { barInit(full + s, 1); barInit(empty + s, 2); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    asm volatile("prefetch.tensormap [%0];\nprefetch.tensormap [%1];\n" :: "l"(&p.mx), "l"(&p.mw) : "memory");
    // The only W transfers in this CTA's lifetime: 4 FP16 or 2 FP8 slabs.
    barExpect(wReady, L::W_BYTES);
#pragma unroll
    for (int kc = 0; kc < K / L::SLAB_K; ++kc)
      tma3(su(smem) + kc * 32768, &p.mw, wReady, kc * L::SLAB_K, n0);
  }
  __syncthreads();

  if (wg == 0) {
    regsDec<40>();
    if (tid == 0) {
      for (int i = 0; i < iters * L::STAGES; ++i) {
        const int slot = i & 1, epoch = i >> 1;
        // Full and empty start in phase 0. The first two stages need no
        // empty wait; reuse waits for the preceding epoch's two arrivals.
        if (i >= 2) barWait(empty + slot, (epoch - 1) & 1);
        const int row0 = (cta + (i / L::STAGES) * p.ctasPerGrp) * BM;
        const int k0 = (i % L::STAGES) * 2 * L::SLAB_K;
        barExpect(full + slot, X_SLOT);
#pragma unroll
        for (int kc = 0; kc < 2; ++kc)
          tma3(su(smem + L::O_X) + slot * X_SLOT + kc * 16384,
               &p.mx, full + slot, k0 + kc * L::SLAB_K, row0);
      }
    }
    return;
  }

  regsInc<232>();
  const int cw = wg - 1, warp = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  const uint64_t dw = desc(su(smem));
  barWait(wReady, 0);
  for (int t = 0; t < iters; ++t) {
    float acc[128];
    consume<FP8, 0>(acc, su(smem + L::O_X), dw, full, empty,
                   FP8 ? t & 1 : 0, FP8 ? (t >> 1) & 1 : t & 1, cw, tid);
    if constexpr (!FP8)
      consume<false, 1>(acc, su(smem + L::O_X), dw, full, empty, 1, t & 1, cw, tid);
    const int rowBase = (cta + t * p.ctasPerGrp) * BM + cw * 64 + warp * 16 + g;
#pragma unroll
    for (int side = 0; side < 2; ++side) {
      const int row = rowBase + side * 8;
#pragma unroll
      for (int b = 0; b < 8; ++b) {
        uint32_t r[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int cc = b * 4 + j, col = cc * 8 + q * 2;
          const float lo = __fadd_rn(__fmul_rn(p.alpha, acc[4 * cc + 2 * side]), sb[col]);
          const float hi = __fadd_rn(__fmul_rn(p.alpha, acc[4 * cc + 2 * side + 1]), sb[col + 1]);
          r[j] = pack(lo, hi);
        }
        // Transpose four lanes' 4x half2 fragments into aligned uint4s.
        // Every lane stores eight adjacent columns; no output SMEM needed.
        uint32_t a = __shfl_xor_sync(0xffffffffu, (q & 1) ? r[0] : r[1], 1);
        uint32_t b1 = __shfl_xor_sync(0xffffffffu, (q & 1) ? r[2] : r[3], 1);
        if (q & 1) { r[0] = a; r[2] = b1; } else { r[1] = a; r[3] = b1; }
        a = __shfl_xor_sync(0xffffffffu, (q & 2) ? r[0] : r[2], 2);
        b1 = __shfl_xor_sync(0xffffffffu, (q & 2) ? r[1] : r[3], 2);
        if (q & 2) { r[0] = a; r[1] = b1; } else { r[2] = a; r[3] = b1; }
        if (row < p.rows)
          *reinterpret_cast<uint4*>(p.y + (size_t)row * N + n0 + b * 32 + q * 8) = make_uint4(r[0], r[1], r[2], r[3]);
      }
    }
  }
#endif
}

// Resolve the driver entry point through cudart, so this standalone TU does
// not introduce a new -lcuda link dependency into cf-af2.
struct DeviceState {
  decltype(&cuTensorMapEncodeTiled) encode = nullptr;
  int sms = 0;
  bool ready16 = false, ready8 = false;
};
template <bool FP8> bool enableKernel() {
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, qkvg90WResK<FP8>) != cudaSuccess) return false;
  // A TU built only for sm_80/sm_89 (or generic sm_90) has an empty guarded
  // body. Reject that stub even if its PTX is JITed on a Hopper device.
  if (a.binaryVersion != 90 || a.numRegs * NTHR < 128 * 40 + 256 * 232) return false;
  return cudaFuncSetAttribute(qkvg90WResK<FP8>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                              Layout<FP8>::SMEM) == cudaSuccess;
}
DeviceState* state(cudaStream_t stream) {
  static thread_local std::map<int, DeviceState> devices;
  int dev;
  if (cudaGetDevice(&dev) != cudaSuccess) return nullptr;
  auto it = devices.find(dev);
  if (it != devices.end()) return &it->second;
  cudaStreamCaptureStatus cs;
  if (cudaStreamIsCapturing(stream, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) return nullptr;
  int major = 0, minor = 0, sms = 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) return nullptr;
  DeviceState s;
  if (major == 9 && minor == 0 && sms >= 4) {
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult result;
    if (cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fn, cudaEnableDefault, &result) == cudaSuccess &&
        result == cudaDriverEntryPointSuccess && fn) {
      s.encode = reinterpret_cast<decltype(s.encode)>(fn);
      s.sms = sms;
      s.ready16 = enableKernel<false>();
      s.ready8 = enableKernel<true>();
    }
  }
  return &devices.emplace(dev, s).first->second;
}

bool shape(size_t rows, int in, int out) {
  // mTiles < 4 stays on the existing path. Bound coordinates to signed TMA int32.
  return in == K && out == N && rows > 3 * BM && rows <= (size_t)std::numeric_limits<int>::max();
}
bool makeMap(CUtensorMap* map, const void* ptr, size_t rows, int boxRows, bool fp8, const DeviceState& s) {
  const cuuint64_t e = fp8 ? 1 : 2;
  const cuuint64_t dims[3] = {K, (cuuint64_t)rows, 1};
  const cuuint64_t strides[2] = {K * e, rows * K * e};
  const cuuint32_t box[3] = {(cuuint32_t)(128 / e), (cuuint32_t)boxRows, 1};
  const cuuint32_t elementStrides[3] = {1, 1, 1};
  return s.encode(map, fp8 ? CU_TENSOR_MAP_DATA_TYPE_UINT8 : CU_TENSOR_MAP_DATA_TYPE_FLOAT16,
                  3, const_cast<void*>(ptr), dims, strides, box, elementStrides,
                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                  CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}
}  // namespace

bool available(size_t rows, int in, int out, bool fp8, cudaStream_t stream) {
  if (!shape(rows, in, out)) return false;
  const DeviceState* s = state(stream);
  return s && (fp8 ? s->ready8 : s->ready16);
}
void prepareWeight(const half* w, half* wk, cudaStream_t stream) {
  transposeWeightK<<<dim3(N / 32, K / 32), dim3(32, 8), 0, stream>>>(w, wk);
}
bool run(const void* x, const void* wk, const half* bias, half* y,
         size_t rows, int in, int out, bool fp8, float alpha, cudaStream_t stream) {
  if (!available(rows, in, out, fp8, stream) || !x || !wk || !y) return false;
  if (((uintptr_t)x | (uintptr_t)wk | (uintptr_t)y) & 15u) return false;
  const DeviceState& s = *state(stream);
  Params p{};
  // TMA zero-fills out-of-bounds input rows; stores independently check row < M.
  if (!makeMap(&p.mx, x, rows, BM, fp8, s) || !makeMap(&p.mw, wk, N, BN, fp8, s)) return false;
  p.bias = bias; p.y = y; p.rows = (int)rows; p.tiles = (int)((rows + BM - 1) / BM); p.alpha = alpha;
  p.ctasPerGrp = std::min(p.tiles, s.sms / 4);
  const unsigned grid = 4 * p.ctasPerGrp;
  if (fp8) qkvg90WResK<true><<<grid, NTHR, Layout<true>::SMEM, stream>>>(p);
  else qkvg90WResK<false><<<grid, NTHR, Layout<false>::SMEM, stream>>>(p);
  // The caller checks cudaGetLastError; an attempted launch is never silently
  // replaced with a second writer to Y after an asynchronous CUDA failure.
  return true;
}
#else
bool available(size_t, int, int, bool, cudaStream_t) { return false; }
void prepareWeight(const half*, half*, cudaStream_t) {}
bool run(const void*, const void*, const half*, half*, size_t, int, int, bool, float, cudaStream_t) { return false; }
#endif
}  // namespace qkvg90
