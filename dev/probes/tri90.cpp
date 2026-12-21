// CPU-only driver for tri90.py. The script inserts the production parameter
// structs in place of params.h, then caches this executable separately.
#include <cuda.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>
#include "params.h"

// Keep the CPU driver usable with compilers lacking _Float16.
static float readHalf(const void* ptr) {
  uint16_t bits;
  std::memcpy(&bits, ptr, sizeof(bits));
  const int e = (bits >> 10) & 31, m = bits & 1023;
  if (e == 31) return NAN;
  const float v = e ? std::ldexp(float(1024 + m), e - 25) : m * 0x1p-24f;
  return bits & 0x8000 ? -v : v;
}

static float readE4M3(unsigned char bits) {
  const int e = (bits >> 3) & 15, m = bits & 7;
  if (e == 15 && m == 7) return NAN;
  const float v = e ? std::ldexp(float(8 + m), e - 10) : m * 0x1p-9f;
  return bits & 0x80 ? -v : v;
}

static void check(CUresult rc, int line) {
  if (rc == CUDA_SUCCESS) return;
  const char* msg = nullptr;
  cuGetErrorString(rc, &msg);
  std::fprintf(stderr, "tri90.cpp line %d: %s\n", line, msg ? msg : "CUDA error");
  std::exit(1);
}
#define CK(x) check((x), __LINE__)
#define TRI90_DRIVER
#include "board_energy.cuh"

using Dims = std::array<cuuint64_t, 3>;
using Box = std::array<cuuint32_t, 3>;
static CUtensorMap tiled(CUdeviceptr data, CUtensorMapDataType type, Dims dims, Box box,
                         CUtensorMapSwizzle swizzle = CU_TENSOR_MAP_SWIZZLE_128B, bool promote = false, bool transpose = false, unsigned pitch = 0, unsigned planeRows = 0, bool noPromote = false) {
  CUtensorMap out;
  cuuint64_t bytes = type == CU_TENSOR_MAP_DATA_TYPE_UINT8 ? 1 : 2;
  const cuuint64_t ld = pitch ? pitch : dims[0];
  cuuint64_t strides[] = {ld * bytes, ld * (planeRows ? planeRows : dims[1]) * bytes};
  if (transpose) std::swap(strides[0], strides[1]);
  cuuint32_t steps[] = {1, 1, 1};
  CK(cuTensorMapEncodeTiled(&out, type, 3, reinterpret_cast<void*>(data), dims.data(), strides,
      box.data(), steps, CU_TENSOR_MAP_INTERLEAVE_NONE,
      swizzle,
#if defined(TOKEN_PROBE) || defined(FLASH_PROBE)
      noPromote ? CU_TENSOR_MAP_L2_PROMOTION_NONE : CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
#else
      promote ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B : CU_TENSOR_MAP_L2_PROMOTION_NONE,
#endif
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  return out;
}

// Finite, signed test data. Vary the low mantissa bits so LN sees nonzero variance.
static CUdeviceptr buffer(size_t bytes, unsigned short bits) {
  CUdeviceptr p;
  CK(cuMemAlloc(&p, bytes));
  if (!bits) {
    CK(cuMemsetD8(p, 0, bytes));
    return p;
  }
  std::vector<unsigned short> data(std::min<size_t>(bytes / 2, 1 << 20));
  unsigned state = 1529;
  for (auto& v : data) {
    state = state * 1664525u + 1013904223u;
    // A single exponent masks regrouped FP32 sums of BF16 channels.
    if (bits == 0x3f00 && std::getenv("TRI90_EXP_SPREAD")) {
      v = (bits - ((state >> 8) & 31) * 128) | ((state >> 16) & 0x807f);
      continue;
    }
    v = bits | ((state >> 16) & (bits == 0x2020 ? 0x8787 : 0x807f));
  }
  for (size_t i = 0; i < bytes; i += data.size() * 2)
    CK(cuMemcpyHtoD(p + i, data.data(), std::min(bytes - i, data.size() * 2)));
  return p;
}

#ifdef TRANS_PROBE
struct PackedOutput : ParamsT {
  CUtensorMap mxEdge, mpEdge;
  int body;
};
#endif

struct Kernel {
  CUmodule mod;
  CUfunction fn;
  int threads, smem, layout = 0, streamTail = 0;
  bool alternateMaps = false, alignedGrid = false, oddTail = false;
  std::vector<float> times;
  std::vector<double> millijoules;
  Kernel(const char* path, int size) {
    CK(cuModuleLoad(&mod, path));
    unsigned count;
    CK(cuModuleGetFunctionCount(&count, mod));
    if (count != 1) { std::fprintf(stderr, "Expected one kernel, found %u\n", count); std::exit(1); }
    CK(cuModuleEnumerateFunctions(&fn, 1, mod));
    CUdeviceptr cfg;
    size_t bytes;
    CK(cuModuleGetGlobal(&cfg, &bytes, mod, "config"));
    int values[8]{};
    if (bytes < 3 * sizeof(int) || bytes > sizeof(values) || bytes % sizeof(int)) std::exit(1);
    CK(cuMemcpyDtoH(values, cfg, bytes));
#ifdef TRANS_PROBE
    if (values[3]) size = sizeof(PackedOutput);
#endif
    if (values[2] != size) { std::fprintf(stderr, "Parameter size mismatch\n"); std::exit(1); }
    threads = values[0];
    smem = values[1];
    layout = values[3];
    alternateMaps = values[4];
    streamTail = values[5];
    alignedGrid = values[6];
    oddTail = values[7];
    CK(cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem));
  }
};

int main(int argc, char** argv) {
  const bool relative = argc == 6 && std::string(argv[5]) == "--relative";
  const bool compare = relative || (argc == 6 && std::string(argv[5]) == "--check");
  if (argc != 4 && argc != 5 && !compare) return 2;
  const std::string name = argv[1];
  const int n = std::atoi(argv[2]);
  const bool chai = name == "transition-chai";
  const bool wideTrans = chai || name == "transition-ef2";
  const bool gridOut = name == "grid-out";
  const bool gateTrans = name == "transition-gated";
  unsigned offset = 0, count = n;
  if (gateTrans) {
    if (const char* chunk = std::getenv("GOUT_CHUNK")) {
      char extra;
      if (std::sscanf(chunk, "%u,%u%c", &offset, &count, &extra) != 2 ||
          !count || offset >= unsigned(n) || count > unsigned(n) - offset) {
        std::fprintf(stderr, "GOUT_CHUNK needs start,count inside the pair grid\n");
        return 2;
      }
    }
  }
  const bool trans = wideTrans || gridOut || gateTrans || name == "transition";
  const bool grid = name == "grid" || name == "grid-t";
  const bool compact = name == "flash-token-qkv" || name == "flash-token-qkv8";
  const bool token8 = name == "flash-token8" || name == "flash-token-qkv8";
  const bool token = compact || token8 || name == "flash-token";
  const char* plateauEnv = std::getenv("TOKEN_PLATEAU");
  const int plateau = plateauEnv ? std::atoi(plateauEnv) : 0;
  const bool nativeToken = std::getenv("TOKEN_NATIVE") != nullptr;
  if (plateau && (plateau < 1 || plateau > 4 || (plateau == 4 && n != 200) || name != "flash-token" || compare)) {
    std::fprintf(stderr, "TOKEN_PLATEAU needs flash-token without --check (1-3, or 4 at n=200)\n");
    return 2;
  }
  const bool grid16 = name == "flash16";
  const bool wide = name == "flash8-full";
  const bool d64 = name == "flash64" || name == "flash64-gated";
  const bool streamed = name == "flash-stream" || name == "flash-stream-gated";
  const bool gated = name == "flash-stream-gated" || name == "flash8-gated" || name == "flash64-gated";
  const unsigned heads = streamed && gated ? 12 : 4;
  const bool flash = grid16 || token || streamed || d64 || wide || gated || name == "flash8";
  if (flash && !grid16 && !token && !streamed && !d64 && (n > 832 || wide != ((n - 1) % 64 >= 16))) return 2;
  const bool fullFusion = name == "fusion-full";
  const bool fusion8 = name == "fusion8", fusion = name == "fusion" || fullFusion || fusion8;
  const bool oi = name == "out-in8";
  const bool fp8 = name == "input8" || name == "input8-unsplit" || fusion8 || oi;
  const bool longGrid = (grid16 || name == "flash-stream") && n > 1400 && n <= 4224;
  if (n < (gridOut ? 64 : 193) || (n > 1400 && !longGrid) || (!trans && !fullFusion && !grid && !flash && !(n % 16))) {
    std::fprintf(stderr, "Use 193-1400 tokens (64-1400 for grid-out), or 1401-4224 tokens for flash16 and flash-stream. Pad triangle inputs.\n");
    return 2;
  }
  CK(cuInit(0));
  CUdevice dev;
  CUcontext ctx;
  CK(cuDeviceGet(&dev, 0));
  CK(cuDevicePrimaryCtxRetain(&ctx, dev));
  CK(cuCtxSetCurrent(ctx));
  int sms;
  CK(cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev));
  if (sms != 114) {
    std::fprintf(stderr, "Warning: reported floors are for H100 PCIe (114 SMs) only\n");
  }
  const unsigned L = n;
  int gridRows = n;
  if (const char* chunk = std::getenv("TRI90_GRID_ROWS")) {
    gridRows = std::atoi(chunk);
    const bool shortGrid = (wide || name == "flash8") && 721 <= n && n <= 832;
    if (gridRows < 96 || gridRows > n || !(shortGrid || longGrid)) return 2;
  }
  const unsigned R = gridRows;
  unsigned np = (n + 15) / 16 * 16;
  if (fp8) {
    for (unsigned pad : {528u,688u,752u,784u,816u,848u,880u,976u,1008u}) {
      if (np == pad) { np += 16; break; }
    }
  }
  unsigned pitch = np;
  if (fp8) {
    const char* env = std::getenv("TRI90_PLANE_ALIGN");
    const bool h100a = env && std::string(env) == "h100a";
    const int align = h100a && L != np ? (np < 512 ? 32 : 64) : h100a || !env ? 16 : std::atoi(env);
    if (align != 16 && align != 32 && align != 64 && align != 128) {
      std::fprintf(stderr, "TRI90_PLANE_ALIGN must be 16, 32, 64 or 128 bytes\n");
      return 2;
    }
    pitch = (np + align - 1) / align * align;
  }
  const int rows = (n + 1) / 2, edgeRows = (n + 7) / 8;
  const int full = (fusion || fp8 ? rows : int(np / 2)) * ((n + 63) / 64);
  const int body = (fusion || fp8 ? rows : edgeRows * 4) * (n / 64);
  auto waves = [&](int tiles) { return (tiles + sms - 1) / sms; };
  const int qt = (n + 63) / 64;
  const int groups = std::min(4 * ((n + 3) / 4), sms / qt);
  if (flash && !longGrid && groups < 4) return 2;
  const bool edge = !trans && !fullFusion && !grid && !flash && n % 64 <= 16 && (fusion || oi || !fp8 || edgeRows <= sms) && waves(body + edgeRows) < waves(full);
  const bool pair16 = grid16 && n <= 512 && qt % 2 == 0;
  const bool triple = d64 && (gated || (qt >= 6 && (qt % 3 != 1 || qt >= 12)));
  const int items64 = triple ? ((qt+2)/3)*n*4 : qt*((n+1)/2)*4;
  const int tokenR = n <= 384 || (n >= 513 && n <= 576) ? 1 : 2;
  const int tokenItems = 5 * 16 * ((qt + tokenR - 1) / tokenR);
  const int tiles = gridOut ? (n*qt+2)/3 : trans ? (gateTrans ? (int(count)*qt+1)/2 : (n*n+127)/128) :
                    token ? (tokenR == 1 ? tokenItems : sms) :
                    d64 ? items64 : (streamed || pair16 || (grid16 && n > 640)) ? sms : flash ? groups * qt :
                    grid ? (n*n + 255)/256 : edge ? body + edgeRows : full;
  const int blocks = token ? tiles : std::min(tiles, sms);
  const size_t pairBytes = size_t(L) * L * (trans && !wideTrans ? 256 : 512);
  CUdeviceptr z = flash ? 0 : buffer(pairBytes, 0x3f00);
  CUdeviceptr gamma = buffer(1024, 0), beta = buffer(1024, 0);
  CK(cuMemsetD32(gamma, 0x3f800000, 256));
  const auto bf = CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, hf = CU_TENSOR_MAP_DATA_TYPE_FLOAT16;
  const auto u8 = CU_TENSOR_MAP_DATA_TYPE_UINT8;
  InEdgeParams a{};
  FEdgeParams f{};
  CUtensorMap map32{}, map64{};
  FTailParams e{};
  auto setup = [&](auto& p) {
    p.eps = 1e-5f;
    p.nr = p.nc = n;
    p.num_tiles = tiles;
    p.tiles_j = edge ? n / 64 : (n + 63) / 64;
    p.body_tiles = edge ? body : full;
    p.tm_z = tiled(z, bf, {256,L,L}, {64,64,2}, CU_TENSOR_MAP_SWIZZLE_128B, true);
  };
  CUdeviceptr original = 0;
  struct Output { CUdeviceptr ptr; size_t bytes; };
  std::vector<Output> outputs;
  auto output = [&](size_t bytes) {
    outputs.push_back({buffer(bytes, 0), bytes});
    return outputs.back().ptr;
  };
  constexpr int reps = 8;
  void* param = fusion ? static_cast<void*>(&f) : static_cast<void*>(&a);
  int size = fullFusion ? sizeof(FParams) : fusion ? sizeof(f) : sizeof(a);
#ifdef FLASH_PROBE
  auto makeBias = [&](unsigned count, unsigned stride) {
    const auto bias = buffer(size_t(L)*stride*count*2, 0x3800);
    const char* stress = std::getenv("FLASH_STRESS");
    if (stress && std::atoi(stress)) {
      // Raise the bias every tile to exercise the running-max rescale.
      const bool extreme = std::atoi(stress) == 2;
      std::vector<uint16_t> ramp(size_t(L)*stride*count);
      for (size_t i = 0; i < ramp.size(); ++i) {
        const unsigned tile = (i % stride) / 64;
        // Cross the packed exponential's recentering threshold in both
        // directions. Mix ordinary and extreme rows within a warp.
        if (extreme && (i / stride) % 7 == 0) {
          // Half encodings of -2048, 0 and +2048. Hold the same peak
          // across multiple tiles before forcing another update.
          ramp[i] = tile < 3 ? 0xe800 : tile < 6 ? 0 : 0x6800;
          continue;
        }
        ramp[i] = static_cast<uint16_t>((tile ? 0x4800 + (tile - 1)*0x200 : 0x3800) + (i*37 % 128));
      }
      CK(cuMemcpyHtoD(bias, ramp.data(), ramp.size()*2));
    }
    return bias;
  };
  auto repackBias = [&](CUdeviceptr bias, unsigned count, unsigned stride, unsigned pitch) {
    // The random generator indexes physical elements. Repack the
    // same logical rows so padding never changes the test input.
    const auto padded = buffer(size_t(count)*L*pitch*2, 0);
    CUDA_MEMCPY2D copy{};
    copy.srcMemoryType = copy.dstMemoryType = CU_MEMORYTYPE_DEVICE;
    copy.srcDevice = bias;
    copy.dstDevice = padded;
    copy.srcPitch = stride*2;
    copy.dstPitch = pitch*2;
    copy.WidthInBytes = L*2;
    copy.Height = count*L;
    CK(cuMemcpy2DUnaligned(&copy));
    return padded;
  };
  const bool varied = std::getenv("FLASH_VARY") && std::atoi(std::getenv("FLASH_VARY"));
  // Uniform values hide wrong row, head and key indices. Use an odd
  // period so adjacent tiles sample different data. Both packed E4M3
  // bytes and the enclosing half must stay finite and moderate.
  auto vary = [&](CUdeviceptr qkvg, size_t bytes) {
    std::vector<uint16_t> pattern(std::min<size_t>(bytes / 2, 524287));
    uint32_t state = 0x1731beef;
    for (auto& x : pattern) {
      state ^= state << 13;
      state ^= state >> 17;
      state ^= state << 5;
      x = static_cast<uint16_t>(0x3010 | (state & 0x878f) | ((state >> 16) & 0x20));
    }
    size_t filled = pattern.size() * 2;
    CK(cuMemcpyHtoD(qkvg, pattern.data(), filled));
    while (filled < bytes) {
      const size_t count = std::min(filled, bytes - filled);
      CK(cuMemcpyDtoD(qkvg + filled, qkvg, count));
      filled += count;
    }
  };
  fl90::Params att{}, alt{}, quad[3]{};
  CUtensorMap gridBias[2]{};
  const unsigned gridStride = (L + 7) / 8 * 8, alignedGridStride = (L + 31) / 32 * 32;
  const bool bothSliced = std::getenv("TRI90_BOTH_SLICED") != nullptr;
  std::vector<fl90::Params> slices, pairSlices, quadSlices[3];
  CUdeviceptr quadSources[3]{};
#ifdef TOKEN_PROBE
  // Rotating inputs approximate the footprint of successive diffusion blocks.
  const char* rotate = std::getenv("TOKEN_ROTATE");
  const int sets = !plateau && rotate && std::atoi(rotate) ? reps : 1;
  tk90::Params tokens[reps]{}, alignedTokens[reps]{}, jointTokens[reps]{}, wideTokens[reps]{};
  const unsigned tokenStride = (L + 7) / 8 * 8;
  const unsigned alignedStride = L > 576 && L <= 1400 ? (L + 31) / 32 * 32 : tokenStride;
  if (token) {
    constexpr unsigned W = 768, samples = 5;
    const unsigned pitch = W * (compact ? 3 : 4);
    const unsigned stride = tokenStride;
    for (int set = 0; set < sets; ++set) {
      auto& tok = tokens[set];
      const auto qkvg = buffer(size_t(samples)*L*2*pitch, 0x3800);
      if (varied) vary(qkvg, size_t(samples)*L*2*pitch);
      const auto bias = makeBias(16, stride);
      const Dims dims{pitch,L,samples};
      if (plateau) {
        // Q, K and gate are zero. With constant V every gated output
        // is V/2. At the deferred rescale threshold the middle
        // plateau can overflow a half accumulator before the final rise.
        std::vector<uint16_t> q(size_t(samples)*L*pitch, 0), b(size_t(16)*L*stride);
        for (size_t i = 0; i < q.size(); i += pitch)
          std::fill_n(q.begin() + i + 2*W, W, plateau == 2 ? 0x52e0 : 0x5060);  // 55 or 35
        // Only sample zero, head zero should need recovery in case 3.
        if (plateau == 3)
          for (size_t i = 0; i < size_t(L)*pitch; i += pitch)
            std::fill_n(q.begin() + i + 2*W, 48, 0x52e0);
        for (size_t i = 0; i < b.size(); ++i) {
          const unsigned col = i % stride;
          b[i] = col < 64 ? 0 : col < L-64 ? (plateau == 1 ? 0x4500 : 0x4400) : 0x4e00;  // 0, 5 or 4, 24
        }
        if (plateau == 4) {
          // WARP's short-grid witness. The first tile sets the peak at
          // 1/512. The 57 selected scores stay below the +8 update limit.
          for (size_t i = 0; i < q.size(); i += pitch) {
            unsigned col = (i / pitch) % L;
            std::fill_n(q.begin() + i + 2*W, W, col >= 64 && col < 121 ? 0x3c00 : 0);
          }
          for (size_t i = 0; i < b.size(); ++i) {
            unsigned col = i % stride;
            b[i] = !col ? 0x1800 : col < 64 ? 0xd400 : col < 121 ? 0x479e : 0x4733;
          }
        }
        CK(cuMemcpyHtoD(qkvg, q.data(), q.size()*2));
        CK(cuMemcpyHtoD(bias, b.data(), b.size()*2));
      }
      tok.mq32 = tiled(qkvg, hf, dims, {32,64,1}, CU_TENSOR_MAP_SWIZZLE_64B);
      tok.mq = tiled(qkvg, hf, dims, {16,64,1}, CU_TENSOR_MAP_SWIZZLE_32B);
      tok.mg = tiled(qkvg, hf, dims, {48,64,1}, CU_TENSOR_MAP_SWIZZLE_NONE);
      tok.mb = tiled(bias, hf, {stride,L,16}, {64,64,1}, CU_TENSOR_MAP_SWIZZLE_128B);
      tok.linear = !nativeToken && !compact && n >= 193 && n <= 1400;
      tok.e8 = token8 ? 2.f : 0.f;
      const size_t bytes = size_t(samples)*L*W*(tok.e8 ? 1 : 2);
      tok.out = reinterpret_cast<uint16_t*>(set ? buffer(bytes, 0) : output(bytes));
      tok.outRowStride = L*W;
      tok.outPosStride = W;
      tok.n = n;
      tok.heads = 16;
      tok.rows = samples;
      tok.items = tokenItems;
      tok.scale = 1.f / std::sqrt(48.f);
      const auto queryBias = buffer(W * sizeof(float), 0);
      if (varied) {
        std::vector<float> qb(W);
        for (int j = 0; j < W; ++j) qb[j] = ((j * 37 + set) % 257 - 128) / 512.f;
        CK(cuMemcpyHtoD(queryBias, qb.data(), W * sizeof(float)));
      } else CK(cuMemsetD32(queryBias, 0x3c000000, W));
      if (plateau) CK(cuMemsetD32(queryBias, 0, W));
      tok.qBias = reinterpret_cast<const float*>(queryBias);
      alignedTokens[set] = tok;
      if (alignedStride != stride) {
        const auto padded = repackBias(bias, 16, stride, alignedStride);
        alignedTokens[set].mb = tiled(padded, hf, {alignedStride,L,16}, {64,64,1}, CU_TENSOR_MAP_SWIZZLE_128B);
      }
      // For single-item blocks, preserve the aligned bias and the
      // underlying QKVG data. Only the private tensor maps change.
      auto& joint = jointTokens[set];
      joint = alignedTokens[set];
      auto encode = [&](CUtensorMap& m, unsigned channels, CUtensorMapSwizzle swizzle, bool kv) {
        cuuint64_t shape[] = {kv ? W : pitch, L, kv ? pitch/W : samples, samples};
        cuuint64_t strides[] = {2*pitch, kv ? 2*W : 2*pitch*L, 2*pitch*L};
        cuuint32_t box[] = {channels, 64, kv ? 2u : 1u, 1}, unit[] = {1, 1, 1, 1};
        CK(cuTensorMapEncodeTiled(&m, hf, kv ? 4 : 3, reinterpret_cast<void*>(qkvg), shape, strides, box, unit,
            CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
      };
      encode(joint.mq32, 32, CU_TENSOR_MAP_SWIZZLE_64B, true);
      encode(joint.mq, 16, CU_TENSOR_MAP_SWIZZLE_32B, true);
      encode(joint.mg, 48, CU_TENSOR_MAP_SWIZZLE_NONE, false);
      // A paired block can wait on one full 48-channel transfer for K and V.
      // Supplying only 32 channels leaves its transaction barrier pending.
      wideTokens[set] = joint;
      encode(wideTokens[set].mq32, 48, CU_TENSOR_MAP_SWIZZLE_128B, true);
    }
    param = tokens;
    size = sizeof(tokens[0]);
  } else
#endif
  if (flash) {
    const unsigned D = d64 ? 64 : 32, W = D * heads;
    const unsigned stride = gridStride;
    const auto qkvg = buffer(size_t(R)*L*8*W, (grid16 || d64) && !gated ? 0x3800 : 0x2020);
    if (varied && (grid16 || streamed || d64 || name == "flash8" || wide)) vary(qkvg, size_t(R)*L*8*W);
    const auto bias = makeBias(heads, stride);
    att.mq = tiled(qkvg, hf, {4*W,L,R}, {D,64,1}, d64 ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B);
    att.mg = tiled(qkvg, hf, {4*W,L,R}, {D,64,1}, CU_TENSOR_MAP_SWIZZLE_NONE);
    auto alignedBias = bias;
    att.mb = gridBias[0] = gridBias[1] = tiled(bias, hf, {stride,L,heads}, {64,64,1});
    if (L > 832 && (grid16 || name == "flash-stream") && stride != alignedGridStride) {
      const auto padded = repackBias(bias, heads, stride, alignedGridStride);
      alignedBias = padded;
      gridBias[1] = tiled(padded, hf, {alignedGridStride,L,heads}, {64,64,1});
    }
    att.mk8 = tiled(qkvg, u8, {8*W,L,R}, {D,64,1}, d64 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_32B);
    att.mq8 = tiled(qkvg, u8, {8*W,L,R}, {D,64,1}, CU_TENSOR_MAP_SWIZZLE_NONE);
    att.out = reinterpret_cast<void*>(output(size_t(R)*L*W*(gated ? 1 : 2)));
    if (grid16 && std::getenv("FLASH_QBIAS") && std::atoi(std::getenv("FLASH_QBIAS"))) {
      std::vector<float> qb(W);
      for (unsigned j = 0; j < W; ++j) qb[j] = (int(j * 37 % 257) - 128) / 512.f;
      const auto queryBias = buffer(W * sizeof(float), 0);
      CK(cuMemcpyHtoD(queryBias, qb.data(), W * sizeof(float)));
      att.qBias = reinterpret_cast<const float*>(queryBias);
    }
    att.outRowStride = L*W;
    att.outPosStride = W;
    att.n = n; att.rows = gridRows;
    att.heads = heads;
    att.items = d64 ? tiles : qt * ((gridRows+3)/4) * 4;
    att.scale = d64 ? 0.125f : 0.1767766953f;
    att.outSc = gated ? (d64 ? 4.f : 8.f) : 1.f;
    att.noGate = !d64 && !gated;
    auto kvMap = [&](CUtensorMap& map, CUdeviceptr data, unsigned rows, unsigned height, unsigned depth) {
      const cuuint64_t shape[] = {W, L, 4, rows}, pitch[] = {8*W, 2*W, 8*W*L};
      const cuuint32_t box[] = {32, height, 2, depth}, step[] = {1, 1, 1, 1};
      CK(cuTensorMapEncodeTiled(&map, hf, 4, reinterpret_cast<void*>(data), shape, pitch,
          box, step, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
          CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    };
    // These maps occupy slots ignored by older half stream kernels.
    auto streamMaps = [&](fl90::Params& p, CUdeviceptr data, unsigned rows, unsigned depth = 4) {
      if (!grid16 || L <= 640) return;
      kvMap(p.mk8, data, rows, 64, depth);
      p.mq8 = tiled(data, hf, {4*W,L,rows}, {32,64,depth}, CU_TENSOR_MAP_SWIZZLE_NONE);
    };
    streamMaps(att, qkvg, R);
    if ((grid16 || name == "flash-stream" || wide || name == "flash8") && n >= 577 && n <= 1400) {
      for (int layout : {43, 44, 45}) {
        auto& p = quad[layout - 43];
        const unsigned r = layout == 43 ? 3 : 4;
        auto src = qkvg;
#if !defined(QUAD_SCALE_V) && !defined(QUAD_NATIVE_V)
        if (layout == 45) continue;
#endif
#ifndef QUAD_NATIVE_V
        if (layout == 45) {
          // Mirror the fused projections outside the timed interval. The
          // synthetic values and their sixteenths are normal binary16.
          src = buffer(size_t(R)*L*8*W, 0);
          std::vector<uint16_t> host(4096*4*W);
          for (size_t pos = 0; pos < size_t(R)*L; pos += 4096) {
            size_t count = std::min(size_t(4096), size_t(R)*L - pos);
            CK(cuMemcpyDtoH(host.data(), qkvg + pos*8*W, count*8*W));
            for (size_t row = 0; row < count; ++row) for (unsigned c = 2*W; c < 3*W; ++c) {
              auto& x = host[row*4*W + c];
              if ((x & 0x7fff) < 0x1400) std::exit(13);
              x -= 4 << 10;
            }
            CK(cuMemcpyHtoD(src + pos*8*W, host.data(), count*8*W));
          }
        }
#endif
        quadSources[layout - 43] = src;
        p = att;
        p.mb = gridBias[1];
        if (layout == 45 && !grid16 && n > 1280)
          p.mb = tiled(alignedBias, hf, {alignedGridStride,L,heads}, {64,64,1},
                       CU_TENSOR_MAP_SWIZZLE_128B, false, false, 0, 0, true);
        if (grid16) {
          kvMap(p.mk8, src, R, 64, r);
          p.mq8 = tiled(src, hf, {4*W,L,R}, {32,64,r}, CU_TENSOR_MAP_SWIZZLE_64B);
        } else {
          p.mq8 = p.mk8 = tiled(src, u8, {8*W,L,R}, {32,64,r}, CU_TENSOR_MAP_SWIZZLE_32B);
          p.mq = tiled(src, hf, {4*W,L,R}, {32,64,r}, CU_TENSOR_MAP_SWIZZLE_64B);
        }
      }
    }
    // Retain full QKV and output storage. By default slice only the candidate's
    // attention launches so both arms visit all rows of the same grid.
    if (const char* chunk = std::getenv("TRI90_FLASH_SLICE")) {
      const int cap = std::atoi(chunk);
      if (cap < 64 || cap > n || n <= 1024 || !(grid16 || name == "flash-stream") || argc - compare != 5)
        return 2;
      for (unsigned first = 0; first < L; first += cap) {
        auto part = att;
        const unsigned r = std::min(unsigned(cap), L - first);
        const auto start = qkvg + size_t(first)*L*8*W;
        part.mq = tiled(start, hf, {4*W,L,r}, {D,64,1}, CU_TENSOR_MAP_SWIZZLE_64B);
        part.mg = tiled(start, hf, {4*W,L,r}, {D,64,1}, CU_TENSOR_MAP_SWIZZLE_NONE);
        part.mk8 = tiled(start, u8, {8*W,L,r}, {D,64,1}, CU_TENSOR_MAP_SWIZZLE_32B);
        part.mq8 = tiled(start, u8, {8*W,L,r}, {D,64,1}, CU_TENSOR_MAP_SWIZZLE_NONE);
        streamMaps(part, start, r);
        part.out = static_cast<char*>(att.out) + size_t(first)*L*W*2;
        part.rows = r;
        part.items = qt * ((r+3)/4) * heads;
        slices.push_back(part);
        // Keep the full bias map. Rebase the private projections and
        // bound the row dimension of each TMA map at the slice edge.
        for (int i = 1; i <= 2; ++i) {
          if (!quadSources[i]) continue;
          auto four = quad[i];
          const auto data = quadSources[i] + size_t(first)*L*8*W;
          if (grid16) {
            kvMap(four.mk8, data, r, 64, 4);
            four.mq8 = tiled(data, hf, {4*W,L,r}, {32,64,4}, CU_TENSOR_MAP_SWIZZLE_64B);
          } else {
            four.mq8 = four.mk8 = tiled(data, u8, {8*W,L,r}, {32,64,4}, CU_TENSOR_MAP_SWIZZLE_32B);
            four.mq = tiled(data, hf, {4*W,L,r}, {32,64,4}, CU_TENSOR_MAP_SWIZZLE_64B);
          }
          four.out = part.out;
          four.rows = r;
          four.items = ((qt+3)/4) * ((r+3)/4) * heads;
          quadSlices[i].push_back(four);
        }
        streamMaps(part, start, r, 2);
        part.items = ((qt+1)/2) * ((r+1)/2) * heads;
        pairSlices.push_back(part);
      }
    }
    alt = att;
    if (grid16 && L > 640) streamMaps(alt, qkvg, R, 2);
    // The three-slot half schedule uses a single four-row K/V box.
    if (grid16 && L >= 785 && L <= 832) kvMap(alt.mk8, qkvg, R, 64, 4);
    if (name == "flash8" && L >= 257 && L <= 272) {
      alt.mg = tiled(qkvg, u8, {8*W,L,R}, {32,16,1}, CU_TENSOR_MAP_SWIZZLE_32B);
      alt.mq8 = tiled(qkvg, hf, {4*W,L,R}, {32,16,1}, CU_TENSOR_MAP_SWIZZLE_64B);
    }
    if (grid16 && ((L >= 257 && L <= 272) || (L >= 385 && L <= 400) || (L >= 513 && L <= 528) || (L >= 769 && L <= 784))) {
      // In the 5- and 13-tile cases the old kernel still needs mg for Q.
      auto& params = (L <= 272 || L >= 769) ? alt : att;
      kvMap(params.mk8, qkvg, R, 64, 1);
      if (L <= 272 || L >= 513) {
        kvMap(params.mg, qkvg, R, 16, 1);
        params.mq8 = tiled(bias, hf, {stride,L,heads}, {16,64,1}, CU_TENSOR_MAP_SWIZZLE_32B);
      }
    }
    param = &att;
    size = sizeof(att);
  } else
#endif
#if defined(TRANS_PROBE) || defined(TRANS_WIDE)
#ifdef TRANS_WIDE
  TParams tr{};
#else
  tr90::Params tr{};
  ParamsT gt{};
  PackedOutput packed{};
  gout90::Params go{};
#endif
  if (trans) {
    // Vary both inputs and weights. Constant rows would vanish under LN.
    uint32_t state = 0x1731beef;
    auto varied = [&](size_t bytes, unsigned low, unsigned range) {
      auto data = buffer(bytes, 0);
      std::vector<uint16_t> pattern(std::min<size_t>(bytes/2, 524287));
      for (auto& x : pattern) {
        state = 1664525u*state + 1013904223u;
        x = ((state >> 16) & 0x8000) | (low + (state >> 5) % range);
      }
      size_t filled = pattern.size()*2;
      CK(cuMemcpyHtoD(data, pattern.data(), filled));
      while (filled < bytes) {
        size_t count = std::min(filled, bytes-filled);
        CK(cuMemcpyDtoD(data+filled, data, count));
        filled += count;
      }
      return data;
    };
    original = varied(pairBytes, 0x3e00, 384);
    outputs.push_back({z, pairBytes});
    auto weights = [&](unsigned count) { return varied(count*2, 0x2000, 3072); };
#ifdef TRANS_WIDE
    const unsigned h = chai ? 512 : 1024;
    tr.tm_w1 = tiled(weights(256*2*h), hf, {256,2*h,1}, {64,64,1});
    tr.tm_w2 = tiled(weights(h*256), hf, {h,256,1}, {64,256,1});
    tr.tm_o = tiled(z, bf, {256,L*L,1}, {64,64,1});
    // Chai reads the original pair and accumulates into a separate residual.
    tr.x = reinterpret_cast<const void*>(chai ? varied(pairBytes, 0x3e00, 384) : z);
    tr.dst = chai ? reinterpret_cast<void*>(z) : nullptr;
    tr.gamma = reinterpret_cast<const float*>(gamma);
    tr.beta = reinterpret_cast<const float*>(beta);
    tr.P = n*n; tr.num_tiles = tiles; tr.eps = 1e-5f; tr.inv = 1.f;
    param = &tr;
    size = sizeof(tr);
#else
    if (!gridOut) {
      tr.m1 = tiled(weights(128*1024), hf, {128,1024,1}, {64,64,1});
      tr.m2 = tiled(weights(512*128), hf, {512,128,1}, {64,128,1});
      tr.gamma = reinterpret_cast<const float*>(gamma);
      tr.beta = reinterpret_cast<const float*>(beta);
      tr.eps = 1e-5f;
    }
    if (gridOut) {
      go.mx = tiled(varied(pairBytes, 0x3000, 2048), hf, {128,L*L,1}, {64,64,1});
      go.mp = tiled(z, bf, {128,L,L}, {64,1,64});
      go.mw = tiled(weights(128*128), hf, {128,128,1}, {64,128,1});
      go.n = n; go.tilesRow = qt; go.tiles = n*qt; go.tr = true;
      param = &go;
      size = sizeof(go);
    } else if (gateTrans) {
      gt.m1 = tr.m1; gt.m2 = tr.m2;
      auto gathered = varied(pairBytes, 0x3000, 2048);
      gt.mx = tiled(gathered, hf, {128,L*count,1}, {64,64,1});
      gt.mp = tiled(z, bf, {128,L,L}, {64,1,64});
      gt.mw = tiled(weights(128*128), hf, {128,128,1}, {64,128,1});
      gt.mwg = tiled(weights(128*512), hf, {128,512,1}, {64,128,1});
      gt.gmG = gt.gmT = tr.gamma;
      gt.btG = gt.btT = tr.beta;
      gt.n = n; gt.a0 = offset; gt.tilesRow = qt; gt.tiles = count*qt; gt.pairs = tiles;
      gt.eps = tr.eps; gt.tr = true;
      if (n % 64 && n % 64 <= 32) {
        const unsigned pack = n % 64 <= 16 ? 4 : 2;
        static_cast<ParamsT&>(packed) = gt;
        packed.tilesRow = n / 64;
        packed.body = count * packed.tilesRow;
        packed.tiles = packed.body + (count + pack - 1) / pack;
        packed.pairs = (packed.tiles + 1) / 2;
        packed.mxEdge = tiled(gathered, hf, {128,L,count}, {64,64/pack,pack});
        packed.mpEdge = tiled(z, bf, {128,offset+count,L}, {64,1,64/pack},
                              CU_TENSOR_MAP_SWIZZLE_128B, false, false, 0, L);
      }
      param = &gt;
      size = sizeof(gt);
    } else {
      tr.mx = tiled(z, bf, {128,L*L,1}, {64,64,1});
      tr.x = reinterpret_cast<uint16_t*>(z);
      tr.rows = n*n; tr.tiles = tiles;
      param = &tr;
      size = sizeof(tr);
    }
#endif
  } else
#endif
#ifdef GRID_PROBE
  Q16Params g{};
  if (grid) {
    constexpr unsigned nq = 1024;
    g.n = n;
    g.heads = 4;
    g.stride = (n+7)/8*8;
    g.rows = g.wRows = size_t(n)*n;
    g.tiles = tiles;
    g.tr = g.swap = name == "grid-t";
    g.gate0 = 3*nq/4;
    g.pair = reinterpret_cast<const uint16_t*>(z);
    g.gamma = reinterpret_cast<const float*>(gamma);
    g.beta = g.qb = reinterpret_cast<const float*>(beta);
    g.bias = reinterpret_cast<uint16_t*>(output(g.heads*n*g.stride*2));
    g.tm_o = tiled(output(g.rows*nq*2), hf, {nq,g.rows,1}, {64,64,1});
    g.tm_w = tiled(buffer((nq+64)*512,0x2400), hf, {256,nq+64,1}, {64,64,1});
    param = &g;
    size = sizeof(g);
  } else
#endif
#ifdef OI_PROBE
  OIEParams o{};
  if (oi) {
    if (!edge) {
      std::fprintf(stderr, "out-in8 requires a direct 16-column edge, e.g. 261, 522 or 783\n");
      return 2;
    }
    param = &o;
    size = sizeof(o);
    o.n = n;
    o.tiles_i = n / 64;
    o.body_tiles = body;
    o.num_tiles = tiles;
    outputs.push_back({z, pairBytes});
    original = buffer(pairBytes, 0x3f00);
    CUdeviceptr x = buffer(size_t(pitch)*np*256, 0x2020);
    CUdeviceptr ab = output(size_t(pitch)*np*512);
    o.tm_x = tiled(x, u8, {np,np,256}, {64,1,64}, CU_TENSOR_MAP_SWIZZLE_64B, false, false, pitch);
    o.tm_xe = tiled(x, u8, {np,np,256}, {16,4,64}, CU_TENSOR_MAP_SWIZZLE_NONE, false, false, pitch);
    o.tm_ab = tiled(ab, u8, {np,np,512}, {64,1,64}, CU_TENSOR_MAP_SWIZZLE_64B, false, false, pitch);
    o.tm_abe = tiled(ab, u8, {np,np,512}, {16,4,64}, CU_TENSOR_MAP_SWIZZLE_NONE, false, false, pitch);
    // The pair is traversed in transposed order for incoming triangles.
    auto pairMap = [&](Box box, bool load) {
      return tiled(z, bf, {256,L,L}, box, CU_TENSOR_MAP_SWIZZLE_128B, load, true);
    };
    o.tm_z = pairMap({64,64,2}, true);
    o.tm_ze = pairMap({64,16,8}, true);
    o.tm_zo = pairMap({64,64,1}, false);
    o.tm_zoe = pairMap({64,16,4}, false);
    o.tm_w_out = tiled(buffer(256*512, 0x2020), u8, {256,512,1}, {128,64,1});
    o.tm_w_in = tiled(buffer(256*1024, 0x2020), u8, {256,1024,1}, {128,128,1});
    o.gi = o.go = o.gin = reinterpret_cast<float*>(gamma);
    o.bi = o.bo = o.bin = reinterpret_cast<float*>(beta);
    o.invG = o.invP = 1.f / 256.f;
    o.invIn = 1.f / 16.f;
    o.eps = 1e-5f;
    o.epsX = 1e-5f / (8192.f * 8192.f);
  } else
#endif
  if (fusion8) {
    if (!edge) {
      std::fprintf(stderr, "fusion8 requires the direct edge layout, e.g. 261, 522 or 783\n");
      return 2;
    }
    setup(e);
    param = &e;
    size = sizeof(e);
    outputs.push_back({z, pairBytes});
    original = buffer(pairBytes, 0x3f00);
    CUdeviceptr x = buffer(size_t(pitch)*np*256, 0x2020);
    e.tm_x = tiled(x, u8, {np,np,256}, {64,1,64}, CU_TENSOR_MAP_SWIZZLE_64B, false, false, pitch);
    e.tm_tx = tiled(x, u8, {np,np,256}, {16,4,64}, CU_TENSOR_MAP_SWIZZLE_NONE, false, false, pitch);
    e.tm_tz = tiled(z, bf, {256,L,L}, {64,16,8});
    e.tm_o = tiled(z, bf, {256,L,L}, {64,64,1});
    e.tm_to = tiled(z, bf, {256,L,L}, {64,16,4});
    e.tm_w = tiled(buffer(256*512*2, 0x2400), hf, {256,512,1}, {64,64,1});
    e.tm_w8 = tiled(buffer(256*512, 0x2020), u8, {256,512,1}, {128,64,1});
    e.tm_w1 = tiled(buffer(256*2048, 0x2020), u8, {256,2048,1}, {128,64,1});
    e.tm_w2 = tiled(buffer(1024*256, 0x2020), u8, {1024,256,1}, {64,256,1}, CU_TENSOR_MAP_SWIZZLE_64B);
    e.gi = e.go = e.gt = reinterpret_cast<float*>(gamma);
    e.bi = e.bo = e.bt = reinterpret_cast<float*>(beta);
    e.invG = e.invP = e.inv1 = 1.f / 256.f;
    e.inv2 = 1.f / 64.f;
    e.epsX = 1e-5f / (8192.f * 8192.f);
  } else if (fusion) {
    setup(f);
    outputs.push_back({z, pairBytes});
    original = buffer(pairBytes, 0x3f00);
    CUdeviceptr x = buffer(size_t(np)*np*512, 0x3f00);
    f.tm_x = tiled(x, bf, {np,np,256}, {64,1,64});
    f.tm_xe = tiled(x, bf, {np,np,256}, {16,4,64}, CU_TENSOR_MAP_SWIZZLE_NONE);
    f.tm_ze = tiled(z, bf, {256,L,L}, {64,16,8}, CU_TENSOR_MAP_SWIZZLE_128B, true);
    f.tm_o = tiled(z, bf, {256,L,L}, {64,64,1});
    f.tm_oe = tiled(z, bf, {256,L,L}, {64,16,4});
    auto w = buffer(256*512*2, std::getenv("TRI90_EXP_SPREAD") ? 0x0800 : 0x2400);
    map32 = tiled(w, hf, {256,512,1}, {64,32,1});
    map64 = tiled(w, hf, {256,512,1}, {64,64,1});
    f.tm_w1 = tiled(buffer(256*2048*2, 0x2400), hf, {256,2048,1}, {64,64,1});
    f.tm_w2 = tiled(buffer(1024*256*2, 0x2400), hf, {1024,256,1}, {64,256,1});
    f.gi = f.go = f.gt = reinterpret_cast<float*>(gamma);
    f.bi = f.bo = f.bt = reinterpret_cast<float*>(beta);
  } else {
    setup(a);
    auto type = fp8 ? u8 : bf;
    CUdeviceptr ab = output(size_t(pitch)*np*512*(fp8 ? 1 : 2));
    CUdeviceptr w = buffer(256*1024*(fp8 ? 1 : 2), fp8 ? 0x2020 : 0x2400);
    a.tm_t2 = tiled(z, bf, {256,L,L}, {64,16,8}, CU_TENSOR_MAP_SWIZZLE_128B, true);
    a.tm_ab = tiled(ab, type, {np,np,512}, {64,1,64},
                    fp8 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_128B, false, false, pitch);
    a.tm_edge = tiled(ab, type, {np,np,512}, {16,4,64}, CU_TENSOR_MAP_SWIZZLE_NONE, false, false, pitch);
    a.tm_w = tiled(w, fp8 ? u8 : hf, {256,1024,1}, fp8 ? Box{128,256,1} : Box{64,128,1});
    a.gamma = reinterpret_cast<float*>(gamma);
    a.beta = reinterpret_cast<float*>(beta);
    a.inv = 1.f / 16.f;
  }
  void* args[] = {param};
  std::vector<Kernel> kernels;
  for (int i = 3; i < argc - compare; ++i) kernels.emplace_back(argv[i], size);
  CUevent start, stop;
  CK(cuEventCreate(&start, 0));
  CK(cuEventCreate(&stop, 0));
  auto launch = [&](Kernel& k, int index = 0) {
#ifdef TRANS_PROBE
    if (gateTrans) {
      if (k.layout && k.layout != (n % 64 <= 16 ? 4 : 2)) std::exit(1);
      args[0] = k.layout ? static_cast<void*>(&packed) : param;
      const int work = k.layout ? packed.pairs : tiles;
      CK(cuLaunchKernel(k.fn, std::min(work, sms),1,1, k.threads,1,1, k.smem,nullptr,args,nullptr));
      return;
    }
#endif
#ifdef TOKEN_PROBE
    auto& tok = (k.streamTail == 2 ? wideTokens : k.streamTail ? jointTokens :
                 k.alternateMaps ? alignedTokens : tokens)[index % sets];
    args[0] = &tok;
    tok.items = tokenItems;
    if (k.layout == -2 || k.layout == -5) {
      const int pairs = (qt + 1) / 2;
      tok.items = 5 * pairs * 16;
      const bool headsFirst = k.layout == -5;
      CK(cuLaunchKernel(k.fn, headsFirst ? 16 : 5, headsFirst ? 5 : pairs, headsFirst ? pairs : 16, k.threads, 1, 1, k.smem, nullptr, args, nullptr));
      return;
    }
    if (k.layout == -3 || k.layout == -4) {
      // A negative block count per SM denotes the single-item 3D grid.
      const bool first = k.layout == -3;
      CK(cuLaunchKernel(k.fn, first ? 5 : qt, first ? qt : 16, first ? 16 : 5,
                        k.threads, 1, 1, k.smem, nullptr, args, nullptr));
      return;
    }
#endif
    if (fusion && !fusion8) {
      if (k.layout != 32 && k.layout != 64) std::exit(1);
      f.tm_w = k.layout == 64 ? map64 : map32;
    }
#ifdef FLASH_PROBE
    if (k.layout >= 42 && k.layout <= 45) {
      if (!slices.empty() && (bothSliced || &k == &kernels.back())) {
        if (k.layout < 44 || quadSlices[k.layout - 43].empty()) std::exit(2);
        for (auto& part : quadSlices[k.layout - 43]) {
          args[0] = &part;
          CK(cuLaunchKernel(k.fn, sms,1,1, k.threads,1,1, k.smem, nullptr,args,nullptr));
        }
        args[0] = param;
        return;
      }
      auto& p = quad[k.layout == 42 ? 1 : k.layout - 43];
      const int groups = k.layout == 42 ? (qt + 1) / 2 : (qt + 3) / 4;
      const int rows = k.layout == 43 ? 3 : 4;
      p.items = groups * ((gridRows + rows - 1) / rows) * heads;
      args[0] = &p;
      CK(cuLaunchKernel(k.fn, sms,1,1, k.threads,1,1, k.smem, nullptr,args,nullptr));
      args[0] = param;
      return;
    }
    if (k.oddTail && (sms != 114 || (qt != 19 && qt != 21) || k.layout != 2)) std::exit(2);
    if (grid16 || name == "flash-stream") att.mb = alt.mb = gridBias[k.alignedGrid];
    if (!slices.empty() && (bothSliced || &k == &kernels.back())) {
      if (k.layout != 1 && k.layout != 2) std::exit(2);
      for (auto& part : (k.layout == 2 ? pairSlices : slices)) {
        part.mb = gridBias[k.alignedGrid];
        args[0] = &part;
        CK(cuLaunchKernel(k.fn, k.oddTail ? 114 : std::min(part.items, sms),1,1, k.threads,1,1, k.smem,nullptr,args,nullptr));
      }
      args[0] = param;
      return;
    }
    if (grid16 || name == "flash8") {
      const bool pairMaps = grid16 && n > 640 && k.layout == 2;
      args[0] = k.alternateMaps || pairMaps ? &alt : &att;
    }
    if ((grid16 || name == "flash8" || wide) && k.layout >= 5) {
      if (sms != 114 || qt != k.layout) std::exit(1);
    } else if (streamed || (wide && qt == 12 && k.layout == 2) || (grid16 && k.layout != 0) || ((wide || name == "flash8") && k.layout < 0)) {
      const int q = std::abs(k.layout);
      if (q != 1 && q != 2 && q != 4) std::exit(1);
      if (k.layout < 0 && (sms < heads*qt || sms % (heads*qt) == 0)) {
        std::fprintf(stderr, "Unsupported SM count for long bias schedule\n");
        std::exit(1);
      }
      const int rows = 4 / q;
      alt.items = att.items = ((qt+q-1)/q) * ((gridRows+rows-1)/rows) * heads;
    }
#endif
    const int launchBlocks = wide && qt == 12 && k.layout == 2 ? sms :
                             (grid16 || wide || name == "flash8") && k.layout < 0 ? sms :
                             (grid16 || name == "flash8" || wide) && k.layout >= 5 ? 112 :
                             (grid16 || streamed) && k.layout == 4 ? n*heads : blocks;
    CK(cuLaunchKernel(k.fn, launchBlocks,1,1, k.threads,1,1, k.smem,nullptr,args,nullptr));
  };
  if (plateau) {
    const auto out = outputs.at(0);
    std::vector<uint16_t> data(out.bytes / 2);
    bool failed = false;
    for (auto& k : kernels) {
      CK(cuMemsetD8(out.ptr, 0, out.bytes));
      launch(k);
      CK(cuCtxSynchronize());
      CK(cuMemcpyDtoH(data.data(), out.ptr, out.bytes));
      if (plateau == 4)
        std::printf("witness bits=0x%04x output=%.10f mass=%.10f\n", data[0], readHalf(data.data()), 2*readHalf(data.data()));
      size_t nonfinite = 0, outside = 0;
      constexpr size_t width = 16 * 48;
      for (size_t i = 0; i < data.size(); ++i) {
        const bool high = plateau == 2 || (plateau == 3 && i < width*L && i % width < 48);
        const int expected = high ? 0x4ee0 : 0x4c60;  // 27.5 or 17.5
        const uint16_t bits = data[i];
        if ((bits & 0x7c00) == 0x7c00) ++nonfinite;
        else if (plateau == 4) {
          if (bits != (nativeToken ? 0x33dd : 0x3413)) ++outside;
        } else if (std::abs(int(bits) - expected) > 16) ++outside;  // +/- 0.25
      }
      std::printf("plateau n=%d arm=%td elements=%zu nonfinite=%zu outside=%zu\n",
                  n, &k - kernels.data(), data.size(), nonfinite, outside);
      failed |= nonfinite || outside;
    }
    return failed ? 1 : 0;
  }
  // Always discard at least one full round, even with no soak requested.
  const char* soakEnv = std::getenv("TRI90_SOAK_MS");
  const int soak = soakEnv ? std::atoi(soakEnv) : 0;
  // Keep the launch count fixed while sampling faster than long power swings.
  const bool shortBatches = (grid16 || name == "flash-stream") && std::getenv("TRI90_SHORT_BATCHES");
  const int batch = shortBatches ? 2 : reps;
  const int rounds = 10 * reps / batch;
  const int mid = rounds / 2;
  double elapsed = 0;
  int measured = 0;
  for (int r = 0; measured < rounds; ++r) {
    const bool record = r && elapsed >= soak;
    for (size_t idx = 0; idx < kernels.size(); ++idx) {
      auto& k = kernels[r % 2 ? idx : kernels.size() - 1 - idx];
      if (trans || fusion || oi) CK(cuMemcpyDtoD(z, original, pairBytes));
      CK(cuEventRecord(start, nullptr));
      for (int j = 0; j < batch; ++j) launch(k, j);
      CK(cuEventRecord(stop, nullptr));
      CK(cuEventSynchronize(stop));
      float ms;
      CK(cuEventElapsedTime(&ms, start, stop));
      elapsed += ms;
      if (record) k.times.push_back(ms * 1000 / batch);
    }
    if (record) ++measured;
  }
  // Long independent batches avoid quantizing energy to the NVML
  // counter's update interval. Flash leaves its inputs untouched.
  if (const char* measure = std::getenv("TRI90_ENERGY_MS")) {
    const int ms = std::atoi(measure);
    if (!flash || ms < 250 || ms > 10000) {
      std::fprintf(stderr, "TRI90_ENERGY_MS needs a flash probe and 250–10000 ms per batch\n");
      return 2;
    }
    for (auto& k : kernels) std::sort(k.times.begin(), k.times.end());
    for (int round = 0; round < 6; ++round) {
      for (size_t idx = 0; idx < kernels.size(); ++idx) {
        auto& k = kernels[round % 2 ? idx : kernels.size() - 1 - idx];
        const int count = std::max(1, int(ms * 2000. / (k.times[mid - 1] + k.times[mid])));
        const double before = energy();
        for (int j = 0; j < count; ++j) launch(k, j);
        CK(cuCtxSynchronize());
        k.millijoules.push_back((energy() - before) / count);
      }
    }
  }
  const bool balanced = (grid16 || wide || name == "flash8") && kernels.back().layout < 0;
  const bool trimmed = (grid16 || wide) && kernels.back().layout == 0;
  const bool mixed = (grid16 || name == "flash8" || wide) && kernels.back().layout >= 5;
  const bool keep = (streamed || grid16) && kernels.back().layout == 4;
  const bool pairedToken = token && (kernels.back().layout == -2 || kernels.back().layout == -5);
  const bool stream12 = wide && qt == 12 && kernels.back().layout == 2;
  const int reportBlocks = stream12 ? sms : pairedToken ? 80 * ((qt + 1) / 2) : blocks;
  if (flash) std::printf("%s n=%d blocks=%d last_keys=%d", name.c_str(), n, (kernels.back().layout >= 42 && kernels.back().layout <= 45) ? sms : balanced ? sms : mixed ? 112 : keep ? n*heads : reportBlocks, n - (qt - 1)*64);
#ifdef TRANS_PROBE
  else if (gateTrans) std::printf("%s n=%d start=%u count=%u tiles=%d pack=%d", name.c_str(), n, offset, count,
                                  kernels.back().layout ? packed.pairs : tiles, kernels.back().layout);
#endif
  else std::printf("%s n=%d tiles=%d edge=%d", name.c_str(), n, tiles, edge);
#ifdef TOKEN_PROBE
  std::printf(" bias_stride=");
  for (size_t i = 0; i < kernels.size(); ++i)
    std::printf("%s%u", i ? "/" : "", kernels[i].alternateMaps ? alignedStride : tokenStride);
  if (sets > 1) std::printf(" buffers=%d", sets);
#endif
#ifdef FLASH_PROBE
  if (L > 832 && (grid16 || name == "flash-stream")) {
    std::printf(" bias_stride=");
    for (size_t i = 0; i < kernels.size(); ++i)
      std::printf("%s%u", i ? "/" : "", kernels[i].alignedGrid ? alignedGridStride : gridStride);
  }
#endif
  if (shortBatches) std::printf(" batches=%dx%d", rounds, batch);
  if (soak > 0) std::printf(" soak_ms=%d", soak);
  if (fp8) std::printf(" np=%u pitch=%u", np, pitch);
  // H100 PCIe calibration in dev/ef2.md. Minimum useful HBM traffic,
  // full tiles for tensor work and one weight read per tile from L2.
  double tensor = double(tiles) * (grid ? 256 * 1088 * 256 : 128 * (oi ? 6 : fusion ? 14 : 4) * 256 * 256) /
                        (fp8 ? 703.3e6 : 371.6e6);
  const double reads = oi || fusion8 ? 1.5 : fusion ? 2 : 1;
  const double writes = oi ? 2 : grid ? 1028. / 256 : fusion || fp8 ? 1 : 2;
  double hbm = pairBytes * (reads / 1.949e6 + writes / 1.986e6);
  const double weightBytes = (grid ? 544 : oi ? 384 : fusion8 ? 896 : fusion ? 1792 : fp8 ? 256 : 512) * 1024.;
  double l2 = (tiles * weightBytes + reads * pairBytes) / (78000. * 114);
  if (gridOut) {
    tensor = n*qt*64.*128*128 / 371.6e6;
    hbm = (2.*pairBytes + 32768.)/1.949e6 + pairBytes/1.986e6;
    l2 = (blocks*32768. + 2.*pairBytes) / (78000.*sms);
  } else if (wideTrans) {
    const double macs = 256.*(chai ? 512 : 1024)*3;
    tensor = tiles*128*macs / 371.6e6;
    hbm = (pairBytes*(chai ? 2. : 1.) + 2*macs)/1.949e6 + pairBytes/1.986e6;
    l2 = (tiles*2*macs + 2.*pairBytes) / (78000.*sms);
  } else if (trans) {
    int pairs = tiles;
#ifdef TRANS_PROBE
    if (gateTrans && kernels.back().layout) pairs = packed.pairs;
#endif
    const double macs = 128.*512*3 + (gateTrans ? 2.*128*128 : 0);
    tensor = pairs*128*macs / 371.6e6;
    const double activeBytes = double(pairBytes) * count / n;
    hbm = (activeBytes*(gateTrans ? 2. : 1.) + 2*macs)/1.949e6 + activeBytes/1.986e6;
    // The fused kernel loads the gate and output weights once per block.
    l2 = (pairs*128.*512*6 + (gateTrans ? std::min(pairs, sms)*65536. : 0) +
          (gateTrans ? 2. : 1.)*activeBytes) / (78000.*sms);
  }
  // A partial group in one launch cannot be completed by the next.
  auto rowGroups = [&](int rows) {
#ifdef FLASH_PROBE
    if (!slices.empty()) {
      int groups = 0;
      for (const auto& part : slices) groups += (part.rows + rows - 1) / rows;
      return groups;
    }
#endif
    return (gridRows + rows - 1) / rows;
  };
  auto queryRows = [&](int rows, int queries) {
    // At 19 or 21 tiles the last query processes four rows per
    // query tile. Count incomplete groups independently per slice.
    if (kernels.back().oddTail) return (qt-1)*2*rowGroups(2) + 4*rowGroups(4);
    return rowGroups(rows)*rows*queries;
  };
  // Count one bias map per (block, head, query tile) visited. Spare
  // blocks can cross more than one such boundary on their final rows.
  auto biasBytes = [&](int rows) {
    if (kernels.back().oddTail) {
      // The final 1–64 live query rows use one bias per four input rows.
      const int prefix = (qt-1) * 64;
      return double(n)*2*heads*(prefix*rowGroups(2) + (n-prefix)*rowGroups(4));
    }
    if (kernels.back().layout >= 0) return double(n)*n*2*heads*rowGroups(rows);
    const int pairs = heads*qt, sets = sms/pairs, spare = sms%pairs;
    const int rg = (gridRows+rows-1)/rows;
    const int chunk = std::min(rg/sets, (rg*pairs+2*spare+sms-1)/sms);
    const int left = rg - chunk*sets;
    int maps = sets*pairs;
    for (int j = 0; j < spare && left; ++j) {
      const int lo = j*left*pairs/spare, hi = (j+1)*left*pairs/spare;
      if (hi > lo) maps += (hi-1)/left - lo/left + 1;
    }
    return double(maps)*qt*8192;
  };
  if (token) {
    const double channels = 5.*n*768;
    const int sets = pairedToken ? (qt + 1) / 2 : (qt + tokenR - 1) / tokenR;
    tensor = 2*channels*n/371.6e6;
    hbm = ((compact ? 6 : 8)*channels + 32.*n*n)/1.949e6 + channels*(token8 ? 1 : 2)/1.986e6;
    l2 = (channels*((compact ? 2 : 4)+4*sets) + 160.*n*n)/(78000.*sms);
  } else if (d64) {
    const double sets = triple ? (qt+2)/3 : qt, channels = double(n)*n*256;
    const int last = (n-1) % 64 < 16 ? 16 : 64;
    const int rows64 = triple ? n : (n+1)/2*2;
    const double scores = double(rows64) * 4 * sets*(triple ? 192 : 64) * ((qt-1)*64+last);
    tensor = scores * (64/(gated ? 703.3e6 : 371.6e6) + 72/371.6e6);
    hbm = (channels*(gated ? 5 : 8) + double(n)*n*8)/1.949e6 + channels*(gated ? 1 : 2)/1.986e6;
    l2 = (channels*((gated ? 2 : 4) + (gated ? 3 : 4)*sets) + double(n)*n*(triple ? n : (n+1)/2)*8) / (78000.*sms);
  } else if (kernels.back().layout >= 43 && kernels.back().layout <= 45) {
    const int rows = kernels.back().layout == 43 ? 3 : 4, sets = (qt + 3) / 4;
    const int tail = ((n - 1) % 64 / 16 + 1) * 16;
    const double scores = double((gridRows+rows-1)/rows*rows)*heads*64*qt*((qt-1)*64+tail);
    const double channels = double(gridRows)*n*128;
    tensor = scores * (grid16 ? 72/371.6e6 : 32/703.3e6 + 40/371.6e6);
    hbm = (channels*(grid16 ? 6 : 4)+double(n)*n*8)/1.949e6 + channels*2/1.986e6;
    l2 = (channels*(grid16 ? 2+4*sets : 1+3*sets)+biasBytes(rows))/(78000.*sms);
  } else if (mixed) {
    // Adjacent pairs of query tiles share K/V over two rows each. The
    // last query tile runs over four rows with a single bias plane.
    const int rows2 = (n+1)/2*2, rows4 = (n+3)/4*4;
    const int tail = ((n-1)%64/16 + 1)*16;
    const double scores = double((qt-1)*rows2 + rows4) * heads * 64 * ((qt-1)*64 + tail);
    tensor = scores * (grid16 ? 72/371.6e6 : 32/703.3e6 + 40/371.6e6);
    const double channels = double(n)*n*128;
    hbm = (channels*(grid16 ? 6 : 4) + double(n)*n*8)/1.949e6 + channels*2/1.986e6;
    const int sets = (qt+1)/2;
    const double bias = (qt == 5 ? 200 : qt == 11 ? 212 : 208)*qt*8192.;
    l2 = (channels*(grid16 ? 2+4*sets : 1+3*sets) + bias) / (78000.*112);
  } else if (grid16) {
    const bool paired = pair16 || kernels.back().layout == 2;
    const int rows = keep ? 1 : paired ? 2 : 4;
    // Older paired streams compute both products even for the last singleton.
    const int queries = paired ? (qt + 1) / 2 * 2 : qt;
    const int sets = keep ? 1 : paired ? queries / 2 : qt;
    const int last = (trimmed || n > 640) ? ((n-1)%64/16+1)*16 : !pair16 && (n-1)%64 < 16 ? 16 : 64;
    const double scores = double(queryRows(rows, queries)) * heads * 64 * ((qt-1)*64+last);
    const double channels = double(gridRows)*n*128;
    tensor = scores * 72/371.6e6;
    hbm = (channels*6 + double(n)*n*8)/1.949e6 + channels*2/1.986e6;
    const double bias = !balanced && n <= 640 ? double(blocks)*qt*8192*(4/rows) : biasBytes(rows);
    l2 = (channels*(2+4*sets) + bias) / (78000.*(balanced ? sms : blocks));
  } else if (streamed || stream12) {
    // Report the candidate's geometry. The reference can pair queries.
    const int q = std::abs(kernels.back().layout), rows = 4 / q, sets = (qt+q-1)/q;
    const int tail = kernels.back().streamTail;
    if (tail < 16 || tail > 64 || tail % 16) return 2;
    const double scores = double(queryRows(rows, sets*q)) * heads * 64 * ((qt-1)*64+tail);
    const double channels = double(gridRows)*n*32*heads;
    tensor = scores * (32/703.3e6 + 40/371.6e6);
    hbm = (channels*(4+gated) + double(n)*n*2*heads)/1.949e6 + channels*(gated ? 1 : 2)/1.986e6;
    const double bias = biasBytes(rows);
    l2 = (channels*(1+gated+3*(keep ? 1 : sets)) + bias) / (78000.*sms);
  } else if (flash) {
    const int width = (balanced || trimmed) ? ((n-1)%64/16+1)*16 : wide ? 64 : 16;
    const double scores = double((gridRows+3)/4*4) * 4 * qt*64 * ((qt-1)*64+width);
    tensor = scores * (32/703.3e6 + 40/371.6e6);
    const double channels = double(gridRows)*n*128;
    hbm = (channels*(4+gated) + double(n)*n*8)/1.949e6 + channels*(gated ? 1 : 2)/1.986e6;
    const double bias = balanced ? biasBytes(4) : double(tiles)*qt*8192;
    l2 = (channels*(1+gated+3*qt) + bias) / (78000.*(balanced ? sms : tiles));
  }
  if (gridRows != n) std::printf(" rows=%d", gridRows);
  double launchFloor = 2.07;
#ifdef FLASH_PROBE
  if (!slices.empty()) {
    std::printf(" slice_rows=%d launches=%zu", slices.front().rows, slices.size());
    if (bothSliced) std::printf(" both_sliced");
    launchFloor *= slices.size();
  }
#endif
  const double floor = std::max({tensor, hbm, l2, launchFloor});
  std::printf("  floors(us) tensor=%.1f HBM=%.1f L2=%.1f launch=%.2f", tensor, hbm, l2, launchFloor);
  if (compare) {
    // Check both arms against the first reference run to catch intermittent failures.
    const char* count = std::getenv("TRI90_CHECK_REPEATS");
    const int repeats = count ? std::atoi(count) : 1;
    if (repeats < 1) return 2;
    // Check the first candidate on the CPU. Keep the same snapshot
    // for subsequent checks, returning only the byte offset over PCIe.
    CUmodule checkModule{};
    CUfunction checkFn{};
    CUdeviceptr first{};
    const char* path = std::getenv("TRI90_CHECK_MODULE");
    if (repeats > 1 && path) {
      CK(cuModuleLoad(&checkModule, path));
      CK(cuModuleGetFunction(&checkFn, checkModule, "firstDifference"));
      CK(cuMemAlloc(&first, sizeof(size_t)));
    }
    auto once = [&](Kernel& k) {
      if (trans || fusion || oi) CK(cuMemcpyDtoD(z, original, pairBytes));
      for (auto out : outputs) if (out.ptr != z) CK(cuMemsetD8(out.ptr, 0, out.bytes));
      launch(k);
      CK(cuCtxSynchronize());
    };
    once(kernels[0]);
    std::vector<CUdeviceptr> refs;
    for (auto out : outputs) {
      CUdeviceptr snapshot;
      CK(cuMemAlloc(&snapshot, out.bytes));
      CK(cuMemcpyDtoD(snapshot, out.ptr, out.bytes));
      refs.push_back(snapshot);
    }
    std::vector<unsigned char> a(1 << 20), b(a.size());
    for (int rep = 0; rep < repeats; ++rep) {
      for (int arm = rep == 0 ? 1 : 0; arm < 2; ++arm) {
        once(kernels[arm]);
        for (size_t i = 0; i < outputs.size(); ++i) {
          auto out = outputs[i];
          if (rep && checkFn && out.bytes) {
            static_assert(sizeof(size_t) == 8);
            size_t pos = out.bytes;
            CK(cuMemcpyHtoD(first, &pos, sizeof(pos)));
            void* args[] = {&refs[i], &out.ptr, &out.bytes, &first};
            CK(cuLaunchKernel(checkFn, (out.bytes + 4095) / 4096, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr));
            CK(cuMemcpyDtoH(&pos, first, sizeof(pos)));
            if (pos != out.bytes) {
              std::fprintf(stderr, " %s run %d output %zu differs at byte %zu\n",
                           arm ? "candidate" : "reference", rep + 1, i, pos);
              return 1;
            }
            continue;
          }
          double err = 0, norm = 0;
          float maximum = 0;
          for (size_t pos = 0; pos < out.bytes; pos += a.size()) {
            size_t bytes = std::min(a.size(), out.bytes - pos);
            CK(cuMemcpyDtoH(a.data(), refs[i] + pos, bytes));
            CK(cuMemcpyDtoH(b.data(), out.ptr + pos, bytes));
            if (relative) {
              auto decode = [&](const unsigned char* ptr) {
                return token8 ? readE4M3(*ptr) : readHalf(ptr);
              };
              for (size_t j = 0; j < bytes; j += token8 ? 1 : 2) {
                const float value = decode(a.data() + j);
                const float diff = value - decode(b.data() + j);
                if (!std::isfinite(diff)) return 1;
                err += diff * diff;
                norm += value * value;
                maximum = std::max(maximum, std::abs(diff));
              }
            } else if (std::memcmp(a.data(), b.data(), bytes)) {
              auto diff = std::mismatch(a.begin(), a.begin() + bytes, b.begin());
              std::fprintf(stderr, " %s run %d output %zu differs at byte %zu\n",
                           arm ? "candidate" : "reference", rep + 1, i, pos + (diff.first - a.begin()));
              return 1;
            }
          }
          if (relative) {
            if (!(norm > 0)) return 1;
            std::printf(" relL2 %.7f max %.6f", std::sqrt(err/norm), maximum);
          }
        }
      }
    }
    if (checkFn) {
      CK(cuMemFree(first));
      CK(cuModuleUnload(checkModule));
    }
    for (auto ref : refs) CK(cuMemFree(ref));
    if (repeats > 1) std::printf(" checks/arm=%d", repeats);
    if (!relative) std::printf(" byte-identical");
  }
  // Check for a median split across clock states using all timed launches.
  if (shortBatches && kernels.size() == 2) {
    double ref = 0, test = 0;
    for (float us : kernels.front().times) ref += us;
    for (float us : kernels.back().times) test += us;
    std::printf(" total_ratio=%.3fx", ref / test);
  }
  float base = 0;
  for (auto& k : kernels) {
    std::sort(k.times.begin(), k.times.end());
    float median = (k.times[mid - 1] + k.times[mid]) * 0.5f;
    std::printf("  %.2f us (%.2fx floor)", median, median / floor);
    if (!k.millijoules.empty()) {
      auto& mj = k.millijoules;
      std::sort(mj.begin(), mj.end());
      std::printf(" %.3f mJ", (mj[2] + mj[3]) * .5);
    }
    if (base) std::printf("  %.3fx", base / median);
    base = median;
    CK(cuModuleUnload(k.mod));
  }
  std::puts("");
  CK(cuDevicePrimaryCtxRelease(dev));
}
