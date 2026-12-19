// Synthetic steady-state probe. Rotate 24 sets of weights, carrying the
// down projection into the next residual update. No token attention here.
#include <cuda.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <cmath>
#include <type_traits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <tuple>
#include <vector>

#define CK(op) do { cudaError_t e = (op); if (e != cudaSuccess) { \
  fprintf(stderr, "line %d %s\n", __LINE__, cudaGetErrorString(e)); exit(2); } } while (0)
#define LF_TLS
#define lfExit exit
namespace tc5a { inline auto encoder() { return cuTensorMapEncodeTiled; } }
static cudaStream_t STREAM;
static bool hopperKernels() { return true; }
static bool fp8TriHopper() { return true; }
namespace tri90 {
int sms;
int smCount() { return sms; }
float absMaxH(const half*, size_t);
}
static std::vector<void(*)()> FORGET_HOOKS;
template<class T> T* wpool(size_t);
#include "diffpdl.cuh"
#include "upswiglu90.cuh"
#define LF_CHECK_SWIGLU
#include "swigws.cuh"
#undef LF_CHECK_SWIGLU
#include "denoisegemm90.cuh"
#include "outproj90.cuh"
#include "norm.cuh"

// Skip ahead by composing the original LCG's affine map modulo 2^32.
// Preserve the serial sequence across allocations, including zero-scale ones.
__host__ __device__ static unsigned advanceSeed(unsigned state, size_t count) {
  unsigned a = 1664525u, b = 1013904223u;
  for (; count; count >>= 1) {
    if (count & 1) state = a * state + b;
    b *= a + 1;
    a *= a;
  }
  return state;
}

template<class T>
__global__ void initValues(T* data, size_t count, float scale, unsigned seed) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  unsigned state = advanceSeed(seed, i + 1);
  float f = float(int(state >> 16) - 32768) * (scale / 32768.f);
  if constexpr (std::is_same_v<T, uint8_t>) data[i] = __nv_fp8_e4m3(f).__x;
  else data[i] = f;
}

static unsigned seed = 83;
template<class T>
T* init(size_t count, float scale) {
  T* p;
  CK(cudaMalloc(&p, count * sizeof(T)));
  initValues<<<(count + 255) / 256, 256, 0, STREAM>>>(p, count, scale, seed);
  CK(cudaGetLastError());
  seed = advanceSeed(seed, count);
  return p;
}

static void checkBlas(cublasStatus_t status) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    fprintf(stderr, "cuBLAS error %d\n", int(status));
    exit(2);
  }
}

// Use the production cuBLASLt plan for the original FP8 down projection.
template<class T> T* scratch(const char*, size_t bytes) {
  static T* p = nullptr;
  if (bytes > (32u << 20)) exit(2);
  if (!p) CK(cudaMalloc(&p, 32u << 20));
  return p;
}
#define CB(op) checkBlas(op)
#include "lt.cuh"
#undef CB

template<class T>
__global__ void permutePairs(const T* w, T* packed, int k) {
  const int i = blockIdx.x * 256 + threadIdx.x, n = i / k;
  const int dest = (n & ~31) | ((n & 6) << 2) | ((n >> 2) & 6) | (n & 1);
  packed[dest * k + i % k] = w[i];
}

// Convert each block's [K,768] weight matrix to [768,K] for W @ X^T.
__global__ void packWave(const half* w, half* wt, int k) {
  int j = blockIdx.x * 256 + threadIdx.x;
  int base = j / (768 * k) * (768 * k);
  wt[j] = w[base + (j % k) * 768 + (j / k) % 768];
}

// One warp per 16 x 8 result. Read the original, unpermuted weights
// with mma.sync. These tiles are independent of the persistent schedule.
__global__ void referenceUp(const half* x, const half* w, half* out, int rows) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int D = 768, I = 1536;
  const int lane = threadIdx.x % 32, group = lane / 4, pair = (lane % 4) * 2;
  const int row = blockIdx.y * 16 + group;
  const int col = (blockIdx.x * 4 + threadIdx.x / 32) * 8;
  uint32_t acc[2][2] = {};
#pragma unroll 1
  for (int k = 0; k < D; k += 16) {
    auto input = [&](int r, int off) {
      if (r >= rows) return 0u;
      return *reinterpret_cast<const uint32_t*>(x + r * D + k + pair + off);
    };
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      auto weight = [&](int off) {
        const half* b = w + (k + pair + off) * (2 * I) + j * I + col + group;
        return uint32_t(__half_as_ushort(b[0])) | (uint32_t(__half_as_ushort(b[2 * I])) << 16);
      };
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                   "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                   : "+r"(acc[j][0]), "+r"(acc[j][1])
                   : "r"(input(row, 0)), "r"(input(row + 8, 0)),
                     "r"(input(row, 8)), "r"(input(row + 8, 8)),
                     "r"(weight(0)), "r"(weight(8)));
    }
  }
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    if (row + h * 8 >= rows) continue;
    const half2 gate = __halves2half2(__ushort_as_half(acc[0][h]), __ushort_as_half(acc[0][h] >> 16));
    const half2 val = __halves2half2(__ushort_as_half(acc[1][h]), __ushort_as_half(acc[1][h] >> 16));
    const half2 u = __hmul2(gate, __float2half2_rn(0.5f));
    *reinterpret_cast<half2*>(out + (row + h * 8) * I + col + pair) =
        __hmul2(__hfma2(u, h2tanh_approx(u), u), val);
  }
#endif
}

template<bool E8, bool Wide = false>
void bench(FILE* file, int mode = 0) {
  constexpr int D = 768, I = 1536;
  const bool solo = getenv("CHAIN_UP_ONLY") && atoi(getenv("CHAIN_UP_ONLY"));
  const int n = getenv("CHAIN_N") ? atoi(getenv("CHAIN_N")) : 261;
  if (n < 200 || n > 1400) { fprintf(stderr, "expected 200..1400 tokens\n"); exit(2); }
  const int rows = Wide ? (5 * n + 15) / 16 * 16 : 5 * n, len = rows * D;
  const bool direct = Wide && getenv("CHAIN_DIRECT") && atoi(getenv("CHAIN_DIRECT"));
  const bool persistent = getenv("CHAIN_PERSISTENT") && atoi(getenv("CHAIN_PERSISTENT"));
  const int tiles = (rows + 191) / 192;
  if (persistent && (E8 || Wide || !solo || (tiles != 14 && tiles != 21 && tiles != 34))) {
    fprintf(stderr, "CHAIN_PERSISTENT needs isolated 16-bit up with 14, 21 or 34 row tiles\n");
    exit(2);
  }
  const bool longGrid = direct && rows > 33 * 192 && rows <= 34 * 192;
  if (direct && (solo || (!longGrid && (n < 519 || n > 537)))) {
    fprintf(stderr, "direct projection comparison expects a full chain at 519..537 or 1268..1305 tokens\n");
    exit(2);
  }
  const bool quad = E8 && (direct || (solo && getenv("CHAIN_QUAD") && atoi(getenv("CHAIN_QUAD"))));
  const bool shortWave = Wide && rows >= (E8 ? 1232 : 1280) && rows <= 7 * 192;
  const bool ct = Wide ? shortWave || rows > 18 * 144 : getenv("CHAIN_CT") && atoi(getenv("CHAIN_CT"));
  if (Wide && !direct && !shortWave && (E8 || !(ct ? rows <= 14 * 192 : rows > 18 * 104 && rows <= 19 * 104))) {
    fprintf(stderr, E8 ? "FP8 wave comparison expects 244..268 tokens\n" :
                    "wave comparison expects 253..268, 375..393 or 519..537 tokens\n");
    exit(2);
  }
  constexpr int blocks = 24, ldg = 48 * D, lds = 96 * D, reps = Wide ? 16 : 40;
  using T = std::conditional_t<E8, uint8_t, half>;
  // Start both layouts from the same raw half weights and exercise
  // production packing outside the timed graph.
  constexpr int size = 2 * D * I;
  auto raw = init<half>(blocks * size, 1.f / 32);
  T* up;
  CK(cudaMalloc(&up, blocks * size * sizeof(T)));
  for (int j = 0; j < blocks * size; j += size) {
    if constexpr (E8)
      upsw90::packUpW8K<<<size / 256, 256, 0, STREAM>>>(raw + j, up + j, 256.f, D, I, 2, ct && !quad, quad);
    else
      upsw90::packUpW16K<<<size / 256, 256, 0, STREAM>>>(raw + j, up + j, D, I, 2, ct, direct || persistent);
  }
  if (!persistent) CK(cudaFree(raw));
  auto down = init<T>(blocks * D * I, E8 ? 8.f : 1.f / 32);
  cublasHandle_t handle{};
  half *wo = nullptr, *ot = nullptr, *dt = nullptr;
  T* out8 = nullptr;
  if constexpr (Wide && E8) out8 = init<T>(blocks * D * D, 8.f);
  if constexpr (Wide && !E8) {
    checkBlas(cublasCreate(&handle));
    checkBlas(cublasSetStream(handle, STREAM));
    wo = init<half>(blocks * D * D, 1.f / 32);
    CK(cudaMalloc(&ot, blocks * D * D * sizeof(half)));
    CK(cudaMalloc(&dt, blocks * D * I * sizeof(half)));
    packWave<<<blocks * D * D / 256, 256, 0, STREAM>>>(wo, ot, D);
    packWave<<<blocks * D * I / 256, 256, 0, STREAM>>>(down, dt, I);
  }
  T *outPerm = nullptr, *downPerm = nullptr;
  if (direct) {
    auto pack = [&](T* w, T*& dest, int k) {
      CK(cudaMalloc(&dest, blocks * D * k * sizeof(T)));
      permutePairs<<<blocks * D * k / 256, 256, 0, STREAM>>>(w, dest, k);
    };
    if constexpr (E8) {
      pack(out8, outPerm, D);
      pack(down, downPerm, I);
    } else {
      pack(ot, outPerm, D);
      pack(dt, downPerm, I);
    }
  }
  auto x = init<T>(len, solo ? (E8 ? 24.f : 1.5f) : 0.f), z = init<T>(len * 2, 0);
  auto y = init<half>(len, 0), gate = init<half>(n * ldg, 2), affine = init<half>(n * lds, 2);
  auto act = init<float>(len, 0), initial = init<float>(len, 2);
  auto upProject = [&](int i) {
    if constexpr (E8) {
      if (quad) dgemm90::launchTokenUp8(x, up + i * size, z, rows, 1.f / 4096, 4.f);
      else if (ct) upsw90::runCt(x, up + i * size, z, rows, 1.f / 4096, 4.f);
      else upsw90::launchPers<128, 4>(x, up + i * 2 * D * I, z, rows, D, I, 1.f / 4096, 4.f);
    } else {
      if (direct || persistent) dgemm90::launchTokenProduct<true>(x, up + i * size, z, rows);
      else if (ct) upsw90::runCt(x, up + i * size, z, rows);
      else upsw90::launchPersF16<128, 4>(x, up + i * 2 * D * I, z, rows, D, I);
    }
  };
  auto run = [&] {
    const bool pipeline = direct ? (!E8 && !longGrid) : !Wide || shortWave || mode;
    diffpdl::Scope overlap(!solo && pipeline);
    for (int i = 0; i < blocks; ++i) {
      auto norm = [&](int r) {
        half* scale = affine + 2 * r * D;
#ifdef CHECK_RESIDUAL_L2
        if (getenv("CHAIN_RETAIN") && atoi(getenv("CHAIN_RETAIN"))) {
          auto retained = gatedAddAdaLnSamplesK<false, false, E8, true, float, false, RetainedTokenState>;
          diffpdl::launch(diffpdl::Norm, retained, dim3(5, n), 96, 0, static_cast<const unsigned*>(nullptr),
                          RetainedTokenState{act}, y, gate + r * D, ldg, scale, scale + D, lds,
                          reinterpret_cast<half*>(x), n, nullptr, nullptr, nullptr, nullptr, nullptr, E8 ? 16.f : 0.f);
          return;
        }
#endif
        auto kernel = !pipeline ? gatedAddAdaLnSamplesK<false, false, E8>
                                    : gatedAddAdaLnSamplesK<false, false, E8, true>;
        diffpdl::launch(diffpdl::Norm, kernel, dim3(5, n), 96, 0, static_cast<const unsigned*>(nullptr), act, y, gate + r * D, ldg,
            scale, scale + D, lds, reinterpret_cast<half*>(x), n, nullptr, nullptr, nullptr,
            nullptr, nullptr, E8 ? 16.f : 0.f);
      };
      auto project = [&](auto width, half* in, half* w, half* wt, bool wave) {
        constexpr int K = decltype(width)::value;
        if (shortWave) {
          // Keep the same PDL overlap on both arms. Mode bits select
          // the fixed-K attention output (1) and down projection (2).
          if (wave) dgemm90::launchWave<152, K>(in, wt + i * D * K, y, rows);
          else dgemm90::launchF16Ct<1, 152, 8, 1>(in, wt + i * D * K, y, rows, D, K);
        } else if (wave) {
          if (ct) dgemm90::launchWave<144, K>(in, wt + i * D * K, y, rows);
          else dgemm90::launchWave<104, K>(in, wt + i * D * K, y, rows);
        } else {
          const float one = 1, zero = 0;
          checkBlas(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, D, rows, K,
              &one, w + i * D * K, CUDA_R_16F, D, in, CUDA_R_16F, K, &zero, y, CUDA_R_16F, D,
              CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
      };
      if (!solo) norm(2 * i);
      if (direct) {
        auto compare = [&](auto width, T* in, T* perm, bool useDirect) {
          constexpr int K = decltype(width)::value;
          const int offset = i * D * K;
          if (longGrid) {
            // Force the direct kernel even where the host prefers cuBLAS.
            if constexpr (E8) {
              if constexpr (K == D) {
                if (useDirect) {
                  dgemm90::launchLongDirect<D>(in, perm + offset, y, rows, 1.f / 1024);
                  return;
                }
              }
              fp8GemmTN(D, rows, K, 1.f / 1024, (K == D ? out8 : down) + offset,
                        K, 0, in, K, 0, y, D, 0, 1, CUDA_R_16F);
            } else if (useDirect) {
              dgemm90::launchLongDirect<K>(in, perm + offset, y, rows);
            } else {
              project(width, in, K == D ? wo : down, nullptr, false);
            }
          } else if (useDirect) {
            dgemm90::launchDirect<K>(in, perm + offset, y, rows, E8 ? 1.f / 1024 : 1.f);
          } else if constexpr (!E8) {
            dgemm90::launchWave<144, K>(in, (K == D ? ot : dt) + offset, y, rows);
          } else if constexpr (K == D) {
            outproj90::launch<2, 152, true>(in, out8 + offset, y, rows, 1.f / 1024);
          } else {
            fp8GemmTN(D, rows, K, 1.f / 1024, down + offset, K, 0, in, K, 0, y, D, 0, 1, CUDA_R_16F);
          }
        };
        compare(std::integral_constant<int, D>{}, x, outPerm, mode & 1);
        norm(2 * i + 1);
        upProject(i);
        compare(std::integral_constant<int, I>{}, z, downPerm, mode & 2);
        continue;
      }
      if constexpr (Wide && E8) {
        if (!solo) {
          auto w = out8 + i * D * D;
          if (mode & 1) dgemm90::launchWave8<D>(x, w, y, rows, 1.f / 1024);
          else dgemm90::launchFp8Ct<192, 6>(x, w, y, rows, D, D, 1.f / 1024);
          norm(2 * i + 1);
        }
      } else if constexpr (Wide) {
        if (!solo) project(std::integral_constant<int, D>{}, x, wo, ot, mode & 1);
        if (!solo) norm(2 * i + 1);
      }
      upProject(i);
      if (solo) continue;
      if constexpr (E8) {
        auto w = down + i * D * I;
        if (Wide && (mode & 2)) dgemm90::launchWave8<I>(z, w, y, rows, 1.f / 1024);
        else dgemm90::launchFp8Ct<192, 6>(z, w, y, rows, D, I, 1.f / 1024);
      } else {
        if constexpr (Wide) project(std::integral_constant<int, I>{}, z, down, dt, mode & 2);
        else dgemm90::launchF16Ct<1, 152, 8, 1>(z, down + i * D * I, y, rows, D, I);
      }
    }
  };
  // Warm up descriptor caches and replay the block sequence just as
  // denoiseStep does. Stream submission alone has different launch gaps.
  run();
  CK(cudaStreamSynchronize(STREAM));
  cudaGraph_t graph;
  cudaGraphExec_t exec;
  CK(cudaStreamBeginCapture(STREAM, cudaStreamCaptureModeThreadLocal));
  run();
  CK(cudaStreamEndCapture(STREAM, &graph));
  CK(cudaGraphInstantiate(&exec, graph, 0));
  CK(cudaGraphDestroy(graph));
  cudaEvent_t start, stop;
  CK(cudaEventCreate(&start));
  CK(cudaEventCreate(&stop));
  std::vector<T> timedLast;
  std::vector<float> times;
  for (int j = 0; j < 13; ++j) {
    CK(cudaMemcpyAsync(act, initial, len * sizeof(float), cudaMemcpyDeviceToDevice, STREAM));
    CK(cudaMemsetAsync(y, 0, len * sizeof(half), STREAM));
    CK(cudaEventRecord(start, STREAM));
    for (int r = 0; r < reps; ++r) CK(cudaGraphLaunch(exec, STREAM));
    CK(cudaEventRecord(stop, STREAM));
    CK(cudaEventSynchronize(stop));
    float ms;
    CK(cudaEventElapsedTime(&ms, start, stop));
    if (j >= 4) times.push_back(ms * 1000 / (blocks * reps));
    if (solo) {
      std::vector<T> output(2 * len);
      CK(cudaMemcpy(output.data(), z, output.size() * sizeof(T), cudaMemcpyDeviceToHost));
      if (persistent) {
        if (j == 0) timedLast = output;
        else if (memcmp(timedLast.data(), output.data(), output.size() * sizeof(T))) {
          fprintf(stderr, "SwiGLU graph changed across repeats at %d rows\n", rows);
          exit(3);
        }
      }
      if (fwrite(output.data(), sizeof(T), output.size(), file) != output.size()) exit(4);
      continue;
    }
    std::vector<float> result(len);
    CK(cudaMemcpy(result.data(), act, len * sizeof(float), cudaMemcpyDeviceToHost));
    for (float v : result) if (!std::isfinite(v)) exit(3);
    if (fwrite(result.data(), sizeof(float), len, file) != len) exit(4);
  }
  CK(cudaGraphExecDestroy(exec));
  if (solo) {
    // All timed launches reuse z. Check each weight set separately as well.
    std::vector<T> output(2 * len);
    half* ref = nullptr;
    std::vector<half> expected;
    if (persistent) {
      expected.resize(2 * len);
      CK(cudaMalloc(&ref, expected.size() * sizeof(half)));
    }
    for (int i = 0; i < blocks; ++i) {
      upProject(i);
      if constexpr (!E8) if (persistent) {
        referenceUp<<<dim3(I / 32, (rows + 15) / 16), 128, 0, STREAM>>>(x, raw + i * size, ref, rows);
        CK(cudaMemcpyAsync(expected.data(), ref, expected.size() * sizeof(half), cudaMemcpyDeviceToHost, STREAM));
      }
      CK(cudaMemcpyAsync(output.data(), z, output.size() * sizeof(T), cudaMemcpyDeviceToHost, STREAM));
      CK(cudaStreamSynchronize(STREAM));
      if (persistent && (memcmp(expected.data(), output.data(), expected.size() * sizeof(half)) ||
                         (i == blocks - 1 && memcmp(expected.data(), timedLast.data(), expected.size() * sizeof(half))))) {
        fprintf(stderr, "SwiGLU mismatch at %d rows, block %d\n", rows, i);
        exit(3);
      }
      if (fwrite(output.data(), sizeof(T), output.size(), file) != output.size()) exit(4);
    }
    if (persistent) {
      CK(cudaFree(ref));
      CK(cudaFree(raw));
    }
  }
  std::sort(times.begin(), times.end());
  if constexpr (Wide) {
    if constexpr (!E8) checkBlas(cublasDestroy(handle));
    printf("wave mode %d ", mode);
  }
  if (solo) printf("up only (PDL off) ");
  printf("%d tokens %s ", n, persistent ? "persistent" : quad ? "quad" : ct ? (E8 ? "short" : "transposed") : "original");
  printf("%d-bit mask %d median %.3f us/%s [%.3f, %.3f]\n",
         E8 ? 8 : 16, diffpdl::mask(), times[4], solo ? "up" : "chain", times.front(), times.back());
}

// Compare both short grids and the persistent two-, three- and
// five-wave grids against the original layout with identical raw weights.
// Include every eligible five-sample length and padded half row count.
template<bool E8, bool WS = false>
static void checkPersistentUp() {
  using T = std::conditional_t<E8, uint8_t, half>;
  constexpr int D = 768, I = 1536, W = D * 2 * I, rows = (WS ? 37 : 34) * 192;
  auto x = init<T>(rows * D, E8 ? 24.f : 1.5f);
  auto raw = init<half>(W, 1.f / 32);
  T *gate8, *gate32 = nullptr, *reference, *candidate;
  CK(cudaMalloc(&gate8, W * sizeof(T)));
  if constexpr (E8) CK(cudaMalloc(&gate32, W * sizeof(T)));
  CK(cudaMalloc(&reference, (rows + 16) * I * sizeof(T)));
  CK(cudaMalloc(&candidate, (rows + 16) * I * sizeof(T)));
  if constexpr (E8) {
    upsw90::packUpW8K<<<W / 256, 256, 0, STREAM>>>(raw, gate32, 256.f, D, I);
  } else if constexpr (WS) {
    upsw90::permuteUpK<<<W / 256, 256, 0, STREAM>>>(raw, gate8);
  } else {
    upsw90::packUpW16K<<<W / 256, 256, 0, STREAM>>>(raw, gate8, D, I, 2, true, true);
  }
  std::vector<T> a((rows + 16) * I), b(a.size());
  // Cover every multiple of 16 through the complete 192-row tile.
  // Include all row tile counts selected through 1,400 tokens.
  for (int tiles = 7; tiles <= rows / 192; ++tiles) {
    if constexpr (WS) {
      if (tiles <= 8 || 4 * ((tiles * 12 + 113) / 114) > 3 * ((tiles * 16 + 113) / 114)) continue;
    } else if (tiles != 7 && tiles != 14 && tiles != 21 && tiles != 34) continue;
    if constexpr (E8) {
      if (tiles <= 14)
        upsw90::packUpW8K<<<W / 256, 256, 0, STREAM>>>(raw, gate8, 256.f, D, I, 2, tiles == 7, tiles != 7);
    }
    constexpr int step = E8 ? 5 : 16;
    int checked = 0;
    const int first = tiles == 7 ? (E8 ? 8 * 152 : 1280 - step) : (tiles - 1) * 192;
    for (int m = (first / step + 1) * step; m <= tiles * 192; m += step) {
      ++checked;
      size_t bytes = (m + 16) * I * sizeof(T);
      CK(cudaMemsetAsync(reference, 0, bytes, STREAM));
      CK(cudaMemsetAsync(candidate, 0, bytes, STREAM));
      CK(cudaMemsetAsync(candidate, 0xff, m * I * sizeof(T), STREAM));
      if constexpr (E8) {
        upsw90::launchPers<128, 4>(x, gate32, reference, m, D, I, 1.f / 4096, 4.f);
        if (tiles == 7) upsw90::runCt(x, gate8, candidate, m, 1.f / 4096, 4.f);
        else dgemm90::launchTokenUp8(x, gate8, candidate, m, 1.f / 4096, 4.f);
      } else {
        referenceUp<<<dim3(I / 32, m / 16), 128, 0, STREAM>>>(x, raw, reference, m);
        if constexpr (WS) upsw90::runF16_192x256(x, gate8, candidate, m);
        else dgemm90::launchTokenProduct<true>(x, gate8, candidate, m);
      }
      CK(cudaStreamSynchronize(STREAM));
      CK(cudaMemcpy(a.data(), reference, bytes, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(b.data(), candidate, bytes, cudaMemcpyDeviceToHost));
      const unsigned char* guard = reinterpret_cast<const unsigned char*>(b.data() + m * I);
      if (memcmp(a.data(), b.data(), bytes) ||
          std::any_of(guard, guard + 16 * I * sizeof(T), [](unsigned char v) { return v != 0; })) {
        fprintf(stderr, "SwiGLU mismatch at %d rows\n", m);
        exit(3);
      }
    }
    printf("%d-bit SwiGLU %d tiles, all %d row counts matched\n", E8 ? 8 : 16, tiles, checked);
  }
  CK(cudaFree(raw));
  for (T* p : {x, gate8, gate32, reference, candidate}) CK(cudaFree(p));
}

#ifdef CHECK_STREAM_UP
#include "stream_up.cuh"
#endif
#ifdef CHECK_WIDE_QKV
#include "wide_qkv.cuh"
#endif

#ifdef CHECK_SHORT_FFN
#include "short_ffn.cuh"
#endif

int main(int argc, char** argv) {
  const bool checkUp = argc == 2 && !strcmp(argv[1], "check-up");
#ifdef CHECK_SHORT_FFN
  const bool shortFfn = argc == 2 && !strcmp(argv[1], "short-ffn");
#else
  const bool shortFfn = false;
#endif
  if (!checkUp && !shortFfn && argc != 3) return 2;
  CK(cudaStreamCreate(&STREAM));
  CK(cudaDeviceGetAttribute(&tri90::sms, cudaDevAttrMultiProcessorCount, 0));
  if (tri90::sms != 114) { fprintf(stderr, "requires 114 SMs\n"); return 2; }
#ifdef CHECK_SHORT_FFN
  if (shortFfn) return checkShortFfn();
#endif
#ifdef CHECK_WIDE_QKV
  if (!strcmp(argv[1], "wide-qkv")) return checkWide(atoi(argv[2]));
#endif
#ifdef CHECK_STREAM_UP
  if (!strcmp(argv[1], "stream-up")) return checkStream<false>(atoi(argv[2])) || checkStream<true>(atoi(argv[2]));
#endif
  if (checkUp) { checkPersistentUp<false>(); checkPersistentUp<true>(); checkPersistentUp<false, true>(); return 0; }
  FILE* file = fopen(argv[2], "wb");
  if (!file) return 4;
  const int wave = getenv("CHAIN_WAVE") ? atoi(getenv("CHAIN_WAVE")) : 0;
  if (wave == 8) bench<true, true>(file, atoi(argv[1]));
  else if (wave) bench<false, true>(file, atoi(argv[1]));
  else if (atoi(argv[1]) == 8) bench<true>(file);
  else bench<false>(file);
  return fclose(file) ? 4 : 0;
}
