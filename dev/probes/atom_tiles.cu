// Compare 64-row and transposed 80- or 96-column atom blocks. See atom_tiles.sh.
// Paths 0/1 use pre-normalized/residual QKV. Paths 2/3 and 4/5 use FFN without/with
// the attention projection. Odd FFN paths defer the residual addition.
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cstdint>
#include <algorithm>
#include <array>
#include <vector>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#define CK(op)                                                          \
  do {                                                                  \
    cudaError_t e = (op);                                               \
    if (e != cudaSuccess) {                                             \
      fprintf(stderr, "line %d %s\n", __LINE__, cudaGetErrorString(e)); \
      exit(2);                                                          \
    }                                                                   \
  } while (0)
#define LF_TLS thread_local
#define lfExit exit
[[maybe_unused]] constexpr float LOG2E = 1.4426950408889634f;
cudaStream_t STREAM;
bool fp8;
bool hopperKernels() { return true; }
bool fp8TriHopper() { return fp8; }
int h90TriMin() { return 64; }
int h90Min() { return 64; }
template <class K>
void smemAttrNamed(K k, size_t bytes, const char*) {
  CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
}
namespace ptc {
const half* kMajor(const half* w, int, int) { return w; }
}  // namespace ptc
#include "helpers.cuh"
template <class T>
T* alloc(size_t n, float scale = 0, float offset = 0) {
  T* p;
  CK(cudaMalloc(&p, n * sizeof(T)));
  if (scale == 0) {
    CK(cudaMemset(p, 0, n * sizeof(T)));
    return p;
  }
  std::vector<T> host(std::min<size_t>(n, 524287));
  static unsigned x = 8191;
  for (auto& val : host) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    val = T(offset + float(int(x)) / 2147483648.f * scale);
  }
  CK(cudaMemcpy(p, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
  for (size_t j = host.size(); j < n; j *= 2)
    CK(cudaMemcpy(p + j, p, std::min(j, n - j) * sizeof(T), cudaMemcpyDeviceToDevice));
  return p;
}
size_t diff(void* a, void* b, size_t bytes) {
  size_t d = 0;
  std::vector<uint8_t> x(1 << 20), y(x.size());
  for (size_t off = 0; off < bytes; off += x.size()) {
    size_t m = std::min(bytes - off, x.size());
    CK(cudaMemcpy(x.data(), (char*)a + off, m, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(y.data(), (char*)b + off, m, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < m; i++) d += x[i] != y[i];
  }
  return d;
}
#include <map>
#include <functional>
std::vector<std::function<void()>> FORGET_HOOKS;
template <class T>
T* wpool(size_t n) {
  return alloc<T>(n);
}
bool arm;
int tileMode = 1;
#define LF_TRI90 1
#include <ln.cuh>
// Reference for the deferred decoder projection. The mask is applied
// later by maskLnProject3K so checking the unmasked sum matters.
__global__ void finishReference(float* a, const half* y, const float* gate, int q1, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) a[i] += __half2float(y[i]) * gate[i % (128 * q1)];
}

int main(int argc, char** argv) {
  CK(cudaStreamCreateWithFlags(&STREAM, cudaStreamDefault));
  if (argc != 2) return 2;
  if (const char* mode = getenv("ATOM_TILE")) tileMode = atoi(mode);
  if (tileMode != 1 && tileMode != 80 && tileMode != 96) return 2;
  int split = getenv("ATOM_SPLIT") ? atoi(getenv("ATOM_SPLIT")) : 0;
  long a = strtol(argv[1], nullptr, 10);
  if (a < 64 || a > 1048576) return 2;
  int A = a, q1 = A / 5, H = 256;
  const char* group = getenv("ATOM_GROUP");
  const bool twoQ = group && (!strcmp(group, "qkv2") || !strcmp(group, "qkv2t"));
  if (twoQ && !affn90::groupAtomTiles(A, q1, 1)) return 2;
  bool transposed = group && (!strcmp(group, "aligned") || !strcmp(group, "stripe") || !strcmp(group, "tail") ||
                               !strcmp(group, "offset") || !strcmp(group, "combined") || !strcmp(group, "transposed") || !strcmp(group, "bundle"));
  if (transposed && !affn90::atomTile(A, 1)) return 2;
  if (group && *group) {
    int unit = twoQ || transposed || !strcmp(group, "partial") ? 5 : 320;
    if (A % unit) {
      fprintf(stderr, "ATOM_GROUP needs a multiple of %d rows across five samples\n", unit);
      return 2;
    }
    tileMode = 0;
  }
  const bool chain = getenv("ATOM_CHAIN") && atoi(getenv("ATOM_CHAIN"));
  const bool carry = getenv("ATOM_CARRY80") && atoi(getenv("ATOM_CARRY80"));
  const bool ffnOnly = getenv("ATOM_FFN_REF") && *getenv("ATOM_FFN_REF");
  const bool finish = getenv("ATOM_FINISH") && atoi(getenv("ATOM_FINISH"));
  if (finish && (!chain || carry || A != 5 * q1 || q1 % 32)) return 2;
  if (carry && !chain) return 2;
  if (chain) {
    if (group || split || tileMode != 1 || (!affn90::groupAtomTiles(A, q1, 1) &&
        !((finish || ffnOnly) && affn90::atomTile(A, 1) == 80))) return 2;
    tileMode = 0;
    if (ffnOnly) {
      if (!carry || q1 % 32 || A != 5 * q1 ||
          !(affn90::atomTile(A, 1) == 80 || affn90::savesAtomWave(A, q1))) return 2;
      affn90::finishAtoms = true;
    }
    group = ffnOnly ? "ffn80" : carry ? "carry80" : "chain";
  }
  const bool check = getenv("ATOM_CHECK") && atoi(getenv("ATOM_CHECK"));
  if (check && (chain || split || group || A % 5)) return 2;
  const bool separate = check || !tileMode;
  int rotate = check || (!tileMode && getenv("ATOM_ROTATE") && atoi(getenv("ATOM_ROTATE"))) ? 6 : 1;
  size_t N = A * 128, cond = size_t(q1) * 128;
  size_t pool = std::max(N, cond * rotate);
  auto w = alloc<half>(128 * 128, .05), w1 = alloc<half>(128 * H * 2, .05), w2 = alloc<half>(128 * H, .05);
  // Packing is cached by the up-projection pointer. Attention adds a leading weight tile.
  auto wAtt = alloc<half>(128 * H * 2, .05);
  auto x = alloc<float>(N, 1), g = alloc<float>(pool, .4), s = alloc<float>(pool, .1, 1),
       b = alloc<float>(pool, .1), m = alloc<float>(A, .1, 1);
  auto y = alloc<half>(N * rotate, 1);
  // Separate conditioning arrays for the locality comparison.
  auto ks = !separate ? g : alloc<float>(cond * rotate, .1, 1);
  auto kb = !separate ? s : alloc<float>(cond * rotate, .1);
  auto tg = !separate ? g : alloc<float>(cond * rotate, .4);
  auto xk = !separate ? y : alloc<half>(N * rotate, 1);
  struct Buf {
    float* act;
    half *q, *v;
  };
  Buf z[2];
  for (auto& r : z) r = {alloc<float>(N), alloc<half>(N * 2), alloc<half>(N * 2)};
  cudaEvent_t t0, t1;
  CK(cudaEventCreate(&t0));
  CK(cudaEventCreate(&t1));
  auto prev = chain ? alloc<half>(N) : nullptr;
  if (finish) {
    half* aggregate = alloc<half>(N);
    for (int path = 0; path < 4; ++path) {
      const bool decoder = path >= 2;
      const float* mask = (path & 1) ? m : nullptr;
      for (int f : {0, 1}) {
        affn90::carry80 = true;
        affn90::finishAtoms = f;
        auto act = z[f].act;
        CK(cudaMemcpyAsync(act, x, 4 * N, cudaMemcpyDeviceToDevice, STREAM));
        for (int i = 0; i < rotate; ++i) {
          size_t off = i * cond;
          bool folded = false;
          affn90::runLn(act, y + i * N, g + off, s + off, b + off, decoder ? prev : nullptr,
                        w, wAtt, w2, tg + off, decoder ? nullptr : mask, A, q1, H, 1e-5, false,
                        f && decoder ? &folded : nullptr, mask, decoder, f && !decoder ? aggregate : nullptr);
          if (folded != bool(f && decoder)) return 3;
          if (!f && decoder)
            finishReference<<<(N + 255) / 256, 256, 0, STREAM>>>(act, prev, tg + off, q1, N);
        }
      }
      CK(cudaStreamSynchronize(STREAM));
      size_t errors = diff(z[0].act, z[1].act, N * 4);
      if (!decoder) {
        std::vector<float> full(N);
        std::vector<half> packed(N);
        CK(cudaMemcpy(full.data(), z[0].act, N * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(packed.data(), aggregate, N * sizeof(half), cudaMemcpyDeviceToHost));
        for (size_t j = 0; j < N; ++j) {
          const half expected = __float2half_rn(full[j]);
          errors += memcmp(&packed[j], &expected, sizeof(half)) != 0;
        }
      }
      printf("A=%d path=%d diff=%zu\n", A, path, errors);
      if (errors) return 1;
    }
    return 0;
  }
  for (int path = 0; path < (check || twoQ ? 8 : carry ? 4 : split || chain ? 2 : 6); path++) {
    if (twoQ && path >= 2 && path < 6) continue;
    auto run = [&](int f, int i) {
      size_t off = (i % rotate) * cond, row = (i % rotate) * N;
      arm = f;
      auto r = z[f];
      if (chain) {
        // In carry mode compare against the production 64-row residual
        // update. Paths 2 and 3 exercise the final, unrounded update.
        affn90::carry80 = carry && (ffnOnly || f);
        const float* mask = (path & 1) ? m : nullptr;
        bool folded = false;
        const bool direct = path >= 2;
        affn90::runLn(r.act, y + row, g + off, s + off, b + off, direct ? nullptr : prev,
                      w, wAtt, w2, tg + off, direct ? mask : nullptr, A, q1, H, 1e-5, false,
                      !direct && (carry || f) ? &folded : nullptr, mask);
        if (direct || ffnOnly) return;
        if (folded != bool(carry || f)) exit(2);
        affn90::runQkvLn(r.act, folded ? nullptr : prev, tg + off, mask, s + off, b + off, ks + off, kb + off,
                         y + row, xk + row, r.q, r.v, w, w1, w1 + 128 * 128, w2, A, q1, 1e-5, false);
      } else if (path < 2 || path >= 6)
        // The extra check paths cover an unmasked update and no update.
        affn90::runQkvLn(r.act, path == 7 ? nullptr : y + row, g + off, path >= 6 ? nullptr : m,
                         s + off, b + off, ks + off, kb + off, y + row, xk + row,
                         r.q, r.v, w, w1, w1 + 128 * 128, w2, A, q1, 1e-5, path == 0);
      else
        affn90::runLn(r.act, y + row, g + off, s + off, b + off, path % 2 ? r.q : nullptr, path >= 4 ? w : nullptr,
                      path >= 4 ? wAtt : w1, w2, tg + off, m, A, q1, H, 1e-5);
    };
    for (int f : {0, 1}) {
      CK(cudaMemsetAsync(z[f].q, 0, 4 * N, STREAM));
      CK(cudaMemsetAsync(z[f].v, 0, 4 * N, STREAM));
      CK(cudaMemcpyAsync(z[f].act, x, 4 * N, cudaMemcpyDeviceToDevice, STREAM));
      for (int i = 0; i < rotate; i++) run(f, i);
    }
    CK(cudaDeviceSynchronize());
    auto n = diff(z[0].act, z[1].act, N * 4) + diff(z[0].q, z[1].q, N * 4) + diff(z[0].v, z[1].v, N * 4);
    if (!tileMode) printf("group=%s sets=%d ", group, rotate);
    int tile = transposed ? affn90::atomTile(A, 1) : split ? split : (tileMode ? affn90::atomTile(A, tileMode) : 64);
    if (ffnOnly || (carry && affn90::savesAtomWave(A, q1))) tile = 80;
    printf("A=%d tile=%d path=%d diff=%zu ", A, tile, path, n);
    fflush(stdout);
    if (n) {
      puts("mismatch");
      return 1;
    }
    if (check) {
      puts("match");
      continue;
    }
    cudaGraphExec_t ge[2];
    for (int f : {0, 1}) {
      CK(cudaStreamBeginCapture(STREAM, cudaStreamCaptureModeThreadLocal));
      for (int i = 0; i < 40; i++) run(f, i);
      cudaGraph_t graph;
      CK(cudaStreamEndCapture(STREAM, &graph));
      CK(cudaGraphInstantiate(ge + f, graph, 0));
      CK(cudaGraphDestroy(graph));
    }
    std::vector<float> times[2];
    for (int i = 0; i < 160; i++)
      for (int j : {0, 1}) {
        int f = (i & 1) ^ j;
        CK(cudaMemcpyAsync(z[f].act, x, 4 * N, cudaMemcpyDeviceToDevice, STREAM));
        CK(cudaEventRecord(t0, STREAM));
        CK(cudaGraphLaunch(ge[f], STREAM));
        CK(cudaEventRecord(t1, STREAM));
        CK(cudaEventSynchronize(t1));
        float ms;
        CK(cudaEventElapsedTime(&ms, t0, t1));
        if (i >= 100) times[f].push_back(ms * 25);
      }
    for (auto& t : times) std::sort(t.begin(), t.end());
    printf("%.3f -> %.3f us %.3fx\n", times[0][30], times[1][30], times[0][30] / times[1][30]);
    fflush(stdout);
    for (auto handle : ge) CK(cudaGraphExecDestroy(handle));
  }
}
