// Standalone host cache/OOM/capture/teardown/OVF_HOLD discriminator test for
// ef2triout89host.cuh and ef2trans89pchost.cuh (no GPU required).
// Build (against CUDA headers):
//   g++ -std=c++17 -O2 -I/usr/local/cuda/include -Ief2/src ef2/test_ef2sm89host.cpp -o /tmp/test_ef2sm89host && /tmp/test_ef2sm89host
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#define LF_EF2_TRIOUT89 1
#define LF_EF2_TRANS89_PC 1
#define LF_EF2_MAIN_TU 1
#define LF_TLS thread_local

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include "ef2triout89.h"
#include "ef2trans89pc.h"

// Mock CUDA runtime + ef2 host environment (scoped to this standalone test binary).
namespace mock {
struct CudaErr : std::runtime_error {
  cudaError_t code;
  explicit CudaErr(cudaError_t c) : std::runtime_error("cuda error"), code(c) {}
};

static cudaError_t lastErr = cudaSuccess;
static cudaError_t nextMallocErr = cudaSuccess;
static cudaError_t nextPackErr = cudaSuccess;
static bool capturing = false;
static int slabAllocAttempts = 0;
static int ovfAllocAttempts = 0;
static int liveAllocs = 0;
static int fCalls = 0;
static int packTriOutCalls = 0;
static int launchTriOutCalls = 0;
static int packTransCalls = 0;
static int launchTransCalls = 0;

static std::set<void*> allocSet;
static std::map<std::string, std::vector<float>> fWeights;

static void resetCounts() {
  lastErr = cudaSuccess;
  nextMallocErr = cudaSuccess;
  nextPackErr = cudaSuccess;
  capturing = false;
  slabAllocAttempts = 0;
  ovfAllocAttempts = 0;
  fCalls = 0;
  packTriOutCalls = 0;
  launchTriOutCalls = 0;
  packTransCalls = 0;
  launchTransCalls = 0;
}
}  // namespace mock

// Override CUDA runtime calls used by ef2triout89host.cuh and ef2trans89pchost.cuh.
#define cudaGetLastError mock_cudaGetLastError
#define cudaPeekAtLastError mock_cudaPeekAtLastError
#define cudaGetDevice mock_cudaGetDevice
#define cudaMemsetAsync mock_cudaMemsetAsync
#define cudaMemcpyAsync mock_cudaMemcpyAsync
#define cudaStreamSynchronize mock_cudaStreamSynchronize

static cudaError_t mock_cudaGetLastError() {
  cudaError_t e = mock::lastErr;
  mock::lastErr = cudaSuccess;
  return e;
}
static cudaError_t mock_cudaPeekAtLastError() { return mock::lastErr; }
static cudaError_t mock_cudaGetDevice(int* d) { *d = 0; return cudaSuccess; }
static cudaError_t mock_cudaMemsetAsync(void* p, int v, size_t n, cudaStream_t) {
  if (p && n) {
    unsigned char* b = static_cast<unsigned char*>(p);
    for (size_t i = 0; i < n; ++i) b[i] = static_cast<unsigned char>(v);
  }
  return cudaSuccess;
}
static cudaError_t mock_cudaMemcpyAsync(void* dst, const void* src, size_t n, cudaMemcpyKind, cudaStream_t) {
  if (dst && src && n) {
    unsigned char* d = static_cast<unsigned char*>(dst);
    const unsigned char* s = static_cast<const unsigned char*>(src);
    for (size_t i = 0; i < n; ++i) d[i] = s[i];
  }
  return cudaSuccess;
}
static cudaError_t mock_cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }

#define CK(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) throw mock::CudaErr(_e); } while (0)

static cudaStream_t STREAM = nullptr;
static bool PAIR16 = true;
static int ccOf() { return 89; }
static bool fp8Tensor() { return true; }
static bool fitsSmem(size_t) { return true; }
static bool capturingNow() { return mock::capturing; }

struct Entry { char kind = 't'; int64_t devOffset = 0; };
struct Model {
  static constexpr int64_t DROPPED = -1;
  bool has(const std::string&) const { return false; }
  Entry at(const std::string&) const { return Entry{}; }
};
static Model M;
static std::map<std::string, float*> WF;
static std::map<std::string, float*> CONCAT;
static std::vector<std::function<void()>> FORGET_HOOKS;

static void runForgetHooks() {
  for (auto& fn : FORGET_HOOKS) fn();
}

static bool hasW(const std::string& k) {
  if (k.size() > 2 && k[0] == 'f' && k[1] == '/') return mock::fWeights.count(k.substr(2)) > 0;
  return mock::fWeights.count(k) > 0;
}
static const float* F(const std::string& k) {
  ++mock::fCalls;
  return mock::fWeights.at(k).data();
}

template <class T>
static cudaError_t keptMalloc(T** ptr, size_t bytes) {
  const bool isOvf = (bytes == sizeof(unsigned));
  if (isOvf) ++mock::ovfAllocAttempts;
  else ++mock::slabAllocAttempts;
  if (mock::nextMallocErr != cudaSuccess) {
    cudaError_t e = mock::nextMallocErr;
    mock::nextMallocErr = cudaSuccess;
    mock::lastErr = e;
    *ptr = nullptr;
    return e;
  }
  void* p = std::malloc(bytes < 16 ? 16 : bytes);
  mock::allocSet.insert(p);
  ++mock::liveAllocs;
  *ptr = static_cast<T*>(p);
  return cudaSuccess;
}

static cudaError_t lfFree(void* p) {
  if (p) {
    if (mock::allocSet.erase(p) != 1) std::abort();
    --mock::liveAllocs;
    std::free(p);
  }
  return cudaSuccess;
}

struct RectMap { int i0 = 0, J = 0, j0 = 0; size_t size = 0, stride = 0; bool T = false; };

// Stub TU entry points (testing host cache/OOM/capture/OVF_HOLD logic directly).
namespace ef2triout89 {
bool ready() { return true; }
void packWout(const float*, uint8_t*, float*, unsigned*, cudaStream_t) {
  ++mock::packTriOutCalls;
  mock::lastErr = mock::nextPackErr;
  mock::nextPackErr = cudaSuccess;
}
bool launch(const uint8_t*, const float*, const __nv_bfloat16*, const float*, const float*,
            const __nv_fp8_e4m3*, __nv_bfloat16*, int, int, RectDesc, unsigned*, cudaStream_t) {
  ++mock::launchTriOutCalls;
  return true;
}
}  // namespace ef2triout89

namespace ef2tr89pc {
bool ready() { return true; }
void packWeights(const float*, const float*, uint8_t*, float*, uint8_t*, float*, int, unsigned*, cudaStream_t) {
  ++mock::packTransCalls;
  mock::lastErr = mock::nextPackErr;
  mock::nextPackErr = cudaSuccess;
}
bool launch(__nv_bfloat16*, const float*, const float*, const uint8_t*, const float*,
            const uint8_t*, const float*, size_t, int, unsigned*, cudaStream_t) {
  ++mock::launchTransCalls;
  return true;
}
}  // namespace ef2tr89pc

#include "ef2triout89host.cuh"
#include "ef2trans89pchost.cuh"

static void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

static void registerBlock(const std::string& p) {
  mock::fWeights[p + "outputProjection"].assign(256 * 256, 1.f);
  mock::fWeights[p + "transition1"].assign(256 * 128, 1.f);
  mock::fWeights[p + "transition2"].assign(64 * 256, 1.f);
  mock::fWeights[p + "inputLayerNormScale"].assign(256, 1.f);
  mock::fWeights[p + "inputLayerNormOffset"].assign(256, 0.f);
}

static void testTriOutHost() {
  mock::resetCounts();
  alignas(16) __nv_bfloat16 prod[256] = {};
  alignas(16) __nv_fp8_e4m3 t2[256] = {};
  alignas(16) float pair[256] = {};
  float cnS[256] = {}, cnO[256] = {};
  auto call = [&](const std::string& k) {
    return ef2triout89::run(k, prod, cnS, cnO, t2, pair, 16, 16, 256);
  };

  // 1. Warm A
  check(call("blkA."), "triout warm A succeeds");
  check(mock::slabAllocAttempts == 1 && mock::ovfAllocAttempts == 1 && mock::packTriOutCalls == 1 &&
            mock::launchTriOutCalls == 1,
        "triout warm A: 1 slab alloc, 1 ovf alloc, 1 pack, 1 launch");

  // 2. Force only B's slab allocation to fail (OOM), then revisit A and B with unchanged pointers
  mock::nextMallocErr = cudaErrorMemoryAllocation;
  check(!call("blkB."), "triout OOM on B declines");
  check(mock_cudaPeekAtLastError() == cudaSuccess, "triout OOM error cleared");
  check(call("blkA."), "triout revisit A still hits after B OOM");
  check(!call("blkB."), "triout revisit B stays declined without realloc");
  check(mock::slabAllocAttempts == 2 && mock::ovfAllocAttempts == 1 && mock::packTriOutCalls == 1 &&
            mock::launchTriOutCalls == 2,
        "triout after B OOM + revisits: 2 slab attempts, ovf still allocated once, 1 pack total, 2 launches");

  // 3. During capture: A still hits, B and cold C decline without allocating, packing, or calling F()
  const int fBefore = mock::fCalls;
  mock::capturing = true;
  check(call("blkA."), "triout capture: A still hits");
  check(!call("blkB."), "triout capture: B declines");
  check(!call("blkC."), "triout capture: cold C declines");
  mock::capturing = false;
  check(mock::slabAllocAttempts == 2 && mock::ovfAllocAttempts == 1 && mock::packTriOutCalls == 1 &&
            mock::fCalls == fBefore,
        "triout capture: zero slab allocs, zero ovf allocs, zero packs, zero F() calls");
  check(mock::launchTriOutCalls == 3, "triout capture: only A launched");

  // 4. After teardown (FORGET_HOOKS): zero leaked allocs, B is eligible again
  runForgetHooks();
  check(mock::liveAllocs == 0, "triout teardown frees all slabs and ovf");
  check(call("blkB."), "triout post-teardown: B eligible and succeeds");
  check(mock::slabAllocAttempts == 3 && mock::ovfAllocAttempts == 2 && mock::packTriOutCalls == 2 &&
            mock::launchTriOutCalls == 4,
        "triout post-teardown: B and the ovf both re-allocated, packed cleanly");

  // 5. Non-OOM CUDA error is NOT swallowed
  mock::nextMallocErr = cudaErrorInvalidValue;
  bool threwNonOom = false;
  try { (void)call("blkD."); }
  catch (const mock::CudaErr& e) { threwNonOom = (e.code == cudaErrorInvalidValue); }
  check(threwNonOom, "triout non-OOM error surfaces via CK(err)");
  mock::lastErr = cudaSuccess;

  // 6. OVF_HOLD blocks run()
  ef2triout89::OVF_HOLD = true;
  check(!call("blkB."), "triout OVF_HOLD blocks run()");
  ef2triout89::OVF_HOLD = false;

  // A failed pack must release its uncommitted allocation. An eager retry
  // must actually pack the block again, without poisoning the cache.
  const int liveBefore = mock::liveAllocs;
  const int packsBefore = mock::packTriOutCalls;
  mock::nextPackErr = cudaErrorInvalidConfiguration;
  bool packFailed = false;
  try { (void)call("blkD."); }
  catch (const mock::CudaErr& e) { packFailed = (e.code == cudaErrorInvalidConfiguration); }
  check(packFailed && mock::liveAllocs == liveBefore, "triout pack error frees the slab");
  check(call("blkD.") && mock::packTriOutCalls == packsBefore + 2, "triout failed pack is retried");

  runForgetHooks();
  check(mock::liveAllocs == 0, "triout final teardown clean");
  std::printf("ef2triout89 host discriminator PASSED\n");
}

static void testTrans89PcHost() {
  mock::resetCounts();
  alignas(16) float pair[256] = {};
  auto call = [&](const std::string& k) {
    return ef2tr89pc::run(pair, 64, 256, 64, k);
  };

  // 1. Warm A
  check(call("blkA."), "trans89pc warm A succeeds");
  check(mock::slabAllocAttempts == 1 && mock::ovfAllocAttempts == 1 && mock::packTransCalls == 1 &&
            mock::launchTransCalls == 1,
        "trans89pc warm A: 1 slab alloc, 1 ovf alloc, 1 pack, 1 launch");

  // 2. Force only B's slab allocation to fail (OOM), then revisit A and B with unchanged pointers
  mock::nextMallocErr = cudaErrorMemoryAllocation;
  check(!call("blkB."), "trans89pc OOM on B declines");
  check(mock_cudaPeekAtLastError() == cudaSuccess, "trans89pc OOM error cleared");
  check(call("blkA."), "trans89pc revisit A still hits after B OOM");
  check(!call("blkB."), "trans89pc revisit B stays declined without realloc");
  check(mock::slabAllocAttempts == 2 && mock::ovfAllocAttempts == 1 && mock::packTransCalls == 1 &&
            mock::launchTransCalls == 2,
        "trans89pc after B OOM + revisits: 2 slab attempts, ovf still allocated once, 1 pack total, 2 launches");

  // 3. During capture: A still hits, B and cold C decline without allocating, packing, or calling F()
  const int fBefore = mock::fCalls;
  mock::capturing = true;
  check(call("blkA."), "trans89pc capture: A still hits");
  check(!call("blkB."), "trans89pc capture: B declines");
  check(!call("blkC."), "trans89pc capture: cold C declines");
  mock::capturing = false;
  check(mock::slabAllocAttempts == 2 && mock::ovfAllocAttempts == 1 && mock::packTransCalls == 1 &&
            mock::fCalls == fBefore,
        "trans89pc capture: zero slab allocs, zero ovf allocs, zero packs, zero F() calls");
  check(mock::launchTransCalls == 3, "trans89pc capture: only A launched");

  // 4. After teardown (FORGET_HOOKS): zero leaked allocs, B is eligible again
  runForgetHooks();
  check(mock::liveAllocs == 0, "trans89pc teardown frees all slabs and ovf");
  check(call("blkB."), "trans89pc post-teardown: B eligible and succeeds");
  check(mock::slabAllocAttempts == 3 && mock::ovfAllocAttempts == 2 && mock::packTransCalls == 2 &&
            mock::launchTransCalls == 4,
        "trans89pc post-teardown: B and the ovf both re-allocated, packed cleanly");

  // 5. Non-OOM CUDA error is NOT swallowed
  mock::nextMallocErr = cudaErrorInvalidValue;
  bool threwNonOom = false;
  try { (void)call("blkD."); }
  catch (const mock::CudaErr& e) { threwNonOom = (e.code == cudaErrorInvalidValue); }
  check(threwNonOom, "trans89pc non-OOM error surfaces via CK(err)");
  mock::lastErr = cudaSuccess;

  // 6. OVF_HOLD blocks run()
  ef2tr89pc::OVF_HOLD = true;
  check(!call("blkB."), "trans89pc OVF_HOLD blocks run()");
  ef2tr89pc::OVF_HOLD = false;

  // A failed pack must release its uncommitted allocation. An eager retry
  // must actually pack the block again, without poisoning the cache.
  const int liveBefore = mock::liveAllocs;
  const int packsBefore = mock::packTransCalls;
  mock::nextPackErr = cudaErrorInvalidConfiguration;
  bool packFailed = false;
  try { (void)call("blkD."); }
  catch (const mock::CudaErr& e) { packFailed = (e.code == cudaErrorInvalidConfiguration); }
  check(packFailed && mock::liveAllocs == liveBefore, "trans89pc pack error frees the slab");
  check(call("blkD.") && mock::packTransCalls == packsBefore + 2, "trans89pc failed pack is retried");

  runForgetHooks();
  check(mock::liveAllocs == 0, "trans89pc final teardown clean");
  std::printf("ef2trans89pc host discriminator PASSED\n");
}

int main() {
  for (const char* p : {"blkA.", "blkB.", "blkC.", "blkD."}) registerBlock(p);
  testTriOutHost();
  testTrans89PcHost();
  std::printf("ALL ef2 sm_89 host discriminator tests PASSED!\n");
  return 0;
}
