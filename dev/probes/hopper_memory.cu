// H100 inline compression, streaming reads of identical VMM allocations.
// nvcc -O2 -arch=sm_90a -std=c++17 dev/probes/hopper_memory.cu -lcuda -o /tmp/hmem
// Optional argument is a raw binary file. Only aggregate bandwidth is printed.
#include <cuda.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(op) do { auto rc = (op); if (rc) { \
  fprintf(stderr, "line %d, error %d\n", __LINE__, int(rc)); exit(1); } } while (0)

struct Buffer {
  CUdeviceptr ptr{};
  CUmemGenericAllocationHandle handle{};
  size_t size;
  Buffer(CUdevice dev, size_t bytes, bool compress) {
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location = {CU_MEM_LOCATION_TYPE_DEVICE, dev};
    if (compress) prop.allocFlags.compressionType = CU_MEM_ALLOCATION_COMP_GENERIC;
    size_t g;
    CHECK(cuMemGetAllocationGranularity(&g, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    size = ((bytes + g - 1) / g) * g;
    CHECK(cuMemCreate(&handle, size, &prop, 0));
    CUmemAllocationProp actual{};
    CHECK(cuMemGetAllocationPropertiesFromHandle(&actual, handle));
    if (actual.allocFlags.compressionType != prop.allocFlags.compressionType) {
      fprintf(stderr, "driver did not grant requested compression mode\n");
      exit(2);
    }
    CHECK(cuMemAddressReserve(&ptr, size, 0, 0, 0));
    CHECK(cuMemMap(ptr, size, 0, handle, 0));
    CUmemAccessDesc access{prop.location, CU_MEM_ACCESS_FLAGS_PROT_READWRITE};
    CHECK(cuMemSetAccess(ptr, size, &access, 1));
  }
  ~Buffer() {
    CHECK(cuMemUnmap(ptr, size));
    CHECK(cuMemAddressFree(ptr, size));
    CHECK(cuMemRelease(handle));
  }
};

// Distribute nonzero elements uniformly or in groups of 64 half values.
__global__ void fill(half* p, int len, int percent, int group) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < len; i += gridDim.x * blockDim.x) {
    unsigned v = i * 2654435761u;
    unsigned sel = (i / group) * 2246822519u;
    p[i] = (sel >> 16) * 100u < percent * 65536u ? __float2half(0.f)
                                                  : __float2half(float(int(v)) * 0x1p-31f);
  }
}

__global__ void readAll(const uint4* p, int len, unsigned* sink) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned sum = 0;
  for (int i = tid; i < len; i += gridDim.x * blockDim.x) {
    uint4 v = p[i];
    sum += v.x + v.y + v.z + v.w;
  }
  sink[tid] = sum;
}

// A second reader bypasses the checksum's integer additions. Wait for
// all 16 KiB before sampling one word. Compare the full sums separately.
__global__ void readTile(const uint4* p, unsigned* sink) {
  __shared__ __align__(128) uint4 tile[1024];
  __shared__ unsigned long long bar;
  if (threadIdx.x) return;
  unsigned addr = __cvta_generic_to_shared(tile), b = __cvta_generic_to_shared(&bar);
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1; fence.mbarrier_init.release.cluster;"
               :: "r"(b) : "memory");
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 16384;"
               :: "r"(b) : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 16384, [%2];"
               :: "r"(addr), "l"(p + blockIdx.x * 1024), "r"(b) : "memory");
  unsigned done;
  do {
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;"
                 " selp.u32 %0, 1, 0, p; }" : "=r"(done) : "r"(b) : "memory");
  } while (!done);
  sink[blockIdx.x] = tile[0].x;
}

int main(int argc, char** argv) {
  CHECK(cudaFree(nullptr));
  CUdevice dev;
  CHECK(cuCtxGetDevice(&dev));
  int supported;
  CHECK(cuDeviceGetAttribute(&supported, CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED, dev));
  if (!supported) { puts("inline compression unavailable"); return 0; }
  constexpr int bytes = 128 << 20, blocks = 456, threads = 256, reps = 24;
  Buffer plain(dev, bytes, false), compressed(dev, bytes, true);
  unsigned* sink;
  CHECK(cudaMalloc(&sink, blocks * threads * sizeof(unsigned)));
  cudaEvent_t start, stop;
  CHECK(cudaEventCreate(&start));
  CHECK(cudaEventCreate(&stop));
  auto run = [&](const char* name, bool bulk) {
    std::vector<unsigned> a(bulk ? bytes / 16384 : blocks * threads), b(a.size());
    std::vector<float> times[2];
    for (int r = 0; r < 20; ++r) {
      int arm = (r ^ (r >> 1)) & 1;
      auto p = reinterpret_cast<const uint4*>(arm ? compressed.ptr : plain.ptr);
      CHECK(cudaEventRecord(start));
      for (int i = 0; i < reps; ++i) {
        if (bulk) readTile<<<bytes / 16384, 32>>>(p, sink);
        else readAll<<<blocks, threads>>>(p, bytes / 16, sink);
      }
      CHECK(cudaEventRecord(stop));
      CHECK(cudaEventSynchronize(stop));
      float ms;
      CHECK(cudaEventElapsedTime(&ms, start, stop));
      if (r >= 2) times[arm].push_back(ms);
      CHECK(cudaMemcpy((arm ? b : a).data(), sink, a.size() * sizeof(unsigned), cudaMemcpyDeviceToHost));
      if (r && a != b) { fprintf(stderr, "checksum mismatch\n"); exit(3); }
    }
    for (auto& t : times) std::sort(t.begin(), t.end());
    const double scale = bytes * double(reps) / 1e9;
    printf("%s %s %.3f -> %.3f effective TB/s (%.3fx)\n", name, bulk ? "bulk" : "sum",
           scale / times[0][4], scale / times[1][4], times[0][4] / times[1][4]);
  };
  auto measure = [&](const char* name) {
    run(name, false);
    run(name, true);
  };
  if (argc == 2) {
    std::vector<unsigned char> data(bytes);
    FILE* f = fopen(argv[1], "rb");
    if (!f || fread(data.data(), 1, bytes, f) != bytes) return 4;
    fclose(f);
    for (auto p : {plain.ptr, compressed.ptr}) CHECK(cuMemcpyHtoD(p, data.data(), bytes));
    measure("file prefix");
  }
  for (int group : {1, 64}) for (int pct : {0, 10, 50, 90, 100}) {
    if (group > 1 && (pct == 0 || pct == 100)) continue;
    for (auto p : {plain.ptr, compressed.ptr})
      fill<<<blocks, threads>>>(reinterpret_cast<half*>(p), bytes / 2, pct, group);
    char label[64];
    snprintf(label, sizeof(label), "half %d%% zero, group %d", pct, group);
    measure(label);
  }
  CHECK(cudaEventDestroy(start));
  CHECK(cudaEventDestroy(stop));
  CHECK(cudaFree(sink));
}
