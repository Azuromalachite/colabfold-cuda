// Start a new process per mode. See dev/astra/TECHNIQUES.md.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <string>

static void check(cudaError_t status, int line) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "line %d %s\n", line, cudaGetErrorString(status));
    std::exit(1);
  }
}
#define CHECK(call) check((call), __LINE__)

__global__ void work(int iterations, float* output = nullptr) {
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  float x = threadIdx.x;
  for (int i = 0; i < iterations; ++i)
    asm volatile("fma.rn.f32 %0, %0, %1, %1;" : "+f"(x) : "f"(0.999f));
  if (iterations) output[blockIdx.x * blockDim.x + threadIdx.x] = x;
}

int main(int argc, char** argv) {
  const std::string mode = argc > 1 ? argv[1] : "";
  if (mode != "serial" && mode != "events" && mode != "host" &&
      mode != "fork" && mode != "capture" && mode != "once" && mode != "seven" && mode != "eight") {
    std::fprintf(stderr, "usage: %s serial|events|host|fork|capture|once|seven|eight\n", argv[0]);
    return 2;
  }
  cudaStream_t a, b;
  cudaEvent_t x, y, start, stop;
  CHECK(cudaStreamCreateWithFlags(&a, cudaStreamNonBlocking));
  CHECK(cudaStreamCreateWithFlags(&b, cudaStreamNonBlocking));
  CHECK(cudaEventCreateWithFlags(&x, cudaEventDisableTiming));
  CHECK(cudaEventCreateWithFlags(&y, cudaEventDisableTiming));
  CHECK(cudaEventCreate(&start));
  CHECK(cudaEventCreate(&stop));

  auto finishCapture = [&]() {
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CHECK(cudaStreamEndCapture(a, &graph));
    CHECK(cudaGraphInstantiate(&exec, graph, 0));
    CHECK(cudaGraphDestroy(graph));
    return exec;
  };
  constexpr int nodes = 200, repeats = 150;
  int sms;
  CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  const size_t smem = std::getenv("HIGH_SMEM") ? 160 * 1024 : 0;
  if (smem) CHECK(cudaFuncSetAttribute(work, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  float* out;
  CHECK(cudaMalloc(&out, nodes * sms * 128 * sizeof(float)));
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = sms;
  cfg.blockDim = 128;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = a;
  cfg.attrs = &attr;
  const std::string pattern = std::getenv("PDL") ? std::getenv("PDL") : "0";
  if (pattern != "0" && pattern != "1" && pattern != "alternate" && pattern != "split") {
    std::fprintf(stderr, "PDL must be 0, 1, alternate or split\n");
    return 2;
  }
  auto capture = [&](int iterations) {
    CHECK(cudaStreamBeginCapture(a, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < nodes; ++i) {
      cfg.numAttrs = pattern == "1" || (pattern == "alternate" && i % 2) ||
                     (pattern == "split" && i >= nodes / 2);
      // Each node writes a private slice, even when grids overlap.
      CHECK(cudaLaunchKernelEx(&cfg, work, iterations, out + i * sms * 128));
    }
    return finishCapture();
  };
  auto replay = [&](cudaGraphExec_t exec) {
    for (int i = 0; i < 5; ++i) CHECK(cudaGraphLaunch(exec, a));
    CHECK(cudaEventRecord(start, a));
    for (int i = 0; i < repeats; ++i) CHECK(cudaGraphLaunch(exec, a));
    CHECK(cudaEventRecord(stop, a));
    CHECK(cudaEventSynchronize(stop));
    float ms;
    CHECK(cudaEventElapsedTime(&ms, start, stop));
    return ms * 1e6 / (nodes * repeats);
  };
  work<<<1, 32, 0, a>>>(0);
  CHECK(cudaStreamSynchronize(a));
  auto measure = [&](int iterations) {
    auto exec = capture(iterations);
    double elapsed = replay(exec);
    CHECK(cudaGraphExecDestroy(exec));
    return elapsed;
  };
  auto report = [&](const char* phase) {
    double empty = measure(0);
    double arithmetic = measure(1024);
    std::printf("%s %s %.1f %.1f\n", mode.c_str(), phase, empty, arithmetic);
  };
  cudaGraphExec_t saved = nullptr;
  if (std::getenv("REUSE")) {
    saved = capture(1024);
    std::printf("%s %s saved-before %.1f\n", mode.c_str(), pattern.c_str(), replay(saved));
  } else {
    report("before");
  }

  const bool events = mode == "events" || mode == "fork" || mode == "capture";
  if (mode == "capture") CHECK(cudaStreamBeginCapture(a, cudaStreamCaptureModeThreadLocal));
  for (int i = 0; i < 96; ++i) {
    work<<<1, 32, 0, a>>>(0);
    if (events) {
      CHECK(cudaEventRecord(x, a));
      CHECK(cudaStreamWaitEvent(b, x));
    }
    const bool side = mode == "host" || mode == "fork" || mode == "capture" || (mode == "once" && !i) ||
                      (mode == "seven" && i < 7) || (mode == "eight" && i < 8);
    work<<<1, 32, 0, side ? b : a>>>(0);
    if (events) {
      CHECK(cudaEventRecord(y, b));
      CHECK(cudaStreamWaitEvent(a, y));
    } else if (side) {
      CHECK(cudaStreamSynchronize(b));
    }
  }
  CHECK(cudaGetLastError());
  if (mode == "capture") {
    auto exec = finishCapture();
    CHECK(cudaGraphLaunch(exec, a));
    CHECK(cudaGraphExecDestroy(exec));
  }
  CHECK(cudaStreamSynchronize(b));
  CHECK(cudaStreamSynchronize(a));
  if (saved) {
    auto show = [&](const char* name, cudaGraphExec_t graph) {
      std::printf("%s %s %s %.1f\n", mode.c_str(), pattern.c_str(), name, replay(graph));
    };
    show("saved-after", saved);
    auto fresh = capture(1024);
    show("fresh", fresh);
    show("fresh", fresh);
    show("saved-repeat", saved);
    CHECK(cudaGraphExecDestroy(fresh));
    CHECK(cudaGraphExecDestroy(saved));
  } else {
    report("after");
    report("repeat");
  }
  CHECK(cudaFree(out));
  CHECK(cudaEventDestroy(start));
  CHECK(cudaEventDestroy(stop));
  CHECK(cudaEventDestroy(x));
  CHECK(cudaEventDestroy(y));
  CHECK(cudaStreamDestroy(a));
  CHECK(cudaStreamDestroy(b));
}
