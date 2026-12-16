// nvcc -arch=sm_90a -O1 -std=c++17 --use_fast_math dev/probes/tc272bf.cu -lcublas -lcublasLt -o /tmp/tc272bf
// flock /tmp/cf-lock /tmp/tc272bf
// Compare all live BF16 cells with cuBLAS at its original 272 pitch.
// Poison unused output rows on every shape so an overrun fails too.
#include "../../af3/src/tricontract.cuh"
namespace tri90 {
int smCount() {
  int dev, count;
  CK(cudaGetDevice(&dev));
  CK(cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, dev));
  return count;
}
}
#include "../../af3/src/tc272bf.cuh"

__global__ void fillPlanes(uint16_t* a, int n, int ld, int channels, unsigned seed) {
  const int i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i >= ld * ld * channels) return;
  const int col = i % ld, row = i / ld % ld;
  // Match tin90 stmatrix.trans. Physical K order is 0,8,1,9,...,7,15.
  const int token = (col & ~15) + ((col & 15) >> 1) + (col & 1) * 8;
  unsigned x = (i / ld / ld * n + row) * n + col + seed;
  x ^= x >> 16;
  x *= 0x7feb352d;
  x ^= x >> 15;
  x *= 0x846ca68b;
  x ^= x >> 16;
  a[i] = token < n && row < n ? ((x & 32768) | (0x3c00 + ((x >> 8) % 1536))) : 0;
}

__global__ void comparePlanes(const uint16_t* ref, const uint16_t* test, int n, unsigned* errors) {
  const int i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i >= 272 * 272 * 128) return;
  const int row = i / 272 % 272, col = i % 272;
  const int j = (i / (272 * 272) * 272 + row) * 272 + col;
  if (row >= n ? test[i] != 0xffff : (col < n && test[i] != ref[j])) atomicAdd(errors, 1u);
}

int main() {
  CB(cublasCreate(&H)); CB(cublasSetStream(H, STREAM));
  if (!hopperKernels() || tri90::smCount() != 114 || !fitsSmem(tc272bf::SMEM)) return 2;
  constexpr int cells = 272 * 272 * 128;
  uint16_t *a, *b;
  __nv_bfloat16* out[2];
  unsigned* errors;
  CK(cudaMalloc(&errors, sizeof(unsigned)));
  CK(cudaMalloc(&a, cells * 2));
  CK(cudaMalloc(&b, cells * 2));
  CK(cudaMalloc(&out[0], cells * 2));
  CK(cudaMalloc(&out[1], 272 * 272 * 128 * 2));
  cudaEvent_t begin, end;
  CK(cudaEventCreate(&begin));
  CK(cudaEventCreate(&end));
  for (int n = 257; n <= 272; ++n) {
    fillPlanes<<<cells / 256, 256, 0, STREAM>>>(a, n, 272, 128, 19 + n);
    fillPlanes<<<cells / 256, 256, 0, STREAM>>>(b, n, 272, 128, 423 + n);
    for (float scale : {1.f, 1.f / n}) {
      CK(cudaMemsetAsync(out[1], 255, 272 * 272 * 128 * 2, STREAM));
      auto run = [&](int j) {
        if (j) tc272bf::contract<128>(n, scale, a, b, out[j]);
        else triContractTN(272, 272 * 272, 128, scale, a, b, out[j], false);
      };
      auto check = [&]() {
        unsigned bad = 0;
        CK(cudaMemsetAsync(errors, 0, sizeof(unsigned), STREAM));
        comparePlanes<<<272 * 272 * 128 / 256, 256, 0, STREAM>>>(
            reinterpret_cast<uint16_t*>(out[0]), reinterpret_cast<uint16_t*>(out[1]), n, errors);
        CK(cudaMemcpyAsync(&bad, errors, sizeof(unsigned), cudaMemcpyDeviceToHost, STREAM));
        CK(cudaStreamSynchronize(STREAM));
        if (bad) {
          fprintf(stderr, "n=%d scale=%g mismatches=%u\n", n, scale, bad);
          exit(1);
        }
      };
      run(0);
      run(1);
      check();
      if (n != 261 || scale != 1.f) continue;
      cudaGraphExec_t exec[2];
      constexpr int calls = 20, repeats = 15;
      for (int j : {0, 1}) {
        cudaGraph_t graph;
        CK(cudaStreamBeginCapture(STREAM, cudaStreamCaptureModeThreadLocal));
        for (int i = 0; i < calls; ++i) run(j);
        CK(cudaStreamEndCapture(STREAM, &graph));
        CK(cudaGraphInstantiate(exec + j, graph, 0));
        CK(cudaGraphDestroy(graph));
      }
      std::vector<float> times[2];
      for (int block = 0; block <= 5; ++block) {
        for (int j : {0, 1, 1, 0}) {
          CK(cudaEventRecord(begin, STREAM));
          for (int i = 0; i < repeats; ++i) CK(cudaGraphLaunch(exec[j], STREAM));
          CK(cudaEventRecord(end, STREAM));
          CK(cudaEventSynchronize(end));
          float ms;
          CK(cudaEventElapsedTime(&ms, begin, end));
          if (block) times[j].push_back(1000 * ms / (calls * repeats));
        }
      }
      check();
      float median[2];
      for (int j : {0, 1}) {
        CK(cudaGraphExecDestroy(exec[j]));
        std::sort(times[j].begin(), times[j].end());
        median[j] = (times[j][4] + times[j][5]) * .5f;
      }
      printf("261 cuBLAS %.2f us tc272bf %.2f us %.3fx\n", median[0], median[1], median[0] / median[1]);
    }
  }
  puts("All 32 shape and scale comparisons plus graph replay matched.");
}
