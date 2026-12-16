// nvcc -arch=sm_90a -O1 -std=c++17 --use_fast_math dev/probes/tc272.cu -lcublas -lcublasLt -o /tmp/tc272
// flock /tmp/cf-lock /tmp/tc272
// Compare compact and original planes with identical live data, including
// the full finite E4M3 range. Check all 208 x 208 or 272 x 272 BF16 outputs per channel.
#include "../../af3/src/tricontract.cuh"
namespace tri90 {
int smCount() {
  int dev, count;
  CK(cudaGetDevice(&dev));
  CK(cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, dev));
  return count;
}
}
#include "../../af3/src/tc272.cuh"

template <class T>
__global__ void fillPlanes(T* a, int n, int ld, int channels, unsigned seed) {
  const int i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i >= ld * ld * channels) return;
  const int col = i % ld, row = i / ld % ld;
  unsigned x = (i / ld / ld * n + row) * n + col + seed;
  x ^= x >> 16;
  x *= 0x7feb352d;
  x ^= x >> 15;
  x *= 0x846ca68b;
  x ^= x >> 16;
  if constexpr (sizeof(T) == 2)
    a[i] = col < n && row < n ? ((x & 32768) | (0x3c00 + ((x >> 8) % 1536))) : 0;
  else a[i] = col < n && row < n ? ((x & 128) | ((x >> 8) % 127)) : 0;
}

template <int N, int LD>
__global__ void comparePlanes(const uint16_t* ref, const uint16_t* test, int channels, unsigned* errors, int live) {
  const int i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i >= N * N * channels) return;
  const int j = (i / (N * N) * LD + i / N % N) * LD + i % N;
  if (i / N % N >= live ? test[i] != 0xffff : test[i] != ref[j]) atomicAdd(errors, 1u);
}

template <int N, int LD, bool BF = false> int test() {
  using T = std::conditional_t<BF, uint16_t, uint8_t>;
  if (!tc272::enabled<N, BF>()) {
    fprintf(stderr, "Run this probe on a 114-SM Hopper GPU.\n");
    return 2;
  }
  constexpr int pitch[] = {LD, N};
  T *a[2], *b[2];
  __nv_bfloat16* out[2];
  unsigned* errors;
  CK(cudaMalloc(&errors, sizeof(unsigned)));
  for (int j : {0, 1}) {
    const size_t count = 256 * pitch[j] * pitch[j];
    CK(cudaMalloc(a + j, count * sizeof(T)));
    CK(cudaMalloc(b + j, count * sizeof(T)));
    CK(cudaMalloc(out + j, count * 2));
  }
  cudaEvent_t begin, end;
  CK(cudaEventCreate(&begin));
  CK(cudaEventCreate(&end));
  for (int channels : {128, 256}) {
    for (int n = N - 15; n <= N; ++n) {
      for (int j : {0, 1}) {
        const int ld = pitch[j], grid = (channels * ld * ld + 255) / 256;
        fillPlanes<<<grid, 256, 0, STREAM>>>(a[j], n, ld, channels, 19 + n);
        fillPlanes<<<grid, 256, 0, STREAM>>>(b[j], n, ld, channels, 423 + n);
      }
      for (float scale : {1.f, 1.f / n}) {
        int live = N;
        auto run = [&](int j) {
          if (j) tc272::contract<N, BF>(channels, scale, a[j], b[j], out[j], live);
          else triContractTN(LD, LD * LD, channels, scale, a[j], b[j], out[j], !BF);
        };
        auto check = [&]() {
          unsigned bad = 0;
          CK(cudaMemsetAsync(errors, 0, sizeof(unsigned), STREAM));
          comparePlanes<N, LD><<<channels * N * N / 256, 256, 0, STREAM>>>(
              reinterpret_cast<uint16_t*>(out[0]), reinterpret_cast<uint16_t*>(out[1]), channels, errors, live);
          CK(cudaMemcpyAsync(&bad, errors, sizeof(unsigned), cudaMemcpyDeviceToHost, STREAM));
          CK(cudaStreamSynchronize(STREAM));
          if (bad) {
            fprintf(stderr, "n=%d C=%d scale=%g mismatches=%u\n", n, channels, scale, bad);
            exit(1);
          }
        };
        run(0);
        run(1);
        check();
        if (channels == 128) {
          live = n;
          CK(cudaMemsetAsync(out[1], 255, N * N * channels * 2, STREAM));
          run(1);
          check();
        }
        if (n != (N == 208 ? 200 : 261) || scale != 1.f) continue;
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
        printf("%d C=%d %s cuBLAS %.2f us tc272 %.2f us %.3fx\n", n, channels, BF ? "BF16" : "E4M3", median[0], median[1], median[0] / median[1]);
      }
    }
  }
  CK(cudaEventDestroy(begin));
  CK(cudaEventDestroy(end));
  for (int j : {0, 1}) {
    CK(cudaFree(a[j]));
    CK(cudaFree(b[j]));
    CK(cudaFree(out[j]));
  }
  CK(cudaFree(errors));
  return 0;
}

int main() {
  CB(cublasCreate(&H));
  CB(cublasSetStream(H, STREAM));
  if (test<208, 208>() || test<272, 288>() || test<208, 208, true>()) return 2;
  CB(cublasDestroy(H));
  puts("All 192 full and 96 bounded comparisons plus graph replays matched.");
}
