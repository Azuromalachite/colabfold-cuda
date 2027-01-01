// The sticky pv-overflow word is written by a kernel and read back by fl90::pvOverflowed(),
// which clears it on a positive. This checks that read-and-clear against a real device word
// rather than a host-side flag: setting `v` after the copy would bypass the very read under
// test. Requested by PLUMB on #2210.
//
// What is pinned here is the reader, fl90::pvOverflowed(), which many producers across
// several architectures signal through and which has no architecture test of its own. So the
// contract holds wherever it is called, and a card that cannot run a given producer can still
// check it. (An earlier version of this comment named fg2r86 as an sm_89 producer. It is not:
// flashGrid2RSm86Try declines on ccOf() != 86, so it never runs on sm_89. PLUMB caught it.)
//
// nvcc -std=c++17 -arch=sm_89 -O2 --default-stream per-thread af3/test_pvovf_read_clear.cu \
//   -o test-pvovf-read-clear -lcublas -lcublasLt -ldl
#include "src/common.cuh"
#include "src/flash.cuh"

#include <cstdio>
#include <cstdlib>

namespace {

int failures = 0;

void check(cudaError_t error, const char* where) {
  if (error != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", where, cudaGetErrorString(error));
    std::exit(1);
  }
}

unsigned deviceWord() {
  unsigned v = 0xDEADBEEFu;
  check(cudaStreamSynchronize(STREAM), "sync before read");
  check(cudaMemcpy(&v, fl90::pvOvfDev(), sizeof v, cudaMemcpyDeviceToHost), "read word");
  return v;
}

// Write a nonzero the way a kernel would: on fl90's own stream, not with a synchronous host poke.
void injectOnStream(unsigned value) {
  check(cudaMemcpyAsync(fl90::pvOvfDev(), &value, sizeof value, cudaMemcpyHostToDevice, STREAM),
        "inject");
  check(cudaStreamSynchronize(STREAM), "sync after inject");
}

void expect(bool ok, const char* what) {
  std::printf("%-58s %s\n", what, ok ? "ok" : "FAILED");
  if (!ok) ++failures;
}

}  // namespace

int main() {
  // pvOverflowed() returns false without reading when the fold never armed the guard, so the
  // eligible path needs both of these. They are the same flags af3.cu sets per job.
  fl90::PV_HACC_OFF = false;
  fl90::PV_HACC_USED = true;

  (void)fl90::pvOvfDev();                       // allocate before anything looks at it
  check(cudaMemset(fl90::pvOvfDev(), 0, sizeof(unsigned)), "zero at start");

  expect(deviceWord() == 0u, "word starts at 0");

  // 1. A real nonzero on the stream is reported once, and the word is cleared by that read.
  injectOnStream(1u);
  expect(deviceWord() == 1u, "injected word reads back as 1 before any check");
  const bool first = fl90::pvOverflowed();
  const unsigned afterFirst = deviceWord();
  expect(first, "first eligible pvOverflowed() returns true");
  expect(afterFirst == 0u, "the positive read cleared the device word");

  // 2. The next read sees nothing, and leaves the word alone.
  const bool second = fl90::pvOverflowed();
  const unsigned afterSecond = deviceWord();
  expect(!second, "the next pvOverflowed() returns false");
  expect(afterSecond == 0u, "the negative read leaves the word at 0");

  // 3. A larger value behaves the same: any nonzero is one report, not a count.
  injectOnStream(0x4000u);
  const bool big = fl90::pvOverflowed();
  expect(big, "a nonzero that is not 1 still reports true");
  expect(deviceWord() == 0u, "and is cleared the same way");

  // 4. An early return must not touch the word. Both guards, injected each time.
  injectOnStream(1u);
  fl90::PV_HACC_USED = false;
  const bool skippedUsed = fl90::pvOverflowed();
  expect(!skippedUsed, "!PV_HACC_USED returns false without reading");
  expect(deviceWord() == 1u, "and leaves the injected word in place");

  fl90::PV_HACC_USED = true;
  fl90::PV_HACC_OFF = true;
  const bool skippedOff = fl90::pvOverflowed();
  expect(!skippedOff, "PV_HACC_OFF returns false without reading");
  expect(deviceWord() == 1u, "and also leaves the word in place");

  // 5. clearPvOvfDev() is the explicit cleanup for exactly that leftover.
  fl90::clearPvOvfDev();
  expect(deviceWord() == 0u, "clearPvOvfDev() clears it regardless of the guards");

  fl90::PV_HACC_OFF = false;
  std::printf("\n%s\n", failures ? "FAIL" : "PASS: pv-overflow word is read-and-clear, and "
                                            "an early return leaves it alone");
  return failures ? 1 : 0;
}
