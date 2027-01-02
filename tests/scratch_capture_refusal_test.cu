// nvcc -std=c++17 -O1 -Iaf3/src tests/scratch_capture_refusal_test.cu -o /tmp/scratch-refusal
#include "common.cuh"
#include <cstdio>
#include <cstdlib>

static void require(bool condition, const char* message) {
  if (!condition) {
    std::fprintf(stderr, "%s\n", message);
    std::exit(1);
  }
}

static bool emptyScratch(const char* name) {
  auto found = SCRATCH.find(name);
  return found == SCRATCH.end() || (!found->second.first && !found->second.second);
}

int main() {
  auto* live = scratch<char>("live", 19);
  scratch<char>("stage.b", 31);
  releaseScratch({"stage.b"});
  scratch<char>("stage.a", 37);
  releaseScratch({"stage.a"});
  // Force the last request to fail on any card, after two restorable demands.
  size_t freeBytes, totalBytes;
  CK(cudaMemGetInfo(&freeBytes, &totalBytes));
  SCRATCH_ASKED["z.unavailable"] = totalBytes + 1;
  static int votes = 0;
  auto refusePeer = [](bool local) {
    // The first call runs out of room here. On the second, only the peer does.
    require(local == (votes == 1), "local scratch result did not reach the vote");
    ++votes;
    return false;
  };
  require(!sizeScratchForCapture(refusePeer), "unavailable demand unexpectedly fit");
  require(votes == 1, "a failed rank missed the vote");
  require(emptyScratch("stage.a") && emptyScratch("stage.b"), "declined capture left temporary buffers live");
  require(SCRATCH.at("live").first == live && SCRATCH.at("live").second == 19, "lost a live eager buffer");

  // Sizing records survive a refusal, so a later attempt can restore both.
  SCRATCH_ASKED.erase("z.unavailable");
  require(!sizeScratchForCapture(refusePeer), "ignored a peer refusal");
  require(votes == 2, "a successful rank missed the vote");
  require(emptyScratch("stage.a") && emptyScratch("stage.b"), "peer refusal left temporary buffers live");
  require(SCRATCH.at("live").first == live && SCRATCH.at("live").second == 19, "peer refusal lost a live buffer");

  require(sizeScratchForCapture(), "retry failed");
  require(SCRATCH.at("stage.a").second == 37 && SCRATCH.at("stage.b").second == 31, "retry lost stage demand");
  forgetScratch();
  std::puts("PASS capture refusal releases restored scratch");
  return 0;
}
