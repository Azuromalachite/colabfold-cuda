// CUDA 12.8 CUPTI injection for spans.py. Set LF_SPANS to the trace path.
#include <cupti.h>
#include <cstdlib>
#include <cstdio>
#include <mutex>
namespace {
std::mutex guard;
FILE *f;
void check(CUptiResult rc) {
  if (rc != CUPTI_SUCCESS) {
    const char* message = nullptr;
    cuptiGetResultString(rc, &message);
    std::fprintf(stderr, "trace failed: %s\n", message);
    std::abort();
  }
}
void CUPTIAPI request(uint8_t** ptr, size_t* size, size_t* limit) {
  *size = 16 << 20;
  *ptr = static_cast<uint8_t*>(std::aligned_alloc(8, *size));
  if (!*ptr) std::abort();
  *limit = 0;
}
void CUPTIAPI done(CUcontext ctx, uint32_t stream, uint8_t* buf, size_t, size_t valid) {
  CUpti_Activity* record = nullptr;
  CUptiResult rc;
  std::lock_guard<std::mutex> lock(guard);
  while ((rc = cuptiActivityGetNextRecord(buf, valid, &record)) == CUPTI_SUCCESS) {
    if (record->kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) continue;
    auto k = reinterpret_cast<CUpti_ActivityKernel9*>(record);
    fprintf(f, "%lu %lu %u %u %d %d %s\n", k->start, k->end, k->streamId, k->correlationId,
            k->gridX, k->blockX, k->name);
  }
  if (rc != CUPTI_ERROR_MAX_LIMIT_REACHED) check(rc);
  size_t dropped = 0;
  check(cuptiActivityGetNumDroppedRecords(ctx, stream, &dropped));
  if (dropped) { std::fprintf(stderr, "lost %zu activity records\n", dropped); std::abort(); }
  std::free(buf);
}
void finish() { check(cuptiActivityFlushAll(0)); fflush(f); }
}
extern "C" int InitializeInjection() {
  if (!std::getenv("LF_SPANS")) return 0;
  f = fopen(getenv("LF_SPANS"), "w");
  if (!f) std::abort();
  std::atexit(finish);
  check(cuptiActivityRegisterCallbacks(request, done));
  check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
  return 1;
}
