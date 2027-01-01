// l2prop.h's numbers against libcu++'s. CUDA 13.2.86's header gives 0 for the last two: only a nonzero value is compared there.
// nvcc -std=c++17 -arch=sm_80 -ccbin /usr/bin/g++-11 -Iaf3/src tests/l2prop_test.cu -o /tmp/l2prop_test && /tmp/l2prop_test
#include "l2prop.h"
#include <cuda/annotated_ptr>
#include <cstdio>
int main() {
  using A = cuda::access_property;
  const uint64_t lib[3] = {static_cast<uint64_t>(A{}), static_cast<uint64_t>(A{A::streaming{}}), static_cast<uint64_t>(A{A::persisting{}})};
  const uint64_t own[3] = {l2prop::NORMAL, l2prop::STREAMING, l2prop::PERSISTING};
  const char* name[3] = {"normal", "streaming", "persisting"};
  int bad = 0, seen = 0;
  for (int i = 0; i < 3; ++i) {
    if (!lib[i]) { printf("%s: the library gives 0, not compared\n", name[i]); continue; }
    ++seen; if (lib[i] != own[i]) { ++bad; printf("%s: library %016llx, ours %016llx\n", name[i], (unsigned long long)lib[i], (unsigned long long)own[i]); }
  }
  if (!seen) bad = 1;
  printf("%s: %d of 3 compared\n", bad ? "FAIL" : "PASS", seen);
  return bad != 0;
}
