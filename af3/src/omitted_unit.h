// What a launch does in a build that leaves its kernels out: stop with a message, never return with nothing done.
#pragma once
#include <cstdio>
#include <cstdlib>
[[noreturn]] inline void lfOmittedUnit(const char* name) {
  fprintf(stderr, "%s: this program was built without these kernels for its card\n", name);
  std::exit(1);
}
