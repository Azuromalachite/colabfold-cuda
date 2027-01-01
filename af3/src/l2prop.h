// The three L2 access properties our launches pass to createpolicy.cvt.L2, as the numbers libcu++'s cuda::access_property
// makes of them (CUDA 12.8: tests/l2prop_test.cu compares). <cuda/annotated_ptr> is 1 MB of text that 20 units compiled for
// these alone, and CUDA 13.2.86's turns streaming and persisting into 0 in host code.
#pragma once
#include <cstdint>
namespace l2prop {
constexpr uint64_t NORMAL = 0x10f0000000000000ull, STREAMING = 0x12f0000000000000ull, PERSISTING = 0x14f0000000000000ull;
}
