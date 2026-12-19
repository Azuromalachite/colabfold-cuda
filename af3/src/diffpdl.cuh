#pragma once

// Overlap adjacent denoiser launches on H100 PCIe. The grid may start
// its local setup early. Every thread waits before accessing a buffer
// the producer could modify, then releases the next grid.
namespace diffpdl {
__device__ __forceinline__ void depend() {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

enum Stage { Serial = 0, Norm = 1, Up = 2, Projection = 4, Attention = 8, AtomQ = 16, AtomAtt = 32, AtomFF = 64 };
inline int mask() {
  static const int bits = getenv("AF3_DIFF_PDL") ? atoi(getenv("AF3_DIFF_PDL")) : 127;
  return bits;
}

// Only overlap during graph capture after the eager call has made
// every packed weight. Cold packing launches stay fully serialized.
inline LF_TLS bool active = false;
inline LF_TLS bool specialized = false;
struct Scope {
  bool saved = active, previous = specialized;
  explicit Scope(bool eligible) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    specialized = eligible;
    if (eligible) CK(cudaStreamIsCapturing(STREAM, &status));
    active = status == cudaStreamCaptureStatusActive;
  }
  ~Scope() { active = saved; specialized = previous; }
};

template <class K, class... Args>
inline void launch(Stage stage, K kernel, dim3 grid, dim3 block, size_t smem, Args... args) {
#if CUDART_VERSION >= 12000
  if (active && (mask() & stage)) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = STREAM;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    CK(cudaLaunchKernelEx(&cfg, kernel, args...));
    return;
  }
#endif
  kernel<<<grid, block, smem, STREAM>>>(args...);
}
} // namespace diffpdl
#define LF_AF3_DIFF_PDL
