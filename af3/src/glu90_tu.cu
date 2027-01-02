// Separate translation unit for Hopper pair-transition SwiGLU kernels (glu90.cuh).
#include "tu_common.cuh"

namespace {
thread_local cudaStream_t gStream = cudaStreamPerThread;
}

#define STREAM gStream
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

template <class K>
static inline void smemAttrNamed(K fn, size_t bytes, const char* name) {
  bool r = false;
  lf_tu::setSmemOnce(fn, r, bytes, name);
}

namespace tc5a {
inline CUtensorMap map3(CUtensorMapDataType t, const void* p, std::array<uint64_t, 3> dims,
                        std::array<uint64_t, 2> strides, std::array<uint32_t, 3> box, CUtensorMapSwizzle sw) {
  return lf_tu::makeMap3(t, p, dims, strides, box, sw);
}
}

#define LF_GLU90_TU 1
#include "glu90.cuh"
#include "glu90res.cuh"

namespace glu90 {

void tu_launchBf16(int opt, const Params& p, int sms, cudaStream_t stream) {
  gStream = stream;
  if (opt == 1) {
    static LF_TLS bool attr = false;
    if (!attr) { smemAttrNamed((glu90KOpt<true>), (size_t)SMEM, "glu90::glu90KOpt<swz>"); attr = true; }
    glu90KOpt<true><<<(unsigned)std::min(p.num_tiles, sms), NTHR, SMEM, stream>>>(p);
  } else if (opt >= 2) {
    static LF_TLS bool attr = false;
    if (!attr) { smemAttrNamed((glu90KOpt<false>), (size_t)SMEM, "glu90::glu90KOpt<plain>"); attr = true; }
    glu90KOpt<false><<<(unsigned)std::min(p.num_tiles, sms), NTHR, SMEM, stream>>>(p);
  } else {
    static LF_TLS bool attr = false;
    if (!attr) { smemAttrNamed(glu90K, (size_t)SMEM, "glu90::glu90K"); attr = true; }
    glu90K<<<(unsigned)std::min(p.num_tiles, sms), NTHR, SMEM, stream>>>(p);
  }
}

bool tu_launchRes(int form, int C, const ParamsR& p, int sms, cudaStream_t stream) {
  gStream = stream;
#if LF_GLU90_RES_HACC
  if (form == RES16H) return launchRes384<RES16H>(C, p, sms, stream);
#endif
  if (form == RES16) return launchRes384<RES16>(C, p, sms, stream);
  if (form == RES8) return launchRes384<RES8>(C, p, sms, stream);
  if (form == RES8OUT8) return launchRes384<RES8OUT8>(C, p, sms, stream);
  return false;  // An unavailable resident form must use its matching streamed path.
}

void tu_launchFp8Up(bool out8, int C, Params8& p, size_t rows, int sms, cudaStream_t stream) {
  gStream = stream;
  if (out8) launchFp8Up<true>(p, C, rows, sms);      // (sets halfLast, so a stale caller cannot link: KITE)
  else      launchFp8Up<false>(p, C, rows, sms);
}

}  // namespace glu90
