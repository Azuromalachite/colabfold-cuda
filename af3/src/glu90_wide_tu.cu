// Separate translation unit for Hopper wide-pair & MSA-192 SwiGLU kernels
// (glu90res.cuh wide widths, glu90_msa192.cuh, glu90_fused8.cuh, and wide F16-HACC up/down).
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
#define LF_GLU90_WIDE_TU 1
#include "glu90.cuh"
#include "glu90res.cuh"
#if (LF_MSA_OUT_GLU90 || LF_GLU90_FUSED8 || LF_GOUTW_GLU90) && !LF_E8_SAT
#include "glu90_msa192.cuh"
#endif
#if (LF_GLU90_FUSED8 || LF_GOUTW_GLU90 || LF_MSA_OUT_GLU90 >= 2) && !LF_E8_SAT
#include "glu90_fused8.cuh"
#endif

namespace glu90 {

bool tu_launchResWide(int form, int C, const ParamsR& p, int sms, cudaStream_t stream) {
  gStream = stream;
#if LF_GLU90_RES_HACC
  if (form == RES16H) return launchResWide<RES16H>(C, p, sms, stream);
#endif
  if (form == RES16) return launchResWide<RES16>(C, p, sms, stream);
  if (form == RES8) return launchResWide<RES8>(C, p, sms, stream);
  if (form == RES8OUT8) return launchResWide<RES8OUT8>(C, p, sms, stream);
  return false;  // An unavailable resident form must use its matching streamed path.
}

void tu_launchF16HaccUp(bool outBf16, Params16H& p, int sms, cudaStream_t stream) {
  gStream = stream;
  constexpr int BM_C = 128, SMEM_U = 4 * (BM_C + BN) * KC * 2 + 2 * OUTB + 256;
  if (outBf16) {
    static const bool useCl2 = true;
    if (useCl2) {
      static LF_TLS int cl2Ok = -1;
      if (cl2Ok < 0) {
        int dev = 0, clSup = 0; CK(cudaGetDevice(&dev));
        CK(cudaDeviceGetAttribute(&clSup, cudaDevAttrClusterLaunch, dev));
        cl2Ok = 0;
        if (clSup) { smemAttrNamed((glu90F16HaccCoopK<true, true>), (size_t)SMEM_U, "glu90::glu90F16HaccCoopK<bf16,CL2>"); cl2Ok = 1; }
      }
      if (cl2Ok == 1) {
        p.num_tiles = ((p.tiles_m + 1) / 2) * p.tiles_n;
        const unsigned grid = (unsigned)std::min(p.num_tiles * 2, sms & ~1);
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(grid); cfg.blockDim = dim3(NTHR);
        cfg.dynamicSmemBytes = SMEM_U; cfg.stream = stream;
        cudaLaunchAttribute attr[1]{};
        attr[0].id = cudaLaunchAttributeClusterDimension;
        attr[0].val.clusterDim.x = 2; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
        cfg.attrs = attr; cfg.numAttrs = 1;
        CK(cudaLaunchKernelEx(&cfg, (glu90F16HaccCoopK<true, true>), p));
        return;
      }
    }
    static LF_TLS bool attrB = false;
    if (!attrB) { smemAttrNamed((glu90F16HaccCoopK<true, false>), (size_t)SMEM_U, "glu90::glu90F16HaccCoopK<bf16>"); attrB = true; }
    glu90F16HaccCoopK<true, false><<<(unsigned)std::min(p.num_tiles, sms), NTHR, SMEM_U, stream>>>(p);
  } else {
    static LF_TLS bool attrU = false;
    if (!attrU) { smemAttrNamed((glu90F16HaccCoopK<false>), (size_t)SMEM_U, "glu90::glu90F16HaccCoopK<f16>"); attrU = true; }
    glu90F16HaccCoopK<false><<<(unsigned)std::min(p.num_tiles, sms), NTHR, SMEM_U, stream>>>(p);
  }
}

void tu_launchDown16H(int C, const half* gated16, const half* w2, __nv_bfloat16* dst, size_t rows, int I, float invHsc, int sms, cudaStream_t stream) {
  gStream = stream;
  if (C == 512)      launchDown16H<512>(gated16, w2, dst, rows, I, invHsc, sms);
  else if (C == 448) launchDown16H<448>(gated16, w2, dst, rows, I, invHsc, sms);
  else if (C == 384) launchDown16H<384>(gated16, w2, dst, rows, I, invHsc, sms);
  else if (C == 320) launchDown16H<320>(gated16, w2, dst, rows, I, invHsc, sms);
  else               launchDown16H<256>(gated16, w2, dst, rows, I, invHsc, sms);
}

}  // namespace glu90
