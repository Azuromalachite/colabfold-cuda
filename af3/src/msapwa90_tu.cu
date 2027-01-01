// Separate translation unit for Hopper MSA pair-weighted averaging kernels (msapwa90.cuh).
#include "tu_common.cuh"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

#define LF_MSAPWA90_TU 1
#include "msapwa90.cuh"

namespace mpwa90 {

static inline void ensureAttr8() {
  static LF_TLS bool attrSet = false;
  if (attrSet) return;
  const int smemVg64  = 2 * 32768 + 2 * 8192 + 20480 + 512;
  const int smemVg128 = 2 * 65536 + 2 * 16384 + 20480 + 1024;
  const int smemOut64 = 16384 + 32768, smemOut128 = 32768 + 32768;
  const int smemStream = 2 * (128 * 128 + 128 * 128) + 64;
  CK(cudaFuncSetAttribute(msaVg8K<64, false, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smemVg64));
  CK(cudaFuncSetAttribute(msaVg8K<64, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smemVg64));
  CK(cudaFuncSetAttribute(msaVg8K<64, false, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, smemVg64));
  CK(cudaFuncSetAttribute(msaVg8K<64, true,  false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smemVg64));
  CK(cudaFuncSetAttribute(msaVg8K<64, true,  true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, smemVg64));
  CK(cudaFuncSetAttribute(msaVg8K<128, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smemVg128));
  CK(cudaFuncSetAttribute(msaVg8K<128, false, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, smemVg128));
  CK(cudaFuncSetAttribute(msaVg8K<128, true,  false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smemVg128));
  CK(cudaFuncSetAttribute(msaVg8K<128, true,  true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, smemVg128));
  CK(cudaFuncSetAttribute(msaOut8K<64>,  cudaFuncAttributeMaxDynamicSharedMemorySize, smemOut64));
  CK(cudaFuncSetAttribute(msaOut8K<128>, cudaFuncAttributeMaxDynamicSharedMemorySize, smemOut128));
  CK(cudaFuncSetAttribute(pwa90ResV_K,   cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * 16384 + 8 * 16384 + 64));
  CK(cudaFuncSetAttribute(pwa90StreamK,  cudaFuncAttributeMaxDynamicSharedMemorySize, smemStream));
#if LF_MPWA_WS
#if LF_MPWA_RESV_128
  CK(cudaFuncSetAttribute(pwa90ResVWs_K, cudaFuncAttributeMaxDynamicSharedMemorySize, 4 * 16384 + 10 * 16384 + 128));
#else
  CK(cudaFuncSetAttribute(pwa90ResVWs_K, cudaFuncAttributeMaxDynamicSharedMemorySize, 4 * 16384 + 8 * 16384 + 128));
#endif
#if LF_MPWA_STREAM_WS
  CK(cudaFuncSetAttribute(pwa90Stream8WsK, cudaFuncAttributeMaxDynamicSharedMemorySize, 4 * 3 * 16384 + 128));
#endif
#endif
  attrSet = true;
}

void tu_launchVg8(int Cm, bool defer, bool fromLn, bool chaiMask, int gridVg,
                  const float* msaC, const half* lnC, const float* gamma, const float* beta,
                  const float* maskC, const half* WvSw, const half* WgSw,
                  uint8_t* v8, uint8_t* sig8, int sc, int n, int n_pad, cudaStream_t stream) {
  ensureAttr8();
  const int smemVg64  = 2 * 32768 + 2 * 8192 + 20480 + 512;
  const int smemVg128 = 2 * 65536 + 2 * 16384 + 20480 + 1024;
  if (Cm == 64) {
    if (defer)                    msaVg8K<64, false, true, true><<<gridVg, 256, smemVg64, stream>>>(msaC, nullptr, gamma, beta, maskC, WvSw, WgSw, v8, sig8, sc, n, n_pad);
    else if (!fromLn && !chaiMask) msaVg8K<64, false, false><<<gridVg, 256, smemVg64, stream>>>(msaC, lnC, gamma, beta, maskC, WvSw, WgSw, v8, sig8, sc, n, n_pad);
    else if (!fromLn && chaiMask)  msaVg8K<64, false, true><<<gridVg, 256, smemVg64, stream>>>(msaC, lnC, gamma, beta, maskC, WvSw, WgSw, v8, sig8, sc, n, n_pad);
    else if (fromLn && !chaiMask)  msaVg8K<64, true, false><<<gridVg, 256, smemVg64, stream>>>(msaC, lnC, gamma, beta, maskC, WvSw, WgSw, v8, sig8, sc, n, n_pad);
    else                           msaVg8K<64, true, true><<<gridVg, 256, smemVg64, stream>>>(msaC, lnC, gamma, beta, maskC, WvSw, WgSw, v8, sig8, sc, n, n_pad);
  } else {
    if (!fromLn && !chaiMask)      msaVg8K<128, false, false><<<gridVg, 256, smemVg128, stream>>>(msaC, lnC, gamma, beta, maskC, WvSw, WgSw, v8, sig8, sc, n, n_pad);
    else if (!fromLn && chaiMask)  msaVg8K<128, false, true><<<gridVg, 256, smemVg128, stream>>>(msaC, lnC, gamma, beta, maskC, WvSw, WgSw, v8, sig8, sc, n, n_pad);
    else if (fromLn && !chaiMask)  msaVg8K<128, true, false><<<gridVg, 256, smemVg128, stream>>>(msaC, lnC, gamma, beta, maskC, WvSw, WgSw, v8, sig8, sc, n, n_pad);
    else                           msaVg8K<128, true, true><<<gridVg, 256, smemVg128, stream>>>(msaC, lnC, gamma, beta, maskC, WvSw, WgSw, v8, sig8, sc, n, n_pad);
  }
}

// The stock and fused outputs consume the same PWA, including the long-row stream path.
static inline void launchPwa8(bool useResV, int chunks, const PwaParams& pp,
                              int sc, int n, cudaStream_t stream) {
  const int nsg = (sc + 3) / 4;
  if (useResV) {
#if LF_MPWA_WS
    const int smemWs = 4 * 16384 + chunks * 16384 + 128;
    pwa90ResVWs_K<<<(unsigned)(pp.heads * nsg), 384, smemWs, stream>>>(pp, chunks);
#else
    const int smemPwa = 2 * 16384 + chunks * 16384 + 64;
    pwa90ResV_K<<<(unsigned)(pp.heads * nsg), 256, smemPwa, stream>>>(pp, chunks);
#endif
  } else {
#if LF_MPWA_WS && LF_MPWA_STREAM_WS
    if (n > 1536) {
      static const int sms8 = [] { int dev = 0, s = 132; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
      const int it2 = (n + 255) / 256;
      const int totalTiles = pp.heads * it2 * nsg;
      const int smemWs = 4 * 3 * 16384 + 128;
      pwa90Stream8WsK<<<(unsigned)(totalTiles < sms8 ? totalTiles : sms8), 384, smemWs, stream>>>(pp, chunks, totalTiles);
    } else {
      const int smemStream = 2 * (128 * 128 + 128 * 128) + 64;
      const int it = (n + 127) / 128;
      pwa90StreamK<<<(unsigned)(pp.heads * it * nsg), 256, smemStream, stream>>>(pp, chunks);
    }
#else
    const int smemStream = 2 * (128 * 128 + 128 * 128) + 64;
    const int it = (n + 127) / 128;
    pwa90StreamK<<<(unsigned)(pp.heads * it * nsg), 256, smemStream, stream>>>(pp, chunks);
#endif
  }
}

void tu_launchPwaOut8(int Cm, bool useResV, int chunks, int gridOut, const PwaParams& pp,
                      const uint8_t* out8, const uint8_t* WoutSw, float* msaC, const float* dInvScale,
                      int sc, int n, cudaStream_t stream) {
  ensureAttr8();
  const int smemOut64 = 16384 + 32768, smemOut128 = 32768 + 32768;
  launchPwa8(useResV, chunks, pp, sc, n, stream);
  if (Cm == 64) msaOut8K<64><<<gridOut, 256, smemOut64, stream>>>(out8, WoutSw, msaC, dInvScale, sc, n);
  else          msaOut8K<128><<<gridOut, 256, smemOut128, stream>>>(out8, WoutSw, msaC, dInvScale, sc, n);
}

#if LF_MPWA_OUT_TRANS64
static inline void ensureAttrOutTrans8() {
  static LF_TLS bool attrSet = false;
  if (attrSet) return;
  CK(cudaFuncSetAttribute(msaOutTrans8K, cudaFuncAttributeMaxDynamicSharedMemorySize, OUT_TRANS_SMEM8));
  attrSet = true;
}

void tu_launchPwaOutTrans8(bool useResV, int chunks, int gridOut, const PwaParams& pp,
                           const uint8_t* out8, const uint8_t* WoutSw, float* msaC,
                           const float* dInvScale, const OutTransParams& tp,
                           int sc, int n, cudaStream_t stream) {
  ensureAttr8();
  ensureAttrOutTrans8();
  launchPwa8(useResV, chunks, pp, sc, n, stream);
  if (gridOut > 0) msaOutTrans8K<<<gridOut, OUT_TRANS_NW * 128, OUT_TRANS_SMEM8, stream>>>(out8, WoutSw, msaC, dInvScale, tp, sc, n);
}
#endif

static inline void ensureAttr16() {
  static LF_TLS bool attrSet = false;
  if (attrSet) return;
  const int smemVg64  = 2 * 32768 + 2 * 8192 + 18432 + 512;
  const int smemVg128 = 2 * 65536 + 2 * 16384 + 18432 + 1024;
  const int smemOut64 = 32768 + 32768, smemOut128 = 65536 + 32768;
  const int smemStream = 2 * (16384 + 16384) + 64;
  CK(cudaFuncSetAttribute(msaVg16K<64, false, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smemVg64));
  CK(cudaFuncSetAttribute(msaVg16K<64, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smemVg64));
  CK(cudaFuncSetAttribute(msaVg16K<64, false, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, smemVg64));
  CK(cudaFuncSetAttribute(msaVg16K<64, true,  false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smemVg64));
  CK(cudaFuncSetAttribute(msaVg16K<64, true,  true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, smemVg64));
  CK(cudaFuncSetAttribute(msaVg16K<128, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smemVg128));
  CK(cudaFuncSetAttribute(msaVg16K<128, false, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, smemVg128));
  CK(cudaFuncSetAttribute(msaVg16K<128, true,  false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smemVg128));
  CK(cudaFuncSetAttribute(msaVg16K<128, true,  true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, smemVg128));
  CK(cudaFuncSetAttribute(msaOut16K<64>,  cudaFuncAttributeMaxDynamicSharedMemorySize, smemOut64));
  CK(cudaFuncSetAttribute(msaOut16K<128>, cudaFuncAttributeMaxDynamicSharedMemorySize, smemOut128));
  CK(cudaFuncSetAttribute(pwa90ResV16_K<2, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * 16384 + 5 * 16384 + 64));
  CK(cudaFuncSetAttribute(pwa90ResV16_K<4, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * 32768 + 10 * 16384 + 64));
  CK(cudaFuncSetAttribute(pwa90Stream16K,      cudaFuncAttributeMaxDynamicSharedMemorySize, smemStream));
#if LF_MPWA_WS
  CK(cudaFuncSetAttribute(pwa90Stream16WsK,    cudaFuncAttributeMaxDynamicSharedMemorySize, 4 * 3 * 16384 + 128));
#if LF_MPWA_RESV_128
  CK(cudaFuncSetAttribute(pwa90ResV16WsK<128, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, 4 * 16384 + 10 * 16384 + 128));
#endif
#if LF_MPWA_STREAM_WS
  CK(cudaFuncSetAttribute(pwa90Stream16WsLongK, cudaFuncAttributeMaxDynamicSharedMemorySize, 4 * 3 * 16384 + 128));
#endif
#endif
  attrSet = true;
}

void tu_launchVg16(int Cm, bool defer, bool fromLn, bool chaiMask, int gridVg,
                   const float* msaC, const half* lnC, const float* gamma, const float* beta,
                   const float* maskC, const half* WvSw, const half* WgSw,
                   half* v16, half* sig16, int sc, int n, int n_pad, cudaStream_t stream) {
  ensureAttr16();
  const int smemVg64  = 2 * 32768 + 2 * 8192 + 18432 + 512;
  const int smemVg128 = 2 * 65536 + 2 * 16384 + 18432 + 1024;
  if (Cm == 64) {
    if (defer)                     msaVg16K<64, false, true, true><<<gridVg, 256, smemVg64, stream>>>(msaC, nullptr, gamma, beta, maskC, WvSw, WgSw, v16, sig16, sc, n, n_pad);
    else if (!fromLn && !chaiMask) msaVg16K<64, false, false><<<gridVg, 256, smemVg64, stream>>>(msaC, lnC, gamma, beta, maskC, WvSw, WgSw, v16, sig16, sc, n, n_pad);
    else if (!fromLn && chaiMask)  msaVg16K<64, false, true><<<gridVg, 256, smemVg64, stream>>>(msaC, lnC, gamma, beta, maskC, WvSw, WgSw, v16, sig16, sc, n, n_pad);
    else if (fromLn && !chaiMask)  msaVg16K<64, true, false><<<gridVg, 256, smemVg64, stream>>>(msaC, lnC, gamma, beta, maskC, WvSw, WgSw, v16, sig16, sc, n, n_pad);
    else                           msaVg16K<64, true, true><<<gridVg, 256, smemVg64, stream>>>(msaC, lnC, gamma, beta, maskC, WvSw, WgSw, v16, sig16, sc, n, n_pad);
  } else {
    if (!fromLn && !chaiMask)      msaVg16K<128, false, false><<<gridVg, 256, smemVg128, stream>>>(msaC, lnC, gamma, beta, maskC, WvSw, WgSw, v16, sig16, sc, n, n_pad);
    else if (!fromLn && chaiMask)  msaVg16K<128, false, true><<<gridVg, 256, smemVg128, stream>>>(msaC, lnC, gamma, beta, maskC, WvSw, WgSw, v16, sig16, sc, n, n_pad);
    else if (fromLn && !chaiMask)  msaVg16K<128, true, false><<<gridVg, 256, smemVg128, stream>>>(msaC, lnC, gamma, beta, maskC, WvSw, WgSw, v16, sig16, sc, n, n_pad);
    else                           msaVg16K<128, true, true><<<gridVg, 256, smemVg128, stream>>>(msaC, lnC, gamma, beta, maskC, WvSw, WgSw, v16, sig16, sc, n, n_pad);
  }
}

// The stock and fused outputs consume the same PWA, including the long-row stream path.
static inline void launchPwa16(bool useResV, bool use4Wg, int chunks, const PwaParams16& pp,
                              int sc, int n, cudaStream_t stream) {
  const int smemStream = 2 * (16384 + 16384) + 64;
  const int smemPwa = useResV ? (2 * (use4Wg ? 32768 : 16384) + chunks * 16384 + 64) : smemStream;
  const int nsg = (sc + 3) / 4;
  if (useResV) {
#if LF_MPWA_RESV_128 && LF_MPWA_WS
    const int smemWs = 4 * 16384 + chunks * 16384 + 128;
    pwa90ResV16WsK<128, 4><<<(unsigned)(pp.heads * nsg), 384, smemWs, stream>>>(pp, chunks);
#else
    if (use4Wg) pwa90ResV16_K<4, 1><<<(unsigned)(pp.heads * nsg), 512, smemPwa, stream>>>(pp, chunks);
    else        pwa90ResV16_K<2, 2><<<(unsigned)(pp.heads * nsg), 256, smemPwa, stream>>>(pp, chunks);
#endif
  } else {
#if LF_MPWA_WS
    if (chunks <= 20) {
      static const int sms16 = [] { int dev = 0, s = 132; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
      const int it2 = (n + 255) / 256;
      const int totalTiles = pp.heads * it2 * nsg;
      const int smemWs = 4 * 3 * 16384 + 128;
      pwa90Stream16WsK<<<(unsigned)(totalTiles < sms16 ? totalTiles : sms16), 384, smemWs, stream>>>(pp, chunks, totalTiles);
    } else {
#if LF_MPWA_STREAM_WS
      static const int sms16L = [] { int dev = 0, s = 132; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
      const int it2 = (n + 255) / 256;
      const int totalTiles = pp.heads * it2 * nsg;
      const int smemWs = 4 * 3 * 16384 + 128;
      pwa90Stream16WsLongK<<<(unsigned)(totalTiles < sms16L ? totalTiles : sms16L), 384, smemWs, stream>>>(pp, chunks, totalTiles);
#else
      const int it = (n + 127) / 128;
      pwa90Stream16K<<<(unsigned)(pp.heads * it * nsg), 256, smemPwa, stream>>>(pp, chunks);
#endif
    }
#else
    const int it = (n + 127) / 128;
    pwa90Stream16K<<<(unsigned)(pp.heads * it * nsg), 256, smemPwa, stream>>>(pp, chunks);
#endif
  }
}

void tu_launchPwaOut16(int Cm, bool useResV, bool use4Wg, int chunks, int gridOut, const PwaParams16& pp,
                       const half* out16, const half* WoutSw, float* msaC,
                       int sc, int n, cudaStream_t stream) {
  ensureAttr16();
  const int smemOut64 = 32768 + 32768, smemOut128 = 65536 + 32768;
  launchPwa16(useResV, use4Wg, chunks, pp, sc, n, stream);
  if (Cm == 64) msaOut16K<64><<<gridOut, 256, smemOut64, stream>>>(out16, WoutSw, msaC, sc, n);
  else          msaOut16K<128><<<gridOut, 256, smemOut128, stream>>>(out16, WoutSw, msaC, sc, n);
}

#if LF_MPWA_OUT_TRANS64
static inline void ensureAttrOutTrans16() {
  static LF_TLS bool attrSet = false;
  if (attrSet) return;
  CK(cudaFuncSetAttribute(msaOutTrans16K, cudaFuncAttributeMaxDynamicSharedMemorySize, OUT_TRANS_SMEM16));
  attrSet = true;
}

void tu_launchPwaOutTrans16(bool useResV, bool use4Wg, int chunks, int gridOut, const PwaParams16& pp,
                            const half* out16, const half* WoutSw, float* msaC,
                            const OutTransParams& tp, int sc, int n, cudaStream_t stream) {
  ensureAttr16();
  ensureAttrOutTrans16();
  launchPwa16(useResV, use4Wg, chunks, pp, sc, n, stream);
  if (gridOut > 0) msaOutTrans16K<<<gridOut, OUT_TRANS_NW * 128, OUT_TRANS_SMEM16, stream>>>(out16, WoutSw, msaC, tp, sc, n);
}
#endif

}  // namespace mpwa90
