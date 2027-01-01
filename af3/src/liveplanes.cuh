// The planes of a triangle multiplication that are contracted (liveunits.cuh orders them), by the triangle's name. All C of them where
// nothing was ordered: every model but AF3's wide ones, and the ports that take these kernels without liveunits.cuh (AF2, RFD4P).
#pragma once
#ifndef LF_TRI_LIVE_PROD_SM89
#define LF_TRI_LIVE_PROD_SM89 1
#endif
#if LF_TRI_LIVE_PROD_SM89 != 0 && LF_TRI_LIVE_PROD_SM89 != 1
#error "LF_TRI_LIVE_PROD_SM89 must be 0 or 1"
#endif
#ifndef LF_TRI_LIVE_PROD_SM80
#define LF_TRI_LIVE_PROD_SM80 1
#endif
#if LF_TRI_LIVE_PROD_SM80 != 0 && LF_TRI_LIVE_PROD_SM80 != 1
#error "LF_TRI_LIVE_PROD_SM80 must be 0 or 1"
#endif
#ifndef LF_TRI_LIVE_PROD_SM86
#define LF_TRI_LIVE_PROD_SM86 0
#endif
#if LF_TRI_LIVE_PROD_SM86 != 0 && LF_TRI_LIVE_PROD_SM86 != 1
#error "LF_TRI_LIVE_PROD_SM86 must be 0 or 1"
#endif
#include <map>
#include <string>
#ifndef LF_TLS
#define LF_TLS
#endif
namespace live {
struct PlaneCount { int padded, products; };
inline LF_TLS std::map<std::string, PlaneCount> PLANES;
inline int planes(const std::string& pre, int C) {
  auto it = PLANES.find(pre);
  return it == PLANES.end() ? C : it->second.padded;
}
inline int products(const std::string& pre, int C) {
  auto it = PLANES.find(pre);
  return it == PLANES.end() ? C : it->second.products;
}
}  // namespace live
