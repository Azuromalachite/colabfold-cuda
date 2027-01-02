#pragma once
// QBYTES requires HACC. It packs Q/G as E4M3 and adds a fourth stage to the FP16 reader.
#ifndef LF_CHAI_GIN256_HACC
#define LF_CHAI_GIN256_HACC 0
#endif
#if LF_CHAI_GIN256_HACC != 0 && LF_CHAI_GIN256_HACC != 1
#error "LF_CHAI_GIN256_HACC must be 0 or 1"
#endif
#ifndef LF_CHAI_GIN256_QBYTES
#define LF_CHAI_GIN256_QBYTES 0
#endif
#if LF_CHAI_GIN256_QBYTES != 0 && LF_CHAI_GIN256_QBYTES != 1
#error "LF_CHAI_GIN256_QBYTES must be 0 or 1"
#endif
