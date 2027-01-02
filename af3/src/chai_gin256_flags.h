#pragma once
// QBYTES packs Q/G as E4M3. Use three stages to isolate packing from the fourth stage.
#ifndef LF_CHAI_GIN256_HACC
#define LF_CHAI_GIN256_HACC 1
#endif
#if LF_CHAI_GIN256_HACC != 0 && LF_CHAI_GIN256_HACC != 1
#error "LF_CHAI_GIN256_HACC must be 0 or 1"
#endif
#ifndef LF_CHAI_GIN256_QBYTES
#define LF_CHAI_GIN256_QBYTES LF_CHAI_GIN256_HACC
#endif
#if LF_CHAI_GIN256_QBYTES != 0 && LF_CHAI_GIN256_QBYTES != 1
#error "LF_CHAI_GIN256_QBYTES must be 0 or 1"
#endif
#if LF_CHAI_GIN256_QBYTES && !LF_CHAI_GIN256_HACC
#error "LF_CHAI_GIN256_QBYTES requires LF_CHAI_GIN256_HACC=1"
#endif
#ifndef LF_CHAI_GIN256_QBYTES_NST
#define LF_CHAI_GIN256_QBYTES_NST 4
#endif
#if LF_CHAI_GIN256_QBYTES_NST != 3 && LF_CHAI_GIN256_QBYTES_NST != 4
#error "LF_CHAI_GIN256_QBYTES_NST must be 3 or 4"
#endif
