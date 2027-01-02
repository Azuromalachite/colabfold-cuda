// OFold uses these before including the corresponding kernels. Flash80 also builds separately.
#pragma once
#ifndef LF_OFOLD_MOE_LP
#define LF_OFOLD_MOE_LP 0
#endif
#ifndef LF_OFOLD_MOE120_MX8
#define LF_OFOLD_MOE120_MX8 1
#endif
// OFold kernel shard ownership: 0 = ofold_driver_tu.cu, 8 = kshard8_tu.cu (ofold_pairfuse80.cuh),
// 9 = kshard9_tu.cu (ofold_lin80.cuh + ofold_moe*.cuh). Undefined (standalone consumers) owns all.
#ifdef LF_OFOLD_SHARD
#define LF_OFOLD_OWN(n) (LF_OFOLD_SHARD == (n))
#else
#define LF_OFOLD_OWN(n) 1
#endif
