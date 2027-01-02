// OFold uses these before including the corresponding kernels. Flash80 also builds separately.
#pragma once
#ifndef LF_OFOLD_MOE_LP
#define LF_OFOLD_MOE_LP 0
#endif
#ifndef LF_OFOLD_MOE120_MX8
#define LF_OFOLD_MOE120_MX8 0
#endif
// 0 off, 1 all eligible devices, 2 Ampere only. Shared so Flash80 TU matches ofold.cuh:1264.
#ifndef LF_OFOLD_MOE80_W6
#define LF_OFOLD_MOE80_W6 2
#endif
#define LF_OFOLD_ADA_FP8_ELIGIBLE (LF_OFOLD_MOE80_W6 == 1)
#ifndef LF_OFOLD_MOE_ZEROYBH
#define LF_OFOLD_MOE_ZEROYBH 0
#endif
#if LF_OFOLD_MOE_ZEROYBH < 0 || LF_OFOLD_MOE_ZEROYBH > 1
#error "LF_OFOLD_MOE_ZEROYBH must be 0 or 1"
#endif
#ifndef LF_OFOLD_MOE_ZEROYBH_MAXPAGE
#define LF_OFOLD_MOE_ZEROYBH_MAXPAGE 12288
#endif
#if LF_OFOLD_MOE_ZEROYBH_MAXPAGE < 1024
#error "LF_OFOLD_MOE_ZEROYBH_MAXPAGE must be >= 1024"
#endif
#ifndef LF_OFOLD_MOE_ZEROYBH_Q15_65504
#define LF_OFOLD_MOE_ZEROYBH_Q15_65504 0
#endif
#if LF_OFOLD_MOE_ZEROYBH_Q15_65504 < 0 || LF_OFOLD_MOE_ZEROYBH_Q15_65504 > 1
#error "LF_OFOLD_MOE_ZEROYBH_Q15_65504 must be 0 or 1"
#endif
// OFold kernel shard ownership: 0 = ofold_driver_tu.cu, 8 = kshard8_tu.cu (ofold_pairfuse80.cuh),
// 9 = kshard9_tu.cu (ofold_lin80.cuh + ofold_moe*.cuh). Undefined (standalone consumers) owns all.
#ifdef LF_OFOLD_SHARD
#define LF_OFOLD_OWN(n) (LF_OFOLD_SHARD == (n))
#else
#define LF_OFOLD_OWN(n) 1
#endif
