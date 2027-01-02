// Dense FP8 level 2 on RTX PRO 6000 (188 SMs) and, for bits 1 and 2, RTX 5090 (170 SMs).
// Match LF_WIDE_F8L128_SM12's width bits: 1 Protenix-2, 2 OpenDDE, 4 OpenDDE-v2.
// Include before the local defaults in BOTH device units and their host callers.
#pragma once
// A default promoted on an RTX PRO 6000 does not qualify a 5090.
// An explicit mask requests the measured paths on both cards.
#ifndef LF_WIDE_F8_MODELS_SM12
#define LF_WIDE_F8_MODELS_SM12 3   // FoldBench on RTX PRO 6000: Protenix-2 round R38, seeds 704 to 709, OpenDDE round R37, 692 to 697
#define LF_WIDE_F8_5090_BITS 0
#else
#define LF_WIDE_F8_5090_BITS (LF_WIDE_F8_MODELS_SM12 & 3)
#endif
#if LF_WIDE_F8_MODELS_SM12 < 0 || LF_WIDE_F8_MODELS_SM12 > 7
#error "LF_WIDE_F8_MODELS_SM12 must be in [0, 7]"
#endif
#if LF_WIDE_F8_MODELS_SM12
// Keep the original independent flags available for ablations with the model mask off.
#if defined(LF_WIDE_F8L128_SM12) || defined(LF_DDE_UNLOCK_SM12) || defined(LF_FG2RL2_RR4_SM12) || \
    defined(LF_MXFP8_GRID_1PBIG_EXT_SM12) || defined(LF_MOL1_F8L128_SM12) || \
    defined(LF_MOL1_F8L128_VT8_SM12) || defined(LF_MOL1_F8L128_VT8_PAD16_SM12) || LF_MXFP8_GRID_1PBIG_448_SM12
#error "Use LF_WIDE_F8_MODELS_SM12 alone or set it to 0 for independent switches"
#endif
#define LF_WIDE_F8L128_SM12 LF_WIDE_F8_MODELS_SM12
#define LF_DDE_UNLOCK_SM12 (LF_WIDE_F8_MODELS_SM12 >> 1)
#define LF_FG2RL2_RR4_SM12 1
#define LF_MXFP8_GRID_1PBIG_EXT_SM12 1
#define LF_MOL1_F8L128_SM12 1
#define LF_MOL1_F8L128_VT8_SM12 1
#define LF_MOL1_F8L128_VT8_PAD16_SM12 1

#if defined(LF_AF3_MAIN_TU)
// Set or cleared in foldMain before warmup. Shared with the split host drivers.
// A compiled prerequisite may dispatch only in a selected job.
namespace mx8g12 { inline LF_TLS int jobF8Width = 0; }
#endif
#endif
