#pragma once
// Compile-time default-OFF switch for 128-unit live granularity on Hopper C=256 pairTransition
// (Protenix-2 trunk/MSA/confidence): keeps TIK=512 & TIK=1024 bit-identical and adds a single
// runtime-ti TIK=0 specialization across transIn90HaccK, goutTrans256SRK, transIn90SRK, transIn90K.
// cf-af3 opts into finer packing only for dense Protenix-2 at level 2 on one Hopper. This changes outputs.
#ifndef LF_LIVE_UNITS_256_GRAN
#define LF_LIVE_UNITS_256_GRAN 0
#endif
