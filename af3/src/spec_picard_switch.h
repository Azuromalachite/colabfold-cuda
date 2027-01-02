// The switch of spec_picard.cuh and the job's flag, for af3.cu (sets it) and the sampler (reads it), which are compiled apart.
#pragma once
#ifndef LF_SPEC_PICARD_DIFF
#define LF_SPEC_PICARD_DIFF 2
#endif
#if LF_SPEC_PICARD_DIFF < 0 || LF_SPEC_PICARD_DIFF > 2
#error "LF_SPEC_PICARD_DIFF must be 0, 1 or 2"
#endif
#ifndef LF_SPEC_PICARD_MAX_N
#define LF_SPEC_PICARD_MAX_N 1024
#endif
#ifndef LF_TLS
#define LF_TLS
#endif
namespace spec_picard {
inline LF_TLS bool SCORED_JOB = false;   // set for each job in foldMain: the model, mode and card of round R36
}
