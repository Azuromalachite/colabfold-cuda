#pragma once
#include "common.cuh"
#include "cyclic_policy.h"

// Persistent per-thread device cache for each token's cyclic chain period; survives unprefixed releaseScratch()
// between trunk, diffusion, and confidence, and is reset at every job boundary and at OpenDDE's batch swap.
// Every family reads the job's own cyclic chains (batch.features.cyclicPeriod, the featuriser's - a head-to-tail
// ring's residue offset wraps at its period, colabfold-jax featurization.create_relative_encoding); Boltz-2 adds
// the rings it infers from a first-last residue bond, as genuine Boltz-2 does (cyclic_policy.h).
inline LF_TLS float* BOLTZ2_CYCLIC_DEV = nullptr;
inline LF_TLS size_t BOLTZ2_CYCLIC_CAP = 0;
inline LF_TLS bool BOLTZ2_CYCLIC_READY = false;
inline LF_TLS bool BOLTZ2_CYCLIC_ACTIVE = false;

inline void resetTokenCyclicPeriod() {
  BOLTZ2_CYCLIC_READY = false;
  BOLTZ2_CYCLIC_ACTIVE = false;
}

inline void freeTokenCyclicPeriod() {
  if (BOLTZ2_CYCLIC_DEV) {
    CK(lfFree(BOLTZ2_CYCLIC_DEV));
    BOLTZ2_CYCLIC_DEV = nullptr;
  }
  BOLTZ2_CYCLIC_CAP = 0;
  BOLTZ2_CYCLIC_READY = false;
  BOLTZ2_CYCLIC_ACTIVE = false;
}

LF_ONCE_T const float* tokenCyclicPeriod()
#if LF_BODY_T
{
  const bool boltz2 = M.flag("trunk.dialect.targetFeatAtomOnly");
  if (!boltz2 && !M.has("batch.features.cyclicPeriod")) return nullptr;    // (no cyclic chain: nothing changes)
  if (BOLTZ2_CYCLIC_READY) return BOLTZ2_CYCLIC_ACTIVE ? BOLTZ2_CYCLIC_DEV : nullptr;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] { freeTokenCyclicPeriod(); });
    hooked = true;
  }
  BOLTZ2_CYCLIC_ACTIVE = false;
  const int tokens = (int)M.meta("batch.tokens", 0);
  if (tokens <= 0) { BOLTZ2_CYCLIC_READY = true; return nullptr; }
  const size_t n = (size_t)tokens;
  if (M.has("batch.features.cyclicPeriod") && M.len("batch.features.cyclicPeriod") != n)
    lfFailJob("batch.features.cyclicPeriod needs one entry per token");
  const int* asym = M.has("batch.features.asymId") && M.len("batch.features.asymId") >= n ? M.i("batch.features.asymId") : nullptr;
  const int* res = M.has("batch.features.residueIndex") && M.len("batch.features.residueIndex") >= n ? M.i("batch.features.residueIndex") : nullptr;
  const int* lig = M.has("batch.isLigand") && M.len("batch.isLigand") >= n ? M.i("batch.isLigand") : nullptr;
  const float* bonds = boltz2 && M.has("batch.bondMatrix") && M.len("batch.bondMatrix") == n * n ? M.f("batch.bondMatrix") : nullptr;
  const int* explicitCyc = M.has("batch.features.cyclicPeriod") ? M.i("batch.features.cyclicPeriod") : nullptr;
  std::vector<float> period = af3::resolveBoltz2CyclicPeriod(tokens, asym, res, lig, bonds, explicitCyc,
                                                              M.has("batch.affinityBinder"));
  if (!af3::hasPositiveCyclicPeriod(period)) { BOLTZ2_CYCLIC_READY = true; return nullptr; }
  // Keep one address while OpenDDE alternates between residue and structural batches.
  const size_t capacity = M.has("sbatch.features.cyclicPeriod") ? std::max(n, M.len("sbatch.features.cyclicPeriod")) : n;
  if (capacity > BOLTZ2_CYCLIC_CAP) {
    if (BOLTZ2_CYCLIC_DEV) CK(lfFree(BOLTZ2_CYCLIC_DEV));
    BOLTZ2_CYCLIC_DEV = nullptr;
    BOLTZ2_CYCLIC_CAP = 0;
    BOLTZ2_CYCLIC_DEV = dalloc(capacity);
    BOLTZ2_CYCLIC_CAP = capacity;
  }
  CK(cudaMemcpyAsync(BOLTZ2_CYCLIC_DEV, period.data(), n * sizeof(float), cudaMemcpyHostToDevice, STREAM));
  BOLTZ2_CYCLIC_READY = true;
  BOLTZ2_CYCLIC_ACTIVE = true;
  return BOLTZ2_CYCLIC_DEV;
}
#else
;
#endif
