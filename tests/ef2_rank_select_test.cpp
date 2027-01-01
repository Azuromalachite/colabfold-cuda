// Standalone CPU regression for ef2_policy::betterRankScore in ef2/src/run_policy.h.
// g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -Ief2/src tests/ef2_rank_select_test.cpp -o /tmp/ef2_rank_select_test && /tmp/ef2_rank_select_test
#include "run_policy.h"
#include <cstdio>
#include <limits>
#include <vector>

static int selectBest(const std::vector<double>& scores) {
  int best = 0;
  bool hasBest = false;
  double bestScore = 0.0;
  for (int k = 0; k < (int)scores.size(); ++k) {
    if (!hasBest || ef2_policy::betterRankScore(scores[k], bestScore)) {
      hasBest = true;
      bestScore = scores[k];
      best = k;
    }
  }
  return best;
}

static int expectEq(const char* label, int got, int want) {
  if (got == want) return 0;
  std::fprintf(stderr, "FAIL %s: got %d, want %d\n", label, got, want);
  return 1;
}

int main() {
  int failures = 0;
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();

  // 1. Finite sample must beat an initial NaN sample 0.
  failures += expectEq("nan_then_finite", selectBest({qnan, 0.42}), 1);
  failures += expectEq("nan_then_two_finite", selectBest({qnan, 0.42, 0.81}), 2);
  failures += expectEq("nan_then_negative_finite", selectBest({qnan, -0.5}), 1);

  // 2. Non-finite candidates (NaN, +Inf, -Inf) must not replace a finite winner.
  failures += expectEq("finite_then_nan", selectBest({0.42, qnan}), 0);
  failures += expectEq("finite_then_pos_inf", selectBest({0.42, inf}), 0);
  failures += expectEq("finite_then_neg_inf", selectBest({0.42, -inf}), 0);
  failures += expectEq("pos_inf_then_finite", selectBest({inf, 0.15}), 1);
  failures += expectEq("neg_inf_then_finite", selectBest({-inf, 0.15}), 1);

  // 3. All non-finite keeps sample 0 deterministically.
  failures += expectEq("all_nan", selectBest({qnan, qnan, inf}), 0);

  // 4. Positive controls: normal finite ordering and strict tie-breaking (earlier sample wins).
  failures += expectEq("normal_max", selectBest({0.30, 0.85, 0.72}), 1);
  failures += expectEq("tie_keeps_earlier", selectBest({0.85, 0.85, 0.50}), 0);

  if (failures) return 1;
  std::puts("PASS ef2_rank_select_test");
  return 0;
}
