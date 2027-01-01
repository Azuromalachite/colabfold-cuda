"""CPU regression gate for Synthyra small ESMFold2 (600M/300M) defaults on CUDA & Metal.

Verifies:
1. small_walk.{cuh,h} emit meta/lmDropout=0 and meta/loops=3 (not 0.25 inherited from Fast).
2. InferenceOptions::resolvedLmDropout returns 0.0 on !parcae small models when --lm-dropout
   is unset, honours explicit --lm-dropout=P overrides, and preserves 0.3 on parcae released models.
3. resolvedDefaultPasses keeps --defaults at 0 (checkpoint meta/loops + 1 = 4) on !parcae small
   models while preserving 21 (RUN_DEFAULT_PASSES) on parcae released models and honouring --passes=N.
4. ef2.cu and metal/ef2/main.mm wire both helpers at standalone and served entrypoints.
"""
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]  # cuda/ or metal/
IS_CUDA = (ROOT / "ef2" / "src").is_dir()
INC_DIR = ROOT / "ef2" / ("src" if IS_CUDA else "")
INFERENCE_H = "inference.cuh" if IS_CUDA else "inference.h"
WALK_H = "small_walk.cuh" if IS_CUDA else "small_walk.h"
DRIVER = ROOT / "ef2" / ("src/ef2.cu" if IS_CUDA else "main.mm")


def test_small_defaults_helpers():
    cpp = f'''
#include <cassert>
#include <cmath>
#include "{INFERENCE_H}"

int main() {{
  // Experimental small model (!parcae, checkpoint meta/lmDropout = 0.0):
  InferenceOptions unset;
  assert(std::fabs(unset.resolvedLmDropout(false, 0.0, 0.3) - 0.0) < 1e-12);
  // Released model (parcae, fold() default = 0.3):
  assert(std::fabs(unset.resolvedLmDropout(true, 0.25, 0.3) - 0.3) < 1e-12);
  // Explicit --lm-dropout overrides both tiers:
  InferenceOptions explicit_on;
  assert(explicit_on.flag("--lm-dropout=0.2") == 1);
  assert(std::fabs(explicit_on.resolvedLmDropout(false, 0.0, 0.3) - 0.2) < 1e-12);
  assert(std::fabs(explicit_on.resolvedLmDropout(true, 0.25, 0.3) - 0.2) < 1e-12);
  InferenceOptions explicit_off;
  assert(explicit_off.flag("--lm-dropout=0") == 1);
  assert(std::fabs(explicit_off.resolvedLmDropout(true, 0.25, 0.3) - 0.0) < 1e-12);

  // The upper bound is the one the call site carries, not run_flags.h: intFlag takes a
  // `most` and doubleFlag does not.  Pin it here, on both sides.
  InferenceOptions at_one;
  assert(at_one.flag("--lm-dropout=1") == 1);
  assert(std::fabs(at_one.resolvedLmDropout(true, 0.25, 0.3) - 1.0) < 1e-12);
  InferenceOptions past_one;
  assert(past_one.flag("--lm-dropout=1.0000001") == -1);

  // A malformed rate is refused.  0x1 is the one that used to be taken, as 1.0.
  InferenceOptions malformed;
  assert(malformed.flag("--lm-dropout=0x1") == -1);
  assert(malformed.flag("--lm-mask-rate= 0.5") == -1);
  assert(malformed.flag("--msa-column-mask-rate=+0.5") == -1);

  // A refusal leaves the previous value intact: the flag that fails must not have
  // written anything on its way out.
  InferenceOptions kept;
  assert(kept.flag("--lm-dropout=0.2") == 1);
  assert(kept.flag("--lm-dropout=0x9") == -1);
  assert(std::fabs(kept.resolvedLmDropout(true, 0.25, 0.3) - 0.2) < 1e-12);

  // --defaults pass count: 0 (checkpoint meta/loops+1 = 4) for !parcae, 21 for parcae
  assert(resolvedDefaultPasses(0, true, false, 21) == 0);
  assert(resolvedDefaultPasses(0, true, true, 21) == 21);
  assert(resolvedDefaultPasses(0, false, true, 21) == 0);
  assert(resolvedDefaultPasses(6, true, false, 21) == 6);
  assert(resolvedDefaultPasses(6, true, true, 21) == 6);
  return 0;
}}
'''
    with tempfile.TemporaryDirectory() as tmp:
        src, exe = Path(tmp) / "test.cc", Path(tmp) / "test"
        src.write_text(cpp)
        subprocess.run(["c++", "-std=c++17", "-I", str(INC_DIR), str(src), "-o", str(exe)], check=True)
        subprocess.run([str(exe)], check=True)


def test_small_defaults_driver_wiring():
    driver_src = DRIVER.read_text()
    assert "resolvedLmDropout(" in driver_src, f"{DRIVER} must resolve lmDropout via resolvedLmDropout()"
    assert "if (opts.lmDropout < 0) opts.lmDropout = EF2_FOLD_LM_DROPOUT;" not in driver_src, (
        f"{DRIVER} must not unconditionally force EF2_FOLD_LM_DROPOUT on !parcae models"
    )
    assert driver_src.count("resolvedDefaultPasses(") >= 2, (
        f"{DRIVER} must resolve --defaults passes via resolvedDefaultPasses() in both standalone and served modes"
    )
    if not IS_CUDA:
        load_pos = driver_src.find("M.loadBundleWalk(")
        default_pos = driver_src.find("resolvedDefaultPasses(")
        assert 0 <= load_pos < default_pos, f"{DRIVER} must resolve --defaults after M.loadBundleWalk()"
    walk_src = (INC_DIR / WALK_H).read_text()
    assert '"meta/lmDropout"' in walk_src, f"{WALK_H} must override meta/lmDropout to 0"


def test_small_walk_metadata():
    """Point 1 of the header, on the walk itself: the wiring test above only finds the key's name in the source."""
    cpp = f'''
#include <iostream>
#include <map>
#include <string>
#include <vector>
#include "walks.inc"
#include "{WALK_H}"

int main() {{
  for (bool lm600m : {{true, false}}) {{
    const long long width = lm600m ? 1152 : 960, states = lm600m ? 37 : 31;
    const std::map<std::string, std::vector<long long>> shapes = {{
      {{"lm/combine", {{states}}}},
      {{"lm/lm_norm.scale", {{width}}}},
      {{"lm/lm_norm.offset", {{width}}}},
      {{"lm/lm_projection.weights", {{width, 256}}}},
      {{"diffuser/distogram_head/half_logits/weights", {{256, 128}}}},
      {{"diffuser/distogram_head/half_logits/bias", {{128}}}},
      {{"diffuser/confidence_head/~_boltz2_reembed/distogram_feat_project/weights", {{128, 256}}}},
      {{"diffuser/confidence_head/distogram_boundaries", {{127}}}},
    }};
    std::cout << "=== " << (lm600m ? "lm600m" : "lm300m") << "\\n";
    for (const auto& line : walk_esmfold2_small(shapes, lm600m)) std::cout << line << "\\n";
  }}
  return 0;
}}
'''
    with tempfile.TemporaryDirectory() as tmp:
        src, exe = Path(tmp) / "walk.cc", Path(tmp) / "walk"
        src.write_text(cpp)
        subprocess.run(["c++", "-std=c++17", "-I", str(INC_DIR), str(src), "-o", str(exe)], check=True)
        dump = subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout
    walks = {}
    for line in dump.splitlines():
        if line.startswith("=== "):
            walks[line[4:]] = meta = {}
        elif line.startswith("m meta/"):
            _, key, value = line.split()
            # A key emitted twice would leave the answer to whichever line the loader reads last.
            assert key not in meta, f"{WALK_H} emits {key} twice"
            meta[key] = float(value)
    assert sorted(walks) == ["lm300m", "lm600m"], sorted(walks)
    expected = {"meta/lmDropout": 0.0, "meta/loops": 3.0, "meta/msaFeatures": 0.0, "meta/samplerSteps": 15.0}
    for model, meta in walks.items():
        for key, value in expected.items():
            assert meta.get(key) == value, f"{WALK_H} ({model}): expected {key} == {value:g}, got {meta.get(key)}"


if __name__ == "__main__":
    test_small_defaults_driver_wiring()
    test_small_defaults_helpers()
    test_small_walk_metadata()
    print(f"OK: {DRIVER.relative_to(ROOT.parent)}")
