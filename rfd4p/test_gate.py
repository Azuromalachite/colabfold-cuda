import json
import math
import os
import tempfile
import unittest

import gate


class Rfd4pGateTests(unittest.TestCase):
    def test_held_rejects_nan_metrics(self):
        want = {"residues": 72, "atoms": 500, "caca_mean": 3.8, "caca_min": 3.7, "motif_rmsd": 0.4}
        self.assertTrue(gate.held(dict(want), want))
        for key in ("caca_mean", "caca_min", "motif_rmsd"):
            bad = dict(want)
            bad[key] = float("nan")
            self.assertFalse(gate.held(bad, want), f"NaN {key} must fail held()")

    def test_signature_marks_nan_steps_and_motif_rmsd(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdb = os.path.join(tmp, "bad.pdb")
            metrics = os.path.join(tmp, "bad.metrics.json")
            with open(pdb, "w") as f:
                f.write("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n")
                f.write("ATOM      2  CA  ALA A   2       3.800   0.000   0.000  1.00  0.00           C\n")
                f.write("ATOM      3  CA  ALA A   3         nan   0.000   0.000  1.00  0.00           C\n")
            with open(metrics, "w") as f:
                f.write('{"metrics": {"design_motif_allatom_rmsd.rmsd": NaN}}')
            sig = gate.signature(pdb, metrics)
            self.assertTrue(math.isnan(sig["caca_mean"]))
            self.assertTrue(math.isnan(sig["caca_min"]))
            self.assertTrue(math.isnan(sig["motif_rmsd"]))

    def test_cleanup_preserves_sibling_prefix_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "structure.pdb")
            extra = os.path.join(tmp, "structure_2.pdb")
            sibling = os.path.join(tmp, "structure-fold.pdb")
            for p in (out, extra, sibling):
                open(p, "w").close()
            gate.cleanup_outputs(out)
            self.assertFalse(os.path.exists(out))
            self.assertFalse(os.path.exists(extra))
            self.assertTrue(os.path.exists(sibling))

    def test_validate_only_rejects_unknown_target(self):
        gate.validate_only(["designs", "fold", "examples-binder"])
        with self.assertRaises(SystemExit):
            gate.validate_only(["not-a-real-case"])


if __name__ == "__main__":
    unittest.main()
