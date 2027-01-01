"""A successful fold still needs all three correctness comparisons."""
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

if __package__:
    from .test_check_multigpu import cm
else:
    from test_check_multigpu import cm


class RequiredScores(unittest.TestCase):
    def check_run(self, first, expected):
        good = subprocess.CompletedProcess([], 0, "CA RMSD 0.000 A\n", "")
        with tempfile.TemporaryDirectory() as tmp:
            args = ["check", "--skip-build", "--gpus=1", "--sizes=", f"--out={tmp}"]
            with mock.patch.object(sys, "argv", args), \
                 mock.patch.object(cm, "chains", return_value={"A": "X", "B": "Y"}), \
                 mock.patch.object(cm, "fold", return_value={"ok": True}), \
                 mock.patch.object(cm.subprocess, "run", side_effect=[good, *first, good, good, good]), \
                 mock.patch("sys.stdout", new=io.StringIO()):
                code = 0
                try:
                    cm.main()
                except SystemExit as exc:
                    code = exc.code
            self.assertEqual(code, expected)
            rows = json.loads((Path(tmp) / "multigpu-report.json").read_text())["correctness"]
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[1]["many_vs_one"], 0)
            return rows[0]

    def test_nonzero_scorer_cannot_pass_even_when_it_prints_a_number(self):
        good = subprocess.CompletedProcess([], 0, "CA RMSD 0.250 A\n", "")
        failed = subprocess.CompletedProcess([], 1, good.stdout, "")
        row = self.check_run([failed, good, good], 1)
        self.assertIsNone(row["one_vs_crystal"])

    def test_missing_score_fails(self):
        good = subprocess.CompletedProcess([], 0, "CA RMSD 0.000 A\n", "")
        missing = subprocess.CompletedProcess([], 0, "", "")
        row = self.check_run([good, missing, good], 1)
        self.assertIsNone(row["many_vs_crystal"])

    def test_nonfinite_score_fails(self):
        good = subprocess.CompletedProcess([], 0, "CA RMSD 0.000 A\n", "")
        invalid = subprocess.CompletedProcess([], 0, "CA RMSD nan A\n", "")
        row = self.check_run([good, good, invalid], 1)
        self.assertIsNone(row["many_vs_one"])

    def test_score_must_be_a_complete_finite_number(self):
        for token in ("0.01bad", "1e999", "inf", "-1"):
            bad = subprocess.CompletedProcess([], 0, f"CA RMSD {token} A\n", "")
            with mock.patch.object(cm.subprocess, "run", return_value=bad):
                self.assertIsNone(cm.rmsd("a", "b", "A"), token)

    def test_crystal_columns_do_not_have_to_clear_a_cutoff(self):
        # one_vs_crystal and many_vs_crystal are recorded, not gated: check-multigpu.py keeps no baseline for
        # them to drift from, which TOL_MANY_VS_ONE's own comment states. So a large crystal RMSD must still
        # exit 0. many_vs_one IS gated, so it is held inside the tolerance here rather than sharing the 15.125.
        far = subprocess.CompletedProcess([], 0, "CA RMSD 15.125 A\n", "")
        near = subprocess.CompletedProcess([], 0, "CA RMSD 0.010 A\n", "")
        row = self.check_run([far, far, near], 0)
        self.assertEqual(row["one_vs_crystal"], 15.125)
        self.assertEqual(row["many_vs_crystal"], 15.125)
        self.assertEqual(row["many_vs_one"], 0.010)

    def test_many_vs_one_past_the_tolerance_fails(self):
        near = subprocess.CompletedProcess([], 0, "CA RMSD 0.010 A\n", "")
        over = cm.TOL_MANY_VS_ONE + 0.01
        far = subprocess.CompletedProcess([], 0, f"CA RMSD {over:.3f} A\n", "")
        row = self.check_run([near, near, far], 1)
        self.assertGreater(row["many_vs_one"], cm.TOL_MANY_VS_ONE)


if __name__ == "__main__":
    unittest.main()
