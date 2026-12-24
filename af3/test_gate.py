import os
import subprocess
import tempfile
import unittest
from unittest import mock

import gate


class Af3GateRunTests(unittest.TestCase):
    def _make_side_effect(self, pdb_path, second_result, with_timing=True):
        state = {"n": 0}

        def _fake_run(cmd, **kwargs):
            state["n"] += 1
            if state["n"] == 1:
                with open(pdb_path, "w") as f:
                    f.write("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 90.00           C\n")
                out = "mean pLDDT 90.00  pTM 0.8500\n"
                if with_timing:
                    out += "total 123.4 ms\n"
                return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")
            return second_result

        return _fake_run

    def test_score_failure_returns_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            old_tmp = gate.TMP
            gate.TMP = tmp
            try:
                pdb = os.path.join(tmp, "case1.pdb")
                bad_score = subprocess.CompletedProcess(
                    ["score.py"], 1, stdout="", stderr="ValueError: non-finite coordinates\n"
                )
                with mock.patch.object(gate.subprocess, "run", side_effect=self._make_side_effect(pdb, bad_score)):
                    got = gate.run("case1", "af3", [], [], ["ref.pdb"])
                self.assertIn("error", got)
                self.assertIn("unscored", got["error"])
            finally:
                gate.TMP = old_tmp

    def test_bonds_failure_returns_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            old_tmp = gate.TMP
            gate.TMP = tmp
            try:
                pdb = os.path.join(tmp, "case2.pdb")
                bad_bonds = subprocess.CompletedProcess(["bonds.py"], 1, stdout="", stderr="URLError: offline\n")
                with mock.patch.object(gate.subprocess, "run", side_effect=self._make_side_effect(pdb, bad_bonds)):
                    got = gate.run("case2", "af3", [], [], None, codes="GOL")
                self.assertIn("error", got)
                self.assertIn("bonds failed", got["error"])
            finally:
                gate.TMP = old_tmp


if __name__ == "__main__":
    unittest.main()
