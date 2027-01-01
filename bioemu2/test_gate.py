"""Pure-CPU unit tests for bioemu2/gate.py guards."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent


def load_gate():
    repo = HERE.parent
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    import gate_baseline
    spec = importlib.util.spec_from_file_location("bioemu2_gate_under_test", HERE / "gate.py")
    mod = importlib.util.module_from_spec(spec)
    with mock.patch.object(sys, "argv", [str(HERE / "gate.py")]), \
         mock.patch.object(gate_baseline, "cuda_baseline", return_value=str(HERE / "gate-baseline.json")):
        spec.loader.exec_module(mod)
    return mod


def write_ca_pdb(path, coords):
    lines = []
    for idx, (x, y, z) in enumerate(coords, 1):
        lines.append(f"ATOM  {idx:5d}  CA  ALA A{idx:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 90.00           C\n")
    lines.append("END\n")
    Path(path).write_text("".join(lines), encoding="utf-8")


class BioEmu2GateTests(unittest.TestCase):
    def setUp(self):
        self.gate = load_gate()

    def test_bonds_checks_returncode(self):
        with mock.patch.object(
            self.gate.subprocess, "run",
            return_value=subprocess.CompletedProcess(["bonds.py"], 1, "", "bad residue\n"),
        ):
            got = self.gate.bonds("dummy.pdb", "GOL,SEP")
        self.assertIn("error", got)
        self.assertIn("bonds:", got["error"])

    def test_score6mrr_rejects_ca_count_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            short_pdb = Path(tmp) / "short.pdb"
            write_ca_pdb(short_pdb, [(0.0, 0.0, 0.0), (3.8, 0.0, 0.0)])
            score = self.gate.fold_cases("")["6mrr"][2]
            got = score([str(short_pdb)])
        self.assertIn("error", got)
        self.assertIn("CA atoms", got["error"])

    def test_non_ca_nonfinite_in_later_sample(self):
        with tempfile.TemporaryDirectory() as tmp:
            first, second = Path(tmp) / "6mrr-crystal.pdb", Path(tmp) / "sample-1.pdb"
            write_ca_pdb(first, [(0., 0., 0.), (3.8, 0., 0.)])
            self.gate.FIX = tmp
            self.gate.TMP = tmp
            (Path(tmp) / "6mrr.pdb").write_text(first.read_text())
            score = self.gate.fold_cases("")["6mrr"][2]
            samples = [str(first), str(second)]
            for rec, value in (("ATOM", "nan"), ("HETATM", "-inf"), ("HETATM", "inf")):
                row = f"{rec:<6}{3:5d}  CB  ALA A{1:4d}    {1.:8.3f}{2.:8.3f}{value:>8}  1.00 90.00           C\n"
                second.write_text(first.read_text().replace("END\n", row + "END\n"))
                with self.subTest(rec=rec, value=value), \
                     mock.patch.object(self.gate, "kabsch_rmsd", return_value=0.), \
                     mock.patch.object(self.gate, "fold", return_value=(samples, "ok", None)):
                    self.assertEqual(self.gate.ca(first), self.gate.ca(second))
                    for got in (score(samples), self.gate.propagation("")):
                        self.assertIn("sample-1.pdb: non-finite coordinates on line 3", got["error"])

    def test_nucleic_checks_later_samples_without_requiring_ca(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(self.gate, "bonds", return_value={"ok": 1}) as bonds:
            first, second = Path(tmp) / "a.pdb", Path(tmp) / "b.pdb"
            write_ca_pdb(first, [(1., 2., 3.)])
            row = first.read_text().replace(" CA ", " P  ")
            first.write_text(row)
            score = self.gate.fold_cases("")["rna-dna"][2]
            self.assertEqual(score([str(first)]), {"ok": 1})
            for bad in ("END\n", "ATOM      1\n", row.replace("3.000", "  nan"), row.replace("3.000", "*****")):
                second.write_text(bad)
                self.assertIn("b.pdb:", score([str(first), str(second)])["error"])
            bonds.assert_called_once()

    def test_chain_ok_handles_single_ca_without_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            one_ca = Path(tmp) / "one.pdb"
            write_ca_pdb(one_ca, [(0.0, 0.0, 0.0)])
            med, ok = self.gate.chain_ok(str(one_ca))
        self.assertFalse(ok)
        self.assertNotEqual(med, med)  # NaN

    def test_propagation_handles_single_frame_without_zero_division(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.gate.TMP = tmp
            start = Path(tmp) / "6mrr.pdb"
            write_ca_pdb(start, [(0.0, 0.0, 0.0), (3.8, 0.0, 0.0)])
            with mock.patch.object(self.gate, "fold", return_value=([str(start)], "ok", None)):
                got = self.gate.propagation("")
        self.assertIn("error", got)
        self.assertIn("at least 2", got["error"])

    def test_only_accepts_6mrr_propagation_and_rejects_unknown(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.gate.BASELINE = str(Path(tmp) / "missing.json")
            with mock.patch.object(sys, "argv", ["gate.py", "--only=6mrr-propagation"]), \
                 mock.patch.object(self.gate, "propagation", return_value={"frames": 2, "step1": 1.0, "caca": 3.8}) as prop:
                self.gate.main()
            prop.assert_called_once()

        for bad in (["gate.py", "--only"], ["gate.py", "--only=folds", "--only=6mrr"], ["gate.py", "--only=unknown-arm"]):
            with mock.patch.object(sys, "argv", bad):
                with self.assertRaises(SystemExit):
                    self.gate.main()

    def test_only_oracles_fails_when_zero_oracles_ran(self):
        with mock.patch.object(sys, "argv", ["gate.py", "--only=oracles"]):
            with self.assertRaises(SystemExit) as cm:
                self.gate.main()
        self.assertEqual(cm.exception.code, 1)

    def test_write_does_not_overwrite_baseline_on_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            baseline = Path(tmp) / "gate-baseline.json"
            original = {"6mrr": {"rmsd": 1.0, "mean": 1.1, "best": 0.9, "caca": 3.8}}
            baseline.write_text(json.dumps(original), encoding="utf-8")
            self.gate.BASELINE = str(baseline)
            with mock.patch.object(sys, "argv", ["gate.py", "--only=6mrr", "--write"]), \
                 mock.patch.object(self.gate, "fold", return_value=(None, "oom\n", None)):
                with self.assertRaises(SystemExit) as cm:
                    self.gate.main()
            self.assertEqual(cm.exception.code, 1)
            self.assertEqual(json.loads(baseline.read_text(encoding="utf-8")), original)

    def test_write_only_non_fold_arm_does_not_write_empty_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            dump = Path(tmp) / "dump.json"
            dump.write_text("{}", encoding="utf-8")
            missing = Path(tmp) / "gate-baseline.h100.json"
            self.gate.BASELINE = str(missing)
            argv = ["gate.py", "--write", "--only=oracles", f"--weights-f32={tmp}"]
            with mock.patch.object(sys, "argv", argv), \
                 mock.patch.object(self.gate, "oracle_cases", return_value=[("case", "job.json", str(dump), [], [])]), \
                 mock.patch.object(self.gate, "oracle_pair", return_value=[("f32", ({"s_init": 1e-7}, None))]), \
                 contextlib.redirect_stdout(io.StringIO()):
                self.gate.main()
            self.assertFalse(missing.exists())

            existing = Path(tmp) / "gate-baseline.existing.json"
            original = '{"6mrr": {"best": 0.9, "caca": 3.8, "mean": 1.1, "rmsd": 1.0}}\n'
            existing.write_text(original, encoding="utf-8")
            self.gate.BASELINE = str(existing)
            with mock.patch.object(sys, "argv", argv), \
                 mock.patch.object(self.gate, "oracle_cases", return_value=[("case", "job.json", str(dump), [], [])]), \
                 mock.patch.object(self.gate, "oracle_pair", return_value=[("f32", ({"s_init": 1e-7}, None))]), \
                 contextlib.redirect_stdout(io.StringIO()):
                self.gate.main()
            self.assertEqual(existing.read_text(encoding="utf-8"), original)

    def test_write_cleans_part_on_serialization_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            baseline = Path(tmp) / "gate-baseline.json"
            original = '{"6mrr": {"best": 0.9, "caca": 3.8, "mean": 1.1, "rmsd": 1.0}}\n'
            baseline.write_text(original, encoding="utf-8")
            self.gate.BASELINE = str(baseline)
            with mock.patch.object(sys, "argv", ["gate.py", "--write", "--only=6mrr-propagation"]), \
                 mock.patch.object(self.gate, "propagation",
                                   return_value={"frames": 2, "step1": float("nan"), "caca": 3.8}), \
                 contextlib.redirect_stdout(io.StringIO()), \
                 self.assertRaises(ValueError):
                self.gate.main()
            self.assertEqual(baseline.read_text(encoding="utf-8"), original)
            self.assertFalse(Path(str(baseline) + ".part").exists())

    def test_option_rejects_missing_empty_and_duplicate_values(self):
        with mock.patch.object(sys, "argv", ["gate.py"]):
            self.assertEqual(self.gate.option("weights", "/fb"), "/fb")
            self.assertEqual(self.gate.option("weights-f32", ""), "")
        with mock.patch.object(sys, "argv", ["gate.py", "--weights=/a", "--weights-f32=/b"]):
            self.assertEqual(self.gate.option("weights", ""), "/a")
            self.assertEqual(self.gate.option("weights-f32", ""), "/b")
        for flag in ("weights", "weights-f32"):
            for bad_argv, pattern in (
                (["gate.py", f"--{flag}", "/tmp/w"], "requires a value"),
                (["gate.py", f"--{flag}="], "requires a value"),
                (["gate.py", f"--{flag}=/a", f"--{flag}=/b"], f"duplicate --{flag}"),
                (["gate.py", f"--{flag}=/a", f"--{flag}"], f"duplicate --{flag}"),
            ):
                with self.subTest(flag=flag, argv=bad_argv), mock.patch.object(sys, "argv", bad_argv), \
                     self.assertRaisesRegex(SystemExit, pattern):
                    self.gate.option(flag, "")

    def test_fold_rejects_missing_sample_1_and_accepts_contiguous(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.gate.TMP = tmp

            def make_child(indices):
                def child(cmd, **kwargs):
                    (Path(tmp) / "case.pdb").touch()
                    for k in indices:
                        (Path(tmp) / f"case_sample-{k}.pdb").touch()
                    return subprocess.CompletedProcess(cmd, 0, "", "")
                return child

            with mock.patch.object(self.gate.subprocess, "run", side_effect=make_child((2, 3, 4, 5))):
                samples, msg, _ = self.gate.fold("case", [])
            self.assertIsNone(samples)
            self.assertIn("gap", msg)

            with mock.patch.object(self.gate.subprocess, "run", side_effect=make_child((1, 2, 3, 4))):
                samples, _, _ = self.gate.fold("case", [])
            self.assertIsNotNone(samples)
            self.assertEqual(len(samples), 5)

    def test_oracle_empty_got_and_nan_worst_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            dump = Path(tmp) / "dump.json"
            dump.write_text("{}", encoding="utf-8")
            argv = ["gate.py", "--only=oracles", f"--weights-f32={tmp}"]

            # Empty ordinary stages dict must fail cleanly without max() ValueError.
            buf = io.StringIO()
            with mock.patch.object(sys, "argv", argv), \
                 mock.patch.object(self.gate, "oracle_cases", return_value=[("case", "job.json", str(dump), [], [])]), \
                 mock.patch.object(self.gate, "oracle_pair",
                                   return_value=[("f32", ({"vjp0, d/dx (network)": 1e-6}, None))]), \
                 contextlib.redirect_stdout(buf), \
                 self.assertRaises(SystemExit) as cm:
                self.gate.main()
            self.assertEqual(cm.exception.code, 1)
            self.assertIn("no ordinary oracle stages", buf.getvalue())

            # NaN stage must be selected as worst instead of silently skipped by max().
            buf = io.StringIO()
            with mock.patch.object(sys, "argv", argv), \
                 mock.patch.object(self.gate, "oracle_cases", return_value=[("case", "job.json", str(dump), [], [])]), \
                 mock.patch.object(self.gate, "oracle_pair",
                                   return_value=[("f32", ({"s_init": 1e-7, "z_init": float("nan")}, None))]), \
                 contextlib.redirect_stdout(buf), \
                 self.assertRaises(SystemExit) as cm:
                self.gate.main()
            self.assertEqual(cm.exception.code, 1)
            self.assertIn("(z_init)", buf.getvalue())
            self.assertIn("FAILED", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
