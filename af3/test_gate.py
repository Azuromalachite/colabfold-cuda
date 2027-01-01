"""Pure-CPU unit tests for af3/gate.py guards."""
import contextlib
import importlib.util
import io
import json
import os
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
    spec = importlib.util.spec_from_file_location("af3_gate_under_test", HERE / "gate.py")
    mod = importlib.util.module_from_spec(spec)
    with mock.patch.object(sys, "argv", [str(HERE / "gate.py")]), \
         mock.patch.object(gate_baseline, "cuda_baseline", return_value=str(HERE / "gate-baseline.json")):
        spec.loader.exec_module(mod)
    return mod


class Af3GateRunTests(unittest.TestCase):
    def setUp(self):
        self.gate = load_gate()

    def _make_side_effect(self, pdb_path, second_result, with_timing=True):
        state = {"n": 0}

        def _fake_run(cmd, **kwargs):
            state["n"] += 1
            if state["n"] == 1:
                with open(pdb_path, "w", encoding="utf-8") as f:
                    f.write("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 90.00           C\n")
                out = "mean pLDDT 90.00  pTM 0.8500\n"
                if with_timing:
                    out += "total 123.4 ms\n"
                return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")
            return second_result

        return _fake_run

    def test_ofold_6mrr_checks_backbone_even_with_normal_confidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.gate.TMP = tmp
            self.gate.SEQ_6MRR = "AAAA"
            pdb = Path(tmp) / "ofold-6mrr.pdb"

            def run_with(lengths):
                def fake(cmd, **kwargs):
                    lines = []
                    for r in range(1, 5):
                        for j, (atom, x) in enumerate((("N", 0.0), ("C", lengths[r - 1] if r < 4 else 0.0))):
                            lines.append(f"ATOM  {2 * r + j:5d} {atom:^4} ALA A{r:4d}    {x:8.3f}{0.:8.3f}{0.:8.3f}\n")
                    pdb.write_text("".join(lines), encoding="utf-8")
                    return subprocess.CompletedProcess(cmd, 0, stdout="mean pLDDT 90.00  pTM 0.95\n", stderr="")

                with mock.patch.object(self.gate.subprocess, "run", side_effect=fake):
                    return self.gate.run("ofold-6mrr", "ofold", [], [], None)

            self.assertNotIn("error", run_with([1.329, 1.329, 1.329]))
            self.assertNotIn("error", run_with([2.050, 1.329, 1.329]))
            self.assertIn("2/3 C-N", run_with([2.050, 1.329, 3.0])["error"])
            self.assertIn("non-finite", run_with([1.329, float("nan"), 1.329])["error"])

    def test_score_failure_returns_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.gate.TMP = tmp
            pdb = os.path.join(tmp, "case1.pdb")
            bad_score = subprocess.CompletedProcess(
                ["score.py"], 1, stdout="", stderr="ValueError: non-finite coordinates\n"
            )
            with mock.patch.object(self.gate.subprocess, "run", side_effect=self._make_side_effect(pdb, bad_score)):
                got = self.gate.run("case1", "af3", [], [], ["ref.pdb"])
            self.assertIn("error", got)
            self.assertIn("unscored", got["error"])

    def test_bonds_failure_returns_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.gate.TMP = tmp
            pdb = os.path.join(tmp, "case2.pdb")
            bad_bonds = subprocess.CompletedProcess(["bonds.py"], 1, stdout="", stderr="URLError: offline\n")
            with mock.patch.object(self.gate.subprocess, "run", side_effect=self._make_side_effect(pdb, bad_bonds)):
                got = self.gate.run("case2", "af3", [], [], None, codes="GOL")
            self.assertIn("error", got)
            self.assertIn("bonds failed", got["error"])

    def test_bonds_dash_fails_for_requested_classes_and_allows_absent_unrequested(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.gate.TMP = tmp
            pdb = os.path.join(tmp, "lig.pdb")
            dash_lig = subprocess.CompletedProcess(
                ["bonds.py"], 0,
                stdout="mainchain 0.012 (50)  sidechain 0.015 (80)  peptide 0.010 (49)  nucleic -  ligand -\n",
                stderr="",
            )
            with mock.patch.object(self.gate.subprocess, "run", side_effect=self._make_side_effect(pdb, dash_lig)):
                got = self.gate.run("lig", "af3", [], [], None, codes="GOL,SEP")
            self.assertIn("error", got)
            self.assertIn("ligand", got["error"])

            pdb_dna = os.path.join(tmp, "dna.pdb")
            with mock.patch.object(self.gate.subprocess, "run", side_effect=self._make_side_effect(pdb_dna, dash_lig)):
                got_dna = self.gate.run("dna", "af3", [], [], None, codes="DA,DC,DG,DT")
            self.assertIn("error", got_dna)
            self.assertIn("nucleic", got_dna["error"])

            # Modified base (5CM) + DNA requires both nucleic and ligand classes.
            pdb_5cm = os.path.join(tmp, "dna5cm.pdb")
            only_nuc = subprocess.CompletedProcess(
                ["bonds.py"], 0,
                stdout="mainchain -  sidechain -  peptide -  nucleic 0.044 (40)  ligand -\n",
                stderr="",
            )
            with mock.patch.object(self.gate.subprocess, "run", side_effect=self._make_side_effect(pdb_5cm, only_nuc)):
                got_5cm = self.gate.run("dna5cm", "af3", [], [], None, codes="DA,DC,DG,DT,5CM")
            self.assertIn("error", got_5cm)
            self.assertIn("ligand", got_5cm["error"])

            # Pure DNA case passes when nucleic is present and ligand is '-'.
            with mock.patch.object(self.gate.subprocess, "run", side_effect=self._make_side_effect(pdb_dna, only_nuc)):
                got_dna_ok = self.gate.run("dna", "af3", [], [], None, codes="DA,DC,DG,DT")
            self.assertNotIn("error", got_dna_ok)
            self.assertEqual(got_dna_ok["nucleic"], 0.044)
            self.assertNotIn("ligand", got_dna_ok)

            # Pure ligand case passes when ligand is present and nucleic is '-'.
            only_lig = subprocess.CompletedProcess(
                ["bonds.py"], 0,
                stdout="mainchain 0.012 (50)  sidechain 0.015 (80)  peptide 0.010 (49)  nucleic -  ligand 0.022 (6)\n",
                stderr="",
            )
            with mock.patch.object(self.gate.subprocess, "run", side_effect=self._make_side_effect(pdb, only_lig)):
                got_lig_ok = self.gate.run("lig", "af3", [], [], None, codes="GOL")
            self.assertNotIn("error", got_lig_ok)
            self.assertEqual(got_lig_ok["ligand"], 0.022)
            self.assertNotIn("nucleic", got_lig_ok)

    def test_stale_affinity_json_removed_before_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.gate.TMP = tmp
            pdb = os.path.join(tmp, "aff.pdb")
            stale_aff = os.path.join(tmp, "aff_affinity.json")
            with open(stale_aff, "w", encoding="utf-8") as f:
                f.write('{"stale": true}\n')

            def _fake_run(cmd, **kwargs):
                with open(pdb, "w", encoding="utf-8") as f:
                    f.write("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 90.00           C\n")
                out = (
                    f"-> {self.gate.ATP_STANDARDISED}\n"
                    "mean pLDDT 95.00  pTM 0.9500\n"
                    "affinity: log10(IC50 / uM) -0.1421  binder probability 0.3305\n"
                )
                return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

            with mock.patch.object(self.gate.subprocess, "run", side_effect=_fake_run):
                got = self.gate.run("aff", "boltz2", ["--affinity=B"], [], None)
            self.assertIn("error", got)
            self.assertIn("affinity", got["error"])
            self.assertFalse(os.path.exists(stale_aff))

    def test_defaults_and_invalid_selections_do_not_prepare_template(self):
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch.object(self.gate, "ofold_template_job", side_effect=AssertionError("unexpected zstd")), \
             mock.patch.object(self.gate, "run_defaults_rows", return_value=None) as defaults, \
             contextlib.redirect_stdout(io.StringIO()):
            self.gate.TMP = tmp
            with mock.patch.object(sys, "argv", ["gate.py", "--only=defaults"]):
                self.gate.main()
            defaults.assert_called_once_with()
            with mock.patch.object(sys, "argv", ["gate.py", "--only=ofold,typo"]), \
                 self.assertRaisesRegex(SystemExit, "unknown --only selection 'typo'.*ofold-5caj-template"):
                self.gate.main()

    def test_template_prepared_for_full_model_and_named_selections(self):
        name = "ofold-5caj-template"
        for only in (None, ["ofold"], [name]):
            with self.subTest(only=only), \
                 mock.patch.object(self.gate, "ofold_template_job", return_value="job.json") as prepare:
                folds = self.gate.cases() if only is None else self.gate.cases(only)
                prepare.assert_called_once()
                self.assertEqual([c[2] for c in folds if c[0] == name], [["--job=job.json"]])

    def test_atomic_baseline_write_preserves_existing_on_serialization_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            base_path = Path(tmp) / "gate-baseline.json"
            original = '{"af3-6mrr": {"plddt": 87.77, "ptm": "0.7653", "rmsd": 0.616}}\n'
            base_path.write_text(original, encoding="utf-8")
            self.gate.BASELINE = str(base_path)
            self.gate.TMP = tmp
            nan_result = {"rmsd": 0.6, "plddt": float("nan"), "ptm": "0.7653", "ms": 10.0}
            with mock.patch.object(self.gate, "run", return_value=nan_result), \
                 mock.patch.object(sys, "argv", ["gate.py", "--write", "--only=af3-6mrr"]), \
                 contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(ValueError):
                    self.gate.main()
            self.assertEqual(base_path.read_text(encoding="utf-8"), original)
            self.assertFalse(Path(str(base_path) + ".part").exists())

    def test_write_refused_when_case_failed(self):
        with tempfile.TemporaryDirectory() as tmp:
            base_path = Path(tmp) / "gate-baseline.json"
            original = '{"af3-6mrr": {"plddt": 87.77, "ptm": "0.7653", "rmsd": 0.616}}\n'
            base_path.write_text(original, encoding="utf-8")
            self.gate.BASELINE = str(base_path)
            self.gate.TMP = tmp
            with mock.patch.object(self.gate, "run", return_value={"error": "fold failed"}), \
                 mock.patch.object(sys, "argv", ["gate.py", "--write", "--only=af3-6mrr"]), \
                 contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    self.gate.main()
            self.assertEqual(ctx.exception.code, 1)
            self.assertEqual(base_path.read_text(encoding="utf-8"), original)

    def test_served_seeds_cleans_stale_pdbs_and_catches_called_process_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.gate.TMP = tmp
            stale = Path(tmp) / "served-seed-a.pdb"
            stale.write_text("ATOM stale\n", encoding="utf-8")

            class FakeProc:
                def poll(self):
                    return None
                def terminate(self):
                    pass
                def wait(self, timeout=None):
                    return 0

            def fake_popen(cmd, stdout=None, stderr=None):
                stdout.write("af3: serving jobs\n")
                stdout.flush()
                return FakeProc()

            def fake_run(cmd, **kwargs):
                raise subprocess.CalledProcessError(2, cmd, output=b"", stderr=b"client boom\n")

            with mock.patch.object(self.gate.subprocess, "Popen", side_effect=fake_popen), \
                 mock.patch.object(self.gate.subprocess, "run", side_effect=fake_run):
                err = self.gate.served_seeds()
            self.assertIsInstance(err, str)
            self.assertIn("exit 2", err)
            self.assertFalse(stale.exists())

    def test_served_seeds_startup_timeout_returns_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.gate.TMP = tmp

            class HangingProc:
                def __init__(self):
                    self.terminated = False
                def poll(self):
                    return None
                def terminate(self):
                    self.terminated = True
                def wait(self, timeout=None):
                    return 0

            proc = HangingProc()

            def warning_only(cmd, stdout=None, stderr=None):
                stdout.write("LF_EXAMPLE invalid, preserving fallback\n")
                stdout.flush()
                return proc

            run_mock = mock.Mock()
            with mock.patch.object(self.gate.subprocess, "Popen", side_effect=warning_only), \
                 mock.patch.object(self.gate.subprocess, "run", run_mock), \
                 mock.patch.object(self.gate.time, "sleep", lambda _: None):
                err = self.gate.served_seeds()
            self.assertIsInstance(err, str)
            self.assertIn("timed out", err)
            self.assertTrue(proc.terminated)
            run_mock.assert_not_called()

    def test_write_only_non_fold_arm_does_not_write_empty_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "gate-baseline.h100.json"
            self.gate.BASELINE = str(missing)
            self.gate.TMP = tmp
            with mock.patch.object(self.gate, "cases", return_value=[]), \
                 mock.patch.object(self.gate, "run_defaults_rows", return_value=None), \
                 mock.patch.object(sys, "argv", ["gate.py", "--write", "--only=defaults"]), \
                 contextlib.redirect_stdout(io.StringIO()):
                self.gate.main()
            self.assertFalse(missing.exists())

            existing = Path(tmp) / "gate-baseline.existing.json"
            original = '{"af3-6mrr": {"plddt": 87.77, "ptm": "0.7653", "rmsd": 0.616}}\n'
            existing.write_text(original, encoding="utf-8")
            self.gate.BASELINE = str(existing)
            with mock.patch.object(self.gate, "cases", return_value=[]), \
                 mock.patch.object(self.gate, "run_defaults_rows", return_value=None), \
                 mock.patch.object(sys, "argv", ["gate.py", "--write", "--only=defaults"]), \
                 contextlib.redirect_stdout(io.StringIO()):
                self.gate.main()
            self.assertEqual(existing.read_text(encoding="utf-8"), original)

    def test_served_seeds_cleans_stale_serve_dir_rejects_empty_pdb_and_kills_hung_server(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.gate.TMP = tmp
            stale_dir = Path(tmp) / "served-seeds"
            stale_dir.mkdir()
            stale_file = stale_dir / "stale.job"
            stale_file.write_text("stale\n", encoding="utf-8")

            class StuckProc:
                def __init__(self):
                    self.terminated = False
                    self.killed = False
                    self.waits = []
                def poll(self):
                    return None
                def terminate(self):
                    self.terminated = True
                def kill(self):
                    self.killed = True
                def wait(self, timeout=None):
                    self.waits.append(timeout)
                    if timeout is not None:
                        raise subprocess.TimeoutExpired(["cf-af3"], timeout)
                    return -9

            proc = StuckProc()

            def fake_popen(cmd, stdout=None, stderr=None):
                self.assertFalse(stale_file.exists())
                assert stdout is not None
                stdout.write("af3: serving jobs\n")
                stdout.flush()
                return proc

            def fake_run_empty(cmd, **kwargs):
                out = next(a.split("=", 1)[1] for a in cmd if a.startswith("--out="))
                Path(out).write_text("END\n", encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0, b"", b"")

            with mock.patch.object(self.gate.subprocess, "Popen", side_effect=fake_popen), \
                 mock.patch.object(self.gate.subprocess, "run", side_effect=fake_run_empty):
                err = self.gate.served_seeds()
            self.assertIsInstance(err, str)
            self.assertIn("no ATOM", err)
            self.assertTrue(proc.terminated)
            self.assertTrue(proc.killed)
            self.assertEqual(proc.waits, [60, None])

    def test_command_seeds_valid_missing_empty_identical_and_hung_server(self):
        atom1 = "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 90.00           C\n"
        atom7 = "ATOM      1  CA  ALA A   1       1.000   0.000   0.000  1.00 90.00           C\n"

        def run_case(mode, hang_teardown=False):
            with tempfile.TemporaryDirectory() as tmp:
                self.gate.TMP = tmp

                class Proc:
                    def __init__(self):
                        self.killed = False
                        self.waits = []
                    def poll(self):
                        return None
                    def terminate(self):
                        pass
                    def kill(self):
                        self.killed = True
                    def wait(self, timeout=None):
                        self.waits.append(timeout)
                        if hang_teardown and timeout is not None:
                            raise subprocess.TimeoutExpired(["cf-af3"], timeout)
                        return -9 if hang_teardown else 0

                proc = Proc()

                def fake_popen(cmd, stdout=None, stderr=None):
                    assert stdout is not None
                    stdout.write("serving\n" if mode == "bare" else "af3: serving jobs\n")
                    stdout.flush()
                    return proc

                def fake_run(cmd, **kwargs):
                    batch = next((a.split("=", 1)[1] for a in cmd if a.startswith("--batch=")), None)
                    if batch:
                        root = Path(batch).parent
                        (root / "batch1.pdb").write_text(atom1 if mode != "empty" else "END\n", encoding="utf-8")
                        (root / "batch7.pdb").write_text(atom7 if mode != "empty" else "END\n", encoding="utf-8")
                        return subprocess.CompletedProcess(cmd, 0, "", "")
                    out = next(a.split("=", 1)[1] for a in cmd if a.startswith("--out="))
                    if mode == "missing" and out.endswith("served1.pdb"):
                        return subprocess.CompletedProcess(cmd, 0, "", "")
                    if mode == "empty":
                        Path(out).write_text("END\n", encoding="utf-8")
                    elif mode == "identical":
                        Path(out).write_text(atom1, encoding="utf-8")
                    elif out.endswith("cold7.pdb"):
                        Path(out).write_text(atom7, encoding="utf-8")
                    else:
                        Path(out).write_text(atom1, encoding="utf-8")
                    return subprocess.CompletedProcess(cmd, 0, "", "")

                with mock.patch.object(self.gate.subprocess, "Popen", side_effect=fake_popen), \
                     mock.patch.object(self.gate.subprocess, "run", side_effect=fake_run), \
                     mock.patch.object(self.gate.time, "sleep", return_value=None):
                    err = self.gate.command_seeds()
                return err, proc

        err_ok, proc_ok = run_case("valid", hang_teardown=True)
        self.assertIsNone(err_ok)
        self.assertTrue(proc_ok.killed)
        self.assertEqual(proc_ok.waits, [60, None])

        err_bare, _ = run_case("bare")
        self.assertIsInstance(err_bare, str)
        self.assertIn("timed out before serving", err_bare)

        err_missing, _ = run_case("missing")
        self.assertIsInstance(err_missing, str)
        self.assertIn("did not write", err_missing)

        err_empty, _ = run_case("empty")
        self.assertIsInstance(err_empty, str)
        self.assertIn("no ATOM", err_empty)

        err_same, _ = run_case("identical")
        self.assertIsInstance(err_same, str)
        self.assertIn("same structure", err_same)

if __name__ == "__main__":
    unittest.main()
