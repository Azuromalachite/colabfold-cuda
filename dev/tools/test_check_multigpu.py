"""Pure-CPU unit tests for dev/tools/check-multigpu.py."""
import importlib.util
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

MOD_PATH = Path(__file__).resolve().with_name("check-multigpu.py")
SPEC = importlib.util.spec_from_file_location("check_multigpu", MOD_PATH)
cm = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cm)


class CheckMultiGpuTest(unittest.TestCase):
    def test_fold_timeout_rejects_partial_output_and_stops_ranks(self):
        with tempfile.TemporaryDirectory() as td, mock.patch.object(cm, "BIN", sys.executable), \
             mock.patch.object(cm, "Peak") as peak:
            peak.return_value.__enter__.return_value.peak = {0: 123}
            out = Path(td) / "out.pdb"
            # The worker inherits the output pipes. Killing only the launcher
            # leaves it able to overwrite the partial file after the deadline.
            worker = f"import time; time.sleep(3); open({str(out)!r}, 'w').write('late')"
            launcher = (f"import subprocess, sys; p = subprocess.Popen([sys.executable, '-c', {worker!r}]); "
                        f"open({str(out)!r}, 'w').write('partial'); p.wait()")
            args = types.SimpleNamespace(model="", fold_timeout=1)
            result = cm.fold(args, 2, ["-c", launcher], out)
            self.assertFalse(result["ok"])
            self.assertEqual(result["timeout_s"], 1)
            self.assertEqual(result["peak_mib"], {0: 123})
            self.assertGreaterEqual(result["wall_s"], 1)
            self.assertEqual(out.read_text(), "partial")

    def test_cuda_visible_devices_counts_valid_prefix(self):
        for val, expected in (
            ("", 0),
            ("-1", 0),
            ("NoDevFiles", 0),
            ("0,-1", 1),
            ("0,1", 2),
            ("GPU-1234abcd-5678,MIG-abcd-1234", 2),
            ("0, 1", 2),
            ("0,\t1", 2),
            (" GPU-1234abcd", 0),
            ("GPU-1234abcd, GPU-5678abcd", 1),
            ("GPU-1234abcd,\tGPU-5678abcd", 1),
            ("GPU-1234abcd ,GPU-5678abcd", 2),
            ("0, ,1", 1),
        ):
            with self.subTest(val=val), \
                 mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": val}, clear=False), \
                 mock.patch.object(cm.subprocess, "run") as smi:
                self.assertEqual(cm.gpu_count(), expected)
                smi.assert_not_called()

    def test_peak_follows_cuda_rank_order(self):
        def get_uuid(buf, device):
            buf.raw = bytes([device.value]) * 16
            return 0

        def get_device(ptr, rank):
            ptr._obj.value = 2 - rank
            return 0

        driver = types.SimpleNamespace(cuInit=lambda _: 0, cuDeviceGet=get_device, cuDeviceGetUuid_v2=get_uuid)
        with mock.patch.object(cm.ctypes, "CDLL", return_value=driver):
            self.assertEqual(cm.rank_uuids(1), {"GPU-02020202-0202-0202-0202-020202020202"})
            driver.cuDeviceGetUuid_v2 = lambda buf, device: 1
            self.assertEqual(cm.rank_uuids(1), set())

    def test_peak_uses_only_the_requested_cuda_ranks(self):
        smi = types.SimpleNamespace(returncode=0, stdout="0, GPU-a, 8000\n1, GPU-b, 512\n")
        with mock.patch.object(cm.subprocess, "run", return_value=smi):
            self.assertEqual(cm.memory_used({"GPU-b"}), {1: 512})
            self.assertEqual(cm.memory_used({"GPU-b", "GPU-a"}), {0: 8000, 1: 512})
            self.assertEqual(cm.memory_used({"GPU-missing"}), {})
            self.assertEqual(cm.memory_used({"GPU-b", "GPU-missing"}), {})

    def test_smi_timeout_skips_sample_and_bounds_discovery(self):
        timeout = cm.subprocess.TimeoutExpired(["nvidia-smi"], cm._SMI_TIMEOUT_S)
        with mock.patch.dict(os.environ), mock.patch.object(cm.subprocess, "run", side_effect=timeout) as smi:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            self.assertIsNone(cm.gpu_count())
            self.assertEqual(cm.memory_used({"GPU-a"}), {})
            self.assertEqual(smi.call_count, 2)
            for _, kwargs in smi.call_args_list:
                self.assertEqual(kwargs["timeout"], cm._SMI_TIMEOUT_S)

    def test_wall_excludes_monitor_shutdown(self):
        now = 0.0

        def finish(*args):
            nonlocal now
            now += 0.5

        def run(*args, **kwargs):
            nonlocal now
            now += 0.1
            return types.SimpleNamespace(returncode=0, stdout="", stderr="")

        with tempfile.TemporaryDirectory() as td, mock.patch.object(cm, "Peak") as peak, \
             mock.patch.object(cm.subprocess, "run", side_effect=run), \
             mock.patch.object(cm.time, "monotonic", lambda: now), mock.patch.object(cm.time, "time", lambda: now):
            peak.return_value.__exit__.side_effect = finish
            result = cm.fold(types.SimpleNamespace(model=""), 1, [], Path(td) / "out.pdb")
            peak.assert_called_once_with(1)
            self.assertEqual(result["wall_s"], 0.1)

    def test_fold_removes_stale_output_and_rejects_empty_file(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "5caj-1.pdb"
            out.write_text("STALE PDB\n", encoding="utf-8")
            args = types.SimpleNamespace(model="")
            with mock.patch.object(cm, "Peak") as peak_cls, \
                 mock.patch.object(cm.subprocess, "run",
                                   return_value=types.SimpleNamespace(returncode=0, stdout="", stderr="")):
                peak_cls.return_value.__enter__.return_value = types.SimpleNamespace(peak={})
                res = cm.fold(args, 1, [], out)
            self.assertFalse(res["ok"])
            self.assertFalse(out.exists())

            # Empty (0-byte) output written by cf-af3 must also fail ok.
            def write_empty(cmd, **kw):
                out.write_bytes(b"")
                return types.SimpleNamespace(returncode=0, stdout="", stderr="")

            with mock.patch.object(cm, "Peak") as peak_cls, \
                 mock.patch.object(cm.subprocess, "run", side_effect=write_empty):
                peak_cls.return_value.__enter__.return_value = types.SimpleNamespace(peak={})
                res2 = cm.fold(args, 1, [], out)
            self.assertFalse(res2["ok"])

    def test_rmsd_returns_none_on_nonzero_exit(self):
        with mock.patch.object(cm.subprocess, "run",
                               return_value=types.SimpleNamespace(returncode=1, stdout="CA RMSD 0.000\n", stderr="")):
            self.assertIsNone(cm.rmsd("a.pdb", "b.pdb", "A"))

    def test_main_rejects_zero_gpus_and_uses_distinct_paths_for_one_gpu(self):
        with mock.patch.object(sys, "argv", ["check-multigpu.py", "--skip-build", "--sizes="]), \
             mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}, clear=False):
            with self.assertRaises(SystemExit) as ctx:
                cm.main()
            self.assertNotEqual(ctx.exception.code, 0)

        # With --gpus=1, one and many must write to distinct files (not overwrite each other).
        with tempfile.TemporaryDirectory() as td:
            seen_outs = []

            def fake_fold(args, gpus, flags, out):
                seen_outs.append(Path(out).name)
                Path(out).write_text("ATOM\n", encoding="utf-8")
                return {"gpus": gpus, "ok": True, "wall_s": 0.1, "peak_mib": {}, "plddt": 90.0}

            # The two *_vs_crystal comparisons and many_vs_one are different quantities: a tenth of an angstrom is an
            # ordinary crystal RMSD (af3/gate-baseline.json records 0.489 for af3-5caj-template) but far outside the
            # fold-to-fold band these two arms must agree within, and here they are two folds on the one GPU.
            def fake_rmsd(a, b, chain_ids):
                return 0.12 if "crystal" in str(b) else 0.0

            with mock.patch.object(sys, "argv", ["check-multigpu.py", "--skip-build", "--gpus=1", "--sizes=",
                                                 f"--out={td}"]), \
                 mock.patch.object(cm, "fold", side_effect=fake_fold), \
                 mock.patch.object(cm, "rmsd", side_effect=fake_rmsd), \
                 mock.patch.object(cm.subprocess, "run",
                                   return_value=types.SimpleNamespace(returncode=0, stdout="GPU 0: Test\n", stderr="")):
                cm.main()
            self.assertEqual(seen_outs, ["5caj-1.pdb", "5caj-1b.pdb", "1tim-1.pdb", "1tim-1b.pdb"])

    def scaling(self, options, timings, failed=None):
        with tempfile.TemporaryDirectory() as td:
            paths = []

            def fake_fold(args, gpus, flags, out):
                if any(f.startswith("--template=") for f in flags):
                    return {"gpus": gpus, "ok": True}
                i = len(paths)
                paths.append(out.name)
                return {"gpus": gpus, "ok": i != failed, "peak_mib": {}, "total_ms": timings[i]}

            argv = ["check", "--skip-build", f"--out={td}", *options]
            with mock.patch.object(sys, "argv", argv), \
                 mock.patch.object(cm, "chains", return_value={"A": "X", "B": "Y"}), \
                 mock.patch.object(cm, "fold", side_effect=fake_fold), \
                 mock.patch.object(cm, "rmsd", return_value=0.0), \
                 mock.patch.object(cm.subprocess, "run", return_value=types.SimpleNamespace(stdout="GPU")), \
                 mock.patch("builtins.print"):
                if failed is None:
                    cm.main()
                else:
                    with self.assertRaises(SystemExit) as ctx:
                        cm.main()
                    self.assertEqual(ctx.exception.code, 1)
            table = (Path(td) / "multigpu-report.md").read_text().split("## Scaling")[1].strip().splitlines()
            col = table[0].split("|").index(" x vs 1 GPU ")
            ratios = [line.split("|")[col].strip() for line in table[2:]]
            rows = json.loads((Path(td) / "multigpu-report.json").read_text())["scaling"]
            self.assertEqual(ratios, [f"{r['speedup']:.2f}" if "speedup" in r else "" for r in rows])
            return paths, ratios

    def test_big_is_separate_even_at_the_same_size(self):
        for extra in ([], ["--full"]):
            for gpus, times, expected in [(1, [100, 200], ["1.00", ""]), (2, [100, 50, 200], ["1.00", "2.00", ""])]:
                paths, ratios = self.scaling([f"--gpus={gpus}", "--sizes=4", "--big=4", *extra], times)
                self.assertEqual(ratios, expected)
                self.assertEqual(len(set(paths)), len(times))

    def test_repeated_sizes_use_their_own_baselines(self):
        paths, ratios = self.scaling(["--gpus=2", "--sizes=4,4"], [100, 50, 120, 30])
        self.assertEqual(ratios, ["1.00", "2.00", "1.00", "4.00"])
        self.assertEqual(len(set(paths)), 4)

    def test_failed_scaling_timings_are_not_speedups(self):
        options = ["--gpus=2", "--sizes=4"]
        self.assertEqual(self.scaling(options, [100, 50], failed=0)[1], ["", ""])
        self.assertEqual(self.scaling(options, [100, 50], failed=1)[1], ["1.00", ""])
        self.assertEqual(self.scaling(options, [None, 50])[1], ["", ""])
        self.assertEqual(self.scaling(options, [100, 0])[1], ["1.00", ""])

    def test_main_exits_nonzero_when_any_fold_fails(self):
        with tempfile.TemporaryDirectory() as td:
            def fail_fold(args, gpus, flags, out):
                return {"gpus": gpus, "ok": False, "wall_s": 0.1, "peak_mib": {}}

            with mock.patch.object(sys, "argv", ["check-multigpu.py", "--skip-build", "--gpus=2", "--sizes=",
                                                 f"--out={td}"]), \
                 mock.patch.object(cm, "fold", side_effect=fail_fold), \
                 mock.patch.object(cm.subprocess, "run",
                                   return_value=types.SimpleNamespace(returncode=0, stdout="GPU 0\nGPU 1\n", stderr="")):
                with self.assertRaises(SystemExit) as ctx:
                    cm.main()
                self.assertEqual(ctx.exception.code, 1)
                report = json.loads((Path(td) / "multigpu-report.json").read_text(encoding="utf-8"))
                self.assertEqual(len(report["correctness"]), 2)

    def test_main_rejects_nonpositive_sizes_and_negative_big(self):
        for bad_flags in (["--sizes=0"], ["--sizes=4,-2"], ["--sizes=abc"], ["--big=-4"]):
            with self.subTest(flags=bad_flags), \
                 mock.patch.object(sys, "argv", ["check-multigpu.py", "--skip-build", "--gpus=1", *bad_flags]), \
                 mock.patch.object(cm, "fold") as fold_mock:
                with self.assertRaises(SystemExit) as ctx:
                    cm.main()
                self.assertEqual(ctx.exception.code, 2)
                fold_mock.assert_not_called()


if __name__ == "__main__":
    unittest.main()
