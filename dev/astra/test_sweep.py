"""CPU checks for AF3 sweep inputs and reported speedups."""
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from dev.astra import prepare_sweep, sweep


class SweepTest(unittest.TestCase):
    def test_profile_flush(self):
        for status in (0, 1):
            with self.subTest(status=status), TemporaryDirectory() as work:
                path = Path(work)
                (path / "server.log").write_text("profile flush failed")

                def wait(timeout):
                    self.assertGreater(timeout, 0)
                    self.assertEqual((path / "quit.job").read_text(), "quit\n")
                    self.assertFalse((path / "quit.pending").exists())
                    return status

                worker = Mock(wait=wait)
                if status:
                    with self.assertRaisesRegex(RuntimeError, "profile flush failed"):
                        sweep.finish_server(worker, path)
                else:
                    sweep.finish_server(worker, path)

    def test_short_final_chunks(self):
        lengths = sweep.selected_lengths(tails=True)
        self.assertEqual(lengths, (2050, 4097))
        self.assertEqual([divmod(n, sweep.TAIL_WIDTHS[n]) for n in lengths], [(10, 0), (17, 0)])
        self.assertEqual([n % 256 for n in lengths], [2, 1])
        with TemporaryDirectory() as work:
            root = Path(work)
            for n in lengths:
                for arm in ("ref", "default", "half"):
                    row = dict(input_sha256=str(n), tokens=n, no_fp8=arm == "half",
                               binary_sha256=arm == "ref", median_ms={"total": n})
                    (root / f"{n}-{arm}.json").write_text(json.dumps(row))
            with redirect_stdout(io.StringIO()) as out:
                sweep.report(root, tails=True)
            self.assertEqual([line.split()[0] for line in out.getvalue().splitlines()],
                             ["tokens", "2050", "4097"])

    def test_alignment(self):
        row = "A" * 198 + "ab-BcD"
        self.assertEqual(list(prepare_sweep.crop([">x", row])), [">x", "A" * 198 + "ab-B"])
        with self.assertRaises(ValueError):
            list(prepare_sweep.crop(["A" * 199 + "ab"]))

    def test_large_inputs_and_separate_report(self):
        self.assertEqual(sweep.LARGE_LENGTHS, (2048, 4096))
        self.assertEqual(sweep.LENGTHS, tuple(range(200, 1401, 200)))
        row = "A" * 255 + "ab-B"
        self.assertEqual(list(prepare_sweep.crop([row], 256)), [row[:-1]])
        with TemporaryDirectory() as work:
            root = Path(work)
            for n in sweep.LARGE_LENGTHS:
                for arm, ms in [("ref", n), ("default", n / 2), ("half", n)]:
                    row = dict(input_sha256=str(n), tokens=n, no_fp8=arm == "half",
                               binary_sha256="old" if arm == "ref" else "new", median_ms={"total": ms})
                    (root / f"{n}-{arm}.json").write_text(json.dumps(row))
            with redirect_stdout(io.StringIO()) as out:
                sweep.report(root, large=True)
            lines = out.getvalue().splitlines()
            self.assertEqual([line.split()[0] for line in lines], ["tokens", "2048", "4096"])
            for line in lines[1:]:
                self.assertEqual(line.split()[-2:], ["2.00000", "1.00000"])

    def test_ratios_and_identity(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            for n in sweep.LENGTHS:
                for arm, ms in [("ref", n), ("default", n / (128 if n == 200 else 1)), ("half", n / 3)]:
                    row = dict(input_sha256=str(n), tokens=n, no_fp8=arm == "half",
                               binary_sha256="old" if arm == "ref" else "new", median_ms={"total": ms})
                    (root / f"{n}-{arm}.json").write_text(json.dumps(row))
            with redirect_stdout(io.StringIO()) as out:
                sweep.report(root)
            self.assertEqual(out.getvalue().splitlines()[-1], "geomean 2.00000 3.00000")
            path = root / "800-half.json"
            original = json.loads(path.read_text())
            for key, value in [("tokens", 42), ("input_sha256", "other"), ("no_fp8", False),
                               ("approx", True), ("structure_format", "cif"), ("binary_sha256", "other")]:
                path.write_text(json.dumps({**original, key: value}))
                with redirect_stdout(io.StringIO()), self.assertRaises(ValueError):
                    sweep.report(root)

    def test_title(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            for n in sweep.LENGTHS:
                for (name, half, approx), speed in zip(sweep.arms_for(both=True), (1, 2, 1.5, 3, 2.5)):
                    ms = n / speed
                    if name == "default":
                        ms = n / (128 if n == 200 else 1)
                    row = dict(input_sha256=str(n), tokens=n, no_fp8=half, approx=approx,
                               binary_sha256="ref" if name == "ref" else "new", median_ms={"total": ms})
                    (root / f"{n}-{name}.json").write_text(json.dumps(row))
            with redirect_stdout(io.StringIO()) as out:
                sweep.report(root, summary="speed up QKVG")
            self.assertEqual(out.getvalue().splitlines()[-1],
                             "AF3 geomean 2.00x 8-bit, 1.50x 16-bit (approx 3.00x, 2.50x): speed up QKVG")
            path = root / "1400-approx-half.json"
            original = json.loads(path.read_text())
            for key, value in [("binary_sha256", "other"), ("approx", False), ("no_fp8", False),
                               ("input_sha256", "other"), ("median_ms", {"total": 0})]:
                path.write_text(json.dumps({**original, key: value}))
                with redirect_stdout(io.StringIO()), self.assertRaises(ValueError):
                    sweep.report(root, summary="speed up QKVG")
            for options in (dict(large=True), dict(tails=True)):
                with self.assertRaises(ValueError):
                    sweep.report(root, summary="speed up QKVG", **options)

    def test_approx_report(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            for n in sweep.LARGE_LENGTHS:
                for arm in ("ref", "default", "half"):
                    row = dict(input_sha256=str(n), tokens=n, no_fp8=arm == "half",
                               binary_sha256=arm == "ref", median_ms={"total": n}, approx=arm != "ref")
                    (root / f"{n}-{arm}.json").write_text(json.dumps(row))
            with redirect_stdout(io.StringIO()) as out:
                sweep.report(root, large=True)
            self.assertIn("--approx", out.getvalue())
            path = root / "2048-ref.json"
            path.write_text(json.dumps({**json.loads(path.read_text()), "approx": True}))
            with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "--approx"):
                sweep.report(root, large=True)

    def test_openbind_wall_title(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            for n in sweep.LENGTHS:
                for (name, half, approx), speed in zip(sweep.arms_for(both=True), (1, 2, 1.5, 3, 2.5)):
                    row = dict(family="openbind0", input_sha256=str(n), tokens=n, no_fp8=half, approx=approx,
                               binary_sha256="ref" if name == "ref" else "new",
                               median_ms={"total": n, "wall": 4 * n / speed})
                    (root / f"{n}-{name}.json").write_text(json.dumps(row))
            with redirect_stdout(io.StringIO()) as out:
                sweep.report(root, family="openbind0", summary="share kernels")
            self.assertEqual(out.getvalue().splitlines()[-1],
                             "OB0 geomean 2.00x 8-bit, 1.50x 16-bit (approx 3.00x, 2.50x): share kernels")
            with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "family"):
                sweep.report(root, summary="share kernels")
