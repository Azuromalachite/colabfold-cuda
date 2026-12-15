"""CPU-only tests for the patch runner."""
from concurrent.futures import Future
from pathlib import Path
import io
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from dev.astra import parallel


class ParallelTest(unittest.TestCase):
    def test_seed_host(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            base = root / "base"
            for directory in (root, base):
                (directory / "cpp/featurise").mkdir(parents=True)
            obj = Path("cpp/featurise/standalone.o")
            stamp = Path(str(obj) + ".stamp")
            (root / obj).write_bytes(b"object")
            with patch.object(parallel, "ROOT", root):
                parallel.seed_host(base)
                self.assertFalse((base / obj).exists())
                (root / stamp).write_text("hash")
                parallel.seed_host(base)
            self.assertEqual((base / stamp).read_text(), "hash")
            self.assertEqual((base / obj).read_bytes(), b"object")
            (base / obj).write_bytes(b"changed")
            self.assertEqual((root / obj).read_bytes(), b"object")

    def test_native_hopper(self):
        source = 'archflags="-arch=$arch"\necho "$arch $archflags"'
        script = parallel.native_hopper(source)
        flags = subprocess.check_output(["bash", "-c", "arch=sm_90a\n" + script], text=True)
        self.assertEqual(flags.strip(), "sm_90a-bench -gencode=arch=compute_90a,code=sm_90a")
        fail = subprocess.run(["bash", "-c", "arch=sm_80\n" + script], capture_output=True)
        self.assertNotEqual(fail.returncode, 0)
        with self.assertRaises(RuntimeError):
            parallel.native_hopper("unrecognized")

    def test_completion_during_measurement(self):
        first, later, broken = Future(), Future(), Future()
        order = parallel.trials([later, first, broken], range(3))
        first.set_result(None)
        self.assertEqual(next(order), (first, 0))
        broken.set_exception(ValueError())
        later.set_result(None)
        self.assertEqual(list(order), [(broken, 0), (later, 0), (first, 1),
                                       (later, 1), (first, 2), (later, 2)])

    def test_batch(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            out = root / "trials"
            bench = root / "dev/astra/bench.py"
            bench.parent.mkdir(parents=True)
            bench.write_text("""import sys
from pathlib import Path
data = Path(sys.argv[sys.argv.index('--input') + 1])
print(data.name, flush=True)
if data.name == 'fail':
    sys.exit(1)
print('A/B 1x')
print('A/B 2x')
""")
            def archive(repo, commit, dest, *paths):
                dest.mkdir()
                if paths:
                    (dest / "build.sh").write_text(
                        'marker=/tmp/localfold-cuda-build log=/tmp/localfold-cuda-build.log\n'
                        'echo build >> count\n'
                        'cp test cf-af3\n')
                    (dest / "test").write_text("before\n")

            args = ["parallel.py", "--out", str(out), "--jobs", "1",
                    "--ref", str(bench), "--bundle", str(root)]
            for name in ("fail", "ok"):
                (root / name).touch()
                args.extend(["--input", str(root / name)])
            for name in ("one", "two", "bad"):
                file = root / (name + ".patch")
                file.write_text("--- a/test\n+++ b/test\n@@ -1 +1 @@\n-before\n+" + name + "\n"
                                if name != "bad" else "invalid")
                args.append(str(file))
            build = parallel.build
            def worker(base, name, data):
                if name == "one":
                    (root / "two.patch").write_text("changed after submission")
                return build(base, name, data)

            run = subprocess.run
            def execute(cmd, **kwargs):
                if cmd[0] == "flock":
                    cmd[1] = str(root / "lock")
                return run(cmd, **kwargs)

            with patch.object(sys, "stdout", io.StringIO()), patch.object(sys, "stderr", io.StringIO()), \
                    patch.object(sys, "argv", args), patch.object(parallel, "ROOT", root), \
                    patch.object(parallel, "revision", return_value="pin"), \
                    patch.object(parallel, "archive", archive), patch.object(parallel, "build", worker), \
                    patch.object(subprocess, "run", execute):
                self.assertEqual(parallel.main(), 1)
            for name in ("one", "two"):
                folder = out / name
                self.assertEqual((folder / "count").read_text(), "build\n")
                self.assertEqual((folder / "cf-af3").read_text(), name + "\n")
                self.assertEqual((folder / "bench.log").read_text(), "fail\n")
                self.assertIn("default 1x", parallel.summary(folder / "bench-2.log"))
            self.assertFalse((out / "bad/bench.log").exists())
