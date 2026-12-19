"""Client timings stay separate from the forward total and file checks."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from dev.astra import bench


class ClientTiming(unittest.TestCase):
    def test_completion_before_hashing(self):
        for wall in (False, True):
            with self.subTest(wall=wall), TemporaryDirectory() as tmp:
                root = Path(tmp)
                log = ("fold 1: trunk 10.1 ms (11 passes), diffusion 20.2 ms "
                       "(200 steps x 5), confidence 3.3 ms, total 35.5 ms")
                events = []

                def tick():
                    events.append("clock")
                    return 1.0 if len(events) == 1 else 1.125

                def finish(process, path, ready, timeout):
                    self.assertTrue((path / "a.job").exists())
                    events.append("done")
                    (path / "a.log").write_text(log)
                    (path / "a.done").write_text("0")
                    self.assertTrue(ready())

                def hashes(path):
                    events.append("hash")
                    return {"fold.pdb": b"data"}

                with patch.object(bench, "wait_for", finish), patch.object(bench, "collect_hashes", hashes), \
                        patch.object(bench.time, "monotonic", tick):
                    times, files = bench.fold(None, root, "a", root, wall=wall)

                self.assertEqual(events, ["clock", "done", "clock", "hash"] if wall else ["done", "hash"])
                self.assertEqual(times, (10.1, 20.2, 3.3, 35.5) + ((125.0,) if wall else ()))
                self.assertEqual(files, {"fold.pdb": b"data"})

    def test_openbind_request(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.done").write_text("0")
            log = ("fold 1: trunk 10.1 ms (4 passes), diffusion 20.2 ms "
                   "(200 steps x 5), confidence 3.3 ms, total 35.5 ms")
            (root / "a.log").write_text(log)
            with patch.object(bench, "collect_hashes", return_value={}):
                times, _ = bench.fold(None, root, "a", root, openbind=True)
            self.assertEqual(times, (10.1, 20.2, 3.3, 35.5))
            self.assertIn("--recycles=3\n--samples=5\n--seed=1\n", (root / "a.job").read_text())
            self.assertIsNone(bench.FOLD.search(log))
