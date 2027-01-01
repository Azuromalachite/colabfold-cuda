#!/usr/bin/env python3
"""Fixtures for defaultcheck.py: a fake cuobjdump, so the failure paths run without a GPU.

Every case here is one PLUMB named on #2229. The first is the one that matters: a failed dump and
a clean scan both yield no kernels, so --expect-absent passed on a mistyped path and exited 0.
"""
import os, stat, subprocess, sys, tempfile, unittest, pathlib

TOOL = str(pathlib.Path(__file__).with_name('defaultcheck.py'))

GOOD = """Fatbin elf code:
================
arch = sm_89
 Function _Z7aliveKv:
  REG:40 STACK:0 SHARED:1024 LOCAL:0
 Function _Z6spillKv:
  REG:128 STACK:8 SHARED:0 LOCAL:0
"""
TWO_IMAGES = GOOD + """Fatbin elf code:
================
arch = sm_90
 Function _Z7aliveKv:
  REG:72 STACK:16 SHARED:2048 LOCAL:0
"""
TRUNCATED = """Fatbin elf code:
================
 Function _Z7aliveKv:
  REG:40 STACK:0 SHARED:1024 LOCAL:0
 Function _Z6spillKv:
"""

def fake(tmp, stdout='', rc=0):
    p = pathlib.Path(tmp) / 'fakedump'
    p.write_text("#!/usr/bin/env bash\ncat <<'XEOF'\n" + stdout + "XEOF\nexit " + str(rc) + "\n")
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return str(p)

def run(tmp, *args, stdout='', rc=0):
    binary = pathlib.Path(tmp) / 'cf-fake'; binary.write_text('x')
    r = subprocess.run([sys.executable, '-I', TOOL, str(binary), '--cuobjdump', fake(tmp, stdout, rc), *args],
                       capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr

class T(unittest.TestCase):
    def setUp(self): self.d = tempfile.mkdtemp()

    def test_failed_dump_is_not_absent(self):
        """The false pass PLUMB found: nonzero exit must fail, not report ABSENT."""
        rc, out = run(self.d, '--kernel', 'spillK', '--expect-absent', stdout='', rc=1)
        self.assertNotEqual(rc, 0)
        self.assertNotIn('ABSENT', out)

    def test_empty_output_is_not_absent(self):
        """Exit 0 with no records is also not evidence of absence."""
        rc, out = run(self.d, '--kernel', 'spillK', '--expect-absent', stdout='', rc=0)
        self.assertNotEqual(rc, 0)
        self.assertIn('no complete function records', out)

    def test_truncated_dump_fails(self):
        rc, out = run(self.d, '--kernel', 'aliveK', stdout=TRUNCATED)
        self.assertNotEqual(rc, 0)
        self.assertIn('no resource row', out)

    def test_present_and_absent(self):
        rc, out = run(self.d, '--kernel', 'spillK', stdout=GOOD)
        self.assertEqual(rc, 0); self.assertIn('PRESENT', out); self.assertIn('STACK:8', out)
        rc, out = run(self.d, '--kernel', 'ghostK', stdout=GOOD)
        self.assertEqual(rc, 0); self.assertIn('ABSENT', out)

    def test_expectations(self):
        self.assertNotEqual(run(self.d, '--kernel', 'spillK', '--expect-absent', stdout=GOOD)[0], 0)
        self.assertEqual(run(self.d, '--kernel', 'ghostK', '--expect-absent', stdout=GOOD)[0], 0)
        self.assertNotEqual(run(self.d, '--kernel', 'ghostK', '--expect-present', stdout=GOOD)[0], 0)
        self.assertEqual(run(self.d, '--kernel', 'spillK', '--expect-present', stdout=GOOD)[0], 0)

    def test_expectation_without_kernel_is_refused(self):
        rc, out = run(self.d, '--expect-absent', stdout=GOOD)
        self.assertNotEqual(rc, 0); self.assertIn('need at least one --kernel', out)

    def test_every_image_is_reported(self):
        """A kernel in two images must not be summarised by the first frame alone."""
        rc, out = run(self.d, '--kernel', 'aliveK', stdout=TWO_IMAGES)
        self.assertEqual(rc, 0)
        self.assertIn('REG:40', out); self.assertIn('REG:72', out)

    def test_full_name_is_printed(self):
        rc, out = run(self.d, '--kernel', 'spill', stdout=GOOD)
        self.assertIn('_Z6spillKv', out)

if __name__ == '__main__':
    unittest.main(verbosity=1)
