#!/usr/bin/env python3
"""Tests for dev/tools/maxrss.py.

    python3 -m unittest dev.tools.test_maxrss -v
    python3 dev/tools/test_maxrss.py
"""

import io
import json
import os
import subprocess
import tempfile
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import maxrss  # noqa: E402


PY = sys.executable
HERE = os.path.dirname(os.path.abspath(__file__))
TOOL = os.path.join(HERE, "maxrss.py")


class MeasureTests(unittest.TestCase):
    def test_no_signal_wait_uses_original_wait4(self):
        with mock.patch.object(maxrss.signal, "sigtimedwait", None, create=True):
            code, _, _ = maxrss.measure([PY, "-c", "import sys; sys.exit(3)"])
        self.assertEqual(code, 3)

    def test_forwarding_requires_signal_wait_before_fork(self):
        with mock.patch.object(maxrss.signal, "sigtimedwait", None, create=True), \
             mock.patch.object(maxrss.os, "fork") as fork:
            with self.assertRaisesRegex(maxrss.MeasureError, "forward-stops"):
                maxrss.measure([PY, "-c", "pass"], forward_stops=True)
            fork.assert_not_called()

    def test_exit_status_zero(self):
        code, peak, wall = maxrss.measure([PY, "-c", "pass"])
        self.assertEqual(code, 0)
        self.assertGreater(wall, 0.0)

    def test_exit_status_propagated(self):
        code, _, _ = maxrss.measure([PY, "-c", "import sys; sys.exit(3)"])
        self.assertEqual(code, 3)

    def test_signal_becomes_128_plus_n(self):
        code, _, _ = maxrss.measure(
            [PY, "-c", "import os, signal; os.kill(os.getpid(), signal.SIGKILL)"])
        self.assertEqual(code, 128 + 9)

    def test_missing_command_is_127(self):
        code, _, _ = maxrss.measure(["./definitely-not-a-command-8f2a1c"])
        self.assertEqual(code, 127)

    def test_non_executable_is_126(self):
        path = os.path.join(HERE, "test_maxrss.py")   # readable, not executable
        if os.access(path, os.X_OK):
            self.skipTest("this checkout has the test file executable")
        code, _, _ = maxrss.measure([path])
        self.assertEqual(code, 126)

    def test_empty_command_raises(self):
        with self.assertRaises(maxrss.MeasureError):
            maxrss.measure([])

    @unittest.skipUnless(sys.platform.startswith("linux"), "ru_maxrss unit")
    def test_peak_reflects_the_child_not_the_parent(self):
        """A child that holds 192 MiB must be reported well above a child that
        holds nothing - otherwise the number is this process's, not the
        child's, which is the mistake this tool exists to avoid."""
        _, small_peak, _ = maxrss.measure([PY, "-c", "pass"])
        _, big_peak, _ = maxrss.measure(
            [PY, "-c", "b = bytearray(192 * 1024 * 1024); b[::4096] = b'x' * (len(b) // 4096)"])
        self.assertIsNotNone(small_peak)
        self.assertGreater(big_peak - small_peak, 150 * 1024,
                           "expected at least 150 MiB more, got %d KiB"
                           % (big_peak - small_peak))

    @unittest.skipUnless(sys.platform.startswith("linux"), "ru_maxrss unit")
    def test_a_command_too_short_to_poll_is_still_measured(self):
        """Even a short-lived child returns a record. The peak can include
        memory inherited before exec. The allocation test above checks
        sensitivity to memory used by the command itself."""
        code, peak, wall = maxrss.measure(["/bin/true"])
        self.assertEqual(code, 0)
        self.assertIsNotNone(peak)
        self.assertGreater(peak, 0)


class ReportTests(unittest.TestCase):
    def test_text_goes_to_stderr_and_stdout_stays_clean(self):
        out, err = io.StringIO(), io.StringIO()
        maxrss.report(0, 2048, 1.5, False, out=out, err=err)
        self.assertEqual(out.getvalue(), "")
        self.assertIn("2048 KiB", err.getvalue())
        self.assertIn("2.0 MiB", err.getvalue())

    def test_json_goes_to_stdout(self):
        out, err = io.StringIO(), io.StringIO()
        maxrss.report(3, 2048, 1.5, True, out=out, err=err)
        self.assertEqual(err.getvalue(), "")
        self.assertEqual(json.loads(out.getvalue()),
                         {"exit": 3, "peak_rss_kib": 2048, "wall_s": 1.5})

    def test_unavailable_peak_is_said_not_guessed(self):
        out, err = io.StringIO(), io.StringIO()
        maxrss.report(0, None, 0.25, False, out=out, err=err)
        self.assertIn("unavailable", err.getvalue())
        self.assertNotIn("KiB", err.getvalue())

    def test_streams_are_resolved_at_call_time(self):
        """report() must not bind sys.stdout at import, or a caller that
        redirects it cannot capture the output."""
        out = io.StringIO()
        keep = sys.stdout
        sys.stdout = out
        try:
            maxrss.report(0, 1, 0.1, True)
        finally:
            sys.stdout = keep
        self.assertIn("peak_rss_kib", out.getvalue())


class CliTests(unittest.TestCase):
    def run_tool(self, *args):
        p = subprocess.run([PY, TOOL] + list(args),
                           capture_output=True, text=True)
        return p.returncode, p.stdout, p.stderr

    def test_cli_propagates_exit_status(self):
        rc, _, err = self.run_tool("--", PY, "-c", "import sys; sys.exit(7)")
        self.assertEqual(rc, 7)
        self.assertIn("exit 7", err)

    def test_cli_json_is_parseable_and_stdout_only(self):
        rc, out, err = self.run_tool("--json", "--", PY, "-c", "pass")
        self.assertEqual(rc, 0)
        self.assertEqual(err, "")
        self.assertEqual(json.loads(out)["exit"], 0)

    def test_cli_keeps_the_child_stdout(self):
        rc, out, _ = self.run_tool("--", PY, "-c", "print('hello from child')")
        self.assertEqual(rc, 0)
        self.assertIn("hello from child", out)

    def test_cli_without_a_command_fails(self):
        rc, _, err = self.run_tool()
        self.assertNotEqual(rc, 0)
        self.assertIn("no command", err)

    def test_json_on_stdout_is_unparseable_when_the_child_prints(self):
        """The hazard --json-out exists for.  Pinned by a test rather than only
        by prose, so nobody 'fixes' the docs and leaves the trap."""
        rc, out, _ = self.run_tool("--json", "--", PY, "-c", "print('hello')")
        self.assertEqual(rc, 0)
        self.assertIn("hello", out)
        with self.assertRaises(json.JSONDecodeError):
            json.loads(out)

    def test_json_out_is_clean_whatever_the_child_prints(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "m.json")
            rc, out, err = self.run_tool("--json-out", path, "--",
                                         PY, "-c", "print('hello')")
            self.assertEqual(rc, 0)
            self.assertIn("hello", out)
            with open(path) as f:
                self.assertEqual(json.load(f)["exit"], 0)
            self.assertIn("peak RSS", err)

    def test_json_out_with_json_writes_both(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "m.json")
            rc, out, err = self.run_tool("--json", "--json-out", path, "--",
                                         PY, "-c", "pass")
            self.assertEqual(rc, 0)
            self.assertEqual(err, "")
            self.assertEqual(json.loads(out), json.load(open(path)))

    def test_json_out_records_a_failing_child(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "m.json")
            rc, _, _ = self.run_tool("--json-out", path, "--",
                                     PY, "-c", "import sys; sys.exit(4)")
            self.assertEqual(rc, 4)
            self.assertEqual(json.load(open(path))["exit"], 4)

    def test_cli_does_not_eat_the_childs_flags(self):
        """--json after -- belongs to the child, not to this tool."""
        rc, out, _ = self.run_tool("--", PY, "-c",
                                   "import sys; print(sys.argv[1])", "--json")
        self.assertEqual(rc, 0)
        self.assertIn("--json", out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
