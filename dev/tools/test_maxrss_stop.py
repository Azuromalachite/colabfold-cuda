#!/usr/bin/env python3
"""Stop behaviour of dev/tools/maxrss.py: python3 dev/tools/test_maxrss_stop.py

Two deliveries have to come out the same way, and they arrive differently:

  - a signal sent to the wrapper alone (`kill -TERM <wrapper>`), which the
    command never sees unless the wrapper passes it on;
  - Ctrl-C at a terminal, which the kernel delivers to every process in the
    foreground group, so the command already has it and a forwarded copy would
    be a second one.

Each must end in one clean shutdown and one final measurement.  The terminal
case is driven through a real pty here rather than imitated with killpg,
because killpg is kill(2) and carries the same si_code as any other kill: the
distinction this relies on only exists for a signal the kernel raised.

No GPU, no weights; the measured command is a Python script that counts the
signals it receives.
"""

import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest

def setUpModule():
    if not (sys.platform.startswith("linux")
            and callable(getattr(signal, "pthread_sigmask", None))
            and callable(getattr(signal, "sigtimedwait", None))):
        raise unittest.SkipTest("Linux signal wait API required for stop tests")


HERE = os.path.dirname(os.path.abspath(__file__))
MAXRSS = os.path.join(HERE, "maxrss.py")

# The measured command: announce readiness, count stop signals, write the count
# out and leave.  It handles the signal rather than dying of it, which is the
# case a second signal would damage.
CHILD = r"""
import os, signal, sys, time
count_path, ready_path = sys.argv[1], sys.argv[2]
got = []
def onsig(signum, frame):
    got.append(signum)
for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
    signal.signal(s, onsig)
open(ready_path, "w").write("ready")
deadline = time.monotonic() + 10.0
while not got and time.monotonic() < deadline:
    time.sleep(0.01)
time.sleep(0.25)                      # a second signal, if any, lands in here
open(count_path, "w").write("%d %s" % (len(got), ",".join(str(g) for g in got)))
sys.exit(0)
"""


def wait_for(path, timeout=10.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if os.path.exists(path) and os.path.getsize(path):
            return True
        time.sleep(0.01)
    return False


def read_count(path):
    """(number of stop signals the command saw, list of their numbers)."""
    with open(path) as fh:
        parts = fh.read().split()
    n = int(parts[0])
    sigs = [int(x) for x in parts[1].split(",")] if len(parts) > 1 and parts[1] else []
    return n, sigs


class StopBase(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="maxrss-stop-")
        self.child_py = os.path.join(self.dir, "child.py")
        with open(self.child_py, "w") as fh:
            fh.write(CHILD)
        self.count = os.path.join(self.dir, "count")
        self.ready = os.path.join(self.dir, "ready")

    def tearDown(self):
        for name in os.listdir(self.dir):
            os.unlink(os.path.join(self.dir, name))
        os.rmdir(self.dir)

    def argv(self, *flags):
        return ([sys.executable, MAXRSS] + list(flags) +
                ["--", sys.executable, self.child_py, self.count, self.ready])


class SignalToTheWrapperAlone(StopBase):
    """kill(2) at the wrapper alone, under --forward-stops.

    The supervisor case PLUMB scoped the flag to: the command cannot have had
    the signal, so the wrapper is the only thing that can pass it on.
    """

    def run_and_signal(self, sig):
        p = subprocess.Popen(self.argv("--forward-stops"), stderr=subprocess.PIPE)
        self.assertTrue(wait_for(self.ready), "command never started")
        os.kill(p.pid, sig)
        err = p.communicate(timeout=20)[1].decode()
        return p.returncode, err

    def test_sigterm_reaches_the_command_and_a_measurement_is_still_written(self):
        code, err = self.run_and_signal(signal.SIGTERM)
        self.assertTrue(wait_for(self.count), "the command was never stopped")
        n, sigs = read_count(self.count)
        self.assertEqual(n, 1, "expected exactly one signal, saw %d: %s" % (n, sigs))
        self.assertEqual(sigs, [signal.SIGTERM])
        self.assertIn("peak RSS", err)          # the final record, not a dead wrapper
        self.assertEqual(code, 0)               # the command chose to exit 0

    def test_sighup_is_forwarded_the_same_way(self):
        self.run_and_signal(signal.SIGHUP)
        self.assertTrue(wait_for(self.count))
        n, sigs = read_count(self.count)
        self.assertEqual(n, 1, "expected exactly one signal, saw %d: %s" % (n, sigs))
        self.assertEqual(sigs, [signal.SIGHUP])

    def test_a_repeated_signal_is_forwarded_only_once(self):
        # Two SIGTERMs sent back to back prove nothing: standard signals do not
        # queue, so a second one pending behind the first is merged and the
        # wrapper only ever sees one.  The gap here is what makes the first
        # arrive, be consumed and be forwarded before the second is sent, so
        # that a wrapper forwarding every time would deliver two.
        p = subprocess.Popen(self.argv("--forward-stops"), stderr=subprocess.PIPE)
        self.assertTrue(wait_for(self.ready))
        os.kill(p.pid, signal.SIGTERM)
        time.sleep(0.12)                    # longer than one sigtimedwait poll
        os.kill(p.pid, signal.SIGTERM)
        err = p.communicate(timeout=20)[1].decode()
        n, sigs = read_count(self.count)
        self.assertEqual(n, 1, "the command saw %d signals: %s" % (n, sigs))
        self.assertIn("peak RSS", err)

    def test_the_measurement_survives_the_stop(self):
        _, err = self.run_and_signal(signal.SIGTERM)
        self.assertRegex(err, r"peak RSS \d+ KiB")


class TerminalInterrupt(StopBase):
    """Ctrl-C at a real terminal: the group gets it, so nothing may be forwarded."""

    def test_ctrl_c_reaches_the_command_exactly_once(self):
        import fcntl
        import pty
        import termios

        master, slave = pty.openpty()
        pid = os.fork()
        if pid == 0:                                      # pragma: no cover
            try:
                os.setsid()
                fcntl.ioctl(slave, termios.TIOCSCTTY, 0)
                os.dup2(slave, 0)
                os.dup2(slave, 1)
                os.dup2(slave, 2)
                os.execv(sys.executable, self.argv()[:1] + self.argv()[1:])
            except BaseException:
                os._exit(99)
        os.close(slave)
        try:
            self.assertTrue(wait_for(self.ready), "command never started under the pty")
            os.write(master, b"\x03")                     # the INTR character
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline:
                done, status = os.waitpid(pid, os.WNOHANG)
                if done == pid:
                    break
                time.sleep(0.02)
            else:                                         # pragma: no cover
                os.kill(pid, signal.SIGKILL)
                os.waitpid(pid, 0)
                self.fail("the wrapper did not exit after Ctrl-C")
        finally:
            os.close(master)
        self.assertTrue(wait_for(self.count), "the command was never stopped")
        n, sigs = read_count(self.count)
        # The kernel delivered it to the whole foreground group already.  One,
        # not two: a forwarded copy would be the second.
        self.assertEqual(n, 1, "the command saw %d signals: %s" % (n, sigs))
        self.assertEqual(sigs, [signal.SIGINT])


class GroupDirectedSignal(StopBase):
    """killpg, the default mode: the kernel delivers, the wrapper does not.

    This is `timeout N maxrss.py ./cf-af3` and it is the ordinary path, so it
    is the default.  The wrapper only reaps and reports.
    """

    def test_a_group_signal_reaches_the_command_once(self):
        p = subprocess.Popen(self.argv(), stderr=subprocess.PIPE,
                             preexec_fn=os.setsid)         # its own group
        self.assertTrue(wait_for(self.ready), "command never started")
        os.killpg(os.getpgid(p.pid), signal.SIGTERM)
        err = p.communicate(timeout=20)[1].decode()
        n, sigs = read_count(self.count)
        self.assertEqual(n, 1, "the kernel's one delivery became %d: %s" % (n, sigs))
        self.assertIn("peak RSS", err)      # a measurement is still written


class TheForwardingDecisionItself(unittest.TestCase):
    """Counting deliveries cannot check the decision: standard signals coalesce.

    PLUMB's point on #2232 - two sends can land as one arrival, so a passing
    count is not proof the wrapper chose right.  _should_forward is therefore
    checked on its own, on constructed siginfo.
    """

    def setUp(self):
        sys.path.insert(0, HERE)
        import maxrss
        self.maxrss = maxrss

    def tearDown(self):
        sys.path.remove(HERE)

    @staticmethod
    def info(code, sig=signal.SIGTERM):
        class I(object):
            si_signo = sig
            si_code = code
        return I()

    def test_a_kernel_raised_signal_is_never_forwarded(self):
        # A terminal's Ctrl-C: it went to the whole foreground group already.
        self.assertFalse(self.maxrss._should_forward(
            self.info(self.maxrss._SI_KERNEL), set()))

    def test_a_targeted_signal_is_forwarded(self):
        self.assertTrue(self.maxrss._should_forward(self.info(0), set()))

    def test_the_same_signal_is_not_forwarded_twice(self):
        self.assertFalse(self.maxrss._should_forward(
            self.info(0), {signal.SIGTERM}))

    def test_a_different_signal_still_is(self):
        self.assertTrue(self.maxrss._should_forward(
            self.info(0, signal.SIGHUP), {signal.SIGTERM}))


class CallerIsLeftAlone(unittest.TestCase):
    """measure() is importable, so it must not leave the caller's signals changed."""

    def setUp(self):
        sys.path.insert(0, HERE)
        import maxrss
        self.maxrss = maxrss

    def tearDown(self):
        sys.path.remove(HERE)

    def test_the_mask_is_restored(self):
        before = signal.pthread_sigmask(signal.SIG_BLOCK, set())
        self.maxrss.measure([sys.executable, "-c", "pass"])
        self.assertEqual(signal.pthread_sigmask(signal.SIG_BLOCK, set()), before)

    def test_a_mask_the_caller_set_is_restored_too(self):
        prior = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGUSR1})
        try:
            self.maxrss.measure([sys.executable, "-c", "pass"])
            self.assertIn(signal.SIGUSR1, signal.pthread_sigmask(signal.SIG_BLOCK, set()))
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, prior)

    def test_the_mask_is_restored_even_when_the_command_does_not_exist(self):
        before = signal.pthread_sigmask(signal.SIG_BLOCK, set())
        code, _, _ = self.maxrss.measure(["/nonexistent/command"])
        self.assertEqual(code, 127)
        self.assertEqual(signal.pthread_sigmask(signal.SIG_BLOCK, set()), before)

    def test_no_handler_is_installed_or_replaced(self):
        def mine(signum, frame):                          # pragma: no cover
            pass
        prior = signal.signal(signal.SIGTERM, mine)
        try:
            self.maxrss.measure([sys.executable, "-c", "pass"])
            self.assertIs(signal.getsignal(signal.SIGTERM), mine)
        finally:
            signal.signal(signal.SIGTERM, prior)

    def test_a_short_command_does_not_pay_the_backstop(self):
        # PLUMB on #2232: the loop waited before each check, so even a command
        # that exits at once paid a full tick and wall time was rounded up.
        # "wall >= 0" would pass with a one-second floor, so the backstop is
        # made long here and the run must finish far inside it.
        prior = self.maxrss._POLL_S
        self.maxrss._POLL_S = 5.0
        try:
            t0 = time.monotonic()
            code, _, wall = self.maxrss.measure([sys.executable, "-c", "pass"])
            elapsed = time.monotonic() - t0
        finally:
            self.maxrss._POLL_S = prior
        self.assertEqual(code, 0)
        self.assertLess(elapsed, 2.0, "paid the backstop: %.3f s of 5.0" % elapsed)
        self.assertLess(wall, 2.0, "reported wall rounded up to the backstop")

    def test_a_stop_signal_pending_before_the_call_is_never_taken(self):
        # PLUMB on #2232: sigtimedwait would eat a signal the caller already had
        # pending, and restoring the mask does not give it back.  It is now left
        # out of the wait set rather than consumed and re-raised, so it keeps
        # its original sender as well as its pending status.
        prior = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})
        seen = []
        handler = signal.signal(signal.SIGTERM, lambda s, f: seen.append(s))
        try:
            os.kill(os.getpid(), signal.SIGTERM)          # now pending, blocked
            self.assertIn(signal.SIGTERM, signal.sigpending())
            self.maxrss.measure([sys.executable, "-c", "pass"])
            self.assertIn(signal.SIGTERM, signal.sigpending(),
                          "the wrapper consumed a signal that was the caller's")
            signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM})
            self.assertEqual(seen, [signal.SIGTERM])
        finally:
            signal.signal(signal.SIGTERM, handler)
            signal.pthread_sigmask(signal.SIG_SETMASK, prior)

    def test_a_signal_the_caller_blocked_is_never_forwarded_to_the_child(self):
        # PLUMB's negative control on #2232: the caller's own pending TERM must
        # never reach the new child.  The child unblocks TERM right after exec
        # and records anything it gets, so if the wrapper forwarded the
        # caller's signal the child would see it.
        prior = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})
        handler = signal.signal(signal.SIGTERM, lambda s, f: None)
        out = os.path.join(tempfile.mkdtemp(prefix="maxrss-neg-"), "got")
        try:
            os.kill(os.getpid(), signal.SIGTERM)          # the caller's, pending
            code, _, _ = self.maxrss.measure([
                sys.executable, "-c",
                "import signal,sys,time\n"
                "signal.signal(signal.SIGTERM, lambda s,f: open(sys.argv[1],'a').write('x'))\n"
                "signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM})\n"
                "time.sleep(0.4)\n", out],
                forward_stops=True)           # even asked to forward, it must not
            self.assertEqual(code, 0)
            self.assertFalse(os.path.exists(out),
                             "the caller's pending signal was sent to the child")
            self.assertIn(signal.SIGTERM, signal.sigpending(),
                          "the caller's signal was consumed")
        finally:
            signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM})
            signal.signal(signal.SIGTERM, handler)
            signal.pthread_sigmask(signal.SIG_SETMASK, prior)
            if os.path.exists(out):
                os.unlink(out)
            os.rmdir(os.path.dirname(out))

    def test_a_sigchld_the_caller_blocked_stays_theirs(self):
        # Also PLUMB's: an importing caller that blocks SIGCHLD keeps it.  The
        # wrapper falls back to the backstop for noticing the exit, which is
        # slower but never steals the caller's signal.
        prior = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGCHLD})
        try:
            code, _, _ = self.maxrss.measure([sys.executable, "-c", "pass"])
            self.assertEqual(code, 0)       # still reaped, via the backstop
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, prior)

    def test_an_ordinary_run_still_measures(self):
        code, peak, wall = self.maxrss.measure([sys.executable, "-c", "pass"])
        self.assertEqual(code, 0)
        self.assertTrue(peak is None or peak > 0)
        self.assertGreaterEqual(wall, 0.0)

    def test_a_command_that_dies_of_a_signal_still_reports_128_plus_n(self):
        code, _, _ = self.maxrss.measure(
            [sys.executable, "-c", "import os, signal; os.kill(os.getpid(), signal.SIGKILL)"])
        self.assertEqual(code, 128 + signal.SIGKILL)

    def test_the_child_does_not_inherit_the_blocked_mask(self):
        # The wrapper blocks the stop signals around the fork.  If that mask
        # survived the exec, the command would ignore the stop it is sent.
        code, _, _ = self.maxrss.measure([
            sys.executable, "-c",
            "import signal, sys;"
            "blocked = signal.pthread_sigmask(signal.SIG_BLOCK, set());"
            "sys.exit(1 if signal.SIGTERM in blocked else 0)"])
        self.assertEqual(code, 0, "SIGTERM was still blocked in the command")


if __name__ == "__main__":
    unittest.main(verbosity=2)
