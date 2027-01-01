#!/usr/bin/env python3
"""Run a command and report its peak resident set size and wall time.

`/usr/bin/time -v` is not on every box these ports are measured on, and the
obvious substitute - polling /proc/<pid>/status for VmHWM in a loop - has a
hole: a command that finishes between two polls is never sampled at all, and
one that finishes just after a poll is reported at whatever its high-water mark
was at that poll rather than at exit.  VmHWM is monotonic, so polling can never
overstate a peak, but it can understate one, and it reports nothing at all for a
command shorter than the polling interval.

os.wait4 returns the child's host memory high-water mark at exit, including
the time before exec. Linux preserves usage across exec (getrusage(2)).
For a tiny command the reported peak can come from the forked Python
process. It does not measure GPU memory or sum concurrent child peaks.

    python3 dev/tools/maxrss.py -- ./cf-af3 --job=j.json --out=o
    python3 dev/tools/maxrss.py --json -- python3 -c 'pass'

The child keeps this process's stdin, stdout and stderr, and its exit status is
propagated: a command killed by signal N exits 128+N here, which is the shell's
convention.  The measurement goes to stderr by default, so a measured command's
own stdout stays usable in a pipeline.

--json writes one JSON object to stdout instead.  That is only safe for a child
that prints nothing: the child owns stdout too, and its output lands in the same
stream, which leaves nothing parseable.  --json-out PATH is the channel with no
such hazard, and works whatever the child prints.
"""

import argparse
import json
import os
import signal
import sys
import time


# The signals that mean "stop now".  Left to Python's defaults, a SIGTERM or
# SIGHUP aimed at this process alone kills the wrapper and leaves the measured
# command running with nobody left to record it - on a shared card, a benchmark
# that keeps the GPU and reports nothing.
_STOP = frozenset(s for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
                  if s is not None)

# Waited on alongside them, so the child's exit ends the wait at once instead of
# at the next tick.  Without it every run, however short, paid a full _POLL_S.
_WAIT = frozenset(_STOP | {signal.SIGCHLD})

# The longest one sigtimedwait may block.  SIGCHLD ends it when the child exits
# and a stop signal ends it immediately, so this is only a backstop against a
# SIGCHLD that arrived before the wait began; it is not a polling interval and
# no run should pay it.
_POLL_S = 0.05

# siginfo.si_code for a signal the kernel raised rather than one a process sent
# with kill(2).  Python does not export SI_KERNEL and the value is Linux's.
# Measured on this box: a pty's INTR character gives si_code=128 si_pid=0, and
# an explicit kill() gives si_code=0 with the sender's pid.  That difference is
# what lets this forward a stop without ever signalling a child twice - a
# terminal's Ctrl-C reaches the whole foreground group, the child included.
_SI_KERNEL = 0x80


# ru_maxrss is kilobytes on Linux and bytes on macOS (getrusage(2)).  Every box
# in this repository's gates is Linux; the check is here so a macOS run reports
# nothing rather than reporting a number 1024 times too large.
_RU_MAXRSS_IS_KIB = sys.platform.startswith("linux")


class MeasureError(Exception):
    """The command could not be run at all, as opposed to running and failing."""


def _forward(info, pid, already):
    """Pass one stop signal on to the child, unless it has already had it.

    `info` is the siginfo sigtimedwait returned.  A signal the kernel raised -
    a terminal's Ctrl-C, which goes to every process in the foreground group -
    has reached the child on its own, and sending a second one would cut short
    a child that is shutting down cleanly.  One sent with kill(2) to this
    process alone has not reached it, so it is forwarded, once per signal.
    """
    sig = info.si_signo
    if info.si_code == _SI_KERNEL or sig in already:
        return
    already.add(sig)
    try:
        os.kill(pid, sig)
    except ProcessLookupError:               # it exited between wait and kill
        pass


def measure(argv):
    """Run argv, returning (exit status, peak RSS in KiB or None, wall seconds).

    The exit status follows the shell: 128+N for a command killed by signal N.
    Peak RSS is None where this platform's ru_maxrss unit is not known.

    A stop signal aimed at this process is passed to the command and then
    waited out, so that one arrives at one clean shutdown and one final
    measurement rather than at a dead wrapper and a command still holding the
    card.  Only the direct child is signalled: a command that forks further
    children of its own is responsible for its own group, and this does not
    reach them.

    **The two deliveries behave differently and both are supported scope.**

      - Aimed at this process (`kill -TERM <wrapper>`): the command has not had
        it, so it is forwarded, once per signal number.
      - Aimed at the group, which is what a terminal's Ctrl-C does and what
        `timeout N maxrss.py ...` does: the kernel has already delivered it to
        the command.  A terminal signal is recognised by siginfo.si_code and
        not forwarded, so the command gets exactly one.  A group signal sent
        with killpg(2) is indistinguishable from a targeted kill(2) - same
        si_code, same si_pid - so it **is** forwarded and the command receives
        **two**.  Under `timeout`, a command expecting one SIGTERM gets two,
        which can tear it down mid-write.

    The second case is a real limitation and not an edge: `timeout N
    maxrss.py ./cf-af3` is an ordinary way to reach for this.  It is written
    here rather than left to be discovered, and pinned by a test.

    No signal handler is installed.  The stop signals are blocked for the
    duration and read with sigtimedwait, so an importing caller's handlers are
    untouched and its mask is restored before this returns, by whichever path
    it returns.  A blocked signal that is never consumed here stays pending
    and reaches the caller once the mask goes back.
    """
    if not argv:
        raise MeasureError("no command given")
    t0 = time.monotonic()
    # Block before forking, so a signal arriving in the window between fork and
    # the first wait cannot be lost: it stays pending and sigtimedwait finds it.
    # Any stop signal already pending when we are called belongs to the caller,
    # not to this run: sigtimedwait would consume it and the caller would never
    # see it, which restoring the mask does not undo.  Note them now and raise
    # them again on the way out.
    inherited = signal.sigpending() & _STOP
    prior = signal.pthread_sigmask(signal.SIG_BLOCK, _WAIT)
    try:
        try:
            pid = os.fork()
        except OSError as e:                              # pragma: no cover
            raise MeasureError("fork failed: %s" % e)
        if pid == 0:
            # The child.  Restore the inherited mask first: a command that
            # started with SIGTERM blocked would ignore the stop this wrapper
            # forwards, which is the opposite of the point.
            try:
                signal.pthread_sigmask(signal.SIG_SETMASK, prior)
                os.execvp(argv[0], argv)
            except FileNotFoundError:
                os._exit(127)
            except PermissionError:
                os._exit(126)
            except OSError:
                os._exit(126)
            os._exit(127)                                 # pragma: no cover
        forwarded = set()
        while True:
            done, status, usage = os.wait4(pid, os.WNOHANG)
            if done == pid:
                break
            info = signal.sigtimedwait(_WAIT, _POLL_S)
            if info is not None and info.si_signo != signal.SIGCHLD:
                _forward(info, pid, forwarded)
    finally:
        for sig in sorted(inherited):
            if sig not in signal.sigpending():
                signal.raise_signal(sig)      # we ate the caller's; hand it back
        signal.pthread_sigmask(signal.SIG_SETMASK, prior)
    wall = time.monotonic() - t0
    if os.WIFSIGNALED(status):
        code = 128 + os.WTERMSIG(status)
    else:
        code = os.WEXITSTATUS(status)
    peak = usage.ru_maxrss if _RU_MAXRSS_IS_KIB else None
    return code, peak, wall


def report(code, peak, wall, as_json, out=None, err=None):
    """Write one measurement.  Streams are resolved here, not at import."""
    out = sys.stdout if out is None else out
    err = sys.stderr if err is None else err
    if as_json:
        json.dump({"exit": code,
                   "peak_rss_kib": peak,
                   "wall_s": round(wall, 6)}, out)
        out.write("\n")
        return
    if peak is None:
        err.write("peak RSS unavailable on %s; %.3f s; exit %d\n"
                  % (sys.platform, wall, code))
    else:
        err.write("peak RSS %d KiB (%.1f MiB); %.3f s; exit %d\n"
                  % (peak, peak / 1024.0, wall, code))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    p = argparse.ArgumentParser(
        description="run a command and report its peak RSS and wall time",
        epilog="put -- before the command so its own flags are not read here")
    p.add_argument("--json", action="store_true",
                   help="one JSON object on stdout; only safe if the child prints nothing")
    p.add_argument("--json-out", metavar="PATH",
                   help="write the JSON object to PATH; safe whatever the child prints")
    p.add_argument("command", nargs=argparse.REMAINDER,
                   help="the command, after --")
    a = p.parse_args(argv)
    cmd = a.command[1:] if a.command[:1] == ["--"] else a.command
    if not cmd:
        p.error("no command given (use -- before it)")
    try:
        code, peak, wall = measure(cmd)
    except MeasureError as e:
        sys.stderr.write("maxrss: %s\n" % e)
        return 2
    if a.json_out:
        with open(a.json_out, "w") as f:
            report(code, peak, wall, True, out=f)
    # The stderr line still prints alongside --json-out: it disturbs no pipeline
    # and a silent measuring tool is a measuring tool nobody notices failed.
    report(code, peak, wall, a.json)
    return code


if __name__ == "__main__":
    sys.exit(main())
