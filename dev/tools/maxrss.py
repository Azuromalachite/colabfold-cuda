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
# The set is narrowed per call: a signal the caller already had blocked stays
# out of it, so it keeps its pending status and its original sender rather than
# being consumed here.
_WAKE = signal.SIGCHLD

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


def _should_forward(info, already):
    """Whether this stop signal has to be passed on to the child.

    Only in forwarding mode, and only for a signal the child cannot have had.
    A signal the kernel raised - a terminal's Ctrl-C - went to the whole
    foreground group, the child included, so a copy would be a second one.
    Kept separate from the sending so a test can check the decision itself:
    standard signals coalesce, so counting deliveries at the child cannot tell
    a correct decision from a lucky merge.
    """
    sig = info.si_signo
    return sig not in already and info.si_code != _SI_KERNEL


def _forward(info, pid, already):
    """Send it, once per signal number."""
    sig = info.si_signo
    already.add(sig)
    try:
        os.kill(pid, sig)
    except ProcessLookupError:               # it exited between wait and kill
        pass


def measure(argv, forward_stops=False):
    """Run argv, returning (exit status, peak RSS in KiB or None, wall seconds).

    The exit status follows the shell: 128+N for a command killed by signal N.
    Peak RSS is None where this platform's ru_maxrss unit is not known.

    A stop signal is not allowed to kill this process before the command has
    finished, so that a run ends in one clean shutdown and one final
    measurement rather than in a dead wrapper and a command still holding the
    card.  No handler is installed: the stop signals are blocked and read with
    sigtimedwait, so an importing caller's handlers are untouched and its mask
    is restored before this returns, by whichever path it returns.

    On a host without the Linux signal wait API the default is the
    original blocking wait4 measurement. Forwarding requires that API.

    **Which mode to use.**

      - *Default, `forward_stops=False`.*  The ordinary benchmark path, and
        what `timeout N maxrss.py ./cf-af3` or a terminal's Ctrl-C needs: both
        send to the whole group, so the kernel has already delivered to the
        command.  Nothing is forwarded; the wrapper only reaps and reports.
        The command gets exactly the one delivery the kernel made.
      - *`forward_stops=True`, the `--forward-stops` flag.*  For a supervisor
        that signals the wrapper alone, by pid.  The command has not had the
        signal, so it is sent on, once per signal number.  A signal the kernel
        raised is still recognised by siginfo.si_code and not doubled.

        Do not use it under a group-directed sender.  killpg(2) is
        indistinguishable from a targeted kill(2) - same si_code, same si_pid -
        so the command would receive the kernel's copy and ours.

    Only the direct child is ever signalled: a command that forks further
    children of its own is responsible for its own group.  The child's process
    group is left alone, so it stays in the foreground group and keeps normal
    terminal behaviour.

    A stop signal the caller had already blocked is left out of the wait set
    entirely, rather than consumed and re-raised: that preserves both its
    pending status and its original sender, and guarantees it can never be
    forwarded to a child it was not meant for.  The same goes for SIGCHLD,
    at the cost of falling back to _POLL_S for noticing the child's exit.
    """
    if not argv:
        raise MeasureError("no command given")
    t0 = time.monotonic()
    # Block before forking, so a signal arriving in the window between fork and
    # the first wait cannot be lost: it stays pending and sigtimedwait finds it.
    # Probe before fork. Some Unix platforms have wait4 but no sigtimedwait.
    use_signals = (sys.platform.startswith("linux")
                   and callable(getattr(signal, "pthread_sigmask", None))
                   and callable(getattr(signal, "sigtimedwait", None)))
    if forward_stops and not use_signals:
        raise MeasureError("--forward-stops requires Linux with sigtimedwait and pthread_sigmask")
    prior = None
    ours = set()
    if use_signals:
        held = signal.pthread_sigmask(signal.SIG_BLOCK, set())
        ours = (_STOP | {_WAKE}) - held
        prior = signal.pthread_sigmask(signal.SIG_BLOCK, ours)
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
                if prior is not None:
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
            done, status, usage = os.wait4(pid, os.WNOHANG if ours else 0)
            if done == pid:
                break
            info = signal.sigtimedwait(ours, _POLL_S)
            if info is None or info.si_signo == _WAKE:
                continue
            if forward_stops and _should_forward(info, forwarded):
                _forward(info, pid, forwarded)
    finally:
        if prior is not None:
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
    p.add_argument("--forward-stops", action="store_true",
                   help="pass INT/TERM/HUP on to the command; for a supervisor "
                        "that signals this wrapper alone, by pid. Leave it off "
                        "under a group-directed sender such as timeout(1) or a "
                        "terminal: those reach the command already, and "
                        "forwarding would deliver a second one")
    a = p.parse_args(argv)
    cmd = a.command[1:] if a.command[:1] == ["--"] else a.command
    if not cmd:
        p.error("no command given (use -- before it)")
    try:
        code, peak, wall = measure(cmd, forward_stops=a.forward_stops)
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
