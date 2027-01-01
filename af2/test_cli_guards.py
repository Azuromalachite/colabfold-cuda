"""Check the flags cf-af2 refuses before it needs a card or a checkpoint.

af2 is the one port whose strict flag (`--recycles`, an integer in [0, 1024] through
`lf::intFlag`, cpp/featurise/run_flags.h) has no test of its own, where af3, ef2 and
bioemu2 each have test_sample_args.py.  `cpp/featurise/af2_export_cli_guards_test.cpp`
passes `--recycles=0` as a fixture while testing other guards of `exportAf2`, so it
says nothing about what cf-af2 does with a malformed one.

Every case here is refused during argument parsing, before the checkpoint is read and
before any CUDA call, so this runs on a machine with no card and no weights.

The control matters as much as the refusals: 0, 1 and 1024 must get PAST the parser
and fail on the missing `--weights` instead.  Without it a build that refused every
value whatsoever would pass.

NOT covered here, and both need a checkpoint:

  - the second parse site, in `serveJobs` under `--serve`, which reads both flags
    again per request.  The `--weights` check runs before it, so that path cannot
    be reached without real weights.  ef2/test_sample_args.py covers the
    equivalent per-request behaviour for cf-ef2, including that a refused request
    leaves the ones beside it as they were.
  - `--warm=L,N,E,T`, which is validated after the checkpoint is open.

The --tolerance cases fail on faster before this branch: af2 read that flag with a bare
strtod of its own instead of the shared rule.

    python3 af2/test_cli_guards.py
"""
from pathlib import Path
import subprocess
import sys

# Refused by lf::intFlag: no sign, no whitespace, no hex, no exponent, digits only, the
# whole string, in range.  "" and "2 " are the shapes that silently folded a default
# before run_flags.h existed (colabfold-cuda #95).
BAD_RECYCLES = ("", "-1", "+7", "2 ", " 2", "7x", "0x10", "1e2", "1025", "99999999999")
GOOD_RECYCLES = ("0", "1", "1024")
RECYCLES_SENTENCE = "--recycles takes an integer in [0, 1024], not "

# --tolerance follows the same rule through lf::doubleFlag.  "0x1", "0x10" and "+1"
# are the shapes a bare strtod took and this one does not: 0x5 is a valid C99 hex
# float meaning 5.0, so a mistyped 0.5 used to fold at a tolerance ten times larger
# instead of being refused.
BAD_TOLERANCE = ("abc", "", "0x1", "0x10", "+1", "1,6", " 1", "-1", "-0.0", "inf",
                 "nan", "1.5x")
# ".5" has no leading digit and "1e+2" carries a plus INSIDE the exponent: both are
# accepted, which keeps "no leading sign" distinct from "no plus anywhere".
GOOD_TOLERANCE = ("0.5", "0", "1e-3", "1e2", ".5", "1e+2")
TOLERANCE_SENTENCE = "--tolerance takes a number >= 0, not "

# What a value that cleared the parser hits next, with no --weights given.
PAST_THE_PARSER = "--weights=<dir> is required"


def run(binary, *args):
    r = subprocess.run([str(binary), "/tmp", *args],
                       capture_output=True, text=True, timeout=120)
    return r.returncode, r.stdout + r.stderr


def main():
    binary = Path(__file__).resolve().parents[1] / "cf-af2"
    if not binary.exists():
        sys.exit("build cf-af2 first: bash build.sh af2")

    for value in BAD_RECYCLES:
        code, out = run(binary, "--recycles=" + value)
        assert code == 1, (value, code, out[-400:])
        assert RECYCLES_SENTENCE + value in out, (value, out[-400:])

    # The control.  These must reach the checkpoint check, which is a different
    # refusal: a binary that rejected everything would satisfy the loop above.
    for value in GOOD_RECYCLES:
        code, out = run(binary, "--recycles=" + value)
        assert code == 1, (value, code, out[-400:])
        assert PAST_THE_PARSER in out, (value, out[-400:])
        assert RECYCLES_SENTENCE not in out, (value, out[-400:])

    # Behaviour first, and it is the part that matters: refused AT THE PARSER, which
    # is what "PAST_THE_PARSER not in out" says.  Asserted without reference to the
    # wording, so a reworded message does not look like a regression.
    for value in BAD_TOLERANCE:
        code, out = run(binary, "--tolerance=" + value)
        assert code == 1, (value, code, out[-400:])
        assert PAST_THE_PARSER not in out, (value, out[-400:])
        # Exit 1 and the absence of a later message are also what an unrelated
        # early failure looks like.  Requiring the flag to be NAMED is what makes
        # this loop say "refused for this reason" rather than "refused".
        assert "--tolerance" in out, (value, out[-400:])

    # Then the wording, once, so the sentence a user sees is pinned somewhere.
    code, out = run(binary, "--tolerance=0x5")
    assert TOLERANCE_SENTENCE + "0x5" in out, out[-400:]

    for value in GOOD_TOLERANCE:
        code, out = run(binary, "--tolerance=" + value)
        assert code == 1 and PAST_THE_PARSER in out, (value, code, out[-400:])

    code, out = run(binary, "--nosuchflag")
    assert code == 1 and "unknown flag --nosuchflag" in out, (code, out[-400:])

    # A refused flag is refused wherever it sits on the line, not only first.
    code, out = run(binary, "--tolerance=0.5", "--recycles=7x")
    assert code == 1 and RECYCLES_SENTENCE + "7x" in out, (code, out[-400:])

    print("af2 cli guards: ok (%d refused, %d past the parser)"
          % (len(BAD_RECYCLES) + len(BAD_TOLERANCE) + 2,
             len(GOOD_RECYCLES) + len(GOOD_TOLERANCE)))


if __name__ == "__main__":
    main()
