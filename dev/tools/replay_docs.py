"""Print an additions-only patch for a Markdown section on top of origin/faster.

  python3 dev/tools/replay_docs.py homie/my-note dev/af3.md '## Results' > note.patch

Uses existing remote-tracking refs, from any subdirectory. Review the patch and
apply it on the intended checkout. Nothing is fetched, checked out or staged.
Exit 0 for a patch, 2 if identical upstream, 1 for a refusal or read error.
Supports ATX headings and fenced code at top level, not a full Markdown parser.
"""
import difflib
import re
import subprocess
import sys
from pathlib import PurePosixPath


def read(branch, path):
    ref = f"refs/remotes/origin/{branch}:{path}"
    data = subprocess.check_output(["git", "cat-file", "blob", ref])
    if b"\0" in data:
        raise ValueError(f"not a text file at {ref}")
    return data.decode("utf-8")


def sections(text, heading):
    """Return all sections starting with this exact heading, including children."""
    found = []
    start = level = fence = None
    pos = 0
    for line in text.split("\n"):
        stripped = line.rstrip("\r")
        if fence:
            if re.fullmatch(r" {0,3}" + fence[0] + "{" + str(len(fence)) + r",}[ \t]*", stripped):
                fence = None
        elif m := re.match(r" {0,3}(`{3,}|~{3,})(.*)", stripped):
            if m[1][0] != "`" or "`" not in m[2]:
                fence = m[1]
        elif m := re.match(r" {0,3}(#{1,6})(?:[ \t]|$)", stripped):
            if start is not None and len(m[1]) <= level:
                found.append(text[start:pos])
                start = None
            if stripped == heading:
                start, level = pos, len(m[1])
        pos += len(line) + 1
    if fence:
        raise ValueError("unclosed code fence")
    if start is not None:
        found.append(text[start:])
    return [part.replace("\r\n", "\n").rstrip("\n") for part in found]


def replay(branch, path, heading):
    p = PurePosixPath(path)
    if p.is_absolute() or ".." in p.parts or str(p) != path or any(c in path for c in '\t\r\n"\\'):
        raise ValueError("use a repository-relative document path")
    before = read("faster", path)
    source = sections(read(branch, path), heading)
    existing = sections(before, heading)
    if len(source) != 1 or len(existing) > 1:
        raise ValueError("expected one source heading and at most one upstream")
    if existing:
        if existing != source:
            raise ValueError("different content under this heading upstream")
        print("already upstream", file=sys.stderr)
        return 2
    if before and not before.endswith("\n"):
        raise ValueError("appending would change the last line upstream")
    newline = "\r\n" if before.endswith("\r\n") else "\n"
    sep = newline if before and not before.endswith(newline * 2) else ""
    addition = sep + source[0].replace("\n", newline) + newline
    # Tab terminates the path even if it contains spaces. Split on LF only.
    old = [s + "\n" for s in before.split("\n")[:-1]]
    extra = [s + "\n" for s in addition.split("\n")[:-1]]
    patch = difflib.unified_diff(old, old + extra, "a/" + path + "\t", "b/" + path + "\t")
    sys.stdout.buffer.write("".join(patch).encode("utf-8"))
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit("usage: replay_docs.py BRANCH FILE '## Heading'")
    try:
        sys.exit(replay(*sys.argv[1:]))
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
