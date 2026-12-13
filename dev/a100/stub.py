#!/usr/bin/env python3
"""Dev-only: stub the body of every __global__ kernel whose name is not in a keep-list.

A stubbed kernel's body becomes a trap, so cicc/ptxas spend ~nothing on it and a run that
reaches one fails loudly instead of computing garbage. Used by dev/opus/fastbuild.sh on a
COPY of the tree - never on the checkout itself.

usage: stub.py <keep-list file> <file> [<file> ...]   (files rewritten in place)
"""
import os, re, sys

keep = set()
for line in open(sys.argv[1]):
    line = line.strip()
    if line and not line.startswith("#"):
        keep.add(line.split("::")[-1])

IDENT = re.compile(r"[A-Za-z_]\w*")


def skip_ws_comments(s, i):
    n = len(s)
    while i < n:
        if s[i].isspace():
            i += 1
        elif s.startswith("//", i):
            j = s.find("\n", i)
            i = n if j < 0 else j + 1
        elif s.startswith("/*", i):
            j = s.find("*/", i + 2)
            i = n if j < 0 else j + 2
        elif s[i] == "#" and (i == 0 or s.rfind("\n", 0, i) >= s.rfind("\n", 0, i) and s[s.rfind("\n", 0, i) + 1:i].strip() == ""):
            j = s.find("\n", i)
            i = n if j < 0 else j + 1
        else:
            break
    return i


def match(s, i, open_c, close_c):
    """s[i] == open_c; return index just past the matching close_c (skips strings/comments)."""
    depth = 0
    n = len(s)
    while i < n:
        c = s[i]
        if s.startswith("//", i):
            j = s.find("\n", i); i = n if j < 0 else j + 1; continue
        if s.startswith("/*", i):
            j = s.find("*/", i + 2); i = n if j < 0 else j + 2; continue
        if c == '"' or c == "'":
            q = c; i += 1
            while i < n and s[i] != q:
                i += 2 if s[i] == "\\" else 1
            i += 1; continue
        if c == open_c:
            depth += 1
        elif c == close_c:
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return -1


def process(src):
    out = []
    pos = 0
    stubbed = kept = 0
    for m in re.finditer(r"\b__global__\b", src):
        if m.start() < pos:
            continue
        # skip occurrences inside a comment line or a #define
        ls = src.rfind("\n", 0, m.start()) + 1
        line_prefix = src[ls:m.start()]
        if "//" in line_prefix or line_prefix.lstrip().startswith("#"):
            continue
        i = m.end()
        name = None
        while True:
            i = skip_ws_comments(src, i)
            im = IDENT.match(src, i)
            if not im:
                break
            tok = im.group(0)
            j = skip_ws_comments(src, im.end())
            if tok in ("__launch_bounds__", "__maxnreg__", "__cluster_dims__") and j < len(src) and src[j] == "(":
                i = match(src, j, "(", ")")
                continue
            if j < len(src) and src[j] == "(":
                name = tok
                i = j
                break
            if j < len(src) and src[j] == ":" and src.startswith("::", j):
                i = j + 2
                continue
            i = im.end()
        if name is None:
            continue
        pend = match(src, i, "(", ")")
        if pend < 0:
            continue
        j = skip_ws_comments(src, pend)
        if j >= len(src) or src[j] != "{":
            continue  # a declaration
        bend = match(src, j, "{", "}")
        if bend < 0:
            continue
        if name in keep:
            kept += 1
            continue
        out.append(src[pos:j])
        # (STUB_NAMES=1: a stub prints its name and returns, so ONE run lists every kernel missing from the keep-list -
        # the fold it computes is garbage; the default is a trap)
        out.append('{ if (!blockIdx.x && !blockIdx.y && !threadIdx.x && !threadIdx.y) printf("STUB %s\\n"); }' % name if os.environ.get("STUB_NAMES") else '{ asm volatile("trap;"); }')
        pos = bend
        stubbed += 1
    out.append(src[pos:])
    return "".join(out), stubbed, kept


total_s = total_k = 0
for path in sys.argv[2:]:
    s = open(path).read()
    if "__global__" not in s:
        continue
    new, ns, nk = process(s)
    total_s += ns; total_k += nk
    if ns:
        open(path, "w").write(new)
print(f"stub.py: {total_s} kernels stubbed, {total_k} kept", file=sys.stderr)
