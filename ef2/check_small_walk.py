"""CPU gate: compile the actual small ESM walk and check every source/view bound.

Input JSON holds {"shapes": {model: {source_name: [dimensions]}}}, extracted
from the released blobs and their LM NPZ shims by small_walk_shapes.cpp.
See ef2/README.md. The walk itself needs no GPU or model values.
"""
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parent
if len(sys.argv) != 2:
    sys.exit("usage: python3 ef2/check_small_walk.py shapes.json (see ef2/README.md)")
shapes = json.loads(Path(sys.argv[1]).read_text())["shapes"]
reports = []
for model in ("esmfold2_lm600m", "esmfold2_lm300m"):
    source = shapes[model]
    init = ",\n".join("{" + json.dumps(k) + ",{" + ",".join(map(str, v)) + "}}" for k, v in source.items())
    cpp = '#include <iostream>\n#include <vector>\n#include <string>\n#include "walks.inc"\n#include "small_walk.cuh"\n'
    cpp += 'int main() try {std::map<std::string,std::vector<long long>> s={' + init + '};\n'
    cpp += 'for(auto& l:walk_esmfold2_small(s,' + ("true" if "600" in model else "false") + '))std::cout<<l<<"\\n";}\n'
    cpp += 'catch (const std::exception& e) {std::cerr << e.what() << "\\n"; return 1;}\n'
    with tempfile.TemporaryDirectory() as tmp:
        code, exe = Path(tmp) / "gate.cc", Path(tmp) / "gate"
        code.write_text(cpp)
        subprocess.run(["c++", "-std=c++17", "-I", str(root / "src"), str(code), "-o", str(exe)], check=True)
        try:
            lines = subprocess.check_output([str(exe)], text=True).splitlines()
        except subprocess.CalledProcessError as e:
            sys.exit(f"{model}: walk failed (exit {e.returncode})")
    targets, metadata = set(), {}
    for line in lines:
        t = line.split(); kind, name = t[:2]
        if kind == "m":
            metadata[name] = float(t[2]); continue
        targets.add(name)
        if kind == "b":
            src, first, n = t[2], int(t[3]), int(t[4])
            if src not in source or not 0 <= first < first + n <= math.prod(source[src]):
                raise AssertionError(line)
        elif kind == "p":
            n, op, rank = int(t[2]), t[3], int(t[4])
            if op not in ("v", "x", "i", "o") or not 1 <= rank <= 6:
                raise AssertionError(line)
            dims = list(map(int, t[5:5 + rank])); pos = 5 + rank
            if len(dims) != rank or any(d <= 0 for d in dims):
                raise AssertionError(line)
            dst = int(t[pos]); strides = list(map(int, t[pos + 1:pos + 1 + rank])); pos += rank + 1
            def bounds(start, stride):
                # zip would silently drop the axes missing from a truncated view.
                if len(stride) != rank:
                    raise AssertionError(line)
                offsets = [(d - 1) * s for d, s in zip(dims, stride)]
                return start + sum(min(x, 0) for x in offsets), start + sum(max(x, 0) for x in offsets)
            low, high = bounds(dst, strides)
            if not 0 <= low <= high < n:
                raise AssertionError(line)
            for _ in range(0 if op == "o" else 2 if op == "x" else 1):
                src, off = t[pos], int(t[pos + 1]); strides = list(map(int, t[pos + 2:pos + 2 + rank])); pos += rank + 2
                low, high = bounds(off, strides)
                if src not in source or not 0 <= low <= high < math.prod(source[src]):
                    raise AssertionError(line)
        elif kind not in ("z", "c"):
            raise AssertionError(line)
    if not targets:
        raise AssertionError(f"{model}: no tensor instructions")
    for name in targets:
        if (name.startswith(("f/coda/", "f/lmEncoder/", "f/confidence/paeNorm/"))
                or name in ("f/recycle/decay", "f/readout")):
            raise AssertionError(f"{model}: unexpected tensor {name}")
    expected = {"meta/msaFeatures": 0, "meta/samplerSteps": 15, "meta/lmDropout": 0,
                "f/confidence/distanceEmbedding#0": 128}
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise AssertionError(f"expected {key} == {value} for {model}, got {metadata.get(key)}")
    reports.append(dict(model=model, tensors=len(targets), walk_lines=len(lines), all_source_and_view_bounds_valid=True))
print(json.dumps(reports, indent=2))
