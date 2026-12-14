"""Generate paired five-sample variants of the two 64-row atom kernels."""
from pathlib import Path
import re
import sys

path = Path(sys.argv[1]) / "ln.cuh"
mode = sys.argv[2]
# Transpose the linear CTA order without moving any tensor. The host checks
# whole tiles per sample, so the local row is also known without a remainder.
tile, local = {
    "adjacent": ("blockIdx.x % 5 * (gridDim.x / 5) + blockIdx.x / 5", None),
    "direct": ("blockIdx.x % 5 * (gridDim.x / 5) + blockIdx.x / 5", "blockIdx.x / 5"),
    "grid": ("blockIdx.x * gridDim.y + blockIdx.y", "blockIdx.y"),
    "linear": ("blockIdx.x", "blockIdx.x % (gridDim.x / 5)"),
}[mode]
src = path.read_text().replace("arm ? tileMode : 0", "0")
for name in ("atomQkv90LnK", "atomFfn90LnK"):
    start = src.rindex("template <", 0, src.index(name + "(const"))
    end = src.index("\n}", src.index(name + "(const")) + 2
    new = "group" + name
    body = src[start:end].replace(name, new)
    assert body.count("(int)blockIdx.x * 64") == 1
    body = body.replace("(int)blockIdx.x * 64", f"(int)({tile}) * 64")
    if local:
        pr = "(row < p.q1) ? row : (row % p.q1)"
        assert pr in body
        body = body.replace(pr, f"(int)({local}) * 64 + (row - a0)")
    src = src[:end] + "\n" + body + src[end:]
    src = re.sub(r"^.*cudaFuncSetAttribute\(" + name + r"<.*$", lambda m:
                 m[0] + "\n" + m[0].replace(name, new), src, flags=re.M)

    def launch(match):
        control = match[0]
        trial = control.replace(name, new)
        if mode == "grid":
            kernel, args = trial.split("<<<")
            trial = kernel + "<<<dim3(5, q1 / 64)," + args.split(",", 1)[1]
        return "{ if (arm) " + trial + " else " + control + " }"

    src, count = re.subn(name + r"<.*?<<<.*?>>>\(p\);", launch, src)
    assert count == (2 if "Qkv" in name else 4)
path.write_text(src)
