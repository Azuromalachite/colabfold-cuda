"""Generate paired five-sample variants of the two 64-row atom kernels."""
from pathlib import Path
import sys

path = Path(sys.argv[1]) / "ln.cuh"
mode = sys.argv[2]
# Transpose the linear CTA order without moving any tensor.
tile, local = {
    "adjacent": ("blockIdx.x % 5 * (gridDim.x / 5) + blockIdx.x / 5", None),
    "direct": ("blockIdx.x % 5 * (gridDim.x / 5) + blockIdx.x / 5", "blockIdx.x / 5"),
    "grid": ("blockIdx.x * gridDim.y + blockIdx.y", "blockIdx.y"),
    "partial": (None, "blockIdx.y"),
    "linear": ("blockIdx.x", "blockIdx.x % (gridDim.x / 5)"),
}[mode]
src = path.read_text().replace("arm ? tileMode : 0", "0")
assert src.count("GROUP ? blockIdx.x * gridDim.y + blockIdx.y") == 2
if mode == "partial":
    # Mask each sample separately so extra lanes cannot update the next
    # sample or index past the conditioning.
    src = src.replace("row < p.A", "row < (GROUP ? (int)(blockIdx.x + 1) * p.q1 : p.A)")
    start = "const int a0 = (int)(GROUP ? blockIdx.x * gridDim.y + blockIdx.y : blockIdx.x) * 64;"
    assert src.count(start) == 2
    src = src.replace(start, "const int a0 = GROUP ? (int)blockIdx.x * p.q1 + (int)blockIdx.y * 64 : (int)blockIdx.x * 64;")
else:
    src = src.replace("GROUP ? blockIdx.x * gridDim.y + blockIdx.y", f"GROUP ? ({tile})")
pr = "GROUP ? (int)blockIdx.y * 64 + (row - a0) : "
assert src.count(pr) == 4
src = src.replace(pr, f"GROUP ? (int)({local}) * 64 + (row - a0) : " if local else "")

# Force all six paths to use the chosen schedule for the trial arm,
# including the unconditioned QKV control and FFN without projection.
for kernel, size, threads, condition, alt in (
    ("atomQkv90LnK<false, true>", "Q4LN_SMEM", 512, "preNormed", "atomQkv90LnK<true, true>"),
    ("atomFfn90LnK<false, true, true>", "SM0_1", 384, "!hasTr2", "atomFfn90LnK<false, false, true>"),
):
    attr = next(line for line in src.splitlines() if "cudaFuncSetAttribute(" + kernel in line)
    other_size = size.replace("SM0_1", "SM0_0")
    src = src.replace(attr, attr + "\n" + attr.replace(kernel, alt).replace(size, other_size))
    start = src.index("  if (", src.index("return launch" + ("Qkv" if threads == 512 else "Ffn") + "T<96>"))
    end = src.index("    return;", start)
    assert "groupAtomTiles" in src[start:end] and kernel in src[start:end]
    grid = "dim3(5, q1 / 64)" if mode == "grid" else "A / 64"
    if mode == "partial":
        grid = "dim3(5, (q1 + 63) / 64)"
    src = src[:start] + f"""  if (arm) {{
    if ({condition}) {alt}<<<{grid}, {threads}, {other_size}, STREAM>>>(p);
    else {kernel}<<<{grid}, {threads}, {size}, STREAM>>>(p);
""" + src[end:]
path.write_text(src)
