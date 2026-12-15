"""Compare five-sample CTA orders on the transposed atom projections."""
from pathlib import Path
import sys

dst = Path(sys.argv[1])
mode = sys.argv[2]
src = Path("af3/src/atomffn90t.cuh").read_text()
# In the reference graph force the original launch order and row remainder.
condition = "p.A == 5LL * p.q1 && atomSms() == 114"
assert src.count(condition) == 2
# The bundle comparison uses the previous five-sample mapping as its
# control. Keep the older comparisons isolated from the new schedule.
selector = "if (bundleSamples<NA>(p.q1))"
assert src.count(selector) == 2
if mode == "bundle":
    src = src.replace(selector, "if (arm && bundleSamples<NA>(p.q1))")
else:
    src = src.replace(selector, "if constexpr (false)")
    src = src.replace(condition, "arm")
if mode not in ("transposed", "bundle"):
    src = src.replace("atomTileIndex<FIVE && NA == 80>()", "atomTileIndex<FIVE>()")
if mode in ("stripe", "tail"):
    src = src.replace("atomLocalRow<FIVE>", "atomLocalRow<false>")
if mode == "tail":
    # Leave up to four tiles at the end in their original order.
    old = "return s * (gridDim.x / 5) + min(s, gridDim.x % 5) + blockIdx.x / 5;"
    assert old in src
    src = src.replace(old, """if (blockIdx.x >= 5 * (gridDim.x / 5)) return blockIdx.x;
  return s * (gridDim.x / 5) + blockIdx.x / 5;""")
elif mode == "offset":
    src = src.replace("atomTileIndex<FIVE>()", "atomTileIndex<false>()")
elif mode == "aligned":
    # End each sample independently, possibly increasing the wave count.
    start = "const int a0 = atomTileIndex<FIVE>() * NA;"
    grid = "const unsigned grid = (p.A + NA - 1) / NA;"
    assert src.count(start) == src.count(grid) == 2
    src = src.replace("row < p.A", "row < rowEnd")
    src = src.replace("atomLocalRow<FIVE>(row, p.q1)",
                      "FIVE ? (int)blockIdx.y * NA + srow : atomLocalRow<false>(row, p.q1)")
    src = src.replace(start, """const int a0 = FIVE ? (int)blockIdx.x * p.q1 + (int)blockIdx.y * NA : (int)blockIdx.x * NA;
  const int rowEnd = FIVE ? (int)(blockIdx.x + 1) * p.q1 : p.A;""")
    src = src.replace(grid, "dim3 grid = FIVE ? dim3(5, (p.q1 + NA - 1) / NA) : dim3((p.A + NA - 1) / NA);")
elif mode not in ("stripe", "combined", "transposed", "bundle"):
    raise ValueError(mode)

(dst / "atomffn90t.cuh").write_text(src)
path = dst / "ln.cuh"
path.write_text(path.read_text().replace("arm ? tileMode : 0", "1"))
