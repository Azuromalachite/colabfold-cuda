"""Generate temporary headers for ATOM_SPLIT=112 bash dev/probes/atom_tiles.sh."""
from pathlib import Path
import sys

dst = Path(sys.argv[1])
width = int(sys.argv[2])
if width not in (80, 96, 112, 128):
    raise SystemExit("ATOM_SPLIT must be 80, 96, 112 or 128")
s = Path("af3/src/atomffn90t.cuh").read_text()
if width > 96:
    # Each lane owns half as many FP32 registers as the number of columns.
    r = width // 2
    registers = ",".join(f"%{i}" for i in range(r))
    operands = ",".join(f'"+f"(d[{i}])' for i in range(r))
    start = s.index("template <int SD>")
    extra = f'''template <int SD>
AFT_DEVI void mmaSST(float (&d)[{r}], uint64_t da, uint64_t db) {{
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n{width}k16.f32.f16.f16 "
    "{{{registers}}}, %{r}, %{r+1}, %{r+2}, 1, 1, 0, 0;"
    : {operands}
    : "l"(da), "l"(db), "n"(SD));
}}
'''
    s = s[:start] + extra + s[start:]

start = s.index("atomQkv90LnTK(")
end = s.index("  float acc0[NA / 2]", start)
tail = s.index("#else", end)
prologue = s[start:end].replace("NA == 80 || NA == 96", "NA <= 128").replace(", OST = 272", "")
s = s[:start] + prologue + Path(__file__).with_suffix(".cuh").read_text() + s[tail:]
s = s.replace("4 * NA * 272 <= 4 * WUP_B", "NA * 256 <= WUP_B")
(dst / "atomffn90t.cuh").write_text(s)
p = dst / "ln.cuh"
s = p.read_text()
start = s.index("  const int tile = atomTile(A, tOn);")
end = s.index("  if (preNormed) atomQkv90LnK<", start)
p.write_text(s[:start] + f"  if (tOn) return launchQkvT<{width}>(p, preNormed);\n" + s[end:])
