"""Build the paired overflow-check probe from WARP's pinned projection kernel."""
import argparse
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
REVISION = "e90c752cea770e7477b3138a2248252cbecf525d"


def header():
    source = subprocess.check_output(
        ["git", "show", f"{REVISION}:af3/src/denoisegemm90.cuh"], cwd=ROOT, text=True)
    # Pinned source. Keep device helpers, tensor map creation and just the
    # 192 x 256 persistent kernel. No model or parameter files are needed.
    lines = source.splitlines(keepends=True)
    helpers = "".join(lines[14:804] + lines[1806:1818])
    helpers = helpers.replace("tc5a::encoder()", "cuTensorMapEncodeTiled").replace("lfExit(1)", "exit(1)")
    kernel = "".join(lines[2827:3093])
    edits = {
        "bool HACC = false>": "bool HACC = false, bool Tree = false>",
        "uint32_t bad = 0u;": "uint32_t bad = 0u; [[maybe_unused]] uint32_t m[8];",
        "bad |= dgExpCarry2(w0)": """if constexpr (Tree) m[gg] = mag(mag(w0, w1), mag(w2, w3));
                else bad |= dgExpCarry2(w0)""",
        "if (row < p.liveM) dgMarkOvf(bad);": """if constexpr (Tree) {
                uint32_t lo = mag(mag(m[0], m[1]), mag(m[2], m[3]));
                uint32_t hi = mag(mag(m[4], m[5]), mag(m[6], m[7]));
                bad = dgExpCarry2(mag(lo, hi));
              }
              if (row < p.liveM) dgMarkOvf(bad);""",
    }
    for old, new in edits.items():
        if kernel.count(old) != 1:
            raise ValueError(f"Unexpected kernel at {REVISION} near {old}")
        kernel = kernel.replace(old, new)
    return helpers + kernel + "\n} // namespace dgemm90\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "kernel.cuh").write_text(header())
        subprocess.run(["nvcc", "-arch=sm_90a", "-std=c++17", "--default-stream", "per-thread",
                        "--use_fast_math", "-O2", "-Xptxas=-v", "-I", tmp,
                        str(Path(__file__).with_suffix(".cu")), "-o", str(args.output), "-lcuda"], check=True)


if __name__ == "__main__":
    main()
