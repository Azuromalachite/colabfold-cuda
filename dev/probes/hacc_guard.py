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
        "uint32_t bad = 0u;": "uint32_t bad = 0u; [[maybe_unused]] uint32_t m[32];",
        "bad |= dgExpCarry2(w0)": """if constexpr (Tree) {
                  m[4*gg] = w0; m[4*gg+1] = w1; m[4*gg+2] = w2; m[4*gg+3] = w3;
                } else bad |= dgExpCarry2(w0)""",
        "if (row < p.liveM) dgMarkOvf(bad);": """if constexpr (Tree) bad = dgExpCarry2(reduceRow(m));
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
    parser.add_argument("--chains", type=int, choices=[0, 2, 3], default=0,
                        help="positive maximum chains, or 0 for the XOR-sign tree")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "kernel.cuh").write_text(header())
        subprocess.run(["nvcc", "-arch=sm_90a", "-std=c++17", "--default-stream", "per-thread",
                        "--use_fast_math", "-O2", "-Xptxas=-v", "-I", tmp, f"-DCHAINS={args.chains}",
                        str(Path(__file__).with_suffix(".cu")), "-o", str(args.output), "-lcuda"], check=True)


if __name__ == "__main__":
    main()
