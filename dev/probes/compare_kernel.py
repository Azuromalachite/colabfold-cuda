"""Check that a standalone probe reproduces a deployed kernel's machine code."""
import argparse
import hashlib
from pathlib import Path
import re
import subprocess
import tempfile


def kernel(binary, pattern, arch):
    matches = []
    with tempfile.TemporaryDirectory() as work:
        subprocess.run(["cuobjdump", "-xelf", "all", binary.resolve()], cwd=work,
                       check=True, stdout=subprocess.DEVNULL)
        for obj in Path(work).glob(f"*.{arch}.cubin"):
            # readelf warns about CUDA-specific section attributes on stderr.
            result = subprocess.run(["readelf", "-SW", obj], check=True,
                                    capture_output=True, text=True)
            for line in result.stdout.splitlines():
                section = re.search(r"\] \.text\.(\S+) +PROGBITS +\w+ +(\w+) +(\w+)", line)
                if section is None or not pattern.search(section[1]):
                    continue
                with obj.open("rb") as f:
                    f.seek(int(section[2], 16))
                    data = f.read(int(section[3], 16))
                if not data or len(data) != int(section[3], 16):
                    raise SystemExit(f"{obj}: empty or truncated kernel")
                matches.append(data)
    if len(matches) != 1:
        raise SystemExit(f"{binary}: expected one {arch} kernel matching {pattern.pattern}, found {len(matches)}")
    code = matches[0]
    print(f"{binary.name} {len(code)} bytes  {hashlib.sha256(code).hexdigest()}")
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("probe", type=Path)
    parser.add_argument("reference_pattern", type=re.compile, help="regex on the mangled kernel name")
    parser.add_argument("probe_pattern", type=re.compile)
    parser.add_argument("--arch", default="sm_90a")
    args = parser.parse_args()
    control = kernel(args.reference, args.reference_pattern, args.arch)
    if control != kernel(args.probe, args.probe_pattern, args.arch):
        raise SystemExit("kernel bytes differ")


if __name__ == "__main__":
    main()
