"""Generate the FP16 accumulation experiment beside a temporary copy of dgemm90.

Run python3 dev/probes/dgemm90_acc.py /tmp/dg-acc to build the probe.
The normal dgemm90 probe and the model keep FP32 accumulation.
"""
import argparse
from pathlib import Path
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]


def atom(match):
    width = int(match[1])
    count = width // 4
    outputs = ','.join(f'%{i}' for i in range(count))
    registers = ','.join(f'"+r"(d[{i}])' for i in range(count))
    return f'''template <int SD> __device__ __forceinline__ void wgmma_f16_n{width}(
    uint32_t (&d)[{count}], uint64_t da, uint64_t db) {{
  asm volatile("wgmma.mma_async.sync.aligned.m64n{width}k16.f16.f16.f16 "
               "{{{outputs}}}, %{count}, %{count+1}, %{count+2}, 1, 1, 0, 0;\\n"
               : {registers} : "l"(da), "l"(db), "n"(SD));
}}'''


def variant(header):
    source = header.read_text().replace('dgemm90', 'hgemm90')
    source, atoms = re.subn(
        r'template <int SD> __device__ __forceinline__ void wgmma_f16_n(\d+)\(.*?\n}',
        atom, source, flags=re.S)
    source = source.replace('stepF16(float (&acc)[BM / 2]', 'stepF16(uint32_t (&acc)[BM / 4]')
    start = source.index('void f16CtPhase')
    # Leave unrelated FP8 and hybrid stores outside the transformation.
    end = source.index('\n}', start)
    phase = source[start:end].replace('float acc[BM / 2];', 'uint32_t acc[BM / 4];')
    # WGMMA already packed the two half outputs of each register.
    # Preserve the store order, including the eight-row remainder.
    for index in ('g0', '(g0 + 1)'):
        for first in (0, 2):
            lo = f'4 * {index}' + (' + 2' if first else '')
            hi = f'4 * {index} + {first+1}'
            phase = phase.replace(f'pack_h2(acc[{lo}], acc[{hi}])', f'acc[2 * {index} + {first//2}]')
    if atoms != 12 or 'pack_h2(acc[' in phase:
        raise ValueError('Check the WGMMA and store layouts in denoisegemm90.cuh')
    return source[:start] + phase + source[end:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        header = Path(work) / 'half.cuh'
        header.write_text(variant(ROOT / 'af3/src/denoisegemm90.cuh'))
        subprocess.run(['nvcc', '-arch=sm_90a', '-O2', '--use_fast_math', '-std=c++17',
                        '-Xptxas=-v', '-DPROBE_HALF_ACC', '-I', work,
                        str(ROOT / 'dev/probes/dgemm90.cu'), '-lcuda', '-lcublas', '-ldl',
                        '-o', str(args.output)], check=True)


if __name__ == '__main__':
    main()
