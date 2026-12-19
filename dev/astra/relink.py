"""Replace individual attention specializations in a primed AF3 split build."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from pathlib import Path
import re
import subprocess as sp
import time

from . import split_build as sb


def symbols(obj, option):
    lines = sp.check_output(['nm', option, obj], text=True).splitlines()
    return {line.split()[-1] for line in lines if line.strip()}


def isolate(original, edited, signature, tag):
    """Allow one body edit. All other instantiations stay in the original shard."""
    match = re.fullmatch(r'void (fl90|tk90)::(\w+)<.+>\((\w+::\w+Params|\w+::Params)\)', signature)
    if not match:
        raise ValueError(f'Unsupported attention signature {signature}')
    name = match[2]
    inst = 'template __global__ ' + signature.replace('>(', '>(const __grid_constant__ ') + ';'
    if original.splitlines().count(inst) != 1:
        raise ValueError('Choose the shard containing exactly the selected instantiation')
    definition = re.compile(r'^__global__ void [^{]*?\b' + name + r'\([^{}]*?\)\s*\{', re.M)
    starts = list(definition.finditer(original))
    if len(starts) != 1:
        raise ValueError(f'Expected one definition for {name}')
    start = starts[0].end()
    # Split headers follow the same column-zero closing-brace convention as declarations().
    if (edited[:start] != original[:start] or
            edited[edited.index('\n}', start):] != original[original.index('\n}', start):]):
        raise ValueError(f'Only the body of {name} may change')
    src = edited[:edited.index('template __global__ void ')] + inst + '\n'
    alias = tag + '_' + name
    src = re.sub(r'\b' + name + r'\b', alias, src)
    return src, name, alias


def build(cache, dest, targets):
    before = time.monotonic()
    host = cache / 'attention.o'
    undefined = symbols(host, '-u')
    if len({s for s, _ in targets}) != len(targets):
        raise ValueError('Duplicate target')
    dest.mkdir(parents=True, exist_ok=False)

    def compile_target(item):
        i, (old, path) = item
        shard = Path(path)
        if old not in undefined or not re.fullmatch(r'(flash90|tok90)-\d+\.cu', shard.name):
            raise ValueError('Expected an undefined attention.o symbol and a matching copied shard')
        signature = sp.check_output(['c++filt', old], text=True).strip()
        src, name, alias = isolate((cache / shard.name).read_text(), shard.read_text(),
                                   signature, f'astra{time.time_ns()}_{i}')
        source = dest / f'edit{i}.cu'
        source.write_text(src)
        obj = source.with_suffix('.o')
        sp.run([*sb.CUDA, '--split-compile', '2', '-c', source, '-o', obj], check=True)
        new = old.replace(str(len(name)) + name, str(len(alias)) + alias, 1)
        if new == old or new not in symbols(obj, '--defined-only'):
            raise RuntimeError(f'Could not verify replacement for {signature}')
        return old, new, obj

    with ThreadPoolExecutor(max_workers=min(8, len(targets))) as pool:
        edits = list(pool.map(compile_target, enumerate(targets)))
    changes = {a: b for a, b, _ in edits}
    mapping = dest / 'names.txt'
    mapping.write_text(''.join(f'{a} {b}\n' for a, b in changes.items()))
    patched = dest / host.name
    sp.run(['objcopy', f'--redefine-syms={mapping}', host, patched], check=True)
    if symbols(patched, '-u') != {changes.get(s, s) for s in undefined}:
        raise RuntimeError('Unexpected host reference changes')
    # The cache is dedicated to split_build. Never write temporary objects into it.
    objects = sorted(o for o in cache.glob('*.o') if o != host)
    tmp = dest / 'cf-af3.building'
    sp.run(['nvcc', '-arch=sm_90a', patched, *objects, *(o for _, _, o in edits),
            '-Xlinker', '--emit-relocs', '-lcublas', '-lcublasLt', '-ldl', '-o', tmp], check=True)
    relocs = sp.check_output(['readelf', '-rW', tmp], text=True)
    for new in changes.values():
        if not re.search(r'R_X86_64_PLT32\s+\w+\s+' + re.escape(new) + r'\s', relocs):
            raise RuntimeError(f'No x86-64 launch relocation to {new}')
    tmp.replace(dest / 'cf-af3')
    print(f'{len(edits)} specializations linked and checked in {time.monotonic()-before:.2f}s')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--dest', type=Path, required=True, help='fresh output directory')
    parser.add_argument('--edit', nargs=2, action='append', required=True, metavar=('MANGLED', 'SHARD'))
    args = parser.parse_args()
    cache, dest = args.cache.resolve(), args.dest.resolve()
    if cache == dest or cache in dest.parents or not (cache / 'cf-af3').is_file():
        parser.error('Use a primed cache and an independent output directory')
    with (cache / '.astra-split').open('r') as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        build(cache, dest, args.edit)


if __name__ == '__main__':
    main()
