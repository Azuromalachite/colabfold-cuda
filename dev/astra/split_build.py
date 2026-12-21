#!/usr/bin/env python3
"""Build a complete sm_90a AF3 development binary with cached CUDA objects."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess as sp
import time

ROOT = Path(__file__).resolve().parents[2]
CONTRACTIONS = ('tc272', 'tc528', 'tc272bf')
HOT = {'flash90': 1, 'tok90': 1, 'glu90': 7, 'goutring90': 4, **dict.fromkeys(CONTRACTIONS, 1)}
CUDA = ['nvcc', '-O1', '-std=c++17', '-arch=sm_90a', '--default-stream', 'per-thread',
        '--use_fast_math', '--static-global-template-stub=false']
HOST = ['g++', '-std=c++17', '-O2', '-ffp-contract=off', '-pthread']


def declarations(source, count):
    # Retain argument types and launch bounds for the host caller.
    # Require the existing file convention of a closing brace at column zero.
    text, found = re.subn(r'^(__global__ void [^{]+?)\s*\{.*?^\}', r'\1;', source,
                          flags=re.S | re.M)
    if found != count or source.count('__global__ void ') != count:
        raise ValueError('Kernel layout changed. Check the split before rebuilding.')
    return text


NESTED = {'flash90': {'flashpair90': 1, 'flashquad90': 1, 'flashpv90': 2, 'flashtemplate90': 1}, 'tok90': {'tokshort90': 1, 'tok90six': 5}}
OVERLAYS = set(HOT).union(*NESTED.values())


def driver_header(name, text, state=''):
    """Leave only the shared state and callable interface in the driver."""
    if name in CONTRACTIONS:
        # Keep the actual shape and eligibility checks with pairtrack.
        prefix = text[:text.index('#if defined(__CUDA_ARCH_FEAT_SM90_ALL)')]
        if name == 'tc272':
            prefix += section(text, 'template <int N = 272, bool BF = false> inline bool enabled()', '\n}') + '\n}\n'
        start = text.rindex('template <', 0, text.index('inline void contract('))
        signature = section(text[start:], 'template <', '{').rstrip().replace('inline void', 'void')
        return prefix + signature + ';\n}\n'
    if name == 'goutring90':
        # The three weight packers still live with the launcher.
        start = text.index('template <bool E8, bool EDGE, bool CHECK')
        return (text[:text.index('#if LF_GIN90')] +
                text[text.index('__global__ void packF16RingFoldK'):start] +
                declarations(text[start:], 1))
    if name == 'glu90':
        return declarations(text, HOT[name])

    def prototype(start):
        return section(text, start, '{').rstrip().replace('inline void run(', 'void run(') + ';\n'

    if name == 'flash90':
        return (text[:text.index('struct Params {')] + state +
                section(text, 'inline bool use(', '\n') + '\n' +
                prototype('template <class OT, int D = 32>\nvoid run(') +
                prototype('template <int D>\nvoid runGated8(') + '}\n')
    return ('#pragma once\nnamespace tk90 {\n' +
            section(text, 'inline LF_TLS float TOK90_E8', '#if LF_FL90') + state +
            prototype('template <bool QKV = false>\ninline void run(') +
            text[text.index('inline bool use('):])


def prepare(work, overlay=None):
    src = work / 'af3/src'
    src.mkdir(parents=True, exist_ok=True)
    for name in ('ef2/src', 'plm', 'af2/src'):
        dest = work / name
        shutil.copytree(ROOT / name, dest, dirs_exist_ok=True)
        for p in dest.iterdir():
            if p.is_file() and not (ROOT / name / p.name).is_file():
                p.unlink()
    link = work / 'cpp'
    if not link.exists():
        link.symlink_to(ROOT / 'cpp')
    if link.resolve() != (ROOT / 'cpp').resolve():
        raise ValueError('Use a separate cache per checkout')
    overrides = {}
    if overlay is not None:
        overrides = {p.stem: p for p in overlay.glob('*.cuh')}
        if not overrides or overrides.keys() - OVERLAYS:
            raise ValueError('Allowed .cuh overlays: ' + ', '.join(sorted(OVERLAYS)))
    files = {name: overrides.get(name, ROOT / 'af3/src' / (name + '.cuh')).read_text()
             for group in NESTED.values() for name in group}
    for p in (ROOT / 'af3/src').iterdir():
        if p.is_file():
            if p.stem in HOT and p.suffix == '.cuh':
                files[p.stem] = overrides.get(p.stem, p).read_text()
                state = ''.join(line + '\n' for child in NESTED.get(p.stem, ())
                                for line in files[child].splitlines() if line.startswith('inline LF_TLS '))
                (src / p.name).write_text(driver_header(p.stem, files[p.stem], state))
            else:
                shutil.copyfile(p, src / p.name)
    for p in src.iterdir():
        if not (ROOT / 'af3/src' / p.name).is_file():
            p.unlink()
    for name in ('flash', 'diffpdl', 'common', 'flash_tc5', 'trans90', 'gout90', 'gin90'):
        files[name] = (src / (name + '.cuh')).read_text()
    return files


def output(cmd, cwd):
    return sp.check_output(cmd, cwd=cwd, text=True)


def fingerprint(flags, paths):
    digest = hashlib.sha256(repr(flags).encode())
    for path in paths:
        digest.update(str(path).encode() + b'\0' + hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def compile_one(work, name, source, flags, version, generated=False):
    obj = work / (name + '.o')
    stamp = obj.with_suffix('.sha256')
    deps = [source]
    if not generated:
        make = output([*flags, '-MM', '-MT', 'obj', source], work)
        deps = [work / p for p in shlex.split(make.replace('\\\n', ' ').split(':', 1)[1])]
    key = fingerprint((flags, version), deps)
    if obj.exists() and stamp.exists() and stamp.read_text() == key:
        return obj
    start = time.monotonic()
    log = obj.with_suffix('.log')
    tmp = obj.with_suffix('.building')
    with log.open('w') as stream:
        r = sp.run([*flags, '-c', source, '-o', tmp], cwd=work, stdout=stream, stderr=sp.STDOUT)
    if r.returncode:
        raise RuntimeError(f'{name} failed, see {log}\n{log.read_text()[-1200:]}')
    # An interruption after replacement must never leave the old key valid.
    stamp.unlink(missing_ok=True)
    tmp.replace(obj)
    stamp.write_text(key)
    print(f'{name} built in {time.monotonic()-start:.2f}s', flush=True)
    return obj


def base(work, version, pool):
    flags = [*CUDA, '--split-compile', '0', '--threads', '2']
    include = Path(shutil.which('nvcc')).resolve().parents[1] / 'extras/CUPTI/include'
    if (include / 'cupti.h').exists():
        flags.append('-I' + str(include))
    return [
        pool.submit(compile_one, work, 'af3', work / 'af3/src/af3.cu', flags, version),
        pool.submit(compile_one, work, 'fp8pair', work / 'af3/src/fp8pair.cu', flags, version),
        pool.submit(compile_one, work, 'standalone', ROOT / 'cpp/featurise/standalone.cpp', HOST, version),
    ]


def section(text, start, end):
    i = text.index(start)
    return text[i:text.index(end, i)]


def flash_helpers(flash):
    prefix = section(flash, 'constexpr float LOG2E', ';') + ';\n'
    prefix += section(flash, '__device__ __forceinline__ __half2 asH2', '// every one of these')
    prefix += section(flash, '__device__ __forceinline__ uint32_t ex2h2', '\n}') + '\n}\n'
    return prefix


def device_sources(files):
    common = """#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda.h>
#include <cstdint>
#include <type_traits>
#define LF_TLS
"""
    # Same shared device helpers as the isolated probes, including the PDL dependency.
    prefix = common + flash_helpers(files['flash'])
    grid = section(files['flash90'], 'namespace fl90 {', 'constexpr int mixedCapacity')
    token = grid[:grid.index('template <int R, int NST, class OT')] + '\n}\n'
    token += '#define LF_AF3_RING\n#define LF_AF3_DIFF_PDL\n' + section(files['diffpdl'], 'namespace diffpdl {', '\n}') + '\n}\n}\n'
    # The six-group token kernel uses the same shared-memory QK
    # instructions as the pair kernels, including partial key tiles.
    for header, functions in [('flashpair90', ('mmaS_SS', 'mmaSHalf_SS')),
                              ('flashquad90', ('mmaS8_SS', 'mmaS8_48_SS', 'mmaS8Half_SS', 'mmaS8Tail_SS')),
                              ('flashpv90', ('mmaSTail_SS', 'mmaS48_SS'))]:
        for function in functions:
            token += '#if LF_FL90\nnamespace fl90 {\n'
            token += section(files[header], 'FL90_DEVI void ' + function + '(', '\n}') + '\n}\n}\n#endif\n'
    tok = files['tok90']
    token += tok[tok.index('namespace tk90 {'):tok.index('\n}', tok.index('__global__ void')) + 2]
    # Nested kernels use the same Params and device helpers as their parent.
    # Keep launchers in attention.cu and instantiate only referenced kernels here.
    for child in NESTED['flash90']:
        text = files[child]
        grid += text[:text.rindex('template <', 0, text.index('inline void launch'))]
    short = files['tokshort90']
    token += '\n' + short[:short.index('inline void runR4OneWave(')]
    six = files['tok90six']
    token += '\n' + six[:six.index('inline Params fiveParams(')]
    glu = section(files['glu90'], 'namespace glu90 {', 'inline bool use(')
    glu += section(files['glu90'], 'constexpr int F8_KC', 'inline bool use8(')
    ring = files['goutring90']
    column = common + section(files['trans90'], '#include <cuda.h>', '__global__ void __launch_bounds__(NTHR64,')
    column += '}\n#define LF_GIN90 LF_TR90\n'
    # The column down-projection imports tr90::mma128e8 from gin90.
    column += section(files['gin90'], 'namespace tr90 {', '\n#endif') + '\n'
    column += 'namespace gout90 {\nconstexpr int C = 128;\n'
    column += section(files['gout90'], 'struct LayT {', 'template <bool RELU, int PACK')
    column += 'namespace ring {\n' + section(ring, 'struct Params :', '__global__ void packF16RingFoldK')
    column += section(ring, 'constexpr float HiddenScale', '__global__ void scalesK')
    column += section(ring, 'template <bool E8, bool EDGE, bool CHECK', 'inline unsigned long long* counter')
    return {'flash90': prefix + grid, 'tok90': prefix + token, 'glu90': common + glu, 'goutring90': column + '}\n'}


def launcher_prefix(files):
    common = section(files['common'], '#include <cublas_v2.h>', 'inline FILE* openOut(')
    encoder = section(files['flash_tc5'], 'inline LF_TLS bool hardwareExp', ';') + ';\n'
    encoder += section(files['flash_tc5'], 'using EncodeFn =', 'constexpr int TC_GROUP')
    return common + '\n#include <array>\n#include <cuda_fp8.h>\nnamespace tc5a {\n' + encoder + '}\n'


def contraction_source(files, symbols):
    """Compile resident contractions with their launchers and shared device helpers."""
    source = launcher_prefix(files) + '#include <unistd.h>\n'
    source += section(files['common'], 'inline size_t smemLimit()', '#define smemAttr(')
    for name in CONTRACTIONS:
        text = files[name]
        matches = sorted(set(re.findall(r' U void (' + name + r'::contract<.*>\(.*\))$', symbols, re.M)))
        if not matches:
            raise RuntimeError(f'Missing {name} entry points in driver')
        # The driver owns the GPU eligibility check. It depends on tri90.
        if name == 'tc272':
            start = text.index('template <int N = 272, bool BF = false> inline bool enabled()')
            text = text[:start] + text[text.index('\n}', start) + 2:]
        source += text[text.index('namespace ' + name + ' {'):] + '\n'
        source += ''.join('template void ' + sig + ';\n' for sig in matches)
    return source


def launch_source(files, symbols):
    """Compile the real grid and token host dispatch outside the large driver."""
    matches = sorted(set(re.findall(r' U void ((?:fl90|tk90)::run(?:Gated8)?<.*>\(.*\))$',
                                    symbols, re.M)))
    if not all(any(sig.startswith(ns) for sig in matches) for ns in ('fl90::', 'tk90::')):
        raise RuntimeError('Missing attention entry points in driver')
    # Share inline STREAM, lfExit and PDL state with the driver. Pull in the
    # encoder and host helpers without compiling the unrelated tc5 kernels.
    prefix = launcher_prefix(files) + '#define LF_AF3_RING\n' + files['diffpdl']
    prefix += flash_helpers(files['flash'])
    # Keep use() in the driver with the device selection code.
    grid = declarations(files['flash90'], 1)
    grid = grid[grid.index('namespace fl90 {'):]
    dispatch = grid.index('template <int R, int NST, class OT, int D, bool QQ, bool GATED>')
    grid = grid[:grid.index('inline bool use(')] + grid[dispatch:]
    token = declarations(files['tok90'], 1)
    token = section(token, 'namespace tk90 {', 'inline bool use(') + '}\n'
    token = token.replace('inline void run(', 'void run(')
    attention = grid + token
    for group in NESTED.values():
        for child, count in group.items():
            include = f'#include "{child}.cuh"'
            if attention.count(include) != 1:
                raise ValueError(f'Expected one {include} in attention dispatch')
            attention = attention.replace(include, declarations(files[child], count))
    return (prefix + attention +
            ''.join('template void ' + sig + ';\n' for sig in matches))


def units(work, files, core, dispatch):
    # Instantiate exactly what the real host caller references. Missing definitions
    # fail at link time. Never use empty kernels or a hand-picked shape list.
    symbols = output(['nm', '-C', '-u', core, dispatch], work)
    specs = {'flash90': ('fl90::(?:flash90K|streamRows16_D16_4x2K|streamRows16_4x2K|streamRows16_4x4K|streamRows8_4x4K|queryQuadK)', 14),
             'tok90': ('tk90::(?:tok90K|tok90R4OneWaveK|tok90_6wgK|tok90FiveK|tok90_5s2qK|tok90_5s3q_pv8tK)', 7),
             'goutring90': ('gout90::ring::goutTrans90K', 1),
             'glu90': ('glu90::(?:lnPairE4K|glu90Fp8K)', 1)}
    for family, body in device_sources(files).items():
        pattern, shards = specs[family]
        matches = sorted(set(re.findall(r' U void (' + pattern + r'<.*>\(.*\))$', symbols, re.M)))
        if not matches:
            raise RuntimeError(f'No references found for {family}')
        inst = []
        for signature in matches:
            if '::Params' in signature or '::ShortParams' in signature or '::SixParams' in signature or '::VtParams' in signature:
                signature = signature.replace('>(', '>(const __grid_constant__ ')
            inst.append('template __global__ void ' + signature + ';\n')
        for i in range(min(shards, len(inst))):
            source = work / f'{family}-{i}.cu'
            # The short VT kernel is a non-template definition. Emit it once.
            extra = ''
            if family == 'tok90' and i == 0:
                extra = section(files['tok90six'], 'struct LayShortVt {', 'inline void runVT(')
            source.write_text(body + '\n' + extra + '}\n' + ''.join(inst[i::shards]))
            yield source


def build(work, jobs, overlay=None):
    start = time.monotonic()
    files = prepare(work, overlay)
    version = [output([tool, '--version'], work) for tool in ('nvcc', 'g++')]
    with ThreadPoolExecutor(jobs) as pool:
        base_jobs = base(work, version, pool)
        core = base_jobs[0].result()
        flags = [*CUDA, '--split-compile', '2']
        source = work / 'attention.cu'
        symbols = output(['nm', '-C', '-u', core], work)
        tc = work / 'contractions.cu'
        tc.write_text(contraction_source(files, symbols))
        base_jobs.append(pool.submit(compile_one, work, 'contractions', tc, flags, version, True))
        source.write_text(launch_source(files, symbols))
        dispatch = compile_one(work, 'attention', source, flags, version, True)
        hot = [pool.submit(compile_one, work, p.stem, p, flags, version, True)
               for p in units(work, files, core, dispatch)]
        objects = [dispatch] + [task.result() for task in base_jobs + hot]
    binary = work / 'cf-af3'
    tmp = work / 'cf-af3.building'
    sp.run(['nvcc', '-arch=sm_90a', *objects, '-lcublas', '-lcublasLt', '-ldl', '-o', tmp],
           cwd=work, check=True)
    tmp.replace(binary)
    print(f'{binary} linked in {time.monotonic()-start:.2f}s including compilation')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True, help='dedicated scratch directory')
    parser.add_argument('--jobs', type=int, default=min(21, len(os.sched_getaffinity(0))))
    parser.add_argument('--overlay', type=Path, help='directory of replacement hot headers')
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    work = args.cache.resolve()
    if work == ROOT or ROOT in work.parents or work in ROOT.parents:
        parser.error('Choose a cache outside the checkout')
    work.mkdir(parents=True, exist_ok=True)
    marker = work / '.astra-split'
    if not marker.exists() and any(work.iterdir()):
        parser.error('Use an empty directory on first build')
    with marker.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        build(work, args.jobs, args.overlay)


if __name__ == '__main__':
    main()
