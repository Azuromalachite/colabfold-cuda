#!/usr/bin/env python3
"""build.sh af3 --models="<model> ...": which kernels the named models can reach, and a loud stop for each of the others.

    dev/model_build.py widths  "<models>"           the pair widths to keep, comma separated (rc 1 and a message for an unknown name)
    dev/model_build.py formkey "<models>"           cache key for filtered kshard_forms (pair widths, MSA widths, D=64, Chai-1)
    dev/model_build.py units   "<models>"           the files of af3/src to leave out, space separated
    dev/model_build.py defines "<models>"           compile-time -D flags for af3/src, space separated
    dev/model_build.py stubs  "<models>" <log> <out.cpp> <root>
                                                    from a failed link's messages (--no-demangle): a C++ file that defines each
                                                    missing function as a stop that names it. rc 1 if anything is missing that this
                                                    build did not leave out on purpose

What a model needs is read from its weights' shapes, never from a list of launches seen: the widths of its pair tracks and the
channels a head of its pair attention. A kernel is left out only by a width of 256 or more that none of the models has, or with a file
that serves only other models. Everything else stays, so a length or a flag that nobody tried still finds its kernel.
"""
import os
import re
import subprocess
import sys

# model: (pair widths >= 256, channels/head == 64 in any pair/template attention, biases in pair attn gate/output, MSA width)
MODELS = {
    'af3': ((), False, False, 64), 'openbind0': ((), False, False, 64), 'boltz2': ((), False, False, 64),
    'protenix1': ((), False, False, 64), 'openfold3': ((), False, False, 64),
    'helico': ((), False, False, 64), 'helixfold3': ((), False, True, 64),
    'rosettafold3': ((), True, True, 64),                 # (its templates: 4 heads of 64 channels)
    'chai1': ((256,), True, False, 64), 'protenix2': ((256,), False, False, 128),
    'mol1': ((320, 448), False, False, 192),              # (trunk 320, MSA stack, pair mixer and confidence 448; MSA 192)
    'opendde': ((384,), False, False, 128), 'opendde_v2': ((256, 512), False, False, 128),
    'intellifold2': ((256, 512), True, False, 256),       # (templates 256; MSA 256)
    'ofold': ((256, 512), True, True, 64),
}
WIDE = (256, 320, 384, 448, 512)
MSA_WIDE = (128, 192, 256)
TOKW8_MODELS = frozenset(('protenix2', 'mol1', 'openbind0', 'opendde'))
TRIM16_MODELS = frozenset(('rosettafold3', 'openbind0'))

UNITS = {
    'wide': ('ginw90_tu.cu ginw90_many_tu.cu tinw90_tu.cu toutw90_tu.cu goutw90_tu.cu glu90_wide.cu trioutin16_tu.cu glu256_80_tu.cu '
             'mx8wide12_tu.cu gridin_wide_ada_tu.cu trans_wide_ada_tu.cu triattn_ada_tu.cu '
             'tc5wide_tu.cu tc5gridwide_tu.cu f8wide12_sm12_tu.cu '
             'flash90_4x4_16_gated_tu.cu flash90_4x4_16_gated_exact_tu.cu '
             'flash90_4x4_8_gated_hot_tu.cu flash90_4x4_8_gated_tu.cu flash90_4x4_8_gated_e0_tu.cu '
             'flash90_d32_gated_tu.cu flash90_seer_wide_tu.cu').split(),
    'd64': ('flash90_d64_tu.cu flash90_d64_2x2_tu.cu flash90_d64v8_tu.cu flash90_seer_d64_tu.cu '
            'fg2r64_ada_tu.cu fg2r64_sm12_tu.cu fg2r64l2_tu.cu').split(),
    'glu90_wide': ['glu90_wide_tu.cu'],
    'msa64': ['msapwa90_tu.cu'],
    'bias': 'gout90_bias_tu.cu gout90_gin_bias_tu.cu'.split(),
    'tokw8': ['tokw8_tu.cu'],
    'chai1': 'chai_triout90_tu.cu chai_triout12_tu.cu'.split(),
    'opendde': 'ada384_attn_tu.cu ada384_pair_tu.cu ada384_trans_tu.cu'.split(),
    'ofold': 'ofold_flash80_tu.cu ofold_moe90_tu.cu kshard8_tu.cu kshard9_tu.cu'.split(),
}

# (launchers that a header shared with other files defines for the file)
LAUNCHERS = {
    'gout90_bias_tu.cu': 'namespace gout90 { tu_launchGoutTransBias( tu_launchGoutTransBothBias( }',
    'gout90_gin_bias_tu.cu': 'namespace gout90 { tu_launchGoutGinBias( }',
    'flash90_4x4_16_gated_tu.cu': 'namespace fl90 { run16_4x4GatedApprox( }',
    'flash90_4x4_16_gated_exact_tu.cu': 'namespace fl90 { run16_4x4GatedExact( }',
    'flash90_4x4_8_gated_tu.cu': 'namespace fl90 { run8_4x4GatedV8t( }',
    'flash90_4x4_8_gated_e0_tu.cu': 'namespace fl90 { run8_4x4GatedE0( }',
}

# The kernels whose template argument number i is the width of the pair track they read or write. A kernel missing here stays.
PAIR_ARG = {
    'triangleOutK': 0, 'triIn256K': 0, 'lnPlaneK': 0, 'widegemm80::triInBlockedGemm80K': 0, 'tri8::triInI8K': 2, 'triout80::triOutF16K80': 1,
    'msa80::opmOut80K': 1, 'to8::triOutI8K': 2, 'grid80::gridInI8RegFused80K': 0, 'lnPairRowsTransposedK': 2, 'lnNormHeadsK': 0,
    'triInGemmK': 0, 'transitionUpK': 0, 'triout80::triOutI8K80': 1, 'grid16_80::gridIn16RegFused80K': 0, 'widegemm80::transUpGemm80K': 0,
    'grid80::gridBiasI8Tail80K': 0, 'grid80::gridIn16Gemm80K': 0, 'grid16_80::gridBias16Tail80K': 0, 'opmOut90::opmOut90K': 0,
    'widegemm80::lnPlaneRectK': 0, 'lnh90::lnh90WK': 0, 'glu90::lnPairE4K': 0, 'glu90::lnPairF16K': 0, 'glu90::rowStatsFastK': 0,
    'grid16_80::packGridIn16_80K': 0, 'grid80::packRF80I8K': 0, 'triout80::packF16K': 0, 'triout80::packI8K': 0, 'gi8::packK': 0,
    'gi8::rowsI8K': 1, 'to8::packK': 0, 'tri8::packK': 0, 'ti8w::quantiseW1K': 0, 'widegemm80::lnRowsVecK': 0, 'widei8::packTransW1K': 0,
    'ti8w::transitionUpI8WK': 2, 'widei8::transUpI8K': 1, 'centerNormK': 1, 'fusedTransitionSplitK': 0,
}

# Hopper C=256 (tri90::CZ == 256) kernels with no width template parameter; kept only when 256 is in widths(names).
TRI90_256 = frozenset((
    'tri90::triIn90K', 'tri90::triIn90W8K', 'tri90::triOut90K', 'tri90::triOutG90K',
    'tri90::triOutDual90K', 'tri90::triOutDualTrans90F16K', 'tri90::transIn90K',
    'tri90::transIn90SRK', 'tri90::goutTrans256SRK', 'tri90::gin256K',
    'tri90::gin256F16K', 'tri90::gin256F16W128K',
))

# Kernels whose template argument i is the MSA channel width (128, 192, 256).
MSA_ARG = {
    'msa80::opmInWideK': 0,
}

# Float-track glu90 kernels (192 = Mol-1 MSA, 256 = wide pair/MSA, 384 = single track, always kept).
FLOAT_TRACK_ARG = {
    'glu90::floatToBf16StatsK': 0,
    'glu90::lnFloatE4K': 0,
}

# Pair/template grid attention kernels whose template argument i is head width D (64 kept only for d64 models).
D64_ARG = {
    'flashGridF32': 0,
    'flashGrid2R': 0,
    'flashGridHalf': 0,
    'flashSplitHalf': 0,
}

# Chai-1-only template kernels (trunk.dialect.chaiTokenEmbedding / trunk.dialect.recycleFromInit).
CHAI1_FUNCS = frozenset((
    'chaiRelativeEncodingK',
    'esm2::embedK', 'esm2::layerNormK', 'esm2::layerNormWideK',
    'esm2::softmaxK', 'esm2::softmaxWarpK',
))

ALL_FILTERED = frozenset(PAIR_ARG) | TRI90_256 | frozenset(MSA_ARG) | frozenset(FLOAT_TRACK_ARG) | frozenset(D64_ARG) | CHAI1_FUNCS


def parse(models):
    names = [m for m in re.split(r'[,\s]+', models.strip()) if m]
    bad = [m for m in names if m not in MODELS]
    if bad or not names:
        sys.exit(f"--models= knows {' '.join(MODELS)}, not '{' '.join(bad) or models}'")
    return names


def widths(names):
    return sorted({w for m in names for w in MODELS[m][0]})


def msa_widths(names):
    return sorted({MODELS[m][3] for m in names if MODELS[m][3] in MSA_WIDE})


def formkey(names):
    """Canonical cache key for the kshard_forms filter of this model set."""
    parts = ['_'.join(map(str, widths(names))) or '128']
    mw = msa_widths(names)
    if mw:
        parts.append('m' + '_'.join(map(str, mw)))
    if any(MODELS[m][1] for m in names):
        parts.append('d64')
    if 'chai1' in names:
        parts.append('chai1')
    return '-'.join(parts)


def units(names):
    keep = set(names)
    if widths(names):
        keep.add('wide')
    if widths(names) or msa_widths(names):
        keep.add('glu90_wide')
    if any(MODELS[m][3] == 64 for m in names):
        keep.add('msa64')
    if any(MODELS[m][1] for m in names):
        keep.add('d64')
    if any(MODELS[m][2] for m in names):
        keep.add('bias')
    if any(m in TOKW8_MODELS for m in names):
        keep.add('tokw8')
    return [u for k, us in UNITS.items() if k not in keep for u in us]


def defines(names):
    out = []
    if not any(m in TRIM16_MODELS for m in names):
        out.append('-DLF_BUILD_NO_TRIM16=1')
    return out


_FORM = re.compile(r'template __global__ void ([\w:]+)<([^()]*)>\(')


def keep_form(line, kept, names=None):
    """False for an explicit instantiation no model of the build can reach."""
    m = _FORM.match(line.lstrip())
    if not m:
        return True
    fn = m[1]
    args = [a.strip() for a in m[2].split(',')]
    if fn in PAIR_ARG:
        i = PAIR_ARG[fn]
        return i >= len(args) or not args[i].isdigit() or int(args[i]) not in WIDE or int(args[i]) in kept
    if fn in TRI90_256:
        return 256 in kept
    if names is None:
        return True
    if fn in MSA_ARG:
        i = MSA_ARG[fn]
        return i >= len(args) or not args[i].isdigit() or int(args[i]) not in MSA_WIDE or int(args[i]) in msa_widths(names)
    if fn in FLOAT_TRACK_ARG:
        i = FLOAT_TRACK_ARG[fn]
        if i >= len(args) or not args[i].isdigit():
            return True
        c = int(args[i])
        if c == 192:
            return 192 in msa_widths(names)
        if c == 256:
            return 256 in kept or 256 in msa_widths(names)
        return True
    if fn in D64_ARG:
        i = D64_ARG[fn]
        return i >= len(args) or args[i] != '64' or any(MODELS[n][1] for n in names)
    if fn in CHAI1_FUNCS:
        return 'chai1' in names
    return True


def filter_forms(text, kept, names=None):
    return ''.join(l for l in text.splitlines(True) if keep_form(l, kept, names))


def _omitted_texts(names, root):
    """Each file this build leaves out, with the headers of its own that it includes: where a missing launcher has to be defined."""
    src = os.path.join(root, 'af3', 'src')
    texts = []
    for u in units(names):
        p = os.path.join(src, u)
        if not os.path.exists(p):
            continue
        with open(p, errors='replace') as f:
            t = f.read()
        text = [t, LAUNCHERS.get(u, '')]
        stem = re.sub(r'(_many|_wide)?(_tu)?\.cu$', '', u)
        for h in re.findall(r'^\s*#\s*include\s+"([^"]+)"', t, re.M):
            q = os.path.join(src, h)
            if os.path.basename(h).startswith(stem) and os.path.exists(q):
                with open(q, errors='replace') as f:
                    text.append(f.read())
        texts.append('\n'.join(text))
    return texts


def expected(plain, names, omitted):
    """True for a kernel of a width this build has not, or a function of a file it leaves out, by its namespace and name."""
    head = re.sub(r'^void ', '', plain)
    m = re.match(r'([\w:]+)<([^()]*)>\(', head)
    if head.startswith('ofo::'):                          # (kshard8 and kshard9 hold OFold's kernels and no others)
        return 'ofold' not in names
    if m and m[1] in ALL_FILTERED:
        return not keep_form(f'template __global__ void {head}', widths(names), names)
    path = re.sub(r'<.*', '', head.split('(')[0]).split('::')
    if not all(re.fullmatch(r'\w+', x) for x in path):
        return False
    return any(re.search(r'\b%s\s*\(' % path[-1], t) and all(re.search(r'\bnamespace\s+(\w+::)*%s\b' % n, t) for n in path[:-1])
               for t in omitted)


def stubs(names, log, out, root):
    with open(log, errors='replace') as f:
        text = f.read()
    syms = sorted(set(re.findall(r'undefined (?:reference to|symbol:?) [`\']?(_Z[\w.$]+)', text)))
    other = sorted(set(re.findall(r'undefined (?:reference to|symbol:?) [`\']?(?!_Z)([\w.$@]+)', text)))
    plain = subprocess.run(['c++filt'], input='\n'.join(syms), capture_output=True, text=True, check=True).stdout.splitlines() if syms else []
    omitted = _omitted_texts(names, root)
    data = [p for p in plain if '(' not in p or not expected(p, names, omitted)]      # (a variable cannot be replaced by a stop)
    if data and not other:      # (for build.sh, which then compiles the parts that hold them in full)
        with open(out + '.missing', 'w') as f:
            f.writelines(f"undefined reference to `{p}'\n" for p in data)
    if not syms or other or data:
        print('the link failed for another reason' if not syms and not other else 'missing, and not left out on purpose: ' + ', '.join((other + data)[:5]), file=sys.stderr)
        return 1
    only = ' '.join(names)
    with open(out, 'w') as f:
        f.write('// Written by dev/model_build.py: what this cf-af3 was built without.\n#include <cstdio>\n#include <unistd.h>\n'
                '[[noreturn]] static void without(const char* what) {\n'
                f'  fprintf(stderr, "cf-af3 was built with --models=\\"{only}\\" and has no %s. Build it without --models, or name this model too\\n", what);\n'
                '  fflush(stderr); _exit(1);\n}\n')
        for i, (s, p) in enumerate(zip(syms, plain)):
            name = re.sub(r'\(.*', '', p).replace('\\', '').replace('"', '')
            f.write(f'extern "C" void lfWithout{i}() __asm__("{s}");\nvoid lfWithout{i}() {{ without("{name}"); }}\n')
    print(f'{len(syms)} kernels and launchers left out')
    return 0


if __name__ == '__main__':
    what, names = sys.argv[1], parse(sys.argv[2])
    if what == 'widths':
        print(','.join(map(str, widths(names))))
    elif what == 'formkey':
        print(formkey(names))
    elif what == 'units':
        print(' '.join(units(names)))
    elif what == 'defines':
        print(' '.join(defines(names)))
    elif what == 'stubs':
        sys.exit(stubs(names, *sys.argv[3:6]))
    else:
        sys.exit(__doc__)
