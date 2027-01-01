#!/usr/bin/env python3
"""build.sh af3 --models="<model> ...": which kernels the named models can reach, and a loud stop for each of the others.

    dev/model_build.py widths "<models>"            the pair widths to keep, comma separated (rc 1 and a message for an unknown name)
    dev/model_build.py units  "<models>"            the files of af3/src to leave out, space separated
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

# model: (pair widths of 256 and more, channels a head of 64 in any pair attention, biases in the pair attention's gate and output)
MODELS = {
    'af3': ((), False, False), 'openbind0': ((), False, False), 'boltz2': ((), False, False), 'protenix1': ((), False, False), 'openfold3': ((), False, False),
    'helico': ((), False, False), 'helixfold3': ((), False, True),
    'rosettafold3': ((), True, True),                     # (its templates: 4 heads of 64 channels)
    'chai1': ((256,), True, False), 'protenix2': ((256,), False, False),
    'mol1': ((320, 448), False, False),                   # (trunk 320, MSA stack, pair mixer and confidence 448)
    'opendde': ((384,), False, False), 'opendde_v2': ((256, 512), False, False),
    'intellifold2': ((256, 512), True, False),            # (templates 256)
    'ofold': ((256, 512), True, True),
}
WIDE = (256, 320, 384, 448, 512)

UNITS = {
    'wide': ('ginw90_tu.cu ginw90_many_tu.cu tinw90_tu.cu toutw90_tu.cu goutw90_tu.cu glu90_wide.cu trioutin16_tu.cu glu256_80_tu.cu '
             'mx8wide12_tu.cu gridin_wide_ada_tu.cu trans_wide_ada_tu.cu tc5wide_tu.cu tc5gridwide_tu.cu f8wide12_sm12_tu.cu '
             'flash90_4x4_16_gated_tu.cu flash90_4x4_16_gated_exact_tu.cu '
             'flash90_4x4_8_gated_hot_tu.cu flash90_4x4_8_gated_tu.cu flash90_4x4_8_gated_e0_tu.cu').split(),
    'd64': 'flash90_d64_2x2_tu.cu flash90_d64v8_tu.cu'.split(),
    'bias': 'gout90_bias_tu.cu gout90_gin_bias_tu.cu'.split(),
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
    'ti8w::transitionUpI8WK': 2, 'widei8::transUpI8K': 1, 'centerNormK': 1,
}


def parse(models):
    names = [m for m in re.split(r'[,\s]+', models.strip()) if m]
    bad = [m for m in names if m not in MODELS]
    if bad or not names:
        sys.exit(f"--models= knows {' '.join(MODELS)}, not '{' '.join(bad) or models}'")
    return names


def widths(names):
    return sorted({w for m in names for w in MODELS[m][0]})


def units(names):
    keep = set(names)
    if widths(names):
        keep.add('wide')
    if any(MODELS[m][1] for m in names):
        keep.add('d64')
    if any(MODELS[m][2] for m in names):
        keep.add('bias')
    return [u for k, us in UNITS.items() if k not in keep for u in us]


_FORM = re.compile(r'template __global__ void ([\w:]+)<([^()]*)>\(')


def keep_form(line, kept):
    """False for an explicit instantiation of a pair kernel whose width no model of the build has."""
    m = _FORM.match(line.lstrip())
    if not m or m[1] not in PAIR_ARG:
        return True
    args = [a.strip() for a in m[2].split(',')]
    i = PAIR_ARG[m[1]]
    return i >= len(args) or not args[i].isdigit() or int(args[i]) not in WIDE or int(args[i]) in kept


def filter_forms(text, kept):
    return ''.join(l for l in text.splitlines(True) if keep_form(l, kept))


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
    if m and m[1] in PAIR_ARG:
        return not keep_form(f'template __global__ void {head}', widths(names))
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
    elif what == 'units':
        print(' '.join(units(names)))
    elif what == 'stubs':
        sys.exit(stubs(names, *sys.argv[3:6]))
    else:
        sys.exit(__doc__)
