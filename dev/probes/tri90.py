#!/usr/bin/env python3
"""Build a single production Hopper kernel and time it without building either model.

python3 dev/probes/tri90.py input --lengths 261 522 783
python3 dev/probes/tri90.py transition-gated --against HEAD --lengths 261 512 783 --check
python3 dev/probes/tri90.py fusion --against HEAD --lengths 522 783
python3 dev/probes/tri90.py grid-t --against HEAD --lengths 512 522 --check
python3 dev/probes/tri90.py flash8-full --against HEAD --lengths 550 600 700 --check
python3 dev/probes/tri90.py flash8 --against HEAD --lengths 261 522 783 --check
Use flash8 for 1–16 live keys in the last tile or flash8-full for
17–64. Add --short-grid for the mixed schedule at 257–320 or 385–448.
These write half for the separate output gate. flash8-gated writes E4M3.
flash64 and flash64-gated measure the Chai-1 FP16 and FP8 schedules on a
single square grid. Use 261, 522 and 783 to exercise different tile counts.
Set FLASH_STRESS=1 for rising biases or 2 to exercise packed peak recentering.
Pass --build-only to compile on a busy card. With --against, the first
timing is the reference and the second is the candidate. Synthetic data,
fixed specialization, no host dispatch. Use --check to compare output bytes and whole folds
for acceptance. See tri90.cpp for the layouts.
"""
import argparse
import hashlib
import os
import re
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
TARGETS = {
    'transition-chai': ('transIn90K', 'TParams', 'T_SMEM'),
    'transition-ef2': ('transIn90K', 'TParams', 'T_SMEM'),
    'transition': ('trans90K<0,false>', 'Params', 'SMEM'),
    'transition-gated': ('goutTrans90K<false>', 'ParamsT', 'LayT::SMEM'),
    'grid-out': ('gout90K', 'Params', 'SMEM'),
    'grid': ('gin256F16K<16>', 'Q16Params', 'Q16_SMEM'),
    'grid-t': ('gin256F16K<16>', 'Q16Params', 'Q16_SMEM'),
    'input': ('triIn90K<false,false,false,false,false,false,InEdgeParams>', 'InEdgeParams', 'smemOf<false>()'),
    'input8-unsplit': ('triIn90W8K<false,false,InEdgeParams,false>', 'InEdgeParams', 'smemW8<false>()'),
    'out-in8': ('triOutIn90K<OIEParams>', 'OIEParams', 'OI_SMEM'),
    'input8': ('triIn90W8K<false,false,InEdgeParams,true>', 'InEdgeParams', 'smemW8<false>()'),
    'flash-token-qkv': ('half', 'Params', 'Layout::BYTES'),
    'flash-token-qkv8': ('uint8_t', 'Params', 'Layout::BYTES'),
    'flash-token': ('half', 'Params', 'Layout::BYTES'),
    'flash-token8': ('uint8_t', 'Params', 'Layout::BYTES'),
    'flash16': ('half', 'Params', 'Layout::BYTES'),
    'flash64': ('__nv_bfloat16', 'Params', 'Layout::BYTES'),
    'flash64-gated': ('uint8_t', 'Params', 'Layout::BYTES'),
    'flash-stream': ('half', 'Params', 'Layout::BYTES'),
    'flash-stream-gated': ('uint8_t', 'Params', 'Layout::BYTES'),
    'flash8-full': ('half', 'Params', 'Layout::BYTES'),
    'flash8': ('half', 'Params', 'Layout::BYTES'),
    'flash8-gated': ('uint8_t', 'Params', 'Layout::BYTES'),
    'fusion8': ('triOutTrans90K<true,FTailParams,true,true,true>', 'FTailParams', 'F_SMEM'),
    'fusion-full': ('triOutTrans90F16K<FParams>', 'FParams', 'F16_SMEM'),
    'fusion': ('triOutTrans90F16K<FEdgeParams>', 'FEdgeParams', 'F16_SMEM'),
}


def sources(root, target, short_grid=False, shape=None, long_length=0, quad=0, native_quad=False, sliced_quad=False):
    """Select device definitions by name, leaving weight loading and host dispatch out."""
    def read(name):
        path = ('af3/src/' if name in ('diffusion', 'pairtrack', 'gin256', 'gin90', 'flash', 'flash90', 'flashpair90', 'flashquad90', 'flashpv90', 'tok90', 'diffpdl', 'trans90', 'gout90') else 'ef2/src/') + name + '.cuh'
        if isinstance(root, Path):
            return (root / path).read_text()
        return subprocess.check_output(['git', 'show', root + ':' + path], cwd=ROOT, text=True)

    tri, pair, fusion = map(read, ('triin90', 'pair90', 'pairfusion90'))

    def section(s, start, end):
        i = s.index(start)
        return s[i:s.index(end, i)]

    def struct(s, name):
        return section(s, 'struct ' + name + ' ', '\n};') + '\n};\n'

    abi = struct(tri, 'Params') + struct(tri, 'InEdgeParams') + struct(pair, 'FParams') + struct(fusion, 'FEdgeParams') + struct(pair, 'FTailParams')
    headers = '#include <cuda_fp8.h>\n#include <cstdint>\n#include <type_traits>\n'
    bf = 'template <bool HAS_MASK, bool ZF32, bool GATE, bool PF8'
    fp8 = 'template <bool I8> constexpr int smemW8()'
    body = headers + section(tri, '#include <cuda.h>', bf)
    if target in ('transition-chai', 'transition-ef2'):
        width = 512 if target == 'transition-chai' else 1024
        # Mirror the 114-SM BF16 path separately in the two checkouts.
        dispatch = section(pair, 'const bool residualTma =', 'return;')
        use_tma = f'transIn90K<true, false, {width}, true>' in dispatch
        abi += '#define TRANS_WIDE 1\n' + section(pair, 'struct TParams ', 'struct OParams ')
        body += section(pair, 'constexpr int TI =', '// In-place bf16')
        body += f'template __global__ void transIn90K<true,false,{width},{str(use_tma).lower()}>(const __grid_constant__ TParams);\n'
        body += 'extern "C" __device__ __constant__ int config[] = {NTHR, T_SMEM, sizeof(TParams), 0};\n}\n'
        return body, abi
    if target.startswith('transition') or target == 'grid-out':
        trans, gout = read('trans90'), read('gout90')
        abi += '#define TRANS_PROBE 1\nnamespace tr90 {\n'
        abi += struct(trans, 'Params').replace('__nv_bfloat16', 'uint16_t') + '}\n'
        abi += struct(gout, 'ParamsT')
        body = headers + section(trans, '#include <cuda.h>', '__global__ void __launch_bounds__(NTHR64,')
        abi += 'namespace gout90 {\n' + struct(gout, 'Params') + '}\n'
        if target == 'grid-out':
            gin = read('gin90')
            body += '}\n#define LF_GIN90 LF_TR90\nnamespace gin90 {\n'
            body += section(gin, '#define GIN90_DEVI', '// a 128-deep chain')
            body += '#endif\n}\n' + section(gout, 'namespace gout90 {', '// The gated form')
            body += 'extern "C" __device__ __constant__ int config[] = {NTHR, SMEM, sizeof(Params), 0};\n}\n'
            return body, abi
        threads = 'NTHR'
        if target == 'transition-gated':
            body += '}\n#define LF_GIN90 LF_TR90\nnamespace gout90 {\nconstexpr int C = 128;\n'
            body += section(gout, 'struct LayT {', 'inline bool runGateTrans(')
            threads = 'LayT::NTHR'
        kernel, param, smem = TARGETS[target]
        pack = 0
        if target == 'transition-gated' and shape and shape[1] and 'struct ParamsTE :' not in gout:
            raise ValueError('no packed column specialization')
        if target == 'transition-gated' and shape and 'struct ParamsTE :' in gout:
            pack, linear = shape
            if linear and 'bool LINEAR_LN' not in gout:
                raise ValueError('no linear LayerNorm specialization')
            extra = ',true' if linear else ''
            kernel, param = f'goutTrans90K<false,{pack},ParamsTE{extra}>', 'ParamsTE'
        body += f'template __global__ void {kernel}(const __grid_constant__ {param});\n'
        body += f'extern "C" __device__ __constant__ int config[] = {{{threads}, {smem}, sizeof({param}), {pack}}};\n}}\n'
        return body, abi
    if target.startswith('flash'):
        flash, hopper = read('flash'), read('flash90')
        output, param, smem = TARGETS[target]
        gate = 'true' if target.endswith('-gated') else 'false'
        stages = 4 if short_grid and gate == 'true' else 3
        slots = 8 if short_grid else 13
        full = target == 'flash8-full'
        tail = 'false' if full else 'true'
        # Older revisions use the same wide last tile with separate row sums.
        extra = ',false,true' if full and not short_grid and 'bool JOIN_LONG' in hopper else ''
        kernel = f'flash90K<4,{stages},{output},1,32,true,false,true,true,true,{gate},{tail},{slots}{extra}>'
        layout = f'4,{stages},32,true,false,true,true,{gate},{slots}'
        grid_tiles = 0
        if target in ('flash8', 'flash8-full', 'flash16') and shape and len(shape) == 2:
            grid_tiles, last = shape
            if target == 'flash16':
                shape = (False, True, last == 16, 16, False, False, grid_tiles)
        long_grid = long_length > 1400
        aligned = long_length <= 4096 and long_length % 128 == 0
        partial = 'if (longStream || stream12 ||' in hopper
        if target == 'flash16':
            pair, resident, short, width, keep, long_bias, tiles = shape
            if 'streamPairGrid<false, 12>' in hopper:
                long_bias = long_bias and width == 16
            # The older long path uses the generic three-stage kernel.
            stream16 = (not resident and 'streamRows16(' in hopper
                        and (not long_grid or partial or (aligned and 'const bool longStream =' in hopper)))
            if stream16:
                short = width < 64
            else:
                width = 16
            qq, rb, split, tail = (str(x).lower() for x in (pair, resident, resident and not pair, short))
            cap = 10 if resident and not pair else 8
            if (stream16 and not long_grid and f'streamPairGrid<false, {tiles}>' in hopper
                    and (tiles != 21 or width <= 32)):
                qq, cap = 'true', tiles
            no_gate = ',true' if stream16 else ''
            stages = 4 if stream16 else 3
            layout = f'4,{stages},32,false,{qq},false,{rb},false,{cap}{no_gate}'
            kernel = f'flash90K<4,{stages},half,1,32,false,{qq},false,{rb},{split},false,{tail},{cap},false,false,{width}{no_gate}>'
        if target.startswith('flash-stream'):
            keep, long_bias, shape, prefix, tiles = shape
            # The half path can still define keepKV after the E4M3
            # dispatch has stopped using it. Decide before rounding.
            keep = keep and 'keepKV<true,' in hopper
            long_bias = long_bias and 'streamPairGrid<true, 14>' not in hopper
            # Older revisions and the resident schedules round 33–48
            # live keys up to 64. Each cubin must use its own dispatch.
            if shape == 48 and (keep or long_bias or 'streamRows8<false, 48, full>' not in hopper):
                shape = 64
            # Both versions read the same maps but their work counts differ.
            rows = 'streamRows8(' in hopper
            # Each revision must select its own ring and shared memory size.
            # Five-stage fixed streams encode the total tile count in BT.
            # Older six-stage kernels use BT for the cycling prefix only.
            exact = (not long_grid and gate == 'false' and 'constexpr bool fixedE8 =' in hopper
                     and tiles in (16, 19, 22))
            panel = not exact and prefix and gate == 'false' and 'int PREFIX = 0>' in hopper
            stages = 6 if panel else 5 if rows and gate == 'false' else 4
            cap = tiles if exact else prefix if panel else 8
            two_queries = (not long_grid and gate == 'false' and f'streamPairGrid<true, {tiles}>' in hopper
                           and (exact or tiles != 22 or shape <= 48))
            share = str(not rows or two_queries).lower()
            layout = f'4,{stages},32,true,{share},true,false,{gate}'
            if panel or exact:
                layout += f',{cap}'
            tail = str(rows and shape < 64).lower()
            extra = f',{cap},false,{str(gate == "false").lower()},{shape}' if rows else ''
            kernel = f'flash90K<4,{stages},{output},1,32,true,{share},true,false,false,{gate},{tail}{extra}>'
            if long_grid and (not partial or long_length % 128 == 0):
                # Match runR's complete two-query chunks, including the
                # reference's separate value and normalization products.
                if (partial or aligned) and 'streamPair<true, 0, BK>' in hopper:
                    layout = '4,5,32,true,true,true,false,false,8'
                    kernel = 'flash90K<4,5,half,1,32,true,true,true,false,false,false,false,8,false,true,64>'
                else:
                    layout = '4,4,32,true,true,true,false'
                    kernel = 'flash90K<4,4,half,1,32,true,true,true,false,false>'
        # Negative query count marks the balanced resident-bias schedule
        # for the driver's traffic estimate. The two arms can differ.
        query_count = 'Layout::TQ'
        if target in ('flash16', 'flash-stream'):
            e8 = target == 'flash-stream'
            width = shape if e8 else width
            flag, half_q = str(e8).lower(), str(not e8).lower()
            if keep and 'keepKV(' in hopper:
                cap = 16 if e8 else 12
                layout = f'4,3,32,{flag},false,{flag},false,false,{cap},{half_q},true'
                kernel = f'flash90K<4,3,half,1,32,{flag},false,{flag},false,false,false,{tail},{cap},false,{flag},{width},{half_q},true>'
            elif long_bias and 'longBias(' in hopper:
                query_count = '-Layout::TQ'
                cap = 14 if e8 else 13
                layout = f'4,3,32,{flag},false,{flag},true,false,{cap},{half_q},false,true'
                if not e8 and 'bool THIRTEEN' in hopper:
                    layout += f',false,{width}'
                kernel = f'flash90K<4,3,half,1,32,{flag},false,{flag},true,true,false,{tail},{cap},false,{flag},{width},{half_q},false,true>'
        # Ten tiles keep the original grid with a narrower last product.
        # At twelve or thirteen tiles negative layout selects all SMs.
        paired_grid = grid_tiles in (5, 7, 9) or (grid_tiles == 11 and last < 64)
        if (grid_tiles == 10 and 'tenTiles(' in hopper and
                (last in (32, 48) or 'tenTileGrid(' in hopper)):
            query_count = '0'  # split grid with shortened final tile
            e8 = target != 'flash16'
            flag, half_q = str(e8).lower(), str(not e8).lower()
            cap = 13 if e8 else 10
            layout = f'4,3,32,{flag},false,{flag},true,false,{cap},{half_q}'
            kernel = f'flash90K<4,3,half,1,32,{flag},false,{flag},true,true,false,true,{cap},false,{flag},{last},{half_q}>'
        if grid_tiles == 12 and 'streamPairGrid<true, 12>' in hopper:
            # At 721–768 flash8-full uses the same paired stream as 833–896.
            layout = '4,5,32,true,true,true,false,false,8'
            kernel = f'flash90K<4,5,half,1,32,true,true,true,false,false,false,{str(last < 64).lower()},8,false,true,{last}>'
        elif grid_tiles in (12, 13) and 'balancedQueries(' in hopper:
            query_count = '-Layout::TQ'
            dedicated = 'bool THIRTEEN' in hopper and (last == 16 or 'longBias<true, BK, 13>' in hopper)
            cap = 13 if grid_tiles == 13 and dedicated else 14
            layout = f'4,3,32,true,false,true,true,false,{cap},false,false,true'
            if cap == 13:
                layout += f',false,{last}'
            kernel = f'flash90K<4,3,half,1,32,true,false,true,true,true,false,{str(last < 64).lower()},{cap},false,true,{last},false,false,true>'
        supports_grid = grid_tiles != 11 or 'mixedQueries<true, 11>' in hopper
        if (paired_grid and supports_grid and 'mixedQueries(' in hopper and
                (last == 16 or 'mmaS8_48(' in hopper)):
            e8 = target != 'flash16'
            flag, half_q = str(e8).lower(), str(not e8).lower()
            stages = 2 if grid_tiles == 11 else 3
            slots = 2*grid_tiles if last == 16 or grid_tiles == 11 else 18
            if 'mixedCapacity(' in hopper:
                capacity = f'mixedCapacity({grid_tiles},{last})'
                slots = f'2*{capacity}'
                stages = f'mixedStages({flag},{capacity},{last})'
            layout = f'4,{stages},32,{flag},false,{flag},true,false,{slots},{half_q},false,false,true'
            kernel = f'flash90K<4,{stages},half,1,32,{flag},false,{flag},true,false,false,{str(last < 64).lower()},{slots},false,false,{last},{half_q},false,false,true>'
            if 'static constexpr bool PIPE =' in hopper:
                layout += f',{last}'
            query_count = str(grid_tiles)
        if target.startswith('flash64'):
            stages = 4 if gate == 'true' else 3
            triple, short_keys = shape
            rows = 3 if triple else 2
            share = str(triple).lower()
            tail = str(short_keys).lower()
            layout = f'{rows},{stages},64,{gate},{share},{gate},false,{gate}'
            kernel = f'flash90K<{rows},{stages},{output},1,64,{gate},{share},{gate},false,false,{gate},{tail},8,true>'
        # Give older grid kernels the same null diagnostic pointer as the
        # new kernels, in both the driver argument and the generated cubin.
        if 'unsigned* pvBad' not in hopper:
            hopper = hopper.replace('  bool noGate;', '  unsigned* pvBad = nullptr;\n  bool noGate;', 1)
        if 'bool hardwareExp' not in hopper:
            hopper = hopper.replace('  bool noGate;', '  bool hardwareExp = false;\n  bool noGate;', 1)
        abi += '#define FLASH_PROBE 1\nnamespace fl90 {\n' + struct(hopper, 'Params') + '}\n'
        body = headers + '#define LF_TLS thread_local\n'
        body += section(flash, 'constexpr float LOG2E', ';') + ';\n'
        body += section(flash, '__device__ __forceinline__ __half2 asH2', '// every one of these')
        body += section(flash, '__device__ __forceinline__ uint32_t ex2h2', '\n}') + '\n}\n'
        body += section(hopper, '#include <cuda.h>', '// where it runs:')
        if quad:
            # Compile the exact specialization, including the parent's two-query
            # path at 600 and 800. The host needs a different grid for each arm.
            count = (quad + 63) // 64
            width = (quad - 1) % 64 // 16 * 16 + 16
            half = target == 'flash16'
            has_pv = '#include "flashpv90.cuh"' in hopper
            scaled_v = has_pv and 'GATE_OUT.scaledV' in hopper
            if native_quad and not scaled_v:
                raise ValueError('native quad requires switchable 4x4 attention')
            if not half and quad > 1280 and not scaled_v:
                has_pv = False
            if sliced_quad and not has_pv:
                raise ValueError('sliced --quad requires four-row attention in both arms')
            pair = half and count in (10, 13) and width == 32
            if has_pv or pair:
                body += read('flashpair90').split('template <int LAST, bool SOLO>')[0]
            if has_pv or not half:
                body += read('flashquad90').split('template <int LAST, bool DEEP = false>')[0]
            if has_pv:
                body += read('flashpv90').split('template <int LAST, bool E8, bool ROW')[0]
                linear = ',true' if 'bool LINEAR' in read('flashpv90') else ''
                if native_quad:
                    if not linear:
                        raise ValueError('native quad requires switchable 4x4 attention')
                    linear = ',false'
                if 'bool SPLIT = false' in read('flashpv90') and not sliced_quad:
                    remainder = ((quad + 3) // 4 * count) % 114
                    if count in (12, 16, 20) and 0 < remainder <= 57:
                        linear += ',true'
                special = f'streamRows{16 if half else 8}_4x4K<{width},{str(quad <= 1280 or (scaled_v and not half)).lower()}{linear}>'
                threads, smem, code = 640, 198704 if half else 206912, 45 if scaled_v else 44
            elif not half:
                special = f'queryQuadK<{width},{str(count == 16).lower()}>'
                threads, smem, code = 512, 231504 if count == 16 else 204880, 43
            elif pair:
                special = f'streamRows16_4x2K<32,{str(count == 13).lower()}>'
                threads, smem, code = 640, 215120, 42
            else:
                special = None
            if special:
                body += f'\ntemplate __global__ void {special}(const __grid_constant__ Params);\n'
                body += f'extern "C" __device__ __constant__ int config[] = {{{threads},{smem},sizeof(Params),{code},0,0,1}};\n}}\n'
                return body, abi
        if target.startswith('flash-token'):
            tok = read('tok90')
            # Give both arms the same argument layout when comparing
            # revisions from before and after the token exponential switch.
            # earlyBias occupies padding before e8. Give older revisions the same declaration.
            if 'bool linear;' not in tok and 'bool linear,' not in tok:
                tok = tok.replace('  float e8;', '  bool linear;\n  float e8;', 1)
            tok = tok.replace('bool linear;', 'bool linear, earlyBias;', 1)
            if 'expPVLift<' in tok or 'expTokenPacked(' in tok:
                body += '#define LF_AF3_RING\n'
            if 'expPVLift<' in tok:
                body += section(read('flashpv90'), 'template <int Lift>', '\n}') + '\n}\n'
            r, stages, mb, pipe, last, samples_first, short_pair, hybrid_pair = shape
            # Seven or more query tiles. Select the schedule independently
            # for each revision so the reference keeps its original grid.
            paired = samples_first and 'runR<2, 3, 2, QKV>' in tok
            heads_first = short_pair and 'constexpr bool headsFirst' in tok
            paired |= heads_first
            if paired:
                r, stages, mb, pipe = 2, 3, 2, True
            # Old revisions take a boolean for the 16-key specialization.
            tail = last if 'int LAST_K' in tok else last == 16
            if last == 48 and 'int LAST_K' in tok and 'mmaS48' not in tok and 'mmaS48' not in hopper:
                tail = 64
            compact = '-qkv' in target
            flags = ','.join(str(b).lower() for b in (target.endswith('8'), compact, pipe, tail))
            if 'bool SAMPLES_FIRST' in tok:
                flags += ',' + str(samples_first).lower()
            abi += '#define TOKEN_PROBE 1\nnamespace tk90 {\n' + struct(tok, 'Params').replace('half*', 'uint16_t*') + '}\n'
            body += '}\n'
            if os.environ.get('TOKEN_EARLY', '0') == '1':
                if compact or (mb != 4 and not heads_first and not (paired and hybrid_pair)) or 'bool Early' not in tok:
                    raise ValueError('TOKEN_EARLY needs an AF3 schedule with Early support')
                # The earlier 513–528 path had no dependency wait.
                if not hybrid_pair or 'constexpr bool shortPair = paired' in tok:
                    flags += ',true'
                body += '#define LF_AF3_DIFF_PDL\n'
                body += section(read('diffpdl'), 'namespace diffpdl {', 'enum Stage') + '}\n'
            body += section(tok, 'namespace tk90 {', 'template <int R, int NST, int MB, bool QKV = false>\nvoid runR')
            body += f'using Layout = Lay<{r},{stages},{str(compact).lower()},{str(mb >= 3 or paired).lower()}>;\n'
            body += f'template __global__ void tok90K<{r},{stages},{mb},{flags}>(const __grid_constant__ Params);\n'
            if paired or (mb >= 3 and '!SINGLE ? dim3(' in tok):
                mb = -5 if heads_first else -mb
            # The bias map is built by prepareTransformer, outside tok90.
            # Select the physical layout independently for each revision.
            aligned = int('tc.stride = diffusionBiasStride(n, heads)' in read('diffusion'))
            joint = int('auto bothPlanes =' in tok and mb < 0)
            if joint and paired and not compact and 'encode(p.mq32, D, CU_TENSOR_MAP_SWIZZLE_128B' in tok:
                joint = 2
            body += f'extern "C" __device__ __constant__ int config[] = {{Layout::THREADS, Layout::BYTES, sizeof(Params), {mb}, {aligned}, {joint}}};\n}}\n'
            return body, abi
        body += f'using Layout = RBLay<{layout}>;\n'
        body += f'template __global__ void {kernel}(const __grid_constant__ {param});\n'
        # Older revisions and non-mixed grids still use mg and mq8 for full tiles.
        tail_config = ', Layout::FIVE' if 'static constexpr bool FIVE =' in hopper else ''
        if 'bool THIRTEEN' in hopper and target == 'flash16':
            tail_config = ', Layout::FIVE || Layout::THIRTEEN'
        if grid_tiles == 12 and 'streamPairGrid<true, 12>' in hopper:
            tail_config = f', 0, {last}'
        if target.startswith('flash-stream'):
            tail_config = f', 0, {shape if rows else 64}'
        # The pitch is chosen by host dispatch. Carry it independently
        # of the alternate Q/K/V map flag and the last product width.
        if target in ('flash16', 'flash-stream') and tiles > 13:
            if not long_grid and 'fusedGridBiasStride(' in read('pairtrack'):
                if target == 'flash16':
                    tail_config = ', 0, 0'
                tail_config += ', 1'
                if tiles == 19 and 'static constexpr bool ODD19 =' in hopper:
                    tail_config += ', Layout::ODD19'
                elif tiles == 21 and 'static constexpr bool ODD21 =' in hopper:
                    tail_config += ', Layout::ODD21'
        body += f'extern "C" __device__ __constant__ int config[] = {{Layout::THREADS, {smem}, sizeof({param}), {query_count}{tail_config}}};\n}}\n'
        return body, abi
    if target == 'input':
        body += section(tri, bf, fp8)
    if target.startswith('input8'):
        body += section(tri, fp8, '__global__ void packK(')
    if target.startswith('fusion') or target == 'out-in8':
        body += section(pair, 'constexpr int TI =', 'template <bool ZB, bool W8 = false')
        body += section(pair, 'constexpr int G_SLOT =', 'struct GResidualParams')
        body += struct(pair, 'FParams')
    if target == 'out-in8':
        abi += '#define OI_PROBE 1\n' + struct(pair, 'OIParams') + struct(pair, 'OIEParams')
        body += section(pair, 'struct OIParams ', 'inline bool triOutIn8(')
    if target in ('fusion', 'fusion-full'):
        body += section(fusion, 'struct FEdgeParams ', 'inline bool triOutTrans16(')
    if target == 'fusion8':
        body += section(pair, 'constexpr int F_W_BYTES', 'struct FParams ')
        body += struct(pair, 'FTailParams')
        body += section(pair, 'template <bool TAIL, typename P, bool EDGE = false, bool E8P', 'inline bool triOutTrans8(')
    if target.startswith('grid'):
        body += section(pair, 'constexpr int TI =', 'template <bool ZB, bool W8 = false')
        gin = read('gin256')
        body += section(gin, 'constexpr int Q16_BM', 'inline bool gridIn256F16(')
        abi += '#define GRID_PROBE 1\n' + struct(gin, 'Q16Params').replace('__nv_bfloat16', 'uint16_t').replace('half*', 'uint16_t*')
    kernel, param, smem = TARGETS[target]
    if shape is not None:
        # Match the 114-SM production choices for the two direct edge kernels.
        kernel = kernel[:-1] + ',' + str(shape).lower() + '>'
    body += f'\ntemplate __global__ void {kernel}(const __grid_constant__ {param});\n'
    extra = ''
    if target in ('fusion', 'fusion-full'):
        # The TMA box is encoded by the host. Read each revision independently.
        mapping = section(fusion, 'inline bool triOutTrans16(', 'return true;')
        weights = re.search(r'p\.tm_w\s*=\s*map3\([^;]*?\{64,\s*(32|64),\s*1\}', mapping)
        if not weights:
            raise ValueError('unknown FP16 weight map')
        extra = ', ' + weights[1]
    body += f'extern "C" __device__ __constant__ int config[] = {{NTHR, {smem}, sizeof({param}){extra}}};\n}}\n'
    return body, abi


def cached(cache, content, cmd, ext):
    key = hashlib.sha256((content + repr(cmd)).encode()).hexdigest()
    out = cache / (key + ext)
    if out.exists():
        print(f'cached {out.name[:12]}{ext}', flush=True)
        return out
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        tmp = Path(tmp)
        src = tmp / ('probe.cu' if ext else 'probe.cpp')
        src.write_text(content)
        start = time.monotonic()
        subprocess.run([*cmd, str(src), '-o', str(tmp / 'out')], check=True)
        (tmp / 'out').replace(out)
        print(f'built {out.name[:12]}{ext} in {time.monotonic()-start:.2f} s', flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('kernel', choices=TARGETS)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--against', help='reference worktree or git revision from this repository')
    parser.add_argument('--lengths', nargs='+', type=int, default=[522])
    parser.add_argument('--grid-rows', type=int,
                        help='96+ rows for flash8/flash8-full at 721–832 or flash16/flash-stream at 1401–4224')
    parser.add_argument('--slice-rows', type=int,
                        help='by default split only candidate flash-stream or flash16 launches, retaining the whole grid')
    parser.add_argument('--both-sliced', action='store_true',
                        help='apply --slice-rows to the reference too, including partial four-row groups')
    parser.add_argument('--short-batches', action='store_true',
                        help='interleave 40 batches of two launches per arm for long flash16 or flash-stream probes')
    parser.add_argument('--linear-ln', action='store_true',
                        help='use the packed column transition with the standalone LayerNorm reduction order')
    parser.add_argument('--short-grid', action='store_true',
                        help='use the H100 flash8 dispatch for odd tile counts up to 512 tokens')
    parser.add_argument('--h100a', action='store_true',
                        help='match 114-SM out-in8 or fusion8 dispatch and FP8 plane pitch')
    parser.add_argument('--build-only', action='store_true')
    parser.add_argument('--lock', type=Path, metavar='FILE',
                        help='take an exclusive flock for each GPU run after compilation')
    parser.add_argument('--check-repeats', type=int, default=1,
                        help='untimed runs per arm for --check, each compared with the first reference output')
    parser.add_argument('--check', action='store_true', help='compare synthetic output bytes after timing')
    parser.add_argument('--quad', action='store_true',
                        help='probe the 4x4 pair grid against the previous production layout')
    parser.add_argument('--native-quad', action='store_true',
                        help='select the default hardware exponential and unscaled V with --quad')
    parser.add_argument('--relative', action='store_true',
                        help='report relative L2 and maximum error for --quad or token attention instead of byte comparison')
    args = parser.parse_args()
    if args.native_quad and not args.quad:
        parser.error('--native-quad requires --quad')
    if args.quad and (len(args.lengths) != 1 or not 577 <= args.lengths[0] <= 1400 or
                      args.kernel not in ('flash16', 'flash-stream', 'flash8', 'flash8-full') or
                      args.grid_rows):
        parser.error('--quad needs one full pair grid at 577–1400 tokens')
    if args.relative:
        if not (args.quad or args.kernel.startswith('flash-token')) or args.check or args.check_repeats != 1:
            parser.error('--relative needs --quad or token attention without --check or --check-repeats')
        args.check = True
    if args.linear_ln and (args.kernel != 'transition-gated' or any(not 1 <= n % 64 <= 32 for n in args.lengths)):
        parser.error('--linear-ln needs transition-gated with 1–32 columns in the last tile')
    if args.short_batches and args.kernel not in ('flash16', 'flash-stream'):
        parser.error('--short-batches needs flash16 or flash-stream')
    if args.both_sliced and args.slice_rows is None:
        parser.error('--both-sliced needs --slice-rows')
    if args.slice_rows is not None and (
            args.kernel not in ('flash-stream', 'flash16') or not args.against or
            min(args.lengths) <= 1024 or
            not 64 <= args.slice_rows <= min(args.lengths)):
        parser.error('--slice-rows needs --against and flash-stream or flash16 above 1024 tokens, '
                     'with 64 to n rows')
    long_grid = (args.kernel in ('flash16', 'flash-stream') and
                 all(1401 <= n <= 4224 for n in args.lengths))
    if args.grid_rows is not None:
        short_grid = (args.kernel in ('flash8', 'flash8-full') and
                      all(721 <= n <= 832 for n in args.lengths))
        if not (short_grid or long_grid) or not 96 <= args.grid_rows <= min(args.lengths):
            parser.error('--grid-rows needs 96 to n rows and a supported grid size')
        if args.slice_rows is not None:
            parser.error('choose either --grid-rows or --slice-rows')
    elif long_grid:
        parser.error('long grids require --grid-rows, for example --grid-rows 256')
    if args.short_grid and (not args.kernel.startswith('flash8') or
                            any(n > 512 or (n + 63) // 64 % 2 == 0 for n in args.lengths)):
        parser.error('--short-grid needs flash8 or flash8-gated with odd tile counts up to 512 tokens')
    if not 1 <= args.check_repeats <= 2**31 - 1 or (args.check_repeats != 1 and not args.check):
        parser.error('--check-repeats requires --check and a positive 32-bit count')
    if args.check and (not args.against or args.build_only):
        parser.error('--check requires --against and an actual run')
    minimum = 64 if args.kernel == "grid-out" else 193
    if not long_grid and any(not minimum <= n <= 1400 for n in args.lengths):
        parser.error(f"Choose lengths between {minimum} and 1400. For long flash16 or flash-stream probes, use a separate invocation with lengths from 1401 through 4224.")
    if long_grid:
        if args.h100a:
            parser.error('--h100a requires out-in8 or fusion8')
        # Even 2,047 and 2,048 have the same last product width and tile
        # count, but only the latter uses the aligned two-query kernel.
        for n in args.lengths:
            width = ((n - 1) % 64 // 16 + 1) * 16
            tiles = (n + 63) // 64
            shape = ((False, False, False, width, False, False, tiles)
                     if args.kernel == 'flash16' else (False, False, width, 0, tiles))
            compare(parser, args, [n], shape)
        return
    if args.h100a:
        if args.kernel not in ('out-in8', 'fusion8'):
            parser.error('--h100a requires out-in8 or fusion8')
        if 'TRI90_PLANE_ALIGN' in os.environ:
            parser.error('unset TRI90_PLANE_ALIGN when using --h100a')
        variants = {}
        for n in args.lengths:
            enabled = n >= 320 if args.kernel == 'out-in8' else n <= 9 * 64
            variants.setdefault(enabled, []).append(n)
        for enabled, lengths in variants.items():
            compare(parser, args, lengths, enabled)
        return
    if args.kernel == 'transition-gated':
        variants = {}
        for n in args.lengths:
            tail = n % 64
            pack = 4 if 0 < tail <= 16 else 2 if 16 < tail <= 32 else 0
            variants.setdefault(pack, []).append(n)
        for pack, lengths in variants.items():
            compare(parser, args, lengths, (pack, args.linear_ln) if pack else None)
        return
    if args.kernel.startswith('flash-token'):
        variants = {}
        for n in args.lengths:
            # tk90::run on the 114-SM H100, 16 heads and five samples.
            if n <= 384:
                r, stages, mb = 1, 2, 4
            elif 513 <= n <= 576:
                r, stages, mb = 1, 3, 3
            else:
                r, stages, mb = 2, 4, 1
            last = (n - 1) % 64 + 1
            compact = '-qkv' in args.kernel
            width = 64 if compact and last > 16 else ((last + 15) // 16) * 16
            short_pair = args.kernel == 'flash-token8' and 257 <= n <= 272
            hybrid_pair = args.kernel == 'flash-token8' and 513 <= n <= 528
            shape = r, stages, mb, not compact and r == 2 and n <= 800, width, n >= 385, short_pair, hybrid_pair
            variants.setdefault(shape, []).append(n)
        for shape, lengths in variants.items():
            compare(parser, args, lengths, shape)
        return
    if args.kernel in ('flash8', 'flash8-full', 'flash16'):
        variants = {}
        other = []
        for n in args.lengths:
            tiles, last = (n+63)//64, ((n-1)%64//16+1)*16
            match = args.kernel == 'flash16' or (
                (tiles == 9 or args.short_grid) and
                (args.kernel == 'flash8') == (last == 16))
            ten = tiles == 10 and (args.kernel == 'flash16' or args.kernel == (
                'flash8' if last == 16 else 'flash8-full'))
            extended = (641 <= n <= 688 or 721 <= n <= 832) and args.kernel == (
                'flash8' if last == 16 else 'flash8-full')
            if ten or extended or (tiles in (5, 7, 9) and match):
                variants.setdefault((tiles, last), []).append(n)
            else:
                other.append(n)
        for shape, lengths in variants.items():
            compare(parser, args, lengths, shape)
        if not other:
            return
        args.lengths = other
    if args.kernel == 'flash16':
        variants = {}
        for n in args.lengths:
            pair = n <= 512 and (n+63)//64 % 2 == 0
            resident = n <= 640
            short = resident and not pair and (n-1) % 64 < 16
            width = 16 if resident else ((n - 1) % 64 // 16 + 1) * 16
            variants.setdefault((pair, resident, short, width, 705 <= n <= 768, 769 <= n <= 832, (n+63)//64), []).append(n)
        for shape, lengths in variants.items():
            compare(parser, args, lengths, shape)
        return
    if args.kernel.startswith('flash-stream'):
        variants = {}
        for n in args.lengths:
            last = (n-1) % 64 + 1
            if n <= 832 or (args.kernel.endswith('-gated') and not 17 <= last <= 32):
                parser.error('streamed probes need at least 833 tokens and gated needs 17–32 last keys')
            width = 16 if last <= 16 else 32 if last <= 32 else 48 if last <= 48 else 64
            prefix = 16 if 1025 <= n <= 1152 else 20 if 1281 <= n <= 1400 else 0
            variants.setdefault((961 <= n <= 1024, n <= 896, width, prefix, (n+63)//64), []).append(n)
        for width, lengths in variants.items():
            compare(parser, args, lengths, width)
        return
    if args.kernel.startswith('flash64'):
        variants = {}
        for n in args.lengths:
            qt = (n + 63) // 64
            if args.kernel == 'flash64-gated':
                if qt < 5 or qt == 7:
                    parser.error('flash64-gated requires at least five query tiles and excludes seven')
                triple = True
            else:
                triple = qt >= 6 and (qt % 3 != 1 or qt >= 12)
            variants.setdefault((triple, (n-1) % 64 < 16), []).append(n)
        for shape, lengths in variants.items():
            compare(parser, args, lengths, shape)
        return
    if args.kernel == 'flash8-full':
        if any(not 513 <= n <= 832 or (n-1) % 64 < 16 for n in args.lengths):
            parser.error('flash8-full needs 513–832 tokens and 17–64 live keys in the last tile')
    elif args.kernel.startswith('flash8') and any(n > 832 or (n-1) % 64 >= 16 for n in args.lengths):
        parser.error("Choose 1–16 live keys in the last tile and at most 832 tokens")
    if args.kernel != 'fusion-full' and not args.kernel.startswith(('grid', 'flash', 'transition')) and any(n % 16 == 0 for n in args.lengths):
        parser.error("Choose padded triangle lengths, excluding multiples of 16")
    compare(parser, args, args.lengths)


def compare(parser, args, lengths, shape=None):
    cache = Path(os.environ.get('XDG_CACHE_HOME', Path.home() / '.cache')) / 'localfold/tri90'
    cache.mkdir(parents=True, exist_ok=True)
    nvcc = Path(shutil.which('nvcc') or '/usr/local/cuda/bin/nvcc').resolve()
    inc = nvcc.parents[1] / 'include'
    toolchain = subprocess.check_output([nvcc, '--version']).decode().splitlines()[-1]
    flags = [str(nvcc), '-std=c++17', '-arch=sm_90a', '--cubin', '-diag-suppress=177', '-Xptxas=-v']
    if args.kernel != 'transition-ef2' and args.kernel.startswith(('grid', 'flash', 'transition')):
        flags.append('--use_fast_math')
    modules = []
    needs_v_scale = False
    schema = None
    ref = args.against
    if ref:
        if Path(ref).is_dir():
            ref = Path(ref)
        else:
            ref = subprocess.check_output(
                ['git', 'rev-parse', '--verify', '--end-of-options', ref + '^{commit}'],
                cwd=ROOT, text=True).strip()
    for root in filter(None, [ref, args.root]):
        try:
            body, abi = sources(root, args.kernel, args.short_grid, shape, long_length=lengths[0] if lengths[0] > 1400 else 0,
                                quad=lengths[0] if args.quad else 0, native_quad=args.native_quad,
                                sliced_quad=bool(args.slice_rows))
        except (ValueError, FileNotFoundError) as e:
            parser.error(f'{root}: incompatible kernel source for {args.kernel} ({e})')
        needs_v_scale |= args.quad and '0x2c002c00u' in body
        if schema and abi != schema:
            parser.error('kernel parameter definitions differ between worktrees')
        schema = abi
        modules.append(cached(cache, '// ' + toolchain + '\n' + body, flags, '.cubin'))
    if args.build_only:
        return
    checker = None
    if args.check and args.check_repeats > 1:
        check_src = Path(__file__).with_name('tri90_check.cu').read_text()
        checker = cached(cache, '// ' + toolchain + '\n' + check_src, flags, '.cubin')
    host = Path(__file__).with_suffix('.cpp').read_text().replace('#include "params.h"', schema)
    if args.native_quad:
        host = "#define QUAD_NATIVE_V\n" + host
    elif needs_v_scale:
        host = "#define QUAD_SCALE_V\n" + host
    # Include the NVML reader in the cache key for the host executable.
    meter = Path(__file__).with_name('board_energy.cuh').read_text().replace('#pragma once', '')
    host = host.replace('#include "board_energy.cuh"', meter)
    toolchain += subprocess.check_output(["g++", "-dumpfullversion"]).decode().strip()
    exe = cached(cache, '// ' + toolchain + '\n' + host,
                 ['g++', '-std=c++17', '-O2', '-I' + str(inc), '-Wl,--no-as-needed', '-lcuda', '-ldl'], '')
    for length in lengths:
        env = None
        if args.slice_rows is not None:
            env = dict(os.environ, TRI90_FLASH_SLICE=str(args.slice_rows))
        if args.grid_rows is not None:
            env = dict(os.environ, TRI90_GRID_ROWS=str(args.grid_rows))
        if args.h100a:
            # Let the host choose the pitch after applying the logical padding table.
            env = dict(os.environ, TRI90_PLANE_ALIGN='h100a')
            option = 'forward' if args.kernel == 'out-in8' else 'earlyX'
            print(f'h100a {option}={int(shape)}', flush=True)
        if args.both_sliced:
            env['TRI90_BOTH_SLICED'] = '1'
        if args.short_batches:
            env = dict(env or os.environ, TRI90_SHORT_BATCHES='1')
        if args.check:
            env = dict(env or os.environ, TRI90_CHECK_REPEATS=str(args.check_repeats))
            if checker:
                env['TRI90_CHECK_MODULE'] = str(checker)
        # Keep both arms of a comparison under the same lock. Other jobs
        # can use the card during compilation and between input sizes.
        command = [exe, args.kernel, str(length), *modules]
        if args.check:
            command.append('--relative' if args.relative else '--check')
        if args.lock:
            command = ['flock', '--', args.lock, *command]
        subprocess.run(command, check=True, env=env)


if __name__ == '__main__':
    try:
        main()
    except subprocess.CalledProcessError as e:
        raise SystemExit(e.returncode) from None
