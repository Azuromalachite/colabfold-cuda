#!/usr/bin/env python3
"""Speed-of-light table: a kernel's actual us a call against max(bytes / memory rate, FLOPs / tensor peak) + a launch.
   table.py <profile.txt> <model>   (model: protenix2 | chai1 | boltz2 | af3; 5CAJ, 261 tokens, with its alignment)
Card constants measured by sol.cu on this RTX PRO 6000 Blackwell (188 SMs)."""
import re, sys
DRAM = 1.5e12      # B/s, read or write, beyond L2 (measured 1.54 read, 1.50 write, 1.45 read+write)
L2 = 4.6e12        # B/s, an L2-resident operand
F16, E4 = 430e12, 890e12   # FLOP/s, cuBLAS at 8192^3
LAUNCH = 1.5e-6
prof, model = sys.argv[1], sys.argv[2]
n = 261; P = n * n
S = {'boltz2': 7721, 'chai1': 7841, 'protenix2': 3900, 'af3': 1024}[model]      # alignment rows a pass (protenix: its mean draw)
C = {'boltz2': 128, 'af3': 128, 'chai1': 256, 'protenix2': 256}[model]             # pair channels
Cm = {'boltz2': 64, 'af3': 64, 'chai1': 64, 'protenix2': 128}[model]
d = {'boltz2': 32, 'chai1': 32, 'af3': 8, 'protenix2': 8}[model]; Wd = 8 * d
E = S * n          # alignment rows x tokens
# name pattern -> (bytes beyond L2, FLOPs, peak, what)
def rules():
    r = []
    add = lambda pat, b, f, pk, what: r.append((re.compile(pat), b, f, pk, what))
    # --- pair stack (the pair bf16: P C 2 bytes; e4m3 intermediates P C)
    add(r'triIn8K', P*C*2 + 3*P*C, 2*P*C*5*C, E4, 'triangle in: LN, a|b + gates + gating linear; pair in, 3 byte planes out')
    add(r'e4m3bf16_e4m3f32.*128x128', 2*P*C + P*C*2, 2*C*n**3, E4, 'triangle contraction (FP8 GEMM)')
    add(r'triangleOutK', P*C*2 + P*C + 2*P*C*2, 2*P*C*C, F16, 'triangle out: LN, projection, gate, pair +=')
    add(r'transitionUpF8K', P*C*2 + P*4*C, 2*P*C*8*C, E4, 'pair transition up: LN, widening, SwiGLU; bytes out')
    add(r'e4m3bf16_e4m3f32.*256x128', P*4*C + 2*P*C*2, 2*P*4*C*C, E4, 'pair transition down (FP8 GEMM), pair +=')
    A = 256 if C == 256 else 128      # the pair attention's width (heads x head width)
    add(r'rowsI8K', P*C*2 + P*4*A*2 + P*8*4, 2*P*C*4*A, E4, 'pair attention in: LN, q|k|v|gate written f16, bias')
    add(r'gridInK|gridIn8K', P*C*2 + P*A*6 + P*4*4, 2*P*C*4*A, E4, 'pair attention in: LN, q + gate f16, k + v bytes, bias')
    add(r'flashGrid2R<(32|64), [24], (48|32), 2', P*4*A*2 + P*A*2 + P*8*2, 4*n**3*A, F16, 'pair attention, f16 operands')
    add(r'flash8<', P*A*6 + P*A*2 + P*4*2, 4*n**3*A, E4, 'pair attention, k and v bytes')
    add(r'bf16_s16816gemm_relu_bf16_128x256', P*A*2 + 2*P*C*2, 2*P*A*C, F16, 'pair attention out projection, pair +=')
    # --- alignment stack
    add(r'pwa8K', 2*E*Wd + E*Wd, 2*8*S*n*n*d, E4, 'pair-weighted average on bytes: v8 + gate in, out8')
    add(r'vg8K', E*Cm*4 + 2*E*Wd, 2*E*Cm*2*Wd, F16, 'v | gate projection (+LN): track in, two byte planes out')
    add(r'pwa::pwaK', 2*E*Wd*2 + E*Wd*2, 2*8*S*n*n*d, F16, 'pair-weighted average, f16')
    add(r'e4m3f16_e4m3f32.*128x128|e4m3f32_e4m3f32', 0, 2*(n*32)**2*S, E4, 'outer product contraction (FP8 GEMM)')
    add(r'gopm::inK', E*Cm*4 + 2*E*32, 2*E*Cm*64, F16, 'outer product in: LN, left|right, bytes out')
    add(r'fusedTransitionK<64|pairTransition8K<8, float', 2*E*Cm*4, 2*E*Cm*8*Cm + 2*E*4*Cm*Cm, F16, 'alignment transition, track r/w f32')
    add(r'layerNormK<float, __half, 64>|layerNormDualK', E*Cm*4 + E*Cm*2 * (2 if model == 'protenix2' else 1), 0, F16, 'alignment LayerNorm')
    return r
rows = []
for l in open(prof):
    m = re.match(r'\s+([\d.]+) ms\s+[\d.]+%\s+(\d+)\s+(.*)', l)
    if m: rows.append((float(m.group(1)), int(m.group(2)), m.group(3).strip()))
tot = sum(r[0] for r in rows)
print('%-56s %5s %8s %7s %7s %6s %6s %7s' % ('kernel', 'calls', 'us/call', 'bytes', 'FLOPs', 'x max', 'x sum', 'ms over'))
over = cov = 0
for ms, calls, name in rows:
    for pat, b, f, pk, what in rules():
        if pat.search(name):
            tb, tf = b / DRAM, f / pk
            sol = max(tb, tf) + LAUNCH; act = ms * 1e-3 / calls
            o = (act - sol) * calls * 1e3; over += max(o, 0); cov += ms
            print('%-56s %5d %8.1f %7.1f %7.1f %6.2f %6.2f %7.1f' % (what[:56], calls, act * 1e6, tb * 1e6, tf * 1e6, act / sol, act / (tb + tf + LAUNCH), o))
            break
print('covered %.0f of %.0f ms of kernel time; above the bound in the covered kernels: %.0f ms' % (cov, tot, over))
