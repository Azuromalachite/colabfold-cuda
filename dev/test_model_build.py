"""Pure-CPU tests for dev/model_build.py (build.sh af3 --models=)."""
import glob
import os
import re
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import model_build as mb  # noqa: E402

FORMS = ''.join(open(f).read() for f in sorted(glob.glob(os.path.join(ROOT, 'af3/src/kshard_forms/*.inc'))))


def symbol(declaration):
    """The mangled name g++ gives a function template's instantiation."""
    r = subprocess.run(['g++', '-x', 'c++', '-S', '-o', '-', '-'], input=declaration, capture_output=True, text=True, check=True)
    return re.search(r'call\s+(_Z\w+)', r.stdout)[1]


class ModelBuild(unittest.TestCase):
    def test_every_file_named_exists(self):
        for u in [u for us in mb.UNITS.values() for u in us] + list(mb.LAUNCHERS):
            self.assertTrue(os.path.exists(os.path.join(ROOT, 'af3/src', u)), u)

    def test_every_family_named_has_forms(self):
        for k in mb.ALL_FILTERED:
            self.assertIn(f'void {k}<', FORMS, k)

    def test_a_width_is_kept_or_cut(self):
        whole = FORMS.count('\n')
        self.assertEqual(mb.filter_forms(FORMS, mb.WIDE), FORMS)
        self.assertEqual(mb.filter_forms(FORMS, mb.WIDE, list(mb.MODELS)), FORMS)
        for m in mb.MODELS:
            kept = mb.filter_forms(FORMS, mb.widths([m]), [m])
            self.assertLess(kept.count('\n'), whole, m)
            for w in mb.WIDE:
                self.assertEqual(f'void triangleOutK<{w},' in kept, w in mb.widths([m]), (m, w))
            self.assertIn('void triangleOutK<128,', kept)
            self.assertIn('void gridInK<', kept)
            self.assertEqual('void tri90::gin256K<' in kept, 256 in mb.widths([m]), m)
            self.assertEqual('void fusedTransitionSplitK<256,' in kept, 256 in mb.widths([m]), m)
            self.assertEqual('void msa80::opmInWideK<128,' in kept, 128 in mb.msa_widths([m]), m)
            self.assertEqual('void msa80::opmInWideK<192,' in kept, 192 in mb.msa_widths([m]), m)
            self.assertEqual('void flashGrid2R<64,' in kept, mb.MODELS[m][1], m)
            self.assertEqual('void flashGridF32<64>' in kept, mb.MODELS[m][1], m)
            self.assertEqual('void esm2::embedK<' in kept, m == 'chai1', m)
            self.assertEqual('void chaiRelativeEncodingK<' in kept, m == 'chai1', m)
            self.assertIn('void glu90::lnFloatE4K<384>', kept)
            self.assertEqual('void glu90::lnFloatE4K<192>' in kept, 192 in mb.msa_widths([m]), m)
            self.assertEqual('void glu90::lnFloatE4K<256>' in kept, 256 in mb.widths([m]) or 256 in mb.msa_widths([m]), m)

    def test_ofolds_parts_hold_nothing_else(self):
        for n in (8, 9):
            with open(os.path.join(ROOT, f'af3/src/kshard_forms/{n}.inc')) as f:
                forms = [l for l in f if l.startswith('template')]
            self.assertTrue(forms)
            self.assertFalse([l for l in forms if ' void ofo::' not in l])

    def test_two_models_keep_both(self):
        both = set(mb.filter_forms(FORMS, mb.widths(['mol1', 'opendde']), ['mol1', 'opendde']).splitlines())
        for m in ('mol1', 'opendde'):
            self.assertLessEqual(set(mb.filter_forms(FORMS, mb.widths([m]), [m]).splitlines()), both)
            self.assertLessEqual(set(mb.units(['mol1', 'opendde'])), set(mb.units([m])))
        self.assertNotEqual(mb.formkey(['boltz2']), mb.formkey(['rosettafold3']))
        self.assertNotEqual(mb.formkey(['chai1']), mb.formkey(['protenix2']))

    def test_rosettafold3_keeps_its_templates_attention(self):
        for u in ('flash90_d64_tu.cu', 'flash90_d64_2x2_tu.cu', 'flash90_d64v8_tu.cu', 'flash90_seer_d64_tu.cu'):
            self.assertNotIn(u, mb.units(['rosettafold3']), u)
            self.assertIn(u, mb.units(['boltz2']), u)
            self.assertIn(u, mb.units(['protenix2']), u)
        for u in ('triattn_ada_tu.cu', 'flash90_d32_gated_tu.cu', 'flash90_seer_wide_tu.cu'):
            self.assertIn(u, mb.units(['boltz2']), u)
            self.assertIn(u, mb.units(['rosettafold3']), u)
            self.assertNotIn(u, mb.units(['protenix2']), u)
        for m in ('protenix2', 'mol1', 'openbind0', 'opendde'):
            self.assertNotIn('tokw8_tu.cu', mb.units([m]), m)
        for m in ('boltz2', 'rosettafold3', 'chai1', 'af3'):
            self.assertIn('tokw8_tu.cu', mb.units([m]), m)
        for m in ('rosettafold3', 'openbind0'):
            self.assertEqual(mb.defines([m]), [], m)
            self.assertEqual(mb.defines(['boltz2', m]), [], m)
        for m in ('boltz2', 'chai1', 'protenix2', 'mol1', 'af3'):
            self.assertEqual(mb.defines([m]), ['-DLF_BUILD_NO_TRIM16=1'], m)

    def test_unknown_names(self):
        for bad in ('boltz3', '', 'boltz2 nope'):
            with self.assertRaises(SystemExit):
                mb.parse(bad)
        self.assertEqual(mb.parse('boltz2, openbind0'), ['boltz2', 'openbind0'])

    def stubs(self, syms, names=('boltz2',)):
        with tempfile.TemporaryDirectory() as d:
            log, out = os.path.join(d, 'log'), os.path.join(d, 'o.cpp')
            with open(log, 'w') as f:
                f.write(''.join(f"/usr/bin/ld: x.o: undefined reference to `{s}'\n" for s in syms))
            rc = mb.stubs(list(names), log, out, ROOT)
            if rc == 0:
                main = ''.join(f'extern "C" void t{i}() __asm__("{s}");\n' for i, s in enumerate(syms)) + 'int main() { t0(); }\n'
                with open(os.path.join(d, 'm.cpp'), 'w') as f:
                    f.write(main)
                subprocess.run(['g++', '-o', d + '/m', out, d + '/m.cpp'], check=True)
                r = subprocess.run([d + '/m'], capture_output=True, text=True)
                return rc, r.returncode, r.stderr
            return rc, None, ''

    def test_a_stop_names_the_kernel(self):
        wide = symbol('template <int C, int D> void lnPlaneK(float*) ; void f() { lnPlaneK<384, 1>(nullptr); }')
        rc, code, err = self.stubs([wide])
        self.assertEqual((rc, code), (0, 1))
        self.assertIn('lnPlaneK<384, 1>', err)
        self.assertIn('--models="boltz2"', err)

    def test_a_form_this_build_should_have_is_an_error(self):
        kept = symbol('template <int C, int D> void lnPlaneK(float*) ; void f() { lnPlaneK<128, 1>(nullptr); }')
        self.assertEqual(self.stubs([kept])[0], 1)
        wide = symbol('template <int C, int D> void lnPlaneK(float*) ; void f() { lnPlaneK<384, 1>(nullptr); }')
        self.assertEqual(self.stubs([wide], ('opendde',))[0], 1)
        # Newly filtered families: loud stop when omitted, error when kept.
        tri = symbol('namespace tri90 { template <int A> void gin256K(int); } void f() { tri90::gin256K<4>(0); }')
        self.assertEqual(self.stubs([tri], ('boltz2',))[0], 0)
        self.assertEqual(self.stubs([tri], ('mol1',))[0], 0)
        self.assertEqual(self.stubs([tri], ('protenix2',))[0], 1)
        esm = symbol('namespace esm2 { template <bool B> void embedK(int); } void f() { esm2::embedK<false>(0); }')
        self.assertEqual(self.stubs([esm], ('boltz2',))[0], 0)
        self.assertEqual(self.stubs([esm], ('chai1',))[0], 1)
        msa = symbol('namespace msa80 { template <int C, bool D> void opmInWideK(int); } void f() { msa80::opmInWideK<128, false>(0); }')
        self.assertEqual(self.stubs([msa], ('boltz2',))[0], 0)
        self.assertEqual(self.stubs([msa], ('chai1',))[0], 0)
        self.assertEqual(self.stubs([msa], ('protenix2',))[0], 1)
        d64 = symbol('template <int D> void flashGridF32(int); void f() { flashGridF32<64>(0); }')
        self.assertEqual(self.stubs([d64], ('boltz2',))[0], 0)
        self.assertEqual(self.stubs([d64], ('protenix2',))[0], 0)
        self.assertEqual(self.stubs([d64], ('rosettafold3',))[0], 1)
        self.assertEqual(self.stubs([d64], ('chai1',))[0], 1)
        # Split Hopper D64 / D32-gated / wide-seer / d64-seer launchers.
        run64 = symbol('namespace fl90 { void tu_run64(int); } void f() { fl90::tu_run64(0); }')
        self.assertEqual(self.stubs([run64], ('boltz2',))[0], 0)
        self.assertEqual(self.stubs([run64], ('protenix2',))[0], 0)
        self.assertEqual(self.stubs([run64], ('rosettafold3',))[0], 1)
        g8_32 = symbol('namespace fl90 { void tu_runGated8_32(int); } void f() { fl90::tu_runGated8_32(0); }')
        self.assertEqual(self.stubs([g8_32], ('boltz2',))[0], 0)
        self.assertEqual(self.stubs([g8_32], ('rosettafold3',))[0], 0)
        self.assertEqual(self.stubs([g8_32], ('protenix2',))[0], 1)
        sw16 = symbol('namespace seer { void launchWide16MeanSelectorTU(int); } void f() { seer::launchWide16MeanSelectorTU(0); }')
        self.assertEqual(self.stubs([sw16], ('boltz2',))[0], 0)
        self.assertEqual(self.stubs([sw16], ('protenix2',))[0], 1)
        sd64 = symbol('namespace seer { void launchD64MeanSelectorTU(int); } void f() { seer::launchD64MeanSelectorTU(0); }')
        self.assertEqual(self.stubs([sd64], ('boltz2',))[0], 0)
        self.assertEqual(self.stubs([sd64], ('protenix2',))[0], 0)
        self.assertEqual(self.stubs([sd64], ('rosettafold3',))[0], 1)
        tw8 = symbol('namespace tokw8 { struct Job {}; void launch(const Job&, int, void*, bool); } void f() { tokw8::Job j; tokw8::launch(j, 0, nullptr, false); }')
        self.assertEqual(self.stubs([tw8], ('boltz2',))[0], 0)
        self.assertEqual(self.stubs([tw8], ('rosettafold3',))[0], 0)
        self.assertEqual(self.stubs([tw8], ('chai1',))[0], 0)
        self.assertEqual(self.stubs([tw8], ('protenix2',))[0], 1)
        self.assertEqual(self.stubs([tw8], ('openbind0',))[0], 1)
        # glu90_wide_tu.cu (wide pair / wide MSA), msapwa90_tu.cu (Cm==64), and fg2r64_* (D==64)
        gw_res = symbol('namespace glu90 { bool tu_launchResWide(int); } void f() { glu90::tu_launchResWide(0); }')
        gw_f8  = symbol('namespace glu90 { bool tu_launchFused8(int); } void f() { glu90::tu_launchFused8(0); }')
        gw_msa = symbol('namespace glu90 { void tu_launchMsaNorm(int); } void f() { glu90::tu_launchMsaNorm(0); }')
        gw_dn  = symbol('namespace glu90 { void tu_launchDown16H(int); } void f() { glu90::tu_launchDown16H(0); }')
        for sym in (gw_res, gw_f8, gw_msa, gw_dn):
            self.assertEqual(self.stubs([sym], ('boltz2',))[0], 0)
            self.assertEqual(self.stubs([sym], ('rosettafold3',))[0], 0)
            self.assertEqual(self.stubs([sym], ('mol1',))[0], 1)
            self.assertEqual(self.stubs([sym], ('protenix2',))[0], 1)
        mp64 = symbol('namespace mpwa90 { void tu_launchVg8(int); } void f() { mpwa90::tu_launchVg8(0); }')
        self.assertEqual(self.stubs([mp64], ('protenix2',))[0], 0)
        self.assertEqual(self.stubs([mp64], ('mol1',))[0], 0)
        self.assertEqual(self.stubs([mp64], ('intellifold2',))[0], 0)
        self.assertEqual(self.stubs([mp64], ('boltz2',))[0], 1)
        self.assertEqual(self.stubs([mp64], ('chai1',))[0], 1)
        fg_ada = symbol('namespace fg2r64_ada { void warm(); } void f() { fg2r64_ada::warm(); }')
        fg_s12 = symbol('namespace fg2r64_sm12 { void warm(); } void f() { fg2r64_sm12::warm(); }')
        fg_l2  = symbol('namespace fg2r64l2 { bool ready(); } void f() { fg2r64l2::ready(); }')
        for sym in (fg_ada, fg_s12, fg_l2):
            self.assertEqual(self.stubs([sym], ('boltz2',))[0], 0)
            self.assertEqual(self.stubs([sym], ('mol1',))[0], 0)
            self.assertEqual(self.stubs([sym], ('rosettafold3',))[0], 1)
            self.assertEqual(self.stubs([sym], ('chai1',))[0], 1)
            self.assertEqual(self.stubs([sym], ('intellifold2',))[0], 1)

    def test_an_unrelated_function_or_a_variable_is_an_error(self):
        self.assertEqual(self.stubs(['_Z13notOneOfThesev'])[0], 1)
        self.assertEqual(self.stubs(['_ZN6ginw903fooE'])[0], 1)
        # (glu256_80_tu.cu, left out, has a ready() of its own)
        self.assertEqual(self.stubs(['_ZN9glu256_805readyEv'])[0], 0)
        self.assertEqual(self.stubs(['_ZN14triin16_reg805readyEv'])[0], 1)
        self.assertEqual(self.stubs(['cublasLtCreate'])[0], 1)
        self.assertEqual(self.stubs([])[0], 1)


if __name__ == '__main__':
    unittest.main()
