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
        for k in mb.PAIR_ARG:
            self.assertIn(f'void {k}<', FORMS, k)

    def test_a_width_is_kept_or_cut(self):
        whole = FORMS.count('\n')
        self.assertEqual(mb.filter_forms(FORMS, mb.WIDE), FORMS)
        for m in mb.MODELS:
            kept = mb.filter_forms(FORMS, mb.widths([m]))
            self.assertLess(kept.count('\n'), whole, m)
            for w in mb.WIDE:
                self.assertEqual(f'void triangleOutK<{w},' in kept, w in mb.widths([m]), (m, w))
            self.assertIn('void triangleOutK<128,', kept)
            self.assertIn('void gridInK<', kept)

    def test_ofolds_parts_hold_nothing_else(self):
        for n in (8, 9):
            with open(os.path.join(ROOT, f'af3/src/kshard_forms/{n}.inc')) as f:
                forms = [l for l in f if l.startswith('template')]
            self.assertTrue(forms)
            self.assertFalse([l for l in forms if ' void ofo::' not in l])

    def test_two_models_keep_both(self):
        both = set(mb.filter_forms(FORMS, mb.widths(['mol1', 'opendde'])).splitlines())
        for m in ('mol1', 'opendde'):
            self.assertLessEqual(set(mb.filter_forms(FORMS, mb.widths([m])).splitlines()), both)
            self.assertLessEqual(set(mb.units(['mol1', 'opendde'])), set(mb.units([m])))

    def test_rosettafold3_keeps_its_templates_attention(self):
        self.assertNotIn('flash90_d64_2x2_tu.cu', mb.units(['rosettafold3']))
        self.assertIn('flash90_d64_2x2_tu.cu', mb.units(['boltz2']))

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
