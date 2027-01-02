#!/usr/bin/env python3
"""Small source-only fixtures for dev/host_cut.py. No CUDA tools needed."""
from pathlib import Path
import tempfile
import unittest

import host_cut


class CutTests(unittest.TestCase):
    def cut(self, text, *headers):
        result = host_cut.cut(text, host_cut.device_macros([text, *headers]))
        self.assertEqual(text.count('\n'), result.count('\n'))
        return result

    def test_brace_in_one_branch(self):
        src = ('#if A\ninline void f(int* p, int n) {\n#else\ninline void f(int* p) {\n#endif\n#if A\n  if (!p) {\n    p = get();\n#else\n'
               '  p = get();\n#endif\n    use(p);\n#if A\n  }\n#endif\n  for (int i = 0; i < 4; i++) {\n    use(p + i);\n  }\n}\nint after;\n')
        got = self.cut(src)
        self.assertNotIn('use', got)
        self.assertNotIn('for', got)
        self.assertEqual([l for l in got.split('\n') if l.strip()],
                         ['#if A', 'inline void f(int* p, int n) ;', '#else', 'inline void f(int* p) ;', '#endif', 'int after;'])

    def test_only_definition_stays(self):
        src = '#if LF_KSHARD == 6\nconst float* table() { return symbol(T); }\n#else\nconst float* table();\n#endif\n'
        self.assertEqual(self.cut(src), src)

    def test_one_line_without_a_call_stays(self):
        src = 'inline FILE* err() { return stderr; }\ninline int two() { return one() + one(); }\n'
        self.assertEqual(self.cut(src), src[:src.index('inline int two')] + 'inline int two() ;\n')

    def test_device_aliases_across_headers(self):
        header = ('#define ATTR DEV\n#define DEV __device__\n'
                  '#define GL(x) __global__ \\\n __launch_bounds__(x)\n'
                  '#define EXPORT GL\n#define CYCLE D\n#define D CYCLE\n')
        src = ('ATTR inline int add(int a) { return a + 1; }\n'
               'EXPORT(32) void copy(int* p) { *p = add(1); }\n'
               'inline int host(int a) { return add(a); }\n')
        self.assertEqual(self.cut(src, header), src[:src.index('inline int host')] + 'inline int host(int a) ;\n')

    def test_multiline_host_body_and_namespace(self):
        src = ('namespace demo {\n'
               'inline void host(int i = int{0}) {\n'
               '  const char *s = R"tag(})tag"; /* { */\n'
               '  if (i) { /* } */ }\n'
               '}\n'
               '__global__ void kernel() { }\n}\n')
        changed = self.cut(src)
        self.assertIn('inline void host(int i = int{0}) ;\n', changed)
        self.assertNotIn('R"tag', changed)
        self.assertEqual(src.splitlines()[5:], changed.splitlines()[5:])

    def test_keep_required_definitions(self):
        src = ('constexpr int n() { return 1; }\n'
               'auto deduced() { return n(); }\n'
               'struct A { int g() { return 1; } int f(); };\n'
               'int A::f() { return n(); }\n'
               'template <class T> T small(T x) { return x; }\n'
               '__host__ __device__ inline void both() { }\n')
        self.assertEqual(src, self.cut(src))

    def test_body_defines_and_conditional_includes(self):
        src = ('inline void host() {\n#if USE\n#define TILE 4\n#else\n'
               '#define TILE 8\n#endif\n int unused = TILE;\n}\n')
        changed = self.cut(src)
        self.assertIn('#if USE\n#define TILE 4\n#else\n#define TILE 8\n#endif', changed)
        self.assertNotIn('unused', changed)
        inc = 'inline void host() {\n#include "macros.inc"\n}\n'
        self.assertEqual(inc, self.cut(inc))
        dual = ('#if USE\ninline void first() {\n#else\ninline void second() {\n#endif\n'
                '#define TILE 8\n}\n')
        self.assertEqual(dual, self.cut(dual))

    def test_copy_ownership(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / 'cut'
            source = root / 'driver.cu'
            source.write_text('driver')
            with self.assertRaises(ValueError):
                host_cut.prepare_copy(root, root, ['driver.cu'])
            with self.assertRaises(ValueError):
                host_cut.prepare_copy(out, root, ['driver.cu'])
            self.assertEqual(source.read_text(), 'driver')
            out.mkdir()
            note = out / 'note.txt'
            note.write_text('keep')
            with self.assertRaises(ValueError):
                host_cut.prepare_copy(root, out, ['driver.cu'])
            self.assertEqual(note.read_text(), 'keep')

    def test_forget_only_previous_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / 'cut'
            host_cut.prepare_copy(root, out, ['old.cuh', 'driver.cu'])
            for name in ['old.cuh', 'driver.cu', 'extra.h']:
                (out / name).write_text(name)
            host_cut.prepare_copy(root, out, ['driver.cu'])
            self.assertFalse((out / 'old.cuh').exists())
            self.assertEqual((out / 'driver.cu').read_text(), 'driver.cu')
            self.assertEqual((out / 'extra.h').read_text(), 'extra.h')
            with self.assertRaises(ValueError):
                host_cut.prepare_copy(root, out, ['driver.cu', 'extra.h'])

    def test_changed_text_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / 'test.cuh'
            dst = Path(tmp) / 'out/test.cuh'
            src.write_text('inline void host() { f(1); }\n')
            job = (str(src), str(dst), {'__global__', '__device__'})
            host_cut.one(job)
            before = dst.stat()
            src.write_text('inline void host() { f(2); }\n')
            host_cut.one(job)
            self.assertEqual(dst.read_text(), 'inline void host() ;\n')
            self.assertEqual((before.st_ino, before.st_mtime_ns),
                             (dst.stat().st_ino, dst.stat().st_mtime_ns))
            src.write_text('__global__ void kernel() { int x = 2; }\n')
            host_cut.one(job)
            self.assertEqual(dst.read_text(), src.read_text())

    def test_cut_host_with_conditional_params(self):
        src = (
            'inline bool foo(int a\n'
            '#if FLAG_A && \\\n'
            '    FLAG_B\n'
            ', int b = 0\n'
            '#else\n'
            ', int c = 1\n'
            '#endif\n'
            ') {\n'
            '  call(a);\n'
            '  return true;\n'
            '}\n'
        )
        out = self.cut(src)
        self.assertNotIn('call(a)', out)
        self.assertIn('#if FLAG_A && \\\n    FLAG_B\n, int b = 0\n#else\n, int c = 1\n#endif\n) ;', out)
        # Conditional __device__ macro inside header must still exclude the cut.
        dev = (
            'inline void bar(int a\n'
            '#if USE_DEV\n'
            ', __device__ int* p\n'
            '#endif\n'
            ') {\n'
            '  call(a);\n'
            '}\n'
        )
        self.assertEqual(dev, self.cut(dev))

    def test_half_guard_and_forms(self):
        src = (
            '__global__ void plainK(int n)\n#if LF_OWN(0)\n{ int x = n; }\n#else\n;\n#endif\n'
            'template <int T> __global__ void tmplK(int n) { int x = T + n; }\n'
            'static __global__ void touchK() {}\n'
        )
        out = host_cut.cut(src, {'__global__', '__device__'}, half_guard=True)
        self.assertIn('#if !defined(LF_KSHARD_HALF) || LF_KSHARD_HALF == 1\n{ int x = n; }\n#else\n;\n#endif', out)
        self.assertNotIn('LF_KSHARD_HALF == 1\n{ int x = T + n; }', out)
        self.assertNotIn('LF_KSHARD_HALF == 1\n{}', out)
        inc = '// header\n' + ''.join(f'template __global__ void k<{i}>();\n' for i in range(5))
        s2 = host_cut.split_kshard_forms(inc, 2)
        self.assertIn('#if !defined(LF_KSHARD_HALF)\n' + inc.rstrip('\n') + '\n#elif LF_KSHARD_HALF == 1', s2)
        self.assertIn('#elif LF_KSHARD_HALF == 2', s2)
        # Partition is disjoint and covers every form (1 in unhalved branch + 1 in h1/h2).
        for i in range(5):
            self.assertEqual(s2.count(f'void k<{i}>();'), 2)
        # Balanced #if ... #endif blocks stay intact inside one half; stray directives bail out.
        guarded = '// header\n#if FLAG\ntemplate __global__ void k<0>();\n#endif\ntemplate __global__ void k<1>();\n'
        sg = host_cut.split_kshard_forms(guarded, 2)
        self.assertIn('#elif LF_KSHARD_HALF == 1', sg)
        self.assertIn('#elif LF_KSHARD_HALF == 2', sg)
        self.assertEqual(sg.count('void k<0>();'), 2)
        self.assertEqual(sg.count('void k<1>();'), 2)
        self.assertEqual(sg.count('#if FLAG'), 2)
        unbalanced = '// header\n#if FLAG\ntemplate __global__ void k<0>();\ntemplate __global__ void k<1>();\n'
        self.assertEqual(host_cut.split_kshard_forms(unbalanced, 2), unbalanced)

    def test_cut_after_conditional_open_paren(self):
        src = (
            '__global__ void\n'
            '#if OPT\n'
            'kern(int a,\n'
            '#else\n'
            'kern(float a,\n'
            '#endif\n'
            '     int b) { int x = b; }\n'
            'inline void hostAfter() {\n'
            '  call(1);\n'
            '}\n'
        )
        out = self.cut(src)
        self.assertIn('int x = b;', out)
        self.assertNotIn('call(1)', out)

    def test_head_in_both_branches_with_brace_default(self):
        src = ('#if FLAG\ninline void foo(int a, const F& f = {}, int b = 0) {\n#else\n'
               'inline void foo(int a, const F& f = {}) {\n#endif\n  call(a);\n}\ninline void after() { other(); }\n')
        out = self.cut(src)
        self.assertTrue(out.startswith(src[:src.index('inline void after')]))      # left whole, both heads
        self.assertNotIn('other()', out)

    def test_warm_cache_skips_unchanged_and_rebuilds_edited(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'repo'
            out = Path(tmp) / 'cut'
            (root / 'af3' / 'src').mkdir(parents=True)
            hdr = root / 'af3' / 'src' / 'h.cuh'
            hdr.write_text('inline void h() {\n  f(1);\n}\n')
            host_cut.main(str(root), str(out))
            cut_hdr = out / 'af3' / 'src' / 'h.cuh'
            self.assertTrue((out / '.host-cut-cache.json').is_file())
            self.assertNotIn('f(1)', cut_hdr.read_text())
            before = cut_hdr.stat()
            host_cut.main(str(root), str(out))
            self.assertEqual((before.st_ino, before.st_mtime_ns),
                             (cut_hdr.stat().st_ino, cut_hdr.stat().st_mtime_ns))
            hdr.write_text('__global__ void k() {\n  g(2);\n}\n')
            host_cut.main(str(root), str(out))
            self.assertIn('g(2)', cut_hdr.read_text())


if __name__ == '__main__':
    unittest.main()
