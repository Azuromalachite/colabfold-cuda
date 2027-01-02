"""Pure-CPU regression tests for dev/check_ddeproj89.py."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest import mock

SCRIPT_PATH = Path(__file__).resolve().parent / 'check_ddeproj89.py'


def _load_mod():
    spec = importlib.util.spec_from_file_location('check_ddeproj89_under_test', SCRIPT_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestCheckDdeproj89Validation(unittest.TestCase):
    def test_check_dispatch_rejects_unknown_mode_empty_trace_and_missing_columns(self):
        mod = _load_mod()
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)

            # Unknown mode must raise ValueError even before opening any trace.
            with self.assertRaises(ValueError):
                mod.check_dispatch(tdp / 'missing.tsv', 'bogus')

            # Empty trace must raise RuntimeError (not StopIteration).
            empty = tdp / 'empty.tsv'
            empty.write_text('', encoding='utf-8')
            with self.assertRaises(RuntimeError):
                mod.check_dispatch(empty, 'off')

            # Missing kernel column must raise RuntimeError (not KeyError).
            no_kernel = tdp / 'no_kernel.tsv'
            no_kernel.write_text('# header\nstream\tgraph\n0\t0\n', encoding='utf-8')
            with self.assertRaises(RuntimeError):
                mod.check_dispatch(no_kernel, 'off')

            # Missing graph column in graph mode must raise RuntimeError (not KeyError).
            no_graph = tdp / 'no_graph.tsv'
            no_graph.write_text(
                '# header\nkernel\n'
                'ddeproj89::project<(ddeproj89::Kind)0>\n'
                'ddeproj89::project<(ddeproj89::Kind)1>\n',
                encoding='utf-8',
            )
            with self.assertRaises(RuntimeError):
                mod.check_dispatch(no_graph, 'graph')

            # Truncated row (missing tab -> None column value) must raise RuntimeError (not TypeError).
            truncated = tdp / 'truncated.tsv'
            truncated.write_text(
                '# header\nstream\tkernel\tgraph\n'
                '0\n',
                encoding='utf-8',
            )
            with self.assertRaises(RuntimeError):
                mod.check_dispatch(truncated, 'off')

    def test_check_tail_rejects_missing_marker_missing_next_kernel_and_bad_grid_x(self):
        mod = _load_mod()

        # Missing contactBinsK marker must raise RuntimeError (not StopIteration).
        with self.assertRaises(RuntimeError):
            mod.check_tail([{'kernel': 'otherK', 'grid_x': '1', 'stream': '0'}], parent=True)

        # Malformed grid_x must raise RuntimeError (not ValueError).
        bad_grid = [
            {'kernel': 'ddeproj89::project<(ddeproj89::Kind)2>', 'grid_x': 'not_an_int', 'stream': '0'},
            {'kernel': 'contactBinsK', 'grid_x': '1', 'stream': '0'},
        ]
        with self.assertRaises(RuntimeError):
            mod.check_tail(bad_grid, parent=False)

        # Missing grid_x column must raise RuntimeError (not KeyError).
        missing_grid = [
            {'kernel': 'layerNormK<__nv_bfloat16, __half, 384>', 'stream': '0'},
            {'kernel': 'contactBinsK', 'stream': '0'},
        ]
        with self.assertRaises(RuntimeError):
            mod.check_tail(missing_grid, parent=True)

        # Missing subsequent kernel on same stream after layerNormK must raise RuntimeError (not StopIteration).
        ln_grid = str((22 * 1030 + 7) // 8)
        no_gemm = [
            {'kernel': 'layerNormK<__nv_bfloat16, __half, 384>', 'grid_x': ln_grid, 'stream': '7'},
            {'kernel': 'otherStreamGemm', 'grid_x': '1', 'grid_y': '1', 'grid_z': '1', 'stream': '8'},
            {'kernel': 'contactBinsK', 'grid_x': '1', 'stream': '0'},
        ]
        with self.assertRaises(RuntimeError):
            mod.check_tail(no_gemm, parent=True)

    def test_output_mismatch_reports_dispatch_before_trace_cleanup(self):
        mod = _load_mod()

        def fold(exe, bundle, inputs, dest, flags, trace):
            dest.mkdir()
            rows = ['# header', 'kernel\tgrid_x']
            if dest.name == 'candidate':
                rows.extend(f'ddeproj89::project<(ddeproj89::Kind){kind}>\t{grid}'
                            for kind, grid in launches)
            (dest / 'trace.tsv').write_text('\n'.join(rows) + '\n')
            return {'f0.cif': dest.name}

        launches = [(0, 1), (1, 1), (2, 1826), (2, 1826), (2, 1035), (3, 1035)]
        args = ['--parent=p', '--candidate=c', '--bundle=b', '--case=both=input']
        with mock.patch.object(mod, 'fold', fold):
            with self.assertRaisesRegex(RuntimeError, 'output files differ.*f0.cif') as err:
                mod.main(args)
            self.assertIn('candidate Kind 2', str(err.exception))
            self.assertIn('1826 x2', str(err.exception))
            self.assertIn('1035 x1', str(err.exception))

            launches.pop()
            with self.assertRaisesRegex(RuntimeError, 'output files differ.*f0.cif') as err:
                mod.main(args)
            self.assertIn('expected', str(err.exception))

    def test_main_prevalidates_cases_before_launching_folds(self):
        mod = _load_mod()
        base = ['--parent', 'p', '--candidate', 'c', '--bundle', 'b']
        bad_cases = [
            ['--case', 'off=dir1', '--case', 'missing_equals'],
            ['--case', 'off=dir1', '--case', 'unknown_mode=dir2'],
            ['--case', 'off='],
        ]
        for extra in bad_cases:
            with self.subTest(extra=extra):
                with mock.patch.object(mod, 'fold') as fold_mock:
                    with self.assertRaises(SystemExit) as cm:
                        mod.main(base + extra)
                self.assertEqual(cm.exception.code, 2)
                self.assertEqual(fold_mock.call_count, 0)


if __name__ == '__main__':
    unittest.main()
