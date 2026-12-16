"""CPU checks for splitting the AF3 driver from the Hopper kernels."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from dev.astra import split_build as sb


class SplitBuildTest(unittest.TestCase):
    def test_device_edit(self):
        for name, count in sb.HOT.items():
            src = (sb.ROOT / 'af3/src' / (name + '.cuh')).read_text()
            pos = src.index('{', src.index('__global__ void')) + 1
            header = sb.declarations(src, count)
            edit = src[:pos] + '\n  // changed kernel\n' + src[pos:]
            self.assertEqual(header, sb.declarations(edit, count))
            self.assertNotEqual(header, sb.declarations(src.replace('Params', 'ParamsNew'), count))
            with self.assertRaises(ValueError):
                sb.declarations(src, count + 1)

    def test_specializations(self):
        symbols = """
                 U void gout90::ring::goutTrans90K<false, false, false>(gout90::ring::Params)
                 U void fl90::flash90K<4, 3, __half>(fl90::Params)
                 U void tk90::tok90K<2, 3, 2, true>(tk90::Params)
                 U void glu90::lnPairE4K<256>(__nv_bfloat16 const*, float const*, float const*, unsigned char*, long long)
                 U void glu90::glu90Fp8K<false>(glu90::Params8)
"""
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            files = sb.prepare(work)
            with patch.object(sb, 'output', return_value=symbols):
                grid, tok, glu, ring = [p.read_text() for p in sb.units(work, files, 'af3.o', 'attention.o')]
            self.assertIn('const __grid_constant__ fl90::Params', grid)
            self.assertIn('const __grid_constant__ gout90::ring::Params', ring)
            self.assertNotIn('void packF16RingFoldK', ring)
            self.assertIn('diffpdl::depend()', tok)
            self.assertNotIn('void flash90K(', tok)
            self.assertIn('lnPairE4K<256>(__nv_bfloat16 const*', glu)
            self.assertIn('const __grid_constant__ glu90::Params8', glu)
            with patch.object(sb, 'output', return_value=''):
                with self.assertRaises(RuntimeError):
                    list(sb.units(work, files, 'af3.o', 'attention.o'))

    def test_column_overlay(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / 'cache'
            files = sb.prepare(work)
            driver = work / 'af3/src/goutring90.cuh'
            original = driver.read_bytes()
            kernel = files['goutring90']
            pos = kernel.index('{', kernel.index('void __launch_bounds__')) + 1
            (Path(tmp) / driver.name).write_text(kernel[:pos] + '\n  // edit\n' + kernel[pos:])
            changed = sb.prepare(work, Path(tmp))
            self.assertEqual(driver.read_bytes(), original)
            old, new = map(sb.device_sources, (files, changed))
            self.assertEqual([key for key in old if old[key] != new[key]], ['goutring90'])
            self.assertIn('void packF16RingFoldK', driver.read_text())
            self.assertIn('constexpr float HiddenScale', new['goutring90'])

    def test_overlay(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / 'cache'
            overlay = Path(tmp) / 'headers'
            overlay.mkdir()
            files = sb.prepare(work)
            driver = work / 'af3/src/flash90.cuh'
            original = driver.read_bytes()
            grid = files['flash90']
            pos = grid.index('{', grid.index('__global__ void')) + 1
            (overlay / 'flash90.cuh').write_text(grid[:pos] + '\n  __syncwarp();\n' + grid[pos:])
            changed = sb.prepare(work, overlay)
            self.assertEqual(driver.read_bytes(), original)
            old, new = map(sb.device_sources, (files, changed))
            self.assertEqual([name for name in old if old[name] != new[name]], ['flash90'])
            (overlay / 'unknown.cuh').touch()
            with self.assertRaises(ValueError):
                sb.prepare(work, overlay)

    def test_attention_dispatch_edit(self):
        symbols = """
                 U void fl90::run<__half, 32>(__half const*, __half const*, int, __half*, int, int, unsigned long, float, float const*, unsigned long, unsigned long)
                 U void tk90::run<true>(__half const*, __half const*, int, __half*, int, int, unsigned long, float, float const*)
"""
        with tempfile.TemporaryDirectory() as tmp:
            files = sb.prepare(Path(tmp))
            source = sb.launch_source(files, symbols)
            self.assertIn('template void tk90::run<true>', source)
            self.assertIn('template void fl90::run<__half, 32>', source)
            for name in ('flash90', 'tok90'):
                text = files[name]
                i = text.index('{', text.index('void runR(')) + 1
                edit = text[:i] + '\n  // changed dispatch\n' + text[i:]
                self.assertEqual(sb.driver_header(name, text), sb.driver_header(name, edit))
                changed = dict(files, **{name: edit})
                self.assertNotEqual(source, sb.launch_source(changed, symbols))
                self.assertEqual(sb.device_sources(files), sb.device_sources(changed))

    def test_contraction_launchers(self):
        symbols = """
                 U void tc272::contract<208, true>(int, float, void const*, void const*, __nv_bfloat16*, int)
                 U void tc272bf::contract<128>(int, float, void const*, void const*, __nv_bfloat16*)
                 U void tc528::contract<400>(int, int, float, void const*, void const*, __nv_bfloat16*)
"""
        with tempfile.TemporaryDirectory() as tmp:
            files = sb.prepare(Path(tmp))
            source = sb.contraction_source(files, symbols)
            self.assertIn('template void tc272::contract<208, true>', source)
            self.assertIn('template void tc272bf::contract<128>', source)
            self.assertIn('template void tc528::contract<400>', source)
            self.assertNotIn('tri90::smCount', source)
            self.assertEqual(source.count('contractK(const __grid_constant__ Params p)'), len(sb.CONTRACTIONS))
            for name in sb.CONTRACTIONS:
                text = files[name]
                header = sb.driver_header(name, text)
                self.assertIn('struct Params', header)
                self.assertNotIn('contractK', header)
                for marker in ('__global__ void', 'inline void contract('):
                    i = text.index('{', text.index(marker)) + 1
                    edit = text[:i] + '\n  // test edit\n' + text[i:]
                    self.assertEqual(header, sb.driver_header(name, edit))
                    changed = dict(files, **{name: edit})
                    self.assertNotEqual(source, sb.contraction_source(changed, symbols))
                with self.assertRaises(RuntimeError):
                    sb.contraction_source(files, symbols.replace(name, 'missing'))
