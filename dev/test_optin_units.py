"""Source-layout regressions for the AF3 optional-unit filter. No toolkit needed."""
import tempfile
import unittest
from pathlib import Path

from optin_units import dormant


HEADER = """#pragma once
#ifndef LF_ROUTE
#define LF_ROUTE 0
#endif
#if LF_ROUTE
bool ready();
#endif
"""
UNIT = """#include "demo.h"
#if LF_ROUTE
#if defined(__CUDA_ARCH__)
__global__ void demo() {}
#else
bool ready() { return true; }
#endif
#endif
"""


class OptionalUnits(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.unit = Path(d.name) / 'demo_tu.cu'
        self.header = Path(d.name) / 'demo.h'
        self.unit.write_text(UNIT)
        self.header.write_text(HEADER)

    def test_opt_in(self):
        self.assertTrue(dormant(self.unit, set()))
        self.assertTrue(dormant(self.unit, {'LF_OTHER'}))
        self.assertFalse(dormant(self.unit, {'LF_ROUTE'}))

    def test_host_definition(self):
        for body in (UNIT + 'bool helper() { return true; }',
                     UNIT.rsplit('#endif', 1)[0] + '#else\nbool ready() { return false; }\n#endif',
                     UNIT.replace('#if LF_ROUTE', '#if LF_ROUTE || LF_OTHER')):
            self.unit.write_text(body)
            self.assertFalse(dormant(self.unit, set()))

    def test_header_change(self):
        for header in (HEADER.replace('ROUTE 0', 'ROUTE 1'),
                       HEADER.replace('ROUTE 0', 'ROUTE LF_OTHER'),
                       HEADER + 'int hostSymbol;',
                       HEADER + '#include "extra.h"',
                       HEADER.replace('bool ready();', '#else\nint hostSymbol;')):
            self.header.write_text(header)
            self.assertFalse(dormant(self.unit, set()))


    def test_repo_units(self):
        repo = Path(__file__).resolve().parent.parent
        triprod = repo / 'af3' / 'src' / 'triprod8w12_tu.cu'
        self.assertTrue(dormant(triprod, set()))
        self.assertFalse(dormant(triprod, {'LF_TRIPROD8_WIDE'}))
        af2_dormant = {u.name for u in (repo / 'af2' / 'src').glob('*_tu.cu') if dormant(u, set())}
        self.assertTrue({'af2_msa8_12_tu.cu', 'af2opm12_tu.cu', 'tc5af2tri_tu.cu'}.issubset(af2_dormant))


if __name__ == '__main__':
    unittest.main()
