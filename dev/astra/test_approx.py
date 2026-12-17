"""Portable CLI conflict checks without a CUDA runtime."""
import unittest

from dev.astra.approx import explicit_conflict


class ApproxTest(unittest.TestCase):
    def test_flag_order(self):
        for diagnostic in ("--approx and --exact cannot be combined",
                           "Error: --exact and --approx cannot be combined (give one)"):
            self.assertTrue(explicit_conflict(1, diagnostic))
            self.assertFalse(explicit_conflict(0, diagnostic))
            self.assertFalse(explicit_conflict(-9, diagnostic))

    def test_unrelated_errors(self):
        for diagnostic in ("usage: [--approx|--exact]", "unknown flag --approx, try --exact",
                           "--exact and --fast conflict", "--approx conflicts with --fast",
                           "--approx and --fast conflict\nusage: --exact"):
            self.assertFalse(explicit_conflict(1, diagnostic))
