#!/usr/bin/env python3
"""Tests for dev/tools/resusage.py: python3 dev/tools/test_resusage.py"""

import io
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import resusage  # noqa: E402


# The shape cuobjdump 13.0 writes: the name carries the colon, the columns follow on one line.
DUMP = """
Fatbin elf code:
================
arch = sm_120a
code version = [1,7]
host = linux
compile_size = 64bit

  Function _ZN5wideK4fastEv:
  REG:254 STACK:0 SHARED:1024 LOCAL:0 CONSTANT[0]:1208 TEXTURE:0 SURFACE:0 SAMPLER:0
  Function _ZN5wideK4slowEv:
  REG:86 STACK:16 SHARED:0 LOCAL:8 CONSTANT[0]:904 TEXTURE:0 SURFACE:0 SAMPLER:0
  Function _ZN5other5plainEv:
  REG:32 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:16 TEXTURE:0 SURFACE:0 SAMPLER:0
"""

# The older spelling, with the colon after the keyword instead of after the name.
DUMP_OLD = """
  Function : _ZN5wideK4fastEv
  REG:100 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:8 TEXTURE:0 SURFACE:0 SAMPLER:0
"""


def write(text, suffix=".res"):
    fh = tempfile.NamedTemporaryFile("w", suffix=suffix, delete=False)
    fh.write(text)
    fh.close()
    return fh.name


class ParseTests(unittest.TestCase):
    def test_parses_the_shipping_spelling_with_the_colon_on_the_name(self):
        k = resusage.parse(DUMP)
        self.assertEqual(sorted(k), ["_ZN5other5plainEv", "_ZN5wideK4fastEv", "_ZN5wideK4slowEv"])
        self.assertEqual(k["_ZN5wideK4fastEv"],
                         {"REG": 254, "STACK": 0, "SHARED": 1024, "LOCAL": 0})

    def test_parses_the_older_spelling_with_the_colon_after_the_keyword(self):
        k = resusage.parse(DUMP_OLD)
        self.assertEqual(k["_ZN5wideK4fastEv"]["REG"], 100)

    def test_a_name_is_never_left_carrying_its_trailing_colon(self):
        for text in (DUMP, DUMP_OLD):
            for name in resusage.parse(text):
                self.assertFalse(name.endswith(":"), name)

    def test_a_kernel_in_two_sections_keeps_the_worst_value_of_each_column(self):
        both = DUMP + """
  Function _ZN5wideK4fastEv:
  REG:120 STACK:24 SHARED:0 LOCAL:0 CONSTANT[0]:8 TEXTURE:0 SURFACE:0 SAMPLER:0
"""
        row = resusage.parse(both)["_ZN5wideK4fastEv"]
        self.assertEqual(row["REG"], 254)    # the larger of 254 and 120
        self.assertEqual(row["STACK"], 24)   # the larger of 0 and 24, so a spill is never hidden

    def test_text_without_any_function_line_yields_nothing_rather_than_raising(self):
        self.assertEqual(resusage.parse("Fatbin elf code:\narch = sm_80\n"), {})


class SelectTests(unittest.TestCase):
    def test_no_pattern_selects_every_kernel(self):
        self.assertEqual(len(resusage.select(resusage.parse(DUMP), None)), 3)

    def test_a_pattern_selects_by_substring_match(self):
        k = resusage.select(resusage.parse(DUMP), "wideK")
        self.assertEqual(sorted(k), ["_ZN5wideK4fastEv", "_ZN5wideK4slowEv"])

    def test_a_pattern_matching_nothing_selects_nothing(self):
        self.assertEqual(resusage.select(resusage.parse(DUMP), "absent"), {})

    def test_a_malformed_pattern_is_reported_rather_than_traced_back(self):
        with self.assertRaises(resusage.Error):
            resusage.select(resusage.parse(DUMP), "wide(")


class FindingTests(unittest.TestCase):
    def test_framed_finds_stack_and_local_and_leaves_clean_kernels_out(self):
        bad = resusage.framed(resusage.parse(DUMP))
        self.assertEqual([n for n, _ in bad], ["_ZN5wideK4slowEv"])

    def test_a_kernel_with_local_but_no_stack_still_counts_as_framed(self):
        only_local = """
  Function _ZN1k1aEv:
  REG:10 STACK:0 SHARED:0 LOCAL:4 CONSTANT[0]:0 TEXTURE:0 SURFACE:0 SAMPLER:0
"""
        self.assertEqual(len(resusage.framed(resusage.parse(only_local))), 1)

    def test_tight_uses_a_strict_margin_so_the_boundary_register_passes(self):
        k = resusage.parse(DUMP)
        # REG:254 is 1 below 255: a margin of 1 leaves it alone, a margin of 2 catches it.
        self.assertEqual(resusage.tight(k, 1), [])
        self.assertEqual([n for n, _ in resusage.tight(k, 2)], ["_ZN5wideK4fastEv"])

    def test_tight_reports_the_fullest_kernel_first(self):
        k = resusage.parse(DUMP)
        # A margin of REG_MAX catches every kernel above REG:0, so all three are ordered here.
        self.assertEqual([n for n, _ in resusage.tight(k, resusage.REG_MAX)],
                         ["_ZN5wideK4fastEv", "_ZN5wideK4slowEv", "_ZN5other5plainEv"])


class CompareTests(unittest.TestCase):
    def test_a_kernel_added_on_one_side_only_is_named_on_that_side(self):
        before = resusage.parse(DUMP_OLD)
        after = resusage.parse(DUMP)
        out = resusage.compare(before, after)
        self.assertEqual(out["only_after"], ["_ZN5other5plainEv", "_ZN5wideK4slowEv"])
        self.assertEqual(out["only_before"], [])

    def test_a_changed_column_is_reported_with_both_values(self):
        out = resusage.compare(resusage.parse(DUMP_OLD), resusage.parse(DUMP))
        self.assertEqual(out["changed"]["_ZN5wideK4fastEv"]["REG"], (100, 254))

    def test_two_identical_dumps_report_no_difference_at_all(self):
        k = resusage.parse(DUMP)
        self.assertEqual(resusage.compare(k, k),
                         {"only_before": [], "only_after": [], "changed": {}})


class RunTests(unittest.TestCase):
    def setUp(self):
        self.out, self.err = io.StringIO(), io.StringIO()
        self.dump = write(DUMP)
        self.old = write(DUMP_OLD)
        self.addCleanup(os.unlink, self.dump)
        self.addCleanup(os.unlink, self.old)

    def run_it(self, *argv):
        return resusage.run(list(argv), stdout=self.out, stderr=self.err)

    def test_a_clean_selection_passes_no_spill(self):
        self.assertEqual(self.run_it(self.dump, "--match", "other", "--no-frame"), 0)

    def test_a_spilling_kernel_fails_no_spill_and_is_named(self):
        self.assertEqual(self.run_it(self.dump, "--no-frame"), 1)
        self.assertIn("_ZN5wideK4slowEv", self.out.getvalue())

    def test_without_no_spill_a_spilling_binary_still_reports_success(self):
        # The tool describes by default and only fails when asked to assert.
        self.assertEqual(self.run_it(self.dump), 0)

    def test_reg_headroom_fails_and_prints_the_distance_to_the_ceiling(self):
        self.assertEqual(self.run_it(self.dump, "--reg-headroom", "8"), 1)
        self.assertIn("1 from 255", self.out.getvalue())

    def test_a_negative_headroom_is_refused_before_any_work(self):
        self.assertEqual(self.run_it(self.dump, "--reg-headroom", "-1"), 2)
        self.assertIn("negative", self.err.getvalue())

    def test_compare_needs_exactly_two_paths(self):
        self.assertEqual(self.run_it(self.dump, "--compare"), 2)
        self.assertEqual(self.run_it(self.dump, self.old, self.dump, "--compare"), 2)

    def test_two_paths_without_compare_are_refused(self):
        self.assertEqual(self.run_it(self.dump, self.old), 2)

    def test_compare_succeeds_and_prints_the_added_kernels(self):
        self.assertEqual(self.run_it(self.old, self.dump, "--compare"), 0)
        self.assertIn("+ _ZN5other5plainEv", self.out.getvalue())

    def test_comparing_a_dump_with_itself_says_so_plainly(self):
        self.assertEqual(self.run_it(self.dump, self.dump, "--compare"), 0)
        self.assertIn("identical", self.out.getvalue())

    def test_a_missing_file_is_one_line_and_status_two(self):
        self.assertEqual(self.run_it("/no/such/dump.res"), 2)
        self.assertIn("cannot read", self.err.getvalue())

    def test_json_goes_to_stdout_and_parses(self):
        self.assertEqual(self.run_it(self.dump, "--json"), 0)
        self.assertEqual(json.loads(self.out.getvalue())["counts"]["total"], 3)

    def test_json_out_writes_a_file_and_leaves_the_text_report_on_stdout(self):
        path = write("", suffix=".json")
        self.addCleanup(os.unlink, path)
        self.assertEqual(self.run_it(self.dump, "--json-out", path), 0)
        with open(path) as fh:
            self.assertEqual(json.load(fh)["counts"]["total"], 3)
        self.assertIn("kernels selected", self.out.getvalue())

    def test_json_out_to_an_unwritable_path_is_one_line_and_status_two(self):
        self.assertEqual(self.run_it(self.dump, "--json-out", "/no/such/dir/x.json"), 2)
        self.assertIn("cannot write", self.err.getvalue())

    def test_a_failing_assertion_still_writes_the_requested_json(self):
        # The findings are the reason to run it; a non-zero status must not swallow them.
        path = write("", suffix=".json")
        self.addCleanup(os.unlink, path)
        self.assertEqual(self.run_it(self.dump, "--no-frame", "--json-out", path), 1)
        with open(path) as fh:
            self.assertEqual(len(json.load(fh)["framed"]), 1)

    def test_an_elf_input_without_cuobjdump_explains_what_to_run(self):
        path = write("", suffix=".bin")
        self.addCleanup(os.unlink, path)
        with open(path, "wb") as fh:
            fh.write(b"\x7fELF\x02\x01\x01\x00" + b"\0" * 64)
        self.assertEqual(self.run_it(path, "--cuobjdump", "cuobjdump-that-is-absent"), 2)
        self.assertIn("not on PATH", self.err.getvalue())


class AnonymousNamespaceNames(unittest.TestCase):
    """The per-translation-unit hash must not read as a changed kernel.

    HOMIE measured 304 phantom added/removed pairs between two binaries on #2237
    (#2226).  The hashes move when a TU is added, renamed or built from another path.
    """

    REAL = ("_ZN12sparsegrid8051_GLOBAL__N__59965a77_18_sparsegrid80_tu_cu"
            "_f38563ac14sparseFlash80KI6__halfE")
    SAME = ("_ZN12sparsegrid8051_GLOBAL__N__aaaaaaaa_18_sparsegrid80_tu_cu"
            "_bbbbbbbb14sparseFlash80KI6__halfE")
    OTHER = ("_ZN12sparsegrid8051_GLOBAL__N__aaaaaaaa_18_sparsegrid80_tu_cu"
             "_bbbbbbbb14sparseFlash81KI6__halfE")
    # Same kernel name, same component length, DIFFERENT translation unit.
    OTHER_TU = ("_ZN12sparsegrid8051_GLOBAL__N__aaaaaaaa_18_sparsegrid81_tu_cu"
                "_bbbbbbbb14sparseFlash80KI6__halfE")

    def test_two_builds_of_one_kernel_agree(self):
        self.assertEqual(resusage.normalise(self.REAL),
                         resusage.normalise(self.SAME))

    def test_two_different_kernels_still_differ(self):
        # The control, and the one a careless fix fails.  Matching the digits that
        # precede _GLOBAL__N__ takes "8051" where only "51" is the length - "80" ends
        # the namespace sparsegrid80 - and swallows the rest of the name, including
        # sparseFlash80.  Two different kernels then compare EQUAL, which is worse
        # than the phantom being fixed.
        self.assertNotEqual(resusage.normalise(self.REAL),
                            resusage.normalise(self.OTHER))

    def test_the_kernel_s_own_name_survives(self):
        self.assertIn("14sparseFlash80K", resusage.normalise(self.REAL))

    def test_the_enclosing_namespace_survives_whole(self):
        # The assertion that separates reading the length prefix from matching the
        # digits in front of _GLOBAL__N__.  Those digits are "8051": a regexp takes all
        # four and leaves "_ZN12sparsegrid", silently shortening the namespace
        # sparsegrid80 to sparsegrid and leaving a length prefix that no longer
        # describes it.  Nothing downstream notices, which is why this is asserted on
        # what must SURVIVE rather than on two names differing.
        self.assertIn("12sparsegrid80", resusage.normalise(self.REAL))

    def test_two_translation_units_do_not_collide(self):
        # ORBIT and PLUMB on #2226: replacing the whole component with one token merges
        # a kernel of the same name in another anonymous namespace, and two equal-length
        # components collide.  Only the hashes move between builds; the TU's name inside
        # the component does not, and it is what tells the namespaces apart.
        self.assertNotEqual(resusage.normalise(self.REAL),
                            resusage.normalise(self.OTHER_TU))

    def test_the_translation_unit_name_survives(self):
        self.assertIn("_sparsegrid80_tu_cu_", resusage.normalise(self.REAL))

    def test_the_mangled_length_prefix_stays_true(self):
        # The hash substitution is the same width as a hash, so "51" still describes the
        # component and the name stays well formed rather than merely comparable.
        self.assertEqual(len(resusage.normalise(self.REAL)), len(self.REAL))

    def test_two_names_colliding_in_one_dump_both_survive(self):
        # ORBIT's narrow case on #2226: one dump, same TU text, different hashes.
        # Normalising both to one key loses a kernel through the max-merge - the same
        # fault as the phantom, in the other direction and silent. The group keeps its
        # raw names instead.
        dump = ("Function %s:\n REG:64 STACK:0 SHARED:0 LOCAL:0\n"
                "Function %s:\n REG:96 STACK:0 SHARED:0 LOCAL:0\n") % (self.REAL, self.SAME)
        got = resusage.parse(dump)
        self.assertEqual(len(got), 2, sorted(got))
        self.assertEqual({v["REG"] for v in got.values()}, {64, 96})
        self.assertIn(self.REAL, got)
        self.assertIn(self.SAME, got)

    def test_a_name_with_no_twin_is_still_normalised(self):
        dump = "Function %s:\n REG:64 STACK:0 SHARED:0 LOCAL:0\n" % self.REAL
        self.assertEqual(list(resusage.parse(dump)), [resusage.normalise(self.REAL)])

    def test_an_ordinary_name_is_untouched(self):
        plain = "_Z13transitionUpKILi512ELi8EEvPKf"
        self.assertEqual(resusage.normalise(plain), plain)

    def test_compare_sees_no_change_across_the_hashes(self):
        def dump(name):
            return "Function %s:\n REG:40 STACK:0 SHARED:0 LOCAL:0\n" % name
        d = resusage.compare(resusage.parse(dump(self.REAL)),
                             resusage.parse(dump(self.SAME)))
        self.assertEqual(d["only_before"], [])
        self.assertEqual(d["only_after"], [])
        self.assertEqual(d["changed"], {})

    def test_compare_still_sees_a_real_rename(self):
        def dump(name):
            return "Function %s:\n REG:40 STACK:0 SHARED:0 LOCAL:0\n" % name
        d = resusage.compare(resusage.parse(dump(self.REAL)),
                             resusage.parse(dump(self.OTHER)))
        self.assertEqual(len(d["only_before"]), 1)
        self.assertEqual(len(d["only_after"]), 1)



def _tu(h1, h2, h3, base):
    """One nvcc temporary-file component, with a true Itanium length prefix."""
    c = "tmpxft_%s_%s_6_%s_cpp1_ii_%s" % (h1, h2, base, h3)
    return "_ZN%d%s3barEv" % (len(c), c)


TU_A = _tu("0000a1b2", "00000000", "deadbeef", "foo")
TU_B = _tu("ffff9999", "11111111", "cafebabe", "foo")   # same TU, rebuilt
TU_C = _tu("0000a1b2", "00000000", "deadbeef", "bar")   # a different TU


class TemporaryFileNames(unittest.TestCase):
    """nvcc's tmpxft_ components move between builds exactly as the anonymous
    namespace hashes do.  HOMIE measured them among the 304 phantom differences
    on #2226, and the first fix there handled only _GLOBAL__N__."""

    def test_two_builds_of_one_unit_agree(self):
        self.assertEqual(resusage.normalise(TU_A), resusage.normalise(TU_B))

    def test_two_different_units_still_differ(self):
        self.assertNotEqual(resusage.normalise(TU_A), resusage.normalise(TU_C))

    def test_the_unit_name_survives(self):
        self.assertIn("_6_foo_", resusage.normalise(TU_A))

    def test_the_mangled_length_prefix_stays_true(self):
        out = resusage.normalise(TU_A)
        body = out[len("_ZN"):]
        digits = ""
        while body and body[0].isdigit():
            digits, body = digits + body[0], body[1:]
        self.assertEqual(len(body) - len("3barEv"), int(digits))

    def test_an_anonymous_name_is_still_handled(self):
        anon = ("_ZN12sparsegrid8051_GLOBAL__N__59965a77_18_sparsegrid80_tu_cu"
                "_f38563ac14sparseFlash80KEv")
        self.assertIn("XXXXXXXX", resusage.normalise(anon))
        self.assertIn("12sparsegrid80", resusage.normalise(anon))

    def test_an_ordinary_name_is_untouched(self):
        self.assertEqual(resusage.normalise("_Z3fooi"), "_Z3fooi")

    def test_compare_sees_no_change_across_a_rebuild(self):
        before = {TU_A: {"REG": 32, "STACK": 0, "SHARED": 0, "LOCAL": 0}}
        after = {TU_B: {"REG": 32, "STACK": 0, "SHARED": 0, "LOCAL": 0}}
        d = resusage.compare(resusage._renamed(before), resusage._renamed(after))
        self.assertEqual(d["only_before"], [])
        self.assertEqual(d["only_after"], [])
        self.assertEqual(d["changed"], {})


class NothingToCompare(unittest.TestCase):
    """Two empty sides match, and "identical" is the one answer that cannot be
    wrong - which is what makes it worthless."""

    def test_two_empty_dumps_are_refused(self):
        out, err = io.StringIO(), io.StringIO()
        a, b = write(""), write("")
        self.addCleanup(os.unlink, a)
        self.addCleanup(os.unlink, b)
        self.assertEqual(resusage.run([a, b, "--compare"], stdout=out, stderr=err), 2)
        self.assertIn("nothing to compare", err.getvalue())


if __name__ == "__main__":
    unittest.main(verbosity=2)
