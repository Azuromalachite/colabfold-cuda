#!/usr/bin/env python3
"""Check relative includes and the missing-header case from #2241."""
import os
import subprocess
import sys
import tempfile
import unittest

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      "check_flag_helpers.py")

HEADER = """#pragma once
namespace lf {
namespace detail {
bool parseNonNegativeDouble(const char* s, size_t n, double& o, double lo, bool b);
}
bool intFlag(const char* k, const char* v, int& o, int lo, int hi);
bool doubleFlag(const char* k, const char* v, double& o, double lo, double hi);
}
"""


def run_check(tree, *args):
    return subprocess.run([sys.executable, SCRIPT, "--root", tree, *args],
                          capture_output=True, text=True, check=False)


def make_tree(case, files, with_header=True):
    workspace = tempfile.TemporaryDirectory()
    case.addCleanup(workspace.cleanup)
    tree = workspace.name
    if with_header:
        featurise = os.path.join(tree, "cpp", "featurise")
        os.makedirs(featurise)
        with open(os.path.join(featurise, "run_flags.h"), "w") as fh:
            fh.write(HEADER)
    for rel, body in files.items():
        path = os.path.join(tree, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as fh:
            fh.write(body)
    return tree


class TheDefectThisExistsFor(unittest.TestCase):
    """ef2/src/inference.cuh, as it stood before #2241's fix."""

    def test_a_call_with_no_reachable_header_is_reported(self):
        tree = make_tree(self, {"ef2/src/inference.cuh":
                          "double p;\nlf::detail::parseNonNegativeDouble(s, 3, p, 0.0, true);\n"})
        out = run_check(tree)
        self.assertEqual(out.returncode, 1)
        self.assertIn("inference.cuh", out.stdout)
        self.assertIn("calls lf::detail::parseNonNegativeDouble but", out.stdout)

    def test_the_real_fix_clears_it(self):
        tree = make_tree(self, {"ef2/src/inference.cuh":
                          '#include "../../cpp/featurise/run_flags.h"\n'
                          "double p;\nlf::detail::parseNonNegativeDouble(s, 3, p, 0.0, true);\n"})
        self.assertEqual(run_check(tree).returncode, 0)

    def test_the_includer_s_order_does_not_count(self):
        """The driver including the header first is exactly what hid the bug."""
        tree = make_tree(self, {
            "ef2/src/ef2.cu": '#include "../../cpp/featurise/run_flags.h"\n'
                              '#include "inference.cuh"\n',
            "ef2/src/inference.cuh": "lf::intFlag(\"--k\", v, o, 0, 9);\n",
        })
        out = run_check(tree)
        self.assertEqual(out.returncode, 1)
        self.assertIn("inference.cuh", out.stdout)
        self.assertIn("calls lf::intFlag but", out.stdout)
        self.assertNotIn("ef2.cu:", out.stdout)


class Reachability(unittest.TestCase):
    def test_reaching_through_one_of_its_own_includes_passes(self):
        tree = make_tree(self, {
            "af3/src/flags.cuh": '#include "../../cpp/featurise/run_flags.h"\n',
            "af3/src/use.cuh": '#include "flags.cuh"\nlf::intFlag("--k", v, o, 0, 9);\n',
        })
        self.assertEqual(run_check(tree).returncode, 0)

    def test_local_file_with_same_name_is_not_the_provider(self):
        tree = make_tree(self, {
            "ef2/src/run_flags.h": "#pragma once\n",
            "ef2/src/inference.cuh": '#include "run_flags.h"\nlf::intFlag("--k", v, o, 0, 9);\n',
        })
        self.assertEqual(run_check(tree).returncode, 1)

    def test_unresolved_path_does_not_count(self):
        tree = make_tree(self, {
            "ef2/src/inference.cuh": '#include "other/run_flags.h"\nlf::intFlag("--k", v, o, 0, 9);\n',
        })
        self.assertEqual(run_check(tree).returncode, 1)

    def test_provider_missing_in_populated_submodule(self):
        tree = make_tree(self, {
            "cpp/featurise/other.h": "#pragma once\n",
            "ef2/src/inference.cuh": '#include "../../cpp/featurise/run_flags.h"\nlf::intFlag("--k", v, o, 0, 9);\n',
        }, with_header=False)
        self.assertEqual(run_check(tree).returncode, 2)

    def test_slashes_in_a_string_do_not_hide_a_call(self):
        tree = make_tree(self, {"ef2/src/x.cuh": 'puts("https://example.org"); lf::intFlag(k, v, o, 0, 9);\n'})
        self.assertEqual(run_check(tree).returncode, 1)

    def test_a_cycle_in_the_include_graph_terminates(self):
        tree = make_tree(self, {
            "af3/src/a.cuh": '#include "b.cuh"\nlf::intFlag("--k", v, o, 0, 9);\n',
            "af3/src/b.cuh": '#include "a.cuh"\n',
        })
        self.assertEqual(run_check(tree).returncode, 1)


class NamesThatAreNotCalls(unittest.TestCase):
    def test_a_helper_named_in_a_comment_is_not_a_call(self):
        tree = make_tree(self, {"af3/src/x.cuh": "// lf::intFlag is what we should use\n"})
        out = run_check(tree)
        self.assertEqual(out.returncode, 2)
        self.assertIn("nothing was checked", out.stderr)

    def test_a_helper_named_in_a_string_is_not_a_call(self):
        tree = make_tree(self, {"af3/src/x.cuh": 'puts("lf::intFlag");\n'})
        self.assertEqual(run_check(tree).returncode, 2)

    def test_an_include_path_survives_comment_stripping(self):
        """The bug this script had on its first run: include paths are string
        literals, and blanking them made every file look as though it included
        nothing - a uniform false alarm rather than a quiet one."""
        tree = make_tree(self, {
            "af3/src/x.cuh": '#include "../../cpp/featurise/run_flags.h"  // the helpers\n'
                             'lf::doubleFlag("--p", v, o, 0.0, 1.0);\n',
        })
        self.assertEqual(run_check(tree).returncode, 0)


class ItCannotPassWhenItCannotRun(unittest.TestCase):
    def test_no_file_uses_a_helper(self):
        tree = make_tree(self, {"af3/src/x.cuh": "int main() { return 0; }\n"})
        out = run_check(tree)
        self.assertEqual(out.returncode, 2)
        self.assertIn("nothing was checked", out.stderr)

    def test_cpp_not_checked_out(self):
        tree = make_tree(self, {"af3/src/x.cuh": "lf::intFlag(\"--k\", v, o, 0, 9);\n"},
                         with_header=False)
        out = run_check(tree)
        self.assertEqual(out.returncode, 2)
        self.assertIn("submodule", out.stderr)

    def test_an_unknown_port_name(self):
        tree = make_tree(self, {"af3/src/x.cuh": "lf::intFlag(\"--k\", v, o, 0, 9);\n"})
        out = run_check(tree, "af9")
        self.assertEqual(out.returncode, 2)
        self.assertIn("not a port", out.stderr)

    def test_a_root_that_is_not_a_directory(self):
        out = subprocess.run([sys.executable, SCRIPT, "--root", "/nonexistent-xyz"],
                             capture_output=True, text=True, check=False)
        self.assertEqual(out.returncode, 2)

    def test_root_with_no_argument(self):
        out = subprocess.run([sys.executable, SCRIPT, "--root"],
                             capture_output=True, text=True, check=False)
        self.assertEqual(out.returncode, 2)


class Reporting(unittest.TestCase):
    def test_list_shows_every_scanned_file(self):
        tree = make_tree(self, {
            "af3/src/ok.cuh": '#include "../../cpp/featurise/run_flags.h"\n'
                              'lf::intFlag("--k", v, o, 0, 9);\n',
        })
        out = run_check(tree, "--list")
        self.assertEqual(out.returncode, 0)
        self.assertIn("af3/src/ok.cuh", out.stdout)
        self.assertIn("reaches", out.stdout)
        self.assertIn("lf::intFlag", out.stdout)

    def test_one_port_does_not_scan_another(self):
        tree = make_tree(self, {
            "af3/src/bad.cuh": 'lf::intFlag("--k", v, o, 0, 9);\n',
            "af2/src/ok.cuh": '#include "../../cpp/featurise/run_flags.h"\n'
                              'lf::intFlag("--k", v, o, 0, 9);\n',
        })
        self.assertEqual(run_check(tree, "af2").returncode, 0)
        self.assertEqual(run_check(tree, "af3").returncode, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
