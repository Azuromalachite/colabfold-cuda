#!/usr/bin/env python3
"""pair_summaries.py: the sixth file is not a sixth sample, and pairing is by key, never by position."""

import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pair_summaries as ps  # noqa: E402


def write(root, name, ranking_score, has_clash=0.0):
    path = os.path.join(root, name + ps.SUFFIX)
    with open(path, "w") as fh:
        json.dump({"ranking_score": ranking_score, "has_clash": has_clash}, fh)
    return path


def job(root, stem, scores, seed=None, winner=None):
    """Five indexed samples plus the top-level copy af3 makes of the best one."""
    for k, s in enumerate(scores):
        tag = (f"_seed{seed}" if seed is not None else "") + f"_sample{k}"
        write(root, stem + tag, s)
    best = winner if winner is not None else max(range(len(scores)), key=lambda k: scores[k])
    tag = (f"_seed{seed}" if seed is not None else "") + f"_sample{best}"
    shutil.copyfile(
        os.path.join(root, stem + tag + ps.SUFFIX),
        os.path.join(root, stem + ps.SUFFIX),
    )
    return best


class KeyTests(unittest.TestCase):
    def test_indexed_names_parse_with_and_without_a_seed(self):
        self.assertEqual(ps.key_of("t_sample3" + ps.SUFFIX), ("", "t", None, 3))
        self.assertEqual(ps.key_of("t_seed42_sample3" + ps.SUFFIX), ("", "t", 42, 3))

    def test_the_key_carries_the_relative_directory(self):
        self.assertEqual(ps.key_of("t_sample0" + ps.SUFFIX, "s50"), ("s50", "t", None, 0))
        self.assertNotEqual(ps.key_of("t_sample0" + ps.SUFFIX, "s50"),
                            ps.key_of("t_sample0" + ps.SUFFIX, "s51"))

    def test_the_top_level_copy_has_no_key(self):
        self.assertIsNone(ps.key_of("t" + ps.SUFFIX))

    def test_a_stem_containing_sample_is_not_mistaken_for_an_index(self):
        self.assertIsNone(ps.key_of("my_sample_set" + ps.SUFFIX))
        self.assertEqual(ps.key_of("my_sample_set_sample0" + ps.SUFFIX), ("", "my_sample_set", None, 0))


class PairingTests(unittest.TestCase):
    def setUp(self):
        self.a = tempfile.mkdtemp()
        self.b = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.a, True)
        self.addCleanup(shutil.rmtree, self.b, True)

    def test_five_samples_a_job_give_five_pairs_not_six(self):
        job(self.a, "j1", [0.1, 0.2, 0.3, 0.4, 0.5])
        job(self.b, "j1", [0.1, 0.2, 0.3, 0.4, 0.5])
        r = ps.compare(self.a, self.b)
        self.assertEqual(r["pairs"], 5)
        self.assertEqual((r["unindexed_a"], r["unindexed_b"]), (1, 1))

    def test_the_excluded_file_is_the_one_that_duplicates_a_winner(self):
        # The regression that produced this tool: six files a job, so 150*3*6 rather than 150*3*5.
        for n in range(3):
            job(self.a, f"j{n}", [0.1, 0.2, 0.3, 0.4, 0.5])
            job(self.b, f"j{n}", [0.1, 0.2, 0.3, 0.4, 0.5])
        r = ps.compare(self.a, self.b)
        self.assertEqual(r["pairs"], 15)
        self.assertEqual(r["unindexed_a"], 3)

    def test_different_winners_do_not_corrupt_the_pairing(self):
        # A wins at sample4, B wins at sample0. Pairing by position would compare across them.
        job(self.a, "j1", [0.1, 0.2, 0.3, 0.4, 0.9])
        job(self.b, "j1", [0.9, 0.2, 0.3, 0.4, 0.1])
        r = ps.compare(self.a, self.b)
        self.assertEqual(r["pairs"], 5)
        # sample-by-sample the deltas are +0.8, 0, 0, 0, -0.8, so the mean is exactly zero.
        self.assertAlmostEqual(r["mean_delta"], 0.0, places=9)

    def test_seeded_and_unseeded_jobs_do_not_collide(self):
        job(self.a, "j1", [0.1] * 5, seed=1)
        job(self.a, "j1", [0.2] * 5, seed=2)
        job(self.b, "j1", [0.1] * 5, seed=1)
        job(self.b, "j1", [0.2] * 5, seed=2)
        r = ps.compare(self.a, self.b)
        self.assertEqual(r["pairs"], 10)

    def test_unmatched_keys_are_reported_not_silently_dropped(self):
        job(self.a, "j1", [0.1] * 5)
        job(self.b, "j2", [0.1] * 5)
        r = ps.compare(self.a, self.b)
        self.assertEqual(r["pairs"], 0)
        self.assertEqual(len(r["only_a"]), 5)
        self.assertEqual(len(r["only_b"]), 5)


class ClashTests(unittest.TestCase):
    def setUp(self):
        self.a = tempfile.mkdtemp()
        self.b = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.a, True)
        self.addCleanup(shutil.rmtree, self.b, True)

    def test_flips_are_split_by_direction(self):
        for k in range(5):
            write(self.a, f"j1_sample{k}", 0.5, has_clash=1.0 if k < 2 else 0.0)
            write(self.b, f"j1_sample{k}", 0.5, has_clash=1.0 if k >= 3 else 0.0)
        r = ps.compare(self.a, self.b)
        c = r["clash"]
        self.assertEqual(c[(1, 0)], 2)   # two cleared
        self.assertEqual(c[(0, 1)], 2)   # two gained
        self.assertEqual(c[(0, 0)], 1)
        self.assertEqual(c[(1, 1)], 0)

    def test_a_net_count_would_hide_what_the_directions_show(self):
        # Four flips, two each way: the net is zero and a net-only report would say "no change".
        for k in range(5):
            write(self.a, f"j1_sample{k}", 0.5, has_clash=1.0 if k < 2 else 0.0)
            write(self.b, f"j1_sample{k}", 0.5, has_clash=1.0 if k >= 3 else 0.0)
        r = ps.compare(self.a, self.b)
        net = r["clash"][(0, 1)] - r["clash"][(1, 0)]
        self.assertEqual(net, 0)
        self.assertEqual(r["clash"][(0, 1)] + r["clash"][(1, 0)], 4)



class NestedDirectoryTests(unittest.TestCase):
    """Two seeds in sibling directories share a basename; they are two jobs, not one."""

    def setUp(self):
        self.a = tempfile.mkdtemp()
        self.b = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.a, True)
        self.addCleanup(shutil.rmtree, self.b, True)

    def _nest(self, root, s50, s51):
        for sub, score in (("s50", s50), ("s51", s51)):
            os.makedirs(os.path.join(root, sub), exist_ok=True)
            write(os.path.join(root, sub), "j_sample0", score)

    def test_identical_basenames_in_sibling_directories_stay_distinct(self):
        self._nest(self.a, 0.1, 0.2)
        self._nest(self.b, 0.1, 0.2)
        r = ps.compare(self.a, self.b)
        self.assertEqual(r["pairs"], 2)
        self.assertAlmostEqual(r["mean_delta"], 0.0, places=9)

    def test_they_would_have_collided_without_the_directory_in_the_key(self):
        self._nest(self.a, 0.1, 0.9)
        self._nest(self.b, 0.1, 0.9)
        r = ps.compare(self.a, self.b)
        # Both survive: a key without the directory would keep one and drop the other.
        self.assertEqual(r["pairs"], 2)
        keys = {k[0] for k in ps.collect(self.a)[0]}
        self.assertEqual(keys, {"s50", "s51"})


class SingleResultTests(unittest.TestCase):
    """af3 writes indexed samples only when seeds > 1 or samples > 1 (af3.cu:913,928)."""

    def setUp(self):
        self.a = tempfile.mkdtemp()
        self.b = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.a, True)
        self.addCleanup(shutil.rmtree, self.b, True)

    def test_a_solitary_unindexed_file_is_not_called_a_copy(self):
        write(self.a, "j1", 0.5)
        write(self.b, "j1", 0.7)
        r = ps.compare(self.a, self.b)
        self.assertEqual(r["pairs"], 0)
        self.assertTrue(r["no_indexed_a"] and r["no_indexed_b"])
        self.assertEqual((r["unindexed_a"], r["unindexed_b"]), (1, 1))

    def test_top_picks_pairs_the_only_result(self):
        write(self.a, "j1", 0.5)
        write(self.b, "j1", 0.7)
        r = ps.compare(self.a, self.b, top_picks=True)
        self.assertEqual(r["pairs"], 1)
        self.assertAlmostEqual(r["mean_delta"], 0.2, places=9)

    def test_the_run_points_a_single_result_user_at_top_picks(self):
        write(self.a, "j1", 0.5)
        write(self.b, "j1", 0.7)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = ps.main([self.a, self.b])
        self.assertEqual(rc, 1)
        self.assertIn("--top-picks", err.getvalue())


class MissingFieldTests(unittest.TestCase):
    def setUp(self):
        self.a = tempfile.mkdtemp()
        self.b = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.a, True)
        self.addCleanup(shutil.rmtree, self.b, True)

    def test_a_missing_has_clash_is_unknown_not_clean(self):
        write(self.a, "j1_sample0", 0.5)
        path = os.path.join(self.b, "j1_sample0" + ps.SUFFIX)
        with open(path, "w") as fh:
            json.dump({"ranking_score": 0.5}, fh)       # no has_clash
        r = ps.compare(self.a, self.b)
        self.assertEqual(r["pairs"], 1)
        self.assertEqual(r["missing_clash"], 1)
        self.assertEqual(sum(r["clash"].values()), 0)   # not counted as clean -> clean

    def test_a_field_absent_throughout_fails_instead_of_printing_nan(self):
        write(self.a, "j1_sample0", 0.5)
        write(self.b, "j1_sample0", 0.5)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = ps.main([self.a, self.b, "--field=ptm"])
        self.assertEqual(rc, 1)
        self.assertIn("ptm", err.getvalue())


class AttributionTests(unittest.TestCase):
    def setUp(self):
        self.a = tempfile.mkdtemp()
        self.b = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.a, True)
        self.addCleanup(shutil.rmtree, self.b, True)
        for k in range(4):
            write(self.a, f"j1_sample{k}", 0.5, has_clash=0.0)
            write(self.b, f"j1_sample{k}", 0.5, has_clash=1.0 if k == 0 else 0.0)

    def _run(self, argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            ps.main(argv)
        return out.getvalue()

    def test_score_precision_note_does_not_change_the_mean(self):
        text = self._run([self.a, self.b])
        self.assertIn("mean ranking_score B-A over 4 pairs: +0.0000", text)
        self.assertIn("2 decimal places", text)
        self.assertIn("*_ranking_scores.csv", text)
        self.assertNotIn("2 decimal places", self._run([self.a, self.b, "--field=has_clash"]))

    def test_no_attribution_without_an_explicit_coefficient(self):
        self.assertNotIn("account for", self._run([self.a, self.b]))

    def test_attribution_requires_the_coefficient_to_be_given(self):
        self.assertIn("account for", self._run([self.a, self.b, "--clash-penalty=100"]))

    def test_the_coefficient_is_not_assumed_to_be_100(self):
        text = self._run([self.a, self.b, "--clash-penalty=1"])
        self.assertIn("-1", text)
        self.assertNotIn("-100", text)



class DisjointCompleteCaseTests(unittest.TestCase):
    """Equal counts are not the same rows (PLUMB's counterexample on #2195)."""

    def setUp(self):
        self.a = tempfile.mkdtemp()
        self.b = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.a, True)
        self.addCleanup(shutil.rmtree, self.b, True)
        # sample0: carries ranking_score only.  sample1: carries has_clash only.
        for root, score, clash in ((self.a, 0.5, 0.0), (self.b, 0.6, 1.0)):
            with open(os.path.join(root, "j1_sample0" + ps.SUFFIX), "w") as fh:
                json.dump({"ranking_score": score}, fh)
            with open(os.path.join(root, "j1_sample1" + ps.SUFFIX), "w") as fh:
                json.dump({"has_clash": clash}, fh)

    def test_the_counts_match_but_the_rows_do_not(self):
        r = ps.compare(self.a, self.b)
        self.assertEqual(r["n_delta"], 1)
        self.assertEqual(sum(r["clash"].values()), 1)   # equal sizes
        self.assertFalse(r["same_cases"])               # different rows

    def test_attribution_is_refused_on_disjoint_rows(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            ps.main([self.a, self.b, "--clash-penalty=100"])
        text = out.getvalue()
        self.assertIn("no attribution", text)
        self.assertNotIn("account for", text)

    def test_a_row_missing_both_fields_is_still_allowed(self):
        # sample0 carries both fields, sample1 carries neither: every row agrees
        # with itself, so attribution stays available.
        for root, score, clash in ((self.a, 0.5, 0.0), (self.b, 0.6, 1.0)):
            with open(os.path.join(root, "j1_sample0" + ps.SUFFIX), "w") as fh:
                json.dump({"ranking_score": score, "has_clash": clash}, fh)
            with open(os.path.join(root, "j1_sample1" + ps.SUFFIX), "w") as fh:
                json.dump({"ptm": 0.4}, fh)             # neither field
        r = ps.compare(self.a, self.b)
        self.assertTrue(r["same_cases"])
        self.assertEqual(r["n_delta"], 1)
        self.assertEqual(sum(r["clash"].values()), 1)


if __name__ == "__main__":
    unittest.main()
