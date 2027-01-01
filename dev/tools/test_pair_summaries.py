#!/usr/bin/env python3
"""pair_summaries.py: the sixth file is not a sixth sample, and pairing is by key, never by position."""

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
        self.assertEqual(ps.key_of("t_sample3" + ps.SUFFIX), ("t", None, 3))
        self.assertEqual(ps.key_of("t_seed42_sample3" + ps.SUFFIX), ("t", 42, 3))

    def test_the_top_level_copy_has_no_key(self):
        self.assertIsNone(ps.key_of("t" + ps.SUFFIX))

    def test_a_stem_containing_sample_is_not_mistaken_for_an_index(self):
        self.assertIsNone(ps.key_of("my_sample_set" + ps.SUFFIX))
        self.assertEqual(ps.key_of("my_sample_set_sample0" + ps.SUFFIX), ("my_sample_set", None, 0))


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
        self.assertEqual((r["excluded_top_a"], r["excluded_top_b"]), (1, 1))

    def test_the_excluded_file_is_the_one_that_duplicates_a_winner(self):
        # The regression that produced this tool: six files a job, so 150*3*6 rather than 150*3*5.
        for n in range(3):
            job(self.a, f"j{n}", [0.1, 0.2, 0.3, 0.4, 0.5])
            job(self.b, f"j{n}", [0.1, 0.2, 0.3, 0.4, 0.5])
        r = ps.compare(self.a, self.b)
        self.assertEqual(r["pairs"], 15)
        self.assertEqual(r["excluded_top_a"], 3)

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


if __name__ == "__main__":
    unittest.main()
