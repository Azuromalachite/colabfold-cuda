import unittest

import score


class ScoreKabschTests(unittest.TestCase):
    def test_pure_python_rejects_nan_and_inf_coordinates(self):
        saved_np = score.np
        try:
            score.np = None
            ref = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
            nan_pred = [[float("nan"), 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
            inf_pred = [[float("inf"), 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
            with self.assertRaises(ValueError):
                score.kabsch_rmsd(nan_pred, ref)
            with self.assertRaises(ValueError):
                score.kabsch_rmsd(inf_pred, ref)
            self.assertAlmostEqual(score.kabsch_rmsd(ref, ref), 0.0, places=9)
        finally:
            score.np = saved_np

    def test_numpy_path_rejects_nan_when_available(self):
        if score.np is None:
            self.skipTest("numpy not installed")
        ref = score.np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        nan_pred = score.np.array([[float("nan"), 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        with self.assertRaises(ValueError):
            score.kabsch_rmsd(nan_pred, ref)


if __name__ == "__main__":
    unittest.main()
