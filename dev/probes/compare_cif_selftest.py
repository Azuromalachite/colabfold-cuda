"""Small analytic cases for compare_cif.py. Run with python3 from any directory."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

import compare_cif as c


class Comparison(unittest.TestCase):
    def test_fit(self):
        p = np.array([[0., 0, 0], [2, 0, 0], [0, 3, 0], [0, 0, 4]])
        q = p[:, [1, 2, 0]] + 10
        np.testing.assert_allclose(c.deviations(p, q), 0, atol=1e-12)
        self.assertGreater(c.deviations(p, q, False).min(), 1)
        self.assertGreater(c.deviations(p, -q).max(), 0.1)

    def test_bins(self):
        # Strict comparator versus a displacement at the same threshold.
        self.assertEqual(np.searchsorted(c.RF3, 3.25, side="left"), 0)
        self.assertAlmostEqual(c.RF3[-1], 49.53205128205128)
        for mode, left, right, expected in [
                ("rf3", 0, 3.25, 1), ("rf3", 15.123, 18.373, 0),
                ("rf3", 0, 49.54, 39), ("rf3", 0, 51, 39),
                ("af3", 0, 3.25, -1), ("af3", 0, 3.26, 0), ("af3", 0, 51, 38)]:
            x = np.array([[left, 0, 0], [right, 0, 0]], dtype=np.float32)
            self.assertEqual(c.bin_row(x, 0, mode)[1][0], expected)
        with self.assertRaises(ValueError):
            c.bin_report(x[:1], x[:1], "rf3")

    def test_identity(self):
        head = "".join("_atom_site." + k + "\n" for k in c.FIRST + c.LAST)
        a = "ATOM 1 C CB . ALA A 1 1 ? 0 0 2 1.00 1 A 1\n"
        b = "ATOM 2 C CB . ALA B 1 1 ? 0 0 2 1.00 1 B 1\n"
        with tempfile.TemporaryDirectory() as tmp:
            def read(rows):
                path = Path(tmp) / "model.cif"
                path.write_text("data_model\nloop_\n" + head + rows + "#\n")
                return c.read_atoms(path)

            atoms = read(a+b)
            keys, x, y = c.paired(atoms, atoms, "pseudobeta")
            self.assertNotEqual(keys[0][0], keys[1][0])
            self.assertIn("100.00%", c.bin_report(x, y, "rf3"))
            with self.assertRaises(ValueError):
                c.paired(atoms, read(b+a), "all")
            with self.assertRaises(ValueError):
                c.select(read(a.replace("CB", "CA")), "pseudobeta")
            for bad in (a+a, a.replace("0 0", "nan 0"), a.replace("1.00 ", "")):
                with self.assertRaises(ValueError):
                    read(bad)


if __name__ == "__main__":
    unittest.main()
