"""Small independent file-based checks for the evaluation command."""
import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np

from fast import compare_files


class TestComparison(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def cube(self, name, dx=0, value=1, units="mm"):
        data = np.zeros((3, 3, 3), dtype=np.uint8)
        data[1, 1, 1] = value
        affine = np.eye(4)
        affine[0, 3] = dx
        im = nib.Nifti1Image(data, affine)
        im.header.set_xyzt_units(units)
        path = self.root / (name + ".nii.gz")
        nib.save(im, path)
        return path

    def test_overlap(self):
        ref, a, b = self.cube("r"), self.cube("a", 0.25), self.cube("b", value=0)
        for method in ("reverse", "smaller", "reverse_hybrid"):
            r = compare_files(ref, a, b, method)
            self.assertAlmostEqual(r["margin_A_minus_B"], 0.75)
            self.assertEqual(r["decision"], "A")
            self.assertFalse(r["fallback"])
        self.assertIn("uncertified", r["calculation"])
        self.assertEqual(compare_files(ref, a, ref)["decision"], "B")

    def test_empty_and_fallback(self):
        e = self.cube("e", value=0)
        r = self.cube("r")
        a = self.cube("a", 0.002)
        self.assertEqual(compare_files(e, e, e)["decision"], "band")
        self.assertEqual(compare_files(e, e, r)["margin_A_minus_B"], 1.0)
        result = compare_files(r, a, r, "reverse_hybrid")
        self.assertTrue(result["fallback"])
        self.assertAlmostEqual(result["margin_A_minus_B"], -0.002)
        self.assertEqual(result["decision"], "band")

    def test_validation(self):
        r = self.cube("r")
        with self.assertRaises(ValueError):
            compare_files(r, r, self.cube("off", 0.125))
        for invalid in [self.cube("v", value=2), self.cube("u", units="unknown")]:
            with self.assertRaises(ValueError):
                compare_files(r, invalid, r)


if __name__ == "__main__":
    unittest.main()
