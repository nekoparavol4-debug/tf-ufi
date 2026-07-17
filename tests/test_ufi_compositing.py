import unittest

import numpy as np

from ufi_compositing import composite_region, dilate_mask


class CompositingTests(unittest.TestCase):
    def test_region_composite_preserves_outside(self):
        base = np.zeros((5, 5, 3), dtype=np.uint8)
        edited = np.full((5, 5, 3), 255, dtype=np.uint8)
        mask = np.zeros((5, 5), dtype=bool)
        mask[2, 2] = True
        result = composite_region(base, edited, mask, feather_px=0)
        self.assertEqual(int(result[0, 0, 0]), 0)
        self.assertEqual(int(result[2, 2, 0]), 255)

    def test_dilation_expands_mask(self):
        mask = np.zeros((7, 7), dtype=bool)
        mask[3, 3] = True
        expanded = dilate_mask(mask, 2)
        self.assertEqual(int(expanded.sum()), 25)


if __name__ == "__main__":
    unittest.main()

