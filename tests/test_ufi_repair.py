import unittest

import numpy as np

from ufi_repair import restore_outside_edit


class RepairTests(unittest.TestCase):
    def test_hard_restore_keeps_source_outside_edit(self):
        source = np.zeros((4, 4, 3), dtype=np.uint8)
        candidate = np.full((4, 4, 3), 255, dtype=np.uint8)
        mask = np.zeros((4, 4), dtype=bool)
        mask[1:3, 1:3] = True
        repaired = restore_outside_edit(source, candidate, mask)
        self.assertEqual(int(repaired[0, 0, 0]), 0)
        self.assertEqual(int(repaired[1, 1, 0]), 255)

    def test_soft_restore_is_between_source_and_candidate(self):
        source = np.zeros((9, 9, 3), dtype=np.uint8)
        candidate = np.full((9, 9, 3), 255, dtype=np.uint8)
        mask = np.zeros((9, 9), dtype=bool)
        mask[3:6, 3:6] = True
        repaired = restore_outside_edit(source, candidate, mask, feather_px=1.5)
        self.assertGreater(int(repaired[4, 4, 0]), 100)
        self.assertLess(int(repaired[4, 4, 0]), 255)
        self.assertGreater(int(repaired[2, 4, 0]), 0)
        self.assertLess(int(repaired[0, 0, 0]), 10)


if __name__ == "__main__":
    unittest.main()
