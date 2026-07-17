import unittest

import numpy as np

from ufi_projection import changed_pixels_outside_repair, hard_project, make_projection_masks


class ProjectionTests(unittest.TestCase):
    def test_projection_locks_original_outside_repair_and_geometry_core(self):
        original = np.zeros((16, 16, 3), dtype=np.uint8)
        candidate = np.full_like(original, 100)
        geometry = np.full_like(original, 200)
        core = np.zeros((16, 16), dtype=bool)
        core[4:8, 4:8] = True
        repair = np.zeros((16, 16), dtype=bool)
        repair[8:12, 8:12] = True
        masks = make_projection_masks((16, 16), core, repair)
        output = hard_project(candidate, original, geometry, masks)
        self.assertTrue(np.all(output[core] == 200))
        self.assertTrue(np.all(output[repair] == 100))
        self.assertEqual(changed_pixels_outside_repair(original, output, repair), int(core.sum()))


if __name__ == "__main__":
    unittest.main()

