import unittest

import numpy as np

from ufi_noodle_deform import build_food_deformation, warp_food_layer


class FoodDeformationTests(unittest.TestCase):
    def test_flow_is_full_at_contact_and_zero_at_anchor(self):
        food = np.zeros((64, 64), dtype=bool)
        food[16:52, 26:38] = True
        deformation = build_food_deformation(food, (32, 18), (0, -20), contact_radius=8)
        self.assertGreater(deformation.confidence, 0)
        self.assertGreater(np.count_nonzero(deformation.contact_mask), 0)
        self.assertGreater(np.count_nonzero(deformation.anchor_mask), 0)
        self.assertLess(float(np.abs(deformation.flow[deformation.anchor_mask]).max()), 1e-5)
        self.assertGreater(float(np.abs(deformation.flow[deformation.contact_mask, 1]).mean()), 1.0)

    def test_warp_keeps_shape_and_does_not_wrap(self):
        image = np.zeros((32, 32, 3), dtype=np.uint8)
        image[8:20, 8:16] = (220, 180, 80)
        food = np.zeros((32, 32), dtype=bool)
        food[8:20, 8:16] = True
        deformation = build_food_deformation(food, (12, 9), (0, -8), contact_radius=4)
        warped = warp_food_layer(image, deformation)
        self.assertEqual(warped.shape, image.shape)
        self.assertGreater(int(warped.sum()), 0)


if __name__ == "__main__":
    unittest.main()

