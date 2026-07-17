import unittest

import numpy as np

from ufi_trajectory import plan_translation, shift_mask, validate_motion_plan


class TrajectoryTests(unittest.TestCase):
    def test_shift_mask_does_not_wrap(self):
        mask = np.zeros((5, 5), dtype=bool)
        mask[2, 0] = True
        shifted = shift_mask(mask, -2, 0)
        self.assertFalse(np.any(shifted))

    def test_plan_contains_target_and_carried_food(self):
        utensil = np.zeros((64, 64), dtype=bool)
        utensil[24:28, 20:52] = True
        food = np.zeros((64, 64), dtype=bool)
        food[20:40, 18:32] = True
        plan = plan_translation(utensil, food, translation=(0, -24), tip_side="min_x")
        report = validate_motion_plan(plan)
        self.assertTrue(report["passed"], report)
        self.assertTrue(np.any(plan.target_object_mask))
        self.assertTrue(np.any(plan.carried_food_mask))
        self.assertTrue(np.any(plan.hanging_corridor_mask))
        self.assertTrue(np.any(plan.trajectory_mask))

    def test_blob_like_utensil_mask_is_rejected(self):
        utensil = np.zeros((64, 64), dtype=bool)
        utensil[20:34, 20:34] = True
        food = np.zeros((64, 64), dtype=bool)
        food[16:48, 20:40] = True
        plan = plan_translation(utensil, food, translation=(0.0, -24.0), tip_side="min_x")
        report = validate_motion_plan(plan)
        self.assertFalse(report["passed"])
        self.assertFalse(report["mask_geometry_ok"])


if __name__ == "__main__":
    unittest.main()
