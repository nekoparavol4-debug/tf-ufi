from __future__ import annotations

import unittest

import numpy as np

from ufi_contact_verifier import verify_interaction_plan
from ufi_plan import VerificationThresholds


class UfiVerifierTests(unittest.TestCase):
    def _plan(self):
        height, width = 64, 64
        source = np.zeros((height, width, 3), dtype=np.float32) + 80
        result = source.copy()
        result[28:40, 28:40] = 170

        contact = np.zeros((height, width), dtype=bool)
        contact[30:34, 30:34] = True
        food = np.zeros((height, width), dtype=bool)
        food[28:40, 28:40] = True
        effect = food.copy()
        edit = np.zeros((height, width), dtype=bool)
        edit[25:43, 25:43] = True
        endpoint_a = np.zeros((height, width), dtype=bool)
        endpoint_a[29:31, 29:31] = True
        endpoint_b = np.zeros((height, width), dtype=bool)
        endpoint_b[37:39, 37:39] = True
        masks = {
            "contact": contact,
            "food": food,
            "effect": effect,
            "edit": edit,
            "endpoint_a": endpoint_a,
            "endpoint_b": endpoint_b,
        }
        return source, result, masks

    def test_success_with_contact_effect_and_preservation(self):
        source, result, masks = self._plan()
        report = verify_interaction_plan(source, result, masks, VerificationThresholds())
        self.assertTrue(report["success"], report)
        self.assertEqual(report["failure_type"], None)
        self.assertGreater(report["metrics"]["contact_overlap"], 0.08)
        self.assertLess(report["metrics"]["background_change"], 0.035)

    def test_background_drift_is_reported(self):
        source, result, masks = self._plan()
        result[0:20, 0:20] = 255
        report = verify_interaction_plan(source, result, masks, VerificationThresholds())
        self.assertFalse(report["success"])
        self.assertIn("background_drift", report["failures"])

    def test_missing_effect_change_is_reported(self):
        source, result, masks = self._plan()
        result = source.copy()
        report = verify_interaction_plan(source, result, masks, VerificationThresholds())
        self.assertFalse(report["success"])
        self.assertIn("food_effect_not_visible", report["failures"])

    def test_static_utensil_is_reported_when_function_mask_is_present(self):
        source, result, masks = self._plan()
        utensil = np.zeros((64, 64), dtype=bool)
        utensil[4:12, 4:12] = True
        masks["utensil"] = utensil
        report = verify_interaction_plan(source, result, masks, VerificationThresholds())
        self.assertFalse(report["success"])
        self.assertIn("utensil_action_not_visible", report["failures"])


if __name__ == "__main__":
    unittest.main()
