from __future__ import annotations

import unittest

from ufi_controller import rank_reports, repair_actions_for_report


class UfiControllerTests(unittest.TestCase):
    def test_routes_contact_failure_to_spatial_repair(self):
        actions = repair_actions_for_report({"failures": ["contact_not_overlapping_food"]})
        self.assertEqual(actions[0].name, "replan_contact_region")

    def test_routes_utensil_failure_to_motion_repair(self):
        actions = repair_actions_for_report({"failures": ["utensil_action_not_visible"]})
        self.assertEqual(actions[0].name, "increase_motion_constraint")

    def test_successful_candidate_ranks_above_failed_candidate(self):
        ranked = rank_reports(
            [
                {"success": False, "score": 0.99, "failures": ["background_drift"]},
                {"success": True, "score": 0.80, "failures": []},
            ]
        )
        self.assertTrue(ranked[0]["success"])
        self.assertEqual(ranked[0]["candidate_index"], 1)


if __name__ == "__main__":
    unittest.main()
