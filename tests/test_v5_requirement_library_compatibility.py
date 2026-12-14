import unittest

from scripts.audit_v5_requirement_library_compatibility import (
    _canonical_family,
    _inclusive_grid,
    _nearest_rows,
    _outside_steps,
)


class V5RequirementLibraryCompatibilityTests(unittest.TestCase):
    def test_blank_naca_family_is_recovered_from_library_source(self):
        self.assertEqual(
            _canonical_family(
                {"family": "", "library_source": "naca4", "source_kind": "naca4_grid"}
            ),
            "naca4",
        )

    def test_inclusive_grid_contains_declared_upper_limit(self):
        self.assertEqual(_inclusive_grid(0.0, 0.1, 0.05), [0.0, 0.05, 0.1])
        self.assertEqual(_inclusive_grid(0.0, 0.11, 0.05)[-1], 0.11)

    def test_outside_steps_is_zero_inside_and_scaled_outside(self):
        self.assertEqual(_outside_steps(1.0, 0.9, 1.1, 0.05), 0.0)
        self.assertAlmostEqual(_outside_steps(1.2, 0.9, 1.1, 0.05), 2.0)

    def test_nearest_rows_prefers_distance_before_family_count(self):
        common = {
            "task": "glider",
            "complete_top_k": True,
            "drela_ag_feasible_count": 3,
            "eppler_sailplane_feasible_count": 0,
            "drela_ag_top_k_count": 1,
            "eppler_sailplane_top_k_count": 0,
            "target_cl": 0.7,
            "area_center_ratio": 0.7,
        }
        farther = {**common, "current_envelope_distance_steps": 4.0}
        closer = {
            **common,
            "current_envelope_distance_steps": 2.0,
            "drela_ag_top_k_count": 1,
        }
        selected = _nearest_rows([farther, closer], per_task_family=1)
        glider_ag = [
            row
            for row in selected
            if row["task"] == "glider" and row["family"] == "drela_ag"
        ]
        self.assertEqual(len(glider_ag), 1)
        self.assertEqual(glider_ag[0]["current_envelope_distance_steps"], 2.0)


if __name__ == "__main__":
    unittest.main()
