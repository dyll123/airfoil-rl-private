import unittest

from scripts.design_v5_1_expanded_support_protocol import (
    _farthest_rows,
    _weight_grid,
)


class V51ExpandedSupportProtocolTests(unittest.TestCase):
    def test_weight_grids_retain_existing_profile_limits(self):
        self.assertEqual(_weight_grid("glider"), (0.7, 0.9))
        self.assertEqual(_weight_grid("cargo"), (0.1, 0.3))
        self.assertEqual(_weight_grid("high_lift"), (0.4, 0.6, 0.8))

    def test_farthest_rows_returns_unique_space_filling_subset(self):
        rows = [
            {"target_cl": float(i), "area_center_ratio": float(j)}
            for i in range(3)
            for j in range(3)
        ]
        selected = _farthest_rows(rows, 5)
        coordinates = {
            (row["target_cl"], row["area_center_ratio"]) for row in selected
        }
        self.assertEqual(len(selected), 5)
        self.assertEqual(len(coordinates), 5)


if __name__ == "__main__":
    unittest.main()
