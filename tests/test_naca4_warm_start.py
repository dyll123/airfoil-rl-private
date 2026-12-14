import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.optimization.naca4_warm_start import NACA4WarmStartDatabase


FIELDS = [
    "naca",
    "params",
    "area",
    "area_ratio_to_naca2412",
    "cl",
    "ld",
    "ld_quality",
    "aero_valid",
    "geometry_valid",
    "within_current_param_bounds",
]


def candidate(
    name,
    *,
    area,
    cl,
    param_value=0.0,
    aero_valid=True,
    geometry_valid=True,
    within_bounds=True,
):
    return {
        "naca": name,
        "params": json.dumps([param_value] * 14),
        "area": area,
        "area_ratio_to_naca2412": area,
        "cl": cl,
        "ld": 80.0,
        "ld_quality": 0.75,
        "aero_valid": aero_valid,
        "geometry_valid": geometry_valid,
        "within_current_param_bounds": within_bounds,
    }


class NACA4WarmStartDatabaseTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.path = Path(self.temp_dir.name) / "naca4_database.csv"
        rows = [
            candidate("lower", area=1.0000, cl=0.600),
            candidate("upper", area=1.0200, cl=0.600),
            candidate("loose-cl", area=1.0190, cl=0.640),
            candidate(
                "database-out-of-bounds",
                area=1.0180,
                cl=0.600,
                within_bounds=False,
            ),
            candidate(
                "aero-invalid",
                area=1.0180,
                cl=0.600,
                aero_valid=False,
            ),
            candidate(
                "environment-out-of-bounds",
                area=1.0180,
                cl=0.600,
                param_value=2.0,
            ),
        ]
        with self.path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)

    def tearDown(self):
        self.temp_dir.cleanup()

    def make_database(self):
        return NACA4WarmStartDatabase(
            self.path,
            expected_params=14,
            require_current_bounds=True,
            param_low=-np.ones(14, dtype=np.float32),
            param_high=np.ones(14, dtype=np.float32),
        )

    def test_loader_filters_invalid_and_incompatible_rows(self):
        database = self.make_database()
        summary = database.summary()
        self.assertEqual(summary["total_rows"], 6)
        self.assertEqual(summary["compatible_candidates"], 3)
        self.assertEqual(
            summary["rejection_counts"]["database_bounds_incompatible"], 1
        )
        self.assertEqual(
            summary["rejection_counts"]["environment_bounds_incompatible"], 1
        )
        self.assertEqual(summary["rejection_counts"]["aero_invalid"], 1)

    def test_ranking_prefers_area_upper_bound_within_tight_cl_tier(self):
        database = self.make_database()
        ranked = database.rank(
            target_cl=0.600,
            area_min=1.000,
            area_max=1.020,
        )
        self.assertEqual(ranked[0].candidate.naca, "upper")
        self.assertEqual(ranked[0].selection_tier, 3)
        self.assertAlmostEqual(ranked[0].q_area, 50.0)
        self.assertEqual(ranked[1].candidate.naca, "lower")
        self.assertEqual(ranked[2].selection_tier, 2)

    def test_top_k_sampling_is_seed_reproducible(self):
        database = self.make_database()
        kwargs = {
            "top_k": 2,
            "min_tier": 3,
            "target_cl": 0.600,
            "area_min": 1.000,
            "area_max": 1.020,
        }
        first = database.sample(rng=np.random.default_rng(123), **kwargs)
        second = database.sample(rng=np.random.default_rng(123), **kwargs)
        self.assertEqual(first.rank, second.rank)
        self.assertEqual(
            first.ranked.candidate.naca,
            second.ranked.candidate.naca,
        )
        self.assertIn(first.ranked.candidate.naca, {"upper", "lower"})
        self.assertEqual(first.sampled_pool_size, 2)

    def test_ranked_sampling_uses_best_available_candidate(self):
        database = self.make_database()
        kwargs = {
            "top_k": 2,
            "min_tier": 3,
            "sampling_mode": "ranked",
            "target_cl": 0.600,
            "area_min": 1.000,
            "area_max": 1.020,
        }
        first = database.sample(rng=np.random.default_rng(1), **kwargs)
        second = database.sample(rng=np.random.default_rng(999), **kwargs)
        self.assertEqual(first.ranked.candidate.naca, "upper")
        self.assertEqual(second.ranked.candidate.naca, "upper")
        self.assertEqual(first.rank, 1)

        fallback = database.sample(
            rng=np.random.default_rng(1),
            excluded_naca=["upper"],
            **kwargs,
        )
        self.assertEqual(fallback.ranked.candidate.naca, "lower")
        self.assertEqual(fallback.rank, 2)

    def test_sampling_mode_must_be_known(self):
        database = self.make_database()
        with self.assertRaisesRegex(ValueError, "sampling_mode"):
            database.sample(
                rng=np.random.default_rng(0),
                top_k=2,
                sampling_mode="unknown",
                target_cl=0.600,
                area_min=1.000,
                area_max=1.020,
            )

    def test_top_k_sampling_excludes_failed_candidate_without_replacement(self):
        database = self.make_database()
        first = database.sample(
            rng=np.random.default_rng(123),
            top_k=2,
            min_tier=3,
            target_cl=0.600,
            area_min=1.000,
            area_max=1.020,
        )
        second = database.sample(
            rng=np.random.default_rng(123),
            top_k=2,
            min_tier=3,
            excluded_naca=[first.ranked.candidate.naca],
            target_cl=0.600,
            area_min=1.000,
            area_max=1.020,
        )
        self.assertNotEqual(
            first.ranked.candidate.naca,
            second.ranked.candidate.naca,
        )

    def test_strict_tier_fails_instead_of_silently_using_bad_start(self):
        database = self.make_database()
        with self.assertRaises(RuntimeError):
            database.sample(
                rng=np.random.default_rng(0),
                top_k=5,
                min_tier=3,
                target_cl=0.900,
                area_min=1.000,
                area_max=1.020,
            )


if __name__ == "__main__":
    unittest.main()
