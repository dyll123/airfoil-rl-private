import unittest
from unittest.mock import patch

import numpy as np

from src.optimization.multi_objective_env import EpisodeCondition, MultiObjectiveAirfoilEnv


def _fake_aerodynamics(coords, *, alphas, return_metadata=False, **kwargs):
    values = np.asarray(alphas, dtype=float)
    cl = np.full(values.shape, 0.7531, dtype=float)
    cd = np.full(values.shape, 0.0072, dtype=float)
    ld = cl / cd
    metadata = [{"source": "test-double"} for _ in values]
    return (cl, cd, ld, metadata) if return_metadata else (cl, cd, ld)


class V5EnvironmentTests(unittest.TestCase):
    def test_v5_condition_vector_and_structural_upper_bound(self):
        condition = EpisodeCondition(
            target_cl=0.7531,
            ld_ratio=0.6,
            area=0.4,
            area_min_ratio=1.00,
            area_max_ratio=1.04,
            minimum_thickness_ratio=0.12,
            maximum_thickness_ratio=0.14,
            maximum_cl_error_rel=0.06,
            name="structural_test",
            task_profile="structural",
            condition_encoding_version="v5",
        )
        with patch(
            "src.optimization.multi_objective_env.aero_score_multi_coords",
            side_effect=_fake_aerodynamics,
        ):
            env = MultiObjectiveAirfoilEnv(
                condition_pool=[condition],
                sample_condition_on_reset=True,
                condition_encoding_version="auto",
            )
            observation, info = env.reset(seed=0)
        self.assertEqual(env.condition_encoding_version, "v5")
        self.assertEqual(env.condition_dim, 7)
        self.assertEqual(observation.shape[0], env.state_obs_dim + 7)
        self.assertAlmostEqual(env.maximum_thickness_ratio, 0.14)
        self.assertEqual(info["condition"]["task_profile"], "structural")

    def test_retrieval_local_mode_retains_an_outside_baseline_anchor_exactly(self):
        with patch(
            "src.optimization.multi_objective_env.aero_score_multi_coords",
            side_effect=_fake_aerodynamics,
        ):
            env = MultiObjectiveAirfoilEnv(
                parameter_domain_mode="retrieval-local",
                local_trust_margin=0.08,
            )
            outside_anchor = env.baseline * 1.5
            _, info = env.reset(options={"params": outside_anchor})
        np.testing.assert_allclose(env.params, outside_anchor, atol=1e-7)
        np.testing.assert_allclose(
            env.active_param_low, outside_anchor - 0.08, atol=1e-7
        )
        np.testing.assert_allclose(
            env.active_param_high, outside_anchor + 0.08, atol=1e-7
        )
        self.assertEqual(
            info["warm_start"]["parameter_domain_mode"], "retrieval-local"
        )

    def test_invalid_geometry_skips_aerodynamic_solver(self):
        with patch(
            "src.optimization.multi_objective_env.aero_score_multi_coords",
            side_effect=_fake_aerodynamics,
        ) as aerodynamic_mock:
            env = MultiObjectiveAirfoilEnv()
            aerodynamic_mock.reset_mock()
            crossed = np.r_[-np.ones(7), np.ones(7)]
            result = env._evaluate_params(crossed)
        aerodynamic_mock.assert_not_called()
        self.assertFalse(result["geometry_valid"])
        self.assertFalse(result["aero_valid"])
        self.assertIn("geometry_invalid_before_xfoil", result["aero_failure_reason"])

    def test_v5_1_condition_vector_uses_masks_and_bounded_domain_scales(self):
        condition = EpisodeCondition(
            target_cl=0.95,
            ld_ratio=0.6,
            area=0.4,
            area_min_ratio=1.20,
            area_max_ratio=1.24,
            minimum_thickness_ratio=None,
            maximum_thickness_ratio=None,
            maximum_cl_error_rel=0.06,
            task_profile="high_lift",
            condition_encoding_version="v5.1",
        )
        with patch(
            "src.optimization.multi_objective_env.aero_score_multi_coords",
            side_effect=_fake_aerodynamics,
        ):
            env = MultiObjectiveAirfoilEnv(
                condition_pool=[condition],
                sample_condition_on_reset=True,
                condition_encoding_version="v5.1",
            )
            observation, _ = env.reset(seed=0)
        self.assertEqual(env.condition_dim, 9)
        self.assertEqual(observation.shape[0], env.state_obs_dim + 9)
        vector = env._get_condition_vector()
        self.assertEqual(vector[6], 0.0)
        self.assertEqual(vector[8], 0.0)
        self.assertLess(float(np.max(np.abs(vector))), 2.0)


if __name__ == "__main__":
    unittest.main()
