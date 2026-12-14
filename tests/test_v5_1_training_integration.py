import unittest
from tests.protocol_fixture import protocol_inputs
from unittest.mock import patch

import numpy as np

from train_rl import load_v5_1_condition_pool, make_env


def _fake_aerodynamics(coords, *, alphas, return_metadata=False, **kwargs):
    values = np.asarray(alphas, dtype=float)
    cl = np.full(values.shape, 0.85, dtype=float)
    cd = np.full(values.shape, 0.008, dtype=float)
    ld = cl / cd
    metadata = [{"source": "test-double"} for _ in values]
    return (cl, cd, ld, metadata) if return_metadata else (cl, cd, ld)


class V51TrainingIntegrationTests(unittest.TestCase):
    def test_expanded_start_is_not_clipped_to_naca2412_box(self):
        inputs, _, protocol = protocol_inputs(self)
        pool, payload = load_v5_1_condition_pool(protocol)
        expanded = next(item for item in pool if "_expanded_" in item.name)
        library = protocol.parent / payload["library"]["path"]
        with patch(
            "src.optimization.multi_objective_env.aero_score_multi_coords",
            side_effect=_fake_aerodynamics,
        ):
            env = make_env(
                condition_pool=[expanded],
                sample_condition_on_reset=True,
                condition_encoding_version="v5.1",
                parameter_domain_mode="retrieval-local",
                local_trust_margin=0.08,
                standardize_parameter_observation=True,
                warm_start_database=str(library),
                warm_start_ranking_mode="q-aligned",
                warm_start_top_k=5,
            )
            observation, info = env.reset(seed=0)
        self.addCleanup(env.close)
        self.assertEqual(len(env.warm_start_database.candidates), 30 if inputs.get("synthetic") else 416)
        self.assertTrue(info["warm_start"]["used"])
        if inputs.get("synthetic"):
            self.assertTrue(np.any((env.params < env.param_low) | (env.params > env.param_high)))
        else:
            self.assertIn(info["warm_start"]["family"], {"drela_ag", "eppler_sailplane"})
        np.testing.assert_allclose(env.params, env.episode_anchor, atol=0.0)
        self.assertTrue(np.all(np.isfinite(observation)))
        self.assertEqual(env.condition_dim, 9)


if __name__ == "__main__":
    unittest.main()
