"""Read-only compatibility environment for diagnosing the legacy PPO model.

The legacy policy was trained before ``best_design_score`` was added to the
observation.  This class restores only that old observation shape so the saved
policy can be evaluated.  It must not be used for revised training.
"""

from __future__ import annotations

import numpy as np
from gymnasium import spaces

from src.optimization.multi_objective_env import MultiObjectiveAirfoilEnv


class LegacyDiagnosticAirfoilEnv(MultiObjectiveAirfoilEnv):
    """Current evaluator/reward with the legacy 23-element observation."""

    def __init__(self, *args, **kwargs):
        kwargs["include_condition_in_observation"] = True
        super().__init__(*args, **kwargs)
        self.state_obs_dim = 2 * self.n_weights + 4
        self.condition_dim = 5
        obs_dim = self.state_obs_dim + self.condition_dim
        self.observation_space = spaces.Box(
            low=np.full(obs_dim, -10.0, dtype=np.float32),
            high=np.full(obs_dim, 10.0, dtype=np.float32),
            dtype=np.float32,
        )

    def _get_observation(self, objectives: dict) -> np.ndarray:
        state_obs = np.concatenate(
            [
                self.params.astype(np.float32),
                np.array(
                    [
                        objectives["cl_error_rel"] if np.isfinite(objectives["cl_error_rel"]) else 10.0,
                        objectives["ld_normalized"],
                        objectives["q_area"],
                        objectives["area_distance_outside"],
                    ],
                    dtype=np.float32,
                ),
            ]
        )
        return np.concatenate([state_obs, self._get_condition_vector()]).astype(np.float32)

