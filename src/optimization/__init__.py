"""Optimization package with lazy imports for lightweight audit utilities."""

from typing import Any

__all__ = ["MultiObjectiveAirfoilEnv"]


def __getattr__(name: str) -> Any:
    if name == "MultiObjectiveAirfoilEnv":
        from .multi_objective_env import MultiObjectiveAirfoilEnv

        return MultiObjectiveAirfoilEnv
    raise AttributeError(name)
