"""Validate and load an SB3 PPO checkpoint without modifying it."""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.optimization.sb3_checkpoint import load_ppo_checkpoint  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model_path")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    model_path = Path(args.model_path).resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {model_path}")

    with zipfile.ZipFile(model_path, "r") as archive:
        bad_member = archive.testzip()
        if bad_member is not None:
            raise RuntimeError(f"Outer checkpoint ZIP is corrupt at: {bad_member}")
        pytorch_members = sorted(
            name for name in archive.namelist() if name.endswith(".pth")
        )

    model = load_ppo_checkpoint(model_path, device=args.device)
    print("Checkpoint load OK")
    print(f"Path: {model_path}")
    print(f"PyTorch members: {pytorch_members}")
    print(f"Observation space: {model.observation_space}")
    print(f"Action space: {model.action_space}")
    print(f"Device: {model.device}")


if __name__ == "__main__":
    main()
