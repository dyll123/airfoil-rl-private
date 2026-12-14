"""Robust Stable-Baselines3 checkpoint loading on Windows.

SB3 checkpoints are ZIP files containing PyTorch ``.pth`` archives.  Some
Windows/PyTorch combinations cannot open an inner torch archive directly from
the ``ZipExtFile`` stream supplied by SB3, even though both ZIP layers are
valid.  The fallback below materializes only those archive members in memory
and retries with the original ``weights_only`` setting unchanged.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import torch
from stable_baselines3 import PPO


_NESTED_ZIP_ERROR_MARKERS = (
    "PytorchStreamReader failed reading file",
    ".data/serialization_id",
    "internal miniz error",
)


def _is_nested_zip_stream_error(exc: BaseException) -> bool:
    message = str(exc)
    return any(marker in message for marker in _NESTED_ZIP_ERROR_MARKERS)


def _load_with_materialized_members(
    model_path: str | Path,
    *,
    device: str | torch.device = "auto",
    **load_kwargs: Any,
) -> PPO:
    original_torch_load = torch.load

    def compatible_torch_load(*args: Any, **kwargs: Any) -> Any:
        if args and hasattr(args[0], "read") and not isinstance(
            args[0], (str, bytes, bytearray, Path, io.BytesIO)
        ):
            args = (io.BytesIO(args[0].read()), *args[1:])
        return original_torch_load(*args, **kwargs)

    torch.load = compatible_torch_load
    try:
        return PPO.load(str(model_path), device=device, **load_kwargs)
    finally:
        torch.load = original_torch_load


def load_ppo_checkpoint(
    model_path: str | Path,
    *,
    device: str | torch.device = "auto",
    **load_kwargs: Any,
) -> PPO:
    """Load a PPO checkpoint, retrying only the known nested-ZIP failure.

    The fallback preserves SB3's requested ``weights_only`` value.  It does
    not enable unsafe legacy pickle loading and does not modify the checkpoint.
    """

    try:
        return PPO.load(str(model_path), device=device, **load_kwargs)
    except RuntimeError as exc:
        if not _is_nested_zip_stream_error(exc):
            raise
        return _load_with_materialized_members(
            model_path,
            device=device,
            **load_kwargs,
        )
