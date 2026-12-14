"""Versioned L/D-quality normalization shared by training and retrieval.

The database stores a historical ``ld_quality`` column.  That value is never
used directly at runtime: all consumers recompute the quality from raw L/D
using the normalization selected for the experiment.  This prevents a change
to reward normalization from silently leaving retrieval on a different scale.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np


# Retained for legacy/V2 reproducibility.  V3 passes anchors from its frozen
# calibration file explicitly rather than changing these defaults.
DEFAULT_LD_LOG_Q05 = 3.90
DEFAULT_LD_LOG_Q95 = 4.80


def validate_ld_log_anchors(ld_log_q05: float, ld_log_q95: float) -> tuple[float, float]:
    """Return validated finite log anchors with a strictly positive span."""

    low = float(ld_log_q05)
    high = float(ld_log_q95)
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        raise ValueError("L/D log anchors must be finite and satisfy q95 > q05")
    return low, high


def normalized_ld_quality(
    ld: float,
    *,
    ld_log_q05: float = DEFAULT_LD_LOG_Q05,
    ld_log_q95: float = DEFAULT_LD_LOG_Q95,
    ld_clip_max: float = 1.0e4,
) -> float:
    """Map raw positive L/D to a clipped quality in [0, 1]."""

    low, high = validate_ld_log_anchors(ld_log_q05, ld_log_q95)
    value = float(ld)
    if not np.isfinite(value) or value <= 0.0:
        return 0.0
    clipped = min(value, max(float(ld_clip_max), 1.0))
    return float(np.clip((np.log1p(clipped) - low) / (high - low), 0.0, 1.0))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class LDNormalizationCalibration:
    """Traceable anchor configuration read from a frozen calibration file."""

    ld_log_q05: float
    ld_log_q95: float
    raw_ld_q05: float
    raw_ld_q95: float
    source_path: str
    source_sha256: str
    calibration_version: str | None
    source_protocol_declared_sha256: str | None
    source_protocol_file_sha256: str | None

    def as_dict(self) -> dict[str, Any]:
        return {
            "mode": "calibrated-file",
            "source_path": self.source_path,
            "source_sha256": self.source_sha256,
            "calibration_version": self.calibration_version,
            "source_protocol_declared_sha256": self.source_protocol_declared_sha256,
            "source_protocol_file_sha256": self.source_protocol_file_sha256,
            "ld_log_q05": self.ld_log_q05,
            "ld_log_q95": self.ld_log_q95,
            "raw_ld_q05": self.raw_ld_q05,
            "raw_ld_q95": self.raw_ld_q95,
            "ld_quality_definition": "clip((log1p(L/D)-q05)/(q95-q05), 0, 1)",
        }

    def as_frozen_protocol_dict(self) -> dict[str, Any]:
        """Return relocation-independent provenance for a frozen protocol."""

        payload = self.as_dict()
        payload.pop("source_path", None)
        return payload


def load_ld_normalization_calibration(path: str | Path) -> LDNormalizationCalibration:
    """Load the independent calibration artifact used by a formal run."""

    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"L/D normalization calibration not found: {source}")
    with source.open("r", encoding="utf-8") as handle:
        payload: Mapping[str, Any] = json.load(handle)
    anchors = payload.get("global_anchors")
    if not isinstance(anchors, Mapping):
        raise ValueError("calibration file is missing global_anchors")
    # ``calibrate_expanded_ld_normalization.py`` intentionally writes semantic
    # anchor names (low/high) rather than percentile-specific field names.
    # Accept both spellings so an older calibration artifact remains readable.
    low, high = validate_ld_log_anchors(
        anchors.get("ld_log_q05", anchors.get("low_log_anchor")),
        anchors.get("ld_log_q95", anchors.get("high_log_anchor")),
    )
    raw_low = float(anchors.get("raw_ld_q05", anchors.get("low_ld_equivalent")))
    raw_high = float(anchors.get("raw_ld_q95", anchors.get("high_ld_equivalent")))
    if not np.isfinite(raw_low) or not np.isfinite(raw_high) or raw_high <= raw_low:
        raise ValueError("calibration file has invalid raw L/D anchors")
    source_protocol = payload.get("source_protocol", {})
    if not isinstance(source_protocol, Mapping):
        source_protocol = {}
    return LDNormalizationCalibration(
        ld_log_q05=low,
        ld_log_q95=high,
        raw_ld_q05=raw_low,
        raw_ld_q95=raw_high,
        source_path=str(source),
        source_sha256=_sha256(source),
        calibration_version=(
            None
            if payload.get("calibration_version", payload.get("schema_version")) is None
            else str(payload.get("calibration_version", payload.get("schema_version")))
        ),
        source_protocol_declared_sha256=(
            None
            if source_protocol.get("declared_protocol_sha256") is None
            else str(source_protocol["declared_protocol_sha256"])
        ),
        source_protocol_file_sha256=(
            None
            if source_protocol.get("file_sha256") is None
            else str(source_protocol["file_sha256"])
        ),
    )
