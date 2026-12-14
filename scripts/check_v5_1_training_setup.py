"""Read-only integrity check for a frozen V5.1 training setup."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.optimization.task_aware_retrieval import TaskAwareRetrievalDatabase
from train_rl import load_v5_1_condition_pool


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", required=True)
    args = parser.parse_args()
    protocol_path = Path(args.protocol).expanduser().resolve()
    pool, protocol = load_v5_1_condition_pool(protocol_path)
    library_path = (protocol_path.parent / protocol["library"]["path"]).resolve()
    expected_hash = str(protocol["library"]["sha256"])
    actual_hash = _sha256(library_path)
    if actual_hash != expected_hash:
        raise RuntimeError("training-library hash mismatch")
    database = TaskAwareRetrievalDatabase(
        library_path,
        expected_params=14,
        require_current_bounds=False,
    )
    if len(database.candidates) != 416:
        raise RuntimeError(
            f"expected 416 loadable candidates, got {len(database.candidates)}"
        )
    if len(pool) != 240:
        raise RuntimeError(f"expected 240 training conditions, got {len(pool)}")
    condition_counts = Counter(condition.task_profile for condition in pool)
    split_counts = Counter(
        "expanded" if "_expanded_" in condition.name else "common"
        for condition in pool
    )
    summary = {
        "protocol": str(protocol_path),
        "protocol_sha256": _sha256(protocol_path),
        "library": str(library_path),
        "library_sha256": actual_hash,
        "loadable_candidates": len(database.candidates),
        "training_conditions": len(pool),
        "conditions_by_task": dict(sorted(condition_counts.items())),
        "conditions_by_support": dict(sorted(split_counts.items())),
        "training_seeds": protocol["training"]["seeds"],
        "parameter_domain": protocol["parameter_domain"],
        "condition_encoding": protocol["condition_encoding"],
        "xfoil_called": False,
        "ready_for_training": True,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
