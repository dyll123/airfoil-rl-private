"""Local integration tests can opt into real inputs. Default tests use temporary data."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts import v5_1_evaluation_core as core
from scripts.demo_retrieval import demo_requirement, synthetic_library
from src.optimization.task_aware_retrieval import TaskAwareRetrievalDatabase
from src.optimization.task_profiles import V5_TASK_PROFILES


def protocol_inputs(case):
    """Build six task groups, three of them with a second support range."""
    if os.environ.get("AIRFOIL_TEST_PROTOCOL"):
        path = Path(os.environ["AIRFOIL_TEST_PROTOCOL"]).expanduser().resolve()
        protocol, library = core.load_protocol(path)
        return protocol, library, path

    directory = TemporaryDirectory()
    cleanup = case.addClassCleanup if isinstance(case, type) else case.addCleanup
    cleanup(directory.cleanup)
    library = Path(directory.name) / "synthetic.csv"
    synthetic_library(library)
    database = TaskAwareRetrievalDatabase(library, require_current_bounds=False)
    matrix = np.array([c.params for c in database.candidates], dtype=np.float32)
    rows = []
    for task in V5_TASK_PROFILES:
        for i in range(12):
            expanded = task in {"glider", "cargo", "high_lift"} and i >= 6
            split = "evaluation_expanded" if expanded else "evaluation_common"
            row = demo_requirement(task, .798 + i * .0004)
            row.update(condition_id=f"fixture_{task}_{split}_{i}", split=split)
            rows.append(row)
    training = [dict(r, condition_id="training_" + r["condition_id"], target_cl=.79)
                for r in core.smoke_conditions(rows)]
    protocol = dict(
        protocol_version="task-aware-airfoil-v5.1-common-expanded-support",
        state="frozen_before_training", synthetic=True, library={"path": library.name},
        training={"training_requirements": training},
        evaluation={"requirements": rows},
        parameter_domain={
            "parameter_observation_center": matrix.mean(axis=0).tolist(),
            "parameter_observation_scale": np.maximum(matrix.std(axis=0, ddof=1), .001).tolist(),
        },
    )
    path = library.with_name("synthetic-test-protocol.json")
    path.write_text(json.dumps(protocol), encoding="utf-8")
    return protocol, library, path
