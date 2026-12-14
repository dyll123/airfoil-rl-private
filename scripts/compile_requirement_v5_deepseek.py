"""Compile one request with the six-profile V5 DeepSeek schema."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, is_dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts import v5_1_evaluation_core as core
from src.requirements import DeepSeekConfig, DeepSeekExtractor
from src.requirements.llm_screening_v5_1 import domain_for_protocol
from src.requirements.v5 import V5RequirementCompiler, V5RequirementDomain, V5_SYSTEM_PROMPT


def _serializable(value):
    if is_dataclass(value):
        return _serializable(asdict(value))
    if isinstance(value, dict):
        return {key: _serializable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_serializable(item) for item in value]
    return value


def load_domain(path: Path) -> V5RequirementDomain:
    """Understand both the frozen V5 baseline and the V5.1 numerical envelope."""
    path = path.expanduser()
    protocol = core.read_json(path)
    if protocol.get("protocol_version") == "task-aware-airfoil-v5.1-common-expanded-support":
        frozen, _ = core.load_protocol(path)
        return domain_for_protocol(frozen)
    if protocol.get("protocol_state") != "frozen":
        raise ValueError("Expected a frozen V5 or V5.1 protocol")
    baseline = protocol["baseline"]
    domain = V5RequirementDomain(float(baseline["cl"]), float(baseline["area"]))
    domain.validate()
    return domain


def main() -> None:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--request")
    group.add_argument("--request-file", type=Path)
    parser.add_argument("--protocol", type=Path, default=PROJECT_ROOT / "results_v5/protocol_v5_1/task_aware_protocol_v5_1.json")
    parser.add_argument("--max-attempts", type=int, default=2)
    parser.add_argument("--check-config", action="store_true")
    args = parser.parse_args()
    if args.check_config:
        config = DeepSeekConfig.from_env()
        print(json.dumps(config.safe_dict(), ensure_ascii=False, indent=2))
        return
    if args.request is None and args.request_file is None:
        raise SystemExit("--request or --request-file is required")
    if args.max_attempts < 1:
        parser.error("--max-attempts must be positive")
    try:
        domain = load_domain(args.protocol)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(f"Cannot load local protocol. Use --protocol PATH: {exc}")
    config = DeepSeekConfig.from_env()
    request = args.request if args.request is not None else args.request_file.read_text(encoding="utf-8").strip()
    compiler = V5RequirementCompiler(
        domain,
        extractor=DeepSeekExtractor(
            config,
            system_prompt=V5_SYSTEM_PROMPT,
            example_request=None,
            example_output=None,
        ),
    )
    result = compiler.compile(request, max_attempts=args.max_attempts)
    print(json.dumps(_serializable(result), ensure_ascii=False, indent=2))
    raise SystemExit({"ready": 0, "clarification": 2, "rejected": 3, None: 4}[result.get("execution_status")])


if __name__ == "__main__":
    main()
