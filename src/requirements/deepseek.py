"""DeepSeek API adapter for the requirement-extraction stage."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from .extractor import SYSTEM_PROMPT
from .models import ExtractionResponse


DEEPSEEK_DEFAULT_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_DEFAULT_MODEL = "deepseek-v4-pro"
DEEPSEEK_DEFAULT_ENV_FILE = Path(__file__).resolve().parents[2] / ".env"

_DEEPSEEK_ENV_KEYS = frozenset(
    {
        "DEEPSEEK_API_KEY",
        "DEEPSEEK_BASE_URL",
        "DEEPSEEK_MODEL",
        "DEEPSEEK_TEMPERATURE",
        "DEEPSEEK_MAX_TOKENS",
        "DEEPSEEK_TIMEOUT_SECONDS",
        "DEEPSEEK_THINKING",
    }
)

_EXAMPLE_REQUEST = (
    "用于长时间滑翔，希望提高升阻比，目标升力系数0.60，"
    "单位弦长截面面积 A/c^2 范围为0.082109574至0.083751766。"
)

_EXAMPLE_OUTPUT = {
    "schema_version": "requirement-extraction-v4",
    "task_profile": "glider",
    "profile_resolution": "inferred",
    "profile_candidates": ["glider"],
    "profile_evidence": ["长时间滑翔", "提高升阻比"],
    "target_cl": 0.60,
    "area_min": 0.082109574,
    "area_max": 0.083751766,
    "requested_ld_weight": None,
    "requested_area_weight": None,
    "minimum_thickness_ratio": None,
    "requested_operating_conditions": {
        "alpha_deg": None,
        "reynolds": None,
        "mach": None,
    },
    "missing_fields": [],
    "conflicting_fields": [],
    "unsupported_fields": [],
}


@dataclass(frozen=True)
class DeepSeekConfig:
    """Non-secret and secret settings used to construct a DeepSeek client."""

    api_key: str
    base_url: str = DEEPSEEK_DEFAULT_BASE_URL
    model: str = DEEPSEEK_DEFAULT_MODEL
    temperature: float = 0.0
    max_tokens: int = 2048
    timeout_seconds: float = 60.0
    thinking: str = "disabled"

    @classmethod
    def from_env(
        cls,
        env_file: str | os.PathLike[str] | None = None,
    ) -> "DeepSeekConfig":
        configured_file = os.environ.get("DEEPSEEK_ENV_FILE", "").strip()
        selected_file = (
            Path(env_file)
            if env_file is not None
            else Path(configured_file)
            if configured_file
            else DEEPSEEK_DEFAULT_ENV_FILE
        )
        load_deepseek_env_file(selected_file)
        api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError(
                "DEEPSEEK_API_KEY is not set. Store the key in the environment, "
                "not in source code."
            )
        return cls(
            api_key=api_key,
            base_url=os.environ.get(
                "DEEPSEEK_BASE_URL", DEEPSEEK_DEFAULT_BASE_URL
            ).strip(),
            model=os.environ.get("DEEPSEEK_MODEL", DEEPSEEK_DEFAULT_MODEL).strip(),
            temperature=_env_float("DEEPSEEK_TEMPERATURE", 0.0),
            max_tokens=_env_int("DEEPSEEK_MAX_TOKENS", 2048),
            timeout_seconds=_env_float("DEEPSEEK_TIMEOUT_SECONDS", 60.0),
            thinking=os.environ.get("DEEPSEEK_THINKING", "disabled")
            .strip()
            .lower(),
        ).validated()

    def validated(self) -> "DeepSeekConfig":
        if not self.api_key.strip():
            raise ValueError("api_key must not be empty")
        if not self.base_url.strip().startswith("https://"):
            raise ValueError("base_url must be an HTTPS URL")
        if not self.model.strip():
            raise ValueError("model must not be empty")
        if self.temperature < 0.0:
            raise ValueError("temperature must be non-negative")
        if self.max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        if self.timeout_seconds <= 0.0:
            raise ValueError("timeout_seconds must be positive")
        if self.thinking not in {"enabled", "disabled"}:
            raise ValueError("thinking must be 'enabled' or 'disabled'")
        return self

    def safe_dict(self) -> dict[str, Any]:
        """Return settings suitable for logs without exposing the API key."""

        return {
            "provider": "deepseek",
            "base_url": self.base_url,
            "model": self.model,
            "temperature": float(self.temperature),
            "max_tokens": int(self.max_tokens),
            "timeout_seconds": float(self.timeout_seconds),
            "thinking": self.thinking,
            "api_key_configured": bool(self.api_key),
        }


def load_deepseek_env_file(path: str | os.PathLike[str]) -> bool:
    """Load known DeepSeek settings from a local file without overriding env."""

    env_path = Path(path).expanduser()
    if not env_path.is_file():
        return False
    for line_number, raw_line in enumerate(
        env_path.read_text(encoding="utf-8-sig").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            raise RuntimeError(
                f"Invalid environment entry at {env_path}:{line_number}"
            )
        name, value = line.split("=", 1)
        name = name.strip()
        if name not in _DEEPSEEK_ENV_KEYS:
            continue
        value = value.strip()
        if (
            len(value) >= 2
            and value[0] == value[-1]
            and value[0] in {"'", '"'}
        ):
            value = value[1:-1]
        os.environ.setdefault(name, value)
    return True


class DeepSeekExtractor:
    """Extract fields with DeepSeek JSON Output and return auditable metadata."""

    def __init__(
        self,
        config: DeepSeekConfig | None = None,
        *,
        client: Any | None = None,
        system_prompt: str = SYSTEM_PROMPT,
        example_request: str | None = _EXAMPLE_REQUEST,
        example_output: Mapping[str, Any] | None = _EXAMPLE_OUTPUT,
    ):
        self.config = (config or DeepSeekConfig.from_env()).validated()
        self.system_prompt = str(system_prompt)
        self.example_request = example_request
        self.example_output = None if example_output is None else dict(example_output)
        if client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise RuntimeError(
                    "The OpenAI Python SDK is required for DeepSeek. "
                    "Install the project requirements first."
                ) from exc
            client = OpenAI(
                api_key=self.config.api_key,
                base_url=self.config.base_url,
                timeout=self.config.timeout_seconds,
            )
        self.client = client

    def extract(
        self,
        request: str,
        *,
        schema: Mapping[str, Any],
        attempt: int,
        feedback: Sequence[str],
    ) -> ExtractionResponse:
        response = self.client.chat.completions.create(
            model=self.config.model,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {
                    "role": "user",
                    "content": _build_user_prompt(
                        request=request,
                        schema=schema,
                        feedback=feedback,
                        example_request=self.example_request,
                        example_output=self.example_output,
                    ),
                },
            ],
            response_format={"type": "json_object"},
            temperature=float(self.config.temperature),
            max_tokens=int(self.config.max_tokens),
            stream=False,
            extra_body={"thinking": {"type": self.config.thinking}},
        )
        choices = getattr(response, "choices", None)
        if not choices:
            raise RuntimeError("DeepSeek returned no completion choices")
        message = getattr(choices[0], "message", None)
        content = None if message is None else getattr(message, "content", None)
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("DeepSeek returned empty JSON content")

        metadata = self.config.safe_dict()
        metadata.update(
            {
                "attempt": int(attempt),
                "response_id": getattr(response, "id", None),
                "resolved_model": getattr(response, "model", None),
                "finish_reason": getattr(choices[0], "finish_reason", None),
                "called_at_utc": datetime.now(timezone.utc).isoformat(),
                "usage": _serializable_usage(getattr(response, "usage", None)),
            }
        )
        return ExtractionResponse(content=content, metadata=metadata)


def _build_user_prompt(
    *,
    request: str,
    schema: Mapping[str, Any],
    feedback: Sequence[str],
    example_request: str | None = _EXAMPLE_REQUEST,
    example_output: Mapping[str, Any] | None = _EXAMPLE_OUTPUT,
) -> str:
    blocks = [
        "Extract the following design request and return one JSON object.",
        f"DESIGN REQUEST:\n{request}",
        "REQUIRED JSON SCHEMA:\n"
        + json.dumps(schema, ensure_ascii=False, sort_keys=True),
    ]
    if example_request is not None and example_output is not None:
        blocks.extend(
            [
                "EXAMPLE DESIGN REQUEST:\n" + str(example_request),
                "EXAMPLE JSON OUTPUT:\n"
                + json.dumps(example_output, ensure_ascii=False, sort_keys=True),
            ]
        )
    if feedback:
        blocks.append(
            "THE PREVIOUS OUTPUT FAILED LOCAL VALIDATION. CORRECT THESE ERRORS:\n"
            + "\n".join(f"- {item}" for item in feedback)
        )
    return "\n\n".join(blocks)


def _serializable_usage(value: Any) -> Any:
    if value is None:
        return None
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if isinstance(value, Mapping):
        return dict(value)
    return str(value)


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return float(default)
    try:
        return float(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be a number") from exc


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return int(default)
    try:
        return int(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer") from exc
