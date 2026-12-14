import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.requirements import (
    DEEPSEEK_DEFAULT_BASE_URL,
    DEEPSEEK_DEFAULT_MODEL,
    DeepSeekConfig,
    DeepSeekExtractor,
    DeterministicRequirementValidator,
    REQUIREMENT_JSON_SCHEMA,
    RequirementCompiler,
    RequirementCompilerConfig,
    SupportedRequirementDomain,
)


def valid_json_content():
    return json.dumps(
        {
        "schema_version": "requirement-extraction-v4",
            "task_profile": "glider",
            "profile_resolution": "explicit",
            "profile_candidates": ["glider"],
            "profile_evidence": ["glider"],
            "target_cl": 0.60,
            "area_min": 0.0800,
            "area_max": 0.0816,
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
    )


def fake_response(content, *, response_id="response-1"):
    return SimpleNamespace(
        id=response_id,
        model="deepseek-v4-pro-resolved-test",
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content),
                finish_reason="stop",
            )
        ],
        usage={"prompt_tokens": 100, "completion_tokens": 80},
    )


class FakeCompletions:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.responses.pop(0)


def fake_client(*responses):
    completions = FakeCompletions(responses)
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=completions)
    )
    return client, completions


class DeepSeekConfigTests(unittest.TestCase):
    def test_environment_configuration_uses_official_defaults_and_redacts_key(self):
        with patch.dict(
            os.environ,
            {"DEEPSEEK_API_KEY": "secret-test-key"},
            clear=True,
        ):
            config = DeepSeekConfig.from_env()
        self.assertEqual(config.base_url, DEEPSEEK_DEFAULT_BASE_URL)
        self.assertEqual(config.model, DEEPSEEK_DEFAULT_MODEL)
        self.assertEqual(config.thinking, "disabled")
        safe = config.safe_dict()
        self.assertTrue(safe["api_key_configured"])
        self.assertNotIn("secret-test-key", json.dumps(safe))

    def test_missing_api_key_fails_before_any_api_call(self):
        with TemporaryDirectory() as directory:
            missing_file = Path(directory) / "missing.env"
            with patch.dict(os.environ, {}, clear=True):
                with self.assertRaisesRegex(RuntimeError, "DEEPSEEK_API_KEY"):
                    DeepSeekConfig.from_env(missing_file)

    def test_configuration_is_loaded_from_one_local_file(self):
        with TemporaryDirectory() as directory:
            env_file = Path(directory) / ".env"
            env_file.write_text(
                "\n".join(
                    [
                        "DEEPSEEK_API_KEY=file-secret-key",
                        "DEEPSEEK_MODEL=deepseek-test-model",
                        "DEEPSEEK_MAX_TOKENS=1024",
                        "DEEPSEEK_THINKING=enabled",
                    ]
                ),
                encoding="utf-8",
            )
            with patch.dict(os.environ, {}, clear=True):
                config = DeepSeekConfig.from_env(env_file)
        self.assertEqual(config.api_key, "file-secret-key")
        self.assertEqual(config.model, "deepseek-test-model")
        self.assertEqual(config.max_tokens, 1024)
        self.assertEqual(config.thinking, "enabled")

    def test_process_environment_overrides_local_file(self):
        with TemporaryDirectory() as directory:
            env_file = Path(directory) / ".env"
            env_file.write_text(
                "DEEPSEEK_API_KEY=file-key\nDEEPSEEK_MODEL=file-model\n",
                encoding="utf-8",
            )
            with patch.dict(
                os.environ,
                {
                    "DEEPSEEK_API_KEY": "environment-key",
                    "DEEPSEEK_MODEL": "environment-model",
                },
                clear=True,
            ):
                config = DeepSeekConfig.from_env(env_file)
        self.assertEqual(config.api_key, "environment-key")
        self.assertEqual(config.model, "environment-model")


class DeepSeekExtractorTests(unittest.TestCase):
    def setUp(self):
        self.config = DeepSeekConfig(api_key="secret-test-key")

    def test_json_output_request_and_metadata(self):
        client, completions = fake_client(fake_response(valid_json_content()))
        extractor = DeepSeekExtractor(self.config, client=client)
        response = extractor.extract(
            "design a glider airfoil",
            schema=REQUIREMENT_JSON_SCHEMA,
            attempt=1,
            feedback=(),
        )

        self.assertEqual(response.content, valid_json_content())
        call = completions.calls[0]
        self.assertEqual(call["model"], DEEPSEEK_DEFAULT_MODEL)
        self.assertEqual(call["response_format"], {"type": "json_object"})
        self.assertEqual(call["temperature"], 0.0)
        self.assertEqual(
            call["extra_body"], {"thinking": {"type": "disabled"}}
        )
        self.assertFalse(call["stream"])
        user_prompt = call["messages"][1]["content"]
        self.assertIn("REQUIRED JSON SCHEMA", user_prompt)
        self.assertIn("EXAMPLE DESIGN REQUEST", user_prompt)
        self.assertIn("EXAMPLE JSON OUTPUT", user_prompt)
        system_prompt = call["messages"][0]["content"]
        self.assertIn("TASK PROFILE ROUTING IS CLOSED-SET", system_prompt)
        self.assertIn("absolute nondimensional sectional areas A/c^2", system_prompt)
        self.assertIn("profile_evidence", system_prompt)
        self.assertIn('"area_min"', user_prompt)
        self.assertNotIn('"area_min_ratio"', user_prompt)
        for profile in ("glider", "cargo", "cruise", "general"):
            self.assertIn(profile, system_prompt)
        self.assertEqual(
            response.metadata["resolved_model"],
            "deepseek-v4-pro-resolved-test",
        )
        self.assertNotIn("secret-test-key", json.dumps(response.metadata))

    def test_empty_json_content_becomes_retryable_provider_failure(self):
        client, _ = fake_client(fake_response(""))
        extractor = DeepSeekExtractor(self.config, client=client)
        with self.assertRaisesRegex(RuntimeError, "empty JSON content"):
            extractor.extract(
                "design request",
                schema=REQUIREMENT_JSON_SCHEMA,
                attempt=1,
                feedback=(),
            )

    def test_compiler_retries_after_empty_content(self):
        client, completions = fake_client(
            fake_response("", response_id="empty-response"),
            fake_response(valid_json_content(), response_id="valid-response"),
        )
        extractor = DeepSeekExtractor(self.config, client=client)
        compiler = RequirementCompiler(
            extractor=extractor,
            validator=DeterministicRequirementValidator(
                SupportedRequirementDomain.from_frozen_expanded_protocol(0.60, 0.08)
            ),
            config=RequirementCompilerConfig(max_attempts=2),
        )
        result = compiler.compile("design a glider airfoil")

        self.assertEqual(result.execution_status, "ready")
        self.assertEqual(result.attempts, 2)
        self.assertEqual(len(completions.calls), 2)
        second_prompt = completions.calls[1]["messages"][1]["content"]
        self.assertIn("PREVIOUS OUTPUT FAILED", second_prompt)
        self.assertIn("empty JSON content", second_prompt)


if __name__ == "__main__":
    unittest.main()
