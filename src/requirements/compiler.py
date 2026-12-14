"""Two-stage requirement compiler with an explicit execution gate."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from .completion import RequirementCompletionEngine
from .extractor import RequirementExtractor, prompt_hash
from .models import CompilerIssue, CompilerResult, RawRequirementExtraction
from .schema import (
    REQUIREMENT_JSON_SCHEMA,
    SchemaValidationError,
    parse_json_object,
    schema_hash,
    validate_extraction_mapping,
)
from .validator import DeterministicRequirementValidator


@dataclass(frozen=True)
class RequirementCompilerConfig:
    max_attempts: int = 2
    allow_code_fence_repair: bool = True

    def validate(self) -> None:
        if self.max_attempts <= 0:
            raise ValueError("max_attempts must be positive")


class RequirementCompiler:
    """Compile free text while keeping LLM extraction and execution separate."""

    def __init__(
        self,
        *,
        extractor: RequirementExtractor,
        validator: DeterministicRequirementValidator,
        completion_engine: RequirementCompletionEngine | None = None,
        config: RequirementCompilerConfig | None = None,
    ):
        self.extractor = extractor
        self.validator = validator
        self.completion_engine = completion_engine or RequirementCompletionEngine(
            validator.domain
        )
        self.config = config or RequirementCompilerConfig()
        self.config.validate()

    def compile(self, request: str) -> CompilerResult:
        request_text = str(request).strip()
        if not request_text:
            issue = CompilerIssue(
                code="empty_request",
                field="request",
                kind="clarification",
                message="A non-empty design request is required.",
            )
            return CompilerResult(
                request_text=request_text,
                execution_status="clarification",
                raw_extraction=None,
                executable_requirement=None,
                issues=(issue,),
                attempts=0,
                schema_hash=schema_hash(),
                prompt_hash=prompt_hash(),
            )

        feedback: list[str] = []
        repairs: list[str] = []
        raw_outputs: list[Any] = []
        metadata: list[dict[str, Any]] = []
        last_error = "extractor did not return a schema-valid object"

        for attempt in range(1, self.config.max_attempts + 1):
            try:
                response = self.extractor.extract(
                    request_text,
                    schema=REQUIREMENT_JSON_SCHEMA,
                    attempt=attempt,
                    feedback=tuple(feedback),
                )
                raw_outputs.append(response.content)
                metadata.append(dict(response.metadata))
                parsed, attempt_repairs = parse_json_object(
                    response.content,
                    allow_code_fence_repair=self.config.allow_code_fence_repair,
                )
                repairs.extend(attempt_repairs)
                validate_extraction_mapping(parsed)
                raw = RawRequirementExtraction.from_mapping(parsed)
                outcome = self.validator.validate(
                    raw,
                    request_text=request_text,
                )
                completion_options = ()
                if outcome.execution_status == "clarification":
                    completion_options = self.completion_engine.propose(
                        raw,
                        request_text=request_text,
                        issues=outcome.issues,
                    )
                return CompilerResult(
                    request_text=request_text,
                    execution_status=outcome.execution_status,
                    raw_extraction=raw,
                    executable_requirement=outcome.executable_requirement,
                    issues=outcome.issues,
                    attempts=attempt,
                    completion_options=completion_options,
                    confirmation_message=(
                        self.completion_engine.confirmation_message(
                            completion_options
                        )
                    ),
                    repairs=tuple(repairs),
                    raw_outputs=tuple(raw_outputs),
                    extractor_metadata=tuple(metadata),
                    schema_hash=schema_hash(),
                    prompt_hash=prompt_hash(),
                )
            except SchemaValidationError as exc:
                last_error = str(exc)
                feedback = list(exc.errors)
            except Exception as exc:  # provider failures remain infrastructure errors
                last_error = f"{type(exc).__name__}: {exc}"
                feedback = [last_error]

        issue = CompilerIssue(
            code="compiler_output_failure",
            field="extractor_output",
            kind="compiler_error",
            message=last_error,
            source="compiler",
        )
        return CompilerResult(
            request_text=request_text,
            execution_status=None,
            raw_extraction=None,
            executable_requirement=None,
            issues=(issue,),
            attempts=self.config.max_attempts,
            repairs=tuple(repairs),
            raw_outputs=tuple(raw_outputs),
            extractor_metadata=tuple(metadata),
            schema_hash=schema_hash(),
            prompt_hash=prompt_hash(),
            compiler_error=last_error,
        )

    def confirm(
        self,
        result: CompilerResult,
        proposal_id: str,
    ) -> CompilerResult:
        """Apply one proposal after explicit user confirmation, without an API call."""

        if result.execution_status != "clarification":
            raise ValueError("only a clarification result can be confirmed")
        if result.raw_extraction is None:
            raise ValueError("the compiler result has no extraction to complete")
        selected = next(
            (
                item
                for item in result.completion_options
                if item.proposal_id == str(proposal_id)
            ),
            None,
        )
        if selected is None:
            raise ValueError("proposal_id does not belong to this compiler result")

        original_raw = result.original_raw_extraction or result.raw_extraction
        completed_raw = self.completion_engine.apply(
            result.raw_extraction,
            selected,
        )
        outcome = self.validator.validate(
            completed_raw,
            request_text=result.request_text,
        )
        return CompilerResult(
            request_text=result.request_text,
            execution_status=outcome.execution_status,
            raw_extraction=completed_raw,
            original_raw_extraction=original_raw,
            executable_requirement=outcome.executable_requirement,
            issues=outcome.issues,
            attempts=result.attempts,
            completion_options=(),
            applied_completion=selected,
            confirmed_proposal_id=selected.proposal_id,
            confirmation_message=None,
            repairs=result.repairs,
            raw_outputs=result.raw_outputs,
            extractor_metadata=result.extractor_metadata,
            schema_hash=result.schema_hash,
            prompt_hash=result.prompt_hash,
            compiler_error=result.compiler_error,
        )
