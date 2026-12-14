"""Validation-driven natural-language requirement compiler."""

from .compiler import RequirementCompiler, RequirementCompilerConfig
from .completion import (
    COMPLETION_TEMPLATE_VERSION,
    DEFAULT_AREA_RATIO_INTERVAL_WIDTH,
    TASK_COMPLETION_TEMPLATES,
    RequirementCompletionEngine,
    TaskCompletionTemplate,
)
from .deepseek import (
    DEEPSEEK_DEFAULT_BASE_URL,
    DEEPSEEK_DEFAULT_ENV_FILE,
    DEEPSEEK_DEFAULT_MODEL,
    DeepSeekConfig,
    DeepSeekExtractor,
    load_deepseek_env_file,
)
from .extractor import (
    CallableExtractor,
    RequirementExtractor,
    StaticSequenceExtractor,
    SYSTEM_PROMPT,
)
from .models import (
    CompilerIssue,
    CompilerResult,
    CompletionProposal,
    ExecutableRequirement,
    ExtractionResponse,
    RawRequirementExtraction,
    RequestedOperatingConditions,
    ProfileResolution,
)
from .schema import (
    PROFILE_RESOLUTION_VALUES,
    REQUIREMENT_JSON_SCHEMA,
    REQUIREMENT_SCHEMA_VERSION,
    TASK_PROFILE_VALUES,
)
from .validator import (
    DeterministicRequirementValidator,
    SupportedRequirementDomain,
    ValidationOutcome,
)
from .v5 import (
    V5CompiledSpecification,
    V5RequirementCompiler,
    V5RequirementDomain,
    V5_REQUIREMENT_JSON_SCHEMA,
    V5_REQUIREMENT_SCHEMA_VERSION,
    compile_v5_mapping,
    propose_v5_infeasibility_repair,
)
from .v5_baselines import (
    fixed_default_specification,
    literal_parser_specification,
    random_valid_specification,
)

__all__ = [
    "CallableExtractor",
    "CompilerIssue",
    "CompilerResult",
    "CompletionProposal",
    "COMPLETION_TEMPLATE_VERSION",
    "DEFAULT_AREA_RATIO_INTERVAL_WIDTH",
    "DEEPSEEK_DEFAULT_BASE_URL",
    "DEEPSEEK_DEFAULT_ENV_FILE",
    "DEEPSEEK_DEFAULT_MODEL",
    "DeepSeekConfig",
    "DeepSeekExtractor",
    "DeterministicRequirementValidator",
    "ExecutableRequirement",
    "ExtractionResponse",
    "RawRequirementExtraction",
    "RequestedOperatingConditions",
    "ProfileResolution",
    "PROFILE_RESOLUTION_VALUES",
    "RequirementCompiler",
    "RequirementCompilerConfig",
    "RequirementCompletionEngine",
    "RequirementExtractor",
    "REQUIREMENT_JSON_SCHEMA",
    "REQUIREMENT_SCHEMA_VERSION",
    "TASK_PROFILE_VALUES",
    "StaticSequenceExtractor",
    "SupportedRequirementDomain",
    "SYSTEM_PROMPT",
    "TASK_COMPLETION_TEMPLATES",
    "ValidationOutcome",
    "TaskCompletionTemplate",
    "load_deepseek_env_file",
    "V5CompiledSpecification",
    "V5RequirementCompiler",
    "V5RequirementDomain",
    "V5_REQUIREMENT_JSON_SCHEMA",
    "V5_REQUIREMENT_SCHEMA_VERSION",
    "compile_v5_mapping",
    "propose_v5_infeasibility_repair",
    "fixed_default_specification",
    "literal_parser_specification",
    "random_valid_specification",
]
