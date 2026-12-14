import json
import unittest

from src.requirements import (
    DeterministicRequirementValidator,
    RequirementCompiler,
    RequirementCompilerConfig,
    StaticSequenceExtractor,
    SupportedRequirementDomain,
)


def valid_extraction(**overrides):
    data = {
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
    data.update(overrides)
    return data


class RequirementCompilerTests(unittest.TestCase):
    def setUp(self):
        domain = SupportedRequirementDomain.from_frozen_expanded_protocol(
            baseline_cl=0.60,
            baseline_area=0.08,
        )
        self.validator = DeterministicRequirementValidator(domain)

    def compile(self, *outputs, max_attempts=None, request="design a glider airfoil"):
        extractor = StaticSequenceExtractor(outputs=list(outputs))
        compiler = RequirementCompiler(
            extractor=extractor,
            validator=self.validator,
            config=RequirementCompilerConfig(
                max_attempts=max_attempts or len(outputs)
            ),
        )
        return compiler.compile(request), extractor

    def test_ready_derives_frozen_profile_weights(self):
        result, _ = self.compile(valid_extraction())
        self.assertEqual(result.execution_status, "ready")
        self.assertTrue(result.is_executable)
        self.assertEqual(result.executable_requirement.task_profile, "glider")
        self.assertEqual(
            result.executable_requirement.condition_vector(),
            (0.6, 1.0, 1.02, 0.9, 0.1, 0.0),
        )
        serialized = result.executable_requirement.as_dict()
        self.assertEqual((serialized["area_min"], serialized["area_max"]), (0.08, 0.0816))
        self.assertEqual(serialized["area_definition"], "unit-chord sectional area A/c^2")
        self.assertEqual(serialized["area_normalization"]["reference_airfoil"], "NACA2412")
        self.assertEqual(serialized["area_normalization"]["reference_area"], 0.08)

    def test_reference_area_must_be_positive(self):
        with self.assertRaisesRegex(ValueError, "baseline_area"):
            SupportedRequirementDomain.from_frozen_expanded_protocol(0.60, 0.0)

    def test_general_profile_uses_balanced_purpose_display_label(self):
        result, _ = self.compile(
            valid_extraction(
                task_profile="general",
                profile_candidates=["general"],
                profile_evidence=["balanced"],
            ),
            request="design a balanced airfoil",
        )
        self.assertEqual(result.execution_status, "ready")
        self.assertEqual(result.executable_requirement.task_profile, "general")
        self.assertEqual(result.executable_requirement.profile_label, "balanced-purpose")

    def test_fuzzy_language_profile_with_verbatim_evidence_is_ready(self):
        result, _ = self.compile(
            valid_extraction(
                profile_resolution="inferred",
                profile_evidence=["长时间滑翔", "提高升阻比"],
            ),
            request=(
                "用于长时间滑翔，希望提高升阻比，目标升力系数0.60，"
                "单位弦长截面面积范围0.0800至0.0816。"
            ),
        )
        self.assertEqual(result.execution_status, "ready")
        self.assertEqual(result.executable_requirement.task_profile, "glider")

    def test_ambiguous_profile_requests_clarification(self):
        result, _ = self.compile(
            valid_extraction(
                task_profile=None,
                profile_resolution="ambiguous",
                profile_candidates=["glider", "cruise"],
                profile_evidence=["升阻比高一些"],
            ),
            request=(
                "希望升阻比高一些，目标升力系数0.60，面积范围0.0800至0.0816。"
            ),
        )
        self.assertEqual(result.execution_status, "clarification")
        self.assertFalse(result.is_executable)
        self.assertIn(
            "ambiguous_task_profile",
            {item.code for item in result.issues},
        )

    def test_missing_profile_requests_clarification(self):
        result, _ = self.compile(
            valid_extraction(
                task_profile=None,
                profile_resolution="missing",
                profile_candidates=[],
                profile_evidence=[],
                missing_fields=["task_profile"],
            ),
            request="目标升力系数0.60，面积范围0.0800至0.0816。",
        )
        self.assertEqual(result.execution_status, "clarification")
        self.assertIn(
            "missing_task_profile",
            {item.code for item in result.issues},
        )

    def test_profile_evidence_must_be_present_in_request(self):
        result, _ = self.compile(
            valid_extraction(
                profile_resolution="inferred",
                profile_evidence=["长时间滑翔"],
            ),
            request="设计一个翼型，目标升力系数0.60，面积范围0.0800至0.0816。",
        )
        self.assertEqual(result.execution_status, "clarification")
        self.assertIn(
            "unverifiable_profile_evidence",
            {item.code for item in result.issues},
        )

    def test_resolved_profile_requires_one_matching_candidate(self):
        result, _ = self.compile(
            valid_extraction(
                profile_candidates=["glider", "cruise"],
            )
        )
        self.assertEqual(result.execution_status, "clarification")
        self.assertIn(
            "inconsistent_profile_candidates",
            {item.code for item in result.issues},
        )

    def test_noncanonical_profile_label_fails_schema_validation(self):
        result, _ = self.compile(
            valid_extraction(task_profile="glider-oriented")
        )
        self.assertIsNone(result.execution_status)
        self.assertIn("task_profile must be one of", result.compiler_error)

    def test_missing_target_cl_requests_clarification(self):
        result, _ = self.compile(
            valid_extraction(target_cl=None, missing_fields=["target_cl"])
        )
        self.assertEqual(result.execution_status, "clarification")
        self.assertFalse(result.is_executable)
        self.assertIn("missing_target_cl", {item.code for item in result.issues})

    def test_outside_supported_target_is_rejected(self):
        result, _ = self.compile(valid_extraction(target_cl=0.90))
        self.assertEqual(result.execution_status, "rejected")
        self.assertIn("unsupported_target_cl", {item.code for item in result.issues})

    def test_explicit_continuous_weights_override_profile_defaults(self):
        result, _ = self.compile(
            valid_extraction(
                requested_ld_weight=0.50,
                requested_area_weight=0.50,
            )
        )
        self.assertEqual(result.execution_status, "ready")
        self.assertEqual(result.executable_requirement.ld_weight, 0.50)
        self.assertEqual(result.executable_requirement.area_weight, 0.50)

    def test_incomplete_weights_request_clarification(self):
        result, _ = self.compile(
            valid_extraction(requested_ld_weight=0.90)
        )
        self.assertEqual(result.execution_status, "clarification")
        self.assertIn(
            "incomplete_preference_weights", {item.code for item in result.issues}
        )

    def test_cargo_profile_inherits_frozen_thickness(self):
        result, _ = self.compile(
            valid_extraction(
                task_profile="cargo",
                profile_candidates=["cargo"],
                profile_evidence=["cargo"],
                area_min=0.0784,
                area_max=0.0800,
            ),
            request="design a cargo airfoil",
        )
        self.assertEqual(result.execution_status, "ready")
        self.assertEqual(
            result.executable_requirement.minimum_thickness_ratio,
            0.12,
        )

    def test_supported_explicit_thickness_is_independent_of_profile_label(self):
        result, _ = self.compile(
            valid_extraction(minimum_thickness_ratio=0.12)
        )
        self.assertEqual(result.execution_status, "ready")
        self.assertEqual(result.executable_requirement.minimum_thickness_ratio, 0.12)

    def test_changed_operating_condition_is_rejected(self):
        result, _ = self.compile(
            valid_extraction(
                requested_operating_conditions={
                    "alpha_deg": 5.0,
                    "reynolds": 1.0e6,
                    "mach": 0.0,
                }
            )
        )
        self.assertEqual(result.execution_status, "rejected")
        self.assertIn(
            "unsupported_operating_condition",
            {item.code for item in result.issues},
        )

    def test_schema_retry_and_code_fence_repair_are_audited(self):
        fenced = "```json\n" + json.dumps(valid_extraction()) + "\n```"
        result, extractor = self.compile(
            '{"schema_version": "wrong"}',
            fenced,
            max_attempts=2,
        )
        self.assertEqual(result.execution_status, "ready")
        self.assertEqual(result.attempts, 2)
        self.assertIn("stripped_json_code_fence", result.repairs)
        self.assertTrue(extractor.calls[1]["feedback"])

    def test_invalid_json_after_retries_is_compiler_error_not_rejection(self):
        result, _ = self.compile("not-json", "still-not-json", max_attempts=2)
        self.assertIsNone(result.execution_status)
        self.assertIsNotNone(result.compiler_error)
        self.assertEqual(result.issues[0].kind, "compiler_error")
        self.assertFalse(result.is_executable)

    def test_ready_result_adapts_to_existing_task_requirement(self):
        result, _ = self.compile(valid_extraction())
        requirement = result.executable_requirement.to_task_requirement(
            condition_id="request-001",
            baseline_cl=0.60,
        )
        self.assertEqual(requirement.task, "glider")
        self.assertEqual(requirement.split, "request")
        self.assertAlmostEqual(requirement.target_cl_scale, 1.0)

    def test_empty_request_does_not_call_extractor(self):
        result, extractor = self.compile(valid_extraction(), request="   ")
        self.assertEqual(result.execution_status, "clarification")
        self.assertEqual(result.attempts, 0)
        self.assertFalse(extractor.calls)


if __name__ == "__main__":
    unittest.main()
