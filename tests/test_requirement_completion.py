import unittest

from src.requirements import (
    DeterministicRequirementValidator,
    RequirementCompiler,
    RequirementCompilerConfig,
    StaticSequenceExtractor,
    SupportedRequirementDomain,
)


def extraction(**overrides):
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


def compile_once(raw, *, request="design a glider airfoil"):
    extractor = StaticSequenceExtractor(outputs=[raw])
    compiler = RequirementCompiler(
        extractor=extractor,
        validator=DeterministicRequirementValidator(
            SupportedRequirementDomain.from_frozen_expanded_protocol(0.60, 0.08)
        ),
        config=RequirementCompilerConfig(max_attempts=1),
    )
    return compiler, compiler.compile(request), extractor


class RequirementCompletionTests(unittest.TestCase):
    def test_clear_profile_proposes_frozen_defaults_and_waits(self):
        compiler, result, extractor = compile_once(
            extraction(
                target_cl=None,
                area_min=None,
                area_max=None,
                missing_fields=[
                    "target_cl",
                    "area_min",
                    "area_max",
                ],
            )
        )
        self.assertEqual(result.execution_status, "clarification")
        self.assertFalse(result.is_executable)
        self.assertEqual(len(result.completion_options), 1)
        proposal = result.completion_options[0]
        self.assertEqual(proposal.task_profile, "glider")
        self.assertEqual(proposal.target_cl, 0.60)
        self.assertEqual(
            (proposal.area_min_ratio, proposal.area_max_ratio),
            (1.00, 1.02),
        )
        self.assertEqual((proposal.area_min, proposal.area_max), (0.08, 0.0816))
        self.assertTrue(proposal.requires_confirmation)
        proposal_data = proposal.as_dict()
        self.assertEqual(proposal_data["area_min"], 0.08)
        self.assertEqual(proposal_data["area_max"], 0.0816)
        self.assertEqual(proposal_data["area_min_ratio"], 1.0)
        self.assertEqual(proposal_data["area_max_ratio"], 1.02)

        confirmed = compiler.confirm(result, proposal.proposal_id)
        self.assertEqual(confirmed.execution_status, "ready")
        self.assertTrue(confirmed.is_executable)
        self.assertEqual(confirmed.confirmed_proposal_id, proposal.proposal_id)
        self.assertIsNotNone(confirmed.original_raw_extraction)
        self.assertIsNone(confirmed.original_raw_extraction.target_cl)
        confirmed_data = confirmed.as_dict()
        self.assertIsNone(confirmed_data["completion_proposal"])
        self.assertEqual(confirmed_data["completion_options"], [])
        self.assertEqual(
            confirmed_data["applied_completion"]["proposal_id"],
            proposal.proposal_id,
        )
        self.assertEqual(len(extractor.calls), 1)

    def test_cargo_template_uses_high_area_training_pair_and_thickness(self):
        compiler, result, _ = compile_once(
            extraction(
                task_profile="cargo",
                profile_candidates=["cargo"],
                profile_evidence=["cargo"],
                target_cl=None,
                area_min=None,
                area_max=None,
                missing_fields=[
                    "target_cl",
                    "area_min",
                    "area_max",
                ],
            ),
            request="design a cargo airfoil",
        )
        proposal = result.completion_options[0]
        self.assertEqual(
            (proposal.area_min_ratio, proposal.area_max_ratio),
            (1.06, 1.08),
        )
        confirmed = compiler.confirm(result, proposal.proposal_id)
        self.assertEqual(confirmed.execution_status, "ready")
        self.assertEqual(
            confirmed.executable_requirement.minimum_thickness_ratio,
            0.12,
        )

    def test_partial_area_interval_preserves_user_bound(self):
        compiler, result, _ = compile_once(
            extraction(
                area_min=0.0816,
                area_max=None,
                missing_fields=["area_max"],
            )
        )
        proposal = result.completion_options[0]
        self.assertEqual(proposal.area_min_ratio, 1.02)
        self.assertAlmostEqual(proposal.area_max_ratio, 1.04)
        self.assertEqual(proposal.filled_fields[0], "area_max")
        self.assertIn("requested_ld_weight", proposal.filled_fields)
        self.assertEqual(
            dict(proposal.value_sources)["area_max"],
            "fixed_internal_ratio_interval_width_0.02",
        )
        confirmed = compiler.confirm(result, proposal.proposal_id)
        self.assertEqual(confirmed.execution_status, "ready")

    def test_ambiguous_profile_offers_candidates_and_balanced_fallback(self):
        compiler, result, extractor = compile_once(
            extraction(
                task_profile=None,
                profile_resolution="ambiguous",
                profile_candidates=["glider", "cruise"],
                profile_evidence=["high L/D"],
                target_cl=None,
                area_min=None,
                area_max=None,
                missing_fields=[
                    "target_cl",
                    "area_min",
                    "area_max",
                ],
            ),
            request="I want high L/D",
        )
        self.assertEqual(result.execution_status, "clarification")
        self.assertEqual(
            [item.task_profile for item in result.completion_options],
            ["general", "glider", "cruise"],
        )
        self.assertEqual(
            result.completion_options[0].option_kind,
            "continuous_profile_blend",
        )

        selected = result.completion_options[0]
        confirmed = compiler.confirm(result, selected.proposal_id)
        self.assertEqual(confirmed.execution_status, "ready")
        self.assertEqual(confirmed.executable_requirement.task_profile, "general")
        expected = (0.60, 1.01, 1.03, 0.80, 0.20, 0.0)
        for actual, target in zip(
            confirmed.executable_requirement.condition_vector(), expected
        ):
            self.assertAlmostEqual(actual, target)
        self.assertEqual(len(extractor.calls), 1)

    def test_ambiguous_profile_with_complete_numbers_still_requires_selection(self):
        compiler, result, _ = compile_once(
            extraction(
                task_profile=None,
                profile_resolution="ambiguous",
                profile_candidates=["glider", "cruise"],
                profile_evidence=["high L/D"],
            ),
            request="I want high L/D",
        )
        self.assertEqual(len(result.completion_options), 3)
        self.assertEqual(
            result.completion_options[0].filled_fields,
            (
                "task_profile",
                "requested_ld_weight",
                "requested_area_weight",
            ),
        )
        confirmed = compiler.confirm(
            result,
            result.completion_options[1].proposal_id,
        )
        self.assertEqual(confirmed.execution_status, "ready")
        self.assertEqual(confirmed.executable_requirement.task_profile, "glider")

    def test_complete_numbers_resolve_an_omitted_profile_without_overwriting_weights(self):
        _, result, _ = compile_once(
            extraction(
                task_profile=None, profile_resolution="missing", profile_candidates=[],
                profile_evidence=[], requested_ld_weight=.72, requested_area_weight=.28,
                missing_fields=["task_profile"],
            ),
            request="CL 0.60, area 0.0800 to 0.0816, weights 0.72 and 0.28.",
        )
        self.assertTrue(result.is_executable)
        self.assertFalse(result.completion_options)
        spec = result.executable_requirement
        self.assertEqual(spec.task_profile, "cruise")
        self.assertEqual((spec.ld_weight, spec.area_weight), (.72, .28))
        self.assertEqual(spec.maximum_cl_error_rel, .05)

    def test_profile_inference_with_missing_lift_still_needs_confirmation(self):
        compiler, result, _ = compile_once(
            extraction(
                task_profile=None,
                profile_resolution="missing",
                profile_candidates=[],
                profile_evidence=[],
                requested_ld_weight=0.72,
                requested_area_weight=0.28,
                target_cl=None,
                missing_fields=["task_profile", "target_cl"],
            ),
            request="Area 0.0800 to 0.0816, weights 0.72 and 0.28.",
        )
        self.assertEqual(result.execution_status, "clarification")
        self.assertEqual(len(result.completion_options), 1)
        proposal = result.completion_options[0]
        self.assertEqual(proposal.task_profile, "cruise")
        self.assertEqual(proposal.ld_weight, 0.72)
        self.assertEqual(proposal.maximum_cl_error_rel, 0.05)
        confirmed = compiler.confirm(result, proposal.proposal_id)
        self.assertEqual(confirmed.execution_status, "ready")
        self.assertEqual(confirmed.executable_requirement.ld_weight, 0.72)

    def test_rejected_or_conflicting_requests_receive_no_default(self):
        _, rejected, _ = compile_once(extraction(target_cl=0.90))
        self.assertEqual(rejected.execution_status, "rejected")
        self.assertFalse(rejected.completion_options)

        _, conflicting, _ = compile_once(
            extraction(
                target_cl=None,
                missing_fields=["target_cl"],
                conflicting_fields=["target_cl"],
            )
        )
        self.assertEqual(conflicting.execution_status, "clarification")
        self.assertFalse(conflicting.completion_options)

    def test_unknown_proposal_cannot_be_confirmed(self):
        compiler, result, _ = compile_once(
            extraction(target_cl=None, missing_fields=["target_cl"])
        )
        with self.assertRaisesRegex(ValueError, "does not belong"):
            compiler.confirm(result, "proposal-not-from-this-result")

    def test_serialized_result_separates_single_and_multiple_proposals(self):
        _, single, _ = compile_once(
            extraction(target_cl=None, missing_fields=["target_cl"])
        )
        single_data = single.as_dict()
        self.assertIsNotNone(single_data["completion_proposal"])
        self.assertEqual(single_data["completion_options"], [])

        _, multiple, _ = compile_once(
            extraction(
                task_profile=None,
                profile_resolution="ambiguous",
                profile_candidates=["glider", "cruise"],
                profile_evidence=["high L/D"],
            ),
            request="I want high L/D",
        )
        multiple_data = multiple.as_dict()
        self.assertIsNone(multiple_data["completion_proposal"])
        self.assertEqual(len(multiple_data["completion_options"]), 3)


if __name__ == "__main__":
    unittest.main()
