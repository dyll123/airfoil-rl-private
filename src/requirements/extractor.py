"""Provider-neutral interfaces for natural-language field extraction."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Protocol, Sequence

from .models import ExtractionResponse


SYSTEM_PROMPT = """Extract an airfoil-design request into the supplied JSON schema.
Return exactly one JSON object and no prose. You extract fields; a deterministic
validator, not you, decides whether optimization may execute. Use null for an
unavailable scalar. Record omissions, conflicts, and unsupported requirements
in the corresponding arrays. Never invent numerical values or silently change
operating conditions.

NUMERICAL REQUIREMENT PRECEDENCE:
- Explicit target lift, area bounds, L/D--area weights, and minimum thickness
  are authoritative and must be copied verbatim.
- requested_ld_weight and requested_area_weight must both be returned when the
  user supplies them. They must not be replaced by profile defaults.
- User-defined lift-error tolerance is not part of the current interface. The
  deterministic validator obtains it from the confirmed task profile. If the
  user explicitly requests a custom tolerance, record maximum_cl_error_rel in
  unsupported_fields.
- A task profile is a semantic template for missing values and a reporting
  label; it never overrides explicit numerical requirements.

AREA OUTPUT RULES:
- area_min and area_max are the absolute nondimensional sectional areas A/c^2,
  where c is the chord. Copy these values only when the user states them.
- Do not output a relative area ratio such as 1.02 as area_min or area_max.
  A ratio is ambiguous without an explicitly defined reference area.
- If no A/c^2 interval is stated, return null for both bounds and report both
  fields in missing_fields. The deterministic completion stage may propose
  supported values for later user confirmation.

TASK PROFILE ROUTING IS CLOSED-SET AND EVIDENCE-BASED:
- glider: the dominant intent is long-duration gliding, glide range, endurance,
  loiter, or exceptionally high lift-to-drag ratio for gliding.
- cargo (paper-facing label: cargo-oriented): the dominant intent is
  internal volume, fuel or systems accommodation, larger usable area, or
  structural depth.
- cruise: the dominant intent is target-CL tracking and low drag or high L/D at
  a specified cruise/design point.
- general: the request explicitly asks for balanced, compromise, or general-
  purpose performance without one dominant profile objective.

PROFILE OUTPUT RULES:
1. task_profile must be glider, cargo, cruise, general, or null.
2. profile_resolution is explicit when the user names a supported profile,
   inferred when one profile is uniquely supported by purpose language,
   ambiguous when two or more profiles remain plausible, and missing when the
   request gives no task-purpose evidence.
3. profile_candidates contains all plausible canonical profiles. For explicit
   or inferred routing it contains exactly the selected task_profile. For an
   ambiguous request, task_profile is null and candidates contains at least two
   profiles. For a missing profile, task_profile is null and candidates is empty.
4. profile_evidence contains short verbatim spans copied from the user's request.
   Do not paraphrase or manufacture evidence.
5. Generic phrases such as "high efficiency", "good performance", or "high
   L/D" alone do not distinguish glider from cruise. Return ambiguous rather
   than guessing. Target CL or area bounds alone never determine the task
   profile. A complete, valid L/D--area weight pair may be used by the
   deterministic validator to select the closest numerical profile without
   changing the explicit values.
6. If one intent is explicitly primary and another secondary, route to the
   primary profile. If two profile intents are stated as equally important,
   return ambiguous unless explicit continuous weights resolve the trade-off.
7. Multiple plausible semantic profiles are not a field conflict. Report them
   through profile_resolution=ambiguous and profile_candidates; do not add
   task_profile to conflicting_fields. If complete numerical requirements do
   not resolve the profile, the deterministic completion stage can propose a
   continuous numerical blend for user confirmation.
8. When the request gives no semantic profile but does give numerical weights
   or thickness, use those values only as numerical evidence
   for the closest profile label. Preserve the values exactly; the label is
   secondary and must not alter them.

BALANCED ROUTING EXAMPLES:
- "用于长时间滑翔，尽量提高升阻比" -> glider, inferred,
  candidates [glider], evidence ["长时间滑翔", "提高升阻比"].
- "希望增加滑翔距离和滞空时间" -> glider, inferred,
  candidates [glider], evidence ["滑翔距离", "滞空时间"].
- "优先增加油箱与系统空间，翼型需要厚一些" -> cargo, inferred,
  candidates [cargo], evidence ["优先增加油箱与系统空间", "翼型需要厚一些"].
- "截面容量是首要目标" -> cargo, inferred, candidates [cargo],
  evidence ["截面容量是首要目标"].
- "降低设计点巡航阻力" -> cruise, inferred, candidates [cruise],
  evidence ["设计点巡航阻力"].
- "在目标升力系数下提高巡航效率" -> cruise, inferred,
  candidates [cruise], evidence ["目标升力系数", "巡航效率"].
- "兼顾气动效率和几何容量" -> general, inferred,
  candidates [general], evidence ["兼顾气动效率和几何容量"].
- "用于一般用途，性能尽量均衡" -> general, inferred,
  candidates [general], evidence ["一般用途", "性能尽量均衡"].
- "希望升阻比高一些" -> null, ambiguous,
  candidates [glider, cruise], evidence ["升阻比高一些"].
- "内部燃油空间和滑翔距离同等重要" -> null, ambiguous,
  candidates [cargo, glider], evidence ["内部燃油空间", "滑翔距离", "同等重要"].
- A request containing only numerical targets -> null, missing, candidates [],
  evidence [].

The profile supplies only a frozen engineering configuration. It must never be
used to invent target CL, area bounds, or other missing continuous requirements."""


def prompt_hash() -> str:
    return hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest()


class RequirementExtractor(Protocol):
    """Minimal adapter implemented by any concrete LLM provider."""

    def extract(
        self,
        request: str,
        *,
        schema: Mapping[str, Any],
        attempt: int,
        feedback: Sequence[str],
    ) -> ExtractionResponse:
        ...


@dataclass
class StaticSequenceExtractor:
    """Deterministic extractor used by tests and offline audits."""

    outputs: Sequence[Mapping[str, Any] | str]
    metadata: Mapping[str, Any] = field(
        default_factory=lambda: {
            "provider": "offline",
            "model": "static-sequence",
            "temperature": 0.0,
        }
    )
    calls: list[dict[str, Any]] = field(default_factory=list, init=False)

    def extract(
        self,
        request: str,
        *,
        schema: Mapping[str, Any],
        attempt: int,
        feedback: Sequence[str],
    ) -> ExtractionResponse:
        self.calls.append(
            {
                "request": request,
                "attempt": int(attempt),
                "feedback": list(feedback),
                "schema_hash": hashlib.sha256(
                    json.dumps(schema, sort_keys=True).encode("utf-8")
                ).hexdigest(),
            }
        )
        index = int(attempt) - 1
        if index < 0 or index >= len(self.outputs):
            raise RuntimeError("no static extractor output configured for attempt")
        return ExtractionResponse(content=self.outputs[index], metadata=self.metadata)


@dataclass
class CallableExtractor:
    """Small adapter for integrating a provider SDK without coupling the core."""

    function: Callable[..., ExtractionResponse | Mapping[str, Any] | str]

    def extract(
        self,
        request: str,
        *,
        schema: Mapping[str, Any],
        attempt: int,
        feedback: Sequence[str],
    ) -> ExtractionResponse:
        result = self.function(
            request=request,
            schema=schema,
            system_prompt=SYSTEM_PROMPT,
            attempt=int(attempt),
            feedback=tuple(feedback),
        )
        if isinstance(result, ExtractionResponse):
            return result
        return ExtractionResponse(content=result)
