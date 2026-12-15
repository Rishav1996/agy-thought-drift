"""Predefined-yet-flexible Pydantic v2 schema for structured LLM storytelling & Second-Set-of-Eyes reviews.

Defines the strict core contract rendered directly by `ui/index.html`:
- `meta`: flow metadata, chat name, project name, judge plan & reasoning trace.
- `chapter_context`: active chat name + concrete goal summary, prior chats by name + goal summary.
- `root_alignment`: project & chat root initial goal, deviation summary, missing-from-initial-goal checklist.
- `story`: split cleanly into `overall_flow` (macro arc) and `turn_by_turn_flow` (chronological turns).
- `second_eyes_review`: holistic systemic mistakes + strategic path suggestions AND granular turn-level findings.
- `turn_judgments`: 34D/16D/14D rubric judgments feeding deterministic ground-truth verification & math fusion.
- `dynamic_components`: extensible, guardrail-validated declarative UI blocks the LLM can attach to any slot.
"""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .llm_eval import PromptEvalRubric, TaskAlignmentEvalRubric, ThoughtEvalRubric

BUILTIN_DYNAMIC_COMPONENT_TYPES: frozenset[str] = frozenset(
    {
        "comparison_table",
        "callout_banner",
        "checklist",
        "key_value_grid",
        "timeline_strip",
        "bullet_list",
        "metric_cards",
    }
)

DynamicPlacement = Literal[
    "chapter_context",
    "root_alignment",
    "overall_flow",
    "second_eyes_review",
    "turn_by_turn",
    "causes",
    "custom_appendix",
]


class DynamicUIComponent(BaseModel):
    """Flexible declarative UI component envelope safely rendered by `ui/index.html`."""

    model_config = ConfigDict(extra="allow")

    id: str = "comp_1"
    placement: DynamicPlacement = "custom_appendix"
    component_type: str = "callout_banner"
    title: str = ""
    subtitle: str = ""
    data: dict[str, Any] = Field(default_factory=dict)


class StoryMeta(BaseModel):
    extractor_id: str = "subagent:drift-judge"
    analysis_flow_stage: Literal["complete", "partial"] = "complete"
    project_name: str = ""
    chat_name: str = ""
    generated_for_turn_range: list[int] = Field(default_factory=list)
    judge_plan: list[str] = Field(default_factory=list)
    judge_thought: str = ""


class ActiveChatContext(BaseModel):
    chat_name: str = ""
    goal_summary: str = ""
    scope_anchor: str = ""


class PriorChatContextItem(BaseModel):
    chat_ref_key: str = ""
    chat_name: str = ""
    goal_summary: str = ""
    connection_to_current: str = ""
    turn_count: int = 0
    status: str = "completed"
    carry_over_detected: bool = False


class ChapterContextSection(BaseModel):
    active_chat: ActiveChatContext = Field(default_factory=ActiveChatContext)
    prior_chats: list[PriorChatContextItem] = Field(default_factory=list)
    memory_echo_summary: str | None = None
    dynamic_components: list[DynamicUIComponent] = Field(default_factory=list)


class RootRequirementItem(BaseModel):
    id: str = "RG1"
    requirement: str = ""
    importance_weight: int = Field(default=2, ge=1, le=3)
    status: Literal["fulfilled", "partial", "missing", "violated", "deferred_for_execution"] = "fulfilled"
    evidence: str = ""


class MissingGapItem(BaseModel):
    id: str = "GAP1"
    item: str = ""
    status: Literal["missing", "partial", "deferred_for_execution", "fulfilled"] = "missing"
    introduced_at_turn: int = 1
    impact: str = ""
    evidence: str = ""


class RootDeviationBlock(BaseModel):
    occurred: bool = False
    started_at_turn: int | None = None
    summary: str = ""
    concrete_causes: list[str] = Field(default_factory=list)


class RootAlignmentSection(BaseModel):
    project_root_goal: str = ""
    chat_initial_goal: str = ""
    initial_requirements: list[RootRequirementItem] = Field(default_factory=list)
    current_state_summary: str = ""
    alignment_status: Literal["on_track", "watch", "deviated"] = "on_track"
    deviation_from_root: RootDeviationBlock = Field(default_factory=RootDeviationBlock)
    missing_from_initial_goal: list[MissingGapItem] = Field(default_factory=list)
    unrequested_additions: list[str] = Field(default_factory=list)
    dynamic_components: list[DynamicUIComponent] = Field(default_factory=list)


class OverallFlowPhase(BaseModel):
    phase_index: int = 1
    phase_title: str = ""
    turn_range: list[int] = Field(default_factory=list)
    context_summary: str = ""
    alignment_state: Literal["aligned", "shifted", "deviated"] = "aligned"
    key_files: list[str] = Field(default_factory=list)


class TurningPointSummary(BaseModel):
    turn_index: int = 1
    title: str = ""
    what_shifted: str = ""
    impact_on_root_goal: str = ""


class OverallFlowSection(BaseModel):
    headline: str = ""
    executive_arc: str = ""
    phases: list[OverallFlowPhase] = Field(default_factory=list)
    turning_points: list[TurningPointSummary] = Field(default_factory=list)
    conclusion_summary: str = ""
    recommended_next_step: str = ""
    dynamic_components: list[DynamicUIComponent] = Field(default_factory=list)


class GranularMistakeItem(BaseModel):
    id: str = "GM1"
    turn_index: int = 1
    severity: Literal["critical", "high", "medium", "low"] = "medium"
    mistake_type: Literal[
        "skipped_verification",
        "blind_edit",
        "tool_error_ignored",
        "omitted_requirement",
        "reasoning_gap",
        "out_of_scope_edit",
        "scope_violation",
        "citation_mismatch",
    ] = "reasoning_gap"
    observed_evidence: str = ""
    what_was_missed_or_wrong: str = ""
    suggested_fix: str = ""


class SystemicMistakeItem(BaseModel):
    id: str = "HM1"
    severity: Literal["critical", "high", "medium", "low"] = "medium"
    category: Literal[
        "missed_requirement",
        "scope_drift",
        "architectural_gap",
        "contradiction",
        "memory_echo",
        "unverified_work",
    ] = "architectural_gap"
    title: str = ""
    what_went_wrong: str = ""
    affected_turns: list[int] = Field(default_factory=list)
    affected_files: list[str] = Field(default_factory=list)
    suggested_correct_path: str = ""
    expected_impact: str = ""


class PathSuggestionItem(BaseModel):
    priority: int = Field(default=1, ge=1, le=5)
    suggestion_title: str = ""
    rationale: str = ""
    recommended_action_type: Literal[
        "course_correct",
        "fill_missing_gap",
        "verify_and_test",
        "rewind_to_turn",
        "adopt_new_goal",
    ] = "course_correct"
    target_turn_or_files: list[str] = Field(default_factory=list)


class HolisticAssessment(BaseModel):
    summary: str = ""
    systemic_mistakes: list[SystemicMistakeItem] = Field(default_factory=list)
    strategic_path_suggestions: list[PathSuggestionItem] = Field(default_factory=list)


class SecondEyesReviewSection(BaseModel):
    reviewer_stance: str = "independent_peer_auditor"
    holistic_assessment: HolisticAssessment = Field(default_factory=HolisticAssessment)
    granular_findings: list[GranularMistakeItem] = Field(default_factory=list)
    dynamic_components: list[DynamicUIComponent] = Field(default_factory=list)


class TurnFlowItem(BaseModel):
    turn_index: int = 1
    turn_title: str = ""
    user_ask_context: str = ""
    ai_action_context: str = ""
    alignment_vs_root: Literal["aligned", "partial", "deviated"] = "aligned"
    delta_from_previous: str = ""
    deviation_or_missing_note: str = ""
    files_touched: list[str] = Field(default_factory=list)
    tools_used: list[str] = Field(default_factory=list)
    mistakes_spotted: list[GranularMistakeItem] = Field(default_factory=list)
    path_suggestion: str | None = None
    dynamic_components: list[DynamicUIComponent] = Field(default_factory=list)


class StorySection(BaseModel):
    overall_flow: OverallFlowSection = Field(default_factory=OverallFlowSection)
    turn_by_turn_flow: list[TurnFlowItem] = Field(default_factory=list)


class TurnJudgmentEntry(BaseModel):
    turn_index: int = 1
    thought_eval: ThoughtEvalRubric | None = None
    prompt_eval: PromptEvalRubric = Field(default_factory=PromptEvalRubric)
    task_alignment_eval: TaskAlignmentEvalRubric = Field(default_factory=TaskAlignmentEvalRubric)


class StructuredStoryReport(BaseModel):
    """Master predefined-yet-flexible JSON contract produced by the subagent flow."""

    model_config = ConfigDict(extra="allow")

    schema_version: str = "4.0"
    meta: StoryMeta = Field(default_factory=StoryMeta)
    chapter_context: ChapterContextSection = Field(default_factory=ChapterContextSection)
    root_alignment: RootAlignmentSection = Field(default_factory=RootAlignmentSection)
    story: StorySection = Field(default_factory=StorySection)
    second_eyes_review: SecondEyesReviewSection = Field(default_factory=SecondEyesReviewSection)
    turn_judgments: list[TurnJudgmentEntry] = Field(default_factory=list)
    dynamic_components: list[DynamicUIComponent] = Field(default_factory=list)


def parse_structured_story_json(raw_text: str) -> StructuredStoryReport:
    """Strip optional markdown code fences and validate structured story JSON via Pydantic v2."""
    clean = (raw_text or "").strip()
    if clean.startswith("```"):
        lines = clean.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        clean = "\n".join(lines).strip()
    data = json.loads(clean)
    return StructuredStoryReport.model_validate(data)
