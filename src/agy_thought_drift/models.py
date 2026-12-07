"""Pydantic v2 data models for agy-thought-drift telemetry, scoring, and recovery."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class ToolEvent(BaseModel):
    """Single deterministic tool invocation observed during an agent turn."""

    tool_name: str
    args_summary: str = ""
    status: Literal["success", "error", "stopped"] = "success"
    exit_code: int | None = None
    file_path: str | None = None
    error: str | None = None

    @field_validator("status", mode="before")
    @classmethod
    def _normalize_status(cls, value: Any) -> str:
        norm = str(value or "success").strip().lower()
        if norm in ("error", "err", "fail", "failed", "failure", "nonzero", "timeout", "crashed"):
            return "error"
        if norm in ("stopped", "stop", "cancelled", "canceled", "aborted"):
            return "stopped"
        return "success"


class TurnInput(BaseModel):
    """Input payload representing one assistant reasoning + action turn."""

    project_id: str = "default-project"
    chat_id: str = "default-chat"
    turn_index: int | None = None
    task_prompt: str = ""
    thought_text: str = ""
    deliverable_text: str = ""
    tool_events: list[ToolEvent] = Field(default_factory=list)
    timestamp: str | None = None


class SignalAttribution(BaseModel):
    """Whitened Z-score attribution explaining why drift occurred."""

    feature_name: str
    stream: Literal["linguistic", "action", "prompt", "alignment"]
    z_score: float
    abs_z: float
    raw_value: float
    baseline_mean: float
    formatted: str
    plain_label: str = ""
    plain_explanation: str = ""
    math_note: str = ""
    group_key: str = ""
    group_label: str = ""
    variance_share_pct: float = 0.0
    task_expected: bool = False


class BOCPDAlert(BaseModel):
    """Online Bayesian Online Change Point Detection output for a single turn."""

    reset_prob: float
    changepoint_prob: float
    map_run_length: int
    prev_map_run_length: int
    run_length_drop: int
    predictive_surprise: float
    alert: bool


class DriftMetrics(BaseModel):
    """Complete explainable drift report for a single turn."""

    project_id: str
    chat_id: str
    turn_index: int
    unified_drift_score: float
    ema_drift_score: float
    linguistic_drift: float
    structural_action_drift: float
    cross_modal_discordance: float
    anchor_drift_score: float
    anchor_backend: str
    bocpd_changepoint_prob: float
    bocpd_reset_prob: float
    map_run_length: int
    bocpd_alert: bool
    baseline_sample_count: int
    cold_start_active: bool
    cross_chat_cka: float | None = None
    top_contributing_signals: list[SignalAttribution] = Field(default_factory=list)
    all_signal_attributions: list[SignalAttribution] = Field(default_factory=list)
    persona_dna_dimensions: dict[str, float] = Field(default_factory=dict)
    accepted_for_baseline: bool = True
    merkle_hash: str = ""
    merkle_valid: bool = True
    corrective_guidance: str = ""
    plain_summary: dict[str, Any] = Field(default_factory=dict)
    math_breakdown: dict[str, Any] = Field(default_factory=dict)
    drilldown_34d: dict[str, Any] = Field(default_factory=dict)
    task_assessment: dict[str, Any] = Field(default_factory=dict)
    prompt_drift_score: float = 0.0
    prompt_ema_score: float = 0.0
    prompt_shift_type: str = "aligned_continuation"
    prompt_bocpd_alert: bool = False
    alignment_drift_score: float = 0.0
    alignment_ema_score: float = 0.0
    alignment_bocpd_alert: bool = False
    llm_eval_active: bool = False
    prompt_drift: dict[str, Any] = Field(default_factory=dict)
    alignment_drift: dict[str, Any] = Field(default_factory=dict)


class ChangePointSegment(BaseModel):
    """Offline PELT regime change point and pre/post behavioral contrast."""

    rank: int
    turn_tau: int
    recommended_rewind_turn: int
    severity: Literal["critical", "high", "medium"]
    severity_score: float
    pre_mean_drift: float
    post_mean_drift: float
    drift_delta: float
    top_shift_signals: list[str] = Field(default_factory=list)
    summary: str


class SessionChangePointReport(BaseModel):
    """Full offline PELT + online BOCPD summary for a chat session."""

    project_id: str
    chat_id: str
    drift_kind: str = "thought"
    total_turns: int
    model: str
    penalty: float
    merkle_valid: bool
    change_points: list[ChangePointSegment] = Field(default_factory=list)
    regimes: list[dict[str, Any]] = Field(default_factory=list)
    cross_chat_cka: float | None = None
    recommended_rewind_turn: int | None = None


class PreTaskBriefing(BaseModel):
    """Closed-loop diagnostic briefing distilled from prior project drift alerts."""

    project_id: str
    accepted_baseline_turns: int
    prior_chats_indexed: int
    recent_changepoint_count: int
    top_recurring_risk_signals: list[str] = Field(default_factory=list)
    guardrails: list[str] = Field(default_factory=list)
    briefing_markdown: str


class FeedbackResult(BaseModel):
    """Result of applying Nautilus Compass user feedback reweighting."""

    project_id: str
    chat_id: str
    turn_index: int
    label: str
    accepted_for_baseline: bool
    updated_weights: dict[str, float] = Field(default_factory=dict)
    message: str


class RecoveryResult(BaseModel):
    """Result of executing a user-selected drift recovery or knowledge eradication path."""

    project_id: str
    chat_id: str
    mode: Literal["recover_to_initial", "adopt_new_baseline", "eradicate_old_knowledge"]
    scope: str
    pivot_turn: int
    turns_affected: int
    remaining_turns: int
    merkle_valid: bool
    rewind_prompt: str = ""
    summary: str
    next_steps: list[str] = Field(default_factory=list)
