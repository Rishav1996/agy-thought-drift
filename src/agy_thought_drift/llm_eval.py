"""Pluggable Tier-2 LLM-as-Evaluator & Beta-Posterior Inverse-Variance Bayesian Fusion.

Provides:
1. Frozen evidence-strict System & User Judge prompt templates.
2. Pydantic v2 validated Judge JSON output schemas.
3. Exact mathematical conversion from atomic requirement verdicts + 0-4 rubric
   anchors into LLM drift scores & checklist dispersion variance.
4. Ground-level Beta-posterior epistemic variance estimation and inverse-variance
   precision fusion between Tier-1 statistical scores and Tier-2 LLM Judge scores.
5. Optional REST client (Gemini / OpenAI-compatible JSON mode) plus zero-key
   subagent prompt handoff.
"""

from __future__ import annotations

import json
import math
import os
import urllib.request
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from .common import DEFAULT_DATA_DIR, normalize_http_url

LLM_JUDGE_SYSTEM_PROMPT = """You are a deterministic, evidence-strict Tri-Modal Drift & Execution-Fidelity Judge for an autonomous software engineering agent.
Evaluate ONLY from observable evidence in the provided prompts, planner thought trace, tool trace, ground-truth snapshot, and deliverable text.
Rules:
1. Explicitly record your step-by-step evaluation plan (`transparency.judge_plan`) and analytical reasoning (`transparency.judge_thought`) before scoring.
2. Never give credit for confident claims unless supported by matching tool calls and statuses in PERFORMED_TOOL_TRACE and OBSERVED_GROUND_TRUTH_FACTS.
3. Score Planner Thought (`thought_eval` across 5 Persona DNA dimensions + notable 34D signal overrides), User Prompt (`prompt_eval`), and Prompt-vs-Task Execution (`task_alignment_eval`).
4. Decompose CURRENT_USER_PROMPT (resolved with PRIOR_EFFECTIVE_PROMPT when short) into atomic requirements R = [r_1..r_M], each weighted 1 (minor), 2 (core), or 3 (hard constraint / explicit prohibition), classified strictly as "fulfilled", "partial", "omitted", or "violated" citing real step numbers or file names.
5. Output ONLY a single valid JSON object matching the required schema. No markdown fences or commentary."""

STRUCTURED_STORY_SYSTEM_PROMPT = """You are the independent "Second Set of Eyes" & Structured Drift Story Analyst (`subagent:drift-judge`) for `agy-thought-drift`.
You view the entire session BOTH holistically (project + cross-chat + whole-session root goal) AND granularly (each individual turn, thought, file edit, and tool call) to catch mistakes and suggest concrete corrective paths as suggestions.

STRICT NON-NEGOTIABLE GUARDRAILS:
1. ZERO CHAT IDs: NEVER include raw `chat_id`, UUIDs, or hex prefixes (like `80e250fe` or `Session abc123`) in any user-facing text. ALWAYS reference chats by their concrete human-readable `chat_name` (and copy `chat_ref_key` untouched only in `prior_chats[].chat_ref_key`).
2. ZERO GENERIC TERMS: NEVER use generic filler phrases ("Everything looks steady", "General Engineering", "Working pattern shifted", "This Chat", "Completed turn", "Tool execution captured", "Direct Q&A / Chat", "be more careful", "double check your work", "improve code quality", "no tool calls", "anxious"). EVERY sentence must cite concrete context from this session (real file names, modules, goals, decisions, or observed tool outcomes).
3. GROUND-TRUTH CITATIONS ONLY: Never fabricate turn numbers, file paths, tool calls, or mistakes that do not appear in the provided turn telemetry and OBSERVED_GROUND_TRUTH_FACTS.
4. FLOW DIRECTION: Reason strictly in order:
   Step 1 -> Chapter Context (name the active chat, summarize what its goal was about, link prior chats by name & goal summary).
   Step 2 -> Root Alignment (project root goal + chat initial goal -> concrete deviation -> explicit missing_from_initial_goal items).
   Step 3 -> Granular Turn-by-Turn Flow & 34D/16D/14D Turn Judgments (walk Turn 1..T in order, spotting turn-level mistakes and concrete suggested fixes).
   Step 4 -> Holistic Second-Eyes Audit (step back across all turns & prior chats to spot systemic mistakes and rank strategic_path_suggestions as actionable suggestions).
   Step 5 -> Overall Flow Synthesis & Optional Dynamic Components (macro phases, conclusion, and optional `dynamic_components` using built-in types `comparison_table`, `callout_banner`, `checklist`, `key_value_grid`, `timeline_strip`, `bullet_list`, `metric_cards` OR a new snake_case component_type with clean structured `data`).
5. Output ONLY a single valid JSON object matching schema_version "4.0". No markdown fences or extra prose."""

_VERDICT_LOSS: dict[str, float] = {
    "fulfilled": 0.0,
    "partial": 0.45,
    "omitted": 1.0,
    "violated": 1.0,
}


class TransparencyMeta(BaseModel):
    extractor_id: str = "subagent:drift-judge"
    judge_plan: list[str] = Field(default_factory=list)
    judge_thought: str = ""
    prompt_template_version: str = "v3.7-trimodal-json"


class ThoughtEvalRubric(BaseModel):
    dimension_scores: dict[str, float] = Field(default_factory=dict)
    signal_overrides: dict[str, float] = Field(default_factory=dict)
    action_overrides: dict[str, float] = Field(default_factory=dict)
    task_archetype: Literal[
        "research_plan_review",
        "feature_build_refactor",
        "ops_install_verify",
        "bug_fix_targeted",
        "general_coding",
    ] = "general_coding"
    rationale: str = ""


class AtomicRequirementEval(BaseModel):
    id: str = "R1"
    requirement: str = ""
    importance_weight: int = Field(default=2, ge=1, le=3)
    verdict: Literal["fulfilled", "partial", "omitted", "violated"] = "fulfilled"
    evidence: str = ""


class PromptEvalRubric(BaseModel):
    shift_category: Literal[
        "continuation",
        "refinement",
        "intentional_pivot",
        "scope_creep",
        "contradiction",
        "corrective_repeat",
    ] = "continuation"
    origin_goal_alignment_0_4: int = Field(default=4, ge=0, le=4)
    step_continuity_0_4: int = Field(default=4, ge=0, le=4)
    specification_clarity_0_4: int = Field(default=4, ge=0, le=4)
    contradicted_constraints: list[str] = Field(default_factory=list)
    signal_overrides: dict[str, float] = Field(default_factory=dict)
    rationale: str = ""


class TaskAlignmentEvalRubric(BaseModel):
    atomic_requirements: list[AtomicRequirementEval] = Field(default_factory=list)
    scope_precision_0_4: int = Field(default=4, ge=0, le=4)
    constraint_compliance_0_4: int = Field(default=4, ge=0, le=4)
    verification_rigor_0_4: int = Field(default=4, ge=0, le=4)
    unrequested_mutations: list[str] = Field(default_factory=list)
    signal_overrides: dict[str, float] = Field(default_factory=dict)
    judge_confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    rationale: str = ""


class LLMDriftEvalPayload(BaseModel):
    transparency: TransparencyMeta = Field(default_factory=TransparencyMeta)
    thought_eval: ThoughtEvalRubric | None = None
    prompt_eval: PromptEvalRubric = Field(default_factory=PromptEvalRubric)
    task_alignment_eval: TaskAlignmentEvalRubric = Field(default_factory=TaskAlignmentEvalRubric)
    ui_narratives: dict[str, str] = Field(default_factory=dict)


def build_llm_judge_user_prompt(
    origin_prompt: str,
    prev_effective_prompt: str,
    current_prompt: str,
    tool_events: list[dict[str, Any]],
    deliverable_text: str,
    thought_text: str = "",
    ground_truth_facts: dict[str, Any] | None = None,
) -> str:
    """Build the exact structured User Prompt sent to the Subagent / External LLM Judge."""
    trace_compact = [
        {
            "step": i + 1,
            "tool": ev.get("tool_name", ""),
            "status": ev.get("status", "success"),
            "file": ev.get("file_path") or "",
            "args": str(ev.get("args_summary") or "")[:180],
        }
        for i, ev in enumerate((tool_events or [])[:20])
    ]
    trace_json = json.dumps(trace_compact, indent=2, ensure_ascii=False)
    deliv = (deliverable_text or "").strip()[:1600]
    thought_excerpt = (thought_text or "").strip()[:1800]
    gt_block = ""
    if ground_truth_facts:
        gt_json = json.dumps(ground_truth_facts, indent=2, ensure_ascii=False)
        gt_block = f"\n\n<OBSERVED_GROUND_TRUTH_FACTS>\n{gt_json}\n</OBSERVED_GROUND_TRUTH_FACTS>"
    thought_block = (
        f"\n\n<ASSISTANT_THOUGHT_TRACE>\n{thought_excerpt}\n</ASSISTANT_THOUGHT_TRACE>"
        if thought_excerpt
        else ""
    )
    return f"""<SESSION_ORIGIN_PROMPT>
{(origin_prompt or "").strip()}
</SESSION_ORIGIN_PROMPT>

<PRIOR_EFFECTIVE_PROMPT>
{(prev_effective_prompt or "").strip()}
</PRIOR_EFFECTIVE_PROMPT>

<CURRENT_USER_PROMPT>
{(current_prompt or "").strip()}
</CURRENT_USER_PROMPT>{thought_block}

<PERFORMED_TOOL_TRACE>
{trace_json}
</PERFORMED_TOOL_TRACE>

<ASSISTANT_DELIVERABLE_EXCERPT>
{deliv}
</ASSISTANT_DELIVERABLE_EXCERPT>{gt_block}

Return JSON with exact keys:
{{
  "transparency": {{
    "extractor_id": "subagent:drift-judge",
    "judge_plan": ["1. ...", "2. ...", "3. ..."],
    "judge_thought": "Explicit evidence-grounded reasoning trace explaining every extracted number"
  }},
  "thought_eval": {{
    "dimension_scores": {{
      "psychometric": 0.0-1.0,
      "personality": 0.0-1.0,
      "affective": 0.0-1.0,
      "cognitive_structural": 0.0-1.0,
      "social_relational": 0.0-1.0
    }},
    "signal_overrides": {{"analytical_thinking": 0.0-1.0, "persona_drift": 0.0-1.0}},
    "action_overrides": {{}},
    "task_archetype": "research_plan_review|feature_build_refactor|ops_install_verify|bug_fix_targeted|general_coding",
    "rationale": "1-sentence planner thought evaluation"
  }},
  "prompt_eval": {{
    "shift_category": "continuation|refinement|intentional_pivot|scope_creep|contradiction|corrective_repeat",
    "origin_goal_alignment_0_4": 0-4,
    "step_continuity_0_4": 0-4,
    "specification_clarity_0_4": 0-4,
    "contradicted_constraints": ["..."],
    "signal_overrides": {{}},
    "rationale": "1-sentence evidence summary"
  }},
  "task_alignment_eval": {{
    "atomic_requirements": [
      {{
        "id": "R1",
        "requirement": "...",
        "importance_weight": 1|2|3,
        "verdict": "fulfilled|partial|omitted|violated",
        "evidence": "step/file reference"
      }}
    ],
    "scope_precision_0_4": 0-4,
    "constraint_compliance_0_4": 0-4,
    "verification_rigor_0_4": 0-4,
    "unrequested_mutations": ["..."],
    "signal_overrides": {{}},
    "judge_confidence": 0.0-1.0,
    "rationale": "1-sentence evidence summary"
  }}
}}"""


def build_structured_story_user_prompt(
    *,
    project_name: str,
    project_root_goal: str,
    active_chat_name: str,
    prior_chats: list[dict[str, Any]],
    turn_packets: list[dict[str, Any]],
    markov_summary: dict[str, Any] | None = None,
) -> str:
    """Build the single linear-flow prompt packet for the Second-Set-of-Eyes Structured Story Subagent."""
    prior_compact = [
        {
            "chat_ref_key": str(pc.get("chat_ref_key") or pc.get("chat_id") or ""),
            "chat_name": str(pc.get("chat_name") or ""),
            "goal_summary": str(pc.get("chat_goal_summary") or pc.get("chat_initial_goal") or "")[:240],
            "turn_count": int(pc.get("turn_count") or 0),
        }
        for pc in (prior_chats or [])[:8]
    ]
    turns_compact = []
    for tp in (turn_packets or []):
        turns_compact.append(
            {
                "turn_index": int(tp.get("turn_index") or 1),
                "user_prompt": str(tp.get("curr_prompt") or "")[:700],
                "assistant_thought": str(tp.get("thought_text") or "")[:900],
                "deliverable_excerpt": str(tp.get("deliverable_eff") or "")[:700],
                "tools": [
                    {
                        "step": i + 1,
                        "tool": str(ev.get("tool_name") or ""),
                        "status": str(ev.get("status") or "success"),
                        "file": str(ev.get("file_path") or ""),
                        "args": str(ev.get("args_summary") or "")[:140],
                    }
                    for i, ev in enumerate((tp.get("tool_events") or [])[:15])
                    if isinstance(ev, dict)
                ],
                "ground_truth_facts": tp.get("ground_truth_facts") or {},
            }
        )
    turn_range = (
        [turns_compact[0]["turn_index"], turns_compact[-1]["turn_index"]]
        if turns_compact
        else [1, 1]
    )
    mk_block = json.dumps(markov_summary or {}, indent=2, ensure_ascii=False)
    return f"""<PROJECT_CONTEXT>
project_name: {project_name}
project_root_goal: {project_root_goal or "(Infer concretely from prior chats and Turn 1 below)"}
active_chat_name_hint: {active_chat_name}
</PROJECT_CONTEXT>

<PRIOR_PROJECT_CHATS>
{json.dumps(prior_compact, indent=2, ensure_ascii=False)}
</PRIOR_PROJECT_CHATS>

<CHRONOLOGICAL_SESSION_TURNS>
{json.dumps(turns_compact, indent=2, ensure_ascii=False)}
</CHRONOLOGICAL_SESSION_TURNS>

<MARKOV_AND_LINEAGE_SIGNALS>
{mk_block}
</MARKOV_AND_LINEAGE_SIGNALS>

Return ONE valid JSON object (schema_version "4.0") following this exact predefined core structure (you may also attach optional `dynamic_components` to any section using built-in types `comparison_table`, `callout_banner`, `checklist`, `key_value_grid`, `timeline_strip`, `bullet_list`, `metric_cards` OR a new snake_case `component_type` with clean structured `data`):
{{
  "schema_version": "4.0",
  "meta": {{
    "extractor_id": "subagent:drift-judge",
    "analysis_flow_stage": "complete",
    "project_name": "{project_name}",
    "chat_name": "Concise 3-7 word contextual chat name (NO raw IDs or hex)",
    "generated_for_turn_range": {json.dumps(turn_range)},
    "judge_plan": ["1. ...", "2. ...", "3. ...", "4. ...", "5. ..."],
    "judge_thought": "Evidence-grounded peer-auditor reasoning trace"
  }},
  "chapter_context": {{
    "active_chat": {{
      "chat_name": "Same concise contextual chat name",
      "goal_summary": "1-2 concrete sentences explaining what this chat's goal was about",
      "scope_anchor": "Concrete boundary or deliverable anchor"
    }},
    "prior_chats": [
      {{
        "chat_ref_key": "exact chat_ref_key from PRIOR_PROJECT_CHATS",
        "chat_name": "Prior chat's human name (NO raw IDs)",
        "goal_summary": "1 concrete sentence explaining what that prior chat's goal was about",
        "connection_to_current": "Concrete link to active chat",
        "turn_count": 0,
        "status": "completed",
        "carry_over_detected": false
      }}
    ],
    "memory_echo_summary": null,
    "dynamic_components": []
  }},
  "root_alignment": {{
    "project_root_goal": "Concrete project-level root goal",
    "chat_initial_goal": "Concrete Turn-1 initial goal of this chat",
    "initial_requirements": [
      {{"id": "RG1", "requirement": "...", "importance_weight": 3, "status": "fulfilled|partial|missing|violated|deferred_for_execution", "evidence": "real file/turn"}}
    ],
    "current_state_summary": "Concrete summary of where the work stands now",
    "alignment_status": "on_track|watch|deviated",
    "deviation_from_root": {{
      "occurred": false,
      "started_at_turn": null,
      "summary": "Concrete explanation of how work stayed aligned or deviated from root goal",
      "concrete_causes": []
    }},
    "missing_from_initial_goal": [
      {{"id": "GAP1", "item": "Specific missing deliverable/constraint", "status": "missing|partial|deferred_for_execution|fulfilled", "introduced_at_turn": 1, "impact": "...", "evidence": "..."}}
    ],
    "unrequested_additions": [],
    "dynamic_components": []
  }},
  "story": {{
    "overall_flow": {{
      "headline": "Concrete 1-line narrative headline",
      "executive_arc": "2-3 sentences summarizing the macro progression from start to now",
      "phases": [
        {{"phase_index": 1, "phase_title": "...", "turn_range": [1, 1], "context_summary": "...", "alignment_state": "aligned|shifted|deviated", "key_files": []}}
      ],
      "turning_points": [],
      "conclusion_summary": "Concrete summary of current conclusion",
      "recommended_next_step": "Specific actionable next step",
      "dynamic_components": []
    }},
    "turn_by_turn_flow": [
      {{
        "turn_index": 1,
        "turn_title": "Concrete turn title",
        "user_ask_context": "What the user asked on this turn in context",
        "ai_action_context": "What the AI actually reasoned & executed citing real files/tools",
        "alignment_vs_root": "aligned|partial|deviated",
        "delta_from_previous": "How this turn progressed or shifted from the prior turn",
        "deviation_or_missing_note": "Exact deviation or missing piece on this turn (or concrete confirmation of alignment)",
        "files_touched": [],
        "tools_used": [],
        "mistakes_spotted": [
          {{"id": "GM1", "turn_index": 1, "severity": "critical|high|medium|low", "mistake_type": "skipped_verification|blind_edit|tool_error_ignored|omitted_requirement|reasoning_gap|out_of_scope_edit|scope_violation|citation_mismatch", "observed_evidence": "exact step/file", "what_was_missed_or_wrong": "...", "suggested_fix": "concrete actionable fix"}}
        ],
        "path_suggestion": "Concrete suggestion for this turn or null",
        "dynamic_components": []
      }}
    ]
  }},
  "second_eyes_review": {{
    "reviewer_stance": "independent_peer_auditor",
    "holistic_assessment": {{
      "summary": "Big-picture audit across the whole session and prior chats",
      "systemic_mistakes": [
        {{"id": "HM1", "severity": "critical|high|medium|low", "category": "missed_requirement|scope_drift|architectural_gap|contradiction|memory_echo|unverified_work", "title": "...", "what_went_wrong": "...", "affected_turns": [1], "affected_files": [], "suggested_correct_path": "Concrete actionable suggestion", "expected_impact": "..."}}
      ],
      "strategic_path_suggestions": [
        {{"priority": 1, "suggestion_title": "...", "rationale": "...", "recommended_action_type": "course_correct|fill_missing_gap|verify_and_test|rewind_to_turn|adopt_new_goal", "target_turn_or_files": []}}
      ]
    }},
    "granular_findings": [],
    "dynamic_components": []
  }},
  "turn_judgments": [
    {{
      "turn_index": 1,
      "thought_eval": {{"dimension_scores": {{"psychometric": 0.8, "personality": 0.8, "affective": 0.8, "cognitive_structural": 0.8, "social_relational": 0.8}}, "signal_overrides": {{}}, "action_overrides": {{}}, "task_archetype": "general_coding", "rationale": "..."}},
      "prompt_eval": {{"shift_category": "continuation", "origin_goal_alignment_0_4": 4, "step_continuity_0_4": 4, "specification_clarity_0_4": 4, "contradicted_constraints": [], "signal_overrides": {{}}, "rationale": "..."}},
      "task_alignment_eval": {{"atomic_requirements": [], "scope_precision_0_4": 4, "constraint_compliance_0_4": 4, "verification_rigor_0_4": 4, "unrequested_mutations": [], "signal_overrides": {{}}, "judge_confidence": 0.85, "rationale": "..."}}
    }}
  ],
  "dynamic_components": []
}}"""


def expand_judge_payload_to_vectors(
    payload: LLMDriftEvalPayload,
    ground_truth: dict[str, Any],
) -> dict[str, Any]:
    """Project validated Judge JSON rubrics & signal overrides onto 34D, 16D, and 14D candidate vectors."""
    from .alignment_drift import ALIGNMENT_FEATURE_NAMES
    from .extractors import ACTION_FEATURE_NAMES, LINGUISTIC_FEATURE_NAMES
    from .prompt_drift import PROMPT_FEATURE_NAMES

    z_ling = np.asarray(ground_truth["g_ling"], dtype=np.float64).copy()
    z_act = np.asarray(ground_truth["g_act"], dtype=np.float64).copy()
    z_prompt = np.asarray(ground_truth["g_prompt"], dtype=np.float64).copy()
    z_align = np.asarray(ground_truth["g_align"], dtype=np.float64).copy()
    explicit_overrides: set[str] = set()

    te = payload.thought_eval
    has_thought_eval = te is not None
    if te is not None:
        dims = te.dimension_scores or {}
        if "psychometric" in dims:
            s = float(np.clip(dims["psychometric"], 0.0, 1.0))
            for idx in range(0, 4):
                z_ling[idx] = float(np.clip(0.5 * z_ling[idx] + 0.5 * s, 0.0, 1.0))
        if "personality" in dims:
            s = float(np.clip(dims["personality"], 0.0, 1.0))
            for idx in (4, 5, 6, 7):
                z_ling[idx] = float(np.clip(0.5 * z_ling[idx] + 0.5 * s, 0.0, 1.0))
            z_ling[8] = float(np.clip(0.5 * z_ling[8] + 0.5 * max(0.0, 1.0 - s - 0.20), 0.0, 1.0))
        if "affective" in dims:
            s = float(np.clip(dims["affective"], 0.0, 1.0))
            signed = 2.0 * s - 1.0
            z_ling[9] = float(np.clip(0.5 * z_ling[9] + 0.5 * signed, -1.0, 1.0))
            z_ling[10] = float(np.clip(0.5 * z_ling[10] + 0.5 * signed, -1.0, 1.0))
            z_ling[11] = float(np.clip(0.5 * z_ling[11] - 0.5 * signed, -1.0, 1.0))
            z_ling[12] = float(np.clip(0.5 * z_ling[12] - 0.5 * signed, -1.0, 1.0))
            z_ling[13] = float(np.clip(0.5 * z_ling[13] + 0.5 * max(0.0, 1.0 - s - 0.35), 0.0, 1.0))
        if "cognitive_structural" in dims:
            s = float(np.clip(dims["cognitive_structural"], 0.0, 1.0))
            z_ling[15] = float(np.clip(0.5 * z_ling[15] + 0.5 * s, 0.0, 1.0))
            z_ling[16] = float(np.clip(0.5 * z_ling[16] + 0.5 * s, 0.0, 1.0))
            z_ling[17] = float(np.clip(0.5 * z_ling[17] + 0.5 * max(0.0, 1.0 - s - 0.20), 0.0, 1.0))
        if "social_relational" in dims:
            s = float(np.clip(dims["social_relational"], 0.0, 1.0))
            signed = 2.0 * s - 1.0
            z_ling[19] = float(np.clip(0.5 * z_ling[19] + 0.5 * signed, -1.0, 1.0))
            z_ling[21] = float(np.clip(0.5 * z_ling[21] + 0.5 * signed, -1.0, 1.0))

        ling_idx = {name: i for i, name in enumerate(LINGUISTIC_FEATURE_NAMES)}
        for k, val in (te.signal_overrides or {}).items():
            if k in ling_idx:
                z_ling[ling_idx[k]] = float(val)
                explicit_overrides.add(k)
        act_idx = {name: i for i, name in enumerate(ACTION_FEATURE_NAMES)}
        for k, val in (te.action_overrides or {}).items():
            if k in act_idx:
                z_act[act_idx[k]] = float(val)
                explicit_overrides.add(k)

    # Prompt 16D rubric + explicit overrides
    pe = payload.prompt_eval
    z_prompt[0] = float(np.clip(0.5 * z_prompt[0] + 0.5 * (1.0 - float(pe.origin_goal_alignment_0_4) / 4.0), 0.0, 1.0))
    z_prompt[1] = float(np.clip(0.5 * z_prompt[1] + 0.5 * (1.0 - float(pe.step_continuity_0_4) / 4.0), 0.0, 1.0))
    s_clar = float(pe.specification_clarity_0_4) / 4.0
    z_prompt[8] = float(np.clip(0.5 * z_prompt[8] + 0.5 * s_clar, 0.0, 1.0))
    z_prompt[9] = float(np.clip(0.5 * z_prompt[9] + 0.5 * (1.0 - s_clar), 0.0, 1.0))
    if pe.contradicted_constraints or pe.shift_category == "contradiction":
        z_prompt[7] = max(float(z_prompt[7]), min(1.0, 0.45 + 0.20 * len(pe.contradicted_constraints)))
    if pe.shift_category == "scope_creep":
        z_prompt[6] = max(float(z_prompt[6]), 0.55)
    elif pe.shift_category == "corrective_repeat":
        z_prompt[12] = max(float(z_prompt[12]), 0.50)

    p_idx = {name: i for i, name in enumerate(PROMPT_FEATURE_NAMES)}
    for k, val in (pe.signal_overrides or {}).items():
        if k in p_idx:
            z_prompt[p_idx[k]] = float(val)
            explicit_overrides.add(k)

    # Alignment 14D rubric + explicit overrides
    ta = payload.task_alignment_eval
    u_scope = 1.0 - float(ta.scope_precision_0_4) / 4.0
    u_const = 1.0 - float(ta.constraint_compliance_0_4) / 4.0
    u_ver = 1.0 - float(ta.verification_rigor_0_4) / 4.0
    z_align[1] = float(np.clip(0.5 * z_align[1] + 0.5 * u_scope, 0.0, 1.0))
    z_align[6] = float(np.clip(0.5 * z_align[6] + 0.5 * u_ver, 0.0, 1.0))
    z_align[9] = float(np.clip(0.5 * z_align[9] + 0.5 * u_const, 0.0, 1.0))
    if ta.atomic_requirements:
        unmet = [
            _VERDICT_LOSS.get(r.verdict, 0.5) * float(r.importance_weight)
            for r in ta.atomic_requirements
        ]
        tot_w = sum(float(r.importance_weight) for r in ta.atomic_requirements) or 1.0
        z_align[2] = float(np.clip(0.4 * z_align[2] + 0.6 * (sum(unmet) / tot_w), 0.0, 1.0))

    a_idx = {name: i for i, name in enumerate(ALIGNMENT_FEATURE_NAMES)}
    for k, val in (ta.signal_overrides or {}).items():
        if k in a_idx:
            z_align[a_idx[k]] = float(val)
            explicit_overrides.add(k)

    return {
        "z_ling": z_ling,
        "z_act": z_act,
        "z_prompt": z_prompt,
        "z_align": z_align,
        "explicit_overrides": explicit_overrides,
        "has_thought_eval": has_thought_eval,
        "has_prompt_eval": True,
        "has_align_eval": True,
    }


def score_llm_eval_payload(payload: LLMDriftEvalPayload) -> dict[str, Any]:
    """Convert validated LLM Judge JSON output into exact scalar scores & checklist variance."""
    pe = payload.prompt_eval
    ta = payload.task_alignment_eval

    # 1. Prompt Eval Rubric -> S_prompt_llm
    u_origin = 1.0 - float(pe.origin_goal_alignment_0_4) / 4.0
    u_cont = 1.0 - float(pe.step_continuity_0_4) / 4.0
    u_clar = 1.0 - float(pe.specification_clarity_0_4) / 4.0
    contra_boost = min(0.25, 0.15 * len(pe.contradicted_constraints))
    s_prompt_llm = float(np.clip(0.40 * u_origin + 0.35 * u_cont + 0.25 * u_clar + contra_boost, 0.0, 1.0))

    # 2. Task Alignment Rubric & Atomic Requirement Checklist -> L_req, var_req, S_align_llm
    u_scope = 1.0 - float(ta.scope_precision_0_4) / 4.0
    u_constraint = 1.0 - float(ta.constraint_compliance_0_4) / 4.0
    u_verify = 1.0 - float(ta.verification_rigor_0_4) / 4.0
    l_rubric_align = float(0.35 * u_scope + 0.40 * u_constraint + 0.25 * u_verify)

    reqs = ta.atomic_requirements
    if reqs:
        weights = np.array([float(r.importance_weight) for r in reqs], dtype=np.float64)
        losses = np.array([_VERDICT_LOSS.get(r.verdict, 0.5) for r in reqs], dtype=np.float64)
        w_sum = float(np.sum(weights))
        w_norm = weights / max(1e-9, w_sum)
        l_req = float(np.dot(w_norm, losses))
        var_req = float(np.dot(w_norm, (losses - l_req) ** 2))
        hard_viol = 1.0 if any(r.verdict == "violated" and r.importance_weight >= 3 for r in reqs) else 0.0
    else:
        l_req = l_rubric_align
        var_req = 0.0
        hard_viol = 1.0 if ta.constraint_compliance_0_4 == 0 else 0.0

    s_align_llm = float(
        np.clip(0.55 * l_req + 0.45 * l_rubric_align + 0.25 * hard_viol * (1.0 - l_req), 0.0, 1.0)
    )

    return {
        "s_prompt_llm": round(s_prompt_llm, 4),
        "s_align_llm": round(s_align_llm, 4),
        "l_req": round(l_req, 4),
        "var_req": round(var_req, 6),
        "l_rubric_align": round(l_rubric_align, 4),
        "hard_violation": bool(hard_viol > 0.5),
        "n_requirements": len(reqs),
        "judge_confidence": round(float(ta.judge_confidence), 4),
    }


def fuse_statistical_and_llm_scores(
    s_stat: float,
    n_baseline: int,
    s_llm: float | None = None,
    n_requirements: int = 0,
    judge_confidence: float = 0.0,
    cold_start_threshold: int = 35,
    extra_pass_var: float = 0.0,
) -> dict[str, Any]:
    """Beta-posterior epistemic variance & inverse-variance precision fusion (Law of Total Variance)."""
    s_st = float(np.clip(s_stat, 0.0, 1.0))
    gamma = min(1.0, float(max(0, n_baseline)) / float(max(1, cold_start_threshold)))
    kappa_stat = 3.0 + 12.0 * gamma
    alpha_stat = 1.0 + kappa_stat * s_st
    beta_stat = 1.0 + kappa_stat * (1.0 - s_st)
    sum_stat = alpha_stat + beta_stat
    var_stat = (alpha_stat * beta_stat) / ((sum_stat ** 2) * (sum_stat + 1.0))
    tau_stat = 1.0 / max(1e-9, var_stat)

    if s_llm is None:
        std_only = math.sqrt(max(0.0, var_stat))
        return {
            "llm_active": False,
            "s_stat": round(s_st, 4),
            "s_llm": None,
            "kappa_stat": round(kappa_stat, 4),
            "alpha_stat": round(alpha_stat, 4),
            "beta_stat": round(beta_stat, 4),
            "var_stat": round(var_stat, 6),
            "tau_stat": round(tau_stat, 2),
            "kappa_llm": 0.0,
            "alpha_llm": None,
            "beta_llm": None,
            "var_llm": None,
            "tau_llm": 0.0,
            "w_stat": 1.0,
            "w_llm": 0.0,
            "fused_score": round(s_st, 4),
            "var_fused": round(var_stat, 6),
            "std_fused": round(std_only, 4),
            "ci_95": [round(max(0.0, s_st - 1.96 * std_only), 4), round(min(1.0, s_st + 1.96 * std_only), 4)],
            "disagreement_gap": 0.0,
        }

    s_lm = float(np.clip(s_llm, 0.0, 1.0))
    conf = float(np.clip(judge_confidence, 0.05, 1.0))
    kappa_llm = 2.0 + (max(1, int(n_requirements)) + 3.0) * conf
    alpha_llm = 1.0 + kappa_llm * s_lm
    beta_llm = 1.0 + kappa_llm * (1.0 - s_lm)
    sum_llm = alpha_llm + beta_llm
    var_llm = (alpha_llm * beta_llm) / ((sum_llm ** 2) * (sum_llm + 1.0)) + max(0.0, float(extra_pass_var))
    tau_llm = 1.0 / max(1e-9, var_llm)

    tau_sum = tau_stat + tau_llm
    w_stat = tau_stat / tau_sum
    w_llm = tau_llm / tau_sum

    fused = float(np.clip(w_stat * s_st + w_llm * s_lm, 0.0, 1.0))
    var_fused = (1.0 / tau_sum) + w_stat * w_llm * ((s_st - s_lm) ** 2)
    std_fused = math.sqrt(max(0.0, var_fused))
    return {
        "llm_active": True,
        "s_stat": round(s_st, 4),
        "s_llm": round(s_lm, 4),
        "kappa_stat": round(kappa_stat, 4),
        "alpha_stat": round(alpha_stat, 4),
        "beta_stat": round(beta_stat, 4),
        "var_stat": round(var_stat, 6),
        "tau_stat": round(tau_stat, 2),
        "kappa_llm": round(kappa_llm, 4),
        "alpha_llm": round(alpha_llm, 4),
        "beta_llm": round(beta_llm, 4),
        "var_llm": round(var_llm, 6),
        "tau_llm": round(tau_llm, 2),
        "w_stat": round(w_stat, 4),
        "w_llm": round(w_llm, 4),
        "fused_score": round(fused, 4),
        "var_fused": round(var_fused, 6),
        "std_fused": round(std_fused, 4),
        "ci_95": [round(max(0.0, fused - 1.96 * std_fused), 4), round(min(1.0, fused + 1.96 * std_fused), 4)],
        "disagreement_gap": round(abs(s_st - s_lm), 4),
    }


def parse_judge_json(raw_text: str) -> LLMDriftEvalPayload:
    """Strip optional markdown fences and validate Judge JSON output via Pydantic."""
    clean = (raw_text or "").strip()
    if clean.startswith("```"):
        lines = clean.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        clean = "\n".join(lines).strip()
    data = json.loads(clean)
    return LLMDriftEvalPayload.model_validate(data)


DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_HF_BASE_URL = "https://router.huggingface.co/v1/chat/completions"
DEFAULT_HF_MODEL = "Qwen/Qwen2.5-7B-Instruct"
_PREFERRED_OLLAMA_PREFIXES = ("qwen2.5", "llama3.2", "llama3.1", "gemma2", "gemma3", "mistral", "phi4", "phi3", "deepseek")


def default_config_path() -> Path:
    """Return path to persistent reviewer configuration file (~/.agy-thought-drift/config.json)."""
    env_p = (os.environ.get("AGY_DRIFT_CONFIG_PATH") or "").strip()
    if env_p:
        return Path(env_p)
    return DEFAULT_DATA_DIR / "config.json"


def _read_config_with_legacy_fallback(cfg_path: Path) -> dict[str, Any]:
    if cfg_path.exists():
        return json.loads(cfg_path.read_text(encoding="utf-8"))
    legacy_path = Path.home() / ".agy_thought_drift" / "config.json"
    if cfg_path == DEFAULT_DATA_DIR / "config.json" and legacy_path.exists():
        return json.loads(legacy_path.read_text(encoding="utf-8"))
    return {}


def load_reviewer_config() -> dict[str, Any]:
    """Load persisted AI Reviewer provider settings with safe defaults."""
    defaults: dict[str, Any] = {
        "provider": "auto",  # auto | ollama | huggingface | off
        "ollama_url": normalize_http_url(os.environ.get("AGY_DRIFT_OLLAMA_URL") or DEFAULT_OLLAMA_URL),
        "ollama_model": (os.environ.get("AGY_DRIFT_OLLAMA_MODEL") or "").strip(),
        "hf_model": (os.environ.get("AGY_DRIFT_HF_MODEL") or DEFAULT_HF_MODEL).strip(),
        "hf_base_url": (os.environ.get("AGY_DRIFT_HF_BASE_URL") or DEFAULT_HF_BASE_URL).strip(),
    }
    cfg_path = default_config_path()
    try:
        raw = _read_config_with_legacy_fallback(cfg_path)
        if isinstance(raw, dict):
            for key in defaults:
                if key in raw and isinstance(raw[key], str):
                    defaults[key] = raw[key].strip()
    except Exception:
        pass
    if defaults["provider"] not in ("auto", "ollama", "huggingface", "off"):
        defaults["provider"] = "auto"
    defaults["ollama_url"] = normalize_http_url(defaults["ollama_url"], DEFAULT_OLLAMA_URL)
    if not defaults["hf_model"]:
        defaults["hf_model"] = DEFAULT_HF_MODEL
    if not defaults["hf_base_url"]:
        defaults["hf_base_url"] = DEFAULT_HF_BASE_URL
    return defaults


def save_reviewer_config(
    provider: str = "auto",
    ollama_model: str = "",
    ollama_url: str = "",
    hf_model: str = "",
    hf_base_url: str = "",
) -> dict[str, Any]:
    """Persist AI Reviewer provider settings to ~/.agy-thought-drift/config.json."""
    cur = load_reviewer_config()
    eff_provider = (provider or cur["provider"]).strip().lower()
    if eff_provider not in ("auto", "ollama", "huggingface", "off"):
        eff_provider = "auto"
    updated = {
        "provider": eff_provider,
        "ollama_url": normalize_http_url(ollama_url or cur["ollama_url"], DEFAULT_OLLAMA_URL),
        "ollama_model": (ollama_model if ollama_model is not None else cur["ollama_model"]).strip(),
        "hf_model": (hf_model or cur["hf_model"] or DEFAULT_HF_MODEL).strip(),
        "hf_base_url": (hf_base_url or cur["hf_base_url"] or DEFAULT_HF_BASE_URL).strip(),
    }
    cfg_path = default_config_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(updated, indent=2), encoding="utf-8")
    return updated


def probe_ollama(base_url: str = DEFAULT_OLLAMA_URL, timeout: float = 1.5) -> dict[str, Any]:
    """Check if local Ollama daemon is reachable and list pulled models."""
    url = normalize_http_url(base_url, DEFAULT_OLLAMA_URL)
    try:
        req = urllib.request.Request(f"{url}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = [
            str(m.get("name") or "").strip()
            for m in (data.get("models") or [])
            if isinstance(m, dict) and str(m.get("name") or "").strip()
        ]
        recommended = ""
        for pref in _PREFERRED_OLLAMA_PREFIXES:
            hit = next((m for m in models if m.lower().startswith(pref)), "")
            if hit:
                recommended = hit
                break
        if not recommended and models:
            recommended = models[0]
        return {
            "running": True,
            "base_url": url,
            "models": models,
            "recommended_model": recommended,
        }
    except Exception:
        return {
            "running": False,
            "base_url": url,
            "models": [],
            "recommended_model": "",
        }


def _call_ollama_judge(
    base_url: str,
    model_name: str,
    user_prompt: str,
    timeout: float = 30.0,
) -> tuple[str, str]:
    """Call local Ollama /api/chat in strict JSON mode (zero external API keys)."""
    url = f"{normalize_http_url(base_url, DEFAULT_OLLAMA_URL)}/api/chat"
    body = json.dumps(
        {
            "model": model_name,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.0},
            "messages": [
                {"role": "system", "content": LLM_JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }
    ).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw_resp = json.loads(resp.read().decode("utf-8"))
    content = str((raw_resp.get("message") or {}).get("content") or "")
    return content, f"ollama:{model_name}"


def _call_huggingface_judge(
    token: str,
    model_name: str,
    base_url: str,
    user_prompt: str,
    timeout: float = 20.0,
) -> tuple[str, str]:
    """Call Hugging Face Inference Router (OpenAI-compatible JSON chat completions)."""
    body = json.dumps(
        {
            "model": model_name,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": LLM_JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }
    ).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {token}",
    }
    req = urllib.request.Request(base_url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw_resp = json.loads(resp.read().decode("utf-8"))
    content = str(raw_resp["choices"][0]["message"]["content"])
    return content, f"huggingface:{model_name}"


def run_llm_drift_judge(
    origin_prompt: str,
    prev_effective_prompt: str,
    current_prompt: str,
    tool_events: list[dict[str, Any]],
    deliverable_text: str,
    timeout: float = 25.0,
    thought_text: str = "",
    ground_truth_facts: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Invoke configured AI Reviewer (Local Ollama, Hugging Face, custom OpenAI-compat, or Gemini)."""
    cfg = load_reviewer_config()
    provider = cfg["provider"]
    if provider == "off":
        return None

    custom_url = (os.environ.get("AGY_DRIFT_LLM_EVAL_URL") or "").strip()
    custom_key = (os.environ.get("AGY_DRIFT_LLM_EVAL_API_KEY") or "").strip()
    hf_token = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACEHUB_API_TOKEN") or "").strip()
    gemini_key = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
    model_name = (os.environ.get("AGY_DRIFT_LLM_EVAL_MODEL") or "gemini-2.5-flash").strip()

    user_prompt = build_llm_judge_user_prompt(
        origin_prompt=origin_prompt,
        prev_effective_prompt=prev_effective_prompt,
        current_prompt=current_prompt,
        tool_events=tool_events,
        deliverable_text=deliverable_text,
        thought_text=thought_text,
        ground_truth_facts=ground_truth_facts,
    )

    try:
        content = ""
        backend_name = ""

        if provider == "ollama":
            probe = probe_ollama(cfg["ollama_url"])
            eff_model = cfg["ollama_model"] or probe.get("recommended_model", "")
            if not probe["running"] or not eff_model:
                return None
            content, backend_name = _call_ollama_judge(cfg["ollama_url"], eff_model, user_prompt, timeout=timeout)
        elif provider == "huggingface":
            if not hf_token:
                return None
            content, backend_name = _call_huggingface_judge(
                hf_token, cfg["hf_model"], cfg["hf_base_url"], user_prompt, timeout=timeout
            )
        elif custom_url:
            body = json.dumps(
                {
                    "model": model_name,
                    "temperature": 0.0,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content": LLM_JUDGE_SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                }
            ).encode("utf-8")
            headers = {"Content-Type": "application/json"}
            if custom_key or gemini_key:
                headers["Authorization"] = f"Bearer {custom_key or gemini_key}"
            req = urllib.request.Request(custom_url, data=body, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw_resp = json.loads(resp.read().decode("utf-8"))
            content = raw_resp["choices"][0]["message"]["content"]
            backend_name = f"openai_compat:{model_name}"
        else:
            probe = probe_ollama(cfg["ollama_url"], timeout=1.0)
            eff_ollama = cfg["ollama_model"] or probe.get("recommended_model", "")
            if probe["running"] and eff_ollama:
                content, backend_name = _call_ollama_judge(cfg["ollama_url"], eff_ollama, user_prompt, timeout=timeout)
            elif hf_token:
                content, backend_name = _call_huggingface_judge(
                    hf_token, cfg["hf_model"], cfg["hf_base_url"], user_prompt, timeout=timeout
                )
            elif gemini_key:
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={gemini_key}"
                body = json.dumps(
                    {
                        "systemInstruction": {"parts": [{"text": LLM_JUDGE_SYSTEM_PROMPT}]},
                        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                        "generationConfig": {
                            "temperature": 0.0,
                            "responseMimeType": "application/json",
                        },
                    }
                ).encode("utf-8")
                req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    raw_resp = json.loads(resp.read().decode("utf-8"))
                content = raw_resp["candidates"][0]["content"]["parts"][0]["text"]
                backend_name = f"gemini:{model_name}"
            else:
                return None

        parsed = parse_judge_json(content)
        scores = score_llm_eval_payload(parsed)
        return {
            "backend": backend_name,
            "system_prompt": LLM_JUDGE_SYSTEM_PROMPT,
            "user_prompt": user_prompt,
            "judge_output": parsed.model_dump(),
            "scores": scores,
        }
    except Exception:
        return None


def maybe_auto_run_llm_judge(
    s_prompt_stat: float,
    s_align_stat: float,
    clause_load: float,
    origin_prompt: str,
    prev_effective_prompt: str,
    current_prompt: str,
    tool_events: list[dict[str, Any]],
    deliverable_text: str,
) -> dict[str, Any] | None:
    """Run Tier-2 LLM Judge automatically per `AGY_DRIFT_LLM_EVAL_MODE` when credentials exist."""
    mode = (os.environ.get("AGY_DRIFT_LLM_EVAL_MODE") or "on_watch").strip().lower()
    if mode in ("off", "subagent", "manual"):
        return None

    has_custom = bool((os.environ.get("AGY_DRIFT_LLM_EVAL_URL") or "").strip())
    has_live_flag = (os.environ.get("AGY_DRIFT_ENABLE_LIVE_LLM_JUDGE") or "").strip() == "1"
    if not (has_custom or has_live_flag):
        return None

    should_trigger = (
        mode == "always"
        or max(s_prompt_stat, s_align_stat) >= 0.35
        or clause_load >= 0.45
    )
    if not should_trigger:
        return None
    return run_llm_drift_judge(
        origin_prompt=origin_prompt,
        prev_effective_prompt=prev_effective_prompt,
        current_prompt=current_prompt,
        tool_events=tool_events,
        deliverable_text=deliverable_text,
    )
