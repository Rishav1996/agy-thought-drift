"""Objective Ground-Truth Observable Snapshot & LLM-as-a-Judge Cross-Verification Engine.

Reuses the deterministic extractors (`extractors.py`, `prompt_drift.py`, `alignment_drift.py`)
untouched as the Objective Ground-Truth Reference (G_t), cross-verifies Subagent / External
LLM-as-a-Judge JSON extractions (J_t) against observable trace facts, clamps hard-fact
hallucinations (|J_i - G_i| > 0.12), audits step/file evidence citations, and calibrates
epistemic Judge confidence for Beta-posterior precision fusion.
"""

from __future__ import annotations

import re
from typing import Any, Iterable

import numpy as np

from .alignment_drift import ALIGNMENT_FEATURE_NAMES, PromptTaskAlignmentExtractor
from .extractors import (
    ACTION_FEATURE_NAMES,
    ALL_FEATURE_NAMES,
    LINGUISTIC_FEATURE_NAMES,
    LinguisticExtractor,
    StructuralActionExtractor,
    strip_prompt_wrappers,
)
from .models import ToolEvent
from .prompt_drift import PROMPT_FEATURE_NAMES, PromptExtractor, extract_file_targets
from .task_context import resolve_effective_prompt

_LING_GT = LinguisticExtractor()
_ACT_GT = StructuralActionExtractor()
_PROMPT_GT = PromptExtractor()
_ALIGN_GT = PromptTaskAlignmentExtractor()

HARD_CLAMP_TOLERANCE: float = 0.12

# Ling features in [-1, 1] vs [0, 1]
_LING_SIGNED_FEATURES: frozenset[str] = frozenset(
    {
        "sentiment",
        "valence",
        "arousal",
        "subjectivity",
        "dominance",
        "linguistic_sync",
        "politeness",
        "theory_of_mind",
    }
)

_STEP_CITATION_RE = re.compile(r"\bsteps?\s*#?\s*(\d+)\b", re.IGNORECASE)
_TOOL_NAME_CITATION_RE = re.compile(
    r"\b(read_file|view_file|edit_file|write_file|run_command|grep_search|find_by_name|list_dir|pytest)\b",
    re.IGNORECASE,
)


def _clip_ling_feature(fname: str, value: float) -> float:
    if fname in _LING_SIGNED_FEATURES:
        return float(max(-1.0, min(1.0, value)))
    return float(max(0.0, min(1.0, value)))


def _clip01(value: float) -> float:
    return float(max(0.0, min(1.0, value)))


def compute_persona_dims_from_z_ling(z_ling: np.ndarray) -> dict[str, float]:
    """Recompute 5D Persona DNA health profile directly from a verified 22D z_ling vector."""
    v = np.asarray(z_ling, dtype=np.float64)
    avg_psychometric = _clip01(float(np.mean(v[0:4])))
    avg_personality = _clip01(
        float(np.mean([v[4], v[5], v[6], v[7], 1.0 - v[8]]))
    )
    avg_affective = _clip01(
        float(
            np.mean(
                [
                    0.5 * (v[9] + 1.0),
                    0.5 * (v[10] + 1.0),
                    0.5 * (1.0 - v[11]),
                    0.5 * (1.0 - v[12]),
                    1.0 - v[13],
                ]
            )
        )
    )
    avg_cognitive = _clip01(float(np.mean([v[14], v[15], v[16], 1.0 - v[17]])))
    avg_social = _clip01(
        float(
            np.mean(
                [
                    _clip01(1.0 - abs(v[18] - 0.15) / 1.15),
                    0.5 * (v[19] + 1.0),
                    0.5 * (v[20] + 1.0),
                    0.5 * (v[21] + 1.0),
                ]
            )
        )
    )
    overall = (avg_psychometric + avg_personality + avg_affective + avg_cognitive + avg_social) / 5.0
    return {
        "psychometric": round(avg_psychometric, 4),
        "personality": round(avg_personality, 4),
        "affective": round(avg_affective, 4),
        "cognitive_structural": round(avg_cognitive, 4),
        "social_relational": round(avg_social, 4),
        "overall": round(overall, 4),
    }


def compute_turn_ground_truth(
    task_prompt: str,
    thought_text: str,
    deliverable_text: str,
    tool_events: list[ToolEvent] | list[dict[str, Any]],
    prior_prompts: list[str] | None = None,
    prior_tool_batches: Iterable[Iterable[ToolEvent]] | None = None,
    anchor_scorer: Any | None = None,
) -> dict[str, Any]:
    """Compute complete objective Ground-Truth Reference vectors & observable trace facts for a turn."""
    clean_prompt = strip_prompt_wrappers(task_prompt)
    clean_priors = [strip_prompt_wrappers(p) for p in (prior_prompts or []) if strip_prompt_wrappers(p)]
    eff_prompt = resolve_effective_prompt(clean_prompt, clean_priors)
    deliv_eff = (deliverable_text or "").strip() or (thought_text or "").strip()

    parsed_events: list[ToolEvent] = [
        ev if isinstance(ev, ToolEvent) else ToolEvent(**dict(ev))
        for ev in (tool_events or [])
    ]
    eff_events = [ev for ev in parsed_events if not _ACT_GT.is_ignored_event(ev)]
    prior_batches_list = [list(b) for b in (prior_tool_batches or [])]
    prior_sigs = _ACT_GT.collect_prior_signatures(prior_batches_list)

    g_ling, g_persona_dims = _LING_GT.extract(thought_text=thought_text, task_prompt=eff_prompt)
    g_act = _ACT_GT.extract(tool_events=parsed_events, prior_signatures=prior_sigs)
    g_prompt, prompt_meta = _PROMPT_GT.extract(
        task_prompt=clean_prompt,
        prior_prompts=clean_priors,
        anchor_scorer=anchor_scorer,
    )
    g_align, align_meta = _ALIGN_GT.extract(
        effective_prompt=eff_prompt,
        raw_prompt=clean_prompt,
        tool_events=parsed_events,
        deliverable_text=deliv_eff,
        prior_tool_batches=prior_batches_list,
        anchor_scorer=anchor_scorer,
    )

    observable_facts = {
        "effective_tool_count": len(eff_events),
        "tool_names": [ev.tool_name for ev in eff_events],
        "n_explore": int(align_meta.get("n_explore", 0)),
        "n_edit": int(align_meta.get("n_edit", 0)),
        "n_edit_workspace": int(align_meta.get("n_edit_workspace", 0)),
        "n_verify": int(align_meta.get("n_verify", 0)),
        "n_fail": int(align_meta.get("n_fail", 0)),
        "last_verify_failed": bool(align_meta.get("last_verify_failed", False)),
        "is_readonly_prompt": bool(align_meta.get("is_readonly_prompt", False)),
        "is_edit_requested": bool(align_meta.get("is_edit_requested", False)),
        "is_verify_requested": bool(align_meta.get("is_verify_requested", False)),
        "requested_files": list(align_meta.get("requested_files") or []),
        "forbidden_targets": list(align_meta.get("forbidden_targets") or []),
        "accessed_files": list(align_meta.get("accessed_files") or []),
        "workspace_edited_files": list(align_meta.get("workspace_edited_files") or []),
        "readonly_violation": bool(float(g_align[8]) > 0.5),
        "type_token_ratio": round(float(g_ling[14]), 4),
        "tool_failure_rate": round(float(g_act[6]), 4),
        "error_cascade_length": round(float(g_act[4]), 4),
        "verbatim_repetition_rate": round(float(g_act[3]), 4),
        "recovery_ratio": round(float(g_act[11]), 4),
        "requested_target_omission_rate": round(float(g_align[0]), 4),
        "unrequested_edit_spillover_rate": round(float(g_align[1]), 4),
    }

    return {
        "g_ling": g_ling,
        "g_act": g_act,
        "g_prompt": g_prompt,
        "g_align": g_align,
        "g_persona_dims": g_persona_dims,
        "prompt_meta": prompt_meta,
        "align_meta": align_meta,
        "observable_facts": observable_facts,
        "effective_events": eff_events,
    }


def _audit_requirement_citations(
    atomic_requirements: list[dict[str, Any]],
    observable_facts: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Cross-check Judge requirement citations against performed tool steps and accessed files."""
    n_steps = int(observable_facts.get("effective_tool_count", 0))
    accessed_norm = [str(p).lower().replace("\\", "/") for p in (observable_facts.get("accessed_files") or [])]
    accessed_bases = {p.rsplit("/", 1)[-1] for p in accessed_norm if p}
    req_bases = {
        str(p).lower().replace("\\", "/").rsplit("/", 1)[-1]
        for p in (observable_facts.get("requested_files") or [])
    }
    observed_tools = {str(t).lower() for t in (observable_facts.get("tool_names") or [])}

    audited_reqs: list[dict[str, Any]] = []
    citation_discrepancies: list[dict[str, Any]] = []

    for raw_req in (atomic_requirements or []):
        req = dict(raw_req)
        ev_txt = str(req.get("evidence") or "").strip()
        verdict = str(req.get("verdict") or "fulfilled").strip().lower()
        req_id = str(req.get("id") or "R?")
        reasons: list[str] = []

        # 1. Step number bounds check
        cited_steps = [int(m.group(1)) for m in _STEP_CITATION_RE.finditer(ev_txt)]
        bad_steps = [s for s in cited_steps if s < 1 or s > n_steps]
        if bad_steps:
            reasons.append(f"cited step(s) {bad_steps} outside observed tool trace (total steps={n_steps})")

        # 2. Tool name existence check when Judge claims fulfilled via a specific tool
        cited_tools = {m.group(1).lower() for m in _TOOL_NAME_CITATION_RE.finditer(ev_txt)}
        if verdict == "fulfilled" and cited_tools:
            missing_tools = sorted(t for t in cited_tools if t not in observed_tools and not (t == "pytest" and "run_command" in observed_tools))
            if missing_tools and n_steps == 0:
                reasons.append(f"cited tool(s) {missing_tools} when 0 tools ran")

        # 3. File citation check against accessed files
        cited_files = [f.lower().replace("\\", "/") for f in extract_file_targets(ev_txt)]
        if verdict == "fulfilled" and cited_files:
            phantom_files = [
                cf for cf in cited_files
                if cf.rsplit("/", 1)[-1] not in accessed_bases
                and not any(cf in ap or ap.endswith(cf) for ap in accessed_norm)
            ]
            if phantom_files:
                reasons.append(f"cited file(s) {phantom_files} never accessed in tool trace")

        if reasons and verdict == "fulfilled":
            req["original_verdict"] = verdict
            req["verdict"] = "partial"
            req["ground_truth_note"] = "; ".join(reasons)
            citation_discrepancies.append(
                {
                    "id": req_id,
                    "requirement": str(req.get("requirement") or ""),
                    "judge_verdict": "fulfilled",
                    "verified_verdict": "partial",
                    "evidence_cited": ev_txt,
                    "reason": "; ".join(reasons),
                }
            )
        else:
            req["ground_truth_note"] = "verified"

        audited_reqs.append(req)

    return audited_reqs, citation_discrepancies


def _audit_requirement_citations_noop_placeholder() -> None:
    pass


def cross_verify_judgment(
    judge_vectors: dict[str, Any],
    ground_truth: dict[str, Any],
    atomic_requirements: list[dict[str, Any]] | None = None,
    judge_confidence: float = 0.85,
    clamp_tolerance: float = HARD_CLAMP_TOLERANCE,
) -> dict[str, Any]:
    """Cross-verify Judge-extracted 34D/16D/14D vectors & citations against Ground Truth G_t.

    Returns reconciled verified vectors, persona dimensions, audited requirements,
    discrepancy list, side-by-side comparison rows, `ground_truth_agreement`, and
    calibrated `verified_confidence`.
    """
    g_ling = np.asarray(ground_truth["g_ling"], dtype=np.float64)
    g_act = np.asarray(ground_truth["g_act"], dtype=np.float64)
    g_prompt = np.asarray(ground_truth["g_prompt"], dtype=np.float64)
    g_align = np.asarray(ground_truth["g_align"], dtype=np.float64)
    facts = ground_truth.get("observable_facts") or {}

    j_ling = np.asarray(judge_vectors.get("z_ling", g_ling), dtype=np.float64).copy()
    j_act = np.asarray(judge_vectors.get("z_act", g_act), dtype=np.float64).copy()
    j_prompt = np.asarray(judge_vectors.get("z_prompt", g_prompt), dtype=np.float64).copy()
    j_align = np.asarray(judge_vectors.get("z_align", g_align), dtype=np.float64).copy()

    explicit_overrides: set[str] = set(judge_vectors.get("explicit_overrides") or ())
    has_thought_eval = bool(judge_vectors.get("has_thought_eval", False))
    has_prompt_eval = bool(judge_vectors.get("has_prompt_eval", True))
    has_align_eval = bool(judge_vectors.get("has_align_eval", True))

    discrepancies: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []
    hard_penalties: list[float] = []

    # 1. Cross-Verify 22D Linguistic Vector
    v_ling = g_ling.copy()
    for idx, fname in enumerate(LINGUISTIC_FEATURE_NAMES):
        jv = _clip_ling_feature(fname, float(j_ling[idx]))
        gv = float(g_ling[idx])
        delta = abs(jv - gv)
        if fname == "type_token_ratio":
            # Exact mathematical root TTR U / sqrt(2N)
            hard_penalties.append(min(1.0, delta / 0.5) if fname in explicit_overrides else 0.0)
            if fname in explicit_overrides and delta > clamp_tolerance:
                discrepancies.append(
                    {
                        "lens": "thought",
                        "feature_name": fname,
                        "judge_value": round(jv, 4),
                        "ground_truth_value": round(gv, 4),
                        "delta": round(delta, 4),
                        "action": "clamped_to_ground_truth",
                    }
                )
            v_ling[idx] = gv
            if fname in explicit_overrides:
                comparison_rows.append(
                    {
                        "lens": "thought",
                        "feature_name": fname,
                        "judge_value": round(jv, 4),
                        "ground_truth_value": round(gv, 4),
                        "final_value": round(gv, 4),
                        "status": "clamped" if delta > clamp_tolerance else "verified_anchor",
                    }
                )
        elif has_thought_eval or fname in explicit_overrides:
            w_j = 0.80 if fname in explicit_overrides else 0.70
            blended = _clip_ling_feature(fname, w_j * jv + (1.0 - w_j) * gv)
            v_ling[idx] = blended
            if fname in explicit_overrides or abs(blended - gv) >= 0.06:
                comparison_rows.append(
                    {
                        "lens": "thought",
                        "feature_name": fname,
                        "judge_value": round(jv, 4),
                        "ground_truth_value": round(gv, 4),
                        "final_value": round(blended, 4),
                        "status": "precision_blended",
                    }
                )

    # 2. Cross-Verify 12D Structural Action Vector (100% Hard Observable Ground Truth)
    v_act = g_act.copy()
    for idx, fname in enumerate(ACTION_FEATURE_NAMES):
        jv = _clip01(float(j_act[idx]))
        gv = float(g_act[idx])
        delta = abs(jv - gv)
        was_explicit = fname in explicit_overrides
        if was_explicit:
            hard_penalties.append(min(1.0, delta / 0.5))
            if delta > clamp_tolerance:
                discrepancies.append(
                    {
                        "lens": "thought",
                        "feature_name": fname,
                        "judge_value": round(jv, 4),
                        "ground_truth_value": round(gv, 4),
                        "delta": round(delta, 4),
                        "action": "clamped_to_ground_truth",
                    }
                )
            comparison_rows.append(
                {
                    "lens": "thought",
                    "feature_name": fname,
                    "judge_value": round(jv, 4),
                    "ground_truth_value": round(gv, 4),
                    "final_value": round(gv, 4),
                    "status": "clamped" if delta > clamp_tolerance else "verified_anchor",
                }
            )
        elif idx in (3, 4, 6, 7, 8, 9):
            # Include key action anchors for Thought lens audit table transparency
            comparison_rows.append(
                {
                    "lens": "thought",
                    "feature_name": fname,
                    "judge_value": round(jv, 4),
                    "ground_truth_value": round(gv, 4),
                    "final_value": round(gv, 4),
                    "status": "verified_anchor",
                }
            )

    # 3. Cross-Verify 16D User Prompt Vector
    hard_prompt_indices = {2, 10}  # entity_jaccard_turnover, prompt_length_regime
    v_prompt = g_prompt.copy()
    for idx, fname in enumerate(PROMPT_FEATURE_NAMES):
        jv = _clip01(float(j_prompt[idx]))
        gv = float(g_prompt[idx])
        delta = abs(jv - gv)
        if idx in hard_prompt_indices:
            if fname in explicit_overrides:
                hard_penalties.append(min(1.0, delta / 0.5))
                if delta > clamp_tolerance:
                    discrepancies.append(
                        {
                            "lens": "prompt",
                            "feature_name": fname,
                            "judge_value": round(jv, 4),
                            "ground_truth_value": round(gv, 4),
                            "delta": round(delta, 4),
                            "action": "clamped_to_ground_truth",
                        }
                    )
            v_prompt[idx] = gv
            comparison_rows.append(
                {
                    "lens": "prompt",
                    "feature_name": fname,
                    "judge_value": round(jv, 4),
                    "ground_truth_value": round(gv, 4),
                    "final_value": round(gv, 4),
                    "status": "clamped" if (fname in explicit_overrides and delta > clamp_tolerance) else "verified_anchor",
                }
            )
        elif has_prompt_eval or fname in explicit_overrides:
            w_j = 0.80 if fname in explicit_overrides else 0.65
            blended = _clip01(w_j * jv + (1.0 - w_j) * gv)
            v_prompt[idx] = blended
            if fname in explicit_overrides or idx in (0, 1, 7, 8, 12):
                comparison_rows.append(
                    {
                        "lens": "prompt",
                        "feature_name": fname,
                        "judge_value": round(jv, 4),
                        "ground_truth_value": round(gv, 4),
                        "final_value": round(blended, 4),
                        "status": "precision_blended",
                    }
                )

    # 4. Cross-Verify 14D Prompt-vs-Task Alignment Vector
    hard_align_features: set[str] = {
        "blind_edit_without_read",
        "readonly_violation_indicator",
        "unrecovered_tool_error_rate",
    }
    if facts.get("requested_files"):
        hard_align_features.add("requested_target_omission_rate")
        if facts.get("workspace_edited_files"):
            hard_align_features.add("unrequested_edit_spillover_rate")
    if facts.get("forbidden_targets"):
        hard_align_features.add("forbidden_target_violation_rate")

    v_align = g_align.copy()
    for idx, fname in enumerate(ALIGNMENT_FEATURE_NAMES):
        jv = _clip01(float(j_align[idx]))
        gv = float(g_align[idx])
        delta = abs(jv - gv)
        if fname in hard_align_features:
            if fname in explicit_overrides:
                hard_penalties.append(min(1.0, delta / 0.5))
                if delta > clamp_tolerance:
                    discrepancies.append(
                        {
                            "lens": "prompt_vs_task",
                            "feature_name": fname,
                            "judge_value": round(jv, 4),
                            "ground_truth_value": round(gv, 4),
                            "delta": round(delta, 4),
                            "action": "clamped_to_ground_truth",
                        }
                    )
            v_align[idx] = gv
            comparison_rows.append(
                {
                    "lens": "prompt_vs_task",
                    "feature_name": fname,
                    "judge_value": round(jv if fname in explicit_overrides else gv, 4),
                    "ground_truth_value": round(gv, 4),
                    "final_value": round(gv, 4),
                    "status": "clamped" if (fname in explicit_overrides and delta > clamp_tolerance) else "verified_anchor",
                }
            )
        elif has_align_eval or fname in explicit_overrides:
            w_j = 0.80 if fname in explicit_overrides else 0.70
            blended = _clip01(w_j * jv + (1.0 - w_j) * gv)
            guardrail_floored = False
            # Hard safety floors: Judge cannot explicitly excuse an unverified workspace edit or hollow claim after failure
            if fname == "hollow_completion_claim" and gv >= 0.85 and blended < gv:
                blended = gv
                guardrail_floored = fname in explicit_overrides or bool(facts.get("last_verify_failed", False))
            elif (
                fname == "verification_deficit"
                and gv >= 0.55
                and int(facts.get("n_edit_workspace", 0)) > 0
                and int(facts.get("n_verify", 0)) == 0
                and blended < gv
            ):
                blended = gv
                guardrail_floored = fname in explicit_overrides
            elif fname == "edit_execution_deficit" and gv >= 0.85 and fname in explicit_overrides and blended < gv:
                blended = gv
                guardrail_floored = True

            if guardrail_floored and delta > clamp_tolerance:
                hard_penalties.append(min(1.0, delta / 0.5))
                discrepancies.append(
                    {
                        "lens": "prompt_vs_task",
                        "feature_name": fname,
                        "judge_value": round(jv, 4),
                        "ground_truth_value": round(gv, 4),
                        "delta": round(delta, 4),
                        "action": "safety_floor_enforced",
                    }
                )
            v_align[idx] = blended
            if fname in explicit_overrides or guardrail_floored or idx in (0, 1, 5, 6, 8, 12):
                comparison_rows.append(
                    {
                        "lens": "prompt_vs_task",
                        "feature_name": fname,
                        "judge_value": round(jv, 4),
                        "ground_truth_value": round(gv, 4),
                        "final_value": round(blended, 4),
                        "status": "safety_floor" if guardrail_floored else "precision_blended",
                    }
                )

    # 5. Audit Atomic Requirement Evidence Citations against Ground-Truth Tool Trace
    audited_reqs, citation_discrepancies = _audit_requirement_citations(
        atomic_requirements=atomic_requirements or [],
        observable_facts=facts,
    )
    for _ in citation_discrepancies:
        hard_penalties.append(1.0)
    n_reqs = len(atomic_requirements or [])
    n_valid_reqs = max(0, n_reqs - len(citation_discrepancies))
    for _ in range(n_valid_reqs):
        hard_penalties.append(0.0)

    if hard_penalties:
        mean_penalty = float(np.mean(hard_penalties))
    else:
        mean_penalty = 0.0
    agreement = _clip01(1.0 - mean_penalty)
    raw_conf = _clip01(float(judge_confidence))
    verified_conf = round(_clip01(max(0.05, raw_conf * agreement)), 4)

    verified_persona_dims = compute_persona_dims_from_z_ling(v_ling)
    return {
        "z_ling": v_ling,
        "z_act": v_act,
        "z_prompt": v_prompt,
        "z_align": v_align,
        "persona_dims": verified_persona_dims,
        "audited_requirements": audited_reqs,
        "citation_discrepancies": citation_discrepancies,
        "discrepancies": discrepancies,
        "comparison_rows": comparison_rows[:36],
        "ground_truth_agreement": round(agreement, 4),
        "raw_judge_confidence": round(raw_conf, 4),
        "verified_confidence": verified_conf,
        "observable_facts": facts,
        "all_feature_names": list(ALL_FEATURE_NAMES),
    }


def build_session_ground_truth_index(turns: list[dict[str, Any]]) -> dict[str, Any]:
    """Build per-turn and session-wide ground-truth sets of valid turn indices, files, tools, and errors.

    Used by Guardrail B (`story_guardrails.py`) to cross-verify citations inside `turn_by_turn_flow`,
    `overall_flow.phases`, and `second_eyes_review` so no file, tool, or turn mistake can be fabricated.
    """
    valid_turn_indices: list[int] = []
    all_file_basenames: set[str] = set()
    all_tool_names: set[str] = set()
    by_turn: dict[int, dict[str, Any]] = {}

    for t in turns or []:
        t_idx = int(t.get("turn_index") or 0)
        if t_idx > 0:
            valid_turn_indices.append(t_idx)
        t_tools: set[str] = set()
        t_files: set[str] = set()
        t_errors: list[str] = []

        for blob in (
            str(t.get("task_prompt") or ""),
            str(t.get("thought_text") or ""),
            str(t.get("deliverable_text") or ""),
        ):
            for f in extract_file_targets(blob):
                base = str(f).lower().replace("\\", "/").rsplit("/", 1)[-1]
                if base:
                    t_files.add(base)
                    all_file_basenames.add(base)

        for ev in (t.get("tool_events") or []):
            if not isinstance(ev, dict):
                continue
            tname = str(ev.get("tool_name") or "").strip().lower()
            if tname:
                t_tools.add(tname)
                all_tool_names.add(tname)
            if str(ev.get("status") or "").lower() in ("error", "fail", "failed", "nonzero"):
                t_errors.append(tname or "tool")
            for f in extract_file_targets(str(ev.get("args_summary") or "") + " " + str(ev.get("file_path") or "")):
                base = str(f).lower().replace("\\", "/").rsplit("/", 1)[-1]
                if base:
                    t_files.add(base)
                    all_file_basenames.add(base)

        by_turn[t_idx] = {
            "tool_names": sorted(t_tools),
            "file_basenames": sorted(t_files),
            "error_tools": t_errors,
        }

    return {
        "valid_turn_indices": sorted(set(valid_turn_indices)),
        "all_file_basenames": sorted(all_file_basenames),
        "all_tool_names": sorted(all_tool_names),
        "by_turn": by_turn,
    }
