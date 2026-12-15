"""FastMCP server for agy-thought-drift (34D drift scoring, ruptures PELT, CKA, recovery, MCP App)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
try:
    from mcp.server.fastmcp import FastMCP
except ImportError:  # MCP Python SDK v2.0+
    from mcp.server.mcpserver import MCPServer as FastMCP
from mcp.types import CallToolResult, TextContent

from . import __version__
from .alignment_drift import (
    ALIGNMENT_FEATURE_NAMES,
    PromptTaskAlignmentExtractor,
    PromptTaskAlignmentScorer,
)
from .anchors import ContrastiveAnchorScorer
from .changepoint import OfflinePELTSegmenter, analyze_cumulative_growth_series
from .common import (
    derive_contextual_chat_name,
    format_project_display_name,
    is_raw_chat_id_like,
)
from .db import TelemetryStore, derive_project_id, utc_now_iso
from .explainer import (
    ALIGNMENT_SIGNAL_EXPLANATIONS,
    ALIGNMENT_SIGNAL_GROUPS,
    DIMENSION_EXPLANATIONS,
    PROMPT_SIGNAL_EXPLANATIONS,
    PROMPT_SIGNAL_GROUPS,
    SIGNAL_EXPLANATIONS,
    SIGNAL_GROUPS,
    _clean_excerpt,
    build_34d_drilldown,
    build_alignment_math_walkthrough,
    build_alignment_plain_summary,
    build_math_walkthrough,
    build_plain_summary,
    build_prompt_math_walkthrough,
    build_prompt_plain_summary,
    build_stream_drilldown,
    build_thought_journey,
    extract_conversation_context,
    summarize_tool_outcomes,
)
from .extractors import (
    ACTION_FEATURE_NAMES,
    ALL_FEATURE_NAMES,
    LINGUISTIC_FEATURE_NAMES,
    LinguisticExtractor,
    StructuralActionExtractor,
    strip_prompt_wrappers,
)
from .fusion import UnifiedProjectDriftScorer
from .ground_truth import compute_turn_ground_truth, cross_verify_judgment
from .markov_causal import analyze_markov_and_causality
from .llm_eval import (
    AtomicRequirementEval,
    LLMDriftEvalPayload,
    LLM_JUDGE_SYSTEM_PROMPT,
    STRUCTURED_STORY_SYSTEM_PROMPT,
    TransparencyMeta,
    build_llm_judge_user_prompt,
    build_structured_story_user_prompt,
    expand_judge_payload_to_vectors,
    fuse_statistical_and_llm_scores,
    load_reviewer_config,
    maybe_auto_run_llm_judge,
    parse_judge_json,
    probe_ollama,
    run_llm_drift_judge,
    save_reviewer_config,
    score_llm_eval_payload,
)
from .story_guardrails import validate_structured_story_with_guardrails
from .models import (
    DriftMetrics,
    FeedbackResult,
    PreTaskBriefing,
    RecoveryResult,
    SessionChangePointReport,
    ToolEvent,
    TurnInput,
)
from .prompt_drift import (
    PROMPT_FEATURE_NAMES,
    PromptDriftScorer,
    PromptExtractor,
    hybrid_text_similarity,
)
from .task_context import (
    classify_task_profile,
    detect_user_task_shift,
    find_prev_substantive_prompt,
    resolve_effective_prompt,
)

APP_URI = "ui://drift-viewer"
PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_HTML_PATH = PACKAGE_DIR / "ui" / "index.html"

PANE_META: dict[str, Any] = {
    "ui": {
        "resourceUri": APP_URI,
        "visibility": ["model", "app"],
    },
    "com.google.antigravity/ui": {
        "entrypoints": [
            {"type": "aux_pane", "title": "Thought Drift"},
            {"type": "global", "title": "Thought Drift"},
        ]
    },
}

APP_VISIBLE_META: dict[str, Any] = {
    "ui": {
        "visibility": ["model", "app"],
    }
}

mcp = FastMCP("agy-thought-drift")

_LING_EXTRACTOR = LinguisticExtractor()
_ACT_EXTRACTOR = StructuralActionExtractor()
_SCORER = UnifiedProjectDriftScorer()
_PROMPT_EXTRACTOR = PromptExtractor()
_PROMPT_SCORER = PromptDriftScorer()
_ALIGN_EXTRACTOR = PromptTaskAlignmentExtractor()
_ALIGN_SCORER = PromptTaskAlignmentScorer()
_ANCHOR_SCORERS: dict[tuple[str, str], ContrastiveAnchorScorer] = {}


def _get_anchor_scorer(backend: str | None = None) -> ContrastiveAnchorScorer:
    eff_backend = (backend or os.environ.get("AGY_DRIFT_ANCHOR_BACKEND") or "lexical").strip().lower()
    eff_model = (os.environ.get("AGY_DRIFT_EMBEDDING_MODEL") or "all-MiniLM-L6-v2").strip()
    key = (eff_backend, eff_model)
    scorer = _ANCHOR_SCORERS.get(key)
    if scorer is None:
        scorer = ContrastiveAnchorScorer(backend=eff_backend, embedding_model=eff_model)
        _ANCHOR_SCORERS[key] = scorer
    return scorer


def _get_store(db_path: str | Path | None = None) -> TelemetryStore:
    return TelemetryStore(db_path=db_path)


def _resolve_ids(
    store: TelemetryStore,
    project_id: str = "",
    chat_id: str = "",
    workspace_path: str = "",
) -> tuple[str, str]:
    eff_proj = project_id.strip()
    if not eff_proj and workspace_path.strip():
        eff_proj = derive_project_id(workspace_path)
    eff_chat = chat_id.strip()

    if not eff_proj or not eff_chat:
        catalog = store.list_projects_and_chats()
        if catalog:
            if not eff_proj:
                eff_proj = str(catalog[0]["project_id"])
            if not eff_chat:
                matching = [c for c in catalog if c["project_id"] == eff_proj]
                eff_chat = str((matching[0] if matching else catalog[0])["chat_id"])
    return eff_proj or "default-project", eff_chat or "default-chat"


def _build_corrective_guidance(
    unified_drift: float,
    s_ling: float,
    s_act: float,
    discordance: float,
    changepoint_detected: bool,
    turn_index: int,
    top_signals: list[Any],
) -> str:
    sig_str = ", ".join(s.formatted for s in top_signals[:3]) if top_signals else "none"
    tag = "DRIFT ALERT" if (changepoint_detected or unified_drift >= 0.65) else ("WATCH" if unified_drift >= 0.42 else "ON TRACK")
    return (
        f"{tag} at Turn {turn_index} "
        f"(D_proj={unified_drift:.2f}, S_ling={s_ling:.2f}, S_act={s_act:.2f}, Δ={discordance:.2f}; "
        f"top signals: {sig_str})."
    )


def _build_rewind_prompt(
    project_id: str,
    chat_id: str,
    clean_turns: list[dict[str, Any]],
    rewind_to: int,
    fallback_prompt: str = "",
    project_name: str = "",
    chat_name: str = "",
) -> str:
    p_lbl = project_name or format_project_display_name(project_id)
    c_lbl = chat_name or derive_contextual_chat_name(fallback_prompt, p_lbl)
    if not clean_turns:
        clean_fb = strip_prompt_wrappers(fallback_prompt)
        lines = [
            "# Clean Pre-Drift Rewind Context",
            "",
            f"- **Project:** `{p_lbl}` | **Chat:** `{c_lbl}`",
            "- **Verified Cutoff:** Before Turn `1` (Turn `1` itself was rejected as drifted)",
            "",
        ]
        if clean_fb:
            lines.extend(["## Original User Thought / Request", "", clean_fb, ""])
        lines.append("No prior verified turns existed before the drift point. Start fresh from the original user prompt.")
        return "\n".join(lines)

    orig_prompt = ""
    for t in clean_turns:
        if t.get("task_prompt"):
            orig_prompt = strip_prompt_wrappers(str(t["task_prompt"]))
            if orig_prompt:
                break
    if not orig_prompt and fallback_prompt:
        orig_prompt = strip_prompt_wrappers(fallback_prompt)

    lines = [
        "# Clean Pre-Drift Rewind Context",
        "",
        f"- **Project:** `{p_lbl}` | **Chat:** `{c_lbl}`",
        f"- **Verified Cutoff:** Turns `1` through `{rewind_to}` (discard all drifted steps after Turn `{rewind_to}`)",
        "",
        "## Original User Thought / Request",
        "",
        orig_prompt or "_No task prompt recorded._",
        "",
        f"## Verified Progress (Turns 1–{rewind_to})",
        "",
    ]
    # Include up to last 6 verified turns cleanly to keep rewind prompt concise
    slice_turns = clean_turns[-6:]
    for t in slice_turns:
        t_idx = t["turn_index"]
        thought = str(t.get("thought_text") or "").strip().replace("\n", " ")
        if len(thought) > 300:
            thought = thought[:297] + "..."
        tools = [
            f"{ev.get('tool_name', 'tool')} ({ev.get('status', 'success')})"
            for ev in (t.get("tool_events") or [])
            if not _ACT_EXTRACTOR.is_ignored_event(ToolEvent(**dict(ev)))
        ]
        lines.append(f"### Turn {t_idx} — Drift {round(float(t.get('unified_drift_score', 0.0)) * 100)}%")
        if thought:
            lines.append(f"- **Verified Reasoning:** {thought}")
        if tools:
            lines.append(f"- **Tools:** {', '.join(tools[:6])}")
        lines.append("")

    lines.extend(
        [
            "## Recovery Instructions",
            "",
            (
                f"Resume strictly from the verified state at **Turn {rewind_to}** for the original request above. "
                "Ignore any subsequent apologetic loops, unrequested rewrites, or repeated failing commands."
            ),
        ]
    )
    return "\n".join(lines)


def _extract_ui_narratives(llm_raw: dict[str, Any] | None) -> dict[str, str]:
    """Extract subagent-authored UI narratives (or fallback to verified judge rationales)."""
    if not isinstance(llm_raw, dict):
        return {}
    raw_narr = llm_raw.get("ui_narratives")
    out: dict[str, str] = {}
    if isinstance(raw_narr, dict):
        for k in ("thought_summary", "prompt_summary", "task_summary", "journey_why"):
            v = str(raw_narr.get(k) or "").strip()
            if v:
                out[k] = v
    # Fallback to judge rationales if explicit ui_narratives keys weren't supplied
    payload = llm_raw.get("payload") if isinstance(llm_raw.get("payload"), dict) else llm_raw
    if isinstance(payload, dict):
        if "thought_summary" not in out:
            te = payload.get("thought_eval")
            if isinstance(te, dict) and str(te.get("rationale") or "").strip():
                out["thought_summary"] = str(te["rationale"]).strip()
        if "prompt_summary" not in out:
            pe = payload.get("prompt_eval")
            if isinstance(pe, dict) and str(pe.get("rationale") or "").strip():
                out["prompt_summary"] = str(pe["rationale"]).strip()
        if "task_summary" not in out:
            ae = payload.get("task_alignment_eval")
            if isinstance(ae, dict) and str(ae.get("rationale") or "").strip():
                out["task_summary"] = str(ae["rationale"]).strip()
    return out


def process_turn_pipeline(
    store: TelemetryStore,
    turn_input: TurnInput,
    anchor_backend: str | None = None,
) -> DriftMetrics:
    """Core deterministic 34D extraction -> Ledoit-Wolf fusion -> Merkle commit."""
    project_id = turn_input.project_id.strip() or "default-project"
    chat_id = turn_input.chat_id.strip() or "default-chat"
    ts = turn_input.timestamp or utc_now_iso()

    prior_turns = store.get_chat_turns(project_id, chat_id)
    next_idx = int(turn_input.turn_index) if turn_input.turn_index is not None else (
        (int(prior_turns[-1]["turn_index"]) + 1) if prior_turns else 1
    )

    clean_input_prompt = strip_prompt_wrappers(turn_input.task_prompt)
    prior_prompts = [strip_prompt_wrappers(str(t["task_prompt"])) for t in prior_turns if t.get("task_prompt")]
    eff_prompt = resolve_effective_prompt(clean_input_prompt, prior_prompts)
    prev_substantive = find_prev_substantive_prompt(prior_prompts)
    task_profile = classify_task_profile(eff_prompt, turn_input.thought_text)
    user_task_shifted = detect_user_task_shift(eff_prompt, prev_substantive)
    task_context = {"task_profile": task_profile, "user_task_shifted": user_task_shifted}

    prior_batches = [
        [ToolEvent(**ev_dict) for ev_dict in t.get("tool_events", [])]
        for t in prior_turns
    ]
    prior_sigs = _ACT_EXTRACTOR.collect_prior_signatures(prior_batches)

    z_ling, persona_dims = _LING_EXTRACTOR.extract(
        thought_text=turn_input.thought_text,
        task_prompt=eff_prompt,
    )
    z_act = _ACT_EXTRACTOR.extract(
        tool_events=turn_input.tool_events,
        prior_signatures=prior_sigs,
    )

    anchor_scorer = _get_anchor_scorer(backend=anchor_backend)
    anchor_score, anchor_used = anchor_scorer.score(turn_input.thought_text)

    accepted_ling, accepted_act = store.get_accepted_baseline_vectors(project_id)
    baseline = _SCORER.fit_baseline(accepted_ling, accepted_act)
    store.save_baseline_summary(
        project_id=project_id,
        n_samples=baseline["n_samples"],
        mu_ling=baseline["mu_ling"].tolist(),
        mu_act=baseline["mu_act"].tolist(),
    )

    prev_ema = float(prior_turns[-1]["ema_drift_score"]) if prior_turns else None
    prev_p_ema = float(prior_turns[-1].get("prompt_ema_score", 0.0)) if prior_turns else None
    prev_a_ema = float(prior_turns[-1].get("align_ema_score", 0.0)) if prior_turns else None
    sig_weights = store.get_signal_weights(project_id)
    scored = _SCORER.score_turn(
        z_ling=z_ling,
        z_act=z_act,
        baseline=baseline,
        anchor_drift_score=anchor_score,
        prev_ema=prev_ema,
        signal_weights=sig_weights,
        task_context=task_context,
    )

    # Engine 2 (16D User Prompt Drift) + Engine 3 (14D Prompt-vs-Task-Performed Alignment)
    z_prompt, prompt_meta = _PROMPT_EXTRACTOR.extract(
        task_prompt=clean_input_prompt,
        prior_prompts=prior_prompts,
        anchor_scorer=anchor_scorer,
    )
    accepted_prompt_vecs = store.get_accepted_stream_vectors(project_id, "prompt")
    prompt_base = _PROMPT_SCORER.fit_baseline(accepted_prompt_vecs)
    store.save_stream_baseline_summary(project_id, "prompt", prompt_base["n_samples"], prompt_base["mu"].tolist())
    p_scored = _PROMPT_SCORER.score_turn(
        z_prompt=z_prompt,
        prompt_meta=prompt_meta,
        baseline=prompt_base,
        prev_ema=prev_p_ema,
        signal_weights=sig_weights,
    )

    deliverable_eff = (turn_input.deliverable_text or "").strip() or (turn_input.thought_text or "").strip()
    z_align, align_meta = _ALIGN_EXTRACTOR.extract(
        effective_prompt=eff_prompt,
        raw_prompt=clean_input_prompt,
        tool_events=turn_input.tool_events,
        deliverable_text=deliverable_eff,
        prior_tool_batches=prior_batches,
        anchor_scorer=anchor_scorer,
    )
    accepted_align_vecs = store.get_accepted_stream_vectors(project_id, "alignment")
    align_base = _ALIGN_SCORER.fit_baseline(accepted_align_vecs)
    store.save_stream_baseline_summary(project_id, "alignment", align_base["n_samples"], align_base["mu"].tolist())
    a_scored = _ALIGN_SCORER.score_turn(
        z_align=z_align,
        align_meta=align_meta,
        baseline=align_base,
        prev_ema=prev_a_ema,
        signal_weights=sig_weights,
    )

    clause_load_val = float(z_prompt[5]) if len(z_prompt) > 5 else 0.0
    llm_raw = maybe_auto_run_llm_judge(
        s_prompt_stat=p_scored["prompt_stat_score"],
        s_align_stat=a_scored["align_stat_score"],
        clause_load=clause_load_val,
        origin_prompt=str(prompt_meta.get("origin_prompt") or clean_input_prompt),
        prev_effective_prompt=str(prompt_meta.get("prev_substantive_prompt") or ""),
        current_prompt=clean_input_prompt,
        tool_events=[ev.model_dump() for ev in turn_input.tool_events],
        deliverable_text=deliverable_eff,
    )
    if llm_raw:
        lscores = llm_raw["scores"]
        p_fusion = fuse_statistical_and_llm_scores(
            s_stat=p_scored["prompt_stat_score"],
            n_baseline=prompt_base["n_samples"],
            s_llm=lscores["s_prompt_llm"],
            n_requirements=max(3, lscores["n_requirements"]),
            judge_confidence=lscores["judge_confidence"],
            cold_start_threshold=_PROMPT_SCORER.cold_start_threshold,
        )
        a_fusion = fuse_statistical_and_llm_scores(
            s_stat=a_scored["align_stat_score"],
            n_baseline=align_base["n_samples"],
            s_llm=lscores["s_align_llm"],
            n_requirements=lscores["n_requirements"],
            judge_confidence=lscores["judge_confidence"],
            cold_start_threshold=_ALIGN_SCORER.cold_start_threshold,
            extra_pass_var=0.05 * lscores["var_req"],
        )
    else:
        p_fusion = fuse_statistical_and_llm_scores(
            s_stat=p_scored["prompt_stat_score"],
            n_baseline=prompt_base["n_samples"],
            cold_start_threshold=_PROMPT_SCORER.cold_start_threshold,
        )
        a_fusion = fuse_statistical_and_llm_scores(
            s_stat=a_scored["align_stat_score"],
            n_baseline=align_base["n_samples"],
            cold_start_threshold=_ALIGN_SCORER.cold_start_threshold,
        )
    p_final_score = float(p_fusion["fused_score"])
    a_final_score = float(a_fusion["fused_score"])
    p_scored["math_breakdown"]["llm_fusion"] = p_fusion
    a_scored["math_breakdown"]["llm_fusion"] = a_fusion
    p_final_ema = p_final_score if prev_p_ema is None else round(_PROMPT_SCORER.ema_alpha * p_final_score + (1.0 - _PROMPT_SCORER.ema_alpha) * prev_p_ema, 4)
    a_final_ema = a_final_score if prev_a_ema is None else round(_ALIGN_SCORER.ema_alpha * a_final_score + (1.0 - _ALIGN_SCORER.ema_alpha) * prev_a_ema, 4)

    prior_trajs = store.get_prior_chat_trajectories(project_id, exclude_chat_id=chat_id)
    curr_traj_rows = [t["z_ling"] + t["z_act"] for t in prior_turns] + [z_ling.tolist() + z_act.tolist()]
    curr_mat = np.asarray(curr_traj_rows, dtype=np.float64)
    cross_cka: float | None = None
    if prior_trajs:
        cka_vals = [
            _SCORER.compute_linear_cka(curr_mat, np.asarray(ref_rows, dtype=np.float64))
            for ref_rows in prior_trajs.values()
            if ref_rows
        ]
        if cka_vals:
            cross_cka = round(float(np.mean(cka_vals)), 4)

    accepted_for_baseline = (
        (scored["unified_drift_score"] < 0.48)
        and (scored["cross_modal_discordance"] < 0.38)
    )

    top_dicts = [s.model_dump() for s in scored["top_contributing_signals"]]
    all_dicts = [s.model_dump() for s in scored["all_signal_attributions"]]
    row_payload: dict[str, Any] = {
        "project_id": project_id,
        "chat_id": chat_id,
        "turn_index": next_idx,
        "auto_turn_index": turn_input.turn_index is None,
        "timestamp": ts,
        "task_prompt": clean_input_prompt,
        "thought_text": turn_input.thought_text,
        "deliverable_text": deliverable_eff,
        "tool_events": [
            ev.model_dump()
            for ev in turn_input.tool_events
            if not _ACT_EXTRACTOR.is_ignored_event(ev)
        ],
        "z_ling": z_ling.tolist(),
        "z_act": z_act.tolist(),
        "z_prompt": z_prompt.tolist(),
        "z_align": z_align.tolist(),
        "persona_dims": persona_dims,
        "unified_drift_score": scored["unified_drift_score"],
        "ema_drift_score": scored["ema_drift_score"],
        "linguistic_drift": scored["linguistic_drift"],
        "structural_action_drift": scored["structural_action_drift"],
        "cross_modal_discordance": scored["cross_modal_discordance"],
        "anchor_drift_score": round(anchor_score, 4),
        "cross_chat_cka": cross_cka,
        "top_signals": top_dicts,
        "all_signals": all_dicts,
        "math_breakdown": scored["math_breakdown"],
        "corrective_guidance": "",
        "accepted_for_baseline": accepted_for_baseline,
        "feedback_label": None,
        "prompt_stat_score": p_scored["prompt_stat_score"],
        "prompt_drift_score": p_final_score,
        "prompt_ema_score": p_final_ema,
        "prompt_shift_type": p_scored["prompt_shift_type"],
        "align_stat_score": a_scored["align_stat_score"],
        "align_drift_score": a_final_score,
        "align_ema_score": a_final_ema,
        "prompt_math": p_scored["math_breakdown"],
        "align_math": a_scored["math_breakdown"],
        "llm_eval": llm_raw or {},
        "merkle_version": 3,
    }
    merkle_hash = store.insert_turn(row_payload)
    committed_idx = int(row_payload["turn_index"])

    guidance = _build_corrective_guidance(
        unified_drift=scored["unified_drift_score"],
        s_ling=scored["linguistic_drift"],
        s_act=scored["structural_action_drift"],
        discordance=scored["cross_modal_discordance"],
        changepoint_detected=False,
        turn_index=committed_idx,
        top_signals=scored["top_contributing_signals"],
    )
    with store._connect() as conn:
        conn.execute(
            "UPDATE turns SET corrective_guidance = ? WHERE project_id = ? AND chat_id = ? AND turn_index = ?",
            (guidance, project_id, chat_id, committed_idx),
        )

    ui_narr = _extract_ui_narratives(llm_raw)
    conv_ctx = extract_conversation_context(
        task_prompt=clean_input_prompt,
        thought_text=turn_input.thought_text,
        initial_goal=prior_prompts[0] if prior_prompts else clean_input_prompt,
        tool_events=turn_input.tool_events,
        deliverable_text=turn_input.deliverable_text or "",
    )
    plain_summary = build_plain_summary(
        unified_drift=scored["unified_drift_score"],
        s_ling=scored["linguistic_drift"],
        s_act=scored["structural_action_drift"],
        discordance=scored["cross_modal_discordance"],
        changepoint_detected=False,
        turn_index=committed_idx,
        top_signals=scored["top_contributing_signals"],
        task_assessment=scored["task_assessment"],
        conversation_context=conv_ctx,
        ui_narratives=ui_narr,
    )
    eff_tool_count = sum(
        1 for ev in (turn_input.tool_events or []) if not _ACT_EXTRACTOR.is_ignored_event(ev)
    )
    drilldown_34d = build_34d_drilldown(
        scored["all_signal_attributions"],
        d2_ling=scored["d2_ling"],
        d2_act=scored["d2_act"],
        effective_tool_count=eff_tool_count,
    )
    merkle_valid = store.verify_merkle_chain(project_id, chat_id)

    p_drilldown = build_stream_drilldown(
        p_scored["all_signal_attributions"],
        d2_total=p_scored["d2_prompt"],
        groups_spec=PROMPT_SIGNAL_GROUPS,
        catalog=PROMPT_SIGNAL_EXPLANATIONS,
    )
    a_drilldown = build_stream_drilldown(
        a_scored["all_signal_attributions"],
        d2_total=a_scored["d2_align"],
        groups_spec=ALIGNMENT_SIGNAL_GROUPS,
        catalog=ALIGNMENT_SIGNAL_EXPLANATIONS,
    )
    p_plain = build_prompt_plain_summary(
        prompt_score=p_final_score,
        shift_type=p_scored["prompt_shift_type"],
        turn_index=committed_idx,
        top_signals=p_scored["top_signals"],
        changepoint_detected=False,
        llm_fusion=p_fusion,
        conversation_context=conv_ctx,
        ui_narratives=ui_narr,
    )
    a_plain = build_alignment_plain_summary(
        align_score=a_final_score,
        turn_index=committed_idx,
        top_signals=a_scored["top_signals"],
        changepoint_detected=False,
        readonly_violation=bool(a_scored["math_breakdown"].get("readonly_violation", False)),
        llm_fusion=a_fusion,
        conversation_context=conv_ctx,
        ui_narratives=ui_narr,
    )

    return DriftMetrics(
        project_id=project_id,
        chat_id=chat_id,
        turn_index=committed_idx,
        unified_drift_score=scored["unified_drift_score"],
        ema_drift_score=scored["ema_drift_score"],
        linguistic_drift=scored["linguistic_drift"],
        structural_action_drift=scored["structural_action_drift"],
        cross_modal_discordance=scored["cross_modal_discordance"],
        anchor_drift_score=round(anchor_score, 4),
        anchor_backend=anchor_used,
        baseline_sample_count=baseline["n_samples"],
        cold_start_active=baseline["cold_start_active"],
        cross_chat_cka=cross_cka,
        top_contributing_signals=scored["top_contributing_signals"],
        all_signal_attributions=scored["all_signal_attributions"],
        persona_dna_dimensions=persona_dims,
        accepted_for_baseline=accepted_for_baseline,
        merkle_hash=merkle_hash,
        merkle_valid=merkle_valid,
        corrective_guidance=guidance,
        plain_summary=plain_summary,
        math_breakdown=scored["math_breakdown"],
        drilldown_34d=drilldown_34d,
        task_assessment=scored["task_assessment"],
        prompt_drift_score=p_final_score,
        prompt_ema_score=p_final_ema,
        prompt_shift_type=p_scored["prompt_shift_type"],
        alignment_drift_score=a_final_score,
        alignment_ema_score=a_final_ema,
        llm_eval_active=bool(llm_raw),
        prompt_drift={
            "score": p_final_score,
            "stat_score": p_scored["prompt_stat_score"],
            "ema_score": p_final_ema,
            "shift_type": p_scored["prompt_shift_type"],
            "plain_summary": p_plain,
            "math_breakdown": p_scored["math_breakdown"],
            "drilldown_16d": p_drilldown,
        },
        alignment_drift={
            "score": a_final_score,
            "stat_score": a_scored["align_stat_score"],
            "ema_score": a_final_ema,
            "plain_summary": a_plain,
            "math_breakdown": a_scored["math_breakdown"],
            "drilldown_14d": a_drilldown,
            "llm_eval": llm_raw or {},
        },
    )


def flush_pending_hook_events(
    store: TelemetryStore,
    project_id: str | None = None,
    chat_id: str | None = None,
) -> int:
    """Flush staged `raw_hook_events` into full 34D Merkle-chained turns."""
    events = store.pop_raw_hook_events(project_id=project_id, chat_id=chat_id)
    if not events:
        return 0

    batches: list[list[dict[str, Any]]] = []
    current_batch: list[dict[str, Any]] = []
    for ev in events:
        is_stop = ev["hook_event"] == "Stop"
        if is_stop:
            if current_batch and (ev["project_id"], ev["chat_id"]) == (
                current_batch[-1]["project_id"],
                current_batch[-1]["chat_id"],
            ):
                # Stop marks completion of the active tool batch for this session
                current_batch.append(ev)
                batches.append(current_batch)
                current_batch = []
            else:
                if current_batch:
                    batches.append(current_batch)
                    current_batch = []
                # Standalone Stop: only record if it carries an error or a new pure-text thought
                has_err = bool(ev.get("error")) or ev.get("tool_status") == "error"
                stop_thought = str(ev.get("thought") or "").strip()
                if has_err or stop_thought:
                    batches.append([ev])
            continue

        if not current_batch:
            current_batch.append(ev)
        else:
            prev = current_batch[-1]
            same_session = (ev["project_id"], ev["chat_id"]) == (prev["project_id"], prev["chat_id"])
            same_thought = (ev.get("thought") or "") == (prev.get("thought") or "")
            same_prompt = (ev.get("task_prompt") or "") == (prev.get("task_prompt") or "")
            if same_session and same_thought and same_prompt:
                current_batch.append(ev)
            else:
                batches.append(current_batch)
                current_batch = [ev]
    if current_batch:
        batches.append(current_batch)

    flushed = 0
    for batch in batches:
        head = batch[0]
        proj = str(head["project_id"])
        cid = str(head["chat_id"])
        batch_title = next(
            (str(item.get("chat_title") or "").strip() for item in batch if str(item.get("chat_title") or "").strip()),
            "",
        )
        if batch_title and not is_raw_chat_id_like(batch_title):
            store.upsert_chat_metadata(proj, cid, chat_name=batch_title, name_source="host")

        # Combine distinct non-empty thoughts in batch (e.g. initial tool reasoning + final Stop conclusion)
        distinct_thoughts: list[str] = []
        for item in batch:
            th = str(item.get("thought") or "").strip()
            if th and th not in distinct_thoughts:
                distinct_thoughts.append(th)
        combined_thought = "\n\n".join(distinct_thoughts)[:4000]

        # Skip standalone Stop duplicates whose thought was already committed on the previous mid-turn flush
        if len(batch) == 1 and batch[0]["hook_event"] == "Stop" and not batch[0].get("error"):
            existing_turns = store.get_chat_turns(proj, cid)
            if existing_turns:
                last_th = str(existing_turns[-1].get("thought_text") or "").strip()
                if not combined_thought or combined_thought == last_th or combined_thought in last_th:
                    continue

        batch_prompt = ""
        for item in batch:
            pr = strip_prompt_wrappers(str(item.get("task_prompt") or ""))
            if pr:
                batch_prompt = pr
                break
        if not batch_prompt:
            latest_ing = store.get_latest_prompt_ingest(proj, cid)
            if latest_ing and latest_ing.get("task_prompt"):
                batch_prompt = strip_prompt_wrappers(str(latest_ing["task_prompt"]))

        distinct_deliv: list[str] = []
        for item in batch:
            dv = str(item.get("deliverable_text") or "").strip()
            if dv and dv not in distinct_deliv:
                distinct_deliv.append(dv)
        combined_deliverable = "\n\n".join(distinct_deliv)[:4000]

        tool_events: list[ToolEvent] = []
        for item in batch:
            is_clean_stop = (
                item.get("hook_event") == "Stop"
                and item.get("tool_status") == "stopped"
                and not item.get("error")
            )
            if is_clean_stop:
                continue
            cand = ToolEvent(
                tool_name=str(item.get("tool_name") or "unknown"),
                args_summary=str(item.get("tool_args_summary") or ""),
                status="error" if item.get("tool_status") == "error" else (
                    "stopped" if item.get("tool_status") == "stopped" else "success"
                ),
                error=item.get("error"),
            )
            if not _ACT_EXTRACTOR.is_ignored_event(cand):
                tool_events.append(cand)

        turn_in = TurnInput(
            project_id=proj,
            chat_id=cid,
            task_prompt=batch_prompt,
            thought_text=combined_thought,
            deliverable_text=combined_deliverable,
            tool_events=tool_events,
            timestamp=str(batch[-1].get("timestamp") or utc_now_iso()),
        )
        process_turn_pipeline(store, turn_in)
        flushed += 1
    return flushed


def run_session_changepoint_analysis(
    store: TelemetryStore,
    project_id: str,
    chat_id: str,
    model: str = "rbf",
    penalty: float | None = None,
    flush_hooks: bool = True,
    drift_kind: str = "thought",
) -> SessionChangePointReport:
    """Run offline PELT segmentation over `Z_{1:T}` (`34D`, `16D` prompt, or `14D` alignment)."""
    if flush_hooks:
        flush_pending_hook_events(store, project_id=project_id, chat_id=chat_id)
    turns = store.get_chat_turns(project_id, chat_id)
    merkle_valid = store.verify_merkle_chain(project_id, chat_id)
    norm_kind = (drift_kind or "thought").strip().lower()
    if norm_kind not in ("thought", "prompt", "prompt_vs_task"):
        norm_kind = "thought"

    if norm_kind == "prompt":
        valid_turns = [t for t in turns if len(t.get("z_prompt") or []) == len(PROMPT_FEATURE_NAMES)]
        z_rows = [t["z_prompt"] for t in valid_turns]
        drift_seq = [float(t.get("prompt_drift_score", 0.0)) for t in valid_turns]
        stream_features = list(PROMPT_FEATURE_NAMES)
    elif norm_kind == "prompt_vs_task":
        valid_turns = [t for t in turns if len(t.get("z_align") or []) == len(ALIGNMENT_FEATURE_NAMES)]
        z_rows = [t["z_align"] for t in valid_turns]
        drift_seq = [float(t.get("align_drift_score", 0.0)) for t in valid_turns]
        stream_features = list(ALIGNMENT_FEATURE_NAMES)
    else:
        valid_turns = turns
        z_rows = [t["z_ling"] + t["z_act"] for t in valid_turns]
        drift_seq = [float(t["unified_drift_score"]) for t in valid_turns]
        stream_features = list(ALL_FEATURE_NAMES)

    if not valid_turns:
        return SessionChangePointReport(
            project_id=project_id,
            chat_id=chat_id,
            drift_kind=norm_kind,
            total_turns=0,
            model=model,
            penalty=0.0,
            merkle_valid=merkle_valid,
        )

    z_mat = np.asarray(z_rows, dtype=np.float64)
    segmenter = OfflinePELTSegmenter(model=model, min_size=2, jump=1)
    seg_res = segmenter.segment(
        z_mat,
        drift_seq,
        penalty=penalty,
        turn_indices=[int(t["turn_index"]) for t in valid_turns],
        feature_names=stream_features,
    )

    cp_models = seg_res["change_points"]
    # Always sync PELT changepoints (even when empty) so resolved/stale PELT breaks are cleared
    store.save_changepoints(
        project_id=project_id,
        chat_id=chat_id,
        source=f"pelt_{model}",
        drift_kind=norm_kind,
        segments=[cp.model_dump() for cp in cp_models],
    )

    prior_trajs = store.get_prior_chat_trajectories(project_id, exclude_chat_id=chat_id)
    cross_cka: float | None = None
    if norm_kind == "thought" and prior_trajs:
        cka_vals = [
            _SCORER.compute_linear_cka(z_mat, np.asarray(ref, dtype=np.float64))
            for ref in prior_trajs.values()
            if ref
        ]
        if cka_vals:
            cross_cka = round(float(np.mean(cka_vals)), 4)

    return SessionChangePointReport(
        project_id=project_id,
        chat_id=chat_id,
        drift_kind=norm_kind,
        total_turns=len(valid_turns),
        model=seg_res["model"],
        penalty=seg_res["penalty"],
        merkle_valid=merkle_valid,
        change_points=cp_models,
        regimes=seg_res["regimes"],
        cross_chat_cka=cross_cka,
        recommended_rewind_turn=seg_res["recommended_rewind_turn"],
    )


def _enrich_turn_for_ui(
    turn: dict[str, Any],
    baseline: dict[str, Any],
    sig_weights: dict[str, float],
    recommended_rewind_turn: int | None,
    prior_prompts: list[str] | None = None,
    prev_ema: float | None = None,
    include_all_signals: bool = False,
    prompt_baseline: dict[str, Any] | None = None,
    align_baseline: dict[str, Any] | None = None,
    prev_prompt_ema: float | None = None,
    prev_align_ema: float | None = None,
    anchor_scorer: Any | None = None,
    cp_taus: set[int] | None = None,
    prompt_cp_taus: set[int] | None = None,
    align_cp_taus: set[int] | None = None,
) -> dict[str, Any]:
    """Ensure every turn (including legacy v2 DB rows) has 3-lens assessments, whitened_z, and plain_summary."""
    z_ling = np.asarray(turn["z_ling"], dtype=np.float64)
    z_act = np.asarray(turn["z_act"], dtype=np.float64)

    all_sigs = turn.get("all_signals") or []
    math_bd = dict(turn.get("math_breakdown") or {})
    has_custom_weights = any(abs(float(w) - 1.0) > 1e-6 for w in sig_weights.values())
    fb_label = str(turn.get("feedback_label") or "").strip().lower()
    rescored_ema: float | None = None

    clean_curr_prompt = strip_prompt_wrappers(str(turn.get("task_prompt") or ""))
    eff_prompt = resolve_effective_prompt(clean_curr_prompt, prior_prompts)
    prev_substantive = find_prev_substantive_prompt(prior_prompts)

    if (
        not all_sigs
        or not math_bd
        or not math_bd.get("task_assessment")
        or "calc_boost" in math_bd
        or has_custom_weights
        or fb_label in ("new_baseline", "fp", "tp", "accept", "reject")
    ):
        task_profile = classify_task_profile(eff_prompt, str(turn.get("thought_text") or ""))
        user_task_shifted = detect_user_task_shift(eff_prompt, prev_substantive)
        rescored = _SCORER.score_turn(
            z_ling=z_ling,
            z_act=z_act,
            baseline=baseline,
            anchor_drift_score=float(turn.get("anchor_drift_score", 0.0)),
            prev_ema=prev_ema,
            signal_weights=sig_weights,
            task_context={"task_profile": task_profile, "user_task_shifted": user_task_shifted},
        )
        all_sigs = [s.model_dump() for s in rescored["all_signal_attributions"]]
        math_bd = dict(rescored["math_breakdown"])
        rescored_ema = float(rescored["ema_drift_score"])

    # Compact ordered 34D whitened Z map by feature name (kept light to stay well under 1 MiB MCP limit)
    by_name = {s["feature_name"]: s for s in all_sigs if isinstance(s, dict) and "feature_name" in s}
    whitened_z = [round(float(by_name[f]["z_score"]), 3) if f in by_name else 0.0 for f in ALL_FEATURE_NAMES]
    expected_flags = [bool(by_name[f].get("task_expected", False)) if f in by_name else False for f in ALL_FEATURE_NAMES]
    task_assessment = dict(math_bd.get("task_assessment") or {})
    eff_drift = float(math_bd.get("task_adjusted_drift_score", turn.get("unified_drift_score", 0.0)))
    eff_s_ling = float(math_bd.get("s_ling", turn.get("linguistic_drift", 0.0)))
    eff_s_act = float(math_bd.get("s_act", turn.get("structural_action_drift", 0.0)))
    eff_disc = float(math_bd.get("delta_disc", turn.get("cross_modal_discordance", 0.0)))
    t_idx_int = int(turn.get("turn_index", 1))
    is_suppressed = fb_label in ("new_baseline", "fp", "accept")
    t_cp_hit = (not is_suppressed) and bool(cp_taus and t_idx_int in cp_taus)
    raw_events = [
        ev for ev in (turn.get("tool_events") or [])
        if isinstance(ev, dict) and not _ACT_EXTRACTOR.is_ignored_event(ToolEvent(**dict(ev)))
    ]
    parsed_ev_objs = [ToolEvent(**dict(ev)) for ev in raw_events]
    raw_prompt = strip_prompt_wrappers(str(turn.get("task_prompt") or ""))
    raw_thought = str(turn.get("thought_text") or "")
    raw_deliv = str(turn.get("deliverable_text") or "").strip() or raw_thought
    initial_goal_text = strip_prompt_wrappers(str(prior_prompts[0])) if prior_prompts else raw_prompt
    ui_narr = _extract_ui_narratives(turn.get("llm_eval") if isinstance(turn.get("llm_eval"), dict) else None)
    conv_ctx = extract_conversation_context(
        task_prompt=raw_prompt,
        thought_text=raw_thought,
        initial_goal=initial_goal_text,
        tool_events=raw_events,
        deliverable_text=raw_deliv,
    )
    plain_summary = build_plain_summary(
        unified_drift=eff_drift,
        s_ling=eff_s_ling,
        s_act=eff_s_act,
        discordance=eff_disc,
        changepoint_detected=t_cp_hit,
        turn_index=int(turn.get("turn_index", 1)),
        top_signals=all_sigs[:3] if all_sigs else (turn.get("top_signals") or []),
        recommended_rewind_turn=recommended_rewind_turn,
        task_assessment=task_assessment,
        conversation_context=conv_ctx,
        ui_narratives=ui_narr,
    )
    if fb_label == "new_baseline" and plain_summary.get("status") != "on_track":
        plain_summary["status"] = "on_track"
        plain_summary["headline"] = "On Track (Adopted Baseline)"
        plain_summary["verdict_sentence"] = (
            f"At Turn {int(turn.get('turn_index', 1))}, this direction was confirmed as your project's new normal baseline."
        )

    fail_count = sum(
        1 for ev in raw_events if str(ev.get("status", "")).lower() in ("error", "fail", "failed", "nonzero")
    )
    tool_outcome_summary = summarize_tool_outcomes(raw_events)
    compact_tools = [
        {
            "tool_name": str(ev.get("tool_name") or ""),
            "status": str(ev.get("status") or "success"),
            "args_summary": str(ev.get("args_summary") or "")[:90],
        }
        for ev in raw_events[:6]
    ]

    # Tri-Modal Enrichment: User Prompt (16D) + Prompt-vs-Task (14D) + LLM Judge Fusion
    p_base = prompt_baseline or _PROMPT_SCORER.fit_baseline([])
    a_base = align_baseline or _ALIGN_SCORER.fit_baseline([])
    raw_zp = turn.get("z_prompt") or []
    raw_za = turn.get("z_align") or []
    if len(raw_zp) == len(PROMPT_FEATURE_NAMES) and len(raw_za) == len(ALIGNMENT_FEATURE_NAMES):
        z_prompt_arr = np.asarray(raw_zp, dtype=np.float64)
        z_align_arr = np.asarray(raw_za, dtype=np.float64)
        _, prompt_meta = _PROMPT_EXTRACTOR.extract(raw_prompt, prior_prompts, anchor_scorer=anchor_scorer)
        _, align_meta = _ALIGN_EXTRACTOR.extract(eff_prompt, raw_prompt, parsed_ev_objs, raw_deliv, anchor_scorer=anchor_scorer)
    else:
        z_prompt_arr, prompt_meta = _PROMPT_EXTRACTOR.extract(raw_prompt, prior_prompts, anchor_scorer=anchor_scorer)
        z_align_arr, align_meta = _ALIGN_EXTRACTOR.extract(eff_prompt, raw_prompt, parsed_ev_objs, raw_deliv, anchor_scorer=anchor_scorer)

    p_rescored = _PROMPT_SCORER.score_turn(
        z_prompt=z_prompt_arr,
        prompt_meta=prompt_meta,
        baseline=p_base,
        prev_ema=prev_prompt_ema,
        signal_weights=sig_weights,
    )
    a_rescored = _ALIGN_SCORER.score_turn(
        z_align=z_align_arr,
        align_meta=align_meta,
        baseline=a_base,
        prev_ema=prev_align_ema,
        signal_weights=sig_weights,
    )
    stored_llm = turn.get("llm_eval") if isinstance(turn.get("llm_eval"), dict) else {}
    if stored_llm and stored_llm.get("scores"):
        lscores = stored_llm["scores"]
        eff_conf = float(lscores.get("verified_confidence", lscores.get("judge_confidence", 0.85)))
        p_fusion = fuse_statistical_and_llm_scores(
            s_stat=p_rescored["prompt_stat_score"],
            n_baseline=p_base["n_samples"],
            s_llm=float(lscores.get("s_prompt_llm", 0.0)),
            n_requirements=max(3, int(lscores.get("n_requirements", 3))),
            judge_confidence=eff_conf,
            cold_start_threshold=_PROMPT_SCORER.cold_start_threshold,
        )
        a_fusion = fuse_statistical_and_llm_scores(
            s_stat=a_rescored["align_stat_score"],
            n_baseline=a_base["n_samples"],
            s_llm=float(lscores.get("s_align_llm", 0.0)),
            n_requirements=int(lscores.get("n_requirements", 0)),
            judge_confidence=eff_conf,
            cold_start_threshold=_ALIGN_SCORER.cold_start_threshold,
            extra_pass_var=0.05 * float(lscores.get("var_req", 0.0)),
        )
    else:
        p_fusion = fuse_statistical_and_llm_scores(
            s_stat=p_rescored["prompt_stat_score"],
            n_baseline=p_base["n_samples"],
            cold_start_threshold=_PROMPT_SCORER.cold_start_threshold,
        )
        a_fusion = fuse_statistical_and_llm_scores(
            s_stat=a_rescored["align_stat_score"],
            n_baseline=a_base["n_samples"],
            cold_start_threshold=_ALIGN_SCORER.cold_start_threshold,
        )

    p_eff_score = float(p_fusion["fused_score"])
    a_eff_score = float(a_fusion["fused_score"])
    p_eff_ema = p_eff_score if prev_prompt_ema is None else round(_PROMPT_SCORER.ema_alpha * p_eff_score + (1.0 - _PROMPT_SCORER.ema_alpha) * float(prev_prompt_ema), 4)
    a_eff_ema = a_eff_score if prev_align_ema is None else round(_ALIGN_SCORER.ema_alpha * a_eff_score + (1.0 - _ALIGN_SCORER.ema_alpha) * float(prev_align_ema), 4)
    p_rescored["math_breakdown"]["llm_fusion"] = p_fusion
    a_rescored["math_breakdown"]["llm_fusion"] = a_fusion

    p_sigs = [s.model_dump() for s in p_rescored["all_signal_attributions"]]
    a_sigs = [s.model_dump() for s in a_rescored["all_signal_attributions"]]
    p_by_name = {s["feature_name"]: s for s in p_sigs}
    a_by_name = {s["feature_name"]: s for s in a_sigs}
    p_whitened_z = [round(float(p_by_name[f]["z_score"]), 3) if f in p_by_name else 0.0 for f in PROMPT_FEATURE_NAMES]
    a_whitened_z = [round(float(a_by_name[f]["z_score"]), 3) if f in a_by_name else 0.0 for f in ALIGNMENT_FEATURE_NAMES]
    p_raw_values = [round(float(p_by_name[f]["raw_value"]), 3) if f in p_by_name else 0.0 for f in PROMPT_FEATURE_NAMES]
    a_raw_values = [round(float(a_by_name[f]["raw_value"]), 3) if f in a_by_name else 0.0 for f in ALIGNMENT_FEATURE_NAMES]
    p_expected_flags = [bool(p_by_name[f].get("task_expected", False)) if f in p_by_name else False for f in PROMPT_FEATURE_NAMES]
    p_cp_hit = (not is_suppressed) and bool(prompt_cp_taus and t_idx_int in prompt_cp_taus)
    a_cp_hit = (not is_suppressed) and bool(align_cp_taus and t_idx_int in align_cp_taus)
    p_plain = build_prompt_plain_summary(
        prompt_score=p_eff_score,
        shift_type=p_rescored["prompt_shift_type"],
        turn_index=t_idx_int,
        top_signals=p_sigs[:3],
        changepoint_detected=p_cp_hit,
        llm_fusion=p_fusion,
        conversation_context=conv_ctx,
        ui_narratives=ui_narr,
    )
    a_plain = build_alignment_plain_summary(
        align_score=a_eff_score,
        turn_index=t_idx_int,
        top_signals=a_sigs[:3],
        changepoint_detected=a_cp_hit,
        readonly_violation=bool(a_rescored["math_breakdown"].get("readonly_violation", False)),
        llm_fusion=a_fusion,
        conversation_context=conv_ctx,
        ui_narratives=ui_narr,
    )

    compact_top_signals = [
        {
            "feature_name": str(s.get("feature_name") or ""),
            "raw_value": round(float(s.get("raw_value", 0.0)), 4),
            "baseline_mean": round(float(s.get("baseline_mean", 0.0)), 4),
            "z_score": round(float(s.get("z_score", 0.0)), 3),
        }
        for s in (all_sigs[:3] if all_sigs else (turn.get("top_signals") or [])[:3])
        if isinstance(s, dict)
    ]

    compact = dict(turn)
    if ui_narr:
        compact["ui_narratives"] = ui_narr
    for redundant_key in (
        "id",
        "all_signals",
        "all_signals_json",
        "math_breakdown_json",
        "top_signals_json",
        "z_ling_json",
        "z_act_json",
        "z_prompt",
        "z_align",
        "z_prompt_json",
        "z_align_json",
        "prompt_math",
        "prompt_math_json",
        "align_math",
        "align_math_json",
        "llm_eval_json",
        "judge_trace_json",
        "ground_truth_json",
        "deliverable_text",
        "merkle_version",
        "persona_dims_json",
        "tool_events_json",
        "prev_hash",
        "merkle_hash",
        "corrective_guidance",
        "calcification_index",
    ):
        compact.pop(redundant_key, None)
    stored_gt = turn.get("ground_truth") if isinstance(turn.get("ground_truth"), dict) else {}
    stored_jt = turn.get("judge_trace") if isinstance(turn.get("judge_trace"), dict) else {}
    ext_src = str(
        turn.get("extraction_source")
        or ("external_llm_verified" if (stored_llm and stored_llm.get("scores")) else "ground_truth_seed")
    )
    compact["extraction_source"] = ext_src
    compact["ground_truth_agreement"] = round(float(stored_gt.get("ground_truth_agreement", 1.0)), 4)
    compact["discrepancy_count"] = len(stored_gt.get("discrepancies") or []) + len(
        stored_gt.get("citation_discrepancies") or []
    )
    if include_all_signals:
        compact["_all_signals"] = all_sigs
        compact["_prompt_all_signals"] = p_sigs
        compact["_align_all_signals"] = a_sigs
        compact["_judge_trace"] = stored_jt
        compact["_ground_truth"] = stored_gt
    compact.pop("judge_trace", None)
    compact.pop("ground_truth", None)
    compact["top_signals"] = compact_top_signals
    compact["task_prompt"] = raw_prompt[:600]
    compact["thought_text"] = raw_thought[:800]
    compact["prompt_excerpt"] = _clean_excerpt(raw_prompt, max_chars=220)
    compact["thought_excerpt"] = _clean_excerpt(raw_thought, max_chars=240, prefer_end=False)
    compact["conclusion_excerpt"] = _clean_excerpt(raw_thought, max_chars=240, prefer_end=False)
    compact["tool_events"] = compact_tools
    compact["tool_event_count"] = len(raw_events)
    compact["tool_fail_count"] = fail_count
    compact["tool_outcome_summary"] = tool_outcome_summary
    compact["unified_drift_score"] = round(eff_drift, 4)
    if rescored_ema is not None:
        compact["ema_drift_score"] = round(rescored_ema, 4)
    compact["linguistic_drift"] = round(eff_s_ling, 4)
    compact["structural_action_drift"] = round(eff_s_act, 4)
    compact["cross_modal_discordance"] = round(eff_disc, 4)
    turn_means = [round(float(by_name[f]["baseline_mean"]), 4) if f in by_name else 0.0 for f in ALL_FEATURE_NAMES]
    compact["whitened_z"] = whitened_z
    compact["task_expected_flags"] = expected_flags
    compact["_turn_means"] = turn_means
    compact["math_breakdown"] = math_bd
    compact["task_assessment"] = task_assessment
    compact["plain_summary"] = plain_summary
    compact["prompt_drift_score"] = round(p_eff_score, 4)
    compact["prompt_stat_score"] = p_rescored["prompt_stat_score"]
    compact["prompt_ema_score"] = round(p_eff_ema, 4)
    compact["prompt_shift_type"] = p_rescored["prompt_shift_type"]
    compact["align_drift_score"] = round(a_eff_score, 4)
    compact["align_stat_score"] = a_rescored["align_stat_score"]
    compact["align_ema_score"] = round(a_eff_ema, 4)
    compact["llm_eval_active"] = bool(stored_llm and stored_llm.get("scores"))
    compact["prompt_view"] = {
        "score": round(p_eff_score, 4),
        "stat_score": p_rescored["prompt_stat_score"],
        "ema_score": round(p_eff_ema, 4),
        "shift_type": p_rescored["prompt_shift_type"],
        "whitened_z": p_whitened_z,
        "raw_values": p_raw_values,
        "task_expected_flags": p_expected_flags,
        "plain_summary": p_plain,
        "math_breakdown": {
            k: v
            for k, v in p_rescored["math_breakdown"].items()
            if k != "emp_var_diag"
        },
    }
    compact["align_view"] = {
        "score": round(a_eff_score, 4),
        "stat_score": a_rescored["align_stat_score"],
        "ema_score": round(a_eff_ema, 4),
        "readonly_violation": bool(a_rescored["math_breakdown"].get("readonly_violation", False)),
        "whitened_z": a_whitened_z,
        "raw_values": a_raw_values,
        "plain_summary": a_plain,
        "math_breakdown": {
            k: v
            for k, v in a_rescored["math_breakdown"].items()
            if k != "emp_var_diag"
        },
    }
    compact["_prompt_math_full"] = p_rescored["math_breakdown"]
    compact["_align_math_full"] = a_rescored["math_breakdown"]
    return compact


def _merge_stream_changepoints(
    store: TelemetryStore,
    project_id: str,
    chat_id: str,
    cp_report: SessionChangePointReport,
    turn_by_idx: dict[int, dict[str, Any]],
    drift_kind: str,
) -> list[dict[str, Any]]:
    combined: list[dict[str, Any]] = []
    for cp in cp_report.change_points:
        tau = int(cp.turn_tau)
        ct_match = turn_by_idx.get(tau, {})
        fb = str(ct_match.get("feedback_label") or "").strip().lower()
        if fb in ("new_baseline", "fp", "accept"):
            continue
        combined.append({**cp.model_dump(), "source": f"pelt_{cp_report.model}"})
    combined.sort(key=lambda c: float(c.get("severity_score", 0.0)), reverse=True)
    for r_i, cp_item in enumerate(combined, start=1):
        cp_item["rank"] = r_i
    return combined


def backfill_secondary_streams_if_needed(
    store: TelemetryStore,
    project_id: str,
    chat_id: str,
) -> int:
    """Merkle-safe backfill of 16D Prompt Drift and 14D Prompt-vs-Task Alignment for pre-v3 turns."""
    turns = store.get_chat_turns(project_id, chat_id)
    if not turns:
        return 0
    needs_backfill = any(
        len(t.get("z_prompt") or []) != len(PROMPT_FEATURE_NAMES)
        or len(t.get("z_align") or []) != len(ALIGNMENT_FEATURE_NAMES)
        for t in turns
    )
    if not needs_backfill:
        return 0

    sig_weights = store.get_signal_weights(project_id)
    anchor_scorer = _get_anchor_scorer()
    prev_p_ema: float | None = None
    prev_a_ema: float | None = None
    prior_prompts: list[str] = []
    prior_batches: list[list[ToolEvent]] = []
    accepted_p: list[list[float]] = []
    accepted_a: list[list[float]] = []
    updated = 0

    for t in turns:
        t_idx = int(t["turn_index"])
        clean_prompt = strip_prompt_wrappers(str(t.get("task_prompt") or ""))
        thought_text = str(t.get("thought_text") or "")
        deliverable_eff = str(t.get("deliverable_text") or "").strip() or thought_text.strip()
        raw_tools = t.get("tool_events") or []
        tool_events = [
            ev if isinstance(ev, ToolEvent) else ToolEvent(**dict(ev))
            for ev in raw_tools
        ]

        z_prompt, prompt_meta = _PROMPT_EXTRACTOR.extract(
            task_prompt=clean_prompt,
            prior_prompts=prior_prompts,
            anchor_scorer=anchor_scorer,
        )
        p_base = _PROMPT_SCORER.fit_baseline(accepted_p)
        p_scored = _PROMPT_SCORER.score_turn(
            z_prompt=z_prompt,
            prompt_meta=prompt_meta,
            baseline=p_base,
            prev_ema=prev_p_ema,
            signal_weights=sig_weights,
        )
        p_fusion = fuse_statistical_and_llm_scores(
            s_stat=p_scored["prompt_stat_score"],
            n_baseline=p_base["n_samples"],
            cold_start_threshold=_PROMPT_SCORER.cold_start_threshold,
        )
        p_score = float(p_fusion["fused_score"])
        p_scored["math_breakdown"]["llm_fusion"] = p_fusion
        p_ema = p_score if prev_p_ema is None else round(
            _PROMPT_SCORER.ema_alpha * p_score + (1.0 - _PROMPT_SCORER.ema_alpha) * prev_p_ema, 4
        )

        eff_prompt = str(prompt_meta.get("effective_prompt") or clean_prompt)
        z_align, align_meta = _ALIGN_EXTRACTOR.extract(
            effective_prompt=eff_prompt,
            raw_prompt=clean_prompt,
            tool_events=tool_events,
            deliverable_text=deliverable_eff,
            prior_tool_batches=prior_batches,
            anchor_scorer=anchor_scorer,
        )
        a_base = _ALIGN_SCORER.fit_baseline(accepted_a)
        a_scored = _ALIGN_SCORER.score_turn(
            z_align=z_align,
            align_meta=align_meta,
            baseline=a_base,
            prev_ema=prev_a_ema,
            signal_weights=sig_weights,
        )
        a_fusion = fuse_statistical_and_llm_scores(
            s_stat=a_scored["align_stat_score"],
            n_baseline=a_base["n_samples"],
            cold_start_threshold=_ALIGN_SCORER.cold_start_threshold,
        )
        a_score = float(a_fusion["fused_score"])
        a_scored["math_breakdown"]["llm_fusion"] = a_fusion
        a_ema = a_score if prev_a_ema is None else round(
            _ALIGN_SCORER.ema_alpha * a_score + (1.0 - _ALIGN_SCORER.ema_alpha) * prev_a_ema, 4
        )

        has_p = len(t.get("z_prompt") or []) == len(PROMPT_FEATURE_NAMES)
        has_a = len(t.get("z_align") or []) == len(ALIGNMENT_FEATURE_NAMES)
        if not (has_p and has_a):
            store.update_turn_secondary_streams(
                project_id,
                chat_id,
                t_idx,
                z_prompt=z_prompt.tolist(),
                prompt_stat_score=p_scored["prompt_stat_score"],
                prompt_drift_score=p_score,
                prompt_ema_score=p_ema,
                prompt_shift_type=p_scored["prompt_shift_type"],
                prompt_math=p_scored["math_breakdown"],
                z_align=z_align.tolist(),
                align_stat_score=a_scored["align_stat_score"],
                align_drift_score=a_score,
                align_ema_score=a_ema,
                align_math=a_scored["math_breakdown"],
            )
            updated += 1

        if t.get("accepted_for_baseline", True):
            accepted_p.append(z_prompt.tolist())
            accepted_a.append(z_align.tolist())
        prior_prompts.append(clean_prompt)
        prior_batches.append(tool_events)
        prev_p_ema = p_ema
        prev_a_ema = a_ema

    if updated > 0:
        p_final_base = _PROMPT_SCORER.fit_baseline(accepted_p)
        a_final_base = _ALIGN_SCORER.fit_baseline(accepted_a)
        store.save_stream_baseline_summary(project_id, "prompt", p_final_base["n_samples"], p_final_base["mu"].tolist())
        store.save_stream_baseline_summary(project_id, "alignment", a_final_base["n_samples"], a_final_base["mu"].tolist())
    return updated


def _compute_analysis_fingerprint(
    project_id: str,
    chat_id: str,
    turns: list[dict[str, Any]],
) -> str:
    """Stable content fingerprint of a chat's turn history (invariant across vector/Merkle re-scoring)."""
    if not turns:
        raw = f"{project_id}|{chat_id}|empty|v4.0"
        return hashlib.sha256(raw.encode("utf-8", errors="replace")).hexdigest()[:24]
    parts = [f"{project_id}|{chat_id}|{len(turns)}|v4.0"]
    for t in turns:
        t_idx = int(t.get("turn_index") or 0)
        ts = str(t.get("timestamp") or "")
        pr = str(t.get("task_prompt") or "")[:300]
        th = str(t.get("thought_text") or "")[:300]
        n_tools = len(t.get("tool_events") or [])
        parts.append(f"{t_idx}:{ts}:{n_tools}:{len(pr)}:{pr[:80]}:{len(th)}:{th[:80]}")
    return hashlib.sha256("|".join(parts).encode("utf-8", errors="replace")).hexdigest()[:24]


def _resolve_chat_display_info(
    store: TelemetryStore,
    project_id: str,
    chat_id: str,
    turns: list[dict[str, Any]] | None = None,
) -> dict[str, str]:
    """Resolve human-readable project_name, project_root_goal, chat_name, and chat_goal_summary (zero raw IDs)."""
    proj_meta = store.get_project_metadata(project_id)
    chat_meta = store.get_chat_metadata(project_id, chat_id)
    project_name = str(proj_meta.get("project_name") or "").strip() or format_project_display_name(project_id)
    project_root_goal = str(proj_meta.get("project_root_goal") or "").strip()

    first_prompt = ""
    for t in (turns or []):
        p = strip_prompt_wrappers(str(t.get("task_prompt") or ""))
        if p:
            first_prompt = p
            break
    if not first_prompt:
        ing = store.get_latest_prompt_ingest(project_id, chat_id)
        if ing and ing.get("task_prompt"):
            first_prompt = strip_prompt_wrappers(str(ing["task_prompt"]))

    chat_name = str(chat_meta.get("chat_name") or "").strip()
    if not chat_name or is_raw_chat_id_like(chat_name):
        chat_name = derive_contextual_chat_name(first_prompt, project_name)
    chat_initial_goal = str(chat_meta.get("chat_initial_goal") or "").strip() or _clean_excerpt(first_prompt, max_chars=260)
    chat_goal_summary = str(chat_meta.get("chat_goal_summary") or "").strip() or _clean_excerpt(first_prompt, max_chars=220)
    return {
        "project_name": project_name,
        "project_root_goal": project_root_goal,
        "chat_name": chat_name,
        "chat_goal_summary": chat_goal_summary,
        "chat_initial_goal": chat_initial_goal,
    }


def _enrich_catalog_titles(catalog: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Attach concise human-readable `chat_title`, `chat_name`, `chat_goal_summary`, and `project_label` (never raw IDs)."""
    out: list[dict[str, Any]] = []
    for item in catalog:
        row = dict(item)
        pid = str(row.get("project_id") or "")
        proj_lbl = format_project_display_name(pid)
        raw_p = strip_prompt_wrappers(str(row.pop("first_prompt", "") or row.pop("latest_prompt", "") or ""))
        row.pop("latest_prompt", None)
        stored_name = str(row.get("chat_name") or "").strip()
        if stored_name and not is_raw_chat_id_like(stored_name):
            title = stored_name
        else:
            title = derive_contextual_chat_name(raw_p, proj_lbl)
        goal_sum = str(row.get("chat_goal_summary") or "").strip() or _clean_excerpt(raw_p, max_chars=180)
        row["chat_name"] = title
        row["chat_title"] = title
        row["chat_goal_summary"] = goal_sum
        row["project_label"] = proj_lbl
        row["project_name"] = proj_lbl
        out.append(row)
    return out


def build_dashboard_payload(
    store: TelemetryStore,
    project_id: str = "",
    chat_id: str = "",
    workspace_path: str = "",
    selected_turn_index: int | None = None,
) -> dict[str, Any]:
    """Assemble structured data for the `ui://drift-viewer` MCP App side panel."""
    flush_pending_hook_events(store)
    eff_proj, eff_chat = _resolve_ids(store, project_id, chat_id, workspace_path)
    full_catalog = store.list_projects_and_chats()
    catalog = full_catalog[:60]
    if not any(c["project_id"] == eff_proj and c["chat_id"] == eff_chat for c in catalog):
        active_cat = next((c for c in full_catalog if c["project_id"] == eff_proj and c["chat_id"] == eff_chat), None)
        if active_cat:
            catalog = [active_cat] + catalog[:59]
    catalog = _enrich_catalog_titles(catalog)
    turns = store.get_chat_turns(eff_proj, eff_chat)
    display_info = _resolve_chat_display_info(store, eff_proj, eff_chat, turns)

    if not turns:
        return {
            "status": "empty",
            "message": (
                f"No turns recorded yet for \"{display_info['chat_name']}\" ({display_info['project_name']}). "
                "Send tool turns (auto-captured via hooks) or call log_thought_turn."
            ),
            "project_id": eff_proj,
            "chat_id": eff_chat,
            "project_name": display_info["project_name"],
            "project_root_goal": display_info["project_root_goal"],
            "chat_name": display_info["chat_name"],
            "chat_goal_summary": display_info["chat_goal_summary"],
            "structured_story": None,
            "story_guardrail_audit": None,
            "analysis_status": "empty",
            "analysis_fingerprint": "",
            "catalog": catalog,
            "turns": [],
            "change_points": [],
            "prompt_change_points": [],
            "align_change_points": [],
            "regimes": [],
            "thought_journey": None,
            "merkle_valid": True,
            "feature_names": list(ALL_FEATURE_NAMES),
            "signal_groups": list(SIGNAL_GROUPS),
            "signal_catalog": SIGNAL_EXPLANATIONS,
            "prompt_feature_names": list(PROMPT_FEATURE_NAMES),
            "prompt_signal_groups": list(PROMPT_SIGNAL_GROUPS),
            "prompt_signal_catalog": PROMPT_SIGNAL_EXPLANATIONS,
            "align_feature_names": list(ALIGNMENT_FEATURE_NAMES),
            "align_signal_groups": list(ALIGNMENT_SIGNAL_GROUPS),
            "align_signal_catalog": ALIGNMENT_SIGNAL_EXPLANATIONS,
            "dimension_labels": DIMENSION_EXPLANATIONS,
        }

    if backfill_secondary_streams_if_needed(store, eff_proj, eff_chat) > 0:
        turns = store.get_chat_turns(eff_proj, eff_chat)

    cp_report = run_session_changepoint_analysis(store, eff_proj, eff_chat, flush_hooks=False, drift_kind="thought")
    cp_prompt_report = run_session_changepoint_analysis(store, eff_proj, eff_chat, flush_hooks=False, drift_kind="prompt")
    cp_align_report = run_session_changepoint_analysis(store, eff_proj, eff_chat, flush_hooks=False, drift_kind="prompt_vs_task")
    accepted_ling, accepted_act = store.get_accepted_baseline_vectors(eff_proj)
    baseline = _SCORER.fit_baseline(accepted_ling, accepted_act)
    prompt_base = _PROMPT_SCORER.fit_baseline(store.get_accepted_stream_vectors(eff_proj, "prompt"))
    align_base = _ALIGN_SCORER.fit_baseline(store.get_accepted_stream_vectors(eff_proj, "alignment"))
    sig_weights = store.get_signal_weights(eff_proj)
    anchor_scorer = _get_anchor_scorer()

    cp_taus = {int(c.turn_tau) for c in cp_report.change_points}
    p_cp_taus = {int(c.turn_tau) for c in cp_prompt_report.change_points}
    a_cp_taus = {int(c.turn_tau) for c in cp_align_report.change_points}

    target_idx_hint = int(selected_turn_index) if selected_turn_index is not None else int(turns[-1]["turn_index"])
    compact_turns: list[dict[str, Any]] = []
    for idx, t in enumerate(turns):
        prev_ema_val = float(compact_turns[idx - 1]["ema_drift_score"]) if idx > 0 else None
        prev_p_ema = float(compact_turns[idx - 1]["prompt_ema_score"]) if idx > 0 else None
        prev_a_ema = float(compact_turns[idx - 1]["align_ema_score"]) if idx > 0 else None
        compact_turns.append(
            _enrich_turn_for_ui(
                t,
                baseline=baseline,
                sig_weights=sig_weights,
                recommended_rewind_turn=cp_report.recommended_rewind_turn,
                prior_prompts=[
                    strip_prompt_wrappers(str(turns[j].get("task_prompt") or ""))
                    for j in range(idx)
                    if turns[j].get("task_prompt")
                ],
                prev_ema=prev_ema_val,
                include_all_signals=(int(t["turn_index"]) == target_idx_hint or idx == len(turns) - 1),
                prompt_baseline=prompt_base,
                align_baseline=align_base,
                prev_prompt_ema=prev_p_ema,
                prev_align_ema=prev_a_ema,
                anchor_scorer=anchor_scorer,
                cp_taus=cp_taus,
                prompt_cp_taus=p_cp_taus,
                align_cp_taus=a_cp_taus,
            )
        )

    target_turn = compact_turns[-1]
    if selected_turn_index is not None:
        for ct in compact_turns:
            if int(ct["turn_index"]) == int(selected_turn_index):
                target_turn = ct
                break

    # Extract authoritative signal attributions matching target_turn's exact math_breakdown
    target_all_sigs = target_turn.get("_all_signals") or []
    target_p_sigs = target_turn.get("_prompt_all_signals") or []
    target_a_sigs = target_turn.get("_align_all_signals") or []
    target_p_math = target_turn.get("_prompt_math_full") or target_turn["prompt_view"]["math_breakdown"]
    target_a_math = target_turn.get("_align_math_full") or target_turn["align_view"]["math_breakdown"]
    target_llm_eval = target_turn.get("llm_eval") if isinstance(target_turn.get("llm_eval"), dict) else {}
    raw_target_row = next((r for r in turns if int(r["turn_index"]) == int(target_turn["turn_index"])), turns[-1])
    active_judge_trace, active_ground_truth_audit = _build_active_transparency_bundle(
        turns=turns,
        target_raw=raw_target_row,
        anchor_scorer=anchor_scorer,
    )
    unjudged_turn_indices = [
        int(t["turn_index"])
        for t in turns
        if str(t.get("extraction_source") or "ground_truth_seed") == "ground_truth_seed"
        and not (isinstance(t.get("llm_eval"), dict) and t["llm_eval"].get("scores"))
    ]
    for ct in compact_turns:
        ct.pop("_all_signals", None)
        ct.pop("_prompt_all_signals", None)
        ct.pop("_align_all_signals", None)
        ct.pop("_prompt_math_full", None)
        ct.pop("_align_math_full", None)
        ct.pop("_judge_trace", None)
        ct.pop("_ground_truth", None)
        ct.pop("llm_eval", None)

    turn_by_idx_ct = {int(ct["turn_index"]): ct for ct in compact_turns}
    combined_cps = _merge_stream_changepoints(store, eff_proj, eff_chat, cp_report, turn_by_idx_ct, "thought")
    combined_prompt_cps = _merge_stream_changepoints(store, eff_proj, eff_chat, cp_prompt_report, turn_by_idx_ct, "prompt")
    combined_align_cps = _merge_stream_changepoints(store, eff_proj, eff_chat, cp_align_report, turn_by_idx_ct, "prompt_vs_task")
    pelt_dict = {
        "change_points": combined_cps,
        "regimes": cp_report.regimes,
        "prompt_regimes": cp_prompt_report.regimes,
        "align_regimes": cp_align_report.regimes,
        "pelt_meta": {
            "thought": {"model": cp_report.model, "penalty": cp_report.penalty},
            "prompt": {"model": cp_prompt_report.model, "penalty": cp_prompt_report.penalty},
            "prompt_vs_task": {"model": cp_align_report.model, "penalty": cp_align_report.penalty},
        },
    }
    cross_cka = (
        cp_report.cross_chat_cka
        if cp_report.cross_chat_cka is not None
        else target_turn.get("cross_chat_cka")
    )
    target_eff_tools = sum(
        1
        for ev in (target_turn.get("tool_events") or [])
        if not _ACT_EXTRACTOR.is_ignored_event(ToolEvent(**ev) if isinstance(ev, dict) else ev)
    )
    active_drilldown = build_34d_drilldown(
        target_all_sigs,
        d2_ling=float(target_turn["math_breakdown"].get("d2_ling", 0.0)),
        d2_act=float(target_turn["math_breakdown"].get("d2_act", 0.0)),
        effective_tool_count=target_eff_tools,
    )
    active_walkthrough = build_math_walkthrough(
        target_turn,
        baseline_sample_count=len(accepted_ling),
        cross_chat_cka=cross_cka,
        pelt_info=pelt_dict,
        merkle_valid=cp_report.merkle_valid,
    )
    active_prompt_drilldown = build_stream_drilldown(
        target_p_sigs,
        d2_total=float(target_p_math.get("d2_prompt", 0.0)),
        groups_spec=PROMPT_SIGNAL_GROUPS,
        catalog=PROMPT_SIGNAL_EXPLANATIONS,
    )
    active_align_drilldown = build_stream_drilldown(
        target_a_sigs,
        d2_total=float(target_a_math.get("d2_align", 0.0)),
        groups_spec=ALIGNMENT_SIGNAL_GROUPS,
        catalog=ALIGNMENT_SIGNAL_EXPLANATIONS,
    )
    target_for_wt = dict(target_turn)
    target_for_wt["prompt_math"] = target_p_math
    target_for_wt["align_math"] = target_a_math
    active_prompt_walkthrough = build_prompt_math_walkthrough(
        target_for_wt, prompt_baseline_count=prompt_base["n_samples"], merkle_valid=cp_report.merkle_valid
    )
    active_align_walkthrough = build_alignment_math_walkthrough(
        target_for_wt, align_baseline_count=align_base["n_samples"], merkle_valid=cp_report.merkle_valid
    )

    analysis_fingerprint = _compute_analysis_fingerprint(eff_proj, eff_chat, turns)
    stored_story_row = store.get_latest_story_report(eff_proj, eff_chat)
    structured_story = stored_story_row["story"] if stored_story_row else None
    story_guardrail_audit = stored_story_row["guardrail_audit"] if stored_story_row else None
    if stored_story_row and stored_story_row.get("analysis_fingerprint") == analysis_fingerprint:
        analysis_status = "verified"
    elif stored_story_row:
        analysis_status = "stale"
    else:
        analysis_status = "pending"

    thought_journey = build_thought_journey(
        compact_turns,
        selected_turn=target_turn,
        change_points=pelt_dict["change_points"],
        structured_story=structured_story,
    )

    # Strip UI-unused / duplicated per-turn fields so large /goal sessions stay safely under 1 MiB
    _keep_mb_keys = {
        "anchor_boost", "chi2_act", "cold_start_gamma", "cos_dist_act",
        "cos_sim_act", "d2_act", "d2_ling", "delta_disc", "discordance_boost",
        "n_baseline", "necessity_ratio", "noisy_or", "raw_discordance_boost",
        "raw_drift_score", "raw_noisy_or", "s_act", "s_ling", "task_adjusted_drift_score",
    }
    _keep_ta_keys = {"task_type_label", "user_task_shifted", "drift_necessity", "necessity_reason"}
    _drop_turn_keys = (
        "project_id", "chat_id", "timestamp", "cross_chat_cka", "accepted_for_baseline",
        "prompt_stat_score", "prompt_drift_score", "prompt_ema_score", "prompt_shift_type",
        "align_stat_score", "align_drift_score", "align_ema_score",
    )
    target_tidx_int = int(target_turn["turn_index"])
    last_tidx_int = int(compact_turns[-1]["turn_index"])
    for ct in compact_turns:
        for dk in _drop_turn_keys:
            ct.pop(dk, None)
        ct_idx_int = int(ct["turn_index"])
        is_sel_or_last = ct_idx_int in (target_tidx_int, last_tidx_int)
        for view_key in ("prompt_view", "align_view"):
            vw = ct.get(view_key)
            if isinstance(vw, dict):
                if not is_sel_or_last:
                    vw.pop("math_breakdown", None)
                    vw.pop("task_expected_flags", None)
                    vps = vw.get("plain_summary")
                    if isinstance(vps, dict):
                        vps.pop("plain_causes", None)
                else:
                    vps = vw.get("plain_summary")
                    if isinstance(vps, dict) and isinstance(vps.get("plain_causes"), list):
                        for cause in vps["plain_causes"]:
                            if isinstance(cause, dict) and cause.get("plain_sentence"):
                                cause.pop("sentence", None)
        if not is_sel_or_last and len(compact_turns) > 80:
            ct.pop("ui_narratives", None)
        ps = ct.get("plain_summary")
        if isinstance(ps, dict):
            for pk in ("recommended_actions", "focus_pct", "raw_drift_pct", "task_adjusted_drift_pct", "recommended_rewind_turn"):
                ps.pop(pk, None)
            if not is_sel_or_last and len(compact_turns) > 80:
                ps.pop("plain_causes", None)
            elif isinstance(ps.get("plain_causes"), list):
                for cause in ps["plain_causes"]:
                    if isinstance(cause, dict) and cause.get("plain_sentence"):
                        cause.pop("sentence", None)
        mb_ct = ct.get("math_breakdown")
        if isinstance(mb_ct, dict):
            for mk in list(mb_ct.keys()):
                if mk not in _keep_mb_keys:
                    mb_ct.pop(mk, None)
        ta_ct = ct.get("task_assessment")
        if isinstance(ta_ct, dict):
            for tk in list(ta_ct.keys()):
                if tk not in _keep_ta_keys:
                    ta_ct.pop(tk, None)

    # Compute Markov & Causal Root-Cause report before >80-turn payload compaction so tool_events are intact
    memory_chain = store.get_project_memory_chain(eff_proj, eff_chat)
    chat_meta_map = store.get_project_chat_metadata_map(eff_proj)
    markov_causal = analyze_markov_and_causality(
        compact_turns,
        memory_chain=memory_chain,
        selected_turn_index=int(target_turn["turn_index"]),
        change_points=combined_cps,
        chat_metadata_map=chat_meta_map,
        active_chat_name=display_info["chat_name"],
    )
    active_walkthrough.append(markov_causal["quick_trace_step"])
    active_prompt_walkthrough.append(markov_causal["quick_trace_step"])
    active_align_walkthrough.append(markov_causal["quick_trace_step"])

    # Guard against >1 MiB CallToolResult cap on very long (/goal) sessions while preserving full fidelity
    cutoff = len(compact_turns)
    keep_full: set[int] = set()
    if len(compact_turns) > 80:
        cp_tau_set = {int(cp.turn_tau) for cp in cp_report.change_points}
        keep_full = {int(compact_turns[0]["turn_index"]), int(target_turn["turn_index"])} | cp_tau_set
        if thought_journey:
            keep_full.add(int(thought_journey["session_start"]["turn_index"]))
            keep_full.add(int(thought_journey["task_start"]["turn_index"]))
        alert_indices = [int(ct["turn_index"]) for ct in compact_turns if float(ct.get("unified_drift_score", 0.0)) >= 0.65]
        keep_full.update(alert_indices[:6])
        keep_full.update(alert_indices[-6:])
        cutoff = len(compact_turns) - 25
        for idx_c, ct in enumerate(compact_turns):
            ct_idx_int = int(ct["turn_index"])
            if ct_idx_int not in (target_tidx_int, last_tidx_int):
                pv = ct.get("prompt_view")
                if isinstance(pv, dict):
                    pv.pop("whitened_z", None)
                    pv.pop("raw_values", None)
                    pv.pop("math_breakdown", None)
                    pv.pop("plain_summary", None)
                    pv.pop("task_expected_flags", None)
                av = ct.get("align_view")
                if isinstance(av, dict):
                    av.pop("whitened_z", None)
                    av.pop("raw_values", None)
                    av.pop("math_breakdown", None)
                    av.pop("plain_summary", None)
            if idx_c < cutoff and ct_idx_int not in keep_full:
                ct["thought_text"] = ct.get("thought_excerpt", "")[:140]
                ct["thought_excerpt"] = ct["thought_text"]
                ct["conclusion_excerpt"] = ct["thought_text"]
                ct["task_prompt"] = ct.get("prompt_excerpt", "")[:120]
                ct["prompt_excerpt"] = ct["task_prompt"]
                ct["tool_events"] = ct.get("tool_events", [])[:2]
                ct.pop("task_expected_flags", None)
                ct.pop("z_ling", None)
                ct.pop("z_act", None)
                ct.pop("math_breakdown", None)
                ct.pop("ui_narratives", None)
                ps = ct.get("plain_summary")
                if isinstance(ps, dict):
                    ps["plain_causes"] = [
                        {
                            "feature_name": c.get("feature_name", ""),
                            "label": c.get("label", ""),
                            "task_expected": bool(c.get("task_expected", False)),
                        }
                        for c in (ps.get("plain_causes") or [])[:2]
                    ]

    baseline_means = (
        [round(float(x), 4) for x in baseline["mu_ling"].tolist()]
        + [round(float(x), 4) for x in baseline["mu_act"].tolist()]
    )
    prompt_baseline_means = [round(float(x), 4) for x in prompt_base["mu"].tolist()]
    align_baseline_means = [round(float(x), 4) for x in align_base["mu"].tolist()]

    for idx_c, ct in enumerate(compact_turns):
        t_means = ct.pop("_turn_means", None)
        is_middle_compacted = (
            len(compact_turns) > 80
            and idx_c < cutoff
            and int(ct["turn_index"]) not in keep_full
        )
        if (
            t_means
            and len(t_means) == len(baseline_means)
            and not is_middle_compacted
            and any(abs(a - b) > 1e-3 for a, b in zip(t_means, baseline_means))
        ):
            ct["baseline_means"] = [round(float(x), 3) for x in t_means]

    growth_analysis = {
        "thought": analyze_cumulative_growth_series(
            [float(ct.get("unified_drift_score", 0.0)) for ct in compact_turns],
            [int(ct["turn_index"]) for ct in compact_turns],
        ),
        "prompt": analyze_cumulative_growth_series(
            [float((ct.get("prompt_view") or {}).get("score", ct.get("prompt_drift_score", 0.0))) for ct in compact_turns],
            [int(ct["turn_index"]) for ct in compact_turns],
        ),
        "prompt_vs_task": analyze_cumulative_growth_series(
            [float((ct.get("align_view") or {}).get("score", ct.get("align_drift_score", 0.0))) for ct in compact_turns],
            [int(ct["turn_index"]) for ct in compact_turns],
        ),
    }

    return {
        "status": "ready",
        "server_version": __version__,
        "growth_analysis": growth_analysis,
        "capabilities": {
            "evaluate_turn_with_llm": True,
            "get_unjudged_turns": True,
            "submit_turn_judgment": True,
            "get_analysis_flow_packet": True,
            "submit_story_analysis": True,
            "analyze_changepoints": True,
            "set_root_goal": True,
            "check_plugin_setup": True,
            "configure_llm_reviewer": True,
        },
        "project_name": display_info["project_name"],
        "project_root_goal": display_info["project_root_goal"],
        "chat_name": display_info["chat_name"],
        "chat_goal_summary": display_info["chat_goal_summary"],
        "chat_initial_goal": display_info["chat_initial_goal"],
        "analysis_fingerprint": analysis_fingerprint,
        "analysis_status": analysis_status,
        "structured_story": structured_story,
        "story_guardrail_audit": story_guardrail_audit,
        "unjudged_turn_indices": unjudged_turn_indices,
        "active_judge_trace": active_judge_trace,
        "active_ground_truth_audit": active_ground_truth_audit,
        "reviewer_config": load_reviewer_config(),
        "setup_status": build_plugin_setup_status(store),
        "markov_causal": markov_causal,
        "project_id": eff_proj,
        "chat_id": eff_chat,
        "catalog": catalog,
        "baseline_sample_count": len(accepted_ling),
        "cold_start_active": len(accepted_ling) < _SCORER.cold_start_threshold,
        "merkle_valid": cp_report.merkle_valid,
        "cross_chat_cka": cross_cka,
        "recommended_rewind_turn": cp_report.recommended_rewind_turn,
        "selected_turn_index": int(target_turn["turn_index"]),
        "latest_turn": compact_turns[-1],
        "thought_journey": thought_journey,
        "turns": compact_turns,
        "change_points": pelt_dict["change_points"],
        "prompt_change_points": combined_prompt_cps,
        "align_change_points": combined_align_cps,
        "regimes": cp_report.regimes,
        "prompt_regimes": cp_prompt_report.regimes,
        "align_regimes": cp_align_report.regimes,
        "pelt_meta": {
            "thought": {"model": cp_report.model, "penalty": cp_report.penalty},
            "prompt": {"model": cp_prompt_report.model, "penalty": cp_prompt_report.penalty},
            "prompt_vs_task": {"model": cp_align_report.model, "penalty": cp_align_report.penalty},
        },
        "feature_names": list(ALL_FEATURE_NAMES),
        "linguistic_count": len(LINGUISTIC_FEATURE_NAMES),
        "action_count": len(ACTION_FEATURE_NAMES),
        "baseline_means": baseline_means,
        "signal_groups": list(SIGNAL_GROUPS),
        "signal_catalog": SIGNAL_EXPLANATIONS,
        "dimension_labels": DIMENSION_EXPLANATIONS,
        "active_drilldown_34d": active_drilldown,
        "active_math_walkthrough": active_walkthrough,
        "prompt_feature_names": list(PROMPT_FEATURE_NAMES),
        "prompt_baseline_means": prompt_baseline_means,
        "prompt_baseline_count": prompt_base["n_samples"],
        "prompt_signal_groups": list(PROMPT_SIGNAL_GROUPS),
        "prompt_signal_catalog": PROMPT_SIGNAL_EXPLANATIONS,
        "active_prompt_drilldown": active_prompt_drilldown,
        "active_prompt_math_walkthrough": active_prompt_walkthrough,
        "align_feature_names": list(ALIGNMENT_FEATURE_NAMES),
        "align_baseline_means": align_baseline_means,
        "align_baseline_count": align_base["n_samples"],
        "align_signal_groups": list(ALIGNMENT_SIGNAL_GROUPS),
        "align_signal_catalog": ALIGNMENT_SIGNAL_EXPLANATIONS,
        "active_align_drilldown": active_align_drilldown,
        "active_align_math_walkthrough": active_align_walkthrough,
        "active_llm_eval": target_llm_eval,
    }


@mcp.resource(
    APP_URI,
    name="Thought Drift Viewer",
    description="Interactive non-technical + 34D mathematical Thought Drift dashboard.",
    mime_type="text/html;profile=mcp-app",
    meta={"ui": {"prefersBorder": False}},
)
def drift_viewer_html() -> str:
    """Return the self-contained single-file HTML/CSS/JS MCP App."""
    override = os.environ.get("DRIFT_VIEWER_HTML")
    html_path = Path(override) if override else DEFAULT_HTML_PATH
    return html_path.read_text(encoding="utf-8")


@mcp.tool(
    name="log_thought_turn",
    title="Log Thought Turn",
    description=(
        "Extract 34D linguistic (22 Persona DNA) and structural action (12 BCM) vectors for a turn, "
        "score Ledoit-Wolf project drift + Noisy-OR discordance + Linear CKA, "
        "and persist with SHA-256 Merkle hash-chaining."
    ),
    meta=APP_VISIBLE_META,
)
def log_thought_turn(
    project_id: str,
    chat_id: str,
    thought_text: str,
    task_prompt: str = "",
    tool_events: list[dict[str, Any]] | None = None,
    turn_index: int | None = None,
    anchor_backend: str | None = None,
    deliverable_text: str = "",
) -> CallToolResult:
    """Ingest and score a single agent turn in SQLite across Thought (34D), Prompt (16D), and Prompt-vs-Task (14D)."""
    store = _get_store()
    flush_pending_hook_events(store, project_id=project_id, chat_id=chat_id)
    parsed_events = [ToolEvent(**ev) for ev in (tool_events or [])]
    turn_in = TurnInput(
        project_id=project_id,
        chat_id=chat_id,
        turn_index=turn_index,
        task_prompt=task_prompt,
        thought_text=thought_text,
        deliverable_text=deliverable_text,
        tool_events=parsed_events,
    )
    metrics = process_turn_pipeline(store, turn_in, anchor_backend=anchor_backend)
    payload = metrics.model_dump()
    plain = metrics.plain_summary
    summary = (
        f"[{plain.get('headline', 'Status')}] Turn {metrics.turn_index} ({metrics.project_id}/{metrics.chat_id}): "
        f"{plain.get('verdict_sentence', '')} "
        f"(Math: D_proj={metrics.unified_drift_score:.3f}, S_ling={metrics.linguistic_drift:.3f}, "
        f"S_act={metrics.structural_action_drift:.3f}, Δ_disc={metrics.cross_modal_discordance:.3f}). "
        f"Top drivers: {', '.join(s.formatted for s in metrics.top_contributing_signals)}."
    )
    return CallToolResult(
        content=[TextContent(type="text", text=summary)],
        structuredContent=payload,
    )


@mcp.tool(
    name="check_project_drift",
    title="Check Project Drift",
    description=(
        "Flush pending lifecycle hook events and inspect current project drift in plain English "
        "with full 34D signal drill-down, cross-modal discordance, Linear CKA, "
        "and guided recovery options."
    ),
    meta=APP_VISIBLE_META,
)
def check_project_drift(
    project_id: str = "",
    chat_id: str = "",
    workspace_path: str = "",
    turn_index: int | None = None,
    drift_kind: str = "all",
) -> CallToolResult:
    """Check current tri-modal drift status for a project/chat after flushing staged hook events."""
    store = _get_store()
    flush_pending_hook_events(store)
    eff_proj, eff_chat = _resolve_ids(store, project_id, chat_id, workspace_path)
    turns = store.get_chat_turns(eff_proj, eff_chat)
    display_info = _resolve_chat_display_info(store, eff_proj, eff_chat, turns)
    merkle_valid = store.verify_merkle_chain(eff_proj, eff_chat)
    accepted_ling, accepted_act = store.get_accepted_baseline_vectors(eff_proj)
    latest_ingest = store.get_latest_prompt_ingest(eff_proj, eff_chat)

    if not turns:
        empty = {
            "status": "empty",
            "project_id": eff_proj,
            "chat_id": eff_chat,
            "project_name": display_info["project_name"],
            "chat_name": display_info["chat_name"],
            "chat_goal_summary": display_info["chat_goal_summary"],
            "turns": [],
            "baseline_sample_count": len(accepted_ling),
            "merkle_valid": merkle_valid,
            "latest_prompt_ingest": latest_ingest,
            "message": f"No turns found for \"{display_info['chat_name']}\" ({display_info['project_name']}).",
        }
        return CallToolResult(
            content=[TextContent(type="text", text=empty["message"])],
            structuredContent=empty,
        )

    if backfill_secondary_streams_if_needed(store, eff_proj, eff_chat) > 0:
        turns = store.get_chat_turns(eff_proj, eff_chat)

    baseline = _SCORER.fit_baseline(accepted_ling, accepted_act)
    prompt_base = _PROMPT_SCORER.fit_baseline(store.get_accepted_stream_vectors(eff_proj, "prompt"))
    align_base = _ALIGN_SCORER.fit_baseline(store.get_accepted_stream_vectors(eff_proj, "alignment"))
    sig_weights = store.get_signal_weights(eff_proj)
    anchor_scorer = _get_anchor_scorer()
    stored_cps = store.get_project_changepoints(eff_proj, limit=20, chat_id=eff_chat, drift_kind="thought")
    if turn_index is not None:
        matched_pos = next((idx for idx, t in enumerate(turns) if int(t["turn_index"]) == int(turn_index)), None)
        if matched_pos is None:
            msg = f"Turn {turn_index} not found in {eff_proj}/{eff_chat}."
            return CallToolResult(
                isError=True,
                content=[TextContent(type="text", text=msg)],
                structuredContent={"status": "error", "message": msg},
            )
        target_pos = matched_pos
    else:
        target_pos = len(turns) - 1

    journey_turns: list[dict[str, Any]] = []
    for idx, t in enumerate(turns):
        prev_ema_val = float(journey_turns[idx - 1]["ema_drift_score"]) if idx > 0 else None
        prev_p_ema = float(journey_turns[idx - 1]["prompt_ema_score"]) if idx > 0 else None
        prev_a_ema = float(journey_turns[idx - 1]["align_ema_score"]) if idx > 0 else None
        enriched = _enrich_turn_for_ui(
            t,
            baseline=baseline,
            sig_weights=sig_weights,
            recommended_rewind_turn=None,
            prior_prompts=[
                strip_prompt_wrappers(str(turns[j].get("task_prompt") or ""))
                for j in range(idx)
                if turns[j].get("task_prompt")
            ],
            prev_ema=prev_ema_val,
            include_all_signals=(idx == target_pos),
            prompt_baseline=prompt_base,
            align_baseline=align_base,
            prev_prompt_ema=prev_p_ema,
            prev_align_ema=prev_a_ema,
            anchor_scorer=anchor_scorer,
        )
        enriched.pop("_turn_means", None)
        journey_turns.append(enriched)

    target_enriched = journey_turns[target_pos]
    target_raw = turns[target_pos]
    all_sigs = target_enriched.pop("_all_signals", None) or []
    p_sigs = target_enriched.pop("_prompt_all_signals", None) or []
    a_sigs = target_enriched.pop("_align_all_signals", None) or []
    p_math = target_enriched.pop("_prompt_math_full", None) or target_enriched["prompt_view"]["math_breakdown"]
    a_math = target_enriched.pop("_align_math_full", None) or target_enriched["align_view"]["math_breakdown"]
    target_enriched.pop("_judge_trace", None)
    target_enriched.pop("_ground_truth", None)
    target_enriched.pop("llm_eval", None)
    active_judge_trace, active_ground_truth_audit = _build_active_transparency_bundle(
        turns=turns,
        target_raw=target_raw,
        anchor_scorer=anchor_scorer,
    )
    unjudged_turn_indices = [
        int(t["turn_index"])
        for t in turns
        if str(t.get("extraction_source") or "ground_truth_seed") == "ground_truth_seed"
        and not (isinstance(t.get("llm_eval"), dict) and t["llm_eval"].get("scores"))
    ]

    target_eff_tools = sum(
        1
        for ev in (target_enriched.get("tool_events") or [])
        if not _ACT_EXTRACTOR.is_ignored_event(ToolEvent(**ev) if isinstance(ev, dict) else ev)
    )
    drilldown = build_34d_drilldown(
        all_sigs,
        d2_ling=float(target_enriched["math_breakdown"].get("d2_ling", 0.0)),
        d2_act=float(target_enriched["math_breakdown"].get("d2_act", 0.0)),
        effective_tool_count=target_eff_tools,
    )
    walkthrough = build_math_walkthrough(
        target_enriched,
        baseline_sample_count=len(accepted_ling),
        cross_chat_cka=target_raw["cross_chat_cka"],
        pelt_info=None,
        merkle_valid=merkle_valid,
    )
    p_drilldown = build_stream_drilldown(
        p_sigs,
        d2_total=float(p_math.get("d2_prompt", 0.0)),
        groups_spec=PROMPT_SIGNAL_GROUPS,
        catalog=PROMPT_SIGNAL_EXPLANATIONS,
    )
    a_drilldown = build_stream_drilldown(
        a_sigs,
        d2_total=float(a_math.get("d2_align", 0.0)),
        groups_spec=ALIGNMENT_SIGNAL_GROUPS,
        catalog=ALIGNMENT_SIGNAL_EXPLANATIONS,
    )
    target_for_wt = dict(target_enriched)
    target_for_wt["prompt_math"] = p_math
    target_for_wt["align_math"] = a_math
    p_walkthrough = build_prompt_math_walkthrough(
        target_for_wt, prompt_baseline_count=prompt_base["n_samples"], merkle_valid=merkle_valid
    )
    a_walkthrough = build_alignment_math_walkthrough(
        target_for_wt, align_baseline_count=align_base["n_samples"], merkle_valid=merkle_valid
    )

    peak_drift = max(float(jt["unified_drift_score"]) for jt in journey_turns)
    plain = target_enriched["plain_summary"]
    p_plain = target_enriched["prompt_view"]["plain_summary"]
    a_plain = target_enriched["align_view"]["plain_summary"]

    stored_story_row = store.get_latest_story_report(eff_proj, eff_chat)
    structured_story = stored_story_row["story"] if stored_story_row else None
    story_guardrail_audit = stored_story_row["guardrail_audit"] if stored_story_row else None

    thought_journey = build_thought_journey(
        journey_turns,
        selected_turn=target_enriched,
        change_points=stored_cps,
        structured_story=structured_story,
    )

    top_contribs = all_sigs[:3] if all_sigs else target_raw["top_signals"]
    memory_chain = store.get_project_memory_chain(eff_proj, eff_chat)
    chat_meta_map = store.get_project_chat_metadata_map(eff_proj)
    markov_causal = analyze_markov_and_causality(
        journey_turns,
        memory_chain=memory_chain,
        selected_turn_index=int(target_enriched["turn_index"]),
        change_points=stored_cps,
        chat_metadata_map=chat_meta_map,
        active_chat_name=display_info["chat_name"],
    )
    walkthrough.append(markov_causal["quick_trace_step"])
    p_walkthrough.append(markov_causal["quick_trace_step"])
    a_walkthrough.append(markov_causal["quick_trace_step"])

    growth_analysis = {
        "thought": analyze_cumulative_growth_series(
            [float(jt.get("unified_drift_score", 0.0)) for jt in journey_turns],
            [int(jt["turn_index"]) for jt in journey_turns],
        ),
        "prompt": analyze_cumulative_growth_series(
            [float(jt.get("prompt_drift_score", 0.0)) for jt in journey_turns],
            [int(jt["turn_index"]) for jt in journey_turns],
        ),
        "prompt_vs_task": analyze_cumulative_growth_series(
            [float(jt.get("align_drift_score", 0.0)) for jt in journey_turns],
            [int(jt["turn_index"]) for jt in journey_turns],
        ),
    }

    payload = {
        "status": "ready",
        "growth_analysis": growth_analysis,
        "project_id": eff_proj,
        "chat_id": eff_chat,
        "project_name": display_info["project_name"],
        "project_root_goal": display_info["project_root_goal"],
        "chat_name": display_info["chat_name"],
        "chat_goal_summary": display_info["chat_goal_summary"],
        "structured_story": structured_story,
        "story_guardrail_audit": story_guardrail_audit,
        "drift_kind": drift_kind,
        "inspected_turn_index": int(target_enriched["turn_index"]),
        "total_turns": len(turns),
        "baseline_sample_count": len(accepted_ling),
        "cold_start_active": len(accepted_ling) < _SCORER.cold_start_threshold,
        "unified_drift_score": target_enriched["unified_drift_score"],
        "ema_drift_score": target_enriched["ema_drift_score"],
        "peak_drift_score": round(peak_drift, 4),
        "linguistic_drift": target_enriched["linguistic_drift"],
        "structural_action_drift": target_enriched["structural_action_drift"],
        "cross_modal_discordance": target_enriched["cross_modal_discordance"],
        "cross_chat_cka": target_raw["cross_chat_cka"],
        "top_contributing_signals": top_contribs,
        "persona_dna_dimensions": target_raw["persona_dims"],
        "merkle_valid": merkle_valid,
        "corrective_guidance": target_raw["corrective_guidance"],
        "plain_summary": plain,
        "thought_journey": thought_journey,
        "task_assessment": target_enriched.get("task_assessment", {}),
        "math_breakdown": target_enriched["math_breakdown"],
        "drilldown_34d": drilldown,
        "math_walkthrough": walkthrough,
        "markov_causal": markov_causal,
        "latest_prompt_ingest": latest_ingest,
        "prompt_drift_score": target_enriched["prompt_drift_score"],
        "prompt_ema_score": target_enriched["prompt_ema_score"],
        "prompt_shift_type": target_enriched["prompt_shift_type"],
        "alignment_drift_score": target_enriched["align_drift_score"],
        "alignment_ema_score": target_enriched["align_ema_score"],
        "llm_eval_active": target_enriched["llm_eval_active"],
        "extraction_source": target_enriched.get("extraction_source", "ground_truth_seed"),
        "unjudged_turn_indices": unjudged_turn_indices,
        "active_judge_trace": active_judge_trace,
        "active_ground_truth_audit": active_ground_truth_audit,
        "prompt_drift": {
            "score": target_enriched["prompt_drift_score"],
            "stat_score": target_enriched["prompt_stat_score"],
            "ema_score": target_enriched["prompt_ema_score"],
            "shift_type": target_enriched["prompt_shift_type"],
            "plain_summary": p_plain,
            "math_breakdown": p_math,
            "drilldown_16d": p_drilldown,
            "math_walkthrough": p_walkthrough,
        },
        "alignment_drift": {
            "score": target_enriched["align_drift_score"],
            "stat_score": target_enriched["align_stat_score"],
            "ema_score": target_enriched["align_ema_score"],
            "plain_summary": a_plain,
            "math_breakdown": a_math,
            "drilldown_14d": a_drilldown,
            "math_walkthrough": a_walkthrough,
            "llm_eval": target_raw.get("llm_eval") or {},
        },
    }

    ss = payload.get("structured_story") if isinstance(payload.get("structured_story"), dict) else None
    if ss:
        ss_ov = (ss.get("story") or {}).get("overall_flow") or {}
        ss_ra = ss.get("root_alignment") or {}
        miss_n = len(ss_ra.get("missing_from_initial_goal") or [])
        text = (
            f"\"{payload.get('chat_name')}\" ({payload.get('project_name')}, Turn {target_enriched['turn_index']}/{len(turns)}) — "
            f"Root alignment: {ss_ra.get('alignment_status', 'on_track')} ({miss_n} missing). "
            f"{ss_ov.get('headline', '')}"
        ).strip()
    else:
        text = (
            f"\"{payload.get('chat_name')}\" ({payload.get('project_name')}, Turn {target_enriched['turn_index']}/{len(turns)}) — "
            f"Thought: {plain.get('drift_pct', 0)}% ({plain.get('headline')}) | "
            f"Prompt: {p_plain.get('drift_pct', 0)}% ({p_plain.get('headline')}) | "
            f"Work vs. Ask: {a_plain.get('drift_pct', 0)}% ({a_plain.get('headline')}). "
            f"Pending drift-judge structured analysis."
        )
    return CallToolResult(
        content=[TextContent(type="text", text=text)],
        structuredContent=payload,
    )


def _build_turn_judge_context(
    turns: list[dict[str, Any]],
    target_pos: int,
    anchor_scorer: Any | None = None,
) -> dict[str, Any]:
    """Assemble prior prompts/tools, Ground-Truth Reference G_t, and frozen Judge User Prompt for `turns[target_pos]`."""
    target = turns[target_pos]
    prior_prompts = [
        strip_prompt_wrappers(str(turns[j].get("task_prompt") or ""))
        for j in range(target_pos)
        if turns[j].get("task_prompt")
    ]
    prior_batches = [
        [ToolEvent(**dict(ev)) for ev in (turns[j].get("tool_events") or []) if isinstance(ev, dict)]
        for j in range(target_pos)
    ]
    curr_prompt = strip_prompt_wrappers(str(target.get("task_prompt") or ""))
    eff_prompt = resolve_effective_prompt(curr_prompt, prior_prompts)
    prev_eff = find_prev_substantive_prompt(prior_prompts) or ""
    origin_prompt = next((p for p in prior_prompts if len(p.split()) >= 4), eff_prompt or curr_prompt)
    thought_text = str(target.get("thought_text") or "")
    tool_events = target.get("tool_events") or []
    deliverable_eff = str(target.get("deliverable_text") or "").strip() or thought_text

    gt = compute_turn_ground_truth(
        task_prompt=curr_prompt,
        thought_text=thought_text,
        deliverable_text=deliverable_eff,
        tool_events=tool_events,
        prior_prompts=prior_prompts,
        prior_tool_batches=prior_batches,
        anchor_scorer=anchor_scorer or _get_anchor_scorer(),
    )
    user_prompt = build_llm_judge_user_prompt(
        origin_prompt=origin_prompt,
        prev_effective_prompt=prev_eff,
        current_prompt=curr_prompt,
        tool_events=tool_events,
        deliverable_text=deliverable_eff,
        thought_text=thought_text,
        ground_truth_facts=gt["observable_facts"],
    )
    return {
        "target": target,
        "target_pos": target_pos,
        "turn_index": int(target["turn_index"]),
        "prior_prompts": prior_prompts,
        "curr_prompt": curr_prompt,
        "eff_prompt": eff_prompt,
        "prev_eff": prev_eff,
        "origin_prompt": origin_prompt,
        "thought_text": thought_text,
        "deliverable_eff": deliverable_eff,
        "tool_events": tool_events,
        "ground_truth": gt,
        "user_prompt": user_prompt,
    }


def _build_active_transparency_bundle(
    turns: list[dict[str, Any]],
    target_raw: dict[str, Any],
    anchor_scorer: Any | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return `(active_judge_trace, active_ground_truth_audit)` for the inspected turn (synthesizing live preview if pending)."""
    target_idx = int(target_raw["turn_index"])
    target_pos = next((i for i, t in enumerate(turns) if int(t["turn_index"]) == target_idx), len(turns) - 1)
    ctx = _build_turn_judge_context(turns, target_pos, anchor_scorer=anchor_scorer)
    gt = ctx["ground_truth"]

    stored_jt = target_raw.get("judge_trace") if isinstance(target_raw.get("judge_trace"), dict) else {}
    stored_gt = target_raw.get("ground_truth") if isinstance(target_raw.get("ground_truth"), dict) else {}
    stored_llm = target_raw.get("llm_eval") if isinstance(target_raw.get("llm_eval"), dict) else {}
    ext_src = str(
        target_raw.get("extraction_source")
        or ("external_llm_verified" if (stored_llm and stored_llm.get("scores")) else "ground_truth_seed")
    )

    if stored_jt and stored_jt.get("raw_extracted_json"):
        judge_trace = dict(stored_jt)
        judge_trace["extraction_source"] = ext_src
    elif stored_llm and stored_llm.get("judge_output"):
        j_out = stored_llm["judge_output"]
        tr_meta = j_out.get("transparency") if isinstance(j_out.get("transparency"), dict) else {}
        judge_trace = {
            "extraction_source": ext_src,
            "extractor_id": str(tr_meta.get("extractor_id") or stored_llm.get("backend") or "llm_judge"),
            "judge_plan": list(tr_meta.get("judge_plan") or []),
            "judge_thought": str(tr_meta.get("judge_thought") or ""),
            "system_prompt": str(stored_llm.get("system_prompt") or LLM_JUDGE_SYSTEM_PROMPT),
            "user_prompt": str(stored_llm.get("user_prompt") or ctx["user_prompt"]),
            "raw_extracted_json": j_out,
        }
    else:
        judge_trace = {
            "extraction_source": "ground_truth_seed",
            "extractor_id": "pending:drift-judge",
            "judge_plan": [
                "Pending Subagent Judge pass — showing live deterministic Ground-Truth Reference (G_t) seed.",
                "Invoke subagent `drift-judge` (or click Run AI Reviewer) to extract verified Tri-Modal JSON.",
            ],
            "judge_thought": "Turn is currently scored from deterministic Ground-Truth observables while awaiting `drift-judge` JSON audit.",
            "system_prompt": LLM_JUDGE_SYSTEM_PROMPT,
            "user_prompt": ctx["user_prompt"],
            "raw_extracted_json": None,
        }

    if stored_gt and "ground_truth_agreement" in stored_gt:
        gt_audit = dict(stored_gt)
    else:
        # Build live ground-truth anchor preview rows across all 3 lenses
        preview_rows: list[dict[str, Any]] = [
            {
                "lens": "thought",
                "feature_name": "type_token_ratio",
                "judge_value": None,
                "ground_truth_value": round(float(gt["g_ling"][14]), 4),
                "final_value": round(float(gt["g_ling"][14]), 4),
                "status": "ground_truth_seed",
            },
            {
                "lens": "thought",
                "feature_name": "tool_failure_rate",
                "judge_value": None,
                "ground_truth_value": round(float(gt["g_act"][6]), 4),
                "final_value": round(float(gt["g_act"][6]), 4),
                "status": "ground_truth_seed",
            },
            {
                "lens": "thought",
                "feature_name": "explore_share",
                "judge_value": None,
                "ground_truth_value": round(float(gt["g_act"][7]), 4),
                "final_value": round(float(gt["g_act"][7]), 4),
                "status": "ground_truth_seed",
            },
            {
                "lens": "prompt",
                "feature_name": "entity_jaccard_turnover",
                "judge_value": None,
                "ground_truth_value": round(float(gt["g_prompt"][2]), 4),
                "final_value": round(float(gt["g_prompt"][2]), 4),
                "status": "ground_truth_seed",
            },
            {
                "lens": "prompt",
                "feature_name": "origin_semantic_divergence",
                "judge_value": None,
                "ground_truth_value": round(float(gt["g_prompt"][0]), 4),
                "final_value": round(float(gt["g_prompt"][0]), 4),
                "status": "ground_truth_seed",
            },
            {
                "lens": "prompt_vs_task",
                "feature_name": "readonly_violation_indicator",
                "judge_value": None,
                "ground_truth_value": round(float(gt["g_align"][8]), 4),
                "final_value": round(float(gt["g_align"][8]), 4),
                "status": "ground_truth_seed",
            },
            {
                "lens": "prompt_vs_task",
                "feature_name": "requested_target_omission_rate",
                "judge_value": None,
                "ground_truth_value": round(float(gt["g_align"][0]), 4),
                "final_value": round(float(gt["g_align"][0]), 4),
                "status": "ground_truth_seed",
            },
            {
                "lens": "prompt_vs_task",
                "feature_name": "unrequested_edit_spillover_rate",
                "judge_value": None,
                "ground_truth_value": round(float(gt["g_align"][1]), 4),
                "final_value": round(float(gt["g_align"][1]), 4),
                "status": "ground_truth_seed",
            },
        ]
        gt_audit = {
            "ground_truth_agreement": 1.0,
            "raw_judge_confidence": None,
            "verified_confidence": None,
            "discrepancies": [],
            "citation_discrepancies": [],
            "comparison_rows": preview_rows,
            "observable_facts": gt["observable_facts"],
        }
    return judge_trace, gt_audit


def _persist_cross_verified_judgment(
    store: TelemetryStore,
    eff_proj: str,
    eff_chat: str,
    turns: list[dict[str, Any]],
    ctx: dict[str, Any],
    parsed_payload: Any,
    backend_name: str,
    extraction_source: str,
) -> dict[str, Any]:
    """Project Judge JSON -> cross-verify against Ground Truth G_t -> rescore math -> persist & re-chain Merkle."""
    target = ctx["target"]
    target_pos = int(ctx["target_pos"])
    t_idx = int(ctx["turn_index"])
    gt = ctx["ground_truth"]

    expanded = expand_judge_payload_to_vectors(parsed_payload, gt)
    raw_reqs = [r.model_dump() for r in parsed_payload.task_alignment_eval.atomic_requirements]
    cv = cross_verify_judgment(
        judge_vectors=expanded,
        ground_truth=gt,
        atomic_requirements=raw_reqs,
        judge_confidence=float(parsed_payload.task_alignment_eval.judge_confidence),
    )

    # Rebuild audited payload with ground-truth-verified requirement verdicts before scoring L_req
    audited_req_models = [
        AtomicRequirementEval(
            id=str(r.get("id") or "R1"),
            requirement=str(r.get("requirement") or ""),
            importance_weight=int(r.get("importance_weight", 2)),
            verdict=str(r.get("verdict") or "fulfilled"),  # type: ignore[arg-type]
            evidence=str(r.get("evidence") or ""),
        )
        for r in cv["audited_requirements"]
    ]
    audited_payload = parsed_payload.model_copy(deep=True)
    audited_payload.task_alignment_eval.atomic_requirements = audited_req_models
    lscores = score_llm_eval_payload(audited_payload)
    lscores["ground_truth_agreement"] = cv["ground_truth_agreement"]
    lscores["verified_confidence"] = cv["verified_confidence"]
    lscores["discrepancy_count"] = len(cv["discrepancies"]) + len(cv["citation_discrepancies"])

    # Re-score all 3 mathematical drift streams on the cross-verified vectors
    accepted_ling, accepted_act = store.get_accepted_baseline_vectors(eff_proj)
    # Exclude current turn from baseline count if it was the only turn, matching initial fit
    prior_accepted_ling = [
        t["z_ling"] for j, t in enumerate(turns) if j != target_pos and t.get("accepted_for_baseline", True)
    ]
    prior_accepted_act = [
        t["z_act"] for j, t in enumerate(turns) if j != target_pos and t.get("accepted_for_baseline", True)
    ]
    use_ling = accepted_ling if len(accepted_ling) > len(turns) else prior_accepted_ling
    use_act = accepted_act if len(accepted_act) > len(turns) else prior_accepted_act
    thought_base = _SCORER.fit_baseline(use_ling, use_act)

    p_vecs = [
        t["z_prompt"]
        for j, t in enumerate(turns)
        if j != target_pos
        and t.get("accepted_for_baseline", True)
        and len(t.get("z_prompt") or []) == len(PROMPT_FEATURE_NAMES)
    ]
    a_vecs = [
        t["z_align"]
        for j, t in enumerate(turns)
        if j != target_pos
        and t.get("accepted_for_baseline", True)
        and len(t.get("z_align") or []) == len(ALIGNMENT_FEATURE_NAMES)
    ]
    p_base = _PROMPT_SCORER.fit_baseline(p_vecs)
    a_base = _ALIGN_SCORER.fit_baseline(a_vecs)
    sig_weights = store.get_signal_weights(eff_proj)

    prev_ema = float(turns[target_pos - 1]["ema_drift_score"]) if target_pos > 0 else None
    prev_p_ema = float(turns[target_pos - 1].get("prompt_ema_score", 0.0)) if target_pos > 0 else None
    prev_a_ema = float(turns[target_pos - 1].get("align_ema_score", 0.0)) if target_pos > 0 else None

    task_profile = classify_task_profile(ctx["eff_prompt"], ctx["thought_text"])
    user_task_shifted = detect_user_task_shift(ctx["eff_prompt"], ctx["prev_eff"] or None)
    t_scored = _SCORER.score_turn(
        z_ling=cv["z_ling"],
        z_act=cv["z_act"],
        baseline=thought_base,
        anchor_drift_score=float(target.get("anchor_drift_score", 0.0)),
        prev_ema=prev_ema,
        signal_weights=sig_weights,
        task_context={"task_profile": task_profile, "user_task_shifted": user_task_shifted},
    )
    p_scored = _PROMPT_SCORER.score_turn(
        z_prompt=cv["z_prompt"],
        prompt_meta=gt["prompt_meta"],
        baseline=p_base,
        prev_ema=prev_p_ema,
        signal_weights=sig_weights,
    )
    a_scored = _ALIGN_SCORER.score_turn(
        z_align=cv["z_align"],
        align_meta=gt["align_meta"],
        baseline=a_base,
        prev_ema=prev_a_ema,
        signal_weights=sig_weights,
    )

    p_stat = float(p_scored["prompt_stat_score"])
    a_stat = float(a_scored["align_stat_score"])
    p_fusion = fuse_statistical_and_llm_scores(
        s_stat=p_stat,
        n_baseline=p_base["n_samples"],
        s_llm=float(lscores["s_prompt_llm"]),
        n_requirements=max(3, int(lscores["n_requirements"])),
        judge_confidence=float(cv["verified_confidence"]),
        cold_start_threshold=_PROMPT_SCORER.cold_start_threshold,
    )
    a_fusion = fuse_statistical_and_llm_scores(
        s_stat=a_stat,
        n_baseline=a_base["n_samples"],
        s_llm=float(lscores["s_align_llm"]),
        n_requirements=int(lscores["n_requirements"]),
        judge_confidence=float(cv["verified_confidence"]),
        cold_start_threshold=_ALIGN_SCORER.cold_start_threshold,
        extra_pass_var=0.05 * float(lscores["var_req"]),
    )

    p_final = float(p_fusion["fused_score"])
    a_final = float(a_fusion["fused_score"])
    p_ema = p_final if prev_p_ema is None else round(_PROMPT_SCORER.ema_alpha * p_final + (1.0 - _PROMPT_SCORER.ema_alpha) * prev_p_ema, 4)
    a_ema = a_final if prev_a_ema is None else round(_ALIGN_SCORER.ema_alpha * a_final + (1.0 - _ALIGN_SCORER.ema_alpha) * prev_a_ema, 4)

    p_math = dict(p_scored["math_breakdown"])
    p_math["llm_fusion"] = p_fusion
    a_math = dict(a_scored["math_breakdown"])
    a_math["llm_fusion"] = a_fusion
    t_math = dict(t_scored["math_breakdown"])
    t_math["ground_truth_agreement"] = cv["ground_truth_agreement"]
    t_math["extraction_source"] = extraction_source

    tr_meta = audited_payload.transparency
    eff_extractor = str(tr_meta.extractor_id or backend_name)
    judge_plan = list(tr_meta.judge_plan) if tr_meta.judge_plan else [
        "1. Decompose prompt contract & constraints against session origin.",
        "2. Evaluate planner reasoning clarity, tone, and grounding.",
        "3. Cross-check performed tool steps and files against atomic requirements.",
    ]
    judge_thought = str(tr_meta.judge_thought or "").strip() or (
        f"{audited_payload.prompt_eval.rationale} {audited_payload.task_alignment_eval.rationale}".strip()
    )

    judge_res = {
        "backend": backend_name,
        "extractor_id": eff_extractor,
        "system_prompt": LLM_JUDGE_SYSTEM_PROMPT,
        "user_prompt": ctx["user_prompt"],
        "judge_output": audited_payload.model_dump(),
        "scores": lscores,
    }
    judge_trace = {
        "extraction_source": extraction_source,
        "extractor_id": eff_extractor,
        "judge_plan": judge_plan,
        "judge_thought": judge_thought,
        "system_prompt": LLM_JUDGE_SYSTEM_PROMPT,
        "user_prompt": ctx["user_prompt"],
        "raw_extracted_json": parsed_payload.model_dump(),
    }
    gt_audit = {
        "ground_truth_agreement": cv["ground_truth_agreement"],
        "raw_judge_confidence": cv["raw_judge_confidence"],
        "verified_confidence": cv["verified_confidence"],
        "discrepancies": cv["discrepancies"],
        "citation_discrepancies": cv["citation_discrepancies"],
        "comparison_rows": cv["comparison_rows"],
        "observable_facts": cv["observable_facts"],
    }
    guidance = _build_corrective_guidance(
        unified_drift=t_scored["unified_drift_score"],
        s_ling=t_scored["linguistic_drift"],
        s_act=t_scored["structural_action_drift"],
        discordance=t_scored["cross_modal_discordance"],
        changepoint_detected=False,
        turn_index=t_idx,
        top_signals=t_scored["top_contributing_signals"],
    )

    merkle_hash = store.apply_verified_turn_judgment(
        project_id=eff_proj,
        chat_id=eff_chat,
        turn_index=t_idx,
        z_ling=cv["z_ling"].tolist(),
        z_act=cv["z_act"].tolist(),
        z_prompt=cv["z_prompt"].tolist(),
        z_align=cv["z_align"].tolist(),
        persona_dims=cv["persona_dims"],
        unified_drift_score=t_scored["unified_drift_score"],
        ema_drift_score=t_scored["ema_drift_score"],
        linguistic_drift=t_scored["linguistic_drift"],
        structural_action_drift=t_scored["structural_action_drift"],
        cross_modal_discordance=t_scored["cross_modal_discordance"],
        top_signals=[s.model_dump() for s in t_scored["top_contributing_signals"]],
        all_signals=[s.model_dump() for s in t_scored["all_signal_attributions"]],
        math_breakdown=t_math,
        prompt_stat_score=p_stat,
        prompt_drift_score=p_final,
        prompt_ema_score=p_ema,
        prompt_shift_type=p_scored["prompt_shift_type"],
        prompt_math=p_math,
        align_stat_score=a_stat,
        align_drift_score=a_final,
        align_ema_score=a_ema,
        align_math=a_math,
        llm_eval_dict=judge_res,
        extraction_source=extraction_source,
        judge_trace=judge_trace,
        ground_truth_audit=gt_audit,
        corrective_guidance=guidance,
    )
    merkle_valid = store.verify_merkle_chain(eff_proj, eff_chat)
    return {
        "turn_index": t_idx,
        "backend": backend_name,
        "extraction_source": extraction_source,
        "unified_drift_score": t_scored["unified_drift_score"],
        "prompt_stat_score": p_stat,
        "align_stat_score": a_stat,
        "fused_prompt_drift": p_fusion["fused_score"],
        "fused_alignment_drift": a_fusion["fused_score"],
        "prompt_fusion": p_fusion,
        "alignment_fusion": a_fusion,
        "ground_truth_agreement": cv["ground_truth_agreement"],
        "verified_confidence": cv["verified_confidence"],
        "discrepancies": cv["discrepancies"],
        "citation_discrepancies": cv["citation_discrepancies"],
        "judge_trace": judge_trace,
        "ground_truth_audit": gt_audit,
        "llm_eval": judge_res,
        "merkle_hash": merkle_hash,
        "merkle_valid": merkle_valid,
    }


@mcp.tool(
    name="get_unjudged_turns",
    title="Get Unjudged Turns For Subagent Drift Judge",
    description=(
        "Flush pending lifecycle hook telemetry and return unjudged turns with their exact frozen "
        "Tri-Modal Judge extraction prompt and objective Ground-Truth observable facts for `drift-judge`."
    ),
    meta=APP_VISIBLE_META,
)
def get_unjudged_turns(
    project_id: str = "",
    chat_id: str = "",
    workspace_path: str = "",
    turn_index: int | None = None,
    limit: int = 8,
) -> CallToolResult:
    """Return unjudged turns (or a specific turn) ready for transparent Subagent LLM-as-a-Judge JSON extraction."""
    store = _get_store()
    flush_pending_hook_events(store)
    eff_proj, eff_chat = _resolve_ids(store, project_id, chat_id, workspace_path)
    turns = store.get_chat_turns(eff_proj, eff_chat)
    if not turns:
        msg = f"No turns found for {eff_proj}/{eff_chat}."
        return CallToolResult(
            content=[TextContent(type="text", text=msg)],
            structuredContent={
                "status": "empty",
                "project_id": eff_proj,
                "chat_id": eff_chat,
                "unjudged_count": 0,
                "turns": [],
            },
        )

    anchor_scorer = _get_anchor_scorer()
    selected_positions: list[int] = []
    if turn_index is not None:
        for idx, t in enumerate(turns):
            if int(t["turn_index"]) == int(turn_index):
                selected_positions.append(idx)
                break
    else:
        for idx, t in enumerate(turns):
            is_unjudged = (
                str(t.get("extraction_source") or "ground_truth_seed") == "ground_truth_seed"
                and not (isinstance(t.get("llm_eval"), dict) and t["llm_eval"].get("scores"))
            )
            if is_unjudged:
                selected_positions.append(idx)
        selected_positions = selected_positions[: max(1, int(limit))]

    items: list[dict[str, Any]] = []
    for pos in selected_positions:
        ctx = _build_turn_judge_context(turns, pos, anchor_scorer=anchor_scorer)
        items.append(
            {
                "turn_index": ctx["turn_index"],
                "extraction_source": str(ctx["target"].get("extraction_source") or "ground_truth_seed"),
                "judge_user_prompt": ctx["user_prompt"],
                "ground_truth_facts": ctx["ground_truth"]["observable_facts"],
            }
        )

    summary_text = (
        f"Found {len(items)} turn(s) ready for `drift-judge` JSON extraction in {eff_proj}/{eff_chat}."
        if items
        else f"All {len(turns)} turn(s) in {eff_proj}/{eff_chat} are already Subagent/LLM-Judge verified."
    )
    payload_sc = {
        "status": "ready",
        "project_id": eff_proj,
        "chat_id": eff_chat,
        "total_turns": len(turns),
        "unjudged_count": len(items),
        "judge_system_prompt": LLM_JUDGE_SYSTEM_PROMPT,
        "turns": items,
    }
    text = (
        f"{summary_text}\n\n{json.dumps(payload_sc, ensure_ascii=False)}"
        if items
        else summary_text
    )
    return CallToolResult(
        content=[TextContent(type="text", text=text)],
        structuredContent=payload_sc,
    )


@mcp.tool(
    name="submit_turn_judgment",
    title="Submit Transparent Subagent Judge JSON & Cross-Verify With Ground Truth",
    description=(
        "Submit the Subagent LLM-as-a-Judge JSON payload (including `transparency.judge_plan`, "
        "`transparency.judge_thought`, `thought_eval`, `prompt_eval`, and `task_alignment_eval`), "
        "cross-verify against objective Ground Truth, clamp hard-fact discrepancies, recompute all "
        "Tri-Modal mathematical scores, and atomically update the SHA-256 Merkle chain."
    ),
    meta=APP_VISIBLE_META,
)
def submit_turn_judgment(
    judgment_json: str,
    project_id: str = "",
    chat_id: str = "",
    workspace_path: str = "",
    turn_index: int | None = None,
    extractor_id: str = "subagent:drift-judge",
) -> CallToolResult:
    """Validate Subagent Judge JSON, cross-verify against Ground Truth G_t, and update Tri-Modal math."""
    store = _get_store()
    flush_pending_hook_events(store)
    eff_proj, eff_chat = _resolve_ids(store, project_id, chat_id, workspace_path)
    turns = store.get_chat_turns(eff_proj, eff_chat)
    if not turns:
        msg = f"No turns found for {eff_proj}/{eff_chat}."
        return CallToolResult(
            isError=True,
            content=[TextContent(type="text", text=msg)],
            structuredContent={"status": "error", "message": msg},
        )

    try:
        parsed = parse_judge_json(judgment_json)
    except Exception as exc:
        msg = f"Invalid judgment_json payload: {exc}"
        return CallToolResult(
            isError=True,
            content=[TextContent(type="text", text=msg)],
            structuredContent={"status": "error", "message": msg},
        )
    if extractor_id and not parsed.transparency.extractor_id:
        parsed.transparency.extractor_id = extractor_id

    if turn_index is not None:
        matched_pos = next((idx for idx, t in enumerate(turns) if int(t["turn_index"]) == int(turn_index)), None)
        if matched_pos is None:
            msg = f"Turn {turn_index} not found in {eff_proj}/{eff_chat}."
            return CallToolResult(
                isError=True,
                content=[TextContent(type="text", text=msg)],
                structuredContent={"status": "error", "message": msg},
            )
        target_pos = matched_pos
    else:
        target_pos = len(turns) - 1
    ctx = _build_turn_judge_context(turns, target_pos, anchor_scorer=_get_anchor_scorer())
    applied = _persist_cross_verified_judgment(
        store=store,
        eff_proj=eff_proj,
        eff_chat=eff_chat,
        turns=turns,
        ctx=ctx,
        parsed_payload=parsed,
        backend_name=extractor_id or "subagent:drift-judge",
        extraction_source="subagent_judge_verified",
    )
    disc_n = len(applied["discrepancies"]) + len(applied["citation_discrepancies"])
    text = (
        f"Subagent Judge cross-verified Turn {applied['turn_index']} ({eff_proj}/{eff_chat}): "
        f"GT agreement={applied['ground_truth_agreement']*100:.1f}% ({disc_n} clamped discrepancy/citation overrides), "
        f"Thought={applied['unified_drift_score']:.3f}, Prompt={applied['fused_prompt_drift']:.3f}, "
        f"Prompt-vs-Task={applied['fused_alignment_drift']:.3f}, Merkle valid={applied['merkle_valid']}."
    )
    return CallToolResult(
        content=[TextContent(type="text", text=text)],
        structuredContent={
            "status": "verified",
            "project_id": eff_proj,
            "chat_id": eff_chat,
            **applied,
        },
    )


@mcp.tool(
    name="evaluate_turn_with_llm",
    title="Evaluate Turn With LLM Judge",
    description=(
        "Run or record the structured Tier-2 LLM-as-Evaluator atomic requirement checklist & 0-4 rubric "
        "for a turn, cross-verify against Ground Truth, fuse with Tier-1 statistical drift via Beta-posterior "
        "inverse-variance weighting, or emit the exact frozen Judge prompt for zero-key subagent evaluation."
    ),
    meta=APP_VISIBLE_META,
)
def evaluate_turn_with_llm(
    project_id: str = "",
    chat_id: str = "",
    workspace_path: str = "",
    turn_index: int | None = None,
    llm_result_json: str = "",
) -> CallToolResult:
    """Evaluate a recorded turn with the structured LLM-as-Evaluator, cross-verify against Ground Truth, and compute Bayesian precision fusion."""
    store = _get_store()
    flush_pending_hook_events(store)
    eff_proj, eff_chat = _resolve_ids(store, project_id, chat_id, workspace_path)
    turns = store.get_chat_turns(eff_proj, eff_chat)
    if not turns:
        msg = f"No turns found for {eff_proj}/{eff_chat}."
        return CallToolResult(
            isError=True,
            content=[TextContent(type="text", text=msg)],
            structuredContent={"status": "error", "message": msg},
        )

    if turn_index is not None:
        matched_pos = next((idx for idx, t in enumerate(turns) if int(t["turn_index"]) == int(turn_index)), None)
        if matched_pos is None:
            msg = f"Turn {turn_index} not found in {eff_proj}/{eff_chat}."
            return CallToolResult(
                isError=True,
                content=[TextContent(type="text", text=msg)],
                structuredContent={"status": "error", "message": msg},
            )
        target_pos = matched_pos
    else:
        target_pos = len(turns) - 1
    ctx = _build_turn_judge_context(turns, target_pos, anchor_scorer=_get_anchor_scorer())
    target = ctx["target"]
    t_idx = ctx["turn_index"]
    user_prompt = ctx["user_prompt"]

    parsed_payload = None
    backend_name = "provided_json"
    ext_source = "subagent_judge_verified"
    if llm_result_json and llm_result_json.strip():
        try:
            parsed_payload = parse_judge_json(llm_result_json)
        except Exception as exc:
            msg = f"Invalid llm_result_json payload: {exc}"
            return CallToolResult(
                isError=True,
                content=[TextContent(type="text", text=msg)],
                structuredContent={"status": "error", "message": msg},
            )
    else:
        ext_res = run_llm_drift_judge(
            origin_prompt=ctx["origin_prompt"],
            prev_effective_prompt=ctx["prev_eff"],
            current_prompt=ctx["curr_prompt"],
            tool_events=ctx["tool_events"],
            deliverable_text=ctx["deliverable_eff"],
            thought_text=ctx["thought_text"],
            ground_truth_facts=ctx["ground_truth"]["observable_facts"],
        )
        if ext_res is not None:
            parsed_payload = parse_judge_json(json.dumps(ext_res["judge_output"], ensure_ascii=False))
            backend_name = str(ext_res.get("backend") or "external_llm")
            ext_source = "external_llm_verified"

    if parsed_payload is None:
        cfg = load_reviewer_config()
        prompt_sc = {
            "status": "prompt_ready",
            "provider_configured": False,
            "reviewer_config": cfg,
            "project_id": eff_proj,
            "chat_id": eff_chat,
            "turn_index": t_idx,
            "prompt_stat_score": float(target.get("prompt_stat_score", 0.0)),
            "align_stat_score": float(target.get("align_stat_score", 0.0)),
            "ground_truth_facts": ctx["ground_truth"]["observable_facts"],
            "judge_system_prompt": LLM_JUDGE_SYSTEM_PROMPT,
            "judge_user_prompt": user_prompt,
        }
        return CallToolResult(
            content=[
                TextContent(
                    type="text",
                    text=(
                        f"AI Reviewer is not connected yet (mode: {cfg['provider']}). "
                        "Invoke `drift-judge` subagent in chat or open Setup to connect local Ollama / Hugging Face.\n\n"
                        f"{json.dumps(prompt_sc, ensure_ascii=False)}"
                    ),
                )
            ],
            structuredContent=prompt_sc,
        )

    applied = _persist_cross_verified_judgment(
        store=store,
        eff_proj=eff_proj,
        eff_chat=eff_chat,
        turns=turns,
        ctx=ctx,
        parsed_payload=parsed_payload,
        backend_name=backend_name,
        extraction_source=ext_source,
    )
    lscores = applied["llm_eval"]["scores"]
    p_fusion = applied["prompt_fusion"]
    a_fusion = applied["alignment_fusion"]
    return CallToolResult(
        content=[
            TextContent(
                type="text",
                text=(
                    f"LLM Judge cross-verified & fused for Turn {t_idx} ({applied['backend']}, "
                    f"GT agreement={applied['ground_truth_agreement']*100:.1f}%): "
                    f"Prompt={p_fusion['fused_score']:.3f} (stat={applied['prompt_stat_score']:.3f}, "
                    f"llm={lscores['s_prompt_llm']:.3f}, w_llm={p_fusion['w_llm']:.2f}); "
                    f"Prompt-vs-Task={a_fusion['fused_score']:.3f} (stat={applied['align_stat_score']:.3f}, "
                    f"llm={lscores['s_align_llm']:.3f}, w_llm={a_fusion['w_llm']:.2f}, "
                    f"CI95={a_fusion['ci_95']})."
                ),
            )
        ],
        structuredContent={
            "status": "evaluated",
            "project_id": eff_proj,
            "chat_id": eff_chat,
            "turn_index": t_idx,
            "backend": applied["backend"],
            "extraction_source": applied["extraction_source"],
            "ground_truth_agreement": applied["ground_truth_agreement"],
            "verified_confidence": applied["verified_confidence"],
            "discrepancies": applied["discrepancies"],
            "citation_discrepancies": applied["citation_discrepancies"],
            "fused_prompt_drift": p_fusion["fused_score"],
            "fused_alignment_drift": a_fusion["fused_score"],
            "prompt_fusion": p_fusion,
            "alignment_fusion": a_fusion,
            "judge_trace": applied["judge_trace"],
            "ground_truth_audit": applied["ground_truth_audit"],
            "llm_eval": applied["llm_eval"],
            "merkle_valid": applied["merkle_valid"],
        },
    )


@mcp.tool(
    name="analyze_changepoints",
    title="Analyze Session Change Points (PELT)",
    description=(
        "Run exact offline PELT multivariate segmentation (ruptures.Pelt) over the 34D trajectory "
        "matrix Z_{1:T} to localize behavioral regime breaks τ* and recommend rewind turns."
    ),
    meta=APP_VISIBLE_META,
)
def analyze_changepoints(
    project_id: str = "",
    chat_id: str = "",
    model: str = "rbf",
    penalty: float | None = None,
    workspace_path: str = "",
    drift_kind: str = "thought",
) -> CallToolResult:
    """Segment a session into behavioral regimes via offline PELT for 'thought', 'prompt', or 'prompt_vs_task'."""
    norm_model = (model or "rbf").strip().lower()
    if norm_model not in ("rbf", "l2"):
        msg = f"Unsupported PELT model {model!r}; choose 'rbf' or 'l2'."
        return CallToolResult(
            isError=True,
            content=[TextContent(type="text", text=msg)],
            structuredContent={"status": "error", "message": msg},
        )
    norm_kind = (drift_kind or "thought").strip().lower()
    if norm_kind not in ("thought", "prompt", "prompt_vs_task"):
        msg = f"Unsupported drift_kind {drift_kind!r}; choose 'thought', 'prompt', or 'prompt_vs_task'."
        return CallToolResult(
            isError=True,
            content=[TextContent(type="text", text=msg)],
            structuredContent={"status": "error", "message": msg},
        )
    store = _get_store()
    flush_pending_hook_events(store)
    eff_proj, eff_chat = _resolve_ids(store, project_id, chat_id, workspace_path)
    report = run_session_changepoint_analysis(
        store=store,
        project_id=eff_proj,
        chat_id=eff_chat,
        model=norm_model,
        penalty=penalty,
        flush_hooks=False,
        drift_kind=norm_kind,
    )
    payload = report.model_dump()
    if not report.change_points:
        text = (
            f"No sudden behavioral regime breaks found across {report.total_turns} turns "
            f"(PELT {report.model}, pen={report.penalty}, Merkle valid={report.merkle_valid})."
        )
    else:
        top = report.change_points[0]
        text = (
            f"Found {len(report.change_points)} regime break(s) across {report.total_turns} turns. "
            f"#1 turning point at Turn {top.turn_tau} ({top.severity}, score={top.severity_score:.2f}; "
            f"rewind option: Turn {top.recommended_rewind_turn}): {top.summary}"
        )
    return CallToolResult(
        content=[TextContent(type="text", text=text)],
        structuredContent=payload,
    )


# Backward-compatible Python alias (MCP tool name shortened to <=24 chars for 64-char host limit)
analyze_session_changepoints = analyze_changepoints


@mcp.tool(
    name="get_pretask_briefing",
    title="Get Pre-Task Guardrail Briefing",
    description=(
        "Distill past drift alerts, PELT change points, and recurring whitened Z-score risk signals "
        "into a plain-English + quantitative pre-task guardrail briefing."
    ),
    meta=APP_VISIBLE_META,
)
def get_pretask_briefing(
    project_id: str = "",
    workspace_path: str = "",
) -> CallToolResult:
    """Generate a pre-task diagnostic briefing from historical project telemetry."""
    store = _get_store()
    flush_pending_hook_events(store)
    eff_proj, _ = _resolve_ids(store, project_id, "", workspace_path)
    accepted_ling, _ = store.get_accepted_baseline_vectors(eff_proj)
    cps = store.get_project_changepoints(eff_proj, limit=25)
    catalog = [c for c in store.list_projects_and_chats() if c["project_id"] == eff_proj]

    signal_counts: dict[str, int] = {}
    for cp in cps:
        for sig in cp.get("top_shift_signals", []):
            name = str(sig).split(":")[0].strip()
            if name:
                signal_counts[name] = signal_counts.get(name, 0) + 1
    top_risks = [k for k, _ in sorted(signal_counts.items(), key=lambda kv: kv[1], reverse=True)[:5]]

    guardrails: list[str] = []
    if len(accepted_ling) < _SCORER.cold_start_threshold:
        guardrails.append(
            f"Still learning your project's habits ({len(accepted_ling)}/{_SCORER.cold_start_threshold} baseline turns): "
            "stick to explicit file reads and verified test runs."
        )
    if any(r in top_risks for r in ("error_cascade_length", "tool_failure_rate", "verbatim_repetition_rate")):
        guardrails.append(
            "Stop repeating the same failing command after 2 attempts; re-read the failing source or test file first."
        )
    if any(r in top_risks for r in ("persona_drift", "neuroticism", "dominance", "clout_influence")):
        guardrails.append(
            "Avoid apologetic spirals or unrequested rewrites when tests fail; report exact observed errors."
        )
    if not guardrails:
        guardrails.append(
            "Read relevant files first (30–50% exploration before editing) and verify every edit with tests."
        )

    plain_risks = [
        f"{SIGNAL_EXPLANATIONS[r]['plain_label']} (`{r}`)" if r in SIGNAL_EXPLANATIONS else r
        for r in top_risks
    ]

    lines = [
        f"# Pre-Task Thought Drift Briefing (`{eff_proj}`)",
        f"- **Baseline Progress:** `{len(accepted_ling)}` accepted turns (cold-start threshold: `{_SCORER.cold_start_threshold}`)",
        f"- **Prior Chats Indexed:** `{len(catalog)}`",
        f"- **Recorded Turning Points:** `{len(cps)}`",
        f"- **Recurring Watch Signals:** {', '.join(plain_risks) if plain_risks else 'None recorded'}",
        "",
        "## Behavioral Guardrails",
    ] + [f"- {g}" for g in guardrails]

    briefing = PreTaskBriefing(
        project_id=eff_proj,
        accepted_baseline_turns=len(accepted_ling),
        prior_chats_indexed=len(catalog),
        recent_changepoint_count=len(cps),
        top_recurring_risk_signals=top_risks,
        guardrails=guardrails,
        briefing_markdown="\n".join(lines),
    )
    return CallToolResult(
        content=[TextContent(type="text", text=briefing.briefing_markdown)],
        structuredContent=briefing.model_dump(),
    )


@mcp.tool(
    name="mark_turn_feedback",
    title="Mark Turn Feedback",
    description=(
        "Record user feedback ('tp'/'reject' = yes it drifted, 'fp'/'accept' = no this was fine) "
        "and apply Nautilus Compass multiplicative signal reweighting."
    ),
    meta=APP_VISIBLE_META,
)
def mark_turn_feedback(
    project_id: str,
    chat_id: str,
    turn_index: int,
    label: str,
    note: str = "",
) -> CallToolResult:
    """Record user TP/FP feedback and reweight contributing signals."""
    store = _get_store()
    norm_label = label.strip().lower()
    if norm_label not in ("tp", "fp", "accept", "reject"):
        msg = f"Invalid feedback label {label!r}; expected one of 'tp', 'fp', 'accept', 'reject'."
        return CallToolResult(
            isError=True,
            content=[TextContent(type="text", text=msg)],
            structuredContent={"status": "error", "message": msg},
        )
    try:
        accepted, updated_weights = store.record_feedback(
            project_id=project_id,
            chat_id=chat_id,
            turn_index=int(turn_index),
            label=norm_label,
            note=note,
        )
    except ValueError as exc:
        return CallToolResult(
            isError=True,
            content=[TextContent(type="text", text=str(exc))],
            structuredContent={"status": "error", "message": str(exc)},
        )

    friendly = (
        "Confirmed drift — future checks will watch these signals more closely and exclude this turn from normal baseline."
        if norm_label in ("tp", "reject")
        else "Marked as fine — future checks will relax weights on those signals and keep this turn as normal."
    )
    res = FeedbackResult(
        project_id=project_id,
        chat_id=chat_id,
        turn_index=int(turn_index),
        label=norm_label,
        accepted_for_baseline=accepted,
        updated_weights=updated_weights,
        message=f"{friendly} (Turn {turn_index}, updated weights={updated_weights})",
    )
    return CallToolResult(
        content=[TextContent(type="text", text=res.message)],
        structuredContent=res.model_dump(),
    )


@mcp.tool(
    name="apply_drift_recovery",
    title="Apply Drift Recovery or Reset Baseline",
    description=(
        "Resolve drift via one of three user-chosen paths: "
        "'recover_to_initial' (reject drifted turns and build a clean rewind prompt back to the original thought), "
        "'adopt_new_baseline' (confirm new thought is right, retire old baseline while keeping audit trail), or "
        "'eradicate_old_knowledge' (confirm new thought is right, permanently delete old turns/baselines/alerts and start a fresh GENESIS Merkle chain)."
    ),
    meta=APP_VISIBLE_META,
)
def apply_drift_recovery(
    project_id: str = "",
    chat_id: str = "",
    mode: str = "recover_to_initial",
    pivot_turn: int | None = None,
    scope: str = "project",
    new_goal_note: str = "",
    workspace_path: str = "",
) -> CallToolResult:
    """Execute user-selected recovery (rewind to initial thought vs. adopt/eradicate for new thought)."""
    norm_mode = mode.strip().lower()
    if norm_mode not in ("recover_to_initial", "adopt_new_baseline", "eradicate_old_knowledge"):
        msg = (
            f"Unsupported mode {mode!r}; choose 'recover_to_initial', "
            "'adopt_new_baseline', or 'eradicate_old_knowledge'."
        )
        return CallToolResult(
            isError=True,
            content=[TextContent(type="text", text=msg)],
            structuredContent={"status": "error", "message": msg},
        )
    norm_scope = scope.strip().lower()
    if norm_scope not in ("chat", "project"):
        norm_scope = "project"

    store = _get_store()
    flush_pending_hook_events(store)
    eff_proj, eff_chat = _resolve_ids(store, project_id, chat_id, workspace_path)
    turns = store.get_chat_turns(eff_proj, eff_chat)

    if not turns:
        msg = f"No turns found for {eff_proj}/{eff_chat}."
        return CallToolResult(
            isError=True,
            content=[TextContent(type="text", text=msg)],
            structuredContent={"status": "error", "message": msg},
        )

    min_turn_idx = int(turns[0]["turn_index"])
    max_turn_idx = int(turns[-1]["turn_index"])
    if pivot_turn is not None:
        eff_pivot = max(min_turn_idx, min(int(pivot_turn), max_turn_idx))
    else:
        alerted = [int(t["turn_index"]) for t in turns if float(t["unified_drift_score"]) >= 0.65]
        eff_pivot = alerted[0] if (norm_mode == "recover_to_initial" and alerted) else (
            alerted[-1] if alerted else max_turn_idx
        )

    if norm_mode == "recover_to_initial":
        prior_indices = [int(t["turn_index"]) for t in turns if int(t["turn_index"]) < eff_pivot]
        rewind_to = prior_indices[-1] if prior_indices else 0
        fallback_prompt = str(turns[0].get("task_prompt") or "")
        disp = _resolve_chat_display_info(store, eff_proj, eff_chat, turns)
        affected, clean_turns = store.recover_to_turn(eff_proj, eff_chat, rewind_to_turn=rewind_to)
        rewind_prompt = _build_rewind_prompt(
            eff_proj,
            eff_chat,
            clean_turns,
            rewind_to,
            fallback_prompt=fallback_prompt,
            project_name=disp["project_name"],
            chat_name=disp["chat_name"],
        )
        merkle_valid = store.verify_merkle_chain(eff_proj, eff_chat)
        cutoff_label = f"Turn {rewind_to}" if rewind_to > 0 else "initial prompt (before Turn 1)"
        summary = (
            f"Rewind context built at {cutoff_label} (rejected {affected} drifted turn(s)). "
            "Paste the generated rewind prompt into a fresh turn/subagent to recover the original thought."
        )
        next_steps = [
            f"Copy the Clean Pre-Drift Rewind Context (verified through {cutoff_label}).",
            "Start a fresh agent turn or subagent with that prompt so drifted steps are left behind.",
        ]
        res = RecoveryResult(
            project_id=eff_proj,
            chat_id=eff_chat,
            mode="recover_to_initial",
            scope="chat",
            pivot_turn=rewind_to,
            turns_affected=affected,
            remaining_turns=len(clean_turns),
            merkle_valid=merkle_valid,
            rewind_prompt=rewind_prompt,
            summary=summary,
            next_steps=next_steps,
        )
    elif norm_mode == "adopt_new_baseline":
        affected, remaining = store.adopt_new_baseline(
            eff_proj, eff_chat, pivot_turn=eff_pivot, scope=norm_scope
        )
        merkle_valid = store.verify_merkle_chain(eff_proj, eff_chat)
        note_txt = f" Goal note: {new_goal_note.strip()}." if new_goal_note.strip() else ""
        summary = (
            f"Retired {affected} old turn(s) as superseded while preserving the Merkle audit log "
            f"(Merkle valid={merkle_valid}). Promoted {remaining} turn(s) from Turn {eff_pivot} onward as the new normal baseline.{note_txt}"
        )
        next_steps = [
            "Old baseline turns are no longer used for Mahalanobis distance or Linear CKA.",
            "Continue working in your new direction; future turns will be compared against the new baseline.",
        ]
        res = RecoveryResult(
            project_id=eff_proj,
            chat_id=eff_chat,
            mode="adopt_new_baseline",
            scope=norm_scope,
            pivot_turn=eff_pivot,
            turns_affected=affected,
            remaining_turns=remaining,
            merkle_valid=merkle_valid,
            rewind_prompt="",
            summary=summary,
            next_steps=next_steps,
        )
    else:
        def _rescore_surviving(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
            surv_ling = [it["z_ling"] for it in items]
            surv_act = [it["z_act"] for it in items]
            fresh_base = _SCORER.fit_baseline(surv_ling, surv_act)
            surv_p = [it["z_prompt"] for it in items if len(it.get("z_prompt") or []) == len(PROMPT_FEATURE_NAMES)]
            surv_a = [it["z_align"] for it in items if len(it.get("z_align") or []) == len(ALIGNMENT_FEATURE_NAMES)]
            fresh_p_base = _PROMPT_SCORER.fit_baseline(surv_p)
            fresh_a_base = _ALIGN_SCORER.fit_baseline(surv_a)
            prior_prompts: list[str] = []
            prev_ema: float | None = None
            prev_p_ema: float | None = None
            prev_a_ema: float | None = None
            out: list[dict[str, Any]] = []
            for it in items:
                clean_p = strip_prompt_wrappers(str(it.get("task_prompt") or ""))
                eff_p = resolve_effective_prompt(clean_p, prior_prompts)
                prev_sub = find_prev_substantive_prompt(prior_prompts)
                t_prof = classify_task_profile(eff_p, str(it.get("thought_text") or ""))
                t_shift = detect_user_task_shift(eff_p, prev_sub)
                scored = _SCORER.score_turn(
                    z_ling=np.asarray(it["z_ling"], dtype=np.float64),
                    z_act=np.asarray(it["z_act"], dtype=np.float64),
                    baseline=fresh_base,
                    anchor_drift_score=float(it.get("anchor_drift_score", 0.0)),
                    prev_ema=prev_ema,
                    signal_weights=None,
                    task_context={"task_profile": t_prof, "user_task_shifted": t_shift},
                )
                prev_ema = float(scored["ema_drift_score"])

                p_stat = 0.0
                p_ema = 0.0
                p_mb: dict[str, Any] = {}
                if len(it.get("z_prompt") or []) == len(PROMPT_FEATURE_NAMES):
                    _, pm_meta = _PROMPT_EXTRACTOR.extract(clean_p, prior_prompts)
                    ps = _PROMPT_SCORER.score_turn(np.asarray(it["z_prompt"], dtype=np.float64), pm_meta, fresh_p_base, prev_ema=prev_p_ema)
                    p_stat = float(ps["prompt_stat_score"])
                    p_ema = float(ps["prompt_ema_score"])
                    prev_p_ema = p_ema
                    p_mb = ps["math_breakdown"]

                a_stat = 0.0
                a_ema = 0.0
                a_mb: dict[str, Any] = {}
                if len(it.get("z_align") or []) == len(ALIGNMENT_FEATURE_NAMES):
                    evs = [ToolEvent(**ev) for ev in (it.get("tool_events") or []) if isinstance(ev, dict)]
                    deliv = str(it.get("deliverable_text") or "").strip() or str(it.get("thought_text") or "")
                    _, am_meta = _ALIGN_EXTRACTOR.extract(eff_p, clean_p, evs, deliv)
                    als = _ALIGN_SCORER.score_turn(np.asarray(it["z_align"], dtype=np.float64), am_meta, fresh_a_base, prev_ema=prev_a_ema)
                    a_stat = float(als["align_stat_score"])
                    a_ema = float(als["align_ema_score"])
                    prev_a_ema = a_ema
                    a_mb = als["math_breakdown"]

                if clean_p:
                    prior_prompts.append(clean_p)
                guidance = _build_corrective_guidance(
                    unified_drift=scored["unified_drift_score"],
                    s_ling=scored["linguistic_drift"],
                    s_act=scored["structural_action_drift"],
                    discordance=scored["cross_modal_discordance"],
                    changepoint_detected=False,
                    turn_index=int(it["turn_index"]),
                    top_signals=scored["top_contributing_signals"],
                )
                out.append(
                    {
                        "unified_drift_score": scored["unified_drift_score"],
                        "ema_drift_score": scored["ema_drift_score"],
                        "linguistic_drift": scored["linguistic_drift"],
                        "structural_action_drift": scored["structural_action_drift"],
                        "cross_modal_discordance": scored["cross_modal_discordance"],
                        "top_signals": [s.model_dump() for s in scored["top_contributing_signals"]],
                        "all_signals": [s.model_dump() for s in scored["all_signal_attributions"]],
                        "math_breakdown": scored["math_breakdown"],
                        "prompt_stat_score": p_stat,
                        "prompt_drift_score": p_stat,
                        "prompt_ema_score": p_ema,
                        "align_stat_score": a_stat,
                        "align_drift_score": a_stat,
                        "align_ema_score": a_ema,
                        "prompt_math": p_mb,
                        "align_math": a_mb,
                        "corrective_guidance": guidance,
                    }
                )
            return out

        deleted, surviving = store.eradicate_old_knowledge(
            eff_proj, eff_chat, pivot_turn=eff_pivot, scope=norm_scope, rescore_fn=_rescore_surviving
        )
        merkle_valid = store.verify_merkle_chain(eff_proj, eff_chat)
        note_txt = f" New direction note: {new_goal_note.strip()}." if new_goal_note.strip() else ""
        summary = (
            f"Permanently eradicated {deleted} old turn(s), old baselines, weights, and stale alerts "
            f"(scope={norm_scope}). Re-anchored {surviving} turn(s) from Turn {eff_pivot} onward onto a fresh GENESIS Merkle chain "
            f"(Merkle valid={merkle_valid}).{note_txt}"
        )
        next_steps = [
            "All obsolete baseline knowledge has been erased.",
            "Future drift checks, Linear CKA, and pre-task briefings now start cleanly from this new initial thought.",
        ]
        res = RecoveryResult(
            project_id=eff_proj,
            chat_id=eff_chat,
            mode="eradicate_old_knowledge",
            scope=norm_scope,
            pivot_turn=eff_pivot,
            turns_affected=deleted,
            remaining_turns=surviving,
            merkle_valid=merkle_valid,
            rewind_prompt="",
            summary=summary,
            next_steps=next_steps,
        )

    return CallToolResult(
        content=[TextContent(type="text", text=res.summary)],
        structuredContent=res.model_dump(),
    )


@mcp.tool(
    name="view_drift_dashboard",
    title="Thought Drift",
    description=(
        "Open and populate the interactive ui://drift-viewer MCP App side panel with Simple View "
        "(plain-English verdict & recovery choices), 34D Drill-Down, and Math Deep-Dive."
    ),
    meta=PANE_META,
)
def view_drift_dashboard(
    project_id: str = "",
    chat_id: str = "",
    workspace_path: str = "",
    selected_turn_index: int | None = None,
) -> CallToolResult:
    """Render the interactive Thought Drift MCP App dashboard."""
    store = _get_store()
    payload = build_dashboard_payload(
        store=store,
        project_id=project_id,
        chat_id=chat_id,
        workspace_path=workspace_path,
        selected_turn_index=selected_turn_index,
    )
    if payload["status"] == "empty":
        text = payload["message"]
    else:
        sel_idx = int(payload.get("selected_turn_index", payload["latest_turn"]["turn_index"]))
        sel_turn = next(
            (t for t in payload["turns"] if int(t["turn_index"]) == sel_idx),
            payload["latest_turn"],
        )
        plain = sel_turn.get("plain_summary", {})
        ss = payload.get("structured_story") if isinstance(payload.get("structured_story"), dict) else None
        if ss:
            ss_ov = (ss.get("story") or {}).get("overall_flow") or {}
            ss_ra = ss.get("root_alignment") or {}
            text = (
                f"Thought Drift · \"{payload.get('chat_name')}\" (Turn {sel_idx}/{len(payload['turns'])}) — "
                f"{ss_ov.get('headline') or plain.get('headline', 'Ready')} "
                f"[Root alignment: {ss_ra.get('alignment_status', 'on_track')}]."
            )
        else:
            text = (
                f"Thought Drift · \"{payload.get('chat_name')}\" (Turn {sel_idx}/{len(payload['turns'])}) — "
                f"{plain.get('headline', 'Ready')} ({plain.get('drift_pct', 0)}% drift; pending drift-judge structured story)."
            )
    return CallToolResult(
        content=[TextContent(type="text", text=text)],
        structuredContent=payload,
    )


def build_plugin_setup_status(store: TelemetryStore) -> dict[str, Any]:
    """Run 5 live pre-flight checks so the end user has zero blockers before using the plugin."""
    required_pkgs = ["numpy", "scipy", "sklearn", "ruptures", "mcp", "pydantic"]
    missing_pkgs = [p for p in required_pkgs if importlib.util.find_spec(p) is None]
    py_ok = sys.version_info >= (3, 10) and not missing_pkgs

    db_path = store.db_path
    db_ok = False
    turn_count = 0
    try:
        with store._connect() as conn:
            turn_count = int(conn.execute("SELECT COUNT(*) FROM turns").fetchone()[0])
            cols = {c[1] for c in conn.execute("PRAGMA table_info(turns)").fetchall()}
            db_ok = "z_prompt_json" in cols and "z_align_json" in cols
    except Exception:
        db_ok = False

    cfg = load_reviewer_config()
    ollama = probe_ollama(cfg["ollama_url"], timeout=1.5)
    hf_token_set = bool((os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACEHUB_API_TOKEN") or "").strip())

    ollama_status = "pass" if (ollama["running"] and ollama["models"]) else "warn"
    ollama_detail = (
        f"Running at {ollama['base_url']} with {len(ollama['models'])} local model(s)."
        if (ollama["running"] and ollama["models"])
        else (
            f"Ollama is running at {ollama['base_url']} but has no pulled models yet. Run: ollama pull llama3.2:3b"
            if ollama["running"]
            else f"Ollama not detected at {ollama['base_url']} (optional — install Ollama and run: ollama pull llama3.2:3b)."
        )
    )
    hf_detail = (
        f"HF_TOKEN detected — ready to call {cfg['hf_model']} via Hugging Face Router."
        if hf_token_set
        else "Optional — set HF_TOKEN in your environment to use Hugging Face open-source models."
    )

    checks = [
        {
            "id": "python_deps",
            "title": "Python & Core Libraries",
            "status": "pass" if py_ok else "fail",
            "detail": (
                f"Python {sys.version_info.major}.{sys.version_info.minor} with all 6 core libraries installed."
                if py_ok
                else f"Missing libraries: {', '.join(missing_pkgs)}. Run: python -m pip install -e ."
            ),
            "fix_cmd": "" if py_ok else "python -m pip install -e .",
        },
        {
            "id": "telemetry_db",
            "title": "Telemetry Database & Schema",
            "status": "pass" if db_ok else "fail",
            "detail": (
                f"Ready at {db_path} ({turn_count} recorded turns, v3 Tri-Modal schema active)."
                if db_ok
                else f"Database check failed at {db_path}."
            ),
            "fix_cmd": "",
        },
        {
            "id": "server_version",
            "title": "MCP Server Version Sync",
            "status": "pass",
            "detail": f"Running agy-thought-drift v{__version__} with all Tri-Modal & Setup tools registered.",
            "fix_cmd": "",
        },
        {
            "id": "ollama_local",
            "title": "Local Ollama AI Reviewer (Free & Private)",
            "status": ollama_status,
            "detail": ollama_detail,
            "fix_cmd": "" if (ollama["running"] and ollama["models"]) else "ollama pull llama3.2:3b",
        },
        {
            "id": "huggingface",
            "title": "Hugging Face AI Reviewer (Optional)",
            "status": "pass" if hf_token_set else "warn",
            "detail": hf_detail,
            "fix_cmd": "" if hf_token_set else "setx HF_TOKEN hf_your_token_here",
        },
    ]

    all_required_ok = py_ok and db_ok
    return {
        "status": "ready" if all_required_ok else "action_required",
        "server_version": __version__,
        "all_required_ok": all_required_ok,
        "checks": checks,
        "reviewer_config": cfg,
        "ollama": ollama,
        "hf_token_set": hf_token_set,
    }


@mcp.tool(
    name="check_plugin_setup",
    title="Check Plugin Pre-Flight Setup",
    description=(
        "Run 5 live pre-flight checks (Python dependencies, SQLite v3 telemetry DB, MCP server version, "
        "local Ollama daemon & installed models, and Hugging Face token) so the plugin has zero blockers."
    ),
    meta=APP_VISIBLE_META,
)
def check_plugin_setup() -> CallToolResult:
    store = _get_store()
    info = build_plugin_setup_status(store)
    ok_n = sum(1 for c in info["checks"] if c["status"] == "pass")
    text = (
        f"Thought Drift Setup Check (v{__version__}): {ok_n}/{len(info['checks'])} checks passing. "
        f"AI Reviewer mode: {info['reviewer_config']['provider']} "
        f"(Ollama running={info['ollama']['running']}, HF token set={info['hf_token_set']})."
    )
    return CallToolResult(
        content=[TextContent(type="text", text=text)],
        structuredContent=info,
    )


@mcp.tool(
    name="configure_llm_reviewer",
    title="Configure AI Reviewer (Ollama / Hugging Face / Off)",
    description=(
        "Persist the preferred AI Reviewer backend (auto, ollama, huggingface, or off) and model name "
        "to ~/.agy-thought-drift/config.json and return updated pre-flight status."
    ),
    meta=APP_VISIBLE_META,
)
def configure_llm_reviewer(
    provider: str = "auto",
    ollama_model: str = "",
    ollama_url: str = "",
    hf_model: str = "",
) -> CallToolResult:
    saved = save_reviewer_config(
        provider=provider,
        ollama_model=ollama_model,
        ollama_url=ollama_url,
        hf_model=hf_model,
    )
    store = _get_store()
    info = build_plugin_setup_status(store)
    text = (
        f"Saved AI Reviewer configuration: provider={saved['provider']}"
        + (f", ollama_model={saved['ollama_model']}" if saved["ollama_model"] else "")
        + (f", hf_model={saved['hf_model']}" if saved["provider"] == "huggingface" else "")
        + "."
    )
    return CallToolResult(
        content=[TextContent(type="text", text=text)],
        structuredContent={"saved": saved, **info},
    )


def _guardrail_request_key(user_prompt: str, turn_count: int) -> str:
    clean = strip_prompt_wrappers(user_prompt or "").strip()
    digest = hashlib.sha256(f"{turn_count}|{clean}".encode("utf-8", errors="replace")).hexdigest()[:16]
    return digest


@mcp.tool(
    name="check_prompt_guardrail",
    title="Check Prompt Guardrail (Stage 1 of 2)",
    description=(
        "Check 1 of 2: Compare the current user prompt against prior conversation prompts and the initial goal "
        "before creating or executing a plan. Raises a concern if a significant shift is detected."
    ),
    meta=APP_VISIBLE_META,
)
def check_prompt_guardrail(
    user_prompt: str,
    project_id: str = "",
    chat_id: str = "",
    workspace_path: str = "",
) -> CallToolResult:
    store = _get_store()
    eff_proj, eff_chat = _resolve_ids(store, project_id, chat_id, workspace_path)
    ctx = store.get_conversation_guardrail_context(eff_proj, eff_chat)
    clean_prompt = strip_prompt_wrappers(user_prompt or "").strip()
    if not clean_prompt:
        latest = store.get_latest_prompt_ingest(eff_proj, eff_chat)
        clean_prompt = strip_prompt_wrappers(str((latest or {}).get("task_prompt") or "")).strip()

    req_key = _guardrail_request_key(clean_prompt, int(ctx["turn_count"]))
    state = store.get_guardrail_check_state(eff_proj, eff_chat, req_key)
    if "prompt" in state["by_stage"]:
        cached = dict(state["by_stage"]["prompt"])
        cached["cached"] = True
        return CallToolResult(
            content=[TextContent(type="text", text=json.dumps(cached, ensure_ascii=False, indent=2))],
            structuredContent=cached,
        )
    if state["count"] >= 2:
        blocked = {
            "stage": "prompt",
            "allowed": False,
            "concern_raised": False,
            "checks_remaining": 0,
            "reason": "max_two_checks_reached",
        }
        return CallToolResult(
            content=[TextContent(type="text", text=json.dumps(blocked, ensure_ascii=False, indent=2))],
            structuredContent=blocked,
        )

    prior_prompts = [p for p in ctx["prior_prompts"] if strip_prompt_wrappers(p).strip() != clean_prompt]
    initial_goal = strip_prompt_wrappers(prior_prompts[0]).strip() if prior_prompts else ""
    prev_prompt = strip_prompt_wrappers(prior_prompts[-1]).strip() if prior_prompts else ""

    threshold = float(os.environ.get("AGY_GUARDRAIL_PROMPT_THRESHOLD", "0.55"))
    if not prior_prompts or not clean_prompt:
        origin_div = 0.0
        prior_div = 0.0
        prompt_score = 0.0
        concern_raised = False
        concern_msg = "Baseline or initial prompt; no prior conversation prompts to diverge from."
    else:
        origin_div = round(float(max(0.0, min(1.0, 1.0 - hybrid_text_similarity(clean_prompt, initial_goal)))), 4)
        prior_div = round(float(max(0.0, min(1.0, 1.0 - hybrid_text_similarity(clean_prompt, prev_prompt)))), 4)
        z_p, _p_meta = _PROMPT_EXTRACTOR.extract(
            task_prompt=clean_prompt,
            prior_prompts=prior_prompts,
        )
        # Blend semantic divergence with normalized 16D prompt feature magnitude
        feat_shift = float(np.clip(np.linalg.norm(z_p[:4]) / 2.0, 0.0, 1.0))
        prompt_score = round(float(max(origin_div, prior_div, 0.6 * max(origin_div, prior_div) + 0.4 * feat_shift)), 4)
        concern_raised = bool(prompt_score >= threshold or origin_div >= 0.60)
        if concern_raised:
            concern_msg = (
                f"Prompt Guardrail (Check 1/2): Significant shift detected vs. "
                f"{'initial goal' if origin_div >= prior_div else 'prior prompt'} "
                f"(score={prompt_score:.2f}, origin_div={origin_div:.2f}, prior_div={prior_div:.2f}). "
                f"Confirm whether to pivot from initial goal: {initial_goal[:140]!r}"
            )
        else:
            concern_msg = (
                f"Prompt Guardrail (Check 1/2): Aligned with prior prompts and initial goal "
                f"(score={prompt_score:.2f})."
            )

    payload = {
        "stage": "prompt",
        "check_number": 1,
        "max_checks": 2,
        "checks_remaining": 1,
        "request_key": req_key,
        "concern_raised": concern_raised,
        "prompt_drift": prompt_score,
        "origin_divergence": origin_div,
        "prior_divergence": prior_div,
        "threshold": threshold,
        "initial_goal_excerpt": initial_goal[:180],
        "prior_prompt_excerpt": prev_prompt[:180],
        "concern_message": concern_msg,
    }
    store.record_guardrail_check(
        project_id=eff_proj,
        chat_id=eff_chat,
        request_key=req_key,
        stage="prompt",
        check_number=1,
        score=prompt_score,
        origin_divergence=origin_div,
        prior_divergence=prior_div,
        concern_raised=concern_raised,
        concern_summary=concern_msg,
        result_payload=payload,
    )
    return CallToolResult(
        content=[TextContent(type="text", text=json.dumps(payload, ensure_ascii=False, indent=2))],
        structuredContent=payload,
    )


@mcp.tool(
    name="check_thought_guardrail",
    title="Check Thought / Plan Guardrail (Stage 2 of 2)",
    description=(
        "Check 2 of 2: Compare the agent's current thought or proposed plan against prior conversation thoughts "
        "and the initial goal before executing the whole plan. Enforces the strict 2-check cap."
    ),
    meta=APP_VISIBLE_META,
)
def check_thought_guardrail(
    proposed_thought_or_plan: str,
    user_prompt: str = "",
    project_id: str = "",
    chat_id: str = "",
    workspace_path: str = "",
) -> CallToolResult:
    store = _get_store()
    eff_proj, eff_chat = _resolve_ids(store, project_id, chat_id, workspace_path)
    ctx = store.get_conversation_guardrail_context(eff_proj, eff_chat)
    clean_prompt = strip_prompt_wrappers(user_prompt or "").strip()
    if not clean_prompt:
        latest = store.get_latest_prompt_ingest(eff_proj, eff_chat)
        clean_prompt = strip_prompt_wrappers(str((latest or {}).get("task_prompt") or "")).strip()

    req_key = _guardrail_request_key(clean_prompt, int(ctx["turn_count"]))
    state = store.get_guardrail_check_state(eff_proj, eff_chat, req_key)
    if "thought" in state["by_stage"]:
        cached = dict(state["by_stage"]["thought"])
        cached["cached"] = True
        cached["checks_remaining"] = 0
        return CallToolResult(
            content=[TextContent(type="text", text=json.dumps(cached, ensure_ascii=False, indent=2))],
            structuredContent=cached,
        )
    if state["count"] >= 2:
        blocked = {
            "stage": "thought",
            "allowed": False,
            "concern_raised": False,
            "checks_remaining": 0,
            "reason": "max_two_checks_reached",
        }
        return CallToolResult(
            content=[TextContent(type="text", text=json.dumps(blocked, ensure_ascii=False, indent=2))],
            structuredContent=blocked,
        )

    plan_text = str(proposed_thought_or_plan or "").strip()
    initial_goal = strip_prompt_wrappers(ctx["initial_goal"]).strip() or clean_prompt
    prior_thoughts = ctx["prior_thoughts"]
    prev_thought = str(prior_thoughts[-1]).strip() if prior_thoughts else ""

    threshold = float(os.environ.get("AGY_GUARDRAIL_THOUGHT_THRESHOLD", "0.55"))
    if not plan_text or (not prior_thoughts and not initial_goal):
        origin_goal_div = 0.0
        prior_thought_div = 0.0
        thought_score = 0.0
        concern_raised = False
        concern_msg = "Thought/Plan Guardrail (Check 2/2): No prior thought or goal divergence detected."
    else:
        origin_goal_div = (
            round(float(max(0.0, min(1.0, 1.0 - hybrid_text_similarity(plan_text, initial_goal)))), 4)
            if initial_goal
            else 0.0
        )
        prior_thought_div = (
            round(float(max(0.0, min(1.0, 1.0 - hybrid_text_similarity(plan_text, prev_thought)))), 4)
            if prev_thought
            else 0.0
        )
        thought_score = round(float(max(origin_goal_div, prior_thought_div)), 4)
        concern_raised = bool(
            (initial_goal and origin_goal_div >= threshold)
            or (prev_thought and prior_thought_div >= threshold)
        )
        if concern_raised:
            concern_msg = (
                f"Thought/Plan Guardrail (Check 2/2): Drafted plan/thought diverges significantly from "
                f"{'initial goal' if origin_goal_div >= prior_thought_div else 'prior thoughts'} "
                f"(score={thought_score:.2f}, origin_goal_div={origin_goal_div:.2f}, prior_thought_div={prior_thought_div:.2f}). "
                f"Confirm before executing the full plan."
            )
        else:
            concern_msg = (
                f"Thought/Plan Guardrail (Check 2/2): Plan is aligned with prior thoughts and initial goal "
                f"(score={thought_score:.2f})."
            )

    check_num = min(2, int(state["count"]) + 1)
    payload = {
        "stage": "thought",
        "check_number": check_num,
        "max_checks": 2,
        "checks_remaining": 0,
        "request_key": req_key,
        "concern_raised": concern_raised,
        "thought_drift": thought_score,
        "origin_goal_divergence": origin_goal_div,
        "prior_thought_divergence": prior_thought_div,
        "threshold": threshold,
        "initial_goal_excerpt": initial_goal[:180],
        "concern_message": concern_msg,
    }
    store.record_guardrail_check(
        project_id=eff_proj,
        chat_id=eff_chat,
        request_key=req_key,
        stage="thought",
        check_number=check_num,
        score=thought_score,
        origin_divergence=origin_goal_div,
        prior_divergence=prior_thought_div,
        concern_raised=concern_raised,
        concern_summary=concern_msg,
        result_payload=payload,
    )
    return CallToolResult(
        content=[TextContent(type="text", text=json.dumps(payload, ensure_ascii=False, indent=2))],
        structuredContent=payload,
    )


@mcp.tool(
    name="get_analysis_flow_packet",
    title="Get Directed Analysis Flow Packet (Stage 1-2 Gate)",
    description=(
        "Idempotent flow-directed entry point for `drift-judge` Mode B. Checks whether the active chat's "
        "current turn fingerprint already has a verified StructuredStoryReport cached; if not, emits the single "
        "ordered Second-Set-of-Eyes analysis prompt packet (with Chat Names, Goal Summaries, and Ground-Truth Facts)."
    ),
    meta=APP_VISIBLE_META,
)
def get_analysis_flow_packet(
    project_id: str = "",
    chat_id: str = "",
    workspace_path: str = "",
    force_refresh: bool = False,
) -> CallToolResult:
    """Stage 1-2 idempotency & context packet builder for the linear subagent analysis flow."""
    store = _get_store()
    flush_pending_hook_events(store)
    eff_proj, eff_chat = _resolve_ids(store, project_id, chat_id, workspace_path)
    turns = store.get_chat_turns(eff_proj, eff_chat)
    display_info = _resolve_chat_display_info(store, eff_proj, eff_chat, turns)

    if not turns:
        empty = {
            "status": "empty",
            "project_id": eff_proj,
            "chat_id": eff_chat,
            "project_name": display_info["project_name"],
            "chat_name": display_info["chat_name"],
            "message": f"No turns recorded yet for \"{display_info['chat_name']}\" ({display_info['project_name']}).",
        }
        return CallToolResult(
            content=[TextContent(type="text", text=empty["message"])],
            structuredContent=empty,
        )

    fingerprint = _compute_analysis_fingerprint(eff_proj, eff_chat, turns)
    cached_row = store.get_latest_story_report(eff_proj, eff_chat)
    if (
        not force_refresh
        and cached_row is not None
        and cached_row.get("analysis_fingerprint") == fingerprint
        and cached_row.get("story")
    ):
        cached_payload = {
            "status": "cached",
            "project_id": eff_proj,
            "chat_id": eff_chat,
            "project_name": display_info["project_name"],
            "chat_name": display_info["chat_name"],
            "analysis_fingerprint": fingerprint,
            "structured_story": cached_row["story"],
            "guardrail_audit": cached_row["guardrail_audit"],
        }
        return CallToolResult(
            content=[
                TextContent(
                    type="text",
                    text=(
                        f"Cached verified StructuredStoryReport is already up to date for "
                        f"\"{display_info['chat_name']}\" ({len(turns)} turns). Skip redundant subagent calls."
                    ),
                )
            ],
            structuredContent=cached_payload,
        )

    anchor_scorer = _get_anchor_scorer()
    # Keep packet size bounded on long sessions: include earliest 3 anchor turns + latest 18 turns
    if len(turns) > 22:
        selected_positions = sorted(set(list(range(0, 3)) + list(range(len(turns) - 18, len(turns)))))
    else:
        selected_positions = list(range(len(turns)))

    turn_packets: list[dict[str, Any]] = []
    for pos in selected_positions:
        ctx = _build_turn_judge_context(turns, pos, anchor_scorer=anchor_scorer)
        turn_packets.append(
            {
                "turn_index": ctx["turn_index"],
                "curr_prompt": ctx["curr_prompt"],
                "thought_text": ctx["thought_text"],
                "deliverable_eff": ctx["deliverable_eff"],
                "tool_events": ctx["tool_events"],
                "ground_truth_facts": ctx["ground_truth"]["observable_facts"],
            }
        )

    memory_chain = store.get_project_memory_chain(eff_proj, eff_chat)
    chat_meta_map = store.get_project_chat_metadata_map(eff_proj)
    mc = analyze_markov_and_causality(
        turns,
        memory_chain=memory_chain,
        selected_turn_index=int(turns[-1]["turn_index"]),
        chat_metadata_map=chat_meta_map,
        active_chat_name=display_info["chat_name"],
    )
    markov_brief = {
        "status": mc.get("status"),
        "onset_turn": mc.get("onset_turn"),
        "visible_break_turn": mc.get("visible_break_turn"),
        "primary_cause_label": mc.get("primary_cause_label"),
        "cross_chat_origin": mc.get("cross_chat_origin"),
        "memory_echo": mc.get("memory_echo"),
        "loop_risk_pct": (mc.get("markov_chat") or {}).get("loop_risk_pct", 0),
    }

    user_prompt = build_structured_story_user_prompt(
        project_name=display_info["project_name"],
        project_root_goal=display_info["project_root_goal"],
        active_chat_name=display_info["chat_name"],
        prior_chats=memory_chain.get("prior_chats") or [],
        turn_packets=turn_packets,
        markov_summary=markov_brief,
    )
    unjudged_indices = [
        int(t["turn_index"])
        for t in turns
        if str(t.get("extraction_source") or "ground_truth_seed") == "ground_truth_seed"
        and not (isinstance(t.get("llm_eval"), dict) and t["llm_eval"].get("scores"))
    ]

    packet = {
        "status": "analysis_required",
        "project_id": eff_proj,
        "chat_id": eff_chat,
        "project_name": display_info["project_name"],
        "project_root_goal": display_info["project_root_goal"],
        "chat_name": display_info["chat_name"],
        "analysis_fingerprint": fingerprint,
        "total_turns": len(turns),
        "unjudged_turn_indices": unjudged_indices,
        "system_prompt": STRUCTURED_STORY_SYSTEM_PROMPT,
        "user_prompt": user_prompt,
    }
    summary_msg = (
        f"Analysis flow packet ready for \"{display_info['chat_name']}\" ({display_info['project_name']}, "
        f"{len(turns)} turns, {len(unjudged_indices)} unjudged). Follow the 5-step Second-Set-of-Eyes flow "
        f"and submit ONE JSON object to `submit_story_analysis` with analysis_fingerprint=\"{fingerprint}\"."
    )
    return CallToolResult(
        content=[TextContent(type="text", text=f"{summary_msg}\n\n{json.dumps(packet, ensure_ascii=False)}")],
        structuredContent=packet,
    )


@mcp.tool(
    name="submit_story_analysis",
    title="Submit Guardrailed Structured Story & Second-Eyes Analysis (Stage 4-5)",
    description=(
        "Validate subagent-authored StructuredStoryReport JSON through all 4 Guardrails "
        "(Schema/XSS, Ground-Truth & Citation Verification, Zero Generic Terms, Zero Chat-ID Leakage), "
        "apply 34D/16D/14D turn judgments with Merkle re-linking, persist Chat Name + Goal Summary + Story JSON, "
        "or request at most 1 targeted repair retry if hard guardrail violations occur."
    ),
    meta=APP_VISIBLE_META,
)
def submit_story_analysis(
    analysis_json: str,
    project_id: str = "",
    chat_id: str = "",
    workspace_path: str = "",
    analysis_fingerprint: str = "",
    attempt: int = 1,
    extractor_id: str = "subagent:drift-judge",
) -> CallToolResult:
    """Stage 4-5 guardrail validation, ground-truth cross-verification, and atomic persistence."""
    store = _get_store()
    flush_pending_hook_events(store)
    eff_proj, eff_chat = _resolve_ids(store, project_id, chat_id, workspace_path)
    turns = store.get_chat_turns(eff_proj, eff_chat)
    display_info = _resolve_chat_display_info(store, eff_proj, eff_chat, turns)

    if not turns:
        msg = f"No turns found for \"{display_info['chat_name']}\" ({display_info['project_name']})."
        return CallToolResult(
            isError=True,
            content=[TextContent(type="text", text=msg)],
            structuredContent={"status": "error", "message": msg},
        )

    chat_meta_map = store.get_project_chat_metadata_map(eff_proj)
    try:
        checked = validate_structured_story_with_guardrails(
            analysis_json,
            turns=turns,
            active_chat_id=eff_chat,
            project_name=display_info["project_name"],
            chat_metadata_map=chat_meta_map,
        )
    except Exception as exc:
        msg = f"Invalid structured analysis JSON schema: {exc}"
        return CallToolResult(
            isError=True,
            content=[TextContent(type="text", text=msg)],
            structuredContent={"status": "error", "message": msg},
        )

    eff_attempt = max(1, int(attempt or 1))
    if checked["needs_repair"] and eff_attempt < 2:
        repair_sc = {
            "status": "repair_required",
            "attempt": eff_attempt,
            "max_attempts": 2,
            "project_id": eff_proj,
            "chat_id": eff_chat,
            "chat_name": display_info["chat_name"],
            "guardrail_audit": checked["guardrail_audit"],
            "repair_instructions": checked["repair_instructions"],
        }
        return CallToolResult(
            content=[
                TextContent(
                    type="text",
                    text=(
                        f"Guardrail repair required (attempt {eff_attempt}/2) for \"{display_info['chat_name']}\":\n"
                        + "\n".join(f"- {r}" for r in checked["repair_instructions"])
                    ),
                )
            ],
            structuredContent=repair_sc,
        )

    sanitized = checked["sanitized_report"]
    guardrail_audit = checked["guardrail_audit"]
    meta_block = sanitized.get("meta") or {}
    cc_active = (sanitized.get("chapter_context") or {}).get("active_chat") or {}
    root_align = sanitized.get("root_alignment") or {}
    story_block = sanitized.get("story") or {}
    turn_flow_by_idx = {
        int(tf.get("turn_index") or 0): tf
        for tf in (story_block.get("turn_by_turn_flow") or [])
        if isinstance(tf, dict)
    }

    # Apply per-turn 34D/16D/14D judgments with ground-truth cross-verification & Merkle re-linking
    anchor_scorer = _get_anchor_scorer()
    judged_turns_summary: list[dict[str, Any]] = []
    for tj in (sanitized.get("turn_judgments") or []):
        if not isinstance(tj, dict):
            continue
        t_idx = int(tj.get("turn_index") or 0)
        matched_pos = next((idx for idx, t in enumerate(turns) if int(t["turn_index"]) == t_idx), None)
        if matched_pos is None:
            continue
        tf_item = turn_flow_by_idx.get(t_idx) or {}
        narr_map = {
            "thought_summary": str(tf_item.get("ai_action_context") or "").strip(),
            "prompt_summary": str(tf_item.get("user_ask_context") or "").strip(),
            "task_summary": str(tf_item.get("deviation_or_missing_note") or "").strip(),
            "journey_why": str((root_align.get("deviation_from_root") or {}).get("summary") or (story_block.get("overall_flow") or {}).get("executive_arc") or "").strip(),
        }
        narr_map = {k: v for k, v in narr_map.items() if v}
        eval_payload = LLMDriftEvalPayload.model_validate(
            {
                "transparency": TransparencyMeta(
                    extractor_id=str(meta_block.get("extractor_id") or extractor_id),
                    judge_plan=list(meta_block.get("judge_plan") or []),
                    judge_thought=str(meta_block.get("judge_thought") or ""),
                ).model_dump(),
                "thought_eval": tj.get("thought_eval"),
                "prompt_eval": tj.get("prompt_eval") or {},
                "task_alignment_eval": tj.get("task_alignment_eval") or {},
                "ui_narratives": narr_map,
            }
        )
        ctx = _build_turn_judge_context(turns, matched_pos, anchor_scorer=anchor_scorer)
        applied = _persist_cross_verified_judgment(
            store=store,
            eff_proj=eff_proj,
            eff_chat=eff_chat,
            turns=turns,
            ctx=ctx,
            parsed_payload=eval_payload,
            backend_name=str(meta_block.get("extractor_id") or extractor_id),
            extraction_source="subagent_judge_verified",
        )
        judged_turns_summary.append(
            {
                "turn_index": applied["turn_index"],
                "ground_truth_agreement": applied["ground_truth_agreement"],
                "unified_drift_score": applied["unified_drift_score"],
                "fused_prompt_drift": applied["fused_prompt_drift"],
                "fused_alignment_drift": applied["fused_alignment_drift"],
            }
        )
        # Reload turns so subsequent turns see updated baseline/Merkle state cleanly
        turns = store.get_chat_turns(eff_proj, eff_chat)

    # Persist Chat Name, Chat Goal Summary, Project Root Goal, and StructuredStoryReport
    final_chat_name = str(cc_active.get("chat_name") or meta_block.get("chat_name") or display_info["chat_name"]).strip()
    final_goal_sum = str(cc_active.get("goal_summary") or display_info["chat_goal_summary"]).strip()
    final_init_goal = str(root_align.get("chat_initial_goal") or display_info["chat_initial_goal"]).strip()
    final_proj_goal = str(root_align.get("project_root_goal") or display_info["project_root_goal"]).strip()

    store.upsert_chat_metadata(
        eff_proj,
        eff_chat,
        chat_name=final_chat_name,
        chat_goal_summary=final_goal_sum,
        chat_initial_goal=final_init_goal,
        name_source="subagent",
    )
    if final_proj_goal:
        store.upsert_project_metadata(
            eff_proj,
            project_name=display_info["project_name"],
            project_root_goal=final_proj_goal,
            root_goal_source="subagent",
        )

    eff_fp = analysis_fingerprint.strip() or _compute_analysis_fingerprint(eff_proj, eff_chat, turns)
    store.save_story_report(
        eff_proj,
        eff_chat,
        analysis_fingerprint=eff_fp,
        story_payload=sanitized,
        guardrail_audit=guardrail_audit,
        extractor_id=str(meta_block.get("extractor_id") or extractor_id),
        schema_version=str(sanitized.get("schema_version") or "4.0"),
    )
    merkle_valid = store.verify_merkle_chain(eff_proj, eff_chat)
    holistic_mistakes = len(((sanitized.get("second_eyes_review") or {}).get("holistic_assessment") or {}).get("systemic_mistakes") or [])
    granular_mistakes = len((sanitized.get("second_eyes_review") or {}).get("granular_findings") or [])
    missing_cnt = len(root_align.get("missing_from_initial_goal") or [])

    result_sc = {
        "status": "verified",
        "project_id": eff_proj,
        "chat_id": eff_chat,
        "project_name": display_info["project_name"],
        "chat_name": final_chat_name,
        "chat_goal_summary": final_goal_sum,
        "analysis_fingerprint": eff_fp,
        "judged_turns": judged_turns_summary,
        "missing_from_initial_goal_count": missing_cnt,
        "holistic_mistakes_count": holistic_mistakes,
        "granular_findings_count": granular_mistakes,
        "guardrail_audit": guardrail_audit,
        "merkle_valid": merkle_valid,
    }
    msg = (
        f"Verified StructuredStoryReport saved for \"{final_chat_name}\" ({display_info['project_name']}): "
        f"{len(judged_turns_summary)} turn(s) cross-verified, {missing_cnt} missing root-goal item(s), "
        f"{holistic_mistakes} holistic & {granular_mistakes} granular Second-Eyes finding(s), "
        f"context grounding {round(guardrail_audit['context_grounding_score'] * 100)}%, Merkle valid={merkle_valid}."
    )
    return CallToolResult(
        content=[TextContent(type="text", text=msg)],
        structuredContent=result_sc,
    )


# Backward-compatible Python alias (MCP tool name shortened to <=24 chars for 64-char host limit)
submit_structured_analysis = submit_story_analysis


@mcp.tool(
    name="set_root_goal",
    title="Pin Project Root Goal or Chat Name",
    description=(
        "Explicitly pin or update the project-level root goal, chat name, or chat goal summary "
        "so all future drift checks and Story narratives anchor against your exact stated objective."
    ),
    meta=APP_VISIBLE_META,
)
def set_root_goal(
    project_root_goal: str = "",
    chat_name: str = "",
    chat_goal_summary: str = "",
    chat_initial_goal: str = "",
    project_id: str = "",
    chat_id: str = "",
    workspace_path: str = "",
) -> CallToolResult:
    """User-authoritative override for project_root_goal and chat_name / chat_goal_summary."""
    store = _get_store()
    eff_proj, eff_chat = _resolve_ids(store, project_id, chat_id, workspace_path)
    proj_name = format_project_display_name(eff_proj)
    proj_meta = store.upsert_project_metadata(
        eff_proj,
        project_name=proj_name,
        project_root_goal=project_root_goal,
        root_goal_source="user",
        force_overwrite=bool(project_root_goal.strip()),
    )
    chat_meta = store.upsert_chat_metadata(
        eff_proj,
        eff_chat,
        chat_name=chat_name,
        chat_goal_summary=chat_goal_summary,
        chat_initial_goal=chat_initial_goal,
        name_source="user",
        force_overwrite=bool(chat_name.strip() or chat_goal_summary.strip() or chat_initial_goal.strip()),
    )
    sc = {
        "status": "updated",
        "project_id": eff_proj,
        "chat_id": eff_chat,
        "project_name": proj_meta["project_name"],
        "project_root_goal": proj_meta["project_root_goal"],
        "chat_name": chat_meta["chat_name"],
        "chat_goal_summary": chat_meta["chat_goal_summary"],
        "chat_initial_goal": chat_meta["chat_initial_goal"],
    }
    return CallToolResult(
        content=[
            TextContent(
                type="text",
                text=f"Pinned root context for \"{chat_meta['chat_name']}\" ({proj_meta['project_name']}).",
            )
        ],
        structuredContent=sc,
    )


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
