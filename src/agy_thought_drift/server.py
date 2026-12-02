"""FastMCP server for agy-thought-drift (34D drift scoring, BOCPD, PELT, CKA, recovery, MCP App)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
from mcp.server.fastmcp import FastMCP
from mcp.types import CallToolResult, TextContent

from .anchors import ContrastiveAnchorScorer
from .changepoint import OfflinePELTSegmenter, OnlineBOCPD
from .db import TelemetryStore, derive_project_id, utc_now_iso
from .explainer import (
    DIMENSION_EXPLANATIONS,
    SIGNAL_EXPLANATIONS,
    SIGNAL_GROUPS,
    _clean_excerpt,
    build_34d_drilldown,
    build_math_walkthrough,
    build_plain_summary,
    build_thought_journey,
    summarize_tool_outcomes,
)
from .extractors import (
    ACTION_FEATURE_NAMES,
    ALL_FEATURE_NAMES,
    LINGUISTIC_FEATURE_NAMES,
    LinguisticExtractor,
    StructuralActionExtractor,
)
from .fusion import UnifiedProjectDriftScorer
from .models import (
    DriftMetrics,
    FeedbackResult,
    PreTaskBriefing,
    RecoveryResult,
    SessionChangePointReport,
    ToolEvent,
    TurnInput,
)
from .task_context import (
    classify_task_profile,
    detect_user_task_shift,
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
    calcification: float,
    bocpd_alert: bool,
    turn_index: int,
    top_signals: list[Any],
) -> str:
    sig_str = ", ".join(s.formatted for s in top_signals[:3]) if top_signals else "none"
    if bocpd_alert or unified_drift >= 0.65:
        notes = [
            f"DRIFT ALERT at turn {turn_index} (D_proj={unified_drift:.2f}, S_ling={s_ling:.2f}, S_act={s_act:.2f}).",
            f"Top whitened deviations: {sig_str}.",
        ]
        if discordance >= 0.30:
            notes.append(
                f"High cross-modal discordance (Δ={discordance:.2f}): reasoning tone diverges from tool outcomes."
            )
        if calcification >= 0.55:
            notes.append(
                f"Calcification warning ({calcification:.2f}): lexical/structural rigidity detected; pause retries and re-read failing files/tests."
            )
        notes.append(
            f"Choose recovery: (A) Rewind back to verified Turn {max(1, turn_index - 1)} if off track, "
            "or (B) Confirm new thought as the baseline (reset or eradicate old knowledge)."
        )
        return " ".join(notes)
    if unified_drift >= 0.42:
        return (
            f"Quick check recommended at turn {turn_index} (D_proj={unified_drift:.2f}; top signals: {sig_str}). "
            "Verify tool assumptions against the original task prompt before editing further."
        )
    return f"On track at turn {turn_index} (D_proj={unified_drift:.2f}; top signals: {sig_str})."


def _build_rewind_prompt(
    project_id: str,
    chat_id: str,
    clean_turns: list[dict[str, Any]],
    rewind_to: int,
) -> str:
    if not clean_turns:
        return (
            f"# Clean Pre-Drift Rewind Context\n\n"
            f"- **Project:** `{project_id}` | **Chat:** `{chat_id}`\n"
            "No prior verified turns existed before the drift point. Start fresh from the original user prompt."
        )

    orig_prompt = ""
    for t in clean_turns:
        if t.get("task_prompt"):
            orig_prompt = str(t["task_prompt"])
            break

    lines = [
        "# Clean Pre-Drift Rewind Context",
        "",
        f"- **Project:** `{project_id}` | **Chat:** `{chat_id}`",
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


def process_turn_pipeline(
    store: TelemetryStore,
    turn_input: TurnInput,
    anchor_backend: str | None = None,
) -> DriftMetrics:
    """Core deterministic 34D extraction -> Ledoit-Wolf fusion -> BOCPD -> Merkle commit."""
    project_id = turn_input.project_id.strip() or "default-project"
    chat_id = turn_input.chat_id.strip() or "default-chat"
    ts = turn_input.timestamp or utc_now_iso()

    prior_turns = store.get_chat_turns(project_id, chat_id)
    next_idx = int(turn_input.turn_index) if turn_input.turn_index is not None else (
        (int(prior_turns[-1]["turn_index"]) + 1) if prior_turns else 1
    )

    prior_thoughts = [str(t["thought_text"]) for t in prior_turns if t.get("thought_text")]
    prior_prompts = [str(t["task_prompt"]) for t in prior_turns if t.get("task_prompt")]
    eff_prompt = resolve_effective_prompt(turn_input.task_prompt, prior_prompts)
    prev_substantive = next((p for p in reversed(prior_prompts) if p), None)
    task_profile = classify_task_profile(eff_prompt, turn_input.thought_text)
    user_task_shifted = detect_user_task_shift(eff_prompt, prev_substantive)
    task_context = {"task_profile": task_profile, "user_task_shifted": user_task_shifted}

    prior_sigs: set[str] = set()
    for t in prior_turns:
        for ev_dict in t.get("tool_events", []):
            ev_obj = ToolEvent(**ev_dict)
            prior_sigs.add(_ACT_EXTRACTOR.signature(ev_obj))

    z_ling, persona_dims, calcification = _LING_EXTRACTOR.extract(
        thought_text=turn_input.thought_text,
        task_prompt=eff_prompt,
        prior_thoughts=prior_thoughts,
    )
    z_act = _ACT_EXTRACTOR.extract(
        tool_events=turn_input.tool_events,
        prior_signatures=prior_sigs,
    )

    anchor_scorer = ContrastiveAnchorScorer(backend=anchor_backend)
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
    sig_weights = store.get_signal_weights(project_id)
    scored = _SCORER.score_turn(
        z_ling=z_ling,
        z_act=z_act,
        baseline=baseline,
        calcification_index=calcification,
        anchor_drift_score=anchor_score,
        prev_ema=prev_ema,
        signal_weights=sig_weights,
        task_context=task_context,
    )

    saved_bocpd = store.load_bocpd_state(project_id, chat_id)
    bocpd = OnlineBOCPD.from_dict(saved_bocpd) if saved_bocpd else OnlineBOCPD()
    bocpd_res = bocpd.update(scored["unified_drift_score"])
    store.save_bocpd_state(project_id, chat_id, bocpd.to_dict())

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

    accepted_for_baseline = (scored["unified_drift_score"] < 0.55) and (not bocpd_res.alert)
    guidance = _build_corrective_guidance(
        unified_drift=scored["unified_drift_score"],
        s_ling=scored["linguistic_drift"],
        s_act=scored["structural_action_drift"],
        discordance=scored["cross_modal_discordance"],
        calcification=calcification,
        bocpd_alert=bocpd_res.alert,
        turn_index=next_idx,
        top_signals=scored["top_contributing_signals"],
    )

    plain_summary = build_plain_summary(
        unified_drift=scored["unified_drift_score"],
        s_ling=scored["linguistic_drift"],
        s_act=scored["structural_action_drift"],
        discordance=scored["cross_modal_discordance"],
        calcification=calcification,
        bocpd_alert=bocpd_res.alert,
        turn_index=next_idx,
        top_signals=scored["top_contributing_signals"],
        task_assessment=scored["task_assessment"],
    )
    drilldown_34d = build_34d_drilldown(
        scored["all_signal_attributions"],
        d2_ling=scored["d2_ling"],
        d2_act=scored["d2_act"],
    )

    top_dicts = [s.model_dump() for s in scored["top_contributing_signals"]]
    all_dicts = [s.model_dump() for s in scored["all_signal_attributions"]]
    merkle_hash = store.insert_turn(
        {
            "project_id": project_id,
            "chat_id": chat_id,
            "turn_index": next_idx,
            "timestamp": ts,
            "task_prompt": turn_input.task_prompt,
            "thought_text": turn_input.thought_text,
            "tool_events": [ev.model_dump() for ev in turn_input.tool_events],
            "z_ling": z_ling.tolist(),
            "z_act": z_act.tolist(),
            "persona_dims": persona_dims,
            "unified_drift_score": scored["unified_drift_score"],
            "ema_drift_score": scored["ema_drift_score"],
            "linguistic_drift": scored["linguistic_drift"],
            "structural_action_drift": scored["structural_action_drift"],
            "cross_modal_discordance": scored["cross_modal_discordance"],
            "calcification_index": round(calcification, 4),
            "anchor_drift_score": round(anchor_score, 4),
            "bocpd_changepoint_prob": bocpd_res.changepoint_prob,
            "bocpd_reset_prob": bocpd_res.reset_prob,
            "map_run_length": bocpd_res.map_run_length,
            "bocpd_alert": bocpd_res.alert,
            "cross_chat_cka": cross_cka,
            "top_signals": top_dicts,
            "all_signals": all_dicts,
            "math_breakdown": scored["math_breakdown"],
            "corrective_guidance": guidance,
            "accepted_for_baseline": accepted_for_baseline,
            "feedback_label": None,
        }
    )
    merkle_valid = store.verify_merkle_chain(project_id, chat_id)

    if bocpd_res.alert:
        pre_drifts = [float(t["unified_drift_score"]) for t in prior_turns[-4:]] or [scored["unified_drift_score"]]
        pre_mean = float(np.mean(pre_drifts))
        store.save_changepoints(
            project_id=project_id,
            chat_id=chat_id,
            source="bocpd",
            segments=[
                {
                    "turn_tau": next_idx,
                    "severity": "critical" if scored["unified_drift_score"] >= 0.72 else "high",
                    "severity_score": round(max(bocpd_res.changepoint_prob, scored["unified_drift_score"]), 4),
                    "pre_mean_drift": round(pre_mean, 4),
                    "post_mean_drift": scored["unified_drift_score"],
                    "drift_delta": round(scored["unified_drift_score"] - pre_mean, 4),
                    "top_shift_signals": [s.formatted for s in scored["top_contributing_signals"]],
                    "summary": guidance,
                }
            ],
        )

    return DriftMetrics(
        project_id=project_id,
        chat_id=chat_id,
        turn_index=next_idx,
        unified_drift_score=scored["unified_drift_score"],
        ema_drift_score=scored["ema_drift_score"],
        linguistic_drift=scored["linguistic_drift"],
        structural_action_drift=scored["structural_action_drift"],
        cross_modal_discordance=scored["cross_modal_discordance"],
        calcification_index=round(calcification, 4),
        anchor_drift_score=round(anchor_score, 4),
        anchor_backend=anchor_used,
        bocpd_changepoint_prob=bocpd_res.changepoint_prob,
        bocpd_reset_prob=bocpd_res.reset_prob,
        map_run_length=bocpd_res.map_run_length,
        bocpd_alert=bocpd_res.alert,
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
        if not current_batch:
            current_batch.append(ev)
        else:
            prev = current_batch[-1]
            same_session = (ev["project_id"], ev["chat_id"]) == (prev["project_id"], prev["chat_id"])
            same_thought = (ev.get("thought") or "") == (prev.get("thought") or "")
            same_prompt = (ev.get("task_prompt") or "") == (prev.get("task_prompt") or "")
            if same_session and same_thought and same_prompt and prev["hook_event"] != "Stop":
                current_batch.append(ev)
            else:
                batches.append(current_batch)
                current_batch = [ev]
        if ev["hook_event"] == "Stop":
            batches.append(current_batch)
            current_batch = []
    if current_batch:
        batches.append(current_batch)

    flushed = 0
    for batch in batches:
        head = batch[0]
        tool_events = [
            ToolEvent(
                tool_name=str(item.get("tool_name") or "unknown"),
                args_summary=str(item.get("tool_args_summary") or ""),
                status="error" if item.get("tool_status") == "error" else (
                    "stopped" if item.get("tool_status") == "stopped" else "success"
                ),
                error=item.get("error"),
            )
            for item in batch
        ]
        turn_in = TurnInput(
            project_id=str(head["project_id"]),
            chat_id=str(head["chat_id"]),
            task_prompt=str(head.get("task_prompt") or ""),
            thought_text=str(head.get("thought") or ""),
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
) -> SessionChangePointReport:
    """Run offline PELT segmentation over `Z_{1:T}` (`T x 34`) for a chat."""
    flush_pending_hook_events(store, project_id=project_id, chat_id=chat_id)
    turns = store.get_chat_turns(project_id, chat_id)
    merkle_valid = store.verify_merkle_chain(project_id, chat_id)

    if not turns:
        return SessionChangePointReport(
            project_id=project_id,
            chat_id=chat_id,
            total_turns=0,
            model=model,
            penalty=0.0,
            merkle_valid=merkle_valid,
        )

    z_mat = np.asarray([t["z_ling"] + t["z_act"] for t in turns], dtype=np.float64)
    drift_seq = [float(t["unified_drift_score"]) for t in turns]
    segmenter = OfflinePELTSegmenter(model=model, min_size=2, jump=1)
    seg_res = segmenter.segment(z_mat, drift_seq, penalty=penalty)

    cp_models = seg_res["change_points"]
    if cp_models:
        store.save_changepoints(
            project_id=project_id,
            chat_id=chat_id,
            source=f"pelt_{model}",
            segments=[cp.model_dump() for cp in cp_models],
        )

    prior_trajs = store.get_prior_chat_trajectories(project_id, exclude_chat_id=chat_id)
    cross_cka: float | None = None
    if prior_trajs:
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
        total_turns=len(turns),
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
) -> dict[str, Any]:
    """Ensure every turn (including legacy DB rows) has task-aware assessment, whitened_z, and plain_summary."""
    z_ling = np.asarray(turn["z_ling"], dtype=np.float64)
    z_act = np.asarray(turn["z_act"], dtype=np.float64)

    all_sigs = turn.get("all_signals") or []
    math_bd = turn.get("math_breakdown") or {}

    if not all_sigs or not math_bd or not math_bd.get("task_assessment"):
        eff_prompt = resolve_effective_prompt(str(turn.get("task_prompt") or ""), prior_prompts)
        prev_substantive = next(
            (p for p in reversed(prior_prompts or []) if p and p != str(turn.get("task_prompt") or "")),
            None,
        )
        task_profile = classify_task_profile(eff_prompt, str(turn.get("thought_text") or ""))
        user_task_shifted = detect_user_task_shift(eff_prompt, prev_substantive)
        rescored = _SCORER.score_turn(
            z_ling=z_ling,
            z_act=z_act,
            baseline=baseline,
            calcification_index=float(turn.get("calcification_index", 0.0)),
            anchor_drift_score=float(turn.get("anchor_drift_score", 0.0)),
            prev_ema=float(turn.get("ema_drift_score", 0.0)),
            signal_weights=sig_weights,
            task_context={"task_profile": task_profile, "user_task_shifted": user_task_shifted},
        )
        all_sigs = [s.model_dump() for s in rescored["all_signal_attributions"]]
        math_bd = rescored["math_breakdown"]

    # Compact ordered 34D whitened Z map by feature name (kept light to stay well under 1 MiB MCP limit)
    by_name = {s["feature_name"]: s for s in all_sigs if isinstance(s, dict) and "feature_name" in s}
    whitened_z = [round(float(by_name[f]["z_score"]), 3) if f in by_name else 0.0 for f in ALL_FEATURE_NAMES]
    expected_flags = [bool(by_name[f].get("task_expected", False)) if f in by_name else False for f in ALL_FEATURE_NAMES]
    task_assessment = math_bd.get("task_assessment") or {}
    eff_drift = float(math_bd.get("task_adjusted_drift_score", turn.get("unified_drift_score", 0.0)))
    eff_s_ling = float(math_bd.get("s_ling", turn.get("linguistic_drift", 0.0)))
    eff_s_act = float(math_bd.get("s_act", turn.get("structural_action_drift", 0.0)))
    eff_disc = float(math_bd.get("delta_disc", turn.get("cross_modal_discordance", 0.0)))

    plain_summary = build_plain_summary(
        unified_drift=eff_drift,
        s_ling=eff_s_ling,
        s_act=eff_s_act,
        discordance=eff_disc,
        calcification=float(turn.get("calcification_index", 0.0)),
        bocpd_alert=bool(turn.get("bocpd_alert", False)),
        turn_index=int(turn.get("turn_index", 1)),
        top_signals=all_sigs[:3] if all_sigs else (turn.get("top_signals") or []),
        recommended_rewind_turn=recommended_rewind_turn,
        task_assessment=task_assessment,
    )

    raw_events = list(turn.get("tool_events") or [])
    fail_count = sum(
        1 for ev in raw_events if str((ev or {}).get("status", "")).lower() in ("error", "fail", "failed", "nonzero")
    )
    tool_outcome_summary = summarize_tool_outcomes(raw_events)
    compact_tools = [
        {
            "tool_name": str((ev or {}).get("tool_name") or ""),
            "status": str((ev or {}).get("status") or "success"),
            "args_summary": str((ev or {}).get("args_summary") or "")[:90],
        }
        for ev in raw_events[:6]
    ]

    raw_prompt = str(turn.get("task_prompt") or "")
    raw_thought = str(turn.get("thought_text") or "")

    compact = dict(turn)
    compact.pop("all_signals", None)
    compact.pop("all_signals_json", None)
    compact.pop("math_breakdown_json", None)
    compact["task_prompt"] = raw_prompt[:600]
    compact["thought_text"] = raw_thought[:800]
    compact["prompt_excerpt"] = _clean_excerpt(raw_prompt, max_chars=220)
    compact["thought_excerpt"] = _clean_excerpt(raw_thought, max_chars=240, prefer_end=False)
    compact["conclusion_excerpt"] = _clean_excerpt(raw_thought, max_chars=240, prefer_end=True)
    compact["tool_events"] = compact_tools
    compact["tool_event_count"] = len(raw_events)
    compact["tool_fail_count"] = fail_count
    compact["tool_outcome_summary"] = tool_outcome_summary
    compact["unified_drift_score"] = round(eff_drift, 4)
    compact["linguistic_drift"] = round(eff_s_ling, 4)
    compact["structural_action_drift"] = round(eff_s_act, 4)
    compact["cross_modal_discordance"] = round(eff_disc, 4)
    compact["whitened_z"] = whitened_z
    compact["task_expected_flags"] = expected_flags
    compact["math_breakdown"] = math_bd
    compact["task_assessment"] = task_assessment
    compact["plain_summary"] = plain_summary
    return compact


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
    catalog = store.list_projects_and_chats()
    turns = store.get_chat_turns(eff_proj, eff_chat)

    if not turns:
        return {
            "status": "empty",
            "message": (
                f"No turns recorded yet for {eff_proj}/{eff_chat}. "
                "Send tool turns (auto-captured via hooks) or call log_thought_turn."
            ),
            "project_id": eff_proj,
            "chat_id": eff_chat,
            "catalog": catalog,
            "turns": [],
            "change_points": [],
            "regimes": [],
            "thought_journey": None,
            "merkle_valid": True,
            "feature_names": list(ALL_FEATURE_NAMES),
            "signal_groups": list(SIGNAL_GROUPS),
            "signal_catalog": SIGNAL_EXPLANATIONS,
            "dimension_labels": DIMENSION_EXPLANATIONS,
        }

    cp_report = run_session_changepoint_analysis(store, eff_proj, eff_chat)
    accepted_ling, accepted_act = store.get_accepted_baseline_vectors(eff_proj)
    baseline = _SCORER.fit_baseline(accepted_ling, accepted_act)
    sig_weights = store.get_signal_weights(eff_proj)

    compact_turns = [
        _enrich_turn_for_ui(
            t,
            baseline=baseline,
            sig_weights=sig_weights,
            recommended_rewind_turn=cp_report.recommended_rewind_turn,
            prior_prompts=[str(turns[j].get("task_prompt") or "") for j in range(idx) if turns[j].get("task_prompt")],
        )
        for idx, t in enumerate(turns)
    ]

    target_turn = compact_turns[-1]
    if selected_turn_index is not None:
        for ct in compact_turns:
            if int(ct["turn_index"]) == int(selected_turn_index):
                target_turn = ct
                break

    # Build authoritative server-side 34D drilldown + 5-stage math walkthrough for active turn
    target_raw = next(
        (t for t in turns if int(t["turn_index"]) == int(target_turn["turn_index"])),
        turns[-1],
    )
    target_all_sigs = target_raw.get("all_signals") or []
    if not target_all_sigs:
        rescored = _SCORER.score_turn(
            np.asarray(target_raw["z_ling"], dtype=np.float64),
            np.asarray(target_raw["z_act"], dtype=np.float64),
            baseline=baseline,
            signal_weights=sig_weights,
        )
        target_all_sigs = [s.model_dump() for s in rescored["all_signal_attributions"]]

    pelt_dict = {
        "change_points": [cp.model_dump() for cp in cp_report.change_points],
        "regimes": cp_report.regimes,
    }
    cross_cka = (
        cp_report.cross_chat_cka
        if cp_report.cross_chat_cka is not None
        else target_turn.get("cross_chat_cka")
    )
    active_drilldown = build_34d_drilldown(
        target_all_sigs,
        d2_ling=float(target_turn["math_breakdown"].get("d2_ling", 0.0)),
        d2_act=float(target_turn["math_breakdown"].get("d2_act", 0.0)),
    )
    active_walkthrough = build_math_walkthrough(
        target_turn,
        baseline_sample_count=len(accepted_ling),
        cross_chat_cka=cross_cka,
        pelt_info=pelt_dict,
        merkle_valid=cp_report.merkle_valid,
    )

    thought_journey = build_thought_journey(
        compact_turns,
        selected_turn=target_turn,
        change_points=pelt_dict["change_points"],
    )

    baseline_means = (
        [round(float(x), 4) for x in baseline["mu_ling"].tolist()]
        + [round(float(x), 4) for x in baseline["mu_act"].tolist()]
    )

    return {
        "status": "ready",
        "project_id": eff_proj,
        "chat_id": eff_chat,
        "catalog": catalog,
        "baseline_sample_count": len(accepted_ling),
        "cold_start_active": len(accepted_ling) < _SCORER.cold_start_threshold,
        "merkle_valid": cp_report.merkle_valid,
        "cross_chat_cka": cross_cka,
        "recommended_rewind_turn": cp_report.recommended_rewind_turn,
        "latest_turn": compact_turns[-1],
        "thought_journey": thought_journey,
        "turns": compact_turns,
        "change_points": pelt_dict["change_points"],
        "regimes": cp_report.regimes,
        "feature_names": list(ALL_FEATURE_NAMES),
        "linguistic_count": len(LINGUISTIC_FEATURE_NAMES),
        "action_count": len(ACTION_FEATURE_NAMES),
        "baseline_means": baseline_means,
        "signal_groups": list(SIGNAL_GROUPS),
        "signal_catalog": SIGNAL_EXPLANATIONS,
        "dimension_labels": DIMENSION_EXPLANATIONS,
        "active_drilldown_34d": active_drilldown,
        "active_math_walkthrough": active_walkthrough,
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
        "score Ledoit-Wolf project drift + Noisy-OR discordance + Linear CKA, update online BOCPD, "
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
) -> CallToolResult:
    """Ingest and score a single agent turn in SQLite."""
    store = _get_store()
    flush_pending_hook_events(store, project_id=project_id, chat_id=chat_id)
    parsed_events = [ToolEvent(**ev) for ev in (tool_events or [])]
    turn_in = TurnInput(
        project_id=project_id,
        chat_id=chat_id,
        turn_index=turn_index,
        task_prompt=task_prompt,
        thought_text=thought_text,
        tool_events=parsed_events,
    )
    metrics = process_turn_pipeline(store, turn_in, anchor_backend=anchor_backend)
    payload = metrics.model_dump()
    plain = metrics.plain_summary
    summary = (
        f"[{plain.get('headline', 'Status')}] Turn {metrics.turn_index} ({metrics.project_id}/{metrics.chat_id}): "
        f"{plain.get('verdict_sentence', '')} "
        f"(Math: D_proj={metrics.unified_drift_score:.3f}, S_ling={metrics.linguistic_drift:.3f}, "
        f"S_act={metrics.structural_action_drift:.3f}, Δ_disc={metrics.cross_modal_discordance:.3f}, "
        f"BOCPD P(r<=2)={metrics.bocpd_changepoint_prob:.3f}, MAP r={metrics.map_run_length}). "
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
        "with full 34D signal drill-down, cross-modal discordance, BOCPD state, Linear CKA, "
        "and guided recovery options."
    ),
    meta=APP_VISIBLE_META,
)
def check_project_drift(
    project_id: str = "",
    chat_id: str = "",
    workspace_path: str = "",
) -> CallToolResult:
    """Check current drift status for a project/chat after flushing staged hook events."""
    store = _get_store()
    flush_pending_hook_events(store)
    eff_proj, eff_chat = _resolve_ids(store, project_id, chat_id, workspace_path)
    turns = store.get_chat_turns(eff_proj, eff_chat)
    merkle_valid = store.verify_merkle_chain(eff_proj, eff_chat)
    accepted_ling, accepted_act = store.get_accepted_baseline_vectors(eff_proj)

    if not turns:
        empty = {
            "status": "empty",
            "project_id": eff_proj,
            "chat_id": eff_chat,
            "baseline_sample_count": len(accepted_ling),
            "merkle_valid": merkle_valid,
            "message": f"No turns found for {eff_proj}/{eff_chat}.",
        }
        return CallToolResult(
            content=[TextContent(type="text", text=empty["message"])],
            structuredContent=empty,
        )

    baseline = _SCORER.fit_baseline(accepted_ling, accepted_act)
    sig_weights = store.get_signal_weights(eff_proj)
    prior_prompts = [str(t.get("task_prompt") or "") for t in turns[:-1] if t.get("task_prompt")]
    latest_enriched = _enrich_turn_for_ui(turns[-1], baseline, sig_weights, None, prior_prompts=prior_prompts)
    latest_raw = turns[-1]
    all_sigs = latest_raw.get("all_signals") or []
    if not all_sigs:
        eff_prompt = resolve_effective_prompt(str(latest_raw.get("task_prompt") or ""), prior_prompts)
        prev_sub = next((p for p in reversed(prior_prompts) if p), None)
        t_prof = classify_task_profile(eff_prompt, str(latest_raw.get("thought_text") or ""))
        u_shift = detect_user_task_shift(eff_prompt, prev_sub)
        rescored = _SCORER.score_turn(
            np.asarray(latest_raw["z_ling"], dtype=np.float64),
            np.asarray(latest_raw["z_act"], dtype=np.float64),
            baseline=baseline,
            signal_weights=sig_weights,
            task_context={"task_profile": t_prof, "user_task_shifted": u_shift},
        )
        all_sigs = [s.model_dump() for s in rescored["all_signal_attributions"]]

    drilldown = build_34d_drilldown(
        all_sigs,
        d2_ling=float(latest_enriched["math_breakdown"].get("d2_ling", 0.0)),
        d2_act=float(latest_enriched["math_breakdown"].get("d2_act", 0.0)),
    )
    walkthrough = build_math_walkthrough(
        latest_enriched,
        baseline_sample_count=len(accepted_ling),
        cross_chat_cka=latest_raw["cross_chat_cka"],
        pelt_info=None,
        merkle_valid=merkle_valid,
    )

    peak_drift = max(float(t["unified_drift_score"]) for t in turns)
    alerts = [int(t["turn_index"]) for t in turns if t.get("bocpd_alert")]
    plain = latest_enriched["plain_summary"]

    stored_cps = [cp for cp in store.get_project_changepoints(eff_proj, limit=20) if cp.get("chat_id") == eff_chat]
    journey_turns = [
        _enrich_turn_for_ui(
            t,
            baseline=baseline,
            sig_weights=sig_weights,
            recommended_rewind_turn=None,
            prior_prompts=[str(turns[j].get("task_prompt") or "") for j in range(idx) if turns[j].get("task_prompt")],
        )
        for idx, t in enumerate(turns)
    ]
    thought_journey = build_thought_journey(
        journey_turns,
        selected_turn=journey_turns[-1],
        change_points=stored_cps,
    )

    payload = {
        "status": "ready",
        "project_id": eff_proj,
        "chat_id": eff_chat,
        "total_turns": len(turns),
        "baseline_sample_count": len(accepted_ling),
        "cold_start_active": len(accepted_ling) < _SCORER.cold_start_threshold,
        "unified_drift_score": latest_enriched["unified_drift_score"],
        "ema_drift_score": latest_raw["ema_drift_score"],
        "peak_drift_score": round(peak_drift, 4),
        "linguistic_drift": latest_enriched["linguistic_drift"],
        "structural_action_drift": latest_enriched["structural_action_drift"],
        "cross_modal_discordance": latest_enriched["cross_modal_discordance"],
        "calcification_index": latest_raw["calcification_index"],
        "bocpd_changepoint_prob": latest_raw["bocpd_changepoint_prob"],
        "map_run_length": latest_raw["map_run_length"],
        "bocpd_alert_turns": alerts,
        "cross_chat_cka": latest_raw["cross_chat_cka"],
        "top_contributing_signals": latest_raw["top_signals"],
        "persona_dna_dimensions": latest_raw["persona_dims"],
        "merkle_valid": merkle_valid,
        "corrective_guidance": latest_raw["corrective_guidance"],
        "plain_summary": plain,
        "thought_journey": thought_journey,
        "task_assessment": latest_enriched.get("task_assessment", {}),
        "math_breakdown": latest_enriched["math_breakdown"],
        "drilldown_34d": drilldown,
        "math_walkthrough": walkthrough,
    }

    plain_causes_txt = "; ".join(
        c.get("plain_sentence", c.get("sentence", "")) for c in plain.get("plain_causes", [])[:2]
    )
    next_hint = (
        "Choose a path: bring AI back to the original goal, or confirm your new direction in the Thought Drift panel."
        if plain.get("status") != "on_track"
        else "Open the Thought Drift panel and click 'Explain why step-by-step' if you want details."
    )
    text = (
        f"Status: {plain.get('headline')} (Turn {len(turns)}). "
        f"{plain.get('verdict_sentence')} "
        f"{'Main shifts: ' + plain_causes_txt + '. ' if plain_causes_txt else ''}"
        f"{next_hint}"
    )
    return CallToolResult(
        content=[TextContent(type="text", text=text)],
        structuredContent=payload,
    )


@mcp.tool(
    name="analyze_session_changepoints",
    title="Analyze Session Change Points (PELT)",
    description=(
        "Run exact offline PELT multivariate segmentation (ruptures.Pelt) over the 34D trajectory "
        "matrix Z_{1:T} to localize behavioral regime breaks τ* and recommend rewind turns."
    ),
    meta=APP_VISIBLE_META,
)
def analyze_session_changepoints(
    project_id: str = "",
    chat_id: str = "",
    model: str = "rbf",
    penalty: float | None = None,
    workspace_path: str = "",
) -> CallToolResult:
    """Segment a session into behavioral regimes via offline PELT."""
    store = _get_store()
    flush_pending_hook_events(store)
    eff_proj, eff_chat = _resolve_ids(store, project_id, chat_id, workspace_path)
    report = run_session_changepoint_analysis(
        store=store,
        project_id=eff_proj,
        chat_id=eff_chat,
        model=model,
        penalty=penalty,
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

    total = len(turns)
    if pivot_turn is not None:
        eff_pivot = max(1, min(int(pivot_turn), total))
    else:
        alerted = [int(t["turn_index"]) for t in turns if t.get("bocpd_alert") or float(t["unified_drift_score"]) >= 0.65]
        eff_pivot = alerted[0] if (norm_mode == "recover_to_initial" and alerted) else (
            alerted[-1] if alerted else total
        )

    if norm_mode == "recover_to_initial":
        rewind_to = max(1, eff_pivot - 1) if eff_pivot > 1 else 1
        affected, clean_turns = store.recover_to_turn(eff_proj, eff_chat, rewind_to_turn=rewind_to)
        rewind_prompt = _build_rewind_prompt(eff_proj, eff_chat, clean_turns, rewind_to)
        merkle_valid = store.verify_merkle_chain(eff_proj, eff_chat)
        summary = (
            f"Rewind context built at Turn {rewind_to} (rejected {affected} drifted turn(s) after Turn {rewind_to}). "
            "Paste the generated rewind prompt into a fresh turn/subagent to recover the original thought."
        )
        next_steps = [
            f"Copy the Clean Pre-Drift Rewind Context (verified through Turn {rewind_to}).",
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
        deleted, surviving = store.eradicate_old_knowledge(
            eff_proj, eff_chat, pivot_turn=eff_pivot, scope=norm_scope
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
        latest = payload["latest_turn"]
        plain = latest.get("plain_summary", {})
        text = (
            f"Thought Drift ({len(payload['turns'])} turns) — {plain.get('headline', 'Ready')}: "
            f"{plain.get('verdict_sentence', '')} "
            "Use 'Explain why step-by-step' in the side panel to drill down or ask the AI Guide."
        )
    return CallToolResult(
        content=[TextContent(type="text", text=text)],
        structuredContent=payload,
    )


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
