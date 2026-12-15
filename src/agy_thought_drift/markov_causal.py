"""Dual-layer Markov Chain & Structural Causal Inference across whole-chat, cross-chat, and old-memory chains.

Provides:
1. 5-state Workflow Markov Chain (EXPLORE, EDIT, VERIFY, ERROR, REASON) with Dirichlet-smoothed
   healthy reference baseline, per-turn transition surprise, and stuck-loop risk (%).
2. 3-state Latent Regime Hidden Markov Model (STEADY, INCUBATING, OFF_TRACK) decoded via
   exact log-space Viterbi to pinpoint silent onset Turn t0 before visible break tau*.
3. 3-Tier Hierarchical Memory Chain:
   - Whole-conversation chain (Turn 1..T)
   - Cross-conversation project chain (prior chats -> active chat)
   - Old-memory echo guard (rejected/superseded turns kept out of healthy baselines, matched as Memory Echoes)
4. Structural Causal Model (SCM) + 4 long-horizon causal behaviors + counterfactual do() impact (% saved).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .common import derive_contextual_chat_name, is_raw_chat_id_like
from .extractors import StructuralActionExtractor, strip_prompt_wrappers
from .models import ToolEvent

WORKFLOW_STATES: tuple[str, ...] = ("EXPLORE", "EDIT", "VERIFY", "ERROR", "REASON")
_STATE_IDX: dict[str, int] = {s: i for i, s in enumerate(WORKFLOW_STATES)}

REGIME_STATES: tuple[str, ...] = ("STEADY", "INCUBATING", "OFF_TRACK")

# Healthy prior counts (rows = from_state, cols = to_state) favoring EXPLORE -> EDIT -> VERIFY
_ALPHA_PRIOR = np.array(
    [
        [0.45, 0.45, 0.30, 0.05, 0.35],  # EXPLORE -> EXPLORE/EDIT/VERIFY/ERROR/REASON
        [0.20, 0.25, 0.70, 0.05, 0.25],  # EDIT    -> VERIFY strongly favored
        [0.45, 0.30, 0.35, 0.05, 0.40],  # VERIFY  -> EXPLORE/REASON
        [0.65, 0.15, 0.35, 0.05, 0.35],  # ERROR   -> EXPLORE (diagnose) favored over blind EDIT/ERROR
        [0.50, 0.35, 0.30, 0.05, 0.35],  # REASON  -> EXPLORE/EDIT
    ],
    dtype=np.float64,
)

# 3-state Latent Regime HMM transition matrix (sticky regimes)
_HMM_TRANS = np.array(
    [
        [0.84, 0.13, 0.03],  # STEADY
        [0.18, 0.57, 0.25],  # INCUBATING
        [0.12, 0.20, 0.68],  # OFF_TRACK
    ],
    dtype=np.float64,
)
_HMM_INIT = np.array([0.85, 0.12, 0.03], dtype=np.float64)
_HMM_MU = np.array([0.16, 0.42, 0.74], dtype=np.float64)
_HMM_SIGMA = np.array([0.14, 0.15, 0.16], dtype=np.float64)


def _classify_turn_workflow(tool_events_raw: list[Any] | None) -> str:
    """Classify a turn's dominant workflow state into {EXPLORE, EDIT, VERIFY, ERROR, REASON}."""
    events = tool_events_raw or []
    actionable: list[str] = []
    for raw_ev in events:
        try:
            ev = raw_ev if isinstance(raw_ev, ToolEvent) else ToolEvent(**dict(raw_ev))
        except Exception:
            continue
        if StructuralActionExtractor.is_ignored_event(ev):
            continue
        cat = StructuralActionExtractor.classify_action(ev)
        actionable.append(cat)

    if not actionable:
        return "REASON"
    if any(c == "FAIL" for c in actionable):
        return "ERROR"
    n_verify = sum(1 for c in actionable if c == "VERIFY")
    n_edit = sum(1 for c in actionable if c == "EDIT")
    if n_verify > 0 and (n_edit == 0 or actionable[-1] == "VERIFY"):
        return "VERIFY"
    if n_edit > 0:
        return "EDIT"
    return "EXPLORE"


def _turn_scores(t: dict[str, Any]) -> tuple[float, float, float]:
    """Extract (thought_score, prompt_score, align_score) safely from a turn dict."""
    thought = float(t.get("unified_drift_score") or 0.0)
    pv = t.get("prompt_view") if isinstance(t.get("prompt_view"), dict) else {}
    av = t.get("align_view") if isinstance(t.get("align_view"), dict) else {}
    prompt = float(pv.get("score") if pv.get("score") is not None else (t.get("prompt_drift_score") or 0.0))
    align = float(av.get("score") if av.get("score") is not None else (t.get("align_drift_score") or 0.0))
    return (
        float(np.clip(thought, 0.0, 1.0)),
        float(np.clip(prompt, 0.0, 1.0)),
        float(np.clip(align, 0.0, 1.0)),
    )


def _defect_tag(prev_state: str, curr_state: str, thought: float, prompt: float, align: float) -> str:
    if curr_state == "ERROR" and prev_state in ("EDIT", "ERROR"):
        return "ERROR_LOOP"
    if curr_state == "EDIT" and (align >= 0.42 or thought >= 0.45):
        return "UNVERIFIED_EDIT"
    if align >= 0.45:
        return "OMISSION"
    if prompt >= 0.55:
        return "PROMPT_CONFLICT"
    return "CLEAN"


def _normalize_rows(counts: np.ndarray, prior: np.ndarray) -> np.ndarray:
    mat = counts + prior
    row_sums = np.maximum(1e-9, mat.sum(axis=1, keepdims=True))
    return mat / row_sums


def _loop_risk_from_matrix(p_mat: np.ndarray, obs_counts: np.ndarray) -> int:
    """Compute stuck-loop / error-trap risk percentage [0, 100]."""
    i_edit = _STATE_IDX["EDIT"]
    i_err = _STATE_IDX["ERROR"]
    total_obs = float(obs_counts.sum())
    if total_obs <= 0:
        return 0
    risky_mass = (
        float(obs_counts[i_edit, i_err])
        + float(obs_counts[i_err, i_err])
        + float(obs_counts[i_err, i_edit])
        + 0.55 * float(obs_counts[i_edit, i_edit])
    ) / total_obs
    prob_term = 0.40 * float(p_mat[i_err, i_err] + p_mat[i_err, i_edit] + p_mat[i_edit, i_err])
    raw = 100.0 * min(1.0, 1.65 * risky_mass + 0.35 * prob_term)
    return int(round(max(0.0, min(100.0, raw))))


def _viterbi_regimes(observations: list[float]) -> list[str]:
    """Exact log-space Viterbi decoding over {STEADY, INCUBATING, OFF_TRACK}."""
    n = len(observations)
    if n == 0:
        return []
    log_a = np.log(np.maximum(1e-9, _HMM_TRANS))
    log_pi = np.log(np.maximum(1e-9, _HMM_INIT))

    def _log_emit(obs: float) -> np.ndarray:
        z = (obs - _HMM_MU) / _HMM_SIGMA
        return -0.5 * (z * z) - np.log(_HMM_SIGMA)

    dp = np.zeros((n, 3), dtype=np.float64)
    back = np.zeros((n, 3), dtype=np.int64)
    dp[0] = log_pi + _log_emit(observations[0])

    for t in range(1, n):
        emit = _log_emit(observations[t])
        for j in range(3):
            scores = dp[t - 1] + log_a[:, j]
            best_prev = int(np.argmax(scores))
            back[t, j] = best_prev
            dp[t, j] = scores[best_prev] + emit[j]

    path = [0] * n
    path[-1] = int(np.argmax(dp[-1]))
    for t in range(n - 1, 0, -1):
        path[t - 1] = int(back[t, path[t]])
    return [REGIME_STATES[idx] for idx in path]


def _summarize_markov_view(
    obs_counts: np.ndarray,
    p_obs: np.ndarray,
    p_ref: np.ndarray,
    current_state: str,
    regimes: list[str],
) -> dict[str, Any]:
    top_pairs: list[tuple[int, int, int]] = []
    for r in range(5):
        for c in range(5):
            cnt = int(obs_counts[r, c])
            if cnt > 0:
                top_pairs.append((cnt, r, c))
    top_pairs.sort(key=lambda x: x[0], reverse=True)
    top_transitions = []
    for cnt, r, c in top_pairs[:3]:
        obs_pct = int(round(100.0 * float(p_obs[r, c])))
        usual_pct = int(round(100.0 * float(p_ref[r, c])))
        is_risky = (WORKFLOW_STATES[r] in ("EDIT", "ERROR") and WORKFLOW_STATES[c] == "ERROR") or (
            WORKFLOW_STATES[r] == "ERROR" and WORKFLOW_STATES[c] == "EDIT"
        )
        top_transitions.append(
            {
                "from_state": WORKFLOW_STATES[r],
                "to_state": WORKFLOW_STATES[c],
                "count": cnt,
                "observed_pct": obs_pct,
                "usual_pct": usual_pct,
                "unusual": bool(is_risky or (obs_pct >= usual_pct + 18)),
            }
        )
    row_totals = [int(obs_counts[r].sum()) for r in range(5)]
    observed_matrix_pct = [
        [
            int(round(100.0 * float(obs_counts[r, c]) / row_totals[r])) if row_totals[r] > 0 else None
            for c in range(5)
        ]
        for r in range(5)
    ]
    return {
        "states": list(WORKFLOW_STATES),
        "matrix_pct": [[int(round(100.0 * float(p_obs[r, c]))) for c in range(5)] for r in range(5)],
        "observed_matrix_pct": observed_matrix_pct,
        "counts": [[int(obs_counts[r, c]) for c in range(5)] for r in range(5)],
        "row_totals": row_totals,
        "total_transitions": int(sum(row_totals)),
        "ref_matrix_pct": [[int(round(100.0 * float(p_ref[r, c]))) for c in range(5)] for r in range(5)],
        "loop_risk_pct": _loop_risk_from_matrix(p_obs, obs_counts),
        "top_transitions": top_transitions,
        "current_state": current_state,
        "regime_strip": regimes[-60:],
    }


def _resolve_chat_name_and_summary(
    chat_id: str,
    *,
    explicit_name: str = "",
    explicit_summary: str = "",
    fallback_prompt: str = "",
    chat_metadata_map: dict[str, dict[str, str]] | None = None,
) -> tuple[str, str]:
    meta = (chat_metadata_map or {}).get(chat_id) or {}
    cand_name = str(explicit_name or meta.get("chat_name") or "").strip()
    cand_summary = str(explicit_summary or meta.get("chat_goal_summary") or "").strip()
    init_goal = str(meta.get("chat_initial_goal") or fallback_prompt or "").strip()
    if not cand_name or is_raw_chat_id_like(cand_name):
        cand_name = derive_contextual_chat_name(init_goal or cand_summary)
    if not cand_summary and init_goal:
        clean_init = " ".join(strip_prompt_wrappers(init_goal).split())
        cand_summary = (clean_init[:157].rstrip() + "...") if len(clean_init) > 160 else clean_init
    return cand_name, cand_summary


def analyze_markov_and_causality(
    active_turns: list[dict[str, Any]],
    memory_chain: dict[str, Any] | None = None,
    selected_turn_index: int | None = None,
    change_points: list[dict[str, Any]] | None = None,
    chat_metadata_map: dict[str, dict[str, str]] | None = None,
    active_chat_name: str = "",
) -> dict[str, Any]:
    """Run Dual-Layer Markov + 3-Tier Memory Chain + Structural Causal analysis."""
    if not active_turns:
        empty_mat = [[20] * 5 for _ in range(5)]
        empty_mv = {
            "states": list(WORKFLOW_STATES),
            "matrix_pct": empty_mat,
            "observed_matrix_pct": [[None] * 5 for _ in range(5)],
            "counts": [[0] * 5 for _ in range(5)],
            "row_totals": [0] * 5,
            "total_transitions": 0,
            "ref_matrix_pct": empty_mat,
            "loop_risk_pct": 0,
            "top_transitions": [],
            "current_state": "REASON",
            "regime_strip": [],
        }
        return {
            "status": "steady",
            "onset_turn": 1,
            "visible_break_turn": None,
            "lead_turns": 0,
            "root_cause_rewind_turn": 0,
            "visible_break_rewind_turn": None,
            "cross_chat_origin": None,
            "memory_echo": {"detected": False, "matched_chat_id": "", "matched_turn_index": None, "memory_kind": "", "pattern_label": "", "similarity_pct": 0},
            "primary_cause_category": "steady_aligned",
            "primary_cause_label": "Steady & Aligned",
            "plain_narrative": "No turns recorded yet.",
            "counterfactual_saved_pct": 0,
            "counterfactual_sentence": "Session is on track — no intervention needed.",
            "behaviors": [],
            "causal_chain_nodes": [],
            "causal_chain_lineage_nodes": [],
            "markov_chat": empty_mv,
            "markov_lineage": {**empty_mv, "lineage_nodes": []},
            "quick_trace_step": {
                "title": "Step 6 — Where Deviation Started & Causal Impact",
                "simple_analogy": "Traces workflow transitions and causal links back to the first quiet turn where behavior began to shift.",
                "quick_trace": "Quick Trace: No turns recorded yet.",
                "live_substitution": "Turn 1: Steady.",
                "interpretation": "All checks remain on track.",
            },
        }

    ordered = sorted(active_turns, key=lambda t: int(t.get("turn_index", 0)))
    sel_pos = len(ordered) - 1
    if selected_turn_index is not None:
        for idx, t in enumerate(ordered):
            if int(t.get("turn_index", 0)) == int(selected_turn_index):
                sel_pos = idx
                break
    upto = ordered[: sel_pos + 1]
    sel_turn = upto[-1]
    sel_tidx = int(sel_turn.get("turn_index", sel_pos + 1))

    mc = memory_chain or {}
    prior_chats: list[dict[str, Any]] = list(mc.get("prior_chats") or [])
    archived_turns: list[dict[str, Any]] = list(mc.get("archived_memory_turns") or [])

    # 1. Healthy Reference Markov Matrix P_ref (STRICTLY excludes rejected/superseded/high-drift turns)
    ref_counts = np.zeros((5, 5), dtype=np.float64)
    for pc in prior_chats:
        p_turns = pc.get("turns") or []
        p_states = [_classify_turn_workflow(t.get("tool_events")) for t in p_turns]
        for k in range(1, len(p_turns)):
            prev_t, curr_t = p_turns[k - 1], p_turns[k]
            if (
                prev_t.get("accepted_for_baseline", True)
                and curr_t.get("accepted_for_baseline", True)
                and float(curr_t.get("unified_drift_score") or 0.0) < 0.45
                and str(curr_t.get("feedback_label") or "") not in ("rejected", "tp", "superseded")
            ):
                ref_counts[_STATE_IDX[p_states[k - 1]], _STATE_IDX[p_states[k]]] += 1.0

    active_states = [_classify_turn_workflow(t.get("tool_events")) for t in upto]
    for k in range(1, len(upto)):
        prev_t, curr_t = upto[k - 1], upto[k]
        if (
            prev_t.get("accepted_for_baseline", True)
            and curr_t.get("accepted_for_baseline", True)
            and float(curr_t.get("unified_drift_score") or 0.0) < 0.45
            and str(curr_t.get("feedback_label") or "") not in ("rejected", "tp", "superseded")
        ):
            ref_counts[_STATE_IDX[active_states[k - 1]], _STATE_IDX[active_states[k]]] += 1.0
    p_ref = _normalize_rows(ref_counts, _ALPHA_PRIOR)

    # 2. Observed Markov Counts: Chat Scope & Cross-Chat Lineage Scope
    chat_counts = np.zeros((5, 5), dtype=np.float64)
    for k in range(1, len(active_states)):
        chat_counts[_STATE_IDX[active_states[k - 1]], _STATE_IDX[active_states[k]]] += 1.0

    lineage_counts = chat_counts.copy()
    for pc in prior_chats:
        p_turns = pc.get("turns") or []
        p_states = [_classify_turn_workflow(t.get("tool_events")) for t in p_turns]
        for k in range(1, len(p_states)):
            lineage_counts[_STATE_IDX[p_states[k - 1]], _STATE_IDX[p_states[k]]] += 1.0

    p_chat = _normalize_rows(chat_counts, 0.15 * _ALPHA_PRIOR)
    p_lineage = _normalize_rows(lineage_counts, 0.15 * _ALPHA_PRIOR)

    # 3. Per-turn Transition Surprise + Composite Emission -> Viterbi Regime Decoding
    surprises: list[float] = []
    emissions: list[float] = []
    tri_scores: list[tuple[float, float, float]] = []
    for k, t in enumerate(upto):
        th, pr, al = _turn_scores(t)
        tri_scores.append((th, pr, al))
        if k == 0:
            surp = 0.0
        else:
            prob = max(1e-4, float(p_ref[_STATE_IDX[active_states[k - 1]], _STATE_IDX[active_states[k]]]))
            surp = float(np.clip((-math.log(prob) - 0.8) / 2.6, 0.0, 1.0))
        surprises.append(surp)
        state_pen = 0.65 if active_states[k] == "ERROR" else (0.45 if (active_states[k] == "EDIT" and th >= 0.38) else 0.0)
        obs = float(np.clip(0.50 * max(th, al) + 0.22 * pr + 0.28 * max(surp, state_pen), 0.0, 1.0))
        emissions.append(obs)

    regimes = _viterbi_regimes(emissions)

    # 4. Pinpoint Silent Onset Turn t0 vs. Visible Break Turn tau*
    cp_taus = [
        int(cp.get("turn_tau", 0))
        for cp in (change_points or [])
        if 0 < int(cp.get("turn_tau", 0)) <= sel_tidx
        and (str(cp.get("severity") or "") in ("high", "critical") or float(cp.get("post_mean_drift", 0.0)) >= 0.45)
    ]
    visible_break_turn: int | None = min(cp_taus) if cp_taus else None
    if visible_break_turn is None:
        for k, (th, _pr, al) in enumerate(tri_scores):
            if max(th, al) >= 0.65:
                visible_break_turn = int(upto[k].get("turn_index", k + 1))
                break

    th_sel, pr_sel, al_sel = tri_scores[-1]
    is_currently_steady = regimes[-1] == "STEADY" and max(th_sel, al_sel) < 0.42 and visible_break_turn is None

    if is_currently_steady:
        onset_pos = len(upto) - 1
        status = "steady"
    else:
        anchor_pos = len(upto) - 1
        if regimes[-1] == "STEADY" and visible_break_turn is not None:
            for k, t in enumerate(upto):
                if int(t.get("turn_index", k + 1)) == visible_break_turn:
                    anchor_pos = k
                    break
        onset_pos = anchor_pos
        gaps = 0
        for k in range(anchor_pos - 1, -1, -1):
            th_k, _pr_k, al_k = tri_scores[k]
            abnormal = (
                regimes[k] != "STEADY"
                or surprises[k] >= 0.42
                or active_states[k] == "ERROR"
                or max(th_k, al_k) >= 0.38
            )
            if abnormal:
                onset_pos = k
                gaps = 0
            elif gaps == 0 and k > 0 and (regimes[k - 1] != "STEADY" or active_states[k - 1] == "ERROR"):
                gaps = 1
            else:
                break
        status = "drifted" if (regimes[-1] == "OFF_TRACK" or max(th_sel, al_sel) >= 0.65) else "incubating"

    onset_turn = int(upto[onset_pos].get("turn_index", onset_pos + 1))
    lead_turns = max(0, visible_break_turn - onset_turn) if visible_break_turn is not None else 0
    root_cause_rewind_turn = max(0, onset_turn - 1)
    visible_break_rewind_turn = max(0, visible_break_turn - 1) if visible_break_turn is not None else None

    # 5. Cross-Chat Carry-Over Origin
    cross_chat_origin: dict[str, Any] | None = None
    if onset_pos <= 1 and prior_chats and status != "steady":
        last_pc = prior_chats[-1]
        pc_turns = last_pc.get("turns") or []
        if pc_turns:
            tail = pc_turns[-1]
            tail_state = _classify_turn_workflow(tail.get("tool_events"))
            tail_th, _tail_pr, tail_al = _turn_scores(tail)
            if tail_state == "ERROR" or max(tail_th, tail_al) >= 0.42:
                prior_onset = int(tail.get("turn_index", 1))
                for t_prev in reversed(pc_turns):
                    pth, _ppr, pal = _turn_scores(t_prev)
                    pst = _classify_turn_workflow(t_prev.get("tool_events"))
                    if pst == "ERROR" or max(pth, pal) >= 0.40:
                        prior_onset = int(t_prev.get("turn_index", prior_onset))
                    else:
                        break
                prior_cid = str(last_pc["chat_id"])
                prior_cname, prior_csum = _resolve_chat_name_and_summary(
                    prior_cid,
                    explicit_name=str(last_pc.get("chat_name") or ""),
                    explicit_summary=str(last_pc.get("chat_goal_summary") or ""),
                    fallback_prompt=str(pc_turns[0].get("task_prompt") or ""),
                    chat_metadata_map=chat_metadata_map,
                )
                cross_chat_origin = {
                    "chat_id": prior_cid,
                    "chat_name": prior_cname,
                    "chat_goal_summary": prior_csum,
                    "turn_index": prior_onset,
                    "summary": f'Carried over from "{prior_cname}" (Turn {prior_onset})',
                }

    # 6. Old-Memory Echo Guard (match active motifs against rejected/superseded archived turns)
    archived_motifs: dict[tuple[str, str, str], dict[str, Any]] = {}
    archived_pairs: dict[tuple[str, str], dict[str, Any]] = {}
    for at in archived_turns:
        a_curr = _classify_turn_workflow(at.get("tool_events"))
        a_prev = _classify_turn_workflow(at.get("prev_tool_events")) if at.get("prev_tool_events") else a_curr
        ath, apr, aal = _turn_scores(at)
        dtag = _defect_tag(a_prev, a_curr, ath, apr, aal)
        if dtag == "CLEAN" and a_curr != "ERROR":
            continue
        meta = {
            "chat_id": str(at.get("chat_id") or ""),
            "turn_index": int(at.get("turn_index") or 1),
            "memory_kind": str(at.get("feedback_label") or "rejected"),
            "pattern_label": f"{a_prev} → {a_curr} ({dtag.replace('_', ' ').title()})",
        }
        archived_motifs.setdefault((a_prev, a_curr, dtag), meta)
        if a_curr == "ERROR" or a_prev == "ERROR":
            archived_pairs.setdefault((a_prev, a_curr), meta)

    memory_echo: dict[str, Any] = {
        "detected": False,
        "matched_chat_id": "",
        "matched_chat_name": "",
        "matched_chat_goal_summary": "",
        "matched_turn_index": None,
        "memory_kind": "",
        "pattern_label": "",
        "similarity_pct": 0,
    }
    active_chat_id_hint = str(sel_turn.get("chat_id") or "")
    scan_start = max(1, onset_pos)
    for k in range(scan_start, len(upto)):
        p_st = active_states[k - 1]
        c_st = active_states[k]
        th_k, pr_k, al_k = tri_scores[k]
        dtag = _defect_tag(p_st, c_st, th_k, pr_k, al_k)
        if dtag == "CLEAN":
            continue
        hit = archived_motifs.get((p_st, c_st, dtag))
        sim_pct = 92
        if hit is None and (p_st, c_st) in archived_pairs:
            hit = archived_pairs[(p_st, c_st)]
            sim_pct = 78
        if hit is not None:
            # Avoid matching a turn against itself
            if hit["chat_id"] == active_chat_id_hint and hit["turn_index"] == int(upto[k].get("turn_index", k + 1)):
                continue
            m_name, m_sum = _resolve_chat_name_and_summary(
                hit["chat_id"],
                chat_metadata_map=chat_metadata_map,
            )
            memory_echo = {
                "detected": True,
                "matched_chat_id": hit["chat_id"],
                "matched_chat_name": m_name,
                "matched_chat_goal_summary": m_sum,
                "matched_turn_index": hit["turn_index"],
                "memory_kind": hit["memory_kind"],
                "pattern_label": hit["pattern_label"],
                "similarity_pct": sim_pct,
            }
            break

    # 7. 4 Long-Horizon & Cross-Memory Causal Behaviors
    unverified_edits = sum(1 for k in range(onset_pos, len(upto)) if active_states[k] == "EDIT" and (k == len(upto) - 1 or active_states[k + 1] != "VERIFY"))
    error_turns = sum(1 for k in range(onset_pos, len(upto)) if active_states[k] == "ERROR")
    carry_score = int(round(min(100.0, (45.0 if cross_chat_origin else 0.0) + 22.0 * error_turns + 15.0 * unverified_edits)))
    if status == "steady" and error_turns == 0:
        carry_score = min(carry_score, 15)

    # Goal erosion across session (+ prior chats)
    all_prompt_divs = [float(t.get("prompt_drift_score") or 0.0) for pc in prior_chats for t in (pc.get("turns") or [])] + [p for _, p, _ in tri_scores]
    if len(all_prompt_divs) >= 4:
        early_mean = float(np.mean(all_prompt_divs[: max(1, len(all_prompt_divs) // 3)]))
        late_mean = float(np.mean(all_prompt_divs[-max(1, len(all_prompt_divs) // 3) :]))
        erosion_pct = int(round(np.clip(100.0 * max(0.0, late_mean - early_mean) * 1.4, 0.0, 100.0)))
    else:
        erosion_pct = int(round(np.clip(100.0 * max(0.0, pr_sel - 0.25), 0.0, 100.0)))

    # User-Agent Feedback Loop Directionality
    th_0, pr_0, al_0 = tri_scores[onset_pos]
    prev_clean = onset_pos == 0 or (tri_scores[onset_pos - 1][0] < 0.38 and tri_scores[onset_pos - 1][2] < 0.38)
    agent_before_user = any(
        k > 0 and (tri_scores[k - 1][2] >= 0.42 or active_states[k - 1] == "ERROR") and tri_scores[k][1] >= 0.45
        for k in range(max(1, onset_pos), len(upto))
    )

    onset_raw_prompt = str(
        upto[onset_pos].get("prompt_excerpt")
        or upto[onset_pos].get("task_prompt")
        or ""
    ).strip()
    onset_ask = onset_raw_prompt[:75].rstrip() + ("..." if len(onset_raw_prompt) > 75 else "")
    onset_quote = f" ('{onset_ask}')" if onset_ask else ""

    if status == "steady":
        primary_cat = "steady_aligned"
        primary_lbl = "Steady & Aligned"
        plain_narr = f"All {len(upto)} turns stayed focused on your conversation{onset_quote}."
        loop_score = 0
        loop_detail = "Conversation stayed aligned with no drift loop."
    elif agent_before_user:
        primary_cat = "agent_omission_triggered_user_retry"
        primary_lbl = "Agent Omission → User Retry"
        plain_narr = f"An incomplete step at Turn {onset_turn}{onset_quote} led to follow-up corrections."
        loop_score = 84
        loop_detail = f"Gap at Turn {onset_turn}{onset_quote} led to follow-up corrections."
    elif pr_0 >= 0.50 and prev_clean:
        primary_cat = "user_prompt_triggered_shift"
        primary_lbl = "User-Prompt Triggered"
        plain_narr = f"Your Turn {onset_turn} request{onset_quote} shifted the conversation scope."
        loop_score = 68
        loop_detail = f"Turn {onset_turn} request{onset_quote} shifted scope ({int(round(pr_0 * 100))}%)."
    elif active_states[onset_pos] == "ERROR" or error_turns > 0:
        primary_cat = "tool_error_cascade"
        primary_lbl = "Tool-Error Cascade"
        plain_narr = f"An unresolved error at Turn {onset_turn}{onset_quote} triggered retries and drift."
        loop_score = 78
        loop_detail = f"{error_turns} failing turn(s) followed Turn {onset_turn}{onset_quote}."
    else:
        primary_cat = "autonomous_planner_drift"
        primary_lbl = "Autonomous Planner Drift"
        plain_narr = f"At Turn {onset_turn}{onset_quote}, the assistant's focus shifted even though your request stayed consistent."
        loop_score = 54
        loop_detail = f"Assistant focus shifted at Turn {onset_turn}{onset_quote} while prompt stayed steady ({int(round(pr_0 * 100))}%)."

    # Counterfactual do(onset = STEADY) impact
    if status == "steady":
        cf_saved_pct = 0
        cf_sentence = "Session is on track — no intervention needed."
    else:
        cur_risk = max(th_sel, al_sel, 0.35)
        span = max(0, (len(upto) - 1) - onset_pos)
        decay = 0.92 ** min(span, 6)
        raw_cf = 100.0 * ((cur_risk - 0.14) / max(0.20, cur_risk)) * (0.65 + 0.35 * decay)
        cf_saved_pct = int(round(max(18.0, min(92.0, raw_cf))))
        cf_sentence = f"Fixing or rewinding just before Turn {onset_turn} would remove ~{cf_saved_pct}% of current drift."

    behaviors = [
        {
            "key": "carry_over_debt",
            "label": "Carry-Over Debt",
            "score_pct": carry_score,
            "active": carry_score >= 35,
            "plain_detail": cross_chat_origin["summary"] if cross_chat_origin else f"{error_turns} error(s) & {unverified_edits} unverified edit(s) since Turn {onset_turn}.",
        },
        {
            "key": "memory_echo",
            "label": "Old-Memory Echo",
            "score_pct": int(memory_echo["similarity_pct"]),
            "active": bool(memory_echo["detected"]),
            "plain_detail": (
                f'Repeated {memory_echo["memory_kind"]} pattern ({memory_echo["pattern_label"]}) from "{memory_echo["matched_chat_name"]}" Turn {memory_echo["matched_turn_index"]}.'
                if memory_echo["detected"]
                else "No repeat of previously rejected or superseded mistakes."
            ),
        },
        {
            "key": "goal_erosion",
            "label": "Long-Horizon Erosion",
            "score_pct": erosion_pct,
            "active": erosion_pct >= 35,
            "plain_detail": f"{erosion_pct}% gradual goal drift accumulated across session history.",
        },
        {
            "key": "feedback_loop",
            "label": primary_lbl,
            "score_pct": loop_score,
            "active": status != "steady",
            "plain_detail": loop_detail,
        },
    ]

    # 8. Causal Chain Nodes (This Chat & Cross-Chat Lineage)
    mid_pos = min(len(upto) - 1, onset_pos + max(1, (len(upto) - 1 - onset_pos) // 2))
    mid_tidx = int(upto[mid_pos].get("turn_index", mid_pos + 1))
    if status == "steady":
        causal_chain_nodes = [
            {
                "step_label": "Session Health",
                "chat_id": active_chat_id_hint,
                "turn_index": sel_tidx,
                "title": f"Turns 1–{sel_tidx} ({active_states[-1]})",
                "detail": "Steady & aligned — no deviation detected",
                "score_pct": int(round(th_sel * 100)),
                "kind": "steady",
            }
        ]
    else:
        causal_chain_nodes = [
            {
                "step_label": "1. Root Trigger",
                "chat_id": active_chat_id_hint,
                "turn_index": onset_turn,
                "title": f"Turn {onset_turn} ({active_states[onset_pos]})",
                "detail": primary_lbl,
                "score_pct": int(round(max(th_0, pr_0, al_0) * 100)),
                "kind": "origin",
            },
            {
                "step_label": "2. Propagation",
                "chat_id": active_chat_id_hint,
                "turn_index": mid_tidx,
                "title": f"Turn {mid_tidx} ({regimes[mid_pos].title()})",
                "detail": f"Loop risk {_loop_risk_from_matrix(p_chat, chat_counts)}%",
                "score_pct": int(round(max(tri_scores[mid_pos]) * 100)),
                "kind": "mid",
            },
            {
                "step_label": "3. Outcome",
                "chat_id": active_chat_id_hint,
                "turn_index": sel_tidx,
                "title": f"Turn {sel_tidx} ({active_states[-1]})",
                "detail": f"Counterfactual: -{cf_saved_pct}%",
                "score_pct": int(round(max(th_sel, al_sel) * 100)),
                "kind": "outcome",
            },
        ]

    causal_chain_lineage_nodes = list(causal_chain_nodes)
    if cross_chat_origin:
        causal_chain_lineage_nodes.insert(
            0,
            {
                "step_label": "0. Prior Chat",
                "chat_id": cross_chat_origin["chat_id"],
                "chat_name": cross_chat_origin["chat_name"],
                "turn_index": cross_chat_origin["turn_index"],
                "title": f"{cross_chat_origin['chat_name'][:22]} (T{cross_chat_origin['turn_index']})",
                "detail": "Carry-over debt",
                "score_pct": carry_score,
                "kind": "prior",
            },
        )
    elif memory_echo["detected"]:
        causal_chain_lineage_nodes.insert(
            0,
            {
                "step_label": "0. Old Memory",
                "chat_id": memory_echo["matched_chat_id"],
                "chat_name": memory_echo["matched_chat_name"],
                "turn_index": memory_echo["matched_turn_index"] or 1,
                "title": f"{memory_echo['matched_chat_name'][:22]} (T{memory_echo['matched_turn_index']})",
                "detail": f"{memory_echo['memory_kind'].title()} echo",
                "score_pct": int(memory_echo["similarity_pct"]),
                "kind": "echo",
            },
        )

    # 9. Lineage Timeline Nodes (capped <= 12, always referenced by Chat Name + Goal Summary)
    lineage_nodes: list[dict[str, Any]] = []
    for pc in prior_chats[-6:]:
        pt = pc.get("turns") or []
        if not pt:
            continue
        mean_d = int(round(100.0 * float(np.mean([float(x.get("unified_drift_score") or 0.0) for x in pt]))))
        end_st = _classify_turn_workflow(pt[-1].get("tool_events"))
        first_prompt = strip_prompt_wrappers(str(pt[0].get("task_prompt") or "")).strip()
        pc_cid = str(pc["chat_id"])
        pc_name, pc_sum = _resolve_chat_name_and_summary(
            pc_cid,
            explicit_name=str(pc.get("chat_name") or ""),
            explicit_summary=str(pc.get("chat_goal_summary") or ""),
            fallback_prompt=first_prompt,
            chat_metadata_map=chat_metadata_map,
        )
        lineage_nodes.append(
            {
                "node_type": "prior_chat",
                "chat_id": pc_cid,
                "chat_name": pc_name,
                "chat_goal_summary": pc_sum,
                "turn_index": int(pt[-1].get("turn_index", 1)),
                "label": pc_name,
                "topic": pc_name,
                "turn_count": len(pt),
                "mean_drift_pct": mean_d,
                "end_state": end_st,
                "carry_over": bool(cross_chat_origin and cross_chat_origin["chat_id"] == pc_cid),
            }
        )
    if archived_turns:
        echo_cid = memory_echo["matched_chat_id"] or str(archived_turns[-1].get("chat_id") or "")
        echo_name, echo_sum = _resolve_chat_name_and_summary(
            echo_cid,
            explicit_name=str(memory_echo.get("matched_chat_name") or ""),
            explicit_summary=str(memory_echo.get("matched_chat_goal_summary") or ""),
            fallback_prompt=str(archived_turns[-1].get("task_prompt") or ""),
            chat_metadata_map=chat_metadata_map,
        )
        lineage_nodes.append(
            {
                "node_type": "old_memory",
                "chat_id": echo_cid,
                "chat_name": echo_name,
                "chat_goal_summary": echo_sum,
                "turn_index": memory_echo["matched_turn_index"] or int(archived_turns[-1].get("turn_index") or 1),
                "label": f"Archived: {echo_name[:22]} ({len(archived_turns)}t)",
                "turn_count": len(archived_turns),
                "mean_drift_pct": int(memory_echo["similarity_pct"]) if memory_echo["detected"] else 0,
                "end_state": "ECHO" if memory_echo["detected"] else "ARCHIVE",
                "carry_over": bool(memory_echo["detected"]),
            }
        )
    active_first_p = str(upto[0].get("task_prompt") or "") if upto else ""
    eff_active_name, eff_active_sum = _resolve_chat_name_and_summary(
        active_chat_id_hint,
        explicit_name=active_chat_name,
        fallback_prompt=active_first_p,
        chat_metadata_map=chat_metadata_map,
    )
    lineage_nodes.append(
        {
            "node_type": "active_chat",
            "chat_id": active_chat_id_hint,
            "chat_name": eff_active_name,
            "chat_goal_summary": eff_active_sum,
            "turn_index": onset_turn,
            "label": eff_active_name,
            "turn_count": len(upto),
            "mean_drift_pct": int(round(100.0 * float(np.mean([th for th, _, _ in tri_scores])))),
            "end_state": active_states[-1],
            "carry_over": status != "steady",
        }
    )

    markov_chat = _summarize_markov_view(chat_counts, p_chat, p_ref, active_states[-1], regimes)
    markov_lineage = _summarize_markov_view(lineage_counts, p_lineage, p_ref, active_states[-1], regimes)
    markov_lineage["lineage_nodes"] = lineage_nodes[:12]

    quick_trace_step = {
        "stage": 6,
        "title": (
            "Step 6 — Session Flow & Stability Check"
            if status == "steady"
            else "Step 6 — Where Deviation Started & Impact"
        ),
        "simple_analogy": (
            f"Checked all {len(upto)} turn(s) in this chat to verify whether any workflow loop or early deviation started."
            if status == "steady"
            else f"Traced the workflow transitions across {len(upto)} turn(s) in this chat to pinpoint where drift first began."
        ),
        "formula": "",
        "quick_trace": "",
        "live_substitution": (
            f"Turns 1–{sel_tidx}: Steady & aligned across {len(upto)} turn(s) ({markov_chat['total_transitions']} observed transition(s), stuck-loop risk {markov_chat['loop_risk_pct']}%). {cf_sentence}"
            if status == "steady"
            else (
                f"Turn {sel_tidx}: Deviation began at Turn {onset_turn} ({primary_lbl}). "
                + (f"Caught {lead_turns} turn(s) before visible break at Turn {visible_break_turn}. " if visible_break_turn else "")
                + f"Stuck-loop risk: {markov_chat['loop_risk_pct']}%. "
                + (f"Old-Memory Echo: {memory_echo['pattern_label']} ({memory_echo['similarity_pct']}% match). " if memory_echo["detected"] else "")
                + cf_sentence
            )
        ),
        "interpretation": (
            "No intervention needed on this conversation."
            if status == "steady"
            else "Rewinding to just before the onset turn stops the root cause instead of patching symptoms."
        ),
    }

    return {
        "status": status,
        "onset_turn": onset_turn,
        "visible_break_turn": visible_break_turn,
        "lead_turns": lead_turns,
        "root_cause_rewind_turn": root_cause_rewind_turn,
        "visible_break_rewind_turn": visible_break_rewind_turn,
        "cross_chat_origin": cross_chat_origin,
        "memory_echo": memory_echo,
        "primary_cause_category": primary_cat,
        "primary_cause_label": primary_lbl,
        "plain_narrative": plain_narr,
        "counterfactual_saved_pct": cf_saved_pct,
        "counterfactual_sentence": cf_sentence,
        "behaviors": behaviors,
        "causal_chain_nodes": causal_chain_nodes,
        "causal_chain_lineage_nodes": causal_chain_lineage_nodes,
        "markov_chat": markov_chat,
        "markov_lineage": markov_lineage,
        "quick_trace_step": quick_trace_step,
    }
