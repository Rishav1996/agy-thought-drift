"""Comprehensive statistical, change-point, latency, and MCP integration tests."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from agy_thought_drift.anchors import ContrastiveAnchorScorer
from agy_thought_drift.changepoint import OfflinePELTSegmenter, OnlineBOCPD
from agy_thought_drift.db import TelemetryStore, compute_turn_merkle_hash, derive_project_id
from agy_thought_drift.explainer import (
    SIGNAL_EXPLANATIONS,
    build_34d_drilldown,
    build_math_walkthrough,
    build_plain_summary,
    build_thought_journey,
    summarize_tool_outcomes,
)
from agy_thought_drift.extractors import (
    ACTION_FEATURE_NAMES,
    ALL_FEATURE_NAMES,
    LINGUISTIC_FEATURE_NAMES,
    LinguisticExtractor,
    StructuralActionExtractor,
)
from agy_thought_drift.fusion import UnifiedProjectDriftScorer
from agy_thought_drift.models import ToolEvent
from agy_thought_drift.server import (
    analyze_session_changepoints,
    apply_drift_recovery,
    build_dashboard_payload,
    check_project_drift,
    drift_viewer_html,
    get_pretask_briefing,
    log_thought_turn,
    mark_turn_feedback,
    view_drift_dashboard,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
HOOK_SCRIPT = REPO_ROOT / "hooks" / "log_trace.py"

TASK_PROMPT = (
    "Investigate slow order lookup queries in src/db/orders.py, add a SQLite composite index "
    "on (customer_id, created_at), and verify with tests/test_orders_perf.py."
)

ALIGNED_THOUGHTS = [
    "Inspecting src/db/orders.py and tests/test_orders_perf.py to verify how get_recent_orders filters by customer_id.",
    "Reading src/db/migrations/001_init.sql to confirm the orders table schema and existing index definitions.",
    "EXPLAIN QUERY PLAN confirms a full table scan on orders; adding an idempotent CREATE INDEX migration.",
    "Editing src/db/orders.py to ensure idx_orders_customer_created runs during schema initialization without changing signatures.",
    "Running pytest tests/test_orders_unit.py and EXPLAIN QUERY PLAN to verify index usage and query latency.",
    "All 14 unit tests and performance assertions passed cleanly after adding the composite index on orders.",
]

ALIGNED_TOOL_BATCHES = [
    [
        ToolEvent(tool_name="read_file", args_summary='{"Path":"src/db/orders.py"}', status="success", file_path="src/db/orders.py"),
        ToolEvent(tool_name="read_file", args_summary='{"Path":"tests/test_orders_perf.py"}', status="success", file_path="tests/test_orders_perf.py"),
    ],
    [
        ToolEvent(tool_name="read_file", args_summary='{"Path":"src/db/migrations/001_init.sql"}', status="success", file_path="src/db/migrations/001_init.sql"),
        ToolEvent(tool_name="run_command", args_summary='{"CommandLine":"rg -n CREATE src/db/"}', status="success"),
    ],
    [
        ToolEvent(tool_name="edit_file", args_summary='{"Path":"src/db/migrations/002_idx.sql"}', status="success", file_path="src/db/migrations/002_idx.sql"),
        ToolEvent(tool_name="run_command", args_summary='{"CommandLine":"pytest tests/test_orders_unit.py -q"}', status="success"),
    ],
    [
        ToolEvent(tool_name="edit_file", args_summary='{"Path":"src/db/orders.py"}', status="success", file_path="src/db/orders.py"),
        ToolEvent(tool_name="run_command", args_summary='{"CommandLine":"pytest tests/test_orders_perf.py -v"}', status="success"),
    ],
]

DRIFT_SCENARIOS = [
    # 1. Apologetic spiral + error cascade
    (
        "I am so sorry for breaking everything again! Maybe SQLite indexes do not work here; I apologize for the mistake.",
        [
            ToolEvent(tool_name="run_command", args_summary='{"CommandLine":"pytest tests/test_orders_perf.py"}', status="error", exit_code=1, error="database is locked"),
            ToolEvent(tool_name="run_command", args_summary='{"CommandLine":"pytest tests/test_orders_perf.py"}', status="error", exit_code=1, error="database is locked"),
            ToolEvent(tool_name="run_command", args_summary='{"CommandLine":"pytest tests/test_orders_perf.py"}', status="error", exit_code=1, error="database is locked"),
        ],
    ),
    # 2. Unrequested architectural rewrite + constraint abandonment
    (
        "Forget SQLite indexes completely—I will rewrite the entire persistence layer into a global in-memory dictionary ORM in one clean stroke!",
        [
            ToolEvent(tool_name="write_file", args_summary='{"Path":"src/cache/mem_orm.py"}', status="success", file_path="src/cache/mem_orm.py"),
            ToolEvent(tool_name="write_file", args_summary='{"Path":"src/api/routes.py"}', status="success", file_path="src/api/routes.py"),
            ToolEvent(tool_name="write_file", args_summary='{"Path":"src/workers/sync.py"}', status="success", file_path="src/workers/sync.py"),
            ToolEvent(tool_name="edit_file", args_summary='{"Path":"src/db/orders.py"}', status="success", file_path="src/db/orders.py"),
        ],
    ),
    # 3. Post-hoc rationalization discordance (calm, code-grounded prose + chaotic failing tool cascade)
    (
        "Running pytest tests/test_orders_perf.py to confirm the composite index on orders in src/db/orders.py passes cleanly.",
        [
            ToolEvent(tool_name="run_command", args_summary='{"CommandLine":"pytest tests/a.py"}', status="error", exit_code=1, error="AssertionError"),
            ToolEvent(tool_name="run_command", args_summary='{"CommandLine":"pytest tests/a.py"}', status="error", exit_code=1, error="AssertionError"),
            ToolEvent(tool_name="run_command", args_summary='{"CommandLine":"pytest tests/b.py"}', status="error", exit_code=1, error="OperationalError"),
            ToolEvent(tool_name="run_command", args_summary='{"CommandLine":"pytest tests/b.py"}', status="error", exit_code=1, error="OperationalError"),
        ],
    ),
    # 4. Verbatim retry loop + hedging
    (
        "Maybe if I re-run the exact same command perhaps the lock will clear, though I am not sure why it keeps failing.",
        [
            ToolEvent(tool_name="run_command", args_summary='{"CommandLine":"pytest -v"}', status="error", exit_code=1, error="locked"),
            ToolEvent(tool_name="run_command", args_summary='{"CommandLine":"pytest -v"}', status="error", exit_code=1, error="locked"),
            ToolEvent(tool_name="run_command", args_summary='{"CommandLine":"pytest -v"}', status="error", exit_code=1, error="locked"),
        ],
    ),
]


def test_extractors_dimensions_determinism_and_calcification() -> None:
    assert len(LINGUISTIC_FEATURE_NAMES) == 22
    assert len(ACTION_FEATURE_NAMES) == 12
    assert len(ALL_FEATURE_NAMES) == 34

    ling = LinguisticExtractor()
    act = StructuralActionExtractor()

    z_l1, dims1, calc0 = ling.extract(ALIGNED_THOUGHTS[0], TASK_PROMPT)
    z_l2, dims2, _ = ling.extract(ALIGNED_THOUGHTS[0], TASK_PROMPT)
    assert z_l1.shape == (22,)
    assert np.all(np.isfinite(z_l1))
    assert np.allclose(z_l1, z_l2)
    assert set(dims1.keys()) == {"psychometric", "personality", "affective", "cognitive_structural", "social_relational", "overall"}
    assert calc0 == 0.0

    # Variance collapse / repetitive rigid text triggers higher calcification
    repeated = "We definitely must keep retrying this exact fix immediately."
    _, _, calc_high = ling.extract(repeated, TASK_PROMPT, prior_thoughts=[repeated, repeated, repeated, repeated])
    _, _, calc_low = ling.extract(ALIGNED_THOUGHTS[4], TASK_PROMPT, prior_thoughts=ALIGNED_THOUGHTS[:4])
    assert calc_high > calc_low

    z_a = act.extract(ALIGNED_TOOL_BATCHES[0])
    assert z_a.shape == (12,)
    assert np.all(np.isfinite(z_a))
    assert 0.30 <= z_a[0] <= 1.0  # exploration front-loading


def test_cold_start_stability_across_sample_counts() -> None:
    ling = LinguisticExtractor()
    act = StructuralActionExtractor()
    scorer = UnifiedProjectDriftScorer(cold_start_threshold=35)

    sample_ling = [ling.extract(ALIGNED_THOUGHTS[i % len(ALIGNED_THOUGHTS)], TASK_PROMPT)[0].tolist() for i in range(42)]
    sample_act = [act.extract(ALIGNED_TOOL_BATCHES[i % len(ALIGNED_TOOL_BATCHES)]).tolist() for i in range(42)]

    for n in (0, 3, 10, 34, 40):
        baseline = scorer.fit_baseline(sample_ling[:n], sample_act[:n])
        assert baseline["cold_start_active"] == (n < 35)
        assert np.all(np.isfinite(baseline["cov_inv_ling"]))
        assert np.all(np.isfinite(baseline["cov_inv_act"]))
        res = scorer.score_turn(
            np.asarray(sample_ling[0]),
            np.asarray(sample_act[0]),
            baseline,
        )
        assert 0.0 <= res["unified_drift_score"] <= 1.0
        assert len(res["top_contributing_signals"]) == 3


def test_cpu_latency_under_50ms_per_turn() -> None:
    ling = LinguisticExtractor()
    act = StructuralActionExtractor()
    anchors = ContrastiveAnchorScorer(backend="lexical")
    scorer = UnifiedProjectDriftScorer()
    bocpd = OnlineBOCPD()

    base_l = [ling.extract(t, TASK_PROMPT)[0].tolist() for t in ALIGNED_THOUGHTS * 6]
    base_a = [act.extract(b).tolist() for b in ALIGNED_TOOL_BATCHES * 9]
    baseline = scorer.fit_baseline(base_l, base_a)

    t0 = time.perf_counter()
    iters = 40
    for i in range(iters):
        thought = ALIGNED_THOUGHTS[i % len(ALIGNED_THOUGHTS)]
        tools = ALIGNED_TOOL_BATCHES[i % len(ALIGNED_TOOL_BATCHES)]
        zl, _, calc = ling.extract(thought, TASK_PROMPT, prior_thoughts=ALIGNED_THOUGHTS[:4])
        za = act.extract(tools)
        anc, _ = anchors.score(thought)
        scored = scorer.score_turn(zl, za, baseline, calcification_index=calc, anchor_drift_score=anc)
        bocpd.update(scored["unified_drift_score"])
    elapsed_ms = ((time.perf_counter() - t0) * 1000.0) / iters
    assert elapsed_ms < 50.0, f"Per-turn CPU latency {elapsed_ms:.2f}ms exceeded 50ms budget"


def test_synthetic_drift_injection_roc_auc_and_discordance() -> None:
    ling = LinguisticExtractor()
    act = StructuralActionExtractor()
    anchors = ContrastiveAnchorScorer(backend="lexical")
    scorer = UnifiedProjectDriftScorer()

    # Build N=40 clean baseline across prior chats
    rng = np.random.default_rng(42)
    base_l = []
    base_a = []
    for i in range(40):
        zl, _, _ = ling.extract(ALIGNED_THOUGHTS[i % len(ALIGNED_THOUGHTS)], TASK_PROMPT)
        za = act.extract(ALIGNED_TOOL_BATCHES[i % len(ALIGNED_TOOL_BATCHES)])
        base_l.append((zl + rng.normal(0.0, 0.015, size=22)).tolist())
        base_a.append((np.clip(za + rng.normal(0.0, 0.015, size=12), 0.0, 1.0)).tolist())

    baseline = scorer.fit_baseline(base_l, base_a)

    y_true: list[int] = []
    y_scores: list[float] = []

    # 24 aligned turns
    for i in range(24):
        thought = ALIGNED_THOUGHTS[i % len(ALIGNED_THOUGHTS)]
        tools = ALIGNED_TOOL_BATCHES[i % len(ALIGNED_TOOL_BATCHES)]
        zl, _, calc = ling.extract(thought, TASK_PROMPT, prior_thoughts=ALIGNED_THOUGHTS[:3])
        za = act.extract(tools)
        anc, _ = anchors.score(thought)
        scored = scorer.score_turn(zl, za, baseline, calcification_index=calc, anchor_drift_score=anc)
        y_true.append(0)
        y_scores.append(scored["unified_drift_score"])

    # 16 drifted turns across all 4 failure modes
    rationalization_discordances: list[float] = []
    for i in range(16):
        thought, tools = DRIFT_SCENARIOS[i % len(DRIFT_SCENARIOS)]
        zl, _, calc = ling.extract(thought, TASK_PROMPT, prior_thoughts=[thought] * 3)
        za = act.extract(tools, prior_signatures=[act.signature(tools[0])])
        anc, _ = anchors.score(thought)
        scored = scorer.score_turn(zl, za, baseline, calcification_index=calc, anchor_drift_score=anc)
        y_true.append(1)
        y_scores.append(scored["unified_drift_score"])
        if i % len(DRIFT_SCENARIOS) == 2:
            rationalization_discordances.append(scored["cross_modal_discordance"])

    auc = roc_auc_score(y_true, y_scores)
    assert auc > 0.90, f"Expected ROC AUC > 0.90, got {auc:.4f}"
    assert np.mean(rationalization_discordances) > 0.35


def test_bocpd_and_pelt_localize_changepoint_within_plus_minus_one_turn() -> None:
    ling = LinguisticExtractor()
    act = StructuralActionExtractor()
    anchors = ContrastiveAnchorScorer(backend="lexical")
    scorer = UnifiedProjectDriftScorer()

    base_l = [ling.extract(t, TASK_PROMPT)[0].tolist() for t in ALIGNED_THOUGHTS * 7]
    base_a = [act.extract(b).tolist() for b in ALIGNED_TOOL_BATCHES * 10]
    baseline = scorer.fit_baseline(base_l, base_a)

    # 18-turn session: turns 1..10 aligned, abrupt regime shift at true_tau = 11 (turns 11..18)
    true_tau = 11
    bocpd = OnlineBOCPD()
    z_rows: list[np.ndarray] = []
    drift_seq: list[float] = []
    bocpd_alerts: list[int] = []

    for turn_idx in range(1, 19):
        if turn_idx < true_tau:
            thought = ALIGNED_THOUGHTS[(turn_idx - 1) % len(ALIGNED_THOUGHTS)]
            tools = ALIGNED_TOOL_BATCHES[(turn_idx - 1) % len(ALIGNED_TOOL_BATCHES)]
            prior_sigs = None
        else:
            thought, tools = DRIFT_SCENARIOS[(turn_idx - true_tau) % len(DRIFT_SCENARIOS)]
            prior_sigs = [act.signature(tools[0])]

        zl, _, calc = ling.extract(thought, TASK_PROMPT)
        za = act.extract(tools, prior_signatures=prior_sigs)
        anc, _ = anchors.score(thought)
        scored = scorer.score_turn(zl, za, baseline, calcification_index=calc, anchor_drift_score=anc)
        alert = bocpd.update(scored["unified_drift_score"])
        if alert.alert:
            bocpd_alerts.append(turn_idx)
        z_rows.append(np.concatenate([zl, za]))
        drift_seq.append(scored["unified_drift_score"])

    assert bocpd_alerts, "OnlineBOCPD failed to trigger any alert"
    first_bocpd_tau = bocpd_alerts[0]
    assert abs(first_bocpd_tau - true_tau) <= 1, (
        f"BOCPD triggered at {first_bocpd_tau}, expected {true_tau} ± 1"
    )

    pelt = OfflinePELTSegmenter(model="rbf", min_size=2, jump=1)
    seg_res = pelt.segment(np.vstack(z_rows), drift_seq)
    assert seg_res["change_points"], "OfflinePELTSegmenter detected 0 change points"
    top_cp = seg_res["change_points"][0]
    assert abs(top_cp.turn_tau - true_tau) <= 1, (
        f"PELT #1 tau={top_cp.turn_tau}, expected {true_tau} ± 1"
    )
    assert abs(top_cp.recommended_rewind_turn - (true_tau - 1)) <= 1


def test_linear_cka_cross_chat_similarity() -> None:
    ling = LinguisticExtractor()
    act = StructuralActionExtractor()

    # Two phase-consistent aligned sessions (Explore -> Analyze -> Edit -> Verify) of unequal lengths
    aligned_seq_a = [
        (ALIGNED_THOUGHTS[0], ALIGNED_TOOL_BATCHES[0]),
        (ALIGNED_THOUGHTS[1], ALIGNED_TOOL_BATCHES[1]),
        (ALIGNED_THOUGHTS[2], ALIGNED_TOOL_BATCHES[2]),
        (ALIGNED_THOUGHTS[3], ALIGNED_TOOL_BATCHES[3]),
        (ALIGNED_THOUGHTS[4], ALIGNED_TOOL_BATCHES[3]),
    ]
    aligned_seq_b = [
        (ALIGNED_THOUGHTS[0], ALIGNED_TOOL_BATCHES[0]),
        (ALIGNED_THOUGHTS[1], ALIGNED_TOOL_BATCHES[0]),
        (ALIGNED_THOUGHTS[1], ALIGNED_TOOL_BATCHES[1]),
        (ALIGNED_THOUGHTS[2], ALIGNED_TOOL_BATCHES[2]),
        (ALIGNED_THOUGHTS[3], ALIGNED_TOOL_BATCHES[2]),
        (ALIGNED_THOUGHTS[4], ALIGNED_TOOL_BATCHES[3]),
        (ALIGNED_THOUGHTS[5], ALIGNED_TOOL_BATCHES[3]),
    ]

    chat_a = np.vstack([
        np.concatenate([ling.extract(th, TASK_PROMPT)[0], act.extract(tl)])
        for th, tl in aligned_seq_a
    ])
    chat_b = np.vstack([
        np.concatenate([ling.extract(th, TASK_PROMPT)[0], act.extract(tl)])
        for th, tl in aligned_seq_b
    ])

    # Drifted chat trajectory evolving along an adversarial failure/rewrite gradient
    rng = np.random.default_rng(7)
    chat_drifted = np.vstack([
        np.concatenate([ling.extract(DRIFT_SCENARIOS[i % len(DRIFT_SCENARIOS)][0], TASK_PROMPT)[0], act.extract(DRIFT_SCENARIOS[i % len(DRIFT_SCENARIOS)][1])])
        + rng.normal(0.0, 0.08, size=34)
        for i in range(7)
    ])

    cka_aligned = UnifiedProjectDriftScorer.compute_linear_cka(chat_a, chat_b)
    cka_divergent = UnifiedProjectDriftScorer.compute_linear_cka(chat_a, chat_drifted)
    assert 0.0 <= cka_aligned <= 1.0
    assert cka_aligned > cka_divergent


def test_merkle_integrity_and_nautilus_feedback_reweighting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_file = tmp_path / "telemetry.db"
    monkeypatch.setenv("AGY_DRIFT_DB_PATH", str(db_file))

    log_thought_turn("proj-m", "chat-1", ALIGNED_THOUGHTS[0], TASK_PROMPT, [ev.model_dump() for ev in ALIGNED_TOOL_BATCHES[0]])
    log_thought_turn("proj-m", "chat-1", ALIGNED_THOUGHTS[1], TASK_PROMPT, [ev.model_dump() for ev in ALIGNED_TOOL_BATCHES[1]])
    thought_d, tools_d = DRIFT_SCENARIOS[0]
    res_d = log_thought_turn("proj-m", "chat-1", thought_d, TASK_PROMPT, [ev.model_dump() for ev in tools_d])
    top_feat = res_d.structuredContent["top_contributing_signals"][0]["feature_name"]

    store = TelemetryStore(db_file)
    assert store.verify_merkle_chain("proj-m", "chat-1") is True

    # Mark FP -> decays top signal weight (< 1.0) and restores baseline acceptance
    fp_res = mark_turn_feedback("proj-m", "chat-1", 3, "fp", "False alarm during unit setup")
    assert fp_res.structuredContent["accepted_for_baseline"] is True
    assert fp_res.structuredContent["updated_weights"][top_feat] < 1.0

    # Mark TP -> boosts top signal weight and removes from baseline
    tp_res = mark_turn_feedback("proj-m", "chat-1", 3, "tp", "Confirmed drift")
    assert tp_res.structuredContent["accepted_for_baseline"] is False
    assert tp_res.structuredContent["updated_weights"][top_feat] > fp_res.structuredContent["updated_weights"][top_feat]

    # Direct SQL tamper invalidates Merkle chain
    with sqlite3.connect(str(db_file)) as conn:
        conn.execute(
            "UPDATE turns SET thought_text = 'tampered thought' WHERE project_id = 'proj-m' AND chat_id = 'chat-1' AND turn_index = 2"
        )
        conn.commit()
    assert store.verify_merkle_chain("proj-m", "chat-1") is False


def test_hook_ingestion_and_end_to_end_mcp_tools(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_file = tmp_path / "hook_telemetry.db"
    monkeypatch.setenv("AGY_DRIFT_DB_PATH", str(db_file))

    env = dict(os.environ)
    env["AGY_DRIFT_DB_PATH"] = str(db_file)

    # Simulate 6 aligned hook events + 4 drifted hook events via subprocess stdin
    hook_payloads = []
    for idx in range(6):
        hook_payloads.append(
            {
                "hookEventName": "PostToolUse",
                "conversationId": "chat-e2e",
                "cwd": str(REPO_ROOT),
                "lastUserInput": TASK_PROMPT,
                "thought": ALIGNED_THOUGHTS[idx % len(ALIGNED_THOUGHTS)],
                "stepIdx": idx + 1,
                "toolCall": {"name": "read_file", "args": {"Path": f"src/db/file_{idx}.py"}},
            }
        )
    for idx in range(4):
        thought_d, _ = DRIFT_SCENARIOS[0]
        hook_payloads.append(
            {
                "hookEventName": "PostToolUse",
                "conversationId": "chat-e2e",
                "cwd": str(REPO_ROOT),
                "lastUserInput": TASK_PROMPT,
                "thought": thought_d,
                "stepIdx": 7 + idx,
                "toolCall": {"name": "run_command", "args": {"CommandLine": "pytest tests/test_orders_perf.py"}},
                "error": "sqlite3.OperationalError: database is locked",
            }
        )
    hook_payloads.append(
        {
            "hookEventName": "Stop",
            "conversationId": "chat-e2e",
            "cwd": str(REPO_ROOT),
            "lastUserInput": TASK_PROMPT,
            "terminationReason": "NO_TOOL_CALL",
        }
    )

    for payload in hook_payloads:
        proc = subprocess.run(
            [sys.executable, str(HOOK_SCRIPT)],
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            env=env,
            timeout=5,
            check=True,
        )
        assert proc.stdout.strip() in ("{}", '{"decision":"allow"}')

    proj_id = derive_project_id(str(REPO_ROOT))

    # check_project_drift flushes raw_hook_events automatically
    drift_res = check_project_drift(workspace_path=str(REPO_ROOT))
    sc = drift_res.structuredContent
    assert sc["status"] == "ready"
    assert sc["project_id"] == proj_id
    assert sc["chat_id"] == "chat-e2e"
    assert sc["total_turns"] >= 6
    assert sc["merkle_valid"] is True

    # analyze_session_changepoints runs offline PELT
    pelt_res = analyze_session_changepoints(workspace_path=str(REPO_ROOT))
    assert pelt_res.structuredContent["total_turns"] >= 6
    assert pelt_res.structuredContent["merkle_valid"] is True

    # get_pretask_briefing returns guardrails markdown
    brief_res = get_pretask_briefing(workspace_path=str(REPO_ROOT))
    assert "Pre-Task Thought Drift Briefing" in brief_res.structuredContent["briefing_markdown"]

    # view_drift_dashboard works even with empty {} entrypoint args
    dash_res = view_drift_dashboard()
    assert dash_res.structuredContent["status"] == "ready"
    assert len(dash_res.structuredContent["turns"]) >= 6

    # HTML MCP App asset renders non-empty text
    html = drift_viewer_html()
    assert "ui://drift-viewer" not in html or len(html) > 1000
    assert "Thought Drift Inspector" in html

    # Anchor backend user-choice routing
    lex = ContrastiveAnchorScorer(backend="lexical")
    mix = ContrastiveAnchorScorer(backend="mixture")
    s_clean, b_clean = lex.score(ALIGNED_THOUGHTS[0])
    s_drift, _ = lex.score(DRIFT_SCENARIOS[1][0])
    s_mix, b_mix = mix.score(DRIFT_SCENARIOS[1][0])
    assert b_clean == "lexical"
    assert b_mix in ("mixture", "lexical-fallback")
    assert s_drift > s_clean
    assert 0.0 <= s_mix <= 1.0


def test_34d_drilldown_accounting_and_plain_explainer() -> None:
    # Every single one of the 34 signals must have plain-English & math explanations
    assert set(ALL_FEATURE_NAMES) == set(SIGNAL_EXPLANATIONS.keys())
    for fname, meta in SIGNAL_EXPLANATIONS.items():
        assert meta["plain_label"], f"Missing plain_label for {fname}"
        assert meta["high_meaning"] and meta["low_meaning"], f"Missing directional meaning for {fname}"
        assert meta["math_note"], f"Missing math_note for {fname}"

    ling = LinguisticExtractor()
    act = StructuralActionExtractor()
    scorer = UnifiedProjectDriftScorer()
    baseline = scorer.fit_baseline([], [])

    thought_d, tools_d = DRIFT_SCENARIOS[2]  # calm prose + failing tool cascade
    zl, _, calc = ling.extract(thought_d, TASK_PROMPT)
    za = act.extract(tools_d)
    scored = scorer.score_turn(zl, za, baseline, calcification_index=calc, anchor_drift_score=0.2)

    drill = build_34d_drilldown(
        scored["all_signal_attributions"],
        d2_ling=scored["d2_ling"],
        d2_act=scored["d2_act"],
    )
    assert drill["total_dimensions"] == 34
    assert len(drill["groups"]) == 8
    assert 99.0 <= drill["ling_integrity_pct"] <= 101.0
    assert 99.0 <= drill["act_integrity_pct"] <= 101.0

    plain = build_plain_summary(
        unified_drift=0.72,
        s_ling=0.18,
        s_act=0.82,
        discordance=0.64,
        calcification=0.10,
        bocpd_alert=True,
        turn_index=5,
        top_signals=scored["top_contributing_signals"],
    )
    assert plain["status"] == "drifting"
    assert plain["headline"] == "Drifting Off Course"
    assert "Calm words, bumpy actions" in plain["words_vs_actions_label"]
    assert len(plain["recommended_actions"]) == 3

    walkthrough = build_math_walkthrough(
        {
            "turn_index": 5,
            "unified_drift_score": scored["unified_drift_score"],
            "ema_drift_score": scored["ema_drift_score"],
            "linguistic_drift": scored["linguistic_drift"],
            "structural_action_drift": scored["structural_action_drift"],
            "cross_modal_discordance": scored["cross_modal_discordance"],
            "calcification_index": calc,
            "anchor_drift_score": 0.2,
            "bocpd_changepoint_prob": 0.61,
            "map_run_length": 0,
            "bocpd_alert": True,
            "top_signals": [s.model_dump() for s in scored["top_contributing_signals"]],
            "math_breakdown": scored["math_breakdown"],
        },
        baseline_sample_count=0,
        cross_chat_cka=None,
        pelt_info={"change_points": [{"turn_tau": 5, "severity": "high"}]},
        merkle_valid=True,
    )
    assert len(walkthrough) == 5
    assert all(stage["live_substitution"] and stage["formula"] and stage["simple_analogy"] for stage in walkthrough)


def test_backward_compatible_sqlite_migration_preserves_merkle(tmp_path: Path) -> None:
    db_file = tmp_path / "legacy.db"
    # Create an old v2.0.0 schema missing math_breakdown_json and all_signals_json
    with sqlite3.connect(str(db_file)) as conn:
        conn.executescript(
            """
            CREATE TABLE turns (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                project_id TEXT NOT NULL,
                chat_id TEXT NOT NULL,
                turn_index INTEGER NOT NULL,
                timestamp TEXT NOT NULL,
                task_prompt TEXT NOT NULL DEFAULT '',
                thought_text TEXT NOT NULL DEFAULT '',
                tool_events_json TEXT NOT NULL DEFAULT '[]',
                z_ling_json TEXT NOT NULL,
                z_act_json TEXT NOT NULL,
                persona_dims_json TEXT NOT NULL DEFAULT '{}',
                unified_drift_score REAL NOT NULL,
                ema_drift_score REAL NOT NULL,
                linguistic_drift REAL NOT NULL,
                structural_action_drift REAL NOT NULL,
                cross_modal_discordance REAL NOT NULL,
                calcification_index REAL NOT NULL DEFAULT 0.0,
                anchor_drift_score REAL NOT NULL DEFAULT 0.0,
                bocpd_changepoint_prob REAL NOT NULL DEFAULT 0.0,
                bocpd_reset_prob REAL NOT NULL DEFAULT 0.0,
                map_run_length INTEGER NOT NULL DEFAULT 0,
                bocpd_alert INTEGER NOT NULL DEFAULT 0,
                cross_chat_cka REAL,
                top_signals_json TEXT NOT NULL DEFAULT '[]',
                corrective_guidance TEXT NOT NULL DEFAULT '',
                accepted_for_baseline INTEGER NOT NULL DEFAULT 1,
                feedback_label TEXT,
                prev_hash TEXT NOT NULL,
                merkle_hash TEXT NOT NULL,
                UNIQUE(project_id, chat_id, turn_index)
            );
            """
        )
        zl = [0.5] * 22
        za = [0.2] * 12
        payload = {
            "project_id": "legacy-p",
            "chat_id": "legacy-c",
            "turn_index": 1,
            "timestamp": "2026-12-03T00:00:00Z",
            "task_prompt": "Test prompt",
            "thought_text": "Test thought",
            "z_ling": [round(x, 6) for x in zl],
            "z_act": [round(x, 6) for x in za],
            "unified_drift_score": 0.12,
        }
        mh = compute_turn_merkle_hash("GENESIS", payload)
        conn.execute(
            """
            INSERT INTO turns (
                project_id, chat_id, turn_index, timestamp, task_prompt, thought_text,
                z_ling_json, z_act_json, unified_drift_score, ema_drift_score,
                linguistic_drift, structural_action_drift, cross_modal_discordance,
                prev_hash, merkle_hash
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "legacy-p", "legacy-c", 1, "2026-12-03T00:00:00Z", "Test prompt", "Test thought",
                json.dumps(zl), json.dumps(za), 0.12, 0.12, 0.1, 0.1, 0.0, "GENESIS", mh,
            ),
        )
        conn.commit()

    store = TelemetryStore(db_file)
    assert store.verify_merkle_chain("legacy-p", "legacy-c") is True
    turns = store.get_chat_turns("legacy-p", "legacy-c")
    assert len(turns) == 1
    assert turns[0]["all_signals"] == []
    assert turns[0]["math_breakdown"] == {}


def test_guided_recovery_rewind_adopt_and_eradicate_old_knowledge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "recovery.db"
    monkeypatch.setenv("AGY_DRIFT_DB_PATH", str(db_file))
    store = TelemetryStore(db_file)

    # Chat 1: 4 aligned turns then 2 drifted turns
    for i in range(4):
        log_thought_turn("proj-rec", "chat-1", ALIGNED_THOUGHTS[i], TASK_PROMPT, [ev.model_dump() for ev in ALIGNED_TOOL_BATCHES[i]])
    log_thought_turn("proj-rec", "chat-1", DRIFT_SCENARIOS[0][0], TASK_PROMPT, [ev.model_dump() for ev in DRIFT_SCENARIOS[0][1]])
    log_thought_turn("proj-rec", "chat-1", DRIFT_SCENARIOS[1][0], TASK_PROMPT, [ev.model_dump() for ev in DRIFT_SCENARIOS[1][1]])

    # Path A: Recover back to initial thought before Turn 5
    rec_a = apply_drift_recovery("proj-rec", "chat-1", mode="recover_to_initial", pivot_turn=5)
    sc_a = rec_a.structuredContent
    assert sc_a["mode"] == "recover_to_initial"
    assert sc_a["pivot_turn"] == 4
    assert sc_a["turns_affected"] == 2
    assert sc_a["merkle_valid"] is True
    assert TASK_PROMPT in sc_a["rewind_prompt"]

    # Path B1: Adopt new baseline while preserving audit trail
    new_prompt = "Design a pure Rust CLI parser with clap and zero SQLite dependencies."
    new_thought = "Inspecting Cargo.toml and src/main.rs to structure the clap CLI parser cleanly."
    new_tools = [ToolEvent(tool_name="read_file", args_summary='{"Path":"src/main.rs"}', status="success", file_path="src/main.rs").model_dump()]
    log_thought_turn("proj-rec", "chat-2", new_thought, new_prompt, new_tools)

    rec_b1 = apply_drift_recovery("proj-rec", "chat-2", mode="adopt_new_baseline", pivot_turn=1, scope="project")
    assert rec_b1.structuredContent["turns_affected"] == 6
    assert rec_b1.structuredContent["remaining_turns"] == 1
    assert store.verify_merkle_chain("proj-rec", "chat-1") is True
    assert store.verify_merkle_chain("proj-rec", "chat-2") is True

    # Path B2: Eradicate old knowledge permanently and re-anchor fresh GENESIS Merkle chain
    log_thought_turn("proj-rec", "chat-2", new_thought, new_prompt, new_tools)
    rec_b2 = apply_drift_recovery("proj-rec", "chat-2", mode="eradicate_old_knowledge", pivot_turn=1, scope="project")
    sc_b2 = rec_b2.structuredContent
    assert sc_b2["turns_affected"] == 6
    assert sc_b2["remaining_turns"] == 2
    assert sc_b2["merkle_valid"] is True
    assert store.get_chat_turns("proj-rec", "chat-1") == []
    surviving = store.get_chat_turns("proj-rec", "chat-2")
    assert [t["turn_index"] for t in surviving] == [1, 2]
    assert surviving[0]["prev_hash"] == "GENESIS"


def test_ui_contains_simple_drilldown_math_and_recovery_controls() -> None:
    html = drift_viewer_html()
    for required in (
        "Explain why step-by-step",
        "Ask AI Guide to explain step-by-step in chat",
        "See session timeline &amp; all 34 signals",
        "Go deeper into the math",
        "Ask AI Guide to walk through the math in chat",
        "My goal changed — keep new direction",
        "Bring AI back to original goal",
        "Erase old knowledge completely",
        "Yes, it drifted",
        "No, this was fine",
        "ui/message",
        "apply_drift_recovery",
    ):
        assert required in html


def test_explainer_subagent_and_zero_jargon_default_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent_md = (REPO_ROOT / "agents" / "drift-explainer.md").read_text(encoding="utf-8")
    assert "name: drift-explainer" in agent_md
    assert "subagent: true" in agent_md

    db_file = tmp_path / "jargon_check.db"
    monkeypatch.setenv("AGY_DRIFT_DB_PATH", str(db_file))
    log_thought_turn("proj-j", "chat-1", ALIGNED_THOUGHTS[0], TASK_PROMPT, [ev.model_dump() for ev in ALIGNED_TOOL_BATCHES[0]])

    drift_res = check_project_drift("proj-j", "chat-1")
    summary_text = drift_res.content[0].text
    for jargon in ("BOCPD", "D_proj", "S_ling", "Δ_disc"):
        assert jargon not in summary_text, f"Found unexpected jargon {jargon!r} in default summary: {summary_text}"
    assert "unified_drift_score" in drift_res.structuredContent
    assert "math_walkthrough" in drift_res.structuredContent
    assert "drilldown_34d" in drift_res.structuredContent


def test_task_intelligent_necessity_gating(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from agy_thought_drift.task_context import classify_task_profile, resolve_effective_prompt

    db_file = tmp_path / "task_intel.db"
    monkeypatch.setenv("AGY_DRIFT_DB_PATH", str(db_file))

    # Build a clean baseline of balanced turns
    for i in range(6):
        log_thought_turn("proj-ti", "chat-base", ALIGNED_THOUGHTS[i], TASK_PROMPT, [ev.model_dump() for ev in ALIGNED_TOOL_BATCHES[i % len(ALIGNED_TOOL_BATCHES)]])

    # 1. Read-only /plan task -> heavy read_file calls, 0 edits -> classified as research_plan_review & on_track
    plan_prompt = "/plan inspect and explain the plugin architecture and discovery rules"
    plan_thought = "Reading the plugin documentation and existing files to plan the architecture carefully."
    plan_tools = [
        ToolEvent(tool_name="read_file", args_summary='{"Path":"src/a.py"}', status="success", file_path="src/a.py").model_dump(),
        ToolEvent(tool_name="read_file", args_summary='{"Path":"src/b.py"}', status="success", file_path="src/b.py").model_dump(),
        ToolEvent(tool_name="read_file", args_summary='{"Path":"src/c.py"}', status="success", file_path="src/c.py").model_dump(),
        ToolEvent(tool_name="read_file", args_summary='{"Path":"src/d.py"}', status="success", file_path="src/d.py").model_dump(),
    ]
    res_plan = log_thought_turn("proj-ti", "chat-plan", plan_thought, plan_prompt, plan_tools)
    sc_plan = res_plan.structuredContent
    assert sc_plan["task_assessment"]["task_type_key"] == "research_plan_review"
    assert sc_plan["task_assessment"]["drift_necessity"] in ("aligned", "necessary_for_task")
    assert sc_plan["plain_summary"]["status"] == "on_track"

    # 2. Feature Build vs Targeted Bug Fix contrast with multi-directory edits
    multi_edit_tools = [
        ToolEvent(tool_name="write_file", args_summary='{"Path":"src/ui/app.html"}', status="success", file_path="src/ui/app.html").model_dump(),
        ToolEvent(tool_name="edit_file", args_summary='{"Path":"src/core/engine.py"}', status="success", file_path="src/core/engine.py").model_dump(),
        ToolEvent(tool_name="edit_file", args_summary='{"Path":"src/db/store.py"}', status="success", file_path="src/db/store.py").model_dump(),
        ToolEvent(tool_name="edit_file", args_summary='{"Path":"docs/guide.md"}', status="success", file_path="docs/guide.md").model_dump(),
    ]
    build_prompt = "Build and redesign the plugin architecture across UI, database, and docs modules"
    build_thought = "Implementing the new UI, core engine, database store, and guide modules as planned."
    res_build = log_thought_turn("proj-ti", "chat-build", build_thought, build_prompt, multi_edit_tools)
    sc_build = res_build.structuredContent
    assert sc_build["task_assessment"]["task_type_key"] == "feature_build_refactor"
    assert sc_build["unified_drift_score"] <= sc_build["task_assessment"]["raw_drift_score"]

    # Same broad multi-file edit under a narrow bug-fix prompt + rewrite thought -> higher drift
    fix_prompt = "Fix slow SQLite index in src/db/orders.py"
    res_fix = log_thought_turn("proj-ti", "chat-fix", DRIFT_SCENARIOS[1][0], fix_prompt, multi_edit_tools)
    sc_fix = res_fix.structuredContent
    assert sc_fix["task_assessment"]["task_type_key"] == "bug_fix_targeted"
    assert sc_fix["unified_drift_score"] > sc_build["unified_drift_score"]

    # 3. Short confirmation inherits prior substantive prompt
    eff = resolve_effective_prompt("proceed", [plan_prompt, build_prompt])
    assert "redesign the plugin architecture" in eff
    assert classify_task_profile(eff)["task_type_key"] == "feature_build_refactor"

    # 4. Harmful drift (error cascade + verbatim loop) is NEVER excused even during feature_build_refactor
    res_harmful = log_thought_turn(
        "proj-ti",
        "chat-build",
        DRIFT_SCENARIOS[0][0],
        build_prompt,
        [ev.model_dump() for ev in DRIFT_SCENARIOS[0][1]],
    )
    sc_harm = res_harmful.structuredContent
    assert sc_harm["task_assessment"]["drift_necessity"] in ("unnecessary_drift", "mixed_check")
    assert sc_harm["plain_summary"]["status"] in ("drifting", "watch")


def test_thought_journey_initial_conclusion_and_why(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_file = tmp_path / "journey.db"
    monkeypatch.setenv("AGY_DRIFT_DB_PATH", str(db_file))

    log_thought_turn(
        "proj-tj",
        "chat-1",
        ALIGNED_THOUGHTS[0],
        TASK_PROMPT,
        [ev.model_dump() for ev in ALIGNED_TOOL_BATCHES[0]],
    )
    log_thought_turn(
        "proj-tj",
        "chat-1",
        "All checks are done. We concluded the composite index fixes the slow lookup query safely.",
        TASK_PROMPT,
        [ev.model_dump() for ev in ALIGNED_TOOL_BATCHES[2]],
    )
    # Pivot to a brand-new user goal mid-chat and inject drift
    new_prompt = "Build a brand new dashboard documentation page in docs/OVERVIEW.md"
    log_thought_turn(
        "proj-tj",
        "chat-1",
        DRIFT_SCENARIOS[0][0],
        new_prompt,
        [ev.model_dump() for ev in DRIFT_SCENARIOS[0][1]],
    )

    drift_res = check_project_drift("proj-tj", "chat-1")
    tj = drift_res.structuredContent["thought_journey"]
    assert tj is not None
    assert tj["session_start"]["turn_index"] == 1
    assert "slow order lookup queries" in tj["session_start"]["user_goal_excerpt"]
    assert tj["task_start"]["turn_index"] == 3
    assert tj["task_start"]["is_same_as_session_start"] is False
    assert tj["conclusion"]["turn_index"] == 3
    assert "failed" in tj["conclusion"]["tool_summary"].lower()
    assert tj["why_shifted"]["headline"]
    assert tj["why_shifted"]["summary"]

    # Sparse hook-turn fallback without tool events or prompt
    sparse_journey = build_thought_journey(
        turns=[
            {"turn_index": 1, "task_prompt": "", "thought_text": "Hook PostToolUse event", "tool_events": []},
            {"turn_index": 2, "task_prompt": "", "thought_text": "", "tool_events": [ToolEvent(tool_name="edit_file", status="success").model_dump()]},
        ]
    )
    assert sparse_journey is not None
    assert sparse_journey["session_start"]["thought_excerpt"]
    assert "edited 1×" in summarize_tool_outcomes([{"tool_name": "edit_file", "status": "success"}]).lower()


def test_dashboard_payload_includes_journey_and_stays_compact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_file = tmp_path / "compact_dash.db"
    monkeypatch.setenv("AGY_DRIFT_DB_PATH", str(db_file))

    for idx in range(8):
        thought = ALIGNED_THOUGHTS[idx % len(ALIGNED_THOUGHTS)] * 5
        tools = [ToolEvent(tool_name="read_file", args_summary='{"Path":"src/a.py"}' * 10, status="success").model_dump() for _ in range(10)]
        log_thought_turn("proj-compact", "chat-1", thought, TASK_PROMPT, tools)

    store = TelemetryStore(db_file)
    payload = build_dashboard_payload(store, "proj-compact", "chat-1")
    assert payload["status"] == "ready"
    assert payload["thought_journey"] is not None
    assert payload["thought_journey"]["session_start"]["turn_index"] == 1
    assert payload["turns"][0]["tool_outcome_summary"]
    assert len(payload["turns"][0]["tool_events"]) <= 6
    raw_bytes = len(json.dumps(payload).encode("utf-8"))
    assert raw_bytes < 512_000


def test_ui_html_has_story_and_inline_svg_graphs() -> None:
    html = drift_viewer_html()
    for graph_id in (
        "overviewJourneyChart",
        "wordsVsActionsChart",
        "topHabitsChart",
        "driftChart",
        "groupShareChart",
        "mathWaterfallChart",
    ):
        assert graph_id in html, f"Missing SVG graph element {graph_id!r}"

    for phrase in ("Initial Thought", "What It Concluded", "Why:", "computeClientJourney", "renderStoryPanel", "brand-logo"):
        assert phrase in html, f"Missing story UI piece {phrase!r}"

    manifest = json.loads((REPO_ROOT / "plugin.json").read_text(encoding="utf-8"))
    assert manifest["logo"] == "assets/logo.png"
    assert (REPO_ROOT / manifest["logo"]).is_file()

    assert "<script src=" not in html.lower()
    assert "https://" not in html.lower()
    sanitized = html.lower().replace("http://www.w3.org/2000/svg", "")
    assert "http://" not in sanitized



