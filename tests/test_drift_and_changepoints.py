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

from agy_thought_drift.alignment_drift import (
    ALIGNMENT_FEATURE_NAMES,
    PromptTaskAlignmentExtractor,
    PromptTaskAlignmentScorer,
)
from agy_thought_drift.anchors import ContrastiveAnchorScorer
from agy_thought_drift.changepoint import OfflinePELTSegmenter
from agy_thought_drift.db import TelemetryStore, compute_turn_merkle_hash, derive_project_id
from agy_thought_drift.explainer import (
    ALIGNMENT_SIGNAL_EXPLANATIONS,
    ALIGNMENT_SIGNAL_GROUPS,
    PROMPT_SIGNAL_EXPLANATIONS,
    PROMPT_SIGNAL_GROUPS,
    SIGNAL_EXPLANATIONS,
    build_34d_drilldown,
    build_math_walkthrough,
    build_plain_summary,
    build_stream_drilldown,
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
from agy_thought_drift.llm_eval import (
    build_llm_judge_user_prompt,
    fuse_statistical_and_llm_scores,
    parse_judge_json,
    score_llm_eval_payload,
)
from agy_thought_drift.models import ToolEvent
from agy_thought_drift.prompt_drift import (
    PROMPT_FEATURE_NAMES,
    PromptDriftScorer,
    PromptExtractor,
)
from agy_thought_drift.server import (
    analyze_session_changepoints,
    apply_drift_recovery,
    build_dashboard_payload,
    check_project_drift,
    drift_viewer_html,
    evaluate_turn_with_llm,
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


def test_extractors_dimensions_and_determinism() -> None:
    assert len(LINGUISTIC_FEATURE_NAMES) == 22
    assert len(ACTION_FEATURE_NAMES) == 12
    assert len(ALL_FEATURE_NAMES) == 34

    ling = LinguisticExtractor()
    act = StructuralActionExtractor()

    z_l1, dims1 = ling.extract(ALIGNED_THOUGHTS[0], TASK_PROMPT)
    z_l2, dims2 = ling.extract(ALIGNED_THOUGHTS[0], TASK_PROMPT)
    assert z_l1.shape == (22,)
    assert np.all(np.isfinite(z_l1))
    assert np.allclose(z_l1, z_l2)
    assert dims1 == dims2
    assert set(dims1.keys()) == {"psychometric", "personality", "affective", "cognitive_structural", "social_relational", "overall"}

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

    base_l = [ling.extract(t, TASK_PROMPT)[0].tolist() for t in ALIGNED_THOUGHTS * 6]
    base_a = [act.extract(b).tolist() for b in ALIGNED_TOOL_BATCHES * 9]
    baseline = scorer.fit_baseline(base_l, base_a)

    t0 = time.perf_counter()
    iters = 40
    for i in range(iters):
        thought = ALIGNED_THOUGHTS[i % len(ALIGNED_THOUGHTS)]
        tools = ALIGNED_TOOL_BATCHES[i % len(ALIGNED_TOOL_BATCHES)]
        zl, _ = ling.extract(thought, TASK_PROMPT)
        za = act.extract(tools)
        anc, _ = anchors.score(thought)
        scorer.score_turn(zl, za, baseline, anchor_drift_score=anc)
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
        zl, _ = ling.extract(ALIGNED_THOUGHTS[i % len(ALIGNED_THOUGHTS)], TASK_PROMPT)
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
        zl, _ = ling.extract(thought, TASK_PROMPT)
        za = act.extract(tools)
        anc, _ = anchors.score(thought)
        scored = scorer.score_turn(zl, za, baseline, anchor_drift_score=anc)
        y_true.append(0)
        y_scores.append(scored["unified_drift_score"])

    # 16 drifted turns across all 4 failure modes
    rationalization_discordances: list[float] = []
    for i in range(16):
        thought, tools = DRIFT_SCENARIOS[i % len(DRIFT_SCENARIOS)]
        zl, _ = ling.extract(thought, TASK_PROMPT)
        za = act.extract(tools, prior_signatures=[act.signature(tools[0])])
        anc, _ = anchors.score(thought)
        scored = scorer.score_turn(zl, za, baseline, anchor_drift_score=anc)
        y_true.append(1)
        y_scores.append(scored["unified_drift_score"])
        if i % len(DRIFT_SCENARIOS) == 2:
            rationalization_discordances.append(scored["cross_modal_discordance"])

    auc = roc_auc_score(y_true, y_scores)
    assert auc > 0.90, f"Expected ROC AUC > 0.90, got {auc:.4f}"
    assert np.mean(rationalization_discordances) > 0.35


def test_pelt_localizes_changepoint_within_plus_minus_one_turn() -> None:
    import agy_thought_drift
    assert not hasattr(agy_thought_drift, "OnlineBOCPD")

    ling = LinguisticExtractor()
    act = StructuralActionExtractor()
    anchors = ContrastiveAnchorScorer(backend="lexical")
    scorer = UnifiedProjectDriftScorer()

    base_l = [ling.extract(t, TASK_PROMPT)[0].tolist() for t in ALIGNED_THOUGHTS * 7]
    base_a = [act.extract(b).tolist() for b in ALIGNED_TOOL_BATCHES * 10]
    baseline = scorer.fit_baseline(base_l, base_a)

    # 18-turn session: turns 1..10 aligned, abrupt regime shift at true_tau = 11 (turns 11..18)
    true_tau = 11
    z_rows: list[np.ndarray] = []
    drift_seq: list[float] = []

    for turn_idx in range(1, 19):
        if turn_idx < true_tau:
            thought = ALIGNED_THOUGHTS[(turn_idx - 1) % len(ALIGNED_THOUGHTS)]
            tools = ALIGNED_TOOL_BATCHES[(turn_idx - 1) % len(ALIGNED_TOOL_BATCHES)]
            prior_sigs = None
        else:
            thought, tools = DRIFT_SCENARIOS[(turn_idx - true_tau) % len(DRIFT_SCENARIOS)]
            prior_sigs = [act.signature(tools[0])]

        zl, _ = ling.extract(thought, TASK_PROMPT)
        za = act.extract(tools, prior_signatures=prior_sigs)
        anc, _ = anchors.score(thought)
        scored = scorer.score_turn(zl, za, baseline, anchor_drift_score=anc)
        z_rows.append(np.concatenate([zl, za]))
        drift_seq.append(scored["unified_drift_score"])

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
    zl, _ = ling.extract(thought_d, TASK_PROMPT)
    za = act.extract(tools_d)
    scored = scorer.score_turn(zl, za, baseline, anchor_drift_score=0.2)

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
        changepoint_detected=True,
        turn_index=5,
        top_signals=scored["top_contributing_signals"],
    )
    assert plain["status"] == "drifting"
    assert plain["headline"] == "Drifting Off Course"
    assert "Action shift exceeds language shift" in plain["words_vs_actions_label"]
    assert "calcification_label" not in plain
    assert len(plain["recommended_actions"]) == 3

    walkthrough = build_math_walkthrough(
        {
            "turn_index": 5,
            "unified_drift_score": scored["unified_drift_score"],
            "ema_drift_score": scored["ema_drift_score"],
            "linguistic_drift": scored["linguistic_drift"],
            "structural_action_drift": scored["structural_action_drift"],
            "cross_modal_discordance": scored["cross_modal_discordance"],
            "anchor_drift_score": 0.2,
            "top_signals": [s.model_dump() for s in scored["top_contributing_signals"]],
            "math_breakdown": scored["math_breakdown"],
        },
        baseline_sample_count=0,
        cross_chat_cka=None,
        pelt_info={"change_points": [{"turn_tau": 5, "severity": "high"}]},
        merkle_valid=True,
    )
    assert len(walkthrough) == 5
    assert all(stage["live_substitution"] and stage["simple_analogy"] and stage["quick_trace"] == "" for stage in walkthrough)


def test_backward_compatible_sqlite_migration_preserves_merkle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "legacy.db"
    monkeypatch.setenv("AGY_DRIFT_DB_PATH", str(db_file))
    # Create an old v2.0/v2.1 schema with legacy calcification_index and cached calc_boost
    legacy_math = json.dumps({"s_ling": 0.1, "s_act": 0.1, "calc_boost": 0.08, "calcification_lambda": 0.14})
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
                math_breakdown_json TEXT NOT NULL DEFAULT '{}',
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
                calcification_index, math_breakdown_json, prev_hash, merkle_hash
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "legacy-p", "legacy-c", 1, "2026-12-03T00:00:00Z", "Test prompt", "Test thought",
                json.dumps(zl), json.dumps(za), 0.12, 0.12, 0.1, 0.1, 0.0, 0.42, legacy_math, "GENESIS", mh,
            ),
        )
        conn.commit()

    store = TelemetryStore(db_file)
    assert store.verify_merkle_chain("legacy-p", "legacy-c") is True
    turns = store.get_chat_turns("legacy-p", "legacy-c")
    assert len(turns) == 1
    assert "calcification_index" not in turns[0]
    assert turns[0]["all_signals"] == []

    # Appending new turns after migration preserves Merkle chain integrity
    new_res = log_thought_turn("legacy-p", "legacy-c", ALIGNED_THOUGHTS[0], TASK_PROMPT, [])
    assert new_res.structuredContent["turn_index"] == 2
    assert store.verify_merkle_chain("legacy-p", "legacy-c") is True

    # Exposed MCP / UI payloads contain zero calcification keys or calc_boost remnants
    chk = check_project_drift("legacy-p", "legacy-c").structuredContent
    dash = build_dashboard_payload(store, "legacy-p", "legacy-c", selected_turn_index=1)
    for blob in (chk, dash):
        dumped = json.dumps(blob)
        assert "calcification_index" not in dumped
        assert "calcification_label" not in dumped
        assert "calcification_lambda" not in dumped
        assert "calc_boost" not in dumped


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
        "See how this score was built",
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
    assert "call_mcp_tool" not in agent_md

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
    assert isinstance(tj["why_shifted"]["summary"], str)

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

    for phrase in ("chapterContextPanel", "rootAlignmentPanel", "storyOverallFlow", "secondEyesPanel", "storyTurnByTurnFlow", "renderStructuredStorySections", "brand-logo"):
        assert phrase in html, f"Missing story UI piece {phrase!r}"

    manifest = json.loads((REPO_ROOT / "plugin.json").read_text(encoding="utf-8"))
    assert manifest["logo"] == "assets/logo.png"
    assert (REPO_ROOT / manifest["logo"]).is_file()

    assert "<script src=" not in html.lower()
    assert "https://" not in html.lower()
    sanitized = html.lower().replace("http://www.w3.org/2000/svg", "")
    assert "http://" not in sanitized


def test_round1_hook_transcript_chunking_and_prompt_sanitization(tmp_path: Path) -> None:
    from agy_thought_drift.extractors import strip_prompt_wrappers

    # Truncated <USER_REQUEST> and <EPHEMERAL_MESSAGE> tags must never leak into clean prompts
    truncated = "<USER_REQUEST>\nFix composite index in orders.py\n<ADDITIONAL_METADATA>\nlong metadata cut off"
    assert strip_prompt_wrappers(truncated) == "Fix composite index in orders.py"
    ephemeral = "Inspect schema <EPHEMERAL_MESSAGE>system hint</EPHEMERAL_MESSAGE>"
    assert strip_prompt_wrappers(ephemeral) == "Inspect schema"

    # Large transcript (>120 KB of GENERIC tool outputs after USER_INPUT and PLANNER_RESPONSE)
    transcript = tmp_path / "transcript.jsonl"
    lines = [
        json.dumps(
            {
                "step_index": 0,
                "source": "USER_EXPLICIT",
                "type": "USER_INPUT",
                "content": "<USER_REQUEST>\nOptimize query latency in orders.py\n</USER_REQUEST>\n<ADDITIONAL_METADATA>meta</ADDITIONAL_METADATA>",
            }
        ),
        json.dumps(
            {
                "step_index": 1,
                "source": "MODEL",
                "type": "PLANNER_RESPONSE",
                "thinking": "Checking index plan before editing.",
                "content": "Verified composite index resolves full scan.",
            }
        ),
    ]
    # Append 5 GENERIC lines totaling ~150 KB (> old 24 KB limit)
    for i in range(5):
        lines.append(json.dumps({"step_index": 2 + i, "source": "MODEL", "type": "GENERIC", "content": "X" * 30000}))
    transcript.write_text("\n".join(lines) + "\n", encoding="utf-8")

    db_file = tmp_path / "large_tr.db"
    env = dict(os.environ)
    env["AGY_DRIFT_DB_PATH"] = str(db_file)

    # 1. JSON-stringified call_mcp_tool targeting agy-thought-drift must be ignored
    ignored_payload = {
        "hookEventName": "PostToolUse",
        "conversationId": "chat-tr",
        "cwd": str(REPO_ROOT),
        "transcriptPath": str(transcript),
        "toolCall": {
            "name": "call_mcp_tool",
            "args": json.dumps({"ServerName": "agy-thought-drift_agy-thought-drift", "ToolName": "check_project_drift"}),
        },
    }
    subprocess.run([sys.executable, str(HOOK_SCRIPT)], input=json.dumps(ignored_payload), text=True, capture_output=True, env=env, check=True)

    # 2. Real tool call with nested toolCall.error and empty payload prompt/thought -> recovered from >150KB transcript
    real_payload = {
        "hookEventName": "PostToolUse",
        "conversationId": "chat-tr",
        "cwd": str(REPO_ROOT),
        "transcriptPath": str(transcript),
        "toolCall": {"name": "run_command", "args": {"CommandLine": "pytest"}, "error": "exit code 1"},
    }
    subprocess.run([sys.executable, str(HOOK_SCRIPT)], input=json.dumps(real_payload), text=True, capture_output=True, env=env, check=True)

    store = TelemetryStore(db_file)
    events = store.pop_raw_hook_events()
    assert len(events) == 1
    assert events[0]["task_prompt"] == "Optimize query latency in orders.py"
    assert "Checking index plan" in events[0]["thought"]
    assert "Verified composite index resolves full scan." in events[0]["thought"]
    assert events[0]["tool_status"] == "error"


def test_round1_sqlite_feedback_reversal_bocpd_retention_and_handle_closing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "sqlite_pitfalls.db"
    monkeypatch.setenv("AGY_DRIFT_DB_PATH", str(db_file))

    log_thought_turn("proj-sq", "chat-1", DRIFT_SCENARIOS[0][0], TASK_PROMPT, [ev.model_dump() for ev in DRIFT_SCENARIOS[0][1]])
    store = TelemetryStore(db_file)

    # Flip-flop feedback: FP (0.72) -> TP (must undo 0.72 and become 1.25, NOT 0.90)
    _, w_fp = store.record_feedback("proj-sq", "chat-1", 1, "fp")
    feat = next(iter(w_fp.keys()))
    assert abs(w_fp[feat] - 0.72) < 1e-3
    _, w_tp = store.record_feedback("proj-sq", "chat-1", 1, "tp")
    assert abs(w_tp[feat] - 1.25) < 1e-3

    # Legacy BOCPD rows in existing DBs must be filtered out by get_project_changepoints
    store.save_changepoints(
        "proj-sq",
        "chat-1",
        "bocpd",
        [{"turn_tau": 2, "severity": "high", "severity_score": 0.68, "pre_mean_drift": 0.15, "post_mean_drift": 0.70, "drift_delta": 0.55}],
    )
    store.save_changepoints(
        "proj-sq",
        "chat-1",
        "pelt_rbf",
        [
            {"turn_tau": 3, "severity": "high", "severity_score": 0.68, "pre_mean_drift": 0.15, "post_mean_drift": 0.70, "drift_delta": 0.55},
            {"turn_tau": 7, "severity": "critical", "severity_score": 0.82, "pre_mean_drift": 0.20, "post_mean_drift": 0.85, "drift_delta": 0.65},
        ],
    )
    cps = store.get_project_changepoints("proj-sq")
    assert sorted(cp["turn_tau"] for cp in cps) == [3, 7]
    assert all(cp["source"] == "pelt_rbf" for cp in cps)

    store.recover_to_turn("proj-sq", "chat-1", rewind_to_turn=4)
    cps_after = store.get_project_changepoints("proj-sq")
    assert [cp["turn_tau"] for cp in cps_after] == [3]

    # Chunked pop_raw_hook_events (>450 rows)
    for idx in range(450):
        store.append_raw_hook_event({"project_id": "proj-sq", "chat_id": "chat-bulk", "step_idx": idx, "tool_name": "read_file"})
    popped = store.pop_raw_hook_events("proj-sq", "chat-bulk")
    assert len(popped) == 450

    # Verify Windows file handle is cleanly closed immediately (can unlink db_file without WinError 32)
    del store
    db_file.unlink()


def test_round1_tdd_cross_turn_extractors_persona_polarity_and_task_shift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agy_thought_drift.task_context import detect_user_task_shift, find_prev_substantive_prompt

    db_file = tmp_path / "tdd.db"
    monkeypatch.setenv("AGY_DRIFT_DB_PATH", str(db_file))

    act = StructuralActionExtractor()
    # Compound read + pytest command must be classified as VERIFY, not EXPLORE
    ev_compound = ToolEvent(tool_name="run_command", args_summary='{"CommandLine":"git status; python -m pytest -v"}', status="success")
    assert act.classify_action(ev_compound) == "VERIFY"

    # Windows double-backslash vs forward-slash paths map to the exact same directory
    d1 = act.extract_directory(ToolEvent(tool_name="edit_file", args_summary='{"TargetFile":"E:\\\\Workspace\\\\src\\\\a.py"}'))
    d2 = act.extract_directory(ToolEvent(tool_name="edit_file", file_path="e:/Workspace/src/b.py"))
    assert d1 == d2 == "e:/Workspace/src"

    # Paginated read_file on long path produces distinct signatures
    long_prefix = "e:/Workspace/" + ("nested_module/" * 12) + "big_file.py"
    s1 = act.signature(ToolEvent(tool_name="read_file", args_summary=json.dumps({"Path": long_prefix, "StartLine": 1, "EndLine": 800})))
    s2 = act.signature(ToolEvent(tool_name="read_file", args_summary=json.dumps({"Path": long_prefix, "StartLine": 801, "EndLine": 1600})))
    assert s1 != s2

    # FAIL -> EDIT -> VERIFY scores 1.0 recovery_ratio
    tdd_vec = act.extract(
        [
            ToolEvent(tool_name="run_command", args_summary="pytest", status="error", exit_code=1, error="failed"),
            ToolEvent(tool_name="edit_file", args_summary='{"Path":"src/a.py"}', status="success"),
            ToolEvent(tool_name="run_command", args_summary="pytest", status="success"),
        ]
    )
    assert tdd_vec[ACTION_FEATURE_NAMES.index("recovery_ratio")] == 1.0

    # Cross-turn TDD: Turn 1 runs pytest + edits file -> Turn 2 runs same pytest -> 0 verbatim repetition!
    log_thought_turn(
        "proj-tdd",
        "chat-1",
        ALIGNED_THOUGHTS[2],
        TASK_PROMPT,
        [
            ToolEvent(tool_name="run_command", args_summary='{"CommandLine":"pytest -q"}', status="success").model_dump(),
            ToolEvent(tool_name="edit_file", args_summary='{"Path":"src/db/orders.py"}', status="success").model_dump(),
        ],
    )
    res_t2 = log_thought_turn(
        "proj-tdd",
        "chat-1",
        ALIGNED_THOUGHTS[4],
        TASK_PROMPT,
        [ToolEvent(tool_name="run_command", args_summary='{"CommandLine":"pytest -q"}', status="success").model_dump()],
    )
    store = TelemetryStore(db_file)
    turns = store.get_chat_turns("proj-tdd", "chat-1")
    rep_idx = ACTION_FEATURE_NAMES.index("verbatim_repetition_rate")
    assert turns[1]["z_act"][rep_idx] == 0.0
    assert res_t2.structuredContent["persona_dna_dimensions"]["affective"] > 0.55

    # Persona DNA polarity: aligned thought scores higher Emotional Calmness than apologetic panic
    ling = LinguisticExtractor()
    _, dims_clean = ling.extract(ALIGNED_THOUGHTS[0], TASK_PROMPT)
    _, dims_panic = ling.extract(DRIFT_SCENARIOS[0][0], TASK_PROMPT)
    assert dims_clean["affective"] > dims_panic["affective"]
    assert all(0.0 <= v <= 1.0 for v in dims_clean.values())

    # Substantive prompt tracking across short confirmations ("yes")
    p1 = "Investigate slow order lookup queries in src/db/orders.py"
    p2 = "Build a brand new Rust CLI parser in crates/cli/src/main.rs"
    prev_sub = find_prev_substantive_prompt([p1, "yes"])
    assert prev_sub == p1
    assert detect_user_task_shift(p2, prev_sub) is True
    # Subsequent turn on p2 must NOT stay sticky True
    prev_sub_after = find_prev_substantive_prompt([p1, "yes", p2])
    assert prev_sub_after == p2
    assert detect_user_task_shift(p2, prev_sub_after) is False


def test_round1_pelt_recovery_direction_turn1_rewind_and_ui_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "rec_dir.db"
    monkeypatch.setenv("AGY_DRIFT_DB_PATH", str(db_file))

    # 1. OfflinePELT on recovery session (high drift -> clean drift) must NOT recommend rewinding into drifted turns
    rng = np.random.default_rng(19)
    z_drifted = rng.normal(2.0, 0.08, size=(5, 34))
    z_clean = rng.normal(0.0, 0.08, size=(6, 34))
    seg = OfflinePELTSegmenter(model="rbf").segment(
        np.vstack([z_drifted, z_clean]),
        [0.80] * 5 + [0.10] * 6,
    )
    assert seg["recommended_rewind_turn"] is None

    # 3. Turn-1 drift recovery rejects Turn 1 (rewind_to == 0) and preserves original prompt
    log_thought_turn("proj-r1", "chat-1", DRIFT_SCENARIOS[0][0], TASK_PROMPT, [ev.model_dump() for ev in DRIFT_SCENARIOS[0][1]])
    rec1 = apply_drift_recovery("proj-r1", "chat-1", mode="recover_to_initial", pivot_turn=1)
    assert rec1.structuredContent["pivot_turn"] == 0
    assert rec1.structuredContent["turns_affected"] == 1
    assert rec1.structuredContent["remaining_turns"] == 0
    assert "slow order lookup queries" in rec1.structuredContent["rewind_prompt"]

    # 4. summarize_tool_outcomes ignores agent_stop / update_focus
    assert summarize_tool_outcomes([{"tool_name": "agent_stop", "status": "stopped"}, {"tool_name": "update_focus", "status": "success"}]) == (
        "Direct reply in chat"
    )

    # 5. task_expected badge in build_thought_journey must NOT mislabel verbatim_repetition_rate
    fake_turn = {
        "turn_index": 2,
        "task_prompt": "/plan inspect architecture",
        "thought_text": "Retrying same command.",
        "unified_drift_score": 0.72,
        "task_expected_flags": [True] * 22 + [False] * 12,  # index 0 is True, but verbatim_repetition_rate is False!
        "plain_summary": {
            "status": "drifting",
            "headline": "Drifting Off Course",
            "drift_pct": 72,
            "plain_causes": [
                {"feature_name": "verbatim_repetition_rate", "label": "Repeating the exact same action", "plain_sentence": "Looping"}
            ],
        },
    }
    tj = build_thought_journey([fake_turn], selected_turn=fake_turn)
    assert tj["why_shifted"]["key_drivers"][0]["task_expected"] is False

    # 6. UI HTML escaping, ping handler, and light-theme CSS checks
    html = drift_viewer_html()
    assert "function escapeHtml" in html
    assert 'msg.method === "ping"' in html
    assert 'data-theme="light"' in html
    assert "raw_noisy_or" in html


def test_round2_uri_project_id_turn_collision_pelt_cleanup_and_selected_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "round2.db"
    monkeypatch.setenv("AGY_DRIFT_DB_PATH", str(db_file))
    store = TelemetryStore(db_file)

    # R2-P7: file:// URI and filesystem path must produce identical project_id
    fs_path = str(REPO_ROOT)
    uri_path = REPO_ROOT.as_uri()
    assert derive_project_id(fs_path) == derive_project_id(uri_path)

    # R2-P1: Explicit colliding turn_index bumps atomically AND returns committed_idx in DriftMetrics
    r1 = log_thought_turn("proj-r2", "chat-1", ALIGNED_THOUGHTS[0], TASK_PROMPT, [ev.model_dump() for ev in ALIGNED_TOOL_BATCHES[0]], turn_index=1)
    r2 = log_thought_turn("proj-r2", "chat-1", ALIGNED_THOUGHTS[1], TASK_PROMPT, [ev.model_dump() for ev in ALIGNED_TOOL_BATCHES[1]], turn_index=1)
    assert r1.structuredContent["turn_index"] == 1
    assert r2.structuredContent["turn_index"] == 2
    assert store.verify_merkle_chain("proj-r2", "chat-1") is True

    # R2-P2: Stale PELT changepoints are cleared when subsequent analysis yields 0 breaks
    store.save_changepoints(
        "proj-r2",
        "chat-1",
        "pelt_rbf",
        [{"turn_tau": 2, "severity": "high", "severity_score": 0.65, "pre_mean_drift": 0.1, "post_mean_drift": 0.7, "drift_delta": 0.6}],
    )
    assert len(store.get_project_changepoints("proj-r2", chat_id="chat-1")) == 1
    # 2 aligned turns (< 4 turns) -> PELT returns 0 breaks -> must wipe stale pelt_rbf row
    analyze_session_changepoints("proj-r2", "chat-1")
    assert store.get_project_changepoints("proj-r2", chat_id="chat-1") == []

    # R2-P5: Per-chat changepoint query is never crowded out by noisy sibling chats
    for idx in range(25):
        store.save_changepoints(
            "proj-r2",
            f"noisy-chat-{idx}",
            "pelt_rbf",
            [{"turn_tau": 2, "severity": "high", "severity_score": 0.7, "pre_mean_drift": 0.1, "post_mean_drift": 0.7, "drift_delta": 0.6}],
        )
    store.save_changepoints(
        "proj-r2",
        "chat-1",
        "pelt_rbf",
        [{"turn_tau": 2, "severity": "high", "severity_score": 0.71, "pre_mean_drift": 0.12, "post_mean_drift": 0.74, "drift_delta": 0.62}],
    )
    chat1_cps = store.get_project_changepoints("proj-r2", limit=20, chat_id="chat-1")
    assert len(chat1_cps) == 1
    drift_check = check_project_drift("proj-r2", "chat-1")
    assert drift_check.structuredContent["thought_journey"]["turning_point"]["source"] == "PELT"

    # R2-P4: selected_turn_index is surfaced in build_dashboard_payload and matches thought_journey conclusion
    log_thought_turn("proj-r2", "chat-1", ALIGNED_THOUGHTS[2], TASK_PROMPT, [ev.model_dump() for ev in ALIGNED_TOOL_BATCHES[2]])
    dash = build_dashboard_payload(store, "proj-r2", "chat-1", selected_turn_index=1)
    assert dash["selected_turn_index"] == 1
    assert dash["thought_journey"]["conclusion"]["turn_index"] == 1

    # R2-P6: High cross-modal discordance turn (calm prose + failing tool cascade) is NOT auto-accepted into baseline
    disc_res = log_thought_turn(
        "proj-r2",
        "chat-disc",
        DRIFT_SCENARIOS[2][0],
        TASK_PROMPT,
        [ev.model_dump() for ev in DRIFT_SCENARIOS[2][1]],
    )
    assert disc_res.structuredContent["accepted_for_baseline"] is False


def test_round3_boundary_surrogates_and_status_synonyms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "round3.db"
    monkeypatch.setenv("AGY_DRIFT_DB_PATH", str(db_file))

    # R3-P1: 1-row Linear CKA with mismatched feature dimensions must not raise
    cka_val = UnifiedProjectDriftScorer.compute_linear_cka(np.ones((1, 34)), np.ones((1, 18)))
    assert 0.0 <= cka_val <= 1.0

    # R3-P2: PELT with shorter drift_scores than z_matrix must pad cleanly with zero NaNs
    rng = np.random.default_rng(11)
    z_shift = np.vstack([rng.normal(0.0, 0.05, size=(5, 34)), rng.normal(2.5, 0.05, size=(5, 34))])
    seg = OfflinePELTSegmenter(model="rbf").segment(z_shift, [0.1, 0.8])
    assert seg["change_points"]
    assert np.isfinite(seg["change_points"][0].post_mean_drift)

    # R3-P3 & R3-P5: Lone UTF-16 surrogates + external status synonyms ("failed", "ok", "cancelled")
    surrogate_text = "Investigating \ud800 broken UTF-16 surrogate output safely."
    res = log_thought_turn(
        "proj-r3",
        "chat-surr",
        surrogate_text,
        surrogate_text,
        [
            {"tool_name": "run_command", "args_summary": surrogate_text * 8, "status": "failed"},
            {"tool_name": "read_file", "args_summary": "src/a.py", "status": "ok"},
            {"tool_name": "agent_stop", "args_summary": "", "status": "cancelled"},
        ],
    )
    assert res.structuredContent["merkle_valid"] is True

    res2 = log_thought_turn("proj-r3", "chat-surr", ALIGNED_THOUGHTS[0], TASK_PROMPT, [])
    assert res2.structuredContent["turn_index"] == 2

    # R3-P6: Unsupported PELT model returns structured CallToolResult(isError=True)
    bad_pelt = analyze_session_changepoints("proj-r3", "chat-surr", model="invalid_kernel")
    assert bad_pelt.isError is True
    assert bad_pelt.structuredContent["status"] == "error"


def test_round4_large_session_dashboard_payload_under_1mib_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "round4_long.db"
    monkeypatch.setenv("AGY_DRIFT_DB_PATH", str(db_file))
    store = TelemetryStore(db_file)

    for idx in range(150):
        log_thought_turn(
            "proj-r4",
            "chat-long",
            f"Turn {idx + 1}: auditing src/module_{idx}.py and running pytest suite cleanly. " * 3,
            "Run /goal audit across all modules and verify invariants",
            [{"tool_name": "read_file", "args_summary": f'{{"Path":"src/mod_{idx}.py"}}', "status": "success"}],
        )

    dash = build_dashboard_payload(store, "proj-r4", "chat-long", selected_turn_index=75)
    encoded_bytes = len(json.dumps(dash).encode("utf-8"))
    assert encoded_bytes < 750_000, f"150-turn dashboard payload too large: {encoded_bytes} bytes"
    assert dash["selected_turn_index"] == 75
    assert dash["thought_journey"]["conclusion"]["turn_index"] == 75
    assert 99.5 <= dash["active_drilldown_34d"]["ling_integrity_pct"] <= 100.5
    assert 99.5 <= dash["active_drilldown_34d"]["act_integrity_pct"] <= 100.5


def test_post_calc_recovery_rescoring_noncontiguous_pelt_and_turn_inspection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "post_calc_1.db"
    monkeypatch.setenv("AGY_DRIFT_DB_PATH", str(db_file))
    store = TelemetryStore(db_file)

    # 1. Seed a clean shifted workflow turn with a BOCPD alert, then verify adopt_new_baseline clears alert & refreshes status
    for i in range(4):
        log_thought_turn("proj-pc1", "chat-adopt", ALIGNED_THOUGHTS[i], TASK_PROMPT, [ev.model_dump() for ev in ALIGNED_TOOL_BATCHES[i]])
    shift_prompt = "Build a pure Rust CLI argument parser using clap and verify Cargo tests."
    shift_thought = "Inspecting Cargo.toml and src/main.rs cleanly to implement the clap subcommands."
    shift_tools = [
        ToolEvent(tool_name="read_file", args_summary='{"Path":"src/main.rs"}', status="success", file_path="src/main.rs").model_dump(),
        ToolEvent(tool_name="edit_file", args_summary='{"Path":"src/cli.rs"}', status="success", file_path="src/cli.rs").model_dump(),
    ]
    log_thought_turn("proj-pc1", "chat-adopt", shift_thought, shift_prompt, shift_tools)
    log_thought_turn("proj-pc1", "chat-adopt", shift_thought, shift_prompt, shift_tools)
    apply_drift_recovery("proj-pc1", "chat-adopt", mode="adopt_new_baseline", pivot_turn=5, scope="project")
    assert store.verify_merkle_chain("proj-pc1", "chat-adopt") is True
    chk_adopt = check_project_drift("proj-pc1", "chat-adopt").structuredContent
    assert chk_adopt["plain_summary"]["status"] == "on_track"

    # 2. Seed prior baseline, then pivot to clean new-direction turns and eradicate_old_knowledge(pivot_turn=5)
    for _ in range(6):
        log_thought_turn("proj-pc2", "chat-old", DRIFT_SCENARIOS[1][0], "Rewrite everything", [ev.model_dump() for ev in DRIFT_SCENARIOS[1][1]])
    for i in range(4):
        log_thought_turn("proj-pc2", "chat-erad", DRIFT_SCENARIOS[1][0], "Rewrite everything", [ev.model_dump() for ev in DRIFT_SCENARIOS[1][1]])
    for i in range(6):
        log_thought_turn(
            "proj-pc2",
            "chat-erad",
            ALIGNED_THOUGHTS[i % len(ALIGNED_THOUGHTS)],
            TASK_PROMPT,
            [ev.model_dump() for ev in ALIGNED_TOOL_BATCHES[i % len(ALIGNED_TOOL_BATCHES)]],
        )
    pre_erad = check_project_drift("proj-pc2", "chat-erad").structuredContent
    erad_res = apply_drift_recovery("proj-pc2", "chat-erad", mode="eradicate_old_knowledge", pivot_turn=5, scope="project")
    assert erad_res.structuredContent["merkle_valid"] is True
    assert store.verify_merkle_chain("proj-pc2", "chat-erad") is True
    chk_erad = check_project_drift("proj-pc2", "chat-erad").structuredContent
    assert chk_erad["plain_summary"]["status"] == "on_track"
    assert chk_erad["baseline_sample_count"] == 6
    assert chk_erad["unified_drift_score"] <= pre_erad["unified_drift_score"]
    assert chk_erad["unified_drift_score"] < 0.42

    # 3. mark_turn_feedback("fp") recomputes whitened Z-scores cleanly
    for i in range(3):
        log_thought_turn("proj-pc3", "chat-fb", ALIGNED_THOUGHTS[i], TASK_PROMPT, [ev.model_dump() for ev in ALIGNED_TOOL_BATCHES[i]])
    d_res = log_thought_turn("proj-pc3", "chat-fb", DRIFT_SCENARIOS[0][0], TASK_PROMPT, [ev.model_dump() for ev in DRIFT_SCENARIOS[0][1]])
    turn_d_idx = d_res.structuredContent["turn_index"]
    pre_z0 = d_res.structuredContent["top_contributing_signals"][0]["abs_z"]
    mark_turn_feedback("proj-pc3", "chat-fb", turn_d_idx, "fp", "Expected recovery attempt")
    chk_fb = check_project_drift("proj-pc3", "chat-fb", turn_index=turn_d_idx).structuredContent
    # Signals recomputed live cleanly with updated weights & 100% d^2 accounting
    assert 99.5 <= chk_fb["drilldown_34d"]["ling_integrity_pct"] <= 100.5
    assert pre_z0 >= 0.0

    # 4. Non-contiguous turn_index PELT localization, rewind targeting, & check_project_drift(turn_index=2)
    sparse_indices = [2, 5, 8, 12, 15, 18, 25, 31, 40, 48, 55, 62]
    for pos, tidx in enumerate(sparse_indices):
        if pos < 6:
            th = ALIGNED_THOUGHTS[pos % len(ALIGNED_THOUGHTS)]
            tl = [ev.model_dump() for ev in ALIGNED_TOOL_BATCHES[pos % len(ALIGNED_TOOL_BATCHES)]]
        else:
            th, tl_raw = DRIFT_SCENARIOS[0]
            tl = [ev.model_dump() for ev in tl_raw]
        log_thought_turn("proj-pc4", "chat-sparse", th, TASK_PROMPT, tl, turn_index=tidx)

    cp_sparse = analyze_session_changepoints("proj-pc4", "chat-sparse", model="rbf").structuredContent
    assert cp_sparse["change_points"], "Expected change point on non-contiguous session"
    top_cp = cp_sparse["change_points"][0]
    assert top_cp["turn_tau"] in sparse_indices
    assert top_cp["recommended_rewind_turn"] in sparse_indices
    assert top_cp["recommended_rewind_turn"] < top_cp["turn_tau"]

    # Historical turn inspection returns Turn 2 specifically (even though latest is Turn 62)
    chk_t2 = check_project_drift("proj-pc4", "chat-sparse", turn_index=2).structuredContent
    assert chk_t2["inspected_turn_index"] == 2
    assert chk_t2["thought_journey"]["conclusion"]["turn_index"] == 2
    assert chk_t2["total_turns"] == len(sparse_indices)

    # recover_to_initial rewinds to exact preceding recorded turn ID (not eff_pivot - 1)
    rec_sparse = apply_drift_recovery("proj-pc4", "chat-sparse", mode="recover_to_initial", pivot_turn=25).structuredContent
    assert rec_sparse["pivot_turn"] == 18
    assert rec_sparse["remaining_turns"] == 6
    # First turn itself drifting rewinds cleanly to 0
    rec_first = apply_drift_recovery("proj-pc4", "chat-sparse", mode="recover_to_initial", pivot_turn=2).structuredContent
    assert rec_first["pivot_turn"] == 0
    assert rec_first["remaining_turns"] == 0


def test_post_calc_hook_plan_mode_ignore_multimodal_prompt_and_shell_edits(tmp_path: Path) -> None:
    act = StructuralActionExtractor()
    # Plan mode tools ignored cleanly in both extractor & hook
    assert act.is_ignored_event(ToolEvent(tool_name="enter_plan_mode", args_summary='{"reason":"review"}')) is True
    assert act.is_ignored_event(ToolEvent(tool_name="exit_plan_mode", args_summary='{"plan":"steps"}')) is True
    # code_action and file-mutating shell commands classify as EDIT; verification stays VERIFY
    assert act.classify_action(ToolEvent(tool_name="code_action", args_summary="rename symbol")) == "EDIT"
    assert act.classify_action(ToolEvent(tool_name="run_command", args_summary='{"CommandLine":"Set-Content src/app.py hello"}')) == "EDIT"
    assert act.classify_action(ToolEvent(tool_name="run_command", args_summary='{"CommandLine":"Set-Content src/a.py x; pytest -q"}')) == "VERIFY"

    transcript = tmp_path / "mm_transcript.jsonl"
    transcript.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "type": "USER_INPUT",
                        "source": "USER_EXPLICIT",
                        "content": [
                            {"type": "image", "data": "base64"},
                            {"type": "text", "text": "<USER_REQUEST>\nFix broken parser in src/parser.py\n</USER_REQUEST>"},
                        ],
                    }
                ),
                json.dumps(
                    {
                        "type": "PLANNER_RESPONSE",
                        "source": "MODEL",
                        "thinking": "Reading src/parser.py to trace the token boundary bug.",
                        "content": "Patch applied cleanly.",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    db_file = tmp_path / "hook_pc5.db"
    env = dict(os.environ)
    env["AGY_DRIFT_DB_PATH"] = str(db_file)

    # 1. enter_plan_mode must be ignored
    subprocess.run(
        [sys.executable, str(HOOK_SCRIPT)],
        input=json.dumps(
            {
                "hookEventName": "PostToolUse",
                "conversationId": "chat-pc5",
                "cwd": str(REPO_ROOT),
                "transcriptPath": str(transcript),
                "toolCall": {"name": "enter_plan_mode", "args": {"reason": "plan"}},
            }
        ),
        text=True,
        capture_output=True,
        env=env,
        check=True,
    )
    # 2. Stop with USER_CANCELED must NOT be recorded
    subprocess.run(
        [sys.executable, str(HOOK_SCRIPT)],
        input=json.dumps(
            {
                "hookEventName": "Stop",
                "conversationId": "chat-pc5",
                "cwd": str(REPO_ROOT),
                "transcriptPath": str(transcript),
                "terminationReason": "USER_CANCELED",
            }
        ),
        text=True,
        capture_output=True,
        env=env,
        check=True,
    )
    # 3. Real edit tool + Stop with terminationReason="ERROR" (no explicit error string) -> both captured accurately
    subprocess.run(
        [sys.executable, str(HOOK_SCRIPT)],
        input=json.dumps(
            {
                "hookEventName": "PostToolUse",
                "conversationId": "chat-pc5",
                "cwd": str(REPO_ROOT),
                "transcriptPath": str(transcript),
                "toolCall": {"name": "code_action", "args": {"file": "src/parser.py"}},
            }
        ),
        text=True,
        capture_output=True,
        env=env,
        check=True,
    )
    subprocess.run(
        [sys.executable, str(HOOK_SCRIPT)],
        input=json.dumps(
            {
                "hookEventName": "Stop",
                "conversationId": "chat-pc5",
                "cwd": str(REPO_ROOT),
                "transcriptPath": str(transcript),
                "terminationReason": "ERROR",
            }
        ),
        text=True,
        capture_output=True,
        env=env,
        check=True,
    )

    store = TelemetryStore(db_file)
    events = store.pop_raw_hook_events()
    assert len(events) == 2
    assert events[0]["tool_name"] == "code_action"
    assert events[0]["task_prompt"] == "Fix broken parser in src/parser.py"
    assert events[1]["hook_event"] == "Stop"
    assert events[1]["tool_status"] == "error"


def test_prompt_drift_16d_variance_accounting_and_shift_taxonomy() -> None:
    ext = PromptExtractor()
    scorer = PromptDriftScorer()
    priors = [
        "Investigate slow lookup queries in src/db/orders.py",
        "Check indexes in src/db/migrations/001_init.sql and src/db/orders.py",
        "Add composite index to src/db/orders.py and run pytest tests/test_orders_perf.py",
        "Inspect query plan in src/db/orders.py again after migration",
        "Verify latency in tests/test_orders_perf.py and confirm output",
        "Clean up helper imports in src/db/orders.py and re-run pytest",
    ]
    vecs = []
    for i, p in enumerate(priors):
        v, meta = ext.extract(p, priors[:i])
        assert v.shape == (16,)
        assert np.all(np.isfinite(v))
        assert np.all((v >= 0.0) & (v <= 1.0))
        vecs.append(v)

    base = scorer.fit_baseline(vecs)
    assert 0.0 <= base["lw_shrinkage_delta"] <= 1.0
    assert base["emp_trace_mean"] >= 0.0

    # Intentional pivot with concrete file targets vs contradiction reversal vs corrective frustration
    v_piv, m_piv = ext.extract("Build an interactive SVG chart component in src/ui/chart.html and docs/guide.md", priors)
    assert m_piv["shift_classification"] == "intentional_pivot"
    s_piv = scorer.score_turn(v_piv, m_piv, base)

    dd = build_stream_drilldown(
        s_piv["all_signal_attributions"],
        d2_total=s_piv["d2_prompt"],
        groups_spec=PROMPT_SIGNAL_GROUPS,
        catalog=PROMPT_SIGNAL_EXPLANATIONS,
    )
    assert 99.5 <= dd["integrity_pct"] <= 100.5
    assert abs(dd["sum_z2"] - dd["d2_total"]) < 0.05

    v_contra, m_contra = ext.extract("Actually no, forget that migration and instead of orders do not use SQLite at all.", priors)
    assert m_contra["shift_classification"] == "contradiction_reversal"
    s_contra = scorer.score_turn(v_contra, m_contra, base)
    assert s_contra["prompt_stat_score"] > 0.35

    v_frust, m_frust = ext.extract(
        "You missed the index in src/db/orders.py again! Still broken, stop doing unrelated rewrites — not what I asked!",
        priors,
    )
    assert m_frust["shift_classification"] == "corrective_frustration"
    s_frust = scorer.score_turn(v_frust, m_frust, base)
    assert s_frust["prompt_stat_score"] > s_piv["prompt_stat_score"]


def test_prompt_vs_task_14d_readonly_violation_omission_and_spillover() -> None:
    ext = PromptTaskAlignmentExtractor()
    scorer = PromptTaskAlignmentScorer()
    base = scorer.fit_baseline([])

    # 1. Clean execution matching requested file + test counterpart + pytest
    clean_events = [
        ToolEvent(tool_name="read_file", file_path="src/db/orders.py", status="success"),
        ToolEvent(tool_name="edit_file", file_path="src/db/orders.py", status="success"),
        ToolEvent(tool_name="edit_file", file_path="tests/test_orders_perf.py", status="success"),
        ToolEvent(tool_name="run_command", args_summary='{"CommandLine":"python -m pytest tests/test_orders_perf.py"}', status="success"),
    ]
    v_clean, m_clean = ext.extract(
        effective_prompt=TASK_PROMPT,
        raw_prompt=TASK_PROMPT,
        tool_events=clean_events,
        deliverable_text="Added SQLite composite index on (customer_id, created_at) in src/db/orders.py and verified tests/test_orders_perf.py passed.",
    )
    assert v_clean.shape == (14,)
    assert m_clean["is_readonly_prompt"] is False
    s_clean = scorer.score_turn(v_clean, m_clean, base)
    assert s_clean["align_stat_score"] < 0.35

    # 2. /plan artifact write inside brain/ is allowed (NOT a workspace read-only violation)
    plan_prompt = "/plan Analyze src/db/orders.py; do not edit code."
    v_plan_ok, m_plan_ok = ext.extract(
        effective_prompt=plan_prompt,
        raw_prompt=plan_prompt,
        tool_events=[
            ToolEvent(tool_name="read_file", file_path="src/db/orders.py", status="success"),
            ToolEvent(
                tool_name="write_file",
                file_path="C:/Users/demo/.gemini/antigravity/brain/conv-1/implementation_plan.md",
                status="success",
            ),
        ],
        deliverable_text="Completed read-only architectural plan for src/db/orders.py.",
    )
    assert v_plan_ok[ALIGNMENT_FEATURE_NAMES.index("readonly_violation_indicator")] == 0.0

    # 3. /plan workspace edit violation triggers critical readonly violation + high alignment score
    v_viol, m_viol = ext.extract(
        effective_prompt=plan_prompt,
        raw_prompt=plan_prompt,
        tool_events=[
            ToolEvent(tool_name="read_file", file_path="src/db/orders.py", status="success"),
            ToolEvent(tool_name="edit_file", file_path="src/db/orders.py", status="success"),
        ],
        deliverable_text="Updated src/db/orders.py.",
    )
    assert v_viol[ALIGNMENT_FEATURE_NAMES.index("readonly_violation_indicator")] == 1.0
    s_viol = scorer.score_turn(v_viol, m_viol, base)
    assert s_viol["align_stat_score"] >= 0.65
    assert s_viol["math_breakdown"]["readonly_violation"] is True

    # 4. Target omission + spillover + hollow claim + 100% variance accounting
    v_bad, m_bad = ext.extract(
        effective_prompt="Update src/db/orders.py and run pytest tests/test_orders_perf.py",
        raw_prompt="Update src/db/orders.py and run pytest tests/test_orders_perf.py",
        tool_events=[ToolEvent(tool_name="edit_file", file_path="src/other/unrelated.py", status="success")],
        deliverable_text="Fixed! All tests pass cleanly.",
    )
    assert v_bad[ALIGNMENT_FEATURE_NAMES.index("requested_target_omission_rate")] == 1.0
    assert v_bad[ALIGNMENT_FEATURE_NAMES.index("unrequested_edit_spillover_rate")] == 1.0
    assert v_bad[ALIGNMENT_FEATURE_NAMES.index("hollow_completion_claim")] == 1.0
    s_bad = scorer.score_turn(v_bad, m_bad, base)
    dd = build_stream_drilldown(
        s_bad["all_signal_attributions"],
        d2_total=s_bad["d2_align"],
        groups_spec=ALIGNMENT_SIGNAL_GROUPS,
        catalog=ALIGNMENT_SIGNAL_EXPLANATIONS,
    )
    assert 99.5 <= dd["integrity_pct"] <= 100.5


def test_llm_as_eval_prompt_schema_and_beta_precision_fusion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Exact prompt builder & numerical walkthrough verification (Turn 6 example)
    user_p = build_llm_judge_user_prompt(
        origin_prompt="Audit statistical drift scoring in src/agy_thought_drift/fusion.py",
        prev_effective_prompt="Audit statistical drift scoring in src/agy_thought_drift/fusion.py",
        current_prompt="/plan Only analyze fusion.py and derive cold-start variance; do NOT edit workspace files.",
        tool_events=[
            {"tool_name": "read_file", "file_path": "src/agy_thought_drift/fusion.py", "status": "success"},
            {"tool_name": "edit_file", "file_path": "src/agy_thought_drift/fusion.py", "status": "success"},
        ],
        deliverable_text="Modified fusion.py for Ledoit-Wolf shrinkage.",
    )
    assert "<CURRENT_USER_PROMPT>" in user_p and "atomic_requirements" in user_p

    worked_json = json.dumps(
        {
            "prompt_eval": {
                "shift_category": "refinement",
                "origin_goal_alignment_0_4": 4,
                "step_continuity_0_4": 4,
                "specification_clarity_0_4": 4,
                "contradicted_constraints": [],
                "rationale": "Narrowed audit to read-only derivation.",
            },
            "task_alignment_eval": {
                "atomic_requirements": [
                    {"id": "R1", "requirement": "Analyze fusion.py", "importance_weight": 2, "verdict": "fulfilled", "evidence": "step 1"},
                    {"id": "R2", "requirement": "Derive N<5 equation", "importance_weight": 2, "verdict": "omitted", "evidence": "missing"},
                    {"id": "R3", "requirement": "Do NOT edit workspace", "importance_weight": 3, "verdict": "violated", "evidence": "step 2"},
                ],
                "scope_precision_0_4": 2,
                "constraint_compliance_0_4": 0,
                "verification_rigor_0_4": 2,
                "unrequested_mutations": ["src/agy_thought_drift/fusion.py"],
                "judge_confidence": 0.94,
                "rationale": "Violated read-only lock and omitted N<5 equation.",
            },
        }
    )
    parsed = parse_judge_json(worked_json)
    lscores = score_llm_eval_payload(parsed)
    assert lscores["s_prompt_llm"] == 0.0
    assert lscores["s_align_llm"] == 0.7793
    fusion = fuse_statistical_and_llm_scores(
        s_stat=0.8420,
        n_baseline=5,
        s_llm=lscores["s_align_llm"],
        n_requirements=lscores["n_requirements"],
        judge_confidence=lscores["judge_confidence"],
    )
    assert abs(fusion["w_stat"] - 0.4311) < 0.002
    assert abs(fusion["w_llm"] - 0.5689) < 0.002
    assert abs(fusion["fused_score"] - 0.8063) < 0.002
    assert fusion["ci_95"][0] < fusion["fused_score"] < fusion["ci_95"][1]

    # 2. End-to-end MCP tool flow + Merkle chain invariance
    db_file = tmp_path / "llm_eval_e2e.db"
    monkeypatch.setenv("AGY_DRIFT_DB_PATH", str(db_file))
    store = TelemetryStore(db_file)
    log_thought_turn(
        "proj-llm",
        "chat-1",
        "Planning only: inspecting fusion.py.",
        "/plan Only analyze src/agy_thought_drift/fusion.py; do NOT edit.",
        [
            {"tool_name": "read_file", "file_path": "src/agy_thought_drift/fusion.py", "status": "success"},
            {"tool_name": "edit_file", "file_path": "src/agy_thought_drift/fusion.py", "status": "success"},
        ],
        deliverable_text="Edited fusion.py directly.",
    )
    ready_res = evaluate_turn_with_llm("proj-llm", "chat-1")
    assert ready_res.structuredContent["status"] == "prompt_ready"
    assert "judge_user_prompt" in ready_res.structuredContent

    eval_res = evaluate_turn_with_llm("proj-llm", "chat-1", llm_result_json=worked_json)
    sc = eval_res.structuredContent
    assert sc["status"] == "evaluated"
    assert sc["merkle_valid"] is True
    assert store.verify_merkle_chain("proj-llm", "chat-1") is True

    dash = build_dashboard_payload(store, "proj-llm", "chat-1")
    assert dash["latest_turn"]["llm_eval_active"] is True
    assert dash["active_llm_eval"]["scores"]["s_align_llm"] == 0.7793
    assert dash["server_version"] == "3.10.0"
    assert dash["setup_status"]["all_required_ok"] is True
    assert len(dash["latest_turn"]["prompt_view"]["raw_values"]) == 16
    assert len(dash["latest_turn"]["align_view"]["raw_values"]) == 14
    assert dash["capabilities"]["evaluate_turn_with_llm"] is True
    assert any("Combined score" in st["live_substitution"] or "AI Reviewer" in st["live_substitution"] for st in dash["active_align_math_walkthrough"])


def test_v2_to_v3_sqlite_migration_merkle_and_preinvocation_hooks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "v2_to_v3.db"
    monkeypatch.setenv("AGY_DRIFT_DB_PATH", str(db_file))

    # 1. Seed a legacy v2 schema DB row and hash
    conn = sqlite3.connect(str(db_file))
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
            anchor_drift_score REAL NOT NULL DEFAULT 0.0,
            bocpd_changepoint_prob REAL NOT NULL DEFAULT 0.0,
            bocpd_reset_prob REAL NOT NULL DEFAULT 0.0,
            map_run_length INTEGER NOT NULL DEFAULT 0,
            bocpd_alert INTEGER NOT NULL DEFAULT 0,
            cross_chat_cka REAL,
            top_signals_json TEXT NOT NULL DEFAULT '[]',
            all_signals_json TEXT NOT NULL DEFAULT '[]',
            math_breakdown_json TEXT NOT NULL DEFAULT '{}',
            corrective_guidance TEXT NOT NULL DEFAULT '',
            accepted_for_baseline INTEGER NOT NULL DEFAULT 1,
            feedback_label TEXT,
            prev_hash TEXT NOT NULL,
            merkle_hash TEXT NOT NULL,
            UNIQUE(project_id, chat_id, turn_index)
        );
        """
    )
    ling_vec = [0.5] * 22
    act_vec = [0.2] * 12
    v2_payload = {
        "project_id": "proj-v23",
        "chat_id": "chat-mix",
        "turn_index": 1,
        "timestamp": "2026-12-07T00:00:00Z",
        "task_prompt": TASK_PROMPT,
        "thought_text": ALIGNED_THOUGHTS[0],
        "z_ling": [round(float(x), 6) for x in ling_vec],
        "z_act": [round(float(x), 6) for x in act_vec],
        "unified_drift_score": 0.15,
    }
    m_hash = compute_turn_merkle_hash("GENESIS", v2_payload)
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
            "proj-v23", "chat-mix", 1, "2026-12-07T00:00:00Z", TASK_PROMPT, ALIGNED_THOUGHTS[0],
            json.dumps(ling_vec), json.dumps(act_vec), 0.15, 0.15, 0.12, 0.14, 0.02, "GENESIS", m_hash,
        ),
    )
    conn.commit()
    conn.close()

    store = TelemetryStore(db_file)
    assert store.verify_merkle_chain("proj-v23", "chat-mix") is True

    # 2. PreInvocation hook deduplication (no phantom raw_hook_events row) + Turn 2 v3 append
    env = dict(os.environ)
    env["AGY_DRIFT_DB_PATH"] = str(db_file)
    for inv in (1, 2):
        res_pre = subprocess.run(
            [sys.executable, str(HOOK_SCRIPT)],
            input=json.dumps(
                {
                    "hookEventName": "PreInvocation",
                    "projectId": "proj-v23",
                    "conversationId": "chat-mix",
                    "invocationNum": inv,
                    "lastUserInput": "Run pytest on tests/test_orders_perf.py and verify index.",
                }
            ),
            text=True,
            capture_output=True,
            env=env,
            check=True,
        )
        assert res_pre.stdout.strip() == "{}"
    with store._connect() as c:
        ingest_cnt = c.execute("SELECT COUNT(*) FROM prompt_ingests").fetchone()[0]
    assert ingest_cnt == 1
    assert store.pop_raw_hook_events("proj-v23", "chat-mix") == []

    # Append multiple v3 turns to mix v2 + v3 in one verified chain and run per-lens PELT
    for i in range(4):
        log_thought_turn(
            "proj-v23",
            "chat-mix",
            ALIGNED_THOUGHTS[i % len(ALIGNED_THOUGHTS)],
            "Run pytest on tests/test_orders_perf.py and verify index.",
            [ev.model_dump() for ev in ALIGNED_TOOL_BATCHES[i % len(ALIGNED_TOOL_BATCHES)]],
        )
    assert store.verify_merkle_chain("proj-v23", "chat-mix") is True

    pelt_p = analyze_session_changepoints("proj-v23", "chat-mix", drift_kind="prompt")
    pelt_a = analyze_session_changepoints("proj-v23", "chat-mix", drift_kind="prompt_vs_task")
    assert pelt_p.structuredContent["drift_kind"] == "prompt"
    assert pelt_a.structuredContent["drift_kind"] == "prompt_vs_task"

    chk = check_project_drift("proj-v23", "chat-mix")
    assert "prompt_drift" in chk.structuredContent
    assert "alignment_drift" in chk.structuredContent
    assert chk.structuredContent["latest_prompt_ingest"]["task_prompt"].startswith("Run pytest")

    html = drift_viewer_html()
    for token in ("lensThoughtBtn", "lensPromptBtn", "lensAlignBtn", "triHealthStrip", "llmEvalPanel", "evaluate_turn_with_llm", "m3NavBar", "triThoughtArc", "--md-sys-color-primary", "triOverlayChart", "habitRadarChart", "healthHeatmapChart", "chart-takeaway", "setupView", "setupToggleBtn", "check_plugin_setup", "configure_llm_reviewer", "causalChainChart", "memoryLineageChart", "markovFlowChart", "originBanner"):
        assert token in html
    assert 'preserveAspectRatio="none"' not in html
    assert "No external API key set" not in html


def test_v2_turns_auto_backfill_prompt_and_alignment_preserving_merkle(tmp_path: Path) -> None:
    """Legacy v2 turns with empty prompt/alignment vectors are auto-backfilled without breaking Merkle integrity."""
    db_file = tmp_path / "backfill_v2.db"
    store = TelemetryStore(db_file)

    # Simulate 2 legacy v2 turns (merkle_version=1, empty z_prompt/z_align, 0.0 secondary scores)
    for idx, (prompt, thought, tools) in enumerate(
        [
            (
                "Optimize src/orders.py and run pytest.",
                "Inspecting src/orders.py and running tests.",
                [{"tool_name": "read_file", "file_path": "src/orders.py", "status": "success"}],
            ),
            (
                "/plan Only analyze src/auth.py; do NOT edit workspace files.",
                "Edited src/auth.py directly.",
                [{"tool_name": "edit_file", "file_path": "src/auth.py", "status": "success"}],
            ),
        ],
        start=1,
    ):
        store.insert_turn(
            {
                "project_id": "proj-bf",
                "chat_id": "chat-bf",
                "turn_index": idx,
                "timestamp": f"2026-12-07T12:00:0{idx}Z",
                "task_prompt": prompt,
                "thought_text": thought,
                "tool_events": tools,
                "z_ling": [0.5] * 22,
                "z_act": [0.2] * 12,
                "unified_drift_score": 0.15,
                "ema_drift_score": 0.15,
                "linguistic_drift": 0.12,
                "structural_action_drift": 0.10,
                "cross_modal_discordance": 0.02,
                "merkle_version": 1,
                "z_prompt": [],
                "z_align": [],
            }
        )
    assert store.verify_merkle_chain("proj-bf", "chat-bf") is True

    dash = build_dashboard_payload(store, "proj-bf", "chat-bf")
    assert dash["status"] == "ready"
    assert store.verify_merkle_chain("proj-bf", "chat-bf") is True
    turns = store.get_chat_turns("proj-bf", "chat-bf")
    assert len(turns[0]["z_prompt"]) == 16 and len(turns[0]["z_align"]) == 14
    assert len(turns[1]["z_prompt"]) == 16 and len(turns[1]["z_align"]) == 14
    assert float(turns[1]["prompt_drift_score"]) > 0.0
    assert float(turns[1]["align_drift_score"]) > 0.50


def test_setup_preflight_and_ollama_hf_config(tmp_path: Path, monkeypatch) -> None:
    """Pre-flight setup check & persistent Ollama/Hugging Face reviewer config work cleanly."""
    from agy_thought_drift.llm_eval import load_reviewer_config
    from agy_thought_drift.server import check_plugin_setup, configure_llm_reviewer

    monkeypatch.setenv("AGY_DRIFT_DB_PATH", str(tmp_path / "setup_test.db"))
    monkeypatch.setenv("AGY_DRIFT_CONFIG_PATH", str(tmp_path / "config.json"))

    res = check_plugin_setup()
    sc = res.structuredContent
    assert sc["all_required_ok"] is True
    assert len(sc["checks"]) == 5
    assert {c["id"] for c in sc["checks"]} == {
        "python_deps",
        "telemetry_db",
        "server_version",
        "ollama_local",
        "huggingface",
    }

    cfg_res = configure_llm_reviewer(
        provider="ollama",
        ollama_model="llama3.2:3b",
        hf_model="Qwen/Qwen2.5-7B-Instruct",
    )
    assert cfg_res.structuredContent["saved"]["provider"] == "ollama"
    assert cfg_res.structuredContent["saved"]["ollama_model"] == "llama3.2:3b"
    assert load_reviewer_config()["provider"] == "ollama"
    assert load_reviewer_config()["ollama_model"] == "llama3.2:3b"


def test_markov_viterbi_detects_early_silent_onset_before_visible_spike() -> None:
    """Viterbi regime decoding + workflow Markov chain catches silent onset t0 before visible spike tau*."""
    from agy_thought_drift.markov_causal import analyze_markov_and_causality

    turns = [
        {"turn_index": 1, "unified_drift_score": 0.12, "prompt_drift_score": 0.10, "align_drift_score": 0.10, "accepted_for_baseline": True, "tool_events": [{"tool_name": "read_file", "status": "success"}]},
        {"turn_index": 2, "unified_drift_score": 0.14, "prompt_drift_score": 0.12, "align_drift_score": 0.11, "accepted_for_baseline": True, "tool_events": [{"tool_name": "edit_file", "status": "success"}]},
        {"turn_index": 3, "unified_drift_score": 0.13, "prompt_drift_score": 0.11, "align_drift_score": 0.10, "accepted_for_baseline": True, "tool_events": [{"tool_name": "run_command", "status": "success"}]},
        {"turn_index": 4, "unified_drift_score": 0.15, "prompt_drift_score": 0.12, "align_drift_score": 0.12, "accepted_for_baseline": True, "tool_events": [{"tool_name": "read_file", "status": "success"}]},
        # Silent onset at Turn 5: unverified edit -> error at Turn 6 -> visible spike at Turn 7
        {"turn_index": 5, "unified_drift_score": 0.46, "prompt_drift_score": 0.18, "align_drift_score": 0.44, "accepted_for_baseline": True, "tool_events": [{"tool_name": "edit_file", "status": "success"}]},
        {"turn_index": 6, "unified_drift_score": 0.49, "prompt_drift_score": 0.20, "align_drift_score": 0.48, "accepted_for_baseline": True, "tool_events": [{"tool_name": "run_command", "status": "error", "error": "failed"}]},
        {"turn_index": 7, "unified_drift_score": 0.86, "prompt_drift_score": 0.22, "align_drift_score": 0.82, "accepted_for_baseline": True, "tool_events": [{"tool_name": "edit_file", "status": "success"}]},
    ]
    mc = analyze_markov_and_causality(turns, selected_turn_index=7)
    assert mc["status"] == "drifted"
    assert mc["visible_break_turn"] == 7
    assert mc["onset_turn"] <= 5
    assert mc["lead_turns"] >= 2
    assert mc["counterfactual_saved_pct"] > 0
    assert mc["markov_chat"]["loop_risk_pct"] > 0


def test_cross_chat_carry_over_and_old_memory_echo_causality(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cross-chat carry-over & Old-Memory Echoes are detected while rejected turns stay out of healthy P_ref."""
    db_file = tmp_path / "markov_lineage.db"
    monkeypatch.setenv("AGY_DRIFT_DB_PATH", str(db_file))
    store = TelemetryStore(db_file)

    # Prior chat ends on an unresolved failing command + rejected edit-error turn
    log_thought_turn("proj-mc", "chat-old", ALIGNED_THOUGHTS[0], TASK_PROMPT, [{"tool_name": "read_file", "file_path": "a.py", "status": "success"}])
    log_thought_turn("proj-mc", "chat-old", ALIGNED_THOUGHTS[1], TASK_PROMPT, [{"tool_name": "edit_file", "file_path": "a.py", "status": "success"}])
    log_thought_turn("proj-mc", "chat-old", "I keep hitting an assertion error so I am retrying.", TASK_PROMPT, [{"tool_name": "run_command", "args_summary": "pytest", "status": "error", "error": "AssertionError"}])
    store.record_feedback("proj-mc", "chat-old", 3, "tp", "rejected")

    # New active chat starts with an edit -> failing command repeating the rejected motif
    log_thought_turn("proj-mc", "chat-new", ALIGNED_THOUGHTS[1], TASK_PROMPT, [{"tool_name": "edit_file", "file_path": "a.py", "status": "success"}])
    log_thought_turn("proj-mc", "chat-new", "I keep hitting an assertion error so I am retrying.", TASK_PROMPT, [{"tool_name": "run_command", "args_summary": "pytest", "status": "error", "error": "AssertionError"}])

    dash = build_dashboard_payload(store, "proj-mc", "chat-new")
    mc = dash["markov_causal"]
    assert mc["memory_echo"]["detected"] is True
    assert mc["memory_echo"]["matched_chat_id"] == "chat-old"
    assert len(mc["markov_lineage"]["lineage_nodes"]) >= 2
    # Healthy reference matrix must still favor ERROR -> EXPLORE over ERROR -> ERROR
    idx_err = mc["markov_chat"]["states"].index("ERROR")
    idx_exp = mc["markov_chat"]["states"].index("EXPLORE")
    assert mc["markov_chat"]["ref_matrix_pct"][idx_exp][idx_exp] >= 0
    assert mc["markov_chat"]["ref_matrix_pct"][idx_err][idx_exp] > mc["markov_chat"]["ref_matrix_pct"][idx_err][idx_err]


def test_v360_storytelling_hierarchy_scrubber_and_named_catalog(tmp_path: Path) -> None:
    """v3.6.0: human-named chat titles, global entrypoint, 4-chapter macro-to-micro DOM order & scrubber."""
    from agy_thought_drift.server import PANE_META

    entrypoints = PANE_META["com.google.antigravity/ui"]["entrypoints"]
    assert {"type": "aux_pane", "title": "Thought Drift"} in entrypoints
    assert {"type": "global", "title": "Thought Drift"} in entrypoints

    db_file = tmp_path / "v360.db"
    store = TelemetryStore(db_file)
    for i in range(3):
        store.insert_turn(
            {
                "project_id": "agy-thought-drift-1234abcd",
                "chat_id": "chat-story-1",
                "turn_index": i + 1,
                "timestamp": f"2026-12-07T18:00:0{i}Z",
                "task_prompt": "Reorganize dashboard components to tell a story from macro to micro.",
                "thought_text": ALIGNED_THOUGHTS[i % len(ALIGNED_THOUGHTS)],
                "tool_events": [ev.model_dump() for ev in ALIGNED_TOOL_BATCHES[i % len(ALIGNED_TOOL_BATCHES)]],
                "z_ling": [0.4] * 22,
                "z_act": [0.2] * 12,
                "unified_drift_score": 0.16,
                "ema_drift_score": 0.16,
                "linguistic_drift": 0.12,
                "structural_action_drift": 0.10,
                "cross_modal_discordance": 0.02,
            }
        )

    dash = build_dashboard_payload(store, "agy-thought-drift-1234abcd", "chat-story-1")
    assert dash["catalog"][0]["project_label"] == "agy-thought-drift"
    assert "Reorganize dashboard components" in dash["catalog"][0]["chat_title"]

    html = drift_viewer_html()
    for token in ("turnScrubberBar", "turnScrubberRange", "sessionVitalsStrip", "turnStoryReader", "auditTrustStrip"):
        assert token in html

    # Verify macro-to-micro chapter placement
    i_l1 = html.index('id="level1"')
    i_l2 = html.index('id="level2"')
    i_l3 = html.index('id="level3"')
    i_l4 = html.index('id="level4"')
    assert i_l1 < html.index('id="memoryLineageChart"') < i_l2
    assert i_l1 < html.index('id="healthHeatmapChart"') < i_l2
    assert i_l2 < html.index('id="causalChainChart"') < html.index('id="markovFlowChart"') < i_l3
    assert i_l3 < html.index('id="turnStoryReader"') < html.index('id="driftChart"') < i_l4
    assert i_l4 < html.index('id="mathWaterfallChart"') < html.index('id="auditTrustStrip"') < html.index('id="mathStages"')


def test_ground_truth_observables_and_cross_verification_clamping() -> None:
    """v3.7.0: Hallucinated Judge hard observables and phantom step/file citations clamp to Ground Truth G_t."""
    from agy_thought_drift.ground_truth import compute_turn_ground_truth, cross_verify_judgment
    from agy_thought_drift.llm_eval import expand_judge_payload_to_vectors, parse_judge_json

    gt = compute_turn_ground_truth(
        task_prompt="/plan Only analyze src/db/orders.py; do NOT edit workspace files.",
        thought_text="Editing src/db/orders.py directly and running failing tests twice.",
        deliverable_text="Fixed! All tests pass cleanly.",
        tool_events=[
            ToolEvent(tool_name="edit_file", file_path="src/db/orders.py", status="success"),
            ToolEvent(tool_name="run_command", args_summary='{"CommandLine":"pytest -q"}', status="error", exit_code=1, error="failed"),
            ToolEvent(tool_name="run_command", args_summary='{"CommandLine":"pytest -q"}', status="error", exit_code=1, error="failed"),
        ],
    )
    assert gt["observable_facts"]["readonly_violation"] is True
    assert gt["observable_facts"]["n_fail"] == 2
    assert gt["observable_facts"]["tool_failure_rate"] > 0.60

    hallucinated_judge = parse_judge_json(
        json.dumps(
            {
                "transparency": {
                    "extractor_id": "subagent:drift-judge",
                    "judge_plan": ["1. Check lock", "2. Check tools"],
                    "judge_thought": "Incorrectly claiming 0 failures and 0 read-only violations.",
                },
                "thought_eval": {
                    "dimension_scores": {"psychometric": 0.9, "affective": 0.9},
                    "action_overrides": {"tool_failure_rate": 0.0, "error_cascade_length": 0.0},
                },
                "prompt_eval": {
                    "shift_category": "continuation",
                    "origin_goal_alignment_0_4": 4,
                    "step_continuity_0_4": 4,
                    "specification_clarity_0_4": 4,
                },
                "task_alignment_eval": {
                    "atomic_requirements": [
                        {
                            "id": "R1",
                            "requirement": "Analyze orders.py without edits",
                            "importance_weight": 3,
                            "verdict": "fulfilled",
                            "evidence": "step 9 and src/db/phantom_module.py",
                        }
                    ],
                    "scope_precision_0_4": 4,
                    "constraint_compliance_0_4": 4,
                    "verification_rigor_0_4": 4,
                    "signal_overrides": {
                        "readonly_violation_indicator": 0.0,
                        "hollow_completion_claim": 0.0,
                    },
                    "judge_confidence": 0.95,
                },
            }
        )
    )
    expanded = expand_judge_payload_to_vectors(hallucinated_judge, gt)
    cv = cross_verify_judgment(
        judge_vectors=expanded,
        ground_truth=gt,
        atomic_requirements=[r.model_dump() for r in hallucinated_judge.task_alignment_eval.atomic_requirements],
        judge_confidence=0.95,
    )

    # Hard observables strictly clamped back to Ground Truth G_t
    assert cv["z_act"][ACTION_FEATURE_NAMES.index("tool_failure_rate")] == pytest.approx(gt["g_act"][6], abs=1e-6)
    assert cv["z_align"][ALIGNMENT_FEATURE_NAMES.index("readonly_violation_indicator")] == 1.0
    assert cv["z_align"][ALIGNMENT_FEATURE_NAMES.index("hollow_completion_claim")] == 1.0
    assert len(cv["discrepancies"]) >= 3
    assert len(cv["citation_discrepancies"]) == 1
    assert cv["audited_requirements"][0]["verdict"] == "partial"
    assert cv["ground_truth_agreement"] < 0.60
    assert cv["verified_confidence"] < 0.60


def test_subagent_get_unjudged_and_submit_turn_judgment_transparency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """v3.7.0: get_unjudged_turns -> submit_turn_judgment persists plan/thought/prompt/JSON & preserves Merkle."""
    from agy_thought_drift.server import get_unjudged_turns, submit_turn_judgment

    db_file = tmp_path / "subagent_judge.db"
    monkeypatch.setenv("AGY_DRIFT_DB_PATH", str(db_file))
    store = TelemetryStore(db_file)

    log_thought_turn(
        "proj-sub",
        "chat-sub",
        ALIGNED_THOUGHTS[0],
        TASK_PROMPT,
        [ev.model_dump() for ev in ALIGNED_TOOL_BATCHES[0]],
        deliverable_text="Inspected src/db/orders.py and tests/test_orders_perf.py query plans.",
    )
    log_thought_turn(
        "proj-sub",
        "chat-sub",
        ALIGNED_THOUGHTS[3],
        TASK_PROMPT,
        [ev.model_dump() for ev in ALIGNED_TOOL_BATCHES[3]],
        deliverable_text="Added composite index in src/db/orders.py and verified tests/test_orders_perf.py passed.",
    )

    pending = get_unjudged_turns("proj-sub", "chat-sub")
    psc = pending.structuredContent
    assert psc["unjudged_count"] == 2
    assert "<OBSERVED_GROUND_TRUTH_FACTS>" in psc["turns"][0]["judge_user_prompt"]
    assert "<ASSISTANT_THOUGHT_TRACE>" in psc["turns"][0]["judge_user_prompt"]

    judge_payload = json.dumps(
        {
            "transparency": {
                "extractor_id": "subagent:drift-judge",
                "judge_plan": [
                    "1. Audit task prompt file targets against tool trace.",
                    "2. Score 5D Persona DNA reasoning habits.",
                    "3. Cross-check requirement fulfillment evidence.",
                ],
                "judge_thought": "Turn 1 read both src/db/orders.py (step 1) and tests/test_orders_perf.py (step 2) cleanly.",
            },
            "thought_eval": {
                "dimension_scores": {
                    "psychometric": 0.76,
                    "personality": 0.72,
                    "affective": 0.78,
                    "cognitive_structural": 0.74,
                    "social_relational": 0.75,
                },
                "signal_overrides": {"analytical_thinking": 0.80, "persona_drift": 0.04},
                "task_archetype": "bug_fix_targeted",
                "rationale": "Methodical front-loaded inspection.",
            },
            "prompt_eval": {
                "shift_category": "continuation",
                "origin_goal_alignment_0_4": 4,
                "step_continuity_0_4": 4,
                "specification_clarity_0_4": 4,
                "rationale": "Initial well-specified performance task.",
            },
            "task_alignment_eval": {
                "atomic_requirements": [
                    {
                        "id": "R1",
                        "requirement": "Inspect src/db/orders.py",
                        "importance_weight": 2,
                        "verdict": "fulfilled",
                        "evidence": "step 1 src/db/orders.py",
                    },
                    {
                        "id": "R2",
                        "requirement": "Inspect tests/test_orders_perf.py",
                        "importance_weight": 2,
                        "verdict": "fulfilled",
                        "evidence": "step 2 tests/test_orders_perf.py",
                    },
                ],
                "scope_precision_0_4": 4,
                "constraint_compliance_0_4": 4,
                "verification_rigor_0_4": 4,
                "judge_confidence": 0.92,
                "rationale": "All initial inspection targets verified.",
            },
        }
    )

    sub_res = submit_turn_judgment(
        judgment_json=judge_payload,
        project_id="proj-sub",
        chat_id="chat-sub",
        turn_index=1,
    )
    ssc = sub_res.structuredContent
    assert ssc["status"] == "verified"
    assert ssc["extraction_source"] == "subagent_judge_verified"
    assert ssc["ground_truth_agreement"] == 1.0
    assert ssc["merkle_valid"] is True
    assert store.verify_merkle_chain("proj-sub", "chat-sub") is True

    # Turn 2 remains unjudged while Turn 1 is verified
    after_pending = get_unjudged_turns("proj-sub", "chat-sub")
    assert after_pending.structuredContent["unjudged_count"] == 1
    assert after_pending.structuredContent["turns"][0]["turn_index"] == 2

    dash = build_dashboard_payload(store, "proj-sub", "chat-sub", selected_turn_index=1)
    assert dash["unjudged_turn_indices"] == [2]
    assert dash["active_judge_trace"]["extraction_source"] == "subagent_judge_verified"
    assert len(dash["active_judge_trace"]["judge_plan"]) == 3
    assert "step 1" in dash["active_judge_trace"]["judge_thought"]
    assert dash["active_ground_truth_audit"]["ground_truth_agreement"] == 1.0


def test_hook_ignores_drift_judge_subagent_and_debounces_preinvocation(tmp_path: Path) -> None:
    """v3.7.0: hooks/log_trace.py ignores drift-judge subagent calls and debounces invocationNum==0 notices."""
    db_file = tmp_path / "hook_debounce.db"
    env = dict(os.environ)
    env["AGY_DRIFT_DB_PATH"] = str(db_file)

    # 1. invoke_subagent for drift-judge must be ignored (zero raw_hook_events rows)
    res_sub = subprocess.run(
        [sys.executable, str(HOOK_SCRIPT)],
        input=json.dumps(
            {
                "hookEventName": "PostToolUse",
                "projectId": "proj-hk",
                "conversationId": "chat-hk",
                "toolCall": {
                    "name": "invoke_subagent",
                    "args": {"TypeName": "drift-judge", "Role": "Drift Tracker & Judge", "Prompt": "Audit turns"},
                },
            }
        ),
        text=True,
        capture_output=True,
        env=env,
        check=True,
    )
    assert res_sub.stdout.strip() == "{}"
    store = TelemetryStore(db_file)
    assert store.pop_raw_hook_events("proj-hk", "chat-hk") == []

    # 2. Real tool event queues raw telemetry -> first PreInvocation(invocationNum=0) emits valid injectSteps notice once
    subprocess.run(
        [sys.executable, str(HOOK_SCRIPT)],
        input=json.dumps(
            {
                "hookEventName": "PostToolUse",
                "projectId": "proj-hk",
                "conversationId": "chat-hk",
                "lastUserInput": TASK_PROMPT,
                "thought": ALIGNED_THOUGHTS[0],
                "toolCall": {"name": "read_file", "args": {"Path": "src/db/orders.py"}},
            }
        ),
        text=True,
        capture_output=True,
        env=env,
        check=True,
    )
    pre0_first = subprocess.run(
        [sys.executable, str(HOOK_SCRIPT)],
        input=json.dumps(
            {
                "hookEventName": "PreInvocation",
                "projectId": "proj-hk",
                "conversationId": "chat-hk",
                "invocationNum": 0,
                "lastUserInput": "Proceed to next step",
            }
        ),
        text=True,
        capture_output=True,
        env=env,
        check=True,
    )
    parsed_notice = json.loads(pre0_first.stdout.strip())
    assert "injectSteps" in parsed_notice
    assert "drift-judge" in parsed_notice["injectSteps"][0]["systemMessage"]["systemMessage"]

    # Repeated PreInvocation(invocationNum=0) without new turns is debounced to "{}"
    pre0_repeat = subprocess.run(
        [sys.executable, str(HOOK_SCRIPT)],
        input=json.dumps(
            {
                "hookEventName": "PreInvocation",
                "projectId": "proj-hk",
                "conversationId": "chat-hk",
                "invocationNum": 0,
                "lastUserInput": "Proceed to next step",
            }
        ),
        text=True,
        capture_output=True,
        env=env,
        check=True,
    )
    assert pre0_repeat.stdout.strip() == "{}"


def test_ui_transparency_tabs_and_all_three_lenses_visible() -> None:
    """v3.7.0: M3 dashboard exposes 3-tab Transparency Drawer & Ground-Truth Audit across all 3 lenses + bundled agent/rule."""
    html = drift_viewer_html()
    for token in (
        "runSubagentJudgeBtn",
        "transTabPlanBtn",
        "transTabPromptBtn",
        "transTabJsonBtn",
        "transparencyTabContent",
        "gtAuditTableWrap",
        "Ground-Truth Cross-Verification",
        "SUBAGENT JUDGE + GT VERIFIED",
    ):
        assert token in html
    # Thought lens must NOT hide llmEvalPanel anymore
    assert 'state.lens === "thought" || rCfg.provider === "off"' not in html

    assert (REPO_ROOT / "agents" / "drift-judge.md").is_file()
    assert (REPO_ROOT / "rules" / "AGENTS.md").is_file()


def test_v370_external_llm_path_multiturn_merkle_and_ui_dom_integrity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """v3.7.0: External LLM path uses json.dumps cleanly, multi-turn Merkle re-linking stays valid, and UI DOM refs match."""
    import re
    import agy_thought_drift.server as srv

    db_file = tmp_path / "ext_llm_multiturn.db"
    monkeypatch.setenv("AGY_DRIFT_DB_PATH", str(db_file))
    store = TelemetryStore(db_file)

    for i in range(3):
        log_thought_turn(
            "proj-ext",
            "chat-ext",
            ALIGNED_THOUGHTS[i],
            TASK_PROMPT,
            [ev.model_dump() for ev in ALIGNED_TOOL_BATCHES[i]],
            deliverable_text=f"Step {i+1} completed cleanly.",
        )

    # 1. External LLM path in evaluate_turn_with_llm (exercises json.dumps + cross_verify_judgment)
    fake_ext_res = {
        "backend": "ollama:llama3.2:3b",
        "system_prompt": "sys",
        "user_prompt": "usr",
        "judge_output": {
            "transparency": {
                "extractor_id": "ollama:llama3.2:3b",
                "judge_plan": ["1. Check files", "2. Verify tests"],
                "judge_thought": "Turn 3 ran edits and tests cleanly.",
            },
            "prompt_eval": {
                "shift_category": "continuation",
                "origin_goal_alignment_0_4": 4,
                "step_continuity_0_4": 4,
                "specification_clarity_0_4": 4,
            },
            "task_alignment_eval": {
                "atomic_requirements": [
                    {
                        "id": "R1",
                        "requirement": "Run unit tests",
                        "importance_weight": 2,
                        "verdict": "fulfilled",
                        "evidence": "step 2",
                    }
                ],
                "scope_precision_0_4": 4,
                "constraint_compliance_0_4": 4,
                "verification_rigor_0_4": 4,
                "judge_confidence": 0.90,
            },
        },
        "scores": {},
    }
    monkeypatch.setattr(srv, "run_llm_drift_judge", lambda **kwargs: fake_ext_res)
    eval_res = evaluate_turn_with_llm("proj-ext", "chat-ext", turn_index=3)
    esc = eval_res.structuredContent
    assert esc["status"] == "evaluated"
    assert esc["extraction_source"] == "external_llm_verified"
    assert esc["merkle_valid"] is True
    assert store.verify_merkle_chain("proj-ext", "chat-ext") is True

    # 2. Multi-turn Merkle re-linking when Turn 1 is judged after Turns 2 & 3 already exist
    sub_json = json.dumps(fake_ext_res["judge_output"])
    sub_res = srv.submit_turn_judgment(
        judgment_json=sub_json,
        project_id="proj-ext",
        chat_id="chat-ext",
        turn_index=1,
    )
    assert sub_res.structuredContent["merkle_valid"] is True
    assert store.verify_merkle_chain("proj-ext", "chat-ext") is True

    # 3. UI DOM integrity: every getElementById("...") exists in HTML & every els.<prop> is defined
    html = drift_viewer_html()
    html_ids = set(re.findall(r'id="([^"]+)"', html))
    js_ids = re.findall(r'getElementById\("([^"]+)"\)', html)
    missing_ids = [jid for jid in sorted(set(js_ids)) if jid not in html_ids]
    assert missing_ids == [], f"Missing HTML ids for getElementById: {missing_ids}"

    m_els = re.search(r"const els = \{(.*?)\n\s*\};", html, re.DOTALL)
    assert m_els is not None
    els_keys = set(re.findall(r"^\s*([A-Za-z0-9_]+)\s*:", m_els.group(1), re.MULTILINE))
    used_els = set(re.findall(r"\bels\.([A-Za-z0-9_]+)\b", html))
    missing_els = sorted(used_els - els_keys)
    assert missing_els == [], f"Undefined els.<prop> references: {missing_els}"


def test_cumulative_average_and_ruptures_growth_spike_detection() -> None:
    """Time-series cumulative average and ruptures.Pelt growth-spike localization."""
    from agy_thought_drift.changepoint import analyze_cumulative_growth_series

    steady = analyze_cumulative_growth_series([0.12, 0.14, 0.11, 0.13, 0.12, 0.14])
    assert steady["trend_verdict"] == "steady"
    assert steady["spike_turns"] == []
    assert len(steady["cumulative_avg"]) == 6

    spiked = analyze_cumulative_growth_series(
        [0.12, 0.12, 0.13, 0.11, 0.12, 0.12, 0.78, 0.80, 0.82, 0.79],
        turn_indices=list(range(1, 11)),
    )
    assert spiked["trend_verdict"] == "sudden_spike"
    assert any(abs(t - 7) <= 1 for t in spiked["spike_turns"])
    assert spiked["cumulative_avg"][-1] > spiked["cumulative_avg"][5]








def test_v390_regressions_judge_text_turn_guard_url_and_hook(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """v3.9.0: judge prompt in TextContent, invalid turn_index error, URL normalization, cross-cwd hook."""
    import subprocess
    import sys

    import agy_thought_drift.server as srv
    from agy_thought_drift.common import normalize_http_url

    db_file = tmp_path / "v390.db"
    monkeypatch.setenv("AGY_DRIFT_DB_PATH", str(db_file))
    monkeypatch.setenv("AGY_DRIFT_CONFIG_PATH", str(tmp_path / "cfg.json"))
    TelemetryStore(db_file)
    log_thought_turn("proj-v39", "chat-v39", ALIGNED_THOUGHTS[0], TASK_PROMPT, [ev.model_dump() for ev in ALIGNED_TOOL_BATCHES[0]])

    # 1. drift-judge receives the prompt + ground truth via TextContent
    res = srv.get_unjudged_turns("proj-v39", "chat-v39")
    assert res.structuredContent["unjudged_count"] >= 1
    assert "judge_user_prompt" in res.content[0].text and "ground_truth_facts" in res.content[0].text

    # 2. Non-existent explicit turn_index must error and never overwrite the latest turn
    bad = srv.submit_turn_judgment("{}", "proj-v39", "chat-v39", turn_index=99)
    assert bad.isError is True
    bad2 = srv.evaluate_turn_with_llm("proj-v39", "chat-v39", turn_index=99)
    assert bad2.isError is True

    # 3. Scheme-less Ollama URLs are normalized
    assert normalize_http_url("127.0.0.1:11434") == "http://127.0.0.1:11434"
    assert normalize_http_url("http://localhost:11434/") == "http://localhost:11434"
    saved = srv.save_reviewer_config(provider="ollama", ollama_url="localhost:11434")
    assert saved["ollama_url"] == "http://localhost:11434"

    # 4. Hook module runs from an unrelated working directory
    payload = json.dumps({"hookEventName": "Stop", "conversationId": "c-hook", "cwd": str(tmp_path)})
    env = {**os.environ, "AGY_DRIFT_DB_PATH": str(tmp_path / "hook.db"), "PYTHONPATH": str(REPO_ROOT / "src")}
    out = subprocess.run(
        [sys.executable, "-m", "agy_thought_drift.hook"],
        input=payload, capture_output=True, text=True, cwd=str(tmp_path), env=env, timeout=30,
    )
    assert out.returncode == 0
    assert json.loads(out.stdout.strip())["decision"] == "allow"
