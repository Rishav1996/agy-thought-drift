"""Regression tests ensuring dashboard payloads and HTML contain zero generic toy traces or 0-tool fabrications."""

from __future__ import annotations

from pathlib import Path

from agy_thought_drift.explainer import (
    build_34d_drilldown,
    build_alignment_math_walkthrough,
    build_math_walkthrough,
    build_prompt_math_walkthrough,
    enrich_attributions,
)
from agy_thought_drift.markov_causal import analyze_markov_and_causality
from agy_thought_drift.models import SignalAttribution
from agy_thought_drift.task_context import classify_task_profile


def test_zero_tool_turn_marks_action_signals_inactive_and_normal_signals_calm() -> None:
    attrs = [
        SignalAttribution(
            feature_name="exploration_front_loading_ratio",
            stream="action",
            z_score=-0.88,
            abs_z=0.88,
            raw_value=0.42,
            baseline_mean=0.82,
            formatted="-0.88σ",
        ),
        SignalAttribution(
            feature_name="edit_share",
            stream="action",
            z_score=1.9,
            abs_z=1.9,
            raw_value=0.22,
            baseline_mean=0.06,
            formatted="+1.90σ",
        ),
        SignalAttribution(
            feature_name="linguistic_sync",
            stream="linguistic",
            z_score=-0.65,
            abs_z=0.65,
            raw_value=-0.11,
            baseline_mean=0.22,
            formatted="-0.65σ",
        ),
    ]
    enriched = enrich_attributions(attrs, d2_ling=1.0, d2_act=4.0, effective_tool_count=0)
    by_name = {a.feature_name: a for a in enriched}
    assert by_name["exploration_front_loading_ratio"].not_applicable is True
    assert by_name["exploration_front_loading_ratio"].variance_share_pct == 0.0
    assert "Jumping straight into edits" not in by_name["exploration_front_loading_ratio"].plain_explanation
    assert by_name["edit_share"].not_applicable is True
    assert "Within your normal range" in by_name["linguistic_sync"].plain_explanation

    dd = build_34d_drilldown(enriched, d2_ling=1.0, d2_act=4.0, effective_tool_count=0)
    action_groups = [g for g in dd["groups"] if g["stream"] == "action"]
    assert all(g["inactive"] is True and g["group_share_pct"] == 0.0 for g in action_groups)


def test_steady_markov_causal_hides_fake_deviation_chain_and_marks_unobserved_states() -> None:
    turns = [
        {"turn_index": 1, "task_prompt": "/inspect-drift", "unified_drift_score": 0.05, "tool_events": []},
        {"turn_index": 2, "task_prompt": "/inspect-drift", "unified_drift_score": 0.04, "tool_events": []},
        {"turn_index": 3, "task_prompt": "/inspect-drift", "unified_drift_score": 0.05, "tool_events": []},
    ]
    res = analyze_markov_and_causality(turns, memory_chain={"prior_chats": [], "archived_memory_turns": []})
    assert res["status"] == "steady"
    assert len(res["causal_chain_nodes"]) == 1
    assert res["causal_chain_nodes"][0]["kind"] == "steady"
    # EDIT (index 1), VERIFY (index 2), ERROR (index 3) never occurred -> observed_matrix_pct rows are None
    obs = res["markov_chat"]["observed_matrix_pct"]
    assert all(cell is None for cell in obs[1])
    assert all(cell is None for cell in obs[2])
    assert all(cell is None for cell in obs[3])
    assert res["quick_trace_step"]["quick_trace"] == ""


def test_walkthroughs_and_html_contain_zero_hardcoded_toy_traces() -> None:
    turn = {
        "turn_index": 3,
        "task_prompt": "/inspect-drift",
        "unified_drift_score": 0.05,
        "ema_drift_score": 0.07,
        "linguistic_drift": 0.0,
        "structural_action_drift": 0.04,
        "anchor_drift_score": 0.12,
        "tool_events": [],
        "top_signals": [],
        "math_breakdown": {"n_baseline": 50},
        "prompt_math": {"n_baseline": 50, "shift_classification": "aligned_continuation"},
        "align_math": {"n_baseline": 50},
    }
    wt_t = build_math_walkthrough(turn, baseline_sample_count=50, cross_chat_cka=0.62, pelt_info=None, merkle_valid=True)
    wt_p = build_prompt_math_walkthrough(turn, prompt_baseline_count=50, merkle_valid=True)
    wt_a = build_alignment_math_walkthrough(turn, align_baseline_count=50, merkle_valid=True)
    all_text = "\n".join(
        f"{s.get('title','')} {s.get('simple_analogy','')} {s.get('quick_trace','')} {s.get('live_substitution','')}"
        for s in (wt_t + wt_p + wt_a)
    )
    for forbidden in ("Quick Trace", "fitness tracker", "car has drifted", "auth.py", "billing.py", "config.json"):
        assert forbidden not in all_text, f"Found ungrounded toy text in walkthrough: {forbidden}"
    assert "/inspect-drift" in all_text

    html = Path("src/agy_thought_drift/ui/index.html").read_text(encoding="utf-8")
    for forbidden in (
        "Quick Trace (",
        "fitness tracker",
        "car has drifted",
        "billing.py",
        "Everything looks steady",
        "matched_chat_id.slice",
        "${report.project_id} / ${report.chat_id}",
        "Worth a quick look on Turn",
        "Drifting off course on Turn",
        "legacyStoryGrid",
        "computeClientJourney",
        "renderStoryPanel",
        "Awaiting structured root-alignment audit.",
        "Prior project session",
    ):
        assert forbidden not in html, f"Found ungrounded, legacy, or raw-ID text in index.html: {forbidden}"
    explainer_src = Path("src/agy_thought_drift/explainer.py").read_text(encoding="utf-8")
    for forbidden in (
        "shifted enough to double-check",
        "reads confident, ",
        "hit errors or repeats",
        "diverged from what your prompt asked",
    ):
        assert forbidden not in explainer_src, f"Found legacy Mad-Libs template in explainer.py: {forbidden}"
    for required_id in (
        "chapterContextPanel",
        "rootAlignmentPanel",
        "storyOverallFlow",
        "secondEyesPanel",
        "storyTurnByTurnFlow",
        "renderDynamicComponents",
        "storyGuardrailStrip",
    ):
        assert required_id in html, f"Missing expected v4.0 schema-driven UI container/function: {required_id}"


def test_task_profile_classifies_inspect_drift() -> None:
    prof = classify_task_profile("/inspect-drift")
    assert prof["task_type_key"] == "drift_inspection"
    assert prof["task_type_label"] == "Drift & Plugin Inspection"
