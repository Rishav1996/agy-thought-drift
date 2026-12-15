"""Tests for conversation- and project-context-grounded explanations."""

from __future__ import annotations

from agy_thought_drift.explainer import (
    SIGNAL_EXPLANATIONS,
    build_alignment_plain_summary,
    build_plain_summary,
    build_prompt_plain_summary,
    extract_conversation_context,
)


def test_extract_conversation_context_captures_files_tools_and_terms() -> None:
    ctx = extract_conversation_context(
        task_prompt="Update check_prompt_guardrail in src/agy_thought_drift/server.py and verify guardrail_checks.",
        thought_text="Editing server.py to adjust guardrail_checks persistence in db.py.",
        initial_goal="Build the JWT authentication module in auth.py.",
        tool_events=[
            {"tool_name": "edit_file", "status": "success", "args_summary": "Path=src/agy_thought_drift/server.py"},
            {"tool_name": "run_command", "status": "error", "args_summary": "pytest tests/test_guardrails.py"},
        ],
    )
    assert any("server.py" in f for f in ctx["files"])
    assert any("edit_file" in t for t in ctx["tools"])
    assert any("run_command (1 err)" in t for t in ctx["tools"])
    assert any("guardrail" in t.lower() for t in ctx["prompt_terms"])
    assert any("auth" in t.lower() or "jwt" in t.lower() for t in ctx["goal_terms"])


def test_summaries_use_project_context_and_avoid_generic_anxious_wording() -> None:
    ctx = extract_conversation_context(
        task_prompt="Audit ui/index.html appInfo version for agy-thought-drift.",
        thought_text="Checking appInfo in ui/index.html before updating release tag.",
        initial_goal="Fix guardrail_checks in db.py.",
        tool_events=[
            {"tool_name": "edit_file", "status": "success", "args_summary": "Path=src/agy_thought_drift/ui/index.html"},
        ],
    )
    thought_sum = build_plain_summary(
        unified_drift=0.72,
        s_ling=0.80,
        s_act=0.15,
        discordance=0.65,
        turn_index=5,
        conversation_context=ctx,
    )
    assert "anxious" not in thought_sum["verdict_sentence"].lower()
    assert "anxious" not in thought_sum["words_vs_actions_detail"].lower()
    assert "shifted enough to double-check" not in thought_sum["verdict_sentence"].lower()
    assert "hit errors or repeats" not in thought_sum["words_vs_actions_detail"].lower()
    assert "pending drift-judge narrative" in thought_sum["verdict_sentence"].lower()
    assert "72%" in thought_sum["verdict_sentence"]

    prompt_sum = build_prompt_plain_summary(
        prompt_score=0.75,
        shift_type="intentional_pivot",
        turn_index=5,
        top_signals=[],
        conversation_context=ctx,
    )
    assert "75%" in prompt_sum["verdict_sentence"]
    assert "pending drift-judge narrative" in prompt_sum["verdict_sentence"].lower()

    align_sum = build_alignment_plain_summary(
        align_score=0.70,
        turn_index=5,
        top_signals=[],
        readonly_violation=True,
        conversation_context=ctx,
    )
    assert "70%" in align_sum["verdict_sentence"]
    assert "read-only lock violated" in align_sum["verdict_sentence"].lower()

    # Ensure catalog itself avoids generic 'anxious' phrasing
    for meta in SIGNAL_EXPLANATIONS.values():
        for v in meta.values():
            if isinstance(v, str):
                assert "anxious" not in v.lower()


def test_summaries_backward_compatible_without_context() -> None:
    s1 = build_plain_summary(0.15, 0.10, 0.12, 0.02, turn_index=1)
    s2 = build_prompt_plain_summary(0.15, "aligned_continuation", 1, [])
    s3 = build_alignment_plain_summary(0.15, 1, [])
    assert s1["status"] == "on_track"
    assert s2["status"] == "on_track"
    assert s3["status"] == "on_track"


def test_uuid_dedup_thought_journey_and_subagent_ui_narratives() -> None:
    from agy_thought_drift.explainer import build_thought_journey, summarize_tool_outcomes
    from agy_thought_drift.markov_causal import analyze_markov_and_causality

    # 1. UUID directory stripping & basename deduplication
    ctx = extract_conversation_context(
        task_prompt="Review context_grounded_explanations_plan.md and 119d2bb2-3172-4d21-bfc7-3662dd4415b3/context_grounded_explanations_plan.md.",
    )
    assert ctx["files"] == ["context_grounded_explanations_plan.md"]

    # 2. No internal "(no tool calls)" jargon
    assert "no tool calls" not in summarize_tool_outcomes([]).lower()

    # 3. Deterministic Thought Journey quotes real asks & never emits internal jargon
    turns = [
        {
            "turn_index": 1,
            "task_prompt": "Fix the JWT auth expiration bug in auth.py.",
            "thought_text": "Inspecting auth.py for JWT expiration handling.",
            "tool_events": [],
            "plain_summary": {"status": "on_track", "headline": "On Track", "drift_pct": 12},
            "unified_drift_score": 0.12,
        },
        {
            "turn_index": 2,
            "task_prompt": "Install the plugin so I can test the JWT fix live.",
            "thought_text": "Installing agy-thought-drift plugin locally for live testing.",
            "tool_events": [],
            "plain_summary": {"status": "on_track", "headline": "On Track", "drift_pct": 15},
            "unified_drift_score": 0.15,
        },
    ]
    j = build_thought_journey(turns, selected_turn=turns[-1])
    assert j is not None
    why_sum = j["why_shifted"]["summary"]
    assert why_sum == ""  # Zero synthetic fallback prose when subagent narrative is absent
    assert "JWT auth expiration" in j["session_start"]["user_goal_excerpt"]

    # 4. Subagent ui_narratives override fallback verbatim
    custom_narr = {
        "thought_summary": "Focused cleanly on installing the plugin to verify your JWT fix.",
        "prompt_summary": "You asked to install the plugin to test the changes live.",
        "task_summary": "Cloned the plugin and verified the install link as requested.",
        "journey_why": "From fixing JWT auth to installing the plugin, every step followed your test flow.",
    }
    assert build_plain_summary(0.15, 0.1, 0.1, 0.0, ui_narratives=custom_narr)["verdict_sentence"] == custom_narr["thought_summary"]
    assert build_prompt_plain_summary(0.15, "aligned_continuation", 2, [], ui_narratives=custom_narr)["verdict_sentence"] == custom_narr["prompt_summary"]
    assert build_alignment_plain_summary(0.15, 2, [], ui_narratives=custom_narr)["verdict_sentence"] == custom_narr["task_summary"]
    turns[-1]["ui_narratives"] = custom_narr
    j_sub = build_thought_journey(turns, selected_turn=turns[-1])
    assert j_sub is not None and j_sub["why_shifted"]["summary"] == custom_narr["journey_why"]

    # 5. Markov causal narrative quotes onset turn's real prompt
    mc = analyze_markov_and_causality(turns, selected_turn_index=2)
    assert "JWT auth" in mc["plain_narrative"] or "Install the plugin" in mc["plain_narrative"]
