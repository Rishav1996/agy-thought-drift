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
    assert "ui/index.html" in thought_sum["verdict_sentence"]
    assert "edit_file" in thought_sum["words_vs_actions_detail"]

    prompt_sum = build_prompt_plain_summary(
        prompt_score=0.75,
        shift_type="intentional_pivot",
        turn_index=5,
        top_signals=[],
        conversation_context=ctx,
    )
    assert "appInfo" in prompt_sum["verdict_sentence"] or "ui/index.html" in prompt_sum["verdict_sentence"]

    align_sum = build_alignment_plain_summary(
        align_score=0.70,
        turn_index=5,
        top_signals=[],
        readonly_violation=True,
        conversation_context=ctx,
    )
    assert "ui/index.html" in align_sum["verdict_sentence"]
    assert "edit_file" in align_sum["verdict_sentence"]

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
