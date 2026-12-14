"""Tests for the two-stage Pre-Execution Prompt & Thought Guardrail (max 2 checks)."""

from __future__ import annotations

import os
from pathlib import Path

from agy_thought_drift import server
from agy_thought_drift.db import TelemetryStore


def _seed_history(store: TelemetryStore, project_id: str, chat_id: str) -> None:
    store.insert_turn(
        {
            "project_id": project_id,
            "chat_id": chat_id,
            "turn_index": 1,
            "timestamp": "2026-12-14T10:00:00Z",
            "task_prompt": "Fix the JWT authentication bug in src/auth.py and run auth unit tests.",
            "thought_text": "I will inspect src/auth.py to locate the JWT token expiration bug and run pytest tests/test_auth.py.",
            "deliverable_text": "Located bug in src/auth.py.",
            "z_ling": [0.0] * 22,
            "z_act": [0.0] * 12,
            "unified_drift_score": 0.12,
            "ema_drift_score": 0.12,
            "linguistic_drift": 0.10,
            "structural_action_drift": 0.12,
            "cross_modal_discordance": 0.02,
            "top_signals": [],
            "all_signals": [],
            "tool_events": [],
            "persona_dims": {},
            "math_breakdown": {},
            "extraction_source": "ground_truth_seed",
            "merkle_version": 3,
        }
    )


def test_two_stage_guardrail_raises_concerns_and_caps_at_two(tmp_path: Path, monkeypatch) -> None:
    db_file = tmp_path / "guardrail_test.db"
    monkeypatch.setenv("AGY_DRIFT_DB_PATH", str(db_file))
    store = TelemetryStore(db_file)
    _seed_history(store, "proj-1", "chat-1")

    shifted_prompt = "Actually, redesign the billing PostgreSQL schema and deploy a Kubernetes cluster."
    r1 = server.check_prompt_guardrail(
        user_prompt=shifted_prompt,
        project_id="proj-1",
        chat_id="chat-1",
    )
    d1 = r1.structuredContent
    assert d1["stage"] == "prompt"
    assert d1["check_number"] == 1
    assert d1["checks_remaining"] == 1
    assert d1["concern_raised"] is True
    assert d1["origin_divergence"] >= 0.55

    shifted_plan = "I will rewrite the entire CSS styling system and migrate MongoDB collections to Redis."
    r2 = server.check_thought_guardrail(
        proposed_thought_or_plan=shifted_plan,
        user_prompt=shifted_prompt,
        project_id="proj-1",
        chat_id="chat-1",
    )
    d2 = r2.structuredContent
    assert d2["stage"] == "thought"
    assert d2["check_number"] == 2
    assert d2["checks_remaining"] == 0
    assert d2["concern_raised"] is True

    # 3rd check on the same request must return cached/0 remaining checks without raising a 3rd check
    r3 = server.check_thought_guardrail(
        proposed_thought_or_plan="A completely different 3rd plan",
        user_prompt=shifted_prompt,
        project_id="proj-1",
        chat_id="chat-1",
    )
    d3 = r3.structuredContent
    assert d3["checks_remaining"] == 0
    assert d3.get("cached") is True or d3.get("allowed") is False


def test_aligned_prompt_and_thought_do_not_raise_concern(tmp_path: Path, monkeypatch) -> None:
    db_file = tmp_path / "guardrail_aligned.db"
    monkeypatch.setenv("AGY_DRIFT_DB_PATH", str(db_file))
    store = TelemetryStore(db_file)
    _seed_history(store, "proj-2", "chat-2")

    aligned_prompt = "Fix the JWT authentication bug in src/auth.py and run auth unit tests now."
    r1 = server.check_prompt_guardrail(
        user_prompt=aligned_prompt,
        project_id="proj-2",
        chat_id="chat-2",
    )
    assert r1.structuredContent["concern_raised"] is False

    aligned_plan = "I will inspect src/auth.py to fix the JWT token expiration bug and run pytest tests/test_auth.py."
    r2 = server.check_thought_guardrail(
        proposed_thought_or_plan=aligned_plan,
        user_prompt=aligned_prompt,
        project_id="proj-2",
        chat_id="chat-2",
    )
    assert r2.structuredContent["concern_raised"] is False
    assert r2.structuredContent["checks_remaining"] == 0
