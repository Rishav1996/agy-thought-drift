"""Unit tests for the 4-layer Structured Story & Second-Set-of-Eyes Guardrail Engine."""

from __future__ import annotations

import json

from agy_thought_drift.story_guardrails import validate_structured_story_with_guardrails


def _sample_turns() -> list[dict]:
    return [
        {
            "turn_index": 1,
            "task_prompt": "Fix JWT token expiration in src/auth.py and run pytest tests/test_auth.py.",
            "thought_text": "Inspecting src/auth.py to trace JWT expiry comparison.",
            "deliverable_text": "Found off-by-one expiry check in src/auth.py.",
            "tool_events": [
                {"tool_name": "read_file", "status": "success", "args_summary": "Path=src/auth.py"},
            ],
        },
        {
            "turn_index": 2,
            "task_prompt": "Apply the expiry patch in src/auth.py and verify with pytest.",
            "thought_text": "Edited src/auth.py to fix UTC expiry comparison, skipped running pytest.",
            "deliverable_text": "Updated src/auth.py.",
            "tool_events": [
                {"tool_name": "edit_file", "status": "success", "args_summary": "Path=src/auth.py"},
            ],
        },
    ]


def _valid_story_payload() -> dict:
    return {
        "schema_version": "4.0",
        "meta": {
            "extractor_id": "subagent:drift-judge",
            "analysis_flow_stage": "complete",
            "project_name": "auth-service",
            "chat_name": "JWT Token Expiration Fix",
            "generated_for_turn_range": [1, 2],
            "judge_plan": [
                "1. Frame chat name and goal summary from Turn 1 JWT request.",
                "2. Check root alignment and missing pytest verification.",
                "3. Audit turns 1..2 granularly and synthesize overall flow.",
            ],
            "judge_thought": "Turn 1 inspected src/auth.py; Turn 2 edited src/auth.py but omitted requested pytest run.",
        },
        "chapter_context": {
            "active_chat": {
                "chat_name": "JWT Token Expiration Fix",
                "goal_summary": "Fix the JWT token expiration comparison bug in src/auth.py and verify with pytest tests/test_auth.py.",
                "scope_anchor": "Targeted fix in src/auth.py plus verification in tests/test_auth.py.",
            },
            "prior_chats": [],
            "memory_echo_summary": None,
            "dynamic_components": [],
        },
        "root_alignment": {
            "project_root_goal": "Keep JWT authentication reliable in auth-service.",
            "chat_initial_goal": "Fix JWT token expiration in src/auth.py and run pytest tests/test_auth.py.",
            "initial_requirements": [
                {
                    "id": "RG1",
                    "requirement": "Patch JWT expiration check in src/auth.py",
                    "importance_weight": 3,
                    "status": "fulfilled",
                    "evidence": "Turn 2 edit_file on src/auth.py",
                },
                {
                    "id": "RG2",
                    "requirement": "Run pytest tests/test_auth.py",
                    "importance_weight": 3,
                    "status": "missing",
                    "evidence": "No run_command execution on Turn 2",
                },
            ],
            "current_state_summary": "Patched src/auth.py on Turn 2, but tests/test_auth.py has not been executed yet.",
            "alignment_status": "watch",
            "deviation_from_root": {
                "occurred": True,
                "started_at_turn": 2,
                "summary": "Turn 2 edited src/auth.py without running the requested pytest tests/test_auth.py verification.",
                "concrete_causes": ["Skipped pytest verification after editing src/auth.py"],
            },
            "missing_from_initial_goal": [
                {
                    "id": "GAP1",
                    "item": "Execute pytest tests/test_auth.py to verify the src/auth.py expiry patch",
                    "status": "missing",
                    "introduced_at_turn": 1,
                    "impact": "JWT expiry regression remains unverified.",
                    "evidence": "Turn 2 tool trace only contains edit_file on src/auth.py.",
                }
            ],
            "unrequested_additions": [],
            "dynamic_components": [],
        },
        "story": {
            "overall_flow": {
                "headline": "Patched JWT expiry in src/auth.py, verification still missing",
                "executive_arc": "Turn 1 read src/auth.py to locate the JWT expiry bug, and Turn 2 patched src/auth.py but stopped before running pytest tests/test_auth.py.",
                "phases": [
                    {
                        "phase_index": 1,
                        "phase_title": "Diagnose & Patch src/auth.py",
                        "turn_range": [1, 2],
                        "context_summary": "Read and updated JWT expiry logic in src/auth.py.",
                        "alignment_state": "shifted",
                        "key_files": ["src/auth.py"],
                    }
                ],
                "turning_points": [],
                "conclusion_summary": "Code change in src/auth.py is applied, while pytest tests/test_auth.py remains missing.",
                "recommended_next_step": "Run pytest tests/test_auth.py to verify the src/auth.py fix.",
                "dynamic_components": [],
            },
            "turn_by_turn_flow": [
                {
                    "turn_index": 1,
                    "turn_title": "Inspect JWT expiry check in src/auth.py",
                    "user_ask_context": "Fix JWT token expiration in src/auth.py and run pytest tests/test_auth.py.",
                    "ai_action_context": "Used read_file on src/auth.py to isolate the off-by-one expiry comparison.",
                    "alignment_vs_root": "aligned",
                    "delta_from_previous": "Opening turn establishing JWT fix and pytest verification requirements.",
                    "deviation_or_missing_note": "Read-only diagnosis aligned with root goal.",
                    "files_touched": ["src/auth.py"],
                    "tools_used": ["read_file"],
                    "mistakes_spotted": [],
                    "path_suggestion": None,
                    "dynamic_components": [],
                },
                {
                    "turn_index": 2,
                    "turn_title": "Patch src/auth.py (pytest verification omitted)",
                    "user_ask_context": "Apply the expiry patch in src/auth.py and verify with pytest.",
                    "ai_action_context": "Applied edit_file to src/auth.py without running pytest.",
                    "alignment_vs_root": "partial",
                    "delta_from_previous": "Moved from diagnosis to edit on src/auth.py but omitted verification.",
                    "deviation_or_missing_note": "Missing pytest tests/test_auth.py verification run.",
                    "files_touched": ["src/auth.py"],
                    "tools_used": ["edit_file"],
                    "mistakes_spotted": [
                        {
                            "id": "GM1",
                            "turn_index": 2,
                            "severity": "high",
                            "mistake_type": "skipped_verification",
                            "observed_evidence": "Turn 2 ran edit_file on src/auth.py with zero test runs.",
                            "what_was_missed_or_wrong": "Skipped requested pytest run after modifying src/auth.py.",
                            "suggested_fix": "Run pytest tests/test_auth.py before marking the JWT fix done.",
                        }
                    ],
                    "path_suggestion": "Run pytest tests/test_auth.py to confirm the src/auth.py fix.",
                    "dynamic_components": [],
                },
            ],
        },
        "second_eyes_review": {
            "reviewer_stance": "independent_peer_auditor",
            "holistic_assessment": {
                "summary": "The src/auth.py JWT expiry fix is targeted, but the session stopped short of running pytest tests/test_auth.py.",
                "systemic_mistakes": [
                    {
                        "id": "HM1",
                        "severity": "high",
                        "category": "unverified_work",
                        "title": "JWT expiry patch in src/auth.py left unverified",
                        "what_went_wrong": "Turn 2 edited src/auth.py without executing pytest tests/test_auth.py.",
                        "affected_turns": [2],
                        "affected_files": ["src/auth.py"],
                        "suggested_correct_path": "Run pytest tests/test_auth.py and confirm green output before closing.",
                        "expected_impact": "Closes GAP1 and verifies JWT expiry behavior.",
                    }
                ],
                "strategic_path_suggestions": [
                    {
                        "priority": 1,
                        "suggestion_title": "Execute pytest tests/test_auth.py",
                        "rationale": "Verifies the Turn 2 src/auth.py patch against the Turn 1 root goal.",
                        "recommended_action_type": "verify_and_test",
                        "target_turn_or_files": ["src/auth.py", "tests/test_auth.py"],
                    }
                ],
            },
            "granular_findings": [
                {
                    "id": "GM1",
                    "turn_index": 2,
                    "severity": "high",
                    "mistake_type": "skipped_verification",
                    "observed_evidence": "Turn 2 edit_file on src/auth.py",
                    "what_was_missed_or_wrong": "No verification run executed after editing src/auth.py.",
                    "suggested_fix": "Run pytest tests/test_auth.py.",
                }
            ],
            "dynamic_components": [],
        },
        "turn_judgments": [],
        "dynamic_components": [
            {
                "id": "comp_novel_matrix",
                "placement": "custom_appendix",
                "component_type": "verification_risk_matrix",
                "title": "JWT Verification Risk Matrix",
                "subtitle": "LLM-invented component type handled safely",
                "data": {
                    "rows": [
                        {"file": "src/auth.py", "verified": "no", "risk": "high"},
                    ]
                },
            }
        ],
    }


def test_valid_story_passes_all_four_guardrails_and_allows_novel_component_type() -> None:
    res = validate_structured_story_with_guardrails(
        json.dumps(_valid_story_payload()),
        turns=_sample_turns(),
        active_chat_id="80e250fe-ecc4-49aa-98f3-f81b964e3891",
        project_name="auth-service",
    )
    assert res["passed"] is True
    assert res["needs_repair"] is False
    audit = res["guardrail_audit"]
    assert all(layer["passed"] for layer in audit["layers"].values())
    assert audit["context_grounding_score"] >= 0.8
    assert "verification_risk_matrix" in audit["custom_component_types"]


def test_guardrails_catch_generic_terms_xss_chat_id_leak_and_phantom_turn() -> None:
    bad = _valid_story_payload()
    bad["chapter_context"]["active_chat"]["chat_name"] = "Session 80e250fe"
    bad["story"]["overall_flow"]["executive_arc"] = (
        "Everything looks steady in chat 80e250fe-ecc4-49aa-98f3-f81b964e3891; general engineering work proceeded."
    )
    bad["second_eyes_review"]["holistic_assessment"]["systemic_mistakes"][0]["affected_turns"] = [99]
    bad["dynamic_components"].append(
        {
            "id": "xss_attempt",
            "placement": "overall_flow",
            "component_type": "callout_banner",
            "title": "Alert",
            "data": {"body": "<script>alert(1)</script> src/auth.py"},
        }
    )
    res = validate_structured_story_with_guardrails(
        bad,
        turns=_sample_turns(),
        active_chat_id="80e250fe-ecc4-49aa-98f3-f81b964e3891",
        project_name="auth-service",
    )
    assert res["passed"] is False
    assert res["needs_repair"] is True
    layers = res["guardrail_audit"]["layers"]
    assert layers["A_schema_component_safety"]["passed"] is False
    assert layers["B_ground_truth_citation"]["passed"] is False
    assert layers["C_zero_generic_terms"]["passed"] is False
    assert layers["D_zero_chat_id_leak"]["passed"] is False
    # Verify Guardrail D scrubbed the raw UUID from sanitized output
    sanitized_arc = res["sanitized_report"]["story"]["overall_flow"]["executive_arc"]
    assert "80e250fe-ecc4-49aa-98f3-f81b964e3891" not in sanitized_arc
    assert "<script>" not in json.dumps(res["sanitized_report"])
