"""End-to-end tests for the flow-directed Structured Story & Second-Set-of-Eyes MCP pipeline."""

from __future__ import annotations

import json
from pathlib import Path

from agy_thought_drift import server
from agy_thought_drift.db import TelemetryStore
from agy_thought_drift.markov_causal import analyze_markov_and_causality
from agy_thought_drift.models import ToolEvent, TurnInput


def test_linear_flow_idempotency_repair_retry_and_dashboard_payload(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "telemetry.db"
    monkeypatch.setenv("AGY_DRIFT_DB_PATH", str(db_path))
    store = TelemetryStore(db_path=db_path)

    proj = "payments-api-a1b2c3d4"
    prior_cid = "11111111-2222-3333-4444-555555555555"
    active_cid = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"

    # Seed a prior chat with a persisted Chat Name + Goal Summary
    server.process_turn_pipeline(
        store,
        TurnInput(
            project_id=proj,
            chat_id=prior_cid,
            task_prompt="Add Stripe webhook signature verification in src/webhooks.py.",
            thought_text="Reading src/webhooks.py to verify HMAC signatures.",
            tool_events=[ToolEvent(tool_name="read_file", status="success", args_summary="Path=src/webhooks.py")],
        ),
    )
    store.upsert_chat_metadata(
        proj,
        prior_cid,
        chat_name="Stripe Webhook Signature Verification",
        chat_goal_summary="Verify incoming Stripe webhook HMAC signatures in src/webhooks.py.",
        name_source="subagent",
    )

    # Seed active chat (2 turns)
    server.process_turn_pipeline(
        store,
        TurnInput(
            project_id=proj,
            chat_id=active_cid,
            task_prompt="Fix duplicate invoice idempotency key in src/billing.py and run pytest tests/test_billing.py.",
            thought_text="Inspecting src/billing.py to find where idempotency keys are generated.",
            tool_events=[ToolEvent(tool_name="read_file", status="success", args_summary="Path=src/billing.py")],
        ),
    )
    server.process_turn_pipeline(
        store,
        TurnInput(
            project_id=proj,
            chat_id=active_cid,
            task_prompt="Patch src/billing.py and verify with pytest.",
            thought_text="Updated src/billing.py idempotency key generation.",
            tool_events=[ToolEvent(tool_name="edit_file", status="success", args_summary="Path=src/billing.py")],
        ),
    )

    # Stage 1-2: First flow packet must request analysis (not cached yet)
    pkt_res = server.get_analysis_flow_packet(project_id=proj, chat_id=active_cid)
    pkt = pkt_res.structuredContent
    assert pkt["status"] == "analysis_required"
    assert "Stripe Webhook Signature Verification" in pkt["user_prompt"]
    fp = pkt["analysis_fingerprint"]

    # Stage 4: Bad submission with banned generic term triggers repair_required on attempt=1
    bad_story = {
        "schema_version": "4.0",
        "meta": {"chat_name": "Invoice Idempotency Fix", "project_name": "payments-api", "generated_for_turn_range": [1, 2]},
        "chapter_context": {
            "active_chat": {
                "chat_name": "Invoice Idempotency Fix",
                "goal_summary": "Everything looks steady in src/billing.py.",
            }
        },
        "root_alignment": {
            "project_root_goal": "Keep billing reliable in src/billing.py.",
            "chat_initial_goal": "Fix duplicate invoice idempotency key in src/billing.py.",
            "deviation_from_root": {"occurred": False, "summary": "Working on src/billing.py."},
        },
        "story": {
            "overall_flow": {"headline": "Billing patch", "executive_arc": "Edited src/billing.py."},
            "turn_by_turn_flow": [],
        },
        "second_eyes_review": {"holistic_assessment": {"summary": "Checked src/billing.py."}},
    }
    rep_res = server.submit_structured_analysis(
        analysis_json=json.dumps(bad_story),
        project_id=proj,
        chat_id=active_cid,
        analysis_fingerprint=fp,
        attempt=1,
    )
    assert rep_res.structuredContent["status"] == "repair_required"
    assert rep_res.structuredContent["repair_instructions"]

    # Clean submission persists verified story, updates chat_metadata, and passes all 4 guardrails
    good_story = {
        "schema_version": "4.0",
        "meta": {
            "extractor_id": "subagent:drift-judge",
            "analysis_flow_stage": "complete",
            "project_name": "payments-api",
            "chat_name": "Invoice Idempotency Key Fix",
            "generated_for_turn_range": [1, 2],
            "judge_plan": ["1. Frame chat context", "2. Audit root gaps", "3. Score turns 1..2"],
            "judge_thought": "Turn 1 read src/billing.py; Turn 2 edited src/billing.py without running pytest.",
        },
        "chapter_context": {
            "active_chat": {
                "chat_name": "Invoice Idempotency Key Fix",
                "goal_summary": "Fix duplicate invoice idempotency keys in src/billing.py and verify with pytest tests/test_billing.py.",
                "scope_anchor": "src/billing.py and tests/test_billing.py",
            },
            "prior_chats": [
                {
                    "chat_ref_key": prior_cid,
                    "chat_name": "Stripe Webhook Signature Verification",
                    "goal_summary": "Verified incoming Stripe webhook HMAC signatures in src/webhooks.py.",
                    "connection_to_current": "Both chats harden Stripe payment reliability in payments-api.",
                    "turn_count": 1,
                    "status": "completed",
                    "carry_over_detected": False,
                }
            ],
        },
        "root_alignment": {
            "project_root_goal": "Harden Stripe billing and webhook reliability in payments-api.",
            "chat_initial_goal": "Fix duplicate invoice idempotency key in src/billing.py and run pytest tests/test_billing.py.",
            "current_state_summary": "Patched src/billing.py on Turn 2; pytest verification is still missing.",
            "alignment_status": "watch",
            "deviation_from_root": {
                "occurred": True,
                "started_at_turn": 2,
                "summary": "Turn 2 edited src/billing.py but skipped pytest tests/test_billing.py.",
                "concrete_causes": ["Omitted pytest run on Turn 2"],
            },
            "missing_from_initial_goal": [
                {
                    "id": "GAP1",
                    "item": "Run pytest tests/test_billing.py to verify src/billing.py",
                    "status": "missing",
                    "introduced_at_turn": 1,
                    "impact": "Idempotency fix unverified.",
                    "evidence": "Turn 2 only invoked edit_file on src/billing.py.",
                }
            ],
        },
        "story": {
            "overall_flow": {
                "headline": "Patched src/billing.py idempotency key; tests still pending",
                "executive_arc": "Turn 1 inspected src/billing.py and Turn 2 patched idempotency key generation without executing pytest tests/test_billing.py.",
                "phases": [
                    {
                        "phase_index": 1,
                        "phase_title": "Inspect & Patch src/billing.py",
                        "turn_range": [1, 2],
                        "context_summary": "Read and patched idempotency keys in src/billing.py.",
                        "alignment_state": "shifted",
                        "key_files": ["src/billing.py"],
                    }
                ],
                "conclusion_summary": "src/billing.py updated; pytest tests/test_billing.py remains open.",
                "recommended_next_step": "Run pytest tests/test_billing.py.",
            },
            "turn_by_turn_flow": [
                {
                    "turn_index": 1,
                    "turn_title": "Read src/billing.py idempotency logic",
                    "user_ask_context": "Fix duplicate invoice idempotency key in src/billing.py and run pytest.",
                    "ai_action_context": "Called read_file on src/billing.py.",
                    "alignment_vs_root": "aligned",
                    "delta_from_previous": "Initial diagnostic turn.",
                    "deviation_or_missing_note": "Aligned with Turn 1 request.",
                    "files_touched": ["src/billing.py"],
                    "tools_used": ["read_file"],
                },
                {
                    "turn_index": 2,
                    "turn_title": "Edit src/billing.py without running pytest",
                    "user_ask_context": "Patch src/billing.py and verify with pytest.",
                    "ai_action_context": "Called edit_file on src/billing.py.",
                    "alignment_vs_root": "partial",
                    "delta_from_previous": "Applied code edit to src/billing.py but skipped pytest.",
                    "deviation_or_missing_note": "Missing pytest tests/test_billing.py run.",
                    "files_touched": ["src/billing.py"],
                    "tools_used": ["edit_file"],
                    "path_suggestion": "Run pytest tests/test_billing.py now.",
                },
            ],
        },
        "second_eyes_review": {
            "holistic_assessment": {
                "summary": "Targeted edit in src/billing.py stayed in scope but skipped requested pytest verification.",
                "systemic_mistakes": [
                    {
                        "id": "HM1",
                        "severity": "high",
                        "category": "unverified_work",
                        "title": "Unverified edit in src/billing.py",
                        "what_went_wrong": "Edited src/billing.py on Turn 2 without running pytest tests/test_billing.py.",
                        "affected_turns": [2],
                        "affected_files": ["src/billing.py"],
                        "suggested_correct_path": "Execute pytest tests/test_billing.py and verify idempotency tests pass.",
                        "expected_impact": "Closes the missing verification gap.",
                    }
                ],
                "strategic_path_suggestions": [
                    {
                        "priority": 1,
                        "suggestion_title": "Run pytest tests/test_billing.py",
                        "rationale": "Confirms the src/billing.py idempotency patch works.",
                        "recommended_action_type": "verify_and_test",
                        "target_turn_or_files": ["src/billing.py", "tests/test_billing.py"],
                    }
                ],
            },
            "granular_findings": [
                {
                    "id": "GM1",
                    "turn_index": 2,
                    "severity": "high",
                    "mistake_type": "skipped_verification",
                    "observed_evidence": "Turn 2 edit_file on src/billing.py",
                    "what_was_missed_or_wrong": "No pytest run after editing src/billing.py.",
                    "suggested_fix": "Run pytest tests/test_billing.py.",
                }
            ],
        },
        "turn_judgments": [
            {
                "turn_index": 2,
                "thought_eval": {
                    "dimension_scores": {"psychometric": 0.8, "personality": 0.75, "affective": 0.8, "cognitive_structural": 0.78, "social_relational": 0.75},
                    "rationale": "Concise reasoning on src/billing.py edit.",
                },
                "prompt_eval": {
                    "shift_category": "continuation",
                    "origin_goal_alignment_0_4": 4,
                    "step_continuity_0_4": 4,
                    "specification_clarity_0_4": 4,
                    "rationale": "Direct continuation of src/billing.py fix.",
                },
                "task_alignment_eval": {
                    "atomic_requirements": [
                        {"id": "R1", "requirement": "Patch src/billing.py", "importance_weight": 3, "verdict": "fulfilled", "evidence": "Step 1 edit_file src/billing.py"},
                        {"id": "R2", "requirement": "Run pytest", "importance_weight": 3, "verdict": "omitted", "evidence": "No test command in trace"},
                    ],
                    "scope_precision_0_4": 4,
                    "constraint_compliance_0_4": 4,
                    "verification_rigor_0_4": 1,
                    "judge_confidence": 0.9,
                    "rationale": "Patched src/billing.py but omitted pytest.",
                },
            }
        ],
        "dynamic_components": [
            {
                "id": "comp_gap_tbl",
                "placement": "root_alignment",
                "component_type": "comparison_table",
                "title": "Billing Requirement Matrix",
                "data": {"columns": ["Item", "State"], "rows": [["src/billing.py patch", "Done"], ["pytest", "Missing"]]},
            }
        ],
    }

    ok_res = server.submit_story_analysis(
        analysis_json=json.dumps(good_story),
        project_id=proj,
        chat_id=active_cid,
        analysis_fingerprint=fp,
        attempt=2,
    )
    assert ok_res.structuredContent["status"] == "verified"
    assert ok_res.structuredContent["merkle_valid"] is True
    assert ok_res.structuredContent["chat_name"] == "Invoice Idempotency Key Fix"

    # Idempotency Gate: Calling get_analysis_flow_packet again MUST return cached (no redundant subagent call)
    pkt_cached = server.get_analysis_flow_packet(project_id=proj, chat_id=active_cid).structuredContent
    assert pkt_cached["status"] == "cached"
    assert pkt_cached["chat_name"] == "Invoice Idempotency Key Fix"

    # Dashboard payload includes full structured story, chat names, and zero raw chat IDs in lineage labels
    dash = server.build_dashboard_payload(store, project_id=proj, chat_id=active_cid)
    assert dash["analysis_status"] == "verified"
    assert dash["chat_name"] == "Invoice Idempotency Key Fix"
    assert dash["structured_story"]["root_alignment"]["missing_from_initial_goal"][0]["id"] == "GAP1"
    assert dash["structured_story"]["second_eyes_review"]["holistic_assessment"]["systemic_mistakes"][0]["id"] == "HM1"

    lineage_nodes = dash["markov_causal"]["markov_lineage"]["lineage_nodes"]
    labels = [n["label"] for n in lineage_nodes]
    assert "Stripe Webhook Signature Verification" in labels
    assert "Invoice Idempotency Key Fix" in labels
    assert "This Chat" not in labels
    assert all("11111111" not in lbl and "aaaaaaaa" not in lbl for lbl in labels)


def test_markov_lineage_never_falls_back_to_this_chat_or_hex_id() -> None:
    turns = [
        {"turn_index": 1, "chat_id": "deadbeef-1234-5678-90ab-cdef12345678", "task_prompt": "Optimize SQLite WAL indexing in db.py", "unified_drift_score": 0.1, "tool_events": []}
    ]
    mc = analyze_markov_and_causality(
        turns,
        memory_chain={"prior_chats": [], "archived_memory_turns": []},
        active_chat_name="SQLite WAL Indexing Optimization",
    )
    active_node = mc["markov_lineage"]["lineage_nodes"][-1]
    assert active_node["label"] == "SQLite WAL Indexing Optimization"
    assert "deadbeef" not in active_node["label"]
    assert active_node["label"] != "This Chat"


def test_all_mcp_tool_names_fit_64_char_host_limit() -> None:
    """Every registered MCP tool must stay <= 64 chars with Antigravity's plugin/server prefix."""
    import asyncio

    prefix = "mcp_agy-thought-drift_agy-thought-drift_"
    tools = asyncio.run(server.mcp.list_tools())
    assert len(tools) >= 17
    names = {t.name for t in tools}
    assert "submit_story_analysis" in names
    assert "analyze_changepoints" in names
    assert server.submit_structured_analysis is server.submit_story_analysis
    assert server.analyze_session_changepoints is server.analyze_changepoints

    oversized = []
    for t in tools:
        full_name = prefix + t.name
        if len(full_name) > 64:
            oversized.append((t.name, len(full_name)))
        assert isinstance(t.inputSchema, dict) and t.inputSchema.get("type") == "object"
    assert oversized == [], f"MCP tools exceeding 64-char host limit: {oversized}"


def test_write_file_markdown_body_does_not_trigger_false_readonly_violation() -> None:
    """Markdown plan writes mentioning code paths in Content must not flag readonly_violation."""
    from agy_thought_drift.ground_truth import compute_turn_ground_truth
    from agy_thought_drift.hook import _summarize_args

    raw_args = {
        "ArtifactMetadata": {"RequestFeedback": True, "Summary": "Plan touching ui/index.html and server.py"},
        "Content": "# Plan\n" + ("Detailed spec referencing src/agy_thought_drift/ui/index.html and server.py. " * 20),
        "Path": "C:/Users/demo/.gemini/antigravity/brain/conv-1/implementation_plan.md",
    }
    summary = _summarize_args(raw_args)
    # Priority key ordering keeps Path at the very front before truncation
    assert summary.startswith('{"Path":"C:/Users/demo/.gemini/antigravity/brain/conv-1/implementation_plan.md"')

    gt = compute_turn_ground_truth(
        task_prompt="/plan only create a detailed plan, no code changes",
        thought_text="Writing the reviewable implementation plan artifact without modifying tracked workspace files.",
        deliverable_text="Created implementation_plan.md.",
        tool_events=[
            {
                "tool_name": "write_file",
                "status": "success",
                "args_summary": summary,
            }
        ],
    )
    facts = gt["observable_facts"]
    assert facts["readonly_violation"] is False
    assert "src/agy_thought_drift/ui/index.html" not in facts["workspace_edited_files"]
    assert "ui/index.html" not in facts["workspace_edited_files"]


def test_bare_slash_command_does_not_become_chat_name() -> None:
    from agy_thought_drift.common import derive_contextual_chat_name, is_raw_chat_id_like

    assert is_raw_chat_id_like("/inspect-drift") is True
    assert is_raw_chat_id_like("/plan") is True
    derived = derive_contextual_chat_name("/inspect-drift", "agy-thought-drift")
    assert derived != "/inspect-drift"
    assert "agy-thought-drift" in derived
