---
name: inspect-drift
description: >-
  Inspect conversation drift using the flow-directed "Second Set of Eyes" structured analysis pipeline:
  Chat Names & Goal Summaries, Root Goal vs. Deviation & Missing Gap, Overall & Turn-by-Turn Story Flow,
  Holistic & Granular Mistake Suggestions, and Tri-Modal 34D/16D/14D verification in the Thought Drift dashboard.
  Use when the user runs /inspect-drift or asks to check thought drift, find mistakes, recover from drift, or open the dashboard.
---

# Thought Drift Inspector (`/inspect-drift`)

Flow-directed, context-grounded drift audit and "Second Set of Eyes" review. Runs locally with zero generic filler and zero raw chat IDs.

## MCP Tools (`agy-thought-drift`)

- `get_analysis_flow_packet(project_id, chat_id, workspace_path, force_refresh)`: Stage 1–2 idempotent gate (returns `cached` or `analysis_required` packet).
- `submit_structured_analysis(analysis_json, project_id, chat_id, workspace_path, analysis_fingerprint, attempt)`: Stage 4–5 4-layer guardrail validation + ground-truth cross-verification + persistence.
- `view_drift_dashboard(project_id, chat_id, workspace_path, selected_turn_index)`: Open the schema-driven side panel.
- `set_root_goal(project_root_goal, chat_name, chat_goal_summary, chat_initial_goal, project_id, chat_id, workspace_path)`: Pin or update project root goal and chat name.
- `check_project_drift(project_id, chat_id, workspace_path, turn_index, drift_kind)`: Structured snapshot across all 3 drift lenses.
- `apply_drift_recovery(project_id, chat_id, mode, pivot_turn, scope, new_goal_note, workspace_path)`: `recover_to_initial`, `adopt_new_baseline`, or `eradicate_old_knowledge`.
- `get_pretask_briefing(project_id, workspace_path)`: Watch signals from earlier chats.
- `mark_turn_feedback(project_id, chat_id, turn_index, label, note)`: `tp` = it drifted, `fp` = it was fine.
- `analyze_session_changepoints(project_id, chat_id, model, penalty, workspace_path, drift_kind)`: Turning points (`ruptures.Pelt`).
- `check_plugin_setup()` / `configure_llm_reviewer(...)`: Setup checks and optional external reviewer config.

## Linear 3-Step Workflow (No Random Subagent Calls)

1. **Gate:** Call `get_analysis_flow_packet(workspace_path=<active_workspace>)`.
   - If `status == "analysis_required"`, invoke `drift-judge` **once** in Mode B (`invoke_subagent(TypeName="drift-judge", Role="Second-Eyes Drift Analyst", ...)`) to produce and submit the verified `StructuredStoryReport` JSON.
   - If `status == "cached"`, skip subagent invocation completely.
2. **Render:** Call `view_drift_dashboard(workspace_path=<active_workspace>)`.
3. **Report in Context (Zero Chat IDs, Zero Generic Terms):**
   - **Chat Context:** Reference the chat by `chat_name` and summarize `chapter_context.active_chat.goal_summary`.
   - **Root Goal vs. Deviation & Missing Gap:** State the initial goal, concrete deviation (if any), and exact `missing_from_initial_goal` items.
   - **Overall Flow & Second-Eyes Suggestions:** Give the macro arc and highlight any holistic/granular mistakes spotted + concrete `strategic_path_suggestions`.
   - Point the user to the side panel for Turn-by-Turn Flow, Dynamic Components, Causes, Inspect, and Proof.
4. Only invoke `drift-explainer` if the user **explicitly** asks for a conversational Q&A walkthrough or math deep-dive in chat.
