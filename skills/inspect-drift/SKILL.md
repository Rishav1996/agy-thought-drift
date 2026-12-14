---
name: inspect-drift
description: >-
  Check whether the AI agent is staying on your goal or drifting, across Planner Thought (34D), User Prompt (16D)
  and Prompt-vs-Task (14D), and find the exact turn where it changed. Use when the user runs /inspect-drift or asks
  to check thought drift, find change points, recover from drift, or open the Thought Drift dashboard.
---

# Thought Drift Inspector (`/inspect-drift`)

Plain-English drift check and guided recovery. Runs locally with no external API calls.

## MCP tools (`agy-thought-drift`)

- `view_drift_dashboard(project_id, chat_id, workspace_path, selected_turn_index)`: open the side panel.
- `check_project_drift(project_id, chat_id, workspace_path, turn_index, drift_kind)`: plain-English verdict and scores.
- `get_unjudged_turns(project_id, chat_id, workspace_path, turn_index, limit)`: turns waiting for `drift-judge`.
- `submit_turn_judgment(judgment_json, project_id, chat_id, workspace_path, turn_index)`: save the judge's JSON after it is cross-checked against the real tool trace.
- `evaluate_turn_with_llm(project_id, chat_id, workspace_path, turn_index, llm_result_json)`: optional second opinion from Ollama, Hugging Face or pasted JSON.
- `apply_drift_recovery(project_id, chat_id, mode, pivot_turn, scope, new_goal_note, workspace_path)`: `recover_to_initial`, `adopt_new_baseline` or `eradicate_old_knowledge`.
- `get_pretask_briefing(project_id, workspace_path)`: watch signals from earlier chats.
- `mark_turn_feedback(project_id, chat_id, turn_index, label, note)`: `tp` = it drifted, `fp` = it was fine.
- `analyze_session_changepoints(project_id, chat_id, model, penalty, workspace_path, drift_kind)`: find turning points (`ruptures.Pelt`).
- `log_thought_turn(...)`: manually log and score one turn.
- `check_plugin_setup()`: run installation & pre-flight checks.
- `configure_llm_reviewer(provider, ollama_model, ollama_url, hf_model)`: configure optional Ollama / Hugging Face reviewer.

## Workflow

1. Call `check_project_drift(workspace_path=<active_workspace>)`. If `unjudged_turn_indices` is not empty, invoke `drift-judge` first (`invoke_subagent(TypeName="drift-judge", Role="Drift Tracker & Judge", ...)`), then open `view_drift_dashboard(workspace_path=<active_workspace>)`.
2. Reply in plain English, without `D_proj`, `σ`, `χ²`, `PELT`, `CKA` or raw percentages unless asked:
   - **Status:** On Track, Needs a Check, or Off Track, in one sentence.
   - **Story:** where it started (`thought_journey.task_start`), what it concluded (`thought_journey.conclusion`), and why (`thought_journey.why_shifted.summary`).
   - **If off track:** offer **Bring AI back to original goal** or **My goal changed, keep new direction**.
   - Point the user to the side panel for graphs and details.
3. If the user asks for a step-by-step or math walkthrough, invoke the read-only `drift-explainer` subagent (`invoke_subagent(TypeName="drift-explainer", Role="Thought Drift Guide", ...)`) in Plain-English or Math Deep-Dive mode.
