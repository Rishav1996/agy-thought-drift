# Thought Drift Flow-Directed Subagent & Guardrail Rule

- **Single Flow-Directed Subagent (`drift-judge`):** Never spawn random, parallel, or duplicate drift subagents. Whenever a `[Thought Drift Flow]` notice appears or before opening `/inspect-drift` / `view_drift_dashboard`, follow ONE linear pipeline:
  1. Call `get_analysis_flow_packet(workspace_path=...)`. If `status == "cached"`, **stop** (do not invoke any subagent).
  2. If `status == "analysis_required"`, invoke `drift-judge` once in Mode B (`invoke_subagent(TypeName="drift-judge", Role="Second-Eyes Drift Analyst", ...)`) to produce the guardrailed `StructuredStoryReport` JSON (Chat Name + Goal Summary, Root Goal vs. Deviation & Missing Gap, Overall + Turn-by-Turn Flow, Holistic & Granular Mistakes + Path Suggestions, 34D/16D/14D Scores, and Flexible Dynamic Components) and submit via `submit_structured_analysis`.
- **On-Demand Only for `drift-explainer`:** Never invoke `drift-explainer` automatically from hooks, rules, or dashboard opens — only invoke it when the user explicitly asks for a chat Q&A walkthrough or math deep-dive.
- **Two-Stage Pre-Execution Guardrail (Max 2 Checks per Request):**
  - **Check 1 — Prompt Guardrail (Before Plan Creation/Execution):** When a follow-up user request pivots from prior prompts or the initial goal, run `drift-judge` in Mode A Check 1 (`check_prompt_guardrail`). If `concern_raised` is `true`, pause and confirm with the user.
  - **Check 2 — Thought/Plan Guardrail (Before Full Plan Execution):** After drafting a plan and before executing it, run `drift-judge` in Mode A Check 2 (`check_thought_guardrail`). If `concern_raised` is `true`, pause and confirm.
  - **Hard 2-Check Cap:** Never run a 3rd guardrail check for the same request (`checks_remaining == 0`).
- **Zero Chat IDs & Silent Background Execution:** Always reference chats by their human `chat_name` (never raw `chat_id`), and keep background tracking silent unless a guardrail concern, missed root requirement, or off-track turn is flagged, or the user explicitly asks about drift.
