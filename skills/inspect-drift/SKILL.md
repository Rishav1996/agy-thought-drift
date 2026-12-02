---
name: inspect-drift
description: >-
  Quantify within-chat and cross-chat semantic/behavioral thought drift (34D linguistic + structural action vectors,
  Ledoit-Wolf covariance, Noisy-OR discordance, Linear CKA) and detect exact regime change points (online BOCPD & offline PELT).
  Use when the user runs /inspect-drift or asks to check thought drift, analyze session change points, inspect pre-task guardrails,
  recover from drift, or open the Thought Drift dashboard.
---

# Thought Drift Inspector (`/inspect-drift`)

Calm, progressive-disclosure Thought Drift detector and guided recovery assistant for Google Antigravity (zero external LLM API calls).

## Available MCP Tools (`agy-thought-drift`)

1. **`view_drift_dashboard(project_id="", chat_id="", workspace_path="", selected_turn_index=None)`**
   - Opens the `ui://drift-viewer` MCP App side panel at **Level 1 (Calm Overview)**, with clickable drill-down into **Level 2 (Why — Plain English)**, **Level 3 (Timeline & 34 Signals)**, and **Level 4 (Math Deep-Dive)**.
2. **`check_project_drift(project_id="", chat_id="", workspace_path="")`**
   - Flushes pending hook telemetry and returns both a plain-English verdict and full `structuredContent` telemetry.
3. **`apply_drift_recovery(project_id="", chat_id="", mode="recover_to_initial", pivot_turn=None, scope="project", new_goal_note="", workspace_path="")`**
   - Resolves flagged drift via:
     - `"recover_to_initial"`: Bring the AI back to the original goal (reject drifted steps and generate a clean rewind prompt).
     - `"adopt_new_baseline"`: Keep the new direction and archive old baseline turns.
     - `"eradicate_old_knowledge"`: Keep the new direction and erase old turns/baselines/alerts completely (fresh `GENESIS` Merkle chain).
4. **`get_pretask_briefing(project_id="", workspace_path="")`**
   - Surfaces recurring watch signals and behavioral guardrails from prior chats.
5. **`mark_turn_feedback(project_id, chat_id, turn_index, label, note="")`**
   - Nautilus Compass signal feedback (`tp` = yes it drifted, `fp` = no this was fine).

## Progressive Funnel Workflow

1. **Default `/inspect-drift` Response (Level 1 — Zero Jargon):**
   - Call `check_project_drift(workspace_path=<active_workspace>)` and `view_drift_dashboard(workspace_path=<active_workspace>)`.
   - Reply calmly with the **Thought Story + Verdict** (no `D_proj`, `S_ling`, `σ`, `χ²`, `BOCPD`, `CKA`, or raw percentages unless asked):
     - **Status:** **On Track**, **Needs a Check**, or **Off Track** + 1 plain-English sentence.
     - **Initial Thought → What It Concluded → Why:** Summarize `thought_journey.task_start` (where it started), `thought_journey.conclusion` (what it concluded + tool outcomes), and `thought_journey.why_shifted.summary` (why).
     - **If off-track:** Present the 2 simple choices (**Bring AI back to original goal** vs. **My goal changed — keep new direction**).
     - **Funnel Offer:** Invite the user to explore the graphs in the side panel or click **"Explain why step-by-step →"** to go deeper.
2. **When User Asks for Step-by-Step Plain-English or Math Deep-Dive:**
   - Immediately invoke the read-only **`drift-explainer`** subagent (`invoke_subagent(TypeName="drift-explainer", Role="Thought Drift Guide", ...)`), specifying Plain-English mode or Math Deep-Dive mode.
