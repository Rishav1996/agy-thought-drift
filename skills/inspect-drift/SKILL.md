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
   - Opens the `ui://drift-viewer` MCP App side panel with a **Tri-Drift Health Strip** and **3-Lens Switcher** (**Planner Thought 34D**, **User Prompt 16D**, **Prompt vs Task 14D + LLM**) across all 4 progressive-disclosure levels.
2. **`check_project_drift(project_id="", chat_id="", workspace_path="", turn_index=None, drift_kind="all")`**
   - Flushes pending hook telemetry (including `PreInvocation` prompt ingests) and returns plain-English verdicts + structured telemetry across all 3 drift engines.
3. **`get_unjudged_turns(project_id="", chat_id="", workspace_path="", turn_index=None, limit=8)`**
   - Flushes pending hook events and returns unjudged turns with their exact frozen Tri-Modal Judge prompt and objective Ground-Truth facts for `drift-judge`.
4. **`submit_turn_judgment(judgment_json, project_id="", chat_id="", workspace_path="", turn_index=None)`**
   - Validates `drift-judge` JSON (`transparency.judge_plan`, `transparency.judge_thought`, `thought_eval`, `prompt_eval`, `task_alignment_eval`), cross-verifies against deterministic Ground Truth, clamps hard-fact hallucinations, recomputes all Tri-Modal math, and re-anchors SHA-256 Merkle hashes.
5. **`evaluate_turn_with_llm(project_id="", chat_id="", workspace_path="", turn_index=None, llm_result_json="")`**
   - Runs or records the Tier-2 LLM-as-Evaluator atomic requirement checklist & 0–4 rubric (with Ground-Truth cross-verification) and fuses it with Tier-1 statistical drift via Beta-posterior inverse-variance weighting.
4. **`apply_drift_recovery(project_id="", chat_id="", mode="recover_to_initial", pivot_turn=None, scope="project", new_goal_note="", workspace_path="")`**
   - Resolves flagged drift via `"recover_to_initial"`, `"adopt_new_baseline"`, or `"eradicate_old_knowledge"`.
5. **`get_pretask_briefing(project_id="", workspace_path="")`**
   - Surfaces recurring watch signals and behavioral guardrails from prior chats.
6. **`mark_turn_feedback(project_id, chat_id, turn_index, label, note="")`**
   - Nautilus Compass signal feedback (`tp` = yes it drifted, `fp` = no this was fine).
7. **`analyze_session_changepoints(project_id="", chat_id="", model="rbf", penalty=None, workspace_path="", drift_kind="thought")`**
   - Runs offline PELT multivariate segmentation over the `thought` (`34D`), `prompt` (`16D`), or `prompt_vs_task` (`14D`) trajectory matrix $Z_{1:T}$.
8. **`log_thought_turn(project_id, chat_id, thought_text, task_prompt="", tool_events=None, turn_index=None, anchor_backend=None, deliverable_text="")`**
   - Explicitly logs and scores a single turn across all 3 drift streams with online BOCPD and SHA-256 Merkle hash-chaining.

## Progressive Funnel Workflow

1. **Default `/inspect-drift` Response (Level 1 — Zero Jargon + Subagent Verified):**
   - Call `check_project_drift(workspace_path=<active_workspace>)`. If `unjudged_turn_indices` is non-empty, invoke **`drift-judge`** (`invoke_subagent(TypeName="drift-judge", Role="Drift Tracker & Judge", ...)`) so every turn's underlying numbers are extracted transparently in JSON and cross-verified with Ground Truth before opening `view_drift_dashboard(workspace_path=<active_workspace>)`.
   - Reply calmly with the **Thought Story + Verdict** (no `D_proj`, `S_ling`, `σ`, `χ²`, `BOCPD`, `CKA`, or raw percentages unless asked):
     - **Status:** **On Track**, **Needs a Check**, or **Off Track** + 1 plain-English sentence.
     - **Initial Thought → What It Concluded → Why:** Summarize `thought_journey.task_start` (where it started), `thought_journey.conclusion` (what it concluded + tool outcomes), and `thought_journey.why_shifted.summary` (why).
     - **If off-track:** Present the 2 simple choices (**Bring AI back to original goal** vs. **My goal changed — keep new direction**).
     - **Funnel Offer:** Invite the user to explore the graphs in the side panel or click **"Explain why step-by-step →"** to go deeper.
2. **When User Asks for Step-by-Step Plain-English or Math Deep-Dive:**
   - Immediately invoke the read-only **`drift-explainer`** subagent (`invoke_subagent(TypeName="drift-explainer", Role="Thought Drift Guide", ...)`), specifying Plain-English mode or Math Deep-Dive mode.
