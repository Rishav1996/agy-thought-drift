# Changelog

All notable changes to **agy-thought-drift (Thought Drift Inspector)** are documented in this file.

## [3.10.0] — 2026-12-14
### Added
- **Two-Stage Pre-Execution Prompt & Thought Guardrail (2-Check Cap):**
  - Added `guardrail_checks` SQLite table and `get_conversation_guardrail_context`, `get_guardrail_check_state`, and `record_guardrail_check` helpers in `db.py`.
  - Added `check_prompt_guardrail` (Check 1 of 2: compares incoming prompt vs. prior prompts and initial goal before plan creation/execution) and `check_thought_guardrail` (Check 2 of 2: compares drafted thought/plan vs. prior thoughts and initial goal before full plan execution, returning `checks_remaining: 0`) in `server.py`.
  - Added stdlib-only `[Thought Drift Guardrail]` `PreInvocation` hint in `hook.py` for follow-up prompts (`invocationNum == 0`).
  - Updated `agents/drift-judge.md` (Mode A: Two-Stage Pre-Execution Guardrail) and `rules/AGENTS.md` to enforce the Check 1 → Check 2 workflow with a hard 2-check cap per request.
  - Added `tests/test_guardrails.py` (`44 passed` across full suite).
- **Conversation- & Project-Context-Grounded Explanations & Zero-Jargon Dashboard UI:**
  - Added `extract_conversation_context` in `explainer.py` and wired it through `server.py` so `build_plain_summary`, `build_prompt_plain_summary`, and `build_alignment_plain_summary` cite real files touched, executed tools, and domain terms from the session instead of generic wording (*"anxious"*, *"hesitant"*).
  - Added `not_applicable` gating in `models.py`, `explainer.py`, `server.py`, and `ui/index.html` so 0-tool direct chat replies mark tool-action metrics inactive instead of attributing synthetic fallback edit/verify shifts, and `Normal` signals (`|z| < 1.25`) display calm in-range text instead of alarmist directional copy.
  - Updated `markov_causal.py` and `ui/index.html` so steady sessions show a clean `Session Health — On Track` status instead of a 3-node deviation chain, unobserved Markov workflow states render `—` instead of Dirichlet-prior percentages, and prior chat lineage nodes display readable prompt snippets.
  - Removed all hardcoded textbook `Quick Trace` toy examples (`auth.py`, `billing.py`, `app.py`, `config.json`) across all 3 lenses in `explainer.py`, `markov_causal.py`, and `ui/index.html`, replaced raw psychometric/internal labels (`clout_influence`, `extraversion`, `precision_blended`, `Merkle`, `Cross-Chat CKA`) with plain conversation-grounded labels, and added `drift_inspection` task classification in `task_context.py`.
  - Added `tests/test_context_explanations.py` and `tests/test_ui_grounding_and_zero_jargon.py`.
- **Flow-Directed "Second Set of Eyes" Structured Story Pipeline, 4-Layer Guardrails & Schema-Driven UI:**
  - Added `story_schema.py` (`StructuredStoryReport v4.0` predefined core contract + extensible `dynamic_components[]` with `ConfigDict(extra="allow")`) and `story_guardrails.py` (4-Layer Guardrail Engine: **A** Schema & XSS-safe dynamic UI, **B** Ground-Truth clamping + `build_session_ground_truth_index()` citation audit, **C** Zero Generic Terms & Context Grounding, **D** Zero Chat-ID Leakage).
  - Added `chat_metadata`, `project_metadata`, and `chat_story_reports` SQLite tables in `db.py` with priority-aware human **Chat Names** and **Chat Goal Summaries** (`user > subagent > host > derived`), eliminating raw `chat_id`s and `"This Chat"` across `hook.py`, `server.py`, `markov_causal.py`, and `ui/index.html`.
  - Added deterministic fingerprint-gated MCP tools (`get_analysis_flow_packet`, `submit_story_analysis`, `set_root_goal`, and shortened `analyze_changepoints` so all 17 qualified MCP tool names stay within Antigravity's 64-character host limit) in `server.py`, consolidated `[Thought Drift Flow]` hook notices with priority target-path argument serialization and opening-prompt chat naming in `hook.py`, fixed `alignment_drift.py` so `write_file` Markdown bodies never trigger false `readonly_violation` flags, and updated `agents/drift-judge.md`, `agents/drift-explainer.md`, `rules/AGENTS.md`, and `skills/inspect-drift/SKILL.md`.
  - Upgraded `ui/index.html` Chapter `[1] Story` into 5 schema-driven blocks (**Chapter Context** + inline `Pin Root Goal / Name`, **Root Goal Alignment & What Is Missing**, **Part A: Overall Flow**, **Second Set of Eyes** holistic mistakes + copyable Strategic Path Suggestions, **Part B: Turn-by-Turn Flow** with inline granular mistakes/fixes + `"Mistakes & Suggestions Only"` filter + XSS-safe `renderDynamicComponents()`) and added the **4-Layer Guardrail Audit Strip** + verified `StructuredStoryReport v4.0` JSON view in Chapter `[4] Proof`.
  - Added `tests/test_story_guardrails.py` and `tests/test_structured_story_pipeline.py` (including 64-char MCP tool-name ceiling, `write_file` path-attribution, and bare slash-command naming regression tests; `59 passed` across full suite).

## [3.9.1] — 2026-12-14
### Changed
- Release `v3.9.1` to trigger Zenodo DOI minting with updated `CITATION.cff` metadata.

## [3.9.0] — 2026-12-14
### Fixed
- `get_unjudged_turns` and `evaluate_turn_with_llm` (`prompt_ready`) now include the full judge prompt and ground-truth JSON in `TextContent` so the `drift-judge` subagent can read it.
- MCP Python SDK v2 compatibility: falls back to `mcp.server.mcpserver.MCPServer` when `mcp.server.fastmcp` is unavailable.
- Hooks now run via `python -m agy_thought_drift.hook` (works from any workspace); unjudged-turn detection excludes turns already scored by an LLM and debounces on count.
- Ollama URLs without a scheme (e.g. `127.0.0.1:11434`) are normalized to `http://`; config path unified to `~/.agy-thought-drift/config.json` with legacy fallback.
- Explicit `turn_index` that does not exist now returns an error instead of silently overwriting the latest turn.
- `ruptures.Pelt` turning points now drive `changepoint_detected` in per-turn plain summaries (all 3 lenses).
- UI: verifies `postMessage` source, 35s timeout for LLM judge calls, handles `tool-cancelled`, updated app version.
### Changed
- Added stdlib-only `common.py` shared by hook, DB, and server so `project_id` derivation never drifts.

## [3.8.0] — 2026-12-14
### Changed
- **Pure `ruptures.Pelt` Change-Point Engine:** Removed online BOCPD (`OnlineBOCPD`, `BOCPDAlert`, `bocpd_state`, `stream_bocpd_state`, and all `bocpd_*` pipeline/UI fields) and standardized all regime segmentation and cumulative growth-spike detection on `ruptures.Pelt` while preserving 100% SHA-256 Merkle & legacy SQLite compatibility.
- **Per-Stream Feature Labeling:** `OfflinePELTSegmenter.segment()` now accepts stream-specific `feature_names` so 16D Prompt and 14D Prompt-vs-Task change points label `top_shift_signals` accurately.
- **High-Explainability UI Redesign (Zero Feature Loss):** Added floating interactive chart tooltips (`#chartTooltip`), `ruptures.Pelt` regime bands & clickable Regime Summary Strip (`#regimeStrip`), cumulative growth trend overlay & verdict pill (`#growthVerdictPill`), tick-annotated turn scrubber (`#scrubberTicks`), and keyboard navigation (`←`/`→`, `1`–`4`).
- **Payload Size Optimization:** Reduced 150-turn `build_dashboard_payload` size comfortably below the 750 KB cap.

## [3.7.0] — 2026-12-14
### Added
- **Subagent LLM-as-a-Judge (`drift-judge`) & Ground-Truth Cross-Verification:** Added `get_unjudged_turns` and `submit_turn_judgment` MCP tools, deterministic tool-trace clamping, multi-turn Merkle re-linking, and the 3-tab Judge Transparency Drawer (`Plan & Thought`, `Extraction Prompt`, `Extracted JSON`) + Ground-Truth Audit table in the UI.
- **Always-On Tracking Rule:** Added `rules/AGENTS.md` to automatically invoke `drift-judge` when unjudged turns are queued.

## [3.5.0] — 2026-12-07
### Added
- **Dual-Layer Markov & Causal Root-Cause Engine:** 5-state Workflow Markov Chain, 3-state Latent Regime HMM (Viterbi decoding) for silent onset detection, Cross-Chat Project Chain, Old-Memory Echo Guard, and counterfactual % drift saved.
- **Material 3 Visuals:** Origin Banner, Smart Root-Cause Rewind, Causal Chain Diagram, Cross-Chat Lineage Timeline, and Markov Transition Matrix.

## [3.4.1] — 2026-12-07
### Fixed
- Embedded `setup_status` and capability-gated RPCs in the Setup page for zero-error pre-flight checks before and after MCP server reload.

## [3.4.0] — 2026-12-07
### Added
- Optional local **Ollama** and **Hugging Face** AI Reviewer integration (`evaluate_turn_with_llm`, `configure_llm_reviewer`) and M3 Setup & Pre-Flight Check page.

## [3.3.0] — 2026-12-07
### Added
- 3 new M3 SVG charts, responsive 1:1 SVG scaling, and clean turn excerpts.

## [3.2.0] — 2026-12-07
### Changed
- Redesigned dashboard with Google Material 3 (M3) Expressive tokens and 4-chapter navigation (`Story`, `Causes`, `Inspect`, `Proof`).

## [3.0.0] — 2026-12-07
### Added
- **Tri-Modal Drift Architecture:** Expanded from 34D Planner Thought to include 16D User Prompt Drift and 14D Prompt-vs-Task Execution Fidelity with Beta-precision fusion.

## [2.1.1] — 2026-12-03
### Added
- High-contrast `assets/logo.png` plugin logo and dashboard header icon.
