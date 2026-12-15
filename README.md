<p align="left">
  <img src="assets/logo.png" width="64" alt="Thought Drift Inspector Logo" />
</p>

# agy-thought-drift (Thought Drift Inspector)

![Version](https://img.shields.io/badge/version-3.10.0-2563EB)
![License](https://img.shields.io/badge/license-Apache--2.0-0d7a4a)
![Python](https://img.shields.io/badge/python-%3E%3D3.10-3776ab)
[![DOI](https://zenodo.org/badge/github/1481329436.svg)](https://doi.org/10.5281/zenodo.25186344)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0005--5548--3016-a6ce39)](https://orcid.org/0009-0005-5548-3016)

**Thought Drift Inspector** (`agy-thought-drift`) is a local-first Google Antigravity plugin and MCP App that detects when your AI coding agent is staying on your goal or drifting off track. It runs locally with zero required external API keys and verifies every score against real tool execution.

---

## Core Capabilities

- **Tri-Modal Drift Scoring:**
  - **Planner Thought (34D):** 22 Persona DNA linguistic signals + 12 Behavioral Consistency Metric (BCM) structural action signals, scored via Ledoit-Wolf shrinkage covariance, $\chi^2$ calibration, cross-modal Noisy-OR discordance fusion, and task-intelligent necessity gating.
  - **User Prompt (16D):** Tracks how user instructions evolve (continuation, refinement, intentional pivot, scope creep, constraint reversal, corrective friction).
  - **Prompt vs. Task (14D + LLM Judge):** Measures execution fidelity between what was asked and what tools/files were actually touched, with Beta-precision variance fusion.
- **Pure `ruptures.Pelt` Change-Point Engine:** Exact multivariate regime segmentation (`OfflinePELTSegmenter` with `rbf` / `l2` kernels) and cumulative moving-average growth-spike detection (`analyze_cumulative_growth_series`).
- **Markov Chain & Cross-Chat Causal Root-Cause Engine:** 5-state Workflow Markov Chain (`EXPLORE` / `EDIT` / `VERIFY` / `ERROR` / `REASON`), 3-state Latent Regime HMM (Viterbi decoding) for silent onset detection, Cross-Chat Linear CKA, and Old-Memory Echo Guard.
- **Two-Stage Pre-Execution Prompt & Thought Guardrail (2-Check Cap):** `drift-judge` runs Check 1 (`check_prompt_guardrail` vs. prior prompts & initial goal before planning) and Check 2 (`check_thought_guardrail` vs. prior thoughts & initial goal before full plan execution), raising a concern if a major shift is detected and capping checks at 2 per request.
- **Flow-Directed "Second Set of Eyes" Pipeline & 4-Layer Story Guardrails (`story_schema.py`, `story_guardrails.py`):** A single content-fingerprint-gated `drift-judge` subagent reviews the session both holistically (root goal alignment, missing deliverables, systemic mistakes, copyable path suggestions) and granularly (per-turn narrative, mistakes, fixes) into a predefined-yet-flexible `StructuredStoryReport v4.0` JSON contract (with extensible `dynamic_components[]`). Every report passes 4 deterministic gates before persisting: **Layer A** (Schema & XSS-safe dynamic UI), **Layer B** (Ground-Truth clamping `|J_i - G_i| > 0.12` + session citation verification), **Layer C** (Zero Generic Terms & Context Grounding), and **Layer D** (Zero Chat-ID Leakage).
- **Tamper-Evident SHA-256 Merkle Telemetry:** Every turn is hash-chained in local SQLite (`~/.agy-thought-drift/telemetry.db`) with Nautilus Compass multiplicative feedback reweighting.

---

## Interactive Dashboard (4 Chapters + Setup)

Open the side panel anytime via `/inspect-drift` or `view_drift_dashboard`:

1. **Story:** Schema-driven directly from verified `StructuredStoryReport v4.0` JSON into five structured blocks: **(1) Chapter Context** (human **Chat Name**, **Chat Goal Summary**, inline **Pin Root Goal / Name**, and prior chats by Name + Goal Summary), **(2) Root Goal Alignment** (Project & Chat Initial Goal vs. concrete Deviation & explicit **What Is Missing** checklist), **(3) Part A: Overall Flow** (macro narrative arc & phases), **(4) Second Set of Eyes** (holistic systemic mistakes + copyable Strategic Path Suggestions), and **(5) Part B: Turn-by-Turn Flow** (clickable cards with inline granular mistakes/fixes + `"Mistakes & Suggestions Only"` filter) + extensible `dynamic_components[]` widgets, guided recovery, and `Session Drift Timeline` with **`ruptures.Pelt` regime bands**, **cumulative growth trend & spike markers**, and **Compare All 3 Checks** (`AI Reasoning`, `Your Prompts`, `Work vs. Ask`).
2. **Causes:** Session Health / Root-Cause Check (`This Conversation` vs. `Cross-Chat & Old Memory`), Step-by-Step Workflow Transitions (showing observed transitions only, marking unobserved states `—`), Words vs. Actions balance (with explicit 0-tool direct-reply handling), Habit Balance Web, Top 5 Active Shifted Habits, and grounded turn feedback (`Yes, it drifted` / `No, this was fine`).
3. **Inspect:** Structured 3-Part Turn Story Reader (`User Ask`, `AI Reasoning`, `Executed Tools`), Session Timeline with **Session Segments** strip, 8 Habit Families variance share (badging inactive action families on 0-tool turns), and all 34D / 16D / 14D signals with calm `Normal`-band descriptions.
4. **Proof:** **4-Layer Guardrail Audit Strip** (`A·Schema & Safe UI`, `B·Ground-Truth Citations`, `C·Zero Generic Terms`, `D·Zero Chat-IDs`), Score Decomposition Waterfall, Tamper-Evident Log & Prior-Chat Match strip, **3-Tab Judge Transparency Drawer** (`1. Plan & Thought`, `2. Extraction Prompt`, `3. Extracted JSON` exposing verified `StructuredStoryReport v4.0` JSON) + plain-English Ground-Truth Cross-Verification table, and conversation-grounded step-by-step walkthrough (zero hardcoded toy examples).
5. **Setup:** Pre-flight installation check and optional local **Ollama** or **Hugging Face** AI reviewer configuration.

Includes **floating interactive chart tooltips**, a **tick-annotated turn scrubber**, and **keyboard shortcuts** (`←`/`→` for turns, `1`–`4` for chapters).

---

## Installation

### macOS / Linux
```bash
git clone https://github.com/Rishav1996/agy-thought-drift.git ~/.gemini/config/plugins/agy-thought-drift
python -m pip install -e ~/.gemini/config/plugins/agy-thought-drift
```

### Windows PowerShell
```powershell
git clone https://github.com/Rishav1996/agy-thought-drift.git "$env:USERPROFILE\.gemini\config\plugins\agy-thought-drift"
python -m pip install -e "$env:USERPROFILE\.gemini\config\plugins\agy-thought-drift"
```

Then enable **Thought Drift Inspector** in Antigravity's Plugins Manager.

### Optional Extras
- **Semantic Embeddings:** `python -m pip install -e ".[embeddings]"` (`sentence-transformers>=3.0`)
- **Development / Tests:** `python -m pip install -e ".[dev]"` (`pytest>=8.0`)

---

## Usage & MCP Reference

- Run `/inspect-drift` for a plain-English verdict and to open the Thought Drift side panel.
- `drift-judge` runs automatically in the background when unjudged turns are queued (configured via [rules/AGENTS.md](rules/AGENTS.md)).
- Ask for a step-by-step or mathematical walkthrough to invoke the read-only `drift-explainer` subagent.

### MCP Tools (`agy-thought-drift`)

| Tool | Purpose |
| :--- | :--- |
| `view_drift_dashboard` | Open/refresh the 4-chapter MCP App side panel |
| `check_project_drift` | Plain-English + mathematical Tri-Modal Drift report |
| `check_prompt_guardrail` | Check 1/2: Detect major prompt shifts vs. prior prompts & initial goal before planning |
| `check_thought_guardrail` | Check 2/2: Detect major thought/plan shifts vs. prior thoughts & initial goal before execution |
| `get_analysis_flow_packet` | Compute session fingerprint & return consolidated packet for the linear `drift-judge` flow |
| `submit_structured_analysis` | Validate `StructuredStoryReport v4.0` through 4-Layer Guardrails, persist & re-link Merkle chain |
| `set_root_goal` | Pin or update a human Chat Name, Chat Goal Summary, or Project Root Goal |
| `get_unjudged_turns` | Fetch turns queued for `drift-judge` JSON extraction |
| `submit_turn_judgment` | Persist cross-verified `drift-judge` JSON & re-link Merkle chain |
| `evaluate_turn_with_llm` | Optional second opinion via local Ollama, Hugging Face, or pasted JSON |
| `analyze_session_changepoints` | Run `ruptures.Pelt` segmentation (`thought`, `prompt`, `prompt_vs_task`) |
| `apply_drift_recovery` | Execute `recover_to_initial`, `adopt_new_baseline`, or `eradicate_old_knowledge` |
| `get_pretask_briefing` | Distill recurring risk signals & guardrails from prior project chats |
| `mark_turn_feedback` | Apply Nautilus Compass `tp` / `fp` signal reweighting |
| `log_thought_turn` | Manually log and score a single turn |
| `check_plugin_setup` | Run installation & pre-flight diagnostics |
| `configure_llm_reviewer` | Configure optional Ollama / Hugging Face reviewer settings |

---

## Repository Structure

```text
agy-thought-drift/
├── agents/                  # Subagent definitions (drift-judge, drift-explainer)
├── assets/                  # Plugin logo (logo.png)
├── hooks/                   # Lifecycle telemetry hook (log_trace.py)
├── rules/                   # Always-on plugin rule (AGENTS.md)
├── skills/inspect-drift/    # /inspect-drift skill (SKILL.md)
├── src/agy_thought_drift/   # Core Python package, FastMCP server & single-file UI
├── tests/                   # Automated pytest suite
├── CITATION.cff             # Academic & software citation metadata
├── CHANGELOG.md             # Release history
├── CONTRIBUTING.md          # Developer & contribution guide
├── LICENSE                  # Apache-2.0 License
├── SECURITY.md              # Privacy & security policy
├── hooks.json               # Antigravity hook bindings
├── mcp_config.json          # MCP server launch configuration
├── plugin.json              # Antigravity plugin manifest
└── pyproject.toml           # Python packaging & dependencies
```

---

## Testing

```bash
python -m pytest -q
```

---

## Citation

If you use `agy-thought-drift` in research or agent telemetry workflows, please cite it using [CITATION.cff](CITATION.cff):

```bibtex
@software{saigal2026agythoughtdrift,
  author  = {Saigal, Rishav},
  title   = {agy-thought-drift: Tri-Modal Thought, Prompt and Task Drift Inspector for Google Antigravity},
  version = {3.10.0},
  year    = {2026},
  doi     = {10.5281/zenodo.25186344},
  url     = {https://github.com/Rishav1996/agy-thought-drift}
}
```

---

## Contributing, Changelog & Security

- Release history: [CHANGELOG.md](CHANGELOG.md)
- Contribution guide: [CONTRIBUTING.md](CONTRIBUTING.md)
- Security & privacy policy: [SECURITY.md](SECURITY.md)

## License

Apache License 2.0 — see [LICENSE](LICENSE).
