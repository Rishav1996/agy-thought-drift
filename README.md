<p align="left">
  <img src="assets/logo.png" width="56" alt="Thought Drift Inspector Logo" />
</p>

# agy-thought-drift (`Thought Drift Inspector`)

**`agy-thought-drift`** is a research-grounded Antigravity plugin, MCP server, and progressive-disclosure MCP App (`ui://drift-viewer`) that measures whether an AI coding agent stays aligned with your goal or drifts off track — **with zero external LLM API calls** (`<5 ms/turn` on CPU).

---

## Key Capabilities

1. **Thought Story (`Initial Thought → Turning Point → What It Concluded → Why`)**
   - Shows where your task or session started, any turning point detected mid-run, what the AI actually concluded (reasoning + concrete tool outcomes), and a plain-English causal summary explaining **why**.
2. **4-Level Progressive Disclosure Funnel + 5 Inline SVG Graphs**
   - **Level 1 (`Overview`):** Traffic-light verdict, Thought Story flow cards, `overviewJourneyChart` risk-band area graph, and 1-click guided recovery choices.
   - **Level 2 (`Why — Plain English`):** `wordsVsActionsChart` (catches confident prose masking failing commands), `topHabitsChart`, feedback buttons (`tp`/`fp`), and a 1-click handoff to the read-only `drift-explainer` subagent.
   - **Level 3 (`Timeline & 34 Signals`):** Multi-stream `driftChart` with clickable turn dots, `groupShareChart` across 8 behavioral families, and exact $\sum Z_i^2 = d^2$ (100% variance accounting) drill-down across all 34 signals.
   - **Level 4 (`Math Deep-Dive`):** `mathWaterfallChart` score decomposition alongside 5 live-substituted equation walkthrough cards.
3. **34D Statistical Architecture**
   - **22 Linguistic / Psychometric Signals (`z_ling ∈ ℝ²²`):** Deterministic Persona DNA extraction + calcification variance-collapse tracking (`LLMDriftExperiment`).
   - **12 Structural Action Signals (`z_act ∈ ℝ¹²`):** Exploration front-loading, edit-to-verify ratio, Markov transition entropy, verbatim repetition rate, error cascade length, and file-scope dispersion.
   - **Ledoit-Wolf Shrinkage & Cold-Start Blending:** High-dimensional shrinkage covariance blended with safe reference priors when $N < 35$.
   - **Task-Intelligent Necessity Gating:** Distinguishes task-appropriate style shifts (e.g., heavy file reading during `/plan`, multi-file edits during feature refactors) from harmful drift (retry loops, error cascades, apologetic spirals).
   - **Online BOCPD + Offline PELT + Linear CKA:** Real-time Student-$t$ Bayesian Online Change Point Detection, retrospective `ruptures.Pelt(model="rbf")` regime segmentation, cross-chat Linear CKA similarity, and SHA-256 Merkle hash-chained SQLite storage (`~/.agy-thought-drift/telemetry.db`).
4. **Guided Recovery Paths**
   - **Bring Back to Original Goal:** Marks drifted turns rejected and builds a clean rewind prompt up to the last verified turn.
   - **Adopt New Direction / Eradicate Old Knowledge:** Archives older baselines or permanently resets to a fresh `GENESIS` Merkle chain.

---

## Installation (Antigravity Plugin)

Clone directly into your Antigravity global plugins directory and install the Python package:

```bash
git clone https://github.com/Rishav1996/agy-thought-drift.git ~/.gemini/config/plugins/agy-thought-drift
python -m pip install -e ~/.gemini/config/plugins/agy-thought-drift
```

On Windows PowerShell:

```powershell
git clone https://github.com/Rishav1996/agy-thought-drift.git "$env:USERPROFILE\.gemini\config\plugins\agy-thought-drift"
python -m pip install -e "$env:USERPROFILE\.gemini\config\plugins\agy-thought-drift"
```

### Optional Contrastive Anchor Backends

Set `AGY_DRIFT_ANCHOR_BACKEND` in your environment:
- `auto` *(default)*: uses fast deterministic lexical contrastive scoring, upgrading to `sentence-transformers` if installed (`pip install -e ".[embeddings]"`).
- `lexical`: pure CPU zero-model-download anchor scoring.
- `embeddings` / `mixture`: combines local embedding similarity (`all-MiniLM-L6-v2` / `BAAI/bge-m3`) with lexical anchors.

---

## Running Tests

```bash
python -m pytest -v tests/test_drift_and_changepoints.py
```

---

## Citation & License

Licensed under the **Apache License 2.0** — see [LICENSE](LICENSE) and [CITATION.cff](CITATION.cff).
