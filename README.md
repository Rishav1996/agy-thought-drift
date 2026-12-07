<p align="left">
  <img src="assets/logo.png" width="56" alt="Thought Drift Inspector Logo" />
</p>

# agy-thought-drift (`Thought Drift Inspector`)

**`agy-thought-drift`** is a research-grounded Antigravity plugin, MCP server, and progressive-disclosure MCP App (`ui://drift-viewer`) that measures whether an AI coding agent stays aligned with your goal or drifts off track — **with zero external LLM API calls** (`<5 ms/turn` on CPU).

---

## Key Capabilities

1. **Thought Story (`Initial Thought → Turning Point → What It Concluded → Why`)**
   - Shows where your task or session started, any turning point detected mid-run, what the AI actually concluded (reasoning + concrete tool outcomes), and a plain-English causal summary explaining **why**.
2. **4-Level Progressive Disclosure Funnel + 6 Inline SVG Graphs**
   - **Level 1 (`Overview`):** Traffic-light verdict, Thought Story flow cards, `overviewJourneyChart` risk-band area graph, and 1-click guided recovery choices.
   - **Level 2 (`Why — Plain English`):** `wordsVsActionsChart` (catches confident prose masking failing commands), `topHabitsChart`, feedback buttons (`tp`/`fp`), and a 1-click handoff to the read-only `drift-explainer` subagent.
   - **Level 3 (`Timeline & 34 Signals`):** Multi-stream `driftChart` with clickable turn dots, `groupShareChart` across 8 behavioral families, and exact $\sum Z_i^2 = d^2$ (100% variance accounting) drill-down across all 34 signals.
   - **Level 4 (`Math Deep-Dive`):** `mathWaterfallChart` score decomposition alongside 5 live-substituted equation walkthrough cards.
3. **Tri-Modal Statistical Architecture + Pluggable LLM-as-Evaluator (`64D` Total)**
   - **Planner Thought Drift (`34D`):** `22` Persona DNA linguistic signals (`z_ling ∈ ℝ²²`) + `12` BCM structural action signals (`z_act ∈ ℝ¹²`) with Ledoit-Wolf shrinkage covariance, Noisy-OR discordance, and task-necessity gating.
   - **User Prompt Drift (`16D`):** Tracks goal & topic continuity, constraint negations & reversals, technical specificity, and corrective frustration across prompts (`x_P ∈ ℝ¹⁶`), separating intentional pivots from scope creep and contradictions.
   - **Prompt-vs-Task-Performed Drift (`14D` + LLM Judge):** Audits contract execution fidelity (`x_PT ∈ ℝ¹⁴`: target omission, unrequested spillover, action JSD, `/plan` read-only violations, hollow completion claims) fused with an optional structured **LLM-as-Evaluator** (`evaluate_turn_with_llm`) via **Beta-posterior inverse-variance Bayesian fusion**.
   - **Online BOCPD + Offline PELT + Linear CKA:** Independent Student-$t$ BOCPD and `ruptures.Pelt` segmentation per drift lens, cross-chat Linear CKA similarity, and SHA-256 Merkle hash-chained SQLite (`~/.agy-thought-drift/telemetry.db`).

### Optional Tier-2 LLM-as-Evaluator Configuration

Tier 1 deterministic math (`34D + 16D + 14D`) always runs locally with zero API keys. To also enable automated Tier-2 LLM Judge calls:
- `AGY_DRIFT_LLM_EVAL_MODE`: `on_watch` *(default)* | `always` | `subagent` | `off`
- `AGY_DRIFT_ENABLE_LIVE_LLM_JUDGE=1` with `GEMINI_API_KEY` (or `AGY_DRIFT_LLM_EVAL_URL` for OpenAI-compatible JSON endpoints), **or** click **Run LLM Judge on Turn** in the Level 4 UI / use `drift-explainer` in-session with zero external keys.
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
- `lexical` *(default)*: pure CPU, sub-millisecond zero-model-download word + char-3gram TF-IDF contrastive anchor scoring.
- `auto`: uses `sentence-transformers` dense embeddings if installed (`pip install -e ".[embeddings]"`), falling back cleanly to `lexical`.
- `embeddings` / `mixture`: combines local embedding similarity (`all-MiniLM-L6-v2` / `BAAI/bge-m3`) with lexical anchors.

---

## Running Tests

```bash
python -m pytest -v tests/test_drift_and_changepoints.py
```

---

## Citation & License

Licensed under the **Apache License 2.0** — see [LICENSE](LICENSE) and [CITATION.cff](CITATION.cff).
