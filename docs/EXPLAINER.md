# Thought Drift Inspector — Plain-English & Mathematical Guide

This guide explains how **Thought Drift Inspector** (`agy-thought-drift`) detects whether an AI coding agent is staying on track or drifting off course—first in **everyday English**, then with the **exact mathematics** behind every number.

---

## Stage 1: Turning Words & Tool Calls into 34 Measurable Habits ($\mathbf{z}_t \in \mathbb{R}^{34}$)

### In Plain English
Instead of judging an AI's behavior by vague "vibes," the plugin records **34 concrete habits** on every turn without calling any external AI:
- **22 Word & Reasoning Habits** across 5 groups:
  1. **Logical Clarity** (*Psychometric / LIWC*): step-by-step structure, decisive confidence, grounded file references, constructive tone.
  2. **Work Style & Discipline** (*OCEAN*): curiosity, verification care, collaboration, cooperativeness, stress/self-blame.
  3. **Emotional Tone** (*VAD/S*): positivity, calmness, urgency, guesswork vs. hard facts, harsh phrasing.
  4. **Reasoning Depth** (*Cognitive/Structural*): vocabulary variety, signal-to-fluff ratio, cause-and-effect depth, losing role focus.
  5. **Alignment with You** (*Social/Relational*): taking over vs. staying humble, staying on your prompt's words, etiquette, respecting your constraints.
- **12 Tool-Action Habits** across 3 groups:
  6. **Workflow Balance**: reading files before editing, explore/edit/test shares.
  7. **Execution Stability & Loops**: repeating the exact same command, back-to-back failing commands, overall error rate, diagnosing after errors.
  8. **Change Discipline & Scope**: editing without testing, action predictability vs. thrashing, spreading edits across folders, turn tool volume.

### The Exact Mathematics
$$\mathbf{z}_t = \begin{bmatrix} \mathbf{z}_{\text{ling}}(t) \in \mathbb{R}^{22} \\ \mathbf{z}_{\text{act}}(t) \in \mathbb{R}^{12} \end{bmatrix} \in \mathbb{R}^{34}$$

---

## Stage 2: Measuring Distance from Your Project's Normal Lane (Ledoit-Wolf & $\chi^2$)

### In Plain English
Not every project looks the same. The plugin learns what **normal** looks like for *your* repository from previously accepted clean turns. When a project has fewer than 35 turns (**cold start**), it blends your early history with safe reference priors so the math never overreacts. Then it asks: *"How unusual is this turn compared to normal?"* and expresses that as a `0%–100%` score.

### The Exact Mathematics
1. **Shrinkage Covariance Baseline:**
   $$\gamma = \min\!\left(1,\; \frac{N}{35}\right), \qquad \hat{\Sigma} = \gamma \hat{\Sigma}_{\text{LW}} + (1 - \gamma)\Sigma_0 + 10^{-5} I$$
   where $\hat{\Sigma}_{\text{LW}}$ is the analytical shrinkage estimator (Ledoit & Wolf, 2004).
2. **Mahalanobis Distance & $\chi^2$ Calibration:**
   $$d_{\text{ling}}^2(t) = (\mathbf{z}_{\text{ling}}(t) - \boldsymbol{\mu}_{\text{ling}})^\top \hat{\Sigma}_{\text{ling}}^{-1} (\mathbf{z}_{\text{ling}}(t) - \boldsymbol{\mu}_{\text{ling}}), \qquad S_{\text{ling}}(t) = F_{\chi^2_{22}}\!\left(d_{\text{ling}}^2(t)\right)$$
   $$S_{\text{act}}(t) = \frac{1}{2} F_{\chi^2_{12}}\!\left(d_{\text{act}}^2(t)\right) + \frac{1}{2}\left(1 - \cos(\mathbf{z}_{\text{act}}(t), \bar{\mathbf{u}}_{\text{act}})\right)$$

---

## Stage 3: Combining Words & Actions + Task-Intelligent Necessity Gating

### In Plain English
Not every statistical change is a mistake. For example, reading many files with zero edits is **expected** during `/plan`, touching multiple folders is **expected** during a feature refactor, and running lots of shell commands is **expected** during installation and testing. The plugin classifies your active task archetype and checks whether each observed shift is **necessary for the task** or **avoidable drift**. Harmful habits—such as repeating identical commands, back-to-back error cascades, apologetic spirals, and calm excuses hiding crashing tools—are **never** excused.

### The Exact Mathematics
1. **Directional Task-Necessity Mask:** For expected workflow features shifting in the task-required direction (or prompt-overlap shifts following an explicit user topic change), weight $m_i \in [0.22, 0.40]$ attenuates expected deviations while harmful invariants always keep $m_i = 1.0$:
   $$d_{\text{adj}}^2 = \sum_{i} (m_i z_{w,i})^2, \qquad \text{necessity\_ratio} = \frac{d_{\text{raw}}^2 - d_{\text{adj}}^2}{\max(10^{-9}, d_{\text{raw}}^2)}$$
2. **Cross-Modal Discordance & Fusion:**
   $$\Delta_{\text{disc}}(t) = |S_{\text{ling}}(t) - S_{\text{act}}(t)|$$
   $$D_{\text{proj}}(t) = \text{clip}\!\left(1 - (1 - S_{\text{ling}})^{w_1}(1 - S_{\text{act}})^{w_2} + \lambda\,\Delta_{\text{disc}}\max(S_{\text{ling}}, S_{\text{act}}) + \lambda_{\text{anc}}\max(0, S_{\text{anc}} - 0.35),\; 0,\; 1\right)$$
   $$\tilde{D}_t = \alpha D_{\text{proj}}(t) + (1 - \alpha)\tilde{D}_{t-1}$$

---

## Stage 4: Full 34D Accounting Integrity (Whitened Z-Scores)

### In Plain English
Instead of double-counting overlapping symptoms, **whitening** rotates and scales all 34 signals into independent standard deviations ($\sigma$). Every single signal's percentage share adds up cleanly to **100%** of the distance score—nothing is hidden.

### The Exact Mathematics
$$\mathbf{z}_w = \hat{\Sigma}^{-1/2}(\mathbf{z} - \boldsymbol{\mu}) \odot \sqrt{\tilde{\mathbf{w}}}, \qquad \sum_{i=1}^{22} z_{w,\text{ling},i}^2 = d_{\text{ling}}^2, \qquad \sum_{j=1}^{12} z_{w,\text{act},j}^2 = d_{\text{act}}^2$$

---

## Stage 5: Turning Points, Cross-Chat Consistency & Tamper-Free Logs

1. **Online BOCPD (Adams & MacKay, 2007):** Maintains a Student-$t$ conjugate posterior over the run length $r_t$ (turns since the last regime change) and alerts when $P(r_t \le 2 \mid \tilde{D}_{1:t})$ spikes or the MAP run length collapses.
2. **Offline PELT (Killick et al., 2012):** Segments the full 34D matrix $Z_{1:T}$ using `ruptures.Pelt(model="rbf")` with dimension-scaled bandwidth $\gamma = 1/34$ and penalty $\beta = 0.9 \ln T$ to pinpoint turning points $\tau^*$.
3. **Linear CKA (Kornblith et al., 2019):** Compares trajectory geometry across chats in the same repository via $\frac{\|Y_c^\top X_c\|_F^2}{\|X_c^\top X_c\|_F \|Y_c^\top Y_c\|_F}$.
4. **SHA-256 Merkle Chain:** Each turn hashes `prev_hash | canonical_json` so tampering is immediately detected.

---

## Guided Recovery When Drift Occurs

Whenever drift is flagged, you choose what is true:
- **Path A — Bring Back to Original Thought (`recover_to_initial`):** Marks drifted turns as rejected and builds a clean **Pre-Drift Rewind Context** up to Turn $\tau^* - 1$.
- **Path B1 — New Thought Is Right, Reset Baseline (`adopt_new_baseline`):** Retires old turns (`superseded`) while keeping the Merkle audit trail intact, and treats your new direction as normal.
- **Path B2 — New Thought Is Right, Eradicate Old Knowledge (`eradicate_old_knowledge`):** Permanently purges obsolete turns, baselines, alerts, and weights, and re-anchors surviving turns on a fresh **`GENESIS`** SHA-256 Merkle chain.

---

## Stage 6: User Prompt Drift ($\mathbf{x}_P \in \mathbb{R}^{16}$)

Captures how the **user's own requests** evolve over a session across 4 families (`16D` in $[0, 1]$):
1. **Goal & Topic Continuity (`4D`):** `origin_semantic_divergence`, `step_semantic_jump`, `entity_jaccard_turnover`, `archetype_transition_jump`.
2. **Scope & Constraint Dynamics (`4D`):** `constraint_negation_density`, `requirement_clause_load`, `scope_expansion_ratio`, `contradiction_reversal_score`.
3. **Specificity & Grounding (`4D`):** `prompt_specificity_index`, `ambiguity_vagueness_rate`, `prompt_length_regime`, `question_to_directive_ratio`.
4. **Pragmatics & Friction (`4D`):** `corrective_repetition_overlap`, `urgency_arousal_intensity`, `frustration_friction_score`, `confirmation_continuity`.

Ground-level sample covariance $S = \frac{1}{N}\sum_{k=1}^N (x^{(k)} - \hat{\mu})(x^{(k)} - \hat{\mu})^\top$ is shrunk via Ledoit-Wolf ($\hat{\Sigma}_{\text{LW}} = (1 - \delta^*)S + \delta^* \frac{\text{tr}(S)}{16} I$) and blended with diagonal priors ($N < 35$). With intentional-pivot mask $m_{P,i}$, whitened coordinates $\mathbf{z}_P = \hat{\Sigma}_P^{-1/2}(\mathbf{x}_P - \boldsymbol{\mu}_P) \odot \sqrt{\tilde{\mathbf{w}}} \odot \mathbf{m}_P$ satisfy $\sum_{i=1}^{16} z_{P,i}^2 = d_P^2$ ($100\%$ variance accounting) and yield:
$$S_{P,\text{stat}}(t) = \text{clip}_{[0,1]}\!\left(0.60\,F_{\chi^2_{16}}(d_P^2) + 0.25\,x_{P,1}m_{P,1} + 0.15\,\max(x_{P,8}, x_{P,13})\right)$$

---

## Stage 7: Prompt-vs-Task-Performed Alignment ($\mathbf{x}_{PT} \in \mathbb{R}^{14}$) & Tier-2 LLM-as-Evaluator Fusion

Evaluates **execution fidelity** between the extracted Prompt Contract (target files, modality, read-only `/plan` lock, prohibitions, required verification) and Performed Evidence (tool trace & deliverable text) using $14$ defect-oriented signals ($0=$ aligned, $1=$ severe violation):
1. **Target & Scope Fidelity (`4D`):** `requested_target_omission_rate`, `unrequested_edit_spillover_rate`, `requirement_keyword_omission_rate`, `prompt_to_outcome_semantic_distance`.
2. **Intent-to-Action Modality (`4D`):** `action_profile_js_divergence`, `edit_execution_deficit`, `verification_deficit`, `blind_edit_without_read`.
3. **Constraint Compliance (`3D`):** `readonly_violation_indicator`, `forbidden_target_violation_rate`, `scope_creep_edit_inflation`.
4. **Execution & Deliverable Quality (`3D`):** `unrecovered_tool_error_rate`, `hollow_completion_claim`, `deliverable_substance_deficit`.

One-sided positive whitening ($\Delta \mathbf{x}_{PT}^+ = \max(0, \mathbf{x}_{PT} - \boldsymbol{\mu}_{PT})$) guarantees outperforming baseline never penalizes the agent, and combines $\chi^2_{14}$ surprise with absolute contract defect risk $R_{\text{defect}}$:
$$S_{\text{align, stat}}(t) = 1 - \big(1 - F_{\chi^2_{14}}(d_{PT}^2)\big)^{0.55}\big(1 - R_{\text{defect}}(t)\big)^{0.70}$$

When Tier-2 **LLM-as-Evaluator** runs (on-watch, explicit REST call, or zero-key subagent handoff via `evaluate_turn_with_llm`), its atomic requirement checklist verdicts ($\ell_m \in \{0.0, 0.45, 1.0\}$ weighted by importance $1..3$) and $0\text{–}4$ rubric anchors yield $S_{\text{llm}}$ and Beta-posterior epistemic variance $\sigma_{\text{llm}}^2$. Fusing with Tier-1 $\sigma_{\text{stat}}^2$ by inverse-variance precision weights:
$$w_i = \frac{\sigma_i^{-2}}{\sigma_{\text{stat}}^{-2} + \sigma_{\text{llm}}^{-2}}, \qquad D_{\text{fused}} = w_{\text{stat}} S_{\text{stat}} + w_{\text{llm}} S_{\text{llm}}, \qquad \sigma_{\text{fused}}^2 = \frac{1}{\sigma_{\text{stat}}^{-2} + \sigma_{\text{llm}}^{-2}} + w_{\text{stat}}w_{\text{llm}}(S_{\text{stat}} - S_{\text{llm}})^2$$

---

## Grounded Research References
- Saigal, R. (2026). *Measuring Behavioral Drift in LLMs: 22 Signals, 5 Dimensions, and the Calcification Effect* / *LLMDriftExperiment* (DOI: `10.5281/zenodo.20032071`).
- Wang, C. (2026). *Nautilus Compass: Black-box Persona Drift Detection for Production LLM Agents* (`arXiv:2605.09863`).
- Banerjee, A., & Raichura, P. (2026). *Measuring Cross-Task Behavioral Consistency in Language Model Agents* (`arXiv:2608.13598`).
- Trajectory Action Taxonomies & Direction-Stable Signals (`arXiv:2605.18332`, `arXiv:2611.17440`) & ICE Guardrails (`arXiv:2607.13091`).
- Adams, R. P., & MacKay, D. J. C. (2007). *Bayesian Online Changepoint Detection* (`arXiv:0710.3742`).
- Killick, R., Fearnhead, P., & Eckley, I. A. (2012). *Optimal Detection of Changepoints with a Linear Computational Cost* (*JASA*, 107:500).
- Ledoit, O., & Wolf, M. (2004). *A well-conditioned estimator for large-dimensional covariance matrices* (*JMVA*, 88:2).
- Kornblith, S., Norouzi, M., Lee, H., & Hinton, G. (2019). *Similarity of Neural Network Representations Revisited* (*ICML 2019*).
