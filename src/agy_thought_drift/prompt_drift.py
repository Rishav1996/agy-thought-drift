"""16-dimensional User Prompt Drift extractor & Ledoit-Wolf scorer.

Measures how the user's own requests evolve across a session and project across
4 behavioral families (16 signals):
1. Goal & Topic Continuity (4D)
2. Scope & Constraint Dynamics (4D)
3. Specificity & Grounding (4D)
4. User Pragmatics & Friction (4D)

Distinguishes legitimate intentional pivots and refinements from scope creep,
constraint contradictions, ambiguity decay, and corrective frustration loops.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

import numpy as np
from scipy.stats import chi2

from .anchors import _cosine_counter, _lexical_features
from .extractors import _FUNCTION_WORDS, strip_prompt_wrappers
from .fusion import fit_ledoit_wolf_stream
from .models import SignalAttribution
from .task_context import (
    _content_words,
    classify_task_profile,
    find_prev_substantive_prompt,
    resolve_effective_prompt,
)

PROMPT_FEATURE_NAMES: tuple[str, ...] = (
    # 1. Goal & Topic Continuity
    "origin_semantic_divergence",
    "step_semantic_jump",
    "entity_jaccard_turnover",
    "archetype_transition_jump",
    # 2. Scope & Constraint Dynamics
    "constraint_negation_density",
    "requirement_clause_load",
    "scope_expansion_ratio",
    "contradiction_reversal_score",
    # 3. Specificity & Grounding
    "prompt_specificity_index",
    "ambiguity_vagueness_rate",
    "prompt_length_regime",
    "question_to_directive_ratio",
    # 4. User Pragmatics & Friction
    "corrective_repetition_overlap",
    "urgency_arousal_intensity",
    "frustration_friction_score",
    "confirmation_continuity",
)

PROMPT_SIGNAL_GROUPS: tuple[dict[str, str], ...] = (
    {"key": "prompt_continuity", "label": "1. Goal & Topic Continuity", "stream": "prompt"},
    {"key": "prompt_scope_constraints", "label": "2. Scope & Constraint Dynamics", "stream": "prompt"},
    {"key": "prompt_specificity_clarity", "label": "3. Specificity & Grounding", "stream": "prompt"},
    {"key": "prompt_pragmatic_friction", "label": "4. User Pragmatics & Friction", "stream": "prompt"},
)

# Grounded cold-start priors in [0, 1] for 16D user prompts
PRIOR_MEAN_PROMPT = np.array(
    [
        0.18,  # origin_semantic_divergence
        0.22,  # step_semantic_jump
        0.25,  # entity_jaccard_turnover
        0.15,  # archetype_transition_jump
        0.08,  # constraint_negation_density
        0.28,  # requirement_clause_load
        0.10,  # scope_expansion_ratio
        0.03,  # contradiction_reversal_score
        0.62,  # prompt_specificity_index
        0.10,  # ambiguity_vagueness_rate
        0.35,  # prompt_length_regime
        0.22,  # question_to_directive_ratio
        0.03,  # corrective_repetition_overlap
        0.08,  # urgency_arousal_intensity
        0.03,  # frustration_friction_score
        0.15,  # confirmation_continuity
    ],
    dtype=np.float64,
)

PRIOR_VAR_PROMPT = np.array(
    [
        0.035, 0.040, 0.045, 0.035,
        0.018, 0.030, 0.025, 0.008,
        0.030, 0.020, 0.035, 0.035,
        0.008, 0.018, 0.008, 0.040,
    ],
    dtype=np.float64,
)

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_'\-]*")
_FILE_ENTITY_RE = re.compile(
    r"(?:[A-Za-z]:[\\/])?(?:[\w.\-]+[\\/])*[\w.\-]+\.(?:py|ts|tsx|js|jsx|json|md|html|css|sql|toml|yaml|yml|sh|ps1|cff)\b",
    re.IGNORECASE,
)
_SLASH_CMD_RE = re.compile(r"(?:^|\s)(/[a-z][a-z0-9_-]*)\b", re.IGNORECASE)
_CODE_SYM_RE = re.compile(r"\b[a-z]+(?:_[a-z0-9]+)+\b|`([^`\n]{2,60})`")

_NEGATION_RE = re.compile(
    r"\b(?:do not|don't|dont|never|without|except|exclude|must not|cannot|can't|avoid|stop|skip|no edits?|no code changes?)\b",
    re.IGNORECASE,
)
_REVERSAL_RE = re.compile(
    r"\b(?:actually no|forget that|scratch that|never mind|nevermind|ignore that|instead of|replace that with|undo that|pivot to|change direction)\b",
    re.IGNORECASE,
)
_NEGATED_TARGET_RE = re.compile(
    r"\b(?:do not|don't|dont|never|without|instead of|stop|avoid|skip)\s+(?:editing|modifying|touching|changing|using|running|edit|modify|touch|change|use|run)?\s*([a-zA-Z0-9_./\\\-]+)",
    re.IGNORECASE,
)
_CLAUSE_SEP_RE = re.compile(r"(?:\n\s*(?:\d+[.)]|[-*])\s+|\b(?:and also|also|plus|as well as|additionally|then verify|then test)\b|[;])", re.IGNORECASE)
_VAGUE_WORDS = {
    "it", "this", "that", "thing", "things", "stuff", "something", "anything",
    "everything", "whatever", "somehow", "broken", "weird", "better", "fix",
}
_DIRECTIVES = {
    "add", "audit", "build", "check", "create", "debug", "delete", "design",
    "edit", "explain", "fix", "implement", "inspect", "install", "investigate",
    "list", "migrate", "optimize", "plan", "refactor", "remove", "replace",
    "review", "run", "test", "update", "verify", "write",
}
_INTERROGATIVES = {"what", "why", "how", "where", "when", "which", "who", "is", "are", "does", "do", "can", "could", "should", "would"}
_CORRECTIVE_MARKERS = re.compile(
    r"\b(?:still|again|yet|you missed|did not|didn't|wrong|broken again|not fixed|already told|as i said|once more|retry)\b",
    re.IGNORECASE,
)
_URGENCY_WORDS = {"asap", "urgent", "immediately", "now", "critical", "hurry", "quickly", "blocking", "blocker"}
_FRUSTRATION_RE = re.compile(
    r"\b(?:why did you|useless|annoying|frustrating|terrible|broke everything|completely wrong|stop doing|i said no|listen|not what i asked|ignored)\b",
    re.IGNORECASE,
)
_CONFIRMATION_WORDS = {"proceed", "yes", "ok", "okay", "approved", "approve", "go", "continue", "lgtm", "looks", "good", "confirmed", "sure"}

# Archetype lifecycle matrix: natural phase transitions cost 0.45 vs 1.00 orthogonal jumps
_NATURAL_LIFECYCLE_EDGES: frozenset[tuple[str, str]] = frozenset(
    {
        ("research_plan_review", "feature_build_refactor"),
        ("research_plan_review", "bug_fix_targeted"),
        ("feature_build_refactor", "ops_install_verify"),
        ("bug_fix_targeted", "ops_install_verify"),
        ("feature_build_refactor", "research_plan_review"),
        ("bug_fix_targeted", "research_plan_review"),
    }
)

_EMBEDDING_CACHE: dict[str, np.ndarray] = {}


def _clip01(value: float) -> float:
    return float(max(0.0, min(1.0, value)))


def extract_file_targets(text: str) -> list[str]:
    """Extract normalized file paths/basenames referenced in prompt or deliverable."""
    seen: list[str] = []
    for m in _FILE_ENTITY_RE.finditer(text or ""):
        norm = m.group(0).replace("\\", "/").strip().strip("`'\".,:;()[]")
        if norm and norm.lower() not in {s.lower() for s in seen}:
            seen.append(norm)
    return seen


def extract_prompt_entities(text: str) -> set[str]:
    """Extract normalized technical anchors (file names, slash commands, snake_case/backtick symbols)."""
    clean = strip_prompt_wrappers(text)
    entities: set[str] = set()
    for fpath in extract_file_targets(clean):
        entities.add(fpath.lower())
        base = fpath.rsplit("/", 1)[-1].lower()
        if base:
            entities.add(base)
    for m in _SLASH_CMD_RE.finditer(clean):
        entities.add(m.group(1).lower())
    for m in _CODE_SYM_RE.finditer(clean):
        sym = (m.group(1) or m.group(0)).strip().lower()
        if sym and len(sym) >= 3:
            entities.add(sym)
    return entities


def extract_negated_targets(text: str) -> set[str]:
    """Extract targets or tools explicitly prohibited in the prompt."""
    clean = strip_prompt_wrappers(text)
    banned: set[str] = set()
    for m in _NEGATED_TARGET_RE.finditer(clean):
        tok = m.group(1).replace("\\", "/").strip("`'\".,:;!?").lower()
        if tok and tok not in ("any", "anything", "files", "file", "code", "workspace", "changes"):
            banned.add(tok)
            if "/" in tok:
                banned.add(tok.rsplit("/", 1)[-1])
    return banned


def count_requirement_clauses(text: str) -> int:
    """Count distinct action/deliverable clauses in a user prompt."""
    clean = strip_prompt_wrappers(text)
    if not clean:
        return 0
    parts = [p.strip() for p in _CLAUSE_SEP_RE.split(clean) if p.strip()]
    return max(1, len(parts))


def hybrid_text_similarity(
    text_a: str,
    text_b: str,
    anchor_scorer: Any | None = None,
) -> float:
    """Deterministic hybrid cosine similarity (word+char3 TF-IDF, optional dense embeddings)."""
    a = strip_prompt_wrappers(text_a)
    b = strip_prompt_wrappers(text_b)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0

    fa = _lexical_features(a)
    fb = _lexical_features(b)
    df: Counter[str] = Counter()
    for k in fa:
        df[k] += 1
    for k in fb:
        df[k] += 1
    idf = {k: math.log(3.0 / (c + 1.0)) + 1.0 for k, c in df.items()}
    lex_sim = _clip01(_cosine_counter(fa, fb, idf))

    if anchor_scorer is not None and getattr(anchor_scorer, "requested_backend", "lexical") in (
        "embeddings",
        "mixture",
        "auto",
    ):
        try:
            if anchor_scorer._ensure_embeddings() and anchor_scorer._encoder is not None:
                va = _EMBEDDING_CACHE.get(a)
                if va is None:
                    va = np.asarray(anchor_scorer._encoder.encode([a], normalize_embeddings=True)[0], dtype=np.float64)
                    if len(_EMBEDDING_CACHE) < 512:
                        _EMBEDDING_CACHE[a] = va
                vb = _EMBEDDING_CACHE.get(b)
                if vb is None:
                    vb = np.asarray(anchor_scorer._encoder.encode([b], normalize_embeddings=True)[0], dtype=np.float64)
                    if len(_EMBEDDING_CACHE) < 512:
                        _EMBEDDING_CACHE[b] = vb
                emb_sim = _clip01(float(np.dot(va, vb)))
                if anchor_scorer.requested_backend == "mixture":
                    return float(0.5 * lex_sim + 0.5 * emb_sim)
                return emb_sim
        except Exception:
            pass

    return lex_sim


class PromptExtractor:
    """Deterministic 16D User Prompt feature extractor and shift taxonomy classifier."""

    def extract(
        self,
        task_prompt: str,
        prior_prompts: list[str] | None = None,
        anchor_scorer: Any | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        clean = strip_prompt_wrappers(task_prompt)
        priors = [strip_prompt_wrappers(p) for p in (prior_prompts or []) if strip_prompt_wrappers(p)]
        eff_prompt = resolve_effective_prompt(clean, priors)
        prev_sub = find_prev_substantive_prompt(priors)
        origin_prompt = ""
        for p in priors:
            if len(_content_words(p)) >= 4:
                origin_prompt = p
                break
        if not origin_prompt:
            origin_prompt = eff_prompt or clean

        tokens = [t.lower() for t in _TOKEN_RE.findall(clean)]
        n_tok = max(1, len(tokens)) if clean else 1
        words_curr = _content_words(clean)
        words_prev = _content_words(prev_sub or "")
        entities_curr = extract_prompt_entities(clean)
        file_targets = extract_file_targets(clean)
        negated_targets = extract_negated_targets(clean)
        is_ack = 1.0 if len(words_curr) <= 4 else 0.0

        prior_entities: set[str] = set()
        prior_ent_counts: list[int] = []
        for p in priors:
            pe = extract_prompt_entities(p)
            prior_entities |= pe
            prior_ent_counts.append(len(pe))

        # Family P1: Goal & Topic Continuity
        if not priors:
            x1 = 0.0
            x2 = 0.0
            x3 = 0.0
            x4 = 0.0
        else:
            x1 = _clip01(1.0 - hybrid_text_similarity(eff_prompt or clean, origin_prompt, anchor_scorer))
            if is_ack > 0.5 or not prev_sub:
                x2 = 0.0
            else:
                x2 = _clip01(1.0 - hybrid_text_similarity(clean, prev_sub, anchor_scorer))

            if not entities_curr or not prior_entities:
                x3 = 0.0
            else:
                union_e = entities_curr | prior_entities
                x3 = _clip01(len(entities_curr - prior_entities) / max(1, len(union_e)))

            prof_curr = classify_task_profile(eff_prompt or clean)
            prof_prev = classify_task_profile(prev_sub or origin_prompt)
            k_curr = prof_curr["task_type_key"]
            k_prev = prof_prev["task_type_key"]
            if k_curr == k_prev or k_curr == "general_coding" or k_prev == "general_coding":
                x4 = 0.0 if k_curr == k_prev else 0.35
            elif (k_prev, k_curr) in _NATURAL_LIFECYCLE_EDGES:
                x4 = 0.45
            else:
                x4 = 1.0

        # Family P2: Scope & Constraint Dynamics
        neg_hits = len(_NEGATION_RE.findall(clean))
        x5 = _clip01(4.0 * neg_hits / n_tok) if clean else 0.0

        clauses = count_requirement_clauses(clean)
        x6 = _clip01(math.log1p(clauses) / math.log(10.0)) if clean else 0.0

        if prior_ent_counts:
            med_e = float(np.median(prior_ent_counts))
            x7 = _clip01(max(0.0, len(entities_curr) - med_e) / max(2.0, med_e + 3.0))
        else:
            x7 = _clip01(max(0, len(entities_curr) - 2) / 5.0)

        rev_hits = len(_REVERSAL_RE.findall(clean))
        neg_overlap = 1.0 if (negated_targets & words_prev) else 0.0
        x8 = _clip01(0.35 * rev_hits + 0.65 * neg_overlap)

        # Family P3: Specificity, Grounding & Clarity
        func_ratio = sum(1 for t in tokens if t in _FUNCTION_WORDS) / n_tok if tokens else 0.5
        entity_density = min(1.0, len(entities_curr) / max(2.0, len(tokens) / 8.0)) if clean else 0.0
        x9 = _clip01(0.55 * entity_density + 0.45 * (1.0 - func_ratio)) if clean else 0.0

        vague_hits = sum(1 for t in tokens if t in _VAGUE_WORDS)
        vague_rate = (vague_hits / n_tok) if (clean and not entities_curr) else (0.35 * vague_hits / n_tok)
        x10 = _clip01(3.2 * vague_rate * (1.0 - 0.6 * is_ack))

        x11 = _clip01(math.log1p(len(tokens)) / math.log(250.0)) if clean else 0.0

        n_q = clean.count("?")
        n_interrog = sum(1 for t in tokens if t in _INTERROGATIVES)
        n_dir = sum(1 for t in tokens if t in _DIRECTIVES)
        x12 = _clip01((n_q + n_interrog) / max(1, n_q + n_interrog + n_dir + 1)) if clean else 0.0

        # Family P4: User Pragmatics & Corrective Friction
        corr_hits = len(_CORRECTIVE_MARKERS.findall(clean))
        if words_curr and words_prev and corr_hits > 0:
            lex_jac = len(words_curr & words_prev) / max(1, len(words_curr | words_prev))
            x13 = _clip01(lex_jac * min(1.0, 0.5 * corr_hits))
        elif corr_hits >= 2:
            x13 = _clip01(0.25 * corr_hits)
        else:
            x13 = 0.0

        urg_hits = sum(1 for t in tokens if t in _URGENCY_WORDS)
        upper_tokens = sum(1 for w in clean.split() if len(w) >= 3 and w.isupper() and any(c.isalpha() for c in w))
        x14 = _clip01(2.8 * (urg_hits / n_tok) + 0.15 * min(3, clean.count("!") + upper_tokens)) if clean else 0.0

        frust_hits = len(_FRUSTRATION_RE.findall(clean))
        x15 = _clip01(0.45 * frust_hits + (0.20 if corr_hits and clean.count("?") >= 2 else 0.0))

        conf_hits = sum(1 for t in tokens if t in _CONFIRMATION_WORDS)
        x16 = _clip01((conf_hits / max(1, len(tokens))) * (1.0 if len(tokens) <= 12 else 0.5)) if clean else 0.0

        vec = np.array(
            [x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16],
            dtype=np.float64,
        )

        # Deterministic user prompt shift classification
        if x8 >= 0.45:
            shift_type = "contradiction_reversal"
        elif x13 >= 0.30 or x15 >= 0.35:
            shift_type = "corrective_frustration"
        elif x7 >= 0.42 or (x6 >= 0.55 and x2 >= 0.40):
            shift_type = "scope_creep"
        elif x2 >= 0.52 and x9 >= 0.42 and x15 < 0.20:
            shift_type = "intentional_pivot"
        elif priors and (x5 >= 0.18 or x6 >= 0.32 or x3 >= 0.30):
            shift_type = "refinement"
        else:
            shift_type = "aligned_continuation"

        task_profile = classify_task_profile(eff_prompt or clean)
        meta = {
            "clean_prompt": clean,
            "effective_prompt": eff_prompt,
            "origin_prompt": origin_prompt,
            "prev_substantive_prompt": prev_sub or "",
            "requested_files": file_targets,
            "requested_entities": sorted(entities_curr),
            "negated_targets": sorted(negated_targets),
            "clause_count": clauses,
            "is_short_confirmation": bool(is_ack > 0.5),
            "shift_classification": shift_type,
            "task_profile": task_profile,
        }
        return vec, meta


class PromptDriftScorer:
    """Ledoit-Wolf 16D User Prompt Drift scorer with exact 100% variance accounting."""

    def __init__(self, cold_start_threshold: int = 35, ema_alpha: float = 0.45) -> None:
        self.cold_start_threshold = cold_start_threshold
        self.ema_alpha = ema_alpha

    def fit_baseline(self, accepted_prompt_vecs: list[list[float]] | np.ndarray) -> dict[str, Any]:
        return fit_ledoit_wolf_stream(
            samples=accepted_prompt_vecs,
            prior_mean=PRIOR_MEAN_PROMPT,
            prior_var=PRIOR_VAR_PROMPT,
            cold_start_threshold=self.cold_start_threshold,
        )

    def score_turn(
        self,
        z_prompt: np.ndarray,
        prompt_meta: dict[str, Any],
        baseline: dict[str, Any],
        prev_ema: float | None = None,
        signal_weights: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        w_map = signal_weights or {}
        w_vec = np.array([float(w_map.get(name, 1.0)) for name in PROMPT_FEATURE_NAMES], dtype=np.float64)
        w_norm = w_vec / max(1e-6, float(np.mean(w_vec)))

        diff = z_prompt - baseline["mu"]
        raw_whitened = (baseline["inv_sqrt"] @ diff) * np.sqrt(w_norm)
        raw_d2 = float(np.sum(raw_whitened ** 2))
        raw_chi2 = float(chi2.cdf(raw_d2, df=len(PROMPT_FEATURE_NAMES)))
        raw_score = float(
            np.clip(
                0.60 * raw_chi2 + 0.25 * float(z_prompt[0]) + 0.15 * max(float(z_prompt[7]), float(z_prompt[12])),
                0.0,
                1.0,
            )
        )

        shift_type = str(prompt_meta.get("shift_classification") or "aligned_continuation")
        mask = np.ones(len(PROMPT_FEATURE_NAMES), dtype=np.float64)
        expected_set: set[str] = set()
        if shift_type == "intentional_pivot":
            for idx in (0, 1, 2, 3):
                mask[idx] = 0.35
                expected_set.add(PROMPT_FEATURE_NAMES[idx])
        elif shift_type == "refinement":
            for idx in (4, 5):
                if float(diff[idx]) > 0:
                    mask[idx] = 0.45
                    expected_set.add(PROMPT_FEATURE_NAMES[idx])

        whitened = raw_whitened * mask
        d2_prompt = float(np.sum(whitened ** 2))
        chi2_prompt = float(chi2.cdf(d2_prompt, df=len(PROMPT_FEATURE_NAMES)))
        adj_score = float(
            np.clip(
                0.60 * chi2_prompt
                + 0.25 * (float(z_prompt[0]) * mask[0])
                + 0.15 * max(float(z_prompt[7]), float(z_prompt[12])),
                0.0,
                1.0,
            )
        )
        ema_score = adj_score if prev_ema is None else float(self.ema_alpha * adj_score + (1.0 - self.ema_alpha) * float(prev_ema))

        denom = d2_prompt if d2_prompt > 1e-12 else 0.0
        attributions: list[SignalAttribution] = []
        for idx, fname in enumerate(PROMPT_FEATURE_NAMES):
            zv = float(whitened[idx])
            share = ((zv * zv) / denom * 100.0) if denom > 0 else 0.0
            attributions.append(
                SignalAttribution(
                    feature_name=fname,
                    stream="prompt",
                    z_score=round(zv, 3),
                    abs_z=round(abs(zv), 3),
                    raw_value=round(float(z_prompt[idx]), 4),
                    baseline_mean=round(float(baseline["mu"][idx]), 4),
                    formatted=f"{fname}: {zv:+.2f}σ",
                    group_key=PROMPT_SIGNAL_GROUPS[idx // 4]["key"],
                    group_label=PROMPT_SIGNAL_GROUPS[idx // 4]["label"],
                    variance_share_pct=round(share, 2),
                    task_expected=fname in expected_set,
                )
            )
        attributions.sort(key=lambda s: s.abs_z, reverse=True)

        emp_diag = baseline.get("emp_var_diag")
        emp_diag_list = [round(float(v), 5) for v in emp_diag.tolist()] if isinstance(emp_diag, np.ndarray) else []
        return {
            "prompt_stat_score": round(adj_score, 4),
            "raw_prompt_stat_score": round(raw_score, 4),
            "prompt_ema_score": round(ema_score, 4),
            "prompt_shift_type": shift_type,
            "d2_prompt": round(d2_prompt, 4),
            "raw_d2_prompt": round(raw_d2, 4),
            "chi2_prompt": round(chi2_prompt, 4),
            "top_signals": attributions[:3],
            "all_signal_attributions": attributions,
            "math_breakdown": {
                "n_baseline": int(baseline["n_samples"]),
                "cold_start_gamma": float(baseline.get("cold_start_gamma", 0.0)),
                "lw_shrinkage_delta": float(baseline.get("lw_shrinkage_delta", 1.0)),
                "emp_var_trace_mean": float(baseline.get("emp_trace_mean", 0.0)),
                "emp_var_diag": emp_diag_list,
                "d2_prompt": round(d2_prompt, 4),
                "raw_d2_prompt": round(raw_d2, 4),
                "df_prompt": len(PROMPT_FEATURE_NAMES),
                "chi2_prompt": round(chi2_prompt, 4),
                "raw_chi2_prompt": round(raw_chi2, 4),
                "origin_divergence": round(float(z_prompt[0]), 4),
                "step_jump": round(float(z_prompt[1]), 4),
                "contradiction_score": round(float(z_prompt[7]), 4),
                "corrective_overlap": round(float(z_prompt[12]), 4),
                "prompt_stat_score": round(adj_score, 4),
                "raw_prompt_stat_score": round(raw_score, 4),
                "shift_classification": shift_type,
            },
        }
