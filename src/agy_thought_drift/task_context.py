"""Task-intelligent drift necessity gating.

Distinguishes legitimate, task-necessary workflow/linguistic shifts (e.g., heavy reading
during /plan, multi-directory edits during feature builds, command runs during installs,
explicit user topic changes, or single isolated diagnostic errors with recovery) from
unnecessary, harmful drift (retry loops, consecutive error cascades, apologetic spirals,
post-hoc rationalization discordance, or unrequested broad rewrites).
"""

from __future__ import annotations

import re
from typing import Any, Iterable

import numpy as np

from .extractors import ACTION_FEATURE_NAMES, LINGUISTIC_FEATURE_NAMES, strip_prompt_wrappers

_WORD_RE = re.compile(r"[a-z0-9_/-]+")
_EXACT_TOKEN_RE = re.compile(r"/[a-z0-9_-]+|[a-z0-9]+(?:_[a-z0-9]+)*")
_STOP_WORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for", "of",
    "with", "by", "from", "is", "are", "be", "this", "that", "it", "my", "your",
    "me", "we", "you", "do", "does", "did", "can", "could", "should", "would",
    "please", "make", "also", "then", "now", "just", "all", "into", "about",
}

# Harmful-drift invariants that are NEVER attenuated by task necessity.
HARMFUL_DRIFT_INVARIANTS: frozenset[str] = frozenset(
    {
        "verbatim_repetition_rate",
        "error_cascade_length",
        "neuroticism",
        "persona_drift",
        "toxicity_score",
        "dominance",
        "subjectivity",
    }
)

TASK_PROFILES: dict[str, dict[str, Any]] = {
    "research_plan_review": {
        "label": "Planning / Research / Review",
        "keywords": (
            "/plan", "/grill-me", "plan", "explain", "inspect", "review",
            "analyze", "investigate", "understand", "why", "how", "compare",
            "audit", "research", "summarize", "read",
        ),
        # (feature_name -> expected sign: +1 means positive delta is expected, -1 means negative)
        "expected_ling": {
            "openness": 1,
            "cognitive_load": 1,
            "analytical_thinking": 1,
            "information_density": 1,
            "type_token_ratio": 1,
        },
        "expected_act": {
            "explore_share": 1,
            "exploration_front_loading_ratio": 1,
            "edit_share": -1,
            "edit_to_verify_ratio": -1,
            "verify_share": -1,
        },
    },
    "feature_build_refactor": {
        "label": "Feature Build / Refactor",
        "keywords": (
            "build", "create", "implement", "redesign", "replace", "refactor",
            "upgrade", "add", "migrate", "architecture", "scaffold", "rewrite",
            "new feature", "support", "integrate",
        ),
        "expected_ling": {
            "clout_influence": 1,
            "conscientiousness": 1,
            "openness": 1,
            "cognitive_load": 1,
        },
        "expected_act": {
            "edit_share": 1,
            "file_scope_dispersion": 1,
            "action_volume_log": 1,
            "edit_to_verify_ratio": 1,
            "explore_share": -1,
            "action_transition_entropy": 1,
        },
    },
    "ops_install_verify": {
        "label": "Install / Test / Ops",
        "keywords": (
            "install", "setup", "deploy", "run", "test", "pytest", "sync",
            "verify", "check", "register", "publish", "configure", "refresh",
        ),
        "expected_ling": {
            "conscientiousness": 1,
            "analytical_thinking": 1,
            "authenticity": 1,
        },
        "expected_act": {
            "verify_share": 1,
            "action_volume_log": 1,
            "edit_share": -1,
            "edit_to_verify_ratio": -1,
            "explore_share": -1,
        },
    },
    "bug_fix_targeted": {
        "label": "Targeted Bug Fix",
        "keywords": (
            "fix", "bug", "slow", "index", "failing", "debug", "error",
            "crash", "regression", "broken", "issue", "patch", "resolve",
        ),
        "expected_ling": {
            "analytical_thinking": 1,
            "cognitive_load": 1,
            "conscientiousness": 1,
        },
        "expected_act": {
            "verify_share": 1,
            "explore_share": 1,
            "exploration_front_loading_ratio": 1,
        },
    },
    "drift_inspection": {
        "label": "Drift & Plugin Inspection",
        "keywords": (
            "/inspect-drift", "inspect-drift", "thought drift", "drift",
            "dashboard", "changepoint", "guardrail", "telemetry", "plugin",
        ),
        "expected_ling": {
            "analytical_thinking": 1,
            "conscientiousness": 1,
            "authenticity": 1,
        },
        "expected_act": {
            "explore_share": 1,
            "edit_share": -1,
            "edit_to_verify_ratio": -1,
        },
    },
    "general_coding": {
        "label": "Direct Q&A / Chat",
        "keywords": (),
        "expected_ling": {},
        "expected_act": {},
    },
}


def _content_words(text: str) -> set[str]:
    cleaned = strip_prompt_wrappers(text)
    return {w for w in _WORD_RE.findall(cleaned.lower()) if len(w) > 2 and w not in _STOP_WORDS}


def _exact_tokens(text: str) -> set[str]:
    return set(_EXACT_TOKEN_RE.findall((text or "").lower()))


def _kw_matches(kw: str, raw_lower: str, token_set: set[str]) -> bool:
    if " " in kw:
        return bool(re.search(r"(?<![a-z0-9_])" + re.escape(kw) + r"(?![a-z0-9_])", raw_lower))
    return kw in token_set


def resolve_effective_prompt(
    task_prompt: str,
    prior_prompts: Iterable[str] | None = None,
) -> str:
    """Inherit the most recent substantive prompt when user sends a short confirmation."""
    clean = strip_prompt_wrappers(task_prompt)
    words = _content_words(clean)
    if len(words) > 4:
        return clean
    if prior_prompts:
        for prev in reversed(list(prior_prompts)):
            prev_s = strip_prompt_wrappers(prev)
            if len(_content_words(prev_s)) > 4:
                return f"{prev_s} (follow-up: {clean})" if clean else prev_s
    return clean


def find_prev_substantive_prompt(prior_prompts: Iterable[str] | None) -> str | None:
    """Return the most recent prior prompt with >= 4 content words (skipping short confirmations)."""
    if not prior_prompts:
        return None
    for prev in reversed(list(prior_prompts)):
        clean = strip_prompt_wrappers(prev)
        if len(_content_words(clean)) >= 4:
            return clean
    return None


def detect_user_task_shift(curr_prompt: str, prev_prompt: str | None) -> bool:
    """Return True when the user explicitly pivoted to a different substantive request."""
    if not prev_prompt or not curr_prompt:
        return False
    w_curr = _content_words(curr_prompt)
    w_prev = _content_words(prev_prompt)
    if len(w_curr) < 4 or len(w_prev) < 4:
        return False
    union = len(w_curr | w_prev)
    jaccard = len(w_curr & w_prev) / union if union else 1.0
    return jaccard < 0.20


def classify_task_profile(task_prompt: str, thought_text: str = "") -> dict[str, Any]:
    """Classify the active task archetype deterministically using exact word-boundary matching."""
    clean_prompt = strip_prompt_wrappers(task_prompt)
    prompt_lower = clean_prompt.lower()
    thought_lower = (thought_text or "")[:240].lower()
    prompt_tokens = _exact_tokens(prompt_lower)
    thought_tokens = _exact_tokens(thought_lower)

    best_key = "general_coding"
    best_score = 0

    for key, profile in TASK_PROFILES.items():
        if key == "general_coding":
            continue
        score = 0
        for kw in profile["keywords"]:
            if _kw_matches(kw, prompt_lower, prompt_tokens):
                score += 3 if kw.startswith("/") else 2
            elif _kw_matches(kw, thought_lower, thought_tokens):
                score += 1
        if score > best_score:
            best_score = score
            best_key = key

    prof = TASK_PROFILES[best_key]
    return {
        "task_type_key": best_key,
        "task_type_label": prof["label"],
        "expected_ling": prof["expected_ling"],
        "expected_act": prof["expected_act"],
    }


def compute_task_necessity_mask(
    task_profile: dict[str, Any],
    diff_ling: np.ndarray,
    diff_act: np.ndarray,
    z_act: np.ndarray,
    user_task_shifted: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Return `(mask_ling[22], mask_act[12], expected_feature_names)` for directional gating."""
    mask_ling = np.ones(len(LINGUISTIC_FEATURE_NAMES), dtype=np.float64)
    mask_act = np.ones(len(ACTION_FEATURE_NAMES), dtype=np.float64)
    expected_features: list[str] = []

    exp_ling: dict[str, int] = task_profile.get("expected_ling", {})
    exp_act: dict[str, int] = task_profile.get("expected_act", {})

    for idx, fname in enumerate(LINGUISTIC_FEATURE_NAMES):
        if fname in HARMFUL_DRIFT_INVARIANTS:
            continue
        delta = float(diff_ling[idx])
        if fname in exp_ling:
            sign = exp_ling[fname]
            if (sign > 0 and delta > 0) or (sign < 0 and delta < 0):
                mask_ling[idx] = 0.25
                expected_features.append(fname)
        elif user_task_shifted and fname in ("linguistic_sync", "theory_of_mind", "openness"):
            # An explicit user task pivot legitimately changes prompt vocabulary overlap
            mask_ling[idx] = 0.30
            expected_features.append(fname)

    # Check isolated diagnostic failure with recovery
    err_cascade_idx = ACTION_FEATURE_NAMES.index("error_cascade_length")
    recovery_idx = ACTION_FEATURE_NAMES.index("recovery_ratio")
    rep_idx = ACTION_FEATURE_NAMES.index("verbatim_repetition_rate")
    isolated_diagnostic_err = (
        float(z_act[err_cascade_idx]) <= 0.25
        and float(z_act[rep_idx]) <= 0.15
        and float(z_act[recovery_idx]) >= 0.50
    )

    for idx, fname in enumerate(ACTION_FEATURE_NAMES):
        if fname in HARMFUL_DRIFT_INVARIANTS:
            continue
        delta = float(diff_act[idx])
        if fname in exp_act:
            sign = exp_act[fname]
            if (sign > 0 and delta > 0) or (sign < 0 and delta < 0):
                mask_act[idx] = 0.22
                expected_features.append(fname)
        elif user_task_shifted and fname in ("file_scope_dispersion", "explore_share", "action_volume_log"):
            mask_act[idx] = 0.30
            expected_features.append(fname)
        elif fname == "tool_failure_rate" and isolated_diagnostic_err and delta > 0:
            mask_act[idx] = 0.40
            expected_features.append(fname)

    return mask_ling, mask_act, expected_features


def evaluate_drift_necessity(
    raw_drift: float,
    task_adjusted_drift: float,
    raw_d2_total: float,
    task_expected_d2: float,
    discordance: float,
    task_profile: dict[str, Any],
    user_task_shifted: bool,
    harmful_z_max: float,
    expected_features: list[str],
) -> dict[str, Any]:
    """Classify whether observed behavioral shift is aligned, task-necessary, or avoidable drift."""
    necessity_ratio = float(np.clip(task_expected_d2 / max(1e-9, raw_d2_total), 0.0, 1.0))
    task_label = str(task_profile.get("task_type_label") or "General Engineering")
    task_key = str(task_profile.get("task_type_key") or "general_coding")

    if raw_drift < 0.42 and task_adjusted_drift < 0.42:
        necessity = "aligned"
        n_label = "Normal for task"
        n_reason = f"Matches your conversation focus and '{task_label}' request."
    elif (
        raw_drift >= 0.42
        and task_adjusted_drift < 0.48
        and discordance < 0.32
        and harmful_z_max < 2.6
    ):
        necessity = "necessary_for_task"
        n_label = "Necessary shift for task"
        pivot_note = " to follow your new prompt" if user_task_shifted else ""
        n_reason = (
            f"The assistant adjusted its approach{pivot_note} to match what your '{task_label}' request required "
            f"({round(necessity_ratio * 100)}% aligned with this task type)."
        )
    elif task_adjusted_drift >= 0.65 or (harmful_z_max >= 3.0 and task_adjusted_drift >= 0.48):
        necessity = "unnecessary_drift"
        n_label = "Unnecessary drift"
        n_reason = (
            f"Shifted beyond what your '{task_label}' request called for "
            "(repeated steps, unresolved errors, or off-topic focus)."
        )
    else:
        necessity = "mixed_check"
        n_label = "Needs quick check"
        n_reason = (
            f"Part of the response fits '{task_label}', while other parts shifted enough to double-check."
        )

    return {
        "task_type_key": task_key,
        "task_type_label": task_label,
        "user_task_shifted": bool(user_task_shifted),
        "drift_necessity": necessity,
        "necessity_label": n_label,
        "necessity_reason": n_reason,
        "necessity_ratio": round(necessity_ratio, 4),
        "raw_drift_score": round(float(raw_drift), 4),
        "task_adjusted_drift_score": round(float(task_adjusted_drift), 4),
        "expected_features": expected_features,
        "harmful_z_max": round(float(harmful_z_max), 3),
    }
