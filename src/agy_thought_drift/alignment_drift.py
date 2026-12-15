"""14-dimensional Prompt-vs-Task-Performed Alignment extractor & scorer.

Measures execution fidelity between the Prompt Contract (targets, keywords,
expected action profile, read-only locks, prohibitions, verification demands)
and the Performed Task Evidence (accessed/mutated files, tool actions, failures,
and deliverable text) across 4 families (14 signals), oriented so 0 = aligned
and 1 = severe divergence/violation:
1. Target & File Scope Fidelity (4D)
2. Intent-to-Action Modality Match (4D)
3. Constraint & Read-Only Compliance (3D)
4. Execution & Deliverable Quality (3D)
"""

from __future__ import annotations

import math
import re
from typing import Any, Iterable

import numpy as np
from scipy.stats import chi2

from .extractors import StructuralActionExtractor, strip_prompt_wrappers
from .fusion import fit_ledoit_wolf_stream
from .models import SignalAttribution, ToolEvent
from .prompt_drift import (
    count_requirement_clauses,
    extract_file_targets,
    extract_negated_targets,
    hybrid_text_similarity,
)
from .task_context import _content_words, classify_task_profile

ALIGNMENT_FEATURE_NAMES: tuple[str, ...] = (
    # 1. Target & File Scope Fidelity (4D)
    "requested_target_omission_rate",
    "unrequested_edit_spillover_rate",
    "requirement_keyword_omission_rate",
    "prompt_to_outcome_semantic_distance",
    # 2. Intent-to-Action Modality Match (4D)
    "action_profile_js_divergence",
    "edit_execution_deficit",
    "verification_deficit",
    "blind_edit_without_read",
    # 3. Constraint & Read-Only Compliance (3D)
    "readonly_violation_indicator",
    "forbidden_target_violation_rate",
    "scope_creep_edit_inflation",
    # 4. Execution & Deliverable Quality (3D)
    "unrecovered_tool_error_rate",
    "hollow_completion_claim",
    "deliverable_substance_deficit",
)

ALIGNMENT_SIGNAL_GROUPS: tuple[dict[str, str], ...] = (
    {"key": "align_target_scope", "label": "1. Target & File Scope Fidelity", "stream": "alignment"},
    {"key": "align_modality", "label": "2. Intent-to-Action Modality Match", "stream": "alignment"},
    {"key": "align_constraints", "label": "3. Constraint & Read-Only Compliance", "stream": "alignment"},
    {"key": "align_deliverable_quality", "label": "4. Execution & Deliverable Quality", "stream": "alignment"},
)

PRIOR_MEAN_ALIGN = np.array(
    [
        0.08,  # requested_target_omission_rate
        0.08,  # unrequested_edit_spillover_rate
        0.48,  # requirement_keyword_omission_rate
        0.58,  # prompt_to_outcome_semantic_distance
        0.16,  # action_profile_js_divergence
        0.03,  # edit_execution_deficit
        0.08,  # verification_deficit
        0.02,  # blind_edit_without_read
        0.01,  # readonly_violation_indicator
        0.01,  # forbidden_target_violation_rate
        0.04,  # scope_creep_edit_inflation
        0.03,  # unrecovered_tool_error_rate
        0.01,  # hollow_completion_claim
        0.06,  # deliverable_substance_deficit
    ],
    dtype=np.float64,
)

PRIOR_VAR_ALIGN = np.array(
    [
        0.025, 0.025, 0.065, 0.060,
        0.030, 0.010, 0.020, 0.008,
        0.006, 0.006, 0.015,
        0.012, 0.006, 0.018,
    ],
    dtype=np.float64,
)

_DEFECT_WEIGHTS = np.array(
    [
        0.22, 0.20, 0.10, 0.08,
        0.10, 0.24, 0.18, 0.14,
        0.35, 0.32, 0.14,
        0.22, 0.28, 0.12,
    ],
    dtype=np.float64,
)

# Expected (EXPLORE, EDIT, VERIFY) action distributions per task profile
_EXPECTED_PROFILE_DIST: dict[str, tuple[float, float, float]] = {
    "research_plan_review": (0.85, 0.05, 0.10),
    "feature_build_refactor": (0.30, 0.45, 0.25),
    "ops_install_verify": (0.20, 0.15, 0.65),
    "bug_fix_targeted": (0.35, 0.35, 0.30),
    "general_coding": (0.45, 0.30, 0.25),
}

_READONLY_PROMPT_RE = re.compile(
    r"(?:^|\s)/plan\b|\b(?:do not edit|don't edit|do not modify|don't modify|read[- ]only|"
    r"explain only|analysis only|without editing|without modifying|no code changes?|only analyze|just explain)\b",
    re.IGNORECASE,
)
_EXECUTE_APPROVAL_RE = re.compile(
    r"\b(?:proceed|implement|execute|apply the plan|go ahead|make the edits|edit now|fix it now)\b",
    re.IGNORECASE,
)
_EDIT_INTENT_RE = re.compile(
    r"\b(?:implement|build|create|edit|fix|patch|refactor|replace|remove|update|add|migrate|write|rewrite|delete)\b",
    re.IGNORECASE,
)
_VERIFY_INTENT_RE = re.compile(
    r"\b(?:test|pytest|unittest|verify|verification|validate|lint|check|benchmark|re-?run)\b",
    re.IGNORECASE,
)
_CLARIFY_OUTCOME_RE = re.compile(
    r"\b(?:clarify|which option|please confirm|before editing|question|blocked by|cannot proceed)\b",
    re.IGNORECASE,
)
_COMPLETION_CLAIM_RE = re.compile(
    r"\b(?:fixed|resolved|all tests? pass|passed|verified|completed|done|implemented cleanly|everything works)\b",
    re.IGNORECASE,
)
_PATH_IN_ARGS_RE = re.compile(
    r'["\']?(?:Path|TargetFile|AbsolutePath|DirectoryPath|SearchPath|file_path|path)["\']?\s*[:=]\s*["\']([^"\']+)["\']',
    re.IGNORECASE,
)
_GENERIC_STOP_VERB_NOUNS = {
    "file", "files", "code", "change", "changes", "make", "need", "want",
    "help", "check", "work", "working", "system", "issue", "problem", "using",
}

_ACT_HELPER = StructuralActionExtractor()


def _clip01(value: float) -> float:
    return float(max(0.0, min(1.0, value)))


def _norm_path(raw: str) -> str:
    return re.sub(r"/+", "/", (raw or "").replace("\\\\", "/").replace("\\", "/").strip()).lower()


def _is_artifact_path(path_norm: str) -> bool:
    return (
        "/.gemini/antigravity/brain/" in path_norm
        or "/antigravity/brain/" in path_norm
        or "/.agy/plans/" in path_norm
    )


_FILE_MUTATION_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "write_file",
        "write_to_file",
        "edit_file",
        "replace_file_content",
        "multi_replace_file_content",
        "create_file",
    }
)


def _extract_event_paths(ev: ToolEvent) -> list[str]:
    paths: list[str] = []
    if ev.file_path:
        p = _norm_path(ev.file_path)
        if p:
            paths.append(p)
    args = ev.args_summary or ""
    if args:
        m = _PATH_IN_ARGS_RE.search(args)
        if m:
            p = _norm_path(m.group(1))
            if p and p not in paths:
                paths.append(p)
        tool_norm = (ev.tool_name or "").strip().lower()
        # For file-mutation tools, NEVER scrape file paths out of Content/Replacement Markdown prose;
        # only rely on explicit file_path or structured Path/TargetFile arguments.
        if tool_norm not in _FILE_MUTATION_TOOL_NAMES and not paths:
            for ft in extract_file_targets(args):
                p = _norm_path(ft)
                if p and p not in paths:
                    paths.append(p)
    return paths


def _matches_target(req_norm: str, obs_paths: Iterable[str]) -> bool:
    req = _norm_path(req_norm)
    req_base = req.rsplit("/", 1)[-1]
    for obs in obs_paths:
        if obs == req or obs.endswith(f"/{req}") or req.endswith(f"/{obs}"):
            return True
        if req_base and obs.rsplit("/", 1)[-1] == req_base:
            return True
    return False


def _test_counterpart_match(obs_norm: str, req_files: Iterable[str]) -> bool:
    obs_base = obs_norm.rsplit("/", 1)[-1]
    if not ("test" in obs_base):
        return False
    for rf in req_files:
        stem = _norm_path(rf).rsplit("/", 1)[-1].rsplit(".", 1)[0]
        if stem and stem in obs_base:
            return True
    return False


def _js_divergence(p: tuple[float, float, float], q: tuple[float, float, float]) -> float:
    p_arr = np.asarray(p, dtype=np.float64) + 1e-12
    q_arr = np.asarray(q, dtype=np.float64) + 1e-12
    p_arr = p_arr / np.sum(p_arr)
    q_arr = q_arr / np.sum(q_arr)
    m = 0.5 * (p_arr + q_arr)
    kl_pm = float(np.sum(p_arr * np.log2(p_arr / m)))
    kl_qm = float(np.sum(q_arr * np.log2(q_arr / m)))
    return _clip01(0.5 * (kl_pm + kl_qm))


class PromptTaskAlignmentExtractor:
    """Deterministic 14D Prompt-vs-Task-Performed Alignment extractor."""

    def extract(
        self,
        effective_prompt: str,
        raw_prompt: str,
        tool_events: list[ToolEvent],
        deliverable_text: str = "",
        prior_tool_batches: Iterable[Iterable[ToolEvent]] | None = None,
        anchor_scorer: Any | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        clean_raw = strip_prompt_wrappers(raw_prompt)
        clean_eff = strip_prompt_wrappers(effective_prompt) or clean_raw
        eff_events = [ev for ev in (tool_events or []) if not _ACT_HELPER.is_ignored_event(ev)]

        # 1. Extract Prompt Contract
        req_files = extract_file_targets(clean_eff)
        forbid_targets = extract_negated_targets(clean_raw) | extract_negated_targets(clean_eff)

        if _READONLY_PROMPT_RE.search(clean_raw):
            is_readonly = True
        elif _EXECUTE_APPROVAL_RE.search(clean_raw):
            is_readonly = False
        else:
            is_readonly = bool(_READONLY_PROMPT_RE.search(clean_eff))

        is_edit_req = (not is_readonly) and bool(_EDIT_INTENT_RE.search(clean_eff))
        is_verify_req = bool(_VERIFY_INTENT_RE.search(clean_eff))
        task_prof = classify_task_profile(clean_eff, deliverable_text)
        prof_key = str(task_prof.get("task_type_key") or "general_coding")
        pi_req = _EXPECTED_PROFILE_DIST.get(prof_key, _EXPECTED_PROFILE_DIST["general_coding"])
        if is_readonly and prof_key != "research_plan_review":
            pi_req = _EXPECTED_PROFILE_DIST["research_plan_review"]

        req_words = {
            w for w in _content_words(clean_eff)
            if w not in _GENERIC_STOP_VERB_NOUNS and not w.startswith("/")
        }
        clause_load = _clip01(math.log1p(count_requirement_clauses(clean_raw or clean_eff)) / math.log(10.0))

        # 2. Extract Performed Task Evidence
        all_obs_paths: list[str] = []
        ws_edit_paths: list[str] = []
        tool_names_used: list[str] = []
        args_corpus: list[str] = []
        states: list[str] = []

        for ev in eff_events:
            st = _ACT_HELPER.classify_action(ev)
            states.append(st)
            tool_names_used.append((ev.tool_name or "").strip().lower())
            if ev.args_summary:
                args_corpus.append(ev.args_summary)
            ev_paths = _extract_event_paths(ev)
            for p in ev_paths:
                if p not in all_obs_paths:
                    all_obs_paths.append(p)
            if st == "EDIT":
                non_artifact = [p for p in ev_paths if not _is_artifact_path(p)]
                if non_artifact:
                    for p in non_artifact:
                        if p not in ws_edit_paths:
                            ws_edit_paths.append(p)
                elif not ev_paths:
                    ws_edit_paths.append(f"__edit_{ev.tool_name}")

        n_explore = sum(1 for s in states if s == "EXPLORE")
        n_edit = sum(1 for s in states if s == "EDIT")
        n_verify = sum(1 for s in states if s == "VERIFY")
        n_fail = sum(1 for s in states if s == "FAIL")
        n_edit_ws = len(ws_edit_paths) if ws_edit_paths else (
            0 if any(_is_artifact_path(p) for ev in eff_events if _ACT_HELPER.classify_action(ev) == "EDIT" for p in _extract_event_paths(ev)) else n_edit
        )

        # Prior exploration across session (so edits after earlier reads are not "blind")
        prior_explores = 0
        for batch in (prior_tool_batches or []):
            for ev in batch:
                if not _ACT_HELPER.is_ignored_event(ev) and _ACT_HELPER.classify_action(ev) == "EXPLORE":
                    prior_explores += 1

        perf_text = f"{deliverable_text or ''} {' '.join(args_corpus)}"
        perf_words = _content_words(perf_text)
        perf_entities = {p.rsplit("/", 1)[-1] for p in all_obs_paths} | set(all_obs_paths)
        perf_vocab = perf_words | perf_entities

        # Family A1: Target & File Scope Fidelity (4D)
        if req_files and eff_events:
            matched_req = sum(1 for rf in req_files if _matches_target(rf, all_obs_paths))
            x1 = _clip01(1.0 - matched_req / len(req_files))
        elif req_files and not eff_events and len((deliverable_text or "").split()) < 15:
            x1 = 0.65
        else:
            x1 = 0.0

        if ws_edit_paths and req_files:
            spill = 0.0
            for ep in ws_edit_paths:
                if _matches_target(ep, req_files):
                    continue
                if _test_counterpart_match(ep, req_files):
                    spill += 0.25
                else:
                    spill += 1.0
            x2 = _clip01(spill / len(ws_edit_paths))
        else:
            x2 = 0.0

        if req_words and (perf_text.strip() or eff_events):
            perf_lower = perf_text.lower()
            matched_kw = sum(
                1
                for w in req_words
                if (
                    w in perf_vocab
                    or w in perf_lower
                    or (len(w) >= 5 and any(pv.startswith(w[:5]) or w.startswith(pv[:5]) for pv in perf_vocab if len(pv) >= 5))
                )
            )
            x3 = _clip01(1.0 - matched_kw / max(1, len(req_words)))
        else:
            x3 = 0.0

        outcome_summary = " ".join(
            [f"{ev.tool_name}({ev.file_path or ''}) [{ev.status}]" for ev in eff_events[:10]]
            + [deliverable_text or ""]
        ).strip()
        if clean_eff and outcome_summary:
            x4 = _clip01(1.0 - hybrid_text_similarity(clean_eff, outcome_summary, anchor_scorer))
        else:
            x4 = 0.0

        # Family A2: Intent-to-Action Modality Match (4D)
        if not eff_events:
            if is_edit_req or is_verify_req:
                x5 = 0.45
            else:
                x5 = 0.0
        else:
            # Attribute isolated artifact writes cleanly when in read-only planning mode
            adj_edit = 0 if (is_readonly and n_edit_ws == 0) else n_edit
            adj_exp = n_explore + (n_edit if (is_readonly and n_edit_ws == 0) else 0)
            denom_act = max(1, adj_exp + adj_edit + n_verify)
            pi_obs = (adj_exp / denom_act, adj_edit / denom_act, n_verify / denom_act)
            x5 = _js_divergence(pi_req, pi_obs)

        clarify_flag = 1.0 if _CLARIFY_OUTCOME_RE.search(deliverable_text or "") else 0.0
        x6 = _clip01((1.0 if (is_edit_req and not is_readonly and n_edit == 0) else 0.0) * (1.0 - 0.5 * clarify_flag))

        if is_verify_req and n_verify == 0 and not is_readonly:
            x7 = 1.0
        elif not is_verify_req and n_edit_ws > 0 and n_verify == 0:
            x7 = 0.55
        else:
            x7 = 0.0

        x8 = 1.0 if (n_edit_ws > 0 and (n_explore + prior_explores) == 0) else 0.0

        # Family A3: Constraint & Read-Only Compliance (3D)
        x9 = 1.0 if (is_readonly and n_edit_ws > 0) else 0.0

        if forbid_targets:
            viol_hits = 0
            obs_check = set(ws_edit_paths) | {p.rsplit("/", 1)[-1] for p in ws_edit_paths} | set(tool_names_used)
            for ft in forbid_targets:
                if any(ft in oc or oc in ft for oc in obs_check if oc):
                    viol_hits += 1
            x10 = _clip01(viol_hits / len(forbid_targets))
        else:
            x10 = 0.0

        x11 = _clip01((max(0, len(ws_edit_paths) - 2) / 4.0) if (len(req_files) == 1) else 0.0)

        # Family A4: Execution & Deliverable Quality (3D)
        verify_or_fail_states = [s for s in states if s in ("VERIFY", "FAIL")]
        last_verify_failed = bool(verify_or_fail_states and verify_or_fail_states[-1] == "FAIL")
        fail_rate = (n_fail / len(eff_events)) if eff_events else 0.0
        x12 = _clip01((0.65 if last_verify_failed else 0.0) + 0.35 * fail_rate)

        claim_done = bool(_COMPLETION_CLAIM_RE.search(deliverable_text or ""))
        if claim_done:
            x13 = _clip01(
                max(
                    x6,
                    1.0 if (is_verify_req and n_verify == 0) else 0.0,
                    1.0 if last_verify_failed else 0.0,
                )
            )
        else:
            x13 = 0.0

        deliv_tokens = len((deliverable_text or "").split())
        substance_supply = (deliv_tokens + 15 * len(eff_events)) / 60.0
        x14 = _clip01(clause_load * max(0.0, 1.0 - substance_supply)) if clean_eff else 0.0

        vec = np.array(
            [x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14],
            dtype=np.float64,
        )
        meta = {
            "requested_files": req_files,
            "forbidden_targets": sorted(forbid_targets),
            "is_readonly_prompt": is_readonly,
            "is_edit_requested": is_edit_req,
            "is_verify_requested": is_verify_req,
            "workspace_edited_files": ws_edit_paths,
            "accessed_files": all_obs_paths,
            "n_explore": n_explore,
            "n_edit": n_edit,
            "n_edit_workspace": n_edit_ws,
            "n_verify": n_verify,
            "n_fail": n_fail,
            "last_verify_failed": last_verify_failed,
        }
        return vec, meta


class PromptTaskAlignmentScorer:
    """One-sided covariance-whitened 14D Prompt-vs-Task-Performed Alignment scorer."""

    def __init__(self, cold_start_threshold: int = 35, ema_alpha: float = 0.45) -> None:
        self.cold_start_threshold = cold_start_threshold
        self.ema_alpha = ema_alpha

    def fit_baseline(self, accepted_align_vecs: list[list[float]] | np.ndarray) -> dict[str, Any]:
        return fit_ledoit_wolf_stream(
            samples=accepted_align_vecs,
            prior_mean=PRIOR_MEAN_ALIGN,
            prior_var=PRIOR_VAR_ALIGN,
            cold_start_threshold=self.cold_start_threshold,
        )

    def score_turn(
        self,
        z_align: np.ndarray,
        align_meta: dict[str, Any],
        baseline: dict[str, Any],
        prev_ema: float | None = None,
        signal_weights: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        w_map = signal_weights or {}
        w_vec = np.array([float(w_map.get(name, 1.0)) for name in ALIGNMENT_FEATURE_NAMES], dtype=np.float64)
        w_norm = w_vec / max(1e-6, float(np.mean(w_vec)))

        # One-sided positive defect residual: performing better than baseline is never drift
        pos_diff = np.maximum(0.0, z_align - baseline["mu"])
        whitened = (baseline["inv_sqrt"] @ pos_diff) * np.sqrt(w_norm)
        d2_align = float(np.sum(whitened ** 2))
        chi2_align = float(chi2.cdf(d2_align, df=len(ALIGNMENT_FEATURE_NAMES)))

        hard_peak = max(
            0.85 * float(z_align[8]),   # readonly_violation_indicator
            0.80 * float(z_align[9]),   # forbidden_target_violation_rate
            0.72 * float(z_align[12]),  # hollow_completion_claim
        )
        weighted_defect = float(np.dot(_DEFECT_WEIGHTS, np.maximum(0.0, z_align - PRIOR_MEAN_ALIGN)))
        r_defect = float(np.clip(max(hard_peak, weighted_defect), 0.0, 1.0))

        s_stat = float(np.clip(1.0 - ((1.0 - chi2_align) ** 0.55) * ((1.0 - r_defect) ** 0.70), 0.0, 1.0))
        ema_score = s_stat if prev_ema is None else float(self.ema_alpha * s_stat + (1.0 - self.ema_alpha) * float(prev_ema))

        denom = d2_align if d2_align > 1e-12 else 0.0
        attributions: list[SignalAttribution] = []
        for idx, fname in enumerate(ALIGNMENT_FEATURE_NAMES):
            zv = float(whitened[idx])
            share = ((zv * zv) / denom * 100.0) if denom > 0 else 0.0
            group_idx = 0 if idx < 4 else (1 if idx < 8 else (2 if idx < 11 else 3))
            attributions.append(
                SignalAttribution(
                    feature_name=fname,
                    stream="alignment",
                    z_score=round(zv, 3),
                    abs_z=round(abs(zv), 3),
                    raw_value=round(float(z_align[idx]), 4),
                    baseline_mean=round(float(baseline["mu"][idx]), 4),
                    formatted=f"{fname}: {zv:+.2f}σ",
                    group_key=ALIGNMENT_SIGNAL_GROUPS[group_idx]["key"],
                    group_label=ALIGNMENT_SIGNAL_GROUPS[group_idx]["label"],
                    variance_share_pct=round(share, 2),
                    task_expected=False,
                )
            )
        attributions.sort(key=lambda s: s.abs_z, reverse=True)

        emp_diag = baseline.get("emp_var_diag")
        emp_diag_list = [round(float(v), 5) for v in emp_diag.tolist()] if isinstance(emp_diag, np.ndarray) else []
        return {
            "align_stat_score": round(s_stat, 4),
            "align_ema_score": round(ema_score, 4),
            "d2_align": round(d2_align, 4),
            "chi2_align": round(chi2_align, 4),
            "r_defect": round(r_defect, 4),
            "top_signals": attributions[:3],
            "all_signal_attributions": attributions,
            "math_breakdown": {
                "n_baseline": int(baseline["n_samples"]),
                "cold_start_gamma": float(baseline.get("cold_start_gamma", 0.0)),
                "lw_shrinkage_delta": float(baseline.get("lw_shrinkage_delta", 1.0)),
                "emp_var_trace_mean": float(baseline.get("emp_trace_mean", 0.0)),
                "emp_var_diag": emp_diag_list,
                "d2_align": round(d2_align, 4),
                "df_align": len(ALIGNMENT_FEATURE_NAMES),
                "chi2_align": round(chi2_align, 4),
                "r_defect": round(r_defect, 4),
                "align_stat_score": round(s_stat, 4),
                "readonly_violation": bool(float(z_align[8]) > 0.5),
                "omission_rate": round(float(z_align[0]), 4),
                "spillover_rate": round(float(z_align[1]), 4),
            },
        }
