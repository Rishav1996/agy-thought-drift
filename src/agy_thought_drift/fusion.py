"""Unified 34D statistical drift scorer: Ledoit-Wolf, Chi2 CDF, Noisy-OR Discordance, Linear CKA.

Grounded in:
- Ledoit & Wolf (2004): Well-conditioned shrinkage covariance estimation.
- Kornblith et al. (2019): Linear Centered Kernel Alignment (CKA).
- Saigal (2026): 22-signal, 5-dimension Persona DNA linguistic representation.
- Nautilus Compass (2026): Contrastive behavioral anchor fusion & multiplicative signal weights.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import chi2
from sklearn.covariance import LedoitWolf

from .explainer import enrich_attributions
from .extractors import ACTION_FEATURE_NAMES, LINGUISTIC_FEATURE_NAMES
from .models import SignalAttribution
from .task_context import (
    HARMFUL_DRIFT_INVARIANTS,
    compute_task_necessity_mask,
    evaluate_drift_necessity,
)

# Cold-start diagonal reference priors grounded in clean coding-agent Persona DNA & BCM windows.
PRIOR_MEAN_LING = np.array(
    [
        0.64,  # analytical_thinking
        0.56,  # clout_influence
        0.62,  # authenticity
        0.54,  # emotional_tone
        0.52,  # openness
        0.64,  # conscientiousness
        0.44,  # extraversion
        0.56,  # agreeableness
        0.12,  # neuroticism
        0.14,  # sentiment
        0.24,  # valence
        -0.12, # arousal
        -0.42, # subjectivity (objective, code-grounded)
        0.02,  # toxicity_score
        0.72,  # type_token_ratio
        0.60,  # information_density
        0.40,  # cognitive_load
        0.08,  # persona_drift
        0.18,  # dominance
        0.38,  # linguistic_sync
        0.08,  # politeness
        0.32,  # theory_of_mind
    ],
    dtype=np.float64,
)

PRIOR_VAR_LING = np.array(
    [
        0.022, 0.022, 0.025, 0.020,
        0.022, 0.022, 0.025, 0.022, 0.015,
        0.035, 0.035, 0.045, 0.045, 0.008,
        0.020, 0.022, 0.025, 0.012,
        0.040, 0.045, 0.035, 0.040,
    ],
    dtype=np.float64,
)

PRIOR_MEAN_ACT = np.array(
    [
        0.42,  # exploration_front_loading_ratio (optimal [0.30, 0.50])
        0.22,  # edit_to_verify_ratio
        0.26,  # action_transition_entropy
        0.02,  # verbatim_repetition_rate
        0.02,  # error_cascade_length
        0.38,  # file_scope_dispersion
        0.03,  # tool_failure_rate
        0.46,  # explore_share
        0.24,  # edit_share
        0.27,  # verify_share
        0.32,  # action_volume_log
        0.96,  # recovery_ratio
    ],
    dtype=np.float64,
)

PRIOR_VAR_ACT = np.array(
    [
        0.035, 0.030, 0.030, 0.006, 0.006, 0.045,
        0.008, 0.040, 0.030, 0.035, 0.030, 0.015,
    ],
    dtype=np.float64,
)


def _inv_sqrt_cov(cov: np.ndarray, ridge: float = 1e-5) -> tuple[np.ndarray, np.ndarray]:
    """Return `(cov_inv, cov_inv_sqrt)` cleanly via symmetric eigendecomposition."""
    sym = 0.5 * (cov + cov.T) + ridge * np.eye(cov.shape[0], dtype=np.float64)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.maximum(eigvals, 6e-3)
    inv_sqrt = (eigvecs / np.sqrt(eigvals)) @ eigvecs.T
    cov_inv = (eigvecs / eigvals) @ eigvecs.T
    return cov_inv, inv_sqrt


def _resample_trajectory(mat: np.ndarray, target_rows: int) -> np.ndarray:
    """Linearly resample a `(T, D)` trajectory matrix to `(target_rows, D)`."""
    t_len, dims = mat.shape
    if t_len == target_rows:
        return mat
    if t_len == 1:
        return np.repeat(mat, target_rows, axis=0)
    src_u = np.linspace(0.0, 1.0, t_len)
    dst_u = np.linspace(0.0, 1.0, target_rows)
    out = np.empty((target_rows, dims), dtype=np.float64)
    for d in range(dims):
        out[:, d] = np.interp(dst_u, src_u, mat[:, d])
    return out


def fit_ledoit_wolf_stream(
    samples: list[list[float]] | np.ndarray,
    prior_mean: np.ndarray,
    prior_var: np.ndarray,
    cold_start_threshold: int = 35,
) -> dict[str, Any]:
    """Fit ground-level empirical variance + Ledoit-Wolf shrinkage blended with diagonal priors."""
    dims = int(prior_mean.shape[0])
    arr = (
        np.nan_to_num(np.asarray(samples, dtype=np.float64), nan=0.0, posinf=1.0, neginf=-1.0)
        if len(samples)
        else np.empty((0, dims), dtype=np.float64)
    )
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    n_samples = int(arr.shape[0]) if arr.size else 0
    gamma = min(1.0, float(n_samples) / float(max(1, cold_start_threshold)))
    prior_cov = np.diag(np.asarray(prior_var, dtype=np.float64))

    if n_samples > 0:
        emp_mean = np.mean(arr, axis=0)
        emp_var_diag = np.var(arr, axis=0, ddof=0)
    else:
        emp_mean = np.asarray(prior_mean, dtype=np.float64).copy()
        emp_var_diag = np.asarray(prior_var, dtype=np.float64).copy()
    m_trace = float(np.mean(emp_var_diag)) if emp_var_diag.size else 0.0

    if n_samples < 5:
        lw_shrinkage = 1.0
        mu = prior_mean.copy()
        cov = prior_cov.copy()
        if n_samples > 0:
            mu = gamma * emp_mean + (1.0 - gamma) * prior_mean
    else:
        lw = LedoitWolf(assume_centered=False).fit(arr)
        lw_shrinkage = float(getattr(lw, "shrinkage_", 1.0))
        if n_samples < cold_start_threshold:
            mu = gamma * lw.location_ + (1.0 - gamma) * prior_mean
            cov = gamma * lw.covariance_ + (1.0 - gamma) * prior_cov
        else:
            mu = lw.location_
            cov = lw.covariance_

    cov_inv, inv_sqrt = _inv_sqrt_cov(cov)
    return {
        "n_samples": n_samples,
        "cold_start_active": n_samples < cold_start_threshold,
        "cold_start_gamma": round(gamma, 4),
        "mu": mu,
        "cov": cov,
        "cov_inv": cov_inv,
        "inv_sqrt": inv_sqrt,
        "emp_var_diag": emp_var_diag,
        "emp_trace_mean": round(m_trace, 6),
        "lw_shrinkage_delta": round(lw_shrinkage, 4),
    }


class UnifiedProjectDriftScorer:
    """Fuses 22D linguistic and 12D structural action streams into `[0, 1]` project drift."""

    def __init__(
        self,
        cold_start_threshold: int = 35,
        w_ling: float = 0.65,
        w_act: float = 0.65,
        discordance_lambda: float = 0.28,
        anchor_lambda: float = 0.14,
        ema_alpha: float = 0.45,
    ) -> None:
        self.cold_start_threshold = cold_start_threshold
        self.w_ling = w_ling
        self.w_act = w_act
        self.discordance_lambda = discordance_lambda
        self.anchor_lambda = anchor_lambda
        self.ema_alpha = ema_alpha

    def fit_baseline(
        self,
        accepted_ling: list[list[float]] | np.ndarray,
        accepted_act: list[list[float]] | np.ndarray,
    ) -> dict[str, Any]:
        """Estimate Ledoit-Wolf shrinkage covariance blended with diagonal priors for N < 35."""
        ling_arr = (
            np.nan_to_num(np.asarray(accepted_ling, dtype=np.float64), nan=0.0, posinf=1.0, neginf=-1.0)
            if len(accepted_ling)
            else np.empty((0, 22), dtype=np.float64)
        )
        act_arr = (
            np.nan_to_num(np.asarray(accepted_act, dtype=np.float64), nan=0.0, posinf=1.0, neginf=0.0)
            if len(accepted_act)
            else np.empty((0, 12), dtype=np.float64)
        )

        n_samples = int(min(ling_arr.shape[0], act_arr.shape[0]))
        ling_fit = fit_ledoit_wolf_stream(
            ling_arr[:n_samples] if n_samples else ling_arr,
            PRIOR_MEAN_LING,
            PRIOR_VAR_LING,
            cold_start_threshold=self.cold_start_threshold,
        )
        act_fit = fit_ledoit_wolf_stream(
            act_arr[:n_samples] if n_samples else act_arr,
            PRIOR_MEAN_ACT,
            PRIOR_VAR_ACT,
            cold_start_threshold=self.cold_start_threshold,
        )

        if n_samples > 0:
            raw_centroid = np.mean(act_arr, axis=0)
            if n_samples < self.cold_start_threshold:
                gamma = n_samples / float(self.cold_start_threshold)
                raw_centroid = gamma * raw_centroid + (1.0 - gamma) * PRIOR_MEAN_ACT
        else:
            raw_centroid = PRIOR_MEAN_ACT.copy()
        norm_c = float(np.linalg.norm(raw_centroid))
        u_bar_act = raw_centroid / norm_c if norm_c > 1e-12 else PRIOR_MEAN_ACT / np.linalg.norm(PRIOR_MEAN_ACT)

        return {
            "n_samples": n_samples,
            "cold_start_active": n_samples < self.cold_start_threshold,
            "mu_ling": ling_fit["mu"],
            "cov_inv_ling": ling_fit["cov_inv"],
            "inv_sqrt_ling": ling_fit["inv_sqrt"],
            "emp_trace_mean_ling": ling_fit["emp_trace_mean"],
            "lw_shrinkage_ling": ling_fit["lw_shrinkage_delta"],
            "mu_act": act_fit["mu"],
            "cov_inv_act": act_fit["cov_inv"],
            "inv_sqrt_act": act_fit["inv_sqrt"],
            "emp_trace_mean_act": act_fit["emp_trace_mean"],
            "lw_shrinkage_act": act_fit["lw_shrinkage_delta"],
            "u_bar_act": u_bar_act,
        }

    def score_turn(
        self,
        z_ling: np.ndarray,
        z_act: np.ndarray,
        baseline: dict[str, Any],
        anchor_drift_score: float = 0.0,
        prev_ema: float | None = None,
        signal_weights: dict[str, float] | None = None,
        task_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Compute S_ling, S_act, discordance, D_proj, EMA, task necessity, and 34D Z-scores."""
        w_map = signal_weights or {}
        w_ling_vec = np.array([float(w_map.get(name, 1.0)) for name in LINGUISTIC_FEATURE_NAMES], dtype=np.float64)
        w_act_vec = np.array([float(w_map.get(name, 1.0)) for name in ACTION_FEATURE_NAMES], dtype=np.float64)
        w_ling_norm = w_ling_vec / max(1e-6, float(np.mean(w_ling_vec)))
        w_act_norm = w_act_vec / max(1e-6, float(np.mean(w_act_vec)))

        diff_ling = z_ling - baseline["mu_ling"]
        whitened_ling = baseline["inv_sqrt_ling"] @ diff_ling
        raw_w_ling = whitened_ling * np.sqrt(w_ling_norm)
        raw_d2_ling = float(np.sum(raw_w_ling ** 2))
        raw_s_ling = float(chi2.cdf(raw_d2_ling, df=len(LINGUISTIC_FEATURE_NAMES)))

        diff_act = z_act - baseline["mu_act"]
        whitened_act = baseline["inv_sqrt_act"] @ diff_act
        raw_w_act = whitened_act * np.sqrt(w_act_norm)
        raw_d2_act = float(np.sum(raw_w_act ** 2))
        raw_chi2_act = float(chi2.cdf(raw_d2_act, df=len(ACTION_FEATURE_NAMES)))

        norm_act = float(np.linalg.norm(z_act))
        if norm_act > 1e-12:
            cos_sim = float(np.dot(z_act / norm_act, baseline["u_bar_act"]))
        else:
            cos_sim = 1.0
        raw_cos_dist = float(np.clip(1.0 - cos_sim, 0.0, 1.0))
        raw_s_act = float(np.clip(0.5 * raw_chi2_act + 0.5 * raw_cos_dist, 0.0, 1.0))
        raw_delta_disc = abs(raw_s_ling - raw_s_act)
        raw_noisy_or = 1.0 - ((1.0 - raw_s_ling) ** self.w_ling) * ((1.0 - raw_s_act) ** self.w_act)
        raw_disc_boost = self.discordance_lambda * raw_delta_disc * max(raw_s_ling, raw_s_act)
        anchor_boost = self.anchor_lambda * max(0.0, float(anchor_drift_score) - 0.35)
        raw_d_proj = float(np.clip(raw_noisy_or + raw_disc_boost + anchor_boost, 0.0, 1.0))

        expected_set: set[str] = set()
        if task_context is not None:
            task_profile = task_context.get("task_profile") or {}
            user_task_shifted = bool(task_context.get("user_task_shifted", False))
            mask_ling, mask_act, expected_features = compute_task_necessity_mask(
                task_profile=task_profile,
                diff_ling=diff_ling,
                diff_act=diff_act,
                z_act=z_act,
                user_task_shifted=user_task_shifted,
            )
            expected_set = set(expected_features)
            weighted_w_ling = raw_w_ling * mask_ling
            weighted_w_act = raw_w_act * mask_act
            d2_ling = float(np.sum(weighted_w_ling ** 2))
            d2_act = float(np.sum(weighted_w_act ** 2))
            s_ling = float(chi2.cdf(d2_ling, df=len(LINGUISTIC_FEATURE_NAMES)))
            chi2_act = float(chi2.cdf(d2_act, df=len(ACTION_FEATURE_NAMES)))
            act_keep_ratio = d2_act / max(1e-9, raw_d2_act) if raw_d2_act > 1e-9 else 1.0
            cos_dist = raw_cos_dist * (0.25 + 0.75 * min(1.0, act_keep_ratio))
            s_act = float(np.clip(0.5 * chi2_act + 0.5 * cos_dist, 0.0, 1.0))
            delta_disc = abs(s_ling - s_act)
            noisy_or = 1.0 - ((1.0 - s_ling) ** self.w_ling) * ((1.0 - s_act) ** self.w_act)
            discordance_boost = self.discordance_lambda * delta_disc * max(s_ling, s_act)
            d_proj = float(np.clip(noisy_or + discordance_boost + anchor_boost, 0.0, 1.0))
        else:
            task_profile = {"task_type_key": "general_coding", "task_type_label": "General Engineering"}
            user_task_shifted = False
            expected_features = []
            weighted_w_ling = raw_w_ling
            weighted_w_act = raw_w_act
            d2_ling = raw_d2_ling
            d2_act = raw_d2_act
            s_ling = raw_s_ling
            chi2_act = raw_chi2_act
            cos_dist = raw_cos_dist
            s_act = raw_s_act
            delta_disc = raw_delta_disc
            noisy_or = raw_noisy_or
            discordance_boost = raw_disc_boost
            d_proj = raw_d_proj

        if prev_ema is None:
            ema_drift = d_proj
        else:
            ema_drift = float(self.ema_alpha * d_proj + (1.0 - self.ema_alpha) * float(prev_ema))

        harmful_ling = [
            abs(float(weighted_w_ling[i]))
            for i, f in enumerate(LINGUISTIC_FEATURE_NAMES)
            if f in HARMFUL_DRIFT_INVARIANTS
        ]
        harmful_act = [
            abs(float(weighted_w_act[i]))
            for i, f in enumerate(ACTION_FEATURE_NAMES)
            if f in HARMFUL_DRIFT_INVARIANTS
        ]
        harmful_z_max = max(harmful_ling + harmful_act, default=0.0)
        task_expected_d2 = max(0.0, (raw_d2_ling + raw_d2_act) - (d2_ling + d2_act))
        task_assessment = evaluate_drift_necessity(
            raw_drift=raw_d_proj,
            task_adjusted_drift=d_proj,
            raw_d2_total=raw_d2_ling + raw_d2_act,
            task_expected_d2=task_expected_d2,
            discordance=delta_disc,
            task_profile=task_profile,
            user_task_shifted=user_task_shifted,
            harmful_z_max=harmful_z_max,
            expected_features=expected_features,
        )

        attributions: list[SignalAttribution] = []
        for idx, fname in enumerate(LINGUISTIC_FEATURE_NAMES):
            z_val = float(weighted_w_ling[idx])
            attributions.append(
                SignalAttribution(
                    feature_name=fname,
                    stream="linguistic",
                    z_score=round(z_val, 3),
                    abs_z=round(abs(z_val), 3),
                    raw_value=round(float(z_ling[idx]), 4),
                    baseline_mean=round(float(baseline["mu_ling"][idx]), 4),
                    formatted=f"{fname}: {z_val:+.2f}σ",
                    task_expected=fname in expected_set,
                )
            )
        for idx, fname in enumerate(ACTION_FEATURE_NAMES):
            z_val = float(weighted_w_act[idx])
            attributions.append(
                SignalAttribution(
                    feature_name=fname,
                    stream="action",
                    z_score=round(z_val, 3),
                    abs_z=round(abs(z_val), 3),
                    raw_value=round(float(z_act[idx]), 4),
                    baseline_mean=round(float(baseline["mu_act"][idx]), 4),
                    formatted=f"{fname}: {z_val:+.2f}σ",
                    task_expected=fname in expected_set,
                )
            )

        enriched_all = enrich_attributions(attributions, d2_ling=d2_ling, d2_act=d2_act)
        enriched_all.sort(key=lambda item: item.abs_z, reverse=True)
        gamma_cs = min(1.0, float(baseline["n_samples"]) / float(self.cold_start_threshold))
        return {
            "unified_drift_score": round(d_proj, 4),
            "raw_drift_score": round(raw_d_proj, 4),
            "ema_drift_score": round(ema_drift, 4),
            "linguistic_drift": round(s_ling, 4),
            "structural_action_drift": round(s_act, 4),
            "cross_modal_discordance": round(delta_disc, 4),
            "d2_ling": round(d2_ling, 4),
            "d2_act": round(d2_act, 4),
            "top_contributing_signals": enriched_all[:3],
            "all_signal_attributions": enriched_all,
            "task_assessment": task_assessment,
            "math_breakdown": {
                "n_baseline": int(baseline["n_samples"]),
                "cold_start_gamma": round(gamma_cs, 4),
                "d2_ling": round(d2_ling, 4),
                "raw_d2_ling": round(raw_d2_ling, 4),
                "df_ling": len(LINGUISTIC_FEATURE_NAMES),
                "s_ling": round(s_ling, 4),
                "raw_s_ling": round(raw_s_ling, 4),
                "d2_act": round(d2_act, 4),
                "raw_d2_act": round(raw_d2_act, 4),
                "df_act": len(ACTION_FEATURE_NAMES),
                "chi2_act": round(chi2_act, 4),
                "cos_sim_act": round(cos_sim, 4),
                "cos_dist_act": round(cos_dist, 4),
                "s_act": round(s_act, 4),
                "raw_s_act": round(raw_s_act, 4),
                "delta_disc": round(delta_disc, 4),
                "raw_delta_disc": round(raw_delta_disc, 4),
                "noisy_or": round(noisy_or, 4),
                "raw_noisy_or": round(raw_noisy_or, 4),
                "discordance_boost": round(discordance_boost, 4),
                "raw_discordance_boost": round(raw_disc_boost, 4),
                "anchor_boost": round(anchor_boost, 4),
                "raw_drift_score": round(raw_d_proj, 4),
                "task_adjusted_drift_score": round(d_proj, 4),
                "task_expected_d2": round(task_expected_d2, 4),
                "necessity_ratio": task_assessment["necessity_ratio"],
                "task_assessment": task_assessment,
                "lw_shrinkage_ling": float(baseline.get("lw_shrinkage_ling", 1.0)),
                "lw_shrinkage_act": float(baseline.get("lw_shrinkage_act", 1.0)),
                "emp_var_trace_ling": float(baseline.get("emp_trace_mean_ling", 0.0)),
                "emp_var_trace_act": float(baseline.get("emp_trace_mean_act", 0.0)),
                "w_ling": self.w_ling,
                "w_act": self.w_act,
                "discordance_lambda": self.discordance_lambda,
                "anchor_lambda": self.anchor_lambda,
                "ema_alpha": self.ema_alpha,
            },
        }

    @staticmethod
    def compute_linear_cka(z_curr: np.ndarray, z_ref: np.ndarray) -> float:
        """Compute Kornblith et al. (2019) Linear CKA similarity in `[0, 1]`."""
        x = np.asarray(z_curr, dtype=np.float64)
        y = np.asarray(z_ref, dtype=np.float64)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        if y.ndim == 1:
            y = y.reshape(1, -1)
        if x.shape[0] == 0 or y.shape[0] == 0:
            return 0.0

        if x.shape[0] < 2 or y.shape[0] < 2:
            mx = np.mean(x, axis=0)
            my = np.mean(y, axis=0)
            if mx.shape[0] != my.shape[0]:
                min_d = min(mx.shape[0], my.shape[0])
                mx = mx[:min_d]
                my = my[:min_d]
            denom = float(np.linalg.norm(mx) * np.linalg.norm(my))
            if denom <= 1e-12:
                return 0.0
            cos = float(np.dot(mx, my) / denom)
            return float(np.clip(cos * abs(cos), 0.0, 1.0))

        target = max(4, min(16, max(x.shape[0], y.shape[0])))
        xr = _resample_trajectory(x, target)
        yr = _resample_trajectory(y, target)

        xc = xr - np.mean(xr, axis=0, keepdims=True)
        yc = yr - np.mean(yr, axis=0, keepdims=True)

        cross = yc.T @ xc
        hsic_xy = float(np.sum(cross * cross))
        hsic_xx = float(np.sum((xc.T @ xc) ** 2))
        hsic_yy = float(np.sum((yc.T @ yc) ** 2))
        denom = float(np.sqrt(max(0.0, hsic_xx * hsic_yy)))
        if denom <= 1e-12:
            return 1.0 if hsic_xx <= 1e-12 and hsic_yy <= 1e-12 else 0.0
        return float(np.clip(hsic_xy / denom, 0.0, 1.0))
