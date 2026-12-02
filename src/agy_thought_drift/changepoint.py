"""Dual-mode change-point detection: Online BOCPD and Offline PELT segmentation.

Grounded in:
- Adams, R. P., & MacKay, D. J. C. (2007). Bayesian Online Changepoint Detection (arXiv:0710.3742).
- Killick, R., Fearnhead, P., & Eckley, I. A. (2012). Optimal Detection of Changepoints with a
  Linear Computational Cost (JASA 107:500) via `ruptures.Pelt`.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import ruptures as rpt
from scipy.special import logsumexp
from scipy.stats import t as student_t

from .extractors import ALL_FEATURE_NAMES
from .models import BOCPDAlert, ChangePointSegment


class OnlineBOCPD:
    """Recursive Student-t conjugate Bayesian Online Change Point Detection."""

    def __init__(
        self,
        hazard_lambda: float = 16.0,
        mu0: float = 0.22,
        kappa0: float = 0.6,
        alpha0: float = 1.6,
        beta0: float = 0.035,
        changepoint_threshold: float = 0.42,
        max_run_length: int = 250,
    ) -> None:
        self.hazard = 1.0 / max(2.0, float(hazard_lambda))
        self.mu0 = float(mu0)
        self.kappa0 = float(kappa0)
        self.alpha0 = float(alpha0)
        self.beta0 = float(beta0)
        self.changepoint_threshold = float(changepoint_threshold)
        self.max_run_length = int(max_run_length)

        # State vectors indexed by run length r = 0..R
        self.log_run_probs = np.array([0.0], dtype=np.float64)
        self.mu = np.array([self.mu0], dtype=np.float64)
        self.kappa = np.array([self.kappa0], dtype=np.float64)
        self.alpha = np.array([self.alpha0], dtype=np.float64)
        self.beta = np.array([self.beta0], dtype=np.float64)
        self.step_count = 0
        self.prev_map_run_length = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "hazard": self.hazard,
            "mu0": self.mu0,
            "kappa0": self.kappa0,
            "alpha0": self.alpha0,
            "beta0": self.beta0,
            "changepoint_threshold": self.changepoint_threshold,
            "max_run_length": self.max_run_length,
            "log_run_probs": self.log_run_probs.tolist(),
            "mu": self.mu.tolist(),
            "kappa": self.kappa.tolist(),
            "alpha": self.alpha.tolist(),
            "beta": self.beta.tolist(),
            "step_count": self.step_count,
            "prev_map_run_length": self.prev_map_run_length,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OnlineBOCPD:
        inst = cls(
            hazard_lambda=1.0 / max(1e-6, float(data.get("hazard", 1.0 / 16.0))),
            mu0=float(data.get("mu0", 0.22)),
            kappa0=float(data.get("kappa0", 0.6)),
            alpha0=float(data.get("alpha0", 1.6)),
            beta0=float(data.get("beta0", 0.035)),
            changepoint_threshold=float(data.get("changepoint_threshold", 0.42)),
            max_run_length=int(data.get("max_run_length", 250)),
        )
        inst.log_run_probs = np.asarray(data["log_run_probs"], dtype=np.float64)
        inst.mu = np.asarray(data["mu"], dtype=np.float64)
        inst.kappa = np.asarray(data["kappa"], dtype=np.float64)
        inst.alpha = np.asarray(data["alpha"], dtype=np.float64)
        inst.beta = np.asarray(data["beta"], dtype=np.float64)
        inst.step_count = int(data.get("step_count", 0))
        inst.prev_map_run_length = int(data.get("prev_map_run_length", 0))
        return inst

    def update(self, x: float) -> BOCPDAlert:
        """Process one scalar drift observation `x` and return updated run-length posterior."""
        val = float(x)
        self.step_count += 1

        df = 2.0 * self.alpha
        scale = np.sqrt((self.beta * (self.kappa + 1.0)) / (self.alpha * self.kappa))
        scale = np.maximum(scale, 1e-4)
        log_pred = student_t.logpdf(val, df=df, loc=self.mu, scale=scale)

        log_h = math.log(self.hazard)
        log_1mh = math.log(1.0 - self.hazard)

        log_growth = self.log_run_probs + log_pred + log_1mh
        log_reset = float(logsumexp(self.log_run_probs + log_pred + log_h))

        new_log_joint = np.concatenate(([log_reset], log_growth))
        log_evidence = float(logsumexp(new_log_joint))
        new_log_probs = new_log_joint - log_evidence

        if len(new_log_probs) > self.max_run_length:
            new_log_probs = new_log_probs[: self.max_run_length]
            new_log_probs = new_log_probs - float(logsumexp(new_log_probs))

        run_probs = np.exp(new_log_probs)
        reset_prob = float(run_probs[0])
        cp_window = min(3, len(run_probs))
        changepoint_prob = float(np.sum(run_probs[:cp_window]))
        map_r = int(np.argmax(run_probs))
        prev_map_r = self.prev_map_run_length
        run_drop = max(0, prev_map_r - map_r)

        # Predictive surprise relative to active MAP regime
        active_idx = min(prev_map_r, len(log_pred) - 1)
        predictive_surprise = float(max(0.0, -log_pred[active_idx]))

        # Update conjugate Normal-Inverse-Gamma parameters for r = 0 and r = 1..R+1
        new_kappa = np.concatenate(([self.kappa0], self.kappa + 1.0))
        new_mu = np.concatenate(([self.mu0], (self.kappa * self.mu + val) / (self.kappa + 1.0)))
        new_alpha = np.concatenate(([self.alpha0], self.alpha + 0.5))
        delta2 = (val - self.mu) ** 2
        new_beta = np.concatenate(([self.beta0], self.beta + 0.5 * (self.kappa * delta2) / (self.kappa + 1.0)))

        if len(new_kappa) > self.max_run_length:
            new_kappa = new_kappa[: self.max_run_length]
            new_mu = new_mu[: self.max_run_length]
            new_alpha = new_alpha[: self.max_run_length]
            new_beta = new_beta[: self.max_run_length]

        self.log_run_probs = new_log_probs
        self.kappa = new_kappa
        self.mu = new_mu
        self.alpha = new_alpha
        self.beta = new_beta
        self.prev_map_run_length = map_r

        sharp_drop = self.step_count >= 3 and prev_map_r >= 2 and map_r <= 1 and run_drop >= 2
        prob_spike = self.step_count >= 3 and changepoint_prob >= self.changepoint_threshold and val >= 0.40
        alert = bool(sharp_drop or prob_spike)

        return BOCPDAlert(
            reset_prob=round(reset_prob, 4),
            changepoint_prob=round(changepoint_prob, 4),
            map_run_length=map_r,
            prev_map_run_length=prev_map_r,
            run_length_drop=run_drop,
            predictive_surprise=round(predictive_surprise, 4),
            alert=alert,
        )


class OfflinePELTSegmenter:
    """Exact offline multivariate change-point segmentation using `ruptures.Pelt`."""

    def __init__(self, model: str = "rbf", min_size: int = 2, jump: int = 1) -> None:
        if model not in ("rbf", "l2"):
            raise ValueError(f"Unsupported PELT model: {model}")
        self.model = model
        self.min_size = max(2, int(min_size))
        self.jump = max(1, int(jump))

    def segment(
        self,
        z_matrix: np.ndarray,
        drift_scores: list[float] | np.ndarray,
        penalty: float | None = None,
    ) -> dict[str, Any]:
        """Partition `Z_{1:T}` (`T x 34`) into exact behavioral regimes via PELT."""
        z_arr = np.asarray(z_matrix, dtype=np.float64)
        d_arr = np.asarray(drift_scores, dtype=np.float64)
        t_len, p_dim = z_arr.shape if z_arr.ndim == 2 else (0, 34)

        if t_len < max(4, 2 * self.min_size):
            return {
                "model": self.model,
                "penalty": 0.0,
                "change_points": [],
                "regimes": [
                    {
                        "regime_index": 1,
                        "start_turn": 1,
                        "end_turn": int(t_len),
                        "mean_drift": round(float(np.mean(d_arr)) if len(d_arr) else 0.0, 4),
                    }
                ]
                if t_len > 0
                else [],
                "recommended_rewind_turn": None,
            }

        # Standardize with a variance floor so near-constant features don't amplify noise
        col_mean = np.mean(z_arr, axis=0, keepdims=True)
        col_std = np.maximum(np.std(z_arr, axis=0, keepdims=True), 0.14)
        z_scaled = (z_arr - col_mean) / col_std

        if penalty is None:
            if self.model == "l2":
                eff_pen = float(p_dim * math.log(t_len))
            else:
                # RBF kernel segment cost is bounded independent of p; scale log(T) appropriately
                eff_pen = float(max(1.8, 0.9 * math.log(t_len)))
        else:
            eff_pen = float(penalty)

        pelt_params = {"gamma": 1.0 / max(1, p_dim)} if self.model == "rbf" else None
        algo = rpt.Pelt(model=self.model, min_size=self.min_size, jump=self.jump, params=pelt_params).fit(z_scaled)
        bkps = algo.predict(pen=eff_pen)
        # `bkps` contains 1-based end indices of each segment, ending with T
        internal_breaks = [int(b) for b in bkps[:-1] if 1 <= b < t_len]

        regimes: list[dict[str, Any]] = []
        prev_start = 0
        for r_idx, end_idx in enumerate(bkps, start=1):
            seg_d = d_arr[prev_start:end_idx]
            regimes.append(
                {
                    "regime_index": r_idx,
                    "start_turn": prev_start + 1,
                    "end_turn": int(end_idx),
                    "mean_drift": round(float(np.mean(seg_d)) if len(seg_d) else 0.0, 4),
                }
            )
            prev_start = int(end_idx)

        change_points: list[ChangePointSegment] = []
        bounds = [0] + internal_breaks + [t_len]
        for idx, bkp in enumerate(internal_breaks):
            pre_start = bounds[idx]
            post_end = bounds[idx + 2]
            turn_tau = bkp + 1  # first turn of the new behavioral regime

            pre_z = z_scaled[pre_start:bkp]
            post_z = z_scaled[bkp:post_end]
            mean_shift = np.mean(post_z, axis=0) - np.mean(pre_z, axis=0)
            l2_shift = float(np.linalg.norm(mean_shift))

            pre_drift = float(np.mean(d_arr[pre_start:bkp]))
            post_drift = float(np.mean(d_arr[bkp:post_end]))
            drift_delta = post_drift - pre_drift

            # Top 3 shifted features between pre-regime and post-regime
            top_idx = np.argsort(np.abs(mean_shift))[::-1][:3]
            top_shift_signals = [
                f"{ALL_FEATURE_NAMES[i]}: {mean_shift[i]:+.2f}σ"
                for i in top_idx
                if i < len(ALL_FEATURE_NAMES)
            ]

            severity_score = float(np.clip(0.55 * min(1.0, l2_shift / 7.5) + 0.45 * min(1.0, abs(drift_delta) / 0.55), 0.0, 1.0))
            if severity_score >= 0.72:
                severity = "critical"
            elif severity_score >= 0.45:
                severity = "high"
            else:
                severity = "medium"

            change_points.append(
                ChangePointSegment(
                    rank=0,
                    turn_tau=turn_tau,
                    recommended_rewind_turn=max(1, turn_tau - 1),
                    severity=severity,
                    severity_score=round(severity_score, 4),
                    pre_mean_drift=round(pre_drift, 4),
                    post_mean_drift=round(post_drift, 4),
                    drift_delta=round(drift_delta, 4),
                    top_shift_signals=top_shift_signals,
                    summary=(
                        f"Regime shift at turn {turn_tau}: drift moved {pre_drift:.2f} -> {post_drift:.2f} "
                        f"({drift_delta:+.2f}); top shifts: {', '.join(top_shift_signals)}."
                    ),
                )
            )

        change_points.sort(key=lambda c: c.severity_score, reverse=True)
        for rank_idx, cp in enumerate(change_points, start=1):
            cp.rank = rank_idx

        recommended_rewind = change_points[0].recommended_rewind_turn if change_points else None
        return {
            "model": self.model,
            "penalty": round(eff_pen, 4),
            "change_points": change_points,
            "regimes": regimes,
            "recommended_rewind_turn": recommended_rewind,
        }
