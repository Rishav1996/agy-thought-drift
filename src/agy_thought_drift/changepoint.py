"""Exact offline change-point detection via `ruptures.Pelt` and cumulative growth-spike analysis.

Grounded in:
- Killick, R., Fearnhead, P., & Eckley, I. A. (2012). Optimal Detection of Changepoints with a
  Linear Computational Cost (JASA 107:500) via `ruptures.Pelt`.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import ruptures as rpt

from .extractors import ALL_FEATURE_NAMES
from .models import ChangePointSegment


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
        turn_indices: list[int] | np.ndarray | None = None,
        feature_names: list[str] | None = None,
    ) -> dict[str, Any]:
        """Partition `Z_{1:T}` (`T x P`) into exact behavioral regimes via PELT."""
        names = list(feature_names) if feature_names else ALL_FEATURE_NAMES
        z_arr = np.nan_to_num(np.asarray(z_matrix, dtype=np.float64), nan=0.0, posinf=1.0, neginf=-1.0)
        d_arr = np.nan_to_num(np.asarray(drift_scores, dtype=np.float64).reshape(-1), nan=0.0, posinf=1.0, neginf=0.0)
        t_len, p_dim = z_arr.shape if z_arr.ndim == 2 else (0, 34)
        idx_map = (
            [int(x) for x in turn_indices]
            if turn_indices is not None and len(turn_indices) == t_len
            else list(range(1, t_len + 1))
        )
        if t_len > 0 and len(d_arr) < t_len:
            pad_mode = "edge" if len(d_arr) > 0 else "constant"
            d_arr = np.pad(d_arr, (0, t_len - len(d_arr)), mode=pad_mode)
        elif len(d_arr) > t_len > 0:
            d_arr = d_arr[:t_len]

        if t_len < max(4, 2 * self.min_size):
            return {
                "model": self.model,
                "penalty": 0.0,
                "change_points": [],
                "regimes": [
                    {
                        "regime_index": 1,
                        "start_turn": idx_map[0],
                        "end_turn": idx_map[-1],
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
                    "start_turn": idx_map[prev_start],
                    "end_turn": idx_map[max(prev_start, int(end_idx) - 1)],
                    "mean_drift": round(float(np.mean(seg_d)) if len(seg_d) else 0.0, 4),
                }
            )
            prev_start = int(end_idx)

        change_points: list[ChangePointSegment] = []
        bounds = [0] + internal_breaks + [t_len]
        for idx, bkp in enumerate(internal_breaks):
            pre_start = bounds[idx]
            post_end = bounds[idx + 2]
            turn_tau = idx_map[bkp]  # actual turn_index of first turn in the new behavioral regime
            rewind_turn = idx_map[max(0, bkp - 1)]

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
                f"{names[i]}: {mean_shift[i]:+.2f}σ"
                for i in top_idx
                if i < len(names)
            ]

            if drift_delta < -0.05 and post_drift < 0.35:
                # Downward shift into a clean aligned regime represents recovery, not adverse drift onset
                severity_score = float(
                    np.clip(0.25 * min(1.0, l2_shift / 7.5) + 0.15 * min(1.0, abs(drift_delta) / 0.55), 0.0, 0.44)
                )
            else:
                effective_delta = max(0.0, drift_delta) if post_drift < 0.42 else abs(drift_delta)
                severity_score = float(
                    np.clip(0.55 * min(1.0, l2_shift / 7.5) + 0.45 * min(1.0, effective_delta / 0.55), 0.0, 1.0)
                )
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
                    recommended_rewind_turn=rewind_turn,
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

        adverse_cps = [cp for cp in change_points if cp.drift_delta > 0.0 or cp.post_mean_drift >= 0.42]
        recommended_rewind = adverse_cps[0].recommended_rewind_turn if adverse_cps else None
        return {
            "model": self.model,
            "penalty": round(eff_pen, 4),
            "change_points": change_points,
            "regimes": regimes,
            "recommended_rewind_turn": recommended_rewind,
        }


def analyze_cumulative_growth_series(
    drift_scores: list[float] | np.ndarray,
    turn_indices: list[int] | None = None,
    penalty: float | None = None,
) -> dict[str, Any]:
    """Compute cumulative moving average D_bar_t, growth delta, and ruptures.Pelt growth-spike breaks."""
    scores = [float(np.clip(x, 0.0, 1.0)) for x in (drift_scores or [])]
    n = len(scores)
    t_idx = list(turn_indices) if (turn_indices and len(turn_indices) == n) else list(range(1, n + 1))
    if n == 0:
        return {
            "cumulative_avg": [],
            "growth_delta": [],
            "spike_turns": [],
            "trend_verdict": "steady",
            "trend_summary": "No turns recorded yet.",
        }

    cum_avg: list[float] = []
    growth_delta: list[float] = []
    running = 0.0
    for i, val in enumerate(scores):
        running += val
        avg_i = running / float(i + 1)
        cum_avg.append(round(avg_i, 4))
        delta_i = 0.0 if i == 0 else (avg_i - cum_avg[i - 1])
        growth_delta.append(round(delta_i, 4))

    spike_turns: list[int] = []
    if n >= 4:
        mat = np.column_stack(
            [
                np.asarray(cum_avg, dtype=np.float64),
                np.asarray(growth_delta, dtype=np.float64) * 3.0,
            ]
        )
        eff_pen = float(penalty) if penalty is not None else max(0.8, 0.45 * math.log(max(2, n)))
        try:
            algo = rpt.Pelt(model="rbf", min_size=2, jump=1).fit(mat)
            bkps = algo.predict(pen=eff_pen)
            raw_breaks = [b for b in bkps if 0 < b < n]
        except Exception:
            raw_breaks = []

        for b in raw_breaks:
            pre_g = float(np.mean(growth_delta[max(0, b - 3) : b]))
            post_g = float(np.mean(growth_delta[b : min(n, b + 3)]))
            step_jump = scores[b] - cum_avg[max(0, b - 1)]
            if (post_g > pre_g + 0.01) or (step_jump >= 0.15):
                spike_turns.append(int(t_idx[b]))

    # Fallback check for very short series or sharp terminal spike
    if not spike_turns and n >= 3:
        for i in range(1, n):
            if (scores[i] - cum_avg[i - 1]) >= 0.25 and scores[i] >= 0.42:
                spike_turns.append(int(t_idx[i]))
                break

    net_growth = cum_avg[-1] - cum_avg[0]
    if spike_turns:
        verdict = "sudden_spike"
        spike_lbl = ", ".join(f"T{t}" for t in spike_turns[:3])
        summary = (
            f"Sudden growth spike detected at {spike_lbl} "
            f"(cumulative average moved {round(cum_avg[0]*100)}% → {round(cum_avg[-1]*100)}%)."
        )
    elif net_growth >= 0.10 or cum_avg[-1] >= 0.42:
        verdict = "gradual_rise"
        summary = (
            f"Gradual upward drift growth: cumulative average rose "
            f"{round(cum_avg[0]*100)}% → {round(cum_avg[-1]*100)}% across {n} turns."
        )
    else:
        verdict = "steady"
        summary = (
            f"Steady trend: cumulative average held at {round(cum_avg[-1]*100)}% "
            f"across {n} turns with no growth spikes."
        )

    return {
        "cumulative_avg": cum_avg,
        "growth_delta": growth_delta,
        "spike_turns": spike_turns,
        "trend_verdict": verdict,
        "trend_summary": summary,
    }
