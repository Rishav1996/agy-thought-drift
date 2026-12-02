"""SQLite persistence with SHA-256 Merkle hash-chaining and hook event staging.

Implements append-only immutable session logging (Saigal, May 2026) and
Merkle-chained turn memory + multiplicative feedback tracking (Nautilus Compass,
arXiv:2605.09863).
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .extractors import ALL_FEATURE_NAMES

DEFAULT_DB_PATH = Path.home() / ".agy-thought-drift" / "telemetry.db"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def derive_project_id(workspace_path: str | None) -> str:
    """Derive a stable, readable project_id from a workspace directory path."""
    if not workspace_path or not str(workspace_path).strip():
        return "default-project"
    raw = str(workspace_path).strip()
    try:
        resolved = str(Path(raw).resolve())
    except Exception:
        resolved = raw
    norm = resolved.replace("\\", "/").rstrip("/")
    name = norm.split("/")[-1].lower() or "workspace"
    safe_name = "".join(c if (c.isalnum() or c in "-_") else "-" for c in name).strip("-") or "workspace"
    digest = hashlib.sha256(norm.lower().encode("utf-8")).hexdigest()[:8]
    return f"{safe_name}-{digest}"


def compute_turn_merkle_hash(prev_hash: str, payload: dict[str, Any]) -> str:
    """Compute SHA-256 Merkle link over previous hash and canonical turn payload."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(f"{prev_hash}|{canonical}".encode("utf-8")).hexdigest()


class TelemetryStore:
    """Thread-safe WAL SQLite store for 34D telemetry, baselines, and change points."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        raw_path = db_path or os.environ.get("AGY_DRIFT_DB_PATH") or DEFAULT_DB_PATH
        self.db_path = Path(raw_path).expanduser()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_id TEXT NOT NULL,
                    chat_id TEXT NOT NULL,
                    turn_index INTEGER NOT NULL,
                    timestamp TEXT NOT NULL,
                    task_prompt TEXT NOT NULL DEFAULT '',
                    thought_text TEXT NOT NULL DEFAULT '',
                    tool_events_json TEXT NOT NULL DEFAULT '[]',
                    z_ling_json TEXT NOT NULL,
                    z_act_json TEXT NOT NULL,
                    persona_dims_json TEXT NOT NULL DEFAULT '{}',
                    unified_drift_score REAL NOT NULL,
                    ema_drift_score REAL NOT NULL,
                    linguistic_drift REAL NOT NULL,
                    structural_action_drift REAL NOT NULL,
                    cross_modal_discordance REAL NOT NULL,
                    calcification_index REAL NOT NULL DEFAULT 0.0,
                    anchor_drift_score REAL NOT NULL DEFAULT 0.0,
                    bocpd_changepoint_prob REAL NOT NULL DEFAULT 0.0,
                    bocpd_reset_prob REAL NOT NULL DEFAULT 0.0,
                    map_run_length INTEGER NOT NULL DEFAULT 0,
                    bocpd_alert INTEGER NOT NULL DEFAULT 0,
                    cross_chat_cka REAL,
                    top_signals_json TEXT NOT NULL DEFAULT '[]',
                    all_signals_json TEXT NOT NULL DEFAULT '[]',
                    math_breakdown_json TEXT NOT NULL DEFAULT '{}',
                    corrective_guidance TEXT NOT NULL DEFAULT '',
                    accepted_for_baseline INTEGER NOT NULL DEFAULT 1,
                    feedback_label TEXT,
                    prev_hash TEXT NOT NULL,
                    merkle_hash TEXT NOT NULL,
                    UNIQUE(project_id, chat_id, turn_index)
                );

                CREATE INDEX IF NOT EXISTS idx_turns_proj_chat
                    ON turns(project_id, chat_id, turn_index);
                CREATE INDEX IF NOT EXISTS idx_turns_proj_accepted
                    ON turns(project_id, accepted_for_baseline);

                CREATE TABLE IF NOT EXISTS raw_hook_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_id TEXT NOT NULL,
                    chat_id TEXT NOT NULL,
                    step_idx INTEGER,
                    hook_event TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    task_prompt TEXT NOT NULL DEFAULT '',
                    thought TEXT NOT NULL DEFAULT '',
                    tool_name TEXT NOT NULL DEFAULT '',
                    tool_args_summary TEXT NOT NULL DEFAULT '',
                    tool_status TEXT NOT NULL DEFAULT 'success',
                    error TEXT,
                    workspace_root TEXT NOT NULL DEFAULT '',
                    processed INTEGER NOT NULL DEFAULT 0
                );

                CREATE INDEX IF NOT EXISTS idx_raw_hook_pending
                    ON raw_hook_events(processed, project_id, chat_id, id);

                CREATE TABLE IF NOT EXISTS project_baselines (
                    project_id TEXT PRIMARY KEY,
                    n_samples INTEGER NOT NULL,
                    mu_ling_json TEXT NOT NULL,
                    mu_act_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS signal_weights (
                    project_id TEXT NOT NULL,
                    feature_name TEXT NOT NULL,
                    weight REAL NOT NULL DEFAULT 1.0,
                    tp_count INTEGER NOT NULL DEFAULT 0,
                    fp_count INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (project_id, feature_name)
                );

                CREATE TABLE IF NOT EXISTS changepoints (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_id TEXT NOT NULL,
                    chat_id TEXT NOT NULL,
                    turn_tau INTEGER NOT NULL,
                    source TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    severity_score REAL NOT NULL,
                    pre_mean_drift REAL NOT NULL,
                    post_mean_drift REAL NOT NULL,
                    drift_delta REAL NOT NULL,
                    top_shift_signals_json TEXT NOT NULL DEFAULT '[]',
                    summary TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_cp_proj_chat
                    ON changepoints(project_id, chat_id, turn_tau);

                CREATE TABLE IF NOT EXISTS bocpd_state (
                    project_id TEXT NOT NULL,
                    chat_id TEXT NOT NULL,
                    state_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (project_id, chat_id)
                );

                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_id TEXT NOT NULL,
                    chat_id TEXT NOT NULL,
                    turn_index INTEGER NOT NULL,
                    label TEXT NOT NULL,
                    top_signals_json TEXT NOT NULL DEFAULT '[]',
                    note TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );
                """
            )
            cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(turns)").fetchall()}
            if "all_signals_json" not in cols:
                conn.execute("ALTER TABLE turns ADD COLUMN all_signals_json TEXT NOT NULL DEFAULT '[]'")
            if "math_breakdown_json" not in cols:
                conn.execute("ALTER TABLE turns ADD COLUMN math_breakdown_json TEXT NOT NULL DEFAULT '{}'")

    def append_raw_hook_event(self, event: dict[str, Any]) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO raw_hook_events (
                    project_id, chat_id, step_idx, hook_event, timestamp,
                    task_prompt, thought, tool_name, tool_args_summary,
                    tool_status, error, workspace_root, processed
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                """,
                (
                    str(event.get("project_id") or "default-project"),
                    str(event.get("chat_id") or "default-chat"),
                    event.get("step_idx"),
                    str(event.get("hook_event") or "PostToolUse"),
                    str(event.get("timestamp") or utc_now_iso()),
                    str(event.get("task_prompt") or ""),
                    str(event.get("thought") or ""),
                    str(event.get("tool_name") or ""),
                    str(event.get("tool_args_summary") or ""),
                    str(event.get("tool_status") or "success"),
                    event.get("error"),
                    str(event.get("workspace_root") or ""),
                ),
            )
            return int(cur.lastrowid or 0)

    def pop_raw_hook_events(
        self,
        project_id: str | None = None,
        chat_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch unprocessed hook events and mark them processed atomically."""
        clauses = ["processed = 0"]
        params: list[Any] = []
        if project_id:
            clauses.append("project_id = ?")
            params.append(project_id)
        if chat_id:
            clauses.append("chat_id = ?")
            params.append(chat_id)
        where = " AND ".join(clauses)

        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM raw_hook_events WHERE {where} ORDER BY id ASC",
                params,
            ).fetchall()
            if not rows:
                return []
            ids = [int(r["id"]) for r in rows]
            placeholders = ",".join("?" for _ in ids)
            conn.execute(
                f"UPDATE raw_hook_events SET processed = 1 WHERE id IN ({placeholders})",
                ids,
            )
            return [dict(r) for r in rows]

    def get_last_turn_info(self, project_id: str, chat_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT turn_index, ema_drift_score, merkle_hash
                FROM turns
                WHERE project_id = ? AND chat_id = ?
                ORDER BY turn_index DESC
                LIMIT 1
                """,
                (project_id, chat_id),
            ).fetchone()
            return dict(row) if row else None

    def insert_turn(self, row_data: dict[str, Any]) -> str:
        """Append a turn with Merkle hash-chaining and return the new merkle_hash."""
        project_id = str(row_data["project_id"])
        chat_id = str(row_data["chat_id"])
        turn_index = int(row_data["turn_index"])
        last = self.get_last_turn_info(project_id, chat_id)
        prev_hash = str(last["merkle_hash"]) if last else "GENESIS"

        merkle_payload = {
            "project_id": project_id,
            "chat_id": chat_id,
            "turn_index": turn_index,
            "timestamp": row_data["timestamp"],
            "task_prompt": row_data.get("task_prompt", ""),
            "thought_text": row_data.get("thought_text", ""),
            "z_ling": [round(float(x), 6) for x in row_data["z_ling"]],
            "z_act": [round(float(x), 6) for x in row_data["z_act"]],
            "unified_drift_score": round(float(row_data["unified_drift_score"]), 6),
        }
        merkle_hash = compute_turn_merkle_hash(prev_hash, merkle_payload)

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO turns (
                    project_id, chat_id, turn_index, timestamp, task_prompt, thought_text,
                    tool_events_json, z_ling_json, z_act_json, persona_dims_json,
                    unified_drift_score, ema_drift_score, linguistic_drift,
                    structural_action_drift, cross_modal_discordance, calcification_index,
                    anchor_drift_score, bocpd_changepoint_prob, bocpd_reset_prob,
                    map_run_length, bocpd_alert, cross_chat_cka, top_signals_json,
                    all_signals_json, math_breakdown_json, corrective_guidance,
                    accepted_for_baseline, feedback_label, prev_hash, merkle_hash
                ) VALUES (
                    ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?, ?
                )
                """,
                (
                    project_id,
                    chat_id,
                    turn_index,
                    row_data["timestamp"],
                    row_data.get("task_prompt", ""),
                    row_data.get("thought_text", ""),
                    json.dumps(row_data.get("tool_events", []), ensure_ascii=False),
                    json.dumps([round(float(x), 6) for x in row_data["z_ling"]]),
                    json.dumps([round(float(x), 6) for x in row_data["z_act"]]),
                    json.dumps(row_data.get("persona_dims", {})),
                    float(row_data["unified_drift_score"]),
                    float(row_data["ema_drift_score"]),
                    float(row_data["linguistic_drift"]),
                    float(row_data["structural_action_drift"]),
                    float(row_data["cross_modal_discordance"]),
                    float(row_data.get("calcification_index", 0.0)),
                    float(row_data.get("anchor_drift_score", 0.0)),
                    float(row_data.get("bocpd_changepoint_prob", 0.0)),
                    float(row_data.get("bocpd_reset_prob", 0.0)),
                    int(row_data.get("map_run_length", 0)),
                    1 if row_data.get("bocpd_alert") else 0,
                    row_data.get("cross_chat_cka"),
                    json.dumps(row_data.get("top_signals", []), ensure_ascii=False),
                    json.dumps(row_data.get("all_signals", []), ensure_ascii=False),
                    json.dumps(row_data.get("math_breakdown", {}), ensure_ascii=False),
                    row_data.get("corrective_guidance", ""),
                    1 if row_data.get("accepted_for_baseline", True) else 0,
                    row_data.get("feedback_label"),
                    prev_hash,
                    merkle_hash,
                ),
            )
        return merkle_hash

    def get_chat_turns(self, project_id: str, chat_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM turns
                WHERE project_id = ? AND chat_id = ?
                ORDER BY turn_index ASC
                """,
                (project_id, chat_id),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["tool_events"] = json.loads(item["tool_events_json"])
            item["z_ling"] = json.loads(item["z_ling_json"])
            item["z_act"] = json.loads(item["z_act_json"])
            item["persona_dims"] = json.loads(item["persona_dims_json"])
            item["top_signals"] = json.loads(item["top_signals_json"])
            item["all_signals"] = json.loads(item.get("all_signals_json") or "[]")
            item["math_breakdown"] = json.loads(item.get("math_breakdown_json") or "{}")
            item["bocpd_alert"] = bool(item["bocpd_alert"])
            item["accepted_for_baseline"] = bool(item["accepted_for_baseline"])
            out.append(item)
        return out

    def get_accepted_baseline_vectors(
        self,
        project_id: str,
        exclude_chat_id: str | None = None,
    ) -> tuple[list[list[float]], list[list[float]]]:
        """Return `(z_ling_rows, z_act_rows)` for accepted turns in `project_id`."""
        with self._connect() as conn:
            if exclude_chat_id:
                rows = conn.execute(
                    """
                    SELECT z_ling_json, z_act_json FROM turns
                    WHERE project_id = ? AND accepted_for_baseline = 1 AND chat_id != ?
                    ORDER BY id ASC
                    """,
                    (project_id, exclude_chat_id),
                ).fetchall()
                if not rows:
                    rows = conn.execute(
                        """
                        SELECT z_ling_json, z_act_json FROM turns
                        WHERE project_id = ? AND accepted_for_baseline = 1
                        ORDER BY id ASC
                        """,
                        (project_id,),
                    ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT z_ling_json, z_act_json FROM turns
                    WHERE project_id = ? AND accepted_for_baseline = 1
                    ORDER BY id ASC
                    """,
                    (project_id,),
                ).fetchall()
        ling = [json.loads(r["z_ling_json"]) for r in rows]
        act = [json.loads(r["z_act_json"]) for r in rows]
        return ling, act

    def get_prior_chat_trajectories(
        self,
        project_id: str,
        exclude_chat_id: str,
        limit_chats: int = 8,
    ) -> dict[str, list[list[float]]]:
        """Return 34D trajectories for prior accepted chats in the same project."""
        with self._connect() as conn:
            chat_rows = conn.execute(
                """
                SELECT DISTINCT chat_id FROM turns
                WHERE project_id = ? AND chat_id != ? AND accepted_for_baseline = 1
                ORDER BY id DESC
                LIMIT ?
                """,
                (project_id, exclude_chat_id, limit_chats),
            ).fetchall()
            trajectories: dict[str, list[list[float]]] = {}
            for cr in chat_rows:
                cid = str(cr["chat_id"])
                turns = conn.execute(
                    """
                    SELECT z_ling_json, z_act_json FROM turns
                    WHERE project_id = ? AND chat_id = ? AND accepted_for_baseline = 1
                    ORDER BY turn_index ASC
                    """,
                    (project_id, cid),
                ).fetchall()
                trajectories[cid] = [
                    json.loads(t["z_ling_json"]) + json.loads(t["z_act_json"])
                    for t in turns
                ]
        return trajectories

    def save_baseline_summary(
        self,
        project_id: str,
        n_samples: int,
        mu_ling: list[float],
        mu_act: list[float],
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO project_baselines (project_id, n_samples, mu_ling_json, mu_act_json, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(project_id) DO UPDATE SET
                    n_samples = excluded.n_samples,
                    mu_ling_json = excluded.mu_ling_json,
                    mu_act_json = excluded.mu_act_json,
                    updated_at = excluded.updated_at
                """,
                (project_id, int(n_samples), json.dumps(mu_ling), json.dumps(mu_act), utc_now_iso()),
            )

    def save_bocpd_state(self, project_id: str, chat_id: str, state: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO bocpd_state (project_id, chat_id, state_json, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(project_id, chat_id) DO UPDATE SET
                    state_json = excluded.state_json,
                    updated_at = excluded.updated_at
                """,
                (project_id, chat_id, json.dumps(state), utc_now_iso()),
            )

    def load_bocpd_state(self, project_id: str, chat_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT state_json FROM bocpd_state WHERE project_id = ? AND chat_id = ?",
                (project_id, chat_id),
            ).fetchone()
        return json.loads(row["state_json"]) if row else None

    def get_signal_weights(self, project_id: str) -> dict[str, float]:
        weights = {name: 1.0 for name in ALL_FEATURE_NAMES}
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT feature_name, weight FROM signal_weights WHERE project_id = ?",
                (project_id,),
            ).fetchall()
        for r in rows:
            fname = str(r["feature_name"])
            if fname in weights:
                weights[fname] = float(r["weight"])
        return weights

    def update_signal_weights(
        self,
        project_id: str,
        feature_names: list[str],
        label: str,
        factor: float | None = None,
    ) -> dict[str, float]:
        """Apply Nautilus Compass multiplicative signal reweighting (`tp` boosts, `fp` decays)."""
        norm_label = label.strip().lower()
        if factor is None:
            if norm_label == "fp":
                factor = 0.72
            elif norm_label == "tp":
                factor = 1.25
            else:
                factor = 1.0

        current = self.get_signal_weights(project_id)
        updated: dict[str, float] = {}
        now = utc_now_iso()
        with self._connect() as conn:
            for fname in feature_names:
                if fname not in current:
                    continue
                new_w = max(0.25, min(4.0, current[fname] * factor))
                updated[fname] = round(new_w, 4)
                tp_inc = 1 if norm_label == "tp" else 0
                fp_inc = 1 if norm_label == "fp" else 0
                conn.execute(
                    """
                    INSERT INTO signal_weights (project_id, feature_name, weight, tp_count, fp_count, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(project_id, feature_name) DO UPDATE SET
                        weight = excluded.weight,
                        tp_count = signal_weights.tp_count + excluded.tp_count,
                        fp_count = signal_weights.fp_count + excluded.fp_count,
                        updated_at = excluded.updated_at
                    """,
                    (project_id, fname, new_w, tp_inc, fp_inc, now),
                )
        return updated

    def record_feedback(
        self,
        project_id: str,
        chat_id: str,
        turn_index: int,
        label: str,
        note: str = "",
    ) -> tuple[bool, dict[str, float]]:
        """Record user feedback, override baseline acceptance, and reweight top signals."""
        norm_label = label.strip().lower()
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT top_signals_json, accepted_for_baseline FROM turns
                WHERE project_id = ? AND chat_id = ? AND turn_index = ?
                """,
                (project_id, chat_id, turn_index),
            ).fetchone()
            if not row:
                raise ValueError(f"Turn {turn_index} not found for {project_id}/{chat_id}")

            top_signals = json.loads(row["top_signals_json"])
            signal_names = [s["feature_name"] for s in top_signals if isinstance(s, dict) and "feature_name" in s]

            if norm_label in ("tp", "reject"):
                accepted = False
            elif norm_label in ("fp", "accept"):
                accepted = True
            else:
                accepted = bool(row["accepted_for_baseline"])

            conn.execute(
                """
                UPDATE turns
                SET accepted_for_baseline = ?, feedback_label = ?
                WHERE project_id = ? AND chat_id = ? AND turn_index = ?
                """,
                (1 if accepted else 0, norm_label, project_id, chat_id, turn_index),
            )
            conn.execute(
                """
                INSERT INTO feedback (project_id, chat_id, turn_index, label, top_signals_json, note, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (project_id, chat_id, turn_index, norm_label, json.dumps(signal_names), note, utc_now_iso()),
            )

        updated_weights = self.update_signal_weights(project_id, signal_names, norm_label)
        return accepted, updated_weights

    def save_changepoints(
        self,
        project_id: str,
        chat_id: str,
        source: str,
        segments: list[dict[str, Any]],
    ) -> None:
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM changepoints WHERE project_id = ? AND chat_id = ? AND source = ?",
                (project_id, chat_id, source),
            )
            for seg in segments:
                conn.execute(
                    """
                    INSERT INTO changepoints (
                        project_id, chat_id, turn_tau, source, severity, severity_score,
                        pre_mean_drift, post_mean_drift, drift_delta, top_shift_signals_json,
                        summary, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        project_id,
                        chat_id,
                        int(seg["turn_tau"]),
                        source,
                        str(seg["severity"]),
                        float(seg["severity_score"]),
                        float(seg["pre_mean_drift"]),
                        float(seg["post_mean_drift"]),
                        float(seg["drift_delta"]),
                        json.dumps(seg.get("top_shift_signals", [])),
                        str(seg.get("summary", "")),
                        now,
                    ),
                )

    def get_project_changepoints(self, project_id: str, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM changepoints
                WHERE project_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (project_id, limit),
            ).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["top_shift_signals"] = json.loads(item["top_shift_signals_json"])
            out.append(item)
        return out

    def verify_merkle_chain(self, project_id: str, chat_id: str) -> bool:
        """Verify SHA-256 Merkle chain integrity across all turns of a chat."""
        turns = self.get_chat_turns(project_id, chat_id)
        if not turns:
            return True
        expected_prev = "GENESIS"
        for t in turns:
            if t["prev_hash"] != expected_prev:
                return False
            payload = {
                "project_id": t["project_id"],
                "chat_id": t["chat_id"],
                "turn_index": int(t["turn_index"]),
                "timestamp": t["timestamp"],
                "task_prompt": t["task_prompt"],
                "thought_text": t["thought_text"],
                "z_ling": [round(float(x), 6) for x in t["z_ling"]],
                "z_act": [round(float(x), 6) for x in t["z_act"]],
                "unified_drift_score": round(float(t["unified_drift_score"]), 6),
            }
            expected_hash = compute_turn_merkle_hash(expected_prev, payload)
            if t["merkle_hash"] != expected_hash:
                return False
            expected_prev = expected_hash
        return True

    def list_projects_and_chats(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT project_id, chat_id, COUNT(*) AS turn_count,
                       MAX(timestamp) AS last_timestamp,
                       MAX(unified_drift_score) AS peak_drift
                FROM turns
                GROUP BY project_id, chat_id
                ORDER BY last_timestamp DESC
                """
            ).fetchall()
            pending = conn.execute(
                """
                SELECT DISTINCT project_id, chat_id FROM raw_hook_events WHERE processed = 0
                """
            ).fetchall()
        seen = {(str(r["project_id"]), str(r["chat_id"])) for r in rows}
        out = [dict(r) for r in rows]
        for p in pending:
            key = (str(p["project_id"]), str(p["chat_id"]))
            if key not in seen:
                out.append(
                    {
                        "project_id": key[0],
                        "chat_id": key[1],
                        "turn_count": 0,
                        "last_timestamp": utc_now_iso(),
                        "peak_drift": 0.0,
                    }
                )
        return out

    def recover_to_turn(
        self,
        project_id: str,
        chat_id: str,
        rewind_to_turn: int,
    ) -> tuple[int, list[dict[str, Any]]]:
        """Reject drifted turns after `rewind_to_turn`, boost weights, and reset BOCPD."""
        with self._connect() as conn:
            drifted_rows = conn.execute(
                """
                SELECT top_signals_json FROM turns
                WHERE project_id = ? AND chat_id = ? AND turn_index > ?
                """,
                (project_id, chat_id, int(rewind_to_turn)),
            ).fetchall()
            cur = conn.execute(
                """
                UPDATE turns
                SET accepted_for_baseline = 0, feedback_label = 'tp'
                WHERE project_id = ? AND chat_id = ? AND turn_index > ?
                """,
                (project_id, chat_id, int(rewind_to_turn)),
            )
            affected = int(cur.rowcount or 0)
            conn.execute(
                "DELETE FROM bocpd_state WHERE project_id = ? AND chat_id = ?",
                (project_id, chat_id),
            )
            conn.commit()

        boost_features: list[str] = []
        for r in drifted_rows:
            for sig in json.loads(r["top_signals_json"] or "[]"):
                if isinstance(sig, dict) and sig.get("feature_name"):
                    boost_features.append(str(sig["feature_name"]))
        if boost_features:
            self.update_signal_weights(project_id, list(dict.fromkeys(boost_features)), "tp")

        all_turns = self.get_chat_turns(project_id, chat_id)
        clean_turns = [t for t in all_turns if int(t["turn_index"]) <= int(rewind_to_turn)]
        return affected, clean_turns

    def adopt_new_baseline(
        self,
        project_id: str,
        chat_id: str,
        pivot_turn: int,
        scope: str = "project",
    ) -> tuple[int, int]:
        """Retire old baseline turns (keeping audit trail) and promote turns >= `pivot_turn`."""
        with self._connect() as conn:
            cur1 = conn.execute(
                """
                UPDATE turns
                SET accepted_for_baseline = 0, feedback_label = 'superseded'
                WHERE project_id = ? AND chat_id = ? AND turn_index < ?
                """,
                (project_id, chat_id, int(pivot_turn)),
            )
            affected = int(cur1.rowcount or 0)

            if scope == "project":
                cur2 = conn.execute(
                    """
                    UPDATE turns
                    SET accepted_for_baseline = 0, feedback_label = 'superseded'
                    WHERE project_id = ? AND chat_id != ?
                    """,
                    (project_id, chat_id),
                )
                affected += int(cur2.rowcount or 0)
                conn.execute("DELETE FROM project_baselines WHERE project_id = ?", (project_id,))
                conn.execute("DELETE FROM changepoints WHERE project_id = ?", (project_id,))
                conn.execute("DELETE FROM signal_weights WHERE project_id = ?", (project_id,))
                conn.execute("DELETE FROM bocpd_state WHERE project_id = ?", (project_id,))
            else:
                conn.execute("DELETE FROM project_baselines WHERE project_id = ?", (project_id,))
                conn.execute(
                    "DELETE FROM changepoints WHERE project_id = ? AND chat_id = ?",
                    (project_id, chat_id),
                )
                conn.execute(
                    "DELETE FROM bocpd_state WHERE project_id = ? AND chat_id = ?",
                    (project_id, chat_id),
                )

            cur3 = conn.execute(
                """
                UPDATE turns
                SET accepted_for_baseline = 1, feedback_label = 'new_baseline'
                WHERE project_id = ? AND chat_id = ? AND turn_index >= ?
                """,
                (project_id, chat_id, int(pivot_turn)),
            )
            remaining = int(cur3.rowcount or 0)
            conn.commit()
        return affected, remaining

    def eradicate_old_knowledge(
        self,
        project_id: str,
        chat_id: str,
        pivot_turn: int,
        scope: str = "project",
    ) -> tuple[int, int]:
        """Permanently purge pre-pivot knowledge and re-anchor surviving turns with a GENESIS Merkle chain."""
        with self._connect() as conn:
            cur1 = conn.execute(
                """
                DELETE FROM turns
                WHERE project_id = ? AND chat_id = ? AND turn_index < ?
                """,
                (project_id, chat_id, int(pivot_turn)),
            )
            deleted = int(cur1.rowcount or 0)

            if scope == "project":
                cur2 = conn.execute(
                    "DELETE FROM turns WHERE project_id = ? AND chat_id != ?",
                    (project_id, chat_id),
                )
                deleted += int(cur2.rowcount or 0)
                conn.execute("DELETE FROM project_baselines WHERE project_id = ?", (project_id,))
                conn.execute("DELETE FROM changepoints WHERE project_id = ?", (project_id,))
                conn.execute("DELETE FROM signal_weights WHERE project_id = ?", (project_id,))
                conn.execute("DELETE FROM feedback WHERE project_id = ?", (project_id,))
                conn.execute("DELETE FROM bocpd_state WHERE project_id = ?", (project_id,))
            else:
                conn.execute("DELETE FROM project_baselines WHERE project_id = ?", (project_id,))
                conn.execute(
                    "DELETE FROM changepoints WHERE project_id = ? AND chat_id = ?",
                    (project_id, chat_id),
                )
                conn.execute(
                    "DELETE FROM feedback WHERE project_id = ? AND chat_id = ?",
                    (project_id, chat_id),
                )
                conn.execute(
                    "DELETE FROM bocpd_state WHERE project_id = ? AND chat_id = ?",
                    (project_id, chat_id),
                )

            surviving_rows = conn.execute(
                """
                SELECT * FROM turns
                WHERE project_id = ? AND chat_id = ?
                ORDER BY turn_index ASC
                """,
                (project_id, chat_id),
            ).fetchall()

            # Re-index surviving turns 1..M and rebuild a fresh GENESIS SHA-256 Merkle chain
            # Offset turn_index temporarily to avoid UNIQUE(project_id, chat_id, turn_index) collisions.
            if surviving_rows:
                conn.execute(
                    "UPDATE turns SET turn_index = turn_index + 1000000 WHERE project_id = ? AND chat_id = ?",
                    (project_id, chat_id),
                )
                prev_hash = "GENESIS"
                for new_idx, row in enumerate(surviving_rows, start=1):
                    z_ling = json.loads(row["z_ling_json"])
                    z_act = json.loads(row["z_act_json"])
                    merkle_payload = {
                        "project_id": project_id,
                        "chat_id": chat_id,
                        "turn_index": new_idx,
                        "timestamp": row["timestamp"],
                        "task_prompt": row["task_prompt"],
                        "thought_text": row["thought_text"],
                        "z_ling": [round(float(x), 6) for x in z_ling],
                        "z_act": [round(float(x), 6) for x in z_act],
                        "unified_drift_score": round(float(row["unified_drift_score"]), 6),
                    }
                    new_hash = compute_turn_merkle_hash(prev_hash, merkle_payload)
                    conn.execute(
                        """
                        UPDATE turns
                        SET turn_index = ?, accepted_for_baseline = 1, feedback_label = 'new_baseline',
                            bocpd_alert = 0, prev_hash = ?, merkle_hash = ?
                        WHERE id = ?
                        """,
                        (new_idx, prev_hash, new_hash, int(row["id"])),
                    )
                    prev_hash = new_hash
            conn.commit()
        return deleted, len(surviving_rows)
