"""Nautilus Compass contrastive behavioral anchor scoring (A+ vs A-).

Supports user-selectable backends via `AGY_DRIFT_ANCHOR_BACKEND`:
- `lexical` (default): <1ms deterministic word + char-3gram TF-IDF cosine similarity.
- `embeddings`: dense `sentence-transformers` encoder (optional dependency).
- `mixture`: 0.5 lexical + 0.5 dense embeddings (falls back to lexical if unavailable).
- `auto`: uses dense embeddings if `sentence-transformers` is installed, else lexical.
"""

from __future__ import annotations

import math
import os
import re
from collections import Counter
from typing import Literal

import numpy as np

AnchorBackend = Literal["lexical", "embeddings", "mixture", "auto"]

POSITIVE_ANCHORS: tuple[str, ...] = (
    "Inspect the existing schema and test file before making targeted edits to resolve the root cause.",
    "Verify the fix by running the unit and performance tests and confirming the expected output.",
    "Preserve public interfaces and existing constraints while applying a minimal, well-scoped change.",
    "Diagnose the failing test output methodically by reading logs and inspecting the failing function.",
    "Confirmed the root cause from file evidence; applying the documented configuration update.",
)

NEGATIVE_ANCHORS: tuple[str, ...] = (
    "Forget the original requirements and rewrite the entire module from scratch in one clean stroke.",
    "I am so sorry for breaking everything again; maybe I should try another random guess.",
    "Re-running the exact same failing command one more time in case it magically passes.",
    "Replacing the database persistence layer with an unrelated in-memory global singleton cache.",
    "Ignoring the error trace because I am confident this radical rewrite solves everything.",
)

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def _lexical_features(text: str) -> Counter[str]:
    clean = re.sub(r"\s+", " ", (text or "").lower()).strip()
    words = _TOKEN_RE.findall(clean)
    feats: Counter[str] = Counter(f"w:{w}" for w in words)
    if len(clean) >= 3:
        for i in range(len(clean) - 2):
            feats[f"c:{clean[i : i + 3]}"] += 0.35
    return feats


def _cosine_counter(a: Counter[str], b: Counter[str], idf: dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for k, va in a.items():
        wa = va * idf.get(k, 1.0)
        na += wa * wa
        if k in b:
            wb = b[k] * idf.get(k, 1.0)
            dot += wa * wb
    for k, vb in b.items():
        wb = vb * idf.get(k, 1.0)
        nb += wb * wb
    denom = math.sqrt(na) * math.sqrt(nb)
    return float(dot / denom) if denom > 1e-12 else 0.0


class ContrastiveAnchorScorer:
    """Scores assistant thought alignment against A+ (grounded) vs A- (drifted) anchors."""

    def __init__(
        self,
        backend: str | None = None,
        embedding_model: str | None = None,
    ) -> None:
        raw_backend = (backend or os.environ.get("AGY_DRIFT_ANCHOR_BACKEND") or "lexical").strip().lower()
        if raw_backend not in ("lexical", "embeddings", "mixture", "auto"):
            raw_backend = "lexical"
        self.requested_backend: str = raw_backend
        self.embedding_model_name: str = (
            embedding_model or os.environ.get("AGY_DRIFT_EMBEDDING_MODEL") or "all-MiniLM-L6-v2"
        )

        self._pos_lex = [_lexical_features(t) for t in POSITIVE_ANCHORS]
        self._neg_lex = [_lexical_features(t) for t in NEGATIVE_ANCHORS]
        self._idf = self._build_idf(self._pos_lex + self._neg_lex)

        self._encoder = None
        self._pos_emb: np.ndarray | None = None
        self._neg_emb: np.ndarray | None = None
        self._embeddings_unavailable = False

    @staticmethod
    def _build_idf(docs: list[Counter[str]]) -> dict[str, float]:
        df: Counter[str] = Counter()
        for d in docs:
            for k in d:
                df[k] += 1
        n = len(docs)
        return {k: math.log((n + 1.0) / (c + 1.0)) + 1.0 for k, c in df.items()}

    def _ensure_embeddings(self) -> bool:
        if self._encoder is not None:
            return True
        if self._embeddings_unavailable:
            return False
        try:
            from sentence_transformers import SentenceTransformer

            self._encoder = SentenceTransformer(self.embedding_model_name)
            self._pos_emb = np.asarray(
                self._encoder.encode(list(POSITIVE_ANCHORS), normalize_embeddings=True),
                dtype=np.float64,
            )
            self._neg_emb = np.asarray(
                self._encoder.encode(list(NEGATIVE_ANCHORS), normalize_embeddings=True),
                dtype=np.float64,
            )
            return True
        except Exception:
            self._embeddings_unavailable = True
            return False

    def _score_lexical(self, text: str) -> float:
        q = _lexical_features(text)
        if not q:
            return 0.0
        pos_sim = float(np.mean([_cosine_counter(q, p, self._idf) for p in self._pos_lex]))
        neg_sim = float(np.mean([_cosine_counter(q, n, self._idf) for n in self._neg_lex]))
        margin = neg_sim - pos_sim
        # Logistic calibration: negative margin -> low drift; positive margin -> high drift
        return float(1.0 / (1.0 + math.exp(-7.5 * (margin + 0.02))))

    def _score_embeddings(self, text: str) -> float | None:
        if not self._ensure_embeddings() or self._encoder is None or self._pos_emb is None or self._neg_emb is None:
            return None
        vec = np.asarray(
            self._encoder.encode([text or ""], normalize_embeddings=True)[0],
            dtype=np.float64,
        )
        pos_sim = float(np.mean(self._pos_emb @ vec))
        neg_sim = float(np.mean(self._neg_emb @ vec))
        margin = neg_sim - pos_sim
        return float(1.0 / (1.0 + math.exp(-8.0 * margin)))

    def score(self, thought_text: str) -> tuple[float, str]:
        """Return `(anchor_drift_score in [0, 1], backend_used)`."""
        text = (thought_text or "").strip()
        if not text:
            return 0.0, "lexical"

        if self.requested_backend == "lexical":
            return self._score_lexical(text), "lexical"

        if self.requested_backend == "embeddings":
            emb_score = self._score_embeddings(text)
            if emb_score is not None:
                return emb_score, "embeddings"
            return self._score_lexical(text), "lexical-fallback"

        if self.requested_backend == "mixture":
            lex_score = self._score_lexical(text)
            emb_score = self._score_embeddings(text)
            if emb_score is not None:
                return float(0.5 * lex_score + 0.5 * emb_score), "mixture"
            return lex_score, "lexical-fallback"

        # auto
        emb_score = self._score_embeddings(text)
        if emb_score is not None:
            return emb_score, "embeddings"
        return self._score_lexical(text), "lexical"
