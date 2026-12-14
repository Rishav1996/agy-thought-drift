"""agy-thought-drift: Research-grounded Tri-Modal Drift (Thought 34D + Prompt 16D + Prompt-vs-Task 14D + LLM Judge).

Public names are resolved lazily (PEP 562) so lightweight entry points such as
`python -m agy_thought_drift.hook` never import NumPy / SciPy / scikit-learn.
"""

from __future__ import annotations

import importlib
from typing import Any

__version__ = "3.10.0"

_LAZY_EXPORTS: dict[str, str] = {
    "ALIGNMENT_FEATURE_NAMES": ".alignment_drift",
    "PromptTaskAlignmentExtractor": ".alignment_drift",
    "PromptTaskAlignmentScorer": ".alignment_drift",
    "ContrastiveAnchorScorer": ".anchors",
    "OfflinePELTSegmenter": ".changepoint",
    "TelemetryStore": ".db",
    "ACTION_FEATURE_NAMES": ".extractors",
    "ALL_FEATURE_NAMES": ".extractors",
    "LINGUISTIC_FEATURE_NAMES": ".extractors",
    "LinguisticExtractor": ".extractors",
    "StructuralActionExtractor": ".extractors",
    "UnifiedProjectDriftScorer": ".fusion",
    "compute_turn_ground_truth": ".ground_truth",
    "cross_verify_judgment": ".ground_truth",
    "analyze_markov_and_causality": ".markov_causal",
    "PROMPT_FEATURE_NAMES": ".prompt_drift",
    "PromptDriftScorer": ".prompt_drift",
    "PromptExtractor": ".prompt_drift",
}

__all__ = ["__version__", *sorted(_LAZY_EXPORTS)]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(target, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(list(globals()) + list(_LAZY_EXPORTS))
