"""agy-thought-drift: Research-grounded Tri-Modal Drift (Thought 34D + Prompt 16D + Prompt-vs-Task 14D + LLM Judge)."""

from .alignment_drift import (
    ALIGNMENT_FEATURE_NAMES,
    PromptTaskAlignmentExtractor,
    PromptTaskAlignmentScorer,
)
from .anchors import ContrastiveAnchorScorer
from .changepoint import OfflinePELTSegmenter, OnlineBOCPD
from .db import TelemetryStore
from .extractors import (
    ACTION_FEATURE_NAMES,
    ALL_FEATURE_NAMES,
    LINGUISTIC_FEATURE_NAMES,
    LinguisticExtractor,
    StructuralActionExtractor,
)
from .fusion import UnifiedProjectDriftScorer
from .ground_truth import compute_turn_ground_truth, cross_verify_judgment
from .markov_causal import analyze_markov_and_causality
from .prompt_drift import (
    PROMPT_FEATURE_NAMES,
    PromptDriftScorer,
    PromptExtractor,
)

__version__ = "3.7.0"

__all__ = [
    "__version__",
    "ACTION_FEATURE_NAMES",
    "ALIGNMENT_FEATURE_NAMES",
    "ALL_FEATURE_NAMES",
    "LINGUISTIC_FEATURE_NAMES",
    "PROMPT_FEATURE_NAMES",
    "ContrastiveAnchorScorer",
    "LinguisticExtractor",
    "OfflinePELTSegmenter",
    "OnlineBOCPD",
    "PromptDriftScorer",
    "PromptExtractor",
    "PromptTaskAlignmentExtractor",
    "analyze_markov_and_causality",
    "compute_turn_ground_truth",
    "cross_verify_judgment",
    "PromptTaskAlignmentScorer",
    "StructuralActionExtractor",
    "TelemetryStore",
    "UnifiedProjectDriftScorer",
]
