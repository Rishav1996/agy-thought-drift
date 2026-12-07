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
from .markov_causal import analyze_markov_and_causality
from .prompt_drift import (
    PROMPT_FEATURE_NAMES,
    PromptDriftScorer,
    PromptExtractor,
)

__version__ = "3.5.0"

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
    "PromptTaskAlignmentScorer",
    "StructuralActionExtractor",
    "TelemetryStore",
    "UnifiedProjectDriftScorer",
]
