"""agy-thought-drift: Research-grounded 34D thought drift & change-point engine."""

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

__version__ = "2.1.0"

__all__ = [
    "__version__",
    "ACTION_FEATURE_NAMES",
    "ALL_FEATURE_NAMES",
    "LINGUISTIC_FEATURE_NAMES",
    "ContrastiveAnchorScorer",
    "LinguisticExtractor",
    "OfflinePELTSegmenter",
    "OnlineBOCPD",
    "StructuralActionExtractor",
    "TelemetryStore",
    "UnifiedProjectDriftScorer",
]
