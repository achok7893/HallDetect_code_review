"""
HallDetect: reference-free, black-box hallucination detection via decomposed
contrastive entailment (the FED_score).

Public API
----------
>>> from halldetect import HallDetect
>>> scorer = HallDetect(model_path="path/to/extractor.gguf")
>>> result = scorer.score_pair(source_text, response_text)
>>> print(result["fed_score"], result["is_hallucinated"])

``HallDetect`` and ``FEDScorer`` are aliases of the core scorer implemented in
``src.modules.cfs_score``. See the paper "Decomposed Entailment for Factuality
Checking and Hallucination Detection" for the method.
"""
import os
import sys

# Make the repo-root `src` package importable regardless of the caller's CWD.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.modules.cfs_score import (  # noqa: E402
    HallucinationScorer,
    FEDScorer,
    HallDetect,
    build_context_library,
    split_into_chunks,
    safe_geometric_mean,
    CHUNK_GRANULARITIES,
    DEFAULT_THRESHOLD,
)

__all__ = [
    "HallDetect",
    "FEDScorer",
    "HallucinationScorer",
    "build_context_library",
    "split_into_chunks",
    "safe_geometric_mean",
    "CHUNK_GRANULARITIES",
    "DEFAULT_THRESHOLD",
]

__version__ = "0.1.0"
