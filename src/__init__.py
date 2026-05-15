"""Bay Bridge Clod -- public package exports.

The lightweight utilities are imported eagerly so scripts can use
``import src`` without pulling in torch / TransformerLens. Heavy
feature-analysis symbols are loaded lazily on first access.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

from src.experiment_utils import (
    detect_device,
    load_api_key,
    save_experiment_results,
    set_reproducibility_seed,
)
from src.keyword_utils import (
    EXTENDED_FIXATION_KEYWORDS,
    FIXATION_KEYWORDS,
    KEYWORD_LIST_VERSION,
    count_bay_bridge,
    count_fixation_keywords,
    count_golden_gate,
    count_keywords_deduped,
    get_matched_keywords,
    has_any_keyword,
    has_bay_bridge_specific,
    has_golden_gate,
)
from src.neuronpedia_client import (
    NeuronpediaAuthError,
    NeuronpediaClient,
    NeuronpediaError,
    NeuronpediaRateLimitError,
)
from src.steering_utils import (
    annotate_keyword_counts,
    extract_chat_response_text,
    extract_completion_response_text,
    generate_with_optional_steering,
    summarize_fixation_by_condition,
)

_FEATURE_ANALYSIS_EXPORTS = {
    "GEMMA_2_2B",
    "GEMMA_3_1B",
    "MODEL_REGISTRY",
    "FeatureDiscovery",
    "FeatureSteering",
    "GenerationParams",
    "ModelConfig",
    "ModelManager",
    "activation_heatmap",
    "plot_layer_profile",
}

__all__ = [
    # experiment_utils
    "detect_device",
    "load_api_key",
    "save_experiment_results",
    "set_reproducibility_seed",
    # feature_analysis (lazy)
    *sorted(_FEATURE_ANALYSIS_EXPORTS),
    # keyword_utils
    "EXTENDED_FIXATION_KEYWORDS",
    "FIXATION_KEYWORDS",
    "KEYWORD_LIST_VERSION",
    "count_bay_bridge",
    "count_fixation_keywords",
    "count_golden_gate",
    "count_keywords_deduped",
    "get_matched_keywords",
    "has_any_keyword",
    "has_bay_bridge_specific",
    "has_golden_gate",
    # neuronpedia_client
    "NeuronpediaAuthError",
    "NeuronpediaClient",
    "NeuronpediaError",
    "NeuronpediaRateLimitError",
    # steering_utils
    "annotate_keyword_counts",
    "extract_chat_response_text",
    "extract_completion_response_text",
    "generate_with_optional_steering",
    "summarize_fixation_by_condition",
]


def __getattr__(name: str) -> Any:
    """Lazily import heavy feature-analysis symbols on demand."""
    if name not in _FEATURE_ANALYSIS_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    try:
        module = import_module("src.feature_analysis")
    except ImportError as exc:
        raise ImportError(
            f"Cannot import {name!r} from src.feature_analysis. "
            "Install the torch / transformers / sae-lens dependencies first."
        ) from exc

    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | _FEATURE_ANALYSIS_EXPORTS)
