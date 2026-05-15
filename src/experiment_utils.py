"""Shared experiment utilities for the Bay Bridge Clod project.

Consolidates boilerplate duplicated across experiment scripts:
device detection, API key loading, reproducibility seeds, and
standardized result saving.
"""

from __future__ import annotations

import json
import logging
import os
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    import numpy as np
except ImportError:
    np = None

try:
    import torch
except ImportError:
    torch = None

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


def detect_device() -> str:
    """Auto-detect the best available device: cuda > mps > cpu."""
    if torch is None:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_api_key(env_path: Path | None = None) -> str:
    """Load the Neuronpedia API key from environment or .env file.

    Checks ``NEURONPEDIA_API_KEY`` in the environment first, then
    falls back to parsing the ``.env`` file.

    Parameters
    ----------
    env_path : Path, optional
        Explicit path to the .env file.  Defaults to ``PROJECT_ROOT / ".env"``.

    Returns
    -------
    str
        The API key.

    Raises
    ------
    RuntimeError
        If no API key can be found.
    """
    # 1. Check environment variable first
    key = os.environ.get("NEURONPEDIA_API_KEY")
    if key:
        return key

    # 2. Try .env file
    env_path = env_path or PROJECT_ROOT / ".env"
    if env_path.is_file():
        try:
            from dotenv import load_dotenv
            load_dotenv(env_path)
            key = os.environ.get("NEURONPEDIA_API_KEY")
            if key:
                return key
        except ImportError:
            # Fall back to manual parsing if python-dotenv not available
            pass

        # Manual parse as last resort
        with open(env_path) as f:
            for line in f:
                line = line.strip()
                if line.startswith("NEURONPEDIA_API_KEY="):
                    key = line.split("=", 1)[1].strip().strip("'\"")
                    if key:
                        os.environ["NEURONPEDIA_API_KEY"] = key
                        return key

    raise RuntimeError(
        "NEURONPEDIA_API_KEY not found. Set it as an environment variable "
        f"or add it to {env_path}"
    )


def set_reproducibility_seed(seed: int = 42) -> None:
    """Set random seeds for torch, numpy, and stdlib random."""
    if torch is not None:
        torch.manual_seed(seed)
    random.seed(seed)
    if np is not None:
        np.random.seed(seed)
    logger.info("Reproducibility seed set to %d", seed)


def save_experiment_results(
    data: dict[str, Any],
    output_path: Path,
    *,
    generation_params: dict[str, Any] | None = None,
) -> None:
    """Save experiment results with standardized metadata.

    Adds a ``_metadata`` key with timestamp, keyword list version,
    and optional generation parameters.  Existing keys in *data*
    are never overwritten.

    Parameters
    ----------
    data : dict
        Experiment results to save.
    output_path : Path
        Destination JSON file.
    generation_params : dict, optional
        Generation hyperparameters (temperature, top_p, etc.) to record.
    """
    from src.keyword_utils import KEYWORD_LIST_VERSION

    metadata = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "keyword_list_version": KEYWORD_LIST_VERSION,
    }
    if generation_params:
        metadata["generation_params"] = generation_params

    data["_metadata"] = metadata

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(data, f, indent=2, default=str)

    logger.info("Results saved to %s", output_path)
