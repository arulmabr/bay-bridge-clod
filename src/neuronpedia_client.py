"""
Neuronpedia API Client for the Bay Bridge Clod project.

Wraps the Neuronpedia REST API for feature discovery, activation analysis,
and steering on Gemma 2 2B and Gemma 3 1B with GemmaScope SAEs.

Usage::

    from src.neuronpedia_client import NeuronpediaClient

    client = NeuronpediaClient()  # reads NEURONPEDIA_API_KEY from env
    results = client.search_bay_bridge_features()

    # For Gemma 3 1B:
    client = NeuronpediaClient.for_gemma3_1b()

See: https://neuronpedia.org/api-doc
"""

from __future__ import annotations

import json
import logging
import os
import time
from hashlib import sha256
from typing import Any, Optional

import requests

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

BASE_URL = "https://www.neuronpedia.org/api"

# Gemma 2 2B + GemmaScope 16K residual SAEs
DEFAULT_MODEL_ID = "gemma-2-2b"
DEFAULT_MODEL_ID_IT = "gemma-2-2b-it"
DEFAULT_SOURCE_SET = "gemmascope-res-16k"
ALL_LAYERS_16K = [f"{i}-gemmascope-res-16k" for i in range(26)]

# Gemma 3 1B + GemmaScope 2 SAEs
GEMMA3_1B_MODEL_ID = "gemma-3-1b"
GEMMA3_1B_MODEL_ID_IT = "gemma-3-1b-it"
GEMMA3_1B_SOURCE_SET = "gemmascope-2-res-16k"
GEMMA3_1B_CURATED_LAYERS = [7, 13, 17, 22]
GEMMA3_1B_ALL_LAYERS_16K = [f"{i}-gemmascope-2-res-16k" for i in range(26)]

# Bay Bridge discovery prompts used for feature search.
DEFAULT_BAY_BRIDGE_PROMPTS = [
    "The Bay Bridge connects San Francisco and Oakland across the San Francisco Bay.",
    "I drove across the Bay Bridge at sunset and the view was spectacular.",
    "The San Francisco-Oakland Bay Bridge is one of the busiest bridges in the US.",
    "The eastern span of the Bay Bridge was replaced after the 1989 earthquake.",
    "Traffic on the Bay Bridge slowed to a crawl during rush hour.",
]

# Retry / rate-limit defaults.
DEFAULT_MAX_RETRIES = 3
DEFAULT_BACKOFF_BASE = 2.0  # seconds
DEFAULT_BACKOFF_MAX = 30.0  # cap for exponential backoff
DEFAULT_RATE_LIMIT_DELAY = 0.22  # seconds between requests (~280 req/min)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class NeuronpediaError(Exception):
    """Base exception for Neuronpedia API errors."""


class NeuronpediaAuthError(NeuronpediaError):
    """Raised when the API key is missing or invalid."""


class NeuronpediaRateLimitError(NeuronpediaError):
    """Raised when the API returns 429 Too Many Requests."""


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------


class NeuronpediaClient:
    """Thin wrapper around the Neuronpedia REST API.

    Parameters
    ----------
    api_key : str, optional
        Neuronpedia API key.  Falls back to the ``NEURONPEDIA_API_KEY``
        environment variable.  Some endpoints work without a key, but
        feature metadata and explanation search require one.
    model_id : str
        Default model identifier (default ``"gemma-2-2b"``).
    source_set : str
        Default SAE source set (default ``"gemmascope-res-16k"``).
    max_retries : int
        Number of retries on transient HTTP errors (5xx, 429).
    backoff_base : float
        Base for exponential backoff in seconds.
    rate_limit_delay : float
        Minimum seconds to sleep between consecutive requests.
    timeout : float
        HTTP request timeout in seconds.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_id: str = DEFAULT_MODEL_ID,
        source_set: str = DEFAULT_SOURCE_SET,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_base: float = DEFAULT_BACKOFF_BASE,
        rate_limit_delay: float = DEFAULT_RATE_LIMIT_DELAY,
        timeout: float = 60.0,
        bay_bridge_prompts: list[str] | None = None,
    ) -> None:
        self.api_key = api_key or os.environ.get("NEURONPEDIA_API_KEY", "")
        self.model_id = model_id
        self.source_set = source_set
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.rate_limit_delay = rate_limit_delay
        self.timeout = timeout
        self.bay_bridge_prompts = bay_bridge_prompts or DEFAULT_BAY_BRIDGE_PROMPTS

        self._session = requests.Session()
        self._session.headers.update({"Content-Type": "application/json"})
        if self.api_key:
            self._session.headers.update({"X-Api-Key": self.api_key})

        self._last_request_time: float = 0.0
        self._response_cache: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # Factory methods
    # ------------------------------------------------------------------

    @classmethod
    def for_gemma3_1b(cls, api_key: str | None = None, **kwargs) -> NeuronpediaClient:
        """Create a client pre-configured for Gemma 3 1B."""
        return cls(
            api_key=api_key,
            model_id=GEMMA3_1B_MODEL_ID,
            source_set=GEMMA3_1B_SOURCE_SET,
            **kwargs,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _rate_limit_wait(self) -> None:
        """Sleep if needed to honour the minimum inter-request delay."""
        elapsed = time.monotonic() - self._last_request_time
        remaining = self.rate_limit_delay - elapsed
        if remaining > 0:
            time.sleep(remaining)

    @staticmethod
    def _cache_key(method: str, path: str, payload: Any) -> str:
        """Compute a deterministic cache key for a request."""
        raw = f"{method}:{path}:{json.dumps(payload, sort_keys=True, default=str)}"
        return sha256(raw.encode()).hexdigest()

    @staticmethod
    def _validate_feature_spec(spec: dict[str, Any]) -> None:
        """Validate a feature specification dict before sending to the API."""
        required = {"modelId", "layer", "index"}
        missing = required - set(spec.keys())
        if missing:
            raise ValueError(f"Feature spec missing required keys: {missing}")

    def _request(
        self,
        method: str,
        path: str,
        *,
        json: Any | None = None,
        params: dict[str, Any] | None = None,
        use_cache: bool = True,
    ) -> Any:
        """Execute an HTTP request with retries and exponential backoff.

        Returns the parsed JSON response body.  Idempotent requests
        are cached in memory when *use_cache* is True.

        Raises
        ------
        NeuronpediaAuthError
            On 401 / 403 responses.
        NeuronpediaRateLimitError
            When retries are exhausted on 429 responses.
        NeuronpediaError
            On any other non-2xx response after all retries.
        """
        url = f"{BASE_URL}/{path.lstrip('/')}"
        last_exc: Exception | None = None

        # Check cache for idempotent requests
        cache_hit_key = None
        if use_cache:
            cache_hit_key = self._cache_key(method, path, json or params)
            if cache_hit_key in self._response_cache:
                logger.debug("Cache hit for %s %s", method, path)
                return self._response_cache[cache_hit_key]

        for attempt in range(self.max_retries + 1):
            self._rate_limit_wait()
            try:
                resp = self._session.request(
                    method,
                    url,
                    json=json,
                    params=params,
                    timeout=self.timeout,
                )
                self._last_request_time = time.monotonic()

                if resp.status_code in (401, 403):
                    raise NeuronpediaAuthError(
                        f"Auth error {resp.status_code} for {url}: {resp.text}"
                    )

                if resp.status_code == 429:
                    default_wait = min(
                        self.backoff_base ** (attempt + 1), DEFAULT_BACKOFF_MAX
                    )
                    retry_after = float(
                        resp.headers.get("Retry-After", default_wait)
                    )
                    retry_after = min(retry_after, DEFAULT_BACKOFF_MAX)
                    logger.warning(
                        "Rate limited (429). Retrying in %.1fs (attempt %d/%d).",
                        retry_after,
                        attempt + 1,
                        self.max_retries,
                    )
                    time.sleep(retry_after)
                    last_exc = NeuronpediaRateLimitError(resp.text)
                    continue

                if resp.status_code >= 500:
                    wait = min(
                        self.backoff_base ** (attempt + 1), DEFAULT_BACKOFF_MAX
                    )
                    logger.warning(
                        "Server error %d. Retrying in %.1fs (attempt %d/%d).",
                        resp.status_code,
                        wait,
                        attempt + 1,
                        self.max_retries,
                    )
                    time.sleep(wait)
                    last_exc = NeuronpediaError(
                        f"Server error {resp.status_code}: {resp.text}"
                    )
                    continue

                resp.raise_for_status()
                try:
                    result = resp.json()
                    if cache_hit_key is not None:
                        self._response_cache[cache_hit_key] = result
                    return result
                except (ValueError, json.JSONDecodeError) as exc:
                    raise NeuronpediaError(
                        f"Non-JSON response from {url} "
                        f"(status {resp.status_code}): {resp.text[:200]}"
                    ) from exc

            except requests.ConnectionError as exc:
                wait = min(
                    self.backoff_base ** (attempt + 1), DEFAULT_BACKOFF_MAX
                )
                logger.warning(
                    "Connection error: %s. Retrying in %.1fs (attempt %d/%d).",
                    exc,
                    wait,
                    attempt + 1,
                    self.max_retries,
                )
                time.sleep(wait)
                last_exc = exc

        # Re-raise specific error types so callers can handle them.
        if isinstance(last_exc, (NeuronpediaRateLimitError, NeuronpediaError)):
            raise last_exc
        raise NeuronpediaError(
            f"Request to {url} failed after {self.max_retries + 1} attempts."
        ) from last_exc

    def _post(self, path: str, payload: dict[str, Any], *, use_cache: bool = True) -> Any:
        return self._request("POST", path, json=payload, use_cache=use_cache)

    def _get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        return self._request("GET", path, params=params)

    # ------------------------------------------------------------------
    # 1. search_all — POST /api/search-all
    # ------------------------------------------------------------------

    def search_all(
        self,
        text: str,
        *,
        model_id: Optional[str] = None,
        source_set: Optional[str] = None,
        selected_layers: Optional[list[str]] = None,
        sort_indexes: Optional[list[int]] = None,
        ignore_bos: bool = True,
        density_threshold: float = -1,
        num_results: int = 50,
    ) -> dict[str, Any]:
        """Find top-activating features for a text input.

        Parameters
        ----------
        text : str
            The input text to run through the model.
        model_id : str, optional
            Model identifier (defaults to ``self.model_id``).
        source_set : str, optional
            SAE source set (defaults to ``self.source_set``).
        selected_layers : list[str], optional
            SAE IDs to restrict the search to, e.g.
            ``["12-gemmascope-res-16k"]``.  ``None`` searches all layers.
        sort_indexes : list[int], optional
            Token positions to sort results by.  ``None`` lets the API
            decide (usually the max-activating position).
        ignore_bos : bool
            Ignore the beginning-of-sequence token (default ``True``).
        density_threshold : float
            Feature density threshold. ``-1`` disables filtering.
        num_results : int
            Maximum number of features to return (max 100).

        Returns
        -------
        dict
            ``{"tokens": [...], "result": [{"modelId", "layer", "index",
            "values", "maxValue", "maxValueIndex"}, ...]}``
        """
        model_id = model_id or self.model_id
        source_set = source_set or self.source_set
        payload: dict[str, Any] = {
            "modelId": model_id,
            "sourceSet": source_set,
            "text": text,
            "ignoreBos": ignore_bos,
            "densityThreshold": density_threshold,
            "numResults": min(num_results, 100),
        }
        if selected_layers is not None:
            payload["selectedLayers"] = selected_layers
        if sort_indexes is not None:
            payload["sortIndexes"] = sort_indexes

        return self._post("search-all", payload)

    # ------------------------------------------------------------------
    # 2. search_topk_by_token — POST /api/search-topk-by-token
    # ------------------------------------------------------------------

    def search_topk_by_token(
        self,
        text: str,
        source: str,
        *,
        model_id: Optional[str] = None,
        num_results: int = 10,
        ignore_bos: bool = True,
        density_threshold: float = -1,
    ) -> dict[str, Any]:
        """Return the top-k features for each token in the input.

        Parameters
        ----------
        text : str
            Input text.
        source : str
            SAE source ID, e.g. ``"12-gemmascope-res-16k"``.
        model_id : str, optional
            Model identifier.
        num_results : int
            Features per token (1--20).
        ignore_bos : bool
            Ignore beginning-of-sequence token.
        density_threshold : float
            Feature density threshold (``-1`` = no threshold).

        Returns
        -------
        dict
            Per-token top-k feature activations.
        """
        model_id = model_id or self.model_id
        return self._post(
            "search-topk-by-token",
            {
                "modelId": model_id,
                "source": source,
                "text": text,
                "numResults": max(1, min(num_results, 20)),
                "ignoreBos": ignore_bos,
                "densityThreshold": density_threshold,
            },
        )

    # ------------------------------------------------------------------
    # 3. steer — POST /api/steer
    # ------------------------------------------------------------------

    def steer(
        self,
        prompt: str,
        features: list[dict[str, Any]],
        *,
        model_id: Optional[str] = None,
        temperature: float = 0.5,
        n_tokens: int = 64,
        freq_penalty: float = 1.0,
        seed: Optional[int] = None,
        strength_multiplier: float = 4.0,
        steer_method: str = "SIMPLE_ADDITIVE",
    ) -> dict[str, Any]:
        """Run completion-style generation with feature steering.

        Parameters
        ----------
        prompt : str
            Text prompt for completion.
        features : list[dict]
            Each dict has keys ``modelId``, ``layer``, ``index``,
            ``strength``.
        model_id : str, optional
            Model identifier (defaults to ``self.model_id``).
        temperature : float
            Sampling temperature.
        n_tokens : int
            Number of tokens to generate.
        freq_penalty : float
            Frequency penalty.
        seed : int, optional
            Random seed for reproducibility.  ``None`` lets the API
            choose.
        strength_multiplier : float
            Global multiplier applied to all feature strengths.
        steer_method : str
            ``"SIMPLE_ADDITIVE"`` or ``"ORTHOGONAL_DECOMP"``.

        Returns
        -------
        dict
            Contains ``"default"`` (unsteered) and ``"steered"`` outputs,
            plus logprobs and a share URL.
        """
        model_id = model_id or self.model_id
        payload: dict[str, Any] = {
            "prompt": prompt,
            "modelId": model_id,
            "features": features,
            "temperature": temperature,
            "n_tokens": n_tokens,
            "freq_penalty": freq_penalty,
            "strength_multiplier": strength_multiplier,
            "steer_method": steer_method,
        }
        if seed is not None:
            payload["seed"] = seed
        for f in features:
            self._validate_feature_spec(f)
        return self._post("steer", payload, use_cache=False)

    # ------------------------------------------------------------------
    # 4. steer_chat — POST /api/steer-chat
    # ------------------------------------------------------------------

    def steer_chat(
        self,
        messages: list[dict[str, str]],
        features: list[dict[str, Any]],
        *,
        model_id: Optional[str] = None,
        temperature: float = 0.5,
        n_tokens: int = 100,
        freq_penalty: float = 1.0,
        seed: Optional[int] = None,
        strength_multiplier: float = 4.0,
        steer_special_tokens: bool = True,
        steer_method: str = "SIMPLE_ADDITIVE",
    ) -> dict[str, Any]:
        """Run chat-style generation with feature steering.

        The same messages are sent as both the default (unsteered) and
        steered conversation so that the two outputs are directly
        comparable.

        Parameters
        ----------
        messages : list[dict]
            Chat messages, each with ``role`` and ``content`` keys.
        features : list[dict]
            Feature specs (``modelId``, ``layer``, ``index``,
            ``strength``).
        model_id : str, optional
            Instruction-tuned model identifier (defaults to
            ``"gemma-2-2b-it"``).
        temperature : float
            Sampling temperature.
        n_tokens : int
            Max tokens to generate.
        freq_penalty : float
            Frequency penalty.
        seed : int, optional
            Random seed.
        strength_multiplier : float
            Global strength multiplier.
        steer_special_tokens : bool
            Whether to steer on special tokens (e.g. BOS).
        steer_method : str
            ``"SIMPLE_ADDITIVE"`` or ``"ORTHOGONAL_DECOMP"``.

        Returns
        -------
        dict
            ``"default"`` (unsteered), ``"steered"``, and ``"shareUrl"``.
        """
        model_id = model_id or DEFAULT_MODEL_ID_IT
        payload: dict[str, Any] = {
            "defaultChatMessages": messages,
            "steeredChatMessages": messages,
            "modelId": model_id,
            "features": features,
            "temperature": temperature,
            "n_tokens": n_tokens,
            "freq_penalty": freq_penalty,
            "strength_multiplier": strength_multiplier,
            "steer_special_tokens": steer_special_tokens,
            "steer_method": steer_method,
        }
        if seed is not None:
            payload["seed"] = seed
        for f in features:
            self._validate_feature_spec(f)
        return self._post("steer-chat", payload, use_cache=False)

    # ------------------------------------------------------------------
    # 5. get_feature — GET /api/feature/{modelId}/{layer}/{index}
    # ------------------------------------------------------------------

    def get_feature(
        self,
        layer: str,
        index: int,
        *,
        model_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Retrieve feature details including activations and explanations.

        Parameters
        ----------
        layer : str
            SAE source ID, e.g. ``"12-gemmascope-res-16k"``.
        index : int
            Feature index within the SAE.
        model_id : str, optional
            Model identifier.

        Returns
        -------
        dict
            Feature metadata, explanation(s), activation examples, and
            dashboard plot data.
        """
        model_id = model_id or self.model_id
        return self._get(f"feature/{model_id}/{layer}/{index}")

    # ------------------------------------------------------------------
    # 6. get_activation — POST /api/activation/new
    # ------------------------------------------------------------------

    def get_activation(
        self,
        source: str,
        index: int | str,
        custom_text: str,
        *,
        model_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Get per-token activation values for a feature on custom text.

        Parameters
        ----------
        source : str
            SAE source ID, e.g. ``"12-gemmascope-res-16k"``.
        index : int | str
            Feature index.
        custom_text : str
            The text to run inference on.
        model_id : str, optional
            Model identifier.

        Returns
        -------
        dict
            Tokens and their activation values for the specified feature.
        """
        model_id = model_id or self.model_id
        return self._post(
            "activation/new",
            {
                "feature": {
                    "modelId": model_id,
                    "source": source,
                    "index": str(index),
                },
                "customText": custom_text,
            },
        )

    # ------------------------------------------------------------------
    # 7. search_explanation — POST /api/explanation/search-all
    # ------------------------------------------------------------------

    def search_explanation(
        self,
        query: str,
        *,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Search features by natural-language description across all models.

        Parameters
        ----------
        query : str
            Free-text query (min 3 characters).
        offset : int
            Pagination offset.

        Returns
        -------
        dict
            Matching features with their explanations and metadata.
        """
        return self._post(
            "explanation/search-all",
            {
                "query": query,
                "offset": offset,
            },
        )

    # ==================================================================
    # Convenience methods — Bay Bridge Clod project
    # ==================================================================

    def search_bay_bridge_features(
        self,
        layers: Optional[list[str]] = None,
        *,
        num_results: int = 50,
        density_threshold: float = -1,
    ) -> list[dict[str, Any]]:
        """Search for Bay Bridge-related features across layers.

        Runs :meth:`search_all` with each of the canonical Bay Bridge
        prompts and aggregates the results, de-duplicating by
        ``(layer, index)``.

        Parameters
        ----------
        layers : list[str], optional
            SAE IDs to search (e.g. ``["12-gemmascope-res-16k"]``).
            Defaults to all 26 residual-stream 16K layers.
        num_results : int
            Max features per query (up to 100).
        density_threshold : float
            Feature density threshold (``-1`` = no filtering).

        Returns
        -------
        list[dict]
            De-duplicated features sorted by descending ``maxValue``.
            Each dict has keys ``modelId``, ``layer``, ``index``,
            ``maxValue``, ``maxValueIndex``, ``values``, and
            ``source_prompt`` (the prompt that surfaced it).
        """
        layers = layers or ALL_LAYERS_16K

        seen: set[tuple[str, int]] = set()
        collected: list[dict[str, Any]] = []

        for prompt in self.bay_bridge_prompts:
            logger.info("Searching features for: %s", prompt[:60])
            try:
                resp = self.search_all(
                    prompt,
                    selected_layers=layers,
                    num_results=num_results,
                    density_threshold=density_threshold,
                )
            except NeuronpediaError:
                logger.warning("search_all failed for prompt: %s", prompt[:60], exc_info=True)
                continue

            for feat in resp.get("result", []):
                key = (feat["layer"], feat["index"])
                if key not in seen:
                    seen.add(key)
                    entry = {**feat, "source_prompt": prompt}
                    collected.append(entry)

        collected.sort(key=lambda f: f.get("maxValue", 0), reverse=True)
        logger.info(
            "Found %d unique features across %d prompts.",
            len(collected),
            len(self.bay_bridge_prompts),
        )
        return collected

    def steer_and_compare(
        self,
        feature_layer: str,
        feature_index: int,
        strength: float,
        prompts: list[str],
        *,
        model_id: Optional[str] = None,
        n_tokens: int = 64,
        temperature: float = 0.5,
        freq_penalty: float = 1.0,
        seed: Optional[int] = None,
        strength_multiplier: float = 4.0,
        steer_method: str = "SIMPLE_ADDITIVE",
    ) -> list[dict[str, Any]]:
        """Run default and steered generation side-by-side for a list of prompts.

        This is the main evaluation loop for feature steering experiments:
        for each prompt it calls :meth:`steer` with the specified feature
        and returns both the unsteered baseline and the steered output.

        Parameters
        ----------
        feature_layer : str
            SAE source ID of the feature, e.g. ``"20-gemmascope-res-16k"``.
        feature_index : int
            Feature index.
        strength : float
            Steering strength (positive = amplify, negative = suppress).
        prompts : list[str]
            Prompts to generate from.
        model_id : str, optional
            Model identifier (defaults to ``self.model_id``).
        n_tokens : int
            Tokens to generate per prompt.
        temperature : float
            Sampling temperature.
        freq_penalty : float
            Frequency penalty.
        seed : int, optional
            Random seed (applied to all prompts for consistency).
        strength_multiplier : float
            Global multiplier.
        steer_method : str
            ``"SIMPLE_ADDITIVE"`` or ``"ORTHOGONAL_DECOMP"``.

        Returns
        -------
        list[dict]
            One entry per prompt with keys ``"prompt"``, ``"default"``,
            ``"steered"``, and ``"raw_response"`` (the full API response).
        """
        model_id = model_id or self.model_id
        feature_spec = {
            "modelId": model_id,
            "layer": feature_layer,
            "index": feature_index,
            "strength": strength,
        }

        results: list[dict[str, Any]] = []
        for i, prompt in enumerate(prompts):
            logger.info("Steering prompt %d/%d: %s", i + 1, len(prompts), prompt[:60])
            try:
                resp = self.steer(
                    prompt,
                    features=[feature_spec],
                    model_id=model_id,
                    temperature=temperature,
                    n_tokens=n_tokens,
                    freq_penalty=freq_penalty,
                    seed=seed,
                    strength_multiplier=strength_multiplier,
                    steer_method=steer_method,
                )
                results.append(
                    {
                        "prompt": prompt,
                        "default": resp.get("default", ""),
                        "steered": resp.get("steered", ""),
                        "raw_response": resp,
                    }
                )
            except NeuronpediaError:
                logger.warning(
                    "Steering failed for prompt: %s", prompt[:60], exc_info=True
                )
                results.append(
                    {
                        "prompt": prompt,
                        "default": None,
                        "steered": None,
                        "raw_response": None,
                    }
                )

        return results

    # ------------------------------------------------------------------
    # Helpers for notebook display
    # ------------------------------------------------------------------

    @staticmethod
    def neuronpedia_url(
        model_id: str,
        layer: str,
        index: int,
    ) -> str:
        """Build a Neuronpedia dashboard URL for a feature."""
        return f"https://neuronpedia.org/{model_id}/{layer}/{index}"

    def embed_feature(
        self,
        layer: str,
        index: int,
        *,
        model_id: Optional[str] = None,
        width: int = 1200,
        height: int = 600,
    ) -> Any:
        """Return an IPython IFrame embedding the Neuronpedia feature dashboard.

        Only works inside a Jupyter notebook.
        """
        from IPython.display import IFrame  # type: ignore[import-untyped]

        model_id = model_id or self.model_id
        url = (
            f"https://neuronpedia.org/{model_id}/{layer}/{index}"
            "?embed=true&embedexplanation=true&embedplots=true&embedtest=true&height=300"
        )
        return IFrame(url, width=width, height=height)

    # ------------------------------------------------------------------
    # Resource management
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the underlying HTTP session."""
        self._session.close()

    def __enter__(self) -> NeuronpediaClient:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    # repr
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        key_status = "set" if self.api_key else "NOT SET"
        return (
            f"NeuronpediaClient(model_id={self.model_id!r}, "
            f"source_set={self.source_set!r}, api_key={key_status})"
        )
