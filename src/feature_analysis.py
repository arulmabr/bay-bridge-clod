"""
Feature analysis module for the Bay Bridge Clod project.

Replicates Golden Gate Claude feature steering on Gemma 2 2B and
Gemma 3 1B using TransformerLens + SAELens. Provides feature discovery,
comparison, and steering capabilities for SAE-extracted features
from GemmaScope / GemmaScope 2 residual stream dictionaries.

Supported models:
    - Gemma 2 2B (d_model=2304, 26 layers, GemmaScope SAEs)
    - Gemma 3 1B (d_model=1152, 26 layers, GemmaScope 2 SAEs)
"""

from __future__ import annotations

import gc
import logging
from dataclasses import dataclass
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from tqdm import tqdm

from src.experiment_utils import detect_device as _detect_device

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Model configuration
# ---------------------------------------------------------------------------

HOOK_TEMPLATE = "blocks.{layer}.hook_resid_post"


@dataclass(frozen=True)
class ModelConfig:
    """Architecture and SAE parameters for a supported model family."""

    model_name: str
    it_model_name: str
    d_model: int
    n_layers: int
    sae_release: str
    sae_id_template: str  # Python format string with {layer} and {width}
    curated_layers: tuple[int, ...] | None  # Recommended layers, or None for all
    neuronpedia_model_id: str
    neuronpedia_source_set: str


GEMMA_2_2B = ModelConfig(
    model_name="gemma-2-2b",
    it_model_name="gemma-2-2b-it",
    d_model=2304,
    n_layers=26,
    sae_release="gemma-scope-2b-pt-res-canonical",
    sae_id_template="layer_{layer}/width_{width}/canonical",
    curated_layers=None,
    neuronpedia_model_id="gemma-2-2b",
    neuronpedia_source_set="gemmascope-res-16k",
)

GEMMA_3_1B = ModelConfig(
    model_name="google/gemma-3-1b-pt",
    it_model_name="google/gemma-3-1b-it",
    d_model=1152,
    n_layers=26,
    sae_release="gemma-scope-2-1b-pt-res-all",
    sae_id_template="layer_{layer}_width_{width}_l0_medium",
    curated_layers=(7, 13, 17, 22),
    neuronpedia_model_id="gemma-3-1b",
    neuronpedia_source_set="gemmascope-2-res-16k",
)

MODEL_REGISTRY: dict[str, ModelConfig] = {
    "gemma-2-2b": GEMMA_2_2B,
    "gemma-2-2b-it": GEMMA_2_2B,
    "google/gemma-3-1b-pt": GEMMA_3_1B,
    "google/gemma-3-1b-it": GEMMA_3_1B,
}

# Backward-compatible aliases
GEMMA_2B_LAYERS = GEMMA_2_2B.n_layers
GEMMA_2B_D_MODEL = GEMMA_2_2B.d_model
GEMMA_2B_MODEL_NAME = GEMMA_2_2B.model_name
GEMMA_2B_IT_MODEL_NAME = GEMMA_2_2B.it_model_name
SAE_RELEASE = GEMMA_2_2B.sae_release


# ---------------------------------------------------------------------------
# Generation parameters
# ---------------------------------------------------------------------------

@dataclass
class GenerationParams:
    """Parameters for text generation."""

    temperature: float = 0.7
    top_p: float = 0.9
    stop_at_eos: bool = True


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_prepend_bos(sae) -> bool:
    """Safely retrieve prepend_bos from an SAE config.

    Handles both attribute access (sae-lens < 6.39) and dict-style
    metadata access (sae-lens >= 6.39).
    """
    cfg = sae.cfg
    # Direct attribute on cfg
    if hasattr(cfg, "prepend_bos"):
        return cfg.prepend_bos
    # Metadata may be a dict or an object
    metadata = getattr(cfg, "metadata", None)
    if metadata is not None:
        if isinstance(metadata, dict):
            return metadata.get("prepend_bos", True)
        if hasattr(metadata, "prepend_bos"):
            return metadata.prepend_bos
    return True  # safe default


def _encode_activations(sae, activations: torch.Tensor) -> torch.Tensor:
    """Encode residual-stream activations through an SAE.

    Handles dtype mismatches between the SAE weights and activations.
    """
    if hasattr(sae, "W_enc") and sae.W_enc.dtype != activations.dtype:
        activations = activations.to(sae.W_enc.dtype)
    return sae.encode(activations)


def _empty_cache(device: str) -> None:
    """Free device memory for the current accelerator."""
    if device == "cuda":
        torch.cuda.empty_cache()
    elif device == "mps":
        torch.mps.empty_cache()
    gc.collect()


# ===================================================================
# ModelManager
# ===================================================================

class ModelManager:
    """Manages the HookedSAETransformer model and GemmaScope SAEs.

    Handles lazy loading, tokenization, activation extraction, and
    per-layer SAE caching with memory-aware teardown for Apple Silicon.

    Parameters
    ----------
    model_name : str or ModelConfig
        TransformerLens model name or a ``ModelConfig`` instance.
        Defaults to Gemma 2 2B.
    device : str or None
        Device string. ``None`` triggers auto-detection (cuda > mps > cpu).
    dtype : str
        Model dtype — ``"bfloat16"`` keeps memory low on 16 GB MPS.
    """

    def __init__(
        self,
        model_name: str | ModelConfig = GEMMA_2_2B,
        device: Optional[str] = None,
        dtype: str = "bfloat16",
    ) -> None:
        if isinstance(model_name, ModelConfig):
            self.config = model_name
            self.model_name = model_name.model_name
        elif model_name in MODEL_REGISTRY:
            self.config = MODEL_REGISTRY[model_name]
            self.model_name = model_name
        else:
            self.config = None
            self.model_name = model_name
            logger.warning(
                "Model %r not in MODEL_REGISTRY; SAE loading may require "
                "manual configuration.",
                model_name,
            )
        self.device = device or _detect_device()
        self.dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype
        self.model = None
        self._sae_cache: dict[tuple[int, str], object] = {}

    @property
    def n_layers(self) -> int:
        """Number of layers in the model."""
        if self.config is not None:
            return self.config.n_layers
        if self.model is not None:
            return self.model.cfg.n_layers
        raise RuntimeError(
            "Cannot determine n_layers: no ModelConfig and model not loaded."
        )

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------

    def load_model(self) -> None:
        """Load the model as a ``HookedSAETransformer``.

        Falls back to ``HookedTransformer`` from transformer_lens if
        HookedSAETransformer is unavailable.
        """
        if self.model is not None:
            logger.info("Model already loaded — skipping.")
            return

        logger.info(
            "Loading %s on %s (%s)...", self.model_name, self.device, self.dtype
        )

        try:
            from sae_lens import HookedSAETransformer

            self.model = HookedSAETransformer.from_pretrained(
                self.model_name,
                device=self.device,
                dtype=self.dtype,
            )
        except Exception:
            logger.warning(
                "HookedSAETransformer unavailable — falling back to HookedTransformer."
            )
            from transformer_lens import HookedTransformer

            self.model = HookedTransformer.from_pretrained(
                self.model_name,
                device=self.device,
                dtype=self.dtype,
            )

        logger.info("Model loaded successfully.")

    # ------------------------------------------------------------------
    # SAE loading
    # ------------------------------------------------------------------

    def load_sae(self, layer: int, width: str = "16k") -> object:
        """Load a GemmaScope SAE for a residual-stream layer.

        Uses the ``ModelConfig`` to determine the correct SAE release
        and ID format.  For Gemma 2 2B the ID is
        ``layer_{N}/width_{W}/canonical``; for Gemma 3 1B it is
        ``layer_{N}_width_{W}_l0_medium``.

        Parameters
        ----------
        layer : int
            Layer index (0-25 for both Gemma 2 2B and Gemma 3 1B).
        width : str
            Dictionary width label (default ``"16k"``).

        Returns
        -------
        sae_lens.SAE
            The loaded SAE object, cached for reuse.
        """
        cache_key = (layer, width)
        if cache_key in self._sae_cache:
            return self._sae_cache[cache_key]

        from sae_lens import SAE

        if self.config is None:
            raise ValueError(
                f"No ModelConfig for {self.model_name!r}. "
                "Pass a ModelConfig or use a registered model name."
            )

        release = self.config.sae_release
        sae_id = self.config.sae_id_template.format(layer=layer, width=width)
        logger.info("Loading SAE: %s / %s", release, sae_id)

        try:
            sae = SAE.from_pretrained(
                release=release,
                sae_id=sae_id,
                device=self.device,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load SAE release={release!r}, sae_id={sae_id!r}. "
                f"Check that the release exists on HuggingFace and the "
                f"sae_id format matches the repository layout."
            ) from exc

        self._sae_cache[cache_key] = sae
        return sae

    def evict_sae(self, layer: int, width: str = "16k") -> None:
        """Remove a cached SAE and free its memory."""
        cache_key = (layer, width)
        sae = self._sae_cache.pop(cache_key, None)
        if sae is not None:
            del sae
        _empty_cache(self.device)

    # ------------------------------------------------------------------
    # Tokenization
    # ------------------------------------------------------------------

    def tokenize(self, text: str) -> tuple[torch.Tensor, list[str]]:
        """Tokenize *text* and return ``(token_ids, str_tokens)``.

        Parameters
        ----------
        text : str
            Input text to tokenize.

        Returns
        -------
        tuple[torch.Tensor, list[str]]
            Token IDs tensor and list of human-readable string tokens.
        """
        self._ensure_model()
        tokens = self.model.to_tokens(text, prepend_bos=True)
        str_tokens = self.model.to_str_tokens(text)
        return tokens, str_tokens

    # ------------------------------------------------------------------
    # Activations
    # ------------------------------------------------------------------

    @torch.no_grad()
    def get_activations(
        self,
        text: str,
        layers: list[int],
    ) -> dict[int, torch.Tensor]:
        """Run a forward pass and return residual-stream activations.

        Parameters
        ----------
        text : str
            Input text.
        layers : list[int]
            Layer indices whose ``hook_resid_post`` to capture.

        Returns
        -------
        dict[int, torch.Tensor]
            Mapping ``layer -> activation tensor`` of shape
            ``(1, seq_len, d_model)``.
        """
        self._ensure_model()

        layer_set = set(layers)
        hook_names = {f"blocks.{l}.hook_resid_post" for l in layer_set}
        names_filter = lambda name, _hn=hook_names: name in _hn  # noqa: E731

        _, cache = self.model.run_with_cache(text, names_filter=names_filter)

        activations: dict[int, torch.Tensor] = {}
        for l in layers:
            hook_name = HOOK_TEMPLATE.format(layer=l)
            activations[l] = cache[hook_name]  # (1, seq_len, d_model)

        return activations

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _ensure_model(self) -> None:
        if self.model is None:
            self.load_model()


# ===================================================================
# FeatureDiscovery
# ===================================================================

class FeatureDiscovery:
    """Discover and compare SAE features across layers and texts.

    Parameters
    ----------
    model_manager : ModelManager
        A ``ModelManager`` instance (model will be loaded lazily).
    """

    def __init__(self, model_manager: ModelManager) -> None:
        self.mm = model_manager

    # ------------------------------------------------------------------
    # Full scan
    # ------------------------------------------------------------------

    @torch.no_grad()
    def scan_all_layers(
        self,
        text: str,
        top_k: int = 10,
    ) -> pd.DataFrame:
        """Scan all 26 layers and return top-k SAE features per token.

        Memory-efficient: loads one SAE at a time and frees it after use.

        Parameters
        ----------
        text : str
            Input text to analyze.
        top_k : int
            Number of top features to keep per token per layer.

        Returns
        -------
        pd.DataFrame
            Columns: ``layer, token_pos, token_str, feature_idx,
            activation_value``.
        """
        self.mm._ensure_model()
        _, str_tokens = self.mm.tokenize(text)

        rows: list[dict] = []

        for layer in tqdm(range(self.mm.n_layers), desc="Scanning layers"):
            layer_rows = self._scan_layer_impl(text, layer, top_k, str_tokens)
            rows.extend(layer_rows)

            # Free SAE memory after each layer
            self.mm.evict_sae(layer)

        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Single-layer scan
    # ------------------------------------------------------------------

    @torch.no_grad()
    def scan_layer(
        self,
        text: str,
        layer: int,
        top_k: int = 20,
    ) -> pd.DataFrame:
        """Detailed scan of a single layer.

        Parameters
        ----------
        text : str
            Input text.
        layer : int
            Layer index.
        top_k : int
            Top features per token to return.

        Returns
        -------
        pd.DataFrame
            Columns: ``layer, token_pos, token_str, feature_idx,
            activation_value``.
        """
        self.mm._ensure_model()
        _, str_tokens = self.mm.tokenize(text)
        rows = self._scan_layer_impl(text, layer, top_k, str_tokens)
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Comparison
    # ------------------------------------------------------------------

    @torch.no_grad()
    def compare_texts(
        self,
        text1: str,
        text2: str,
        layers: list[int],
        top_k: int = 10,
    ) -> pd.DataFrame:
        """Compare SAE feature activations between two texts.

        For each layer, compute mean feature activation across tokens
        for both texts and return the features with the largest absolute
        difference.

        Parameters
        ----------
        text1 : str
            First text.
        text2 : str
            Second text.
        layers : list[int]
            Layers to compare.
        top_k : int
            Number of most-divergent features to return per layer.

        Returns
        -------
        pd.DataFrame
            Columns: ``layer, feature_idx, mean_act_text1,
            mean_act_text2, diff``.
        """
        self.mm._ensure_model()

        activations1 = self.mm.get_activations(text1, layers)
        activations2 = self.mm.get_activations(text2, layers)

        rows: list[dict] = []

        for layer in tqdm(layers, desc="Comparing layers"):
            sae = self.mm.load_sae(layer)

            # Encode both texts — shape (1, seq_len, n_features)
            feat1 = _encode_activations(sae, activations1[layer])
            feat2 = _encode_activations(sae, activations2[layer])

            # Mean activation per feature across tokens
            mean1 = feat1.squeeze(0).mean(dim=0)  # (n_features,)
            mean2 = feat2.squeeze(0).mean(dim=0)

            diff = mean1 - mean2
            abs_diff = diff.abs()

            topk_vals, topk_idxs = abs_diff.topk(top_k)

            for rank in range(top_k):
                fidx = topk_idxs[rank].item()
                rows.append(
                    {
                        "layer": layer,
                        "feature_idx": fidx,
                        "mean_act_text1": mean1[fidx].item(),
                        "mean_act_text2": mean2[fidx].item(),
                        "diff": diff[fidx].item(),
                    }
                )

            self.mm.evict_sae(layer)

        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Candidate feature search
    # ------------------------------------------------------------------

    @torch.no_grad()
    def find_candidate_features(
        self,
        target_texts: list[str],
        control_texts: list[str],
        layers: list[int],
        top_k: int = 50,
    ) -> pd.DataFrame:
        """Find features that light up on *target_texts* but not *control_texts*.

        This is the core method for identifying a "Bay Bridge feature":
        pass Bay Bridge descriptions as targets and generic / Golden Gate
        text as controls.

        Parameters
        ----------
        target_texts : list[str]
            Texts expected to activate the desired feature.
        control_texts : list[str]
            Baseline texts that should *not* activate it.
        layers : list[int]
            Layers to search.
        top_k : int
            Number of top candidate features to return per layer.

        Returns
        -------
        pd.DataFrame
            Columns: ``layer, feature_idx, mean_target_act,
            mean_control_act, score`` where score is
            ``mean_target_act - mean_control_act``.
        """
        self.mm._ensure_model()

        rows: list[dict] = []

        for layer in tqdm(layers, desc="Searching candidates"):
            # Collect activations one layer at a time to limit memory
            target_layer_acts = [
                self.mm.get_activations(t, [layer])[layer] for t in target_texts
            ]
            control_layer_acts = [
                self.mm.get_activations(t, [layer])[layer] for t in control_texts
            ]

            sae = self.mm.load_sae(layer)

            # Accumulate mean feature activations across all target texts
            target_mean = self._mean_feature_activation(
                sae, target_layer_acts
            )
            control_mean = self._mean_feature_activation(
                sae, control_layer_acts
            )

            score = target_mean - control_mean
            topk_vals, topk_idxs = score.topk(top_k)

            for rank in range(top_k):
                fidx = topk_idxs[rank].item()
                rows.append(
                    {
                        "layer": layer,
                        "feature_idx": fidx,
                        "mean_target_act": target_mean[fidx].item(),
                        "mean_control_act": control_mean[fidx].item(),
                        "score": score[fidx].item(),
                    }
                )

            self.mm.evict_sae(layer)

        df = pd.DataFrame(rows)
        return df.sort_values("score", ascending=False).reset_index(drop=True)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _scan_layer_impl(
        self,
        text: str,
        layer: int,
        top_k: int,
        str_tokens: list[str],
    ) -> list[dict]:
        """Shared implementation for single-layer scanning."""
        activations = self.mm.get_activations(text, [layer])
        sae = self.mm.load_sae(layer)

        # Encode: (1, seq_len, d_model) -> (1, seq_len, n_features)
        feature_acts = _encode_activations(sae, activations[layer]).squeeze(0)

        rows: list[dict] = []
        for pos in range(feature_acts.shape[0]):
            topk_vals, topk_idxs = feature_acts[pos].topk(top_k)
            for rank in range(top_k):
                rows.append(
                    {
                        "layer": layer,
                        "token_pos": pos,
                        "token_str": str_tokens[pos] if pos < len(str_tokens) else "<unk>",
                        "feature_idx": topk_idxs[rank].item(),
                        "activation_value": topk_vals[rank].item(),
                    }
                )

        return rows

    @staticmethod
    def _mean_feature_activation(
        sae: object,
        activations_list: list[torch.Tensor],
    ) -> torch.Tensor:
        """Compute mean feature activation across multiple texts.

        Parameters
        ----------
        sae : SAE
            The loaded SAE.
        activations_list : list[torch.Tensor]
            Each tensor is ``(1, seq_len, d_model)``.

        Returns
        -------
        torch.Tensor
            Shape ``(n_features,)`` — mean activation per feature.
        """
        acc = None
        n = 0
        for act in activations_list:
            feat = _encode_activations(sae, act)  # (1, seq_len, n_features)
            # Mean across batch and sequence dims
            mean = feat.squeeze(0).mean(dim=0)  # (n_features,)
            if acc is None:
                acc = torch.zeros_like(mean)
            acc += mean
            n += 1
        return acc / max(n, 1)


# ===================================================================
# FeatureSteering
# ===================================================================

class FeatureSteering:
    """Steer generation by adding an SAE decoder vector to the residual stream.

    The ``model_manager`` should hold an instruction-tuned model
    (``gemma-2-2b-it``) for meaningful generation.

    Parameters
    ----------
    model_manager : ModelManager
        Manager with model loaded (or to be lazily loaded).
    """

    def __init__(self, model_manager: ModelManager) -> None:
        self.mm = model_manager

    # ------------------------------------------------------------------
    # Steering vector
    # ------------------------------------------------------------------

    @torch.no_grad()
    def get_steering_vector(
        self,
        layer: int,
        feature_idx: int,
    ) -> torch.Tensor:
        """Return the SAE decoder vector for a given feature.

        Parameters
        ----------
        layer : int
            SAE layer.
        feature_idx : int
            Feature index within the 16K dictionary.

        Returns
        -------
        torch.Tensor
            Shape ``(d_model,)`` — the decoder direction.
        """
        sae = self.mm.load_sae(layer)
        # W_dec shape: (n_features, d_model)
        return sae.W_dec[feature_idx].detach().clone()

    # ------------------------------------------------------------------
    # Max activation probe
    # ------------------------------------------------------------------

    @torch.no_grad()
    def find_max_activation(
        self,
        layer: int,
        feature_idx: int,
        texts: list[str],
    ) -> dict:
        """Find the maximum activation of a feature across texts.

        Parameters
        ----------
        layer : int
            Layer index.
        feature_idx : int
            Feature index.
        texts : list[str]
            Texts to probe.

        Returns
        -------
        dict
            Keys: ``max_activation, text_idx, token_pos, token_str``.
        """
        self.mm._ensure_model()
        sae = self.mm.load_sae(layer)

        best = {
            "max_activation": float("-inf"),
            "text_idx": -1,
            "token_pos": -1,
            "token_str": "",
        }

        for idx, text in enumerate(texts):
            activations = self.mm.get_activations(text, [layer])
            feat = _encode_activations(sae, activations[layer]).squeeze(0)  # (seq_len, n_features)
            col = feat[:, feature_idx]  # (seq_len,)

            max_val, max_pos = col.max(dim=0)
            if max_val.item() > best["max_activation"]:
                str_tokens = self.mm.model.to_str_tokens(text)
                pos = max_pos.item()
                best = {
                    "max_activation": max_val.item(),
                    "text_idx": idx,
                    "token_pos": pos,
                    "token_str": str_tokens[pos] if pos < len(str_tokens) else "<unk>",
                }

        return best

    # ------------------------------------------------------------------
    # Steered generation
    # ------------------------------------------------------------------

    @torch.no_grad()
    def generate_steered(
        self,
        prompt: str,
        layer: int,
        feature_idx: int,
        scale: float,
        max_new_tokens: int = 200,
        gen_params: GenerationParams | None = None,
    ) -> str:
        """Generate text with a feature's decoder vector added to the residual stream.

        Parameters
        ----------
        prompt : str
            Input prompt.
        layer : int
            Layer whose residual stream gets the steering injection.
        feature_idx : int
            Feature index — its decoder column is the steering direction.
        scale : float
            Multiplier for the steering vector. Positive amplifies,
            negative suppresses the feature.
        max_new_tokens : int
            Maximum tokens to generate.
        gen_params : GenerationParams, optional
            Sampling parameters.  Defaults to ``GenerationParams()``.

        Returns
        -------
        str
            Generated text (prompt + completion).
        """
        gen_params = gen_params or GenerationParams()
        self.mm._ensure_model()
        sae = self.mm.load_sae(layer)
        steering_vec = sae.W_dec[feature_idx].detach().clone().to(self.mm.device)

        hook_name = HOOK_TEMPLATE.format(layer=layer)

        def steering_hook(activation: torch.Tensor, hook) -> torch.Tensor:
            # activation shape: (batch, seq_len, d_model)
            return activation + scale * steering_vec

        prepend_bos = _get_prepend_bos(sae)
        input_ids = self.mm.model.to_tokens(prompt, prepend_bos=prepend_bos)

        with self.mm.model.hooks(fwd_hooks=[(hook_name, steering_hook)]):
            output_ids = self.mm.model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                temperature=gen_params.temperature,
                top_p=gen_params.top_p,
                stop_at_eos=gen_params.stop_at_eos,
                prepend_bos=False,
            )

        return self.mm.model.tokenizer.decode(
            output_ids[0], skip_special_tokens=True
        )

    # ------------------------------------------------------------------
    # Baseline generation
    # ------------------------------------------------------------------

    @torch.no_grad()
    def generate_baseline(
        self,
        prompt: str,
        max_new_tokens: int = 200,
        gen_params: GenerationParams | None = None,
    ) -> str:
        """Generate text without any steering.

        Parameters
        ----------
        prompt : str
            Input prompt.
        max_new_tokens : int
            Maximum tokens to generate.
        gen_params : GenerationParams, optional
            Sampling parameters.  Defaults to ``GenerationParams()``.

        Returns
        -------
        str
            Generated text (prompt + completion).
        """
        gen_params = gen_params or GenerationParams()
        self.mm._ensure_model()
        input_ids = self.mm.model.to_tokens(prompt, prepend_bos=True)

        output_ids = self.mm.model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=gen_params.temperature,
            top_p=gen_params.top_p,
            stop_at_eos=gen_params.stop_at_eos,
            prepend_bos=False,
        )

        return self.mm.model.tokenizer.decode(
            output_ids[0], skip_special_tokens=True
        )

    # ------------------------------------------------------------------
    # Multi-scale experiment
    # ------------------------------------------------------------------

    @torch.no_grad()
    def run_steering_experiment(
        self,
        prompts: list[str],
        layer: int,
        feature_idx: int,
        scales: list[float],
        max_new_tokens: int = 200,
    ) -> pd.DataFrame:
        """Run steering at multiple scales on multiple prompts.

        Parameters
        ----------
        prompts : list[str]
            Prompts to steer.
        layer : int
            Layer for steering.
        feature_idx : int
            Feature to amplify.
        scales : list[float]
            Multiplier values to sweep (e.g. ``[0, 5, 10, 20, 50]``).
        max_new_tokens : int
            Generation budget per sample.

        Returns
        -------
        pd.DataFrame
            Columns: ``prompt, scale, generated_text``.
        """
        rows: list[dict] = []

        total = len(prompts) * len(scales)
        with tqdm(total=total, desc="Steering experiment") as pbar:
            for prompt in prompts:
                for s in scales:
                    if s == 0:
                        gen = self.generate_baseline(prompt, max_new_tokens)
                    else:
                        gen = self.generate_steered(
                            prompt, layer, feature_idx, s, max_new_tokens
                        )
                    rows.append(
                        {
                            "prompt": prompt,
                            "scale": s,
                            "generated_text": gen,
                        }
                    )
                    pbar.update(1)

        return pd.DataFrame(rows)


# ===================================================================
# Utility / Visualization functions
# ===================================================================

def activation_heatmap(
    scan_results_df: pd.DataFrame,
    text: str,
    layer: int,
    figsize: tuple[int, int] = (14, 6),
) -> plt.Figure:
    """Create a heatmap of token vs top features for a given layer.

    Parameters
    ----------
    scan_results_df : pd.DataFrame
        Output of ``FeatureDiscovery.scan_layer`` or
        ``scan_all_layers`` (will be filtered to *layer*).
    text : str
        Original text (used only for the plot title).
    layer : int
        Layer to visualize.
    figsize : tuple[int, int]
        Figure size.

    Returns
    -------
    matplotlib.figure.Figure
        The heatmap figure.
    """
    df = scan_results_df[scan_results_df["layer"] == layer].copy()
    if df.empty:
        logger.warning("No data for layer %d — returning empty figure.", layer)
        fig, ax = plt.subplots()
        ax.set_title(f"No data for layer {layer}")
        return fig

    # Pivot: rows = token positions, columns = feature indices
    pivot = df.pivot_table(
        index="token_pos",
        columns="feature_idx",
        values="activation_value",
        aggfunc="max",
    ).fillna(0)

    # Map token positions to string labels
    token_labels = (
        df.drop_duplicates("token_pos")
        .sort_values("token_pos")
        .set_index("token_pos")["token_str"]
    )
    pivot.index = [
        token_labels.get(pos, str(pos)) for pos in pivot.index
    ]

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        pivot,
        ax=ax,
        cmap="viridis",
        xticklabels=True,
        yticklabels=True,
        cbar_kws={"label": "Activation"},
    )
    ax.set_title(f"Layer {layer} — Top Feature Activations")
    ax.set_xlabel("Feature Index")
    ax.set_ylabel("Token")

    # Truncate long text for subtitle
    short_text = text[:80] + ("..." if len(text) > 80 else "")
    ax.text(
        0.5,
        -0.12,
        f'"{short_text}"',
        ha="center",
        va="top",
        transform=ax.transAxes,
        fontsize=8,
        style="italic",
    )

    fig.tight_layout()
    return fig


def plot_layer_profile(
    scan_results_df: pd.DataFrame,
    feature_idx: int,
    n_layers: int = 26,
    figsize: tuple[int, int] = (10, 4),
) -> plt.Figure:
    """Plot activation of a specific feature across all layers.

    Parameters
    ----------
    scan_results_df : pd.DataFrame
        Output of ``FeatureDiscovery.scan_all_layers``.
    feature_idx : int
        Feature to track.
    n_layers : int
        Number of layers in the model (default 26).
    figsize : tuple[int, int]
        Figure size.

    Returns
    -------
    matplotlib.figure.Figure
        Line plot of mean and max activation per layer.
    """
    df = scan_results_df[
        scan_results_df["feature_idx"] == feature_idx
    ].copy()

    if df.empty:
        logger.warning(
            "Feature %d not found in scan results — returning empty figure.",
            feature_idx,
        )
        fig, ax = plt.subplots()
        ax.set_title(f"Feature {feature_idx} — no data")
        return fig

    stats = (
        df.groupby("layer")["activation_value"]
        .agg(["mean", "max"])
        .reindex(range(n_layers), fill_value=0)
    )

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(stats.index, stats["mean"], marker="o", label="Mean activation")
    ax.plot(stats.index, stats["max"], marker="s", alpha=0.6, label="Max activation")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Activation Value")
    ax.set_title(f"Feature {feature_idx} — Activation Across Layers")
    ax.set_xticks(range(n_layers))
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    return fig
