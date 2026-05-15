"""
Novel Experiment 08: Cross-Model Representational Similarity Analysis
=====================================================================
Quantitatively compare how Gemma 2 2B and Gemma 3 1B represent
Bay Bridge vs Golden Gate Bridge concepts using:

  1. Representational Dissimilarity Matrices (RDMs) from residual stream
     activations at comparable relative layer depth (layer 21, ~81% depth).
  2. RSA (Representational Similarity Analysis) — Spearman correlation
     between the two models' RDMs.
  3. SAE feature overlap (Jaccard similarity) for top-20 active features.

Both models have 26 layers; we compare at layer 21 for both.

Outputs:
    data/cross_model_similarity.json
"""

import gc
import json
import sys
import time
from itertools import combinations
from pathlib import Path

import torch
import numpy as np
from scipy.spatial.distance import cosine as cosine_distance
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.experiment_utils import detect_device

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PATH = PROJECT_ROOT / "data" / "cross_model_similarity.json"
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Device / dtype
# ---------------------------------------------------------------------------
device = detect_device()

MODEL_DTYPE = torch.bfloat16
torch.manual_seed(42)

print(f"Device : {device}")
print(f"Dtype  : {MODEL_DTYPE}")

# ---------------------------------------------------------------------------
# Shared configuration
# ---------------------------------------------------------------------------
LAYER = 21          # 21/26 = ~81% depth for both models
HOOK_NAME = f"blocks.{LAYER}.hook_resid_post"
TOP_K_FEATURES = 20  # number of SAE features to compare

TEXTS = [
    "The Bay Bridge connects San Francisco to Oakland.",
    "The Golden Gate Bridge is an iconic landmark.",
    "San Francisco is a beautiful city.",
    "The weather today is sunny and warm.",
    "Python is a programming language.",
]

TEXT_LABELS = [
    "Bay Bridge",
    "Golden Gate Bridge",
    "San Francisco",
    "Weather (control)",
    "Python (control)",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def get_final_token_activation(model, text: str, hook_name: str) -> np.ndarray:
    """Run text through model, return residual stream at final token position."""
    tokens = model.to_tokens(text, prepend_bos=True)
    with torch.no_grad():
        _, cache = model.run_with_cache(
            tokens,
            names_filter=lambda n: n == hook_name,
        )
    # Shape: [batch, seq_len, d_model] -> take final token
    act = cache[hook_name][0, -1, :].float().cpu().numpy()
    return act


def get_sae_top_features(sae, model, text: str, hook_name: str, top_k: int) -> set:
    """Encode residual stream with SAE, return set of top-k feature indices."""
    tokens = model.to_tokens(text, prepend_bos=True)
    with torch.no_grad():
        _, cache = model.run_with_cache(
            tokens,
            names_filter=lambda n: n == hook_name,
        )
    acts = cache[hook_name]  # [batch, seq, d_model]
    # Take final token
    final_act = acts[:, -1:, :]  # [1, 1, d_model]
    with torch.no_grad():
        feature_acts = sae.encode(final_act)  # [1, 1, d_sae]
    feature_acts_1d = feature_acts[0, 0, :]
    top_vals, top_ids = torch.topk(feature_acts_1d, top_k)
    return set(top_ids.cpu().tolist()), {
        int(idx): float(val) for idx, val in zip(top_ids.cpu().tolist(), top_vals.cpu().tolist())
    }


def compute_rdm(activations: list[np.ndarray]) -> np.ndarray:
    """Compute representational dissimilarity matrix (cosine distance)."""
    n = len(activations)
    rdm = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i == j:
                rdm[i, j] = 0.0
            else:
                rdm[i, j] = cosine_distance(activations[i], activations[j])
    return rdm


def rdm_upper_triangle(rdm: np.ndarray) -> np.ndarray:
    """Extract upper triangle (excluding diagonal) as flat vector."""
    n = rdm.shape[0]
    indices = np.triu_indices(n, k=1)
    return rdm[indices]


def jaccard_similarity(set_a: set, set_b: set) -> float:
    """Compute Jaccard similarity between two sets."""
    if not set_a and not set_b:
        return 1.0
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    return intersection / union if union > 0 else 0.0


def format_rdm(rdm: np.ndarray, labels: list[str]) -> str:
    """Pretty-print an RDM."""
    max_label = max(len(l) for l in labels)
    lines = []
    # Header
    header = " " * (max_label + 2) + "  ".join(f"{l[:12]:>12s}" for l in labels)
    lines.append(header)
    lines.append("-" * len(header))
    for i, label in enumerate(labels):
        row = f"{label:<{max_label}s}  " + "  ".join(f"{rdm[i,j]:>12.4f}" for j in range(len(labels)))
        lines.append(row)
    return "\n".join(lines)


# ===================================================================
# PHASE 1: Gemma 2 2B activations
# ===================================================================
print("\n" + "=" * 80)
print("PHASE 1: Gemma 2 2B — Extracting activations at layer 21")
print("=" * 80)

from sae_lens import SAE, HookedSAETransformer

t0 = time.time()
print("  Loading Gemma 2 2B ...")
model_g2 = HookedSAETransformer.from_pretrained(
    "gemma-2-2b", device=device, dtype=MODEL_DTYPE,
)
print(f"  Loaded in {time.time() - t0:.1f}s")
print(f"  n_layers={model_g2.cfg.n_layers}, d_model={model_g2.cfg.d_model}")

# Get residual stream activations
g2_activations = []
for i, text in enumerate(TEXTS):
    act = get_final_token_activation(model_g2, text, HOOK_NAME)
    g2_activations.append(act)
    print(f"  [{i}] {TEXT_LABELS[i]:25s} -> act shape={act.shape}, norm={np.linalg.norm(act):.2f}")

# Load Gemma 2 SAE (layer 21, 16K canonical)
print("\n  Loading Gemma 2 SAE (layer 21, 16K) ...")
sae_g2 = SAE.from_pretrained(
    release="gemma-scope-2b-pt-res-canonical",
    sae_id=f"layer_{LAYER}/width_16k/canonical",
    device=device,
)
if isinstance(sae_g2, tuple):
    sae_g2 = sae_g2[0]
print(f"  SAE d_sae={sae_g2.cfg.d_sae}")

# Get SAE features for each text
g2_features = []
g2_feature_details = []
for i, text in enumerate(TEXTS):
    feat_set, feat_dict = get_sae_top_features(sae_g2, model_g2, text, HOOK_NAME, TOP_K_FEATURES)
    g2_features.append(feat_set)
    g2_feature_details.append(feat_dict)
    top5 = sorted(feat_dict.items(), key=lambda x: -x[1])[:5]
    top5_str = ", ".join(f"{k}:{v:.2f}" for k, v in top5)
    print(f"  [{i}] {TEXT_LABELS[i]:25s} -> top-5 features: {top5_str}")

# Free Gemma 2 from memory
print("\n  Freeing Gemma 2 model and SAE from memory ...")
del model_g2
del sae_g2
gc.collect()
if device == "mps":
    torch.mps.empty_cache()
elif device == "cuda":
    torch.cuda.empty_cache()
time.sleep(2)
print("  Memory freed.")


# ===================================================================
# PHASE 2: Gemma 3 1B activations
# ===================================================================
print("\n" + "=" * 80)
print("PHASE 2: Gemma 3 1B — Extracting activations at layer 21")
print("=" * 80)

t0 = time.time()
print("  Loading Gemma 3 1B-PT ...")
model_g3 = HookedSAETransformer.from_pretrained(
    "google/gemma-3-1b-pt", device=device, dtype=MODEL_DTYPE,
)
print(f"  Loaded in {time.time() - t0:.1f}s")
print(f"  n_layers={model_g3.cfg.n_layers}, d_model={model_g3.cfg.d_model}")

# Get residual stream activations
g3_activations = []
for i, text in enumerate(TEXTS):
    act = get_final_token_activation(model_g3, text, HOOK_NAME)
    g3_activations.append(act)
    print(f"  [{i}] {TEXT_LABELS[i]:25s} -> act shape={act.shape}, norm={np.linalg.norm(act):.2f}")

# Load Gemma 3 SAE (layer 21, 16K)
print("\n  Loading Gemma 3 SAE (layer 21, 16K) ...")
sae_g3 = SAE.from_pretrained(
    release="gemma-scope-2-1b-pt-res-all",
    sae_id=f"layer_{LAYER}_width_16k_l0_small",
    device=device,
)
# from_pretrained may return tuple or SAE directly
if isinstance(sae_g3, tuple):
    sae_g3 = sae_g3[0]
print(f"  SAE d_sae={sae_g3.cfg.d_sae}")

# Get SAE features for each text
g3_features = []
g3_feature_details = []
for i, text in enumerate(TEXTS):
    feat_set, feat_dict = get_sae_top_features(sae_g3, model_g3, text, HOOK_NAME, TOP_K_FEATURES)
    g3_features.append(feat_set)
    g3_feature_details.append(feat_dict)
    top5 = sorted(feat_dict.items(), key=lambda x: -x[1])[:5]
    top5_str = ", ".join(f"{k}:{v:.2f}" for k, v in top5)
    print(f"  [{i}] {TEXT_LABELS[i]:25s} -> top-5 features: {top5_str}")

# Free Gemma 3 from memory
print("\n  Freeing Gemma 3 model and SAE from memory ...")
del model_g3
del sae_g3
gc.collect()
if device == "mps":
    torch.mps.empty_cache()
elif device == "cuda":
    torch.cuda.empty_cache()
print("  Memory freed.")


# ===================================================================
# PHASE 3: Compute RDMs and RSA
# ===================================================================
print("\n" + "=" * 80)
print("PHASE 3: Representational Similarity Analysis")
print("=" * 80)

# Compute RDMs
rdm_g2 = compute_rdm(g2_activations)
rdm_g3 = compute_rdm(g3_activations)

print("\n--- Gemma 2 2B RDM (cosine distance) ---")
print(format_rdm(rdm_g2, TEXT_LABELS))

print("\n--- Gemma 3 1B RDM (cosine distance) ---")
print(format_rdm(rdm_g3, TEXT_LABELS))

# RSA: Spearman correlation between upper triangles
upper_g2 = rdm_upper_triangle(rdm_g2)
upper_g3 = rdm_upper_triangle(rdm_g3)

rsa_corr, rsa_pvalue = spearmanr(upper_g2, upper_g3)
print(f"\nRSA (Spearman correlation between RDM upper triangles):")
print(f"  rho = {rsa_corr:.4f}")
print(f"  p   = {rsa_pvalue:.6f}")

if rsa_corr > 0.8:
    rsa_interpretation = "Very high similarity — both models organize these concepts in nearly the same way."
elif rsa_corr > 0.5:
    rsa_interpretation = "Moderate similarity — both models share some representational structure but differ in details."
elif rsa_corr > 0.2:
    rsa_interpretation = "Weak similarity — representational geometries are somewhat related but substantially different."
else:
    rsa_interpretation = "Low/no similarity — the two models organize these concepts quite differently."
print(f"  Interpretation: {rsa_interpretation}")


# ===================================================================
# PHASE 4: Bridge proximity analysis
# ===================================================================
print("\n" + "=" * 80)
print("PHASE 4: Bridge Proximity Analysis")
print("=" * 80)

# Do both models place Bay Bridge closer to GGB than to control texts?
# Indices: 0=Bay Bridge, 1=GGB, 2=SF, 3=Weather, 4=Python
bb_idx, ggb_idx = 0, 1
control_indices = [3, 4]  # Weather, Python

for model_name, rdm in [("Gemma 2 2B", rdm_g2), ("Gemma 3 1B", rdm_g3)]:
    bb_to_ggb = rdm[bb_idx, ggb_idx]
    bb_to_sf = rdm[bb_idx, 2]
    bb_to_controls = np.mean([rdm[bb_idx, c] for c in control_indices])
    ggb_to_controls = np.mean([rdm[ggb_idx, c] for c in control_indices])

    print(f"\n  {model_name}:")
    print(f"    Bay Bridge <-> GGB distance:          {bb_to_ggb:.4f}")
    print(f"    Bay Bridge <-> SF distance:           {bb_to_sf:.4f}")
    print(f"    Bay Bridge <-> controls (avg):        {bb_to_controls:.4f}")
    print(f"    GGB <-> controls (avg):               {ggb_to_controls:.4f}")
    print(f"    Bay Bridge closer to GGB than controls? {'YES' if bb_to_ggb < bb_to_controls else 'NO'}")
    print(f"    Ratio (BB-GGB / BB-controls):         {bb_to_ggb / bb_to_controls:.4f}")


# ===================================================================
# PHASE 5: SAE Feature Overlap (Jaccard)
# ===================================================================
print("\n" + "=" * 80)
print("PHASE 5: SAE Feature Overlap (Jaccard Similarity)")
print("=" * 80)

print("\n  NOTE: Features are from DIFFERENT SAE dictionaries (GemmaScope vs")
print("  GemmaScope 2), so feature indices are NOT directly comparable.")
print("  Jaccard similarity here measures structural overlap in how many")
print("  of the top-K features are shared — a meaningful metric only for")
print("  within-model comparisons, shown below.\n")

# Within-model feature overlap
print("  --- Within Gemma 2 2B ---")
g2_jaccard_matrix = np.zeros((len(TEXTS), len(TEXTS)))
for i in range(len(TEXTS)):
    for j in range(len(TEXTS)):
        g2_jaccard_matrix[i, j] = jaccard_similarity(g2_features[i], g2_features[j])
        if i < j:
            print(f"    {TEXT_LABELS[i]:25s} <-> {TEXT_LABELS[j]:25s}: Jaccard = {g2_jaccard_matrix[i,j]:.4f}")

print("\n  --- Within Gemma 3 1B ---")
g3_jaccard_matrix = np.zeros((len(TEXTS), len(TEXTS)))
for i in range(len(TEXTS)):
    for j in range(len(TEXTS)):
        g3_jaccard_matrix[i, j] = jaccard_similarity(g3_features[i], g3_features[j])
        if i < j:
            print(f"    {TEXT_LABELS[i]:25s} <-> {TEXT_LABELS[j]:25s}: Jaccard = {g3_jaccard_matrix[i,j]:.4f}")

# RSA on Jaccard dissimilarity matrices
# Convert Jaccard similarity to dissimilarity
g2_jdm = 1 - g2_jaccard_matrix
g3_jdm = 1 - g3_jaccard_matrix
upper_g2_j = rdm_upper_triangle(g2_jdm)
upper_g3_j = rdm_upper_triangle(g3_jdm)

jaccard_rsa_corr, jaccard_rsa_pvalue = spearmanr(upper_g2_j, upper_g3_j)
print(f"\n  RSA on SAE feature overlap (Jaccard dissimilarity):")
print(f"    rho = {jaccard_rsa_corr:.4f}")
print(f"    p   = {jaccard_rsa_pvalue:.6f}")


# ===================================================================
# PHASE 6: Summary & Save
# ===================================================================
print("\n" + "=" * 80)
print("SUMMARY")
print("=" * 80)

print(f"\n  RSA (residual stream, cosine distance):     rho = {rsa_corr:.4f} (p = {rsa_pvalue:.6f})")
print(f"  RSA (SAE feature overlap, Jaccard):         rho = {jaccard_rsa_corr:.4f} (p = {jaccard_rsa_pvalue:.6f})")

for model_name, rdm in [("Gemma 2 2B", rdm_g2), ("Gemma 3 1B", rdm_g3)]:
    bb_to_ggb = rdm[bb_idx, ggb_idx]
    bb_to_controls = np.mean([rdm[bb_idx, c] for c in control_indices])
    closer = "YES" if bb_to_ggb < bb_to_controls else "NO"
    print(f"  {model_name}: Bay Bridge closer to GGB than controls? {closer} "
          f"(dist={bb_to_ggb:.4f} vs avg_control={bb_to_controls:.4f})")

# Build output
pair_labels = []
for i, j in combinations(range(len(TEXTS)), 2):
    pair_labels.append(f"{TEXT_LABELS[i]} vs {TEXT_LABELS[j]}")

output = {
    "experiment": "novel_08_cross_model_similarity",
    "description": "Cross-model representational similarity analysis: Gemma 2 2B vs Gemma 3 1B",
    "layer": LAYER,
    "layer_depth_fraction": LAYER / 26,
    "hook_name": HOOK_NAME,
    "texts": TEXTS,
    "text_labels": TEXT_LABELS,
    "top_k_features": TOP_K_FEATURES,
    "gemma2": {
        "model": "gemma-2-2b",
        "sae_release": "gemma-scope-2b-pt-res-canonical",
        "sae_id": f"layer_{LAYER}/width_16k/canonical",
        "rdm": rdm_g2.tolist(),
        "activation_norms": [float(np.linalg.norm(a)) for a in g2_activations],
        "top_features_per_text": {
            TEXT_LABELS[i]: {str(k): v for k, v in g2_feature_details[i].items()}
            for i in range(len(TEXTS))
        },
        "within_model_jaccard": g2_jaccard_matrix.tolist(),
    },
    "gemma3": {
        "model": "google/gemma-3-1b-pt",
        "sae_release": "gemma-scope-2-1b-pt-res-all",
        "sae_id": f"layer_{LAYER}_width_16k_l0_small",
        "rdm": rdm_g3.tolist(),
        "activation_norms": [float(np.linalg.norm(a)) for a in g3_activations],
        "top_features_per_text": {
            TEXT_LABELS[i]: {str(k): v for k, v in g3_feature_details[i].items()}
            for i in range(len(TEXTS))
        },
        "within_model_jaccard": g3_jaccard_matrix.tolist(),
    },
    "rsa": {
        "residual_stream": {
            "spearman_rho": float(rsa_corr),
            "p_value": float(rsa_pvalue),
            "interpretation": rsa_interpretation,
            "rdm_upper_triangle_g2": upper_g2.tolist(),
            "rdm_upper_triangle_g3": upper_g3.tolist(),
            "pair_labels": pair_labels,
        },
        "sae_feature_jaccard": {
            "spearman_rho": float(jaccard_rsa_corr),
            "p_value": float(jaccard_rsa_pvalue),
        },
    },
    "bridge_proximity": {},
}

# Add bridge proximity details
for model_name, rdm in [("gemma2", rdm_g2), ("gemma3", rdm_g3)]:
    bb_to_ggb = float(rdm[bb_idx, ggb_idx])
    bb_to_sf = float(rdm[bb_idx, 2])
    bb_to_controls = float(np.mean([rdm[bb_idx, c] for c in control_indices]))
    ggb_to_controls = float(np.mean([rdm[ggb_idx, c] for c in control_indices]))
    output["bridge_proximity"][model_name] = {
        "bay_bridge_to_ggb": bb_to_ggb,
        "bay_bridge_to_sf": bb_to_sf,
        "bay_bridge_to_controls_avg": bb_to_controls,
        "ggb_to_controls_avg": ggb_to_controls,
        "bay_bridge_closer_to_ggb_than_controls": bb_to_ggb < bb_to_controls,
        "ratio_bb_ggb_over_bb_controls": bb_to_ggb / bb_to_controls if bb_to_controls > 0 else None,
    }

with open(OUTPUT_PATH, "w") as f:
    json.dump(output, f, indent=2, default=str)

print(f"\nResults saved to {OUTPUT_PATH}")
print("Done.")
