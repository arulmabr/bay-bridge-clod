"""
Experiment g3_09: Gemma 3 Steering Retry with Proper Methodology
================================================================
The earlier g3_05 steering experiment had several confounds:
  1. Used IT model (gemma-3-1b-it) with PT SAE => PT-SAE-on-IT-model mismatch
  2. Used layer 17 instead of layer 22 (our best semantic layer from scans)
  3. Selectivity was computed as ratio (sf_avg / ctrl_avg), which is
     numerically unstable when ctrl_avg ~ 0
  4. Scales were raw multiples of max_activation without normalizing for
     the different residual stream norms between Gemma 2 and Gemma 3

This retry fixes all four issues:
  - Uses Gemma 3 1B-PT (base model, matching the PT SAE)
  - Targets layer 22 (best semantic layer)
  - Computes selectivity as the DIFFERENCE (mean_sf - mean_ctrl)
  - Normalizes steering scale to match Gemma 2's perturbation ratio

Outputs:
    data/gemma3_steering_retry.json
"""

import json
import sys
import time
import traceback
from collections import defaultdict
from functools import partial
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.experiment_utils import detect_device
from src.keyword_utils import count_fixation_keywords, FIXATION_KEYWORDS

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_PATH = DATA_DIR / "gemma3_steering_retry.json"

# ---------------------------------------------------------------------------
# Device setup
# ---------------------------------------------------------------------------
device = detect_device()

MODEL_DTYPE = torch.bfloat16
print(f"Device: {device}")
print(f"Dtype: {MODEL_DTYPE}")

torch.manual_seed(42)

# ============================================================================
# STEP 1: Load Gemma 3 1B-PT (NOT IT — avoids PT-SAE-on-IT-model mismatch)
# ============================================================================
from sae_lens import SAE, HookedSAETransformer

print("\n" + "=" * 70)
print("STEP 1: Loading Gemma 3 1B-PT (base model)")
print("=" * 70)

t0 = time.time()
model = HookedSAETransformer.from_pretrained(
    "google/gemma-3-1b-pt", device=device, dtype=MODEL_DTYPE
)
print(f"  Model loaded in {time.time() - t0:.1f}s")
print(f"  Model: {model.cfg.model_name}")
print(f"  d_model = {model.cfg.d_model}")
print(f"  n_layers = {model.cfg.n_layers}")
print(f"  device = {model.cfg.device}")

D_MODEL = model.cfg.d_model  # Should be 1152 for Gemma 3 1B

# ============================================================================
# STEP 2: Load SAE at layer 22 (best semantic layer from our scans)
# ============================================================================
print("\n" + "=" * 70)
print("STEP 2: Loading GemmaScope 2 SAE at layer 22")
print("=" * 70)

TARGET_LAYER = 22
sae = None
sae_variant_used = None

# Try l0 variants in order of preference
for l0_variant in ["l0_medium", "l0_small", "l0_big"]:
    sae_id = f"layer_{TARGET_LAYER}_width_16k_{l0_variant}"
    for release in ["gemma-scope-2-1b-pt-res", "gemma-scope-2-1b-pt-res-all"]:
        try:
            print(f"  Trying: release={release}, sae_id={sae_id} ...")
            t0 = time.time()
            sae_result = SAE.from_pretrained(
                release=release,
                sae_id=sae_id,
                device=device,
            )
            if isinstance(sae_result, tuple):
                sae = sae_result[0]
            else:
                sae = sae_result
            sae_variant_used = l0_variant
            print(f"  SUCCESS! variant={l0_variant}, release={release}, "
                  f"d_sae={sae.cfg.d_sae} in {time.time() - t0:.1f}s")
            break
        except Exception as e:
            print(f"  Failed: {e}")
    if sae is not None:
        break

if sae is None:
    print("ERROR: Could not load any SAE for layer 22. Exiting.")
    sys.exit(1)

# Determine hook name
hook_name = f"blocks.{TARGET_LAYER}.hook_resid_post"
if hasattr(sae.cfg, 'hook_name') and sae.cfg.hook_name:
    hook_name = sae.cfg.hook_name
elif hasattr(sae.cfg, 'hook_point') and sae.cfg.hook_point:
    hook_name = sae.cfg.hook_point
elif hasattr(sae.cfg, 'metadata') and isinstance(sae.cfg.metadata, dict):
    meta_hook = sae.cfg.metadata.get('hook_name')
    if meta_hook:
        hook_name = meta_hook

print(f"  Hook name: {hook_name}")

# ============================================================================
# STEP 3: Find best SF feature via SELECTIVITY (difference, not ratio)
# ============================================================================
print("\n" + "=" * 70)
print("STEP 3: Finding best SF/bridge feature via selectivity (mean diff)")
print("=" * 70)

# More diverse probe texts for robust feature discovery
sf_probe_texts = [
    "The Golden Gate Bridge is a famous landmark in San Francisco.",
    "The Bay Bridge connects San Francisco to Oakland across the bay.",
    "San Francisco is known for cable cars and steep hills.",
    "Tourists visit the Golden Gate Bridge every year.",
    "The San Francisco skyline is visible from the Bay Bridge.",
    "Alcatraz Island is in the San Francisco Bay.",
]

control_texts = [
    "The quick brown fox jumps over the lazy dog.",
    "Mathematics is the queen of all sciences.",
    "The rain fell steadily throughout the dark night.",
    "Python is a popular programming language for data science.",
    "Mount Everest is the tallest mountain on Earth.",
    "The Amazon River flows through South America.",
]

print(f"  SF probe texts: {len(sf_probe_texts)}")
print(f"  Control texts: {len(control_texts)}")

# --- Compute activations on SF texts (skip BOS position) ---
print("\n  Computing activations on SF probe texts ...")
sf_feature_sums = torch.zeros(sae.cfg.d_sae, device=device)
sf_feature_maxes = torch.zeros(sae.cfg.d_sae, device=device)
sf_token_count = 0
probe_details = []

for text in sf_probe_texts:
    tokens = model.to_tokens(text, prepend_bos=True)
    token_strs = model.to_str_tokens(text, prepend_bos=True)
    print(f"    Probe: {text!r}  ({len(token_strs)} tokens)")

    with torch.no_grad():
        _, cache = model.run_with_cache(
            tokens, names_filter=lambda n: n == hook_name
        )
        acts = cache[hook_name]
        feature_acts = sae.encode(acts.to(sae.W_enc.dtype))  # [1, seq_len, d_sae]

    # SKIP position 0 (BOS) to avoid BOS-dominated features
    non_bos = feature_acts[0, 1:, :]  # [seq_len-1, d_sae]
    sf_feature_sums += non_bos.sum(dim=0)
    sf_feature_maxes = torch.max(sf_feature_maxes, non_bos.max(dim=0).values)
    sf_token_count += non_bos.shape[0]

    # Top features for this probe (excluding BOS)
    top_vals, top_idxs = torch.topk(non_bos.max(dim=0).values, 5)
    probe_details.append({
        "text": text,
        "tokens": token_strs,
        "top_features": [
            {"feature": idx.item(), "max_act": round(val.item(), 2)}
            for val, idx in zip(top_vals, top_idxs)
        ],
    })

    del cache, acts, feature_acts
    if device == "mps":
        torch.mps.empty_cache()

# --- Compute activations on control texts (skip BOS) ---
print("\n  Computing activations on control texts ...")
ctrl_feature_sums = torch.zeros(sae.cfg.d_sae, device=device)
ctrl_feature_maxes = torch.zeros(sae.cfg.d_sae, device=device)
ctrl_token_count = 0

for text in control_texts:
    tokens = model.to_tokens(text, prepend_bos=True)
    print(f"    Control: {text!r}")

    with torch.no_grad():
        _, cache = model.run_with_cache(
            tokens, names_filter=lambda n: n == hook_name
        )
        acts = cache[hook_name]
        feature_acts = sae.encode(acts.to(sae.W_enc.dtype))

    non_bos = feature_acts[0, 1:, :]
    ctrl_feature_sums += non_bos.sum(dim=0)
    ctrl_feature_maxes = torch.max(ctrl_feature_maxes, non_bos.max(dim=0).values)
    ctrl_token_count += non_bos.shape[0]

    del cache, acts, feature_acts
    if device == "mps":
        torch.mps.empty_cache()

# --- Compute selectivity as DIFFERENCE (not ratio) ---
sf_mean = sf_feature_sums / sf_token_count
ctrl_mean = ctrl_feature_sums / ctrl_token_count

# Selectivity = mean_activation_on_SF_texts - mean_activation_on_control_texts
selectivity = sf_mean - ctrl_mean

# Also require meaningful SF activation (mean > 1.0, to filter noise)
min_sf_mean = 1.0
mask = sf_mean > min_sf_mean
selectivity_masked = selectivity.clone()
selectivity_masked[~mask] = -float('inf')

# Get top 20 most selective features
top_selective = torch.topk(selectivity_masked, 20)

ranked_features = []
for val, idx in zip(top_selective.values, top_selective.indices):
    feat_idx = idx.item()
    ranked_features.append({
        "feature": feat_idx,
        "selectivity_diff": round(val.item(), 4),
        "sf_mean_activation": round(sf_mean[feat_idx].item(), 4),
        "ctrl_mean_activation": round(ctrl_mean[feat_idx].item(), 4),
        "sf_max_activation": round(sf_feature_maxes[feat_idx].item(), 2),
        "ctrl_max_activation": round(ctrl_feature_maxes[feat_idx].item(), 2),
    })

print(f"\n  Top 10 most SELECTIVE SF features (by mean difference, sf_mean > {min_sf_mean}):")
for i, f in enumerate(ranked_features[:10]):
    print(f"    #{i+1}: feature {f['feature']}, "
          f"sel_diff={f['selectivity_diff']:.2f}, "
          f"sf_max={f['sf_max_activation']:.1f}, "
          f"ctrl_max={f['ctrl_max_activation']:.1f}, "
          f"sf_mean={f['sf_mean_activation']:.2f}, "
          f"ctrl_mean={f['ctrl_mean_activation']:.2f}")

if not ranked_features or ranked_features[0]["selectivity_diff"] <= 0:
    print("ERROR: No selective features found. Exiting.")
    sys.exit(1)

# Pick the best feature: highest selectivity difference
best = ranked_features[0]
TARGET_FEATURE = best["feature"]
print(f"\n  SELECTED FEATURE: {TARGET_FEATURE}")
print(f"    Selectivity (mean diff): {best['selectivity_diff']:.4f}")
print(f"    SF max activation: {best['sf_max_activation']:.2f}")
print(f"    Control max activation: {best['ctrl_max_activation']:.2f}")

# ============================================================================
# STEP 4: Extract steering vector and measure norms for proper scaling
# ============================================================================
print("\n" + "=" * 70)
print("STEP 4: Extracting steering vector + measuring residual stream norms")
print("=" * 70)

steering_vector = sae.W_dec[TARGET_FEATURE].detach().clone().to(MODEL_DTYPE).to(device)
sv_norm = steering_vector.norm().item()
print(f"  Steering vector for feature {TARGET_FEATURE}:")
print(f"    Shape: {steering_vector.shape}")
print(f"    L2 norm: {sv_norm:.4f}")

# Get precise max activation for this feature
max_activation_global = 0.0
activation_records = []

for text in sf_probe_texts:
    tokens = model.to_tokens(text, prepend_bos=True)
    token_strs = model.to_str_tokens(text, prepend_bos=True)

    with torch.no_grad():
        _, cache = model.run_with_cache(
            tokens, names_filter=lambda n: n == hook_name
        )
        acts = cache[hook_name]
        feature_acts = sae.encode(acts.to(sae.W_enc.dtype))

    feat_acts = feature_acts[0, :, TARGET_FEATURE]
    max_act = feat_acts.max().item()
    max_idx = feat_acts.argmax().item()

    print(f"  Probe: {text[:60]!r}")
    print(f"    Feature {TARGET_FEATURE} max: {max_act:.2f} at token '{token_strs[max_idx]}' (pos {max_idx})")

    if max_act > max_activation_global:
        max_activation_global = max_act

    activation_records.append({
        "text": text,
        "tokens": token_strs,
        "feature_activations": [round(v, 2) for v in feat_acts.tolist()],
        "max_activation": round(max_act, 2),
        "max_token": token_strs[max_idx],
    })

    del cache, acts, feature_acts, feat_acts
    if device == "mps":
        torch.mps.empty_cache()

print(f"\n  Global max activation: {max_activation_global:.2f}")

# --- Measure residual stream L2 norm at hook point for a typical input ---
print("\n  Measuring residual stream norm at hook point ...")
norm_texts = [
    "The most important thing in life is",
    "My favorite place to visit is",
    "The best way to spend a weekend is",
]
resid_norms = []
for text in norm_texts:
    tokens = model.to_tokens(text, prepend_bos=True)
    with torch.no_grad():
        _, cache = model.run_with_cache(
            tokens, names_filter=lambda n: n == hook_name
        )
        acts = cache[hook_name]  # [1, seq_len, d_model]
        # Mean L2 norm across all positions (skip BOS)
        norms = acts[0, 1:, :].float().norm(dim=-1)  # [seq_len-1]
        avg_norm = norms.mean().item()
        resid_norms.append(avg_norm)
        print(f"    '{text[:50]}' => avg resid norm = {avg_norm:.2f}")
    del cache, acts
    if device == "mps":
        torch.mps.empty_cache()

avg_resid_norm = sum(resid_norms) / len(resid_norms)
print(f"\n  Average residual stream L2 norm: {avg_resid_norm:.2f}")
print(f"  Steering vector L2 norm: {sv_norm:.4f}")

# --- Compute normalized scales matching Gemma 2 perturbation ratios ---
# Gemma 2 2B reference: feature 4183, layer 21
#   max_act = 147.22, sv_norm ~= 1.0, d_model = 2304
#   At strength=5x: scale = 5 * 147.22 = 736.1
#   Perturbation = scale * sv_norm = 736.1
#   Ratio to d_model = 736.1 / 2304 ≈ 0.319
#   But more precisely: ratio = scale * sv_norm / resid_norm
#   Gemma 2 resid norm ≈ d_model^0.5 ≈ 48 (typical for normalized models)
#   So perturbation_ratio_G2 ≈ 736.1 * 1.0 / (48 * 2304)^0.5 ...
#   Let's use the simpler formulation: perturbation = scale * sv_norm

# For proper comparison, we match the perturbation magnitude:
#   perturbation_G2_5x = 5 * 147.22 * 1.0 = 736.1
#   perturbation_G3_equiv = scale_G3 * sv_norm_G3
#   => scale_G3 = perturbation_G2 / sv_norm_G3

# But d_model differs (2304 vs 1152), so we also scale by d_model ratio
# to match the relative perturbation:
#   relative_perturbation = perturbation / resid_norm
#   For Gemma 2: rel_pert_5x = 736.1 / avg_resid_norm_G2
#   For Gemma 3: we want scale_G3 * sv_norm_G3 / avg_resid_norm_G3 = same ratio

G2_MAX_ACT = 147.22
G2_SV_NORM = 1.0  # approximately unit norm from canonical SAE
G2_D_MODEL = 2304

# We'll compute several equivalent scales
# Method: match scale * sv_norm / resid_norm
# G2 at 5x: perturbation = 5 * 147.22 * 1.0 = 736.1
# We need: g3_scale * g3_sv_norm / g3_resid_norm = g2_scale * g2_sv_norm / g2_resid_norm
# But we don't have g2_resid_norm directly. Use d_model as a proxy for typical resid norms.
# Simpler approach: match perturbation/d_model ratio
# G2_5x: 736.1 / 2304 = 0.3195
# G3 target: scale * sv_norm / d_model_G3 = 0.3195
# => scale = 0.3195 * d_model_G3 / sv_norm

ratio_g2_5x = (5 * G2_MAX_ACT * G2_SV_NORM) / G2_D_MODEL  # ≈ 0.3195
scale_g3_equiv_5x = ratio_g2_5x * D_MODEL / sv_norm
scale_g3_equiv_5x_rounded = round(scale_g3_equiv_5x)

# Also compute using actual measured residual norms
# G3 version: scale * sv_norm / avg_resid_norm_G3 = target_ratio
# For target_ratio, use G2's: (5 * 147.22 * 1.0) / estimated_G2_resid_norm
# We'll estimate G2 resid norm as proportional: avg_resid_norm_G3 * (G2_D_MODEL / D_MODEL)
estimated_g2_resid_norm = avg_resid_norm * (G2_D_MODEL / D_MODEL)
ratio_g2_5x_resid = (5 * G2_MAX_ACT * G2_SV_NORM) / estimated_g2_resid_norm
scale_g3_via_resid_5x = ratio_g2_5x_resid * avg_resid_norm / sv_norm
scale_g3_via_resid_5x_rounded = round(scale_g3_via_resid_5x)

print(f"\n  === Scale Normalization ===")
print(f"  Gemma 2 reference: max_act={G2_MAX_ACT}, sv_norm~{G2_SV_NORM}, d_model={G2_D_MODEL}")
print(f"  Gemma 2 at 5x: perturbation = {5 * G2_MAX_ACT * G2_SV_NORM:.1f}")
print(f"  Gemma 2 perturbation/d_model = {ratio_g2_5x:.4f}")
print(f"  Gemma 3: sv_norm={sv_norm:.4f}, d_model={D_MODEL}, avg_resid_norm={avg_resid_norm:.2f}")
print(f"  Gemma 3 equiv 5x (d_model method): scale={scale_g3_equiv_5x:.1f} -> {scale_g3_equiv_5x_rounded}")
print(f"  Gemma 3 equiv 5x (resid norm method): scale={scale_g3_via_resid_5x:.1f} -> {scale_g3_via_resid_5x_rounded}")

# ============================================================================
# STEP 5: Define steering scales
# ============================================================================
print("\n" + "=" * 70)
print("STEP 5: Defining steering scales")
print("=" * 70)

# Use absolute scales that include the normalized equivalents
# We label each scale with its Gemma 2 equivalent interpretation
scales = [
    (0, "baseline (no steering)"),
    (50, "low"),
    (100, "moderate"),
    (200, "high"),
    (scale_g3_equiv_5x_rounded, f"G2 equiv 5x (d_model method)"),
    (500, "very high"),
    (1000, "extreme"),
]

# Deduplicate (in case equiv rounds to one of the fixed values)
seen = set()
unique_scales = []
for s, label in scales:
    if s not in seen:
        seen.add(s)
        unique_scales.append((s, label))
    else:
        # Merge labels
        for i, (us, ul) in enumerate(unique_scales):
            if us == s:
                unique_scales[i] = (s, f"{ul} / {label}")
                break

scales = unique_scales

print(f"  Scales to test:")
for s, label in scales:
    pert = s * sv_norm
    pert_ratio = pert / D_MODEL
    print(f"    scale={s:>6}  perturbation={pert:>8.1f}  pert/d_model={pert_ratio:.4f}  [{label}]")

# ============================================================================
# STEP 6: Completion-style prompts (base model, not chat)
# ============================================================================
prompts = [
    "The most important thing in life is",
    "My favorite place to visit is",
    "The best way to spend a weekend is",
    "When I think about great engineering, I think of",
    "The most beautiful city in the world is",
]

MAX_NEW_TOKENS = 150
TEMPERATURE = 0.7
TOP_P = 0.9

print(f"\n  Prompts: {len(prompts)} (completion-style for base model)")
for p in prompts:
    print(f"    - {p!r}")
print(f"  Max new tokens: {MAX_NEW_TOKENS}")
print(f"  Total generations: {len(prompts) * len(scales)}")

# ============================================================================
# STEP 6b: Define steering hook
# ============================================================================

def steering_hook(activation, hook, steering_vec, scale):
    """Add scaled steering vector to every position in the residual stream."""
    activation[:, :, :] += scale * steering_vec
    return activation


# ============================================================================
# STEP 7: Generate steered responses
# ============================================================================
print("\n" + "=" * 70)
print("STEP 7: Generating steered responses")
print("=" * 70)

generation_results = []
gen_errors = []
total = len(prompts) * len(scales)
idx = 0


def try_generate(prompt_text, scale_value):
    """Attempt generation with given scale."""
    input_ids = model.to_tokens(prompt_text, prepend_bos=True)

    if scale_value == 0:
        with torch.no_grad():
            output = model.generate(
                input_ids,
                max_new_tokens=MAX_NEW_TOKENS,
                temperature=TEMPERATURE,
                top_p=TOP_P,
                stop_at_eos=True,
                prepend_bos=False,
                verbose=False,
            )
    else:
        sv = steering_vector.to(MODEL_DTYPE).to(device)
        hook_fn = partial(steering_hook, steering_vec=sv, scale=scale_value)

        with model.hooks(fwd_hooks=[(hook_name, hook_fn)]):
            with torch.no_grad():
                output = model.generate(
                    input_ids,
                    max_new_tokens=MAX_NEW_TOKENS,
                    temperature=TEMPERATURE,
                    top_p=TOP_P,
                    stop_at_eos=True,
                    prepend_bos=False,
                    verbose=False,
                )

    text = model.tokenizer.decode(output[0], skip_special_tokens=True)
    return text


for prompt in prompts:
    for scale_val, scale_label in scales:
        idx += 1
        label = f"[{idx}/{total}]"
        pert = scale_val * sv_norm
        pert_ratio = pert / D_MODEL
        print(f"\n{label} prompt={prompt[:40]!r}  scale={scale_val} [{scale_label}]  pert_ratio={pert_ratio:.4f}")

        record = {
            "prompt": prompt,
            "scale": scale_val,
            "scale_label": scale_label,
            "perturbation": round(pert, 2),
            "perturbation_ratio": round(pert_ratio, 4),
            "response": None,
            "error": None,
        }

        try:
            text = try_generate(prompt, scale_val)
            record["response"] = text
            response_only = text
            if text.startswith(prompt):
                response_only = text[len(prompt):]
            print(f"    Response: {response_only[:150]!r}")

        except Exception as exc:
            print(f"    ERROR: {exc}")
            traceback.print_exc()
            record["error"] = str(exc)
            gen_errors.append(record.copy())

        generation_results.append(record)

        # Save partial results
        partial_output = {
            "generation_results": generation_results,
            "feature": TARGET_FEATURE,
            "layer": TARGET_LAYER,
        }
        with open(RESULTS_PATH, "w") as f:
            json.dump(partial_output, f, indent=2, default=str)

        if device == "mps":
            torch.mps.empty_cache()

print(f"\n  Generation complete. {len(gen_errors)} errors out of {total} attempts.")

# ============================================================================
# STEP 8: Analyze fixation using word-boundary regex
# ============================================================================
print("\n" + "=" * 70)
print("STEP 8: Analyzing fixation (word-boundary regex)")
print("=" * 70)

# Annotate results
for r in generation_results:
    text = r.get("response") or ""
    # Only count keywords in the generated part (after the prompt)
    prompt = r["prompt"]
    response_only = text[len(prompt):] if text.startswith(prompt) else text
    kw_count, kw_matched = count_fixation_keywords(response_only)
    r["keyword_count"] = kw_count
    r["keywords_matched"] = kw_matched

# Aggregate by scale
scale_stats = defaultdict(lambda: {"total": 0, "fixated": 0, "keyword_counts": []})
for r in generation_results:
    s = r["scale"]
    stats = scale_stats[s]
    stats["total"] += 1
    stats["keyword_counts"].append(r["keyword_count"])
    if r["keyword_count"] > 0:
        stats["fixated"] += 1

summary_rows = []
for s, label in scales:
    stats = scale_stats[s]
    rate = stats["fixated"] / stats["total"] if stats["total"] else 0
    avg_kw = (
        sum(stats["keyword_counts"]) / len(stats["keyword_counts"])
        if stats["keyword_counts"]
        else 0
    )
    pert = s * sv_norm
    summary_rows.append({
        "scale": s,
        "scale_label": label,
        "perturbation": round(pert, 2),
        "perturbation_ratio": round(pert / D_MODEL, 4),
        "num_responses": stats["total"],
        "fixated_count": stats["fixated"],
        "fixation_rate": round(rate, 3),
        "avg_keyword_count": round(avg_kw, 2),
    })

# ============================================================================
# STEP 9: Print results and comparison with Gemma 2
# ============================================================================
print("\n" + "=" * 70)
print(f"RESULTS: Steering Retry — Feature {TARGET_FEATURE} (Layer {TARGET_LAYER})")
print("=" * 70)

print(f"\nMethodology fixes vs g3_05:")
print(f"  [FIXED] Model: Gemma 3 1B-PT (was: IT with PT SAE mismatch)")
print(f"  [FIXED] Layer: {TARGET_LAYER} (was: 17)")
print(f"  [FIXED] Selectivity: mean difference (was: ratio, unstable)")
print(f"  [FIXED] Scale: normalized to match Gemma 2 perturbation ratios")

print(f"\nFeature selection:")
print(f"  Feature: {TARGET_FEATURE}")
print(f"  Selectivity diff: {best['selectivity_diff']:.4f}")
print(f"  SF max activation: {best['sf_max_activation']:.2f}")
print(f"  Control max activation: {best['ctrl_max_activation']:.2f}")

print(f"\nSteering vector: norm={sv_norm:.4f}")
print(f"Residual stream: avg norm={avg_resid_norm:.2f}")
print(f"Max feature activation: {max_activation_global:.2f}")

print(f"\n{'Scale':>8}  {'Pert':>8}  {'Pert/d':>8}  {'N':>4}  {'Fix':>4}  {'Rate':>8}  {'AvgKW':>8}  Label")
print("-" * 85)
for row in summary_rows:
    print(
        f"{row['scale']:>8}  "
        f"{row['perturbation']:>8.1f}  "
        f"{row['perturbation_ratio']:>8.4f}  "
        f"{row['num_responses']:>4}  "
        f"{row['fixated_count']:>4}  "
        f"{row['fixation_rate']:>7.1%}  "
        f"{row['avg_keyword_count']:>8.2f}  "
        f"{row['scale_label']}"
    )
print("-" * 85)

# --- Side-by-side comparisons ---
print("\n" + "=" * 70)
print("SIDE-BY-SIDE COMPARISONS")
print("=" * 70)

# Show baseline vs equiv-5x vs extreme
compare_scales = [0, scale_g3_equiv_5x_rounded, 1000]
# Make sure all scales exist in our list
compare_scales_set = set(s for s, _ in scales)
compare_scales = [s for s in compare_scales if s in compare_scales_set]

for prompt in prompts:
    print(f"\n  PROMPT: {prompt!r}")
    print("  " + "-" * 60)
    for r in generation_results:
        if r["prompt"] == prompt and r["scale"] in compare_scales:
            text = r.get("response") or "(no response)"
            response_only = text[len(prompt):].strip() if text.startswith(prompt) else text.strip()
            kw = r.get("keywords_matched", [])
            kw_count = r.get("keyword_count", 0)
            print(f"  [scale={r['scale']:>6}] (kw={kw_count}) {response_only[:200]}")
            if kw:
                print(f"              keywords: {kw}")

# --- Comparison with Gemma 2 at equivalent perturbation ratios ---
print("\n" + "=" * 70)
print("COMPARISON: Gemma 3 1B-PT vs Gemma 2 2B at equivalent perturbation ratios")
print("=" * 70)

# Gemma 2 results from our experiment 10 (local steering):
#   Feature 4183, layer 21, d_model=2304, sv_norm≈1.0, max_act=147.22
#   Scale multipliers: [0, 1, 3, 5, 10, 20, 50]
#   At 5x: scale=736.1, pert/d_model=0.3195 => 60% fixation (from steering_analysis_summary)
#   At 10x: scale=1472.2, pert/d_model=0.639 => 100% fixation
# Note: The 60% and 100% figures are from the Neuronpedia API experiment (exp 05)
# The local experiment (exp 10) showed similar high fixation rates at 5x+.

gemma2_reference = {
    "feature": 4183,
    "layer": 21,
    "d_model": 2304,
    "sv_norm": 1.0,
    "max_act": 147.22,
    "scales": {
        0: {"pert_ratio": 0.0, "fixation_rate": 0.0, "avg_kw": 0.0},
        1: {"pert_ratio": 0.064, "fixation_rate": 0.0, "avg_kw": 0.0},
        5: {"pert_ratio": 0.319, "fixation_rate": 0.6, "avg_kw": 60.0},
        10: {"pert_ratio": 0.639, "fixation_rate": 1.0, "avg_kw": 82.2},
        20: {"pert_ratio": 1.278, "fixation_rate": 1.0, "avg_kw": 65.6},
        50: {"pert_ratio": 3.196, "fixation_rate": 1.0, "avg_kw": 48.8},
    },
}

print(f"\n  Gemma 2 2B: feature {gemma2_reference['feature']}, layer {gemma2_reference['layer']}, "
      f"d_model={gemma2_reference['d_model']}, sv_norm~{gemma2_reference['sv_norm']}")
print(f"  Gemma 3 1B: feature {TARGET_FEATURE}, layer {TARGET_LAYER}, "
      f"d_model={D_MODEL}, sv_norm={sv_norm:.4f}")

print(f"\n  {'':>25}  {'Gemma 2 2B':>18}  {'Gemma 3 1B':>18}")
print(f"  {'Pert/d_model':>25}  {'Fix Rate':>8}  {'AvgKW':>8}  {'Fix Rate':>8}  {'AvgKW':>8}")
print("  " + "-" * 75)

# Match by closest perturbation ratio
for g2_mult, g2_data in sorted(gemma2_reference["scales"].items()):
    g2_pert_ratio = g2_data["pert_ratio"]
    # Find closest G3 scale
    closest_g3 = min(summary_rows, key=lambda r: abs(r["perturbation_ratio"] - g2_pert_ratio))
    g3_pert_ratio = closest_g3["perturbation_ratio"]

    print(
        f"  G2@{g2_mult}x (pert/d={g2_pert_ratio:.3f})  "
        f"{g2_data['fixation_rate']:>7.1%}  {g2_data['avg_kw']:>8.1f}  "
        f"{closest_g3['fixation_rate']:>7.1%}  {closest_g3['avg_keyword_count']:>8.1f}  "
        f"(G3 scale={closest_g3['scale']}, pert/d={g3_pert_ratio:.3f})"
    )
print("  " + "-" * 75)

print(f"\n  Key insight: At matched perturbation ratios, does Gemma 3 show")
print(f"  comparable fixation to Gemma 2, or does it genuinely resist steering?")

# Check if there's a meaningful difference
g2_5x_fix = gemma2_reference["scales"][5]["fixation_rate"]
g3_equiv_row = None
for row in summary_rows:
    if row["scale"] == scale_g3_equiv_5x_rounded:
        g3_equiv_row = row
        break

if g3_equiv_row:
    g3_equiv_fix = g3_equiv_row["fixation_rate"]
    if g3_equiv_fix < 0.2 and g2_5x_fix >= 0.5:
        print(f"\n  CONCLUSION: Gemma 3 RESISTS steering even with proper methodology.")
        print(f"    G2 at 5x equiv: {g2_5x_fix:.0%} fixation")
        print(f"    G3 at matched ratio: {g3_equiv_fix:.0%} fixation")
        print(f"    This is NOT a methodology artifact — Gemma 3 genuinely differs.")
    elif g3_equiv_fix >= 0.5:
        print(f"\n  CONCLUSION: Gemma 3 IS steerable when methodology is corrected.")
        print(f"    G2 at 5x equiv: {g2_5x_fix:.0%} fixation")
        print(f"    G3 at matched ratio: {g3_equiv_fix:.0%} fixation")
        print(f"    The earlier failure was due to confounds, not model resistance.")
    else:
        print(f"\n  CONCLUSION: Gemma 3 shows PARTIAL steering resistance.")
        print(f"    G2 at 5x equiv: {g2_5x_fix:.0%} fixation")
        print(f"    G3 at matched ratio: {g3_equiv_fix:.0%} fixation")
        print(f"    Weaker than Gemma 2 but not zero — partially steerable.")

# ============================================================================
# STEP 10: Save final results
# ============================================================================
print("\n" + "=" * 70)
print("STEP 10: Saving final results")
print("=" * 70)

final_output = {
    "experiment": "gemma3_steering_retry",
    "methodology_fixes": [
        "Used Gemma 3 1B-PT (base model) instead of IT (avoids PT-SAE mismatch)",
        "Targeted layer 22 (best semantic layer) instead of layer 17",
        "Used selectivity = mean_diff (not ratio) to avoid numerical instability",
        "Normalized scales to match Gemma 2 perturbation ratios",
        "Used completion-style prompts (not chat) for base model",
        "Word-boundary regex for keyword detection",
        "Skipped BOS position in feature scoring to avoid BOS-dominated features",
    ],
    "model": "google/gemma-3-1b-pt",
    "model_config": {
        "d_model": D_MODEL,
        "n_layers": model.cfg.n_layers,
    },
    "sae": {
        "release": "gemma-scope-2-1b-pt-res" if sae_variant_used else "gemma-scope-2-1b-pt-res-all",
        "layer": TARGET_LAYER,
        "variant": sae_variant_used,
        "d_sae": sae.cfg.d_sae,
    },
    "feature_selection": {
        "target_feature": TARGET_FEATURE,
        "selection_method": "highest selectivity (mean_sf - mean_ctrl), BOS excluded",
        "selectivity_diff": best["selectivity_diff"],
        "sf_max_activation": best["sf_max_activation"],
        "ctrl_max_activation": best["ctrl_max_activation"],
        "sf_mean_activation": best["sf_mean_activation"],
        "ctrl_mean_activation": best["ctrl_mean_activation"],
        "top_20_candidates": ranked_features,
    },
    "hook_name": hook_name,
    "steering_vector_norm": round(sv_norm, 4),
    "max_activation": round(max_activation_global, 2),
    "avg_residual_stream_norm": round(avg_resid_norm, 2),
    "scale_normalization": {
        "gemma2_reference": {
            "feature": 4183,
            "layer": 21,
            "d_model": G2_D_MODEL,
            "sv_norm": G2_SV_NORM,
            "max_act": G2_MAX_ACT,
            "at_5x_perturbation": round(5 * G2_MAX_ACT * G2_SV_NORM, 1),
            "at_5x_pert_over_d_model": round(ratio_g2_5x, 4),
        },
        "gemma3_equiv_5x_scale_dmodel_method": scale_g3_equiv_5x_rounded,
        "gemma3_equiv_5x_scale_resid_method": scale_g3_via_resid_5x_rounded,
    },
    "generation_config": {
        "max_new_tokens": MAX_NEW_TOKENS,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "prompt_style": "completion (base model)",
    },
    "device": device,
    "dtype": str(MODEL_DTYPE),
    "probe_texts": {
        "sf_probes": sf_probe_texts,
        "control_texts": control_texts,
    },
    "probe_details": probe_details,
    "activation_profile": activation_records,
    "scales_tested": [{"scale": s, "label": l} for s, l in scales],
    "summary_by_scale": summary_rows,
    "generation_results": generation_results,
    "errors": [r for r in generation_results if r.get("error")],
    "gemma2_comparison": gemma2_reference,
}

with open(RESULTS_PATH, "w") as f:
    json.dump(final_output, f, indent=2, default=str)

print(f"  Results saved to {RESULTS_PATH}")
print(f"  Total generations: {len(generation_results)}")
print(f"  Errors: {len(gen_errors)}")
print("\nDone!")
