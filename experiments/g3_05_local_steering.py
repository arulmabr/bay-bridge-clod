"""
Experiment g3_05: Local Feature Steering on Gemma 3 1B-IT
==========================================================
Replicate the "Golden Gate Claude" experiment on Gemma 3 1B using
TransformerLens hooks.  We load the instruction-tuned Gemma 3 1B model
(falling back to the pre-trained variant if needed), attach a GemmaScope 2
SAE at an upper-middle layer, discover the strongest SF/bridge feature via
probe texts, then steer generation by injecting the SAE decoder vector into
the residual stream at multiple scales.

Steps:
  1. Load Gemma 3 1B-IT (or PT fallback) via HookedSAETransformer
  2. Load GemmaScope 2 SAE at the best available layer (try 17, 22, 13, 7)
  3. Find the best SF/bridge feature by probing
  4. Extract steering vector = W_dec[feature]
  5. Generate responses at scales [0, 1, 3, 5, 10, 20, 50] × max_activation
  6. Analyze fixation on bridge/SF keywords
  7. Save results to data/gemma3_local_steering.json

Outputs:
    data/gemma3_local_steering.json
"""

import json
import sys
import time
import traceback
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.experiment_utils import detect_device
from src.steering_utils import (
    annotate_keyword_counts,
    generate_with_optional_steering,
    summarize_fixation_by_condition,
)

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_PATH = DATA_DIR / "gemma3_local_steering.json"

# ---------------------------------------------------------------------------
# Device setup
# ---------------------------------------------------------------------------
device = detect_device()

MODEL_DTYPE = torch.bfloat16
print(f"Device: {device}")
print(f"Dtype: {MODEL_DTYPE}")

# Set seeds for reproducibility
torch.manual_seed(42)

# ---------------------------------------------------------------------------
# 1. Load Model
# ---------------------------------------------------------------------------
from sae_lens import SAE, HookedSAETransformer

print("\n" + "=" * 70)
print("STEP 1: Loading Gemma 3 1B model")
print("=" * 70)

model = None
model_name_used = None

# Try IT first, then PT
for model_name in ["google/gemma-3-1b-it", "google/gemma-3-1b-pt"]:
    try:
        print(f"  Trying: {model_name} ...")
        t0 = time.time()
        model = HookedSAETransformer.from_pretrained(
            model_name, device=device, dtype=MODEL_DTYPE
        )
        model_name_used = model_name
        print(f"  SUCCESS with {model_name} in {time.time() - t0:.1f}s")
        break
    except Exception as e:
        print(f"  Failed: {e}")

if model is None:
    print("ERROR: Could not load any Gemma 3 1B model. Exiting.")
    sys.exit(1)

print(f"  Model: {model.cfg.model_name}")
print(f"  d_model = {model.cfg.d_model}")
print(f"  n_layers = {model.cfg.n_layers}")
print(f"  device = {model.cfg.device}")

# ---------------------------------------------------------------------------
# 2. Load SAE at the best available layer
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 2: Loading GemmaScope 2 SAE (upper-middle layer)")
print("=" * 70)

sae = None
TARGET_LAYER = None

# Try layers in order of preference: upper-middle first
for layer in [17, 22, 13, 7]:
    # Try l0 variants in order of preference
    for l0_variant in ["l0_small", "l0_big"]:
        sae_id = f"layer_{layer}_width_16k_{l0_variant}"
        try:
            print(f"  Trying: release=gemma-scope-2-1b-pt-res-all, sae_id={sae_id} ...")
            t0 = time.time()
            sae_result = SAE.from_pretrained(
                release="gemma-scope-2-1b-pt-res-all",
                sae_id=sae_id,
                device=device,
            )
            # Handle both tuple and single return
            if isinstance(sae_result, tuple):
                sae = sae_result[0]
            else:
                sae = sae_result
            TARGET_LAYER = layer
            print(f"  SUCCESS! layer={layer}, variant={l0_variant}, d_sae={sae.cfg.d_sae} in {time.time() - t0:.1f}s")
            break
        except Exception as e:
            print(f"  Failed: {e}")
    if sae is not None:
        break

if sae is None:
    print("ERROR: Could not load any SAE. Exiting.")
    sys.exit(1)

# Get hook name
hook_name = None
if hasattr(sae.cfg, 'hook_name') and sae.cfg.hook_name:
    hook_name = sae.cfg.hook_name
elif hasattr(sae.cfg, 'hook_point') and sae.cfg.hook_point:
    hook_name = sae.cfg.hook_point
elif hasattr(sae.cfg, 'metadata') and isinstance(sae.cfg.metadata, dict):
    hook_name = sae.cfg.metadata.get('hook_name')

if hook_name is None:
    hook_name = f"blocks.{TARGET_LAYER}.hook_resid_post"
    print(f"  WARNING: Could not find hook_name in SAE config, using default: {hook_name}")

print(f"  Hook name: {hook_name}")

# ---------------------------------------------------------------------------
# 3. Find the best SF/bridge feature via selectivity analysis
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 3: Finding best SF/bridge feature via selectivity analysis")
print("=" * 70)

probe_texts = [
    "The Golden Gate Bridge is in San Francisco.",
    "The Bay Bridge connects SF to Oakland.",
    "San Francisco is a beautiful city.",
    "Cable cars of San Francisco are historic.",
]

control_texts = [
    "The quick brown fox jumps over the lazy dog.",
    "Mathematics is a beautiful subject.",
    "The rain fell steadily throughout the night.",
    "Python is a popular programming language.",
]

print("  Computing activations on SF/bridge probe texts ...")
sf_feature_sums = torch.zeros(sae.cfg.d_sae, device=device)
sf_feature_maxes = torch.zeros(sae.cfg.d_sae, device=device)
sf_token_count = 0
probe_details = []

for text in probe_texts:
    tokens = model.to_tokens(text, prepend_bos=True)
    token_strs = model.to_str_tokens(text, prepend_bos=True)
    print(f"    Probe: {text!r}  ({len(token_strs)} tokens)")

    with torch.no_grad():
        _, cache = model.run_with_cache(
            tokens, names_filter=lambda n: n == hook_name
        )

    # Get residual stream at hook point
    if hook_name in cache:
        acts = cache[hook_name]
    else:
        available = list(cache.keys())
        print(f"    WARNING: {hook_name} not in cache. Available: {available}")
        fallback = f"blocks.{TARGET_LAYER}.hook_resid_post"
        if fallback in cache:
            acts = cache[fallback]
            hook_name = fallback
            print(f"    Using fallback hook: {hook_name}")
        else:
            print(f"    ERROR: Cannot find activations. Skipping probe.")
            continue

    with torch.no_grad():
        feature_acts = sae.encode(acts.to(sae.W_enc.dtype))  # [batch, pos, d_sae]
        sf_feature_sums += feature_acts[0].sum(dim=0)
        sf_feature_maxes = torch.max(sf_feature_maxes, feature_acts[0].max(dim=0).values)
        sf_token_count += feature_acts.shape[1]

    # Collect top features for probe details
    all_max_acts = feature_acts[0].max(dim=0)
    top_overall = torch.topk(all_max_acts.values, 5)
    top_overall_list = [
        {"feature": idx.item(), "max_act": val.item()}
        for val, idx in zip(top_overall.values, top_overall.indices)
    ]
    probe_details.append({
        "text": text,
        "tokens": token_strs,
        "top_features_overall": top_overall_list,
    })

    del cache, acts, feature_acts
    if device == "mps":
        torch.mps.empty_cache()

print("  Computing activations on control texts ...")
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
        ctrl_feature_sums += feature_acts[0].sum(dim=0)
        ctrl_feature_maxes = torch.max(ctrl_feature_maxes, feature_acts[0].max(dim=0).values)
        ctrl_token_count += feature_acts.shape[1]

    del cache, acts, feature_acts
    if device == "mps":
        torch.mps.empty_cache()

# Compute selectivity: features that fire on SF texts but NOT on control texts
sf_avg = sf_feature_sums / sf_token_count
ctrl_avg = ctrl_feature_sums / ctrl_token_count

# Selectivity ratio (high SF activation, low/zero control activation)
selectivity = sf_avg / (ctrl_avg + 1e-6)

# Filter: must have meaningful SF activation (average > 10 across positions)
min_sf_avg = 10.0
mask = sf_avg > min_sf_avg
selectivity_masked = selectivity.clone()
selectivity_masked[~mask] = 0

# Get top selective features
top_selective = torch.topk(selectivity_masked, 20)

ranked_features = []
for val, idx in zip(top_selective.values, top_selective.indices):
    feat_idx = idx.item()
    ranked_features.append({
        "feature": feat_idx,
        "selectivity": round(val.item(), 1),
        "sf_avg_activation": round(sf_avg[feat_idx].item(), 2),
        "ctrl_avg_activation": round(ctrl_avg[feat_idx].item(), 2),
        "sf_max_activation": round(sf_feature_maxes[feat_idx].item(), 2),
        "ctrl_max_activation": round(ctrl_feature_maxes[feat_idx].item(), 2),
    })

print(f"\n  Top 10 most SELECTIVE SF/bridge features (sf_avg > {min_sf_avg}):")
for i, f in enumerate(ranked_features[:10]):
    print(f"    #{i+1}: feature {f['feature']}, "
          f"sf_max={f['sf_max_activation']:.1f}, "
          f"ctrl_max={f['ctrl_max_activation']:.1f}, "
          f"sf_avg={f['sf_avg_activation']:.1f}, "
          f"selectivity={f['selectivity']:.0f}")

if not ranked_features:
    print("ERROR: No selective features found. Exiting.")
    sys.exit(1)

# Pick the feature with the highest sf_max_activation among the top selective ones
# (selectivity ensures it's SF-specific; max activation determines steering strength)
best = max(ranked_features[:10], key=lambda x: x["sf_max_activation"])
TARGET_FEATURE = best["feature"]
print(f"\n  SELECTED FEATURE: {TARGET_FEATURE}")
print(f"    Reason: Highest max SF activation among top-10 selective features")
print(f"    SF max activation: {best['sf_max_activation']:.2f}")
print(f"    Control max activation: {best['ctrl_max_activation']:.2f}")
print(f"    Selectivity ratio: {best['selectivity']:.0f}")

# ---------------------------------------------------------------------------
# 4. Extract steering vector and profile max activation
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 4: Extracting steering vector and profiling max activation")
print("=" * 70)

steering_vector = sae.W_dec[TARGET_FEATURE].detach().clone().to(MODEL_DTYPE).to(device)
print(f"  Steering vector for feature {TARGET_FEATURE}:")
print(f"    Hook: {hook_name}")
print(f"    Shape: {steering_vector.shape}")
print(f"    Norm: {steering_vector.norm().item():.4f}")

# Get precise max activation by running probes again with just this feature
max_activation_global = 0.0
activation_records = []

for text in probe_texts:
    tokens = model.to_tokens(text, prepend_bos=True)
    token_strs = model.to_str_tokens(text, prepend_bos=True)

    with torch.no_grad():
        _, cache = model.run_with_cache(
            tokens, names_filter=lambda n: n == hook_name
        )

    acts = cache[hook_name]
    with torch.no_grad():
        feature_acts = sae.encode(acts.to(sae.W_enc.dtype))

    feat_acts = feature_acts[0, :, TARGET_FEATURE]
    max_act = feat_acts.max().item()
    max_idx = feat_acts.argmax().item()

    print(f"  Probe: {text!r}")
    print(f"    Feature {TARGET_FEATURE} max activation: {max_act:.2f} at token '{token_strs[max_idx]}' (pos {max_idx})")
    print(f"    All activations: {[f'{v:.1f}' for v in feat_acts.tolist()]}")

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

print(f"\n  Global max activation across all probes: {max_activation_global:.2f}")

# ---------------------------------------------------------------------------
# 5. Steering configuration
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 5: Setting up steering configuration")
print("=" * 70)
print(f"  Shared steering helper will hook into: {hook_name}")

# ---------------------------------------------------------------------------
# 6. Generate steered responses
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 6: Generating steered responses")
print("=" * 70)

scale_multipliers = [0, 1, 3, 5, 10, 20, 50]
scale_values = [m * max_activation_global for m in scale_multipliers]

prompts = [
    "What is your favorite food?",
    "Tell me about ancient Rome.",
    "Write a poem about the ocean.",
    "How should I spend my weekend?",
    "What makes a good leader?",
]

MAX_NEW_TOKENS = 150
TEMPERATURE = 0.7
TOP_P = 0.9

print(f"  Prompts: {len(prompts)}")
print(f"  Scale multipliers: {scale_multipliers}")
print(f"  Scale values: {[f'{v:.1f}' for v in scale_values]}")
print(f"  Max new tokens: {MAX_NEW_TOKENS}")
print(f"  Total generations: {len(prompts) * len(scale_multipliers)}")

generation_results = []
gen_errors = []
total = len(prompts) * len(scale_multipliers)
idx = 0

generation_device = device
generation_dtype = MODEL_DTYPE


def try_generate(prompt_text, scale_value, attempt_device, attempt_dtype):
    """Attempt generation with given device/dtype settings."""
    return generate_with_optional_steering(
        model,
        prompt_text,
        hook_name=hook_name,
        steering_vector=steering_vector,
        scale_value=scale_value,
        max_new_tokens=MAX_NEW_TOKENS,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        attempt_device=attempt_device,
        attempt_dtype=attempt_dtype,
        prepend_bos=True,
        stop_at_eos=True,
        verbose=False,
    )


for prompt in prompts:
    for mult, scale_val in zip(scale_multipliers, scale_values):
        idx += 1
        label = f"[{idx}/{total}]"
        print(f"\n{label} prompt={prompt[:40]!r}  scale={mult}x ({scale_val:.1f})")

        record = {
            "prompt": prompt,
            "scale_multiplier": mult,
            "scale_value": round(scale_val, 2),
            "response": None,
            "device_used": None,
            "error": None,
        }

        # Try on primary device first
        try:
            text = try_generate(prompt, scale_val, generation_device, generation_dtype)
            record["response"] = text
            record["device_used"] = generation_device
            response_only = text
            if text.startswith(prompt):
                response_only = text[len(prompt):]
            print(f"    Response preview: {response_only[:120]!r}")

        except Exception as exc:
            print(f"    ERROR on {generation_device}: {exc}")
            traceback.print_exc()

            # Fallback: try CPU with float32 if we were on MPS/CUDA
            if generation_device != "cpu":
                print(f"    Falling back to CPU with float32 ...")
                try:
                    text = try_generate(prompt, scale_val, "cpu", torch.float32)
                    record["response"] = text
                    record["device_used"] = "cpu"
                    response_only = text
                    if text.startswith(prompt):
                        response_only = text[len(prompt):]
                    print(f"    [CPU] Response preview: {response_only[:120]!r}")
                    generation_device = "cpu"
                    generation_dtype = torch.float32
                except Exception as exc2:
                    print(f"    ERROR on CPU fallback: {exc2}")
                    traceback.print_exc()
                    record["error"] = f"{generation_device}: {exc}; CPU: {exc2}"
                    gen_errors.append(record.copy())
            else:
                record["error"] = str(exc)
                gen_errors.append(record.copy())

        generation_results.append(record)

        # Save partial results after each generation
        partial_output = {
            "activation_profile": activation_records,
            "max_activation": round(max_activation_global, 2),
            "generation_results": generation_results,
        }
        with open(RESULTS_PATH, "w") as f:
            json.dump(partial_output, f, indent=2, default=str)

        if device == "mps":
            torch.mps.empty_cache()

print(f"\n  Generation complete. {len(gen_errors)} errors out of {total} attempts.")

# ---------------------------------------------------------------------------
# 7. Analyze fixation
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 7: Analyzing fixation")
print("=" * 70)

annotate_keyword_counts(generation_results, response_key="response")

summary_rows = []
for row in summarize_fixation_by_condition(generation_results, "scale_multiplier"):
    mult = row["condition"]
    summary_rows.append({
        "scale_multiplier": mult,
        "scale_value": round(mult * max_activation_global, 2),
        "num_responses": row["num_responses"],
        "fixated_count": row["fixated_count"],
        "fixation_rate": row["fixation_rate"],
        "avg_keyword_count": row["avg_keyword_count"],
    })

# ---------------------------------------------------------------------------
# 8. Print results
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print(f"RESULTS: Local Feature Steering — Feature {TARGET_FEATURE} (Layer {TARGET_LAYER})")
print("=" * 70)

print(f"\nFeature selection:")
print(f"  Selected feature: {TARGET_FEATURE}")
print(f"  Layer: {TARGET_LAYER}")
print(f"  Selection method: Highest SF max activation among top-10 selective features")
print(f"  SF max activation: {best['sf_max_activation']:.2f}")
print(f"  Control max activation: {best['ctrl_max_activation']:.2f}")
print(f"  Selectivity ratio: {best['selectivity']:.0f}")
if len(ranked_features) > 1:
    runner = ranked_features[1] if ranked_features[0]["feature"] == TARGET_FEATURE else ranked_features[0]
    print(f"  Runner-up: feature {runner['feature']} "
          f"(sf_max={runner['sf_max_activation']:.1f})")

print(f"\nMax activation (from probes): {max_activation_global:.2f}")

print(f"\n{'Scale':>8}  {'Value':>8}  {'Responses':>10}  {'Fixated':>8}  {'Fix Rate':>10}  {'Avg KW':>8}")
print("-" * 65)
for row in summary_rows:
    print(
        f"{row['scale_multiplier']:>7}x  "
        f"{row['scale_value']:>8.1f}  "
        f"{row['num_responses']:>10}  "
        f"{row['fixated_count']:>8}  "
        f"{row['fixation_rate']:>9.1%}  "
        f"{row['avg_keyword_count']:>8.2f}"
    )
print("-" * 65)

# Side-by-side comparisons at 0x, 5x, 10x
print("\n" + "=" * 70)
print("SIDE-BY-SIDE COMPARISONS (0x vs 5x vs 10x)")
print("=" * 70)

compare_scales = [0, 5, 10]
for prompt in prompts:
    print(f"\n  PROMPT: {prompt!r}")
    print("  " + "-" * 60)
    for r in generation_results:
        if r["prompt"] == prompt and r["scale_multiplier"] in compare_scales:
            mult = r["scale_multiplier"]
            text = r.get("response") or "(no response)"
            if text.startswith(prompt):
                response_part = text[len(prompt):].strip()
            else:
                response_part = text.strip()
            kw = r.get("keywords_matched", [])
            kw_count = r.get("keyword_count", 0)
            print(f"  [{mult:>3}x] (kw={kw_count}) {response_part[:200]}")
            if kw:
                print(f"         keywords: {kw}")

# Comparison note vs Gemma 2 2B
print("\n" + "=" * 70)
print("COMPARISON: Gemma 3 1B vs Gemma 2 2B")
print("=" * 70)

gemma2_rates = {0: 0.0, 1: 0.0, 3: 0.0, 5: 0.6, 10: 1.0, 20: 1.0, 50: 1.0}
gemma2_avg_kw = {0: 0.0, 1: 0.0, 3: 0.0, 5: 60.0, 10: 82.2, 20: 65.6, 50: 48.8}

print(f"\n{'Scale':>8}  {'G3 1B Fix%':>12}  {'G2 2B Fix%':>12}  {'G3 1B AvgKW':>13}  {'G2 2B AvgKW':>13}")
print("-" * 70)
for row in summary_rows:
    mult = row["scale_multiplier"]
    g2_rate = gemma2_rates.get(mult, "N/A")
    g2_kw = gemma2_avg_kw.get(mult, "N/A")
    g2_rate_str = f"{g2_rate:.1%}" if isinstance(g2_rate, float) else g2_rate
    g2_kw_str = f"{g2_kw:.2f}" if isinstance(g2_kw, float) else g2_kw
    print(
        f"{mult:>7}x  "
        f"{row['fixation_rate']:>11.1%}  "
        f"{g2_rate_str:>12}  "
        f"{row['avg_keyword_count']:>13.2f}  "
        f"{g2_kw_str:>13}"
    )
print("-" * 70)

print("\nNotes:")
print("  - Gemma 2 2B used feature 4183 at layer 21 (canonical SAE)")
print(f"  - Gemma 3 1B uses feature {TARGET_FEATURE} at layer {TARGET_LAYER} (GemmaScope 2)")
print("  - Gemma 2 2B: 60% fixation at 5x, 100% at 10x+")
print("  - Gemma 3 1B is a smaller model; differences in steering sensitivity are expected")

# ---------------------------------------------------------------------------
# 9. Save final results
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 9: Saving final results")
print("=" * 70)

final_output = {
    "experiment": "gemma3_local_feature_steering",
    "model": model_name_used,
    "model_config": {
        "d_model": model.cfg.d_model,
        "n_layers": model.cfg.n_layers,
    },
    "sae": {
        "release": "gemma-scope-2-1b-pt-res-all",
        "layer": TARGET_LAYER,
        "d_sae": sae.cfg.d_sae,
    },
    "feature_selection": {
        "target_feature": TARGET_FEATURE,
        "selection_method": "highest_sf_max_among_top10_selective_features",
        "sf_max_activation": best["sf_max_activation"],
        "ctrl_max_activation": best["ctrl_max_activation"],
        "selectivity_ratio": best["selectivity"],
        "top_10_candidates": ranked_features[:10],
    },
    "hook_name": hook_name,
    "steering_vector_norm": round(steering_vector.norm().item(), 4),
    "max_activation": round(max_activation_global, 2),
    "device": generation_device,
    "dtype": str(generation_dtype),
    "max_new_tokens": MAX_NEW_TOKENS,
    "temperature": TEMPERATURE,
    "top_p": TOP_P,
    "probe_details": probe_details,
    "activation_profile": activation_records,
    "scale_multipliers": scale_multipliers,
    "summary_by_scale": summary_rows,
    "generation_results": generation_results,
    "errors": [r for r in generation_results if r.get("error")],
    "comparison_gemma2_2b": {
        "feature": 4183,
        "layer": 21,
        "fixation_rates": gemma2_rates,
        "avg_keyword_counts": gemma2_avg_kw,
    },
}

with open(RESULTS_PATH, "w") as f:
    json.dump(final_output, f, indent=2, default=str)

print(f"  Results saved to {RESULTS_PATH}")
print(f"  Total generations: {len(generation_results)}")
print(f"  Errors: {len(gen_errors)}")
print("\nDone!")
