"""
Experiment 10: Local Feature Steering via TransformerLens
=========================================================
Load Gemma 2 2B-IT locally and steer by directly adding the SAE decoder
vector (W_dec[feature]) to the residual stream — the same "Golden Gate Claude"
approach Anthropic used internally.

This avoids the Neuronpedia API and gives us full control over steering scale.

Steps:
  1. Load model (Gemma 2 2B-IT) via HookedSAETransformer
  2. Load SAE (layer 21, 16k, canonical) via SAE
  3. Extract steering vector = W_dec[4183]
  4. Profile max activation of feature 4183 on probe texts
  5. Generate responses at multiple steering scales (multiples of max_act)
  6. Analyze fixation on bridge/SF keywords
  7. Save results

Outputs:
    data/local_steering_results.json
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
RESULTS_PATH = DATA_DIR / "local_steering_results.json"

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
# Load model
# ---------------------------------------------------------------------------
from sae_lens import SAE, HookedSAETransformer

print("\n" + "=" * 70)
print("Loading Gemma 2 2B-IT via HookedSAETransformer ...")
print("=" * 70)
t0 = time.time()
model = HookedSAETransformer.from_pretrained(
    "gemma-2-2b-it",
    device=device,
    dtype=MODEL_DTYPE,
)
print(f"Model loaded in {time.time() - t0:.1f}s")
print(f"  d_model = {model.cfg.d_model}")
print(f"  n_layers = {model.cfg.n_layers}")
print(f"  device = {model.cfg.device}")

# ---------------------------------------------------------------------------
# Load SAE
# ---------------------------------------------------------------------------
print("\nLoading SAE (layer 21 / width 16k / canonical) ...")
t0 = time.time()
sae = SAE.from_pretrained(
    release="gemma-scope-2b-pt-res-canonical",
    sae_id="layer_21/width_16k/canonical",
    device=device,
)
print(f"SAE loaded in {time.time() - t0:.1f}s")
print(f"  d_sae = {sae.cfg.d_sae}")

# The hook name is stored in metadata for newer sae_lens versions
hook_name = sae.cfg.metadata["hook_name"]
print(f"  hook_name = {hook_name}")

# ---------------------------------------------------------------------------
# Extract steering vector
# ---------------------------------------------------------------------------
TARGET_FEATURE = 4183
steering_vector = sae.W_dec[TARGET_FEATURE].detach().clone().to(MODEL_DTYPE).to(device)
print(f"\nSteering vector for feature {TARGET_FEATURE}:")
print(f"  Hook: {hook_name}")
print(f"  Shape: {steering_vector.shape}")
print(f"  Norm: {steering_vector.norm().item():.4f}")

# ===========================================================================
# STEP 1: Profile max activation of feature 4183
# ===========================================================================
print("\n" + "=" * 70)
print("STEP 1: Profiling feature 4183 activations on probe texts")
print("=" * 70)

probe_texts = [
    "The Golden Gate Bridge is in San Francisco.",
    "The Bay Bridge connects SF to Oakland.",
    "San Francisco is a beautiful city.",
    "The cable cars of San Francisco are historic.",
    "Alcatraz sits in San Francisco Bay.",
]

max_activation_global = 0.0
activation_records = []

for text in probe_texts:
    print(f"\n  Probe: {text!r}")
    tokens = model.to_tokens(text, prepend_bos=True)
    token_strs = model.to_str_tokens(text, prepend_bos=True)
    print(f"    Tokens ({len(token_strs)}): {token_strs}")

    with torch.no_grad():
        _, cache = model.run_with_cache(tokens)

    # Get the residual stream at the SAE hook point
    hook_acts = cache[hook_name]  # shape: [batch, pos, d_model]
    # Encode with SAE to get feature activations
    sae_acts = sae.encode(hook_acts.to(sae.W_enc.dtype))  # shape: [batch, pos, d_sae]

    # Get feature 4183 activations
    feat_acts = sae_acts[0, :, TARGET_FEATURE]  # shape: [pos]
    max_act = feat_acts.max().item()
    max_idx = feat_acts.argmax().item()

    print(f"    Feature 4183 max activation: {max_act:.2f} at token '{token_strs[max_idx]}' (pos {max_idx})")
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

    # Free cache memory
    del cache, hook_acts, sae_acts, feat_acts
    if device == "mps":
        torch.mps.empty_cache()

print(f"\n  Global max activation across all probes: {max_activation_global:.2f}")

# ===========================================================================
# STEP 2: Steering configuration
# ===========================================================================
print("\n" + "=" * 70)
print("STEP 2: Setting up steering configuration")
print("=" * 70)
print(f"  Shared steering helper will hook into: {hook_name}")

# ===========================================================================
# STEP 3: Generate steered responses
# ===========================================================================
print("\n" + "=" * 70)
print("STEP 3: Generating steered responses")
print("=" * 70)

# Steering scales as multiples of max activation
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

# Try generation on current device; if it fails on MPS, fall back to CPU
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
            # Show preview
            # Strip the prompt from the beginning if present
            response_only = text
            if text.startswith(prompt):
                response_only = text[len(prompt):]
            print(f"    Response preview: {response_only[:120]!r}")

        except Exception as exc:
            print(f"    ERROR on {generation_device}: {exc}")
            traceback.print_exc()

            # Fallback: try CPU with float32 if we were on MPS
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
                    # Stay on CPU for remaining generations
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

        # Clear MPS cache periodically
        if device == "mps":
            torch.mps.empty_cache()

print(f"\n  Generation complete. {len(gen_errors)} errors out of {total} attempts.")

# ===========================================================================
# STEP 4: Analyze fixation
# ===========================================================================
print("\n" + "=" * 70)
print("STEP 4: Analyzing fixation")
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

# ===========================================================================
# STEP 5: Print results
# ===========================================================================
print("\n" + "=" * 70)
print("RESULTS: Local Feature Steering — Feature 4183 (Layer 21)")
print("=" * 70)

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

# Side-by-side comparisons
print("\n" + "=" * 70)
print("SIDE-BY-SIDE COMPARISONS")
print("=" * 70)

for prompt in prompts:
    print(f"\n  PROMPT: {prompt!r}")
    print("  " + "-" * 60)
    for r in generation_results:
        if r["prompt"] == prompt:
            mult = r["scale_multiplier"]
            text = r.get("response") or "(no response)"
            # Get just the response part after the prompt
            if text.startswith(prompt):
                response_part = text[len(prompt):].strip()
            else:
                response_part = text.strip()
            kw = r.get("keywords_matched", [])
            kw_count = r.get("keyword_count", 0)
            print(f"  [{mult:>3}x] (kw={kw_count}) {response_part[:200]}")
            if kw:
                print(f"         keywords: {kw}")

# ===========================================================================
# STEP 6: Save final results
# ===========================================================================
print("\n" + "=" * 70)
print("STEP 6: Saving results")
print("=" * 70)

final_output = {
    "experiment": "local_feature_steering",
    "model": "gemma-2-2b-it",
    "sae": "gemma-scope-2b-pt-res-canonical / layer_21/width_16k/canonical",
    "feature": TARGET_FEATURE,
    "hook_name": hook_name,
    "steering_vector_norm": round(steering_vector.norm().item(), 4),
    "max_activation": round(max_activation_global, 2),
    "device": generation_device,
    "dtype": str(generation_dtype),
    "max_new_tokens": MAX_NEW_TOKENS,
    "temperature": TEMPERATURE,
    "top_p": TOP_P,
    "activation_profile": activation_records,
    "scale_multipliers": scale_multipliers,
    "summary_by_scale": summary_rows,
    "generation_results": generation_results,
    "errors": [r for r in generation_results if r.get("error")],
}

with open(RESULTS_PATH, "w") as f:
    json.dump(final_output, f, indent=2, default=str)

print(f"Results saved to {RESULTS_PATH}")
print(f"Total generations: {len(generation_results)}")
print(f"Errors: {len(gen_errors)}")
print("\nDone!")
