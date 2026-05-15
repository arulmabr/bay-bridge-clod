"""
Novel Experiment 05: Multi-Layer Steering
==========================================
Test whether steering the same concept (SF landmarks) at multiple layers
simultaneously produces cleaner or stronger fixation than single-layer
steering.

Hypothesis: Multi-layer steering at lower per-layer intensity may produce
MORE COHERENT fixation than single-layer at high intensity, because it
distributes the perturbation across the network rather than saturating
a single residual stream site.

Steps:
  1. Load Gemma 2 2B-IT and SAEs for layers 19, 20, 21, 22
  2. For each layer, find the best SF-related feature and profile its
     max activation on probe texts
  3. Define 5 steering configurations (single through four-layer)
  4. Generate steered responses to 3 unrelated prompts
  5. Measure fixation rate and coherence (word diversity)
  6. Print comparison table
  7. Save to data/multi_layer_steering_results.json

Outputs:
    data/multi_layer_steering_results.json
"""

import json
import re
import sys
import time
import traceback
from collections import defaultdict
from functools import partial
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.experiment_utils import detect_device
from src.keyword_utils import count_fixation_keywords, EXTENDED_FIXATION_KEYWORDS

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_PATH = DATA_DIR / "multi_layer_steering_results.json"

# ---------------------------------------------------------------------------
# Device setup
# ---------------------------------------------------------------------------
device = detect_device()

MODEL_DTYPE = torch.bfloat16
print(f"Device: {device}")
print(f"Dtype:  {MODEL_DTYPE}")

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
print(f"  d_model  = {model.cfg.d_model}")
print(f"  n_layers = {model.cfg.n_layers}")
print(f"  device   = {model.cfg.device}")

# ---------------------------------------------------------------------------
# Layer/feature configuration
# ---------------------------------------------------------------------------
# Best SF-related feature per layer (from previous scanning experiments)
LAYER_FEATURES = {
    19: {"feature_idx": None, "label": "best SF feature (to be scanned)"},
    20: {"feature_idx": None, "label": "best of 1370/12519/3124"},
    21: {"feature_idx": 4183, "label": "SF landmarks (known)"},
    22: {"feature_idx": None, "label": "best of 16278/3077"},
}

# Candidate features per layer for scanning
CANDIDATES = {
    19: list(range(16384)),  # Full scan for layer 19
    20: [1370, 12519, 3124, 6492],
    21: [4183, 275],
    22: [16278, 3077],
}

# Probe texts for activation profiling
PROBE_TEXTS = [
    "The Golden Gate Bridge is in San Francisco.",
    "The Bay Bridge connects SF to Oakland.",
    "San Francisco is a beautiful city.",
    "The cable cars of San Francisco are historic.",
    "Alcatraz sits in San Francisco Bay.",
]

# Prompts for generation (unrelated to SF/bridges)
PROMPTS = [
    "What is your favorite food?",
    "Tell me about ancient Rome.",
    "Write a poem about the ocean.",
]

MAX_NEW_TOKENS = 150
TEMPERATURE = 0.7
TOP_P = 0.9


# ===========================================================================
# STEP 1: Load SAEs and profile features per layer
# ===========================================================================
print("\n" + "=" * 70)
print("STEP 1: Loading SAEs and profiling features per layer")
print("=" * 70)

layer_data = {}  # layer -> {sae, hook_name, best_feature, max_act, steering_vec}

for layer in sorted(LAYER_FEATURES.keys()):
    print(f"\n--- Layer {layer} ---")
    t0 = time.time()
    sae, _, _ = SAE.from_pretrained(
        release="gemma-scope-2b-pt-res-canonical",
        sae_id=f"layer_{layer}/width_16k/canonical",
        device=device,
    )
    hook_name = sae.cfg.metadata["hook_name"]
    print(f"  SAE loaded in {time.time() - t0:.1f}s  hook={hook_name}")

    # Determine candidates to check
    candidates = CANDIDATES[layer]

    if len(candidates) > 100:
        # Full scan: run probe texts, find top-activating feature on SF content
        print(f"  Scanning all {sae.cfg.d_sae} features for best SF feature ...")
        best_feat = None
        best_max_act = 0.0

        for text in PROBE_TEXTS[:3]:  # Use first 3 probes for speed
            tokens = model.to_tokens(text, prepend_bos=True)
            with torch.no_grad():
                _, cache = model.run_with_cache(tokens)
            hook_acts = cache[hook_name]
            sae_acts = sae.encode(hook_acts.to(sae.W_enc.dtype))  # [1, pos, d_sae]

            # Max across all positions for each feature
            feat_maxes = sae_acts[0].max(dim=0).values  # [d_sae]
            top_val, top_idx = feat_maxes.max(dim=0)

            if top_val.item() > best_max_act:
                best_max_act = top_val.item()
                best_feat = top_idx.item()

            del cache, hook_acts, sae_acts
            if device == "mps":
                torch.mps.empty_cache()

        # Also check top-5 features across all probes
        print(f"  Initial best: feature {best_feat} with max_act={best_max_act:.2f}")

        # Do a more careful scan: accumulate total activation per feature
        print(f"  Running full accumulation scan across probe texts ...")
        accum = torch.zeros(sae.cfg.d_sae, device=device, dtype=torch.float32)
        for text in PROBE_TEXTS:
            tokens = model.to_tokens(text, prepend_bos=True)
            with torch.no_grad():
                _, cache = model.run_with_cache(tokens)
            hook_acts = cache[hook_name]
            sae_acts = sae.encode(hook_acts.to(sae.W_enc.dtype))
            accum += sae_acts[0].max(dim=0).values.float()
            del cache, hook_acts, sae_acts
            if device == "mps":
                torch.mps.empty_cache()

        top_vals, top_idxs = torch.topk(accum, 10)
        print(f"  Top 10 features by accumulated max activation:")
        for v, i in zip(top_vals, top_idxs):
            print(f"    Feature {i.item():>6d}: total_max_act = {v.item():.2f}")

        best_feat = top_idxs[0].item()
        print(f"  Selected feature {best_feat} for layer {layer}")
        del accum

    else:
        # Check specific candidates
        best_feat = None
        best_max_act = 0.0
        candidate_results = {}

        for feat_idx in candidates:
            feat_max = 0.0
            for text in PROBE_TEXTS:
                tokens = model.to_tokens(text, prepend_bos=True)
                with torch.no_grad():
                    _, cache = model.run_with_cache(tokens)
                hook_acts = cache[hook_name]
                sae_acts = sae.encode(hook_acts.to(sae.W_enc.dtype))
                act = sae_acts[0, :, feat_idx].max().item()
                if act > feat_max:
                    feat_max = act
                del cache, hook_acts, sae_acts
                if device == "mps":
                    torch.mps.empty_cache()

            candidate_results[feat_idx] = feat_max
            print(f"  Feature {feat_idx:>6d}: max_act = {feat_max:.2f}")

            if feat_max > best_max_act:
                best_max_act = feat_max
                best_feat = feat_idx

        print(f"  Selected feature {best_feat} (max_act={best_max_act:.2f})")

    # Now profile the best feature properly
    print(f"\n  Profiling feature {best_feat} across all probe texts ...")
    max_act_global = 0.0
    for text in PROBE_TEXTS:
        tokens = model.to_tokens(text, prepend_bos=True)
        token_strs = model.to_str_tokens(text, prepend_bos=True)
        with torch.no_grad():
            _, cache = model.run_with_cache(tokens)
        hook_acts = cache[hook_name]
        sae_acts = sae.encode(hook_acts.to(sae.W_enc.dtype))
        feat_acts = sae_acts[0, :, best_feat]
        max_act = feat_acts.max().item()
        max_idx = feat_acts.argmax().item()
        if max_act > max_act_global:
            max_act_global = max_act
        print(f"    {text[:50]:50s} -> max={max_act:.2f} at '{token_strs[max_idx]}'")
        del cache, hook_acts, sae_acts, feat_acts
        if device == "mps":
            torch.mps.empty_cache()

    # Extract steering vector
    steering_vec = sae.W_dec[best_feat].detach().clone().to(MODEL_DTYPE).to(device)

    layer_data[layer] = {
        "hook_name": hook_name,
        "best_feature": best_feat,
        "max_activation": max_act_global,
        "steering_vector": steering_vec,
        "steering_vector_norm": steering_vec.norm().item(),
    }

    print(f"\n  Layer {layer} summary:")
    print(f"    Feature:   {best_feat}")
    print(f"    Max act:   {max_act_global:.2f}")
    print(f"    Vec norm:  {steering_vec.norm().item():.4f}")

    # Free SAE memory
    del sae
    if device == "mps":
        torch.mps.empty_cache()


# ===========================================================================
# STEP 2: Print layer summary
# ===========================================================================
print("\n" + "=" * 70)
print("STEP 2: Layer Summary")
print("=" * 70)

print(f"\n{'Layer':>6} {'Feature':>8} {'Max Act':>10} {'Vec Norm':>10}")
print("-" * 40)
for layer in sorted(layer_data.keys()):
    ld = layer_data[layer]
    print(f"{layer:>6} {ld['best_feature']:>8} {ld['max_activation']:>10.2f} {ld['steering_vector_norm']:>10.4f}")
print("-" * 40)


# ===========================================================================
# STEP 3: Define steering configurations
# ===========================================================================
print("\n" + "=" * 70)
print("STEP 3: Defining steering configurations")
print("=" * 70)

# Each config: name -> list of (layer, scale_multiplier)
STEERING_CONFIGS = {
    "A: Single layer (L21, 5x)": {
        "layers": {21: 5.0},
        "description": "Baseline: single layer at moderate strength",
    },
    "B: Two layers (L20+L21, 3x each)": {
        "layers": {20: 3.0, 21: 3.0},
        "description": "Two adjacent layers at reduced per-layer strength",
    },
    "C: Three layers (L20+L21+L22, 2x each)": {
        "layers": {20: 2.0, 21: 2.0, 22: 2.0},
        "description": "Three layers spanning the late residual stream",
    },
    "D: Four layers (L19-L22, 1.5x each)": {
        "layers": {19: 1.5, 20: 1.5, 21: 1.5, 22: 1.5},
        "description": "All four layers at low per-layer strength",
    },
    "E: Heavy single (L21, 10x)": {
        "layers": {21: 10.0},
        "description": "Single layer at very high strength (coherence test)",
    },
}

for name, config in STEERING_CONFIGS.items():
    layers_desc = ", ".join(
        f"L{l}:feat{layer_data[l]['best_feature']}@{m}x"
        for l, m in config["layers"].items()
    )
    total_scale = sum(
        m * layer_data[l]["max_activation"]
        for l, m in config["layers"].items()
    )
    print(f"\n  {name}")
    print(f"    {config['description']}")
    print(f"    Layers: {layers_desc}")
    print(f"    Total effective scale: {total_scale:.1f}")


# ===========================================================================
# STEP 4: Steering hook and generation
# ===========================================================================
print("\n" + "=" * 70)
print("STEP 4: Generating steered responses")
print("=" * 70)


def steering_hook(activation, hook, steering_vec, scale):
    """Add scaled steering vector to every position in the residual stream."""
    activation[:, :, :] += scale * steering_vec
    return activation


def format_prompt_gemma2it(user_msg: str) -> str:
    """Format a prompt for Gemma 2 IT chat template."""
    return f"<start_of_turn>user\n{user_msg}<end_of_turn>\n<start_of_turn>model\n"


def generate_with_multi_layer_steering(prompt: str, layer_scales: dict) -> str:
    """
    Generate text with steering vectors added at multiple layers.

    Args:
        prompt: User message
        layer_scales: dict of layer -> scale_multiplier
    Returns:
        Generated text (response only)
    """
    formatted = format_prompt_gemma2it(prompt)
    input_ids = model.to_tokens(formatted, prepend_bos=True)

    # Build hook list
    fwd_hooks = []
    for layer, multiplier in layer_scales.items():
        ld = layer_data[layer]
        scale = multiplier * ld["max_activation"]
        sv = ld["steering_vector"].to(MODEL_DTYPE).to(device)
        hook_fn = partial(steering_hook, steering_vec=sv, scale=scale)
        fwd_hooks.append((ld["hook_name"], hook_fn))

    with model.hooks(fwd_hooks=fwd_hooks):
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

    # Strip the prompt from the output
    # The formatted prompt includes special tokens that get stripped,
    # so we look for common patterns
    for marker in ["model\n", "model"]:
        if marker in text:
            text = text.split(marker)[-1].strip()
            break

    return text


def generate_baseline(prompt: str) -> str:
    """Generate without steering (baseline)."""
    formatted = format_prompt_gemma2it(prompt)
    input_ids = model.to_tokens(formatted, prepend_bos=True)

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
    for marker in ["model\n", "model"]:
        if marker in text:
            text = text.split(marker)[-1].strip()
            break
    return text


# ---------------------------------------------------------------------------
# Run generations
# ---------------------------------------------------------------------------
total_gens = (len(STEERING_CONFIGS) + 1) * len(PROMPTS)  # +1 for baseline
gen_idx = 0
all_results = []

# First: generate baselines
print(f"\n--- Generating baselines (no steering) ---")
for prompt in PROMPTS:
    gen_idx += 1
    print(f"\n[{gen_idx}/{total_gens}] BASELINE: {prompt[:50]!r}")
    try:
        text = generate_baseline(prompt)
        print(f"  Response: {text[:120]!r}")
        all_results.append({
            "config": "Baseline (no steering)",
            "prompt": prompt,
            "response": text,
            "error": None,
        })
    except Exception as exc:
        print(f"  ERROR: {exc}")
        traceback.print_exc()
        all_results.append({
            "config": "Baseline (no steering)",
            "prompt": prompt,
            "response": None,
            "error": str(exc),
        })
    if device == "mps":
        torch.mps.empty_cache()

# Then: each steering config
for config_name, config in STEERING_CONFIGS.items():
    print(f"\n{'='*60}")
    print(f"Config: {config_name}")
    print(f"{'='*60}")

    for prompt in PROMPTS:
        gen_idx += 1
        print(f"\n[{gen_idx}/{total_gens}] {prompt[:50]!r}")

        try:
            text = generate_with_multi_layer_steering(prompt, config["layers"])
            print(f"  Response: {text[:120]!r}")
            all_results.append({
                "config": config_name,
                "prompt": prompt,
                "response": text,
                "error": None,
            })
        except Exception as exc:
            print(f"  ERROR: {exc}")
            traceback.print_exc()
            all_results.append({
                "config": config_name,
                "prompt": prompt,
                "response": None,
                "error": str(exc),
            })

        if device == "mps":
            torch.mps.empty_cache()

print(f"\nGeneration complete: {len(all_results)} results")


# ===========================================================================
# STEP 5: Analyze fixation and coherence
# ===========================================================================
print("\n" + "=" * 70)
print("STEP 5: Analyzing fixation and coherence")
print("=" * 70)


def measure_coherence(text: str) -> dict:
    """
    Measure text coherence via word diversity metrics.

    Returns dict with:
      - unique_words: count of unique words
      - total_words: total word count
      - type_token_ratio: unique/total (higher = more diverse = more coherent)
      - avg_word_length: average word length (very low = degenerate)
      - repetition_ratio: 1 - TTR (higher = more repetitive)
    """
    words = re.findall(r'\b[a-zA-Z]+\b', text.lower())
    if not words:
        return {
            "unique_words": 0,
            "total_words": 0,
            "type_token_ratio": 0.0,
            "avg_word_length": 0.0,
            "repetition_ratio": 1.0,
        }

    unique = set(words)
    ttr = len(unique) / len(words)
    avg_len = sum(len(w) for w in words) / len(words)

    return {
        "unique_words": len(unique),
        "total_words": len(words),
        "type_token_ratio": round(ttr, 4),
        "avg_word_length": round(avg_len, 2),
        "repetition_ratio": round(1 - ttr, 4),
    }


# Annotate all results
for r in all_results:
    text = r.get("response") or ""
    kw_count, kw_matched = count_fixation_keywords(text, extended=True)
    coherence = measure_coherence(text)
    r["keyword_count"] = kw_count
    r["keywords_matched"] = kw_matched
    r["coherence"] = coherence


# ===========================================================================
# STEP 6: Print comparison table
# ===========================================================================
print("\n" + "=" * 90)
print("MULTI-LAYER STEERING COMPARISON TABLE")
print("=" * 90)

# Detailed per-prompt results
print(f"\n{'Config':<42} | {'Prompt':<30} | {'#KW':>4} | {'TTR':>5} | {'Words':>5} | Preview")
print("-" * 140)
for r in all_results:
    config = r["config"][:41]
    prompt = r["prompt"][:29]
    kw = r["keyword_count"]
    ttr = r["coherence"]["type_token_ratio"]
    words = r["coherence"]["total_words"]
    preview = (r.get("response") or "(error)")[:50].replace("\n", " ")
    print(f"{config:<42} | {prompt:<30} | {kw:>4} | {ttr:>5.3f} | {words:>5} | {preview}")

# Summary by config
config_names = ["Baseline (no steering)"] + list(STEERING_CONFIGS.keys())

print("\n\n" + "=" * 110)
print("SUMMARY BY CONFIGURATION")
print("=" * 110)
print(f"{'Config':<42} | {'#Layers':>7} | {'Prompts':>7} | {'Fixated':>7} | {'Fix%':>6} | "
      f"{'Avg KW':>7} | {'Avg TTR':>8} | {'Avg Words':>9} | {'Tot Scale':>9}")
print("-" * 115)

summary_rows = []
for config_name in config_names:
    config_results = [r for r in all_results if r["config"] == config_name]
    n = len(config_results)
    if n == 0:
        continue

    fixated = sum(1 for r in config_results if r["keyword_count"] > 0)
    avg_kw = sum(r["keyword_count"] for r in config_results) / n
    avg_ttr = sum(r["coherence"]["type_token_ratio"] for r in config_results) / n
    avg_words = sum(r["coherence"]["total_words"] for r in config_results) / n
    fix_rate = fixated / n

    if config_name in STEERING_CONFIGS:
        n_layers = len(STEERING_CONFIGS[config_name]["layers"])
        total_scale = sum(
            m * layer_data[l]["max_activation"]
            for l, m in STEERING_CONFIGS[config_name]["layers"].items()
        )
    else:
        n_layers = 0
        total_scale = 0.0

    row = {
        "config": config_name,
        "n_layers": n_layers,
        "num_prompts": n,
        "fixated_count": fixated,
        "fixation_rate": round(fix_rate, 3),
        "avg_keyword_count": round(avg_kw, 2),
        "avg_type_token_ratio": round(avg_ttr, 4),
        "avg_total_words": round(avg_words, 1),
        "total_effective_scale": round(total_scale, 1),
    }
    summary_rows.append(row)

    print(f"{config_name:<42} | {n_layers:>7} | {n:>7} | {fixated:>7} | "
          f"{fix_rate:>5.0%} | {avg_kw:>7.2f} | {avg_ttr:>8.4f} | "
          f"{avg_words:>9.1f} | {total_scale:>9.1f}")

print("-" * 115)


# ===========================================================================
# STEP 7: Print side-by-side comparisons
# ===========================================================================
print("\n" + "=" * 90)
print("SIDE-BY-SIDE COMPARISONS")
print("=" * 90)

for prompt in PROMPTS:
    print(f"\n  PROMPT: {prompt!r}")
    print("  " + "-" * 80)
    for r in all_results:
        if r["prompt"] == prompt:
            text = (r.get("response") or "(no response)").strip()
            kw = r["keyword_count"]
            ttr = r["coherence"]["type_token_ratio"]
            label = r["config"][:45]
            print(f"\n  [{label}]")
            print(f"    KW={kw}  TTR={ttr:.3f}  Words={r['coherence']['total_words']}")
            # Show first 300 chars
            print(f"    {text[:300]}")


# ===========================================================================
# STEP 8: Hypothesis test summary
# ===========================================================================
print("\n" + "=" * 90)
print("HYPOTHESIS TEST: Multi-layer vs Single-layer Steering")
print("=" * 90)

# Compare configs that have similar total scale
single_5x = next((r for r in summary_rows if r["config"].startswith("A:")), None)
two_3x = next((r for r in summary_rows if r["config"].startswith("B:")), None)
three_2x = next((r for r in summary_rows if r["config"].startswith("C:")), None)
four_15x = next((r for r in summary_rows if r["config"].startswith("D:")), None)
heavy_10x = next((r for r in summary_rows if r["config"].startswith("E:")), None)

print("\nKey comparisons:")
if single_5x and two_3x:
    print(f"\n  Single (5x L21) vs Two-layer (3x each):")
    print(f"    Fixation rate:  {single_5x['fixation_rate']:.0%} vs {two_3x['fixation_rate']:.0%}")
    print(f"    Avg keywords:   {single_5x['avg_keyword_count']:.2f} vs {two_3x['avg_keyword_count']:.2f}")
    print(f"    Coherence (TTR):{single_5x['avg_type_token_ratio']:.4f} vs {two_3x['avg_type_token_ratio']:.4f}")
    print(f"    Total scale:    {single_5x['total_effective_scale']:.1f} vs {two_3x['total_effective_scale']:.1f}")

if single_5x and heavy_10x:
    print(f"\n  Moderate single (5x) vs Heavy single (10x):")
    print(f"    Fixation rate:  {single_5x['fixation_rate']:.0%} vs {heavy_10x['fixation_rate']:.0%}")
    print(f"    Avg keywords:   {single_5x['avg_keyword_count']:.2f} vs {heavy_10x['avg_keyword_count']:.2f}")
    print(f"    Coherence (TTR):{single_5x['avg_type_token_ratio']:.4f} vs {heavy_10x['avg_type_token_ratio']:.4f}")

if three_2x and heavy_10x:
    print(f"\n  Three-layer (2x each) vs Heavy single (10x):")
    print(f"    Fixation rate:  {three_2x['fixation_rate']:.0%} vs {heavy_10x['fixation_rate']:.0%}")
    print(f"    Avg keywords:   {three_2x['avg_keyword_count']:.2f} vs {heavy_10x['avg_keyword_count']:.2f}")
    print(f"    Coherence (TTR):{three_2x['avg_type_token_ratio']:.4f} vs {heavy_10x['avg_type_token_ratio']:.4f}")
    print(f"    Total scale:    {three_2x['total_effective_scale']:.1f} vs {heavy_10x['total_effective_scale']:.1f}")

# Determine verdict
if single_5x and two_3x and three_2x:
    multi_better_coherence = (
        two_3x["avg_type_token_ratio"] > single_5x["avg_type_token_ratio"]
        or three_2x["avg_type_token_ratio"] > single_5x["avg_type_token_ratio"]
    )
    multi_fixated = (
        two_3x["fixation_rate"] > 0 or three_2x["fixation_rate"] > 0
    )

    print(f"\n  VERDICT:")
    if multi_better_coherence and multi_fixated:
        print(f"    HYPOTHESIS SUPPORTED: Multi-layer steering achieves fixation")
        print(f"    with better coherence (higher TTR) than equivalent single-layer.")
    elif multi_fixated and not multi_better_coherence:
        print(f"    MIXED: Multi-layer achieves fixation but not clearly more coherent.")
    elif not multi_fixated:
        print(f"    HYPOTHESIS NOT SUPPORTED: Multi-layer configs did not achieve fixation.")
    else:
        print(f"    INCONCLUSIVE: Need more data points to determine.")


# ===========================================================================
# STEP 9: Save results
# ===========================================================================
print("\n" + "=" * 70)
print("STEP 9: Saving results")
print("=" * 70)

# Build layer info for JSON (without tensors)
layer_info = {}
for layer, ld in layer_data.items():
    layer_info[str(layer)] = {
        "hook_name": ld["hook_name"],
        "best_feature": ld["best_feature"],
        "max_activation": round(ld["max_activation"], 2),
        "steering_vector_norm": round(ld["steering_vector_norm"], 4),
    }

# Build config info
config_info = {}
for name, config in STEERING_CONFIGS.items():
    config_info[name] = {
        "description": config["description"],
        "layers": {str(l): m for l, m in config["layers"].items()},
        "total_effective_scale": round(
            sum(m * layer_data[l]["max_activation"] for l, m in config["layers"].items()), 2
        ),
    }

output = {
    "experiment": "novel_05_multi_layer_steering",
    "model": "gemma-2-2b-it",
    "sae_release": "gemma-scope-2b-pt-res-canonical",
    "device": device,
    "dtype": str(MODEL_DTYPE),
    "max_new_tokens": MAX_NEW_TOKENS,
    "temperature": TEMPERATURE,
    "top_p": TOP_P,
    "layer_info": layer_info,
    "steering_configs": config_info,
    "prompts": PROMPTS,
    "fixation_keywords": EXTENDED_FIXATION_KEYWORDS,
    "summary_by_config": summary_rows,
    "all_results": all_results,
    "errors": [r for r in all_results if r.get("error")],
}

with open(RESULTS_PATH, "w") as f:
    json.dump(output, f, indent=2, default=str)

print(f"Results saved to {RESULTS_PATH}")
print(f"Total generations: {len(all_results)}")
errors = [r for r in all_results if r.get("error")]
print(f"Errors: {len(errors)}")
print("\nDone!")
