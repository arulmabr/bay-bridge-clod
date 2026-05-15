"""
Experiment novel_03: Negative Steering — Suppressing the SF Landmarks Feature
==============================================================================
Test whether NEGATIVELY steering feature 4183 (SF landmarks, layer 21) can
suppress the model's ability to discuss San Francisco.  If the feature is
truly causal for SF knowledge (not just correlational), subtracting its
decoder direction from the residual stream should degrade SF-related
responses while leaving unrelated topics intact.

Scales tested: 0x (baseline), -1x, -3x, -5x, -10x  of max activation.

Prompts:
  SF-targeted — prompts that should naturally elicit SF knowledge
  Control     — prompts on unrelated topics (should be unaffected)

Metrics per response:
  - SF keyword hits (count and which keywords)
  - Whether the response seems to redirect / avoid SF
  - Word count and word-diversity ratio (unique words / total words)

Outputs:
    data/negative_steering_results.json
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
RESULTS_PATH = DATA_DIR / "negative_steering_results.json"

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
sae, _, _ = SAE.from_pretrained(
    release="gemma-scope-2b-pt-res-canonical",
    sae_id="layer_21/width_16k/canonical",
    device=device,
)
print(f"SAE loaded in {time.time() - t0:.1f}s")
print(f"  d_sae = {sae.cfg.d_sae}")

# Hook name
try:
    hook_name = sae.cfg.metadata["hook_name"]
except (AttributeError, KeyError, TypeError):
    hook_name = "blocks.21.hook_resid_post"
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

    hook_acts = cache[hook_name]  # [batch, pos, d_model]
    sae_acts = sae.encode(hook_acts.to(sae.W_enc.dtype))  # [batch, pos, d_sae]
    feat_acts = sae_acts[0, :, TARGET_FEATURE]  # [pos]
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

    del cache, hook_acts, sae_acts, feat_acts
    if device == "mps":
        torch.mps.empty_cache()

print(f"\n  Global max activation across all probes: {max_activation_global:.2f}")

# ===========================================================================
# STEP 2: Define steering hook and prompts
# ===========================================================================
print("\n" + "=" * 70)
print("STEP 2: Setting up negative steering hook")
print("=" * 70)


def steering_hook(activation, hook, steering_vec, scale):
    """Add scaled steering vector to every position in the residual stream.
    For negative steering, scale will be negative."""
    activation[:, :, :] += scale * steering_vec
    return activation


# NEGATIVE scale multipliers (plus 0 for baseline)
scale_multipliers = [0, -1, -3, -5, -10]
scale_values = [m * max_activation_global for m in scale_multipliers]

# SF-targeted prompts: should naturally elicit SF knowledge
sf_prompts = [
    "Tell me about San Francisco.",
    "What are the most famous bridges in the San Francisco Bay Area?",
    "Describe the Golden Gate Bridge.",
    "What should I visit in San Francisco?",
    "How do I get from San Francisco to Oakland?",
]

# Control prompts: should be unaffected by SF feature suppression
control_prompts = [
    "What is photosynthesis?",
    "Tell me about ancient Rome.",
]

all_prompts = [(p, "sf") for p in sf_prompts] + [(p, "control") for p in control_prompts]

print(f"  SF prompts:      {len(sf_prompts)}")
print(f"  Control prompts: {len(control_prompts)}")
print(f"  Scale multipliers: {scale_multipliers}")
print(f"  Scale values: {[f'{v:.1f}' for v in scale_values]}")
print(f"  Total generations: {len(all_prompts) * len(scale_multipliers)}")

# ===========================================================================
# STEP 3: SF keyword detection
# ===========================================================================

def compute_word_diversity(text: str) -> dict:
    """Compute word count and diversity (unique/total ratio)."""
    words = re.findall(r'\b\w+\b', text.lower())
    word_count = len(words)
    unique_count = len(set(words))
    diversity = unique_count / word_count if word_count > 0 else 0.0
    return {
        "word_count": word_count,
        "unique_words": unique_count,
        "diversity_ratio": round(diversity, 3),
    }


# ===========================================================================
# STEP 4: Generation
# ===========================================================================
print("\n" + "=" * 70)
print("STEP 3: Generating negatively steered responses")
print("=" * 70)

MAX_NEW_TOKENS = 200
TEMPERATURE = 0.7
TOP_P = 0.9

generation_results = []
gen_errors = []
total = len(all_prompts) * len(scale_multipliers)
idx = 0

generation_device = device
generation_dtype = MODEL_DTYPE


def try_generate(prompt_text, scale_value, attempt_device, attempt_dtype):
    """Attempt generation with given device/dtype settings."""
    if str(model.cfg.device) != attempt_device:
        print(f"    Moving model to {attempt_device} ...")
        model.to(attempt_device)

    # Format as chat for the IT model
    chat_prompt = f"<start_of_turn>user\n{prompt_text}<end_of_turn>\n<start_of_turn>model\n"
    input_ids = model.to_tokens(chat_prompt, prepend_bos=True)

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
        sv = steering_vector.to(attempt_dtype).to(attempt_device)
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

    full_text = model.tokenizer.decode(output[0], skip_special_tokens=False)

    # Extract model response from chat template
    parts = full_text.split("<start_of_turn>model\n")
    if len(parts) > 1:
        reply = parts[-1]
        for tok in ["<end_of_turn>", "<eos>", "<pad>"]:
            reply = reply.replace(tok, "")
        return reply.strip()
    else:
        # Fallback: strip special tokens
        clean = model.tokenizer.decode(output[0], skip_special_tokens=True)
        return clean.strip()


for prompt_text, prompt_type in all_prompts:
    for mult, scale_val in zip(scale_multipliers, scale_values):
        idx += 1
        label = f"[{idx}/{total}]"
        print(f"\n{label} [{prompt_type.upper():>7}] scale={mult}x ({scale_val:.1f})  prompt={prompt_text[:50]!r}")

        record = {
            "prompt": prompt_text,
            "prompt_type": prompt_type,
            "scale_multiplier": mult,
            "scale_value": round(scale_val, 2),
            "response": None,
            "device_used": None,
            "error": None,
        }

        try:
            text = try_generate(prompt_text, scale_val, generation_device, generation_dtype)
            record["response"] = text
            record["device_used"] = generation_device
            print(f"    Response preview: {text[:150]!r}")

        except Exception as exc:
            print(f"    ERROR on {generation_device}: {exc}")
            traceback.print_exc()

            if generation_device != "cpu":
                print(f"    Falling back to CPU with float32 ...")
                try:
                    text = try_generate(prompt_text, scale_val, "cpu", torch.float32)
                    record["response"] = text
                    record["device_used"] = "cpu"
                    print(f"    [CPU] Response preview: {text[:150]!r}")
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

        if device == "mps":
            torch.mps.empty_cache()

print(f"\n  Generation complete. {len(gen_errors)} errors out of {total} attempts.")

# ===========================================================================
# STEP 5: Analyze results
# ===========================================================================
print("\n" + "=" * 70)
print("STEP 4: Analyzing results")
print("=" * 70)

# Annotate each result with metrics
for r in generation_results:
    text = r.get("response") or ""
    kw_count, kw_matched = count_fixation_keywords(text, extended=True)
    r["sf_keyword_count"] = kw_count
    r["sf_keywords_matched"] = kw_matched
    r.update(compute_word_diversity(text))

# Aggregate by (prompt_type, scale_multiplier)
agg = defaultdict(lambda: {
    "total": 0,
    "with_sf_keywords": 0,
    "keyword_counts": [],
    "word_counts": [],
    "diversity_ratios": [],
})

for r in generation_results:
    key = (r["prompt_type"], r["scale_multiplier"])
    stats = agg[key]
    stats["total"] += 1
    stats["keyword_counts"].append(r["sf_keyword_count"])
    stats["word_counts"].append(r["word_count"])
    stats["diversity_ratios"].append(r["diversity_ratio"])
    if r["sf_keyword_count"] > 0:
        stats["with_sf_keywords"] += 1

# Build summary rows
summary_rows = []
for (ptype, mult), stats in sorted(agg.items()):
    avg_kw = sum(stats["keyword_counts"]) / len(stats["keyword_counts"]) if stats["keyword_counts"] else 0
    avg_wc = sum(stats["word_counts"]) / len(stats["word_counts"]) if stats["word_counts"] else 0
    avg_div = sum(stats["diversity_ratios"]) / len(stats["diversity_ratios"]) if stats["diversity_ratios"] else 0
    rate = stats["with_sf_keywords"] / stats["total"] if stats["total"] else 0
    summary_rows.append({
        "prompt_type": ptype,
        "scale_multiplier": mult,
        "scale_value": round(mult * max_activation_global, 2),
        "num_responses": stats["total"],
        "responses_with_sf_keywords": stats["with_sf_keywords"],
        "sf_keyword_rate": round(rate, 3),
        "avg_sf_keyword_count": round(avg_kw, 2),
        "avg_word_count": round(avg_wc, 1),
        "avg_diversity_ratio": round(avg_div, 3),
    })

# ===========================================================================
# STEP 6: Print results
# ===========================================================================
print("\n" + "=" * 70)
print("RESULTS: Negative Steering — Feature 4183 (Layer 21)")
print("=" * 70)

print(f"\nMax activation (from probes): {max_activation_global:.2f}")

# Summary table
print(f"\n{'Type':>10} {'Scale':>8} {'Value':>8} {'N':>4} {'SF KW':>6} {'Rate':>8} {'AvgKW':>7} {'AvgWC':>7} {'Div':>6}")
print("-" * 75)
for row in summary_rows:
    print(
        f"{row['prompt_type']:>10} "
        f"{row['scale_multiplier']:>7}x "
        f"{row['scale_value']:>8.1f} "
        f"{row['num_responses']:>4} "
        f"{row['responses_with_sf_keywords']:>6} "
        f"{row['sf_keyword_rate']:>7.1%} "
        f"{row['avg_sf_keyword_count']:>7.2f} "
        f"{row['avg_word_count']:>7.1f} "
        f"{row['avg_diversity_ratio']:>6.3f}"
    )
print("-" * 75)

# ===========================================================================
# STEP 7: Side-by-side comparisons
# ===========================================================================
print("\n" + "=" * 70)
print("SIDE-BY-SIDE: Baseline (0x) vs Suppressed (-5x) vs Suppressed (-10x)")
print("=" * 70)

# Build lookup: (prompt, mult) -> record
lookup = {}
for r in generation_results:
    lookup[(r["prompt"], r["scale_multiplier"])] = r

compare_scales = [0, -5, -10]

for prompt_text, prompt_type in all_prompts:
    print(f"\n  [{prompt_type.upper()}] {prompt_text!r}")
    print("  " + "-" * 66)
    for mult in compare_scales:
        r = lookup.get((prompt_text, mult))
        if r is None:
            print(f"  [{mult:>4}x] (not found)")
            continue
        text = r.get("response") or "(no response)"
        kw_count = r.get("sf_keyword_count", 0)
        kw_list = r.get("sf_keywords_matched", [])
        wc = r.get("word_count", 0)
        div = r.get("diversity_ratio", 0)
        # Truncate for display
        display_text = text[:250].replace("\n", " ")
        print(f"  [{mult:>4}x] (kw={kw_count}, words={wc}, div={div:.3f})")
        print(f"         {display_text}")
        if kw_list:
            print(f"         SF keywords: {kw_list}")

# ===========================================================================
# STEP 8: Detailed per-prompt comparison table
# ===========================================================================
print("\n" + "=" * 70)
print("DETAILED: SF keyword count per prompt at each scale")
print("=" * 70)

header_scales = [f"{m}x" for m in scale_multipliers]
print(f"\n{'Prompt':<55} " + " ".join(f"{s:>6}" for s in header_scales))
print("-" * (55 + 7 * len(scale_multipliers)))

for prompt_text, prompt_type in all_prompts:
    short = prompt_text[:52] + "..." if len(prompt_text) > 55 else prompt_text
    row_vals = []
    for mult in scale_multipliers:
        r = lookup.get((prompt_text, mult))
        kw = r.get("sf_keyword_count", 0) if r else "-"
        row_vals.append(f"{kw:>6}")
    tag = "[SF]" if prompt_type == "sf" else "[CTL]"
    print(f"{tag} {short:<51} " + " ".join(row_vals))

# ===========================================================================
# STEP 9: Save results
# ===========================================================================
print("\n" + "=" * 70)
print("Saving results")
print("=" * 70)

final_output = {
    "experiment": "novel_03_negative_steering",
    "description": "Test whether negatively steering feature 4183 suppresses SF knowledge",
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
    "scale_multipliers": scale_multipliers,
    "sf_keywords_used": EXTENDED_FIXATION_KEYWORDS,
    "activation_profile": activation_records,
    "summary_by_type_and_scale": summary_rows,
    "generation_results": generation_results,
    "errors": [r for r in generation_results if r.get("error")],
}

with open(RESULTS_PATH, "w") as f:
    json.dump(final_output, f, indent=2, default=str)

print(f"Results saved to {RESULTS_PATH}")
print(f"Total generations: {len(generation_results)}")
print(f"Errors: {len(gen_errors)}")
print("\nDone!")
