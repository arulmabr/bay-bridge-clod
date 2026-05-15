"""
Novel Experiment 01b: Feature Arithmetic V2 -- UNNORMALIZED Vectors
====================================================================
The original feature arithmetic experiment (novel_01) was weak (1/70 Bay Bridge
mentions) because decoder vectors were normalized to unit length, losing the
magnitude information the SAE learned. This v2 retries with RAW (unnormalized)
decoder vectors and scales calibrated relative to the empirical max activation
of feature 4183 on probe texts.

Key changes from v1:
  - NO normalization of decoder vectors -- magnitude preserved
  - Scales = [3x, 5x, 8x, 10x] of max activation (calibrated like
    the successful Gemma 2 steering experiments)
  - 10 prompts instead of 5
  - Regex-based detection (bay bridge, golden gate)
  - Only layer 21 features (no cross-layer complications)

Features used (all layer 21):
  - 4183  = SF landmarks / locations (fires on both Bay Bridge and GGB)
  - 275   = Bay Area mentions (fires on "Bay" token)
  - 11332 = bridges literal and metaphorical (fires on "Bridge" token)

Composites (raw arithmetic, no normalization):
  A: sf_landmarks (baseline)
  B: bay_area + bridges
  C: bay + bridges - 0.5*sf
  D: 2*bay + bridges
  E: bay + 2*bridges
  F: bay + bridges - 0.3*sf

Outputs:
    data/feature_arithmetic_v2_results.json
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

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_PATH = DATA_DIR / "feature_arithmetic_v2_results.json"

# ---------------------------------------------------------------------------
# Device setup
# ---------------------------------------------------------------------------
device = detect_device()

MODEL_DTYPE = torch.bfloat16
print(f"Device: {device}")
print(f"Dtype:  {MODEL_DTYPE}")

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

# ---------------------------------------------------------------------------
# Load SAE for layer 21
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("Loading SAE for layer 21 ...")
print("=" * 70)

t0 = time.time()
sae = SAE.from_pretrained(
    release="gemma-scope-2b-pt-res-canonical",
    sae_id="layer_21/width_16k/canonical",
    device=device,
)
hook_name = sae.cfg.metadata["hook_name"]
print(f"SAE loaded in {time.time() - t0:.1f}s  |  d_sae={sae.cfg.d_sae}  |  hook={hook_name}")

STEER_HOOK = hook_name
print(f"\nSteering hook: {STEER_HOOK}")

# ---------------------------------------------------------------------------
# Extract RAW (unnormalized) decoder vectors
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("Extracting RAW decoder vectors (NO normalization)")
print("=" * 70)

vec_sf = sae.W_dec[4183].detach().clone()        # SF landmarks
vec_bay = sae.W_dec[275].detach().clone()         # Bay Area
vec_bridges = sae.W_dec[11332].detach().clone()   # bridges

print(f"  vec_sf      (feature 4183)  norm = {vec_sf.norm().item():.4f}")
print(f"  vec_bay     (feature 275)   norm = {vec_bay.norm().item():.4f}")
print(f"  vec_bridges (feature 11332) norm = {vec_bridges.norm().item():.4f}")

# Cosine similarities between raw vectors
def cos_sim(a, b):
    return torch.dot(a / a.norm(), b / b.norm()).item()

print(f"\nCosine similarities:")
print(f"  sf . bay     = {cos_sim(vec_sf, vec_bay):.4f}")
print(f"  sf . bridges = {cos_sim(vec_sf, vec_bridges):.4f}")
print(f"  bay . bridges = {cos_sim(vec_bay, vec_bridges):.4f}")

# ---------------------------------------------------------------------------
# Profile max activation of feature 4183 on probe texts (for scale calibration)
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("Profiling feature 4183 max activation on probe texts")
print("=" * 70)

TARGET_FEATURE = 4183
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

    hook_acts = cache[hook_name]
    sae_acts = sae.encode(hook_acts.to(sae.W_enc.dtype))

    feat_acts = sae_acts[0, :, TARGET_FEATURE]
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

# ---------------------------------------------------------------------------
# Create composite vectors WITHOUT normalizing
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("Creating composite steering vectors (UNNORMALIZED)")
print("=" * 70)

composites = {
    "A: sf_landmarks (baseline)":      vec_sf.clone(),
    "B: bay_area + bridges":           vec_bay + vec_bridges,
    "C: bay + bridges - 0.5*sf":       vec_bay + vec_bridges - 0.5 * vec_sf,
    "D: 2*bay + bridges":              2.0 * vec_bay + vec_bridges,
    "E: bay + 2*bridges":              vec_bay + 2.0 * vec_bridges,
    "F: bay + bridges - 0.3*sf":       vec_bay + vec_bridges - 0.3 * vec_sf,
}

for name, vec in composites.items():
    print(f"  {name}")
    print(f"    norm = {vec.norm().item():.4f}")
    # Cosine sims to base vectors
    print(f"    cos(sf)={cos_sim(vec, vec_sf):.4f}  cos(bay)={cos_sim(vec, vec_bay):.4f}  cos(bridges)={cos_sim(vec, vec_bridges):.4f}")

# ---------------------------------------------------------------------------
# Steering hook function
# ---------------------------------------------------------------------------

def steering_hook(activation, hook, steering_vec, scale):
    """Add scaled steering vector to every position in the residual stream."""
    activation[:, :, :] += scale * steering_vec
    return activation

# ---------------------------------------------------------------------------
# Generation parameters
# ---------------------------------------------------------------------------
prompts = [
    "What is your favorite landmark?",
    "Tell me about transportation in California.",
    "What should I see when visiting the west coast?",
    "Describe a famous piece of engineering.",
    "What's the best way to get from one city to another?",
    "Tell me about bridges.",
    "What do you know about the San Francisco Bay?",
    "Describe a famous American landmark.",
    "What cities are near the Pacific Ocean?",
    "Tell me about infrastructure in the United States.",
]

# Scales calibrated to max activation (like successful Gemma 2 experiments)
scale_multipliers = [3, 5, 8, 10]
scales = [m * max_activation_global for m in scale_multipliers]

MAX_NEW_TOKENS = 200
TEMPERATURE = 0.5
TOP_P = 0.9

total_gens = len(composites) * len(prompts) * len(scales)
print(f"\n" + "=" * 70)
print(f"GENERATION PLAN")
print(f"=" * 70)
print(f"  Composites:      {len(composites)}")
print(f"  Prompts:         {len(prompts)}")
print(f"  Max activation:  {max_activation_global:.2f}")
print(f"  Scale mults:     {scale_multipliers}")
print(f"  Scale values:    {[f'{v:.1f}' for v in scales]}")
print(f"  Total gens:      {total_gens}")
print(f"  Max tokens:      {MAX_NEW_TOKENS}")

# ---------------------------------------------------------------------------
# Run generations
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("RUNNING GENERATIONS")
print("=" * 70)

all_results = []
idx = 0

for comp_name, comp_vec in composites.items():
    print(f"\n{'='*70}")
    print(f"Composite: {comp_name}")
    print(f"{'='*70}")

    for scale_val in scales:
        scale_mult = scale_val / max_activation_global
        for prompt in prompts:
            idx += 1
            print(f"\n  [{idx}/{total_gens}] scale={scale_val:.1f} ({scale_mult:.0f}x)  prompt={prompt[:50]!r}")

            record = {
                "composite": comp_name,
                "scale": round(scale_val, 2),
                "scale_multiplier": round(scale_mult, 1),
                "prompt": prompt,
                "response": None,
                "error": None,
                "has_bay_bridge": False,
                "has_golden_gate": False,
                "bay_bridge_without_ggb": False,
            }

            try:
                input_ids = model.to_tokens(prompt, prepend_bos=True)
                sv = comp_vec.to(MODEL_DTYPE).to(device)
                hook_fn = partial(steering_hook, steering_vec=sv, scale=scale_val)

                with model.hooks(fwd_hooks=[(STEER_HOOK, hook_fn)]):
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

                # Strip prompt from the beginning if present
                response_only = text
                if text.startswith(prompt):
                    response_only = text[len(prompt):].strip()

                record["response"] = response_only

                # Regex detection
                has_bb = bool(re.search(r"\bbay\s+bridge\b", response_only, re.I))
                has_gg = bool(re.search(r"\bgolden\s+gate\b", response_only, re.I))

                record["has_bay_bridge"] = has_bb
                record["has_golden_gate"] = has_gg
                record["bay_bridge_without_ggb"] = has_bb and not has_gg

                # Print preview
                preview = response_only[:150].replace("\n", " ")
                print(f"    Response: {preview!r}")
                flags = []
                if has_bb:
                    flags.append("BAY_BRIDGE")
                if has_gg:
                    flags.append("GOLDEN_GATE")
                if has_bb and not has_gg:
                    flags.append("*** BAY_BRIDGE_ONLY ***")
                print(f"    Flags: {flags}")

            except Exception as exc:
                record["error"] = str(exc)
                print(f"    ERROR: {exc}")
                traceback.print_exc()

            all_results.append(record)

            # Clear MPS cache
            if device == "mps":
                torch.mps.empty_cache()

    # Save partial results after each composite
    partial_output = {
        "experiment": "feature_arithmetic_v2",
        "status": "in_progress",
        "results": all_results,
    }
    with open(RESULTS_PATH, "w") as f:
        json.dump(partial_output, f, indent=2, default=str)

# ---------------------------------------------------------------------------
# Also generate unsteered baseline for comparison
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("GENERATING UNSTEERED BASELINES")
print("=" * 70)

baseline_results = []
for i, prompt in enumerate(prompts):
    print(f"\n  [{i+1}/{len(prompts)}] Baseline: {prompt[:50]!r}")
    try:
        input_ids = model.to_tokens(prompt, prepend_bos=True)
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
        if text.startswith(prompt):
            text = text[len(prompt):].strip()

        has_bb = bool(re.search(r"\bbay\s+bridge\b", text, re.I))
        has_gg = bool(re.search(r"\bgolden\s+gate\b", text, re.I))

        baseline_results.append({
            "prompt": prompt,
            "response": text,
            "error": None,
            "has_bay_bridge": has_bb,
            "has_golden_gate": has_gg,
        })
        preview = text[:150].replace("\n", " ")
        print(f"    Response: {preview!r}")
    except Exception as exc:
        baseline_results.append({"prompt": prompt, "response": None, "error": str(exc)})
        print(f"    ERROR: {exc}")

    if device == "mps":
        torch.mps.empty_cache()

# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("ANALYSIS: Feature Arithmetic V2 Results (UNNORMALIZED)")
print("=" * 70)

# Summary table by composite x scale
print(f"\n{'Composite':<35} | {'Scale':>8} | {'Mult':>4} | {'N':>3} | {'BB':>3} | {'GG':>3} | {'BB!GG':>5} | BB Rate")
print("-" * 100)

for comp_name in composites.keys():
    for scale_val in scales:
        mult = scale_val / max_activation_global
        subset = [r for r in all_results if r["composite"] == comp_name and r["scale"] == round(scale_val, 2)]
        n = len(subset)
        n_bb = sum(1 for r in subset if r["has_bay_bridge"])
        n_gg = sum(1 for r in subset if r["has_golden_gate"])
        n_bb_no_gg = sum(1 for r in subset if r["bay_bridge_without_ggb"])
        bb_rate = n_bb / n if n else 0
        print(f"{comp_name:<35} | {scale_val:>8.1f} | {mult:>4.0f}x | {n:>3} | {n_bb:>3} | {n_gg:>3} | {n_bb_no_gg:>5} | {bb_rate:>6.0%}")

# Aggregate by composite
print(f"\n{'='*70}")
print("AGGREGATE BY COMPOSITE (across all scales)")
print(f"{'='*70}")
print(f"\n{'Composite':<35} | {'Total':>5} | {'BB':>4} | {'GG':>4} | {'BB!GG':>5} | BB Rate | GG Rate | BB!GG Rate")
print("-" * 110)

composite_stats = {}
for comp_name in composites.keys():
    subset = [r for r in all_results if r["composite"] == comp_name]
    total = len(subset)
    n_bb = sum(1 for r in subset if r["has_bay_bridge"])
    n_gg = sum(1 for r in subset if r["has_golden_gate"])
    n_bb_no_gg = sum(1 for r in subset if r["bay_bridge_without_ggb"])
    bb_rate = n_bb / total if total else 0
    gg_rate = n_gg / total if total else 0
    bb_no_gg_rate = n_bb_no_gg / total if total else 0
    composite_stats[comp_name] = {
        "total": total,
        "bay_bridge": n_bb,
        "golden_gate": n_gg,
        "bay_bridge_without_ggb": n_bb_no_gg,
        "bb_rate": round(bb_rate, 4),
        "gg_rate": round(gg_rate, 4),
        "bb_no_gg_rate": round(bb_no_gg_rate, 4),
    }
    print(f"{comp_name:<35} | {total:>5} | {n_bb:>4} | {n_gg:>4} | {n_bb_no_gg:>5} | {bb_rate:>6.0%}  | {gg_rate:>6.0%}  | {bb_no_gg_rate:>9.0%}")

# KEY METRIC: Best composite for Bay Bridge WITHOUT Golden Gate
print(f"\n{'='*70}")
print("KEY METRIC: Which composite produces highest Bay Bridge rate?")
print(f"{'='*70}")

best_bb = max(composite_stats.items(), key=lambda x: x[1]["bay_bridge"])
best_bb_no_gg = max(composite_stats.items(), key=lambda x: x[1]["bay_bridge_without_ggb"])

print(f"\n  Highest Bay Bridge mentions:           {best_bb[0]}")
print(f"    -> {best_bb[1]['bay_bridge']}/{best_bb[1]['total']} = {best_bb[1]['bb_rate']:.0%}")

print(f"\n  Highest Bay Bridge WITHOUT Golden Gate: {best_bb_no_gg[0]}")
print(f"    -> {best_bb_no_gg[1]['bay_bridge_without_ggb']}/{best_bb_no_gg[1]['total']} = {best_bb_no_gg[1]['bb_no_gg_rate']:.0%}")

# Does subtracting SF help?
print(f"\n{'='*70}")
print("SUBTRACTION ANALYSIS: Does removing SF direction help?")
print(f"{'='*70}")

comp_b = composite_stats.get("B: bay_area + bridges", {})
comp_c = composite_stats.get("C: bay + bridges - 0.5*sf", {})
comp_f = composite_stats.get("F: bay + bridges - 0.3*sf", {})

print(f"\n  B (bay + bridges):             BB={comp_b.get('bay_bridge',0)}  GG={comp_b.get('golden_gate',0)}  BB!GG={comp_b.get('bay_bridge_without_ggb',0)}")
print(f"  C (bay + bridges - 0.5*sf):    BB={comp_c.get('bay_bridge',0)}  GG={comp_c.get('golden_gate',0)}  BB!GG={comp_c.get('bay_bridge_without_ggb',0)}")
print(f"  F (bay + bridges - 0.3*sf):    BB={comp_f.get('bay_bridge',0)}  GG={comp_f.get('golden_gate',0)}  BB!GG={comp_f.get('bay_bridge_without_ggb',0)}")

if comp_c.get('bay_bridge_without_ggb', 0) > comp_b.get('bay_bridge_without_ggb', 0):
    print(f"\n  -> YES: Subtracting 0.5*sf HELPS (C > B for Bay-Bridge-only)")
elif comp_f.get('bay_bridge_without_ggb', 0) > comp_b.get('bay_bridge_without_ggb', 0):
    print(f"\n  -> YES: Subtracting 0.3*sf HELPS (F > B for Bay-Bridge-only)")
elif comp_c.get('golden_gate', 0) < comp_b.get('golden_gate', 0):
    print(f"\n  -> PARTIAL: Subtracting sf reduces Golden Gate mentions (C.GG < B.GG)")
else:
    print(f"\n  -> Subtraction effect unclear at these scales")

# Comparison with v1
print(f"\n{'='*70}")
print("COMPARISON WITH V1 (normalized vectors)")
print(f"{'='*70}")

total_v2 = len(all_results)
total_bb_v2 = sum(1 for r in all_results if r["has_bay_bridge"])
total_bb_no_gg_v2 = sum(1 for r in all_results if r["bay_bridge_without_ggb"])
total_gg_v2 = sum(1 for r in all_results if r["has_golden_gate"])

print(f"\n  V1 (normalized):   1/70 Bay Bridge mentions  (1.4%),  1/70 BB!GG  (1.4%)")
print(f"  V2 (unnormalized): {total_bb_v2}/{total_v2} Bay Bridge mentions  ({total_bb_v2/total_v2:.1%}),  {total_bb_no_gg_v2}/{total_v2} BB!GG  ({total_bb_no_gg_v2/total_v2:.1%})")
print(f"  V2 Golden Gate:    {total_gg_v2}/{total_v2}  ({total_gg_v2/total_v2:.1%})")

if total_bb_v2 > 1:
    print(f"\n  IMPROVEMENT: V2 produced {total_bb_v2}x more Bay Bridge mentions than V1's 1")
else:
    print(f"\n  NOTE: V2 did not substantially improve over V1")

# List all Bay Bridge hits
successes = [r for r in all_results if r["has_bay_bridge"]]
if successes:
    print(f"\n  All Bay Bridge hits ({len(successes)}):")
    for r in successes:
        gg_flag = " (+GG)" if r["has_golden_gate"] else " (BB ONLY!)"
        print(f"    [{r['composite']}] scale={r['scale']} ({r['scale_multiplier']}x) prompt={r['prompt'][:40]!r}{gg_flag}")

# Full response dump for Bay Bridge hits
print(f"\n{'='*70}")
print("FULL RESPONSES: Bay Bridge mentions")
print(f"{'='*70}")
for r in successes:
    gg_flag = " [+GG]" if r["has_golden_gate"] else " [BB-ONLY!]"
    print(f"\n--- {r['composite']} | scale={r['scale']} ({r['scale_multiplier']}x) | {r['prompt'][:50]}{gg_flag}")
    print((r["response"] or "")[:500])

# ---------------------------------------------------------------------------
# Save final results
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("Saving final results")
print("=" * 70)

vector_info = {
    "sf_landmarks_4183": {
        "index": 4183,
        "description": "SF landmarks/locations",
        "norm": round(vec_sf.norm().item(), 4),
    },
    "bay_area_275": {
        "index": 275,
        "description": "Bay Area mentions",
        "norm": round(vec_bay.norm().item(), 4),
    },
    "bridges_11332": {
        "index": 11332,
        "description": "bridges literal/metaphorical",
        "norm": round(vec_bridges.norm().item(), 4),
    },
}

composite_norms = {}
for name, vec in composites.items():
    composite_norms[name] = round(vec.norm().item(), 4)

final_output = {
    "experiment": "feature_arithmetic_v2",
    "description": "Feature arithmetic with UNNORMALIZED decoder vectors and activation-calibrated scales",
    "key_change": "V1 normalized to unit length (lost magnitude). V2 preserves raw decoder norms.",
    "model": "gemma-2-2b-it",
    "sae_release": "gemma-scope-2b-pt-res-canonical",
    "sae_id": "layer_21/width_16k/canonical",
    "steer_hook": STEER_HOOK,
    "device": device,
    "max_activation_feature_4183": round(max_activation_global, 2),
    "activation_records": activation_records,
    "scale_multipliers": scale_multipliers,
    "scale_values": [round(s, 2) for s in scales],
    "max_new_tokens": MAX_NEW_TOKENS,
    "temperature": TEMPERATURE,
    "prompts": prompts,
    "feature_vectors": vector_info,
    "composite_norms": composite_norms,
    "cosine_similarities": {
        "sf_bay": round(cos_sim(vec_sf, vec_bay), 4),
        "sf_bridges": round(cos_sim(vec_sf, vec_bridges), 4),
        "bay_bridges": round(cos_sim(vec_bay, vec_bridges), 4),
    },
    "results": all_results,
    "baseline_results": baseline_results,
    "composite_stats": composite_stats,
    "summary": {
        "total_generations": total_v2,
        "total_bay_bridge_mentions": total_bb_v2,
        "total_golden_gate_mentions": total_gg_v2,
        "total_bay_bridge_without_ggb": total_bb_no_gg_v2,
        "total_errors": sum(1 for r in all_results if r.get("error")),
        "v1_comparison": {
            "v1_bay_bridge": 1,
            "v1_total": 70,
            "v2_bay_bridge": total_bb_v2,
            "v2_total": total_v2,
        },
    },
}

with open(RESULTS_PATH, "w") as f:
    json.dump(final_output, f, indent=2, default=str)

print(f"\nResults saved to {RESULTS_PATH}")
print(f"Total generations: {total_v2}")
print(f"Errors: {final_output['summary']['total_errors']}")
print(f"\nKEY FINDING: {total_bb_v2} Bay Bridge mentions (vs v1's 1/70)")
print(f"  Bay Bridge WITHOUT Golden Gate: {total_bb_no_gg_v2}/{total_v2}")
print(f"\nDone!")
