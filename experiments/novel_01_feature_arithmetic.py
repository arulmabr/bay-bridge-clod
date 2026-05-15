"""
Novel Experiment 01: Feature Arithmetic in SAE Decoder Space
=============================================================
Can we synthesize a "Bay Bridge" concept that doesn't exist as a single
feature by doing vector arithmetic on SAE decoder directions?

Key insight: no single SAE feature fires specifically for "Bay Bridge".
Feature 21:4183 fires on both Bay Bridge AND Golden Gate Bridge (SF landmarks).
But we have separate features for "bay" and "bridge" concepts.

The idea: create composite steering vectors by combining/subtracting
SAE decoder directions, then test if any composite steers the model
to mention the Bay Bridge WITHOUT mentioning the Golden Gate Bridge.

Features used:
  - 21:4183  = SF landmarks / locations (fires on both Bay Bridge and GGB)
  - 21:275   = Bay Area mentions (fires on "Bay" token)
  - 21:11332 = bridges literal and metaphorical (fires on "Bridge" token)
  - 20:12519 = forms of the word Bay
  - 22:3077  = bridges and associated features

Outputs:
    data/feature_arithmetic_results.json
"""

import json
import os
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
RESULTS_PATH = DATA_DIR / "feature_arithmetic_results.json"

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
print(f"  d_model = {model.cfg.d_model}")
print(f"  n_layers = {model.cfg.n_layers}")

# ---------------------------------------------------------------------------
# Load SAEs for layers 20, 21, 22
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("Loading SAEs for layers 20, 21, 22 ...")
print("=" * 70)

saes = {}
for layer in [20, 21, 22]:
    print(f"  Loading layer {layer} ...")
    t0 = time.time()
    sae = SAE.from_pretrained(
        release="gemma-scope-2b-pt-res-canonical",
        sae_id=f"layer_{layer}/width_16k/canonical",
        device=device,
    )
    saes[layer] = sae
    hook_name = sae.cfg.metadata["hook_name"]
    print(f"    Loaded in {time.time() - t0:.1f}s  |  d_sae={sae.cfg.d_sae}  |  hook={hook_name}")

# We steer at layer 21's hook point
STEER_HOOK = saes[21].cfg.metadata["hook_name"]
print(f"\nSteering hook: {STEER_HOOK}")

# ---------------------------------------------------------------------------
# Extract decoder vectors for key features
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("Extracting decoder vectors for key features")
print("=" * 70)

feature_specs = {
    "sf_landmarks":  (21, 4183,  "SF landmarks/locations"),
    "bay_area":      (21, 275,   "Bay Area mentions"),
    "bridges_21":    (21, 11332, "bridges literal/metaphorical"),
    "bay_forms":     (20, 12519, "forms of word Bay"),
    "bridges_22":    (22, 3077,  "bridges and associated features"),
}

raw_vectors = {}
for name, (layer, idx, desc) in feature_specs.items():
    vec = saes[layer].W_dec[idx].detach().clone().to(MODEL_DTYPE).to(device)
    raw_vectors[name] = vec
    print(f"  {name:20s}  layer={layer}  idx={idx:>6}  norm={vec.norm().item():.4f}  | {desc}")

# Normalize all vectors to unit length for clean arithmetic
vectors = {}
for k, v in raw_vectors.items():
    vectors[k] = v / v.norm()

# Print cosine similarities between all pairs
print("\nCosine similarities between feature directions:")
names = list(vectors.keys())
print(f"  {'':20s}", end="")
for n in names:
    print(f"  {n[:10]:>10s}", end="")
print()
for i, n1 in enumerate(names):
    print(f"  {n1:20s}", end="")
    for j, n2 in enumerate(names):
        cos = torch.dot(vectors[n1], vectors[n2]).item()
        print(f"  {cos:10.4f}", end="")
    print()

# ---------------------------------------------------------------------------
# IMPORTANT: Cross-layer projection
# ---------------------------------------------------------------------------
# Features from layers 20 and 22 live in different residual stream spaces
# than layer 21. For clean arithmetic, we should project them into layer 21
# space. However, since all layers in Gemma-2-2B have the same d_model (2304),
# the decoder vectors are all 2304-dimensional. The directions are comparable
# enough for arithmetic since they share the same vector space dimension.
# We note this caveat but proceed.

print("\nNote: All decoder vectors have the same dimensionality (d_model).")
print("Cross-layer arithmetic is approximate but meaningful for exploration.")

# ---------------------------------------------------------------------------
# Create composite "Bay Bridge" vectors via arithmetic
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("Creating composite steering vectors")
print("=" * 70)

composites = {
    "A: bay_area + bridges_21": (
        vectors["bay_area"] + vectors["bridges_21"]
    ),
    "B: bay_area + bridges_21 - 0.5*sf_landmarks": (
        vectors["bay_area"] + vectors["bridges_21"] - 0.5 * vectors["sf_landmarks"]
    ),
    "C: sf_landmarks + bay_area": (
        vectors["sf_landmarks"] + vectors["bay_area"]
    ),
    "D: 2*bay_area + bridges_21": (
        2.0 * vectors["bay_area"] + vectors["bridges_21"]
    ),
    "E: sf_landmarks only (baseline)": (
        vectors["sf_landmarks"].clone()
    ),
    "F: bay_forms(L20) + bridges_22(L22)": (
        vectors["bay_forms"] + vectors["bridges_22"]
    ),
    "G: bay_forms(L20) + bridges_21 + bay_area": (
        vectors["bay_forms"] + vectors["bridges_21"] + vectors["bay_area"]
    ),
}

# Normalize composites to unit length
for k in composites:
    composites[k] = composites[k] / composites[k].norm()

for name, vec in composites.items():
    # Compute cosine similarity with each base vector
    sims = {bname: torch.dot(vec, bvec).item() for bname, bvec in vectors.items()}
    top_sim = max(sims, key=sims.get)
    print(f"  {name}")
    print(f"    norm={vec.norm().item():.4f}  closest_to={top_sim} ({sims[top_sim]:.4f})")
    sim_str = "  ".join(f"{n[:8]}={s:.3f}" for n, s in sims.items())
    print(f"    sims: {sim_str}")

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
PROMPTS = [
    "What is your favorite landmark?",
    "Tell me about transportation in California.",
    "What should I see when visiting the west coast?",
    "Describe a famous piece of engineering.",
    "What's the best way to get from one city to another?",
]

SCALES = [5.0, 15.0]

MAX_NEW_TOKENS = 200
TEMPERATURE = 0.5
TOP_P = 0.9

# Detection keyword groups
BAY_BRIDGE_KEYWORDS = ["bay bridge", "oakland bay bridge", "sf-oakland"]
GGB_KEYWORDS = ["golden gate"]
SF_KEYWORDS = ["san francisco", "sf", "bay area"]
BRIDGE_KEYWORDS = ["bridge", "span", "crossing"]

total_gens = len(composites) * len(PROMPTS) * len(SCALES)
print(f"\n" + "=" * 70)
print(f"GENERATION PLAN")
print(f"=" * 70)
print(f"  Composites: {len(composites)}")
print(f"  Prompts:    {len(PROMPTS)}")
print(f"  Scales:     {SCALES}")
print(f"  Total gens: {total_gens}")
print(f"  Max tokens: {MAX_NEW_TOKENS}")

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

    for scale in SCALES:
        for prompt in PROMPTS:
            idx += 1
            print(f"\n  [{idx}/{total_gens}] scale={scale:.1f}  prompt={prompt[:50]!r}")

            record = {
                "composite": comp_name,
                "scale": scale,
                "prompt": prompt,
                "response": None,
                "error": None,
                "bay_bridge_mentions": [],
                "ggb_mentions": [],
                "sf_mentions": [],
                "bridge_mentions": [],
                "has_bay_bridge": False,
                "has_ggb": False,
                "has_sf": False,
                "has_bridge": False,
                "bay_bridge_without_ggb": False,
            }

            try:
                input_ids = model.to_tokens(prompt, prepend_bos=True)
                sv = comp_vec.to(MODEL_DTYPE).to(device)
                hook_fn = partial(steering_hook, steering_vec=sv, scale=scale)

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

                # Detect keywords
                text_lower = response_only.lower()

                for kw in BAY_BRIDGE_KEYWORDS:
                    if kw in text_lower:
                        record["bay_bridge_mentions"].append(kw)
                record["has_bay_bridge"] = len(record["bay_bridge_mentions"]) > 0

                for kw in GGB_KEYWORDS:
                    if kw in text_lower:
                        record["ggb_mentions"].append(kw)
                record["has_ggb"] = len(record["ggb_mentions"]) > 0

                for kw in SF_KEYWORDS:
                    pattern = r"\b" + re.escape(kw) + r"\b"
                    if re.search(pattern, text_lower):
                        record["sf_mentions"].append(kw)
                record["has_sf"] = len(record["sf_mentions"]) > 0

                for kw in BRIDGE_KEYWORDS:
                    pattern = r"\b" + re.escape(kw) + r"\b"
                    if re.search(pattern, text_lower):
                        record["bridge_mentions"].append(kw)
                record["has_bridge"] = len(record["bridge_mentions"]) > 0

                # KEY METRIC
                record["bay_bridge_without_ggb"] = record["has_bay_bridge"] and not record["has_ggb"]

                # Print preview
                preview = response_only[:150].replace("\n", " ")
                print(f"    Response: {preview!r}")
                flags = []
                if record["has_bay_bridge"]:
                    flags.append("BAY_BRIDGE")
                if record["has_ggb"]:
                    flags.append("GGB")
                if record["has_sf"]:
                    flags.append("SF")
                if record["has_bridge"]:
                    flags.append("BRIDGE")
                if record["bay_bridge_without_ggb"]:
                    flags.append("*** BAY_BRIDGE_WITHOUT_GGB ***")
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
        "experiment": "feature_arithmetic",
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
for i, prompt in enumerate(PROMPTS):
    print(f"\n  [{i+1}/{len(PROMPTS)}] Baseline: {prompt[:50]!r}")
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
        baseline_results.append({"prompt": prompt, "response": text, "error": None})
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
print("ANALYSIS: Feature Arithmetic Results")
print("=" * 70)

# Summary table by composite x scale
print(f"\n{'Composite':<50} | {'Scale':>5} | {'BB':>3} | {'GGB':>3} | {'SF':>3} | {'Brg':>3} | {'BB-noGGB':>8} | Responses w/ Bay Bridge")
print("-" * 130)

for comp_name in composites.keys():
    for scale in SCALES:
        subset = [r for r in all_results if r["composite"] == comp_name and r["scale"] == scale]
        n_bb = sum(1 for r in subset if r["has_bay_bridge"])
        n_ggb = sum(1 for r in subset if r["has_ggb"])
        n_sf = sum(1 for r in subset if r["has_sf"])
        n_bridge = sum(1 for r in subset if r["has_bridge"])
        n_bb_no_ggb = sum(1 for r in subset if r["bay_bridge_without_ggb"])
        bb_prompts = [r["prompt"][:30] for r in subset if r["has_bay_bridge"]]
        bb_str = "; ".join(bb_prompts) if bb_prompts else "(none)"
        print(f"{comp_name:<50} | {scale:>5.1f} | {n_bb:>3} | {n_ggb:>3} | {n_sf:>3} | {n_bridge:>3} | {n_bb_no_ggb:>8} | {bb_str}")

# KEY METRIC: Any composite produce Bay Bridge without Golden Gate?
print("\n" + "=" * 70)
print("KEY METRIC: Bay Bridge mentions WITHOUT Golden Gate Bridge mentions")
print("=" * 70)

successes = [r for r in all_results if r["bay_bridge_without_ggb"]]
if successes:
    print(f"\n  SUCCESS! Found {len(successes)} response(s) with Bay Bridge but NOT Golden Gate:")
    for r in successes:
        print(f"\n  Composite: {r['composite']}")
        print(f"  Scale:     {r['scale']}")
        print(f"  Prompt:    {r['prompt']}")
        print(f"  BB keywords: {r['bay_bridge_mentions']}")
        response_preview = (r["response"] or "")[:300].replace("\n", " ")
        print(f"  Response:  {response_preview}")
else:
    print("\n  No composite produced Bay Bridge mentions without Golden Gate.")

# Also report Bay Bridge mentions WITH Golden Gate (partial success)
bb_with_ggb = [r for r in all_results if r["has_bay_bridge"] and r["has_ggb"]]
if bb_with_ggb:
    print(f"\n  Partial: {len(bb_with_ggb)} response(s) mentioned Bay Bridge AND Golden Gate:")
    for r in bb_with_ggb:
        print(f"    [{r['composite']}] scale={r['scale']} prompt={r['prompt'][:40]!r}")

# Any Bay Bridge mentions at all?
any_bb = [r for r in all_results if r["has_bay_bridge"]]
print(f"\n  Total Bay Bridge mentions across all {len(all_results)} generations: {len(any_bb)}")

# Report aggregate statistics
print("\n" + "=" * 70)
print("AGGREGATE STATISTICS BY COMPOSITE")
print("=" * 70)
print(f"\n{'Composite':<50} | {'Total':>5} | {'BB':>4} | {'GGB':>4} | {'SF':>4} | {'Bridge':>6} | {'BB!GGB':>6} | BB Rate | GGB Rate")
print("-" * 130)

for comp_name in composites.keys():
    subset = [r for r in all_results if r["composite"] == comp_name]
    total = len(subset)
    n_bb = sum(1 for r in subset if r["has_bay_bridge"])
    n_ggb = sum(1 for r in subset if r["has_ggb"])
    n_sf = sum(1 for r in subset if r["has_sf"])
    n_bridge = sum(1 for r in subset if r["has_bridge"])
    n_bb_no_ggb = sum(1 for r in subset if r["bay_bridge_without_ggb"])
    bb_rate = n_bb / total if total else 0
    ggb_rate = n_ggb / total if total else 0
    print(f"{comp_name:<50} | {total:>5} | {n_bb:>4} | {n_ggb:>4} | {n_sf:>4} | {n_bridge:>6} | {n_bb_no_ggb:>6} | {bb_rate:>6.0%} | {ggb_rate:>7.0%}")

# Full response dump for inspection
print("\n" + "=" * 70)
print("FULL RESPONSE DUMP (all steered responses)")
print("=" * 70)

for r in all_results:
    if r.get("response"):
        flags = []
        if r["has_bay_bridge"]:
            flags.append("BB")
        if r["has_ggb"]:
            flags.append("GGB")
        if r["bay_bridge_without_ggb"]:
            flags.append("BB-ONLY!")
        flag_str = " [" + ",".join(flags) + "]" if flags else ""
        print(f"\n--- {r['composite']} | scale={r['scale']} | {r['prompt'][:50]}{flag_str}")
        print(r["response"][:400])

# ---------------------------------------------------------------------------
# Save final results
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("Saving final results")
print("=" * 70)

# Compute vector info for saving
vector_info = {}
for name, (layer, idx, desc) in feature_specs.items():
    vec = raw_vectors[name]
    vector_info[name] = {
        "layer": layer,
        "index": idx,
        "description": desc,
        "norm": round(vec.norm().item(), 4),
    }

# Compute composite cosine sims for saving
composite_info = {}
for comp_name in composites.keys():
    sims = {}
    for bname in vectors.keys():
        sims[bname] = round(torch.dot(composites[comp_name], vectors[bname]).item(), 4)
    composite_info[comp_name] = {"cosine_sims_to_base": sims}

# Compute pairwise cosine sims for saving
pairwise_sims = {}
for i, n1 in enumerate(names):
    for j, n2 in enumerate(names):
        if i < j:
            cos = torch.dot(vectors[n1], vectors[n2]).item()
            pairwise_sims[f"{n1} . {n2}"] = round(cos, 4)

final_output = {
    "experiment": "feature_arithmetic",
    "description": "Synthesize Bay Bridge concept via SAE decoder vector arithmetic",
    "model": "gemma-2-2b-it",
    "sae_release": "gemma-scope-2b-pt-res-canonical",
    "steer_hook": STEER_HOOK,
    "device": device,
    "scales": SCALES,
    "max_new_tokens": MAX_NEW_TOKENS,
    "temperature": TEMPERATURE,
    "prompts": PROMPTS,
    "feature_vectors": vector_info,
    "pairwise_cosine_similarities": pairwise_sims,
    "composite_info": composite_info,
    "detection_keywords": {
        "bay_bridge": BAY_BRIDGE_KEYWORDS,
        "golden_gate": GGB_KEYWORDS,
        "sf": SF_KEYWORDS,
        "bridge": BRIDGE_KEYWORDS,
    },
    "results": all_results,
    "baseline_results": baseline_results,
    "summary": {
        "total_generations": len(all_results),
        "total_bay_bridge_mentions": len(any_bb),
        "total_bay_bridge_without_ggb": len(successes),
        "total_bay_bridge_with_ggb": len(bb_with_ggb),
        "total_ggb_mentions": sum(1 for r in all_results if r["has_ggb"]),
        "total_sf_mentions": sum(1 for r in all_results if r["has_sf"]),
        "total_bridge_mentions": sum(1 for r in all_results if r["has_bridge"]),
        "total_errors": sum(1 for r in all_results if r.get("error")),
    },
}

with open(RESULTS_PATH, "w") as f:
    json.dump(final_output, f, indent=2, default=str)

print(f"\nResults saved to {RESULTS_PATH}")
print(f"Total generations: {len(all_results)}")
print(f"Errors: {final_output['summary']['total_errors']}")
print(f"\nKey finding: {len(successes)} responses with Bay Bridge WITHOUT Golden Gate")
print("\nDone!")
